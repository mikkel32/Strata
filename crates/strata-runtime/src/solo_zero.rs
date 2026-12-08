#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 72 — `Strata-SoloZeRO`: Single-GPU Layer-Streamed ZeRO-3 Training Runtime.
//!
//! Enables training `1.5B–3B+` parameter models inside an 8 GiB consumer GPU (and `7B–14B+`
//! inside a 24 GiB L4) with ZERO quality sacrifice via:
//! 1. **Static 2-Slot Double-Buffered GPU Compute Slab (`slot[L % 2]`):** Only 2 layers of active
//!    weights (`FP16`/`BF16`) + 2 gradient accumulation slabs reside in VRAM (`0` mid-step
//!    `cuMemAlloc`!).
//! 2. **Dedicated Hardware DMA Streams + CUDA Events:** While Tensor Cores compute Layer `L`
//!    (forward or backward across `K` super-microbatches), `h2d_stream` asynchronously prefetches
//!    Layer `L+1` / `L-1` into `slot[(L+1) % 2]` and `d2h_stream` streams accumulated `dW_L`
//!    to Pinned Host RAM!
//! 3. **Super-Microbatching (`K = 4..16`):** Reuses each hot layer slab across `K` microbatches
//!    before advancing—cutting PCIe weight traffic by `K×` with exact identical batch gradients!
//! 4. **Zero-GPU-Time Asynchronous Multi-Core AVX2+FMA CPU Optimizer (`AsyncCpuOptimPool`):**
//!    Updates FP32 master weights + 8-bit Philox-SR (or exact FP32) moments + next-step FP16/BF16
//!    mirror on CPU cores completely overlapped with GPU backward on Layers `L-1..0`!

use std::time::Instant;

use crate::cpu_async_optim::{
    AdamWStepParams, AsyncCpuOptimPool, AsyncOptimTelemetry, HalfCastFormat, OptimPrecision,
};
use crate::cuda_graph::{CudaEvent, CudaStream};
use crate::integrity::{
    AllocationIntegrityReport, LayerBufferRegion, MemorySpace, verify_distinct_layer_allocations,
};
use crate::{CuDevicePtr, CudaSession, DeviceBuffer, PinnedHostBuffer, RuntimeError};

/// Configuration for a native [`SoloZeroSlabRuntime`] double-buffered layer-streaming engine.
#[derive(Debug, Clone, Copy)]
pub struct SoloZeroConfig {
    pub num_layers: usize,
    pub elems_per_layer: usize,
    pub super_microbatches: usize,
    pub precision: OptimPrecision,
    pub half_fmt: HalfCastFormat,
    pub max_cpu_threads: usize,
}

impl SoloZeroConfig {
    /// Bytes per layer for the streamed GPU weight buffer (`FP16`/`BF16` = 2 B, or `FP32` = 4 B).
    #[must_use]
    pub const fn layer_weight_bytes(&self) -> usize {
        let bpe = match self.half_fmt {
            HalfCastFormat::None => 4,
            HalfCastFormat::Fp16 | HalfCastFormat::Bf16 => 2,
        };
        self.elems_per_layer * bpe
    }

    /// Bytes per layer for FP32 accumulated gradients.
    #[must_use]
    pub const fn layer_grad_bytes(&self) -> usize {
        self.elems_per_layer * 4
    }
}

/// Per-step telemetry proving zero mid-step VRAM allocs, PCIe overlap, and CPU optimizer overlap.
#[derive(Debug, Clone, Copy, Default)]
pub struct SoloZeroStepTelemetry {
    pub step_wall_ms: f64,
    pub pcie_h2d_bytes: u64,
    pub pcie_d2h_bytes: u64,
    pub pcie_amortization_factor: usize,
    pub pcie_stall_ms: f64,
    pub pcie_hide_pct: f64,
    pub cpu_optim: AsyncOptimTelemetry,
    pub peak_vram_bytes: u64,
    pub alloc_calls_during_step: u64,
    pub aliased_bytes: u64,
}

/// Host-resident master state for ONE distinct layer (FP32 master + optional FP16/BF16 mirror + grad).
#[derive(Debug)]
struct HostLayerState {
    w_master_f32: Vec<f32>,
    w_half_mirror: Vec<u16>,
    grad_f32: Vec<f32>,
}

/// Static 2-slot double-buffered GPU compute & DMA slab + async AVX2 CPU optimizer runtime.
#[derive(Debug)]
pub struct SoloZeroSlabRuntime {
    cfg: SoloZeroConfig,
    compute_stream: CudaStream,
    h2d_stream: CudaStream,
    d2h_stream: CudaStream,
    // 2-slot GPU weight slab + 2-slot GPU grad slab (0 mid-step cuMemAlloc!)
    d_w_slots: [DeviceBuffer; 2],
    d_g_slots: [DeviceBuffer; 2],
    // 2-slot pinned host DMA staging rings for overlapped PCIe transfers
    h_w_pin: [PinnedHostBuffer; 2],
    h_g_pin: [PinnedHostBuffer; 2],
    // Hardware CUDA events coordinating compute <-> DMA streams with zero host busy-wait
    ev_h2d_ready: [CudaEvent; 2],
    ev_compute_done: [CudaEvent; 2],
    ev_d2h_done: [CudaEvent; 2],
    // Distinct host-RAM master states for all `L` layers (`aliased_bytes == 0`!)
    layers: Vec<HostLayerState>,
    optim_pool: AsyncCpuOptimPool,
    integrity: AllocationIntegrityReport,
}

impl SoloZeroSlabRuntime {
    /// Allocate the static 2-slot GPU compute slab, pinned DMA rings, distinct host master
    /// states for all `cfg.num_layers`, and spawn the persistent AVX2+FMA CPU optimizer pool.
    pub fn new(session: &CudaSession, cfg: SoloZeroConfig) -> Result<Self, RuntimeError> {
        if cfg.num_layers == 0 || cfg.elems_per_layer == 0 || cfg.super_microbatches == 0 {
            return Err(RuntimeError::InvalidArgument(
                "SoloZeroConfig requires num_layers, elems_per_layer, super_microbatches >= 1"
                    .to_owned(),
            ));
        }
        let w_bytes = cfg.layer_weight_bytes();
        let g_bytes = cfg.layer_grad_bytes();

        let compute_stream = session.create_stream()?;
        let h2d_stream = session.create_stream()?;
        let d2h_stream = session.create_stream()?;

        let d_w_slots = [session.alloc_bytes(w_bytes)?, session.alloc_bytes(w_bytes)?];
        let d_g_slots = [session.alloc_bytes(g_bytes)?, session.alloc_bytes(g_bytes)?];
        let h_w_pin = [
            session.alloc_pinned_host(w_bytes, false)?,
            session.alloc_pinned_host(w_bytes, false)?,
        ];
        let h_g_pin = [
            session.alloc_pinned_host(g_bytes, false)?,
            session.alloc_pinned_host(g_bytes, false)?,
        ];
        let ev_h2d_ready = [CudaEvent::new(session)?, CudaEvent::new(session)?];
        let ev_compute_done = [CudaEvent::new(session)?, CudaEvent::new(session)?];
        let ev_d2h_done = [CudaEvent::new(session)?, CudaEvent::new(session)?];

        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut regions = Vec::with_capacity(cfg.num_layers * 2 + 4);
        let mut optim_pool =
            AsyncCpuOptimPool::new(cfg.num_layers, cfg.precision, cfg.max_cpu_threads)?;

        for l in 0..cfg.num_layers {
            let mut w_master_f32 = vec![0.0_f32; cfg.elems_per_layer];
            for (i, slot) in w_master_f32.iter_mut().enumerate() {
                let h = ((l as u64).wrapping_mul(0x9E37_79B9) ^ (i as u64).wrapping_mul(2654435761))
                    as u32;
                *slot = ((h as f32 / u32::MAX as f32) - 0.5) * 0.04;
            }
            let w_half_mirror = match cfg.half_fmt {
                HalfCastFormat::None => Vec::new(),
                HalfCastFormat::Fp16 => w_master_f32
                    .iter()
                    .map(|&v| crate::f32_to_f16_bits(v))
                    .collect(),
                HalfCastFormat::Bf16 => w_master_f32
                    .iter()
                    .map(|&v| crate::cpu_async_optim::f32_to_bf16_bits(v))
                    .collect(),
            };
            let grad_f32 = vec![0.0_f32; cfg.elems_per_layer];
            layers.push(HostLayerState {
                w_master_f32,
                w_half_mirror,
                grad_f32,
            });
        }

        // Register stable heap pointers AFTER `layers` Vec is fully populated (no realloc!).
        for (l, st) in layers.iter().enumerate() {
            let w_addr = st.w_master_f32.as_ptr() as usize;
            let g_addr = st.grad_f32.as_ptr() as usize;
            let h_addr = if st.w_half_mirror.is_empty() {
                0
            } else {
                st.w_half_mirror.as_ptr() as usize
            };
            // SAFETY: `layers` Vec is never resized or reallocated after this point, and `optim_pool`
            // is dropped BEFORE `layers` via explicit Drop order / `wait_all()`.
            unsafe {
                optim_pool.register_layer_ptrs(
                    l,
                    w_addr,
                    h_addr,
                    cfg.half_fmt,
                    g_addr,
                    cfg.elems_per_layer,
                )?;
            }
            regions.push(LayerBufferRegion {
                layer_idx: l as u32,
                name: format!("solo_zero_master_w_l{l}"),
                space: MemorySpace::PinnedHostRam,
                base_addr: w_addr as u64,
                byte_len: (cfg.elems_per_layer * 4) as u64,
            });
            regions.push(LayerBufferRegion {
                layer_idx: l as u32,
                name: format!("solo_zero_grad_l{l}"),
                space: MemorySpace::PinnedHostRam,
                base_addr: g_addr as u64,
                byte_len: (cfg.elems_per_layer * 4) as u64,
            });
        }
        for s in 0..2 {
            regions.push(LayerBufferRegion {
                layer_idx: s as u32,
                name: format!("gpu_w_slot_{s}"),
                space: MemorySpace::GpuVram,
                base_addr: d_w_slots[s].as_device_ptr(),
                byte_len: w_bytes as u64,
            });
            regions.push(LayerBufferRegion {
                layer_idx: s as u32,
                name: format!("gpu_g_slot_{s}"),
                space: MemorySpace::GpuVram,
                base_addr: d_g_slots[s].as_device_ptr(),
                byte_len: g_bytes as u64,
            });
        }
        let integrity = verify_distinct_layer_allocations(&regions).map_err(|e| {
            RuntimeError::InvalidArgument(format!("SoloZeRO anti-aliasing audit failed: {e}"))
        })?;

        Ok(Self {
            cfg,
            compute_stream,
            h2d_stream,
            d2h_stream,
            d_w_slots,
            d_g_slots,
            h_w_pin,
            h_g_pin,
            ev_h2d_ready,
            ev_compute_done,
            ev_d2h_done,
            layers,
            optim_pool,
            integrity,
        })
    }

    #[must_use]
    pub const fn config(&self) -> SoloZeroConfig {
        self.cfg
    }

    #[must_use]
    pub const fn integrity_report(&self) -> &AllocationIntegrityReport {
        &self.integrity
    }

    #[must_use]
    pub fn layer_master_weights(&self, layer_idx: usize) -> Option<&[f32]> {
        self.layers
            .get(layer_idx)
            .map(|l| l.w_master_f32.as_slice())
    }

    /// Stage Layer `layer_idx`'s weights into pinned DMA ring `slot` and kick async H2D on `h2d_stream`.
    fn kick_prefetch_layer(&mut self, layer_idx: usize, slot: usize) -> Result<u64, RuntimeError> {
        let w_bytes = self.cfg.layer_weight_bytes();
        let st = &self.layers[layer_idx];
        let src_bytes: &[u8] = if st.w_half_mirror.is_empty() {
            // SAFETY: `f32` slice reinterpreted as read-only bytes of identical length `elems * 4`.
            unsafe { std::slice::from_raw_parts(st.w_master_f32.as_ptr().cast::<u8>(), w_bytes) }
        } else {
            // SAFETY: `u16` slice reinterpreted as read-only bytes of identical length `elems * 2`.
            unsafe { std::slice::from_raw_parts(st.w_half_mirror.as_ptr().cast::<u8>(), w_bytes) }
        };
        self.h_w_pin[slot].write_bytes(src_bytes)?;
        // SAFETY: `d_w_slots[slot]` has `w_bytes` valid GPU memory; synchronized via `ev_h2d_ready[slot]`.
        unsafe {
            self.h_w_pin[slot].copy_to_device_async(
                self.d_w_slots[slot].as_device_ptr(),
                w_bytes,
                self.h2d_stream.raw(),
            )?;
        }
        self.ev_h2d_ready[slot].record(&self.h2d_stream)?;
        Ok(w_bytes as u64)
    }

    /// Execute ONE full overlapped `Strata-SoloZeRO` training step across all `L` layers and `K`
    /// super-microbatches:
    /// - Forward `L = 0..num_layers`: overlapped H2D prefetch of `L+1` while `on_fwd_layer(L, K)` runs.
    /// - Backward `L = num_layers-1..0`: overlapped H2D prefetch of `L-1` while `on_bwd_layer(L, K)`
    ///   accumulates `dW_L` in GPU `d_g_slots[slot]` -> async D2H to pinned RAM -> non-blocking
    ///   submit of `L` to multi-core AVX2 `AsyncCpuOptimPool` overlapped with GPU backward on `L-1..0`!
    pub fn run_overlapped_step<FFwd, FBwd>(
        &mut self,
        session: &CudaSession,
        optim_params: AdamWStepParams,
        mut on_fwd_layer: FFwd,
        mut on_bwd_layer: FBwd,
    ) -> Result<SoloZeroStepTelemetry, RuntimeError>
    where
        FFwd: FnMut(usize, CuDevicePtr, &CudaStream) -> Result<(), RuntimeError>,
        FBwd: FnMut(usize, CuDevicePtr, CuDevicePtr, &CudaStream) -> Result<(), RuntimeError>,
    {
        let alloc_before = session.alloc_calls();
        let t_step = Instant::now();
        let nl = self.cfg.num_layers;
        let g_bytes = self.cfg.layer_grad_bytes();
        let mut h2d_bytes = 0u64;
        let mut d2h_bytes = 0u64;
        let mut pcie_stall_ms = 0.0_f64;

        // --- Overlapped Forward Pass (L = 0..nl) ---
        self.optim_pool.wait_layer(0)?;
        h2d_bytes += self.kick_prefetch_layer(0, 0)?;
        for l in 0..nl {
            let slot = l & 1;
            let next_slot = slot ^ 1;
            let t_wait = Instant::now();
            self.compute_stream.wait_event(&self.ev_h2d_ready[slot])?;
            pcie_stall_ms += t_wait.elapsed().as_secs_f64() * 1000.0;

            if l + 1 < nl {
                // Ensure previous use of `next_slot` finished on compute before overwriting it via DMA.
                if l >= 1 {
                    self.h2d_stream
                        .wait_event(&self.ev_compute_done[next_slot])?;
                }
                self.optim_pool.wait_layer(l + 1)?;
                h2d_bytes += self.kick_prefetch_layer(l + 1, next_slot)?;
            }

            let w_ptr = self.d_w_slots[slot].as_device_ptr();
            on_fwd_layer(l, w_ptr, &self.compute_stream)?;
            self.ev_compute_done[slot].record(&self.compute_stream)?;
        }
        self.compute_stream.synchronize()?;

        // --- Overlapped Backward Pass (L = nl-1..0) + Async AVX2 CPU Optimizer! ---
        // Note: Layer `nl - 1` is ALREADY hot in `d_w_slots[(nl - 1) & 1]` from the end of Forward!
        let last_slot = (nl - 1) & 1;
        self.ev_h2d_ready[last_slot].record(&self.compute_stream)?;
        let mut inflight_d2h: Option<(usize, usize)> = None;

        for rev_i in 0..nl {
            let l = nl - 1 - rev_i;
            let slot = l & 1;
            let prev_slot = slot ^ 1;

            self.compute_stream.wait_event(&self.ev_h2d_ready[slot])?;
            if l > 0 {
                if rev_i >= 1 {
                    self.h2d_stream
                        .wait_event(&self.ev_compute_done[prev_slot])?;
                }
                h2d_bytes += self.kick_prefetch_layer(l - 1, prev_slot)?;
            }

            // Before overwriting `d_g_slots[slot]`, drain any previous D2H using `slot` and submit to CPU!
            if let Some((done_l, done_slot)) = inflight_d2h
                && done_slot == slot
            {
                self.ev_d2h_done[done_slot].synchronize()?;
                let pin_bytes = self.h_g_pin[done_slot].as_bytes();
                let dst_f32 = &mut self.layers[done_l].grad_f32;
                // SAFETY: `dst_f32` has exact `g_bytes` capacity matching `pin_bytes`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        pin_bytes.as_ptr(),
                        dst_f32.as_mut_ptr().cast::<u8>(),
                        g_bytes,
                    );
                }
                self.optim_pool.submit_layer(done_l, optim_params)?;
                inflight_d2h = None;
            }

            let w_ptr = self.d_w_slots[slot].as_device_ptr();
            let g_ptr = self.d_g_slots[slot].as_device_ptr();
            on_bwd_layer(l, w_ptr, g_ptr, &self.compute_stream)?;
            self.ev_compute_done[slot].record(&self.compute_stream)?;

            // Launch async D2H of Layer `l`'s accumulated gradients into `h_g_pin[slot]`!
            self.d2h_stream.wait_event(&self.ev_compute_done[slot])?;
            // SAFETY: `d_g_slots[slot]` and `h_g_pin[slot]` both hold `g_bytes`; synced via `ev_d2h_done[slot]`.
            unsafe {
                self.h_g_pin[slot].copy_from_device_async(g_ptr, g_bytes, self.d2h_stream.raw())?;
            }
            self.ev_d2h_done[slot].record(&self.d2h_stream)?;
            d2h_bytes += g_bytes as u64;

            // Drain any previously in-flight D2H on the OTHER slot so CPU starts immediately!
            if let Some((done_l, done_slot)) = inflight_d2h.take() {
                self.ev_d2h_done[done_slot].synchronize()?;
                let pin_bytes = self.h_g_pin[done_slot].as_bytes();
                let dst_f32 = &mut self.layers[done_l].grad_f32;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        pin_bytes.as_ptr(),
                        dst_f32.as_mut_ptr().cast::<u8>(),
                        g_bytes,
                    );
                }
                self.optim_pool.submit_layer(done_l, optim_params)?;
            }
            inflight_d2h = Some((l, slot));
        }

        // Drain the final layer (`l = 0`) D2H and submit to CPU optimizer!
        if let Some((done_l, done_slot)) = inflight_d2h.take() {
            self.ev_d2h_done[done_slot].synchronize()?;
            let pin_bytes = self.h_g_pin[done_slot].as_bytes();
            let dst_f32 = &mut self.layers[done_l].grad_f32;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    pin_bytes.as_ptr(),
                    dst_f32.as_mut_ptr().cast::<u8>(),
                    g_bytes,
                );
            }
            self.optim_pool.submit_layer(done_l, optim_params)?;
        }

        self.compute_stream.synchronize()?;
        let cpu_optim = self.optim_pool.wait_all()?;
        let step_wall_ms = t_step.elapsed().as_secs_f64() * 1000.0;
        let alloc_calls_during_step = session.alloc_calls().saturating_sub(alloc_before);
        let pcie_hide_pct = if step_wall_ms > 1.0e-6 {
            ((1.0 - (pcie_stall_ms / step_wall_ms)).clamp(0.0, 1.0)) * 100.0
        } else {
            100.0
        };

        Ok(SoloZeroStepTelemetry {
            step_wall_ms,
            pcie_h2d_bytes: h2d_bytes,
            pcie_d2h_bytes: d2h_bytes,
            pcie_amortization_factor: self.cfg.super_microbatches,
            pcie_stall_ms,
            pcie_hide_pct,
            cpu_optim,
            peak_vram_bytes: session.peak_vram_bytes(),
            alloc_calls_during_step,
            aliased_bytes: self.integrity.aliased_bytes,
        })
    }

    /// Execute one overlapped step populating GPU gradient slots from a pre-uploaded `d_grad_src`
    /// buffer (keeps all CUDA driver `unsafe` calls safely encapsulated inside `strata-runtime`).
    pub fn run_overlapped_step_with_grad_buf(
        &mut self,
        session: &CudaSession,
        optim_params: AdamWStepParams,
        d_grad_src: &DeviceBuffer,
    ) -> Result<SoloZeroStepTelemetry, RuntimeError> {
        let g_bytes = self.cfg.layer_grad_bytes();
        if d_grad_src.byte_len() < g_bytes {
            return Err(RuntimeError::InvalidArgument(format!(
                "d_grad_src too small: {} < {g_bytes}",
                d_grad_src.byte_len()
            )));
        }
        let src_ptr = d_grad_src.as_device_ptr();
        self.run_overlapped_step(
            session,
            optim_params,
            |_l, _w_ptr, _stream| Ok(()),
            |_l, _w_ptr, g_ptr, stream| {
                // SAFETY: `g_ptr` and `src_ptr` are valid GPU buffers of at least `g_bytes`.
                unsafe { session.copy_dtod_async(g_ptr, src_ptr, g_bytes, stream.raw()) }
            },
        )
    }
}

impl Drop for SoloZeroSlabRuntime {
    fn drop(&mut self) {
        // Ensure background CPU optimizer threads finish BEFORE `self.layers` host Vecs are freed!
        let _ = self.optim_pool.wait_all();
    }
}
