#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 40 — Exact Lossless Selective Checkpointing & 1-Layer-Ahead Async PCIe Activation Offload.
//!
//! Combines `strata_opt::vram_planner` with a double-buffered page-locked CPU-RAM offload engine:
//! - Automatically decides between pure in-VRAM execution, selective checkpointing, and
//!   **double-buffered 1-layer-ahead async PCIe CPU-RAM activation/teacher offload** based on
//!   live GPU free VRAM, PCIe bandwidth, and per-layer compute duration.
//! - Transfers raw activation/checkpoint bytes verbatim (`0.00e0` bitwise diff vs non-offloaded!)
//!   over a dedicated `CU_STREAM_NON_BLOCKING` DMA stream synchronized strictly with hardware
//!   `CUevent` handoffs (`cuEventRecord` / `cuStreamWaitEvent`).

use strata_opt::vram_planner::{CheckpointPolicy, ModelMemorySpec};

use crate::{
    CuDevicePtr, CuStream, CudaEvent, CudaSession, CudaStream, DeviceBuffer, PinnedHostBuffer,
    RuntimeError,
};

/// Planner decision selecting between in-VRAM retention, selective checkpointing, or async PCIe offload.
#[derive(Debug, Clone, PartialEq)]
pub enum OffloadStrategy {
    /// Model activations fit cleanly in GPU VRAM without offloading.
    InVram { policy: CheckpointPolicy },
    /// Selective activation checkpointing plus double-buffered 1-layer-ahead async PCIe offload
    /// of `offload_layers` residual checkpoints (and optional frozen teacher weights) to pinned host RAM.
    AsyncPcieOffload {
        policy: CheckpointPolicy,
        offload_layers: u32,
        pinned_host_bytes: u64,
        gpu_staging_bytes: u64,
        vram_saved_bytes: u64,
        estimated_hiding_ratio: f64,
    },
}

/// Automatically choose between in-VRAM selective checkpointing and 1-layer-ahead async PCIe
/// activation offload for `spec` under `free_vram_bytes` (with `safety_fraction`, e.g. `0.85`).
#[must_use]
pub fn plan_offload_strategy(
    spec: &ModelMemorySpec,
    micro_batch: u32,
    free_vram_bytes: u64,
    safety_fraction: f64,
    pcie_bw_gbps: f64,
    layer_compute_ms: f64,
) -> OffloadStrategy {
    let budget = (free_vram_bytes as f64 * safety_fraction.clamp(0.5, 0.95)) as u64;
    let mb = u64::from(micro_batch.max(1));
    let layers = u64::from(spec.num_layers.max(1));
    let ckpt_per_layer = spec.act_residual_bytes_per_sample_layer.saturating_mul(mb);
    let full_act_per_layer = spec
        .act_norm_rope_bytes_per_sample_layer
        .saturating_add(spec.act_mlp_bytes_per_sample_layer)
        .saturating_add(spec.act_attn_bytes_per_sample_layer)
        .saturating_add(spec.act_residual_bytes_per_sample_layer)
        .saturating_mul(mb);

    // Base static memory: student (master + grad + AdamW m,v + optional fp16 mirror) + teachers + heads + workspace.
    let student_bytes_per_param: u64 = if spec.mixed_precision_student { 18 } else { 16 };
    let static_bytes = spec
        .student_params
        .saturating_mul(student_bytes_per_param)
        .saturating_add(spec.ema_teacher_params.saturating_mul(2))
        .saturating_add(spec.gram_teacher_params.saturating_mul(2))
        .saturating_add(spec.head_params.saturating_mul(16))
        .saturating_add(spec.fixed_workspace_bytes)
        .saturating_add(spec.per_sample_workspace_bytes.saturating_mul(mb));

    if static_bytes.saturating_add(full_act_per_layer.saturating_mul(layers)) <= budget {
        return OffloadStrategy::InVram {
            policy: CheckpointPolicy::None,
        };
    }
    let selective_act = ckpt_per_layer
        .saturating_mul(layers)
        .saturating_add(full_act_per_layer);
    if static_bytes.saturating_add(selective_act) <= budget {
        return OffloadStrategy::InVram {
            policy: CheckpointPolicy::FullBlockCheckpoint,
        };
    }

    // Offload layers `0 .. num_layers - 1` (keeping 2 GPU staging slots for double-buffered 1-layer-ahead prefetch).
    let offload_layers = spec.num_layers.saturating_sub(1).max(1);
    let pinned_host_bytes = ckpt_per_layer.saturating_mul(u64::from(offload_layers));
    let gpu_staging_bytes = ckpt_per_layer.saturating_mul(2);
    let vram_saved_bytes = pinned_host_bytes.saturating_sub(gpu_staging_bytes);
    let pcie_ms_per_layer = if pcie_bw_gbps > 0.0 {
        (ckpt_per_layer as f64) / (pcie_bw_gbps * 1e6)
    } else {
        0.0
    };
    let hiding = if pcie_ms_per_layer <= 1e-9 {
        1.0
    } else {
        (layer_compute_ms / pcie_ms_per_layer).clamp(0.0, 1.0)
    };
    OffloadStrategy::AsyncPcieOffload {
        policy: CheckpointPolicy::FullBlockCheckpoint,
        offload_layers,
        pinned_host_bytes,
        gpu_staging_bytes,
        vram_saved_bytes,
        estimated_hiding_ratio: hiding,
    }
}

/// Telemetry reported by `AsyncActivationOffloader`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OffloadTelemetry {
    pub num_layers: usize,
    pub max_layer_bytes: usize,
    pub pinned_host_bytes: u64,
    pub gpu_staging_bytes: u64,
    pub total_offloaded_bytes: u64,
    pub total_prefetched_bytes: u64,
}

/// Double-buffered 1-layer-ahead lossless async PCIe activation/checkpoint offloader.
///
/// - **Forward pass (`l = 0..L`):** after computing layer `l`, call `offload_layer_async(l, src_ptr, bytes, compute_stream)`.
///   A dedicated `CU_STREAM_NON_BLOCKING` DMA stream asynchronously copies layer `l` into page-locked
///   CPU RAM while layer `l + 1` computes concurrently on `compute_stream`!
/// - **Backward pass (`l = L-1 ..= 0`):** prefetch layer `l - 1` into alternate GPU staging slot
///   `(l - 1) & 1` via `prefetch_layer_async(l - 1, compute_stream)` while layer `l` executes backward!
///   Call `acquire_layer_on_raw_stream(l, compute_stream)` to obtain the bit-exact GPU pointer
///   (`0.00e0` diff vs non-offloaded!) and `release_layer_on_raw_stream(l, compute_stream)` once consumed.
#[derive(Debug)]
pub struct AsyncActivationOffloader {
    host_layers: Vec<PinnedHostBuffer>,
    layer_valid_bytes: Vec<usize>,
    gpu_staging: [DeviceBuffer; 2],
    dma_stream: CudaStream,
    compute_ready_for_d2h: Vec<CudaEvent>,
    d2h_done: Vec<CudaEvent>,
    h2d_ready: [CudaEvent; 2],
    slot_consumed: [CudaEvent; 2],
    slot_has_consumed_event: [bool; 2],
    slot_layer: [Option<usize>; 2],
    max_layer_bytes: usize,
    total_offloaded_bytes: u64,
    total_prefetched_bytes: u64,
}

impl AsyncActivationOffloader {
    /// Allocate `num_layers` pinned CPU-RAM slots (`max_layer_bytes` each) and `2` double-buffered
    /// GPU staging slots (`2 * max_layer_bytes` VRAM total — O(1) in depth `num_layers`!).
    pub fn new(
        session: &CudaSession,
        num_layers: usize,
        max_layer_bytes: usize,
    ) -> Result<Self, RuntimeError> {
        if num_layers == 0 {
            return Err(RuntimeError::InvalidArgument(
                "AsyncActivationOffloader requires num_layers >= 1".to_owned(),
            ));
        }
        let cap = max_layer_bytes.max(1);
        let mut host_layers = Vec::with_capacity(num_layers);
        let mut compute_ready_for_d2h = Vec::with_capacity(num_layers);
        let mut d2h_done = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            // Regular cacheable pinned RAM (read + write) since CPU receives D2H and sources H2D.
            host_layers.push(session.alloc_pinned_host(cap, false)?);
            compute_ready_for_d2h.push(CudaEvent::new(session)?);
            d2h_done.push(CudaEvent::new(session)?);
        }
        let gpu_staging = [session.alloc_bytes(cap)?, session.alloc_bytes(cap)?];
        let dma_stream = CudaStream::new(session)?;
        let h2d_ready = [CudaEvent::new(session)?, CudaEvent::new(session)?];
        let slot_consumed = [CudaEvent::new(session)?, CudaEvent::new(session)?];
        Ok(Self {
            host_layers,
            layer_valid_bytes: vec![0; num_layers],
            gpu_staging,
            dma_stream,
            compute_ready_for_d2h,
            d2h_done,
            h2d_ready,
            slot_consumed,
            slot_has_consumed_event: [false, false],
            slot_layer: [None, None],
            max_layer_bytes: cap,
            total_offloaded_bytes: 0,
            total_prefetched_bytes: 0,
        })
    }

    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.host_layers.len()
    }

    #[must_use]
    pub fn staging_ptr(&self, slot: usize) -> Option<CuDevicePtr> {
        self.gpu_staging.get(slot).map(DeviceBuffer::as_device_ptr)
    }

    /// Forward pass: asynchronously offload layer `layer`'s GPU activation (`src_dev_ptr`, `bytes`)
    /// to page-locked host RAM on `dma_stream` after `compute_stream` finishes producing it (0 host sync!).
    ///
    /// # Safety
    /// `src_dev_ptr` must remain valid & unmodified on GPU until `d2h_done[layer]` completes
    /// (or until `wait_offload_on_raw_stream(layer, compute_stream)` is issued before overwriting `src_dev_ptr`).
    pub unsafe fn offload_layer_async(
        &mut self,
        layer: usize,
        src_dev_ptr: CuDevicePtr,
        bytes: usize,
        compute_stream: CuStream,
    ) -> Result<(), RuntimeError> {
        if layer >= self.host_layers.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "offload layer {layer} out of range (num_layers={})",
                self.host_layers.len()
            )));
        }
        if bytes > self.max_layer_bytes {
            return Err(RuntimeError::InvalidArgument(format!(
                "offload layer {layer} size {bytes}B exceeds max_layer_bytes {}B",
                self.max_layer_bytes
            )));
        }
        // 1. Hardware barrier: DMA stream waits until `compute_stream` finishes writing `src_dev_ptr`.
        // SAFETY: Caller guarantees `compute_stream` is valid on this CUDA context.
        unsafe { self.compute_ready_for_d2h[layer].record_on_raw_stream(compute_stream)? };
        self.dma_stream
            .wait_event(&self.compute_ready_for_d2h[layer])?;
        // 2. Non-blocking D2H PCIe DMA on `dma_stream`.
        // SAFETY: `src_dev_ptr` is valid for `bytes` and synchronized via `compute_ready_for_d2h[layer]`.
        unsafe {
            self.host_layers[layer].copy_from_device_async(
                src_dev_ptr,
                bytes,
                self.dma_stream.raw(),
            )?;
        }
        self.d2h_done[layer].record(&self.dma_stream)?;
        self.layer_valid_bytes[layer] = bytes;
        self.total_offloaded_bytes = self.total_offloaded_bytes.saturating_add(bytes as u64);
        Ok(())
    }

    /// Make `compute_stream` wait in hardware before reusing a GPU buffer that is currently being
    /// offloaded by `layer` (zero host sync!).
    ///
    /// # Safety
    /// `compute_stream` must be null or a valid `CUstream` on this CUDA context.
    pub unsafe fn wait_offload_on_raw_stream(
        &self,
        layer: usize,
        compute_stream: CuStream,
    ) -> Result<(), RuntimeError> {
        if layer >= self.d2h_done.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "wait_offload layer {layer} out of range"
            )));
        }
        // SAFETY: Caller guarantees `compute_stream` is valid on this CUDA context.
        unsafe { self.d2h_done[layer].wait_on_raw_stream(compute_stream) }
    }

    /// Backward pass (1 layer ahead): launch non-blocking PCIe H2D prefetch of `layer` from pinned
    /// CPU RAM into alternate GPU staging slot `layer & 1` on `dma_stream` (0 host sync!).
    pub fn prefetch_layer_async(&mut self, layer: usize) -> Result<usize, RuntimeError> {
        if layer >= self.host_layers.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "prefetch layer {layer} out of range"
            )));
        }
        let slot = layer & 1;
        let bytes = self.layer_valid_bytes[layer];
        // Hardware barrier 1: ensure this layer's D2H offload completed.
        self.dma_stream.wait_event(&self.d2h_done[layer])?;
        // Hardware barrier 2: ensure GPU compute finished reading whatever occupied `slot` previously.
        if self.slot_has_consumed_event[slot] {
            self.dma_stream.wait_event(&self.slot_consumed[slot])?;
        }
        let dst = self.gpu_staging[slot].as_device_ptr();
        // SAFETY: `d2h_done[layer]` and `slot_consumed[slot]` guarantee race-free H2D transfer.
        unsafe {
            self.host_layers[layer].copy_to_device_async(dst, bytes, self.dma_stream.raw())?;
        }
        self.h2d_ready[slot].record(&self.dma_stream)?;
        self.slot_layer[slot] = Some(layer);
        self.total_prefetched_bytes = self.total_prefetched_bytes.saturating_add(bytes as u64);
        Ok(slot)
    }

    /// Backward pass: make `compute_stream` wait in hardware on `h2d_ready[layer & 1]` and return
    /// the GPU staging `CUdeviceptr` holding `layer`'s bit-exact offloaded activation (0 host sync!).
    ///
    /// # Safety
    /// `compute_stream` must be null or a valid `CUstream` on this CUDA context.
    pub unsafe fn acquire_layer_on_raw_stream(
        &self,
        layer: usize,
        compute_stream: CuStream,
    ) -> Result<(CuDevicePtr, usize), RuntimeError> {
        let slot = layer & 1;
        if self.slot_layer[slot] != Some(layer) {
            return Err(RuntimeError::InvalidArgument(format!(
                "layer {layer} was not prefetched into slot {slot} (slot holds {:?})",
                self.slot_layer[slot]
            )));
        }
        // SAFETY: Caller guarantees `compute_stream` is valid on this CUDA context.
        unsafe { self.h2d_ready[slot].wait_on_raw_stream(compute_stream)? };
        Ok((
            self.gpu_staging[slot].as_device_ptr(),
            self.layer_valid_bytes[layer],
        ))
    }

    /// Backward pass: mark `layer`'s GPU staging slot consumed on `compute_stream` so the DMA
    /// stream can immediately prefetch `layer - 2` into that slot (0 host sync!).
    ///
    /// # Safety
    /// `compute_stream` must be null or a valid `CUstream` on this CUDA context.
    pub unsafe fn release_layer_on_raw_stream(
        &mut self,
        layer: usize,
        compute_stream: CuStream,
    ) -> Result<(), RuntimeError> {
        let slot = layer & 1;
        // SAFETY: Caller guarantees `compute_stream` is valid on this CUDA context.
        unsafe { self.slot_consumed[slot].record_on_raw_stream(compute_stream)? };
        self.slot_has_consumed_event[slot] = true;
        Ok(())
    }

    /// Safe Rust wrapper: asynchronously offload owned GPU `DeviceBuffer` `src` for `layer` on `compute_stream`.
    pub fn offload_buffer_async(
        &mut self,
        layer: usize,
        src: &DeviceBuffer,
        bytes: usize,
        compute_stream: &CudaStream,
    ) -> Result<(), RuntimeError> {
        if bytes > src.byte_len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "offload bytes {bytes} exceeds DeviceBuffer len {}",
                src.byte_len()
            )));
        }
        // SAFETY: `src` is a live `DeviceBuffer` with >= `bytes` and `compute_stream` is valid.
        unsafe { self.offload_layer_async(layer, src.as_device_ptr(), bytes, compute_stream.raw()) }
    }

    /// Safe Rust wrapper: hardware-wait on `compute_stream` until `layer`'s D2H offload completed.
    pub fn wait_offload_on_stream(
        &self,
        layer: usize,
        compute_stream: &CudaStream,
    ) -> Result<(), RuntimeError> {
        // SAFETY: `compute_stream` is a live owned `CudaStream`.
        unsafe { self.wait_offload_on_raw_stream(layer, compute_stream.raw()) }
    }

    /// Safe Rust wrapper: hardware-wait on `compute_stream` for `layer`'s prefetch and return a
    /// zero-copy borrowed `DeviceBuffer` view of the double-buffered GPU staging slot.
    pub fn acquire_layer_buf(
        &self,
        session: &CudaSession,
        layer: usize,
        compute_stream: &CudaStream,
    ) -> Result<DeviceBuffer, RuntimeError> {
        // SAFETY: `compute_stream` is a live owned `CudaStream`.
        let (ptr, bytes) =
            unsafe { self.acquire_layer_on_raw_stream(layer, compute_stream.raw()) }?;
        // SAFETY: `ptr` points into `self.gpu_staging[layer & 1]` valid for `bytes`.
        Ok(unsafe { session.borrow_device_ptr(ptr, bytes.max(1)) })
    }

    /// Safe Rust wrapper: mark `layer`'s GPU staging slot consumed on `compute_stream`.
    pub fn release_layer_on_stream(
        &mut self,
        layer: usize,
        compute_stream: &CudaStream,
    ) -> Result<(), RuntimeError> {
        // SAFETY: `compute_stream` is a live owned `CudaStream`.
        unsafe { self.release_layer_on_raw_stream(layer, compute_stream.raw()) }
    }

    /// Synchronize the dedicated DMA stream.
    pub fn synchronize_dma(&self) -> Result<(), RuntimeError> {
        self.dma_stream.synchronize()
    }

    #[must_use]
    pub fn telemetry(&self) -> OffloadTelemetry {
        let n = self.host_layers.len();
        OffloadTelemetry {
            num_layers: n,
            max_layer_bytes: self.max_layer_bytes,
            pinned_host_bytes: (n as u64).saturating_mul(self.max_layer_bytes as u64),
            gpu_staging_bytes: 2_u64.saturating_mul(self.max_layer_bytes as u64),
            total_offloaded_bytes: self.total_offloaded_bytes,
            total_prefetched_bytes: self.total_prefetched_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offload_planner_switches_to_async_pcie_offload_for_vit_l16_on_8gib_gpu() {
        let vit_l = ModelMemorySpec {
            name: "ViT-L/16-304M".to_owned(),
            student_params: 304_000_000,
            ema_teacher_params: 304_000_000,
            gram_teacher_params: 304_000_000,
            head_params: 65_536 * 256,
            num_layers: 24,
            act_norm_rope_bytes_per_sample_layer: 16 * 1024 * 1024,
            act_mlp_bytes_per_sample_layer: 32 * 1024 * 1024,
            act_attn_bytes_per_sample_layer: 16 * 1024 * 1024,
            act_residual_bytes_per_sample_layer: 8 * 1024 * 1024,
            fixed_workspace_bytes: 256 * 1024 * 1024,
            per_sample_workspace_bytes: 32 * 1024 * 1024,
            target_global_batch: 8,
            min_micro_batch: 1,
            max_micro_batch: 8,
            allow_subbyte_gram_teacher: true,
            mixed_precision_student: true,
        };
        let strat = plan_offload_strategy(&vit_l, 4, 7 * 1024 * 1024 * 1024, 0.85, 12.0, 3.5);
        match strat {
            OffloadStrategy::AsyncPcieOffload {
                offload_layers,
                vram_saved_bytes,
                estimated_hiding_ratio,
                ..
            } => {
                assert_eq!(offload_layers, 23);
                assert!(vram_saved_bytes > 500 * 1024 * 1024);
                assert!(estimated_hiding_ratio > 0.8);
            }
            OffloadStrategy::InVram { .. } => {
                panic!("expected AsyncPcieOffload for 304M ViT-L/16 on 7 GiB budget");
            }
        }
    }
}
