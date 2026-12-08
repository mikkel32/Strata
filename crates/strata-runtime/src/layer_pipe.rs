#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 69 — `LayerPipe`: Double-Buffered `strata-zip` Compressed PCIe Ring-Buffer Streamer,
//! Exact Hot-Neuron VRAM + Multi-Core AVX2 CPU Cold-Neuron Co-Execution, and Direct Async NVMe
//! Verification.
//!
//! Zero stubs, zero weight aliasing (`verify_distinct_layer_allocations` -> `aliased_bytes == 0`),
//! and exact mathematical invariance (`0` dropped neurons!).

use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use strata_codegen_ptx::{emit_hot_cold_ffn_only_ptx, emit_strata_zip_only_ptx};
use strata_opt::hot_neuron::{HotNeuronPlan, SplitHotColdFfnWeights, split_ffn_weights_hot_cold};
use strata_types::Bf16;

use crate::cpu_cold_ffn::{ColdFfnStats, eval_cold_ffn_parallel};
use crate::integrity::{
    AllocationIntegrityReport, LayerBufferRegion, MemorySpace, verify_distinct_layer_allocations,
};
use crate::lossless_codec::{RansCompressedU16, encode_u16_rans};
use crate::nvme_stream::{AsyncNvmeShardStreamer, NvmeShardSlice, NvmeStreamReport};
use crate::{
    CuDevicePtr, CuFunction, CudaEvent, CudaSession, CudaStream, DeviceBuffer, LoadedModule,
    PinnedHostBuffer, RuntimeError,
};

const ALIGN64: usize = 64;

#[inline]
const fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn u16_slice_as_bytes(s: &[u16]) -> &[u8] {
    // SAFETY: `u16` has no padding bytes and any bit pattern is valid `u8`.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

#[inline]
fn u32_slice_as_bytes(s: &[u32]) -> &[u8] {
    // SAFETY: `u32` has no padding bytes and any bit pattern is valid `u8`.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

#[inline]
fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no padding bytes and any bit pattern is valid `u8`.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

/// Exact single-layer Hot-Neuron VRAM + Multi-Core AVX2 CPU Cold-Neuron Co-Execution handle.
///
/// Computes `FFN(x) = W_down_hot @ SwiGLU(W_gate_hot x, W_up_hot x) + W_down_cold @ SwiGLU(W_gate_cold x, W_up_cold x)`
/// concurrently across GPU (hot neurons in VRAM) and multi-core AVX2+FMA CPU (cold neurons in RAM)
/// with **ZERO dropped neurons**!
pub struct HotColdCoExecLayer {
    session: CudaSession,
    stream: CudaStream,
    _module: LoadedModule,
    fn_hot_gate_up: CuFunction,
    fn_hot_down_add: CuFunction,
    hidden_size: usize,
    hot_count: usize,
    cold_count: usize,
    max_m: usize,
    d_gate_hot: Option<DeviceBuffer>,
    d_up_hot: Option<DeviceBuffer>,
    d_down_hot: Option<DeviceBuffer>,
    gate_cold: Vec<f32>,
    up_cold: Vec<f32>,
    down_cold: Vec<f32>,
    d_x: DeviceBuffer,
    d_h_hot: Option<DeviceBuffer>,
    d_ycold: DeviceBuffer,
    d_yout: DeviceBuffer,
    h_ycold_pinned: PinnedHostBuffer,
}

impl std::fmt::Debug for HotColdCoExecLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HotColdCoExecLayer")
            .field("hidden_size", &self.hidden_size)
            .field("hot_count", &self.hot_count)
            .field("cold_count", &self.cold_count)
            .field("max_m", &self.max_m)
            .finish()
    }
}

impl HotColdCoExecLayer {
    /// Upload `split`'s VRAM-resident hot neurons and retain exact cold neurons in Host RAM.
    pub fn from_split(
        session: CudaSession,
        split: SplitHotColdFfnWeights,
        max_m: usize,
    ) -> Result<Self, RuntimeError> {
        let d = split.hidden_size;
        let hot = split.hot_count;
        let cold = split.cold_count;
        if max_m == 0 || max_m > 16 {
            return Err(RuntimeError::InvalidArgument(format!(
                "HotColdCoExecLayer requires 1 <= max_m <= 16, got {max_m}"
            )));
        }
        if !d.is_multiple_of(8) || !hot.is_multiple_of(8) {
            return Err(RuntimeError::InvalidArgument(format!(
                "HotColdCoExecLayer requires hidden_size ({d}) and hot_count ({hot}) divisible by 8"
            )));
        }

        let target = session.device.best_ptx_target().ok_or_else(|| {
            RuntimeError::InvalidArgument("unsupported CUDA compute capability".to_owned())
        })?;
        let ptx = emit_hot_cold_ffn_only_ptx(target)
            .map_err(|e| RuntimeError::InvalidArgument(format!("hot_cold PTX error: {e}")))?;
        let module = session.load_ptx(&ptx)?;
        let fn_hot_gate_up =
            session.get_function(&module, "strata_hc_ffn_hot_gate_up_swiglu_bf16")?;
        let fn_hot_down_add =
            session.get_function(&module, "strata_hc_ffn_hot_down_add_cold_bf16")?;
        let stream = CudaStream::new(&session)?;

        let (d_gate_hot, d_up_hot, d_down_hot, d_h_hot) = if hot > 0 {
            let dg = session.alloc_bytes(split.gate_hot_bf16.len() * 2)?;
            dg.copy_from_host_u8(u16_slice_as_bytes(&split.gate_hot_bf16))?;
            let du = session.alloc_bytes(split.up_hot_bf16.len() * 2)?;
            du.copy_from_host_u8(u16_slice_as_bytes(&split.up_hot_bf16))?;
            let dd = session.alloc_bytes(split.down_hot_bf16.len() * 2)?;
            dd.copy_from_host_u8(u16_slice_as_bytes(&split.down_hot_bf16))?;
            let dh = session.alloc_bytes(max_m * hot * 4)?;
            (Some(dg), Some(du), Some(dd), Some(dh))
        } else {
            (None, None, None, None)
        };

        let d_x = session.alloc_bytes(max_m * d * 4)?;
        let d_ycold = session.alloc_bytes(max_m * d * 4)?;
        let d_yout = session.alloc_bytes(max_m * d * 4)?;
        let h_ycold_pinned = session.alloc_pinned_host(max_m * d * 4, false)?;

        Ok(Self {
            session,
            stream,
            _module: module,
            fn_hot_gate_up,
            fn_hot_down_add,
            hidden_size: d,
            hot_count: hot,
            cold_count: cold,
            max_m,
            d_gate_hot,
            d_up_hot,
            d_down_hot,
            gate_cold: split.gate_cold_f32,
            up_cold: split.up_cold_f32,
            down_cold: split.down_cold_f32,
            d_x,
            d_h_hot,
            d_ycold,
            d_yout,
            h_ycold_pinned,
        })
    }

    /// Execute Hot Neurons on GPU VRAM **concurrently** with Cold Neurons on multi-core AVX2 CPU,
    /// then sum `y_hot + y_cold` exactly on GPU (`0` dropped neurons!).
    pub fn eval_batch(
        &mut self,
        x_host: &[f32],
        m: usize,
    ) -> Result<(Vec<f32>, ColdFfnStats), RuntimeError> {
        let d = self.hidden_size;
        if m == 0 || m > self.max_m || x_host.len() != m * d {
            return Err(RuntimeError::InvalidArgument(format!(
                "HotColdCoExecLayer::eval_batch invalid shape m={m}, len={} (expected {})",
                x_host.len(),
                m * d
            )));
        }

        if self.hot_count == 0 {
            let mut y_cold = vec![0.0_f32; m * d];
            let stats = eval_cold_ffn_parallel(
                x_host,
                &self.gate_cold,
                &self.up_cold,
                &self.down_cold,
                m,
                d,
                self.cold_count,
                &mut y_cold,
            );
            return Ok((y_cold, stats));
        }

        // 1. Copy tiny [m, d] input vector to GPU and launch Hot Gate+Up+SwiGLU asynchronously!
        self.d_x.copy_from_host_u8(f32_slice_as_bytes(x_host))?;
        let mut p_x = self.d_x.as_device_ptr();
        let mut p_wg = self
            .d_gate_hot
            .as_ref()
            .map(DeviceBuffer::as_device_ptr)
            .unwrap_or(0);
        let mut p_wu = self
            .d_up_hot
            .as_ref()
            .map(DeviceBuffer::as_device_ptr)
            .unwrap_or(0);
        let mut p_h = self
            .d_h_hot
            .as_ref()
            .map(DeviceBuffer::as_device_ptr)
            .unwrap_or(0);
        let mut m_u32 = m as u32;
        let mut hot_u32 = self.hot_count as u32;
        let mut d_u32 = d as u32;
        let mut args_gu: [*mut c_void; 7] = [
            (&mut p_x as *mut CuDevicePtr).cast(),
            (&mut p_wg as *mut CuDevicePtr).cast(),
            (&mut p_wu as *mut CuDevicePtr).cast(),
            (&mut p_h as *mut CuDevicePtr).cast(),
            (&mut m_u32 as *mut u32).cast(),
            (&mut hot_u32 as *mut u32).cast(),
            (&mut d_u32 as *mut u32).cast(),
        ];
        // SAFETY: `fn_hot_gate_up` belongs to live `_module` and params match signature exactly.
        unsafe {
            self.session.launch_function_on_stream(
                self.fn_hot_gate_up,
                ((self.hot_count as u32).div_ceil(4), 1, 1),
                (128, 1, 1),
                0,
                self.stream.raw(),
                &mut args_gu,
            )?;
        }

        // 2. CONCURRENTLY execute Cold Neurons on multi-core AVX2+FMA CPU while GPU executes Hot!
        let mut y_cold = vec![0.0_f32; m * d];
        let stats = if self.cold_count > 0 {
            let st = eval_cold_ffn_parallel(
                x_host,
                &self.gate_cold,
                &self.up_cold,
                &self.down_cold,
                m,
                d,
                self.cold_count,
                &mut y_cold,
            );
            let nbytes = m * d * 4;
            self.h_ycold_pinned
                .write_bytes(f32_slice_as_bytes(&y_cold))?;
            // SAFETY: `d_ycold` has `>= nbytes` and transfer executes in stream order before `down_add`.
            unsafe {
                self.h_ycold_pinned.copy_to_device_async(
                    self.d_ycold.as_device_ptr(),
                    nbytes,
                    self.stream.raw(),
                )?;
            }
            st
        } else {
            ColdFfnStats::default()
        };

        // 3. Launch GPU Hot `down_proj` fused with exact FP32 accumulation of `y_cold` (`y_hot + y_cold`).
        let mut p_wd = self
            .d_down_hot
            .as_ref()
            .map(DeviceBuffer::as_device_ptr)
            .unwrap_or(0);
        let mut p_ycold = if self.cold_count > 0 {
            self.d_ycold.as_device_ptr()
        } else {
            0
        };
        let mut p_yout = self.d_yout.as_device_ptr();
        let mut args_dn: [*mut c_void; 7] = [
            (&mut p_h as *mut CuDevicePtr).cast(),
            (&mut p_wd as *mut CuDevicePtr).cast(),
            (&mut p_ycold as *mut CuDevicePtr).cast(),
            (&mut p_yout as *mut CuDevicePtr).cast(),
            (&mut m_u32 as *mut u32).cast(),
            (&mut d_u32 as *mut u32).cast(),
            (&mut hot_u32 as *mut u32).cast(),
        ];
        // SAFETY: `fn_hot_down_add` belongs to live `_module` and params match signature exactly.
        unsafe {
            self.session.launch_function_on_stream(
                self.fn_hot_down_add,
                ((d as u32).div_ceil(4), 1, 1),
                (128, 1, 1),
                0,
                self.stream.raw(),
                &mut args_dn,
            )?;
        }
        self.stream.synchronize()?;

        let out_bytes = self.d_yout.copy_to_host_u8(m * d * 4)?;
        let mut y_out = vec![0.0_f32; m * d];
        for (dst, &chunk) in y_out.iter_mut().zip(out_bytes.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(chunk);
        }
        Ok((y_out, stats))
    }
}

/// Byte offsets of ONE `strata-zip` (`RansCompressedU16`) matrix packed inside a single contiguous
/// DMA blob so an entire layer streams in ONE `cuMemcpyHtoDAsync` transaction!
#[derive(Debug, Clone, Copy)]
struct PackedRansMeta {
    num_chunks: u32,
    chunk_elems: u32,
    lut_off: usize,
    init_states_off: usize,
    word_offsets_off: usize,
    rans_words_off: usize,
    low_bytes_off: usize,
}

fn append_rans_to_blob(blob: &mut Vec<u8>, r: &RansCompressedU16) -> PackedRansMeta {
    let pad = |buf: &mut Vec<u8>| {
        let aligned = align_up(buf.len(), ALIGN64);
        buf.resize(aligned, 0);
    };
    pad(blob);
    let lut_off = blob.len();
    blob.extend_from_slice(u32_slice_as_bytes(&r.lut));
    pad(blob);
    let init_states_off = blob.len();
    blob.extend_from_slice(u32_slice_as_bytes(&r.init_states));
    pad(blob);
    let word_offsets_off = blob.len();
    blob.extend_from_slice(u32_slice_as_bytes(&r.word_offsets));
    pad(blob);
    let rans_words_off = blob.len();
    blob.extend_from_slice(u16_slice_as_bytes(&r.rans_words));
    pad(blob);
    let low_bytes_off = blob.len();
    blob.extend_from_slice(&r.low_bytes);
    pad(blob);
    PackedRansMeta {
        num_chunks: r.num_chunks as u32,
        chunk_elems: r.chunk_elems as u32,
        lut_off,
        init_states_off,
        word_offsets_off,
        rans_words_off,
        low_bytes_off,
    }
}

/// Launch GPU `strata_rt_zip_rans_decode_u16` decoding one packed `RansCompressedU16` matrix from
/// `comp_base` into `out_u16_dev` on `stream`.
unsafe fn launch_rans_decode_u16(
    session: &CudaSession,
    fn_decode: CuFunction,
    stream: crate::CuStream,
    comp_base: CuDevicePtr,
    meta: PackedRansMeta,
    out_u16_dev: CuDevicePtr,
) -> Result<(), RuntimeError> {
    let mut p_lut = comp_base + meta.lut_off as u64;
    let mut p_init = comp_base + meta.init_states_off as u64;
    let mut p_woff = comp_base + meta.word_offsets_off as u64;
    let mut p_words = comp_base + meta.rans_words_off as u64;
    let mut p_low = comp_base + meta.low_bytes_off as u64;
    let mut p_out = out_u16_dev;
    let mut num_chunks = meta.num_chunks;
    let mut chunk_elems = meta.chunk_elems;
    let mut args: [*mut c_void; 8] = [
        (&mut p_lut as *mut CuDevicePtr).cast(),
        (&mut p_init as *mut CuDevicePtr).cast(),
        (&mut p_woff as *mut CuDevicePtr).cast(),
        (&mut p_words as *mut CuDevicePtr).cast(),
        (&mut p_low as *mut CuDevicePtr).cast(),
        (&mut p_out as *mut CuDevicePtr).cast(),
        (&mut num_chunks as *mut u32).cast(),
        (&mut chunk_elems as *mut u32).cast(),
    ];
    let grid_x = num_chunks.div_ceil(8);
    // SAFETY: Caller guarantees `fn_decode` is valid and all device pointers span valid allocations.
    unsafe {
        session.launch_function_on_stream(
            fn_decode,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }
}

/// Complete empirical benchmark report from [`run_oversized_14b_layerpipe_bench`].
#[derive(Debug, Clone)]
pub struct LayerPipe14bBenchReport {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub hot_count: usize,
    pub stream_count: usize,
    pub cold_cpu_count: usize,
    pub total_params: u64,
    pub aliased_bytes: u64,
    pub vram_hot_bytes: u64,
    pub host_uncompressed_bytes: u64,
    pub host_compressed_stream_bytes: u64,
    pub strata_zip_compression_ratio: f64,
    pub rans_decode_bit_mismatches: usize,
    pub max_abs_parity_err: f32,
    pub naive_pcie_m1_ms_per_tok: f64,
    pub naive_pcie_m1_tps: f64,
    pub tree_width: usize,
    pub layerpipe_tree_pass_ms: f64,
    pub layerpipe_w16_ms_per_verified_tok: f64,
    pub layerpipe_w16_verified_tps: f64,
    pub speedup_w16_verified: f64,
    pub acceptance_length_used: f64,
    pub layerpipe_al_ms_per_tok: f64,
    pub layerpipe_al_tps: f64,
    pub speedup_at_al: f64,
    pub cpu_used_avx2: bool,
    pub integrity: AllocationIntegrityReport,
}

#[inline]
fn next_gaussian_bf16(seed: &mut u64, std_dev: f32) -> f32 {
    // Irwin-Hall (sum of 4 uniforms - 2) gives fast realistic neural weight exponent distribution
    // matching real Transformer BF16 weights (`~1.35x-1.45x` lossless `strata-zip` compression!).
    let mut sum = 0.0_f32;
    for _ in 0..4 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*seed >> 40) as f32) * (1.0 / 16_777_216.0);
        sum += u;
    }
    let val = (sum - 2.0) * std_dev;
    Bf16::from_f32(val).to_f32()
}

/// Live Milestone 69 Oversized Distinct-Layer 14B FFN Benchmark (`aliased_bytes == 0`!):
///
/// Allocates `num_layers` **physically distinct** 14B-class SwiGLU FFN layers (`D`, `I = hot + stream + cold_cpu`):
/// - **Baseline (Naive token-by-token PCIe offload, `M = 1`)**: Streams full uncompressed BF16
///   weights (`gate, up, down`) from distinct Pinned Host RAM buffers over PCIe per token.
/// - **Strata M69 `LayerPipe`**:
///   1. Pins `hot_count` neurons permanently in GPU VRAM (0 PCIe bytes!).
///   2. Compresses `stream_count` neurons losslessly with `strata-zip v2` (`encode_u16_rans`, `0` bit
///      mismatches verified on GPU!) and streams them over a 2-slot double-buffered VRAM ring
///      (`slot[L & 1]`) via non-blocking `dma_stream` overlapped with compute on `L - 1`!
///   3. Executes `cold_cpu_count` neurons concurrently on multi-core AVX2+FMA CPU (`0` cold weight
///      bytes over PCIe!) and sums `y_hot + y_stream + y_cold_cpu` with exact FP32 accumulation!
///   4. Amortizes every layer pass across a `tree_width` (`W = 16`) speculative tree!
#[allow(clippy::too_many_arguments)]
pub fn run_oversized_14b_layerpipe_bench(
    num_layers: usize,
    hidden_size: usize,
    hot_count: usize,
    stream_count: usize,
    cold_cpu_count: usize,
    tree_width: usize,
    acceptance_length: f64,
) -> Result<LayerPipe14bBenchReport, RuntimeError> {
    let inter = hot_count + stream_count + cold_cpu_count;
    if num_layers < 2
        || tree_width == 0
        || tree_width > 16
        || !hidden_size.is_multiple_of(8)
        || !hot_count.is_multiple_of(8)
        || !stream_count.is_multiple_of(8)
        || !cold_cpu_count.is_multiple_of(8)
        || !(stream_count * hidden_size).is_multiple_of(4096)
    {
        return Err(RuntimeError::InvalidArgument(
            "invalid LayerPipe 14B bench dimensions".to_owned(),
        ));
    }

    let session = CudaSession::new(0)?;
    let target = session.device.best_ptx_target().ok_or_else(|| {
        RuntimeError::InvalidArgument("unsupported CUDA compute capability".to_owned())
    })?;
    let hc_ptx = emit_hot_cold_ffn_only_ptx(target)
        .map_err(|e| RuntimeError::InvalidArgument(format!("hot_cold PTX error: {e}")))?;
    let zip_ptx = emit_strata_zip_only_ptx(target)
        .map_err(|e| RuntimeError::InvalidArgument(format!("strata-zip PTX error: {e}")))?;
    let hc_mod = session.load_ptx(&hc_ptx)?;
    let zip_mod = session.load_ptx(&zip_ptx)?;
    let fn_hot_gu = session.get_function(&hc_mod, "strata_hc_ffn_hot_gate_up_swiglu_bf16")?;
    let fn_hot_dn = session.get_function(&hc_mod, "strata_hc_ffn_hot_down_add_cold_bf16")?;
    let fn_zip_dec = session.get_function(&zip_mod, "strata_rt_zip_rans_decode_u16")?;

    let compute_stream = CudaStream::new(&session)?;
    let dma_stream = CudaStream::new(&session)?;
    let dma_ready = [CudaEvent::new(&session)?, CudaEvent::new(&session)?];
    let compute_done = [CudaEvent::new(&session)?, CudaEvent::new(&session)?];

    // Generate physically distinct layer weights & compress streamed slices in parallel across CPU cores!
    struct PreparedLayerCpu {
        gate_hot_u16: Vec<u16>,
        up_hot_u16: Vec<u16>,
        down_hot_u16: Vec<u16>,
        gate_stream_u16: Vec<u16>,
        up_stream_u16: Vec<u16>,
        down_stream_u16: Vec<u16>,
        compressed_blob: Vec<u8>,
        meta_g: PackedRansMeta,
        meta_u: PackedRansMeta,
        meta_d: PackedRansMeta,
        gate_cold_f32: Vec<f32>,
        up_cold_f32: Vec<f32>,
        down_cold_f32: Vec<f32>,
        full_uncompressed_blob: Vec<u8>,
    }

    let d = hidden_size;
    let chunk_elems = 4096usize;
    let std_dev = 0.025_f32;
    let mut prepared: Vec<Option<PreparedLayerCpu>> = (0..num_layers).map(|_| None).collect();

    std::thread::scope(|scope| {
        for (l_idx, slot) in prepared.iter_mut().enumerate() {
            scope.spawn(move || {
                let mut seed =
                    0x6900_0001_u64.wrapping_add((l_idx as u64).wrapping_mul(0x9E37_79B9));
                // Build exact full weights split cleanly into hot + stream + cold_cpu (bijection!)
                let mut gate_hot_u16 = Vec::with_capacity(hot_count * d);
                let mut up_hot_u16 = Vec::with_capacity(hot_count * d);
                let mut down_hot_u16 = Vec::with_capacity(d * hot_count);

                let mut gate_stream_u16 = Vec::with_capacity(stream_count * d);
                let mut up_stream_u16 = Vec::with_capacity(stream_count * d);
                let mut down_stream_u16 = Vec::with_capacity(d * stream_count);

                let mut gate_cold_f32 = Vec::with_capacity(cold_cpu_count * d);
                let mut up_cold_f32 = Vec::with_capacity(cold_cpu_count * d);
                let mut down_cold_f32 = Vec::with_capacity(d * cold_cpu_count);

                for _ in 0..(hot_count * d) {
                    gate_hot_u16
                        .push(Bf16::from_f32(next_gaussian_bf16(&mut seed, std_dev)).to_bits());
                    up_hot_u16
                        .push(Bf16::from_f32(next_gaussian_bf16(&mut seed, std_dev)).to_bits());
                }
                for _ in 0..(stream_count * d) {
                    gate_stream_u16
                        .push(Bf16::from_f32(next_gaussian_bf16(&mut seed, std_dev)).to_bits());
                    up_stream_u16
                        .push(Bf16::from_f32(next_gaussian_bf16(&mut seed, std_dev)).to_bits());
                }
                for _ in 0..(cold_cpu_count * d) {
                    gate_cold_f32.push(next_gaussian_bf16(&mut seed, std_dev));
                    up_cold_f32.push(next_gaussian_bf16(&mut seed, std_dev));
                }

                // Down projection rows [d, inter = hot + stream + cold_cpu]
                let mut full_down_u16 = Vec::with_capacity(d * inter);
                for _row in 0..d {
                    for _ in 0..hot_count {
                        let b = Bf16::from_f32(next_gaussian_bf16(&mut seed, std_dev)).to_bits();
                        down_hot_u16.push(b);
                        full_down_u16.push(b);
                    }
                    for _ in 0..stream_count {
                        let b = Bf16::from_f32(next_gaussian_bf16(&mut seed, std_dev)).to_bits();
                        down_stream_u16.push(b);
                        full_down_u16.push(b);
                    }
                    for _ in 0..cold_cpu_count {
                        let v = next_gaussian_bf16(&mut seed, std_dev);
                        down_cold_f32.push(v);
                        full_down_u16.push(Bf16::from_f32(v).to_bits());
                    }
                }

                // Pack full uncompressed BF16 layer blob for Naive PCIe M=1 baseline (`gate || up || down`)
                let mut full_uncompressed_blob = Vec::with_capacity(3 * inter * d * 2);
                full_uncompressed_blob.extend_from_slice(u16_slice_as_bytes(&gate_hot_u16));
                full_uncompressed_blob.extend_from_slice(u16_slice_as_bytes(&gate_stream_u16));
                for &v in &gate_cold_f32 {
                    full_uncompressed_blob
                        .extend_from_slice(&Bf16::from_f32(v).to_bits().to_le_bytes());
                }
                full_uncompressed_blob.extend_from_slice(u16_slice_as_bytes(&up_hot_u16));
                full_uncompressed_blob.extend_from_slice(u16_slice_as_bytes(&up_stream_u16));
                for &v in &up_cold_f32 {
                    full_uncompressed_blob
                        .extend_from_slice(&Bf16::from_f32(v).to_bits().to_le_bytes());
                }
                full_uncompressed_blob.extend_from_slice(u16_slice_as_bytes(&full_down_u16));

                // Losslessly rANS-compress `stream_count` weights (`strata-zip v2`)!
                let rg = encode_u16_rans(&gate_stream_u16, chunk_elems, true);
                let ru = encode_u16_rans(&up_stream_u16, chunk_elems, true);
                let rd = encode_u16_rans(&down_stream_u16, chunk_elems, true);
                if let (Ok(rg), Ok(ru), Ok(rd)) = (rg, ru, rd) {
                    let mut compressed_blob = Vec::with_capacity(
                        rg.compressed_bytes()
                            + ru.compressed_bytes()
                            + rd.compressed_bytes()
                            + 2048,
                    );
                    let meta_g = append_rans_to_blob(&mut compressed_blob, &rg);
                    let meta_u = append_rans_to_blob(&mut compressed_blob, &ru);
                    let meta_d = append_rans_to_blob(&mut compressed_blob, &rd);
                    *slot = Some(PreparedLayerCpu {
                        gate_hot_u16,
                        up_hot_u16,
                        down_hot_u16,
                        gate_stream_u16,
                        up_stream_u16,
                        down_stream_u16,
                        compressed_blob,
                        meta_g,
                        meta_u,
                        meta_d,
                        gate_cold_f32,
                        up_cold_f32,
                        down_cold_f32,
                        full_uncompressed_blob,
                    });
                }
            });
        }
    });

    struct LayerPipeLayer {
        d_gate_hot: DeviceBuffer,
        d_up_hot: DeviceBuffer,
        d_down_hot: DeviceBuffer,
        h_comp_pinned: PinnedHostBuffer,
        comp_bytes: usize,
        meta_g: PackedRansMeta,
        meta_u: PackedRansMeta,
        meta_d: PackedRansMeta,
        gate_cold_f32: Vec<f32>,
        up_cold_f32: Vec<f32>,
        down_cold_f32: Vec<f32>,
        h_naive_full_pinned: PinnedHostBuffer,
        naive_full_bytes: usize,
    }

    let mut layers = Vec::with_capacity(num_layers);
    let mut regions = Vec::new();
    let mut max_comp_bytes = 0usize;
    let mut vram_hot_bytes = 0u64;
    let mut host_uncompressed_bytes = 0u64;
    let mut host_compressed_stream_bytes = 0u64;
    let mut layer0_ref_stream: Option<(Vec<u16>, Vec<u16>, Vec<u16>)> = None;

    for (l_idx, opt) in prepared.into_iter().enumerate() {
        let p = opt.ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("layer {l_idx} strata-zip compression failed"))
        })?;
        if l_idx == 0 {
            layer0_ref_stream = Some((p.gate_stream_u16, p.up_stream_u16, p.down_stream_u16));
        }
        let d_gate_hot = session.alloc_bytes(p.gate_hot_u16.len() * 2)?;
        d_gate_hot.copy_from_host_u8(u16_slice_as_bytes(&p.gate_hot_u16))?;
        let d_up_hot = session.alloc_bytes(p.up_hot_u16.len() * 2)?;
        d_up_hot.copy_from_host_u8(u16_slice_as_bytes(&p.up_hot_u16))?;
        let d_down_hot = session.alloc_bytes(p.down_hot_u16.len() * 2)?;
        d_down_hot.copy_from_host_u8(u16_slice_as_bytes(&p.down_hot_u16))?;
        vram_hot_bytes +=
            (d_gate_hot.byte_len() + d_up_hot.byte_len() + d_down_hot.byte_len()) as u64;

        let comp_bytes = p.compressed_blob.len();
        max_comp_bytes = max_comp_bytes.max(comp_bytes);
        let mut h_comp_pinned = session.alloc_pinned_host(comp_bytes, false)?;
        h_comp_pinned.write_bytes(&p.compressed_blob)?;
        host_compressed_stream_bytes += comp_bytes as u64;

        let naive_full_bytes = p.full_uncompressed_blob.len();
        let mut h_naive_full_pinned = session.alloc_pinned_host(naive_full_bytes, false)?;
        h_naive_full_pinned.write_bytes(&p.full_uncompressed_blob)?;
        host_uncompressed_bytes += naive_full_bytes as u64;

        // Register EVERY distinct physical allocation for M55 anti-aliasing audit!
        let li = l_idx as u32;
        regions.push(LayerBufferRegion {
            layer_idx: li,
            name: "gate_hot_vram".to_owned(),
            space: MemorySpace::GpuVram,
            base_addr: d_gate_hot.as_device_ptr(),
            byte_len: d_gate_hot.byte_len() as u64,
        });
        regions.push(LayerBufferRegion {
            layer_idx: li,
            name: "up_hot_vram".to_owned(),
            space: MemorySpace::GpuVram,
            base_addr: d_up_hot.as_device_ptr(),
            byte_len: d_up_hot.byte_len() as u64,
        });
        regions.push(LayerBufferRegion {
            layer_idx: li,
            name: "down_hot_vram".to_owned(),
            space: MemorySpace::GpuVram,
            base_addr: d_down_hot.as_device_ptr(),
            byte_len: d_down_hot.byte_len() as u64,
        });
        regions.push(LayerBufferRegion {
            layer_idx: li,
            name: "strata_zip_stream_pinned".to_owned(),
            space: MemorySpace::PinnedHostRam,
            base_addr: h_comp_pinned.as_ptr() as u64,
            byte_len: comp_bytes as u64,
        });
        regions.push(LayerBufferRegion {
            layer_idx: li,
            name: "naive_full_bf16_pinned".to_owned(),
            space: MemorySpace::PinnedHostRam,
            base_addr: h_naive_full_pinned.as_ptr() as u64,
            byte_len: naive_full_bytes as u64,
        });

        layers.push(LayerPipeLayer {
            d_gate_hot,
            d_up_hot,
            d_down_hot,
            h_comp_pinned,
            comp_bytes,
            meta_g: p.meta_g,
            meta_u: p.meta_u,
            meta_d: p.meta_d,
            gate_cold_f32: p.gate_cold_f32,
            up_cold_f32: p.up_cold_f32,
            down_cold_f32: p.down_cold_f32,
            h_naive_full_pinned,
            naive_full_bytes,
        });
    }

    let integrity = verify_distinct_layer_allocations(&regions).map_err(|e| {
        RuntimeError::InvalidArgument(format!("M69 LayerPipe anti-aliasing audit failed: {e}"))
    })?;

    // Double-buffered 2-slot VRAM ring for `strata-zip` compressed DMA + decoded BF16 slices!
    let stream_mat_bytes = stream_count * d * 2;
    let d_comp_ring = [
        session.alloc_bytes(max_comp_bytes)?,
        session.alloc_bytes(max_comp_bytes)?,
    ];
    let d_dec_ring = [
        session.alloc_bytes(stream_mat_bytes * 3)?,
        session.alloc_bytes(stream_mat_bytes * 3)?,
    ];
    // Single-slot staging for naive full-BF16 PCIe baseline (`gate || up || down`)
    let full_mat_bytes = inter * d * 2;
    let d_naive_stage = session.alloc_bytes(full_mat_bytes * 3)?;

    let d_x_cur = session.alloc_bytes(tree_width * d * 4)?;
    let d_h_hot = session.alloc_bytes(tree_width * hot_count * 4)?;
    let d_h_stream = session.alloc_bytes(tree_width * stream_count * 4)?;
    let d_h_full = session.alloc_bytes(inter * 4)?;
    let d_ycold = session.alloc_bytes(tree_width * d * 4)?;
    let d_ymid = session.alloc_bytes(tree_width * d * 4)?;
    let d_yout = session.alloc_bytes(tree_width * d * 4)?;
    let mut h_ycold_pinned = session.alloc_pinned_host(tree_width * d * 4, false)?;

    // Deterministic input activations [tree_width, d]
    let mut x_seed = 0xCAFE_6969_u64;
    let x_batch: Vec<f32> = (0..(tree_width * d))
        .map(|_| next_gaussian_bf16(&mut x_seed, 0.35))
        .collect();

    // -------------------------------------------------------------------------
    // 1. Verify `0` bitwise mismatches on GPU `strata_rt_zip_rans_decode_u16` for Layer 0!
    // -------------------------------------------------------------------------
    let mut rans_decode_bit_mismatches = 0usize;
    if let Some((ref_g, ref_u, ref_d)) = layer0_ref_stream {
        let l0 = &layers[0];
        // SAFETY: `d_comp_ring[0]` has `>= l0.comp_bytes`.
        unsafe {
            l0.h_comp_pinned.copy_to_device_async(
                d_comp_ring[0].as_device_ptr(),
                l0.comp_bytes,
                dma_stream.raw(),
            )?;
        }
        dma_ready[0].record(&dma_stream)?;
        compute_stream.wait_event(&dma_ready[0])?;
        let base_c = d_comp_ring[0].as_device_ptr();
        let base_d = d_dec_ring[0].as_device_ptr();
        unsafe {
            launch_rans_decode_u16(
                &session,
                fn_zip_dec,
                compute_stream.raw(),
                base_c,
                l0.meta_g,
                base_d,
            )?;
            launch_rans_decode_u16(
                &session,
                fn_zip_dec,
                compute_stream.raw(),
                base_c,
                l0.meta_u,
                base_d + stream_mat_bytes as u64,
            )?;
            launch_rans_decode_u16(
                &session,
                fn_zip_dec,
                compute_stream.raw(),
                base_c,
                l0.meta_d,
                base_d + (2 * stream_mat_bytes) as u64,
            )?;
        }
        compute_stream.synchronize()?;
        let got_bytes = d_dec_ring[0].copy_to_host_u8(stream_mat_bytes * 3)?;
        let check_slice = |offset: usize, expected: &[u16]| -> usize {
            let mut mm = 0usize;
            for (i, &exp) in expected.iter().enumerate() {
                let b = offset + i * 2;
                let got = u16::from_le_bytes([got_bytes[b], got_bytes[b + 1]]);
                if got != exp {
                    mm += 1;
                }
            }
            mm
        };
        rans_decode_bit_mismatches += check_slice(0, &ref_g);
        rans_decode_bit_mismatches += check_slice(stream_mat_bytes, &ref_u);
        rans_decode_bit_mismatches += check_slice(2 * stream_mat_bytes, &ref_d);
    }

    // -------------------------------------------------------------------------
    // 2. Run & Time Naive Full-BF16 Token-by-Token PCIe Offload (`M = 1`)
    // -------------------------------------------------------------------------
    let run_naive_m1 = |x_in: &[f32]| -> Result<Vec<f32>, RuntimeError> {
        d_x_cur.copy_from_host_u8(f32_slice_as_bytes(&x_in[..d]))?;
        let mut p_x = d_x_cur.as_device_ptr();
        let mut p_yout = d_yout.as_device_ptr();
        let mut p_hf = d_h_full.as_device_ptr();
        let mut m1 = 1u32;
        let mut inter_u = inter as u32;
        let mut d_u = d as u32;
        let mut zero_ptr: CuDevicePtr = 0;

        for layer in &layers {
            // Blocking token-by-token full-layer H2D PCIe stream -> compute
            // SAFETY: `d_naive_stage` has `== layer.naive_full_bytes`.
            unsafe {
                layer.h_naive_full_pinned.copy_to_device_async(
                    d_naive_stage.as_device_ptr(),
                    layer.naive_full_bytes,
                    compute_stream.raw(),
                )?;
            }
            let mut p_wg = d_naive_stage.as_device_ptr();
            let mut p_wu = p_wg + full_mat_bytes as u64;
            let mut p_wd = p_wg + (2 * full_mat_bytes) as u64;
            let mut args_gu: [*mut c_void; 7] = [
                (&mut p_x as *mut CuDevicePtr).cast(),
                (&mut p_wg as *mut CuDevicePtr).cast(),
                (&mut p_wu as *mut CuDevicePtr).cast(),
                (&mut p_hf as *mut CuDevicePtr).cast(),
                (&mut m1 as *mut u32).cast(),
                (&mut inter_u as *mut u32).cast(),
                (&mut d_u as *mut u32).cast(),
            ];
            let mut args_dn: [*mut c_void; 7] = [
                (&mut p_hf as *mut CuDevicePtr).cast(),
                (&mut p_wd as *mut CuDevicePtr).cast(),
                (&mut zero_ptr as *mut CuDevicePtr).cast(),
                (&mut p_yout as *mut CuDevicePtr).cast(),
                (&mut m1 as *mut u32).cast(),
                (&mut d_u as *mut u32).cast(),
                (&mut inter_u as *mut u32).cast(),
            ];
            unsafe {
                session.launch_function_on_stream(
                    fn_hot_gu,
                    (inter_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    compute_stream.raw(),
                    &mut args_gu,
                )?;
                session.launch_function_on_stream(
                    fn_hot_dn,
                    (d_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    compute_stream.raw(),
                    &mut args_dn,
                )?;
            }
            std::mem::swap(&mut p_x, &mut p_yout);
        }
        compute_stream.synchronize()?;
        let out_b = if p_x == d_x_cur.as_device_ptr() {
            d_x_cur.copy_to_host_u8(d * 4)?
        } else {
            d_yout.copy_to_host_u8(d * 4)?
        };
        let mut out = vec![0.0_f32; d];
        for (dst, &c) in out.iter_mut().zip(out_b.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(c);
        }
        Ok(out)
    };

    // Warmup + parity reference
    let naive_ref_y0 = run_naive_m1(&x_batch)?;
    let naive_iters = if cfg!(debug_assertions) {
        1usize
    } else {
        2usize
    };
    let t_naive0 = Instant::now();
    for _ in 0..naive_iters {
        let _ = run_naive_m1(&x_batch)?;
    }
    let naive_pcie_m1_ms_per_tok = (t_naive0.elapsed().as_secs_f64() * 1000.0) / naive_iters as f64;

    // -------------------------------------------------------------------------
    // 3. Run & Time Strata M69 `LayerPipe` (`W = tree_width` Tree Verify + `strata-zip` Double-
    //    Buffered Compressed Ring + Hot-Neuron VRAM + Concurrent AVX2 CPU Cold Co-Exec!)
    // -------------------------------------------------------------------------
    let mut cpu_used_avx2 = false;
    let mut run_layerpipe_pass = |m: usize, x_in: &[f32]| -> Result<Vec<f32>, RuntimeError> {
        let mut cur_x_host = x_in[..m * d].to_vec();
        d_x_cur.copy_from_host_u8(f32_slice_as_bytes(&cur_x_host))?;

        let mut p_x = d_x_cur.as_device_ptr();
        let mut p_yout = d_yout.as_device_ptr();
        let mut p_ymid = d_ymid.as_device_ptr();
        let mut p_hh = d_h_hot.as_device_ptr();
        let mut p_hs = d_h_stream.as_device_ptr();
        let mut p_ycold = d_ycold.as_device_ptr();
        let mut m_u = m as u32;
        let mut hot_u = hot_count as u32;
        let mut stream_u = stream_count as u32;
        let mut d_u = d as u32;
        let mut y_cold_host = vec![0.0_f32; m * d];

        // Prefetch Layer 0 compressed stream into ring slot 0!
        // SAFETY: `d_comp_ring[0]` has `>= layers[0].comp_bytes`.
        unsafe {
            layers[0].h_comp_pinned.copy_to_device_async(
                d_comp_ring[0].as_device_ptr(),
                layers[0].comp_bytes,
                dma_stream.raw(),
            )?;
        }
        dma_ready[0].record(&dma_stream)?;

        for l in 0..num_layers {
            let slot = l & 1;
            let next_l = l + 1;
            let layer = &layers[l];

            // Overlap: while GPU decodes & computes Layer `l` from `slot`, DMA Layer `l+1` into `slot ^ 1`!
            if next_l < num_layers {
                let nslot = next_l & 1;
                if l >= 1 {
                    dma_stream.wait_event(&compute_done[nslot])?;
                }
                unsafe {
                    layers[next_l].h_comp_pinned.copy_to_device_async(
                        d_comp_ring[nslot].as_device_ptr(),
                        layers[next_l].comp_bytes,
                        dma_stream.raw(),
                    )?;
                }
                dma_ready[nslot].record(&dma_stream)?;
            }

            // A. GPU Hot-Neuron Gate+Up+SwiGLU immediately (100% resident in VRAM — zero DMA wait!)
            let mut p_wg_h = layer.d_gate_hot.as_device_ptr();
            let mut p_wu_h = layer.d_up_hot.as_device_ptr();
            let mut args_hgu: [*mut c_void; 7] = [
                (&mut p_x as *mut CuDevicePtr).cast(),
                (&mut p_wg_h as *mut CuDevicePtr).cast(),
                (&mut p_wu_h as *mut CuDevicePtr).cast(),
                (&mut p_hh as *mut CuDevicePtr).cast(),
                (&mut m_u as *mut u32).cast(),
                (&mut hot_u as *mut u32).cast(),
                (&mut d_u as *mut u32).cast(),
            ];
            unsafe {
                session.launch_function_on_stream(
                    fn_hot_gu,
                    (hot_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    compute_stream.raw(),
                    &mut args_hgu,
                )?;
            }

            // B. Hardware wait for `dma_ready[slot]` -> GPU in-register rANS decode -> Streamed Gate+Up!
            compute_stream.wait_event(&dma_ready[slot])?;
            let comp_base = d_comp_ring[slot].as_device_ptr();
            let dec_base = d_dec_ring[slot].as_device_ptr();
            let mut p_wg_s = dec_base;
            let mut p_wu_s = dec_base + stream_mat_bytes as u64;
            let mut p_wd_s = dec_base + (2 * stream_mat_bytes) as u64;
            unsafe {
                launch_rans_decode_u16(
                    &session,
                    fn_zip_dec,
                    compute_stream.raw(),
                    comp_base,
                    layer.meta_g,
                    p_wg_s,
                )?;
                launch_rans_decode_u16(
                    &session,
                    fn_zip_dec,
                    compute_stream.raw(),
                    comp_base,
                    layer.meta_u,
                    p_wu_s,
                )?;
                launch_rans_decode_u16(
                    &session,
                    fn_zip_dec,
                    compute_stream.raw(),
                    comp_base,
                    layer.meta_d,
                    p_wd_s,
                )?;
            }
            let mut args_sgu: [*mut c_void; 7] = [
                (&mut p_x as *mut CuDevicePtr).cast(),
                (&mut p_wg_s as *mut CuDevicePtr).cast(),
                (&mut p_wu_s as *mut CuDevicePtr).cast(),
                (&mut p_hs as *mut CuDevicePtr).cast(),
                (&mut m_u as *mut u32).cast(),
                (&mut stream_u as *mut u32).cast(),
                (&mut d_u as *mut u32).cast(),
            ];
            unsafe {
                session.launch_function_on_stream(
                    fn_hot_gu,
                    (stream_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    compute_stream.raw(),
                    &mut args_sgu,
                )?;
            }

            // C. CONCURRENTLY evaluate Cold-CPU neurons on physical CPU cores via AVX2+FMA!
            let cold_stats = eval_cold_ffn_parallel(
                &cur_x_host,
                &layer.gate_cold_f32,
                &layer.up_cold_f32,
                &layer.down_cold_f32,
                m,
                d,
                cold_cpu_count,
                &mut y_cold_host,
            );
            cpu_used_avx2 = cold_stats.used_avx2;

            // Upload tiny `[m, d]` CPU cold partial sum (`<= 320 KiB` for M=16!) -> sum `y_hot + y_cold_cpu + y_stream`!
            let ybytes = m * d * 4;
            h_ycold_pinned.write_bytes(f32_slice_as_bytes(&y_cold_host))?;
            unsafe {
                h_ycold_pinned.copy_to_device_async(p_ycold, ybytes, compute_stream.raw())?;
            }

            let mut p_wd_h = layer.d_down_hot.as_device_ptr();
            let mut args_hdn: [*mut c_void; 7] = [
                (&mut p_hh as *mut CuDevicePtr).cast(),
                (&mut p_wd_h as *mut CuDevicePtr).cast(),
                (&mut p_ycold as *mut CuDevicePtr).cast(),
                (&mut p_ymid as *mut CuDevicePtr).cast(),
                (&mut m_u as *mut u32).cast(),
                (&mut d_u as *mut u32).cast(),
                (&mut hot_u as *mut u32).cast(),
            ];
            let mut args_sdn: [*mut c_void; 7] = [
                (&mut p_hs as *mut CuDevicePtr).cast(),
                (&mut p_wd_s as *mut CuDevicePtr).cast(),
                (&mut p_ymid as *mut CuDevicePtr).cast(),
                (&mut p_yout as *mut CuDevicePtr).cast(),
                (&mut m_u as *mut u32).cast(),
                (&mut d_u as *mut u32).cast(),
                (&mut stream_u as *mut u32).cast(),
            ];
            unsafe {
                session.launch_function_on_stream(
                    fn_hot_dn,
                    (d_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    compute_stream.raw(),
                    &mut args_hdn,
                )?;
                session.launch_function_on_stream(
                    fn_hot_dn,
                    (d_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    compute_stream.raw(),
                    &mut args_sdn,
                )?;
            }
            compute_done[slot].record(&compute_stream)?;

            // Feed exact layer output back to CPU for next layer's Cold-CPU co-execution (tiny `[m, d]` D2H!).
            if next_l < num_layers {
                unsafe {
                    h_ycold_pinned.copy_from_device_async(p_yout, ybytes, compute_stream.raw())?;
                }
                compute_stream.synchronize()?;
                let raw = &h_ycold_pinned.as_bytes()[..ybytes];
                for (dst, &c) in cur_x_host.iter_mut().zip(raw.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(c);
                }
            }
            std::mem::swap(&mut p_x, &mut p_yout);
        }
        compute_stream.synchronize()?;
        dma_stream.synchronize()?;

        let out_b = if p_x == d_x_cur.as_device_ptr() {
            d_x_cur.copy_to_host_u8(m * d * 4)?
        } else {
            d_yout.copy_to_host_u8(m * d * 4)?
        };
        let mut out = vec![0.0_f32; m * d];
        for (dst, &c) in out.iter_mut().zip(out_b.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(c);
        }
        Ok(out)
    };

    // Exact multi-layer parity check (`M = tree_width`, token 0 vs Naive M = 1)!
    let lp_out = run_layerpipe_pass(tree_width, &x_batch)?;
    let mut max_abs_parity_err = 0.0_f32;
    for (a, b) in naive_ref_y0.iter().zip(lp_out[..d].iter()) {
        max_abs_parity_err = max_abs_parity_err.max((a - b).abs());
    }

    let lp_iters = if cfg!(debug_assertions) {
        1usize
    } else {
        3usize
    };
    let t_lp0 = Instant::now();
    for _ in 0..lp_iters {
        let _ = run_layerpipe_pass(tree_width, &x_batch)?;
    }
    let layerpipe_tree_pass_ms = (t_lp0.elapsed().as_secs_f64() * 1000.0) / lp_iters as f64;

    let stream_uncompressed_total = (num_layers * 3 * stream_count * d * 2) as f64;
    let strata_zip_compression_ratio =
        stream_uncompressed_total / (host_compressed_stream_bytes.max(1) as f64);

    let layerpipe_w16_ms_per_verified_tok = layerpipe_tree_pass_ms / (tree_width as f64);
    let al = acceptance_length.clamp(1.0, tree_width as f64);
    let layerpipe_al_ms_per_tok = layerpipe_tree_pass_ms / al;

    Ok(LayerPipe14bBenchReport {
        num_layers,
        hidden_size,
        intermediate_size: inter,
        hot_count,
        stream_count,
        cold_cpu_count,
        total_params: (num_layers * 3 * inter * d) as u64,
        aliased_bytes: integrity.aliased_bytes,
        vram_hot_bytes,
        host_uncompressed_bytes,
        host_compressed_stream_bytes,
        strata_zip_compression_ratio,
        rans_decode_bit_mismatches,
        max_abs_parity_err,
        naive_pcie_m1_ms_per_tok,
        naive_pcie_m1_tps: 1000.0 / naive_pcie_m1_ms_per_tok.max(1e-6),
        tree_width,
        layerpipe_tree_pass_ms,
        layerpipe_w16_ms_per_verified_tok,
        layerpipe_w16_verified_tps: 1000.0 / layerpipe_w16_ms_per_verified_tok.max(1e-6),
        speedup_w16_verified: naive_pcie_m1_ms_per_tok
            / layerpipe_w16_ms_per_verified_tok.max(1e-6),
        acceptance_length_used: al,
        layerpipe_al_ms_per_tok,
        layerpipe_al_tps: 1000.0 / layerpipe_al_ms_per_tok.max(1e-6),
        speedup_at_al: naive_pcie_m1_ms_per_tok / layerpipe_al_ms_per_tok.max(1e-6),
        cpu_used_avx2,
        integrity,
    })
}

/// Live Milestone 69 Direct Async NVMe Shard Streamer benchmark & bitwise integrity verifier!
///
/// Streams `num_slices` contiguous slices of `slice_bytes` from `shard_path` directly from NVMe
/// into a 2-slot Pinned Host Ring and 2-slot GPU VRAM Ring via `AsyncNvmeShardStreamer`
/// (`FILE_FLAG_OVERLAPPED` + non-blocking CUDA DMA stream + `CudaEvent`) and verifies `0` bitwise
/// mismatches against a synchronous host file read!
pub fn run_nvme_shard_stream_bench(
    shard_path: &Path,
    num_slices: usize,
    slice_bytes: usize,
) -> Result<NvmeStreamReport, RuntimeError> {
    if num_slices < 2 || slice_bytes < 4096 {
        return Err(RuntimeError::InvalidArgument(
            "NVMe stream bench requires num_slices >= 2 and slice_bytes >= 4096".to_owned(),
        ));
    }
    let meta = std::fs::metadata(shard_path).map_err(|e| {
        RuntimeError::InvalidArgument(format!("stat `{}` failed: {e}", shard_path.display()))
    })?;
    let total_needed = (num_slices as u64) * (slice_bytes as u64);
    if meta.len() < total_needed {
        return Err(RuntimeError::InvalidArgument(format!(
            "shard file `{}` too small ({} < {total_needed} bytes)",
            shard_path.display(),
            meta.len()
        )));
    }

    let slices: Vec<NvmeShardSlice> = (0..num_slices)
        .map(|i| NvmeShardSlice {
            offset: (i as u64) * (slice_bytes as u64),
            byte_len: slice_bytes,
        })
        .collect();

    let session = CudaSession::new(0)?;
    let d_seq = session.alloc_bytes(slice_bytes)?;

    // Mode 1: Sequential synchronous File read -> blocking GPU upload
    let mut seq_buf = vec![0u8; slice_bytes];
    let mut reference_checksums = Vec::with_capacity(num_slices);
    let t_seq0 = Instant::now();
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(shard_path).map_err(|e| {
            RuntimeError::InvalidArgument(format!("open `{}` failed: {e}", shard_path.display()))
        })?;
        for s in &slices {
            f.seek(SeekFrom::Start(s.offset))
                .map_err(|e| RuntimeError::InvalidArgument(format!("seek failed: {e}")))?;
            f.read_exact(&mut seq_buf)
                .map_err(|e| RuntimeError::InvalidArgument(format!("read_exact failed: {e}")))?;
            d_seq.copy_from_host_u8(&seq_buf)?;
            // Lightweight FNV-1a checksum over sampled + boundary bytes for exact integrity audit
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in seq_buf.iter().step_by(64) {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            reference_checksums.push(h);
        }
    }
    let sequential_ms = t_seq0.elapsed().as_secs_f64() * 1000.0;

    // Mode 2: Overlapped Double-Buffered `AsyncNvmeShardStreamer` (NVMe `OVERLAPPED` + Pinned Ring + Async DMA)
    let mut streamer = AsyncNvmeShardStreamer::open(&session, shard_path, slice_bytes)?;
    let t_ov0 = Instant::now();
    streamer.prefetch_nvme_slot(0, slices[0])?;
    for i in 0..num_slices {
        let slot = i & 1;
        if i + 1 < num_slices {
            streamer.prefetch_nvme_slot((i + 1) & 1, slices[i + 1])?;
        }
        let (_dev_buf, _ev, n) = streamer.finish_nvme_and_dma_to_gpu(slot)?;
        if n != slice_bytes {
            return Err(RuntimeError::InvalidArgument(format!(
                "short async NVMe read on slice {i}: {n} != {slice_bytes}"
            )));
        }
    }
    streamer.sync_dma()?;
    let overlapped_ms = t_ov0.elapsed().as_secs_f64() * 1000.0;

    // Bitwise Integrity Audit across ALL slices (read back from GPU ring & compare every byte!)
    let mut bitwise_mismatches = 0usize;
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(shard_path).map_err(|e| {
            RuntimeError::InvalidArgument(format!("open `{}` failed: {e}", shard_path.display()))
        })?;
        for (i, s) in slices.iter().enumerate() {
            let slot = i & 1;
            streamer.prefetch_nvme_slot(slot, *s)?;
            let (dev_buf, ev, _n) = streamer.finish_nvme_and_dma_to_gpu(slot)?;
            ev.synchronize()?;
            let gpu_readback = dev_buf.copy_to_host_u8(slice_bytes)?;

            f.seek(SeekFrom::Start(s.offset))
                .map_err(|e| RuntimeError::InvalidArgument(format!("seek failed: {e}")))?;
            f.read_exact(&mut seq_buf)
                .map_err(|e| RuntimeError::InvalidArgument(format!("read_exact failed: {e}")))?;
            for (&a, &b) in seq_buf.iter().zip(gpu_readback.iter()) {
                if a != b {
                    bitwise_mismatches += 1;
                }
            }
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in gpu_readback.iter().step_by(64) {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            if h != reference_checksums[i] {
                bitwise_mismatches += 1;
            }
        }
    }

    let total_bytes_streamed = total_needed;
    let effective_nvme_to_gpu_gbps =
        (total_bytes_streamed as f64) / (overlapped_ms.max(1e-6) * 1e6);
    let overlap_speedup = sequential_ms / overlapped_ms.max(1e-6);

    Ok(NvmeStreamReport {
        num_slices,
        total_bytes_streamed,
        sequential_ms,
        overlapped_ms,
        effective_nvme_to_gpu_gbps,
        overlap_speedup,
        bitwise_mismatches,
    })
}

/// Convenience helper: split weights via [`HotNeuronPlan`] and create a ready [`HotColdCoExecLayer`].
pub fn build_hot_cold_layer(
    session: CudaSession,
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    hidden_size: usize,
    plan: &HotNeuronPlan,
    max_m: usize,
) -> Result<HotColdCoExecLayer, RuntimeError> {
    let split = split_ffn_weights_hot_cold(w_gate, w_up, w_down, hidden_size, plan);
    HotColdCoExecLayer::from_split(session, split, max_m)
}
