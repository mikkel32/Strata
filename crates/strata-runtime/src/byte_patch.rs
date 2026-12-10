//! Milestone 98 — Tokenizer-Free Dynamic Entropy Byte-Patching Runtime & CSR Builder.
//!
//! Provides zero-padding Jagged CSR patch segmentation utilities and GPU kernel launchers for
//! all 6 M98 PTX kernels (`strata_rt_byte_entropy_f32`, `strata_rt_byte_patch_boundaries`,
//! `strata_rt_byte_csr_pool_{fwd,bwd}`, `strata_rt_byte_patch_unpool_{fwd,bwd}`).

use std::ffi::c_void;

use crate::gpu_ops::GpuKernelLib;
use crate::{DeviceBuffer, RuntimeError};

/// Zero-padding Jagged CSR patch layout built from per-byte `is_boundary[B, T]` flags.
#[derive(Debug, Clone, PartialEq)]
pub struct BytePatchCsr {
    /// Patch byte-start offsets (`len == num_patches + 1`, `offsets[0] == 0`,
    /// `offsets[num_patches] == batch * seq_len`).
    pub patch_offsets: Vec<u32>,
    /// Per-sequence patch-start offsets (`len == batch + 1`, `seq_patch_offsets[batch] == num_patches`).
    pub seq_patch_offsets: Vec<u32>,
    /// Strictly causal source patch index for each byte (`len == batch * seq_len`):
    /// equals `global_patch_idx - 1` when the byte is in a sequence patch `> 0`, or `-1` for the
    /// first patch of each sequence so byte decoding NEVER sees future bytes inside the same patch!
    pub causal_src_patch: Vec<i32>,
    /// Mean bytes per patch (`(batch * seq_len) / num_patches`).
    pub compression_ratio: f32,
}

/// Build a zero-padding Jagged CSR patch layout from `is_boundary[batch * seq_len]` (`u8` 0/1).
///
/// Guarantees:
/// - `sum_p (offsets[p+1] - offsets[p]) == batch * seq_len` (zero padding bytes!).
/// - Every byte in patch 0 of any sequence gets `causal_src_patch = -1`; every byte in patch `k > 0`
///   of sequence `b` gets `causal_src_patch = seq_patch_offsets[b] + k - 1` (strictly completed!).
pub fn build_byte_patch_csr(
    boundaries: &[u8],
    batch: usize,
    seq_len: usize,
) -> Result<BytePatchCsr, RuntimeError> {
    let total = batch.saturating_mul(seq_len);
    if boundaries.len() != total {
        return Err(RuntimeError::InvalidArgument(format!(
            "boundaries length {} != batch*seq_len {}",
            boundaries.len(),
            total
        )));
    }
    let mut patch_offsets = Vec::with_capacity(total / 2 + 2);
    let mut seq_patch_offsets = Vec::with_capacity(batch + 1);
    let mut causal_src_patch = vec![-1_i32; total];
    seq_patch_offsets.push(0_u32);

    for b in 0..batch {
        let base = b * seq_len;
        let mut local_patch = 0_usize;
        let seq_first_patch = patch_offsets.len();
        for t in 0..seq_len {
            let g_idx = base + t;
            if t == 0 || boundaries[g_idx] != 0 {
                patch_offsets.push(g_idx as u32);
                local_patch += 1;
            }
            // Strictly causal: byte in local patch `k` (1-based `local_patch`) can ONLY see
            // completed local patch `k - 2` (i.e. global patch `seq_first_patch + local_patch - 2`)!
            if local_patch >= 2 {
                causal_src_patch[g_idx] = (seq_first_patch + local_patch - 2) as i32;
            } else {
                causal_src_patch[g_idx] = -1;
            }
        }
        seq_patch_offsets.push(patch_offsets.len() as u32);
    }
    patch_offsets.push(total as u32);
    let num_patches = patch_offsets.len().saturating_sub(1);
    let compression_ratio = if num_patches > 0 {
        total as f32 / num_patches as f32
    } else {
        1.0
    };
    Ok(BytePatchCsr {
        patch_offsets,
        seq_patch_offsets,
        causal_src_patch,
        compression_ratio,
    })
}

impl GpuKernelLib<'_> {
    /// M98 1-Warp-Per-Byte exact FP32 Shannon entropy `H[n_bytes]` from `[n_bytes, vocab]` logits.
    pub fn byte_entropy_f32_async(
        &self,
        logits: &DeviceBuffer,
        entropy: &DeviceBuffer,
        n_bytes: u32,
        vocab: u32,
    ) -> Result<(), RuntimeError> {
        if n_bytes == 0 || vocab == 0 {
            return Ok(());
        }
        let mut p0 = logits.as_device_ptr();
        let mut p1 = entropy.as_device_ptr();
        let (mut pn, mut pv) = (n_bytes, vocab);
        let mut params: [*mut c_void; 4] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut pn).cast(),
            (&raw mut pv).cast(),
        ];
        self.launch_vision(
            "strata_rt_byte_entropy_f32",
            (n_bytes.div_ceil(4), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M98 Per-sequence causal dynamic entropy patch boundary scanner.
    #[allow(clippy::too_many_arguments)]
    pub fn byte_patch_boundaries_async(
        &self,
        entropy: &DeviceBuffer,
        boundaries: &DeviceBuffer,
        patch_counts: &DeviceBuffer,
        batch: u32,
        seq_len: u32,
        max_patch_len: u32,
        h_thresh: f32,
        delta_thresh: f32,
    ) -> Result<(), RuntimeError> {
        if batch == 0 || seq_len == 0 {
            return Ok(());
        }
        let max_len = max_patch_len.clamp(1, 32);
        let mut p0 = entropy.as_device_ptr();
        let mut p1 = boundaries.as_device_ptr();
        let mut p2 = patch_counts.as_device_ptr();
        let (mut pb, mut pt, mut pm) = (batch, seq_len, max_len);
        let (mut ph, mut pd) = (h_thresh, delta_thresh);
        let mut params: [*mut c_void; 8] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut pb).cast(),
            (&raw mut pt).cast(),
            (&raw mut pm).cast(),
            (&raw mut ph).cast(),
            (&raw mut pd).cast(),
        ];
        self.launch_vision(
            "strata_rt_byte_patch_boundaries",
            (batch.div_ceil(32), 1, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    /// M98 Zero-padding Jagged CSR attention-weighted byte-to-patch pooling forward.
    #[allow(clippy::too_many_arguments)]
    pub fn byte_csr_pool_fwd_async(
        &self,
        x: &DeviceBuffer,
        scores: &DeviceBuffer,
        offsets: &DeviceBuffer,
        out: &DeviceBuffer,
        weights: &DeviceBuffer,
        num_patches: u32,
        hdim: u32,
    ) -> Result<(), RuntimeError> {
        if num_patches == 0 || hdim == 0 {
            return Ok(());
        }
        let mut p0 = x.as_device_ptr();
        let mut p1 = scores.as_device_ptr();
        let mut p2 = offsets.as_device_ptr();
        let mut p3 = out.as_device_ptr();
        let mut p4 = weights.as_device_ptr();
        let (mut np, mut hd) = (num_patches, hdim);
        let mut params: [*mut c_void; 7] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut np).cast(),
            (&raw mut hd).cast(),
        ];
        self.launch_vision(
            "strata_rt_byte_csr_pool_fwd",
            (num_patches, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M98 Atomic-free exact analytical backward for CSR byte-to-patch pooling.
    #[allow(clippy::too_many_arguments)]
    pub fn byte_csr_pool_bwd_async(
        &self,
        x: &DeviceBuffer,
        weights: &DeviceBuffer,
        offsets: &DeviceBuffer,
        dp: &DeviceBuffer,
        dx: &DeviceBuffer,
        dscores: &DeviceBuffer,
        num_patches: u32,
        hdim: u32,
    ) -> Result<(), RuntimeError> {
        if num_patches == 0 || hdim == 0 {
            return Ok(());
        }
        let mut p0 = x.as_device_ptr();
        let mut p1 = weights.as_device_ptr();
        let mut p2 = offsets.as_device_ptr();
        let mut p3 = dp.as_device_ptr();
        let mut p4 = dx.as_device_ptr();
        let mut p5 = dscores.as_device_ptr();
        let (mut np, mut hd) = (num_patches, hdim);
        let mut params: [*mut c_void; 8] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut p5).cast(),
            (&raw mut np).cast(),
            (&raw mut hd).cast(),
        ];
        self.launch_vision(
            "strata_rt_byte_csr_pool_bwd",
            (num_patches, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M98 Strictly-causal gated patch-to-byte unpool forward.
    #[allow(clippy::too_many_arguments)]
    pub fn byte_patch_unpool_fwd_async(
        &self,
        x: &DeviceBuffer,
        patches: &DeviceBuffer,
        gate: &DeviceBuffer,
        src_patch: &DeviceBuffer,
        y: &DeviceBuffer,
        total_bytes: u32,
        hdim: u32,
    ) -> Result<(), RuntimeError> {
        if total_bytes == 0 || hdim == 0 {
            return Ok(());
        }
        let mut p0 = x.as_device_ptr();
        let mut p1 = patches.as_device_ptr();
        let mut p2 = gate.as_device_ptr();
        let mut p3 = src_patch.as_device_ptr();
        let mut p4 = y.as_device_ptr();
        let (mut nb, mut hd) = (total_bytes, hdim);
        let mut params: [*mut c_void; 7] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut nb).cast(),
            (&raw mut hd).cast(),
        ];
        self.launch_vision(
            "strata_rt_byte_patch_unpool_fwd",
            (total_bytes, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M98 Exact analytical backward for strictly-causal gated patch-to-byte unpooling.
    #[allow(clippy::too_many_arguments)]
    pub fn byte_patch_unpool_bwd_async(
        &self,
        patches: &DeviceBuffer,
        gate: &DeviceBuffer,
        src_patch: &DeviceBuffer,
        dy: &DeviceBuffer,
        dx: &DeviceBuffer,
        dp: &DeviceBuffer,
        dgate: &DeviceBuffer,
        total_bytes: u32,
        num_patches: u32,
        hdim: u32,
    ) -> Result<(), RuntimeError> {
        self.fill_f32(dp, 0.0, num_patches.saturating_mul(hdim))?;
        if total_bytes == 0 || hdim == 0 {
            return Ok(());
        }
        let mut p0 = patches.as_device_ptr();
        let mut p1 = gate.as_device_ptr();
        let mut p2 = src_patch.as_device_ptr();
        let mut p3 = dy.as_device_ptr();
        let mut p4 = dx.as_device_ptr();
        let mut p5 = dp.as_device_ptr();
        let mut p6 = dgate.as_device_ptr();
        let (mut nb, mut hd) = (total_bytes, hdim);
        let mut params: [*mut c_void; 9] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut p5).cast(),
            (&raw mut p6).cast(),
            (&raw mut nb).cast(),
            (&raw mut hd).cast(),
        ];
        self.launch_vision(
            "strata_rt_byte_patch_unpool_bwd",
            (total_bytes, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }
}
