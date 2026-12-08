//! Milestone 80 — Sub-1-Bit LUT-Native Vector Quantization (`0.50–0.75 bpw`, `#![forbid(unsafe_code)]`).
//!
//! Combines orthogonal Sylvester FWHT incoherence rotation (`1/sqrt(B) * H_B`) with multi-dimensional
//! subvector codebook quantization (`g in {8, 12, 16}`, `K_cb in {64, 256}`), packing indices into
//! 100%-coalesced block-major `u32` slabs for multiplication-free SRAM LUT gather-add decoding:
//! - [`LutVqFormat::B050`]: `g = 16, K_cb = 256` (`u8` codes, `[G/4, N]` `u32` -> `0.50 bpw` codes)
//! - [`LutVqFormat::B067`]: `g = 12, K_cb = 256` (`u8` codes, `[G/4, N]` `u32` -> `0.667 bpw` codes)
//! - [`LutVqFormat::B075`]: `g = 8,  K_cb = 64`  (`6-bit` codes, `[G/16, 3, N]` `u32` -> `0.75 bpw` codes)
//!
//! Includes deterministic K-Means++ seeding, Lloyd refinement, an automatic dead-centroid revitalizer
//! (guaranteeing `0%` dead centroids), and an exact FP32/FP64 CPU golden oracle for forward & STE backward.

use crate::quantizer::{effective_fwht_block, fwht_rows};

/// Supported sub-1-bit LUT-native vector quantization formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum LutVqFormat {
    /// `g = 16, K_cb = 256` (8-bit index per 16 weights = `0.500 bpw` index storage).
    B050 = 0,
    /// `g = 12, K_cb = 256` (8-bit index per 12 weights = `0.667 bpw` index storage).
    B067 = 1,
    /// `g = 8, K_cb = 64` (6-bit packed index per 8 weights = `0.750 bpw` index storage).
    B075 = 2,
}

impl LutVqFormat {
    #[must_use]
    pub const fn group_dim(self) -> usize {
        match self {
            Self::B050 => 16,
            Self::B067 => 12,
            Self::B075 => 8,
        }
    }

    #[must_use]
    pub const fn num_centroids(self) -> usize {
        match self {
            Self::B050 | Self::B067 => 256,
            Self::B075 => 64,
        }
    }

    #[must_use]
    pub const fn bits_per_code(self) -> usize {
        match self {
            Self::B050 | Self::B067 => 8,
            Self::B075 => 6,
        }
    }

    #[must_use]
    pub const fn code_bpw(self) -> f64 {
        match self {
            Self::B050 => 0.50,
            Self::B067 => 8.0 / 12.0,
            Self::B075 => 0.75,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::B050 => "lut_vq_0.50bpw_g16_k256",
            Self::B067 => "lut_vq_0.67bpw_g12_k256",
            Self::B075 => "lut_vq_0.75bpw_g8_k64",
        }
    }

    #[must_use]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::B050),
            1 => Some(Self::B067),
            2 => Some(Self::B075),
            _ => None,
        }
    }
}

/// Complete packed sub-1-bit LUT-native quantized weight matrix `W[N, K]`.
#[derive(Debug, Clone)]
pub struct LutVqQuantizedMatrix {
    pub format: LutVqFormat,
    pub rows: usize,
    pub cols: usize,
    pub num_blocks: usize,
    pub enable_fwht: bool,
    pub fwht_block: usize,
    /// Shared FP32 codebook `C[K_cb, g]`.
    pub codebook: Vec<f32>,
    /// Per-row scale `s_row[N]`.
    pub row_scales: Vec<f32>,
    /// Unpacked row-major indices `[N, G]` (used for validation, stats & repacking).
    pub indices_row_major: Vec<u8>,
    /// GPU-coalesced packed `u32` slab:
    /// - `B050` / `B067`: `[G_quad, N]` where `G_quad = G.div_ceil(4)` (`4` `u8` codes per `u32`).
    /// - `B075`: `[G_16, 3, N]` where `G_16 = G.div_ceil(16)` (`16` `6-bit` codes across `3 x u32`).
    pub packed_codes_u32: Vec<u32>,
    /// Exact dead-centroid count after training + revitalization (guaranteed `0` when `N * G >= K_cb`).
    pub dead_centroids: usize,
    /// Number of revitalization events executed during Lloyd iterations.
    pub revitalized_events: usize,
    /// Reconstruction MSE vs input `W`.
    pub recon_mse: f64,
    /// Reconstruction SQNR (dB) vs input `W`.
    pub recon_sqnr_db: f64,
}

impl LutVqQuantizedMatrix {
    /// Raw codebook-index bitrate in bits-per-weight (`0.50`, `0.667`, or `0.75`).
    #[must_use]
    pub const fn code_bpw(&self) -> f64 {
        self.format.code_bpw()
    }

    /// Total serialized storage bytes (packed codes + FP16 codebook + FP16 row scales).
    #[must_use]
    pub fn total_storage_bytes_fp16_meta(&self) -> usize {
        let code_bytes = match self.format {
            LutVqFormat::B050 | LutVqFormat::B067 => self.rows * self.num_blocks,
            LutVqFormat::B075 => (self.rows * self.num_blocks * 6).div_ceil(8),
        };
        let cb_bytes = self.codebook.len() * 2;
        let scale_bytes = self.row_scales.len() * 2;
        code_bytes + cb_bytes + scale_bytes
    }

    /// Exact packed GPU buffer byte count (includes any `u32` alignment padding when `G` is unaligned).
    #[must_use]
    pub fn gpu_packed_bytes(&self) -> usize {
        self.packed_codes_u32.len() * 4 + self.codebook.len() * 2 + self.row_scales.len() * 2
    }

    /// Effective bits-per-weight including shared codebook and per-row FP16 scales.
    #[must_use]
    pub fn effective_bpw(&self) -> f64 {
        let total_weights = (self.rows * self.cols).max(1) as f64;
        (self.total_storage_bytes_fp16_meta() as f64 * 8.0) / total_weights
    }

    /// Reconstruct dense `[N, K]` weights (in the rotated space if `enable_fwht` is true).
    #[must_use]
    pub fn dequantize_rotated(&self) -> Vec<f32> {
        let g = self.format.group_dim();
        let mut out = vec![0.0f32; self.rows * self.cols];
        for n in 0..self.rows {
            let sr = self.row_scales[n];
            for b in 0..self.num_blocks {
                let c = usize::from(self.indices_row_major[n * self.num_blocks + b]);
                let cb = &self.codebook[c * g..(c + 1) * g];
                let dst = &mut out[n * self.cols + b * g..n * self.cols + (b + 1) * g];
                for j in 0..g {
                    dst[j] = sr * cb[j];
                }
            }
        }
        out
    }
}

/// Pack row-major `u8` codes `[N, G]` into 100%-coalesced `[G_quad, N]` `u32` for `B050`/`B067`.
#[must_use]
pub fn pack_lut_codes_u8_coalesced(indices: &[u8], rows: usize, num_blocks: usize) -> Vec<u32> {
    let g_quad = num_blocks.div_ceil(4);
    let mut packed = vec![0u32; g_quad * rows];
    for q in 0..g_quad {
        let b0 = q * 4;
        for n in 0..rows {
            let mut word = 0u32;
            for k in 0..4 {
                if b0 + k < num_blocks {
                    word |= u32::from(indices[n * num_blocks + b0 + k]) << (k * 8);
                }
            }
            packed[q * rows + n] = word;
        }
    }
    packed
}

/// Pack row-major `6-bit` codes `[N, G]` (`values in 0..63`) into 100%-coalesced `[G_16, 3, N]` `u32`
/// (`16` codes × `6` bits = `96` bits = `3 x u32`, exact `0.75 bpw`) for `B075`.
#[must_use]
pub fn pack_lut_codes_u6_coalesced(indices: &[u8], rows: usize, num_blocks: usize) -> Vec<u32> {
    let g_16 = num_blocks.div_ceil(16);
    let mut packed = vec![0u32; g_16 * 3 * rows];
    for s in 0..g_16 {
        let b0 = s * 16;
        for n in 0..rows {
            let mut c = [0u32; 16];
            for (k, slot) in c.iter_mut().enumerate() {
                if b0 + k < num_blocks {
                    *slot = u32::from(indices[n * num_blocks + b0 + k] & 0x3f);
                }
            }
            // Bit-pack 16 x 6-bit codes into 3 x 32-bit words (96 bits exact):
            // w0: c0[0..6], c1[6..12], c2[12..18], c3[18..24], c4[24..30], c5_lo[30..32]
            let w0 = c[0]
                | (c[1] << 6)
                | (c[2] << 12)
                | (c[3] << 18)
                | (c[4] << 24)
                | ((c[5] & 0x3) << 30);
            // w1: c5_hi[0..4], c6[4..10], c7[10..16], c8[16..22], c9[22..28], c10_lo[28..32]
            let w1 = (c[5] >> 2)
                | (c[6] << 4)
                | (c[7] << 10)
                | (c[8] << 16)
                | (c[9] << 22)
                | ((c[10] & 0xf) << 28);
            // w2: c10_hi[0..2], c11[2..8], c12[8..14], c13[14..20], c14[20..26], c15[26..32]
            let w2 = (c[10] >> 4)
                | (c[11] << 2)
                | (c[12] << 8)
                | (c[13] << 14)
                | (c[14] << 20)
                | (c[15] << 26);
            let base = s * 3 * rows;
            packed[base + n] = w0;
            packed[base + rows + n] = w1;
            packed[base + 2 * rows + n] = w2;
        }
    }
    packed
}

/// Unpack a single 6-bit code from `[G_16, 3, N]` packed `u32` storage (reference check helper).
#[must_use]
pub fn unpack_lut_code_u6(packed: &[u32], rows: usize, n: usize, b: usize) -> u8 {
    let s = b / 16;
    let k = b % 16;
    let base = s * 3 * rows;
    let w0 = packed[base + n];
    let w1 = packed[base + rows + n];
    let w2 = packed[base + 2 * rows + n];
    let code = match k {
        0 => w0 & 0x3f,
        1 => (w0 >> 6) & 0x3f,
        2 => (w0 >> 12) & 0x3f,
        3 => (w0 >> 18) & 0x3f,
        4 => (w0 >> 24) & 0x3f,
        5 => ((w0 >> 30) & 0x3) | ((w1 & 0xf) << 2),
        6 => (w1 >> 4) & 0x3f,
        7 => (w1 >> 10) & 0x3f,
        8 => (w1 >> 16) & 0x3f,
        9 => (w1 >> 22) & 0x3f,
        10 => ((w1 >> 28) & 0xf) | ((w2 & 0x3) << 4),
        11 => (w2 >> 2) & 0x3f,
        12 => (w2 >> 8) & 0x3f,
        13 => (w2 >> 14) & 0x3f,
        14 => (w2 >> 20) & 0x3f,
        _ => (w2 >> 26) & 0x3f,
    };
    code as u8
}

/// Quantize a dense FP32 weight matrix `W[N, K]` into a sub-1-bit LUT-native VQ matrix using
/// optional FWHT incoherence rotation, per-row RMS normalization, K-Means++ seeding, Lloyd
/// refinement, and automatic dead-centroid revitalization (`0%` dead centroids!).
pub fn quantize_weight_lut_vq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    format: LutVqFormat,
    enable_fwht: bool,
    lloyd_iters: usize,
    seed: u64,
) -> Result<LutVqQuantizedMatrix, String> {
    let g = format.group_dim();
    let k_cb = format.num_centroids();
    if rows == 0 || cols == 0 || weights.len() != rows * cols {
        return Err(format!(
            "lut_vq: weight length {} does not match [{rows}, {cols}]",
            weights.len()
        ));
    }
    if !cols.is_multiple_of(g) {
        return Err(format!(
            "lut_vq: K={cols} must be divisible by group_dim={g} for {}",
            format.label()
        ));
    }
    let num_blocks = cols / g;
    let total_vecs = rows * num_blocks;

    // 1. Optional orthogonal FWHT incoherence rotation along K
    let (w_rot, fwht_block) = if enable_fwht {
        let blk = effective_fwht_block(cols, 64);
        if blk >= 2 {
            let rotated: Vec<f32> = fwht_rows(weights, rows, cols, blk)
                .into_iter()
                .map(|v| v as f32)
                .collect();
            (rotated, blk)
        } else {
            (weights.to_vec(), 1)
        }
    } else {
        (weights.to_vec(), 1)
    };

    // 2. Per-row RMS scale normalization (keeps codebook unit-variance across all rows!)
    let mut row_scales = vec![1.0f32; rows];
    let mut w_norm = vec![0.0f32; rows * cols];
    for n in 0..rows {
        let row = &w_rot[n * cols..(n + 1) * cols];
        let mut ss = 0.0f64;
        for &v in row {
            ss += f64::from(v) * f64::from(v);
        }
        let rms = (ss / (cols as f64)).sqrt() as f32;
        let s = if rms > 1e-8 { rms } else { 1.0 };
        row_scales[n] = s;
        let inv_s = 1.0 / s;
        let dst = &mut w_norm[n * cols..(n + 1) * cols];
        for j in 0..cols {
            dst[j] = row[j] * inv_s;
        }
    }

    // 3. Deterministic K-Means++ initialization (strided sampling for large matrices)
    let mut rng_state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || -> u64 {
        rng_state = rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };

    let sample_cap = total_vecs.min(4096);
    let sample_stride = (total_vecs / sample_cap).max(1);
    let mut sample_ids = Vec::with_capacity(sample_cap);
    let mut idx_cur = 0usize;
    while idx_cur < total_vecs && sample_ids.len() < sample_cap {
        sample_ids.push(idx_cur);
        idx_cur += sample_stride;
    }

    let mut codebook = vec![0.0f32; k_cb * g];
    let first_vec = sample_ids[(next_u64() as usize) % sample_ids.len()];
    codebook[0..g].copy_from_slice(&w_norm[first_vec * g..(first_vec + 1) * g]);

    let mut min_dist = vec![f64::INFINITY; sample_ids.len()];
    for c in 1..k_cb {
        let prev = &codebook[(c - 1) * g..c * g];
        let mut best_si = 0usize;
        let mut best_d = -1.0f64;
        for (si, &vid) in sample_ids.iter().enumerate() {
            let v = &w_norm[vid * g..(vid + 1) * g];
            let d = sq_dist(v, prev);
            if d < min_dist[si] {
                min_dist[si] = d;
            }
            if min_dist[si] > best_d {
                best_d = min_dist[si];
                best_si = si;
            }
        }
        let chosen_vid = sample_ids[best_si];
        codebook[c * g..(c + 1) * g].copy_from_slice(&w_norm[chosen_vid * g..(chosen_vid + 1) * g]);
    }

    // 4. Lloyd iterations + automatic dead-centroid revitalization
    let mut indices = vec![0u8; total_vecs];
    let mut best_errs = vec![0.0f32; total_vecs];
    let mut counts = vec![0usize; k_cb];
    let mut sums = vec![0.0f64; k_cb * g];
    let mut revitalized_events = 0usize;
    let iters = lloyd_iters.max(1);

    for _iter in 0..iters {
        counts.fill(0);
        sums.fill(0.0);
        for vid in 0..total_vecs {
            let v = &w_norm[vid * g..(vid + 1) * g];
            let mut best_c = 0usize;
            let mut best_d = f32::INFINITY;
            for c in 0..k_cb {
                let cb = &codebook[c * g..(c + 1) * g];
                let d = sq_dist_f32(v, cb);
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            indices[vid] = best_c as u8;
            best_errs[vid] = best_d;
            counts[best_c] += 1;
            let s_dst = &mut sums[best_c * g..(best_c + 1) * g];
            for j in 0..g {
                s_dst[j] += f64::from(v[j]);
            }
        }

        // Update live centroids
        let mut dead_list = Vec::new();
        for c in 0..k_cb {
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f64);
                for j in 0..g {
                    codebook[c * g + j] = (sums[c * g + j] * inv) as f32;
                }
            } else {
                dead_list.push(c);
            }
        }

        // Revitalize dead centroids with highest-residual subvectors (zero dead centroids!)
        if !dead_list.is_empty() && total_vecs >= k_cb {
            // Find top residual vectors not already assigned solely to another dead replacement
            let mut used_vids = Vec::with_capacity(dead_list.len());
            for &dc in &dead_list {
                let mut worst_vid = 0usize;
                let mut worst_err = -1.0f32;
                for (vid, &e) in best_errs.iter().enumerate() {
                    if e > worst_err && !used_vids.contains(&vid) {
                        worst_err = e;
                        worst_vid = vid;
                    }
                }
                used_vids.push(worst_vid);
                codebook[dc * g..(dc + 1) * g]
                    .copy_from_slice(&w_norm[worst_vid * g..(worst_vid + 1) * g]);
                indices[worst_vid] = dc as u8;
                counts[dc] = 1;
                best_errs[worst_vid] = 0.0;
                revitalized_events += 1;
            }
        }
    }

    // Final exact assignment & dead-centroid count check
    counts.fill(0);
    for vid in 0..total_vecs {
        let v = &w_norm[vid * g..(vid + 1) * g];
        let mut best_c = 0usize;
        let mut best_d = f32::INFINITY;
        for c in 0..k_cb {
            let d = sq_dist_f32(v, &codebook[c * g..(c + 1) * g]);
            if d < best_d {
                best_d = d;
                best_c = c;
            }
        }
        indices[vid] = best_c as u8;
        best_errs[vid] = best_d;
        counts[best_c] += 1;
    }
    // One final revitalization pass if a centroid lost its single point in the final reassignment
    if total_vecs >= k_cb {
        let mut used_vids = Vec::new();
        for c in 0..k_cb {
            if counts[c] == 0 {
                let mut worst_vid = 0usize;
                let mut worst_err = -1.0f32;
                for (vid, &e) in best_errs.iter().enumerate() {
                    if counts[usize::from(indices[vid])] > 1
                        && e > worst_err
                        && !used_vids.contains(&vid)
                    {
                        worst_err = e;
                        worst_vid = vid;
                    }
                }
                used_vids.push(worst_vid);
                let old_c = usize::from(indices[worst_vid]);
                counts[old_c] = counts[old_c].saturating_sub(1);
                codebook[c * g..(c + 1) * g]
                    .copy_from_slice(&w_norm[worst_vid * g..(worst_vid + 1) * g]);
                indices[worst_vid] = c as u8;
                counts[c] = 1;
                best_errs[worst_vid] = 0.0;
                revitalized_events += 1;
            }
        }
    }
    let dead_centroids = counts.iter().filter(|&&cnt| cnt == 0).count();

    // Recompute optimal per-row scales s_row[n] = <w_rot[n], q_unit[n]> / ||q_unit[n]||^2
    let mut err_ss = 0.0f64;
    let mut sig_ss = 0.0f64;
    for n in 0..rows {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for b in 0..num_blocks {
            let c = usize::from(indices[n * num_blocks + b]);
            let cb = &codebook[c * g..(c + 1) * g];
            let w_sub = &w_rot[n * cols + b * g..n * cols + (b + 1) * g];
            for j in 0..g {
                num += f64::from(w_sub[j]) * f64::from(cb[j]);
                den += f64::from(cb[j]) * f64::from(cb[j]);
            }
        }
        let s_opt = if den > 1e-12 {
            (num / den) as f32
        } else {
            row_scales[n]
        };
        row_scales[n] = s_opt;
        for b in 0..num_blocks {
            let c = usize::from(indices[n * num_blocks + b]);
            let cb = &codebook[c * g..(c + 1) * g];
            let w_sub = &w_rot[n * cols + b * g..n * cols + (b + 1) * g];
            for j in 0..g {
                let wr = f64::from(w_sub[j]);
                let qv = f64::from(s_opt) * f64::from(cb[j]);
                let d = wr - qv;
                err_ss += d * d;
                sig_ss += wr * wr;
            }
        }
    }
    let recon_mse = err_ss / ((rows * cols) as f64);
    let recon_sqnr_db = if err_ss > 1e-24 {
        10.0 * (sig_ss / err_ss).log10()
    } else {
        120.0
    };

    let packed_codes_u32 = match format {
        LutVqFormat::B050 | LutVqFormat::B067 => {
            pack_lut_codes_u8_coalesced(&indices, rows, num_blocks)
        }
        LutVqFormat::B075 => pack_lut_codes_u6_coalesced(&indices, rows, num_blocks),
    };

    Ok(LutVqQuantizedMatrix {
        format,
        rows,
        cols,
        num_blocks,
        enable_fwht,
        fwht_block,
        codebook,
        row_scales,
        indices_row_major: indices,
        packed_codes_u32,
        dead_centroids,
        revitalized_events,
        recon_mse,
        recon_sqnr_db,
    })
}

/// Golden CPU reference forward: `Y[m, n] = s_row[n] * sum_b <X[m, b*g..(b+1)*g], C[idx[n, b], :]>`.
/// Returns `(y_out [M, N], y_unscaled [M, N])`.
#[must_use]
pub fn lut_vq_matmul_cpu(
    x: &[f32],
    q: &LutVqQuantizedMatrix,
    m_rows: usize,
) -> (Vec<f32>, Vec<f32>) {
    let g = q.format.group_dim();
    let k_cb = q.format.num_centroids();
    let mut y = vec![0.0f32; m_rows * q.rows];
    let mut y_unscaled = vec![0.0f32; m_rows * q.rows];
    let mut lut = vec![0.0f64; q.num_blocks * k_cb];
    for m in 0..m_rows {
        let xm = &x[m * q.cols..(m + 1) * q.cols];
        // Build exact LUT[b, c] = <x[m, b*g..], C[c, :]>
        for b in 0..q.num_blocks {
            let xb = &xm[b * g..(b + 1) * g];
            for c in 0..k_cb {
                let cb = &q.codebook[c * g..(c + 1) * g];
                let mut acc = 0.0f64;
                for j in 0..g {
                    acc += f64::from(xb[j]) * f64::from(cb[j]);
                }
                lut[b * k_cb + c] = acc;
            }
        }
        // Multiplication-free LUT gather-add!
        for n in 0..q.rows {
            let mut acc = 0.0f64;
            for b in 0..q.num_blocks {
                let c = usize::from(q.indices_row_major[n * q.num_blocks + b]);
                acc += lut[b * k_cb + c];
            }
            y_unscaled[m * q.rows + n] = acc as f32;
            y[m * q.rows + n] = (acc * f64::from(q.row_scales[n])) as f32;
        }
    }
    (y, y_unscaled)
}

/// Golden CPU reference STE backward returning `(dX [M, K], dC [K_cb, g], d_scale [N])`.
#[must_use]
pub fn lut_vq_bwd_cpu(
    x: &[f32],
    dy: &[f32],
    q: &LutVqQuantizedMatrix,
    m_rows: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let g = q.format.group_dim();
    let k_cb = q.format.num_centroids();
    let (_, y_unscaled) = lut_vq_matmul_cpu(x, q, m_rows);
    let mut dx = vec![0.0f64; m_rows * q.cols];
    let mut dc = vec![0.0f64; k_cb * g];
    let mut dscale = vec![0.0f64; q.rows];

    for m in 0..m_rows {
        for n in 0..q.rows {
            let g_y = f64::from(dy[m * q.rows + n]);
            dscale[n] += g_y * f64::from(y_unscaled[m * q.rows + n]);
        }
        for b in 0..q.num_blocks {
            let mut g_code = vec![0.0f64; k_cb];
            for n in 0..q.rows {
                let c = usize::from(q.indices_row_major[n * q.num_blocks + b]);
                g_code[c] += f64::from(dy[m * q.rows + n]) * f64::from(q.row_scales[n]);
            }
            let xb = &x[m * q.cols + b * g..m * q.cols + (b + 1) * g];
            for (c, &gc) in g_code.iter().enumerate() {
                if gc == 0.0 {
                    continue;
                }
                let cb = &q.codebook[c * g..(c + 1) * g];
                for j in 0..g {
                    dx[m * q.cols + b * g + j] += gc * f64::from(cb[j]);
                    dc[c * g + j] += gc * f64::from(xb[j]);
                }
            }
        }
    }
    (
        dx.into_iter().map(|v| v as f32).collect(),
        dc.into_iter().map(|v| v as f32).collect(),
        dscale.into_iter().map(|v| v as f32).collect(),
    )
}

#[inline]
fn sq_dist(a: &[f32], b: &[f32]) -> f64 {
    let mut acc = 0.0f64;
    for i in 0..a.len() {
        let d = f64::from(a[i]) - f64::from(b[i]);
        acc += d * d;
    }
    acc
}

#[inline]
fn sq_dist_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        acc += d * d;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_vq_all_three_sub1bit_formats_zero_dead_and_exact_pack_unpack() {
        let rows = 64usize;
        let cols = 192usize; // Divisible by 16, 12, and 8!
        let mut w = vec![0.0f32; rows * cols];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = ((i as f32 * 0.173).sin() + 0.5 * (i as f32 * 0.071).cos()) * 0.25;
        }
        for fmt in [LutVqFormat::B050, LutVqFormat::B067, LutVqFormat::B075] {
            let q = quantize_weight_lut_vq(&w, rows, cols, fmt, true, 6, 8001).unwrap();
            assert_eq!(q.dead_centroids, 0, "{} left dead centroids", fmt.label());
            assert!(
                q.code_bpw() <= 0.75 + 1e-9,
                "code bpw {} > 0.75",
                q.code_bpw()
            );
            if fmt == LutVqFormat::B075 {
                for n in 0..rows {
                    for b in 0..q.num_blocks {
                        let got = unpack_lut_code_u6(&q.packed_codes_u32, rows, n, b);
                        assert_eq!(got, q.indices_row_major[n * q.num_blocks + b]);
                    }
                }
            }
            // Finite-difference verify CPU backward!
            let m = 2usize;
            let x: Vec<f32> = (0..m * cols).map(|i| ((i as f32) * 0.13).cos()).collect();
            let dy: Vec<f32> = (0..m * rows).map(|i| ((i as f32) * 0.29).sin()).collect();
            let (dx, dc, ds) = lut_vq_bwd_cpu(&x, &dy, &q, m);
            let eps = 1e-3f32;
            let mut x_p = x.clone();
            let mut x_m = x.clone();
            x_p[7] += eps;
            x_m[7] -= eps;
            let (yp, _) = lut_vq_matmul_cpu(&x_p, &q, m);
            let (ym, _) = lut_vq_matmul_cpu(&x_m, &q, m);
            let fd_x: f32 = yp
                .iter()
                .zip(ym.iter())
                .zip(dy.iter())
                .map(|((a, b), g)| (*a - *b) * *g)
                .sum::<f32>()
                / (2.0 * eps);
            assert!(
                (fd_x - dx[7]).abs() < 2e-3,
                "dx mismatch: fd={fd_x} vs {}",
                dx[7]
            );
            assert!(dc.iter().all(|v| v.is_finite()) && ds.iter().all(|v| v.is_finite()));
        }
    }
}
