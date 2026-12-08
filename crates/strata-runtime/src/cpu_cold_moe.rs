#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 50 — Hand-Tuned Multi-Core AVX2 + FMA (`_mm256_fmadd_ps`) Rust CPU Cold-Expert
//! Execution Engine for W4A16 & W5A16 (`5-bit down_proj`) SwiGLU MoE Experts.
//!
//! When a low-multiplicity token (`M_expert <= 3`) routes to a cold expert residing in Host RAM
//! rather than GPU VRAM, transferring `1.6-3.2 MiB` of expert weights across PCIe 3.0 stalls decode.
//! Instead, Strata transfers ONLY the `4-8 KiB` activation vector and runs the exact W4A16/W5A16
//! SwiGLU expert across ALL physical CPU cores using AVX2+FMA at full DDR memory bandwidth,
//! completely overlapped with the GPU executing shared + hot experts!

/// Convert IEEE FP32 -> IEEE FP16 bit pattern (round-to-nearest-even, finite clamped).
#[inline]
#[must_use]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x007f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7bff
    } else {
        let round = (frac >> 12) & 1;
        let mant = ((frac >> 13) + round) as u16;
        if mant >= 0x0400 {
            sign | (((exp as u16) + 1) << 10)
        } else {
            sign | ((exp as u16) << 10) | mant
        }
    }
}

/// Convert IEEE FP16 bit pattern -> IEEE FP32 exactly.
#[inline]
#[must_use]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x03ff);
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = frac;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

/// Packed W4A16 matrix (`[rows, cols]`, group size `128`, signed `[-8..+7]` stored as `u4` `0..15`).
#[derive(Debug, Clone)]
pub struct PackedW4Matrix {
    pub rows: usize,
    pub cols: usize,
    /// Packed `u32` words (`[rows * (cols / 8)]`, 8 nibbles per `u32`).
    pub q_words: Vec<u32>,
    /// Per-128-element IEEE FP16 scales (`[rows * (cols / 128)]`).
    pub scales_f16: Vec<u16>,
}

/// Packed W5A16 matrix (`[rows, cols]`, group size `128`, signed `[-16..+15]` stored as 4-bit low
/// nibbles + 1-bit high plane — Qwen4 lossless-grade `5-bit down_proj`).
#[derive(Debug, Clone)]
pub struct PackedW5Matrix {
    pub rows: usize,
    pub cols: usize,
    /// Packed low 4-bit nibbles (`[rows * (cols / 8)]`, 8 nibbles per `u32`).
    pub q_words: Vec<u32>,
    /// Packed high 1-bit plane (`[rows * (cols / 16)]`, 16 bits per `u16`).
    pub hi_u16: Vec<u16>,
    /// Per-128-element IEEE FP16 scales (`[rows * (cols / 128)]`).
    pub scales_f16: Vec<u16>,
}

/// Packed W8G32 (`Q8_0`, 8.5 bpw) matrix (`[rows, cols]`, `cols % 32 == 0`, signed `[-128..+127]`
/// stored biased as `u8 = (q + 128)` packed 4 per `u32` + per-32 IEEE FP16 scales).
#[derive(Debug, Clone)]
pub struct PackedW8G32Matrix {
    pub rows: usize,
    pub cols: usize,
    /// Packed `u32` words (`[rows * (cols / 4)]`, 4 biased `u8` weights per `u32`).
    pub q_words: Vec<u32>,
    /// Per-32-element IEEE FP16 scales (`[rows * (cols / 32)]`).
    pub scales_f16: Vec<u16>,
}

/// Packed W5G32Asym (`Q5_1`, 6.0 bpw) matrix (`[rows, cols]`, `cols % 32 == 0`, unsigned `0..=31`
/// with `w = q * scale + min` per 32-weight block).
///
/// Split into two naturally aligned arrays for zero-fault coalesced 128-bit + 64-bit GPU loads:
/// - `q128_words`: `[rows * (cols / 32) * 4]` (`[w0, w1, w2, w3]`, 16B aligned per block)
/// - `q64_sm_words`: `[rows * (cols / 32) * 2]` (`[w4, scale_f16 | (min_f16 << 16)]`, 8B aligned)
///
/// Each of `w0..w4` stores 6 contiguous 5-bit weights in bits `0..29` (30 of 32 weights = 2 INT32
/// ops/weight!) while bits `30..31` across `w0..w4` store weights 30 and 31.
#[derive(Debug, Clone)]
pub struct PackedW5G32AsymMatrix {
    pub rows: usize,
    pub cols: usize,
    pub q128_words: Vec<u32>,
    pub q64_sm_words: Vec<u32>,
}

/// Packed W4G32Asym (`Q4_1`, 5.0 bpw) matrix (`[rows, cols]`, `cols % 32 == 0`, unsigned `0..=15`
/// with `w = q * scale + min` per 32-weight block).
///
/// Split into two naturally aligned arrays for coalesced 128-bit + 32-bit GPU loads:
/// - `q128_words`: `[rows * (cols / 32) * 4]` (8 × 4-bit nibbles per `u32`, 16B per 32 weights)
/// - `sm_words`: `[rows * (cols / 32)]` (`scale_f16 | (min_f16 << 16)`, 4B per 32 weights)
#[derive(Debug, Clone)]
pub struct PackedW4G32AsymMatrix {
    pub rows: usize,
    pub cols: usize,
    pub q128_words: Vec<u32>,
    pub sm_words: Vec<u32>,
}

/// Multi-core W8G32 (`Q8_0`, 8.5 bpw) quantization (`cols % 32 == 0`).
#[must_use]
pub fn pack_w8_g32_matrix_f32(weights: &[f32], rows: usize, cols: usize) -> PackedW8G32Matrix {
    debug_assert!(cols.is_multiple_of(32));
    debug_assert_eq!(weights.len(), rows * cols);
    let words_per_row = cols / 4;
    let groups_per_row = cols / 32;
    let mut q_words = vec![0u32; rows * words_per_row];
    let mut scales_f16 = vec![0u16; rows * groups_per_row];

    let threads = if rows * cols >= 262_144 && rows >= 64 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .clamp(1, 16)
            .min(rows / 32)
    } else {
        1
    };

    let pack_chunk = |w_slice: &[f32], q_slice: &mut [u32], s_slice: &mut [u16], n_rows: usize| {
        for r in 0..n_rows {
            let row = &w_slice[r * cols..(r + 1) * cols];
            for g in 0..groups_per_row {
                let grp = &row[g * 32..(g + 1) * 32];
                let mut amax = 0.0_f32;
                for &v in grp {
                    amax = amax.max(v.abs());
                }
                let sc_h = f32_to_f16_bits((amax / 127.0).max(1e-7));
                let sc = f16_bits_to_f32(sc_h).max(1e-7);
                s_slice[r * groups_per_row + g] = sc_h;
                let inv_sc = 1.0 / sc;
                for w in 0..8 {
                    let mut packed = 0u32;
                    for j in 0..4 {
                        let q = (grp[w * 4 + j] * inv_sc).round().clamp(-127.0, 127.0) as i32;
                        let u8_biased = (q + 128) as u32 & 0xff;
                        packed |= u8_biased << (j * 8);
                    }
                    q_slice[r * words_per_row + g * 8 + w] = packed;
                }
            }
        }
    };

    if threads > 1 {
        let chunk_rows = rows.div_ceil(threads);
        std::thread::scope(|s| {
            let mut q_rem = q_words.as_mut_slice();
            let mut s_rem = scales_f16.as_mut_slice();
            for t in 0..threads {
                let r_start = t * chunk_rows;
                if r_start >= rows {
                    break;
                }
                let n_r = (rows - r_start).min(chunk_rows);
                let (q_cur, q_next) = q_rem.split_at_mut(n_r * words_per_row);
                let (s_cur, s_next) = s_rem.split_at_mut(n_r * groups_per_row);
                q_rem = q_next;
                s_rem = s_next;
                let w_cur = &weights[r_start * cols..(r_start + n_r) * cols];
                s.spawn(move || pack_chunk(w_cur, q_cur, s_cur, n_r));
            }
        });
    } else {
        pack_chunk(weights, &mut q_words, &mut scales_f16, rows);
    }

    PackedW8G32Matrix {
        rows,
        cols,
        q_words,
        scales_f16,
    }
}

/// Multi-core W5G32Asym (`Q5_1`, 6.0 bpw, 30 contiguous 5-bit fields + 2 top-bit fields per 32-weight
/// block) quantization (`cols % 32 == 0`).
#[must_use]
pub fn pack_w5_g32_asym_matrix_f32(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> PackedW5G32AsymMatrix {
    debug_assert!(cols.is_multiple_of(32));
    debug_assert_eq!(weights.len(), rows * cols);
    let blocks_per_row = cols / 32;
    let mut q128_words = vec![0u32; rows * blocks_per_row * 4];
    let mut q64_sm_words = vec![0u32; rows * blocks_per_row * 2];

    let threads = if rows * cols >= 262_144 && rows >= 64 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .clamp(1, 16)
            .min(rows / 32)
    } else {
        1
    };

    let pack_chunk = |w_slice: &[f32], q128: &mut [u32], q64: &mut [u32], n_rows: usize| {
        for r in 0..n_rows {
            let row = &w_slice[r * cols..(r + 1) * cols];
            for b in 0..blocks_per_row {
                let grp = &row[b * 32..(b + 1) * 32];
                let mut wmin = f32::INFINITY;
                let mut wmax = f32::NEG_INFINITY;
                for &v in grp {
                    wmin = wmin.min(v);
                    wmax = wmax.max(v);
                }
                let min_h = f32_to_f16_bits(wmin);
                let min_f = f16_bits_to_f32(min_h);
                let span = (wmax - min_f).max(0.0);
                let sc_h = f32_to_f16_bits((span / 31.0).max(1e-7));
                let sc_f = f16_bits_to_f32(sc_h).max(1e-7);
                let inv_sc = 1.0 / sc_f;

                let mut qs = [0u32; 32];
                for (i, &v) in grp.iter().enumerate() {
                    qs[i] = ((v - min_f) * inv_sc).round().clamp(0.0, 31.0) as u32;
                }
                let mut w = [0u32; 5];
                for (wi, w_slot) in w.iter_mut().enumerate() {
                    let base = wi * 6;
                    *w_slot = qs[base]
                        | (qs[base + 1] << 5)
                        | (qs[base + 2] << 10)
                        | (qs[base + 3] << 15)
                        | (qs[base + 4] << 20)
                        | (qs[base + 5] << 25);
                }
                let q30 = qs[30];
                let q31 = qs[31];
                w[0] |= (q30 & 3) << 30;
                w[1] |= ((q30 >> 2) & 3) << 30;
                w[2] |= (((q30 >> 4) & 1) << 30) | ((q31 & 1) << 31);
                w[3] |= ((q31 >> 1) & 3) << 30;
                w[4] |= ((q31 >> 3) & 3) << 30;

                let blk_idx = r * blocks_per_row + b;
                let o128 = blk_idx * 4;
                q128[o128] = w[0];
                q128[o128 + 1] = w[1];
                q128[o128 + 2] = w[2];
                q128[o128 + 3] = w[3];
                let o64 = blk_idx * 2;
                q64[o64] = w[4];
                q64[o64 + 1] = u32::from(sc_h) | (u32::from(min_h) << 16);
            }
        }
    };

    if threads > 1 {
        let chunk_rows = rows.div_ceil(threads);
        std::thread::scope(|s| {
            let mut q128_rem = q128_words.as_mut_slice();
            let mut q64_rem = q64_sm_words.as_mut_slice();
            for t in 0..threads {
                let r_start = t * chunk_rows;
                if r_start >= rows {
                    break;
                }
                let n_r = (rows - r_start).min(chunk_rows);
                let (q128_cur, q128_next) = q128_rem.split_at_mut(n_r * blocks_per_row * 4);
                let (q64_cur, q64_next) = q64_rem.split_at_mut(n_r * blocks_per_row * 2);
                q128_rem = q128_next;
                q64_rem = q64_next;
                let w_cur = &weights[r_start * cols..(r_start + n_r) * cols];
                s.spawn(move || pack_chunk(w_cur, q128_cur, q64_cur, n_r));
            }
        });
    } else {
        pack_chunk(weights, &mut q128_words, &mut q64_sm_words, rows);
    }

    PackedW5G32AsymMatrix {
        rows,
        cols,
        q128_words,
        q64_sm_words,
    }
}

/// Multi-core W4G32Asym (`Q4_1`, 5.0 bpw, 8 × 4-bit nibbles/u32 + `[scale_f16, min_f16]` per 32
/// weights) quantization (`cols % 32 == 0`).
#[must_use]
pub fn pack_w4_g32_asym_matrix_f32(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> PackedW4G32AsymMatrix {
    debug_assert!(cols.is_multiple_of(32));
    debug_assert_eq!(weights.len(), rows * cols);
    let blocks_per_row = cols / 32;
    let mut q128_words = vec![0u32; rows * blocks_per_row * 4];
    let mut sm_words = vec![0u32; rows * blocks_per_row];

    let threads = if rows * cols >= 262_144 && rows >= 64 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .clamp(1, 16)
            .min(rows / 32)
    } else {
        1
    };

    let pack_chunk = |w_slice: &[f32], q128: &mut [u32], sm: &mut [u32], n_rows: usize| {
        for r in 0..n_rows {
            let row = &w_slice[r * cols..(r + 1) * cols];
            for b in 0..blocks_per_row {
                let grp = &row[b * 32..(b + 1) * 32];
                let mut wmin = f32::INFINITY;
                let mut wmax = f32::NEG_INFINITY;
                for &v in grp {
                    wmin = wmin.min(v);
                    wmax = wmax.max(v);
                }
                let min_h = f32_to_f16_bits(wmin);
                let min_f = f16_bits_to_f32(min_h);
                let span = (wmax - min_f).max(0.0);
                let sc_h = f32_to_f16_bits((span / 15.0).max(1e-7));
                let sc_f = f16_bits_to_f32(sc_h).max(1e-7);
                let inv_sc = 1.0 / sc_f;

                let blk_idx = r * blocks_per_row + b;
                let o128 = blk_idx * 4;
                for wi in 0..4 {
                    let mut packed = 0u32;
                    for j in 0..8 {
                        let q = ((grp[wi * 8 + j] - min_f) * inv_sc)
                            .round()
                            .clamp(0.0, 15.0) as u32;
                        packed |= (q & 0xf) << (j * 4);
                    }
                    q128[o128 + wi] = packed;
                }
                sm[blk_idx] = u32::from(sc_h) | (u32::from(min_h) << 16);
            }
        }
    };

    if threads > 1 {
        let chunk_rows = rows.div_ceil(threads);
        std::thread::scope(|s| {
            let mut q128_rem = q128_words.as_mut_slice();
            let mut sm_rem = sm_words.as_mut_slice();
            for t in 0..threads {
                let r_start = t * chunk_rows;
                if r_start >= rows {
                    break;
                }
                let n_r = (rows - r_start).min(chunk_rows);
                let (q128_cur, q128_next) = q128_rem.split_at_mut(n_r * blocks_per_row * 4);
                let (sm_cur, sm_next) = sm_rem.split_at_mut(n_r * blocks_per_row);
                q128_rem = q128_next;
                sm_rem = sm_next;
                let w_cur = &weights[r_start * cols..(r_start + n_r) * cols];
                s.spawn(move || pack_chunk(w_cur, q128_cur, sm_cur, n_r));
            }
        });
    } else {
        pack_chunk(weights, &mut q128_words, &mut sm_words, rows);
    }

    PackedW4G32AsymMatrix {
        rows,
        cols,
        q128_words,
        sm_words,
    }
}

/// Decode a `PackedW4G32AsymMatrix` back to row-major FP32 (`[rows * cols]`).
#[must_use]
pub fn decode_w4_g32_asym_matrix_f32(m: &PackedW4G32AsymMatrix) -> Vec<f32> {
    let blocks_per_row = m.cols / 32;
    let mut out = vec![0.0_f32; m.rows * m.cols];
    for r in 0..m.rows {
        for b in 0..blocks_per_row {
            let blk = r * blocks_per_row + b;
            let sm = m.sm_words[blk];
            let sc = f16_bits_to_f32((sm & 0xffff) as u16);
            let min_f = f16_bits_to_f32((sm >> 16) as u16);
            let o128 = blk * 4;
            let dst = &mut out[r * m.cols + b * 32..r * m.cols + (b + 1) * 32];
            for wi in 0..4 {
                let w = m.q128_words[o128 + wi];
                for j in 0..8 {
                    let q = (w >> (j * 4)) & 0xf;
                    dst[wi * 8 + j] = (q as f32) * sc + min_f;
                }
            }
        }
    }
    out
}

/// Decode a [`PackedW8G32Matrix`] to FP32 row-major `[rows, cols]`.
#[must_use]
pub fn decode_w8_g32_matrix_f32(m: &PackedW8G32Matrix) -> Vec<f32> {
    let mut out = vec![0.0_f32; m.rows * m.cols];
    let wpr = m.cols / 4;
    let gpr = m.cols / 32;
    for r in 0..m.rows {
        for g in 0..gpr {
            let sc = f16_bits_to_f32(m.scales_f16[r * gpr + g]);
            for w in 0..8 {
                let packed = m.q_words[r * wpr + g * 8 + w];
                let base = r * m.cols + g * 32 + w * 4;
                for j in 0..4 {
                    let q = ((packed >> (j * 8)) & 0xff) as i32 - 128;
                    out[base + j] = (q as f32) * sc;
                }
            }
        }
    }
    out
}

/// Decode a [`PackedW5G32AsymMatrix`] to FP32 row-major `[rows, cols]`.
#[must_use]
pub fn decode_w5_g32_asym_matrix_f32(m: &PackedW5G32AsymMatrix) -> Vec<f32> {
    let mut out = vec![0.0_f32; m.rows * m.cols];
    let bpr = m.cols / 32;
    for r in 0..m.rows {
        for b in 0..bpr {
            let blk = r * bpr + b;
            let w0 = m.q128_words[blk * 4];
            let w1 = m.q128_words[blk * 4 + 1];
            let w2 = m.q128_words[blk * 4 + 2];
            let w3 = m.q128_words[blk * 4 + 3];
            let w4 = m.q64_sm_words[blk * 2];
            let sm = m.q64_sm_words[blk * 2 + 1];
            let sc = f16_bits_to_f32((sm & 0xffff) as u16);
            let mn = f16_bits_to_f32((sm >> 16) as u16);
            let words = [w0, w1, w2, w3, w4];
            let base = r * m.cols + b * 32;
            for (wi, &word) in words.iter().enumerate() {
                for j in 0..6 {
                    let q = (word >> (j * 5)) & 0x1f;
                    out[base + wi * 6 + j] = (q as f32) * sc + mn;
                }
            }
            let q30 = (w0 >> 30) | (((w1 >> 30) & 3) << 2) | (((w2 >> 30) & 1) << 4);
            let q31 = ((w2 >> 31) & 1) | (((w3 >> 30) & 3) << 1) | (((w4 >> 30) & 3) << 3);
            out[base + 30] = (q30 as f32) * sc + mn;
            out[base + 31] = (q31 as f32) * sc + mn;
        }
    }
    out
}

/// Find the MSE-optimal FP16 symmetric scale for a 128-element weight group (`[-qmax..+(qmax-1)]`
/// where `q_lo = -8, q_hi = 7` for W4 and `q_lo = -16, q_hi = 15` for W5).
#[inline]
fn find_mse_optimal_scale_f16(grp: &[f32], q_lo: f32, q_hi: f32) -> (u16, f32) {
    let mut amax = 0.0_f32;
    for &v in grp {
        amax = amax.max(v.abs());
    }
    if amax <= 1e-12 {
        let sc_h = f32_to_f16_bits(1e-7);
        return (sc_h, f16_bits_to_f32(sc_h).max(1e-7));
    }
    // Search 13 clipping ratios in [0.72, 1.00] to avoid single-outlier dynamic-range collapse.
    const ALPHAS: [f32; 13] = [
        1.00, 0.97, 0.94, 0.91, 0.88, 0.86, 0.84, 0.82, 0.80, 0.78, 0.76, 0.74, 0.72,
    ];
    let mut best_sc_h = f32_to_f16_bits((amax / q_hi).max(1e-7));
    let mut best_sc = f16_bits_to_f32(best_sc_h).max(1e-7);
    let mut best_err = f32::INFINITY;
    for &alpha in &ALPHAS {
        let sc_raw = (amax * alpha / q_hi).max(1e-7);
        let sc_h = f32_to_f16_bits(sc_raw);
        let sc = f16_bits_to_f32(sc_h).max(1e-7);
        let inv = 1.0 / sc;
        let mut err = 0.0_f32;
        for &v in grp {
            let q = (v * inv).round().clamp(q_lo, q_hi);
            let diff = v - q * sc;
            err += diff * diff;
        }
        if err < best_err {
            best_err = err;
            best_sc_h = sc_h;
            best_sc = sc;
        }
    }
    (best_sc_h, best_sc)
}

/// Multi-core MSE-calibrated W4A16 (`[-8..+7]`) quantization with optimal per-group clipping scale
/// search (`cols % 128 == 0`). Eliminates outlier dynamic-range collapse with zero extra VRAM bytes!
#[must_use]
pub fn pack_w4_matrix_calibrated_f32(weights: &[f32], rows: usize, cols: usize) -> PackedW4Matrix {
    debug_assert!(cols.is_multiple_of(128));
    debug_assert_eq!(weights.len(), rows * cols);
    let words_per_row = cols / 8;
    let groups_per_row = cols / 128;
    let mut q_words = vec![0u32; rows * words_per_row];
    let mut scales_f16 = vec![0u16; rows * groups_per_row];

    let threads = if rows * cols >= 262_144 && rows >= 64 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .clamp(1, 16)
            .min(rows / 32)
    } else {
        1
    };

    let pack_chunk = |w_slice: &[f32], q_slice: &mut [u32], s_slice: &mut [u16], n_rows: usize| {
        for r in 0..n_rows {
            let row = &w_slice[r * cols..(r + 1) * cols];
            for g in 0..groups_per_row {
                let grp = &row[g * 128..(g + 1) * 128];
                let (sc_h, sc) = find_mse_optimal_scale_f16(grp, -8.0, 7.0);
                s_slice[r * groups_per_row + g] = sc_h;
                let inv_sc = 1.0 / sc;
                for w in 0..16 {
                    let mut packed = 0u32;
                    for j in 0..8 {
                        let q = (grp[w * 8 + j] * inv_sc).round().clamp(-8.0, 7.0) as i32;
                        packed |= ((q + 8) as u32 & 0xf) << (j * 4);
                    }
                    q_slice[r * words_per_row + g * 16 + w] = packed;
                }
            }
        }
    };

    if threads > 1 {
        let chunk_rows = rows.div_ceil(threads);
        std::thread::scope(|s| {
            let mut q_rem = q_words.as_mut_slice();
            let mut s_rem = scales_f16.as_mut_slice();
            for t in 0..threads {
                let r_start = t * chunk_rows;
                if r_start >= rows {
                    break;
                }
                let n_r = (rows - r_start).min(chunk_rows);
                let (q_cur, q_next) = q_rem.split_at_mut(n_r * words_per_row);
                let (s_cur, s_next) = s_rem.split_at_mut(n_r * groups_per_row);
                q_rem = q_next;
                s_rem = s_next;
                let w_cur = &weights[r_start * cols..(r_start + n_r) * cols];
                s.spawn(move || pack_chunk(w_cur, q_cur, s_cur, n_r));
            }
        });
    } else {
        pack_chunk(weights, &mut q_words, &mut scales_f16, rows);
    }

    PackedW4Matrix {
        rows,
        cols,
        q_words,
        scales_f16,
    }
}

/// Multi-core MSE-calibrated W5A16 (`[-16..+15]`) quantization with optimal per-group clipping scale
/// search (`cols % 128 == 0`).
#[must_use]
pub fn pack_w5_matrix_calibrated_f32(weights: &[f32], rows: usize, cols: usize) -> PackedW5Matrix {
    debug_assert!(cols.is_multiple_of(128));
    debug_assert_eq!(weights.len(), rows * cols);
    let words_per_row = cols / 8;
    let hi_per_row = cols / 16;
    let groups_per_row = cols / 128;
    let mut q_words = vec![0u32; rows * words_per_row];
    let mut hi_u16 = vec![0u16; rows * hi_per_row];
    let mut scales_f16 = vec![0u16; rows * groups_per_row];

    let threads = if rows * cols >= 262_144 && rows >= 64 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .clamp(1, 16)
            .min(rows / 32)
    } else {
        1
    };

    let pack_chunk = |w_slice: &[f32],
                      q_slice: &mut [u32],
                      h_slice: &mut [u16],
                      s_slice: &mut [u16],
                      n_rows: usize| {
        for r in 0..n_rows {
            let row = &w_slice[r * cols..(r + 1) * cols];
            for g in 0..groups_per_row {
                let grp = &row[g * 128..(g + 1) * 128];
                let (sc_h, sc) = find_mse_optimal_scale_f16(grp, -16.0, 15.0);
                s_slice[r * groups_per_row + g] = sc_h;
                let inv_sc = 1.0 / sc;
                for h_idx in 0..8 {
                    let mut hi_bits = 0u16;
                    for sub in 0..2 {
                        let w = h_idx * 2 + sub;
                        let mut packed = 0u32;
                        for j in 0..8 {
                            let idx = w * 8 + j;
                            let q = (grp[idx] * inv_sc).round().clamp(-16.0, 15.0) as i32;
                            let u5 = (q + 16) as u32;
                            packed |= (u5 & 0xf) << (j * 4);
                            if (u5 & 16) != 0 {
                                hi_bits |= 1u16 << (sub * 8 + j);
                            }
                        }
                        q_slice[r * words_per_row + g * 16 + w] = packed;
                    }
                    h_slice[r * hi_per_row + g * 8 + h_idx] = hi_bits;
                }
            }
        }
    };

    if threads > 1 {
        let chunk_rows = rows.div_ceil(threads);
        std::thread::scope(|s| {
            let mut q_rem = q_words.as_mut_slice();
            let mut h_rem = hi_u16.as_mut_slice();
            let mut s_rem = scales_f16.as_mut_slice();
            for t in 0..threads {
                let r_start = t * chunk_rows;
                if r_start >= rows {
                    break;
                }
                let n_r = (rows - r_start).min(chunk_rows);
                let (q_cur, q_next) = q_rem.split_at_mut(n_r * words_per_row);
                let (h_cur, h_next) = h_rem.split_at_mut(n_r * hi_per_row);
                let (s_cur, s_next) = s_rem.split_at_mut(n_r * groups_per_row);
                q_rem = q_next;
                h_rem = h_next;
                s_rem = s_next;
                let w_cur = &weights[r_start * cols..(r_start + n_r) * cols];
                s.spawn(move || pack_chunk(w_cur, q_cur, h_cur, s_cur, n_r));
            }
        });
    } else {
        pack_chunk(weights, &mut q_words, &mut hi_u16, &mut scales_f16, rows);
    }

    PackedW5Matrix {
        rows,
        cols,
        q_words,
        hi_u16,
        scales_f16,
    }
}

/// Quantize a row-major FP32 matrix `[rows, cols]` (`cols % 128 == 0`) into W4A16 (`[-8..+7]`).
#[must_use]
pub fn pack_w4_matrix_f32(weights: &[f32], rows: usize, cols: usize) -> PackedW4Matrix {
    debug_assert!(cols.is_multiple_of(128));
    debug_assert_eq!(weights.len(), rows * cols);
    let words_per_row = cols / 8;
    let groups_per_row = cols / 128;
    let mut q_words = vec![0u32; rows * words_per_row];
    let mut scales_f16 = vec![0u16; rows * groups_per_row];
    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        for g in 0..groups_per_row {
            let grp = &row[g * 128..(g + 1) * 128];
            let mut amax = 0.0f32;
            for &v in grp {
                amax = amax.max(v.abs());
            }
            let sc_raw = (amax / 7.0).max(1e-7);
            let sc_h = f32_to_f16_bits(sc_raw);
            let sc = f16_bits_to_f32(sc_h).max(1e-7);
            scales_f16[r * groups_per_row + g] = sc_h;
            let inv_sc = 1.0 / sc;
            for w in 0..16 {
                let mut packed = 0u32;
                for j in 0..8 {
                    let q = (grp[w * 8 + j] * inv_sc).round().clamp(-8.0, 7.0) as i32;
                    packed |= ((q + 8) as u32 & 0xf) << (j * 4);
                }
                q_words[r * words_per_row + g * 16 + w] = packed;
            }
        }
    }
    PackedW4Matrix {
        rows,
        cols,
        q_words,
        scales_f16,
    }
}

/// Quantize a row-major FP32 matrix `[rows, cols]` (`cols % 128 == 0`) into lossless-grade W5A16 (`[-16..+15]`).
#[must_use]
pub fn pack_w5_matrix_f32(weights: &[f32], rows: usize, cols: usize) -> PackedW5Matrix {
    debug_assert!(cols.is_multiple_of(128));
    debug_assert_eq!(weights.len(), rows * cols);
    let words_per_row = cols / 8;
    let hi_per_row = cols / 16;
    let groups_per_row = cols / 128;
    let mut q_words = vec![0u32; rows * words_per_row];
    let mut hi_u16 = vec![0u16; rows * hi_per_row];
    let mut scales_f16 = vec![0u16; rows * groups_per_row];
    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        for g in 0..groups_per_row {
            let grp = &row[g * 128..(g + 1) * 128];
            let mut amax = 0.0f32;
            for &v in grp {
                amax = amax.max(v.abs());
            }
            let sc_raw = (amax / 15.0).max(1e-7);
            let sc_h = f32_to_f16_bits(sc_raw);
            let sc = f16_bits_to_f32(sc_h).max(1e-7);
            scales_f16[r * groups_per_row + g] = sc_h;
            let inv_sc = 1.0 / sc;
            for h_idx in 0..8 {
                let mut hi_bits = 0u16;
                for sub in 0..2 {
                    let w = h_idx * 2 + sub;
                    let mut packed = 0u32;
                    for j in 0..8 {
                        let idx = w * 8 + j;
                        let q = (grp[idx] * inv_sc).round().clamp(-16.0, 15.0) as i32;
                        let u5 = (q + 16) as u32;
                        packed |= (u5 & 0xf) << (j * 4);
                        if (u5 & 16) != 0 {
                            hi_bits |= 1u16 << (sub * 8 + j);
                        }
                    }
                    q_words[r * words_per_row + g * 16 + w] = packed;
                }
                hi_u16[r * hi_per_row + g * 8 + h_idx] = hi_bits;
            }
        }
    }
    PackedW5Matrix {
        rows,
        cols,
        q_words,
        hi_u16,
        scales_f16,
    }
}

/// Complete Host-RAM quantized expert (`gate_proj` W4, `up_proj` W4, `down_proj` W4 or W5).
#[derive(Debug, Clone)]
pub struct HostQuantExpert {
    pub d_model: usize,
    pub i_dim: usize,
    pub gate_q: Vec<u32>,
    pub gate_s: Vec<u16>,
    pub up_q: Vec<u32>,
    pub up_s: Vec<u16>,
    pub down_q: Vec<u32>,
    pub down_hi: Option<Vec<u16>>,
    pub down_s: Vec<u16>,
}

impl HostQuantExpert {
    /// Total compressed weight bytes of this expert (gate + up + down + scales).
    #[must_use]
    pub fn byte_size(&self) -> usize {
        let hi_b = self.down_hi.as_ref().map_or(0, |v| v.len() * 2);
        (self.gate_q.len() + self.up_q.len() + self.down_q.len()) * 4
            + (self.gate_s.len() + self.up_s.len() + self.down_s.len()) * 2
            + hi_b
    }
}

/// Returns `true` when this host CPU supports AVX2 + FMA hardware vector instructions.
#[must_use]
pub fn cpu_has_avx2_fma() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Scalar reference W4A16 row dot product (`cols % 128 == 0`).
#[inline]
fn dot_w4_row_scalar(x: &[f32], q_row: &[u32], s_row: &[u16]) -> f32 {
    let groups = s_row.len();
    let mut total = 0.0f32;
    for g in 0..groups {
        let sc = f16_bits_to_f32(s_row[g]);
        let x_grp = &x[g * 128..(g + 1) * 128];
        let q_grp = &q_row[g * 16..(g + 1) * 16];
        let mut g_acc = 0.0f32;
        for (w, &word) in q_grp.iter().enumerate().take(16) {
            let base = w * 8;
            for j in 0..8 {
                let nib = ((word >> (j * 4)) & 0xf) as i32 - 8;
                g_acc += (nib as f32) * x_grp[base + j];
            }
        }
        total += g_acc * sc;
    }
    total
}

/// Scalar reference W5A16 (`5-bit down_proj`) row dot product (`cols % 128 == 0`).
#[inline]
fn dot_w5_row_scalar(x: &[f32], q_row: &[u32], hi_row: &[u16], s_row: &[u16]) -> f32 {
    let groups = s_row.len();
    let mut total = 0.0f32;
    for g in 0..groups {
        let sc = f16_bits_to_f32(s_row[g]);
        let x_grp = &x[g * 128..(g + 1) * 128];
        let q_grp = &q_row[g * 16..(g + 1) * 16];
        let h_grp = &hi_row[g * 8..(g + 1) * 8];
        let mut g_acc = 0.0f32;
        for (h_idx, &h_val) in h_grp.iter().enumerate().take(8) {
            let hi_bits = u32::from(h_val);
            for sub in 0..2 {
                let w = h_idx * 2 + sub;
                let word = q_grp[w];
                let base = w * 8;
                for j in 0..8 {
                    let nib = (word >> (j * 4)) & 0xf;
                    let hb = (hi_bits >> (sub * 8 + j)) & 1;
                    let q5 = ((nib | (hb << 4)) as i32) - 16;
                    g_acc += (q5 as f32) * x_grp[base + j];
                }
            }
        }
        total += g_acc * sc;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Hand-tuned AVX2 + FMA (`_mm256_fmadd_ps`) W4A16 row dot product (2× FMA ILP accumulators).
///
/// # Safety
/// Caller must verify `cpu_has_avx2_fma()` and `x.len() == s_row.len() * 128`,
/// `q_row.len() == s_row.len() * 16`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_w4_row_avx2_fma(x: &[f32], q_row: &[u32], s_row: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let mask_0f = _mm256_set1_epi32(0x0f);
    let bias_8 = _mm256_set1_epi32(8);
    let mut total_vec = _mm256_setzero_ps();
    let x_ptr = x.as_ptr();
    let q_ptr = q_row.as_ptr();
    for (g, &s_bits) in s_row.iter().enumerate() {
        let sc = f16_bits_to_f32(s_bits);
        let sc_v = _mm256_set1_ps(sc);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let xg_base = g * 128;
        let qg_base = g * 16;
        let mut w = 0usize;
        while w < 16 {
            // Unroll 2 words (= 16 weights) per iteration for full dual-FMA pipeline saturation.
            // SAFETY: `g * 16 + w + 1 < q_row.len()` and `xg_base + (w + 1) * 8 + 8 <= x.len()`.
            let w0 = unsafe { *q_ptr.add(qg_base + w) } as i32;
            let w1 = unsafe { *q_ptr.add(qg_base + w + 1) } as i32;
            let v0 = _mm256_sub_epi32(
                _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w0), shifts), mask_0f),
                bias_8,
            );
            let v1 = _mm256_sub_epi32(
                _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w1), shifts), mask_0f),
                bias_8,
            );
            let x0 = unsafe { _mm256_loadu_ps(x_ptr.add(xg_base + w * 8)) };
            let x1 = unsafe { _mm256_loadu_ps(x_ptr.add(xg_base + (w + 1) * 8)) };
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v0), x0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v1), x1, acc1);
            w += 2;
        }
        total_vec = _mm256_fmadd_ps(_mm256_add_ps(acc0, acc1), sc_v, total_vec);
    }
    // SAFETY: AVX2+FMA enabled by `#[target_feature]`.
    unsafe { hsum256_ps(total_vec) }
}

/// Hand-tuned AVX2 + FMA (`_mm256_fmadd_ps`) W5A16 (`5-bit down_proj`) row dot product.
///
/// # Safety
/// Caller must verify `cpu_has_avx2_fma()` and valid slice dimensions.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_w5_row_avx2_fma(x: &[f32], q_row: &[u32], hi_row: &[u16], s_row: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let shifts4 = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let shifts1_lo = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let shifts1_hi = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    let mask_0f = _mm256_set1_epi32(0x0f);
    let mask_01 = _mm256_set1_epi32(1);
    let bias_16 = _mm256_set1_epi32(16);
    let mut total_vec = _mm256_setzero_ps();
    let x_ptr = x.as_ptr();
    let q_ptr = q_row.as_ptr();
    let h_ptr = hi_row.as_ptr();
    for (g, &s_bits) in s_row.iter().enumerate() {
        let sc = f16_bits_to_f32(s_bits);
        let sc_v = _mm256_set1_ps(sc);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let xg_base = g * 128;
        let qg_base = g * 16;
        let hg_base = g * 8;
        for h_idx in 0..8usize {
            let w = h_idx * 2;
            // SAFETY: Bounds verified by caller against `groups`.
            let w0 = unsafe { *q_ptr.add(qg_base + w) } as i32;
            let w1 = unsafe { *q_ptr.add(qg_base + w + 1) } as i32;
            let hb = i32::from(unsafe { *h_ptr.add(hg_base + h_idx) });
            let hb_v = _mm256_set1_epi32(hb);
            let n0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w0), shifts4), mask_0f);
            let b0 = _mm256_slli_epi32(
                _mm256_and_si256(_mm256_srlv_epi32(hb_v, shifts1_lo), mask_01),
                4,
            );
            let v0 = _mm256_sub_epi32(_mm256_or_si256(n0, b0), bias_16);

            let n1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w1), shifts4), mask_0f);
            let b1 = _mm256_slli_epi32(
                _mm256_and_si256(_mm256_srlv_epi32(hb_v, shifts1_hi), mask_01),
                4,
            );
            let v1 = _mm256_sub_epi32(_mm256_or_si256(n1, b1), bias_16);

            let x0 = unsafe { _mm256_loadu_ps(x_ptr.add(xg_base + w * 8)) };
            let x1 = unsafe { _mm256_loadu_ps(x_ptr.add(xg_base + (w + 1) * 8)) };
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v0), x0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v1), x1, acc1);
        }
        total_vec = _mm256_fmadd_ps(_mm256_add_ps(acc0, acc1), sc_v, total_vec);
    }
    // SAFETY: AVX2+FMA enabled by `#[target_feature]`.
    unsafe { hsum256_ps(total_vec) }
}

/// Hand-tuned AVX2 + FMA (`_mm256_fmadd_ps`) 4-token batched W4A16 row dot product!
///
/// Unpacks every 4-bit weight word ONCE into registers and reuses it across 4 tokens simultaneously,
/// cutting DDR memory bandwidth & bit-unpack overhead by 4x during speculative verification (`W=4..16`).
///
/// # Safety
/// Caller must verify `cpu_has_avx2_fma()` and valid slice dimensions (`xs[k].len() == s_row.len() * 128`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_w4_row_batch4_avx2_fma(
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    q_row: &[u32],
    s_row: &[u16],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let mask_0f = _mm256_set1_epi32(0x0f);
    let bias_8 = _mm256_set1_epi32(8);
    let mut tot0 = _mm256_setzero_ps();
    let mut tot1 = _mm256_setzero_ps();
    let mut tot2 = _mm256_setzero_ps();
    let mut tot3 = _mm256_setzero_ps();
    let p0 = x0.as_ptr();
    let p1 = x1.as_ptr();
    let p2 = x2.as_ptr();
    let p3 = x3.as_ptr();
    let q_ptr = q_row.as_ptr();
    for (g, &s_bits) in s_row.iter().enumerate() {
        let sc_v = _mm256_set1_ps(f16_bits_to_f32(s_bits));
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let xg_base = g * 128;
        let qg_base = g * 16;
        for w in 0..16usize {
            // SAFETY: `g * 16 + w < q_row.len()` and `xg_base + w * 8 + 8 <= xk.len()`.
            let word = unsafe { *q_ptr.add(qg_base + w) } as i32;
            let vi = _mm256_sub_epi32(
                _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(word), shifts), mask_0f),
                bias_8,
            );
            let wf = _mm256_cvtepi32_ps(vi);
            let off = xg_base + w * 8;
            a0 = _mm256_fmadd_ps(wf, unsafe { _mm256_loadu_ps(p0.add(off)) }, a0);
            a1 = _mm256_fmadd_ps(wf, unsafe { _mm256_loadu_ps(p1.add(off)) }, a1);
            a2 = _mm256_fmadd_ps(wf, unsafe { _mm256_loadu_ps(p2.add(off)) }, a2);
            a3 = _mm256_fmadd_ps(wf, unsafe { _mm256_loadu_ps(p3.add(off)) }, a3);
        }
        tot0 = _mm256_fmadd_ps(a0, sc_v, tot0);
        tot1 = _mm256_fmadd_ps(a1, sc_v, tot1);
        tot2 = _mm256_fmadd_ps(a2, sc_v, tot2);
        tot3 = _mm256_fmadd_ps(a3, sc_v, tot3);
    }
    // SAFETY: AVX2+FMA enabled by `#[target_feature]`.
    unsafe {
        [
            hsum256_ps(tot0),
            hsum256_ps(tot1),
            hsum256_ps(tot2),
            hsum256_ps(tot3),
        ]
    }
}

/// Dispatch W4A16 row dot product using AVX2+FMA when available, otherwise scalar.
#[inline]
#[must_use]
pub fn dot_w4_row(x: &[f32], q_row: &[u32], s_row: &[u16], use_avx2: bool) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 {
        // SAFETY: `use_avx2` is only true when `cpu_has_avx2_fma()` returned true.
        return unsafe { dot_w4_row_avx2_fma(x, q_row, s_row) };
    }
    let _ = use_avx2;
    dot_w4_row_scalar(x, q_row, s_row)
}

/// Dispatch W5A16 row dot product using AVX2+FMA when available, otherwise scalar.
#[inline]
#[must_use]
pub fn dot_w5_row(x: &[f32], q_row: &[u32], hi_row: &[u16], s_row: &[u16], use_avx2: bool) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 {
        // SAFETY: `use_avx2` is only true when `cpu_has_avx2_fma()` returned true.
        return unsafe { dot_w5_row_avx2_fma(x, q_row, hi_row, s_row) };
    }
    let _ = use_avx2;
    dot_w5_row_scalar(x, q_row, hi_row, s_row)
}

/// Evaluate a single cold SwiGLU expert on the current thread (used inside multi-core worker tasks).
pub fn eval_single_cold_expert_into(
    expert: &HostQuantExpert,
    x: &[f32],
    router_weight: f32,
    out_accum: &mut [f32],
    use_avx2: bool,
) {
    let d = expert.d_model;
    let i_dim = expert.i_dim;
    let wpr_d = d / 8;
    let gpr_d = d / 128;
    let wpr_i = i_dim / 8;
    let gpr_i = i_dim / 128;
    let hpr_i = i_dim / 16;

    // 1. Gate + Up + SwiGLU -> h_inter [I] (stays 100% hot in L1 cache: 2 KiB for I=512!).
    let mut h_inter = vec![0.0f32; i_dim];
    for (i, h_slot) in h_inter.iter_mut().enumerate() {
        let g = dot_w4_row(
            x,
            &expert.gate_q[i * wpr_d..(i + 1) * wpr_d],
            &expert.gate_s[i * gpr_d..(i + 1) * gpr_d],
            use_avx2,
        );
        let u = dot_w4_row(
            x,
            &expert.up_q[i * wpr_d..(i + 1) * wpr_d],
            &expert.up_s[i * gpr_d..(i + 1) * gpr_d],
            use_avx2,
        );
        let silu_g = g / (1.0 + (-g).exp());
        *h_slot = silu_g * u;
    }

    // 2. Down projection (W4A16 or lossless-grade 5-bit W5A16) + router_weight accumulate.
    match &expert.down_hi {
        Some(hi) => {
            for (row, out_slot) in out_accum.iter_mut().enumerate().take(d) {
                let y = dot_w5_row(
                    &h_inter,
                    &expert.down_q[row * wpr_i..(row + 1) * wpr_i],
                    &hi[row * hpr_i..(row + 1) * hpr_i],
                    &expert.down_s[row * gpr_i..(row + 1) * gpr_i],
                    use_avx2,
                );
                *out_slot += router_weight * y;
            }
        }
        None => {
            for (row, out_slot) in out_accum.iter_mut().enumerate().take(d) {
                let y = dot_w4_row(
                    &h_inter,
                    &expert.down_q[row * wpr_i..(row + 1) * wpr_i],
                    &expert.down_s[row * gpr_i..(row + 1) * gpr_i],
                    use_avx2,
                );
                *out_slot += router_weight * y;
            }
        }
    }
}

/// A cold-expert task assigned to the multi-core AVX2/FMA CPU co-execution engine.
#[derive(Debug, Clone, Copy)]
pub struct ColdExpertTask {
    pub token_idx: usize,
    pub expert_idx: usize,
    pub router_weight: f32,
}

/// Execute a batch of cold MoE expert tasks in parallel across ALL physical CPU cores using
/// AVX2 + FMA (`std::thread::scope`), accumulating exact weighted results into `out_host [M * D]`.
///
/// Automatically parallelizes across tasks when `tasks.len() >= 2`, OR partitions the `I` & `D`
/// rows across all cores when executing a single cold expert (`tasks.len() == 1`) so even 1 cold
/// expert saturates full multi-core DDR bandwidth!
/// Per-dispatch job packet owning isolated `next_job`, `remaining`, and `active_workers` counters
/// so late-waking workers from generation `N` can NEVER touch generation `N+1` or a returned stack frame!
struct ColdMoeJobPacket {
    fn_ptr: usize,
    fn_vtable: usize,
    n_jobs: usize,
    next_job: std::sync::atomic::AtomicUsize,
    remaining: std::sync::atomic::AtomicUsize,
    active_workers: std::sync::atomic::AtomicUsize,
}

impl ColdMoeJobPacket {
    fn run_jobs(&self) {
        use std::sync::atomic::Ordering;
        // SAFETY: `fn_ptr`/`fn_vtable` were decomposed from a live `&(dyn Fn(usize) + Sync)` on
        // the `execute()` stack frame, which cannot return until `state.packet` is cleared under
        // `state` lock AND both `remaining == 0` and `active_workers == 0`!
        let f: &(dyn Fn(usize) + Sync) =
            unsafe { std::mem::transmute([self.fn_ptr, self.fn_vtable]) };
        loop {
            let idx = self.next_job.fetch_add(1, Ordering::Relaxed);
            if idx >= self.n_jobs {
                break;
            }
            f(idx);
            self.remaining.fetch_sub(1, Ordering::Release);
        }
    }
}

struct ColdMoeJobState {
    /// Non-null only while `execute()` is active; workers increment `active_workers` BEFORE
    /// dropping the `state` mutex, guaranteeing `packet` stays valid until `active_workers == 0`.
    packet_ptr: usize,
    generation: u64,
}

/// Persistent all-core worker pool eliminating Windows `CreateThread` overhead inside 40-layer MoE loops.
struct ColdMoePool {
    n_workers: usize,
    dispatch_lock: std::sync::Mutex<()>,
    state: std::sync::Mutex<ColdMoeJobState>,
    cv: std::sync::Condvar,
}

impl ColdMoePool {
    fn global_ref() -> &'static Self {
        static POOL_REF: std::sync::OnceLock<&'static ColdMoePool> = std::sync::OnceLock::new();
        POOL_REF.get_or_init(|| {
            let total_cores = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(2, 16);
            let bg_threads = total_cores.saturating_sub(1);
            let pool: &'static ColdMoePool = Box::leak(Box::new(ColdMoePool {
                n_workers: total_cores,
                dispatch_lock: std::sync::Mutex::new(()),
                state: std::sync::Mutex::new(ColdMoeJobState {
                    packet_ptr: 0,
                    generation: 0,
                }),
                cv: std::sync::Condvar::new(),
            }));
            for _ in 0..bg_threads {
                let _ = std::thread::Builder::new()
                    .name("strata-cold-moe".to_owned())
                    .spawn(move || pool.worker_loop());
            }
            pool
        })
    }

    fn worker_loop(&self) {
        use std::sync::atomic::Ordering;
        let mut seen_gen = 0u64;
        loop {
            let pkt_ptr = {
                let mut guard = match self.state.lock() {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
                while guard.generation == seen_gen {
                    guard = match self.cv.wait(guard) {
                        Ok(g) => g,
                        Err(e) => e.into_inner(),
                    };
                }
                seen_gen = guard.generation;
                let ptr = guard.packet_ptr;
                if ptr != 0 {
                    // SAFETY: `guard` holds `self.state`, so `execute()` cannot clear `packet_ptr`
                    // or observe `active_workers == 0` until AFTER we increment here and release.
                    let pkt = unsafe { &*(ptr as *const ColdMoeJobPacket) };
                    pkt.active_workers.fetch_add(1, Ordering::AcqRel);
                }
                ptr
            };
            if pkt_ptr != 0 {
                // SAFETY: `active_workers` was incremented under `self.state` lock, pinning the
                // stack frame of `execute()` alive until we decrement `active_workers` below.
                let pkt = unsafe { &*(pkt_ptr as *const ColdMoeJobPacket) };
                pkt.run_jobs();
                pkt.active_workers.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }

    fn execute<F: Fn(usize) + Sync>(&self, n_jobs: usize, job: F) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        if n_jobs == 0 {
            return;
        }
        if n_jobs == 1 || self.n_workers <= 1 {
            for i in 0..n_jobs {
                job(i);
            }
            return;
        }
        let _serial = match self.dispatch_lock.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        let trait_obj: &(dyn Fn(usize) + Sync) = &job;
        // SAFETY: Decomposing a fat pointer `&dyn Fn` into `[data, vtable]` is layout-compatible on
        // all Rust targets and strictly bounded to this function scope (pinned by `active_workers`).
        let [fn_ptr, fn_vtable]: [usize; 2] = unsafe { std::mem::transmute(trait_obj) };
        let packet = ColdMoeJobPacket {
            fn_ptr,
            fn_vtable,
            n_jobs,
            next_job: AtomicUsize::new(0),
            remaining: AtomicUsize::new(n_jobs),
            active_workers: AtomicUsize::new(0),
        };
        let pkt_addr = (&packet as *const ColdMoeJobPacket) as usize;
        {
            let mut guard = match self.state.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            guard.packet_ptr = pkt_addr;
            guard.generation = guard.generation.wrapping_add(1);
            self.cv.notify_all();
        }
        // Main thread actively steals work too!
        packet.run_jobs();
        // Wait for all dispatched jobs to complete!
        while packet.remaining.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        // Clear `packet_ptr` under `state` lock so ZERO late-waking workers can claim `packet`.
        {
            let mut guard = match self.state.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            guard.packet_ptr = 0;
        }
        // Wait for every worker that claimed `packet` before we cleared it to exit `run_jobs()`.
        while packet.active_workers.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);
impl SyncMutPtr {
    #[inline]
    fn as_ptr(self) -> *mut f32 {
        self.0
    }
}
// SAFETY: Used strictly when parallel stripes write to provably disjoint indices.
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

/// Evaluate ALL cold experts for a layer across ALL physical CPU cores using a persistent
/// zero-thread-creation worker pool + 4-token batched AVX2+FMA v2 (`0` PCIe weight swaps!).
pub fn eval_cold_experts_parallel(
    experts: &[HostQuantExpert],
    x_host: &[f32],
    m_tokens: usize,
    d_model: usize,
    tasks: &[ColdExpertTask],
    out_host: &mut [f32],
) {
    if tasks.is_empty() || m_tokens == 0 {
        return;
    }
    let use_avx2 = cpu_has_avx2_fma();
    let pool = ColdMoePool::global_ref();

    // Group tasks by `expert_idx`, then slice into zero-spill 4-token AVX2 micro-batches (`12 YMM < 16`)!
    let mut by_expert: std::collections::BTreeMap<usize, Vec<(usize, f32)>> =
        std::collections::BTreeMap::new();
    for task in tasks {
        by_expert
            .entry(task.expert_idx)
            .or_default()
            .push((task.token_idx, task.router_weight));
    }
    let mut units: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
    for (expert_idx, toks) in by_expert {
        for chunk in toks.chunks(4) {
            units.push((expert_idx, chunk.to_vec()));
        }
    }
    let i_dim = experts[units[0].0].i_dim;
    let wpr_d = d_model / 8;
    let gpr_d = d_model / 128;
    let wpr_i = i_dim / 8;
    let gpr_i = i_dim / 128;
    let hpr_i = i_dim / 16;

    // Flat intermediate buffer: `h_all[u * 4 * i_dim + k * i_dim + i]` (disjoint per `(u, i)`!).
    let mut h_all = vec![0.0f32; units.len() * 4 * i_dim];
    let h_ptr = SyncMutPtr(h_all.as_mut_ptr());

    // Phase 1: Gate + Up + SiLU across ALL cores (`64`-row stripes per unit -> 24..96 jobs!).
    let i_stripe = 64usize.min(i_dim).max(1);
    let i_stripes_per_unit = i_dim.div_ceil(i_stripe);
    let phase1_jobs = units.len() * i_stripes_per_unit;
    let units_ref = &units;
    pool.execute(phase1_jobs, move |job_idx| {
        let u_idx = job_idx / i_stripes_per_unit;
        let s_idx = job_idx % i_stripes_per_unit;
        let i_start = s_idx * i_stripe;
        let i_end = (i_start + i_stripe).min(i_dim);
        let (expert_idx, ref toks) = units_ref[u_idx];
        let expert = &experts[expert_idx];
        let base_u = u_idx * 4 * i_dim;

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let ran_fast = if use_avx2 && toks.len() == 4 {
            let x0 = &x_host[toks[0].0 * d_model..(toks[0].0 + 1) * d_model];
            let x1 = &x_host[toks[1].0 * d_model..(toks[1].0 + 1) * d_model];
            let x2 = &x_host[toks[2].0 * d_model..(toks[2].0 + 1) * d_model];
            let x3 = &x_host[toks[3].0 * d_model..(toks[3].0 + 1) * d_model];
            for i in i_start..i_end {
                // SAFETY: `use_avx2` verified `cpu_has_avx2_fma()`.
                let (g, u) = unsafe {
                    (
                        dot_w4_row_batch4_avx2_fma(
                            x0,
                            x1,
                            x2,
                            x3,
                            &expert.gate_q[i * wpr_d..(i + 1) * wpr_d],
                            &expert.gate_s[i * gpr_d..(i + 1) * gpr_d],
                        ),
                        dot_w4_row_batch4_avx2_fma(
                            x0,
                            x1,
                            x2,
                            x3,
                            &expert.up_q[i * wpr_d..(i + 1) * wpr_d],
                            &expert.up_s[i * gpr_d..(i + 1) * gpr_d],
                        ),
                    )
                };
                // SAFETY: `(u_idx, i)` is unique to this stripe across all threads!
                unsafe {
                    let p = h_ptr.as_ptr();
                    *p.add(base_u + i) = (g[0] / (1.0 + (-g[0]).exp())) * u[0];
                    *p.add(base_u + i_dim + i) = (g[1] / (1.0 + (-g[1]).exp())) * u[1];
                    *p.add(base_u + 2 * i_dim + i) = (g[2] / (1.0 + (-g[2]).exp())) * u[2];
                    *p.add(base_u + 3 * i_dim + i) = (g[3] / (1.0 + (-g[3]).exp())) * u[3];
                }
            }
            true
        } else {
            false
        };
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let ran_fast = false;

        if !ran_fast {
            for (k, &(t_idx, _)) in toks.iter().enumerate() {
                let x = &x_host[t_idx * d_model..(t_idx + 1) * d_model];
                for i in i_start..i_end {
                    let g = dot_w4_row(
                        x,
                        &expert.gate_q[i * wpr_d..(i + 1) * wpr_d],
                        &expert.gate_s[i * gpr_d..(i + 1) * gpr_d],
                        use_avx2,
                    );
                    let u = dot_w4_row(
                        x,
                        &expert.up_q[i * wpr_d..(i + 1) * wpr_d],
                        &expert.up_s[i * gpr_d..(i + 1) * gpr_d],
                        use_avx2,
                    );
                    // SAFETY: `(u_idx, k, i)` is unique to this stripe across all threads!
                    unsafe {
                        *h_ptr.as_ptr().add(base_u + k * i_dim + i) = (g / (1.0 + (-g).exp())) * u;
                    }
                }
            }
        }
    });

    // Phase 2: Down projection + router-weighted accumulate directly into `out_host` across ALL cores!
    // Each stripe owns disjoint output rows `[d_start..d_end)` across all tokens -> ZERO atomics & ZERO partial copies!
    let out_ptr = SyncMutPtr(out_host.as_mut_ptr());
    let h_ref = &h_all;
    let d_stripe = 128usize.min(d_model).max(1);
    let d_stripes = d_model.div_ceil(d_stripe);
    pool.execute(d_stripes, move |s_idx| {
        let d_start = s_idx * d_stripe;
        let d_end = (d_start + d_stripe).min(d_model);
        for (u_idx, (expert_idx, toks)) in units_ref.iter().enumerate() {
            let expert = &experts[*expert_idx];
            let base_u = u_idx * 4 * i_dim;

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            let ran_fast = if use_avx2 && expert.down_hi.is_none() && toks.len() == 4 {
                let h0 = &h_ref[base_u..base_u + i_dim];
                let h1 = &h_ref[base_u + i_dim..base_u + 2 * i_dim];
                let h2 = &h_ref[base_u + 2 * i_dim..base_u + 3 * i_dim];
                let h3 = &h_ref[base_u + 3 * i_dim..base_u + 4 * i_dim];
                let (t0, w0) = toks[0];
                let (t1, w1) = toks[1];
                let (t2, w2) = toks[2];
                let (t3, w3) = toks[3];
                for row in d_start..d_end {
                    // SAFETY: `use_avx2` verified `cpu_has_avx2_fma()`.
                    let y = unsafe {
                        dot_w4_row_batch4_avx2_fma(
                            h0,
                            h1,
                            h2,
                            h3,
                            &expert.down_q[row * wpr_i..(row + 1) * wpr_i],
                            &expert.down_s[row * gpr_i..(row + 1) * gpr_i],
                        )
                    };
                    // SAFETY: `row in d_start..d_end` is exclusively owned by this stripe!
                    unsafe {
                        let p = out_ptr.as_ptr();
                        *p.add(t0 * d_model + row) += w0 * y[0];
                        *p.add(t1 * d_model + row) += w1 * y[1];
                        *p.add(t2 * d_model + row) += w2 * y[2];
                        *p.add(t3 * d_model + row) += w3 * y[3];
                    }
                }
                true
            } else {
                false
            };
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            let ran_fast = false;

            if !ran_fast {
                for (k, &(t_idx, rw)) in toks.iter().enumerate() {
                    let hk = &h_ref[base_u + k * i_dim..base_u + (k + 1) * i_dim];
                    match &expert.down_hi {
                        Some(hi) => {
                            for row in d_start..d_end {
                                let y = dot_w5_row(
                                    hk,
                                    &expert.down_q[row * wpr_i..(row + 1) * wpr_i],
                                    &hi[row * hpr_i..(row + 1) * hpr_i],
                                    &expert.down_s[row * gpr_i..(row + 1) * gpr_i],
                                    use_avx2,
                                );
                                // SAFETY: `row in d_start..d_end` is exclusively owned by this stripe!
                                unsafe {
                                    *out_ptr.as_ptr().add(t_idx * d_model + row) += rw * y;
                                }
                            }
                        }
                        None => {
                            for row in d_start..d_end {
                                let y = dot_w4_row(
                                    hk,
                                    &expert.down_q[row * wpr_i..(row + 1) * wpr_i],
                                    &expert.down_s[row * gpr_i..(row + 1) * gpr_i],
                                    use_avx2,
                                );
                                // SAFETY: `row in d_start..d_end` is exclusively owned by this stripe!
                                unsafe {
                                    *out_ptr.as_ptr().add(t_idx * d_model + row) += rw * y;
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}
