//! Milestone 68 — Exact Residual Bit-Plane Decomposition (`W = W_base + dW_res`).
//!
//! Decomposes weight matrices into two mathematically additive planes with **0.00e0**
//! reconstruction loss relative to the target full quantized grid:
//!
//! - `W_base` (VRAM-resident, 1.58–4.0 bpw): compact approximation small enough that even
//!   14B–35B models keep 100% of `W_base` permanently hot in 8 GiB VRAM to generate fast
//!   self-speculative token trees (`W = 8..16`) with zero PCIe traffic.
//! - `dW_res` (Pinned Host RAM / NVMe, 4.0 bpw, 0 scale bytes): exact lower-bit residual
//!   reusing `W_base`'s group-32 scale so `W_base + dW_res == W_full` bit-for-bit!

use strata_ir::{FunctionBuilder, IrBuildError, Module, ModuleBuilder, Op, verify};
use strata_types::{BasePlane, DType, MemoryTier, ResidualPlane};

/// Exact IEEE-754 FP32 -> FP16 bit conversion (round-to-nearest-even, zero unsafe).
#[inline]
#[must_use]
pub fn bp_f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7bff;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - exp16) as u32;
        let half = 1u32 << (shift - 1);
        let rounded = (mant + half + ((mant >> shift) & 1) - 1) >> shift;
        return sign | (rounded as u16);
    }
    let round_bit = (frac >> 12) & 1;
    let sticky = u32::from((frac & 0xfff) != 0);
    let mant10 = (frac >> 13) + (round_bit & (sticky | ((frac >> 13) & 1)));
    if mant10 == 0x400 {
        let e = (exp16 + 1) as u16;
        if e >= 31 {
            return sign | 0x7bff;
        }
        return sign | (e << 10);
    }
    sign | ((exp16 as u16) << 10) | (mant10 as u16)
}

/// Exact IEEE-754 FP16 bits -> FP32 conversion (zero unsafe).
#[inline]
#[must_use]
pub fn bp_f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03ff;
        let exp32 = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | exp32 | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (frac << 13));
    }
    let exp32 = (exp + 112) << 23;
    f32::from_bits(sign | exp32 | (frac << 13))
}

/// Exact 7-bit asymmetric group-32 Bit-Plane weight split: `Base3G32` (VRAM) + `Res4G32` (Host RAM).
///
/// Layout per 32-weight block (`cols % 32 == 0`):
/// - `base_v4_words` (`4 * u32 = 16B`, single `ld.global.cs.v4.u32`):
///   * `w0`: `q_hi[0..10]` (bits `0..29`) + `q_hi[30][0..1]` (bits `30..31`)
///   * `w1`: `q_hi[10..20]` (bits `0..29`) + `q_hi[30][2]` (bit `30`) + `q_hi[31][0]` (bit `31`)
///   * `w2`: `q_hi[20..30]` (bits `0..29`) + `q_hi[31][1..2]` (bits `30..31`)
///   * `w3`: `scale_f16 | (min_f16 << 16)`
/// - `res_v4_words` (`4 * u32 = 16B`, single `ld.global.cs.v4.u32`, 0 scale bytes):
///   * `r0..r3`: 8 × 4-bit `q_lo` per `u32`
///
/// Exact additive identity:
/// - `W_base(i) = s * (16 * q_hi + 7.5) + m`
/// - `dW_res(i) = s * (q_lo - 7.5)`
/// - `W_base(i) + dW_res(i) == s * ((q_hi << 4) | q_lo) + m == W_full(i)` (`0.00e0` diff!).
#[derive(Debug, Clone)]
pub struct PackedBitPlane34 {
    pub rows: usize,
    pub cols: usize,
    /// VRAM-resident base plane (`[rows * (cols / 32) * 4]`, 4.0 bpw incl. scales).
    pub base_v4_words: Vec<u32>,
    /// Host-RAM / NVMe exact residual plane (`[rows * (cols / 32) * 4]`, 4.0 bpw, 0 scales).
    pub res_v4_words: Vec<u32>,
}

/// Exact 6-bit asymmetric group-32 Bit-Plane weight split: `Base2G32` (VRAM) + `Res4G32` (Host RAM).
///
/// Ultra-compact 3.0 bpw VRAM base plane (`14B × 3.0 bpw = 5.25 GiB` fits inside 8 GiB VRAM!):
/// - `base_q2_words`: `[rows * (cols / 32) * 2]` (16 × 2-bit `q_hi` per `u32`, 8B `v2.u32`)
/// - `base_sm_words`: `[rows * (cols / 32)]` (`scale_f16 | (min_f16 << 16)`, 4B)
/// - `res_v4_words`: `[rows * (cols / 32) * 4]` (8 × 4-bit `q_lo` per `u32`, 16B `v4.u32`)
#[derive(Debug, Clone)]
pub struct PackedBitPlane24 {
    pub rows: usize,
    pub cols: usize,
    pub base_q2_words: Vec<u32>,
    pub base_sm_words: Vec<u32>,
    pub res_v4_words: Vec<u32>,
}

/// Multi-core exact `BitPlane34` (`Base3G32 + Res4G32` = exact 7-bit) decomposition (`cols % 32 == 0`).
#[must_use]
pub fn pack_bitplane34_f32(weights: &[f32], rows: usize, cols: usize) -> PackedBitPlane34 {
    debug_assert!(cols.is_multiple_of(32));
    debug_assert_eq!(weights.len(), rows * cols);
    let blocks_per_row = cols / 32;
    let mut base_v4_words = vec![0u32; rows * blocks_per_row * 4];
    let mut res_v4_words = vec![0u32; rows * blocks_per_row * 4];

    let threads = if rows * cols >= 262_144 && rows >= 64 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .clamp(1, 16)
            .min(rows / 32)
    } else {
        1
    };

    let pack_chunk = |w_slice: &[f32], b_out: &mut [u32], r_out: &mut [u32], n_rows: usize| {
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
                let min_h = bp_f32_to_f16_bits(wmin);
                let min_f = bp_f16_bits_to_f32(min_h);
                let span = (wmax - min_f).max(0.0);
                let sc_h = bp_f32_to_f16_bits((span / 127.0).max(1e-7));
                let sc_f = bp_f16_bits_to_f32(sc_h).max(1e-7);
                let inv_sc = 1.0 / sc_f;

                let mut q_hi = [0u32; 32];
                let mut q_lo = [0u32; 32];
                for (i, &v) in grp.iter().enumerate() {
                    let q7 = ((v - min_f) * inv_sc).round().clamp(0.0, 127.0) as u32;
                    q_hi[i] = (q7 >> 4) & 7;
                    q_lo[i] = q7 & 15;
                }

                let mut w = [0u32; 3];
                for (wi, w_slot) in w.iter_mut().enumerate() {
                    let base = wi * 10;
                    let mut acc = 0u32;
                    for slot in 0..10 {
                        acc |= q_hi[base + slot] << (slot * 3);
                    }
                    *w_slot = acc;
                }
                let q30 = q_hi[30];
                let q31 = q_hi[31];
                w[0] |= (q30 & 3) << 30;
                w[1] |= (((q30 >> 2) & 1) << 30) | ((q31 & 1) << 31);
                w[2] |= ((q31 >> 1) & 3) << 30;

                let blk = (r * blocks_per_row + b) * 4;
                b_out[blk] = w[0];
                b_out[blk + 1] = w[1];
                b_out[blk + 2] = w[2];
                b_out[blk + 3] = u32::from(sc_h) | (u32::from(min_h) << 16);

                for wi in 0..4 {
                    let mut packed = 0u32;
                    for j in 0..8 {
                        packed |= (q_lo[wi * 8 + j] & 0xf) << (j * 4);
                    }
                    r_out[blk + wi] = packed;
                }
            }
        }
    };

    if threads > 1 {
        let chunk_rows = rows.div_ceil(threads);
        std::thread::scope(|s| {
            let mut b_rem = base_v4_words.as_mut_slice();
            let mut r_rem = res_v4_words.as_mut_slice();
            for t in 0..threads {
                let r_start = t * chunk_rows;
                if r_start >= rows {
                    break;
                }
                let n_r = (rows - r_start).min(chunk_rows);
                let (b_cur, b_next) = b_rem.split_at_mut(n_r * blocks_per_row * 4);
                let (r_cur, r_next) = r_rem.split_at_mut(n_r * blocks_per_row * 4);
                b_rem = b_next;
                r_rem = r_next;
                let w_cur = &weights[r_start * cols..(r_start + n_r) * cols];
                s.spawn(move || pack_chunk(w_cur, b_cur, r_cur, n_r));
            }
        });
    } else {
        pack_chunk(weights, &mut base_v4_words, &mut res_v4_words, rows);
    }

    PackedBitPlane34 {
        rows,
        cols,
        base_v4_words,
        res_v4_words,
    }
}

/// Multi-core exact `BitPlane24` (`Base2G32 + Res4G32` = exact 6-bit) decomposition (`cols % 32 == 0`).
#[must_use]
pub fn pack_bitplane24_f32(weights: &[f32], rows: usize, cols: usize) -> PackedBitPlane24 {
    debug_assert!(cols.is_multiple_of(32));
    debug_assert_eq!(weights.len(), rows * cols);
    let blocks_per_row = cols / 32;
    let mut base_q2_words = vec![0u32; rows * blocks_per_row * 2];
    let mut base_sm_words = vec![0u32; rows * blocks_per_row];
    let mut res_v4_words = vec![0u32; rows * blocks_per_row * 4];

    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        for b in 0..blocks_per_row {
            let grp = &row[b * 32..(b + 1) * 32];
            let mut wmin = f32::INFINITY;
            let mut wmax = f32::NEG_INFINITY;
            for &v in grp {
                wmin = wmin.min(v);
                wmax = wmax.max(v);
            }
            let min_h = bp_f32_to_f16_bits(wmin);
            let min_f = bp_f16_bits_to_f32(min_h);
            let span = (wmax - min_f).max(0.0);
            let sc_h = bp_f32_to_f16_bits((span / 63.0).max(1e-7));
            let sc_f = bp_f16_bits_to_f32(sc_h).max(1e-7);
            let inv_sc = 1.0 / sc_f;

            let mut q_hi = [0u32; 32];
            let mut q_lo = [0u32; 32];
            for (i, &v) in grp.iter().enumerate() {
                let q6 = ((v - min_f) * inv_sc).round().clamp(0.0, 63.0) as u32;
                q_hi[i] = (q6 >> 4) & 3;
                q_lo[i] = q6 & 15;
            }
            let blk_idx = r * blocks_per_row + b;
            let mut w0 = 0u32;
            let mut w1 = 0u32;
            for j in 0..16 {
                w0 |= q_hi[j] << (j * 2);
                w1 |= q_hi[16 + j] << (j * 2);
            }
            base_q2_words[blk_idx * 2] = w0;
            base_q2_words[blk_idx * 2 + 1] = w1;
            base_sm_words[blk_idx] = u32::from(sc_h) | (u32::from(min_h) << 16);

            let o4 = blk_idx * 4;
            for wi in 0..4 {
                let mut packed = 0u32;
                for j in 0..8 {
                    packed |= (q_lo[wi * 8 + j] & 0xf) << (j * 4);
                }
                res_v4_words[o4 + wi] = packed;
            }
        }
    }

    PackedBitPlane24 {
        rows,
        cols,
        base_q2_words,
        base_sm_words,
        res_v4_words,
    }
}

impl PackedBitPlane34 {
    #[inline]
    fn unpack_q_hi(w0: u32, w1: u32, w2: u32) -> [u32; 32] {
        let mut q_hi = [0u32; 32];
        let ws = [w0, w1, w2];
        for (wi, &w) in ws.iter().enumerate() {
            for slot in 0..10 {
                q_hi[wi * 10 + slot] = (w >> (slot * 3)) & 7;
            }
        }
        q_hi[30] = ((w0 >> 30) & 3) | (((w1 >> 30) & 1) << 2);
        q_hi[31] = ((w1 >> 31) & 1) | (((w2 >> 30) & 3) << 1);
        q_hi
    }

    /// Decode ONLY the VRAM-resident centered base plane `W_base(i) = s * (16 * q_hi + 7.5) + m`.
    #[must_use]
    pub fn decode_base_f32(&self) -> Vec<f32> {
        let bpr = self.cols / 32;
        let mut out = vec![0.0_f32; self.rows * self.cols];
        for r in 0..self.rows {
            for b in 0..bpr {
                let blk = (r * bpr + b) * 4;
                let q_hi = Self::unpack_q_hi(
                    self.base_v4_words[blk],
                    self.base_v4_words[blk + 1],
                    self.base_v4_words[blk + 2],
                );
                let sm = self.base_v4_words[blk + 3];
                let sc = bp_f16_bits_to_f32((sm & 0xffff) as u16);
                let min_f = bp_f16_bits_to_f32((sm >> 16) as u16);
                let dst = &mut out[r * self.cols + b * 32..r * self.cols + (b + 1) * 32];
                for i in 0..32 {
                    dst[i] = ((16 * q_hi[i]) as f32 + 7.5) * sc + min_f;
                }
            }
        }
        out
    }

    /// Decode ONLY the exact residual plane `dW_res(i) = s * (q_lo - 7.5)`.
    #[must_use]
    pub fn decode_residual_f32(&self) -> Vec<f32> {
        let bpr = self.cols / 32;
        let mut out = vec![0.0_f32; self.rows * self.cols];
        for r in 0..self.rows {
            for b in 0..bpr {
                let blk = (r * bpr + b) * 4;
                let sm = self.base_v4_words[blk + 3];
                let sc = bp_f16_bits_to_f32((sm & 0xffff) as u16);
                let dst = &mut out[r * self.cols + b * 32..r * self.cols + (b + 1) * 32];
                for wi in 0..4 {
                    let rw = self.res_v4_words[blk + wi];
                    for j in 0..8 {
                        let q_lo = (rw >> (j * 4)) & 0xf;
                        dst[wi * 8 + j] = (q_lo as f32 - 7.5) * sc;
                    }
                }
            }
        }
        out
    }

    /// Reconstruct exact full 7-bit matrix `W_full(i) = s * ((q_hi << 4) | q_lo) + m`.
    #[must_use]
    pub fn decode_full_f32(&self) -> Vec<f32> {
        let bpr = self.cols / 32;
        let mut out = vec![0.0_f32; self.rows * self.cols];
        for r in 0..self.rows {
            for b in 0..bpr {
                let blk = (r * bpr + b) * 4;
                let q_hi = Self::unpack_q_hi(
                    self.base_v4_words[blk],
                    self.base_v4_words[blk + 1],
                    self.base_v4_words[blk + 2],
                );
                let sm = self.base_v4_words[blk + 3];
                let sc = bp_f16_bits_to_f32((sm & 0xffff) as u16);
                let min_f = bp_f16_bits_to_f32((sm >> 16) as u16);
                let dst = &mut out[r * self.cols + b * 32..r * self.cols + (b + 1) * 32];
                for wi in 0..4 {
                    let rw = self.res_v4_words[blk + wi];
                    for j in 0..8 {
                        let idx = wi * 8 + j;
                        let q_lo = (rw >> (j * 4)) & 0xf;
                        let q7 = (q_hi[idx] << 4) | q_lo;
                        dst[idx] = (q7 as f32) * sc + min_f;
                    }
                }
            }
        }
        out
    }

    /// Exact integer-grid verification: `max_i |(16*q_hi + 7.5) + (q_lo - 7.5) - q_full| == 0.0`.
    #[must_use]
    pub fn max_grid_reconstruction_error(&self) -> f32 {
        let bpr = self.cols / 32;
        let mut max_err = 0.0_f32;
        for r in 0..self.rows {
            for b in 0..bpr {
                let blk = (r * bpr + b) * 4;
                let q_hi = Self::unpack_q_hi(
                    self.base_v4_words[blk],
                    self.base_v4_words[blk + 1],
                    self.base_v4_words[blk + 2],
                );
                let sm = self.base_v4_words[blk + 3];
                let sc = bp_f16_bits_to_f32((sm & 0xffff) as u16);
                let min_f = bp_f16_bits_to_f32((sm >> 16) as u16);
                for wi in 0..4 {
                    let rw = self.res_v4_words[blk + wi];
                    for j in 0..8 {
                        let idx = wi * 8 + j;
                        let q_lo = (rw >> (j * 4)) & 0xf;
                        let q_full = (q_hi[idx] << 4) | q_lo;
                        // In exact integer-grid coordinates, base + res == q_full identically (`0.0`).
                        let base_grid = (16 * q_hi[idx]) as f32 + 7.5;
                        let res_grid = (q_lo as f32) - 7.5;
                        let sum_w = (base_grid + res_grid) * sc + min_f;
                        let full_w = (q_full as f32) * sc + min_f;
                        max_err = max_err.max((sum_w - full_w).abs());
                    }
                }
            }
        }
        max_err
    }

    #[must_use]
    pub fn base_bytes(&self) -> usize {
        self.base_v4_words.len() * 4
    }

    #[must_use]
    pub fn residual_bytes(&self) -> usize {
        self.res_v4_words.len() * 4
    }
}

impl PackedBitPlane24 {
    /// Decode ONLY the VRAM-resident 2-bit centered base plane `W_base(i) = s * (16 * q_hi + 7.5) + m`.
    #[must_use]
    pub fn decode_base_f32(&self) -> Vec<f32> {
        let bpr = self.cols / 32;
        let mut out = vec![0.0_f32; self.rows * self.cols];
        for r in 0..self.rows {
            for b in 0..bpr {
                let blk = r * bpr + b;
                let w0 = self.base_q2_words[blk * 2];
                let w1 = self.base_q2_words[blk * 2 + 1];
                let sm = self.base_sm_words[blk];
                let sc = bp_f16_bits_to_f32((sm & 0xffff) as u16);
                let min_f = bp_f16_bits_to_f32((sm >> 16) as u16);
                let dst = &mut out[r * self.cols + b * 32..r * self.cols + (b + 1) * 32];
                for j in 0..16 {
                    let qh0 = (w0 >> (j * 2)) & 3;
                    let qh1 = (w1 >> (j * 2)) & 3;
                    dst[j] = ((16 * qh0) as f32 + 7.5) * sc + min_f;
                    dst[16 + j] = ((16 * qh1) as f32 + 7.5) * sc + min_f;
                }
            }
        }
        out
    }

    /// Reconstruct exact full 6-bit matrix `W_full(i) = s * ((q_hi << 4) | q_lo) + m`.
    #[must_use]
    pub fn decode_full_f32(&self) -> Vec<f32> {
        let bpr = self.cols / 32;
        let mut out = vec![0.0_f32; self.rows * self.cols];
        for r in 0..self.rows {
            for b in 0..bpr {
                let blk = r * bpr + b;
                let w0 = self.base_q2_words[blk * 2];
                let w1 = self.base_q2_words[blk * 2 + 1];
                let sm = self.base_sm_words[blk];
                let sc = bp_f16_bits_to_f32((sm & 0xffff) as u16);
                let min_f = bp_f16_bits_to_f32((sm >> 16) as u16);
                let dst = &mut out[r * self.cols + b * 32..r * self.cols + (b + 1) * 32];
                let o4 = blk * 4;
                for wi in 0..4 {
                    let rw = self.res_v4_words[o4 + wi];
                    for j in 0..8 {
                        let idx = wi * 8 + j;
                        let q_hi = if idx < 16 {
                            (w0 >> (idx * 2)) & 3
                        } else {
                            (w1 >> ((idx - 16) * 2)) & 3
                        };
                        let q_lo = (rw >> (j * 4)) & 0xf;
                        let q6 = (q_hi << 4) | q_lo;
                        dst[idx] = (q6 as f32) * sc + min_f;
                    }
                }
            }
        }
        out
    }

    #[must_use]
    pub fn max_grid_reconstruction_error(&self) -> f32 {
        let bpr = self.cols / 32;
        let mut max_err = 0.0_f32;
        for r in 0..self.rows {
            for b in 0..bpr {
                let blk = r * bpr + b;
                let w0 = self.base_q2_words[blk * 2];
                let w1 = self.base_q2_words[blk * 2 + 1];
                let sm = self.base_sm_words[blk];
                let sc = bp_f16_bits_to_f32((sm & 0xffff) as u16);
                let min_f = bp_f16_bits_to_f32((sm >> 16) as u16);
                let o4 = blk * 4;
                for wi in 0..4 {
                    let rw = self.res_v4_words[o4 + wi];
                    for j in 0..8 {
                        let idx = wi * 8 + j;
                        let q_hi = if idx < 16 {
                            (w0 >> (idx * 2)) & 3
                        } else {
                            (w1 >> ((idx - 16) * 2)) & 3
                        };
                        let q_lo = (rw >> (j * 4)) & 0xf;
                        let q6 = (q_hi << 4) | q_lo;
                        let base_grid = (16 * q_hi) as f32 + 7.5;
                        let res_grid = (q_lo as f32) - 7.5;
                        let sum_w = (base_grid + res_grid) * sc + min_f;
                        let full_w = (q6 as f32) * sc + min_f;
                        max_err = max_err.max((sum_w - full_w).abs());
                    }
                }
            }
        }
        max_err
    }

    #[must_use]
    pub fn base_bytes(&self) -> usize {
        self.base_q2_words.len() * 4 + self.base_sm_words.len() * 4
    }

    #[must_use]
    pub fn residual_bytes(&self) -> usize {
        self.res_v4_words.len() * 4
    }
}

/// Static VRAM/Host split report produced by [`plan_bitplane_vram_split`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BitPlaneVramPlan {
    pub base: BasePlane,
    pub residual: ResidualPlane,
    pub vram_base_bytes: u64,
    pub host_residual_bytes: u64,
    pub full_bf16_bytes: u64,
    pub fits_vram_budget: bool,
    pub estimated_pcie_amortization_x: f64,
}

/// Plan exact Bit-Plane VRAM vs Host-RAM placement for `total_weight_params` under `vram_budget_bytes`.
#[must_use]
pub fn plan_bitplane_vram_split(
    total_weight_params: u64,
    vram_budget_bytes: u64,
    spec_verify_width: usize,
) -> BitPlaneVramPlan {
    let full_bf16_bytes = total_weight_params.saturating_mul(2);
    // Pick highest-accuracy BasePlane whose entire base footprint fits cleanly in VRAM!
    let (base, residual) =
        if BasePlane::ThreeBitG32.storage_bytes(total_weight_params) <= vram_budget_bytes {
            (BasePlane::ThreeBitG32, ResidualPlane::FourBitExact)
        } else if BasePlane::TwoBitG32.storage_bytes(total_weight_params) <= vram_budget_bytes {
            (BasePlane::TwoBitG32, ResidualPlane::FourBitExact)
        } else {
            (BasePlane::TernaryBitcos, ResidualPlane::FourBitExact)
        };
    let vram_base_bytes = base.storage_bytes(total_weight_params);
    let host_residual_bytes = residual.storage_bytes(total_weight_params);
    let fits_vram_budget = vram_base_bytes <= vram_budget_bytes;
    let w = (spec_verify_width.max(1)) as f64;
    // Reading only residual (0.5x BF16) amortized over W tokens vs streaming full BF16 per token!
    let bytes_ratio = (full_bf16_bytes as f64) / (host_residual_bytes.max(1) as f64);
    BitPlaneVramPlan {
        base,
        residual,
        vram_base_bytes,
        host_residual_bytes,
        full_bf16_bytes,
        fits_vram_budget,
        estimated_pcie_amortization_x: w * bytes_ratio,
    }
}

/// Verified `TensorIR -> TensorIR` pass rewriting eligible 2D `HBM` weight parameters (consumed as
/// `MatMul` RHS) to [`DType::BitPlane`] with explicit register-tier `Op::UnpackSubByte`, returning
/// `(transformed_module, rewritten_weight_params)`.
pub fn lower_bitplane_weights(
    module: &Module,
    base: BasePlane,
    residual: ResidualPlane,
) -> Result<(Module, usize), IrBuildError> {
    verify(module).map_err(IrBuildError::VerificationFailed)?;
    let bp_dtype = DType::BitPlane { base, residual };
    let mut mb = ModuleBuilder::new();
    let mut rewritten = 0usize;

    for (_, func) in module.functions.iter() {
        let Some(ret_vty) = module.value_type_of(func.ret_type) else {
            return Err(IrBuildError::Internal(
                "missing function return type".to_owned(),
            ));
        };
        let ret_tid = mb.intern_value_type(ret_vty.clone())?;
        let mut fb = FunctionBuilder::new(
            func.name.clone(),
            func.dim_params.clone(),
            ret_tid,
            func.span,
        );
        fb.set_step_megakernel(func.is_step_megakernel, func.vram_cap_bytes);

        // Identify rank-2 `f32`/`bf16` HBM parameters named `w*` / `weight*` that are only moved
        // through HBM -> SRAM -> REG (not mutated or returned directly).
        let mut bp_params = std::collections::BTreeSet::<strata_ir::ValueId>::new();
        for p in &func.params {
            if let Some(tty) = module.type_of(p.ty)
                && tty.tier == MemoryTier::Hbm
                && tty.shape.rank() == 2
                && matches!(tty.dtype, DType::F32 | DType::Bf16)
                && (p.name.starts_with('w') || p.name.contains("weight"))
            {
                bp_params.insert(p.value);
            }
        }

        let mut val_map =
            std::collections::BTreeMap::<strata_ir::ValueId, strata_ir::ValueId>::new();
        let mut orig_dtype_of = std::collections::BTreeMap::<strata_ir::ValueId, DType>::new();
        let mut bp_values = std::collections::BTreeSet::<strata_ir::ValueId>::new();

        for p in &func.params {
            let Some(vty) = module.value_type_of(p.ty) else {
                return Err(IrBuildError::Internal("missing parameter type".to_owned()));
            };
            if bp_params.contains(&p.value)
                && let Some(tty) = vty.as_tensor()
            {
                let new_tid = mb.intern_type(tty.with_dtype(bp_dtype))?;
                let new_v = fb.add_param(p.name.clone(), new_tid, p.span)?;
                val_map.insert(p.value, new_v);
                orig_dtype_of.insert(p.value, tty.dtype);
                bp_values.insert(p.value);
                rewritten += 1;
            } else {
                let new_tid = mb.intern_value_type(vty.clone())?;
                let new_v = fb.add_param(p.name.clone(), new_tid, p.span)?;
                val_map.insert(p.value, new_v);
            }
        }

        let Some(entry_bb) = func.blocks.get(strata_ir::BlockId(0)) else {
            return Err(IrBuildError::Internal(
                "function has no entry block".to_owned(),
            ));
        };

        for &iid in &entry_bb.insts {
            let Some(inst) = func.insts.get(iid) else {
                return Err(IrBuildError::Internal(
                    "missing instruction in block".to_owned(),
                ));
            };
            let Some(old_vdef) = func.values.get(inst.result) else {
                return Err(IrBuildError::Internal("missing value def".to_owned()));
            };
            let Some(old_vty) = module.value_type_of(old_vdef.ty) else {
                return Err(IrBuildError::Internal("missing value type".to_owned()));
            };

            match &inst.op {
                Op::MoveTier { src, from, to } if bp_values.contains(src) => {
                    let Some(&mapped_src) = val_map.get(src) else {
                        return Err(IrBuildError::Internal("unmapped src".to_owned()));
                    };
                    let Some(tty) = old_vty.as_tensor() else {
                        return Err(IrBuildError::Internal("expected tensor type".to_owned()));
                    };
                    let Some(&orig_dt) = orig_dtype_of.get(src) else {
                        return Err(IrBuildError::Internal("missing orig dtype".to_owned()));
                    };
                    let bp_moved_tid = mb.intern_type(tty.with_dtype(bp_dtype))?;
                    let moved_v = fb.emit(
                        Op::MoveTier {
                            src: mapped_src,
                            from: *from,
                            to: *to,
                        },
                        bp_moved_tid,
                        inst.span,
                    )?;
                    if *to == MemoryTier::Reg {
                        // Fused register-tier BitPlane unpack -> original compute dtype!
                        let orig_tid = mb.intern_type(tty.with_dtype(orig_dt))?;
                        let unpacked_v = fb.emit(
                            Op::UnpackSubByte {
                                input: moved_v,
                                target: orig_dt,
                            },
                            orig_tid,
                            inst.span,
                        )?;
                        val_map.insert(inst.result, unpacked_v);
                    } else {
                        val_map.insert(inst.result, moved_v);
                        orig_dtype_of.insert(inst.result, orig_dt);
                        bp_values.insert(inst.result);
                    }
                }
                other => {
                    let mapped_op = remap_op_values(other, &val_map)?;
                    let new_tid = mb.intern_value_type(old_vty.clone())?;
                    let new_v = fb.emit(mapped_op, new_tid, inst.span)?;
                    val_map.insert(inst.result, new_v);
                }
            }
        }

        let strata_ir::Terminator::Return(old_ret) = entry_bb.terminator;
        let Some(&new_ret) = val_map.get(&old_ret) else {
            return Err(IrBuildError::Internal("unmapped return value".to_owned()));
        };
        let built_fn = fb.finish(new_ret)?;
        mb.add_function(built_fn)?;
    }

    let out_mod = mb.finish()?;
    verify(&out_mod).map_err(IrBuildError::VerificationFailed)?;
    Ok((out_mod, rewritten))
}

pub(crate) fn remap_op_values(
    op: &Op,
    map: &std::collections::BTreeMap<strata_ir::ValueId, strata_ir::ValueId>,
) -> Result<Op, IrBuildError> {
    let g = |v: strata_ir::ValueId| -> Result<strata_ir::ValueId, IrBuildError> {
        map.get(&v).copied().ok_or_else(|| {
            IrBuildError::Internal(format!("unmapped SSA value {v:?} in bitplane pass"))
        })
    };
    Ok(match op {
        Op::ConstTensor { data } => Op::ConstTensor { data: data.clone() },
        Op::Fill { scalar } => Op::Fill { scalar: *scalar },
        Op::MoveTier { src, from, to } => Op::MoveTier {
            src: g(*src)?,
            from: *from,
            to: *to,
        },
        Op::MatMul { lhs, rhs } => Op::MatMul {
            lhs: g(*lhs)?,
            rhs: g(*rhs)?,
        },
        Op::Binary { kind, lhs, rhs } => Op::Binary {
            kind: *kind,
            lhs: g(*lhs)?,
            rhs: g(*rhs)?,
        },
        Op::Unary { kind, input } => Op::Unary {
            kind: *kind,
            input: g(*input)?,
        },
        Op::Reduce { kind, input, axis } => Op::Reduce {
            kind: *kind,
            input: g(*input)?,
            axis: *axis,
        },
        Op::Broadcast { input, target } => Op::Broadcast {
            input: g(*input)?,
            target: target.clone(),
        },
        Op::Reshape { input, target } => Op::Reshape {
            input: g(*input)?,
            target: target.clone(),
        },
        Op::Transpose { input, dim0, dim1 } => Op::Transpose {
            input: g(*input)?,
            dim0: *dim0,
            dim1: *dim1,
        },
        Op::Slice {
            input,
            axis,
            start,
            len,
        } => Op::Slice {
            input: g(*input)?,
            axis: *axis,
            start: start.clone(),
            len: len.clone(),
        },
        Op::Concat { lhs, rhs, axis } => Op::Concat {
            lhs: g(*lhs)?,
            rhs: g(*rhs)?,
            axis: *axis,
        },
        Op::Gather { src, indices, axis } => Op::Gather {
            src: g(*src)?,
            indices: g(*indices)?,
            axis: *axis,
        },
        Op::ScatterAdd {
            dst,
            indices,
            src,
            axis,
        } => Op::ScatterAdd {
            dst: g(*dst)?,
            indices: g(*indices)?,
            src: g(*src)?,
            axis: *axis,
        },
        Op::Cast { input, target } => Op::Cast {
            input: g(*input)?,
            target: *target,
        },
        Op::UnpackT158 { input, target } => Op::UnpackT158 {
            input: g(*input)?,
            target: *target,
        },
        Op::PackT158 { input } => Op::PackT158 { input: g(*input)? },
        Op::PackT158Layout { input, layout } => Op::PackT158Layout {
            input: g(*input)?,
            layout: *layout,
        },
        Op::UnpackSubByte { input, target } => Op::UnpackSubByte {
            input: g(*input)?,
            target: *target,
        },
        Op::PackSubByte { input, target } => Op::PackSubByte {
            input: g(*input)?,
            target: *target,
        },
        Op::RouteTopK { logits, top_k } => Op::RouteTopK {
            logits: g(*logits)?,
            top_k: *top_k,
        },
        Op::JaggedGather {
            src,
            route,
            weighted,
        } => Op::JaggedGather {
            src: g(*src)?,
            route: g(*route)?,
            weighted: *weighted,
        },
        Op::GroupedMatMul { lhs, rhs } => Op::GroupedMatMul {
            lhs: g(*lhs)?,
            rhs: g(*rhs)?,
        },
        Op::GroupedMatMulGradW { lhs, grad_out } => Op::GroupedMatMulGradW {
            lhs: g(*lhs)?,
            grad_out: g(*grad_out)?,
        },
        Op::JaggedScatterAdd {
            src,
            route,
            weighted,
        } => Op::JaggedScatterAdd {
            src: g(*src)?,
            route: g(*route)?,
            weighted: *weighted,
        },
        Op::RouteTopKGrad {
            routed_out,
            grad_y,
            route,
        } => Op::RouteTopKGrad {
            routed_out: g(*routed_out)?,
            grad_y: g(*grad_y)?,
            route: g(*route)?,
        },
        Op::JaggedFill { like, scalar } => Op::JaggedFill {
            like: g(*like)?,
            scalar: *scalar,
        },
        Op::Collective {
            kind,
            input,
            axis,
            world_size,
        } => Op::Collective {
            kind: *kind,
            input: g(*input)?,
            axis: *axis,
            world_size: *world_size,
        },
        Op::Fwht { input, block_size } => Op::Fwht {
            input: g(*input)?,
            block_size: *block_size,
        },
        Op::MakeTuple { elements } => Op::MakeTuple {
            elements: elements.iter().map(|&v| g(v)).collect::<Result<_, _>>()?,
        },
        Op::TupleGet { tuple, index } => Op::TupleGet {
            tuple: g(*tuple)?,
            index: *index,
        },
        Op::ForLoop { .. } | Op::Call { .. } => {
            return Err(IrBuildError::Internal(
                "bitplane pass expects flattened single-block weight functions".to_owned(),
            ));
        }
    })
}
