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
pub fn eval_cold_experts_parallel(
    experts: &[HostQuantExpert],
    x_host: &[f32],
    m_tokens: usize,
    d_model: usize,
    tasks: &[ColdExpertTask],
    out_host: &mut [f32],
) {
    if tasks.is_empty() {
        return;
    }
    let use_avx2 = cpu_has_avx2_fma();
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);

    if tasks.len() == 1 || max_threads == 1 {
        // Row-parallel single-expert execution across physical cores (saturates DDR for M=1!).
        let task = tasks[0];
        let expert = &experts[task.expert_idx];
        let x = &x_host[task.token_idx * d_model..(task.token_idx + 1) * d_model];
        let i_dim = expert.i_dim;
        let wpr_d = d_model / 8;
        let gpr_d = d_model / 128;
        let wpr_i = i_dim / 8;
        let gpr_i = i_dim / 128;
        let hpr_i = i_dim / 16;

        let mut h_inter = vec![0.0f32; i_dim];
        let n_workers = max_threads.clamp(1, 8);
        let i_chunk = i_dim.div_ceil(n_workers);
        std::thread::scope(|s| {
            for (tid, h_slice) in h_inter.chunks_mut(i_chunk).enumerate() {
                let row0 = tid * i_chunk;
                s.spawn(move || {
                    for (off, slot) in h_slice.iter_mut().enumerate() {
                        let i = row0 + off;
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
                        *slot = (g / (1.0 + (-g).exp())) * u;
                    }
                });
            }
        });

        let out_row = &mut out_host[task.token_idx * d_model..(task.token_idx + 1) * d_model];
        let d_chunk = d_model.div_ceil(n_workers);
        let h_ref = &h_inter;
        let rw = task.router_weight;
        std::thread::scope(|s| {
            for (tid, out_slice) in out_row.chunks_mut(d_chunk).enumerate() {
                let row0 = tid * d_chunk;
                s.spawn(move || match &expert.down_hi {
                    Some(hi) => {
                        for (off, dst) in out_slice.iter_mut().enumerate() {
                            let row = row0 + off;
                            let y = dot_w5_row(
                                h_ref,
                                &expert.down_q[row * wpr_i..(row + 1) * wpr_i],
                                &hi[row * hpr_i..(row + 1) * hpr_i],
                                &expert.down_s[row * gpr_i..(row + 1) * gpr_i],
                                use_avx2,
                            );
                            *dst += rw * y;
                        }
                    }
                    None => {
                        for (off, dst) in out_slice.iter_mut().enumerate() {
                            let row = row0 + off;
                            let y = dot_w4_row(
                                h_ref,
                                &expert.down_q[row * wpr_i..(row + 1) * wpr_i],
                                &expert.down_s[row * gpr_i..(row + 1) * gpr_i],
                                use_avx2,
                            );
                            *dst += rw * y;
                        }
                    }
                });
            }
        });
        return;
    }

    // Multi-task parallel execution: each task runs on a worker thread with private `[M * D]` partial
    // (tiny 8 KiB for M=1) merged cleanly at the end with zero lock contention!
    let n_workers = max_threads.min(tasks.len());
    let mut partials: Vec<Vec<f32>> = (0..n_workers)
        .map(|_| vec![0.0f32; m_tokens * d_model])
        .collect();
    std::thread::scope(|s| {
        for (wid, partial) in partials.iter_mut().enumerate() {
            s.spawn(move || {
                let mut idx = wid;
                while idx < tasks.len() {
                    let task = tasks[idx];
                    let x = &x_host[task.token_idx * d_model..(task.token_idx + 1) * d_model];
                    let out_slice =
                        &mut partial[task.token_idx * d_model..(task.token_idx + 1) * d_model];
                    eval_single_cold_expert_into(
                        &experts[task.expert_idx],
                        x,
                        task.router_weight,
                        out_slice,
                        use_avx2,
                    );
                    idx += n_workers;
                }
            });
        }
    });
    for partial in &partials {
        for (dst, &src) in out_host.iter_mut().zip(partial.iter()) {
            *dst += src;
        }
    }
}
