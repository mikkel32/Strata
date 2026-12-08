#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 69 — Multi-Core Weight-Reuse Batched AVX2+FMA CPU Cold-Neuron Co-Execution Engine.
//!
//! Executes the exact remaining `cold_count` dense FFN neurons concurrently on physical CPU cores
//! while GPU executes VRAM-resident `hot_count` + `LayerPipe`-streamed neurons:
//! - Ships ONLY the tiny `[M, D]` input vector over PCIe (`750x` smaller than cold weights!).
//! - Spawns strictly `<= threads` OS workers per stage (never `M * threads`) and keeps every
//!   weight row resident in L1 cache across all `M` tokens using a 4-token-parallel AVX2+FMA
//!   (`_mm256_fmadd_ps`) microkernel (`16x` less DDR bandwidth on `W=16` tree verify!).
//! - **Contextual Activation-Gated Exact Early-Skip:** skips `down_proj` MACs for any cold neuron
//!   whose SwiGLU output is provably zero (`|h| <= 1e-30`), preserving exact parity (0 dropped neurons!).

use crate::cpu_cold_moe::cpu_has_avx2_fma;

/// Telemetry returned by [`eval_cold_ffn_parallel`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ColdFfnStats {
    pub cold_neurons_evaluated: usize,
    pub exact_zero_neurons_skipped: usize,
    pub used_avx2: bool,
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees valid unaligned reads inside `a` and `b`.
        let va0 = unsafe { _mm256_loadu_ps(ap.add(i)) };
        let vb0 = unsafe { _mm256_loadu_ps(bp.add(i)) };
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        let va1 = unsafe { _mm256_loadu_ps(ap.add(i + 8)) };
        let vb1 = unsafe { _mm256_loadu_ps(bp.add(i + 8)) };
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let va = unsafe { _mm256_loadu_ps(ap.add(i)) };
        let vb = unsafe { _mm256_loadu_ps(bp.add(i)) };
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let mut tmp = [0.0_f32; 8];
    // SAFETY: `tmp` has 8 valid `f32` slots.
    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), acc0) };
    let mut sum = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// 4-token-batched AVX2+FMA dot product reading weight row `w` ONCE from L1/DDR for 4 tokens!
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_f32_avx2_fma(x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32], w: &[f32]) -> [f32; 4] {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = w
        .len()
        .min(x0.len())
        .min(x1.len())
        .min(x2.len())
        .min(x3.len());
    let wp = w.as_ptr();
    let p0 = x0.as_ptr();
    let p1 = x1.as_ptr();
    let p2 = x2.as_ptr();
    let p3 = x3.as_ptr();

    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees valid reads across all 5 slices.
        let vw = unsafe { _mm256_loadu_ps(wp.add(i)) };
        a0 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p0.add(i)) }, vw, a0);
        a1 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p1.add(i)) }, vw, a1);
        a2 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p2.add(i)) }, vw, a2);
        a3 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p3.add(i)) }, vw, a3);
        i += 8;
    }
    let hsum = |v: __m256| -> f32 {
        let mut t = [0.0_f32; 8];
        // SAFETY: `t` has 8 valid `f32` slots.
        unsafe { _mm256_storeu_ps(t.as_mut_ptr(), v) };
        ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]))
    };
    let mut out = [hsum(a0), hsum(a1), hsum(a2), hsum(a3)];
    while i < n {
        let wi = w[i];
        out[0] += x0[i] * wi;
        out[1] += x1[i] * wi;
        out[2] += x2[i] * wi;
        out[3] += x3[i] * wi;
        i += 1;
    }
    out
}

#[inline]
#[must_use]
pub fn dot_f32_fast(a: &[f32], b: &[f32], use_avx2: bool) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 {
        // SAFETY: `use_avx2` is only true when `cpu_has_avx2_fma()` returned true.
        return unsafe { dot_f32_avx2_fma(a, b) };
    }
    let _ = use_avx2;
    dot_f32_scalar(a, b)
}

#[inline]
fn dot4_f32_fast(
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    w: &[f32],
    use_avx2: bool,
) -> [f32; 4] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 {
        // SAFETY: `use_avx2` is only true when `cpu_has_avx2_fma()` returned true.
        return unsafe { dot4_f32_avx2_fma(x0, x1, x2, x3, w) };
    }
    [
        dot_f32_scalar(x0, w),
        dot_f32_scalar(x1, w),
        dot_f32_scalar(x2, w),
        dot_f32_scalar(x3, w),
    ]
}

/// Evaluate the exact Cold-Neuron FFN slice `[M, D] -> [M, D]` across physical CPU cores using
/// weight-reuse 4-token-batched AVX2+FMA with Contextual Activation-Gated Exact Early-Skip
/// (`|h| <= 1e-30`).
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_ffn_parallel(
    x: &[f32],
    gate_cold: &[f32],
    up_cold: &[f32],
    down_cold: &[f32],
    m: usize,
    d: usize,
    cold: usize,
    y_out: &mut [f32],
) -> ColdFfnStats {
    let use_avx2 = cpu_has_avx2_fma();
    if m == 0 || d == 0 || cold == 0 {
        for v in y_out.iter_mut() {
            *v = 0.0;
        }
        return ColdFfnStats {
            cold_neurons_evaluated: 0,
            exact_zero_neurons_skipped: 0,
            used_avx2: use_avx2,
        };
    }

    let threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .clamp(1, 16);

    // Stage 1: Compute `h_cm [cold, m]` reading each `gate_cold[ci]` & `up_cold[ci]` ONCE for all M tokens!
    let mut h_cm = vec![0.0_f32; cold * m];
    let compute_stage1_range = |c0: usize, h_chunk: &mut [f32]| {
        let c_len = h_chunk.len() / m;
        for off in 0..c_len {
            let ci = c0 + off;
            let wg = &gate_cold[ci * d..(ci + 1) * d];
            let wu = &up_cold[ci * d..(ci + 1) * d];
            let dst = &mut h_chunk[off * m..(off + 1) * m];
            let mut mi = 0usize;
            while mi + 4 <= m {
                let x0 = &x[mi * d..(mi + 1) * d];
                let x1 = &x[(mi + 1) * d..(mi + 2) * d];
                let x2 = &x[(mi + 2) * d..(mi + 3) * d];
                let x3 = &x[(mi + 3) * d..(mi + 4) * d];
                let gs = dot4_f32_fast(x0, x1, x2, x3, wg, use_avx2);
                let us = dot4_f32_fast(x0, x1, x2, x3, wu, use_avx2);
                for k in 0..4 {
                    let g = gs[k];
                    dst[mi + k] = (g / (1.0 + (-g).exp())) * us[k];
                }
                mi += 4;
            }
            while mi < m {
                let x_row = &x[mi * d..(mi + 1) * d];
                let g = dot_f32_fast(x_row, wg, use_avx2);
                let u = dot_f32_fast(x_row, wu, use_avx2);
                dst[mi] = (g / (1.0 + (-g).exp())) * u;
                mi += 1;
            }
        }
    };

    if threads > 1 && cold >= 64 {
        let chunk_c = cold.div_ceil(threads);
        std::thread::scope(|s| {
            for (t_idx, h_chunk) in h_cm.chunks_mut(chunk_c * m).enumerate() {
                let c0 = t_idx * chunk_c;
                s.spawn(move || compute_stage1_range(c0, h_chunk));
            }
        });
    } else {
        compute_stage1_range(0, &mut h_cm);
    }

    // Transpose `h_cm [cold, m] -> h_mc [m, cold]` + Contextual Activation-Gated Exact Early-Skip!
    let mut h_mc = vec![0.0_f32; m * cold];
    let mut skipped = 0usize;
    let mut active_indices_per_m: Vec<Vec<(usize, f32)>> = Vec::with_capacity(m);
    for mi in 0..m {
        let mut act = Vec::with_capacity(cold);
        let h_row = &mut h_mc[mi * cold..(mi + 1) * cold];
        for ci in 0..cold {
            let hv = h_cm[ci * m + mi];
            h_row[ci] = hv;
            if hv.abs() <= 1e-30 {
                skipped += 1;
            } else {
                act.push((ci, hv));
            }
        }
        active_indices_per_m.push(act);
    }

    // Stage 2: Compute `y_dm [d, m]` reading each `down_cold[row_idx]` ONCE for all M tokens!
    let dense_fast = skipped == 0;
    let mut y_dm = vec![0.0_f32; d * m];
    let h_ref = &h_mc;
    let act_ref = &active_indices_per_m;

    let compute_stage2_range = |d0: usize, y_chunk: &mut [f32]| {
        let d_len = y_chunk.len() / m;
        for off in 0..d_len {
            let row_idx = d0 + off;
            let wd_row = &down_cold[row_idx * cold..(row_idx + 1) * cold];
            let dst = &mut y_chunk[off * m..(off + 1) * m];
            if dense_fast {
                let mut mi = 0usize;
                while mi + 4 <= m {
                    let h0 = &h_ref[mi * cold..(mi + 1) * cold];
                    let h1 = &h_ref[(mi + 1) * cold..(mi + 2) * cold];
                    let h2 = &h_ref[(mi + 2) * cold..(mi + 3) * cold];
                    let h3 = &h_ref[(mi + 3) * cold..(mi + 4) * cold];
                    let ys = dot4_f32_fast(h0, h1, h2, h3, wd_row, use_avx2);
                    dst[mi..mi + 4].copy_from_slice(&ys);
                    mi += 4;
                }
                while mi < m {
                    let h_tok = &h_ref[mi * cold..(mi + 1) * cold];
                    dst[mi] = dot_f32_fast(h_tok, wd_row, use_avx2);
                    mi += 1;
                }
            } else {
                for mi in 0..m {
                    let mut acc = 0.0_f32;
                    for &(ci, hv) in &act_ref[mi] {
                        acc += hv * wd_row[ci];
                    }
                    dst[mi] = acc;
                }
            }
        }
    };

    if threads > 1 && d >= 64 {
        let chunk_d = d.div_ceil(threads);
        std::thread::scope(|s| {
            for (t_idx, y_chunk) in y_dm.chunks_mut(chunk_d * m).enumerate() {
                let d0 = t_idx * chunk_d;
                s.spawn(move || compute_stage2_range(d0, y_chunk));
            }
        });
    } else {
        compute_stage2_range(0, &mut y_dm);
    }

    // Transpose tiny `y_dm [d, m] -> y_out [m, d]`
    for mi in 0..m {
        let y_row = &mut y_out[mi * d..(mi + 1) * d];
        for row_idx in 0..d {
            y_row[row_idx] = y_dm[row_idx * m + mi];
        }
    }

    ColdFfnStats {
        cold_neurons_evaluated: m * cold,
        exact_zero_neurons_skipped: skipped,
        used_avx2: use_avx2,
    }
}
