//! Milestone 47 — `Strata-BasisMoE` (`W_e = W_base + U_e @ V_e^T + gamma_{s,e} * S_{1:8, e}`, `< 1.1` bpw).
//!
//! Combines:
//! - One shared BF16/FP16 base weight matrix `W_base [N, K]` across all `E` experts (`16 / E` bpw),
//! - Per-expert low-rank factors `U_e [E, N, R]` and `V_e [E, K, R]` (`32 * R / N` bpw), and
//! - Per-expert **1:8 structured-sparse ternary** residual `S_{1:8, e}` (`0.50` bpw: 8 nibbles per
//!   `u32` = 64 consecutive `K` weights, `pos = nibble & 7`, `sign = (nibble & 8) ? -1 : +1`).
//!
//! Achieves `< 1.1` effective bits per weight (`1.00` bpw at `E=64, N=K=2048, R=16`; `0.8125` bpw
//! at Qwen4's `E=256`) with exact fused GPU forward and analytical backward!

use crate::RuntimeError;

/// Factorized `Strata-BasisMoE` expert bank (`W_e = W_base + U_e @ V_e^T + gamma_s[e] * S_{1:8, e}`).
#[derive(Debug, Clone)]
pub struct BasisMoEWeights {
    pub num_experts: usize,
    pub out_dim: usize,
    pub in_dim: usize,
    pub rank: usize,
    /// Shared base weight `[N, K]` (stored logically in 16-bit BF16/FP16; FP32 host copy for math).
    pub w_base: Vec<f32>,
    /// Per-expert left low-rank factors `[E, N, R]`.
    pub u: Vec<f32>,
    /// Per-expert right low-rank factors `[E, K, R]`.
    pub v: Vec<f32>,
    /// Per-expert 1:8 sparse ternary residual `[E, N, K / 64]` (8 nibbles per `u32` = `0.50` bpw).
    pub s_packed: Vec<u32>,
    /// Per-expert least-squares scale for `S_{1:8, e}` (`[E]`).
    pub gamma_s: Vec<f32>,
}

impl BasisMoEWeights {
    /// Exact effective storage bits per logical MoE parameter (counting 16-bit `W_base`, `U_e`,
    /// `V_e`, 0.50-bpw 1:8 packed `S`, and 32-bit `gamma_s`).
    #[must_use]
    pub fn effective_bpw(&self) -> f64 {
        let total_params = (self.num_experts * self.out_dim * self.in_dim).max(1) as f64;
        let bits_base = (self.out_dim * self.in_dim) as f64 * 16.0;
        let bits_uv = (self.num_experts * (self.out_dim + self.in_dim) * self.rank) as f64 * 16.0;
        let bits_sparse = self.s_packed.len() as f64 * 32.0;
        let bits_scales = self.num_experts as f64 * 32.0;
        (bits_base + bits_uv + bits_sparse + bits_scales) / total_params
    }

    /// Exact logical bits per parameter for an arbitrary `(E, N, K, R)` BasisMoE configuration.
    #[must_use]
    pub fn theoretical_bpw(num_experts: usize, out_dim: usize, in_dim: usize, rank: usize) -> f64 {
        let total_params = (num_experts * out_dim * in_dim).max(1) as f64;
        let bits_base = (out_dim * in_dim) as f64 * 16.0;
        let bits_uv = (num_experts * (out_dim + in_dim) * rank) as f64 * 16.0;
        let bits_sparse = (num_experts * out_dim * in_dim) as f64 * 0.5;
        let bits_scales = num_experts as f64 * 32.0;
        (bits_base + bits_uv + bits_sparse + bits_scales) / total_params
    }

    /// Reconstruct dense expert matrix `W_e [N, K]` on CPU (for quality / cosine verification).
    #[must_use]
    pub fn reconstruct_expert(&self, e: usize) -> Vec<f32> {
        let (n, k, r) = (self.out_dim, self.in_dim, self.rank);
        let k_words = k / 64;
        let mut out = self.w_base.clone();
        let u_e = &self.u[e * n * r..(e + 1) * n * r];
        let v_e = &self.v[e * k * r..(e + 1) * k * r];
        let s_e = &self.s_packed[e * n * k_words..(e + 1) * n * k_words];
        let gs = self.gamma_s[e];
        for row in 0..n {
            let row_off = row * k;
            for col in 0..k {
                let mut lr = 0.0_f32;
                for ri in 0..r {
                    lr += u_e[row * r + ri] * v_e[col * r + ri];
                }
                out[row_off + col] += lr;
            }
            for w_idx in 0..k_words {
                let word = s_e[row * k_words + w_idx];
                let k0 = w_idx * 64;
                for g in 0..8_usize {
                    let nib = (word >> (g * 4)) & 0xF;
                    let pos = (nib & 7) as usize;
                    let sign = if (nib & 8) != 0 { -1.0_f32 } else { 1.0_f32 };
                    out[row_off + k0 + g * 8 + pos] += gs * sign;
                }
            }
        }
        out
    }

    /// Golden CPU reference forward (`y[t, n] = x[t] @ W_{e_t}[n]^T`).
    #[must_use]
    pub fn forward_cpu(&self, x: &[f32], expert_ids: &[u32]) -> Vec<f32> {
        let (t_len, n, k, r) = (expert_ids.len(), self.out_dim, self.in_dim, self.rank);
        let k_words = k / 64;
        let mut y = vec![0.0_f32; t_len * n];
        for (t, &eid) in expert_ids.iter().enumerate() {
            let e = eid as usize;
            let xt = &x[t * k..(t + 1) * k];
            let u_e = &self.u[e * n * r..(e + 1) * n * r];
            let v_e = &self.v[e * k * r..(e + 1) * k * r];
            let s_e = &self.s_packed[e * n * k_words..(e + 1) * n * k_words];
            let gs = self.gamma_s[e];
            // z[r] = x[t] @ V_e[:, r]
            let mut z = vec![0.0_f64; r];
            for col in 0..k {
                let xv = f64::from(xt[col]);
                for ri in 0..r {
                    z[ri] += xv * f64::from(v_e[col * r + ri]);
                }
            }
            for row in 0..n {
                let mut acc = 0.0_f64;
                let wb_row = &self.w_base[row * k..(row + 1) * k];
                for col in 0..k {
                    acc += f64::from(xt[col]) * f64::from(wb_row[col]);
                }
                for ri in 0..r {
                    acc += z[ri] * f64::from(u_e[row * r + ri]);
                }
                let mut sp = 0.0_f64;
                for w_idx in 0..k_words {
                    let word = s_e[row * k_words + w_idx];
                    let k0 = w_idx * 64;
                    for g in 0..8_usize {
                        let nib = (word >> (g * 4)) & 0xF;
                        let pos = (nib & 7) as usize;
                        let sign = if (nib & 8) != 0 { -1.0_f64 } else { 1.0_f64 };
                        sp += sign * f64::from(xt[k0 + g * 8 + pos]);
                    }
                }
                y[t * n + row] = (acc + f64::from(gs) * sp) as f32;
            }
        }
        y
    }
}

/// Pack a dense residual matrix `res [N, K]` (`K % 64 == 0`) into 1:8 structured-sparse ternary
/// (`s_packed [N, K/64]`) and compute its optimal least-squares scalar `gamma_s`.
pub fn pack_sparse_1to8_residual(res: &[f32], n: usize, k: usize) -> (Vec<u32>, f32) {
    let k_words = k / 64;
    let mut s_packed = vec![0_u32; n * k_words];
    let mut dot_rq = 0.0_f64;
    let mut count_nz = 0_u64;
    for row in 0..n {
        let row_off = row * k;
        for w_idx in 0..k_words {
            let mut word = 0_u32;
            let k0 = w_idx * 64;
            for g in 0..8_usize {
                let g0 = row_off + k0 + g * 8;
                let mut best_pos = 0_usize;
                let mut best_abs = -1.0_f32;
                let mut best_val = 0.0_f32;
                for j in 0..8_usize {
                    let v = res[g0 + j];
                    let a = v.abs();
                    if a > best_abs {
                        best_abs = a;
                        best_pos = j;
                        best_val = v;
                    }
                }
                let sign_bit = u32::from(best_val < 0.0) << 3;
                let nib = sign_bit | (best_pos as u32);
                word |= nib << (g * 4);
                dot_rq += f64::from(best_abs);
                count_nz += 1;
            }
            s_packed[row * k_words + w_idx] = word;
        }
    }
    let gamma_s = if count_nz > 0 {
        (dot_rq / count_nz as f64) as f32
    } else {
        0.0
    };
    (s_packed, gamma_s)
}

/// Deterministic truncated rank-`R` SVD (`U [N, R]`, `V [K, R]`, absorbing singular values into `U`)
/// via deflated power iteration on `D [N, K]`.
fn truncated_svd_deflated(
    diff: &[f32],
    n: usize,
    k: usize,
    rank: usize,
    power_iters: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut rem: Vec<f64> = diff.iter().map(|&x| f64::from(x)).collect();
    let mut u_out = vec![0.0_f32; n * rank];
    let mut v_out = vec![0.0_f32; k * rank];
    let iters = power_iters.max(4);

    for r in 0..rank {
        // Deterministic non-degenerate initial right singular vector v
        let mut v = vec![0.0_f64; k];
        for (j, vj) in v.iter_mut().enumerate() {
            let phase = ((j * 37 + r * 97 + 13) % 101) as f64 - 50.0;
            *vj = phase / 50.0;
        }
        let mut norm_v = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        for vj in &mut v {
            *vj /= norm_v;
        }

        let mut u = vec![0.0_f64; n];
        let mut sigma = 0.0_f64;
        for _ in 0..iters {
            // u = rem @ v
            for (row, u_slot) in u.iter_mut().enumerate().take(n) {
                let mut acc = 0.0_f64;
                let off = row * k;
                for (col, &vj) in v.iter().enumerate().take(k) {
                    acc += rem[off + col] * vj;
                }
                *u_slot = acc;
            }
            let norm_u = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm_u < 1e-12 {
                sigma = 0.0;
                break;
            }
            for ui in &mut u {
                *ui /= norm_u;
            }
            // v = rem^T @ u
            v.fill(0.0);
            for (row, &ui) in u.iter().enumerate().take(n) {
                let off = row * k;
                for (col, v_slot) in v.iter_mut().enumerate().take(k) {
                    *v_slot += ui * rem[off + col];
                }
            }
            norm_v = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            sigma = norm_v;
            if norm_v < 1e-12 {
                break;
            }
            for vj in &mut v {
                *vj /= norm_v;
            }
        }
        // Deflate: rem -= sigma * u * v^T, absorb sigma into u_out
        for row in 0..n {
            let su = sigma * u[row];
            u_out[row * rank + r] = su as f32;
            let off = row * k;
            for col in 0..k {
                rem[off + col] -= su * v[col];
            }
        }
        for col in 0..k {
            v_out[col * rank + r] = v[col] as f32;
        }
    }
    (u_out, v_out)
}

/// Factorize a bank of `E` dense MoE expert weight matrices `[E][N * K]` into `Strata-BasisMoE`:
///   `W_e ≈ W_base + U_e @ V_e^T + gamma_s[e] * S_{1:8, e}`.
pub fn basis_moe_factorize(
    experts: &[Vec<f32>],
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    svd_iters: usize,
) -> Result<BasisMoEWeights, RuntimeError> {
    let e_cnt = experts.len();
    if e_cnt == 0 || out_dim == 0 || in_dim == 0 || !in_dim.is_multiple_of(64) {
        return Err(RuntimeError::InvalidArgument(format!(
            "basis_moe_factorize requires E>0, N>0, K>0, K%64==0 (got E={e_cnt}, N={out_dim}, K={in_dim})"
        )));
    }
    let nk = out_dim * in_dim;
    for (i, w) in experts.iter().enumerate() {
        if w.len() != nk {
            return Err(RuntimeError::InvalidArgument(format!(
                "expert {i} length {} != N*K={nk}",
                w.len()
            )));
        }
    }

    // 1. Shared base weight = mean across all experts
    let mut w_base = vec![0.0_f32; nk];
    let inv_e = 1.0_f64 / e_cnt as f64;
    for idx in 0..nk {
        let mut s = 0.0_f64;
        for w in experts {
            s += f64::from(w[idx]);
        }
        w_base[idx] = (s * inv_e) as f32;
    }

    let k_words = in_dim / 64;
    let mut u_all = Vec::with_capacity(e_cnt * out_dim * rank);
    let mut v_all = Vec::with_capacity(e_cnt * in_dim * rank);
    let mut s_all = Vec::with_capacity(e_cnt * out_dim * k_words);
    let mut gamma_s = Vec::with_capacity(e_cnt);

    let mut diff = vec![0.0_f32; nk];
    let mut res = vec![0.0_f32; nk];
    for w in experts {
        for idx in 0..nk {
            diff[idx] = w[idx] - w_base[idx];
        }
        let (u_e, v_e) = if rank > 0 {
            truncated_svd_deflated(&diff, out_dim, in_dim, rank, svd_iters)
        } else {
            (Vec::new(), Vec::new())
        };
        // Residual R_e = D_e - U_e @ V_e^T
        for row in 0..out_dim {
            let off = row * in_dim;
            for col in 0..in_dim {
                let mut lr = 0.0_f32;
                for ri in 0..rank {
                    lr += u_e[row * rank + ri] * v_e[col * rank + ri];
                }
                res[off + col] = diff[off + col] - lr;
            }
        }
        let (s_e, gs) = pack_sparse_1to8_residual(&res, out_dim, in_dim);
        u_all.extend_from_slice(&u_e);
        v_all.extend_from_slice(&v_e);
        s_all.extend_from_slice(&s_e);
        gamma_s.push(gs);
    }

    Ok(BasisMoEWeights {
        num_experts: e_cnt,
        out_dim,
        in_dim,
        rank,
        w_base,
        u: u_all,
        v: v_all,
        s_packed: s_all,
        gamma_s,
    })
}
