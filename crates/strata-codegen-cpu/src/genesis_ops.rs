//! Milestone 88 — Deterministic CPU Golden Reference Oracle for Project GENESIS Primitives
//! (`#![forbid(unsafe_code)]`, zero `unwrap()`/`expect()`/`panic!()`).
//!
//! Provides exact FP32/FP64 reference implementations matching the NVIDIA PTX, Apple Metal 4 MSL,
//! and Vulkan SPIR-V 1.6 backends for:
//! 1. [`eval_lut_vq_matmul_cpu`]: M80 sub-1-bit LUT-Native VQ gather-add matmul.
//! 2. [`eval_procedural_gemm_cpu`]: M81 on-the-fly Sum-of-Kronecker + Low-Rank + Micro-Hash GEMM.
//! 3. [`eval_ttt_living_step_cpu`]: M83/M86 `genesis_plasticity_v1` 4-axis nonlinear fast-weight step.
//! 4. [`eval_invented_opt_step_cpu`]: M78 1-state cautious Nesterov + self-RMS + trust-clipped optimizer.

use crate::error::CpuExecError;

/// Exact deterministic CPU oracle for M80 sub-1-bit LUT-Native VQ matmul (`Y[M, N] = X[M, K] @ W_vq^T`).
#[allow(clippy::too_many_arguments)]
pub fn eval_lut_vq_matmul_cpu(
    x: &[f32],
    codes: &[u8],
    codebook: &[f32],
    row_scales: &[f32],
    m: usize,
    n: usize,
    k_blocks: usize,
    g_dim: usize,
    k_cb: usize,
) -> Result<Vec<f32>, CpuExecError> {
    let k = k_blocks.saturating_mul(g_dim);
    if x.len() != m.saturating_mul(k)
        || codes.len() != n.saturating_mul(k_blocks)
        || codebook.len() != k_cb.saturating_mul(g_dim)
        || row_scales.len() != n
    {
        return Err(CpuExecError::Internal(
            "eval_lut_vq_matmul_cpu: dimension mismatch".to_owned(),
        ));
    }
    let mut out = vec![0.0_f32; m.saturating_mul(n)];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f64;
            for b in 0..k_blocks {
                let cid = usize::from(codes[c * k_blocks + b]);
                if cid >= k_cb {
                    return Err(CpuExecError::Internal(format!(
                        "eval_lut_vq_matmul_cpu: code index {cid} >= k_cb {k_cb}"
                    )));
                }
                let x_base = r * k + b * g_dim;
                let cb_base = cid * g_dim;
                for j in 0..g_dim {
                    acc += f64::from(x[x_base + j]) * f64::from(codebook[cb_base + j]);
                }
            }
            out[r * n + c] = (acc * f64::from(row_scales[c])) as f32;
        }
    }
    Ok(out)
}

/// Exact deterministic CPU oracle for M81 on-the-fly Procedural Weight Synthesis GEMM:
/// `W[col, k] = sum_p A[p, n0, k0] * B[p, n1, k1] + sum_r U[col, r] * V[r, k] + gamma * H[hash(col, k)]`.
#[allow(clippy::too_many_arguments)]
pub fn eval_procedural_gemm_cpu(
    x: &[f32],
    kron_a: &[f32],
    kron_b: &[f32],
    low_u: &[f32],
    low_v: &[f32],
    hash_tbl: &[f32],
    m: usize,
    n0_sz: usize,
    n1_sz: usize,
    k0_sz: usize,
    k1_sz: usize,
    p_terms: usize,
    rank: usize,
    gamma: f32,
) -> Result<Vec<f32>, CpuExecError> {
    let n = n0_sz.saturating_mul(n1_sz);
    let k = k0_sz.saturating_mul(k1_sz);
    if hash_tbl.is_empty()
        || !hash_tbl.len().is_power_of_two()
        || x.len() != m.saturating_mul(k)
        || kron_a.len() != p_terms.saturating_mul(n0_sz).saturating_mul(k0_sz)
        || kron_b.len() != p_terms.saturating_mul(n1_sz).saturating_mul(k1_sz)
        || low_u.len() != n.saturating_mul(rank)
        || low_v.len() != rank.saturating_mul(k)
    {
        return Err(CpuExecError::Internal(
            "eval_procedural_gemm_cpu: dimension or hash table power-of-two mismatch".to_owned(),
        ));
    }
    let hmask = (hash_tbl.len() - 1) as u32;
    let mut out = vec![0.0_f32; m.saturating_mul(n)];
    for r in 0..m {
        for col in 0..n {
            let n0 = col / n1_sz;
            let n1 = col % n1_sz;
            let mut acc = 0.0_f64;
            for kk in 0..k {
                let k0 = kk / k1_sz;
                let k1 = kk % k1_sz;
                let mut w = 0.0_f64;
                for p in 0..p_terms {
                    let a = kron_a[(p * n0_sz + n0) * k0_sz + k0];
                    let b = kron_b[(p * n1_sz + n1) * k1_sz + k1];
                    w += f64::from(a) * f64::from(b);
                }
                for rr in 0..rank {
                    w += f64::from(low_u[col * rank + rr]) * f64::from(low_v[rr * k + kk]);
                }
                let mut h = (col as u32).wrapping_mul(2_654_435_761)
                    ^ (kk as u32).wrapping_mul(2_246_822_519);
                h ^= h >> 15;
                h = h.wrapping_mul(0x85eb_ca6b);
                h ^= h >> 13;
                w += f64::from(hash_tbl[(h & hmask) as usize]) * f64::from(gamma);
                acc += f64::from(x[r * k + kk]) * w;
            }
            out[r * n + col] = acc as f32;
        }
    }
    Ok(out)
}

/// Output of one deterministic CPU M86 `genesis_plasticity_v1` fast-weight step (`D = 32`).
#[derive(Debug, Clone, PartialEq)]
pub struct TttLivingStepOutput {
    pub y_out: [f32; 32],
    pub w1_new: Vec<f32>,
    pub w2_new: Vec<f32>,
    pub m1_new: Vec<f32>,
    pub m2_new: Vec<f32>,
}

/// Exact deterministic CPU oracle for M86 `genesis_plasticity_v1` (`mu=0.80, c=1.00, g=0.50, b=3.50, rho=0.50, kap=0.50`).
#[allow(clippy::too_many_arguments)]
pub fn eval_ttt_living_step_cpu(
    q: &[f32; 32],
    k: &[f32; 32],
    v: &[f32; 32],
    w1: &[f32],
    w2: &[f32],
    m1: &[f32],
    m2: &[f32],
    w1_0: &[f32],
    w2_0: &[f32],
    eta: f32,
    lam: f32,
) -> Result<TttLivingStepOutput, CpuExecError> {
    const N: usize = 32;
    const MAT: usize = N * N;
    if w1.len() != MAT
        || w2.len() != MAT
        || m1.len() != MAT
        || m2.len() != MAT
        || w1_0.len() != MAT
        || w2_0.len() != MAT
    {
        return Err(CpuExecError::Internal(
            "eval_ttt_living_step_cpu: expected 32x32 (1024-elem) matrices".to_owned(),
        ));
    }

    let silu = |x: f32| -> f32 { x / (1.0_f32 + (-x.clamp(-20.0, 20.0)).exp()) };
    let sigmoid = |x: f32| -> f32 { 1.0_f32 / (1.0_f32 + (-x.clamp(-20.0, 20.0)).exp()) };

    let mut z1 = [0.0_f32; N];
    let mut h = [0.0_f32; N];
    for r in 0..N {
        let mut acc = 0.0_f32;
        for c in 0..N {
            acc += w1[r * N + c] * k[c];
        }
        z1[r] = acc;
        h[r] = silu(acc);
    }

    let mut err = [0.0_f32; N];
    let mut err_sq = 0.0_f32;
    for r in 0..N {
        let mut acc = k[r];
        for c in 0..N {
            acc += w2[r * N + c] * h[c];
        }
        let e = acc - v[r];
        err[r] = e;
        err_sq += e * e;
    }

    let mut d2 = [0.0_f32; N];
    for r in 0..N {
        d2[r] = err[r].tanh();
    }
    let rms_e = (err_sq / (N as f32) + 1e-6_f32).sqrt();
    let eta_eff = eta * (1.0_f32 + 0.5_f32 * ((3.5_f32 * rms_e).tanh() - 0.5_f32));

    let mut d1 = [0.0_f32; N];
    for c in 0..N {
        let mut dh = 0.0_f32;
        for r in 0..N {
            dh += w2[r * N + c] * d2[r];
        }
        let s = sigmoid(z1[c]);
        d1[c] = dh * (s * (1.0_f32 + z1[c] * (1.0_f32 - s)));
    }

    let mut m1_new = vec![0.0_f32; MAT];
    let mut m2_new = vec![0.0_f32; MAT];
    for r in 0..N {
        for c in 0..N {
            let idx = r * N + c;
            m1_new[idx] = 0.80_f32 * m1[idx] + d1[r] * k[c];
            m2_new[idx] = 0.80_f32 * m2[idx] + d2[r] * h[c];
        }
    }

    // 1-step spectral polynomial matching std/invented/genesis_plasticity_v1.str
    let spec_poly = |m: &[f32]| -> Vec<f32> {
        let mut a = vec![0.0_f32; MAT];
        for i in 0..N {
            for j in 0..N {
                let mut acc = 0.0_f32;
                for kk in 0..N {
                    acc += m[kk * N + i] * m[kk * N + j];
                }
                a[i * N + j] = acc;
            }
        }
        let mut out = vec![0.0_f32; MAT];
        for i in 0..N {
            for j in 0..N {
                let mut ma = 0.0_f32;
                for kk in 0..N {
                    ma += m[i * N + kk] * (-4.775_f32 * a[kk * N + j]);
                }
                out[i * N + j] = 3.4445_f32 * m[i * N + j] + ma;
            }
        }
        out
    };
    let ns1 = spec_poly(&m1_new);
    let ns2 = spec_poly(&m2_new);

    let anc = 0.50_f32 * (1.0_f32 - lam);
    let mut w1_new = vec![0.0_f32; MAT];
    let mut w2_new = vec![0.0_f32; MAT];
    for idx in 0..MAT {
        let u1 = 0.50_f32 * m1_new[idx] + 0.50_f32 * ns1[idx];
        let u2 = 0.50_f32 * m2_new[idx] + 0.50_f32 * ns2[idx];
        w1_new[idx] = lam * w1[idx] + anc * w1_0[idx] - eta_eff * u1;
        w2_new[idx] = lam * w2[idx] + anc * w2_0[idx] - eta_eff * u2;
    }

    let mut hq = [0.0_f32; N];
    for r in 0..N {
        let mut acc = 0.0_f32;
        for c in 0..N {
            acc += w1_new[r * N + c] * q[c];
        }
        hq[r] = silu(acc);
    }
    let mut y_out = [0.0_f32; N];
    for r in 0..N {
        let mut acc = q[r];
        for c in 0..N {
            acc += w2_new[r * N + c] * hq[c];
        }
        y_out[r] = acc;
    }

    Ok(TttLivingStepOutput {
        y_out,
        w1_new,
        w2_new,
        m1_new,
        m2_new,
    })
}

/// Exact deterministic CPU oracle for M78 `StrataInventedOptimizer` (`std/invented/optimizer_v1.str`).
pub fn eval_invented_opt_step_cpu(
    w: &[f32],
    g: &[f32],
    m: &[f32],
    lr: f32,
    wd: f32,
) -> Result<(Vec<f32>, Vec<f32>), CpuExecError> {
    if w.len() != g.len() || w.len() != m.len() {
        return Err(CpuExecError::Internal(
            "eval_invented_opt_step_cpu: mismatched slice lengths".to_owned(),
        ));
    }
    let mut w_new = Vec::with_capacity(w.len());
    let mut m_new = Vec::with_capacity(w.len());
    for i in 0..w.len() {
        let wi = w[i];
        let gi = g[i];
        let mi = 0.88_f32 * m[i] + 0.12_f32 * gi;
        let u_raw = 0.88_f32 * mi + 0.12_f32 * gi;
        let u_pre = u_raw / (u_raw * u_raw + 0.35_f32 * gi * gi + 1e-8_f32).sqrt();
        let c_align = 0.5_f32 * (1.0_f32 + (u_pre * gi).tanh());
        let u_caut = u_pre * (0.101_f32 + (1.462_f32 - 0.101_f32) * c_align);
        let u_fin = 3.29_f32 * (u_caut * 0.303_951_f32).tanh();
        let wd_align = 0.5_f32 * (1.0_f32 + (u_fin * wi).tanh());
        let wn = wi - lr * (u_fin + wd * wd_align * wi);
        w_new.push(wn);
        m_new.push(mi);
    }
    Ok((w_new, m_new))
}
