//! Milestone 81 — On-the-Fly Procedural Weight Synthesis (`#![forbid(unsafe_code)]`).
//!
//! Represents a massive `[N, K]` weight matrix (`N = n1 * n2`, `K = k1 * k2`, `K % 64 == 0`) with
//! zero dense HBM weight storage via the additive procedural decomposition:
//!
//! ```text
//! W[n, k] = sum_{p=0}^{P-1} A[p, n1, k1] * B[p, n2, k2]
//!         + sum_{r=0}^{R-1} U[n, r] * V[k, r]
//!         + gamma * sign(h(n, k / 64)) * theta[h(n, k / 64) mod (H / 64), k % 64]
//! ```
//!
//! Block-64 Micro-Hash (`B_HASH = 64`, `H = 4096 -> H_BLK = 64` learnable 64D prototypes) enables
//! **Single-Pass Zero-Atomic K-Inverted SRAM Hash-LUT** synthesis (`s_lut[64][64] = 16 KiB` FP32
//! holds ALL `K = 4096` blocks at once -> `0` global atomics for `M = 1`, `3` CTAs/SM for `M = 2..16`,
//! `0 B` dense weight HBM reads, `0` FMAs in the N-loop!).

use std::collections::{BTreeMap, BTreeSet};

use strata_ir::{FunctionBuilder, IrBuildError, Module, ModuleBuilder, Op, ValueId, verify};
use strata_types::{DType, MemoryTier};

use crate::bitplane::remap_op_values;
use crate::quantizer::{effective_fwht_block, fwht_rows};

/// Golden-ratio Fibonacci hash multiplier for output row `n`.
pub const PROC_HASH_C1: u32 = 0x9e37_79b1;
/// MurmurHash3 avalanche multiplier for input block-64 group `kb = k / 64`.
pub const PROC_HASH_C2: u32 = 0x85eb_ca6b;
/// Block size of each Micro-Hash prototype (`64` weights per hash -> `H = 4096` yields `64` prototypes,
/// fitting ALL `K = 4096` blocks in `16 KiB` SRAM simultaneously with `0` global atomics at `M = 1`!).
pub const PROC_HASH_BLK: usize = 64;

/// Deterministic block-64 micro-hash mapping `(n, kb)` to `(blk_idx in 0..H/64, neg_sign)`.
///
/// Exact bit-for-bit contract shared by the CPU golden oracle and all M81 PTX forward/backward kernels:
/// `h = (n * PROC_HASH_C1) ^ (kb * PROC_HASH_C2); h_mix = h ^ (h >> 16);`
/// `blk_idx = h_mix & h_blk_mask; neg_sign = (h & 0x8000_0000) != 0`.
#[inline]
#[must_use]
pub const fn procedural_hash_blk64(n: u32, kb: u32, h_blk_mask: u32) -> (usize, bool) {
    let h = n.wrapping_mul(PROC_HASH_C1) ^ kb.wrapping_mul(PROC_HASH_C2);
    let h_mix = h ^ (h >> 16);
    let blk_idx = (h_mix & h_blk_mask) as usize;
    let neg_sign = (h & 0x8000_0000) != 0;
    (blk_idx, neg_sign)
}

/// Structural configuration for a procedurally synthesized `[N, K]` weight matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProceduralWeightConfig {
    pub n1: usize,
    pub n2: usize,
    pub k1: usize,
    pub k2: usize,
    pub kron_terms: usize,
    pub rank: usize,
    /// Log2 of scalar `theta` table length (`4..=12` -> `H = 16..=4096` floats, `H/4` vec4 entries).
    pub hash_bits: u8,
    /// Scale multiplier on the on-the-fly micro-hash residual (`0.0` skips hash term).
    pub gamma: f32,
    /// Optional Sylvester FWHT input rotation (`X_rot = FWHT_B(X)`).
    pub enable_fwht: bool,
}

impl ProceduralWeightConfig {
    /// Canonical `4096 × 4096` preset: `n1=n2=k1=k2=64, P=16, R=64, H=4096` (`1.258 MiB` FP16 = `25.44×` smaller!).
    #[must_use]
    pub const fn preset_4096(gamma: f32, enable_fwht: bool) -> Self {
        Self {
            n1: 64,
            n2: 64,
            k1: 64,
            k2: 64,
            kron_terms: 16,
            rank: 64,
            hash_bits: 12,
            gamma,
            enable_fwht,
        }
    }

    #[must_use]
    pub const fn n(&self) -> usize {
        self.n1 * self.n2
    }

    #[must_use]
    pub const fn k(&self) -> usize {
        self.k1 * self.k2
    }

    #[must_use]
    pub const fn hash_table_len(&self) -> usize {
        1usize << (self.hash_bits as usize)
    }

    #[must_use]
    pub const fn hash_blk_len(&self) -> usize {
        self.hash_table_len() / PROC_HASH_BLK
    }

    #[must_use]
    pub const fn hash_blk_mask(&self) -> u32 {
        (self.hash_blk_len() as u32).saturating_sub(1)
    }

    /// Corresponding first-class Strata IR [`DType::ProceduralWeight`].
    #[must_use]
    pub const fn to_dtype(&self) -> DType {
        DType::ProceduralWeight {
            kron_terms: self.kron_terms as u16,
            rank: self.rank as u16,
            hash_bits: self.hash_bits,
        }
    }

    /// Validate structural invariants required by both the CPU oracle and PTX kernels.
    pub fn validate(&self) -> Result<(), String> {
        if self.n1 == 0 || self.n2 == 0 || self.k1 == 0 || self.k2 == 0 {
            return Err("procedural Kronecker dimensions n1, n2, k1, k2 must be > 0".to_owned());
        }
        if !self.k().is_multiple_of(PROC_HASH_BLK) {
            return Err(format!(
                "procedural K = k1*k2 = {} must be a multiple of {} for block-16 K-Inverted Hash-LUT",
                self.k(),
                PROC_HASH_BLK
            ));
        }
        if self.kron_terms == 0 {
            return Err("procedural kron_terms P must be >= 1".to_owned());
        }
        if !(6..=12).contains(&self.hash_bits) {
            return Err(format!(
                "procedural hash_bits={} must be in 6..=12 (H in 64..=4096 floats, H_BLK in 1..=64)",
                self.hash_bits
            ));
        }
        Ok(())
    }

    /// Total scalar parameter count across `A, B, U, V, theta`.
    #[must_use]
    pub const fn total_params(&self) -> usize {
        let a_len = self.kron_terms * self.n1 * self.k1;
        let b_len = self.kron_terms * self.n2 * self.k2;
        let u_len = self.n() * self.rank;
        let v_len = self.k() * self.rank;
        let t_len = self.hash_table_len();
        a_len + b_len + u_len + v_len + t_len
    }

    /// Serialized FP16 factor footprint in bytes (`2 B/param`).
    #[must_use]
    pub const fn storage_bytes_fp16(&self) -> usize {
        self.total_params() * 2
    }

    /// Master FP32 parameter footprint in bytes (`4 B/param`).
    #[must_use]
    pub const fn storage_bytes_f32(&self) -> usize {
        self.total_params() * 4
    }

    /// Dense FP16 matrix size (`N * K * 2 B`).
    #[must_use]
    pub const fn dense_fp16_bytes(&self) -> usize {
        self.n() * self.k() * 2
    }

    /// Compression ratio of FP16 procedural factors vs dense FP16 weight matrix.
    #[must_use]
    pub fn compression_vs_fp16_dense(&self) -> f64 {
        (self.dense_fp16_bytes() as f64) / (self.storage_bytes_fp16().max(1) as f64)
    }

    /// Effective bits-per-virtual-weight (FP16 factor storage).
    #[must_use]
    pub fn effective_bpw_fp16(&self) -> f64 {
        ((self.storage_bytes_fp16() as f64) * 8.0) / ((self.n() * self.k()).max(1) as f64)
    }
}

/// Complete compact parameter set for a procedural weight matrix `W[N, K]`.
#[derive(Debug, Clone)]
pub struct ProceduralWeightParams {
    pub config: ProceduralWeightConfig,
    /// Kronecker left factors `A[P, n1, k1]`.
    pub a: Vec<f32>,
    /// Kronecker right factors `B[P, n2, k2]`.
    pub b: Vec<f32>,
    /// Low-rank output factor `U[N, R]`.
    pub u: Vec<f32>,
    /// Low-rank input factor `V[K, R]`.
    pub v: Vec<f32>,
    /// Shared SRAM micro-hash parameter table `theta[H]` (`[H/4, 4]`).
    pub theta: Vec<f32>,
}

impl ProceduralWeightParams {
    /// Validate buffer lengths against `self.config`.
    pub fn validate(&self) -> Result<(), String> {
        self.config.validate()?;
        let c = &self.config;
        if self.a.len() != c.kron_terms * c.n1 * c.k1 {
            return Err(format!(
                "A len {} != P*n1*k1 ({})",
                self.a.len(),
                c.kron_terms * c.n1 * c.k1
            ));
        }
        if self.b.len() != c.kron_terms * c.n2 * c.k2 {
            return Err(format!(
                "B len {} != P*n2*k2 ({})",
                self.b.len(),
                c.kron_terms * c.n2 * c.k2
            ));
        }
        if self.u.len() != c.n() * c.rank {
            return Err(format!(
                "U len {} != N*R ({})",
                self.u.len(),
                c.n() * c.rank
            ));
        }
        if self.v.len() != c.k() * c.rank {
            return Err(format!(
                "V len {} != K*R ({})",
                self.v.len(),
                c.k() * c.rank
            ));
        }
        if self.theta.len() != c.hash_table_len() {
            return Err(format!(
                "theta len {} != H ({})",
                self.theta.len(),
                c.hash_table_len()
            ));
        }
        Ok(())
    }

    /// Materialize the exact dense `[N, K]` matrix on CPU (ONLY for tests & verification).
    pub fn materialize_dense(&self) -> Result<Vec<f32>, String> {
        self.validate()?;
        let c = &self.config;
        let n_tot = c.n();
        let k_tot = c.k();
        let h_mask = c.hash_blk_mask();
        let gamma = f64::from(c.gamma);
        let mut w = vec![0.0_f32; n_tot * k_tot];

        for i1 in 0..c.n1 {
            for i2 in 0..c.n2 {
                let n = i1 * c.n2 + i2;
                for j1 in 0..c.k1 {
                    for j2 in 0..c.k2 {
                        let k = j1 * c.k2 + j2;
                        let mut acc = 0.0_f64;
                        for p in 0..c.kron_terms {
                            let av = f64::from(self.a[(p * c.n1 + i1) * c.k1 + j1]);
                            let bv = f64::from(self.b[(p * c.n2 + i2) * c.k2 + j2]);
                            acc += av * bv;
                        }
                        for r in 0..c.rank {
                            acc += f64::from(self.u[n * c.rank + r])
                                * f64::from(self.v[k * c.rank + r]);
                        }
                        if gamma != 0.0 {
                            let kb = (k / PROC_HASH_BLK) as u32;
                            let j = k % PROC_HASH_BLK;
                            let (b_idx, neg) = procedural_hash_blk64(n as u32, kb, h_mask);
                            let tv = f64::from(self.theta[b_idx * PROC_HASH_BLK + j]);
                            let s = if neg { -1.0 } else { 1.0 };
                            acc += gamma * s * tv;
                        }
                        w[n * k_tot + k] = acc as f32;
                    }
                }
            }
        }
        Ok(w)
    }
}

/// Exact analytical gradients returned by [`procedural_gemm_bwd_cpu`].
#[derive(Debug, Clone)]
pub struct ProceduralGrads {
    pub dx: Vec<f32>,
    pub da: Vec<f32>,
    pub db: Vec<f32>,
    pub du: Vec<f32>,
    pub dv: Vec<f32>,
    pub dtheta: Vec<f32>,
}

fn maybe_fwht_rows(x: &[f32], rows: usize, cols: usize, enable_fwht: bool) -> Vec<f32> {
    if !enable_fwht {
        return x.to_vec();
    }
    let blk = effective_fwht_block(cols, 256);
    fwht_rows(x, rows, cols, blk)
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

/// Golden FP64-accumulated CPU forward oracle `Y[M, N] = X_rot[M, K] @ W_proc^T` with ZERO dense `W` materialization.
pub fn procedural_gemm_fwd_cpu(
    x: &[f32],
    m: usize,
    params: &ProceduralWeightParams,
) -> Result<Vec<f32>, String> {
    params.validate()?;
    let c = &params.config;
    let n_tot = c.n();
    let k_tot = c.k();
    if x.len() != m * k_tot {
        return Err(format!("X len {} != M*K ({})", x.len(), m * k_tot));
    }

    let x_rot = maybe_fwht_rows(x, m, k_tot, c.enable_fwht);
    let mut y = vec![0.0_f64; m * n_tot];

    // 1. Factored Kronecker: Z[m, p, k1, n2] = sum_{k2} X[m, k1, k2] * B[p, n2, k2]
    let z_stride_m = c.kron_terms * c.k1 * c.n2;
    let mut z = vec![0.0_f64; m * z_stride_m];
    for mi in 0..m {
        for p in 0..c.kron_terms {
            for j1 in 0..c.k1 {
                for i2 in 0..c.n2 {
                    let mut s = 0.0_f64;
                    let x_base = (mi * c.k1 + j1) * c.k2;
                    let b_base = (p * c.n2 + i2) * c.k2;
                    for j2 in 0..c.k2 {
                        s += f64::from(x_rot[x_base + j2]) * f64::from(params.b[b_base + j2]);
                    }
                    z[mi * z_stride_m + (p * c.k1 + j1) * c.n2 + i2] = s;
                }
            }
        }
    }
    // Y_kron[m, n1, n2] = sum_{p, k1} A[p, n1, k1] * Z[m, p, k1, n2]
    for mi in 0..m {
        for i1 in 0..c.n1 {
            for i2 in 0..c.n2 {
                let mut s = 0.0_f64;
                for p in 0..c.kron_terms {
                    let a_base = (p * c.n1 + i1) * c.k1;
                    let z_p_base = mi * z_stride_m + p * c.k1 * c.n2 + i2;
                    for j1 in 0..c.k1 {
                        s += f64::from(params.a[a_base + j1]) * z[z_p_base + j1 * c.n2];
                    }
                }
                y[mi * n_tot + i1 * c.n2 + i2] += s;
            }
        }
    }

    // 2. Low-Rank: H[m, r] = sum_k X[m, k] * V[k, r]; Y += H @ U^T
    if c.rank > 0 {
        let mut h = vec![0.0_f64; m * c.rank];
        for mi in 0..m {
            for r in 0..c.rank {
                let mut s = 0.0_f64;
                for k in 0..k_tot {
                    s += f64::from(x_rot[mi * k_tot + k]) * f64::from(params.v[k * c.rank + r]);
                }
                h[mi * c.rank + r] = s;
            }
        }
        for mi in 0..m {
            for n in 0..n_tot {
                let mut s = 0.0_f64;
                for r in 0..c.rank {
                    s += f64::from(params.u[n * c.rank + r]) * h[mi * c.rank + r];
                }
                y[mi * n_tot + n] += s;
            }
        }
    }

    // 3. On-the-Fly Block-16 Micro-Hash Residual (0 dense weight matrix!)
    let gamma = f64::from(c.gamma);
    if gamma != 0.0 {
        let kb_tot = k_tot / PROC_HASH_BLK;
        let h_mask = c.hash_blk_mask();
        for mi in 0..m {
            let x_row = &x_rot[mi * k_tot..(mi + 1) * k_tot];
            for n in 0..n_tot {
                let mut s_hash = 0.0_f64;
                for kb in 0..kb_tot {
                    let (b_idx, neg) = procedural_hash_blk64(n as u32, kb as u32, h_mask);
                    let t_base = b_idx * PROC_HASH_BLK;
                    let x_base = kb * PROC_HASH_BLK;
                    let mut dot = 0.0_f64;
                    for j in 0..PROC_HASH_BLK {
                        dot += f64::from(params.theta[t_base + j]) * f64::from(x_row[x_base + j]);
                    }
                    if neg {
                        s_hash -= dot;
                    } else {
                        s_hash += dot;
                    }
                }
                y[mi * n_tot + n] += gamma * s_hash;
            }
        }
    }

    Ok(y.into_iter().map(|v| v as f32).collect())
}

/// Golden FP64-accumulated exact analytical backward `(dX, dA, dB, dU, dV, dTheta)` with ZERO dense `W` materialization.
pub fn procedural_gemm_bwd_cpu(
    x: &[f32],
    dy: &[f32],
    m: usize,
    params: &ProceduralWeightParams,
) -> Result<ProceduralGrads, String> {
    params.validate()?;
    let c = &params.config;
    let n_tot = c.n();
    let k_tot = c.k();
    if x.len() != m * k_tot {
        return Err(format!("X len {} != M*K ({})", x.len(), m * k_tot));
    }
    if dy.len() != m * n_tot {
        return Err(format!("dY len {} != M*N ({})", dy.len(), m * n_tot));
    }

    let x_rot = maybe_fwht_rows(x, m, k_tot, c.enable_fwht);
    let mut dx_rot = vec![0.0_f64; m * k_tot];
    let mut da = vec![0.0_f64; params.a.len()];
    let mut db = vec![0.0_f64; params.b.len()];
    let mut du = vec![0.0_f64; params.u.len()];
    let mut dv = vec![0.0_f64; params.v.len()];
    let mut dtheta = vec![0.0_f64; params.theta.len()];

    // 1. Kronecker analytical backward via Z and dZ
    let z_stride_m = c.kron_terms * c.k1 * c.n2;
    let mut z = vec![0.0_f64; m * z_stride_m];
    for mi in 0..m {
        for p in 0..c.kron_terms {
            for j1 in 0..c.k1 {
                for i2 in 0..c.n2 {
                    let mut s = 0.0_f64;
                    let x_base = (mi * c.k1 + j1) * c.k2;
                    let b_base = (p * c.n2 + i2) * c.k2;
                    for j2 in 0..c.k2 {
                        s += f64::from(x_rot[x_base + j2]) * f64::from(params.b[b_base + j2]);
                    }
                    z[mi * z_stride_m + (p * c.k1 + j1) * c.n2 + i2] = s;
                }
            }
        }
    }

    // dA[p, n1, k1] = sum_{m, n2} dY[m, n1, n2] * Z[m, p, k1, n2]
    for p in 0..c.kron_terms {
        for i1 in 0..c.n1 {
            for j1 in 0..c.k1 {
                let mut s = 0.0_f64;
                for mi in 0..m {
                    let dy_base = (mi * c.n1 + i1) * c.n2;
                    let z_base = mi * z_stride_m + (p * c.k1 + j1) * c.n2;
                    for i2 in 0..c.n2 {
                        s += f64::from(dy[dy_base + i2]) * z[z_base + i2];
                    }
                }
                da[(p * c.n1 + i1) * c.k1 + j1] = s;
            }
        }
    }

    // dZ[m, p, k1, n2] = sum_{n1} dY[m, n1, n2] * A[p, n1, k1]
    let mut dz = vec![0.0_f64; m * z_stride_m];
    for mi in 0..m {
        for p in 0..c.kron_terms {
            for j1 in 0..c.k1 {
                for i2 in 0..c.n2 {
                    let mut s = 0.0_f64;
                    for i1 in 0..c.n1 {
                        let dy_v = f64::from(dy[(mi * c.n1 + i1) * c.n2 + i2]);
                        let a_v = f64::from(params.a[(p * c.n1 + i1) * c.k1 + j1]);
                        s += dy_v * a_v;
                    }
                    dz[mi * z_stride_m + (p * c.k1 + j1) * c.n2 + i2] = s;
                }
            }
        }
    }

    // dB[p, n2, k2] = sum_{m, k1} dZ[m, p, k1, n2] * X[m, k1, k2]
    for p in 0..c.kron_terms {
        for i2 in 0..c.n2 {
            for j2 in 0..c.k2 {
                let mut s = 0.0_f64;
                for mi in 0..m {
                    for j1 in 0..c.k1 {
                        let dz_v = dz[mi * z_stride_m + (p * c.k1 + j1) * c.n2 + i2];
                        let x_v = f64::from(x_rot[(mi * c.k1 + j1) * c.k2 + j2]);
                        s += dz_v * x_v;
                    }
                }
                db[(p * c.n2 + i2) * c.k2 + j2] = s;
            }
        }
    }

    // dX_kron[m, k1, k2] = sum_{p, n2} dZ[m, p, k1, n2] * B[p, n2, k2]
    for mi in 0..m {
        for j1 in 0..c.k1 {
            for j2 in 0..c.k2 {
                let mut s = 0.0_f64;
                for p in 0..c.kron_terms {
                    let dz_base = mi * z_stride_m + (p * c.k1 + j1) * c.n2;
                    for i2 in 0..c.n2 {
                        s += dz[dz_base + i2] * f64::from(params.b[(p * c.n2 + i2) * c.k2 + j2]);
                    }
                }
                dx_rot[(mi * c.k1 + j1) * c.k2 + j2] += s;
            }
        }
    }

    // 2. Low-Rank analytical backward
    if c.rank > 0 {
        let mut h = vec![0.0_f64; m * c.rank];
        let mut dh = vec![0.0_f64; m * c.rank];
        for mi in 0..m {
            for r in 0..c.rank {
                let mut sh = 0.0_f64;
                for k in 0..k_tot {
                    sh += f64::from(x_rot[mi * k_tot + k]) * f64::from(params.v[k * c.rank + r]);
                }
                h[mi * c.rank + r] = sh;

                let mut sdh = 0.0_f64;
                for n in 0..n_tot {
                    sdh += f64::from(dy[mi * n_tot + n]) * f64::from(params.u[n * c.rank + r]);
                }
                dh[mi * c.rank + r] = sdh;
            }
        }
        for n in 0..n_tot {
            for r in 0..c.rank {
                let mut s = 0.0_f64;
                for mi in 0..m {
                    s += f64::from(dy[mi * n_tot + n]) * h[mi * c.rank + r];
                }
                du[n * c.rank + r] = s;
            }
        }
        for k in 0..k_tot {
            for r in 0..c.rank {
                let mut s = 0.0_f64;
                for mi in 0..m {
                    s += f64::from(x_rot[mi * k_tot + k]) * dh[mi * c.rank + r];
                }
                dv[k * c.rank + r] = s;
            }
        }
        for mi in 0..m {
            for k in 0..k_tot {
                let mut s = 0.0_f64;
                for r in 0..c.rank {
                    s += dh[mi * c.rank + r] * f64::from(params.v[k * c.rank + r]);
                }
                dx_rot[mi * k_tot + k] += s;
            }
        }
    }

    // 3. On-the-Fly Block-16 Micro-Hash analytical backward (dX_hash + dTheta)
    let gamma = f64::from(c.gamma);
    if gamma != 0.0 {
        let kb_tot = k_tot / PROC_HASH_BLK;
        let h_mask = c.hash_blk_mask();
        for n in 0..n_tot {
            for kb in 0..kb_tot {
                let (b_idx, neg) = procedural_hash_blk64(n as u32, kb as u32, h_mask);
                let s = if neg { -gamma } else { gamma };
                let t_base = b_idx * PROC_HASH_BLK;
                let k_base = kb * PROC_HASH_BLK;
                for mi in 0..m {
                    let dy_mn = f64::from(dy[mi * n_tot + n]) * s;
                    for j in 0..PROC_HASH_BLK {
                        dx_rot[mi * k_tot + k_base + j] +=
                            dy_mn * f64::from(params.theta[t_base + j]);
                        dtheta[t_base + j] += dy_mn * f64::from(x_rot[mi * k_tot + k_base + j]);
                    }
                }
            }
        }
    }

    // Inverse FWHT on dX_rot (Sylvester FWHT is orthogonal symmetric: H^T == H).
    let dx_rot_f32: Vec<f32> = dx_rot.into_iter().map(|v| v as f32).collect();
    let dx = maybe_fwht_rows(&dx_rot_f32, m, k_tot, c.enable_fwht);

    Ok(ProceduralGrads {
        dx,
        da: da.into_iter().map(|v| v as f32).collect(),
        db: db.into_iter().map(|v| v as f32).collect(),
        du: du.into_iter().map(|v| v as f32).collect(),
        dv: dv.into_iter().map(|v| v as f32).collect(),
        dtheta: dtheta.into_iter().map(|v| v as f32).collect(),
    })
}

/// Verified `TensorIR -> TensorIR` pass rewriting eligible 2D HBM `w*`/`weight*` parameters to
/// [`DType::ProceduralWeight`] with explicit register-tier `Op::UnpackSubByte`, guaranteeing
/// `strata_ir::verify` passes on entry and exit.
pub fn lower_procedural_weights(
    module: &Module,
    kron_terms: u16,
    rank: u16,
    hash_bits: u8,
) -> Result<(Module, usize), IrBuildError> {
    verify(module).map_err(IrBuildError::VerificationFailed)?;
    let proc_dtype = DType::ProceduralWeight {
        kron_terms,
        rank,
        hash_bits,
    };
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

        let mut proc_params = BTreeSet::<ValueId>::new();
        for p in &func.params {
            if let Some(tty) = module.type_of(p.ty)
                && tty.tier == MemoryTier::Hbm
                && tty.shape.rank() == 2
                && matches!(tty.dtype, DType::F32 | DType::Bf16)
                && (p.name.starts_with('w') || p.name.contains("weight"))
            {
                proc_params.insert(p.value);
            }
        }

        let mut val_map = BTreeMap::<ValueId, ValueId>::new();
        let mut orig_dtype_of = BTreeMap::<ValueId, DType>::new();
        let mut proc_values = BTreeSet::<ValueId>::new();

        for p in &func.params {
            let Some(vty) = module.value_type_of(p.ty) else {
                return Err(IrBuildError::Internal("missing parameter type".to_owned()));
            };
            if proc_params.contains(&p.value)
                && let Some(tty) = vty.as_tensor()
            {
                let new_tid = mb.intern_type(tty.with_dtype(proc_dtype))?;
                let new_v = fb.add_param(p.name.clone(), new_tid, p.span)?;
                val_map.insert(p.value, new_v);
                orig_dtype_of.insert(p.value, tty.dtype);
                proc_values.insert(p.value);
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
                Op::MoveTier { src, from, to } if proc_values.contains(src) => {
                    let Some(&mapped_src) = val_map.get(src) else {
                        return Err(IrBuildError::Internal("unmapped src".to_owned()));
                    };
                    let Some(tty) = old_vty.as_tensor() else {
                        return Err(IrBuildError::Internal("expected tensor type".to_owned()));
                    };
                    let Some(&orig_dt) = orig_dtype_of.get(src) else {
                        return Err(IrBuildError::Internal("missing orig dtype".to_owned()));
                    };
                    let proc_moved_tid = mb.intern_type(tty.with_dtype(proc_dtype))?;
                    let moved_v = fb.emit(
                        Op::MoveTier {
                            src: mapped_src,
                            from: *from,
                            to: *to,
                        },
                        proc_moved_tid,
                        inst.span,
                    )?;
                    if *to == MemoryTier::Reg {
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
                        proc_values.insert(inst.result);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let f = (((s >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
            out.push(f * scale);
        }
        out
    }

    #[test]
    fn preset_4096_storage_and_compression_bounds() {
        let cfg = ProceduralWeightConfig::preset_4096(0.1, false);
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.n(), 4096);
        assert_eq!(cfg.k(), 4096);
        let fp16_mib = (cfg.storage_bytes_fp16() as f64) / (1024.0 * 1024.0);
        assert!(
            fp16_mib <= 2.0,
            "4096x4096 procedural FP16 storage {fp16_mib:.4} MiB must be <= 2.0 MiB"
        );
        assert!(
            cfg.compression_vs_fp16_dense() >= 16.0,
            "compression ratio {:.2}x must be >= 16x",
            cfg.compression_vs_fp16_dense()
        );
    }

    #[test]
    fn fwd_matches_materialized_dense_and_bwd_matches_finite_diff() {
        for enable_fwht in [false, true] {
            let cfg = ProceduralWeightConfig {
                n1: 4,
                n2: 4,
                k1: 8,
                k2: 8, // K = 64
                kron_terms: 3,
                rank: 4,
                hash_bits: 7, // H = 128 floats (2 blk64 prototypes)
                gamma: 0.35,
                enable_fwht,
            };
            let params = ProceduralWeightParams {
                config: cfg,
                a: det_vec(cfg.kron_terms * cfg.n1 * cfg.k1, 1, 0.3),
                b: det_vec(cfg.kron_terms * cfg.n2 * cfg.k2, 2, 0.3),
                u: det_vec(cfg.n() * cfg.rank, 3, 0.25),
                v: det_vec(cfg.k() * cfg.rank, 4, 0.25),
                theta: det_vec(cfg.hash_table_len(), 5, 0.2),
            };
            let m = 3;
            let x = det_vec(m * cfg.k(), 6, 0.5);
            let dy = det_vec(m * cfg.n(), 7, 0.5);

            // 1. Forward matches X_rot @ W_dense^T
            let y_proc = procedural_gemm_fwd_cpu(&x, m, &params).unwrap();
            let w_dense = params.materialize_dense().unwrap();
            let x_rot = maybe_fwht_rows(&x, m, cfg.k(), enable_fwht);
            let mut max_fwd_diff = 0.0_f32;
            for mi in 0..m {
                for n in 0..cfg.n() {
                    let mut ref_v = 0.0_f64;
                    for k in 0..cfg.k() {
                        ref_v += f64::from(x_rot[mi * cfg.k() + k])
                            * f64::from(w_dense[n * cfg.k() + k]);
                    }
                    max_fwd_diff =
                        max_fwd_diff.max((y_proc[mi * cfg.n() + n] - ref_v as f32).abs());
                }
            }
            assert!(
                max_fwd_diff <= 1e-6,
                "enable_fwht={enable_fwht}: fwd diff {max_fwd_diff} > 1e-6"
            );

            // 2. Analytical backward matches central finite differences on ALL 6 inputs
            let grads = procedural_gemm_bwd_cpu(&x, &dy, m, &params).unwrap();
            let loss_fn = |xx: &[f32], pp: &ProceduralWeightParams| -> f64 {
                let yy = procedural_gemm_fwd_cpu(xx, m, pp).unwrap();
                yy.iter()
                    .zip(dy.iter())
                    .map(|(&yv, &dv)| f64::from(yv) * f64::from(dv))
                    .sum()
            };
            // Forward is multilinear in each factor individually (zero 2nd-order truncation error),
            // so eps = 5e-3 eliminates FP32 subtraction cancellation noise while keeping <= 1e-4 bound!
            let eps = 5e-3_f32;

            let check_vec =
                |name: &str, analytic: &[f32], mut perturb: Box<dyn FnMut(usize, f32) -> f64>| {
                    let mut max_err = 0.0_f64;
                    for (idx, &ga) in analytic.iter().enumerate() {
                        let lp = perturb(idx, eps);
                        let lm = perturb(idx, -eps);
                        let num = (lp - lm) / (2.0 * f64::from(eps));
                        let err = (f64::from(ga) - num).abs() / num.abs().max(1.0);
                        max_err = max_err.max(err);
                    }
                    assert!(
                        max_err <= 1e-4,
                        "enable_fwht={enable_fwht}: {name} finite-diff rel err {max_err} > 1e-4"
                    );
                };

            check_vec(
                "dX",
                &grads.dx,
                Box::new(|idx, d| {
                    let mut xx = x.clone();
                    xx[idx] += d;
                    loss_fn(&xx, &params)
                }),
            );
            check_vec(
                "dA",
                &grads.da,
                Box::new(|idx, d| {
                    let mut pp = params.clone();
                    pp.a[idx] += d;
                    loss_fn(&x, &pp)
                }),
            );
            check_vec(
                "dB",
                &grads.db,
                Box::new(|idx, d| {
                    let mut pp = params.clone();
                    pp.b[idx] += d;
                    loss_fn(&x, &pp)
                }),
            );
            check_vec(
                "dU",
                &grads.du,
                Box::new(|idx, d| {
                    let mut pp = params.clone();
                    pp.u[idx] += d;
                    loss_fn(&x, &pp)
                }),
            );
            check_vec(
                "dV",
                &grads.dv,
                Box::new(|idx, d| {
                    let mut pp = params.clone();
                    pp.v[idx] += d;
                    loss_fn(&x, &pp)
                }),
            );
            check_vec(
                "dTheta",
                &grads.dtheta,
                Box::new(|idx, d| {
                    let mut pp = params.clone();
                    pp.theta[idx] += d;
                    loss_fn(&x, &pp)
                }),
            );
        }
    }
}
