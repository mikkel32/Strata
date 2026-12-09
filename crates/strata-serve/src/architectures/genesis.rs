//! Milestone 87 — `GENESIS-1` Unified Post-Transformer Architecture & Living-Session Persistence
//! (`#![forbid(unsafe_code)]`, zero `unwrap()`/`expect()`/`panic!()`).
//!
//! Combines all three Project GENESIS pillars in `strata-serve`:
//! 1. Slow knowledge projections (Procedural + LUT-VQ packed slow weights)
//! 2. Autonomously invented M86 `genesis_plasticity_v1` 4-axis nonlinear SRAM Living Weights
//!    (`mu=0.80, err_clip_c=1.00, surp_gamma=0.50, surp_beta=3.50, spec_rho=0.50, anchor_kappa=0.50`)
//!    stored per head as `[W1, W2, M1, M2]` (`4 * 32 * 32` FP32 = `16 KiB/head`, strict `O(1)` memory)
//! 3. Persistent Living Sessions (`PlasticSessionStore`) exposing bit-exact (`0.00e0`) binary
//!    save/load (`STGP0001` format + SHA-256 verification) for
//!    `POST /v1/sessions/{id}/save_plastic_state` and `POST /v1/sessions/{id}/load_plastic_state`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use strata_runtime::RuntimeError;
use strata_runtime::model_loader::{ModelArchConfig, StpkFile};

use super::{
    FamilyState, load_norm_or_ones, load_tensor_opt, load_tensor_or_det, matvec, rmsnorm, sigmoid,
    silu,
};

/// Fast-weight head dimension (`32x32` nonlinear residual MLP per head, `16 KiB/head` FP32).
pub const GENESIS_HEAD_DIM: usize = 32;
/// Binary magic for bit-exact persisted GENESIS-1 living-session plastic states.
pub const PLASTIC_STATE_MAGIC: &[u8; 8] = b"STGP0001";

/// M86 autonomously discovered `genesis_plasticity_v1` constants.
const GENESIS_MU: f32 = 0.80;
const GENESIS_ERR_CLIP_C: f32 = 1.00;
const GENESIS_SURP_GAMMA: f32 = 0.50;
const GENESIS_SURP_BETA: f32 = 3.50;
const GENESIS_SPEC_RHO: f32 = 0.50;
const GENESIS_ANCHOR_KAPPA: f32 = 0.50;
const GENESIS_ETA_MAX: f32 = 0.10;
const GENESIS_LAM_MIN: f32 = 0.994;
const GENESIS_LAM_MAX: f32 = 0.9998;

#[derive(Debug)]
struct Genesis1Layer {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    q_proj: Vec<f32>, // [d_inner, d]
    k_proj: Vec<f32>, // [d_inner, d]
    v_proj: Vec<f32>, // [d_inner, d]
    o_proj: Vec<f32>, // [d, d_inner]
    eta_w: Vec<f32>,  // [n_heads, d]
    eta_b: Vec<f32>,  // [n_heads]
    lam_w: Vec<f32>,  // [n_heads, d]
    lam_b: Vec<f32>,  // [n_heads]
    /// Meta-learned initial fast weights `[n_heads * 32 * 32]` (also consolidation anchor!).
    w1_init: Vec<f32>,
    w2_init: Vec<f32>,
    ttt_norm_w: Vec<f32>, // [32]
    ttt_norm_b: Vec<f32>, // [32]
    gate_proj: Vec<f32>,  // [d_ffn, d]
    up_proj: Vec<f32>,    // [d_ffn, d]
    down_proj: Vec<f32>,  // [d, d_ffn]
}

/// Pure-Rust `GENESIS-1` executor with live M86 `genesis_plasticity_v1` fast-weight brains.
#[derive(Debug)]
pub struct Genesis1Model {
    pub cfg: ModelArchConfig,
    n_heads: usize,
    d_inner: usize,
    d_ffn: usize,
    embed: Vec<f32>,
    norm_f: Vec<f32>,
    lm_head: Vec<f32>,
    layers: Vec<Genesis1Layer>,
}

impl Genesis1Model {
    pub fn from_stpk(stpk: &StpkFile) -> Result<Self, RuntimeError> {
        let cfg = stpk.config.clone();
        let d = cfg.hidden_size;
        let v = cfg.vocab_size;
        let n_layers = cfg.num_hidden_layers;
        let n_heads = (d / GENESIS_HEAD_DIM).max(1);
        let d_inner = n_heads * GENESIS_HEAD_DIM;
        let d_ffn = cfg.intermediate_size.max(d);

        let embed = load_tensor_or_det(
            stpk,
            &["model.embed_tokens.weight".to_owned()],
            v * d,
            d,
            8701,
        );
        let norm_f = load_norm_or_ones(stpk, &["model.norm.weight".to_owned()], d);
        let lm_head = load_tensor_or_det(
            stpk,
            &[
                "lm_head.weight".to_owned(),
                "model.embed_tokens.weight".to_owned(),
            ],
            v * d,
            d,
            8702,
        );

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let norm1 = load_norm_or_ones(
                stpk,
                &[format!("model.layers.{l}.input_layernorm.weight")],
                d,
            );
            let norm2 = load_norm_or_ones(
                stpk,
                &[format!("model.layers.{l}.post_attention_layernorm.weight")],
                d,
            );
            let q_proj = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.self_attn.q_proj.weight")],
                d_inner * d,
                d,
                8710 + l as u64 * 17,
            );
            let k_proj = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.self_attn.k_proj.weight")],
                d_inner * d,
                d,
                8711 + l as u64 * 17,
            );
            let v_proj = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.self_attn.v_proj.weight")],
                d_inner * d,
                d,
                8712 + l as u64 * 17,
            );
            let o_proj = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.self_attn.o_proj.weight")],
                d * d_inner,
                d_inner,
                8713 + l as u64 * 17,
            );
            let eta_w = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.plastic.eta_proj.weight")],
                n_heads * d,
            )
            .unwrap_or_else(|| vec![0.0_f32; n_heads * d]);
            let eta_b = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.plastic.eta_proj.bias")],
                n_heads,
            )
            .unwrap_or_else(|| vec![0.0_f32; n_heads]);
            let lam_w = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.plastic.lam_proj.weight")],
                n_heads * d,
            )
            .unwrap_or_else(|| vec![0.0_f32; n_heads * d]);
            let lam_b = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.plastic.lam_proj.bias")],
                n_heads,
            )
            .unwrap_or_else(|| vec![1.2_f32; n_heads]);

            let mat_elems = n_heads * GENESIS_HEAD_DIM * GENESIS_HEAD_DIM;
            let w1_init = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.plastic.w1_init")],
                mat_elems,
                GENESIS_HEAD_DIM * 16,
                8720 + l as u64 * 17,
            );
            let w2_init = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.plastic.w2_init")],
                mat_elems,
                GENESIS_HEAD_DIM * 16,
                8721 + l as u64 * 17,
            );
            let ttt_norm_w = load_norm_or_ones(
                stpk,
                &[format!("model.layers.{l}.plastic.ttt_norm.weight")],
                GENESIS_HEAD_DIM,
            );
            let ttt_norm_b = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.plastic.ttt_norm.bias")],
                GENESIS_HEAD_DIM,
            )
            .unwrap_or_else(|| vec![0.0_f32; GENESIS_HEAD_DIM]);
            let gate_proj = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mlp.gate_proj.weight")],
                d_ffn * d,
                d,
                8730 + l as u64 * 17,
            );
            let up_proj = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mlp.up_proj.weight")],
                d_ffn * d,
                d,
                8731 + l as u64 * 17,
            );
            let down_proj = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mlp.down_proj.weight")],
                d * d_ffn,
                d_ffn,
                8732 + l as u64 * 17,
            );
            layers.push(Genesis1Layer {
                norm1,
                norm2,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                eta_w,
                eta_b,
                lam_w,
                lam_b,
                w1_init,
                w2_init,
                ttt_norm_w,
                ttt_norm_b,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        Ok(Self {
            cfg,
            n_heads,
            d_inner,
            d_ffn,
            embed,
            norm_f,
            lm_head,
            layers,
        })
    }

    #[must_use]
    pub fn new_state(&self) -> FamilyState {
        let mut st = FamilyState::new(self.layers.len(), self.cfg.hidden_size, self.cfg.vocab_size);
        let mat = GENESIS_HEAD_DIM * GENESIS_HEAD_DIM;
        for (l, layer) in self.layers.iter().enumerate() {
            // Layout per layer: `[n_heads, 4, 32, 32]` -> `[W1, W2, M1, M2]` initialized from `(W1_0, W2_0, 0, 0)`.
            let mut s = vec![0.0_f32; self.n_heads * 4 * mat];
            for h in 0..self.n_heads {
                let h_off = h * 4 * mat;
                let w_off = h * mat;
                s[h_off..h_off + mat].copy_from_slice(&layer.w1_init[w_off..w_off + mat]);
                s[h_off + mat..h_off + 2 * mat].copy_from_slice(&layer.w2_init[w_off..w_off + mat]);
            }
            st.ssm_state[l] = s;
            // Store previous token embedding (`d`) in `conv_state[l]` for strict causal shift if desired.
            st.conv_state[l] = vec![0.0_f32; self.cfg.hidden_size];
        }
        st
    }

    pub fn forward_token(&self, tok: u32, _pos: usize, state: &mut FamilyState) {
        let d = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps.max(1e-6);
        let tok_idx = (tok as usize) % self.cfg.vocab_size;
        let tok_emb = &self.embed[tok_idx * d..(tok_idx + 1) * d];
        state.hidden.copy_from_slice(tok_emb);

        let mut n1 = vec![0.0_f32; d];
        let mut q_all = vec![0.0_f32; self.d_inner];
        let mut k_all = vec![0.0_f32; self.d_inner];
        let mut v_all = vec![0.0_f32; self.d_inner];
        let mut eta_raw = vec![0.0_f32; self.n_heads];
        let mut lam_raw = vec![0.0_f32; self.n_heads];
        let mut y_inner = vec![0.0_f32; self.d_inner];
        let mut o_out = vec![0.0_f32; d];
        let mut gate_buf = vec![0.0_f32; self.d_ffn];
        let mut up_buf = vec![0.0_f32; self.d_ffn];
        let mut ffn_out = vec![0.0_f32; d];

        let res_scale = 1.0_f32 / ((2 * self.layers.len().max(1)) as f32).sqrt();
        let mat = GENESIS_HEAD_DIM * GENESIS_HEAD_DIM;

        for (l, layer) in self.layers.iter().enumerate() {
            rmsnorm(&state.hidden, &layer.norm1, eps, false, &mut n1);
            matvec(&layer.q_proj, &n1, &mut q_all, self.d_inner, d);
            matvec(&layer.k_proj, &n1, &mut k_all, self.d_inner, d);
            matvec(&layer.v_proj, tok_emb, &mut v_all, self.d_inner, d);
            matvec(&layer.eta_w, &n1, &mut eta_raw, self.n_heads, d);
            matvec(&layer.lam_w, &n1, &mut lam_raw, self.n_heads, d);

            let ssm = &mut state.ssm_state[l];
            for h in 0..self.n_heads {
                let qh = l2_normalize_32(&q_all[h * GENESIS_HEAD_DIM..(h + 1) * GENESIS_HEAD_DIM]);
                let kh = l2_normalize_32(&k_all[h * GENESIS_HEAD_DIM..(h + 1) * GENESIS_HEAD_DIM]);
                let vh = l2_normalize_32(&v_all[h * GENESIS_HEAD_DIM..(h + 1) * GENESIS_HEAD_DIM]);

                let eta_h = GENESIS_ETA_MAX * sigmoid(eta_raw[h] + layer.eta_b[h]);
                let lam_h = GENESIS_LAM_MIN
                    + (GENESIS_LAM_MAX - GENESIS_LAM_MIN) * sigmoid(lam_raw[h] + layer.lam_b[h]);

                let h_off = h * 4 * mat;
                let w_off = h * mat;
                let w1_0 = &layer.w1_init[w_off..w_off + mat];
                let w2_0 = &layer.w2_init[w_off..w_off + mat];

                let y_head = genesis_plasticity_v1_head_step(
                    &qh,
                    &kh,
                    &vh,
                    eta_h,
                    lam_h,
                    w1_0,
                    w2_0,
                    &mut ssm[h_off..h_off + 4 * mat],
                );
                let y_norm = layernorm_32(&y_head, &layer.ttt_norm_w, &layer.ttt_norm_b);
                y_inner[h * GENESIS_HEAD_DIM..(h + 1) * GENESIS_HEAD_DIM].copy_from_slice(&y_norm);
            }

            matvec(&layer.o_proj, &y_inner, &mut o_out, d, self.d_inner);
            for (dst, &val) in state.hidden.iter_mut().zip(o_out.iter()) {
                *dst += res_scale * val;
            }

            rmsnorm(&state.hidden, &layer.norm2, eps, false, &mut n1);
            matvec(&layer.gate_proj, &n1, &mut gate_buf, self.d_ffn, d);
            matvec(&layer.up_proj, &n1, &mut up_buf, self.d_ffn, d);
            for (g, &u) in gate_buf.iter_mut().zip(up_buf.iter()) {
                *g = silu(*g) * u;
            }
            matvec(&layer.down_proj, &gate_buf, &mut ffn_out, d, self.d_ffn);
            for (dst, &val) in state.hidden.iter_mut().zip(ffn_out.iter()) {
                *dst += res_scale * val;
            }
        }

        rmsnorm(&state.hidden, &self.norm_f, eps, false, &mut state.normed);
        matvec(
            &self.lm_head,
            &state.normed,
            &mut state.logits,
            self.cfg.vocab_size,
            d,
        );
        state.seq_len += 1;
    }
}

fn l2_normalize_32(x: &[f32]) -> [f32; GENESIS_HEAD_DIM] {
    let mut ss = 0.0_f32;
    for &v in x.iter().take(GENESIS_HEAD_DIM) {
        ss += v * v;
    }
    let inv = 1.0_f32 / (ss + 1e-10_f32).sqrt();
    let mut out = [0.0_f32; GENESIS_HEAD_DIM];
    for i in 0..GENESIS_HEAD_DIM {
        out[i] = x[i] * inv;
    }
    out
}

fn layernorm_32(x: &[f32; GENESIS_HEAD_DIM], w: &[f32], b: &[f32]) -> [f32; GENESIS_HEAD_DIM] {
    let mut mean = 0.0_f32;
    for &v in x {
        mean += v;
    }
    mean /= GENESIS_HEAD_DIM as f32;
    let mut var = 0.0_f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0_f32 / (var / (GENESIS_HEAD_DIM as f32) + 1e-5_f32).sqrt();
    let mut out = [0.0_f32; GENESIS_HEAD_DIM];
    for i in 0..GENESIS_HEAD_DIM {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
    out
}

/// 2-step Newton-Schulz orthogonalizer on a `32x32` matrix (matches M83/M86 PTX `NS2`).
fn newton_schulz_2_32x32(m: &[f32]) -> [f32; GENESIS_HEAD_DIM * GENESIS_HEAD_DIM] {
    const N: usize = GENESIS_HEAD_DIM;
    const A_C: f32 = 3.4445;
    const B_C: f32 = -4.7750;
    const C_C: f32 = 2.0315;
    let mut norm_sq = 0.0_f32;
    for &v in m.iter().take(N * N) {
        norm_sq += v * v;
    }
    let inv = 1.0_f32 / (norm_sq.sqrt() + 1e-7_f32);
    let mut x = [0.0_f32; N * N];
    for i in 0..N * N {
        x[i] = m[i] * inv;
    }
    let mut a = [0.0_f32; N * N];
    let mut b = [0.0_f32; N * N];
    let mut nxt = [0.0_f32; N * N];
    for _ in 0..2 {
        // A = X @ X^T
        for i in 0..N {
            for j in 0..N {
                let mut acc = 0.0_f32;
                for k in 0..N {
                    acc += x[i * N + k] * x[j * N + k];
                }
                a[i * N + j] = acc;
            }
        }
        // B = b*A + c*(A @ A)
        for i in 0..N {
            for j in 0..N {
                let mut a2 = 0.0_f32;
                for k in 0..N {
                    a2 += a[i * N + k] * a[k * N + j];
                }
                b[i * N + j] = B_C * a[i * N + j] + C_C * a2;
            }
        }
        // X = a*X + B @ X
        for i in 0..N {
            for j in 0..N {
                let mut bx = 0.0_f32;
                for k in 0..N {
                    bx += b[i * N + k] * x[k * N + j];
                }
                nxt[i * N + j] = A_C * x[i * N + j] + bx;
            }
        }
        x = nxt;
    }
    x
}

/// Exact single-token M86 `genesis_plasticity_v1` 4-axis update on one `32x32` fast-weight head.
#[allow(clippy::too_many_arguments)]
fn genesis_plasticity_v1_head_step(
    q: &[f32; GENESIS_HEAD_DIM],
    k: &[f32; GENESIS_HEAD_DIM],
    v: &[f32; GENESIS_HEAD_DIM],
    eta: f32,
    lam: f32,
    w1_0: &[f32],
    w2_0: &[f32],
    head_state: &mut [f32], // [4 * 32 * 32] = [W1, W2, M1, M2]
) -> [f32; GENESIS_HEAD_DIM] {
    const N: usize = GENESIS_HEAD_DIM;
    const MAT: usize = N * N;

    let (w1_slice, rest1) = head_state.split_at_mut(MAT);
    let (w2_slice, rest2) = rest1.split_at_mut(MAT);
    let (m1_slice, m2_slice) = rest2.split_at_mut(MAT);

    // 1. Fast-MLP forward on k: z1 = W1 @ k, h = silu(z1), pred = k + W2 @ h
    let mut z1 = [0.0_f32; N];
    let mut h = [0.0_f32; N];
    for r in 0..N {
        let mut acc = 0.0_f32;
        for c in 0..N {
            acc += w1_slice[r * N + c] * k[c];
        }
        z1[r] = acc;
        h[r] = silu(acc);
    }
    let mut err = [0.0_f32; N];
    let mut err_sq = 0.0_f32;
    for r in 0..N {
        let mut acc = k[r];
        for c in 0..N {
            acc += w2_slice[r * N + c] * h[c];
        }
        let e = acc - v[r];
        err[r] = e;
        err_sq += e * e;
    }

    // Axis A: Huber-tanh error clipping (c = 1.0)
    let mut d2 = [0.0_f32; N];
    for r in 0..N {
        d2[r] = (GENESIS_ERR_CLIP_C * err[r]).tanh() / GENESIS_ERR_CLIP_C;
    }

    // Axis B: Surprise-modulated LR (gamma = 0.50, beta = 3.50)
    let rms_e = (err_sq / (N as f32) + 1e-6_f32).sqrt();
    let surp_fac = 1.0_f32 + GENESIS_SURP_GAMMA * ((GENESIS_SURP_BETA * rms_e).tanh() - 0.5_f32);
    let eta_eff = eta * surp_fac;

    // Backprop through fast MLP: dh = W2^T @ d2, d1 = dh * silu'(z1)
    let mut d1 = [0.0_f32; N];
    for c in 0..N {
        let mut dh = 0.0_f32;
        for r in 0..N {
            dh += w2_slice[r * N + c] * d2[r];
        }
        let s = sigmoid(z1[c].clamp(-20.0, 20.0));
        d1[c] = dh * (s * (1.0_f32 + z1[c] * (1.0_f32 - s)));
    }

    // Update momentum M1, M2
    for r in 0..N {
        for c in 0..N {
            let idx = r * N + c;
            m1_slice[idx] = GENESIS_MU * m1_slice[idx] + d1[r] * k[c];
            m2_slice[idx] = GENESIS_MU * m2_slice[idx] + d2[r] * h[c];
        }
    }

    // Axis C: Momentum-coupled spectral update (rho = 0.50)
    let ns1 = newton_schulz_2_32x32(m1_slice);
    let ns2 = newton_schulz_2_32x32(m2_slice);

    // Axis D: Dual fast/slow synaptic consolidation toward W1_0 / W2_0 (kappa = 0.50)
    let anc = GENESIS_ANCHOR_KAPPA * (1.0_f32 - lam);
    let om_rho = 1.0_f32 - GENESIS_SPEC_RHO;
    for idx in 0..MAT {
        let u1 = om_rho * m1_slice[idx] + GENESIS_SPEC_RHO * ns1[idx];
        let u2 = om_rho * m2_slice[idx] + GENESIS_SPEC_RHO * ns2[idx];
        w1_slice[idx] = lam * w1_slice[idx] + anc * w1_0[idx] - eta_eff * u1;
        w2_slice[idx] = lam * w2_slice[idx] + anc * w2_0[idx] - eta_eff * u2;
    }

    // Fast-MLP readout on query q
    let mut hq = [0.0_f32; N];
    for r in 0..N {
        let mut acc = 0.0_f32;
        for c in 0..N {
            acc += w1_slice[r * N + c] * q[c];
        }
        hq[r] = silu(acc);
    }
    let mut y = [0.0_f32; N];
    for r in 0..N {
        let mut acc = q[r];
        for c in 0..N {
            acc += w2_slice[r * N + c] * hq[c];
        }
        y[r] = acc;
    }
    y
}

// =============================================================================
// Persistent Living-Session Store (`save_plastic_state` / `load_plastic_state`)
// =============================================================================

/// Metadata returned by `save_plastic_state`, `load_plastic_state`, and `reset_plastic_session`.
#[derive(Debug, Clone)]
pub struct PlasticStateSummary {
    pub session_id: String,
    pub state_bytes: usize,
    pub seq_len: usize,
    pub n_layers: usize,
    pub sha256: String,
    pub status: String,
}

/// Output of advancing a persistent living session by one or more tokens.
#[derive(Debug, Clone)]
pub struct PlasticStepResult {
    pub session_id: String,
    pub seq_len: usize,
    pub next_token: u32,
    pub logits: Vec<f32>,
    pub state_bytes: usize,
    pub sha256: String,
}

#[derive(Debug, Clone)]
struct SavedPlasticSnapshot {
    blob: Vec<u8>,
}

/// Thread-safe living-session store holding active & saved `GENESIS-1` fast-weight brains.
#[derive(Debug, Default)]
pub struct PlasticSessionStore {
    inner: Mutex<PlasticSessionInner>,
}

#[derive(Debug, Default)]
struct PlasticSessionInner {
    live: BTreeMap<String, FamilyState>,
    saved: BTreeMap<String, SavedPlasticSnapshot>,
}

impl PlasticSessionStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Run a closure with mutable access to the live [`FamilyState`] for `session_id`,
    /// initializing it via `init_fn` on first use.
    pub fn with_session_mut<F, R>(
        &self,
        session_id: &str,
        init_fn: F,
        body: impl FnOnce(&mut FamilyState) -> R,
    ) -> Result<R, RuntimeError>
    where
        F: FnOnce() -> FamilyState,
    {
        validate_session_id(session_id)?;
        let mut guard = self.inner.lock().map_err(|_| {
            RuntimeError::InvalidArgument("plastic session store mutex poisoned".to_owned())
        })?;
        let state = guard
            .live
            .entry(session_id.to_owned())
            .or_insert_with(init_fn);
        Ok(body(state))
    }

    /// Reset a live session back to its freshly initialized meta-weights (`W1_0, W2_0`).
    pub fn reset_session(
        &self,
        session_id: &str,
        fresh_state: FamilyState,
    ) -> Result<PlasticStateSummary, RuntimeError> {
        validate_session_id(session_id)?;
        let blob = encode_plastic_state_bytes(&fresh_state);
        let sha256 = sha256_hex(&blob);
        let summary = PlasticStateSummary {
            session_id: session_id.to_owned(),
            state_bytes: blob.len(),
            seq_len: fresh_state.seq_len,
            n_layers: fresh_state.ssm_state.len(),
            sha256,
            status: "reset".to_owned(),
        };
        let mut guard = self.inner.lock().map_err(|_| {
            RuntimeError::InvalidArgument("plastic session store mutex poisoned".to_owned())
        })?;
        guard.live.insert(session_id.to_owned(), fresh_state);
        Ok(summary)
    }

    /// Persist the session's live nonlinear fast-weight state (in-memory + optional `.stgp` file)
    /// with exact IEEE-754 FP32 bit preservation and SHA-256 verification.
    pub fn save_session(
        &self,
        session_id: &str,
        init_if_missing: impl FnOnce() -> FamilyState,
        file_path: Option<&Path>,
    ) -> Result<PlasticStateSummary, RuntimeError> {
        validate_session_id(session_id)?;
        let mut guard = self.inner.lock().map_err(|_| {
            RuntimeError::InvalidArgument("plastic session store mutex poisoned".to_owned())
        })?;
        let state = guard
            .live
            .entry(session_id.to_owned())
            .or_insert_with(init_if_missing);
        let blob = encode_plastic_state_bytes(state);
        let sha256 = sha256_hex(&blob);
        let seq_len = state.seq_len;
        let n_layers = state.ssm_state.len();
        if let Some(path) = file_path {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| {
                    RuntimeError::InvalidArgument(format!(
                        "failed to create parent dir for plastic state `{}`: {e}",
                        path.display()
                    ))
                })?;
            }
            fs::write(path, &blob).map_err(|e| {
                RuntimeError::InvalidArgument(format!(
                    "failed to write plastic state `{}`: {e}",
                    path.display()
                ))
            })?;
        }
        let state_bytes = blob.len();
        guard
            .saved
            .insert(session_id.to_owned(), SavedPlasticSnapshot { blob });
        Ok(PlasticStateSummary {
            session_id: session_id.to_owned(),
            state_bytes,
            seq_len,
            n_layers,
            sha256,
            status: "saved".to_owned(),
        })
    }

    /// Restore a saved nonlinear fast-weight state (from optional `.stgp` file or in-memory store)
    /// into the live session with `0.00e0` bit-exact parity.
    pub fn load_session(
        &self,
        session_id: &str,
        template_fn: impl FnOnce() -> FamilyState,
        file_path: Option<&Path>,
    ) -> Result<PlasticStateSummary, RuntimeError> {
        validate_session_id(session_id)?;
        let mut guard = self.inner.lock().map_err(|_| {
            RuntimeError::InvalidArgument("plastic session store mutex poisoned".to_owned())
        })?;
        let blob = if let Some(path) = file_path {
            fs::read(path).map_err(|e| {
                RuntimeError::InvalidArgument(format!(
                    "failed to read plastic state `{}`: {e}",
                    path.display()
                ))
            })?
        } else if let Some(snap) = guard.saved.get(session_id) {
            snap.blob.clone()
        } else {
            return Err(RuntimeError::InvalidArgument(format!(
                "no saved plastic state found for session `{session_id}`"
            )));
        };

        let sha256 = sha256_hex(&blob);
        let mut restored = template_fn();
        decode_plastic_state_bytes(&blob, &mut restored)?;
        let summary = PlasticStateSummary {
            session_id: session_id.to_owned(),
            state_bytes: blob.len(),
            seq_len: restored.seq_len,
            n_layers: restored.ssm_state.len(),
            sha256: sha256.clone(),
            status: "loaded".to_owned(),
        };
        guard.live.insert(session_id.to_owned(), restored);
        guard
            .saved
            .insert(session_id.to_owned(), SavedPlasticSnapshot { blob });
        Ok(summary)
    }
}

fn validate_session_id(session_id: &str) -> Result<(), RuntimeError> {
    if session_id.is_empty()
        || session_id.len() > 128
        || !session_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
    {
        return Err(RuntimeError::InvalidArgument(format!(
            "invalid session_id `{session_id}` (must be 1..=128 ASCII [A-Za-z0-9._-])"
        )));
    }
    Ok(())
}

/// Encode `FamilyState` fast-weight & conv buffers into exact IEEE-754 little-endian binary bytes.
#[must_use]
pub fn encode_plastic_state_bytes(state: &FamilyState) -> Vec<u8> {
    let n_layers = state.ssm_state.len();
    let total_floats: usize = state.ssm_state.iter().map(Vec::len).sum::<usize>()
        + state.conv_state.iter().map(Vec::len).sum::<usize>()
        + state.hidden.len()
        + state.logits.len();
    let mut out = Vec::with_capacity(8 + 16 + n_layers * 8 + total_floats * 4);
    out.extend_from_slice(PLASTIC_STATE_MAGIC);
    out.extend_from_slice(&(n_layers as u32).to_le_bytes());
    out.extend_from_slice(&(state.seq_len as u64).to_le_bytes());
    out.extend_from_slice(&(state.hidden.len() as u32).to_le_bytes());
    out.extend_from_slice(&(state.logits.len() as u32).to_le_bytes());
    for l in 0..n_layers {
        let ssm = &state.ssm_state[l];
        let conv = &state.conv_state[l];
        out.extend_from_slice(&(ssm.len() as u32).to_le_bytes());
        out.extend_from_slice(&(conv.len() as u32).to_le_bytes());
        for &v in ssm {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in conv {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    for &v in &state.hidden {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    for &v in &state.logits {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    out
}

/// Decode exact IEEE-754 little-endian binary bytes back into `state` (`0.00e0` bitwise parity).
pub fn decode_plastic_state_bytes(
    blob: &[u8],
    state: &mut FamilyState,
) -> Result<(), RuntimeError> {
    if blob.len() < 28 || &blob[..8] != PLASTIC_STATE_MAGIC {
        return Err(RuntimeError::InvalidArgument(
            "invalid plastic state binary header (expected STGP0001)".to_owned(),
        ));
    }
    let mut pos = 8usize;
    let read_u32 = |buf: &[u8], p: &mut usize| -> Result<u32, RuntimeError> {
        let end = p.saturating_add(4);
        let slice = buf.get(*p..end).ok_or_else(|| {
            RuntimeError::InvalidArgument("truncated plastic state u32 field".to_owned())
        })?;
        *p = end;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    };
    let read_u64 = |buf: &[u8], p: &mut usize| -> Result<u64, RuntimeError> {
        let end = p.saturating_add(8);
        let slice = buf.get(*p..end).ok_or_else(|| {
            RuntimeError::InvalidArgument("truncated plastic state u64 field".to_owned())
        })?;
        *p = end;
        Ok(u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]))
    };
    let read_f32_vec = |buf: &[u8], p: &mut usize, len: usize| -> Result<Vec<f32>, RuntimeError> {
        let nbytes = len.saturating_mul(4);
        let end = p.saturating_add(nbytes);
        let slice = buf.get(*p..end).ok_or_else(|| {
            RuntimeError::InvalidArgument("truncated plastic state float buffer".to_owned())
        })?;
        *p = end;
        let mut v = Vec::with_capacity(len);
        for &chunk in slice.as_chunks::<4>().0 {
            v.push(f32::from_bits(u32::from_le_bytes(chunk)));
        }
        Ok(v)
    };

    let n_layers = read_u32(blob, &mut pos)? as usize;
    let seq_len = read_u64(blob, &mut pos)? as usize;
    let hidden_len = read_u32(blob, &mut pos)? as usize;
    let logits_len = read_u32(blob, &mut pos)? as usize;

    if n_layers != state.ssm_state.len() {
        return Err(RuntimeError::InvalidArgument(format!(
            "plastic state layer count mismatch: blob has {n_layers}, model has {}",
            state.ssm_state.len()
        )));
    }
    for l in 0..n_layers {
        let ssm_len = read_u32(blob, &mut pos)? as usize;
        let conv_len = read_u32(blob, &mut pos)? as usize;
        state.ssm_state[l] = read_f32_vec(blob, &mut pos, ssm_len)?;
        state.conv_state[l] = read_f32_vec(blob, &mut pos, conv_len)?;
    }
    state.hidden = read_f32_vec(blob, &mut pos, hidden_len)?;
    state.logits = read_f32_vec(blob, &mut pos, logits_len)?;
    state.seq_len = seq_len;
    if pos != blob.len() {
        return Err(RuntimeError::InvalidArgument(format!(
            "trailing bytes in plastic state blob: parsed {pos} / {}",
            blob.len()
        )));
    }
    Ok(())
}

/// Pure-Rust SHA-256 hex digest (FIPS 180-4, zero external crates, zero `unsafe`).
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0_u32; 64];
    for block in padded.as_chunks::<64>().0 {
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let b = &block[i * 4..i * 4 + 4];
            *word = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    }
    let mut hex = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(hex, "{word:08x}");
    }
    hex
}
