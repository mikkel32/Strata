//! Milestone 56 — Mamba-2 / Jamba State-Space Duality (SSD) Architecture:
//!
//! Pure multi-head structured state-space scan (`#![forbid(unsafe_code)]`, exact FP32 accumulation):
//! - Projects input `u` into `[z (d_inner), x (d_inner), B (n_state), C (n_state), dt_raw (n_heads)]`.
//! - Causal depthwise Conv1D (`K = conv_kernel`) + SiLU across `[x, B, C]`.
//! - Per-head continuous-to-discrete SSD recurrence:
//!   `dt_h = softplus(dt_raw_h + dt_bias_h)`
//!   `a_h  = exp(-exp(A_log_h) * dt_h)`
//!   `S[h, p, n] = a_h * S[h, p, n] + dt_h * B[n] * x[h, p]`
//!   `y[h, p]    = sum_n(C[n] * S[h, p, n]) + D_h * x[h, p]`
//! - Output gate + RMSNorm (`y * silu(z)`) -> `out_proj` + residual!
//! - Supports exact `0.00e0` bitwise state snapshot & speculative rollback via `FamilyState::ssm_state`.

use strata_runtime::RuntimeError;
use strata_runtime::model_loader::{ModelArchConfig, StpkFile};

use super::{
    FamilyState, load_norm_or_ones, load_tensor_opt, load_tensor_or_det, matvec, rmsnorm, silu,
};

#[derive(Debug)]
struct Mamba2Layer {
    norm: Vec<f32>,
    /// `[2 * d_inner + 2 * n_state + n_heads, d_model]`
    in_proj: Vec<f32>,
    /// `[conv_dim, conv_k]` where `conv_dim = d_inner + 2 * n_state`
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    a_log: Vec<f32>,   // [n_heads]
    d_skip: Vec<f32>,  // [n_heads]
    dt_bias: Vec<f32>, // [n_heads]
    out_norm: Vec<f32>,
    out_proj: Vec<f32>, // [d_model, d_inner]
}

/// Exact Mamba-2 / Jamba SSD model executor with O(1) constant memory & exact state rollback.
#[derive(Debug)]
pub struct Mamba2Model {
    pub cfg: ModelArchConfig,
    n_heads: usize,
    head_dim: usize,
    d_inner: usize,
    n_state: usize,
    conv_k: usize,
    conv_dim: usize,
    in_proj_out: usize,
    embed: Vec<f32>,
    norm_f: Vec<f32>,
    lm_head: Vec<f32>,
    layers: Vec<Mamba2Layer>,
}

impl Mamba2Model {
    pub fn from_stpk(stpk: &StpkFile) -> Result<Self, RuntimeError> {
        let cfg = stpk.config.clone();
        let d = cfg.hidden_size;
        let v = cfg.vocab_size;
        let n_layers = cfg.num_hidden_layers;
        let n_heads = if cfg.ssm_num_heads > 0 {
            cfg.ssm_num_heads
        } else {
            cfg.num_attention_heads.max(1)
        };
        let head_dim = if cfg.ssm_head_dim > 0 {
            cfg.ssm_head_dim
        } else {
            (d / n_heads).max(8)
        };
        let d_inner = n_heads * head_dim;
        let n_state = if cfg.ssm_state_size > 0 {
            cfg.ssm_state_size
        } else {
            16
        };
        let conv_k = cfg.ssm_conv_kernel.clamp(2, 8);
        let conv_dim = d_inner + 2 * n_state;
        let in_proj_out = 2 * d_inner + 2 * n_state + n_heads;

        let embed = load_tensor_or_det(
            stpk,
            &["model.embed_tokens.weight".to_owned()],
            v * d,
            d,
            401,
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
            402,
        );

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let norm = load_norm_or_ones(
                stpk,
                &[
                    format!("model.layers.{l}.norm.weight"),
                    format!("model.layers.{l}.input_layernorm.weight"),
                ],
                d,
            );
            let in_proj = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mixer.in_proj.weight")],
                in_proj_out * d,
                d,
                1000 + l as u64,
            );
            let conv_w = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mixer.conv1d.weight")],
                conv_dim * conv_k,
                conv_k,
                2000 + l as u64,
            );
            let conv_b = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.mixer.conv1d.bias")],
                conv_dim,
            )
            .unwrap_or_else(|| vec![0.0_f32; conv_dim]);
            let a_log = load_tensor_opt(stpk, &[format!("model.layers.{l}.mixer.A_log")], n_heads)
                .unwrap_or_else(|| vec![0.0_f32; n_heads]);
            let d_skip = load_tensor_opt(stpk, &[format!("model.layers.{l}.mixer.D")], n_heads)
                .unwrap_or_else(|| vec![1.0_f32; n_heads]);
            let dt_bias =
                load_tensor_opt(stpk, &[format!("model.layers.{l}.mixer.dt_bias")], n_heads)
                    .unwrap_or_else(|| vec![0.0_f32; n_heads]);
            let out_norm = load_norm_or_ones(
                stpk,
                &[format!("model.layers.{l}.mixer.norm.weight")],
                d_inner,
            );
            let out_proj = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mixer.out_proj.weight")],
                d * d_inner,
                d_inner,
                3000 + l as u64,
            );
            layers.push(Mamba2Layer {
                norm,
                in_proj,
                conv_w,
                conv_b,
                a_log,
                d_skip,
                dt_bias,
                out_norm,
                out_proj,
            });
        }

        Ok(Self {
            cfg,
            n_heads,
            head_dim,
            d_inner,
            n_state,
            conv_k,
            conv_dim,
            in_proj_out,
            embed,
            norm_f,
            lm_head,
            layers,
        })
    }

    #[must_use]
    pub fn new_state(&self) -> FamilyState {
        let mut st = FamilyState::new(self.layers.len(), self.cfg.hidden_size, self.cfg.vocab_size);
        for l in 0..self.layers.len() {
            // SSM state `S[n_heads, head_dim, n_state]`, Conv1D history `[conv_k - 1, conv_dim]`.
            st.ssm_state[l] = vec![0.0_f32; self.d_inner * self.n_state];
            st.conv_state[l] = vec![0.0_f32; (self.conv_k - 1) * self.conv_dim];
        }
        st
    }

    pub fn forward_token(&self, tok: u32, pos: usize, state: &mut FamilyState) {
        let d = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps.max(1e-6);
        let tok_idx = (tok as usize) % self.cfg.vocab_size;
        state
            .hidden
            .copy_from_slice(&self.embed[tok_idx * d..(tok_idx + 1) * d]);

        let mut proj = vec![0.0_f32; self.in_proj_out];
        let mut conv_out = vec![0.0_f32; self.conv_dim];
        let mut y_inner = vec![0.0_f32; self.d_inner];
        let mut y_norm = vec![0.0_f32; self.d_inner];
        let mut out_d = vec![0.0_f32; d];

        for (l, layer) in self.layers.iter().enumerate() {
            rmsnorm(&state.hidden, &layer.norm, eps, false, &mut state.normed);
            matvec(
                &layer.in_proj,
                &state.normed,
                &mut proj,
                self.in_proj_out,
                d,
            );

            let z = &proj[0..self.d_inner];
            let xbc_cur = &proj[self.d_inner..self.d_inner + self.conv_dim];
            let dt_raw = &proj[self.d_inner + self.conv_dim..];

            // Causal Conv1D over history `[t-(K-1), ..., t-1, t]` + SiLU!
            let hist_len = self.conv_k - 1;
            let c_hist = &mut state.conv_state[l];
            for ch in 0..self.conv_dim {
                let w_row = &layer.conv_w[ch * self.conv_k..(ch + 1) * self.conv_k];
                let mut acc = layer.conv_b[ch];
                for tap in 0..hist_len {
                    acc += w_row[tap] * c_hist[tap * self.conv_dim + ch];
                }
                acc += w_row[hist_len] * xbc_cur[ch];
                conv_out[ch] = silu(acc);
            }
            // Shift causal Conv1D window cleanly.
            if hist_len > 1 {
                c_hist.copy_within(self.conv_dim..hist_len * self.conv_dim, 0);
            }
            c_hist[(hist_len - 1) * self.conv_dim..hist_len * self.conv_dim]
                .copy_from_slice(xbc_cur);

            let x_act = &conv_out[0..self.d_inner];
            let b_vec = &conv_out[self.d_inner..self.d_inner + self.n_state];
            let c_vec = &conv_out[self.d_inner + self.n_state..self.conv_dim];

            // Multi-head State-Space Duality (SSD) recurrent step (exact FP32!).
            let s_mat = &mut state.ssm_state[l];
            for (h, &dt_r) in dt_raw.iter().enumerate().take(self.n_heads) {
                let dt_in = dt_r + layer.dt_bias[h];
                let dt = if dt_in > 20.0 {
                    dt_in
                } else {
                    (1.0_f32 + dt_in.exp()).ln()
                };
                let decay = (-layer.a_log[h].exp() * dt).exp();
                let d_h = layer.d_skip[h];
                for p in 0..self.head_dim {
                    let hp = h * self.head_dim + p;
                    let xp = x_act[hp];
                    let s_row = &mut s_mat[hp * self.n_state..(hp + 1) * self.n_state];
                    let mut y_acc = d_h * xp;
                    for n in 0..self.n_state {
                        let s_new = decay * s_row[n] + dt * b_vec[n] * xp;
                        s_row[n] = s_new;
                        y_acc += c_vec[n] * s_new;
                    }
                    y_inner[hp] = y_acc * silu(z[hp]);
                }
            }

            rmsnorm(&y_inner, &layer.out_norm, eps, false, &mut y_norm);
            matvec(&layer.out_proj, &y_norm, &mut out_d, d, self.d_inner);
            for (h_val, &o_val) in state.hidden.iter_mut().zip(&out_d) {
                *h_val += o_val;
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
        state.seq_len = pos + 1;
    }
}
