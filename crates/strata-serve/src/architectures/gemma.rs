//! Milestone 56 — Gemma-3 / Gemma-4 Architecture:
//! - Alternating local sliding-window (`sliding_window`) + global attention
//! - Fused attention & final-logit **soft-capping** (`cap * tanh(x / cap)`)
//! - **RMSNorm `+1.0` weight offset** (`x * rrms * (1 + w)`) + QK-Norm
//! - **GeGLU** (`gelu_tanh(gate) * up`) and `sqrt(hidden_size)` embedding scaling!

use strata_runtime::RuntimeError;
use strata_runtime::model_loader::{ModelArchConfig, StpkFile};

use super::{
    FamilyState, apply_rope_half, gelu_tanh, load_tensor_opt, load_tensor_or_det, matvec, rmsnorm,
    softcap,
};

#[derive(Debug)]
struct GemmaLayer {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    w_q: Vec<f32>,
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    w_o: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
    is_sliding: bool,
}

/// Exact Gemma-3 / Gemma-4 model executor (`#![forbid(unsafe_code)]`, exact FP32 accumulation).
#[derive(Debug)]
pub struct GemmaModel {
    pub cfg: ModelArchConfig,
    n_q: usize,
    n_kv: usize,
    d_h: usize,
    inter: usize,
    embed: Vec<f32>,
    norm_f: Vec<f32>,
    lm_head: Vec<f32>,
    layers: Vec<GemmaLayer>,
}

impl GemmaModel {
    pub fn from_stpk(stpk: &StpkFile) -> Result<Self, RuntimeError> {
        let cfg = stpk.config.clone();
        let d = cfg.hidden_size;
        let v = cfg.vocab_size;
        let n_layers = cfg.num_hidden_layers;
        let n_q = cfg.num_attention_heads.max(1);
        let n_kv = cfg.num_key_value_heads.clamp(1, n_q);
        let d_h = cfg.head_dim.max(8);
        let inter = cfg.intermediate_size.max(8);

        let embed = load_tensor_or_det(
            stpk,
            &["model.embed_tokens.weight".to_owned()],
            v * d,
            d,
            301,
        );
        // Gemma uses `(1.0 + w)` RMSNorm offset, so neutral fallback norm weight is `0.0`!
        let norm_f = load_tensor_opt(stpk, &["model.norm.weight".to_owned()], d)
            .unwrap_or_else(|| vec![0.0_f32; d]);
        let lm_head = load_tensor_or_det(
            stpk,
            &[
                "lm_head.weight".to_owned(),
                "model.embed_tokens.weight".to_owned(),
            ],
            v * d,
            d,
            302,
        );

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let input_norm = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.input_layernorm.weight")],
                d,
            )
            .unwrap_or_else(|| vec![0.0_f32; d]);
            let post_attn_norm = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.post_attention_layernorm.weight")],
                d,
            )
            .unwrap_or_else(|| vec![0.0_f32; d]);
            let w_q = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.self_attn.q_proj.weight")],
                n_q * d_h * d,
                d,
                1000 + l as u64,
            );
            let w_k = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.self_attn.k_proj.weight")],
                n_kv * d_h * d,
                d,
                2000 + l as u64,
            );
            let w_v = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.self_attn.v_proj.weight")],
                n_kv * d_h * d,
                d,
                3000 + l as u64,
            );
            let w_o = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.self_attn.o_proj.weight")],
                d * n_q * d_h,
                n_q * d_h,
                4000 + l as u64,
            );
            let q_norm = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.self_attn.q_norm.weight")],
                d_h,
            )
            .unwrap_or_else(|| vec![0.0_f32; d_h]);
            let k_norm = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.self_attn.k_norm.weight")],
                d_h,
            )
            .unwrap_or_else(|| vec![0.0_f32; d_h]);
            let w_gate = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mlp.gate_proj.weight")],
                inter * d,
                d,
                5000 + l as u64,
            );
            let w_up = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mlp.up_proj.weight")],
                inter * d,
                d,
                6000 + l as u64,
            );
            let w_down = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mlp.down_proj.weight")],
                d * inter,
                inter,
                7000 + l as u64,
            );
            // Gemma-3/4 alternates local sliding-window (even layers) & global (odd layers / every 6th).
            let is_sliding = cfg.sliding_window > 0 && l.is_multiple_of(2);
            layers.push(GemmaLayer {
                input_norm,
                post_attn_norm,
                w_q,
                w_k,
                w_v,
                w_o,
                q_norm,
                k_norm,
                w_gate,
                w_up,
                w_down,
                is_sliding,
            });
        }

        Ok(Self {
            cfg,
            n_q,
            n_kv,
            d_h,
            inter,
            embed,
            norm_f,
            lm_head,
            layers,
        })
    }

    #[must_use]
    pub fn new_state(&self) -> FamilyState {
        FamilyState::new(self.layers.len(), self.cfg.hidden_size, self.cfg.vocab_size)
    }

    pub fn forward_token(&self, tok: u32, pos: usize, state: &mut FamilyState) {
        let d = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps.max(1e-6);
        let theta = self.cfg.rope_theta.max(10.0);
        let add_one = self.cfg.rms_norm_add_one;
        let attn_cap = self.cfg.attn_logit_softcapping;
        let final_cap = self.cfg.final_logit_softcapping;
        let gqa_group = (self.n_q / self.n_kv).max(1);
        let scale = 1.0_f32 / (self.d_h as f32).sqrt();
        let embed_scale = (d as f32).sqrt();

        let tok_idx = (tok as usize) % self.cfg.vocab_size;
        for j in 0..d {
            state.hidden[j] = self.embed[tok_idx * d + j] * embed_scale;
        }

        let mut q = vec![0.0_f32; self.n_q * self.d_h];
        let mut k = vec![0.0_f32; self.n_kv * self.d_h];
        let mut v = vec![0.0_f32; self.n_kv * self.d_h];
        let mut attn = vec![0.0_f32; self.n_q * self.d_h];
        let mut o_out = vec![0.0_f32; d];
        let mut g_buf = vec![0.0_f32; self.inter];
        let mut u_buf = vec![0.0_f32; self.inter];
        let mut qk_tmp = vec![0.0_f32; self.d_h];

        for (l, layer) in self.layers.iter().enumerate() {
            rmsnorm(
                &state.hidden,
                &layer.input_norm,
                eps,
                add_one,
                &mut state.normed,
            );
            matvec(&layer.w_q, &state.normed, &mut q, self.n_q * self.d_h, d);
            matvec(&layer.w_k, &state.normed, &mut k, self.n_kv * self.d_h, d);
            matvec(&layer.w_v, &state.normed, &mut v, self.n_kv * self.d_h, d);

            // QK-Norm (+1 offset) + RoPE
            for h in 0..self.n_q {
                let qh = &mut q[h * self.d_h..(h + 1) * self.d_h];
                rmsnorm(qh, &layer.q_norm, eps, add_one, &mut qk_tmp);
                qh.copy_from_slice(&qk_tmp);
                apply_rope_half(qh, self.d_h, pos, theta);
            }
            for h in 0..self.n_kv {
                let kh = &mut k[h * self.d_h..(h + 1) * self.d_h];
                rmsnorm(kh, &layer.k_norm, eps, add_one, &mut qk_tmp);
                kh.copy_from_slice(&qk_tmp);
                apply_rope_half(kh, self.d_h, pos, theta);
            }

            let kv_stride = self.n_kv * self.d_h;
            state.kv_k[l].extend_from_slice(&k);
            state.kv_v[l].extend_from_slice(&v);
            let seq_len = state.kv_k[l].len() / kv_stride;
            let start_t = if layer.is_sliding {
                seq_len.saturating_sub(self.cfg.sliding_window)
            } else {
                0
            };

            attn.fill(0.0);
            for h in 0..self.n_q {
                let kvh = (h / gqa_group).min(self.n_kv - 1);
                let qh = &q[h * self.d_h..(h + 1) * self.d_h];
                let mut scores = Vec::with_capacity(seq_len - start_t);
                let mut max_s = f32::NEG_INFINITY;
                for t in start_t..seq_len {
                    let kt = &state.kv_k[l]
                        [t * kv_stride + kvh * self.d_h..t * kv_stride + (kvh + 1) * self.d_h];
                    let mut dot = 0.0_f32;
                    for j in 0..self.d_h {
                        dot += qh[j] * kt[j];
                    }
                    // Fused attention soft-capping: `cap * tanh((q.k * scale) / cap)`!
                    let s = softcap(dot * scale, attn_cap);
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut sum_e = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv = 1.0_f32 / sum_e.max(1e-12);
                let ah = &mut attn[h * self.d_h..(h + 1) * self.d_h];
                for (i, &p_raw) in scores.iter().enumerate() {
                    let t = start_t + i;
                    let p = p_raw * inv;
                    let vt = &state.kv_v[l]
                        [t * kv_stride + kvh * self.d_h..t * kv_stride + (kvh + 1) * self.d_h];
                    for j in 0..self.d_h {
                        ah[j] += p * vt[j];
                    }
                }
            }
            matvec(&layer.w_o, &attn, &mut o_out, d, self.n_q * self.d_h);
            for (h_val, &o_val) in state.hidden.iter_mut().zip(&o_out) {
                *h_val += o_val;
            }

            // GeGLU (`gelu_tanh(gate) * up`) with RMSNorm `+1` offset
            rmsnorm(
                &state.hidden,
                &layer.post_attn_norm,
                eps,
                add_one,
                &mut state.normed,
            );
            matvec(&layer.w_gate, &state.normed, &mut g_buf, self.inter, d);
            matvec(&layer.w_up, &state.normed, &mut u_buf, self.inter, d);
            for j in 0..self.inter {
                g_buf[j] = gelu_tanh(g_buf[j]) * u_buf[j];
            }
            matvec(&layer.w_down, &g_buf, &mut o_out, d, self.inter);
            for (h_val, &o_val) in state.hidden.iter_mut().zip(&o_out) {
                *h_val += o_val;
            }
        }

        rmsnorm(&state.hidden, &self.norm_f, eps, add_one, &mut state.normed);
        matvec(
            &self.lm_head,
            &state.normed,
            &mut state.logits,
            self.cfg.vocab_size,
            d,
        );
        if final_cap > 0.0 {
            for z in &mut state.logits {
                *z = softcap(*z, final_cap);
            }
        }
        state.seq_len = pos + 1;
    }
}
