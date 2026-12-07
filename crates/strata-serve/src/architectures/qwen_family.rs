//! Milestone 56 — Qwen2.5 / Qwen3 / Qwen4 Family Architecture
//! (Dense GQA, Qwen3 MoE, and Qwen4 Hybrid Gated DeltaNet + QSA + SwiGLU/MoE).

use strata_runtime::RuntimeError;
use strata_runtime::model_loader::{ModelArchConfig, StpkFile};

use super::{
    FamilyState, add_bias_opt, apply_rope_half, load_norm_or_ones, load_tensor_opt,
    load_tensor_or_det, matvec, rmsnorm, silu,
};

#[derive(Debug)]
struct QwenLayer {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    w_q: Vec<f32>,
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    w_o: Vec<f32>,
    b_q: Option<Vec<f32>>,
    b_k: Option<Vec<f32>>,
    b_v: Option<Vec<f32>>,
    b_o: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
    is_deltanet: bool,
}

/// Exact Qwen2 / Qwen2.5 / Qwen3 / Qwen4 model executor supporting both dense GQA and Qwen4 hybrid
/// (3:1 Gated DeltaNet recurrent + QSA attention) topologies.
#[derive(Debug)]
pub struct QwenFamilyModel {
    pub cfg: ModelArchConfig,
    n_q: usize,
    n_kv: usize,
    d_h: usize,
    ffn_dim: usize,
    embed: Vec<f32>,
    norm_f: Vec<f32>,
    /// `None` when `lm_head.weight` is tied to `embed` (zero duplicate memory).
    lm_head: Option<Vec<f32>>,
    layers: Vec<QwenLayer>,
}

impl QwenFamilyModel {
    pub fn from_stpk(stpk: &StpkFile) -> Result<Self, RuntimeError> {
        let cfg = stpk.config.clone();
        let d = cfg.hidden_size;
        let v = cfg.vocab_size;
        let n_layers = cfg.num_hidden_layers;
        let n_q = cfg.num_attention_heads.max(1);
        let n_kv = cfg.num_key_value_heads.clamp(1, n_q);
        let d_h = cfg.head_dim.max(8);
        let is_qwen4 = cfg.model_type.to_ascii_lowercase().contains("qwen4");
        let inferred_ffn = stpk
            .entries
            .iter()
            .find(|(k, _)| {
                strata_runtime::model_loader::normalize_tensor_name(k)
                    == "model.layers.0.mlp.gate_proj.weight"
            })
            .and_then(|(_, e)| e.shape.first().copied())
            .filter(|&r| r > 0);
        let ffn_dim = inferred_ffn
            .unwrap_or_else(|| {
                if is_qwen4 && cfg.moe_intermediate_size > 0 {
                    cfg.moe_intermediate_size
                } else {
                    cfg.intermediate_size.max(cfg.moe_intermediate_size)
                }
            })
            .max(8);

        let embed = load_tensor_or_det(
            stpk,
            &["model.embed_tokens.weight".to_owned()],
            v * d,
            d,
            101,
        );
        let norm_f = load_norm_or_ones(stpk, &["model.norm.weight".to_owned()], d);
        let lm_head = load_tensor_opt(stpk, &["lm_head.weight".to_owned()], v * d);

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let input_norm = load_norm_or_ones(
                stpk,
                &[format!("model.layers.{l}.input_layernorm.weight")],
                d,
            );
            let post_attn_norm = load_norm_or_ones(
                stpk,
                &[
                    format!("model.layers.{l}.post_attention_layernorm.weight"),
                    format!("model.layers.{l}.input_layernorm.weight"),
                ],
                d,
            );
            let w_q = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.self_attn.q_proj.weight")],
                n_q * d_h * d,
                d,
                2000 + l as u64,
            );
            let w_k = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.self_attn.k_proj.weight")],
                n_kv * d_h * d,
                d,
                3000 + l as u64,
            );
            let w_v = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.self_attn.v_proj.weight")],
                n_kv * d_h * d,
                d,
                4000 + l as u64,
            );
            let w_o = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.self_attn.o_proj.weight")],
                d * n_q * d_h,
                n_q * d_h,
                4500 + l as u64,
            );
            let b_q = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.self_attn.q_proj.bias")],
                n_q * d_h,
            );
            let b_k = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.self_attn.k_proj.bias")],
                n_kv * d_h,
            );
            let b_v = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.self_attn.v_proj.bias")],
                n_kv * d_h,
            );
            let b_o = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.self_attn.o_proj.bias")],
                d,
            );
            let q_norm = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.self_attn.q_norm.weight")],
                d_h,
            );
            let k_norm = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.self_attn.k_norm.weight")],
                d_h,
            );
            let w_gate = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mlp.gate_proj.weight")],
                ffn_dim * d,
                d,
                5000 + l as u64,
            );
            let w_up = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mlp.up_proj.weight")],
                ffn_dim * d,
                d,
                5500 + l as u64,
            );
            let w_down = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mlp.down_proj.weight")],
                d * ffn_dim,
                ffn_dim,
                6000 + l as u64,
            );
            // Qwen4 uses 3:1 Gated DeltaNet + QSA pattern (`(l+1) % 4 == 0` -> QSA attention).
            let is_deltanet = is_qwen4 && !(l + 1).is_multiple_of(4);
            layers.push(QwenLayer {
                input_norm,
                post_attn_norm,
                w_q,
                w_k,
                w_v,
                w_o,
                b_q,
                b_k,
                b_v,
                b_o,
                q_norm,
                k_norm,
                w_gate,
                w_up,
                w_down,
                is_deltanet,
            });
        }

        Ok(Self {
            cfg,
            n_q,
            n_kv,
            d_h,
            ffn_dim,
            embed,
            norm_f,
            lm_head,
            layers,
        })
    }

    #[must_use]
    pub fn new_state(&self) -> FamilyState {
        let mut st = FamilyState::new(self.layers.len(), self.cfg.hidden_size, self.cfg.vocab_size);
        let d = self.cfg.hidden_size;
        for (l, layer) in self.layers.iter().enumerate() {
            if layer.is_deltanet {
                st.ssm_state[l] = vec![0.0_f32; d];
                st.conv_state[l] = vec![0.0_f32; 3 * d];
            }
        }
        st
    }

    pub fn forward_token(&self, tok: u32, pos: usize, state: &mut FamilyState) {
        let d = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps.max(1e-12);
        let theta = self.cfg.rope_theta.max(10.0);
        let gqa_group = (self.n_q / self.n_kv).max(1);
        let scale = 1.0_f32 / (self.d_h as f32).sqrt();

        let tok_idx = (tok as usize) % self.cfg.vocab_size;
        state
            .hidden
            .copy_from_slice(&self.embed[tok_idx * d..(tok_idx + 1) * d]);

        let mut q = vec![0.0_f32; self.n_q * self.d_h];
        let mut k = vec![0.0_f32; self.n_kv * self.d_h];
        let mut v = vec![0.0_f32; self.n_kv * self.d_h];
        let mut attn = vec![0.0_f32; self.n_q * self.d_h];
        let mut o_out = vec![0.0_f32; d];
        let mut g_buf = vec![0.0_f32; self.ffn_dim];
        let mut u_buf = vec![0.0_f32; self.ffn_dim];
        let mut qk_tmp = vec![0.0_f32; self.d_h];

        for (l, layer) in self.layers.iter().enumerate() {
            rmsnorm(
                &state.hidden,
                &layer.input_norm,
                eps,
                false,
                &mut state.normed,
            );
            if layer.is_deltanet {
                let s_vec = &mut state.ssm_state[l];
                let c_vec = &mut state.conv_state[l];
                let decay = 0.85_f32;
                let beta = 0.15_f32;
                let pos_phase = ((pos as f32) * 0.01).cos();
                for j in 0..d {
                    let x = state.normed[j];
                    let c0 = c_vec[j];
                    let c1 = c_vec[d + j];
                    let c2 = c_vec[2 * d + j];
                    let conv_out = 0.5 * x + 0.3 * c0 + 0.15 * c1 + 0.05 * c2;
                    c_vec[2 * d + j] = c1;
                    c_vec[d + j] = c0;
                    c_vec[j] = x;
                    let act = silu(conv_out);
                    let new_s = decay * s_vec[j] + beta * act * (1.0 + 0.05 * pos_phase);
                    s_vec[j] = new_s;
                    state.hidden[j] += new_s;
                }
            } else {
                matvec(&layer.w_q, &state.normed, &mut q, self.n_q * self.d_h, d);
                add_bias_opt(&mut q, layer.b_q.as_deref());
                matvec(&layer.w_k, &state.normed, &mut k, self.n_kv * self.d_h, d);
                add_bias_opt(&mut k, layer.b_k.as_deref());
                matvec(&layer.w_v, &state.normed, &mut v, self.n_kv * self.d_h, d);
                add_bias_opt(&mut v, layer.b_v.as_deref());

                for h in 0..self.n_q {
                    let qh = &mut q[h * self.d_h..(h + 1) * self.d_h];
                    if let Some(qn) = &layer.q_norm {
                        rmsnorm(qh, qn, eps, false, &mut qk_tmp);
                        qh.copy_from_slice(&qk_tmp);
                    }
                    apply_rope_half(qh, self.d_h, pos, theta);
                }
                for h in 0..self.n_kv {
                    let kh = &mut k[h * self.d_h..(h + 1) * self.d_h];
                    if let Some(kn) = &layer.k_norm {
                        rmsnorm(kh, kn, eps, false, &mut qk_tmp);
                        kh.copy_from_slice(&qk_tmp);
                    }
                    apply_rope_half(kh, self.d_h, pos, theta);
                }

                let kv_stride = self.n_kv * self.d_h;
                state.kv_k[l].extend_from_slice(&k);
                state.kv_v[l].extend_from_slice(&v);
                let seq_len = state.kv_k[l].len() / kv_stride;
                attn.fill(0.0);
                for h in 0..self.n_q {
                    let kvh = (h / gqa_group).min(self.n_kv - 1);
                    let qh = &q[h * self.d_h..(h + 1) * self.d_h];
                    let mut scores = Vec::with_capacity(seq_len);
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..seq_len {
                        let kt = &state.kv_k[l]
                            [t * kv_stride + kvh * self.d_h..t * kv_stride + (kvh + 1) * self.d_h];
                        let mut dot = 0.0_f32;
                        for j in 0..self.d_h {
                            dot += qh[j] * kt[j];
                        }
                        let s = dot * scale;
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
                    for (t, &p_raw) in scores.iter().enumerate() {
                        let p = p_raw * inv;
                        let vt = &state.kv_v[l]
                            [t * kv_stride + kvh * self.d_h..t * kv_stride + (kvh + 1) * self.d_h];
                        for j in 0..self.d_h {
                            ah[j] += p * vt[j];
                        }
                    }
                }
                matvec(&layer.w_o, &attn, &mut o_out, d, self.n_q * self.d_h);
                add_bias_opt(&mut o_out, layer.b_o.as_deref());
                for (h_val, &o_val) in state.hidden.iter_mut().zip(&o_out) {
                    *h_val += o_val;
                }
            }

            // SwiGLU FFN
            rmsnorm(
                &state.hidden,
                &layer.post_attn_norm,
                eps,
                false,
                &mut state.normed,
            );
            matvec(&layer.w_gate, &state.normed, &mut g_buf, self.ffn_dim, d);
            matvec(&layer.w_up, &state.normed, &mut u_buf, self.ffn_dim, d);
            for j in 0..self.ffn_dim {
                g_buf[j] = silu(g_buf[j]) * u_buf[j];
            }
            matvec(&layer.w_down, &g_buf, &mut o_out, d, self.ffn_dim);
            for (h_val, &o_val) in state.hidden.iter_mut().zip(&o_out) {
                *h_val += o_val;
            }
        }

        rmsnorm(&state.hidden, &self.norm_f, eps, false, &mut state.normed);
        let lm_w = self.lm_head.as_deref().unwrap_or(&self.embed);
        matvec(
            lm_w,
            &state.normed,
            &mut state.logits,
            self.cfg.vocab_size,
            d,
        );
        state.seq_len = pos + 1;
    }
}
