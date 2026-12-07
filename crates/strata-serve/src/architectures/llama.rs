//! Milestone 56 — Llama-3 / Llama-4 / Mistral Architecture (GQA, RoPE, QK-Norm, SwiGLU Dense & MoE).

use strata_runtime::RuntimeError;
use strata_runtime::model_loader::{ModelArchConfig, StpkFile};

use super::{
    FamilyState, add_bias_opt, apply_rope_half, load_norm_or_ones, load_tensor_opt,
    load_tensor_or_det, matvec, rmsnorm, silu,
};

#[derive(Debug)]
struct SwiGluFfn {
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
}

#[derive(Debug)]
enum LlamaFfn {
    Dense(SwiGluFfn),
    Moe {
        w_router: Vec<f32>,
        experts: Vec<SwiGluFfn>,
        shared: Option<SwiGluFfn>,
        top_k: usize,
        moe_i: usize,
    },
}

#[derive(Debug)]
struct LlamaLayer {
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
    ffn: LlamaFfn,
}

/// Exact Llama-3 / Llama-4 / Mistral GQA + RoPE + optional QK-Norm + Dense/MoE SwiGLU executor.
#[derive(Debug)]
pub struct LlamaModel {
    pub cfg: ModelArchConfig,
    n_q: usize,
    n_kv: usize,
    d_h: usize,
    embed: Vec<f32>,
    norm_f: Vec<f32>,
    lm_head: Option<Vec<f32>>,
    layers: Vec<LlamaLayer>,
}

impl LlamaModel {
    pub fn from_stpk(stpk: &StpkFile) -> Result<Self, RuntimeError> {
        let cfg = stpk.config.clone();
        let d = cfg.hidden_size;
        let v = cfg.vocab_size;
        let n_layers = cfg.num_hidden_layers;
        let n_q = cfg.num_attention_heads.max(1);
        let n_kv = cfg.num_key_value_heads.clamp(1, n_q);
        let d_h = cfg.head_dim.max(8);
        let inter = cfg.intermediate_size.max(8);
        let moe_i = cfg.moe_intermediate_size.max(8);
        let is_moe = cfg.num_experts > 1;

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
                &[format!("model.layers.{l}.post_attention_layernorm.weight")],
                d,
            );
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
            let q_norm = if cfg.qk_norm {
                Some(load_norm_or_ones(
                    stpk,
                    &[format!("model.layers.{l}.self_attn.q_norm.weight")],
                    d_h,
                ))
            } else {
                load_tensor_opt(
                    stpk,
                    &[format!("model.layers.{l}.self_attn.q_norm.weight")],
                    d_h,
                )
            };
            let k_norm = if cfg.qk_norm {
                Some(load_norm_or_ones(
                    stpk,
                    &[format!("model.layers.{l}.self_attn.k_norm.weight")],
                    d_h,
                ))
            } else {
                load_tensor_opt(
                    stpk,
                    &[format!("model.layers.{l}.self_attn.k_norm.weight")],
                    d_h,
                )
            };

            let ffn = if is_moe {
                let n_exp = cfg.num_experts;
                let top_k = cfg.num_experts_per_tok.clamp(1, n_exp);
                let w_router = load_tensor_or_det(
                    stpk,
                    &[
                        format!("model.layers.{l}.feed_forward.router.weight"),
                        format!("model.layers.{l}.mlp.gate.weight"),
                    ],
                    n_exp * d,
                    d,
                    5000 + l as u64,
                );
                let mut experts = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    experts.push(SwiGluFfn {
                        w_gate: load_tensor_or_det(
                            stpk,
                            &[format!("model.layers.{l}.mlp.experts.{e}.gate_proj.weight")],
                            moe_i * d,
                            d,
                            6000 + (l * 128 + e) as u64,
                        ),
                        w_up: load_tensor_or_det(
                            stpk,
                            &[format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight")],
                            moe_i * d,
                            d,
                            7000 + (l * 128 + e) as u64,
                        ),
                        w_down: load_tensor_or_det(
                            stpk,
                            &[format!("model.layers.{l}.mlp.experts.{e}.down_proj.weight")],
                            d * moe_i,
                            moe_i,
                            8000 + (l * 128 + e) as u64,
                        ),
                    });
                }
                let shared = load_tensor_opt(
                    stpk,
                    &[format!(
                        "model.layers.{l}.mlp.shared_expert.gate_proj.weight"
                    )],
                    moe_i * d,
                )
                .map(|wg| SwiGluFfn {
                    w_gate: wg,
                    w_up: load_tensor_or_det(
                        stpk,
                        &[format!("model.layers.{l}.mlp.shared_expert.up_proj.weight")],
                        moe_i * d,
                        d,
                        9000 + l as u64,
                    ),
                    w_down: load_tensor_or_det(
                        stpk,
                        &[format!(
                            "model.layers.{l}.mlp.shared_expert.down_proj.weight"
                        )],
                        d * moe_i,
                        moe_i,
                        9100 + l as u64,
                    ),
                });
                LlamaFfn::Moe {
                    w_router,
                    experts,
                    shared,
                    top_k,
                    moe_i,
                }
            } else {
                LlamaFfn::Dense(SwiGluFfn {
                    w_gate: load_tensor_or_det(
                        stpk,
                        &[format!("model.layers.{l}.mlp.gate_proj.weight")],
                        inter * d,
                        d,
                        5000 + l as u64,
                    ),
                    w_up: load_tensor_or_det(
                        stpk,
                        &[format!("model.layers.{l}.mlp.up_proj.weight")],
                        inter * d,
                        d,
                        6000 + l as u64,
                    ),
                    w_down: load_tensor_or_det(
                        stpk,
                        &[format!("model.layers.{l}.mlp.down_proj.weight")],
                        d * inter,
                        inter,
                        7000 + l as u64,
                    ),
                })
            };

            layers.push(LlamaLayer {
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
                ffn,
            });
        }

        Ok(Self {
            cfg,
            n_q,
            n_kv,
            d_h,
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
        let mut qk_tmp = vec![0.0_f32; self.d_h];

        for (l, layer) in self.layers.iter().enumerate() {
            rmsnorm(
                &state.hidden,
                &layer.input_norm,
                eps,
                false,
                &mut state.normed,
            );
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
            let start_t = if self.cfg.sliding_window > 0 {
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
            add_bias_opt(&mut o_out, layer.b_o.as_deref());
            for (h_val, &o_val) in state.hidden.iter_mut().zip(&o_out) {
                *h_val += o_val;
            }

            rmsnorm(
                &state.hidden,
                &layer.post_attn_norm,
                eps,
                false,
                &mut state.normed,
            );
            match &layer.ffn {
                LlamaFfn::Dense(ff) => {
                    let inter = ff.w_gate.len() / d;
                    let mut g = vec![0.0_f32; inter];
                    let mut u = vec![0.0_f32; inter];
                    matvec(&ff.w_gate, &state.normed, &mut g, inter, d);
                    matvec(&ff.w_up, &state.normed, &mut u, inter, d);
                    for j in 0..inter {
                        g[j] = silu(g[j]) * u[j];
                    }
                    matvec(&ff.w_down, &g, &mut o_out, d, inter);
                    for (h_val, &o_val) in state.hidden.iter_mut().zip(&o_out) {
                        *h_val += o_val;
                    }
                }
                LlamaFfn::Moe {
                    w_router,
                    experts,
                    shared,
                    top_k,
                    moe_i,
                } => {
                    let n_exp = experts.len();
                    let mut r = vec![0.0_f32; n_exp];
                    matvec(w_router, &state.normed, &mut r, n_exp, d);
                    let mut idx_val: Vec<(usize, f32)> = r.into_iter().enumerate().collect();
                    idx_val.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let top = &idx_val[..*top_k];
                    let max_r = top.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<(usize, f32)> =
                        top.iter().map(|&(e, v)| (e, (v - max_r).exp())).collect();
                    let sum_w: f32 = exps.iter().map(|x| x.1).sum::<f32>().max(1e-12);

                    let mut moe_acc = vec![0.0_f32; d];
                    let mut g = vec![0.0_f32; *moe_i];
                    let mut u = vec![0.0_f32; *moe_i];
                    for (eid, ew) in exps {
                        let w = ew / sum_w;
                        let ff = &experts[eid];
                        matvec(&ff.w_gate, &state.normed, &mut g, *moe_i, d);
                        matvec(&ff.w_up, &state.normed, &mut u, *moe_i, d);
                        for j in 0..*moe_i {
                            g[j] = silu(g[j]) * u[j];
                        }
                        matvec(&ff.w_down, &g, &mut o_out, d, *moe_i);
                        for j in 0..d {
                            moe_acc[j] += w * o_out[j];
                        }
                    }
                    if let Some(sh) = shared {
                        matvec(&sh.w_gate, &state.normed, &mut g, *moe_i, d);
                        matvec(&sh.w_up, &state.normed, &mut u, *moe_i, d);
                        for j in 0..*moe_i {
                            g[j] = silu(g[j]) * u[j];
                        }
                        matvec(&sh.w_down, &g, &mut o_out, d, *moe_i);
                        for j in 0..d {
                            moe_acc[j] += o_out[j];
                        }
                    }
                    for (h_val, &m_val) in state.hidden.iter_mut().zip(&moe_acc) {
                        *h_val += m_val;
                    }
                }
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
