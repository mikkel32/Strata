//! Persistent GPU-resident Sparse Ternary (`t1.58` STE) MoE Transformer Language Model Trainer.
//!
//! Keeps ALL model weights, packed `TwoBitFast` ternary weights, gradients, activations, and
//! AdamW `(m, v)` states persistently in GPU VRAM (`DeviceBuffer`s) across training steps,
//! driving every matmul, ternary unpack, RMSNorm, FlashAttention-style causal attention,
//! zero-padding Top-2 MoE, Cross-Entropy, and AdamW step through Strata's pure-Rust PTX backend.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use crate::dataset::TokenDataset;
use crate::gpu_ops::GpuKernelLib;
use crate::safetensors::{SafeTensorEntry, read_safetensors, write_safetensors};
use crate::trainer_cpu::cpu_reference_forward_backward;
use crate::{CudaSession, DeviceBuffer, RuntimeError};

/// Configuration for Strata's GPU-resident Sparse Ternary MoE Transformer LM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuLmConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub d_expert: usize,
    pub seq_len: usize,
    pub batch_size: usize,
    /// When true, expert forward projections use Strata's M9 `TwoBitFast` Tensor Core kernel.
    pub use_twobit_tc: bool,
}

impl GpuLmConfig {
    /// Milestone 10 flagship Shakespeare LM: 4 layers, D=256, 4 heads, 8 experts top-2, vocab=256.
    #[must_use]
    pub const fn shakespeare_4l_d256() -> Self {
        Self {
            vocab_size: 256,
            d_model: 256,
            num_layers: 4,
            num_heads: 4,
            num_experts: 8,
            top_k: 2,
            d_expert: 256,
            seq_len: 64,
            batch_size: 8,
            use_twobit_tc: true,
        }
    }

    /// Compact configuration for fast GPU-vs-CPU step-1 gradient parity checks.
    #[must_use]
    pub const fn parity_small(use_twobit_tc: bool) -> Self {
        Self {
            vocab_size: 32,
            d_model: 32,
            num_layers: 2,
            num_heads: 2,
            num_experts: 4,
            top_k: 2,
            d_expert: 32,
            seq_len: 12,
            batch_size: 2,
            use_twobit_tc,
        }
    }

    #[must_use]
    pub const fn total_params(&self) -> usize {
        let emb_lm = 2 * self.vocab_size * self.d_model + self.d_model;
        let per_layer = 2 * self.d_model
            + 4 * self.d_model * self.d_model
            + self.d_model * self.num_experts
            + self.num_experts * 3 * self.d_model * self.d_expert;
        emb_lm + self.num_layers * per_layer
    }
}

/// Measured training report returned by `GpuLmTrainer::train_steps`.
#[derive(Debug, Clone)]
pub struct TrainReport {
    pub device: String,
    pub total_params: usize,
    pub steps: usize,
    pub tokens_per_step: usize,
    pub losses: Vec<f32>,
    pub elapsed_secs: f64,
    pub tokens_per_sec: f64,
    pub peak_vram_bytes: u64,
}

/// Step-1 GPU vs CPU oracle parity metrics.
#[derive(Debug, Clone, Copy)]
pub struct ParityReport {
    pub gpu_loss: f32,
    pub cpu_loss: f32,
    pub loss_abs_diff: f32,
    pub max_grad_abs_diff: f32,
}

#[derive(Debug)]
struct GpuParam {
    name: String,
    shape: Vec<usize>,
    len: usize,
    w: DeviceBuffer,
    g: DeviceBuffer,
    m: DeviceBuffer,
    v: DeviceBuffer,
}

#[derive(Debug)]
struct GpuExpert {
    w_g: GpuParam,
    w_u: GpuParam,
    w_d: GpuParam,
    // Persistent GPU-packed `TwoBitFast` 2-bit weights + dequantized STE f32 cache
    wg_u8: DeviceBuffer,
    wg_q: DeviceBuffer,
    wu_u8: DeviceBuffer,
    wu_q: DeviceBuffer,
    wd_u8: DeviceBuffer,
    wd_q: DeviceBuffer,
}

#[derive(Debug)]
struct GpuLayer {
    norm1: GpuParam,
    w_q: GpuParam,
    w_k: GpuParam,
    w_v: GpuParam,
    w_o: GpuParam,
    norm2: GpuParam,
    w_router: GpuParam,
    experts: Vec<GpuExpert>,
}

/// Persistent GPU-resident trainer keeping all model parameters & optimizer states in VRAM.
#[derive(Debug)]
pub struct GpuLmTrainer<'a> {
    pub cfg: GpuLmConfig,
    pub step: u32,
    kernels: GpuKernelLib<'a>,
    emb: GpuParam,
    layers: Vec<GpuLayer>,
    norm_f: GpuParam,
    w_lm: GpuParam,
}

impl<'a> GpuLmTrainer<'a> {
    /// Allocate and deterministically initialize the entire model & AdamW states in GPU VRAM.
    pub fn new(
        session: &'a CudaSession,
        cfg: GpuLmConfig,
        seed: u64,
    ) -> Result<Self, RuntimeError> {
        if !cfg.d_model.is_multiple_of(cfg.num_heads) || cfg.top_k != 2 || cfg.num_experts < 2 {
            return Err(RuntimeError::InvalidArgument(
                "invalid GpuLmConfig: d_model must divide num_heads and top_k == 2".to_owned(),
            ));
        }
        let kernels = GpuKernelLib::load(session)?;
        let mut rng = SplitMix64(seed);
        let d = cfg.d_model;
        let d_exp = cfg.d_expert;

        let emb = alloc_param(
            session,
            "emb",
            vec![cfg.vocab_size, d],
            &init_normal(&mut rng, cfg.vocab_size * d, 0.08),
        )?;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let norm1 = alloc_param(
                session,
                &format!("layers.{l}.norm1"),
                vec![d],
                &vec![1.0; d],
            )?;
            let scale_attn = (1.0 / (d as f32)).sqrt();
            let w_q = alloc_param(
                session,
                &format!("layers.{l}.w_q"),
                vec![d, d],
                &init_normal(&mut rng, d * d, scale_attn),
            )?;
            let w_k = alloc_param(
                session,
                &format!("layers.{l}.w_k"),
                vec![d, d],
                &init_normal(&mut rng, d * d, scale_attn),
            )?;
            let w_v = alloc_param(
                session,
                &format!("layers.{l}.w_v"),
                vec![d, d],
                &init_normal(&mut rng, d * d, scale_attn),
            )?;
            let w_o = alloc_param(
                session,
                &format!("layers.{l}.w_o"),
                vec![d, d],
                &init_normal(&mut rng, d * d, scale_attn * 0.5),
            )?;
            let norm2 = alloc_param(
                session,
                &format!("layers.{l}.norm2"),
                vec![d],
                &vec![1.0; d],
            )?;
            let w_router = alloc_param(
                session,
                &format!("layers.{l}.w_router"),
                vec![d, cfg.num_experts],
                &init_normal(&mut rng, d * cfg.num_experts, 0.15),
            )?;

            let mut experts = Vec::with_capacity(cfg.num_experts);
            for e in 0..cfg.num_experts {
                // Initialize ternary master weights across [-0.9, +0.9] so ~45% are active {-1, +1}
                // and ~55% are 0 — well-conditioned STE ternary experts right from step 1!
                let w_g = alloc_param(
                    session,
                    &format!("layers.{l}.experts.{e}.w_g"),
                    vec![d, d_exp],
                    &init_ternary_master(&mut rng, d * d_exp, 0.85),
                )?;
                let w_u = alloc_param(
                    session,
                    &format!("layers.{l}.experts.{e}.w_u"),
                    vec![d, d_exp],
                    &init_ternary_master(&mut rng, d * d_exp, 0.85),
                )?;
                let w_d = alloc_param(
                    session,
                    &format!("layers.{l}.experts.{e}.w_d"),
                    vec![d_exp, d],
                    &init_ternary_master(&mut rng, d_exp * d, 0.70),
                )?;
                let n_de = d * d_exp;
                experts.push(GpuExpert {
                    w_g,
                    w_u,
                    w_d,
                    wg_u8: session.alloc_bytes(n_de.div_ceil(4))?,
                    wg_q: session.alloc_bytes(n_de * 4)?,
                    wu_u8: session.alloc_bytes(n_de.div_ceil(4))?,
                    wu_q: session.alloc_bytes(n_de * 4)?,
                    wd_u8: session.alloc_bytes(n_de.div_ceil(4))?,
                    wd_q: session.alloc_bytes(n_de * 4)?,
                });
            }
            layers.push(GpuLayer {
                norm1,
                w_q,
                w_k,
                w_v,
                w_o,
                norm2,
                w_router,
                experts,
            });
        }
        let norm_f = alloc_param(session, "norm_f", vec![d], &vec![1.0; d])?;
        let w_lm = alloc_param(
            session,
            "w_lm",
            vec![d, cfg.vocab_size],
            &init_normal(&mut rng, d * cfg.vocab_size, 0.05),
        )?;

        Ok(Self {
            cfg,
            step: 0,
            kernels,
            emb,
            layers,
            norm_f,
            w_lm,
        })
    }

    /// Execute one full forward + backward pass on GPU, populating every parameter's `.g` buffer.
    pub fn forward_backward_batch(
        &mut self,
        inputs: &[u32],
        targets: &[u32],
    ) -> Result<f32, RuntimeError> {
        let s = self.kernels.session;
        let k = &self.kernels;
        let bsz = self.cfg.batch_size;
        let seq = self.cfg.seq_len;
        let bt = bsz * seq;
        let d = self.cfg.d_model;
        let heads = self.cfg.num_heads;
        let hdim = d / heads;
        let e_cnt = self.cfg.num_experts;
        let d_exp = self.cfg.d_expert;
        let v = self.cfg.vocab_size;
        let scale = 1.0 / (hdim as f32).sqrt();
        let eps = 1e-5_f32;

        if inputs.len() != bt || targets.len() != bt {
            return Err(RuntimeError::InvalidArgument(format!(
                "batch size mismatch: expected {bt}, got inputs={} targets={}",
                inputs.len(),
                targets.len()
            )));
        }

        // Zero parameter gradient buffers on GPU (zero host transfers!).
        self.zero_grads()?;

        let d_in_ids = s.alloc_and_upload_u32(inputs)?;
        let d_tgt_ids = s.alloc_and_upload_u32(targets)?;

        // Embedding gather
        let mut h = s.alloc_bytes(bt * d * 4)?;
        k.embed_gather(&self.emb.w, &d_in_ids, &h, bt as u32, d as u32)?;

        struct GpuExpertAct {
            count: usize,
            tok_ids: DeviceBuffer,
            gates: DeviceBuffer,
            route_slots: DeviceBuffer,
            x: DeviceBuffer,
            gate_pre: DeviceBuffer,
            up_pre: DeviceBuffer,
            act: DeviceBuffer,
            y: DeviceBuffer,
        }
        struct GpuLayerAct {
            h_in: DeviceBuffer,
            n1: DeviceBuffer,
            rrms1: DeviceBuffer,
            q: DeviceBuffer,
            k_buf: DeviceBuffer,
            v_buf: DeviceBuffer,
            attn: DeviceBuffer,
            attn_lse: Option<DeviceBuffer>,
            h1: DeviceBuffer,
            n2: DeviceBuffer,
            rrms2: DeviceBuffer,
            top_exp: DeviceBuffer,
            top_gate: DeviceBuffer,
            experts: Vec<Option<GpuExpertAct>>,
        }

        let mut layer_acts = Vec::with_capacity(self.cfg.num_layers);

        for l in 0..self.cfg.num_layers {
            let layer = &self.layers[l];
            let n1 = s.alloc_bytes(bt * d * 4)?;
            let rrms1 = s.alloc_bytes(bt * 4)?;
            k.rmsnorm_fwd(&h, &layer.norm1.w, &n1, &rrms1, bt as u32, d as u32, eps)?;

            let q = s.alloc_bytes(bt * d * 4)?;
            let k_buf = s.alloc_bytes(bt * d * 4)?;
            let v_buf = s.alloc_bytes(bt * d * 4)?;
            k.gemm_f32(&n1, &layer.w_q.w, &q, bt as u32, d as u32, d as u32)?;
            k.gemm_f32(&n1, &layer.w_k.w, &k_buf, bt as u32, d as u32, d as u32)?;
            k.gemm_f32(&n1, &layer.w_v.w, &v_buf, bt as u32, d as u32, d as u32)?;

            let attn = s.alloc_bytes(bt * d * 4)?;
            let attn_lse = if hdim <= 64 {
                let lse = s.alloc_bytes(bsz * heads * seq * 4)?;
                let _ = k.flash_attn_fwd(
                    &q,
                    &k_buf,
                    &v_buf,
                    &attn,
                    &lse,
                    bsz as u32,
                    seq as u32,
                    heads as u32,
                    hdim as u32,
                    scale,
                )?;
                Some(lse)
            } else {
                k.causal_attn_fwd(
                    &q,
                    &k_buf,
                    &v_buf,
                    &attn,
                    bsz as u32,
                    seq as u32,
                    heads as u32,
                    hdim as u32,
                    scale,
                )?;
                None
            };

            let o = s.alloc_bytes(bt * d * 4)?;
            k.gemm_f32(&attn, &layer.w_o.w, &o, bt as u32, d as u32, d as u32)?;

            let h1 = s.alloc_bytes(bt * d * 4)?;
            k.elem_binary(&h, &o, &h1, (bt * d) as u32, 0, 0, 1)?;

            let n2 = s.alloc_bytes(bt * d * 4)?;
            let rrms2 = s.alloc_bytes(bt * 4)?;
            k.rmsnorm_fwd(&h1, &layer.norm2.w, &n2, &rrms2, bt as u32, d as u32, eps)?;

            let r_logits = s.alloc_bytes(bt * e_cnt * 4)?;
            k.gemm_f32(
                &n2,
                &layer.w_router.w,
                &r_logits,
                bt as u32,
                d as u32,
                e_cnt as u32,
            )?;
            let top_exp = s.alloc_bytes(bt * 2 * 4)?;
            let top_gate = s.alloc_bytes(bt * 2 * 4)?;
            k.moe_route_top2(&r_logits, &top_exp, &top_gate, bt as u32, e_cnt as u32)?;

            // Build zero-padding CSR per-expert token lists from the tiny 2*BT routing index buffer.
            let exp_ids_h = top_exp.copy_to_host_u32(bt * 2)?;
            let gates_h = top_gate.copy_to_host_f32(bt * 2)?;
            let mut per_exp_toks: Vec<Vec<u32>> = vec![Vec::new(); e_cnt];
            let mut per_exp_gates: Vec<Vec<f32>> = vec![Vec::new(); e_cnt];
            let mut per_exp_rslots: Vec<Vec<u32>> = vec![Vec::new(); e_cnt];
            for t in 0..bt {
                for kk in 0..2 {
                    let e = exp_ids_h[t * 2 + kk] as usize;
                    if e < e_cnt {
                        per_exp_toks[e].push(t as u32);
                        per_exp_gates[e].push(gates_h[t * 2 + kk]);
                        per_exp_rslots[e].push((t * 2 + kk) as u32);
                    }
                }
            }

            let moe_out = s.alloc_bytes(bt * d * 4)?;
            k.fill_f32(&moe_out, 0.0, (bt * d) as u32)?;

            let mut expert_acts = Vec::with_capacity(e_cnt);
            for e in 0..e_cnt {
                let exp = &layer.experts[e];
                let cnt = per_exp_toks[e].len();
                if cnt == 0 {
                    expert_acts.push(None);
                    continue;
                }
                // Quantize ternary master weights directly on GPU into packed TwoBitFast + STE cache!
                k.quantize_t158_twobit(&exp.w_g.w, &exp.wg_u8, &exp.wg_q, (d * d_exp) as u32)?;
                k.quantize_t158_twobit(&exp.w_u.w, &exp.wu_u8, &exp.wu_q, (d * d_exp) as u32)?;
                k.quantize_t158_twobit(&exp.w_d.w, &exp.wd_u8, &exp.wd_q, (d_exp * d) as u32)?;

                let d_toks = s.alloc_and_upload_u32(&per_exp_toks[e])?;
                let d_gates = s.alloc_and_upload_f32(&per_exp_gates[e])?;
                let d_rslots = s.alloc_and_upload_u32(&per_exp_rslots[e])?;

                let xe = s.alloc_bytes(cnt * d * 4)?;
                k.moe_gather_expert(&n2, &d_toks, &xe, cnt as u32, d as u32)?;

                let gate_pre = s.alloc_bytes(cnt * d_exp * 4)?;
                let up_pre = s.alloc_bytes(cnt * d_exp * 4)?;
                let act = s.alloc_bytes(cnt * d_exp * 4)?;
                let ye = s.alloc_bytes(cnt * d * 4)?;

                if self.cfg.use_twobit_tc {
                    // Drive M9 Warp-Speed TwoBitFast Tensor Core PTX kernel live during training!
                    let xe_half = s.alloc_bytes(cnt * d * 2)?;
                    k.f32_to_half(&xe, &xe_half, (cnt * d) as u32)?;
                    k.t158_twobit_tc(
                        &xe_half,
                        &exp.wg_u8,
                        &gate_pre,
                        cnt as u32,
                        d as u32,
                        d_exp as u32,
                    )?;
                    k.t158_twobit_tc(
                        &xe_half,
                        &exp.wu_u8,
                        &up_pre,
                        cnt as u32,
                        d as u32,
                        d_exp as u32,
                    )?;
                    k.swiglu_fwd(&gate_pre, &up_pre, &act, (cnt * d_exp) as u32)?;
                    let act_half = s.alloc_bytes(cnt * d_exp * 2)?;
                    k.f32_to_half(&act, &act_half, (cnt * d_exp) as u32)?;
                    k.t158_twobit_tc(
                        &act_half,
                        &exp.wd_u8,
                        &ye,
                        cnt as u32,
                        d_exp as u32,
                        d as u32,
                    )?;
                } else {
                    k.gemm_f32(
                        &xe,
                        &exp.wg_q,
                        &gate_pre,
                        cnt as u32,
                        d as u32,
                        d_exp as u32,
                    )?;
                    k.gemm_f32(&xe, &exp.wu_q, &up_pre, cnt as u32, d as u32, d_exp as u32)?;
                    k.swiglu_fwd(&gate_pre, &up_pre, &act, (cnt * d_exp) as u32)?;
                    k.gemm_f32(&act, &exp.wd_q, &ye, cnt as u32, d_exp as u32, d as u32)?;
                }

                k.moe_scatter_add_expert(&ye, &d_toks, &d_gates, &moe_out, cnt as u32, d as u32)?;

                expert_acts.push(Some(GpuExpertAct {
                    count: cnt,
                    tok_ids: d_toks,
                    gates: d_gates,
                    route_slots: d_rslots,
                    x: xe,
                    gate_pre,
                    up_pre,
                    act,
                    y: ye,
                }));
            }

            let h_next = s.alloc_bytes(bt * d * 4)?;
            k.elem_binary(&h1, &moe_out, &h_next, (bt * d) as u32, 0, 0, 1)?;
            layer_acts.push(GpuLayerAct {
                h_in: h,
                n1,
                rrms1,
                q,
                k_buf,
                v_buf,
                attn,
                attn_lse,
                h1,
                n2,
                rrms2,
                top_exp,
                top_gate,
                experts: expert_acts,
            });
            h = h_next;
        }

        // Final RMSNorm + LM Head + Fused Cross-Entropy Forward & Backward
        let hf = s.alloc_bytes(bt * d * 4)?;
        let rrms_f = s.alloc_bytes(bt * 4)?;
        k.rmsnorm_fwd(&h, &self.norm_f.w, &hf, &rrms_f, bt as u32, d as u32, eps)?;
        let logits = s.alloc_bytes(bt * v * 4)?;
        k.gemm_f32(&hf, &self.w_lm.w, &logits, bt as u32, d as u32, v as u32)?;

        let d_loss = s.alloc_bytes(4)?;
        k.fill_f32(&d_loss, 0.0, 1)?;
        let dlogits = s.alloc_bytes(bt * v * 4)?;
        k.cross_entropy_fwd_bwd(&logits, &d_tgt_ids, &d_loss, &dlogits, bt as u32, v as u32)?;

        // LM head & final norm backward
        let hf_t = s.alloc_bytes(d * bt * 4)?;
        k.transpose_f32(&hf, &hf_t, bt as u32, d as u32)?;
        k.gemm_f32(&hf_t, &dlogits, &self.w_lm.g, d as u32, bt as u32, v as u32)?;

        let wlm_t = s.alloc_bytes(v * d * 4)?;
        k.transpose_f32(&self.w_lm.w, &wlm_t, d as u32, v as u32)?;
        let dhf = s.alloc_bytes(bt * d * 4)?;
        k.gemm_f32(&dlogits, &wlm_t, &dhf, bt as u32, v as u32, d as u32)?;

        let mut dh = s.alloc_bytes(bt * d * 4)?;
        k.rmsnorm_bwd(
            &h,
            &self.norm_f.w,
            &dhf,
            &rrms_f,
            &dh,
            &self.norm_f.g,
            bt as u32,
            d as u32,
        )?;

        // Reverse-mode backward pass through every Transformer + Sparse Ternary MoE layer on GPU!
        let d_ones = s.alloc_and_upload_f32(&vec![1.0_f32; bt * 2])?;
        for l in (0..self.cfg.num_layers).rev() {
            let layer = &self.layers[l];
            let act = &layer_acts[l];

            let dn2 = s.alloc_bytes(bt * d * 4)?;
            k.fill_f32(&dn2, 0.0, (bt * d) as u32)?;
            let dgate_all = s.alloc_bytes(bt * 2 * 4)?;
            k.fill_f32(&dgate_all, 0.0, (bt * 2) as u32)?;

            for (e, maybe_ea) in act.experts.iter().enumerate() {
                let Some(ea) = maybe_ea else {
                    continue;
                };
                let exp = &layer.experts[e];
                let cnt = ea.count;
                let dy_exp = s.alloc_bytes(cnt * d * 4)?;
                k.moe_bwd_expert_gather(
                    &dh,
                    &ea.y,
                    &ea.tok_ids,
                    &ea.gates,
                    &ea.route_slots,
                    &dy_exp,
                    &dgate_all,
                    cnt as u32,
                    d as u32,
                )?;

                // dW_d (STE directly to master weight!) & dAct
                let act_t = s.alloc_bytes(d_exp * cnt * 4)?;
                k.transpose_f32(&ea.act, &act_t, cnt as u32, d_exp as u32)?;
                k.gemm_f32(
                    &act_t,
                    &dy_exp,
                    &exp.w_d.g,
                    d_exp as u32,
                    cnt as u32,
                    d as u32,
                )?;

                let wd_t = s.alloc_bytes(d * d_exp * 4)?;
                k.transpose_f32(&exp.wd_q, &wd_t, d_exp as u32, d as u32)?;
                let dact = s.alloc_bytes(cnt * d_exp * 4)?;
                k.gemm_f32(&dy_exp, &wd_t, &dact, cnt as u32, d as u32, d_exp as u32)?;

                // SwiGLU backward
                let dgate_pre = s.alloc_bytes(cnt * d_exp * 4)?;
                let dup_pre = s.alloc_bytes(cnt * d_exp * 4)?;
                k.swiglu_bwd(
                    &ea.gate_pre,
                    &ea.up_pre,
                    &dact,
                    &dgate_pre,
                    &dup_pre,
                    (cnt * d_exp) as u32,
                )?;

                // dW_g, dW_u (STE directly to master weights!)
                let xe_t = s.alloc_bytes(d * cnt * 4)?;
                k.transpose_f32(&ea.x, &xe_t, cnt as u32, d as u32)?;
                k.gemm_f32(
                    &xe_t,
                    &dgate_pre,
                    &exp.w_g.g,
                    d as u32,
                    cnt as u32,
                    d_exp as u32,
                )?;
                k.gemm_f32(
                    &xe_t,
                    &dup_pre,
                    &exp.w_u.g,
                    d as u32,
                    cnt as u32,
                    d_exp as u32,
                )?;

                // dX_e = dgate_pre @ Wg_q^T + dup_pre @ Wu_q^T -> scatter-add into dn2!
                let wg_t = s.alloc_bytes(d_exp * d * 4)?;
                let wu_t = s.alloc_bytes(d_exp * d * 4)?;
                k.transpose_f32(&exp.wg_q, &wg_t, d as u32, d_exp as u32)?;
                k.transpose_f32(&exp.wu_q, &wu_t, d as u32, d_exp as u32)?;
                let dxe = s.alloc_bytes(cnt * d * 4)?;
                let dxe_u = s.alloc_bytes(cnt * d * 4)?;
                k.gemm_f32(&dgate_pre, &wg_t, &dxe, cnt as u32, d_exp as u32, d as u32)?;
                k.gemm_f32(&dup_pre, &wu_t, &dxe_u, cnt as u32, d_exp as u32, d as u32)?;
                k.add_inplace_f32(&dxe, &dxe_u, (cnt * d) as u32)?;
                k.moe_scatter_add_expert(&dxe, &ea.tok_ids, &d_ones, &dn2, cnt as u32, d as u32)?;
            }

            // Router top-2 softmax backward
            let dr_logits = s.alloc_bytes(bt * e_cnt * 4)?;
            k.fill_f32(&dr_logits, 0.0, (bt * e_cnt) as u32)?;
            k.moe_route_bwd(
                &act.top_exp,
                &act.top_gate,
                &dgate_all,
                &dr_logits,
                bt as u32,
                e_cnt as u32,
            )?;
            let n2_t = s.alloc_bytes(d * bt * 4)?;
            k.transpose_f32(&act.n2, &n2_t, bt as u32, d as u32)?;
            k.gemm_f32(
                &n2_t,
                &dr_logits,
                &layer.w_router.g,
                d as u32,
                bt as u32,
                e_cnt as u32,
            )?;
            let wr_t = s.alloc_bytes(e_cnt * d * 4)?;
            k.transpose_f32(&layer.w_router.w, &wr_t, d as u32, e_cnt as u32)?;
            let dn2_r = s.alloc_bytes(bt * d * 4)?;
            k.gemm_f32(&dr_logits, &wr_t, &dn2_r, bt as u32, e_cnt as u32, d as u32)?;
            k.add_inplace_f32(&dn2, &dn2_r, (bt * d) as u32)?;

            // RMSNorm2 backward + residual add
            let dh1_norm = s.alloc_bytes(bt * d * 4)?;
            k.rmsnorm_bwd(
                &act.h1,
                &layer.norm2.w,
                &dn2,
                &act.rrms2,
                &dh1_norm,
                &layer.norm2.g,
                bt as u32,
                d as u32,
            )?;
            let dh1 = s.alloc_bytes(bt * d * 4)?;
            k.elem_binary(&dh, &dh1_norm, &dh1, (bt * d) as u32, 0, 0, 1)?;

            // Output projection & FlashAttention-style causal attention backward
            let attn_t = s.alloc_bytes(d * bt * 4)?;
            k.transpose_f32(&act.attn, &attn_t, bt as u32, d as u32)?;
            k.gemm_f32(&attn_t, &dh1, &layer.w_o.g, d as u32, bt as u32, d as u32)?;

            let wo_t = s.alloc_bytes(d * d * 4)?;
            k.transpose_f32(&layer.w_o.w, &wo_t, d as u32, d as u32)?;
            let dattn = s.alloc_bytes(bt * d * 4)?;
            k.gemm_f32(&dh1, &wo_t, &dattn, bt as u32, d as u32, d as u32)?;

            let dq = s.alloc_bytes(bt * d * 4)?;
            let dk = s.alloc_bytes(bt * d * 4)?;
            let dv = s.alloc_bytes(bt * d * 4)?;
            k.fill_f32(&dk, 0.0, (bt * d) as u32)?;
            k.fill_f32(&dv, 0.0, (bt * d) as u32)?;
            if let Some(lse) = &act.attn_lse {
                let _ = k.flash_attn_bwd(
                    &act.q,
                    &act.k_buf,
                    &act.v_buf,
                    &act.attn,
                    &dattn,
                    lse,
                    &dq,
                    &dk,
                    &dv,
                    bsz as u32,
                    seq as u32,
                    heads as u32,
                    hdim as u32,
                    scale,
                )?;
            } else {
                k.causal_attn_bwd(
                    &act.q,
                    &act.k_buf,
                    &act.v_buf,
                    &act.attn,
                    &dattn,
                    &dq,
                    &dk,
                    &dv,
                    bsz as u32,
                    seq as u32,
                    heads as u32,
                    hdim as u32,
                    scale,
                )?;
            }

            let n1_t = s.alloc_bytes(d * bt * 4)?;
            k.transpose_f32(&act.n1, &n1_t, bt as u32, d as u32)?;
            k.gemm_f32(&n1_t, &dq, &layer.w_q.g, d as u32, bt as u32, d as u32)?;
            k.gemm_f32(&n1_t, &dk, &layer.w_k.g, d as u32, bt as u32, d as u32)?;
            k.gemm_f32(&n1_t, &dv, &layer.w_v.g, d as u32, bt as u32, d as u32)?;

            let wq_t = s.alloc_bytes(d * d * 4)?;
            let wk_t = s.alloc_bytes(d * d * 4)?;
            let wv_t = s.alloc_bytes(d * d * 4)?;
            k.transpose_f32(&layer.w_q.w, &wq_t, d as u32, d as u32)?;
            k.transpose_f32(&layer.w_k.w, &wk_t, d as u32, d as u32)?;
            k.transpose_f32(&layer.w_v.w, &wv_t, d as u32, d as u32)?;
            let dn1 = s.alloc_bytes(bt * d * 4)?;
            let dn1_tmp = s.alloc_bytes(bt * d * 4)?;
            k.gemm_f32(&dq, &wq_t, &dn1, bt as u32, d as u32, d as u32)?;
            k.gemm_f32(&dk, &wk_t, &dn1_tmp, bt as u32, d as u32, d as u32)?;
            k.add_inplace_f32(&dn1, &dn1_tmp, (bt * d) as u32)?;
            k.gemm_f32(&dv, &wv_t, &dn1_tmp, bt as u32, d as u32, d as u32)?;
            k.add_inplace_f32(&dn1, &dn1_tmp, (bt * d) as u32)?;

            let dh_in_norm = s.alloc_bytes(bt * d * 4)?;
            k.rmsnorm_bwd(
                &act.h_in,
                &layer.norm1.w,
                &dn1,
                &act.rrms1,
                &dh_in_norm,
                &layer.norm1.g,
                bt as u32,
                d as u32,
            )?;
            let dh_next = s.alloc_bytes(bt * d * 4)?;
            k.elem_binary(&dh1, &dh_in_norm, &dh_next, (bt * d) as u32, 0, 0, 1)?;
            dh = dh_next;
        }

        // Embedding scatter-add backward
        k.embed_scatter_add(&dh, &d_in_ids, &self.emb.g, bt as u32, d as u32)?;

        let loss = d_loss.copy_to_host_f32(1)?[0];
        Ok(loss)
    }

    /// Run gradient-accumulated forward + backward over `micro_batches`, averaging all parameter
    /// gradients on GPU (`g = (1 / A) * sum_a g_a`) and returning mean cross-entropy loss.
    pub fn forward_backward_accumulated(
        &mut self,
        micro_batches: &[(&[u32], &[u32])],
    ) -> Result<f32, RuntimeError> {
        if micro_batches.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "forward_backward_accumulated requires at least 1 micro-batch".to_owned(),
            ));
        }
        if micro_batches.len() == 1 {
            let (inp, tgt) = micro_batches[0];
            return self.forward_backward_batch(inp, tgt);
        }
        let s = self.kernels.session;
        let param_lens: Vec<usize> = self.all_params().iter().map(|p| p.len).collect();
        let mut acc_bufs = Vec::with_capacity(param_lens.len());
        for &len in &param_lens {
            let buf = s.alloc_bytes(len * 4)?;
            self.kernels.fill_f32(&buf, 0.0, len as u32)?;
            acc_bufs.push(buf);
        }

        let mut loss_sum = 0.0_f64;
        for &(inp, tgt) in micro_batches {
            let loss = self.forward_backward_batch(inp, tgt)?;
            loss_sum += f64::from(loss);
            for (acc, p) in acc_bufs.iter().zip(self.all_params()) {
                self.kernels.add_inplace_f32(acc, &p.g, p.len as u32)?;
            }
        }

        let inv_a = 1.0_f32 / (micro_batches.len() as f32);
        for (acc, p) in acc_bufs.iter().zip(self.all_params()) {
            p.g.copy_from_device(acc, p.len * 4)?;
            self.kernels.scale_inplace_f32(&p.g, p.len as u32, inv_a)?;
        }
        Ok((loss_sum / (micro_batches.len() as f64)) as f32)
    }

    /// Compute the exact global L2 gradient norm on GPU via warp-shuffle reduction (zero host
    /// gradient transfer!) and clip all gradients in-place when `max_norm > 0.0 && norm > max_norm`.
    /// Returns the pre-clip global L2 norm.
    pub fn grad_l2_norm_and_clip(&self, max_norm: f32) -> Result<f32, RuntimeError> {
        let d_sum_sq = self.kernels.session.alloc_and_upload_f32(&[0.0_f32])?;
        for p in self.all_params() {
            self.kernels.l2_sum_sq_f32(&p.g, &d_sum_sq, p.len as u32)?;
        }
        let sum_sq = d_sum_sq.copy_to_host_f32(1)?[0];
        let norm = sum_sq.max(0.0).sqrt();
        if max_norm > 0.0 && norm.is_finite() && norm > max_norm {
            let scale = max_norm / (norm + 1e-6);
            for p in self.all_params() {
                self.kernels.scale_inplace_f32(&p.g, p.len as u32, scale)?;
            }
        }
        Ok(norm)
    }

    /// Infer `GpuLmConfig` directly from a `.safetensors` checkpoint's metadata & tensor shapes.
    pub fn config_from_checkpoint(
        path: &Path,
        seq_len: usize,
        batch_size: usize,
        use_twobit_tc: bool,
    ) -> Result<GpuLmConfig, RuntimeError> {
        let file = read_safetensors(path)?;
        let emb = file.tensors.get("emb").ok_or_else(|| {
            RuntimeError::InvalidArgument("checkpoint missing `emb` tensor".to_owned())
        })?;
        if emb.shape.len() != 2 {
            return Err(RuntimeError::InvalidArgument(
                "checkpoint `emb` must be 2D".to_owned(),
            ));
        }
        let vocab_size = emb.shape[0];
        let d_model = emb.shape[1];
        let num_layers = file
            .metadata
            .get("num_layers")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| {
                let mut n = 0;
                while file.tensors.contains_key(&format!("layers.{n}.norm1")) {
                    n += 1;
                }
                n
            });
        let num_experts = file
            .metadata
            .get("num_experts")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| {
                let mut e = 0;
                while file
                    .tensors
                    .contains_key(&format!("layers.0.experts.{e}.w_g"))
                {
                    e += 1;
                }
                e
            });
        let num_heads = file
            .metadata
            .get("num_heads")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(if d_model >= 256 { 4 } else { 2 });
        let d_expert = file
            .metadata
            .get("d_expert")
            .and_then(|s| s.parse::<usize>().ok())
            .or_else(|| {
                file.tensors
                    .get("layers.0.experts.0.w_g")
                    .and_then(|t| t.shape.get(1).copied())
            })
            .unwrap_or(d_model);
        Ok(GpuLmConfig {
            vocab_size,
            d_model,
            num_layers,
            num_heads,
            num_experts,
            top_k: 2,
            d_expert,
            seq_len,
            batch_size,
            use_twobit_tc,
        })
    }

    /// Save model weights, full AdamW `(m, v)` optimizer states, step counter, and extra metadata
    /// into a single HuggingFace-compatible `.safetensors` file (100% compatible with `strata sample`
    /// and `strata chat`, while enabling bit-exact training `--resume`!).
    pub fn save_full_checkpoint(
        &self,
        path: &Path,
        extra_meta: &BTreeMap<String, String>,
    ) -> Result<(), RuntimeError> {
        let mut tensors = BTreeMap::new();
        for p in self.all_params() {
            let vals = p.w.copy_to_host_f32(p.len)?;
            tensors.insert(
                p.name.clone(),
                SafeTensorEntry::from_f32(p.shape.clone(), &vals),
            );
            let m_vals = p.m.copy_to_host_f32(p.len)?;
            tensors.insert(
                format!("optim.{}.m", p.name),
                SafeTensorEntry::from_f32(p.shape.clone(), &m_vals),
            );
            let v_vals = p.v.copy_to_host_f32(p.len)?;
            tensors.insert(
                format!("optim.{}.v", p.name),
                SafeTensorEntry::from_f32(p.shape.clone(), &v_vals),
            );
        }
        let mut meta = extra_meta.clone();
        meta.insert("format".to_owned(), "strata-v5.0-full".to_owned());
        meta.insert("step".to_owned(), self.step.to_string());
        meta.insert("d_model".to_owned(), self.cfg.d_model.to_string());
        meta.insert("num_layers".to_owned(), self.cfg.num_layers.to_string());
        meta.insert("num_heads".to_owned(), self.cfg.num_heads.to_string());
        meta.insert("num_experts".to_owned(), self.cfg.num_experts.to_string());
        meta.insert("d_expert".to_owned(), self.cfg.d_expert.to_string());
        meta.insert("vocab_size".to_owned(), self.cfg.vocab_size.to_string());
        write_safetensors(path, &tensors, &meta)
    }

    /// Restore model weights, AdamW `(m, v)` optimizer states (when present), and step counter
    /// losslessly into GPU VRAM, returning the checkpoint's metadata map.
    pub fn load_full_checkpoint(
        &mut self,
        path: &Path,
    ) -> Result<BTreeMap<String, String>, RuntimeError> {
        let file = read_safetensors(path)?;
        if let Some(st) = file.metadata.get("step")
            && let Ok(parsed) = st.parse::<u32>()
        {
            self.step = parsed;
        }
        for p in self.all_params() {
            let entry = file.tensors.get(&p.name).ok_or_else(|| {
                RuntimeError::InvalidArgument(format!(
                    "checkpoint missing required tensor `{}`",
                    p.name
                ))
            })?;
            if entry.shape != p.shape {
                return Err(RuntimeError::InvalidArgument(format!(
                    "checkpoint tensor `{}` shape mismatch: expected {:?}, got {:?}",
                    p.name, p.shape, entry.shape
                )));
            }
            p.w.copy_from_host_f32(&entry.as_f32_vec()?)?;
            if let Some(m_ent) = file.tensors.get(&format!("optim.{}.m", p.name)) {
                p.m.copy_from_host_f32(&m_ent.as_f32_vec()?)?;
            }
            if let Some(v_ent) = file.tensors.get(&format!("optim.{}.v", p.name)) {
                p.v.copy_from_host_f32(&v_ent.as_f32_vec()?)?;
            }
        }
        Ok(file.metadata)
    }

    /// Run an in-place GPU AdamW step across every parameter in persistent VRAM (ZERO host sync).
    pub fn optimizer_step(&mut self, lr: f32, wd: f32) -> Result<(), RuntimeError> {
        self.step = self.step.saturating_add(1);
        let step = self.step;
        let k = &self.kernels;
        let apply = |p: &GpuParam| k.adamw_step(&p.w, &p.g, &p.m, &p.v, p.len as u32, lr, wd, step);
        apply(&self.emb)?;
        for layer in &self.layers {
            apply(&layer.norm1)?;
            apply(&layer.w_q)?;
            apply(&layer.w_k)?;
            apply(&layer.w_v)?;
            apply(&layer.w_o)?;
            apply(&layer.norm2)?;
            apply(&layer.w_router)?;
            for exp in &layer.experts {
                apply(&exp.w_g)?;
                apply(&exp.w_u)?;
                apply(&exp.w_d)?;
            }
        }
        apply(&self.norm_f)?;
        apply(&self.w_lm)?;
        Ok(())
    }

    /// Train for `steps` steps on a real `TokenDataset` natively on the GPU, measuring real wall
    /// time, tokens/sec, peak VRAM, and per-step cross-entropy loss.
    pub fn train_steps(
        &mut self,
        dataset: &TokenDataset,
        steps: usize,
        lr: f32,
        wd: f32,
    ) -> Result<TrainReport, RuntimeError> {
        let mut losses = Vec::with_capacity(steps);
        let tokens_per_step = self.cfg.batch_size * self.cfg.seq_len;
        let t0 = Instant::now();
        for s_idx in 0..steps {
            let (inputs, targets) =
                dataset.sample_batch(s_idx, self.cfg.batch_size, self.cfg.seq_len)?;
            let loss = self.forward_backward_batch(&inputs, &targets)?;
            self.optimizer_step(lr, wd)?;
            losses.push(loss);
        }
        self.kernels.session.synchronize()?;
        let elapsed_secs = t0.elapsed().as_secs_f64().max(1e-9);
        let tokens_per_sec = (steps * tokens_per_step) as f64 / elapsed_secs;
        Ok(TrainReport {
            device: self.kernels.session.device.to_string(),
            total_params: self.cfg.total_params(),
            steps,
            tokens_per_step,
            losses,
            elapsed_secs,
            tokens_per_sec,
            peak_vram_bytes: self.kernels.session.peak_vram_bytes(),
        })
    }

    /// Prove step-1 GPU forward loss AND every parameter gradient match the independent CPU oracle!
    pub fn verify_step1_cpu_parity(
        &mut self,
        inputs: &[u32],
        targets: &[u32],
    ) -> Result<ParityReport, RuntimeError> {
        let weights = self.download_weights()?;
        let gpu_loss = self.forward_backward_batch(inputs, targets)?;
        let gpu_grads = self.download_grads()?;
        let (cpu_loss, cpu_grads) =
            cpu_reference_forward_backward(&self.cfg, &weights, inputs, targets);

        let mut max_grad_diff = 0.0_f32;
        for (name, cg) in &cpu_grads {
            let gg = gpu_grads.get(name).ok_or_else(|| {
                RuntimeError::InvalidArgument(format!("missing GPU grad `{name}`"))
            })?;
            for (&a, &b) in gg.iter().zip(cg) {
                let d = (a - b).abs();
                if d > max_grad_diff {
                    max_grad_diff = d;
                }
            }
        }
        Ok(ParityReport {
            gpu_loss,
            cpu_loss,
            loss_abs_diff: (gpu_loss - cpu_loss).abs(),
            max_grad_abs_diff: max_grad_diff,
        })
    }

    /// Save all model weights & metadata into a HuggingFace-compatible `.safetensors` file.
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), RuntimeError> {
        let mut tensors = BTreeMap::new();
        for p in self.all_params() {
            let vals = p.w.copy_to_host_f32(p.len)?;
            tensors.insert(
                p.name.clone(),
                SafeTensorEntry::from_f32(p.shape.clone(), &vals),
            );
        }
        let mut meta = BTreeMap::new();
        meta.insert("format".to_owned(), "strata-v2.0".to_owned());
        meta.insert("step".to_owned(), self.step.to_string());
        meta.insert("d_model".to_owned(), self.cfg.d_model.to_string());
        meta.insert("num_layers".to_owned(), self.cfg.num_layers.to_string());
        meta.insert("num_heads".to_owned(), self.cfg.num_heads.to_string());
        meta.insert("num_experts".to_owned(), self.cfg.num_experts.to_string());
        meta.insert("d_expert".to_owned(), self.cfg.d_expert.to_string());
        meta.insert("vocab_size".to_owned(), self.cfg.vocab_size.to_string());
        write_safetensors(path, &tensors, &meta)
    }

    /// Load model weights & step metadata losslessly from a `.safetensors` file directly into GPU VRAM.
    pub fn load_checkpoint(&mut self, path: &Path) -> Result<(), RuntimeError> {
        let file = read_safetensors(path)?;
        if let Some(st) = file.metadata.get("step")
            && let Ok(parsed) = st.parse::<u32>()
        {
            self.step = parsed;
        }
        for p in self.all_params() {
            let entry = file.tensors.get(&p.name).ok_or_else(|| {
                RuntimeError::InvalidArgument(format!(
                    "checkpoint missing required tensor `{}`",
                    p.name
                ))
            })?;
            if entry.shape != p.shape {
                return Err(RuntimeError::InvalidArgument(format!(
                    "checkpoint tensor `{}` shape mismatch: expected {:?}, got {:?}",
                    p.name, p.shape, entry.shape
                )));
            }
            let vals = entry.as_f32_vec()?;
            p.w.copy_from_host_f32(&vals)?;
        }
        Ok(())
    }

    fn zero_grads(&self) -> Result<(), RuntimeError> {
        for p in self.all_params() {
            self.kernels.fill_f32(&p.g, 0.0, p.len as u32)?;
        }
        Ok(())
    }

    fn all_params(&self) -> Vec<&GpuParam> {
        let mut out = Vec::new();
        out.push(&self.emb);
        for l in &self.layers {
            out.push(&l.norm1);
            out.push(&l.w_q);
            out.push(&l.w_k);
            out.push(&l.w_v);
            out.push(&l.w_o);
            out.push(&l.norm2);
            out.push(&l.w_router);
            for e in &l.experts {
                out.push(&e.w_g);
                out.push(&e.w_u);
                out.push(&e.w_d);
            }
        }
        out.push(&self.norm_f);
        out.push(&self.w_lm);
        out
    }

    fn download_weights(&self) -> Result<BTreeMap<String, Vec<f32>>, RuntimeError> {
        let mut out = BTreeMap::new();
        for p in self.all_params() {
            out.insert(p.name.clone(), p.w.copy_to_host_f32(p.len)?);
        }
        Ok(out)
    }

    fn download_grads(&self) -> Result<BTreeMap<String, Vec<f32>>, RuntimeError> {
        let mut out = BTreeMap::new();
        for p in self.all_params() {
            out.insert(p.name.clone(), p.g.copy_to_host_f32(p.len)?);
        }
        Ok(out)
    }
}

fn alloc_param(
    session: &CudaSession,
    name: &str,
    shape: Vec<usize>,
    init: &[f32],
) -> Result<GpuParam, RuntimeError> {
    let len = init.len();
    let zeros = vec![0.0_f32; len];
    Ok(GpuParam {
        name: name.to_owned(),
        shape,
        len,
        w: session.alloc_and_upload_f32(init)?,
        g: session.alloc_and_upload_f32(&zeros)?,
        m: session.alloc_and_upload_f32(&zeros)?,
        v: session.alloc_and_upload_f32(&zeros)?,
    })
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_uniform_signed(&mut self) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

fn init_normal(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            // Irwin-Hall approximate normal (mean 0, unit std)
            let s =
                rng.next_uniform_signed() + rng.next_uniform_signed() + rng.next_uniform_signed();
            s * scale * 0.577_350_26
        })
        .collect()
}

fn init_ternary_master(rng: &mut SplitMix64, len: usize, max_abs: f32) -> Vec<f32> {
    (0..len)
        .map(|_| rng.next_uniform_signed() * max_abs)
        .collect()
}
