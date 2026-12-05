//! Milestone 32 — Intelligent Live-VRAM Execution Planner (`strata-opt`).
//!
//! Given a model's parameter/teacher/activation profile and live `free_vram_bytes` probed from
//! the physical GPU (`cuMemGetInfo_v2`), solves for the highest-throughput legal execution plan
//! fitting under `safety_fraction * free_vram_bytes`: choosing optimal `micro_batch_size`,
//! `grad_accum_steps`, selective activation checkpointing, and teacher weight precision
//! (`FP32`, `FP16/BF16`, `TwoBitFast 2.0 bpw`, or `BitcosSparse ~1.35 bpw`).

use std::fmt;

/// Storage representation for non-differentiable teacher networks (EMA Teacher / Frozen Gram Teacher).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TeacherStorageMode {
    Fp32,
    Fp16Bf16,
    TwoBitFast,
    BitcosSparse,
}

impl TeacherStorageMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16Bf16 => "fp16_bf16",
            Self::TwoBitFast => "twobit_2.0bpw",
            Self::BitcosSparse => "bitcos_1.35bpw",
        }
    }

    /// Average bytes per parameter for this teacher storage mode.
    #[must_use]
    pub const fn bytes_per_param(self) -> f64 {
        match self {
            Self::Fp32 => 4.0,
            Self::Fp16Bf16 => 2.0,
            Self::TwoBitFast => 0.25,
            Self::BitcosSparse => 0.17, // ~1.36 bpw average at 65% sparsity
        }
    }

    /// Relative throughput multiplier (accounts for decompression vs bandwidth savings).
    #[must_use]
    pub const fn throughput_factor(self) -> f64 {
        match self {
            Self::Fp32 => 0.90,
            Self::Fp16Bf16 => 1.00,
            Self::TwoBitFast => 0.98,
            Self::BitcosSparse => 0.95,
        }
    }
}

/// Selective activation checkpointing hierarchy ordered from cheapest to most expensive recompute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointPolicy {
    /// Retain all forward activations (zero recompute overhead).
    None,
    /// Recompute lightweight elementwise Norm + 2D RoPE on backward.
    RecomputeNormRope,
    /// Recompute Norm + RoPE + SwiGLU/GELU MLP activations.
    RecomputeNormRopeMlp,
    /// Recompute Norm + RoPE + MLP + FlashAttention LSE-recomputed scores.
    RecomputeNormRopeMlpAttn,
    /// Full transformer-block activation checkpointing (keep only block entry residuals).
    FullBlockCheckpoint,
}

impl CheckpointPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::RecomputeNormRope => "recompute_norm_rope",
            Self::RecomputeNormRopeMlp => "recompute_norm_rope_mlp",
            Self::RecomputeNormRopeMlpAttn => "recompute_norm_rope_mlp_attn",
            Self::FullBlockCheckpoint => "full_block_checkpoint",
        }
    }

    /// Relative training step throughput multiplier after accounting for backward recompute cost.
    #[must_use]
    pub const fn throughput_factor(self) -> f64 {
        match self {
            Self::None => 1.00,
            Self::RecomputeNormRope => 0.98,
            Self::RecomputeNormRopeMlp => 0.92,
            Self::RecomputeNormRopeMlpAttn => 0.87,
            Self::FullBlockCheckpoint => 0.78,
        }
    }
}

/// Exact parameter, teacher, and per-sample activation memory profile for a training workload.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelMemorySpec {
    pub name: String,
    pub student_params: u64,
    pub ema_teacher_params: u64,
    pub gram_teacher_params: u64,
    /// Prototype/LM head parameters (e.g., 65,536 prototypes × D) held in FP32.
    pub head_params: u64,
    pub num_layers: u32,
    /// Per-sample, per-layer activation bytes broken down by recomputation tier.
    pub act_norm_rope_bytes_per_sample_layer: u64,
    pub act_mlp_bytes_per_sample_layer: u64,
    pub act_attn_bytes_per_sample_layer: u64,
    pub act_residual_bytes_per_sample_layer: u64,
    /// Fixed scratch / CUDA workspace / chunked-loss buffer bytes.
    pub fixed_workspace_bytes: u64,
    /// Extra per-sample workspace bytes (e.g. packed crop embeddings / gradient scratch).
    pub per_sample_workspace_bytes: u64,
    pub target_global_batch: u32,
    pub min_micro_batch: u32,
    pub max_micro_batch: u32,
    /// Whether the frozen Gram teacher is permitted to use sub-byte `BitcosSparse` compression.
    pub allow_subbyte_gram_teacher: bool,
    /// Whether student weights use mixed-precision FP16/BF16 activations+grads with FP32 master+AdamW.
    pub mixed_precision_student: bool,
}

impl ModelMemorySpec {
    /// Exact DINOv3 ViT-B/16 specification:
    /// 86M Student + 86M EMA Teacher + 86M Frozen Gram Teacher = 258M total backbone params,
    /// plus 65,536-prototype DINO & iBOT heads (projected dim 256 -> 16.8M head params),
    /// 2 global 224x224 crops (201 tokens each) + 8 local 96x96 crops (41 tokens each) = 730 tokens/img!
    #[must_use]
    pub fn dinov3_vit_b16(target_global_batch: u32) -> Self {
        let backbone_params: u64 = 86_000_000;
        let head_params: u64 = 65_536 * 256; // 16.78M prototype head params
        let tokens_per_img: u64 = 2 * 201 + 8 * 41; // 730 packed tokens/img (zero padding!)
        let d: u64 = 768;
        let mlp_h: u64 = 3072;
        let elem: u64 = 2; // FP16/BF16 packed activations
        Self {
            name: "DINOv3-ViT-B/16 (258M total + 65k heads, 2G+8L crops)".to_owned(),
            student_params: backbone_params,
            ema_teacher_params: backbone_params,
            gram_teacher_params: backbone_params,
            head_params,
            num_layers: 12,
            // Norm + RoPE scratch per layer per image: 2 * tokens * D * 2B
            act_norm_rope_bytes_per_sample_layer: 2 * tokens_per_img * d * elem,
            // MLP intermediate (SwiGLU/GELU) per layer per image: 2 * tokens * 3072 * 2B
            act_mlp_bytes_per_sample_layer: 2 * tokens_per_img * mlp_h * elem,
            // FlashAttention Q/K/V + LSE (O(N), NOT O(N^2)!): 3 * tokens * D * 2B
            act_attn_bytes_per_sample_layer: 3 * tokens_per_img * d * elem,
            // Block input residual tensor saved at layer boundary: tokens * D * 2B
            act_residual_bytes_per_sample_layer: tokens_per_img * d * elem,
            // Chunked 65k prototype SRAM/HBM scratch + CUDA driver/cuBLAS workspace (~256 MiB)
            fixed_workspace_bytes: 256 * 1024 * 1024,
            // Raw uint8 image + packed token embeddings + Gram patch features per image (~12 MiB)
            per_sample_workspace_bytes: 12 * 1024 * 1024,
            target_global_batch,
            min_micro_batch: 1,
            max_micro_batch: target_global_batch.clamp(1, 64),
            allow_subbyte_gram_teacher: true,
            mixed_precision_student: true,
        }
    }
}

/// Complete, verified VRAM-budgeted execution plan emitted by `plan_vram_execution`.
#[derive(Debug, Clone, PartialEq)]
pub struct VramExecutionPlan {
    pub model_name: String,
    pub free_vram_bytes: u64,
    pub budget_vram_bytes: u64,
    pub micro_batch_size: u32,
    pub grad_accum_steps: u32,
    pub checkpoint_policy: CheckpointPolicy,
    pub ema_teacher_storage: TeacherStorageMode,
    pub gram_teacher_storage: TeacherStorageMode,
    pub student_weights_bytes: u64,
    pub student_grads_bytes: u64,
    pub optimizer_state_bytes: u64,
    pub ema_teacher_bytes: u64,
    pub gram_teacher_bytes: u64,
    pub activations_bytes: u64,
    pub workspace_bytes: u64,
    pub total_vram_bytes: u64,
    pub estimated_throughput_score: f64,
}

impl VramExecutionPlan {
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"model\":\"{}\",\"free_vram_mib\":{:.1},\"budget_vram_mib\":{:.1},\"total_vram_mib\":{:.1},\"micro_batch_size\":{},\"grad_accum_steps\":{},\"checkpoint_policy\":\"{}\",\"ema_teacher_storage\":\"{}\",\"gram_teacher_storage\":\"{}\",\"student_weights_mib\":{:.1},\"optimizer_state_mib\":{:.1},\"ema_teacher_mib\":{:.1},\"gram_teacher_mib\":{:.1},\"activations_mib\":{:.1},\"workspace_mib\":{:.1}}}",
            self.model_name.replace('"', "\\\""),
            self.free_vram_bytes as f64 / (1024.0 * 1024.0),
            self.budget_vram_bytes as f64 / (1024.0 * 1024.0),
            self.total_vram_bytes as f64 / (1024.0 * 1024.0),
            self.micro_batch_size,
            self.grad_accum_steps,
            self.checkpoint_policy.as_str(),
            self.ema_teacher_storage.as_str(),
            self.gram_teacher_storage.as_str(),
            self.student_weights_bytes as f64 / (1024.0 * 1024.0),
            self.optimizer_state_bytes as f64 / (1024.0 * 1024.0),
            self.ema_teacher_bytes as f64 / (1024.0 * 1024.0),
            self.gram_teacher_bytes as f64 / (1024.0 * 1024.0),
            self.activations_bytes as f64 / (1024.0 * 1024.0),
            self.workspace_bytes as f64 / (1024.0 * 1024.0),
        )
    }
}

impl fmt::Display for VramExecutionPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mib = |b: u64| (b as f64) / (1024.0 * 1024.0);
        writeln!(f, "VRAM Execution Plan: {}", self.model_name)?;
        writeln!(
            f,
            "  Budget / Peak   : {:.1} MiB / {:.1} MiB (live free: {:.1} MiB)",
            mib(self.total_vram_bytes),
            mib(self.budget_vram_bytes),
            mib(self.free_vram_bytes)
        )?;
        writeln!(
            f,
            "  Batching        : micro_batch={} x grad_accum={}",
            self.micro_batch_size, self.grad_accum_steps
        )?;
        writeln!(
            f,
            "  Checkpointing   : {} | EMA Teacher: {} ({:.1} MiB) | Gram Teacher: {} ({:.1} MiB)",
            self.checkpoint_policy.as_str(),
            self.ema_teacher_storage.as_str(),
            mib(self.ema_teacher_bytes),
            self.gram_teacher_storage.as_str(),
            mib(self.gram_teacher_bytes),
        )?;
        write!(
            f,
            "  Breakdown       : StudentW={:.1} Grads={:.1} Optim={:.1} Act={:.1} Scratch={:.1} MiB",
            mib(self.student_weights_bytes),
            mib(self.student_grads_bytes),
            mib(self.optimizer_state_bytes),
            mib(self.activations_bytes),
            mib(self.workspace_bytes),
        )
    }
}

fn activation_bytes_for_policy(spec: &ModelMemorySpec, mb: u32, policy: CheckpointPolicy) -> u64 {
    let layers = u64::from(spec.num_layers);
    let mbu = u64::from(mb);
    let per_layer_sample = match policy {
        CheckpointPolicy::None => {
            spec.act_norm_rope_bytes_per_sample_layer
                + spec.act_mlp_bytes_per_sample_layer
                + spec.act_attn_bytes_per_sample_layer
                + spec.act_residual_bytes_per_sample_layer
        }
        CheckpointPolicy::RecomputeNormRope => {
            spec.act_mlp_bytes_per_sample_layer
                + spec.act_attn_bytes_per_sample_layer
                + spec.act_residual_bytes_per_sample_layer
        }
        CheckpointPolicy::RecomputeNormRopeMlp => {
            spec.act_attn_bytes_per_sample_layer + spec.act_residual_bytes_per_sample_layer
        }
        CheckpointPolicy::RecomputeNormRopeMlpAttn => spec.act_residual_bytes_per_sample_layer,
        CheckpointPolicy::FullBlockCheckpoint => {
            // Keep only layer input residuals + peak single-layer recompute working set.
            spec.act_residual_bytes_per_sample_layer
        }
    };
    let peak_single_layer = spec.act_norm_rope_bytes_per_sample_layer
        + spec.act_mlp_bytes_per_sample_layer
        + spec.act_attn_bytes_per_sample_layer;
    match policy {
        CheckpointPolicy::FullBlockCheckpoint => mbu.saturating_mul(
            layers
                .saturating_mul(per_layer_sample)
                .saturating_add(peak_single_layer),
        ),
        _ => mbu.saturating_mul(layers.saturating_mul(per_layer_sample)),
    }
}

/// Automatically solve for the highest-throughput legal execution plan fitting within
/// `safety_fraction * free_vram_bytes` (e.g., `0.90`).
pub fn plan_vram_execution(
    spec: &ModelMemorySpec,
    free_vram_bytes: u64,
    safety_fraction: f64,
) -> Result<VramExecutionPlan, String> {
    let cap_frac = safety_fraction.clamp(0.50, 0.98);
    let budget = ((free_vram_bytes as f64) * cap_frac) as u64;
    let total_trainable = spec.student_params.saturating_add(spec.head_params);
    // Mixed precision: FP32 master weights (4B) + FP16/BF16 grads (2B) + FP32 AdamW m/v (8B) = 14B/param.
    // Full FP32: 4B + 4B + 8B = 16B/param.
    let student_weights_bytes = total_trainable.saturating_mul(4);
    let student_grads_bytes =
        total_trainable.saturating_mul(if spec.mixed_precision_student { 2 } else { 4 });
    let optimizer_state_bytes = total_trainable.saturating_mul(8);

    let policies = [
        CheckpointPolicy::None,
        CheckpointPolicy::RecomputeNormRope,
        CheckpointPolicy::RecomputeNormRopeMlp,
        CheckpointPolicy::RecomputeNormRopeMlpAttn,
        CheckpointPolicy::FullBlockCheckpoint,
    ];
    let ema_modes: &[TeacherStorageMode] = if spec.ema_teacher_params == 0 {
        &[TeacherStorageMode::Fp16Bf16]
    } else {
        &[TeacherStorageMode::Fp16Bf16, TeacherStorageMode::Fp32]
    };
    let gram_modes: &[TeacherStorageMode] = if spec.gram_teacher_params == 0 {
        &[TeacherStorageMode::Fp16Bf16]
    } else if spec.allow_subbyte_gram_teacher {
        &[
            TeacherStorageMode::Fp16Bf16,
            TeacherStorageMode::TwoBitFast,
            TeacherStorageMode::BitcosSparse,
        ]
    } else {
        &[TeacherStorageMode::Fp16Bf16, TeacherStorageMode::Fp32]
    };

    let mut best: Option<VramExecutionPlan> = None;

    for mb in spec.min_micro_batch.max(1)..=spec.max_micro_batch.max(1) {
        // Favor micro-batches that cleanly divide target global batch or power-of-two batch sizes.
        if mb > 4 && !mb.is_multiple_of(2) && !spec.target_global_batch.is_multiple_of(mb) {
            continue;
        }
        let grad_accum = spec.target_global_batch.div_ceil(mb).max(1);
        let workspace_bytes = spec.fixed_workspace_bytes.saturating_add(
            spec.per_sample_workspace_bytes
                .saturating_mul(u64::from(mb)),
        );

        for &policy in &policies {
            let act_bytes = activation_bytes_for_policy(spec, mb, policy);
            for &ema_mode in ema_modes {
                let ema_bytes =
                    ((spec.ema_teacher_params as f64) * ema_mode.bytes_per_param()) as u64;
                for &gram_mode in gram_modes {
                    let gram_bytes =
                        ((spec.gram_teacher_params as f64) * gram_mode.bytes_per_param()) as u64;
                    let total = student_weights_bytes
                        .saturating_add(student_grads_bytes)
                        .saturating_add(optimizer_state_bytes)
                        .saturating_add(ema_bytes)
                        .saturating_add(gram_bytes)
                        .saturating_add(act_bytes)
                        .saturating_add(workspace_bytes);
                    if total > budget {
                        continue;
                    }

                    // Batch saturation curve: larger micro-batch amortizes kernel launch & weight reads
                    // until Tensor Cores saturate around mb >= 16.
                    let batch_util = 1.0 - (-f64::from(mb) / 6.0).exp();
                    let accum_penalty =
                        1.0 / (1.0 + 0.02 * f64::from(grad_accum.saturating_sub(1)));
                    let score = batch_util
                        * accum_penalty
                        * policy.throughput_factor()
                        * ema_mode.throughput_factor()
                        * gram_mode.throughput_factor();

                    let candidate = VramExecutionPlan {
                        model_name: spec.name.clone(),
                        free_vram_bytes,
                        budget_vram_bytes: budget,
                        micro_batch_size: mb,
                        grad_accum_steps: grad_accum,
                        checkpoint_policy: policy,
                        ema_teacher_storage: ema_mode,
                        gram_teacher_storage: gram_mode,
                        student_weights_bytes,
                        student_grads_bytes,
                        optimizer_state_bytes,
                        ema_teacher_bytes: ema_bytes,
                        gram_teacher_bytes: gram_bytes,
                        activations_bytes: act_bytes,
                        workspace_bytes,
                        total_vram_bytes: total,
                        estimated_throughput_score: score,
                    };
                    if best.as_ref().is_none_or(|b| {
                        candidate.estimated_throughput_score > b.estimated_throughput_score
                    }) {
                        best = Some(candidate);
                    }
                }
            }
        }
    }

    best.ok_or_else(|| {
        format!(
            "no legal VRAM execution plan fits `{}` inside {:.1} MiB budget (free {:.1} MiB)",
            spec.name,
            budget as f64 / (1024.0 * 1024.0),
            free_vram_bytes as f64 / (1024.0 * 1024.0),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dinov3_vit_b16_258m_fits_comfortably_inside_8gib_rtx_2070_super() {
        let spec = ModelMemorySpec::dinov3_vit_b16(32);
        // Simulate 7.2 GiB live free VRAM on an 8 GiB RTX 2070 SUPER (90% cap = 6.48 GiB).
        let free_vram = (7.2 * 1024.0 * 1024.0 * 1024.0) as u64;
        let plan = plan_vram_execution(&spec, free_vram, 0.90).expect("must fit 8 GiB GPU");
        assert!(plan.total_vram_bytes <= plan.budget_vram_bytes);
        assert!(
            plan.micro_batch_size >= 8,
            "expected healthy micro-batch >= 8 on 8 GiB GPU, got {}",
            plan.micro_batch_size
        );
        assert!(plan.to_json().contains("DINOv3-ViT-B/16"));
    }

    #[test]
    fn tight_vram_engages_checkpointing_and_subbyte_gram_teacher() {
        let spec = ModelMemorySpec::dinov3_vit_b16(32);
        // Very tight 2.6 GiB free VRAM forces BitcosSparse Gram Teacher + checkpointing!
        let tight = (2.6 * 1024.0 * 1024.0 * 1024.0) as u64;
        let plan = plan_vram_execution(&spec, tight, 0.92).expect("must fit tight VRAM");
        assert!(plan.total_vram_bytes <= plan.budget_vram_bytes);
        assert_ne!(plan.checkpoint_policy, CheckpointPolicy::None);
        assert!(matches!(
            plan.gram_teacher_storage,
            TeacherStorageMode::TwoBitFast | TeacherStorageMode::BitcosSparse
        ));
    }
}
