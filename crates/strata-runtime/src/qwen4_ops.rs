#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 49 — Safe Typed Rust Launchers for Qwen4-35B-A3B Core Decode & Parallel-Verify
//! PTX Kernels (4-Stream Gated Residual, 256-Expert Top-8 Router, Gated DeltaNet + Rollback,
//! QSA + FP8 Indexer + Paged NVFP4 KV Cache, and Layer-2 Engram Fusion).

use std::ffi::c_void;

use crate::gpu_ops::GpuKernelLib;
use crate::{CuDevicePtr, RuntimeError};

/// Arguments for `qwen4_gated_resid_rmsnorm_async`.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4GatedResidArgs {
    pub h_streams: CuDevicePtr,
    pub stream_alpha: CuDevicePtr,
    pub rms_w: CuDevicePtr,
    pub w_down: CuDevicePtr,
    pub w_up: CuDevicePtr,
    pub sublayer_out: CuDevicePtr,
    pub x_norm_out: CuDevicePtr,
    pub h_streams_out: CuDevicePtr,
    pub m_tokens: u32,
    pub d_model: u32,
    pub rank: u32,
    pub eps: f32,
}

/// Arguments for `qwen4_moe_prologue_top8_async`.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4MoePrologueArgs {
    pub h_streams: CuDevicePtr,
    pub stream_alpha: CuDevicePtr,
    pub rms_w: CuDevicePtr,
    pub w_router_t: CuDevicePtr,
    pub x_norm_out: CuDevicePtr,
    pub top_ids_out: CuDevicePtr,
    pub top_weights_out: CuDevicePtr,
    pub m_tokens: u32,
    pub d_model: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub eps: f32,
}

/// Arguments for `qwen4_engram_fuse_async`.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4EngramFuseArgs {
    pub engram_rows_f16: CuDevicePtr,
    pub head_w: CuDevicePtr,
    pub w_proj: CuDevicePtr,
    pub conv_state: CuDevicePtr,
    pub conv_w: CuDevicePtr,
    pub gate_w: CuDevicePtr,
    pub h_resid: CuDevicePtr,
    pub m_tokens: u32,
    pub d_model: u32,
    pub d_engram: u32,
}

/// Arguments for `qwen4_deltanet_conv_qknorm_async`.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4DeltaNetConvArgs {
    pub q_raw: CuDevicePtr,
    pub k_raw: CuDevicePtr,
    pub v_raw: CuDevicePtr,
    pub conv_w_q: CuDevicePtr,
    pub conv_w_k: CuDevicePtr,
    pub conv_w_v: CuDevicePtr,
    pub conv_q_ring: CuDevicePtr,
    pub conv_k_ring: CuDevicePtr,
    pub conv_v_ring: CuDevicePtr,
    pub src_slots: CuDevicePtr,
    pub dst_slots: CuDevicePtr,
    pub q_out: CuDevicePtr,
    pub k_out: CuDevicePtr,
    pub v_out: CuDevicePtr,
    pub m_tokens: u32,
    pub n_v_heads: u32,
    pub n_qk_heads: u32,
    pub eps: f32,
}

/// Arguments for `qwen4_deltanet_recurrence_async`.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4DeltaNetRecurrenceArgs {
    pub q: CuDevicePtr,
    pub k: CuDevicePtr,
    pub v: CuDevicePtr,
    pub a_raw: CuDevicePtr,
    pub b_raw: CuDevicePtr,
    pub s_ring: CuDevicePtr,
    pub src_slots: CuDevicePtr,
    pub dst_slots: CuDevicePtr,
    pub y_out: CuDevicePtr,
    pub m_tokens: u32,
    pub n_v_heads: u32,
    pub n_qk_heads: u32,
}

/// Arguments for `qwen4_deltanet_copy_slot_async`.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4DeltaNetCopySlotArgs {
    pub s_ring: CuDevicePtr,
    pub conv_q_ring: CuDevicePtr,
    pub conv_k_ring: CuDevicePtr,
    pub conv_v_ring: CuDevicePtr,
    pub src_slot_ptr: CuDevicePtr,
    pub src_slot_imm: u32,
    pub dst_slot: u32,
    pub n_v_heads: u32,
    pub n_qk_heads: u32,
}

/// Arguments for `qwen4_rope64_nvfp4_kv_append_async`.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4RopeNvfp4AppendArgs {
    pub q_in: CuDevicePtr,
    pub k_in: CuDevicePtr,
    pub v_in: CuDevicePtr,
    pub inv_freq: CuDevicePtr,
    pub positions: CuDevicePtr,
    pub write_block_ids: CuDevicePtr,
    pub write_slot_ids: CuDevicePtr,
    pub q_out: CuDevicePtr,
    pub k_rot_out: CuDevicePtr,
    pub k_cache_q: CuDevicePtr,
    pub k_cache_scale: CuDevicePtr,
    pub v_cache_q: CuDevicePtr,
    pub v_cache_scale: CuDevicePtr,
    pub m_tokens: u32,
    pub n_q_heads: u32,
    pub n_kv_heads: u32,
}

/// Arguments for `qwen4_qsa_flash_decode_nvfp4_async`.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4QsaFlashDecodeArgs {
    pub q: CuDevicePtr,
    pub k_cache_q: CuDevicePtr,
    pub k_cache_scale: CuDevicePtr,
    pub v_cache_q: CuDevicePtr,
    pub v_cache_scale: CuDevicePtr,
    pub selected_blocks: CuDevicePtr,
    pub page_table: CuDevicePtr,
    pub k_cur: CuDevicePtr,
    pub v_cur: CuDevicePtr,
    pub tree_mask: CuDevicePtr,
    pub partial_o: CuDevicePtr,
    pub partial_m: CuDevicePtr,
    pub partial_l: CuDevicePtr,
    pub out: CuDevicePtr,
    pub m_tokens: u32,
    pub n_q_heads: u32,
    pub n_kv_heads: u32,
    pub k_sel: u32,
    pub n_splits: u32,
    pub scale: f32,
}

/// Arguments for `qwen4_moe_build_expert_union_async` (M50).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4ExpertUnionArgs {
    pub top_ids: CuDevicePtr,
    pub top_weights: CuDevicePtr,
    pub union_expert_ids: CuDevicePtr,
    pub bucket_offsets: CuDevicePtr,
    pub bucket_tok_ids: CuDevicePtr,
    pub bucket_weights: CuDevicePtr,
    pub num_union_out: CuDevicePtr,
    pub m_tokens: u32,
    pub top_k: u32,
    pub n_experts: u32,
    pub shared_expert_id: u32,
}

/// Arguments for `qwen4_w4a16_moe_gate_up_swiglu_async` (M50).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4W4MoEGateUpArgs {
    pub x: CuDevicePtr,
    pub w_gate_q: CuDevicePtr,
    pub w_gate_s: CuDevicePtr,
    pub w_up_q: CuDevicePtr,
    pub w_up_s: CuDevicePtr,
    pub union_expert_ids: CuDevicePtr,
    pub bucket_offsets: CuDevicePtr,
    pub bucket_tok_ids: CuDevicePtr,
    pub num_union_ptr: CuDevicePtr,
    pub h_out: CuDevicePtr,
    pub d_model: u32,
    pub i_dim: u32,
    pub num_union_imm: u32,
}

/// Arguments for `qwen4_w4a16_w5_moe_down_scatter_async` (M50).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4W4MoEDownArgs {
    pub h_in: CuDevicePtr,
    pub w_down_q: CuDevicePtr,
    pub w_down_hi: CuDevicePtr,
    pub w_down_s: CuDevicePtr,
    pub union_expert_ids: CuDevicePtr,
    pub bucket_offsets: CuDevicePtr,
    pub bucket_tok_ids: CuDevicePtr,
    pub bucket_weights: CuDevicePtr,
    pub num_union_ptr: CuDevicePtr,
    pub out: CuDevicePtr,
    pub d_model: u32,
    pub i_dim: u32,
    pub num_union_imm: u32,
}

/// Arguments for `qwen4_lm_head_sample_async` (M50 248k-vocab fused LM head + exact GPU sampler).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4LmHeadSampleArgs {
    pub x: CuDevicePtr,
    /// Either W4A16 `W_q` (`is_w4 == true`) or FP16 `W_f16` (`is_w4 == false`).
    pub w_primary: CuDevicePtr,
    /// FP16 block-128 scales when `is_w4 == true`, unused (`0`) when `is_w4 == false`.
    pub w_scales: CuDevicePtr,
    pub is_w4: bool,
    pub seen_tokens: CuDevicePtr,
    pub cand_vals: CuDevicePtr,
    pub cand_ids: CuDevicePtr,
    pub out_token: CuDevicePtr,
    pub out_prob: CuDevicePtr,
    pub m_tokens: u32,
    pub vocab: u32,
    pub d_model: u32,
    pub n_splits_v: u32,
    pub top_k: u32,
    pub num_seen: u32,
    pub seed: u32,
    pub step: u32,
    pub greedy: bool,
    pub inv_temp: f32,
    pub rep_penalty: f32,
    pub pres_penalty: f32,
    pub top_p: f32,
    pub min_p: f32,
}

/// Arguments for `qwen4_apply_grammar_bitmask_async` (M55 zero-overhead GPU FSM grammar mask).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4GrammarMaskArgs {
    pub logits: CuDevicePtr,
    pub bitmask: CuDevicePtr,
    pub state_ids: CuDevicePtr,
    pub m_tokens: u32,
    pub vocab: u32,
    pub words_per_state: u32,
}

/// Arguments for `qwen4_lm_head_w4_grammar_sample_async` (M55 fused 248K W4 LM head + FSM mask + Stage 2).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4LmHeadGrammarArgs {
    pub x: CuDevicePtr,
    pub w_q: CuDevicePtr,
    pub w_s: CuDevicePtr,
    pub bitmask: CuDevicePtr,
    pub state_ids: CuDevicePtr,
    pub cand_vals: CuDevicePtr,
    pub cand_ids: CuDevicePtr,
    pub out_token: CuDevicePtr,
    pub out_prob: CuDevicePtr,
    pub m_tokens: u32,
    pub vocab: u32,
    pub d_model: u32,
    pub words_per_state: u32,
    pub n_splits_v: u32,
    pub top_k: u32,
    pub seed: u32,
    pub step: u32,
    pub greedy: bool,
    pub inv_temp: f32,
    pub top_p: f32,
    pub min_p: f32,
}

/// Arguments for `flash_mla_decode_async` (M57 Matrix-Absorbed DeepSeek-V3/V4 FlashMLA).
#[derive(Debug, Clone, Copy)]
pub struct FlashMlaDecodeArgs {
    pub q_abs: CuDevicePtr,
    pub q_rope: CuDevicePtr,
    pub c_kv: CuDevicePtr,
    pub k_rope: CuDevicePtr,
    pub c_scales: CuDevicePtr,
    pub page_table: CuDevicePtr,
    pub partial_o: CuDevicePtr,
    pub partial_m: CuDevicePtr,
    pub partial_l: CuDevicePtr,
    pub out: CuDevicePtr,
    pub m_tokens: u32,
    pub n_heads: u32,
    pub d_c: u32,
    pub d_r: u32,
    pub seq_len: u32,
    pub page_size: u32,
    pub n_splits: u32,
    /// `0` = FP16 `c_KV` cache, `1` = OCP FP8 E4M3FN `c_KV` cache (+ `c_scales`).
    pub kv_mode: u32,
    pub scale: f32,
}

/// Arguments for `multi_lora_bgmv_async` (M58 Segmented Batched Multi-LoRA shrink + expand_add).
#[derive(Debug, Clone, Copy)]
pub struct MultiLoraBgmvArgs {
    pub x_f16: CuDevicePtr,
    pub a_pool_f16: CuDevicePtr,
    pub b_pool_f16: CuDevicePtr,
    pub y_f16: CuDevicePtr,
    pub adapter_ids_i32: CuDevicePtr,
    pub a_offsets_u64: CuDevicePtr,
    pub b_offsets_u64: CuDevicePtr,
    pub ranks_u32: CuDevicePtr,
    pub scales_f32: CuDevicePtr,
    pub tmp_f32: CuDevicePtr,
    pub batch_tokens: u32,
    pub k_in: u32,
    pub n_out: u32,
    pub max_rank: u32,
}

/// Arguments for `multi_lora_grouped_bgmv_async` (M58 S-LoRA 8-token tile-grouped MBGMM).
#[derive(Debug, Clone, Copy)]
pub struct MultiLoraGroupedBgmvArgs {
    pub x_f16: CuDevicePtr,
    pub a_pool_f16: CuDevicePtr,
    pub b_pool_f16: CuDevicePtr,
    pub y_f16: CuDevicePtr,
    pub tile_aids_u32: CuDevicePtr,
    pub tile_starts_u32: CuDevicePtr,
    pub tile_lens_u32: CuDevicePtr,
    pub seg_tok_ids_u32: CuDevicePtr,
    pub a_offsets_u64: CuDevicePtr,
    pub b_offsets_u64: CuDevicePtr,
    pub ranks_u32: CuDevicePtr,
    pub scales_f32: CuDevicePtr,
    pub tmp_f32: CuDevicePtr,
    pub num_tiles: u32,
    pub k_in: u32,
    pub n_out: u32,
    pub max_rank: u32,
}

/// Arguments for `p2p_allreduce_oneshot_f32_async` (M59 sub-20us One-Shot P2P AllReduce).
#[derive(Debug, Clone, Copy)]
pub struct P2pAllReduceOneShotArgs {
    pub peer_ptrs: CuDevicePtr,
    pub out: CuDevicePtr,
    pub world_size: u32,
    pub n_elems: u32,
}

/// Arguments for `p2p_allreduce_twoshot_rs_f32_async` (M59 Two-Shot Reduce-Scatter Phase 1).
#[derive(Debug, Clone, Copy)]
pub struct P2pTwoShotRsArgs {
    pub peer_ptrs: CuDevicePtr,
    pub shard_out: CuDevicePtr,
    pub world_size: u32,
    pub shard_start: u32,
    pub shard_len: u32,
}

/// Arguments for `p2p_allreduce_twoshot_ag_f32_async` (M59 Two-Shot All-Gather Phase 2).
#[derive(Debug, Clone, Copy)]
pub struct P2pTwoShotAgArgs {
    pub reduced_ptrs: CuDevicePtr,
    pub out: CuDevicePtr,
    pub world_size: u32,
    pub shard_stride: u32,
    pub n_elems: u32,
}

/// Arguments for `p2p_allreduce_resid_rmsnorm_f32_async` (M59 Fused AllReduce + Residual + RMSNorm).
#[derive(Debug, Clone, Copy)]
pub struct P2pAllReduceResidRmsNormArgs {
    pub peer_ptrs: CuDevicePtr,
    pub residual: CuDevicePtr,
    pub gamma: CuDevicePtr,
    pub out_resid: CuDevicePtr,
    pub out_norm: CuDevicePtr,
    pub world_size: u32,
    pub m_rows: u32,
    pub d_model: u32,
    pub eps: f32,
}

/// Arguments for `ep_alltoall_dispatch_f32_async` (M59 Async EP All-to-All Token Dispatch).
#[derive(Debug, Clone, Copy)]
pub struct EpAllToAllDispatchArgs {
    pub src: CuDevicePtr,
    pub peer_dst_ptrs: CuDevicePtr,
    pub dest_rank: CuDevicePtr,
    pub dest_slot: CuDevicePtr,
    pub num_tokens: u32,
    pub d_model: u32,
}

/// Arguments for M60 `dit_adaln_mod_f32_async` & `dit_adaln_mod_f16_async`.
#[derive(Debug, Clone, Copy)]
pub struct DitAdaLnModArgs {
    pub x: CuDevicePtr,
    pub shift: CuDevicePtr,
    pub scale: CuDevicePtr,
    pub y: CuDevicePtr,
    pub mean: CuDevicePtr,
    pub rstd: CuDevicePtr,
    pub b: u32,
    pub n: u32,
    pub d: u32,
    pub eps: f32,
}

/// Arguments for M60 `dit_adaln_mod_bwd_f32_async`.
#[derive(Debug, Clone, Copy)]
pub struct DitAdaLnModBwdArgs {
    pub dy: CuDevicePtr,
    pub x: CuDevicePtr,
    pub scale: CuDevicePtr,
    pub mean: CuDevicePtr,
    pub rstd: CuDevicePtr,
    pub dx: CuDevicePtr,
    pub dshift: CuDevicePtr,
    pub dscale: CuDevicePtr,
    pub b: u32,
    pub n: u32,
    pub d: u32,
}

/// Arguments for M60 `dit_gated_res_f32_async` & `dit_gated_res_bwd_f32_async`.
#[derive(Debug, Clone, Copy)]
pub struct DitGatedResArgs {
    pub x_or_dout: CuDevicePtr,
    pub y: CuDevicePtr,
    pub gate: CuDevicePtr,
    pub out_or_dx: CuDevicePtr,
    pub dy: CuDevicePtr,
    pub dgate: CuDevicePtr,
    pub b: u32,
    pub n: u32,
    pub d: u32,
}

/// Arguments for M60 Super-Fused `dit_gated_res_adaln_f16_async`.
#[derive(Debug, Clone, Copy)]
pub struct DitGatedResAdaLnF16Args {
    pub x: CuDevicePtr,
    pub y: CuDevicePtr,
    pub gate: CuDevicePtr,
    pub shift2: CuDevicePtr,
    pub scale2: CuDevicePtr,
    pub x_next: CuDevicePtr,
    pub out_mod: CuDevicePtr,
    pub b: u32,
    pub n: u32,
    pub d: u32,
    pub eps: f32,
}

/// Arguments for M60 3D Spatio-Temporal Axial RoPE (`f16` / `f32`).
#[derive(Debug, Clone, Copy)]
pub struct DitRope3dArgs {
    pub q: CuDevicePtr,
    pub k: CuDevicePtr,
    pub cos3d: CuDevicePtr,
    pub sin3d: CuDevicePtr,
    pub bh: u32,
    pub n: u32,
    pub dh: u32,
}

/// Arguments for M60 Flow-Matching CFG + Euler step (`f32` / `f16`).
#[derive(Debug, Clone, Copy)]
pub struct DitFlowCfgEulerArgs {
    pub x: CuDevicePtr,
    pub v_uncond: CuDevicePtr,
    pub v_cond: CuDevicePtr,
    pub x_out: CuDevicePtr,
    pub n_elems: u32,
    pub cfg: f32,
    pub dt: f32,
}

/// Arguments for M60 Tensor Core Block-Sparse / Sliding-3D Video FlashAttention (`D_h = 64` FP16).
#[derive(Debug, Clone, Copy)]
pub struct DitVideoFlashAttnArgs {
    pub q: CuDevicePtr,
    pub k: CuDevicePtr,
    pub v: CuDevicePtr,
    pub out: CuDevicePtr,
    pub bh: u32,
    pub n: u32,
    pub tokens_per_frame: u32,
    pub frame_window: u32,
    pub scale: f32,
}

/// Arguments for `qwen4_dflash2_fuse_taps_embed_async` (M51).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4DFlash2TapsArgs {
    pub taps: CuDevicePtr,
    pub tap_alpha: CuDevicePtr,
    pub embed_table: CuDevicePtr,
    pub draft_ids: CuDevicePtr,
    pub slot_scale: CuDevicePtr,
    pub rms_w: CuDevicePtr,
    pub out: CuDevicePtr,
    pub w_slots: u32,
    pub d_model: u32,
    pub eps: f32,
}

/// Arguments for `qwen4_dflash2_w4_linear_multi_async` (M51).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4DFlash2LinearArgs {
    pub x: CuDevicePtr,
    pub w_q: CuDevicePtr,
    pub w_s: CuDevicePtr,
    pub residual: CuDevicePtr,
    pub out: CuDevicePtr,
    pub m_tokens: u32,
    pub n_out: u32,
    pub k_in: u32,
    pub apply_silu: bool,
}

/// Arguments for `qwen4_dflash2_gqa_sliding_attn_async` (M51).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4DFlash2AttnArgs {
    pub q: CuDevicePtr,
    pub k_hist: CuDevicePtr,
    pub v_hist: CuDevicePtr,
    pub k_blk: CuDevicePtr,
    pub v_blk: CuDevicePtr,
    pub attn_mask: CuDevicePtr,
    pub out: CuDevicePtr,
    pub w_slots: u32,
    pub n_q_heads: u32,
    pub n_kv_heads: u32,
    pub hist_len: u32,
    pub window: u32,
    pub scale: f32,
}

/// Arguments for `qwen4_dflash2_path_select_top16_async` (M51).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4TreeSelectArgs {
    pub cand_scores: CuDevicePtr,
    pub cand_parents: CuDevicePtr,
    pub cand_tokens: CuDevicePtr,
    pub out_parents: CuDevicePtr,
    pub out_tokens: CuDevicePtr,
    pub out_depths: CuDevicePtr,
    pub out_tree_mask: CuDevicePtr,
    pub n_cands: u32,
    pub w_select: u32,
}

/// Arguments for `qwen4_spec_reject_sample_async` (M51 0-sync GPU rejection sampler + commit).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4SpecRejectArgs {
    pub target_probs: CuDevicePtr,
    pub target_ids: CuDevicePtr,
    pub draft_probs: CuDevicePtr,
    pub draft_tok_ids: CuDevicePtr,
    pub parent_ids: CuDevicePtr,
    pub slot_table: CuDevicePtr,
    pub out_tokens: CuDevicePtr,
    pub out_count: CuDevicePtr,
    pub out_last_node: CuDevicePtr,
    pub out_active_slot: CuDevicePtr,
    pub kv_len: CuDevicePtr,
    pub w_nodes: u32,
    pub k_cand: u32,
    pub greedy: bool,
    pub seed: u32,
    pub step: u32,
}

/// Arguments for `qwen4_persistent_decode_megakernel_async` (M51 single-launch persistent decode).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4PersistentDecodeArgs {
    pub x_a: CuDevicePtr,
    pub x_b: CuDevicePtr,
    pub h_inter: CuDevicePtr,
    pub rms_w: CuDevicePtr,
    pub w_gate_q: CuDevicePtr,
    pub w_gate_s: CuDevicePtr,
    pub w_up_q: CuDevicePtr,
    pub w_up_s: CuDevicePtr,
    pub w_down_q: CuDevicePtr,
    pub w_down_s: CuDevicePtr,
    pub barriers: CuDevicePtr,
    pub n_layers: u32,
    pub d_model: u32,
    pub i_dim: u32,
    pub n_ctas: u32,
    pub eps: f32,
}

impl<'a> GpuKernelLib<'a> {
    /// Launch `strata_rt_qwen4_gated_resid_rmsnorm` asynchronously on `active_stream`.
    pub fn qwen4_gated_resid_rmsnorm_async(
        &self,
        mut a: Qwen4GatedResidArgs,
    ) -> Result<(), RuntimeError> {
        if a.d_model == 0 || a.d_model > 2048 || a.rank > 256 {
            return Err(RuntimeError::InvalidArgument(format!(
                "qwen4_gated_resid invalid dims: d_model={}, rank={}",
                a.d_model, a.rank
            )));
        }
        let mut params: [*mut c_void; 12] = [
            (&raw mut a.h_streams).cast(),
            (&raw mut a.stream_alpha).cast(),
            (&raw mut a.rms_w).cast(),
            (&raw mut a.w_down).cast(),
            (&raw mut a.w_up).cast(),
            (&raw mut a.sublayer_out).cast(),
            (&raw mut a.x_norm_out).cast(),
            (&raw mut a.h_streams_out).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut a.d_model).cast(),
            (&raw mut a.rank).cast(),
            (&raw mut a.eps).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_qwen4_gated_resid_rmsnorm",
            (a.m_tokens, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_qwen4_moe_prologue_top8` asynchronously on `active_stream`.
    pub fn qwen4_moe_prologue_top8_async(
        &self,
        mut a: Qwen4MoePrologueArgs,
    ) -> Result<(), RuntimeError> {
        if a.d_model == 0
            || a.d_model > 2048
            || a.n_experts == 0
            || a.n_experts > 256
            || a.top_k == 0
            || a.top_k > 8
        {
            return Err(RuntimeError::InvalidArgument(format!(
                "qwen4_moe_prologue_top8 invalid dims: d={}, e={}, k={}",
                a.d_model, a.n_experts, a.top_k
            )));
        }
        let mut params: [*mut c_void; 12] = [
            (&raw mut a.h_streams).cast(),
            (&raw mut a.stream_alpha).cast(),
            (&raw mut a.rms_w).cast(),
            (&raw mut a.w_router_t).cast(),
            (&raw mut a.x_norm_out).cast(),
            (&raw mut a.top_ids_out).cast(),
            (&raw mut a.top_weights_out).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut a.d_model).cast(),
            (&raw mut a.n_experts).cast(),
            (&raw mut a.top_k).cast(),
            (&raw mut a.eps).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_qwen4_moe_prologue_top8",
            (a.m_tokens, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_qwen4_engram_fuse` asynchronously on `active_stream`.
    pub fn qwen4_engram_fuse_async(&self, mut a: Qwen4EngramFuseArgs) -> Result<(), RuntimeError> {
        if a.d_model == 0 || a.d_engram == 0 || a.d_engram > 256 {
            return Err(RuntimeError::InvalidArgument(format!(
                "qwen4_engram_fuse invalid dims: d_model={}, d_engram={}",
                a.d_model, a.d_engram
            )));
        }
        let grid_x = a.d_model.div_ceil(256);
        let mut params: [*mut c_void; 10] = [
            (&raw mut a.engram_rows_f16).cast(),
            (&raw mut a.head_w).cast(),
            (&raw mut a.w_proj).cast(),
            (&raw mut a.conv_state).cast(),
            (&raw mut a.conv_w).cast(),
            (&raw mut a.gate_w).cast(),
            (&raw mut a.h_resid).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut a.d_model).cast(),
            (&raw mut a.d_engram).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_qwen4_engram_fuse",
            (grid_x, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_qwen4_deltanet_conv_qknorm` asynchronously on `active_stream`.
    pub fn qwen4_deltanet_conv_qknorm_async(
        &self,
        mut a: Qwen4DeltaNetConvArgs,
    ) -> Result<(), RuntimeError> {
        if a.n_v_heads == 0 || a.n_qk_heads == 0 || a.n_qk_heads > a.n_v_heads {
            return Err(RuntimeError::InvalidArgument(format!(
                "qwen4_deltanet_conv invalid heads: v={}, qk={}",
                a.n_v_heads, a.n_qk_heads
            )));
        }
        let mut params: [*mut c_void; 18] = [
            (&raw mut a.q_raw).cast(),
            (&raw mut a.k_raw).cast(),
            (&raw mut a.v_raw).cast(),
            (&raw mut a.conv_w_q).cast(),
            (&raw mut a.conv_w_k).cast(),
            (&raw mut a.conv_w_v).cast(),
            (&raw mut a.conv_q_ring).cast(),
            (&raw mut a.conv_k_ring).cast(),
            (&raw mut a.conv_v_ring).cast(),
            (&raw mut a.src_slots).cast(),
            (&raw mut a.dst_slots).cast(),
            (&raw mut a.q_out).cast(),
            (&raw mut a.k_out).cast(),
            (&raw mut a.v_out).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut a.n_v_heads).cast(),
            (&raw mut a.n_qk_heads).cast(),
            (&raw mut a.eps).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_qwen4_deltanet_conv_qknorm",
            (a.n_v_heads, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_qwen4_deltanet_recurrence` asynchronously on `active_stream`.
    pub fn qwen4_deltanet_recurrence_async(
        &self,
        mut a: Qwen4DeltaNetRecurrenceArgs,
    ) -> Result<(), RuntimeError> {
        if a.n_v_heads == 0 || a.n_qk_heads == 0 || !a.n_v_heads.is_multiple_of(a.n_qk_heads) {
            return Err(RuntimeError::InvalidArgument(format!(
                "qwen4_deltanet_recurrence invalid heads: v={}, qk={}",
                a.n_v_heads, a.n_qk_heads
            )));
        }
        let mut params: [*mut c_void; 12] = [
            (&raw mut a.q).cast(),
            (&raw mut a.k).cast(),
            (&raw mut a.v).cast(),
            (&raw mut a.a_raw).cast(),
            (&raw mut a.b_raw).cast(),
            (&raw mut a.s_ring).cast(),
            (&raw mut a.src_slots).cast(),
            (&raw mut a.dst_slots).cast(),
            (&raw mut a.y_out).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut a.n_v_heads).cast(),
            (&raw mut a.n_qk_heads).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_qwen4_deltanet_recurrence",
            (a.n_v_heads, 32, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_qwen4_deltanet_copy_slot` (vectorized `< 10 us` `0.00e0` bitwise state rollback).
    pub fn qwen4_deltanet_copy_slot_async(
        &self,
        mut a: Qwen4DeltaNetCopySlotArgs,
    ) -> Result<(), RuntimeError> {
        let mut s_vec4 = a.n_v_heads * (128 * 128 / 4);
        let mut qk_conv_vec4 = a.n_qk_heads * (3 * 128 / 4);
        let mut v_conv_vec4 = a.n_v_heads * (3 * 128 / 4);
        let total_vec4 = s_vec4 + 2 * qk_conv_vec4 + v_conv_vec4;
        let grid_x = total_vec4.div_ceil(256);
        let mut params: [*mut c_void; 10] = [
            (&raw mut a.s_ring).cast(),
            (&raw mut a.conv_q_ring).cast(),
            (&raw mut a.conv_k_ring).cast(),
            (&raw mut a.conv_v_ring).cast(),
            (&raw mut a.src_slot_ptr).cast(),
            (&raw mut a.src_slot_imm).cast(),
            (&raw mut a.dst_slot).cast(),
            (&raw mut s_vec4).cast(),
            (&raw mut qk_conv_vec4).cast(),
            (&raw mut v_conv_vec4).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_qwen4_deltanet_copy_slot",
            (grid_x, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_qwen4_deltanet_commit_slot` (`< 2 us` O(1) zero-copy ring pointer commit).
    pub fn qwen4_deltanet_commit_slot_async(
        &self,
        mut slot_table: CuDevicePtr,
        mut accepted_len_ptr: CuDevicePtr,
        mut active_slot_out: CuDevicePtr,
        mut next_src_slots: CuDevicePtr,
        mut max_len: u32,
    ) -> Result<(), RuntimeError> {
        let mut params: [*mut c_void; 5] = [
            (&raw mut slot_table).cast(),
            (&raw mut accepted_len_ptr).cast(),
            (&raw mut active_slot_out).cast(),
            (&raw mut next_src_slots).cast(),
            (&raw mut max_len).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_qwen4_deltanet_commit_slot",
            (1, 1, 1),
            (1, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_qwen4_rope64_nvfp4_kv_append` asynchronously on `active_stream`.
    pub fn qwen4_rope64_nvfp4_kv_append_async(
        &self,
        mut a: Qwen4RopeNvfp4AppendArgs,
    ) -> Result<(), RuntimeError> {
        let mut params: [*mut c_void; 16] = [
            (&raw mut a.q_in).cast(),
            (&raw mut a.k_in).cast(),
            (&raw mut a.v_in).cast(),
            (&raw mut a.inv_freq).cast(),
            (&raw mut a.positions).cast(),
            (&raw mut a.write_block_ids).cast(),
            (&raw mut a.write_slot_ids).cast(),
            (&raw mut a.q_out).cast(),
            (&raw mut a.k_rot_out).cast(),
            (&raw mut a.k_cache_q).cast(),
            (&raw mut a.k_cache_scale).cast(),
            (&raw mut a.v_cache_q).cast(),
            (&raw mut a.v_cache_scale).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut a.n_q_heads).cast(),
            (&raw mut a.n_kv_heads).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_qwen4_rope64_nvfp4_kv_append",
            (a.m_tokens, a.n_q_heads + a.n_kv_heads, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_qwen4_qsa_fp8_indexer_score` + `strata_rt_qwen4_qsa_topk_blocks`
    /// asynchronously on `active_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_fp8_indexer_async(
        &self,
        mut q_idx: CuDevicePtr,
        mut q_w: CuDevicePtr,
        mut k_idx_fp8: CuDevicePtr,
        mut k_idx_scale: CuDevicePtr,
        mut scores_buf: CuDevicePtr,
        mut selected_blocks_out: CuDevicePtr,
        mut m_tokens: u32,
        mut num_blocks: u32,
        mut k_sel: u32,
    ) -> Result<(), RuntimeError> {
        if m_tokens == 0 || k_sel == 0 {
            return Ok(());
        }
        if num_blocks > 0 {
            let grid_x = num_blocks.div_ceil(4);
            let mut p1: [*mut c_void; 7] = [
                (&raw mut q_idx).cast(),
                (&raw mut q_w).cast(),
                (&raw mut k_idx_fp8).cast(),
                (&raw mut k_idx_scale).cast(),
                (&raw mut scores_buf).cast(),
                (&raw mut m_tokens).cast(),
                (&raw mut num_blocks).cast(),
            ];
            self.launch_qwen4(
                "strata_rt_qwen4_qsa_fp8_indexer_score",
                (grid_x, m_tokens, 1),
                (128, 1, 1),
                &mut p1,
            )?;
        }
        let mut p2: [*mut c_void; 5] = [
            (&raw mut scores_buf).cast(),
            (&raw mut selected_blocks_out).cast(),
            (&raw mut m_tokens).cast(),
            (&raw mut num_blocks).cast(),
            (&raw mut k_sel).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_qwen4_qsa_topk_blocks",
            (m_tokens, 1, 1),
            (256, 1, 1),
            &mut p2,
        )
    }

    /// Launch `strata_rt_qwen4_qsa_flash_decode_nvfp4` + `strata_rt_qwen4_qsa_split_reduce`
    /// asynchronously on `active_stream`.
    pub fn qwen4_qsa_flash_decode_nvfp4_async(
        &self,
        mut a: Qwen4QsaFlashDecodeArgs,
    ) -> Result<(), RuntimeError> {
        if a.m_tokens == 0 || a.n_q_heads == 0 || a.n_kv_heads == 0 || a.n_splits == 0 {
            return Err(RuntimeError::InvalidArgument(
                "qwen4_qsa_flash_decode invalid zero dim".to_owned(),
            ));
        }
        let mut total_qh = a.m_tokens * a.n_q_heads;
        let mut p1: [*mut c_void; 19] = [
            (&raw mut a.q).cast(),
            (&raw mut a.k_cache_q).cast(),
            (&raw mut a.k_cache_scale).cast(),
            (&raw mut a.v_cache_q).cast(),
            (&raw mut a.v_cache_scale).cast(),
            (&raw mut a.selected_blocks).cast(),
            (&raw mut a.page_table).cast(),
            (&raw mut a.k_cur).cast(),
            (&raw mut a.v_cur).cast(),
            (&raw mut a.tree_mask).cast(),
            (&raw mut a.partial_o).cast(),
            (&raw mut a.partial_m).cast(),
            (&raw mut a.partial_l).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut a.n_q_heads).cast(),
            (&raw mut a.n_kv_heads).cast(),
            (&raw mut a.k_sel).cast(),
            (&raw mut a.n_splits).cast(),
            (&raw mut a.scale).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_qwen4_qsa_flash_decode_nvfp4",
            (total_qh, a.n_splits, 1),
            (128, 1, 1),
            &mut p1,
        )?;
        let mut p2: [*mut c_void; 6] = [
            (&raw mut a.partial_o).cast(),
            (&raw mut a.partial_m).cast(),
            (&raw mut a.partial_l).cast(),
            (&raw mut a.out).cast(),
            (&raw mut total_qh).cast(),
            (&raw mut a.n_splits).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_qwen4_qsa_split_reduce",
            (total_qh, 1, 1),
            (128, 1, 1),
            &mut p2,
        )
    }

    /// Launch `strata_rt_moe_build_expert_union` (in-GPU CSR Expert-Union bucketing, 0 host sync).
    pub fn qwen4_moe_build_expert_union_async(
        &self,
        mut a: Qwen4ExpertUnionArgs,
    ) -> Result<(), RuntimeError> {
        let mut params: [*mut c_void; 11] = [
            (&raw mut a.top_ids).cast(),
            (&raw mut a.top_weights).cast(),
            (&raw mut a.union_expert_ids).cast(),
            (&raw mut a.bucket_offsets).cast(),
            (&raw mut a.bucket_tok_ids).cast(),
            (&raw mut a.bucket_weights).cast(),
            (&raw mut a.num_union_out).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut a.top_k).cast(),
            (&raw mut a.n_experts).cast(),
            (&raw mut a.shared_expert_id).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_moe_build_expert_union",
            (1, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_w4a16_moe_gate_up_swiglu` asynchronously on `active_stream`.
    pub fn qwen4_w4a16_moe_gate_up_swiglu_async(
        &self,
        mut a: Qwen4W4MoEGateUpArgs,
    ) -> Result<(), RuntimeError> {
        if a.d_model == 0 || !a.d_model.is_multiple_of(128) || a.i_dim == 0 || a.num_union_imm == 0
        {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid w4a16 gate_up dims: d={}, i={}, u={}",
                a.d_model, a.i_dim, a.num_union_imm
            )));
        }
        let grid_x = a.i_dim.div_ceil(8);
        let mut params: [*mut c_void; 13] = [
            (&raw mut a.x).cast(),
            (&raw mut a.w_gate_q).cast(),
            (&raw mut a.w_gate_s).cast(),
            (&raw mut a.w_up_q).cast(),
            (&raw mut a.w_up_s).cast(),
            (&raw mut a.union_expert_ids).cast(),
            (&raw mut a.bucket_offsets).cast(),
            (&raw mut a.bucket_tok_ids).cast(),
            (&raw mut a.num_union_ptr).cast(),
            (&raw mut a.h_out).cast(),
            (&raw mut a.d_model).cast(),
            (&raw mut a.i_dim).cast(),
            (&raw mut a.num_union_imm).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_w4a16_moe_gate_up_swiglu",
            (grid_x, a.num_union_imm, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_w4a16_w5_moe_down_scatter` asynchronously on `active_stream`.
    pub fn qwen4_w4a16_w5_moe_down_scatter_async(
        &self,
        mut a: Qwen4W4MoEDownArgs,
    ) -> Result<(), RuntimeError> {
        if a.d_model == 0 || a.i_dim == 0 || !a.i_dim.is_multiple_of(128) || a.num_union_imm == 0 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid w4/w5 down dims: d={}, i={}, u={}",
                a.d_model, a.i_dim, a.num_union_imm
            )));
        }
        let grid_x = a.d_model.div_ceil(32);
        let mut params: [*mut c_void; 13] = [
            (&raw mut a.h_in).cast(),
            (&raw mut a.w_down_q).cast(),
            (&raw mut a.w_down_hi).cast(),
            (&raw mut a.w_down_s).cast(),
            (&raw mut a.union_expert_ids).cast(),
            (&raw mut a.bucket_offsets).cast(),
            (&raw mut a.bucket_tok_ids).cast(),
            (&raw mut a.bucket_weights).cast(),
            (&raw mut a.num_union_ptr).cast(),
            (&raw mut a.out).cast(),
            (&raw mut a.d_model).cast(),
            (&raw mut a.i_dim).cast(),
            (&raw mut a.num_union_imm).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_w4a16_w5_moe_down_scatter",
            (grid_x, a.num_union_imm, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Launch Tensor-Core W4A16 Expert-Union `gate_up_swiglu` (`W = 2..16` speculative verify, M51).
    pub fn qwen4_w4a16_moe_gate_up_tc_async(
        &self,
        mut a: Qwen4W4MoEGateUpArgs,
    ) -> Result<(), RuntimeError> {
        if a.d_model == 0 || !a.d_model.is_multiple_of(128) || a.i_dim == 0 || a.num_union_imm == 0
        {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid w4a16_tc gate_up dims: d={}, i={}, u={}",
                a.d_model, a.i_dim, a.num_union_imm
            )));
        }
        let grid_x = a.i_dim.div_ceil(16);
        let mut params: [*mut c_void; 13] = [
            (&raw mut a.x).cast(),
            (&raw mut a.w_gate_q).cast(),
            (&raw mut a.w_gate_s).cast(),
            (&raw mut a.w_up_q).cast(),
            (&raw mut a.w_up_s).cast(),
            (&raw mut a.union_expert_ids).cast(),
            (&raw mut a.bucket_offsets).cast(),
            (&raw mut a.bucket_tok_ids).cast(),
            (&raw mut a.num_union_ptr).cast(),
            (&raw mut a.h_out).cast(),
            (&raw mut a.d_model).cast(),
            (&raw mut a.i_dim).cast(),
            (&raw mut a.num_union_imm).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_w4a16_moe_gate_up_tc",
            (grid_x, a.num_union_imm, 1),
            (64, 1, 1),
            &mut params,
        )
    }

    /// Launch Tensor-Core W4A16 Expert-Union `down_scatter` (`W = 2..16` speculative verify, M51).
    pub fn qwen4_w4a16_moe_down_tc_async(
        &self,
        mut a: Qwen4W4MoEDownArgs,
    ) -> Result<(), RuntimeError> {
        if a.d_model == 0 || a.i_dim == 0 || !a.i_dim.is_multiple_of(128) || a.num_union_imm == 0 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid w4a16_tc down dims: d={}, i={}, u={}",
                a.d_model, a.i_dim, a.num_union_imm
            )));
        }
        let grid_x = a.d_model.div_ceil(32);
        let mut params: [*mut c_void; 13] = [
            (&raw mut a.h_in).cast(),
            (&raw mut a.w_down_q).cast(),
            (&raw mut a.w_down_hi).cast(),
            (&raw mut a.w_down_s).cast(),
            (&raw mut a.union_expert_ids).cast(),
            (&raw mut a.bucket_offsets).cast(),
            (&raw mut a.bucket_tok_ids).cast(),
            (&raw mut a.bucket_weights).cast(),
            (&raw mut a.num_union_ptr).cast(),
            (&raw mut a.out).cast(),
            (&raw mut a.d_model).cast(),
            (&raw mut a.i_dim).cast(),
            (&raw mut a.num_union_imm).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_w4a16_moe_down_tc",
            (grid_x, a.num_union_imm, 1),
            (64, 1, 1),
            &mut params,
        )
    }

    /// Launch Multi-SM Split-V 248,320-vocab fused LM Head (W4A16 or FP16) + exact GPU Sampler
    /// (`Top-K <= 64`, `Top-P`, `Min-P`, `Temp`, penalties, Philox-4x32-7 RNG, 0 host sync!).
    pub fn qwen4_lm_head_sample_async(
        &self,
        mut a: Qwen4LmHeadSampleArgs,
    ) -> Result<(), RuntimeError> {
        if a.m_tokens == 0
            || a.vocab == 0
            || a.d_model == 0
            || a.d_model > 2048
            || a.n_splits_v == 0
            || a.top_k == 0
            || a.top_k > 64
        {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid lm_head_sample dims: m={}, v={}, d={}, splits={}, k={}",
                a.m_tokens, a.vocab, a.d_model, a.n_splits_v, a.top_k
            )));
        }
        let mut k_w = if a.greedy { 1u32 } else { a.top_k.min(64) };
        if a.is_w4 {
            let mut p1: [*mut c_void; 15] = [
                (&raw mut a.x).cast(),
                (&raw mut a.w_primary).cast(),
                (&raw mut a.w_scales).cast(),
                (&raw mut a.seen_tokens).cast(),
                (&raw mut a.cand_vals).cast(),
                (&raw mut a.cand_ids).cast(),
                (&raw mut a.m_tokens).cast(),
                (&raw mut a.vocab).cast(),
                (&raw mut a.d_model).cast(),
                (&raw mut a.n_splits_v).cast(),
                (&raw mut k_w).cast(),
                (&raw mut a.num_seen).cast(),
                (&raw mut a.inv_temp).cast(),
                (&raw mut a.rep_penalty).cast(),
                (&raw mut a.pres_penalty).cast(),
            ];
            self.launch_qwen4(
                "strata_rt_lm_head_w4_topk_stage1",
                (a.n_splits_v, a.m_tokens, 1),
                (128, 1, 1),
                &mut p1,
            )?;
        } else {
            let mut p1: [*mut c_void; 14] = [
                (&raw mut a.x).cast(),
                (&raw mut a.w_primary).cast(),
                (&raw mut a.seen_tokens).cast(),
                (&raw mut a.cand_vals).cast(),
                (&raw mut a.cand_ids).cast(),
                (&raw mut a.m_tokens).cast(),
                (&raw mut a.vocab).cast(),
                (&raw mut a.d_model).cast(),
                (&raw mut a.n_splits_v).cast(),
                (&raw mut k_w).cast(),
                (&raw mut a.num_seen).cast(),
                (&raw mut a.inv_temp).cast(),
                (&raw mut a.rep_penalty).cast(),
                (&raw mut a.pres_penalty).cast(),
            ];
            self.launch_qwen4(
                "strata_rt_lm_head_f16_topk_stage1",
                (a.n_splits_v, a.m_tokens, 1),
                (128, 1, 1),
                &mut p1,
            )?;
        }
        let mut n_cands = a.n_splits_v * k_w;
        let mut greedy_u32 = u32::from(a.greedy);
        let mut p2: [*mut c_void; 12] = [
            (&raw mut a.cand_vals).cast(),
            (&raw mut a.cand_ids).cast(),
            (&raw mut a.out_token).cast(),
            (&raw mut a.out_prob).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut n_cands).cast(),
            (&raw mut a.top_k).cast(),
            (&raw mut a.seed).cast(),
            (&raw mut a.step).cast(),
            (&raw mut greedy_u32).cast(),
            (&raw mut a.top_p).cast(),
            (&raw mut a.min_p).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_sampler_topk_topp_minp_stage2",
            (a.m_tokens, 1, 1),
            (256, 1, 1),
            &mut p2,
        )
    }

    /// Launch `strata_rt_dflash2_fuse_taps_embed` asynchronously on `active_stream` (M51).
    pub fn qwen4_dflash2_fuse_taps_embed_async(
        &self,
        mut a: Qwen4DFlash2TapsArgs,
    ) -> Result<(), RuntimeError> {
        if a.w_slots == 0 || a.w_slots > 16 || a.d_model == 0 || a.d_model > 2048 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid dflash2 taps dims: w={}, d={}",
                a.w_slots, a.d_model
            )));
        }
        let mut params: [*mut c_void; 10] = [
            (&raw mut a.taps).cast(),
            (&raw mut a.tap_alpha).cast(),
            (&raw mut a.embed_table).cast(),
            (&raw mut a.draft_ids).cast(),
            (&raw mut a.slot_scale).cast(),
            (&raw mut a.rms_w).cast(),
            (&raw mut a.out).cast(),
            (&raw mut a.w_slots).cast(),
            (&raw mut a.d_model).cast(),
            (&raw mut a.eps).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_dflash2_fuse_taps_embed",
            (a.w_slots, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_dflash2_w4_linear_multi` asynchronously on `active_stream` (M51).
    pub fn qwen4_dflash2_w4_linear_multi_async(
        &self,
        mut a: Qwen4DFlash2LinearArgs,
    ) -> Result<(), RuntimeError> {
        if a.m_tokens == 0
            || a.m_tokens > 16
            || a.n_out == 0
            || a.k_in == 0
            || !a.k_in.is_multiple_of(128)
        {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid dflash2 linear dims: m={}, n={}, k={}",
                a.m_tokens, a.n_out, a.k_in
            )));
        }
        let mut apply_silu_u32 = u32::from(a.apply_silu);
        let grid_x = a.n_out.div_ceil(32);
        let mut params: [*mut c_void; 9] = [
            (&raw mut a.x).cast(),
            (&raw mut a.w_q).cast(),
            (&raw mut a.w_s).cast(),
            (&raw mut a.residual).cast(),
            (&raw mut a.out).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut a.n_out).cast(),
            (&raw mut a.k_in).cast(),
            (&raw mut apply_silu_u32).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_dflash2_w4_linear_multi",
            (grid_x, 1, 1),
            (64, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_dflash2_gqa_sliding_attn` asynchronously on `active_stream` (M51).
    pub fn qwen4_dflash2_gqa_sliding_attn_async(
        &self,
        mut a: Qwen4DFlash2AttnArgs,
    ) -> Result<(), RuntimeError> {
        if a.w_slots == 0 || a.w_slots > 16 || a.n_q_heads == 0 || a.n_kv_heads == 0 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid dflash2 gqa dims: w={}, qh={}, kvh={}",
                a.w_slots, a.n_q_heads, a.n_kv_heads
            )));
        }
        let mut params: [*mut c_void; 13] = [
            (&raw mut a.q).cast(),
            (&raw mut a.k_hist).cast(),
            (&raw mut a.v_hist).cast(),
            (&raw mut a.k_blk).cast(),
            (&raw mut a.v_blk).cast(),
            (&raw mut a.attn_mask).cast(),
            (&raw mut a.out).cast(),
            (&raw mut a.w_slots).cast(),
            (&raw mut a.n_q_heads).cast(),
            (&raw mut a.n_kv_heads).cast(),
            (&raw mut a.hist_len).cast(),
            (&raw mut a.window).cast(),
            (&raw mut a.scale).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_dflash2_gqa_sliding_attn",
            (a.n_q_heads, a.w_slots, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_dflash2_path_select_top16` asynchronously on `active_stream` (M51).
    pub fn qwen4_dflash2_path_select_top16_async(
        &self,
        mut a: Qwen4TreeSelectArgs,
    ) -> Result<(), RuntimeError> {
        if a.n_cands == 0 || a.w_select == 0 || a.w_select > 16 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid tree path select dims: n_cands={}, w={}",
                a.n_cands, a.w_select
            )));
        }
        let mut params: [*mut c_void; 9] = [
            (&raw mut a.cand_scores).cast(),
            (&raw mut a.cand_parents).cast(),
            (&raw mut a.cand_tokens).cast(),
            (&raw mut a.out_parents).cast(),
            (&raw mut a.out_tokens).cast(),
            (&raw mut a.out_depths).cast(),
            (&raw mut a.out_tree_mask).cast(),
            (&raw mut a.n_cands).cast(),
            (&raw mut a.w_select).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_dflash2_path_select_top16",
            (1, 1, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_spec_reject_sample` asynchronously on `active_stream` (M51 0-sync GPU commit).
    pub fn qwen4_spec_reject_sample_async(
        &self,
        mut a: Qwen4SpecRejectArgs,
    ) -> Result<(), RuntimeError> {
        if a.w_nodes == 0 || a.w_nodes > 16 || a.k_cand == 0 || a.k_cand > 64 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid spec reject dims: w={}, k={}",
                a.w_nodes, a.k_cand
            )));
        }
        let mut greedy_u32 = u32::from(a.greedy);
        let mut params: [*mut c_void; 16] = [
            (&raw mut a.target_probs).cast(),
            (&raw mut a.target_ids).cast(),
            (&raw mut a.draft_probs).cast(),
            (&raw mut a.draft_tok_ids).cast(),
            (&raw mut a.parent_ids).cast(),
            (&raw mut a.slot_table).cast(),
            (&raw mut a.out_tokens).cast(),
            (&raw mut a.out_count).cast(),
            (&raw mut a.out_last_node).cast(),
            (&raw mut a.out_active_slot).cast(),
            (&raw mut a.kv_len).cast(),
            (&raw mut a.w_nodes).cast(),
            (&raw mut a.k_cand).cast(),
            (&raw mut greedy_u32).cast(),
            (&raw mut a.seed).cast(),
            (&raw mut a.step).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_spec_reject_sample",
            (1, 1, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_pdl_rmsnorm_qkv_prologue` asynchronously on `active_stream` (M51 PDL).
    pub fn qwen4_pdl_rmsnorm_prologue_async(
        &self,
        mut x: CuDevicePtr,
        mut rms_w: CuDevicePtr,
        mut out: CuDevicePtr,
        mut m_tokens: u32,
        mut d_model: u32,
        mut eps: f32,
    ) -> Result<(), RuntimeError> {
        let mut params: [*mut c_void; 6] = [
            (&raw mut x).cast(),
            (&raw mut rms_w).cast(),
            (&raw mut out).cast(),
            (&raw mut m_tokens).cast(),
            (&raw mut d_model).cast(),
            (&raw mut eps).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_pdl_rmsnorm_qkv_prologue",
            (m_tokens, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_pdl_moe_epilogue` asynchronously on `active_stream` (M51 PDL).
    pub fn qwen4_pdl_moe_epilogue_async(
        &self,
        mut resid: CuDevicePtr,
        mut delta: CuDevicePtr,
        mut out: CuDevicePtr,
        mut n_elems: u32,
        mut alpha: f32,
    ) -> Result<(), RuntimeError> {
        let grid_x = n_elems.div_ceil(256);
        let mut params: [*mut c_void; 5] = [
            (&raw mut resid).cast(),
            (&raw mut delta).cast(),
            (&raw mut out).cast(),
            (&raw mut n_elems).cast(),
            (&raw mut alpha).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_pdl_moe_epilogue",
            (grid_x, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_persistent_decode_megakernel` asynchronously in ONE single launch (M51).
    pub fn qwen4_persistent_decode_megakernel_async(
        &self,
        mut a: Qwen4PersistentDecodeArgs,
    ) -> Result<(), RuntimeError> {
        if a.n_layers == 0
            || a.d_model == 0
            || a.d_model > 2048
            || !a.d_model.is_multiple_of(1024)
            || a.i_dim == 0
            || a.i_dim > 2048
            || !a.i_dim.is_multiple_of(512)
            || a.n_ctas == 0
        {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid persistent decode dims: L={}, D={}, I={}, ctas={}",
                a.n_layers, a.d_model, a.i_dim, a.n_ctas
            )));
        }
        let mut params: [*mut c_void; 16] = [
            (&raw mut a.x_a).cast(),
            (&raw mut a.x_b).cast(),
            (&raw mut a.h_inter).cast(),
            (&raw mut a.rms_w).cast(),
            (&raw mut a.w_gate_q).cast(),
            (&raw mut a.w_gate_s).cast(),
            (&raw mut a.w_up_q).cast(),
            (&raw mut a.w_up_s).cast(),
            (&raw mut a.w_down_q).cast(),
            (&raw mut a.w_down_s).cast(),
            (&raw mut a.barriers).cast(),
            (&raw mut a.n_layers).cast(),
            (&raw mut a.d_model).cast(),
            (&raw mut a.i_dim).cast(),
            (&raw mut a.n_ctas).cast(),
            (&raw mut a.eps).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_persistent_decode_megakernel",
            (a.n_ctas, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Launch `strata_rt_apply_grammar_bitmask_f32` in-place on GPU (`< 10 us` on `V=248,320`, 0 CPU sync).
    pub fn qwen4_apply_grammar_bitmask_async(
        &self,
        mut a: Qwen4GrammarMaskArgs,
    ) -> Result<(), RuntimeError> {
        if a.m_tokens == 0 || a.vocab == 0 || a.words_per_state == 0 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid grammar bitmask dims: m={}, v={}, wps={}",
                a.m_tokens, a.vocab, a.words_per_state
            )));
        }
        let grid_x = a.vocab.div_ceil(1024);
        let mut params: [*mut c_void; 6] = [
            (&raw mut a.logits).cast(),
            (&raw mut a.bitmask).cast(),
            (&raw mut a.state_ids).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut a.vocab).cast(),
            (&raw mut a.words_per_state).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_apply_grammar_bitmask_f32",
            (grid_x, a.m_tokens, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Launch M55 fused W4A16 LM Head + GPU FSM Grammar Bitmask + Stage-2 exact GPU Sampler.
    pub fn qwen4_lm_head_w4_grammar_sample_async(
        &self,
        mut a: Qwen4LmHeadGrammarArgs,
    ) -> Result<(), RuntimeError> {
        if a.m_tokens == 0
            || a.vocab == 0
            || a.d_model == 0
            || a.d_model > 2048
            || !a.d_model.is_multiple_of(128)
            || a.n_splits_v == 0
            || a.top_k == 0
            || a.top_k > 64
        {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid lm_head_w4_grammar dims: m={}, v={}, d={}, splits={}, k={}",
                a.m_tokens, a.vocab, a.d_model, a.n_splits_v, a.top_k
            )));
        }
        let mut k_w = if a.greedy { 1u32 } else { a.top_k.min(64) };
        let mut p1: [*mut c_void; 14] = [
            (&raw mut a.x).cast(),
            (&raw mut a.w_q).cast(),
            (&raw mut a.w_s).cast(),
            (&raw mut a.bitmask).cast(),
            (&raw mut a.state_ids).cast(),
            (&raw mut a.cand_vals).cast(),
            (&raw mut a.cand_ids).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut a.vocab).cast(),
            (&raw mut a.d_model).cast(),
            (&raw mut a.words_per_state).cast(),
            (&raw mut a.n_splits_v).cast(),
            (&raw mut k_w).cast(),
            (&raw mut a.inv_temp).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_lm_head_w4_grammar_topk_stage1",
            (a.n_splits_v, a.m_tokens, 1),
            (128, 1, 1),
            &mut p1,
        )?;
        let mut n_cands = a.n_splits_v * k_w;
        let mut greedy_u32 = u32::from(a.greedy);
        let mut p2: [*mut c_void; 12] = [
            (&raw mut a.cand_vals).cast(),
            (&raw mut a.cand_ids).cast(),
            (&raw mut a.out_token).cast(),
            (&raw mut a.out_prob).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut n_cands).cast(),
            (&raw mut a.top_k).cast(),
            (&raw mut a.seed).cast(),
            (&raw mut a.step).cast(),
            (&raw mut greedy_u32).cast(),
            (&raw mut a.top_p).cast(),
            (&raw mut a.min_p).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_sampler_topk_topp_minp_stage2",
            (a.m_tokens, 1, 1),
            (256, 1, 1),
            &mut p2,
        )
    }

    /// Launch M57 Matrix-Absorbed `FlashMLA` Split-KV decode + online FP32 LSE merge asynchronously.
    pub fn flash_mla_decode_async(&self, mut a: FlashMlaDecodeArgs) -> Result<(), RuntimeError> {
        if a.m_tokens == 0
            || a.n_heads == 0
            || a.d_c == 0
            || a.d_c > 512
            || a.d_r > 64
            || a.seq_len == 0
            || a.page_size == 0
            || a.n_splits == 0
            || a.n_splits > 64
        {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid flash_mla_decode dims: m={}, h={}, dc={}, dr={}, seq={}, pg={}, sp={}",
                a.m_tokens, a.n_heads, a.d_c, a.d_r, a.seq_len, a.page_size, a.n_splits
            )));
        }
        let head_groups = a.n_heads.div_ceil(32);
        let mut p1: [*mut c_void; 18] = [
            (&raw mut a.q_abs).cast(),
            (&raw mut a.q_rope).cast(),
            (&raw mut a.c_kv).cast(),
            (&raw mut a.k_rope).cast(),
            (&raw mut a.c_scales).cast(),
            (&raw mut a.page_table).cast(),
            (&raw mut a.partial_o).cast(),
            (&raw mut a.partial_m).cast(),
            (&raw mut a.partial_l).cast(),
            (&raw mut a.m_tokens).cast(),
            (&raw mut a.n_heads).cast(),
            (&raw mut a.d_c).cast(),
            (&raw mut a.d_r).cast(),
            (&raw mut a.seq_len).cast(),
            (&raw mut a.page_size).cast(),
            (&raw mut a.n_splits).cast(),
            (&raw mut a.kv_mode).cast(),
            (&raw mut a.scale).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_flash_mla_decode_split",
            (head_groups, a.n_splits, a.m_tokens),
            (256, 1, 1),
            &mut p1,
        )?;
        let mut total_mh = a.m_tokens * a.n_heads;
        let mut p2: [*mut c_void; 7] = [
            (&raw mut a.partial_o).cast(),
            (&raw mut a.partial_m).cast(),
            (&raw mut a.partial_l).cast(),
            (&raw mut a.out).cast(),
            (&raw mut total_mh).cast(),
            (&raw mut a.n_splits).cast(),
            (&raw mut a.d_c).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_flash_mla_split_reduce",
            (total_mh, 1, 1),
            (256, 1, 1),
            &mut p2,
        )
    }

    /// Launch M58 Segmented Batched Multi-LoRA (`shrink` + in-place `expand_add`) asynchronously.
    pub fn multi_lora_bgmv_async(&self, mut a: MultiLoraBgmvArgs) -> Result<(), RuntimeError> {
        if a.batch_tokens == 0 || a.k_in == 0 || a.n_out == 0 || a.max_rank == 0 || a.max_rank > 64
        {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid multi_lora_bgmv dims: b={}, k={}, n={}, max_rank={}",
                a.batch_tokens, a.k_in, a.n_out, a.max_rank
            )));
        }
        let mut p1: [*mut c_void; 9] = [
            (&raw mut a.x_f16).cast(),
            (&raw mut a.a_pool_f16).cast(),
            (&raw mut a.adapter_ids_i32).cast(),
            (&raw mut a.a_offsets_u64).cast(),
            (&raw mut a.ranks_u32).cast(),
            (&raw mut a.tmp_f32).cast(),
            (&raw mut a.batch_tokens).cast(),
            (&raw mut a.k_in).cast(),
            (&raw mut a.max_rank).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_multi_lora_shrink_f16",
            (a.max_rank.div_ceil(8), a.batch_tokens, 1),
            (256, 1, 1),
            &mut p1,
        )?;
        let mut p2: [*mut c_void; 10] = [
            (&raw mut a.tmp_f32).cast(),
            (&raw mut a.b_pool_f16).cast(),
            (&raw mut a.y_f16).cast(),
            (&raw mut a.adapter_ids_i32).cast(),
            (&raw mut a.b_offsets_u64).cast(),
            (&raw mut a.ranks_u32).cast(),
            (&raw mut a.scales_f32).cast(),
            (&raw mut a.batch_tokens).cast(),
            (&raw mut a.n_out).cast(),
            (&raw mut a.max_rank).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_multi_lora_expand_add_f16",
            (a.n_out.div_ceil(1024), a.batch_tokens, 1),
            (128, 1, 1),
            &mut p2,
        )
    }

    /// Launch M58 S-LoRA 8-Token Tile-Grouped Multi-LoRA MBGMM (8x HBM weight reuse!).
    pub fn multi_lora_grouped_bgmv_async(
        &self,
        mut a: MultiLoraGroupedBgmvArgs,
    ) -> Result<(), RuntimeError> {
        if a.num_tiles == 0 || a.k_in == 0 || a.n_out == 0 || a.max_rank == 0 || a.max_rank > 64 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid multi_lora_grouped_bgmv dims: tiles={}, k={}, n={}, max_rank={}",
                a.num_tiles, a.k_in, a.n_out, a.max_rank
            )));
        }
        let mut p0: [*mut c_void; 6] = [
            (&raw mut a.tile_starts_u32).cast(),
            (&raw mut a.tile_lens_u32).cast(),
            (&raw mut a.seg_tok_ids_u32).cast(),
            (&raw mut a.tmp_f32).cast(),
            (&raw mut a.num_tiles).cast(),
            (&raw mut a.max_rank).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_multi_lora_grouped_zero_tmp",
            (a.num_tiles, 1, 1),
            (256, 1, 1),
            &mut p0,
        )?;
        let split_k = if a.k_in >= 2048 { 8 } else { 1 };
        let mut p1: [*mut c_void; 12] = [
            (&raw mut a.x_f16).cast(),
            (&raw mut a.a_pool_f16).cast(),
            (&raw mut a.tile_aids_u32).cast(),
            (&raw mut a.tile_starts_u32).cast(),
            (&raw mut a.tile_lens_u32).cast(),
            (&raw mut a.seg_tok_ids_u32).cast(),
            (&raw mut a.a_offsets_u64).cast(),
            (&raw mut a.ranks_u32).cast(),
            (&raw mut a.tmp_f32).cast(),
            (&raw mut a.num_tiles).cast(),
            (&raw mut a.k_in).cast(),
            (&raw mut a.max_rank).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_multi_lora_grouped_shrink_f16",
            (a.num_tiles, split_k, 1),
            (128, 1, 1),
            &mut p1,
        )?;
        let mut p2: [*mut c_void; 13] = [
            (&raw mut a.tmp_f32).cast(),
            (&raw mut a.b_pool_f16).cast(),
            (&raw mut a.y_f16).cast(),
            (&raw mut a.tile_aids_u32).cast(),
            (&raw mut a.tile_starts_u32).cast(),
            (&raw mut a.tile_lens_u32).cast(),
            (&raw mut a.seg_tok_ids_u32).cast(),
            (&raw mut a.b_offsets_u64).cast(),
            (&raw mut a.ranks_u32).cast(),
            (&raw mut a.scales_f32).cast(),
            (&raw mut a.num_tiles).cast(),
            (&raw mut a.n_out).cast(),
            (&raw mut a.max_rank).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_multi_lora_grouped_expand_add_f16",
            (a.n_out.div_ceil(128), a.num_tiles, 1),
            (256, 1, 1),
            &mut p2,
        )
    }

    /// Launch M59 sub-20us One-Shot Direct P2P AllReduce (`<= 64 KiB`, 128-bit `v4.f32`).
    pub fn p2p_allreduce_oneshot_f32_async(
        &self,
        mut a: P2pAllReduceOneShotArgs,
    ) -> Result<(), RuntimeError> {
        if a.world_size == 0 || a.world_size > 8 || a.n_elems == 0 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid p2p_allreduce_oneshot dims: world_size={}, n_elems={}",
                a.world_size, a.n_elems
            )));
        }
        let mut p: [*mut c_void; 4] = [
            (&raw mut a.peer_ptrs).cast(),
            (&raw mut a.out).cast(),
            (&raw mut a.world_size).cast(),
            (&raw mut a.n_elems).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_p2p_allreduce_oneshot_f32",
            (a.n_elems.div_ceil(1024), 1, 1),
            (256, 1, 1),
            &mut p,
        )
    }

    /// Launch M59 Two-Shot P2P Reduce-Scatter Phase 1 (`> 64 KiB`).
    pub fn p2p_allreduce_twoshot_rs_f32_async(
        &self,
        mut a: P2pTwoShotRsArgs,
    ) -> Result<(), RuntimeError> {
        if a.world_size == 0 || a.world_size > 8 || a.shard_len == 0 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid p2p_twoshot_rs dims: world_size={}, shard_len={}",
                a.world_size, a.shard_len
            )));
        }
        let mut p: [*mut c_void; 5] = [
            (&raw mut a.peer_ptrs).cast(),
            (&raw mut a.shard_out).cast(),
            (&raw mut a.world_size).cast(),
            (&raw mut a.shard_start).cast(),
            (&raw mut a.shard_len).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_p2p_allreduce_twoshot_rs_f32",
            (a.shard_len.div_ceil(1024), 1, 1),
            (256, 1, 1),
            &mut p,
        )
    }

    /// Launch M59 Two-Shot P2P All-Gather Phase 2 (`> 64 KiB`).
    pub fn p2p_allreduce_twoshot_ag_f32_async(
        &self,
        mut a: P2pTwoShotAgArgs,
    ) -> Result<(), RuntimeError> {
        if a.world_size == 0 || a.world_size > 8 || a.n_elems == 0 || a.shard_stride == 0 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid p2p_twoshot_ag dims: world_size={}, stride={}, n_elems={}",
                a.world_size, a.shard_stride, a.n_elems
            )));
        }
        let mut p: [*mut c_void; 5] = [
            (&raw mut a.reduced_ptrs).cast(),
            (&raw mut a.out).cast(),
            (&raw mut a.world_size).cast(),
            (&raw mut a.shard_stride).cast(),
            (&raw mut a.n_elems).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_p2p_allreduce_twoshot_ag_f32",
            (a.n_elems.div_ceil(1024), 1, 1),
            (256, 1, 1),
            &mut p,
        )
    }

    /// Launch M59 Fused P2P AllReduce + Residual Add + RMSNorm epilogue (eliminates 2 HBM round-trips).
    pub fn p2p_allreduce_resid_rmsnorm_f32_async(
        &self,
        mut a: P2pAllReduceResidRmsNormArgs,
    ) -> Result<(), RuntimeError> {
        if a.world_size == 0 || a.world_size > 8 || a.m_rows == 0 || a.d_model == 0 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid p2p_allreduce_resid_rmsnorm dims: ws={}, m={}, d={}",
                a.world_size, a.m_rows, a.d_model
            )));
        }
        let mut p: [*mut c_void; 9] = [
            (&raw mut a.peer_ptrs).cast(),
            (&raw mut a.residual).cast(),
            (&raw mut a.gamma).cast(),
            (&raw mut a.out_resid).cast(),
            (&raw mut a.out_norm).cast(),
            (&raw mut a.world_size).cast(),
            (&raw mut a.m_rows).cast(),
            (&raw mut a.d_model).cast(),
            (&raw mut a.eps).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_p2p_allreduce_resid_rmsnorm_f32",
            (a.m_rows, 1, 1),
            (256, 1, 1),
            &mut p,
        )
    }

    /// Launch M59 Async Expert-Parallel (EP) All-to-All Token Dispatch kernel.
    pub fn ep_alltoall_dispatch_f32_async(
        &self,
        mut a: EpAllToAllDispatchArgs,
    ) -> Result<(), RuntimeError> {
        if a.num_tokens == 0 || a.d_model == 0 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid ep_alltoall_dispatch dims: num_tokens={}, d={}",
                a.num_tokens, a.d_model
            )));
        }
        let mut p: [*mut c_void; 6] = [
            (&raw mut a.src).cast(),
            (&raw mut a.peer_dst_ptrs).cast(),
            (&raw mut a.dest_rank).cast(),
            (&raw mut a.dest_slot).cast(),
            (&raw mut a.num_tokens).cast(),
            (&raw mut a.d_model).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_ep_alltoall_dispatch_f32",
            (a.num_tokens, 1, 1),
            (256, 1, 1),
            &mut p,
        )
    }

    /// Launch M60 FP32 AdaLN-Zero Forward (`LayerNorm(x) * (1 + scale) + shift`).
    pub fn dit_adaln_mod_f32_async(&self, mut a: DitAdaLnModArgs) -> Result<(), RuntimeError> {
        if a.b == 0 || a.n == 0 || a.d == 0 {
            return Err(RuntimeError::InvalidArgument(
                "dit_adaln_mod_f32 requires non-zero b, n, d".to_owned(),
            ));
        }
        let mut p: [*mut c_void; 10] = [
            (&raw mut a.x).cast(),
            (&raw mut a.shift).cast(),
            (&raw mut a.scale).cast(),
            (&raw mut a.y).cast(),
            (&raw mut a.mean).cast(),
            (&raw mut a.rstd).cast(),
            (&raw mut a.b).cast(),
            (&raw mut a.n).cast(),
            (&raw mut a.d).cast(),
            (&raw mut a.eps).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_dit_adaln_mod_f32",
            (a.b * a.n, 1, 1),
            (256, 1, 1),
            &mut p,
        )
    }

    /// Launch M60 FP32 AdaLN-Zero Analytical Backward (`dx`, atomic `dshift`, `dscale`).
    pub fn dit_adaln_mod_bwd_f32_async(
        &self,
        mut a: DitAdaLnModBwdArgs,
    ) -> Result<(), RuntimeError> {
        if a.b == 0 || a.n == 0 || a.d == 0 {
            return Err(RuntimeError::InvalidArgument(
                "dit_adaln_mod_bwd_f32 requires non-zero b, n, d".to_owned(),
            ));
        }
        let mut p: [*mut c_void; 11] = [
            (&raw mut a.dy).cast(),
            (&raw mut a.x).cast(),
            (&raw mut a.scale).cast(),
            (&raw mut a.mean).cast(),
            (&raw mut a.rstd).cast(),
            (&raw mut a.dx).cast(),
            (&raw mut a.dshift).cast(),
            (&raw mut a.dscale).cast(),
            (&raw mut a.b).cast(),
            (&raw mut a.n).cast(),
            (&raw mut a.d).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_dit_adaln_mod_bwd_f32",
            (a.b * a.n, 1, 1),
            (256, 1, 1),
            &mut p,
        )
    }

    /// Launch M60 FP32 Gated Residual Forward (`x + gate * y`).
    pub fn dit_gated_res_f32_async(&self, mut a: DitGatedResArgs) -> Result<(), RuntimeError> {
        let tot = a.b * a.n * a.d;
        if tot == 0 {
            return Err(RuntimeError::InvalidArgument(
                "dit_gated_res_f32 requires non-zero dims".to_owned(),
            ));
        }
        let mut p: [*mut c_void; 7] = [
            (&raw mut a.x_or_dout).cast(),
            (&raw mut a.y).cast(),
            (&raw mut a.gate).cast(),
            (&raw mut a.out_or_dx).cast(),
            (&raw mut a.b).cast(),
            (&raw mut a.n).cast(),
            (&raw mut a.d).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_dit_gated_res_f32",
            (tot.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut p,
        )
    }

    /// Launch M60 FP32 Gated Residual Backward (`dx`, `dy`, atomic `dgate`).
    pub fn dit_gated_res_bwd_f32_async(&self, mut a: DitGatedResArgs) -> Result<(), RuntimeError> {
        let tot = a.b * a.n * a.d;
        if tot == 0 {
            return Err(RuntimeError::InvalidArgument(
                "dit_gated_res_bwd_f32 requires non-zero dims".to_owned(),
            ));
        }
        let mut p: [*mut c_void; 9] = [
            (&raw mut a.x_or_dout).cast(),
            (&raw mut a.y).cast(),
            (&raw mut a.gate).cast(),
            (&raw mut a.out_or_dx).cast(),
            (&raw mut a.dy).cast(),
            (&raw mut a.dgate).cast(),
            (&raw mut a.b).cast(),
            (&raw mut a.n).cast(),
            (&raw mut a.d).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_dit_gated_res_bwd_f32",
            (tot.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut p,
        )
    }

    /// Launch M60 Single-Pass FP16 AdaLN-Zero Forward (`D=1024` 128-bit single-pass fast path!).
    pub fn dit_adaln_mod_f16_async(&self, mut a: DitAdaLnModArgs) -> Result<(), RuntimeError> {
        if a.b == 0 || a.n == 0 || a.d == 0 {
            return Err(RuntimeError::InvalidArgument(
                "dit_adaln_mod_f16 requires non-zero dims".to_owned(),
            ));
        }
        let mut p: [*mut c_void; 8] = [
            (&raw mut a.x).cast(),
            (&raw mut a.shift).cast(),
            (&raw mut a.scale).cast(),
            (&raw mut a.y).cast(),
            (&raw mut a.b).cast(),
            (&raw mut a.n).cast(),
            (&raw mut a.d).cast(),
            (&raw mut a.eps).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_dit_adaln_mod_f16",
            (a.b * a.n, 1, 1),
            (128, 1, 1),
            &mut p,
        )
    }

    /// Launch M60 Super-Fused FP16 `x_next = x + gate*y` + `out_mod = AdaLN(x_next, shift2, scale2)`.
    pub fn dit_gated_res_adaln_f16_async(
        &self,
        mut a: DitGatedResAdaLnF16Args,
    ) -> Result<(), RuntimeError> {
        if a.b == 0 || a.n == 0 || a.d == 0 {
            return Err(RuntimeError::InvalidArgument(
                "dit_gated_res_adaln_f16 requires non-zero dims".to_owned(),
            ));
        }
        let mut p: [*mut c_void; 11] = [
            (&raw mut a.x).cast(),
            (&raw mut a.y).cast(),
            (&raw mut a.gate).cast(),
            (&raw mut a.shift2).cast(),
            (&raw mut a.scale2).cast(),
            (&raw mut a.x_next).cast(),
            (&raw mut a.out_mod).cast(),
            (&raw mut a.b).cast(),
            (&raw mut a.n).cast(),
            (&raw mut a.d).cast(),
            (&raw mut a.eps).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_dit_gated_res_adaln_f16",
            (a.b * a.n, 1, 1),
            (128, 1, 1),
            &mut p,
        )
    }

    /// Launch M60 3D Spatio-Temporal Axial RoPE (`is_f16 == true` for FP16, `false` for FP32).
    pub fn dit_rope3d_async(&self, mut a: DitRope3dArgs, is_f16: bool) -> Result<(), RuntimeError> {
        if a.bh == 0 || a.n == 0 || a.dh == 0 || !a.dh.is_multiple_of(2) {
            return Err(RuntimeError::InvalidArgument(
                "dit_rope3d requires non-zero bh, n and even dh".to_owned(),
            ));
        }
        let tot = a.bh * a.n * (a.dh / 2);
        let mut p: [*mut c_void; 7] = [
            (&raw mut a.q).cast(),
            (&raw mut a.k).cast(),
            (&raw mut a.cos3d).cast(),
            (&raw mut a.sin3d).cast(),
            (&raw mut a.bh).cast(),
            (&raw mut a.n).cast(),
            (&raw mut a.dh).cast(),
        ];
        let name = if is_f16 {
            "strata_rt_dit_rope3d_f16"
        } else {
            "strata_rt_dit_rope3d_f32"
        };
        self.launch_qwen4(name, (tot.div_ceil(256), 1, 1), (256, 1, 1), &mut p)
    }

    /// Launch M60 Fused Flow-Matching CFG + Euler step (`is_f16 == true` for FP16, `false` for FP32).
    pub fn dit_flow_cfg_euler_async(
        &self,
        mut a: DitFlowCfgEulerArgs,
        is_f16: bool,
    ) -> Result<(), RuntimeError> {
        if a.n_elems == 0 {
            return Err(RuntimeError::InvalidArgument(
                "dit_flow_cfg_euler requires n_elems > 0".to_owned(),
            ));
        }
        let mut p: [*mut c_void; 7] = [
            (&raw mut a.x).cast(),
            (&raw mut a.v_uncond).cast(),
            (&raw mut a.v_cond).cast(),
            (&raw mut a.x_out).cast(),
            (&raw mut a.n_elems).cast(),
            (&raw mut a.cfg).cast(),
            (&raw mut a.dt).cast(),
        ];
        let name = if is_f16 {
            "strata_rt_dit_flow_cfg_euler_f16"
        } else {
            "strata_rt_dit_flow_cfg_euler_f32"
        };
        self.launch_qwen4(name, (a.n_elems.div_ceil(256), 1, 1), (256, 1, 1), &mut p)
    }

    /// Launch M60 Tensor Core Block-Sparse / Sliding-3D Video FlashAttention (`D_h = 64` FP16).
    pub fn dit_video_flash_attn_f16_async(
        &self,
        mut a: DitVideoFlashAttnArgs,
    ) -> Result<(), RuntimeError> {
        if a.bh == 0 || a.n == 0 || a.tokens_per_frame == 0 {
            return Err(RuntimeError::InvalidArgument(
                "dit_video_flash_attn_f16 requires non-zero bh, n, tokens_per_frame".to_owned(),
            ));
        }
        let mut p: [*mut c_void; 9] = [
            (&raw mut a.q).cast(),
            (&raw mut a.k).cast(),
            (&raw mut a.v).cast(),
            (&raw mut a.out).cast(),
            (&raw mut a.bh).cast(),
            (&raw mut a.n).cast(),
            (&raw mut a.tokens_per_frame).cast(),
            (&raw mut a.frame_window).cast(),
            (&raw mut a.scale).cast(),
        ];
        self.launch_qwen4(
            "strata_rt_dit_video_flash_attn_f16",
            (a.n.div_ceil(64), a.bh, 1),
            (128, 1, 1),
            &mut p,
        )
    }
}
