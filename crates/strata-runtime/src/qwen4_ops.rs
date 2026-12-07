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
}
