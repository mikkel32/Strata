#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 49 — Zero-Copy C-ABI Exports for Qwen4-35B-A3B Core Decode & Parallel-Verify
//! PTX Kernels (Gated Residual, 256-Expert Top-8 Router, Gated DeltaNet + Rollback, QSA +
//! FP8 Indexer + Paged NVFP4 KV Cache, and Layer-2 Engram Fusion).

use strata_runtime::qwen4_ops::{
    Qwen4DeltaNetConvArgs, Qwen4DeltaNetCopySlotArgs, Qwen4DeltaNetRecurrenceArgs,
    Qwen4EngramFuseArgs, Qwen4ExpertUnionArgs, Qwen4GatedResidArgs, Qwen4LmHeadSampleArgs,
    Qwen4MoePrologueArgs, Qwen4QsaFlashDecodeArgs, Qwen4RopeNvfp4AppendArgs, Qwen4W4MoEDownArgs,
    Qwen4W4MoEGateUpArgs,
};

use crate::{raw_stream, with_state};

/// Launch fused 4-stream rank-256 Gated Residual + RMSNorm (+ optional scatter-back).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn strata_py_qwen4_gated_resid_rmsnorm(
    h_streams: u64,
    stream_alpha: u64,
    rms_w: u64,
    w_down: u64,
    w_up: u64,
    sublayer_out: u64,
    x_norm_out: u64,
    h_streams_out: u64,
    m_tokens: u32,
    d_model: u32,
    rank: u32,
    eps: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .qwen4_gated_resid_rmsnorm_async(Qwen4GatedResidArgs {
                h_streams,
                stream_alpha,
                rms_w,
                w_down,
                w_up,
                sublayer_out,
                x_norm_out,
                h_streams_out,
                m_tokens,
                d_model,
                rank,
                eps,
            });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Launch fused 4-stream combine + RMSNorm + 256-expert FP32 Top-8 router prologue.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn strata_py_qwen4_moe_prologue_top8(
    h_streams: u64,
    stream_alpha: u64,
    rms_w: u64,
    w_router_t: u64,
    x_norm_out: u64,
    top_ids_out: u64,
    top_weights_out: u64,
    m_tokens: u32,
    d_model: u32,
    n_experts: u32,
    top_k: u32,
    eps: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .qwen4_moe_prologue_top8_async(Qwen4MoePrologueArgs {
                h_streams,
                stream_alpha,
                rms_w,
                w_router_t,
                x_norm_out,
                top_ids_out,
                top_weights_out,
                m_tokens,
                d_model,
                n_experts,
                top_k,
                eps,
            });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Launch Layer-2 Engram fusion kernel (16 FP16 rows -> pool -> proj -> Conv1D -> gated residual).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn strata_py_qwen4_engram_fuse(
    engram_rows_f16: u64,
    head_w: u64,
    w_proj: u64,
    conv_state: u64,
    conv_w: u64,
    gate_w: u64,
    h_resid: u64,
    m_tokens: u32,
    d_model: u32,
    d_engram: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.qwen4_engram_fuse_async(Qwen4EngramFuseArgs {
            engram_rows_f16,
            head_w,
            w_proj,
            conv_state,
            conv_w,
            gate_w,
            h_resid,
            m_tokens,
            d_model,
            d_engram,
        });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Launch fused Qwen4 Gated DeltaNet Conv1D + SiLU + L2 QK norm + ring-buffered recurrence.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn strata_py_qwen4_deltanet_step(
    q_raw: u64,
    k_raw: u64,
    v_raw: u64,
    a_raw: u64,
    b_raw: u64,
    conv_w_q: u64,
    conv_w_k: u64,
    conv_w_v: u64,
    conv_q_ring: u64,
    conv_k_ring: u64,
    conv_v_ring: u64,
    s_ring: u64,
    src_slots: u64,
    dst_slots: u64,
    q_tmp: u64,
    k_tmp: u64,
    v_tmp: u64,
    y_out: u64,
    m_tokens: u32,
    n_v_heads: u32,
    n_qk_heads: u32,
    eps: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .qwen4_deltanet_conv_qknorm_async(Qwen4DeltaNetConvArgs {
                q_raw,
                k_raw,
                v_raw,
                conv_w_q,
                conv_w_k,
                conv_w_v,
                conv_q_ring,
                conv_k_ring,
                conv_v_ring,
                src_slots,
                dst_slots,
                q_out: q_tmp,
                k_out: k_tmp,
                v_out: v_tmp,
                m_tokens,
                n_v_heads,
                n_qk_heads,
                eps,
            })
            .and_then(|()| {
                st.kernels
                    .qwen4_deltanet_recurrence_async(Qwen4DeltaNetRecurrenceArgs {
                        q: q_tmp,
                        k: k_tmp,
                        v: v_tmp,
                        a_raw,
                        b_raw,
                        s_ring,
                        src_slots,
                        dst_slots,
                        y_out,
                        m_tokens,
                        n_v_heads,
                        n_qk_heads,
                    })
            });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Launch exact bitwise `< 10 us` DeltaNet ring-slot rollback copy (`src_slot -> dst_slot`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn strata_py_qwen4_deltanet_copy_slot(
    s_ring: u64,
    conv_q_ring: u64,
    conv_k_ring: u64,
    conv_v_ring: u64,
    src_slot_ptr: u64,
    src_slot_imm: u32,
    dst_slot: u32,
    n_v_heads: u32,
    n_qk_heads: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .qwen4_deltanet_copy_slot_async(Qwen4DeltaNetCopySlotArgs {
                s_ring,
                conv_q_ring,
                conv_k_ring,
                conv_v_ring,
                src_slot_ptr,
                src_slot_imm,
                dst_slot,
                n_v_heads,
                n_qk_heads,
            });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Launch O(1) zero-copy GPU ring-slot pointer commit (`< 5 us`, 0 bytes moved, `0.00e0` bitwise).
#[unsafe(no_mangle)]
pub extern "C" fn strata_py_qwen4_deltanet_commit_slot(
    slot_table: u64,
    accepted_len_ptr: u64,
    active_slot_out: u64,
    next_src_slots: u64,
    max_len: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.qwen4_deltanet_commit_slot_async(
            slot_table,
            accepted_len_ptr,
            active_slot_out,
            next_src_slots,
            max_len,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Launch Qwen4 partial RoPE-64 + paged NVFP4 KV cache append.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn strata_py_qwen4_rope64_nvfp4_kv_append(
    q_in: u64,
    k_in: u64,
    v_in: u64,
    inv_freq: u64,
    positions: u64,
    write_block_ids: u64,
    write_slot_ids: u64,
    q_out: u64,
    k_rot_out: u64,
    k_cache_q: u64,
    k_cache_scale: u64,
    v_cache_q: u64,
    v_cache_scale: u64,
    m_tokens: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .qwen4_rope64_nvfp4_kv_append_async(Qwen4RopeNvfp4AppendArgs {
                q_in,
                k_in,
                v_in,
                inv_freq,
                positions,
                write_block_ids,
                write_slot_ids,
                q_out,
                k_rot_out,
                k_cache_q,
                k_cache_scale,
                v_cache_q,
                v_cache_scale,
                m_tokens,
                n_q_heads,
                n_kv_heads,
            });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Launch Qwen4 FP8 Block Indexer score + exact 4-pass radix Top-K block selection.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn strata_py_qwen4_qsa_fp8_indexer(
    q_idx: u64,
    q_w: u64,
    k_idx_fp8: u64,
    k_idx_scale: u64,
    scores_buf: u64,
    selected_blocks_out: u64,
    m_tokens: u32,
    num_blocks: u32,
    k_sel: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.qwen4_qsa_fp8_indexer_async(
            q_idx,
            q_w,
            k_idx_fp8,
            k_idx_scale,
            scores_buf,
            selected_blocks_out,
            m_tokens,
            num_blocks,
            k_sel,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Launch Qwen4 QSA Split-KV Flash-Decode over paged NVFP4 KV blocks + tree mask + LSE reduce.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn strata_py_qwen4_qsa_flash_decode_nvfp4(
    q: u64,
    k_cache_q: u64,
    k_cache_scale: u64,
    v_cache_q: u64,
    v_cache_scale: u64,
    selected_blocks: u64,
    page_table: u64,
    k_cur: u64,
    v_cur: u64,
    tree_mask: u64,
    partial_o: u64,
    partial_m: u64,
    partial_l: u64,
    out: u64,
    m_tokens: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    k_sel: u32,
    n_splits: u32,
    scale: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .qwen4_qsa_flash_decode_nvfp4_async(Qwen4QsaFlashDecodeArgs {
                q,
                k_cache_q,
                k_cache_scale,
                v_cache_q,
                v_cache_scale,
                selected_blocks,
                page_table,
                k_cur,
                v_cur,
                tree_mask,
                partial_o,
                partial_m,
                partial_l,
                out,
                m_tokens,
                n_q_heads,
                n_kv_heads,
                k_sel,
                n_splits,
                scale,
            });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Launch in-GPU CSR Expert-Union Coalescing kernel (M50).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn strata_py_qwen4_moe_build_expert_union(
    top_ids: u64,
    top_weights: u64,
    union_expert_ids: u64,
    bucket_offsets: u64,
    bucket_tok_ids: u64,
    bucket_weights: u64,
    num_union_out: u64,
    m_tokens: u32,
    top_k: u32,
    n_experts: u32,
    shared_expert_id: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .qwen4_moe_build_expert_union_async(Qwen4ExpertUnionArgs {
                top_ids,
                top_weights,
                union_expert_ids,
                bucket_offsets,
                bucket_tok_ids,
                bucket_weights,
                num_union_out,
                m_tokens,
                top_k,
                n_experts,
                shared_expert_id,
            });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Launch fused W4A16/W5A16 Decode-MoE (`gate_up_swiglu` + `down_scatter`) over Expert-Union CSR buckets.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn strata_py_qwen4_w4a16_decode_moe(
    x: u64,
    w_gate_q: u64,
    w_gate_s: u64,
    w_up_q: u64,
    w_up_s: u64,
    w_down_q: u64,
    w_down_hi: u64,
    w_down_s: u64,
    union_expert_ids: u64,
    bucket_offsets: u64,
    bucket_tok_ids: u64,
    bucket_weights: u64,
    num_union_ptr: u64,
    h_inter: u64,
    out: u64,
    d_model: u32,
    i_dim: u32,
    max_union: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .qwen4_w4a16_moe_gate_up_swiglu_async(Qwen4W4MoEGateUpArgs {
                x,
                w_gate_q,
                w_gate_s,
                w_up_q,
                w_up_s,
                union_expert_ids,
                bucket_offsets,
                bucket_tok_ids,
                num_union_ptr,
                h_out: h_inter,
                d_model,
                i_dim,
                num_union_imm: max_union,
            })
            .and_then(|()| {
                st.kernels
                    .qwen4_w4a16_w5_moe_down_scatter_async(Qwen4W4MoEDownArgs {
                        h_in: h_inter,
                        w_down_q,
                        w_down_hi,
                        w_down_s,
                        union_expert_ids,
                        bucket_offsets,
                        bucket_tok_ids,
                        bucket_weights,
                        num_union_ptr,
                        out,
                        d_model,
                        i_dim,
                        num_union_imm: max_union,
                    })
            });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Launch Multi-SM Split-V 248,320-vocab fused LM Head (W4A16 or FP16) + exact GPU Sampler.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn strata_py_qwen4_lm_head_sample(
    x: u64,
    w_primary: u64,
    w_scales: u64,
    is_w4: u32,
    seen_tokens: u64,
    cand_vals: u64,
    cand_ids: u64,
    out_token: u64,
    out_prob: u64,
    m_tokens: u32,
    vocab: u32,
    d_model: u32,
    n_splits_v: u32,
    top_k: u32,
    num_seen: u32,
    seed: u32,
    step: u32,
    greedy: u32,
    inv_temp: f32,
    rep_penalty: f32,
    pres_penalty: f32,
    top_p: f32,
    min_p: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .qwen4_lm_head_sample_async(Qwen4LmHeadSampleArgs {
                x,
                w_primary,
                w_scales,
                is_w4: is_w4 != 0,
                seen_tokens,
                cand_vals,
                cand_ids,
                out_token,
                out_prob,
                m_tokens,
                vocab,
                d_model,
                n_splits_v,
                top_k,
                num_seen,
                seed,
                step,
                greedy: greedy != 0,
                inv_temp,
                rep_penalty,
                pres_penalty,
                top_p,
                min_p,
            });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}
