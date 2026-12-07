"""Milestone 49 — Zero-Copy PyTorch Wrappers for Qwen4-35B-A3B Core Decode & Parallel-Verify Kernels."""

from __future__ import annotations

from typing import Optional, Tuple
import math
import torch

from ._ffi import get_lib


def _stream_ptr(t: torch.Tensor) -> int:
    return int(torch.cuda.current_stream(t.device).cuda_stream)


def qwen4_gated_resid_rmsnorm(
    h_streams: torch.Tensor,
    stream_alpha: torch.Tensor,
    rms_w: torch.Tensor,
    w_down: Optional[torch.Tensor] = None,
    w_up: Optional[torch.Tensor] = None,
    sublayer_out: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fused 4-stream rank-256 Gated Residual combine + RMSNorm (+ optional scatter-back)."""
    h_streams = h_streams.contiguous()
    stream_alpha = stream_alpha.contiguous()
    rms_w = rms_w.contiguous()
    m_tokens, n_streams, d_model = h_streams.shape
    if n_streams != 4:
        raise ValueError(f"Expected 4 residual streams, got {n_streams}")
    x_norm = torch.empty((m_tokens, d_model), dtype=torch.float32, device=h_streams.device)
    if sublayer_out is not None:
        assert w_down is not None and w_up is not None
        w_down = w_down.contiguous()
        w_up = w_up.contiguous()
        sublayer_out = sublayer_out.contiguous()
        h_out = torch.empty_like(h_streams)
        rank = w_down.shape[0]
        p_wd, p_wu, p_sub, p_ho = (
            w_down.data_ptr(),
            w_up.data_ptr(),
            sublayer_out.data_ptr(),
            h_out.data_ptr(),
        )
    else:
        h_out = None
        rank = 0
        p_wd = p_wu = p_sub = p_ho = 0

    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_gated_resid_rmsnorm(
            h_streams.data_ptr(),
            stream_alpha.data_ptr(),
            rms_w.data_ptr(),
            p_wd,
            p_wu,
            p_sub,
            x_norm.data_ptr(),
            p_ho,
            m_tokens,
            d_model,
            rank,
            float(eps),
            _stream_ptr(h_streams),
        ),
        "strata_py_qwen4_gated_resid_rmsnorm",
    )
    return x_norm, h_out


def qwen4_moe_prologue_top8(
    h_streams: torch.Tensor,
    stream_alpha: torch.Tensor,
    rms_w: torch.Tensor,
    w_router_t: torch.Tensor,
    top_k: int = 8,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch 4-stream combine + RMSNorm + 256-expert FP32 Top-8 router prologue."""
    h_streams = h_streams.contiguous()
    stream_alpha = stream_alpha.contiguous()
    rms_w = rms_w.contiguous()
    w_router_t = w_router_t.contiguous()
    m_tokens, _, d_model = h_streams.shape
    n_experts = w_router_t.shape[1]
    x_norm = torch.empty((m_tokens, d_model), dtype=torch.float32, device=h_streams.device)
    top_ids = torch.empty((m_tokens, top_k), dtype=torch.int32, device=h_streams.device)
    top_w = torch.empty((m_tokens, top_k), dtype=torch.float32, device=h_streams.device)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_moe_prologue_top8(
            h_streams.data_ptr(),
            stream_alpha.data_ptr(),
            rms_w.data_ptr(),
            w_router_t.data_ptr(),
            x_norm.data_ptr(),
            top_ids.data_ptr(),
            top_w.data_ptr(),
            m_tokens,
            d_model,
            n_experts,
            top_k,
            float(eps),
            _stream_ptr(h_streams),
        ),
        "strata_py_qwen4_moe_prologue_top8",
    )
    return x_norm, top_ids, top_w


def qwen4_engram_fuse(
    engram_rows_f16: torch.Tensor,
    head_w: torch.Tensor,
    w_proj: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    gate_w: torch.Tensor,
    h_resid: torch.Tensor,
) -> torch.Tensor:
    """In-place Layer-2 Engram fusion (16 FP16 rows -> pool -> proj -> Conv1D -> gated residual)."""
    engram_rows_f16 = engram_rows_f16.contiguous()
    m_tokens, _, d_engram = engram_rows_f16.shape
    d_model = h_resid.shape[1]
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_engram_fuse(
            engram_rows_f16.data_ptr(),
            head_w.contiguous().data_ptr(),
            w_proj.contiguous().data_ptr(),
            conv_state.data_ptr(),
            conv_w.contiguous().data_ptr(),
            gate_w.contiguous().data_ptr(),
            h_resid.data_ptr(),
            m_tokens,
            d_model,
            d_engram,
            _stream_ptr(h_resid),
        ),
        "strata_py_qwen4_engram_fuse",
    )
    return h_resid


def qwen4_deltanet_step(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    a_raw: torch.Tensor,
    b_raw: torch.Tensor,
    conv_w_q: torch.Tensor,
    conv_w_k: torch.Tensor,
    conv_w_v: torch.Tensor,
    conv_q_ring: torch.Tensor,
    conv_k_ring: torch.Tensor,
    conv_v_ring: torch.Tensor,
    s_ring: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    q_tmp: Optional[torch.Tensor] = None,
    k_tmp: Optional[torch.Tensor] = None,
    v_tmp: Optional[torch.Tensor] = None,
    y_out: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused Qwen4 Gated DeltaNet (`32V/16QK/D128`) decode/parallel-verify (`M=1..16`)."""
    m_tokens, n_qk, d_head = q_raw.shape
    n_v = v_raw.shape[1]
    if d_head != 128:
        raise ValueError(f"DeltaNet kernel expects d_head=128, got {d_head}")
    if q_tmp is None:
        q_tmp = torch.empty_like(q_raw)
    if k_tmp is None:
        k_tmp = torch.empty_like(k_raw)
    if v_tmp is None:
        v_tmp = torch.empty_like(v_raw)
    if y_out is None:
        y_out = torch.empty_like(v_raw)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_deltanet_step(
            q_raw.contiguous().data_ptr(),
            k_raw.contiguous().data_ptr(),
            v_raw.contiguous().data_ptr(),
            a_raw.contiguous().data_ptr(),
            b_raw.contiguous().data_ptr(),
            conv_w_q.contiguous().data_ptr(),
            conv_w_k.contiguous().data_ptr(),
            conv_w_v.contiguous().data_ptr(),
            conv_q_ring.data_ptr(),
            conv_k_ring.data_ptr(),
            conv_v_ring.data_ptr(),
            s_ring.data_ptr(),
            src_slots.contiguous().data_ptr(),
            dst_slots.contiguous().data_ptr(),
            q_tmp.data_ptr(),
            k_tmp.data_ptr(),
            v_tmp.data_ptr(),
            y_out.data_ptr(),
            m_tokens,
            n_v,
            n_qk,
            float(eps),
            _stream_ptr(q_raw),
        ),
        "strata_py_qwen4_deltanet_step",
    )
    return y_out


def qwen4_deltanet_copy_slot(
    s_ring: torch.Tensor,
    conv_q_ring: torch.Tensor,
    conv_k_ring: torch.Tensor,
    conv_v_ring: torch.Tensor,
    src_slot: int,
    dst_slot: int,
) -> None:
    """Bit-exact (`0.00e0`) vectorized ring-slot rollback copy (`src_slot -> dst_slot`)."""
    n_v = s_ring.shape[1]
    n_qk = conv_q_ring.shape[1]
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_deltanet_copy_slot(
            s_ring.data_ptr(),
            conv_q_ring.data_ptr(),
            conv_k_ring.data_ptr(),
            conv_v_ring.data_ptr(),
            0,
            int(src_slot),
            int(dst_slot),
            n_v,
            n_qk,
            _stream_ptr(s_ring),
        ),
        "strata_py_qwen4_deltanet_copy_slot",
    )


def qwen4_deltanet_commit_slot(
    slot_table: torch.Tensor,
    accepted_len: torch.Tensor,
    active_slot_out: torch.Tensor,
    next_src_slots: Optional[torch.Tensor] = None,
    max_len: int = 16,
) -> None:
    """O(1) zero-copy GPU ring-slot pointer commit (`< 5 us`, 0 bytes moved, `0.00e0` bitwise)."""
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_deltanet_commit_slot(
            slot_table.data_ptr(),
            accepted_len.data_ptr(),
            active_slot_out.data_ptr(),
            0 if next_src_slots is None else next_src_slots.data_ptr(),
            int(max_len),
            _stream_ptr(slot_table),
        ),
        "strata_py_qwen4_deltanet_commit_slot",
    )


def qwen4_rope64_nvfp4_kv_append(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    inv_freq: torch.Tensor,
    positions: torch.Tensor,
    write_block_ids: torch.Tensor,
    write_slot_ids: torch.Tensor,
    k_cache_q: torch.Tensor,
    k_cache_scale: torch.Tensor,
    v_cache_q: torch.Tensor,
    v_cache_scale: torch.Tensor,
    q_out: Optional[torch.Tensor] = None,
    k_rot_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply partial RoPE-64 (`0..64` rotated, `64..256` untouched) & append paged NVFP4 KV."""
    m_tokens, n_q, _ = q_in.shape
    n_kv = k_in.shape[1]
    if q_out is None:
        q_out = torch.empty_like(q_in)
    p_krot = 0 if k_rot_out is None else k_rot_out.data_ptr()
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_rope64_nvfp4_kv_append(
            q_in.contiguous().data_ptr(),
            k_in.contiguous().data_ptr(),
            v_in.contiguous().data_ptr(),
            inv_freq.contiguous().data_ptr(),
            positions.contiguous().data_ptr(),
            write_block_ids.contiguous().data_ptr(),
            write_slot_ids.contiguous().data_ptr(),
            q_out.data_ptr(),
            p_krot,
            k_cache_q.data_ptr(),
            k_cache_scale.data_ptr(),
            v_cache_q.data_ptr(),
            v_cache_scale.data_ptr(),
            m_tokens,
            n_q,
            n_kv,
            _stream_ptr(q_in),
        ),
        "strata_py_qwen4_rope64_nvfp4_kv_append",
    )
    return q_out, k_rot_out


def qwen4_qsa_fp8_indexer(
    q_idx: torch.Tensor,
    q_w: torch.Tensor,
    k_idx_fp8: torch.Tensor,
    k_idx_scale: torch.Tensor,
    k_sel: int = 512,
    scores_buf: Optional[torch.Tensor] = None,
    selected_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Score FP8 E4M3FN block summary keys and run exact 4-pass IEEE-754 Radix Top-K."""
    m_tokens = q_idx.shape[0]
    num_blocks = k_idx_fp8.shape[0]
    if scores_buf is None:
        scores_buf = torch.empty((m_tokens, max(1, num_blocks)), dtype=torch.float32, device=q_idx.device)
    if selected_out is None:
        selected_out = torch.empty((m_tokens, k_sel), dtype=torch.int32, device=q_idx.device)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_qsa_fp8_indexer(
            q_idx.contiguous().data_ptr(),
            q_w.contiguous().data_ptr(),
            k_idx_fp8.contiguous().data_ptr(),
            k_idx_scale.contiguous().data_ptr(),
            scores_buf.data_ptr(),
            selected_out.data_ptr(),
            m_tokens,
            num_blocks,
            k_sel,
            _stream_ptr(q_idx),
        ),
        "strata_py_qwen4_qsa_fp8_indexer",
    )
    return selected_out


def qwen4_qsa_flash_decode_nvfp4(
    q: torch.Tensor,
    k_cache_q: torch.Tensor,
    k_cache_scale: torch.Tensor,
    v_cache_q: torch.Tensor,
    v_cache_scale: torch.Tensor,
    selected_blocks: torch.Tensor,
    page_table: Optional[torch.Tensor] = None,
    k_cur: Optional[torch.Tensor] = None,
    v_cur: Optional[torch.Tensor] = None,
    tree_mask: Optional[torch.Tensor] = None,
    n_splits: int = 8,
    scale: Optional[float] = None,
    partial_bufs: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Split-KV Flash-Decode over paged NVFP4 blocks (`16Q/2KV/D256`) + speculative tree mask."""
    m_tokens, n_q, d_head = q.shape
    n_kv = k_cache_q.shape[2]
    k_sel = selected_blocks.shape[1]
    if scale is None:
        scale = 1.0 / math.sqrt(d_head)
    if partial_bufs is None:
        po = torch.empty((m_tokens * n_q, n_splits, d_head), dtype=torch.float32, device=q.device)
        pm = torch.empty((m_tokens * n_q, n_splits), dtype=torch.float32, device=q.device)
        pl = torch.empty((m_tokens * n_q, n_splits), dtype=torch.float32, device=q.device)
    else:
        po, pm, pl = partial_bufs
    if out is None:
        out = torch.empty_like(q)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_qsa_flash_decode_nvfp4(
            q.contiguous().data_ptr(),
            k_cache_q.data_ptr(),
            k_cache_scale.data_ptr(),
            v_cache_q.data_ptr(),
            v_cache_scale.data_ptr(),
            selected_blocks.contiguous().data_ptr(),
            0 if page_table is None else page_table.contiguous().data_ptr(),
            0 if k_cur is None else k_cur.contiguous().data_ptr(),
            0 if v_cur is None else v_cur.contiguous().data_ptr(),
            0 if tree_mask is None else tree_mask.contiguous().data_ptr(),
            po.data_ptr(),
            pm.data_ptr(),
            pl.data_ptr(),
            out.data_ptr(),
            m_tokens,
            n_q,
            n_kv,
            k_sel,
            n_splits,
            float(scale),
            _stream_ptr(q),
        ),
        "strata_py_qwen4_qsa_flash_decode_nvfp4",
    )
    return out


def qwen4_moe_build_expert_union(
    top_ids: torch.Tensor,
    top_weights: torch.Tensor,
    n_experts: int = 256,
    shared_expert_id: Optional[int] = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """In-GPU CSR Expert-Union Coalescing (`M=1..16`, 0 host sync).

    Returns `(union_expert_ids, bucket_offsets, bucket_tok_ids, bucket_weights, num_union)`.
    """
    m_tokens, top_k = top_ids.shape
    max_union = min(n_experts, m_tokens * top_k) + (1 if shared_expert_id is not None else 0)
    max_slots = m_tokens * (top_k + (1 if shared_expert_id is not None else 0))
    dev = top_ids.device
    union_expert_ids = torch.empty((max_union,), dtype=torch.int32, device=dev)
    bucket_offsets = torch.empty((max_union + 1,), dtype=torch.int32, device=dev)
    bucket_tok_ids = torch.empty((max_slots,), dtype=torch.int32, device=dev)
    bucket_weights = torch.empty((max_slots,), dtype=torch.float32, device=dev)
    num_union = torch.empty((1,), dtype=torch.int32, device=dev)
    sh_id = 0xFFFFFFFF if shared_expert_id is None else int(shared_expert_id)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_moe_build_expert_union(
            top_ids.contiguous().data_ptr(),
            top_weights.contiguous().data_ptr(),
            union_expert_ids.data_ptr(),
            bucket_offsets.data_ptr(),
            bucket_tok_ids.data_ptr(),
            bucket_weights.data_ptr(),
            num_union.data_ptr(),
            m_tokens,
            top_k,
            n_experts,
            sh_id,
            _stream_ptr(top_ids),
        ),
        "strata_py_qwen4_moe_build_expert_union",
    )
    return union_expert_ids, bucket_offsets, bucket_tok_ids, bucket_weights, num_union


def qwen4_w4a16_decode_moe(
    x: torch.Tensor,
    w_gate_q: torch.Tensor,
    w_gate_s: torch.Tensor,
    w_up_q: torch.Tensor,
    w_up_s: torch.Tensor,
    w_down_q: torch.Tensor,
    w_down_s: torch.Tensor,
    union_expert_ids: torch.Tensor,
    bucket_offsets: torch.Tensor,
    bucket_tok_ids: torch.Tensor,
    bucket_weights: torch.Tensor,
    num_union: Optional[torch.Tensor] = None,
    w_down_hi: Optional[torch.Tensor] = None,
    i_dim: int = 512,
    h_inter: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    zero_out: bool = True,
    use_tc: bool = False,
) -> torch.Tensor:
    """Roofline W4A16/W5A16 (`5-bit down_proj`) Decode-MoE over CSR Expert-Union buckets."""
    m_tokens, d_model = x.shape
    max_union = union_expert_ids.shape[0]
    max_slots = bucket_tok_ids.shape[0]
    if h_inter is None:
        h_inter = torch.empty((max_slots, i_dim), dtype=torch.float32, device=x.device)
    if out is None:
        out = torch.zeros((m_tokens, d_model), dtype=torch.float32, device=x.device)
    elif zero_out:
        out.zero_()
    x_c = x.contiguous()
    lib = get_lib()
    if use_tc and w_down_hi is None:
        lib.check(
            lib.cdll.strata_py_qwen4_w4a16_decode_moe_tc(
                x_c.data_ptr(),
                w_gate_q.data_ptr(),
                w_gate_s.data_ptr(),
                w_up_q.data_ptr(),
                w_up_s.data_ptr(),
                w_down_q.data_ptr(),
                w_down_s.data_ptr(),
                union_expert_ids.data_ptr(),
                bucket_offsets.data_ptr(),
                bucket_tok_ids.data_ptr(),
                bucket_weights.data_ptr(),
                0 if num_union is None else num_union.data_ptr(),
                h_inter.data_ptr(),
                out.data_ptr(),
                d_model,
                i_dim,
                max_union,
                _stream_ptr(x_c),
            ),
            "strata_py_qwen4_w4a16_decode_moe_tc",
        )
    else:
        lib.check(
            lib.cdll.strata_py_qwen4_w4a16_decode_moe(
                x_c.data_ptr(),
                w_gate_q.data_ptr(),
                w_gate_s.data_ptr(),
                w_up_q.data_ptr(),
                w_up_s.data_ptr(),
                w_down_q.data_ptr(),
                0 if w_down_hi is None else w_down_hi.data_ptr(),
                w_down_s.data_ptr(),
                union_expert_ids.data_ptr(),
                bucket_offsets.data_ptr(),
                bucket_tok_ids.data_ptr(),
                bucket_weights.data_ptr(),
                0 if num_union is None else num_union.data_ptr(),
                h_inter.data_ptr(),
                out.data_ptr(),
                d_model,
                i_dim,
                max_union,
                _stream_ptr(x_c),
            ),
            "strata_py_qwen4_w4a16_decode_moe",
        )
    return out


def qwen4_lm_head_sample(
    x: torch.Tensor,
    w_primary: torch.Tensor,
    w_scales: Optional[torch.Tensor] = None,
    is_w4: bool = False,
    seen_tokens: Optional[torch.Tensor] = None,
    top_k: int = 20,
    temperature: float = 1.0,
    top_p: float = 0.95,
    min_p: float = 0.0,
    rep_penalty: float = 1.0,
    pres_penalty: float = 0.0,
    greedy: bool = False,
    seed: int = 0x5050,
    step: int = 0,
    n_splits_v: int = 64,
    cand_bufs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    out_bufs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """248,320-vocab Split-V Fused LM Head (W4A16 or FP16) + Exact GPU Sampler (0 full-vocab dump, 0 sync)."""
    m_tokens, d_model = x.shape
    vocab = w_primary.shape[0]
    k_eff = max(1, min(64, int(top_k)))
    dev = x.device
    if cand_bufs is None:
        cand_vals = torch.empty((m_tokens, n_splits_v, k_eff), dtype=torch.float32, device=dev)
        cand_ids = torch.empty((m_tokens, n_splits_v, k_eff), dtype=torch.int32, device=dev)
    else:
        cand_vals, cand_ids = cand_bufs
    if out_bufs is None:
        out_token = torch.empty((m_tokens,), dtype=torch.int32, device=dev)
        out_prob = torch.empty((m_tokens,), dtype=torch.float32, device=dev)
    else:
        out_token, out_prob = out_bufs
    inv_temp = 1.0 if temperature <= 0.0 else (1.0 / float(temperature))
    num_seen = 0 if seen_tokens is None else int(seen_tokens.numel())
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_lm_head_sample(
            x.contiguous().data_ptr(),
            w_primary.data_ptr(),
            0 if w_scales is None else w_scales.data_ptr(),
            1 if is_w4 else 0,
            0 if seen_tokens is None else seen_tokens.contiguous().data_ptr(),
            cand_vals.data_ptr(),
            cand_ids.data_ptr(),
            out_token.data_ptr(),
            out_prob.data_ptr(),
            m_tokens,
            vocab,
            d_model,
            n_splits_v,
            k_eff,
            num_seen,
            int(seed) & 0xFFFFFFFF,
            int(step) & 0xFFFFFFFF,
            1 if greedy else 0,
            float(inv_temp),
            float(rep_penalty),
            float(pres_penalty),
            float(top_p),
            float(min_p),
            _stream_ptr(x),
        ),
        "strata_py_qwen4_lm_head_sample",
    )
    return out_token, out_prob


def qwen4_dflash2_fuse_taps(
    taps: torch.Tensor,
    tap_alpha: torch.Tensor,
    draft_ids: torch.Tensor,
    slot_scale: torch.Tensor,
    rms_w: torch.Tensor,
    embed_table: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-recompute 5-tap hidden fusion (`[19,23,27,31,35]`) + RMSNorm + draft embeddings."""
    w_slots = int(draft_ids.shape[0])
    d_model = int(taps.shape[1])
    if out is None:
        out = torch.empty((w_slots, d_model), dtype=torch.float32, device=taps.device)
    taps_c = taps.contiguous()
    alpha_c = tap_alpha.contiguous()
    emb_c = None if embed_table is None else embed_table.contiguous()
    dids_c = draft_ids.contiguous()
    sc_c = slot_scale.contiguous()
    rmsw_c = rms_w.contiguous()
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_dflash2_fuse_taps(
            taps_c.data_ptr(),
            alpha_c.data_ptr(),
            0 if emb_c is None else emb_c.data_ptr(),
            dids_c.data_ptr(),
            sc_c.data_ptr(),
            rmsw_c.data_ptr(),
            out.data_ptr(),
            w_slots,
            d_model,
            float(eps),
            _stream_ptr(taps_c),
        ),
        "strata_py_qwen4_dflash2_fuse_taps",
    )
    return out


def qwen4_dflash2_w4_linear(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    apply_silu: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Multi-token (`M=1..16`) W4A16 linear streaming `W_q` ONCE from HBM across all `M` slots."""
    m_tokens, k_in = x.shape
    n_out = w_q.shape[0]
    if out is None:
        out = torch.empty((m_tokens, n_out), dtype=torch.float32, device=x.device)
    x_c = x.contiguous()
    res_c = None if residual is None else residual.contiguous()
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_dflash2_w4_linear(
            x_c.data_ptr(),
            w_q.data_ptr(),
            w_s.data_ptr(),
            0 if res_c is None else res_c.data_ptr(),
            out.data_ptr(),
            m_tokens,
            n_out,
            k_in,
            1 if apply_silu else 0,
            _stream_ptr(x_c),
        ),
        "strata_py_qwen4_dflash2_w4_linear",
    )
    return out


def qwen4_dflash2_gqa_attn(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    k_hist: Optional[torch.Tensor] = None,
    v_hist: Optional[torch.Tensor] = None,
    attn_mask: Optional[torch.Tensor] = None,
    window: int = 2048,
    scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """DFlash 2 sliding-window (`<= 2048`) GQA attention (`16Q/2KV/D128`) with block/tree mask."""
    w_slots, n_q, d_head = q.shape
    n_kv = k_blk.shape[1]
    hist_len = 0 if k_hist is None else int(k_hist.shape[0])
    if scale is None:
        scale = 1.0 / math.sqrt(d_head)
    if out is None:
        out = torch.empty_like(q)
    q_c = q.contiguous()
    kh_c = None if k_hist is None else k_hist.contiguous()
    vh_c = None if v_hist is None else v_hist.contiguous()
    kb_c = k_blk.contiguous()
    vb_c = v_blk.contiguous()
    mask_c = None if attn_mask is None else attn_mask.contiguous()
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_dflash2_gqa_attn(
            q_c.data_ptr(),
            0 if kh_c is None else kh_c.data_ptr(),
            0 if vh_c is None else vh_c.data_ptr(),
            kb_c.data_ptr(),
            vb_c.data_ptr(),
            0 if mask_c is None else mask_c.data_ptr(),
            out.data_ptr(),
            w_slots,
            n_q,
            n_kv,
            hist_len,
            window,
            float(scale),
            _stream_ptr(q_c),
        ),
        "strata_py_qwen4_dflash2_gqa_attn",
    )
    return out


def qwen4_dflash2_tree_select(
    cand_scores: torch.Tensor,
    cand_parents: torch.Tensor,
    cand_tokens: torch.Tensor,
    w_select: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select Top-`W` (`<=16`) speculative tree nodes on GPU returning `(parents, tokens, depths, mask)`."""
    n_cands = int(cand_scores.shape[0])
    dev = cand_scores.device
    out_parents = torch.empty((w_select,), dtype=torch.int32, device=dev)
    out_tokens = torch.empty((w_select,), dtype=torch.int32, device=dev)
    out_depths = torch.empty((w_select,), dtype=torch.int32, device=dev)
    out_mask = torch.empty((w_select,), dtype=torch.int32, device=dev)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_dflash2_tree_select(
            cand_scores.contiguous().data_ptr(),
            cand_parents.contiguous().data_ptr(),
            cand_tokens.contiguous().data_ptr(),
            out_parents.data_ptr(),
            out_tokens.data_ptr(),
            out_depths.data_ptr(),
            out_mask.data_ptr(),
            n_cands,
            w_select,
            _stream_ptr(cand_scores),
        ),
        "strata_py_qwen4_dflash2_tree_select",
    )
    return out_parents, out_tokens, out_depths, out_mask


def qwen4_spec_reject_sample(
    target_probs: torch.Tensor,
    target_ids: torch.Tensor,
    draft_probs: torch.Tensor,
    draft_tok_ids: torch.Tensor,
    parent_ids: torch.Tensor,
    slot_table: Optional[torch.Tensor] = None,
    kv_len: Optional[torch.Tensor] = None,
    greedy: bool = True,
    seed: int = 0x5151,
    step: int = 0,
    out_tokens: Optional[torch.Tensor] = None,
    out_count: Optional[torch.Tensor] = None,
    out_last_node: Optional[torch.Tensor] = None,
    out_active_slot: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% GPU-resident exact lossless speculative chain/tree rejection sampler + 0-sync commit."""
    w_nodes, k_cand = target_probs.shape
    dev = target_probs.device
    if out_tokens is None:
        out_tokens = torch.empty((w_nodes + 1,), dtype=torch.int32, device=dev)
    if out_count is None:
        out_count = torch.empty((1,), dtype=torch.int32, device=dev)
    if out_last_node is None:
        out_last_node = torch.empty((1,), dtype=torch.int32, device=dev)
    if out_active_slot is None:
        out_active_slot = torch.empty((1,), dtype=torch.int32, device=dev)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_spec_reject_sample(
            target_probs.contiguous().data_ptr(),
            target_ids.contiguous().data_ptr(),
            draft_probs.contiguous().data_ptr(),
            draft_tok_ids.contiguous().data_ptr(),
            parent_ids.contiguous().data_ptr(),
            0 if slot_table is None else slot_table.contiguous().data_ptr(),
            out_tokens.data_ptr(),
            out_count.data_ptr(),
            out_last_node.data_ptr(),
            out_active_slot.data_ptr(),
            0 if kv_len is None else kv_len.data_ptr(),
            w_nodes,
            k_cand,
            1 if greedy else 0,
            int(seed) & 0xFFFFFFFF,
            int(step) & 0xFFFFFFFF,
            _stream_ptr(target_probs),
        ),
        "strata_py_qwen4_spec_reject_sample",
    )
    return out_tokens, out_count, out_last_node, out_active_slot


def qwen4_persistent_decode_megakernel(
    x_a: torch.Tensor,
    x_b: torch.Tensor,
    h_inter: torch.Tensor,
    rms_w: torch.Tensor,
    w_gate_q: torch.Tensor,
    w_gate_s: torch.Tensor,
    w_up_q: torch.Tensor,
    w_up_s: torch.Tensor,
    w_down_q: torch.Tensor,
    w_down_s: torch.Tensor,
    barriers: torch.Tensor,
    n_ctas: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Single-launch persistent multi-layer W4A16 decode megakernel (0 host launches between layers!)."""
    n_layers, d_model = rms_w.shape
    i_dim = h_inter.shape[0]
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_qwen4_persistent_decode_megakernel(
            x_a.data_ptr(),
            x_b.data_ptr(),
            h_inter.data_ptr(),
            rms_w.data_ptr(),
            w_gate_q.data_ptr(),
            w_gate_s.data_ptr(),
            w_up_q.data_ptr(),
            w_up_s.data_ptr(),
            w_down_q.data_ptr(),
            w_down_s.data_ptr(),
            barriers.data_ptr(),
            n_layers,
            d_model,
            i_dim,
            n_ctas,
            float(eps),
            _stream_ptr(x_a),
        ),
        "strata_py_qwen4_persistent_decode_megakernel",
    )
    return x_a if (n_layers % 2 == 0) else x_b


def apply_grammar_bitmask(
    logits: torch.Tensor,
    bitmask_u32: torch.Tensor,
    state_ids: torch.Tensor,
) -> torch.Tensor:
    """In-place zero-overhead GPU FSM grammar bitmasking (`< 10 us` on `V=248,320`, 0 CPU transfer).

    `logits`: `[M, V]` FP32 CUDA tensor (modified in-place; disallowed tokens set to `-inf`).
    `bitmask_u32`: `[num_states, ceil(V/32)]` int32/uint32 CUDA tensor.
    `state_ids`: `[M]` int32 CUDA tensor.
    """
    m_tokens, vocab = int(logits.shape[0]), int(logits.shape[1])
    words_per_state = int(bitmask_u32.shape[1])
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_apply_grammar_bitmask(
            logits.data_ptr(),
            bitmask_u32.contiguous().data_ptr(),
            state_ids.contiguous().data_ptr(),
            m_tokens,
            vocab,
            words_per_state,
            _stream_ptr(logits),
        ),
        "strata_py_apply_grammar_bitmask",
    )
    return logits


def qwen4_lm_head_w4_grammar_sample(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    bitmask_u32: Optional[torch.Tensor] = None,
    state_ids: Optional[torch.Tensor] = None,
    top_k: int = 16,
    temperature: float = 1.0,
    top_p: float = 0.95,
    min_p: float = 0.0,
    greedy: bool = True,
    seed: int = 0x5555,
    step: int = 0,
    n_splits_v: int = 64,
    cand_bufs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    out_bufs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """M55 Fused 248K W4A16 LM Head + GPU FSM Grammar Bitmask + Stage-2 Exact Sampler (0 CPU sync)."""
    m_tokens, d_model = int(x.shape[0]), int(x.shape[1])
    vocab = int(w_q.shape[0])
    k_eff = max(1, min(64, int(top_k)))
    dev = x.device
    if cand_bufs is None:
        cand_vals = torch.empty((m_tokens, n_splits_v, k_eff), dtype=torch.float32, device=dev)
        cand_ids = torch.empty((m_tokens, n_splits_v, k_eff), dtype=torch.int32, device=dev)
    else:
        cand_vals, cand_ids = cand_bufs
    if out_bufs is None:
        out_token = torch.empty((m_tokens,), dtype=torch.int32, device=dev)
        out_prob = torch.empty((m_tokens,), dtype=torch.float32, device=dev)
    else:
        out_token, out_prob = out_bufs
    inv_temp = 1.0 if temperature <= 0.0 else (1.0 / float(temperature))
    if bitmask_u32 is not None:
        assert state_ids is not None
        p_bm = bitmask_u32.contiguous().data_ptr()
        p_st = state_ids.contiguous().data_ptr()
        wps = int(bitmask_u32.shape[1])
    else:
        p_bm = 0
        p_st = 0
        wps = (vocab + 31) // 32
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_lm_head_w4_grammar_sample(
            x.contiguous().data_ptr(),
            w_q.data_ptr(),
            w_s.data_ptr(),
            p_bm,
            p_st,
            cand_vals.data_ptr(),
            cand_ids.data_ptr(),
            out_token.data_ptr(),
            out_prob.data_ptr(),
            m_tokens,
            vocab,
            d_model,
            wps,
            n_splits_v,
            k_eff,
            int(seed) & 0xFFFFFFFF,
            int(step) & 0xFFFFFFFF,
            1 if greedy else 0,
            float(inv_temp),
            float(top_p),
            float(min_p),
            _stream_ptr(x),
        ),
        "strata_py_lm_head_w4_grammar_sample",
    )
    return out_token, out_prob


def verify_distinct_layer_allocations(
    layer_regions: list,
    raise_on_alias: bool = True,
) -> dict:
    """M55 Anti-Aliasing Hardware Memory Auditor backed by Rust `strata_runtime::integrity`.

    `layer_regions`: list of `(layer_idx, tensor_or_tuple)` where each entry is either:
      - `(layer_idx, torch.Tensor)` (automatically resolves CUDA VRAM vs CPU RAM + exact byte size), or
      - `(layer_idx, space_code, base_addr, byte_len)` where `space_code` is `0=VRAM, 1=HostRAM, 2=Mmap`.

    Returns dict `{unique_vram_bytes, unique_host_bytes, unique_mmap_bytes, aliased_bytes, strictly_distinct}`.
    Raises `StrataRuntimeError` when `raise_on_alias=True` and ANY byte is aliased!
    """
    import ctypes

    n = len(layer_regions)
    if n == 0:
        raise ValueError("verify_distinct_layer_allocations requires at least one layer region")
    lids = (ctypes.c_uint32 * n)()
    spcs = (ctypes.c_uint32 * n)()
    addrs = (ctypes.c_uint64 * n)()
    lens = (ctypes.c_uint64 * n)()
    for i, item in enumerate(layer_regions):
        if len(item) == 2:
            lidx, tensor = item
            lids[i] = int(lidx)
            spcs[i] = 0 if tensor.is_cuda else 1
            addrs[i] = int(tensor.data_ptr())
            lens[i] = int(tensor.numel() * tensor.element_size())
        else:
            lidx, spc, addr, blen = item
            lids[i] = int(lidx)
            spcs[i] = int(spc)
            addrs[i] = int(addr)
            lens[i] = int(blen)
    out_stats = (ctypes.c_uint64 * 4)()
    lib = get_lib()
    code = lib.cdll.strata_py_verify_distinct_layers(lids, spcs, addrs, lens, n, out_stats)
    result = {
        "regions_audited": n,
        "unique_vram_bytes": int(out_stats[0]),
        "unique_host_bytes": int(out_stats[1]),
        "unique_mmap_bytes": int(out_stats[2]),
        "aliased_bytes": int(out_stats[3]),
        "strictly_distinct": (code == 0 and int(out_stats[3]) == 0),
    }
    if code != 0 and raise_on_alias:
        lib.check(code, "strata_py_verify_distinct_layers")
    return result


class AdaptiveSpecController:
    """M55 Closed-Loop Adaptive Dynamic Speculative Controller (`< 5 us` overhead).

    Mirrors `strata_runtime::adaptive_spec::AdaptiveSpecController` identically: tracks per-stream
    EMA acceptance and picks optimal width `W in {1, 2, 4, 8, 16}` against empirically calibrated
    step latencies so low-acceptance prose NEVER suffers speculative slowdown while code/JSON flies.
    """

    def __init__(
        self,
        t_w1_ms: float,
        t_w2_ms: float,
        t_w4_ms: float,
        t_w8_ms: float,
        t_w16_lookup_ms: float,
        hysteresis_margin: float = 1.03,
        probe_interval: int = 12,
    ) -> None:
        self.costs = {
            1: max(float(t_w1_ms), 1e-6),
            2: max(float(t_w2_ms), 1e-6),
            4: max(float(t_w4_ms), 1e-6),
            8: max(float(t_w8_ms), 1e-6),
            16: max(float(t_w16_lookup_ms), 1e-6),
        }
        self.hysteresis_margin = float(hysteresis_margin)
        self.probe_interval = int(probe_interval)
        self.ema_decay = 0.88
        self.ema_succ = 1.65
        self.ema_trials = 3.0
        self.ema_accept = 0.55
        self.current_w = 4
        self.raw_streak = 0
        self.cooldown = 0
        self.transitions = 0

    @staticmethod
    def expected_accepted(width: int, p: float) -> float:
        p = max(0.0, min(0.999, float(p)))
        if width <= 1:
            return 1.0
        if abs(1.0 - p) < 1e-6:
            return float(width)
        return (1.0 - (p ** width)) / (1.0 - p)

    def predicted_tps(self, width: int, p: float) -> float:
        return (self.expected_accepted(width, p) * 1000.0) / self.costs[width]

    def next_width(self, prompt_lookup_match_len: int = 0) -> int:
        raw_tps = self.predicted_tps(1, self.ema_accept)
        if prompt_lookup_match_len >= 6:
            lookup_tps = self.predicted_tps(16, max(self.ema_accept, 0.75))
            if lookup_tps >= raw_tps * self.hysteresis_margin:
                return min(16, 1 + int(prompt_lookup_match_len))
        if self.current_w == 1 and self.raw_streak >= self.probe_interval:
            return 2
        best_w = 1
        best_tps = raw_tps
        for w in (2, 4, 8):
            pred = self.predicted_tps(w, self.ema_accept)
            thresh = raw_tps if w == self.current_w else raw_tps * self.hysteresis_margin
            if pred > best_tps and pred >= thresh:
                best_tps = pred
                best_w = w
        if best_w != 1 and best_w != self.current_w and self.cooldown > 0 and self.current_w != 1:
            return self.current_w
        return best_w

    def observe_step(self, width_used: int, accepted_total: int) -> None:
        emitted = max(1, int(accepted_total))
        drafted = max(0, int(width_used) - 1)
        draft_acc = min(drafted, emitted - 1)
        if width_used == 1:
            self.raw_streak += 1
        else:
            self.raw_streak = 0
            if drafted > 0:
                trials = drafted if draft_acc == drafted else (draft_acc + 1)
                self.ema_succ = self.ema_decay * self.ema_succ + float(draft_acc)
                self.ema_trials = self.ema_decay * self.ema_trials + float(trials)
                if self.ema_trials > 24.0:
                    scale = 24.0 / self.ema_trials
                    self.ema_succ *= scale
                    self.ema_trials = 24.0
                self.ema_accept = max(0.0, min(0.99, self.ema_succ / max(1e-6, self.ema_trials)))
        if self.cooldown > 0:
            self.cooldown -= 1
        nxt = self.next_width(0)
        if nxt != self.current_w:
            self.current_w = nxt
            self.transitions += 1
            self.cooldown = 2


def flash_mla_decode(
    q_abs: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    seq_len: int,
    scale: float,
    page_table: Optional[torch.Tensor] = None,
    c_scales: Optional[torch.Tensor] = None,
    page_size: int = 16,
    n_splits: int = 16,
    kv_mode: int = 0,
    partial_bufs: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """M57 Matrix-Absorbed DeepSeek-V3/V4 `FlashMLA` Split-KV Decode (FP16 `kv_mode=0` / FP8 `kv_mode=1`).

    - `q_abs`: `[M, H, d_c]` FP32 absorbed query (`q_nope @ W_UK`)
    - `q_rope`: `[M, H, d_r]` FP32 decoupled RoPE query
    - `c_kv`: `[num_pages, page_size, d_c]` (or flat `[T, d_c]`) FP16 (`kv_mode=0`) or uint8 FP8 (`kv_mode=1`)
    - `k_rope`: `[num_pages, page_size, d_r]` (or flat `[T, d_r]`) FP16 decoupled RoPE key
    Returns absorbed latent attention output `[M, H, d_c]` FP32 (multiply by `W_UV` once!).
    """
    m_tokens, n_heads, d_c = int(q_abs.shape[0]), int(q_abs.shape[1]), int(q_abs.shape[2])
    d_r = int(q_rope.shape[2])
    dev = q_abs.device
    if partial_bufs is None:
        po = torch.empty((m_tokens, n_heads, n_splits, d_c), dtype=torch.float32, device=dev)
        pm = torch.empty((m_tokens, n_heads, n_splits), dtype=torch.float32, device=dev)
        pl = torch.empty((m_tokens, n_heads, n_splits), dtype=torch.float32, device=dev)
    else:
        po, pm, pl = partial_bufs
    if out is None:
        out = torch.empty((m_tokens, n_heads, d_c), dtype=torch.float32, device=dev)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_flash_mla_decode(
            q_abs.contiguous().data_ptr(),
            q_rope.contiguous().data_ptr(),
            c_kv.contiguous().data_ptr(),
            k_rope.contiguous().data_ptr(),
            0 if c_scales is None else c_scales.contiguous().data_ptr(),
            0 if page_table is None else page_table.contiguous().data_ptr(),
            po.data_ptr(),
            pm.data_ptr(),
            pl.data_ptr(),
            out.data_ptr(),
            m_tokens,
            n_heads,
            d_c,
            d_r,
            int(seq_len),
            int(page_size),
            int(n_splits),
            int(kv_mode),
            float(scale),
            _stream_ptr(q_abs),
        ),
        "strata_py_flash_mla_decode",
    )
    return out


def multi_lora_bgmv(
    x_f16: torch.Tensor,
    y_f16: torch.Tensor,
    a_pool_f16: torch.Tensor,
    b_pool_f16: torch.Tensor,
    adapter_ids_i32: torch.Tensor,
    a_offsets_u64: torch.Tensor,
    b_offsets_u64: torch.Tensor,
    ranks_u32: torch.Tensor,
    scales_f32: torch.Tensor,
    max_rank: int = 64,
    tmp_f32: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """M58 Fused Segmented Batched Multi-LoRA (`Punica`/`S-LoRA` BGMV) in-place onto `y_f16`.

    Computes `y_f16[b] += scales[aid] * (x_f16[b] @ A[aid]^T) @ B[aid]` across heterogeneous-rank
    adapters (`r in {4, 8, 16, 32, 64}`) with zero intermediate `[B, N]` delta materialization!
    """
    b_tok, k_in = int(x_f16.shape[0]), int(x_f16.shape[1])
    n_out = int(y_f16.shape[1])
    if tmp_f32 is None:
        tmp_f32 = torch.empty((b_tok, int(max_rank)), dtype=torch.float32, device=x_f16.device)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_multi_lora_bgmv(
            x_f16.contiguous().data_ptr(),
            a_pool_f16.contiguous().data_ptr(),
            b_pool_f16.contiguous().data_ptr(),
            y_f16.data_ptr(),
            adapter_ids_i32.contiguous().data_ptr(),
            a_offsets_u64.contiguous().data_ptr(),
            b_offsets_u64.contiguous().data_ptr(),
            ranks_u32.contiguous().data_ptr(),
            scales_f32.contiguous().data_ptr(),
            tmp_f32.data_ptr(),
            b_tok,
            k_in,
            n_out,
            int(max_rank),
            _stream_ptr(x_f16),
        ),
        "strata_py_multi_lora_bgmv",
    )
    return y_f16


def build_lora_tile_schedule(
    adapter_ids_list: list,
    device: torch.device,
    tile_m: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group arbitrary token-to-adapter assignments into `tile_m=16` S-LoRA segments for 16x weight reuse."""
    by_aid: dict = {}
    for tok_idx, aid in enumerate(adapter_ids_list):
        if aid >= 0:
            by_aid.setdefault(int(aid), []).append(tok_idx)
    tile_aids = []
    tile_starts = []
    tile_lens = []
    seg_toks = []
    for aid in sorted(by_aid.keys()):
        toks = by_aid[aid]
        for off in range(0, len(toks), tile_m):
            chunk = toks[off : off + tile_m]
            tile_aids.append(aid)
            tile_starts.append(len(seg_toks))
            tile_lens.append(len(chunk))
            seg_toks.extend(chunk)
    return (
        torch.tensor(tile_aids, dtype=torch.int32, device=device),
        torch.tensor(tile_starts, dtype=torch.int32, device=device),
        torch.tensor(tile_lens, dtype=torch.int32, device=device),
        torch.tensor(seg_toks, dtype=torch.int32, device=device),
    )


def multi_lora_grouped_bgmv(
    x_f16: torch.Tensor,
    y_f16: torch.Tensor,
    a_pool_f16: torch.Tensor,
    b_pool_f16: torch.Tensor,
    tile_aids_u32: torch.Tensor,
    tile_starts_u32: torch.Tensor,
    tile_lens_u32: torch.Tensor,
    seg_tok_ids_u32: torch.Tensor,
    a_offsets_u64: torch.Tensor,
    b_offsets_u64: torch.Tensor,
    ranks_u32: torch.Tensor,
    scales_f32: torch.Tensor,
    max_rank: int = 64,
    tmp_f32: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """M58 S-LoRA 8-Token Tile-Grouped Multi-LoRA MBGMM (reads each adapter's A/B ONCE per 8 tokens!)."""
    b_tok, k_in = int(x_f16.shape[0]), int(x_f16.shape[1])
    n_out = int(y_f16.shape[1])
    num_tiles = int(tile_aids_u32.numel())
    if num_tiles == 0:
        return y_f16
    if tmp_f32 is None:
        tmp_f32 = torch.empty((b_tok, int(max_rank)), dtype=torch.float32, device=x_f16.device)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_multi_lora_grouped_bgmv(
            x_f16.contiguous().data_ptr(),
            a_pool_f16.contiguous().data_ptr(),
            b_pool_f16.contiguous().data_ptr(),
            y_f16.data_ptr(),
            tile_aids_u32.contiguous().data_ptr(),
            tile_starts_u32.contiguous().data_ptr(),
            tile_lens_u32.contiguous().data_ptr(),
            seg_tok_ids_u32.contiguous().data_ptr(),
            a_offsets_u64.contiguous().data_ptr(),
            b_offsets_u64.contiguous().data_ptr(),
            ranks_u32.contiguous().data_ptr(),
            scales_f32.contiguous().data_ptr(),
            tmp_f32.data_ptr(),
            num_tiles,
            k_in,
            n_out,
            int(max_rank),
            _stream_ptr(x_f16),
        ),
        "strata_py_multi_lora_grouped_bgmv",
    )
    return y_f16


def p2p_allreduce_oneshot(
    peer_ptrs_u64: torch.Tensor,
    out: torch.Tensor,
    world_size: int,
    stream_ptr: Optional[int] = None,
) -> torch.Tensor:
    """M59 Sub-20us Direct P2P One-Shot AllReduce (`<= 64 KiB`, 128-bit `v4.f32`)."""
    n_elems = int(out.numel())
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_p2p_allreduce_oneshot(
            peer_ptrs_u64.contiguous().data_ptr(),
            out.data_ptr(),
            int(world_size),
            n_elems,
            _stream_ptr(out) if stream_ptr is None else int(stream_ptr),
        ),
        "strata_py_p2p_allreduce_oneshot",
    )
    return out


def p2p_allreduce_twoshot(
    peer_ptrs_u64: torch.Tensor,
    reduced_ptrs_u64: torch.Tensor,
    reduced_bufs: list,
    out: torch.Tensor,
    world_size: int,
    stream_ptr: Optional[int] = None,
) -> torch.Tensor:
    """M59 Bandwidth-Optimal Two-Shot P2P AllReduce (Reduce-Scatter + All-Gather, `> 64 KiB`)."""
    n_elems = int(out.numel())
    shard_stride = (n_elems + world_size - 1) // world_size
    # Round shard_stride up to multiple of 4 for pure 128-bit coalesced vectorization!
    shard_stride = ((shard_stride + 3) // 4) * 4
    sptr = _stream_ptr(out) if stream_ptr is None else int(stream_ptr)
    lib = get_lib()
    p_ptr = peer_ptrs_u64.contiguous().data_ptr()
    for r in range(world_size):
        start = r * shard_stride
        if start >= n_elems:
            break
        slen = min(shard_stride, n_elems - start)
        lib.check(
            lib.cdll.strata_py_p2p_allreduce_twoshot_rs(
                p_ptr,
                reduced_bufs[r].data_ptr(),
                int(world_size),
                int(start),
                int(slen),
                sptr,
            ),
            "strata_py_p2p_allreduce_twoshot_rs",
        )
    lib.check(
        lib.cdll.strata_py_p2p_allreduce_twoshot_ag(
            reduced_ptrs_u64.contiguous().data_ptr(),
            out.data_ptr(),
            int(world_size),
            int(shard_stride),
            n_elems,
            sptr,
        ),
        "strata_py_p2p_allreduce_twoshot_ag",
    )
    return out


def p2p_allreduce_resid_rmsnorm(
    peer_ptrs_u64: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    world_size: int,
    eps: float = 1e-6,
    out_resid: Optional[torch.Tensor] = None,
    out_norm: Optional[torch.Tensor] = None,
    stream_ptr: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """M59 Fused P2P AllReduce + Residual Add + RMSNorm epilogue in ONE kernel launch."""
    m_rows, d_model = int(residual.shape[0]), int(residual.shape[1])
    if out_resid is None:
        out_resid = torch.empty_like(residual)
    if out_norm is None:
        out_norm = torch.empty_like(residual)
    sptr = _stream_ptr(residual) if stream_ptr is None else int(stream_ptr)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_p2p_allreduce_resid_rmsnorm(
            peer_ptrs_u64.contiguous().data_ptr(),
            residual.contiguous().data_ptr(),
            gamma.contiguous().data_ptr(),
            out_resid.data_ptr(),
            out_norm.data_ptr(),
            int(world_size),
            m_rows,
            d_model,
            float(eps),
            sptr,
        ),
        "strata_py_p2p_allreduce_resid_rmsnorm",
    )
    return out_resid, out_norm


def ep_alltoall_dispatch(
    src: torch.Tensor,
    peer_dst_ptrs_u64: torch.Tensor,
    dest_rank: torch.Tensor,
    dest_slot: torch.Tensor,
    stream_ptr: Optional[int] = None,
) -> None:
    """M59 Async Expert-Parallel All-to-All Token Dispatch (overlappable on secondary stream)."""
    num_tokens, d_model = int(src.shape[0]), int(src.shape[1])
    sptr = _stream_ptr(src) if stream_ptr is None else int(stream_ptr)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_ep_alltoall_dispatch(
            src.contiguous().data_ptr(),
            peer_dst_ptrs_u64.contiguous().data_ptr(),
            dest_rank.contiguous().data_ptr(),
            dest_slot.contiguous().data_ptr(),
            num_tokens,
            d_model,
            sptr,
        ),
        "strata_py_ep_alltoall_dispatch",
    )
