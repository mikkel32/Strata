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
