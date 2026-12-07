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
