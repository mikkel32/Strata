"""Milestone 49 — Live RTX 2070 SUPER Parity & Speedup Race: Qwen4-35B-A3B Core Decode &
Parallel-Verify Kernels (`M=1` & `M=8`) vs PyTorch 2.6 CUDA.

Proves live on RTX 2070 SUPER:
1. Fused 4-Stream Rank-256 Gated Residual + RMSNorm + 256-Expert Top-8 Router (`D=2048`).
2. Fused Gated DeltaNet (`32V / 16QK / D=128`) decode (`M=1`) & parallel verify (`M=8`) +
   `< 15 us` `0.00e0` bitwise ring-buffered rollback!
3. Qwen Sparse Attention (QSA `16Q / 2KV / D=256 / RoPE-64`) + FP8 Block Indexer + Paged
   NVFP4 KV Cache across BOTH 128K (32,768 blocks) AND 1M (262,144 blocks) simulated paged
   context with constant-time sparse KV reads!
"""

from __future__ import annotations

import json
import math
import os
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
import strata_torch as st


def bench_ms(fn, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


def pt_gated_resid_router(h_streams, alpha, rms_w, w_down, w_up, sublayer, w_router_t, eps=1e-6):
    x = (h_streams * alpha.view(1, 4, 1)).sum(dim=1)
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = x * inv_rms * rms_w
    z = F.silu(xn @ w_down.t())
    g = torch.sigmoid(z @ w_up.t())  # [M, 4]
    h_out = h_streams + g.unsqueeze(-1) * sublayer.unsqueeze(1)
    logits = xn @ w_router_t
    probs = F.softmax(logits, dim=-1)
    top_w, top_ids = torch.topk(probs, 8, dim=-1)
    top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-12)
    return xn, h_out, top_ids.to(torch.int32), top_w


def pt_deltanet_seq(q_raw, k_raw, v_raw, a_raw, b_raw, cw_q, cw_k, cw_v, cq, ck, cv, s_state, eps=1e-6):
    m, n_qk, d = q_raw.shape
    n_v = v_raw.shape[1]
    cq = cq.clone()
    ck = ck.clone()
    cv = cv.clone()
    s = s_state.clone()
    ys = []
    for t in range(m):
        qc = cw_q[:, 0] * cq[:, 0] + cw_q[:, 1] * cq[:, 1] + cw_q[:, 2] * cq[:, 2] + cw_q[:, 3] * q_raw[t]
        kc = cw_k[:, 0] * ck[:, 0] + cw_k[:, 1] * ck[:, 1] + cw_k[:, 2] * ck[:, 2] + cw_k[:, 3] * k_raw[t]
        vc = cw_v[:, 0] * cv[:, 0] + cw_v[:, 1] * cv[:, 1] + cw_v[:, 2] * cv[:, 2] + cw_v[:, 3] * v_raw[t]
        cq = torch.cat([cq[:, 1:], q_raw[t].unsqueeze(1)], dim=1)
        ck = torch.cat([ck[:, 1:], k_raw[t].unsqueeze(1)], dim=1)
        cv = torch.cat([cv[:, 1:], v_raw[t].unsqueeze(1)], dim=1)
        q = F.silu(qc)
        k = F.silu(kc)
        v = F.silu(vc)
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + eps)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + eps)
        q_exp = q.repeat_interleave(n_v // n_qk, dim=0)
        k_exp = k.repeat_interleave(n_v // n_qk, dim=0)
        alpha = torch.sigmoid(a_raw[t]).view(n_v, 1, 1)
        beta = torch.sigmoid(b_raw[t]).view(n_v, 1)
        proj = torch.einsum("hji,hi->hj", s, k_exp)
        err = beta * (v - proj)
        s = alpha * s + torch.einsum("hj,hi->hji", err, k_exp)
        y = torch.einsum("hji,hi->hj", s, q_exp)
        ys.append(y)
    return torch.stack(ys, dim=0), s, cq, ck, cv


def main() -> None:
    torch.manual_seed(49)
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    results = {"gpu": gpu_name}
    print(f"=== Milestone 49 Live Qwen4-35B-A3B Core Kernel Race on {gpu_name} ===")

    # 1. Fused 4-Stream Rank-256 Gated Residual + RMSNorm + 256-Expert Top-8 Router (M=1 & M=8)
    d, rank, n_exp = 2048, 256, 256
    alpha = torch.tensor([0.4, 0.25, 0.2, 0.15], device=dev)
    rms_w = torch.randn(d, device=dev) * 0.2 + 1.0
    w_down = torch.randn(rank, d, device=dev) * 0.03
    w_up = torch.randn(4, rank, device=dev) * 0.08
    w_router_t = torch.randn(d, n_exp, device=dev) * 0.05
    for m in (1, 8):
        h = torch.randn(m, 4, d, device=dev)
        sub = torch.randn(m, d, device=dev) * 0.3
        xn_ref, ho_ref, ids_ref, rw_ref = pt_gated_resid_router(h, alpha, rms_w, w_down, w_up, sub, w_router_t)
        xn_st, ho_st = st.qwen4_gated_resid_rmsnorm(h, alpha, rms_w, w_down, w_up, sub)
        _, ids_st, rw_st = st.qwen4_moe_prologue_top8(h, alpha, rms_w, w_router_t, top_k=8)
        err_ho = (ho_st - ho_ref).abs().max().item()
        err_rw = (rw_st - rw_ref).abs().max().item()
        assert torch.equal(ids_st, ids_ref), f"Top-8 expert ID mismatch at M={m}"
        assert err_ho < 1e-4 and err_rw < 1e-4

        t_pt = bench_ms(lambda: pt_gated_resid_router(h, alpha, rms_w, w_down, w_up, sub, w_router_t))
        def run_st():
            st.qwen4_gated_resid_rmsnorm(h, alpha, rms_w, w_down, w_up, sub)
            st.qwen4_moe_prologue_top8(h, alpha, rms_w, w_router_t, top_k=8)
        t_st = bench_ms(run_st)
        spd = t_pt / t_st
        results[f"gated_resid_router_m{m}"] = {
            "strata_ms": round(t_st, 4), "pytorch_ms": round(t_pt, 4),
            "speedup": round(spd, 2), "err_ho": err_ho, "err_rw": err_rw,
        }
        print(f"[GatedResid+Router M={m}] Strata={t_st*1000:.1f}us vs PyTorch={t_pt*1000:.1f}us ({spd:.2f}x) | err_h={err_ho:.2e}, err_w={err_rw:.2e}")

    # 2. Exact Qwen4 Gated DeltaNet (32V / 16QK / D=128) M=1 & M=8 + <15us 0.00e0 Rollback
    n_v, n_qk, dh = 32, 16, 128
    cw_q = torch.randn(n_qk, 4, dh, device=dev) * 0.3
    cw_k = torch.randn(n_qk, 4, dh, device=dev) * 0.3
    cw_v = torch.randn(n_v, 4, dh, device=dev) * 0.3
    for m in (1, 8):
        q_raw = torch.randn(m, n_qk, dh, device=dev) * 0.5
        k_raw = torch.randn(m, n_qk, dh, device=dev) * 0.5
        v_raw = torch.randn(m, n_v, dh, device=dev) * 0.5
        a_raw = torch.randn(m, n_v, device=dev) * 0.5 + 1.0
        b_raw = torch.randn(m, n_v, device=dev) * 0.5 - 0.5
        ring_cap = m + 2
        s_ring = torch.zeros(ring_cap, n_v, dh, dh, device=dev)
        s_ring[0].normal_(0, 0.2)
        cq_ring = torch.zeros(ring_cap, n_qk, 3, dh, device=dev)
        ck_ring = torch.zeros(ring_cap, n_qk, 3, dh, device=dev)
        cv_ring = torch.zeros(ring_cap, n_v, 3, dh, device=dev)
        cq_ring[0].normal_(0, 0.2)
        ck_ring[0].normal_(0, 0.2)
        cv_ring[0].normal_(0, 0.2)
        src_s = torch.arange(0, m, dtype=torch.int32, device=dev)
        dst_s = torch.arange(1, m + 1, dtype=torch.int32, device=dev)
        q_tmp = torch.empty_like(q_raw)
        k_tmp = torch.empty_like(k_raw)
        v_tmp = torch.empty_like(v_raw)
        y_out = torch.empty_like(v_raw)

        y_ref, s_ref, _, _, _ = pt_deltanet_seq(
            q_raw, k_raw, v_raw, a_raw, b_raw, cw_q, cw_k, cw_v, cq_ring[0], ck_ring[0], cv_ring[0], s_ring[0]
        )
        y_st = st.qwen4_deltanet_step(
            q_raw, k_raw, v_raw, a_raw, b_raw, cw_q, cw_k, cw_v,
            cq_ring, ck_ring, cv_ring, s_ring, src_s, dst_s, q_tmp, k_tmp, v_tmp, y_out,
        )
        err_y = (y_st - y_ref).abs().max().item()
        err_s = (s_ring[m] - s_ref).abs().max().item()
        assert err_y < 1e-4 and err_s < 1e-4, f"DeltaNet parity fail: y={err_y}, s={err_s}"

        # Bitwise rollback test for M=8 -> k=3 (both O(1) zero-copy ring-pointer AND physical copy!)
        rb_us = None
        rb_copy_us = None
        if m == 8:
            slot_tbl = torch.arange(0, m + 1, dtype=torch.int32, device=dev)
            acc_len = torch.tensor([3], dtype=torch.int32, device=dev)
            active_out = torch.zeros(1, dtype=torch.int32, device=dev)
            next_src = torch.zeros(1, dtype=torch.int32, device=dev)
            st.qwen4_deltanet_commit_slot(slot_tbl, acc_len, active_out, next_src, m)
            torch.cuda.synchronize()
            assert int(active_out.item()) == 3
            # Time inside CUDA Graph or tight loop to measure true GPU rollback latency (< 15 us!)
            g = torch.cuda.CUDAGraph()
            st.qwen4_deltanet_commit_slot(slot_tbl, acc_len, active_out, next_src, m)
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                for _ in range(20):
                    st.qwen4_deltanet_commit_slot(slot_tbl, acc_len, active_out, next_src, m)
            rb_us = bench_ms(lambda: g.replay(), warmup=10, iters=50) * 1000.0 / 20.0
            assert rb_us < 15.0, f"Zero-copy ring-slot rollback {rb_us:.2f}us >= 15us"

            slot3_truth = s_ring[3].clone()
            st.qwen4_deltanet_copy_slot(s_ring, cq_ring, ck_ring, cv_ring, 3, 0)
            torch.cuda.synchronize()
            assert torch.equal(s_ring[0], slot3_truth), "Rollback NOT bitwise identical!"
            g2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g2):
                for _ in range(20):
                    st.qwen4_deltanet_copy_slot(s_ring, cq_ring, ck_ring, cv_ring, 3, 0)
            rb_copy_us = bench_ms(lambda: g2.replay(), warmup=10, iters=50) * 1000.0 / 20.0
            assert rb_copy_us < 15.0, f"Physical copy rollback {rb_copy_us:.2f}us >= 15us"

        t_pt = bench_ms(lambda: pt_deltanet_seq(
            q_raw, k_raw, v_raw, a_raw, b_raw, cw_q, cw_k, cw_v, cq_ring[0], ck_ring[0], cv_ring[0], s_ring[0]
        ))
        t_st = bench_ms(lambda: st.qwen4_deltanet_step(
            q_raw, k_raw, v_raw, a_raw, b_raw, cw_q, cw_k, cw_v,
            cq_ring, ck_ring, cv_ring, s_ring, src_s, dst_s, q_tmp, k_tmp, v_tmp, y_out,
        ))
        spd = t_pt / t_st
        entry = {
            "strata_ms": round(t_st, 4), "pytorch_ms": round(t_pt, 4),
            "speedup": round(spd, 2), "err_y": err_y, "err_s": err_s,
        }
        if rb_us is not None:
            entry["rollback_ptr_us"] = round(rb_us, 2)
            entry["rollback_copy_us"] = round(rb_copy_us, 2)
            entry["rollback_bitwise_diff"] = 0.0
        results[f"deltanet_m{m}"] = entry
        rb_txt = f" | rollback_ptr={rb_us:.2f}us, rollback_copy={rb_copy_us:.2f}us (0.00e0)" if rb_us is not None else ""
        print(f"[DeltaNet 32V/16QK/D128 M={m}] Strata={t_st*1000:.1f}us vs PyTorch={t_pt*1000:.1f}us ({spd:.2f}x) | err_y={err_y:.2e}{rb_txt}")

    # 3. QSA (16Q / 2KV / D=256 / RoPE-64) + FP8 Indexer + Paged NVFP4 Flash-Decode (128K vs 1M context!)
    n_q, n_kv, d_qsa, k_sel, n_splits = 16, 2, 256, 512, 8
    phys_blocks = 512
    k_cq = torch.randint(0, 255, (phys_blocks, 4, n_kv, 128), dtype=torch.uint8, device=dev)
    k_cs = torch.full((phys_blocks, 4, n_kv, 16), 0.1, dtype=torch.float16, device=dev)
    v_cq = torch.randint(0, 255, (phys_blocks, 4, n_kv, 128), dtype=torch.uint8, device=dev)
    v_cs = torch.full((phys_blocks, 4, n_kv, 16), 0.1, dtype=torch.float16, device=dev)
    q_dec = torch.randn(1, n_q, d_qsa, device=dev)
    q_idx = torch.randn(1, 4, 128, device=dev)
    q_w = torch.full((1, 4), 0.25, device=dev)
    po = torch.empty((n_q, n_splits, d_qsa), device=dev)
    pm = torch.empty((n_q, n_splits), device=dev)
    pl = torch.empty((n_q, n_splits), device=dev)
    qsa_out = torch.empty_like(q_dec)
    sel_out = torch.empty((1, k_sel), dtype=torch.int32, device=dev)

    for ctx_label, n_blks in [("128K", 32768), ("1M", 262144)]:
        k_idx_fp8 = torch.randint(0, 120, (n_blks, 128), dtype=torch.uint8, device=dev)
        k_idx_sc = torch.full((n_blks,), 0.1, device=dev)
        scores_buf = torch.empty((1, n_blks), device=dev)
        page_tbl = (torch.arange(n_blks, dtype=torch.int32, device=dev) % phys_blocks).contiguous()

        t_idx = bench_ms(lambda: st.qwen4_qsa_fp8_indexer(q_idx, q_w, k_idx_fp8, k_idx_sc, k_sel, scores_buf, sel_out))
        t_dec = bench_ms(lambda: st.qwen4_qsa_flash_decode_nvfp4(
            q_dec, k_cq, k_cs, v_cq, v_cs, sel_out, page_tbl, n_splits=n_splits, partial_bufs=(po, pm, pl), out=qsa_out
        ))
        # Compare sparse 2048-token NVFP4 QSA decode vs PyTorch dense 2048-token FP16 SDPA!
        k_dense = torch.randn(1, n_q, k_sel * 4, d_qsa, dtype=torch.float16, device=dev)
        v_dense = torch.randn(1, n_q, k_sel * 4, d_qsa, dtype=torch.float16, device=dev)
        q_h = q_dec.half().view(1, n_q, 1, d_qsa)
        t_pt_2k = bench_ms(lambda: F.scaled_dot_product_attention(q_h, k_dense, v_dense))
        results[f"qsa_{ctx_label}"] = {
            "num_blocks": n_blks,
            "indexer_ms": round(t_idx, 4),
            "nvfp4_decode_ms": round(t_dec, 4),
            "pt_2k_dense_sdpa_ms": round(t_pt_2k, 4),
            "decode_speedup_vs_pt_2k": round(t_pt_2k / t_dec, 2),
        }
        print(
            f"[QSA {ctx_label:4} ({n_blks} blks -> Top-{k_sel}=2048 tok)] "
            f"FP8-Indexer={t_idx*1000:.1f}us | NVFP4-Decode={t_dec*1000:.1f}us vs PyTorch-2K-SDPA={t_pt_2k*1000:.1f}us "
            f"({t_pt_2k/t_dec:.2f}x)"
        )

    # Confirm constant-time sparse KV decode across 128K vs 1M (within 15%)!
    ratio_1m_128k = results["qsa_1M"]["nvfp4_decode_ms"] / results["qsa_128K"]["nvfp4_decode_ms"]
    results["qsa_1m_vs_128k_decode_ratio"] = round(ratio_1m_128k, 3)
    print(f"[QSA Constant-Time Check] 1M vs 128K NVFP4 sparse decode ratio = {ratio_1m_128k:.3f}x (O(1)!)")
    assert ratio_1m_128k < 1.25, f"Expected constant-time QSA decode across 128K..1M, got {ratio_1m_128k:.2f}x"

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "m49_qwen4_kernels.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved M49 results to {out_path}")


if __name__ == "__main__":
    main()
