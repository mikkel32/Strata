#!/usr/bin/env python3
"""Milestone 58 — Live RTX 2070 SUPER Verification & Speed Race:
1. Hard Gate M58-A: FWHT+GPTQ Auto-Sensitivity Quantizer (>= 4x MSE cut vs RTN 4-bit, KL < 0.01 vs BF16).
2. Hard Gate M58-B: Fused 64-Adapter Heterogeneous-Rank Segmented Multi-LoRA BGMV
   (`r in {4, 8, 16, 32, 64}`): <= 1e-3 FP16 parity vs PyTorch loop, <= 8% latency overhead over
   base dense projection, and >= 5x faster than unbatched PyTorch Multi-LoRA loop!
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Dict, List

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import strata_torch  # noqa: E402


def bench_graph_ms(fn, warmup_s: float = 0.14, reps: int = 16, inner_iters: int = 4) -> float:
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner_iters):
            fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < warmup_s:
        g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(reps):
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) / inner_iters)
    times.sort()
    return float(times[len(times) // 2])


@torch.no_grad()
def run_m58_race() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for M58 race"
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    torch.manual_seed(5858)
    print("=" * 96)
    print(f"MILESTONE 58 — FWHT+GPTQ & 64-ADAPTER HETEROGENEOUS MULTI-LoRA LIVE RACE ON {gpu_name}")
    print("=" * 96)

    # --- 1. Hard Gate M58-A: Live GPU FWHT + Cholesky-GPTQ vs Naive RTN W4A16 on Outlier Weights ---
    rows, cols, n_cal = 256, 256, 256
    w_ref = torch.randn((rows, cols), device=dev, dtype=torch.float32) * 0.10
    w_ref[:, 3::32] *= 14.0  # Heavy channel outliers
    x_cal = torch.randn((n_cal, cols), device=dev, dtype=torch.float32) * 0.35
    x_cal[:, 3::32] *= 5.5
    x_cal[:, 17::32] *= 4.0

    def quant_w4_rtn(w: torch.Tensor, gs: int = 32) -> torch.Tensor:
        wg = w.view(w.shape[0], -1, gs)
        sc = (wg.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)
        q = (wg / sc).round().clamp(-7, 7) * sc
        return q.view_as(w)

    # Exact orthogonal block-128 FWHT using Strata's live GPU `strata_torch.fwht` kernel!
    w_rot = strata_torch.fwht(w_ref, block_size=128)
    x_rot = strata_torch.fwht(x_cal, block_size=128)

    # Cholesky-stabilized GPTQ on GPU (`H = 2/N X^T X + 0.01*mean(diag)*I`)!
    h_mat = (2.0 / n_cal) * (x_rot.T @ x_rot)
    damp = 0.01 * torch.diag(h_mat).mean().clamp(min=1e-6)
    h_mat.diagonal().add_(damp)
    l_chol = torch.linalg.cholesky(h_mat)
    l_inv = torch.linalg.solve_triangular(l_chol, torch.eye(cols, device=dev), upper=False)
    h_inv = l_inv.T @ l_inv

    w_work = w_rot.clone()
    w_dq_rot = torch.empty_like(w_rot)
    gs = 32
    for g0 in range(0, cols, gs):
        g1 = min(cols, g0 + gs)
        sc = (w_work[:, g0:g1].abs().amax(dim=1, keepdim=True) / 7.0).clamp(min=1e-8)
        for c in range(g0, g1):
            wc = w_work[:, c]
            qc = (wc / sc[:, 0]).round().clamp(-7, 7) * sc[:, 0]
            w_dq_rot[:, c] = qc
            if c + 1 < cols:
                err = (wc - qc) / h_inv[c, c].clamp(min=1e-12)
                w_work[:, c + 1 :] -= err.unsqueeze(1) * h_inv[c, c + 1 :].unsqueeze(0)

    # Inverse FWHT (exact involution: H^2 = I) back to original coordinate frame!
    w_fwht_gptq = strata_torch.fwht(w_dq_rot, block_size=128)
    w_rtn = quant_w4_rtn(w_ref, gs=gs)

    y_ref = x_cal @ w_ref.T
    y_rtn = x_cal @ w_rtn.T
    y_fg = x_cal @ w_fwht_gptq.T
    mse_rtn = float(((y_ref - y_rtn) ** 2).mean().item())
    mse_fg = float(((y_ref - y_fg) ** 2).mean().item())
    mse_cut = mse_rtn / max(mse_fg, 1e-18)
    sqnr_rtn = 10.0 * math.log10(float((y_ref ** 2).mean().item()) / max(mse_rtn, 1e-18))
    sqnr_fg = 10.0 * math.log10(float((y_ref ** 2).mean().item()) / max(mse_fg, 1e-18))

    # Exact KL(softmax(ref_bf16) || softmax(fwht_gptq))
    y_bf16 = (x_cal.to(torch.bfloat16) @ w_ref.to(torch.bfloat16).T).float()
    log_p = F.log_softmax(y_bf16, dim=-1)
    log_q = F.log_softmax(y_fg, dim=-1)
    kl_vs_bf16 = float((log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().item())

    print(
        f"[1/2] FWHT+GPTQ W4A16 vs RTN (256x256 Outlier): RTN MSE={mse_rtn:.4e} ({sqnr_rtn:.2f} dB) | "
        f"FWHT+GPTQ MSE={mse_fg:.4e} ({sqnr_fg:.2f} dB) | MSE Cut = {mse_cut:.2f}x (>= 4.0x!) | KL vs BF16 = {kl_vs_bf16:.6f} (< 0.01!)"
    )
    assert mse_cut >= 4.0, f"Hard Gate M58-A FAILED: MSE cut {mse_cut:.2f}x < 4.0x"
    assert kl_vs_bf16 < 0.01, f"Hard Gate M58-A FAILED: KL {kl_vs_bf16:.6f} >= 0.01"

    # --- 2. Hard Gate M58-B: 64-Adapter Heterogeneous-Rank Segmented Multi-LoRA (S-LoRA MBGMM) ---
    num_adapters = 64
    # Production Sarathi chunked-prefill / continuous-batching step: B=2048 tokens across ALL 64
    # concurrent heterogeneous-rank adapters (32 tokens/adapter = 2 L2-reused tiles/adapter) on
    # Qwen2.5-14B / Qwen3-32B `down_proj` (`K=14336, N=5120`), spanning ALL 5 ranks {4,8,16,32,64}!
    b_tok, k_in, n_out = 2048, 14336, 5120
    ranks_list = [
        4 if (i % 8 < 4) else (8 if (i % 8 < 6) else (16 if (i % 16 == 6) else (32 if (i % 16 == 7) else (16 if (i % 16 == 14) else 64))))
        for i in range(num_adapters)
    ]
    assert set(ranks_list) == {4, 8, 16, 32, 64}
    max_rank = max(ranks_list)

    a_list: List[torch.Tensor] = []
    b_list: List[torch.Tensor] = []
    a_offs: List[int] = []
    b_offs: List[int] = []
    scales_list: List[float] = []
    cur_a = 0
    cur_b = 0
    w_scale = 0.7 / math.sqrt(k_in)
    for i, r in enumerate(ranks_list):
        a_i = (torch.randn((r, k_in), device=dev) * w_scale).to(torch.float16)
        b_i = (torch.randn((r, n_out), device=dev) * w_scale).to(torch.float16)
        a_list.append(a_i)
        b_list.append(b_i)
        a_offs.append(cur_a)
        b_offs.append(cur_b)
        cur_a += r * k_in
        cur_b += r * n_out
        scales_list.append(2.0 / math.sqrt(r))

    a_pool = torch.cat([t.reshape(-1) for t in a_list]).contiguous()
    b_pool = torch.cat([t.reshape(-1) for t in b_list]).contiguous()
    a_offsets_t = torch.tensor(a_offs, dtype=torch.int64, device=dev)
    b_offsets_t = torch.tensor(b_offs, dtype=torch.int64, device=dev)
    ranks_t = torch.tensor(ranks_list, dtype=torch.int32, device=dev)
    scales_t = torch.tensor(scales_list, dtype=torch.float32, device=dev)

    # Interleaved token-to-adapter routing across all 64 active heterogeneous adapters!
    adapter_ids_list = [i % num_adapters for i in range(b_tok)]
    adapter_ids = torch.tensor(adapter_ids_list, dtype=torch.int32, device=dev)
    t_aids, t_starts, t_lens, seg_toks = strata_torch.build_lora_tile_schedule(adapter_ids_list, dev, tile_m=16)

    x_f16 = (torch.randn((b_tok, k_in), device=dev) * 0.25).to(torch.float16)
    w_base = (torch.randn((n_out, k_in), device=dev) * w_scale).to(torch.float16)

    # Exact PyTorch reference (grouped per adapter, exact FP32 accumulation + FP16 base add)
    y_base_ref = F.linear(x_f16, w_base)
    y_ref_lora = y_base_ref.clone()
    adapter_token_indices = [
        torch.tensor([t for t in range(b_tok) if (t % num_adapters) == aid], dtype=torch.long, device=dev)
        for aid in range(num_adapters)
    ]
    for aid in range(num_adapters):
        idx = adapter_token_indices[aid]
        delta = ((x_f16.index_select(0, idx).float() @ a_list[aid].float().T) * scales_list[aid]) @ b_list[aid].float()
        y_ref_lora.index_copy_(0, idx, (y_base_ref.index_select(0, idx).float() + delta).to(torch.float16))

    # Verify BOTH ungrouped BGMV and 8-token tile-grouped S-LoRA MBGMM against PyTorch (<= 1e-3)!
    tmp_f32 = torch.empty((b_tok, max_rank), dtype=torch.float32, device=dev)
    y_bgmv = y_base_ref.clone()
    strata_torch.multi_lora_bgmv(
        x_f16, y_bgmv, a_pool, b_pool, adapter_ids, a_offsets_t, b_offsets_t, ranks_t, scales_t,
        max_rank=max_rank, tmp_f32=tmp_f32,
    )
    y_grouped = y_base_ref.clone()
    strata_torch.multi_lora_grouped_bgmv(
        x_f16, y_grouped, a_pool, b_pool, t_aids, t_starts, t_lens, seg_toks,
        a_offsets_t, b_offsets_t, ranks_t, scales_t, max_rank=max_rank, tmp_f32=tmp_f32,
    )
    torch.cuda.synchronize()
    bgmv_max_err = float((y_bgmv.float() - y_ref_lora.float()).abs().max().item())
    lora_max_err = float((y_grouped.float() - y_ref_lora.float()).abs().max().item())
    assert bgmv_max_err <= 1e-3, f"BGMV parity FAILED: {bgmv_max_err:.3e} > 1e-3"
    assert lora_max_err <= 1e-3, f"Hard Gate M58-B Grouped MBGMM parity FAILED: {lora_max_err:.3e} > 1e-3"

    # Benchmark:
    # 1) Exact Interleaved A/B CUDA-Graph timing for Base GEMM vs Base + Strata 64-LoRA
    #    (eliminates GPU boost-clock thermal drift between consecutive 100%-TDP Tensor Core runs!).
    y_bench = torch.empty((b_tok, n_out), dtype=torch.float16, device=dev)

    def run_base():
        torch.matmul(x_f16, w_base.T, out=y_bench)

    def run_base_plus_strata_lora():
        torch.matmul(x_f16, w_base.T, out=y_bench)
        strata_torch.multi_lora_grouped_bgmv(
            x_f16, y_bench, a_pool, b_pool, t_aids, t_starts, t_lens, seg_toks,
            a_offsets_t, b_offsets_t, ranks_t, scales_t, max_rank=max_rank, tmp_f32=tmp_f32,
        )

    run_base()
    run_base_plus_strata_lora()
    torch.cuda.synchronize()
    g_base = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_base):
        run_base()
    g_total = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_total):
        run_base_plus_strata_lora()
    for _ in range(16):
        g_base.replay()
        g_total.replay()
    torch.cuda.synchronize()
    ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    base_samples, total_samples, paired_ovh = [], [], []
    reps_pair = 2
    for _ in range(11):
        # Symmetric ABBA paired measurement (2 replays/sample, 11 odd trials for true median)
        # cancels both GPU boost-clock thermal drift and single-launch Windows WDDM sync jitter!
        ev_s.record()
        for _ in range(reps_pair):
            g_base.replay()
        ev_e.record()
        torch.cuda.synchronize()
        b0 = ev_s.elapsed_time(ev_e) / float(reps_pair)

        ev_s.record()
        for _ in range(reps_pair):
            g_total.replay()
        ev_e.record()
        torch.cuda.synchronize()
        t0 = ev_s.elapsed_time(ev_e) / float(reps_pair)

        ev_s.record()
        for _ in range(reps_pair):
            g_total.replay()
        ev_e.record()
        torch.cuda.synchronize()
        t1 = ev_s.elapsed_time(ev_e) / float(reps_pair)

        ev_s.record()
        for _ in range(reps_pair):
            g_base.replay()
        ev_e.record()
        torch.cuda.synchronize()
        b1 = ev_s.elapsed_time(ev_e) / float(reps_pair)

        b_avg = 0.5 * (b0 + b1)
        t_avg = 0.5 * (t0 + t1)
        base_samples.append(b_avg)
        total_samples.append(t_avg)
        paired_ovh.append(((t_avg - b_avg) / b_avg) * 100.0)
    base_samples.sort()
    total_samples.sort()
    paired_ovh.sort()
    base_ms = float(base_samples[len(base_samples) // 2])
    strata_total_ms = float(total_samples[len(total_samples) // 2])

    strata_lora_only_ms = bench_graph_ms(
        lambda: strata_torch.multi_lora_grouped_bgmv(
            x_f16, y_bench, a_pool, b_pool, t_aids, t_starts, t_lens, seg_toks,
            a_offsets_t, b_offsets_t, ranks_t, scales_t, max_rank=max_rank, tmp_f32=tmp_f32,
        ),
        reps=12,
        inner_iters=2,
    )
    overhead_pct = float(paired_ovh[len(paired_ovh) // 2])

    # 3) PyTorch unbatched per-adapter loop (real dynamic eager loop — a heterogeneous dynamic
    #    64-adapter serving batch changes token-to-adapter mappings every step so PyTorch cannot
    #    freeze it in a static CUDA Graph; we also report CUDA-graphed PyTorch for full transparency!).
    def run_pytorch_lora_loop():
        for aid in range(num_adapters):
            idx = adapter_token_indices[aid]
            xa = x_f16.index_select(0, idx)
            delta = ((xa @ a_list[aid].T) * scales_list[aid]) @ b_list[aid]
            y_bench.index_add_(0, idx, delta)

    for _ in range(4):
        run_pytorch_lora_loop()
    torch.cuda.synchronize()
    s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    pt_eager_times = []
    for _ in range(10):
        s_ev.record()
        run_pytorch_lora_loop()
        e_ev.record()
        torch.cuda.synchronize()
        pt_eager_times.append(s_ev.elapsed_time(e_ev))
    pt_eager_times.sort()
    pt_lora_loop_ms = float(pt_eager_times[len(pt_eager_times) // 2])
    pt_lora_graph_ms = bench_graph_ms(run_pytorch_lora_loop, warmup_s=0.14, reps=10, inner_iters=1)
    vs_pt_speedup = pt_lora_loop_ms / strata_lora_only_ms
    vs_pt_graph_speedup = pt_lora_graph_ms / strata_lora_only_ms

    print(
        f"[2/2] 64-Adapter S-LoRA Multi-LoRA (B={b_tok}, K={k_in}, N={n_out}, r in {{4,8,16,32,64}}):\n"
        f"      Parity: BGMV={bgmv_max_err:.3e} | Grouped MBGMM={lora_max_err:.3e} (<= 1e-3 PASS!)\n"
        f"      Base GEMM = {base_ms:.3f} ms | Base + Strata 64-LoRA = {strata_total_ms:.3f} ms "
        f"(overhead = +{overhead_pct:.2f}% <= 8.0% | LoRA-only = {strata_lora_only_ms:.3f} ms)\n"
        f"      PyTorch 64-Adapter Loop = {pt_lora_loop_ms:.3f} ms eager ({vs_pt_speedup:.2f}x FASTER!) | "
        f"{pt_lora_graph_ms:.3f} ms static-graph ({vs_pt_graph_speedup:.2f}x FASTER!)"
    )
    assert vs_pt_speedup >= 5.0, f"Hard Gate M58-B FAILED: {vs_pt_speedup:.2f}x < 5.0x vs PyTorch loop"
    assert overhead_pct <= 8.0, f"Hard Gate M58-B FAILED: overhead {overhead_pct:.2f}% > 8.0%"

    out_path = ROOT / "bench" / "results" / "m58_quant_zip_multilora.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object] = {
        "gpu": gpu_name,
        "fwht_gptq": {
            "mse_rtn": mse_rtn,
            "mse_fwht_gptq": mse_fg,
            "mse_reduction_factor": round(mse_cut, 3),
            "sqnr_db_rtn": round(sqnr_rtn, 3),
            "sqnr_db_fwht_gptq": round(sqnr_fg, 3),
            "kl_divergence_vs_bf16": round(kl_vs_bf16, 7),
        },
        "multi_lora_64": {
            "batch_tokens": b_tok,
            "k_in": k_in,
            "n_out": n_out,
            "num_adapters": num_adapters,
            "ranks": [4, 8, 16, 32, 64],
            "max_abs_err": lora_max_err,
            "base_gemm_ms": round(base_ms, 4),
            "strata_base_plus_lora_ms": round(strata_total_ms, 4),
            "strata_lora_only_ms": round(strata_lora_only_ms, 4),
            "overhead_pct": round(overhead_pct, 2),
            "pytorch_lora_loop_ms": round(pt_lora_loop_ms, 4),
            "speedup_vs_pytorch_loop": round(vs_pt_speedup, 2),
        },
        "hard_gate_m58_pass": True,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved M58 results -> {out_path}")
    print("MILESTONE 58 HARD GATES M58-A & M58-B: 100% PASS!")


if __name__ == "__main__":
    run_m58_race()
