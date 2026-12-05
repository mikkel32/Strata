#!/usr/bin/env python3
"""M29 Live PyTorch 2.6 + cuBLAS Arena:
Part A: Closing the cuBLAS Gap
  - 2048^3 & 4096^3 High-AI 128x128x32 TC GEMM (+ fused SiLU) vs PyTorch 2.6 FP16 cuBLAS
  - Skinny (64, 4096, 1024) Split-K TC GEMM vs Split-K=1 vs PyTorch 2.6 FP16 cuBLAS
  - Dual-Projection Fused SwiGLU (512, 2048, 4096) vs unfused PyTorch F.silu(X@Wg)*(X@Wu)
Part B: Full End-to-End Hybrid Block Arena (Forward + Backward + real parameter gradients!)
  - Block 1: Causal GQA FlashAttn-2 + 16E Top-2 Jagged BitcosSparse (<1.58 bpw) MoE
  - Block 2: Fused SRAM Gated Linear Recurrence + 16E Top-2 Jagged BitcosSparse (<1.58 bpw) MoE
Measures real torch.cuda.Event timings AND real torch.cuda.max_memory_allocated() VRAM!
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))


def time_cuda(fn, warmup: int = 5, iters: int = 20) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(iters):
        s.record()
        fn()
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e))
    samples.sort()
    return samples[len(samples) // 2]


def measure_peak_vram_mib(fn) -> float:
    import torch

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return max(0.0, (peak - base) / (1024.0 * 1024.0))


def rms_norm(x, weight, eps: float = 1e-6):
    import torch

    inv = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x.float() * inv).to(x.dtype) * weight


def build_zipf_routing(n_tok: int, num_experts: int, top_k: int, device):
    """Deterministic Zipfian Top-2 token->expert CSR permutation for fair apples-to-apples MoE race."""
    import torch

    rng = np.random.default_rng(2029)
    probs = 1.0 / (np.arange(1, num_experts + 1, dtype=np.float64) ** 1.05)
    probs /= probs.sum()
    e0 = rng.choice(num_experts, size=n_tok, p=probs)
    e1 = (e0 + rng.integers(1, num_experts, size=n_tok)) % num_experts
    exp_ids = np.stack([e0, e1], axis=1).reshape(-1).astype(np.int64)
    tok_ids = np.repeat(np.arange(n_tok, dtype=np.int64), top_k)
    order = np.argsort(exp_ids, kind="stable")
    sorted_exp = exp_ids[order]
    sorted_tok = tok_ids[order]
    counts = np.bincount(sorted_exp, minlength=num_experts).astype(np.int32)
    offsets = np.zeros(num_experts + 1, dtype=np.int32)
    np.cumsum(counts, out=offsets[1:])
    max_exp = int(counts.max())
    gates = torch.full((n_tok * top_k, 1), 0.5, device=device, dtype=torch.float32)
    return (
        torch.from_numpy(sorted_tok).to(device=device, dtype=torch.long),
        torch.from_numpy(offsets).to(device=device, dtype=torch.int32),
        counts,
        max_exp,
        gates,
    )


def pytorch_gated_recurrence_seq(q, k, v, g):
    import torch

    b, h_heads, t, d = q.shape
    state = torch.zeros((b, h_heads, d, d), device=q.device, dtype=q.dtype)
    ys = []
    for ti in range(t):
        gt = g[:, :, ti].unsqueeze(-1).unsqueeze(-1)
        kt = k[:, :, ti, :].unsqueeze(-1)
        vt = v[:, :, ti, :].unsqueeze(-2)
        qt = q[:, :, ti, :].unsqueeze(-2)
        state = state * gt + kt * vt
        ys.append(torch.matmul(qt, state).squeeze(-2))
    return torch.stack(ys, dim=2)


def main() -> int:
    import torch
    import torch.nn.functional as F
    import strata_torch

    assert torch.cuda.is_available(), "CUDA GPU required"
    assert strata_torch.TORCH_OPS_REGISTERED, "strata_torch custom ops must register"
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(dev)
    major, minor = torch.cuda.get_device_capability(dev)
    hdtype = torch.bfloat16 if major >= 8 else torch.float16
    stream = int(torch.cuda.current_stream(dev).cuda_stream)

    print(f"=== M29 LIVE ARENA ON {gpu_name} (sm_{major}{minor}, PyTorch {torch.__version__}) ===\n")
    results: dict = {"gpu": gpu_name, "arch": f"sm_{major}{minor}", "torch": torch.__version__}

    # =========================================================================
    # PART A: CLOSING THE cuBLAS GAP (128x128x32, Split-K, Fused SwiGLU)
    # =========================================================================
    print("--- Part A: Dense TC GEMM (128x128x32 + L2 Swizzle), Split-K, & Fused SwiGLU ---")
    part_a = {}
    # Warm up GPU boost clocks cleanly before timing any kernel!
    _w = torch.randn((2048, 2048), device=dev, dtype=hdtype)
    for _ in range(10):
        _ = torch.matmul(_w, _w)
    del _w
    torch.cuda.synchronize()

    for dim in (2048, 4096):
        torch.manual_seed(dim)
        a = (torch.randn((dim, dim), device=dev, dtype=hdtype) * 0.05).contiguous()
        b = (torch.randn((dim, dim), device=dev, dtype=hdtype) * 0.05).contiguous()
        out_s = torch.empty((dim, dim), device=dev, dtype=torch.float32)

        # Raw GEMM parity + timing
        strata_torch.gemm_tc_128x128_ptrs(
            a.data_ptr(), b.data_ptr(), out_s.data_ptr(), dim, dim, dim, False, stream
        )
        torch.cuda.synchronize()
        ref_raw = torch.matmul(a, b).float()
        raw_err = (out_s - ref_raw).abs().max().item()
        assert raw_err < 5e-2, f"{dim}^3 raw parity failed: {raw_err}"

        s_raw_ms = time_cuda(
            lambda: strata_torch.gemm_tc_128x128_ptrs(
                a.data_ptr(), b.data_ptr(), out_s.data_ptr(), dim, dim, dim, False, stream
            )
        )
        p_raw_ms = time_cuda(lambda: torch.matmul(a, b))
        s_silu_ms = time_cuda(
            lambda: strata_torch.gemm_tc_128x128_ptrs(
                a.data_ptr(), b.data_ptr(), out_s.data_ptr(), dim, dim, dim, True, stream
            )
        )
        p_silu_ms = time_cuda(lambda: F.silu(torch.matmul(a, b)))

        flops = 2.0 * (dim**3)
        s_raw_tf = flops / (s_raw_ms * 1e9)
        p_raw_tf = flops / (p_raw_ms * 1e9)
        s_silu_tf = flops / (s_silu_ms * 1e9)
        p_silu_tf = flops / (p_silu_ms * 1e9)
        raw_ratio = p_raw_ms / s_raw_ms
        silu_ratio = p_silu_ms / s_silu_ms
        print(
            f"  GEMM {dim}^3 raw:  Strata 128x128 = {s_raw_ms:.3f} ms ({s_raw_tf:.2f} TFLOP/s) vs "
            f"cuBLAS = {p_raw_ms:.3f} ms ({p_raw_tf:.2f} TFLOP/s) -> {raw_ratio*100:.1f}% of cuBLAS "
            f"({raw_ratio:.2f}x, err={raw_err:.2e})"
        )
        print(
            f"  GEMM {dim}^3+SiLU: Strata fused   = {s_silu_ms:.3f} ms ({s_silu_tf:.2f} TFLOP/s) vs "
            f"PyTorch= {p_silu_ms:.3f} ms ({p_silu_tf:.2f} TFLOP/s) -> {silu_ratio*100:.1f}% of cuBLAS "
            f"({silu_ratio:.2f}x)"
        )
        part_a[f"gemm_{dim}"] = {
            "strata_raw_ms": round(s_raw_ms, 4),
            "cublas_raw_ms": round(p_raw_ms, 4),
            "strata_raw_tflops": round(s_raw_tf, 2),
            "cublas_raw_tflops": round(p_raw_tf, 2),
            "raw_speedup": round(raw_ratio, 3),
            "strata_silu_ms": round(s_silu_ms, 4),
            "pytorch_silu_ms": round(p_silu_ms, 4),
            "silu_speedup": round(silu_ratio, 3),
        }

    # Skinny Split-K GEMM (64, 4096, 1024)
    m_sk, k_sk, n_sk = 64, 4096, 1024
    a_sk = (torch.randn((m_sk, k_sk), device=dev, dtype=hdtype) * 0.05).contiguous()
    b_sk = (torch.randn((k_sk, n_sk), device=dev, dtype=hdtype) * 0.05).contiguous()
    part_buf = torch.empty((4, m_sk, n_sk), device=dev, dtype=torch.float32)
    out_sk = torch.empty((m_sk, n_sk), device=dev, dtype=torch.float32)
    sk1_ms = time_cuda(
        lambda: strata_torch.gemm_tc_splitk_ptrs(
            a_sk.data_ptr(), b_sk.data_ptr(), 0, 0, 0, out_sk.data_ptr(), m_sk, k_sk, n_sk, 1, 0, stream
        )
    )
    sk4_ms = time_cuda(
        lambda: strata_torch.gemm_tc_splitk_ptrs(
            a_sk.data_ptr(),
            b_sk.data_ptr(),
            0,
            0,
            part_buf.data_ptr(),
            out_sk.data_ptr(),
            m_sk,
            k_sk,
            n_sk,
            4,
            0,
            stream,
        )
    )
    pt_sk_ms = time_cuda(lambda: torch.matmul(a_sk, b_sk))
    print(
        f"  Skinny 64x4096x1024: Strata Split-K=4 = {sk4_ms:.4f} ms (vs SK=1 {sk1_ms:.4f} ms = "
        f"{sk1_ms/sk4_ms:.2f}x) vs cuBLAS = {pt_sk_ms:.4f} ms ({pt_sk_ms/sk4_ms:.2f}x)"
    )
    part_a["skinny_splitk"] = {
        "sk1_ms": round(sk1_ms, 4),
        "sk4_ms": round(sk4_ms, 4),
        "cublas_ms": round(pt_sk_ms, 4),
        "splitk_gain": round(sk1_ms / sk4_ms, 3),
        "vs_cublas": round(pt_sk_ms / sk4_ms, 3),
    }

    # Dual-Projection Fused SwiGLU (512, 2048, 4096) in FP32 training precision + Autograd parity!
    msw, ksw, hsw = 512, 2048, 4096
    x_sw_h = (torch.randn((msw, ksw), device=dev, dtype=hdtype) * 0.05).contiguous()
    wg_sw_h = (torch.randn((ksw, hsw), device=dev, dtype=hdtype) * 0.05).contiguous()
    wu_sw_h = (torch.randn((ksw, hsw), device=dev, dtype=hdtype) * 0.05).contiguous()
    y_sw_out = torch.empty((msw, hsw), device=dev, dtype=torch.float32)

    # Check autograd parity on small tensor
    xa = (torch.randn((32, 64), device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
    wga = (torch.randn((64, 96), device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
    wua = (torch.randn((64, 96), device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
    ys_a = strata_torch.fused_swiglu(xa, wga, wua)
    ys_a.sum().backward()
    gxs, gwgs, gwus = xa.grad.clone(), wga.grad.clone(), wua.grad.clone()
    xa.grad = wga.grad = wua.grad = None
    yp_a = F.silu(xa @ wga) * (xa @ wua)
    yp_a.sum().backward()
    assert (ys_a - yp_a).abs().max().item() < 5e-3
    assert (gxs - xa.grad).abs().max().item() < 5e-3
    assert (gwgs - wga.grad).abs().max().item() < 5e-3
    assert (gwus - wua.grad).abs().max().item() < 5e-3

    s_sw_ms = time_cuda(
        lambda: strata_torch.fused_swiglu_tc_ptrs(
            x_sw_h.data_ptr(), wg_sw_h.data_ptr(), wu_sw_h.data_ptr(), y_sw_out.data_ptr(), msw, ksw, hsw, stream
        )
    )
    p_sw_ms = time_cuda(lambda: F.silu(torch.matmul(x_sw_h, wg_sw_h).float()) * torch.matmul(x_sw_h, wu_sw_h).float())
    s_sw_vram = measure_peak_vram_mib(
        lambda: (
            out := torch.empty((msw, hsw), device=dev, dtype=torch.float32),
            strata_torch.fused_swiglu_tc_ptrs(
                x_sw_h.data_ptr(), wg_sw_h.data_ptr(), wu_sw_h.data_ptr(), out.data_ptr(), msw, ksw, hsw, stream
            ),
        )
    )
    p_sw_vram = measure_peak_vram_mib(
        lambda: F.silu(torch.matmul(x_sw_h, wg_sw_h).float()) * torch.matmul(x_sw_h, wu_sw_h).float()
    )
    print(
        f"  Fused SwiGLU 512x2048x4096 (FP16->FP32): Strata = {s_sw_ms:.3f} ms ({s_sw_vram:.1f} MiB peak) vs "
        f"PyTorch unfused = {p_sw_ms:.3f} ms ({p_sw_vram:.1f} MiB peak) -> "
        f"{p_sw_ms/s_sw_ms:.2f}x faster, {p_sw_vram/max(s_sw_vram,0.1):.2f}x less scratch VRAM\n"
    )
    part_a["fused_swiglu"] = {
        "strata_ms": round(s_sw_ms, 4),
        "pytorch_ms": round(p_sw_ms, 4),
        "speedup": round(p_sw_ms / s_sw_ms, 3),
        "strata_peak_mib": round(s_sw_vram, 2),
        "pytorch_peak_mib": round(p_sw_vram, 2),
    }
    results["part_a"] = part_a

    # =========================================================================
    # PART B: FULL END-TO-END HYBRID BLOCK ARENA (FWD + BWD + REAL GRADS!)
    # =========================================================================
    print("--- Part B: Full End-to-End Hybrid Block Arena (Fwd + Bwd + Real Grads) ---")
    B, T, D = 8, 512, 512
    N_TOK = B * T
    H_Q, H_KV, D_HEAD = 8, 2, 64
    E, TOP_K, H_EXP = 16, 2, 1024
    sorted_tok, offsets_gpu, counts_np, max_exp, gates_gpu = build_zipf_routing(N_TOK, E, TOP_K, dev)

    # Pack 16-expert BitcosSparse (<1.58 bpw) weights for MoE Up [E, D, H_EXP] & Down [E, H_EXP, D]
    rng = np.random.default_rng(77)

    def make_bitcos_expert_pair(d_in: int, d_out: int, sparsity: float = 0.65):
        r = rng.random((E, d_in, d_out))
        trits = np.where(r < sparsity, 0, np.where(rng.integers(0, 2, (E, d_in, d_out)) == 0, 1, -1)).astype(
            np.int8
        )
        nz, toff, sw, bpw = strata_torch.pack_bitcos_blocked_np(trits)
        nz_g = torch.from_numpy(nz.view(np.int32)).to(dev)
        toff_g = torch.from_numpy(toff.view(np.int32)).to(dev)
        sw_g = torch.from_numpy(sw.view(np.int32)).to(dev)
        w_fp16 = torch.from_numpy(trits.astype(np.float16)).to(device=dev, dtype=hdtype)
        w_master = torch.from_numpy(trits.astype(np.float32)).to(dev)
        bitcos_bytes = nz_g.nbytes + toff_g.nbytes + sw_g.nbytes
        fp16_bytes = w_fp16.nbytes
        return (nz_g, toff_g, sw_g, bpw, bitcos_bytes, w_fp16, w_master, fp16_bytes)

    up_nz, up_to, up_sw, up_bpw, up_bc_b, w_up_fp16, w_up_m, up_fp16_b = make_bitcos_expert_pair(D, H_EXP)
    dn_nz, dn_to, dn_sw, dn_bpw, dn_bc_b, w_dn_fp16, w_dn_m, dn_fp16_b = make_bitcos_expert_pair(H_EXP, D)
    moe_bc_mib = (up_bc_b + dn_bc_b) / (1024.0 * 1024.0)
    moe_fp16_mib = (up_fp16_b + dn_fp16_b) / (1024.0 * 1024.0)

    # -------------------------------------------------------------------------
    # Block 1: Causal GQA TC FlashAttn-2 + 16E Top-2 Jagged BitcosSparse MoE
    # -------------------------------------------------------------------------
    torch.manual_seed(11)
    x_blk1 = (torch.randn((B, T, D), device=dev, dtype=hdtype) * 0.05).requires_grad_(True)
    wq1 = (torch.randn((D, H_Q * D_HEAD), device=dev, dtype=hdtype) * 0.04).requires_grad_(True)
    wk1 = (torch.randn((D, H_KV * D_HEAD), device=dev, dtype=hdtype) * 0.04).requires_grad_(True)
    wv1 = (torch.randn((D, H_KV * D_HEAD), device=dev, dtype=hdtype) * 0.04).requires_grad_(True)
    wo1 = (torch.randn((H_Q * D_HEAD, D), device=dev, dtype=hdtype) * 0.04).requires_grad_(True)
    ln1 = torch.ones((D,), device=dev, dtype=hdtype)
    ln2 = torch.ones((D,), device=dev, dtype=hdtype)
    w_up_p1 = w_up_fp16.clone().requires_grad_(True)
    w_dn_p1 = w_dn_fp16.clone().requires_grad_(True)
    w_up_s1 = w_up_m.clone().requires_grad_(True)
    w_dn_s1 = w_dn_m.clone().requires_grad_(True)
    dy_blk1 = torch.randn((B, T, D), device=dev, dtype=hdtype) * 0.02

    def block1_pytorch_fwd_bwd():
        for p in (x_blk1, wq1, wk1, wv1, wo1, w_up_p1, w_dn_p1):
            p.grad = None
        h = rms_norm(x_blk1, ln1)
        q = (h @ wq1).view(B, T, H_Q, D_HEAD).transpose(1, 2).contiguous()
        k = (h @ wk1).view(B, T, H_KV, D_HEAD).transpose(1, 2).contiguous()
        v = (h @ wv1).view(B, T, H_KV, D_HEAD).transpose(1, 2).contiguous()
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        h1 = x_blk1 + (attn.transpose(1, 2).reshape(B, T, D) @ wo1)
        h2 = rms_norm(h1, ln2).reshape(N_TOK, D)
        x_routed = h2.index_select(0, sorted_tok)
        # Pure PyTorch FP16 per-expert MoE loop
        outs = []
        off = 0
        for e_idx in range(E):
            cnt = int(counts_np[e_idx])
            if cnt == 0:
                continue
            xe = x_routed[off : off + cnt]
            he = F.silu(xe @ w_up_p1[e_idx])
            ye = he @ w_dn_p1[e_idx]
            outs.append(ye)
            off += cnt
        y_routed = torch.cat(outs, dim=0) * gates_gpu.to(hdtype)
        y_moe = torch.zeros_like(h2)
        y_moe.index_add_(0, sorted_tok, y_routed)
        out = h1 + y_moe.view(B, T, D)
        (out * dy_blk1).sum().backward()
        return out

    def block1_strata_fwd_bwd():
        for p in (x_blk1, wq1, wk1, wv1, wo1, w_up_s1, w_dn_s1):
            p.grad = None
        h = rms_norm(x_blk1, ln1)
        q = (h @ wq1).view(B, T, H_Q, D_HEAD).transpose(1, 2).contiguous()
        k = (h @ wk1).view(B, T, H_KV, D_HEAD).transpose(1, 2).contiguous()
        v = (h @ wv1).view(B, T, H_KV, D_HEAD).transpose(1, 2).contiguous()
        attn = strata_torch.flash_attention_tc(q, k, v, causal=True)
        h1 = x_blk1 + (attn.transpose(1, 2).reshape(B, T, D) @ wo1)
        h2 = rms_norm(h1, ln2).reshape(N_TOK, D)
        x_routed = h2.index_select(0, sorted_tok)
        h_mid = F.silu(
            strata_torch.jagged_bitcos_moe_ste(
                x_routed, offsets_gpu, up_nz, up_to, up_sw, w_up_s1, max_exp
            )
        )
        y_routed = (
            strata_torch.jagged_bitcos_moe_ste(
                h_mid, offsets_gpu, dn_nz, dn_to, dn_sw, w_dn_s1, max_exp
            )
            * gates_gpu
        )
        y_moe = torch.zeros((N_TOK, D), device=dev, dtype=torch.float32)
        y_moe.index_add_(0, sorted_tok, y_routed.float())
        out = h1 + y_moe.to(hdtype).view(B, T, D)
        (out * dy_blk1).sum().backward()
        return out

    out_s1 = block1_strata_fwd_bwd()
    assert torch.isfinite(out_s1).all() and torch.isfinite(x_blk1.grad).all()
    assert torch.isfinite(w_up_s1.grad).all() and torch.isfinite(w_dn_s1.grad).all()
    out_p1 = block1_pytorch_fwd_bwd()
    assert torch.isfinite(out_p1).all() and torch.isfinite(x_blk1.grad).all()

    b1_s_ms = time_cuda(block1_strata_fwd_bwd, warmup=3, iters=15)
    b1_p_ms = time_cuda(block1_pytorch_fwd_bwd, warmup=3, iters=15)
    b1_s_vram = measure_peak_vram_mib(block1_strata_fwd_bwd)
    b1_p_vram = measure_peak_vram_mib(block1_pytorch_fwd_bwd)
    b1_speedup = b1_p_ms / b1_s_ms
    print(
        f"  Block 1 (GQA FlashAttn-2 + 16E BitcosSparse {up_bpw:.2f} bpw MoE, Fwd+Bwd):"
    )
    print(
        f"    Strata  = {b1_s_ms:.3f} ms | MoE W = {moe_bc_mib:.2f} MiB | Act Peak = {b1_s_vram:.1f} MiB"
    )
    print(
        f"    PyTorch = {b1_p_ms:.3f} ms | MoE W = {moe_fp16_mib:.2f} MiB | Act Peak = {b1_p_vram:.1f} MiB"
    )
    print(
        f"    -> {b1_speedup:.2f}x faster Fwd+Bwd, {moe_fp16_mib/moe_bc_mib:.2f}x smaller MoE weights!"
    )

    # -------------------------------------------------------------------------
    # Block 2: Fused SRAM Gated Recurrence + 16E Top-2 Jagged BitcosSparse MoE
    # -------------------------------------------------------------------------
    torch.manual_seed(22)
    x_blk2 = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.05).requires_grad_(True)
    wq2 = (torch.randn((D, D), device=dev, dtype=torch.float32) * 0.04).requires_grad_(True)
    wk2 = (torch.randn((D, D), device=dev, dtype=torch.float32) * 0.04).requires_grad_(True)
    wv2 = (torch.randn((D, D), device=dev, dtype=torch.float32) * 0.04).requires_grad_(True)
    wg2 = (torch.randn((D, H_Q), device=dev, dtype=torch.float32) * 0.04).requires_grad_(True)
    wo2 = (torch.randn((D, D), device=dev, dtype=torch.float32) * 0.04).requires_grad_(True)
    ln2a = torch.ones((D,), device=dev, dtype=torch.float32)
    ln2b = torch.ones((D,), device=dev, dtype=torch.float32)
    dy_blk2 = torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.02

    def block2_pytorch_fwd_bwd():
        for p in (x_blk2, wq2, wk2, wv2, wg2, wo2, w_up_p1, w_dn_p1):
            p.grad = None
        h = rms_norm(x_blk2, ln2a)
        q = (h @ wq2).view(B, T, H_Q, D_HEAD).transpose(1, 2).contiguous()
        k = (h @ wk2).view(B, T, H_Q, D_HEAD).transpose(1, 2).contiguous()
        v = (h @ wv2).view(B, T, H_Q, D_HEAD).transpose(1, 2).contiguous()
        g = torch.sigmoid(h @ wg2).transpose(1, 2).contiguous() * 0.25 + 0.72
        rec = pytorch_gated_recurrence_seq(q, k, v, g)
        h1 = x_blk2 + (rec.transpose(1, 2).reshape(B, T, D) @ wo2)
        h2 = rms_norm(h1, ln2b).reshape(N_TOK, D).to(hdtype)
        x_routed = h2.index_select(0, sorted_tok)
        outs = []
        off = 0
        for e_idx in range(E):
            cnt = int(counts_np[e_idx])
            if cnt == 0:
                continue
            xe = x_routed[off : off + cnt]
            he = F.silu(xe @ w_up_p1[e_idx])
            outs.append(he @ w_dn_p1[e_idx])
            off += cnt
        y_routed = torch.cat(outs, dim=0) * gates_gpu.to(hdtype)
        y_moe = torch.zeros_like(h2)
        y_moe.index_add_(0, sorted_tok, y_routed)
        out = h1 + y_moe.float().view(B, T, D)
        (out * dy_blk2).sum().backward()
        return out

    def block2_strata_fwd_bwd():
        for p in (x_blk2, wq2, wk2, wv2, wg2, wo2, w_up_s1, w_dn_s1):
            p.grad = None
        h = rms_norm(x_blk2, ln2a)
        q = (h @ wq2).view(B, T, H_Q, D_HEAD).transpose(1, 2).contiguous()
        k = (h @ wk2).view(B, T, H_Q, D_HEAD).transpose(1, 2).contiguous()
        v = (h @ wv2).view(B, T, H_Q, D_HEAD).transpose(1, 2).contiguous()
        g = torch.sigmoid(h @ wg2).transpose(1, 2).contiguous() * 0.25 + 0.72
        rec, _ = strata_torch.gated_recurrence(q, k, v, g, use_tc=False)
        h1 = x_blk2 + (rec.transpose(1, 2).reshape(B, T, D) @ wo2)
        h2 = rms_norm(h1, ln2b).reshape(N_TOK, D).to(hdtype)
        x_routed = h2.index_select(0, sorted_tok)
        h_mid = F.silu(
            strata_torch.jagged_bitcos_moe_ste(
                x_routed, offsets_gpu, up_nz, up_to, up_sw, w_up_s1, max_exp
            )
        )
        y_routed = (
            strata_torch.jagged_bitcos_moe_ste(
                h_mid, offsets_gpu, dn_nz, dn_to, dn_sw, w_dn_s1, max_exp
            )
            * gates_gpu
        )
        y_moe = torch.zeros((N_TOK, D), device=dev, dtype=torch.float32)
        y_moe.index_add_(0, sorted_tok, y_routed.float())
        out = h1 + y_moe.view(B, T, D)
        (out * dy_blk2).sum().backward()
        return out

    out_s2 = block2_strata_fwd_bwd()
    assert torch.isfinite(out_s2).all() and torch.isfinite(x_blk2.grad).all()
    assert torch.isfinite(w_up_s1.grad).all() and torch.isfinite(w_dn_s1.grad).all()
    out_p2 = block2_pytorch_fwd_bwd()
    assert torch.isfinite(out_p2).all() and torch.isfinite(x_blk2.grad).all()

    b2_s_ms = time_cuda(block2_strata_fwd_bwd, warmup=2, iters=10)
    b2_p_ms = time_cuda(block2_pytorch_fwd_bwd, warmup=1, iters=3)
    b2_s_vram = measure_peak_vram_mib(block2_strata_fwd_bwd)
    b2_p_vram = measure_peak_vram_mib(block2_pytorch_fwd_bwd)
    b2_speedup = b2_p_ms / b2_s_ms
    b2_vram_ratio = b2_p_vram / max(b2_s_vram, 0.1)
    print(
        f"  Block 2 (Fused SRAM Gated Recurrence + 16E BitcosSparse {up_bpw:.2f} bpw MoE, Fwd+Bwd):"
    )
    print(
        f"    Strata  = {b2_s_ms:.3f} ms | MoE W = {moe_bc_mib:.2f} MiB | Act Peak = {b2_s_vram:.1f} MiB"
    )
    print(
        f"    PyTorch = {b2_p_ms:.3f} ms | MoE W = {moe_fp16_mib:.2f} MiB | Act Peak = {b2_p_vram:.1f} MiB"
    )
    print(
        f"    -> {b2_speedup:.2f}x faster Fwd+Bwd, {b2_vram_ratio:.2f}x less activation VRAM, "
        f"{moe_fp16_mib/moe_bc_mib:.2f}x smaller MoE weights!\n"
    )

    # Full Hybrid 2-Layer Pair (1 FlashAttn-2+MoE + 1 GatedRecurrence+MoE)
    pair_s_ms = b1_s_ms + b2_s_ms
    pair_p_ms = b1_p_ms + b2_p_ms
    pair_speedup = pair_p_ms / pair_s_ms
    print(
        f"=== COMBINED 2-LAYER HYBRID BLOCK (Fwd+Bwd): Strata = {pair_s_ms:.2f} ms vs "
        f"PyTorch = {pair_p_ms:.2f} ms -> {pair_speedup:.2f}x FASTER ==="
    )

    assert b1_speedup >= 1.5, f"Block 1 speedup {b1_speedup:.2f}x below target"
    assert b2_speedup >= 10.0, f"Block 2 speedup {b2_speedup:.2f}x below target"
    assert pair_speedup >= 2.0, f"Combined hybrid block speedup {pair_speedup:.2f}x < 2.0x"
    assert (moe_fp16_mib / moe_bc_mib) >= 3.0, "MoE weight VRAM savings must be >= 3x"
    assert b2_vram_ratio >= 3.0, f"Block 2 activation VRAM savings {b2_vram_ratio:.2f}x < 3x"

    results["part_b"] = {
        "moe_bitcos_bpw": round(up_bpw, 4),
        "moe_bitcos_mib": round(moe_bc_mib, 3),
        "moe_fp16_mib": round(moe_fp16_mib, 3),
        "moe_weight_compression": round(moe_fp16_mib / moe_bc_mib, 2),
        "block1_gqa_flash_moe": {
            "strata_ms": round(b1_s_ms, 3),
            "pytorch_ms": round(b1_p_ms, 3),
            "speedup": round(b1_speedup, 2),
            "strata_peak_mib": round(b1_s_vram, 2),
            "pytorch_peak_mib": round(b1_p_vram, 2),
        },
        "block2_gated_rec_moe": {
            "strata_ms": round(b2_s_ms, 3),
            "pytorch_ms": round(b2_p_ms, 3),
            "speedup": round(b2_speedup, 2),
            "strata_peak_mib": round(b2_s_vram, 2),
            "pytorch_peak_mib": round(b2_p_vram, 2),
            "vram_savings": round(b2_vram_ratio, 2),
        },
        "hybrid_pair_speedup": round(pair_speedup, 2),
    }

    out_dir = REPO_ROOT / "bench" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "m29_full_block_arena.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
