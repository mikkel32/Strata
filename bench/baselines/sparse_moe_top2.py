#!/usr/bin/env python3
"""PyTorch baseline: 8-expert top-2 sparse Mixture-of-Experts (MoE) layer.

Compares standard PyTorch padded/looped expert dispatch on CUDA with exact event timing.
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="16-expert top-2 sparse MoE PyTorch baseline")
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("SKIP: PyTorch (`torch`) is not installed on this host.", file=sys.stderr)
        return 0

    if not torch.cuda.is_available():
        print("SKIP: CUDA GPU is not available in PyTorch on this host.", file=sys.stderr)
        return 0

    device = torch.device("cuda")
    torch.manual_seed(0)
    x = torch.randn((args.tokens, args.dim), device=device, dtype=torch.float32)
    router = torch.randn((args.dim, args.experts), device=device, dtype=torch.float32)
    weights = torch.randn((args.experts, args.dim, args.hidden), device=device, dtype=torch.float32)

    def sparse_moe_step(
        inp: torch.Tensor, r_w: torch.Tensor, exp_w: torch.Tensor
    ) -> torch.Tensor:
        logits = inp @ r_w
        topk_vals, topk_idx = torch.topk(logits, k=args.top_k, dim=-1)
        gates = F.softmax(topk_vals, dim=-1)
        out = torch.zeros((args.tokens, args.hidden), device=inp.device, dtype=inp.dtype)
        for e in range(args.experts):
            mask = topk_idx == e
            if mask.any():
                tok_ids, slot_ids = torch.where(mask)
                proj = F.silu(inp[tok_ids] @ exp_w[e])
                out.index_add_(0, tok_ids, proj * gates[tok_ids, slot_ids].unsqueeze(-1))
        return out

    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(args.warmup):
        _ = sparse_moe_step(x, router, weights)
    torch.cuda.synchronize()

    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(args.iters):
        s_ev.record()
        _ = sparse_moe_step(x, router, weights)
        e_ev.record()
        torch.cuda.synchronize()
        samples.append(s_ev.elapsed_time(e_ev) * 1000.0)

    samples.sort()
    median_us = samples[len(samples) // 2]
    peak_vram = int(torch.cuda.max_memory_allocated(device))
    result = {
        "benchmark": "sparse_moe_top2",
        "framework": "pytorch_eager_indexed",
        "device": torch.cuda.get_device_name(0),
        "tokens": args.tokens,
        "dim": args.dim,
        "experts": args.experts,
        "top_k": args.top_k,
        "median_us": round(median_us, 3),
        "peak_vram_bytes": peak_vram,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"sparse_moe_top2 | {result['device']} | {median_us:.2f} us | "
            f"peak VRAM {peak_vram / 1e6:.2f} MB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
