#!/usr/bin/env python3
"""PyTorch SDPA / FlashAttention baseline (Suite E1 reference)."""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Causal FlashAttention-2 PyTorch SDPA baseline")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--hdim", type=int, default=64)
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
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
    major, _ = torch.cuda.get_device_capability(device)
    if args.dtype == "auto":
        tdtype = torch.bfloat16 if major >= 8 else torch.float16
        tag = "bf16" if major >= 8 else "fp16"
    elif args.dtype == "fp16":
        tdtype, tag = torch.float16, "fp16"
    elif args.dtype == "bf16":
        tdtype, tag = torch.bfloat16, "bf16"
    else:
        tdtype, tag = torch.float32, "f32"
    torch.manual_seed(0)
    q = torch.randn((args.batch, args.heads, args.seq, args.hdim), device=device, dtype=tdtype, requires_grad=True)
    k = torch.randn((args.batch, args.heads, args.seq, args.hdim), device=device, dtype=tdtype, requires_grad=True)
    v = torch.randn((args.batch, args.heads, args.seq, args.hdim), device=device, dtype=tdtype, requires_grad=True)
    dout = torch.randn_like(q)

    def fwd() -> torch.Tensor:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    for _ in range(args.warmup):
        y = fwd()
        y.backward(dout)
        q.grad = k.grad = v.grad = None
    torch.cuda.synchronize()

    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    fwd_samples: list[float] = []
    bwd_samples: list[float] = []
    for _ in range(args.iters):
        s_ev.record()
        y = fwd()
        e_ev.record()
        torch.cuda.synchronize()
        fwd_samples.append(s_ev.elapsed_time(e_ev) * 1000.0)

        s_ev.record()
        y.backward(dout)
        e_ev.record()
        torch.cuda.synchronize()
        bwd_samples.append(s_ev.elapsed_time(e_ev) * 1000.0)
        q.grad = k.grad = v.grad = None

    fwd_samples.sort()
    bwd_samples.sort()
    result = {
        "benchmark": "flash_attn",
        "framework": f"pytorch_sdpa_{tag}",
        "device": torch.cuda.get_device_name(0),
        "fwd_median_us": round(fwd_samples[len(fwd_samples) // 2], 3),
        "bwd_median_us": round(bwd_samples[len(bwd_samples) // 2], 3),
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"flash_attn | {result['device']} | fwd={result['fwd_median_us']/1000.0:.3f} ms | "
            f"bwd={result['bwd_median_us']/1000.0:.3f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
