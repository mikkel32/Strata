#!/usr/bin/env python3
"""PyTorch (torch.compile) baseline: Single Transformer block forward + backward + AdamW step."""

from __future__ import annotations

import argparse
import json
import math
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Transformer block train step PyTorch baseline")
    parser.add_argument("--seq", type=int, default=256)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        print("SKIP: PyTorch (`torch`) is not installed on this host.", file=sys.stderr)
        return 0

    if not torch.cuda.is_available():
        print("SKIP: CUDA GPU is not available in PyTorch on this host.", file=sys.stderr)
        return 0

    device = torch.device("cuda")
    torch.manual_seed(0)

    class Block(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.wq = nn.Linear(d, d, bias=False)
            self.wk = nn.Linear(d, d, bias=False)
            self.wv = nn.Linear(d, d, bias=False)
            self.w1 = nn.Linear(d, d * 2, bias=False)
            self.w2 = nn.Linear(d * 2, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            q, k, v = self.wq(rms), self.wk(rms), self.wv(rms)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(x.shape[-1])
            attn = F.softmax(scores, dim=-1) @ v
            h = x + attn
            return h + self.w2(F.silu(self.w1(h)))

    model = Block(args.dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    x = torch.randn((args.seq, args.dim), device=device)

    def train_step() -> float:
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = (out * out).mean()
        loss.backward()
        opt.step()
        return float(loss.item())

    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(args.warmup):
        _ = train_step()
    torch.cuda.synchronize()

    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(args.iters):
        s_ev.record()
        _ = train_step()
        e_ev.record()
        torch.cuda.synchronize()
        samples.append(s_ev.elapsed_time(e_ev) * 1000.0)

    samples.sort()
    median_us = samples[len(samples) // 2]
    peak_vram = int(torch.cuda.max_memory_allocated(device))
    result = {
        "benchmark": "transformer_step",
        "framework": "pytorch_eager_adamw",
        "device": torch.cuda.get_device_name(0),
        "seq": args.seq,
        "dim": args.dim,
        "median_us": round(median_us, 3),
        "peak_vram_bytes": peak_vram,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"transformer_step | {result['device']} | {median_us:.2f} us | "
            f"peak VRAM {peak_vram / 1e6:.2f} MB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
