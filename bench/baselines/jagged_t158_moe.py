#!/usr/bin/env python3
"""PyTorch baseline: Zipfian 16-expert Top-2 Sparse Ternary MoE (Suite C2 Crown Jewel reference).

Compares standard PyTorch eager/compiled looped ternary-dequantized expert dispatch on CUDA
against Strata 3.0's fused Crown Jewel (`Jagged CSR + t1.58 TwoBitFast + ldmatrix + mma.sync`).
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="16-expert Top-2 Sparse Ternary MoE PyTorch baseline")
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=16)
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
    # Use native hardware Tensor Core dtype (bf16 on sm_80+, fp16 on Turing sm_75).
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    torch.manual_seed(0)
    counts = [420, 290, 220, 180, 150, 130, 115, 100, 90, 80, 70, 63, 55, 45, 40, 0]
    total_routed = sum(counts)
    x = torch.randn((total_routed, args.dim), device=device, dtype=dtype)
    w_i8 = torch.randint(-1, 2, (args.experts, args.dim, args.hidden), device=device, dtype=torch.int8)
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)

    def run_once() -> torch.Tensor:
        out = torch.empty((total_routed, args.hidden), device=device, dtype=torch.float32)
        for e in range(args.experts):
            s0, s1 = offsets[e], offsets[e + 1]
            if s0 == s1:
                continue
            w_deq = w_i8[e].to(dtype)
            out[s0:s1] = F.silu(x[s0:s1] @ w_deq).float()
        return out

    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(args.warmup):
        _ = run_once()
    torch.cuda.synchronize()

    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(args.iters):
        s_ev.record()
        _ = run_once()
        e_ev.record()
        torch.cuda.synchronize()
        samples.append(s_ev.elapsed_time(e_ev) * 1000.0)

    samples.sort()
    median_us = samples[len(samples) // 2]
    flops = 2.0 * total_routed * args.dim * args.hidden
    tflops = flops / (median_us * 1e-6) / 1e12
    peak_vram = int(torch.cuda.max_memory_allocated(device))
    result = {
        "benchmark": "jagged_t158_moe",
        "framework": "pytorch_int8_dequant_loop",
        "device": torch.cuda.get_device_name(0),
        "median_us": round(median_us, 3),
        "tflops": round(tflops, 2),
        "peak_vram_bytes": peak_vram,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"jagged_t158_moe | {result['device']} | {median_us / 1000.0:.3f} ms ({tflops:.2f} TFLOP/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
