#!/usr/bin/env python3
"""PyTorch (torch.compile) + optional Triton baseline: 2048x2048 BF16 GEMM + SiLU.

Reports ONLY measured CUDA event latency and peak VRAM when torch+CUDA is available;
exits cleanly with a skip notice on CPU-only hosts without fabricating numbers.
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="BF16 GEMM + SiLU PyTorch/Triton baseline")
    parser.add_argument("--m", type=int, default=2048)
    parser.add_argument("--k", type=int, default=2048)
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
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
    a = torch.randn((args.m, args.k), device=device, dtype=dtype)
    b = torch.randn((args.k, args.n), device=device, dtype=dtype)

    def gemm_silu(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return F.silu(x @ w)

    framework = "pytorch_compile"
    try:
        compiled = torch.compile(gemm_silu)
        _ = compiled(a, b)
    except Exception:
        compiled = gemm_silu
        framework = "pytorch_eager_cublas"

    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(args.warmup):
        _ = compiled(a, b)
    torch.cuda.synchronize()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    times_us: list[float] = []
    for _ in range(args.iters):
        start_ev.record()
        _ = compiled(a, b)
        end_ev.record()
        torch.cuda.synchronize()
        times_us.append(start_ev.elapsed_time(end_ev) * 1000.0)

    times_us.sort()
    median_us = times_us[len(times_us) // 2]
    flops = 2 * args.m * args.k * args.n + 4 * args.m * args.n
    tflops = flops / (median_us * 1e-6) / 1e12
    peak_vram = int(torch.cuda.max_memory_allocated(device))

    result = {
        "benchmark": "dense_bf16_gemm",
        "framework": framework,
        "device": torch.cuda.get_device_name(0),
        "dtype": str(dtype).replace("torch.", ""),
        "shape": [args.m, args.k, args.n],
        "median_us": round(median_us, 3),
        "tflops": round(tflops, 3),
        "peak_vram_bytes": peak_vram,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"dense_bf16_gemm | {result['device']} | {result['dtype']} | "
            f"{median_us:.2f} us | {tflops:.2f} TFLOP/s | peak VRAM {peak_vram / 1e6:.2f} MB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
