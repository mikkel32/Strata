#!/usr/bin/env python3
"""PyTorch reference baseline: Packed t1.58 ternary linear layer vs dense BF16 linear.

Measures real CUDA event timings and peak VRAM when PyTorch + CUDA is installed;
never fabricates estimates on CPU-only hosts.
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="t1.58 ternary vs dense linear baseline")
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    try:
        import torch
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
    x = torch.randn((args.m, args.k), device=device, dtype=dtype)
    w_trit = torch.randint(-1, 2, (args.k, args.n), device=device, dtype=torch.int8)
    w_dense = w_trit.to(dtype)

    def dense_linear(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return inp @ weight

    def unpacked_int8_linear(inp: torch.Tensor, weight_i8: torch.Tensor) -> torch.Tensor:
        return inp @ weight_i8.to(inp.dtype)

    framework = "pytorch_compile"
    try:
        compiled_dense = torch.compile(dense_linear)
        compiled_i8 = torch.compile(unpacked_int8_linear)
        _ = compiled_dense(x, w_dense)
        _ = compiled_i8(x, w_trit)
    except Exception:
        compiled_dense = dense_linear
        compiled_i8 = unpacked_int8_linear
        framework = "pytorch_eager_cublas"

    def measure(fn, a: torch.Tensor, b: torch.Tensor) -> tuple[float, int]:
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(args.warmup):
            _ = fn(a, b)
        torch.cuda.synchronize()
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        samples: list[float] = []
        for _ in range(args.iters):
            s_ev.record()
            _ = fn(a, b)
            e_ev.record()
            torch.cuda.synchronize()
            samples.append(s_ev.elapsed_time(e_ev) * 1000.0)
        samples.sort()
        return samples[len(samples) // 2], int(torch.cuda.max_memory_allocated(device))

    dense_us, dense_vram = measure(compiled_dense, x, w_dense)
    i8_us, i8_vram = measure(compiled_i8, x, w_trit)

    result = {
        "benchmark": "ternary_t158_linear",
        "framework": framework,
        "device": torch.cuda.get_device_name(0),
        "shape": [args.m, args.k, args.n],
        "dense_bf16_us": round(dense_us, 3),
        "dense_bf16_vram_bytes": dense_vram,
        "int8_dequant_us": round(i8_us, 3),
        "int8_dequant_vram_bytes": i8_vram,
        "note": "PyTorch lacks native 1.58-bit 5-trits/byte register unpacking; int8 dequant is closest baseline.",
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"ternary_t158_linear | dense={dense_us:.2f} us ({dense_vram / 1e6:.2f} MB) | "
            f"int8-dequant={i8_us:.2f} us ({i8_vram / 1e6:.2f} MB)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
