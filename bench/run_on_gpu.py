#!/usr/bin/env python3
"""Turnkey Strata GPU validation & benchmark runner (Linux / Google Colab A100/H100).

Usage:
    python3 bench/run_on_gpu.py [--target sm_80|sm_90]

Builds Strata in release mode, validates generated PTX with `ptxas` (when installed),
runs live CUDA GPU-vs-CPU numerical parity tests via `strata-runtime`, and runs
head-to-head benchmarks when PyTorch/Triton are available.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent


def run(cmd: list[str], cwd: pathlib.Path = ROOT) -> int:
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Strata turnkey GPU parity & benchmark runner")
    parser.add_argument("--target", default="sm_80", choices=["sm_75", "sm_80", "sm_90"])
    args = parser.parse_args()

    print("=== [1/4] Checking GPU & Toolchain ===", flush=True)
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        run([nvidia_smi, "--query-gpu=name,compute_cap,memory.total", "--format=csv"])
    else:
        print("WARN: nvidia-smi not found (running in CPU-only verification mode).", flush=True)

    print("\n=== [2/4] Building Strata (release) ===", flush=True)
    if run(["cargo", "build", "--release", "--workspace"]) != 0:
        return 1

    print("\n=== [3/4] Emitting & Validating PTX ===", flush=True)
    ptxas = shutil.which("ptxas")
    strata_bin = ROOT / "target" / "release" / ("strata.exe" if sys.platform == "win32" else "strata")
    for example, dims in [
        ("examples/matmul.str", "M=4096,K=4096,N=4096"),
        ("examples/moe_jagged.str", ""),
    ]:
        cmd = [str(strata_bin), "emit-ptx", example, "--target", args.target, "--verify-cubin"]
        if dims:
            cmd.extend(["--dims", dims])
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr, flush=True)
            return 1
        print(f"OK: Strata verified PTX for {example} ({len(proc.stdout)} bytes, {args.target})", flush=True)
        if ptxas:
            with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as tf:
                tf.write(proc.stdout)
                ptx_path = tf.name
            cubin_path = ptx_path + ".cubin"
            rc = run([ptxas, f"-arch={args.target}", ptx_path, "-o", cubin_path])
            pathlib.Path(ptx_path).unlink(missing_ok=True)
            pathlib.Path(cubin_path).unlink(missing_ok=True)
            if rc != 0:
                print(f"FAIL: ptxas rejected {example} for {args.target}", flush=True)
                return 1
            print(f"OK: ptxas assembled {example} cleanly for {args.target}", flush=True)
        else:
            print("INFO: ptxas not installed; relied on Strata in-tree PTX verifier.", flush=True)

    print("\n=== [4/6] Live CUDA Runtime & C-ABI Bridge Parity Suite ===", flush=True)
    if run(["cargo", "test", "--release", "-p", "strata-runtime", "--", "--nocapture"]) != 0:
        return 1
    if run(["cargo", "test", "--release", "-p", "strata-py", "--", "--nocapture"]) != 0:
        return 1

    print("\n=== [5/6] M19 Python/PyTorch `strata_torch` Custom Op & Autograd Proof ===", flush=True)
    if run([sys.executable, "python/strata_torch/test_strata_torch.py"]) != 0:
        return 1

    print("\n=== [6/6] Real LLM-Scale Head-to-Head Arena (`bench/arena.py`) ===", flush=True)
    if run([sys.executable, "bench/arena.py", "--iters", "20"]) != 0:
        return 1
    if run([str(strata_bin), "bench", "bench/suites", "--format", "markdown", "--iters", "10"]) != 0:
        return 1

    print("\nALL GPU VALIDATION CHECKS PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
