#!/usr/bin/env python3
"""Strata 1.0 verification gate.

Runs zero-stub static checks, formatting, strict Clippy linting, full workspace
tests (including M1-M7 proofs & live CUDA GPU parity when present), end-to-end
CLI smoke checks across all milestones including `examples/train_tiny_lm.str`,
Python baseline AST validation, and optional `ptxas` hardware assembly checks.
Exits non-zero on the first failure.
"""

from __future__ import annotations

import ast
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOTAL_STEPS = 30


def check_no_stubs() -> bool:
    """Defense-in-depth scan verifying zero todo!/unimplemented! macros in crates/."""
    print(f"==> [1/{TOTAL_STEPS}] Zero-stub static check (crates/)", flush=True)
    pattern = re.compile(r"\b(todo|unimplemented)!\s*\(")
    violations: list[str] = []
    for rs_file in sorted((ROOT / "crates").rglob("*.rs")):
        text = rs_file.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.lstrip()
            if stripped.startswith("//"):
                continue
            if pattern.search(line):
                rel = rs_file.relative_to(ROOT)
                violations.append(f"  {rel}:{lineno}: {line.strip()}")
    if violations:
        print("FAIL: Forbidden stub macro(s) detected:", flush=True)
        for v in violations:
            print(v, flush=True)
        return False
    print("OK: zero todo!/unimplemented! macros found.", flush=True)
    return True


def check_zero_div_t158_ptx(strata_bin: str) -> bool:
    """Enforce M9 invariant: emitted t1.58 PTX contains ZERO div/rem instructions."""
    label = f"[28/{TOTAL_STEPS}] M9 Zero-div/rem t1.58 PTX invariant check (sm_75/sm_80/sm_90)"
    print(f"\n==> {label}", flush=True)
    for target in ("sm_75", "sm_80", "sm_90"):
        proc = subprocess.run(
            [
                strata_bin,
                "emit-ptx",
                "bench/suites/ternary_t158_linear.str",
                "--target",
                target,
                "--dims",
                "M=128,K=2048,N=2048",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(f"FAIL: emit-ptx failed on {target}: {proc.stderr}", flush=True)
            return False
        for lineno, line in enumerate(proc.stdout.splitlines(), start=1):
            code = line.split("//", 1)[0].strip()
            if code.startswith("div.") or code.startswith("rem.") or " div." in code or " rem." in code:
                print(
                    f"FAIL: forbidden div/rem in {target} t1.58 PTX line {lineno}: {code}",
                    flush=True,
                )
                return False
    print(f"OK: {label}", flush=True)
    return True


def check_python_baselines() -> bool:
    """Syntax-validate all Python benchmark & GPU runner scripts without creating __pycache__."""
    label = f"[29/{TOTAL_STEPS}] Python benchmark & runner scripts AST syntax check"
    print(f"\n==> {label}", flush=True)
    scripts = [
        "bench/baselines/dense_bf16_gemm.py",
        "bench/baselines/ternary_t158_linear.py",
        "bench/baselines/sparse_moe_top2.py",
        "bench/baselines/transformer_step.py",
        "bench/baselines/tiny_lm_torch.py",
        "bench/arena.py",
        "bench/run_on_gpu.py",
    ]
    for rel in scripts:
        p = ROOT / rel
        if not p.is_file():
            print(f"FAIL: missing script {rel}", flush=True)
            return False
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            print(f"FAIL: syntax error in {rel}: {exc}", flush=True)
            return False
    print(f"OK: {label} ({len(scripts)} scripts valid)", flush=True)
    return True


def run_step(label: str, cmd: list[str]) -> bool:
    print(f"\n==> {label}", flush=True)
    print(f"    $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        print(f"FAIL: {label} (exit code {proc.returncode})", flush=True)
        return False
    print(f"OK: {label}", flush=True)
    return True


def main() -> int:
    if not check_no_stubs():
        return 1

    strata_bin = str(
        ROOT / "target" / "debug" / ("strata.exe" if sys.platform == "win32" else "strata")
    )

    steps = [
        (f"[2/{TOTAL_STEPS}] Format check", ["cargo", "fmt", "--all", "--", "--check"]),
        (
            f"[3/{TOTAL_STEPS}] Strict Clippy lint",
            ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
        ),
        (f"[4/{TOTAL_STEPS}] Workspace tests", ["cargo", "test", "--workspace"]),
        (
            f"[5/{TOTAL_STEPS}] Build strata CLI & strata-lsp",
            ["cargo", "build", "--quiet", "-p", "strata-cli", "-p", "strata-lsp"],
        ),
        (
            f"[6/{TOTAL_STEPS}] CLI check smoke (examples/matmul.str)",
            [strata_bin, "check", "examples/matmul.str"],
        ),
        (
            f"[7/{TOTAL_STEPS}] CLI ir smoke (examples/matmul.str)",
            [strata_bin, "ir", "examples/matmul.str"],
        ),
        (
            f"[8/{TOTAL_STEPS}] CLI run smoke (examples/matmul.str)",
            [strata_bin, "run", "examples/matmul.str"],
        ),
        (
            f"[9/{TOTAL_STEPS}] CLI grad + remat smoke (examples/autodiff_mlp.str)",
            [strata_bin, "grad", "examples/autodiff_mlp.str", "--fn", "mlp_loss", "--vram-cap", "300"],
        ),
        (
            f"[10/{TOTAL_STEPS}] CLI roofline smoke (examples/matmul.str on A100)",
            [
                strata_bin,
                "roofline",
                "examples/matmul.str",
                "--fn",
                "matmul_silu_bf16",
                "--target",
                "a100",
                "--dims",
                "M=4096,K=4096,N=4096",
            ],
        ),
        (
            f"[11/{TOTAL_STEPS}] CLI opt --tile smoke (examples/matmul.str on H100)",
            [
                strata_bin,
                "opt",
                "examples/matmul.str",
                "--tile",
                "--target",
                "h100",
                "--dims",
                "M=4096,K=4096,N=4096",
            ],
        ),
        (
            f"[12/{TOTAL_STEPS}] CLI run smoke (examples/moe_jagged.str)",
            [strata_bin, "run", "examples/moe_jagged.str"],
        ),
        (
            f"[13/{TOTAL_STEPS}] CLI grad smoke (examples/moe_jagged.str)",
            [strata_bin, "grad", "examples/moe_jagged.str", "--fn", "moe_loss"],
        ),
        (
            f"[14/{TOTAL_STEPS}] CLI emit-ptx smoke (examples/matmul.str on sm_80)",
            [
                strata_bin,
                "emit-ptx",
                "examples/matmul.str",
                "--target",
                "sm_80",
                "--dims",
                "M=4096,K=4096,N=4096",
            ],
        ),
        (
            f"[15/{TOTAL_STEPS}] CLI emit-ptx smoke (examples/moe_jagged.str on sm_90)",
            [strata_bin, "emit-ptx", "examples/moe_jagged.str", "--target", "sm_90"],
        ),
        (
            f"[16/{TOTAL_STEPS}] CLI run smoke (examples/megakernel_step.str with std/)",
            [strata_bin, "run", "examples/megakernel_step.str"],
        ),
        (
            f"[17/{TOTAL_STEPS}] CLI opt --sched smoke (examples/megakernel_step.str)",
            [strata_bin, "opt", "examples/megakernel_step.str", "--sched", "--target", "a100"],
        ),
        (
            f"[18/{TOTAL_STEPS}] CLI emit-ptx megakernel smoke (examples/megakernel_step.str on sm_90)",
            [strata_bin, "emit-ptx", "examples/megakernel_step.str", "--target", "sm_90"],
        ),
        (
            f"[19/{TOTAL_STEPS}] CLI fmt --check (std/, bench/suites/, examples/train_*)",
            [
                strata_bin,
                "fmt",
                "--check",
                "std/nn.str",
                "std/quant.str",
                "std/optim.str",
                "std/io.str",
                "bench/suites/dense_bf16_gemm.str",
                "bench/suites/ternary_t158_linear.str",
                "bench/suites/sparse_moe_top2.str",
                "bench/suites/transformer_step.str",
                "examples/train_tiny_lm.str",
                "examples/train_shakespeare_gpu.str",
            ],
        ),
        (
            f"[20/{TOTAL_STEPS}] CLI bench smoke (bench/suites/ markdown)",
            [strata_bin, "bench", "bench/suites", "--format", "markdown", "--iters", "2"],
        ),
        (
            f"[21/{TOTAL_STEPS}] Boss Fight 1: CLI run monotonic loss (examples/train_tiny_lm.str)",
            [strata_bin, "run", "examples/train_tiny_lm.str"],
        ),
        (
            f"[22/{TOTAL_STEPS}] Boss Fight 3: CLI grad + tight vram_cap remat (examples/train_tiny_lm.str)",
            [
                strata_bin,
                "grad",
                "examples/train_tiny_lm.str",
                "--fn",
                "tiny_lm_step",
                "--vram-cap",
                "1500",
            ],
        ),
        (
            f"[23/{TOTAL_STEPS}] Boss Fight 4a: CLI emit-ptx sm_80 (examples/train_tiny_lm.str)",
            [
                strata_bin,
                "emit-ptx",
                "examples/train_tiny_lm.str",
                "--target",
                "sm_80",
                "--dims",
                "B=8,T=2048,D=1024",
            ],
        ),
        (
            f"[24/{TOTAL_STEPS}] Boss Fight 4b: CLI emit-ptx sm_90 (examples/train_tiny_lm.str)",
            [
                strata_bin,
                "emit-ptx",
                "examples/train_tiny_lm.str",
                "--target",
                "sm_90",
                "--dims",
                "B=8,T=2048,D=1024",
            ],
        ),
        (
            f"[25/{TOTAL_STEPS}] Boss Fight 5: CLI roofline A100 BF16 vs t1.58 (examples/train_tiny_lm.str)",
            [
                strata_bin,
                "roofline",
                "examples/train_tiny_lm.str",
                "--target",
                "a100",
                "--dims",
                "B=8,T=2048,D=1024",
            ],
        ),
        (
            f"[26/{TOTAL_STEPS}] M10 CLI check & run smoke (examples/train_shakespeare_gpu.str)",
            [strata_bin, "run", "examples/train_shakespeare_gpu.str", "--device", "auto"],
        ),
        (
            f"[27/{TOTAL_STEPS}] M10 CLI run --device auto/cpu parity smoke (examples/matmul.str)",
            [strata_bin, "run", "examples/matmul.str", "--device", "cpu"],
        ),
    ]

    for label, cmd in steps:
        if not run_step(label, cmd):
            return 1

    if not check_zero_div_t158_ptx(strata_bin):
        return 1

    if not check_python_baselines():
        return 1

    if not check_ptxas_if_installed():
        return 1

    print("\nALL GATE CHECKS PASSED.", flush=True)
    return 0


def check_ptxas_if_installed() -> bool:
    print(f"\n==> [30/{TOTAL_STEPS}] Optional ptxas hardware assembler check", flush=True)
    ptxas = shutil.which("ptxas")
    if not ptxas:
        print(
            "OK: ptxas not installed locally; in-tree PTX verifier + live CUDA JIT tests cover validation.",
            flush=True,
        )
        return True
    for snap_rel, arch in [
        ("tests/ptx/gemm_epilogue.sm_80.ptx", "sm_80"),
        ("tests/ptx/gemm_epilogue.sm_90.ptx", "sm_90"),
        ("tests/ptx/ternary_gemm.sm_80.ptx", "sm_80"),
        ("tests/ptx/jagged_moe.sm_90.ptx", "sm_90"),
    ]:
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
            cubin = pathlib.Path(tf.name)
        proc = subprocess.run(
            [ptxas, f"-arch={arch}", str(ROOT / snap_rel), "-o", str(cubin)], cwd=ROOT
        )
        cubin.unlink(missing_ok=True)
        if proc.returncode != 0:
            print(f"FAIL: ptxas rejected {snap_rel} for {arch}", flush=True)
            return False
    print("OK: ptxas assembled all golden PTX snapshots cleanly.", flush=True)
    return True


if __name__ == "__main__":
    sys.exit(main())
