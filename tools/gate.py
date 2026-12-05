#!/usr/bin/env python3
"""Strata verification gate.

Runs formatting, strict Clippy linting, full workspace tests, and end-to-end
CLI checks on examples/matmul.str. Exits non-zero on the first failure.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def check_no_stubs() -> bool:
    """Defense-in-depth scan verifying zero todo!/unimplemented! macros in crates/."""
    print("==> [1/8] Zero-stub static check (crates/)", flush=True)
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

    steps = [
        ("[2/8] Format check", ["cargo", "fmt", "--all", "--", "--check"]),
        (
            "[3/8] Strict Clippy lint",
            ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
        ),
        ("[4/8] Workspace tests", ["cargo", "test", "--workspace"]),
        (
            "[5/8] CLI check smoke (examples/matmul.str)",
            ["cargo", "run", "--quiet", "-p", "strata-cli", "--", "check", "examples/matmul.str"],
        ),
        (
            "[6/8] CLI ir smoke (examples/matmul.str)",
            ["cargo", "run", "--quiet", "-p", "strata-cli", "--", "ir", "examples/matmul.str"],
        ),
        (
            "[7/8] CLI run smoke (examples/matmul.str)",
            ["cargo", "run", "--quiet", "-p", "strata-cli", "--", "run", "examples/matmul.str"],
        ),
        (
            "[8/8] CLI grad + remat smoke (examples/autodiff_mlp.str)",
            [
                "cargo",
                "run",
                "--quiet",
                "-p",
                "strata-cli",
                "--",
                "grad",
                "examples/autodiff_mlp.str",
                "--fn",
                "mlp_loss",
                "--vram-cap",
                "300",
            ],
        ),
    ]

    for label, cmd in steps:
        if not run_step(label, cmd):
            return 1

    print("\nALL GATE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
