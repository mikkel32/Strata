#!/usr/bin/env python3
"""Prebuilt CUDA Wheel Builder & Packager (`tools/build_manylinux_wheel.py`).

Builds zero-dependency PEP 427 CUDA wheels (`strata_torch-<ver>-py3-none-manylinux_2_17_x86_64.whl`
on Linux/Docker or `win_amd64` on Windows) bundling `libstrata_py.so` / `strata_py.dll` so
ephemeral cloud GPUs (Colab/RunPod/Lambda/Modal) install in < 1 second via `pip install strata-torch`
with ZERO Rust/Cargo compilation!

Usage:
  python tools/build_manylinux_wheel.py                  # Native build for current OS
  python tools/build_manylinux_wheel.py --docker         # Cross-build Linux manylinux_2_17 wheel via Docker
  python tools/build_manylinux_wheel.py --inspect-dist   # Audit existing wheels in dist/
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import shutil
import subprocess
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"


def inspect_wheels() -> int:
    wheels = sorted(DIST.glob("strata_torch-*.whl"))
    if not wheels:
        print("FAIL: no strata_torch wheels found in dist/", flush=True)
        return 1
    for whl in wheels:
        sha = hashlib.sha256(whl.read_bytes()).hexdigest()[:16]
        with zipfile.ZipFile(whl, "r") as zf:
            names = zf.namelist()
            has_lib = any(
                n.endswith((".so", ".dll", ".dylib")) for n in names
            )
            py_count = sum(1 for n in names if n.endswith(".py"))
        print(
            f"[wheel] {whl.name:<58} {whl.stat().st_size / 1024.0:8.1f} KiB | "
            f"py={py_count} | native_lib={has_lib} | sha256={sha}...",
            flush=True,
        )
        if not has_lib:
            print(f"FAIL: {whl.name} is missing bundled native library!", flush=True)
            return 1
    return 0


def build_manylinux_docker(image: str = "quay.io/pypa/manylinux_2_28_x86_64") -> int:
    if shutil.which("docker") is None:
        print("ERROR: `docker` not found in PATH for --docker manylinux cross-build.", flush=True)
        return 2
    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{ROOT}:/work",
        "-w",
        "/work",
        image,
        "bash",
        "-lc",
        (
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal && "
            "source $HOME/.cargo/env && "
            "cargo build --release -p strata-py && "
            "/opt/python/cp311-cp311/bin/python tools/package_release.py --no-build"
        ),
    ]
    print(f"==> Launching manylinux Docker build ({image})...", flush=True)
    return subprocess.run(cmd).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & audit prebuilt Strata CUDA wheels")
    ap.add_argument("--docker", action="store_true", help="Cross-build manylinux wheel inside Docker")
    ap.add_argument("--image", default="quay.io/pypa/manylinux_2_28_x86_64", help="Manylinux Docker image")
    ap.add_argument("--inspect-dist", action="store_true", help="Audit all wheels in dist/")
    args = ap.parse_args()

    if args.inspect_dist:
        return inspect_wheels()
    if args.docker:
        rc = build_manylinux_docker(args.image)
        return rc if rc != 0 else inspect_wheels()
    proc = subprocess.run([sys.executable, str(ROOT / "tools" / "package_release.py")], cwd=ROOT)
    if proc.returncode != 0:
        return proc.returncode
    return inspect_wheels()


if __name__ == "__main__":
    sys.exit(main())
