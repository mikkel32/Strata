#!/usr/bin/env python3
"""Milestone 26 / 31 / 36 / 44 / 54 / 66 / 76 / 88 / 96 — Strata v2.3.0 Project AWAKENING Release Packaging Tool (`tools/package_release.py`).

Stages release binaries (`strata`, `strata-lsp`, `strata-serve`, `strata_py.dll`/`.so`), builds an
installable PEP 427 Python wheel (`dist/strata_torch-2.3.0-*.whl`) with verified SHA-256 `RECORD`
digests and bundled native library (all 29 Python modules including `genesis3_350m.py`, `genesis3.py`,
`sleep_consolidate_v3.py`, `stpk_export.py`, `genesis.py`, `living_weights.py`, `alchemy.py`,
`invented_mixer.py`, `draft_fit.py`, `solo_zero.py`, `bittune.py`, `compiler_backend.py`,
`diffusion.py`, `basis_moe.py`, `reversible.py`, `qwen4.py`, `serve.py`), packages the self-contained
VS Code Living Copilot extension (`dist/strata-lang-2.3.0.vsix`), and writes `dist/SHA256SUMS.txt`.

Usage:
  python tools/package_release.py           # Build release artifacts + package dist/
  python tools/package_release.py --no-build # Package already-built target/release artifacts
  python tools/package_release.py --check    # Verify existing dist/ artifacts (or build if absent)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import pathlib
import platform
import shutil
import subprocess
import sys
import zipfile

import os

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
VERSION = os.environ.get("STRATA_RELEASE_VERSION", "2.3.0")


def platform_tag() -> str:
    if sys.platform == "win32":
        return "win_amd64"
    if sys.platform == "darwin":
        arch = platform.machine().lower()
        return f"macosx_11_0_{arch}"
    arch = platform.machine().lower()
    return f"manylinux_2_17_{arch}"


def binary_names() -> tuple[str, str, str, str]:
    if sys.platform == "win32":
        return ("strata.exe", "strata-lsp.exe", "strata-serve.exe", "strata_py.dll")
    if sys.platform == "darwin":
        return ("strata", "strata-lsp", "strata-serve", "libstrata_py.dylib")
    return ("strata", "strata-lsp", "strata-serve", "libstrata_py.so")


def sha256_b64_nopad(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def build_release_binaries() -> None:
    print("==> Building release binaries (strata-cli, strata-lsp, strata-serve, strata-py)...", flush=True)
    cmd = ["cargo", "build", "--release", "-p", "strata-cli", "-p", "strata-lsp", "-p", "strata-serve", "-p", "strata-py"]
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise RuntimeError(f"cargo build --release failed (exit code {proc.returncode})")


def build_python_wheel(py_lib_src: pathlib.Path, py_lib_name: str) -> pathlib.Path:
    tag = platform_tag()
    whl_path = DIST / f"strata_torch-{VERSION}-py3-none-{tag}.whl"
    dist_info = f"strata_torch-{VERSION}.dist-info"

    pkg_dir = ROOT / "python" / "strata_torch"
    py_sources = [
        "__init__.py",
        "_ffi.py",
        "alchemy.py",
        "audit.py",
        "basis_moe.py",
        "bittune.py",
        "compiler_backend.py",
        "continual.py",
        "delta_bundle.py",
        "diffusion.py",
        "draft_fit.py",
        "export_coreml_living.py",
        "genesis.py",
        "genesis2.py",
        "genesis3.py",
        "genesis3_350m.py",
        "invented_mixer.py",
        "living_weights.py",
        "memory.py",
        "moe_nvfp4.py",
        "nn.py",
        "ops.py",
        "ops_vision.py",
        "optim.py",
        "profiler.py",
        "quant.py",
        "qwen4.py",
        "reversible.py",
        "serve.py",
        "sleep_consolidate.py",
        "sleep_consolidate_v3.py",
        "solo_zero.py",
        "spec.py",
        "stpk_export.py",
        "test_strata_torch.py",
        "vision.py",
        "wsp.py",
    ]

    metadata = (
        f"Metadata-Version: 2.1\n"
        f"Name: strata-torch\n"
        f"Version: {VERSION}\n"
        f"Summary: Zero-copy PyTorch custom_op, GENESIS-3 Living Weights, Zero-Forgetting Sleep & 4-backend compiler bridge for Strata v{VERSION} Project AWAKENING\n"
        f"License: MIT\n"
        f"Requires-Python: >=3.9\n"
        f"\n"
        f"Drop-in zero-copy CUDA kernels & universal compiler bridge from Strata v{VERSION} Project AWAKENING\n"
        f"(GENESIS-3-350M 3-memory-system Living Brain, 10-domain zero-forgetting sleep consolidation, CUDA-Graphed\n"
        f"local Living Desktop Copilot, strata invent autonomous discovery, sub-1-bit LUT-VQ & Procedural Weights,\n"
        f"SRAM Living Weights with exact bilevel meta-gradients, SoloZeRO, BitTune DoRA, Qwen4-35B-A3B, and DINOv3 SSL).\n"
    ).encode("utf-8")

    wheel_meta = (
        f"Wheel-Version: 1.0\n"
        f"Generator: strata-package-release ({VERSION})\n"
        f"Root-Is-Purelib: false\n"
        f"Tag: py3-none-{tag}\n"
    ).encode("utf-8")

    records: list[str] = []
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in py_sources:
            src = pkg_dir / fname
            data = src.read_bytes()
            arc = f"strata_torch/{fname}"
            zf.writestr(arc, data)
            records.append(f"{arc},{sha256_b64_nopad(data)},{len(data)}")

        lib_data = py_lib_src.read_bytes()
        lib_arc = f"strata_torch/{py_lib_name}"
        zf.writestr(lib_arc, lib_data)
        records.append(f"{lib_arc},{sha256_b64_nopad(lib_data)},{len(lib_data)}")

        meta_arc = f"{dist_info}/METADATA"
        zf.writestr(meta_arc, metadata)
        records.append(f"{meta_arc},{sha256_b64_nopad(metadata)},{len(metadata)}")

        whl_arc = f"{dist_info}/WHEEL"
        zf.writestr(whl_arc, wheel_meta)
        records.append(f"{whl_arc},{sha256_b64_nopad(wheel_meta)},{len(wheel_meta)}")

        rec_arc = f"{dist_info}/RECORD"
        records.append(f"{rec_arc},,")
        zf.writestr(rec_arc, ("\n".join(records) + "\n").encode("utf-8"))

    return whl_path


def build_vscode_vsix() -> pathlib.Path:
    vsix_path = DIST / f"strata-lang-{VERSION}.vsix"
    ext_root = ROOT / "editors" / "vscode-strata"
    pkg_json = json.loads((ext_root / "package.json").read_text(encoding="utf-8"))
    publisher = pkg_json.get("publisher", "strata-lang")
    name = pkg_json.get("name", "strata-lang")
    display = pkg_json.get("displayName", "Strata Language Support")
    desc = pkg_json.get("description", "Strata GPU language support")
    engine = pkg_json.get("engines", {}).get("vscode", "^1.85.0")

    content_types = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension=".json" ContentType="application/json"/>\n'
        '  <Default Extension=".js" ContentType="application/javascript"/>\n'
        '  <Default Extension=".ts" ContentType="text/plain"/>\n'
        '  <Default Extension=".md" ContentType="text/markdown"/>\n'
        '  <Default Extension=".vsixmanifest" ContentType="text/xml"/>\n'
        '</Types>\n'
    ).encode("utf-8")

    vsix_manifest = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011">\n'
        '  <Metadata>\n'
        f'    <Identity Language="en-US" Id="{name}" Version="{VERSION}" Publisher="{publisher}"/>\n'
        f'    <DisplayName>{display}</DisplayName>\n'
        f'    <Description xml:space="preserve">{desc}</Description>\n'
        '  </Metadata>\n'
        '  <Installation>\n'
        f'    <InstallationTarget Id="Microsoft.VisualStudio.Code" Version="{engine}"/>\n'
        '  </Installation>\n'
        '  <Dependencies/>\n'
        '  <Assets>\n'
        '    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true"/>\n'
        '  </Assets>\n'
        '</PackageManifest>\n'
    ).encode("utf-8")

    ext_files = [
        "package.json",
        "language-configuration.json",
        "tsconfig.json",
        "syntaxes/strata.tmLanguage.json",
        "src/extension.ts",
        "out/extension.js",
    ]
    with zipfile.ZipFile(vsix_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("extension.vsixmanifest", vsix_manifest)
        for rel in ext_files:
            zf.writestr(f"extension/{rel}", (ext_root / rel).read_bytes())

    return vsix_path


def write_sha256sums() -> pathlib.Path:
    sums_path = DIST / "SHA256SUMS.txt"
    lines: list[str] = []
    for p in sorted(DIST.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS.txt":
            continue
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{digest}  {p.name}")
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums_path


def verify_dist() -> bool:
    cli_name, lsp_name, serve_name, py_lib_name = binary_names()
    tag = platform_tag()
    whl_path = DIST / f"strata_torch-{VERSION}-py3-none-{tag}.whl"
    vsix_path = DIST / f"strata-lang-{VERSION}.vsix"
    sums_path = DIST / "SHA256SUMS.txt"

    for p in [DIST / cli_name, DIST / lsp_name, DIST / serve_name, DIST / py_lib_name, whl_path, vsix_path, sums_path]:
        if not p.is_file() or p.stat().st_size == 0:
            print(f"FAIL: missing or empty release artifact {p}", flush=True)
            return False

    # Verify SHA256SUMS.txt covers every packaged file cleanly
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected_hex, fname = line.split(None, 1)
        fp = DIST / fname.strip()
        if not fp.is_file():
            print(f"FAIL: SHA256SUMS references missing file {fname}", flush=True)
            return False
        actual_hex = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual_hex != expected_hex:
            print(f"FAIL: SHA256SUMS mismatch for {fname}", flush=True)
            return False

    # Verify every SHA-256 entry in the wheel's RECORD
    with zipfile.ZipFile(whl_path, "r") as zf:
        names = set(zf.namelist())
        rec_name = f"strata_torch-{VERSION}.dist-info/RECORD"
        if rec_name not in names:
            print(f"FAIL: wheel missing {rec_name}", flush=True)
            return False
        for line in zf.read(rec_name).decode("utf-8").splitlines():
            if not line.strip():
                continue
            arc, digest, size_str = line.split(",")
            if arc == rec_name:
                continue
            blob = zf.read(arc)
            if sha256_b64_nopad(blob) != digest or str(len(blob)) != size_str:
                print(f"FAIL: wheel RECORD checksum mismatch for {arc}", flush=True)
                return False

        for req in (
            "strata_torch/alchemy.py",
            "strata_torch/audit.py",
            "strata_torch/basis_moe.py",
            "strata_torch/bittune.py",
            "strata_torch/compiler_backend.py",
            "strata_torch/continual.py",
            "strata_torch/delta_bundle.py",
            "strata_torch/diffusion.py",
            "strata_torch/draft_fit.py",
            "strata_torch/export_coreml_living.py",
            "strata_torch/genesis.py",
            "strata_torch/genesis2.py",
            "strata_torch/genesis3.py",
            "strata_torch/genesis3_350m.py",
            "strata_torch/invented_mixer.py",
            "strata_torch/living_weights.py",
            "strata_torch/memory.py",
            "strata_torch/moe_nvfp4.py",
            "strata_torch/nn.py",
            "strata_torch/ops.py",
            "strata_torch/ops_vision.py",
            "strata_torch/optim.py",
            "strata_torch/profiler.py",
            "strata_torch/quant.py",
            "strata_torch/qwen4.py",
            "strata_torch/reversible.py",
            "strata_torch/serve.py",
            "strata_torch/sleep_consolidate.py",
            "strata_torch/sleep_consolidate_v3.py",
            "strata_torch/solo_zero.py",
            "strata_torch/spec.py",
            "strata_torch/stpk_export.py",
            "strata_torch/vision.py",
            "strata_torch/wsp.py",
            f"strata_torch/{py_lib_name}",
        ):
            if req not in names:
                print(f"FAIL: wheel missing {req}", flush=True)
                return False

    # Verify VSIX OPC entries including self-contained executable out/extension.js!
    with zipfile.ZipFile(vsix_path, "r") as zf:
        names = set(zf.namelist())
        for req in (
            "[Content_Types].xml",
            "extension.vsixmanifest",
            "extension/package.json",
            "extension/syntaxes/strata.tmLanguage.json",
            "extension/src/extension.ts",
            "extension/out/extension.js",
        ):
            if req not in names:
                print(f"FAIL: VSIX missing {req}", flush=True)
                return False
        ext_js = zf.read("extension/out/extension.js").decode("utf-8")
        if "function activate" not in ext_js or "Content-Length" not in ext_js:
            print("FAIL: VSIX extension/out/extension.js missing LSP client entry point", flush=True)
            return False

    print(f"OK: Verified all Strata {VERSION} release artifacts in dist/:", flush=True)
    for p in sorted(DIST.iterdir()):
        print(f"    {p.name:<48} {p.stat().st_size / 1024.0:8.1f} KiB", flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=f"Package & verify Strata v{VERSION} release artifacts")
    ap.add_argument("--no-build", action="store_true", help="Skip cargo build --release")
    ap.add_argument("--check", action="store_true", help="Only verify existing dist/ artifacts")
    args = ap.parse_args()

    if args.check:
        return 0 if verify_dist() else 1

    if not args.no_build:
        build_release_binaries()

    DIST.mkdir(parents=True, exist_ok=True)
    # Remove stale older-version wheels/VSIX while preserving current-version cross-platform wheels (e.g. manylinux)!
    for old in list(DIST.glob("strata_torch-*.whl")) + list(DIST.glob("strata-lang-*.vsix")):
        if f"-{VERSION}-" in old.name and platform_tag() not in old.name:
            continue
        old.unlink(missing_ok=True)
    rel_dir = ROOT / "target" / "release"
    cli_name, lsp_name, serve_name, py_lib_name = binary_names()
    for bname in (cli_name, lsp_name, serve_name, py_lib_name):
        src = rel_dir / bname
        if not src.is_file():
            raise FileNotFoundError(f"Missing release binary: {src}")
        shutil.copy2(src, DIST / bname)

    build_python_wheel(rel_dir / py_lib_name, py_lib_name)
    build_vscode_vsix()
    write_sha256sums()
    return 0 if verify_dist() else 1


if __name__ == "__main__":
    sys.exit(main())
