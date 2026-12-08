#!/usr/bin/env python3
"""Milestone 54 — Turnkey Cloud Qwen4-35B-A3B Benchmark & Deployment Runner (`tools/bench_qwen4_cloud.py`).

Single-command cloud harness for NVIDIA L4 (24 GB `sm_89`), RTX 5090 (32 GB), A100 (80 GB `sm_80`),
and H100 (80 GB `sm_90`/`sm_90a`) GPUs that:
1. Auto-probes physical GPU silicon (`sm_arch`, VRAM, L2 size, CUDA, PyTorch, optional `vllm` /
   `sglang` / `llama-bench` installation).
2. Builds release `strata`, `strata-serve`, and `strata-py` (`libstrata_py.so` / `strata_py.dll`).
3. Selects the exact Qwen4-35B-A3B residency mode for detected VRAM:
   - `>= 70 GiB` (A100/H100 80GB): Full BF16 + W4/W5 + 20B Engram host-pinned + 1M QSA + DFlash 2 + PDL
   - `>= 28 GiB` (RTX 5090 32GB): Full 35B W4+W5 resident in VRAM + 0-VRAM `.engram` + DFlash 2
   - `>= 20 GiB` (L4 24GB `sm_89`): Full 35B W4+W5 + 48 MiB L2 persistence (`CU_ACCESS_PROPERTY_PERSISTING`)
     + 242 TF/s native FP8 block-scaled + 0-VRAM `.engram` + DFlash 2
   - `< 20 GiB` (8–16 GB workstation): Zero-Swap Hetero GPU Hot-Expert LRU + AVX2+FMA CPU + 0-VRAM `.engram`
4. Executes `strata pack`, `m49`–`m52` Rust GPU proofs, `race_m53_qwen4_crucible.py`,
   `bench/qwen4_quality_audit.py`, and `race_m52_serve_e2e.py`.
5. Emits `bench/results/qwen4_cloud_results.json` and `bench/QWEN4_CLOUD_REPORT.md`.

Usage:
  python3 tools/bench_qwen4_cloud.py                 # Full turnkey Qwen4 cloud benchmark run
  python3 tools/bench_qwen4_cloud.py --dry-run       # Print detected hardware + execution plan
  python3 tools/bench_qwen4_cloud.py --local-check   # Validate presets, scripts & renderer locally
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import pathlib
import platform
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "bench" / "results"
OUT_JSON = RESULTS_DIR / "qwen4_cloud_results.json"
OUT_MD = ROOT / "bench" / "QWEN4_CLOUD_REPORT.md"


@dataclass
class Qwen4CloudProfile:
    gpu_name: str
    sm_arch: str
    vram_gib: float
    residency_mode: str
    use_l2_persist: bool
    use_pdl: bool
    use_native_fp8: bool
    has_vllm: bool
    has_sglang: bool
    has_llama_bench: bool
    platform_os: str


def select_qwen4_residency(gpu_name: str, sm_arch: str, vram_gib: float) -> Qwen4CloudProfile:
    """Choose the exact hardware-optimal Qwen4-35B-A3B execution strategy for target silicon."""
    if vram_gib >= 70.0:
        mode = "full-vram-80gb-bf16-w4w5-pdl"
    elif vram_gib >= 28.0:
        mode = "full-vram-32gb-w4w5-dflash2"
    elif vram_gib >= 20.0:
        mode = "full-vram-24gb-l4-l2persist-w4w5-dflash2"
    else:
        mode = "hetero-8gb-zero-swap-lru-avx2-engram"

    use_l2 = sm_arch in ("sm_80", "sm_86", "sm_89", "sm_90", "sm_90a", "sm_100", "sm_100a")
    use_pdl = sm_arch in ("sm_90", "sm_90a", "sm_100", "sm_100a")
    use_fp8 = sm_arch in ("sm_89", "sm_90", "sm_90a", "sm_100", "sm_100a")

    return Qwen4CloudProfile(
        gpu_name=gpu_name,
        sm_arch=sm_arch,
        vram_gib=vram_gib,
        residency_mode=mode,
        use_l2_persist=use_l2,
        use_pdl=use_pdl,
        use_native_fp8=use_fp8,
        has_vllm=shutil.which("vllm") is not None,
        has_sglang=shutil.which("sglang") is not None,
        has_llama_bench=shutil.which("llama-bench") is not None,
        platform_os=f"{platform.system()}-{platform.machine()}",
    )


def probe_qwen4_env(python_exe: str) -> Qwen4CloudProfile:
    gpu_name = "Unknown/CPU"
    sm_arch = "sm_75"
    vram_gib = 8.0
    code = (
        "import json\n"
        "d={'name':'CPU','sm':'cpu','vram':0.0}\n"
        "try:\n"
        " import torch\n"
        " if torch.cuda.is_available():\n"
        "  maj,minr=torch.cuda.get_device_capability(0)\n"
        "  d={'name':torch.cuda.get_device_name(0),'sm':f'sm_{maj}{minr}','vram':round(torch.cuda.get_device_properties(0).total_memory/(1024**3),2)}\n"
        "except Exception: pass\n"
        "print(json.dumps(d))\n"
    )
    try:
        proc = subprocess.run([python_exe, "-c", code], capture_output=True, text=True, timeout=20)
        if proc.returncode == 0 and proc.stdout.strip():
            info = json.loads(proc.stdout.strip().splitlines()[-1])
            gpu_name = str(info["name"])
            sm_arch = str(info["sm"])
            vram_gib = float(info["vram"])
    except Exception:
        pass
    return select_qwen4_residency(gpu_name, sm_arch, vram_gib)


def build_qwen4_plan(
    prof: Qwen4CloudProfile,
    python_exe: str,
    model_path: str | None = None,
    dflash2_path: str | None = None,
    skip_build: bool = False,
    suite: str = "default",
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    if not skip_build:
        plan.append(
            {
                "id": "build_qwen4_stack",
                "desc": "Build release strata, strata-serve, and strata-py binaries",
                "cmd": [
                    "cargo",
                    "build",
                    "--release",
                    "-p",
                    "strata-cli",
                    "-p",
                    "strata-serve",
                    "-p",
                    "strata-py",
                ],
            }
        )
    if model_path:
        exe = str(ROOT / "target" / "release" / ("strata.exe" if sys.platform == "win32" else "strata"))
        cmd = [exe, "pack", "--model", model_path, "--out", "qwen4_cloud.stpk", "--preset", "qwen4-full-quality", "--zip", "--fwht"]
        if dflash2_path:
            cmd.extend(["--dflash2", dflash2_path])
        plan.append({"id": "pack_real_checkpoint", "desc": f"Pack real checkpoint `{model_path}` -> .stpk + .engram", "cmd": cmd})

    for test_name, desc in [
        ("m45_l2_fp8_superopt", "M45 L2 Persistence & Native sm_89 242 TF/s Block-Scaled FP8 CUBINs"),
        ("m49_qwen4_core_kernels", "M49 Qwen4 Core Kernels (DeltaNet Rollback, 1M QSA, 0-VRAM Engram)"),
        ("m50_w4a16_sampler_hetero", "M50 Roofline W4/W5 Decode-MoE, 248K Sampler & Hetero AVX2+FMA"),
        ("m51_dflash2_spec_megakernel", "M51 DFlash 2/Tree/Lookup Spec Engine, PDL & Persistent Megakernel"),
        ("m52_loader_pack_serve", "M52 Real GGUF/SafeTensors Loaders, strata pack & strata-serve SSE"),
    ]:
        plan.append(
            {
                "id": f"rust_{test_name}",
                "desc": desc,
                "cmd": ["cargo", "test", "--release", "-p", "strata-cli", "--test", test_name, "--", "--test-threads=1"],
            }
        )

    for step_id, desc, script in [
        ("race_m49_qwen4", "Live M49 Qwen4 Core Kernel Race (DeltaNet 133x, 1M QSA O(1))", "bench/suites/race_m49_qwen4_kernels.py"),
        ("race_m50_moe_sampler", "Live M50 W4A16 Decode-MoE (>80% HBM) & 248K Sampler Race", "bench/suites/race_m50_decode_moe_sampler.py"),
        ("race_m51_spec_decode", "Live M51 5L DFlash 2 TC, 40L SpecDecode & 16L Megakernel Race", "bench/suites/race_m51_spec_decode.py"),
        ("race_m52_serve_e2e", "Live M52 InferenceEngine 100% Parity & strata-serve 64-Stream SSE", "bench/suites/race_m52_serve_e2e.py"),
        ("crucible_53ab_qwen4", f"Live M53 Crucibles 53-A/B ({prof.residency_mode})", "bench/suites/race_m53_qwen4_crucible.py"),
        ("audit_53d_quality", "Live M53 Zero-Quality-Sacrifice Audit (0.00e0 Zip/Rollback, KL<0.015, 1M Needles)", "bench/qwen4_quality_audit.py"),
    ]:
        plan.append({"id": step_id, "desc": desc, "cmd": [python_exe, script]})

    if suite == "singularity":
        for test_name, desc in [
            ("m68_bitplane_self_spec", "M68 Exact Bit-Plane Self-Speculation & Residual DMA"),
            ("m69_layerpipe_hotcold_nvme", "M69 LayerPipe Compressed PCIe + Hot-Neuron AVX2 + Async NVMe"),
            ("m70_cross_spec_and_draft_fit", "M70 Cross-Model Speculative Engine & strata draft-fit Auto-Distiller"),
            ("m71_fwht_tiered_kv", "M71 FWHT-Rotated 2-Bit/4-Bit Paged KV & 256K-1M Lossless Sparse Paging"),
            ("m75_singularity_crucible", "M75 Real Qwen2.5 + Distinct-40L Qwen4-35B-A3B Multi-Tier v2 (0 B Aliased)"),
        ]:
            plan.append(
                {
                    "id": f"rust_{test_name}",
                    "desc": desc,
                    "cmd": ["cargo", "test", "--release", "-p", "strata-cli", "--test", test_name, "--", "--test-threads=1"],
                }
            )
        plan.append(
            {
                "id": "singularity_crucible_v11",
                "desc": f"M75 Strata v1.1.0 Singularity Crucible ({prof.residency_mode}, 500-1,000+ TPS cloud target vs vLLM/llama.cpp)",
                "cmd": [python_exe, "bench/singularity_crucible_v11.py"],
            }
        )
        if prof.vram_gib >= 20.0:
            plan.append(
                {
                    "id": "singularity_cloud_7b_14b_solo_zero",
                    "desc": f"M76 Cloud 7B-14B Training via SoloZeRO + Reversible AD + BitTune on {prof.gpu_name}",
                    "cmd": [python_exe, "bench/suites/race_m72_solo_zero.py"],
                }
            )
    return plan


def render_qwen4_report(prof: Qwen4CloudProfile, logs: list[dict[str, Any]]) -> str:
    lines = [
        f"# Strata 9.0 — Qwen4-35B-A3B Cloud Benchmark Report ({prof.gpu_name})",
        "",
        f"- **GPU:** `{prof.gpu_name}` (`{prof.sm_arch}`, `{prof.vram_gib:.2f} GiB`)",
        f"- **Residency Mode:** `{prof.residency_mode}`",
        f"- **Hardware Features:** L2 Persistence=`{prof.use_l2_persist}`, Hopper/Blackwell PDL=`{prof.use_pdl}`, Native FP8=`{prof.use_native_fp8}`",
        f"- **Detected External Engines:** vLLM=`{prof.has_vllm}`, SGLang=`{prof.has_sglang}`, llama-bench=`{prof.has_llama_bench}`",
        "",
        "| Step | Status | Elapsed (s) | Description |",
        "|---|---|---:|---|",
    ]
    for entry in logs:
        lines.append(f"| `{entry['id']}` | **{entry['status']}** | {entry['elapsed_s']:.2f} | {entry['desc']} |")
    lines.append("")
    return "\n".join(lines)


def run_local_check(python_exe: str, suite: str = "default") -> int:
    required = [
        "bench/suites/race_m49_qwen4_kernels.py",
        "bench/suites/race_m50_decode_moe_sampler.py",
        "bench/suites/race_m51_spec_decode.py",
        "bench/suites/race_m52_serve_e2e.py",
        "bench/suites/race_m53_qwen4_crucible.py",
        "bench/qwen4_quality_audit.py",
        "bench/singularity_crucible_v11.py",
        "bench/suites/race_m72_solo_zero.py",
        "bench/train_singularity_1b.py",
        "bench/suites/race_m74_vram_virtualize.py",
        "crates/strata-cli/tests/m49_qwen4_core_kernels.rs",
        "crates/strata-cli/tests/m50_w4a16_sampler_hetero.rs",
        "crates/strata-cli/tests/m51_dflash2_spec_megakernel.rs",
        "crates/strata-cli/tests/m52_loader_pack_serve.rs",
        "crates/strata-cli/tests/m68_bitplane_self_spec.rs",
        "crates/strata-cli/tests/m69_layerpipe_hotcold_nvme.rs",
        "crates/strata-cli/tests/m70_cross_spec_and_draft_fit.rs",
        "crates/strata-cli/tests/m71_fwht_tiered_kv.rs",
        "crates/strata-cli/tests/m75_singularity_crucible.rs",
    ]
    missing = [r for r in required if not (ROOT / r).is_file()]
    if missing:
        print(f"FAIL: bench_qwen4_cloud --local-check missing: {missing}", flush=True)
        return 1

    # Verify all 4 target cloud hardware residency tiers
    p_rtx = select_qwen4_residency("RTX 2070 SUPER", "sm_75", 8.0)
    p_l4 = select_qwen4_residency("NVIDIA L4", "sm_89", 24.0)
    p_5090 = select_qwen4_residency("RTX 5090", "sm_100a", 32.0)
    p_h100 = select_qwen4_residency("NVIDIA H100", "sm_90a", 80.0)
    assert p_rtx.residency_mode == "hetero-8gb-zero-swap-lru-avx2-engram"
    assert p_l4.residency_mode == "full-vram-24gb-l4-l2persist-w4w5-dflash2" and p_l4.use_l2_persist and p_l4.use_native_fp8
    assert p_5090.residency_mode == "full-vram-32gb-w4w5-dflash2" and p_5090.use_pdl
    assert p_h100.residency_mode == "full-vram-80gb-bf16-w4w5-pdl" and p_h100.use_pdl

    plan = build_qwen4_plan(p_l4, python_exe, suite=suite)
    min_steps = 18 if suite == "singularity" else 12
    assert len(plan) >= min_steps, f"expected >= {min_steps} steps for suite={suite}, got {len(plan)}"
    md = render_qwen4_report(p_l4, [{"id": s["id"], "desc": s["desc"], "status": "DRY_RUN", "elapsed_s": 0.0} for s in plan])
    assert "# Strata 9.0 — Qwen4-35B-A3B Cloud Benchmark Report" in md
    print(
        f"OK: bench_qwen4_cloud --local-check verified (suite={suite}, {len(required)} assets, 4 GPU residency tiers [8GB/L4-24GB/5090-32GB/H100-80GB], {len(plan)} steps)",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strata v1.1.0 Turnkey Cloud Qwen4-35B-A3B & Singularity Runner")
    ap.add_argument("--dry-run", action="store_true", help="Print detected GPU profile & plan as JSON")
    ap.add_argument("--local-check", action="store_true", help="Validate all scripts, residency tiers & renderer locally")
    ap.add_argument("--suite", default="default", choices=["default", "singularity"], help="Benchmark suite (default or singularity)")
    ap.add_argument("--model", type=str, default=None, help="Optional real HuggingFace/GGUF checkpoint to pack")
    ap.add_argument("--dflash2", type=str, default=None, help="Optional real RadixArk DFlash 2 checkpoint")
    ap.add_argument("--skip-build", action="store_true", help="Skip cargo build --release")
    ap.add_argument("--tp", type=int, default=1, help="Tensor-parallel world size (1..8)")
    ap.add_argument("--python", type=str, default=None, help="Python executable containing PyTorch")
    args = ap.parse_args(argv)

    venv_py = ROOT / ".venv-torch" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python_exe = args.python or (str(venv_py) if venv_py.is_file() else sys.executable)

    if args.local_check:
        rc = run_local_check(python_exe, suite=args.suite)
        if rc != 0 or not args.dry_run:
            return rc

    prof = probe_qwen4_env(python_exe)
    plan = build_qwen4_plan(
        prof,
        python_exe,
        model_path=args.model,
        dflash2_path=args.dflash2,
        skip_build=args.skip_build,
        suite=args.suite,
    )

    if args.dry_run:
        print(json.dumps({"mode": "dry-run", "profile": asdict(prof), "steps": plan}, indent=2), flush=True)
        return 0

    logs: list[dict[str, Any]] = []
    for step in plan:
        print(f"\n==> [{step['id']}] {step['desc']}", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(step["cmd"], cwd=ROOT)
        dt = time.perf_counter() - t0
        status = "OK" if proc.returncode == 0 else f"FAIL({proc.returncode})"
        logs.append({"id": step["id"], "desc": step["desc"], "status": status, "elapsed_s": round(dt, 3)})
        if proc.returncode != 0:
            break

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"profile": asdict(prof), "steps": logs}, indent=2), encoding="utf-8")
    OUT_MD.write_text(render_qwen4_report(prof, logs), encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_MD}", flush=True)
    return 0 if all(x["status"] == "OK" for x in logs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
