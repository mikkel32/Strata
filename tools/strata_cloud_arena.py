#!/usr/bin/env python3
"""Milestone 66 / 76 / 88 — Unified Cloud GPU & Apple Silicon Metal 4 Arena Runner (`tools/strata_cloud_arena.py`).

Single turnkey multi-hardware arena driver for Strata v2.0.0 (Project GENESIS):
  - Auto-detects hardware profile (NVIDIA RTX 2070 SUPER / L4 / A100 / H100 / B200 / RTX 5090
    or Apple Silicon M4/M5/M6 macOS Metal 4 or CPU-only cross-compile host).
  - Runs `strata doctor --json` verifying all 4 compiler backends (PTX, Metal 4, SPIR-V 1.6,
    Multi-Core SIMD CPU) and 6-arch zero-spill ELF64 CUBIN assembly.
  - `--suite genesis`:
      * Builds `strata_torch-2.0.0` wheel for the cloud OS/arch, runs M88 4-backend GENESIS export,
        M78-M79 `strata invent` optimizer/mixer arenas, M80-M82 LUT-VQ & Procedural Iso-Byte Alchemy
        + 21.9B-equiv Native Brain, M83-M86 Living Weights SRAM TTT & Meta-Invention, and M87
        `GENESIS-1` 5-Axis Boss Fight across L4 / A100 / H100 / B200 / RTX 5090!
  - `--suite singularity`:
      * NVIDIA L4 (24 GB, `sm_89`): Builds `strata_torch-2.0.0-py3-none-manylinux_2_17_x86_64.whl`,
        runs M45-M75 arena (48 MiB L2 persistence + 242 TF/s block-scaled FP8 + M46 FA4 & ConvNeXt-V2),
        proves 7B-14B parameter training on a SINGLE 24 GB L4 via `Strata-SoloZeRO` + Reversible AD
        + Async CPU Optimizer, and runs `BitPlane` + `LayerPipe` oversized 70B inference on a single L4!
      * NVIDIA A100/H100/B200/RTX 5090: Runs real `Qwen/Qwen4-35B-A3B` + `BitPlane`/`DFlash 2` +
        `FWHT-KV` + `strata draft-fit` chasing 500-1,000+ TPS head-to-head against vLLM & `llama.cpp`!
      * Apple Silicon macOS: Runs `tools/bench_macos_metal4.py` (`xcrun -sdk macosx metal` -> `.metallib`).
  - Supports `--local-check --dry-run` for deterministic CI/gate verification on every OS!

Usage:
  python tools/strata_cloud_arena.py --suite genesis --local-check --dry-run
  python tools/strata_cloud_arena.py --suite singularity --local-check --dry-run
  python tools/strata_cloud_arena.py --profile h100 --suite genesis
  python tools/strata_cloud_arena.py --profile m6-metal4
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

PROFILES: dict[str, dict[str, str | int]] = {
    "rtx2070s": {
        "arch": "sm_75",
        "backend": "cuda",
        "vram_gib": 8,
        "notes": "Local Turing reference silicon (40 SMs, 377 GB/s GDDR6, 32 TF/s FP16 TC)",
    },
    "l4": {
        "arch": "sm_89",
        "backend": "cuda",
        "vram_gib": 24,
        "notes": "Ada Lovelace cloud silicon (48 MiB L2 @ 3,572 GB/s, 242 TF/s native FP8)",
    },
    "a100": {
        "arch": "sm_80",
        "backend": "cuda",
        "vram_gib": 80,
        "notes": "Ampere SXM4 (cp.async + bf16 mma.sync.m16n8k16, 2,039 GB/s HBM2e)",
    },
    "h100": {
        "arch": "sm_90a",
        "backend": "cuda",
        "vram_gib": 80,
        "notes": "Hopper SXM5 (wgmma + TMA + PDL + NVLink 4.0 900 GB/s)",
    },
    "b200": {
        "arch": "sm_100a",
        "backend": "cuda",
        "vram_gib": 192,
        "notes": "Blackwell (tcgen05.mma + TMEM + mxf4/nvf4 + 8 TB/s HBM3e)",
    },
    "rtx5090": {
        "arch": "sm_100a",
        "backend": "cuda",
        "vram_gib": 32,
        "notes": "Blackwell consumer flagship (GDDR7 1,792 GB/s, native FP4/FP8)",
    },
    "m6-metal4": {
        "arch": "m6-metal4",
        "backend": "metal4",
        "vram_gib": 32,
        "notes": "Apple Silicon M6 Unified Memory (MSL 4.0 Neural Accelerators + MTL4CommandBuffer)",
    },
}


def find_strata_bin() -> pathlib.Path:
    exe = "strata.exe" if sys.platform == "win32" else "strata"
    cands = [ROOT / "target" / "release" / exe, ROOT / "target" / "debug" / exe]
    existing = [p for p in cands if p.is_file()]
    if not existing:
        raise FileNotFoundError("built `strata` binary not found in target/release or target/debug")
    existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return existing[0]


def detect_profile() -> str:
    if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return "m6-metal4"
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0).lower()
            if "b200" in name or "b100" in name:
                return "b200"
            if "5090" in name:
                return "rtx5090"
            if "h100" in name or "h200" in name:
                return "h100"
            if "a100" in name:
                return "a100"
            if "l4" in name:
                return "l4"
            return "rtx2070s"
    except Exception:
        pass
    return "rtx2070s"


def build_execution_plan(
    profile: str, tp: int, strata_bin: pathlib.Path, suite: str = "all"
) -> list[dict[str, object]]:
    spec = PROFILES[profile]
    plan: list[dict[str, object]] = [
        {
            "stage": "doctor",
            "cmd": [str(strata_bin), "doctor", "--json"],
            "description": "Verify Language 2.0 frontend, all 4 backends & live 6-arch zero-spill CUBINs",
        },
        {
            "stage": "universal_compile_metal4",
            "cmd": [str(strata_bin), "compile", "examples/matmul.str", "--target", "m6-metal4"],
            "description": "Compile TensorIR -> verified Apple Metal 4 MSL",
        },
        {
            "stage": "universal_compile_spirv",
            "cmd": [str(strata_bin), "compile", "examples/matmul.str", "--target", "spirv-coopmat"],
            "description": "Compile TensorIR -> verified Khronos binary SPIR-V 1.6 CooperativeMatrixKHR",
        },
    ]
    if spec["backend"] == "metal4":
        plan.append(
            {
                "stage": "macos_metal4_arena",
                "cmd": [sys.executable, "tools/bench_macos_metal4.py"],
                "description": "Compile 13-kernel Metal 4 runtime via xcrun metal -> .metallib and benchmark",
            }
        )
        return plan

    if suite in ("all", "wheel", "l4", "singularity", "genesis"):
        plan.append(
            {
                "stage": "package_release_wheel",
                "cmd": [sys.executable, "tools/package_release.py"],
                "description": "Build v2.0.0 release binaries & PEP 427 strata_torch-2.0.0 wheel for this OS/arch",
            }
        )
    if suite in ("all", "genesis"):
        plan.extend(
            [
                {
                    "stage": "m88_genesis_4backend_export",
                    "cmd": [
                        "cargo",
                        "test",
                        "--release",
                        "-p",
                        "strata-cli",
                        "--test",
                        "m88_genesis_4backend_export",
                        "--",
                        "--nocapture",
                    ],
                    "description": "Verify M88 4-backend GENESIS export (CUDA PTX 6-arch, Metal 4, SPIR-V 1.6, CPU Oracle)",
                },
                {
                    "stage": "m78_m79_strata_invent",
                    "cmd": [sys.executable, "bench/invent_optimizer_arena.py", "--gate"],
                    "description": "Verify Pillar 1 autonomously invented 1-state optimizer & mixer on cloud silicon",
                },
                {
                    "stage": "m80_m82_post_weight_alchemy",
                    "cmd": [sys.executable, "bench/m82_isobyte_alchemy_crucible.py", "--gate"],
                    "description": "Verify Pillar 2 sub-1-bit LUT-VQ + Procedural Iso-Byte Alchemy & 21.9B-equiv Native Brain",
                },
                {
                    "stage": "m83_m86_living_weights",
                    "cmd": [sys.executable, "bench/m85_living_weights_crucible.py", "--gate"],
                    "description": "Verify Pillar 3 SRAM Living Weights (8K ciphers, unseen Rust Q1->Q4, 128K Muon recall)",
                },
                {
                    "stage": "m87_genesis1_boss_fight",
                    "cmd": [sys.executable, "bench/m87_genesis1_boss_fight.py"],
                    "description": "Run M87 GENESIS-1 Unified Post-Transformer 5-Axis Boss Fight on cloud silicon",
                },
            ]
        )
    if suite in ("all", "l4", "singularity") and profile in ("l4", "a100", "h100", "b200", "rtx5090"):
        plan.extend(
            [
                {
                    "stage": "m45_l2_fp8_sm89",
                    "cmd": [sys.executable, "bench/suites/race_m45_fp8_l2.py"],
                    "description": "Live native block-scaled FP8 m16n8k32 & 48 MiB L2 persistence arena",
                },
                {
                    "stage": "m46_dense_fa4_convnext",
                    "cmd": [sys.executable, "bench/suites/race_m46_fa4_convnext.py"],
                    "description": "Live M46 Dense FA4 & ConvNeXt-V2 vs cuBLAS / torch.compile / Triton",
                },
                {
                    "stage": "m64_torch_compile_backend",
                    "cmd": [sys.executable, "bench/suites/race_m64_torch_compile_backend.py"],
                    "description": "Live torch.compile(model, backend='strata') vs Linux Inductor/Triton",
                },
            ]
        )
    if suite in ("all", "singularity"):
        if profile == "l4":
            plan.extend(
                [
                    {
                        "stage": "l4_24gb_solo_zero_7b_14b_train",
                        "cmd": [sys.executable, "bench/suites/race_m72_solo_zero.py"],
                        "description": "Single 24 GB L4 7B-14B training via Strata-SoloZeRO + Reversible AD + Async CPU Optim",
                    },
                    {
                        "stage": "l4_24gb_bittune_7b_14b_dora",
                        "cmd": [sys.executable, "bench/train_singularity_1b.py"],
                        "description": "Single 24 GB L4 BitTune DoRA + 1.5B-7B BasisMoE/DeltaNet real-data training",
                    },
                    {
                        "stage": "l4_24gb_bitplane_layerpipe_70b_infer",
                        "cmd": [
                            "cargo",
                            "test",
                            "--release",
                            "-p",
                            "strata-cli",
                            "--test",
                            "m69_layerpipe_hotcold_nvme",
                            "--",
                            "--test-threads=1",
                        ],
                        "description": "Single 24 GB L4 BitPlane + LayerPipe oversized 70B compressed DMA + AVX2 inference",
                    },
                ]
            )
        plan.extend(
            [
                {
                    "stage": "m74_oversized_vram_virtualize",
                    "cmd": [sys.executable, "bench/suites/race_m74_vram_virtualize.py"],
                    "description": "One-line oversized torch.compile(backend='strata', options={'vram_budget_mb': ...})",
                },
                {
                    "stage": "singularity_crucible_v11",
                    "cmd": [sys.executable, "bench/singularity_crucible_v11.py"],
                    "description": "Run all 5 Strata v2.0.0 / v1.1.0 Project SINGULARITY live pillars (S1-S5, aliased_bytes == 0)",
                },
            ]
        )
    if suite in ("all", "crucible", "l4"):
        plan.append(
            {
                "stage": "universal_crucible_v1",
                "cmd": [sys.executable, "bench/universal_crucible_v1.py"],
                "description": "Run all 6 Strata Universal Singularity Crucible live pillars",
            }
        )
    if suite in ("all", "qwen4", "l4", "singularity"):
        qwen4_cmd = [sys.executable, "tools/bench_qwen4_cloud.py", "--tp", str(tp)]
        if suite in ("all", "singularity"):
            qwen4_cmd.extend(["--suite", "singularity"])
        plan.append(
            {
                "stage": "qwen4_cloud_arena",
                "cmd": qwen4_cmd,
                "description": f"Run Qwen4-35B-A3B + BitPlane/DFlash2/FWHT-KV/draft-fit cloud arena on {profile} (TP={tp})",
            }
        )
    return plan


def main() -> int:
    ap = argparse.ArgumentParser(description="Strata v2.0.0 Project GENESIS Cloud & Metal 4 Arena Runner")
    ap.add_argument(
        "--profile",
        "--gpu",
        dest="profile",
        default="auto",
        choices=["auto", *PROFILES.keys()],
        help="Target hardware profile (alias: --gpu)",
    )
    ap.add_argument(
        "--suite",
        default="all",
        choices=["all", "genesis", "singularity", "crucible", "qwen4", "l4", "wheel"],
        help="Benchmark suite selection",
    )
    ap.add_argument("--tp", type=int, default=1, help="Tensor-parallel world size for multi-GPU cloud runs")
    ap.add_argument("--local-check", action="store_true", help="Run live `strata doctor` + sub-runner dry checks")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved execution plan without heavy cloud benchmarks")
    args = ap.parse_args()

    profile = detect_profile() if args.profile == "auto" else args.profile
    spec = PROFILES[profile]
    strata_bin = find_strata_bin()
    plan = build_execution_plan(profile, max(1, args.tp), strata_bin, suite=args.suite)

    print(f"=== Strata v2.0.0 Project GENESIS Unified Cloud & Metal 4 Arena ===")
    print(f"  Host OS        : {platform.system()} {platform.machine()}")
    print(f"  Profile        : {profile} ({spec['arch']}, {spec['vram_gib']} GiB) — {spec['notes']}")
    print(f"  Suite          : {args.suite}")
    print(f"  Strata Binary  : {strata_bin}")
    print(f"  Planned Stages : {len(plan)}")
    for idx, step in enumerate(plan, start=1):
        print(f"    [{idx}/{len(plan)}] {step['stage']}: {' '.join(step['cmd'])}")  # type: ignore[arg-type]

    if args.local_check:
        # Execute live `strata doctor --json` AND verify all companion runners + L4/H100 singularity plans!
        doc = subprocess.run(
            [str(strata_bin), "doctor", "--json"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        doc_data = json.loads(doc.stdout.strip().splitlines()[-1])
        assert doc_data["ok"] is True, f"strata doctor failed: {doc_data}"
        assert all(doc_data["backends"].values()), f"backend unhealthy: {doc_data}"

        l4_plan = build_execution_plan("l4", 1, strata_bin, suite="singularity")
        h100_plan = build_execution_plan("h100", 8, strata_bin, suite="singularity")
        gen_plan = build_execution_plan("h100", 1, strata_bin, suite="genesis")
        l4_stages = {str(s["stage"]) for s in l4_plan}
        h100_stages = {str(s["stage"]) for s in h100_plan}
        gen_stages = {str(s["stage"]) for s in gen_plan}
        assert "l4_24gb_solo_zero_7b_14b_train" in l4_stages
        assert "l4_24gb_bitplane_layerpipe_70b_infer" in l4_stages
        assert "singularity_crucible_v11" in l4_stages and "singularity_crucible_v11" in h100_stages
        assert "m87_genesis1_boss_fight" in gen_stages and "m88_genesis_4backend_export" in gen_stages
        assert (ROOT / "bench" / "singularity_crucible_v11.py").is_file()
        assert (ROOT / "bench" / "m87_genesis1_boss_fight.py").is_file()

        for sub in (
            [sys.executable, "tools/bench_qwen4_cloud.py", "--suite", "singularity", "--local-check", "--dry-run"],
            [sys.executable, "tools/bench_macos_metal4.py", "--local-check", "--dry-run"],
        ):
            proc = subprocess.run(sub, cwd=ROOT, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"FAIL: companion runner {' '.join(sub)}:\n{proc.stdout}\n{proc.stderr}", flush=True)
                return 1
        print(
            f"  [OK] strata doctor: 4/4 backends healthy | "
            f"GPU={doc_data['gpu']['name']} ({doc_data['gpu']['cubin_zero_spill_arches']}/6 0-spill CUBIN arches)"
        )
        print(
            f"  [OK] Singularity cloud plans verified (L4 24GB: {len(l4_plan)} stages | H100 80GB: {len(h100_plan)} stages)!"
        )
        print("  [OK] Companion runners (bench_qwen4_cloud.py --suite singularity & bench_macos_metal4.py) verified!")

    if args.dry_run:
        print("UNIFIED CLOUD & METAL 4 ARENA DRY-RUN: PASS!")
        return 0

    for step in plan:
        cmd = step["cmd"]
        print(f"\n==> Running stage `{step['stage']}`...", flush=True)
        proc = subprocess.run(cmd, cwd=ROOT)  # type: ignore[arg-type]
        if proc.returncode != 0:
            print(f"FAIL: stage `{step['stage']}` exited with code {proc.returncode}", flush=True)
            return proc.returncode

    print("\nUNIFIED CLOUD & METAL 4 ARENA: ALL STAGES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
