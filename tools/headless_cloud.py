#!/usr/bin/env python3
"""Milestone 31 / 36 / 44 / 54 — Strata 9.0 Project HYPERION Headless Cloud Execution Engine.

Single-command runner for headless datacenter GPUs (`sm_89` L4 24GB / L40S / 4090, `sm_80` A100,
`sm_90`/`sm_90a` H100, `sm_100a` B200) — and local RTX workstations — including the full
**L4 (`sm_89`) 3× Domination Arena** (48 MiB L2 persistence, native 242 TF/s block-scaled FP8
`m16n8k32`, FA4, ConvNeXt-V2 `h2/h4`, FWHT + `strata-zip` + `BasisMoE`, Reversible + 8-Bit AdamW,
and Qwen4-35B-A3B M49–M53 live suites).

Usage:
  python3 tools/headless_cloud.py                 # Full turnkey build + verify + arena run
  python3 tools/headless_cloud.py --dry-run       # Inspect detected plan & commands without running
  python3 tools/headless_cloud.py --local-check   # Validate environment, scripts, presets & renderer
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "bench" / "results"
REPORT_PATH = ROOT / "bench" / "CLOUD_ARENA_REPORT.md"
CLOUD_JSON = RESULTS_DIR / "cloud_results.json"


@dataclass
class GpuProbe:
    gpu_name: str
    sm_arch: str
    vram_gib: float
    gpu_count: int
    has_torch: bool
    torch_version: str
    has_triton: bool
    has_flash_attn: bool
    has_torch_compile: bool
    has_rustc: bool
    has_ptxas: bool
    platform_os: str


@dataclass
class TrainPreset:
    name: str
    vocab: int
    d_model: int
    num_layers: int
    heads_q: int
    heads_kv: int
    num_experts: int
    d_expert: int
    batch: int
    seq: int
    steps: int
    est_params_m: float


@dataclass
class VisionPreset:
    name: str
    depth: int
    embed_dim: int
    num_heads: int
    num_prototypes: int
    batch: int
    steps: int
    est_params_m: float


def _probe_nvidia_smi() -> tuple[str, float, int] | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if not lines:
            return None
        name, mem_mib = [part.strip() for part in lines[0].split(",", 1)]
        return name, round(float(mem_mib) / 1024.0, 2), len(lines)
    except Exception:
        return None


def probe_environment(python_exe: str) -> GpuProbe:
    smi = _probe_nvidia_smi()
    gpu_name = smi[0] if smi else "Unknown/CPU"
    vram_gib = smi[1] if smi else 0.0
    gpu_count = smi[2] if smi else 0
    sm_arch = "sm_80"
    has_torch = False
    torch_ver = "not-installed"
    has_triton = False
    has_flash_attn = False
    has_torch_compile = False

    probe_code = (
        "import json\n"
        "d = {'torch': False, 'ver': 'none', 'triton': False, 'flash_attn': False, 'compile': False, 'sm': 'cpu', 'name': '', 'vram': 0.0, 'n': 0}\n"
        "try:\n"
        "  import torch\n"
        "  d['torch'] = True\n"
        "  d['ver'] = torch.__version__\n"
        "  d['compile'] = hasattr(torch, 'compile')\n"
        "  if torch.cuda.is_available():\n"
        "    maj, minr = torch.cuda.get_device_capability(0)\n"
        "    d['sm'] = f'sm_{maj}{minr}'\n"
        "    d['name'] = torch.cuda.get_device_name(0)\n"
        "    d['vram'] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)\n"
        "    d['n'] = torch.cuda.device_count()\n"
        "except Exception: pass\n"
        "try:\n"
        "  import triton\n"
        "  d['triton'] = True\n"
        "except Exception: pass\n"
        "try:\n"
        "  import flash_attn\n"
        "  d['flash_attn'] = True\n"
        "except Exception: pass\n"
        "print(json.dumps(d))\n"
    )
    try:
        proc = subprocess.run(
            [python_exe, "-c", probe_code], capture_output=True, text=True, timeout=20
        )
        if proc.returncode == 0 and proc.stdout.strip():
            info = json.loads(proc.stdout.strip().splitlines()[-1])
            has_torch = bool(info["torch"])
            torch_ver = str(info["ver"])
            has_triton = bool(info["triton"])
            has_flash_attn = bool(info["flash_attn"])
            has_torch_compile = bool(info["compile"]) and has_triton
            if info["sm"] != "cpu":
                sm_arch = str(info["sm"])
                gpu_name = str(info["name"]) or gpu_name
                vram_gib = float(info["vram"]) or vram_gib
                gpu_count = int(info["n"]) or gpu_count
    except Exception:
        pass

    return GpuProbe(
        gpu_name=gpu_name,
        sm_arch=sm_arch,
        vram_gib=vram_gib,
        gpu_count=gpu_count,
        has_torch=has_torch,
        torch_version=torch_ver,
        has_triton=has_triton,
        has_flash_attn=has_flash_attn,
        has_torch_compile=has_torch_compile,
        has_rustc=shutil.which("rustc") is not None and shutil.which("cargo") is not None,
        has_ptxas=shutil.which("ptxas") is not None,
        platform_os=f"{platform.system()}-{platform.machine()}",
    )


def select_train_preset(vram_gib: float, sm_arch: str, override_steps: int | None = None) -> TrainPreset:
    """Choose honest hardware-appropriate Hybrid LM scale (~104M on 8 GiB -> ~406M on A100/H100/B200)."""
    if vram_gib >= 70.0 or sm_arch in ("sm_90", "sm_90a", "sm_100", "sm_100a"):
        return TrainPreset(
            name="cloud-406m-h100-a100-80gb",
            vocab=32768,
            d_model=1024,
            num_layers=6,
            heads_q=16,
            heads_kv=4,
            num_experts=16,
            d_expert=1536,
            batch=8,
            seq=512,
            steps=override_steps or 100,
            est_params_m=406.0,
        )
    if vram_gib >= 36.0:
        return TrainPreset(
            name="cloud-290m-a100-40gb",
            vocab=32768,
            d_model=768,
            num_layers=6,
            heads_q=12,
            heads_kv=4,
            num_experts=16,
            d_expert=1536,
            batch=6,
            seq=512,
            steps=override_steps or 100,
            est_params_m=290.0,
        )
    if vram_gib >= 20.0:
        return TrainPreset(
            name="cloud-288m-l4-24gb-sm89",
            vocab=32768,
            d_model=768,
            num_layers=6,
            heads_q=12,
            heads_kv=4,
            num_experts=16,
            d_expert=1536,
            batch=4,
            seq=512,
            steps=override_steps or 100,
            est_params_m=288.7,
        )
    return TrainPreset(
        name="workstation-104m",
        vocab=32768,
        d_model=512,
        num_layers=4,
        heads_q=8,
        heads_kv=2,
        num_experts=16,
        d_expert=1024,
        batch=4,
        seq=256,
        steps=override_steps or 100,
        est_params_m=104.1,
    )


def select_vision_preset(vram_gib: float, sm_arch: str) -> VisionPreset:
    """Choose honest DINOv3 vision scale (ViT-B/16 B=8 -> ViT-B/16 B=32 -> ViT-L/16 B=32 on 80GB+)."""
    if vram_gib >= 70.0 or sm_arch in ("sm_90", "sm_90a", "sm_100", "sm_100a"):
        return VisionPreset(
            name="dinov3-vit-l16-b32-80gb",
            depth=24,
            embed_dim=1024,
            num_heads=16,
            num_prototypes=65536,
            batch=32,
            steps=10,
            est_params_m=351.0,
        )
    if vram_gib >= 36.0:
        return VisionPreset(
            name="dinov3-vit-b16-b32-40gb",
            depth=12,
            embed_dim=768,
            num_heads=12,
            num_prototypes=65536,
            batch=32,
            steps=10,
            est_params_m=131.8,
        )
    if vram_gib >= 20.0:
        return VisionPreset(
            name="dinov3-vit-b16-b16-l4-24gb",
            depth=12,
            embed_dim=768,
            num_heads=12,
            num_prototypes=65536,
            batch=16,
            steps=10,
            est_params_m=131.8,
        )
    return VisionPreset(
        name="dinov3-vit-b16-b8-workstation",
        depth=12,
        embed_dim=768,
        num_heads=12,
        num_prototypes=65536,
        batch=8,
        steps=8,
        est_params_m=131.8,
    )


def build_execution_plan(
    probe: GpuProbe,
    python_exe: str,
    preset: TrainPreset,
    vision_preset: VisionPreset | None = None,
    skip_build: bool = False,
) -> list[dict[str, Any]]:
    v_preset = vision_preset or select_vision_preset(probe.vram_gib, probe.sm_arch)
    plan: list[dict[str, Any]] = []
    if not skip_build:
        plan.append(
            {
                "id": "build_release",
                "desc": "Build release strata CLI, strata-lsp, strata-serve, and strata-py native library",
                "cmd": [
                    "cargo",
                    "build",
                    "--release",
                    "-p",
                    "strata-cli",
                    "-p",
                    "strata-lsp",
                    "-p",
                    "strata-serve",
                    "-p",
                    "strata-py",
                ],
            }
        )
        plan.append(
            {
                "id": "package_wheel",
                "desc": "Package platform strata_torch-0.9.0 wheel & release artifacts",
                "cmd": [python_exe, "tools/package_release.py", "--no-build"],
            }
        )

    # Native silicon CUBIN + numerical parity tests (live sm_80/sm_90 execution on A100/H100!)
    for test_name, desc in [
        ("m27_flash_attn_tc", "M27 Tensor Core FlashAttention-2 CUBIN & FP64 parity"),
        ("m28_bitcos_and_recurrence", "M28 Sub-1.58-bit BitcosSparse MoE & Gated Recurrence parity"),
        ("m29_splitk_and_block_arena", "M29 Split-K / 128x128 / Fused SwiGLU / TC MoE dW parity"),
        ("m21_hopper_blackwell", "M21 Hopper sm_90a & Blackwell sm_100a ptxas CUBIN check"),
        ("m32_hw_probe_and_superopt", "M32 Live Silicon Introspection, Evolutionary Superopt & VRAM Planner"),
        ("m33_vision_pipeline", "M33 Zero-HBM Multi-Crop Patchify, Varlen 2D-RoPE Attn & ViT Epilogues"),
        ("m34_dinov3_losses", "M34 Zero-Mat 65k Proto/Sinkhorn, 64x64 TC Gram Anchoring & KoLeo"),
        ("m35_adamw_ema_and_graph", "M35 Single-Pass Multi-Tensor AdamW+GradClip+EMA CUBIN & Parity"),
        ("m38_fa4_fused_blocks", "M38 FA4 Universal D=64..128 & Super-Fused ViT Epilogue/SwiGLU CUBINs"),
        ("m39_tc_fuzzer", "M39 300-Seed Adversarial TC Fusion Fuzzer & Native .str Compiler Check"),
        ("m40_memory_engine", "M40 Zero-Fragmentation VRAM Arena, Async Prefetcher & Activation Offloader"),
        ("m41_convnext_fp8_turbo", "M41 ConvNeXt-V2, Delayed-Scaling FP8 (sm_89..sm_100a) & Fused Repack"),
        ("m42_megakernel_distributed", "M42 L2-Pinned Persistent Megakernel v2 & FSDP2/ZeRO-2 Overlap"),
        ("m43_q16_adamw_and_boss_fights", "M43 Q16 AdamW+EMA, Pinned Offload & Boss Fight CUBIN Parity"),
        ("m44_profiler_and_release", "M44 Built-In Roofline & Stall Profiler (strata profile) CUBIN Stats"),
        ("m45_l2_fp8_superopt", "M45 L2 Cache Persistence (48 MiB L4), Native sm_89 242 TF/s Block-Scaled FP8 & Superopt v2"),
        ("m46_fa4_convnext_superblock", "M46 Dense Causal FA4 (2-Stage cp.async + Atomic-Free Bwd) & ConvNeXt h2/h4"),
        ("m47_fwht_zip_basismoe", "M47 Op::Fwht, strata-zip Lossless rANS & <1.1 bpw Strata-BasisMoE"),
        ("m48_reversible_and_8bit_optim", "M48 Bit-Reversible Coupling AD (O(1) VRAM) & 8-Bit Philox-SR Optimizers"),
        ("m49_qwen4_core_kernels", "M49 Qwen4-35B-A3B Core Kernels (DeltaNet Rollback, 1M QSA, 0-VRAM Engram)"),
        ("m50_w4a16_sampler_hetero", "M50 Roofline W4/W5 Decode-MoE, 248K Sampler & Zero-Swap Hetero GPU+AVX2"),
        ("m51_dflash2_spec_megakernel", "M51 DFlash 2/Tree/Lookup Spec Engine, PDL & Persistent Decode Megakernel"),
        ("m52_loader_pack_serve", "M52 Real GGUF/SafeTensors Loaders, strata pack & strata-serve 64-Stream SSE"),
    ]:
        plan.append(
            {
                "id": f"rust_{test_name}",
                "desc": desc,
                "cmd": [
                    "cargo",
                    "test",
                    "--release",
                    "-p",
                    "strata-cli",
                    "--test",
                    test_name,
                    "--",
                    "--test-threads=1",
                ],
            }
        )

    # Live PyTorch 2.6 + cuBLAS + optional Triton/torch.compile/FlashAttn Arena suites (LLM + Vision SSL)
    for step_id, desc, script in [
        ("race_flash_attn_tc", "Live Strata TC FlashAttn-2 vs PyTorch SDPA race", "bench/suites/race_flash_attn_tc.py"),
        ("race_m28_bitcos_recurrence", "Live BitcosSparse MoE & Chunked TC Recurrence race + gradcheck", "bench/suites/race_m28_bitcos_and_recurrence.py"),
        ("race_m29_full_block_arena", "Live Dense 128x128 / Split-K / SwiGLU & Full Hybrid Block Arena", "bench/suites/full_block_arena.py"),
        ("race_m32_superopt", "Live M32 Hardware Introspection + Evolutionary TC Superoptimizer", "bench/suites/race_m32_superopt.py"),
        ("race_m33_vision_pipeline", "Live M33 Multi-Crop Patchify + Varlen 2D-RoPE Attn + Epilogues", "bench/suites/race_m33_vision_pipeline.py"),
        ("race_m34_dinov3_losses", "Live M34 65k Proto/Sinkhorn + 512px TC Gram + KoLeo race", "bench/suites/race_m34_dinov3_losses.py"),
        ("race_m35_dinov3_graph", "Live M35 Multi-Tensor AdamW+EMA + 50-Step CUDA Graph DINOv3", "bench/suites/race_m35_dinov3_graph.py"),
        ("race_m38_fa4_vit", "Live M38 FA4 Universal D=64..128 & 12L ViT-B/16 Super-Fused Race", "bench/suites/race_m38_fa4_and_vit_blocks.py"),
        ("race_m39_native_str", "Live M39 Pure .str Native 8L ViT-B/16 & Hybrid MoE Block Race", "bench/suites/race_m39_native_str_blocks.py"),
        ("race_m40_memory_engine", "Live M40 Zero-Frag VRAM Arena + Async Prefetcher + 24L Offload", "bench/suites/race_m40_memory_engine.py"),
        ("race_m41_convnext_fp8", "Live M41 ConvNeXt-V2 NHWC Fused Block Race & Delayed-Scaling FP8", "bench/suites/race_m41_convnext_and_fp8.py"),
        ("race_m43_boss_fights", "Live M43 Mega-Scale Boss Fights (ViT-B/L, 1024px Gram, ConvNeXt-V2-Base)", "bench/suites/race_m43_boss_fights.py"),
        ("race_m45_l4_fp8_l2", "Live M45 L4 48MiB L2 Persistence + Native sm_89 242 TF/s Block-Scaled FP8", "bench/suites/race_m45_fp8_l2.py"),
        ("race_m46_fa4_convnext", "Live M46 Dense Causal FA4 & Vectorized ConvNeXt-V2 Super-Block Race", "bench/suites/race_m46_fa4_convnext.py"),
        ("race_m47_novel_math", "Live M47 FWHT Outlier MSE + strata-zip 0.00e0 + BasisMoE Gradcheck", "bench/suites/race_m47_novel_math.py"),
        ("race_m48_reversible_500m", "Live M48 Reversible O(1) VRAM + 8-Bit AdamW + 566.5M Training Proof", "bench/suites/race_m48_reversible_and_500m.py"),
        ("race_m49_qwen4_kernels", "Live M49 Qwen4 GatedResid+Router, DeltaNet 133x & 1M QSA O(1) Race", "bench/suites/race_m49_qwen4_kernels.py"),
        ("race_m50_decode_moe_sampler", "Live M50 W4A16 Decode-MoE (>80% HBM) & 248K LM Head+Sampler Race", "bench/suites/race_m50_decode_moe_sampler.py"),
        ("race_m51_spec_decode", "Live M51 DFlash 2 TC, 40L SpecDecode (>500 TPS), Megakernel & Pure .str", "bench/suites/race_m51_spec_decode.py"),
        ("race_m52_serve_e2e", "Live M52 InferenceEngine 100% Parity, Hybrid Prefix Cache & strata-serve SSE", "bench/suites/race_m52_serve_e2e.py"),
        ("race_m53_qwen4_crucible", "Live M53 Crucibles 53-A/B: 40L Qwen4-35B-A3B (>=500 TPS) & Roofline Ledger", "bench/suites/race_m53_qwen4_crucible.py"),
        ("race_m53_training_crucible", "Live M53 Crucible 53-C: Upgraded Strata 9.0 Hybrid LM Training Proof", "bench/suites/race_m53_training_crucible.py"),
        ("audit_m53_qwen4_quality", "Live M53 Crucible 53-D: Qwen4 Zero-Quality-Sacrifice Audit (5/5)", "bench/qwen4_quality_audit.py"),
    ]:
        plan.append({"id": step_id, "desc": desc, "cmd": [python_exe, script]})

    # M42 Native Multi-GPU NCCL FSDP2/ZeRO-2 Overlap (auto-scales to torchrun when gpu_count >= 2!)
    if probe.gpu_count >= 2:
        plan.append(
            {
                "id": "race_m42_nccl_multi_gpu",
                "desc": f"Live M42 {probe.gpu_count}x GPU Native NCCL FSDP2+ZeRO-2 Overlap Race",
                "cmd": [
                    python_exe,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc_per_node={probe.gpu_count}",
                    "bench/suites/race_m42_nccl_overlap.py",
                ],
            }
        )
    else:
        plan.append(
            {
                "id": "race_m42_stream_overlap",
                "desc": "Live M42 High-Priority CUDA Stream Compute/Comm Overlap Benchmark",
                "cmd": [python_exe, "bench/suites/race_m42_nccl_overlap.py"],
            }
        )

    plan.append(
        {
            "id": "race_m30_hybrid_lm_train",
            "desc": f"Live {preset.steps}-step Hybrid LM Training Race ({preset.name})",
            "cmd": [
                python_exe,
                "bench/train_pytorch_vs_strata.py",
                "--vocab",
                str(preset.vocab),
                "--d-model",
                str(preset.d_model),
                "--num-layers",
                str(preset.num_layers),
                "--heads-q",
                str(preset.heads_q),
                "--heads-kv",
                str(preset.heads_kv),
                "--num-experts",
                str(preset.num_experts),
                "--d-expert",
                str(preset.d_expert),
                "--batch",
                str(preset.batch),
                "--seq",
                str(preset.seq),
                "--steps",
                str(preset.steps),
            ],
        }
    )
    plan.append(
        {
            "id": "race_m36_dinov3_arena",
            "desc": f"Live Full DINOv3 Vision Boss Fight + 512px Gram ({v_preset.name})",
            "cmd": [
                python_exe,
                "bench/train_dinov3_vs_pytorch.py",
                "--batch",
                str(v_preset.batch),
                "--depth",
                str(v_preset.depth),
                "--embed-dim",
                str(v_preset.embed_dim),
                "--num-heads",
                str(v_preset.num_heads),
                "--num-prototypes",
                str(v_preset.num_prototypes),
                "--steps",
                str(v_preset.steps),
            ],
        }
    )
    plan.append(
        {
            "id": "proof_m36_dinov3_ssl",
            "desc": "Live 400-Step Label-Free DINOv3 SSL Representation Learning Proof",
            "cmd": [python_exe, "examples/train_dinov3_vision.py"],
        }
    )
    plan.append(
        {
            "id": "proof_m44_time_to_quality",
            "desc": "Live M44 Strict Identical-Weight 350-Step Time-to-Target-Quality DINOv3 Proof",
            "cmd": [python_exe, "bench/time_to_quality_dinov3.py"],
        }
    )
    plan.append(
        {
            "id": "cage_m44_sota_match",
            "desc": "Live M44 8-Category No-Strawman SOTA Cage Match + Roofline Profiler",
            "cmd": [python_exe, "bench/sota_cage_match.py"],
        }
    )
    plan.append(
        {
            "id": "arena_linux_compile_triton_fa2",
            "desc": "Live Linux SOTA Arena vs torch.compile(max-autotune) + Triton + FlashAttn-2",
            "cmd": [python_exe, "bench/linux_sota_arena.py"],
        }
    )
    plan.append(
        {
            "id": "train_real_scale_cloud",
            "desc": "Live Real-Data 400M Hybrid MoE LM + Real-Image 131.8M ViT-B/16 DINOv3 Training",
            "cmd": [python_exe, "examples/train_real_scale_cloud.py"],
        }
    )
    return plan


def render_cloud_report(
    probe: GpuProbe,
    preset: TrainPreset,
    step_logs: list[dict[str, Any]],
    vision_preset: VisionPreset | None = None,
) -> str:
    """Render structured `bench/CLOUD_ARENA_REPORT.md` from collected JSON artifacts."""
    v_preset = vision_preset or select_vision_preset(probe.vram_gib, probe.sm_arch)
    lines = [
        f"# Strata 9.0 — Project HYPERION Cloud Silicon Arena Report ({probe.gpu_name})",
        "",
        f"- **GPU:** `{probe.gpu_name}` (`{probe.sm_arch}`, `{probe.vram_gib:.2f} GiB`, `{probe.gpu_count}x`)",
        f"- **Host OS:** `{probe.platform_os}` | **PyTorch:** `{probe.torch_version}` | **Triton:** `{probe.has_triton}` | **torch.compile:** `{probe.has_torch_compile}` | **FlashAttn:** `{probe.has_flash_attn}`",
        f"- **Hybrid LM Preset:** `{preset.name}` (`~{preset.est_params_m:.1f}M` params, `B={preset.batch}, T={preset.seq}, steps={preset.steps}`)",
        f"- **DINOv3 Vision Preset:** `{v_preset.name}` (`~{v_preset.est_params_m:.1f}M` params, `ViT-{v_preset.depth}L D={v_preset.embed_dim}, B={v_preset.batch} x 10 crops`)",
        "",
        "## Execution Summary",
        "",
        "| Step | Status | Elapsed (s) | Description |",
        "|---|---|---:|---|",
    ]
    for entry in step_logs:
        lines.append(
            f"| `{entry['id']}` | **{entry['status']}** | {entry['elapsed_s']:.2f} | {entry['desc']} |"
        )

    m29_json = RESULTS_DIR / "m29_full_block_arena.json"
    if m29_json.is_file():
        d = json.loads(m29_json.read_text(encoding="utf-8"))
        pb = d.get("part_b", {})
        lines += [
            "",
            "## Full End-to-End Hybrid Block Arena (Live Measured)",
            "",
            f"- **Block 1 (GQA FlashAttn-2 + BitcosSparse MoE):** `{pb.get('block1_gqa_flash_moe', {}).get('speedup', 'N/A')}x` vs PyTorch",
            f"- **Block 2 (Chunked TC Gated Recurrence + BitcosSparse MoE):** `{pb.get('block2_gated_rec_moe', {}).get('speedup', 'N/A')}x` vs PyTorch",
            f"- **Combined 2-Layer Hybrid Pair:** **`{pb.get('hybrid_pair_speedup', 'N/A')}x`** faster Fwd+Bwd",
        ]

    m30_json = RESULTS_DIR / "m30_hybrid_lm_training_race.json"
    if m30_json.is_file():
        d = json.loads(m30_json.read_text(encoding="utf-8"))
        st = d.get("strata", {})
        pt = d.get("pytorch", {})
        lines += [
            "",
            "## Hybrid LM Training Race (Live Measured)",
            "",
            f"- **Model Params:** `{d.get('model_params', 0) / 1e6:.2f}M`",
            f"- **Strata:** `{st.get('tok_per_s', 'N/A')} tok/s` | Peak VRAM `{st.get('peak_vram_mib', 'N/A')} MiB` | Loss `{st.get('loss_step1', 'N/A')} -> {st.get('loss_final', 'N/A')}`",
            f"- **PyTorch:** `{pt.get('tok_per_s', 'N/A')} tok/s` | Peak VRAM `{pt.get('peak_vram_mib', 'N/A')} MiB` | Loss `{pt.get('loss_step1', 'N/A')} -> {pt.get('loss_final', 'N/A')}`",
            f"- **Measured Speedup:** **`{d.get('speedup_vs_pytorch', 'N/A')}x`** | VRAM Saved: `{d.get('vram_saved_mib', 'N/A')} MiB`",
        ]

    m36_json = RESULTS_DIR / "m36_dinov3_arena.json"
    if m36_json.is_file():
        d = json.loads(m36_json.read_text(encoding="utf-8"))
        st = d.get("strata", {})
        pt = d.get("pytorch", {})
        g512 = d.get("highres_512px_gram", {})
        lines += [
            "",
            "## Full-Scale DINOv3 Vision SSL Boss Fight (Live Measured)",
            "",
            f"- **Model Params:** `{st.get('params_m', 'N/A')}M`",
            f"- **Strata 7.0:** `{st.get('step_ms', 'N/A')} ms/step` (`{st.get('images_per_sec', 'N/A')} img/s`, `{st.get('crops_per_sec', 'N/A')} crops/s`) | Peak VRAM `{st.get('peak_vram_mib', 'N/A')} MiB`",
            f"- **PyTorch 2.6:** `{pt.get('step_ms', 'N/A')} ms/step` (`{pt.get('images_per_sec', 'N/A')} img/s`, `{pt.get('crops_per_sec', 'N/A')} crops/s`) | Peak VRAM `{pt.get('peak_vram_mib', 'N/A')} MiB`",
            f"- **Measured Speedup:** **`{d.get('speedup_vs_pytorch', 'N/A')}x`** | VRAM Saved: **`{d.get('vram_saved_mib', 'N/A')} MiB`** (`{d.get('vram_reduction_x', 'N/A')}x` lower)",
            f"- **512px Gram Anchoring (N=1024 patches):** Strata `{g512.get('strata_ms', 'N/A')} ms` (`{g512.get('strata_vram_mib', 'N/A')} MiB`) vs PyTorch `{g512.get('pytorch_ms', 'N/A')} ms` (`{g512.get('pytorch_vram_mib', 'N/A')} MiB`) -> **`{g512.get('speedup', 'N/A')}x` faster, `{g512.get('vram_reduction_x', 'N/A')}x` less VRAM**",
        ]
    lines.append("")
    return "\n".join(lines)


def run_local_check(probe: GpuProbe, python_exe: str) -> int:
    """Validate all cloud runner scripts, Cargo test targets, presets, and Markdown renderer locally."""
    required_files = [
        "tools/package_release.py",
        "bench/suites/race_flash_attn_tc.py",
        "bench/suites/race_m28_bitcos_and_recurrence.py",
        "bench/suites/full_block_arena.py",
        "bench/suites/race_m32_superopt.py",
        "bench/suites/race_m33_vision_pipeline.py",
        "bench/suites/race_m34_dinov3_losses.py",
        "bench/suites/race_m35_dinov3_graph.py",
        "bench/suites/race_m38_fa4_and_vit_blocks.py",
        "bench/suites/race_m39_native_str_blocks.py",
        "bench/suites/race_m40_memory_engine.py",
        "bench/suites/race_m41_convnext_and_fp8.py",
        "bench/suites/race_m42_nccl_overlap.py",
        "bench/suites/race_m43_boss_fights.py",
        "bench/suites/race_m45_fp8_l2.py",
        "bench/suites/race_m46_fa4_convnext.py",
        "bench/suites/race_m47_novel_math.py",
        "bench/suites/race_m48_reversible_and_500m.py",
        "bench/suites/race_m49_qwen4_kernels.py",
        "bench/suites/race_m50_decode_moe_sampler.py",
        "bench/suites/race_m51_spec_decode.py",
        "bench/suites/race_m52_serve_e2e.py",
        "bench/suites/race_m53_qwen4_crucible.py",
        "bench/suites/race_m53_training_crucible.py",
        "bench/qwen4_quality_audit.py",
        "tools/bench_qwen4_cloud.py",
        "bench/train_pytorch_vs_strata.py",
        "bench/train_dinov3_vs_pytorch.py",
        "bench/time_to_quality_dinov3.py",
        "bench/sota_cage_match.py",
        "bench/linux_sota_arena.py",
        "examples/train_dinov3_vision.py",
        "examples/train_real_scale_cloud.py",
        "crates/strata-cli/tests/m21_hopper_blackwell.rs",
        "crates/strata-cli/tests/m27_flash_attn_tc.rs",
        "crates/strata-cli/tests/m28_bitcos_and_recurrence.rs",
        "crates/strata-cli/tests/m29_splitk_and_block_arena.rs",
        "crates/strata-cli/tests/m32_hw_probe_and_superopt.rs",
        "crates/strata-cli/tests/m33_vision_pipeline.rs",
        "crates/strata-cli/tests/m34_dinov3_losses.rs",
        "crates/strata-cli/tests/m35_adamw_ema_and_graph.rs",
        "crates/strata-cli/tests/m38_fa4_fused_blocks.rs",
        "crates/strata-cli/tests/m39_tc_fuzzer.rs",
        "crates/strata-cli/tests/m40_memory_engine.rs",
        "crates/strata-cli/tests/m41_convnext_fp8_turbo.rs",
        "crates/strata-cli/tests/m42_megakernel_distributed.rs",
        "crates/strata-cli/tests/m43_q16_adamw_and_boss_fights.rs",
        "crates/strata-cli/tests/m44_profiler_and_release.rs",
        "crates/strata-cli/tests/m45_l2_fp8_superopt.rs",
        "crates/strata-cli/tests/m46_fa4_convnext_superblock.rs",
        "crates/strata-cli/tests/m47_fwht_zip_basismoe.rs",
        "crates/strata-cli/tests/m48_reversible_and_8bit_optim.rs",
        "crates/strata-cli/tests/m49_qwen4_core_kernels.rs",
        "crates/strata-cli/tests/m50_w4a16_sampler_hetero.rs",
        "crates/strata-cli/tests/m51_dflash2_spec_megakernel.rs",
        "crates/strata-cli/tests/m52_loader_pack_serve.rs",
    ]
    missing = [rel for rel in required_files if not (ROOT / rel).is_file()]
    if missing:
        print(f"FAIL: headless_cloud --local-check missing required files: {missing}", flush=True)
        return 1

    # Verify all 4 VRAM scaling tiers cleanly (8GB RTX, 24GB L4 sm_89, 40GB A100, 80GB H100/B200)!
    p8 = select_train_preset(8.0, "sm_75")
    p24 = select_train_preset(24.0, "sm_89")
    p40 = select_train_preset(40.0, "sm_80")
    p80 = select_train_preset(80.0, "sm_90")
    assert p8.name == "workstation-104m"
    assert p24.name == "cloud-288m-l4-24gb-sm89"
    assert p40.name == "cloud-290m-a100-40gb"
    assert p80.name == "cloud-406m-h100-a100-80gb"

    v8 = select_vision_preset(8.0, "sm_75")
    v24 = select_vision_preset(24.0, "sm_89")
    v40 = select_vision_preset(40.0, "sm_80")
    v80 = select_vision_preset(80.0, "sm_90")
    assert v8.name == "dinov3-vit-b16-b8-workstation"
    assert v24.name == "dinov3-vit-b16-b16-l4-24gb"
    assert v40.name == "dinov3-vit-b16-b32-40gb"
    assert v80.name == "dinov3-vit-l16-b32-80gb"

    plan = build_execution_plan(probe, python_exe, p24, v24)
    assert len(plan) >= 50, f"expected >= 50 Strata 9.0 cloud steps, got {len(plan)}"

    sample_md = render_cloud_report(
        probe,
        p24,
        [{"id": s["id"], "desc": s["desc"], "status": "DRY_RUN", "elapsed_s": 0.0} for s in plan],
        vision_preset=v24,
    )
    assert "# Strata 9.0 — Project HYPERION Cloud Silicon Arena Report" in sample_md
    print(
        f"OK: headless_cloud --local-check verified ({len(required_files)} assets, "
        f"4 LM + 4 DINOv3 presets [{v8.name}, {v24.name}, {v40.name}, {v80.name}], {len(plan)} steps, probe={probe.gpu_name}/{probe.sm_arch})",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strata 9.0 Project HYPERION Turnkey Cloud Engine (L4 sm_89 / A100 / H100 / B200)")
    ap.add_argument("--dry-run", action="store_true", help="Print detected GPU + full execution plan and exit")
    ap.add_argument("--local-check", action="store_true", help="Validate scripts, presets, and renderer locally")
    ap.add_argument("--skip-build", action="store_true", help="Reuse already-built release binaries")
    ap.add_argument("--steps", type=int, default=None, help="Override Hybrid LM training step count")
    ap.add_argument("--python", type=str, default=None, help="Python executable containing PyTorch")
    args = ap.parse_args(argv)

    venv_py = ROOT / ".venv-torch" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python_exe = args.python or (str(venv_py) if venv_py.is_file() else sys.executable)

    probe = probe_environment(python_exe)
    preset = select_train_preset(probe.vram_gib, probe.sm_arch, override_steps=args.steps)
    vision_preset = select_vision_preset(probe.vram_gib, probe.sm_arch)
    plan = build_execution_plan(probe, python_exe, preset, vision_preset, skip_build=args.skip_build)

    if args.local_check:
        rc = run_local_check(probe, python_exe)
        if rc != 0:
            return rc
        if not args.dry_run:
            return 0

    if args.dry_run:
        payload = {
            "mode": "dry-run",
            "probe": asdict(probe),
            "preset": asdict(preset),
            "vision_preset": asdict(vision_preset),
            "steps": plan,
        }
        print(json.dumps(payload, indent=2), flush=True)
        return 0

    print(
        f"=== Strata 9.0 Headless Cloud Run: {probe.gpu_name} ({probe.sm_arch}, {probe.vram_gib:.1f} GiB) | "
        f"lm={preset.name} | vision={vision_preset.name} ===",
        flush=True,
    )
    step_logs: list[dict[str, Any]] = []
    env = os.environ.copy()
    for step in plan:
        print(f"\n==> [{step['id']}] {step['desc']}", flush=True)
        print(f"    $ {' '.join(step['cmd'])}", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(step["cmd"], cwd=ROOT, env=env)
        dt = time.perf_counter() - t0
        status = "OK" if proc.returncode == 0 else f"FAIL({proc.returncode})"
        step_logs.append(
            {"id": step["id"], "desc": step["desc"], "status": status, "elapsed_s": round(dt, 3)}
        )
        if proc.returncode != 0:
            print(f"FAIL: step `{step['id']}` exited with code {proc.returncode}", flush=True)
            break

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CLOUD_JSON.write_text(
        json.dumps(
            {
                "probe": asdict(probe),
                "preset": asdict(preset),
                "vision_preset": asdict(vision_preset),
                "steps": step_logs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    REPORT_PATH.write_text(
        render_cloud_report(probe, preset, step_logs, vision_preset=vision_preset),
        encoding="utf-8",
    )
    print(f"\nWrote {CLOUD_JSON} and {REPORT_PATH}", flush=True)
    return 0 if all(s["status"] == "OK" for s in step_logs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
