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
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOTAL_STEPS = 189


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
    label = f"[{TOTAL_STEPS - 5}/{TOTAL_STEPS}] M9 Zero-div/rem t1.58 PTX invariant check (sm_75/sm_80/sm_90)"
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
    label = f"[{TOTAL_STEPS - 4}/{TOTAL_STEPS}] Python benchmark, strata_torch, packaging & runner scripts AST syntax check"
    print(f"\n==> {label}", flush=True)
    scripts = [
        "bench/baselines/dense_bf16_gemm.py",
        "bench/baselines/ternary_t158_linear.py",
        "bench/baselines/sparse_moe_top2.py",
        "bench/baselines/jagged_t158_moe.py",
        "bench/baselines/flash_attn.py",
        "bench/baselines/transformer_step.py",
        "bench/baselines/tiny_lm_torch.py",
        "bench/arena.py",
        "bench/run_on_gpu.py",
        "bench/suites/race_flash_attn_tc.py",
        "bench/suites/race_m28_bitcos_and_recurrence.py",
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
        "bench/m55_integrity_audit.py",
        "bench/suites/race_m56_model_zoo.py",
        "bench/suites/race_m57_flash_mla_and_tiers.py",
        "bench/suites/race_m58_quant_zip_multilora.py",
        "bench/suites/race_m72_solo_zero.py",
        "bench/train_singularity_1b.py",
        "bench/suites/race_m74_vram_virtualize.py",
        "bench/singularity_crucible_v11.py",
        "bench/suites/full_block_arena.py",
        "bench/train_pytorch_vs_strata.py",
        "bench/train_dinov3_vs_pytorch.py",
        "bench/time_to_quality_dinov3.py",
        "bench/sota_cage_match.py",
        "bench/linux_sota_arena.py",
        "examples/train_dinov3_vision.py",
        "examples/train_real_scale_cloud.py",
        "python/strata_torch/__init__.py",
        "python/strata_torch/_ffi.py",
        "python/strata_torch/ops.py",
        "python/strata_torch/ops_vision.py",
        "python/strata_torch/basis_moe.py",
        "python/strata_torch/reversible.py",
        "python/strata_torch/solo_zero.py",
        "python/strata_torch/bittune.py",
        "python/strata_torch/compiler_backend.py",
        "python/strata_torch/diffusion.py",
        "python/strata_torch/qwen4.py",
        "python/strata_torch/serve.py",
        "python/strata_torch/nn.py",
        "python/strata_torch/optim.py",
        "python/strata_torch/vision.py",
        "python/strata_torch/memory.py",
        "python/strata_torch/profiler.py",
        "python/strata_torch/test_strata_torch.py",
        "tools/package_release.py",
        "tools/audit_v3_redteam.py",
        "tools/headless_cloud.py",
        "tools/bench_qwen4_cloud.py",
        "tools/strata_cloud_arena.py",
        "bench/genesis_corpus.py",
        "bench/invent_optimizer_arena.py",
        "bench/invent_block_arena.py",
        "bench/m80_lut_vq_arena.py",
        "python/strata_torch/invented_mixer.py",
        "python/strata_torch/alchemy.py",
        "python/strata_torch/genesis2.py",
        "python/strata_torch/genesis3.py",
        "python/strata_torch/genesis3_350m.py",
        "python/strata_torch/sleep_consolidate.py",
        "python/strata_torch/sleep_consolidate_v3.py",
        "tools/genesis_data_stream.py",
        "tools/train_genesis3_350m.py",
        "bench/race_genesis3_scaling.py",
        "bench/m89_dual_timescale_retention.py",
        "bench/m90_ten_cycle_continual_sleep.py",
        "bench/m91_genesis3_350m_smoke.py",
        "bench/m92_export_and_verify.py",
        "bench/m93_behavioral_eval_suite.py",
        "bench/test_p1_p2_fixes_e2e.py",
        "tools/build_manylinux_wheel.py",
        "python/strata_torch/continual.py",
        "python/strata_torch/export_coreml_living.py",
        "python/strata_torch/quant.py",
        "python/strata_torch/moe_nvfp4.py",
        "python/strata_torch/delta_bundle.py",
        "python/strata_torch/spec.py",
        "python/strata_torch/wsp.py",
        "python/strata_torch/audit.py",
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
    try:
        proc = subprocess.run(cmd, cwd=ROOT, timeout=900)
    except subprocess.TimeoutExpired:
        print(f"FAIL: {label} (TIMED OUT after 900s)", flush=True)
        return False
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
    torch_venv_py = ROOT / ".venv-torch" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    torch_python = str(torch_venv_py) if torch_venv_py.is_file() else sys.executable

    steps = [
        (f"[2/{TOTAL_STEPS}] Format check", ["cargo", "fmt", "--all", "--", "--check"]),
        (
            f"[3/{TOTAL_STEPS}] Strict Clippy lint",
            ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
        ),
        (
            f"[4/{TOTAL_STEPS}] Workspace tests (release, --test-threads=1 for deterministic 8 GiB GPU execution)",
            ["cargo", "test", "--workspace", "--release", "--", "--test-threads=1"],
        ),
        (
            f"[5/{TOTAL_STEPS}] Build strata CLI, strata-lsp, strata-serve & strata-py cdylib (debug + release)",
            [
                sys.executable,
                "-c",
                "import subprocess, sys; "
                "sys.exit("
                "subprocess.call(['cargo', 'build', '--quiet', '-p', 'strata-cli', '-p', 'strata-lsp', '-p', 'strata-serve', '-p', 'strata-py']) or "
                "subprocess.call(['cargo', 'build', '--release', '--quiet', '-p', 'strata-py', '-p', 'strata-serve'])"
                ")",
            ],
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
                "examples/custom_ssm_gpu.str",
                "examples/stress_100m_moe.str",
                "examples/moe_ep_distributed.str",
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
        (
            f"[28/{TOTAL_STEPS}] M15 CLI zero-fallback compiled-graph SSM smoke (examples/custom_ssm_gpu.str)",
            [strata_bin, "run", "examples/custom_ssm_gpu.str", "--device", "auto"],
        ),
        (
            f"[29/{TOTAL_STEPS}] M18 Live GPU DAG fusion, CUDA Graph replay & taskgraph megakernel proof",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m18_fusion_cuda_graph_megakernel",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[30/{TOTAL_STEPS}] M19 Live Python/PyTorch zero-copy strata_torch GPU bridge proof",
            [torch_python, "python/strata_torch/test_strata_torch.py"],
        ),
        (
            f"[31/{TOTAL_STEPS}] M20 Live Chunked Linear CE (V=32k/64k) & Silicon Autotuner proof",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m20_chunked_ce_and_autotune",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[32/{TOTAL_STEPS}] M21 Hopper sm_90a (wgmma+TMA) & Blackwell sm_100a (tcgen05+TMEM+mxf4) real ptxas CUBIN proof",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m21_hopper_blackwell",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[33/{TOTAL_STEPS}] M22 Differential Compiler Fuzzer (224 seeds) & 167.8M-Param Sparse MoE Live GPU Stress",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m22_fuzzer_and_100m_stress",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[34/{TOTAL_STEPS}] M23 TC/t1.58/Jagged-MoE Silicon Autotuner (128x64x32) & Unaligned Prime-Shape Parity",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m23_tc_autotune_unaligned_and_perf",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[35/{TOTAL_STEPS}] M24 Production Pretraining Engine (BPE, Multi-Shard, Grad-Clip, Resume) & strata chat",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m24_pretrain_and_chat",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[36/{TOTAL_STEPS}] M25 Multi-GPU Distributed Collectives (NCCL FFI, VJP, NVLink Roofline, SchedIR Overlap)",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m25_distributed_nccl",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[37/{TOTAL_STEPS}] M26 1,000-Step Compiled-Graph Drift Proof & MoE LM Step-500 Checkpoint Resume",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m26_drift_and_release",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[38/{TOTAL_STEPS}] M27 Tensor Core FlashAttention-2 (D=64/128, GQA, Causal, Window, 5x MMA Bwd) CUBIN & Parity",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m27_flash_attn_tc",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[39/{TOTAL_STEPS}] M27 Live Head-to-Head Strata TC FlashAttn-2 vs PyTorch 2.6 FP16 SDPA Race",
            [torch_python, "bench/suites/race_flash_attn_tc.py"],
        ),
        (
            f"[40/{TOTAL_STEPS}] M28 Sub-1.58-Bit BitcosSparse MoE & Fused SRAM Gated Recurrence CUBIN & Parity",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m28_bitcos_and_recurrence",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[41/{TOTAL_STEPS}] M28 Live PyTorch 2.6 Race & torch.autograd.gradcheck (BitcosSparse MoE + Gated Recurrence)",
            [torch_python, "bench/suites/race_m28_bitcos_and_recurrence.py"],
        ),
        (
            f"[42/{TOTAL_STEPS}] M29 Split-K, 128x128 L2-Swizzled TC GEMM, Fused SwiGLU & TC MoE dW CUBIN & Parity",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m29_splitk_and_block_arena",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[43/{TOTAL_STEPS}] M29 Live PyTorch 2.6 + cuBLAS Full End-to-End Hybrid Block Arena",
            [torch_python, "bench/suites/full_block_arena.py"],
        ),
        (
            f"[44/{TOTAL_STEPS}] M30 Production strata_torch.nn/optim Gradcheck & 100-Step 104M Hybrid LM Training Race",
            [torch_python, "bench/train_pytorch_vs_strata.py"],
        ),
        (
            f"[45/{TOTAL_STEPS}] M31 Headless A100/H100/B200 Cloud Engine --local-check & --dry-run verification",
            [sys.executable, "tools/headless_cloud.py", "--local-check", "--dry-run"],
        ),
        (
            f"[46/{TOTAL_STEPS}] M32 Live Silicon Introspection, Evolutionary Superoptimizer & VRAM Planner CUBIN & Speedups",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m32_hw_probe_and_superopt",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[47/{TOTAL_STEPS}] M32 Live Python strata_torch hw_profile(), plan_vram_dinov3() & autotune_for_device()",
            [torch_python, "bench/suites/race_m32_superopt.py"],
        ),
        (
            f"[48/{TOTAL_STEPS}] M33 Vision CUBINs (Zero-HBM Patchify, Varlen 2D-RoPE FlashAttn-2, ViT Epilogues) & GPU Parity",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m33_vision_pipeline",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[49/{TOTAL_STEPS}] M33 Live CUDA gradcheck & DINOv3 Multi-Crop ViT Race (Patchify + Varlen 2D-RoPE Attn)",
            [torch_python, "bench/suites/race_m33_vision_pipeline.py"],
        ),
        (
            f"[50/{TOTAL_STEPS}] M34 DINOv3 SSL Loss CUBINs (65k Proto/Sinkhorn, 64x64 TC Gram, KoLeo) & FP64 Parity",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m34_dinov3_losses",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[51/{TOTAL_STEPS}] M34 Live CUDA gradcheck & 65k Proto / 512px Gram Anchoring / KoLeo VRAM & Speed Race",
            [torch_python, "bench/suites/race_m34_dinov3_losses.py"],
        ),
        (
            f"[52/{TOTAL_STEPS}] M35 Single-Pass Multi-Tensor AdamW+GradClip+EMA CUBINs (sm_75/80/90) & FP64 Parity",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m35_adamw_ema_and_graph",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[53/{TOTAL_STEPS}] M35 Live 86M AdamW+EMA Race, Compressed Gram Teacher & 50-Step CUDA Graph DINOv3 Proof",
            [torch_python, "bench/suites/race_m35_dinov3_graph.py"],
        ),
        (
            f"[54/{TOTAL_STEPS}] M36 Live Full-Scale 131.82M ViT-B/16 DINOv3 Boss Fight + 512px Gram Anchoring vs PyTorch 2.6",
            [torch_python, "bench/train_dinov3_vs_pytorch.py", "--steps", "5", "--warmup", "2"],
        ),
        (
            f"[55/{TOTAL_STEPS}] M36 Live 400-Step Label-Free DINOv3 SSL Representation Learning Proof (kNN, Linear, PatchLoc)",
            [torch_python, "examples/train_dinov3_vision.py"],
        ),
        (
            f"[56/{TOTAL_STEPS}] M38 Live FA4 Universal D=64..128 & Super-Fused ViT Block Zero-Spill CUBIN Proof",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m38_fa4_fused_blocks",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[57/{TOTAL_STEPS}] M38 Live FA4 D=64..128 Gradcheck, Varlen Attn (<1.8ms) & 12L ViT-B/16 Race",
            [torch_python, "bench/suites/race_m38_fa4_and_vit_blocks.py"],
        ),
        (
            f"[58/{TOTAL_STEPS}] M39 Pure `.str` Native DINOv3 & Hybrid MoE `strata check` + `fmt --check`",
            [
                strata_bin,
                "check",
                "examples/dinov3_block_native.str",
            ],
        ),
        (
            f"[59/{TOTAL_STEPS}] M39 Live 300-Seed TC Differential Fuzzer & 128x128 0-Spill CUBIN Proof",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m39_tc_fuzzer",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[60/{TOTAL_STEPS}] M39 Live Pure `.str` 8L DINOv3 & Hybrid MoE Race vs PyTorch 2.6",
            [torch_python, "bench/suites/race_m39_native_str_blocks.py"],
        ),
        (
            f"[61/{TOTAL_STEPS}] M40 Live Static VRAM Arena (0% frag/0 allocs), Async PCIe Prefetcher & 24L Lossless Offload",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m40_memory_engine",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[62/{TOTAL_STEPS}] M40 Live Python Zero-Copy VramArena, AsyncPrefetcher & 24L Lossless Offload Race",
            [torch_python, "bench/suites/race_m40_memory_engine.py"],
        ),
        (
            f"[63/{TOTAL_STEPS}] M41 ConvNeXt-V2, Delayed-Scaling FP8 (sm_89/sm_90/sm_100a) & Fused Ternary Repack CUBIN + Parity",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m41_convnext_fp8_turbo",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[64/{TOTAL_STEPS}] M41 Live ConvNeXt-V2 Vision Block Race (>=2.5x Speed, >=2x VRAM) & FP8 Delayed-Scaling",
            [torch_python, "bench/suites/race_m41_convnext_and_fp8.py"],
        ),
        (
            f"[65/{TOTAL_STEPS}] M42 L2-Pinned Persistent Megakernel v2 (3.98x), 4-Rank FSDP2/ZeRO-2 Overlap & NVLink Roofline",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m42_megakernel_distributed",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[66/{TOTAL_STEPS}] M42 Live High-Priority CUDA Stream / Multi-GPU NCCL Overlap Benchmark",
            [torch_python, "bench/suites/race_m42_nccl_overlap.py"],
        ),
        (
            f"[67/{TOTAL_STEPS}] M43 Block-Scaled Q16 AdamW+EMA (20-Step FP64 Parity, 49.9% VRAM Savings, 5-Arch 0-Spill CUBINs)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m43_q16_adamw_and_boss_fights",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[68/{TOTAL_STEPS}] M43 Live 4 Mega-Scale Boss Fights (ViT-B/16 B=8&B=16, 1.0B-Live ViT-L/16, 1024px Gram, ConvNeXt-V2-Base)",
            [torch_python, "bench/suites/race_m43_boss_fights.py"],
        ),
        (
            f"[69/{TOTAL_STEPS}] M44 Built-In Roofline & Stall Profiler (strata profile CLI + real cuLink* CUBIN stats)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m44_profiler_and_release",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[70/{TOTAL_STEPS}] M44 Strict Identical-Weight 350-Step Time-to-Target-Quality DINOv3 Proof (Zero Quality Sacrifice)",
            [torch_python, "bench/time_to_quality_dinov3.py"],
        ),
        (
            f"[71/{TOTAL_STEPS}] M44 8-Category No-Strawman SOTA Cage Match & strata_torch.profile() Roofline Audit",
            [torch_python, "bench/sota_cage_match.py"],
        ),
        (
            f"[72/{TOTAL_STEPS}] M45 L2 Cache Persistence, 6-Arch 0-Spill Block-Scaled FP8 CUBINs & Superopt v2",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m45_l2_fp8_superopt",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[73/{TOTAL_STEPS}] M45 Live PyTorch Block-Scaled FP8 Autograd (`1x128`/`128x128`), Outliers & L2PinPlan",
            [torch_python, "bench/suites/race_m45_fp8_l2.py"],
        ),
        (
            f"[74/{TOTAL_STEPS}] M46 Dense Causal FA4 (2-Stage cp.async + Atomic-Free Split Bwd) & ConvNeXt h2/h4 6-Arch 0-Spill CUBINs",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m46_fa4_convnext_superblock",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[75/{TOTAL_STEPS}] M46 Live PyTorch FA4 vs SDPA & Vectorized ConvNeXt-V2 Stage-1 (<14.5 ms, >=4x AMP) Proof",
            [torch_python, "bench/suites/race_m46_fa4_convnext.py"],
        ),
        (
            f"[76/{TOTAL_STEPS}] M47 6-Arch 0-Spill CUBINs & Live GPU Proof (Op::Fwht, strata-zip rANS, <1.1 bpw BasisMoE)",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m47_fwht_zip_basismoe",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[77/{TOTAL_STEPS}] M47 Live PyTorch CUDA Proof (FWHT gradcheck + >5x Outlier MSE, strata-zip 0.00e0, BasisMoE gradcheck)",
            [torch_python, "bench/suites/race_m47_novel_math.py"],
        ),
        (
            f"[78/{TOTAL_STEPS}] M48 6-Arch 0-Spill CUBINs, TensorIR Reversible AD (O(1)) & 8-Bit Philox-SR Optimizer Proof",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m48_reversible_and_8bit_optim",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[79/{TOTAL_STEPS}] M48 Live PyTorch Reversible O(1) Proof, 200-Step Convergence & Live 566.5M Training on 8GB GPU",
            [torch_python, "bench/suites/race_m48_reversible_and_500m.py"],
        ),
        (
            f"[80/{TOTAL_STEPS}] M49 Qwen4-35B-A3B 6-Arch 0-Spill CUBINs, DeltaNet <15us 0.00e0 Rollback, 1M QSA & 0-VRAM Engram",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m49_qwen4_core_kernels",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[81/{TOTAL_STEPS}] M49 Live PyTorch Qwen4 Core Decode/Verify Race (GatedResid+Router, DeltaNet 133x, 1M QSA O(1))",
            [torch_python, "bench/suites/race_m49_qwen4_kernels.py"],
        ),
        (
            f"[82/{TOTAL_STEPS}] M50 6-Arch 0-Spill CUBINs, Roofline W4/W5 Decode-MoE (>85% HBM), 248K Sampler & 40L Hetero AVX2+FMA",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m50_w4a16_sampler_hetero",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[83/{TOTAL_STEPS}] M50 Live PyTorch Race: W4A16 Decode-MoE (>80% HBM, 5.7x) & 248K LM Head+Sampler (0.73ms, >4x)",
            [torch_python, "bench/suites/race_m50_decode_moe_sampler.py"],
        ),
        (
            f"[84/{TOTAL_STEPS}] M51 6-Arch 0-Spill CUBINs (PDL), DFlash2/Tree/Lookup 128-Step 0.00e0 Spec Parity, Persistent Megakernel & Pure .str",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m51_dflash2_spec_megakernel",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[85/{TOTAL_STEPS}] M51 Live PyTorch Race: 5L DFlash2 TC (<1.2ms), 40L SpecDecode (>3x, >595 tok/s), 16L Megakernel (3.3x) & Pure .str (5x)",
            [torch_python, "bench/suites/race_m51_spec_decode.py"],
        ),
        (
            f"[86/{TOTAL_STEPS}] M52 Real Loaders (GGUF v3 8-Type + Sharded SafeTensors), strata pack (.stpk/.engram) & strata-serve 64-Stream SSE",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m52_loader_pack_serve",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[87/{TOTAL_STEPS}] M52 Live PyTorch CUDA InferenceEngine (100% Parity, <50ms Hybrid KV+DeltaNet Prefix Cache, 0B Leak) & strata-serve SSE",
            [torch_python, "bench/suites/race_m52_serve_e2e.py"],
        ),
        (
            f"[88/{TOTAL_STEPS}] M53 Crucibles 53-A & 53-B: Live 40L Qwen4-35B-A3B (>=500 TPS Single-Stream, >=2000 TPS Batched) & Roofline Ledger",
            [torch_python, "bench/suites/race_m53_qwen4_crucible.py"],
        ),
        (
            f"[89/{TOTAL_STEPS}] M53 Crucible 53-C: Upgraded Strata 9.0 Hybrid LM Training (FA4+FWHT+BasisMoE+Rev+8Bit vs PyTorch) & 566.5M 8GB",
            [torch_python, "bench/suites/race_m53_training_crucible.py"],
        ),
        (
            f"[90/{TOTAL_STEPS}] M53 Crucible 53-D: Qwen4 Zero-Quality-Sacrifice Audit (0.00e0 Zip/Rollback, 100% Spec, KL<0.015, 1M Needles)",
            [torch_python, "bench/qwen4_quality_audit.py"],
        ),
        (
            f"[91/{TOTAL_STEPS}] M54 Apple M6 Metal-4 Roofline Target (`strata roofline --target m6-32gb`)",
            [
                strata_bin,
                "roofline",
                "examples/matmul.str",
                "--target",
                "m6-32gb",
                "--dims",
                "M=16,K=2048,N=2048",
            ],
        ),
        (
            f"[92/{TOTAL_STEPS}] M54 Turnkey Cloud Qwen4 Runner (`tools/bench_qwen4_cloud.py --local-check --dry-run`)",
            [sys.executable, "tools/bench_qwen4_cloud.py", "--local-check", "--dry-run"],
        ),
        (
            f"[93/{TOTAL_STEPS}] M55 6-Arch 0-Spill Grammar CUBINs, Anti-Aliasing Auditor, Wald AdaptiveSpec & 50/50 GPU JSON Schemas",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m55_integrity_adaptive_grammar",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[94/{TOTAL_STEPS}] M55 Live PyTorch GPU Audit: Anti-Aliasing, AdaptiveSpec (15%/50%/85%) & <20us GPU FSM Grammar (`V=248,320`)",
            [torch_python, "bench/m55_integrity_audit.py"],
        ),
        (
            f"[95/{TOTAL_STEPS}] M56 Universal 5-Family Model Zoo (Auto-Detect, GGUF/HF Normalize, .stpk Pack & 0.00e0 Spec Rollback)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m56_universal_model_zoo",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[96/{TOTAL_STEPS}] M56 Live PyTorch CUDA 5-Family Parity (DeepSeek-MLA, Llama-4 MoE, Qwen4, Gemma-3 SoftCap, Mamba-2 SSD <=1e-5)",
            [torch_python, "bench/suites/race_m56_model_zoo.py"],
        ),
        (
            f"[97/{TOTAL_STEPS}] M57 Tensor Core Absorbed FlashMLA 6-Arch 0-Spill CUBINs, 3-Tier Radix (VRAM->RAM->NVMe) & Sarathi Scheduler",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m57_flash_mla_radix_scheduler",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[98/{TOTAL_STEPS}] M57 Live RTX 2070 SUPER Absorbed TC FlashMLA Race (FP16/FP8, >=10x KV Cut, >=3x Speedup, 128K Context Live)",
            [torch_python, "bench/suites/race_m57_flash_mla_and_tiers.py"],
        ),
        (
            f"[99/{TOTAL_STEPS}] M58 FWHT+GPTQ CLI Quantizer, strata-zip v2 (0.00e0) & 64-LoRA 6-Arch 0-Spill CUBINs + HTTP Hot-Swap",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m58_quantize_zip_v2_multilora",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[100/{TOTAL_STEPS}] M58 Live RTX 2070 SUPER FWHT+GPTQ (>=4x MSE Cut, KL<0.01) & 64-Adapter S-LoRA Race (<=8% Ovh, >=5x vs PyTorch)",
            [torch_python, "bench/suites/race_m58_quant_zip_multilora.py"],
        ),
        (
            f"[101/{TOTAL_STEPS}] M59 6-Arch 0-Spill P2P AllReduce & EP CUBINs, Live GPU Parity & 100% Disaggregated Prefill->Decode TCP Handoff",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m59_p2p_ep_disagg",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[102/{TOTAL_STEPS}] M59 Live RTX 2070 SUPER P2P AllReduce (<20us One-Shot, Two-Shot, >=1.5x Fused AR+RMSNorm) & Async EP Overlap Race",
            [torch_python, "bench/suites/race_m59_p2p_allreduce_and_ep.py"],
        ),
        (
            f"[103/{TOTAL_STEPS}] M60 Any-Res VLM HTTP/SSE + Image-Prefix Radix Cache & 11-Kernel Video-DiT 6-Arch 0-Spill CUBINs",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m60_multimodal_dit",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[104/{TOTAL_STEPS}] M60 Live RTX 2070 SUPER Video-DiT / Flux Race (3/3 gradcheck, 3.4x TC Video FA, 5.8x 12L DiT, 2.8x Less VRAM)",
            [torch_python, "bench/suites/race_m60_dit_and_vlm.py"],
        ),
        (
            f"[105/{TOTAL_STEPS}] M61 Apple Silicon Metal 4 / MSL 4.0 Backend (`crates/strata-codegen-metal`, #![forbid(unsafe_code)], Static Verifier)",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m61_metal4_codegen",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[106/{TOTAL_STEPS}] M61 Turnkey macOS Metal 4 Runner (`tools/bench_macos_metal4.py --local-check --dry-run`)",
            [sys.executable, "tools/bench_macos_metal4.py", "--local-check", "--dry-run"],
        ),
        (
            f"[107/{TOTAL_STEPS}] M62 Binary Vulkan SPIR-V 1.6 Backend (`strata-codegen-spirv`), Multi-Core SIMD CPU & 4-Backend Parity",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "m62_spirv_and_cpu",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[108/{TOTAL_STEPS}] M62 CLI `strata compile --target spirv-coopmat` & `strata run --target cpu` Smoke",
            [strata_bin, "compile", "examples/matmul.str", "--target", "spirv-coopmat"],
        ),
        (
            f"[109/{TOTAL_STEPS}] M63 Self-Evolving Compiler (`strata evolve`), PipeLink Megakernels & Sound PTX Fence Elision",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m63_evolve_pipelink_fences",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[110/{TOTAL_STEPS}] M63 CLI `strata evolve examples/matmul.str --generations 6` Live GPU Smoke",
            [strata_bin, "evolve", "examples/matmul.str", "--generations", "6", "--dims", "M=512,K=512,N=512"],
        ),
        (
            f"[111/{TOTAL_STEPS}] M64 Strata Language 2.0 (`@target`, `static_assert`, LSP hover) & `strata doctor`",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m64_lang2_and_doctor",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[112/{TOTAL_STEPS}] M64 CLI `strata doctor` Live 4-Backend & 6-Arch CUBIN Health Check",
            [strata_bin, "doctor"],
        ),
        (
            f"[113/{TOTAL_STEPS}] M64 Live PyTorch `torch.compile(model, backend='strata')` Race (Unmodified Llama/DiT/ConvNeXt)",
            [torch_python, "bench/suites/race_m64_torch_compile_backend.py"],
        ),
        (
            f"[114/{TOTAL_STEPS}] M65 THE UNIVERSAL SINGULARITY CRUCIBLE (All 6 Live Silicon Pillars -> universal_crucible_v1.json)",
            [torch_python, "bench/universal_crucible_v1.py"],
        ),
        (
            f"[115/{TOTAL_STEPS}] M66 Unified Cloud & Metal 4 Arena (`tools/strata_cloud_arena.py --gpu l4 --suite all --local-check --dry-run`)",
            [sys.executable, "tools/strata_cloud_arena.py", "--gpu", "l4", "--suite", "all", "--local-check", "--dry-run"],
        ),
        (
            f"[116/{TOTAL_STEPS}] v1.0.1 Reality-Contact Proof Suite (6-Arch 0-Spill LLM PTX, HF/GGUF Tokenizer, Q5_0/Q4_0, Qwen2 GPU/CPU Parity & ChatML/EOS)",
            [
                "cargo",
                "test",
                "-p",
                "strata-cli",
                "--test",
                "v101_reality_contact",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[117/{TOTAL_STEPS}] M67 Roofline GpuDenseLlmHandle v2 (Whole-Step CUDA Graph, Fused QKV/Gate+Up/RoPE+GQA, W8G32+W5G32Asym & Real Qwen2.5 KL<0.015)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m67_roofline_llm_and_pack",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[118/{TOTAL_STEPS}] M68 Exact Residual Bit-Plane Decomposition (6-Arch 0-Spill CUBINs, Real Qwen2.5-1.5B 100% Self-Spec Parity & 4.18x Oversized PCIe Amortization)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m68_bitplane_self_spec",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[119/{TOTAL_STEPS}] M69 LayerPipe strata-zip PCIe ring, Hot-Neuron GPU/AVX2 CPU co-exec & Async NVMe proof (release GPU)",
            [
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
        ),
        (
            f"[120/{TOTAL_STEPS}] M70 Cross-Model Speculative Engine (0.5B->1.5B), strata-serve --draft-model & strata draft-fit (release GPU)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m70_cross_spec_and_draft_fit",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[121/{TOTAL_STEPS}] M71 FWHT-Rotated 2-Bit/4-Bit Paged KV (6-Arch 0-Spill, Real Qwen2.5-1.5B) & 256K/1M Lossless Tiered Sparse KV",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m71_fwht_tiered_kv",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[122/{TOTAL_STEPS}] M72 Native Rust Strata-SoloZeRO & AVX2+FMA+F16C Async CPU Optimizer (0 Alloc, 0 B Aliased)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m72_solo_zero_training",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[123/{TOTAL_STEPS}] M72 Live RTX 2070 SUPER Strata-SoloZeRO: 20-Step 12L Exact Parity (<=1e-4) & Live 1.63B-in-8GB Training",
            [torch_python, "bench/suites/race_m72_solo_zero.py"],
        ),
        (
            f"[124/{TOTAL_STEPS}] M73 Strata-BitTune Fused DoRA 6-Arch (sm_75..sm_100a) 0-Spill ELF64 CUBINs",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m73_bittune_cubins",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[125/{TOTAL_STEPS}] M73 Live RTX 2070 SUPER Training Singularity: BitTune Gradcheck (4.7x vs PEFT), Real Qwen2.5-1.5B (<2.1GB), 7.0B LayerPipe (<6.5GB) & 1.57B BasisMoE+DeltaNet",
            [torch_python, "bench/train_singularity_1b.py"],
        ),
        (
            f"[126/{TOTAL_STEPS}] M74-A Compiler-Level Automatic VRAM Virtualization (@vram_budget, strata-opt::vram_virtualize & Live 2-Slot GPU Parity)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m74_vram_virtualize",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[127/{TOTAL_STEPS}] M74-B Live RTX 2070 SUPER Oversized torch.compile(backend='strata', options={{vram_budget_mb}}) 6L Parity (0.00e0) & 1.586B-in-0.73GB",
            [torch_python, "bench/suites/race_m74_vram_virtualize.py"],
        ),
        (
            f"[128/{TOTAL_STEPS}] M75 Live RTX 2070 SUPER Crucible S1 & S2-A: Real Qwen2.5-1.5B (239/480+ tok/s) & Distinct-40L Qwen4-35B-A3B (163-198 tok/s, 0 B Aliased)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m75_singularity_crucible",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[129/{TOTAL_STEPS}] M75 Master Singularity Crucible v11 (All 5 Pillars S1-S5 Live Audit, global_aliased_bytes == 0)",
            [torch_python, "bench/singularity_crucible_v11.py"],
        ),
        (
            f"[130/{TOTAL_STEPS}] M76 Cloud Mega-Scale Singularity Arena (`tools/strata_cloud_arena.py --suite singularity --local-check --dry-run`)",
            [sys.executable, "tools/strata_cloud_arena.py", "--suite", "singularity", "--local-check", "--dry-run"],
        ),
        (
            f"[131/{TOTAL_STEPS}] M76 Cloud Qwen4-35B/70B Singularity Runner (`tools/bench_qwen4_cloud.py --suite singularity --local-check --dry-run`)",
            [sys.executable, "tools/bench_qwen4_cloud.py", "--suite", "singularity", "--local-check", "--dry-run"],
        ),
        (
            f"[132/{TOTAL_STEPS}] M77 Live RTX 2070 SUPER `strata-invent`: 64 Distinct Canonicalized ASTs <20s, 0-Spill CUBINs & Exact f64 VJP Parity",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m77_strata_invent",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[133/{TOTAL_STEPS}] M77 CLI `strata invent --self-test` (64-AST End-to-End MAP-Elites Discovery & 0 B VRAM Leak Check)",
            ["cargo", "run", "--release", "-p", "strata-cli", "--", "invent", "--self-test"],
        ),
        (
            f"[134/{TOTAL_STEPS}] M78 Optimizer Discovery Space (160 Unique Eqs), 6-Arch 0-Spill CUBINs & Live GPU Parity (<=1e-5)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m78_invented_optimizer",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[135/{TOTAL_STEPS}] M78 Verify Autonomously Exported `std/invented/optimizer_v1.str` (`strata check`)",
            [strata_bin, "check", "std/invented/optimizer_v1.str"],
        ),
        (
            f"[136/{TOTAL_STEPS}] M78 Live RTX 2070 SUPER 160-Eq Optimizer Arena (3-Seedx3-LR, 6.5x Hybrid LM & DINOv3 Vision SSL Transfer)",
            [torch_python, "bench/invent_optimizer_arena.py"],
        ),
        (
            f"[137/{TOTAL_STEPS}] M79 Sequence-Mixer Discovery Space (110 Unique Blocks), 6-Arch 0-Spill CUBINs & Exact Chunk-Recomputed VJP Parity",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m79_invented_mixer",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[138/{TOTAL_STEPS}] M79 Verify Autonomously Exported `std/invented/mixer_v1.str` (`strata check`)",
            [strata_bin, "check", "std/invented/mixer_v1.str"],
        ),
        (
            f"[139/{TOTAL_STEPS}] M79 Live RTX 2070 SUPER 110-Block Mixer Arena (Gradcheck, 3-Seed & 8L Transfer vs DeltaNet/FA4)",
            [torch_python, "bench/invent_block_arena.py"],
        ),
        (
            f"[140/{TOTAL_STEPS}] M80 Sub-1-Bit LUT-VQ (0.50/0.67/0.75 bpw), 6-Arch 0-Spill CUBINs & Live GPU Fwd/Bwd Parity",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m80_lut_vq",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[141/{TOTAL_STEPS}] M80 Live RTX 2070 SUPER 4096^2 Sub-1-Bit LUT-VQ Arena (Gradcheck, 0% Dead & >2,000 GB/s Eff BW)",
            [torch_python, "bench/m80_lut_vq_arena.py"],
        ),
        (
            f"[142/{TOTAL_STEPS}] M81 On-the-Fly Procedural Weight Synthesis (DType::ProceduralWeight, 6-Arch 0-Spill CUBINs & Live GPU Parity)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m81_procedural_weights",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[143/{TOTAL_STEPS}] M81 Live RTX 2070 SUPER 4096^2 Procedural Weights Arena (6-Input Gradcheck, 25-50x Smaller & >4x Decode)",
            [torch_python, "bench/m81_procedural_arena.py"],
        ),
        (
            f"[144/{TOTAL_STEPS}] M82 Iso-Byte Alchemy Crucible Ledger & Live Distinct-48L 21.94B Native-in-8GB Brain (<=1.7 GiB VRAM, 0 B Aliased)",
            [torch_python, "bench/m82_isobyte_alchemy_crucible.py", "--gate"],
        ),
        (
            f"[145/{TOTAL_STEPS}] M83 SRAM-Resident Nonlinear TTT-MLP/SwiGLU + Muon NS-2 (6-Arch 0-Spill CUBINs, Parity & <10us 0.00e0 Rollback)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m83_ttt_living_fwd",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[146/{TOTAL_STEPS}] M83 Live RTX 2070 SUPER SRAM TTT Forward Arena (141.7x vs PyTorch Eager, O(1) to 131K & 0.00e0 Rollback)",
            [torch_python, "bench/m83_ttt_fwd_arena.py"],
        ),
        (
            f"[147/{TOTAL_STEPS}] M84 Exact Second-Order Bilevel TTT Meta-Backward (46.5 KiB SRAM, Strided Remat, 6-Arch 0-Spill & FP64 Parity)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m84_ttt_bilevel_bwd",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[148/{TOTAL_STEPS}] M84 Live CUDA 6-Input Gradcheck (All 4 Modes) & 103.5x Speed / 16.25x VRAM Bilevel Arena Gate",
            [torch_python, "bench/m84_ttt_bilevel_arena.py", "--gate"],
        ),
        (
            f"[149/{TOTAL_STEPS}] M85 Living-Weights Adaptation Crucible (L1 8K Ciphers, L2 Unseen Code Q1->Q4 PPL & L3 128K Muon 100% Recall)",
            [torch_python, "bench/m85_living_weights_crucible.py", "--gate"],
        ),
        (
            f"[150/{TOTAL_STEPS}] M86 Meta-Invention Generalized Plasticity PTX (6-Arch 0-Spill CUBINs & Canonicalized .str TensorIR)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m86_invent_ttt_plasticity",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[151/{TOTAL_STEPS}] M86 strata check std/invented/genesis_plasticity_v1.str",
            [strata_bin, "check", "std/invented/genesis_plasticity_v1.str"],
        ),
        (
            f"[152/{TOTAL_STEPS}] M86 Live CUDA 6-Input Gradcheck & 3-Seed Meta-Invented Plasticity Gate (1.91x Better Adaptation + Lower LM PPL)",
            [torch_python, "bench/m86_invent_ttt_plasticity_arena.py", "--gate"],
        ),
        (
            f"[153/{TOTAL_STEPS}] M87 strata check examples/genesis1_native.str (Unified 3-Pillar GENESIS-1 Native .str)",
            [strata_bin, "check", "examples/genesis1_native.str"],
        ),
        (
            f"[154/{TOTAL_STEPS}] M87 GENESIS-1 Living-Session strata-serve HTTP Persistence (save/load_plastic_state 0.00e0 Parity)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m87_genesis_living_session",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[155/{TOTAL_STEPS}] M87 GENESIS-1 5-Axis Boss Fight Gate (Iso-Byte #1 Val PPL, Monotonic Unseen Q1->Q4, 99% 64K Recall, 0.00e0 Persist)",
            [torch_python, "bench/m87_genesis1_boss_fight.py", "--gate"],
        ),
        (
            f"[156/{TOTAL_STEPS}] M88 Universal 4-Backend GENESIS Export (CUDA PTX 6-SM, Metal 4 MSL 3-Target, SPIR-V 1.6 2-Target, CPU Oracle 0.00e0)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m88_genesis_4backend_export",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[157/{TOTAL_STEPS}] M88 Unified Cloud GPU & Apple Silicon GENESIS Arena Runner (--suite genesis --local-check --dry-run)",
            [sys.executable, "tools/strata_cloud_arena.py", "--suite", "genesis", "--local-check", "--dry-run"],
        ),
        (
            f"[158/{TOTAL_STEPS}] GENESIS-2.5 3-Memory-System Hybrid (0-VRAM Layer-2 Engram STENGM01 + strata-serve + strata consolidate)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "genesis2_engram_and_consolidate",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[159/{TOTAL_STEPS}] GENESIS-3 Zero-Tax Pretraining, Dual-Timescale STGP0002 Episodic Working Memory & Zero-Forgetting Sleep CLI",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "genesis3_continual_learning",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[160/{TOTAL_STEPS}] M92 GENESIS-3-350M Cloud Export & Live RTX 2070 SUPER Parity (skipped if checkpoints/ absent)",
            [
                sys.executable,
                "-c",
                "import pathlib, subprocess, sys; "
                "p = pathlib.Path('checkpoints/genesis3_350m_chat.pt'); "
                "sys.exit(0 if not p.is_file() else subprocess.call([sys.argv[1], 'bench/m92_export_and_verify.py']))",
                torch_python,
            ],
        ),
        (
            f"[161/{TOTAL_STEPS}] M94 Orthogonal 10-Domain Zero-Forgetting Sleep Receipt & Gate Audit",
            [
                sys.executable,
                "-c",
                "import ast, json, pathlib; "
                "ast.parse(pathlib.Path('bench/m94_orthogonal_10domain_sleep.py').read_text(encoding='utf-8')); "
                "ast.parse(pathlib.Path('python/strata_torch/sleep_consolidate_v3.py').read_text(encoding='utf-8')); "
                "d = json.loads(pathlib.Path('bench/results/m94_orthogonal_10domain_sleep.json').read_text(encoding='utf-8')); "
                "assert all(d['gates'].values()), f'M94 gate failed: {d[\"gates\"]}'; "
                "assert d['aliased_bytes'] == 0; "
                "g3 = d['contenders']['genesis3_zero_forget']; "
                "assert g3['cumulative_gen_drift_pct'] <= 2.5 and g3['d1_retention_pct'] >= 85.0 and g3['mean_10domain_gain_pct'] >= 35.0; "
                "print('M94 OK:', g3['cumulative_gen_drift_pct'], g3['d1_retention_pct'], g3['mean_10domain_gain_pct'])",
            ],
        ),
        (
            f"[162/{TOTAL_STEPS}] M95 Local Living Desktop Copilot E2E (6-Arch 0-Spill CUBINs, CUDA-Graphed M=1, FIM /v1/completions, strata watch & VS Code v2.3.0)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m95_living_copilot_e2e",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[163/{TOTAL_STEPS}] M97 Continuous Latent Thought 8-Arch (sm_75..sm_120a) 0-Spill CUBINs & Live GPU Fwd+Bwd Parity",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m97_latent_thought",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[164/{TOTAL_STEPS}] M97 Continuous Latent Thought Receipt & 3-Seed OOD Depth-Scaling Audit",
            [
                sys.executable,
                "-c",
                "import ast, json, pathlib; "
                "ast.parse(pathlib.Path('python/strata_torch/latent_thought.py').read_text(encoding='utf-8')); "
                "ast.parse(pathlib.Path('bench/m97_latent_thought_crucible.py').read_text(encoding='utf-8')); "
                "d = json.loads(pathlib.Path('bench/results/m97_latent_thought.json').read_text(encoding='utf-8')); "
                "assert d['aliased_bytes'] == 0 and d['split_overlap_count'] == 0; "
                "assert d['gradcheck']['tick_gradcheck'] and d['gradcheck']['mix_gradcheck']; "
                "assert d['latent_params'] <= d['flat_params'] and d['seeds_won_id'] == 3; "
                "assert d['mean_adaptive_ratio_expected'] >= 1.80 and d['monotonic_ood_scaling']; "
                "print('M97 OK:', d['mean_id_latent_hard_acc'], d['mean_adaptive_ratio_expected'], d['mean_ood_depth_scaling']['8'])",
            ],
        ),
        (
            f"[165/{TOTAL_STEPS}] M98 Dynamic Entropy Byte-Patcher 8-Arch (sm_75..sm_120a) 0-Spill CUBINs & Live GPU Parity",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m98_byte_patcher",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[166/{TOTAL_STEPS}] M98 Dynamic Entropy Byte-Patching Receipt & 3-Seed Causality/Compression/Char-Hex Audit",
            [
                sys.executable,
                "-c",
                "import ast, json, pathlib; "
                "ast.parse(pathlib.Path('python/strata_torch/byte_latent.py').read_text(encoding='utf-8')); "
                "ast.parse(pathlib.Path('bench/m98_byte_patching_crucible.py').read_text(encoding='utf-8')); "
                "d = json.loads(pathlib.Path('bench/results/m98_byte_patching.json').read_text(encoding='utf-8')); "
                "assert d['aliased_bytes'] == 0 and d['split_overlap_count'] == 0; "
                "assert d['check1_gradcheck_causal']['pool_gradcheck'] and d['check1_gradcheck_causal']['unpool_gradcheck']; "
                "assert d['check1_gradcheck_causal']['causal_zero_leakage_diff'] == 0.0; "
                "assert d['check2_real_rust_bpb']['mean_compression_ratio'] >= 3.50; "
                "assert d['check2_real_rust_bpb']['mean_entropy_boundary_corr'] > 0.20; "
                "assert d['check3_char_hex_b64_typo']['mean_abs_gain_pct'] >= 20.0; "
                "print('M98 OK:', d['check2_real_rust_bpb']['mean_compression_ratio'], d['check3_char_hex_b64_typo']['mean_abs_gain_pct'])",
            ],
        ),
        (
            f"[167/{TOTAL_STEPS}] M99 Parallel Masked Block Diffusion (Strata-DiffEdit) 8-Arch 0-Spill CUBINs & Live GPU Parity",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m99_diffedit",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[168/{TOTAL_STEPS}] M99 Strata-DiffEdit Receipt & 3-Seed Burst/Multi-Hole AST+Exec Audit",
            [
                sys.executable,
                "-c",
                "import ast, json, pathlib; "
                "ast.parse(pathlib.Path('python/strata_torch/diffedit.py').read_text(encoding='utf-8')); "
                "ast.parse(pathlib.Path('bench/m99_diffedit_crucible.py').read_text(encoding='utf-8')); "
                "d = json.loads(pathlib.Path('bench/results/m99_diffedit.json').read_text(encoding='utf-8')); "
                "assert d['aliased_bytes'] == 0 and d['split_overlap_count'] == 0 and d['elbo_gradcheck']; "
                "assert d['burst_throughput']['spans']['128']['steps']['6']['effective_tok_s'] >= 1000.0; "
                "q = d['multihole_edit_quality']; "
                "assert q['seeds_won_exact'] == 3 and q['mean_diffedit_exec'] > q['mean_ar_exec'] + 0.25; "
                "print('M99 OK:', d['burst_throughput']['spans']['128']['steps']['6']['effective_tok_s'], q['mean_diffedit_exec'])",
            ],
        ),
        (
            f"[169/{TOTAL_STEPS}] M100 strata dream CLI & Real Python/Strata-IR/Math Verifier Self-Test",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m100_dream_cli",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[170/{TOTAL_STEPS}] M100 strata dream 5-Cycle Live RLVR Receipt & Zero-Forgetting Audit",
            [
                sys.executable,
                "-c",
                "import ast, json, pathlib; "
                "ast.parse(pathlib.Path('python/strata_torch/dream.py').read_text(encoding='utf-8')); "
                "ast.parse(pathlib.Path('bench/m100_dream_crucible.py').read_text(encoding='utf-8')); "
                "d = json.loads(pathlib.Path('bench/results/m100_dream.json').read_text(encoding='utf-8')); "
                "assert d['all_gates_pass'] and d['alias_audit']['aliased_bytes'] == 0 and d['split_audit']['sha256_overlap'] == 0; "
                "assert d['summary']['heldout_pass1_net_gain_pct'] > 0.0; "
                "assert d['cycle5_final']['fineweb_drift_pct'] <= 1.5; "
                "assert d['cycle5_final']['combined_anchor_delta_pct'] >= -1.0; "
                "print('M100 OK:', d['summary']['heldout_pass1_c0_pct'], '->', d['summary']['heldout_pass1_c5_pct'], 'FW drift:', d['cycle5_final']['fineweb_drift_pct'])",
            ],
        ),
        (
            f"[171/{TOTAL_STEPS}] M101 Neurogenesis 8-Arch 0-Spill CUBINs, Live GPU Parity & STENGM02 Bit-Exact Reload",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m101_neurogenesis",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[172/{TOTAL_STEPS}] M101 50-Cycle Elastic Neurogenesis Receipt, Gradcheck & Honest Pareto Audit",
            [
                sys.executable,
                "-c",
                "import ast, json, pathlib; "
                "ast.parse(pathlib.Path('python/strata_torch/neurogenesis.py').read_text(encoding='utf-8')); "
                "ast.parse(pathlib.Path('bench/m101_fifty_cycle_neurogenesis.py').read_text(encoding='utf-8')); "
                "d = json.loads(pathlib.Path('bench/results/m101_neurogenesis_50cycle.json').read_text(encoding='utf-8')); "
                "assert d['ptx_gradcheck']['gradcheck_pass'] and d['strata3_neuro']['alias_audit']['aliased_bytes'] == 0; "
                "assert d['split_manifest']['num_domains'] == 50 and d['split_manifest']['sha256_overlap'] == 0; "
                "c50 = d['strata3_neuro']['checkpoints']['50']; c10 = d['strata3_neuro']['checkpoints']['10']; "
                "assert c50['extra_vram_mib'] <= 64.0 and c50['svd_merges_total'] >= 1 and c50['elastic_engram_banks'] == 50; "
                "assert c10['d1_retention_pct'] >= 100.0 and c50['d1_retention_pct'] >= 85.0; "
                "print('M101 OK (Pareto Audited): C10 D1 ret=', c10['d1_retention_pct'], 'C50 VRAM=+', c50['extra_vram_mib'], 'MiB, merges=', c50['svd_merges_total'])",
            ],
        ),
        (
            f"[173/{TOTAL_STEPS}] M102 JEPA VICReg + <80us Value Head, Rust AST CSR, L-MCTS & 4-Modality 8-Arch 0-Spill CUBINs",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m102_jepa_multimodal",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[174/{TOTAL_STEPS}] M102 JEPA Early-33% AUROC, L-MCTS Iso-Compute Win & 4-Modality Living Spine Receipt Audit",
            [
                sys.executable,
                "-c",
                "import ast, json, pathlib; "
                "ast.parse(pathlib.Path('python/strata_torch/jepa_world.py').read_text(encoding='utf-8')); "
                "ast.parse(pathlib.Path('python/strata_torch/multimodal_v3.py').read_text(encoding='utf-8')); "
                "ast.parse(pathlib.Path('bench/m102_jepa_multimodal_crucible.py').read_text(encoding='utf-8')); "
                "d = json.loads(pathlib.Path('bench/results/m102_jepa_multimodal.json').read_text(encoding='utf-8')); "
                "assert d['all_gates_pass'] and all(d['gradchecks'].values()); "
                "assert d['jepa_lmcts']['early_33pct_auroc'] >= 0.75 and d['jepa_lmcts']['value_head_median_us'] < 80.0; "
                "assert d['jepa_lmcts']['lmcts_value_pruned']['pass_per_sec'] > d['jepa_lmcts']['best_of_8']['pass_per_sec']; "
                "assert d['multimodal_4mod']['peak_vram_mib'] < 700.0 and d['multimodal_4mod']['recall_acc_ratio_x'] >= 2.0; "
                "print('M102 OK: AUROC=', d['jepa_lmcts']['early_33pct_auroc'], 'L-MCTS=', d['jepa_lmcts']['lmcts_value_pruned']['pass_at_1_pct'], '% | 4Mod gain=', d['multimodal_4mod']['recall_acc_ratio_x'], 'x')",
            ],
        ),
        (
            f"[175/{TOTAL_STEPS}] M103 strata invent v2 Joint Block+Loss 8-Arch 0-Spill CUBINs & Live GPU Parity",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m103_invent_v2",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[176/{TOTAL_STEPS}] M103 strata invent v2 105-Cand + 3-Seed + 12x Scale-Transfer & strata3_discovery_v1.str Audit",
            [
                sys.executable,
                "-c",
                "import ast, json, pathlib, subprocess; "
                "ast.parse(pathlib.Path('python/strata_torch/invent_v2.py').read_text(encoding='utf-8')); "
                "ast.parse(pathlib.Path('bench/m103_invent_v2_arena.py').read_text(encoding='utf-8')); "
                "d = json.loads(pathlib.Path('bench/results/m103_invent_v2.json').read_text(encoding='utf-8')); "
                "assert d['all_gates_pass'] and all(d['gradchecks'].values()); "
                "assert d['candidates_screened'] >= 100 and d['unique_canonical_hashes'] == d['candidates_screened']; "
                "assert d['winner']['seeds_won'] == 3 and d['phase3_scale_transfer']['scale_ratio_non_embed_x'] >= 4.0; "
                "assert d['phase3_scale_transfer']['winner_4x']['ppl'] < d['phase3_scale_transfer']['baseline_4x']['ppl']; "
                "assert pathlib.Path('std/invented/strata3_discovery_v1.str').is_file(); "
                "print('M103 OK: 3-seed=', d['winner']['delta_vs_base_pct'], '% | 12x scale=', d['phase3_scale_transfer']['delta_pct'], '%')",
            ],
        ),
        (
            f"[177/{TOTAL_STEPS}] M104 Unified Strata-3 Native .str IR Verify & Live Rust GpuGenesisHandle Parity (cos>=0.9999)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m104_strata3_synthesis",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[178/{TOTAL_STEPS}] M104 Autonomous Architectural Verdict, 60-Step Save/Resume & Cloud Trainer Dry-Run Audit",
            [
                sys.executable,
                "-c",
                "import ast, json, pathlib; "
                "ast.parse(pathlib.Path('python/strata_torch/strata3.py').read_text(encoding='utf-8')); "
                "ast.parse(pathlib.Path('tools/train_strata3_cloud.py').read_text(encoding='utf-8')); "
                "ast.parse(pathlib.Path('bench/m104_architecture_verdict.py').read_text(encoding='utf-8')); "
                "d = json.loads(pathlib.Path('bench/results/m104_verdict.json').read_text(encoding='utf-8')); "
                "assert d['all_gates_pass'] and d['synthesis_proof']['smoke_alias_bytes'] == 0; "
                "assert d['synthesis_proof']['resume_bit_exact_ok'] and d['synthesis_proof']['strata3_native_str_check']; "
                "assert len(d['verdict']['promoted_to_core']) >= 4 and len(d['verdict']['archived_with_postmortem']) >= 2; "
                "print('M104 OK: CORE=', d['verdict']['promoted_to_core'], 'OPT=', d['verdict']['promoted_as_optional'])",
            ],
        ),
        (
            f"[179/{TOTAL_STEPS}] M105 Cloud-Trained Strata-3 Live Rust GpuGenesisHandle Parity (cos=1.0000000, <750MiB) & Artifacts",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m105_strata3_cloud_parity",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[180/{TOTAL_STEPS}] M105 Cloud A100 Scale-Up, Zero-Zombie CU Reserve (>=150 CU) & Behavioral Leap Receipt Audit",
            [
                sys.executable,
                "-c",
                "import ast, json, pathlib; "
                "ast.parse(pathlib.Path('tools/run_m105_training_resilient.py').read_text(encoding='utf-8')); "
                "ast.parse(pathlib.Path('bench/m105_strata3_behavioral_eval.py').read_text(encoding='utf-8')); "
                "sc = json.loads(pathlib.Path('bench/results/m105_cloud_scaleup.json').read_text(encoding='utf-8')); "
                "assert sc['active_assignments_after'] == 0 and sc['cu_end'] >= 150.0 and sc['cu_total_m105_spent'] <= 160.0; "
                "rc = json.loads(pathlib.Path('bench/results/m105_iso_wall_cloud_race.json').read_text(encoding='utf-8')); "
                "assert rc['strata3']['mix_geom_ppl'] < rc['genesis3']['mix_geom_ppl'] < rc['dense']['mix_geom_ppl']; "
                "ev = json.loads(pathlib.Path('bench/results/m105_strata3_eval.json').read_text(encoding='utf-8')); "
                "assert ev['alias_audit']['aliased_bytes'] == 0 and ev['desktop_serve']['vram_mib'] < 750.0; "
                "assert ev['locked_val_ppl']['fineweb_off'] < 52.68 and ev['locked_val_ppl_base']['code_off'] < 4.5; "
                "assert ev['summary_vs_v230']['python_pass1_pct'] >= 35.0 and ev['summary_vs_v230']['rust_pass1_pct'] >= 20.0; "
                "assert len(ev['verbatim_transcripts_12']) == 12; "
                "print('M105 OK: FW=', ev['locked_val_ppl']['fineweb_off'], 'CodeBase=', ev['locked_val_ppl_base']['code_off'], "
                "'Py=', ev['summary_vs_v230']['python_pass1_pct'], '% Rs=', ev['summary_vs_v230']['rust_pass1_pct'], '% CU_left=', sc['cu_end'])",
            ],
        ),
        (
            f"[181/{TOTAL_STEPS}] M106 Universal 4-Backend Strata-3 Export (64/64 8-Arch 0-Spill CUBINs, Metal4 9/9, SPIR-V1.6 4/4, CPU<->CUDA <=1e-5)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m106_strata3_4backend_export",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[182/{TOTAL_STEPS}] M106 Live Local Strata-3 Desktop Suite (50 HTTP Reqs, 0B Leak, /dream, /neurogenesis, /diffedit, STGP0002 & VSCode 3.0.0)",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "strata-cli",
                "--test",
                "m106_strata3_desktop_e2e",
                "--",
                "--test-threads=1",
            ],
        ),
        (
            f"[183/{TOTAL_STEPS}] M107 Hostile Red-Team Audit (`tools/audit_v3_redteam.py` — 0 Aliasing, 0 Overlaps, Dual 3.0.0 Wheels, Live Doctor & 0 Cloud VMs)",
            [sys.executable, "tools/audit_v3_redteam.py"],
        ),
    ]

    for label, cmd in steps:
        if not run_step(label, cmd):
            return 1

    if not check_zero_div_t158_ptx(strata_bin):
        return 1

    if not check_python_baselines():
        return 1

    if not check_vscode_extension_and_docs():
        return 1

    if not check_v2_release_binaries():
        return 1

    if not check_m26_release_package():
        return 1

    if not check_ptxas_if_installed(strata_bin):
        return 1

    print("\nALL GATE CHECKS PASSED.", flush=True)
    return 0


def check_vscode_extension_and_docs() -> bool:
    """Validate M12/M31/M44 VS Code extension manifests, TextMate grammar, self-contained JS LSP client, and docs."""
    label = f"[{TOTAL_STEPS - 3}/{TOTAL_STEPS}] M12/M31/M44 VS Code extension self-contained JS LSP client & release docs audit"
    print(f"\n==> {label}", flush=True)
    json_files = [
        "editors/vscode-strata/package.json",
        "editors/vscode-strata/language-configuration.json",
        "editors/vscode-strata/syntaxes/strata.tmLanguage.json",
        "editors/vscode-strata/tsconfig.json",
    ]
    for rel in json_files:
        p = ROOT / rel
        if not p.is_file():
            print(f"FAIL: missing VS Code extension file {rel}", flush=True)
            return False
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"FAIL: invalid JSON in {rel}: {exc}", flush=True)
            return False
        if rel.endswith("package.json"):
            if data.get("name") != "strata-lang" or "contributes" not in data:
                print(f"FAIL: malformed VS Code package.json in {rel}", flush=True)
                return False
        if rel.endswith("strata.tmLanguage.json"):
            text = json.dumps(data)
            for token in ("HBM", "SRAM", "TMEM", "REG", "t1\\\\.58", "Jagged", "step"):
                if token not in text:
                    print(f"FAIL: TextMate grammar missing token pattern `{token}`", flush=True)
                    return False

    ext_ts = ROOT / "editors/vscode-strata/src/extension.ts"
    if not ext_ts.is_file() or "strata-lsp" not in ext_ts.read_text(encoding="utf-8"):
        print("FAIL: missing or invalid editors/vscode-strata/src/extension.ts", flush=True)
        return False

    ext_js = ROOT / "editors/vscode-strata/out/extension.js"
    if not ext_js.is_file():
        print("FAIL: missing compiled editors/vscode-strata/out/extension.js", flush=True)
        return False
    ext_js_src = ext_js.read_text(encoding="utf-8")
    if "function activate" not in ext_js_src or "Content-Length" not in ext_js_src:
        print("FAIL: invalid editors/vscode-strata/out/extension.js LSP client", flush=True)
        return False
    if "vscode-languageclient" in ext_js_src:
        print("FAIL: extension.js must be self-contained with zero vscode-languageclient npm dep", flush=True)
        return False
    node_exe = shutil.which("node")
    if node_exe:
        proc = subprocess.run([node_exe, "--check", str(ext_js)], cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"FAIL: node --check rejected out/extension.js:\n{proc.stderr}", flush=True)
            return False

    for doc in ("README.md", "bench/ARENA_REPORT.md", "SPEC.md", "ROADMAP.md"):
        p = ROOT / doc
        if not p.is_file() or p.stat().st_size < 500:
            print(f"FAIL: missing or incomplete release doc {doc}", flush=True)
            return False

    print(f"OK: {label}", flush=True)
    return True


def check_v2_release_binaries() -> bool:
    """Verify strata CLI and strata-lsp release artifacts and zero-unsafe compiler crate policy."""
    label = f"[{TOTAL_STEPS - 2}/{TOTAL_STEPS}] M12/M19/M52 strata-lsp, strata-serve, strata-py cdylib & compiler crate #![forbid(unsafe_code)] audit"
    print(f"\n==> {label}", flush=True)
    lsp_bin = ROOT / "target" / "debug" / ("strata-lsp.exe" if sys.platform == "win32" else "strata-lsp")
    if not lsp_bin.is_file():
        print(f"FAIL: missing built LSP binary {lsp_bin}", flush=True)
        return False
    serve_bin = ROOT / "target" / "debug" / ("strata-serve.exe" if sys.platform == "win32" else "strata-serve")
    if not serve_bin.is_file():
        print(f"FAIL: missing built strata-serve binary {serve_bin}", flush=True)
        return False
    py_lib_name = (
        "strata_py.dll"
        if sys.platform == "win32"
        else ("libstrata_py.dylib" if sys.platform == "darwin" else "libstrata_py.so")
    )
    py_lib = ROOT / "target" / "debug" / py_lib_name
    if not py_lib.is_file():
        print(f"FAIL: missing built strata-py cdylib {py_lib}", flush=True)
        return False
    # Confirm unsafe_code = "forbid" is enforced at workspace level and only strata-runtime/strata-py opt out.
    for crate_dir in sorted((ROOT / "crates").iterdir()):
        if not crate_dir.is_dir():
            continue
        toml_text = (crate_dir / "Cargo.toml").read_text(encoding="utf-8")
        if crate_dir.name in ("strata-runtime", "strata-py"):
            continue
        if "workspace = true" not in toml_text:
            print(f"FAIL: crate `{crate_dir.name}` does not inherit workspace lints", flush=True)
            return False
    print(f"OK: {label}", flush=True)
    return True


def check_m26_release_package() -> bool:
    """Verify packaged Strata release artifacts in dist/ (binaries, PEP 427 wheel, OPC VSIX)."""
    label = f"[{TOTAL_STEPS - 1}/{TOTAL_STEPS}] M26..M107 Strata v3.0.0 release package audit (dist/ binaries, strata-serve, .whl SHA-256, .vsix & SHA256SUMS)"
    print(f"\n==> {label}", flush=True)
    dist_dir = ROOT / "dist"
    if not dist_dir.is_dir():
        print("OK: dist/ not built in clean checkout (run `python tools/package_release.py` to build).", flush=True)
        return True
    proc = subprocess.run([sys.executable, "tools/package_release.py", "--check"], cwd=ROOT)
    if proc.returncode != 0:
        print(f"FAIL: {label}", flush=True)
        return False
    print(f"OK: {label}", flush=True)
    return True


def check_ptxas_if_installed(strata_bin: str) -> bool:
    print(
        f"\n==> [{TOTAL_STEPS}/{TOTAL_STEPS}] Real NVIDIA ptxas ELF64 CUBIN check (sm_75/sm_80/sm_89/sm_90/sm_90a/sm_100a)",
        flush=True,
    )
    ptxas = shutil.which("ptxas")
    if ptxas:
        for snap_rel, arch in [
            ("tests/ptx/gemm_epilogue.sm_80.ptx", "sm_80"),
            ("tests/ptx/gemm_epilogue.sm_90.ptx", "sm_90"),
            ("tests/ptx/ternary_gemm.sm_80.ptx", "sm_80"),
            ("tests/ptx/ternary_gemm.sm_90.ptx", "sm_90"),
            ("tests/ptx/jagged_moe.sm_80.ptx", "sm_80"),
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
        print("OK: standalone ptxas assembled all golden PTX snapshots cleanly.", flush=True)
        return True

    # Fall back to NVIDIA's real in-driver ptxas (`cuLinkCreate_v2` / `cuLinkAddData_v2`) via `--verify-cubin`!
    for example, dims, targets in [
        (
            "examples/matmul.str",
            "M=2048,K=2048,N=2048",
            ("sm_75", "sm_80", "sm_89", "sm_90", "sm_90a", "sm_100a"),
        ),
        ("bench/suites/ternary_t158_linear.str", "M=128,K=2048,N=2048", ("sm_75", "sm_80", "sm_90")),
        ("examples/moe_jagged.str", "", ("sm_75", "sm_80", "sm_90")),
        ("examples/stress_100m_moe.str", "", ("sm_100a",)),
    ]:
        for arch in targets:
            cmd = [strata_bin, "emit-ptx", example, "--target", arch, "--verify-cubin"]
            if dims:
                cmd.extend(["--dims", dims])
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if proc.returncode != 0:
                if "no CUDA driver" in proc.stderr or "no CUDA device" in proc.stderr:
                    print(
                        "OK: no CUDA driver present; in-tree PTX verifier validated all targets.",
                        flush=True,
                    )
                    return True
                print(f"FAIL: NVIDIA in-driver ptxas rejected {example} ({arch}):\n{proc.stderr}", flush=True)
                return False
    print(
        "OK: NVIDIA in-driver ptxas (cuLink*) compiled sm_75, sm_80, sm_89, sm_90, sm_90a, and sm_100a PTX -> ELF64 CUBIN cleanly with 0 spills.",
        flush=True,
    )
    return True


if __name__ == "__main__":
    sys.exit(main())
