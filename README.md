<div align="center">

# Strata

**A standalone, pure-Rust, memory-hierarchy-aware, differentiable systems language & direct NVIDIA PTX compiler for next-generation AI training and inference.**

[![CI](https://github.com/mikkel32/Strata/actions/workflows/ci.yml/badge.svg)](https://github.com/mikkel32/Strata/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange?logo=rust)](Cargo.toml)
[![PTX](https://img.shields.io/badge/PTX%20Target-sm__75%20%E2%80%94%20sm__100a-76B900?logo=nvidia)](crates/strata-codegen-ptx)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

*Zero C++/LLVM FFI &bull; Type-Enforced `HBM`/`SRAM`/`TMEM`/`REG` &bull; First-Class Sub-Byte `t1.58`/`u2`/`fp4` &bull; Zero-Padding `Jagged` MoE &bull; Symbolic SSA Autodiff + Remat &bull; Drop-In PyTorch `strata_torch`*

</div>

---

## Why Strata?

Modern AI kernels are split across fragile Python graphs, opaque vendor libraries, and hand-written CUDA C++. **Strata (`.str`, CLI: `strata`)** unifies language design, static hardware roofline analysis, symbolic reverse-mode autodiff, GPU graph fusion, and **pure-Rust direct NVIDIA PTX emission** (`sm_75` Turing through `sm_90a` Hopper `wgmma`+TMA and `sm_100a` Blackwell `tcgen05`+`TMEM`+`mxf4`) into a single compiler stack — and exposes its fastest kernels to PyTorch via a zero-copy `torch.library.custom_op` bridge (`strata_torch`).

### Six Core Differentiators

1. **First-Class Sub-Byte Types (`t1.58`, `u2`, `fp4`, `bf16`, `f32`, `i32`):** Decoupled physical ternary codecs (`Radix3x5` 1.60 bpw, `TwoBitFast` 2.00 bpw, and sub-1.58-bit `BitcosSparse` 1.32–1.52 bpw) with zero-`div`/zero-`rem` branchless `lop3.b32` / `popc.b32` register unpacking straight into Tensor Core `mma.sync`.
2. **Type-Enforced Hardware Memory Hierarchy (`HBM`, `SRAM`, `TMEM`, `REG`):** Compile-time symbolic shape algebra and adjacent-hop tier checking (`HBM <-> SRAM <-> REG/TMEM`), rejecting illegal moves and architecture-unsupported tiers (e.g., Blackwell `TMEM` on A100/H100 `[E0401]`) before a single kernel runs.
3. **Native Zero-Padding `Jagged` Sparse MoE:** CSR-routed ragged tensor types (`Jagged<DType, [E, *, D], top_k: K>`) fused directly with `t1.58` / `BitcosSparse` + `ldmatrix.x4` + `mma.sync` and Tensor Core weight gradients (`grouped_mm_grad_w_tc`).
4. **Symbolic SSA Autodiff & VRAM-Budget Rematerialization:** Pure `TensorIR -> TensorIR` VJP pass (with Straight-Through Estimators for sub-byte weights and exact VJPs for multi-GPU collectives) plus static `vram_cap` activation recomputation — zero runtime tapes.
5. **Silicon-Introspective Roofline & Evolutionary Superoptimizer:** Static A100/H100/B200 roofline diagnostics + live driver micro-probing (`strata hw-probe`), wave-quantized evolutionary TC kernel search (`strata superopt`), arbitrary-DAG PTX fusion, and hardware CUDA Graph capture/replay.
6. **Full-Stack LLM & DINOv3 Vision Engine:** Production BPE/multi-shard pretraining (`strata train`), streaming GPU KV-cache decode (`strata chat` / `strata sample`), dynamic NCCL multi-GPU collectives, and drop-in PyTorch `strata_torch.nn` / `strata_torch.vision` modules (FlashAttention-2 TC, Fused SRAM Gated Recurrence, Chunked 32k/65k Cross-Entropy & DINOv3 Sinkhorn/Gram/KoLeo, and Single-Pass AdamW+EMA).

---

## Live Silicon Benchmarks vs PyTorch 2.6 (`cu124`) + NVIDIA cuBLAS / SDPA

Every number below was **measured live on identical GPU hardware and tensors** via NVIDIA hardware CUDA events (`cuEventElapsedTime`, median of 20 iterations after warmup, native FP16 Tensor Cores on `sm_75`). **Zero estimates or extrapolations.** Full tables, JSON artifacts, and scripts live in [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md).

> **Testbed:** NVIDIA GeForce RTX 2070 SUPER (`sm_75`, 40 SMs, 8.00 GiB VRAM), Driver `610.88`, PyTorch `2.6.0+cu124`. Cross-target `sm_75`, `sm_80`, `sm_90`, Hopper `sm_90a`, and Blackwell `sm_100a` PTX kernels are additionally compiled through real NVIDIA in-driver `ptxas` (`cuLink*`) into genuine ELF64 CUBINs with **`0` stack and `0` local-memory spills**.

### LLM, Sparse Ternary MoE, Attention & Recurrence

| Workload | Shape / Config | Strata (Live) | PyTorch 2.6 + cuBLAS / SDPA | Verified Outcome |
|---|---|---:|---:|---|
| **Crown Jewel `Jagged + t1.58 + MMA` MoE** | `T=1024, D=1024, H=2048, E=16` (Zipf) | **`0.502 ms`** (`17.12 TF/s`, `28 MiB`) | `2.296 ms` (`3.74 TF/s`) | **`4.57×` faster**, **`16×` smaller weights** |
| **Sub-1.58-Bit `BitcosSparse` TC MoE** | `T=1024, D=1024, H=2048, E=16` (50/70% sp) | **`0.643 ms`** (`6.06 / 5.26 MiB` W) | `1.101 ms` (`64.0 MiB` FP16 W) | **`1.71×` faster**, **`1.516 / 1.316 bpw` (`10.6×–12.2×` smaller W)** |
| **Decode `t1.58 TwoBitFast` Linear** | `16 × 4096 × 4096` | **`0.068 ms`** (`4.38 MiB`) | `0.150 ms` (FP16) / `0.425 ms` (int8) | **`2.21×` faster than cuBLAS**, **`6.25×` vs int8**, **`7.4×` less VRAM** |
| **FlashAttention-2 TC (`mma.sync`, `D=64`)** | `B=8, T=1024, H=8, D=64` (0 $T^2$ HBM) | **`0.359 / 1.239 ms`** (fwd/bwd) | `0.793 / 2.051 ms` (FP16 SDPA) | **`2.21×` fwd / `1.65×` bwd faster** |
| **FlashAttention-2 TC (`mma.sync`, `D=128`)** | `B=4, T=512, H=8, D=128` (`32 KiB` SRAM) | **`0.147 / 0.539 ms`** (fwd/bwd) | `0.176 / 0.772 ms` (FP16 SDPA) | **`1.19×` fwd / `1.43×` bwd faster** |
| **Fused SRAM Gated Recurrence (9× TC Bwd)** | `B=8, T=1024, H=8, D=64` | **`0.302 / 0.633 ms`** (fwd/bwd) | `176.9 / 1,670.3 ms` | **`586×` fwd / `2,638×` bwd faster**, **`33×` less VRAM** |
| **Superopt Skinny TC GEMM** | `64 × 4096 × 1024` (`tc_64x128x32_sk8_pad`) | **`0.0406 ms`** (`13.22 TF/s`) | `0.0636 ms` (cuBLAS) | **`1.57×` faster than cuBLAS** (`4096³` hits `30.49 TF/s` = 84.2% peak) |
| **104.12M Hybrid LM 100-Step Train Race** | `4L, D=512, 16E MoE, V=32,768` | **`11.46 s`** (`8,932 tok/s`, `1,754.5 MiB`) | `83.31 s` (`1,229 tok/s`, `2,079.5 MiB`) | **`7.27×` faster**, **`325 MiB` less VRAM**, lower loss (`2.20` vs `2.46`) |

### DINOv3 Self-Supervised Vision SSL Engine

| Workload | Shape / Config | Strata (Live) | PyTorch 2.6 FP16 + SDPA | Verified Outcome |
|---|---|---:|---:|---|
| **Zero-HBM Multi-Crop Aug + TC Patchify + iBOT** | `B=16`: 32G `224px` + 128L `96px` | **`3.807 ms`** (`102.6 MiB`) | `10.246 ms` (`171.7 MiB`) | **`2.69×` faster**, **`1.67×` less VRAM**, `gradcheck` OK |
| **Varlen Bidirectional TC FlashAttn-2 + 2D RoPE** | `11,680` packed tok, `D=768, H=12` | **`2.220 ms`** (`70.4 MiB`) | `13.423 ms` (`100.8 MiB`) | **`6.05×` faster**, **`1.43×` less VRAM**, `gradcheck` OK |
| **65,536-Proto iBOT + Single-Pass 3-Iter Sinkhorn** | `N=1024, D=256, K=65,536` | **`9.58–10.14 ms`** (`147.0 MiB`) | `51.2–53.5 ms` (`1,345.5 MiB`) | **`5.28–5.34×` faster**, **`9.12–9.15×` less VRAM** |
| **512px Zero-Mat `128×128` TC Gram Anchoring** | `B=16, N=1024, D=768` (0 $N^2$ HBM) | **`4.153 ms`** (`96.1 MiB`) | `19.229 ms` (`384.1 MiB`) | **`4.63×` faster**, **`4.00×` less VRAM** |
| **1024px Zero-Mat `128×128` TC Gram Anchoring** | `B=4, N=4096, D=768` (0 $N^2$ HBM) | **`14.561 ms`** (`96.1 MiB`) | `78.793 ms` (`1,536.1 MiB`) | **`5.41×` faster**, **`15.99×` less VRAM** (`1.57e-9` parity) |
| **Single-Launch Fused KoLeo Uniformity** | `N=64, D=768` | **`0.250 ms`** | `1.487 ms` | **`5.95×` faster**, `gradcheck` OK |
| **Single-Pass 85.7M AdamW + Clip + EMA + ZeroGrad** | `175` ViT-B/16 tensors (`3` launches) | **`10.791 ms`** | `22.913 ms` (`fused=True` + EMA) | **`2.12×` faster**, `0` host sync (`1.19e-7` parity) |
| **Full-Scale 131.82M ViT-B/16 DINOv3 Boss Fight** | `12L, D=768, K=65k, B=8` (80 crops/step) | **`260.05 ms/step`** (`5,042.2 MiB`) | `411.59 ms/step` (`5,985.3 MiB`) | **`1.58×` faster (`308 vs 194 crops/s`)**, **`943 MiB` less VRAM** |
| **400-Step Label-Free DINOv3 SSL Proof** | 6-class scenes, 0 labels, CUDA Graph | **`5.22 s`** (`1,227 img/s`) | Untrained: `22.9%` kNN / `28.1%` Lin | **kNN `83.3%`**, **Linear `89.6%`**, **PatchLoc `+0.726`** |

### Compiler Correctness & Cross-Generation Silicon Proofs

- **Hopper `sm_90a` & Blackwell `sm_100a` Real `ptxas` CUBINs:** `sm_90a` (`wgmma.mma_async` + TMA `cp.async.bulk.tensor.2d` + `mbarrier`: `14,048 B`, `58` regs) and `sm_100a` (`tcgen05.alloc`/`mma.kind::mxf4nvf4.block_scale`/`ld`/`dealloc`: `16,032 B`, `24` regs) verified with `0` stack / `0` spills under NVIDIA Driver `610.88`.
- **1,000-Step Long-Horizon Drift Proof (`examples/custom_ssm_gpu.str`):** `1,000` hardware CUDA-Graph steps in `0.505 s` (`1` launch/step) with `max_loss_drift = 1.49e-8`, `max_weight_drift = 3.19e-6`, `0` NaNs vs CPU golden oracle.
- **224-Seed Differential Compiler Fuzzer:** `224/224` random `.str` DAGs verified across formatter idempotence, typecheck, SSA IR, autodiff + remat, DAG fusion, PTX verification, real `cuLink*` CUBINs, and CPU-vs-GPU parity (`worst_cpu_gpu_err = 1.431e-5`).

---

## A Taste of Strata

### 1. Native Strata (`.str`) — Explicit Memory Hierarchy & Sub-Byte `t1.58`

```strata
// Packed t1.58 ternary FFN projection with compile-time shape algebra
// and register-sunk unpacking (from examples/train_tiny_lm.str)
fn tiny_lm_t158_ffn<B, T, D>(
    x_hbm: Tensor<bf16, [B * T, D], HBM>,
    w_hbm: Tensor<t1.58, [D, 4 * D], HBM>,
) -> Tensor<bf16, [B * T, 4 * D], HBM> {
    let x = load_reg(load_sram(x_hbm));
    let w = unpack<bf16>(load_reg(load_sram(w_hbm)));
    let y = silu(matmul(x, w));
    return store_hbm(store_sram(y));
}
```

### 2. Drop-In PyTorch Acceleration (`strata_torch`)

```python
import torch
import strata_torch
from strata_torch.nn import (
    StrataFlashAttention,
    StrataJaggedTernaryMoE,
    StrataGatedRecurrence,
    StrataChunkedCrossEntropy,
)
from strata_torch.optim import StrataFusedAdamW, StrataMuon

# Inspect live GPU ceilings & auto-plan DINOv3 micro-batching for available VRAM
profile = strata_torch.hw_profile()
plan = strata_torch.plan_vram_dinov3(depth=12, embed_dim=768, num_prototypes=65536)

# Or accelerate an existing PyTorch module with zero-copy Strata custom_ops
model = strata_torch.accelerate(model)
```

---

## Compiler Architecture

Strata enforces a strict one-way Cargo dependency DAG across **12 crates**. Every compiler, CLI, and LSP crate enforces `#![forbid(unsafe_code)]`, zero `todo!()`/`unimplemented!()`, and zero `unwrap()`/`expect()`/`panic!()` in library production code (audited CUDA/NCCL/C-ABI FFI is isolated strictly to `strata-runtime` and `strata-py`).

```mermaid
flowchart LR
    SRC[".str Source"] --> SYN["1. strata-syntax\nLexer, Pratt AST, fmt"]
    SYN --> TYP["2. strata-types\nShapes, t1.58/u2/fp4, Tiers, Jagged"]
    TYP --> IR["3. strata-ir\nTensorIR / TileIR / SchedIR + Verifier"]
    IR --> AD["4. strata-autodiff\nSymbolic VJP + STE + vram_cap Remat"]
    IR --> RF["5. strata-roofline\nA100 / H100 / B200 + Live HW Profile"]
    IR --> OPT["6. strata-opt\nUnpack Sinking, DAG Fusion, Superopt"]
    AD --> OPT
    RF --> OPT
    OPT --> CPU["7. strata-codegen-cpu\nGolden Numerical Oracle"]
    OPT --> PTX["8. strata-codegen-ptx\nPure-Rust PTX sm_75..sm_100a + Verifier"]
    PTX --> RT["9. strata-runtime\nDynamic CUDA/NCCL, Graphs, BPE, Safetensors"]
    CPU --> CLI["11. strata-cli\nstrata check|grad|roofline|emit-ptx|run|train|chat"]
    RT --> CLI
    RT --> PY["10. strata-py\nC-ABI cdylib -> strata_torch PyTorch Wheel"]
    RF --> LSP["12. strata-lsp\nZero-Dep JSON-RPC LSP + VS Code .vsix"]
```

| Layer | Crate / Directory | Responsibility |
|---:|---|---|
| 1 | [`crates/strata-syntax`](crates/strata-syntax) | Span-tracked lexer, Pratt parser, `ariadne` diagnostics, canonical idempotent `strata fmt`, `TMEM` & `Jagged` syntax |
| 2 | [`crates/strata-types`](crates/strata-types) | Canonical symbolic `DimExpr` algebra, `t1.58`/`u2`/`fp4`/`bf16`/`f32`/`i32`, `HBM`/`SRAM`/`TMEM`/`REG`, `Jagged`, `CollectiveOp` |
| 3 | [`crates/strata-ir`](crates/strata-ir) | Arena-backed SSA `TensorIR`, `TileIR`, `SchedIR`, strict mandatory verifiers, 8-family differential fuzzer |
| 4 | [`crates/strata-autodiff`](crates/strata-autodiff) | Pure `TensorIR -> TensorIR` symbolic reverse-mode VJP, STE sub-byte gradients, collective VJPs, `vram_cap` remat |
| 5 | [`crates/strata-roofline`](crates/strata-roofline) | Static A100/H100/B200 + live-probed roofline (`9000 TF/s` FP4, `256 KiB` TMEM, NVLink `600–1800 GB/s`, `[E0401]`/`[W0301–W0306]`) |
| 6 | [`crates/strata-opt`](crates/strata-opt) | Bit-unpack sinking, fusion, CSE/DCE, arbitrary-DAG GPU fusion planner, evolutionary TC superoptimizer, VRAM planner |
| 7 | [`crates/strata-codegen-cpu`](crates/strata-codegen-cpu) | Deterministic CPU golden oracle (`f32`/`bf16`/`f64`, SPMD collectives, `TileIR` interpreter) |
| 8 | [`crates/strata-codegen-ptx`](crates/strata-codegen-ptx) | Pure-Rust PTX 8.0–8.7 backend (`sm_75`–`sm_100a`), Tensor Core GEMM/FlashAttn-2/MoE/Recurrence/DINOv3/Hopper/Blackwell + in-tree PTX verifier |
| 9 | [`crates/strata-runtime`](crates/strata-runtime) | Dynamic `nvcuda`/`libcuda` & `nccl` FFI, `cuLink*` CUBIN verifier, CUDA Graphs, `hw-probe`, `superopt`, BPE tokenizer, streaming shards, `.safetensors`, KV-cache sampler |
| 10 | [`crates/strata-py`](crates/strata-py) | Zero-copy C-ABI `cdylib` powering [`python/strata_torch`](python/strata_torch) (`torch.library.custom_op`, `nn`, `optim`, `vision`) |
| 11 | [`crates/strata-cli`](crates/strata-cli) | `strata check \| fmt \| ir \| grad \| roofline \| opt \| emit-ptx \| run \| train \| chat \| sample \| tune \| hw-probe \| superopt \| bench` |
| 12 | [`crates/strata-lsp`](crates/strata-lsp) | Zero-dependency JSON-RPC 2.0 LSP server (`diagnostics`, `hover`, `definition`) + self-contained VS Code extension [`editors/vscode-strata`](editors/vscode-strata) |
| — | [`std/`](std) | Standard library in pure Strata: `std/nn.str`, `std/quant.str`, `std/optim.str`, `std/io.str` |
| — | [`examples/`](examples) | End-to-end `.str` & Python demos (`train_tiny_lm.str`, `train_shakespeare_gpu.str`, `custom_ssm_gpu.str`, `stress_100m_moe.str`, `moe_ep_distributed.str`, `train_dinov3_vision.py`) |
| — | [`bench/`](bench) & [`tools/`](tools) | PyTorch baselines, live Arena suites, headless A100/H100/B200 cloud runner (`tools/headless_cloud.py`), release packager (`tools/package_release.py`), 61-step gate (`tools/gate.py`) |

---

## Quickstart

### Prerequisites
- **Rust toolchain** (Edition 2024, `rustc >= 1.85`): installs cleanly with **zero C++, LLVM, or CUDA toolkit required** to build and run on CPU.
- **Optional NVIDIA GPU** (`sm_75`+ driver): unlocks live CUDA execution, `cuLink*` CUBIN verification, `strata hw-probe`, `strata superopt`, and `strata_torch` PyTorch acceleration.
- **Optional Python 3.10+ & PyTorch 2.4+**: for `strata_torch` and head-to-head Arena scripts.

### 1. Build & Run Strata Programs

```bash
# Build CLI, LSP server, and C-ABI PyTorch bridge
cargo build --release -p strata-cli -p strata-lsp -p strata-py

# Typecheck, emit verified TensorIR, differentiate with VRAM rematerialization, and run
cargo run -p strata-cli -- check examples/matmul.str
cargo run -p strata-cli -- run examples/matmul.str --device auto
cargo run -p strata-cli -- grad examples/train_tiny_lm.str --fn tiny_lm_step --vram-cap 1500

# Static hardware roofline analysis & pure-Rust PTX emission (sm_75 / sm_80 / sm_90 / sm_90a / sm_100a)
cargo run -p strata-cli -- roofline examples/train_tiny_lm.str --target a100 --dims B=8,T=2048,D=1024
cargo run -p strata-cli -- emit-ptx examples/matmul.str --target sm_90a --dims M=2048,K=2048,N=2048
cargo run -p strata-cli -- emit-ptx examples/matmul.str --target sm_100a --dims M=2048,K=2048,N=2048
```

### 2. Pretrain, Chat, Probe & Superoptimize on Live NVIDIA Silicon

```bash
# Probe live GPU HBM/L2/FP32/TC silicon ceilings & VRAM
strata hw-probe

# Evolve wave-quantized Tensor Core GEMM schedules with live cuLink* zero-spill pruning
strata superopt gemm_tc --dims M=2560,K=768,N=3072

# Pretrain a Sparse Ternary MoE LM on live GPU with BPE, grad-accum, GPU L2 clip & .safetensors resume
strata train --data examples/data/shakespeare_corpus.txt --vocab-size 384 --tokenizer target/bpe.json \
             --layers 2 --dim 128 --heads 4 --experts 4 --seq 32 --batch 4 --grad-accum 2 --grad-clip 1.0 \
             --lr 3e-3 --warmup 5 --steps 60 --save-checkpoint target/moe.safetensors

# Stream live tokens with persistent GPU KV-cache + t1.58 TwoBitFast decode
strata chat target/moe.safetensors --tokenizer target/bpe.json --prompt "ROMEO:\n" --tokens 64 --temperature 0.7
```

### 3. Build & Install `strata_torch` Wheel + VS Code Extension

```bash
# Build release binaries, PEP 427 strata_torch wheel (.whl), and VS Code extension (.vsix) into dist/
python tools/package_release.py

# Install the zero-copy PyTorch wheel and run live torch.autograd.gradcheck
pip install dist/strata_torch-*.whl
python python/strata_torch/test_strata_torch.py

# Install the self-contained VS Code extension (syntax + strata-lsp diagnostics/hover/goto/fmt)
code --install-extension dist/strata-lang-*.vsix
```

### 4. Headless Cloud Benchmarking (A100 / H100 / B200) & Verification Gate

```bash
# Turnkey cloud GPU benchmark suite (auto-scales 104M -> 406M LM and ViT-B/16 -> ViT-L/16 DINOv3)
python tools/headless_cloud.py --dry-run
python tools/headless_cloud.py

# Run the full 61-step verification gate (on CUDA hosts)
python tools/gate.py
```

---

## Documentation

- [`SPEC.md`](SPEC.md) — Canonical language grammar, type system, sub-byte bit-packing layouts, memory hierarchy rules, SSA IR invariants, and PTX kernel specifications.
- [`ROADMAP.md`](ROADMAP.md) — Milestone-by-milestone engineering log (Phase 0 through Milestone 37).
- [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md) — Complete live hardware benchmark tables vs PyTorch 2.6 + cuBLAS / SDPA.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Dependency DAG rules, compiler invariants, and verification workflows.
- [`SECURITY.md`](SECURITY.md) — Safety boundary and vulnerability reporting.

---

## License

Strata is dual-licensed under either of:

- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT))
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.
