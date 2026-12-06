<div align="center">

# Strata

**A standalone, pure-Rust, memory-hierarchy-aware, differentiable systems language & direct NVIDIA PTX super-compiler for frontier AI training and inference.**

[![CI](https://github.com/mikkel32/Strata/actions/workflows/ci.yml/badge.svg)](https://github.com/mikkel32/Strata/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/mikkel32/Strata?color=2ea44f)](https://github.com/mikkel32/Strata/releases/latest)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange?logo=rust)](Cargo.toml)
[![PTX](https://img.shields.io/badge/PTX%20Target-sm__75%20%E2%80%94%20sm__100a-76B900?logo=nvidia)](crates/strata-codegen-ptx)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

*115k LOC Pure Rust &bull; Zero C++/LLVM FFI &bull; Type-Enforced `HBM`/`SRAM`/`TMEM`/`REG` &bull; Sub-Byte `t1.58`/`u2`/`fp4`/`fp8` &bull; Native `.str` TC Megakernel Compiler &bull; Drop-In PyTorch `strata_torch`*

</div>

---

## What's New in Strata 8.0 (`v0.8.0` — Milestones 37–44)

Strata 8.0 completes **Total Roofline Warfare & Universal Super-Compiler** (verified across a **77-step live silicon gate**, **300-seed Tensor-Core differential fuzzer**, and **6 NVIDIA GPU architectures** `sm_75`/`sm_80`/`sm_89`/`sm_90`/`sm_90a`/`sm_100a` with `0` spills):

- **4 Mega-Scale Boss Fights on an 8.00 GiB GPU (M43):** Trains **`131.82M` ViT-B/16 DINOv3** **`2.02×` faster & `2.18×` lower VRAM** (`202.3 ms` / `2.67 GiB`), fits **2× batch (`B=16`, 160 crops)** in `2.81 GiB`, trains a **`~1.0B` live-parameter `24L ViT-L/16` DINOv3** in `4.10 GiB`, runs **`1024×1024` High-Res Gram Anchoring** (`16,404` tokens) in `2.47 GiB` (all 3 OOM in PyTorch 2.6), and trains **`111.3M` ConvNeXt-V2-Base DINOv3** **`2.29×` faster & `1.61×` less VRAM**.
- **Strict No-Cheat 350-Step Time-to-Target-Quality Proof (M44):** From **100% identical Step-0 weights** and an identical 350-step batch/crop/augmentation/mask stream, Strata 8.0 reaches target SSL representation quality **`26.48×` faster (`0.322 s` vs `8.527 s`)** and finishes all 350 steps **`14.49×` faster (`2.03 s` vs `29.42 s`)** at `1.44×` lower VRAM while matching/beating final accuracy (`Linear 92.7% vs 92.7%`, `PatchLoc +0.765 vs +0.753`).
- **FlashAttention-4 (`D=64..128` Universal) & Super-Fused ViT Blocks (M38):** Bit-exact `vote.sync.any.pred` conditional softmax rescaling, zero-copy packed-QKV stride (`3*H*D`), register-resident `Q`, single-pass `Bias+LayerScale+Philox DropPath+Residual+LayerNorm`, and `2`-CTA/SM `128×128` TC `FC1+Bias+GELU` beating cuBLAS+GELU (`1.06×`).
- **True Native `.str` Tensor-Core Megakernel Compiler (M39):** Zero Rust model bypasses — compiles pure `.str` `8L DINOv3 ViT-B/16` (`1.24×–1.35×` faster) and `Hybrid t1.58 MoE + Recurrence` (`4.89×–5.09×` faster) end-to-end through `TensorIR -> strata-autodiff (ForLoop checkpointing) -> tc_fusion -> 0-spill CUBIN -> CUDA Graph`, stress-tested by a **300-seed TC differential fuzzer (`300/300` passed)**.
- **Zero-Fragmentation Memory Engine (M40):** Single-slab static-lifetime `VramArena` (`0.000%` frag, `0` runtime allocs), pinned-host double-buffered `AsyncPrefetcher` (`100.0%` H2D latency hidden), and bitwise-lossless (`0.000e0` drift) 1-/2-layer-ahead `AsyncActivationOffloader` (`12.0×` activation VRAM reduction).
- **Multi-Architecture Mastery & Real FP8 (M41):** Super-fused NHWC **ConvNeXt-V2** (`7×7` halo-tiled SRAM DWConv+LN & recomputed Bias+GELU+GRN: **`2.82×–2.98×` faster & `4.13×–4.23×` less VRAM**), first-class delayed-scaling **`fp8_e4m3` / `fp8_e5m2`** (`sm_89`/`sm_90`/`sm_100a` `mma.sync.m16n8k32` + `amax` 0-spill CUBINs), and **104M Hybrid Sparse Ternary MoE LM Turbo** (**`22,022.6 tok/s` = `17.33×` faster than PyTorch 2.6**).
- **L2-Pinned Persistent Megakernel v2 & Overlapped FSDP2/ZeRO-2 (M42):** SM-pinned work queues with `.gpu` acquire-release scoreboards (**`3.98×` faster** than 48 launches on a 16-layer DAG), high-priority CUDA stream overlapped `all_gather`/`reduce_scatter` (**`1.33×–1.59×` overlap speedup, `0.00e0` drift**), and `strata roofline --world-size N --nvlink`.
- **Block-Scaled Q16 AdamW+EMA & Built-In Roofline Profiler (M43–M44):** `49.9%` optimizer state VRAM savings with `4.74e-6` 20-step FP64 parity (**`2.31×` faster** than PyTorch `AdamW(fused=True)+_foreach`), plus `strata profile` and `strata_torch.profile()` live hardware roofline & `<45%` stall diagnostics.

---

## Live Silicon Scoreboard vs PyTorch 2.6 (`cu124`) + NVIDIA cuBLAS / SDPA

Every number below was **measured live on identical GPU hardware and tensors** via NVIDIA hardware CUDA events (`cuEventElapsedTime` / `torch.cuda.Event`), against PyTorch `2.6.0+cu124`'s fastest native FP16 Tensor Core / SDPA / cuBLAS / `AdamW(fused=True)` / `torch._foreach_lerp_` paths. **Zero estimates, zero extrapolations, zero Python-loop strawman baselines.** Full scoreboards and JSON results live in [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md).

> **Testbed:** NVIDIA GeForce RTX 2070 SUPER (`sm_75`, 40 SMs, 8.00 GiB VRAM; empirically probed ceilings: **`32.27 TFLOP/s`** TC, **`7.98–9.06 TFLOP/s`** FP32, **`377.0 GB/s`** HBM, **`1,476 GB/s`** L2). Cross-target `sm_75`, `sm_80`, `sm_89`, `sm_90`, Hopper `sm_90a` (`wgmma`+TMA), and Blackwell `sm_100a` (`tcgen05`+`TMEM`+`mxf4`) PTX kernels compile via real NVIDIA in-driver `ptxas` (`cuLink*`) into genuine ELF64 CUBINs with **`0` stack & `0` spills**.

### 1. Four Mega-Scale Boss Fights on an 8.00 GiB GPU (`bench/results/m43_boss_fights.json`)

| Boss Fight | Model & Workload | Strata 8.0 (Live) | Peak VRAM | PyTorch 2.6 Native FP16 | Verified Outcome |
|---|---|---:|---:|---|---|
| **Boss Fight A1** | `131.82M` ViT-B/16 DINOv3 (`B=8`, 80 crops, 65k DINO+iBOT+KoLeo+Gram) | **`202.31 ms`** (`39.54 img/s`, **`67.7%` TC**) | **`2,730.4 MiB`** | `408.52 ms` (`19.58 img/s`, `5,961.7 MiB`) | **`2.02×` faster & `2.18×` less VRAM (`-3,231 MiB`)** |
| **Boss Fight A2** | `131.82M` ViT-B/16 DINOv3 (`B=16`, 160 crops) | **`499.66 ms`** (`320.2 crops/s`) | **`2,881.4 MiB`** | **OOM** (`7,357.1 MiB` before OOM) | **2× batch in `2.81 GiB`; PyTorch OOMs** |
| **Boss Fight B** | `303.15M` Backbone / **`1,003.85M` Live Params** `24L ViT-L/16` DINOv3 | **`965.21 ms`** (`loss 23.25->22.92`) | **`4,194.4 MiB`** | **OOM** (`7,316.0 MiB` before OOM) | **`~1.0B` live-param DINOv3 in `4.10 GiB`; PyTorch OOMs** |
| **Boss Fight C** | High-Res `1024×1024` (`B=4, N=4,096` patches/crop = `16,404` tok) + Gram | **`1,102.02 ms`** (`1024px` Gram `+48.1 MiB`) | **`2,526.0 MiB`** | **OOM** (`7,499.1 MiB` before OOM) | **Zero-Mat `1024px` Gram in `2.47 GiB`; PyTorch OOMs** |
| **Boss Fight D** | `111.31M` ConvNeXt-V2-Base DINOv3 (`2G+8L = 20` crops, CUDA Graph) | **`104.75 ms`** (NHWC super-fused) | **`2,880.1 MiB`** | `240.05 ms` (`4,623.5 MiB`, AMP) | **`2.29×` faster & `1.61×` less VRAM (`-1,743 MiB`)** |

### 2. Strict Identical-Weight 350-Step Time-to-Target-Quality Proof (`bench/results/m44_time_to_quality.json`)

| Metric (350 Identical Steps, Zero Labels, Verified Step-0 Weight Parity) | PyTorch 2.6 (`FP16+SDPA+AdamW(fused)+_foreach`) | Strata 8.0 (`Exact FP16/FP32-acc + Graph`) | Verified Delta / Gain |
|---|---:|---:|---|
| **Time to Target (`kNN>=75%, Lin>=80%, Loc>=+0.65`)** | `8.527 s` (`@step 100`) | **`0.322 s` (`@step 50`)** | **`26.48×` faster Time-to-Quality** |
| **Total 350-Step GPU Wall-Clock Time** | `29.416 s` (`84.05 ms/step`) | **`2.030 s` (`5.80 ms/step`)** | **`14.49×` faster** |
| **Peak Training VRAM** | `239.9 MiB` | **`166.2 MiB`** | **`1.44×` less VRAM** |
| **Final Frozen Linear Probe / Dense PatchLoc / `[CLS]` EffRank** | `92.7%` / `+0.753` / `12.35` | **`92.7%`** / **`+0.765`** / **`12.47`** | **Exact linear match, higher PatchLoc & EffRank** |

### 3. 8-Category No-Strawman SOTA Cage Match (`bench/results/m44_sota_cage_match.json`)

| # | Category / Workload | Strata 8.0 (Live) | Probed Roofline % | PyTorch 2.6 Native Vectorized | Speedup & VRAM Ratio |
|---|---|---:|---:|---|---|
| 1a | Skinny Split-K `64×4096×1024` TC GEMM | **`0.052 ms`** | `47.0%` HBM (`177 GB/s`) | `0.067 ms` (cuBLAS) | **`1.30×` faster than cuBLAS** |
| 1b | Super-Fused ViT `LS+DropPath+Res+LN` (`5840×768` F+B) | **`0.482 ms`** | `49.3%` HBM (`186 GB/s`) | `1.294 ms` (native AMP) | **`2.68×` faster** |
| 1c | Super-Fused ViT MLP (`5840×768->3072->768` F+B) | **`6.392 ms`** (`25.87 TF/s`) | **`80.2%` TC** | `6.339 ms` (`86.0` vs `42.8 MiB`) | **Matches cuBLAS & `2.01×` less saved-act VRAM** |
| 2a | FA4 Varlen 2D-RoPE `D=64, H=12` (`5,840` tokens) | **`0.246 / 1.046 ms`** | — | `3.298 / 8.137 ms` (SDPA+vec RoPE) | **`13.40×` Fwd / `7.78×` Fwd+Bwd** |
| 2b | FA4 Varlen 2D-RoPE `D=80 / 96 / 128` (`5,840` tokens) | **`0.612 / 0.537 / 0.553 ms`** Fwd | — | `3.043 / 3.176 / 3.411 ms` Fwd | **`4.97× / 5.92× / 6.17×` Fwd (`3.54–4.28×` F+B)** |
| 3 | 65,536-Proto iBOT + 3-Iter Sinkhorn (`N=1024, D=256`) | **`8.595 ms`** (`82.5 MiB`) | `49.5%` TC (`15.99 TF/s`) | `42.619 ms` (`1,634.0 MiB`) | **`4.96×` faster & `19.80×` less VRAM** |
| 4a | 512px Zero-Mat `128×128` TC Gram (`B=16, N=1024`) | **`4.184 ms`** (`48.1 MiB`) | `57.3%` TC (`18.48 TF/s`) | `13.108 ms` (`608.1 MiB`) | **`3.13×` faster & `12.65×` less VRAM** |
| 4b | 1024px Zero-Mat `128×128` TC Gram (`B=4, N=4096`) | **`14.082 ms`** (`48.1 MiB`) | **`68.0%` TC** (`21.96 TF/s`) | `35.583 ms` (`2,144.1 MiB`) | **`2.53×` faster & `44.61×` less VRAM** |
| 5 | Single-Pass `85.67M` AdamW+Clip+EMA+Repack (`FP32` / `Q16`) | **`11.904 / 9.658 ms`** | **`68.7% / 75.3%` HBM** | `22.264 ms` (`AdamW(fused)+_foreach`) | **`1.87×` (FP32) / `2.31×` (Q16) faster** |
| 6 | ConvNeXt-V2 Stage-1 NHWC (`3L × [16, 56, 56, 128]` F+B) | **`21.734 ms`** (`400.5 MiB`) | — | `61.233 ms` (`1,652.9 MiB`, AMP) | **`2.82×` faster & `4.13×` less VRAM** |
| 7 | Pure `.str`-Compiled Native `8L ViT-B/16` / `Hybrid MoE` | **`25.90 / 3.29 ms`** | — | `32.19 / 16.09 ms` (FP16+SDPA) | **`1.24× / 4.89×` faster & `1.21× / 1.11×` less VRAM** |
| 8a | `104.12M` Hybrid Sparse Ternary MoE LM (100 steps live) | **`22,022.6 tok/s`** (`4.65 s`) | — | `1,270.8 tok/s` (`80.58 s`) | **`17.33×` faster** (`loss 10.44->1.96`, `-126 MiB`) |
| 8b | L2-Pinned Megakernel v2 (`16L`, `1,920` tasks) / FSDP2 Overlap | **`0.149 ms`** / **`0.771 ms`** | — | `0.593 ms` (48 launches) / `1.227 ms` | **`3.98×` megakernel / `1.59×` overlap (`0.00e0` drift)** |
| 8c | Zero-Frag `VramArena` / `AsyncPrefetcher` / 24L Offload | **`0.000%` frag, `0` allocs** | **`100.0%` H2D hidden** | `48.0 MiB` -> `4.0 MiB` (`12.0×`) | **`0.000e0` bitwise-exact 24L offload** |

### 4. Core LLM, Sub-Byte `t1.58`, Sparse MoE & Recurrence Benchmarks (`bench/ARENA_REPORT.md`)

- **Crown Jewel `Jagged + t1.58 TwoBitFast + MMA` MoE (`T=1024, D=1024, H=2048, E=16`, Zipf):** `0.502 ms` (`17.12 TFLOP/s`) vs PyTorch `2.296 ms` = **`4.57×` faster & `16×` smaller weights**.
- **Sub-1.58-Bit `BitcosSparse` TC MoE (`50%/70%` sparsity):** `0.643 ms` at `1.516 / 1.316 bpw` (`6.06 / 5.26 MiB` W vs `64.0 MiB` FP16) = **`1.71×` faster & `10.6×–12.2×` smaller weights**.
- **Decode `t1.58 TwoBitFast` Linear (`16×4096×4096`):** `0.068 ms` (`4.38 MiB`) vs cuBLAS FP16 `0.150 ms` / int8 `0.425 ms` = **`2.21×` faster than cuBLAS, `6.25×` faster than int8, `7.4×` less VRAM**.
- **Fused SRAM Chunked Gated Linear Recurrence (`B=8, T=1024, H=8, D=64`, 9× TC Bwd):** `0.302 / 0.633 ms` vs PyTorch `176.9 / 1,670.3 ms` = **`586×` Fwd / `2,638×` Bwd faster, `33×` less VRAM**.
- **Compiler Correctness Proofs:** **300/300** adversarial TC fuzzer seeds (`worst_fwd_err = 1.10e-5`, `worst_bwd_err = 1.53e-5`), **1,000-step** CUDA-Graph drift proof (`max_loss_drift = 1.49e-8`, `0` NaNs), and real NVIDIA `ptxas` ELF64 CUBINs across `sm_75`, `sm_80`, `sm_89` (Ada FP8), `sm_90`, Hopper `sm_90a`, and Blackwell `sm_100a` with **`0` spills**.

---

## A Taste of Strata

### 1. Native Strata (`.str`) — Memory-Tier-Typed, Differentiable, TC-Compiled

```strata
// Packed t1.58 ternary FFN projection with symbolic shape algebra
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

See [`examples/dinov3_block_native.str`](examples/dinov3_block_native.str) and [`examples/hybrid_moe_block_native.str`](examples/hybrid_moe_block_native.str) for complete Transformer & Sparse Ternary MoE blocks compiled directly from `.str` to zero-spill Tensor Core CUBINs + hardware CUDA Graphs with zero Rust model bypasses.

### 2. Drop-In PyTorch Acceleration, Memory Engine & Roofline Profiler (`strata_torch`)

```python
import strata_torch
from strata_torch.nn import StrataFlashAttention, StrataJaggedTernaryMoE, StrataChunkedCrossEntropy
from strata_torch.vision import StrataDINOv3Trainer, StrataConvNeXtV2DINOv3Trainer
from strata_torch.optim import StrataFusedAdamW, StrataMuon

# Compile any pure .str graph directly into a PyTorch autograd Function (TC fusion + CUDA Graph)
fn = strata_torch.compile_autograd("examples/dinov3_block_native.str", fn_name="dinov3_block_fwd")

# Probe live silicon ceilings, auto-plan VRAM/offload, and profile per-kernel roofline & stalls
hw = strata_torch.hw_profile()
plan = strata_torch.plan_vram_dinov3(depth=24, embed_dim=1024, num_prototypes=65536)
with strata_torch.profile(name="step") as prof:
    loss = trainer.step_graph(images)
print(prof.format_table())
```

---

## Compiler Architecture

Strata enforces a strict one-way Cargo dependency DAG across **12 crates** (~115k LOC pure Rust). Every compiler, CLI, and LSP crate enforces `#![forbid(unsafe_code)]`, zero `todo!()`/`unimplemented!()`, and zero `unwrap()`/`expect()`/`panic!()` in library production code (audited CUDA/NCCL/C-ABI FFI is isolated strictly to `strata-runtime` and `strata-py`).

```mermaid
flowchart LR
    SRC[".str Source"] --> SYN["1. strata-syntax\nLexer, Pratt AST, fmt"]
    SYN --> TYP["2. strata-types\nShapes, t1.58/u2/fp4/fp8, Tiers, Jagged"]
    TYP --> IR["3. strata-ir\nTensorIR / TileIR / SchedIR + Verifier"]
    IR --> AD["4. strata-autodiff\nVJP + STE + ForLoop Remat"]
    IR --> RF["5. strata-roofline\nA100/H100/B200 + NVLink + Live HW"]
    IR --> OPT["6. strata-opt\nTC Fusion, Superopt, VRAM Planner"]
    AD --> OPT
    RF --> OPT
    OPT --> CPU["7. strata-codegen-cpu\nGolden Numerical Oracle"]
    OPT --> PTX["8. strata-codegen-ptx\nPure-Rust PTX sm_75..sm_100a + Verifier"]
    PTX --> RT["9. strata-runtime\nCUDA/NCCL, Graphs, Arena, Offload, Profiler"]
    CPU --> CLI["11. strata-cli\nstrata check|grad|roofline|emit-ptx|run|train|profile"]
    RT --> CLI
    RT --> PY["10. strata-py\nC-ABI cdylib -> strata_torch PyTorch Wheel"]
    RF --> LSP["12. strata-lsp\nZero-Dep JSON-RPC LSP + VS Code .vsix"]
```

| Layer | Crate / Directory | Responsibility |
|---:|---|---|
| 1 | [`crates/strata-syntax`](crates/strata-syntax) | Span-tracked lexer, Pratt parser, `ariadne` diagnostics, canonical `strata fmt`, `TMEM`/`Jagged`/`fp8_e4m3`/`fp8_e5m2` syntax |
| 2 | [`crates/strata-types`](crates/strata-types) | Canonical symbolic `DimExpr` algebra, `t1.58`/`u2`/`fp4`/`fp8_e4m3`/`fp8_e5m2`/`bf16`/`f32`/`i32`, `HBM`/`SRAM`/`TMEM`/`REG`, `Jagged`, `CollectiveOp` |
| 3 | [`crates/strata-ir`](crates/strata-ir) | Arena-backed SSA `TensorIR`, `TileIR`, L2-affinity `SchedIR`, exhaustive mandatory verifiers, 8-family + 300-seed TC differential fuzzers |
| 4 | [`crates/strata-autodiff`](crates/strata-autodiff) | Pure `TensorIR -> TensorIR` symbolic reverse-mode VJP, STE sub-byte gradients, collective VJPs, `ForLoop` boundary & `vram_cap` remat |
| 5 | [`crates/strata-roofline`](crates/strata-roofline) | A100/H100/B200 + live-probed silicon roofline (`9000 TF/s` FP4, `256 KiB` TMEM, NVLink `600–1800 GB/s`, FSDP2/ZeRO-2 overlap `[W0306]`) |
| 6 | [`crates/strata-opt`](crates/strata-opt) | Bit-unpack sinking, arbitrary-DAG & compiler-synthesized TC fusion (`tc_fusion`), evolutionary superoptimizer, VRAM/offload planner |
| 7 | [`crates/strata-codegen-cpu`](crates/strata-codegen-cpu) | Deterministic CPU golden oracle (`f32`/`bf16`/`f64`, FP8 delayed-scaling, SPMD collectives, `TileIR` interpreter) |
| 8 | [`crates/strata-codegen-ptx`](crates/strata-codegen-ptx) | Pure-Rust PTX 8.0–8.7 backend (`sm_75`–`sm_100a`): FA4 `D=64..128`, TC `mma.sync`, ConvNeXt-V2 NHWC, FP8 `m16n8k32`, L2-pinned megakernel v2, Q16 AdamW+EMA, Hopper `wgmma`+TMA, Blackwell `tcgen05`+`TMEM`+`mxf4`, strict PTX verifier |
| 9 | [`crates/strata-runtime`](crates/strata-runtime) | Dynamic `nvcuda`/`libcuda` & `nccl` FFI, `cuLink*` CUBIN verifier, CUDA Graphs, `VramArena`, `AsyncPrefetcher`, LIFO `AsyncActivationOffloader`, `Fsdp2Zero2Engine`, `RooflineProfiler`, BPE tokenizer, streaming shards, `.safetensors`, KV-cache sampler |
| 10 | [`crates/strata-py`](crates/strata-py) | Zero-copy C-ABI `cdylib` powering [`python/strata_torch`](python/strata_torch) (`ops`, `ops_vision`, `nn`, `optim`, `vision`, `memory`, `profiler`) |
| 11 | [`crates/strata-cli`](crates/strata-cli) | `strata check \| fmt \| ir \| grad \| roofline \| opt \| emit-ptx \| run \| train \| chat \| sample \| tune \| hw-probe \| superopt \| profile \| bench` |
| 12 | [`crates/strata-lsp`](crates/strata-lsp) | Zero-dependency JSON-RPC 2.0 LSP server (`diagnostics`, `hover`, `definition`) + self-contained VS Code extension [`editors/vscode-strata`](editors/vscode-strata) |
| — | [`std/`](std), [`examples/`](examples), [`bench/`](bench), [`tools/`](tools) | Pure-Strata stdlib (`nn`, `quant`, `optim`, `io`), native `.str` & Python demos, SOTA Cage Match & Boss Fight suites, headless A100/H100/B200 cloud runner (`tools/headless_cloud.py`), release packager (`tools/package_release.py`), 77-step verification gate (`tools/gate.py`) |

---

## Quickstart

### Prerequisites
- **Rust toolchain** (Edition 2024, `rustc >= 1.85`) — builds and runs on CPU with **zero C++, LLVM, or CUDA toolkit required**.
- **Optional NVIDIA GPU** (`sm_75`+ driver) — enables live CUDA execution, real `cuLink*` CUBIN checks, `strata hw-probe`, `strata superopt`, `strata profile`, and `strata_torch`.
- **Optional Python 3.10+ & PyTorch 2.4+** — for `strata_torch` and live Arena / Boss Fight suites.

### 1. Build & Run Strata Programs

```bash
# Build CLI, LSP server, and C-ABI PyTorch bridge
cargo build --release -p strata-cli -p strata-lsp -p strata-py

# Typecheck, emit verified TensorIR, differentiate with VRAM remat, and execute
cargo run -p strata-cli -- check examples/dinov3_block_native.str
cargo run -p strata-cli -- run examples/matmul.str --device auto
cargo run -p strata-cli -- grad examples/train_tiny_lm.str --fn tiny_lm_step --vram-cap 1500

# Roofline + NVLink overlap analysis & direct PTX emission (sm_75 / sm_80 / sm_89 / sm_90 / sm_90a / sm_100a)
cargo run -p strata-cli -- roofline examples/moe_ep_distributed.str --fn ep_moe_distributed_loss --target h100 --world-size 4 --nvlink
cargo run -p strata-cli -- emit-ptx examples/matmul.str --target sm_89 --dims M=2048,K=2048,N=2048
cargo run -p strata-cli -- emit-ptx examples/matmul.str --target sm_100a --dims M=2048,K=2048,N=2048
```

### 2. Probe, Superoptimize, Profile & Pretrain on Live NVIDIA Silicon

```bash
# Probe real silicon HBM/L2/FP32/TC ceilings & VRAM
strata hw-probe

# Evolve wave-quantized Tensor Core GEMM schedules with live cuLink* zero-spill pruning
strata superopt gemm_tc --dims M=2560,K=768,N=3072

# Profile any .str kernel live with per-kernel ms, cuLink* register/occupancy & <45% stall hints
strata profile examples/matmul.str --fn matmul_silu_bf16 --dims M=2048,K=2048,N=2048

# Pretrain & chat with a Sparse Ternary MoE LM (BPE, grad-accum, GPU L2 clip, .safetensors resume)
strata train --data examples/data/shakespeare_corpus.txt --vocab-size 384 --tokenizer target/bpe.json \
             --layers 2 --dim 128 --heads 4 --experts 4 --seq 32 --batch 4 --grad-accum 2 --grad-clip 1.0 \
             --lr 3e-3 --warmup 5 --steps 60 --save-checkpoint target/moe.safetensors
strata chat target/moe.safetensors --tokenizer target/bpe.json --prompt "ROMEO:\n" --tokens 64 --temperature 0.7
```

### 3. Install `strata_torch` Wheel & VS Code Extension

```bash
# Build release binaries, PEP 427 strata_torch wheel (.whl), and self-contained VS Code .vsix into dist/
python tools/package_release.py

# Install the zero-copy PyTorch wheel and verify live torch.autograd.gradcheck
pip install dist/strata_torch-0.8.0-*.whl
python python/strata_torch/test_strata_torch.py

# Install the VS Code extension (syntax + strata-lsp diagnostics, hover roofline, goto-def, fmt)
code --install-extension dist/strata-lang-0.8.0.vsix
```

### 4. Reproduce Benchmarks, Cloud A100/H100/B200 Runs & 77-Step Gate

```bash
# Reproduce the 4 Mega-Scale Boss Fights, 350-Step Time-to-Quality Proof & 8-Category SOTA Cage Match
python bench/suites/race_m43_boss_fights.py
python bench/time_to_quality_dinov3.py
python bench/sota_cage_match.py

# Turnkey headless cloud runner (A100 / H100 / B200; auto-detects torch.compile, triton, flash_attn, torchrun)
python tools/headless_cloud.py --dry-run
python tools/headless_cloud.py

# Full 77-step live silicon verification gate
python tools/gate.py
```

---

## Documentation

- [`SPEC.md`](SPEC.md) — Canonical language grammar, type system, bit-packing & FP8 layouts, memory hierarchy rules, SSA IR invariants, and PTX kernel contracts.
- [`ROADMAP.md`](ROADMAP.md) — Complete milestone engineering log from Phase 0 through Milestone 44.
- [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md) — Full Strata 8.0 No-Cheat Live Silicon Scoreboard vs PyTorch 2.6 + cuBLAS / SDPA.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Dependency DAG rules, compiler invariants, and verification workflows.
- [`SECURITY.md`](SECURITY.md) — Safety boundary and vulnerability reporting.

---

## License

Strata is dual-licensed under either of:

- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT))
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.
