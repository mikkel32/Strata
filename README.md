<div align="center">

# Strata

**A standalone, pure-Rust, memory-hierarchy-aware, differentiable systems language, direct NVIDIA PTX super-compiler, and zero-dependency inference/serving engine for frontier AI.**

[![CI](https://github.com/mikkel32/Strata/actions/workflows/ci.yml/badge.svg)](https://github.com/mikkel32/Strata/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/mikkel32/Strata?color=2ea44f)](https://github.com/mikkel32/Strata/releases/latest)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange?logo=rust)](Cargo.toml)
[![PTX](https://img.shields.io/badge/PTX%20Target-sm__75%20%E2%80%94%20sm__100a-76B900?logo=nvidia)](crates/strata-codegen-ptx)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

*150k LOC Pure Rust &bull; 13 Crates &bull; Zero C++/LLVM FFI &bull; `HBM`/`SRAM`/`TMEM`/`REG` &bull; `t1.58`/`u2`/`fp4`/`fp8`/`fwht` &bull; `strata-serve` OpenAI+Anthropic Server &bull; Drop-In PyTorch `strata_torch`*

</div>

---

## What's New in Strata 9.0 — Project HYPERION (`v0.9.0`, Milestones 45–54)

Strata 9.0 delivers **Cross-Arch Cloud Silicon Mastery (Live NVIDIA L4 `sm_89` + CUDA 13.0)**, **Novel Mathematical Compression & `O(1)` VRAM Training**, **Production GGUF/SafeTensors Packing & Pure-Rust Serving (`strata-serve`)**, and the **500+ TPS Qwen4-35B-A3B Inference Singularity** — verified across a **98-step live silicon gate**, **6 NVIDIA GPU architectures** (`sm_75`/`sm_80`/`sm_89`/`sm_90`/`sm_90a`/`sm_100a`, `0` stack / `0` spills), and static **Apple M6 Metal-4** roofline modeling:

- **500+ TPS Qwen4-35B-A3B Crucible on 8 GB VRAM (M49–M51, M53):** Live 40-layer Qwen4-35B-A3B (`D=2048, E=256 top-8+1, V=248,320`) hits **`515.1–542.4 tok/s`** (`DFlash 2 W=8` Code) and **`552.5–578.4 tok/s`** (`Prompt-Lookup W=16`) single-stream in `0.870 GiB` VRAM, **`21,984 tok/s`** (`16L B=32` Batched TC), **`4,160–4,274 tok/s`** (`16L` Single-Launch Persistent W4A16 Megakernel, `26.7×` vs PyTorch Eager), **`0.710–0.749 ms`** on the `248,320`-vocab fused Split-V GPU sampler (**`96.8%` physical GDDR6**, `4.40×–4.81×` vs PyTorch), **`42.31–46.23 us/L`** Roofline W4A16/W5A16 Decode-MoE (**`84.7–93.7%` HBM**, `6.09×–6.18×` vs PyTorch), **`137.9×`** Gated DeltaNet with **`2.13–3.04 us` `0.00e0` bitwise rollback**, **`O(1)` `1,048,576`-context** NVFP4 QSA Flash-Decode (`8/8` deep needles), `0-VRAM` Layer-2 Engram prefetcher, and **`3.72×`** zero-swap 40L Heterogeneous GPU Hot-LRU + Multi-Core AVX2+FMA CPU cold-expert engine (`0.00 MiB` PCIe weight traffic).
- **5/5 Zero-Quality-Sacrifice Audit (M53-D):** `0.00e0` bitwise `strata-zip` rANS BF16 (`1.45×` lossless), `0.00e0` 32-cycle DeltaNet rollback, `64/64 (100%)` greedy speculative parity (MTP/DFlash2/Tree/Prompt-Lookup), calibrated **`KL = 0.001528 < 0.015`** (`1.60×` lower than naive W4 via FWHT + 5-bit `down_proj`), and **`8/8 (100%)`** deep needle retrieval across `128K–1,048,576` context.
- **Pure-Rust Checkpoints, Packer & Serving (`crates/strata-serve`, `strata pack`, M52):** Unified single/sharded HuggingFace `safetensors` + `GGUF` v2/v3 (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`) loader packing into 64B-aligned `.stpk` (`6.27×`) + `.engram` shards, plus `#![forbid(unsafe_code)]` HTTP/1.1 + SSE server implementing OpenAI `/v1/chat/completions` & Anthropic `/v1/messages` with a Hybrid Radix Prefix Cache (`2,354×–3,189×` warm TTFT `0.73–0.78 ms`, `32/32` greedy parity, `0 B` leak across 64 concurrent SSE streams).
- **Novel Math & `O(1)` VRAM Training (M47–M48, M53-C):** First-class `Op::Fwht` (`fwht(x, 32|64|128)` — `5.12×` FP8 outlier MSE cut), in-register lossless GPU rANS (`strata-zip`), `< 1.1` bpw `Strata-BasisMoE` (`0.8125–1.00 bpw`, `cos = 0.9998`), Exact Bit-Reversible Coupling Autodiff (`4.0 MiB` flat `O(1)` activation VRAM = `95.5×` smaller at 32L, `0.00e0` 24L inverse), Power-Law 8-Bit Philox-SR AdamW/Muon (`3.94×` state savings, beats FP32 `val_ppl`), **live `566.49M`-param training inside `5.327 GiB` on 8 GB VRAM (`1,660–1,709 tok/s`, 0 OOM)**, and upgraded Strata 9.0 `~98.6M` Hybrid LM (**`10,972 tok/s`, `1.74×` faster & `2.18×` lower VRAM**).
- **Live Cloud NVIDIA L4 (`sm_89`, CUDA 13.0) + L2 Persistence + Block-Scaled FP8 + FA4 + Vectorized ConvNeXt-V2 (M45–M46, M54):** Proved live on cloud L4 (`15/15` Rust suites, `1.07×` faster than cuBLAS on raw `4096³` BF16, beats Linux `torch.compile(max-autotune)` / Triton `3.8.0` on 12L ViT-B/16 `1.065×`, 65k iBOT `1.99×`, 1024px Gram `1.55×`, Skinny Split-K `3.78×`, plus real-data `288.73M` MoE LM `val_ppl 37,853 -> 137.3` & `131.82M` CIFAR-10 DINOv3); added hardware L2 Cache Persistence (`strata_torch.L2PinPlan`), fine-grained `1×128`/`128×128` Block-Scaled FP8 (`11.8×` outlier MSE cut, 0-spill 6-arch CUBINs), 2-stage `cp.async` atomic-free Dense Causal FA4 (`1.50×` vs SDPA), vectorized `h2`/`h4` ConvNeXt-V2 (`4.44×` faster & `4.22×` less VRAM vs Meta AMP), and `strata roofline --target m6-32gb` (Apple M6 Metal-4).

---

## Live Silicon Scoreboard (Project HYPERION + Cloud L4 + Strata 8.0)

Every performance number in the live tables below was **measured directly on real GPU hardware** via hardware CUDA events (`cuEventElapsedTime` / `torch.cuda.Event`), against PyTorch's fastest native FP16/BF16 Tensor Core, SDPA, cuBLAS, `AdamW(fused=True)`, `_foreach`, and Linux `torch.compile(mode="max-autotune")` (Triton `3.8.0`) paths. **Zero fabricated numbers.** Full scoreboards and raw JSON evidence live in [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md) and [`bench/CLOUD_ARENA_REPORT.md`](bench/CLOUD_ARENA_REPORT.md).

### 1. Project HYPERION Live Crucibles (`RTX 2070 SUPER 8 GB, sm_75`, `bench/results/m45..m53*.json`)

| Milestone / Crucible | Workload | Strata 9.0 (Live Measured) | Baseline / Reference (Live) | Verified Outcome |
|---|---|---:|---|---|
| **M53 Qwen4 40L Crucible** | 40L Qwen4-35B-A3B (`D=2048, E=256 top-8+1, V=248K`, `0.87 GiB`) | **`515.1–542.4 tok/s`** (`DFlash2 W=8`) \| **`552.5–578.4`** (`Lookup`) | `>= 500 TPS` Single-Stream Gate (`W=1`: `189.7`) | **500+ TPS live on 8 GB (`16L B=32`: `21,984 tok/s`, `8/8` greedy parity)** |
| **M51 Persistent Megakernel** | Single-Launch 16L W4A16 Megakernel (PTX 7.0 acq/rel, 0 memset) | **`233.9–240.4 us`** (**`4,160–4,274 tok/s`**) | PyTorch Graph `797.4 us` (Eager `6,284 us`) | **`3.32×` vs Graph / `26.7×` vs Eager**, `3.40e-5` parity |
| **M50 248K Fused Sampler** | 248,320-Vocab Split-V W4A16 LM Head + Exact GPU Sampler | **`0.710–0.749 ms`** (**`96.8%` GDDR6**) | PyTorch FP16 `3.29–3.42 ms` (`2.71–2.86 ms` Graph) | **`4.40×–4.81×` vs full-vocab (`3.62×–4.04×` vs Graph)** |
| **M50 Roofline Decode-MoE** | W4A16/W5A16 (`5-bit down_proj`) Decode-MoE + Expert-Union | **`42.31–46.23 us/L`** (**`84.7–93.7%` HBM**) | PyTorch FP16 `285.5–293.8 us` | **`6.09×–6.18×` faster**, `M=8` Union **`84.7%` HBM cut** |
| **M50 Zero-Swap Hetero 8GB** | 40L MoE in 8 GB (GPU Hot LRU + Multi-Core AVX2+FMA CPU) | **`26.14 ms` (`38.3 tok/s`)**, **`0.00 MiB` PCIe** | Naive PCIe Offload `97.21 ms` (`481 MiB` PCIe) | **`3.72×` faster**, `2.09e-7` parity, `75.0%` GPU hit rate |
| **M49 DeltaNet + 1M QSA** | Gated DeltaNet (`M=1/8`) + `1,048,576`-ctx NVFP4 QSA + Engram | **`33.7 / 87.7 us`** \| **`216.9 us`** @ `1M` | PyTorch `1,604 / 12,090 us` \| 2K SDPA `240.9 us` | **`47.6× / 137.9×`**, **`2.1–3.0 us` `0.00e0` rollback**, **`8/8` 1M needles** |
| **M52 `strata pack` + `strata-serve`** | GGUF v3 / Sharded SafeTensors + Pure-Rust OpenAI/Anthropic SSE | **`.stpk 6.27×`** \| **warm TTFT `0.73–0.78 ms`** | Cold TTFT `1,840–2,317 ms` / PyTorch ref | **`2,354×–3,189×` warm TTFT**, `32/32` parity, `0 B` leak (64 SSE) |
| **M46 FA4 + Vec ConvNeXt-V2** | Dense Causal FA4 (`B=8,T=1024,D=64`) & `h2/h4` ConvNeXt-V2 Stage-1 | **`1.962 ms`** FA4 \| **`13.73 ms`** CNX (`400 MiB`) | PyTorch SDPA `2.937 ms` \| Meta AMP `61.01 ms` | **`1.50×` FA4** \| **`4.44×` faster & `4.22×` less VRAM ConvNeXt-V2** |
| **M47–M48 Novel Math + 566M** | `Op::Fwht` + `strata-zip` + `BasisMoE` + Reversible + 8-Bit Optim | **`5.12×` MSE** \| **`0.88 bpw`** \| **`4.0 MiB` `O(1)`** | Standard `382 MiB` / PyTorch OOM on 566M | **`566.49M` LM trains live in `5.327 GiB` (`1,660 tok/s`, 0 OOM)** |
| **M53-C Upgraded 9.0 Train** | `~98.6M` Hybrid LM (FA4+FWHT+BasisMoE+Rev+8Bit+ChunkedCE) | **`10,972.0 tok/s`**, **`757.2 MiB` peak** | PyTorch 2.6 `6,308.8 tok/s`, `1,654.3 MiB` | **`1.74×` faster & `2.18×` less VRAM (`-897 MiB`)** |

### 2. Live Cloud NVIDIA L4 (`sm_89`, CUDA 13.0, Linux Triton `3.8.0`) & Strata 8.0 Boss Fights

| Workload & Silicon | Strata (Live Measured) | PyTorch / cuBLAS / `torch.compile` (Live) | Verified Outcome |
|---|---:|---|---|
| **Cloud L4 (`sm_89`) Raw `4096³` BF16 TC GEMM** | **`2.246 ms`** (`61.20 TF/s`) | `2.398 ms` (`57.31 TF/s`, cuBLAS) | **`1.07×` faster than NVIDIA cuBLAS** |
| **Cloud L4 (`sm_89`) 12L ViT-B/16 Multi-Crop (`B=16`, 160 crops)** | **`200.86 ms`** (`2,802 MiB`) | `213.83 ms` (`torch.compile` Triton `3.8`) / `288.34 ms` Eager | **`1.065×` faster than `torch.compile`, `1.62×` less VRAM** |
| **Cloud L4 (`sm_89`) 65k iBOT+Sinkhorn / 1024px Gram / Skinny SK** | **`8.97 / 9.72 / 0.050 ms`** | `17.86 / 15.07 / 0.189 ms` (`torch.compile` Triton `3.8`) | **`1.99×` / `1.55×` / `3.78×` faster than `torch.compile`** |
| **Cloud L4 (`sm_89`) Real-Data `288.73M` MoE LM (`921.6k` BPE tok)** | **`18,341 tok/s`**, `val_ppl 37,853 -> 137.3` | Peak `6.65 GiB`, `+0.80 MiB` drift, `4.01e-5` resume | **275.6× perplexity drop, 0 NaNs (`131.8M` CIFAR-10 DINOv3 OK)** |
| **RTX 2070 SUPER 4 Mega-Scale Boss Fights (8.00 GiB)** | `131.8M` ViT-B `202.3 ms` (`2.67 GiB`); `1.0B` ViT-L (`4.10 GiB`); `1024px` (`2.47 GiB`) | ViT-B `408.5 ms` (`5.82 GiB`); `B=16`, `1.0B` ViT-L & `1024px` **OOM** | **`2.02×` faster & `2.18×` less VRAM; 3 workloads where PyTorch OOMs** |
| **Strict 350-Step Identical-Weight Time-to-Quality Proof** | **`0.322 s`** to target (`2.030 s` total, `166.2 MiB`) | `8.527 s` to target (`29.416 s` total, `239.9 MiB`) | **`26.48×` faster TTQ**, `14.49×` wall-clock (`Linear 92.7%` exact) |
| **Pure `.str` Native `8L ViT-B/16` / `Hybrid MoE` / `Qwen4 Decode`** | **`24.73 / 3.25 / 2.94 ms`** (0 Rust model bypasses) | PyTorch `33.47 / 16.55 / 15.01 ms` | **`1.35×` / `5.09×` / `5.10×` faster** compiled straight from `.str` |

### 3. Multi-Architecture Thermodynamic Roofline Ledger (`Qwen4-35B-A3B` W4+W5 `~1.248 GB/tok` Active)

| Target Hardware | Memory & Bandwidth | `W=1` Autoregressive | `DFlash 2 W=8` Code (`E[acc]=6.5`) | Provenance |
|---|---|---:|---:|---|
| **RTX 2070 SUPER (8 GB, `sm_75`)** | 8 GB GDDR6 (`372.9 GB/s` probed) | **`38.3 tok/s`** Hetero (`189.7` hot) | **`515.1–542.4 tok/s`** hot (`578.4` Lookup) | **LIVE MEASURED** (`m50`/`m53`) |
| **NVIDIA L4 (24 GB, `sm_89`)** | 24 GB GDDR6 (`339 GB/s` + `48 MiB` L2) | `~230.9 tok/s` ceiling | `~681.1 tok/s` ceiling | Roofline Projection (`0.85×BW/1.248GB`) |
| **RTX 5090 (32 GB, `sm_120`)** | 32 GB GDDR7 (`1,792 GB/s`) | `~1,220.5 tok/s` ceiling | `~3,600.5 tok/s` ceiling | Roofline Projection |
| **NVIDIA A100 (80 GB, `sm_80`)** | 80 GB HBM2e (`2,039 GB/s`) | `~1,388.7 tok/s` ceiling | `~4,096.8 tok/s` ceiling | Roofline Projection |
| **NVIDIA H100 (80 GB, `sm_90a`)** | 80 GB HBM3 (`3,350 GB/s`, native PDL) | `~2,281.7 tok/s` ceiling | `~6,730.9 tok/s` ceiling | Roofline Projection |
| **Apple M6 (32 GB, `metal4`)** | 32 GB Unified (`170 GB/s`, 12c Neural Accel) | `~115.8 tok/s` ceiling | `~341.6 tok/s` ceiling | Static Roofline (`strata roofline --target m6-32gb`) |

---

## A Taste of Strata

### 1. Native Strata (`.str`) — Memory Tiers, `t1.58`, `fwht`, & `@megakernel`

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

See [`examples/dinov3_block_native.str`](examples/dinov3_block_native.str), [`examples/hybrid_moe_block_native.str`](examples/hybrid_moe_block_native.str), and [`examples/qwen4_decode_native.str`](examples/qwen4_decode_native.str) for complete ViT, MoE, and Qwen4 decode architectures compiled straight from `.str` into zero-spill Tensor Core CUBINs & CUDA Graphs.

### 2. Pack Real Checkpoints (`safetensors` / `GGUF` v3) & Serve OpenAI/Anthropic SSE

```bash
# Pack HuggingFace sharded safetensors or GGUF v2/v3 into a 64B-aligned .stpk + 0-VRAM .engram bundle
strata pack --model ./model-dir --out model.stpk --preset qwen4-full-quality --zip --fwht --basis-moe

# Serve OpenAI /v1/chat/completions & Anthropic /v1/messages with Hybrid Radix Prefix Cache (0 unsafe Rust)
strata-serve --model model.stpk --bind 127.0.0.1:8080
```

### 3. Drop-In PyTorch Acceleration, Novel Math & Inference (`strata_torch`)

```python
import strata_torch
from strata_torch.basis_moe import StrataBasisMoE
from strata_torch.reversible import ReversibleStack
from strata_torch.optim import StrataFusedAdamW, StrataMuon, StrataSubspaceAdamW
from strata_torch.serve import InferenceEngine

# Hardware L2 persistence, FWHT-rotated block-scaled FP8, O(1) reversible stack & live profiler
hw = strata_torch.hw_profile()
y = strata_torch.fp8_blockscaled_linear(x, w)
with strata_torch.profile(name="step") as prof:
    loss = trainer.step_graph(images)
print(prof.format_table())
```

---

## Workspace Architecture (13 Crates, Strict One-Way Cargo DAG)

All **11 compiler, CLI, LSP, and HTTP server crates** enforce `#![forbid(unsafe_code)]`, zero `todo!()`/`unimplemented!()`, and zero `unwrap()`/`expect()`/`panic!()` in library production code (audited dynamic CUDA/NCCL/C-ABI FFI is isolated strictly to `strata-runtime` and `strata-py`).

```mermaid
flowchart LR
    SRC[".str Source"] --> SYN["1. strata-syntax\nLexer, Pratt AST, fmt"]
    SYN --> TYP["2. strata-types\nShapes, t1.58/u2/fp4/fp8, Tiers, Jagged"]
    TYP --> IR["3. strata-ir\nTensorIR / TileIR / SchedIR + Verifier"]
    IR --> AD["4. strata-autodiff\nVJP + STE + Reversible O(1) + Remat"]
    IR --> RF["5. strata-roofline\nA100/H100/B200/L4/M6 + NVLink"]
    IR --> OPT["6. strata-opt\nTC Fusion, Superopt v2, VRAM Planner"]
    AD --> OPT
    RF --> OPT
    OPT --> CPU["7. strata-codegen-cpu\nGolden Numerical Oracle"]
    OPT --> PTX["8. strata-codegen-ptx\nPure-Rust PTX sm_75..sm_100a + PDL"]
    PTX --> RT["9. strata-runtime\nCUDA/NCCL, L2 Pin, GGUF, rANS, Graphs"]
    CPU --> CLI["11. strata-cli\nstrata check|grad|roofline|emit-ptx|pack|profile"]
    RT --> CLI
    RT --> SRV["13. strata-serve\nPure-Rust OpenAI/Anthropic SSE + Radix Cache"]
    RT --> PY["10. strata-py\nC-ABI cdylib -> strata_torch PyTorch Wheel"]
    RF --> LSP["12. strata-lsp\nZero-Dep JSON-RPC LSP + VS Code .vsix"]
```

| Layer | Crate / Directory | Responsibility |
|---:|---|---|
| 1 | [`crates/strata-syntax`](crates/strata-syntax) | Span-tracked lexer, Pratt parser, `ariadne` diagnostics, canonical `strata fmt`, `TMEM`/`Jagged`/`fp8`/`fwht` syntax |
| 2 | [`crates/strata-types`](crates/strata-types) | Canonical symbolic `DimExpr` algebra, `t1.58`/`u2`/`fp4`/`fp8_e4m3`/`fp8_e5m2`/`bf16`/`f32`/`i32`, `HBM`/`SRAM`/`TMEM`/`REG`, `Jagged`, `CollectiveOp` |
| 3 | [`crates/strata-ir`](crates/strata-ir) | Arena-backed SSA `TensorIR` (incl. `Op::Fwht`), `TileIR`, L2-affinity `SchedIR`, mandatory verifiers, 224- & 300-seed differential fuzzers |
| 4 | [`crates/strata-autodiff`](crates/strata-autodiff) | Pure `TensorIR -> TensorIR` VJP, STE sub-byte & `Op::Fwht` self-adjoint VJPs, collective VJPs, exact bit-reversible `O(1)` coupling pass, `vram_cap` remat |
| 5 | [`crates/strata-roofline`](crates/strata-roofline) | Static & live-probed roofline (`A100`, `H100`, `B200`, `L4`, `Apple-M6-32GB-Metal4`, NVLink `600–1800 GB/s`, FSDP2/ZeRO-2 `[W0306]`) |
| 6 | [`crates/strata-opt`](crates/strata-opt) | Bit-unpack sinking, DAG & TC fusion (`tc_fusion`), cross-arch Superopt v2, VRAM/offload & L2 persistence planners |
| 7 | [`crates/strata-codegen-cpu`](crates/strata-codegen-cpu) | Deterministic CPU golden oracle (`f32`/`bf16`/`f64`, FP8, FWHT, SPMD collectives, `TileIR` interpreter) |
| 8 | [`crates/strata-codegen-ptx`](crates/strata-codegen-ptx) | Pure-Rust PTX 8.0–8.7 (`sm_75`–`sm_100a`): FA4, block-scaled FP8 `m16n8k32`, FWHT, `strata-zip` rANS, `BasisMoE`, 8-bit Philox-SR & Q16 AdamW, Qwen4 DeltaNet/QSA/W4A16/DFlash2/248K Sampler, Hopper `wgmma`+PDL, Blackwell `tcgen05`+`mxf4`, strict PTX verifier |
| 9 | [`crates/strata-runtime`](crates/strata-runtime) | Dynamic `nvcuda`/`libcuda` & `nccl` FFI, `cuLink*` CUBIN verifier, L2 cache persistence, `VramArena`, `AsyncPrefetcher`, `Offloader`, `Fsdp2Zero2Engine`, `RooflineProfiler`, GGUF v2/v3 & sharded SafeTensors, `.stpk`/`.engram`, AVX2+FMA hetero cold MoE, `DecodeCudaGraphPool` |
| 10 | [`crates/strata-py`](crates/strata-py) | Zero-copy C-ABI `cdylib` powering [`python/strata_torch`](python/strata_torch) (14 modules: `ops`, `ops_vision`, `nn`, `optim`, `vision`, `memory`, `profiler`, `basis_moe`, `reversible`, `qwen4`, `serve`) |
| 11 | [`crates/strata-cli`](crates/strata-cli) | `strata check \| fmt \| ir \| grad \| roofline \| opt \| emit-ptx \| run \| train \| chat \| sample \| pack \| tune \| hw-probe \| superopt \| profile \| bench` |
| 12 | [`crates/strata-lsp`](crates/strata-lsp) | Zero-dependency JSON-RPC 2.0 LSP server (`diagnostics`, `hover`, `definition`) + self-contained VS Code extension [`editors/vscode-strata`](editors/vscode-strata) |
| 13 | [`crates/strata-serve`](crates/strata-serve) | `#![forbid(unsafe_code)]` HTTP/1.1 + SSE inference server (OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, Hybrid KV+DeltaNet Radix Prefix Cache) |

---

## Quickstart

### Prerequisites
- **Rust toolchain** (Edition 2024, `rustc >= 1.85`) — builds and runs on CPU with **zero C++, LLVM, or CUDA toolkit required**.
- **Optional NVIDIA GPU** (`sm_75`+ driver) — unlocks live CUDA execution, `cuLink*` CUBIN verification, `strata hw-probe`, `strata superopt`, `strata profile`, and `strata_torch`.
- **Optional Python 3.10+ & PyTorch 2.4+** — for `strata_torch` and live Arena / Crucible suites.

### 1. Build, Typecheck, Roofline & Emit Verified PTX

```bash
# Build CLI, LSP, pure-Rust serving engine, and C-ABI PyTorch bridge
cargo build --release -p strata-cli -p strata-lsp -p strata-serve -p strata-py

# Verify pure .str models (ViT, Hybrid MoE, Qwen4 Decode) & run on CPU/CUDA
cargo run -p strata-cli -- check examples/qwen4_decode_native.str
cargo run -p strata-cli -- run examples/matmul.str --device auto

# Static roofline across NVIDIA A100/H100/B200 (with NVLink) and Apple M6 Metal-4
cargo run -p strata-cli -- roofline examples/matmul.str --fn matmul_silu_bf16 --target m6-32gb --dims M=4096,K=4096,N=4096
cargo run -p strata-cli -- roofline examples/moe_ep_distributed.str --fn ep_moe_distributed_loss --target h100 --world-size 4 --nvlink

# Direct PTX emission across sm_75, sm_80, sm_89 (Ada FP8), sm_90, sm_90a (Hopper PDL), sm_100a (Blackwell)
cargo run -p strata-cli -- emit-ptx examples/matmul.str --target sm_89 --dims M=2048,K=2048,N=2048
cargo run -p strata-cli -- emit-ptx examples/matmul.str --target sm_100a --dims M=2048,K=2048,N=2048
```

### 2. Package & Install `strata_torch` Wheel + VS Code Extension

```bash
# Build all binaries, PEP 427 strata_torch wheel (.whl), VS Code .vsix, and SHA256SUMS.txt into dist/
python tools/package_release.py

# Install the zero-copy PyTorch wheel and verify live CUDA gradchecks
pip install dist/strata_torch-0.9.0-*.whl
python python/strata_torch/test_strata_torch.py

# Install the self-contained VS Code extension
code --install-extension dist/strata-lang-0.9.0.vsix
```

### 3. Reproduce Crucibles, Cloud L4/A100/H100 Runs & Full 98-Step Gate

```bash
# Reproduce Project HYPERION Crucibles & Zero-Quality-Sacrifice Audit
python bench/suites/race_m53_qwen4_crucible.py
python bench/suites/race_m53_training_crucible.py
python bench/qwen4_quality_audit.py

# Turnkey cloud GPU benchmark runners (L4 24GB / RTX 5090 / A100 / H100 / B200)
python tools/headless_cloud.py --dry-run
python tools/bench_qwen4_cloud.py --dry-run

# Full 98-step live silicon verification gate
python tools/gate.py
```

---

## Documentation

- [`SPEC.md`](SPEC.md) — Canonical language grammar, type system, bit-packing/FP8/FWHT layouts, memory hierarchy rules, SSA IR invariants, and PTX kernel contracts.
- [`ROADMAP.md`](ROADMAP.md) — Complete milestone engineering log from Phase 0 through Milestone 54 (Project HYPERION).
- [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md) — Full Strata 9.0 Live Silicon Scoreboard & Multi-Architecture Thermodynamic Roofline Ledger.
- [`bench/CLOUD_ARENA_REPORT.md`](bench/CLOUD_ARENA_REPORT.md) — Live NVIDIA L4 (`sm_89`, CUDA 13.0) Linux Triton / `torch.compile` Arena & Real-Data Scale Training Report.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Dependency DAG rules, compiler invariants, and verification workflows.
- [`SECURITY.md`](SECURITY.md) — Safety boundary and vulnerability reporting.

---

## License

Strata is dual-licensed under either of:

- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT))
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.
