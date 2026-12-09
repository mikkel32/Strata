<div align="center">

# Strata `v2.0.0` — Project GENESIS

**A standalone, pure-Rust, memory-hierarchy-aware, differentiable systems language, autonomous mathematical discovery engine (`strata invent`), 4-backend universal GPU/CPU super-compiler, and post-Transformer Living-Weights runtime.**

[![CI](https://github.com/mikkel32/Strata/actions/workflows/ci.yml/badge.svg)](https://github.com/mikkel32/Strata/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/mikkel32/Strata?color=2ea44f)](https://github.com/mikkel32/Strata/releases/latest)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange?logo=rust)](Cargo.toml)
[![Backends](https://img.shields.io/badge/Backends-PTX%20%7C%20Metal%204%20%7C%20SPIR--V%201.6%20%7C%20SIMD%20CPU-76B900)](crates/strata-codegen-ptx)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

*16 Crates (`14/16` `#![forbid(unsafe_code)]`) &bull; Zero C++/LLVM FFI &bull; `strata invent` &bull; Sub-1-Bit LUT-VQ &amp; Procedural Weights &bull; SRAM Living Weights (`GENESIS-1`) &bull; 88 Milestones Complete*

</div>

---

## Strata `v2.0.0` — Project GENESIS: Breaking the Hardware Lottery (Milestones 77–88)

**Strata `v2.0.0`** pioneers three genuinely post-Transformer paradigms compiled directly from `.str` to zero-spill PTX, Apple Metal 4 MSL, Vulkan SPIR-V 1.6, and Deterministic CPU — then fuses all three into **`GENESIS-1`** (full monograph: [`bench/GENESIS_REPORT.md`](bench/GENESIS_REPORT.md), falsification log: [`bench/GENESIS_LOG.md`](bench/GENESIS_LOG.md)):

- **Pillar 1 — `strata invent` Autonomous Mathematical Discovery (M77–M79, M86):**
  - Pure-safe `crates/strata-invent` (`#![forbid(unsafe_code)]`) evolves typed mathematical ASTs with algebraic canonicalization, static stability contracts, 2D MAP-Elites, and millisecond 0-spill GPU JIT evaluation (`64` ASTs in `5.6s`, `0 B` VRAM leak).
  - **`StrataInventedOptimizer` (`std/invented/optimizer_v1.str`, M78):** 1-state SNR-bounded Nesterov + cautious weight decay (**`2.00×` less optimizer state VRAM**, `1.20×` faster kernel) beating BOTH `StrataFusedAdamW` and `StrataLion` across 3 seeds, `6.52×`-scale Hybrid LM, and cross-modality DINOv3 Vision SSL!
  - **`StrataInventedMixer` (`std/invented/mixer_v1.str`, M79):** Split-Head Nonlinear Tanh-Delta + SRAM Local-Window `W=4` Softmax beating `GatedDeltaNet` and `FlashAttention-4` at 8L scale (`LM 3.8860`, `MQAR 49.8%`).
  - **`genesis_plasticity_v1` (`std/invented/genesis_plasticity_v1.str`, M86):** Meta-invented 4-axis nonlinear TTT plasticity law (Huber-tanh clipping + surprise-modulated LR + 50/50 momentum-spectral Newton-Schulz + dual consolidation) beating `TTT-SGD` by **`1.91×`** on unseen bursty nonlinear adaptation and winning 3/3 seeds on real BPE LM!
- **Pillar 2 — Compute-for-Bandwidth Alchemy: Sub-1-Bit LUT-VQ & Procedural Weights (M80–M82):**
  - **Sub-1-Bit LUT-Native VQ (`0.50–0.75 bpw`, `StrataLutVqLinear`, M80):** Multiplication-free SRAM codebook gather-add shattering the RTX 2070 SUPER's `377 GB/s` wall at **`2,044–2,063 GB/s` effective FP16 bandwidth (`4.97×` FP16 cuBLAS, `3.06×` W4A16)**, `0%` dead centroids, live CUDA `gradcheck` PASS.
  - **On-the-Fly Procedural Weights (`DType::ProceduralWeight`, `StrataProceduralLinear`, M81):** Synthesizes `4096^2` weights in SRAM/REG (`0 B` dense HBM reads) in **`0.63–1.26 MiB` (`25.4×–50.6×` smaller than FP16)** at **`3.98×–4.77×`** FP16 decode speed, 6-input `gradcheck` PASS!
  - **Iso-Byte Alchemy & Distinct-48L `21.94B`-Equiv Native Brain (M82):** `Procedural+LUT Hybrid` wins **#1 at `24.00 MiB` (`4.1995` PPL `66.66`)**; a completely distinct 48-layer `21.94B`-equivalent brain (`aliased_bytes == 0 B`) runs natively in **`1.589 GiB` weights / `1.676 GiB` peak VRAM (`0 B` Host RAM, `0 B` PCIe swap, `12.53 tok/s`)**!
- **Pillar 3 — SRAM-Resident Nonlinear Living Weights & `GENESIS-1` (M83–M85, M87–M88):**
  - **SRAM `TTT-MLP` / `TTT-SwiGLU` + Exact Bilevel Meta-Gradients (`StrataLivingWeights`, M83–M85):** Up to **`141.7×`** fwd and **`103.53×` faster / `16.25×` lower VRAM** bilevel backward vs PyTorch `create_graph=True` (6-input CUDA `gradcheck` PASS); **`6.97×`** better unseen 8K cipher MSE vs OFF, strictly monotonic **`86.78 -> 77.89` (`1.99×` vs OFF)** on 9 unseen Rust files in `384 KiB` $O(1)$, and **`100.0%` recall at `131,072` tokens** in `16 KiB/head`!
  - **`GENESIS-1` (`examples/genesis1_native.str`, `Genesis1Model`, `strata-serve` Living Sessions, M87–M88):** Wins **#1 Iso-Byte Val PPL (`40.35` vs Dense `43.22` & DeltaNet `60.17`)**, adapts monotonically online across unseen Rust docs (**`93.55 -> 86.32`**, `1.38×` vs OFF), achieves **`99.0%` 64K recall** in **`768 KiB` $O(1)$ (`213.3×` smaller than Dense KV)**, persists living sessions via `POST /v1/sessions/{id}/save_plastic_state` & `/load_plastic_state` with **`0.00e0` bit-exact parity**, and exports across **all 4 backends (CUDA PTX 6-arch, Apple Metal 4, Vulkan SPIR-V 1.6, CPU Oracle)**!

---

## Strata `v1.1.0` — Project SINGULARITY: Breaking the VRAM Wall (Milestones 67–76)

**Strata `v1.1.0`** breaks the physical VRAM ceiling for both **real open-weight inference** and **multi-billion-parameter single-GPU training** — proven live on an **8 GiB RTX 2070 SUPER (`sm_75`)** across a **137-step silicon verification gate**, **5 Project SINGULARITY Crucible pillars** ([`bench/results/singularity_crucible_v11.json`](bench/results/singularity_crucible_v11.json), **`global_aliased_bytes == 0 B`**), **4 universal hardware backends**, and **6 NVIDIA GPU architectures** (`sm_75`–`sm_100a`, `0` stack / `0` spills):

- **Roofline Real-Checkpoint Inference & Cross-Model Speculation (M67, M70, M75):**
  - **40 zero-spill pure-Rust LLM decode PTX kernels** collapsing an entire 28-layer `Qwen2.5-1.5B` step into **1 `cuGraphLaunch`** (`201` graph nodes), with Roofline Group-32 quantization (`StpkPackPreset::LosslessW4`: `W8Group32` @ `403.1 GB/s` + `W5Group32Asym` @ `381.2 GB/s`) hitting **`231.7–240.9 tok/s`** raw (**`KL = 0.0033`**, `24.2×` lower KL vs `v1.0.1`, `cos = 0.9960`) and **`508.1–520.4 tok/s`** on `Qwen2.5-0.5B`.
  - **`CrossModelSpecEngine` (`strata-serve --draft-model`) + 4-Warp K-Split TC `verify_batch`:** Real `Qwen2.5-0.5B -> Qwen2.5-1.5B` reaches **`476.2–480.6 tok/s`** (`3.90×` vs standalone, **100% greedy parity**) with **`0.99×`** prose parity (zero creative-prose regression!).
  - **On-Device `strata draft-fit` Auto-Distiller:** Distills and embeds a `3.38 MiB` 1-layer Eagle-3/FR-Spec drafter straight into `.stpk` (**`70.7%`** accept, `AL = 5.82`, **`330.7–361.7 tok/s`** = **`1.58–1.84×`** speedup, **100% greedy parity**).
- **Oversized Inference Beyond VRAM (`BitPlane`, `LayerPipe`, Hot-Neuron AVX2 & Async NVMe — M68, M69, M75):**
  - **Exact Residual Bit-Plane (`DType::BitPlane`, `strata pack --bitplane`):** Additive $W = W_{\text{base}} + \Delta W$ (`0.00e0` grid reconstruction error, 6-arch 0-spill CUBINs). Real `Qwen2.5-1.5B` achieves **`AL = 4.60`** self-speculation (zero separate draft model, **`4.60×` less PCIe traffic**, **100% greedy parity**); distinct 32L oversized pinned-RAM models run **`4.18×–7.25×` faster** than naive BF16 PCIe.
  - **`LayerPipe` Compressed PCIe Ring + Exact Hot-Neuron GPU/AVX2 Co-Exec + Async NVMe:** Bijective hot/cold split (`5.2e-8` parity on real `Qwen2.5-1.5B` L0, `0.00e0` on 14B FFN), `1.45×–1.79×` lossless `strata-zip` (`0` bit errs), **`11.66×` (`AL=6`) / `31.09×` (`W=16`)** live speedup on distinct 14B FFN, **`3.13–3.55 GB/s`** async NVMe `.stpk` streaming, and **Distinct-40L `Qwen4-35B-A3B` (`0 B` aliased, `0 B` PCIe weight swaps)** at **`52.2` prose / `131.2–163.0` chat / `165.3–197.7 tok/s` code** (`3.4×–5.2×` vs `v1.0.1`'s `38.3 tok/s`)!
- **256K–1M Context KV Cache Singularity (`FWHT`-Rotated Q4/Q2 Paged KV — M71):**
  - 5 zero-spill 6-arch PTX kernels performing in-register Randomized `FWHT` + shift-invariant `k_mean` centering (`3.70×–1,100×` Q4 and up to **`7,566×`** Q2 score MSE cut on real `Qwen2.5-1.5B` layers, zero inverse-FWHT during decode!).
  - Live **256K `Q4_KV` in `0.0250 GiB`** (`280×` less than `7.00 GiB` FP16) and **1M `Q2_KV` in `0.0626 GiB`** (`447×` less than `28.00 GiB` FP16): **Rank `#1` across all 5 depths (`5/5 = 100%` needle retrieval)**, `0` lossless bit errors, **`0 B` aliased**.
- **Single-GPU Oversized Training in 8 GiB VRAM (`SoloZeRO` & `Strata-BitTune` — M72, M73):**
  - **`Strata-SoloZeRO` (AVX2+FMA+F16C Async CPU Optimizer + Double-Buffered Slab):** 20-step 12L parity **`8.64e-6`** max weight diff vs in-VRAM PyTorch FP32 AdamW; trains **`1.627B` distinct parameters** (`0 B` aliased) in **`1.197 GiB` peak VRAM** (`524.3 tok/s`, **`100.0%` PCIe hide**, loss `8.530 -> 4.932`, `0` NaNs) where PyTorch OOMs at `22.27 GiB`!
  - **`Strata-BitTune` Fused DoRA (6-Arch 0-Spill CUBINs):** `gradcheck` PASS, **`4.41×–4.71×` faster** & **`4.42×` less VRAM** vs PyTorch PEFT DoRA; fine-tunes real `Qwen2.5-1.5B-Instruct` in **`1.041 GiB`** (`loss 8.82 -> 4.91`), distinct **`7.01B` `LayerPipe` + DoRA** in **`1.999 GiB`** (`loss 9.71 -> 5.11`), and pretrains native **`1.57B` `BasisMoE` + Gated DeltaNet** in **`1.311 GiB`** (`val PPL 4175 -> 3154`)!
- **Compiler-Level Automatic VRAM Virtualization (`@vram_budget` & One-Line Oversized `torch.compile` — M74):**
  - Pure `.str` `@vram_budget(768 KiB)` (`examples/oversized_virtualized.str`) automatically synthesizes a 2-slot double-buffered `HostPinned <-> HBM` `AsyncCopy` schedule: **`3,648 KiB -> 704 KiB` live GPU peak (`5.18×` cut)**, `max_err_f32 = 3.58e-7`, `0 B` aliased.
  - One-line `torch.compile(model, backend="strata", options={"vram_budget_mb": 2500})` trains an unmodified **`1.586B`-parameter** FP32 PyTorch Transformer (eager PyTorch OOMs at `22.47 GiB`) inside **`0.729 GiB` peak VRAM** (`80` fusions, `0.00e0` fwd / `6.98e-10` grad drift vs resident Strata, loss `6.304 -> 5.296`, `0 B` aliased)!

---

## Live Silicon Scoreboard (Zero-Cheat Audited)

Every number below was **measured directly on real GPU hardware** via CUDA hardware events (`cuEventElapsedTime` / `torch.cuda.Event`), with multi-layer runs audited via `verify_distinct_layer_allocations()` (`global_aliased_bytes == 0 B`). Full scoreboards & raw JSONs live in [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md), [`bench/results/singularity_crucible_v11.json`](bench/results/singularity_crucible_v11.json), and [`bench/CLOUD_ARENA_REPORT.md`](bench/CLOUD_ARENA_REPORT.md).

### 1. Project SINGULARITY Master Crucible (`v1.1.0`, Milestones 67–76 — RTX 2070 SUPER 8 GiB, `0 B` Aliased)

| Singularity Pillar | `v1.0.1` / PyTorch Baseline | **Strata `v1.1.0` (Live Measured)** | Integrity & Parity Proof | Verified Leap |
|---|---|---|---|---|
| **S1: Real `Qwen2.5-1.5B` & `0.5B`** | `109.3 tok/s` (`KL = 0.0792`) | **`231.7–240.9 tok/s`** raw (`511.8` on `0.5B`), **`476.2–480.6 tok/s`** (`0.5B->1.5B` spec), **`0.99×`** prose | **`KL = 0.0033`**, `cos = 0.9960`, **`100%` greedy parity**, `AL=4.60` `BitPlane`, **`0 B` aliased** | **`2.19×` raw / `4.40×` spec / `24.2×` KL cut** |
| **S2-A: Distinct-40L `Qwen4-35B-A3B`** | **`38.3 tok/s`** (`0 B` aliased) | **Prose `52.2` / Chat `131.2–163.0` / Code `165.3–197.7 tok/s`** (`0 B` PCIe swap, `zip 1.79×`) | `389.8 MiB` distinct VRAM + `760.3 MiB` Host, `w8_err = 2.98e-8`, **`0 B` aliased** | **`3.43×–5.16×` vs `38.3 tok/s`** |
| **S2-B: Oversized 14B `LayerPipe` & `BitPlane`** | Naive PCIe `137.6 ms/tok` | **`11.79 ms/tok` (`AL=6`) / `4.42 ms/tok` (`W=16`)** (`strata-zip 1.45×` + Hot-AVX2); `BitPlane` 32L **`7.25×`** | `0.00e0` parity, `0` rANS bit errs, `3.13–3.55 GB/s` async NVMe, **`0 B` aliased** | **`11.66×` @ AL=6 / `31.09×` @ W=16** |
| **S3: `256K–1M` `FWHT`-KV Singularity** | `7–28 GiB` FP16 KV (OOMs 8 GB) | **256K `Q4_KV` `0.0250 GiB`** / **1M `Q2_KV` `0.0626 GiB`**, Qwen MSE cut **`3.70×–1,100×` (Q4) / `7,566×` (Q2)** | **`5/5 (100%)` Rank `#1`** needles @ 256K & 1M, `0` bit errs, **`0 B` aliased** | **`280×–447×` less KV VRAM** |
| **S4: Oversized Training in 8 GiB VRAM** | **PyTorch OOM (`22.27 GiB`)** | **`1.63B` `SoloZeRO` (`1.197 GiB`)**, **`7.01B` `BitTune` (`1.999 GiB`)**, **`1.57B` `BasisMoE` (`1.311 GiB`)**, **`draft-fit` (`361.7 tok/s`)** | `SoloZeRO` parity `8.64e-6`, `BitTune` `4.41–4.71×` vs PEFT, `0` NaNs, **`0 B` aliased** | **`18.6×` vs OOM / `7B` in 2 GB!** |
| **S5: Auto `.str` & `torch.compile` Virt.** | Eager PyTorch OOM (`22.47 GiB`) | **Pure `.str` `3,648 -> 704 KiB` (`5.18×`)**; **1-line `torch.compile` `1.586B` in `0.729 GiB`** | `3.58e-7` `.str` err, `0.00e0` FX virt drift, `80` fusions, **`0 B` aliased** | **`30.8×` vs PyTorch OOM** |

### 2. Project OMNISCIENCE (`v1.0.0`, M55–M66) & Cloud NVIDIA L4 (`sm_89`) Highlights

| Pillar / Hardware | Workload | Strata (Live Measured) | Baseline / Reference (Live) | Verified Outcome & Integrity |
|---|---|---:|---|---|
| **M61–M62 4 Universal Backends** | Single `.str` -> PTX, Metal 4, SPIR-V 1.6, SIMD CPU | **4/4 backends + 6/6 0-spill CUBINs** (`strata doctor`) | `sm_75..sm_100a`, MSL 4.0, `0x07230203` | `#![forbid(unsafe_code)]` across all 4 codegen backends |
| **M55–M59 Inference Singularity** | `FlashMLA` 128K, 64-LoRA, P2P AR, 248K Grammar | **`1.990 ms`** (`128K` MLA) \| **`0.566 ms`** (64-LoRA) \| **`2.16 us`** AR \| **`3.58 us`** FSM | PyTorch `9.37×` MLA \| `18.10×` LoRA \| `2.62×` AR | **`35.6×–63.6×` less KV**, `5/5` Model Zoo (`<= 8.35e-7`), **`0.00e0`** zip v2 & disagg |
| **M60 Video-DiT / Flux + VLM** | 12L Video-DiT (`D=1024, H=16, N=2048`) + 3D FA | **`0.478 ms`** 3D FA \| **`668.7 / 238.3 ms`** \| **`528.3 MiB`** | PyTorch FP16+SDPA `1,387.1 ms` / `1,490.1 MiB` | **`3.42×` 3D FA**, **`2.07×` exact / `5.82×–5.95×` TaylorSeer**, **`2.82×` less VRAM** |
| **M63 `strata evolve`** | Cold-Start Thompson-Sampling Live GPU Evolution | **`20.70 us`** matmul \| **`34.85 us`** qwen4 | Cold Gen-0 scalar | **`12.30–13.05×` matmul / `6.72–10.22×` t1.58 / `15.63×` qwen4**, `0 B` spills |
| **Cloud NVIDIA L4 (`sm_89`, CUDA 13)** | `4096³` BF16 \| 12L ViT \| 65k iBOT \| `288.7M` MoE | **`61.20 TF/s`** \| **`200.9 ms`** \| **`8.97 ms`** | cuBLAS `57.31 TF/s` \| `torch.compile` `213.8 / 17.86 ms` | **`1.07×` vs cuBLAS**, **`1.065×–3.78×` vs `torch.compile`**, `--suite singularity` ready |

---

## A Taste of Strata `v1.1.0`

### 1. Compiler-Level Automatic VRAM Virtualization (`@vram_budget`) in Pure `.str`

```strata
@vram_budget(768 KiB)
fn deep_virtualized_mlp<M, D>(
    x_hbm: Tensor<f32, [M, D], HBM>,
    w0_hbm: Tensor<f32, [D, D], HBM>,
    // ... w1..w7 (3,648 KiB raw -> compiler synthesizes 2-slot HostPinned<->HBM AsyncCopy slab: 704 KiB peak!)
) -> Tensor<f32, [M, D], HBM> {
    let h0 = load_reg(load_sram(x_hbm));
    let h1 = add(h0, silu(matmul(h0, load_reg(load_sram(w0_hbm)))));
    // ...
    return store_hbm(store_sram(h8));
}
```

### 2. One-Line Oversized Training via `torch.compile(model, backend="strata")`

```python
import torch
import strata_torch  # registers backend="strata" & 18 zero-copy CUDA/SoloZeRO/BitTune modules

# Train a 1.586B-parameter unmodified PyTorch FP32 model (22.47 GiB eager OOM!) inside 0.729 GiB VRAM:
model = MyOversizedTransformer()  # stays on CPU or meta; Strata auto-virtualizes into double-buffered GPU slabs
fast_model = torch.compile(model, backend="strata", options={"vram_budget_mb": 2500})

loss = fast_model(x).sum()
loss.backward()
```

### 3. Pack, Auto-Distill (`strata draft-fit`) & Serve Real HuggingFace / GGUF Checkpoints

```bash
# Roofline Group-32 LosslessW4 packing (KL=0.0033, 240 tok/s on Qwen2.5-1.5B) or Exact Residual Bit-Plane
strata pack --model ./Qwen2.5-1.5B-Instruct --preset lossless-w4 --out qwen2.5-1.5b.stpk
strata pack --model ./Qwen2.5-1.5B-Instruct --bitplane --out qwen2.5-1.5b-bp.stpk

# On-device 3.4 MiB Eagle-3/FR-Spec drafter auto-distillation embedded directly into .stpk (+1.58-1.84x, 100% parity)
strata draft-fit --model qwen2.5-1.5b.stpk --corpus ./domain.txt --out qwen2.5-1.5b-fitted.stpk

# Zero-unsafe HTTP/1.1 + SSE server with cross-model speculation (480+ tok/s, 100% greedy parity)
strata-serve --model qwen2.5-1.5b.stpk --draft-model qwen2.5-0.5b.stpk --bind 127.0.0.1:8080
```

---

## Workspace Architecture (15 Crates, Strict One-Way Cargo DAG)

**13 of 15 crates** (the entire compiler, all 4 codegen backends, CLI, LSP, and `strata-serve`) enforce `#![forbid(unsafe_code)]`, zero `todo!()`/`unimplemented!()`, and zero `unwrap()`/`expect()`/`panic!()` in library production code (audited dynamic CUDA/NCCL/C-ABI FFI is isolated strictly to `strata-runtime` and `strata-py`).

```mermaid
flowchart LR
    SRC[".str Source (@target, @vram_budget)"] --> SYN["1. strata-syntax\nLexer, Pratt AST, fmt"]
    SYN --> TYP["2. strata-types\nShapes, BitPlane/t1.58/fp8, Tiers"]
    TYP --> IR["3. strata-ir\nTensorIR / TileIR / SchedIR + Verifier"]
    IR --> AD["4. strata-autodiff\nVJP + STE + Reversible O(1) + Remat"]
    IR --> RF["5. strata-roofline\nA100/H100/B200/L4/M6 + NVLink"]
    IR --> OPT["6. strata-opt\nTC Fusion, @vram_budget, BitPlane, HotNeuron, Evolve"]
    AD --> OPT
    RF --> OPT
    OPT --> CPU["7. strata-codegen-cpu\nMulti-Core SIMD CPU Oracle"]
    OPT --> MTL["8. strata-codegen-metal\nApple Silicon Metal 4 / MSL 4.0"]
    OPT --> SPV["9. strata-codegen-spirv\nBinary Vulkan SPIR-V 1.6"]
    OPT --> PTX["10. strata-codegen-ptx\nPure-Rust PTX sm_75..sm_100a (LLM v2, BitPlane, FWHT-KV, DoRA)"]
    PTX --> RT["11. strata-runtime\nGpuDenseLlmHandle v2, LayerPipe, NVMe, TieredKV, SoloZeRO, BitTune"]
    CPU --> CLI["15. strata-cli\nstrata compile|evolve|doctor|pack|draft-fit|quantize|profile"]
    MTL --> CLI
    SPV --> CLI
    RT --> CLI
    RT --> SRV["14. strata-serve\nOpenAI/Anthropic SSE, CrossSpec, VLM, Multi-LoRA, Disagg"]
    RT --> PY["12. strata-py\nC-ABI cdylib -> strata_torch (18 modules + oversized backend='strata')"]
    RF --> LSP["13. strata-lsp\nZero-Dep JSON-RPC LSP + VS Code .vsix"]
```

| Layer | Crate | Safety | Responsibility |
|---:|---|---|---|
| 1 | [`crates/strata-syntax`](crates/strata-syntax) | `forbid(unsafe)` | Lexer, Pratt parser, `ariadne` diagnostics, canonical `strata fmt`, `@target`, `@vram_budget`, `static_assert`, `TMEM`/`Jagged`/`fp8`/`fwht` |
| 2 | [`crates/strata-types`](crates/strata-types) | `forbid(unsafe)` | Canonical symbolic `DimExpr` algebra, `BitPlane`/`t1.58`/`u2`/`fp4`/`fp8`/`bf16`/`f32`/`i32`, `HBM`/`SRAM`/`TMEM`/`REG`, `Jagged`, `CollectiveOp` |
| 3 | [`crates/strata-ir`](crates/strata-ir) | `forbid(unsafe)` | Arena-backed SSA `TensorIR`, `TileIR`, L2-affinity `SchedIR`, mandatory verifiers, 224- & 300-seed differential fuzzers |
| 4 | [`crates/strata-autodiff`](crates/strata-autodiff) | `forbid(unsafe)` | Symbolic VJP, STE & `Op::Fwht` VJPs, collective VJPs, exact bit-reversible `O(1)` coupling pass, `vram_cap` remat |
| 5 | [`crates/strata-roofline`](crates/strata-roofline) | `forbid(unsafe)` | Static & live-probed roofline (`A100`, `H100`, `B200`, `L4`, `Apple-M6-32GB-Metal4`, NVLink `600–1800 GB/s`, `[W0301–W0306]`) |
| 6 | [`crates/strata-opt`](crates/strata-opt) | `forbid(unsafe)` | DAG & TC fusion, automatic `virtualize_vram`, `bitplane`, bijective `hot_neuron`, `PipeLink`, Thompson-sampling `evolve`, `FWHT+GPTQ`, Superopt v2 |
| 7 | [`crates/strata-codegen-cpu`](crates/strata-codegen-cpu) | `forbid(unsafe)` | Multi-core cache-blocked SIMD CPU oracle (`std::thread::scope`, `f32`/`bf16`/`f64`, FP8, FWHT, SPMD collectives, `TileIR`) |
| 8 | [`crates/strata-codegen-metal`](crates/strata-codegen-metal) | `forbid(unsafe)` | Direct `TensorIR -> MSL 4.0` compiler, 13 Apple Silicon Metal 4 Neural Accelerator kernels, static `verify_msl`, `MTL4CommandBuffer` plans |
| 9 | [`crates/strata-codegen-spirv`](crates/strata-codegen-spirv) | `forbid(unsafe)` | Direct binary Khronos Vulkan SPIR-V 1.6 (`0x07230203`) emitter with `CooperativeMatrixKHR` + pure-Rust binary SSA/CFG `verify_spirv` |
| 10 | [`crates/strata-codegen-ptx`](crates/strata-codegen-ptx) | `forbid(unsafe)` | Pure-Rust PTX 8.0–8.7 (`sm_75`–`sm_100a`): 40-kernel LLM Decode v2 + 4-warp TC `verify_batch`, `BitPlane`, `HotColdFFN`, `FWHT-KV`, `BitTune` DoRA, FA4, `FlashMLA`, Video-DiT, Multi-LoRA, P2P AllReduce, Grammar FSM, FP8, `strata-zip v2`, `BasisMoE`, Hopper `wgmma`+PDL, Blackwell `tcgen05`+`mxf4`, WAR-sound fence elision |
| 11 | [`crates/strata-runtime`](crates/strata-runtime) | Audited FFI | Dynamic `nvcuda`/`libcuda`/`nccl` FFI, `GpuDenseLlmHandle` v2, `BitPlaneSpec`, `LayerPipe` compressed PCIe + `nvme_stream`, `TieredSparseKvManager` (256K–1M), `SoloZeroSlabRuntime` + AVX2+FMA+F16C `cpu_async_optim`, `BitTune`, `vram_virtual_exec`, `draft_fit`, `ColdMoePool`, HF/GGUF loaders, anti-aliasing auditor |
| 12 | [`crates/strata-py`](crates/strata-py) | Audited FFI | Zero-copy C-ABI `cdylib` powering [`python/strata_torch`](python/strata_torch) (18 modules incl. oversized `compiler_backend.py`, `solo_zero.py`, `bittune.py`, `draft_fit.py`, `diffusion.py`, `serve.py`, `qwen4.py`, `vision.py`, `basis_moe.py`, `reversible.py`) |
| 13 | [`crates/strata-lsp`](crates/strata-lsp) | `forbid(unsafe)` | Zero-dependency JSON-RPC 2.0 LSP server (`diagnostics`, `hover`, `definition`, `@target`, `@vram_budget`, `static_assert`) + self-contained VS Code extension [`editors/vscode-strata`](editors/vscode-strata) |
| 14 | [`crates/strata-serve`](crates/strata-serve) | `forbid(unsafe)` | HTTP/1.1 + SSE inference server: 5-family Model Zoo, `CrossModelSpecEngine` (`--draft-model`), OpenAI + Anthropic + VLM `image_url`, ChatML/Llama-3/Gemma templates, GPU FSM JSON grammar, Sarathi chunked prefill, `/v1/lora/*`, disaggregated `STRDAG01` TCP |
| 15 | [`crates/strata-cli`](crates/strata-cli) | `forbid(unsafe)` | `strata check \| fmt \| ir \| grad \| roofline \| opt \| compile \| emit-ptx \| run \| train \| chat \| sample \| pack \| draft-fit \| quantize \| tune \| hw-probe \| superopt \| evolve \| doctor \| profile \| bench` |

---

## Quickstart

### Prerequisites
- **Rust toolchain** (Edition 2024, `rustc >= 1.85`) — builds and runs all 4 compiler backends (`PTX`, `Metal 4`, `SPIR-V 1.6`, `SIMD CPU`) with **zero C++, LLVM, or CUDA toolkit required**.
- **Optional NVIDIA GPU** (`sm_75`+ driver) — unlocks live CUDA execution, `GpuDenseLlmHandle` v2, `SoloZeRO`/`BitTune`, `@vram_budget`, `cuLink*` CUBIN verification, `strata evolve`, `strata doctor` 6/6 CUBIN checks, and `strata_torch`.
- **Optional Python 3.10+ & PyTorch 2.4+** — for `strata_torch`, `SoloZeroTrainer`, `StrataBitTuneLinear`, and oversized `torch.compile(backend="strata")`.

### 1. Build, Run `strata doctor` & Compile to All 4 Backends

```bash
# Build CLI, LSP, pure-Rust serving engine, and C-ABI PyTorch bridge
cargo build --release -p strata-cli -p strata-lsp -p strata-serve -p strata-py

# Verify all 4 backends (PTX, Metal 4, SPIR-V 1.6, SIMD CPU), Lang 2.0 & live GPU health
cargo run -p strata-cli -- doctor

# Compile one .str file to Apple Metal 4, Binary Vulkan SPIR-V 1.6, or NVIDIA PTX (sm_75..sm_100a)
cargo run -p strata-cli -- compile examples/matmul.str --target m6-metal4 -o matmul.metal
cargo run -p strata-cli -- compile examples/matmul.str --target spirv-coopmat -o matmul.spv
cargo run -p strata-cli -- emit-ptx examples/matmul.str --target sm_100a --dims M=2048,K=2048,N=2048
cargo run -p strata-cli -- check examples/oversized_virtualized.str
```

### 2. Package & Install `strata_torch` `v1.1.0` Wheel + VS Code Extension

```bash
# Build all binaries, PEP 427 strata_torch-1.1.0 wheel (.whl), VS Code .vsix & SHA256SUMS.txt into dist/
python tools/package_release.py

# Install the zero-copy PyTorch wheel (includes oversized torch.compile(backend="strata") + 18 modules)
pip install dist/strata_torch-1.1.0-*.whl
python python/strata_torch/test_strata_torch.py

# Install the self-contained VS Code extension
code --install-extension dist/strata-lang-1.1.0.vsix
```

### 3. Reproduce the Project SINGULARITY Crucible, Cloud Mega-Scale Harness & 137-Step Gate

```bash
# 5-Pillar Project SINGULARITY live silicon crucible (S1-S5, global_aliased_bytes == 0 B)
python bench/singularity_crucible_v11.py

# Unified cloud mega-scale harness (L4 24GB 7B-14B / 70B BitPlane; A100/H100/B200/5090 Qwen4-35B-A3B)
python tools/strata_cloud_arena.py --suite singularity --local-check --dry-run
python tools/bench_qwen4_cloud.py --suite singularity --local-check --dry-run

# Full 137-step live silicon verification gate
python tools/gate.py
```

---

## Documentation

- [`SPEC.md`](SPEC.md) — Canonical language grammar, `@vram_budget`, `DType::BitPlane`, sub-byte/FP8/FWHT/Group-32 layouts, memory hierarchy, SSA IR invariants, and multi-backend contracts.
- [`ROADMAP.md`](ROADMAP.md) — Complete milestone engineering log from Phase 0 through Milestone 76 (`v1.1.0` Project SINGULARITY).
- [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md) — Complete Anti-Cheat Live Silicon Scoreboard, Project SINGULARITY S1–S5 Master Crucible & Multi-Architecture Roofline Ledger.
- [`bench/CLOUD_ARENA_REPORT.md`](bench/CLOUD_ARENA_REPORT.md) — Live NVIDIA L4 (`sm_89`, CUDA 13.0) Linux Triton / `torch.compile` Arena & Real-Data Scale Training Report.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Dependency DAG rules, compiler invariants, and verification workflows.
- [`SECURITY.md`](SECURITY.md) — Safety boundary and vulnerability reporting.

---

## License

Strata is dual-licensed under either of:

- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT))
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.
