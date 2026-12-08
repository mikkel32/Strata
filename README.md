<div align="center">

# Strata `v1.0.1`

**A standalone, pure-Rust, memory-hierarchy-aware, differentiable systems language, 4-backend universal GPU/CPU super-compiler, and zero-dependency multimodal inference & serving engine.**

[![CI](https://github.com/mikkel32/Strata/actions/workflows/ci.yml/badge.svg)](https://github.com/mikkel32/Strata/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/mikkel32/Strata?color=2ea44f)](https://github.com/mikkel32/Strata/releases/latest)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange?logo=rust)](Cargo.toml)
[![Backends](https://img.shields.io/badge/Backends-PTX%20%7C%20Metal%204%20%7C%20SPIR--V%201.6%20%7C%20SIMD%20CPU-76B900)](crates/strata-codegen-ptx)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

*187k LOC Pure Rust &bull; 15 Crates (`13/15` `#![forbid(unsafe_code)]`) &bull; Zero C++/LLVM FFI &bull; `torch.compile(backend="strata")` &bull; `strata-serve` OpenAI+Anthropic Server &bull; 67 Milestones + Real Open-Weight Checkpoints*

</div>

---

## What's New in Strata `v1.0.1` (+ Milestone 67 Roofline LLM v2)

Building on **Strata `v1.0.0` (Project OMNISCIENCE, Milestones 55–66)**, **`v1.0.1`** adds **battle-tested real third-party HuggingFace SafeTensors & GGUF inference** plus **Milestone 67's whole-step CUDA Graph Roofline `GpuDenseLlmHandle` v2** — all verified across a **123-step live silicon gate**, **4 universal hardware backends**, and **6 NVIDIA GPU architectures** (`sm_75`/`sm_80`/`sm_89`/`sm_90`/`sm_90a`/`sm_100a`, `0` stack / `0` spills):

- **Real Open-Weight Checkpoint Proof & Roofline `GpuDenseLlmHandle` v2 (`v1.0.1` + M67):**
  - **40 zero-spill pure-Rust LLM decode PTX kernels** (`emit_llm_decode.rs`, `emit_llm_decode_v2.rs`, `emit_llm_decode_g32.rs`, `gpu_llm.rs`) verified across `sm_75..sm_100a`, collapsing an entire 28-layer `Qwen2.5-1.5B` step into **1 `cuGraphLaunch`** (`201` graph nodes) with fused QKV, Gate+Up+SwiGLU, RoPE+FlashDecode-GQA, 32-slot GPU-chained token ring, and `verify_batch(M<=16)` (`3.815e-6` GPU vs CPU parity).
  - **Roofline Group-32 Quantization (`StpkPackPreset::LosslessW4`, `W8Group32` @ `403.1 GB/s` + `sh_x`-cached `W5Group32Asym` @ `381.2 GB/s`):**
    - Real `Qwen/Qwen2.5-1.5B-Instruct` (`LosslessW4`, **`1,313.8 MiB`** VRAM): **`221.1–240.9 tok/s`** (`222.8 tok/s` live HTTP SSE), **`KL = 0.00327`** (`24.2×` lower KL vs v1.0.1), **`cos = 0.995953`**, `16/16` exact greedy match.
    - Real `Qwen/Qwen2.5-1.5B-Instruct` (`BF16 Lossless`, `3,001.4 MiB` VRAM): **`110.4–118.2 tok/s`** (`91.5%` HBM, `max_err = 5e-5`, `KL = 0.00000`, `cos = 1.000000`, `9/9` greedy parity vs PyTorch).
    - Real `Qwen/Qwen2.5-0.5B-Instruct` (`LosslessW4`, **`443.6 MiB`** VRAM): **`508.1–520.4 tok/s`** (`173` graph nodes, `3.07×` vs v1.0.1); real `Q4_K_M.gguf` (`133 Q5_0 + Q4_K + Q6_K + Q8_0`) served live over OpenAI/Anthropic SSE at **`198.8 tok/s`** (`57.7 ms` warm prefix TTFT).
  - **12+ Real-World Compatibility Fixes Permanently Gated (`v101_reality_contact.rs`):** Full HuggingFace `tokenizer.json` GPT-2 ByteLevel BPE (`bpe_hf.rs`), UTF-16 JSON surrogates, GGUF `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q2_K`/`Q3_K`/`Q4_K`/`Q6_K`/`Q8_0` + embedded GGUF tokenizer + `STTK0001` `.stpk` blob, `RawBf16` streaming packing, Qwen2/Llama attention biases & tied embeddings, ChatML/Llama-3/Gemma chat templates, and EOS stop-token termination.
- **4 Universal Hardware Backends from One `.str` Source (M61–M62):** Simultaneously compiles the exact same `.str` program to **NVIDIA PTX/CUBIN** (`sm_75`–`sm_100a`), **Apple Silicon Metal 4 / MSL 4.0** (`crates/strata-codegen-metal`, 13 Neural Accelerator kernels + 0-sync `MTL4CommandBuffer` DFlash 2 plan), **Binary Khronos Vulkan SPIR-V 1.6** (`crates/strata-codegen-spirv`, `0x07230203` + `CooperativeMatrixKHR`), and **Multi-Core Cache-Blocked SIMD CPU** (`crates/strata-codegen-cpu`) — verified with `strata doctor`.
- **One-Line `torch.compile(model, backend="strata")` & Strata Language 2.0 (M64):** Drop-in FX compiler accelerating completely unmodified PyTorch models (**Llama `1.22×–1.23×` / `1.42×` VRAM**, **Video-DiT `1.10×` / `1.18×` VRAM**, **ConvNeXt `1.10×–1.11×` / `1.31×` VRAM**, `cos >= 0.999999` Fwd+Bwd), plus `@target(...)`, `static_assert(...)`, LSP hover contracts, and `strata doctor`.
- **Self-Evolving Compiler (`strata evolve`), PipeLink & WAR-Sound Fence Elision (M63):** Thompson-sampling live GPU evolution turns cold Gen-0 scalar code into verified 0-spill Tensor Core + Split-K + fence-elided kernels (**`12.30–13.05×`** on `matmul.str`, **`6.72–10.22×`** on `t1.58`, **`15.63×`** on `qwen4_decode_native.str`, `0 B` spills, `0.000e0` parity).
- **Universal Inference Singularity, Anti-Cheat Integrity & Video-DiT / VLM (M55–M60):**
  - **Forensic Memory Auditor** (`verify_distinct_layer_allocations`, `0 B` aliased), **Wald-Unbiased `AdaptiveSpecController`** (`1.21×` prose / `2.93×` chat / `4.93×` code, `100%` greedy parity), and **`3.58 us` GPU FSM JSON Grammar** (`5.33×` faster fused W4+FSM 248K LM head, `50/50` RFC 8259 valid).
  - **Universal 5-Family Model Zoo** (`DeepSeek-V3/V4 MLA`, `Llama-3/4`, `Qwen2.5/3/4`, `Gemma-3/4`, `Mamba-2 SSD` — `4.77e-7 – 8.35e-7` FP32 parity, `8/8` greedy parity, `0.00e0` bitwise rollback).
  - **32-Head/CTA TC Absorbed `FlashMLA`** (**`9.37×` faster, `35.6× / 63.6×` less KV, `128K` live in `1.990 ms`**), **Sarathi Chunked Prefill** (`20.0 ms` p99 ITL under 32K injection), and **3-Tier Radix Cache** (`VRAM -> RAM -> NVMe`, `0.00e0` across server restart).
  - **`FWHT+GPTQ` Auto-Quantizer (`strata quantize`)** (`7.66×` GPU / `43.15×` CLI MSE cut, `KL < 0.01`), **`strata-zip v2`** (`0.00e0` BF16/FP8/W4/W5/KV), **Dual-TC 64-Adapter Multi-LoRA** (`+6.35%` overhead, **`18.10×`** vs PyTorch eager loop, zero-restart HTTP `/v1/lora/*`), **Sub-20us P2P AllReduce & Disaggregated Serving** (`2.16 us` 1-Shot, `11.29 us` fused `AR+RMSNorm`, `STRDAG01` TCP), and **11-Kernel Video-DiT / Flux + Any-Res VLM SSE** (**`3.42×`** Sliding-3D TC Video FA, **`2.07×` exact / `5.82×–5.95×` TaylorSeer**, **`2.82×` lower activation VRAM**).

---

## Live Silicon Scoreboard (Zero-Cheat Audited)

Every number below was **measured directly on real GPU hardware** via CUDA hardware events (`cuEventElapsedTime` / `torch.cuda.Event`), with multi-layer runs audited via `verify_distinct_layer_allocations()` (`aliased_bytes == 0`). Full scoreboards & raw JSONs live in [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md), [`bench/results/v101_real_checkpoints.json`](bench/results/v101_real_checkpoints.json), [`bench/results/m67_real_checkpoint_roofline.json`](bench/results/m67_real_checkpoint_roofline.json), and [`bench/CLOUD_ARENA_REPORT.md`](bench/CLOUD_ARENA_REPORT.md).

### 1. Real Open-Weight Checkpoints (`v1.0.1` + Milestone 67 Roofline v2 — RTX 2070 SUPER 8 GB, `sm_75`)

| Real Open-Weight Model | Precision / Preset | v1.0.1 Baseline | **Strata M67 Roofline v2 (Live)** | Peak VRAM | KL vs PyTorch/BF16 | Cosine | Verified Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | BF16 Lossless | `59.1 tok/s` | **`110.4–118.2 tok/s`** (`201` graph nodes) | `3,001.4 MiB` | **`0.00000`** | **`1.000000`** | **`1.87–2.00×` (`91.5%` HBM), `9/9` PyTorch parity (`5e-5`)** |
| `Qwen/Qwen2.5-1.5B-Instruct` | `LosslessW4` (`W8G32+W5G32Asym`) | `95.5–109.3 tok/s` (`KL=0.0792`) | **`221.1–240.9 tok/s`** (`222.8 tok/s` live SSE) | **`1,313.8 MiB`** | **`0.00327`** | **`0.995953`** | **`2.52×` speed, `24.2×` lower KL, `16/16` greedy match** |
| `Qwen/Qwen2.5-0.5B-Instruct` | `LosslessW4` (`W8G32+W5G32Asym`) | `108.4–165.4 tok/s` | **`508.1–520.4 tok/s`** (`173` graph nodes) | **`443.6 MiB`** | — | — | **`3.07×` faster**, live OpenAI + Anthropic SSE |
| `Qwen/Qwen2.5-0.5B-Instruct` | Real `Q4_K_M.gguf` (`133 Q5_0+Q4_K+Q6_K`) | Crash in v1.0.0 | **`198.8 tok/s`** live SSE (`57.7 ms` warm TTFT) | **`756.7 MiB`** | — | — | Embedded GGUF tokenizer + `output.weight` FP16 preserved |

### 2. Project OMNISCIENCE (`v1.0.0`, Milestones 55–66 — RTX 2070 SUPER 8 GB, `sm_75`)

| Pillar / Milestone | Workload | Strata (Live Measured) | Baseline / Reference (Live) | Verified Outcome & Integrity |
|---|---|---:|---|---|
| **M55 AdaptiveSpec + Grammar** | Wald Dynamic Spec (`16L`) & GPU FSM JSON (`V=248,320`) | **`1.21× / 2.93× / 4.93×`** \| **`3.58 us`** (`162.7 us` fused) | Fixed-W8 `0.94×` prose \| unmasked `866.7 us` | **`0 B` aliased**, **`5.33×`** fused FSM, **`50/50`** RFC 8259 JSON, `100%` parity |
| **M56 5-Family Model Zoo** | `DeepSeek-MLA`, `Llama-4`, `Qwen4`, `Gemma-3`, `Mamba-2` | **`4.77e-7 – 8.35e-7`** max FP32 logit err | PyTorch 2.6 CUDA refs (`<= 1e-5` gate) | **`5/5` families `8/8 (100%)`** greedy parity, **`0.00e0`** rollback |
| **M57 TC Absorbed FlashMLA** | `H=64`, `T=16K / 32K / 128K` + 3-Tier Radix + Sarathi | **`0.267 / 0.526 / 1.990 ms`** (`144 MiB` @ `128K`) | PyTorch Uncomp `2.499 / 4.320 ms` | **`9.37× / 8.21×` faster**, **`35.6× / 63.6×` less KV**, **`0.00e0` NVMe restart**, **`20.0 ms` p99 ITL** |
| **M58 Quant + Zip2 + Multi-LoRA** | `FWHT+GPTQ` + `strata-zip v2` + Dual-TC 64-Adapter LoRA | **`7.66×` MSE (`KL=0.0045`)** \| **`0.566 ms` (`+6.35%`)** | RTN 4b \| PyTorch 64-LoRA `10.248 ms` | **`18.10×` faster Multi-LoRA**, **`0.00e0` zip v2 (BF16/FP8/W4/W5/KV)**, 0-restart `/v1/lora/*` |
| **M59 P2P AllReduce + Disagg** | 1-Shot / 2-Shot P2P AR + Fused `AR+RMSNorm` + Disagg TCP | **`2.16 us`** (`2.62×`) \| **`11.29 us`** fused (`2.52×`) | PyTorch `5.67 us` \| unfused `28.47 us` | **`0.00e0`** 1S/2S err, **`100%`** disagg parity (Llama/Qwen4/Mamba-2) |
| **M60 Video-DiT / Flux + VLM** | 12L Video-DiT (`D=1024, H=16, N=2048`) + 3D FA + VLM SSE | **`0.478 ms`** 3D FA \| **`668.7 / 238.3 ms`** \| **`528.3 MiB`** | PyTorch FP16+SDPA `1,387.1 ms` / `1,490.1 MiB` | **`3.42×` 3D FA**, **`2.07×` exact / `5.82×–5.95×` TaylorSeer**, **`2.82×` less VRAM**, `0 B` aliased |
| **M63 `strata evolve`** | Cold-Start Thompson-Sampling Live GPU Evolution (6 gens) | **`20.70 us`** matmul \| **`34.85 us`** qwen4 | Cold Gen-0 scalar | **`12.30–13.05×` matmul / `6.72–10.22×` t1.58 / `15.63×` qwen4**, `0 B` spills, `0.000e0` |
| **M64 `backend="strata"`** | One-Line `torch.compile(model, backend="strata")` (Unmodified) | **Llama `1.22×` (`1.42×` VRAM)** \| **DiT `1.10×`** \| **CNX `1.11×`** | Unmodified PyTorch 2.6 CUDA Fwd+Bwd | **`cos >= 0.999999` Fwd+Bwd**, **`strata doctor` 4/4 backends + 6/6 0-spill CUBINs** |

### 3. Project HYPERION, Cloud NVIDIA L4 (`sm_89`) & Strata 8.0 Highlights

| Workload & Hardware | Strata (Live Measured) | PyTorch / cuBLAS / `torch.compile` (Live) | Verified Outcome |
|---|---:|---|---|
| **Qwen4-35B-A3B 40L Decode (`RTX 2070S 8 GB`)** | **`38.3 tok/s`** (strict distinct 40L hetero @ `25%` cold) \| **`515–542`** (`DFlash2 W=8` banked) \| **`4,357`** (`16L` resident) | `0 B` aliased Pillar 1 audit (`96.8%` GDDR6 248K sampler `4.81×`) | **`93.7%` HBM** W4/W5 MoE (`6.18×`), **`0.00e0`** DeltaNet rollback (`2.1 us`) |
| **566.5M Sparse Hybrid LM & 1.0B-Live ViT-L/16 on 8 GB** | `566.5M` LM in **`5.33 GiB`** (`1,660 tok/s`); `1.0B` ViT-L in **`4.10 GiB`** | PyTorch **OOMs** on both (+ `1024px` Gram & `B=16` ViT-B) | **`O(1)` `4.0 MiB` bit-reversible AD (`95.5×`)**, `0.88 bpw` `BasisMoE`, `8-bit` Philox-SR & `Q16` AdamW |
| **350-Step Identical-Weight DINOv3 Time-to-Quality** | **`0.322 s`** to target (`2.030 s` total, `166.2 MiB`) | `8.527 s` to target (`29.416 s` total, `239.9 MiB`) | **`26.48×` faster TTQ**, `14.49×` wall-clock (`Linear 92.7%` exact) |
| **Cloud NVIDIA L4 (`sm_89`, CUDA 13.0, Linux Triton `3.8.0`)** | Raw `4096³` BF16 **`61.20 TF/s`** \| 12L ViT **`200.9 ms`** \| 65k iBOT **`8.97 ms`** | cuBLAS `57.31 TF/s` \| `torch.compile` `213.8 ms` / `17.86 ms` | **`1.07×` vs cuBLAS**, **`1.065×–3.78×` vs `torch.compile`**, real-data `288.7M` MoE LM (`val_ppl 37853->137.3`) |
| **Pure `.str` Native `8L ViT-B/16` / `Hybrid MoE` / `Qwen4`** | **`24.73 / 3.25 / 2.94 ms`** (0 Rust model bypasses) | PyTorch `33.47 / 16.55 / 15.01 ms` | **`1.35×` / `5.09×` / `5.10×` faster** compiled straight from `.str` |

---

## A Taste of Strata `v1.0.1`

### 1. Strata Language 2.0 (`.str`) — Multi-Backend `@target`, `static_assert` & Memory Tiers

```strata
@target(sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a, m6_metal4, spirv_coopmat, cpu)
fn ternary_ffn<B, T, D>(
    x_hbm: Tensor<bf16, [B * T, D], HBM>,
    w_hbm: Tensor<t1.58, [D, 4 * D], HBM>,
) -> Tensor<bf16, [B * T, 4 * D], HBM> {
    static_assert(64 % 32 == 0, "warp tile alignment");
    let x = load_reg(load_sram(x_hbm));
    let w = unpack<bf16>(load_reg(load_sram(w_hbm)));
    return store_hbm(store_sram(silu(x @ w)));
}
```

### 2. One-Line `torch.compile(model, backend="strata")` on Unmodified PyTorch Models

```python
import torch
import strata_torch  # registers backend="strata" & all zero-copy CUDA custom_ops

model = MyLlamaOrVideoDiTModel().cuda().half()
fast_model = torch.compile(model, backend="strata")  # auto-fuses FA2, SwiGLU, AdaLN, DWConv7x7, RMSNorm

with strata_torch.profile(name="train_step") as prof:
    loss = fast_model(x).sum()
    loss.backward()
print(prof.format_table())
```

### 3. Pack & Serve Real HuggingFace SafeTensors or GGUF Models (OpenAI + Anthropic SSE)

```bash
# Roofline Group-32 LosslessW4 packing (KL < 0.004, 240+ tok/s on Qwen2.5-1.5B) or BF16 lossless
strata pack --model ./Qwen2.5-1.5B-Instruct --preset lossless-w4 --out qwen2.5-1.5b.stpk
strata pack --model ./qwen2.5-0.5b-instruct-q4_k_m.gguf --preset lossless --out qwen2.5-0.5b.stpk

# Pure-Rust zero-unsafe HTTP/1.1 + SSE server (OpenAI /v1/chat/completions, Anthropic /v1/messages, /v1/lora/*)
strata-serve --model qwen2.5-1.5b.stpk --bind 127.0.0.1:8080 --tp 1 --ep 1
```

---

## Workspace Architecture (15 Crates, Strict One-Way Cargo DAG)

**13 of 15 crates** (the entire compiler, all 4 codegen backends, CLI, LSP, and `strata-serve`) enforce `#![forbid(unsafe_code)]`, zero `todo!()`/`unimplemented!()`, and zero `unwrap()`/`expect()`/`panic!()` in library production code (audited dynamic CUDA/NCCL/C-ABI FFI is isolated strictly to `strata-runtime` and `strata-py`).

```mermaid
flowchart LR
    SRC[".str Source (Lang 2.0)"] --> SYN["1. strata-syntax\nLexer, Pratt AST, @target, fmt"]
    SYN --> TYP["2. strata-types\nShapes, t1.58/u2/fp4/fp8, Tiers, static_assert"]
    TYP --> IR["3. strata-ir\nTensorIR / TileIR / SchedIR + Verifier"]
    IR --> AD["4. strata-autodiff\nVJP + STE + Reversible O(1) + Remat"]
    IR --> RF["5. strata-roofline\nA100/H100/B200/L4/M6 + NVLink"]
    IR --> OPT["6. strata-opt\nTC Fusion, PipeLink, Evolve, FWHT+GPTQ"]
    AD --> OPT
    RF --> OPT
    OPT --> CPU["7. strata-codegen-cpu\nMulti-Core SIMD CPU Oracle"]
    OPT --> MTL["8. strata-codegen-metal\nApple Silicon Metal 4 / MSL 4.0"]
    OPT --> SPV["9. strata-codegen-spirv\nBinary Vulkan SPIR-V 1.6"]
    OPT --> PTX["10. strata-codegen-ptx\nPure-Rust PTX sm_75..sm_100a + LLM v2"]
    PTX --> RT["11. strata-runtime\nCUDA/NCCL, GpuDenseLlmHandle v2, HF/GGUF, Radix"]
    CPU --> CLI["15. strata-cli\nstrata compile|evolve|doctor|quantize|pack|profile"]
    MTL --> CLI
    SPV --> CLI
    RT --> CLI
    RT --> SRV["14. strata-serve\nOpenAI/Anthropic SSE, VLM, Multi-LoRA, Disagg"]
    RT --> PY["12. strata-py\nC-ABI cdylib -> strata_torch + backend='strata'"]
    RF --> LSP["13. strata-lsp\nZero-Dep JSON-RPC LSP + VS Code .vsix"]
```

| Layer | Crate | Safety | Responsibility |
|---:|---|---|---|
| 1 | [`crates/strata-syntax`](crates/strata-syntax) | `forbid(unsafe)` | Lexer, Pratt parser, `ariadne` diagnostics, canonical `strata fmt`, `@target`, `static_assert`, `TMEM`/`Jagged`/`fp8`/`fwht` |
| 2 | [`crates/strata-types`](crates/strata-types) | `forbid(unsafe)` | Canonical symbolic `DimExpr` algebra, `t1.58`/`u2`/`fp4`/`fp8`/`bf16`/`f32`/`i32`, `HBM`/`SRAM`/`TMEM`/`REG`, `Jagged`, `CollectiveOp` |
| 3 | [`crates/strata-ir`](crates/strata-ir) | `forbid(unsafe)` | Arena-backed SSA `TensorIR`, `TileIR`, L2-affinity `SchedIR`, mandatory verifiers, 224- & 300-seed differential fuzzers |
| 4 | [`crates/strata-autodiff`](crates/strata-autodiff) | `forbid(unsafe)` | Symbolic VJP, STE & `Op::Fwht` VJPs, collective VJPs, exact bit-reversible `O(1)` coupling pass, `vram_cap` remat |
| 5 | [`crates/strata-roofline`](crates/strata-roofline) | `forbid(unsafe)` | Static & live-probed roofline (`A100`, `H100`, `B200`, `L4`, `Apple-M6-32GB-Metal4`, NVLink `600–1800 GB/s`, `[W0301–W0306]`) |
| 6 | [`crates/strata-opt`](crates/strata-opt) | `forbid(unsafe)` | DAG & TC fusion, `PipeLink` megakernel linker, Thompson-sampling `evolve`, `FWHT+GPTQ` quantizer, Superopt v2, VRAM/offload planner |
| 7 | [`crates/strata-codegen-cpu`](crates/strata-codegen-cpu) | `forbid(unsafe)` | Multi-core cache-blocked SIMD CPU oracle (`std::thread::scope`, `f32`/`bf16`/`f64`, FP8, FWHT, SPMD collectives, `TileIR`) |
| 8 | [`crates/strata-codegen-metal`](crates/strata-codegen-metal) | `forbid(unsafe)` | Direct `TensorIR -> MSL 4.0` compiler, 13 Apple Silicon Metal 4 Neural Accelerator kernels, static `verify_msl`, `MTL4CommandBuffer` plans |
| 9 | [`crates/strata-codegen-spirv`](crates/strata-codegen-spirv) | `forbid(unsafe)` | Direct binary Khronos Vulkan SPIR-V 1.6 (`0x07230203`) emitter with `CooperativeMatrixKHR` + pure-Rust binary SSA/CFG `verify_spirv` |
| 10 | [`crates/strata-codegen-ptx`](crates/strata-codegen-ptx) | `forbid(unsafe)` | Pure-Rust PTX 8.0–8.7 (`sm_75`–`sm_100a`): 40-kernel LLM Decode v2 (`W8G32`/`W5G32Asym`/BF16/W4/W5), FA4, `FlashMLA`, Video-DiT, Multi-LoRA, P2P AllReduce, Grammar FSM, FP8, `strata-zip v2`, `BasisMoE`, Qwen4, Hopper `wgmma`+PDL, Blackwell `tcgen05`+`mxf4`, WAR-sound fence elision, strict verifier |
| 11 | [`crates/strata-runtime`](crates/strata-runtime) | Audited FFI | Dynamic `nvcuda`/`libcuda`/`nccl` FFI, `GpuDenseLlmHandle` v2 (whole-step CUDA Graph + `verify_batch`), HF `tokenizer.json` ByteLevel BPE (`bpe_hf.rs`), full GGUF v3 (`Q4_0..Q8_0`) & sharded SafeTensors, `cuLink*` CUBIN verifier, anti-aliasing auditor, `AdaptiveSpec`, 3-Tier Radix (VRAM/RAM/NVMe), `evolve_runner`, AVX2+FMA hetero MoE |
| 12 | [`crates/strata-py`](crates/strata-py) | Audited FFI | Zero-copy C-ABI `cdylib` powering [`python/strata_torch`](python/strata_torch) (16 modules incl. `compiler_backend.py`, `diffusion.py`, `serve.py`, `qwen4.py`, `vision.py`, `basis_moe.py`, `reversible.py`) |
| 13 | [`crates/strata-lsp`](crates/strata-lsp) | `forbid(unsafe)` | Zero-dependency JSON-RPC 2.0 LSP server (`diagnostics`, `hover`, `definition`, `@target`/`static_assert`) + self-contained VS Code extension [`editors/vscode-strata`](editors/vscode-strata) |
| 14 | [`crates/strata-serve`](crates/strata-serve) | `forbid(unsafe)` | HTTP/1.1 + SSE inference server: 5-family Model Zoo, OpenAI + Anthropic + VLM `image_url`, ChatML/Llama-3/Gemma templates, EOS stop, GPU FSM JSON grammar, Sarathi chunked prefill, `/v1/lora/*`, disaggregated `STRDAG01` TCP |
| 15 | [`crates/strata-cli`](crates/strata-cli) | `forbid(unsafe)` | `strata check \| fmt \| ir \| grad \| roofline \| opt \| compile \| emit-ptx \| run \| train \| chat \| sample \| pack \| quantize \| tune \| hw-probe \| superopt \| evolve \| doctor \| profile \| bench` |

---

## Quickstart

### Prerequisites
- **Rust toolchain** (Edition 2024, `rustc >= 1.85`) — builds and runs all 4 compiler backends (`PTX`, `Metal 4`, `SPIR-V 1.6`, `SIMD CPU`) with **zero C++, LLVM, or CUDA toolkit required**.
- **Optional NVIDIA GPU** (`sm_75`+ driver) — unlocks live CUDA execution, `GpuDenseLlmHandle` v2 whole-step CUDA Graph inference, `cuLink*` CUBIN verification, `strata evolve`, `strata doctor` 6/6 CUBIN checks, and `strata_torch`.
- **Optional Python 3.10+ & PyTorch 2.4+** — for `strata_torch` and `torch.compile(backend="strata")`.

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

# Self-evolve a .str kernel live on GPU (Thompson sampling -> 0-spill TC CUBIN)
cargo run -p strata-cli -- evolve examples/matmul.str --generations 6
```

### 2. Package & Install `strata_torch` `v1.0.1` Wheel + VS Code Extension

```bash
# Build all binaries, PEP 427 strata_torch-1.0.1 wheel (.whl), VS Code .vsix & SHA256SUMS.txt into dist/
python tools/package_release.py

# Install the zero-copy PyTorch wheel (includes torch.compile(backend="strata") + 16 modules)
pip install dist/strata_torch-1.0.1-*.whl
python python/strata_torch/test_strata_torch.py

# Install the self-contained VS Code extension
code --install-extension dist/strata-lang-1.0.1.vsix
```

### 3. Reproduce the Universal Singularity Crucible, Cloud/Metal 4 Arena & 123-Step Gate

```bash
# Single 16-second 6-pillar live silicon proof (all Strata breakthroughs together)
python bench/universal_crucible_v1.py

# Unified multi-hardware arena (RTX 2070S / L4 / A100 / H100 / B200 / RTX 5090 / Apple M6 Metal 4)
python tools/strata_cloud_arena.py --dry-run
python tools/bench_macos_metal4.py --dry-run

# Full 123-step live silicon verification gate
python tools/gate.py
```

---

## Documentation

- [`SPEC.md`](SPEC.md) — Canonical language grammar, type system, sub-byte/FP8/FWHT/Group-32 layouts, memory hierarchy, SSA IR invariants, and multi-backend contracts.
- [`ROADMAP.md`](ROADMAP.md) — Complete milestone engineering log from Phase 0 through Milestone 67 (`v1.0.1` + Strata 11.0 Project SINGULARITY).
- [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md) — Complete Anti-Cheat Live Silicon Scoreboard, Real Open-Weight Checkpoint Results & Multi-Architecture Thermodynamic Roofline Ledger.
- [`bench/CLOUD_ARENA_REPORT.md`](bench/CLOUD_ARENA_REPORT.md) — Live NVIDIA L4 (`sm_89`, CUDA 13.0) Linux Triton / `torch.compile` Arena & Real-Data Scale Training Report.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Dependency DAG rules, compiler invariants, and verification workflows.
- [`SECURITY.md`](SECURITY.md) — Safety boundary and vulnerability reporting.

---

## License

Strata is dual-licensed under either of:

- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT))
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.
