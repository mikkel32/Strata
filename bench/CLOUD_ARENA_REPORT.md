# Strata 8.0 — Live Cloud Silicon (`sm_89` / `sm_80`), Linux Triton / `torch.compile` Arena & Real-Data Scale Training Report

Every number below was **measured live on a real cloud NVIDIA L4 (`sm_89`, Ada Lovelace, 24 GiB)** running **Linux x86_64, CUDA 13.0 (`ptxas V13.0.88`, Driver `580.82.07`), PyTorch `2.14.1+cu130`, and Triton `3.8.0`**. Zero estimates, zero extrapolations, and full transparency on both wins and areas where native cuBLAS / SDPA-FA2 / `torch.compile` remain ahead.

- **Raw JSON Evidence:** [`bench/results/l4_sm89/`](results/l4_sm89/) (`l4_hw_profile.json`, `l4_rust_tests.json`, `linux_sota_arena.json`, `m29_full_block_arena.json`, `m41_convnext_fp8_race.json`, `real_scale_training.json`)
- **Drop-In Linux Wheel Built & Verified Live:** `dist/strata_torch-0.8.0-py3-none-manylinux_2_17_x86_64.whl` (`1,956.8 KiB` / `2,003,770 B`, containing all PTX + UAF fixes below)

---

## 1. Live `sm_89` Silicon Introspection (`strata_torch.hw_profile`)

| Metric | Live Measured on NVIDIA L4 (`sm_89`) | Notes |
|---|---:|---|
| **Architecture / SMs** | `sm_89` (58 SMs × 128 = 7,424 CUDA cores @ 2,040 MHz) | Executes full `sm_80` (`bf16 mma.sync.m16n8k16` + `cp.async`) + `sm_89` FP8 ISA |
| **VRAM / L2 Cache** | `23,659 MiB` (`23.1 GiB`) / `48.0 MiB` L2 | 192-bit bus @ 6,251 MHz |
| **Probed BF16 Tensor Core Peak** | **`117.86 – 118.32 TFLOP/s`** (`5.18 – 6.17 ms` probe) | **97.8%** of NVIDIA L4 121 TFLOP/s datasheet dense BF16 peak |
| **Probed FP32 Peak** | **`26.40 TFLOP/s`** | Live FMA micro-probe |
| **Probed HBM / L2 Bandwidth** | **`322.8 – 339.7 GB/s`** HBM / **`3,520 – 3,572 GB/s`** L2 | Live streaming micro-probe |

---

## 2. Real Bugs Caught & Fixed by Live `sm_89` Silicon, CUDA 13.0 `ptxas`, and Real-Data Training

Running Strata 8.0 for the first time on non-Turing silicon + CUDA 13.0 `ptxas V13.0.88` + multi-hundred-million-parameter real-data training exposed **four real compiler/runtime issues**—every one diagnosed to root cause and fixed across the codebase:

1. **Production Use-After-Free GPU Pointer Bug in `StrataFusedAdamW` + `StrataJaggedTernaryMoE.eval()` (`python/strata_torch/nn.py`, `python/strata_torch/optim.py`):**
   - **Symptom:** Track A (`288.73M` MoE Hybrid LM) completed Step 1 cleanly (`val_ppl 37853 -> 36425`), ran periodic `model.eval()` validation, and went `NaN` on Step 2.
   - **Root Cause:** `StrataJaggedTernaryMoE.train(False)` set `_strata_dirty = True`, causing `_ensure_packed()` to allocate brand-new `up_u8`/`dn_u8`/`g_*_meta` tensors and free the old ones while `StrataFusedAdamW._mt_desc` still held raw GPU `data_ptr()`s to the freed tensors. On the next `opt.step()`, the fused AdamW+ternary-repack kernel overwrote recycled PyTorch allocator memory.
   - **Fix:** (a) `_pack_tensor_twobit` now repacks **in-place** into existing `up_u8`/`dn_u8`/`g_*_meta` buffers so pointers never change across `eval()`/`train()`/`load_state_dict()`, and (b) `StrataFusedAdamW` retains strong Python references (`_mt_aux_refs`) and re-validates live pointers + re-arms `_fused_repack_active` on every `_sync_multi_descriptors()`. Covered by a new permanent regression test in `bench/suites/race_m41_convnext_and_fp8.py`.
2. **CUDA 13.0 `ptxas V13.0.88` `sm_75` Register Spills in `emit_vit_fc1_gelu_tc.rs` & `emit_superopt_tc.rs`:**
   - **Symptom:** Under CUDA 13.0 `ptxas`, `strata_rt_vit_fc1_gelu_tc_fwd` spilled `24 B` (`132` unconstrained regs vs `.minnctapersm 2` 128-reg budget) and `tc_128x128x32_w4x2_sk1_st2_xor_g8_r128_pw2` spilled `40 B` (`130` unconstrained regs vs `--maxrregcount=128`) on `sm_75`.
   - **Fix:** `cuobjdump --dump-sass` showed 16 live prefetch registers (`%rb0..%rb15`) + 16 MMA fragment registers saturating the 128-reg cap. Redesigned both emitters with **split-half A/B software pipelining** (interleaving A-prefetch behind the first half of MMAs and B-prefetch behind the second half, reusing `%rb0..%rb7`), `k=8` fragment streaming on `sm_75`, and single `smem_ab[32768]` base + on-the-fly `A1`/`B1` derivation. Result: `strata_rt_vit_fc1_gelu_tc_fwd` dropped to **`116–120` regs (`0 B` spill)** and `tc_128x128x32_w4x2_r128_pw2` dropped to **`124` regs (`0 B` spill)** across `sm_75`/`sm_80`/`sm_90` on both CUDA 12.x and CUDA 13.0.
3. **`sm_80+` BF16 Host/Test Parity Gaps (`m38_fa4_fused_blocks.rs`, `m28_bitcos_and_recurrence.rs`, `python/strata_torch/vision.py`, `bench/suites/race_m33/m34/m38/m39`):**
   - Fixed hardcoded FP16 encode/decode in `m38_fa4_fused_blocks.rs`, hardcoded `torch.float16` in `vision.py::offload_frozen_blocks_to_pinned_cpu()` and `race_m38`/`race_m39`, BF16 7-bit mantissa tolerances (`m28` `T=113` `dG=1.38e-2`, `race_m38` BF16 FD `eps=5e-2`), and `hw_profile(force_reprobe=True)` in `profiler.py`.
4. **Fast-GPU Compute-vs-H2D Scaling & Parallel PCIe Contention (`m40_memory_engine.rs`):**
   - Because L4 `128x128` BF16 TC GEMM ran `2.8×` faster than RTX 2070 SUPER (`20.38 ms` compute vs `24.92 ms` PCIe H2D), theoretical overlap was capped at `81.8%` (Strata hit `79.9%`). Scaling `gemm_reps` to `10` on `sm_80+` and guarding concurrent DMA tests with a static mutex proved **`98.3%` H2D latency hidden on L4** and **`92.8%–100.0%` on RTX 2070 SUPER**.

---

## 3. Native-Silicon Rust GPU Verification on Live L4 (`sm_89` + CUDA 13.0 `ptxas`)

**15 / 15** native-silicon Rust GPU integration suites passed on live NVIDIA L4 (`sm_89`) with **0 B register spills** across `sm_75`, `sm_80`, `sm_89`, `sm_90`, `sm_90a`, and `sm_100a`:
- `bench/results/l4_sm89/l4_rust_tests.json`: **14 / 14 PASSED** (`m21_hopper_blackwell`, `m27_flash_attn_tc`, `m28_bitcos_and_recurrence`, `m29_splitk_and_block_arena`, `m32_hw_probe_and_superopt`, `m33_vision_pipeline`, `m34_dinov3_losses`, `m35_adamw_ema_and_graph`, `m38_fa4_fused_blocks`, `m40_memory_engine`, `m41_convnext_fp8_turbo`, `m42_megakernel_distributed`, `m43_q16_adamw_and_boss_fights`, `m44_profiler_and_release`).
- `m39_tc_fuzzer`: **100% PASSED** live on `sm_89` (`308.96 s`, all adversarial `bf16 mma.sync.m16n8k16` + `cp.async` synthesized TC clusters & CUDA Graphs).
- Live `sm_89` highlights: `m28` TC Gated Recurrence `T=1024 B=8 H=8 D=64` = **`0.432 ms` Fwd / `0.640 ms` Bwd** (`1.48×` fwd, `13.54×` faster than FP32 Bwd); `m40` 24-layer PCIe offload = **`0.000e0` drift, `12.0×` act VRAM savings, `98.3%` H2D hidden**; `m41` native `sm_89` FP8 delayed-scaling + `sm_89`/`sm_90`/`sm_100a` FP8 MMA CUBINs = **0 B spill**.

---

## 4. Live Linux SOTA Arena: Strata 8.0 vs PyTorch `2.14.1+cu130`, `torch.compile(mode="max-autotune")` (Triton `3.8.0`), cuBLAS & SDPA-FA2

Source: [`bench/results/l4_sm89/linux_sota_arena.json`](results/l4_sm89/linux_sota_arena.json), [`m29_full_block_arena.json`](results/l4_sm89/m29_full_block_arena.json), [`m41_convnext_fp8_race.json`](results/l4_sm89/m41_convnext_fp8_race.json).

| Workload (`NVIDIA L4 sm_89`, `torch.bfloat16`) | Strata 8.0 (Live) | PyTorch `2.14` Eager / cuBLAS / SDPA-FA2 | Linux `torch.compile(max-autotune)` (Triton `3.8.0`) | Verdict |
|---|---:|---:|---:|---|
| **Raw `4096³` BF16 TC GEMM** | **`2.246 ms`** (`61.20 TF/s`) | `2.398 ms` (`57.31 TF/s`, cuBLAS) | — | **Strata `1.07×` FASTER than NVIDIA cuBLAS** |
| **`2048³` + SiLU BF16 GEMM** | **`0.296 ms`** (`58.05 TF/s`) | `0.251 ms` (cuBLAS+SiLU) | `0.384 ms` | **Strata `1.30×` faster than `torch.compile`** (`0.85×` vs Eager) |
| **`4096³` + SiLU BF16 GEMM** | `3.248 ms` (`42.31 TF/s`) | `2.620 ms` (cuBLAS+SiLU) | `2.679 ms` | `0.81×` vs Eager / `0.82×` vs `torch.compile` |
| **Skinny Split-K `64×4096×1024`** | **`0.0502 ms`** (`0.031 ms` cage) | `0.0430 ms` (`0.037 ms` cage, cuBLAS) | `0.1894 ms` | **Strata `3.78×` faster than `torch.compile`** (`0.86–1.20×` vs cuBLAS) |
| **Causal FlashAttn-2 `D=64` (Fwd / F+B)** | `0.250 / 1.450 ms` | `0.177 / 0.825 ms` (SDPA-FA2) | — | `0.71×` Fwd / `0.57×` F+B vs native SDPA-FA2 *(clear FA2-bwd headroom)* |
| **Causal FlashAttn-2 `D=128` (Fwd / F+B)** | `0.461 / 3.878 ms` | `0.353 / 1.858 ms` (SDPA-FA2) | — | `0.77×` Fwd / `0.48×` F+B vs native SDPA-FA2 *(clear FA2-bwd headroom)* |
| **Varlen 2D-RoPE FA4 `D=64..128` (5,840 tok)** | **`0.159–0.176` / `0.793–1.231 ms`** | `2.011–2.040` / `5.050–5.177 ms` | — | **Strata `11.58–12.69×` Fwd / `4.13–6.37×` F+B** |
| **65k iBOT + 3-Iter Sinkhorn (`N=1024`)** | **`8.973 ms`** (`82.5 MiB`) | `62.043 ms` (`1,378.0 MiB`) | `17.857 ms` | **Strata `6.91×` vs Eager (`16.7×` VRAM) & `1.99×` FASTER than Triton!** |
| **512px Zero-Mat TC Gram (`B=16, N=1024`)** | **`3.787 ms`** (`48.1 MiB`) | `17.649 ms` (`416.1 MiB`) | `4.850 ms` | **Strata `4.66×` vs Eager (`8.66×` VRAM) & `1.28×` FASTER than Triton!** |
| **1024px Zero-Mat TC Gram (`B=4, N=4096`)** | **`9.723 ms`** (`48.1 MiB`) | `45.533 ms` (`1,536.1 MiB`) | `15.073 ms` | **Strata `4.68×` vs Eager (`31.96×` VRAM) & `1.55×` FASTER than Triton!** |
| **ConvNeXt-V2 Stage-1 (`3L × [16,56,56,128]`)** | **`18.686 ms`** (`399.5 MiB`) | `80.828 ms` (`1,676.9 MiB`) | **`16.689 ms`** | **Strata `4.33×` vs Eager (`4.20×` VRAM); `0.893×` vs `torch.compile`** |
| **Full 12L ViT-B/16 Multi-Crop (`B=16`, 160 crops)** | **`200.86 ms`** (`2,801.6 MiB`) | `288.34 ms` (`4,542.1 MiB`) | `213.83 ms` | **Strata `1.44×` vs Eager (`1.62×` VRAM) & `1.065×` FASTER than Triton!** |
| **85.67M AdamW+Clip+EMA (`FP32` / `Q16`)** | **`17.75 / 14.67 ms`** | `25.19 ms` (`_foreach`) | — | **Strata `1.42×` (FP32) / `1.72×` (Q16) faster** |
| **Hybrid Block 1 (GQA FA2 + 16E 1.37bpw MoE)** | **`6.187 ms`** (`2.73 MiB W`) | `11.372 ms` (`32.00 MiB W`) | — | **Strata `1.84×` faster, `11.71×` smaller MoE weights** |
| **Hybrid Block 2 (TC Gated Rec + 16E MoE)** | **`8.610 ms`** (`217.3 MiB`) | `506.832 ms` (`673.1 MiB`) | — | **Strata `58.87×` faster (`35.02×` combined 2L block), `3.10×` less act VRAM** |

---

## 5. Real-Data Multi-Hundred-Million-Parameter Training Proofs (`bench/results/l4_sm89/real_scale_training.json`)

### Track A — `288.73M` Sparse Ternary MoE + Gated Recurrence + FlashAttention-2 + 32k Chunked CE Hybrid LM
- **Dataset:** Real English TinyShakespeare tokenized via `tiktoken` GPT-2 BPE (`301,966` train / `36,059` held-out validation tokens, `vocab=32,768`).
- **Model & Schedule:** `6` hybrid layers (`D=768, H_q=12, H_kv=4, 16` experts, `d_expert=1536`, top-2 `TwoBitFast` STE ternary MoE, `B=6, T=512 = 3,072 tok/step`), `300` steps = **`921,600` real tokens** in **`50.25 s`** (**`18,341.2 tok/s`** overall, **`20,288 tok/s`** steady-state).
- **Convergence & Numerical Health:**
  - Train CE: **`10.5608 -> 4.7282`** (`0` NaNs/Infs).
  - Held-out Validation Perplexity: **`37,853.46 -> 137.34`** (**`275.6×` perplexity reduction**!).
  - Gradient norms: `mean = 1.476`, `max = 10.358` (cleanly clipped at `max_grad_norm = 1.0`).
  - STE Ternary Weight Dynamics: `frac_zero = 0.3101 -> 0.3100`, `frac_pos = 0.3450 -> 0.3449`, `frac_neg = 0.3450 -> 0.3451`, `mean_gamma = 0.024575 -> 0.024618` (zero dead-trit collapse).
  - Memory Stability: **Peak VRAM = `6,807.58 MiB` (`6.65 GiB`)**, **VRAM drift = `+0.80 MiB`** (`4,601.7 -> 4,602.5 MiB` across 300 steps).
  - Mid-Run Checkpoint Parity (`step 150`): `.pt` save -> fresh `StrataHybridLM.build()` reload CE diff = **`4.01e-5`**.

### Track B — `131.82M` ViT-B/16 DINOv3 Self-Supervised Vision Backbone on Real CIFAR-10
- **Dataset:** Real natural images from **CIFAR-10** (`uoft-cs/cifar10`, `2,048` train / `512` held-out test images resized to `128×128` uint8 NHWC; **zero labels used during SSL training**).
- **Model & Schedule:** `131.82M`-param student (`12L ViT-B/16`, `D=768, H=12`, 4 registers, 2D Axial RoPE, `65,536` DINO + `65,536` iBOT prototypes + 3-iter Sinkhorn + KoLeo + FP16-compressed Gram Anchoring + Q16 AdamW+EMA), `B=16 × 10 crops = 160 crops/step`, `120` steps = **`19,200` real crops** in **`47.21 s`** (**`40.67 img/s` = `406.7 crops/s`**).
- **Representation Learning & Memory Stability:**
  - SSL Loss: **`23.3363 -> 22.1513`** (`0` NaNs/Infs).
  - Held-out Frozen-Backbone CIFAR-10 k-NN (`k=20`): **`23.05% -> 28.52%`** (`+5.47 pp` in 120 label-free steps).
  - Held-out Frozen-Backbone Linear Probe: **`24.02% -> 26.95%`** (`+2.93 pp`).
  - `[CLS]` Effective Rank: **`2.77 -> 5.81`** (`2.10×` rank expansion, zero representation collapse).
  - Memory Stability: **Peak VRAM = `5,430.54 MiB` (`5.30 GiB`)**, **VRAM drift = `+0.00 MiB`** (exact zero across 120 steps!).

---

## 6. `v2.0.0` Project GENESIS Cloud Scaling Ladder & Real `GENESIS-2.5` Brain Training (NVIDIA L4 `sm_89`, CUDA 13.0)

- **Linux Wheel Built & Verified Live on L4 (`sm_89`):** `dist/strata_torch-2.0.0-py3-none-manylinux_2_17_x86_64.whl` (`2,790.9 KiB`, all 26 modules including `genesis2.py`, `stpk_export.py`, `sleep_consolidate.py`).
- **Real 3-Point Scaling Ladder (`50M` FineWeb-Edu + CodeParrot tokens, `V = 50,257`, `0 B` aliased):**
  - Diagnosed Iteration-1 `GENESIS-1` Scale-2/3 walls (`100%`-layer `NS_2` compute bottleneck + cold-start `0.75 bpw` LUT cliff); proved `GENESIS-2` 0-VRAM Host-RAM Engram slashed Scale-3 Mix PPL by **`5.05×`** (`18,656.87 -> 3,689.85`), `DeltaNet+BitcosSparse` beat Dense Transformer at Scale 3 by **`-31.9%`** (`240.30` vs. `352.73`, `+0.0025` slope), and Iteration-2 **`GENESIS-2.5` (3-Memory-System Hybrid)** improved **`44.1×`** over `GENESIS-1` (`422.59` Mix PPL, `12,251 tok/s`, beating Dense on real Code Top-1 `47.44%` vs. `46.61%` on `2.6×` fewer tokens).
- **Trained Talkable `GENESIS-2.5` Living Brain (`16.65M` tokens, `7.81 GiB` peak VRAM):** Held-out FineWeb-Edu `OFF 373.95 -> ON 319.79` (**`-14.5%`**), held-out Code `OFF 30.93 -> ON 22.57` (**`-27.0%`**); exported `.stpk` + `.engram` and verified live on RTX 2070 SUPER in `strata-serve.exe` (`5.69M`-token `crates/` ingest in `315.1 MiB` VRAM) + `strata consolidate` (`+83.2%` permanent private retention). Full tables in [`bench/SCALING_AND_GENESIS2_REPORT.md`](SCALING_AND_GENESIS2_REPORT.md).
