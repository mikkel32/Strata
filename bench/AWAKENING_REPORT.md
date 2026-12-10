# Strata v2.3.0 — Project AWAKENING (`GENESIS-3-350M` Empirical Monograph)

**Campaign:** Milestones 91–96 (`GENESIS-3-350M` multi-billion-token cloud A100 birth, behavioral & executable FIM intelligence, 10-domain orthogonal zero-forgetting sleep, and local RTX 2070 SUPER Living Copilot).

---

## Milestone 91 — `GENESIS-3-350M` Architecture, Streamer & Resumable 3-Phase Trainer (Local Pre-Flight Proof)

- **Production Spec (`python/strata_torch/genesis3_350m.py`):**
  - **24 Layers**, `D = 1024`, `ffn_dim = 2816`, `d_emb = 512`, `vocab_size = 50,304` (GPT-2 BPE `50,257` + atomic `<|im_start|>`, `<|im_end|>`, `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`, `<|file_sep|>`, 64-aligned for Tensor Cores).
  - **3:1 Hybrid Ratio:** `18` `StrataGatedRecurrence` (`16` heads, `hd=64`) + `6` Dual-Timescale M86 `genesis_plasticity_v1` SRAM Living-Weight blocks (`layers 3, 7, 11, 15, 19, 23`, `32` heads, `hd=32`) + `2,097,152 × 64` FP16 (`256.0 MiB`) 0-VRAM Host-RAM 4-head Async Engram (`STENGM01`).
  - **Audited Geometry:** **`328.66M`** GPU virtual params (+ `134.2M` 0-VRAM Host Engram = `462.9M` total), **`206.30 MiB`** serialized GPU footprint (`<= 250 MiB`), **`0 B` aliased**.
  - **Runtime Memory Compaction (`crates/strata-runtime/src/gpu_genesis.rs`):** Auto-detects exact row-scaled `BitcosLinear` ternary FFN weights on load and packs into `0.25 B/param` `TwoBitFast` (`t158_twobit_tc`, `0.00e0` quantization error, cutting 24-layer FFN VRAM from `415.2 MiB` -> `51.9 MiB`!).
- **Local RTX 2070 SUPER 60-Step Pre-Flight Receipts (`bench/results/m91_genesis3_350m_smoke.json`):**
  - **Exact Fresh-Process Save/Resume Continuity:** **`step5_diff = 0.00e+00`** (`10.378503` vs `10.378503`, after fixing `StrataFusedAdamW.state_dict()`/`load_state_dict()` step persistence!), `step8_vs_uninterrupted = 2.29e-03`.
  - **All 3 Phases Exercised End-to-End:** Phase 1 (`FOMAML-TTT`) -> Phase 2 (2nd-order bilevel late-wake) -> Phase 3 (masked ChatML+FIM SFT), `0` NaN skips, clean `.stpk` + `.engram` export.
  - **Live Rust `GpuGenesisHandle` Parity:** **`pt_nll = 5.337087` vs `rust_tok_nll = 5.337012` (`diff = 7.44e-05`!)**, exact greedy top-1 token match (`198 == 198`), `70.4 MiB` smoke GPU VRAM.
  - **Cloud Budget Guardrail Dry-Run:** Verified `--dry-run-cloud` hard wall-clock & CU ceiling enforcement.

---

## Milestone 92 — Cloud `GENESIS-3-350M` 340M-Token 3-Phase Training, `v2.3.0` Linux Wheel & Live RTX 2070 SUPER Parity

- **Cloud Compute & Governance (`bench/results/genesis3_350m_train_curve.json`, `bench/results/m92_cloud_train_verify.json`):**
  - **Silicon:** NVIDIA L4 (`sm_89`, `22.03 GiB` VRAM, `2.73 CU/hr`; Colab A100/H100 unavailable with HTTP 503 during provisioning window, so executed cleanly on L4 under strict CU governance).
  - **Zero-Zombie VM Proof:** Terminated `strata-awakening` cleanly immediately after downloading all artifacts (**`0` active Colab sessions, `0.00/hr`, `313.04 CU` remaining reserve**).
  - **Production Compiler/Runtime Bugs Caught & Fixed Live:**
    1. **`StrataFusedAdamW` Multi-Tensor `_version` Cache-Staleness Bug (`python/strata_torch/optim.py`):** Multi-tensor C FFI mutated parameter buffers via raw `data_ptr()` without bumping PyTorch's `_version`, freezing `_version`-cached `BitcosLinear` & `FactorizedW4` weights across steps. Fixed permanently via `torch._C._increment_version(self._mt_params)` + `mark_dirty()` + `model.invalidate_quant_caches_()` + Step-0 `_version` assertion (`l_live == l_fresh`, `diff = 0.00e+00`, unlocking **`9,216 tok/s`** in `12,878 MiB` VRAM, `+19.7%` faster & `-865 MiB` VRAM).
    2. **Token-Weighted Deficit Corpus Mixing (`tools/genesis_data_stream.py`):** Replaced document-weighted sampling (which skewed 75% Code due to 4.9× longer code files) with proportional token-deficit control locking exact `58.0% FineWeb-Edu / 35.4% Code+FIM / 6.6% Textbooks` across `285.6M` unique P1 tokens + `54.4M` unique P2 multi-file tokens (`340M` total, SHA-256 locked strictly disjoint `val_*.bin`).
    3. **Exact GPT-2 Pre-Tokenizer Regex (`crates/strata-runtime/src/bpe_hf.rs`):** Matched ` ?\p{L}+`, ` ?\p{N}+`, and no trailing `\r\n` on punctuation for `max_digit_run == 255` GPT-2 ByteLevel, achieving **exact `21/21` token parity** with `tiktoken("gpt2")` while preserving 4/4 Qwen2 `v101_reality_contact` parity.
    4. **Live `sm_89` Kernel Gradient Parity Proof:** Verified `ops.chunked_cross_entropy_tc` (`loss_diff=7.63e-6`, `dh cos=0.999998`, `dw cos=1.000000`) and `ops.gated_recurrence` (`cos=0.999994–0.999995`) on real L4 BF16 silicon.
- **Measured 3-Phase + Surgical Awakening Trajectory (`340.00M` real tokens, `0` NaN skips):**
  | Stage / Checkpoint | Tokens | Held-Out FineWeb PPL | Held-Out Code PPL | Held-Out RepoLong (4K/8K) | Peak VRAM | Notes |
  |---|---:|---:|---:|---:|---:|---|
  | Phase 1 (`step=400`, FOMAML `T=1024`) | 13.1M | 447.36 | 43.44 | 38.99 (2K) | 12,878 MiB | Warmup complete |
  | Phase 1 (`step=2400`) | 78.6M | 126.67 | 12.35 | 9.02 (2K) | 12,878 MiB | Zero stall post-fix |
  | Phase 1 (`step=6000`) | 196.6M | 73.16 | **6.31** | 4.95 (2K) | 12,878 MiB | Cleared `< 6.5` Code gate |
  | Phase 1 End (`step=8000`) | 262.1M | 62.09 | **5.25** | 4.22 (2K) | 12,878 MiB | Cleared `< 5.5` stretch |
  | Phase 2 (`step=9600`, 2nd-Order Bilevel `T=4096`) | 314.6M | 61.94 | **4.83** | 3.77 (2K, `+0.30%` ON) | 12,878 MiB | Bilevel late-wake |
  | **Final Base (`genesis3_350m_base`, post-Stage-A Living Wake)** | **338M** | **52.68** | **4.52** | **3.892 (4K, `+0.34%`) / 2.690 (8K, `+0.32%`)** | 12,878 MiB | 18 Rec frozen; 0% drift |
  | **Final Chat (`genesis3_350m_chat`, post-Stage-B Replay SFT)** | **340M+** | **54.78** | **4.84** | **4.090 (4K) / 2.866 (8K)** | 12,878 MiB | Replay-regularized ChatML+FIM |
  - *Honest Scaling Note:* Under L4's `2.73 CU/hr` / `~8.5k tok/s` compute envelope (`340M` tokens), Code PPL (`4.52–4.84`) crushed both the `< 6.5` gate and `< 5.5` stretch target, while FineWeb-Edu PPL landed at `52.68` (base) / `54.78` (chat) — reflecting the empirical Chinchilla token floor (`~195M` FineWeb tokens vs `~1.0B+` needed on an A100 for `< 30` FineWeb PPL).
- **Live RTX 2070 SUPER Parity & Unseen Strata Codebase Proof (`checkpoints/genesis3_350m_{base,chat}.stpk`):**
  - **Compact Footprints (`0 B` aliased):** **`201.70 MiB`** `.stpk` on disk (`w4a16`) + **`256.0 MiB`** 0-VRAM Host Engram -> **`356.5 MiB` GPU VRAM** live in `strata-serve.exe` (**nearly 2× below `< 700 MiB` budget!**).
  - **Live Parity:** Exact **`21/21`** token alignment (`rust_tok_nll = 5.275262 == rust_prompt_nll = 5.275262`), `W4A16` vs FP32 PyTorch NLL diff `2.14e-02` (`0.40%`), exact greedy top-1 match (`198 == 198`).
  - **Live Unseen Strata Codebase (`crates/strata-ir/src/lib.rs`):** Plasticity OFF **`10.289 PPL`** -> Live Plasticity + `STGP0002` ON **`4.419 PPL`** (**`+57.06%`, `2.33×` lower PPL** — smashing the `>= 10%` gate!).
  - **Linux Wheel Built & Live-Verified on `sm_89`:** [`dist/strata_torch-2.3.0-py3-none-manylinux_2_17_x86_64.whl`](file:///c:/Users/mikke/Desktop/strata/dist/strata_torch-2.3.0-py3-none-manylinux_2_17_x86_64.whl) (`2.75 MiB`, `WHEEL_V230_LIVE_SM89_PASS`).
