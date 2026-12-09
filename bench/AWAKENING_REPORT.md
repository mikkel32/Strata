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
