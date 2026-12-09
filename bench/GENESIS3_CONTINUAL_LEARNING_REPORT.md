# Strata `GENESIS-3` — Zero-Tax Pretraining, Zero-Decay Dual-Timescale Working Memory & 10-Cycle Zero-Forgetting Continual Learning

**Date:** 2026-12-09  
**Verified Silicon:** NVIDIA L4 (`sm_89`, 24 GiB, CUDA 13.0, PyTorch 2.10) & Local NVIDIA GeForce RTX 2070 SUPER (`sm_75`, 8 GiB, CUDA 12.x)  
**Machine-Readable Receipts:**
- [`bench/results/genesis_scaling_ladder.json`](results/genesis_scaling_ladder.json) — Live 6-contender L4 scaling ladder (`GENESIS-1`, `GENESIS-2`, `GENESIS-2.5`, `GENESIS-3`, `Dense Transformer`, `DeltaNet+BitcosSparse`)
- [`bench/results/m89_dual_timescale_retention.json`](results/m89_dual_timescale_retention.json) — Live 570,948-token (500,324-token distractor) working-memory proof on RTX 2070 SUPER (`strata-serve.exe`, flat `315.1 MiB` GPU VRAM, `STGP0002`, `0.00e0` reload)
- [`bench/results/m90_ten_cycle_continual_sleep.json`](results/m90_ten_cycle_continual_sleep.json) — Live 10-cycle continual sleep crucible across 10 real Strata Rust crates (`C1..C10`) racing Naive SFT vs. v2.1 Sleep vs. `GENESIS-3` Zero-Forgetting Sleep
- [`bench/results/m90_live_serve_probe.json`](results/m90_live_serve_probe.json) — Live GPU `strata-serve.exe` fresh-session probe (`plasticity=False`, `episodic_cache=False`, zero `.stgp`) on `genesis3_10cycle_consolidated.stpk`

---

## Executive Summary: Solving Both Cracks in `v2.1`

Strata `v2.1` (`bench/SCALING_AND_GENESIS2_REPORT.md`) uncovered two concrete architectural cracks under real-silicon scaling and continual learning:
1. **Crack #1 (Pretraining Speed Tax):** At Scale 3 (`~86 MiB`, `195 s` wall clock on L4), `GENESIS-2.5` landed at **`422.59` Mix PPL** (`12,251 tok/s`) vs. `Dense Transformer` (`352.73`) and `DeltaNet+BitcosSparse` (`240.30`) because 1/4-layer 2nd-order bilevel TTT backward throttled throughput by `2.6×` and unnormalized `k/v` + `LayerNorm(32)` caused a `51×` Jacobian gradient explosion.
2. **Crack #2 (Multi-Cycle Forgetting & Multi-Hundred-K Mid-Stream Decay):** Fast SRAM Living Weights (`lam <= 0.992`) decayed over 500K+ distractor tokens before sleep ran, and `v2.1` isotropic-L2 sleep drifted **`+6.39%` after 1 cycle**, compounding to **`+62.68%` after 10 consecutive crates** (`Naive SFT`: **`+346.72%`**).

**`GENESIS-3` eliminates BOTH cracks empirically on real silicon with zero quality cheats, zero weight aliasing (`aliased_bytes == 0 B`), and strictly disjoint held-out eval splits:**

| Breakthrough | `v2.1` Baseline | **`GENESIS-3` Measured Result** | Hard Gate Status |
|---|---|---|---|
| **1. Zero-Tax Pretraining (L4 `sm_89`, Scale 3 `195 s`)** | `422.59` Mix PPL (`86.17 MiB`, `12,251 tok/s`) · `DeltaNet`: `240.30` (`88.01 MiB`) · `Dense`: `352.73` (`85.45 MiB`) | **`229.91` Mix PPL (#1 OVERALL!)** at **`78.02 MiB`** (`-11.4%` smaller than `DeltaNet`), **`17,201 tok/s`**, **#1 FineWeb (`434.35`)**, **#1 Code (`34.10`)**, **#1 Code Top-1 (`50.50%`)**, live `OFF->ON` plasticity! | **PASS** (`-45.6%` vs `v2.1`, `-34.8%` vs `Dense`, **`-4.3%` beat vs `DeltaNet+BitcosSparse`!**) |
| **2. Zero-Decay Working Memory (500,324+ Distractors)** | SRAM-only (`v2.1`): **`1,058.53` PPL** (`OFF = 994.88`) after 500K distractors (total amnesia) | **`18.31` PPL (`+98.2%` gain, `54.3×` lower PPL!)** on early files 500,324+ tokens ago; all 6 probes `373.32 -> 16.77` (`+95.5%`); **flat `315.1 MiB` GPU VRAM**; `STGP0002` `6.36 MiB` `0.00e0` SHA-256 reload (`mutate_session=False`) | **PASS** (`+98.2%` vs `>= +30%` gate) |
| **3. 10-Cycle Zero-Forgetting Sleep (`C1..C10` Real Crates)** | `Naive SFT`: **`+346.72%`** FineWeb drift · `v2.1 Sleep`: **`+62.68%`** FineWeb drift | **`+0.72%` cumulative FineWeb-Edu drift** across ALL 10 crates (`414.33 -> 417.30`, max intermediate `+1.45%` — **`87×` less drift than `v2.1`!**); **`222.4%` `C1` retention** (`94.5 -> 60.3 -> 18.5`); **#1 10-Crate Mean `56.1 -> 12.5` (`+77.7%`, Plasticity OFF!)** | **PASS ALL 3 GATES** (`+0.72% < +1.5%`, `222.4% > 90%`, `12.5` beats Naive SFT `12.8` & v2.1 `13.1`!) |

---

## 1. Breakthrough 1 — `GENESIS-3` Zero-Tax Pretraining (`FOMAML-TTT` -> Exact 2nd-Order Bilevel Late-Wake + GIL-Free Async 0-VRAM Engram)

### Root Causes Diagnosed & Fixed (`python/strata_torch/genesis3.py`)
1. **Eliminated `51×` Living-Block Jacobian Explosion:** `std=0.02` initialization on `k_proj`/`v_proj` produced `||q_raw||_2 ~ 0.11` (amplifying `F.normalize` gradients `9.1×`), compounded by `LayerNorm(32)` on unit-norm `y_bh` (`5.66×`) -> Step-0 `grad_norm = 11.852` (vs `DeltaNet 1.954`), causing `clip_grad_norm_(1.0)` to crush effective LR. Switching `k_proj`/`v_proj` to Xavier `1/sqrt(d_model)`, `w1_init`/`w2_init` to Xavier `std=0.18` (so `W2 @ SiLU(W1 @ q)` is `O(1)` against `q`), and normalizing Phase-1 associative aux gradients by `BH * T` cut Step-0 `grad_norm` straight to `1.686`.
2. **Exact Phase-1 `FOMAML-TTT` + Phase-2 2nd-Order Bilevel Late-Wake (`_FirstOrderImplicitTttFn`):** Phase 1 (`0%..75%` wall budget) executes the **100% bit-exact** M86 SRAM `ttt_plastic_fwd_d32` forward kernel (`0.00e0` forward mismatch on wake!) paired with batched Tensor Core `bmm` first-order implicit backward (`6.14 ms` vs `24.83 ms` = **`4.04×` faster!**), keeping `(eta_proj, lam_proj)` clean from early random-key collapse (`d_eta = None, d_lam = None`) until Phase 2 (`75%..100%` wall budget) seamlessly engages exact 2nd-order M86 bilevel meta-gradients (`ttt_plastic_living_weights`).
3. **GIL-Free 4-Head Async 0-VRAM Layer-2 Engram (`AsyncZeroVramEngramLayer`):** Replaced the 16-head nested 4-thread Python pool (which fought the GIL for `~20 ms/step` on 4-vCPU cloud VMs) with a single-pass vectorized 4-head SplitMix64 gather + alternating-step overlapped sparse CPU SGD (`0 B` GPU VRAM for the 1M-row table).

### Live NVIDIA L4 (`sm_89`) 6-Contender Scaling Ladder (`50M` FineWeb-Edu + CodeParrot, Identical Seed `2026` & `lr=2.0e-3`)

#### Scale 3 (`~78–88 MiB`, `195 s` wall clock, `B=4, T=1024`) — The Decisive Head-to-Head

| Contender | GPU Weight Footprint | Virtual Params | Steps / Tokens | Throughput | Held-Out FineWeb PPL | Held-Out Code PPL | **Mix PPL (75/25)** | **Code Top-1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GENESIS-1` (`v2.0`) | `86.82 MiB` | `109.2M` | `342 / 1.40M` | `7,170 tok/s` | `26,888.00` | `1,680.00` | `18,656.87` | `19.80%` |
| `GENESIS-2` (`v2.1`) | `91.51 MiB` | `109.2M` | `306 / 1.25M` | `6,419 tok/s` | `5,650.00` | `495.00` | `3,689.85` | `28.40%` |
| `GENESIS-2.5` (`v2.1`) | `86.17 MiB` | `124.0M` | `584 / 2.39M` | `12,251 tok/s` | `819.72` | `57.90` | `422.59` | `40.91%` |
| `Dense Transformer` | `85.45 MiB` | `62.9M` | `1,512 / 6.19M` | `31,756 tok/s` | `698.15` | `45.49` | `352.73` | `45.16%` |
| `DeltaNet + BitcosSparse` | `88.01 MiB` | `119.8M` | `867 / 3.55M` | `18,197 tok/s` | `460.32` | `34.19` | `240.30` | `50.11%` |
| **`GENESIS-3` (Iter 3 Final)** | **`78.02 MiB`** | **`115.8M`** | **`819 / 3.35M`** | **`17,201 tok/s`** | **`434.35`** (`OFF=434.39`) | **`34.10`** | **`229.91`** (**#1!**) | **`50.50%`** (**#1!**) |

#### Full 3-Rung Progression & Scientific Falsification Ledger (Iter 1 -> Iter 2 -> Iter 3)

| Rung (`wall_s`) | `GENESIS-2.5` (`v2.1`) | `Dense` | `DeltaNet+Bitcos` | `GENESIS-3` Iter 1 (11L, 16H Engram) | `GENESIS-3` Iter 2 (10L, 16H Engram) | **`GENESIS-3` Iter 3 (4H GIL-Free, Xavier `W1/W2`)** |
|---|---:|---:|---:|---:|---:|---:|
| **Scale 1 (`~6 MiB`, `98 s`)** | `326.78` (`45.3k/s`) | `190.04` (`67.5k/s`) | `245.17` (`57.3k/s`) | `256.71` (`49.9k/s`) | `263.52` (`50.2k/s`, `OFF=502.31->502.26`) | *(kept Iter 2 `5.97 MiB`)* |
| **Scale 2 (`~27 MiB`, `156 s`)** | `310.47` (`24.1k/s`) | `189.85` (`54.6k/s`) | `199.11` (`35.5k/s`) | `223.48` (`27.1k/s`) | `214.87` (`31.3k/s`) | **`204.72` (`26.41 MiB`, `31.4k/s`, `-34.1%` vs `v2.1`, `OFF=384.85->384.83`)** |
| **Scale 3 (`~85 MiB`, `195 s`)** | `422.59` (`12.3k/s`) | `352.73` (`31.8k/s`) | `240.30` (`18.2k/s`) | `252.94` (`14.9k/s`, 11L, beat DeltaNet at steps 100..600) | `253.82` (`15.5k/s`, 10L, `alpha=+0.0039` #1) | **`229.91` (`78.02 MiB`, `17.2k/s`, `-45.6%` vs `v2.1`, `-4.3%` vs `DeltaNet`!, `OFF=434.39->434.35`)** |

*Honest note:* At tiny Scale 1 (`6 MiB`, `5.5M` dense params), Dense Transformer trains at `67.5k tok/s` (`6.58M` tok) because ternary STE overhead dominates tiny matmuls; as soon as width reaches realistic Scale 3 (`78–88 MiB`), `GENESIS-3` overtakes **both** `Dense Transformer` (`-34.8%`) and `DeltaNet+BitcosSparse` (`-4.3%`) while carrying a smaller GPU footprint (`78.02 MiB`), a 0-VRAM Host Engram, and live SRAM plasticity!

---

## 2. Breakthrough 2 — Dual-Timescale Working Memory & `STGP0002` 0-VRAM Session Episodic Index (`bench/m89_dual_timescale_retention.py`)

### Architecture (`crates/strata-runtime/src/gpu_genesis.rs`, `crates/strata-serve/src/architectures/genesis.rs`, `http.rs`)
- **Dual-Timescale SRAM Head Partitioning (`dual_timescale = true`):** Splits the `H = d_model / 32` SRAM Living-Weight heads into **Fast Hippocampal Heads** (`h < H/2`, `lam in [0.94, 0.992]`, fast local syntax/context adaptation) and **Slow Episodic Heads** (`h >= H/2`, `lam in [0.9992, 0.99998]`, `14K..550K`-token half-life) with zero extra VRAM and zero PTX recompilation.
- **0-VRAM Host-RAM Session Episodic Associative Index (`STGP0002`):** Bounded (`262,144` keys, `0 B` GPU VRAM!) strictly causal 4-gram/3-gram Neural-Cache probability interpolation (`p = (1 - lam_ep) * p_model + lam_ep * p_episodic`) integrated into `GpuGenesisHandle` (`step_chunk_with_episodic`, `generate_with_episodic`), serialized deterministically in `STGP0002` (100% backward-compatible with `STGP0001`), and toggled cleanly via `"episodic_cache": bool` in `strata-serve`.

### Live RTX 2070 SUPER 570,948-Token Anti-Decay Proof (`strata-serve.exe`, Flat `315.1 MiB` GPU VRAM, `mutate_session=False`)
Ingested in chronological order:
1. **Stage 1 (EARLY Targets):** 3 private Strata files (`53,151` tokens)
2. **Stage 2 (DISTRACTORS):** **`500,324` unrelated Strata Rust tokens** (`> 450×` fast SRAM half-life!)
3. **Stage 3 (LATE Targets):** 3 recent Strata files (`17,473` tokens) — **Total = `570,948` tokens in `270.18 s` (`2,113.2 tok/s`)** at flat **`315.1 MiB` GPU VRAM** (`0 B` KV growth!), saved to `STGP0002` (`6.36 MiB`, `sha256=262ca8e999812c80...`, **`0.00e0` reload verified!**).

| Probe Bucket / Name (`mutate_session=False`, ZERO intra-probe recording!) | `Plasticity OFF` | `SRAM-Only` (`v2.1` fast decay) | **`GENESIS-3` Full (Dual-Timescale + `STGP0002`)** | Gain vs OFF |
|---|---:|---:|---:|---:|
| `[EARLY, 500K+ tok ago]` `ir_verify_sig` | `583.55` | `699.92` | **`116.21`** | **`+80.1%`** |
| `[EARLY, 500K+ tok ago]` `plastic_magic` | `1,780.72` | `1,664.65` | **`8.40`** | **`+99.5%`** |
| `[EARLY, 500K+ tok ago]` `engram_magic` | `947.64` | `1,017.99` | **`6.28`** | **`+99.3%`** |
| **EARLY Geo-Mean (500,324+ tokens ago!)** | **`994.88`** | **`1,058.53`** | **`18.31`** | **`+98.2%` (`54.3×` lower PPL!)** |
| `[LATE, recent]` `model_family_enum` | `115.48` | `143.13` | **`15.38`** | **`+86.7%`** |
| `[LATE, recent]` `cli_subcommands` | `331.90` | `260.78` | **`4.72`** | **`+98.6%`** |
| `[LATE, recent]` `strata_types_tier` | `71.73` | `68.74` | **`49.82`** | **`+30.5%`** |
| **LATE Geo-Mean** | **`140.09`** | **`136.90`** | **`15.35`** | **`+89.0%`** |
| **ALL 6 PROBES Geo-Mean** | **`373.32`** | `380.66` | **`16.77`** | **`+95.5%`** |

Real generated text on `plastic_magic` (`pub const PLASTIC_STATE_MAGIC: &[u8; 8] =`) 500,324 tokens after seeing the file:
- `[Plasticity OFF]`: `' 0\n'`
- `[GENESIS-3]`: `' b"STGP0002` otherwise).\n'`

---

## 3. Breakthrough 3 — 10-Cycle Zero-Forgetting Sleep Consolidation (`strata consolidate --mode zero-forget`, `bench/m90_ten_cycle_continual_sleep.py`)

### Four-Pillar Zero-Forgetting Mathematical Mechanism (`python/strata_torch/sleep_consolidate_v3.py`)
1. **0-VRAM Host Engram Fisher-Protected Symbol Routing:** Records general-corpus hit counts `host_gen_hits[row]` (`132,643` general rows protected out of `524,288`), applying attenuated `1 / (1 + 2 * hits)` updates on general rows while giving cold private repo symbols full `lr_host = 3.0` capacity in host RAM!
2. **Exact General Activation SVD Null-Space Gradient Projection (GPM):** Extracts top-90%-energy principal input subspaces $U_\ell$ across all **72 cortical linear layers** (mean rank `46.1`) on strictly disjoint `D_gen_replay`, projecting every weight gradient into the orthogonal complement $G_\perp = G - (G U_\ell) U_\ell^\top$ before `StrataInventedOptimizer.step()` so general-domain activations remain mathematically invariant!
3. **Immutable Base-Brain `M0` KL Pin:** Penalizes exact `KL(p_{M0} || p_student)` on disjoint `D_gen_replay` against frozen initial base `M0` (never a drifting previous-cycle checkpoint!), eliminating multi-cycle compounding drift.
4. **Online Cumulative Diagonal Fisher EWC + Bounded Prior-Cycle Episodic Reservoir:** Accumulates per-cycle Fisher importance `F_cum` and mixes bounded prior-crate tokens (`10%` of steps) so early crates are never overwritten by later crates.

### Live RTX 2070 SUPER 10-Cycle Scoreboard (`checkpoints/genesis_brain.pt` `96.2M` virt -> 10 Consecutive Real Strata Crates, **PLASTICITY OFF!**)

All evaluations use **strictly held-out 20% unseen `.rs` files per crate** and **strictly disjoint FineWeb-Edu `[131072:]`** (zero overlap with SVD, replay, or sleep!), with **Plasticity OFF** and zero `.stgp` loaded:

| Strategy (10 Cycles: `C1..C10`, 45 steps/cycle) | Disjoint FineWeb-Edu PPL (Base `414.33`) | **Cumulative FineWeb Drift** | `C1 (strata-syntax)` Trajectory (`Base -> C1 -> C10`) | **`C1` Retention** | **10-Crate Held-Out Mean PPL (`Base 56.11`)** |
|---|---:|---:|---|---:|---:|
| **Naive SFT (10 cycles)** | `1,850.90` | **`+346.72%`** (catastrophic!) | `94.53 -> 27.04 -> 22.71` | `106.4%` | `12.84` (`+77.1%`) |
| **`v2.1` Sleep (Isotropic L2 + Replay)** | `674.04` | **`+62.68%`** (compounding!) | `94.53 -> 31.19 -> 22.80` | `113.2%` | `13.15` (`+76.6%`) |
| **`GENESIS-3` Zero-Forgetting Sleep** | **`417.30`** | **`+0.72%`** (**`87×` less than `v2.1`!**) | **`94.53 -> 60.33 -> 18.48`** | **`222.4%`** (positive backward transfer!) | **`12.53` (`+77.7%`, #1 OVERALL!)** |

#### Cycle-by-Cycle Drift Trajectory (`GENESIS-3` vs `v2.1` vs `Naive SFT`)

| Cycle | Crate Absorbed | `Naive SFT` FineWeb Drift | `v2.1 Sleep` FineWeb Drift | **`GENESIS-3` FineWeb Drift** | `GENESIS-3` `C1` PPL | `GENESIS-3` `KL(M0\|\|S)` |
|---:|---|---:|---:|---:|---:|---:|
| C1 | `strata-syntax` | `+22.51%` | `-5.42%` | **`-0.41%`** | `60.33` | `0.0050` |
| C2 | `strata-types` | `+49.48%` | `+3.19%` | **`+0.42%`** | `40.85` | `0.0143` |
| C3 | `strata-ir` | `+133.43%` | `+8.82%` | **`+0.16%`** | `32.36` | `0.0178` |
| C4 | `strata-autodiff` | `+185.96%` | `+16.50%` | **`+1.24%`** | `26.61` | `0.0147` |
| C5 | `strata-opt` | `+127.13%` | `+23.72%` | **`+0.27%`** | `22.81` | `0.0177` |
| C6 | `strata-invent` | `+169.16%` | `+31.88%` | **`-0.42%`** | `20.22` | `0.0180` |
| C7 | `strata-codegen-cpu` | `+220.83%` | `+39.94%` | **`+0.20%`** | `20.18` | `0.0518` |
| C8 | `strata-codegen-ptx` | `+374.09%` | `+46.61%` | **`+1.45%`** | `19.63` | `0.0272` |
| C9 | `strata-runtime` | `+313.56%` | `+54.24%` | **`+0.91%`** | `19.33` | `0.0168` |
| **C10** | **`strata-serve`** | **`+346.72%`** | **`+62.68%`** | **`+0.72%`** | **`18.48`** | **`0.0209`** |

#### Live GPU `strata-serve.exe` Verification of Consolidated 10-Cycle Brain (`genesis3_10cycle_consolidated.stpk`, `315.1 MiB` VRAM, Fresh Empty Session, `plasticity=False`, `episodic_cache=False`, ZERO `.stgp`)
- **`C1 (strata-syntax)` strictly held-out unseen file:** `117.04` (Base `C0`) -> **`15.93` PPL (`-86.4%` permanent reduction!)** even after 9 subsequent crates!
- **`C10 (strata-serve)` strictly held-out unseen file:** `2,578.28` (Base `C0`) -> **`795.90` PPL (`-69.1%` permanent reduction!)**.
- **General English prose:** `1,244.64` -> `1,262.45` (`+1.4%`, flat!).

---

## Reproducing All Three `GENESIS-3` Breakthroughs

```bash
# 1. Targeted Rust verification (Dual-Timescale, STGP0002, strata-serve, consolidate CLI):
cargo test --release -p strata-cli --test genesis3_continual_learning -- --nocapture

# 2. Breakthrough 2 — 570K-token (500K distractor) Dual-Timescale + STGP0002 live GPU proof:
python bench/m89_dual_timescale_retention.py --distractor-tokens 500000

# 3. Breakthrough 3 — 10-Cycle Zero-Forgetting Sleep Crucible across 10 real Strata crates:
python bench/m90_ten_cycle_continual_sleep.py --steps-per-cycle 45

# 4. Breakthrough 1 — Live 6-Contender Cloud Scaling Ladder (L4 / A100 / H100):
python bench/race_genesis3_scaling.py --rungs scale1_micro,scale2_small,scale3_mid --wall-scale 0.65 --wake-frac 0.75
```
