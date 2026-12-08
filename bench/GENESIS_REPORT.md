# Strata 2.0 (`v2.0.0`) — Project GENESIS Scientific Monograph & Live Silicon Report

> **Hardware:** Local `GPU 0: NVIDIA GeForce RTX 2070 SUPER (sm_75, 40 SMs, 8.00 GiB VRAM, 377 GB/s GDDR6, 32.3 TF/s TC)` + real NVIDIA in-driver `ptxas` (`cuLink*`) 0-spill ELF64 CUBIN verification across all 6 targets (`sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a`).
> **Scientific Contract:** Every claim below is measured directly on real silicon against Strata `v1.1.0`'s strongest baselines, audited for `aliased_bytes == 0 B`, `strata_ir::verify`, live `torch.autograd.gradcheck` / `f64` VJP parity, and transparently logged in [`bench/GENESIS_LOG.md`](GENESIS_LOG.md).

---

## Pillar 1 — `strata invent`: Autonomous Mathematical Discovery Engine (Milestones 77–79)

### Milestone 77 — `crates/strata-invent` (`#![forbid(unsafe_code)]`) & Millisecond 0-Spill GPU JIT Evaluator

| Metric (`RTX 2070 SUPER`, `--release`) | Hard Gate | `m77_strata_invent` (Live) | `strata invent --self-test` (Live) |
|---|---|---|---|
| Distinct canonicalized mutated ASTs evaluated | `>= 60` | **`64`** | **`64`** |
| End-to-end wall-clock time (`.str` -> VJP -> `cuLink*` -> CUDA Graph -> val) | `< 20.0 s` | **`5.58 s`** (`87.1 ms/AST`) | **`5.61 s`** (`87.7 ms/AST`) |
| 0-Spill ELF64 CUBIN & finite-grad healthy rate | `>= 75%` | **`63 / 64` (98.4%)** | **`64 / 64` (100.0%)** |
| Algebraic canonicalizer duplicates skipped | `> 0` | **`4`** | **`6`** |
| Populated 2D MAP-Elites `(latency, memory)` archive bins | `>= 1` | **`5`** | **`4`** |
| Baseline held-out val loss (`m_proj * silu(u_proj)`) | — | `4.76287` | `4.76287` |
| Best autonomously discovered elite held-out val loss | `< baseline` | **`4.30722`** (`-0.4557`) | **`4.22434`** (`-0.5385`) |
| Top-3 surviving elites double-precision VJP finite-diff rel error | `<= 1e-4` | **`3.14e-5`** | **`4.68e-6`** |
| Top-3 surviving elites live GPU vs CPU oracle max abs error | `<= 1e-3` | **`9.54e-7`** | **`2.38e-7`** |
| Net GPU VRAM delta across 64 dynamically compiled CUBINs & Graphs | `== 0 B` | **`0 B`** | **`0 B`** |

*Discovered Micro-Elites (`--self-test` real held-out Shakespeare corpus):*
- `[Elite #1]` `silu(cosine_gate(u_proj, m_proj))` — `val_loss=4.54184`, `IPJ=+16.419`, `127.2 us/step`, `28 regs`, `0 B` spills.
- `[Elite #2]` `clamp_safe(silu(cosine_gate(u_proj, m_proj)))` — `val_loss=4.54052`, `IPJ=+14.719`, `120.4 us/step`, `28 regs`, `0 B` spills.
- `[Elite #3]` `tanh(sigmoid(exp_neg((m_proj - silu(u_proj)))))` — **`val_loss=4.22434`**, `IPJ=+6.945`, `101.6 us/step`, `36 regs`, `0 B` spills.

*(Milestones 78–88 sections are appended live as each milestone passes its hardware crucible and verification gate.)*
