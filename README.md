# Strata

**Strata (`.str`, CLI: `strata`)** is a standalone, pure-Rust, memory-hierarchy-aware, differentiable systems language and direct NVIDIA PTX compiler engineered for next-generation AI training — with **zero C++/LLVM FFI** and **zero runtime autodiff tapes**.

---

## Core Differentiators

1. **First-Class Sub-Byte Types (`t1.58`, `u2`, `fp4`, `bf16`, `f32`, `i32`):**
   - Decoupled physical ternary layouts (`Radix3x5` 1.60 bpw, `TwoBitFast` 2.00 bpw, `BitcosSparse` < 1.58 bpw) with **zero-division, zero-remainder** branchless `lop3.b32` + `ldmatrix` + `mma.sync` PTX register unpacking.
   - Weights travel packed across `HBM -> SRAM -> REG`, cutting weight traffic up to 8× vs FP16/BF16.
2. **Type-Enforced Memory Hierarchy (`HBM`, `SRAM`, `REG`) & Compile-Time Shape Algebra:**
   - Illegal tier transitions (`HBM -> REG` bypassing `SRAM`), direct compute in `HBM`, or symbolic shape mismatches are caught statically with `ariadne` source-span diagnostics.
3. **Zero-Padding `Jagged` Routed Tensors for Sparse MoE:**
   - CSR-backed `Jagged<DType, [E, *, D], top_k: K>` types with HPC `64×64×16` register-tiled grouped MoE PTX kernels that skip empty experts uniformly with zero dense padding.
4. **Pure IR-to-IR Symbolic Reverse-Mode Autodiff & `vram_cap` Rematerialization:**
   - `TensorIR -> TensorIR` VJP pass supporting arbitrary fan-out, bounded `for` loops, Straight-Through Estimator (STE) gradients through `t1.58`/`u2`/`fp4`, and static VRAM-budget activation rematerialization.
5. **Static Roofline Diagnostics (`A100`, `H100`, `B200`) & Verified Optimization Pipeline:**
   - Compile-time arithmetic intensity, HBM traffic, SRAM working set, and register-pressure warnings paired with bit-unpack sinking, epilogue fusion, and roofline auto-tiling (`TileIR`).
6. **Direct Pure-Rust NVIDIA PTX 8.0+ Backend & Persistent `@step` Megakernels (`SchedIR`):**
   - Emits verified `sm_75`/`sm_80`/`sm_90` PTX (`unsafe_code = "forbid"` in all compiler crates) featuring `128×128` 8×8 register-tiled FP32 GEMMs, `64×64×32` `ldmatrix.x4` + `mma.sync` Tensor Core GEMMs, and persistent device work-queue `@step` megakernels with zero mid-step host synchronization.
7. **Native GPU Training & `.safetensors` I/O (`strata run --device cuda`):**
   - Pure-Rust HuggingFace `.safetensors` reader/writer, binary `u32` token stream & UTF-8 byte corpus ingestion, persistent VRAM training (`examples/train_shakespeare_gpu.str`), canonical formatter (`strata fmt`), pure-Rust LSP (`strata-lsp`), and VS Code extension (`editors/vscode-strata/`).

---

## Live Measured Silicon Benchmarks (RTX 2070 SUPER, `sm_75`)

All timings below were **measured live on real GPU silicon** via `cuEventElapsedTime` (median of 20+ launches after 5 warmups) and verified for numerical parity against Strata's CPU golden oracle. Full details in [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md).

### Strata v1.0 -> Strata 2.0 Speedups

| Benchmark | Strata v1.0 (`b99115e`) | Strata 2.0 (Live Measured) | Measured Speedup |
|---|---:|---:|---:|
| Dense GEMM + SiLU (`512^3`) | `302.02 us` (`0.89 TFLOP/s`) | **`24.54 us`** (`10.94 TFLOP/s` TC) | **12.31×** |
| Ternary `t1.58` Linear (`512^3`) | `954.40 us` (3.16× slower than dense) | **`35.42 us`** (`7.58 TFLOP/s` `TwoBitFast` TC) | **26.94×** |
| Memory-Bound `t1.58` vs Dense TC (`16×4096×4096`) | N/A | **`71.7 us`** (`4.38 MiB`) vs Dense TC `102.0 us` (`32.38 MiB`) | **1.42× faster, 7.4× less VRAM** |
| Jagged CSR Top-2 MoE (`T=1024, D=1024, H=2048, E=16`, Zipf) | `9.157 ms` (`0.94 TFLOP/s`) | **`2.138 ms`** (`4.02 TFLOP/s`, `64×64×16`) | **4.28×** |

### LLM-Scale GPU Arena (RTX 2070 SUPER: 9.06 TFLOP/s FP32, 36.2 TFLOP/s TC, 448 GB/s GDDR6)

| Suite | Kernel | Shape | Latency (ms) | TFLOP/s | Achieved BW (GB/s) | Roofline % | Peak VRAM (MiB) |
|---|---|---|---:|---:|---:|---:|---:|
| Suite A | Dense GEMM+SiLU (`FP32 128×128`) | `2048×2048×2048` | 2.795 | 6.15 | 18.0 | 67.9% (Compute) | 48.00 |
| Suite A | Dense GEMM+SiLU (`TensorCore ldmatrix+mma`) | `2048×2048×2048` | 0.794 | 21.65 | 42.2 | 59.8% (Compute) | 32.00 |
| Suite A | Dense GEMM+SiLU (`TensorCore ldmatrix+mma`) | `4096×4096×4096` | 5.851 | 23.50 | 22.9 | 64.9% (Compute) | 128.00 |
| Suite B | Ternary `t1.58 TwoBitFast` TC | `16×4096×4096` | **0.072** | 7.49 | 64.0 | 20.7% (Compute) | **4.38** |
| Suite B | Dense FP16 TensorCore (ref) | `16×4096×4096` | 0.102 | 5.26 | 332.8 | 74.3% (BW) | 32.38 |
| Suite B | Ternary `t1.58 TwoBitFast` TC | `512×4096×4096` | 0.862 | 19.93 | 19.5 | 55.0% (Compute) | 16.00 |
| Suite C | Jagged CSR Top-2 MoE (`64×64`, Zipf) | `T=1024,D=1024,H=2048,E=16` | **2.138** | 4.02 | 70.6 | 44.4% (Compute) | 152.00 |
| Suite D | Persistent `@step` Megakernel (`0 host sync`) | `4,194,304 params (40 CTAs)` | 0.736 | 0.08 | 159.6 | 35.6% (BW) | 64.00 |
| Suite D | 4-Layer `D=256` 8-Expert Top-2 `t1.58` MoE LM | `B=8, T=64 (7.48M params)` | 53.918 | — | — | `9,496 tok/s` | 440.04 |

- **Live 60-Step GPU Training (`examples/train_shakespeare_gpu.str`):** loss drops from `5.6467 -> 2.5259` on the RTX 2070 SUPER with step-1 CPU oracle parity `0.00e0` loss / `2.98e-7` max grad (FP32 STE) and `1.93e-5` loss / `5.27e-4` max grad (`TwoBitFast` TC), plus lossless `28.55 MiB` `.safetensors` save/reload (`0.00e0` diff).

---

## Quickstart

```bash
# 1. Build Strata CLI and Language Server
cargo build --release -p strata-cli -p strata-lsp

# 2. Type-check, inspect TensorIR, and run on CUDA (or CPU oracle)
strata check examples/matmul.str
strata ir examples/matmul.str
strata run examples/matmul.str --device cuda

# 3. Symbolic IR-to-IR reverse-mode autodiff + VRAM-budget rematerialization
strata grad examples/autodiff_mlp.str --fn mlp_loss --vram-cap 300

# 4. Static A100/H100/B200 roofline diagnostics & direct NVIDIA PTX 8.0+ emission
strata roofline examples/matmul.str --fn matmul_silu_bf16 --target a100 --dims M=4096,K=4096,N=4096
strata emit-ptx examples/matmul.str --target sm_90 --dims M=4096,K=4096,N=4096

# 5. Live GPU training of 4-layer D=256 8-expert Sparse Ternary MoE LM + .safetensors checkpoint
strata run examples/train_shakespeare_gpu.str --device cuda \
    --data examples/data/shakespeare_corpus.txt \
    --steps 60 \
    --save-checkpoint target/shakespeare.safetensors

# 6. Run the real LLM-scale GPU Arena (or cloud A100/H100 validation via bench/run_on_gpu.py)
python bench/arena.py --iters 20

# 7. Run the full verification gate (zero-stub scan, fmt, clippy -D warnings, all tests, PTX checks)
python tools/gate.py
```

---

## Strata at a Glance

```strata
use std::nn;
use std::quant;

// Weights remain packed at 1.58 bits across HBM -> SRAM and unpack strictly in REG.
fn ternary_ffn<M, K, N>(
    x_hbm: Tensor<bf16, [M, K], HBM>,
    w_hbm: Tensor<t1.58, [K, N], HBM>,
) -> Tensor<bf16, [M, N], HBM> {
    let x = load_reg(load_sram(x_hbm));
    let w = unpack<bf16>(load_reg(load_sram(w_hbm)));
    let y = silu(matmul(x, w));
    return store_hbm(store_sram(y));
}
```

---

## Workspace Architecture (Strict One-Way Cargo DAG)

| Layer | Crate | Responsibility |
|---:|---|---|
| 1 | `crates/strata-syntax` | Lexer, Pratt parser, span-tracked AST, `ariadne` diagnostics, canonical formatter (`strata fmt`) |
| 2 | `crates/strata-types` | Symbolic shape algebra, `t1.58`/`u2`/`fp4`/`bf16`/`f32`/`i32` codecs, `HBM`/`SRAM`/`REG` & `Jagged` checker |
| 3 | `crates/strata-ir` | Arena-backed SSA `TensorIR`, `TileIR`, `SchedIR` + exhaustive verifiers |
| 4 | `crates/strata-autodiff` | Pure `TensorIR -> TensorIR` symbolic VJP + STE + `vram_cap` rematerialization |
| 5 | `crates/strata-roofline` | Static analytical A100/H100/B200 roofline model & `ariadne` warnings |
| 6 | `crates/strata-opt` | Bit-unpack sinking, fusion, CSE/DCE, async pipelining, roofline auto-tiling, `SchedIR` lowering |
| 7 | `crates/strata-codegen-cpu` | Deterministic CPU golden oracle (`f32`/`bf16`/`f64` oracle + `TileIR` interpreter) |
| 8 | `crates/strata-codegen-ptx` | Pure-Rust PTX 8.0+ backend (`sm_75`/`sm_80`/`sm_90`, Tensor Core `mma.sync`, zero-div `t1.58`, PTX verifier) |
| 9 | `crates/strata-runtime` | Dynamic `nvcuda`/`libcuda` driver loader, GPU executor, `.safetensors` I/O, token datasets, GPU LM trainer |
| 10 | `crates/strata-cli` | `strata check \| fmt \| ir \| grad \| roofline \| opt \| emit-ptx \| run \| bench` |
| 11 | `crates/strata-lsp` | Zero-dependency JSON-RPC 2.0 LSP server (`diagnostics`, `hover`, `definition`) |

All compiler & LSP crates enforce `#![forbid(unsafe_code)]`, zero `todo!()`/`unimplemented!()`, and zero `unwrap()`/`expect()`/`panic!()` in library production code (audited CUDA FFI is isolated strictly to `crates/strata-runtime/src/ffi.rs`).

## Documentation & Tooling

- [`SPEC.md`](SPEC.md) — Canonical grammar, type system, IR invariants, and Strata 2.0 PTX/runtime specification.
- [`ROADMAP.md`](ROADMAP.md) — Phase 0 and Strata 1.0/2.0 milestone tracker (M1–M12).
- [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md) — Live measured RTX 2070 SUPER Arena benchmarks & M11 optimization report.
- [`editors/vscode-strata/`](editors/vscode-strata/) — Installable VS Code extension wired to `strata-lsp`.
