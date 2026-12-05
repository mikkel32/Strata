# Strata

**Strata (`.str`, CLI: `strata`)** is a standalone, pure-Rust, memory-hierarchy-aware, differentiable systems language and direct NVIDIA PTX compiler engineered for next-generation AI training and inference — with **zero C++/LLVM FFI**, **zero runtime autodiff tapes**, and **real NVIDIA `ptxas` ELF64 CUBIN verification across `sm_75`/`sm_80`/`sm_90`**.

---

## Core Differentiators (Strata 3.0)

1. **First-Class Sub-Byte Types (`t1.58`, `u2`, `fp4`, `bf16`, `f32`, `i32`):**
   - Decoupled physical ternary layouts (`Radix3x5` 1.60 bpw, `TwoBitFast` 2.00 bpw, `BitcosSparse` < 1.58 bpw) with **zero-division, zero-remainder** branchless `lop3.b32` + `ldmatrix.x4` + `mma.sync` PTX register unpacking.
   - Weights travel packed across `HBM -> SRAM -> REG`, cutting weight traffic up to 8× vs FP16/BF16 and 16× vs FP32.
2. **Crown Jewel Fused `Jagged CSR + t1.58 + mma.sync` MoE Kernel:**
   - Single verified PTX kernel combining zero-padding CSR expert slicing (uniform whole-CTA early exit for empty/short Zipfian experts), 2-bit `TwoBitFast` weights (`8 MiB` vs `128 MiB` FP32 = **16× smaller**), branchless `lop3.b32` register unpack, `ldmatrix.x4` + `mma.sync` Tensor Cores, and fused epilogue activations (**`0.494 ms`**, **`17.40 TFLOP/s`**, **18.55×** over v1.0).
3. **SRAM-Tiled FlashAttention-2 Forward & Single-Pass Recomputed Backward:**
   - Cooperative 4-warp `K`/`V` SRAM tiling (`Br=4, Bc=16`, zero `O(T^2)` HBM materialization), saving only `O(T)` `LSE` for exact single-pass backward recomputation (`1.19e-7` fwd / `8.34e-7` bwd parity vs `f64` oracle).
4. **Type-Enforced Memory Hierarchy (`HBM`, `SRAM`, `REG`) & Compile-Time Shape Algebra:**
   - Illegal tier transitions (`HBM -> REG` bypassing `SRAM`), direct compute in `HBM`, or symbolic shape mismatches are caught statically with `ariadne` source-span diagnostics.
5. **Pure IR-to-IR Symbolic Reverse-Mode Autodiff & `vram_cap` Rematerialization:**
   - `TensorIR -> TensorIR` VJP pass supporting arbitrary fan-out, bounded `for` loops, Straight-Through Estimator (STE) gradients through `t1.58`/`u2`/`fp4`, and static VRAM-budget activation rematerialization.
6. **Zero-Shortcuts General Compiled-Graph GPU Executor & `CompiledGpuTrainer` (`cpu_fallback_ops == 0`):**
   - Executes **ALL 31 `TensorIR` opcodes** natively in GPU VRAM (including batched N-D `MatMul`, N-D `Transpose`/`Broadcast`/`Reduce`/`Slice`/`Concat`/`Gather`/`ScatterAdd`, all 7 `Jagged` MoE fwd/bwd ops, `ForLoop`, and `Call` with zero host round-trips).
   - `strata run <any.str> --device cuda --train-fn <loss_fn>` compiles **any arbitrary `.str` architecture** (including custom recurrent SSM fabrics like `examples/custom_ssm_gpu.str`) through `strata-autodiff` and trains natively in GPU VRAM with `.safetensors` checkpointing.
7. **Real NVIDIA `ptxas` ELF64 CUBIN Cross-Target Verification (`--verify-cubin`):**
   - Wraps NVIDIA's Driver Linker API (`cuLinkCreate_v2`/`cuLinkAddData_v2`/`cuLinkComplete`) to compile Strata's `sm_75` (Turing), `sm_80` (Ampere `bf16 mma.sync.m16n8k16` + `cp.async`), and `sm_90` (Hopper) PTX through real NVIDIA `ptxas` with **`0` stack and `0` local-memory spills** across every kernel.
8. **Streaming GPU Generation with Persistent KV-Cache & `t1.58` Decode (`strata sample`):**
   - Persistent per-layer GPU KV-caches (`strata_rt_kv_attn_decode`), zero per-token `cuMemAlloc`, pre-packed `TwoBitFast` 2-bit expert weights, **100% (`32/32`) token-for-token greedy parity vs CPU**, and live streaming decode (`192.7 tok/s` on RTX 2070 SUPER).
9. **Static Roofline Diagnostics, Formatter, LSP & VS Code Extension:**
   - Compile-time `A100`/`H100`/`B200` roofline warnings, canonical formatter (`strata fmt`), pure-Rust Language Server (`strata-lsp`), and installable VS Code extension (`editors/vscode-strata/`).

---

## Live Measured Silicon Benchmarks (RTX 2070 SUPER, `sm_75`)

All timings below were **measured live on real GPU silicon** via `cuEventElapsedTime` (median of 20+ launches after 5 warmups) and verified for numerical parity against Strata's CPU golden oracle. Full details in [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md).

### Strata v1.0 -> Strata 3.0 Speedups

| Benchmark | Strata v1.0 (`b99115e`) | Strata 3.0 (Live Measured) | Measured Speedup |
|---|---:|---:|---:|
| Dense GEMM + SiLU (`512^3`) | `302.02 us` (`0.89 TFLOP/s`) | **`24.54 us`** (`10.94 TFLOP/s` TC) | **12.31×** |
| Ternary `t1.58` Linear (`512^3`) | `954.40 us` (3.16× slower than dense) | **`35.42 us`** (`7.58 TFLOP/s` `TwoBitFast` TC) | **26.94×** |
| Memory-Bound `t1.58` vs Dense TC (`16×4096×4096`) | N/A | **`71.2 us`** (`4.38 MiB`) vs Dense TC `102.4 us` (`32.38 MiB`) | **1.44× faster, 7.4× less VRAM** |
| Crown Jewel `Jagged+t1.58+MMA` MoE (`T=1024, D=1024, H=2048, E=16`, Zipf) | `9.157 ms` (`0.94 TFLOP/s`, 128 MiB W) | **`0.494 ms`** (`17.40 TFLOP/s`, 8 MiB W) | **18.55× (`16×` less weight VRAM)** |

### LLM-Scale GPU Arena (RTX 2070 SUPER: 9.06 TFLOP/s FP32, 36.2 TFLOP/s TC, 448 GB/s GDDR6)

| Suite | Kernel | Shape | Latency (ms) | TFLOP/s | Achieved BW (GB/s) | Roofline % | Peak VRAM (MiB) |
|---|---|---|---:|---:|---:|---:|---:|
| Suite A | Dense GEMM+SiLU (`FP32 128×128`) | `2048×2048×2048` | 2.769 | 6.21 | 18.2 | 68.5% (Compute) | 48.00 |
| Suite A | Dense GEMM+SiLU (`TensorCore ldmatrix+mma`) | `2048×2048×2048` | 0.795 | 21.64 | 42.2 | 59.8% (Compute) | 32.00 |
| Suite A | Dense GEMM+SiLU (`TensorCore ldmatrix+mma`) | `4096×4096×4096` | 6.179 | 22.25 | 21.7 | 61.5% (Compute) | 128.00 |
| Suite B | Ternary `t1.58 TwoBitFast` TC | `16×4096×4096` | **0.071** | 7.54 | 64.4 | 20.8% (Compute) | **4.38** |
| Suite B | Dense FP16 TensorCore (ref) | `16×4096×4096` | 0.102 | 5.25 | 331.6 | 74.0% (BW) | 32.38 |
| Suite B | Ternary `t1.58 TwoBitFast` TC | `512×4096×4096` | 0.863 | 19.90 | 19.4 | 55.0% (Compute) | 16.00 |
| Suite C | Jagged CSR Top-2 MoE FP32 (`64×64`, Zipf) | `T=1024,D=1024,H=2048,E=16` | 2.109 | 4.07 | 71.6 | 45.0% (Compute) | 152.00 |
| Suite C | **Crown Jewel `Jagged+t1.58+MMA` TC (Zipf)** | `T=1024,D=1024,H=2048,E=16` | **0.494** | **17.40** | 58.4 | 48.1% (Compute) | **28.00** |
| Suite D | Persistent `@step` Megakernel (`0 host sync`) | `4,194,304 params (40 CTAs)` | 0.754 | 0.08 | 155.8 | 34.8% (BW) | 64.00 |
| Suite D | 4L `D=256` 8E Top-2 `t1.58` MoE Full Train Step | `B=8, T=64 (7.48M params)` | **48.539** | — | — | **`10,548 tok/s`** | 452.07 |
| Suite E | FlashAttention-2 Fwd (`Br=4 Bc=16, 0 T^2 HBM`) | `B=8, T=256, H=4, D=64` | **0.725** | 0.37 | 11.6 | 4.1% (Compute) | **8.03** |
| Suite E | FlashAttention-2 Bwd (`LSE Recompute, 0 T^2 HBM`) | `B=8, T=256, H=4, D=64` | **1.251** | 0.54 | 13.4 | 5.9% (Compute) | **16.03** |
| Suite E | **KV-Cache `M=1` `t1.58 TwoBitFast` Decode** | `4L D=256 E=8` | **5.188 / tok** | — | — | **`192.7 tok/s`** | 452.07 |

- **Real `ptxas` ELF64 CUBIN Verification (Driver 610.88, `0` stack & `0` lmem spills across every kernel):**
  - `sm_80` (`e_flags = 0x6005004`): `moe_fwd_jagged_t158_tc` (`64` regs, `5120 B` smem), `dense_bf16_tc` (`95` regs), `ternary_bf16_twobit` (`64` regs).
  - `sm_90` (`e_flags = 0x6005a04`): `moe_fwd_jagged_t158_tc` (`56` regs, `6144 B` smem), `dense_bf16_tc` (`88` regs), `ternary_bf16_twobit` (`56` regs).
- **Zero-Fallback General GPU Execution & Custom Recurrent SSM Training:**
  - `examples/train_tiny_lm.str::main`: `434` GPU kernels, `cpu_fallback_ops=0`, `3.28e-7` error vs CPU oracle.
  - `examples/custom_ssm_gpu.str` (Recurrent Gated Linear SSM + `t1.58` STE): `0.00e0` loss parity / `1.56e-7` grad parity, 30-step GPU training `0.259133 -> 0.004975` (`75` remat ops, `15,060` GPU kernels, `0.663 s`).
- **Live 60-Step GPU Shakespeare Training & Streaming Generation:**
  - `examples/train_shakespeare_gpu.str`: loss drops `5.6467 -> 2.5369` (`7,021.7 tok/s` debug / `10,548 tok/s` release), lossless `28.55 MiB` `.safetensors` save/reload, and `32/32` (`100%`) GPU KV-cache vs CPU greedy decode parity at **`192.7 tok/s`**.
- **PyTorch/Triton Cloud A100/H100 Comparison:** PyTorch is not installed on the local Windows RTX 2070 SUPER host; all matching baselines (`dense_bf16_gemm.py`, `ternary_t158_linear.py`, `sparse_moe_top2.py`, `jagged_t158_moe.py`, `flash_attn.py`, `transformer_step.py`, `tiny_lm_torch.py`) are wired into `bench/run_on_gpu.py` for turnkey execution on Linux A100/H100 instances.

---

## Quickstart

```bash
# 1. Build Strata CLI and Language Server
cargo build --release -p strata-cli -p strata-lsp

# 2. Type-check, inspect TensorIR, and run 100% natively on CUDA (or CPU oracle)
strata check examples/matmul.str
strata ir examples/matmul.str
strata run examples/matmul.str --device cuda

# 3. Compile & verify genuine NVIDIA ELF64 CUBINs for sm_75, sm_80 (A100), or sm_90 (H100)
strata emit-ptx examples/moe_jagged.str --target sm_80 --verify-cubin
strata emit-ptx examples/moe_jagged.str --target sm_90 --verify-cubin

# 4. Symbolic IR-to-IR reverse-mode autodiff + VRAM-budget rematerialization
strata grad examples/autodiff_mlp.str --fn mlp_loss --vram-cap 300

# 5. Train ANY arbitrary .str architecture natively on GPU via strata-autodiff (zero Rust model code!)
strata run examples/custom_ssm_gpu.str --device cuda --train-fn ssm_loss --steps 30 --vram-cap 1024

# 6. Live GPU training of 4L D=256 8-expert Sparse Ternary MoE LM + .safetensors checkpoint
strata run examples/train_shakespeare_gpu.str --device cuda \
    --data examples/data/shakespeare_corpus.txt \
    --steps 60 \
    --save-checkpoint target/shakespeare.safetensors

# 7. Real streaming GPU generation with persistent KV-cache & M=1 t1.58 TwoBitFast decode
strata sample target/shakespeare.safetensors --prompt "ROMEO:\n" --tokens 64 --temperature 0.0 --device cuda

# 8. Run the real LLM-scale GPU Arena (or cloud A100/H100 head-to-head via bench/run_on_gpu.py)
python bench/arena.py --iters 20

# 9. Run the full verification gate (zero-stub scan, fmt, clippy -D warnings, all tests, real ptxas CUBINs)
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
| 8 | `crates/strata-codegen-ptx` | Pure-Rust PTX 8.0+ backend (`sm_75`/`sm_80`/`sm_90`, Tensor Core `mma.sync`, Crown Jewel `Jagged+t1.58+MMA`, FlashAttn-2, KV-cache decode, general N-D ops, PTX verifier) |
| 9 | `crates/strata-runtime` | Dynamic `nvcuda`/`libcuda` driver & `cuLink*` `ptxas` CUBIN verifier, zero-fallback GPU executor (all 31 ops), `CompiledGpuTrainer`, `GpuKvCacheSampler`, `.safetensors` I/O |
| 10 | `crates/strata-cli` | `strata check \| fmt \| ir \| grad \| roofline \| opt \| emit-ptx \| run \| sample \| bench` |
| 11 | `crates/strata-lsp` | Zero-dependency JSON-RPC 2.0 LSP server (`diagnostics`, `hover`, `definition`) |

All compiler & LSP crates enforce `#![forbid(unsafe_code)]`, zero `todo!()`/`unimplemented!()`, and zero `unwrap()`/`expect()`/`panic!()` in library production code (audited CUDA FFI is isolated strictly to `crates/strata-runtime/src/ffi.rs`).

## Documentation & Tooling

- [`SPEC.md`](SPEC.md) — Canonical grammar, type system, IR invariants, and Strata 3.0 PTX/runtime specification.
- [`ROADMAP.md`](ROADMAP.md) — Phase 0 and Strata 1.0/2.0/3.0 milestone tracker (M1–M17).
- [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md) — Live measured RTX 2070 SUPER Arena benchmarks (Suites A–E).
- [`editors/vscode-strata/`](editors/vscode-strata/) — Installable VS Code extension wired to `strata-lsp`.
