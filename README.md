# Strata

**Strata (`.str`, CLI: `strata`)** is a standalone, pure-Rust, memory-hierarchy-aware, differentiable systems language and direct NVIDIA PTX compiler engineered for next-generation AI training and inference — with **zero C++/LLVM FFI**, **zero runtime autodiff tapes**, **arbitrary-DAG PTX fusion + hardware CUDA Graphs**, **zero-copy Python/PyTorch `torch.library.custom_op` integration**, and **real NVIDIA `ptxas` ELF64 CUBIN verification across `sm_75`, `sm_80`, `sm_90`, Hopper `sm_90a`, and Blackwell `sm_100a`**.

---

## Core Differentiators (Strata 4.0)

1. **First-Class Sub-Byte Types (`t1.58`, `u2`, `fp4`, `bf16`, `f32`, `i32`):**
   - Decoupled physical ternary layouts (`Radix3x5` 1.60 bpw, `TwoBitFast` 2.00 bpw, `BitcosSparse` < 1.58 bpw) with **zero-division, zero-remainder** branchless `lop3.b32` + `ldmatrix.x4` + `mma.sync` PTX register unpacking.
   - Weights travel packed across `HBM -> SRAM -> REG`, cutting weight VRAM **16× vs FP32** (`100.66M` ternary MoE weights fit in **`24.00 MiB`**!).
2. **Arbitrary-DAG PTX Fusion, Hardware CUDA Graphs & Task-Graph Persistent Megakernel (M18):**
   - Automatic subgraph fusion planner (`crates/strata-opt/src/fuse_gpu.rs`) + bespoke zero-spill PTX emitter (`emit_fused.rs`) fusing elementwise chains, row reductions, and `TN`/`NT`/`TT` matmul-accumulate clusters.
   - Zero-alloc `BufferArena` + hardware CUDA Graph capture (`cuStreamBeginCapture` / `cuGraphLaunch`) collapsing 30-step arbitrary `.str` SSM training (`examples/custom_ssm_gpu.str`) from **`481` kernels/step (`311.73 ms`)** -> **`145` fused nodes** -> **`1` host `cuGraphLaunch`/step (`18.28 ms` = `17.1×` wall-clock speedup, `336.5 us` median hardware replay, `loss_diff = 2.35e-7`)**.
   - Device-side Task-Graph Persistent Megakernel (`strata_taskgraph_megakernel`) executing multi-branch dependent DAGs via atomic work-queue + acquire-release GPU scoreboard in **`1` persistent launch (`37.8 us`, `0` host sync)**.
3. **Native Zero-Copy PyTorch / Python Bridge (`crates/strata-py` + `python/strata_torch`, M19):**
   - Pure-Rust C-ABI shared library (`cdylib`) borrowing caller GPU `CUdeviceptr` buffers zero-copy on caller's `CUstream` (zero DtoH/HtoD transfers).
   - Drop-in `python/strata_torch` exposing `@torch.library.custom_op` + `@register_fake` + `@register_autograd` for `t158_linear`, `jagged_t158_moe`, `flash_attention`, and JIT-compiled `.str` functions.
4. **Fused Chunked Linear Cross-Entropy & Live Silicon Autotuner (`strata tune`, M20):**
   - Streams large vocabularies (`V=32,768` / `65,536`) in fixed chunks (`C=512`) with **zero `[B*T, V]` HBM logits allocation**, cutting total peak VRAM **`3.85×` (`V=32k`) / `3.92×` (`V=64k`)** and logits scratch **`190×` / `380×`** (`loss_err = 1.60e-6`, `dH_err = 3.34e-9`, `dW_err = 2.25e-9`).
   - Live empirical autotuner (`strata tune`) compiles parameterized schedules through real NVIDIA `cuLink*`, prunes spilling configs via real `ptxas` register/spill logs, verifies parity, benchmarks via `cuEventElapsedTime`, and persists winners to `.strata-cache/schedules.json`.
5. **Hopper `sm_90a` (`wgmma` + TMA) & Blackwell `sm_100a` (`tcgen05` + `TMEM` + `mxf4`/`nvf4`) (M21):**
   - First-class Blackwell **`TMEM`** memory tier (`HBM <-> SRAM <-> {REG, TMEM}` & `TMEM <-> REG`) with architecture-gated `[E0401]` A100/H100 rejection, `[W0305]` 256 KiB/SM overflow warnings, and B200 `9000 TFLOP/s` native FP4 Tensor Core roofline modeling.
   - Real NVIDIA Driver `610.88` `ptxas` ELF64 CUBINs verified with **`0` stack & `0` spills** for both **Hopper `sm_90a`** (`14,048 B` CUBIN, `58 regs`, TMA `cp.async.bulk.tensor.2d` + `mbarrier` + `wgmma.mma_async`) and **Blackwell `sm_100a`** (`16,032 B` CUBIN, **`24 regs`**, `tcgen05.alloc`/`mma.kind::f16`/`mma.kind::mxf4nvf4.block_scale`/`ld`/`dealloc`).
6. **Crown Jewel Fused `Jagged CSR + t1.58 + mma.sync` MoE & SRAM-Tiled FlashAttention-2:**
   - Single verified PTX kernel combining zero-padding CSR expert slicing, 2-bit `TwoBitFast` weights, branchless `lop3.b32` unpack, and `ldmatrix.x4` + `mma.sync` Tensor Cores (**`0.494 ms`**, **`17.40 TFLOP/s`**, **18.55×** over v1.0).
   - FlashAttention-2 forward & single-pass `LSE`-recomputed backward with zero `O(T^2)` HBM materialization (`5.37e-8` parity).
7. **Adversarial Differential Compiler Fuzzer & 167.8M-Parameter Consumer-GPU Stress Proof (M22):**
   - `224/224` deterministic seeded random `.str` DAGs across 8 compiler-stressing families verified end-to-end across `fmt`, `parse`, `typecheck`, `lower`, `autodiff` (+ tight `vram_cap` remat), DAG fusion (`2,457` clusters), `ptxas` CUBINs (`0` spills), and CPU vs live RTX 2070 SUPER parity (**`worst_cpu_gpu_err = 1.431e-5`**).
   - Live **`167.8M`-parameter** Sparse Ternary MoE (`100.66M` `t1.58` params in `24.00 MiB`) + `V=32,768` Chunked Linear CE (`67.11M` head params) executing end-to-end inside **`579.01 MiB` (`0.57 GiB`) peak VRAM** on an 8 GiB RTX 2070 SUPER!
8. **Pure IR-to-IR Autodiff, Streaming GPU KV-Cache Decode, Formatter, LSP & VS Code Extension:**
   - Zero-fallback general GPU executor (`cpu_fallback_ops == 0` across all 31 `TensorIR` ops), streaming `M=1` KV-cache `t1.58` decode (`192.7 tok/s`, 100% greedy CPU parity), canonical formatter (`strata fmt`), pure-Rust LSP (`strata-lsp`), and VS Code extension (`editors/vscode-strata/`).

---

## Live Measured Silicon Benchmarks (RTX 2070 SUPER, `sm_75`, Driver `610.88`)

Every number below was **measured live on real GPU silicon** via `cuEventElapsedTime` / wall-clock / real `cuLink*` `ptxas` metadata and verified against Strata's CPU golden oracle. Full details in [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md).

### Strata v1.0 -> Strata 4.0 Frontier Highlights

| Benchmark / Capability | Baseline (v1.0 / v3.0 / Naive) | Strata 4.0 (Live Measured) | Verified Gain / Result |
|---|---:|---:|---|
| Dense GEMM + SiLU (`512^3`) | `302.02 us` (`0.89 TFLOP/s`) | **`24.54 us`** (`10.94 TFLOP/s` TC) | **12.31×** |
| Ternary `t1.58` Linear (`512^3`) | `954.40 us` (3.16× slower than dense) | **`35.42 us`** (`7.58 TFLOP/s` `TwoBitFast` TC) | **26.94×** |
| Crown Jewel `Jagged+t1.58+MMA` MoE (`T=1024, D=1024, H=2048, E=16`, Zipf) | `9.157 ms` (`128 MiB` FP32 W) | **`0.494 ms`** (`17.40 TFLOP/s`, **`8 MiB`** W) | **18.55× (`16×` less weight VRAM)** |
| **M18** Arbitrary `.str` SSM Training (`custom_ssm_gpu.str`, 30 steps) | `481` kernels/step (`311.73 ms`) | **`1` `cuGraphLaunch`/step (`18.28 ms`, `336.5 us` replay)** | **`17.1×` speedup, `3.32×` fusion, `2.35e-7` parity** |
| **M18** Task-Graph Persistent Megakernel (`6`-node DAG, 4 CTAs) | Multi-kernel host launch | **`1` launch (`37.8 us`, `0` host sync)** | **`2.56e-6` parity, `0` spills** |
| **M20** Chunked Linear CE (`V=32,768` / `65,536`, `N=1024, C=512`) | `516 MiB` / `1028 MiB` peak | **`134 MiB` / `262 MiB` peak (`2.02 MiB` scratch)** | **`3.85×` / `3.92×` VRAM cut (`190×` / `380×` scratch cut)** |
| **M20** Live Silicon Autotuner (`strata tune`, `512^3`) | Unpruned candidate pool | **`t64x64x32_r4x4_xor` (`149.5 us`, `63 regs`, `0 B` spill)** | **Spill-pruned via real `cuLink*` + cached** |
| **M21** Hopper `sm_90a` & Blackwell `sm_100a` Real `ptxas` CUBINs | Unverified PTX | **`sm_90a`: `14,048 B` (`58 regs`) / `sm_100a`: `16,032 B` (`24 regs`)** | **`0` stack, `0` spills under Driver `610.88`** |
| **M22** Adversarial Differential Fuzzer (`224` random `.str` DAGs) | N/A | **`224/224` PASSED (`2,457` fused clusters, `3,463` remat ops)** | **`worst_cpu_gpu_err = 1.431e-5`, `0` spills** |
| **M22** **167.8M-Param Live Stress (`100.66M` `t1.58` MoE + `67.11M` `V=32k` Head)** | OOM / multi-GiB FP32 | **`579.01 MiB` (`0.57 GiB`) peak VRAM, MoE `1.031 ms`** | **167.8M live params inside 8 GiB consumer GPU** |

- **PyTorch/Triton Cloud A100/H100 Comparison:** PyTorch is not installed on the local Windows RTX 2070 SUPER host; all matching baselines (`dense_bf16_gemm.py`, `ternary_t158_linear.py`, `sparse_moe_top2.py`, `jagged_t158_moe.py`, `flash_attn.py`, `transformer_step.py`, `tiny_lm_torch.py`) plus `strata_torch` are wired into `bench/run_on_gpu.py` for turnkey execution on Linux A100/H100/B200 instances.

---

## Quickstart

```bash
# 1. Build Strata CLI, LSP, and zero-copy Python C-ABI library
cargo build --release -p strata-cli -p strata-lsp -p strata-py

# 2. Type-check, inspect TensorIR, and run 100% natively on CUDA (or CPU oracle)
strata check examples/stress_100m_moe.str
strata roofline examples/stress_100m_moe.str --target b200
strata run examples/matmul.str --device cuda

# 3. Compile & verify genuine NVIDIA ELF64 CUBINs across sm_75, sm_80, sm_90, sm_90a, and sm_100a
strata emit-ptx examples/matmul.str --target sm_90a --dims M=128,K=128,N=128 --verify-cubin
strata emit-ptx examples/matmul.str --target sm_100a --dims M=128,K=128,N=128 --verify-cubin

# 4. Run live silicon autotuning (prunes spilling schedules via real cuLink*, saves .strata-cache/schedules.json)
strata tune examples/matmul.str --dims M=512,K=512,N=512 --iters 20

# 5. Train ANY arbitrary .str architecture natively on GPU with DAG fusion + CUDA Graphs
strata run examples/custom_ssm_gpu.str --device cuda --train-fn ssm_loss --steps 30 --vram-cap 1024

# 6. Test the zero-copy Python / PyTorch GPU bridge
python python/strata_torch/test_strata_torch.py

# 7. Streaming GPU generation with persistent KV-cache & M=1 t1.58 TwoBitFast decode
strata run examples/train_shakespeare_gpu.str --device cuda --data examples/data/shakespeare_corpus.txt --steps 60 --save-checkpoint target/shakespeare.safetensors
strata sample target/shakespeare.safetensors --prompt "ROMEO:\n" --tokens 64 --temperature 0.0 --device cuda

# 8. Run the full 38-step verification gate (zero-stub scan, fmt, clippy -D warnings, 224-seed fuzzer, 167.8M stress, real ptxas CUBINs)
python tools/gate.py
```

---

## Workspace Architecture (Strict One-Way Cargo DAG)

| Layer | Crate | Responsibility |
|---:|---|---|
| 1 | `crates/strata-syntax` | Lexer, Pratt parser, span-tracked AST, `ariadne` diagnostics, canonical formatter (`strata fmt`), `TMEM` syntax |
| 2 | `crates/strata-types` | Symbolic shape algebra, `t1.58`/`u2`/`fp4`/`bf16`/`f32`/`i32` codecs, `HBM`/`SRAM`/`TMEM`/`REG` & `Jagged` checker |
| 3 | `crates/strata-ir` | Arena-backed SSA `TensorIR`, `TileIR`, `SchedIR`, exhaustive verifiers, and 8-family adversarial fuzzer (`fuzz.rs`) |
| 4 | `crates/strata-autodiff` | Pure `TensorIR -> TensorIR` symbolic VJP + STE + `vram_cap` rematerialization |
| 5 | `crates/strata-roofline` | Static analytical A100/H100/B200 roofline model (`9000 TFLOP/s` FP4, `256 KiB` TMEM, `[E0401]`/`[W0305]`) |
| 6 | `crates/strata-opt` | Bit-unpack sinking, arbitrary-DAG GPU fusion planner (`fuse_gpu.rs`), autotune space (`autotune.rs`), `TileIR`/`SchedIR` lowering |
| 7 | `crates/strata-codegen-cpu` | Deterministic CPU golden oracle (`f32`/`bf16`/`f64` oracle + `TileIR` interpreter) |
| 8 | `crates/strata-codegen-ptx` | Pure-Rust PTX 8.0–8.7 backend (`sm_75`–`sm_100a`, `mma.sync`, Hopper `wgmma`+TMA, Blackwell `tcgen05`+`TMEM`+`mxf4`, bespoke fused DAGs, Chunked CE, FlashAttn-2, Task-Graph megakernel, strict PTX verifier) |
| 9 | `crates/strata-runtime` | Dynamic `nvcuda`/`libcuda` driver & `cuLink*` `ptxas` CUBIN verifier, zero-fallback fused+CUDA-Graph GPU executor, live silicon autotuner, `CompiledGpuTrainer`, `GpuKvCacheSampler`, `.safetensors` I/O |
| 10 | `crates/strata-py` | Zero-copy C-ABI shared library (`cdylib`) powering `python/strata_torch/` (`torch.library.custom_op`) |
| 11 | `crates/strata-cli` | `strata check \| fmt \| ir \| grad \| roofline \| opt \| emit-ptx \| run \| sample \| tune \| bench` |
| 12 | `crates/strata-lsp` | Zero-dependency JSON-RPC 2.0 LSP server (`diagnostics`, `hover`, `definition`) |

All compiler, CLI, and LSP crates enforce `#![forbid(unsafe_code)]`, zero `todo!()`/`unimplemented!()`, and zero `unwrap()`/`expect()`/`panic!()` in library production code (audited CUDA/C-ABI FFI is isolated strictly to `crates/strata-runtime` and `crates/strata-py`).
