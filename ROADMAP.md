# Strata Compiler Roadmap

Strata is developed in strict vertical phases. Each phase must satisfy all exit criteria and pass `python tools/gate.py` before work begins on the next phase.

---

## Phase 0 — End-to-End Vertical Slice (Complete)

**Goal:** Standalone pure-Rust front-end, type/shape/memory-tier checker, verified `TensorIR`, deterministic CPU reference interpreter, and CLI running real `f32`/`bf16` matmul + activation kernels.

**Crates:** `strata-syntax`, `strata-types`, `strata-ir`, `strata-codegen-cpu`, `strata-cli`.

### Exit Criteria
- [x] `SPEC.md` (v0.1 grammar, `f32`/`bf16`/`t1.58`, `HBM`/`SRAM`/`REG`, `TensorIR` SSA invariants) and `ROADMAP.md` (Phases 0–4) committed.
- [x] Cargo workspace (`edition = "2024"`) and `tools/gate.py` running `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and CLI smoke checks.
- [x] `strata-syntax`: span-tracked lexer, recursive-descent/Pratt parser, `ariadne` diagnostics with source spans and fix hints, explicit rejection of future-phase constructs.
- [x] `strata-types`: canonical symbolic shape algebra, `f32`/`bf16` (IEEE RNE)/`t1.58` (5 trits/byte) types, strict `HBM <-> SRAM <-> REG` memory-tier checker.
- [x] `strata-ir`: arena-backed `TensorIR` SSA with typed IDs, deterministic printer, AST lowering, and strict `strata_ir::verify` called on every build/lowering path.
- [x] `strata-codegen-cpu`: deterministic CPU golden oracle supporting `f32`, `bf16`, and `t1.58` pack/unpack with numerical parity unit tests.
- [x] `strata-cli`: working `strata check`, `strata ir`, and `strata run` commands.
- [x] `examples/matmul.str` executes real `f32` and `bf16` matrix multiplication + activation on CPU.
- [x] Automated test coverage in `tests/ui/` (valid + shape-mismatch, illegal memory-tier, `t1.58` direct-compute, and future-phase diagnostics), `tests/ir/` (verified IR snapshots), and negative IR verifier unit tests.
- [x] `python tools/gate.py` passes with zero warnings and zero stubs.

---

## Strata 1.0 Long-Horizon Milestones (M1–M7)

- [x] **Milestone 1:** Full training ops (`div`, `exp`, `log`, `rsqrt`, `sin`, `cos`, `tanh`, `reduce_*`, `broadcast`, `reshape`, N-D `transpose`, `slice`, `concat`, `gather`, `scatter_add`, `i32`, tuples, bounded `for` loops), `strata-autodiff` pure `TensorIR -> TensorIR` VJP + STE + `vram_cap` rematerialization, `strata grad`, and central finite-difference suite (`<= 1e-4`).
- [x] **Milestone 2:** `TileIR` dialect + verifier, `strata-roofline` (A100/H100/B200), `strata-opt` (DCE, CSE, redundant move elim, fusion, bit-unpack sinking, async pipelining, roofline auto-tiling), `strata roofline`.
- [x] **Milestone 3:** Multi-layout `t1.58` codecs (`Radix3x5`, `TwoBitFast`, `BitcosSparse`), `u2`/`fp4` with STE, native zero-padding `Jagged` sparse MoE tensors and grouped matmul.
- [x] **Milestone 4:** Pure-Rust `strata-codegen-ptx` (`sm_80`/`sm_90`) + in-tree PTX verifier + `strata-runtime` dynamic CUDA driver loader + `bench/run_on_gpu.py`.
- [x] **Milestone 5:** `SchedIR` persistent `@step` megakernels + `std/` library (`std/nn.str`, `std/quant.str`, `std/optim.str`) + `use` module imports.
- [x] **Milestone 6:** `strata fmt`, `crates/strata-lsp`, and `bench/` PyTorch/Triton head-to-head suite + `strata bench`.
- [x] **Milestone 7:** `examples/train_tiny_lm.str` Sparse Ternary MoE Transformer LM + `bench/baselines/tiny_lm_torch.py` passing all 5 Boss-Fight criteria.

---

## Strata 2.0 — The Speed War (Milestones M8–M12)

- [x] **Milestone 8:** High-throughput PTX codegen (`128x128x8` 8x8 register-tiled FP32 GEMM + `64x64x32` `ldmatrix.x4` + `mma.sync` Tensor Core GEMM for `sm_75`/`sm_80`/`sm_90`, 128-bit vectorized I/O, XOR-swizzled SRAM, strict `mma.sync`/`ldmatrix` PTX verifier). Live RTX 2070 SUPER: **12.31x** speedup on `512^3` (`302.02 us -> 24.54 us`), **5.60–6.21 TFLOP/s** FP32, **25.79 TFLOP/s** Tensor Core on `2048^3` with exact parity.
- [x] **Milestone 9:** Warp-speed sub-byte `t1.58` unpacking (`TwoBitFast` `32x64x32` bit-parallel `lop3.b32` + `ldmatrix.x4` + `mma.sync`, `Radix3x5` zero-div Barrett+LUT, `BitcosSparse` warp-cooperative `popc.b32`, zero `div`/`rem` enforced). Live RTX 2070 SUPER: **26.94x** speedup on `512^3` (`954.40 us -> 35.42 us`), **16.15 TFLOP/s** on `2048^3`, and beats BOTH dense FP16 Tensor Core (`1.44x–1.53x`) and dense FP32 (`11.95x–12.64x`) across memory-bound `M=1, 8, 32` (`K=2048, N=2048`) with exact parity (`<= 1e-5` F32 / `0.000359` TC).
- [x] **Milestone 10:** End-to-end GPU execution (`strata run --device auto|cpu|cuda`), pure-Rust `.safetensors` binary reader/writer, binary `u32` & UTF-8 byte token ingestion (`std/io.str`), and `examples/train_shakespeare_gpu.str` (4-layer `D=256` 8-expert Top-2 Sparse Ternary `t1.58` MoE LM, 7.48M params). Live RTX 2070 SUPER: step-1 parity `0.00e0` loss / `2.98e-7` max grad (FP32 STE) and `1.93e-5` loss / `5.27e-4` max grad (`TwoBitFast` TC); 60-step live training `5.6467 -> 2.5259` at `6,688.2 tok/s` (`189.32 MiB` peak VRAM) with lossless `28.55 MiB` `.safetensors` save/reload (`0.00e0` diff).
- [x] **Milestone 11:** Real LLM-scale Head-to-Head Arena (`strata bench --arena`, `bench/arena.py`, `bench/ARENA_REPORT.md`, `bench/run_on_gpu.py`) + live RTX 2070 SUPER optimization loop upgrading `Jagged` CSR MoE (`T=1024, D=1024, H=2048, E=16`, Zipfian skew) from `16x16` scalar (`9.157 ms`, `0.94 TFLOP/s`) to `64x64x16` `4x4` register-tiled vectorized PTX (`2.126 ms`, `4.04 TFLOP/s` — **4.31x** measured speedup with `<= 1e-5` parity); Suite A `4096^3` TC reaches `24.69 TFLOP/s` (`68.2%` peak), Suite B `16x4096x4096` `t1.58 TwoBitFast` beats Dense TC `1.46x` (`68 us` vs `99 us`) at `7.4x` less VRAM.
- [x] **Milestone 12:** Installable VS Code extension (`editors/vscode-strata/` with TextMate grammar, language config, and TypeScript `strata-lsp` client), comprehensive root `README.md` with exact live measured Arena numbers, and final 32-check `v2.0` release gate (`python tools/gate.py`).

---

## Strata 3.0 — No Shortcuts + Crown Jewel Kernels (Milestones M13–M17)

- [x] **Milestone 13:** Real NVIDIA in-driver `ptxas` ELF64 CUBIN compilation (`cuLinkCreate_v2`/`cuLinkAddData_v2`/`cuLinkComplete`) + `strata emit-ptx --verify-cubin` proving ALL `sm_75`, `sm_80` (Ampere `bf16 mma.sync.m16n8k16` + `cp.async`), and `sm_90` (Hopper) kernels compile to genuine ELF64 CUBINs with `0` stack / `0` local-memory spills (plus negative `ptxas` rejection proof).
- [x] **Milestone 14:** Crown Jewel Fused `Jagged CSR + t1.58 TwoBitFast + ldmatrix.x4 + mma.sync` Tensor Core MoE kernel (`emit_jagged_t158_mma.rs`, zero `div`/`rem`, `0` spills on `sm_75`/`sm_80`/`sm_90`) + SRAM-tiled FlashAttention-2 forward & single-pass LSE-recomputed backward (`emit_flash_attn.rs`, zero `O(T^2)` HBM). Live RTX 2070 SUPER: Crown Jewel hits **`0.565 ms` (`15.20 TFLOP/s`)** on Suite C (`T=1024 top-2, D=1024, H=2048, E=16`, Zipf skew, `8 MiB` weights — **3.78x** vs M11 FP32 MoE `2.138 ms`, **16.20x** vs v1.0 `9.157 ms`, `0.000000` parity error); FlashAttn-2 hits `1.19e-7` fwd / `8.34e-7` bwd parity and `0.892 ms` fwd / `1.548 ms` bwd on `(B=8, T=256, H=4, D=64)`.
- [x] **Milestone 15:** Zero-shortcuts general compiled-graph GPU `TensorIR` executor (ALL 31 `Op` variants natively in GPU VRAM via `emit_runtime_nd.rs` & `emit_runtime_moe.rs`, `cpu_fallback_ops == 0`, zero host round-trips across `ForLoop`/`Call`/`Jagged`) + `CompiledGpuTrainer` (`strata-autodiff` VJP + `vram_cap` remat + GPU AdamW + `.safetensors` on ANY arbitrary `.str`, wired via `strata run --train-fn`). Live RTX 2070 SUPER: `examples/train_tiny_lm.str::main` (`434` GPU kernels, `cpu_fallback_ops=0`, `3.28e-7` err), `@moe_loss_grad` (`45` GPU kernels, `1.49e-8` err), and novel Recurrent SSM `examples/custom_ssm_gpu.str` (`0.00e0` loss diff / `1.56e-7` max grad diff, `75` remat ops, 30-step GPU training `0.259133 -> 0.004975` across `15,060` GPU kernels in `0.663 s`).
- [x] **Milestone 16:** Real `strata sample` streaming GPU generation (`crates/strata-runtime/src/sampler.rs`, `crates/strata-cli/src/sample_cmd.rs`) with persistent per-layer GPU KV-cache (`strata_rt_kv_attn_decode` verified `0` spills on `sm_75`/`sm_80`/`sm_90`), zero per-token `cuMemAlloc`, and memory-bound `M=1` `t1.58 TwoBitFast` Tensor Core decode. Live RTX 2070 SUPER (4L `D=256` 8-expert Sparse Ternary MoE): **32/32 (`100%`) token-for-token greedy parity vs CPU oracle**, **`187.2 tok/s` (`5.34 ms/tok`)** streaming decode.
- [x] **Milestone 17:** Upgraded Strata 3.0 LLM-Scale GPU Arena (`crates/strata-cli/src/arena.rs`, `bench/arena.py`, `bench/ARENA_REPORT.md` across Suites A–E including Crown Jewel `0.494 ms` / `17.40 TFLOP/s` = **18.55x** vs v1.0, FlashAttn-2 `0.725 ms` fwd / `1.251 ms` bwd, 4L MoE step `10,548 tok/s`, and KV-cache `t1.58` decode `192.7 tok/s`), added cloud A100/H100 PyTorch baselines (`bench/baselines/jagged_t158_moe.py`, `bench/baselines/flash_attn.py`), updated `README.md`, `SPEC.md`, and final 33-check Strata 3.0 gate (`python tools/gate.py`).

---

## Phase 1 — Sub-Byte Types, `TileIR` Lowering & Optimization Passes

**Goal:** Extend sub-byte support to `u2`, `fp4`, and `fp8`; introduce `TileIR` for explicit tiled execution; implement fusion and register bit-unpack sinking in `strata-opt`.

**Crates Added:** `strata-opt` (plus `TileIR` module in `strata-ir`).

### Exit Criteria
- [ ] `u2`, `fp4` (E2M1), and `fp8` (E4M3/E5M2) types specified in `SPEC.md`, bit-packed in `strata-types`, and validated on CPU oracle.
- [ ] `TileIR` SSA representation and strict `verify_tile_ir` verifier in `strata-ir`.
- [ ] `TensorIR -> TileIR` tiling pass with explicit SRAM double-buffering shapes and compile-time SRAM capacity validation.
- [ ] `strata-opt` passes: elementwise epilogue fusion (matmul + bias + activation) and bit-unpack sinking (`t1.58`/`fp4` unpacked directly in `REG` without SRAM materialization).
- [ ] Every `strata-opt` pass calls `strata_ir::verify` and preserves CPU oracle parity (`f32 <= 1e-5`, `bf16 <= 1e-2`).
- [ ] `tests/ir/` structural snapshots for before/after optimization passes.

---

## Phase 2 — Static Roofline Diagnostics & Sparse `Jagged` MoE Tensors

**Goal:** Deliver compile-time A100/H100/B200 roofline diagnostics and first-class `Jagged` routed tensors for zero-padding sparse Mixture-of-Experts execution.

**Crates Added:** `strata-roofline`.

### Exit Criteria
- [ ] Hardware profiles (`A100`, `H100`, `B200`) modeling peak FLOP/s, HBM bandwidth, SRAM capacity, and register pressure.
- [ ] `strata roofline <file.str> --arch <a100|h100|b200>` reports arithmetic intensity (FLOP/byte), memory-bound vs. compute-bound regime, register spill warnings, and actionable fix hints with source spans.
- [ ] `Jagged<DType, [Tokens, D], Experts, Tier>` syntax, offset-table type rules, and `TensorIR`/`TileIR` ops (`route`, `grouped_matmul`, `unroute`).
- [ ] CPU golden oracle executes zero-padding sparse MoE routing and grouped matmul matching dense masked reference within tolerance.
- [ ] `tests/ui/` roofline warning snapshots and `Jagged` type-error diagnostics.

---

## Phase 3 — Symbolic Reverse-Mode Autodiff & VRAM-Budget Rematerialization

**Goal:** Differentiate `TensorIR` SSA programs symbolically into forward+backward graphs with automated activation checkpointing under a static VRAM budget.

**Crates Added:** `strata-autodiff`.

### Exit Criteria
- [ ] `@grad` annotation and differentiation entrypoints parsed, type-checked, and lowered.
- [ ] Symbolic VJP rules for `MatMul`, `Binary`, `Unary` (`relu`, `silu`, `gelu`), `Transpose`, `MoveTier`, `Cast`, and straight-through estimator (STE) gradients for sub-byte quantized weights (`t1.58`/`fp4`).
- [ ] Static liveness and peak-HBM estimator paired with a VRAM-budget rematerialization solver trading cheap recomputation for activation memory.
- [ ] Every generated backward `TensorIR` function passes `strata_ir::verify`.
- [ ] Central finite-difference gradient verification in `f32`/`f64` achieves relative error `<= 1e-4` across all differentiable ops and composed MLP/attention blocks.

---

## Phase 4 — Direct NVIDIA PTX Codegen, `SchedIR` & Persistent `@step` Megakernels

**Goal:** Emit NVIDIA PTX directly in pure Rust (zero LLVM/C++ FFI), schedule async pipelines (`cp.async` / TMA + MMA), and execute fused forward + backward + optimizer `@step` megakernels with measured GPU parity and benchmarks.

**Crates Added:** `strata-codegen-ptx`, `strata-runtime` (plus `SchedIR` in `strata-ir`).

### Exit Criteria
- [ ] `SchedIR` with warp/CTA partitioning, software-pipelined async copies, and barrier verification in `strata-ir`.
- [ ] `strata-codegen-ptx`: pure-Rust PTX emitter targeting `sm_80` (A100) and `sm_90` (H100), including fused `t1.58` register unpacking and Tensor Core MMA instructions.
- [ ] `strata-runtime`: thin CUDA driver API loader (`cuModuleLoadDataEx`, `cuLaunchKernel`, CUDA event timers) compiling cleanly on hosts with or without a GPU driver installed.
- [ ] Persistent `@step` megakernel compilation fusing forward, backward, and optimizer update with zero mid-step host synchronization.
- [ ] GPU execution matches `strata-codegen-cpu` golden oracle (`f32 <= 1e-5`, `bf16 <= 1e-2`) on real CUDA hardware.
- [x] `strata bench` reports measured CUDA event timings and peak VRAM against `bench/baselines/` (never estimated).

---

## Strata 4.0 — Frontier Compiler Warfare (Milestones 18–22)

### Milestone 18 — Arbitrary-DAG PTX Fusion, Hardware CUDA Graphs & Task-Graph Megakernel
- [x] Arbitrary-DAG GPU fusion planner (`crates/strata-opt/src/fuse_gpu.rs`) + bespoke zero-spill PTX emitter (`crates/strata-codegen-ptx/src/emit_fused.rs`) covering `FusedElemCluster`, `FusedRowReduceCluster`, and `FusedGemmCluster` (`TN`/`NT`/`TT` + accumulate epilogue).
- [x] Async stream dispatch + hardware CUDA Graph capture & replay (`crates/strata-runtime/src/cuda_graph.rs`, `BufferArena`, `strata_rt_adamw_tick` + `strata_rt_adamw_step_graph`) collapsing 30-step `examples/custom_ssm_gpu.str` training from 481 kernels/step (`311.7 ms`) -> 145 fused kernels/step (`3.32x` launch reduction) -> `1` host `cuGraphLaunch`/step (`18.3 ms`, `17.1x` wall-clock speedup, `336.5 us` median hardware replay, `<= 1e-5` parity, `0` spills on `sm_75`/`sm_80`/`sm_90`).
- [x] Device-side task-graph persistent megakernel (`strata_taskgraph_megakernel`) executing multi-branch dependent DAGs (`MatMul`, `Silu`, `Add`, `Tanh`, `AdamW`) in 1 persistent launch with hardware acquire-release scoreboard and `0` host sync (`<= 1e-5` parity, `0` spills).

### Milestone 19 — `strata-py` Native Zero-Copy PyTorch Extension (`torch.library.custom_op`)
- [x] `crates/strata-py` C-ABI shared library (`cdylib`) exposing zero-copy CUDA `CUdeviceptr` + `CUstream` entrypoints (`compile`, `jagged_t158_moe`, `flash_attention`, `pack_t158`, `t158_linear`) verified live via `crates/strata-py/tests/m19_cabi_bridge.rs`.
- [x] `python/strata_torch/` package (`ctypes` zero-copy CUDA bridge + `torch.library.custom_op` with `@register_fake` & `@register_autograd`) verified live on RTX 2070 SUPER via `python/strata_torch/test_strata_torch.py` (`FlashAttn-2` `5.37e-8`, `compile(.str)` `1.19e-7`, `t158_linear` `dX` `1.43e-6`, `Jagged t1.58 MoE` `1.53e-3`).

### Milestone 20 — Fused Chunked Linear Cross-Entropy & Live Silicon Autotuner
- [x] Fused chunked linear cross-entropy (`emit_chunked_ce.rs` + `std/nn.str::chunked_cross_entropy`) with `0 [B*T, V]` HBM materialization, live RTX 2070 SUPER parity (`loss 1.60e-6`, `dH 3.34e-9`, `dW 2.25e-9`), and `3.85x` (`V=32768`) / `3.92x` (`V=65536`) total peak VRAM reduction (`190x`/`380x` scratch reduction).
- [x] Live hardware autotuner (`crates/strata-opt/src/autotune.rs` + `emit_tunable_gemm.rs` + `strata-runtime/src/autotuner.rs` + `strata tune`) pruning spilling configs via real `cuLink*`, benchmarking zero-spill survivors via `cuEventElapsedTime` (`t64x64x32_r4x4_xor`, `63 regs`, `0 B` spill, `149.5 us` / `1.80 TFLOP/s` at `512^3`), persisting to `.strata-cache/schedules.json` with verified cache hit.

### Milestone 21 — Hopper `sm_90a` (`wgmma` + TMA) & Blackwell `sm_100a` (`tcgen05` + `TMEM` + `mxf4`/`nvf4`)
- [x] `TMEM` memory tier (`load_tmem`/`store_tmem`) + B200 `9000 TFLOP/s` FP4 & `256 KiB/SM` `TMEM` support in `strata-syntax`/`strata-types`/`strata-ir`/`strata-autodiff`/`strata-roofline` with `[E0401]` A100/H100 rejection & `[W0305]` capacity warnings.
- [x] Hopper `sm_90a` (`emit_sm90.rs`: `wgmma.mma_async` + TMA `cp.async.bulk.tensor.2d` + `mbarrier`, `14,048 B` CUBIN, `58 regs`, `0` spills) & Blackwell `sm_100a` (`emit_sm100.rs`: `tcgen05.alloc`/`mma.kind::f16`/`mma.kind::mxf4nvf4.block_scale`/`ld`/`dealloc`, `16,032 B` CUBIN, `24 regs`, `0` spills) verified both in-tree and by real NVIDIA Driver `610.88` `cuLink*` `ptxas`.

### Milestone 22 — Differential Compiler Fuzzer, 100M-Param MoE Stress Proof & Final v4.0 Gate
- [x] Seeded differential compiler fuzzer (`crates/strata-ir/src/fuzz.rs`, `224/224` random `.str` DAGs across 8 families, `2,457` fused clusters, `3,463` remat ops, `29` zero-spill real `ptxas` CUBINs, `worst_cpu_gpu_err = 1.431e-5`, `worst_remat_err = 1.383e-5`).
- [x] `examples/stress_100m_moe.str`: real `167.8M`-param (`100.66M` `t1.58` 16E Top-2 MoE in `24.00 MiB` + `67.11M` `V=32768` Chunked CE head) executing live inside `579.01 MiB` (`0.57 GiB`) peak VRAM on an 8 GiB RTX 2070 SUPER (`1.031 ms` MoE TC fwd, `loss = 10.3972`), plus final Strata 4.0 `README.md`, `bench/ARENA_REPORT.md`, `SPEC.md`, and 100% green 38-step v4.0 gate.

---

## Strata 5.0 — Production Pretraining, Distributed Collectives & PyTorch Arena Rematch (Milestones 23–26)

### Milestone 23 — Tensor Core / `t1.58` / `Jagged MoE` Autotuner, Unaligned Prime Shapes & Surgical Kernel Speedups
- [x] Real CUDA PyTorch 2.6 (`cu124`) bridge & honest `sm_75` FP16 cuBLAS baseline fix (`CudaSession::attach_or_new` Primary Context sharing via `cuDevicePrimaryCtxRetain`, PEP 563 schema fix in `python/strata_torch/ops.py`, native FP16 Tensor Core PyTorch baselines).
- [x] Hardware autotuner upgraded (`strata tune --kind tc|t158|jagged_moe|fp32`, `autotuner_tc.rs`, `emit_mma.rs` 8-warp `128x64x32` 78-reg TC GEMM): `512^3` TC `22.9 us` (`11.72 TFLOP/s`), `2048^3` TC `727.8 us` (`23.60 TFLOP/s`, beating `64x64x32` `792.0 us`), `t1.58` `25.4 us` (`10.58 TFLOP/s`), `Jagged MoE` `37.3 us` (`14.38 TFLOP/s`), with live `cuLink*` spill pruning.
- [x] Surgical PTX upgrades closing live PyTorch Arena gaps: `64x64x16` 4×4 register-tiled `strata_rt_gemm_ext` (**`3.13x`** faster Chunked Linear CE: `424.6 ms -> 135.7 ms`), register-resident `Br=16, Bc=16` FlashAttention-2 Fwd (**`2.10x`** faster: `0.729 ms -> 0.347 ms`) & shared-dK/dV `Br=8` Bwd (**`1.33x`** faster: `1.260 ms -> 0.950 ms`), plus full unaligned prime-shape parity (`17x33x19`, `131x37x67`, `B=2,T=19,H=3,D=37`).

### Milestone 24 — Production Pretraining Engine (`strata train` & `strata chat`)
- [x] Pure-Rust byte-level BPE tokenizer (`crates/strata-runtime/src/bpe.rs`: `1.49x` Shakespeare compression, 100% lossless Unicode UTF-8 round-trip, deterministic JSON `save`/`load`), streaming multi-shard `u32`/`u16` binary loader (`shard.rs`, zero full-corpus copy), cosine LR warmup schedule, multi-microbatch gradient accumulation, GPU warp-shuffle global L2 gradient norm & clipping (`strata_rt_l2_sum_sq_f32` + `strata_rt_scale_inplace_f32`, `0.00e0` rel err), and full `.safetensors` checkpoint save + exact `--resume` (weights + AdamW `m`/`v` + step + shard cursor).
- [x] `strata train` & `strata chat` CLI subcommands (`crates/strata-cli/src/train_cmd.rs`) verified live on RTX 2070 SUPER (`loss 5.9755 -> 4.6296`, `12,617.5 tok/s`, `18.34 MiB` peak VRAM, exact resume parity, and live BPE streaming KV-cache generation).

### Milestone 25 — Multi-GPU Distributed Runtime (NCCL FFI + `TensorIR`/`SchedIR` Collectives)
- [x] First-class `HBM`-enforced collectives (`all_reduce`, `reduce_scatter`, `all_gather`, Expert-Parallel `all_to_all`) across `strata-types` (`[E0203]` tier / `[E0201]` divisibility + symbolic `DimExpr` cancellation), `strata-ir` (`Op::Collective` + `SchedOp::CollectiveAsync` / `SyncKind::CommStreamWait`), exact symbolic VJPs in `strata-autodiff` (`1.54e-6` central finite-diff rel err), NVLink roofline modeling (`600`/`900`/`1800` GB/s + `[W0306]` comm-bound diagnostics), CPU oracle, and dynamic `nccl.dll`/`libnccl.so.2` FFI + hardware `CudaEvent` compute/comm overlapped `MultiRankGpuGroup` (`crates/strata-runtime/src/nccl.rs`: live GPU `ep_moe_distributed` bwd `6.98e-10`, 4-rank AR/RS+AG `0.00e0`, EP A2A bit-exact).

### Milestone 26 — Adversarial PyTorch Arena Rematch, 1,000-Step Drift Proof & Release Packaging
- [x] Live PyTorch 2.6 (`cu124`) `torch.autograd.gradcheck` on `strata::flash_attention` + SDPA (`8.94e-8` out, `2.98e-8` dQ/dK, `7.15e-7` dV) & STE `t1.58_linear` (`7.63e-6` dX, `3.81e-6` dW) autograd parity; full live BEFORE vs AFTER Strata 5.0 vs PyTorch 2.6 + real FP16 cuBLAS Arena rematch (`bench/ARENA_REPORT.md`: Crown Jewel MoE **`4.57×` faster**, FP32 MoE **`2.98×` faster**, Decode `t1.58` **`2.21×` faster than cuBLAS / `6.25×` faster than int8 / `7.4×` less VRAM**, `2048^3` TC **`91.1%` of cuBLAS**).
- [x] 1,000-step long-horizon live GPU drift & stability proof (`crates/strata-cli/tests/m26_drift_and_release.rs`): 1,000 CUDA-Graph steps on `custom_ssm_gpu.str` in `0.505 s` with **`max_loss_drift = 1.49e-8`**, **`max_weight_drift = 3.19e-6`**, `0` NaNs vs CPU oracle, PLUS 1,000-step Sparse Ternary MoE LM (`15,471 tok/s`, loss `5.5973 -> 2.5543 -> 2.3119`, `0` NaNs) with step-500 `.safetensors` resume.
- [x] Release packaging (`tools/package_release.py` -> `dist/`): release `strata.exe`, `strata-lsp.exe`, `strata_py.dll`, verified PEP 427 `strata_torch-0.5.0-py3-none-win_amd64.whl` (`pip install` + live CUDA verified), and OPC `strata-lang-0.5.0.vsix` VS Code extension, passing 100% green 43-step Strata 5.0 verification gate.

---

## Strata 6.0 — Private Superweapon (Milestones 27–31)

### Milestone 27 — Tensor Core FlashAttention-2 (`D=64` & `D=128`, GQA, Causal, Window, 5x TC MMA Bwd)
- [x] `emit_flash_attn_tc.rs` & `emit_flash_attn_tc_bwd.rs`: `m16n8k8` FP16 (`sm_75`) & `m16n8k16` BF16 + `cp.async` (`sm_80`/`sm_90`) FlashAttention-2 Fwd (`Br=64, Bc=32`, register-resident Q/S/P, 2-step warp shuffle softmax) & 5-MMA Bwd (`D=64` 29.7 KiB SRAM & `D=128` 32.0 KiB aliased SRAM) with GQA, causal block skipping, sliding window, unaligned `T`, and `[B,H,T,D]`/`[B,T,H,D]` zero-copy support (`0` spills across `sm_75`/`sm_80`/`sm_90`).
- [x] Wired end-to-end across `strata-runtime`, `strata-py`, `strata_torch.flash_attention_tc` (`@torch.library.custom_op` + `@register_fake` + `@register_autograd`), and `strata arena`.
- [x] Live RTX 2070 SUPER silicon proof vs PyTorch 2.6 FP16 SDPA on identical tensors: beats PyTorch on ALL 4 shapes (`B=8,T=256,H=4,D=64`: `0.047 ms` / `0.150 ms` vs `0.080` / `0.294 ms` = `1.71×` / `1.97×`; `B=8,T=512,H=8,D=64`: `1.47×` / `1.66×`; `B=8,T=1024,H=8,D=64`: `2.21×` / `1.65×`; `B=4,T=512,H=8,D=128`: `1.19×` / `1.43×`) with `<= 3e-4` FP64 parity.

### Milestone 28 — Sub-1.58-Bit `BitcosSparse` Tensor Core MoE & Fused SRAM Gated Recurrence
- [x] Tile-blocked `BitcosSparse` (`1.5157 bpw` at 50% sparsity / `1.3156 bpw` at 70% sparsity, strictly `< 1.58 bpw`) + `Jagged` CSR + `mma.sync` MoE (`emit_jagged_bitcos_mma.rs`, `bitcos.rs`) with `popc.b32` warp-scan, zero `div`/`rem`, STE backward `dX` (zero dense HBM), `0` spills across `sm_75`/`sm_80`/`sm_90`, `0.00e0` parity, and `0.643 ms` live on RTX 2070 SUPER (`1.71×` faster & `10.6×–12.2×` smaller weights than PyTorch FP16 MoE).
- [x] Fused SRAM Chunked Gated Linear Recurrence (`emit_gated_recurrence.rs`, `C=32, D=64`, TC `mma.sync` Fwd + exact FP32 Fwd/Bwd, `std/nn.str::gated_recurrence` + `DimExpr` `(X-d)+c` simplification, `strata_torch.gated_recurrence` + live `torch.autograd.gradcheck` passing on CUDA): `517.6×` (`T=512`, `0.172 ms`) and `592.0×` (`T=1024`, `0.301 ms`) TC Fwd speedup and `62.3×–91.5×` Bwd speedup with `33×` less VRAM vs PyTorch 2.6 sequential recurrence.

### Milestone 29 — Closing the cuBLAS Gap (Split-K / Pipelined TC GEMM) & Full-Block Fusion Arena
- [x] `emit_mma_splitk.rs`: Register-overlapped (`sm_75`) & 3-stage `cp.async` (`sm_80`/`sm_90`) Split-K (`1,2,4,8`) `64x64x32` TC GEMM with 8-wide L2 CTA swizzling & fused register epilogues (`0..=3`: raw, bias+SiLU, residual, bias+SiLU+residual), dual-projection Fused `SwiGLU` TC GEMM (zero HBM intermediates, `3.0×` less scratch VRAM), High-AI `128x128x32` TC GEMM (`30.49 TFLOP/s` raw / `28.70 TFLOP/s` fused SiLU on `4096^3`), Tensor Core `grouped_mm_grad_w_tc` MoE `dW` kernel (`0.00e0` parity, `25×` faster MoE backward), and `strata tune --kind splitk` live silicon autotuner (`0` spills across `sm_75`/`sm_80`/`sm_90`).
- [x] Live End-to-End Hybrid Block Arena (`bench/suites/full_block_arena.py`, Fwd+Bwd+real gradients vs PyTorch 2.6 on RTX 2070 SUPER): Skinny `64x4096x1024` Split-K=4 **`1.36×` faster than cuBLAS** (`0.0468 ms` vs `0.0636 ms`); Block 1 (Causal GQA FlashAttn-2 + 16E BitcosSparse `1.37 bpw` MoE) **`1.72×` faster** (`11.43 ms` vs `19.60 ms`, `11.71×` smaller MoE W); Block 2 (Fused SRAM Gated Recurrence + 16E BitcosSparse MoE) **`33.56×` faster** (`21.22 ms` vs `712.04 ms`, `3.09×` less act VRAM); Combined 2-layer hybrid block **`22.41×` faster** (`32.64 ms` vs `731.64 ms`).

### Milestone 30 — Production Drop-In `strata_torch.nn` & Live 100-Step PyTorch Hybrid LM Training Race
- [x] `python/strata_torch/nn.py` & `optim.py`: `StrataTernaryLinear` (BitNet b1.58 absmean scaling, dirty-flag + `weight._version` packed-weight cache with zero repacking across eval/microsteps, `nn.Linear`-compatible `state_dict()`), `StrataJaggedTernaryMoE` (Switch aux load-balancing loss, `TwoBitFast` 2.0 bpw & `BitcosSparse` `1.5125 bpw` `< 1.58`, TC `grouped_mm_grad_w_tc` bwd), `StrataFlashAttention` (GQA + RoPE + M27 TC FlashAttn-2), `StrataGatedRecurrence` (M28 Fused SRAM recurrence), `StrataChunkedCrossEntropy` (online-LSE never materializing `[B*T, V]` logits), `StrataFusedAdamW` (native PTX `strata_py_adamw_step` + auto cache invalidation), `StrataMuon` (5-step Newton-Schulz orthogonalized momentum + PTX AdamW), and `strata_torch.accelerate(model)` drop-in surgery. Live CUDA `torch.autograd.gradcheck` PASSED on `strata::chunked_cross_entropy` (`0.00e0` parity) & `strata::fused_swiglu`.
- [x] Live 100-step `104.12M`-param Hybrid Sparse Ternary MoE + Gated Recurrence + FlashAttn-2 + `V=32,768` Chunked CE LM training race (`bench/train_pytorch_vs_strata.py`) on RTX 2070 SUPER: Strata **`11.56 s` (`8,857 tok/s`), `1,754.5 MiB` peak VRAM (`16.0 MiB` MoE W vs `128.0 MiB` FP16), loss `10.4837 -> 2.0841`** vs Pure PyTorch 2.6 `82.91 s` (`1,235 tok/s`), `2,079.5 MiB` peak VRAM, loss `10.5158 -> 2.4642` (**`7.17×` faster end-to-end training, `325.0 MiB` less peak VRAM, `0.00e0` `state_dict()` round-trip parity, `0` NaNs**).

### Milestone 31 — Headless A100/H100 Linux Cloud Runner, Fixed Local VS Code Extension & Final v6.0 Gate
- [x] Turnkey headless Linux A100 (`sm_80`) / H100 (`sm_90`/`sm_90a`) / B200 (`sm_100a`) cloud execution engine (`tools/headless_cloud.py`): auto-probes GPU/VRAM/Rust/CUDA/PyTorch/Triton, auto-scales Hybrid LM presets (`104M` workstation -> `290M` A100-40GB -> `406M` H100/A100-80GB), builds & packages release wheel, runs live CUBIN + PyTorch Arena suites, writes `bench/results/cloud_results.json` & `bench/CLOUD_ARENA_REPORT.md`; verified locally via `--local-check` & `--dry-run`.
- [x] Fixed self-contained zero-npm-dependency VS Code extension (`editors/vscode-strata/` v0.6.0): executable `out/extension.js` (`node --check` verified) implementing full JSON-RPC 2.0 `Content-Length` stdio client over `strata-lsp` (live diagnostics, hover roofline info, go-to-definition, `strata fmt` formatting, restart command) bundled directly inside `dist/strata-lang-0.6.0.vsix` (`10.6 KiB`).
- [x] Rebuilt & live-verified Strata 6.0 (`v0.6.0`) Windows release artifacts in `dist/` (`strata.exe`, `strata-lsp.exe`, `strata_py.dll`, `pip install` + isolated CUDA-verified `strata_torch-0.6.0-py3-none-win_amd64.whl`, `strata-lang-0.6.0.vsix`) passing 100% green 51-step verification gate.

---

## Strata 7.0 — Silicon-Introspective Superoptimizer & SOTA DINOv3 Vision Engine (Milestones 32–36)

### Milestone 32 — Live Silicon Introspection (`strata-hw-probe`), Evolutionary Superoptimizer & VRAM Planner
- [x] Live NVIDIA Driver API hardware prober (`crates/strata-runtime/src/hw_probe.rs`, `emit_hw_probe.rs`, `strata hw-probe`, `strata_torch.hw_profile()`): probes RTX 2070 SUPER in `11.8 ms` (`40 SMs, 4.00 MiB L2, 64 KiB opt-in SRAM, HBM 377.0 GB/s, L2 1476.0 GB/s, FP32 7.96 TF/s, TC 32.27 TF/s`), caches per GPU UUID in `.strata-cache/hw_profile.json`, and feeds live physical ceilings into `strata-roofline`.
- [x] Wave-quantized evolutionary superoptimizer (`crates/strata-opt/src/superopt.rs`, `emit_superopt_tc.rs`, `superopt_runner.rs`, `strata superopt`, `strata_torch.autotune_for_device()`): evolves all 4 TC tile geometries (`64x64`/`128x64`/`64x128`/`128x128`), Split-K `1..=8`, XOR/Pad SRAM layouts, L2 group swizzling, register-occupancy cliff caps, and persistent CTA waves (`0` spills across `sm_75`/`sm_80`/`sm_90`); beats v6.1 hand-tuned defaults live across Skinny `64x4096x1024` (`81.0 -> 40.6 us`, **`2.00×`**), Square `2048^3` (`789.4 -> 714.7 us`, **`1.10×`**), and ViT MLP/QKV `2560x768x3072` (`573.8 -> 501.7 us`, **`1.14×`**, `wave_eff=1.00`).
- [x] Intelligent VRAM-budget execution planner (`crates/strata-opt/src/vram_planner.rs`, `strata_torch.plan_vram_dinov3()`): automatically fits 258M-param DINOv3 ViT-B/16 + 65k heads + 10 crops/image inside live 8 GiB RTX 2070 SUPER free VRAM (`6,172.6 / 6,336.9 MiB`, `micro_batch=22`, automatic selective checkpointing & `BitcosSparse` teacher fallback under tighter caps).

### Milestone 33 — Zero-HBM GPU Multi-Crop Vision Pipeline & Packed Varlen TC FlashAttention-2 with Fused 2D Axial RoPE
- [x] Single-kernel zero-HBM GPU multi-crop augmentation + 1-sample-per-pixel SRAM-resident TC patchify + iBOT masking (`emit_vision_patchify.rs`, `28 KiB` XOR-swizzled SRAM, hoisted crop steps, zero inner divs for `P=16`) + exact crop-parallel token backward & 1-sample patch extractor (`0` spills across `sm_75`/`sm_80`/`sm_90`, `out=8.44e-4`, live `torch.autograd.gradcheck` PASSED).
- [x] Varlen block-diagonal bidirectional TC FlashAttention-2 (`D_head=64`, zero padding across mixed 224px/96px crops) with fused in-register 2D Axial RoPE (identity on `[CLS]` + registers, `(y, x)` rotation on patches) forward + 5-MMA LSE-recomputed backward with fused inverse 2D Axial RoPE and half `dK`/`dV` stores (`emit_varlen_vit_attn.rs`, `0` spills across `sm_75`/`sm_80`/`sm_90`, `O=1.09e-4 dQ=5.16e-6 dK=8.07e-6 dV=1.39e-4`, live `gradcheck` PASSED).
- [x] Fused ViT block epilogues (`vit_layernorm`, `vit_layerscale_droppath_res` with counter-based Philox-4x32 DropPath, `vit_gelu_bias`, `emit_vit_epilogue.rs`, `0` spills, all 3 `gradcheck`s PASSED) + live RTX 2070 SUPER DINOv3 multi-crop race (`B=16`: 32G 224px + 128L 96px = 11,680 packed tokens, `D=768, H=12`): Patchify **`3.807 ms` (`102.6 MiB`) vs PyTorch `10.246 ms` (`171.7 MiB`) = `2.69×` faster & `1.67×` less VRAM**; Varlen 2D-RoPE Attn **`2.220 ms` (`70.4 MiB`) vs PyTorch `13.423 ms` (`100.8 MiB`) = `6.05×` faster & `1.43×` less VRAM**.

### Milestone 34 — Fused DINOv3 SSL Loss Engine (Chunked 65k DINO/iBOT + Sinkhorn-Knopp + Zero-Mat Tiled TC Gram Anchoring + KoLeo)
- [x] Zero-materialization chunked 65,536-prototype DINO & iBOT loss + 1-pass-per-iter lockstep-free staggered 3-iter Sinkhorn-Knopp (`emit_dinov3_proto_loss.rs`, keeping only `O(N_t + K)` = `264 KiB` scaling state + in-place L2 Jacobian with `x_is_raw=1`, `0` spills across `sm_75`/`sm_80`/`sm_90`, `0.00e0` parity, live CUDA `gradcheck` PASSED): **`46.620 ms` (`149.0 MiB`) vs PyTorch `53.911 ms` (`1,345.5 MiB`) = `1.16×` faster & `9.03×` less VRAM** (`1.20 GiB` saved in 1 head!).
- [x] Zero-materialization High-AI `64×64` 8-warp Tiled TC Gram Anchoring (`emit_gram_anchoring.rs`, `16.0 KiB` XOR-swizzled SRAM, unscaled `E_tile` avoiding FP16 underflow at 512px–1024px, `clamp_pos` support, `0` spills, `8.57e-8` parity, live `gradcheck` PASSED) + Fused Warp-Shuffle KoLeo (`emit_koleo.rs`, `0` spills, `4.47e-8` parity, live `gradcheck` PASSED): **512px Gram (`B=16, N=1024`) `13.555 ms` (`96.1 MiB`) vs PyTorch `19.451 ms` (`384.1 MiB`) = `1.43×` faster & `4.00×` less VRAM**; **224px Gram `1.78×` faster (`2.033 ms` vs `3.613 ms`)**; **KoLeo `4.70×` faster (`0.515 ms` vs `2.425 ms`)**.

### Milestone 35 — Single-Pass Student-AdamW + EMA-Teacher Fusion, Compressed Teachers & Full-Step DINOv3 CUDA Graph
- [x] Single-pass vectorized (`v4.f32`) multi-tensor `AdamW + Cosine WD + Global L2 GradClip + EMA Teacher + FP16 Mirror + ZeroGrad` (`emit_adamw_ema.rs`, `3` launches, `0` host syncs, 32B GPU schedule buffer, `0` spills across `sm_75`/`sm_80`/`sm_90`, `2.98e-8` FP64 parity): **`10.791 ms` vs PyTorch `fused=True` `22.913 ms` = `2.12×` faster on 85.67M-param ViT-B/16 (`175` tensors)** (`err_W=1.19e-7`, `err_EMA=2.38e-7`).
- [x] Compressed Frozen Gram Teacher (`fp16`: `163.4 MiB`, `2.00×`, `cos=1.000000`; `bitcos_ternary`: `16.7 MiB`, `19.52×` vs FP32) + M32 `plan_vram_dinov3()` integration + production drop-in `python/strata_torch/vision.py` (`StrataMultiCropPatchify`, `StrataVarlenRoPEAttention`, `StrataViTBlock`, `StrataDINOv3Backbone`, `StrataDINOHead`, `StrataDINOv3Loss`, `StrataFusedAdamWEMA`, `StrataDINOv3Trainer`).
- [x] Full-step DINOv3 CUDA Graph capture (`capture_step_graph()` / `step_graph()` with zero-sync device `grad_loss_ptr` across all ops) verified live across **50 consecutive steps**: loss `16.1783 -> 13.9688` (`0` NaNs), `max_loss_drift=2.83e-3`, `max_ema_drift=1.09e-3`, **`4.657 ms` vs Eager `32.283 ms` = `6.93×` faster**!

### Milestone 36 — THE DINOv3 BOSS FIGHT: Live Full-Scale Training Race & Dense Representation Proof
- [x] Upgraded `emit_vit_epilogue.rs` with native `f16`/`bf16` I/O (`is_half`), single-read SRAM-cached LayerNorm Fwd + 128-CTA SRAM-accumulated LayerNorm Bwd (`91×` fewer global atomics), and 2D grid-stride LayerScale/Philox DropPath & Bias+GELU (`0` `rem.u32`, `91×` fewer global atomics, `32–34` regs, `0` spills across `sm_75`/`sm_80`/`sm_90`, all 5 M33 CUDA `gradcheck`s PASSING), cutting full ViT-B/16 DINOv3 step latency by **`-64.5 ms`**.
- [x] Live Full-Scale **131.82M ViT-B/16 DINOv3 Boss Fight** (`bench/train_dinov3_vs_pytorch.py`, 12L `D=768 H=12 P=16`, 4 regs, 2D Axial RoPE, `K=65,536` DINO+iBOT+Sinkhorn + KoLeo + Gram Anchoring + EMA, `B=8` = 16G 224px + 64L 96px = 80 crops/step) vs faithful PyTorch 2.6 FP16+SDPA on RTX 2070 SUPER: Strata 7.0 **`260.05 ms/step` (`30.8 img/s`, `308 crops/s`), `5,042.2 MiB` peak VRAM** vs PyTorch 2.6 `411.59 ms/step` (`19.4 img/s`, `194 crops/s`), `5,985.3 MiB` peak VRAM (**`1.58×` faster AND `943.1 MiB` (`1.19×`) lower peak VRAM!**); plus **512px High-Res Gram Anchoring (`B=16, N=1024`) `14.520 ms` (`96.1 MiB`) vs `19.933 ms` (`432.1 MiB`) = `1.37×` faster & `4.50×` less VRAM**.
- [x] Live **400-Step Label-Free DINOv3 SSL Representation Learning Proof** (`examples/train_dinov3_vision.py`, 6-class textured geometric scenes, ZERO labels during training, full-step CUDA Graph + step-200 Gram Teacher refresh): `400` steps in **`5.22 s` (`1,226.9 img/s`, `7,361 crops/s`)**, monotonic loss **`12.6650 -> 9.6194`** (`-24.0%`, DINO `5.55 -> 4.536`, iBOT `5.55 -> 4.835`, KoLeo `~1.5 -> 0.385`, Gram `0.06 -> 0.0263`, `0` NaNs), `[CLS]` effective rank **`3.04 -> 12.28`** (`std=0.0625`, zero collapse), frozen k-NN **`22.9% -> 83.3%` (`+60.4%`)**, frozen linear probe **`28.1% -> 89.6%` (`+61.5%`)**, dense patch localization **`fg=0.756 vs bg=0.030` (margin `+0.726`)**.
- [x] Updated `tools/headless_cloud.py` (Strata 7.0 M32–M36 Rust/Python suites + auto-scaled `ViT-B/16 B=8 -> ViT-B/16 B=32 -> ViT-L/16 B=32` cloud presets) and packaged + live-installed **Strata 7.0 (`v0.7.0`)** release artifacts in `dist/` (`strata.exe`, `strata-lsp.exe`, `strata_py.dll`, `strata_torch-0.7.0-py3-none-win_amd64.whl` bundling `ops_vision.py` & `vision.py`, `strata-lang-0.7.0.vsix`), passing 100% green **61-step** verification gate (`0` warnings, `0` spills across `sm_75`/`sm_80`/`sm_90`/`sm_90a`/`sm_100a`).

---

## Strata 8.0 — Total Roofline Warfare & Universal Super-Compiler (Milestones 37–44)

### Milestone 37 — DINOv3 SSL Loss Roofline Warfare (`65k iBOT/Sinkhorn`, `128×128` TC Gram Anchoring & Single-Launch KoLeo)
- [x] **M37-A (`65,536`-Proto iBOT + 3-Iter Sinkhorn):** `emit_dinov3_proto_tc.rs` + single-pass register-cached `.maxntid 512` `v4.b32` Sinkhorn (`emit_dinov3_proto_loss.rs`, `128` regs, `0` Pass-2 reads, batched `strata_py_sinkhorn_slices`) + `128×128` `2`-CTA/SM additive shifted-LSE (`125` regs, `1.282 ms` = within 4% of cuBLAS!) + `128×128` `2`-CTA/SM fused `bwd_dz_dot_tc_1to1` (`128` regs) + deferred GPU-scaled half->FP32 L2-norm backward (`0` spills across `sm_75`/`sm_80`/`sm_90`): live **`9.58–10.14 ms` (`147.0–147.5 MiB`)** vs PyTorch `51.2–53.5 ms` (`1,345.5 MiB`) = **`5.28–5.34×` faster & `9.12–9.15×` less VRAM** (`2.5×` faster than v7.0 `24.48 ms`, `~88%` of sustained RTX 2070 SUPER TC+HBM roofline; 1-to-1 TC parity `loss=1.13e-4, dX=2.20e-5, dP=1.66e-5`, CUDA `gradcheck` PASSED).
- [x] **M37-B (`128×128` Symmetric TC Gram Anchoring):** `emit_gram_anchoring_128.rs` (`48.0 KiB` XOR SRAM, `2×` fewer FP32 atomics, `0` spills across `sm_75`/`sm_80`/`sm_90`, FP64 parity on `N=37` & `N=137`, live reentrant `gradcheck` PASSED): **512px (`B=16, N=1024, D=768`) `4.129–4.153 ms` (`96.1 MiB`) vs PyTorch `19.229 ms` (`384.1 MiB`) = `4.63–4.65×` faster & `4.00×` less VRAM** (beats `< 5.0 ms` gate!); **1024×1024 (`B=4, N=4096, D=768`) `14.561 ms` (`96.1 MiB`) vs PyTorch `78.793 ms` (`1,536.1 MiB`) = `5.41×` faster & `15.99×` less VRAM** (`loss=1.57e-9, dX=6.50e-10`!); **224px `1.008–1.017 ms` (`3.42×` faster)**.
- [x] **M37-C (Single-FFI-Launch Fused KoLeo):** `emit_koleo.rs` + `strata_py_koleo_fused_fwd_bwd` (`52`/`38`/`38` regs, `0` spills, `4.47e-8` parity, `gradcheck` PASSED): **`0.246–0.273 ms` vs PyTorch `1.43–1.48 ms` = `5.43–5.95×` faster** (beats `>= 5.0×` gate!).


### Milestone 38 — FlashAttention-4 Algorithms (`D=64..128` Universal) & Cross-Op Super-Fused ViT/Transformer Blocks
- [x] **FlashAttention-4 Universal `D = 64, 80, 96, 128` (`emit_varlen_vit_attn.rs`, `emit_flash_attn_tc.rs`, `emit_flash_attn_tc_bwd.rs`):** Bit-exact `vote.sync.any.pred` conditional softmax rescaling, register-resident `Q` (`96` regs, `8.3 KiB` SRAM for `D=64`), LPT descending-crop-length SM tile balancing (`build_varlen_tile_map`), zero-copy packed-QKV stride (`3*H*D` — `varlen_vit_qkv_attention_rope`), SRAM-cached `inv_freq`/`LSE`/`D_row`, fire-and-forget `red.global.add.f32`, and single-pass deferred `dQ` inverse 2D RoPE + cast (`strata_rt_varlen_dq_inv_rope_cast`), verified `0` stack & `0` spills across `sm_75`/`sm_80`/`sm_90`: live **Varlen 2D-RoPE ViT Attention (`11,680` tokens, `H=12, D=64`) Fwd `0.453 ms` vs PyTorch `2.030 ms` = `4.48×` faster (`4×` below `< 1.8 ms` gate!)**, Fwd+Bwd **`2.360 ms` vs `7.439 ms` = `3.15×` faster**, exact parity + live CUDA `gradcheck` PASSED on ALL 4 head dims `D = 64, 80, 96, 128`!
- [x] **Cross-Op Super-Fused ViT/Transformer Blocks (`emit_fused_vit_block.rs`, `emit_vit_fc1_gelu_tc.rs`, `ops_vision.py`, `vision.py`):** Single-pass `256`-thread register-resident fused `Bias+LayerScale+Philox DropPath+Residual+LayerNorm` (`28`/`98` regs, `64 B` bwd SRAM, `5.31e-6` parity, `1.20e-4` DropPath FD `gradcheck`), zero-div 8-wide L2-swizzled `128×128` `2`-CTA/SM TC `FC1+Bias+GELU` (exact `128` regs, `0` stack, `0` spills across `sm_75`/`sm_80`/`sm_90`: **`1.165 ms` eval vs cuBLAS+GELU `1.232 ms` = `1.06×` faster than NVIDIA cuBLAS!**), single-pass `GELU-Bwd + dbias + m1-recompute` & `SwiGLU-Bwd + h-recompute` eliminating `[N, 4D]` activation storage (`-1,658 MiB` at `B=16`): live **12-layer Dense ViT-B/16 (`D=768, H=12, MLP=3072`)** **`2.44×` faster (`B=2`: `40.17 vs 98.09 ms`) / `1.51×` (`B=8`: `134.51 vs 202.52 ms`, `-922.1 MiB`) / `1.50×` (`B=16`: `243.19 vs 363.76 ms`, `-1,657.6 MiB` VRAM)** + full 131.82M DINOv3 peak VRAM cut to **`4,475.2 MiB` (`-1,506.7 MiB` vs PyTorch!)**.

### Milestone 39 — True Native `.str` Tensor-Core Megakernel Compiler & 300-Seed TC Differential Fuzzer (COMPLETE)
- [x] **Automatic Compiler-Synthesized TC Fusion (`crates/strata-opt/src/tc_fusion.rs`, `crates/strata-codegen-ptx/src/emit_compiled_tc.rs`):** Synthesizes zero-spill `64×64×32` (4-warp) and `128×128×32` (8-warp) `ldmatrix.x4` + `mma.sync` PTX with zero-div 8-wide L2 CTA swizzle, `NN`/`NT`/`TN`/`TT` + `t1.58` STE prologues, algebraic `transpose(matmul(A, B)) == matmul(B^T, A^T)` fusion, arbitrary-DAG SRAM-staged 100%-coalesced multi-output epilogues, M32 `evaluate_surrogate` wave-quantized tile selection over live `SiliconSpec`, and 3D-grid batched/Jagged-CSR dense TC GEMM (`emit_mma_splitk.rs`).
- [x] **Automatic `ForLoop`-Boundary Selective Activation Checkpointing & Zero-Copy Direct Output Binding (`strata-autodiff`, `strata-runtime`):** Automatic `ForLoop` region checkpointing (`trace.rs`/`remat.rs`/`vjp.rs`), direct caller `out_ptrs` binding + single-use `Binary(Add)` gradient accumulation spines (`build_out_overrides`), safe in-place dead-input buffer reuse in `FusedElemCluster`/`FusedTcGemmCluster`, deferred `t1.58` eviction, and true compact 2-bit packed `t1.58` 3D MoE storage + fused `unpack_t158_twobit_to_half_t3d` / `f32_to_half_t3d` eliminating all `16 MiB` FP32 expert scratch buffers.
- [x] **Pure `.str` Native Architecture Proofs (`examples/dinov3_block_native.str`, `examples/hybrid_moe_block_native.str`, `bench/suites/race_m39_native_str_blocks.py`, ZERO Rust model bypasses!):**
  - **8-Layer DINOv3 ViT-B/16 Stack (`L=8, T=256, D=768, H=12, MLP=3072`):** `198` synthesized TC clusters, `530` total clusters, `772` remat ops, `1,318` CUDA Graph nodes -> **`24.734 ms`** (`82.7 MiB` total working+grad VRAM) vs PyTorch 2.6 FP16+cuBLAS+SDPA `33.466 ms` (`100.2 MiB`) = **`1.35×` faster & `1.21×` less VRAM** (`loss_err=3.34e-6`, `max_grad_err=9.73e-4`).
  - **Hybrid Sparse Ternary MoE + Recurrence Block (`T=256, D=512, H=1024, E=8`):** `37` synthesized TC clusters + Crown Jewel `jagged_t158_tc` -> **`3.252 ms`** (`91.0 MiB`) vs PyTorch 2.6 FP16 `16.550 ms` (`101.1 MiB`) = **`5.09×` faster & `1.11×` less VRAM** (`rel=4.38e-6`, `max_grad_err=2.74e-3`).
- [x] **300-Seed Adversarial Tensor-Core Differential Fuzzer (`crates/strata-ir/src/fuzz_tc.rs`, `m39_tc_fuzzer.rs`):** **300/300 passed** across 10 stress families (`2,208` synthesized TC clusters, `3,554` remat ops, `90` `sm_75`/`sm_80`/`sm_90` 0-spill ELF64 CUBINs, `20` hardware CUDA Graphs, `worst_fwd_err=1.10e-5`, `worst_bwd_err=1.53e-5`) + live `128×128` aligned & prime (`521×37×1031`, `4.47e-8`) 0-spill CUBIN parity proof.

### Milestone 40 — Zero-Fragmentation Static VRAM Arena, Async PCIe Prefetcher & Lossless Activation Offloading (COMPLETE)
- [x] **Static-Lifetime Single-Slab VRAM Arena (`crates/strata-runtime/src/vram_arena.rs`, `strata-py/src/memory_ffi.rs`, `python/strata_torch/memory.py`):** 4-heuristic 256B-aligned interval-graph best-fit-offset packer with strict non-overlap verifier + zero-copy `__cuda_array_interface__` Python views (`strata_torch.VramArena`). Live 24-layer ViT-L/16 schedule (`120` buffers): `peak=31.00 MiB, slab=31.00 MiB, frag=0.000%, alloc_calls_during_step=0` (beats `< 3%` frag & `0` allocs gate).
- [x] **Double-Buffered Pinned-Host Async PCIe Prefetcher (`crates/strata-runtime/src/async_prefetch.rs`, `strata_torch.AsyncPrefetcher`):** Write-combined `cuMemHostAlloc` pinned buffers + 2 GPU staging slots + `CU_STREAM_NON_BLOCKING` DMA stream + hardware `CudaEvent` handoffs. Live raw `uint8` image & `u32` token shard race: **`100.0%` H2D latency hidden (`exposed=0.00 ms`)** with byte-exact integrity (beats `> 80%` gate).
- [x] **Lossless 1-Layer-Ahead Async PCIe Activation Offloader (`crates/strata-runtime/src/offload.rs`, `strata_torch.AsyncActivationOffloader`):** Integrated with M32 `ModelMemorySpec` planner (`plan_offload_strategy`) to switch automatically to `AsyncPcieOffload` when selective checkpointing exceeds VRAM cap. Live 24-layer Fwd+Bwd proof (Rust + PyTorch): **`out_diff=0.000e0`, `max_dW_diff=0.000e0`, `dx0_diff=0.000e0`** (100% bitwise exact!) cutting activation VRAM `48.0 MiB -> 4.0 MiB` (**`12.0×` savings**).

### Milestone 41 — Multi-Architecture Mastery: ConvNeXt-V2 Vision, Real FP8 (`e4m3`/`e5m2`) & 104M Hybrid LM Turbo (`COMPLETE`)
- [x] **Fused NHWC ConvNeXt-V2 Vision Kernels (`emit_convnext.rs`, `StrataConvNeXtV2Block`, `StrataConvNeXtV2Backbone`):** `4×8` halo-tiled SRAM `7×7` DWConv + 2-CTA/SM register-resident LayerNorm (`23.6 KiB` SRAM, 0 saved DWConv buffer), sliding-register `dW` (`49×` less HBM traffic), fused Bias+Tanh-GELU+GRN with on-the-fly `y_grn` recomputation (0 saved `4C` GRN output). Real `cuLink*` 0-spill CUBINs (`sm_75`/`sm_80`/`sm_90`), live CUDA `gradcheck` PASSED, FP32 block parity `<= 6.44e-6`, Stage-1 live race (`N=16, 56×56, C=128, 3 blocks`): **`20.97 ms` (`387.7 MiB`)** vs PyTorch 2.6 AMP `62.52 ms` (`1,639.7 MiB`) = **`2.98×` faster (`3.27×` vs FP32) & `4.23×` lower activation VRAM**!
- [x] **True Delayed-Scaling FP8 (`fp8_e4m3`/`fp8_e5m2`) Engine (`strata-types/src/fp8.rs`, `emit_fp8.rs`, `PtxTarget::Sm89`):** First-class types across all 11 compiler crates, exact OCP `E4M3FN` & IEEE `E5M2` codecs, `DelayedScalingHistory`, real `sm_89`/`sm_90`/`sm_100a` `mma.sync.aligned.m16n8k32` + fused `amax` verified into **0-spill ELF64 CUBINs** via `cuLink*`, plus live `sm_75` **100% bit-exact** quantize+`amax`+dequant+delayed scale update.
- [x] **104M Hybrid Sparse Ternary MoE + Gated Recurrence LM Turbo Backport:** Single-pass multi-tensor `StrataFusedAdamW` with in-kernel `TwoBitFast` ternary repack (`flags=5`) + student FP16 weight mirror (`flags=3`) + fused Global L2 GradClip + ZeroGrad (`4` launches, `0` syncs, `0` separate repack passes), zero-sync 3D-grid `jagged_t158_moe_bwd_dx`, zero-sync TC `chunked_cross_entropy_tc` (`C=4096`), and PTX `StrataRMSNorm`. Live 100-step race (`bench/train_pytorch_vs_strata.py`): pushed `8,957 tok/s ->` **`21,530 tok/s`** (`4.76 s` vs PyTorch `82.18 s` = **`17.28×` faster**), lower peak VRAM (`1,989.2 MiB` vs `2,115.3 MiB`), final loss **`1.9567`** (vs PyTorch `2.4642`), and bit-exact `state_dict()` round-trip (`diff=0.00e+00`)!

## Milestone 42 — L2-Pinned Persistent Megakernel v2 & Overlapped ZeRO-2 / FSDP2 Distributed Engine (COMPLETE)

- [x] **L2-Cache-Affinity `SchedIR` & Persistent Megakernel v2 (`strata_l2_pinned_megakernel_v2`):** Extended `SchedIR` (`WorkQueueTile` SM affinity, L2 residency groups, acyclic scoreboard dependencies + strict `verify_sched_module` checks) and emitted vectorized `v4.f32` + SRAM-tiled `16×16` MatMul persistent megakernel v2 with private SM-pinned queues and hardware `.gpu` acquire-release scoreboards (`0` spills / `0` stack across `sm_75`, `sm_80`, `sm_89`, `sm_90`, `sm_100a`). Live RTX 2070 SUPER 16-layer Fwd+Bwd+AdamW DAG (`1,920` tasks, 1 host launch vs 48): **`0.149 ms` vs `0.593 ms` (`3.98×` faster)** with `<= 5.04e-6` FP64 parity!
- [x] **Overlapped ZeRO-2 / FSDP2 Distributed Collective Engine & NVLink Roofline:** Added `cuStreamCreateWithPriority` high-priority comm stream (`CudaStream::new_high_priority`), zero-sync double-buffered `Fsdp2Zero2Engine` (`all_gather` prefetch + `reduce_scatter(SUM)` grad drain overlapped with GEMM backward via `CudaEvent`s), `strata roofline --world-size N --nvlink` overlap analysis (`A100`/`H100`/`B200`), and `bench/suites/race_m42_nccl_overlap.py` wired into `tools/headless_cloud.py`. Live 4-rank 6-layer GPU proof: **`1.33×` hardware overlap speedup (`2.887 ms` vs `3.832 ms`)** with **`0.00e0` gradient and weight drift** vs unsharded training (`1.57×` on Python high-priority stream overlap)!

### Milestone 43 — Mega-Scale Boss Fights: ViT-B/16 (`B=8` & `B=16`), 1.0B-Live ViT-L/16 in 8 GiB, 1024px Gram & ConvNeXt-V2-Base (COMPLETE)
- [x] **Vectorized Block-Scaled Q16 Multi-Tensor AdamW+EMA & LIFO 2-Ahead Async Offload:** Implemented `strata_rt_multi_adamw_ema_step_q16` (`v4.f32`/`v2.u32` coalesced 1024-elem block-scaled `i16` `m` + `u16` `sqrt(v)`, `49.9%` optimizer VRAM savings, `err_W=4.74e-6`, `err_EMA=2.98e-7` over 20 steps vs FP64, 0 spills across `sm_75`/`sm_80`/`sm_89`/`sm_90`/`sm_100a`), zero-cast `mirrored_linear`, fast small-`N` 65k DINO path, zero-sync LIFO 2-ahead activation offloader, and pinned-host `cpu_offload` + `teacher_offload` + `gram_offload` engine.
- [x] **Four Mega-Scale Boss Fights Proven Live on 8 GiB RTX 2070 SUPER (`bench/suites/race_m43_boss_fights.py` -> `bench/results/m43_boss_fights.json`):**
  - **Boss Fight A1 (`131.82M ViT-B/16 DINOv3, B=8`, 80 crops):** **`207.15 ms / 2,708.3 MiB`** (`38.62 img/s`, `21.34 TF/s = 66.1%` TC ceiling) vs PyTorch 2.6 `_foreach` **`415.25 ms / 5,961.7 MiB`** = **`2.00×` FASTER & `2.20×` LOWER VRAM (`-3,253 MiB`, `< 2,800 MiB` gate PASSED!)**.
  - **Boss Fight A2 (`B=16`, 160 crops):** Strata 8.0 runs cleanly at **`494.03 ms (323.9 crops/s) / 2,881.4 MiB`** while PyTorch 2.6 **OOMs** on 8 GiB VRAM.
  - **Boss Fight B (`304M` Backbone / `1,003.9M` Live Parameters `24L ViT-L/16 DINOv3`):** Strata 8.0 trains 5 real steps inside **4,194.9 MiB (`4.10 GiB`)** at **`979.8 ms/step`** with monotonically decreasing loss (`23.2520 -> 22.9187`) and crisp finite gradients while PyTorch 2.6 **OOMs**.
  - **Boss Fight C (`1024×1024`, `B=4`, `N=4,096` patches/crop = `16,404` tokens):** Strata 8.0 trains full 12L ViT-B/16 + Zero-Mat 128×128 TC Gram Anchoring inside **2,526.0 MiB** (`1,151.19 ms/step`; standalone 1024px Gram = `15.27 ms` / `+48.1 MiB`) while PyTorch 2.6 **OOMs**.
  - **Boss Fight D (`111.3M ConvNeXt-V2-Base DINOv3`, authentic `2G+8L = 20` crops/step, CUDA Graph):** Strata 8.0 NHWC Fused hits **`104.75 ms / 2,880.1 MiB`** vs PyTorch 2.6 AMP **`240.05 ms / 4,623.5 MiB`** = **`2.29×` FASTER & `1.61×` LOWER VRAM (`-1,743 MiB`)**!

### Milestone 44 — `strata profile`, Strict Time-to-Target-Quality Proof, 8-Category SOTA Cage Match & Strata `v0.8.0` Release (COMPLETE)
- [x] **Built-In Hardware Roofline & Stall Profiler (`strata profile` + `strata_torch.profile()`):** Implemented asynchronous hardware `cuEventElapsedTime` kernel profiling inside `crates/strata-runtime/src/profiler.rs`, `crates/strata-cli/src/profile_cmd.rs`, and `python/strata_torch/profiler.py` — reporting per-kernel live GPU ms, `%` of step, real `cuLink*` CUBIN register count / `0B` spill / exact SM theoretical occupancy, achieved `TFLOP/s` & `GB/s` against live probed ceilings (`32.27 TF/s` TC / `377 GB/s` HBM), and automatic `[STALL <45%]` optimization diagnostics (`crates/strata-cli/tests/m44_profiler_and_release.rs` PASSED).
- [x] **Strict No-Cheat 350-Step Time-to-Target-Quality DINOv3 Proof (`bench/time_to_quality_dinov3.py` -> `bench/results/m44_time_to_quality.json`):** Identical Step-0 weights (`kNN 21.9% vs 21.9%`, `Linear 28.1% vs 28.1%`, `PatchLoc +0.6241 vs +0.6241`, `Loss diff 0.0363`) and identical 350-step batch/crop/aug/mask/schedule stream: Strata 8.0 hits target quality (`kNN>=75%, Linear>=80%, PatchLoc>=+0.65`) in **`0.322 s` (`@step 50`) vs PyTorch `8.527 s` (`@step 100`) = `26.48×` FASTER TIME-TO-QUALITY**, finishes all 350 steps in **`2.030 s` vs `29.416 s` (`14.49×` faster)** with **`1.44×` less VRAM (`166.2` vs `239.9 MiB`)**, matching/beating final quality (`Linear 92.7% vs 92.7%`, `PatchLoc +0.765 vs +0.753`, `EffRank 12.47 vs 12.35`).
- [x] **8-Category No-Strawman SOTA Cage Match & Turnkey Cloud Engine (`bench/sota_cage_match.py`, `tools/headless_cloud.py`):** Verified all 8 categories live against PyTorch 2.6's fastest native vectorized/fused CUDA ops (`1.30×` Skinny Split-K vs cuBLAS, `80.2%` TC ViT MLP / `2.01×` less saved act, `13.40×` Fwd / `7.78×` Fwd+Bwd FA4 `D=64`, `4.96×` & `19.80×` VRAM 65k iBOT, `3.13×/12.65×` 512px & `2.53×/44.61×` 1024px Gram, `1.87×/2.31×` 86M AdamW+EMA vs `_foreach`, `2.82×/4.13×` ConvNeXt-V2 Stage-1, `1.24×/4.89×` Pure `.str` blocks, `17.33×` 104M Hybrid LM) and wired all 35 cloud steps (`M21`–`M44`, `torch.compile`/`triton`/`flash_attn`/`torchrun` detection) into `tools/headless_cloud.py`.
- [x] **Strata `v0.8.0` Private Release Packaging & Full 77-Step Gate (`tools/package_release.py`, `tools/gate.py`):** Packaged and SHA-256-verified `dist/` (`strata.exe`, `strata-lsp.exe`, `strata_py.dll`, `strata_torch-0.8.0-py3-none-win_amd64.whl`, `strata-lang-0.8.0.vsix`), installed `strata-torch-0.8.0` live into `.venv-torch`, updated `bench/ARENA_REPORT.md` with the complete v7.0 -> v8.0 No-Cheat Scoreboard, and passed 77/77 `python tools/gate.py`.
