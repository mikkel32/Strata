# Strata

**Strata (`.str`, CLI: `strata`)** is a standalone, pure-Rust, memory-hierarchy-aware, differentiable systems language and direct NVIDIA PTX compiler engineered for next-generation AI training and inference — with **zero C++/LLVM FFI**, **zero runtime autodiff tapes**, **arbitrary-DAG PTX fusion + hardware CUDA Graphs**, **real production BPE/multi-shard pretraining & streaming KV-cache chat (`strata train` / `strata chat`)**, **type-enforced multi-GPU distributed collectives & dynamic NCCL FFI**, **installable zero-copy PyTorch `torch.library.custom_op` wheel (`strata_torch`)**, and **real NVIDIA `ptxas` ELF64 CUBIN verification across `sm_75`, `sm_80`, `sm_90`, Hopper `sm_90a`, and Blackwell `sm_100a`**.

---

## Live Head-to-Head vs PyTorch 2.6 (`cu124`) + NVIDIA cuBLAS (RTX 2070 SUPER, `sm_75`)

Every number below was **measured live on the exact same GPU and tensors** via `cuEventElapsedTime` (median of 20 iterations after 5 warmups, using PyTorch's native FP16 Tensor Cores on `sm_75`). Full details in [`bench/ARENA_REPORT.md`](bench/ARENA_REPORT.md).

| Workload / Benchmark | Strata 5.0 (Live Measured) | PyTorch 2.6 + cuBLAS (Live) | Verified Result |
|---|---:|---:|---|
| **Crown Jewel `Jagged+t1.58+MMA` MoE** (`T=1024,D=1024,H=2048,E=16`, Zipf) | **`0.502 ms`** (`17.12 TFLOP/s`, `28 MiB`) | `2.296 ms` (`3.74 TFLOP/s`) | **Strata `4.57×` faster (`16×` smaller weights)** |
| **FP32 Jagged CSR Top-2 MoE** (`T=1024,D=1024,H=2048,E=16`) | **`2.129 ms`** (`4.03 TFLOP/s`) | `6.341 ms` | **Strata `2.98×` faster** |
| **Decode Ternary `t1.58` Linear** (`16x4096x4096`) | **`0.068 ms`** (`4.38 MiB`) | `0.150 ms` (FP16) / `0.425 ms` (int8) | **Strata `2.21×` faster than cuBLAS, `6.25×` faster than int8, `7.4×` less VRAM** |
| **Dense GEMM+SiLU TC** (`2048^3` / `4096^3`, `128x64x32` autotuned) | **`0.738 ms`** (`23.30 TF/s`) / **`5.695 ms`** (`24.14 TF/s`) | `0.673 ms` / `4.941 ms` | **91.1% / 86.7% of cuBLAS** (pure-Rust PTX!) |
| **FlashAttention-2** (`B=8,T=256,H=4,D=64`, FP32 exact, `0` $T^2$ HBM) | **`0.346 ms`** fwd / **`0.963 ms`** bwd | `0.170 ms` / `0.655 ms` (SDPA) | **`2.11×` faster fwd / `1.31×` faster bwd vs v4.0**; `gradcheck` PASSED |
| **Chunked Linear CE + 167.8M MoE** (`V=32,768, D=2048`) | **`135.7 ms`** (`579 MiB` total MoE+head) | `600.25 MiB` (head alone) | **`3.13×` faster vs v4.0**, fits `167.8M` live params in `0.57 GiB` |
| **1,000-Step Compiled-Graph Drift Proof** (`custom_ssm_gpu.str`, CUDA Graph) | **`0.505 s`** (`505 us/step`, `1` launch/step) | Independent CPU oracle | **`max_loss_drift = 1.49e-8`**, **`max_weight_drift = 3.19e-6`**, **`0` NaNs** |
| **1,000-Step Sparse Ternary MoE LM + Step-500 Resume** | **`15,471 tok/s`**, loss `5.597 -> 2.312` | — | **`0` NaNs**, GPU L2 grad clip (`0.00e0`), seamless `.safetensors` resume |
| **Hopper `sm_90a` & Blackwell `sm_100a` Real `ptxas` CUBINs** | `sm_90a`: `14,048 B` (`58 regs`) / `sm_100a`: `16,032 B` (`24 regs`) | — | **`0` stack, `0` spills** under Driver `610.88` |

---

## Core Capabilities (Strata 5.0)

1. **First-Class Sub-Byte Types (`t1.58`, `u2`, `fp4`, `bf16`, `f32`, `i32`):** Decoupled ternary layouts (`Radix3x5`, `TwoBitFast`, `BitcosSparse`) with zero-div/zero-rem branchless `lop3.b32` + `ldmatrix.x4` + `mma.sync` unpacking (`16×` weight compression).
2. **Type-Enforced Memory Hierarchy (`HBM`, `SRAM`, `TMEM`, `REG`) & `Jagged` MoE:** Compile-time shape algebra, Blackwell `TMEM` `[E0401]`/`[W0305]` gating, and zero-padding CSR sparse MoE routing.
3. **Production Pretraining Engine & Streaming Chat (`strata train` / `strata chat`, M24):** Pure-Rust byte-level BPE tokenizer (`100%` lossless UTF-8), streaming multi-shard `u32`/`u16` binary loader, cosine LR warmup, gradient accumulation, on-GPU warp-shuffle global L2 gradient clipping, full weights + AdamW `(m, v)` + cursor `.safetensors` `--resume`, and streaming KV-cache BPE chat.
4. **Multi-GPU Distributed Collectives & Dynamic NCCL FFI (M25):** First-class `HBM`-enforced `all_reduce`, `reduce_scatter`, `all_gather`, and Expert-Parallel `all_to_all` with exact symbolic VJPs (`1.54e-6` finite-diff err), NVLink roofline modeling (`600`/`900`/`1800` GB/s, `[W0306]`), `SchedIR` overlapped `comm_stream`, and dynamic `nccl.dll`/`libnccl.so.2` FFI + hardware `CudaEvent` compute/comm stream overlap.
5. **Arbitrary-DAG PTX Fusion, Hardware CUDA Graphs, TC Autotuner & PyTorch Bridge (M18–M23, M26):** Zero-spill DAG fusion, 1-call `cuGraphLaunch` replay, `strata tune --kind fp32|tc|t158|jagged_moe` (tuning `64x64x32` vs `128x64x32` TC kernels with live `cuLink*` spill pruning), unaligned prime-shape parity, 224-seed differential compiler fuzzer, and an installable zero-copy `strata_torch` wheel passing live `torch.autograd.gradcheck`.

---

## Quickstart

```bash
# 1. Build & package Strata 5.0 release binaries, strata_torch Python wheel (.whl), and VS Code extension (.vsix)
python tools/package_release.py

# 2. Pretrain a Sparse Ternary MoE LM on live GPU with BPE tokenizer, grad-accum, GPU L2 clip & checkpoint save/resume
strata train --data examples/data/shakespeare_corpus.txt --vocab-size 384 --tokenizer target/bpe.json \
             --layers 2 --dim 128 --heads 4 --experts 4 --seq 32 --batch 4 --grad-accum 2 --grad-clip 1.0 \
             --lr 3e-3 --warmup 5 --steps 60 --save-checkpoint target/moe.safetensors

# 3. Chat live with the trained checkpoint using persistent GPU KV-cache + BPE streaming decode
strata chat target/moe.safetensors --tokenizer target/bpe.json --prompt "ROMEO:\n" --tokens 64 --temperature 0.7

# 4. Run live Tensor Core / t1.58 / Jagged-MoE silicon autotuning (prunes spills via real cuLink*)
strata tune examples/matmul.str --kind tc --dims M=2048,K=2048,N=2048 --iters 20

# 5. Typecheck, differentiate, roofline-analyze & run distributed Expert-Parallel MoE collectives
strata roofline examples/moe_ep_distributed.str --fn ep_moe_distributed_loss --target h100
strata opt examples/moe_ep_distributed.str --sched --target h100
strata run examples/moe_ep_distributed.str --device cuda

# 6. Install the packaged zero-copy PyTorch wheel & verify live torch.autograd.gradcheck
pip install dist/strata_torch-0.5.0-*.whl
python python/strata_torch/test_strata_torch.py

# 7. Run the full 43-step Strata 5.0 verification gate
python tools/gate.py
```

---

## Workspace Architecture (Strict One-Way Cargo DAG)

| Layer | Crate | Responsibility |
|---:|---|---|
| 1 | `crates/strata-syntax` | Lexer, Pratt parser, span-tracked AST, `ariadne` diagnostics, canonical formatter (`strata fmt`), `TMEM` syntax |
| 2 | `crates/strata-types` | Symbolic shape algebra, sub-byte codecs (`t1.58`/`u2`/`fp4`), `HBM`/`SRAM`/`TMEM`/`REG`, `Jagged`, `CollectiveOp` checker |
| 3 | `crates/strata-ir` | Arena-backed SSA `TensorIR`, `TileIR`, `SchedIR` (with `CollectiveAsync`), exhaustive verifiers, 8-family fuzzer |
| 4 | `crates/strata-autodiff` | Pure `TensorIR -> TensorIR` symbolic VJP (including exact collective VJPs) + STE + `vram_cap` rematerialization |
| 5 | `crates/strata-roofline` | Static A100/H100/B200 roofline (`9000 TFLOP/s` FP4, `256 KiB` TMEM, NVLink `600`/`900`/`1800` GB/s, `[E0401]`/`[W0305]`/`[W0306]`) |
| 6 | `crates/strata-opt` | Bit-unpack sinking, arbitrary-DAG GPU fusion planner, TC/`t1.58`/MoE autotune space, `TileIR`/`SchedIR` lowering |
| 7 | `crates/strata-codegen-cpu` | Deterministic CPU golden oracle (`f32`/`bf16`/`f64` oracle + SPMD collectives + `TileIR` interpreter) |
| 8 | `crates/strata-codegen-ptx` | Pure-Rust PTX 8.0–8.7 backend (`sm_75`–`sm_100a`, `64x64x32` & `128x64x32` `mma.sync`, Hopper `wgmma`+TMA, Blackwell `tcgen05`+`TMEM`+`mxf4`, `64x64x16` `gemm_ext`, `Br=16` FlashAttn-2, GPU L2 clip, strict PTX verifier) |
| 9 | `crates/strata-runtime` | Dynamic `nvcuda`/`libcuda` + `nccl` FFI, `cuLink*` CUBIN verifier, fused+CUDA-Graph executor, TC/`t1.58`/MoE autotuner, BPE tokenizer, streaming shards, `pretrain`, `MultiRankGpuGroup`, `GpuKvCacheSampler`, `.safetensors` |
| 10 | `crates/strata-py` | Zero-copy C-ABI shared library (`cdylib`) powering installable `strata_torch` wheel (`torch.library.custom_op`) |
| 11 | `crates/strata-cli` | `strata check \| fmt \| ir \| grad \| roofline \| opt \| emit-ptx \| run \| train \| chat \| sample \| tune \| bench` |
| 12 | `crates/strata-lsp` | Zero-dependency JSON-RPC 2.0 LSP server (`diagnostics`, `hover`, `definition`) + packaged VS Code `.vsix` |

All compiler, CLI, and LSP crates enforce `#![forbid(unsafe_code)]`, zero `todo!()`/`unimplemented!()`, and zero `unwrap()`/`expect()`/`panic!()` in library production code (audited CUDA/NCCL/C-ABI FFI is isolated strictly to `crates/strata-runtime` and `crates/strata-py`).
