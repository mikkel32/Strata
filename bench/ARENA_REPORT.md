# Strata 3.0 — Real LLM-Scale GPU Arena Report

Every number below is **measured live on real GPU hardware** via CUDA hardware events
(`cuEventElapsedTime`, median of 20 iterations after 5 warmups). Zero estimates or extrapolations.

## Hardware & Environment

- **GPU:** `GPU 0: NVIDIA GeForce RTX 2070 SUPER (sm_75, 40 SMs, 8.00 GiB VRAM)`
- **Silicon Reference Peaks:** FP32 `9.06` TFLOP/s | Tensor Core `36.2` TFLOP/s | Memory BW `448` GB/s
- **Real NVIDIA `ptxas` CUBIN Cross-Target Check:** `sm_75`, `sm_80` (Ampere `bf16` + `cp.async`), and `sm_90` (Hopper) compiled via `cuLink*` into genuine ELF64 CUBINs with `0` stack & `0` local-memory spills.
- **PyTorch/Triton Baselines:** `skipped (PyTorch not installed locally; run bench/run_on_gpu.py on A100/H100 with torch+triton)`

## Live Measured Results (Suites A–E)

| Suite | Kernel | Shape | Latency (ms) | TFLOP/s | Achieved BW (GB/s) | Roofline % | Peak VRAM (MiB) | PyTorch Baseline |
|---|---|---|---:|---:|---:|---:|---:|---|
| Suite A | Dense GEMM+SiLU (FP32 128x128) | `2048x2048x2048` | 2.769 | 6.21 | 18.2 | 68.5% (Compute) | 48.00 | skipped (no torch) |
| Suite A | Dense GEMM+SiLU (TensorCore ldmatrix+mma) | `2048x2048x2048` | 0.795 | 21.64 | 42.2 | 59.8% (Compute) | 32.00 | skipped (no torch) |
| Suite A | Dense GEMM+SiLU (TensorCore ldmatrix+mma) | `4096x4096x4096` | 6.179 | 22.25 | 21.7 | 61.5% (Compute) | 128.00 | skipped (no torch) |
| Suite B | Ternary t1.58 TwoBitFast TC | `16x4096x4096` | 0.071 | 7.54 | 64.4 | 20.8% (Compute) | 4.38 | skipped (no torch) |
| Suite B | Dense FP16/BF16 TensorCore (ref) | `16x4096x4096` | 0.102 | 5.25 | 331.6 | 74.0% (BW) | 32.38 | skipped (no torch) |
| Suite B | Ternary t1.58 TwoBitFast TC | `64x4096x4096` | 0.135 | 15.94 | 42.8 | 44.0% (Compute) | 5.50 | skipped (no torch) |
| Suite B | Dense FP16/BF16 TensorCore (ref) | `64x4096x4096` | 0.111 | 19.42 | 317.6 | 70.9% (BW) | 33.50 | skipped (no torch) |
| Suite B | Ternary t1.58 TwoBitFast TC | `512x4096x4096` | 0.863 | 19.90 | 19.4 | 55.0% (Compute) | 16.00 | skipped (no torch) |
| Suite B | Dense FP16/BF16 TensorCore (ref) | `512x4096x4096` | 0.699 | 24.58 | 66.0 | 67.9% (Compute) | 44.00 | skipped (no torch) |
| Suite C | Jagged CSR Top-2 MoE FP32 (tile=64x64, Zipf) | `T=1024,D=1024,H=2048,E=16` | 2.109 | 4.07 | 71.6 | 45.0% (Compute) | 152.00 | skipped (no torch) |
| Suite C | Crown Jewel Jagged+t1.58+MMA TC (Zipf) | `T=1024,D=1024,H=2048,E=16` | 0.494 | 17.40 | 58.4 | 48.1% (Compute) | 28.00 | skipped (no torch) |
| Suite D | Persistent @step Megakernel (0 host sync) | `params=4194304 (40 CTAs)` | 0.754 | 0.08 | 155.8 | 34.8% (BW) | 64.00 | skipped (no torch) |
| Suite D | 4L D=256 E=8 Top-2 t1.58 MoE Full Step | `B=8,T=64 (10548 tok/s)` | 48.539 | 0.17 | 2.5 | 0.6% (BW) | 452.07 | skipped (no torch) |
| Suite E | FlashAttention-2 Fwd (SRAM Br=4 Bc=16, 0 T^2 HBM) | `B=8,T=256,H=4,D=64` | 0.725 | 0.37 | 11.6 | 4.1% (Compute) | 8.03 | skipped (no torch) |
| Suite E | FlashAttention-2 Bwd (LSE Recompute, 0 T^2 HBM) | `B=8,T=256,H=4,D=64` | 1.251 | 0.54 | 13.4 | 5.9% (Compute) | 16.03 | skipped (no torch) |
| Suite E | KV-Cache M=1 t1.58 TwoBitFast Decode | `4L D=256 E=8 (192.7 tok/s)` | 5.188 | 0.00 | 0.9 | 0.2% (BW) | 452.07 | skipped (no torch) |

## Sparse MoE Evolution — v1.0 Scalar -> v2.0 FP32 -> v3.0 Crown Jewel (`Jagged + t1.58 + MMA`)

| Stage | Implementation | Latency (ms) | TFLOP/s | Weight VRAM | Speedup vs v1.0 |
|---|---|---:|---:|---:|---:|
| **v1.0 (Baseline)** | v1.0 scalar 16x16 tile (1 elem/thread, 2 bar.sync/tile, inner-loop ALU) | 9.157 | 0.94 | 128.00 MiB (FP32) | 1.00x |
| **v2.0 (M11 FP32)** | M11 HPC 64x64x16 tile (4x4 reg micro-tile, 128-bit v4 I/O, double-buffered 16KB SRAM, 1 bar.sync/tile) | 2.109 | 4.07 | 128.00 MiB (FP32) | 4.34x |
| **v3.0 (M14 Crown Jewel)** | Fused CSR Jagged + `t1.58 TwoBitFast` `lop3.b32` + `ldmatrix.x4` + `mma.sync` (`0` div/rem, `0` spills) | **0.494** | **17.40** | **8.00 MiB (`16x` smaller!)** | **18.55x** |

## Evolution from Strata v1.0 to Strata 3.0 (Measured on RTX 2070 SUPER)

| Benchmark | Strata v1.0 (`b99115e`) | Strata 3.0 (Live Measured) | Measured Speedup |
|---|---:|---:|---:|
| Dense GEMM + SiLU (`512^3`) | `302.02 us` (0.89 TFLOP/s) | `24.54 us` (10.94 TFLOP/s TC) | **12.31x** |
| Ternary `t1.58` Linear (`512^3`) | `954.40 us` (3.16x slower than dense) | `35.42 us` (7.58 TFLOP/s `TwoBitFast` TC) | **26.94x** |
| Memory-Bound `t1.58` vs Dense TC (`16x4096x4096`) | N/A | `71.2 us` (`4.38 MiB`) vs Dense TC `102.4 us` (`32.38 MiB`) | **1.44x faster, 7.4x less VRAM** |
| Crown Jewel Jagged+t1.58+MMA MoE (`T=1024,D=1024,H=2048,E=16`) | `9.157 ms` (`0.94 TFLOP/s`, 128 MiB W) | **`0.494 ms`** (`17.40 TFLOP/s`, 8 MiB W) | **18.55x (`16x` less weight VRAM)** |
