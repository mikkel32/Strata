# Strata 2.0 — Real LLM-Scale GPU Arena Report

Every number below is **measured live on real GPU hardware** via CUDA hardware events
(`cuEventElapsedTime`, median of 20 iterations after 5 warmups). Zero estimates or extrapolations.

## Hardware & Environment

- **GPU:** `GPU 0: NVIDIA GeForce RTX 2070 SUPER (sm_75, 40 SMs, 8.00 GiB VRAM)`
- **Silicon Reference Peaks:** FP32 `9.06` TFLOP/s | Tensor Core `36.2` TFLOP/s | Memory BW `448` GB/s
- **PyTorch/Triton Baselines:** `skipped (PyTorch not installed locally; run bench/run_on_gpu.py on A100/H100 with torch+triton)`

## Live Measured Results (Suites A–D)

| Suite | Kernel | Shape | Latency (ms) | TFLOP/s | Achieved BW (GB/s) | Roofline % | Peak VRAM (MiB) | PyTorch Baseline |
|---|---|---|---:|---:|---:|---:|---:|---|
| Suite A | Dense GEMM+SiLU (FP32 128x128) | `2048x2048x2048` | 2.795 | 6.15 | 18.0 | 67.9% (Compute) | 48.00 | skipped (no torch) |
| Suite A | Dense GEMM+SiLU (TensorCore ldmatrix+mma) | `2048x2048x2048` | 0.794 | 21.65 | 42.2 | 59.8% (Compute) | 32.00 | skipped (no torch) |
| Suite A | Dense GEMM+SiLU (TensorCore ldmatrix+mma) | `4096x4096x4096` | 5.851 | 23.50 | 22.9 | 64.9% (Compute) | 128.00 | skipped (no torch) |
| Suite B | Ternary t1.58 TwoBitFast TC | `16x4096x4096` | 0.072 | 7.49 | 64.0 | 20.7% (Compute) | 4.38 | skipped (no torch) |
| Suite B | Dense FP16/BF16 TensorCore (ref) | `16x4096x4096` | 0.102 | 5.26 | 332.8 | 74.3% (BW) | 32.38 | skipped (no torch) |
| Suite B | Ternary t1.58 TwoBitFast TC | `64x4096x4096` | 0.134 | 16.02 | 43.0 | 44.3% (Compute) | 5.50 | skipped (no torch) |
| Suite B | Dense FP16/BF16 TensorCore (ref) | `64x4096x4096` | 0.110 | 19.47 | 318.6 | 71.1% (BW) | 33.50 | skipped (no torch) |
| Suite B | Ternary t1.58 TwoBitFast TC | `512x4096x4096` | 0.862 | 19.93 | 19.5 | 55.0% (Compute) | 16.00 | skipped (no torch) |
| Suite B | Dense FP16/BF16 TensorCore (ref) | `512x4096x4096` | 0.689 | 24.93 | 66.9 | 68.9% (Compute) | 44.00 | skipped (no torch) |
| Suite C | Jagged CSR Top-2 MoE (tile=64x64, Zipf) | `T=1024,D=1024,H=2048,E=16` | 2.138 | 4.02 | 70.6 | 44.4% (Compute) | 152.00 | skipped (no torch) |
| Suite D | Persistent @step Megakernel (0 host sync) | `params=4194304 (40 CTAs)` | 0.736 | 0.08 | 159.6 | 35.6% (BW) | 64.00 | skipped (no torch) |
| Suite D | 4L D=256 E=8 Top-2 t1.58 MoE Full Step | `B=8,T=64 (9496 tok/s)` | 53.918 | 0.15 | 2.2 | 0.5% (BW) | 440.04 | skipped (no torch) |

## Milestone 11 Live Optimization Loop — Before vs. After

Profiling Round 1 of the Arena on the RTX 2070 SUPER identified **Suite C (`Jagged CSR Top-2 MoE`)**
as the #1 slowest kernel (`9.157 ms`, `0.94 TFLOP/s`,
only `10.4%` of FP32 roofline) due to v1.0 scalar `16x16` PTX tiling.

Upgrading `crates/strata-codegen-ptx/src/emit_special.rs` (`emit_jagged_moe_entry`) to
**M11 HPC 64x64x16 tile (4x4 reg micro-tile, 128-bit v4 I/O, double-buffered 16KB SRAM, 1 bar.sync/tile)** while preserving `<= 1e-5` CPU oracle parity (including empty experts)
delivered the following measured live speedup:

| Stage | Implementation | Latency (ms) | TFLOP/s | FP32 Roofline % | Speedup |
|---|---|---:|---:|---:|---:|
| **Before (Round 1)** | v1.0 scalar 16x16 tile (1 elem/thread, 2 bar.sync/tile, inner-loop ALU) | 9.157 | 0.94 | 10.4% | 1.00x |
| **After (Round 2)** | M11 HPC 64x64x16 tile (4x4 reg micro-tile, 128-bit v4 I/O, double-buffered 16KB SRAM, 1 bar.sync/tile) | **2.138** | **4.02** | **44.4%** | **4.28x** |

## Evolution from Strata v1.0 to Strata 2.0 (Measured on RTX 2070 SUPER)

| Benchmark | Strata v1.0 (`b99115e`) | Strata 2.0 (Live Measured) | Measured Speedup |
|---|---:|---:|---:|
| Dense GEMM + SiLU (`512^3`) | `302.02 us` (0.89 TFLOP/s) | `24.54 us` (10.94 TFLOP/s TC) | **12.31x** |
| Ternary `t1.58` Linear (`512^3`) | `954.40 us` (3.16x slower than dense) | `35.42 us` (7.58 TFLOP/s `TwoBitFast` TC) | **26.94x** |
| Memory-Bound `t1.58` vs Dense TC (`16x4096x4096`) | N/A | `71.7 us` (`4.38 MiB`) vs Dense TC `102.0 us` (`32.38 MiB`) | **1.42x faster, 7.4x less VRAM** |
| Jagged CSR Top-2 MoE (`T=1024,D=1024,H=2048,E=16`) | `9.157 ms` (`0.94 TFLOP/s`) | `2.138 ms` (`4.02 TFLOP/s`) | **4.28x** |
