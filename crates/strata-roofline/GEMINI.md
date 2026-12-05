# `strata-roofline` Local Invariants

- **Pure Static Hardware Model:** Operates purely on verified `TensorIR` and `TileIR` with zero CUDA driver dependencies.
- **Exact Spec Hardware Parameters:** A100 (80GB SXM4), H100 (80GB SXM5), and B200 (SXM6) peak TFLOPS, HBM bandwidth, SRAM per SM, and register file sizes are anchored to official NVIDIA architecture specifications.
- **Zero Fabrication:** Roofline metrics are explicitly analytical static bounds (FLOP/byte, ridge points, memory vs. compute bottleneck), never presented as measured wall-clock GPU benchmarks.
- **Crisp Diagnostics:** Every optimization warning carries exact source `Span`s and concrete fusion, tiling, or bit-unpack sinking hints.
