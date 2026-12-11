# Security Policy

## Supported Versions

Security fixes are applied to the latest commit on `main` and the latest tagged release (`3.0.x`).

## Safety Boundary

All **14** compiler front-end, type-checker, IR, autodiff, roofline, optimizer, autonomous discovery (`strata-invent`), CPU/Metal 4/SPIR-V 1.6/PTX codegen, CLI, LSP, and HTTP serving (`strata-serve`) crates enforce `#![forbid(unsafe_code)]`.

Audited `unsafe` FFI is isolated strictly to two runtime integration crates:
- `crates/strata-runtime` — dynamic NVIDIA CUDA driver (`nvcuda.dll` / `libcuda.so.1`) and NCCL (`nccl.dll` / `libnccl.so.2`) symbol loading, device memory allocations, and kernel launches.
- `crates/strata-py` — C-ABI `cdylib` entrypoint wrappers for zero-copy `CUdeviceptr` / `CUstream` interoperability with Python and PyTorch.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected security vulnerabilities (such as out-of-bounds GPU/host memory access in FFI wrappers, `.safetensors` parser crashes on untrusted inputs, or PTX verifier bypasses).

Instead, report vulnerabilities privately through GitHub Security Advisories:
- https://github.com/mikkel32/Strata/security/advisories/new

Include:
1. A clear description of the issue and affected crate/file.
2. Minimal reproduction steps (`.str` file, `.safetensors` input, or Python reproducer).
3. Your OS, Rust toolchain version, and (if GPU-related) NVIDIA GPU architecture & driver version.

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
