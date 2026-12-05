# `strata-runtime` Local Invariants

## Isolated Dynamic CUDA FFI
- `strata-runtime` is the **sole** crate in the Strata workspace permitted to use `unsafe`, strictly isolated to dynamic loading and CUDA Driver API calls inside `src/ffi.rs` (`#![deny(unsafe_op_in_unsafe_fn)]`).
- All compiler crates (`strata-syntax`, `strata-types`, `strata-ir`, `strata-autodiff`, `strata-roofline`, `strata-opt`, `strata-codegen-cpu`, `strata-codegen-ptx`, `strata-cli`) remain strictly `unsafe_code = "forbid"`.
- Zero compile-time link dependency on `cuda.lib` / `libcuda.so`: loads `nvcuda.dll` (Windows) or `libcuda.so.1` / `libcuda.so` (Linux) dynamically at runtime and degrades gracefully on CPU-only machines.
- Always resolve 64-bit `_v2` CUDA Driver API entry points (`cuCtxCreate_v2`, `cuMemAlloc_v2`, `cuMemcpyHtoD_v2`, `cuMemcpyDtoH_v2`, `cuMemFree_v2`, `cuDeviceTotalMem_v2`, `cuEventDestroy_v2`).
- Every allocated device buffer is tracked in `CudaSession` for exact `current_vram_bytes` and `peak_vram_bytes` reporting and freed automatically on `Drop`.
