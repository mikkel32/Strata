# `strata-codegen-ptx` Local Invariants

## Pure-Rust Direct PTX Emission (`unsafe_code = "forbid"`)
- Zero LLVM/C++ FFI; emits spec-compliant NVIDIA PTX 8.0+ ISA text directly from verified `TileIR` and `TensorIR`.
- Supports `sm_80` (A100, `.version 8.0`, async `cp.async.ca.shared.global`), `sm_90` (H100, `.version 8.3`, async `cp.async.ca.shared.global` + Hopper fences), and `sm_75` (Turing fallback using synchronous `ld.global` + `st.shared` for local GPU JIT parity).
- Every public emission entry point MUST call `verify_ptx(&ptx, target)` before returning `Ok(...)`.

## In-Tree PTX Verifier (`verify.rs`)
- Validates `.version`, `.target`, `.address_size 64`, balanced `{}` blocks, declared `.reg` banks, def-before-use virtual register discipline, non-predicated `bar.sync 0` barrier safety, `cp.async.commit_group` + `cp.async.wait_group` + `bar.sync` sequencing before `ld.shared`, target ISA legality, and shared memory capacity bounds against the target SM profile.
