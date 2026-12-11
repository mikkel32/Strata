# Contributing to Strata

Thank you for your interest in contributing to **Strata**! Strata is a pure-Rust, memory-hierarchy-aware, differentiable systems language and direct NVIDIA PTX compiler. Because every layer feeds strict invariants into the next, we uphold tight compiler engineering standards across all pull requests.

## Architectural Rules

### Strict One-Way Cargo Dependency DAG
Lower layers must **never** import higher layers or CUDA FFI:

```text
strata-syntax -> strata-types -> strata-ir -> { strata-autodiff, strata-roofline, strata-opt, strata-invent, strata-codegen-cpu, strata-codegen-metal, strata-codegen-spirv, strata-codegen-ptx } -> strata-runtime -> { strata-py, strata-serve, strata-cli }
```

`strata-lsp` depends only on compiler analysis crates and never invokes CUDA.

### Hard Engineering Invariants
1. **Zero `unsafe` in Compiler, CLI & LSP Crates:** Workspace lint `unsafe_code = "forbid"` applies to all crates except the audited FFI boundaries in `crates/strata-runtime` (dynamic CUDA/NCCL driver loader) and `crates/strata-py` (C-ABI `cdylib`).
2. **Zero Stubs:** `todo!()`, `unimplemented!()`, and empty no-op passes are forbidden (`clippy::todo = "deny"`, `clippy::unimplemented = "deny"`, plus static gate scan).
3. **No Panics or Unwraps in Library Production Code:** `unwrap()`, `expect()`, and `panic!()` are denied in library production code (`#[cfg(test)]` only). Propagate typed errors carrying source `Span`s.
4. **Mandatory IR & PTX Verification:** Every IR builder and transformation pass must invoke `strata_ir::verify` before returning. Every PTX emitter must pass `strata_codegen_ptx::verify_ptx` (and real NVIDIA `cuLink*` ELF64 CUBIN compilation with `0` stack / `0` local-memory spills when GPU hardware is present).
5. **Exhaustive Matching:** Avoid catch-all `_ =>` arms on IR opcodes, scalar/sub-byte types, and memory tiers so Rust flags unhandled cases at compile time.
6. **Measured Benchmarks Only:** Never estimate or extrapolate speedups. Benchmark numbers reported in docs or PRs must be measured live via `cuEventElapsedTime` (`strata bench` / `bench/`).

## Verification Workflow

### On Any Host (CPU-Only)
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --exclude strata-cli
cargo test -p strata-cli --lib --test suite --test m5_stdlib_sched --test m6_fmt_bench --test m7_tiny_lm
```

### On an NVIDIA CUDA Host (Full 189-Step Silicon Gate + Hostile Red-Team Audit)
```bash
python tools/gate.py
python tools/audit_v3_redteam.py
```

`tools/gate.py` checks zero stubs, formatting, strict Clippy (`-D warnings`), the full 16-crate workspace test suite, live CUDA parity and numerical tolerances (`f32 <= 1e-5`, `bf16 <= 1e-2`, autodiff central finite-difference relative error `<= 1e-4`), real NVIDIA `ptxas` ELF64 CUBIN compilation across all 8 architectures (`sm_75`, `sm_80`, `sm_89`, `sm_90`, `sm_90a`, `sm_100a`, `sm_120`, `sm_120a` — **64/64** zero-spill `Strata-3` CUBINs), Apple Metal 4 MSL & Binary Vulkan SPIR-V 1.6 verifiers, `strata invent` / `strata invent --mode joint-v2` autonomous co-discovery, Continuous Latent Thought (M97), Dynamic Entropy Byte-Patching (M98), Parallel `Strata-DiffEdit` (M99), `strata dream` verifier-guided RLVR sleep (M100), Elastic `STENGM02` Neurogenesis (M101), JEPA `< 30 us` Value Head / `L-MCTS` & 4-Modality Living Spine (M102), Sub-1-Bit LUT-VQ & Procedural Weights, SRAM Living Weights & Bilevel AD, `GENESIS-1`/`2.5`/`3-350M` & `Strata-3` dual-timescale `STGP0002` + 10-domain zero-forgetting `strata consolidate` sleep distillation + local Living Desktop Suite (`strata-serve`, `strata watch`, VS Code `v3.0.0`) + 4-Backend Export, `strata evolve`, `strata doctor`, oversized `torch.compile(backend="strata")`, `strata_torch` PyTorch `torch.autograd.gradcheck`, 300-seed TC differential fuzzing, Universal & Project SINGULARITY S1–S5 Crucibles (`global_aliased_bytes == 0 B`), real HF/GGUF `v101_reality_contact` & M67–M107 proofs, `strata-serve` E2E & living-session serving tests, Python AST checks, VS Code extension integrity, and unified Windows + Linux `3.0.0` wheel & VSIX release packaging.

### Building Release Artifacts
```bash
python tools/package_release.py
```
This stages `strata`, `strata-lsp`, `strata-serve`, `strata_py` (`dll`/`so`/`dylib`), the PEP 427 `strata_torch` wheel (`.whl`), the self-contained VS Code extension (`.vsix`), and `SHA256SUMS.txt` inside `dist/`.

## Documentation & Spec Updates
- Update [`SPEC.md`](SPEC.md) whenever surface grammar, type rules, memory-tier rules, IR invariants, or PTX semantics change.
- Update [`ROADMAP.md`](ROADMAP.md) when completing milestones.
- Format all `.str` files canonically with `strata fmt --write <file.str>`.

## Licensing
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in Strata is dual-licensed under **MIT OR Apache-2.0** (see [`LICENSE-MIT`](LICENSE-MIT) and [`LICENSE-APACHE`](LICENSE-APACHE)), without additional terms or conditions.
