## Summary
Briefly describe what changed and why.

## Crates / Areas Affected
- [ ] `strata-syntax` / `strata-types` / `strata-ir`
- [ ] `strata-autodiff` / `strata-roofline` / `strata-opt`
- [ ] `strata-codegen-cpu` / `strata-codegen-ptx`
- [ ] `strata-runtime` / `strata-py` / `python/strata_torch`
- [ ] `strata-cli` / `strata-lsp` / `editors/vscode-strata`
- [ ] Docs / Benchmarks / CI

## Verification Checklist
- [ ] Zero `todo!()`, `unimplemented!()`, or library `unwrap()`/`expect()`/`panic!()` added
- [ ] `#![forbid(unsafe_code)]` preserved across all compiler/CLI/LSP crates
- [ ] Every IR builder/pass verified via `strata_ir::verify`; PTX verified via `verify_ptx` (and `cuLink*` zero-spill CUBIN if GPU-enabled)
- [ ] `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings` pass
- [ ] Tests pass (`python tools/gate.py` on CUDA hosts or CPU test suite on CPU-only hosts)
- [ ] `SPEC.md` / `ROADMAP.md` updated if grammar, types, IR, or PTX contracts changed
