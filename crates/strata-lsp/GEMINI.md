# `strata-lsp` Local Invariants

- Strictly inherits workspace `unsafe_code = "forbid"` and zero `unwrap()`/`expect()`/`panic!()` in non-test code.
- Pure-Rust JSON-RPC 2.0 server with `Content-Length` framing over stdio; zero external networking/runtime bloat.
- Respects one-way Cargo DAG: depends ONLY on `strata-syntax`, `strata-types`, `strata-ir`, and `strata-roofline` (never `strata-cli` or `strata-runtime`).
- Every diagnostic byte `Span` is converted via `LineIndex` to exact 0-based UTF-16 LSP `Range` coordinates before emitting `textDocument/publishDiagnostics`.
- Hover responses always surface exact inferred types (`Tensor`/`Jagged`/`Tuple`), bitwidth/dtype, memory tier (`HBM`/`SRAM`/`REG`), and static A100 roofline metrics for functions.
