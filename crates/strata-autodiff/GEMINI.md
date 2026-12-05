# `strata-autodiff` Local Invariants

- **Pure IR-to-IR Pass:** Reverse-mode autodiff operates strictly `TensorIR -> TensorIR` with zero runtime tape.
- **One-Way DAG:** `strata-autodiff` depends only on `strata-syntax`, `strata-types`, and `strata-ir` (`strata-codegen-cpu` is permitted solely in `[dev-dependencies]` for finite-difference verification).
- **Mandatory IR Verification:** `differentiate()` MUST verify both the input module and the emitted value-and-grad module via `strata_ir::verify`.
- **Exhaustive VJP Rules:** Every `TensorIR` opcode (`Op`, `BinaryOp`, `UnaryOp`, `ReduceKind`) is exhaustively matched; adding a new op without a VJP rule fails compilation.
- **Numerical Parity:** All differentiable ops must pass central finite-difference gradient verification in `f32` with relative error `<= 1e-4`.
