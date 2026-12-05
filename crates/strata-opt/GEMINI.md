# `strata-opt` Local Invariants

- **Mandatory IR Verification:** Every pass (`sink_bit_unpack`, `eliminate_redundant_moves`, `cse`, `dce`, `optimize_module`) calls `strata_ir::verify(&module)` before returning. `lower_to_tile_ir` calls `strata_ir::verify_tile_module` before returning.
- **Bit-Unpack Sinking Guarantee:** Packed `t1.58` weights must stay packed across `HBM -> SRAM` and unpack strictly inside `REG`.
- **Semantic Preservation:** Every optimization and `TileIR` lowering pass must preserve numerical parity against `strata-codegen-cpu` (`f32 <= 1e-5`, `bf16 <= 1e-2`).
- **One-Way DAG:** `strata-opt` depends only on `strata-syntax`, `strata-types`, `strata-ir`, and `strata-roofline` (`strata-codegen-cpu` is in `[dev-dependencies]` only).
