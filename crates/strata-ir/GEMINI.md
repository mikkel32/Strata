# `strata-ir` Local Invariants

- **Mandatory Verification:** `ModuleBuilder::finish()` and every IR lowering or transformation pass MUST invoke `strata_ir::verify(&module)` before returning `Ok(module)`.
- **Typed Arena IDs:** Never substitute raw `usize` indices for `FuncId`, `BlockId`, `ValueId`, `InstId`, or `TypeId`.
- **Exhaustive Matching:** Every `match` on `Op`, `BinaryOp`, `UnaryOp`, `ConstTensorData`, `DType`, or `MemoryTier` MUST remain exhaustive (no `_ =>` wildcard arms).
- **SSA Dominance:** Every `ValueId` defined in a block or nested `LoopBody` must be defined strictly before use; loop-carried parameters (`ValueOrigin::LoopParam`) may only be read inside their owning `LoopBody`.
- **No Unwraps:** Production code in `src/` forbids `unwrap()`, `expect()`, `panic!()`, `todo!()`, and `unimplemented!()`.
