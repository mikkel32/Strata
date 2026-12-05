# `strata-types` Local Invariants

## Sub-Byte Packing & Layouts (`subbyte.rs`)
- Logical `t1.58` ternary semantics (`{-1, 0, +1}`) are decoupled from physical layouts (`TernaryLayout`):
  - `Radix3x5`: 5 trits/byte base-3 encoding (`ceil(N/5)` bytes, ~1.60 bpw, bytes strictly `0..=242`).
  - `TwoBitFast`: 4 trits/byte shift/mask (`00=0, 01=+1, 11=-1`, 2.00 bpw, minimal register ALU unpack latency).
  - `BitcosSparse`: nonzero bitmap + sign bits (`ceil(N/8) + ceil(nnz/8)` bytes; beats 1.58 bpw whenever zero sparsity exceeds 37.5%).
- `u2` stores 4 unsigned 2-bit integers (`0..=3`) per byte (`ceil(N/4)` bytes).
- `fp4` (OCP MXFP4 E2M1) stores 2 nibbles per byte (`ceil(N/2)`) plus 1 FP32 scale per 16-element block.
- All sub-byte types are non-compute-capable (`!is_compute_capable()`): direct arithmetic/matmul MUST be rejected (`E0204`) until unpacked in `REG` via `unpack<f32|bf16>`.

## Zero-Padding `Jagged` Routed MoE Types
- `JaggedType` represents either a CSR routing plan (`hidden_dim == None`: `Jagged<T, [E, *], top_k: K, Tier>`) or routed token features (`hidden_dim == Some(D)`: `Jagged<T, [E, *, D], top_k: K, Tier>`).
- `num_tokens` is inferred from `route_topk(logits: [T, E], K)` and preserved through `jagged_gather`, `grouped_matmul`, and elementwise ops on `Jagged`, enabling static `[T, D]` output shape checking on `jagged_scatter_add`.
- Type annotations compare via `JaggedType::matches_annotation` (ignoring inferred `num_tokens`), while preserving the inferred `num_tokens` on the bound local.
