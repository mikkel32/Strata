use std::fmt::Write;

use strata_ir::{EpilogueOp, TileKernel};

use crate::emit_gemm::{emit_unary_in_reg, ptx_f32_hex, sanitize_symbol};
use crate::target::PtxTarget;

/// Emit GPU warp-cooperative `BitcosSparse` (`< 1.58` bpw at >37.5% zero sparsity) GEMM `.entry <name>_bitcos`.
///
/// Decodes `(nonzero_bitmap, sign_bits, chunk_nnz_prefix)` using hardware `popc.b32` with ZERO
/// `div`/`rem` instructions:
/// - `param_bitmap`: `u32` packed nonzero bitmap words (bit `b` of word `idx >> 5` is 1 iff `W[idx] != 0`)
/// - `param_signs`: `u32` packed sign words (bit `rank & 31` of word `rank >> 5` is 1 for `+1`, 0 for `-1`)
/// - `param_chunk_prefix`: `u32` exclusive prefix sum of `popc(bitmap[w])` per 32-weight bitmap word
/// - Block geometry: `block = (32, 4, 1)` (4 warps = 128 threads, `BM=16, BN=32`, each warp computes 4 rows x 32 cols).
pub(crate) fn emit_bitcos_sparse_entry(
    kernel: &TileKernel,
    target: PtxTarget,
    bias_param_idx: Option<usize>,
    epilogues: &[&EpilogueOp],
    out: &mut String,
) {
    let sym = format!("{}_bitcos", sanitize_symbol(&kernel.name));
    let _ = writeln!(
        out,
        "// Strata Warp-Cooperative BitcosSparse kernel: @{} | target={} | t1.58_reg_unpack=true | layout=bitcos_sparse | zero_div=true | tile=16x32 | block=32x4",
        sym,
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry {sym}(");
    let _ = writeln!(out, "    .param .u64 param_a,");
    let _ = writeln!(out, "    .param .u64 param_bitmap,");
    let _ = writeln!(out, "    .param .u64 param_signs,");
    let _ = writeln!(out, "    .param .u64 param_chunk_prefix,");
    if bias_param_idx.is_some() {
        let _ = writeln!(out, "    .param .u64 param_bias,");
    }
    let _ = writeln!(out, "    .param .u64 param_out,");
    let _ = writeln!(out, "    .param .u32 param_m,");
    let _ = writeln!(out, "    .param .u32 param_k,");
    let _ = writeln!(out, "    .param .u32 param_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .u32 %r<36>;");
    let _ = writeln!(out, "    .reg .u64 %rd<22>;");
    // %f0..%f3 = 4 row accumulators for this thread's column `col`
    let _ = writeln!(out, "    .reg .f32 %f<20>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_a[256];"); // 16 rows x 16 K-block
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [param_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [param_bitmap];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [param_signs];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [param_chunk_prefix];");
    if bias_param_idx.is_some() {
        let _ = writeln!(out, "    ld.param.u64 %rd4, [param_bias];");
    }
    let _ = writeln!(out, "    ld.param.u64 %rd5, [param_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [param_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [param_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [param_n];");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // lane in 0..31 -> col offset
    let _ = writeln!(out, "    mov.u32 %r4, %tid.y;"); // warp in 0..3 -> 4-row group
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 5;"); // cta_n = ctaid.x * 32
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 4;"); // cta_m = ctaid.y * 16
    let _ = writeln!(out, "    add.u32 %r7, %r5, %r3;"); // col = cta_n + tid.x
    let _ = writeln!(out, "    shl.b32 %r8, %r4, 2;");
    let _ = writeln!(out, "    add.u32 %r8, %r6, %r8;"); // row0 = cta_m + tid.y * 4
    let _ = writeln!(out, "    shl.b32 %r9, %r4, 5;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r3;"); // tid in 0..127
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r7, %r2;"); // col < N
    let _ = writeln!(out, "    mov.u64 %rd6, smem_a;");

    let zero_hex = ptx_f32_hex(0.0);
    let pos1_hex = ptx_f32_hex(1.0);
    let neg1_hex = ptx_f32_hex(-1.0);
    for r in 0..4 {
        let _ = writeln!(out, "    mov.f32 %f{r}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.u32 %r10, 0;"); // k0 = 0
    let _ = writeln!(out);

    let _ = writeln!(out, "L_BC_K_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r10, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_BC_DONE;");

    // Cooperatively load A[cta_m..+15, k0..+15] (256 floats = 128 threads x 2 floats) into smem_a!
    for pass in 0_u32..2 {
        let add = pass * 128;
        if add == 0 {
            let _ = writeln!(out, "    mov.u32 %r11, %r9;");
        } else {
            let _ = writeln!(out, "    add.u32 %r11, %r9, {add};");
        }
        let _ = writeln!(out, "    shr.u32 %r12, %r11, 4;"); // local_m in 0..15
        let _ = writeln!(out, "    and.b32 %r13, %r11, 15;"); // local_k in 0..15
        let _ = writeln!(out, "    add.u32 %r14, %r6, %r12;");
        let _ = writeln!(out, "    add.u32 %r15, %r10, %r13;");
        let _ = writeln!(out, "    setp.lt.u32 %p2, %r14, %r0;");
        let _ = writeln!(out, "    setp.lt.u32 %p3, %r15, %r1;");
        let _ = writeln!(out, "    and.pred %p4, %p2, %p3;");
        let _ = writeln!(out, "    mul.lo.u32 %r16, %r14, %r1;");
        let _ = writeln!(out, "    add.u32 %r16, %r16, %r15;");
        let _ = writeln!(out, "    mul.wide.u32 %rd7, %r16, 4;");
        let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd7;");
        let _ = writeln!(out, "    mov.f32 %f4, {zero_hex};");
        let _ = writeln!(out, "    @%p4 ld.global.f32 %f4, [%rd7];");
        let _ = writeln!(out, "    mul.wide.u32 %rd8, %r11, 4;");
        let _ = writeln!(out, "    add.u64 %rd8, %rd6, %rd8;");
        let _ = writeln!(out, "    st.shared.f32 [%rd8], %f4;");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // Inner K loop (p = 0..15): decode BitcosSparse weight W[k0+p, col] via hardware `popc.b32`!
    let _ = writeln!(out, "    mov.u32 %r17, 0;");
    let _ = writeln!(out, "L_BC_INNER:");
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r17, 16;");
    let _ = writeln!(out, "    @%p5 bra L_BC_INNER_DONE;");
    let _ = writeln!(out, "    add.u32 %r18, %r10, %r17;"); // k = k0 + p
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r18, %r1;");
    let _ = writeln!(out, "    and.pred %p7, %p0, %p6;");
    let _ = writeln!(out, "    @!%p7 bra L_BC_NEXT_P;");

    // Linear index = k * N + col -> word_idx = idx >> 5, bit_in_word = idx & 31
    let _ = writeln!(out, "    mul.lo.u32 %r19, %r18, %r2;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, %r7;");
    let _ = writeln!(out, "    shr.u32 %r20, %r19, 5;"); // word_idx
    let _ = writeln!(out, "    and.b32 %r21, %r19, 31;"); // bit_in_word
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd9;");
    let _ = writeln!(out, "    ld.global.u32 %r22, [%rd10];"); // bitmap_word
    let _ = writeln!(out, "    shr.u32 %r23, %r22, %r21;");
    let _ = writeln!(out, "    and.b32 %r23, %r23, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p8, %r23, 0;");
    // Zero-skipping: when weight is 0 (majority in high-sparsity ternary!), skip sign lookup & FMAs!
    let _ = writeln!(out, "    @%p8 bra L_BC_NEXT_P;");

    // Hardware `popc.b32` rank inside word + `chunk_prefix[word_idx]` -> exact sign bit!
    let _ = writeln!(out, "    mov.u32 %r24, 1;");
    let _ = writeln!(out, "    shl.b32 %r24, %r24, %r21;");
    let _ = writeln!(out, "    sub.u32 %r24, %r24, 1;"); // low_mask = (1 << bit_in_word) - 1
    let _ = writeln!(out, "    and.b32 %r25, %r22, %r24;");
    let _ = writeln!(out, "    popc.b32 %r26, %r25;"); // local_rank
    let _ = writeln!(out, "    add.u64 %rd11, %rd3, %rd9;");
    let _ = writeln!(out, "    ld.global.u32 %r27, [%rd11];"); // chunk_prefix[word_idx]
    let _ = writeln!(out, "    add.u32 %r28, %r27, %r26;"); // global nnz rank
    let _ = writeln!(out, "    shr.u32 %r29, %r28, 5;"); // sign_word_idx
    let _ = writeln!(out, "    and.b32 %r30, %r28, 31;"); // sign_bit_pos
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r29, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd2, %rd12;");
    let _ = writeln!(out, "    ld.global.u32 %r31, [%rd12];");
    let _ = writeln!(out, "    shr.u32 %r31, %r31, %r30;");
    let _ = writeln!(out, "    and.b32 %r31, %r31, 1;");
    let _ = writeln!(out, "    setp.ne.u32 %p9, %r31, 0;");
    let _ = writeln!(out, "    selp.f32 %f5, {pos1_hex}, {neg1_hex}, %p9;");

    // Accumulate 4 rows for this column from smem_a!
    let _ = writeln!(out, "    shl.b32 %r32, %r4, 6;"); // warp * 4 * 16
    let _ = writeln!(out, "    add.u32 %r32, %r32, %r17;");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r32, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd13;");
    for r in 0_u32..4 {
        let off = r * 64;
        let _ = writeln!(out, "    ld.shared.f32 %f6, [%rd13+{off}];");
        let _ = writeln!(out, "    fma.rn.f32 %f{r}, %f6, %f5, %f{r};");
    }

    let _ = writeln!(out, "L_BC_NEXT_P:");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 1;");
    let _ = writeln!(out, "    bra L_BC_INNER;");
    let _ = writeln!(out, "L_BC_INNER_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 16;");
    let _ = writeln!(out, "    bra L_BC_K_LOOP;");
    let _ = writeln!(out);

    // Epilogue & store 4 rows for `col`
    let _ = writeln!(out, "L_BC_DONE:");
    let _ = writeln!(out, "    @!%p0 bra L_BC_EXIT;");
    for r in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r33, %r8, {r};");
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r33, %r0;");
        let _ = writeln!(out, "    @!%p10 bra L_BC_ST_{r}_DONE;");
        let _ = writeln!(out, "    mul.lo.u32 %r34, %r33, %r2;");
        let _ = writeln!(out, "    add.u32 %r34, %r34, %r7;");
        let _ = writeln!(out, "    mul.wide.u32 %rd14, %r34, 4;");
        let acc = format!("%f{r}");
        if bias_param_idx.is_some() {
            let _ = writeln!(out, "    add.u64 %rd15, %rd4, %rd14;");
            let _ = writeln!(out, "    ld.global.f32 %f7, [%rd15];");
            let _ = writeln!(out, "    add.f32 {acc}, {acc}, %f7;");
        }
        for ep in epilogues {
            match ep {
                EpilogueOp::AddBiasParam { .. } | EpilogueOp::Cast(_) => {}
                EpilogueOp::AddScalar { scalar } => {
                    let _ = writeln!(
                        out,
                        "    add.f32 {acc}, {acc}, {};",
                        ptx_f32_hex(*scalar as f32)
                    );
                }
                EpilogueOp::MulScalar { scalar } => {
                    let _ = writeln!(
                        out,
                        "    mul.f32 {acc}, {acc}, {};",
                        ptx_f32_hex(*scalar as f32)
                    );
                }
                EpilogueOp::Unary(u) => emit_unary_in_reg(*u, &acc, "%f8", "%p11", out),
            }
        }
        let _ = writeln!(out, "    add.u64 %rd16, %rd5, %rd14;");
        let _ = writeln!(out, "    st.global.f32 [%rd16], {acc};");
        let _ = writeln!(out, "L_BC_ST_{r}_DONE:");
    }
    let _ = writeln!(out, "L_BC_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
