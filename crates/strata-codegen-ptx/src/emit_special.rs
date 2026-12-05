use std::fmt::Write;

use strata_ir::UnaryOp;
use strata_types::ReduceKind;

use crate::emit_gemm::{emit_unary_in_f0, ptx_f32_hex, sanitize_symbol};
use crate::target::PtxTarget;

/// Emit a warp-shuffle (`shfl.sync.bfly.b32`) row reduction kernel (`reduce_sum` / `reduce_mean` / `reduce_max`).
///
/// One 32-thread warp reduces each row of `[rows, cols] -> [rows, 1]` purely in registers via
/// 5 butterfly warp-shuffle stages (`16 -> 8 -> 4 -> 2 -> 1`) with zero shared memory traffic.
pub(crate) fn emit_warp_reduce_entry(
    name: &str,
    kind: ReduceKind,
    target: PtxTarget,
    out: &mut String,
) {
    let init_val = match kind {
        ReduceKind::Sum | ReduceKind::Mean => 0.0_f32,
        ReduceKind::Max => f32::NEG_INFINITY,
    };
    let _ = writeln!(
        out,
        "// Strata warp-shuffle reduction: @{} ({}) | target={}",
        name,
        kind.mnemonic(),
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry {}(", sanitize_symbol(name));
    let _ = writeln!(out, "    .param .u64 param_in,");
    let _ = writeln!(out, "    .param .u64 param_out,");
    let _ = writeln!(out, "    .param .u32 param_rows,");
    let _ = writeln!(out, "    .param .u32 param_cols");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .b32 %rb<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<8>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");
    let _ = writeln!(out);
    let _ = writeln!(out, "    ld.param.u64 %rd0, [param_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [param_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [param_rows];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [param_cols];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // row = ctaid.x
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // lane = tid.x in 0..32
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_RED_EXIT;");
    let _ = writeln!(out);
    let _ = writeln!(out, "    mov.f32 %f0, {};", ptx_f32_hex(init_val));
    let _ = writeln!(out, "    mov.u32 %r4, %r3;"); // col = lane
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r2, %r1;"); // row_base = row * cols
    let _ = writeln!(out, "L_RED_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r4, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_RED_SHFL;");
    let _ = writeln!(out, "    add.u32 %r6, %r5, %r4;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd3];");
    match kind {
        ReduceKind::Sum | ReduceKind::Mean => {
            let _ = writeln!(out, "    add.f32 %f0, %f0, %f1;");
        }
        ReduceKind::Max => {
            let _ = writeln!(out, "    max.f32 %f0, %f0, %f1;");
        }
    }
    let _ = writeln!(out, "    add.u32 %r4, %r4, 32;");
    let _ = writeln!(out, "    bra L_RED_LOOP;");
    let _ = writeln!(out);

    // 5-stage butterfly warp-shuffle tree reduction in REG.
    let _ = writeln!(out, "L_RED_SHFL:");
    for offset in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(out, "    mov.b32 %rb0, %f0;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %rb1, %rb0, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    mov.b32 %f2, %rb1;");
        match kind {
            ReduceKind::Sum | ReduceKind::Mean => {
                let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
            }
            ReduceKind::Max => {
                let _ = writeln!(out, "    max.f32 %f0, %f0, %f2;");
            }
        }
    }
    if kind == ReduceKind::Mean {
        let _ = writeln!(out, "    cvt.rn.f32.u32 %f3, %r1;");
        let _ = writeln!(out, "    div.rn.f32 %f0, %f0, %f3;");
    }
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r3, 0;");
    let _ = writeln!(out, "    @%p2 bra L_RED_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd5], %f0;");
    let _ = writeln!(out, "L_RED_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Emit a zero-padding `Jagged` grouped MoE GEMM kernel with CSR expert offset dispatch.
///
/// Grid: `(ceil(D_out / 16), max_m_tiles, num_experts)`, CTA: `(16, 16, 1)`.
/// Each CTA inspects `offsets[expert_id]..offsets[expert_id + 1]`: CTAs beyond an expert's active
/// token count (including all CTAs for empty experts!) exit immediately with zero wasted compute.
pub(crate) fn emit_jagged_moe_entry(
    name: &str,
    activation: Option<UnaryOp>,
    target: PtxTarget,
    out: &mut String,
) {
    let stages: u32 = if target.supports_cp_async() { 2 } else { 1 };
    let stage_bytes = 16_u32 * 16 * 4;

    let _ = writeln!(
        out,
        "// Strata Jagged zero-padding grouped MoE GEMM: @{} | target={} | stages={} | act={:?}",
        name,
        target.sm_str(),
        stages,
        activation
    );
    let _ = writeln!(out, ".visible .entry {}(", sanitize_symbol(name));
    let _ = writeln!(out, "    .param .u64 param_x_packed,");
    let _ = writeln!(out, "    .param .u64 param_offsets,");
    let _ = writeln!(out, "    .param .u64 param_w_experts,");
    let _ = writeln!(out, "    .param .u64 param_out_packed,");
    let _ = writeln!(out, "    .param .u32 param_d_in,");
    let _ = writeln!(out, "    .param .u32 param_d_out");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .u32 %r<44>;");
    let _ = writeln!(out, "    .reg .u64 %rd<28>;");
    let _ = writeln!(out, "    .reg .f32 %f<20>;");
    let _ = writeln!(
        out,
        "    .shared .align 16 .b8 smem_x[{}];",
        stage_bytes * stages
    );
    let _ = writeln!(
        out,
        "    .shared .align 16 .b8 smem_w[{}];",
        stage_bytes * stages
    );
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [param_x_packed];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [param_offsets];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [param_w_experts];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [param_out_packed];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [param_d_in];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [param_d_out];");
    let _ = writeln!(out);

    // Zero-padding CSR expert slice lookup: start = offsets[e], end = offsets[e + 1]
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.z;"); // expert_id
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    ld.global.u32 %r3, [%rd5];"); // start_slot
    let _ = writeln!(out, "    add.u64 %rd6, %rd5, 4;");
    let _ = writeln!(out, "    ld.global.u32 %r4, [%rd6];"); // end_slot
    let _ = writeln!(out, "    sub.u32 %r5, %r4, %r3;"); // expert_tokens = end - start
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    mul.lo.u32 %r7, %r6, 16;"); // tile_m_base
    // Whole-CTA uniform exit when expert is empty or tile exceeds active tokens (deadlock-free!)
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r7, %r5;");
    let _ = writeln!(out, "    @%p0 bra L_MOE_EXIT;");
    let _ = writeln!(out);

    let _ = writeln!(out, "    mov.u32 %r8, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r9, %tid.y;");
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;");
    let _ = writeln!(out, "    add.u32 %r11, %r7, %r9;"); // local_tok = tile_m_base + ty
    let _ = writeln!(out, "    mul.lo.u32 %r12, %r10, 16;");
    let _ = writeln!(out, "    add.u32 %r12, %r12, %r8;"); // col = ctaid.x * 16 + tx
    let _ = writeln!(out, "    mul.lo.u32 %r13, %r9, 16;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, %r8;"); // local_tid
    let _ = writeln!(out, "    mul.lo.u32 %r14, %r0, %r1;"); // expert weight matrix elems
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r2, %r14;"); // w_expert_elem_base
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r15, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd7;"); // w_expert_ptr
    let _ = writeln!(out, "    mov.u64 %rd9, smem_x;");
    let _ = writeln!(out, "    mov.u64 %rd10, smem_w;");
    let _ = writeln!(out, "    mov.f32 %f0, {};", ptx_f32_hex(0.0));
    let _ = writeln!(out, "    mov.f32 %f1, {};", ptx_f32_hex(0.0));
    let _ = writeln!(out, "    mov.u32 %r16, 0;"); // k0
    let _ = writeln!(out, "    mov.u32 %r17, 0;"); // stage_idx
    let _ = writeln!(out);

    let _ = writeln!(out, "L_MOE_K_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r16, %r0;");
    let _ = writeln!(out, "    @%p1 bra L_MOE_K_DONE;");
    if stages > 1 {
        let _ = writeln!(out, "    rem.u32 %r18, %r17, {stages};");
    } else {
        let _ = writeln!(out, "    mov.u32 %r18, 0;");
    }
    let _ = writeln!(out, "    mul.lo.u32 %r19, %r18, {stage_bytes};");
    let _ = writeln!(out, "    mul.lo.u32 %r20, %r13, 4;");
    let _ = writeln!(out, "    add.u32 %r21, %r19, %r20;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r21;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd9, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd10, %rd11;");

    // Load routed X[start_slot + local_tok, k0 + tx]
    let _ = writeln!(out, "    add.u32 %r22, %r16, %r8;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r11, %r5;");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r22, %r0;");
    let _ = writeln!(out, "    and.pred %p4, %p2, %p3;");
    let _ = writeln!(out, "    add.u32 %r23, %r3, %r11;");
    let _ = writeln!(out, "    mul.lo.u32 %r24, %r23, %r0;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r22;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r24, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd0, %rd14;");
    let _ = writeln!(out, "    @!%p4 st.shared.f32 [%rd12], %f1;");
    if target.supports_cp_async() {
        let _ = writeln!(
            out,
            "    @%p4 cp.async.ca.shared.global [%rd12], [%rd15], 4;"
        );
    } else {
        let _ = writeln!(out, "    mov.f32 %f2, %f1;");
        let _ = writeln!(out, "    @%p4 ld.global.f32 %f2, [%rd15];");
        let _ = writeln!(out, "    @%p4 st.shared.f32 [%rd12], %f2;");
    }

    // Load expert W[e, k0 + ty, col]
    let _ = writeln!(out, "    add.u32 %r25, %r16, %r9;");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r25, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r12, %r1;");
    let _ = writeln!(out, "    and.pred %p7, %p5, %p6;");
    let _ = writeln!(out, "    mul.lo.u32 %r26, %r25, %r1;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, %r12;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r26, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd8, %rd16;");
    let _ = writeln!(out, "    @!%p7 st.shared.f32 [%rd13], %f1;");
    if target.supports_cp_async() {
        let _ = writeln!(
            out,
            "    @%p7 cp.async.ca.shared.global [%rd13], [%rd17], 4;"
        );
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    } else {
        let _ = writeln!(out, "    mov.f32 %f3, %f1;");
        let _ = writeln!(out, "    @%p7 ld.global.f32 %f3, [%rd17];");
        let _ = writeln!(out, "    @%p7 st.shared.f32 [%rd13], %f3;");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // Inner K-tile accumulation.
    let _ = writeln!(out, "    mov.u32 %r27, 0;");
    let _ = writeln!(out, "L_MOE_INNER:");
    let _ = writeln!(out, "    setp.ge.u32 %p8, %r27, 16;");
    let _ = writeln!(out, "    @%p8 bra L_MOE_INNER_DONE;");
    let _ = writeln!(out, "    mul.lo.u32 %r28, %r9, 16;");
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r27;");
    let _ = writeln!(out, "    mul.lo.u32 %r28, %r28, 4;");
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r19;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd18, %r28;");
    let _ = writeln!(out, "    add.u64 %rd19, %rd9, %rd18;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd19];");
    let _ = writeln!(out, "    mul.lo.u32 %r29, %r27, 16;");
    let _ = writeln!(out, "    add.u32 %r29, %r29, %r8;");
    let _ = writeln!(out, "    mul.lo.u32 %r29, %r29, 4;");
    let _ = writeln!(out, "    add.u32 %r29, %r29, %r19;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r29;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd10, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd21];");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f4, %f5, %f0;");
    let _ = writeln!(out, "    add.u32 %r27, %r27, 1;");
    let _ = writeln!(out, "    bra L_MOE_INNER;");

    let _ = writeln!(out, "L_MOE_INNER_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 16;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 1;");
    let _ = writeln!(out, "    bra L_MOE_K_LOOP;");
    let _ = writeln!(out);

    let _ = writeln!(out, "L_MOE_K_DONE:");
    let _ = writeln!(out, "    setp.lt.u32 %p9, %r11, %r5;");
    let _ = writeln!(out, "    setp.lt.u32 %p10, %r12, %r1;");
    let _ = writeln!(out, "    and.pred %p11, %p9, %p10;");
    let _ = writeln!(out, "    @!%p11 bra L_MOE_EXIT;");
    if let Some(act) = activation {
        emit_unary_in_f0(act, out);
    }
    let _ = writeln!(out, "    add.u32 %r30, %r3, %r11;");
    let _ = writeln!(out, "    mul.lo.u32 %r31, %r30, %r1;");
    let _ = writeln!(out, "    add.u32 %r31, %r31, %r12;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r31, 4;");
    let _ = writeln!(out, "    add.u64 %rd23, %rd3, %rd22;");
    let _ = writeln!(out, "    st.global.f32 [%rd23], %f0;");
    let _ = writeln!(out, "L_MOE_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
