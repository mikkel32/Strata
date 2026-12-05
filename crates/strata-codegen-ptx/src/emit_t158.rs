use std::fmt::Write;

use strata_ir::{EpilogueOp, TileKernel};

use crate::emit_gemm::{emit_fused_epilogue_in_reg, ptx_f32_hex, sanitize_symbol};
use crate::target::PtxTarget;

/// Emit tiled `t1.58` packed-weight GEMM `.entry` kernel (upgraded to zero-div warp-speed unpackers in M9).
pub(crate) fn emit_t158_gemm_entry(
    kernel: &TileKernel,
    target: PtxTarget,
    bias_param_idx: Option<usize>,
    epilogues: &[&EpilogueOp],
    out: &mut String,
) {
    let stages: u32 = if target.supports_cp_async() {
        kernel.schedule.pipe_stages.clamp(2, 3)
    } else {
        1
    };
    let a_stage_bytes = 16_u32 * 16 * 4;
    let b_stage_bytes = 16_u32 * 16;

    let _ = writeln!(
        out,
        "// Strata TileIR kernel: @{} | target={} | stages={} | t1.58_reg_unpack=true | tile=16x16x16 | block=16x16",
        kernel.name,
        target.sm_str(),
        stages
    );
    let _ = writeln!(out, ".visible .entry {}(", sanitize_symbol(&kernel.name));
    let _ = writeln!(out, "    .param .u64 param_a,");
    let _ = writeln!(out, "    .param .u64 param_b,");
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
    let _ = writeln!(out, "    .reg .u32 %r<48>;");
    let _ = writeln!(out, "    .reg .s32 %rs<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<32>;");
    let _ = writeln!(out, "    .reg .f32 %f<24>;");
    let _ = writeln!(
        out,
        "    .shared .align 16 .b8 smem_a[{}];",
        a_stage_bytes * stages
    );
    let _ = writeln!(
        out,
        "    .shared .align 16 .b8 smem_b[{}];",
        b_stage_bytes * stages
    );
    let _ = writeln!(
        out,
        "    .shared .align 16 .b8 smem_b_slot[{}];",
        b_stage_bytes * stages
    );
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [param_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [param_b];");
    if bias_param_idx.is_some() {
        let _ = writeln!(out, "    ld.param.u64 %rd2, [param_bias];");
    }
    let _ = writeln!(out, "    ld.param.u64 %rd3, [param_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [param_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [param_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [param_n];");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.y;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    mul.lo.u32 %r7, %r6, 16;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, %r4;");
    let _ = writeln!(out, "    mul.lo.u32 %r8, %r5, 16;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, %r3;");
    let _ = writeln!(out, "    mul.lo.u32 %r9, %r4, 16;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r3;");
    let _ = writeln!(out, "    mov.f32 %f0, {};", ptx_f32_hex(0.0));
    let _ = writeln!(out, "    mov.f32 %f1, {};", ptx_f32_hex(0.0));
    let _ = writeln!(out, "    mov.u32 %r10, 0;");
    let _ = writeln!(out, "    mov.u32 %r11, 0;");
    let _ = writeln!(out, "    mov.u64 %rd4, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_b;");
    let _ = writeln!(out, "    mov.u64 %rd6, smem_b_slot;");
    let _ = writeln!(out);

    let _ = writeln!(out, "L_K_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r10, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_K_DONE;");
    if stages > 1 {
        let _ = writeln!(out, "    rem.u32 %r12, %r11, {stages};");
    } else {
        let _ = writeln!(out, "    mov.u32 %r12, 0;");
    }
    let _ = writeln!(out, "    mul.lo.u32 %r13, %r12, {a_stage_bytes};");
    let _ = writeln!(out, "    mul.lo.u32 %r14, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r15, %r13, %r14;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd7, %r15;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd7;");

    let _ = writeln!(out, "    add.u32 %r16, %r10, %r3;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r16, %r1;");
    let _ = writeln!(out, "    and.pred %p3, %p1, %p2;");
    let _ = writeln!(out, "    mul.lo.u32 %r17, %r7, %r1;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r16;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd0, %rd9;");
    let _ = writeln!(out, "    @!%p3 st.shared.f32 [%rd8], %f1;");
    if target.supports_cp_async() {
        let _ = writeln!(
            out,
            "    @%p3 cp.async.ca.shared.global [%rd8], [%rd10], 4;"
        );
    } else {
        let _ = writeln!(out, "    mov.f32 %f2, %f1;");
        let _ = writeln!(out, "    @%p3 ld.global.f32 %f2, [%rd10];");
        let _ = writeln!(out, "    @%p3 st.shared.f32 [%rd8], %f2;");
    }

    let _ = writeln!(out, "    add.u32 %r18, %r10, %r4;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r18, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r8, %r2;");
    let _ = writeln!(out, "    and.pred %p6, %p4, %p5;");
    let _ = writeln!(out, "    mul.lo.u32 %r19, %r18, %r2;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, %r8;");

    let _ = writeln!(out, "    mul.lo.u32 %r20, %r12, {b_stage_bytes};");
    let _ = writeln!(out, "    add.u32 %r21, %r20, %r9;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r21;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd5, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd11;");
    let _ = writeln!(out, "    div.u32 %r22, %r19, 5;");
    let _ = writeln!(out, "    rem.u32 %r23, %r19, 5;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r22;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd1, %rd14;");
    let _ = writeln!(out, "    mov.u32 %r24, 121;");
    let _ = writeln!(out, "    mov.u32 %r25, 0;");
    let _ = writeln!(out, "    @%p6 ld.global.u8 %r24, [%rd15];");
    let _ = writeln!(out, "    @%p6 mov.u32 %r25, %r23;");
    let _ = writeln!(out, "    st.shared.u8 [%rd12], %r24;");
    let _ = writeln!(out, "    st.shared.u8 [%rd13], %r25;");

    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "    mov.u32 %r26, 0;");
    let _ = writeln!(out, "L_INNER_K:");
    let _ = writeln!(out, "    setp.ge.u32 %p7, %r26, 16;");
    let _ = writeln!(out, "    @%p7 bra L_INNER_DONE;");
    let _ = writeln!(out, "    mul.lo.u32 %r27, %r4, 16;");
    let _ = writeln!(out, "    add.u32 %r27, %r27, %r26;");
    let _ = writeln!(out, "    mul.lo.u32 %r27, %r27, 4;");
    let _ = writeln!(out, "    add.u32 %r27, %r27, %r13;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd16, %r27;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd4, %rd16;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd17];");
    let _ = writeln!(out, "    mul.lo.u32 %r28, %r26, 16;");
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r3;");
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r20;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd18, %r28;");
    let _ = writeln!(out, "    add.u64 %rd19, %rd5, %rd18;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd6, %rd18;");
    let _ = writeln!(out, "    ld.shared.u8 %r29, [%rd19];");
    let _ = writeln!(out, "    ld.shared.u8 %r30, [%rd20];");
    let _ = writeln!(out, "    mov.u32 %r31, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p8, %r30, 1;");
    let _ = writeln!(out, "    selp.u32 %r31, 3, %r31, %p8;");
    let _ = writeln!(out, "    setp.eq.u32 %p8, %r30, 2;");
    let _ = writeln!(out, "    selp.u32 %r31, 9, %r31, %p8;");
    let _ = writeln!(out, "    setp.eq.u32 %p8, %r30, 3;");
    let _ = writeln!(out, "    selp.u32 %r31, 27, %r31, %p8;");
    let _ = writeln!(out, "    setp.eq.u32 %p8, %r30, 4;");
    let _ = writeln!(out, "    selp.u32 %r31, 81, %r31, %p8;");
    let _ = writeln!(out, "    div.u32 %r32, %r29, %r31;");
    let _ = writeln!(out, "    rem.u32 %r33, %r32, 3;");
    let _ = writeln!(out, "    cvt.s32.u32 %rs0, %r33;");
    let _ = writeln!(out, "    sub.s32 %rs1, %rs0, 1;");
    let _ = writeln!(out, "    cvt.rn.f32.s32 %f5, %rs1;");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f4, %f5, %f0;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, 1;");
    let _ = writeln!(out, "    bra L_INNER_K;");

    let _ = writeln!(out, "L_INNER_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 16;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, 1;");
    let _ = writeln!(out, "    bra L_K_LOOP;");

    let _ = writeln!(out, "L_K_DONE:");
    let _ = writeln!(out, "    setp.lt.u32 %p9, %r7, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p10, %r8, %r2;");
    let _ = writeln!(out, "    and.pred %p11, %p9, %p10;");
    let _ = writeln!(out, "    @!%p11 bra L_EXIT;");
    let _ = writeln!(out, "    mul.lo.u32 %r34, %r7, %r2;");
    let _ = writeln!(out, "    add.u32 %r34, %r34, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r34, 4;");

    emit_fused_epilogue_in_reg(epilogues, "%f0", "%rd2", "%rd21", "%f6", "%p12", out);

    let _ = writeln!(out, "    add.u64 %rd23, %rd3, %rd21;");
    let _ = writeln!(out, "    st.global.f32 [%rd23], %f0;");
    let _ = writeln!(out, "L_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
