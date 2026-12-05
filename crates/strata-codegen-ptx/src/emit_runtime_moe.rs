use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::emit_special::emit_jagged_moe_entry;
use crate::target::PtxTarget;

/// Emit general GPU runtime PTX kernels for ALL 7 `Jagged` MoE `TensorIR` operations
/// (arbitrary `num_experts` and arbitrary `top_k`, zero stack / zero local memory spills):
/// - `strata_rt_jagged_moe_f32` (M11 `64x64x16` vectorized CSR `GroupedMatMul`)
/// - `strata_rt_route_topk_select` (deterministic top-K + softmax for arbitrary `E`, `K`)
/// - `strata_rt_route_csr_pack` (zero-padding CSR offsets/tok_ids/exp_ids/gates packing on GPU)
/// - `strata_rt_jagged_gather_gen` / `strata_rt_jagged_scatter_add_gen` (weighted & unweighted)
/// - `strata_rt_grouped_mm_grad_w` (CSR expert weight gradient `dW[e] = X_e^T @ dY_e`)
/// - `strata_rt_route_grad_dot` & `strata_rt_route_grad_finish` (exact top-K softmax Jacobian)
pub(crate) fn emit_runtime_moe_kernels(target: PtxTarget, out: &mut String) {
    emit_jagged_moe_entry("strata_rt_jagged_moe_f32", None, target, out);
    out.push('\n');
    emit_route_topk_select(out);
    out.push('\n');
    emit_route_csr_pack(out);
    out.push('\n');
    emit_jagged_gather_gen(out);
    out.push('\n');
    emit_jagged_scatter_add_gen(out);
    out.push('\n');
    emit_grouped_mm_grad_w(out);
    out.push('\n');
    emit_route_grad_dot(out);
    out.push('\n');
    emit_route_grad_finish(out);
}

/// Deterministic top-K expert selection + softmax over selected K logits for arbitrary `E` and `K`.
/// Zero stack / zero local memory: iterative top-1 extraction with strict `(val, -idx)` ordering.
fn emit_route_topk_select(out: &mut String) {
    let neg_inf = ptx_f32_hex(-1e38_f32);
    let pos_inf = ptx_f32_hex(1e38_f32);
    let zero = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let _ = writeln!(out, ".visible .entry strata_rt_route_topk_select(");
    let _ = writeln!(out, "    .param .u64 p_logits,");
    let _ = writeln!(out, "    .param .u64 p_top_exp,");
    let _ = writeln!(out, "    .param .u64 p_top_gate,");
    let _ = writeln!(out, "    .param .u32 p_tokens,");
    let _ = writeln!(out, "    .param .u32 p_experts,");
    let _ = writeln!(out, "    .param .u32 p_topk");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<10>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_logits];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_top_exp];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_top_gate];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_tokens];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_experts];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_topk];");
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r6, %r3, %r4, %r5;"); // t
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_RTK_EXIT;");
    let _ = writeln!(out, "    mul.lo.u32 %r7, %r6, %r1;"); // logits row base
    let _ = writeln!(out, "    mul.lo.u32 %r8, %r6, %r2;"); // top row base
    let _ = writeln!(out, "    mov.f32 %f0, {pos_inf};"); // prev_val
    let _ = writeln!(out, "    mov.u32 %r9, 0;"); // prev_idx
    let _ = writeln!(out, "    mov.u32 %r10, 0;"); // slot p in 0..top_k
    let _ = writeln!(out, "L_RTK_P:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r10, %r2;");
    let _ = writeln!(out, "    @%p1 bra L_RTK_SM;");
    let _ = writeln!(out, "    mov.f32 %f1, {neg_inf};"); // best_val
    let _ = writeln!(out, "    mov.u32 %r11, 0;"); // best_idx
    let _ = writeln!(out, "    mov.u32 %r12, 0;"); // e in 0..E
    let _ = writeln!(out, "L_RTK_E:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r12, %r1;");
    let _ = writeln!(out, "    @%p2 bra L_RTK_P_ST;");
    let _ = writeln!(out, "    add.u32 %r13, %r7, %r12;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd3;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd4];"); // val
    // Skip if already selected in an earlier pass (p > 0 && (val > prev_val || (val == prev_val && e <= prev_idx)))
    let _ = writeln!(out, "    setp.gt.u32 %p3, %r10, 0;");
    let _ = writeln!(out, "    @!%p3 bra L_RTK_CMP;");
    let _ = writeln!(out, "    setp.gt.f32 %p4, %f2, %f0;");
    let _ = writeln!(out, "    setp.eq.f32 %p5, %f2, %f0;");
    let _ = writeln!(out, "    setp.le.u32 %p6, %r12, %r9;");
    let _ = writeln!(out, "    and.pred %p5, %p5, %p6;");
    let _ = writeln!(out, "    or.pred %p4, %p4, %p5;");
    let _ = writeln!(out, "    @%p4 bra L_RTK_E_NEXT;");
    let _ = writeln!(out, "L_RTK_CMP:");
    let _ = writeln!(out, "    setp.gt.f32 %p7, %f2, %f1;");
    let _ = writeln!(out, "    @!%p7 bra L_RTK_E_NEXT;");
    let _ = writeln!(out, "    mov.f32 %f1, %f2;");
    let _ = writeln!(out, "    mov.u32 %r11, %r12;");
    let _ = writeln!(out, "L_RTK_E_NEXT:");
    let _ = writeln!(out, "    add.u32 %r12, %r12, 1;");
    let _ = writeln!(out, "    bra L_RTK_E;");
    let _ = writeln!(out, "L_RTK_P_ST:");
    let _ = writeln!(out, "    add.u32 %r14, %r8, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd5;");
    let _ = writeln!(out, "    st.global.u32 [%rd6], %r11;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd5;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f1;");
    let _ = writeln!(out, "    mov.f32 %f0, %f1;");
    let _ = writeln!(out, "    mov.u32 %r9, %r11;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 1;");
    let _ = writeln!(out, "    bra L_RTK_P;");
    // Softmax over selected top_k logits (max is at slot 0!)
    let _ = writeln!(out, "L_RTK_SM:");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd7];"); // max_logit
    let _ = writeln!(out, "    mov.f32 %f4, {zero};"); // denom
    let _ = writeln!(out, "    mov.u32 %r10, 0;");
    let _ = writeln!(out, "L_RTK_EXP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r10, %r2;");
    let _ = writeln!(out, "    @%p1 bra L_RTK_DIV_INIT;");
    let _ = writeln!(out, "    add.u32 %r14, %r8, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd7];");
    let _ = writeln!(out, "    sub.f32 %f5, %f5, %f3;");
    let _ = writeln!(out, "    mul.f32 %f5, %f5, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f5, %f5;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f5;");
    let _ = writeln!(out, "    add.f32 %f4, %f4, %f5;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 1;");
    let _ = writeln!(out, "    bra L_RTK_EXP;");
    let _ = writeln!(out, "L_RTK_DIV_INIT:");
    let _ = writeln!(out, "    rcp.rn.f32 %f6, %f4;");
    let _ = writeln!(out, "    mov.u32 %r10, 0;");
    let _ = writeln!(out, "L_RTK_DIV:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r10, %r2;");
    let _ = writeln!(out, "    @%p1 bra L_RTK_EXIT;");
    let _ = writeln!(out, "    add.u32 %r14, %r8, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd7];");
    let _ = writeln!(out, "    mul.f32 %f5, %f5, %f6;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f5;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 1;");
    let _ = writeln!(out, "    bra L_RTK_DIV;");
    let _ = writeln!(out, "L_RTK_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Pack top-K routing assignments into deterministic zero-padding CSR arrays 100% in GPU VRAM.
/// Grid: `(1, 1, 1)`, Block: `(1, 1, 1)` (O(E * T * K) deterministic exact-order CSR pack, zero host sync!).
fn emit_route_csr_pack(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_route_csr_pack(");
    let _ = writeln!(out, "    .param .u64 p_top_exp,");
    let _ = writeln!(out, "    .param .u64 p_top_gate,");
    let _ = writeln!(out, "    .param .u64 p_offsets,");
    let _ = writeln!(out, "    .param .u64 p_tok_ids,");
    let _ = writeln!(out, "    .param .u64 p_exp_ids,");
    let _ = writeln!(out, "    .param .u64 p_gates,");
    let _ = writeln!(out, "    .param .u32 p_tokens,");
    let _ = writeln!(out, "    .param .u32 p_experts,");
    let _ = writeln!(out, "    .param .u32 p_topk");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<2>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_top_exp];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_top_gate];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_offsets];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_tok_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_exp_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_gates];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_tokens];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_experts];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_topk];");
    let _ = writeln!(out, "    mov.u32 %r3, 0;"); // cursor
    let _ = writeln!(out, "    st.global.u32 [%rd2], %r3;");
    let _ = writeln!(out, "    mov.u32 %r4, 0;"); // e
    let _ = writeln!(out, "L_CSR_E:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_CSR_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r5, 0;"); // t
    let _ = writeln!(out, "L_CSR_T:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r5, %r0;");
    let _ = writeln!(out, "    @%p1 bra L_CSR_EOFF;");
    let _ = writeln!(out, "    mov.u32 %r6, 0;"); // kk
    let _ = writeln!(out, "L_CSR_K:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r6, %r2;");
    let _ = writeln!(out, "    @%p2 bra L_CSR_TNEXT;");
    let _ = writeln!(out, "    mad.lo.u32 %r7, %r5, %r2, %r6;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd6;");
    let _ = writeln!(out, "    ld.global.u32 %r8, [%rd7];");
    let _ = writeln!(out, "    setp.ne.u32 %p3, %r8, %r4;");
    let _ = writeln!(out, "    @%p3 bra L_CSR_KNEXT;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd1, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd8];");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd3, %rd9;");
    let _ = writeln!(out, "    st.global.u32 [%rd10], %r5;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd4, %rd9;");
    let _ = writeln!(out, "    st.global.u32 [%rd10], %r4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd5, %rd9;");
    let _ = writeln!(out, "    st.global.f32 [%rd10], %f0;");
    let _ = writeln!(out, "    add.u32 %r3, %r3, 1;");
    let _ = writeln!(out, "L_CSR_KNEXT:");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 1;");
    let _ = writeln!(out, "    bra L_CSR_K;");
    let _ = writeln!(out, "L_CSR_TNEXT:");
    let _ = writeln!(out, "    add.u32 %r5, %r5, 1;");
    let _ = writeln!(out, "    bra L_CSR_T;");
    let _ = writeln!(out, "L_CSR_EOFF:");
    let _ = writeln!(out, "    add.u32 %r4, %r4, 1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd2, %rd11;");
    let _ = writeln!(out, "    st.global.u32 [%rd11], %r3;");
    let _ = writeln!(out, "    bra L_CSR_E;");
    let _ = writeln!(out, "L_CSR_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_jagged_gather_gen(out: &mut String) {
    let one = ptx_f32_hex(1.0);
    let _ = writeln!(out, ".visible .entry strata_rt_jagged_gather_gen(");
    let _ = writeln!(out, "    .param .u64 p_src,");
    let _ = writeln!(out, "    .param .u64 p_tok_ids,");
    let _ = writeln!(out, "    .param .u64 p_gates,");
    let _ = writeln!(out, "    .param .u64 p_dst,");
    let _ = writeln!(out, "    .param .u32 p_slots,");
    let _ = writeln!(out, "    .param .u32 p_dim,");
    let _ = writeln!(out, "    .param .u32 p_weighted");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<13>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_src];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_tok_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_gates];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dst];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_slots];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_dim];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_weighted];");
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r6, %r3, %r4, %r5;");
    let _ = writeln!(out, "    mul.lo.u32 %r7, %r0, %r1;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r7;");
    let _ = writeln!(out, "    @%p0 bra L_JGG_EXIT;");
    let _ = writeln!(out, "    div.u32 %r8, %r6, %r1;"); // slot
    let _ = writeln!(out, "    rem.u32 %r9, %r6, %r1;"); // d
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    ld.global.u32 %r10, [%rd5];"); // tok
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd6];"); // gate
    let _ = writeln!(out, "    setp.ne.u32 %p1, %r2, 0;");
    let _ = writeln!(out, "    selp.f32 %f1, %f0, {one}, %p1;");
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r10, %r1, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd7];");
    let _ = writeln!(out, "    mul.f32 %f3, %f2, %f1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd3, %rd8;");
    let _ = writeln!(out, "    st.global.f32 [%rd9], %f3;");
    let _ = writeln!(out, "L_JGG_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_jagged_scatter_add_gen(out: &mut String) {
    let one = ptx_f32_hex(1.0);
    let _ = writeln!(out, ".visible .entry strata_rt_jagged_scatter_add_gen(");
    let _ = writeln!(out, "    .param .u64 p_src,");
    let _ = writeln!(out, "    .param .u64 p_tok_ids,");
    let _ = writeln!(out, "    .param .u64 p_gates,");
    let _ = writeln!(out, "    .param .u64 p_dst,");
    let _ = writeln!(out, "    .param .u32 p_slots,");
    let _ = writeln!(out, "    .param .u32 p_dim,");
    let _ = writeln!(out, "    .param .u32 p_weighted");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<13>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<5>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_src];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_tok_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_gates];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dst];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_slots];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_dim];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_weighted];");
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r6, %r3, %r4, %r5;");
    let _ = writeln!(out, "    mul.lo.u32 %r7, %r0, %r1;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r7;");
    let _ = writeln!(out, "    @%p0 bra L_JSG_EXIT;");
    let _ = writeln!(out, "    div.u32 %r8, %r6, %r1;"); // slot
    let _ = writeln!(out, "    rem.u32 %r9, %r6, %r1;"); // d
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    ld.global.u32 %r10, [%rd5];"); // tok
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd6];"); // gate
    let _ = writeln!(out, "    setp.ne.u32 %p1, %r2, 0;");
    let _ = writeln!(out, "    selp.f32 %f1, %f0, {one}, %p1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd7];");
    let _ = writeln!(out, "    mul.f32 %f3, %f2, %f1;");
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r10, %r1, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd3, %rd8;");
    let _ = writeln!(out, "    atom.global.add.f32 %f4, [%rd9], %f3;");
    let _ = writeln!(out, "L_JSG_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Expert weight gradient `dW[e, p, j] = sum_{slot in offsets[e]..offsets[e+1]} lhs[slot, p] * g[slot, j]`.
/// Grid: `(ceil(d_out/16), ceil(d_in/16), num_experts)`, Block: `(16, 16, 1)`.
fn emit_grouped_mm_grad_w(out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_grouped_mm_grad_w(");
    let _ = writeln!(out, "    .param .u64 p_lhs,");
    let _ = writeln!(out, "    .param .u64 p_gout,");
    let _ = writeln!(out, "    .param .u64 p_offsets,");
    let _ = writeln!(out, "    .param .u64 p_dw,");
    let _ = writeln!(out, "    .param .u32 p_d_in,");
    let _ = writeln!(out, "    .param .u32 p_d_out");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_lhs];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_gout];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_offsets];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dw];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_d_in];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d_out];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r2, %r2, 4;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    add.u32 %r4, %r2, %r3;"); // j in 0..d_out
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 4;");
    let _ = writeln!(out, "    mov.u32 %r6, %tid.y;");
    let _ = writeln!(out, "    add.u32 %r7, %r5, %r6;"); // p in 0..d_in
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r7, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r4, %r1;");
    let _ = writeln!(out, "    and.pred %p2, %p0, %p1;");
    let _ = writeln!(out, "    @!%p2 bra L_GMW_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.z;"); // expert e
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd2, %rd4;");
    let _ = writeln!(out, "    ld.global.u32 %r9, [%rd4];"); // start
    let _ = writeln!(out, "    ld.global.u32 %r10, [%rd4+4];"); // end
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "L_GMW_S:");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r9, %r10;");
    let _ = writeln!(out, "    @%p3 bra L_GMW_ST;");
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r9, %r0, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd5];");
    let _ = writeln!(out, "    mad.lo.u32 %r12, %r9, %r1, %r4;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd6];");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, %f2, %f0;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 1;");
    let _ = writeln!(out, "    bra L_GMW_S;");
    let _ = writeln!(out, "L_GMW_ST:");
    let _ = writeln!(out, "    mul.lo.u32 %r13, %r0, %r1;");
    let _ = writeln!(out, "    mad.lo.u32 %r14, %r8, %r13, %r4;");
    let _ = writeln!(out, "    mad.lo.u32 %r14, %r7, %r1, %r14;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f0;");
    let _ = writeln!(out, "L_GMW_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Phase 1 of `RouteTopKGrad`: per-slot dot product `slot_dg[s] = dot(grad_y[tok[s]], routed[s])`
/// and atomic accumulation `tok_wsum[tok[s]] += gates[s] * slot_dg[s]`.
fn emit_route_grad_dot(out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_route_grad_dot(");
    let _ = writeln!(out, "    .param .u64 p_routed,");
    let _ = writeln!(out, "    .param .u64 p_grad_y,");
    let _ = writeln!(out, "    .param .u64 p_tok_ids,");
    let _ = writeln!(out, "    .param .u64 p_gates,");
    let _ = writeln!(out, "    .param .u64 p_slot_dg,");
    let _ = writeln!(out, "    .param .u64 p_tok_wsum,");
    let _ = writeln!(out, "    .param .u32 p_slots,");
    let _ = writeln!(out, "    .param .u32 p_dim");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_routed];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_grad_y];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_tok_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_gates];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_slot_dg];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_tok_wsum];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_slots];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_dim];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;"); // slot
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_RGD_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd6;");
    let _ = writeln!(out, "    ld.global.u32 %r6, [%rd7];"); // tok
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd7];"); // gate
    let _ = writeln!(out, "    mov.f32 %f1, {zero};"); // dot
    let _ = writeln!(out, "    mov.u32 %r7, 0;");
    let _ = writeln!(out, "L_RGD_C:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_RGD_ST;");
    let _ = writeln!(out, "    mad.lo.u32 %r8, %r5, %r1, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd0, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd8];");
    let _ = writeln!(out, "    mad.lo.u32 %r9, %r6, %r1, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd1, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd9];");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f2, %f3, %f1;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 1;");
    let _ = writeln!(out, "    bra L_RGD_C;");
    let _ = writeln!(out, "L_RGD_ST:");
    let _ = writeln!(out, "    add.u64 %rd10, %rd4, %rd6;");
    let _ = writeln!(out, "    st.global.f32 [%rd10], %f1;");
    let _ = writeln!(out, "    mul.f32 %f4, %f0, %f1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd5, %rd11;");
    let _ = writeln!(out, "    atom.global.add.f32 %f5, [%rd11], %f4;");
    let _ = writeln!(out, "L_RGD_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Phase 2 of `RouteTopKGrad`: `d_logits[tok[s], exp[s]] += gates[s] * (slot_dg[s] - tok_wsum[tok[s]])`.
fn emit_route_grad_finish(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_route_grad_finish(");
    let _ = writeln!(out, "    .param .u64 p_tok_ids,");
    let _ = writeln!(out, "    .param .u64 p_exp_ids,");
    let _ = writeln!(out, "    .param .u64 p_gates,");
    let _ = writeln!(out, "    .param .u64 p_slot_dg,");
    let _ = writeln!(out, "    .param .u64 p_tok_wsum,");
    let _ = writeln!(out, "    .param .u64 p_dlogits,");
    let _ = writeln!(out, "    .param .u32 p_slots,");
    let _ = writeln!(out, "    .param .u32 p_experts");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_tok_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_exp_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_gates];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_slot_dg];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_tok_wsum];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_dlogits];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_slots];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_experts];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;"); // slot
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_RGF_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd6;");
    let _ = writeln!(out, "    ld.global.u32 %r6, [%rd7];"); // tok
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd6;");
    let _ = writeln!(out, "    ld.global.u32 %r7, [%rd7];"); // exp
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd7];"); // gate
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd7];"); // slot_dg
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd8];"); // tok_wsum
    let _ = writeln!(out, "    sub.f32 %f3, %f1, %f2;");
    let _ = writeln!(out, "    mul.f32 %f3, %f0, %f3;");
    let _ = writeln!(out, "    mad.lo.u32 %r8, %r6, %r1, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd5, %rd9;");
    let _ = writeln!(out, "    atom.global.add.f32 %f4, [%rd10], %f3;");
    let _ = writeln!(out, "L_RGF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
