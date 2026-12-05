use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;

/// Emit fused warp-shuffle NN & MoE PTX kernels for live GPU-resident Transformer/MoE execution:
/// - `strata_rt_rmsnorm_fwd` & `strata_rt_rmsnorm_bwd`
/// - `strata_rt_causal_attn_fwd` & `strata_rt_causal_attn_bwd` (FlashAttention-style zero-T^2-HBM)
/// - `strata_rt_swiglu_fwd` & `strata_rt_swiglu_bwd`
/// - `strata_rt_cross_entropy_fwd_bwd`
/// - `strata_rt_moe_route_top2`, `strata_rt_moe_gather_expert`, `strata_rt_moe_scatter_add_expert`,
///   `strata_rt_moe_bwd_expert_gather`, `strata_rt_moe_route_bwd`
/// - `strata_rt_reduce_row`
pub(crate) fn emit_runtime_nn_kernels(out: &mut String) {
    emit_rmsnorm_fwd(out);
    out.push('\n');
    emit_rmsnorm_bwd(out);
    out.push('\n');
    emit_causal_attn_fwd(out);
    out.push('\n');
    emit_causal_attn_bwd(out);
    out.push('\n');
    emit_swiglu_fwd_bwd(out);
    out.push('\n');
    emit_cross_entropy_fwd_bwd(out);
    out.push('\n');
    emit_moe_kernels(out);
    out.push('\n');
    emit_reduce_row(out);
}

fn emit_warp_sum_f32(val: &str, tmp: &str, out: &mut String) {
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 {tmp}, {val}, {mask}, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 {val}, {val}, {tmp};");
    }
}

fn emit_warp_max_f32(val: &str, tmp: &str, out: &mut String) {
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 {tmp}, {val}, {mask}, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 {val}, {val}, {tmp};");
    }
}

fn emit_rmsnorm_fwd(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_rmsnorm_fwd(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_y,");
    let _ = writeln!(out, "    .param .u64 p_rrms,");
    let _ = writeln!(out, "    .param .u32 p_rows,");
    let _ = writeln!(out, "    .param .u32 p_dim,");
    let _ = writeln!(out, "    .param .f32 p_eps");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_y];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_rrms];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_rows];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_dim];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_eps];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // row
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_RNF_EXIT;");
    let _ = writeln!(out, "    mul.lo.u32 %r4, %r2, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd4;"); // x_row
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd4;"); // y_row
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r5, %r3;");
    let _ = writeln!(out, "L_RNF_S1:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r5, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_RNF_S1_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd5, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd8];");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f2, %f2, %f1;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, 32;");
    let _ = writeln!(out, "    bra L_RNF_S1;");
    let _ = writeln!(out, "L_RNF_S1_END:");
    emit_warp_sum_f32("%f1", "%f3", out);
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f4, %r1;");
    let _ = writeln!(out, "    div.rn.f32 %f5, %f1, %f4;");
    let _ = writeln!(out, "    add.f32 %f5, %f5, %f0;");
    let _ = writeln!(out, "    rsqrt.approx.f32 %f6, %f5;"); // rrms
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r3, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_RNF_S2_INIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f6;");
    let _ = writeln!(out, "L_RNF_S2_INIT:");
    let _ = writeln!(out, "    mov.u32 %r5, %r3;");
    let _ = writeln!(out, "L_RNF_S2:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r5, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_RNF_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd5, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd8];");
    let _ = writeln!(out, "    add.u64 %rd9, %rd1, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f7, [%rd9];");
    let _ = writeln!(out, "    mul.f32 %f8, %f2, %f6;");
    let _ = writeln!(out, "    mul.f32 %f8, %f8, %f7;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd6, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f8;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, 32;");
    let _ = writeln!(out, "    bra L_RNF_S2;");
    let _ = writeln!(out, "L_RNF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_rmsnorm_bwd(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_rmsnorm_bwd(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_rrms,");
    let _ = writeln!(out, "    .param .u64 p_dx,");
    let _ = writeln!(out, "    .param .u64 p_dgamma,");
    let _ = writeln!(out, "    .param .u32 p_rows,");
    let _ = writeln!(out, "    .param .u32 p_dim");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<14>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_rrms];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_dx];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_dgamma];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_rows];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_dim];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_RNB_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd7];"); // rrms
    let _ = writeln!(out, "    mul.lo.u32 %r4, %r2, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd0, %rd6;"); // x_row
    let _ = writeln!(out, "    add.u64 %rd9, %rd2, %rd6;"); // dy_row
    let _ = writeln!(out, "    add.u64 %rd10, %rd4, %rd6;"); // dx_row
    // Compute dot = sum_j (dy_j * gamma_j * x_j)
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r5, %r3;");
    let _ = writeln!(out, "L_RNB_S1:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r5, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_RNB_S1_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd8, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd12];"); // x
    let _ = writeln!(out, "    add.u64 %rd12, %rd1, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd12];"); // gamma
    let _ = writeln!(out, "    add.u64 %rd12, %rd9, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd12];"); // dy
    let _ = writeln!(out, "    mul.f32 %f5, %f4, %f3;"); // dy * gamma
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f5, %f2, %f1;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, 32;");
    let _ = writeln!(out, "    bra L_RNB_S1;");
    let _ = writeln!(out, "L_RNB_S1_END:");
    emit_warp_sum_f32("%f1", "%f6", out);
    // coeff = dot * rrms^3 / dim
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f7, %r1;");
    let _ = writeln!(out, "    mul.f32 %f8, %f0, %f0;");
    let _ = writeln!(out, "    mul.f32 %f8, %f8, %f0;");
    let _ = writeln!(out, "    mul.f32 %f8, %f8, %f1;");
    let _ = writeln!(out, "    div.rn.f32 %f8, %f8, %f7;");
    // Write dx_j = rrms * dy_j * gamma_j - coeff * x_j, and atomic-add dgamma_j += dy_j * x_j * rrms
    let _ = writeln!(out, "    mov.u32 %r5, %r3;");
    let _ = writeln!(out, "L_RNB_S2:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r5, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_RNB_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd8, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd12];");
    let _ = writeln!(out, "    add.u64 %rd12, %rd1, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd12];");
    let _ = writeln!(out, "    add.u64 %rd12, %rd9, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd12];");
    let _ = writeln!(out, "    mul.f32 %f5, %f4, %f3;");
    let _ = writeln!(out, "    mul.f32 %f5, %f5, %f0;");
    let _ = writeln!(out, "    neg.f32 %f9, %f8;");
    let _ = writeln!(out, "    fma.rn.f32 %f9, %f9, %f2, %f5;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd10, %rd11;");
    let _ = writeln!(out, "    st.global.f32 [%rd12], %f9;");
    let _ = writeln!(out, "    mul.f32 %f10, %f4, %f2;");
    let _ = writeln!(out, "    mul.f32 %f10, %f10, %f0;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd5, %rd11;");
    let _ = writeln!(out, "    atom.global.add.f32 %f11, [%rd13], %f10;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, 32;");
    let _ = writeln!(out, "    bra L_RNB_S2;");
    let _ = writeln!(out, "L_RNB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused FlashAttention-style causal multi-head attention forward (`grid=(seq_len, batch*heads, 1)`,
/// `block=(32, 1, 1)`). Zero `T x T` HBM materialization!
/// Layout of Q, K, V, Out: `[batch, seq_len, num_heads * head_dim]` (contiguous `[B*T, D]`!),
/// so `head_offset = h * head_dim`, row stride = `d_model = num_heads * head_dim`!
fn emit_causal_attn_fwd(out: &mut String) {
    let neg_inf = ptx_f32_hex(-1e30_f32);
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let _ = writeln!(out, ".visible .entry strata_rt_causal_attn_fwd(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_batch,");
    let _ = writeln!(out, "    .param .u32 p_seq,");
    let _ = writeln!(out, "    .param .u32 p_heads,");
    let _ = writeln!(out, "    .param .u32 p_hdim,");
    let _ = writeln!(out, "    .param .f32 p_scale");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<18>;");
    let _ = writeln!(out, "    .reg .u64 %rd<14>;");
    let _ = writeln!(out, "    .reg .f32 %f<18>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_acc[128];"); // up to head_dim=128
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_batch];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_seq];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_heads];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_hdim];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_scale];");
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;"); // q_pos in 0..seq-1
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;"); // bh in 0..batch*heads-1
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    div.u32 %r7, %r5, %r2;"); // b
    let _ = writeln!(out, "    rem.u32 %r8, %r5, %r2;"); // h
    let _ = writeln!(out, "    mul.lo.u32 %r9, %r2, %r3;"); // d_model = heads * hdim
    let _ = writeln!(out, "    mul.lo.u32 %r10, %r7, %r1;"); // b * seq
    let _ = writeln!(out, "    mul.lo.u32 %r11, %r8, %r3;"); // h * hdim
    let _ = writeln!(out, "    add.u32 %r12, %r10, %r4;"); // b*seq + q_pos
    let _ = writeln!(out, "    mad.lo.u32 %r12, %r12, %r9, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd4;"); // q_ptr
    let _ = writeln!(out, "    add.u64 %rd6, %rd3, %rd4;"); // out_ptr
    let _ = writeln!(out, "    mov.u64 %rd7, smem_acc;");
    // Zero smem_acc[0..hdim]
    let _ = writeln!(out, "    mov.f32 %f17, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r13, %r6;");
    let _ = writeln!(out, "L_AF_Z:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r13, %r3;");
    let _ = writeln!(out, "    @%p0 bra L_AF_Z_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd7, %rd8;");
    let _ = writeln!(out, "    st.shared.f32 [%rd9], %f17;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 32;");
    let _ = writeln!(out, "    bra L_AF_Z;");
    let _ = writeln!(out, "L_AF_Z_END:");
    // Pass 1: find max score across j in 0..=q_pos
    let _ = writeln!(out, "    mov.f32 %f1, {neg_inf};"); // m_max
    let _ = writeln!(out, "    mov.u32 %r14, 0;"); // j = 0
    let _ = writeln!(out, "L_AF_P1:");
    let _ = writeln!(out, "    setp.gt.u32 %p0, %r14, %r4;");
    let _ = writeln!(out, "    @%p0 bra L_AF_P1_END;");
    let _ = writeln!(out, "    add.u32 %r15, %r10, %r14;");
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r15, %r9, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r15, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd1, %rd8;"); // k_ptr(j)
    let _ = writeln!(out, "    mov.f32 %f2, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r13, %r6;");
    let _ = writeln!(out, "L_AF_DOT1:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r13, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_AF_DOT1_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd5, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd11];");
    let _ = writeln!(out, "    add.u64 %rd11, %rd9, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd11];");
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f3, %f4, %f2;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 32;");
    let _ = writeln!(out, "    bra L_AF_DOT1;");
    let _ = writeln!(out, "L_AF_DOT1_END:");
    emit_warp_sum_f32("%f2", "%f5", out);
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f0;");
    let _ = writeln!(out, "    max.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, 1;");
    let _ = writeln!(out, "    bra L_AF_P1;");
    let _ = writeln!(out, "L_AF_P1_END:");
    // Pass 2: sum exp(score - m_max) and accumulate weighted V into smem_acc
    let _ = writeln!(out, "    mov.f32 %f6, {zero_hex};"); // sum_exp
    let _ = writeln!(out, "    mov.u32 %r14, 0;");
    let _ = writeln!(out, "L_AF_P2:");
    let _ = writeln!(out, "    setp.gt.u32 %p0, %r14, %r4;");
    let _ = writeln!(out, "    @%p0 bra L_AF_P2_END;");
    let _ = writeln!(out, "    add.u32 %r15, %r10, %r14;");
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r15, %r9, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r15, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd1, %rd8;"); // k_ptr
    let _ = writeln!(out, "    add.u64 %rd12, %rd2, %rd8;"); // v_ptr
    let _ = writeln!(out, "    mov.f32 %f2, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r13, %r6;");
    let _ = writeln!(out, "L_AF_DOT2:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r13, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_AF_DOT2_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd5, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd11];");
    let _ = writeln!(out, "    add.u64 %rd11, %rd9, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd11];");
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f3, %f4, %f2;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 32;");
    let _ = writeln!(out, "    bra L_AF_DOT2;");
    let _ = writeln!(out, "L_AF_DOT2_END:");
    emit_warp_sum_f32("%f2", "%f5", out);
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f0;");
    let _ = writeln!(out, "    sub.f32 %f2, %f2, %f1;");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f7, %f2;"); // w_ij
    let _ = writeln!(out, "    add.f32 %f6, %f6, %f7;");
    let _ = writeln!(out, "    mov.u32 %r13, %r6;");
    let _ = writeln!(out, "L_AF_ACC:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r13, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_AF_ACC_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd12, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f8, [%rd11];");
    let _ = writeln!(out, "    add.u64 %rd13, %rd7, %rd10;");
    let _ = writeln!(out, "    ld.shared.f32 %f9, [%rd13];");
    let _ = writeln!(out, "    fma.rn.f32 %f9, %f7, %f8, %f9;");
    let _ = writeln!(out, "    st.shared.f32 [%rd13], %f9;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 32;");
    let _ = writeln!(out, "    bra L_AF_ACC;");
    let _ = writeln!(out, "L_AF_ACC_END:");
    let _ = writeln!(out, "    add.u32 %r14, %r14, 1;");
    let _ = writeln!(out, "    bra L_AF_P2;");
    let _ = writeln!(out, "L_AF_P2_END:");
    // Normalize & store out[q_pos]
    let _ = writeln!(out, "    rcp.approx.f32 %f10, %f6;");
    let _ = writeln!(out, "    mov.u32 %r13, %r6;");
    let _ = writeln!(out, "L_AF_ST:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r13, %r3;");
    let _ = writeln!(out, "    @%p0 bra L_AF_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd7, %rd10;");
    let _ = writeln!(out, "    ld.shared.f32 %f11, [%rd13];");
    let _ = writeln!(out, "    mul.f32 %f11, %f11, %f10;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd10;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f11;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 32;");
    let _ = writeln!(out, "    bra L_AF_ST;");
    let _ = writeln!(out, "L_AF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// FlashAttention-style causal multi-head attention backward (`grid=(seq_len, batch*heads, 1)`,
/// `block=(32, 1, 1)`): recomputes softmax probabilities on-the-fly with ZERO `T x T` HBM storage!
fn emit_causal_attn_bwd(out: &mut String) {
    let neg_inf = ptx_f32_hex(-1e30_f32);
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let _ = writeln!(out, ".visible .entry strata_rt_causal_attn_bwd(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u64 p_dout,");
    let _ = writeln!(out, "    .param .u64 p_dq,");
    let _ = writeln!(out, "    .param .u64 p_dk,");
    let _ = writeln!(out, "    .param .u64 p_dv,");
    let _ = writeln!(out, "    .param .u32 p_batch,");
    let _ = writeln!(out, "    .param .u32 p_seq,");
    let _ = writeln!(out, "    .param .u32 p_heads,");
    let _ = writeln!(out, "    .param .u32 p_hdim,");
    let _ = writeln!(out, "    .param .f32 p_scale");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<18>;");
    let _ = writeln!(out, "    .reg .u64 %rd<22>;");
    let _ = writeln!(out, "    .reg .f32 %f<22>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_dq[128];");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_dout];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_dq];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dk];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dv];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_batch];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_seq];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_heads];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_hdim];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_scale];");
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;"); // i
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;"); // bh
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;"); // lane
    let _ = writeln!(out, "    div.u32 %r7, %r5, %r2;"); // b
    let _ = writeln!(out, "    rem.u32 %r8, %r5, %r2;"); // h
    let _ = writeln!(out, "    mul.lo.u32 %r9, %r2, %r3;"); // d_model
    let _ = writeln!(out, "    mul.lo.u32 %r10, %r7, %r1;"); // b * seq
    let _ = writeln!(out, "    mul.lo.u32 %r11, %r8, %r3;"); // h * hdim
    let _ = writeln!(out, "    add.u32 %r12, %r10, %r4;");
    let _ = writeln!(out, "    mad.lo.u32 %r12, %r12, %r9, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd0, %rd8;"); // q_i
    let _ = writeln!(out, "    add.u64 %rd10, %rd3, %rd8;"); // out_i
    let _ = writeln!(out, "    add.u64 %rd11, %rd4, %rd8;"); // dout_i
    let _ = writeln!(out, "    add.u64 %rd12, %rd5, %rd8;"); // dq_i
    let _ = writeln!(out, "    mov.u64 %rd13, smem_dq;");

    // Zero smem_dq & compute D_i = dot(out_i, dout_i)
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f21, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r13, %r6;");
    let _ = writeln!(out, "L_AB_DI:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r13, %r3;");
    let _ = writeln!(out, "    @%p0 bra L_AB_DI_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd13, %rd14;");
    let _ = writeln!(out, "    st.shared.f32 [%rd15], %f21;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd10, %rd14;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd15];");
    let _ = writeln!(out, "    add.u64 %rd15, %rd11, %rd14;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd15];");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f2, %f3, %f1;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 32;");
    let _ = writeln!(out, "    bra L_AB_DI;");
    let _ = writeln!(out, "L_AB_DI_END:");
    emit_warp_sum_f32("%f1", "%f4", out); // %f1 = D_i

    // Pass 1: recompute m_max and sum_exp for row i (online softmax)
    let _ = writeln!(out, "    mov.f32 %f5, {neg_inf};");
    let _ = writeln!(out, "    mov.u32 %r14, 0;");
    let _ = writeln!(out, "L_AB_M:");
    let _ = writeln!(out, "    setp.gt.u32 %p0, %r14, %r4;");
    let _ = writeln!(out, "    @%p0 bra L_AB_M_END;");
    let _ = writeln!(out, "    add.u32 %r15, %r10, %r14;");
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r15, %r9, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r15, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd1, %rd14;");
    let _ = writeln!(out, "    mov.f32 %f6, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r13, %r6;");
    let _ = writeln!(out, "L_AB_MDOT:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r13, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_AB_MDOT_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd9, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd17];");
    let _ = writeln!(out, "    add.u64 %rd17, %rd15, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd17];");
    let _ = writeln!(out, "    fma.rn.f32 %f6, %f2, %f3, %f6;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 32;");
    let _ = writeln!(out, "    bra L_AB_MDOT;");
    let _ = writeln!(out, "L_AB_MDOT_END:");
    emit_warp_sum_f32("%f6", "%f4", out);
    let _ = writeln!(out, "    mul.f32 %f6, %f6, %f0;");
    let _ = writeln!(out, "    max.f32 %f5, %f5, %f6;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, 1;");
    let _ = writeln!(out, "    bra L_AB_M;");
    let _ = writeln!(out, "L_AB_M_END:");

    let _ = writeln!(out, "    mov.f32 %f7, {zero_hex};"); // sum_exp
    let _ = writeln!(out, "    mov.u32 %r14, 0;");
    let _ = writeln!(out, "L_AB_S:");
    let _ = writeln!(out, "    setp.gt.u32 %p0, %r14, %r4;");
    let _ = writeln!(out, "    @%p0 bra L_AB_S_END;");
    let _ = writeln!(out, "    add.u32 %r15, %r10, %r14;");
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r15, %r9, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r15, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd1, %rd14;");
    let _ = writeln!(out, "    mov.f32 %f6, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r13, %r6;");
    let _ = writeln!(out, "L_AB_SDOT:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r13, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_AB_SDOT_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd9, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd17];");
    let _ = writeln!(out, "    add.u64 %rd17, %rd15, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd17];");
    let _ = writeln!(out, "    fma.rn.f32 %f6, %f2, %f3, %f6;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 32;");
    let _ = writeln!(out, "    bra L_AB_SDOT;");
    let _ = writeln!(out, "L_AB_SDOT_END:");
    emit_warp_sum_f32("%f6", "%f4", out);
    let _ = writeln!(out, "    mul.f32 %f6, %f6, %f0;");
    let _ = writeln!(out, "    sub.f32 %f6, %f6, %f5;");
    let _ = writeln!(out, "    mul.f32 %f6, %f6, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f8, %f6;");
    let _ = writeln!(out, "    add.f32 %f7, %f7, %f8;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, 1;");
    let _ = writeln!(out, "    bra L_AB_S;");
    let _ = writeln!(out, "L_AB_S_END:");
    let _ = writeln!(out, "    rcp.approx.f32 %f9, %f7;"); // inv_sum

    // Pass 3: accumulate dq_i, dk_j, dv_j across j in 0..=i
    let _ = writeln!(out, "    mov.u32 %r14, 0;");
    let _ = writeln!(out, "L_AB_G:");
    let _ = writeln!(out, "    setp.gt.u32 %p0, %r14, %r4;");
    let _ = writeln!(out, "    @%p0 bra L_AB_G_END;");
    let _ = writeln!(out, "    add.u32 %r15, %r10, %r14;");
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r15, %r9, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r15, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd1, %rd14;"); // k_j
    let _ = writeln!(out, "    add.u64 %rd18, %rd2, %rd14;"); // v_j
    let _ = writeln!(out, "    add.u64 %rd19, %rd6, %rd14;"); // dk_j
    let _ = writeln!(out, "    add.u64 %rd20, %rd7, %rd14;"); // dv_j
    // Compute q_i . k_j and dout_i . v_j in ONE fused loop!
    let _ = writeln!(out, "    mov.f32 %f6, {zero_hex};"); // qk
    let _ = writeln!(out, "    mov.f32 %f10, {zero_hex};"); // dp = dout_i . v_j
    let _ = writeln!(out, "    mov.u32 %r13, %r6;");
    let _ = writeln!(out, "L_AB_GDOT:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r13, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_AB_GDOT_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd9, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd17];");
    let _ = writeln!(out, "    add.u64 %rd17, %rd15, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd17];");
    let _ = writeln!(out, "    fma.rn.f32 %f6, %f2, %f3, %f6;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd11, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f11, [%rd17];");
    let _ = writeln!(out, "    add.u64 %rd17, %rd18, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f12, [%rd17];");
    let _ = writeln!(out, "    fma.rn.f32 %f10, %f11, %f12, %f10;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 32;");
    let _ = writeln!(out, "    bra L_AB_GDOT;");
    let _ = writeln!(out, "L_AB_GDOT_END:");
    emit_warp_sum_f32("%f6", "%f4", out);
    emit_warp_sum_f32("%f10", "%f4", out);
    // p_ij = exp(qk*scale - m_max) * inv_sum, ds_ij = p_ij * (dp - D_i) * scale
    let _ = writeln!(out, "    mul.f32 %f6, %f6, %f0;");
    let _ = writeln!(out, "    sub.f32 %f6, %f6, %f5;");
    let _ = writeln!(out, "    mul.f32 %f6, %f6, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f13, %f6;");
    let _ = writeln!(out, "    mul.f32 %f13, %f13, %f9;"); // p_ij
    let _ = writeln!(out, "    sub.f32 %f14, %f10, %f1;");
    let _ = writeln!(out, "    mul.f32 %f14, %f14, %f13;");
    let _ = writeln!(out, "    mul.f32 %f14, %f14, %f0;"); // ds_ij
    // Update smem_dq[d] += ds_ij * k_j[d], dk_j[d] += ds_ij * q_i[d], dv_j[d] += p_ij * dout_i[d]
    let _ = writeln!(out, "    mov.u32 %r13, %r6;");
    let _ = writeln!(out, "L_AB_UPD:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r13, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_AB_UPD_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd15, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f15, [%rd17];"); // k_j
    let _ = writeln!(out, "    add.u64 %rd21, %rd13, %rd16;");
    let _ = writeln!(out, "    ld.shared.f32 %f16, [%rd21];");
    let _ = writeln!(out, "    fma.rn.f32 %f16, %f14, %f15, %f16;");
    let _ = writeln!(out, "    st.shared.f32 [%rd21], %f16;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd9, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f17, [%rd17];"); // q_i
    let _ = writeln!(out, "    mul.f32 %f17, %f14, %f17;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd19, %rd16;");
    let _ = writeln!(out, "    atom.global.add.f32 %f18, [%rd17], %f17;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd11, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f19, [%rd17];"); // dout_i
    let _ = writeln!(out, "    mul.f32 %f19, %f13, %f19;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd20, %rd16;");
    let _ = writeln!(out, "    atom.global.add.f32 %f20, [%rd17], %f19;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 32;");
    let _ = writeln!(out, "    bra L_AB_UPD;");
    let _ = writeln!(out, "L_AB_UPD_END:");
    let _ = writeln!(out, "    add.u32 %r14, %r14, 1;");
    let _ = writeln!(out, "    bra L_AB_G;");
    let _ = writeln!(out, "L_AB_G_END:");
    // Store smem_dq -> dq_i
    let _ = writeln!(out, "    mov.u32 %r13, %r6;");
    let _ = writeln!(out, "L_AB_ST:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r13, %r3;");
    let _ = writeln!(out, "    @%p0 bra L_AB_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd13, %rd16;");
    let _ = writeln!(out, "    ld.shared.f32 %f21, [%rd21];");
    let _ = writeln!(out, "    add.u64 %rd17, %rd12, %rd16;");
    let _ = writeln!(out, "    st.global.f32 [%rd17], %f21;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 32;");
    let _ = writeln!(out, "    bra L_AB_ST;");
    let _ = writeln!(out, "L_AB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_swiglu_fwd_bwd(out: &mut String) {
    let one_hex = ptx_f32_hex(1.0);
    let neg_log2e = ptx_f32_hex(-std::f32::consts::LOG2_E);
    let _ = writeln!(out, ".visible .entry strata_rt_swiglu_fwd(");
    let _ = writeln!(out, "    .param .u64 p_gate,");
    let _ = writeln!(out, "    .param .u64 p_up,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<8>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_gate];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_up];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_SGF_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd3;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd4];"); // g
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd3;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd5];"); // u
    let _ = writeln!(out, "    mul.f32 %f2, %f0, {neg_log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f2, %f2;");
    let _ = writeln!(out, "    add.f32 %f2, %f2, {one_hex};");
    let _ = writeln!(out, "    rcp.approx.f32 %f3, %f2;"); // sig(g)
    let _ = writeln!(out, "    mul.f32 %f4, %f0, %f3;"); // silu(g)
    let _ = writeln!(out, "    mul.f32 %f5, %f4, %f1;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd3;");
    let _ = writeln!(out, "    st.global.f32 [%rd6], %f5;");
    let _ = writeln!(out, "L_SGF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
    out.push('\n');

    let _ = writeln!(out, ".visible .entry strata_rt_swiglu_bwd(");
    let _ = writeln!(out, "    .param .u64 p_gate,");
    let _ = writeln!(out, "    .param .u64 p_up,");
    let _ = writeln!(out, "    .param .u64 p_dout,");
    let _ = writeln!(out, "    .param .u64 p_dgate,");
    let _ = writeln!(out, "    .param .u64 p_dup,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_gate];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_up];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_dout];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dgate];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_dup];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_SGB_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd6];"); // g
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd7];"); // u
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd8];"); // dy
    let _ = writeln!(out, "    mul.f32 %f3, %f0, {neg_log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f3, %f3;");
    let _ = writeln!(out, "    add.f32 %f3, %f3, {one_hex};");
    let _ = writeln!(out, "    rcp.approx.f32 %f4, %f3;"); // sig
    let _ = writeln!(out, "    mul.f32 %f5, %f0, %f4;"); // silu(g)
    // dup = dy * silu(g)
    let _ = writeln!(out, "    mul.f32 %f6, %f2, %f5;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd4, %rd5;");
    let _ = writeln!(out, "    st.global.f32 [%rd9], %f6;");
    // dgate = dy * u * sig * (1 + g * (1 - sig))
    let _ = writeln!(out, "    sub.f32 %f7, {one_hex}, %f4;");
    let _ = writeln!(out, "    fma.rn.f32 %f7, %f0, %f7, {one_hex};");
    let _ = writeln!(out, "    mul.f32 %f8, %f4, %f7;");
    let _ = writeln!(out, "    mul.f32 %f8, %f8, %f1;");
    let _ = writeln!(out, "    mul.f32 %f8, %f8, %f2;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd3, %rd5;");
    let _ = writeln!(out, "    st.global.f32 [%rd10], %f8;");
    let _ = writeln!(out, "L_SGB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_cross_entropy_fwd_bwd(out: &mut String) {
    let neg_inf = ptx_f32_hex(-1e30_f32);
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let ln2 = ptx_f32_hex(std::f32::consts::LN_2);
    let _ = writeln!(out, ".visible .entry strata_rt_cross_entropy_fwd_bwd(");
    let _ = writeln!(out, "    .param .u64 p_logits,");
    let _ = writeln!(out, "    .param .u64 p_targets,");
    let _ = writeln!(out, "    .param .u64 p_loss,");
    let _ = writeln!(out, "    .param .u64 p_dlogits,");
    let _ = writeln!(out, "    .param .u32 p_rows,");
    let _ = writeln!(out, "    .param .u32 p_vocab");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<14>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_logits];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_targets];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_loss];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dlogits];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_rows];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_vocab];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // row
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // lane
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_CE_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    ld.global.u32 %r4, [%rd5];"); // target_id
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r2, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd6;"); // logits_row
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd6;"); // dlogits_row
    // Pass 1: row max
    let _ = writeln!(out, "    mov.f32 %f0, {neg_inf};");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_CE_MAX:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_CE_MAX_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd10];");
    let _ = writeln!(out, "    max.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 32;");
    let _ = writeln!(out, "    bra L_CE_MAX;");
    let _ = writeln!(out, "L_CE_MAX_END:");
    emit_warp_max_f32("%f0", "%f2", out);
    // Pass 2: sum exp(x - max)
    let _ = writeln!(out, "    mov.f32 %f3, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_CE_SUM:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_CE_SUM_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd10];");
    let _ = writeln!(out, "    sub.f32 %f4, %f1, %f0;");
    let _ = writeln!(out, "    mul.f32 %f4, %f4, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f4, %f4;");
    let _ = writeln!(out, "    add.f32 %f3, %f3, %f4;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 32;");
    let _ = writeln!(out, "    bra L_CE_SUM;");
    let _ = writeln!(out, "L_CE_SUM_END:");
    emit_warp_sum_f32("%f3", "%f2", out);
    // inv_sum, inv_rows, loss contribution (lane 0)
    let _ = writeln!(out, "    rcp.approx.f32 %f5, %f3;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f6, %r0;");
    let _ = writeln!(out, "    rcp.approx.f32 %f7, %f6;"); // 1 / rows
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r3, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_CE_GRAD_INIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f8, [%rd10];"); // logit[target]
    let _ = writeln!(out, "    lg2.approx.f32 %f9, %f3;");
    let _ = writeln!(out, "    mul.f32 %f9, %f9, {ln2};");
    let _ = writeln!(out, "    add.f32 %f9, %f9, %f0;"); // log_sum_exp
    let _ = writeln!(out, "    sub.f32 %f10, %f9, %f8;"); // -log p_target
    let _ = writeln!(out, "    mul.f32 %f10, %f10, %f7;");
    let _ = writeln!(out, "    atom.global.add.f32 %f11, [%rd2], %f10;");
    let _ = writeln!(out, "L_CE_GRAD_INIT:");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_CE_GRAD:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_CE_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd10];");
    let _ = writeln!(out, "    sub.f32 %f4, %f1, %f0;");
    let _ = writeln!(out, "    mul.f32 %f4, %f4, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f4, %f4;");
    let _ = writeln!(out, "    mul.f32 %f12, %f4, %f5;"); // prob
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r6, %r4;");
    let _ = writeln!(out, "    selp.f32 %f13, {one_hex}, {zero_hex}, %p3;");
    let _ = writeln!(out, "    sub.f32 %f12, %f12, %f13;");
    let _ = writeln!(out, "    mul.f32 %f12, %f12, %f7;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd8, %rd9;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f12;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 32;");
    let _ = writeln!(out, "    bra L_CE_GRAD;");
    let _ = writeln!(out, "L_CE_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_moe_kernels(out: &mut String) {
    let neg_inf = ptx_f32_hex(-1e30_f32);
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    // 1. Top-2 router: logits[T, E] -> top_exp[T, 2] (u32), top_gate[T, 2] (f32)
    let _ = writeln!(out, ".visible .entry strata_rt_moe_route_top2(");
    let _ = writeln!(out, "    .param .u64 p_logits,");
    let _ = writeln!(out, "    .param .u64 p_top_exp,");
    let _ = writeln!(out, "    .param .u64 p_top_gate,");
    let _ = writeln!(out, "    .param .u32 p_rows,");
    let _ = writeln!(out, "    .param .u32 p_experts");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_logits];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_top_exp];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_top_gate];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_rows];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_experts];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;"); // row
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_MR_EXIT;");
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r5, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd3;");
    let _ = writeln!(out, "    mov.f32 %f0, {neg_inf};"); // best0
    let _ = writeln!(out, "    mov.f32 %f1, {neg_inf};"); // best1
    let _ = writeln!(out, "    mov.u32 %r7, 0;"); // idx0
    let _ = writeln!(out, "    mov.u32 %r8, 1;"); // idx1
    let _ = writeln!(out, "    mov.u32 %r9, 0;"); // e
    let _ = writeln!(out, "L_MR_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r9, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_MR_SOFT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd4, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd6];");
    let _ = writeln!(out, "    setp.gt.f32 %p2, %f2, %f0;");
    let _ = writeln!(out, "    @!%p2 bra L_MR_CHK1;");
    let _ = writeln!(out, "    mov.f32 %f1, %f0;");
    let _ = writeln!(out, "    mov.u32 %r8, %r7;");
    let _ = writeln!(out, "    mov.f32 %f0, %f2;");
    let _ = writeln!(out, "    mov.u32 %r7, %r9;");
    let _ = writeln!(out, "    bra L_MR_NEXT;");
    let _ = writeln!(out, "L_MR_CHK1:");
    let _ = writeln!(out, "    setp.gt.f32 %p3, %f2, %f1;");
    let _ = writeln!(out, "    @!%p3 bra L_MR_NEXT;");
    let _ = writeln!(out, "    mov.f32 %f1, %f2;");
    let _ = writeln!(out, "    mov.u32 %r8, %r9;");
    let _ = writeln!(out, "L_MR_NEXT:");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 1;");
    let _ = writeln!(out, "    bra L_MR_LOOP;");
    let _ = writeln!(out, "L_MR_SOFT:");
    // 2-way softmax: e0 = 1.0, e1 = exp(best1 - best0)
    let _ = writeln!(out, "    sub.f32 %f3, %f1, %f0;");
    let _ = writeln!(out, "    mul.f32 %f3, %f3, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f4, %f3;");
    let _ = writeln!(out, "    add.f32 %f5, %f4, {};", ptx_f32_hex(1.0));
    let _ = writeln!(out, "    rcp.approx.f32 %f6, %f5;"); // g0
    let _ = writeln!(out, "    mul.f32 %f7, %f4, %f6;"); // g1
    let _ = writeln!(out, "    shl.b32 %r10, %r5, 1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd1, %rd7;");
    let _ = writeln!(out, "    st.global.u32 [%rd8], %r7;");
    let _ = writeln!(out, "    st.global.u32 [%rd8+4], %r8;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd2, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd9], %f6;");
    let _ = writeln!(out, "    st.global.f32 [%rd9+4], %f7;");
    let _ = writeln!(out, "L_MR_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
    out.push('\n');

    // 2. Zero-padding expert gather: x[T, D] + token_ids[count] -> out[count, D]
    let _ = writeln!(out, ".visible .entry strata_rt_moe_gather_expert(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_tok_ids,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_count,");
    let _ = writeln!(out, "    .param .u32 p_dim");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<2>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_tok_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_count];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_dim];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;");
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r0, %r1;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r6;");
    let _ = writeln!(out, "    @%p0 bra L_MG_EXIT;");
    let _ = writeln!(out, "    div.u32 %r7, %r5, %r1;");
    let _ = writeln!(out, "    rem.u32 %r8, %r5, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd3;");
    let _ = writeln!(out, "    ld.global.u32 %r9, [%rd4];");
    let _ = writeln!(out, "    mad.lo.u32 %r10, %r9, %r1, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd6];");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f0;");
    let _ = writeln!(out, "L_MG_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
    out.push('\n');

    // 3. Weighted expert scatter-add: out_acc[tok, d] += gate[slot] * y_exp[slot, d]
    let _ = writeln!(out, ".visible .entry strata_rt_moe_scatter_add_expert(");
    let _ = writeln!(out, "    .param .u64 p_y_exp,");
    let _ = writeln!(out, "    .param .u64 p_tok_ids,");
    let _ = writeln!(out, "    .param .u64 p_gates,");
    let _ = writeln!(out, "    .param .u64 p_out_acc,");
    let _ = writeln!(out, "    .param .u32 p_count,");
    let _ = writeln!(out, "    .param .u32 p_dim");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_y_exp];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_tok_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_gates];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_out_acc];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_count];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_dim];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;");
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r0, %r1;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r6;");
    let _ = writeln!(out, "    @%p0 bra L_MS_EXIT;");
    let _ = writeln!(out, "    div.u32 %r7, %r5, %r1;");
    let _ = writeln!(out, "    rem.u32 %r8, %r5, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    ld.global.u32 %r9, [%rd5];");
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd6];"); // gate
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd0, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd8];"); // y_exp
    let _ = writeln!(out, "    mul.f32 %f2, %f0, %f1;");
    let _ = writeln!(out, "    mad.lo.u32 %r10, %r9, %r1, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd3, %rd9;");
    let _ = writeln!(out, "    atom.global.add.f32 %f3, [%rd10], %f2;");
    let _ = writeln!(out, "L_MS_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
    out.push('\n');

    // 4. MoE backward gather: dy_exp[slot, d] = gate[slot] * dy[tok, d], dgate[slot_pos] = dot(dy[tok], y_exp[slot])
    let _ = writeln!(out, ".visible .entry strata_rt_moe_bwd_expert_gather(");
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_y_exp,");
    let _ = writeln!(out, "    .param .u64 p_tok_ids,");
    let _ = writeln!(out, "    .param .u64 p_gates,");
    let _ = writeln!(out, "    .param .u64 p_route_slots,");
    let _ = writeln!(out, "    .param .u64 p_dy_exp,");
    let _ = writeln!(out, "    .param .u64 p_dgate_all,");
    let _ = writeln!(out, "    .param .u32 p_count,");
    let _ = writeln!(out, "    .param .u32 p_dim");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_y_exp];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_tok_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_gates];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_route_slots];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_dy_exp];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dgate_all];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_count];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_dim];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // slot
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // lane
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_MBG_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd7;");
    let _ = writeln!(out, "    ld.global.u32 %r4, [%rd8];"); // tok
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd8];"); // gate
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd7;");
    let _ = writeln!(out, "    ld.global.u32 %r5, [%rd8];"); // route_slot (tok*2 + k)
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r4, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd0, %rd9;"); // dy[tok]
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r2, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd1, %rd9;"); // y_exp[slot]
    let _ = writeln!(out, "    add.u64 %rd12, %rd5, %rd9;"); // dy_exp[slot]
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r7, %r3;");
    let _ = writeln!(out, "L_MBG_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_MBG_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd10, %rd13;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd14];"); // dy
    let _ = writeln!(out, "    add.u64 %rd14, %rd11, %rd13;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd14];"); // y_exp
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f2, %f3, %f1;");
    let _ = writeln!(out, "    mul.f32 %f4, %f2, %f0;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd12, %rd13;");
    let _ = writeln!(out, "    st.global.f32 [%rd14], %f4;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 32;");
    let _ = writeln!(out, "    bra L_MBG_LOOP;");
    let _ = writeln!(out, "L_MBG_END:");
    emit_warp_sum_f32("%f1", "%f5", out);
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r3, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_MBG_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd6, %rd15;");
    let _ = writeln!(out, "    st.global.f32 [%rd14], %f1;");
    let _ = writeln!(out, "L_MBG_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
    out.push('\n');

    // 5. Router top-2 softmax backward: writes exact dlogits[T, E] (must be zero-filled before launch)
    let _ = writeln!(out, ".visible .entry strata_rt_moe_route_bwd(");
    let _ = writeln!(out, "    .param .u64 p_top_exp,");
    let _ = writeln!(out, "    .param .u64 p_top_gate,");
    let _ = writeln!(out, "    .param .u64 p_dgate,");
    let _ = writeln!(out, "    .param .u64 p_dlogits,");
    let _ = writeln!(out, "    .param .u32 p_rows,");
    let _ = writeln!(out, "    .param .u32 p_experts");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_top_exp];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_top_gate];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_dgate];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dlogits];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_rows];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_experts];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_MRB_EXIT;");
    let _ = writeln!(out, "    shl.b32 %r6, %r5, 1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd4;");
    let _ = writeln!(out, "    ld.global.u32 %r7, [%rd5];"); // e0
    let _ = writeln!(out, "    ld.global.u32 %r8, [%rd5+4];"); // e1
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd5];"); // g0
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd5+4];"); // g1
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd5];"); // dg0
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd5+4];"); // dg1
    let _ = writeln!(out, "    mul.f32 %f4, %f0, %f2;");
    let _ = writeln!(out, "    fma.rn.f32 %f4, %f1, %f3, %f4;"); // dot = g0*dg0 + g1*dg1
    let _ = writeln!(out, "    sub.f32 %f5, %f2, %f4;");
    let _ = writeln!(out, "    mul.f32 %f5, %f0, %f5;"); // dl0
    let _ = writeln!(out, "    sub.f32 %f6, %f3, %f4;");
    let _ = writeln!(out, "    mul.f32 %f6, %f1, %f6;"); // dl1
    let _ = writeln!(out, "    mul.lo.u32 %r9, %r5, %r1;");
    let _ = writeln!(out, "    add.u32 %r10, %r9, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd6;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f5;");
    let _ = writeln!(out, "    add.u32 %r11, %r9, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd3, %rd8;");
    let _ = writeln!(out, "    st.global.f32 [%rd9], %f6;");
    let _ = writeln!(out, "L_MRB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_reduce_row(out: &mut String) {
    let neg_inf = ptx_f32_hex(-1e30_f32);
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_reduce_row(");
    let _ = writeln!(out, "    .param .u64 p_in,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_rows,");
    let _ = writeln!(out, "    .param .u32 p_cols,");
    let _ = writeln!(out, "    .param .u32 p_kind");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<8>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_rows];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_cols];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_kind];");
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_RR_EXIT;");
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r3, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 1;"); // kind==1 -> max
    let _ = writeln!(out, "    selp.f32 %f0, {neg_inf}, {zero_hex}, %p1;");
    let _ = writeln!(out, "    mov.u32 %r6, %r4;");
    let _ = writeln!(out, "L_RR_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r6, %r1;");
    let _ = writeln!(out, "    @%p2 bra L_RR_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd3, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd5];");
    let _ = writeln!(out, "    add.f32 %f2, %f0, %f1;");
    let _ = writeln!(out, "    max.f32 %f3, %f0, %f1;");
    let _ = writeln!(out, "    selp.f32 %f0, %f3, %f2, %p1;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 32;");
    let _ = writeln!(out, "    bra L_RR_LOOP;");
    let _ = writeln!(out, "L_RR_RED:");
    let _ = writeln!(out, "    @%p1 bra L_RR_MAX;");
    emit_warp_sum_f32("%f0", "%f4", out);
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r2, 2;"); // mean
    let _ = writeln!(out, "    @!%p3 bra L_RR_ST;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f5, %r1;");
    let _ = writeln!(out, "    div.rn.f32 %f0, %f0, %f5;");
    let _ = writeln!(out, "    bra L_RR_ST;");
    let _ = writeln!(out, "L_RR_MAX:");
    emit_warp_max_f32("%f0", "%f4", out);
    let _ = writeln!(out, "L_RR_ST:");
    let _ = writeln!(out, "    setp.eq.u32 %p4, %r4, 0;");
    let _ = writeln!(out, "    @!%p4 bra L_RR_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd6;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f0;");
    let _ = writeln!(out, "L_RR_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
