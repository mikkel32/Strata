use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;

/// Emit general N-D GPU runtime PTX kernels so `strata-runtime::executor` executes ALL 31
/// `strata_ir::Op` variants 100% natively in GPU VRAM with zero CPU fallback:
/// - `strata_rt_batched_gemm_f32` (arbitrary 3D/4D/N-D batched matmul)
/// - `strata_rt_reduce_nd` (arbitrary N-D sum / max / mean along any axis)
/// - `strata_rt_transpose_nd` (arbitrary N-D `(dim0, dim1)` swap via 5-factor decomposition)
/// - `strata_rt_broadcast_nd` (arbitrary N-D broadcast via shape/stride buffers)
/// - `strata_rt_slice_nd` / `strata_rt_concat_nd` (arbitrary N-D slice & concat along any axis)
/// - `strata_rt_gather_nd` / `strata_rt_scatter_add_nd` (arbitrary N-D gather & atomic scatter-add)
/// - `strata_rt_quantize_subbyte_f32` & `strata_rt_quantize_mxfp4_f32` (GPU STE `t1.58`/`u2`/`fp4`)
pub(crate) fn emit_runtime_nd_kernels(out: &mut String) {
    emit_batched_gemm_f32(out);
    out.push('\n');
    emit_reduce_nd(out);
    out.push('\n');
    emit_transpose_nd(out);
    out.push('\n');
    emit_broadcast_nd(out);
    out.push('\n');
    emit_slice_nd(out);
    out.push('\n');
    emit_concat_nd(out);
    out.push('\n');
    emit_gather_nd(out);
    out.push('\n');
    emit_scatter_add_nd(out);
    out.push('\n');
    emit_quantize_subbyte_f32(out);
    out.push('\n');
    emit_quantize_mxfp4_f32(out);
    out.push('\n');
    emit_round_bf16_f32(out);
}

/// 16x16 SRAM-tiled batched FP32 GEMM: `C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]`.
/// Grid: `(ceil(N/16), ceil(M/16), batch)`, Block: `(16, 16, 1)`.
fn emit_batched_gemm_f32(out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_batched_gemm_f32(");
    let _ = writeln!(out, "    .param .u64 p_a,");
    let _ = writeln!(out, "    .param .u64 p_b,");
    let _ = writeln!(out, "    .param .u64 p_c,");
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<22>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 sm_a[256];");
    let _ = writeln!(out, "    .shared .align 16 .f32 sm_b[256];");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_c];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.z;"); // batch
    let _ = writeln!(out, "    mul.lo.u32 %r4, %r0, %r1;"); // M*K
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r3, %r4;");
    let _ = writeln!(out, "    shl.b64 %rd3, %rd3, 2;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd3;");
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r1, %r2;"); // K*N
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r3, %r5;");
    let _ = writeln!(out, "    shl.b64 %rd4, %rd4, 2;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd4;");
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r0, %r2;"); // M*N
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r3, %r6;");
    let _ = writeln!(out, "    shl.b64 %rd5, %rd5, 2;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd5;");
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;"); // tx
    let _ = writeln!(out, "    mov.u32 %r8, %tid.y;"); // ty
    let _ = writeln!(out, "    mov.u32 %r9, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r9, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r10, %r9, %r7;"); // col
    let _ = writeln!(out, "    mov.u32 %r11, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r11, %r11, 4;");
    let _ = writeln!(out, "    add.u32 %r12, %r11, %r8;"); // row
    let _ = writeln!(out, "    mov.u64 %rd6, sm_a;");
    let _ = writeln!(out, "    mov.u64 %rd7, sm_b;");
    let _ = writeln!(out, "    shl.b32 %r13, %r8, 4;");
    let _ = writeln!(out, "    add.u32 %r14, %r13, %r7;"); // ty*16 + tx
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd6, %rd8;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd8;");
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    mov.u32 %r15, 0;"); // k0
    let _ = writeln!(out, "L_BG_K:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r15, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_BG_DONE;");
    let _ = writeln!(out, "    add.u32 %r16, %r15, %r7;"); // ak
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r12, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r16, %r1;");
    let _ = writeln!(out, "    and.pred %p3, %p1, %p2;");
    let _ = writeln!(out, "    mov.f32 %f1, {zero};");
    let _ = writeln!(out, "    mad.lo.u32 %r17, %r12, %r1, %r16;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd0, %rd11;");
    let _ = writeln!(out, "    @%p3 ld.global.f32 %f1, [%rd11];");
    let _ = writeln!(out, "    st.shared.f32 [%rd9], %f1;");
    let _ = writeln!(out, "    add.u32 %r18, %r15, %r8;"); // bk
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r18, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r10, %r2;");
    let _ = writeln!(out, "    and.pred %p3, %p1, %p2;");
    let _ = writeln!(out, "    mov.f32 %f2, {zero};");
    let _ = writeln!(out, "    mad.lo.u32 %r19, %r18, %r2, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r19, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd1, %rd12;");
    let _ = writeln!(out, "    @%p3 ld.global.f32 %f2, [%rd12];");
    let _ = writeln!(out, "    st.shared.f32 [%rd10], %f2;");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    mov.u32 %r20, 0;");
    let _ = writeln!(out, "L_BG_IN:");
    let _ = writeln!(out, "    setp.ge.u32 %p4, %r20, 16;");
    let _ = writeln!(out, "    @%p4 bra L_BG_NEXT;");
    let _ = writeln!(out, "    add.u32 %r21, %r13, %r20;");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r21, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd13;");
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd13];");
    let _ = writeln!(out, "    shl.b32 %r21, %r20, 4;");
    let _ = writeln!(out, "    add.u32 %r21, %r21, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r21, 4;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd7, %rd14;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd14];");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f3, %f4, %f0;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, 1;");
    let _ = writeln!(out, "    bra L_BG_IN;");
    let _ = writeln!(out, "L_BG_NEXT:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r15, %r15, 16;");
    let _ = writeln!(out, "    bra L_BG_K;");
    let _ = writeln!(out, "L_BG_DONE:");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r12, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r10, %r2;");
    let _ = writeln!(out, "    and.pred %p5, %p1, %p2;");
    let _ = writeln!(out, "    @!%p5 bra L_BG_EXIT;");
    let _ = writeln!(out, "    mad.lo.u32 %r21, %r12, %r2, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r21, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd2, %rd15;");
    let _ = writeln!(out, "    st.global.f32 [%rd15], %f0;");
    let _ = writeln!(out, "L_BG_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// General N-D reduction over `[outer, axis_len, inner] -> [outer, 1, inner]`.
/// `kind`: 0=sum, 1=max, 2=mean.
fn emit_reduce_nd(out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let neg_inf = ptx_f32_hex(f32::NEG_INFINITY);
    let _ = writeln!(out, ".visible .entry strata_rt_reduce_nd(");
    let _ = writeln!(out, "    .param .u64 p_src,");
    let _ = writeln!(out, "    .param .u64 p_dst,");
    let _ = writeln!(out, "    .param .u32 p_outer,");
    let _ = writeln!(out, "    .param .u32 p_axis,");
    let _ = writeln!(out, "    .param .u32 p_inner,");
    let _ = writeln!(out, "    .param .u32 p_kind");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<15>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<5>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_src];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_dst];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_outer];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_axis];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_inner];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_kind];");
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r7, %r4, %r5, %r6;"); // out_idx
    let _ = writeln!(out, "    mul.lo.u32 %r8, %r0, %r2;"); // total_out
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r7, %r8;");
    let _ = writeln!(out, "    @%p0 bra L_RND_EXIT;");
    let _ = writeln!(out, "    div.u32 %r9, %r7, %r2;"); // o
    let _ = writeln!(out, "    rem.u32 %r10, %r7, %r2;"); // in_idx
    let _ = writeln!(out, "    mul.lo.u32 %r11, %r9, %r1;"); // o * axis
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r3, 1;"); // is_max
    let _ = writeln!(out, "    selp.f32 %f0, {neg_inf}, {zero}, %p1;");
    let _ = writeln!(out, "    mov.u32 %r12, 0;");
    let _ = writeln!(out, "L_RND_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r12, %r1;");
    let _ = writeln!(out, "    @%p2 bra L_RND_FIN;");
    let _ = writeln!(out, "    add.u32 %r13, %r11, %r12;");
    let _ = writeln!(out, "    mad.lo.u32 %r14, %r13, %r2, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd3];");
    let _ = writeln!(out, "    add.f32 %f2, %f0, %f1;");
    let _ = writeln!(out, "    max.f32 %f3, %f0, %f1;");
    let _ = writeln!(out, "    selp.f32 %f0, %f3, %f2, %p1;");
    let _ = writeln!(out, "    add.u32 %r12, %r12, 1;");
    let _ = writeln!(out, "    bra L_RND_LOOP;");
    let _ = writeln!(out, "L_RND_FIN:");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r3, 2;");
    let _ = writeln!(out, "    @!%p3 bra L_RND_ST;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f4, %r1;");
    let _ = writeln!(out, "    div.rn.f32 %f0, %f0, %f4;");
    let _ = writeln!(out, "L_RND_ST:");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd5], %f0;");
    let _ = writeln!(out, "L_RND_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// General N-D `(dim0, dim1)` swap via exact 5-factor decomposition:
/// `[outer, d0, mid, d1, inner] -> [outer, d1, mid, d0, inner]` on `.b32`.
fn emit_transpose_nd(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_transpose_nd(");
    let _ = writeln!(out, "    .param .u64 p_src,");
    let _ = writeln!(out, "    .param .u64 p_dst,");
    let _ = writeln!(out, "    .param .u32 p_outer,");
    let _ = writeln!(out, "    .param .u32 p_d0,");
    let _ = writeln!(out, "    .param .u32 p_mid,");
    let _ = writeln!(out, "    .param .u32 p_d1,");
    let _ = writeln!(out, "    .param .u32 p_inner");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<20>;");
    let _ = writeln!(out, "    .reg .b32 %rb<2>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_src];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_dst];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_outer];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d0];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_mid];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_d1];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_inner];");
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r0, %r1;");
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r5, %r2;");
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r5, %r3;");
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r5, %r4;"); // total
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r7, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r8, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r9, %r6, %r7, %r8;"); // out_idx
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r9, %r5;");
    let _ = writeln!(out, "    @%p0 bra L_TND_EXIT;");
    let _ = writeln!(out, "    rem.u32 %r10, %r9, %r4;"); // i_in
    let _ = writeln!(out, "    div.u32 %r11, %r9, %r4;");
    let _ = writeln!(out, "    rem.u32 %r12, %r11, %r1;"); // c0
    let _ = writeln!(out, "    div.u32 %r11, %r11, %r1;");
    let _ = writeln!(out, "    rem.u32 %r13, %r11, %r2;"); // c_mid
    let _ = writeln!(out, "    div.u32 %r11, %r11, %r2;");
    let _ = writeln!(out, "    rem.u32 %r14, %r11, %r3;"); // c1
    let _ = writeln!(out, "    div.u32 %r15, %r11, %r3;"); // c_out
    // src_idx = ((((c_out * d0 + c0) * mid + c_mid) * d1 + c1) * inner) + i_in
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r15, %r1, %r12;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r2, %r13;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r3, %r14;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r4, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r16, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.b32 %rb0, [%rd3];");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.b32 [%rd5], %rb0;");
    let _ = writeln!(out, "L_TND_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// General N-D broadcast on `.b32`. `p_meta` packs `[out_shape[0..rank], in_strides[0..rank]]`.
fn emit_broadcast_nd(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_broadcast_nd(");
    let _ = writeln!(out, "    .param .u64 p_src,");
    let _ = writeln!(out, "    .param .u64 p_dst,");
    let _ = writeln!(out, "    .param .u64 p_meta,");
    let _ = writeln!(out, "    .param .u32 p_total,");
    let _ = writeln!(out, "    .param .u32 p_rank");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .b32 %rb<2>;");
    let _ = writeln!(out, "    .reg .u64 %rd<9>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_src];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_dst];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_meta];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_total];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_rank];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;"); // out_idx
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_BC_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r6, %r5;"); // rem_idx
    let _ = writeln!(out, "    mov.u32 %r7, 0;"); // src_idx
    let _ = writeln!(out, "    mov.u32 %r8, %r1;"); // d = rank
    let _ = writeln!(out, "L_BC_DIM:");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r8, 0;");
    let _ = writeln!(out, "    @%p1 bra L_BC_IO;");
    let _ = writeln!(out, "    sub.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd2, %rd3;");
    let _ = writeln!(out, "    ld.global.u32 %r9, [%rd4];"); // out_shape[d]
    let _ = writeln!(out, "    add.u32 %r10, %r8, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd5;");
    let _ = writeln!(out, "    ld.global.u32 %r11, [%rd5];"); // in_stride[d]
    let _ = writeln!(out, "    rem.u32 %r12, %r6, %r9;");
    let _ = writeln!(out, "    div.u32 %r6, %r6, %r9;");
    let _ = writeln!(out, "    mad.lo.u32 %r7, %r12, %r11, %r7;");
    let _ = writeln!(out, "    bra L_BC_DIM;");
    let _ = writeln!(out, "L_BC_IO:");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd6;");
    let _ = writeln!(out, "    ld.global.b32 %rb0, [%rd6];");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd1, %rd7;");
    let _ = writeln!(out, "    st.global.b32 [%rd8], %rb0;");
    let _ = writeln!(out, "L_BC_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// General N-D slice `[outer, in_ax, inner] -> [outer, out_ax, inner]` starting at `start` (`.b32`).
fn emit_slice_nd(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_slice_nd(");
    let _ = writeln!(out, "    .param .u64 p_src,");
    let _ = writeln!(out, "    .param .u64 p_dst,");
    let _ = writeln!(out, "    .param .u32 p_outer,");
    let _ = writeln!(out, "    .param .u32 p_in_ax,");
    let _ = writeln!(out, "    .param .u32 p_out_ax,");
    let _ = writeln!(out, "    .param .u32 p_inner,");
    let _ = writeln!(out, "    .param .u32 p_start");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .b32 %rb<2>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_src];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_dst];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_outer];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_in_ax];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_out_ax];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_inner];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_start];");
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r0, %r2;");
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r5, %r3;");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r7, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r8, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r9, %r6, %r7, %r8;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r9, %r5;");
    let _ = writeln!(out, "    @%p0 bra L_SL_EXIT;");
    let _ = writeln!(out, "    rem.u32 %r10, %r9, %r3;"); // i_in
    let _ = writeln!(out, "    div.u32 %r11, %r9, %r3;");
    let _ = writeln!(out, "    rem.u32 %r12, %r11, %r2;"); // ax_out
    let _ = writeln!(out, "    div.u32 %r13, %r11, %r2;"); // o
    let _ = writeln!(out, "    add.u32 %r14, %r12, %r4;"); // ax_in
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r13, %r1, %r14;");
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r15, %r3, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r15, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.b32 %rb0, [%rd3];");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.b32 [%rd5], %rb0;");
    let _ = writeln!(out, "L_SL_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// General N-D concat `[outer, lhs_ax, inner] ++ [outer, rhs_ax, inner]` on `.b32`.
fn emit_concat_nd(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_concat_nd(");
    let _ = writeln!(out, "    .param .u64 p_lhs,");
    let _ = writeln!(out, "    .param .u64 p_rhs,");
    let _ = writeln!(out, "    .param .u64 p_dst,");
    let _ = writeln!(out, "    .param .u32 p_outer,");
    let _ = writeln!(out, "    .param .u32 p_lhs_ax,");
    let _ = writeln!(out, "    .param .u32 p_rhs_ax,");
    let _ = writeln!(out, "    .param .u32 p_inner");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<18>;");
    let _ = writeln!(out, "    .reg .b32 %rb<2>;");
    let _ = writeln!(out, "    .reg .u64 %rd<7>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_lhs];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_rhs];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_dst];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_outer];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_lhs_ax];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_rhs_ax];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_inner];");
    let _ = writeln!(out, "    add.u32 %r4, %r1, %r2;"); // out_ax
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r0, %r4;");
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r5, %r3;");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r7, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r8, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r9, %r6, %r7, %r8;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r9, %r5;");
    let _ = writeln!(out, "    @%p0 bra L_CC_EXIT;");
    let _ = writeln!(out, "    rem.u32 %r10, %r9, %r3;"); // i_in
    let _ = writeln!(out, "    div.u32 %r11, %r9, %r3;");
    let _ = writeln!(out, "    rem.u32 %r12, %r11, %r4;"); // ax
    let _ = writeln!(out, "    div.u32 %r13, %r11, %r4;"); // o
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r12, %r1;");
    let _ = writeln!(out, "    @!%p1 bra L_CC_RHS;");
    let _ = writeln!(out, "    mad.lo.u32 %r14, %r13, %r1, %r12;");
    let _ = writeln!(out, "    mad.lo.u32 %r14, %r14, %r3, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd3;");
    let _ = writeln!(out, "    ld.global.b32 %rb0, [%rd4];");
    let _ = writeln!(out, "    bra L_CC_ST;");
    let _ = writeln!(out, "L_CC_RHS:");
    let _ = writeln!(out, "    sub.u32 %r15, %r12, %r1;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r13, %r2, %r15;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r3, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r16, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd3;");
    let _ = writeln!(out, "    ld.global.b32 %rb0, [%rd4];");
    let _ = writeln!(out, "L_CC_ST:");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd5;");
    let _ = writeln!(out, "    st.global.b32 [%rd6], %rb0;");
    let _ = writeln!(out, "L_CC_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// General N-D gather along any axis (`[outer, src_ax, inner]` indexed by `idx[idx_len]`).
fn emit_gather_nd(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_gather_nd(");
    let _ = writeln!(out, "    .param .u64 p_src,");
    let _ = writeln!(out, "    .param .u64 p_idx,");
    let _ = writeln!(out, "    .param .u64 p_dst,");
    let _ = writeln!(out, "    .param .u32 p_outer,");
    let _ = writeln!(out, "    .param .u32 p_src_ax,");
    let _ = writeln!(out, "    .param .u32 p_idx_len,");
    let _ = writeln!(out, "    .param .u32 p_inner");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .b32 %rb<2>;");
    let _ = writeln!(out, "    .reg .u64 %rd<9>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_src];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_idx];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_dst];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_outer];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_src_ax];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_idx_len];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_inner];");
    let _ = writeln!(out, "    mul.lo.u32 %r4, %r0, %r2;");
    let _ = writeln!(out, "    mul.lo.u32 %r4, %r4, %r3;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r8, %r5, %r6, %r7;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r4;");
    let _ = writeln!(out, "    @%p0 bra L_GND_EXIT;");
    let _ = writeln!(out, "    rem.u32 %r9, %r8, %r3;"); // i_in
    let _ = writeln!(out, "    div.u32 %r10, %r8, %r3;");
    let _ = writeln!(out, "    rem.u32 %r11, %r10, %r2;"); // k
    let _ = writeln!(out, "    div.u32 %r12, %r10, %r2;"); // o
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd3;");
    let _ = writeln!(out, "    ld.global.u32 %r13, [%rd4];"); // idx[k]
    let _ = writeln!(out, "    mad.lo.u32 %r14, %r12, %r1, %r13;");
    let _ = writeln!(out, "    mad.lo.u32 %r14, %r14, %r3, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    ld.global.b32 %rb0, [%rd6];");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd7;");
    let _ = writeln!(out, "    st.global.b32 [%rd8], %rb0;");
    let _ = writeln!(out, "L_GND_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// General N-D atomic scatter-add along any axis into pre-initialized `dst`.
fn emit_scatter_add_nd(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_scatter_add_nd(");
    let _ = writeln!(out, "    .param .u64 p_src,");
    let _ = writeln!(out, "    .param .u64 p_idx,");
    let _ = writeln!(out, "    .param .u64 p_dst,");
    let _ = writeln!(out, "    .param .u32 p_outer,");
    let _ = writeln!(out, "    .param .u32 p_dst_ax,");
    let _ = writeln!(out, "    .param .u32 p_idx_len,");
    let _ = writeln!(out, "    .param .u32 p_inner");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<9>;");
    let _ = writeln!(out, "    .reg .f32 %f<3>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_src];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_idx];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_dst];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_outer];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_dst_ax];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_idx_len];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_inner];");
    let _ = writeln!(out, "    mul.lo.u32 %r4, %r0, %r2;");
    let _ = writeln!(out, "    mul.lo.u32 %r4, %r4, %r3;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r8, %r5, %r6, %r7;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r4;");
    let _ = writeln!(out, "    @%p0 bra L_SND_EXIT;");
    let _ = writeln!(out, "    rem.u32 %r9, %r8, %r3;"); // i_in
    let _ = writeln!(out, "    div.u32 %r10, %r8, %r3;");
    let _ = writeln!(out, "    rem.u32 %r11, %r10, %r2;"); // k
    let _ = writeln!(out, "    div.u32 %r12, %r10, %r2;"); // o
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd3;");
    let _ = writeln!(out, "    ld.global.u32 %r13, [%rd4];"); // idx[k]
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd6];");
    let _ = writeln!(out, "    mad.lo.u32 %r14, %r12, %r1, %r13;");
    let _ = writeln!(out, "    mad.lo.u32 %r14, %r14, %r3, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd7;");
    let _ = writeln!(out, "    atom.global.add.f32 %f1, [%rd8], %f0;");
    let _ = writeln!(out, "L_SND_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// GPU STE quantize+dequantize in `f32`: `mode=0` (`t1.58`), `mode=1` (`u2`).
fn emit_quantize_subbyte_f32(out: &mut String) {
    let p05 = ptx_f32_hex(0.5);
    let n05 = ptx_f32_hex(-0.5);
    let p1 = ptx_f32_hex(1.0);
    let n1 = ptx_f32_hex(-1.0);
    let p3 = ptx_f32_hex(3.0);
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_quantize_subbyte_f32(");
    let _ = writeln!(out, "    .param .u64 p_src,");
    let _ = writeln!(out, "    .param .u64 p_dst,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_mode");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_src];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_dst];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_mode];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_QSB_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd3];");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r1, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_QSB_U2;");
    // t1.58 exact threshold
    let _ = writeln!(out, "    setp.ge.f32 %p2, %f0, {p05};");
    let _ = writeln!(out, "    setp.le.f32 %p3, %f0, {n05};");
    let _ = writeln!(out, "    selp.f32 %f1, {p1}, {zero}, %p2;");
    let _ = writeln!(out, "    selp.f32 %f1, {n1}, %f1, %p3;");
    let _ = writeln!(out, "    bra L_QSB_ST;");
    let _ = writeln!(out, "L_QSB_U2:");
    let _ = writeln!(out, "    max.f32 %f2, %f0, {zero};");
    let _ = writeln!(out, "    min.f32 %f2, %f2, {p3};");
    let _ = writeln!(out, "    add.f32 %f2, %f2, {p05};");
    let _ = writeln!(out, "    cvt.rzi.u32.f32 %r6, %f2;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f1, %r6;");
    let _ = writeln!(out, "L_QSB_ST:");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd2;");
    let _ = writeln!(out, "    st.global.f32 [%rd4], %f1;");
    let _ = writeln!(out, "L_QSB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// GPU MXFP4 (E2M1, 16-element block scale) quantize+dequantize in `f32`, 1 thread per 16-elem block.
fn emit_quantize_mxfp4_f32(out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let one = ptx_f32_hex(1.0);
    let inv6 = ptx_f32_hex(1.0 / 6.0);
    let inf = ptx_f32_hex(f32::INFINITY);
    let e2m1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let _ = writeln!(out, ".visible .entry strata_rt_quantize_mxfp4_f32(");
    let _ = writeln!(out, "    .param .u64 p_src,");
    let _ = writeln!(out, "    .param .u64 p_dst,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_src];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_dst];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;"); // blk
    let _ = writeln!(out, "    shl.b32 %r5, %r4, 4;"); // base = blk * 16
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_FP4_EXIT;");
    let _ = writeln!(out, "    add.u32 %r6, %r5, 16;");
    let _ = writeln!(out, "    min.u32 %r6, %r6, %r0;"); // end
    let _ = writeln!(out, "    mov.f32 %f0, {zero};"); // max_abs
    let _ = writeln!(out, "    mov.u32 %r7, %r5;");
    let _ = writeln!(out, "L_FP4_MAX:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r7, %r6;");
    let _ = writeln!(out, "    @%p1 bra L_FP4_SC;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd3];");
    let _ = writeln!(out, "    abs.f32 %f1, %f1;");
    let _ = writeln!(out, "    max.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 1;");
    let _ = writeln!(out, "    bra L_FP4_MAX;");
    let _ = writeln!(out, "L_FP4_SC:");
    let _ = writeln!(out, "    setp.gt.f32 %p2, %f0, {zero};");
    let _ = writeln!(out, "    mul.f32 %f2, %f0, {inv6};");
    let _ = writeln!(out, "    selp.f32 %f2, %f2, {one}, %p2;"); // scale
    let _ = writeln!(out, "    mov.u32 %r7, %r5;");
    let _ = writeln!(out, "L_FP4_Q:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r7, %r6;");
    let _ = writeln!(out, "    @%p1 bra L_FP4_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd3];");
    let _ = writeln!(out, "    div.rn.f32 %f3, %f1, %f2;"); // norm
    let _ = writeln!(out, "    setp.lt.f32 %p3, %f3, {zero};"); // is_neg
    let _ = writeln!(out, "    abs.f32 %f4, %f3;"); // mag
    let _ = writeln!(out, "    mov.f32 %f5, {zero};"); // best_mag
    let _ = writeln!(out, "    mov.f32 %f6, {inf};"); // best_err
    for &cand in &e2m1 {
        let ch = ptx_f32_hex(cand);
        let _ = writeln!(out, "    sub.f32 %f7, %f4, {ch};");
        let _ = writeln!(out, "    abs.f32 %f7, %f7;");
        let _ = writeln!(out, "    setp.lt.f32 %p4, %f7, %f6;");
        let _ = writeln!(out, "    selp.f32 %f6, %f7, %f6, %p4;");
        let _ = writeln!(out, "    selp.f32 %f5, {ch}, %f5, %p4;");
    }
    let _ = writeln!(out, "    neg.f32 %f8, %f5;");
    let _ = writeln!(out, "    selp.f32 %f9, %f8, %f5, %p3;");
    let _ = writeln!(out, "    mul.f32 %f9, %f9, %f2;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd2;");
    let _ = writeln!(out, "    st.global.f32 [%rd4], %f9;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 1;");
    let _ = writeln!(out, "    bra L_FP4_Q;");
    let _ = writeln!(out, "L_FP4_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Bit-exact IEEE-754 RNE `f32 -> bf16 -> f32` rounding on GPU (works identically on sm_75/80/90).
fn emit_round_bf16_f32(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_round_bf16_f32(");
    let _ = writeln!(out, "    .param .u64 p_in,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_RBF_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.u32 %r5, [%rd3];");
    let _ = writeln!(out, "    and.b32 %r6, %r5, 0x7F800000;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r6, 0x7F800000;");
    let _ = writeln!(out, "    shr.u32 %r7, %r5, 16;");
    let _ = writeln!(out, "    and.b32 %r7, %r7, 1;");
    let _ = writeln!(out, "    add.u32 %r8, %r7, 0x7FFF;");
    let _ = writeln!(out, "    add.u32 %r9, %r5, %r8;");
    let _ = writeln!(out, "    and.b32 %r9, %r9, 0xFFFF0000;");
    let _ = writeln!(out, "    and.b32 %r10, %r5, 0xFFFF0000;");
    let _ = writeln!(out, "    selp.u32 %r11, %r10, %r9, %p1;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd2;");
    let _ = writeln!(out, "    st.global.u32 [%rd4], %r11;");
    let _ = writeln!(out, "L_RBF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
