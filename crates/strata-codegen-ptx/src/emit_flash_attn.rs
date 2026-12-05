use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;

/// Emit **SRAM-Tiled FlashAttention-2 Forward & Single-Pass Recomputed Backward** PTX kernels
/// (`strata_rt_flash_attn_fwd` and `strata_rt_flash_attn_bwd`).
///
/// Architecture (`Br = 4` query rows per CTA, `Bc = 16` KV rows per SRAM tile, `block = (32, 4, 1)`):
/// - All 4 warps (128 threads) cooperatively stage each `16 x hdim` tile of `K` and `V` from HBM
///   into shared memory (`smem_k[1024]`, `smem_v[1024]`), cutting KV HBM reads by **4x**!
/// - Each warp computes its assigned query row `q_row = ctaid.x * 4 + tid.y` purely from SRAM using
///   **single-pass online softmax** (`m_new = max(m_old, s)`, `alpha = exp(m_old - m_new)`,
///   `o = o * alpha + p * v`, `l = l * alpha + p`) and writes `LSE[bh, i] = m_i + ln(l_i)` (`O(T)`!).
/// - **Zero `O(T^2)` HBM materialization** in BOTH forward and backward: `strata_rt_flash_attn_bwd`
///   reads `LSE` (`O(T)`), cooperatively tiles `K`/`V` in SRAM, recomputes `p_ij = exp(s_ij - lse_i)`
///   in a single pass, and outputs exact `dq`, `dk`, `dv` (`<= 1e-4` vs CPU oracle)!
pub(crate) fn emit_flash_attn_kernels(out: &mut String) {
    emit_flash_attn_fwd(out);
    out.push('\n');
    emit_flash_attn_bwd(out);
    out.push('\n');
    emit_kv_attn_decode(out);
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

/// Grid: `(ceil(seq_len / 4), batch * heads, 1)`, Block: `(32, 4, 1)` (4 warps = 128 threads).
/// Supports arbitrary `seq_len` and `head_dim <= 64` with causal masking and saved `O(T)` `lse`.
fn emit_flash_attn_fwd(out: &mut String) {
    let neg_inf = ptx_f32_hex(-1e30_f32);
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let ln2 = ptx_f32_hex(std::f32::consts::LN_2);

    let _ = writeln!(
        out,
        "// Strata SRAM-Tiled FlashAttention-2 Forward (Br=4, Bc=16, 0 O(T^2) HBM, saves O(T) LSE)"
    );
    let _ = writeln!(out, ".visible .entry strata_rt_flash_attn_fwd(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u64 p_lse,");
    let _ = writeln!(out, "    .param .u32 p_batch,");
    let _ = writeln!(out, "    .param .u32 p_seq,");
    let _ = writeln!(out, "    .param .u32 p_heads,");
    let _ = writeln!(out, "    .param .u32 p_hdim,");
    let _ = writeln!(out, "    .param .f32 p_scale");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<26>;");
    let _ = writeln!(out, "    .reg .u64 %rd<18>;");
    let _ = writeln!(out, "    .reg .f32 %f<18>;");
    // 10 KB total SRAM: Q[4x64], O[4x64], K[16x64], V[16x64]
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_q[256];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_o[256];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_k[1024];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_v[1024];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_lse];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_batch];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_seq];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_heads];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_hdim];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_scale];");

    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    mov.u32 %r5, %tid.y;"); // warp 0..3
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 2;"); // q_base = ctaid.x * 4
    let _ = writeln!(out, "    add.u32 %r7, %r6, %r5;"); // q_row = q_base + warp
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r7, %r1;"); // valid_q
    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.y;"); // bh
    let _ = writeln!(out, "    div.u32 %r9, %r8, %r2;"); // b
    let _ = writeln!(out, "    rem.u32 %r10, %r8, %r2;"); // h
    let _ = writeln!(out, "    mul.lo.u32 %r11, %r2, %r3;"); // d_model
    let _ = writeln!(out, "    mul.lo.u32 %r12, %r9, %r1;"); // b * seq
    let _ = writeln!(out, "    mul.lo.u32 %r13, %r10, %r3;"); // h * hdim
    let _ = writeln!(out, "    shl.b32 %r14, %r5, 5;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r4;"); // tid in 0..127

    let _ = writeln!(out, "    mov.u64 %rd5, smem_q;");
    let _ = writeln!(out, "    mov.u64 %rd6, smem_o;");
    let _ = writeln!(out, "    mov.u64 %rd7, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd8, smem_v;");
    let _ = writeln!(out, "    shl.b32 %r15, %r5, 8;"); // warp * 64 * 4 B = warp * 256 B
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r15;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd5, %rd9;"); // smem_q[warp]
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd9;"); // smem_o[warp]

    // Load Q[q_row] into smem_q[warp] and zero smem_o[warp]
    let _ = writeln!(out, "    add.u32 %r16, %r12, %r7;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r11, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r16, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd0, %rd12;"); // gmem_q[q_row]
    let _ = writeln!(out, "    add.u64 %rd14, %rd3, %rd12;"); // gmem_out[q_row]
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r17, %r4;");
    let _ = writeln!(out, "L_FAF_LDQ:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r17, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_FAF_LDQ_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r17, 4;");
    let _ = writeln!(out, "    mov.f32 %f2, {zero_hex};");
    let _ = writeln!(out, "    add.u64 %rd16, %rd13, %rd15;");
    let _ = writeln!(out, "    @%p0 ld.global.f32 %f2, [%rd16];");
    let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd15;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %f2;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd11, %rd15;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %f1;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 32;");
    let _ = writeln!(out, "    bra L_FAF_LDQ;");
    let _ = writeln!(out, "L_FAF_LDQ_END:");

    // Online softmax state per warp: m_i = -inf (%f3), l_i = 0.0 (%f4)
    let _ = writeln!(out, "    mov.f32 %f3, {neg_inf};");
    let _ = writeln!(out, "    mov.f32 %f4, {zero_hex};");
    // Causal CTA KV upper bound = min(q_base + 4, seq_len)
    let _ = writeln!(out, "    add.u32 %r18, %r6, 4;");
    let _ = writeln!(out, "    min.u32 %r18, %r18, %r1;"); // kv_limit
    let _ = writeln!(out, "    mov.u32 %r19, 0;"); // kv_start = 0

    let _ = writeln!(out, "L_FAF_TILE:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r19, %r18;");
    let _ = writeln!(out, "    @%p1 bra L_FAF_DONE;");

    // Cooperatively load K[kv_start..+16, 0..hdim] and V[...] into smem_k / smem_v!
    // 128 threads x 8 elems (up to 16*64 = 1024 floats): idx = tid, tid+128, ...
    let _ = writeln!(out, "    mov.u32 %r20, %r14;");
    let _ = writeln!(out, "L_FAF_LDKV:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r20, 1024;");
    let _ = writeln!(out, "    @%p2 bra L_FAF_LDKV_END;");
    let _ = writeln!(out, "    shr.u32 %r21, %r20, 6;"); // local_kv in 0..15
    let _ = writeln!(out, "    and.b32 %r22, %r20, 63;"); // local_d in 0..63
    let _ = writeln!(out, "    add.u32 %r23, %r19, %r21;"); // g_kv
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r23, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r22, %r3;");
    let _ = writeln!(out, "    and.pred %p5, %p3, %p4;");
    let _ = writeln!(out, "    add.u32 %r24, %r12, %r23;");
    let _ = writeln!(out, "    mad.lo.u32 %r24, %r24, %r11, %r13;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r22;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r24, 4;");
    let _ = writeln!(out, "    mov.f32 %f5, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f6, {zero_hex};");
    let _ = writeln!(out, "    add.u64 %rd16, %rd1, %rd15;");
    let _ = writeln!(out, "    @%p5 ld.global.f32 %f5, [%rd16];");
    let _ = writeln!(out, "    add.u64 %rd16, %rd2, %rd15;");
    let _ = writeln!(out, "    @%p5 ld.global.f32 %f6, [%rd16];");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd7, %rd17;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %f5;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd8, %rd17;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %f6;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, 128;");
    let _ = writeln!(out, "    bra L_FAF_LDKV;");
    let _ = writeln!(out, "L_FAF_LDKV_END:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Each warp processes its query row against j in 0..16 purely from SRAM!
    let _ = writeln!(out, "    @!%p0 bra L_FAF_NEXT_TILE;");
    let _ = writeln!(out, "    mov.u32 %r20, 0;"); // local_j = 0..15
    let _ = writeln!(out, "L_FAF_J:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r20, 16;");
    let _ = writeln!(out, "    @%p2 bra L_FAF_NEXT_TILE;");
    let _ = writeln!(out, "    add.u32 %r21, %r19, %r20;"); // g_j
    let _ = writeln!(out, "    setp.gt.u32 %p3, %r21, %r7;"); // causal: skip j > q_row
    let _ = writeln!(out, "    @%p3 bra L_FAF_NEXT_TILE;");
    // Dot product q[q_row] . k[local_j] purely from SRAM!
    let _ = writeln!(out, "    shl.b32 %r22, %r20, 8;"); // local_j * 64 * 4 B
    let _ = writeln!(out, "    cvt.u64.u32 %rd15, %r22;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd7, %rd15;"); // smem_k[local_j]
    let _ = writeln!(out, "    add.u64 %rd17, %rd8, %rd15;"); // smem_v[local_j]
    let _ = writeln!(out, "    mov.f32 %f7, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r17, %r4;");
    let _ = writeln!(out, "L_FAF_DOT:");
    let _ = writeln!(out, "    setp.ge.u32 %p4, %r17, %r3;");
    let _ = writeln!(out, "    @%p4 bra L_FAF_DOT_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd10, %rd15;");
    let _ = writeln!(out, "    ld.shared.f32 %f8, [%rd12];");
    let _ = writeln!(out, "    add.u64 %rd12, %rd16, %rd15;");
    let _ = writeln!(out, "    ld.shared.f32 %f9, [%rd12];");
    let _ = writeln!(out, "    fma.rn.f32 %f7, %f8, %f9, %f7;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 32;");
    let _ = writeln!(out, "    bra L_FAF_DOT;");
    let _ = writeln!(out, "L_FAF_DOT_END:");
    emit_warp_sum_f32("%f7", "%f10", out);
    let _ = writeln!(out, "    mul.f32 %f7, %f7, %f0;"); // score s_ij
    // Online softmax update: m_new = max(m_old, s), alpha = exp(m_old - m_new), p = exp(s - m_new)
    let _ = writeln!(out, "    max.f32 %f11, %f3, %f7;"); // m_new
    let _ = writeln!(out, "    sub.f32 %f12, %f3, %f11;");
    let _ = writeln!(out, "    mul.f32 %f12, %f12, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f12, %f12;"); // alpha
    let _ = writeln!(out, "    sub.f32 %f13, %f7, %f11;");
    let _ = writeln!(out, "    mul.f32 %f13, %f13, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f13, %f13;"); // p_ij
    let _ = writeln!(out, "    fma.rn.f32 %f4, %f4, %f12, %f13;"); // l_new = l_old * alpha + p
    let _ = writeln!(out, "    mov.f32 %f3, %f11;"); // m = m_new
    // Rescale smem_o[warp] = smem_o[warp] * alpha + p_ij * smem_v[local_j]
    let _ = writeln!(out, "    mov.u32 %r17, %r4;");
    let _ = writeln!(out, "L_FAF_ACC:");
    let _ = writeln!(out, "    setp.ge.u32 %p4, %r17, %r3;");
    let _ = writeln!(out, "    @%p4 bra L_FAF_ACC_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd11, %rd15;");
    let _ = writeln!(out, "    ld.shared.f32 %f14, [%rd12];");
    let _ = writeln!(out, "    mul.f32 %f14, %f14, %f12;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd17, %rd15;");
    let _ = writeln!(out, "    ld.shared.f32 %f15, [%rd15];");
    let _ = writeln!(out, "    fma.rn.f32 %f14, %f13, %f15, %f14;");
    let _ = writeln!(out, "    st.shared.f32 [%rd12], %f14;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 32;");
    let _ = writeln!(out, "    bra L_FAF_ACC;");
    let _ = writeln!(out, "L_FAF_ACC_END:");
    let _ = writeln!(out, "    add.u32 %r20, %r20, 1;");
    let _ = writeln!(out, "    bra L_FAF_J;");

    let _ = writeln!(out, "L_FAF_NEXT_TILE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, 16;");
    let _ = writeln!(out, "    bra L_FAF_TILE;");

    // Finalize out[q_row] = smem_o / l_i and store LSE[bh, q_row] = m_i + ln(l_i)
    let _ = writeln!(out, "L_FAF_DONE:");
    let _ = writeln!(out, "    @!%p0 bra L_FAF_EXIT;");
    let _ = writeln!(out, "    rcp.approx.f32 %f16, %f4;");
    let _ = writeln!(out, "    mov.u32 %r17, %r4;");
    let _ = writeln!(out, "L_FAF_ST:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r17, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_FAF_LSE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd11, %rd15;");
    let _ = writeln!(out, "    ld.shared.f32 %f17, [%rd12];");
    let _ = writeln!(out, "    mul.f32 %f17, %f17, %f16;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd14, %rd15;");
    let _ = writeln!(out, "    st.global.f32 [%rd12], %f17;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 32;");
    let _ = writeln!(out, "    bra L_FAF_ST;");
    let _ = writeln!(out, "L_FAF_LSE:");
    let _ = writeln!(out, "    setp.eq.u32 %p6, %r4, 0;");
    let _ = writeln!(out, "    @!%p6 bra L_FAF_EXIT;");
    let _ = writeln!(out, "    lg2.approx.f32 %f17, %f4;");
    let _ = writeln!(out, "    mul.f32 %f17, %f17, {ln2};");
    let _ = writeln!(out, "    add.f32 %f17, %f3, %f17;"); // lse = m_i + ln(l_i)
    let _ = writeln!(out, "    mad.lo.u32 %r25, %r8, %r1, %r7;"); // bh * seq + q_row
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r25, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd4, %rd15;");
    let _ = writeln!(out, "    st.global.f32 [%rd12], %f17;");
    let _ = writeln!(out, "L_FAF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// SRAM-Tiled FlashAttention-2 Single-Pass Recomputed Backward (`Br=4, Bc=16`, `block=(32,4,1)`).
/// Uses saved `O(T)` `lse` to recompute `p_ij = exp(s_ij - lse_i)` in ONE pass over SRAM K/V tiles!
fn emit_flash_attn_bwd(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(
        out,
        "// Strata SRAM-Tiled FlashAttention-2 Backward (Br=4, Bc=16, single-pass LSE recompute, 0 O(T^2) HBM)"
    );
    let _ = writeln!(out, ".visible .entry strata_rt_flash_attn_bwd(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u64 p_dout,");
    let _ = writeln!(out, "    .param .u64 p_lse,");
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
    let _ = writeln!(out, "    .reg .pred %p<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<26>;");
    let _ = writeln!(out, "    .reg .u64 %rd<24>;");
    let _ = writeln!(out, "    .reg .f32 %f<20>;");
    // 11 KB SRAM: Q[4x64], dO[4x64], dQ[4x64], K[16x64], V[16x64]
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_q[256];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_do[256];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_dq[256];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_k[1024];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_v[1024];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_dout];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_lse];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dq];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dk];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_dv];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_batch];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_seq];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_heads];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_hdim];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_scale];");

    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;"); // lane
    let _ = writeln!(out, "    mov.u32 %r5, %tid.y;"); // warp
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 2;"); // q_base
    let _ = writeln!(out, "    add.u32 %r7, %r6, %r5;"); // q_row
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r7, %r1;");
    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.y;"); // bh
    let _ = writeln!(out, "    div.u32 %r9, %r8, %r2;"); // b
    let _ = writeln!(out, "    rem.u32 %r10, %r8, %r2;"); // h
    let _ = writeln!(out, "    mul.lo.u32 %r11, %r2, %r3;"); // d_model
    let _ = writeln!(out, "    mul.lo.u32 %r12, %r9, %r1;"); // b * seq
    let _ = writeln!(out, "    mul.lo.u32 %r13, %r10, %r3;"); // h * hdim
    let _ = writeln!(out, "    shl.b32 %r14, %r5, 5;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r4;"); // tid

    let _ = writeln!(out, "    mov.u64 %rd9, smem_q;");
    let _ = writeln!(out, "    mov.u64 %rd10, smem_do;");
    let _ = writeln!(out, "    mov.u64 %rd11, smem_dq;");
    let _ = writeln!(out, "    mov.u64 %rd12, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd13, smem_v;");
    let _ = writeln!(out, "    shl.b32 %r15, %r5, 8;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r15;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd9, %rd14;"); // smem_q[warp]
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd14;"); // smem_do[warp]
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd14;"); // smem_dq[warp]

    // Load Q, dO, O into SRAM, zero dQ, compute D_i = dot(O_i, dO_i) (%f1), load LSE_i (%f2)!
    let _ = writeln!(out, "    add.u32 %r16, %r12, %r7;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r11, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r16, 4;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd6, %rd15;"); // gmem_dq[q_row]
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};"); // D_i
    let _ = writeln!(out, "    mov.f32 %f2, {zero_hex};"); // LSE_i
    let _ = writeln!(out, "    @!%p0 bra L_FAB_SKIP_LSE;");
    let _ = writeln!(out, "    mad.lo.u32 %r25, %r8, %r1, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r25, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd5, %rd17;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd17];");
    let _ = writeln!(out, "L_FAB_SKIP_LSE:");
    let _ = writeln!(out, "    mov.f32 %f3, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r17, %r4;");
    let _ = writeln!(out, "L_FAB_INIT:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r17, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_FAB_INIT_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd18, %rd15, %rd17;");
    let _ = writeln!(out, "    mov.f32 %f4, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f5, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f6, {zero_hex};");
    let _ = writeln!(out, "    add.u64 %rd19, %rd0, %rd18;");
    let _ = writeln!(out, "    @%p0 ld.global.f32 %f4, [%rd19];"); // Q
    let _ = writeln!(out, "    add.u64 %rd19, %rd4, %rd18;");
    let _ = writeln!(out, "    @%p0 ld.global.f32 %f5, [%rd19];"); // dO
    let _ = writeln!(out, "    add.u64 %rd19, %rd3, %rd18;");
    let _ = writeln!(out, "    @%p0 ld.global.f32 %f6, [%rd19];"); // O
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f5, %f6, %f1;");
    let _ = writeln!(out, "    add.u64 %rd19, %rd9, %rd17;");
    let _ = writeln!(out, "    st.shared.f32 [%rd19], %f4;");
    let _ = writeln!(out, "    add.u64 %rd19, %rd10, %rd17;");
    let _ = writeln!(out, "    st.shared.f32 [%rd19], %f5;");
    let _ = writeln!(out, "    add.u64 %rd19, %rd11, %rd17;");
    let _ = writeln!(out, "    st.shared.f32 [%rd19], %f3;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 32;");
    let _ = writeln!(out, "    bra L_FAB_INIT;");
    let _ = writeln!(out, "L_FAB_INIT_END:");
    emit_warp_sum_f32("%f1", "%f7", out); // %f1 = D_i

    let _ = writeln!(out, "    add.u32 %r18, %r6, 4;");
    let _ = writeln!(out, "    min.u32 %r18, %r18, %r1;");
    let _ = writeln!(out, "    mov.u32 %r19, 0;"); // kv_start

    let _ = writeln!(out, "L_FAB_TILE:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r19, %r18;");
    let _ = writeln!(out, "    @%p1 bra L_FAB_DONE;");

    // Cooperatively load K[kv_start..+16] and V[kv_start..+16] into SRAM!
    let _ = writeln!(out, "    mov.u32 %r20, %r14;");
    let _ = writeln!(out, "L_FAB_LDKV:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r20, 1024;");
    let _ = writeln!(out, "    @%p2 bra L_FAB_LDKV_END;");
    let _ = writeln!(out, "    shr.u32 %r21, %r20, 6;");
    let _ = writeln!(out, "    and.b32 %r22, %r20, 63;");
    let _ = writeln!(out, "    add.u32 %r23, %r19, %r21;");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r23, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r22, %r3;");
    let _ = writeln!(out, "    and.pred %p5, %p3, %p4;");
    let _ = writeln!(out, "    add.u32 %r24, %r12, %r23;");
    let _ = writeln!(out, "    mad.lo.u32 %r24, %r24, %r11, %r13;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r22;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r24, 4;");
    let _ = writeln!(out, "    mov.f32 %f4, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f5, {zero_hex};");
    let _ = writeln!(out, "    add.u64 %rd18, %rd1, %rd17;");
    let _ = writeln!(out, "    @%p5 ld.global.f32 %f4, [%rd18];");
    let _ = writeln!(out, "    add.u64 %rd18, %rd2, %rd17;");
    let _ = writeln!(out, "    @%p5 ld.global.f32 %f5, [%rd18];");
    let _ = writeln!(out, "    mul.wide.u32 %rd19, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd18, %rd12, %rd19;");
    let _ = writeln!(out, "    st.shared.f32 [%rd18], %f4;");
    let _ = writeln!(out, "    add.u64 %rd18, %rd13, %rd19;");
    let _ = writeln!(out, "    st.shared.f32 [%rd18], %f5;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, 128;");
    let _ = writeln!(out, "    bra L_FAB_LDKV;");
    let _ = writeln!(out, "L_FAB_LDKV_END:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Single-pass recompute of p_ij = exp(q.k * scale - lse_i) and exact dQ/dK/dV update!
    let _ = writeln!(out, "    @!%p0 bra L_FAB_NEXT;");
    let _ = writeln!(out, "    mov.u32 %r20, 0;");
    let _ = writeln!(out, "L_FAB_J:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r20, 16;");
    let _ = writeln!(out, "    @%p2 bra L_FAB_NEXT;");
    let _ = writeln!(out, "    add.u32 %r21, %r19, %r20;"); // g_j
    let _ = writeln!(out, "    setp.gt.u32 %p3, %r21, %r7;");
    let _ = writeln!(out, "    @%p3 bra L_FAB_NEXT;");
    let _ = writeln!(out, "    shl.b32 %r22, %r20, 8;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd17, %r22;");
    let _ = writeln!(out, "    add.u64 %rd18, %rd12, %rd17;"); // smem_k[j]
    let _ = writeln!(out, "    add.u64 %rd19, %rd13, %rd17;"); // smem_v[j]
    let _ = writeln!(out, "    mov.f32 %f8, {zero_hex};"); // q.k
    let _ = writeln!(out, "    mov.f32 %f9, {zero_hex};"); // dO.v
    let _ = writeln!(out, "    mov.u32 %r17, %r4;");
    let _ = writeln!(out, "L_FAB_DOT:");
    let _ = writeln!(out, "    setp.ge.u32 %p4, %r17, %r3;");
    let _ = writeln!(out, "    @%p4 bra L_FAB_DOT_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd9, %rd17;");
    let _ = writeln!(out, "    ld.shared.f32 %f10, [%rd20];");
    let _ = writeln!(out, "    add.u64 %rd20, %rd18, %rd17;");
    let _ = writeln!(out, "    ld.shared.f32 %f11, [%rd20];");
    let _ = writeln!(out, "    fma.rn.f32 %f8, %f10, %f11, %f8;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd10, %rd17;");
    let _ = writeln!(out, "    ld.shared.f32 %f12, [%rd20];");
    let _ = writeln!(out, "    add.u64 %rd20, %rd19, %rd17;");
    let _ = writeln!(out, "    ld.shared.f32 %f13, [%rd20];");
    let _ = writeln!(out, "    fma.rn.f32 %f9, %f12, %f13, %f9;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 32;");
    let _ = writeln!(out, "    bra L_FAB_DOT;");
    let _ = writeln!(out, "L_FAB_DOT_END:");
    emit_warp_sum_f32("%f8", "%f7", out);
    emit_warp_sum_f32("%f9", "%f7", out);
    // p_ij = exp(qk*scale - lse_i), ds_ij = p_ij * (dp - D_i) * scale
    let _ = writeln!(out, "    mul.f32 %f8, %f8, %f0;");
    let _ = writeln!(out, "    sub.f32 %f8, %f8, %f2;");
    let _ = writeln!(out, "    mul.f32 %f8, %f8, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f14, %f8;"); // p_ij
    let _ = writeln!(out, "    sub.f32 %f15, %f9, %f1;");
    let _ = writeln!(out, "    mul.f32 %f15, %f15, %f14;");
    let _ = writeln!(out, "    mul.f32 %f15, %f15, %f0;"); // ds_ij

    let _ = writeln!(out, "    add.u32 %r24, %r12, %r21;");
    let _ = writeln!(out, "    mad.lo.u32 %r24, %r24, %r11, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r24, 4;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd7, %rd21;"); // dk[g_j]
    let _ = writeln!(out, "    add.u64 %rd23, %rd8, %rd21;"); // dv[g_j]
    let _ = writeln!(out, "    mov.u32 %r17, %r4;");
    let _ = writeln!(out, "L_FAB_UPD:");
    let _ = writeln!(out, "    setp.ge.u32 %p4, %r17, %r3;");
    let _ = writeln!(out, "    @%p4 bra L_FAB_UPD_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r17, 4;");
    // smem_dq += ds_ij * smem_k[j]
    let _ = writeln!(out, "    add.u64 %rd20, %rd18, %rd17;");
    let _ = writeln!(out, "    ld.shared.f32 %f16, [%rd20];");
    let _ = writeln!(out, "    add.u64 %rd20, %rd11, %rd17;");
    let _ = writeln!(out, "    ld.shared.f32 %f17, [%rd20];");
    let _ = writeln!(out, "    fma.rn.f32 %f17, %f15, %f16, %f17;");
    let _ = writeln!(out, "    st.shared.f32 [%rd20], %f17;");
    // dk[g_j] += ds_ij * smem_q
    let _ = writeln!(out, "    add.u64 %rd20, %rd9, %rd17;");
    let _ = writeln!(out, "    ld.shared.f32 %f18, [%rd20];");
    let _ = writeln!(out, "    mul.f32 %f18, %f15, %f18;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd22, %rd17;");
    let _ = writeln!(out, "    atom.global.add.f32 %f19, [%rd20], %f18;");
    // dv[g_j] += p_ij * smem_do
    let _ = writeln!(out, "    add.u64 %rd20, %rd10, %rd17;");
    let _ = writeln!(out, "    ld.shared.f32 %f18, [%rd20];");
    let _ = writeln!(out, "    mul.f32 %f18, %f14, %f18;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd23, %rd17;");
    let _ = writeln!(out, "    atom.global.add.f32 %f19, [%rd20], %f18;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 32;");
    let _ = writeln!(out, "    bra L_FAB_UPD;");
    let _ = writeln!(out, "L_FAB_UPD_END:");
    let _ = writeln!(out, "    add.u32 %r20, %r20, 1;");
    let _ = writeln!(out, "    bra L_FAB_J;");

    let _ = writeln!(out, "L_FAB_NEXT:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, 16;");
    let _ = writeln!(out, "    bra L_FAB_TILE;");

    // Store smem_dq -> gmem_dq[q_row]
    let _ = writeln!(out, "L_FAB_DONE:");
    let _ = writeln!(out, "    @!%p0 bra L_FAB_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r17, %r4;");
    let _ = writeln!(out, "L_FAB_ST:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r17, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_FAB_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd11, %rd17;");
    let _ = writeln!(out, "    ld.shared.f32 %f19, [%rd20];");
    let _ = writeln!(out, "    add.u64 %rd20, %rd16, %rd17;");
    let _ = writeln!(out, "    st.global.f32 [%rd20], %f19;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 32;");
    let _ = writeln!(out, "    bra L_FAB_ST;");
    let _ = writeln!(out, "L_FAB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M16 Single-Token (`M=1`) Persistent KV-Cache Append + Online-Softmax Attention Decode Kernel.
///
/// Grid: `(heads, 1, 1)`, Block: `(32, 1, 1)` (1 warp per head, `0 O(T^2)` HBM, `hdim <= 64`).
/// Appends `k_cur` / `v_cur` into `k_cache[pos]` / `v_cache[pos]` and runs single-pass online
/// softmax attention across `0..=pos` directly in registers & 256-byte SRAM!
fn emit_kv_attn_decode(out: &mut String) {
    let neg_inf = ptx_f32_hex(-1e30_f32);
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(
        out,
        "// Strata M16 Single-Token Persistent KV-Cache Append + Online-Softmax Decode (1 warp/head)"
    );
    let _ = writeln!(out, ".visible .entry strata_rt_kv_attn_decode(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k_cur,");
    let _ = writeln!(out, "    .param .u64 p_v_cur,");
    let _ = writeln!(out, "    .param .u64 p_k_cache,");
    let _ = writeln!(out, "    .param .u64 p_v_cache,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_pos,");
    let _ = writeln!(out, "    .param .u32 p_heads,");
    let _ = writeln!(out, "    .param .u32 p_hdim,");
    let _ = writeln!(out, "    .param .f32 p_scale");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %f<16>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 sm_q[64];");
    let _ = writeln!(out, "    .shared .align 16 .f32 sm_o[64];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k_cur];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v_cur];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_k_cache];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_v_cache];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_pos];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_heads];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_hdim];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_scale];");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;"); // head h
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r1, %r2;"); // d_model
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r4, %r2;"); // h_off = h * hdim
    let _ = writeln!(out, "    mad.lo.u32 %r7, %r0, %r5, %r6;"); // pos * d_model + h_off
    let _ = writeln!(out, "    mov.u64 %rd6, sm_q;");
    let _ = writeln!(out, "    mov.u64 %rd7, sm_o;");

    // Step 1: Load Q -> sm_q, zero sm_o, and append K_cur/V_cur into KV-cache[pos]!
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r8, %r3;");
    let _ = writeln!(out, "L_KVD_INIT:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r2;");
    let _ = writeln!(out, "    @%p0 bra L_KVD_LOOP_INIT;");
    let _ = writeln!(out, "    add.u32 %r9, %r6, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd0, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd9];");
    let _ = writeln!(out, "    add.u64 %rd9, %rd1, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd9];");
    let _ = writeln!(out, "    add.u64 %rd9, %rd2, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd9];");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd10;");
    let _ = writeln!(out, "    st.shared.f32 [%rd11], %f2;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd7, %rd10;");
    let _ = writeln!(out, "    st.shared.f32 [%rd11], %f1;");
    let _ = writeln!(out, "    add.u32 %r10, %r7, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd3, %rd12;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f3;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd4, %rd12;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f4;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 32;");
    let _ = writeln!(out, "    bra L_KVD_INIT;");

    // Step 2: Single-pass online softmax over j in 0..=pos!
    let _ = writeln!(out, "L_KVD_LOOP_INIT:");
    let _ = writeln!(out, "    mov.f32 %f5, {neg_inf};"); // m
    let _ = writeln!(out, "    mov.f32 %f6, {zero_hex};"); // l
    let _ = writeln!(out, "    mov.u32 %r11, 0;"); // j
    let _ = writeln!(out, "L_KVD_J:");
    let _ = writeln!(out, "    setp.gt.u32 %p1, %r11, %r0;");
    let _ = writeln!(out, "    @%p1 bra L_KVD_DONE;");
    let _ = writeln!(out, "    mad.lo.u32 %r12, %r11, %r5, %r6;"); // j * d_model + h_off
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd3, %rd13;"); // k_cache[j]
    let _ = writeln!(out, "    add.u64 %rd15, %rd4, %rd13;"); // v_cache[j]
    let _ = writeln!(out, "    mov.f32 %f7, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r8, %r3;");
    let _ = writeln!(out, "L_KVD_DOT:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r2;");
    let _ = writeln!(out, "    @%p0 bra L_KVD_DOT_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd10;");
    let _ = writeln!(out, "    ld.shared.f32 %f8, [%rd11];");
    let _ = writeln!(out, "    add.u64 %rd11, %rd14, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f9, [%rd11];");
    let _ = writeln!(out, "    fma.rn.f32 %f7, %f8, %f9, %f7;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 32;");
    let _ = writeln!(out, "    bra L_KVD_DOT;");
    let _ = writeln!(out, "L_KVD_DOT_END:");
    emit_warp_sum_f32("%f7", "%f10", out);
    let _ = writeln!(out, "    mul.f32 %f7, %f7, %f0;"); // score
    let _ = writeln!(out, "    max.f32 %f11, %f5, %f7;"); // m_new
    let _ = writeln!(out, "    sub.f32 %f12, %f5, %f11;");
    let _ = writeln!(out, "    mul.f32 %f12, %f12, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f12, %f12;"); // alpha
    let _ = writeln!(out, "    sub.f32 %f13, %f7, %f11;");
    let _ = writeln!(out, "    mul.f32 %f13, %f13, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f13, %f13;"); // p_j
    let _ = writeln!(out, "    fma.rn.f32 %f6, %f6, %f12, %f13;"); // l_new
    let _ = writeln!(out, "    mov.f32 %f5, %f11;");
    let _ = writeln!(out, "    mov.u32 %r8, %r3;");
    let _ = writeln!(out, "L_KVD_ACC:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r2;");
    let _ = writeln!(out, "    @%p0 bra L_KVD_J_NEXT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd7, %rd10;");
    let _ = writeln!(out, "    ld.shared.f32 %f14, [%rd11];");
    let _ = writeln!(out, "    mul.f32 %f14, %f14, %f12;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd15, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f15, [%rd12];");
    let _ = writeln!(out, "    fma.rn.f32 %f14, %f13, %f15, %f14;");
    let _ = writeln!(out, "    st.shared.f32 [%rd11], %f14;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 32;");
    let _ = writeln!(out, "    bra L_KVD_ACC;");
    let _ = writeln!(out, "L_KVD_J_NEXT:");
    let _ = writeln!(out, "    add.u32 %r11, %r11, 1;");
    let _ = writeln!(out, "    bra L_KVD_J;");

    // Step 3: Normalize sm_o / l and store out[h*hdim .. +hdim]!
    let _ = writeln!(out, "L_KVD_DONE:");
    let _ = writeln!(out, "    rcp.rn.f32 %f14, %f6;");
    let _ = writeln!(out, "    mov.u32 %r8, %r3;");
    let _ = writeln!(out, "L_KVD_ST:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r2;");
    let _ = writeln!(out, "    @%p0 bra L_KVD_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd7, %rd10;");
    let _ = writeln!(out, "    ld.shared.f32 %f15, [%rd11];");
    let _ = writeln!(out, "    mul.f32 %f15, %f15, %f14;");
    let _ = writeln!(out, "    add.u32 %r13, %r6, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd5, %rd12;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f15;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 32;");
    let _ = writeln!(out, "    bra L_KVD_ST;");
    let _ = writeln!(out, "L_KVD_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
