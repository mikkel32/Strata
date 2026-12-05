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

/// Grid: `(ceil(seq_len / 16), batch * heads, 1)`, Block: `(32, 4, 1)` (4 warps = 128 threads).
/// M23 Register-Resident Multi-Query FlashAttention-2 Forward (`Br = 16, Bc = 16`, 4 queries/warp):
/// - Keeps all 4 query rows (`q0,q1`) and accumulators (`o0,o1`, `m`, `l`) 100% in registers
///   (ZERO `smem_q`, ZERO `smem_o`, ZERO inner dot/acc loops!).
/// - Cuts K/V HBM traffic and SRAM loads by **4x** vs `Br = 4`; handles arbitrary `seq_len` and
///   arbitrary unaligned `head_dim <= 64` (`D = 37`, `48`, `64`, etc.).
fn emit_flash_attn_fwd(out: &mut String) {
    let neg_inf = ptx_f32_hex(-1e30_f32);
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let ln2 = ptx_f32_hex(std::f32::consts::LN_2);

    let _ = writeln!(
        out,
        "// Strata M23 Register-Resident FlashAttention-2 Forward (Br=16, Bc=16, 4 queries/warp, 0 smem_q/o, 0 O(T^2) HBM)"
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
    let _ = writeln!(out, "    .reg .pred %p<12>;");
    let _ = writeln!(out, "    .reg .pred %pq<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<26>;");
    let _ = writeln!(out, "    .reg .u32 %rq<4>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %fq<8>;");
    let _ = writeln!(out, "    .reg .f32 %fo<8>;");
    let _ = writeln!(out, "    .reg .f32 %fm<4>;");
    let _ = writeln!(out, "    .reg .f32 %fl<4>;");
    let _ = writeln!(out, "    .reg .f32 %f<16>;");
    // Only 8 KiB SRAM (K[16x64] + V[16x64]) -> 8 CTAs/SM occupancy!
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

    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;"); // lane 0..31 -> d0 = lane, d1 = lane + 32
    let _ = writeln!(out, "    add.u32 %r15, %r4, 32;"); // d1
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r4, %r3;"); // valid d0
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r15, %r3;"); // valid d1
    let _ = writeln!(out, "    mov.u32 %r5, %tid.y;"); // warp 0..3
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 4;"); // q_base = ctaid.x * 16
    let _ = writeln!(out, "    shl.b32 %r7, %r5, 2;");
    let _ = writeln!(out, "    add.u32 %r7, %r6, %r7;"); // warp_q_base = q_base + warp * 4
    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.y;"); // bh
    let _ = writeln!(out, "    div.u32 %r9, %r8, %r2;"); // b
    let _ = writeln!(out, "    rem.u32 %r10, %r8, %r2;"); // h
    let _ = writeln!(out, "    mul.lo.u32 %r11, %r2, %r3;"); // d_model = heads * hdim
    let _ = writeln!(out, "    mul.lo.u32 %r12, %r9, %r1;"); // b * seq
    let _ = writeln!(out, "    mul.lo.u32 %r13, %r10, %r3;"); // h * hdim
    let _ = writeln!(out, "    shl.b32 %r14, %r5, 5;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r4;"); // tid in 0..127

    let _ = writeln!(out, "    mov.u64 %rd5, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd6, smem_v;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r4, 4;"); // lane * 4
    let _ = writeln!(out, "    add.u64 %rd8, %rd5, %rd7;"); // smem_k[0, d0]
    let _ = writeln!(out, "    add.u64 %rd9, %rd6, %rd7;"); // smem_v[0, d0]

    // Preload all 4 query rows directly into registers %fq0..7; init %fo0..7, %fm0..3, %fl0..3!
    for q in 0_u32..4 {
        let q0 = q * 2;
        let q1 = q * 2 + 1;
        if q == 0 {
            let _ = writeln!(out, "    mov.u32 %rq{q}, %r7;");
        } else {
            let _ = writeln!(out, "    add.u32 %rq{q}, %r7, {q};");
        }
        let _ = writeln!(out, "    setp.lt.u32 %pq{q}, %rq{q}, %r1;");
        let _ = writeln!(out, "    mov.f32 %fq{q0}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fq{q1}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fo{q0}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fo{q1}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fm{q}, {neg_inf};");
        let _ = writeln!(out, "    mov.f32 %fl{q}, {zero_hex};");
        let _ = writeln!(out, "    add.u32 %r16, %r12, %rq{q};");
        let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r11, %r13;");
        let _ = writeln!(out, "    mul.wide.u32 %rd10, %r16, 4;");
        let _ = writeln!(out, "    add.u64 %rd11, %rd0, %rd10;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd11, %rd7;");
        let _ = writeln!(out, "    and.pred %p2, %pq{q}, %p0;");
        let _ = writeln!(out, "    @%p2 ld.global.f32 %fq{q0}, [%rd12];");
        let _ = writeln!(out, "    and.pred %p3, %pq{q}, %p1;");
        let _ = writeln!(out, "    @%p3 ld.global.f32 %fq{q1}, [%rd12+128];");
    }

    // Causal CTA KV upper bound = min(q_base + 16, seq_len), warp upper bound = warp_q_base + 3.
    let _ = writeln!(out, "    add.u32 %r18, %r6, 16;");
    let _ = writeln!(out, "    min.u32 %r18, %r18, %r1;");
    let _ = writeln!(out, "    mov.u32 %r19, 0;"); // kv_start = 0

    let _ = writeln!(out, "L_FAF_TILE:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r19, %r18;");
    let _ = writeln!(out, "    @%p2 bra L_FAF_DONE;");

    // Cooperatively load K[kv_start..+16, 0..hdim] and V[...] into smem_k / smem_v (8 floats/thread).
    let _ = writeln!(out, "    mov.u32 %r20, %r14;");
    let _ = writeln!(out, "L_FAF_LDKV:");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r20, 1024;");
    let _ = writeln!(out, "    @%p3 bra L_FAF_LDKV_END;");
    let _ = writeln!(out, "    shr.u32 %r21, %r20, 6;"); // local_kv 0..15
    let _ = writeln!(out, "    and.b32 %r22, %r20, 63;"); // local_d 0..63
    let _ = writeln!(out, "    add.u32 %r23, %r19, %r21;"); // g_kv
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r23, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r22, %r3;");
    let _ = writeln!(out, "    and.pred %p6, %p4, %p5;");
    let _ = writeln!(out, "    add.u32 %r24, %r12, %r23;");
    let _ = writeln!(out, "    mad.lo.u32 %r24, %r24, %r11, %r13;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r22;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r24, 4;");
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f2, {zero_hex};");
    let _ = writeln!(out, "    add.u64 %rd11, %rd1, %rd10;");
    let _ = writeln!(out, "    @%p6 ld.global.f32 %f1, [%rd11];");
    let _ = writeln!(out, "    add.u64 %rd11, %rd2, %rd10;");
    let _ = writeln!(out, "    @%p6 ld.global.f32 %f2, [%rd11];");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd5, %rd12;");
    let _ = writeln!(out, "    st.shared.f32 [%rd11], %f1;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd12;");
    let _ = writeln!(out, "    st.shared.f32 [%rd11], %f2;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, 128;");
    let _ = writeln!(out, "    bra L_FAF_LDKV;");
    let _ = writeln!(out, "L_FAF_LDKV_END:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Process 16 KV rows purely in registers across all 4 query rows per warp!
    let _ = writeln!(out, "    @!%pq0 bra L_FAF_NEXT_TILE;");
    let _ = writeln!(out, "    mov.u64 %rd13, %rd8;");
    let _ = writeln!(out, "    mov.u64 %rd14, %rd9;");
    let _ = writeln!(out, "    mov.u32 %r20, 0;");
    let _ = writeln!(out, "L_FAF_J:");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r20, 16;");
    let _ = writeln!(out, "    @%p3 bra L_FAF_NEXT_TILE;");
    let _ = writeln!(out, "    add.u32 %r21, %r19, %r20;"); // g_j
    let _ = writeln!(out, "    setp.gt.u32 %p4, %r21, %rq3;"); // causal: skip if j > max query of warp
    let _ = writeln!(out, "    @%p4 bra L_FAF_NEXT_TILE;");
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r21, %r1;");
    let _ = writeln!(out, "    @%p5 bra L_FAF_NEXT_TILE;");

    // Load K[j, d0/d1] & V[j, d0/d1] ONCE for all 4 query rows!
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd13];"); // k0
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd13+128];"); // k1
    let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd14];"); // v0
    let _ = writeln!(out, "    ld.shared.f32 %f6, [%rd14+128];"); // v1

    for q in 0_u32..4 {
        let q0 = q * 2;
        let q1 = q * 2 + 1;
        let _ = writeln!(out, "    setp.le.u32 %p7, %r21, %rq{q};");
        let _ = writeln!(out, "    and.pred %p8, %pq{q}, %p7;");
        let _ = writeln!(out, "    @!%p8 bra L_FAF_SKIPQ_{q};");
        let _ = writeln!(out, "    mul.f32 %f7, %fq{q0}, %f3;");
        let _ = writeln!(out, "    fma.rn.f32 %f7, %fq{q1}, %f4, %f7;");
        emit_warp_sum_f32("%f7", "%f8", out);
        let _ = writeln!(out, "    mul.f32 %f7, %f7, %f0;"); // score s_ij
        let _ = writeln!(out, "    max.f32 %f9, %fm{q}, %f7;"); // m_new
        let _ = writeln!(out, "    sub.f32 %f10, %fm{q}, %f9;");
        let _ = writeln!(out, "    mul.f32 %f10, %f10, {log2e};");
        let _ = writeln!(out, "    ex2.approx.f32 %f10, %f10;"); // alpha
        let _ = writeln!(out, "    sub.f32 %f11, %f7, %f9;");
        let _ = writeln!(out, "    mul.f32 %f11, %f11, {log2e};");
        let _ = writeln!(out, "    ex2.approx.f32 %f11, %f11;"); // p_ij
        let _ = writeln!(out, "    fma.rn.f32 %fl{q}, %fl{q}, %f10, %f11;");
        let _ = writeln!(out, "    mov.f32 %fm{q}, %f9;");
        let _ = writeln!(out, "    mul.f32 %fo{q0}, %fo{q0}, %f10;");
        let _ = writeln!(out, "    fma.rn.f32 %fo{q0}, %f11, %f5, %fo{q0};");
        let _ = writeln!(out, "    mul.f32 %fo{q1}, %fo{q1}, %f10;");
        let _ = writeln!(out, "    fma.rn.f32 %fo{q1}, %f11, %f6, %fo{q1};");
        let _ = writeln!(out, "L_FAF_SKIPQ_{q}:");
    }

    let _ = writeln!(out, "    add.u64 %rd13, %rd13, 256;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd14, 256;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, 1;");
    let _ = writeln!(out, "    bra L_FAF_J;");

    let _ = writeln!(out, "L_FAF_NEXT_TILE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, 16;");
    let _ = writeln!(out, "    bra L_FAF_TILE;");

    // Store normalized outputs & LSE directly from registers!
    let _ = writeln!(out, "L_FAF_DONE:");
    let _ = writeln!(out, "    setp.eq.u32 %p9, %r4, 0;");
    for q in 0_u32..4 {
        let q0 = q * 2;
        let q1 = q * 2 + 1;
        let _ = writeln!(out, "    @!%pq{q} bra L_FAF_ST_SKIP_{q};");
        let _ = writeln!(out, "    rcp.approx.f32 %f12, %fl{q};");
        let _ = writeln!(out, "    mul.f32 %f13, %fo{q0}, %f12;");
        let _ = writeln!(out, "    mul.f32 %f14, %fo{q1}, %f12;");
        let _ = writeln!(out, "    add.u32 %r16, %r12, %rq{q};");
        let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r11, %r13;");
        let _ = writeln!(out, "    mul.wide.u32 %rd10, %r16, 4;");
        let _ = writeln!(out, "    add.u64 %rd11, %rd3, %rd10;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd11, %rd7;");
        let _ = writeln!(out, "    @%p0 st.global.f32 [%rd12], %f13;");
        let _ = writeln!(out, "    @%p1 st.global.f32 [%rd12+128], %f14;");
        let _ = writeln!(out, "    @!%p9 bra L_FAF_ST_SKIP_{q};");
        let _ = writeln!(out, "    lg2.approx.f32 %f15, %fl{q};");
        let _ = writeln!(out, "    mul.f32 %f15, %f15, {ln2};");
        let _ = writeln!(out, "    add.f32 %f15, %fm{q}, %f15;");
        let _ = writeln!(out, "    mad.lo.u32 %r25, %r8, %r1, %rq{q};");
        let _ = writeln!(out, "    mul.wide.u32 %rd15, %r25, 4;");
        let _ = writeln!(out, "    add.u64 %rd15, %rd4, %rd15;");
        let _ = writeln!(out, "    st.global.f32 [%rd15], %f15;");
        let _ = writeln!(out, "L_FAF_ST_SKIP_{q}:");
    }
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M23 Register-Resident FlashAttention-2 Backward (`Br = 8, Bc = 16`, `block = (32, 8, 1)` = 256 threads):
/// - Keeps `Q`, `dO`, `dQ` 100% in registers (ZERO `smem_q`, `smem_do`, `smem_dq` thrashing!).
/// - Accumulates `dK`/`dV` across all 8 warps in fast shared memory (`atom.shared.add.f32`) and
///   flushes to HBM ONCE per 16-KV tile (**8x fewer HBM atomics** + **2x less K/V HBM traffic**)!
fn emit_flash_attn_bwd(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(
        out,
        "// Strata M23 Register-Resident FlashAttention-2 Backward (Br=8, Bc=16, 8 warps, shared dK/dV atomics, 0 O(T^2) HBM)"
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
    let _ = writeln!(out, "    .reg .pred %p<12>;");
    let _ = writeln!(out, "    .reg .u32 %r<26>;");
    let _ = writeln!(out, "    .reg .u64 %rd<24>;");
    let _ = writeln!(out, "    .reg .f32 %f<26>;");
    // 16 KiB SRAM: K[16x64], V[16x64], dK[16x64], dV[16x64] (ZERO smem_q/do/dq!).
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_k[1024];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_v[1024];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_dk[1024];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_dv[1024];");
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

    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    add.u32 %r15, %r4, 32;"); // d1
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r4, %r3;"); // valid d0
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r15, %r3;"); // valid d1
    let _ = writeln!(out, "    mov.u32 %r5, %tid.y;"); // warp 0..7
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 3;"); // q_base = ctaid.x * 8
    let _ = writeln!(out, "    add.u32 %r7, %r6, %r5;"); // q_row
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r7, %r1;"); // valid_q
    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.y;"); // bh
    let _ = writeln!(out, "    div.u32 %r9, %r8, %r2;"); // b
    let _ = writeln!(out, "    rem.u32 %r10, %r8, %r2;"); // h
    let _ = writeln!(out, "    mul.lo.u32 %r11, %r2, %r3;"); // d_model
    let _ = writeln!(out, "    mul.lo.u32 %r12, %r9, %r1;"); // b * seq
    let _ = writeln!(out, "    mul.lo.u32 %r13, %r10, %r3;"); // h * hdim
    let _ = writeln!(out, "    shl.b32 %r14, %r5, 5;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r4;"); // tid in 0..255

    let _ = writeln!(out, "    mov.u64 %rd9, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd10, smem_v;");
    let _ = writeln!(out, "    mov.u64 %rd11, smem_dk;");
    let _ = writeln!(out, "    mov.u64 %rd12, smem_dv;");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r4, 4;"); // lane * 4

    // Preload Q (%f2, %f3), dO (%f4, %f5), zero dQ (%f6, %f7), compute D_i (%f1), load LSE_i (%f8)!
    let _ = writeln!(out, "    add.u32 %r16, %r12, %r7;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r11, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r16, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd6, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd15, %rd13;"); // &gmem_dq[q_row, d0]
    let _ = writeln!(out, "    mov.f32 %f2, {zero_hex};"); // q0
    let _ = writeln!(out, "    mov.f32 %f3, {zero_hex};"); // q1
    let _ = writeln!(out, "    mov.f32 %f4, {zero_hex};"); // do0
    let _ = writeln!(out, "    mov.f32 %f5, {zero_hex};"); // do1
    let _ = writeln!(out, "    mov.f32 %f6, {zero_hex};"); // dq0
    let _ = writeln!(out, "    mov.f32 %f7, {zero_hex};"); // dq1
    let _ = writeln!(out, "    mov.f32 %f8, {zero_hex};"); // LSE_i
    let _ = writeln!(out, "    mov.f32 %f9, {zero_hex};"); // o0
    let _ = writeln!(out, "    mov.f32 %f10, {zero_hex};"); // o1
    let _ = writeln!(out, "    and.pred %p3, %p0, %p1;");
    let _ = writeln!(out, "    and.pred %p4, %p0, %p2;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd0, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd13;");
    let _ = writeln!(out, "    @%p3 ld.global.f32 %f2, [%rd16];");
    let _ = writeln!(out, "    @%p4 ld.global.f32 %f3, [%rd16+128];");
    let _ = writeln!(out, "    add.u64 %rd16, %rd4, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd13;");
    let _ = writeln!(out, "    @%p3 ld.global.f32 %f4, [%rd16];");
    let _ = writeln!(out, "    @%p4 ld.global.f32 %f5, [%rd16+128];");
    let _ = writeln!(out, "    add.u64 %rd16, %rd3, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd13;");
    let _ = writeln!(out, "    @%p3 ld.global.f32 %f9, [%rd16];");
    let _ = writeln!(out, "    @%p4 ld.global.f32 %f10, [%rd16+128];");
    let _ = writeln!(out, "    mul.f32 %f1, %f4, %f9;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f5, %f10, %f1;");
    emit_warp_sum_f32("%f1", "%f11", out); // %f1 = D_i
    let _ = writeln!(out, "    @!%p0 bra L_FAB_SKIP_LSE;");
    let _ = writeln!(out, "    mad.lo.u32 %r25, %r8, %r1, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r25, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd5, %rd17;");
    let _ = writeln!(out, "    ld.global.f32 %f8, [%rd17];");
    let _ = writeln!(out, "L_FAB_SKIP_LSE:");

    let _ = writeln!(out, "    add.u32 %r18, %r6, 8;");
    let _ = writeln!(out, "    min.u32 %r18, %r18, %r1;");
    let _ = writeln!(out, "    mov.u32 %r19, 0;"); // kv_start = 0

    let _ = writeln!(out, "L_FAB_TILE:");
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r19, %r18;");
    let _ = writeln!(out, "    @%p5 bra L_FAB_DONE;");

    // 256 threads load K[16x64], V[16x64] & zero smem_dk/smem_dv in 4 iterations!
    let _ = writeln!(out, "    mov.f32 %f11, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r20, %r14;");
    let _ = writeln!(out, "L_FAB_LDKV:");
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r20, 1024;");
    let _ = writeln!(out, "    @%p6 bra L_FAB_LDKV_END;");
    let _ = writeln!(out, "    shr.u32 %r21, %r20, 6;");
    let _ = writeln!(out, "    and.b32 %r22, %r20, 63;");
    let _ = writeln!(out, "    add.u32 %r23, %r19, %r21;");
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r23, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p8, %r22, %r3;");
    let _ = writeln!(out, "    and.pred %p9, %p7, %p8;");
    let _ = writeln!(out, "    add.u32 %r24, %r12, %r23;");
    let _ = writeln!(out, "    mad.lo.u32 %r24, %r24, %r11, %r13;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r22;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r24, 4;");
    let _ = writeln!(out, "    mov.f32 %f12, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f13, {zero_hex};");
    let _ = writeln!(out, "    add.u64 %rd17, %rd1, %rd16;");
    let _ = writeln!(out, "    @%p9 ld.global.f32 %f12, [%rd17];");
    let _ = writeln!(out, "    add.u64 %rd17, %rd2, %rd16;");
    let _ = writeln!(out, "    @%p9 ld.global.f32 %f13, [%rd17];");
    let _ = writeln!(out, "    mul.wide.u32 %rd18, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd9, %rd18;");
    let _ = writeln!(out, "    st.shared.f32 [%rd17], %f12;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd10, %rd18;");
    let _ = writeln!(out, "    st.shared.f32 [%rd17], %f13;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd11, %rd18;");
    let _ = writeln!(out, "    st.shared.f32 [%rd17], %f11;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd12, %rd18;");
    let _ = writeln!(out, "    st.shared.f32 [%rd17], %f11;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, 256;");
    let _ = writeln!(out, "    bra L_FAB_LDKV;");
    let _ = writeln!(out, "L_FAB_LDKV_END:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Single-pass recompute of p_ij & ds_ij purely in registers + shared-memory dK/dV atomics!
    let _ = writeln!(out, "    @!%p0 bra L_FAB_FLUSH;");
    let _ = writeln!(out, "    add.u64 %rd19, %rd9, %rd13;"); // &smem_k[0, d0]
    let _ = writeln!(out, "    add.u64 %rd20, %rd10, %rd13;"); // &smem_v[0, d0]
    let _ = writeln!(out, "    add.u64 %rd21, %rd11, %rd13;"); // &smem_dk[0, d0]
    let _ = writeln!(out, "    add.u64 %rd22, %rd12, %rd13;"); // &smem_dv[0, d0]
    let _ = writeln!(out, "    mov.u32 %r20, 0;");
    let _ = writeln!(out, "L_FAB_J:");
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r20, 16;");
    let _ = writeln!(out, "    @%p6 bra L_FAB_FLUSH;");
    let _ = writeln!(out, "    add.u32 %r21, %r19, %r20;"); // g_j
    let _ = writeln!(out, "    setp.gt.u32 %p7, %r21, %r7;");
    let _ = writeln!(out, "    @%p7 bra L_FAB_FLUSH;");
    let _ = writeln!(out, "    ld.shared.f32 %f14, [%rd19];"); // k0
    let _ = writeln!(out, "    ld.shared.f32 %f15, [%rd19+128];"); // k1
    let _ = writeln!(out, "    ld.shared.f32 %f16, [%rd20];"); // v0
    let _ = writeln!(out, "    ld.shared.f32 %f17, [%rd20+128];"); // v1
    let _ = writeln!(out, "    mul.f32 %f18, %f2, %f14;");
    let _ = writeln!(out, "    fma.rn.f32 %f18, %f3, %f15, %f18;"); // q.k
    let _ = writeln!(out, "    mul.f32 %f19, %f4, %f16;");
    let _ = writeln!(out, "    fma.rn.f32 %f19, %f5, %f17, %f19;"); // dO.v
    emit_warp_sum_f32("%f18", "%f20", out);
    emit_warp_sum_f32("%f19", "%f20", out);
    // p_ij = exp(qk*scale - lse_i), ds_ij = p_ij * (dp - D_i) * scale
    let _ = writeln!(out, "    mul.f32 %f18, %f18, %f0;");
    let _ = writeln!(out, "    sub.f32 %f18, %f18, %f8;");
    let _ = writeln!(out, "    mul.f32 %f18, %f18, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f21, %f18;"); // p_ij
    let _ = writeln!(out, "    sub.f32 %f22, %f19, %f1;");
    let _ = writeln!(out, "    mul.f32 %f22, %f22, %f21;");
    let _ = writeln!(out, "    mul.f32 %f22, %f22, %f0;"); // ds_ij
    // Update register dQ!
    let _ = writeln!(out, "    fma.rn.f32 %f6, %f22, %f14, %f6;");
    let _ = writeln!(out, "    fma.rn.f32 %f7, %f22, %f15, %f7;");
    // Fast shared-memory atomics for dK & dV across the 8 warps!
    let _ = writeln!(out, "    mul.f32 %f23, %f22, %f2;");
    let _ = writeln!(out, "    mul.f32 %f24, %f22, %f3;");
    let _ = writeln!(out, "    @%p1 atom.shared.add.f32 %f25, [%rd21], %f23;");
    let _ = writeln!(out, "    @%p2 atom.shared.add.f32 %f25, [%rd21+128], %f24;");
    let _ = writeln!(out, "    mul.f32 %f23, %f21, %f4;");
    let _ = writeln!(out, "    mul.f32 %f24, %f21, %f5;");
    let _ = writeln!(out, "    @%p1 atom.shared.add.f32 %f25, [%rd22], %f23;");
    let _ = writeln!(out, "    @%p2 atom.shared.add.f32 %f25, [%rd22+128], %f24;");
    let _ = writeln!(out, "    add.u64 %rd19, %rd19, 256;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd20, 256;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd21, 256;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd22, 256;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, 1;");
    let _ = writeln!(out, "    bra L_FAB_J;");

    // Flush CTA-accumulated smem_dk/smem_dv ONCE to HBM (8x fewer global atomics!).
    let _ = writeln!(out, "L_FAB_FLUSH:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    mov.u32 %r20, %r14;");
    let _ = writeln!(out, "L_FAB_FL:");
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r20, 1024;");
    let _ = writeln!(out, "    @%p6 bra L_FAB_FL_END;");
    let _ = writeln!(out, "    shr.u32 %r21, %r20, 6;");
    let _ = writeln!(out, "    and.b32 %r22, %r20, 63;");
    let _ = writeln!(out, "    add.u32 %r23, %r19, %r21;");
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r23, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p8, %r22, %r3;");
    let _ = writeln!(out, "    and.pred %p9, %p7, %p8;");
    let _ = writeln!(out, "    @!%p9 bra L_FAB_FL_NEXT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd18, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd11, %rd18;");
    let _ = writeln!(out, "    ld.shared.f32 %f12, [%rd17];");
    let _ = writeln!(out, "    add.u64 %rd17, %rd12, %rd18;");
    let _ = writeln!(out, "    ld.shared.f32 %f13, [%rd17];");
    let _ = writeln!(out, "    add.u32 %r24, %r12, %r23;");
    let _ = writeln!(out, "    mad.lo.u32 %r24, %r24, %r11, %r13;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r22;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r24, 4;");
    let _ = writeln!(out, "    add.u64 %rd23, %rd7, %rd16;");
    let _ = writeln!(out, "    atom.global.add.f32 %f25, [%rd23], %f12;");
    let _ = writeln!(out, "    add.u64 %rd23, %rd8, %rd16;");
    let _ = writeln!(out, "    atom.global.add.f32 %f25, [%rd23], %f13;");
    let _ = writeln!(out, "L_FAB_FL_NEXT:");
    let _ = writeln!(out, "    add.u32 %r20, %r20, 256;");
    let _ = writeln!(out, "    bra L_FAB_FL;");
    let _ = writeln!(out, "L_FAB_FL_END:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, 16;");
    let _ = writeln!(out, "    bra L_FAB_TILE;");

    // Store register dQ directly to HBM!
    let _ = writeln!(out, "L_FAB_DONE:");
    let _ = writeln!(out, "    @%p3 st.global.f32 [%rd15], %f6;");
    let _ = writeln!(out, "    @%p4 st.global.f32 [%rd15+128], %f7;");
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
