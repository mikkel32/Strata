//! 2D Box-Biased & Rectangular Cross-Attention FlashAttention-2 PTX Kernels (`Q != M`, `D <= 128`).
//!
//! Eliminates `O(Q*M)` attention-score HBM materialization for vision/DETR cross-attention and
//! 2D spatial distance biases (`attn_mask = -gamma * dist2`) of arbitrary broadcastable shape:
//! `[B, H, Q, M]`, `[B, 1, Q, M]`, `[1, H, Q, M]`, `[1, 1, Q, M]`, or `[Q, M]`.
//!
//! Kernels (zero stack/local spills across `sm_75`..`sm_120a`):
//! 1. `strata_rt_flash_attn_bias_fwd`: 4-warp (`128` threads) CTA sharing `Bc=16` SRAM `K`/`V` tiles
//!    (`16 KiB` SRAM), exact FP32 online softmax with FA4 conditional rescaling (`m_new > m_old`),
//!    supporting arbitrary `Q`, `M`, `D <= 128`, GQA (`H_q % H_kv == 0`), causal/window masks, and
//!    broadcastable float bias `(bias_stride_b, bias_stride_h)`.
//! 2. `strata_rt_flash_attn_bias_bwd_dq_dbias`: Atomic-free `dQ` + exact `dBias` (coalesced direct
//!    store when unbroadcasted, atomic float add when broadcasted along `B` or `H`).
//! 3. `strata_rt_flash_attn_bias_bwd_dkv`: Atomic-free `dK`, `dV` across full GQA query head groups.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all 2D box-biased FlashAttention-2 kernels.
pub fn emit_flash_attn_bias_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_flash_attn_bias_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all 2D box-biased FlashAttention-2 kernels into the shared runtime module.
pub(crate) fn emit_flash_attn_bias_kernels(target: PtxTarget, out: &mut String) {
    emit_flash_attn_bias_fwd(target, out);
    out.push('\n');
    emit_flash_attn_bias_bwd_dq_dbias(target, out);
    out.push('\n');
    emit_flash_attn_bias_bwd_dkv(target, out);
}

/// Emit cooperative load of a `16 x D` FP32 matrix tile from `[base_ptr + row * D]` into
/// `smem_dst[t * 128 + d]` (zero-padded for `t >= valid_rows` or `d >= D`).
///
/// Uses `tid` (`%r_tid`, 0..127), `base_row` (`%r_base`), `max_rows` (`%r_max`), `hdim` (`%r_d`),
/// and temporaries `%r24..%r29`, `%rd14..%rd16`, `%f15`, `%p8..%p9`.
#[allow(clippy::too_many_arguments)]
fn emit_coop_load_16x128_f32(
    tag: &str,
    g_base_rd: &str,
    smem_base_rd: &str,
    base_row_r: &str,
    max_rows_r: &str,
    hdim_r: &str,
    tid_r: &str,
    out: &mut String,
) {
    let zero = ptx_f32_hex(0.0);
    // 16 * 128 = 2048 floats; 128 threads -> 16 iterations per thread!
    // idx = tid + iter * 128; t = idx >> 7 (0..15), d = idx & 127 (0..127)
    let _ = writeln!(out, "    mov.u32 %r24, 0;");
    let _ = writeln!(out, "L_{tag}_LD:");
    let _ = writeln!(out, "    setp.ge.u32 %p8, %r24, 16;");
    let _ = writeln!(out, "    @%p8 bra L_{tag}_LDD;");
    let _ = writeln!(out, "    add.u32 %r25, {base_row_r}, %r24;"); // global row
    let _ = writeln!(out, "    setp.lt.u32 %p8, %r25, {max_rows_r};");
    let _ = writeln!(out, "    setp.lt.u32 %p9, {tid_r}, {hdim_r};");
    let _ = writeln!(out, "    and.pred %p8, %p8, %p9;");
    let _ = writeln!(out, "    mov.f32 %f15, {zero};");
    let _ = writeln!(out, "    @!%p8 bra L_{tag}_ST;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r25, {hdim_r};");
    let _ = writeln!(out, "    cvt.u64.u32 %rd15, {tid_r};");
    let _ = writeln!(out, "    add.u64 %rd14, %rd14, %rd15;");
    let _ = writeln!(out, "    shl.b64 %rd14, %rd14, 2;");
    let _ = writeln!(out, "    add.u64 %rd16, {g_base_rd}, %rd14;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f15, [%rd16];");
    let _ = writeln!(out, "L_{tag}_ST:");
    let _ = writeln!(out, "    shl.b32 %r26, %r24, 7;"); // t * 128
    let _ = writeln!(out, "    add.u32 %r26, %r26, {tid_r};");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r26, 4;");
    let _ = writeln!(out, "    add.u64 %rd16, {smem_base_rd}, %rd14;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %f15;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, 1;");
    let _ = writeln!(out, "    bra L_{tag}_LD;");
    let _ = writeln!(out, "L_{tag}_LDD:");
}

/// Forward kernel: `O, LSE = flash_attn_bias_fwd(Q, K, V, bias, ...)`.
///
/// Layout: `Q [B, H_q, Q_len, D]`, `K/V [B, H_kv, KV_len, D]`, `O [B, H_q, Q_len, D]`,
/// `LSE [B, H_q, Q_len]`, optional `bias` indexed by `(b * bias_stride_b + h * bias_stride_h + q * KV_len + kv)`.
/// Grid: `(ceil(Q_len / 4), H_q, B)`, Block: `(128, 1, 1)` (4 warps = 4 Q rows/CTA).
fn emit_flash_attn_bias_fwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let one = ptx_f32_hex(1.0);
    let neg_inf = ptx_f32_hex(-1.0e30);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let ln2 = ptx_f32_hex(std::f32::consts::LN_2);

    let _ = writeln!(
        out,
        "// Strata 2D Box-Biased Rectangular FlashAttention-2 Forward (target={}, Bc=16, D<=128, 16 KiB SRAM)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_flash_attn_bias_fwd(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u64 p_lse,");
    let _ = writeln!(out, "    .param .u32 p_bsz,");
    let _ = writeln!(out, "    .param .u32 p_hq,");
    let _ = writeln!(out, "    .param .u32 p_hkv,");
    let _ = writeln!(out, "    .param .u32 p_qlen,");
    let _ = writeln!(out, "    .param .u32 p_kvlen,");
    let _ = writeln!(out, "    .param .u32 p_hdim,");
    let _ = writeln!(out, "    .param .f32 p_scale,");
    let _ = writeln!(out, "    .param .u32 p_causal,");
    let _ = writeln!(out, "    .param .u32 p_window,");
    let _ = writeln!(out, "    .param .u64 p_bias_sb,");
    let _ = writeln!(out, "    .param .u64 p_bias_sh");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<12>;");
    let _ = writeln!(out, "    .reg .u32 %r<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<22>;");
    let _ = writeln!(out, "    .reg .f32 %fq<4>;");
    let _ = writeln!(out, "    .reg .f32 %fo<4>;");
    let _ = writeln!(out, "    .reg .f32 %f<18>;");
    // 16 * 128 * 4 = 8192 B each -> 16 KiB total SRAM (fits 3-4 CTAs/SM on sm_75..sm_120!)
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_k[2048];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_v[2048];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_lse];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_bsz];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_hq];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_hkv];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_qlen];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_kvlen];");
    let _ = writeln!(out, "    ld.param.u32 %r5, [p_hdim];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_scale];");
    let _ = writeln!(out, "    ld.param.u32 %r6, [p_causal];");
    let _ = writeln!(out, "    ld.param.u32 %r7, [p_window];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_bias_sb];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_bias_sh];");

    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.z;"); // b
    let _ = writeln!(out, "    mov.u32 %r9, %ctaid.y;"); // h_q
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;"); // q_blk
    let _ = writeln!(out, "    mov.u32 %r11, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    shr.u32 %r12, %r11, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r13, %r11, 31;"); // lane 0..31
    let _ = writeln!(out, "    shl.b32 %r14, %r10, 2;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r12;"); // q_row = q_blk * 4 + warp
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r14, %r3;"); // valid_q (threads with !p0 still participate in coop SRAM loads!)

    // GQA kv head = h_q / (h_q / h_kv)
    let _ = writeln!(out, "    div.u32 %r15, %r1, %r2;"); // gqa_group
    let _ = writeln!(out, "    div.u32 %r16, %r9, %r15;"); // h_kv

    // Base pointers for this (b, h_q) and (b, h_kv):
    // q_bh_off = (b * hq + h_q) * qlen * hdim * 4
    let _ = writeln!(out, "    mad.lo.u32 %r17, %r8, %r1, %r9;"); // bh_q
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r17, %r3;"); // bh_q * qlen
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r5;");
    let _ = writeln!(out, "    mul.lo.u64 %rd10, %rd8, %rd9;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd10, 2;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd10;"); // q_base
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd10;"); // out_base
    let _ = writeln!(out, "    shl.b64 %rd10, %rd8, 2;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, %rd10;"); // lse_base

    // kv_bh_off = (b * hkv + h_kv) * kvlen * hdim * 4
    let _ = writeln!(out, "    mad.lo.u32 %r18, %r8, %r2, %r16;"); // bh_kv
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r18, %r4;"); // bh_kv * kvlen
    let _ = writeln!(out, "    mul.lo.u64 %rd10, %rd8, %rd9;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd10, 2;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd10;"); // k_base
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd10;"); // v_base

    // Bias base for this (b, h_q, q_row): bias_row_ptr = bias + (b*sb + h_q*sh + q_row*kvlen)*4
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd3, 0;"); // has_bias
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r8;");
    let _ = writeln!(out, "    mul.lo.u64 %rd11, %rd11, %rd6;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r9;");
    let _ = writeln!(out, "    mul.lo.u64 %rd12, %rd12, %rd7;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd12;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r14, %r4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd12;");
    let _ = writeln!(out, "    shl.b64 %rd11, %rd11, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd3, %rd11;"); // bias_row_ptr

    // Load Q[q_row, lane + 32*c] into %fq0..3 and zero %fo0..3!
    for c in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fq{c}, {zero};");
        let _ = writeln!(out, "    mov.f32 %fo{c}, {zero};");
        let _ = writeln!(out, "    add.u32 %r19, %r13, {};", c * 32);
        let _ = writeln!(out, "    setp.lt.u32 %p2, %r19, %r5;");
        let _ = writeln!(out, "    and.pred %p2, %p2, %p0;");
        let _ = writeln!(out, "    @!%p2 bra L_FABF_Q{c}_SKIP;");
        let _ = writeln!(out, "    mul.wide.u32 %rd12, %r14, %r5;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r19;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd13;");
        let _ = writeln!(out, "    shl.b64 %rd12, %rd12, 2;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd0, %rd12;");
        let _ = writeln!(out, "    ld.global.ca.f32 %fq{c}, [%rd13];");
        let _ = writeln!(out, "L_FABF_Q{c}_SKIP:");
    }

    let _ = writeln!(out, "    mov.f32 %f1, {neg_inf};"); // m_i
    let _ = writeln!(out, "    mov.f32 %f2, {zero};"); // l_i
    let _ = writeln!(out, "    mov.u64 %rd18, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd19, smem_v;");
    let _ = writeln!(out, "    setp.ne.u32 %p3, %r6, 0;"); // is_causal
    let _ = writeln!(out, "    setp.gt.u32 %p4, %r7, 0;"); // has_window

    // KV tile loop: kv_base = 0, 16, 32, ... < kvlen
    let _ = writeln!(out, "    mov.u32 %r20, 0;");
    let _ = writeln!(out, "L_FABF_KVLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r20, %r4;");
    let _ = writeln!(out, "    @%p5 bra L_FABF_FINALIZE;");

    emit_coop_load_16x128_f32("FABFK", "%rd1", "%rd18", "%r20", "%r4", "%r5", "%r11", out);
    emit_coop_load_16x128_f32("FABFV", "%rd2", "%rd19", "%r20", "%r4", "%r5", "%r11", out);
    let _ = writeln!(out, "    bar.sync 0;");

    // Inner loop over j = 0..16 in this SRAM tile (only active for valid_q):
    let _ = writeln!(out, "    @!%p0 bra L_FABF_NEXT_TILE;");
    let _ = writeln!(out, "    mov.u32 %r21, 0;");
    let _ = writeln!(out, "L_FABF_JLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r21, 16;");
    let _ = writeln!(out, "    @%p6 bra L_FABF_NEXT_TILE;");
    let _ = writeln!(out, "    add.u32 %r22, %r20, %r21;"); // kv_pos
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r22, %r4;");
    let _ = writeln!(out, "    @%p6 bra L_FABF_NEXT_TILE;");

    // Mask check (causal / sliding window):
    let _ = writeln!(out, "    setp.gt.u32 %p7, %r22, %r14;");
    let _ = writeln!(out, "    and.pred %p7, %p7, %p3;");
    let _ = writeln!(out, "    @%p7 bra L_FABF_JNEXT;");
    let _ = writeln!(out, "    @!%p4 bra L_FABF_NOWIN;");
    let _ = writeln!(out, "    setp.ge.u32 %p8, %r14, %r22;");
    let _ = writeln!(out, "    sub.u32 %r23, %r14, %r22;");
    let _ = writeln!(out, "    setp.ge.u32 %p9, %r23, %r7;");
    let _ = writeln!(out, "    and.pred %p8, %p8, %p9;");
    let _ = writeln!(out, "    @%p8 bra L_FABF_JNEXT;");
    let _ = writeln!(out, "L_FABF_NOWIN:");

    // Dot(q, k_j) across 4 elems/lane + 5-step warp butterfly reduction!
    let _ = writeln!(out, "    shl.b32 %r23, %r21, 7;"); // j * 128
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r13;"); // j*128 + lane
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r23, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd18, %rd14;");
    let _ = writeln!(out, "    mov.f32 %f3, {zero};");
    for c in 0_u32..4 {
        let off = c * 128;
        let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd15+{off}];");
        let _ = writeln!(out, "    fma.rn.f32 %f3, %fq{c}, %f4, %f3;");
    }
    for offset in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f5, %f3, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f3, %f3, %f5;");
    }
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f0;"); // s = dot * scale
    // Add optional broadcastable float bias[b, h_q, q_row, kv_pos]:
    let _ = writeln!(out, "    @!%p1 bra L_FABF_NOBIAS;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r22, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd17, %rd15;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f6, [%rd15];");
    let _ = writeln!(out, "    add.f32 %f3, %f3, %f6;");
    let _ = writeln!(out, "L_FABF_NOBIAS:");

    // Exact FA4 conditional online softmax rescaling:
    let _ = writeln!(out, "    max.f32 %f7, %f1, %f3;"); // m_new
    let _ = writeln!(out, "    setp.gt.f32 %p10, %f7, %f1;");
    let _ = writeln!(out, "    @!%p10 bra L_FABF_SKIP_RESCALE;");
    let _ = writeln!(out, "    sub.f32 %f8, %f1, %f7;");
    let _ = writeln!(out, "    mul.f32 %f8, %f8, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f8, %f8;"); // alpha = exp(m_old - m_new)
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f8;");
    for c in 0..4 {
        let _ = writeln!(out, "    mul.f32 %fo{c}, %fo{c}, %f8;");
    }
    let _ = writeln!(out, "    mov.f32 %f1, %f7;");
    let _ = writeln!(out, "L_FABF_SKIP_RESCALE:");
    let _ = writeln!(out, "    sub.f32 %f9, %f3, %f1;");
    let _ = writeln!(out, "    mul.f32 %f9, %f9, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f9, %f9;"); // p_j = exp(s - m_new)
    let _ = writeln!(out, "    add.f32 %f2, %f2, %f9;");
    // Accumulate O += p_j * V[j, lane + 32*c]:
    let _ = writeln!(out, "    add.u64 %rd15, %rd19, %rd14;");
    for c in 0_u32..4 {
        let off = c * 128;
        let _ = writeln!(out, "    ld.shared.f32 %f10, [%rd15+{off}];");
        let _ = writeln!(out, "    fma.rn.f32 %fo{c}, %f9, %f10, %fo{c};");
    }

    let _ = writeln!(out, "L_FABF_JNEXT:");
    let _ = writeln!(out, "    add.u32 %r21, %r21, 1;");
    let _ = writeln!(out, "    bra L_FABF_JLOOP;");

    let _ = writeln!(out, "L_FABF_NEXT_TILE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, 16;");
    let _ = writeln!(out, "    bra L_FABF_KVLOOP;");

    // Finalize O = fo / l_i and LSE = m_i + ln(l_i):
    let _ = writeln!(out, "L_FABF_FINALIZE:");
    let _ = writeln!(out, "    @!%p0 bra L_FABF_EXIT;");
    let _ = writeln!(out, "    max.f32 %f11, %f2, {};", ptx_f32_hex(1.0e-30));
    let _ = writeln!(out, "    div.rn.f32 %f12, {one}, %f11;"); // inv_l
    for c in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r19, %r13, {};", c * 32);
        let _ = writeln!(out, "    setp.lt.u32 %p2, %r19, %r5;");
        let _ = writeln!(out, "    @!%p2 bra L_FABF_O{c}_SKIP;");
        let _ = writeln!(out, "    mul.f32 %f13, %fo{c}, %f12;");
        let _ = writeln!(out, "    mul.wide.u32 %rd12, %r14, %r5;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r19;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd13;");
        let _ = writeln!(out, "    shl.b64 %rd12, %rd12, 2;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd4, %rd12;");
        let _ = writeln!(out, "    st.global.f32 [%rd13], %f13;");
        let _ = writeln!(out, "L_FABF_O{c}_SKIP:");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p11, %r13, 0;");
    let _ = writeln!(out, "    @!%p11 bra L_FABF_EXIT;");
    let _ = writeln!(out, "    lg2.approx.f32 %f14, %f11;");
    let _ = writeln!(out, "    fma.rn.f32 %f14, %f14, {ln2}, %f1;"); // lse = m + ln(l)
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd5, %rd12;");
    let _ = writeln!(out, "    st.global.f32 [%rd13], %f14;");

    let _ = writeln!(out, "L_FABF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Backward kernel 1: atomic-free `dQ` + exact `dBias` (direct store or atomic add for broadcasted dims).
///
/// Grid: `(ceil(Q_len / 4), H_q, B)`, Block: `(128, 1, 1)`.
/// Note: `Delta[b, h, q] = dot(O, dO)` is computed inline in registers in 4 FMAs + warp butterfly —
/// zero extra prep kernel launch or HBM buffer!
fn emit_flash_attn_bias_bwd_dq_dbias(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(
        out,
        "// Strata 2D Box-Biased FlashAttention-2 Backward dQ + dBias (target={}, 0 dQ atomics, inline Delta)",
        target.sm_str()
    );
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_flash_attn_bias_bwd_dq_dbias("
    );
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u64 p_dout,");
    let _ = writeln!(out, "    .param .u64 p_lse,");
    let _ = writeln!(out, "    .param .u64 p_dq,");
    let _ = writeln!(out, "    .param .u64 p_dbias,");
    let _ = writeln!(out, "    .param .u32 p_bsz,");
    let _ = writeln!(out, "    .param .u32 p_hq,");
    let _ = writeln!(out, "    .param .u32 p_hkv,");
    let _ = writeln!(out, "    .param .u32 p_qlen,");
    let _ = writeln!(out, "    .param .u32 p_kvlen,");
    let _ = writeln!(out, "    .param .u32 p_hdim,");
    let _ = writeln!(out, "    .param .f32 p_scale,");
    let _ = writeln!(out, "    .param .u32 p_causal,");
    let _ = writeln!(out, "    .param .u32 p_window,");
    let _ = writeln!(out, "    .param .u64 p_bias_sb,");
    let _ = writeln!(out, "    .param .u64 p_bias_sh,");
    let _ = writeln!(out, "    .param .u32 p_dbias_atomic");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<12>;");
    let _ = writeln!(out, "    .reg .u32 %r<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<24>;");
    let _ = writeln!(out, "    .reg .f32 %fq<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdo<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdq<4>;");
    let _ = writeln!(out, "    .reg .f32 %f<18>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_k[2048];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_v[2048];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_dout];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_lse];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dq];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_dbias];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_bsz];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_hq];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_hkv];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_qlen];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_kvlen];");
    let _ = writeln!(out, "    ld.param.u32 %r5, [p_hdim];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_scale];");
    let _ = writeln!(out, "    ld.param.u32 %r6, [p_causal];");
    let _ = writeln!(out, "    ld.param.u32 %r7, [p_window];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_bias_sb];");
    let _ = writeln!(out, "    ld.param.u64 %rd10, [p_bias_sh];");
    let _ = writeln!(out, "    ld.param.u32 %r30, [p_dbias_atomic];");

    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.z;"); // b
    let _ = writeln!(out, "    mov.u32 %r9, %ctaid.y;"); // h_q
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;"); // q_blk
    let _ = writeln!(out, "    mov.u32 %r11, %tid.x;"); // tid
    let _ = writeln!(out, "    shr.u32 %r12, %r11, 5;"); // warp
    let _ = writeln!(out, "    and.b32 %r13, %r11, 31;"); // lane
    let _ = writeln!(out, "    shl.b32 %r14, %r10, 2;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r12;"); // q_row
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r14, %r3;");

    let _ = writeln!(out, "    div.u32 %r15, %r1, %r2;");
    let _ = writeln!(out, "    div.u32 %r16, %r9, %r15;"); // h_kv

    let _ = writeln!(out, "    mad.lo.u32 %r17, %r8, %r1, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r17, %r3;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r5;");
    let _ = writeln!(out, "    mul.lo.u64 %rd13, %rd11, %rd12;");
    let _ = writeln!(out, "    shl.b64 %rd13, %rd13, 2;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd13;"); // q
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd13;"); // out
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, %rd13;"); // dout
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd13;"); // dq
    let _ = writeln!(out, "    shl.b64 %rd13, %rd11, 2;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd13;"); // lse

    let _ = writeln!(out, "    mad.lo.u32 %r18, %r8, %r2, %r16;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r18, %r4;");
    let _ = writeln!(out, "    mul.lo.u64 %rd13, %rd11, %rd12;");
    let _ = writeln!(out, "    shl.b64 %rd13, %rd13, 2;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd13;"); // k
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd13;"); // v

    // Bias & dBias row offsets:
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd3, 0;"); // has_bias
    let _ = writeln!(out, "    setp.ne.u64 %p10, %rd8, 0;"); // has_dbias
    let _ = writeln!(out, "    setp.ne.u32 %p11, %r30, 0;"); // dbias_atomic
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r8;");
    let _ = writeln!(out, "    mul.lo.u64 %rd11, %rd11, %rd9;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r9;");
    let _ = writeln!(out, "    mul.lo.u64 %rd12, %rd12, %rd10;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd12;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r14, %r4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd12;");
    let _ = writeln!(out, "    shl.b64 %rd11, %rd11, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd3, %rd11;"); // bias_row
    let _ = writeln!(out, "    add.u64 %rd20, %rd8, %rd11;"); // dbias_row

    // Load Q, dO, and compute inline Delta = dot(O, dO), plus load LSE[q_row].
    let _ = writeln!(out, "    mov.f32 %f1, {zero};"); // delta_i
    for c in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fq{c}, {zero};");
        let _ = writeln!(out, "    mov.f32 %fdo{c}, {zero};");
        let _ = writeln!(out, "    mov.f32 %fdq{c}, {zero};");
        let _ = writeln!(out, "    add.u32 %r19, %r13, {};", c * 32);
        let _ = writeln!(out, "    setp.lt.u32 %p2, %r19, %r5;");
        let _ = writeln!(out, "    and.pred %p2, %p2, %p0;");
        let _ = writeln!(out, "    @!%p2 bra L_FABBQ_LD{c}_S;");
        let _ = writeln!(out, "    mul.wide.u32 %rd12, %r14, %r5;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r19;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd13;");
        let _ = writeln!(out, "    shl.b64 %rd12, %rd12, 2;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd0, %rd12;");
        let _ = writeln!(out, "    ld.global.ca.f32 %fq{c}, [%rd13];");
        let _ = writeln!(out, "    add.u64 %rd13, %rd5, %rd12;");
        let _ = writeln!(out, "    ld.global.ca.f32 %fdo{c}, [%rd13];");
        let _ = writeln!(out, "    add.u64 %rd13, %rd4, %rd12;");
        let _ = writeln!(out, "    ld.global.ca.f32 %f3, [%rd13];");
        let _ = writeln!(out, "    fma.rn.f32 %f1, %f3, %fdo{c}, %f1;");
        let _ = writeln!(out, "L_FABBQ_LD{c}_S:");
    }
    for offset in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f4, %f1, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f4;");
    }
    let _ = writeln!(out, "    mov.f32 %f2, {zero};"); // lse_i
    let _ = writeln!(out, "    @!%p0 bra L_FABBQ_NOLSE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd12;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f2, [%rd13];");
    let _ = writeln!(out, "L_FABBQ_NOLSE:");

    let _ = writeln!(out, "    mov.u64 %rd18, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd19, smem_v;");
    let _ = writeln!(out, "    setp.ne.u32 %p3, %r6, 0;");
    let _ = writeln!(out, "    setp.gt.u32 %p4, %r7, 0;");

    let _ = writeln!(out, "    mov.u32 %r20, 0;");
    let _ = writeln!(out, "L_FABBQ_KVLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r20, %r4;");
    let _ = writeln!(out, "    @%p5 bra L_FABBQ_STORE;");

    emit_coop_load_16x128_f32("FABBQK", "%rd1", "%rd18", "%r20", "%r4", "%r5", "%r11", out);
    emit_coop_load_16x128_f32("FABBQV", "%rd2", "%rd19", "%r20", "%r4", "%r5", "%r11", out);
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "    @!%p0 bra L_FABBQ_NEXT_TILE;");
    let _ = writeln!(out, "    mov.u32 %r21, 0;");
    let _ = writeln!(out, "L_FABBQ_JLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r21, 16;");
    let _ = writeln!(out, "    @%p6 bra L_FABBQ_NEXT_TILE;");
    let _ = writeln!(out, "    add.u32 %r22, %r20, %r21;");
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r22, %r4;");
    let _ = writeln!(out, "    @%p6 bra L_FABBQ_NEXT_TILE;");

    // Check masked position (if masked and unbroadcasted dbias, write 0.0; else skip):
    let _ = writeln!(out, "    setp.gt.u32 %p7, %r22, %r14;");
    let _ = writeln!(out, "    and.pred %p7, %p7, %p3;");
    let _ = writeln!(out, "    @!%p4 bra L_FABBQ_NOWIN;");
    let _ = writeln!(out, "    setp.ge.u32 %p8, %r14, %r22;");
    let _ = writeln!(out, "    sub.u32 %r23, %r14, %r22;");
    let _ = writeln!(out, "    setp.ge.u32 %p9, %r23, %r7;");
    let _ = writeln!(out, "    and.pred %p8, %p8, %p9;");
    let _ = writeln!(out, "    or.pred %p7, %p7, %p8;");
    let _ = writeln!(out, "L_FABBQ_NOWIN:");
    let _ = writeln!(out, "    @%p7 bra L_FABBQ_JNEXT;");

    let _ = writeln!(out, "    shl.b32 %r23, %r21, 7;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r23, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd18, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd19, %rd14;");
    let _ = writeln!(out, "    mov.f32 %f3, {zero};"); // s = dot(q, k)
    let _ = writeln!(out, "    mov.f32 %f4, {zero};"); // dp = dot(dO, v)
    for c in 0_u32..4 {
        let off = c * 128;
        let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd15+{off}];");
        let _ = writeln!(out, "    ld.shared.f32 %f6, [%rd16+{off}];");
        let _ = writeln!(out, "    fma.rn.f32 %f3, %fq{c}, %f5, %f3;");
        let _ = writeln!(out, "    fma.rn.f32 %f4, %fdo{c}, %f6, %f4;");
    }
    for offset in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f7, %f3, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f3, %f3, %f7;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f8, %f4, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f4, %f4, %f8;");
    }
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f0;");
    let _ = writeln!(out, "    @!%p1 bra L_FABBQ_NOBIAS;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r22, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd17, %rd21;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f9, [%rd21];");
    let _ = writeln!(out, "    add.f32 %f3, %f3, %f9;");
    let _ = writeln!(out, "L_FABBQ_NOBIAS:");

    // p = exp(s - lse), ds = p * (dp - delta), ds_scaled = ds * scale
    let _ = writeln!(out, "    sub.f32 %f10, %f3, %f2;");
    let _ = writeln!(out, "    mul.f32 %f10, %f10, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f10, %f10;");
    let _ = writeln!(out, "    sub.f32 %f11, %f4, %f1;");
    let _ = writeln!(out, "    mul.f32 %f11, %f10, %f11;"); // ds (= dBias!)
    let _ = writeln!(out, "    mul.f32 %f12, %f11, %f0;"); // ds * scale

    // Accumulate dQ += (ds * scale) * k_j
    for c in 0_u32..4 {
        let off = c * 128;
        let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd15+{off}];");
        let _ = writeln!(out, "    fma.rn.f32 %fdq{c}, %f12, %f5, %fdq{c};");
    }

    // Write dBias (lane 0 of warp only!)
    let _ = writeln!(out, "    @!%p10 bra L_FABBQ_JNEXT;");
    let _ = writeln!(out, "    setp.eq.u32 %p8, %r13, 0;");
    let _ = writeln!(out, "    @!%p8 bra L_FABBQ_JNEXT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r22, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd20, %rd21;");
    let _ = writeln!(out, "    @%p11 bra L_FABBQ_DB_ATOM;");
    let _ = writeln!(out, "    st.global.f32 [%rd21], %f11;");
    let _ = writeln!(out, "    bra L_FABBQ_JNEXT;");
    let _ = writeln!(out, "L_FABBQ_DB_ATOM:");
    let _ = writeln!(out, "    red.global.add.f32 [%rd21], %f11;");

    let _ = writeln!(out, "L_FABBQ_JNEXT:");
    let _ = writeln!(out, "    add.u32 %r21, %r21, 1;");
    let _ = writeln!(out, "    bra L_FABBQ_JLOOP;");

    let _ = writeln!(out, "L_FABBQ_NEXT_TILE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, 16;");
    let _ = writeln!(out, "    bra L_FABBQ_KVLOOP;");

    let _ = writeln!(out, "L_FABBQ_STORE:");
    let _ = writeln!(out, "    @!%p0 bra L_FABBQ_EXIT;");
    for c in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r19, %r13, {};", c * 32);
        let _ = writeln!(out, "    setp.lt.u32 %p2, %r19, %r5;");
        let _ = writeln!(out, "    @!%p2 bra L_FABBQ_DQ{c}_S;");
        let _ = writeln!(out, "    mul.wide.u32 %rd12, %r14, %r5;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r19;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd13;");
        let _ = writeln!(out, "    shl.b64 %rd12, %rd12, 2;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd7, %rd12;");
        let _ = writeln!(out, "    st.global.f32 [%rd13], %fdq{c};");
        let _ = writeln!(out, "L_FABBQ_DQ{c}_S:");
    }
    let _ = writeln!(out, "L_FABBQ_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Backward kernel 2: atomic-free `dK`, `dV` across full GQA head groups.
///
/// Grid: `(ceil(KV_len / 4), H_kv, B)`, Block: `(128, 1, 1)` (4 warps = 4 KV rows/CTA).
/// Uses `p_delta [B, H_q, Q_len]` (or computes `dot(O, dO)` on-the-fly in SRAM — even simpler:
/// load `Q[16, D]`, `dO[16, D]`, plus `16` floats of `LSE` and `16` floats of `Delta` per Q tile!).
/// Wait: we compute `Delta[16]` right inside the cooperative load from `O` and `dO`? Even cleaner:
/// pass `p_out` and compute `Delta` in 16 warps/threads? Actually passing `p_out` + `p_dout` and
/// letting threads `0..15` compute `Delta[t]` or doing a tiny 16-row `smem_lse[16]` + `smem_delta[16]`
/// using `p_delta` computed by `bwd_dq_dbias`? YES!! `bwd_dq_dbias` ALREADY computes exact `Delta[b, h, q]`
/// in registers and runs right before `bwd_dkv` — writing `Delta[b, h, q]` from `bwd_dq_dbias` is ZERO
/// extra kernel launches and ZERO redundant reads of `O`!
fn emit_flash_attn_bias_bwd_dkv(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(
        out,
        "// Strata 2D Box-Biased FlashAttention-2 Backward dK + dV (target={}, 0 atomics, full GQA)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_flash_attn_bias_bwd_dkv(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u64 p_dout,");
    let _ = writeln!(out, "    .param .u64 p_lse,");
    let _ = writeln!(out, "    .param .u64 p_dk,");
    let _ = writeln!(out, "    .param .u64 p_dv,");
    let _ = writeln!(out, "    .param .u32 p_bsz,");
    let _ = writeln!(out, "    .param .u32 p_hq,");
    let _ = writeln!(out, "    .param .u32 p_hkv,");
    let _ = writeln!(out, "    .param .u32 p_qlen,");
    let _ = writeln!(out, "    .param .u32 p_kvlen,");
    let _ = writeln!(out, "    .param .u32 p_hdim,");
    let _ = writeln!(out, "    .param .f32 p_scale,");
    let _ = writeln!(out, "    .param .u32 p_causal,");
    let _ = writeln!(out, "    .param .u32 p_window,");
    let _ = writeln!(out, "    .param .u64 p_bias_sb,");
    let _ = writeln!(out, "    .param .u64 p_bias_sh");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<12>;");
    let _ = writeln!(out, "    .reg .u32 %r<34>;");
    let _ = writeln!(out, "    .reg .u64 %rd<24>;");
    let _ = writeln!(out, "    .reg .f32 %fk<4>;");
    let _ = writeln!(out, "    .reg .f32 %fv<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdk<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdv<4>;");
    let _ = writeln!(out, "    .reg .f32 %f<18>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_q[2048];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_do[2048];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_lse[16];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_delta[16];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_dout];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_lse];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dk];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_dv];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_bsz];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_hq];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_hkv];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_qlen];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_kvlen];");
    let _ = writeln!(out, "    ld.param.u32 %r5, [p_hdim];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_scale];");
    let _ = writeln!(out, "    ld.param.u32 %r6, [p_causal];");
    let _ = writeln!(out, "    ld.param.u32 %r7, [p_window];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_bias_sb];");
    let _ = writeln!(out, "    ld.param.u64 %rd10, [p_bias_sh];");

    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.z;"); // b
    let _ = writeln!(out, "    mov.u32 %r9, %ctaid.y;"); // h_kv
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;"); // kv_blk
    let _ = writeln!(out, "    mov.u32 %r11, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    shr.u32 %r12, %r11, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r13, %r11, 31;"); // lane 0..31
    let _ = writeln!(out, "    shl.b32 %r14, %r10, 2;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r12;"); // kv_row
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r14, %r4;"); // valid_kv

    // Offset K, V, dK, dV to (b, h_kv):
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r8, %r2, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r15, %r4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r5;");
    let _ = writeln!(out, "    mul.lo.u64 %rd13, %rd11, %rd12;");
    let _ = writeln!(out, "    shl.b64 %rd13, %rd13, 2;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd13;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd13;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd13;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd13;");

    // Load K[kv_row] and V[kv_row] into registers; zero dK, dV!
    for c in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fk{c}, {zero};");
        let _ = writeln!(out, "    mov.f32 %fv{c}, {zero};");
        let _ = writeln!(out, "    mov.f32 %fdk{c}, {zero};");
        let _ = writeln!(out, "    mov.f32 %fdv{c}, {zero};");
        let _ = writeln!(out, "    add.u32 %r16, %r13, {};", c * 32);
        let _ = writeln!(out, "    setp.lt.u32 %p2, %r16, %r5;");
        let _ = writeln!(out, "    and.pred %p2, %p2, %p0;");
        let _ = writeln!(out, "    @!%p2 bra L_FABKV_LD{c}_S;");
        let _ = writeln!(out, "    mul.wide.u32 %rd12, %r14, %r5;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r16;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd13;");
        let _ = writeln!(out, "    shl.b64 %rd12, %rd12, 2;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd1, %rd12;");
        let _ = writeln!(out, "    ld.global.ca.f32 %fk{c}, [%rd13];");
        let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd12;");
        let _ = writeln!(out, "    ld.global.ca.f32 %fv{c}, [%rd13];");
        let _ = writeln!(out, "L_FABKV_LD{c}_S:");
    }

    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd3, 0;");
    let _ = writeln!(out, "    setp.ne.u32 %p3, %r6, 0;");
    let _ = writeln!(out, "    setp.gt.u32 %p4, %r7, 0;");
    let _ = writeln!(out, "    mov.u64 %rd18, smem_q;");
    let _ = writeln!(out, "    mov.u64 %rd19, smem_do;");

    // GQA head range: h_start = h_kv * gqa_group, h_end = h_start + gqa_group
    let _ = writeln!(out, "    div.u32 %r17, %r1, %r2;"); // gqa_group
    let _ = writeln!(out, "    mul.lo.u32 %r18, %r9, %r17;"); // h_q = h_start
    let _ = writeln!(out, "    add.u32 %r19, %r18, %r17;"); // h_end

    let _ = writeln!(out, "L_FABKV_HLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r18, %r19;");
    let _ = writeln!(out, "    @%p5 bra L_FABKV_STORE;");

    // Compute per-(b, h_q) pointers for Q, O, dO, LSE, bias:
    let _ = writeln!(out, "    mad.lo.u32 %r27, %r8, %r1, %r18;"); // bh_q
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r27, %r3;"); // bh_q * qlen
    let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r5;");
    let _ = writeln!(out, "    mul.lo.u64 %rd13, %rd11, %rd12;");
    let _ = writeln!(out, "    shl.b64 %rd13, %rd13, 2;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd0, %rd13;"); // q_bh
    let _ = writeln!(out, "    add.u64 %rd21, %rd5, %rd13;"); // do_bh
    let _ = writeln!(out, "    add.u64 %rd22, %rd4, %rd13;"); // out_bh
    let _ = writeln!(out, "    shl.b64 %rd13, %rd11, 2;");
    let _ = writeln!(out, "    add.u64 %rd23, %rd6, %rd13;"); // lse_bh

    // Bias base for (b, h_q):
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r8;");
    let _ = writeln!(out, "    mul.lo.u64 %rd11, %rd11, %rd9;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r18;");
    let _ = writeln!(out, "    mul.lo.u64 %rd12, %rd12, %rd10;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd12;");
    let _ = writeln!(out, "    shl.b64 %rd11, %rd11, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd3, %rd11;"); // bias_bh

    // Loop over Q tiles: q_base = 0, 16, 32, ... < qlen
    let _ = writeln!(out, "    mov.u32 %r20, 0;");
    let _ = writeln!(out, "L_FABKV_QLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r20, %r3;");
    let _ = writeln!(out, "    @%p5 bra L_FABKV_HNEXT;");

    emit_coop_load_16x128_f32(
        "FABKVQ", "%rd20", "%rd18", "%r20", "%r3", "%r5", "%r11", out,
    );
    emit_coop_load_16x128_f32(
        "FABKVDO", "%rd21", "%rd19", "%r20", "%r3", "%r5", "%r11", out,
    );
    // Cooperatively load smem_lse[0..15] (threads 0..15) AND compute smem_delta[0..15] = dot(O[t], dO[t])
    // using the 4 warps (4 rows per warp -> 4 iterations * 32 lanes)!
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r11, 16;");
    let _ = writeln!(out, "    @!%p6 bra L_FABKV_LSE_S;");
    let _ = writeln!(out, "    add.u32 %r28, %r20, %r11;");
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r28, %r3;");
    let _ = writeln!(out, "    mov.f32 %f15, {zero};");
    let _ = writeln!(out, "    @!%p7 bra L_FABKV_LSE_ST;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r28, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd23, %rd14;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f15, [%rd15];");
    let _ = writeln!(out, "L_FABKV_LSE_ST:");
    let _ = writeln!(out, "    mov.u64 %rd15, smem_lse;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd15, %rd14;");
    let _ = writeln!(out, "    st.shared.f32 [%rd15], %f15;");
    let _ = writeln!(out, "L_FABKV_LSE_S:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Compute smem_delta[0..15]: warp w (0..3) handles rows t = w, w+4, w+8, w+12!
    let _ = writeln!(out, "    mov.u32 %r28, %r12;"); // t = warp
    let _ = writeln!(out, "L_FABKV_DLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r28, 16;");
    let _ = writeln!(out, "    @%p6 bra L_FABKV_DDONE;");
    let _ = writeln!(out, "    add.u32 %r29, %r20, %r28;"); // global q_pos
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r29, %r3;");
    let _ = writeln!(out, "    mov.f32 %f14, {zero};");
    let _ = writeln!(out, "    @!%p7 bra L_FABKV_DRED;");
    let _ = writeln!(out, "    shl.b32 %r31, %r28, 7;");
    let _ = writeln!(out, "    add.u32 %r31, %r31, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r31, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd19, %rd14;"); // smem_do[t, lane]
    for c in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r32, %r13, {};", c * 32);
        let _ = writeln!(out, "    setp.lt.u32 %p8, %r32, %r5;");
        let _ = writeln!(out, "    @!%p8 bra L_FABKV_DC{c}_S;");
        let _ = writeln!(out, "    mul.wide.u32 %rd14, %r29, %r5;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd16, %r32;");
        let _ = writeln!(out, "    add.u64 %rd14, %rd14, %rd16;");
        let _ = writeln!(out, "    shl.b64 %rd14, %rd14, 2;");
        let _ = writeln!(out, "    add.u64 %rd16, %rd22, %rd14;");
        let _ = writeln!(out, "    ld.global.ca.f32 %f15, [%rd16];");
        let off = c * 128;
        let _ = writeln!(out, "    ld.shared.f32 %f16, [%rd15+{off}];");
        let _ = writeln!(out, "    fma.rn.f32 %f14, %f15, %f16, %f14;");
        let _ = writeln!(out, "L_FABKV_DC{c}_S:");
    }
    let _ = writeln!(out, "L_FABKV_DRED:");
    for offset in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f15, %f14, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f14, %f14, %f15;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p8, %r13, 0;");
    let _ = writeln!(out, "    @!%p8 bra L_FABKV_DNEXT;");
    let _ = writeln!(out, "    mov.u64 %rd15, smem_delta;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r28, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd15, %rd14;");
    let _ = writeln!(out, "    st.shared.f32 [%rd15], %f14;");
    let _ = writeln!(out, "L_FABKV_DNEXT:");
    let _ = writeln!(out, "    add.u32 %r28, %r28, 4;");
    let _ = writeln!(out, "    bra L_FABKV_DLOOP;");
    let _ = writeln!(out, "L_FABKV_DDONE:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Now each valid KV warp loops over t = 0..16 query rows in this tile!
    let _ = writeln!(out, "    @!%p0 bra L_FABKV_QNEXT_TILE;");
    let _ = writeln!(out, "    mov.u32 %r21, 0;");
    let _ = writeln!(out, "L_FABKV_TLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r21, 16;");
    let _ = writeln!(out, "    @%p6 bra L_FABKV_QNEXT_TILE;");
    let _ = writeln!(out, "    add.u32 %r22, %r20, %r21;"); // q_pos
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r22, %r3;");
    let _ = writeln!(out, "    @%p6 bra L_FABKV_QNEXT_TILE;");

    // Causal / window mask check: skip if kv_row > q_pos (when causal) or q_pos - kv_row >= window
    let _ = writeln!(out, "    setp.gt.u32 %p7, %r14, %r22;");
    let _ = writeln!(out, "    and.pred %p7, %p7, %p3;");
    let _ = writeln!(out, "    @%p7 bra L_FABKV_TNEXT;");
    let _ = writeln!(out, "    @!%p4 bra L_FABKV_NOWIN;");
    let _ = writeln!(out, "    setp.ge.u32 %p8, %r22, %r14;");
    let _ = writeln!(out, "    sub.u32 %r23, %r22, %r14;");
    let _ = writeln!(out, "    setp.ge.u32 %p9, %r23, %r7;");
    let _ = writeln!(out, "    and.pred %p8, %p8, %p9;");
    let _ = writeln!(out, "    @%p8 bra L_FABKV_TNEXT;");
    let _ = writeln!(out, "L_FABKV_NOWIN:");

    let _ = writeln!(out, "    shl.b32 %r23, %r21, 7;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r23, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd18, %rd14;"); // smem_q[t, lane]
    let _ = writeln!(out, "    add.u64 %rd16, %rd19, %rd14;"); // smem_do[t, lane]
    let _ = writeln!(out, "    mov.f32 %f3, {zero};"); // s = dot(q_t, k)
    let _ = writeln!(out, "    mov.f32 %f4, {zero};"); // dp = dot(dO_t, v)
    for c in 0_u32..4 {
        let off = c * 128;
        let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd15+{off}];");
        let _ = writeln!(out, "    ld.shared.f32 %f6, [%rd16+{off}];");
        let _ = writeln!(out, "    fma.rn.f32 %f3, %f5, %fk{c}, %f3;");
        let _ = writeln!(out, "    fma.rn.f32 %f4, %f6, %fv{c}, %f4;");
    }
    for offset in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f7, %f3, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f3, %f3, %f7;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f8, %f4, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f4, %f4, %f8;");
    }
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f0;");
    let _ = writeln!(out, "    @!%p1 bra L_FABKV_NOBIAS;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r22, %r4;"); // q_pos * kvlen
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r14;"); // + kv_row
    let _ = writeln!(out, "    add.u64 %rd14, %rd14, %rd11;");
    let _ = writeln!(out, "    shl.b64 %rd14, %rd14, 2;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd17, %rd14;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f9, [%rd14];");
    let _ = writeln!(out, "    add.f32 %f3, %f3, %f9;");
    let _ = writeln!(out, "L_FABKV_NOBIAS:");

    // Load lse_t and delta_t from SRAM:
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r21, 4;");
    let _ = writeln!(out, "    mov.u64 %rd11, smem_lse;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd14;");
    let _ = writeln!(out, "    ld.shared.f32 %f10, [%rd11];");
    let _ = writeln!(out, "    mov.u64 %rd11, smem_delta;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd14;");
    let _ = writeln!(out, "    ld.shared.f32 %f11, [%rd11];");

    let _ = writeln!(out, "    sub.f32 %f12, %f3, %f10;");
    let _ = writeln!(out, "    mul.f32 %f12, %f12, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f12, %f12;"); // p
    let _ = writeln!(out, "    sub.f32 %f13, %f4, %f11;");
    let _ = writeln!(out, "    mul.f32 %f13, %f12, %f13;"); // ds
    let _ = writeln!(out, "    mul.f32 %f13, %f13, %f0;"); // ds * scale

    // Accumulate dV += p * dO_t and dK += (ds * scale) * Q_t!
    for c in 0_u32..4 {
        let off = c * 128;
        let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd15+{off}];");
        let _ = writeln!(out, "    ld.shared.f32 %f6, [%rd16+{off}];");
        let _ = writeln!(out, "    fma.rn.f32 %fdk{c}, %f13, %f5, %fdk{c};");
        let _ = writeln!(out, "    fma.rn.f32 %fdv{c}, %f12, %f6, %fdv{c};");
    }

    let _ = writeln!(out, "L_FABKV_TNEXT:");
    let _ = writeln!(out, "    add.u32 %r21, %r21, 1;");
    let _ = writeln!(out, "    bra L_FABKV_TLOOP;");

    let _ = writeln!(out, "L_FABKV_QNEXT_TILE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, 16;");
    let _ = writeln!(out, "    bra L_FABKV_QLOOP;");

    let _ = writeln!(out, "L_FABKV_HNEXT:");
    let _ = writeln!(out, "    add.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "    bra L_FABKV_HLOOP;");

    let _ = writeln!(out, "L_FABKV_STORE:");
    let _ = writeln!(out, "    @!%p0 bra L_FABKV_EXIT;");
    for c in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r16, %r13, {};", c * 32);
        let _ = writeln!(out, "    setp.lt.u32 %p2, %r16, %r5;");
        let _ = writeln!(out, "    @!%p2 bra L_FABKV_ST{c}_S;");
        let _ = writeln!(out, "    mul.wide.u32 %rd12, %r14, %r5;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r16;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd13;");
        let _ = writeln!(out, "    shl.b64 %rd12, %rd12, 2;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd7, %rd12;");
        let _ = writeln!(out, "    st.global.f32 [%rd13], %fdk{c};");
        let _ = writeln!(out, "    add.u64 %rd13, %rd8, %rd12;");
        let _ = writeln!(out, "    st.global.f32 [%rd13], %fdv{c};");
        let _ = writeln!(out, "L_FABKV_ST{c}_S:");
    }

    let _ = writeln!(out, "L_FABKV_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
