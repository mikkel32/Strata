//! Milestone 38 — Cross-Op Super-Fused ViT & Transformer Block PTX Kernels:
//! 1. `strata_rt_vit_ls_dp_res_ln_fwd` / `bwd`: Single-pass fused
//!    `Bias + LayerScale + Philox-4x32-10 DropPath + Residual Add + LayerNorm` (eliminates 24 full
//!    `[N, D]` HBM round-trips per 12-layer ViT step, zero boolean DropPath mask HBM, per-CTA SRAM
//!    gradient accumulation + fire-and-forget `red.global.add.f32`).
//! 2. `strata_rt_vit_gelu_bwd_recompute`: Single-pass 2D grid-stride `d_pre + dbias + m1_recompute`
//!    reusing `tanh(u)` so `m1` (`[N, 4D]`) never needs to be saved across Transformer layers!
//! 3. `strata_rt_vit_swiglu_fwd` / `bwd`: Single-pass fused `SwiGLU` forward & backward with
//!    on-the-fly `h = silu(gate) * up` recomputation (`0` stored `h` activation!).

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M38 super-fused ViT/Transformer block kernels
/// (including `128x128` TC `FC1+Bias+GELU`).
pub fn emit_fused_vit_block_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_fused_vit_block_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M38 super-fused ViT/Transformer block kernels.
pub(crate) fn emit_fused_vit_block_kernels(target: PtxTarget, out: &mut String) {
    emit_vit_ls_dp_res_ln_fwd(target, out);
    out.push('\n');
    emit_vit_ls_dp_res_ln_bwd(target, out);
    out.push('\n');
    emit_vit_gelu_bwd_recompute(target, out);
    out.push('\n');
    emit_vit_swiglu_fwd(target, out);
    out.push('\n');
    emit_vit_swiglu_bwd(target, out);
    out.push('\n');
    crate::emit_vit_fc1_gelu_tc::emit_vit_fc1_gelu_tc_fwd(target, out);
}

#[allow(clippy::too_many_arguments)]
fn emit_load_f32_or_half(
    target: PtxTarget,
    tag: &str,
    p_half: &str,
    base_rd: &str,
    idx_rd: &str,
    dst_f: &str,
    tmp_r: &str,
    tmp_rd: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    @{p_half} bra L_FB_LH_{tag};");
    let _ = writeln!(out, "    shl.b64 {tmp_rd}, {idx_rd}, 2;");
    let _ = writeln!(out, "    add.u64 {tmp_rd}, {base_rd}, {tmp_rd};");
    let _ = writeln!(out, "    ld.global.f32 {dst_f}, [{tmp_rd}];");
    let _ = writeln!(out, "    bra L_FB_LD_{tag};");
    let _ = writeln!(out, "L_FB_LH_{tag}:");
    let _ = writeln!(out, "    shl.b64 {tmp_rd}, {idx_rd}, 1;");
    let _ = writeln!(out, "    add.u64 {tmp_rd}, {base_rd}, {tmp_rd};");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    ld.global.u16 {tmp_r}, [{tmp_rd}];");
        let _ = writeln!(out, "    shl.b32 {tmp_r}, {tmp_r}, 16;");
        let _ = writeln!(out, "    mov.b32 {dst_f}, {tmp_r};");
    } else {
        let _ = writeln!(out, "    ld.global.b16 %rh0, [{tmp_rd}];");
        let _ = writeln!(out, "    cvt.f32.f16 {dst_f}, %rh0;");
    }
    let _ = writeln!(out, "L_FB_LD_{tag}:");
}

#[allow(clippy::too_many_arguments)]
fn emit_store_f32_or_half(
    target: PtxTarget,
    tag: &str,
    p_half: &str,
    base_rd: &str,
    idx_rd: &str,
    src_f: &str,
    tmp_rd: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    @{p_half} bra L_FB_SH_{tag};");
    let _ = writeln!(out, "    shl.b64 {tmp_rd}, {idx_rd}, 2;");
    let _ = writeln!(out, "    add.u64 {tmp_rd}, {base_rd}, {tmp_rd};");
    let _ = writeln!(out, "    st.global.f32 [{tmp_rd}], {src_f};");
    let _ = writeln!(out, "    bra L_FB_SD_{tag};");
    let _ = writeln!(out, "L_FB_SH_{tag}:");
    let _ = writeln!(out, "    shl.b64 {tmp_rd}, {idx_rd}, 1;");
    let _ = writeln!(out, "    add.u64 {tmp_rd}, {base_rd}, {tmp_rd};");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.rn.bf16.f32 %rh0, {src_f};");
    } else {
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh0, {src_f};");
    }
    let _ = writeln!(out, "    st.global.b16 [{tmp_rd}], %rh0;");
    let _ = writeln!(out, "L_FB_SD_{tag}:");
}

#[allow(clippy::too_many_arguments)]
fn emit_philox_u01(
    seed_lo_r: &str,
    seed_hi_r: &str,
    sample_id_r: &str,
    c0: &str,
    c1: &str,
    c2: &str,
    c3: &str,
    k0: &str,
    k1: &str,
    t0: &str,
    t1: &str,
    out_u_f32: &str,
    out: &mut String,
) {
    let inv_u32 = ptx_f32_hex(1.0 / 4_294_967_296.0);
    let _ = writeln!(out, "    mov.u32 {c0}, {sample_id_r};");
    let _ = writeln!(out, "    mov.u32 {c1}, 0;");
    let _ = writeln!(out, "    mov.u32 {c2}, 0x6A09E667;");
    let _ = writeln!(out, "    mov.u32 {c3}, 0xBB67AE85;");
    let _ = writeln!(out, "    mov.u32 {k0}, {seed_lo_r};");
    let _ = writeln!(out, "    mov.u32 {k1}, {seed_hi_r};");
    for r in 0..10 {
        let _ = writeln!(out, "    mul.hi.u32 {t0}, {c0}, 0xD2511F53;");
        let _ = writeln!(out, "    mul.lo.u32 {c0}, {c0}, 0xD2511F53;");
        let _ = writeln!(out, "    mul.hi.u32 {t1}, {c2}, 0xCD9E8D57;");
        let _ = writeln!(out, "    mul.lo.u32 {c2}, {c2}, 0xCD9E8D57;");
        let _ = writeln!(out, "    xor.b32 {t0}, {t0}, {c1};");
        let _ = writeln!(out, "    xor.b32 {t0}, {t0}, {k0};");
        let _ = writeln!(out, "    xor.b32 {t1}, {t1}, {c3};");
        let _ = writeln!(out, "    xor.b32 {t1}, {t1}, {k1};");
        let _ = writeln!(out, "    mov.u32 {c1}, {c2};");
        let _ = writeln!(out, "    mov.u32 {c3}, {c0};");
        let _ = writeln!(out, "    mov.u32 {c0}, {t1};");
        let _ = writeln!(out, "    mov.u32 {c2}, {t0};");
        if r < 9 {
            let _ = writeln!(out, "    add.u32 {k0}, {k0}, 0x9E3779B9;");
            let _ = writeln!(out, "    add.u32 {k1}, {k1}, 0xBB67AE85;");
        }
    }
    let _ = writeln!(out, "    cvt.rn.f32.u32 {out_u_f32}, {c0};");
    let _ = writeln!(out, "    mul.f32 {out_u_f32}, {out_u_f32}, {inv_u32};");
}

/// Overflow-free `tanh(u)` via `ex2.approx.f32`: `e = exp2(-2 * log2e * |u|)`,
/// `tanh(u) = sign(u) * (1 - e) / (1 + e)`. Uses `tmp0, tmp1, p_neg`.
fn emit_tanh_safe(u_f: &str, dst_f: &str, tmp0: &str, tmp1: &str, p_neg: &str, out: &mut String) {
    let neg_2_log2e = ptx_f32_hex(-2.0 * std::f32::consts::LOG2_E);
    let one_hex = ptx_f32_hex(1.0);
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, "    abs.f32 {tmp0}, {u_f};");
    let _ = writeln!(out, "    mul.f32 {tmp0}, {tmp0}, {neg_2_log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 {tmp0}, {tmp0};");
    let _ = writeln!(out, "    sub.f32 {tmp1}, {one_hex}, {tmp0};");
    let _ = writeln!(out, "    add.f32 {tmp0}, {one_hex}, {tmp0};");
    let _ = writeln!(out, "    div.rn.f32 {dst_f}, {tmp1}, {tmp0};");
    let _ = writeln!(out, "    setp.lt.f32 {p_neg}, {u_f}, {zero_hex};");
    let _ = writeln!(out, "    neg.f32 {tmp0}, {dst_f};");
    let _ = writeln!(out, "    selp.f32 {dst_f}, {tmp0}, {dst_f}, {p_neg};");
}

/// M38 Single-Pass Fused `Bias + LayerScale + Philox DropPath + Residual + LayerNorm` Forward.
///
/// Computes:
/// - `res_out[n, d] = x[n, d] + dp_scale(n) * ls[d] * (a[n, d] + bias[d])` (zero extra HBM read!)
/// - `ln_out[n, d]  = ((res_out[n, d] - mean[n]) * rstd[n]) * ln_w[d] + ln_b[d]`
///
/// Grid: `(N, 1, 1)`, Block: `(128, 1, 1)`. Caches `res_out` in `smem_x[2048]` (`8 KiB`) for `D <= 2048`.
fn emit_vit_ls_dp_res_ln_fwd(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(out, ".visible .entry strata_rt_vit_ls_dp_res_ln_fwd(");
    let _ = writeln!(out, "    .param .u64 p_a,");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_ls,");
    let _ = writeln!(out, "    .param .u64 p_ln_w,");
    let _ = writeln!(out, "    .param .u64 p_ln_b,");
    let _ = writeln!(out, "    .param .u64 p_tok_to_sample,");
    let _ = writeln!(out, "    .param .u64 p_res_out,");
    let _ = writeln!(out, "    .param .u64 p_ln_out,");
    let _ = writeln!(out, "    .param .u64 p_mean,");
    let _ = writeln!(out, "    .param .u64 p_rstd,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_d,");
    let _ = writeln!(out, "    .param .f32 p_drop_prob,");
    let _ = writeln!(out, "    .param .u32 p_seed_lo,");
    let _ = writeln!(out, "    .param .u32 p_seed_hi,");
    let _ = writeln!(out, "    .param .f32 p_eps,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<8>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<22>;");
    let _ = writeln!(out, "    .reg .u64 %rd<18>;");
    let _ = writeln!(out, "    .reg .f32 %f<16>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_red[8];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_x[2048];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_ls];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_ln_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_ln_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_tok_to_sample];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_res_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_ln_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_mean];");
    let _ = writeln!(out, "    ld.param.u64 %rd10, [p_rstd];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    ld.param.f32 %f10, [p_drop_prob];");
    let _ = writeln!(out, "    ld.param.u32 %r9, [p_seed_lo];");
    let _ = writeln!(out, "    ld.param.u32 %r10, [p_seed_hi];");
    let _ = writeln!(out, "    ld.param.f32 %f11, [p_eps];");
    let _ = writeln!(out, "    ld.param.u32 %r7, [p_is_half];");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // row
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_FRL_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r7, 0;"); // is_half
    let _ = writeln!(out, "    setp.le.u32 %p3, %r1, 2048;"); // cache res_out in smem_x
    let _ = writeln!(out, "    setp.ne.u64 %p4, %rd2, 0;"); // has_bias

    // Compute per-row Philox DropPath scale (%f12) ONCE per row (zero HBM mask!)
    let _ = writeln!(out, "    mov.f32 %f12, {one_hex};");
    let _ = writeln!(out, "    setp.gt.f32 %p5, %f10, {zero_hex};");
    let _ = writeln!(out, "    @!%p5 bra L_FRL_DP_DONE;");
    let _ = writeln!(out, "    mov.u32 %r11, %r2;"); // default sample_id = row
    let _ = writeln!(out, "    setp.ne.u64 %p6, %rd6, 0;");
    let _ = writeln!(out, "    @!%p6 bra L_FRL_DP_RNG;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd11;");
    let _ = writeln!(out, "    ld.global.u32 %r11, [%rd11];");
    let _ = writeln!(out, "L_FRL_DP_RNG:");
    emit_philox_u01(
        "%r9", "%r10", "%r11", "%r12", "%r13", "%r14", "%r15", "%r16", "%r17", "%r18", "%r19",
        "%f13", out,
    );
    let _ = writeln!(out, "    sub.f32 %f14, {one_hex}, %f10;");
    let _ = writeln!(out, "    div.rn.f32 %f14, {one_hex}, %f14;");
    let _ = writeln!(out, "    setp.ge.f32 %p6, %f13, %f10;");
    let _ = writeln!(out, "    selp.f32 %f12, %f14, {zero_hex}, %p6;");
    let _ = writeln!(out, "L_FRL_DP_DONE:");

    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r2, %r1;"); // row_elem_base
    let _ = writeln!(out, "    mov.u64 %rd12, smem_x;");

    // Pass 1: compute res_out = x + dp_scale * ls * (a + bias), store res_out + cache in smem_x, reduce sum/sum_sq
    let _ = writeln!(out, "    mov.f32 %f0, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_FRL_P1:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_FRL_RED;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r6;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd11, %rd13;"); // row*D + d
    let _ = writeln!(out, "    shl.b64 %rd15, %rd13, 2;"); // d * 4
    emit_load_f32_or_half(
        target, "FRLA", "%p2", "%rd0", "%rd14", "%f2", "%r8", "%rd16", out,
    );
    emit_load_f32_or_half(
        target, "FRLX", "%p2", "%rd1", "%rd14", "%f3", "%r8", "%rd16", out,
    );
    let _ = writeln!(out, "    @!%p4 bra L_FRL_NOBIAS;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd2, %rd15;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd16];");
    let _ = writeln!(out, "    add.f32 %f2, %f2, %f4;");
    let _ = writeln!(out, "L_FRL_NOBIAS:");
    let _ = writeln!(out, "    add.u64 %rd16, %rd3, %rd15;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd16];"); // ls[d]
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f12;"); // ls[d] * dp_scale
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f2, %f4, %f3;"); // res_val
    emit_store_f32_or_half(target, "FRLR", "%p2", "%rd7", "%rd14", "%f2", "%rd16", out);
    // Keep exact stored representation (f16/bf16 rounded if half) so LN matches unfused bit-for-bit?
    // Even better: compute LN in exact FP32 from res_val (higher numerical quality, matches PyTorch FP32 LN!)
    let _ = writeln!(out, "    @!%p3 bra L_FRL_NOCACHE;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd12, %rd15;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %f2;");
    let _ = writeln!(out, "L_FRL_NOCACHE:");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f2, %f2, %f1;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_FRL_P1;");

    let _ = writeln!(out, "L_FRL_RED:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f0, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f3, %f1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
    }
    let _ = writeln!(out, "    mov.u64 %rd17, smem_red;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r5, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_FRL_SYNC;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd17, %rd15;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %f0;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16+16], %f1;");
    let _ = writeln!(out, "L_FRL_SYNC:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f0, [%rd17];");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd17+4];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd17+8];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd17+12];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd17+16];");
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd17+20];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd17+24];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd17+28];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");

    let _ = writeln!(out, "    cvt.rn.f32.u32 %f4, %r1;");
    let _ = writeln!(out, "    div.rn.f32 %f5, %f0, %f4;"); // mean
    let _ = writeln!(out, "    div.rn.f32 %f6, %f1, %f4;");
    let _ = writeln!(out, "    mul.f32 %f7, %f5, %f5;");
    let _ = writeln!(out, "    sub.f32 %f6, %f6, %f7;");
    let _ = writeln!(out, "    max.f32 %f6, %f6, {zero_hex};");
    let _ = writeln!(out, "    add.f32 %f6, %f6, %f11;");
    let _ = writeln!(out, "    rsqrt.approx.f32 %f7, %f6;"); // rstd

    let _ = writeln!(out, "    setp.eq.u32 %p1, %r3, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_FRL_P2_INIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd9, %rd15;");
    let _ = writeln!(out, "    st.global.f32 [%rd16], %f5;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd15;");
    let _ = writeln!(out, "    st.global.f32 [%rd16], %f7;");

    let _ = writeln!(out, "L_FRL_P2_INIT:");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_FRL_P2:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_FRL_EXIT;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r6;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd11, %rd13;");
    let _ = writeln!(out, "    shl.b64 %rd15, %rd13, 2;");
    let _ = writeln!(out, "    @!%p3 bra L_FRL_P2_GLD;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd12, %rd15;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd16];");
    let _ = writeln!(out, "    bra L_FRL_P2_NORM;");
    let _ = writeln!(out, "L_FRL_P2_GLD:");
    emit_load_f32_or_half(
        target, "FRLP2", "%p2", "%rd7", "%rd14", "%f2", "%r8", "%rd16", out,
    );
    let _ = writeln!(out, "L_FRL_P2_NORM:");
    let _ = writeln!(out, "    add.u64 %rd16, %rd4, %rd15;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd16];"); // ln_w
    let _ = writeln!(out, "    add.u64 %rd16, %rd5, %rd15;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd16];"); // ln_b
    let _ = writeln!(out, "    sub.f32 %f2, %f2, %f5;");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f7;");
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f2, %f3, %f4;");
    emit_store_f32_or_half(target, "FRLLN", "%p2", "%rd8", "%rd14", "%f2", "%rd16", out);
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_FRL_P2;");
    let _ = writeln!(out, "L_FRL_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M38 Single-Pass 256-Thread Register-Resident Fused Backward for
/// `Bias + LayerScale + Philox DropPath + Residual + LayerNorm`.
///
/// Fast path (`D <= 1024`, covering ViT-Tiny/Small/Base/Large `D=192..1024`):
/// - `256` threads (`8` warps) -> only `4` elements/thread (`k=0..3`, `~96` regs, `64 B` SRAM)!
/// - Loads `ln_w`, `ls`, `bias` ONCE into registers before the row loop (`0` per-row weight loads!).
/// - Reads `dln_out` & `res_out` ONCE in Pass 1 (caches `%fdy<4>`, `%fxh<4>` -> ZERO Pass-2 HBM re-reads!).
/// - Accumulates `dln_w`, `dln_b`, `dls`, `dbias` in registers (`%fdlw<4>`, `%fdlb<4>`, `%fdls<4>`,
///   `%fdb<4>`) and flushes ONCE per CTA via fire-and-forget `red.global.add.f32`!
///
/// Grid: `(min(N, 80), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_vit_ls_dp_res_ln_bwd(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(out, ".visible .entry strata_rt_vit_ls_dp_res_ln_bwd(");
    let _ = writeln!(out, "    .param .u64 p_dln_out,");
    let _ = writeln!(out, "    .param .u64 p_dres_in,");
    let _ = writeln!(out, "    .param .u64 p_a,");
    let _ = writeln!(out, "    .param .u64 p_res_out,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_ls,");
    let _ = writeln!(out, "    .param .u64 p_ln_w,");
    let _ = writeln!(out, "    .param .u64 p_mean,");
    let _ = writeln!(out, "    .param .u64 p_rstd,");
    let _ = writeln!(out, "    .param .u64 p_tok_to_sample,");
    let _ = writeln!(out, "    .param .u64 p_da,");
    let _ = writeln!(out, "    .param .u64 p_dx,");
    let _ = writeln!(out, "    .param .u64 p_dls,");
    let _ = writeln!(out, "    .param .u64 p_dbias,");
    let _ = writeln!(out, "    .param .u64 p_dln_w,");
    let _ = writeln!(out, "    .param .u64 p_dln_b,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_d,");
    let _ = writeln!(out, "    .param .f32 p_drop_prob,");
    let _ = writeln!(out, "    .param .u32 p_seed_lo,");
    let _ = writeln!(out, "    .param .u32 p_seed_hi,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, ".maxntid 256, 1, 1");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<12>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<24>;");
    let _ = writeln!(out, "    .reg .u64 %rd<26>;");
    let _ = writeln!(out, "    .reg .f32 %f<20>;");
    // Register-resident caches for D <= 1024 (4 elems/thread x 256 threads = 1024!)
    let _ = writeln!(out, "    .reg .f32 %flw<4>;");
    let _ = writeln!(out, "    .reg .f32 %fls<4>;");
    let _ = writeln!(out, "    .reg .f32 %fbi<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdy<4>;");
    let _ = writeln!(out, "    .reg .f32 %fxh<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdlw<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdlb<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdls<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdb<4>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_red[16];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dln_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_dres_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_res_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_ls];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_ln_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_mean];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_rstd];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_tok_to_sample];");
    let _ = writeln!(out, "    ld.param.u64 %rd10, [p_da];");
    let _ = writeln!(out, "    ld.param.u64 %rd11, [p_dx];");
    let _ = writeln!(out, "    ld.param.u64 %rd12, [p_dls];");
    let _ = writeln!(out, "    ld.param.u64 %rd13, [p_dbias];");
    let _ = writeln!(out, "    ld.param.u64 %rd14, [p_dln_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd15, [p_dln_b];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    ld.param.f32 %f14, [p_drop_prob];");
    let _ = writeln!(out, "    ld.param.u32 %r11, [p_seed_lo];");
    let _ = writeln!(out, "    ld.param.u32 %r12, [p_seed_hi];");
    let _ = writeln!(out, "    ld.param.u32 %r7, [p_is_half];");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // row
    let _ = writeln!(out, "    mov.u32 %r8, %nctaid.x;"); // stride
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_FRLB_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid 0..255
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp 0..7
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r7, 0;"); // is_half
    let _ = writeln!(out, "    setp.ne.u64 %p4, %rd1, 0;"); // has_dres_in
    let _ = writeln!(out, "    setp.ne.u64 %p5, %rd4, 0;"); // has_bias
    let _ = writeln!(out, "    setp.ne.u64 %p6, %rd13, 0;"); // has_dbias
    let _ = writeln!(out, "    mov.u64 %rd20, smem_red;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f19, %r1;");
    let _ = writeln!(out, "    div.rn.f32 %f19, {one_hex}, %f19;"); // 1 / D

    let _ = writeln!(out, "    setp.gt.u32 %p10, %r1, 1024;");
    let _ = writeln!(out, "    @%p10 bra L_FRLB_BIG_ROW;");

    // ---- FAST PATH (D <= 1024): Hoist ln_w, ls, bias into 4x3 registers ONCE! ----
    for k in 0_u32..4 {
        let off = k * 256;
        let _ = writeln!(out, "    mov.f32 %fdlw{k}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fdlb{k}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fdls{k}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fdb{k}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %flw{k}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fls{k}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fbi{k}, {zero_hex};");
        let _ = writeln!(out, "    add.u32 %r6, %r3, {off};");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r6, %r1;");
        let _ = writeln!(out, "    @!%p1 bra L_FRLB_H_{k};");
        let _ = writeln!(out, "    mul.wide.u32 %rd16, %r6, 4;");
        let _ = writeln!(out, "    add.u64 %rd17, %rd6, %rd16;");
        let _ = writeln!(out, "    ld.global.nc.f32 %flw{k}, [%rd17];");
        let _ = writeln!(out, "    add.u64 %rd17, %rd5, %rd16;");
        let _ = writeln!(out, "    ld.global.nc.f32 %fls{k}, [%rd17];");
        let _ = writeln!(out, "    @!%p5 bra L_FRLB_H_{k};");
        let _ = writeln!(out, "    add.u64 %rd17, %rd4, %rd16;");
        let _ = writeln!(out, "    ld.global.nc.f32 %fbi{k}, [%rd17];");
        let _ = writeln!(out, "L_FRLB_H_{k}:");
    }

    // Outer row loop (D <= 1024, 256 threads, <=104 regs, 64 B SRAM, 2 CTAs/SM = 512 thr/SM!)
    let _ = writeln!(out, "L_FRLB_ROW:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_FRLB_FLUSH;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd7, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd17];");
    let _ = writeln!(out, "    add.u64 %rd17, %rd8, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f6, [%rd17];");
    let _ = writeln!(out, "    mul.wide.u32 %rd18, %r2, %r1;");

    // Recompute Philox dp_scale (%f16) ONCE per row
    let _ = writeln!(out, "    mov.f32 %f16, {one_hex};");
    let _ = writeln!(out, "    setp.gt.f32 %p7, %f14, {zero_hex};");
    let _ = writeln!(out, "    @!%p7 bra L_FRLB_DP_DONE;");
    let _ = writeln!(out, "    mov.u32 %r13, %r2;");
    let _ = writeln!(out, "    setp.ne.u64 %p8, %rd9, 0;");
    let _ = writeln!(out, "    @!%p8 bra L_FRLB_DP_RNG;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd9, %rd16;");
    let _ = writeln!(out, "    ld.global.u32 %r13, [%rd17];");
    let _ = writeln!(out, "L_FRLB_DP_RNG:");
    emit_philox_u01(
        "%r11", "%r12", "%r13", "%r14", "%r15", "%r16", "%r17", "%r18", "%r19", "%r20", "%r21",
        "%f17", out,
    );
    let _ = writeln!(out, "    sub.f32 %f18, {one_hex}, %f14;");
    let _ = writeln!(out, "    div.rn.f32 %f18, {one_hex}, %f18;");
    let _ = writeln!(out, "    setp.ge.f32 %p8, %f17, %f14;");
    let _ = writeln!(out, "    selp.f32 %f16, %f18, {zero_hex}, %p8;");
    let _ = writeln!(out, "L_FRLB_DP_DONE:");

    // Pass 1: single HBM read of dln_out & res_out -> cache %fdy{k}, %fxh{k}, update %fdlw{k}/%fdlb{k}
    let _ = writeln!(out, "    mov.f32 %f0, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    for k in 0_u32..4 {
        let off = k * 256;
        let _ = writeln!(out, "    add.u32 %r6, %r3, {off};");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r6, %r1;");
        let _ = writeln!(out, "    @!%p1 bra L_FRLB_P1_{k};");
        let _ = writeln!(out, "    cvt.u64.u32 %rd19, %r6;");
        let _ = writeln!(out, "    add.u64 %rd25, %rd18, %rd19;");
        emit_load_f32_or_half(
            target,
            &format!("F1DY{k}"),
            "%p2",
            "%rd0",
            "%rd25",
            &format!("%fdy{k}"),
            "%r10",
            "%rd17",
            out,
        );
        emit_load_f32_or_half(
            target,
            &format!("F1X{k}"),
            "%p2",
            "%rd3",
            "%rd25",
            &format!("%fxh{k}"),
            "%r10",
            "%rd17",
            out,
        );
        let _ = writeln!(out, "    sub.f32 %fxh{k}, %fxh{k}, %f5;");
        let _ = writeln!(out, "    mul.f32 %fxh{k}, %fxh{k}, %f6;");
        let _ = writeln!(out, "    mul.f32 %f7, %fdy{k}, %flw{k};");
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f7;");
        let _ = writeln!(out, "    fma.rn.f32 %f1, %f7, %fxh{k}, %f1;");
        let _ = writeln!(out, "    fma.rn.f32 %fdlw{k}, %fdy{k}, %fxh{k}, %fdlw{k};");
        let _ = writeln!(out, "    add.f32 %fdlb{k}, %fdlb{k}, %fdy{k};");
        let _ = writeln!(out, "L_FRLB_P1_{k}:");
    }

    // 8-warp reduction via smem_red[16] (64 bytes!)
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f0, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f3, %f1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r5, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_FRLB_SYNC;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd20, %rd16;");
    let _ = writeln!(out, "    st.shared.f32 [%rd17], %f0;");
    let _ = writeln!(out, "    st.shared.f32 [%rd17+32], %f1;");
    let _ = writeln!(out, "L_FRLB_SYNC:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f0, [%rd20];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd20+{}];", w * 4);
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    }
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd20+32];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd20+{}];", 32 + w * 4);
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
    }
    let _ = writeln!(out, "    mul.f32 %f0, %f0, %f19;");
    let _ = writeln!(out, "    mul.f32 %f1, %f1, %f19;");

    // Pass 2: ZERO reads of dln_out/res_out/ln_w/ls/bias! Only reads a (+ optional dres_in), writes dx & da!
    for k in 0_u32..4 {
        let off = k * 256;
        let _ = writeln!(out, "    add.u32 %r6, %r3, {off};");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r6, %r1;");
        let _ = writeln!(out, "    @!%p1 bra L_FRLB_P2_{k};");
        let _ = writeln!(out, "    cvt.u64.u32 %rd19, %r6;");
        let _ = writeln!(out, "    add.u64 %rd25, %rd18, %rd19;");
        let _ = writeln!(out, "    mul.f32 %f7, %fdy{k}, %flw{k};");
        let _ = writeln!(out, "    fma.rn.f32 %f8, %fxh{k}, %f1, %f0;");
        let _ = writeln!(out, "    sub.f32 %f7, %f7, %f8;");
        let _ = writeln!(out, "    mul.f32 %f7, %f7, %f6;");
        let _ = writeln!(out, "    @!%p4 bra L_FRLB_NODR_{k};");
        emit_load_f32_or_half(
            target,
            &format!("F2DR{k}"),
            "%p2",
            "%rd1",
            "%rd25",
            "%f8",
            "%r10",
            "%rd17",
            out,
        );
        let _ = writeln!(out, "    add.f32 %f7, %f7, %f8;");
        let _ = writeln!(out, "L_FRLB_NODR_{k}:");
        emit_store_f32_or_half(
            target,
            &format!("F2DX{k}"),
            "%p2",
            "%rd11",
            "%rd25",
            "%f7",
            "%rd17",
            out,
        );
        let _ = writeln!(out, "    mul.f32 %f8, %f7, %f16;");
        let _ = writeln!(out, "    mul.f32 %f11, %f8, %fls{k};");
        emit_store_f32_or_half(
            target,
            &format!("F2DA{k}"),
            "%p2",
            "%rd10",
            "%rd25",
            "%f11",
            "%rd17",
            out,
        );
        emit_load_f32_or_half(
            target,
            &format!("F2A{k}"),
            "%p2",
            "%rd2",
            "%rd25",
            "%f12",
            "%r10",
            "%rd17",
            out,
        );
        let _ = writeln!(out, "    add.f32 %f12, %f12, %fbi{k};");
        let _ = writeln!(out, "    fma.rn.f32 %fdls{k}, %f8, %f12, %fdls{k};");
        let _ = writeln!(out, "    add.f32 %fdb{k}, %fdb{k}, %f11;");
        let _ = writeln!(out, "L_FRLB_P2_{k}:");
    }
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r2, %r2, %r8;");
    let _ = writeln!(out, "    bra L_FRLB_ROW;");

    // Flush register accumulators ONCE per CTA with fire-and-forget `red.global.add.f32`!
    let _ = writeln!(out, "L_FRLB_FLUSH:");
    for k in 0_u32..4 {
        let off = k * 256;
        let _ = writeln!(out, "    add.u32 %r6, %r3, {off};");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r6, %r1;");
        let _ = writeln!(out, "    @!%p1 bra L_FRLB_FL_{k};");
        let _ = writeln!(out, "    mul.wide.u32 %rd16, %r6, 4;");
        let _ = writeln!(out, "    add.u64 %rd17, %rd14, %rd16;");
        let _ = writeln!(out, "    red.global.add.f32 [%rd17], %fdlw{k};");
        let _ = writeln!(out, "    add.u64 %rd17, %rd15, %rd16;");
        let _ = writeln!(out, "    red.global.add.f32 [%rd17], %fdlb{k};");
        let _ = writeln!(out, "    add.u64 %rd17, %rd12, %rd16;");
        let _ = writeln!(out, "    red.global.add.f32 [%rd17], %fdls{k};");
        let _ = writeln!(out, "    @!%p6 bra L_FRLB_FL_{k};");
        let _ = writeln!(out, "    add.u64 %rd17, %rd13, %rd16;");
        let _ = writeln!(out, "    red.global.add.f32 [%rd17], %fdb{k};");
        let _ = writeln!(out, "L_FRLB_FL_{k}:");
    }
    let _ = writeln!(out, "    ret;");

    // ---- ARBITRARY LARGE-D FALLBACK (D > 1024, stride 256) ----
    let _ = writeln!(out, "L_FRLB_BIG_ROW:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_FRLB_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd7, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd17];");
    let _ = writeln!(out, "    add.u64 %rd17, %rd8, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f6, [%rd17];");
    let _ = writeln!(out, "    mul.wide.u32 %rd18, %r2, %r1;");
    let _ = writeln!(out, "    mov.f32 %f16, {one_hex};");
    let _ = writeln!(out, "    setp.gt.f32 %p7, %f14, {zero_hex};");
    let _ = writeln!(out, "    @!%p7 bra L_FRLB_BDP_D;");
    let _ = writeln!(out, "    mov.u32 %r13, %r2;");
    let _ = writeln!(out, "    setp.ne.u64 %p8, %rd9, 0;");
    let _ = writeln!(out, "    @!%p8 bra L_FRLB_BDP_R;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd9, %rd16;");
    let _ = writeln!(out, "    ld.global.u32 %r13, [%rd17];");
    let _ = writeln!(out, "L_FRLB_BDP_R:");
    emit_philox_u01(
        "%r11", "%r12", "%r13", "%r14", "%r15", "%r16", "%r17", "%r18", "%r19", "%r20", "%r21",
        "%f17", out,
    );
    let _ = writeln!(out, "    sub.f32 %f18, {one_hex}, %f14;");
    let _ = writeln!(out, "    div.rn.f32 %f18, {one_hex}, %f18;");
    let _ = writeln!(out, "    setp.ge.f32 %p8, %f17, %f14;");
    let _ = writeln!(out, "    selp.f32 %f16, %f18, {zero_hex}, %p8;");
    let _ = writeln!(out, "L_FRLB_BDP_D:");
    let _ = writeln!(out, "    mov.f32 %f0, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_FRLB_BP1:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_FRLB_BRED;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd19, %r6;");
    let _ = writeln!(out, "    add.u64 %rd25, %rd18, %rd19;");
    let _ = writeln!(out, "    shl.b64 %rd16, %rd19, 2;");
    emit_load_f32_or_half(
        target, "FB1DY", "%p2", "%rd0", "%rd25", "%f2", "%r10", "%rd17", out,
    );
    emit_load_f32_or_half(
        target, "FB1X", "%p2", "%rd3", "%rd25", "%f3", "%r10", "%rd17", out,
    );
    let _ = writeln!(out, "    add.u64 %rd17, %rd6, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd17];");
    let _ = writeln!(out, "    sub.f32 %f3, %f3, %f5;");
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f6;");
    let _ = writeln!(out, "    mul.f32 %f7, %f2, %f4;");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f7;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f7, %f3, %f1;");
    let _ = writeln!(out, "    mul.f32 %f8, %f2, %f3;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd14, %rd16;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd17], %f8;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd15, %rd16;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd17], %f2;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 256;");
    let _ = writeln!(out, "    bra L_FRLB_BP1;");
    let _ = writeln!(out, "L_FRLB_BRED:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f0, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f3, %f1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r5, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_FRLB_BSYNC;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd20, %rd16;");
    let _ = writeln!(out, "    st.shared.f32 [%rd17], %f0;");
    let _ = writeln!(out, "    st.shared.f32 [%rd17+32], %f1;");
    let _ = writeln!(out, "L_FRLB_BSYNC:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f0, [%rd20];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd20+{}];", w * 4);
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    }
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd20+32];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd20+{}];", 32 + w * 4);
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
    }
    let _ = writeln!(out, "    mul.f32 %f0, %f0, %f19;");
    let _ = writeln!(out, "    mul.f32 %f1, %f1, %f19;");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_FRLB_BP2:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_FRLB_BNEXT;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd19, %r6;");
    let _ = writeln!(out, "    add.u64 %rd25, %rd18, %rd19;");
    let _ = writeln!(out, "    shl.b64 %rd16, %rd19, 2;");
    emit_load_f32_or_half(
        target, "FB2DY", "%p2", "%rd0", "%rd25", "%f2", "%r10", "%rd17", out,
    );
    emit_load_f32_or_half(
        target, "FB2X", "%p2", "%rd3", "%rd25", "%f3", "%r10", "%rd17", out,
    );
    let _ = writeln!(out, "    add.u64 %rd17, %rd6, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd17];");
    let _ = writeln!(out, "    sub.f32 %f3, %f3, %f5;");
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f6;");
    let _ = writeln!(out, "    mul.f32 %f7, %f2, %f4;");
    let _ = writeln!(out, "    fma.rn.f32 %f8, %f3, %f1, %f0;");
    let _ = writeln!(out, "    sub.f32 %f7, %f7, %f8;");
    let _ = writeln!(out, "    mul.f32 %f7, %f7, %f6;");
    let _ = writeln!(out, "    @!%p4 bra L_FRLB_BNODR;");
    emit_load_f32_or_half(
        target, "FB2DR", "%p2", "%rd1", "%rd25", "%f8", "%r10", "%rd17", out,
    );
    let _ = writeln!(out, "    add.f32 %f7, %f7, %f8;");
    let _ = writeln!(out, "L_FRLB_BNODR:");
    emit_store_f32_or_half(
        target, "FB2DX", "%p2", "%rd11", "%rd25", "%f7", "%rd17", out,
    );
    let _ = writeln!(out, "    mul.f32 %f8, %f7, %f16;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd5, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f9, [%rd17];");
    let _ = writeln!(out, "    mul.f32 %f11, %f8, %f9;");
    emit_store_f32_or_half(
        target, "FB2DA", "%p2", "%rd10", "%rd25", "%f11", "%rd17", out,
    );
    emit_load_f32_or_half(
        target, "FB2A", "%p2", "%rd2", "%rd25", "%f12", "%r10", "%rd17", out,
    );
    let _ = writeln!(out, "    @!%p5 bra L_FRLB_BNOB;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd4, %rd16;");
    let _ = writeln!(out, "    ld.global.f32 %f13, [%rd17];");
    let _ = writeln!(out, "    add.f32 %f12, %f12, %f13;");
    let _ = writeln!(out, "L_FRLB_BNOB:");
    let _ = writeln!(out, "    mul.f32 %f12, %f8, %f12;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd12, %rd16;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd17], %f12;");
    let _ = writeln!(out, "    @!%p6 bra L_FRLB_BP2N;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd13, %rd16;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd17], %f11;");
    let _ = writeln!(out, "L_FRLB_BP2N:");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 256;");
    let _ = writeln!(out, "    bra L_FRLB_BP2;");
    let _ = writeln!(out, "L_FRLB_BNEXT:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r2, %r2, %r8;");
    let _ = writeln!(out, "    bra L_FRLB_BIG_ROW;");
    let _ = writeln!(out, "L_FRLB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M38 Single-Pass Fused `GELU-Bwd + dbias + m1_recompute` (`Grid = (ceil(D/128), min(ceil(N/16), 128), 1)`,
/// `Block = (128, 1, 1)`). Eliminates saving `m1` (`[N, 4D]`) across Transformer layers!
fn emit_vit_gelu_bwd_recompute(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let half_hex = ptx_f32_hex(0.5);
    let one_hex = ptx_f32_hex(1.0);
    let sqrt_2_pi = ptx_f32_hex(0.797_884_6_f32);
    let c_gelu = ptx_f32_hex(0.044_715_f32);
    let c3_gelu = ptx_f32_hex(3.0 * 0.044_715_f32);

    let _ = writeln!(out, ".visible .entry strata_rt_vit_gelu_bwd_recompute(");
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_pre,");
    let _ = writeln!(out, "    .param .u64 p_dpre,");
    let _ = writeln!(out, "    .param .u64 p_m1_out,");
    let _ = writeln!(out, "    .param .u64 p_dbias,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_d,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<14>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_pre];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_dpre];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_m1_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_dbias];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_is_half];");

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r3, %r3, 7;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    add.u32 %r3, %r3, %r4;"); // d
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_GBR_EXIT;");

    let _ = writeln!(out, "    setp.ne.u32 %p1, %r2, 0;"); // is_half
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd3, 0;"); // write_m1
    let _ = writeln!(out, "    setp.ne.u64 %p3, %rd4, 0;"); // write_dbias

    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;"); // row
    let _ = writeln!(out, "    mov.u32 %r6, %nctaid.y;"); // row_stride
    let _ = writeln!(out, "    cvt.u64.u32 %rd5, %r3;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd6, %r1;"); // D
    let _ = writeln!(out, "    mov.f32 %f0, {zero_hex};"); // dbias_acc

    let _ = writeln!(out, "L_GBR_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p4, %r5, %r0;");
    let _ = writeln!(out, "    @%p4 bra L_GBR_FLUSH;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r5, %r1;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd5;"); // row*D + d
    emit_load_f32_or_half(
        target, "GBRDY", "%p1", "%rd0", "%rd7", "%f1", "%r7", "%rd8", out,
    );
    emit_load_f32_or_half(
        target, "GBRPR", "%p1", "%rd1", "%rd7", "%f2", "%r7", "%rd8", out,
    );
    // u = sqrt(2/pi) * (x + c * x^3)
    let _ = writeln!(out, "    mul.f32 %f3, %f2, %f2;"); // x^2
    let _ = writeln!(out, "    fma.rn.f32 %f4, %f3, {c_gelu}, {one_hex};");
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f2;");
    let _ = writeln!(out, "    mul.f32 %f4, %f4, {sqrt_2_pi};"); // u
    emit_tanh_safe("%f4", "%f5", "%f6", "%f7", "%p5", out); // %f5 = t = tanh(u)
    // m1_recomp = 0.5 * x * (1 + t)
    let _ = writeln!(out, "    add.f32 %f6, {one_hex}, %f5;"); // 1 + t
    let _ = writeln!(out, "    mul.f32 %f7, %f2, {half_hex};"); // 0.5 * x
    let _ = writeln!(out, "    @!%p2 bra L_GBR_NOM1;");
    let _ = writeln!(out, "    mul.f32 %f8, %f7, %f6;");
    emit_store_f32_or_half(target, "GBRM1", "%p1", "%rd3", "%rd7", "%f8", "%rd8", out);
    let _ = writeln!(out, "L_GBR_NOM1:");
    // gelu'(x) = 0.5*(1+t) + 0.5*x * (1 - t^2) * sqrt(2/pi) * (1 + 3*c*x^2)
    let _ = writeln!(out, "    mul.f32 %f8, %f5, %f5;");
    let _ = writeln!(out, "    sub.f32 %f8, {one_hex}, %f8;"); // sech^2
    let _ = writeln!(out, "    fma.rn.f32 %f9, %f3, {c3_gelu}, {one_hex};");
    let _ = writeln!(out, "    mul.f32 %f9, %f9, {sqrt_2_pi};"); // du/dx
    let _ = writeln!(out, "    mul.f32 %f8, %f8, %f9;");
    let _ = writeln!(out, "    mul.f32 %f6, %f6, {half_hex};"); // 0.5*(1+t)
    let _ = writeln!(out, "    fma.rn.f32 %f6, %f7, %f8, %f6;"); // gelu'(x)
    let _ = writeln!(out, "    mul.f32 %f10, %f1, %f6;"); // d_pre
    emit_store_f32_or_half(target, "GBRDP", "%p1", "%rd2", "%rd7", "%f10", "%rd8", out);
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f10;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r6;");
    let _ = writeln!(out, "    bra L_GBR_LOOP;");

    let _ = writeln!(out, "L_GBR_FLUSH:");
    let _ = writeln!(out, "    @!%p3 bra L_GBR_EXIT;");
    let _ = writeln!(out, "    shl.b64 %rd9, %rd5, 2;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd4, %rd9;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd9], %f0;");
    let _ = writeln!(out, "L_GBR_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M38 Single-Pass Fused `SwiGLU` Forward: `h = silu(gate) * up` (native `f32`/`half`).
/// Grid: `(ceil(total / 256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_vit_swiglu_fwd(target: PtxTarget, out: &mut String) {
    let neg_log2e = ptx_f32_hex(-std::f32::consts::LOG2_E);
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(out, ".visible .entry strata_rt_vit_swiglu_fwd(");
    let _ = writeln!(out, "    .param .u64 p_gate,");
    let _ = writeln!(out, "    .param .u64 p_up,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_total,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_gate];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_up];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_total];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p1, %r1, 0;");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r2, %r2, 8;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    add.u32 %r2, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_SWF_EXIT;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd3, %r2;");

    emit_load_f32_or_half(
        target, "SWFG", "%p1", "%rd0", "%rd3", "%f0", "%r4", "%rd4", out,
    );
    emit_load_f32_or_half(
        target, "SWFU", "%p1", "%rd1", "%rd3", "%f1", "%r4", "%rd4", out,
    );
    let _ = writeln!(out, "    mul.f32 %f2, %f0, {neg_log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f2, %f2;");
    let _ = writeln!(out, "    add.f32 %f2, {one_hex}, %f2;");
    let _ = writeln!(out, "    div.rn.f32 %f2, {one_hex}, %f2;"); // sigmoid(gate)
    let _ = writeln!(out, "    mul.f32 %f3, %f0, %f2;"); // silu(gate)
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f1;"); // silu(gate) * up
    emit_store_f32_or_half(target, "SWFO", "%p1", "%rd2", "%rd3", "%f3", "%rd4", out);
    let _ = writeln!(out, "L_SWF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M38 Single-Pass Fused `SwiGLU` Backward + Optional `h = silu(gate) * up` Recomputation.
/// Eliminates storing `h` across layers! Grid: `(ceil(total / 256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_vit_swiglu_bwd(target: PtxTarget, out: &mut String) {
    let neg_log2e = ptx_f32_hex(-std::f32::consts::LOG2_E);
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(out, ".visible .entry strata_rt_vit_swiglu_bwd(");
    let _ = writeln!(out, "    .param .u64 p_dh,");
    let _ = writeln!(out, "    .param .u64 p_gate,");
    let _ = writeln!(out, "    .param .u64 p_up,");
    let _ = writeln!(out, "    .param .u64 p_dgate,");
    let _ = writeln!(out, "    .param .u64 p_dup,");
    let _ = writeln!(out, "    .param .u64 p_h_out,");
    let _ = writeln!(out, "    .param .u32 p_total,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<9>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dh];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_gate];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_up];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dgate];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_dup];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_h_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_total];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p1, %r1, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd5, 0;");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r2, %r2, 8;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    add.u32 %r2, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_SWB_EXIT;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd6, %r2;");

    emit_load_f32_or_half(
        target, "SWBDH", "%p1", "%rd0", "%rd6", "%f0", "%r4", "%rd7", out,
    );
    emit_load_f32_or_half(
        target, "SWBG", "%p1", "%rd1", "%rd6", "%f1", "%r4", "%rd7", out,
    );
    emit_load_f32_or_half(
        target, "SWBU", "%p1", "%rd2", "%rd6", "%f2", "%r4", "%rd7", out,
    );
    // sig = 1 / (1 + exp(-gate))
    let _ = writeln!(out, "    mul.f32 %f3, %f1, {neg_log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f3, %f3;");
    let _ = writeln!(out, "    add.f32 %f3, {one_hex}, %f3;");
    let _ = writeln!(out, "    div.rn.f32 %f3, {one_hex}, %f3;"); // sig
    let _ = writeln!(out, "    mul.f32 %f4, %f1, %f3;"); // silu_g
    // Optional h_recomp = silu_g * up
    let _ = writeln!(out, "    @!%p2 bra L_SWB_NOH;");
    let _ = writeln!(out, "    mul.f32 %f5, %f4, %f2;");
    emit_store_f32_or_half(target, "SWBH", "%p1", "%rd5", "%rd6", "%f5", "%rd7", out);
    let _ = writeln!(out, "L_SWB_NOH:");
    // d_up = dh * silu_g
    let _ = writeln!(out, "    mul.f32 %f6, %f0, %f4;");
    emit_store_f32_or_half(target, "SWBDU", "%p1", "%rd4", "%rd6", "%f6", "%rd7", out);
    // d_gate = dh * up * sig * (1 + gate * (1 - sig))
    let _ = writeln!(out, "    sub.f32 %f7, {one_hex}, %f3;");
    let _ = writeln!(out, "    fma.rn.f32 %f7, %f1, %f7, {one_hex};");
    let _ = writeln!(out, "    mul.f32 %f7, %f7, %f3;");
    let _ = writeln!(out, "    mul.f32 %f7, %f7, %f2;");
    let _ = writeln!(out, "    mul.f32 %f7, %f7, %f0;");
    emit_store_f32_or_half(target, "SWBDG", "%p1", "%rd3", "%rd6", "%f7", "%rd7", out);
    let _ = writeln!(out, "L_SWB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
