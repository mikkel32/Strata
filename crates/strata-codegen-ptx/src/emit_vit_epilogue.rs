//! Milestone 33 — Fused ViT Block Epilogue PTX Kernels:
//! 1. `strata_rt_vit_layernorm_fwd` / `strata_rt_vit_layernorm_bwd`: warp-shuffle single-pass
//!    LayerNorm with affine `(gamma, beta)` (`0` spills across `sm_75`/`sm_80`/`sm_90`).
//! 2. `strata_rt_vit_layerscale_droppath_res_fwd` / `bwd`: single-pass fused Bias + LayerScale
//!    (`gamma * x`) + deterministic Philox-4x32-10 RNG DropPath (sample/crop-coherent stochastic
//!    depth with ZERO boolean mask HBM!) + Residual Add (`out = res + mask * gamma * (x + bias)`).
//! 3. `strata_rt_vit_gelu_bias_fwd` / `bwd`: vectorized fused Bias + GELU (tanh-approx) FFN activation.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M33 ViT epilogue kernels.
pub fn emit_vit_epilogue_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_vit_epilogue_kernels(&mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M33 fused ViT block epilogue kernels.
pub(crate) fn emit_vit_epilogue_kernels(out: &mut String) {
    emit_vit_layernorm_fwd(out);
    out.push('\n');
    emit_vit_layernorm_bwd(out);
    out.push('\n');
    emit_vit_layerscale_droppath_res_fwd(out);
    out.push('\n');
    emit_vit_layerscale_droppath_res_bwd(out);
    out.push('\n');
    emit_vit_gelu_bias_fwd(out);
    out.push('\n');
    emit_vit_gelu_bias_bwd(out);
}

/// Deterministic Philox-4x32-10 uniform float in `[0, 1)` from `(seed_lo, seed_hi, sample_id)`.
/// Writes uniform `f32` into `out_u_f32` using scratch `.u32` regs `c0, c1, c2, c3, k0, k1, t0, t1`.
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
    // 10 Philox-4x32 rounds (official Salmon et al. 2011 constants!)
    for r in 0..10 {
        let _ = writeln!(out, "    mul.hi.u32 {t0}, {c0}, 0xD2511F53;");
        let _ = writeln!(out, "    mul.lo.u32 {c0}, {c0}, 0xD2511F53;");
        let _ = writeln!(out, "    mul.hi.u32 {t1}, {c2}, 0xCD9E8D57;");
        let _ = writeln!(out, "    mul.lo.u32 {c2}, {c2}, 0xCD9E8D57;");
        let _ = writeln!(out, "    xor.b32 {t0}, {t0}, {c1};");
        let _ = writeln!(out, "    xor.b32 {t0}, {t0}, {k0};");
        let _ = writeln!(out, "    xor.b32 {t1}, {t1}, {c3};");
        let _ = writeln!(out, "    xor.b32 {t1}, {t1}, {k1};");
        // Permute: new (c0, c1, c2, c3) = (t1, c2, t0, c0)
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

/// Fused Warp-Shuffle LayerNorm Forward (`[N, D]` f32 -> `[N, D]` f32 + saved `mean[N]`, `rstd[N]`).
/// Grid: `(N, 1, 1)`, Block: `(128, 1, 1)` (4 warps cooperatively reduce arbitrary `D`).
fn emit_vit_layernorm_fwd(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_vit_layernorm_fwd(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_beta,");
    let _ = writeln!(out, "    .param .u64 p_y,");
    let _ = writeln!(out, "    .param .u64 p_mean,");
    let _ = writeln!(out, "    .param .u64 p_rstd,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_d,");
    let _ = writeln!(out, "    .param .f32 p_eps");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_red[8];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_beta];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_y];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_mean];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_rstd];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    ld.param.f32 %f9, [p_eps];");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // row
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_VLN_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31

    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r2, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd6, %rd6, 2;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd6;"); // x_row
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd6;"); // y_row

    // Pass 1: sum and sum_sq
    let _ = writeln!(out, "    mov.f32 %f0, {zero_hex};"); // sum
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};"); // sum_sq
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_VLN_P1:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_VLN_RED1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd10];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f2, %f2, %f1;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_VLN_P1;");

    let _ = writeln!(out, "L_VLN_RED1:");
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
    let _ = writeln!(out, "    mov.u64 %rd11, smem_red;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r5, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_VLN_SYNC1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd11, %rd9;");
    let _ = writeln!(out, "    st.shared.f32 [%rd10], %f0;");
    let _ = writeln!(out, "    st.shared.f32 [%rd10+16], %f1;");
    let _ = writeln!(out, "L_VLN_SYNC1:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f0, [%rd11];");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd11+4];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd11+8];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd11+12];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd11+16];");
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd11+20];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd11+24];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd11+28];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");

    // mean = sum / D; var = max(sum_sq / D - mean^2, 0); rstd = rsqrt(var + eps)
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f4, %r1;");
    let _ = writeln!(out, "    div.rn.f32 %f5, %f0, %f4;"); // mean
    let _ = writeln!(out, "    div.rn.f32 %f6, %f1, %f4;");
    let _ = writeln!(out, "    mul.f32 %f7, %f5, %f5;");
    let _ = writeln!(out, "    sub.f32 %f6, %f6, %f7;");
    let _ = writeln!(out, "    max.f32 %f6, %f6, {zero_hex};");
    let _ = writeln!(out, "    add.f32 %f6, %f6, %f9;");
    let _ = writeln!(out, "    rsqrt.approx.f32 %f7, %f6;"); // rstd

    let _ = writeln!(out, "    setp.eq.u32 %p1, %r3, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_VLN_P2_INIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd4, %rd9;");
    let _ = writeln!(out, "    st.global.f32 [%rd10], %f5;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd5, %rd9;");
    let _ = writeln!(out, "    st.global.f32 [%rd10], %f7;");

    let _ = writeln!(out, "L_VLN_P2_INIT:");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_VLN_P2:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_VLN_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd10];");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd10];"); // gamma
    let _ = writeln!(out, "    add.u64 %rd10, %rd2, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd10];"); // beta
    let _ = writeln!(out, "    sub.f32 %f2, %f2, %f5;");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f7;");
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f2, %f3, %f4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd8, %rd9;");
    let _ = writeln!(out, "    st.global.f32 [%rd10], %f2;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_VLN_P2;");
    let _ = writeln!(out, "L_VLN_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused Warp-Shuffle LayerNorm Backward (`d_x`, `d_gamma`, `d_beta`; caller zeros `d_gamma`/`d_beta`).
/// Grid: `(N, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_vit_layernorm_bwd(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_vit_layernorm_bwd(");
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_mean,");
    let _ = writeln!(out, "    .param .u64 p_rstd,");
    let _ = writeln!(out, "    .param .u64 p_dx,");
    let _ = writeln!(out, "    .param .u64 p_dgamma,");
    let _ = writeln!(out, "    .param .u64 p_dbeta,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_d");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_red[8];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_mean];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_rstd];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_dx];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dgamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dbeta];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_VLNB_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;");

    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd3, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd9];"); // mean
    let _ = writeln!(out, "    add.u64 %rd9, %rd4, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f6, [%rd9];"); // rstd

    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r2, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd8, %rd8, 2;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd0, %rd8;"); // dy_row
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd8;"); // x_row
    let _ = writeln!(out, "    add.u64 %rd11, %rd5, %rd8;"); // dx_row

    // Pass 1: c1 = sum(dy*gamma), c2 = sum(dy*gamma*xhat), + atomic dgamma/dbeta
    let _ = writeln!(out, "    mov.f32 %f0, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_VLNB_P1:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_VLNB_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd9, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd13];"); // dy
    let _ = writeln!(out, "    add.u64 %rd13, %rd10, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd13];"); // x
    let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd13];"); // gamma
    let _ = writeln!(out, "    sub.f32 %f3, %f3, %f5;");
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f6;"); // xhat
    let _ = writeln!(out, "    mul.f32 %f7, %f2, %f4;"); // dy * gamma
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f7;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f7, %f3, %f1;");
    let _ = writeln!(out, "    mul.f32 %f8, %f2, %f3;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd12;");
    let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd13], %f8;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd7, %rd12;");
    let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd13], %f2;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_VLNB_P1;");

    let _ = writeln!(out, "L_VLNB_RED:");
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
    let _ = writeln!(out, "    mov.u64 %rd14, smem_red;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r5, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_VLNB_SYNC;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd14, %rd12;");
    let _ = writeln!(out, "    st.shared.f32 [%rd13], %f0;");
    let _ = writeln!(out, "    st.shared.f32 [%rd13+16], %f1;");
    let _ = writeln!(out, "L_VLNB_SYNC:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f0, [%rd14];");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd14+4];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd14+8];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd14+12];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd14+16];");
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd14+20];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd14+24];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd14+28];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f4, %r1;");
    let _ = writeln!(out, "    div.rn.f32 %f0, %f0, %f4;"); // mean(dy*gamma)
    let _ = writeln!(out, "    div.rn.f32 %f1, %f1, %f4;"); // mean(dy*gamma*xhat)

    // Pass 2: dx = rstd * (dy*gamma - c1 - xhat*c2)
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_VLNB_P2:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_VLNB_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd9, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd13];");
    let _ = writeln!(out, "    add.u64 %rd13, %rd10, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd13];");
    let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd13];");
    let _ = writeln!(out, "    sub.f32 %f3, %f3, %f5;");
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f6;"); // xhat
    let _ = writeln!(out, "    mul.f32 %f7, %f2, %f4;");
    let _ = writeln!(out, "    sub.f32 %f7, %f7, %f0;");
    let _ = writeln!(out, "    mul.f32 %f8, %f3, %f1;");
    let _ = writeln!(out, "    sub.f32 %f7, %f7, %f8;");
    let _ = writeln!(out, "    mul.f32 %f7, %f7, %f6;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd11, %rd12;");
    let _ = writeln!(out, "    st.global.f32 [%rd13], %f7;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_VLNB_P2;");
    let _ = writeln!(out, "L_VLNB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Single-Pass Fused Bias + LayerScale + Philox DropPath + Residual Add Forward:
/// `out[t, d] = residual[t, d] + drop_scale(crop[t]) * gamma[d] * (x[t, d] + bias[d])`.
/// Grid: `(ceil(D / 128), N_tokens, 1)`, Block: `(128, 1, 1)`.
fn emit_vit_layerscale_droppath_res_fwd(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_vit_layerscale_droppath_res_fwd("
    );
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_residual,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_tok_to_sample,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_n_tokens,");
    let _ = writeln!(out, "    .param .u32 p_d,");
    let _ = writeln!(out, "    .param .f32 p_drop_prob,");
    let _ = writeln!(out, "    .param .u32 p_seed_lo,");
    let _ = writeln!(out, "    .param .u32 p_seed_hi");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_residual];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_tok_to_sample];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_tokens];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_drop_prob];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_seed_lo];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_seed_hi];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.y;"); // tok
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r5, %r6, %r7;"); // d
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r5, %r1;");
    let _ = writeln!(out, "    or.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @%p0 bra L_VLS_EXIT;");

    // Deterministic Philox sample drop scale (%f1)
    let _ = writeln!(out, "    mov.f32 %f1, {one_hex};");
    let _ = writeln!(out, "    setp.le.f32 %p2, %f0, {zero_hex};");
    let _ = writeln!(out, "    @%p2 bra L_VLS_APPLY;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd4, %rd6;");
    let _ = writeln!(out, "    ld.global.u32 %r6, [%rd6];"); // sample_id
    emit_philox_u01(
        "%r2", "%r3", "%r6", "%r8", "%r9", "%r10", "%r11", "%r12", "%r13", "%r14", "%r15", "%f2",
        out,
    );
    let _ = writeln!(out, "    setp.ge.f32 %p3, %f2, %f0;"); // keep
    let _ = writeln!(out, "    sub.f32 %f3, {one_hex}, %f0;");
    let _ = writeln!(out, "    div.rn.f32 %f3, {one_hex}, %f3;");
    let _ = writeln!(out, "    selp.f32 %f1, %f3, {zero_hex}, %p3;");

    let _ = writeln!(out, "L_VLS_APPLY:");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r4, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd7, %r5;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd7;");
    let _ = writeln!(out, "    shl.b64 %rd6, %rd6, 2;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd1, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd8];"); // residual
    let _ = writeln!(out, "    setp.eq.f32 %p3, %f1, {zero_hex};");
    let _ = writeln!(out, "    @%p3 bra L_VLS_STORE;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd0, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd8];"); // x
    let _ = writeln!(out, "    shl.b64 %rd7, %rd7, 2;");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd2, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_VLS_NOBIAS;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f6, [%rd8];");
    let _ = writeln!(out, "    add.f32 %f5, %f5, %f6;");
    let _ = writeln!(out, "L_VLS_NOBIAS:");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f7, [%rd8];"); // gamma
    let _ = writeln!(out, "    mul.f32 %f7, %f7, %f1;");
    let _ = writeln!(out, "    fma.rn.f32 %f4, %f5, %f7, %f4;");
    let _ = writeln!(out, "L_VLS_STORE:");
    let _ = writeln!(out, "    add.u64 %rd8, %rd5, %rd6;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f4;");
    let _ = writeln!(out, "L_VLS_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused Bias + LayerScale + Philox DropPath + Residual Backward (ZERO mask HBM!).
/// Computes `d_x`, `d_gamma` (atomic), `d_bias` (atomic when non-null); `d_residual` is identical to `d_out`.
fn emit_vit_layerscale_droppath_res_bwd(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_vit_layerscale_droppath_res_bwd("
    );
    let _ = writeln!(out, "    .param .u64 p_dout,");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_tok_to_sample,");
    let _ = writeln!(out, "    .param .u64 p_dx,");
    let _ = writeln!(out, "    .param .u64 p_dgamma,");
    let _ = writeln!(out, "    .param .u64 p_dbias,");
    let _ = writeln!(out, "    .param .u32 p_n_tokens,");
    let _ = writeln!(out, "    .param .u32 p_d,");
    let _ = writeln!(out, "    .param .f32 p_drop_prob,");
    let _ = writeln!(out, "    .param .u32 p_seed_lo,");
    let _ = writeln!(out, "    .param .u32 p_seed_hi");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<14>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dout];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_tok_to_sample];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_dx];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dgamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dbias];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_tokens];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_drop_prob];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_seed_lo];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_seed_hi];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.y;"); // tok
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r5, %r6, %r7;"); // d
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r5, %r1;");
    let _ = writeln!(out, "    or.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @%p0 bra L_VLSB_EXIT;");

    let _ = writeln!(out, "    mov.f32 %f1, {one_hex};");
    let _ = writeln!(out, "    setp.le.f32 %p2, %f0, {zero_hex};");
    let _ = writeln!(out, "    @%p2 bra L_VLSB_APPLY;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd8;");
    let _ = writeln!(out, "    ld.global.u32 %r6, [%rd8];");
    emit_philox_u01(
        "%r2", "%r3", "%r6", "%r8", "%r9", "%r10", "%r11", "%r12", "%r13", "%r14", "%r15", "%f2",
        out,
    );
    let _ = writeln!(out, "    setp.ge.f32 %p3, %f2, %f0;");
    let _ = writeln!(out, "    sub.f32 %f3, {one_hex}, %f0;");
    let _ = writeln!(out, "    div.rn.f32 %f3, {one_hex}, %f3;");
    let _ = writeln!(out, "    selp.f32 %f1, %f3, {zero_hex}, %p3;");

    let _ = writeln!(out, "L_VLSB_APPLY:");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r4, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r5;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd9;");
    let _ = writeln!(out, "    shl.b64 %rd8, %rd8, 2;");
    let _ = writeln!(out, "    setp.eq.f32 %p3, %f1, {zero_hex};");
    let _ = writeln!(out, "    @!%p3 bra L_VLSB_KEEP;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd5, %rd8;");
    let _ = writeln!(out, "    mov.f32 %f4, {zero_hex};");
    let _ = writeln!(out, "    st.global.f32 [%rd10], %f4;");
    let _ = writeln!(out, "    ret;");

    let _ = writeln!(out, "L_VLSB_KEEP:");
    let _ = writeln!(out, "    shl.b64 %rd9, %rd9, 2;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd0, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd10];"); // dout
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f1;"); // dout * drop_scale
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd10];"); // x
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd2, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_VLSB_NB;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd2, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f6, [%rd10];");
    let _ = writeln!(out, "    add.f32 %f5, %f5, %f6;"); // x + bias
    let _ = writeln!(out, "L_VLSB_NB:");
    let _ = writeln!(out, "    add.u64 %rd10, %rd3, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f7, [%rd10];"); // gamma
    let _ = writeln!(out, "    mul.f32 %f8, %f4, %f7;"); // dx = dout * scale * gamma
    let _ = writeln!(out, "    add.u64 %rd10, %rd5, %rd8;");
    let _ = writeln!(out, "    st.global.f32 [%rd10], %f8;");
    let _ = writeln!(out, "    mul.f32 %f6, %f4, %f5;"); // dgamma += dout * scale * (x + bias)
    let _ = writeln!(out, "    add.u64 %rd10, %rd6, %rd9;");
    let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd10], %f6;");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd7, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_VLSB_EXIT;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd9;");
    let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd10], %f8;");
    let _ = writeln!(out, "L_VLSB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused Bias + GELU (tanh approximation) Forward for ViT MLP layers.
fn emit_vit_gelu_bias_fwd(out: &mut String) {
    let half = ptx_f32_hex(0.5);
    let one = ptx_f32_hex(1.0);
    let c0 = ptx_f32_hex(0.797_884_6); // sqrt(2/pi)
    let c1 = ptx_f32_hex(0.044_715);
    let neg2_log2e = ptx_f32_hex(-2.0 * std::f32::consts::LOG2_E);
    let _ = writeln!(out, ".visible .entry strata_rt_vit_gelu_bias_fwd(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_d");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<7>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;");
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r0, %r1;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r6;");
    let _ = writeln!(out, "    @%p0 bra L_VGELU_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd3;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd4];");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd1, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_VGELU_ACT;");
    let _ = writeln!(out, "    rem.u32 %r7, %r5, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd5];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "L_VGELU_ACT:");
    // u = sqrt(2/pi) * (x + 0.044715 * x^3); tanh(u) = 2 / (1 + exp(-2u)) - 1
    let _ = writeln!(out, "    mul.f32 %f2, %f0, %f0;");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f0;");
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f2, {c1}, %f0;");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, {c0};");
    let _ = writeln!(out, "    mul.f32 %f3, %f2, {neg2_log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f3, %f3;");
    let _ = writeln!(out, "    add.f32 %f3, %f3, {one};");
    let _ = writeln!(out, "    rcp.approx.f32 %f3, %f3;"); // sigmoid(2u) = 0.5 * (1 + tanh(u))!
    let _ = writeln!(out, "    mul.f32 %f4, %f0, %f3;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd3;");
    let _ = writeln!(out, "    st.global.f32 [%rd6], %f4;");
    let _ = writeln!(out, "L_VGELU_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
    let _ = half;
}

/// Exact Bias + GELU (tanh approximation) Backward.
fn emit_vit_gelu_bias_bwd(out: &mut String) {
    let one = ptx_f32_hex(1.0);
    let two = ptx_f32_hex(2.0);
    let c0 = ptx_f32_hex(0.797_884_6);
    let c1 = ptx_f32_hex(0.044_715);
    let c1_3 = ptx_f32_hex(3.0 * 0.044_715);
    let neg2_log2e = ptx_f32_hex(-2.0 * std::f32::consts::LOG2_E);
    let _ = writeln!(out, ".visible .entry strata_rt_vit_gelu_bias_bwd(");
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_dx,");
    let _ = writeln!(out, "    .param .u64 p_dbias,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_d");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<9>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dx];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_dbias];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;");
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r0, %r1;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r6;");
    let _ = writeln!(out, "    @%p0 bra L_VGELUB_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f7, [%rd6];"); // dy
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd6];"); // x
    let _ = writeln!(out, "    rem.u32 %r7, %r5, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r7, 4;");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd2, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_VGELUB_ACT;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd6];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "L_VGELUB_ACT:");
    // y = x * sig(2u); dy/dx = sig(2u) + x * sig(2u)*(1 - sig(2u)) * 2 * du/dx
    let _ = writeln!(out, "    mul.f32 %f1, %f0, %f0;"); // x^2
    let _ = writeln!(out, "    mul.f32 %f2, %f1, %f0;"); // x^3
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f2, {c1}, %f0;");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, {c0};"); // u
    let _ = writeln!(out, "    mul.f32 %f3, %f2, {neg2_log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f3, %f3;");
    let _ = writeln!(out, "    add.f32 %f3, %f3, {one};");
    let _ = writeln!(out, "    rcp.approx.f32 %f3, %f3;"); // s = sig(2u)
    let _ = writeln!(out, "    sub.f32 %f4, {one}, %f3;"); // 1 - s
    let _ = writeln!(out, "    mul.f32 %f4, %f3, %f4;"); // s*(1-s)
    let _ = writeln!(out, "    fma.rn.f32 %f5, %f1, {c1_3}, {one};");
    let _ = writeln!(out, "    mul.f32 %f5, %f5, {c0};"); // du/dx
    let _ = writeln!(out, "    mul.f32 %f5, %f5, {two};"); // 2 * du/dx
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f5;");
    let _ = writeln!(out, "    fma.rn.f32 %f3, %f0, %f4, %f3;"); // dy/dx
    let _ = writeln!(out, "    mul.f32 %f8, %f7, %f3;"); // dx
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd5;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f8;");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd4, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_VGELUB_EXIT;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd7;");
    let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd8], %f8;");
    let _ = writeln!(out, "L_VGELUB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
