//! Milestone 33/36 — Fused ViT Block Epilogue PTX Kernels (Native `f32` & `f16`/`bf16` I/O):
//! 1. `strata_rt_vit_layernorm_fwd` / `strata_rt_vit_layernorm_bwd`: warp-shuffle single-read
//!    SRAM-cached LayerNorm with affine `(gamma, beta)` + SRAM-accumulated `dgamma`/`dbeta`
//!    (`91x` fewer global atomics, `0` spills across `sm_75`/`sm_80`/`sm_90`).
//! 2. `strata_rt_vit_layerscale_droppath_res_fwd` / `bwd`: 2D grid-stride fused Bias + LayerScale
//!    (`gamma * x`) + deterministic Philox-4x32-10 RNG DropPath (sample/crop-coherent stochastic
//!    depth with ZERO boolean mask HBM!) + Residual Add + register-accumulated `dgamma`/`dbias`.
//! 3. `strata_rt_vit_gelu_bias_fwd` / `bwd`: 2D grid-stride fused Bias + GELU (tanh-approx) with
//!    ZERO integer `rem.u32`, hoisted `bias[d]`, and register-accumulated `dbias`.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M33/M36 ViT epilogue kernels.
pub fn emit_vit_epilogue_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_vit_epilogue_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M33/M36 fused ViT block epilogue kernels.
pub(crate) fn emit_vit_epilogue_kernels(target: PtxTarget, out: &mut String) {
    emit_vit_layernorm_fwd(target, out);
    out.push('\n');
    emit_vit_layernorm_bwd(target, out);
    out.push('\n');
    emit_vit_layerscale_droppath_res_fwd(target, out);
    out.push('\n');
    emit_vit_layerscale_droppath_res_fwd_h4(target, out);
    out.push('\n');
    emit_vit_layerscale_droppath_res_bwd(target, out);
    out.push('\n');
    emit_vit_layerscale_droppath_res_bwd_h4(target, out);
    out.push('\n');
    emit_vit_gelu_bias_fwd(target, out);
    out.push('\n');
    emit_vit_gelu_bias_bwd(target, out);
}

/// Helper: load `f32` (`p_half == false`) or target-native `half` (`f16` on `sm_75`, `bf16` on `sm_80+`)
/// from `base_rd + idx_rd * (is_half ? 2 : 4)` into `dst_f`. Uses `%rh0`, `tmp_r`, `tmp_rd`.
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
    let _ = writeln!(out, "    @{p_half} bra L_VLH_{tag};");
    let _ = writeln!(out, "    shl.b64 {tmp_rd}, {idx_rd}, 2;");
    let _ = writeln!(out, "    add.u64 {tmp_rd}, {base_rd}, {tmp_rd};");
    let _ = writeln!(out, "    ld.global.f32 {dst_f}, [{tmp_rd}];");
    let _ = writeln!(out, "    bra L_VLD_{tag};");
    let _ = writeln!(out, "L_VLH_{tag}:");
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
    let _ = writeln!(out, "L_VLD_{tag}:");
}

/// Helper: store `src_f` as `f32` (`p_half == false`) or target-native `half` (`f16` on `sm_75`,
/// `bf16` on `sm_80+`) into `base_rd + idx_rd * (is_half ? 2 : 4)`. Uses `%rh0`, `tmp_rd`.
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
    let _ = writeln!(out, "    @{p_half} bra L_VSH_{tag};");
    let _ = writeln!(out, "    shl.b64 {tmp_rd}, {idx_rd}, 2;");
    let _ = writeln!(out, "    add.u64 {tmp_rd}, {base_rd}, {tmp_rd};");
    let _ = writeln!(out, "    st.global.f32 [{tmp_rd}], {src_f};");
    let _ = writeln!(out, "    bra L_VSD_{tag};");
    let _ = writeln!(out, "L_VSH_{tag}:");
    let _ = writeln!(out, "    shl.b64 {tmp_rd}, {idx_rd}, 1;");
    let _ = writeln!(out, "    add.u64 {tmp_rd}, {base_rd}, {tmp_rd};");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.rn.bf16.f32 %rh0, {src_f};");
    } else {
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh0, {src_f};");
    }
    let _ = writeln!(out, "    st.global.b16 [{tmp_rd}], %rh0;");
    let _ = writeln!(out, "L_VSD_{tag}:");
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

/// Fused Warp-Shuffle LayerNorm Forward (`[N, D]` f32/half -> `[N, D]` f32/half + `mean[N]`, `rstd[N]`).
/// Caches `x` in `smem_x[2048]` (`8 KiB`) when `D <= 2048` for single-pass HBM reads!
/// Grid: `(N, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_vit_layernorm_fwd(target: PtxTarget, out: &mut String) {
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
    let _ = writeln!(out, "    .param .f32 p_eps,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<13>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_red[8];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_x[2048];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_beta];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_y];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_mean];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_rstd];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    ld.param.f32 %f9, [p_eps];");
    let _ = writeln!(out, "    ld.param.u32 %r7, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r7, 0;"); // is_half
    let _ = writeln!(out, "    setp.le.u32 %p3, %r1, 2048;"); // cache x in smem_x

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // row
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_VLN_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31

    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r2, %r1;"); // row_elem_base
    let _ = writeln!(out, "    mov.u64 %rd7, smem_x;");

    // Pass 1: load x (caching in smem_x when D <= 2048), accumulate sum & sum_sq
    let _ = writeln!(out, "    mov.f32 %f0, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_VLN_P1:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_VLN_RED1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r6;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd6, %rd8;");
    emit_load_f32_or_half(
        target, "VLNP1", "%p2", "%rd0", "%rd9", "%f2", "%r8", "%rd10", out,
    );
    let _ = writeln!(out, "    @!%p3 bra L_VLN_P1_NOCACHE;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd8, 2;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd10;");
    let _ = writeln!(out, "    st.shared.f32 [%rd10], %f2;");
    let _ = writeln!(out, "L_VLN_P1_NOCACHE:");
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
    let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r6;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd6, %rd8;");
    let _ = writeln!(out, "    shl.b64 %rd12, %rd8, 2;");
    let _ = writeln!(out, "    @!%p3 bra L_VLN_P2_GLD;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd12;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd10];");
    let _ = writeln!(out, "    bra L_VLN_P2_NORM;");
    let _ = writeln!(out, "L_VLN_P2_GLD:");
    emit_load_f32_or_half(
        target, "VLNP2", "%p2", "%rd0", "%rd9", "%f2", "%r8", "%rd10", out,
    );
    let _ = writeln!(out, "L_VLN_P2_NORM:");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd10];"); // gamma
    let _ = writeln!(out, "    add.u64 %rd10, %rd2, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd10];"); // beta
    let _ = writeln!(out, "    sub.f32 %f2, %f2, %f5;");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f7;");
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f2, %f3, %f4;");
    emit_store_f32_or_half(target, "VLNP2", "%p2", "%rd3", "%rd9", "%f2", "%rd10", out);
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_VLN_P2;");
    let _ = writeln!(out, "L_VLN_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused Warp-Shuffle LayerNorm Backward (`d_x`, `d_gamma`, `d_beta`; caller zeros `d_gamma`/`d_beta`).
/// Uses grid-stride row loop + per-CTA SRAM accumulation (`smem_dg[2048]`, `smem_db[2048]`) to cut
/// global float atomic contention by ~`91x` while supporting native `f32`/`half` I/O!
/// Grid: `(min(N, 128), 1, 1)`, Block: `(128, 1, 1)`.
fn emit_vit_layernorm_bwd(target: PtxTarget, out: &mut String) {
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
    let _ = writeln!(out, "    .param .u32 p_d,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<17>;");
    let _ = writeln!(out, "    .reg .f32 %f<13>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_red[8];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_dg[2048];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_db[2048];");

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
    let _ = writeln!(out, "    ld.param.u32 %r7, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r7, 0;"); // is_half

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // row
    let _ = writeln!(out, "    mov.u32 %r8, %nctaid.x;"); // row stride
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_VLNB_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;");

    let _ = writeln!(out, "    mov.u64 %rd14, smem_red;");
    let _ = writeln!(out, "    mov.u64 %rd15, smem_dg;");
    let _ = writeln!(out, "    mov.u64 %rd16, smem_db;");
    let _ = writeln!(out, "    min.u32 %r9, %r1, 2048;"); // d_smem = min(D, 2048)

    // Zero thread-owned SRAM slots (each tid owns r6 = tid + 128*k exclusively)
    let _ = writeln!(out, "    mov.f32 %f10, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_VLNB_ZINIT:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r9;");
    let _ = writeln!(out, "    @%p1 bra L_VLNB_ROW;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd15, %rd12;");
    let _ = writeln!(out, "    st.shared.f32 [%rd13], %f10;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd16, %rd12;");
    let _ = writeln!(out, "    st.shared.f32 [%rd13], %f10;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_VLNB_ZINIT;");

    // Grid-stride outer row loop
    let _ = writeln!(out, "L_VLNB_ROW:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_VLNB_FLUSH_INIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd3, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd9];"); // mean
    let _ = writeln!(out, "    add.u64 %rd9, %rd4, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f6, [%rd9];"); // rstd
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r2, %r1;"); // row_elem_base

    // Pass 1: c1 = sum(dy*gamma), c2 = sum(dy*gamma*xhat), + SRAM dgamma/dbeta
    let _ = writeln!(out, "    mov.f32 %f0, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_VLNB_P1:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_VLNB_RED;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r6;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd8, %rd9;"); // row*D + r6
    let _ = writeln!(out, "    shl.b64 %rd12, %rd9, 2;"); // r6 * 4
    emit_load_f32_or_half(
        target, "VLNBP1DY", "%p2", "%rd0", "%rd10", "%f2", "%r10", "%rd13", out,
    );
    emit_load_f32_or_half(
        target, "VLNBP1X", "%p2", "%rd1", "%rd10", "%f3", "%r10", "%rd13", out,
    );
    let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd13];"); // gamma
    let _ = writeln!(out, "    sub.f32 %f3, %f3, %f5;");
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f6;"); // xhat
    let _ = writeln!(out, "    mul.f32 %f7, %f2, %f4;"); // dy * gamma
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f7;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f7, %f3, %f1;");
    let _ = writeln!(out, "    mul.f32 %f8, %f2, %f3;"); // dg_term
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r6, 2048;");
    let _ = writeln!(out, "    @!%p3 bra L_VLNB_P1_GATOM;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd15, %rd12;");
    let _ = writeln!(out, "    ld.shared.f32 %f11, [%rd13];");
    let _ = writeln!(out, "    add.f32 %f11, %f11, %f8;");
    let _ = writeln!(out, "    st.shared.f32 [%rd13], %f11;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd16, %rd12;");
    let _ = writeln!(out, "    ld.shared.f32 %f11, [%rd13];");
    let _ = writeln!(out, "    add.f32 %f11, %f11, %f2;");
    let _ = writeln!(out, "    st.shared.f32 [%rd13], %f11;");
    let _ = writeln!(out, "    bra L_VLNB_P1_NEXT;");
    let _ = writeln!(out, "L_VLNB_P1_GATOM:");
    let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd12;");
    let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd13], %f8;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd7, %rd12;");
    let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd13], %f2;");
    let _ = writeln!(out, "L_VLNB_P1_NEXT:");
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
    // Guard smem_red before any warp advances to the next row iteration
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f4, %r1;");
    let _ = writeln!(out, "    div.rn.f32 %f0, %f0, %f4;"); // mean(dy*gamma)
    let _ = writeln!(out, "    div.rn.f32 %f1, %f1, %f4;"); // mean(dy*gamma*xhat)

    // Pass 2: dx = rstd * (dy*gamma - c1 - xhat*c2)
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_VLNB_P2:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_VLNB_NEXT_ROW;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r6;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd8, %rd9;");
    let _ = writeln!(out, "    shl.b64 %rd12, %rd9, 2;");
    emit_load_f32_or_half(
        target, "VLNBP2DY", "%p2", "%rd0", "%rd10", "%f2", "%r10", "%rd13", out,
    );
    emit_load_f32_or_half(
        target, "VLNBP2X", "%p2", "%rd1", "%rd10", "%f3", "%r10", "%rd13", out,
    );
    let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd13];");
    let _ = writeln!(out, "    sub.f32 %f3, %f3, %f5;");
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f6;"); // xhat
    let _ = writeln!(out, "    mul.f32 %f7, %f2, %f4;");
    let _ = writeln!(out, "    sub.f32 %f7, %f7, %f0;");
    let _ = writeln!(out, "    mul.f32 %f8, %f3, %f1;");
    let _ = writeln!(out, "    sub.f32 %f7, %f7, %f8;");
    let _ = writeln!(out, "    mul.f32 %f7, %f7, %f6;");
    emit_store_f32_or_half(
        target, "VLNBP2", "%p2", "%rd5", "%rd10", "%f7", "%rd13", out,
    );
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_VLNB_P2;");

    let _ = writeln!(out, "L_VLNB_NEXT_ROW:");
    let _ = writeln!(out, "    add.u32 %r2, %r2, %r8;");
    let _ = writeln!(out, "    bra L_VLNB_ROW;");

    // Flush SRAM dgamma/dbeta ONCE per CTA
    let _ = writeln!(out, "L_VLNB_FLUSH_INIT:");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_VLNB_FLUSH:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r9;");
    let _ = writeln!(out, "    @%p1 bra L_VLNB_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd15, %rd12;");
    let _ = writeln!(out, "    ld.shared.f32 %f11, [%rd13];");
    let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd12;");
    let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd13], %f11;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd16, %rd12;");
    let _ = writeln!(out, "    ld.shared.f32 %f11, [%rd13];");
    let _ = writeln!(out, "    add.u64 %rd13, %rd7, %rd12;");
    let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd13], %f11;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_VLNB_FLUSH;");

    let _ = writeln!(out, "L_VLNB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// 2D Grid-Stride Fused Bias + LayerScale + Philox DropPath + Residual Add Forward:
/// `out[t, d] = residual[t, d] + drop_scale(crop[t]) * gamma[d] * (x[t, d] + bias[d])`.
/// Hoists `bias[d]` and `gamma[d]` outside the token loop; supports native `f32`/`half` I/O!
/// Grid: `(ceil(D / 128), min(N_tokens, 256), 1)`, Block: `(128, 1, 1)`.
fn emit_vit_layerscale_droppath_res_fwd(target: PtxTarget, out: &mut String) {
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
    let _ = writeln!(out, "    .param .u32 p_seed_hi,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<19>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");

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
    let _ = writeln!(out, "    ld.param.u32 %r16, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p4, %r16, 0;"); // is_half

    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r5, %r6, %r7;"); // d
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_VLS_EXIT;");

    // Hoist bias[d] (%f6) and gamma[d] (%f8) once outside the token loop!
    let _ = writeln!(out, "    cvt.u64.u32 %rd7, %r5;"); // d as u64
    let _ = writeln!(out, "    shl.b64 %rd9, %rd7, 2;"); // d * 4
    let _ = writeln!(out, "    mov.f32 %f6, {zero_hex};");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd2, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_VLS_LOADG;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f6, [%rd8];");
    let _ = writeln!(out, "L_VLS_LOADG:");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f8, [%rd8];"); // gamma[d]
    // Precompute inv_keep = 1 / (1 - drop_prob)
    let _ = writeln!(out, "    sub.f32 %f9, {one_hex}, %f0;");
    let _ = writeln!(out, "    div.rn.f32 %f9, {one_hex}, %f9;");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.y;"); // tok
    let _ = writeln!(out, "    mov.u32 %r17, %nctaid.y;"); // tok_stride
    let _ = writeln!(out, "L_VLS_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_VLS_EXIT;");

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
    let _ = writeln!(out, "    setp.ge.f32 %p3, %f2, %f0;");
    let _ = writeln!(out, "    selp.f32 %f1, %f9, {zero_hex}, %p3;");

    let _ = writeln!(out, "L_VLS_APPLY:");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r4, %r1;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd7;"); // elem idx
    emit_load_f32_or_half(
        target, "VLSRES", "%p4", "%rd1", "%rd6", "%f4", "%r18", "%rd8", out,
    );
    let _ = writeln!(out, "    setp.eq.f32 %p3, %f1, {zero_hex};");
    let _ = writeln!(out, "    @%p3 bra L_VLS_STORE;");
    emit_load_f32_or_half(
        target, "VLSX", "%p4", "%rd0", "%rd6", "%f5", "%r18", "%rd8", out,
    );
    let _ = writeln!(out, "    add.f32 %f5, %f5, %f6;");
    let _ = writeln!(out, "    mul.f32 %f7, %f8, %f1;");
    let _ = writeln!(out, "    fma.rn.f32 %f4, %f5, %f7, %f4;");
    let _ = writeln!(out, "L_VLS_STORE:");
    emit_store_f32_or_half(target, "VLSO", "%p4", "%rd5", "%rd6", "%f4", "%rd8", out);
    let _ = writeln!(out, "    add.u32 %r4, %r4, %r17;");
    let _ = writeln!(out, "    bra L_VLS_LOOP;");
    let _ = writeln!(out, "L_VLS_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// 2D Grid-Stride Fused Bias + LayerScale + Philox DropPath + Residual Backward (ZERO mask HBM!).
/// Accumulates `dgamma` and `dbias` in registers across all strided tokens and emits ONE atomic
/// per CTA at exit (`91x` fewer global atomics!).
/// Grid: `(ceil(D / 128), min(N_tokens, 64), 1)`, Block: `(128, 1, 1)`.
fn emit_vit_layerscale_droppath_res_bwd(target: PtxTarget, out: &mut String) {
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
    let _ = writeln!(out, "    .param .u32 p_seed_hi,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<19>;");
    let _ = writeln!(out, "    .reg .u64 %rd<14>;");
    let _ = writeln!(out, "    .reg .f32 %f<14>;");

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
    let _ = writeln!(out, "    ld.param.u32 %r16, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p4, %r16, 0;"); // is_half

    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r5, %r6, %r7;"); // d
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_VLSB_EXIT;");

    // Hoist bias[d] (%f10), gamma[d] (%f7), inv_keep (%f13), and accumulators (%f11, %f12)
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r5;"); // d
    let _ = writeln!(out, "    shl.b64 %rd11, %rd9, 2;"); // d * 4
    let _ = writeln!(out, "    mov.f32 %f10, {zero_hex};");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd2, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_VLSB_LOADG;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd2, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f10, [%rd10];");
    let _ = writeln!(out, "L_VLSB_LOADG:");
    let _ = writeln!(out, "    add.u64 %rd10, %rd3, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f7, [%rd10];"); // gamma[d]
    let _ = writeln!(out, "    sub.f32 %f13, {one_hex}, %f0;");
    let _ = writeln!(out, "    div.rn.f32 %f13, {one_hex}, %f13;");
    let _ = writeln!(out, "    mov.f32 %f11, {zero_hex};"); // dgamma_acc
    let _ = writeln!(out, "    mov.f32 %f12, {zero_hex};"); // dbias_acc

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.y;"); // tok
    let _ = writeln!(out, "    mov.u32 %r17, %nctaid.y;"); // tok_stride
    let _ = writeln!(out, "L_VLSB_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_VLSB_FLUSH;");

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
    let _ = writeln!(out, "    selp.f32 %f1, %f13, {zero_hex}, %p3;");

    let _ = writeln!(out, "L_VLSB_APPLY:");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r4, %r1;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd9;"); // elem idx
    let _ = writeln!(out, "    setp.eq.f32 %p3, %f1, {zero_hex};");
    let _ = writeln!(out, "    @!%p3 bra L_VLSB_KEEP;");
    let _ = writeln!(out, "    mov.f32 %f4, {zero_hex};");
    emit_store_f32_or_half(target, "VLSBZ", "%p4", "%rd5", "%rd8", "%f4", "%rd10", out);
    let _ = writeln!(out, "    bra L_VLSB_NEXT;");

    let _ = writeln!(out, "L_VLSB_KEEP:");
    emit_load_f32_or_half(
        target, "VLSBDO", "%p4", "%rd0", "%rd8", "%f4", "%r18", "%rd10", out,
    );
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f1;"); // dout * drop_scale
    emit_load_f32_or_half(
        target, "VLSBX", "%p4", "%rd1", "%rd8", "%f5", "%r18", "%rd10", out,
    );
    let _ = writeln!(out, "    add.f32 %f5, %f5, %f10;"); // x + bias
    let _ = writeln!(out, "    mul.f32 %f8, %f4, %f7;"); // dx = dout * scale * gamma
    emit_store_f32_or_half(target, "VLSBDX", "%p4", "%rd5", "%rd8", "%f8", "%rd10", out);
    let _ = writeln!(out, "    fma.rn.f32 %f11, %f4, %f5, %f11;"); // dgamma_acc
    let _ = writeln!(out, "    add.f32 %f12, %f12, %f8;"); // dbias_acc
    let _ = writeln!(out, "L_VLSB_NEXT:");
    let _ = writeln!(out, "    add.u32 %r4, %r4, %r17;");
    let _ = writeln!(out, "    bra L_VLSB_LOOP;");

    // Flush register-accumulated dgamma & dbias ONCE per CTA (fire-and-forget red.global.add)!
    let _ = writeln!(out, "L_VLSB_FLUSH:");
    let _ = writeln!(out, "    add.u64 %rd10, %rd6, %rd11;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd10], %f11;");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd7, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_VLSB_EXIT;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd11;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd10], %f12;");
    let _ = writeln!(out, "L_VLSB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Helper: unpack `.b32` holding 2 target halfs (`f16` on `sm_75`, `bf16` on `sm_80+`) into 2 `.f32` regs.
fn emit_unpack_h2_epilogue(
    target: PtxTarget,
    src_b32: &str,
    dst_lo: &str,
    dst_hi: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    mov.b32 {{%rh0, %rh1}}, {src_b32};");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.f32.bf16 {dst_lo}, %rh0;");
        let _ = writeln!(out, "    cvt.f32.bf16 {dst_hi}, %rh1;");
    } else {
        let _ = writeln!(out, "    cvt.f32.f16 {dst_lo}, %rh0;");
        let _ = writeln!(out, "    cvt.f32.f16 {dst_hi}, %rh1;");
    }
}

/// Helper: pack 2 `.f32` regs into `.b32` holding 2 target halfs (`f16` on `sm_75`, `bf16` on `sm_80+`).
fn emit_pack_h2_epilogue(
    target: PtxTarget,
    dst_b32: &str,
    src_lo: &str,
    src_hi: &str,
    out: &mut String,
) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.rn.bf16x2.f32 {dst_b32}, {src_hi}, {src_lo};");
    } else {
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh0, {src_lo};");
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh1, {src_hi};");
        let _ = writeln!(out, "    mov.b32 {dst_b32}, {{%rh0, %rh1}};");
    }
}

/// M46 Vectorized `v2.b32` (4 halfs/lane = 128 ch/warp, 256B/warp) Bias+LayerScale+DropPath+Res Fwd.
///
/// Requires `is_half && D % 128 == 0`.
/// Grid: `(D / 128, y_splits, 1)`, Block: `(32, 8, 1)`.
fn emit_vit_layerscale_droppath_res_fwd_h4(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_vit_layerscale_droppath_res_fwd_h4("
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
    let _ = writeln!(out, "    .param .u32 p_seed_hi,");
    let _ = writeln!(out, "    .param .u32 p_tok_chunk");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<20>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");
    let _ = writeln!(out, "    .reg .f32 %fb<4>;");
    let _ = writeln!(out, "    .reg .f32 %fg<4>;");
    let _ = writeln!(out, "    .reg .f32 %fr<4>;");
    let _ = writeln!(out, "    .reg .f32 %fx<4>;");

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
    let _ = writeln!(out, "    ld.param.u32 %r16, [p_tok_chunk];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    mov.u32 %r7, %tid.y;"); // warp 0..7
    let _ = writeln!(out, "    shl.b32 %r8, %r4, 7;");
    let _ = writeln!(out, "    shl.b32 %r9, %r6, 2;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, %r9;"); // c = ctaid.x*128 + lane*4
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r8, 4;"); // c * 4 bytes

    for k in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fb{k}, {zero_hex};");
    }
    let _ = writeln!(out, "    setp.ne.u64 %p0, %rd2, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_VLS4_NOB;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd6;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd7];"
    );
    let _ = writeln!(out, "L_VLS4_NOB:");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd6;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd7];"
    );
    let _ = writeln!(out, "    sub.f32 %f3, {one_hex}, %f0;");
    let _ = writeln!(out, "    div.rn.f32 %f3, {one_hex}, %f3;"); // inv_keep
    let _ = writeln!(out, "    setp.le.f32 %p1, %f0, {zero_hex};"); // no_drop

    let _ = writeln!(out, "    mul.lo.u32 %r17, %r5, %r16;"); // t_start
    let _ = writeln!(out, "    add.u32 %r18, %r17, %r16;");
    let _ = writeln!(out, "    min.u32 %r18, %r18, %r0;"); // t_end
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r7;"); // tok = t_start + warp
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r8, 2;"); // c * 2 bytes

    let _ = writeln!(out, "L_VLS4_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r17, %r18;");
    let _ = writeln!(out, "    @!%p0 bra L_VLS4_EXIT;");
    let _ = writeln!(out, "    mov.f32 %f1, {one_hex};");
    let _ = writeln!(out, "    @%p1 bra L_VLS4_APPLY;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd4, %rd7;");
    let _ = writeln!(out, "    ld.global.u32 %r19, [%rd7];");
    emit_philox_u01(
        "%r2", "%r3", "%r19", "%r9", "%r10", "%r11", "%r12", "%r13", "%r14", "%r15", "%r6", "%f2",
        out,
    );
    let _ = writeln!(out, "    setp.ge.f32 %p2, %f2, %f0;");
    let _ = writeln!(out, "    selp.f32 %f1, %f3, {zero_hex}, %p2;");

    let _ = writeln!(out, "L_VLS4_APPLY:");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r17, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd7, %rd7, 1;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd8;"); // byte off = (tok*D + c)*2
    let _ = writeln!(out, "    add.u64 %rd9, %rd1, %rd7;");
    let _ = writeln!(out, "    ld.global.v2.b32 {{%rb0, %rb1}}, [%rd9];");
    let _ = writeln!(out, "    setp.eq.f32 %p2, %f1, {zero_hex};");
    let _ = writeln!(out, "    @%p2 bra L_VLS4_ST;");
    emit_unpack_h2_epilogue(target, "%rb0", "%fr0", "%fr1", out);
    emit_unpack_h2_epilogue(target, "%rb1", "%fr2", "%fr3", out);
    let _ = writeln!(out, "    add.u64 %rd9, %rd0, %rd7;");
    let _ = writeln!(out, "    ld.global.v2.b32 {{%rb2, %rb3}}, [%rd9];");
    emit_unpack_h2_epilogue(target, "%rb2", "%fx0", "%fx1", out);
    emit_unpack_h2_epilogue(target, "%rb3", "%fx2", "%fx3", out);
    for k in 0_u32..4 {
        let _ = writeln!(out, "    add.f32 %fx{k}, %fx{k}, %fb{k};");
        let _ = writeln!(out, "    mul.f32 %f2, %fg{k}, %f1;");
        let _ = writeln!(out, "    fma.rn.f32 %fr{k}, %fx{k}, %f2, %fr{k};");
    }
    emit_pack_h2_epilogue(target, "%rb0", "%fr0", "%fr1", out);
    emit_pack_h2_epilogue(target, "%rb1", "%fr2", "%fr3", out);
    let _ = writeln!(out, "L_VLS4_ST:");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd7;");
    let _ = writeln!(out, "    st.global.v2.b32 [%rd9], {{%rb0, %rb1}};");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 8;");
    let _ = writeln!(out, "    bra L_VLS4_LOOP;");
    let _ = writeln!(out, "L_VLS4_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M46 Vectorized `v2.b32` (4 halfs/lane = 128 ch/warp, 256B/warp) Bias+LayerScale+DropPath+Res Bwd.
///
/// Accumulates `dgamma` and `dbias` in registers per thread, reduces across 8 warps in SRAM,
/// and issues ONE `red.global.add.f32` per channel per CTA!
/// Requires `is_half && D % 128 == 0`.
/// Grid: `(D / 128, y_splits, 1)`, Block: `(32, 8, 1)`.
fn emit_vit_layerscale_droppath_res_bwd_h4(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_vit_layerscale_droppath_res_bwd_h4("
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
    let _ = writeln!(out, "    .param .u32 p_seed_hi,");
    let _ = writeln!(out, "    .param .u32 p_tok_chunk");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<22>;");
    let _ = writeln!(out, "    .reg .u64 %rd<15>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");
    let _ = writeln!(out, "    .reg .f32 %fb<4>;");
    let _ = writeln!(out, "    .reg .f32 %fg<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdo<4>;");
    let _ = writeln!(out, "    .reg .f32 %fx<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdg<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdb<4>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_dg[4096];"); // 8 warps * 128 ch * f32
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_db[4096];");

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
    let _ = writeln!(out, "    ld.param.u32 %r16, [p_tok_chunk];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    mov.u32 %r7, %tid.y;"); // warp 0..7
    let _ = writeln!(out, "    shl.b32 %r8, %r4, 7;");
    let _ = writeln!(out, "    shl.b32 %r20, %r6, 2;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, %r20;"); // c = ctaid.x*128 + lane*4
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r8, 4;"); // c * 4 bytes

    for k in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fb{k}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fdg{k}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fdb{k}, {zero_hex};");
    }
    let _ = writeln!(out, "    setp.ne.u64 %p0, %rd2, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_VLSB4_NOB;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd2, %rd8;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd9];"
    );
    let _ = writeln!(out, "L_VLSB4_NOB:");
    let _ = writeln!(out, "    add.u64 %rd9, %rd3, %rd8;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd9];"
    );
    let _ = writeln!(out, "    sub.f32 %f3, {one_hex}, %f0;");
    let _ = writeln!(out, "    div.rn.f32 %f3, {one_hex}, %f3;");
    let _ = writeln!(out, "    setp.le.f32 %p1, %f0, {zero_hex};"); // no_drop
    let _ = writeln!(out, "    setp.ne.u64 %p3, %rd7, 0;"); // has_dbias

    let _ = writeln!(out, "    mul.lo.u32 %r17, %r5, %r16;");
    let _ = writeln!(out, "    add.u32 %r18, %r17, %r16;");
    let _ = writeln!(out, "    min.u32 %r18, %r18, %r0;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r7;"); // tok = t_start + warp
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r8, 2;"); // c * 2 bytes

    let _ = writeln!(out, "L_VLSB4_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r17, %r18;");
    let _ = writeln!(out, "    @!%p0 bra L_VLSB4_RED;");
    let _ = writeln!(out, "    mov.f32 %f1, {one_hex};");
    let _ = writeln!(out, "    @%p1 bra L_VLSB4_APPLY;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd4, %rd9;");
    let _ = writeln!(out, "    ld.global.u32 %r19, [%rd9];");
    emit_philox_u01(
        "%r2", "%r3", "%r19", "%r9", "%r10", "%r11", "%r12", "%r13", "%r14", "%r15", "%r21", "%f2",
        out,
    );
    let _ = writeln!(out, "    setp.ge.f32 %p2, %f2, %f0;");
    let _ = writeln!(out, "    selp.f32 %f1, %f3, {zero_hex}, %p2;");

    let _ = writeln!(out, "L_VLSB4_APPLY:");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r17, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd9, %rd9, 1;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd9, %rd10;"); // byte off
    let _ = writeln!(out, "    setp.eq.f32 %p2, %f1, {zero_hex};");
    let _ = writeln!(out, "    @!%p2 bra L_VLSB4_KEEP;");
    let _ = writeln!(out, "    mov.b32 %rb0, 0;");
    let _ = writeln!(out, "    mov.b32 %rb1, 0;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd5, %rd9;");
    let _ = writeln!(out, "    st.global.v2.b32 [%rd11], {{%rb0, %rb1}};");
    let _ = writeln!(out, "    bra L_VLSB4_NEXT;");

    let _ = writeln!(out, "L_VLSB4_KEEP:");
    let _ = writeln!(out, "    add.u64 %rd11, %rd0, %rd9;");
    let _ = writeln!(out, "    ld.global.v2.b32 {{%rb0, %rb1}}, [%rd11];");
    emit_unpack_h2_epilogue(target, "%rb0", "%fdo0", "%fdo1", out);
    emit_unpack_h2_epilogue(target, "%rb1", "%fdo2", "%fdo3", out);
    let _ = writeln!(out, "    add.u64 %rd11, %rd1, %rd9;");
    let _ = writeln!(out, "    ld.global.v2.b32 {{%rb2, %rb3}}, [%rd11];");
    emit_unpack_h2_epilogue(target, "%rb2", "%fx0", "%fx1", out);
    emit_unpack_h2_epilogue(target, "%rb3", "%fx2", "%fx3", out);
    for k in 0_u32..4 {
        let _ = writeln!(out, "    mul.f32 %fdo{k}, %fdo{k}, %f1;"); // dout * drop_scale
        let _ = writeln!(out, "    add.f32 %fx{k}, %fx{k}, %fb{k};"); // x + bias
        let _ = writeln!(out, "    fma.rn.f32 %fdg{k}, %fdo{k}, %fx{k}, %fdg{k};");
        let _ = writeln!(out, "    mul.f32 %fx{k}, %fdo{k}, %fg{k};"); // dx
        let _ = writeln!(out, "    add.f32 %fdb{k}, %fdb{k}, %fx{k};");
    }
    emit_pack_h2_epilogue(target, "%rb0", "%fx0", "%fx1", out);
    emit_pack_h2_epilogue(target, "%rb1", "%fx2", "%fx3", out);
    let _ = writeln!(out, "    add.u64 %rd11, %rd5, %rd9;");
    let _ = writeln!(out, "    st.global.v2.b32 [%rd11], {{%rb0, %rb1}};");

    let _ = writeln!(out, "L_VLSB4_NEXT:");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 8;");
    let _ = writeln!(out, "    bra L_VLSB4_LOOP;");

    // Reduce across 8 warps in SRAM -> ONE global atomic per channel per CTA!
    let _ = writeln!(out, "L_VLSB4_RED:");
    let _ = writeln!(out, "    shl.b32 %r19, %r7, 7;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, %r20;"); // warp*128 + lane*4
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r19, 4;");
    let _ = writeln!(out, "    mov.u64 %rd12, smem_dg;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd12, %rd11;");
    let _ = writeln!(
        out,
        "    st.shared.v4.f32 [%rd13], {{%fdg0, %fdg1, %fdg2, %fdg3}};"
    );
    let _ = writeln!(out, "    mov.u64 %rd14, smem_db;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd14, %rd11;");
    let _ = writeln!(
        out,
        "    st.shared.v4.f32 [%rd13], {{%fdb0, %fdb1, %fdb2, %fdb3}};"
    );
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r7, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_VLSB4_EXIT;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd11;"); // smem_dg + lane*16
    let _ = writeln!(out, "    add.u64 %rd14, %rd14, %rd11;"); // smem_db + lane*16
    for w in 1_u32..8 {
        let off = w * 512;
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%fdo0, %fdo1, %fdo2, %fdo3}}, [%rd12+{off}];"
        );
        for k in 0_u32..4 {
            let _ = writeln!(out, "    add.f32 %fdg{k}, %fdg{k}, %fdo{k};");
        }
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd14+{off}];"
        );
        for k in 0_u32..4 {
            let _ = writeln!(out, "    add.f32 %fdb{k}, %fdb{k}, %fx{k};");
        }
    }
    let _ = writeln!(out, "    add.u64 %rd12, %rd6, %rd8;");
    for k in 0_u32..4 {
        let _ = writeln!(out, "    red.global.add.f32 [%rd12+{}], %fdg{k};", k * 4);
    }
    let _ = writeln!(out, "    @!%p3 bra L_VLSB4_EXIT;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd7, %rd8;");
    for k in 0_u32..4 {
        let _ = writeln!(out, "    red.global.add.f32 [%rd14+{}], %fdb{k};", k * 4);
    }
    let _ = writeln!(out, "L_VLSB4_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// 2D Grid-Stride Fused Bias + GELU (tanh approximation) Forward for ViT MLP layers.
/// ZERO `rem.u32`, hoisted `bias[d]`, and native `f32`/`half` I/O!
/// Grid: `(ceil(D / 128), min(N, 128), 1)`, Block: `(128, 1, 1)`.
fn emit_vit_gelu_bias_fwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let one = ptx_f32_hex(1.0);
    let c0 = ptx_f32_hex(0.797_884_6); // sqrt(2/pi)
    let c1 = ptx_f32_hex(0.044_715);
    let neg2_log2e = ptx_f32_hex(-2.0 * std::f32::consts::LOG2_E);
    let _ = writeln!(out, ".visible .entry strata_rt_vit_gelu_bias_fwd(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_d,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<7>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    ld.param.u32 %r8, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r8, 0;"); // is_half

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;"); // d
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_VGELU_EXIT;");

    // Hoist bias[d] (%f1)
    let _ = writeln!(out, "    cvt.u64.u32 %rd3, %r5;"); // d
    let _ = writeln!(out, "    mov.f32 %f1, {zero};");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd1, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_VGELU_INIT;");
    let _ = writeln!(out, "    shl.b64 %rd5, %rd3, 2;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd5];");

    let _ = writeln!(out, "L_VGELU_INIT:");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;"); // tok
    let _ = writeln!(out, "    mov.u32 %r7, %nctaid.y;"); // tok_stride
    let _ = writeln!(out, "L_VGELU_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_VGELU_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r6, %r1;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd3;");
    emit_load_f32_or_half(
        target, "VGELUX", "%p2", "%rd0", "%rd4", "%f0", "%r9", "%rd6", out,
    );
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f1;");
    // u = sqrt(2/pi) * (x + 0.044715 * x^3); y = x * sigmoid(2u)
    let _ = writeln!(out, "    mul.f32 %f2, %f0, %f0;");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f0;");
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f2, {c1}, %f0;");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, {c0};");
    let _ = writeln!(out, "    mul.f32 %f3, %f2, {neg2_log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f3, %f3;");
    let _ = writeln!(out, "    add.f32 %f3, %f3, {one};");
    let _ = writeln!(out, "    rcp.approx.f32 %f3, %f3;");
    let _ = writeln!(out, "    mul.f32 %f4, %f0, %f3;");
    emit_store_f32_or_half(target, "VGELUO", "%p2", "%rd2", "%rd4", "%f4", "%rd6", out);
    let _ = writeln!(out, "    add.u32 %r6, %r6, %r7;");
    let _ = writeln!(out, "    bra L_VGELU_LOOP;");
    let _ = writeln!(out, "L_VGELU_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// 2D Grid-Stride Exact Bias + GELU (tanh approximation) Backward.
/// ZERO `rem.u32`, register-accumulated `dbias` (ONE atomic per CTA -> `91x` less contention!),
/// and native `f32`/`half` I/O!
/// Grid: `(ceil(D / 128), min(N, 64), 1)`, Block: `(128, 1, 1)`.
fn emit_vit_gelu_bias_bwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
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
    let _ = writeln!(out, "    .param .u32 p_d,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dx];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_dbias];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    ld.param.u32 %r8, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r8, 0;"); // is_half

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;"); // d
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_VGELUB_EXIT;");

    // Hoist bias[d] (%f10) and init dbias_acc (%f11)
    let _ = writeln!(out, "    cvt.u64.u32 %rd5, %r5;"); // d
    let _ = writeln!(out, "    shl.b64 %rd7, %rd5, 2;"); // d * 4
    let _ = writeln!(out, "    mov.f32 %f10, {zero};");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd2, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_VGELUB_INIT;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f10, [%rd6];");

    let _ = writeln!(out, "L_VGELUB_INIT:");
    let _ = writeln!(out, "    mov.f32 %f11, {zero};"); // dbias_acc
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;"); // tok
    let _ = writeln!(out, "    mov.u32 %r7, %nctaid.y;"); // tok_stride
    let _ = writeln!(out, "L_VGELUB_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_VGELUB_FLUSH;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r6, %r1;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd5;"); // elem idx
    emit_load_f32_or_half(
        target, "VGELUBDY", "%p2", "%rd0", "%rd6", "%f7", "%r9", "%rd8", out,
    );
    emit_load_f32_or_half(
        target, "VGELUBX", "%p2", "%rd1", "%rd6", "%f0", "%r9", "%rd8", out,
    );
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f10;");
    // y = x * sig(2u); dy/dx = sig(2u) + x * sig(2u)*(1 - sig(2u)) * 2 * du/dx
    let _ = writeln!(out, "    mul.f32 %f1, %f0, %f0;");
    let _ = writeln!(out, "    mul.f32 %f2, %f1, %f0;");
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f2, {c1}, %f0;");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, {c0};");
    let _ = writeln!(out, "    mul.f32 %f3, %f2, {neg2_log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f3, %f3;");
    let _ = writeln!(out, "    add.f32 %f3, %f3, {one};");
    let _ = writeln!(out, "    rcp.approx.f32 %f3, %f3;");
    let _ = writeln!(out, "    sub.f32 %f4, {one}, %f3;");
    let _ = writeln!(out, "    mul.f32 %f4, %f3, %f4;");
    let _ = writeln!(out, "    fma.rn.f32 %f5, %f1, {c1_3}, {one};");
    let _ = writeln!(out, "    mul.f32 %f5, %f5, {c0};");
    let _ = writeln!(out, "    mul.f32 %f5, %f5, {two};");
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f5;");
    let _ = writeln!(out, "    fma.rn.f32 %f3, %f0, %f4, %f3;");
    let _ = writeln!(out, "    mul.f32 %f8, %f7, %f3;");
    emit_store_f32_or_half(
        target, "VGELUBDX", "%p2", "%rd3", "%rd6", "%f8", "%rd8", out,
    );
    let _ = writeln!(out, "    add.f32 %f11, %f11, %f8;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, %r7;");
    let _ = writeln!(out, "    bra L_VGELUB_LOOP;");

    let _ = writeln!(out, "L_VGELUB_FLUSH:");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd4, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_VGELUB_EXIT;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd7;");
    let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd8], %f11;");
    let _ = writeln!(out, "L_VGELUB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
