//! Milestone 34 — Zero-Materialization Chunked 65,536-Prototype DINOv3 DINO/iBOT Loss
//! + Fused 3-Iteration Sinkhorn-Knopp Centering + L2-Normalization Kernels.
//!
//! NEVER materializes `[N_tokens, 65536]` student logits, softmax probabilities, or teacher
//! Sinkhorn matrices in HBM:
//! - Supports BOTH exact FP32 chunks (`is_half=0`, for `1e-7` gradcheck) AND native half-precision
//!   Tensor Core chunks (`is_half=1`, `f16` on `sm_75` / `bf16` on `sm_80+`) with ZERO `half->f32`
//!   buffer copies and ZERO per-chunk host syncs!
//! - Sinkhorn-Knopp keeps ONLY `u_t [N_t]` and `v_k [K]` (`264 KiB` at `K=65,536`), launching
//!   1 warp/CTA (`32` threads) to saturate all SMs while reducing row sums in-warp.
//! - `strata_rt_l2_norm_bwd_rows` supports `x_is_raw = 1` (recomputing `x_hat = x * inv_norm`
//!   on the fly) and in-place `dx_out == dx_hat`, eliminating duplicate `[N, D]` & `[K, D]` copies!

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M34/M37 DINOv3 prototype / Sinkhorn / L2-norm kernels.
pub fn emit_dinov3_proto_loss_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_dinov3_proto_loss_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M34/M37 DINOv3 prototype, Sinkhorn-Knopp, and L2-normalization kernels.
pub(crate) fn emit_dinov3_proto_loss_kernels(target: PtxTarget, out: &mut String) {
    emit_l2_norm_rows(target, out);
    out.push('\n');
    emit_l2_norm_bwd_rows(out);
    out.push('\n');
    emit_sinkhorn_col_and_row_accum(target, out);
    out.push('\n');
    emit_sinkhorn_row_accum_only(target, out);
    out.push('\n');
    emit_sinkhorn_row_norm(out);
    out.push('\n');
    emit_dinov3_proto_fwd_chunk(target, out);
    out.push('\n');
    emit_dinov3_proto_finalize_loss(out);
    out.push('\n');
    emit_dinov3_proto_bwd_chunk(target, out);
    out.push('\n');
    crate::emit_dinov3_proto_tc::emit_dinov3_proto_tc_kernels(target, out);
}

/// Helper: convert `src_f` (`f32`) to `.b16` (`f16` on `sm_75`, `bf16` on `sm_80`/`sm_90`).
fn emit_f32_to_half_b16(target: PtxTarget, dst_rh: &str, src_f: &str, out: &mut String) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.rn.bf16.f32 {dst_rh}, {src_f};");
    } else {
        let _ = writeln!(out, "    cvt.rn.f16.f32 {dst_rh}, {src_f};");
    }
}

/// Helper: load either `f32` (`p_half == false`) or `half` (`p_half == true`, `f16` on `sm_75`,
/// `bf16` on `sm_80+`) from `base_rd + idx_rd * (is_half ? 2 : 4)` into `dst_f`.
/// Uses `%rh0`, `%r_tmp`, `%rd_tmp`.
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
    let _ = writeln!(out, "    @{p_half} bra L_LDH_{tag};");
    let _ = writeln!(out, "    shl.b64 {tmp_rd}, {idx_rd}, 2;");
    let _ = writeln!(out, "    add.u64 {tmp_rd}, {base_rd}, {tmp_rd};");
    let _ = writeln!(out, "    ld.global.f32 {dst_f}, [{tmp_rd}];");
    let _ = writeln!(out, "    bra L_LDD_{tag};");
    let _ = writeln!(out, "L_LDH_{tag}:");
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
    let _ = writeln!(out, "L_LDD_{tag}:");
}

/// Helper: pack two `f32` registers into one `.b32` containing two native halfs (`f16` sm_75, `bf16` sm_80+).
fn emit_pack_half2_proto(
    target: PtxTarget,
    dst_b32: &str,
    src_f0: &str,
    src_f1: &str,
    out: &mut String,
) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.rn.bf16x2.f32 {dst_b32}, {src_f1}, {src_f0};");
    } else {
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh0, {src_f0};");
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh1, {src_f1};");
        let _ = writeln!(out, "    mov.b32 {dst_b32}, {{%rh0, %rh1}};");
    }
}

/// Fused Row-Wise L2 Normalization (`f32 -> optional f32 + optional half + optional inv_norm`):
/// - Fast Single-Pass Register-Cached `v4.f32` path when `(D & 3) == 0 && D <= 1024`:
///   reads `X` ONCE (`1..2` `v4.f32` per thread in `%fc0..7`), writes coalesced `v4.f32` / `v2.b32`!
/// - General scalar fallback for arbitrary `D`.
///
/// Grid: `(n, 1, 1)`, Block: `(128, 1, 1)` (4 warps per row).
fn emit_l2_norm_rows(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(out, ".visible .entry strata_rt_l2_norm_rows(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_x_hat_f32,");
    let _ = writeln!(out, "    .param .u64 p_x_hat_half,");
    let _ = writeln!(out, "    .param .u64 p_inv_norm,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_d,");
    let _ = writeln!(out, "    .param .f32 p_eps");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<7>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");
    let _ = writeln!(out, "    .reg .f32 %fc<8>;");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_r[16];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_x_hat_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_x_hat_half];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_inv_norm];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_eps];");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_L2N_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;");

    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r2, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd5, %rd4, 2;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd1, %rd5;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd4, 1;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd2, %rd10;");

    // p3 = ((D & 3) == 0 && D <= 1024) -> single-pass register-cached v4.f32!
    let _ = writeln!(out, "    and.b32 %r7, %r1, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r7, 0;");
    let _ = writeln!(out, "    setp.le.u32 %p4, %r1, 1024;");
    let _ = writeln!(out, "    and.pred %p3, %p3, %p4;");
    let _ = writeln!(out, "    @!%p3 bra L_L2N_SCALAR;");

    let _ = writeln!(out, "    shr.u32 %r8, %r1, 2;"); // d_vec4 <= 256
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r3, %r8;");
    let _ = writeln!(out, "    add.u32 %r9, %r3, 128;");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r9, %r8;");
    for i in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fc{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    @!%p5 bra L_L2N_V4_C1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r3, 16;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd7;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fc0, %fc1, %fc2, %fc3}}, [%rd11];"
    );
    let _ = writeln!(out, "    fma.rn.f32 %f1, %fc0, %fc0, %f1;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %fc1, %fc1, %f1;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %fc2, %fc2, %f1;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %fc3, %fc3, %f1;");
    let _ = writeln!(out, "L_L2N_V4_C1:");
    let _ = writeln!(out, "    @!%p6 bra L_L2N_V4_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 16;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd7;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fc4, %fc5, %fc6, %fc7}}, [%rd11];"
    );
    let _ = writeln!(out, "    fma.rn.f32 %f1, %fc4, %fc4, %f1;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %fc5, %fc5, %f1;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %fc6, %fc6, %f1;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %fc7, %fc7, %f1;");

    let _ = writeln!(out, "L_L2N_V4_RED:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    }
    let _ = writeln!(out, "    mov.u64 %rd8, smem_r;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r5, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_L2N_V4_SYNC;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd8, %rd7;");
    let _ = writeln!(out, "    st.shared.f32 [%rd7], %f1;");
    let _ = writeln!(out, "L_L2N_V4_SYNC:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd8];");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd8+4];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd8+8];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd8+12];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    sqrt.rn.f32 %f1, %f1;");
    let _ = writeln!(out, "    max.f32 %f1, %f1, %f0;");
    let _ = writeln!(out, "    div.rn.f32 %f3, {one_hex}, %f1;");

    let _ = writeln!(out, "    setp.eq.u32 %p0, %r3, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd3, 0;");
    let _ = writeln!(out, "    and.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @!%p0 bra L_L2N_V4_WR;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f3;");

    let _ = writeln!(out, "L_L2N_V4_WR:");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd1, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd2, 0;");
    let _ = writeln!(out, "    @!%p5 bra L_L2N_EXIT;");
    for i in 0..4 {
        let _ = writeln!(out, "    mul.f32 %fc{i}, %fc{i}, %f3;");
    }
    let _ = writeln!(out, "    @!%p1 bra L_L2N_V4_WH0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r3, 16;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd9, %rd7;");
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd11], {{%fc0, %fc1, %fc2, %fc3}};"
    );
    let _ = writeln!(out, "L_L2N_V4_WH0:");
    let _ = writeln!(out, "    @!%p2 bra L_L2N_V4_WR1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r3, 8;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd10, %rd7;");
    emit_pack_half2_proto(target, "%rb0", "%fc0", "%fc1", out);
    emit_pack_half2_proto(target, "%rb1", "%fc2", "%fc3", out);
    let _ = writeln!(out, "    st.global.v2.b32 [%rd11], {{%rb0, %rb1}};");

    let _ = writeln!(out, "L_L2N_V4_WR1:");
    let _ = writeln!(out, "    @!%p6 bra L_L2N_EXIT;");
    for i in 4..8 {
        let _ = writeln!(out, "    mul.f32 %fc{i}, %fc{i}, %f3;");
    }
    let _ = writeln!(out, "    @!%p1 bra L_L2N_V4_WH1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 16;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd9, %rd7;");
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd11], {{%fc4, %fc5, %fc6, %fc7}};"
    );
    let _ = writeln!(out, "L_L2N_V4_WH1:");
    let _ = writeln!(out, "    @!%p2 bra L_L2N_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 8;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd10, %rd7;");
    emit_pack_half2_proto(target, "%rb0", "%fc4", "%fc5", out);
    emit_pack_half2_proto(target, "%rb1", "%fc6", "%fc7", out);
    let _ = writeln!(out, "    st.global.v2.b32 [%rd11], {{%rb0, %rb1}};");
    let _ = writeln!(out, "    bra L_L2N_EXIT;");

    // ---- General scalar fallback ----
    let _ = writeln!(out, "L_L2N_SCALAR:");
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_L2N_SUM:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_L2N_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd6, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd7];");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f2, %f2, %f1;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_L2N_SUM;");

    let _ = writeln!(out, "L_L2N_RED:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    }
    let _ = writeln!(out, "    mov.u64 %rd8, smem_r;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r5, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_L2N_SYNC1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd8, %rd7;");
    let _ = writeln!(out, "    st.shared.f32 [%rd7], %f1;");
    let _ = writeln!(out, "L_L2N_SYNC1:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd8];");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd8+4];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd8+8];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd8+12];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    sqrt.rn.f32 %f1, %f1;");
    let _ = writeln!(out, "    max.f32 %f1, %f1, %f0;");
    let _ = writeln!(out, "    div.rn.f32 %f3, {one_hex}, %f1;");

    let _ = writeln!(out, "    setp.eq.u32 %p0, %r3, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd3, 0;");
    let _ = writeln!(out, "    and.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @!%p0 bra L_L2N_WRITE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f3;");

    let _ = writeln!(out, "L_L2N_WRITE:");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd1, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd2, 0;");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_L2N_WLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_L2N_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd11];");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f3;");
    let _ = writeln!(out, "    @!%p1 bra L_L2N_WHALF;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd9, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f2;");
    let _ = writeln!(out, "L_L2N_WHALF:");
    let _ = writeln!(out, "    @!%p2 bra L_L2N_WNEXT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r6, 2;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd10, %rd7;");
    emit_f32_to_half_b16(target, "%rh0", "%f2", out);
    let _ = writeln!(out, "    st.global.b16 [%rd11], %rh0;");
    let _ = writeln!(out, "L_L2N_WNEXT:");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_L2N_WLOOP;");
    let _ = writeln!(out, "L_L2N_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Exact Single-Pass Register-Cached `v4.f32` Row-Wise L2-Normalization Jacobian Backward:
/// `dX[i] = scale * inv_norm[i] * (dX_hat[i] - dot(X_hat[i], dX_hat[i]) * X_hat[i])`.
///
/// Fast path (`(D & 3) == 0 && D <= 1024`) reads `dX_hat` & `X` ONCE each via `v4.f32`!
/// Grid: `(n, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_l2_norm_bwd_rows(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(out, ".visible .entry strata_rt_l2_norm_bwd_rows(");
    let _ = writeln!(out, "    .param .u64 p_dx_hat,");
    let _ = writeln!(out, "    .param .u64 p_x_or_hat,");
    let _ = writeln!(out, "    .param .u64 p_inv_norm,");
    let _ = writeln!(out, "    .param .u64 p_dx_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_d,");
    let _ = writeln!(out, "    .param .f32 p_scale,");
    let _ = writeln!(out, "    .param .u32 p_x_is_raw,");
    let _ = writeln!(out, "    .param .u64 p_grad_loss_ptr");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<13>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");
    let _ = writeln!(out, "    .reg .f32 %fx<8>;");
    let _ = writeln!(out, "    .reg .f32 %fg<8>;");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_r[16];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dx_hat];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_x_or_hat];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_inv_norm];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dx_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_scale];");
    let _ = writeln!(out, "    ld.param.u32 %r7, [p_x_is_raw];");
    let _ = writeln!(out, "    ld.param.u64 %rd12, [p_grad_loss_ptr];");
    let _ = writeln!(out, "    setp.ne.u64 %p7, %rd12, 0;");
    let _ = writeln!(out, "    @!%p7 bra L_L2B_GLD;");
    let _ = writeln!(out, "    ld.global.f32 %f8, [%rd12];");
    let _ = writeln!(out, "    mul.f32 %f0, %f0, %f8;");
    let _ = writeln!(out, "L_L2B_GLD:");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_L2B_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;");

    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f6, [%rd8];"); // inv_norm
    let _ = writeln!(out, "    setp.ne.u32 %p1, %r7, 0;");
    let _ = writeln!(out, "    selp.f32 %f7, %f6, {one_hex}, %p1;");

    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r2, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd4, %rd4, 2;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd4;");

    // Fast single-pass register-cached v4.f32 path when (D & 3) == 0 && D <= 1024
    let _ = writeln!(out, "    and.b32 %r8, %r1, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r8, 0;");
    let _ = writeln!(out, "    setp.le.u32 %p4, %r1, 1024;");
    let _ = writeln!(out, "    and.pred %p3, %p3, %p4;");
    let _ = writeln!(out, "    @!%p3 bra L_L2B_SCALAR;");

    let _ = writeln!(out, "    shr.u32 %r9, %r1, 2;");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r3, %r9;");
    let _ = writeln!(out, "    add.u32 %r10, %r3, 128;");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r10, %r9;");
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    for i in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fx{i}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fg{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    @!%p5 bra L_L2B_V1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r3, 16;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd8;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd9];"
    );
    let _ = writeln!(out, "    add.u64 %rd9, %rd6, %rd8;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd9];"
    );
    for i in 0..4 {
        let _ = writeln!(out, "    mul.f32 %fx{i}, %fx{i}, %f7;");
        let _ = writeln!(out, "    fma.rn.f32 %f1, %fg{i}, %fx{i}, %f1;");
    }
    let _ = writeln!(out, "L_L2B_V1:");
    let _ = writeln!(out, "    @!%p6 bra L_L2B_VRED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r10, 16;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd8;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fg4, %fg5, %fg6, %fg7}}, [%rd9];"
    );
    let _ = writeln!(out, "    add.u64 %rd9, %rd6, %rd8;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd9];"
    );
    for i in 4..8 {
        let _ = writeln!(out, "    mul.f32 %fx{i}, %fx{i}, %f7;");
        let _ = writeln!(out, "    fma.rn.f32 %f1, %fg{i}, %fx{i}, %f1;");
    }
    let _ = writeln!(out, "L_L2B_VRED:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    }
    let _ = writeln!(out, "    mov.u64 %rd10, smem_r;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r5, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_L2B_VSYNC;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd10, %rd8;");
    let _ = writeln!(out, "    st.shared.f32 [%rd8], %f1;");
    let _ = writeln!(out, "L_L2B_VSYNC:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd10];");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd10+4];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd10+8];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd10+12];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    mul.f32 %f4, %f6, %f0;");
    let _ = writeln!(out, "    neg.f32 %f5, %f1;");

    let _ = writeln!(out, "    @!%p5 bra L_L2B_EXIT;");
    for i in 0..4 {
        let _ = writeln!(out, "    fma.rn.f32 %fg{i}, %f5, %fx{i}, %fg{i};");
        let _ = writeln!(out, "    mul.f32 %fg{i}, %fg{i}, %f4;");
    }
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r3, 16;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd7, %rd8;");
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd9], {{%fg0, %fg1, %fg2, %fg3}};"
    );
    let _ = writeln!(out, "    @!%p6 bra L_L2B_EXIT;");
    for i in 4..8 {
        let _ = writeln!(out, "    fma.rn.f32 %fg{i}, %f5, %fx{i}, %fg{i};");
        let _ = writeln!(out, "    mul.f32 %fg{i}, %fg{i}, %f4;");
    }
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r10, 16;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd7, %rd8;");
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd9], {{%fg4, %fg5, %fg6, %fg7}};"
    );
    let _ = writeln!(out, "    bra L_L2B_EXIT;");

    // ---- General scalar fallback ----
    let _ = writeln!(out, "L_L2B_SCALAR:");
    let _ = writeln!(out, "    mov.f32 %f1, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_L2B_DOT:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_L2B_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd9];");
    let _ = writeln!(out, "    add.u64 %rd9, %rd6, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd9];");
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f7;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f2, %f3, %f1;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_L2B_DOT;");

    let _ = writeln!(out, "L_L2B_RED:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    }
    let _ = writeln!(out, "    mov.u64 %rd10, smem_r;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r5, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_L2B_SYNC;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd10, %rd8;");
    let _ = writeln!(out, "    st.shared.f32 [%rd8], %f1;");
    let _ = writeln!(out, "L_L2B_SYNC:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd10];");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd10+4];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd10+8];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd10+12];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");

    let _ = writeln!(out, "    mul.f32 %f4, %f6, %f0;");
    let _ = writeln!(out, "    neg.f32 %f5, %f1;");

    let _ = writeln!(out, "    mov.u32 %r6, %r3;");
    let _ = writeln!(out, "L_L2B_WR:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_L2B_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd9];");
    let _ = writeln!(out, "    add.u64 %rd9, %rd6, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd9];");
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f7;");
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f5, %f3, %f2;");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd7, %rd8;");
    let _ = writeln!(out, "    st.global.f32 [%rd9], %f2;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 128;");
    let _ = writeln!(out, "    bra L_L2B_WR;");
    let _ = writeln!(out, "L_L2B_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Helper: unpack `.b32` containing two target-native halfs (`f16` sm_75, `bf16` sm_80+) into `(f0, f1)`.
pub(crate) fn emit_unpack_half2(
    target: PtxTarget,
    src_b32: &str,
    dst_f0: &str,
    dst_f1: &str,
    tmp_r: &str,
    out: &mut String,
) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    shl.b32 {tmp_r}, {src_b32}, 16;");
        let _ = writeln!(out, "    mov.b32 {dst_f0}, {tmp_r};");
        let _ = writeln!(out, "    and.b32 {tmp_r}, {src_b32}, 0xffff0000;");
        let _ = writeln!(out, "    mov.b32 {dst_f1}, {tmp_r};");
    } else {
        let _ = writeln!(out, "    mov.b32 {{%rh0, %rh1}}, {src_b32};");
        let _ = writeln!(out, "    cvt.f32.f16 {dst_f0}, %rh0;");
        let _ = writeln!(out, "    cvt.f32.f16 {dst_f1}, %rh1;");
    }
}

/// M37 Single-Pass Register-Cached 16-Warp (`512` threads/CTA) `v4.b32` Sinkhorn (`0` Pass-2 HBM reads!).
/// - Fast path (`is_half == 1 && (c_len & 7) == 0 && n_t <= 1024`):
///   - `2` threads/row x `ld.global.v4.b32` (`8` halfs = `16 B`/thread -> `16` cols = `32 B/row` 128-bit!).
///   - `256` rows/step x **`4` steps = `1024` rows** -> ONLY `%fe<32>` (`32` floats!), `%frs<4>`, `%fu<4>` ->
///     **`<= 96` regs/thread (`0` spills on `sm_75`/`sm_80`/`sm_90`, guaranteed `512`-thread launch!)**.
///   - Reads `Z_t` **EXACTLY ONCE** per iteration (`134.2 MB / 377 GB/s = 0.356 ms` HBM floor!), caches all
///     `4 rows x 8 cols = 32` `exp((Z_t - shift)/tau_t)` values in `%fe0..31`, computes `col_sum` -> `v_k`,
///     and executes Pass 2 **100% IN REGISTERS** into persistent `%frs0..3` (ZERO Pass-2 reads, ZERO Pass-2
///     `ex2`s, ZERO `smem_rs`!) with ONLY **`1`** `shfl.sync.bfly(1)` per row!
/// - General scalar fallback (`512` threads = `16` warps) handles `n_t > 1024`, odd `c_len`, & FP32 gradcheck.
fn emit_sinkhorn_col_and_row_accum(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let eps_hex = ptx_f32_hex(1e-12);
    let log2e_hex = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(out, ".visible .entry strata_rt_sinkhorn_col_and_row_accum(");
    let _ = writeln!(out, "    .param .u64 p_zt_chunk,");
    let _ = writeln!(out, "    .param .u64 p_u_t,");
    let _ = writeln!(out, "    .param .u64 p_v_k,");
    let _ = writeln!(out, "    .param .u64 p_row_sum,");
    let _ = writeln!(out, "    .param .u32 p_n_t,");
    let _ = writeln!(out, "    .param .u32 p_c_len,");
    let _ = writeln!(out, "    .param .u32 p_k_off,");
    let _ = writeln!(out, "    .param .u32 p_k_total,");
    let _ = writeln!(out, "    .param .f32 p_inv_tau_t,");
    let _ = writeln!(out, "    .param .f32 p_shift,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, ".maxntid 512, 1, 1");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<12>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<26>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");
    let _ = writeln!(out, "    .reg .f32 %fc<8>;");
    let _ = writeln!(out, "    .reg .f32 %fu<4>;");
    let _ = writeln!(out, "    .reg .f32 %frs<4>;");
    let _ = writeln!(out, "    .reg .f32 %fe<32>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_csum[320];"); // 16 warps x 20 padded
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_v[16];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_zt_chunk];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_u_t];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_row_sum];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_t];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_c_len];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_k_off];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_k_total];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_inv_tau_t];");
    let _ = writeln!(out, "    ld.param.f32 %f1, [p_shift];");
    let _ = writeln!(out, "    ld.param.u32 %r12, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p3, %r12, 0;");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %nctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;");
    let _ = writeln!(out, "    mul.f32 %f2, %f0, {log2e_hex};");
    let _ = writeln!(out, "    mul.f32 %f3, %f1, {log2e_hex};");
    let _ = writeln!(out, "    neg.f32 %f3, %f3;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f7, %r3;");

    // Fast single-pass register-cached path: is_half && (c_len & 7) == 0 && n_t <= 1024
    let _ = writeln!(out, "    and.b32 %r16, %r1, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p4, %r16, 0;");
    let _ = writeln!(out, "    setp.le.u32 %p5, %r0, 1024;");
    let _ = writeln!(out, "    and.pred %p4, %p4, %p3;");
    let _ = writeln!(out, "    and.pred %p4, %p4, %p5;");
    let _ = writeln!(out, "    @!%p4 bra L_SK_SCALAR_INIT;");

    // ---- SINGLE-PASS REGISTER-CACHED 16-WARP v4.b32 PATH (2 thr/row, 256 rows x 4 steps = 1024!) ----
    let _ = writeln!(out, "    shr.u32 %r20, %r6, 1;"); // rg 0..255
    let _ = writeln!(out, "    and.b32 %r21, %r6, 1;"); // lane2 0..1
    let _ = writeln!(out, "    shl.b32 %r22, %r21, 3;"); // 8*lane2 (0, 8)
    let _ = writeln!(out, "    shr.u32 %r24, %r6, 5;"); // warp 0..15
    let _ = writeln!(out, "    and.b32 %r25, %r6, 31;"); // lane 0..31
    let _ = writeln!(out, "    mov.u64 %rd12, smem_csum;");
    let _ = writeln!(out, "    mov.u64 %rd13, smem_v;");

    // Preload u_t[s*256 + rg] -> %fu{s}, row valid -> %p{8+s}, zero %frs{s} ONCE before tile loop!
    for s in 0_u32..4 {
        let pr = 8 + s;
        let r_off = s * 256;
        if r_off == 0 {
            let _ = writeln!(out, "    mov.u32 %r8, %r20;");
        } else {
            let _ = writeln!(out, "    add.u32 %r8, %r20, {r_off};");
        }
        let _ = writeln!(out, "    setp.lt.u32 %p{pr}, %r8, %r0;");
        let _ = writeln!(out, "    mov.f32 %fu{s}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %frs{s}, {zero_hex};");
        let _ = writeln!(out, "    @!%p{pr} bra L_SKF_UD_{s};");
        let _ = writeln!(out, "    mul.wide.u32 %rd7, %r8, 4;");
        let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd7;");
        let _ = writeln!(out, "    ld.global.f32 %fu{s}, [%rd7];");
        let _ = writeln!(out, "L_SKF_UD_{s}:");
    }

    let _ = writeln!(out, "    cvt.u64.u32 %rd4, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd4, %rd4, 9;"); // 256 * c_len * 2 B = 256 * row_stride!

    // Warp leader store address into smem_csum[warp * 20 + lane2 * 8]
    let _ = writeln!(out, "    mad.lo.u32 %r23, %r24, 20, %r22;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r23, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd12, %rd11;");

    let _ = writeln!(out, "    shl.b32 %r17, %r4, 4;"); // col_base = ctaid.x * 16
    let _ = writeln!(out, "    shl.b32 %r18, %r5, 4;");

    let _ = writeln!(out, "L_SKF_TILE:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r17, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_SKF_FLUSH;");
    let _ = writeln!(out, "    add.u32 %r7, %r17, %r22;"); // col0 = col_base + 8*lane2
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");

    for c in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fc{c}, {zero_hex};");
    }
    let _ = writeln!(out, "    @!%p1 bra L_SKF_P1_WARP;");

    // ---- SINGLE HBM READ PASS: Load 4 rows x 8 halfs -> cache exp in %fe0..31 + accum %fc0..7 ----
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r20, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd7, %r7;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd7;");
    let _ = writeln!(out, "    shl.b64 %rd6, %rd6, 1;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd6;");

    for s in 0_u32..4 {
        let pr = 8 + s;
        let fe_base = s * 8;
        let _ = writeln!(out, "    @!%p{pr} bra L_SKF_P1_WARP;");
        let _ = writeln!(
            out,
            "    ld.global.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd6];"
        );
        if s < 3 {
            let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd4;");
        }
        for b in 0_u32..4 {
            let c0 = b * 2;
            let c1 = c0 + 1;
            let e0 = fe_base + c0;
            let e1 = fe_base + c1;
            emit_unpack_half2(
                target,
                &format!("%rb{b}"),
                &format!("%fe{e0}"),
                &format!("%fe{e1}"),
                "%r13",
                out,
            );
            let _ = writeln!(out, "    fma.rn.f32 %fe{e0}, %fe{e0}, %f2, %f3;");
            let _ = writeln!(out, "    ex2.approx.f32 %fe{e0}, %fe{e0};");
            let _ = writeln!(out, "    fma.rn.f32 %fc{c0}, %fe{e0}, %fu{s}, %fc{c0};");
            let _ = writeln!(out, "    fma.rn.f32 %fe{e1}, %fe{e1}, %f2, %f3;");
            let _ = writeln!(out, "    ex2.approx.f32 %fe{e1}, %fe{e1};");
            let _ = writeln!(out, "    fma.rn.f32 %fc{c1}, %fe{e1}, %fu{s}, %fc{c1};");
        }
    }

    // Reduce 16 rows inside each warp via shfl (16, 8, 4, 2), then lane < 2 writes smem_csum!
    let _ = writeln!(out, "L_SKF_P1_WARP:");
    for c in 0..8 {
        for off in [16_u32, 8, 4, 2] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %f5, %fc{c}, {off}, 31, 0xffffffff;"
            );
            let _ = writeln!(out, "    add.f32 %fc{c}, %fc{c}, %f5;");
        }
    }
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r25, 2;");
    let _ = writeln!(out, "    @!%p2 bra L_SKF_P1_SYNC;");
    let _ = writeln!(
        out,
        "    st.shared.v4.f32 [%rd11], {{%fc0, %fc1, %fc2, %fc3}};"
    );
    let _ = writeln!(
        out,
        "    st.shared.v4.f32 [%rd11+16], {{%fc4, %fc5, %fc6, %fc7}};"
    );
    let _ = writeln!(out, "L_SKF_P1_SYNC:");
    let _ = writeln!(out, "    bar.sync 0;");

    // tid < 16 sums 16 warp partials & writes smem_v + global v_k!
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r6, 16;");
    let _ = writeln!(out, "    @!%p2 bra L_SKF_V_SYNC;");
    let _ = writeln!(out, "    mov.f32 %f8, {zero_hex};");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd12, %rd7;");
    for h in 0_u32..16 {
        let off = h * 20 * 4;
        if off == 0 {
            let _ = writeln!(out, "    ld.shared.f32 %f9, [%rd7];");
        } else {
            let _ = writeln!(out, "    ld.shared.f32 %f9, [%rd7+{off}];");
        }
        let _ = writeln!(out, "    add.f32 %f8, %f8, %f9;");
    }
    let _ = writeln!(out, "    max.f32 %f8, %f8, {eps_hex};");
    let _ = writeln!(out, "    mul.f32 %f8, %f8, %f7;");
    let _ = writeln!(out, "    div.rn.f32 %f8, {one_hex}, %f8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd13, %rd7;");
    let _ = writeln!(out, "    st.shared.f32 [%rd8], %f8;");
    let _ = writeln!(out, "    add.u32 %r9, %r17, %r6;");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r9, %r1;");
    let _ = writeln!(out, "    @!%p6 bra L_SKF_V_SYNC;");
    let _ = writeln!(out, "    add.u32 %r9, %r2, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f8;");

    let _ = writeln!(out, "L_SKF_V_SYNC:");
    let _ = writeln!(out, "    bar.sync 0;");

    // ---- PASS 2: 100% IN-REGISTER (ZERO HBM/L2 READS, ZERO ex2, ONLY 1 shfl/row!) ----
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r22, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd13, %rd7;");
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{%fc0, %fc1, %fc2, %fc3}}, [%rd7];"
    );
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{%fc4, %fc5, %fc6, %fc7}}, [%rd7+16];"
    );
    for c in 0..8 {
        let _ = writeln!(out, "    selp.f32 %fc{c}, %fc{c}, {zero_hex}, %p1;");
    }
    for s in 0_u32..4 {
        let pr = 8 + s;
        let fe_base = s * 8;
        let _ = writeln!(out, "    mov.f32 %f8, {zero_hex};");
        let _ = writeln!(out, "    and.pred %p7, %p1, %p{pr};");
        let _ = writeln!(out, "    @!%p7 bra L_SKF_R2_{s};");
        let _ = writeln!(out, "    mul.f32 %f8, %fe{fe_base}, %fc0;");
        for c in 1_u32..8 {
            let e = fe_base + c;
            let _ = writeln!(out, "    fma.rn.f32 %f8, %fe{e}, %fc{c}, %f8;");
        }
        let _ = writeln!(out, "L_SKF_R2_{s}:");
        let _ = writeln!(out, "    shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff;");
        let _ = writeln!(out, "    add.f32 %f8, %f8, %f9;");
        let _ = writeln!(out, "    add.f32 %frs{s}, %frs{s}, %f8;");
    }

    let _ = writeln!(out, "    add.u32 %r17, %r17, %r18;");
    let _ = writeln!(out, "    bra L_SKF_TILE;");

    // ---- Flush persistent register row_sums ONCE on CTA exit (lane2 == 0 only!) ----
    let _ = writeln!(out, "L_SKF_FLUSH:");
    let _ = writeln!(out, "    setp.eq.u32 %p7, %r21, 0;");
    let _ = writeln!(out, "    @!%p7 bra L_SKC_EXIT;");
    for s in 0_u32..4 {
        let pr = 8 + s;
        let r_off = s * 256;
        let _ = writeln!(out, "    @!%p{pr} bra L_SKC_EXIT;");
        if r_off == 0 {
            let _ = writeln!(out, "    mov.u32 %r8, %r20;");
        } else {
            let _ = writeln!(out, "    add.u32 %r8, %r20, {r_off};");
        }
        let _ = writeln!(out, "    mul.wide.u32 %rd7, %r8, 4;");
        let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;");
        let _ = writeln!(out, "    red.global.add.f32 [%rd7], %frs{s};");
    }
    let _ = writeln!(out, "    bra L_SKC_EXIT;");

    // ---- GENERAL SCALAR PATH: FP32 gradcheck / odd c_len / n_t > 1024 (512 threads = 16 warps) ----
    let _ = writeln!(out, "L_SK_SCALAR_INIT:");
    let _ = writeln!(out, "    shr.u32 %r20, %r6, 5;");
    let _ = writeln!(out, "    and.b32 %r21, %r6, 31;");
    let _ = writeln!(out, "    shl.b32 %r17, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r20;");
    let _ = writeln!(out, "    shl.b32 %r17, %r17, 5;");
    let _ = writeln!(out, "    shl.b32 %r18, %r5, 9;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd4, %r1;");
    let _ = writeln!(out, "L_SKS_TILE:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r17, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_SKC_EXIT;");
    let _ = writeln!(out, "    add.u32 %r7, %r17, %r21;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd5, %r7;");

    let _ = writeln!(out, "    mov.f32 %f4, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f8, {zero_hex};");
    let _ = writeln!(out, "    @!%p1 bra L_SKS_P2_INIT;");
    let _ = writeln!(out, "    mov.u64 %rd6, %rd5;");
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_SKS_P1:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_SKS_UPDV;");
    emit_load_f32_or_half(
        target, "SK1", "%p3", "%rd0", "%rd6", "%f5", "%r13", "%rd8", out,
    );
    let _ = writeln!(out, "    fma.rn.f32 %f5, %f5, %f2, %f3;");
    let _ = writeln!(out, "    ex2.approx.f32 %f5, %f5;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f6, [%rd7];");
    let _ = writeln!(out, "    fma.rn.f32 %f4, %f5, %f6, %f4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd4;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    bra L_SKS_P1;");

    let _ = writeln!(out, "L_SKS_UPDV:");
    let _ = writeln!(out, "    max.f32 %f4, %f4, {eps_hex};");
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f7;");
    let _ = writeln!(out, "    div.rn.f32 %f8, {one_hex}, %f4;");
    let _ = writeln!(out, "    add.u32 %r9, %r2, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f8;");

    let _ = writeln!(out, "L_SKS_P2_INIT:");
    let _ = writeln!(out, "    mov.u64 %rd6, %rd5;");
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_SKS_P2:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_SKS_NEXT;");
    let _ = writeln!(out, "    mov.f32 %f5, {zero_hex};");
    let _ = writeln!(out, "    @!%p1 bra L_SKS_P2_SHFL;");
    emit_load_f32_or_half(
        target, "SK2", "%p3", "%rd0", "%rd6", "%f5", "%r13", "%rd8", out,
    );
    let _ = writeln!(out, "    fma.rn.f32 %f5, %f5, %f2, %f3;");
    let _ = writeln!(out, "    ex2.approx.f32 %f5, %f5;");
    let _ = writeln!(out, "    mul.f32 %f5, %f5, %f8;");
    let _ = writeln!(out, "L_SKS_P2_SHFL:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f9, %f5, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f5, %f5, %f9;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r21, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_SKS_P2_NEXT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd7], %f5;");
    let _ = writeln!(out, "L_SKS_P2_NEXT:");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd4;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    bra L_SKS_P2;");

    let _ = writeln!(out, "L_SKS_NEXT:");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r18;");
    let _ = writeln!(out, "    bra L_SKS_TILE;");

    let _ = writeln!(out, "L_SKC_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M37 Single-Pass `v4.b32` (128-bit!) 2x-Unrolled Sinkhorn Row-Sum Accumulator (Iter 0 Pass 2).
/// `4` threads/row x `8` halfs = `32` cols (`64 B/row`), `128` rows/step x `2` = `256` rows/iter!
/// Zero `bar.sync` inside the tile loop!
fn emit_sinkhorn_row_accum_only(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let log2e_hex = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(out, ".visible .entry strata_rt_sinkhorn_row_accum_only(");
    let _ = writeln!(out, "    .param .u64 p_zt_chunk,");
    let _ = writeln!(out, "    .param .u64 p_v_k,");
    let _ = writeln!(out, "    .param .u64 p_row_sum,");
    let _ = writeln!(out, "    .param .u32 p_n_t,");
    let _ = writeln!(out, "    .param .u32 p_c_len,");
    let _ = writeln!(out, "    .param .u32 p_k_off,");
    let _ = writeln!(out, "    .param .f32 p_inv_tau_t,");
    let _ = writeln!(out, "    .param .f32 p_shift");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<10>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<24>;");
    let _ = writeln!(out, "    .reg .u64 %rd<20>;");
    let _ = writeln!(out, "    .reg .f32 %f<20>;");
    let _ = writeln!(out, "    .reg .f32 %fv<8>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_rs[2048];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_zt_chunk];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_row_sum];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_t];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_c_len];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_k_off];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_inv_tau_t];");
    let _ = writeln!(out, "    ld.param.f32 %f1, [p_shift];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %nctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;");
    let _ = writeln!(out, "    mul.f32 %f2, %f0, {log2e_hex};");
    let _ = writeln!(out, "    mul.f32 %f3, %f1, {log2e_hex};");
    let _ = writeln!(out, "    neg.f32 %f3, %f3;");

    // Fast v4.b32 path when (c_len & 7) == 0
    let _ = writeln!(out, "    and.b32 %r16, %r1, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p4, %r16, 0;");
    let _ = writeln!(out, "    @!%p4 bra L_SKR0_SCALAR;");

    let _ = writeln!(out, "    shr.u32 %r20, %r6, 2;"); // rg 0..127
    let _ = writeln!(out, "    and.b32 %r21, %r6, 3;"); // lane4 0..3
    let _ = writeln!(out, "    shl.b32 %r22, %r21, 3;"); // 8*lane4 (0, 8, 16, 24)
    let _ = writeln!(out, "    mov.u64 %rd12, smem_rs;");
    let _ = writeln!(out, "    setp.eq.u32 %p7, %r21, 0;");

    let _ = writeln!(out, "    min.u32 %r15, %r0, 2048;");
    let _ = writeln!(out, "    mov.f32 %f17, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r8, %r6;");
    let _ = writeln!(out, "L_SKR0_Z:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r15;");
    let _ = writeln!(out, "    @%p0 bra L_SKR0_ZD;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd12, %rd7;");
    let _ = writeln!(out, "    st.shared.f32 [%rd7], %f17;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 512;");
    let _ = writeln!(out, "    bra L_SKR0_Z;");
    let _ = writeln!(out, "L_SKR0_ZD:");
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "    and.b32 %r19, %r15, 0xffffff00;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd4, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd4, %rd4, 1;");
    let _ = writeln!(out, "    shl.b64 %rd13, %rd4, 7;"); // 128 * rstride
    let _ = writeln!(out, "    shl.b64 %rd14, %rd4, 8;"); // 256 * rstride

    let _ = writeln!(out, "    shl.b32 %r17, %r4, 5;");
    let _ = writeln!(out, "    shl.b32 %r18, %r5, 5;");
    let _ = writeln!(out, "L_SKR0_TILE:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r17, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_SKR0_FLUSH;");
    let _ = writeln!(out, "    add.u32 %r7, %r17, %r22;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");
    for c in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fv{c}, {zero_hex};");
    }
    let _ = writeln!(out, "    @!%p1 bra L_SKR0_P2;");
    let _ = writeln!(out, "    add.u32 %r9, %r2, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd7;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, [%rd7];"
    );
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fv4, %fv5, %fv6, %fv7}}, [%rd7+16];"
    );

    let _ = writeln!(out, "L_SKR0_P2:");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r20, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd7, %r7;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd7;");
    let _ = writeln!(out, "    shl.b64 %rd6, %rd6, 1;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd6;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd12, %rd10;");
    let _ = writeln!(out, "    mov.u32 %r8, 0;");

    let _ = writeln!(out, "L_SKR0_U2:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r19;");
    let _ = writeln!(out, "    @%p0 bra L_SKR0_REM;");
    let _ = writeln!(out, "    @!%p1 bra L_SKR0_U2Z;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd6, %rd13;");
    let _ = writeln!(
        out,
        "    ld.global.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd6];"
    );
    let _ = writeln!(
        out,
        "    ld.global.v4.b32 {{%rb4, %rb5, %rb6, %rb7}}, [%rd17];"
    );
    let _ = writeln!(out, "    bra L_SKR0_U2C;");
    let _ = writeln!(out, "L_SKR0_U2Z:");
    for b in 0..8 {
        let _ = writeln!(out, "    mov.b32 %rb{b}, 0;");
    }
    let _ = writeln!(out, "L_SKR0_U2C:");
    for k in 0_u32..2 {
        for b in 0_u32..4 {
            let rb = k * 4 + b;
            let c0 = b * 2;
            let c1 = c0 + 1;
            emit_unpack_half2(target, &format!("%rb{rb}"), "%f5", "%f8", "%r13", out);
            let _ = writeln!(out, "    fma.rn.f32 %f5, %f5, %f2, %f3;");
            let _ = writeln!(out, "    ex2.approx.f32 %f5, %f5;");
            if b == 0 {
                let _ = writeln!(out, "    mul.f32 %f15, %f5, %fv{c0};");
            } else {
                let _ = writeln!(out, "    fma.rn.f32 %f15, %f5, %fv{c0}, %f15;");
            }
            let _ = writeln!(out, "    fma.rn.f32 %f8, %f8, %f2, %f3;");
            let _ = writeln!(out, "    ex2.approx.f32 %f8, %f8;");
            let _ = writeln!(out, "    fma.rn.f32 %f15, %f8, %fv{c1}, %f15;");
        }
        for off in [2_u32, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %f16, %f15, {off}, 31, 0xffffffff;"
            );
            let _ = writeln!(out, "    add.f32 %f15, %f15, %f16;");
        }
        let rs_off = k * 512;
        let _ = writeln!(out, "    @!%p7 bra L_SKR0_N{k};");
        if rs_off == 0 {
            let _ = writeln!(out, "    ld.shared.f32 %f16, [%rd10];");
            let _ = writeln!(out, "    add.f32 %f16, %f16, %f15;");
            let _ = writeln!(out, "    st.shared.f32 [%rd10], %f16;");
        } else {
            let _ = writeln!(out, "    ld.shared.f32 %f16, [%rd10+{rs_off}];");
            let _ = writeln!(out, "    add.f32 %f16, %f16, %f15;");
            let _ = writeln!(out, "    st.shared.f32 [%rd10+{rs_off}], %f16;");
        }
        let _ = writeln!(out, "L_SKR0_N{k}:");
    }
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, 1024;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 256;");
    let _ = writeln!(out, "    bra L_SKR0_U2;");

    let _ = writeln!(out, "L_SKR0_REM:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_SKR0_NEXT;");
    let _ = writeln!(out, "    add.u32 %r9, %r8, %r20;");
    let _ = writeln!(out, "    setp.lt.u32 %p8, %r9, %r0;");
    let _ = writeln!(out, "    and.pred %p9, %p8, %p1;");
    let _ = writeln!(out, "    mov.f32 %f15, {zero_hex};");
    let _ = writeln!(out, "    @!%p9 bra L_SKR0_RSHFL;");
    let _ = writeln!(
        out,
        "    ld.global.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd6];"
    );
    for b in 0_u32..4 {
        let c0 = b * 2;
        let c1 = c0 + 1;
        emit_unpack_half2(target, &format!("%rb{b}"), "%f5", "%f8", "%r13", out);
        let _ = writeln!(out, "    fma.rn.f32 %f5, %f5, %f2, %f3;");
        let _ = writeln!(out, "    ex2.approx.f32 %f5, %f5;");
        let _ = writeln!(out, "    fma.rn.f32 %f15, %f5, %fv{c0}, %f15;");
        let _ = writeln!(out, "    fma.rn.f32 %f8, %f8, %f2, %f3;");
        let _ = writeln!(out, "    ex2.approx.f32 %f8, %f8;");
        let _ = writeln!(out, "    fma.rn.f32 %f15, %f8, %fv{c1}, %f15;");
    }
    let _ = writeln!(out, "L_SKR0_RSHFL:");
    for off in [2_u32, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f16, %f15, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f15, %f15, %f16;");
    }
    let _ = writeln!(out, "    and.pred %p9, %p8, %p7;");
    let _ = writeln!(out, "    @!%p9 bra L_SKR0_RN;");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r9, 2048;");
    let _ = writeln!(out, "    @!%p6 bra L_SKR0_RG;");
    let _ = writeln!(out, "    ld.shared.f32 %f16, [%rd10];");
    let _ = writeln!(out, "    add.f32 %f16, %f16, %f15;");
    let _ = writeln!(out, "    st.shared.f32 [%rd10], %f16;");
    let _ = writeln!(out, "    bra L_SKR0_RN;");
    let _ = writeln!(out, "L_SKR0_RG:");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd7], %f15;");
    let _ = writeln!(out, "L_SKR0_RN:");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd13;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, 512;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 128;");
    let _ = writeln!(out, "    bra L_SKR0_REM;");

    let _ = writeln!(out, "L_SKR0_NEXT:");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r18;");
    let _ = writeln!(out, "    bra L_SKR0_TILE;");

    let _ = writeln!(out, "L_SKR0_FLUSH:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    mov.u32 %r8, %r6;");
    let _ = writeln!(out, "L_SKR0_FLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r15;");
    let _ = writeln!(out, "    @%p0 bra L_SKR0_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd12, %rd7;");
    let _ = writeln!(out, "    ld.shared.f32 %f16, [%rd8];");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd7;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd8], %f16;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 512;");
    let _ = writeln!(out, "    bra L_SKR0_FLOOP;");

    // ---- Scalar fallback for unaligned c_len (not multiple of 8) ----
    let _ = writeln!(out, "L_SKR0_SCALAR:");
    let _ = writeln!(out, "    shr.u32 %r20, %r6, 5;");
    let _ = writeln!(out, "    and.b32 %r21, %r6, 31;");
    let _ = writeln!(out, "    shl.b32 %r17, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r20;");
    let _ = writeln!(out, "    shl.b32 %r17, %r17, 5;");
    let _ = writeln!(out, "    shl.b32 %r18, %r5, 9;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd4, %r1;");
    let _ = writeln!(out, "L_SKR0_ST:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r17, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_SKR0_EXIT;");
    let _ = writeln!(out, "    add.u32 %r7, %r17, %r21;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    mov.f32 %fv0, {zero_hex};");
    let _ = writeln!(out, "    @!%p1 bra L_SKR0_SR0;");
    let _ = writeln!(out, "    add.u32 %r9, %r2, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %fv0, [%rd7];");
    let _ = writeln!(out, "L_SKR0_SR0:");
    let _ = writeln!(out, "    cvt.u64.u32 %rd6, %r7;");
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_SKR0_SR:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_SKR0_SN;");
    let _ = writeln!(out, "    mov.f32 %f5, {zero_hex};");
    let _ = writeln!(out, "    @!%p1 bra L_SKR0_SSH;");
    let _ = writeln!(out, "    shl.b64 %rd8, %rd6, 1;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd0, %rd8;");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    ld.global.u16 %r13, [%rd8];");
        let _ = writeln!(out, "    shl.b32 %r13, %r13, 16;");
        let _ = writeln!(out, "    mov.b32 %f5, %r13;");
    } else {
        let _ = writeln!(out, "    ld.global.b16 %rh0, [%rd8];");
        let _ = writeln!(out, "    cvt.f32.f16 %f5, %rh0;");
    }
    let _ = writeln!(out, "    fma.rn.f32 %f5, %f5, %f2, %f3;");
    let _ = writeln!(out, "    ex2.approx.f32 %f5, %f5;");
    let _ = writeln!(out, "    mul.f32 %f5, %f5, %fv0;");
    let _ = writeln!(out, "L_SKR0_SSH:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f16, %f5, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f5, %f5, %f16;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r21, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_SKR0_SRN;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd7], %f5;");
    let _ = writeln!(out, "L_SKR0_SRN:");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd4;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    bra L_SKR0_SR;");
    let _ = writeln!(out, "L_SKR0_SN:");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r18;");
    let _ = writeln!(out, "    bra L_SKR0_ST;");

    let _ = writeln!(out, "L_SKR0_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Finalize Sinkhorn row scaling: `u_t[t] = scale / max(row_sum[t], 1e-12)`.
fn emit_sinkhorn_row_norm(out: &mut String) {
    let eps_hex = ptx_f32_hex(1e-12);
    let _ = writeln!(out, ".visible .entry strata_rt_sinkhorn_row_norm(");
    let _ = writeln!(out, "    .param .u64 p_row_sum,");
    let _ = writeln!(out, "    .param .u64 p_u_t,");
    let _ = writeln!(out, "    .param .u32 p_n_t,");
    let _ = writeln!(out, "    .param .f32 p_scale");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_row_sum];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_u_t];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_t];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_scale];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r1, %r1, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r1, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_SKR_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r1, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd3];");
    let _ = writeln!(out, "    max.f32 %f1, %f1, {eps_hex};");
    let _ = writeln!(out, "    div.rn.f32 %f2, %f0, %f1;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd2;");
    let _ = writeln!(out, "    st.global.f32 [%rd4], %f2;");
    let _ = writeln!(out, "L_SKR_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Chunked Student Online-LSE + Cross-Entropy Dot Accumulation (supports `f32` or `half` inputs!).
/// Grid: `(N_s, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_dinov3_proto_fwd_chunk(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let ninf_hex = ptx_f32_hex(-1e30);
    let log2e_hex = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(out, ".visible .entry strata_rt_dinov3_proto_fwd_chunk(");
    let _ = writeln!(out, "    .param .u64 p_zs_chunk,");
    let _ = writeln!(out, "    .param .u64 p_zt_chunk,");
    let _ = writeln!(out, "    .param .u64 p_u_t,");
    let _ = writeln!(out, "    .param .u64 p_v_k,");
    let _ = writeln!(out, "    .param .u64 p_pair_off,");
    let _ = writeln!(out, "    .param .u64 p_pair_t,");
    let _ = writeln!(out, "    .param .u64 p_pair_w,");
    let _ = writeln!(out, "    .param .u64 p_m_s,");
    let _ = writeln!(out, "    .param .u64 p_l_s,");
    let _ = writeln!(out, "    .param .u64 p_dot_sum,");
    let _ = writeln!(out, "    .param .u32 p_n_s,");
    let _ = writeln!(out, "    .param .u32 p_c_len,");
    let _ = writeln!(out, "    .param .u32 p_k_off,");
    let _ = writeln!(out, "    .param .f32 p_inv_tau_s,");
    let _ = writeln!(out, "    .param .f32 p_inv_tau_t,");
    let _ = writeln!(out, "    .param .f32 p_shift,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<18>;");
    let _ = writeln!(out, "    .reg .f32 %f<18>;");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_r[16];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_zs_chunk];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_zt_chunk];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_u_t];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_v_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_pair_off];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_pair_t];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_pair_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_m_s];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_l_s];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_dot_sum];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_s];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_c_len];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_k_off];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_inv_tau_s];");
    let _ = writeln!(out, "    ld.param.f32 %f1, [p_inv_tau_t];");
    let _ = writeln!(out, "    ld.param.f32 %f2, [p_shift];");
    let _ = writeln!(out, "    ld.param.u32 %r13, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p3, %r13, 0;");

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_DPF_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r5, %r4, 5;");
    let _ = writeln!(out, "    and.b32 %r6, %r4, 31;");

    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r3, %r1;"); // s * c_len (element index!)

    let _ = writeln!(out, "    mov.f32 %f3, {ninf_hex};");
    let _ = writeln!(out, "    mov.u32 %r7, %r4;");
    let _ = writeln!(out, "L_DPF_MAX:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r7, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_DPF_MAX_RED;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r7;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd11;");
    emit_load_f32_or_half(
        target, "PF1", "%p3", "%rd0", "%rd16", "%f4", "%r14", "%rd17", out,
    );
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f0;");
    let _ = writeln!(out, "    max.f32 %f3, %f3, %f4;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 128;");
    let _ = writeln!(out, "    bra L_DPF_MAX;");

    let _ = writeln!(out, "L_DPF_MAX_RED:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f4, %f3, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %f3, %f3, %f4;");
    }
    let _ = writeln!(out, "    mov.u64 %rd12, smem_r;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r6, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_DPF_MS1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd12, %rd11;");
    let _ = writeln!(out, "    st.shared.f32 [%rd11], %f3;");
    let _ = writeln!(out, "L_DPF_MS1:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd12];");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd12+4];");
    let _ = writeln!(out, "    max.f32 %f3, %f3, %f4;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd12+8];");
    let _ = writeln!(out, "    max.f32 %f3, %f3, %f4;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd12+12];");
    let _ = writeln!(out, "    max.f32 %f3, %f3, %f4;");

    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd7, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd13];");
    let _ = writeln!(out, "    max.f32 %f6, %f5, %f3;");

    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd4, %rd14;");
    let _ = writeln!(out, "    ld.global.u32 %r8, [%rd14];");
    let _ = writeln!(out, "    ld.global.u32 %r9, [%rd14+4];");

    let _ = writeln!(out, "    mul.f32 %f7, %f1, {log2e_hex};");
    let _ = writeln!(out, "    mul.f32 %f8, %f2, {log2e_hex};");
    let _ = writeln!(out, "    neg.f32 %f8, %f8;");

    let _ = writeln!(out, "    mov.f32 %f9, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %f10, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r7, %r4;");
    let _ = writeln!(out, "L_DPF_SUM:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r7, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_DPF_SUM_RED;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r7;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd11;");
    emit_load_f32_or_half(
        target, "PF2", "%p3", "%rd0", "%rd16", "%f4", "%r14", "%rd17", out,
    );
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f0;");
    let _ = writeln!(out, "    sub.f32 %f11, %f4, %f6;");
    let _ = writeln!(out, "    mul.f32 %f11, %f11, {log2e_hex};");
    let _ = writeln!(out, "    ex2.approx.f32 %f11, %f11;");
    let _ = writeln!(out, "    add.f32 %f9, %f9, %f11;");

    let _ = writeln!(out, "    add.u32 %r10, %r2, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd3, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f12, [%rd11];");
    let _ = writeln!(out, "    mul.f32 %f12, %f12, %f4;");

    let _ = writeln!(out, "    mov.u32 %r11, %r8;");
    let _ = writeln!(out, "L_DPF_PAIR:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r11, %r9;");
    let _ = writeln!(out, "    @%p1 bra L_DPF_NEXTC;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd5, %rd11;");
    let _ = writeln!(out, "    ld.global.u32 %r12, [%rd15];");
    let _ = writeln!(out, "    add.u64 %rd15, %rd6, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f13, [%rd15];");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd2, %rd15;");
    let _ = writeln!(out, "    ld.global.f32 %f14, [%rd15];");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r12, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r7;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd11;");
    emit_load_f32_or_half(
        target, "PF3", "%p3", "%rd1", "%rd16", "%f15", "%r14", "%rd17", out,
    );
    let _ = writeln!(out, "    fma.rn.f32 %f15, %f15, %f7, %f8;");
    let _ = writeln!(out, "    ex2.approx.f32 %f15, %f15;");
    let _ = writeln!(out, "    mul.f32 %f15, %f15, %f14;");
    let _ = writeln!(out, "    mul.f32 %f15, %f15, %f13;");
    let _ = writeln!(out, "    fma.rn.f32 %f10, %f15, %f12, %f10;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, 1;");
    let _ = writeln!(out, "    bra L_DPF_PAIR;");

    let _ = writeln!(out, "L_DPF_NEXTC:");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 128;");
    let _ = writeln!(out, "    bra L_DPF_SUM;");

    let _ = writeln!(out, "L_DPF_SUM_RED:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f4, %f9, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f9, %f9, %f4;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f4, %f10, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f10, %f10, %f4;");
    }
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r6, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_DPF_RS1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd12, %rd11;");
    let _ = writeln!(out, "    st.shared.f32 [%rd11], %f9;");
    let _ = writeln!(out, "L_DPF_RS1:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r4, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_DPF_RD2;");
    let _ = writeln!(out, "    ld.shared.f32 %f9, [%rd12];");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd12+4];");
    let _ = writeln!(out, "    add.f32 %f9, %f9, %f4;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd12+8];");
    let _ = writeln!(out, "    add.f32 %f9, %f9, %f4;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd12+12];");
    let _ = writeln!(out, "    add.f32 %f9, %f9, %f4;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd8, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f16, [%rd14];");
    let _ = writeln!(out, "    sub.f32 %f17, %f5, %f6;");
    let _ = writeln!(out, "    mul.f32 %f17, %f17, {log2e_hex};");
    let _ = writeln!(out, "    ex2.approx.f32 %f17, %f17;");
    let _ = writeln!(out, "    fma.rn.f32 %f16, %f16, %f17, %f9;");
    let _ = writeln!(out, "    st.global.f32 [%rd13], %f6;");
    let _ = writeln!(out, "    st.global.f32 [%rd14], %f16;");

    let _ = writeln!(out, "L_DPF_RD2:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r6, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_DPF_RS2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd12, %rd11;");
    let _ = writeln!(out, "    st.shared.f32 [%rd11], %f10;");
    let _ = writeln!(out, "L_DPF_RS2:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r4, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_DPF_EXIT;");
    let _ = writeln!(out, "    ld.shared.f32 %f10, [%rd12];");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd12+4];");
    let _ = writeln!(out, "    add.f32 %f10, %f10, %f4;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd12+8];");
    let _ = writeln!(out, "    add.f32 %f10, %f10, %f4;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd12+12];");
    let _ = writeln!(out, "    add.f32 %f10, %f10, %f4;");
    let _ = writeln!(out, "    atom.global.add.f32 %f4, [%rd9], %f10;");

    let _ = writeln!(out, "L_DPF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Finalize `lse_s[s] = m_s[s] + ln(l_s[s])` and accumulate `loss_out += W_s[s] * lse_s[s]`.
fn emit_dinov3_proto_finalize_loss(out: &mut String) {
    let ln2_hex = ptx_f32_hex(std::f32::consts::LN_2);
    let _ = writeln!(out, ".visible .entry strata_rt_dinov3_proto_finalize_loss(");
    let _ = writeln!(out, "    .param .u64 p_m_s,");
    let _ = writeln!(out, "    .param .u64 p_l_s,");
    let _ = writeln!(out, "    .param .u64 p_row_w,");
    let _ = writeln!(out, "    .param .u64 p_dot_sum,");
    let _ = writeln!(out, "    .param .u64 p_lse_s,");
    let _ = writeln!(out, "    .param .u64 p_loss_out,");
    let _ = writeln!(out, "    .param .u32 p_n_s");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_m_s];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_l_s];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_row_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dot_sum];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_lse_s];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_loss_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_s];");

    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r1, %r1, %r2, %r3;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r1, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_DPFIN_ROW;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd3];");
    let _ = writeln!(out, "    neg.f32 %f0, %f0;");
    let _ = writeln!(out, "    atom.global.add.f32 %f1, [%rd5], %f0;");
    let _ = writeln!(out, "L_DPFIN_ROW:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r1, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_DPFIN_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r1, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd7];");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd7];");
    let _ = writeln!(out, "    lg2.approx.f32 %f1, %f1;");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, {ln2_hex}, %f0;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd4, %rd6;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f0;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd7];");
    let _ = writeln!(out, "    mul.f32 %f3, %f0, %f2;");
    let _ = writeln!(out, "    atom.global.add.f32 %f4, [%rd5], %f3;");
    let _ = writeln!(out, "L_DPFIN_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Chunked Exact In-Place Student Prototype Logit Gradient Transform:
/// Overwrites `zs_chunk[s, c]` IN-PLACE (`f32` if `p_is_half=0`, or `half` scaled by `p_grad_scale`
/// if `p_is_half=1` — ZERO host sync & ZERO cast copy!).
/// Grid: `(ceil(c_len / 128), N_s, 1)`, Block: `(128, 1, 1)`.
fn emit_dinov3_proto_bwd_chunk(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let log2e_hex = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(out, ".visible .entry strata_rt_dinov3_proto_bwd_chunk(");
    let _ = writeln!(out, "    .param .u64 p_zs_chunk,");
    let _ = writeln!(out, "    .param .u64 p_zt_chunk,");
    let _ = writeln!(out, "    .param .u64 p_u_t,");
    let _ = writeln!(out, "    .param .u64 p_v_k,");
    let _ = writeln!(out, "    .param .u64 p_pair_off,");
    let _ = writeln!(out, "    .param .u64 p_pair_t,");
    let _ = writeln!(out, "    .param .u64 p_pair_w,");
    let _ = writeln!(out, "    .param .u64 p_row_w,");
    let _ = writeln!(out, "    .param .u64 p_lse_s,");
    let _ = writeln!(out, "    .param .u32 p_n_s,");
    let _ = writeln!(out, "    .param .u32 p_c_len,");
    let _ = writeln!(out, "    .param .u32 p_k_off,");
    let _ = writeln!(out, "    .param .f32 p_inv_tau_s,");
    let _ = writeln!(out, "    .param .f32 p_inv_tau_t,");
    let _ = writeln!(out, "    .param .f32 p_shift,");
    let _ = writeln!(out, "    .param .u64 p_grad_loss_ptr,");
    let _ = writeln!(out, "    .param .f32 p_boost,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<19>;");
    let _ = writeln!(out, "    .reg .f32 %f<16>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_zs_chunk];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_zt_chunk];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_u_t];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_v_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_pair_off];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_pair_t];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_pair_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_row_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_lse_s];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_s];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_c_len];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_k_off];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_inv_tau_s];");
    let _ = writeln!(out, "    ld.param.f32 %f1, [p_inv_tau_t];");
    let _ = writeln!(out, "    ld.param.f32 %f2, [p_shift];");
    let _ = writeln!(out, "    ld.param.u64 %rd18, [p_grad_loss_ptr];");
    let _ = writeln!(out, "    ld.param.f32 %f3, [p_boost];");
    let _ = writeln!(out, "    ld.global.f32 %f15, [%rd18];");
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f15;"); // grad_loss * boost (0 host sync!)
    let _ = writeln!(out, "    ld.param.u32 %r13, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p3, %r13, 0;");

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r6, %r3, %r4, %r5;");
    let _ = writeln!(out, "    mov.u32 %r7, %ctaid.y;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r1;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r7, %r0;");
    let _ = writeln!(out, "    or.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @%p0 bra L_DPB_EXIT;");

    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r7, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd10, %r6;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd9, %rd10;"); // elem idx (s, c)
    emit_load_f32_or_half(
        target, "PB1", "%p3", "%rd0", "%rd15", "%f4", "%r14", "%rd16", out,
    );

    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd8, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd12];");
    let _ = writeln!(out, "    add.u64 %rd12, %rd7, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f6, [%rd12];");

    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f0;");
    let _ = writeln!(out, "    sub.f32 %f4, %f4, %f5;");
    let _ = writeln!(out, "    mul.f32 %f4, %f4, {log2e_hex};");
    let _ = writeln!(out, "    ex2.approx.f32 %f4, %f4;");
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f6;");

    let _ = writeln!(out, "    add.u32 %r8, %r2, %r6;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd3, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f7, [%rd12];");

    let _ = writeln!(out, "    add.u64 %rd12, %rd4, %rd11;");
    let _ = writeln!(out, "    ld.global.u32 %r9, [%rd12];");
    let _ = writeln!(out, "    ld.global.u32 %r10, [%rd12+4];");

    let _ = writeln!(out, "    mul.f32 %f8, %f1, {log2e_hex};");
    let _ = writeln!(out, "    mul.f32 %f9, %f2, {log2e_hex};");
    let _ = writeln!(out, "    neg.f32 %f9, %f9;");
    let _ = writeln!(out, "    mov.f32 %f10, {zero_hex};");

    let _ = writeln!(out, "    mov.u32 %r11, %r9;");
    let _ = writeln!(out, "L_DPB_PAIR:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r11, %r10;");
    let _ = writeln!(out, "    @%p1 bra L_DPB_ST;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd5, %rd12;");
    let _ = writeln!(out, "    ld.global.u32 %r12, [%rd13];");
    let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f11, [%rd13];");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd13;");
    let _ = writeln!(out, "    ld.global.f32 %f12, [%rd13];");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r12, %r1;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd13, %rd10;");
    emit_load_f32_or_half(
        target, "PB2", "%p3", "%rd1", "%rd13", "%f13", "%r14", "%rd17", out,
    );
    let _ = writeln!(out, "    fma.rn.f32 %f13, %f13, %f8, %f9;");
    let _ = writeln!(out, "    ex2.approx.f32 %f13, %f13;");
    let _ = writeln!(out, "    mul.f32 %f13, %f13, %f12;");
    let _ = writeln!(out, "    fma.rn.f32 %f10, %f13, %f11, %f10;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, 1;");
    let _ = writeln!(out, "    bra L_DPB_PAIR;");

    let _ = writeln!(out, "L_DPB_ST:");
    let _ = writeln!(out, "    mul.f32 %f10, %f10, %f7;");
    let _ = writeln!(out, "    sub.f32 %f4, %f4, %f10;");
    let _ = writeln!(out, "    mul.f32 %f14, %f3, %f0;"); // grad_scale * inv_tau_s
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f14;");
    let _ = writeln!(out, "    @%p3 bra L_DPB_ST_H;");
    let _ = writeln!(out, "    st.global.f32 [%rd16], %f4;");
    let _ = writeln!(out, "    bra L_DPB_EXIT;");
    let _ = writeln!(out, "L_DPB_ST_H:");
    emit_f32_to_half_b16(target, "%rh0", "%f4", out);
    let _ = writeln!(out, "    st.global.b16 [%rd16], %rh0;");

    let _ = writeln!(out, "L_DPB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
