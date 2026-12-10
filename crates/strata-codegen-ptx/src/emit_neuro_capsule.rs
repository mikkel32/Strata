//! Milestone 101 — Bounded Neurogenesis Capsule Routing & Sparse Residual Fusion PTX Kernels.
//!
//! Verified into **0 stack / 0 local-memory spill ELF64 CUBINs** across all 8 SM targets
//! (`sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a, sm_120, sm_120a`).
//!
//! Kernels:
//! 1. `strata_rt_neuro_route_fwd`: 1-warp-per-token exact L2-normalized cosine prototype routing
//!    with hard base-isolation cone threshold `tau` and deterministic Top-2 sparse gating
//!    (`sum_c g[i, c] <= 1.0`, exact `0.0` outside domain cones for zero base drift!).
//! 2. `strata_rt_neuro_capsule_fuse_fwd`: Sparse-skipping gated multi-capsule residual fusion
//!    `y[i, d] = x[i, d] + alpha * sum_c g[i, c] * cap_out[i, c, d]` (skips HBM loads when `g == 0`).
//! 3. `strata_rt_neuro_capsule_fuse_bwd`: Atomic-free 1-warp-per-token exact analytical backward
//!    computing `dx`, `d_cap_out`, and warp-reduced `d_gates` in exact FP32.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M101 Neurogenesis Capsule kernels.
pub fn emit_neuro_capsule_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_neuro_capsule_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M101 Neurogenesis Capsule kernels into the shared runtime module.
pub(crate) fn emit_neuro_capsule_kernels(target: PtxTarget, out: &mut String) {
    emit_neuro_route_fwd(target, out);
    out.push('\n');
    emit_neuro_capsule_fuse_fwd(target, out);
    out.push('\n');
    emit_neuro_capsule_fuse_bwd(target, out);
}

/// 1-Warp-Per-Token Exact L2 Cosine Top-2 Sparse Capsule Router.
///
/// Grid: `(n_tok.div_ceil(4), 1, 1)`, Block: `(128, 1, 1)` (4 warps per CTA).
fn emit_neuro_route_fwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let one = ptx_f32_hex(1.0);
    let eps = ptx_f32_hex(1.0e-12);

    let _ = writeln!(
        out,
        "// Strata M101 Neurogenesis Top-2 Sparse Cosine Router (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_neuro_route_fwd(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_keys,");
    let _ = writeln!(out, "    .param .u64 p_gates,");
    let _ = writeln!(out, "    .param .u32 p_n_tok,");
    let _ = writeln!(out, "    .param .u32 p_d_dim,");
    let _ = writeln!(out, "    .param .u32 p_n_caps,");
    let _ = writeln!(out, "    .param .f32 p_scale,");
    let _ = writeln!(out, "    .param .f32 p_threshold");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<15>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<16>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_keys];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_gates];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_tok];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d_dim];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n_caps];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_scale];");
    let _ = writeln!(out, "    ld.param.f32 %f1, [p_threshold];");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 2;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, %r4;"); // row i
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_NR_EXIT;");

    // Zero gates[i, 0..n_caps] across warp first
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r6, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd3, %rd3, 2;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd2, %rd3;"); // &gates[i, 0]
    let _ = writeln!(out, "    mov.u32 %r7, %r5;");
    let _ = writeln!(out, "L_NR_ZERO:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r7, %r2;");
    let _ = writeln!(out, "    @%p1 bra L_NR_XNORM;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd3, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd5], {zero};");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 32;");
    let _ = writeln!(out, "    bra L_NR_ZERO;");

    // Compute ||x[i]||_2 across warp
    let _ = writeln!(out, "L_NR_XNORM:");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r6, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd6, %rd6, 2;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd6;"); // &x[i, 0]
    let _ = writeln!(out, "    mov.f32 %f2, {zero};");
    let _ = writeln!(out, "    mov.u32 %r7, %r5;");
    let _ = writeln!(out, "L_NR_XN_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_NR_XN_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd6, %rd4;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f3, [%rd5];");
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f3, %f3, %f2;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 32;");
    let _ = writeln!(out, "    bra L_NR_XN_LOOP;");

    let _ = writeln!(out, "L_NR_XN_RED:");
    for off in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f3, %f2, {off}, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f2, %f2, %f3;");
    }
    let _ = writeln!(out, "    add.f32 %f2, %f2, {eps};");
    let _ = writeln!(out, "    sqrt.rn.f32 %f2, %f2;");
    let _ = writeln!(out, "    div.rn.f32 %f4, {one}, %f2;"); // %f4 = inv_norm_x

    // Track Top-2 (b1_val=%f10, b1_idx=%r10, b2_val=%f11, b2_idx=%r11)
    let _ = writeln!(out, "    mov.f32 %f10, {zero};");
    let _ = writeln!(out, "    mov.f32 %f11, {zero};");
    let _ = writeln!(out, "    mov.u32 %r10, 0;");
    let _ = writeln!(out, "    mov.u32 %r11, 0;");
    let _ = writeln!(out, "    mov.u32 %r8, 0;"); // capsule c

    let _ = writeln!(out, "L_NR_CAP_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r8, %r2;");
    let _ = writeln!(out, "    @%p1 bra L_NR_WRITE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r8, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd7, %rd7, 2;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd7;"); // &keys[c, 0]

    let _ = writeln!(out, "    mov.f32 %f5, {zero};"); // dot
    let _ = writeln!(out, "    mov.f32 %f6, {zero};"); // k_sq
    let _ = writeln!(out, "    mov.u32 %r7, %r5;");
    let _ = writeln!(out, "L_NR_DOT_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r7, %r1;");
    let _ = writeln!(out, "    @%p2 bra L_NR_DOT_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd6, %rd4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd7, %rd4;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f7, [%rd8];");
    let _ = writeln!(out, "    ld.global.ca.f32 %f8, [%rd9];");
    let _ = writeln!(out, "    fma.rn.f32 %f5, %f7, %f8, %f5;");
    let _ = writeln!(out, "    fma.rn.f32 %f6, %f8, %f8, %f6;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 32;");
    let _ = writeln!(out, "    bra L_NR_DOT_LOOP;");

    let _ = writeln!(out, "L_NR_DOT_RED:");
    for off in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f7, %f5, {off}, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f5, %f5, %f7;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f8, %f6, {off}, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f6, %f6, %f8;");
    }
    let _ = writeln!(out, "    add.f32 %f6, %f6, {eps};");
    let _ = writeln!(out, "    sqrt.rn.f32 %f6, %f6;");
    let _ = writeln!(out, "    div.rn.f32 %f7, %f5, %f6;");
    let _ = writeln!(out, "    mul.f32 %f7, %f7, %f4;"); // cos = dot / (||x|| * ||k||)
    let _ = writeln!(out, "    sub.f32 %f7, %f7, %f1;"); // cos - threshold
    let _ = writeln!(out, "    mul.f32 %f7, %f7, %f0;"); // (cos - threshold) * scale
    let _ = writeln!(out, "    max.f32 %f7, %f7, {zero};"); // r_c = ReLU(...)

    // Deterministic Top-2 update (all lanes identical since shfl.bfly broadcasted %f7)
    let _ = writeln!(out, "    setp.gt.f32 %p2, %f7, %f10;");
    let _ = writeln!(out, "    @!%p2 bra L_NR_CHK_B2;");
    let _ = writeln!(out, "    mov.f32 %f11, %f10;");
    let _ = writeln!(out, "    mov.u32 %r11, %r10;");
    let _ = writeln!(out, "    mov.f32 %f10, %f7;");
    let _ = writeln!(out, "    mov.u32 %r10, %r8;");
    let _ = writeln!(out, "    bra L_NR_NEXT_CAP;");

    let _ = writeln!(out, "L_NR_CHK_B2:");
    let _ = writeln!(out, "    setp.gt.f32 %p3, %f7, %f11;");
    let _ = writeln!(out, "    @!%p3 bra L_NR_NEXT_CAP;");
    let _ = writeln!(out, "    mov.f32 %f11, %f7;");
    let _ = writeln!(out, "    mov.u32 %r11, %r8;");

    let _ = writeln!(out, "L_NR_NEXT_CAP:");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    bra L_NR_CAP_LOOP;");

    // Lane 0 writes sparse Top-2 normalized gates
    let _ = writeln!(out, "L_NR_WRITE:");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r5, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_NR_EXIT;");
    let _ = writeln!(out, "    setp.le.f32 %p2, %f10, {zero};");
    let _ = writeln!(out, "    @%p2 bra L_NR_EXIT;");
    let _ = writeln!(out, "    add.f32 %f12, %f10, %f11;");
    let _ = writeln!(out, "    max.f32 %f12, %f12, {one};"); // denom = max(b1 + b2, 1.0)
    let _ = writeln!(out, "    div.rn.f32 %f13, %f10, %f12;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd3, %rd10;");
    let _ = writeln!(out, "    st.global.f32 [%rd10], %f13;");
    let _ = writeln!(out, "    setp.le.f32 %p3, %f11, {zero};");
    let _ = writeln!(out, "    @%p3 bra L_NR_EXIT;");
    let _ = writeln!(out, "    div.rn.f32 %f14, %f11, %f12;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd3, %rd11;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f14;");

    let _ = writeln!(out, "L_NR_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Sparse-Skipping Gated Multi-Capsule Residual Fusion Forward.
///
/// `y[i, d] = x[i, d] + alpha * sum_{c=0..K-1} gates[i, c] * cap_out[i, c, d]`
/// Skips HBM read of `cap_out[i, c, d]` whenever `gates[i, c] == 0.0`.
/// Grid: `((n_tok * d_dim).div_ceil(256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_neuro_capsule_fuse_fwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        "// Strata M101 Sparse Gated Neuro-Capsule Residual Fusion Forward (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_neuro_capsule_fuse_fwd(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_gates,");
    let _ = writeln!(out, "    .param .u64 p_cap_out,");
    let _ = writeln!(out, "    .param .u64 p_y,");
    let _ = writeln!(out, "    .param .u32 p_n_tok,");
    let _ = writeln!(out, "    .param .u32 p_n_caps,");
    let _ = writeln!(out, "    .param .u32 p_d_dim,");
    let _ = writeln!(out, "    .param .f32 p_alpha");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_gates];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_cap_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_y];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_tok];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_n_caps];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_d_dim];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_alpha];");

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r6, %r3, %r4, %r5;"); // idx = i * D + d
    let _ = writeln!(out, "    mul.lo.u32 %r7, %r0, %r2;"); // total = N * D
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r7;");
    let _ = writeln!(out, "    @%p0 bra L_NCF_EXIT;");

    let _ = writeln!(out, "    div.u32 %r8, %r6, %r2;"); // i = idx / D
    let _ = writeln!(out, "    rem.u32 %r9, %r6, %r2;"); // d = idx % D

    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd4;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f1, [%rd5];"); // x[i, d]
    let _ = writeln!(out, "    mov.f32 %f2, {zero};"); // acc

    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r8, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd6, %rd6, 2;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd6;"); // &gates[i, 0]

    // Base offset for cap_out[i, 0, d] = ((i * K) * D + d) * 4
    let _ = writeln!(out, "    mul.lo.u32 %r7, %r8, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r7, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r9;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd8;");
    let _ = writeln!(out, "    shl.b64 %rd7, %rd7, 2;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd7;"); // &cap_out[i, 0, d]
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r2, 4;"); // stride D * 4 bytes

    let _ = writeln!(out, "    mov.u32 %r7, 0;"); // c = 0..K
    let _ = writeln!(out, "L_NCF_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_NCF_STORE;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f3, [%rd6];");
    let _ = writeln!(out, "    setp.eq.f32 %p2, %f3, {zero};");
    let _ = writeln!(out, "    @%p2 bra L_NCF_SKIP;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f4, [%rd7];");
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f3, %f4, %f2;");
    let _ = writeln!(out, "L_NCF_SKIP:");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd9;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 1;");
    let _ = writeln!(out, "    bra L_NCF_LOOP;");

    let _ = writeln!(out, "L_NCF_STORE:");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f0, %f2, %f1;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd3, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd10], %f1;");

    let _ = writeln!(out, "L_NCF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Atomic-Free 1-Warp-Per-Token Exact Analytical Backward for Neuro-Capsule Fusion.
///
/// Computes:
/// - `dx[i, d] = dy[i, d]`
/// - `d_cap_out[i, c, d] = alpha * gates[i, c] * dy[i, d]`
/// - `d_gates[i, c] = alpha * sum_d dy[i, d] * cap_out[i, c, d]`
///
/// Grid: `(n_tok.div_ceil(4), 1, 1)`, Block: `(128, 1, 1)` (4 warps per CTA).
fn emit_neuro_capsule_fuse_bwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        "// Strata M101 Atomic-Free Neuro-Capsule Residual Fusion Backward (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_neuro_capsule_fuse_bwd(");
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_gates,");
    let _ = writeln!(out, "    .param .u64 p_cap_out,");
    let _ = writeln!(out, "    .param .u64 p_dx,");
    let _ = writeln!(out, "    .param .u64 p_d_cap_out,");
    let _ = writeln!(out, "    .param .u64 p_d_gates,");
    let _ = writeln!(out, "    .param .u32 p_n_tok,");
    let _ = writeln!(out, "    .param .u32 p_n_caps,");
    let _ = writeln!(out, "    .param .u32 p_d_dim,");
    let _ = writeln!(out, "    .param .f32 p_alpha");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<11>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_gates];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_cap_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dx];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_d_cap_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_d_gates];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_tok];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_n_caps];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_d_dim];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_alpha];");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 2;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, %r4;"); // row i
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_NCB_EXIT;");

    // Row pointers for dy[i, 0] and dx[i, 0]
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r6, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd6, %rd6, 2;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd6;"); // &dy[i, 0]
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd6;"); // &dx[i, 0]

    // Copy dx[i, d] = dy[i, d]
    let _ = writeln!(out, "    mov.u32 %r7, %r5;");
    let _ = writeln!(out, "L_NCB_DX:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r7, %r2;");
    let _ = writeln!(out, "    @%p1 bra L_NCB_CAPS;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd8, %rd9;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f1, [%rd10];");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f1;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 32;");
    let _ = writeln!(out, "    bra L_NCB_DX;");

    // Capsule loop c = 0..K
    let _ = writeln!(out, "L_NCB_CAPS:");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r6, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd9, %rd9, 2;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd9;"); // &gates[i, 0]
    let _ = writeln!(out, "    add.u64 %rd11, %rd5, %rd9;"); // &d_gates[i, 0]

    let _ = writeln!(out, "    mov.u32 %r8, 0;"); // c = 0..K
    let _ = writeln!(out, "L_NCB_CLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r8, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_NCB_EXIT;");

    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd10, %rd12;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f2, [%rd13];"); // g = gates[i, c]
    let _ = writeln!(out, "    mul.f32 %f3, %f0, %f2;"); // ag = alpha * g

    // Base pointers for cap_out[i, c, 0] and d_cap_out[i, c, 0]
    let _ = writeln!(out, "    mad.lo.u32 %r9, %r6, %r1, %r8;"); // i * K + c
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r9, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd12, %rd12, 2;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd12;"); // &cap_out[i, c, 0]
    let _ = writeln!(out, "    add.u64 %rd14, %rd4, %rd12;"); // &d_cap_out[i, c, 0]

    let _ = writeln!(out, "    mov.f32 %f4, {zero};"); // dot(dy, cap_out)
    let _ = writeln!(out, "    mov.u32 %r7, %r5;");
    let _ = writeln!(out, "L_NCB_DLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r7, %r2;");
    let _ = writeln!(out, "    @%p2 bra L_NCB_DRED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd7, %rd15;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f5, [%rd6];"); // dy[i, d]
    let _ = writeln!(out, "    add.u64 %rd6, %rd13, %rd15;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f6, [%rd6];"); // cap_out[i, c, d]
    let _ = writeln!(out, "    fma.rn.f32 %f4, %f5, %f6, %f4;");
    let _ = writeln!(out, "    mul.f32 %f7, %f3, %f5;"); // alpha * g * dy
    let _ = writeln!(out, "    add.u64 %rd6, %rd14, %rd15;");
    let _ = writeln!(out, "    st.global.f32 [%rd6], %f7;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 32;");
    let _ = writeln!(out, "    bra L_NCB_DLOOP;");

    let _ = writeln!(out, "L_NCB_DRED:");
    for off in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f8, %f4, {off}, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f4, %f4, %f8;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r5, 0;");
    let _ = writeln!(out, "    @!%p3 bra L_NCB_NEXT;");
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f0;"); // alpha * dot
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd11, %rd15;");
    let _ = writeln!(out, "    st.global.f32 [%rd15], %f4;");

    let _ = writeln!(out, "L_NCB_NEXT:");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    bra L_NCB_CLOOP;");

    let _ = writeln!(out, "L_NCB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
