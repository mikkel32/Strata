//! Milestone 47 — `Strata-BasisMoE` (`< 1.1` Effective bpw) Fused GPU Kernels
//!
//! Decomposes routed MoE expert weights as:
//!   `W_e = W_base + U_e @ V_e^T + gamma_{s,e} * S_{1:8, e}`
//! where:
//! - `W_base [N, K]` is ONE shared base matrix across all `E` experts (`16 / E` bpw).
//! - `U_e [E, N, R]` and `V_e [E, K, R]` are low-rank expert adapters (`2*16*R/N` bpw).
//! - `S_{1:8, e} [E, N, K / 64]` (`u32`) is **1:8 structured-sparse ternary** (`0.50` bpw):
//!   each `u32` stores 8 nibbles = 64 weights (`pos = nibble & 7`, `sign = (nibble & 8) ? -1 : +1`),
//!   yielding `<= 1.00` bpw at `E=64, N=K=2048, R=16` and `0.8125` bpw at `E=256`!
//!
//! Kernels (0 stack / 0 spills across `sm_75..sm_100a`):
//! 1. `strata_rt_basis_moe_proj_v`: `z[t, r] = sum_k x[t, k] * V[e_t, k, r]`
//! 2. `strata_rt_basis_moe_fwd_fused`: Single-pass fused `y[t, n] = x@W_base + z@U_e + gamma_s * x@S_e`
//! 3. `strata_rt_basis_moe_bwd_sparse`: Exact sparse backward `dX_s[t, k]` + `dgamma_s[e]`!

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M47 `Strata-BasisMoE` kernels.
pub fn emit_basis_moe_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_basis_moe_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M47 `Strata-BasisMoE` kernels into the vision/runtime module.
pub(crate) fn emit_basis_moe_kernels(target: PtxTarget, out: &mut String) {
    emit_basis_moe_proj_v(target, out);
    out.push('\n');
    emit_basis_moe_fwd_fused(target, out);
    out.push('\n');
    emit_basis_moe_bwd_sparse(target, out);
}

/// Step 1: Project routed tokens through expert low-rank `V_e`:
/// `z[t, r] = sum_{k=0}^{K-1} x[t, k] * V[expert_ids[t], k, r]`.
/// Grid: `(R, T, 1)`, Block: `(32, 1, 1)` (1 warp per `(t, r)`).
fn emit_basis_moe_proj_v(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M47 BasisMoE Low-Rank V Projection (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_basis_moe_proj_v(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_expert_ids,");
    let _ = writeln!(out, "    .param .u64 p_z_out,");
    let _ = writeln!(out, "    .param .u32 p_t,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_r");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<9>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_expert_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_z_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_t];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_r];");

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;"); // r
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.y;"); // t
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r2;");
    let _ = writeln!(out, "    @%p0 bra L_BMPV_EXIT;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_BMPV_EXIT;");

    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd2, %rd4;");
    let _ = writeln!(out, "    ld.global.u32 %r6, [%rd4];"); // e = expert_ids[t]
    let _ = writeln!(out, "    mul.lo.u32 %r7, %r4, %r1;"); // t * K
    let _ = writeln!(out, "    mul.lo.u32 %r8, %r6, %r1;");
    let _ = writeln!(out, "    mul.lo.u32 %r8, %r8, %r2;"); // e * K * R
    let _ = writeln!(out, "    add.u32 %r8, %r8, %r3;"); // e*K*R + r
    let _ = writeln!(out, "    mov.u32 %r9, %r5;"); // k = lane
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");

    let _ = writeln!(out, "L_BMPV_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r9, %r1;");
    let _ = writeln!(out, "    @!%p0 bra L_BMPV_RED;");
    let _ = writeln!(out, "    add.u32 %r10, %r7, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd5];"); // x[t, k]
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r9, %r2, %r8;"); // e*K*R + k*R + r
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd6];"); // V[e, k, r]
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, %f2, %f0;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 32;");
    let _ = writeln!(out, "    bra L_BMPV_LOOP;");

    let _ = writeln!(out, "L_BMPV_RED:");
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f3, %f0, {mask}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f3;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r5, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_BMPV_EXIT;");
    let _ = writeln!(out, "    mad.lo.u32 %r12, %r4, %r2, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f0;");
    let _ = writeln!(out, "L_BMPV_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Step 2: Single-pass fused BasisMoE forward (`K % 64 == 0`):
/// `y[t, n] = dot(x[t], W_base[n]) + dot(z[t], U[e_t, n]) + gamma_s[e_t] * dot(x[t], S_1to8[e_t, n])`.
///
/// Each warp computes one output `(t, n)` (`4` warps/CTA = `4` output rows per CTA).
/// Grid: `(ceil(N / 4), T, 1)`, Block: `(128, 1, 1)`.
fn emit_basis_moe_fwd_fused(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M47 BasisMoE Single-Pass Fused Fwd (W_base + U*z + gamma_s*S_1to8, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_basis_moe_fwd_fused(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_z,");
    let _ = writeln!(out, "    .param .u64 p_w_base,");
    let _ = writeln!(out, "    .param .u64 p_u,");
    let _ = writeln!(out, "    .param .u64 p_s_packed,");
    let _ = writeln!(out, "    .param .u64 p_gamma_s,");
    let _ = writeln!(out, "    .param .u64 p_expert_ids,");
    let _ = writeln!(out, "    .param .u64 p_y_out,");
    let _ = writeln!(out, "    .param .u32 p_t,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_r");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<26>;");
    let _ = writeln!(out, "    .reg .u64 %rd<14>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_z];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_w_base];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_u];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_s_packed];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_gamma_s];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_expert_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_y_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_t];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_r];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;"); // t
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r7, %r6, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r8, %r6, 31;"); // lane 0..31
    let _ = writeln!(out, "    shl.b32 %r9, %r4, 2;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r7;"); // n
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r9, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_BMF_EXIT;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_BMF_EXIT;");

    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd6, %rd8;");
    let _ = writeln!(out, "    ld.global.u32 %r10, [%rd8];"); // e = expert_ids[t]
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd5, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f8, [%rd8];"); // gamma_s[e]

    // 1. Dense base term: acc_base = sum_k x[t, k] * W_base[n, k]
    let _ = writeln!(out, "    mul.lo.u32 %r11, %r5, %r2;"); // t * K
    let _ = writeln!(out, "    mul.lo.u32 %r12, %r9, %r2;"); // n * K
    let _ = writeln!(out, "    mov.u32 %r13, %r8;"); // k = lane
    let _ = writeln!(out, "    mov.f32 %f0, {zero};"); // acc_base
    let _ = writeln!(out, "L_BMF_BASE:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r13, %r2;");
    let _ = writeln!(out, "    @!%p0 bra L_BMF_SPARSE;");
    let _ = writeln!(out, "    add.u32 %r14, %r11, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd0, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd9];");
    let _ = writeln!(out, "    add.u32 %r15, %r12, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r15, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd2, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd10];");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, %f2, %f0;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 32;");
    let _ = writeln!(out, "    bra L_BMF_BASE;");

    // 2. 1:8 sparse ternary term: S_packed[e, n, K/64] -> 1 u32 = 8 groups of 8 weights = 64 K!
    let _ = writeln!(out, "L_BMF_SPARSE:");
    let _ = writeln!(out, "    shr.u32 %r16, %r2, 6;"); // k_words = K / 64
    let _ = writeln!(out, "    mul.lo.u32 %r17, %r10, %r1;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r9;");
    let _ = writeln!(out, "    mul.lo.u32 %r17, %r17, %r16;"); // (e*N + n) * k_words
    let _ = writeln!(out, "    mov.u32 %r18, %r8;"); // w_idx = lane
    let _ = writeln!(out, "    mov.f32 %f3, {zero};"); // acc_sparse
    let _ = writeln!(out, "L_BMF_SLOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r18, %r16;");
    let _ = writeln!(out, "    @!%p0 bra L_BMF_LR;");
    let _ = writeln!(out, "    add.u32 %r19, %r17, %r18;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r19, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd4, %rd9;");
    let _ = writeln!(out, "    ld.global.u32 %r20, [%rd9];"); // 8 nibbles = 64 weights
    let _ = writeln!(out, "    shl.b32 %r21, %r18, 6;"); // k_base = w_idx * 64
    for g in 0_u32..8 {
        if g == 0 {
            let _ = writeln!(out, "    and.b32 %r22, %r20, 15;");
        } else {
            let _ = writeln!(out, "    shr.u32 %r22, %r20, {};", g * 4);
            let _ = writeln!(out, "    and.b32 %r22, %r22, 15;");
        }
        let _ = writeln!(out, "    and.b32 %r23, %r22, 7;"); // pos 0..7
        let _ = writeln!(out, "    add.u32 %r24, %r21, {};", g * 8);
        let _ = writeln!(out, "    add.u32 %r24, %r24, %r23;"); // k = k_base + g*8 + pos
        let _ = writeln!(out, "    add.u32 %r24, %r11, %r24;");
        let _ = writeln!(out, "    mul.wide.u32 %rd10, %r24, 4;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd0, %rd10;");
        let _ = writeln!(out, "    ld.global.f32 %f4, [%rd10];"); // x[t, k]
        let _ = writeln!(out, "    and.b32 %r25, %r22, 8;");
        let _ = writeln!(out, "    setp.ne.u32 %p1, %r25, 0;");
        let _ = writeln!(out, "    neg.f32 %f5, %f4;");
        let _ = writeln!(out, "    selp.f32 %f4, %f5, %f4, %p1;");
        let _ = writeln!(out, "    add.f32 %f3, %f3, %f4;");
    }
    let _ = writeln!(out, "    add.u32 %r18, %r18, 32;");
    let _ = writeln!(out, "    bra L_BMF_SLOOP;");

    // 3. Low-rank term: acc_lr = sum_r z[t, r] * U[e, n, r]
    let _ = writeln!(out, "L_BMF_LR:");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f3, %f8, %f0;"); // acc += gamma_s * acc_sparse
    let _ = writeln!(out, "    mul.lo.u32 %r14, %r5, %r3;"); // t * R
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r10, %r1;");
    let _ = writeln!(out, "    add.u32 %r15, %r15, %r9;");
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r15, %r3;"); // (e*N + n) * R
    let _ = writeln!(out, "    mov.u32 %r13, %r8;"); // r = lane
    let _ = writeln!(out, "L_BMF_RLOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r13, %r3;");
    let _ = writeln!(out, "    @!%p0 bra L_BMF_RED;");
    let _ = writeln!(out, "    add.u32 %r19, %r14, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r19, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd1, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd9];"); // z[t, r]
    let _ = writeln!(out, "    add.u32 %r19, %r15, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r19, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd3, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd10];"); // U[e, n, r]
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, %f2, %f0;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 32;");
    let _ = writeln!(out, "    bra L_BMF_RLOOP;");

    // Warp reduction -> y[t, n]
    let _ = writeln!(out, "L_BMF_RED:");
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f6, %f0, {mask}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f6;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r8, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_BMF_EXIT;");
    let _ = writeln!(out, "    mad.lo.u32 %r19, %r5, %r1, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r19, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd7, %rd11;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f0;");
    let _ = writeln!(out, "L_BMF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Step 3: Exact sparse 1:8 backward contribution:
/// - `dX_s[t, k] += sum_n dy[t, n] * gamma_s[e_t] * S_1to8[e_t, n, k]` (accumulated via `red.global.add.f32`)
/// - `dgamma_s[e_t] += sum_n dy[t, n] * dot(x[t], S_1to8[e_t, n])`
///
/// Caller zeroes `dX_s` (or pre-fills with dense `dX`) and `dgamma_s` prior to launch.
/// Grid: `(ceil(N / 4), T, 1)`, Block: `(128, 1, 1)` (1 warp per `(t, n)`).
fn emit_basis_moe_bwd_sparse(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M47 BasisMoE Exact 1:8 Sparse Backward (dX_s + dgamma_s, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_basis_moe_bwd_sparse(");
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_s_packed,");
    let _ = writeln!(out, "    .param .u64 p_gamma_s,");
    let _ = writeln!(out, "    .param .u64 p_expert_ids,");
    let _ = writeln!(out, "    .param .u64 p_dx_inout,");
    let _ = writeln!(out, "    .param .u64 p_dgamma_inout,");
    let _ = writeln!(out, "    .param .u32 p_t,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_k");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<24>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_s_packed];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_gamma_s];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_expert_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_dx_inout];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dgamma_inout];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_t];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_k];");

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.y;"); // t
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 5;");
    let _ = writeln!(out, "    and.b32 %r7, %r5, 31;");
    let _ = writeln!(out, "    shl.b32 %r8, %r3, 2;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, %r6;"); // n
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_BMBS_EXIT;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_BMBS_EXIT;");

    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd4, %rd7;");
    let _ = writeln!(out, "    ld.global.u32 %r9, [%rd7];"); // e
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd7];"); // gamma_s[e]
    let _ = writeln!(out, "    mad.lo.u32 %r10, %r4, %r1, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd7];"); // dy[t, n]
    let _ = writeln!(out, "    mul.f32 %f3, %f2, %f1;"); // dy * gamma_s
    let _ = writeln!(out, "    neg.f32 %f4, %f3;"); // -(dy * gamma_s)

    let _ = writeln!(out, "    mul.lo.u32 %r11, %r4, %r2;"); // t * K
    let _ = writeln!(out, "    shr.u32 %r12, %r2, 6;"); // k_words
    let _ = writeln!(out, "    mul.lo.u32 %r13, %r9, %r1;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, %r8;");
    let _ = writeln!(out, "    mul.lo.u32 %r13, %r13, %r12;"); // (e*N + n) * k_words
    let _ = writeln!(out, "    mov.u32 %r14, %r7;"); // w_idx = lane
    let _ = writeln!(out, "    mov.f32 %f0, {zero};"); // dot(x, S) for dgamma_s

    let _ = writeln!(out, "L_BMBS_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r14, %r12;");
    let _ = writeln!(out, "    @!%p0 bra L_BMBS_RED;");
    let _ = writeln!(out, "    add.u32 %r15, %r13, %r14;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r15, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd8;");
    let _ = writeln!(out, "    ld.global.u32 %r16, [%rd8];");
    let _ = writeln!(out, "    shl.b32 %r17, %r14, 6;");
    for g in 0_u32..8 {
        if g == 0 {
            let _ = writeln!(out, "    and.b32 %r18, %r16, 15;");
        } else {
            let _ = writeln!(out, "    shr.u32 %r18, %r16, {};", g * 4);
            let _ = writeln!(out, "    and.b32 %r18, %r18, 15;");
        }
        let _ = writeln!(out, "    and.b32 %r19, %r18, 7;");
        let _ = writeln!(out, "    add.u32 %r20, %r17, {};", g * 8);
        let _ = writeln!(out, "    add.u32 %r20, %r20, %r19;");
        let _ = writeln!(out, "    add.u32 %r20, %r11, %r20;"); // t*K + k
        let _ = writeln!(out, "    mul.wide.u32 %rd9, %r20, 4;");
        let _ = writeln!(out, "    and.b32 %r21, %r18, 8;");
        let _ = writeln!(out, "    setp.ne.u32 %p1, %r21, 0;");
        // dX[t, k] += sign * dy * gamma_s
        let _ = writeln!(out, "    selp.f32 %f5, %f4, %f3, %p1;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd5, %rd9;");
        let _ = writeln!(out, "    red.global.add.f32 [%rd10], %f5;");
        // dgamma_s acc: sign * x[t, k]
        let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd9;");
        let _ = writeln!(out, "    ld.global.f32 %f6, [%rd10];");
        let _ = writeln!(out, "    neg.f32 %f7, %f6;");
        let _ = writeln!(out, "    selp.f32 %f6, %f7, %f6, %p1;");
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f6;");
    }
    let _ = writeln!(out, "    add.u32 %r14, %r14, 32;");
    let _ = writeln!(out, "    bra L_BMBS_LOOP;");

    let _ = writeln!(out, "L_BMBS_RED:");
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f6, %f0, {mask}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f6;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r7, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_BMBS_EXIT;");
    let _ = writeln!(out, "    mul.f32 %f0, %f0, %f2;"); // dy[t, n] * dot(x[t], S[e, n])
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd11;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd11], %f0;");
    let _ = writeln!(out, "L_BMBS_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
