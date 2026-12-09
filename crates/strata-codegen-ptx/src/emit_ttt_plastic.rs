//! Milestone 86 — Generalized Meta-Invented Plasticity SRAM PTX Forward (`30.5 KiB`) & Exact
//! Second-Order Bilevel Backward (`46.5 KiB`) (`#![forbid(unsafe_code)]`, `0` spills across
//! `sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a`).
//!
//! Executes ANY canonicalized plasticity equation from `strata_invent::ttt_space` in-SRAM:
//!   1. **Nonlinear Error Shaping (`err_clip_c`):** `d2 = (tanh(c * e) / c) / B_c` (`c = 0` -> MSE),
//!      with exact 2nd-order backward Jacobian `sech^2(c * e) = 1 - tanh^2(c * e)`.
//!   2. **Surprise-Modulated LR (`surp_gamma`, `surp_beta`):**
//!      `eta_eff = eta_c * (1 + gamma * (tanh(beta * sqrt(mean(e^2) + 1e-6)) - 0.5))`,
//!      with exact backward surprise feedback `surp_grad_coeff * e[t, i]`.
//!   3. **Momentum-Coupled Spectral Preconditioning (`spec_rho`):**
//!      `U = (1 - rho) * M' + rho * NS_2(M')`, with zero-extra-SRAM exact backward.
//!   4. **Dual Fast/Slow Synaptic Consolidation (`anchor_kappa`):**
//!      `W_new = lam_c * W + kappa * (1 - lam_c) * W_0 - eta_eff * U`, reading slow prior `W_0`
//!      from L1-cached `p_state_in` and accumulating exact `dW0_anchor` without atomics.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::emit_ttt_bwd::{
    OFF_BD1, OFF_BD2, OFF_BDH, OFF_BHV, OFF_BKT, OFF_BZ1, OFF_D1, OFF_D2, OFF_DH, OFF_H, OFF_K,
    OFF_RED, OFF_TMPV, OFF_V, OFF_Z1, emit_muon_ns2_bwd_inplace, emit_muon_ns2_fwd_only,
    emit_sram_act_bwd1, emit_sram_act_fwd, emit_sram_matvec_t_32, emit_sram_outer_acc_32,
};
use crate::emit_ttt_sram::{emit_sigmoid, emit_sram_matvec_32, emit_warp_sum};
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

// Extra slots at the tail of `s_vec[640]` (bytes 2,304..2,448 <= 2,560 B).
const OFF_ERR: u32 = 2304; // 32 floats = 128 B (raw residual e = k + W2@h - v)
const OFF_E2SUM: u32 = 2432; // chunk sum of ||e_t||^2
const OFF_SFAC: u32 = 2436; // chunk surprise scale factor g_surp
const OFF_SGRAD: u32 = 2440; // surprise backward scalar coeff
const OFF_ETARAW: u32 = 2444; // chunk raw eta_c

/// Emit standalone verified PTX for M86 generalized plasticity Fwd + Bwd kernels.
pub fn emit_ttt_plastic_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_ttt_plastic_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append M86 generalized plasticity Fwd + Bwd kernels to the shared runtime PTX module.
pub(crate) fn emit_ttt_plastic_kernels(target: PtxTarget, out: &mut String) {
    emit_ttt_plastic_fwd_d32(target, out);
    out.push('\n');
    emit_ttt_plastic_bwd_d32(target, out);
}

/// Emit `dst = tanh(x) = 2 * sig(2 * x) - 1` (safe across all 6 SM targets, clamped `[-10, 10]`).
/// Clobbers `t0`.
fn emit_tanh(dst: &str, x: &str, t0: &str, out: &mut String) {
    let one_hex = ptx_f32_hex(1.0);
    let two_hex = ptx_f32_hex(2.0);
    let _ = writeln!(out, "\tmul.f32 {t0}, {x}, {two_hex};");
    emit_sigmoid(dst, t0, t0, out);
    let _ = writeln!(
        out,
        "\tfma.rn.f32 {dst}, {dst}, {two_hex}, {};",
        ptx_f32_hex(-1.0)
    );
    let _ = one_hex;
}

/// Emit error shaping + chunk surprise accumulation from `s_err` -> `s_d2` and `s_e2sum`.
/// Clobbers `%r12, %r13`, `%f0..%f5`, `%p4, %p5`.
fn emit_err_shape_and_accum(out: &mut String, tag: &str) {
    let eps_clip = ptx_f32_hex(1e-6);
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_ES_{tag}_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r12;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{OFF_ERR}];"); // e[tid]
    // Warp 0 exact sum of e^2 across all 32 dims -> lane 0 adds to s_e2sum!
    let _ = writeln!(out, "\tmul.f32 %f1, %f0, %f0;");
    emit_warp_sum("%f1", "%f2", out);
    let _ = writeln!(out, "\t@!%p0 bra L_ES_{tag}_CLIP;");
    let _ = writeln!(out, "\tld.shared.f32 %f2, [%r31+{OFF_E2SUM}];");
    let _ = writeln!(out, "\tadd.f32 %f2, %f2, %f1;");
    let _ = writeln!(out, "\tst.shared.f32 [%r31+{OFF_E2SUM}], %f2;");
    let _ = writeln!(out, "L_ES_{tag}_CLIP:");
    let _ = writeln!(out, "\tld.param.f32 %f3, [p_err_clip_c];");
    let _ = writeln!(out, "\tsetp.gt.f32 %p5, %f3, {eps_clip};");
    let _ = writeln!(out, "\t@!%p5 bra L_ES_{tag}_RAW;");
    let _ = writeln!(out, "\tmul.f32 %f4, %f3, %f0;"); // c * e
    emit_tanh("%f5", "%f4", "%f2", out); // tanh(c * e)
    let _ = writeln!(out, "\tdiv.rn.f32 %f0, %f5, %f3;"); // tanh(c*e) / c
    let _ = writeln!(out, "L_ES_{tag}_RAW:");
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f18;"); // * inv_bc
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_D2}], %f0;");
    let _ = writeln!(out, "L_ES_{tag}_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");
}

/// Compute chunk `surp_fac -> s_sfac`, `surp_grad_base -> s_sgrad`, and update `%f16 = eta_raw * surp_fac`.
/// Assumes `%f16 = eta_raw` (already multiplied by `inv_bc`), `s_e2sum` holds sum of `||e_t||^2`.
fn emit_surprise_mod(out: &mut String, tag: &str) {
    let inv32 = ptx_f32_hex(1.0 / 32.0);
    let eps = ptx_f32_hex(1e-6);
    let half = ptx_f32_hex(0.5);
    let one = ptx_f32_hex(1.0);
    let _ = writeln!(out, "\tst.shared.f32 [%r31+{OFF_ETARAW}], %f16;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r31+{OFF_E2SUM}];");
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f18;"); // sum_e2 / B_c
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, {inv32};"); // s_c = mean(e^2)
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, {eps};");
    let _ = writeln!(out, "\tsqrt.rn.f32 %f1, %f0;"); // rms_e = sqrt(s_c + 1e-6)
    let _ = writeln!(out, "\tld.param.f32 %f2, [p_surp_gamma];");
    let _ = writeln!(out, "\tld.param.f32 %f3, [p_surp_beta];");
    let _ = writeln!(out, "\tmul.f32 %f4, %f3, %f1;"); // beta * rms_e
    emit_tanh("%f5", "%f4", "%f6", out); // th = tanh(beta * rms_e)
    let _ = writeln!(out, "\tsub.f32 %f6, %f5, {half};");
    let _ = writeln!(out, "\tfma.rn.f32 %f6, %f2, %f6, {one};"); // surp_fac = 1 + gamma*(th - 0.5)
    let _ = writeln!(out, "\tst.shared.f32 [%r31+{OFF_SFAC}], %f6;");
    // surp_grad_base = eta_raw * gamma * beta * (1 - th^2) * inv_bc * (1/32) / rms_e
    let _ = writeln!(out, "\tmul.f32 %f7, %f5, %f5;");
    let _ = writeln!(out, "\tsub.f32 %f7, {one}, %f7;"); // 1 - th^2
    let _ = writeln!(out, "\tmul.f32 %f7, %f7, %f2;"); // * gamma
    let _ = writeln!(out, "\tmul.f32 %f7, %f7, %f3;"); // * beta
    let _ = writeln!(out, "\tmul.f32 %f7, %f7, %f16;"); // * eta_raw
    let _ = writeln!(out, "\tmul.f32 %f7, %f7, %f18;"); // * inv_bc
    let _ = writeln!(out, "\tmul.f32 %f7, %f7, {inv32};"); // / 32
    let _ = writeln!(out, "\tdiv.rn.f32 %f7, %f7, %f1;"); // / rms_e
    let _ = writeln!(out, "\tst.shared.f32 [%r31+{OFF_SGRAD}], %f7;");
    let _ = writeln!(out, "\tmul.f32 %f16, %f16, %f6;"); // eta_eff = eta_raw * surp_fac!
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = tag;
}

/// Emit generalized plasticity forward kernel (`30.5 KiB` SRAM, `0` spills across `sm_75..sm_100a`).
fn emit_ttt_plastic_fwd_d32(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let eps_tiny = ptx_f32_hex(1e-6);

    let _ = writeln!(
        out,
        "// Strata M86 Generalized Invented-Plasticity 30.5 KiB SRAM Forward (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_ttt_plastic_fwd_d32(");
    let _ = writeln!(out, "\t.param .u64 p_q,");
    let _ = writeln!(out, "\t.param .u64 p_k,");
    let _ = writeln!(out, "\t.param .u64 p_v,");
    let _ = writeln!(out, "\t.param .u64 p_eta,");
    let _ = writeln!(out, "\t.param .u64 p_lambda,");
    let _ = writeln!(out, "\t.param .u64 p_state_in,");
    let _ = writeln!(out, "\t.param .u64 p_out,");
    let _ = writeln!(out, "\t.param .u64 p_state_out,");
    let _ = writeln!(out, "\t.param .u64 p_ckpt,");
    let _ = writeln!(out, "\t.param .u32 p_bh,");
    let _ = writeln!(out, "\t.param .u32 p_seq_len,");
    let _ = writeln!(out, "\t.param .u32 p_b_ttt,");
    let _ = writeln!(out, "\t.param .u32 p_act_mode,");
    let _ = writeln!(out, "\t.param .u32 p_ckpt_stride,");
    let _ = writeln!(out, "\t.param .f32 p_mu,");
    let _ = writeln!(out, "\t.param .f32 p_err_clip_c,");
    let _ = writeln!(out, "\t.param .f32 p_surp_gamma,");
    let _ = writeln!(out, "\t.param .f32 p_surp_beta,");
    let _ = writeln!(out, "\t.param .f32 p_spec_rho,");
    let _ = writeln!(out, "\t.param .f32 p_anchor_kappa");
    let _ = writeln!(out, ") .maxntid 128, 1, 1 {{");

    // 7 * 4096 + 2560 = 31,232 B (30.5 KiB <= 32 KiB -> 2 CTAs/SM on sm_75!)
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_w1[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_w2[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_m1[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_m2[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_g1[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_g2[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_nsb[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_vec[640];");

    let _ = writeln!(out, "\t.reg .pred %p<8>;");
    let _ = writeln!(out, "\t.reg .u32 %r<36>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<10>;");
    let _ = writeln!(out, "\t.reg .f32 %f<24>;");

    let _ = writeln!(out, "\tld.param.u32 %r0, [p_bh];");
    let _ = writeln!(out, "\tmov.u32 %r9, %ctaid.x;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r9, %r0;");
    let _ = writeln!(out, "\t@%p0 bra L_PF_EXIT;");

    let _ = writeln!(out, "\tld.param.u32 %r1, [p_seq_len];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_b_ttt];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_act_mode];");
    let _ = writeln!(out, "\tld.param.f32 %f15, [p_mu];");

    let _ = writeln!(out, "\tmov.u32 %r10, %tid.x;");
    let _ = writeln!(out, "\tand.b32 %r5, %r10, 31;");
    let _ = writeln!(out, "\tshr.u32 %r6, %r10, 5;");
    let _ = writeln!(out, "\tsetp.eq.u32 %p0, %r5, 0;");
    let _ = writeln!(out, "\tsetp.eq.u32 %p1, %r3, 1;"); // is_swiglu
    let _ = writeln!(out, "\tld.param.f32 %f0, [p_spec_rho];");
    let _ = writeln!(out, "\tsetp.gt.f32 %p2, %f0, {eps_tiny};"); // use_spectral
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_ckpt];");
    let _ = writeln!(out, "\tsetp.ne.u64 %p3, %rd2, 0;"); // save_ckpt

    let _ = writeln!(out, "\tshl.b32 %r7, %r6, 8;");
    let _ = writeln!(out, "\tadd.u32 %r7, %r7, %r5;");
    let _ = writeln!(out, "\tshl.b32 %r7, %r7, 2;");
    let _ = writeln!(out, "\tshl.b32 %r8, %r6, 5;");

    // SRAM pointers: %r20..%r26 = matrices, %r31 = s_vec, %r32 = s_red
    let _ = writeln!(out, "\tmov.u32 %r20, s_w1;");
    let _ = writeln!(out, "\tmov.u32 %r21, s_w2;");
    let _ = writeln!(out, "\tmov.u32 %r22, s_m1;");
    let _ = writeln!(out, "\tmov.u32 %r23, s_m2;");
    let _ = writeln!(out, "\tmov.u32 %r24, s_g1;");
    let _ = writeln!(out, "\tmov.u32 %r25, s_g2;");
    let _ = writeln!(out, "\tmov.u32 %r26, s_nsb;");
    let _ = writeln!(out, "\tmov.u32 %r31, s_vec;");
    let _ = writeln!(out, "\tadd.u32 %r32, %r31, {OFF_RED};");

    // Global offsets: %rd0 = bh*T*128, %rd1 = bh*T*4, %rd2 = ckpt[bh, 0], %rd3 = state_in[bh]
    let _ = writeln!(out, "\tmul.wide.u32 %rd1, %r9, %r1;");
    let _ = writeln!(out, "\tshl.b64 %rd0, %rd1, 7;");
    let _ = writeln!(out, "\tshl.b64 %rd1, %rd1, 2;");
    let _ = writeln!(out, "\tadd.u32 %r4, %r1, %r2;");
    let _ = writeln!(out, "\tsub.u32 %r4, %r4, 1;");
    let _ = writeln!(out, "\tdiv.u32 %r4, %r4, %r2;"); // n_chunks
    let _ = writeln!(out, "\tld.param.u32 %r12, [p_ckpt_stride];");
    let _ = writeln!(out, "\tmax.u32 %r12, %r12, 1;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r4, %r12;");
    let _ = writeln!(out, "\tsub.u32 %r13, %r13, 1;");
    let _ = writeln!(out, "\tdiv.u32 %r13, %r13, %r12;"); // n_ckpts
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r9, %r13;");
    let _ = writeln!(out, "\tshl.b64 %rd4, %rd4, 14;");
    let _ = writeln!(out, "\tadd.u64 %rd2, %rd2, %rd4;");
    let _ = writeln!(out, "\tld.param.u64 %rd3, [p_state_in];");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r9, 16384;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd3, %rd4;");

    // Load initial fast state (W1, W2, M1, M2) from state_in[bh]
    let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd3, %rd4;");
    for (idx, r_dst) in [(0u32, "%r20"), (1, "%r21"), (2, "%r22"), (3, "%r23")] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_dst}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd4+{}];", goff + off);
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // Chunk loop: %r17 = c, %r16 = t0, %r19 = t1
    let _ = writeln!(out, "\tmov.u32 %r17, 0;");
    let _ = writeln!(out, "\tmov.u32 %r16, 0;");
    let _ = writeln!(out, "L_PF_CHUNK:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r16, %r1;");
    let _ = writeln!(out, "\t@%p4 bra L_PF_FINAL;");
    let _ = writeln!(out, "\tadd.u32 %r19, %r16, %r2;");
    let _ = writeln!(out, "\tmin.u32 %r19, %r19, %r1;");
    let _ = writeln!(out, "\tsub.u32 %r11, %r19, %r16;");
    let _ = writeln!(out, "\tcvt.rn.f32.u32 %f18, %r11;");
    let _ = writeln!(out, "\trcp.rn.f32 %f18, %f18;");

    // Optional strided checkpoint save
    let _ = writeln!(out, "\t@!%p3 bra L_PF_ZGRAD;");
    let _ = writeln!(out, "\tld.param.u32 %r12, [p_ckpt_stride];");
    let _ = writeln!(out, "\tmax.u32 %r12, %r12, 1;");
    let _ = writeln!(out, "\trem.u32 %r13, %r17, %r12;");
    let _ = writeln!(out, "\tsetp.ne.u32 %p4, %r13, 0;");
    let _ = writeln!(out, "\t@%p4 bra L_PF_ZGRAD;");
    let _ = writeln!(out, "\tdiv.u32 %r13, %r17, %r12;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r13, 16384;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd2, %rd4;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd5, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd5;");
    for (idx, r_src) in [(0u32, "%r20"), (1, "%r21"), (2, "%r22"), (3, "%r23")] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_src}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tst.global.f32 [%rd4+{}], %f0;", goff + off);
        }
    }

    let _ = writeln!(out, "L_PF_ZGRAD:");
    for r_g in ["%r24", "%r25"] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_g}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], {zero_hex};");
        }
    }
    let _ = writeln!(out, "\tmov.f32 %f16, {zero_hex};");
    let _ = writeln!(out, "\tmov.f32 %f17, {zero_hex};");
    let _ = writeln!(out, "\tsetp.eq.u32 %p4, %r10, 0;");
    let _ = writeln!(out, "\t@%p4 st.shared.f32 [%r31+{OFF_E2SUM}], {zero_hex};");
    let _ = writeln!(out, "\tbar.sync 0;");

    // Inner chunk loop t = t0..t1-1
    let _ = writeln!(out, "\tmov.u32 %r18, %r16;");
    let _ = writeln!(out, "L_PF_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r18, %r19;");
    let _ = writeln!(out, "\t@%p4 bra L_PF_OPT;");

    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r18, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd1;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_eta];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tadd.f32 %f16, %f16, %f0;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_lambda];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tadd.f32 %f17, %f17, %f0;");

    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_PF_KV_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r18, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd0;");
    let _ = writeln!(out, "\tshl.b32 %r13, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r13;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_k];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_K}], %f0;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_v];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_V}], %f0;");
    let _ = writeln!(out, "L_PF_KV_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_Z1};");
    emit_sram_matvec_32(out, "%r20", "%r31", "%r33", None, None, None, "pfz1");
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_sram_act_fwd(out, "pf");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_H};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_ERR};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_V};");
    emit_sram_matvec_32(
        out,
        "%r21",
        "%r33",
        "%r34",
        Some("%r31"),
        None,
        Some("%r35"),
        "pferr",
    );
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_err_shape_and_accum(out, "pf");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D2};");
    emit_sram_outer_acc_32(out, "%r25", "%r34", "%r33"); // G2 += d2 @ h^T
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_DH};");
    emit_sram_matvec_t_32(out, "%r21", "%r34", "%r35", None, "pfdh");
    emit_sram_act_bwd1(out, OFF_DH, OFF_D1, false, "pfd1");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D1};");
    emit_sram_outer_acc_32(out, "%r24", "%r34", "%r31"); // G1 += d1 @ k^T
    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "\tbra L_PF_T;");

    // Generalized Plasticity Update: Surprise LR + Momentum + Spectral Blend + Dual-Synapse Anchor!
    let _ = writeln!(out, "L_PF_OPT:");
    let _ = writeln!(out, "\tmul.f32 %f16, %f16, %f18;"); // eta_raw
    let _ = writeln!(out, "\tmul.f32 %f17, %f17, %f18;"); // lam_c
    emit_surprise_mod(out, "pf"); // %f16 is now eta_eff!

    // Momentum M = mu * M + G
    for (r_m, r_g) in [("%r22", "%r24"), ("%r23", "%r25")] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_m}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_g}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f15, %f0, %f1;");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // Precompute anc_c = kappa * (1 - lam_c) into %f21, -eta_eff into %f22
    let _ = writeln!(out, "\tld.param.f32 %f0, [p_anchor_kappa];");
    let _ = writeln!(out, "\tsub.f32 %f1, {one_hex}, %f17;");
    let _ = writeln!(out, "\tmul.f32 %f21, %f0, %f1;"); // anc_c = kappa * (1 - lam_c)
    let _ = writeln!(out, "\tneg.f32 %f22, %f16;"); // -eta_eff

    let _ = writeln!(out, "\t@%p2 bra L_PF_SPEC;");
    // Pure SGD-Mom (rho == 0): W = lam*W + anc_c*W_0 - eta_eff*M
    let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd3, %rd4;");
    for (idx, r_w, r_m) in [(0u32, "%r20", "%r22"), (1u32, "%r21", "%r23")] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_w}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_m}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tld.global.nc.f32 %f2, [%rd4+{}];", goff + off);
            let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f17;");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f21, %f2, %f0;");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f22, %f1, %f0;");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tbra L_PF_RD;");

    // Spectral Blend (rho > 0): U = (1 - rho)*M + rho*NS_2(M); W = lam*W + anc_c*W_0 - eta_eff*U
    let _ = writeln!(out, "L_PF_SPEC:");
    for (idx, r_w, r_m, tag) in [
        (0u32, "%r20", "%r22", "pfu1"),
        (1u32, "%r21", "%r23", "pfu2"),
    ] {
        let goff = idx * 4096;
        emit_muon_ns2_fwd_only(out, r_m, "%r25", "%r24", "%r26", tag);
        let _ = writeln!(out, "\tld.param.f32 %f10, [p_spec_rho];");
        let _ = writeln!(out, "\tsub.f32 %f11, {one_hex}, %f10;"); // 1 - rho
        let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r7;");
        let _ = writeln!(out, "\tadd.u64 %rd4, %rd3, %rd4;");
        let _ = writeln!(out, "\tadd.u32 %r12, {r_w}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_m}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r14, %r25, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];"); // W
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];"); // M
            let _ = writeln!(out, "\tld.shared.f32 %f2, [%r14+{off}];"); // NS_2(M)
            let _ = writeln!(out, "\tmul.f32 %f1, %f1, %f11;");
            let _ = writeln!(out, "\tfma.rn.f32 %f1, %f10, %f2, %f1;"); // U
            let _ = writeln!(out, "\tld.global.nc.f32 %f3, [%rd4+{}];", goff + off); // W_0
            let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f17;");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f21, %f3, %f0;");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f22, %f1, %f0;");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
        let _ = writeln!(out, "\tbar.sync 0;");
    }

    // Readout on updated (W1, W2)
    let _ = writeln!(out, "L_PF_RD:");
    let _ = writeln!(out, "\tmov.u32 %r18, %r16;");
    let _ = writeln!(out, "L_PF_RD_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r18, %r19;");
    let _ = writeln!(out, "\t@%p4 bra L_PF_NEXT;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_PF_Q_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r18, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd0;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_q];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tshl.b32 %r13, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r13;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_K}], %f0;");
    let _ = writeln!(out, "L_PF_Q_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_Z1};");
    emit_sram_matvec_32(out, "%r20", "%r31", "%r33", None, None, None, "pfrz");
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_sram_act_fwd(out, "pfr");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_H};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_TMPV};");
    emit_sram_matvec_32(
        out,
        "%r21",
        "%r33",
        "%r34",
        Some("%r31"),
        None,
        None,
        "pfry",
    );
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_PF_YO_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r18, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd0;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_out];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tshl.b32 %r13, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r13;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{OFF_TMPV}];");
    let _ = writeln!(out, "\tst.global.f32 [%rd5], %f0;");
    let _ = writeln!(out, "L_PF_YO_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "\tbra L_PF_RD_T;");

    let _ = writeln!(out, "L_PF_NEXT:");
    let _ = writeln!(out, "\tadd.u32 %r17, %r17, 1;");
    let _ = writeln!(out, "\tmov.u32 %r16, %r19;");
    let _ = writeln!(out, "\tbra L_PF_CHUNK;");

    // Write final state_out if non-zero
    let _ = writeln!(out, "L_PF_FINAL:");
    let _ = writeln!(out, "\tld.param.u64 %rd4, [p_state_out];");
    let _ = writeln!(out, "\tsetp.eq.u64 %p4, %rd4, 0;");
    let _ = writeln!(out, "\t@%p4 bra L_PF_EXIT;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd5, %r9, 16384;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd5;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd5, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd5;");
    for (idx, r_src) in [(0u32, "%r20"), (1, "%r21"), (2, "%r22"), (3, "%r23")] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_src}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tst.global.f32 [%rd4+{}], %f0;", goff + off);
        }
    }
    let _ = writeln!(out, "L_PF_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Emit generalized M86 exact second-order bilevel backward kernel (`46.5 KiB` SRAM, `0` spills
/// across `sm_75..sm_100a`, `torch.autograd.gradcheck` verified on ALL 6 inputs!).
fn emit_ttt_plastic_bwd_d32(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let two_hex = ptx_f32_hex(2.0);
    let eps_tiny = ptx_f32_hex(1e-6);

    let _ = writeln!(
        out,
        "// Strata M86 Generalized Invented-Plasticity 46.5 KiB SRAM Exact Bilevel Backward (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_ttt_plastic_bwd_d32(");
    let _ = writeln!(out, "\t.param .u64 p_q,");
    let _ = writeln!(out, "\t.param .u64 p_k,");
    let _ = writeln!(out, "\t.param .u64 p_v,");
    let _ = writeln!(out, "\t.param .u64 p_eta,");
    let _ = writeln!(out, "\t.param .u64 p_lambda,");
    let _ = writeln!(out, "\t.param .u64 p_state_in,");
    let _ = writeln!(out, "\t.param .u64 p_ckpt,");
    let _ = writeln!(out, "\t.param .u64 p_dout,");
    let _ = writeln!(out, "\t.param .u64 p_dstate_out,");
    let _ = writeln!(out, "\t.param .u64 p_dq,");
    let _ = writeln!(out, "\t.param .u64 p_dk,");
    let _ = writeln!(out, "\t.param .u64 p_dv,");
    let _ = writeln!(out, "\t.param .u64 p_deta,");
    let _ = writeln!(out, "\t.param .u64 p_dlambda,");
    let _ = writeln!(out, "\t.param .u64 p_dstate_in,");
    let _ = writeln!(out, "\t.param .u64 p_w_scratch,");
    let _ = writeln!(out, "\t.param .u32 p_bh,");
    let _ = writeln!(out, "\t.param .u32 p_seq_len,");
    let _ = writeln!(out, "\t.param .u32 p_b_ttt,");
    let _ = writeln!(out, "\t.param .u32 p_act_mode,");
    let _ = writeln!(out, "\t.param .u32 p_ckpt_stride,");
    let _ = writeln!(out, "\t.param .f32 p_mu,");
    let _ = writeln!(out, "\t.param .f32 p_err_clip_c,");
    let _ = writeln!(out, "\t.param .f32 p_surp_gamma,");
    let _ = writeln!(out, "\t.param .f32 p_surp_beta,");
    let _ = writeln!(out, "\t.param .f32 p_spec_rho,");
    let _ = writeln!(out, "\t.param .f32 p_anchor_kappa");
    let _ = writeln!(out, ") .maxntid 128, 1, 1 {{");

    let _ = writeln!(out, "\t.shared .align 16 .f32 s_bw1[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_bw2[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_bm1[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_bm2[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_w1[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_w2[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_m1[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_m2[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_u1[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_u2[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_tmp[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_vec[640];");

    let _ = writeln!(out, "\t.reg .pred %p<8>;");
    let _ = writeln!(out, "\t.reg .u32 %r<36>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<10>;");
    let _ = writeln!(out, "\t.reg .f32 %f<24>;");

    let _ = writeln!(out, "\tld.param.u32 %r0, [p_bh];");
    let _ = writeln!(out, "\tmov.u32 %r9, %ctaid.x;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r9, %r0;");
    let _ = writeln!(out, "\t@%p0 bra L_PB_EXIT;");

    let _ = writeln!(out, "\tld.param.u32 %r1, [p_seq_len];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_b_ttt];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_act_mode];");
    let _ = writeln!(out, "\tld.param.f32 %f15, [p_mu];");

    let _ = writeln!(out, "\tmov.u32 %r10, %tid.x;");
    let _ = writeln!(out, "\tand.b32 %r5, %r10, 31;");
    let _ = writeln!(out, "\tshr.u32 %r6, %r10, 5;");
    let _ = writeln!(out, "\tsetp.eq.u32 %p0, %r5, 0;");
    let _ = writeln!(out, "\tsetp.eq.u32 %p1, %r3, 1;"); // is_swiglu
    let _ = writeln!(out, "\tld.param.f32 %f0, [p_spec_rho];");
    let _ = writeln!(out, "\tsetp.gt.f32 %p2, %f0, {eps_tiny};"); // use_spectral

    let _ = writeln!(out, "\tshl.b32 %r7, %r6, 8;");
    let _ = writeln!(out, "\tadd.u32 %r7, %r7, %r5;");
    let _ = writeln!(out, "\tshl.b32 %r7, %r7, 2;");
    let _ = writeln!(out, "\tshl.b32 %r8, %r6, 5;");

    let _ = writeln!(out, "\tmov.u32 %r20, s_bw1;");
    let _ = writeln!(out, "\tmov.u32 %r21, s_bw2;");
    let _ = writeln!(out, "\tmov.u32 %r22, s_bm1;");
    let _ = writeln!(out, "\tmov.u32 %r23, s_bm2;");
    let _ = writeln!(out, "\tmov.u32 %r24, s_w1;");
    let _ = writeln!(out, "\tmov.u32 %r25, s_w2;");
    let _ = writeln!(out, "\tmov.u32 %r26, s_m1;");
    let _ = writeln!(out, "\tmov.u32 %r27, s_m2;");
    let _ = writeln!(out, "\tmov.u32 %r28, s_u1;");
    let _ = writeln!(out, "\tmov.u32 %r29, s_u2;");
    let _ = writeln!(out, "\tmov.u32 %r30, s_tmp;");
    let _ = writeln!(out, "\tmov.u32 %r31, s_vec;");
    let _ = writeln!(out, "\tadd.u32 %r32, %r31, {OFF_RED};");

    // %rd0 = bh*T*128, %rd1 = bh*T*4, %rd2 = ckpt[bh,0], %rd3 = w_scratch[bh], %rd8 = state_in[bh]
    let _ = writeln!(out, "\tmul.wide.u32 %rd1, %r9, %r1;");
    let _ = writeln!(out, "\tshl.b64 %rd0, %rd1, 7;");
    let _ = writeln!(out, "\tshl.b64 %rd1, %rd1, 2;");
    let _ = writeln!(out, "\tadd.u32 %r3, %r1, %r2;");
    let _ = writeln!(out, "\tsub.u32 %r3, %r3, 1;");
    let _ = writeln!(out, "\tdiv.u32 %r3, %r3, %r2;"); // n_chunks
    let _ = writeln!(out, "\tld.param.u32 %r12, [p_ckpt_stride];");
    let _ = writeln!(out, "\tmax.u32 %r12, %r12, 1;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r3, %r12;");
    let _ = writeln!(out, "\tsub.u32 %r13, %r13, 1;");
    let _ = writeln!(out, "\tdiv.u32 %r13, %r13, %r12;"); // n_ckpts
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_ckpt];");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r9, %r13;");
    let _ = writeln!(out, "\tshl.b64 %rd4, %rd4, 14;");
    let _ = writeln!(out, "\tadd.u64 %rd2, %rd2, %rd4;");
    let _ = writeln!(out, "\tld.param.u64 %rd3, [p_w_scratch];");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r9, 8192;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd3, %rd4;");
    let _ = writeln!(out, "\tld.param.u64 %rd8, [p_state_in];");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r9, 16384;");
    let _ = writeln!(out, "\tadd.u64 %rd8, %rd8, %rd4;");

    // Zero p_dstate_in[bh].(W1, W2) anchor accumulator if p_dstate_in != 0!
    let _ = writeln!(out, "\tld.param.u64 %rd9, [p_dstate_in];");
    let _ = writeln!(out, "\tsetp.ne.u64 %p3, %rd9, 0;");
    let _ = writeln!(out, "\t@!%p3 bra L_PB_ZDS_DN;");
    let _ = writeln!(out, "\tadd.u64 %rd9, %rd9, %rd4;"); // dstate_in[bh]
    let _ = writeln!(out, "\tcvt.u64.u32 %rd5, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd9, %rd5;");
    for idx in 0..2u32 {
        let goff = idx * 4096;
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tst.global.f32 [%rd5+{}], {zero_hex};", goff + off);
        }
    }
    let _ = writeln!(out, "L_PB_ZDS_DN:");

    // Initialize (bw1, bw2, bm1, bm2) from dstate_out (or 0)
    let _ = writeln!(out, "\tld.param.u64 %rd4, [p_dstate_out];");
    let _ = writeln!(out, "\tsetp.ne.u64 %p4, %rd4, 0;");
    let _ = writeln!(out, "\t@%p4 bra L_PB_LD_DS;");
    for r_dst in ["%r20", "%r21", "%r22", "%r23"] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_dst}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], {zero_hex};");
        }
    }
    let _ = writeln!(out, "\tbra L_PB_DS_DN;");
    let _ = writeln!(out, "L_PB_LD_DS:");
    let _ = writeln!(out, "\tmul.wide.u32 %rd5, %r9, 16384;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd5;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd5, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd5;");
    for (idx, r_dst) in [(0u32, "%r20"), (1, "%r21"), (2, "%r22"), (3, "%r23")] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_dst}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd4+{}];", goff + off);
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "L_PB_DS_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // Reverse chunk loop: c = n_chunks - 1 down to 0
    let _ = writeln!(out, "\tmov.u32 %r4, %r3;");
    let _ = writeln!(out, "L_PB_CHUNK:");
    let _ = writeln!(out, "\tsetp.eq.u32 %p4, %r4, 0;");
    let _ = writeln!(out, "\t@%p4 bra L_PB_DONE;");
    let _ = writeln!(out, "\tsub.u32 %r4, %r4, 1;");

    // STEP B0: Load ckpt[c / stride] -> (s_w1, s_w2, s_u1, s_u2), roll forward cf = c_base..c-1
    let _ = writeln!(out, "\tld.param.u32 %r12, [p_ckpt_stride];");
    let _ = writeln!(out, "\tmax.u32 %r12, %r12, 1;");
    let _ = writeln!(out, "\tdiv.u32 %r13, %r4, %r12;");
    let _ = writeln!(out, "\tmul.lo.u32 %r19, %r13, %r12;"); // cf
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r13, 16384;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd2, %rd4;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd5, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd5;");
    for (idx, r_dst) in [(0u32, "%r24"), (1, "%r25"), (2, "%r28"), (3, "%r29")] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_dst}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd4+{}];", goff + off);
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "L_PFF_C:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r19, %r4;");
    let _ = writeln!(out, "\t@%p4 bra L_PFF_DN;");
    let _ = writeln!(out, "\tmul.lo.u32 %r16, %r19, %r2;");
    let _ = writeln!(out, "\tadd.u32 %r17, %r16, %r2;");
    let _ = writeln!(out, "\tmin.u32 %r17, %r17, %r1;");
    let _ = writeln!(out, "\tsub.u32 %r11, %r17, %r16;");
    let _ = writeln!(out, "\tcvt.rn.f32.u32 %f18, %r11;");
    let _ = writeln!(out, "\trcp.rn.f32 %f18, %f18;");
    for r_g in ["%r26", "%r27"] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_g}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], {zero_hex};");
        }
    }
    let _ = writeln!(out, "\tmov.f32 %f16, {zero_hex};");
    let _ = writeln!(out, "\tmov.f32 %f17, {zero_hex};");
    let _ = writeln!(out, "\tsetp.eq.u32 %p4, %r10, 0;");
    let _ = writeln!(out, "\t@%p4 st.shared.f32 [%r31+{OFF_E2SUM}], {zero_hex};");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tmov.u32 %r18, %r16;");
    let _ = writeln!(out, "L_PFF_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r18, %r17;");
    let _ = writeln!(out, "\t@%p4 bra L_PFF_OPT;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r18, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd1;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_eta];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tadd.f32 %f16, %f16, %f0;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_lambda];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tadd.f32 %f17, %f17, %f0;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_PFF_KV_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r18, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd0;");
    let _ = writeln!(out, "\tshl.b32 %r13, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r13;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_k];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_K}], %f0;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_v];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_V}], %f0;");
    let _ = writeln!(out, "L_PFF_KV_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_Z1};");
    emit_sram_matvec_32(out, "%r24", "%r31", "%r33", None, None, None, "pffz1");
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_sram_act_fwd(out, "pff");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_H};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_ERR};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_V};");
    emit_sram_matvec_32(
        out,
        "%r25",
        "%r33",
        "%r34",
        Some("%r31"),
        None,
        Some("%r35"),
        "pffer",
    );
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_err_shape_and_accum(out, "pff");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D2};");
    emit_sram_outer_acc_32(out, "%r27", "%r34", "%r33");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_DH};");
    emit_sram_matvec_t_32(out, "%r25", "%r34", "%r35", None, "pffdh");
    emit_sram_act_bwd1(out, OFF_DH, OFF_D1, false, "pffd1");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D1};");
    emit_sram_outer_acc_32(out, "%r26", "%r34", "%r31");
    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "\tbra L_PFF_T;");

    let _ = writeln!(out, "L_PFF_OPT:");
    let _ = writeln!(out, "\tmul.f32 %f16, %f16, %f18;");
    let _ = writeln!(out, "\tmul.f32 %f17, %f17, %f18;");
    emit_surprise_mod(out, "pff");
    for (r_m, r_g) in [("%r28", "%r26"), ("%r29", "%r27")] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_m}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_g}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f15, %f0, %f1;");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tld.param.f32 %f0, [p_anchor_kappa];");
    let _ = writeln!(out, "\tsub.f32 %f1, {one_hex}, %f17;");
    let _ = writeln!(out, "\tmul.f32 %f21, %f0, %f1;");
    let _ = writeln!(out, "\tneg.f32 %f22, %f16;");
    let _ = writeln!(out, "\t@%p2 bra L_PFF_SPEC;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd8, %rd4;");
    for (idx, r_w, r_m) in [(0u32, "%r24", "%r28"), (1u32, "%r25", "%r29")] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_w}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_m}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tld.global.nc.f32 %f2, [%rd4+{}];", goff + off);
            let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f17;");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f21, %f2, %f0;");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f22, %f1, %f0;");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tbra L_PFF_NEXT;");
    let _ = writeln!(out, "L_PFF_SPEC:");
    for (idx, r_w, r_m, tag) in [
        (0u32, "%r24", "%r28", "pffu1"),
        (1u32, "%r25", "%r29", "pffu2"),
    ] {
        let goff = idx * 4096;
        emit_muon_ns2_fwd_only(out, r_m, "%r26", "%r27", "%r30", tag);
        let _ = writeln!(out, "\tld.param.f32 %f10, [p_spec_rho];");
        let _ = writeln!(out, "\tsub.f32 %f11, {one_hex}, %f10;");
        let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r7;");
        let _ = writeln!(out, "\tadd.u64 %rd4, %rd8, %rd4;");
        let _ = writeln!(out, "\tadd.u32 %r12, {r_w}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_m}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r14, %r26, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f2, [%r14+{off}];");
            let _ = writeln!(out, "\tmul.f32 %f1, %f1, %f11;");
            let _ = writeln!(out, "\tfma.rn.f32 %f1, %f10, %f2, %f1;");
            let _ = writeln!(out, "\tld.global.nc.f32 %f3, [%rd4+{}];", goff + off);
            let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f17;");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f21, %f3, %f0;");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f22, %f1, %f0;");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
        let _ = writeln!(out, "\tbar.sync 0;");
    }
    let _ = writeln!(out, "L_PFF_NEXT:");
    let _ = writeln!(out, "\tadd.u32 %r19, %r19, 1;");
    let _ = writeln!(out, "\tbra L_PFF_C;");

    // Save exact pre-update (W1_c, W2_c) into w_scratch[bh] (%rd3) & zero G1, G2
    let _ = writeln!(out, "L_PFF_DN:");
    let _ = writeln!(out, "\tmul.lo.u32 %r16, %r4, %r2;");
    let _ = writeln!(out, "\tadd.u32 %r17, %r16, %r2;");
    let _ = writeln!(out, "\tmin.u32 %r17, %r17, %r1;");
    let _ = writeln!(out, "\tsub.u32 %r11, %r17, %r16;");
    let _ = writeln!(out, "\tcvt.rn.f32.u32 %f18, %r11;");
    let _ = writeln!(out, "\trcp.rn.f32 %f18, %f18;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd3, %rd4;");
    for (idx, r_w, r_g) in [(0u32, "%r24", "%r26"), (1u32, "%r25", "%r27")] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_w}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_g}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tst.global.f32 [%rd4+{}], %f0;", goff + off);
            let _ = writeln!(out, "\tst.shared.f32 [%r13+{off}], {zero_hex};");
        }
    }
    let _ = writeln!(out, "\tmov.f32 %f16, {zero_hex};");
    let _ = writeln!(out, "\tmov.f32 %f17, {zero_hex};");
    let _ = writeln!(out, "\tsetp.eq.u32 %p4, %r10, 0;");
    let _ = writeln!(out, "\t@%p4 st.shared.f32 [%r31+{OFF_E2SUM}], {zero_hex};");
    let _ = writeln!(out, "\tbar.sync 0;");

    // STEP B1: Recompute G1, G2, sum_e2, surp_fac, M1', M2', U1, U2, W1', W2'
    let _ = writeln!(out, "\tmov.u32 %r18, %r16;");
    let _ = writeln!(out, "L_PB1_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r18, %r17;");
    let _ = writeln!(out, "\t@%p4 bra L_PB1_OPT;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r18, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd1;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_eta];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tadd.f32 %f16, %f16, %f0;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_lambda];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tadd.f32 %f17, %f17, %f0;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_PB1_KV_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r18, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd0;");
    let _ = writeln!(out, "\tshl.b32 %r13, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r13;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_k];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_K}], %f0;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_v];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_V}], %f0;");
    let _ = writeln!(out, "L_PB1_KV_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_Z1};");
    emit_sram_matvec_32(out, "%r24", "%r31", "%r33", None, None, None, "pb1z1");
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_sram_act_fwd(out, "pb1");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_H};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_ERR};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_V};");
    emit_sram_matvec_32(
        out,
        "%r25",
        "%r33",
        "%r34",
        Some("%r31"),
        None,
        Some("%r35"),
        "pb1er",
    );
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_err_shape_and_accum(out, "pb1");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D2};");
    emit_sram_outer_acc_32(out, "%r27", "%r34", "%r33");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_DH};");
    emit_sram_matvec_t_32(out, "%r25", "%r34", "%r35", None, "pb1dh");
    emit_sram_act_bwd1(out, OFF_DH, OFF_D1, false, "pb1d1");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D1};");
    emit_sram_outer_acc_32(out, "%r26", "%r34", "%r31");
    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "\tbra L_PB1_T;");

    let _ = writeln!(out, "L_PB1_OPT:");
    let _ = writeln!(out, "\tmul.f32 %f16, %f16, %f18;");
    let _ = writeln!(out, "\tmul.f32 %f17, %f17, %f18;");
    emit_surprise_mod(out, "pb1");
    for (r_m_in, r_m_out) in [("%r28", "%r26"), ("%r29", "%r27")] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_m_in}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_m_out}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f15, %f0, %f1;");
            let _ = writeln!(out, "\tst.shared.f32 [%r13+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tld.param.f32 %f0, [p_anchor_kappa];");
    let _ = writeln!(out, "\tsub.f32 %f1, {one_hex}, %f17;");
    let _ = writeln!(out, "\tmul.f32 %f21, %f0, %f1;"); // anc_c
    let _ = writeln!(out, "\tneg.f32 %f22, %f16;"); // -eta_eff
    let _ = writeln!(out, "\t@%p2 bra L_PB1_SPEC;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd8, %rd4;");
    for (idx, r_w, r_m, r_u) in [
        (0u32, "%r24", "%r26", "%r28"),
        (1u32, "%r25", "%r27", "%r29"),
    ] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_w}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_m}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r14, {r_u}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tst.shared.f32 [%r14+{off}], %f1;");
            let _ = writeln!(out, "\tld.global.nc.f32 %f2, [%rd4+{}];", goff + off);
            let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f17;");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f21, %f2, %f0;");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f22, %f1, %f0;");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tbra L_PB2_START;");

    let _ = writeln!(out, "L_PB1_SPEC:");
    // U1 = (1-rho)*M1' + rho*NS_2(M1') -> s_u1, W1' -> s_w1
    emit_muon_ns2_fwd_only(out, "%r26", "%r28", "%r29", "%r30", "pb1u1");
    let _ = writeln!(out, "\tld.param.f32 %f10, [p_spec_rho];");
    let _ = writeln!(out, "\tsub.f32 %f11, {one_hex}, %f10;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd8, %rd4;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r24, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r26, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r14, %r28, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
        let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
        let _ = writeln!(out, "\tld.shared.f32 %f2, [%r14+{off}];");
        let _ = writeln!(out, "\tmul.f32 %f1, %f1, %f11;");
        let _ = writeln!(out, "\tfma.rn.f32 %f1, %f10, %f2, %f1;"); // U1
        let _ = writeln!(out, "\tst.shared.f32 [%r14+{off}], %f1;");
        let _ = writeln!(out, "\tld.global.nc.f32 %f3, [%rd4+{off}];"); // W1_0
        let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f17;");
        let _ = writeln!(out, "\tfma.rn.f32 %f0, %f21, %f3, %f0;");
        let _ = writeln!(out, "\tfma.rn.f32 %f0, %f22, %f1, %f0;");
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    // U2 = (1-rho)*M2' + rho*NS_2(M2') -> s_u2, reload W2_c from w_scratch -> W2' -> s_w2
    emit_muon_ns2_fwd_only(out, "%r27", "%r29", "%r25", "%r30", "pb1u2");
    let _ = writeln!(out, "\tld.param.f32 %f10, [p_spec_rho];");
    let _ = writeln!(out, "\tsub.f32 %f11, {one_hex}, %f10;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd3, %rd4;"); // w_scratch
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd8, %rd4;"); // state_in
    let _ = writeln!(out, "\tadd.u32 %r12, %r25, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r27, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r14, %r29, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5+{}];", 4096 + off); // W2_c
        let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
        let _ = writeln!(out, "\tld.shared.f32 %f2, [%r14+{off}];");
        let _ = writeln!(out, "\tmul.f32 %f1, %f1, %f11;");
        let _ = writeln!(out, "\tfma.rn.f32 %f1, %f10, %f2, %f1;"); // U2
        let _ = writeln!(out, "\tst.shared.f32 [%r14+{off}], %f1;");
        let _ = writeln!(out, "\tld.global.nc.f32 %f3, [%rd4+{}];", 4096 + off); // W2_0
        let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f17;");
        let _ = writeln!(out, "\tfma.rn.f32 %f0, %f21, %f3, %f0;");
        let _ = writeln!(out, "\tfma.rn.f32 %f0, %f22, %f1, %f0;");
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // STEP B2: Reverse Readout (identical to M84)
    let _ = writeln!(out, "L_PB2_START:");
    let _ = writeln!(out, "\tmov.u32 %r18, %r16;");
    let _ = writeln!(out, "L_PB2_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r18, %r17;");
    let _ = writeln!(out, "\t@%p4 bra L_PB3_START;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_PB2_Q_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r18, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd0;");
    let _ = writeln!(out, "\tshl.b32 %r13, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r13;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_q];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_K}], %f0;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_dout];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_V}], %f0;");
    let _ = writeln!(out, "L_PB2_Q_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_Z1};");
    emit_sram_matvec_32(out, "%r24", "%r31", "%r33", None, None, None, "pb2z1");
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_sram_act_fwd(out, "pb2");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_V};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_H};");
    emit_sram_outer_acc_32(out, "%r21", "%r33", "%r34");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_DH};");
    emit_sram_matvec_t_32(out, "%r25", "%r33", "%r35", None, "pb2bh");
    emit_sram_act_bwd1(out, OFF_DH, OFF_BZ1, false, "pb2bz1");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_BZ1};");
    emit_sram_outer_acc_32(out, "%r20", "%r34", "%r31");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_TMPV};");
    emit_sram_matvec_t_32(out, "%r24", "%r34", "%r35", Some("%r33"), "pb2dq");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_PB2_ST_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r18, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd0;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_dq];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tshl.b32 %r13, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r13;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{OFF_TMPV}];");
    let _ = writeln!(out, "\tst.global.f32 [%rd5], %f0;");
    let _ = writeln!(out, "L_PB2_ST_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "\tbra L_PB2_T;");

    // STEP B3: Reverse W' = lam*W + kappa*(1-lam)*W_0 - eta_eff*U -> d_lam, d_eta_eff, dU, dW0_anchor!
    let _ = writeln!(out, "L_PB3_START:");
    let _ = writeln!(out, "\tmov.f32 %f10, {zero_hex};"); // partial dlam_c
    let _ = writeln!(out, "\tmov.f32 %f11, {zero_hex};"); // partial d_eta_eff
    let _ = writeln!(out, "\tneg.f32 %f12, %f16;"); // -eta_eff
    let _ = writeln!(out, "\tld.param.f32 %f13, [p_anchor_kappa];");
    let _ = writeln!(out, "\tneg.f32 %f14, %f13;"); // -kappa
    let _ = writeln!(out, "\tsub.f32 %f21, {one_hex}, %f17;");
    let _ = writeln!(out, "\tmul.f32 %f21, %f13, %f21;"); // anc_c = kappa * (1 - lam_c)
    let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd3, %rd4;"); // w_scratch
    let _ = writeln!(out, "\tadd.u64 %rd6, %rd8, %rd4;"); // state_in (W_0)
    let _ = writeln!(out, "\tadd.u64 %rd7, %rd9, %rd4;"); // dstate_in (valid when %p3)
    for (idx, r_bw, r_u) in [(0u32, "%r20", "%r28"), (1u32, "%r21", "%r29")] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_bw}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_u}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];"); // bw
            let _ = writeln!(out, "\tld.global.nc.f32 %f1, [%rd5+{}];", goff + off); // W_c
            let _ = writeln!(out, "\tld.global.nc.f32 %f6, [%rd6+{}];", goff + off); // W_0
            let _ = writeln!(out, "\tfma.rn.f32 %f1, %f14, %f6, %f1;"); // W_c - kappa * W_0
            let _ = writeln!(out, "\tld.shared.f32 %f2, [%r13+{off}];"); // U
            let _ = writeln!(out, "\tfma.rn.f32 %f10, %f0, %f1, %f10;");
            let _ = writeln!(out, "\tneg.f32 %f3, %f0;");
            let _ = writeln!(out, "\tfma.rn.f32 %f11, %f3, %f2, %f11;");
            let _ = writeln!(out, "\tmul.f32 %f4, %f12, %f0;"); // dU
            let _ = writeln!(out, "\tst.shared.f32 [%r13+{off}], %f4;");
            let _ = writeln!(out, "\tmul.f32 %f5, %f0, %f17;"); // bw *= lam_c
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f5;");
            // Accumulate dW0_anchor += anc_c * bw directly into dstate_in[bh] (zero atomics!)
            let _ = writeln!(out, "\t@!%p3 bra L_PB3_NA_{idx}_{r};");
            let _ = writeln!(out, "\tld.global.f32 %f7, [%rd7+{}];", goff + off);
            let _ = writeln!(out, "\tfma.rn.f32 %f7, %f21, %f0, %f7;");
            let _ = writeln!(out, "\tst.global.f32 [%rd7+{}], %f7;", goff + off);
            let _ = writeln!(out, "L_PB3_NA_{idx}_{r}:");
        }
    }
    emit_warp_sum("%f10", "%f0", out);
    emit_warp_sum("%f11", "%f0", out);
    let _ = writeln!(out, "\t@!%p0 bra L_PB3_RED;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r6, 2;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r32, %r12;");
    let _ = writeln!(out, "\tst.shared.f32 [%r12], %f10;");
    let _ = writeln!(out, "\tst.shared.f32 [%r12+16], %f11;");
    let _ = writeln!(out, "L_PB3_RED:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tsetp.ne.u32 %p4, %r10, 0;");
    let _ = writeln!(out, "\t@%p4 bra L_PB3_ST_DN;");
    let _ = writeln!(out, "\tld.shared.f32 %f10, [%r32];");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r32+4];");
    let _ = writeln!(out, "\tadd.f32 %f10, %f10, %f0;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r32+8];");
    let _ = writeln!(out, "\tadd.f32 %f10, %f10, %f0;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r32+12];");
    let _ = writeln!(out, "\tadd.f32 %f10, %f10, %f0;");
    let _ = writeln!(out, "\tmul.f32 %f10, %f10, %f18;"); // dlam_c / B_c
    let _ = writeln!(out, "\tld.shared.f32 %f11, [%r32+16];");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r32+20];");
    let _ = writeln!(out, "\tadd.f32 %f11, %f11, %f0;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r32+24];");
    let _ = writeln!(out, "\tadd.f32 %f11, %f11, %f0;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r32+28];");
    let _ = writeln!(out, "\tadd.f32 %f11, %f11, %f0;"); // d_eta_eff
    // Final surprise backward scalar: s_sgrad = d_eta_eff * s_sgrad_base
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r31+{OFF_SGRAD}];");
    let _ = writeln!(out, "\tmul.f32 %f0, %f11, %f0;");
    let _ = writeln!(out, "\tst.shared.f32 [%r31+{OFF_SGRAD}], %f0;");
    // deta[t] = (d_eta_eff * surp_fac) / B_c
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r31+{OFF_SFAC}];");
    let _ = writeln!(out, "\tmul.f32 %f11, %f11, %f0;");
    let _ = writeln!(out, "\tmul.f32 %f11, %f11, %f18;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_deta];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd1;");
    let _ = writeln!(out, "\tld.param.u64 %rd6, [p_dlambda];");
    let _ = writeln!(out, "\tadd.u64 %rd6, %rd6, %rd1;");
    let _ = writeln!(out, "\tmov.u32 %r18, %r16;");
    let _ = writeln!(out, "L_PB3_SCAL_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r18, %r17;");
    let _ = writeln!(out, "\t@%p5 bra L_PB3_ST_DN;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r18, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd7, %rd5, %rd4;");
    let _ = writeln!(out, "\tst.global.f32 [%rd7], %f11;");
    let _ = writeln!(out, "\tadd.u64 %rd7, %rd6, %rd4;");
    let _ = writeln!(out, "\tst.global.f32 [%rd7], %f10;");
    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "\tbra L_PB3_SCAL_T;");
    let _ = writeln!(out, "L_PB3_ST_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // STEP B4: Reverse Hybrid Spectral & Momentum (ZERO extra SRAM!)
    let _ = writeln!(out, "\t@!%p2 bra L_PB4_SGD;");
    // First add (1 - rho) * dU directly into s_bm1, s_bm2 BEFORE ns2_bwd overwrites s_u1, s_u2!
    let _ = writeln!(out, "\tld.param.f32 %f10, [p_spec_rho];");
    let _ = writeln!(out, "\tsub.f32 %f11, {one_hex}, %f10;");
    for (r_bm, r_du) in [("%r22", "%r28"), ("%r23", "%r29")] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_bm}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_du}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f11, %f1, %f0;");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_muon_ns2_bwd_inplace(out, "%r26", "%r28", "%r24", "%r25", "%r30", "pm1");
    emit_muon_ns2_bwd_inplace(out, "%r27", "%r29", "%r24", "%r25", "%r30", "pm2");
    let _ = writeln!(out, "\tld.param.f32 %f10, [p_spec_rho];");
    for (r_bm, r_dm, r_bg) in [("%r22", "%r28", "%r26"), ("%r23", "%r29", "%r27")] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_bm}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_dm}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r14, {r_bg}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f10, %f1, %f0;"); // bG = bm + (1-rho)*dU + rho*ns2_bwd
            let _ = writeln!(out, "\tst.shared.f32 [%r14+{off}], %f0;");
            let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f15;");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbra L_PB4_RELOAD;");

    let _ = writeln!(out, "L_PB4_SGD:");
    for (r_bm, r_dm, r_bg) in [("%r22", "%r28", "%r26"), ("%r23", "%r29", "%r27")] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_bm}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_dm}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r14, {r_bg}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
            let _ = writeln!(out, "\tst.shared.f32 [%r14+{off}], %f0;");
            let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f15;");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }

    let _ = writeln!(out, "L_PB4_RELOAD:");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd3, %rd4;");
    for (idx, r_w) in [(0u32, "%r24"), (1u32, "%r25")] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_w}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd4+{}];", goff + off);
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // STEP B5: Exact Second-Order HVP with sech^2(c*e) + Surprise Feedback!
    let _ = writeln!(out, "\tmov.u32 %r18, %r16;");
    let _ = writeln!(out, "L_PB5_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r18, %r17;");
    let _ = writeln!(out, "\t@%p4 bra L_PB_CHUNK;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_PB5_KV_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r18, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd0;");
    let _ = writeln!(out, "\tshl.b32 %r13, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r13;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_k];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_K}], %f0;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_v];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_V}], %f0;");
    let _ = writeln!(out, "L_PB5_KV_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_Z1};");
    emit_sram_matvec_32(out, "%r24", "%r31", "%r33", None, None, None, "pb5z1");
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_sram_act_fwd(out, "pb5");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_H};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_ERR};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_V};");
    emit_sram_matvec_32(
        out,
        "%r25",
        "%r33",
        "%r34",
        Some("%r31"),
        None,
        Some("%r35"),
        "pb5er",
    );
    let _ = writeln!(out, "\tbar.sync 0;");
    // Recompute d2 = clip(s_err) * inv_bc -> s_d2 (without mutating s_e2sum!)
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_PB5_CD2_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r12;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{OFF_ERR}];");
    let _ = writeln!(out, "\tld.param.f32 %f3, [p_err_clip_c];");
    let _ = writeln!(out, "\tsetp.gt.f32 %p5, %f3, {eps_tiny};");
    let _ = writeln!(out, "\t@!%p5 bra L_PB5_CD2_R;");
    let _ = writeln!(out, "\tmul.f32 %f4, %f3, %f0;");
    emit_tanh("%f5", "%f4", "%f2", out);
    let _ = writeln!(out, "\tdiv.rn.f32 %f0, %f5, %f3;");
    let _ = writeln!(out, "L_PB5_CD2_R:");
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f18;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_D2}], %f0;");
    let _ = writeln!(out, "L_PB5_CD2_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D2};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_DH};");
    emit_sram_matvec_t_32(out, "%r25", "%r34", "%r35", None, "pb5dh");
    emit_sram_act_bwd1(out, OFF_DH, OFF_D1, false, "pb5d1");

    // Reverse (7): G1 += d1 @ k^T
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_BD1};");
    emit_sram_matvec_32(out, "%r26", "%r31", "%r33", None, None, None, "pb5bd1");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D1};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_BKT};");
    emit_sram_matvec_t_32(out, "%r26", "%r34", "%r35", None, "pb5bkt");

    // Reverse (6): exact 2nd-order silu'' / SwiGLU
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_PB5_D2ND_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r12;");
    let _ = writeln!(out, "\t@%p1 bra L_PB5_D2ND_SWI;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{OFF_Z1}];");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{OFF_DH}];");
    let _ = writeln!(out, "\tld.shared.f32 %f2, [%r13+{OFF_BD1}];");
    emit_sigmoid("%f3", "%f0", "%f4", out);
    let _ = writeln!(out, "\tsub.f32 %f4, {one_hex}, %f3;");
    let _ = writeln!(out, "\tfma.rn.f32 %f5, %f0, %f4, {one_hex};");
    let _ = writeln!(out, "\tmul.f32 %f5, %f3, %f5;");
    let _ = writeln!(out, "\tadd.f32 %f6, %f3, %f3;");
    let _ = writeln!(out, "\tsub.f32 %f6, {one_hex}, %f6;");
    let _ = writeln!(out, "\tfma.rn.f32 %f6, %f0, %f6, {two_hex};");
    let _ = writeln!(out, "\tmul.f32 %f7, %f3, %f4;");
    let _ = writeln!(out, "\tmul.f32 %f7, %f7, %f6;");
    let _ = writeln!(out, "\tmul.f32 %f8, %f2, %f5;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_BDH}], %f8;");
    let _ = writeln!(out, "\tmul.f32 %f9, %f2, %f1;");
    let _ = writeln!(out, "\tmul.f32 %f9, %f9, %f7;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_BZ1}], %f9;");
    let _ = writeln!(out, "\tbra L_PB5_D2ND_DN;");
    let _ = writeln!(out, "L_PB5_D2ND_SWI:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r10, 16;");
    let _ = writeln!(out, "\t@!%p5 bra L_PB5_SWI_LO;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_BDH}], {zero_hex};");
    let _ = writeln!(out, "\tbra L_PB5_D2ND_DN;");
    let _ = writeln!(out, "L_PB5_SWI_LO:");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{OFF_Z1}];");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{}];", OFF_Z1 + 64);
    let _ = writeln!(out, "\tld.shared.f32 %f2, [%r13+{OFF_DH}];");
    let _ = writeln!(out, "\tld.shared.f32 %f8, [%r13+{OFF_BD1}];");
    let _ = writeln!(out, "\tld.shared.f32 %f9, [%r13+{}];", OFF_BD1 + 64);
    emit_sigmoid("%f3", "%f0", "%f4", out);
    let _ = writeln!(out, "\tmul.f32 %f10, %f0, %f3;");
    let _ = writeln!(out, "\tsub.f32 %f4, {one_hex}, %f3;");
    let _ = writeln!(out, "\tfma.rn.f32 %f5, %f0, %f4, {one_hex};");
    let _ = writeln!(out, "\tmul.f32 %f5, %f3, %f5;");
    let _ = writeln!(out, "\tadd.f32 %f6, %f3, %f3;");
    let _ = writeln!(out, "\tsub.f32 %f6, {one_hex}, %f6;");
    let _ = writeln!(out, "\tfma.rn.f32 %f6, %f0, %f6, {two_hex};");
    let _ = writeln!(out, "\tmul.f32 %f7, %f3, %f4;");
    let _ = writeln!(out, "\tmul.f32 %f7, %f7, %f6;");
    let _ = writeln!(out, "\tmul.f32 %f11, %f8, %f1;");
    let _ = writeln!(out, "\tmul.f32 %f11, %f11, %f5;");
    let _ = writeln!(out, "\tfma.rn.f32 %f11, %f9, %f10, %f11;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_BDH}], %f11;");
    let _ = writeln!(out, "\tmul.f32 %f12, %f8, %f2;");
    let _ = writeln!(out, "\tmul.f32 %f13, %f12, %f5;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{}], %f13;", OFF_BZ1 + 64);
    let _ = writeln!(out, "\tmul.f32 %f12, %f12, %f1;");
    let _ = writeln!(out, "\tmul.f32 %f12, %f12, %f7;");
    let _ = writeln!(out, "\tmul.f32 %f14, %f9, %f2;");
    let _ = writeln!(out, "\tfma.rn.f32 %f12, %f14, %f5, %f12;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_BZ1}], %f12;");
    let _ = writeln!(out, "L_PB5_D2ND_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // Reverse (5) & (4)
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_D2};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_BDH};");
    emit_sram_outer_acc_32(out, "%r21", "%r33", "%r34");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_BD2};");
    emit_sram_matvec_32(out, "%r25", "%r34", "%r35", None, None, None, "pb5b25");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_H};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_TMPV};");
    emit_sram_matvec_32(out, "%r27", "%r33", "%r34", None, None, None, "pb5b24");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_D2};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_BHV};");
    emit_sram_matvec_t_32(out, "%r27", "%r33", "%r35", None, "pb5bhv");

    // Reverse (3) with exact sech^2(c * e) + exact surprise feedback s_sgrad * e!
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_PB5_DV_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r12;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{OFF_BD2}];");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{OFF_TMPV}];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f18;"); // (bd2_5 + bd2_4) / B_c
    let _ = writeln!(out, "\tld.shared.f32 %f2, [%r13+{OFF_ERR}];"); // raw e
    let _ = writeln!(out, "\tld.param.f32 %f3, [p_err_clip_c];");
    let _ = writeln!(out, "\tsetp.gt.f32 %p5, %f3, {eps_tiny};");
    let _ = writeln!(out, "\t@!%p5 bra L_PB5_NCLIP;");
    let _ = writeln!(out, "\tmul.f32 %f4, %f3, %f2;"); // c * e
    emit_tanh("%f5", "%f4", "%f6", out);
    let _ = writeln!(out, "\tmul.f32 %f5, %f5, %f5;");
    let _ = writeln!(out, "\tsub.f32 %f5, {one_hex}, %f5;"); // sech^2(c * e)
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f5;");
    let _ = writeln!(out, "L_PB5_NCLIP:");
    let _ = writeln!(out, "\tld.shared.f32 %f7, [%r31+{OFF_SGRAD}];");
    let _ = writeln!(out, "\tfma.rn.f32 %f0, %f7, %f2, %f0;"); // + surp_grad_coeff * e!
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_BD2}], %f0;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{OFF_BKT}];");
    let _ = writeln!(out, "\tadd.f32 %f1, %f1, %f0;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_BKT}], %f1;");
    let _ = writeln!(out, "\tneg.f32 %f2, %f0;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r18, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd0;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_dv];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tst.global.f32 [%rd5], %f2;");
    let _ = writeln!(out, "L_PB5_DV_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_BD2};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_H};");
    emit_sram_outer_acc_32(out, "%r21", "%r33", "%r34");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_BHV};");
    emit_sram_matvec_t_32(out, "%r25", "%r33", "%r35", Some("%r35"), "pb5bh2");
    emit_sram_act_bwd1(out, OFF_BHV, OFF_BZ1, true, "pb5bz1");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_BZ1};");
    emit_sram_outer_acc_32(out, "%r20", "%r33", "%r31");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_BKT};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_TMPV};");
    emit_sram_matvec_t_32(out, "%r24", "%r33", "%r35", Some("%r34"), "pb5dk");

    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_PB5_DK_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r18, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd0;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_dk];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tshl.b32 %r13, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r13;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{OFF_TMPV}];");
    let _ = writeln!(out, "\tst.global.f32 [%rd5], %f0;");
    let _ = writeln!(out, "L_PB5_DK_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "\tbra L_PB5_T;");

    // Write final dState_in: ADD final (bw1, bw2) onto accumulated dW0_anchor; STORE (bm1, bm2)!
    let _ = writeln!(out, "L_PB_DONE:");
    let _ = writeln!(out, "\t@!%p3 bra L_PB_EXIT;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd5, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd9, %rd5;");
    for (idx, r_src) in [(0u32, "%r20"), (1, "%r21")] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_src}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.global.f32 %f1, [%rd4+{}];", goff + off);
            let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
            let _ = writeln!(out, "\tst.global.f32 [%rd4+{}], %f0;", goff + off);
        }
    }
    for (idx, r_src) in [(2u32, "%r22"), (3, "%r23")] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_src}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tst.global.f32 [%rd4+{}], %f0;", goff + off);
        }
    }
    let _ = writeln!(out, "L_PB_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emit_ttt_plastic_ptx_valid_all_6_targets() {
        for target in [
            PtxTarget::Sm75,
            PtxTarget::Sm80,
            PtxTarget::Sm89,
            PtxTarget::Sm90,
            PtxTarget::Sm90a,
            PtxTarget::Sm100a,
        ] {
            let ptx = emit_ttt_plastic_only_ptx(target).expect("M86 TTT Plastic PTX must verify");
            assert!(ptx.contains("strata_rt_ttt_plastic_fwd_d32"));
            assert!(ptx.contains("strata_rt_ttt_plastic_bwd_d32"));
        }
    }
}
