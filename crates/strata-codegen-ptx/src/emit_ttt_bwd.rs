//! Milestone 84 — Single-Kernel `46.5 KiB` Static-SRAM Chunk-Checkpointed Exact Second-Order
//! Bilevel Meta-Backward for Nonlinear `TTT-MLP` (`SiLU`) & `TTT-SwiGLU` (`TTT-SGD-Mom` & 2-Step
//! In-SRAM Newton-Schulz `TTT-Muon`) (`#![forbid(unsafe_code)]`, `0` spills / `0` lmem / `0` stack
//! across `sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a`).
//!
//! Computes exact reverse-over-reverse gradients `(dQ, dK, dV, d_eta, d_lambda, dState_in)` matching
//! `strata_autodiff::bilevel::ttt_living_bwd_cpu_f64` step-for-step:
//! - Static SRAM budget: `11` `32×32` `f32` matrices (`44 KiB`) + `s_vec[640]` (`2.5 KiB`) =
//!   **`47,616 B` (`46.5 KiB <= 48 KiB`)** — fits natively in standard static SRAM on ALL targets
//!   (`sm_75..sm_100a`) without dynamic opt-in shared memory!
//! - Exploits the exact Muon Newton-Schulz symmetry identity (`D_sym = dB + dB^T`, `P = D_sym @ A`
//!   `=> dA + dA^T = b*D_sym + c*(P + P^T)`) so full 2-step spectral reverse runs in-SRAM using only
//!   3 scratch matrices (`s_w1, s_w2, s_tmp`).

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::emit_ttt_sram::{
    MUON_NS_A, MUON_NS_B, MUON_NS_C, MUON_NS_EPS, emit_sigmoid, emit_sram_matmul_32_regs,
    emit_sram_matvec_32, emit_warp_sum,
};
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

// Byte offsets inside `s_vec[640]` (2,560 bytes total; `s_red` ends at byte 2,304).
pub(crate) const OFF_K: u32 = 0; // s_k (or s_q in B2)
pub(crate) const OFF_V: u32 = 128; // s_v (or s_dy in B2)
pub(crate) const OFF_Z1: u32 = 256;
pub(crate) const OFF_H: u32 = 384;
pub(crate) const OFF_D2: u32 = 512;
pub(crate) const OFF_DH: u32 = 640;
pub(crate) const OFF_D1: u32 = 768;
pub(crate) const OFF_BD1: u32 = 896;
pub(crate) const OFF_BKT: u32 = 1024;
pub(crate) const OFF_BDH: u32 = 1152;
pub(crate) const OFF_BZ1: u32 = 1280;
pub(crate) const OFF_BD2: u32 = 1408;
pub(crate) const OFF_BHV: u32 = 1536;
pub(crate) const OFF_TMPV: u32 = 1664;
pub(crate) const OFF_RED: u32 = 1792; // 4 warps × 32 lanes × 4 B = 512 B (ends at 2,304 <= 2,560)

/// Emit standalone verified PTX containing the M84 SRAM-resident Bilevel TTT Backward kernel.
pub fn emit_ttt_bwd_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_ttt_bwd_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append the M84 SRAM-resident Bilevel TTT Backward kernel to the shared runtime PTX module.
pub(crate) fn emit_ttt_bwd_kernels(target: PtxTarget, out: &mut String) {
    emit_ttt_living_bwd_d32(target, out);
}

/// Emit `4`-warp `32×32` SRAM transposed matvec `out_vec[32] = mat^T @ in_vec[32] (+ add_vec)`.
/// Uses `s_red` (`%r32`) as `[4][32]` reduction buffer. Clobbers `%r12..%r14`, `%f0..%f3`, `%p4`.
pub(crate) fn emit_sram_matvec_t_32(
    out: &mut String,
    r_mat: &str,
    r_in: &str,
    r_out: &str,
    add_vec_opt: Option<&str>,
    tag: &str,
) {
    let _ = writeln!(out, "\tadd.u32 %r12, {r_mat}, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, {r_in}, %r8;");
    let _ = writeln!(out, "\tmov.f32 %f3, 0f00000000;");
    for r in 0..8u32 {
        let moff = r * 128;
        let voff = r * 4;
        let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{voff}];");
        let _ = writeln!(out, "\tld.shared.f32 %f1, [%r12+{moff}];");
        let _ = writeln!(out, "\tfma.rn.f32 %f3, %f1, %f0, %f3;");
    }
    let _ = writeln!(out, "\tshl.b32 %r12, %r6, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r5;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r12, 2;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r32, %r12;");
    let _ = writeln!(out, "\tst.shared.f32 [%r12], %f3;");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_MVT_{tag}_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r32, %r12;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13];");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+128];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+256];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+384];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    if let Some(r_add) = add_vec_opt {
        let _ = writeln!(out, "\tadd.u32 %r14, {r_add}, %r12;");
        let _ = writeln!(out, "\tld.shared.f32 %f1, [%r14];");
        let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    }
    let _ = writeln!(out, "\tadd.u32 %r14, {r_out}, %r12;");
    let _ = writeln!(out, "\tst.shared.f32 [%r14], %f0;");
    let _ = writeln!(out, "L_MVT_{tag}_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");
}

/// Emit `4`-warp `32×32` SRAM outer-product accumulation `mat += u @ v^T`.
/// Clobbers `%r12..%r14`, `%f0..%f2`.
pub(crate) fn emit_sram_outer_acc_32(out: &mut String, r_mat: &str, r_u: &str, r_v: &str) {
    let _ = writeln!(out, "\tshl.b32 %r12, %r5, 2;");
    let _ = writeln!(out, "\tadd.u32 %r12, {r_v}, %r12;");
    let _ = writeln!(out, "\tld.shared.f32 %f2, [%r12];");
    let _ = writeln!(out, "\tadd.u32 %r12, {r_mat}, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, {r_u}, %r8;");
    for r in 0..8u32 {
        let moff = r * 128;
        let voff = r * 4;
        let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{voff}];");
        let _ = writeln!(out, "\tld.shared.f32 %f1, [%r12+{moff}];");
        let _ = writeln!(out, "\tfma.rn.f32 %f1, %f0, %f2, %f1;");
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{moff}], %f1;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");
}

/// Emit activation `s_h = act(s_z1)` (`act_mode == 0` SiLU, `1` SwiGLU).
pub(crate) fn emit_sram_act_fwd(out: &mut String, tag: &str) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_BACT_{tag}_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r12;");
    let _ = writeln!(out, "\t@%p1 bra L_BACT_{tag}_SWI;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{OFF_Z1}];");
    emit_sigmoid("%f1", "%f0", "%f2", out);
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_H}], %f0;");
    let _ = writeln!(out, "\tbra L_BACT_{tag}_DN;");
    let _ = writeln!(out, "L_BACT_{tag}_SWI:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r10, 16;");
    let _ = writeln!(out, "\t@!%p5 bra L_BACT_{tag}_LO;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_H}], {zero_hex};");
    let _ = writeln!(out, "\tbra L_BACT_{tag}_DN;");
    let _ = writeln!(out, "L_BACT_{tag}_LO:");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{OFF_Z1}];");
    let _ = writeln!(out, "\tld.shared.f32 %f3, [%r13+{}];", OFF_Z1 + 64);
    emit_sigmoid("%f1", "%f0", "%f2", out);
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f3;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_H}], %f0;");
    let _ = writeln!(out, "L_BACT_{tag}_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");
}

/// Emit first-order activation backward: `s_dst = act'(s_z1) * s_dh_src` (or `+=` when `acc=true`).
pub(crate) fn emit_sram_act_bwd1(
    out: &mut String,
    off_dh: u32,
    off_dst: u32,
    acc: bool,
    tag: &str,
) {
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_BA1_{tag}_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r12;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{off_dh}];");
    let _ = writeln!(out, "\t@%p1 bra L_BA1_{tag}_SWI;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{OFF_Z1}];");
    emit_sigmoid("%f2", "%f1", "%f3", out);
    let _ = writeln!(out, "\tsub.f32 %f3, {one_hex}, %f2;");
    let _ = writeln!(out, "\tfma.rn.f32 %f3, %f1, %f3, {one_hex};");
    let _ = writeln!(out, "\tmul.f32 %f2, %f2, %f3;");
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f2;");
    if acc {
        let _ = writeln!(out, "\tld.shared.f32 %f4, [%r13+{off_dst}];");
        let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f4;");
    }
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{off_dst}], %f0;");
    let _ = writeln!(out, "\tbra L_BA1_{tag}_DN;");
    let _ = writeln!(out, "L_BA1_{tag}_SWI:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r10, 16;");
    let _ = writeln!(out, "\t@%p5 bra L_BA1_{tag}_DN;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{OFF_Z1}];"); // gate
    let _ = writeln!(out, "\tld.shared.f32 %f4, [%r13+{}];", OFF_Z1 + 64); // up
    emit_sigmoid("%f2", "%f1", "%f3", out);
    let _ = writeln!(out, "\tmul.f32 %f5, %f1, %f2;"); // silu(gate)
    let _ = writeln!(out, "\tsub.f32 %f3, {one_hex}, %f2;");
    let _ = writeln!(out, "\tfma.rn.f32 %f3, %f1, %f3, {one_hex};");
    let _ = writeln!(out, "\tmul.f32 %f2, %f2, %f3;"); // silu'(gate)
    let _ = writeln!(out, "\tmul.f32 %f6, %f0, %f4;");
    let _ = writeln!(out, "\tmul.f32 %f6, %f6, %f2;");
    let _ = writeln!(out, "\tmul.f32 %f7, %f0, %f5;");
    if acc {
        let _ = writeln!(out, "\tld.shared.f32 %f8, [%r13+{off_dst}];");
        let _ = writeln!(out, "\tadd.f32 %f6, %f6, %f8;");
        let _ = writeln!(out, "\tld.shared.f32 %f8, [%r13+{}];", off_dst + 64);
        let _ = writeln!(out, "\tadd.f32 %f7, %f7, %f8;");
    }
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{off_dst}], %f6;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{}], %f7;", off_dst + 64);
    let _ = writeln!(out, "L_BA1_{tag}_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");
}

/// Emit `4`-warp Frobenius norm `||r_m||_F` into `%f19` and `1 / (norm + eps)` into `%f20`.
fn emit_frob_norm(out: &mut String, r_m: &str, tag: &str) {
    let eps_hex = ptx_f32_hex(MUON_NS_EPS);
    let _ = writeln!(out, "\tmov.f32 %f0, 0f00000000;");
    let _ = writeln!(out, "\tadd.u32 %r12, {r_m}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f1, [%r12+{off}];");
        let _ = writeln!(out, "\tfma.rn.f32 %f0, %f1, %f1, %f0;");
    }
    emit_warp_sum("%f0", "%f1", out);
    let _ = writeln!(out, "\t@!%p0 bra L_FN_{tag};");
    let _ = writeln!(out, "\tshl.b32 %r13, %r6, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r32, %r13;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13], %f0;");
    let _ = writeln!(out, "L_FN_{tag}:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r32];");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r32+4];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r32+8];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r32+12];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tsqrt.rn.f32 %f19, %f0;"); // norm
    let _ = writeln!(out, "\tadd.f32 %f0, %f19, {eps_hex};");
    let _ = writeln!(out, "\trcp.rn.f32 %f20, %f0;"); // inv = 1 / (norm + eps)
}

/// Emit `A = X^T @ X -> r_a`, `B = b*A + c*(A @ A) -> r_b`.
fn emit_ns_ab(out: &mut String, r_x: &str, r_a: &str, r_b: &str, tag: &str) {
    let ns_b_hex = ptx_f32_hex(MUON_NS_B);
    let ns_c_hex = ptx_f32_hex(MUON_NS_C);
    emit_sram_matmul_32_regs(out, r_x, r_x, true, &format!("{tag}_a"));
    let _ = writeln!(out, "\tadd.u32 %r12, {r_a}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f{r};");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    emit_sram_matmul_32_regs(out, r_a, r_a, false, &format!("{tag}_a2"));
    let _ = writeln!(out, "\tadd.u32 %r12, {r_a}, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, {r_b}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f8, [%r12+{off}];");
        let _ = writeln!(out, "\tmul.f32 %f8, %f8, {ns_b_hex};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{r}, %f{r}, {ns_c_hex}, %f8;");
        let _ = writeln!(out, "\tst.shared.f32 [%r13+{off}], %f{r};");
    }
    let _ = writeln!(out, "\tbar.sync 0;");
}

/// Emit 2-step Muon NS forward `U = NS_2(r_m) -> r_x`, using scratch `r_a, r_b`.
pub(crate) fn emit_muon_ns2_fwd_only(
    out: &mut String,
    r_m: &str,
    r_x: &str,
    r_a: &str,
    r_b: &str,
    tag: &str,
) {
    let ns_a_hex = ptx_f32_hex(MUON_NS_A);
    emit_frob_norm(out, r_m, &format!("{tag}_fn"));
    let _ = writeln!(out, "\tadd.u32 %r12, {r_m}, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, {r_x}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
        let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f20;");
        let _ = writeln!(out, "\tst.shared.f32 [%r13+{off}], %f0;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    for iter in 0..2u32 {
        let itag = format!("{tag}_i{iter}");
        emit_ns_ab(out, r_x, r_a, r_b, &itag);
        emit_sram_matmul_32_regs(out, r_x, r_b, false, &format!("{itag}_xb"));
        let _ = writeln!(out, "\tadd.u32 %r12, {r_x}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f8, [%r12+{off}];");
            let _ = writeln!(out, "\tfma.rn.f32 %f{r}, %f8, {ns_a_hex}, %f{r};");
        }
        let _ = writeln!(out, "\tbar.sync 0;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f{r};");
        }
        let _ = writeln!(out, "\tbar.sync 0;");
    }
}

/// Emit ONE exact reverse Newton-Schulz step using ONLY `(r_x=X_k, r_a=A_k, r_b=B_k, r_du=dX_{k+1})`:
/// overwrites `r_du` with `dX_k` while preserving `r_x` (`X_k`) intact!
/// Clobbers `r_a` and `r_b`.
fn emit_ns_step_bwd(out: &mut String, r_x: &str, r_a: &str, r_b: &str, r_du: &str, tag: &str) {
    let ns_a_hex = ptx_f32_hex(MUON_NS_A);
    let ns_b_hex = ptx_f32_hex(MUON_NS_B);
    let ns_c_hex = ptx_f32_hex(MUON_NS_C);

    // 1. dX_part = a * dX_next + dX_next @ B_k -> overwrite dead r_b!
    emit_sram_matmul_32_regs(out, r_du, r_b, false, &format!("{tag}_dxb"));
    let _ = writeln!(out, "\tadd.u32 %r12, {r_du}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f8, [%r12+{off}];");
        let _ = writeln!(out, "\tfma.rn.f32 %f{r}, %f8, {ns_a_hex}, %f{r};");
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r12, {r_b}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f{r};");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // 2. dB = X_k^T @ dX_next -> overwrite dead r_du!
    emit_sram_matmul_32_regs(out, r_x, r_du, true, &format!("{tag}_db"));
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r12, {r_du}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f{r};");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // 3. Symmetrize D_sym[row, col] = dB[row, col] + dB[col, row] in-place inside r_du!
    // Transpose offset for (col=lane, row=warp*8+r): lane*128 + warp*32 + r*4
    let _ = writeln!(out, "\tshl.b32 %r13, %r5, 7;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r13, %r8;");
    let _ = writeln!(out, "\tadd.u32 %r13, {r_du}, %r13;");
    for r in 0..8u32 {
        let moff = r * 128;
        let toff = r * 4;
        let _ = writeln!(out, "\tld.shared.f32 %f{r}, [%r12+{moff}];");
        let _ = writeln!(out, "\tld.shared.f32 %f8, [%r13+{toff}];");
        let _ = writeln!(out, "\tadd.f32 %f{r}, %f{r}, %f8;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    for r in 0..8u32 {
        let moff = r * 128;
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{moff}], %f{r};");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // 4. P = D_sym @ A_k -> overwrite dead r_a!
    emit_sram_matmul_32_regs(out, r_du, r_a, false, &format!("{tag}_p"));
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r12, {r_a}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f{r};");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // 5. S[row, col] = b * D_sym[row, col] + c * (P[row, col] + P[col, row]) -> overwrite r_du!
    let _ = writeln!(out, "\tadd.u32 %r12, {r_a}, %r7;"); // P[row, col]
    let _ = writeln!(out, "\tshl.b32 %r13, %r5, 7;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r13, %r8;");
    let _ = writeln!(out, "\tadd.u32 %r13, {r_a}, %r13;"); // P[col, row]
    let _ = writeln!(out, "\tadd.u32 %r14, {r_du}, %r7;"); // D_sym[row, col]
    for r in 0..8u32 {
        let moff = r * 128;
        let toff = r * 4;
        let _ = writeln!(out, "\tld.shared.f32 %f{r}, [%r12+{moff}];");
        let _ = writeln!(out, "\tld.shared.f32 %f8, [%r13+{toff}];");
        let _ = writeln!(out, "\tadd.f32 %f{r}, %f{r}, %f8;");
        let _ = writeln!(out, "\tld.shared.f32 %f9, [%r14+{moff}];");
        let _ = writeln!(out, "\tmul.f32 %f9, %f9, {ns_b_hex};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{r}, %f{r}, {ns_c_hex}, %f9;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    for r in 0..8u32 {
        let moff = r * 128;
        let _ = writeln!(out, "\tst.shared.f32 [%r14+{moff}], %f{r};");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // 6. dX_k = dX_part (in r_b) + X_k @ S (r_x @ r_du) -> write into r_du!
    emit_sram_matmul_32_regs(out, r_x, r_du, false, &format!("{tag}_xs"));
    let _ = writeln!(out, "\tadd.u32 %r12, {r_b}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f8, [%r12+{off}];");
        let _ = writeln!(out, "\tadd.f32 %f{r}, %f{r}, %f8;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r12, {r_du}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f{r};");
    }
    let _ = writeln!(out, "\tbar.sync 0;");
}

/// Emit exact full 2-step Muon NS reverse `dM_ns = ns2_bwd(r_m, r_du) -> overwrites r_du`,
/// using scratch `r_s0 = s_w1`, `r_s1 = s_w2`, `r_s2 = s_tmp`. Preserves `r_m`!
pub(crate) fn emit_muon_ns2_bwd_inplace(
    out: &mut String,
    r_m: &str,
    r_du: &str,
    r_s0: &str,
    r_s1: &str,
    r_s2: &str,
    tag: &str,
) {
    let ns_a_hex = ptx_f32_hex(MUON_NS_A);
    let min_norm_hex = ptx_f32_hex(1e-20);

    // Recompute norm (%f19), inv (%f20), X0 -> r_s0, A0 -> r_s1, B0 -> r_s2, X1 -> r_s0
    emit_frob_norm(out, r_m, &format!("{tag}_fn"));
    let _ = writeln!(out, "\tadd.u32 %r12, {r_m}, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, {r_s0}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
        let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f20;");
        let _ = writeln!(out, "\tst.shared.f32 [%r13+{off}], %f0;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    emit_ns_ab(out, r_s0, r_s1, r_s2, &format!("{tag}_f0"));
    emit_sram_matmul_32_regs(out, r_s0, r_s2, false, &format!("{tag}_x1"));
    let _ = writeln!(out, "\tadd.u32 %r12, {r_s0}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f8, [%r12+{off}];");
        let _ = writeln!(out, "\tfma.rn.f32 %f{r}, %f8, {ns_a_hex}, %f{r};");
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f{r};");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // A1 -> r_s1, B1 -> r_s2, then Reverse Step 1 -> dX1 in r_du!
    emit_ns_ab(out, r_s0, r_s1, r_s2, &format!("{tag}_f1"));
    emit_ns_step_bwd(out, r_s0, r_s1, r_s2, r_du, &format!("{tag}_b1"));

    // Regenerate X0 = M * inv -> r_s0, A0 -> r_s1, B0 -> r_s2, then Reverse Step 0 -> dX0 in r_du!
    let _ = writeln!(out, "\tadd.u32 %r12, {r_m}, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, {r_s0}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
        let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f20;");
        let _ = writeln!(out, "\tst.shared.f32 [%r13+{off}], %f0;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_ns_ab(out, r_s0, r_s1, r_s2, &format!("{tag}_r0"));
    emit_ns_step_bwd(out, r_s0, r_s1, r_s2, r_du, &format!("{tag}_b0"));

    // Reverse Frobenius normalization: dM = inv * dX0 - (<dX0, X0> / max(norm, 1e-20)) * X0
    let _ = writeln!(out, "\tmov.f32 %f0, 0f00000000;");
    let _ = writeln!(out, "\tadd.u32 %r12, {r_du}, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, {r_s0}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f1, [%r12+{off}];");
        let _ = writeln!(out, "\tld.shared.f32 %f2, [%r13+{off}];");
        let _ = writeln!(out, "\tfma.rn.f32 %f0, %f1, %f2, %f0;");
    }
    emit_warp_sum("%f0", "%f1", out);
    let _ = writeln!(out, "\t@!%p0 bra L_FNB_{tag};");
    let _ = writeln!(out, "\tshl.b32 %r14, %r6, 2;");
    let _ = writeln!(out, "\tadd.u32 %r14, %r32, %r14;");
    let _ = writeln!(out, "\tst.shared.f32 [%r14], %f0;");
    let _ = writeln!(out, "L_FNB_{tag}:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r32];");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r32+4];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r32+8];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r32+12];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tmax.f32 %f1, %f19, {min_norm_hex};");
    let _ = writeln!(out, "\tdiv.rn.f32 %f2, %f0, %f1;"); // coeff
    let _ = writeln!(out, "\tneg.f32 %f2, %f2;"); // -coeff
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];"); // dX0
        let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];"); // X0
        let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f20;"); // inv * dX0
        let _ = writeln!(out, "\tfma.rn.f32 %f0, %f2, %f1, %f0;"); // - coeff * X0
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");
}

/// Single-Kernel 4-Warp (`128`-Thread) `46.5 KiB` Static-SRAM Exact Second-Order Bilevel Backward!
/// Grid: `(BH, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_ttt_living_bwd_d32(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let two_hex = ptx_f32_hex(2.0);

    let _ = writeln!(
        out,
        "// Strata M84 Single-Kernel 46.5 KiB SRAM Exact Second-Order Bilevel TTT Backward (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_ttt_living_bwd_d32(");
    let _ = writeln!(out, "\t.param .u64 p_q,");
    let _ = writeln!(out, "\t.param .u64 p_k,");
    let _ = writeln!(out, "\t.param .u64 p_v,");
    let _ = writeln!(out, "\t.param .u64 p_eta,");
    let _ = writeln!(out, "\t.param .u64 p_lambda,");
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
    let _ = writeln!(out, "\t.param .u32 p_opt_mode,");
    let _ = writeln!(out, "\t.param .f32 p_mu,");
    let _ = writeln!(out, "\t.param .u32 p_ckpt_stride");
    let _ = writeln!(out, ") .maxntid 128, 1, 1 {{");

    // 11 * 4096 + 2560 = 47,616 B (46.5 KiB <= 48 KiB static SRAM across sm_75..sm_100a!)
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
    let _ = writeln!(out, "\t.reg .f32 %f<22>;");

    // Load scalar params & geometry
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_bh];");
    let _ = writeln!(out, "\tmov.u32 %r9, %ctaid.x;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r9, %r0;");
    let _ = writeln!(out, "\t@%p0 bra L_TBWD_EXIT;");

    let _ = writeln!(out, "\tld.param.u32 %r1, [p_seq_len];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_b_ttt];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_act_mode];");
    let _ = writeln!(out, "\tld.param.u32 %r4, [p_opt_mode];");
    let _ = writeln!(out, "\tld.param.f32 %f15, [p_mu];");

    let _ = writeln!(out, "\tmov.u32 %r10, %tid.x;");
    let _ = writeln!(out, "\tand.b32 %r5, %r10, 31;");
    let _ = writeln!(out, "\tshr.u32 %r6, %r10, 5;");
    let _ = writeln!(out, "\tsetp.eq.u32 %p0, %r5, 0;"); // lane == 0
    let _ = writeln!(out, "\tsetp.eq.u32 %p1, %r3, 1;"); // is_swiglu
    let _ = writeln!(out, "\tsetp.eq.u32 %p2, %r4, 1;"); // is_muon

    let _ = writeln!(out, "\tshl.b32 %r7, %r6, 8;");
    let _ = writeln!(out, "\tadd.u32 %r7, %r7, %r5;");
    let _ = writeln!(out, "\tshl.b32 %r7, %r7, 2;"); // (warp*256 + lane)*4
    let _ = writeln!(out, "\tshl.b32 %r8, %r6, 5;"); // warp*32

    // SRAM base pointers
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

    // Global offsets: %rd0 = bh*T*128, %rd1 = bh*T*4, %rd2 = ckpt[bh, 0], %rd3 = w_scratch[bh]
    let _ = writeln!(out, "\tmul.wide.u32 %rd1, %r9, %r1;");
    let _ = writeln!(out, "\tshl.b64 %rd0, %rd1, 7;");
    let _ = writeln!(out, "\tshl.b64 %rd1, %rd1, 2;");
    let _ = writeln!(out, "\tadd.u32 %r3, %r1, %r2;");
    let _ = writeln!(out, "\tsub.u32 %r3, %r3, 1;");
    let _ = writeln!(out, "\tdiv.u32 %r3, %r3, %r2;"); // %r3 = n_chunks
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

    // Initialize running adjoints (bw1, bw2, bm1, bm2) from dstate_out (or 0 if p_dstate_out == 0)
    let _ = writeln!(out, "\tld.param.u64 %rd4, [p_dstate_out];");
    let _ = writeln!(out, "\tsetp.ne.u64 %p3, %rd4, 0;");
    let _ = writeln!(out, "\t@%p3 bra L_TBWD_LD_DS;");
    for r_dst in ["%r20", "%r21", "%r22", "%r23"] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_dst}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], {zero_hex};");
        }
    }
    let _ = writeln!(out, "\tbra L_TBWD_DS_DN;");
    let _ = writeln!(out, "L_TBWD_LD_DS:");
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
    let _ = writeln!(out, "L_TBWD_DS_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // =========================================================================
    // REVERSE CHUNK LOOP: c = n_chunks - 1 down to 0
    // =========================================================================
    let _ = writeln!(out, "\tmov.u32 %r4, %r3;"); // c_rem = n_chunks (decremented at loop top)
    let _ = writeln!(out, "L_TBWD_CHUNK:");
    let _ = writeln!(out, "\tsetp.eq.u32 %p4, %r4, 0;");
    let _ = writeln!(out, "\t@%p4 bra L_TBWD_DONE;");
    let _ = writeln!(out, "\tsub.u32 %r4, %r4, 1;"); // c

    // -------------------------------------------------------------------------
    // STEP B0 (Strided Rematerialization): Load ckpt[c / stride] -> (s_w1, s_w2, s_u1, s_u2)
    // and roll forward in pure SRAM across cf = (c/stride)*stride .. c-1 (0 iterations if stride==1!)
    // -------------------------------------------------------------------------
    let _ = writeln!(out, "\tld.param.u32 %r12, [p_ckpt_stride];");
    let _ = writeln!(out, "\tmax.u32 %r12, %r12, 1;");
    let _ = writeln!(out, "\tdiv.u32 %r13, %r4, %r12;"); // sb = c / stride
    let _ = writeln!(out, "\tmul.lo.u32 %r19, %r13, %r12;"); // cf = sb * stride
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

    let _ = writeln!(out, "L_FF_C:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r19, %r4;");
    let _ = writeln!(out, "\t@%p4 bra L_FF_DN;");
    let _ = writeln!(out, "\tmul.lo.u32 %r16, %r19, %r2;"); // t0_ff
    let _ = writeln!(out, "\tadd.u32 %r17, %r16, %r2;");
    let _ = writeln!(out, "\tmin.u32 %r17, %r17, %r1;"); // t1_ff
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
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tmov.u32 %r18, %r16;");
    let _ = writeln!(out, "L_FF_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r18, %r17;");
    let _ = writeln!(out, "\t@%p4 bra L_FF_OPT;");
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
    let _ = writeln!(out, "\t@%p4 bra L_FF_KV_DN;");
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
    let _ = writeln!(out, "L_FF_KV_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_Z1};");
    emit_sram_matvec_32(out, "%r24", "%r31", "%r33", None, None, None, "ffz1");
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_sram_act_fwd(out, "ff");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_H};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D2};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_V};");
    emit_sram_matvec_32(
        out,
        "%r25",
        "%r33",
        "%r34",
        Some("%r31"),
        Some("%f18"),
        Some("%r35"),
        "ffd2",
    );
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_sram_outer_acc_32(out, "%r27", "%r34", "%r33");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_DH};");
    emit_sram_matvec_t_32(out, "%r25", "%r34", "%r35", None, "ffdh");
    emit_sram_act_bwd1(out, OFF_DH, OFF_D1, false, "ffd1");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D1};");
    emit_sram_outer_acc_32(out, "%r26", "%r34", "%r31");
    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "\tbra L_FF_T;");

    let _ = writeln!(out, "L_FF_OPT:");
    let _ = writeln!(out, "\tmul.f32 %f16, %f16, %f18;");
    let _ = writeln!(out, "\tmul.f32 %f17, %f17, %f18;");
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
    let _ = writeln!(out, "\t@%p2 bra L_FF_MUON;");
    let _ = writeln!(out, "\tneg.f32 %f10, %f16;");
    for (r_w, r_m) in [("%r24", "%r28"), ("%r25", "%r29")] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_w}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_m}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f17;");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f10, %f1, %f0;");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tbra L_FF_NEXT;");
    let _ = writeln!(out, "L_FF_MUON:");
    for (r_w, r_m, tag) in [("%r24", "%r28", "ffu1"), ("%r25", "%r29", "ffu2")] {
        emit_muon_ns2_fwd_only(out, r_m, "%r26", "%r27", "%r30", tag);
        let _ = writeln!(out, "\tneg.f32 %f10, %f16;");
        let _ = writeln!(out, "\tadd.u32 %r12, {r_w}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, %r26, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f17;");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f10, %f1, %f0;");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
        let _ = writeln!(out, "\tbar.sync 0;");
    }
    let _ = writeln!(out, "L_FF_NEXT:");
    let _ = writeln!(out, "\tadd.u32 %r19, %r19, 1;");
    let _ = writeln!(out, "\tbra L_FF_C;");

    // Save exact pre-update (W1_c, W2_c) into L1-hot O(1) w_scratch[bh] (%rd3) & zero G1, G2!
    let _ = writeln!(out, "L_FF_DN:");
    let _ = writeln!(out, "\tmul.lo.u32 %r16, %r4, %r2;"); // t0 = c * b_ttt
    let _ = writeln!(out, "\tadd.u32 %r17, %r16, %r2;");
    let _ = writeln!(out, "\tmin.u32 %r17, %r17, %r1;"); // t1 = min(t0 + b_ttt, T)
    let _ = writeln!(out, "\tsub.u32 %r11, %r17, %r16;"); // B_c
    let _ = writeln!(out, "\tcvt.rn.f32.u32 %f18, %r11;");
    let _ = writeln!(out, "\trcp.rn.f32 %f18, %f18;"); // inv_bc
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
    let _ = writeln!(out, "\tmov.f32 %f16, {zero_hex};"); // sum_eta
    let _ = writeln!(out, "\tmov.f32 %f17, {zero_hex};"); // sum_lam
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tmov.u32 %r18, %r16;"); // t = t0..t1-1
    let _ = writeln!(out, "L_B1_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r18, %r17;");
    let _ = writeln!(out, "\t@%p4 bra L_B1_OPT;");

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
    let _ = writeln!(out, "\t@%p4 bra L_B1_KV_DN;");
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
    let _ = writeln!(out, "L_B1_KV_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_Z1};");
    emit_sram_matvec_32(out, "%r24", "%r31", "%r33", None, None, None, "b1z1");
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_sram_act_fwd(out, "b1");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_H};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D2};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_V};");
    emit_sram_matvec_32(
        out,
        "%r25",
        "%r33",
        "%r34",
        Some("%r31"),
        Some("%f18"),
        Some("%r35"),
        "b1d2",
    );
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_sram_outer_acc_32(out, "%r27", "%r34", "%r33"); // G2 += d2 @ h^T
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_DH};");
    emit_sram_matvec_t_32(out, "%r25", "%r34", "%r35", None, "b1dh");
    emit_sram_act_bwd1(out, OFF_DH, OFF_D1, false, "b1d1");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D1};");
    emit_sram_outer_acc_32(out, "%r26", "%r34", "%r31"); // G1 += d1 @ k^T

    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "\tbra L_B1_T;");

    // B1 finalize: M1' = mu*s_u1 + G1 -> s_m1, M2' = mu*s_u2 + G2 -> s_m2!
    let _ = writeln!(out, "L_B1_OPT:");
    let _ = writeln!(out, "\tmul.f32 %f16, %f16, %f18;"); // eta_c
    let _ = writeln!(out, "\tmul.f32 %f17, %f17, %f18;"); // lam_c
    for (r_m_in, r_m_out) in [("%r28", "%r26"), ("%r29", "%r27")] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_m_in}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_m_out}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];"); // M_c from SRAM!
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];"); // G
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f15, %f0, %f1;"); // M' = mu*M + G
            let _ = writeln!(out, "\tst.shared.f32 [%r13+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\t@%p2 bra L_B1_MUON;");
    // SGD-Mom: U = M', W' = lam*W - eta*U
    let _ = writeln!(out, "\tneg.f32 %f10, %f16;");
    for (r_w, r_m, r_u) in [("%r24", "%r26", "%r28"), ("%r25", "%r27", "%r29")] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_w}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_m}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r14, {r_u}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tst.shared.f32 [%r14+{off}], %f1;"); // U = M'
            let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f17;");
            let _ = writeln!(out, "\tfma.rn.f32 %f0, %f10, %f1, %f0;");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;"); // W'
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tbra L_B2_START;");

    // Muon: U1 = NS_2(M1') -> s_u1 (scratch: s_u2, s_tmp), update W1' -> s_w1;
    //       U2 = NS_2(M2') -> s_u2 (scratch: s_w2, s_tmp), reload ckpt.W2 -> compute W2' -> s_w2!
    let _ = writeln!(out, "L_B1_MUON:");
    emit_muon_ns2_fwd_only(out, "%r26", "%r28", "%r29", "%r30", "b1u1");
    let _ = writeln!(out, "\tneg.f32 %f10, %f16;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r24, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r28, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
        let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
        let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f17;");
        let _ = writeln!(out, "\tfma.rn.f32 %f0, %f10, %f1, %f0;");
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    emit_muon_ns2_fwd_only(out, "%r27", "%r29", "%r25", "%r30", "b1u2");
    let _ = writeln!(out, "\tneg.f32 %f10, %f16;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd3, %rd4;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r25, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r29, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd4+{}];", 4096 + off); // ckpt.W2
        let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];"); // U2
        let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f17;");
        let _ = writeln!(out, "\tfma.rn.f32 %f0, %f10, %f1, %f0;");
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;"); // W2'
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // -------------------------------------------------------------------------
    // STEP B2: Reverse Readout on (W1'=s_w1, W2'=s_w2) -> dW1', dW2', dQ
    // -------------------------------------------------------------------------
    let _ = writeln!(out, "L_B2_START:");
    let _ = writeln!(out, "\tmov.u32 %r18, %r16;");
    let _ = writeln!(out, "L_B2_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r18, %r17;");
    let _ = writeln!(out, "\t@%p4 bra L_B3_START;");

    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_B2_Q_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r18, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd0;");
    let _ = writeln!(out, "\tshl.b32 %r13, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r13;");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_q];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_K}], %f0;"); // s_q
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_dout];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd5];");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_V}], %f0;"); // s_dy
    let _ = writeln!(out, "L_B2_Q_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_Z1};");
    emit_sram_matvec_32(out, "%r24", "%r31", "%r33", None, None, None, "b2z1");
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_sram_act_fwd(out, "b2");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_V};"); // dy
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_H};"); // h
    emit_sram_outer_acc_32(out, "%r21", "%r33", "%r34"); // bw2 += dy @ h^T
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_DH};");
    emit_sram_matvec_t_32(out, "%r25", "%r33", "%r35", None, "b2bh"); // bhv = W2'^T @ dy
    emit_sram_act_bwd1(out, OFF_DH, OFF_BZ1, false, "b2bz1");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_BZ1};");
    emit_sram_outer_acc_32(out, "%r20", "%r34", "%r31"); // bw1 += bz1 @ q^T
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_TMPV};");
    emit_sram_matvec_t_32(out, "%r24", "%r34", "%r35", Some("%r33"), "b2dq"); // dq = dy + W1'^T @ bz1

    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_B2_ST_DN;");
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
    let _ = writeln!(out, "L_B2_ST_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "\tbra L_B2_T;");

    // -------------------------------------------------------------------------
    // STEP B3: Reverse W' = lam*W - eta*U -> d_eta, d_lambda, dU1->s_u1, dU2->s_u2, bw *= lam
    // -------------------------------------------------------------------------
    let _ = writeln!(out, "L_B3_START:");
    let _ = writeln!(out, "\tmov.f32 %f10, {zero_hex};"); // partial dlam_c
    let _ = writeln!(out, "\tmov.f32 %f11, {zero_hex};"); // partial deta_c
    let _ = writeln!(out, "\tneg.f32 %f12, %f16;"); // -eta_c
    let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd3, %rd4;");
    for (idx, r_bw, r_u) in [(0u32, "%r20", "%r28"), (1u32, "%r21", "%r29")] {
        let goff = idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_bw}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_u}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];"); // bw
            let _ = writeln!(out, "\tld.global.nc.f32 %f1, [%rd4+{}];", goff + off); // ckpt.W
            let _ = writeln!(out, "\tld.shared.f32 %f2, [%r13+{off}];"); // U
            let _ = writeln!(out, "\tfma.rn.f32 %f10, %f0, %f1, %f10;"); // dlam += bw * W
            let _ = writeln!(out, "\tneg.f32 %f3, %f0;");
            let _ = writeln!(out, "\tfma.rn.f32 %f11, %f3, %f2, %f11;"); // deta -= bw * U
            let _ = writeln!(out, "\tmul.f32 %f4, %f12, %f0;"); // dU = -eta_c * bw
            let _ = writeln!(out, "\tst.shared.f32 [%r13+{off}], %f4;");
            let _ = writeln!(out, "\tmul.f32 %f5, %f0, %f17;"); // bw *= lam_c
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f5;");
        }
    }
    emit_warp_sum("%f10", "%f0", out);
    emit_warp_sum("%f11", "%f0", out);
    let _ = writeln!(out, "\t@!%p0 bra L_B3_RED;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r6, 2;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r32, %r12;");
    let _ = writeln!(out, "\tst.shared.f32 [%r12], %f10;");
    let _ = writeln!(out, "\tst.shared.f32 [%r12+16], %f11;");
    let _ = writeln!(out, "L_B3_RED:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tsetp.ne.u32 %p4, %r10, 0;");
    let _ = writeln!(out, "\t@%p4 bra L_B3_ST_DN;");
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
    let _ = writeln!(out, "\tadd.f32 %f11, %f11, %f0;");
    let _ = writeln!(out, "\tmul.f32 %f11, %f11, %f18;"); // deta_c / B_c
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_deta];");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd1;");
    let _ = writeln!(out, "\tld.param.u64 %rd6, [p_dlambda];");
    let _ = writeln!(out, "\tadd.u64 %rd6, %rd6, %rd1;");
    let _ = writeln!(out, "\tmov.u32 %r18, %r16;");
    let _ = writeln!(out, "L_B3_SCAL_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r18, %r17;");
    let _ = writeln!(out, "\t@%p5 bra L_B3_ST_DN;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r18, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd7, %rd5, %rd4;");
    let _ = writeln!(out, "\tst.global.f32 [%rd7], %f11;");
    let _ = writeln!(out, "\tadd.u64 %rd7, %rd6, %rd4;");
    let _ = writeln!(out, "\tst.global.f32 [%rd7], %f10;");
    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "\tbra L_B3_SCAL_T;");
    let _ = writeln!(out, "L_B3_ST_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // -------------------------------------------------------------------------
    // STEP B4: Reverse Plasticity Transform (Optional Muon NS-2 Bwd!) & Momentum
    // -------------------------------------------------------------------------
    let _ = writeln!(out, "\t@!%p2 bra L_B4_MOM;");
    emit_muon_ns2_bwd_inplace(out, "%r26", "%r28", "%r24", "%r25", "%r30", "m1");
    emit_muon_ns2_bwd_inplace(out, "%r27", "%r29", "%r24", "%r25", "%r30", "m2");

    // bG = bm + dM_ns (stored into s_m1, s_m2!), bm = mu * bG (updated in s_bm1, s_bm2!)
    let _ = writeln!(out, "L_B4_MOM:");
    for (r_bm, r_dm, r_bg) in [("%r22", "%r28", "%r26"), ("%r23", "%r29", "%r27")] {
        let _ = writeln!(out, "\tadd.u32 %r12, {r_bm}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_dm}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r14, {r_bg}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{off}];");
            let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;"); // bG
            let _ = writeln!(out, "\tst.shared.f32 [%r14+{off}], %f0;");
            let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f15;"); // bm_prev = mu * bG
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    // Reload ckpt[c].(W1, W2) into s_w1 (%r24), s_w2 (%r25) for Step B5!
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

    // -------------------------------------------------------------------------
    // STEP B5: Exact Second-Order Hessian-Vector Product Through Inner Backprop!
    // -------------------------------------------------------------------------
    let _ = writeln!(out, "\tmov.u32 %r18, %r16;");
    let _ = writeln!(out, "L_B5_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r18, %r17;");
    let _ = writeln!(out, "\t@%p4 bra L_TBWD_CHUNK;");

    // Load k_t, v_t -> s_k, s_v
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_B5_KV_DN;");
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
    let _ = writeln!(out, "L_B5_KV_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // Recompute inner vectors (z1, h, d2, dh, d1) at checkpoint (W1, W2)
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_Z1};");
    emit_sram_matvec_32(out, "%r24", "%r31", "%r33", None, None, None, "b5z1");
    let _ = writeln!(out, "\tbar.sync 0;");
    emit_sram_act_fwd(out, "b5");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_H};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D2};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_V};");
    emit_sram_matvec_32(
        out,
        "%r25",
        "%r33",
        "%r34",
        Some("%r31"),
        Some("%f18"),
        Some("%r35"),
        "b5d2",
    );
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_DH};");
    emit_sram_matvec_t_32(out, "%r25", "%r34", "%r35", None, "b5dh");
    emit_sram_act_bwd1(out, OFF_DH, OFF_D1, false, "b5d1");

    // Reverse (7): G1 += d1 @ k^T -> bd1 = bG1 @ k, bkt = bG1^T @ d1
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_BD1};");
    emit_sram_matvec_32(out, "%r26", "%r31", "%r33", None, None, None, "b5bd1");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_D1};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_BKT};");
    emit_sram_matvec_t_32(out, "%r26", "%r34", "%r35", None, "b5bkt");

    // Reverse (6): d1 = psi(z1, dh) with EXACT 2nd derivative silu''(z)! -> s_bdh, s_bz1
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_B5_D2ND_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r12;");
    let _ = writeln!(out, "\t@%p1 bra L_B5_D2ND_SWI;");
    // SiLU 2nd order:
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{OFF_Z1}];"); // z
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{OFF_DH}];"); // dh
    let _ = writeln!(out, "\tld.shared.f32 %f2, [%r13+{OFF_BD1}];"); // bd1
    emit_sigmoid("%f3", "%f0", "%f4", out); // s
    let _ = writeln!(out, "\tsub.f32 %f4, {one_hex}, %f3;"); // 1 - s
    let _ = writeln!(out, "\tfma.rn.f32 %f5, %f0, %f4, {one_hex};"); // 1 + z*(1-s)
    let _ = writeln!(out, "\tmul.f32 %f5, %f3, %f5;"); // sp = silu'(z)
    let _ = writeln!(out, "\tadd.f32 %f6, %f3, %f3;"); // 2*s
    let _ = writeln!(out, "\tsub.f32 %f6, {one_hex}, %f6;"); // 1 - 2*s
    let _ = writeln!(out, "\tfma.rn.f32 %f6, %f0, %f6, {two_hex};"); // 2 + z*(1-2*s)
    let _ = writeln!(out, "\tmul.f32 %f7, %f3, %f4;"); // s*(1-s)
    let _ = writeln!(out, "\tmul.f32 %f7, %f7, %f6;"); // spp = silu''(z)
    let _ = writeln!(out, "\tmul.f32 %f8, %f2, %f5;"); // bdh = bd1 * sp
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_BDH}], %f8;");
    let _ = writeln!(out, "\tmul.f32 %f9, %f2, %f1;"); // bd1 * dh
    let _ = writeln!(out, "\tmul.f32 %f9, %f9, %f7;"); // bz1 = bd1 * dh * spp
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_BZ1}], %f9;");
    let _ = writeln!(out, "\tbra L_B5_D2ND_DN;");
    // SwiGLU 2nd order (threads 16..31 zero bdh[16..31]; threads 0..15 write bdh[i], bz1[i], bz1[i+16]):
    let _ = writeln!(out, "L_B5_D2ND_SWI:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r10, 16;");
    let _ = writeln!(out, "\t@!%p5 bra L_B5_SWI_LO;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_BDH}], {zero_hex};");
    let _ = writeln!(out, "\tbra L_B5_D2ND_DN;");
    let _ = writeln!(out, "L_B5_SWI_LO:");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{OFF_Z1}];"); // gate = z1[i]
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{}];", OFF_Z1 + 64); // u = z1[i+16]
    let _ = writeln!(out, "\tld.shared.f32 %f2, [%r13+{OFF_DH}];"); // dh[i]
    let _ = writeln!(out, "\tld.shared.f32 %f8, [%r13+{OFF_BD1}];"); // bd1[i]
    let _ = writeln!(out, "\tld.shared.f32 %f9, [%r13+{}];", OFF_BD1 + 64); // bd1[i+16]
    emit_sigmoid("%f3", "%f0", "%f4", out); // s
    let _ = writeln!(out, "\tmul.f32 %f10, %f0, %f3;"); // sg = silu(gate)
    let _ = writeln!(out, "\tsub.f32 %f4, {one_hex}, %f3;"); // 1 - s
    let _ = writeln!(out, "\tfma.rn.f32 %f5, %f0, %f4, {one_hex};");
    let _ = writeln!(out, "\tmul.f32 %f5, %f3, %f5;"); // sp = silu'(gate)
    let _ = writeln!(out, "\tadd.f32 %f6, %f3, %f3;");
    let _ = writeln!(out, "\tsub.f32 %f6, {one_hex}, %f6;");
    let _ = writeln!(out, "\tfma.rn.f32 %f6, %f0, %f6, {two_hex};");
    let _ = writeln!(out, "\tmul.f32 %f7, %f3, %f4;");
    let _ = writeln!(out, "\tmul.f32 %f7, %f7, %f6;"); // spp = silu''(gate)
    // bdh[i] = bd1[i] * u * sp + bd1[i+16] * sg
    let _ = writeln!(out, "\tmul.f32 %f11, %f8, %f1;");
    let _ = writeln!(out, "\tmul.f32 %f11, %f11, %f5;");
    let _ = writeln!(out, "\tfma.rn.f32 %f11, %f9, %f10, %f11;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_BDH}], %f11;");
    // bz1[i+16] = bd1[i] * dh[i] * sp
    let _ = writeln!(out, "\tmul.f32 %f12, %f8, %f2;"); // bd1[i] * dh[i]
    let _ = writeln!(out, "\tmul.f32 %f13, %f12, %f5;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{}], %f13;", OFF_BZ1 + 64);
    // bz1[i] = bd1[i] * dh[i] * u * spp + bd1[i+16] * dh[i] * sp
    let _ = writeln!(out, "\tmul.f32 %f12, %f12, %f1;"); // bd1[i] * dh[i] * u
    let _ = writeln!(out, "\tmul.f32 %f12, %f12, %f7;"); // * spp
    let _ = writeln!(out, "\tmul.f32 %f14, %f9, %f2;"); // bd1[i+16] * dh[i]
    let _ = writeln!(out, "\tfma.rn.f32 %f12, %f14, %f5, %f12;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13+{OFF_BZ1}], %f12;");
    let _ = writeln!(out, "L_B5_D2ND_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // Reverse (5): dh = W2^T @ d2 -> bw2 += d2 @ bdh^T, bd2_5 = W2 @ bdh
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_D2};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_BDH};");
    emit_sram_outer_acc_32(out, "%r21", "%r33", "%r34");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_BD2};");
    emit_sram_matvec_32(out, "%r25", "%r34", "%r35", None, None, None, "b5bd25");
    let _ = writeln!(out, "\tbar.sync 0;");

    // Reverse (4): G2 += d2 @ h^T -> bd2_4 = bG2 @ h -> s_tmpv, bhv = bG2^T @ d2 -> s_bhv
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_H};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_TMPV};");
    emit_sram_matvec_32(out, "%r27", "%r33", "%r34", None, None, None, "b5bd24");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_D2};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_BHV};");
    emit_sram_matvec_t_32(out, "%r27", "%r33", "%r35", None, "b5bhv");

    // Reverse (3): bd2_scaled = (bd2_5 + bd2_4) * inv_bc; dv = -bd2_scaled; bkt += bd2_scaled
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_B5_DV_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r31, %r12;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13+{OFF_BD2}];");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+{OFF_TMPV}];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f18;"); // bd2_scaled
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
    let _ = writeln!(out, "L_B5_DV_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // bw2 += bd2_scaled @ h^T; bhv += W2^T @ bd2_scaled
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_BD2};");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_H};");
    emit_sram_outer_acc_32(out, "%r21", "%r33", "%r34");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_BHV};");
    emit_sram_matvec_t_32(out, "%r25", "%r33", "%r35", Some("%r35"), "b5bh2");

    // Reverse (2): bz1 += act'(z1) * bhv
    emit_sram_act_bwd1(out, OFF_BHV, OFF_BZ1, true, "b5bz1");

    // Reverse (1): bw1 += bz1 @ k^T; dk = bkt + W1^T @ bz1
    let _ = writeln!(out, "\tadd.u32 %r33, %r31, {OFF_BZ1};");
    emit_sram_outer_acc_32(out, "%r20", "%r33", "%r31");
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, {OFF_BKT};");
    let _ = writeln!(out, "\tadd.u32 %r35, %r31, {OFF_TMPV};");
    emit_sram_matvec_t_32(out, "%r24", "%r33", "%r35", Some("%r34"), "b5dk");

    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_B5_DK_DN;");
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
    let _ = writeln!(out, "L_B5_DK_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "\tbra L_B5_T;");

    // =========================================================================
    // WRITE FINAL dState_in = (bw1, bw2, bm1, bm2) TO HBM
    // =========================================================================
    let _ = writeln!(out, "L_TBWD_DONE:");
    let _ = writeln!(out, "\tld.param.u64 %rd4, [p_dstate_in];");
    let _ = writeln!(out, "\tsetp.eq.u64 %p4, %rd4, 0;");
    let _ = writeln!(out, "\t@%p4 bra L_TBWD_EXIT;");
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

    let _ = writeln!(out, "L_TBWD_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emit_ttt_bwd_ptx_valid_all_6_targets() {
        for target in [
            PtxTarget::Sm75,
            PtxTarget::Sm80,
            PtxTarget::Sm89,
            PtxTarget::Sm90,
            PtxTarget::Sm90a,
            PtxTarget::Sm100a,
        ] {
            let ptx = emit_ttt_bwd_only_ptx(target).expect("M84 TTT Bwd PTX must verify");
            assert!(ptx.contains("strata_rt_ttt_living_bwd_d32"));
            assert!(ptx.contains(".shared .align 16 .f32 s_bw1[1024]"));
            assert!(ptx.contains(".shared .align 16 .f32 s_vec[640]"));
        }
    }
}
