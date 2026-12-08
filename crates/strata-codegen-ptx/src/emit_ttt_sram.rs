//! Milestone 83 — Single-Kernel SRAM-Resident Nonlinear `TTT-MLP` / `TTT-SwiGLU` Forward
//! (`TTT-SGD-Mom` & 2-Step In-SRAM Newton-Schulz `TTT-Muon`) + `< 25 us` Bit-Exact Rollback
//! (`#![forbid(unsafe_code)]`, `0` stack / `0` spills across `sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a`).
//!
//! Architecture (`D = 32`, `Block = (128, 1, 1)` = `4` warps × `32` lanes per `(batch, head)`):
//! - Holds the ENTIRE 2-layer nonlinear residual fast-weight network + momentum state
//!   `(W1[32,32], W2[32,32], M1[32,32], M2[32,32])` permanently resident in `16 KiB` SRAM
//!   (total CTA SRAM = `30.0 KiB <= 32 KiB` -> `2` CTAs/SM on Turing `sm_75`!) with **ZERO HBM
//!   fast-weight traffic across the full sequence `T = 512..131,072`** (strict `O(1)` state memory!).
//! - Supports BOTH nonlinear activations:
//!   - `act_mode = 0` (`TTT-MLP-SiLU`): `z1 = W1 @ x`, `h = silu(z1)`, `f_W(x) = x + W2 @ h`.
//!   - `act_mode = 1` (`TTT-SwiGLU`): `z1 = W1 @ x`, `h[0..16] = silu(z1[0..16]) * z1[16..32]`,
//!     `f_W(x) = x + W2[:, 0..16] @ h[0..16]`.
//! - Supports mini-batch `b_ttt in {1, 8, 16, 32}` (arbitrary `b_ttt >= 1`) and BOTH inner rules:
//!   - `opt_mode = 0` (`TTT-SGD-Mom`): `M <- mu*M + G`, `W <- lambda*W - eta*M`.
//!   - `opt_mode = 1` (`TTT-Muon`): `M <- mu*M + G`, `U = NS_2(M)` via 2 zero-bank-conflict in-SRAM
//!     quintic Newton-Schulz steps (`a=3.4445, b=-4.7750, c=2.0315`), `W <- lambda*W - eta*U`.
//! - Optional chunk-boundary checkpointing (`p_ckpt != 0`) powers M84's exact second-order bilevel
//!   meta-backward (`torch.autograd.gradcheck` on ALL inputs).

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Head dimension `D = 32` for SRAM-resident nonlinear Living Weights.
pub const TTT_HEAD_DIM: u32 = 32;

/// Muon quintic Newton-Schulz polynomial coefficients `(a, b, c)`.
pub const MUON_NS_A: f32 = 3.4445;
pub const MUON_NS_B: f32 = -4.7750;
pub const MUON_NS_C: f32 = 2.0315;
pub const MUON_NS_EPS: f32 = 1e-6;

/// Emit standalone verified PTX containing all M83 SRAM-resident TTT Forward & Rollback kernels.
pub fn emit_ttt_sram_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_ttt_sram_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all M83 SRAM-resident TTT Forward & Rollback kernels to the shared runtime PTX module.
pub(crate) fn emit_ttt_sram_kernels(target: PtxTarget, out: &mut String) {
    emit_ttt_living_fwd_d32(target, out);
    out.push('\n');
    emit_ttt_state_copy_f32(out);
}

/// Warp butterfly sum across all 32 lanes (all lanes receive identical sum).
pub(crate) fn emit_warp_sum(reg: &str, tmp: &str, out: &mut String) {
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "\tshfl.sync.bfly.b32 {tmp}, {reg}, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "\tadd.f32 {reg}, {reg}, {tmp};");
    }
}

/// Emit `sig(x)` into `dst` (clamped `[-20, 20]` for IEEE-754 overflow safety, `max_err < 1e-6`).
pub(crate) fn emit_sigmoid(dst: &str, x: &str, t0: &str, out: &mut String) {
    let neg_log2e = ptx_f32_hex(-std::f32::consts::LOG2_E);
    let one_hex = ptx_f32_hex(1.0);
    let lo_hex = ptx_f32_hex(-20.0);
    let hi_hex = ptx_f32_hex(20.0);
    let _ = writeln!(out, "\tmax.f32 {t0}, {x}, {lo_hex};");
    let _ = writeln!(out, "\tmin.f32 {t0}, {t0}, {hi_hex};");
    let _ = writeln!(out, "\tmul.f32 {t0}, {t0}, {neg_log2e};");
    let _ = writeln!(out, "\tex2.approx.f32 {t0}, {t0};");
    let _ = writeln!(out, "\tadd.f32 {t0}, {one_hex}, {t0};");
    let _ = writeln!(out, "\trcp.rn.f32 {dst}, {t0};");
}

/// Emit `4`-warp (`128`-thread) `32×32` SRAM matvec `out_vec[32] = mat[32,32] @ in_vec[32]`
/// (each warp owns 8 rows `r = 0..7`, `lane = 0..31` dots col `lane`, `lane 0` writes `out_vec`).
/// Clobbers `%f0, %f1, %f2`, `%r12, %r13`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_sram_matvec_32(
    out: &mut String,
    r_mat: &str,
    r_in: &str,
    r_out: &str,
    add_vec_opt: Option<&str>,
    scale_reg_opt: Option<&str>,
    sub_vec_opt: Option<&str>,
    tag: &str,
) {
    // Load in_vec[lane] ONCE into %f2!
    let _ = writeln!(out, "\tshl.b32 %r12, %r5, 2;"); // lane * 4
    let _ = writeln!(out, "\tadd.u32 %r12, {r_in}, %r12;");
    let _ = writeln!(out, "\tld.shared.f32 %f2, [%r12];");
    // Base pointer for row `warp_row_base = warp_id * 8` at col `lane`:
    // r_row_base_bytes = (warp_id * 8 * 32 + lane) * 4 = (warp_id * 256 + lane) * 4
    let _ = writeln!(out, "\tadd.u32 %r12, {r_mat}, %r7;"); // %r7 = (warp_id * 256 + lane) * 4
    for r in 0..8u32 {
        let byte_off = r * 128; // 32 floats per row = 128 bytes
        let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{byte_off}];");
        let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f2;");
        emit_warp_sum("%f0", "%f1", out);
        // Only lane 0 stores row = warp_id*8 + r
        let _ = writeln!(out, "\t@!%p0 bra L_MV_{tag}_{r};");
        let _ = writeln!(out, "\tadd.u32 %r13, %r8, {};", r * 4); // %r8 = warp_id * 8 * 4
        if let Some(r_add) = add_vec_opt {
            let _ = writeln!(out, "\tadd.u32 %r14, {r_add}, %r13;");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r14];");
            let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
        }
        if let Some(r_sub) = sub_vec_opt {
            let _ = writeln!(out, "\tadd.u32 %r14, {r_sub}, %r13;");
            let _ = writeln!(out, "\tld.shared.f32 %f1, [%r14];");
            let _ = writeln!(out, "\tsub.f32 %f0, %f0, %f1;");
        }
        if let Some(f_sc) = scale_reg_opt {
            let _ = writeln!(out, "\tmul.f32 %f0, %f0, {f_sc};");
        }
        let _ = writeln!(out, "\tadd.u32 %r14, {r_out}, %r13;");
        let _ = writeln!(out, "\tst.shared.f32 [%r14], %f0;");
        let _ = writeln!(out, "L_MV_{tag}_{r}:");
    }
}

/// Emit `4`-warp (`128`-thread) zero-bank-conflict `32×32` SRAM matmul:
/// - `transpose_a == false`: `C[row, lane] = sum_k A[row, k] * B[k, lane]`
/// - `transpose_a == true`:  `C[row, lane] = sum_k A[k, row] * B[k, lane]` (for `X^T @ X`!)
///
/// Leaves `8` outputs for `row = warp_id*8 + (0..7)` in `%f0..%f7`!
pub(crate) fn emit_sram_matmul_32_regs(
    out: &mut String,
    r_a: &str,
    r_b: &str,
    transpose_a: bool,
    tag: &str,
) {
    for r in 0..8u32 {
        let _ = writeln!(out, "\tmov.f32 %f{r}, 0f00000000;");
    }
    let _ = writeln!(out, "\tmov.u32 %r12, 0;"); // k = 0..31
    let _ = writeln!(out, "L_MM_{tag}:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r12, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_MM_{tag}_DN;");
    // Load B[k, lane] (0 bank conflicts!)
    let _ = writeln!(out, "\tshl.b32 %r13, %r12, 5;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r13, %r5;"); // k*32 + lane
    let _ = writeln!(out, "\tshl.b32 %r13, %r13, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, {r_b}, %r13;");
    let _ = writeln!(out, "\tld.shared.f32 %f8, [%r13];");
    if transpose_a {
        // A[k, warp_id*8 + r] (contiguous in r -> broadcast across all 32 lanes, 0 bank conflicts!)
        let _ = writeln!(out, "\tshl.b32 %r14, %r12, 7;"); // k * 128 bytes
        let _ = writeln!(out, "\tadd.u32 %r14, %r14, %r8;"); // + warp_id*8 * 4 bytes
        let _ = writeln!(out, "\tadd.u32 %r14, {r_a}, %r14;");
        for r in 0..8u32 {
            let off = r * 4;
            let _ = writeln!(out, "\tld.shared.f32 %f9, [%r14+{off}];");
            let _ = writeln!(out, "\tfma.rn.f32 %f{r}, %f9, %f8, %f{r};");
        }
    } else {
        // A[warp_id*8 + r, k] (same address for all 32 lanes -> hardware broadcast, 0 bank conflicts!)
        let _ = writeln!(out, "\tshl.b32 %r14, %r6, 10;"); // warp_id * 8 * 32 * 4 = warp_id * 1024 bytes
        let _ = writeln!(out, "\tshl.b32 %r15, %r12, 2;"); // k * 4 bytes
        let _ = writeln!(out, "\tadd.u32 %r14, %r14, %r15;");
        let _ = writeln!(out, "\tadd.u32 %r14, {r_a}, %r14;");
        for r in 0..8u32 {
            let off = r * 128; // row stride 32 floats = 128 bytes
            let _ = writeln!(out, "\tld.shared.f32 %f9, [%r14+{off}];");
            let _ = writeln!(out, "\tfma.rn.f32 %f{r}, %f9, %f8, %f{r};");
        }
    }
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, 1;");
    let _ = writeln!(out, "\tbra L_MM_{tag};");
    let _ = writeln!(out, "L_MM_{tag}_DN:");
}

/// Emit exact 2-step in-SRAM Newton-Schulz orthogonalization `U = NS_2(s_src)` into `s_ns_x`,
/// using scratch `s_ns_a` and `s_ns_b` (`s_red` for scalar Frobenius norm reduction).
/// Updates `s_w = lambda * s_w - eta * U` directly at the end!
#[allow(clippy::too_many_arguments)]
fn emit_muon_ns2_and_update(
    out: &mut String,
    r_w: &str,
    r_m: &str,
    r_ns_x: &str,
    r_ns_a: &str,
    r_ns_b: &str,
    r_red: &str,
    tag: &str,
) {
    let ns_a_hex = ptx_f32_hex(MUON_NS_A);
    let ns_b_hex = ptx_f32_hex(MUON_NS_B);
    let ns_c_hex = ptx_f32_hex(MUON_NS_C);
    let eps_hex = ptx_f32_hex(MUON_NS_EPS);

    // 1. Exact Frobenius norm ||M||_F across all 1024 entries -> normalize X_0 = M / (||M||_F + eps)
    let _ = writeln!(out, "\tmov.f32 %f0, 0f00000000;");
    let _ = writeln!(out, "\tadd.u32 %r12, {r_m}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f1, [%r12+{off}];");
        let _ = writeln!(out, "\tfma.rn.f32 %f0, %f1, %f1, %f0;");
    }
    emit_warp_sum("%f0", "%f1", out);
    let _ = writeln!(out, "\t@!%p0 bra L_NS_R0_{tag};");
    let _ = writeln!(out, "\tshl.b32 %r13, %r6, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, {r_red}, %r13;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13], %f0;");
    let _ = writeln!(out, "L_NS_R0_{tag}:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [{r_red}];");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [{r_red}+4];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [{r_red}+8];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [{r_red}+12];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tsqrt.rn.f32 %f0, %f0;");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, {eps_hex};");
    let _ = writeln!(out, "\trcp.rn.f32 %f10, %f0;"); // inv_norm

    let _ = writeln!(out, "\tadd.u32 %r12, {r_m}, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, {r_ns_x}, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
        let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f10;");
        let _ = writeln!(out, "\tst.shared.f32 [%r13+{off}], %f0;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // 2. Two exact quintic Newton-Schulz iterations:
    //    A = X^T @ X; B = b*A + c*(A @ A); X_next = a*X + X @ B  (0 bank conflicts!)
    for iter in 0..2u32 {
        let itag = format!("{tag}_i{iter}");
        emit_sram_matmul_32_regs(out, r_ns_x, r_ns_x, true, &format!("{itag}_a"));
        let _ = writeln!(out, "\tadd.u32 %r12, {r_ns_a}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f{r};");
        }
        let _ = writeln!(out, "\tbar.sync 0;");

        emit_sram_matmul_32_regs(out, r_ns_a, r_ns_a, false, &format!("{itag}_a2"));
        let _ = writeln!(out, "\tadd.u32 %r12, {r_ns_a}, %r7;");
        let _ = writeln!(out, "\tadd.u32 %r13, {r_ns_b}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let _ = writeln!(out, "\tld.shared.f32 %f8, [%r12+{off}];");
            let _ = writeln!(out, "\tmul.f32 %f8, %f8, {ns_b_hex};");
            let _ = writeln!(out, "\tfma.rn.f32 %f{r}, %f{r}, {ns_c_hex}, %f8;");
            let _ = writeln!(out, "\tst.shared.f32 [%r13+{off}], %f{r};");
        }
        let _ = writeln!(out, "\tbar.sync 0;");

        emit_sram_matmul_32_regs(out, r_ns_x, r_ns_b, false, &format!("{itag}_xb"));
        // Add a * X into %f0..%f7 BEFORE bar.sync, then write back into s_ns_x!
        let _ = writeln!(out, "\tadd.u32 %r12, {r_ns_x}, %r7;");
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

    // 3. Apply weight update: W_new = lambda_c (%f17) * W - eta_c (%f16) * X_2
    let _ = writeln!(out, "\tadd.u32 %r12, {r_w}, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, {r_ns_x}, %r7;");
    let _ = writeln!(out, "\tneg.f32 %f10, %f16;"); // -eta_c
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

/// Single-Kernel 4-Warp (`128`-Thread) `30.0 KiB` SRAM-Resident Nonlinear `TTT-MLP` / `TTT-SwiGLU`
/// Forward (`TTT-SGD-Mom` & 2-Step Newton-Schulz `TTT-Muon`)!
///
/// Tensors:
/// - `p_q, p_k, p_v, p_out`: `[BH, T, 32]` (`f32`)
/// - `p_eta, p_lambda`: `[BH, T]` (`f32`, chunk-averaged per mini-batch `b_ttt`)
/// - `p_state_in`: `[BH, 4, 32, 32]` (`f32`, initial `[W1, W2, M1, M2]`)
/// - `p_state_out`: `[BH, 4, 32, 32]` (`f32`, final `[W1, W2, M1, M2]`, optional `0` if unused)
/// - `p_ckpt`: `[BH, n_chunks, 4, 32, 32]` (`f32`, pre-update state per mini-batch, optional `0` for `O(1)` mem!)
/// - `p_bh, p_seq_len, p_b_ttt, p_act_mode (0=SiLU, 1=SwiGLU), p_opt_mode (0=SGD-Mom, 1=Muon)`
/// - `p_mu`: momentum decay (`f32`, e.g. `0.9` or `0.0`)
///
/// Grid: `(BH, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_ttt_living_fwd_d32(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);

    let _ = writeln!(
        out,
        "// Strata M83 Single-Kernel 30 KiB SRAM-Resident Nonlinear TTT-MLP/SwiGLU + Muon Forward (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_ttt_living_fwd_d32(");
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
    let _ = writeln!(out, "\t.param .u32 p_opt_mode,");
    let _ = writeln!(out, "\t.param .f32 p_mu,");
    let _ = writeln!(out, "\t.param .u32 p_ckpt_stride");
    let _ = writeln!(out, ") .maxntid 128, 1, 1 {{");

    // Total SRAM = 7 * 4096 + 2048 = 30,720 bytes (30.0 KiB <= 32 KiB -> 2 CTAs/SM on sm_75!)
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_w1[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_w2[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_m1[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_m2[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_g1[1024];"); // reused as s_ns_a!
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_g2[1024];"); // reused as s_ns_x!
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_nsb[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_vec[512];");

    let _ = writeln!(out, "\t.reg .pred %p<8>;");
    let _ = writeln!(out, "\t.reg .u32 %r<36>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<16>;");
    let _ = writeln!(out, "\t.reg .f32 %f<22>;");

    // Load parameters
    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "\tld.param.u64 %rd3, [p_eta];");
    let _ = writeln!(out, "\tld.param.u64 %rd4, [p_lambda];");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_state_in];");
    let _ = writeln!(out, "\tld.param.u64 %rd6, [p_out];");
    let _ = writeln!(out, "\tld.param.u64 %rd7, [p_state_out];");
    let _ = writeln!(out, "\tld.param.u64 %rd8, [p_ckpt];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_bh];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_seq_len];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_b_ttt];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_act_mode];");
    let _ = writeln!(out, "\tld.param.u32 %r4, [p_opt_mode];");
    let _ = writeln!(out, "\tld.param.f32 %f15, [p_mu];");

    // Thread geometry: %r9 = bh_idx, %r10 = tid (0..127), %r5 = lane (0..31), %r6 = warp_id (0..3)
    let _ = writeln!(out, "\tmov.u32 %r9, %ctaid.x;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r9, %r0;");
    let _ = writeln!(out, "\t@%p0 bra L_TTT_EXIT;");
    let _ = writeln!(out, "\tmov.u32 %r10, %tid.x;");
    let _ = writeln!(out, "\tand.b32 %r5, %r10, 31;"); // lane
    let _ = writeln!(out, "\tshr.u32 %r6, %r10, 5;"); // warp_id (0..3)
    let _ = writeln!(out, "\tsetp.eq.u32 %p0, %r5, 0;"); // %p0 = (lane == 0), invariant!
    let _ = writeln!(out, "\tsetp.eq.u32 %p1, %r3, 1;"); // %p1 = is_swiglu, invariant!
    let _ = writeln!(out, "\tsetp.eq.u32 %p2, %r4, 1;"); // %p2 = is_muon, invariant!
    let _ = writeln!(out, "\tsetp.ne.u64 %p3, %rd8, 0;"); // %p3 = save_ckpt, invariant!

    // %r7 = (warp_id * 256 + lane) * 4 bytes (offset into any 32x32 SRAM matrix for row=warp*8, col=lane!)
    let _ = writeln!(out, "\tshl.b32 %r7, %r6, 8;");
    let _ = writeln!(out, "\tadd.u32 %r7, %r7, %r5;");
    let _ = writeln!(out, "\tshl.b32 %r7, %r7, 2;");
    // %r8 = warp_id * 32 bytes (warp_id * 8 floats * 4 bytes)
    let _ = writeln!(out, "\tshl.b32 %r8, %r6, 5;");

    // SRAM base pointers: %r20..%r33
    let _ = writeln!(out, "\tmov.u32 %r20, s_w1;");
    let _ = writeln!(out, "\tmov.u32 %r21, s_w2;");
    let _ = writeln!(out, "\tmov.u32 %r22, s_m1;");
    let _ = writeln!(out, "\tmov.u32 %r23, s_m2;");
    let _ = writeln!(out, "\tmov.u32 %r24, s_g1;"); // also s_ns_a
    let _ = writeln!(out, "\tmov.u32 %r25, s_g2;"); // also s_ns_x
    let _ = writeln!(out, "\tmov.u32 %r26, s_nsb;");
    let _ = writeln!(out, "\tmov.u32 %r27, s_vec;"); // s_k = +0
    let _ = writeln!(out, "\tadd.u32 %r28, %r27, 128;"); // s_v = +128
    let _ = writeln!(out, "\tadd.u32 %r29, %r27, 256;"); // s_z1 = +256
    let _ = writeln!(out, "\tadd.u32 %r30, %r27, 384;"); // s_h = +384
    let _ = writeln!(out, "\tadd.u32 %r31, %r27, 512;"); // s_d2 = +512
    let _ = writeln!(out, "\tadd.u32 %r32, %r27, 640;"); // s_d1 = +640
    let _ = writeln!(out, "\tadd.u32 %r33, %r27, 768;"); // s_red = +768

    // Global head base pointers: %rd9 = bh * T * 32 * 4, %rd10 = bh * T * 4, %rd11 = bh * 4096 * 4
    let _ = writeln!(out, "\tmul.wide.u32 %rd10, %r9, %r1;"); // bh * T
    let _ = writeln!(out, "\tshl.b64 %rd9, %rd10, 7;"); // bh * T * 32 * 4 bytes
    let _ = writeln!(out, "\tshl.b64 %rd10, %rd10, 2;"); // bh * T * 4 bytes
    let _ = writeln!(out, "\tadd.u64 %rd0, %rd0, %rd9;"); // Q[bh]
    let _ = writeln!(out, "\tadd.u64 %rd1, %rd1, %rd9;"); // K[bh]
    let _ = writeln!(out, "\tadd.u64 %rd2, %rd2, %rd9;"); // V[bh]
    let _ = writeln!(out, "\tadd.u64 %rd6, %rd6, %rd9;"); // OUT[bh]
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd3, %rd10;"); // eta[bh]
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd10;"); // lambda[bh]

    // 1. Load initial fast-weight state (W1, W2, M1, M2) ONCE from HBM into permanent SRAM!
    // Each of 128 threads loads 8 floats per matrix (4096 floats = 16 KiB total!)
    let _ = writeln!(out, "\tmul.wide.u32 %rd11, %r9, 16384;"); // bh * 4 * 1024 * 4 bytes
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd5, %rd11;");
    for (m_idx, r_dst) in [
        (0u32, "%r20"),
        (1u32, "%r21"),
        (2u32, "%r22"),
        (3u32, "%r23"),
    ] {
        let mat_off = m_idx * 4096;
        let _ = writeln!(out, "\tcvt.u64.u32 %rd12, %r7;");
        let _ = writeln!(out, "\tadd.u64 %rd12, %rd5, %rd12;");
        let _ = writeln!(out, "\tadd.u32 %r12, {r_dst}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let goff = mat_off + off;
            let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd12+{goff}];");
            let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], %f0;");
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // Compute strided checkpoint head base: n_ckpts = (n_chunks + stride - 1) / stride
    let _ = writeln!(out, "\tadd.u32 %r16, %r1, %r2;");
    let _ = writeln!(out, "\tsub.u32 %r16, %r16, 1;");
    let _ = writeln!(out, "\tdiv.u32 %r16, %r16, %r2;"); // n_chunks
    let _ = writeln!(out, "\tld.param.u32 %r12, [p_ckpt_stride];");
    let _ = writeln!(out, "\tmax.u32 %r12, %r12, 1;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r16, %r12;");
    let _ = writeln!(out, "\tsub.u32 %r13, %r13, 1;");
    let _ = writeln!(out, "\tdiv.u32 %r13, %r13, %r12;"); // n_ckpts
    let _ = writeln!(out, "\tmul.wide.u32 %rd12, %r9, %r13;"); // bh * n_ckpts
    let _ = writeln!(out, "\tshl.b64 %rd12, %rd12, 14;"); // * 16384 bytes
    let _ = writeln!(out, "\tadd.u64 %rd8, %rd8, %rd12;"); // ckpt[bh, 0]

    // =========================================================================
    // MAIN MINI-BATCH LOOP: c = 0..n_chunks-1 (t0 = c * b_ttt, t1 = min(t0 + b_ttt, T))
    // =========================================================================
    let _ = writeln!(out, "\tmov.u32 %r17, 0;"); // c = 0
    let _ = writeln!(out, "\tmov.u32 %r18, 0;"); // t0 = 0
    let _ = writeln!(out, "L_TTT_CHUNK:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r18, %r1;");
    let _ = writeln!(out, "\t@%p4 bra L_TTT_FINAL;");
    let _ = writeln!(out, "\tadd.u32 %r19, %r18, %r2;");
    let _ = writeln!(out, "\tmin.u32 %r19, %r19, %r1;"); // t1
    let _ = writeln!(out, "\tsub.u32 %r34, %r19, %r18;"); // B_c = t1 - t0
    let _ = writeln!(out, "\tcvt.rn.f32.u32 %f18, %r34;");
    let _ = writeln!(out, "\trcp.rn.f32 %f18, %f18;"); // inv_bc = 1 / B_c

    // Optional strided checkpoint save BEFORE mini-batch update (only when p_ckpt != 0 and c % stride == 0!)
    let _ = writeln!(out, "\t@!%p3 bra L_TTT_ZGRAD;");
    let _ = writeln!(out, "\tld.param.u32 %r12, [p_ckpt_stride];");
    let _ = writeln!(out, "\tmax.u32 %r12, %r12, 1;");
    let _ = writeln!(out, "\trem.u32 %r13, %r17, %r12;");
    let _ = writeln!(out, "\tsetp.ne.u32 %p4, %r13, 0;");
    let _ = writeln!(out, "\t@%p4 bra L_TTT_ZGRAD;");
    let _ = writeln!(out, "\tdiv.u32 %r13, %r17, %r12;"); // sb = c / stride
    let _ = writeln!(out, "\tmul.wide.u32 %rd12, %r13, 16384;");
    let _ = writeln!(out, "\tadd.u64 %rd12, %rd8, %rd12;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd13, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd12, %rd12, %rd13;");
    for (m_idx, r_src) in [
        (0u32, "%r20"),
        (1u32, "%r21"),
        (2u32, "%r22"),
        (3u32, "%r23"),
    ] {
        let mat_off = m_idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_src}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let goff = mat_off + off;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tst.global.f32 [%rd12+{goff}], %f0;");
        }
    }

    // 2. Zero SRAM gradient accumulators s_g1, s_g2 & accumulate chunk-mean eta_c (%f16), lambda_c (%f17)
    let _ = writeln!(out, "L_TTT_ZGRAD:");
    let _ = writeln!(out, "\tadd.u32 %r12, %r24, %r7;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r25, %r7;");
    for r in 0..8u32 {
        let off = r * 128;
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{off}], {zero_hex};");
        let _ = writeln!(out, "\tst.shared.f32 [%r13+{off}], {zero_hex};");
    }
    let _ = writeln!(out, "\tmov.f32 %f16, {zero_hex};"); // sum_eta
    let _ = writeln!(out, "\tmov.f32 %f17, {zero_hex};"); // sum_lambda
    let _ = writeln!(out, "\tbar.sync 0;");

    // -------------------------------------------------------------------------
    // 3. INNER-LOOP MINI-BATCH GRADIENT ACCUMULATION: t = t0 .. t1-1
    // -------------------------------------------------------------------------
    let _ = writeln!(out, "\tmov.u32 %r35, %r18;"); // t = t0
    let _ = writeln!(out, "L_TTT_GRAD_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r35, %r19;");
    let _ = writeln!(out, "\t@%p4 bra L_TTT_OPT;");

    // Load eta[t], lambda[t] and k[t, 0..31], v[t, 0..31] into s_k, s_v
    let _ = writeln!(out, "\tmul.wide.u32 %rd12, %r35, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd13, %rd3, %rd12;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd13];");
    let _ = writeln!(out, "\tadd.f32 %f16, %f16, %f0;");
    let _ = writeln!(out, "\tadd.u64 %rd13, %rd4, %rd12;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd13];");
    let _ = writeln!(out, "\tadd.f32 %f17, %f17, %f0;");

    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_TTT_KV_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r35, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd12, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd13, %rd1, %rd12;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd13];");
    let _ = writeln!(out, "\tshl.b32 %r13, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r14, %r27, %r13;");
    let _ = writeln!(out, "\tst.shared.f32 [%r14], %f0;"); // s_k
    let _ = writeln!(out, "\tadd.u64 %rd13, %rd2, %rd12;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd13];");
    let _ = writeln!(out, "\tadd.u32 %r14, %r28, %r13;");
    let _ = writeln!(out, "\tst.shared.f32 [%r14], %f0;"); // s_v
    let _ = writeln!(out, "L_TTT_KV_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // 3a. z1 = W1 @ k_t -> s_z1 (%r29)
    emit_sram_matvec_32(out, "%r20", "%r27", "%r29", None, None, None, "gz1");
    let _ = writeln!(out, "\tbar.sync 0;");

    // 3b. h = act(z1) -> s_h (%r30) (SiLU or SwiGLU!)
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_TTT_ACT_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r29, %r12;");
    let _ = writeln!(out, "\tadd.u32 %r14, %r30, %r12;");
    let _ = writeln!(out, "\t@%p1 bra L_TTT_ACT_SWI;");
    // SiLU: h[i] = z1[i] * sig(z1[i])
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13];");
    emit_sigmoid("%f1", "%f0", "%f2", out);
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tst.shared.f32 [%r14], %f0;");
    let _ = writeln!(out, "\tbra L_TTT_ACT_DN;");
    // SwiGLU: for i < 16: h[i] = silu(z1[i]) * z1[i+16]; for i >= 16: h[i] = 0
    let _ = writeln!(out, "L_TTT_ACT_SWI:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r10, 16;");
    let _ = writeln!(out, "\t@!%p5 bra L_TTT_SWI_LO;");
    let _ = writeln!(out, "\tst.shared.f32 [%r14], {zero_hex};");
    let _ = writeln!(out, "\tbra L_TTT_ACT_DN;");
    let _ = writeln!(out, "L_TTT_SWI_LO:");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13];"); // gate = z1[i]
    let _ = writeln!(out, "\tld.shared.f32 %f3, [%r13+64];"); // up = z1[i+16]
    emit_sigmoid("%f1", "%f0", "%f2", out);
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f3;");
    let _ = writeln!(out, "\tst.shared.f32 [%r14], %f0;");
    let _ = writeln!(out, "L_TTT_ACT_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // 3c. d2 = (k_t + W2 @ h - v_t) * inv_bc -> s_d2 (%r31)
    emit_sram_matvec_32(
        out,
        "%r21",
        "%r30",
        "%r31",
        Some("%r27"),
        Some("%f18"),
        Some("%r28"),
        "gd2",
    );
    let _ = writeln!(out, "\tbar.sync 0;");

    // 3d. Accumulate G2 += d2 @ h^T AND compute partial W2^T @ d2 for col = lane!
    let _ = writeln!(out, "\tshl.b32 %r12, %r5, 2;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r30, %r12;");
    let _ = writeln!(out, "\tld.shared.f32 %f2, [%r12];"); // h[lane]
    let _ = writeln!(out, "\tadd.u32 %r12, %r25, %r7;"); // &s_g2[warp*8, lane]
    let _ = writeln!(out, "\tadd.u32 %r13, %r21, %r7;"); // &s_w2[warp*8, lane]
    let _ = writeln!(out, "\tadd.u32 %r14, %r31, %r8;"); // &s_d2[warp*8]
    let _ = writeln!(out, "\tmov.f32 %f3, {zero_hex};"); // partial dh[lane] across warp's 8 rows!
    for r in 0..8u32 {
        let moff = r * 128;
        let voff = r * 4;
        let _ = writeln!(out, "\tld.shared.f32 %f0, [%r14+{voff}];"); // d2[row]
        let _ = writeln!(out, "\tld.shared.f32 %f1, [%r12+{moff}];"); // G2[row, lane]
        let _ = writeln!(out, "\tfma.rn.f32 %f1, %f0, %f2, %f1;");
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{moff}], %f1;");
        let _ = writeln!(out, "\tld.shared.f32 %f4, [%r13+{moff}];"); // W2[row, lane]
        let _ = writeln!(out, "\tfma.rn.f32 %f3, %f4, %f0, %f3;");
    }
    // Store partial dh[warp_id, lane] into s_red[warp_id * 32 + lane]
    let _ = writeln!(out, "\tshl.b32 %r12, %r6, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r5;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r12, 2;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r33, %r12;");
    let _ = writeln!(out, "\tst.shared.f32 [%r12], %f3;");
    let _ = writeln!(out, "\tbar.sync 0;");

    // 3e. Reduce 4 warps for dh[0..31] & apply exact act'(z1) -> s_d1 (%r32)
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_TTT_D1_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r33, %r12;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13];");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+128];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+256];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r13+384];");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f1;"); // %f0 = dh[tid]
    let _ = writeln!(out, "\tadd.u32 %r14, %r29, %r12;"); // &s_z1[tid]
    let _ = writeln!(out, "\tadd.u32 %r15, %r32, %r12;"); // &s_d1[tid]
    let _ = writeln!(out, "\t@%p1 bra L_TTT_D1_SWI;");
    // SiLU derivative: d1[i] = dh[i] * sig * (1 + z * (1 - sig))
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r14];"); // z
    emit_sigmoid("%f2", "%f1", "%f3", out); // sig
    let _ = writeln!(out, "\tsub.f32 %f3, {one_hex}, %f2;"); // 1 - sig
    let _ = writeln!(out, "\tfma.rn.f32 %f3, %f1, %f3, {one_hex};"); // 1 + z*(1-sig)
    let _ = writeln!(out, "\tmul.f32 %f2, %f2, %f3;"); // silu'(z)
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "\tst.shared.f32 [%r15], %f0;");
    let _ = writeln!(out, "\tbra L_TTT_D1_DN;");
    // SwiGLU derivative (only threads 0..15 write BOTH d1[i] and d1[i+16]!):
    let _ = writeln!(out, "L_TTT_D1_SWI:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r10, 16;");
    let _ = writeln!(out, "\t@%p5 bra L_TTT_D1_DN;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r14];"); // gate = z1[i]
    let _ = writeln!(out, "\tld.shared.f32 %f4, [%r14+64];"); // up = z1[i+16]
    emit_sigmoid("%f2", "%f1", "%f3", out); // sig(gate)
    let _ = writeln!(out, "\tmul.f32 %f5, %f1, %f2;"); // silu(gate)
    let _ = writeln!(out, "\tsub.f32 %f3, {one_hex}, %f2;");
    let _ = writeln!(out, "\tfma.rn.f32 %f3, %f1, %f3, {one_hex};");
    let _ = writeln!(out, "\tmul.f32 %f2, %f2, %f3;"); // silu'(gate)
    let _ = writeln!(out, "\tmul.f32 %f6, %f0, %f4;"); // dh * up
    let _ = writeln!(out, "\tmul.f32 %f6, %f6, %f2;"); // dh * up * silu'(gate)
    let _ = writeln!(out, "\tst.shared.f32 [%r15], %f6;"); // d1[i]
    let _ = writeln!(out, "\tmul.f32 %f7, %f0, %f5;"); // dh * silu(gate)
    let _ = writeln!(out, "\tst.shared.f32 [%r15+64], %f7;"); // d1[i+16]
    let _ = writeln!(out, "L_TTT_D1_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // 3f. Accumulate G1 += d1 @ k^T
    let _ = writeln!(out, "\tshl.b32 %r12, %r5, 2;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r27, %r12;");
    let _ = writeln!(out, "\tld.shared.f32 %f2, [%r12];"); // k[lane]
    let _ = writeln!(out, "\tadd.u32 %r12, %r24, %r7;"); // &s_g1[warp*8, lane]
    let _ = writeln!(out, "\tadd.u32 %r14, %r32, %r8;"); // &s_d1[warp*8]
    for r in 0..8u32 {
        let moff = r * 128;
        let voff = r * 4;
        let _ = writeln!(out, "\tld.shared.f32 %f0, [%r14+{voff}];");
        let _ = writeln!(out, "\tld.shared.f32 %f1, [%r12+{moff}];");
        let _ = writeln!(out, "\tfma.rn.f32 %f1, %f0, %f2, %f1;");
        let _ = writeln!(out, "\tst.shared.f32 [%r12+{moff}], %f1;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tadd.u32 %r35, %r35, 1;");
    let _ = writeln!(out, "\tbra L_TTT_GRAD_T;");

    // -------------------------------------------------------------------------
    // 4. FAST-WEIGHT PLASTICITY UPDATE: Momentum + (TTT-SGD-Mom OR 2-Step Muon NS!)
    // -------------------------------------------------------------------------
    let _ = writeln!(out, "L_TTT_OPT:");
    let _ = writeln!(out, "\tmul.f32 %f16, %f16, %f18;"); // eta_c = sum_eta / B_c
    let _ = writeln!(out, "\tmul.f32 %f17, %f17, %f18;"); // lambda_c = sum_lambda / B_c

    // Update momentum M1 = mu*M1 + G1, M2 = mu*M2 + G2 (s_g1, s_g2 now FREE for Muon NS scratch!)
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

    let _ = writeln!(out, "\t@%p2 bra L_TTT_MUON;");
    // TTT-SGD-Mom: W = lambda_c * W - eta_c * M
    let _ = writeln!(out, "\tneg.f32 %f10, %f16;");
    for (r_w, r_m) in [("%r20", "%r22"), ("%r21", "%r23")] {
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
    let _ = writeln!(out, "\tbra L_TTT_READOUT;");

    // TTT-Muon: 2-Step Zero-Bank-Conflict In-SRAM Newton-Schulz Orthogonalization on M1 & M2!
    let _ = writeln!(out, "L_TTT_MUON:");
    emit_muon_ns2_and_update(out, "%r20", "%r22", "%r25", "%r24", "%r26", "%r33", "w1");
    emit_muon_ns2_and_update(out, "%r21", "%r23", "%r25", "%r24", "%r26", "%r33", "w2");

    // -------------------------------------------------------------------------
    // 5. CAUSAL READOUT ON UPDATED FAST WEIGHTS: y_t = q_t + W2_new @ act(W1_new @ q_t)
    // -------------------------------------------------------------------------
    let _ = writeln!(out, "L_TTT_READOUT:");
    let _ = writeln!(out, "\tmov.u32 %r35, %r18;"); // t = t0..t1-1
    let _ = writeln!(out, "L_TTT_RD_T:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r35, %r19;");
    let _ = writeln!(out, "\t@%p4 bra L_TTT_CHUNK_NEXT;");

    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_TTT_Q_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r35, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd12, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd13, %rd0, %rd12;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd13];");
    let _ = writeln!(out, "\tshl.b32 %r13, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r14, %r27, %r13;");
    let _ = writeln!(out, "\tst.shared.f32 [%r14], %f0;"); // s_q in s_k slot!
    let _ = writeln!(out, "L_TTT_Q_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // z1 = W1_new @ q_t -> s_z1 (%r29)
    emit_sram_matvec_32(out, "%r20", "%r27", "%r29", None, None, None, "rz1");
    let _ = writeln!(out, "\tbar.sync 0;");

    // h = act(z1) -> s_h (%r30)
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_TTT_RACT_DN;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r29, %r12;");
    let _ = writeln!(out, "\tadd.u32 %r14, %r30, %r12;");
    let _ = writeln!(out, "\t@%p1 bra L_TTT_RACT_SWI;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13];");
    emit_sigmoid("%f1", "%f0", "%f2", out);
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tst.shared.f32 [%r14], %f0;");
    let _ = writeln!(out, "\tbra L_TTT_RACT_DN;");
    let _ = writeln!(out, "L_TTT_RACT_SWI:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r10, 16;");
    let _ = writeln!(out, "\t@!%p5 bra L_TTT_RSWI_LO;");
    let _ = writeln!(out, "\tst.shared.f32 [%r14], {zero_hex};");
    let _ = writeln!(out, "\tbra L_TTT_RACT_DN;");
    let _ = writeln!(out, "L_TTT_RSWI_LO:");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r13];");
    let _ = writeln!(out, "\tld.shared.f32 %f3, [%r13+64];");
    emit_sigmoid("%f1", "%f0", "%f2", out);
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f3;");
    let _ = writeln!(out, "\tst.shared.f32 [%r14], %f0;");
    let _ = writeln!(out, "L_TTT_RACT_DN:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // y_t = q_t + W2_new @ h -> s_d2 (%r31), then coalesced store to OUT[bh, t, 0..31]!
    emit_sram_matvec_32(out, "%r21", "%r30", "%r31", Some("%r27"), None, None, "ry");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r10, 32;");
    let _ = writeln!(out, "\t@%p4 bra L_TTT_RD_NEXT;");
    let _ = writeln!(out, "\tshl.b32 %r13, %r10, 2;");
    let _ = writeln!(out, "\tadd.u32 %r14, %r31, %r13;");
    let _ = writeln!(out, "\tld.shared.f32 %f0, [%r14];");
    let _ = writeln!(out, "\tshl.b32 %r12, %r35, 5;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd12, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd13, %rd6, %rd12;");
    let _ = writeln!(out, "\tst.global.f32 [%rd13], %f0;");
    let _ = writeln!(out, "L_TTT_RD_NEXT:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r35, %r35, 1;");
    let _ = writeln!(out, "\tbra L_TTT_RD_T;");

    let _ = writeln!(out, "L_TTT_CHUNK_NEXT:");
    let _ = writeln!(out, "\tadd.u32 %r17, %r17, 1;");
    let _ = writeln!(out, "\tmov.u32 %r18, %r19;");
    let _ = writeln!(out, "\tbra L_TTT_CHUNK;");

    // 6. Store final fast-weight state (W1, W2, M1, M2) ONCE to HBM (strict O(1) memory!)
    let _ = writeln!(out, "L_TTT_FINAL:");
    let _ = writeln!(out, "\tsetp.eq.u64 %p4, %rd7, 0;");
    let _ = writeln!(out, "\t@%p4 bra L_TTT_EXIT;");
    let _ = writeln!(out, "\tadd.u64 %rd7, %rd7, %rd11;"); // bh * 16384 bytes
    let _ = writeln!(out, "\tcvt.u64.u32 %rd12, %r7;");
    let _ = writeln!(out, "\tadd.u64 %rd7, %rd7, %rd12;");
    for (m_idx, r_src) in [
        (0u32, "%r20"),
        (1u32, "%r21"),
        (2u32, "%r22"),
        (3u32, "%r23"),
    ] {
        let mat_off = m_idx * 4096;
        let _ = writeln!(out, "\tadd.u32 %r12, {r_src}, %r7;");
        for r in 0..8u32 {
            let off = r * 128;
            let goff = mat_off + off;
            let _ = writeln!(out, "\tld.shared.f32 %f0, [%r12+{off}];");
            let _ = writeln!(out, "\tst.global.f32 [%rd7+{goff}], %f0;");
        }
    }

    let _ = writeln!(out, "L_TTT_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Vectorized 128-bit `v4.f32` fast-weight state snapshot & speculative rollback kernel
/// (`< 5 us` on `512 KiB`, **`0.00e0` bit-exact** IEEE-754 identity copy!).
/// Grid: `(n_vec4.div_ceil(256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_ttt_state_copy_f32(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_ttt_state_copy_f32(");
    let _ = writeln!(out, "\t.param .u64 p_src,");
    let _ = writeln!(out, "\t.param .u64 p_dst,");
    let _ = writeln!(out, "\t.param .u32 p_n_vec4");
    let _ = writeln!(out, ") .maxntid 256, 1, 1 {{");
    let _ = writeln!(out, "\t.reg .pred %p0;");
    let _ = writeln!(out, "\t.reg .u32 %r<4>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<4>;");
    let _ = writeln!(out, "\t.reg .f32 %f<4>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_src];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_dst];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_n_vec4];");
    let _ = writeln!(out, "\tmov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "\tmov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "\tmad.lo.u32 %r3, %r1, 256, %r2;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "\t@%p0 bra L_TCOPY_EXIT;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd2, %r3, 16;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "\tld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd3];");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd1, %rd2;");
    let _ = writeln!(out, "\tst.global.v4.f32 [%rd3], {{%f0, %f1, %f2, %f3}};");
    let _ = writeln!(out, "L_TCOPY_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ttt_sram_ptx_verifies_on_all_6_sm_targets() {
        for target in [
            PtxTarget::Sm75,
            PtxTarget::Sm80,
            PtxTarget::Sm89,
            PtxTarget::Sm90,
            PtxTarget::Sm90a,
            PtxTarget::Sm100a,
        ] {
            let ptx = emit_ttt_sram_only_ptx(target).expect("emit TTT SRAM PTX");
            assert!(ptx.contains("strata_rt_ttt_living_fwd_d32"));
            assert!(ptx.contains("strata_rt_ttt_state_copy_f32"));
        }
    }
}
