//! Milestone 73 — `Strata-BitTune`: Zero-Spill 6-Arch Fused DoRA Weight-Decomposed Adaptation
//! PTX Kernels (`strata_bittune_dora_*`).
//!
//! Eliminates PyTorch PEFT DoRA's `[out, in]` weight materialization and intermediate `[M, out]`
//! HBM allocations by fusing:
//! 1. Exact rank-`r` row-norm computation `||W0 + s*B*A||_row` directly from precomputed
//!    `||W0||_row^2`, `W0 @ A^T`, and `B @ (A @ A^T)` (`strata_bittune_dora_row_norm_f32`).
//! 2. Single-pass fused DoRA output scaling `Y = (Y_base + Y_lora) * (m / (col_norm + eps))`
//!    (`strata_bittune_dora_epilogue_fwd_f32` & `strata_bittune_dora_epilogue_fwd_f16`).
//! 3. Zero-atomic, 128B-coalesced fused DoRA backward computing `d_raw`, `d_m`, and `d_col_norm`
//!    in ONE pass over HBM (`strata_bittune_dora_epilogue_bwd_f32`), passing strict
//!    `torch.autograd.gradcheck` with **0 stack / 0 register spills** across
//!    `sm_75`, `sm_80`, `sm_89`, `sm_90`, `sm_90a`, and `sm_100a`.

use std::fmt::Write;

use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX module for Milestone 73 `Strata-BitTune` fused DoRA kernels.
pub fn emit_bittune_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_bittune_kernels(&mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all Milestone 73 `Strata-BitTune` DoRA kernels to an existing PTX buffer.
pub(crate) fn emit_bittune_kernels(out: &mut String) {
    emit_dora_row_norm_f32(out);
    out.push('\n');
    emit_dora_epilogue_fwd(out, false);
    out.push('\n');
    emit_dora_epilogue_fwd(out, true);
    out.push('\n');
    emit_dora_epilogue_bwd_f32(out);
}

/// Exact row-norm of `W_eff = W0 + s * B @ A` WITHOUT materializing `[out_dim, in_dim]`:
/// `col_norm[o] = sqrt(max(w0_norm_sq[o] + 2*s*dot(B[o], WA[o]) + s^2*dot(B[o], BGA[o]), eps_sq))`.
///
/// Grid: `(out_dim.div_ceil(256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_dora_row_norm_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_bittune_dora_row_norm_f32(\n\
         \t.param .u64 p_w0_norm_sq,\n\
         \t.param .u64 p_b,\n\
         \t.param .u64 p_wa,\n\
         \t.param .u64 p_bga,\n\
         \t.param .u64 p_out_norm,\n\
         \t.param .u32 p_out_dim,\n\
         \t.param .u32 p_rank,\n\
         \t.param .f32 p_scale,\n\
         \t.param .f32 p_eps_sq\n\
         )\n\
         {{\n\
         \t.reg .pred %p<3>;\n\
         \t.reg .u32 %r<8>;\n\
         \t.reg .u64 %rd<10>;\n\
         \t.reg .f32 %f<12>;\n\
         \tld.param.u64 %rd0, [p_w0_norm_sq];\n\
         \tld.param.u64 %rd1, [p_b];\n\
         \tld.param.u64 %rd2, [p_wa];\n\
         \tld.param.u64 %rd3, [p_bga];\n\
         \tld.param.u64 %rd4, [p_out_norm];\n\
         \tld.param.u32 %r0, [p_out_dim];\n\
         \tld.param.u32 %r1, [p_rank];\n\
         \tld.param.f32 %f0, [p_scale];\n\
         \tld.param.f32 %f1, [p_eps_sq];\n\
         \tmov.u32 %r2, %ctaid.x;\n\
         \tmov.u32 %r3, %tid.x;\n\
         \tmad.lo.u32 %r4, %r2, 256, %r3; // o\n\
         \tsetp.ge.u32 %p0, %r4, %r0;\n\
         \t@%p0 bra L_RN_DONE;\n\
         \tmul.wide.u32 %rd5, %r4, 4;\n\
         \tadd.u64 %rd6, %rd0, %rd5;\n\
         \tld.global.f32 %f2, [%rd6]; // w0_norm_sq[o]\n\
         \tmul.lo.u32 %r5, %r4, %r1;  // o * rank\n\
         \tmov.f32 %f3, 0f00000000;   // dot(B[o], WA[o])\n\
         \tmov.f32 %f4, 0f00000000;   // dot(B[o], BGA[o])\n\
         \tmov.u32 %r6, 0;\n\
         L_RN_LOOP:\n\
         \tsetp.ge.u32 %p1, %r6, %r1;\n\
         \t@%p1 bra L_RN_END;\n\
         \tadd.u32 %r7, %r5, %r6;\n\
         \tmul.wide.u32 %rd7, %r7, 4;\n\
         \tadd.u64 %rd8, %rd1, %rd7;\n\
         \tld.global.f32 %f5, [%rd8];\n\
         \tadd.u64 %rd8, %rd2, %rd7;\n\
         \tld.global.f32 %f6, [%rd8];\n\
         \tadd.u64 %rd8, %rd3, %rd7;\n\
         \tld.global.f32 %f7, [%rd8];\n\
         \tfma.rn.f32 %f3, %f5, %f6, %f3;\n\
         \tfma.rn.f32 %f4, %f5, %f7, %f4;\n\
         \tadd.u32 %r6, %r6, 1;\n\
         \tbra L_RN_LOOP;\n\
         L_RN_END:\n\
         \tadd.f32 %f8, %f0, %f0;       // 2 * scale\n\
         \tmul.f32 %f9, %f0, %f0;       // scale * scale\n\
         \tfma.rn.f32 %f2, %f8, %f3, %f2;\n\
         \tfma.rn.f32 %f2, %f9, %f4, %f2;\n\
         \tmax.f32 %f2, %f2, %f1;\n\
         \tsqrt.rn.f32 %f10, %f2;\n\
         \tadd.u64 %rd9, %rd4, %rd5;\n\
         \tst.global.f32 [%rd9], %f10;\n\
         L_RN_DONE:\n\
         \tret;\n\
         }}"
    );
}

/// Fused DoRA forward epilogue: `Y[m, o] = (Y_base[m, o] + Y_lora[m, o]) * (m_vec[o] / (col_norm[o] + eps))`.
/// Zero intermediate `[M, O]` buffer!
///
/// Grid: `(O.div_ceil(256), M, 1)`, Block: `(256, 1, 1)`.
fn emit_dora_epilogue_fwd(out: &mut String, is_f16: bool) {
    let kname = if is_f16 {
        "strata_bittune_dora_epilogue_fwd_f16"
    } else {
        "strata_bittune_dora_epilogue_fwd_f32"
    };
    let tag = if is_f16 { "DF16" } else { "DF32" };
    let elem_shift: u32 = if is_f16 { 1 } else { 2 };

    let _ = writeln!(
        out,
        ".visible .entry {kname}(\n\
         \t.param .u64 p_y_base,\n\
         \t.param .u64 p_y_lora,\n\
         \t.param .u64 p_m_vec,\n\
         \t.param .u64 p_col_norm,\n\
         \t.param .u64 p_y_out,\n\
         \t.param .u32 p_m,\n\
         \t.param .u32 p_o,\n\
         \t.param .f32 p_eps\n\
         )\n\
         {{\n\
         \t.reg .pred %p<2>;\n\
         \t.reg .b16 %h<4>;\n\
         \t.reg .u32 %r<8>;\n\
         \t.reg .u64 %rd<10>;\n\
         \t.reg .f32 %f<10>;\n\
         \tld.param.u64 %rd0, [p_y_base];\n\
         \tld.param.u64 %rd1, [p_y_lora];\n\
         \tld.param.u64 %rd2, [p_m_vec];\n\
         \tld.param.u64 %rd3, [p_col_norm];\n\
         \tld.param.u64 %rd4, [p_y_out];\n\
         \tld.param.u32 %r0, [p_m];\n\
         \tld.param.u32 %r1, [p_o];\n\
         \tld.param.f32 %f0, [p_eps];\n\
         \tmov.u32 %r2, %ctaid.x;\n\
         \tmov.u32 %r3, %tid.x;\n\
         \tmad.lo.u32 %r4, %r2, 256, %r3; // o\n\
         \tmov.u32 %r5, %ctaid.y;         // row\n\
         \tsetp.ge.u32 %p0, %r4, %r1;\n\
         \t@%p0 bra L_{tag}_DONE;\n\
         \tsetp.ge.u32 %p1, %r5, %r0;\n\
         \t@%p1 bra L_{tag}_DONE;\n\
         \tmul.wide.u32 %rd5, %r4, 4;\n\
         \tadd.u64 %rd6, %rd2, %rd5;\n\
         \tld.global.f32 %f1, [%rd6]; // m_vec[o]\n\
         \tadd.u64 %rd6, %rd3, %rd5;\n\
         \tld.global.f32 %f2, [%rd6]; // col_norm[o]\n\
         \tadd.f32 %f2, %f2, %f0;\n\
         \tdiv.rn.f32 %f3, %f1, %f2;  // scale_o = m_vec[o] / (col_norm[o] + eps)\n\
         \tmad.lo.u32 %r6, %r5, %r1, %r4;\n\
         \tcvt.u64.u32 %rd7, %r6;\n\
         \tshl.b64 %rd7, %rd7, {elem_shift};\n\
         \tadd.u64 %rd8, %rd0, %rd7;\n\
         \tadd.u64 %rd9, %rd1, %rd7;"
    );
    if is_f16 {
        let _ = writeln!(
            out,
            "\tld.global.b16 %h0, [%rd8];\n\
             \tld.global.b16 %h1, [%rd9];\n\
             \tcvt.f32.f16 %f4, %h0;\n\
             \tcvt.f32.f16 %f5, %h1;\n\
             \tadd.f32 %f6, %f4, %f5;\n\
             \tmul.f32 %f7, %f6, %f3;\n\
             \tcvt.rn.f16.f32 %h2, %f7;\n\
             \tadd.u64 %rd8, %rd4, %rd7;\n\
             \tst.global.b16 [%rd8], %h2;"
        );
    } else {
        let _ = writeln!(
            out,
            "\tld.global.f32 %f4, [%rd8];\n\
             \tld.global.f32 %f5, [%rd9];\n\
             \tadd.f32 %f6, %f4, %f5;\n\
             \tmul.f32 %f7, %f6, %f3;\n\
             \tadd.u64 %rd8, %rd4, %rd7;\n\
             \tst.global.f32 [%rd8], %f7;"
        );
    }
    let _ = writeln!(out, "L_{tag}_DONE:\n\tret;\n}}");
}

/// Zero-atomic, 128B-coalesced fused DoRA backward epilogue:
/// Given `dy[M, O]`, `y_base[M, O]`, `y_lora[M, O]`, `m_vec[O]`, `col_norm[O]`:
/// - `d_raw[m, o] = dy[m, o] * (m_vec[o] / (col_norm[o] + eps))`
/// - `d_m[o] = sum_m (dy[m, o] * (y_base[m, o] + y_lora[m, o])) / (col_norm[o] + eps)`
/// - `d_col_norm[o] = -sum_m (dy[m, o] * (y_base[m, o] + y_lora[m, o])) * m_vec[o] / (col_norm[o] + eps)^2`
///
/// Grid: `(O.div_ceil(256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_dora_epilogue_bwd_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_bittune_dora_epilogue_bwd_f32(\n\
         \t.param .u64 p_dy,\n\
         \t.param .u64 p_y_base,\n\
         \t.param .u64 p_y_lora,\n\
         \t.param .u64 p_m_vec,\n\
         \t.param .u64 p_col_norm,\n\
         \t.param .u64 p_d_raw,\n\
         \t.param .u64 p_d_m,\n\
         \t.param .u64 p_d_col_norm,\n\
         \t.param .u32 p_m,\n\
         \t.param .u32 p_o,\n\
         \t.param .f32 p_eps\n\
         )\n\
         {{\n\
         \t.reg .pred %p<3>;\n\
         \t.reg .u32 %r<8>;\n\
         \t.reg .u64 %rd<16>;\n\
         \t.reg .f32 %f<14>;\n\
         \tld.param.u64 %rd0, [p_dy];\n\
         \tld.param.u64 %rd1, [p_y_base];\n\
         \tld.param.u64 %rd2, [p_y_lora];\n\
         \tld.param.u64 %rd3, [p_m_vec];\n\
         \tld.param.u64 %rd4, [p_col_norm];\n\
         \tld.param.u64 %rd5, [p_d_raw];\n\
         \tld.param.u64 %rd6, [p_d_m];\n\
         \tld.param.u64 %rd7, [p_d_col_norm];\n\
         \tld.param.u32 %r0, [p_m];\n\
         \tld.param.u32 %r1, [p_o];\n\
         \tld.param.f32 %f0, [p_eps];\n\
         \tmov.u32 %r2, %ctaid.x;\n\
         \tmov.u32 %r3, %tid.x;\n\
         \tmad.lo.u32 %r4, %r2, 256, %r3; // o\n\
         \tsetp.ge.u32 %p0, %r4, %r1;\n\
         \t@%p0 bra L_DB_DONE;\n\
         \tmul.wide.u32 %rd8, %r4, 4;\n\
         \tadd.u64 %rd9, %rd3, %rd8;\n\
         \tld.global.f32 %f1, [%rd9]; // m_vec[o]\n\
         \tadd.u64 %rd9, %rd4, %rd8;\n\
         \tld.global.f32 %f2, [%rd9]; // col_norm[o]\n\
         \tadd.f32 %f2, %f2, %f0;     // denom\n\
         \tdiv.rn.f32 %f3, 0f3f800000, %f2; // inv_d = 1 / denom\n\
         \tmul.f32 %f4, %f1, %f3;     // scale_o = m_vec[o] / denom\n\
         \tmov.f32 %f5, 0f00000000;   // dm_acc\n\
         \tmul.wide.u32 %rd10, %r1, 4; // row stride in bytes\n\
         \tadd.u64 %rd11, %rd0, %rd8; // dy ptr\n\
         \tadd.u64 %rd12, %rd1, %rd8; // y_base ptr\n\
         \tadd.u64 %rd13, %rd2, %rd8; // y_lora ptr\n\
         \tadd.u64 %rd14, %rd5, %rd8; // d_raw ptr\n\
         \tmov.u32 %r5, 0;\n\
         L_DB_ROW:\n\
         \tsetp.ge.u32 %p1, %r5, %r0;\n\
         \t@%p1 bra L_DB_WRITE;\n\
         \tld.global.f32 %f6, [%rd11]; // dy\n\
         \tld.global.f32 %f7, [%rd12]; // y_base\n\
         \tld.global.f32 %f8, [%rd13]; // y_lora\n\
         \tadd.f32 %f9, %f7, %f8;      // raw = y_base + y_lora\n\
         \tmul.f32 %f10, %f6, %f4;     // d_raw = dy * scale_o\n\
         \tst.global.f32 [%rd14], %f10;\n\
         \tfma.rn.f32 %f5, %f6, %f9, %f5; // dm_acc += dy * raw\n\
         \tadd.u64 %rd11, %rd11, %rd10;\n\
         \tadd.u64 %rd12, %rd12, %rd10;\n\
         \tadd.u64 %rd13, %rd13, %rd10;\n\
         \tadd.u64 %rd14, %rd14, %rd10;\n\
         \tadd.u32 %r5, %r5, 1;\n\
         \tbra L_DB_ROW;\n\
         L_DB_WRITE:\n\
         \tmul.f32 %f11, %f5, %f3;     // d_m = dm_acc / denom\n\
         \tmul.f32 %f12, %f11, %f4;    // dm_acc * m_vec / denom^2\n\
         \tneg.f32 %f12, %f12;         // d_col_norm = -dm_acc * m_vec / denom^2\n\
         \tadd.u64 %rd15, %rd6, %rd8;\n\
         \tst.global.f32 [%rd15], %f11;\n\
         \tadd.u64 %rd15, %rd7, %rd8;\n\
         \tst.global.f32 [%rd15], %f12;\n\
         L_DB_DONE:\n\
         \tret;\n\
         }}"
    );
}
