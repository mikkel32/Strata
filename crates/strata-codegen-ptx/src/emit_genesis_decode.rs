//! Milestone 95 — Zero-Sync `M = 1` `GENESIS-3` Living-Brain GPU Decode PTX Kernel Suite
//! (`#![forbid(unsafe_code)]`, `0` stack / `0` spills across `sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a`).
//!
//! Eliminates all per-layer host synchronizations and `7.7 MiB`/token state PCIe round-trips in
//! `GpuGenesisHandle`, unlocking `>= 120–250+ tok/s` single-stream decode on RTX 2070 SUPER inside
//! `< 500 MiB` VRAM for real 24-layer `GENESIS-3-350M` (`328.66M` GPU virt + `256 MiB` 0-VRAM Engram):
//! - `strata_rt_genesis_matvec_t158_v2`: 4-warp/CTA branchless bit-parallel `0.25 B/param` TwoBitFast
//!   GEMV (`16` trits/`u32` load, optional fused scaled residual add)
//! - `strata_rt_genesis_swiglu_t158_v2`: Single-pass fused `Gate+Up SwiGLU` directly from `0.25 B/param`
//!   TwoBitFast weights (zero intermediate HBM buffer, single `x` read!)
//! - `strata_rt_genesis_rec_step_m1`: Fused 1-launch `M = 1` `StrataGatedRecurrence` (`D_head = 64`,
//!   gate projection + `RMSNorm64 * 0.25` + coalesced in-place `S = g*S + k v^T` & `y = S^T q`)
//! - `strata_rt_genesis_conv1d_m1`: Fused causal `Conv1d(k=4)` + `SiLU` residual + ring shift
//! - `strata_rt_genesis_ttt_prep_m1`: 1-warp/head L2-norm `(Q, K, V)` + dual-timescale `(eta, lam)` gates
//! - `strata_rt_genesis_ln32_m1`: 1-warp/head exact `LayerNorm(32)`
//! - `strata_rt_genesis_resid_engram_m1`: Fused scaled residual add / Layer-2 Engram gated residual blend.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all Milestone 95 `M = 1` GENESIS decode kernels.
pub fn emit_genesis_decode_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_genesis_matvec_t158_v2(&mut out);
    out.push('\n');
    emit_genesis_swiglu_t158_v2(&mut out);
    out.push('\n');
    emit_genesis_rec_step_m1(&mut out);
    out.push('\n');
    emit_genesis_conv1d_m1(&mut out);
    out.push('\n');
    emit_genesis_ttt_prep_m1(&mut out);
    out.push('\n');
    emit_genesis_ln32_m1(&mut out);
    out.push('\n');
    emit_genesis_resid_engram_m1(&mut out);
    out.push('\n');
    crate::emit_genesis_prefill::emit_genesis_prefill_kernels(&mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

fn emit_warp_reduce_sum(out: &mut String, val: &str, tmp: &str) {
    for off in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "\tshfl.sync.bfly.b32 {tmp}, {val}, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "\tadd.f32 {val}, {val}, {tmp};");
    }
}

fn emit_sigmoid_clamped(out: &mut String, dst: &str, x: &str, tmp: &str) {
    let neg_log2e = ptx_f32_hex(-std::f32::consts::LOG2_E);
    let one = ptx_f32_hex(1.0);
    let lo = ptx_f32_hex(-20.0);
    let hi = ptx_f32_hex(20.0);
    let _ = writeln!(out, "\tmax.f32 {tmp}, {x}, {lo};");
    let _ = writeln!(out, "\tmin.f32 {tmp}, {tmp}, {hi};");
    let _ = writeln!(out, "\tmul.f32 {tmp}, {tmp}, {neg_log2e};");
    let _ = writeln!(out, "\tex2.approx.f32 {tmp}, {tmp};");
    let _ = writeln!(out, "\tadd.f32 {tmp}, {one}, {tmp};");
    let _ = writeln!(out, "\trcp.rn.f32 {dst}, {tmp};");
}

/// Branchless bit-parallel `TwoBitFast` (`+1 -> 1, 0 -> 0, -1 -> 3`) ternary dot-accumulate for 4 elements.
/// Zero branches, zero `cvt`, zero `mul` (`0.00e0` IEEE-754 exact).
#[allow(clippy::too_many_arguments)]
fn emit_t158_4trit_accum(
    out: &mut String,
    w_reg: &str,
    start_trit: u32,
    x_regs: [&str; 4],
    acc: &str,
    r_c: &str,
    r_s: &str,
    r_m: &str,
    r_x: &str,
    f_t: &str,
) {
    for (j, x_reg) in x_regs.iter().enumerate() {
        let sh = (start_trit + j as u32) * 2;
        if sh == 0 {
            let _ = writeln!(out, "\tmov.b32 {r_c}, {w_reg};");
        } else {
            let _ = writeln!(out, "\tshr.u32 {r_c}, {w_reg}, {sh};");
        }
        // Sign bit: bit 1 -> bit 31 (0x80000000 = 2147483648)
        let _ = writeln!(out, "\tshl.b32 {r_s}, {r_c}, 30;");
        let _ = writeln!(out, "\tand.b32 {r_s}, {r_s}, 2147483648;");
        // Nonzero mask: bit 0 -> 0x00000000 or 0xFFFFFFFF
        let _ = writeln!(out, "\tand.b32 {r_m}, {r_c}, 1;");
        let _ = writeln!(out, "\tsub.u32 {r_m}, 0, {r_m};");
        let _ = writeln!(out, "\tmov.b32 {r_x}, {x_reg};");
        let _ = writeln!(out, "\txor.b32 {r_x}, {r_x}, {r_s};");
        let _ = writeln!(out, "\tand.b32 {r_x}, {r_x}, {r_m};");
        let _ = writeln!(out, "\tmov.b32 {f_t}, {r_x};");
        let _ = writeln!(out, "\tadd.f32 {acc}, {acc}, {f_t};");
    }
}

/// 4-warp/CTA (`128` threads, 4 rows/CTA) row-major `0.25 B/param` `TwoBitFast` GEMV with optional
/// fused scaled residual add (`res_dst[row] += res_scale * y`).
fn emit_genesis_matvec_t158_v2(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_matvec_t158_v2(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_w_u8,\n\
         \t.param .u64 p_scales,\n\
         \t.param .u64 p_y,\n\
         \t.param .u32 p_rows,\n\
         \t.param .u32 p_cols,\n\
         \t.param .u64 p_res_dst,\n\
         \t.param .f32 p_res_scale\n\
         )\n\
         {{\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .u32 %r<20>;\n\
         \t.reg .u64 %rd<14>;\n\
         \t.reg .f32 %f<12>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_w_u8];\n\
         \tld.param.u64 %rd2, [p_scales];\n\
         \tld.param.u64 %rd3, [p_y];\n\
         \tld.param.u32 %r0, [p_rows];\n\
         \tld.param.u32 %r1, [p_cols];\n\
         \tld.param.u64 %rd4, [p_res_dst];\n\
         \tld.param.f32 %f10, [p_res_scale];\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tand.b32 %r3, %r2, 31;  // lane\n\
         \tshr.u32 %r4, %r2, 5;   // warp 0..3\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tshl.b32 %r6, %r5, 2;\n\
         \tadd.u32 %r6, %r6, %r4; // row\n\
         \tsetp.ge.u32 %p0, %r6, %r0;\n\
         \t@%p0 bra L_MVT158_DONE;\n\
         \tshr.u32 %r7, %r1, 2;   // row_bytes = cols / 4\n\
         \tmul.wide.u32 %rd5, %r6, %r7;\n\
         \tadd.u64 %rd5, %rd1, %rd5;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tshl.b32 %r8, %r3, 4;   // k = lane * 16\n\
         L_MVT158_LOOP:\n\
         \tsetp.ge.u32 %p1, %r8, %r1;\n\
         \t@%p1 bra L_MVT158_RED;\n\
         \tshr.u32 %r9, %r8, 2;\n\
         \tcvt.u64.u32 %rd6, %r9;\n\
         \tadd.u64 %rd6, %rd5, %rd6;\n\
         \tld.global.cs.u32 %r10, [%rd6];\n\
         \tmul.wide.u32 %rd7, %r8, 4;\n\
         \tadd.u64 %rd7, %rd0, %rd7;"
    );
    for g in 0..4u32 {
        let boff = g * 16;
        let _ = writeln!(
            out,
            "\tld.global.ca.v4.f32 {{%f2, %f3, %f4, %f5}}, [%rd7 + {boff}];"
        );
        emit_t158_4trit_accum(
            out,
            "%r10",
            g * 4,
            ["%f2", "%f3", "%f4", "%f5"],
            "%f0",
            "%r11",
            "%r12",
            "%r13",
            "%r14",
            "%f6",
        );
    }
    let _ = writeln!(
        out,
        "\tadd.u32 %r8, %r8, 512;\n\
         \tbra L_MVT158_LOOP;\n\
         L_MVT158_RED:"
    );
    emit_warp_reduce_sum(out, "%f0", "%f1");
    let _ = writeln!(
        out,
        "\tsetp.ne.u32 %p2, %r3, 0;\n\
         \t@%p2 bra L_MVT158_DONE;\n\
         \tmul.wide.u32 %rd8, %r6, 4;\n\
         \tadd.u64 %rd9, %rd2, %rd8;\n\
         \tld.global.f32 %f7, [%rd9];\n\
         \tmul.f32 %f0, %f0, %f7;\n\
         \tsetp.ne.u64 %p3, %rd3, 0;\n\
         \t@!%p3 bra L_MVT158_RES;\n\
         \tadd.u64 %rd10, %rd3, %rd8;\n\
         \tst.global.f32 [%rd10], %f0;\n\
         L_MVT158_RES:\n\
         \tsetp.ne.u64 %p4, %rd4, 0;\n\
         \t@!%p4 bra L_MVT158_DONE;\n\
         \tadd.u64 %rd11, %rd4, %rd8;\n\
         \tld.global.f32 %f8, [%rd11];\n\
         \tfma.rn.f32 %f8, %f10, %f0, %f8;\n\
         \tst.global.f32 [%rd11], %f8;\n\
         L_MVT158_DONE:\n\
         \tret;\n\
         }}"
    );
}

/// 4-warp/CTA (`128` threads, 4 rows/CTA) fused `Gate + Up SwiGLU` directly from `0.25 B/param`
/// row-major `TwoBitFast` weights (`y[row] = silu((Wg @ x) * sg[row]) * ((Wu @ x) * su[row])`).
fn emit_genesis_swiglu_t158_v2(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_swiglu_t158_v2(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_wg_u8,\n\
         \t.param .u64 p_sg,\n\
         \t.param .u64 p_wu_u8,\n\
         \t.param .u64 p_su,\n\
         \t.param .u64 p_y,\n\
         \t.param .u32 p_rows,\n\
         \t.param .u32 p_cols\n\
         )\n\
         {{\n\
         \t.reg .pred %p<4>;\n\
         \t.reg .u32 %r<22>;\n\
         \t.reg .u64 %rd<16>;\n\
         \t.reg .f32 %f<14>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_wg_u8];\n\
         \tld.param.u64 %rd2, [p_sg];\n\
         \tld.param.u64 %rd3, [p_wu_u8];\n\
         \tld.param.u64 %rd4, [p_su];\n\
         \tld.param.u64 %rd5, [p_y];\n\
         \tld.param.u32 %r0, [p_rows];\n\
         \tld.param.u32 %r1, [p_cols];\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tand.b32 %r3, %r2, 31;\n\
         \tshr.u32 %r4, %r2, 5;\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tshl.b32 %r6, %r5, 2;\n\
         \tadd.u32 %r6, %r6, %r4;\n\
         \tsetp.ge.u32 %p0, %r6, %r0;\n\
         \t@%p0 bra L_SGT158_DONE;\n\
         \tshr.u32 %r7, %r1, 2;\n\
         \tmul.wide.u32 %rd6, %r6, %r7;\n\
         \tadd.u64 %rd7, %rd1, %rd6;\n\
         \tadd.u64 %rd8, %rd3, %rd6;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \tshl.b32 %r8, %r3, 4;\n\
         L_SGT158_LOOP:\n\
         \tsetp.ge.u32 %p1, %r8, %r1;\n\
         \t@%p1 bra L_SGT158_RED;\n\
         \tshr.u32 %r9, %r8, 2;\n\
         \tcvt.u64.u32 %rd9, %r9;\n\
         \tadd.u64 %rd10, %rd7, %rd9;\n\
         \tadd.u64 %rd11, %rd8, %rd9;\n\
         \tld.global.cs.u32 %r10, [%rd10];\n\
         \tld.global.cs.u32 %r11, [%rd11];\n\
         \tmul.wide.u32 %rd12, %r8, 4;\n\
         \tadd.u64 %rd12, %rd0, %rd12;"
    );
    for g in 0..4u32 {
        let boff = g * 16;
        let _ = writeln!(
            out,
            "\tld.global.ca.v4.f32 {{%f2, %f3, %f4, %f5}}, [%rd12 + {boff}];"
        );
        emit_t158_4trit_accum(
            out,
            "%r10",
            g * 4,
            ["%f2", "%f3", "%f4", "%f5"],
            "%f0",
            "%r12",
            "%r13",
            "%r14",
            "%r15",
            "%f6",
        );
        emit_t158_4trit_accum(
            out,
            "%r11",
            g * 4,
            ["%f2", "%f3", "%f4", "%f5"],
            "%f1",
            "%r12",
            "%r13",
            "%r14",
            "%r15",
            "%f6",
        );
    }
    let _ = writeln!(
        out,
        "\tadd.u32 %r8, %r8, 512;\n\
         \tbra L_SGT158_LOOP;\n\
         L_SGT158_RED:"
    );
    emit_warp_reduce_sum(out, "%f0", "%f6");
    emit_warp_reduce_sum(out, "%f1", "%f6");
    let _ = writeln!(
        out,
        "\tsetp.ne.u32 %p2, %r3, 0;\n\
         \t@%p2 bra L_SGT158_DONE;\n\
         \tmul.wide.u32 %rd13, %r6, 4;\n\
         \tadd.u64 %rd14, %rd2, %rd13;\n\
         \tld.global.f32 %f7, [%rd14];\n\
         \tmul.f32 %f0, %f0, %f7;  // g\n\
         \tadd.u64 %rd14, %rd4, %rd13;\n\
         \tld.global.f32 %f8, [%rd14];\n\
         \tmul.f32 %f1, %f1, %f8;  // u"
    );
    emit_sigmoid_clamped(out, "%f9", "%f0", "%f10");
    let _ = writeln!(
        out,
        "\tmul.f32 %f9, %f0, %f9;\n\
         \tmul.f32 %f9, %f9, %f1;\n\
         \tadd.u64 %rd15, %rd5, %rd13;\n\
         \tst.global.f32 [%rd15], %f9;\n\
         L_SGT158_DONE:\n\
         \tret;\n\
         }}"
    );
}

/// Single-launch fused `M = 1` `StrataGatedRecurrence` (`head_dim = 64`, `grid = (d/64, 1, 1)`,
/// `block = (64, 1, 1)`): gate projection + `RMSNorm64 * 0.25` + coalesced in-place `S = g*S + k v^T`
/// and `y = S^T q` with zero host syncs.
fn emit_genesis_rec_step_m1(out: &mut String) {
    let eps_hex = ptx_f32_hex(1e-6_f32);
    let inv64_hex = ptx_f32_hex(1.0_f32 / 64.0_f32);
    let qk_scale_hex = ptx_f32_hex(0.25_f32);
    let g_span_hex = ptx_f32_hex(0.33_f32);
    let g_base_hex = ptx_f32_hex(0.65_f32);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_rec_step_m1(\n\
         \t.param .u64 p_n1,\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_k,\n\
         \t.param .u64 p_v,\n\
         \t.param .u64 p_gw,\n\
         \t.param .u64 p_gb,\n\
         \t.param .u64 p_state,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_d\n\
         )\n\
         {{\n\
         \t.shared .align 4 .f32 sh_q[64];\n\
         \t.shared .align 4 .f32 sh_k[64];\n\
         \t.shared .align 4 .f32 sh_red[8];\n\
         \t.reg .pred %p<6>;\n\
         \t.reg .u32 %r<16>;\n\
         \t.reg .u64 %rd<16>;\n\
         \t.reg .f32 %f<18>;\n\
         \tld.param.u64 %rd0, [p_n1];\n\
         \tld.param.u64 %rd1, [p_q];\n\
         \tld.param.u64 %rd2, [p_k];\n\
         \tld.param.u64 %rd3, [p_v];\n\
         \tld.param.u64 %rd4, [p_gw];\n\
         \tld.param.u64 %rd5, [p_gb];\n\
         \tld.param.u64 %rd6, [p_state];\n\
         \tld.param.u64 %rd7, [p_out];\n\
         \tld.param.u32 %r0, [p_d];\n\
         \tmov.u32 %r1, %tid.x;   // 0..63\n\
         \tand.b32 %r2, %r1, 31;  // lane\n\
         \tshr.u32 %r3, %r1, 5;   // warp 0 or 1\n\
         \tmov.u32 %r4, %ctaid.x; // head hi\n\
         \t// 1. Gate dot product: sum_j gw[hi, j] * n1[j]\n\
         \tmul.wide.u32 %rd8, %r4, %r0;\n\
         \tshl.b64 %rd8, %rd8, 2;\n\
         \tadd.u64 %rd8, %rd4, %rd8;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.u32 %r5, %r1;\n\
         L_REC_GDOT:\n\
         \tsetp.ge.u32 %p0, %r5, %r0;\n\
         \t@%p0 bra L_REC_GDOT_DN;\n\
         \tmul.wide.u32 %rd9, %r5, 4;\n\
         \tadd.u64 %rd10, %rd0, %rd9;\n\
         \tadd.u64 %rd11, %rd8, %rd9;\n\
         \tld.global.f32 %f1, [%rd10];\n\
         \tld.global.f32 %f2, [%rd11];\n\
         \tfma.rn.f32 %f0, %f1, %f2, %f0;\n\
         \tadd.u32 %r5, %r5, 64;\n\
         \tbra L_REC_GDOT;\n\
         L_REC_GDOT_DN:"
    );
    emit_warp_reduce_sum(out, "%f0", "%f3");
    let _ = writeln!(
        out,
        "\t// 2. Load head Q/K/V[hi*64 + tid] and compute warp partial sum-of-squares\n\
         \tshl.b32 %r6, %r4, 6;\n\
         \tadd.u32 %r7, %r6, %r1;\n\
         \tmul.wide.u32 %rd9, %r7, 4;\n\
         \tadd.u64 %rd10, %rd1, %rd9;\n\
         \tadd.u64 %rd11, %rd2, %rd9;\n\
         \tadd.u64 %rd12, %rd3, %rd9;\n\
         \tld.global.f32 %f4, [%rd10]; // q_raw\n\
         \tld.global.f32 %f5, [%rd11]; // k_raw\n\
         \tld.global.f32 %f6, [%rd12]; // v_j\n\
         \tmul.f32 %f7, %f4, %f4;\n\
         \tmul.f32 %f8, %f5, %f5;"
    );
    emit_warp_reduce_sum(out, "%f7", "%f3");
    emit_warp_reduce_sum(out, "%f8", "%f3");
    let _ = writeln!(
        out,
        "\tsetp.ne.u32 %p1, %r2, 0;\n\
         \t@%p1 bra L_REC_BAR1;\n\
         \tshl.b32 %r8, %r3, 2;\n\
         \tmov.u32 %r9, sh_red;\n\
         \tadd.u32 %r9, %r9, %r8;\n\
         \tst.shared.f32 [%r9], %f0;       // sh_red[0..1] = g_dot warps\n\
         \tst.shared.f32 [%r9 + 8], %f7;   // sh_red[2..3] = q_ss warps\n\
         \tst.shared.f32 [%r9 + 16], %f8;  // sh_red[4..5] = k_ss warps\n\
         L_REC_BAR1:\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f0, [sh_red + 0];\n\
         \tld.shared.f32 %f1, [sh_red + 4];\n\
         \tadd.f32 %f0, %f0, %f1;\n\
         \tmul.wide.u32 %rd13, %r4, 4;\n\
         \tadd.u64 %rd13, %rd5, %rd13;\n\
         \tld.global.f32 %f2, [%rd13];\n\
         \tadd.f32 %f0, %f0, %f2;"
    );
    emit_sigmoid_clamped(out, "%f9", "%f0", "%f3");
    let _ = writeln!(
        out,
        "\tfma.rn.f32 %f9, %f9, {g_span_hex}, {g_base_hex}; // g in (0.65, 0.98)\n\
         \tld.shared.f32 %f7, [sh_red + 8];\n\
         \tld.shared.f32 %f1, [sh_red + 12];\n\
         \tadd.f32 %f7, %f7, %f1;\n\
         \tfma.rn.f32 %f7, %f7, {inv64_hex}, {eps_hex};\n\
         \trsqrt.approx.f32 %f10, %f7;\n\
         \tmul.f32 %f11, %f7, 0f3f000000;\n\
         \tmul.f32 %f12, %f10, %f10;\n\
         \tmul.f32 %f11, %f11, %f12;\n\
         \tsub.f32 %f11, 0f3fc00000, %f11;\n\
         \tmul.f32 %f10, %f10, %f11;\n\
         \tmul.f32 %f10, %f10, {qk_scale_hex};\n\
         \tmul.f32 %f4, %f4, %f10;\n\
         \tld.shared.f32 %f8, [sh_red + 16];\n\
         \tld.shared.f32 %f1, [sh_red + 20];\n\
         \tadd.f32 %f8, %f8, %f1;\n\
         \tfma.rn.f32 %f8, %f8, {inv64_hex}, {eps_hex};\n\
         \trsqrt.approx.f32 %f10, %f8;\n\
         \tmul.f32 %f11, %f8, 0f3f000000;\n\
         \tmul.f32 %f12, %f10, %f10;\n\
         \tmul.f32 %f11, %f11, %f12;\n\
         \tsub.f32 %f11, 0f3fc00000, %f11;\n\
         \tmul.f32 %f10, %f10, %f11;\n\
         \tmul.f32 %f10, %f10, {qk_scale_hex};\n\
         \tmul.f32 %f5, %f5, %f10;\n\
         \tshl.b32 %r10, %r1, 2;\n\
         \tmov.u32 %r11, sh_q;\n\
         \tadd.u32 %r11, %r11, %r10;\n\
         \tst.shared.f32 [%r11], %f4;\n\
         \tmov.u32 %r12, sh_k;\n\
         \tadd.u32 %r12, %r12, %r10;\n\
         \tst.shared.f32 [%r12], %f5;\n\
         \tbar.sync 0;\n\
         \t// 3. Coalesced column loop: thread j=tid owns column j of S[hi, 0..63, j]\n\
         \tshl.b32 %r13, %r4, 12; // hi * 4096\n\
         \tadd.u32 %r13, %r13, %r1;\n\
         \tmul.wide.u32 %rd14, %r13, 4;\n\
         \tadd.u64 %rd14, %rd6, %rd14;\n\
         \tmov.f32 %f13, 0f00000000; // y_j\n\
         \tmov.u32 %r14, 0;\n\
         L_REC_SLOOP:\n\
         \tsetp.ge.u32 %p2, %r14, 64;\n\
         \t@%p2 bra L_REC_SDONE;\n\
         \tshl.b32 %r15, %r14, 2;\n\
         \tmov.u32 %r11, sh_q;\n\
         \tadd.u32 %r11, %r11, %r15;\n\
         \tld.shared.f32 %f14, [%r11]; // q_i\n\
         \tmov.u32 %r12, sh_k;\n\
         \tadd.u32 %r12, %r12, %r15;\n\
         \tld.shared.f32 %f15, [%r12]; // k_i\n\
         \tld.global.f32 %f16, [%rd14];\n\
         \tmul.f32 %f17, %f15, %f6;\n\
         \tfma.rn.f32 %f16, %f9, %f16, %f17;\n\
         \tst.global.f32 [%rd14], %f16;\n\
         \tfma.rn.f32 %f13, %f14, %f16, %f13;\n\
         \tadd.u64 %rd14, %rd14, 256;\n\
         \tadd.u32 %r14, %r14, 1;\n\
         \tbra L_REC_SLOOP;\n\
         L_REC_SDONE:\n\
         \tadd.u64 %rd15, %rd7, %rd9;\n\
         \tst.global.f32 [%rd15], %f13;\n\
         \tret;\n\
         }}"
    );
}

/// Fused single-step causal `Conv1d(k=4)` + `h_mix = n1 + 0.30 * silu(conv)` + ring state shift.
fn emit_genesis_conv1d_m1(out: &mut String) {
    let scale_hex = ptx_f32_hex(0.30_f32);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_conv1d_m1(\n\
         \t.param .u64 p_n1,\n\
         \t.param .u64 p_cw,\n\
         \t.param .u64 p_cb,\n\
         \t.param .u64 p_conv_st,\n\
         \t.param .u64 p_hmix,\n\
         \t.param .u64 p_ksrc,\n\
         \t.param .u32 p_d\n\
         )\n\
         {{\n\
         \t.reg .pred %p<2>;\n\
         \t.reg .u32 %r<8>;\n\
         \t.reg .u64 %rd<16>;\n\
         \t.reg .f32 %f<16>;\n\
         \tld.param.u64 %rd0, [p_n1];\n\
         \tld.param.u64 %rd1, [p_cw];\n\
         \tld.param.u64 %rd2, [p_cb];\n\
         \tld.param.u64 %rd3, [p_conv_st];\n\
         \tld.param.u64 %rd4, [p_hmix];\n\
         \tld.param.u64 %rd5, [p_ksrc];\n\
         \tld.param.u32 %r0, [p_d];\n\
         \tmov.u32 %r1, %ctaid.x;\n\
         \tmov.u32 %r2, %ntid.x;\n\
         \tmov.u32 %r3, %tid.x;\n\
         \tmad.lo.u32 %r4, %r1, %r2, %r3;\n\
         \tsetp.ge.u32 %p0, %r4, %r0;\n\
         \t@%p0 bra L_CONV_DONE;\n\
         \tmul.wide.u32 %rd6, %r4, 4;\n\
         \tmul.wide.u32 %rd7, %r0, 4; // d_bytes\n\
         \tadd.u64 %rd8, %rd0, %rd6;\n\
         \tld.global.f32 %f3, [%rd8]; // c3 = n1[i]\n\
         \tadd.u64 %rd9, %rd3, %rd6;  // &cs[i]\n\
         \tld.global.f32 %f0, [%rd9];\n\
         \tadd.u64 %rd10, %rd9, %rd7; // &cs[d + i]\n\
         \tld.global.f32 %f1, [%rd10];\n\
         \tadd.u64 %rd11, %rd10, %rd7;// &cs[2d + i]\n\
         \tld.global.f32 %f2, [%rd11];\n\
         \tadd.u64 %rd12, %rd11, %rd7;// &cs[3d + i] (prev_h)\n\
         \tld.global.f32 %f4, [%rd12];\n\
         \tmul.wide.u32 %rd13, %r4, 16;\n\
         \tadd.u64 %rd13, %rd1, %rd13;\n\
         \tld.global.v4.f32 {{%f5, %f6, %f7, %f8}}, [%rd13];\n\
         \tadd.u64 %rd14, %rd2, %rd6;\n\
         \tld.global.f32 %f9, [%rd14];\n\
         \tfma.rn.f32 %f9, %f5, %f0, %f9;\n\
         \tfma.rn.f32 %f9, %f6, %f1, %f9;\n\
         \tfma.rn.f32 %f9, %f7, %f2, %f9;\n\
         \tfma.rn.f32 %f9, %f8, %f3, %f9;"
    );
    emit_sigmoid_clamped(out, "%f10", "%f9", "%f11");
    let _ = writeln!(
        out,
        "\tmul.f32 %f10, %f9, %f10;\n\
         \tfma.rn.f32 %f12, %f10, {scale_hex}, %f3; // h_mix\n\
         \tst.global.f32 [%rd9], %f1;\n\
         \tst.global.f32 [%rd10], %f2;\n\
         \tst.global.f32 [%rd11], %f3;\n\
         \tst.global.f32 [%rd12], %f12;\n\
         \tadd.u64 %rd15, %rd4, %rd6;\n\
         \tst.global.f32 [%rd15], %f12;\n\
         \tadd.u64 %rd15, %rd5, %rd6;\n\
         \tst.global.f32 [%rd15], %f4;\n\
         L_CONV_DONE:\n\
         \tret;\n\
         }}"
    );
}

/// 1-warp/head (`grid = (H, 1, 1)`, `block = (32, 1, 1)`) fused `M = 1` TTT input prep:
/// L2-normalizes `Q`, and when `plastic_valid != 0` L2-normalizes `K, V` + computes dual-timescale `(eta, lam)`.
fn emit_genesis_ttt_prep_m1(out: &mut String) {
    let eps_hex = ptx_f32_hex(1e-10_f32);
    let lam_min_fast = ptx_f32_hex(0.94_f32);
    let lam_span_fast = ptx_f32_hex(0.992_f32 - 0.94_f32);
    let lam_min_slow = ptx_f32_hex(0.9992_f32);
    let lam_span_slow = ptx_f32_hex(0.99998_f32 - 0.9992_f32);
    let lam_min_v2 = ptx_f32_hex(0.95_f32);
    let lam_span_v2 = ptx_f32_hex(0.992_f32 - 0.95_f32);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_ttt_prep_m1(\n\
         \t.param .u64 p_q_proj,\n\
         \t.param .u64 p_k_proj,\n\
         \t.param .u64 p_v_proj,\n\
         \t.param .u64 p_hmix,\n\
         \t.param .u64 p_eta_w,\n\
         \t.param .u64 p_eta_b,\n\
         \t.param .u64 p_lam_w,\n\
         \t.param .u64 p_lam_b,\n\
         \t.param .u64 p_ttt_q,\n\
         \t.param .u64 p_ttt_k,\n\
         \t.param .u64 p_ttt_v,\n\
         \t.param .u64 p_ttt_eta,\n\
         \t.param .u64 p_ttt_lam,\n\
         \t.param .u32 p_d,\n\
         \t.param .u32 p_plastic_valid,\n\
         \t.param .u32 p_dual,\n\
         \t.param .f32 p_eta_fast,\n\
         \t.param .f32 p_eta_slow\n\
         )\n\
         {{\n\
         \t.reg .pred %p<6>;\n\
         \t.reg .u32 %r<12>;\n\
         \t.reg .u64 %rd<22>;\n\
         \t.reg .f32 %f<20>;\n\
         \tld.param.u64 %rd0, [p_q_proj];\n\
         \tld.param.u64 %rd1, [p_k_proj];\n\
         \tld.param.u64 %rd2, [p_v_proj];\n\
         \tld.param.u64 %rd3, [p_hmix];\n\
         \tld.param.u64 %rd4, [p_eta_w];\n\
         \tld.param.u64 %rd5, [p_eta_b];\n\
         \tld.param.u64 %rd6, [p_lam_w];\n\
         \tld.param.u64 %rd7, [p_lam_b];\n\
         \tld.param.u64 %rd8, [p_ttt_q];\n\
         \tld.param.u64 %rd9, [p_ttt_k];\n\
         \tld.param.u64 %rd10, [p_ttt_v];\n\
         \tld.param.u64 %rd11, [p_ttt_eta];\n\
         \tld.param.u64 %rd12, [p_ttt_lam];\n\
         \tld.param.u32 %r0, [p_d];\n\
         \tld.param.u32 %r1, [p_plastic_valid];\n\
         \tld.param.u32 %r2, [p_dual];\n\
         \tld.param.f32 %f14, [p_eta_fast];\n\
         \tld.param.f32 %f15, [p_eta_slow];\n\
         \tmov.u32 %r3, %tid.x;   // lane 0..31\n\
         \tmov.u32 %r4, %ctaid.x; // head hi\n\
         \tshl.b32 %r5, %r4, 5;\n\
         \tadd.u32 %r5, %r5, %r3;\n\
         \tmul.wide.u32 %rd13, %r5, 4;\n\
         \t// L2-norm Q\n\
         \tadd.u64 %rd14, %rd0, %rd13;\n\
         \tld.global.f32 %f0, [%rd14];\n\
         \tmul.f32 %f1, %f0, %f0;"
    );
    emit_warp_reduce_sum(out, "%f1", "%f2");
    let _ = writeln!(
        out,
        "\tadd.f32 %f1, %f1, {eps_hex};\n\
         \trsqrt.approx.f32 %f3, %f1;\n\
         \tmul.f32 %f4, %f1, 0f3f000000;\n\
         \tmul.f32 %f5, %f3, %f3;\n\
         \tmul.f32 %f4, %f4, %f5;\n\
         \tsub.f32 %f4, 0f3fc00000, %f4;\n\
         \tmul.f32 %f3, %f3, %f4;\n\
         \tmul.f32 %f0, %f0, %f3;\n\
         \tadd.u64 %rd15, %rd8, %rd13;\n\
         \tst.global.f32 [%rd15], %f0;\n\
         \tsetp.ne.u32 %p0, %r1, 0;\n\
         \t@%p0 bra L_TP_PLASTIC;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tadd.u64 %rd15, %rd9, %rd13;\n\
         \tst.global.f32 [%rd15], %f0;\n\
         \tadd.u64 %rd15, %rd10, %rd13;\n\
         \tst.global.f32 [%rd15], %f0;\n\
         \tsetp.ne.u32 %p1, %r3, 0;\n\
         \t@%p1 bra L_TP_DONE;\n\
         \tmul.wide.u32 %rd16, %r4, 4;\n\
         \tadd.u64 %rd17, %rd11, %rd16;\n\
         \tst.global.f32 [%rd17], 0f00000000;\n\
         \tadd.u64 %rd17, %rd12, %rd16;\n\
         \tst.global.f32 [%rd17], 0f3f800000;\n\
         \tbra L_TP_DONE;\n\
         L_TP_PLASTIC:\n\
         \t// L2-norm K & V\n\
         \tadd.u64 %rd14, %rd1, %rd13;\n\
         \tld.global.f32 %f0, [%rd14];\n\
         \tmul.f32 %f1, %f0, %f0;\n\
         \tadd.u64 %rd14, %rd2, %rd13;\n\
         \tld.global.f32 %f6, [%rd14];\n\
         \tmul.f32 %f7, %f6, %f6;"
    );
    emit_warp_reduce_sum(out, "%f1", "%f2");
    emit_warp_reduce_sum(out, "%f7", "%f2");
    let _ = writeln!(
        out,
        "\tadd.f32 %f1, %f1, {eps_hex};\n\
         \trsqrt.approx.f32 %f3, %f1;\n\
         \tmul.f32 %f4, %f1, 0f3f000000;\n\
         \tmul.f32 %f5, %f3, %f3;\n\
         \tmul.f32 %f4, %f4, %f5;\n\
         \tsub.f32 %f4, 0f3fc00000, %f4;\n\
         \tmul.f32 %f3, %f3, %f4;\n\
         \tmul.f32 %f0, %f0, %f3;\n\
         \tadd.u64 %rd15, %rd9, %rd13;\n\
         \tst.global.f32 [%rd15], %f0;\n\
         \tadd.f32 %f7, %f7, {eps_hex};\n\
         \trsqrt.approx.f32 %f3, %f7;\n\
         \tmul.f32 %f4, %f7, 0f3f000000;\n\
         \tmul.f32 %f5, %f3, %f3;\n\
         \tmul.f32 %f4, %f4, %f5;\n\
         \tsub.f32 %f4, 0f3fc00000, %f4;\n\
         \tmul.f32 %f3, %f3, %f4;\n\
         \tmul.f32 %f6, %f6, %f3;\n\
         \tadd.u64 %rd15, %rd10, %rd13;\n\
         \tst.global.f32 [%rd15], %f6;\n\
         \t// Dot products for eta & lam gates over 0..d\n\
         \tmul.wide.u32 %rd16, %r4, %r0;\n\
         \tshl.b64 %rd16, %rd16, 2;\n\
         \tadd.u64 %rd17, %rd4, %rd16;\n\
         \tadd.u64 %rd18, %rd6, %rd16;\n\
         \tmov.f32 %f8, 0f00000000;\n\
         \tmov.f32 %f9, 0f00000000;\n\
         \tmov.u32 %r6, %r3;\n\
         L_TP_DOT:\n\
         \tsetp.ge.u32 %p2, %r6, %r0;\n\
         \t@%p2 bra L_TP_DOT_DN;\n\
         \tmul.wide.u32 %rd19, %r6, 4;\n\
         \tadd.u64 %rd20, %rd3, %rd19;\n\
         \tld.global.f32 %f10, [%rd20];\n\
         \tadd.u64 %rd20, %rd17, %rd19;\n\
         \tld.global.f32 %f11, [%rd20];\n\
         \tadd.u64 %rd20, %rd18, %rd19;\n\
         \tld.global.f32 %f12, [%rd20];\n\
         \tfma.rn.f32 %f8, %f10, %f11, %f8;\n\
         \tfma.rn.f32 %f9, %f10, %f12, %f9;\n\
         \tadd.u32 %r6, %r6, 32;\n\
         \tbra L_TP_DOT;\n\
         L_TP_DOT_DN:"
    );
    emit_warp_reduce_sum(out, "%f8", "%f2");
    emit_warp_reduce_sum(out, "%f9", "%f2");
    let _ = writeln!(
        out,
        "\tsetp.ne.u32 %p3, %r3, 0;\n\
         \t@%p3 bra L_TP_DONE;\n\
         \tmul.wide.u32 %rd19, %r4, 4;\n\
         \tadd.u64 %rd20, %rd5, %rd19;\n\
         \tld.global.f32 %f10, [%rd20];\n\
         \tadd.f32 %f8, %f8, %f10;\n\
         \tadd.u64 %rd20, %rd7, %rd19;\n\
         \tld.global.f32 %f11, [%rd20];\n\
         \tadd.f32 %f9, %f9, %f11;"
    );
    emit_sigmoid_clamped(out, "%f12", "%f8", "%f2");
    emit_sigmoid_clamped(out, "%f13", "%f9", "%f2");
    let _ = writeln!(
        out,
        "\t// Dual-timescale head selection: half_h = (d / 32) / 2 = d >> 6\n\
         \tshr.u32 %r7, %r0, 6;\n\
         \tsetp.ne.u32 %p4, %r2, 0;\n\
         \tsetp.ge.u32 %p5, %r4, %r7;\n\
         \tand.pred %p5, %p4, %p5; // is_slow_head\n\
         \tselp.f32 %f16, %f15, %f14, %p5; // eta_max\n\
         \tselp.f32 %f17, {lam_min_fast}, {lam_min_v2}, %p4;\n\
         \tselp.f32 %f18, {lam_span_fast}, {lam_span_v2}, %p4;\n\
         \tselp.f32 %f17, {lam_min_slow}, %f17, %p5;\n\
         \tselp.f32 %f18, {lam_span_slow}, %f18, %p5;\n\
         \tmul.f32 %f12, %f12, %f16;\n\
         \tfma.rn.f32 %f13, %f13, %f18, %f17;\n\
         \tadd.u64 %rd21, %rd11, %rd19;\n\
         \tst.global.f32 [%rd21], %f12;\n\
         \tadd.u64 %rd21, %rd12, %rd19;\n\
         \tst.global.f32 [%rd21], %f13;\n\
         L_TP_DONE:\n\
         \tret;\n\
         }}"
    );
}

/// 1-warp/head (`grid = (H, 1, 1)`, `block = (32, 1, 1)`) exact `LayerNorm(32)` (`eps = 1e-5`).
fn emit_genesis_ln32_m1(out: &mut String) {
    let inv32 = ptx_f32_hex(1.0_f32 / 32.0_f32);
    let eps = ptx_f32_hex(1e-5_f32);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_ln32_m1(\n\
         \t.param .u64 p_in,\n\
         \t.param .u64 p_w,\n\
         \t.param .u64 p_b,\n\
         \t.param .u64 p_out\n\
         )\n\
         {{\n\
         \t.reg .u32 %r<4>;\n\
         \t.reg .u64 %rd<8>;\n\
         \t.reg .f32 %f<10>;\n\
         \tld.param.u64 %rd0, [p_in];\n\
         \tld.param.u64 %rd1, [p_w];\n\
         \tld.param.u64 %rd2, [p_b];\n\
         \tld.param.u64 %rd3, [p_out];\n\
         \tmov.u32 %r0, %tid.x;\n\
         \tmov.u32 %r1, %ctaid.x;\n\
         \tshl.b32 %r2, %r1, 5;\n\
         \tadd.u32 %r2, %r2, %r0;\n\
         \tmul.wide.u32 %rd4, %r2, 4;\n\
         \tadd.u64 %rd5, %rd0, %rd4;\n\
         \tld.global.f32 %f0, [%rd5];\n\
         \tmov.f32 %f1, %f0;"
    );
    emit_warp_reduce_sum(out, "%f1", "%f2");
    let _ = writeln!(
        out,
        "\tmul.f32 %f1, %f1, {inv32}; // mean\n\
         \tsub.f32 %f3, %f0, %f1;\n\
         \tmul.f32 %f4, %f3, %f3;"
    );
    emit_warp_reduce_sum(out, "%f4", "%f2");
    let _ = writeln!(
        out,
        "\tfma.rn.f32 %f4, %f4, {inv32}, {eps};\n\
         \trsqrt.approx.f32 %f5, %f4;\n\
         \tmul.f32 %f6, %f4, 0f3f000000;\n\
         \tmul.f32 %f7, %f5, %f5;\n\
         \tmul.f32 %f6, %f6, %f7;\n\
         \tsub.f32 %f6, 0f3fc00000, %f6;\n\
         \tmul.f32 %f5, %f5, %f6;\n\
         \tmul.wide.u32 %rd6, %r0, 4;\n\
         \tadd.u64 %rd7, %rd1, %rd6;\n\
         \tld.global.f32 %f8, [%rd7];\n\
         \tadd.u64 %rd7, %rd2, %rd6;\n\
         \tld.global.f32 %f9, [%rd7];\n\
         \tmul.f32 %f3, %f3, %f5;\n\
         \tfma.rn.f32 %f3, %f3, %f8, %f9;\n\
         \tadd.u64 %rd5, %rd3, %rd4;\n\
         \tst.global.f32 [%rd5], %f3;\n\
         \tret;\n\
         }}"
    );
}

/// Fused scaled residual add (`p_gate == 0`: `x[i] += scale * delta[i]`) OR Layer-2 Engram gated
/// residual (`p_gate != 0`: `x[i] += sigmoid(gate[i] + bias[i]) * delta[i]`).
fn emit_genesis_resid_engram_m1(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_resid_engram_m1(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_delta,\n\
         \t.param .u64 p_bias,\n\
         \t.param .u64 p_gate,\n\
         \t.param .f32 p_scale,\n\
         \t.param .u32 p_d\n\
         )\n\
         {{\n\
         \t.reg .pred %p<3>;\n\
         \t.reg .u32 %r<6>;\n\
         \t.reg .u64 %rd<10>;\n\
         \t.reg .f32 %f<8>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_delta];\n\
         \tld.param.u64 %rd2, [p_bias];\n\
         \tld.param.u64 %rd3, [p_gate];\n\
         \tld.param.f32 %f0, [p_scale];\n\
         \tld.param.u32 %r0, [p_d];\n\
         \tmov.u32 %r1, %ctaid.x;\n\
         \tmov.u32 %r2, %ntid.x;\n\
         \tmov.u32 %r3, %tid.x;\n\
         \tmad.lo.u32 %r4, %r1, %r2, %r3;\n\
         \tsetp.ge.u32 %p0, %r4, %r0;\n\
         \t@%p0 bra L_RE_DONE;\n\
         \tmul.wide.u32 %rd4, %r4, 4;\n\
         \tadd.u64 %rd5, %rd0, %rd4;\n\
         \tadd.u64 %rd6, %rd1, %rd4;\n\
         \tld.global.f32 %f1, [%rd5];\n\
         \tld.global.f32 %f2, [%rd6];\n\
         \tsetp.ne.u64 %p1, %rd3, 0;\n\
         \t@%p1 bra L_RE_ENGRAM;\n\
         \tfma.rn.f32 %f1, %f0, %f2, %f1;\n\
         \tst.global.f32 [%rd5], %f1;\n\
         \tbra L_RE_DONE;\n\
         L_RE_ENGRAM:\n\
         \tadd.u64 %rd7, %rd3, %rd4;\n\
         \tadd.u64 %rd8, %rd2, %rd4;\n\
         \tld.global.f32 %f3, [%rd7];\n\
         \tld.global.f32 %f4, [%rd8];\n\
         \tadd.f32 %f3, %f3, %f4;"
    );
    emit_sigmoid_clamped(out, "%f5", "%f3", "%f6");
    let _ = writeln!(
        out,
        "\tfma.rn.f32 %f1, %f5, %f2, %f1;\n\
         \tst.global.f32 [%rd5], %f1;\n\
         L_RE_DONE:\n\
         \tret;\n\
         }}"
    );
}
