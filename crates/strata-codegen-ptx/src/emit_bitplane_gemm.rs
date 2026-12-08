//! Milestone 68 — Zero-Spill Dual-Mode Residual Bit-Plane PTX Kernels (`BitPlane34` & `BitPlane24`).
//!
//! - **Mode 1 — Fast Draft (`M = 1`, VRAM-Only, 0 PCIe traffic):**
//!   * `strata_bp34_draft_gemv` & `strata_bp34_draft_gate_up_swiglu`: single 16B `ld.global.cs.v4.u32`
//!     per 32 weights (`Base3G32`, 4.0 bpw incl. `(s, m)`), 1-barrier double-buffered ping-pong `sh_x`,
//!     zero-`cvt` IEEE-754 `0x41000000 | (q_hi << 20)` -> `8.0 + q_hi`!
//!   * `strata_bp24_draft_gemv`: ultra-compact 3.0 bpw (`Base2G32`, 8B `v2.u32` + 4B `sm`), zero-`cvt`
//!     `0x40800000 | (q_hi << 21)` -> `4.0 + q_hi`!
//! - **Mode 2 — Exact Amortized Tree Verify (`M = 1..16`, 1x weight + residual read across all `M` tokens):**
//!   * `strata_bp34_verify_gemm` & `strata_bp24_verify_gemm`: fuses `q_full = (q_hi << 4) | q_lo` in
//!     registers via zero-`cvt` `0x43000000 | (q_full << 16)` -> `128.0 + q_full`, reconstructing
//!     `W_full = W_base + dW_res` with **0.00e0** weight error while amortizing PCIe DMA by `M`x!

use std::fmt::Write;

use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

fn emit_warp_reduce_sum(out: &mut String, val: &str, tmp: &str) {
    for off in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "\tshfl.sync.bfly.b32 {tmp}, {val}, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "\tadd.f32 {val}, {val}, {tmp};");
    }
}

fn emit_half_warp_reduce_sum(out: &mut String, val: &str, tmp: &str, mask_reg: &str) {
    for off in [8u32, 4, 2, 1] {
        let _ = writeln!(
            out,
            "\tshfl.sync.bfly.b32 {tmp}, {val}, {off}, 31, {mask_reg};"
        );
        let _ = writeln!(out, "\tadd.f32 {val}, {val}, {tmp};");
    }
}

/// Emit standalone verified PTX containing all 5 Milestone 68 Bit-Plane kernels.
pub fn emit_bitplane_gemm_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_bitplane_gemm_kernels(&mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all 5 Milestone 68 Bit-Plane kernels to a combined PTX module.
pub(crate) fn emit_bitplane_gemm_kernels(out: &mut String) {
    emit_bp34_draft(out, false);
    out.push('\n');
    emit_bp34_draft(out, true);
    out.push('\n');
    emit_bp34_verify_gemm(out);
    out.push('\n');
    emit_bp24_draft_gemv(out);
    out.push('\n');
    emit_bp24_verify_gemm(out);
}

#[allow(clippy::too_many_arguments)]
fn emit_bp3_contig_dual(
    out: &mut String,
    w_a: &str,
    w_b: &str,
    slot: u32,
    x_reg: &str,
    acc_a: &str,
    acc_b: &str,
    r_a: &str,
    r_b: &str,
    f_a: &str,
    f_b: &str,
) {
    let bit_pos = slot * 3;
    if bit_pos <= 20 {
        let sh = 20 - bit_pos;
        if sh == 0 {
            let _ = writeln!(out, "\tmov.u32 {r_a}, {w_a};");
            let _ = writeln!(out, "\tmov.u32 {r_b}, {w_b};");
        } else {
            let _ = writeln!(out, "\tshl.b32 {r_a}, {w_a}, {sh};");
            let _ = writeln!(out, "\tshl.b32 {r_b}, {w_b}, {sh};");
        }
    } else {
        let sh = bit_pos - 20;
        let _ = writeln!(out, "\tshr.u32 {r_a}, {w_a}, {sh};");
        let _ = writeln!(out, "\tshr.u32 {r_b}, {w_b}, {sh};");
    }
    // (r & 0x00700000) | 0x41000000 -> 8.0 + q_hi (exact 0-ULP IEEE-754!)
    let _ = writeln!(out, "\tlop3.b32 {r_a}, {r_a}, 7340032, 1090519040, 234;");
    let _ = writeln!(out, "\tlop3.b32 {r_b}, {r_b}, 7340032, 1090519040, 234;");
    let _ = writeln!(out, "\tmov.b32 {f_a}, {r_a};");
    let _ = writeln!(out, "\tmov.b32 {f_b}, {r_b};");
    let _ = writeln!(out, "\tfma.rn.f32 {acc_a}, {f_a}, {x_reg}, {acc_a};");
    let _ = writeln!(out, "\tfma.rn.f32 {acc_b}, {f_b}, {x_reg}, {acc_b};");
}

#[allow(clippy::too_many_arguments)]
fn emit_bp3_top2_dual(
    out: &mut String,
    wa: [&str; 3],
    wb: [&str; 3],
    x30: &str,
    x31: &str,
    acc_a: &str,
    acc_b: &str,
    t0: &str,
    t1: &str,
    f0: &str,
) {
    // q30: (w0 >> 10 & 0x00300000) | (w1 >> 8 & 0x00400000) | 0x41000000
    for (ws, acc) in [(wa, acc_a), (wb, acc_b)] {
        let _ = writeln!(
            out,
            "\tshr.u32 {t0}, {}, 10;\n\
             \tand.b32 {t0}, {t0}, 3145728;\n\
             \tshr.u32 {t1}, {}, 8;\n\
             \tand.b32 {t1}, {t1}, 4194304;\n\
             \tlop3.b32 {t0}, {t0}, {t1}, 1090519040, 254;\n\
             \tmov.b32 {f0}, {t0};\n\
             \tfma.rn.f32 {acc}, {f0}, {x30}, {acc};",
            ws[0], ws[1]
        );
    }
    // q31: (w1 >> 11 & 0x00100000) | (w2 >> 9 & 0x00600000) | 0x41000000
    for (ws, acc) in [(wa, acc_a), (wb, acc_b)] {
        let _ = writeln!(
            out,
            "\tshr.u32 {t0}, {}, 11;\n\
             \tand.b32 {t0}, {t0}, 1048576;\n\
             \tshr.u32 {t1}, {}, 9;\n\
             \tand.b32 {t1}, {t1}, 6291456;\n\
             \tlop3.b32 {t0}, {t0}, {t1}, 1090519040, 254;\n\
             \tmov.b32 {f0}, {t0};\n\
             \tfma.rn.f32 {acc}, {f0}, {x31}, {acc};",
            ws[1], ws[2]
        );
    }
}

/// Mode 1 — Fast VRAM-Only `BitPlane34` Draft GEMV & Fused Gate+Up SwiGLU (0 PCIe traffic!).
///
/// Reads ONLY `base_v4_words` (`16B` `v4.u32` / 32 weights = 4.0 bpw incl. scales), computing
/// centered base projection `y_draft = X @ (s * (16 * q_hi + 7.5) + m)`.
fn emit_bp34_draft(out: &mut String, is_gate_up_swiglu: bool) {
    let kname = if is_gate_up_swiglu {
        "strata_bp34_draft_gate_up_swiglu"
    } else {
        "strata_bp34_draft_gemv"
    };
    let pfx = if is_gate_up_swiglu {
        "BP34GU"
    } else {
        "BP34MV"
    };
    if is_gate_up_swiglu {
        let _ = writeln!(
            out,
            ".visible .entry {kname}(\n\
             \t.param .u64 p_x,\n\
             \t.param .u64 p_ba,\n\
             \t.param .u64 p_bb,\n\
             \t.param .u64 p_y,\n\
             \t.param .u32 p_rows,\n\
             \t.param .u32 p_cols\n\
             )"
        );
    } else {
        let _ = writeln!(
            out,
            ".visible .entry {kname}(\n\
             \t.param .u64 p_x,\n\
             \t.param .u64 p_base,\n\
             \t.param .u64 p_bias,\n\
             \t.param .u64 p_y,\n\
             \t.param .u32 p_rows,\n\
             \t.param .u32 p_cols\n\
             )"
        );
    }
    let _ = writeln!(
        out,
        "{{\n\
         \t.shared .align 16 .f32 sh_x[1152];\n\
         \t.reg .pred %p<9>;\n\
         \t.reg .b16 %h<6>;\n\
         \t.reg .u32 %r<39>;\n\
         \t.reg .u64 %rd<20>;\n\
         \t.reg .f32 %f<24>;\n\
         \tld.param.u64 %rd0, [p_x];"
    );
    if is_gate_up_swiglu {
        let _ = writeln!(
            out,
            "\tld.param.u64 %rd1, [p_ba];\n\
             \tld.param.u64 %rd2, [p_bb];\n\
             \tld.param.u64 %rd5, [p_y];"
        );
    } else {
        let _ = writeln!(
            out,
            "\tld.param.u64 %rd1, [p_base];\n\
             \tld.param.u64 %rd3, [p_bias];\n\
             \tld.param.u64 %rd5, [p_y];"
        );
    }
    let _ = writeln!(
        out,
        "\tld.param.u32 %r0, [p_rows];\n\
         \tld.param.u32 %r1, [p_cols];\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tand.b32 %r3, %r2, 15;\n\
         \tshr.u32 %r4, %r2, 4;\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tshr.u32 %r9, %r1, 1; // base_row_bytes = (cols/32) * 16 = cols / 2\n\
         \tshr.u32 %r28, %r2, 3;\n\
         \tand.b32 %r29, %r2, 7;\n\
         \tmul.lo.u32 %r30, %r28, 36;\n\
         \tshl.b32 %r29, %r29, 2;\n\
         \tadd.u32 %r30, %r30, %r29;\n\
         \tshl.b32 %r30, %r30, 2;\n\
         \tmov.u32 %r31, sh_x;\n\
         \tadd.u32 %r30, %r31, %r30;\n\
         \tmul.lo.u32 %r32, %r3, 144;\n\
         \tadd.u32 %r32, %r31, %r32;"
    );
    if is_gate_up_swiglu {
        let _ = writeln!(
            out,
            "\tshl.b32 %r6, %r5, 3;\n\
             \tadd.u32 %r6, %r6, %r4;\n\
             \tsetp.lt.u32 %p0, %r6, %r0;\n\
             \tselp.u32 %r33, %r6, 0, %p0;\n\
             \tmul.wide.u32 %rd6, %r33, %r9;\n\
             \tadd.u64 %rd7, %rd1, %rd6;\n\
             \tadd.u64 %rd8, %rd2, %rd6;"
        );
    } else {
        let _ = writeln!(
            out,
            "\tshl.b32 %r6, %r5, 4;\n\
             \tshl.b32 %r7, %r4, 1;\n\
             \tadd.u32 %r6, %r6, %r7;\n\
             \tsetp.lt.u32 %p0, %r6, %r0;\n\
             \tadd.u32 %r7, %r6, 1;\n\
             \tsetp.lt.u32 %p1, %r7, %r0;\n\
             \tselp.u32 %r33, %r6, 0, %p0;\n\
             \tmul.wide.u32 %rd6, %r33, %r9;\n\
             \tadd.u64 %rd7, %rd1, %rd6;\n\
             \tcvt.u64.u32 %rd12, %r9;\n\
             \tadd.u64 %rd13, %rd7, %rd12;\n\
             \tselp.u64 %rd8, %rd13, %rd7, %p1;"
        );
    }
    let _ = writeln!(
        out,
        "\tmov.f32 %f0, 0f00000000;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \tmov.u32 %r34, 0;\n\
         \tmov.u32 %r36, 0;\n\
         L_{pfx}_LOOP:\n\
         \tsetp.ge.u32 %p2, %r34, %r1;\n\
         \t@%p2 bra L_{pfx}_RED;\n\
         \tshl.b32 %r35, %r2, 2;\n\
         \tadd.u32 %r35, %r34, %r35;\n\
         \tsetp.lt.u32 %p8, %r35, %r1;\n\
         \tmov.f32 %f7, 0f00000000;\n\
         \tmov.f32 %f8, 0f00000000;\n\
         \tmov.f32 %f9, 0f00000000;\n\
         \tmov.f32 %f10, 0f00000000;\n\
         \t@%p8 mul.wide.u32 %rd16, %r35, 4;\n\
         \t@%p8 add.u64 %rd16, %rd0, %rd16;\n\
         \t@%p8 ld.global.ca.v4.f32 {{%f7, %f8, %f9, %f10}}, [%rd16];\n\
         \tadd.u32 %r37, %r30, %r36;\n\
         \tst.shared.v4.f32 [%r37], {{%f7, %f8, %f9, %f10}};\n\
         \tshl.b32 %r8, %r3, 5;\n\
         \tadd.u32 %r8, %r34, %r8;\n\
         \tsetp.lt.u32 %p6, %r8, %r1;\n\
         \t@%p6 shr.u32 %r11, %r8, 1;\n\
         \t@%p6 cvt.u64.u32 %rd14, %r11;\n\
         \t@%p6 add.u64 %rd15, %rd7, %rd14;\n\
         \t@%p6 add.u64 %rd17, %rd8, %rd14;\n\
         \t@%p6 ld.global.cs.v4.u32 {{%r12, %r13, %r14, %r15}}, [%rd15];\n\
         \t@%p6 ld.global.cs.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd17];\n\
         \tadd.u32 %r38, %r32, %r36;\n\
         \tbar.sync 0;\n\
         \t@!%p6 bra L_{pfx}_NEXT;\n\
         \tmov.b32 {{%h0, %h1}}, %r15;\n\
         \tmov.b32 {{%h2, %h3}}, %r19;\n\
         \tcvt.f32.f16 %f2, %h0;\n\
         \tcvt.f32.f16 %f18, %h1;\n\
         \tcvt.f32.f16 %f3, %h2;\n\
         \tcvt.f32.f16 %f19, %h3;\n\
         \tmov.f32 %f4, 0f00000000;\n\
         \tmov.f32 %f5, 0f00000000;\n\
         \tmov.f32 %f6, 0f00000000;"
    );
    let wa = ["%r12", "%r13", "%r14"];
    let wb = ["%r16", "%r17", "%r18"];
    let x_regs = ["%f7", "%f8", "%f9", "%f10"];
    for grp4 in 0..8usize {
        let byte_off = grp4 * 16;
        let _ = writeln!(
            out,
            "\tld.shared.v4.f32 {{%f7, %f8, %f9, %f10}}, [%r38 + {byte_off}];\n\
             \tadd.f32 %f11, %f7, %f8;\n\
             \tadd.f32 %f12, %f9, %f10;\n\
             \tadd.f32 %f11, %f11, %f12;\n\
             \tadd.f32 %f6, %f6, %f11;"
        );
        for (j, &xr) in x_regs.iter().enumerate() {
            let elem = grp4 * 4 + j;
            if elem < 30 {
                let wi = elem / 10;
                let slot = (elem % 10) as u32;
                emit_bp3_contig_dual(
                    out, wa[wi], wb[wi], slot, xr, "%f4", "%f5", "%r24", "%r25", "%f13", "%f14",
                );
            }
        }
        if grp4 == 7 {
            emit_bp3_top2_dual(
                out, wa, wb, "%f9", "%f10", "%f4", "%f5", "%r24", "%r25", "%f13",
            );
        }
    }
    // Centered base: (8 + q_hi) * (16 * s) + (m - 120.5 * s) == s * (16 * q_hi + 7.5) + m!
    let _ = writeln!(
        out,
        "\tfma.rn.f32 %f18, %f2, 0fc2f10000, %f18;\n\
         \tfma.rn.f32 %f19, %f3, 0fc2f10000, %f19;\n\
         \tmul.f32 %f2, %f2, 0f41800000;\n\
         \tmul.f32 %f3, %f3, 0f41800000;\n\
         \tfma.rn.f32 %f0, %f4, %f2, %f0;\n\
         \tfma.rn.f32 %f0, %f6, %f18, %f0;\n\
         \tfma.rn.f32 %f1, %f5, %f3, %f1;\n\
         \tfma.rn.f32 %f1, %f6, %f19, %f1;\n\
         L_{pfx}_NEXT:\n\
         \txor.b32 %r36, %r36, 2304;\n\
         \tadd.u32 %r34, %r34, 512;\n\
         \tbra L_{pfx}_LOOP;\n\
         L_{pfx}_RED:\n\
         \tand.b32 %r27, %r2, 16;\n\
         \tsetp.eq.u32 %p7, %r27, 0;\n\
         \tselp.u32 %r27, 65535, 4294901760, %p7;"
    );
    emit_half_warp_reduce_sum(out, "%f0", "%f15", "%r27");
    emit_half_warp_reduce_sum(out, "%f1", "%f15", "%r27");
    if is_gate_up_swiglu {
        let _ = writeln!(
            out,
            "\t@!%p0 bra L_{pfx}_DONE;\n\
             \tsetp.ne.u32 %p3, %r3, 0;\n\
             \t@%p3 bra L_{pfx}_DONE;\n\
             \tneg.f32 %f16, %f0;\n\
             \tmul.f32 %f16, %f16, 0f3fb8aa3b;\n\
             \tex2.approx.f32 %f16, %f16;\n\
             \tadd.f32 %f16, %f16, 0f3f800000;\n\
             \tdiv.rn.f32 %f17, %f0, %f16;\n\
             \tmul.f32 %f17, %f17, %f1;\n\
             \tmul.wide.u32 %rd19, %r6, 4;\n\
             \tadd.u64 %rd19, %rd5, %rd19;\n\
             \tst.global.f32 [%rd19], %f17;\n\
             L_{pfx}_DONE:\n\
             \tret;\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "\t@!%p0 bra L_{pfx}_DONE;\n\
             \tsetp.ne.u32 %p3, %r3, 0;\n\
             \t@%p3 bra L_{pfx}_DONE;\n\
             \tsetp.eq.u64 %p4, %rd3, 0;\n\
             \t@%p4 bra L_{pfx}_ST;\n\
             \tmul.wide.u32 %rd19, %r6, 4;\n\
             \tadd.u64 %rd17, %rd3, %rd19;\n\
             \tld.global.f32 %f16, [%rd17];\n\
             \tadd.f32 %f0, %f0, %f16;\n\
             \t@%p1 ld.global.f32 %f17, [%rd17 + 4];\n\
             \t@%p1 add.f32 %f1, %f1, %f17;\n\
             L_{pfx}_ST:\n\
             \tmul.wide.u32 %rd19, %r6, 4;\n\
             \tadd.u64 %rd19, %rd5, %rd19;\n\
             \tst.global.f32 [%rd19], %f0;\n\
             \t@%p1 st.global.f32 [%rd19 + 4], %f1;\n\
             L_{pfx}_DONE:\n\
             \tret;\n\
             }}"
        );
    }
}

/// Mode 2 — Exact Amortized `BitPlane34` Tree Verify GEMM (`M = 1..16`):
/// Reads VRAM `base_v4_words` + streamed `res_v4_words` ONCE across ALL `M` tokens, reconstructing
/// exact 7-bit `q_full = (q_hi << 4) | q_lo` in registers via `0x43000000 | (q_full << 16)`!
fn emit_bp34_verify_gemm(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_bp34_verify_gemm(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_base,\n\
         \t.param .u64 p_res,\n\
         \t.param .u64 p_bias,\n\
         \t.param .u64 p_y,\n\
         \t.param .u32 p_m,\n\
         \t.param .u32 p_rows,\n\
         \t.param .u32 p_cols\n\
         )\n\
         {{\n\
         \t.shared .align 4 .f32 sh_acc[64];\n\
         \t.reg .pred %p<7>;\n\
         \t.reg .b16 %h<2>;\n\
         \t.reg .u32 %r<32>;\n\
         \t.reg .u64 %rd<14>;\n\
         \t.reg .f32 %f<18>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_base];\n\
         \tld.param.u64 %rd2, [p_res];\n\
         \tld.param.u64 %rd3, [p_bias];\n\
         \tld.param.u64 %rd4, [p_y];\n\
         \tld.param.u32 %r0, [p_m];\n\
         \tld.param.u32 %r1, [p_rows];\n\
         \tld.param.u32 %r2, [p_cols];\n\
         \tmov.u32 %r3, %tid.x;\n\
         \tand.b32 %r4, %r3, 31;\n\
         \tshr.u32 %r5, %r3, 5;\n\
         \tmov.u32 %r6, %ctaid.x;\n\
         \tshl.b32 %r7, %r6, 2;\n\
         \tadd.u32 %r7, %r7, %r5;\n\
         \tsetp.ge.u32 %p0, %r7, %r1;\n\
         \t@%p0 bra L_BP34V_DONE;\n\
         \tshl.b32 %r8, %r5, 4;\n\
         \tsetp.lt.u32 %p1, %r4, 16;\n\
         \t@!%p1 bra L_BP34V_INIT;\n\
         \tadd.u32 %r9, %r8, %r4;\n\
         \tshl.b32 %r9, %r9, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r9;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tst.shared.f32 [%r10], %f0;\n\
         L_BP34V_INIT:\n\
         \tbar.warp.sync 0xffffffff;\n\
         \tshr.u32 %r11, %r2, 1; // row_bytes = (cols/32) * 16 = cols / 2\n\
         \tmul.wide.u32 %rd5, %r7, %r11;\n\
         \tadd.u64 %rd6, %rd2, %rd5; // res row\n\
         \tadd.u64 %rd5, %rd1, %rd5; // base row\n\
         \tmov.u32 %r13, 0;\n\
         L_BP34V_K:\n\
         \tsetp.ge.u32 %p2, %r13, %r2;\n\
         \t@%p2 bra L_BP34V_EPI;\n\
         \tshl.b32 %r14, %r4, 5;\n\
         \tadd.u32 %r14, %r13, %r14;\n\
         \tsetp.lt.u32 %p6, %r14, %r2;\n\
         \tmov.u32 %r15, 0;\n\
         \tmov.u32 %r16, 0;\n\
         \tmov.u32 %r17, 0;\n\
         \tmov.u32 %r18, 0;\n\
         \tmov.u32 %r24, 0;\n\
         \tmov.u32 %r25, 0;\n\
         \tmov.u32 %r26, 0;\n\
         \tmov.u32 %r27, 0;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.f32 %f14, 0f00000000;\n\
         \t@!%p6 bra L_BP34V_M_START;\n\
         \tshr.u32 %r20, %r14, 1;\n\
         \tcvt.u64.u32 %rd7, %r20;\n\
         \tadd.u64 %rd8, %rd6, %rd7;\n\
         \tadd.u64 %rd7, %rd5, %rd7;\n\
         \tld.global.cs.v4.u32 {{%r15, %r16, %r17, %r18}}, [%rd7];\n\
         \tld.global.cs.v4.u32 {{%r24, %r25, %r26, %r27}}, [%rd8];\n\
         \tmov.b32 {{%h0, %h1}}, %r18;\n\
         \tcvt.f32.f16 %f0, %h0;\n\
         \tcvt.f32.f16 %f14, %h1;\n\
         \tfma.rn.f32 %f14, %f0, 0fc3000000, %f14; // m - 128.0 * s\n\
         L_BP34V_M_START:\n\
         \tmov.u32 %r21, 0;\n\
         L_BP34V_M:\n\
         \tsetp.ge.u32 %p3, %r21, %r0;\n\
         \t@%p3 bra L_BP34V_NEXT_K;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \t@!%p6 bra L_BP34V_MRED;\n\
         \tmov.f32 %f2, 0f00000000;\n\
         \tmad.lo.u32 %r22, %r21, %r2, %r14;\n\
         \tmul.wide.u32 %rd9, %r22, 4;\n\
         \tadd.u64 %rd9, %rd0, %rd9;"
    );
    let bw = ["%r15", "%r16", "%r17"];
    let rw = ["%r24", "%r25", "%r26", "%r27"];
    let x_regs = ["%f3", "%f4", "%f5", "%f6"];
    for grp4 in 0..8usize {
        let off = grp4 * 16;
        let _ = writeln!(
            out,
            "\tld.global.ca.v4.f32 {{%f3, %f4, %f5, %f6}}, [%rd9 + {off}];\n\
             \tadd.f32 %f7, %f3, %f4;\n\
             \tadd.f32 %f8, %f5, %f6;\n\
             \tadd.f32 %f7, %f7, %f8;\n\
             \tadd.f32 %f2, %f2, %f7;"
        );
        let rwi = grp4 / 2;
        let rslot_base = ((grp4 % 2) * 4) as u32;
        for (j, &xr) in x_regs.iter().enumerate() {
            let elem = grp4 * 4 + j;
            // Extract q_hi -> bits 20..22 (`0x00700000 = 7340032`)
            if elem < 30 {
                let bwi = elem / 10;
                let bslot = (elem % 10) as u32;
                let bp = bslot * 3;
                if bp < 20 {
                    let _ = writeln!(out, "\tshl.b32 %r23, {}, {};", bw[bwi], 20 - bp);
                } else if bp > 20 {
                    let _ = writeln!(out, "\tshr.u32 %r23, {}, {};", bw[bwi], bp - 20);
                } else {
                    let _ = writeln!(out, "\tmov.u32 %r23, {};", bw[bwi]);
                }
                let _ = writeln!(out, "\tand.b32 %r23, %r23, 7340032;");
            } else if elem == 30 {
                let _ = writeln!(
                    out,
                    "\tshr.u32 %r23, {}, 10;\n\
                     \tand.b32 %r23, %r23, 3145728;\n\
                     \tshr.u32 %r28, {}, 8;\n\
                     \tand.b32 %r28, %r28, 4194304;\n\
                     \tor.b32 %r23, %r23, %r28;",
                    bw[0], bw[1]
                );
            } else {
                let _ = writeln!(
                    out,
                    "\tshr.u32 %r23, {}, 11;\n\
                     \tand.b32 %r23, %r23, 1048576;\n\
                     \tshr.u32 %r28, {}, 9;\n\
                     \tand.b32 %r28, %r28, 6291456;\n\
                     \tor.b32 %r23, %r23, %r28;",
                    bw[1], bw[2]
                );
            }
            // Extract q_lo -> bits 16..19 (`0x000f0000 = 983040`)
            let rp = (rslot_base + j as u32) * 4;
            if rp < 16 {
                let _ = writeln!(out, "\tshl.b32 %r29, {}, {};", rw[rwi], 16 - rp);
            } else if rp > 16 {
                let _ = writeln!(out, "\tshr.u32 %r29, {}, {};", rw[rwi], rp - 16);
            } else {
                let _ = writeln!(out, "\tmov.u32 %r29, {};", rw[rwi]);
            }
            let _ = writeln!(
                out,
                "\tand.b32 %r29, %r29, 983040;\n\
                 \tlop3.b32 %r23, %r23, %r29, 1124073472, 254;\n\
                 \tmov.b32 %f9, %r23;\n\
                 \tfma.rn.f32 %f1, %f9, {xr}, %f1;"
            );
        }
    }
    let _ = writeln!(
        out,
        "\tmul.f32 %f1, %f1, %f0;\n\
         \tfma.rn.f32 %f1, %f2, %f14, %f1;\n\
         L_BP34V_MRED:"
    );
    emit_warp_reduce_sum(out, "%f1", "%f10");
    let _ = writeln!(
        out,
        "\tsetp.eq.u32 %p4, %r4, 0;\n\
         \t@!%p4 bra L_BP34V_M_NEXT;\n\
         \tadd.u32 %r22, %r8, %r21;\n\
         \tshl.b32 %r22, %r22, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r22;\n\
         \tld.shared.f32 %f11, [%r10];\n\
         \tadd.f32 %f11, %f11, %f1;\n\
         \tst.shared.f32 [%r10], %f11;\n\
         L_BP34V_M_NEXT:\n\
         \tadd.u32 %r21, %r21, 1;\n\
         \tbra L_BP34V_M;\n\
         L_BP34V_NEXT_K:\n\
         \tadd.u32 %r13, %r13, 1024;\n\
         \tbra L_BP34V_K;\n\
         L_BP34V_EPI:\n\
         \tbar.warp.sync 0xffffffff;\n\
         \tsetp.ge.u32 %p5, %r4, %r0;\n\
         \t@%p5 bra L_BP34V_DONE;\n\
         \tadd.u32 %r9, %r8, %r4;\n\
         \tshl.b32 %r9, %r9, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r9;\n\
         \tld.shared.f32 %f11, [%r10];\n\
         \tsetp.eq.u64 %p4, %rd3, 0;\n\
         \t@%p4 bra L_BP34V_ST;\n\
         \tmul.wide.u32 %rd10, %r7, 4;\n\
         \tadd.u64 %rd10, %rd3, %rd10;\n\
         \tld.global.f32 %f12, [%rd10];\n\
         \tadd.f32 %f11, %f11, %f12;\n\
         L_BP34V_ST:\n\
         \tmad.lo.u32 %r22, %r4, %r1, %r7;\n\
         \tmul.wide.u32 %rd11, %r22, 4;\n\
         \tadd.u64 %rd11, %rd4, %rd11;\n\
         \tst.global.f32 [%rd11], %f11;\n\
         L_BP34V_DONE:\n\
         \tret;\n\
         }}"
    );
}

/// Mode 1 (Ultra-Compact 3.0 bpw) — VRAM-Only `BitPlane24` (`Base2G32`) Draft GEMV!
fn emit_bp24_draft_gemv(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_bp24_draft_gemv(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_q2,\n\
         \t.param .u64 p_sm,\n\
         \t.param .u64 p_bias,\n\
         \t.param .u64 p_y,\n\
         \t.param .u32 p_rows,\n\
         \t.param .u32 p_cols\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_x[1152];\n\
         \t.reg .pred %p<9>;\n\
         \t.reg .b16 %h<6>;\n\
         \t.reg .u32 %r<39>;\n\
         \t.reg .u64 %rd<22>;\n\
         \t.reg .f32 %f<24>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_q2];\n\
         \tld.param.u64 %rd2, [p_sm];\n\
         \tld.param.u64 %rd3, [p_bias];\n\
         \tld.param.u64 %rd5, [p_y];\n\
         \tld.param.u32 %r0, [p_rows];\n\
         \tld.param.u32 %r1, [p_cols];\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tand.b32 %r3, %r2, 15;\n\
         \tshr.u32 %r4, %r2, 4;\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tshr.u32 %r9, %r1, 2;  // q2_row_bytes = cols / 4\n\
         \tshr.u32 %r10, %r1, 3; // sm_row_bytes = cols / 8\n\
         \tshr.u32 %r28, %r2, 3;\n\
         \tand.b32 %r29, %r2, 7;\n\
         \tmul.lo.u32 %r30, %r28, 36;\n\
         \tshl.b32 %r29, %r29, 2;\n\
         \tadd.u32 %r30, %r30, %r29;\n\
         \tshl.b32 %r30, %r30, 2;\n\
         \tmov.u32 %r31, sh_x;\n\
         \tadd.u32 %r30, %r31, %r30;\n\
         \tmul.lo.u32 %r32, %r3, 144;\n\
         \tadd.u32 %r32, %r31, %r32;\n\
         \tshl.b32 %r6, %r5, 4;\n\
         \tshl.b32 %r7, %r4, 1;\n\
         \tadd.u32 %r6, %r6, %r7;\n\
         \tsetp.lt.u32 %p0, %r6, %r0;\n\
         \tadd.u32 %r7, %r6, 1;\n\
         \tsetp.lt.u32 %p1, %r7, %r0;\n\
         \tselp.u32 %r33, %r6, 0, %p0;\n\
         \tmul.wide.u32 %rd6, %r33, %r9;\n\
         \tadd.u64 %rd7, %rd1, %rd6;\n\
         \tcvt.u64.u32 %rd12, %r9;\n\
         \tadd.u64 %rd13, %rd7, %rd12;\n\
         \tselp.u64 %rd8, %rd13, %rd7, %p1;\n\
         \tmul.wide.u32 %rd9, %r33, %r10;\n\
         \tadd.u64 %rd10, %rd2, %rd9;\n\
         \tcvt.u64.u32 %rd14, %r10;\n\
         \tadd.u64 %rd15, %rd10, %rd14;\n\
         \tselp.u64 %rd11, %rd15, %rd10, %p1;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \tmov.u32 %r34, 0;\n\
         \tmov.u32 %r36, 0;\n\
         L_BP24MV_LOOP:\n\
         \tsetp.ge.u32 %p2, %r34, %r1;\n\
         \t@%p2 bra L_BP24MV_RED;\n\
         \tshl.b32 %r35, %r2, 2;\n\
         \tadd.u32 %r35, %r34, %r35;\n\
         \tsetp.lt.u32 %p8, %r35, %r1;\n\
         \tmov.f32 %f7, 0f00000000;\n\
         \tmov.f32 %f8, 0f00000000;\n\
         \tmov.f32 %f9, 0f00000000;\n\
         \tmov.f32 %f10, 0f00000000;\n\
         \t@%p8 mul.wide.u32 %rd20, %r35, 4;\n\
         \t@%p8 add.u64 %rd20, %rd0, %rd20;\n\
         \t@%p8 ld.global.ca.v4.f32 {{%f7, %f8, %f9, %f10}}, [%rd20];\n\
         \tadd.u32 %r37, %r30, %r36;\n\
         \tst.shared.v4.f32 [%r37], {{%f7, %f8, %f9, %f10}};\n\
         \tshl.b32 %r8, %r3, 5;\n\
         \tadd.u32 %r8, %r34, %r8;\n\
         \tsetp.lt.u32 %p6, %r8, %r1;\n\
         \t@%p6 shr.u32 %r11, %r8, 2;\n\
         \t@%p6 cvt.u64.u32 %rd16, %r11;\n\
         \t@%p6 add.u64 %rd17, %rd7, %rd16;\n\
         \t@%p6 add.u64 %rd18, %rd8, %rd16;\n\
         \t@%p6 ld.global.cs.v2.u32 {{%r12, %r13}}, [%rd17];\n\
         \t@%p6 ld.global.cs.v2.u32 {{%r16, %r17}}, [%rd18];\n\
         \t@%p6 shr.u32 %r11, %r8, 3;\n\
         \t@%p6 cvt.u64.u32 %rd16, %r11;\n\
         \t@%p6 add.u64 %rd17, %rd10, %rd16;\n\
         \t@%p6 add.u64 %rd18, %rd11, %rd16;\n\
         \t@%p6 ld.global.cs.u32 %r21, [%rd17];\n\
         \t@%p6 ld.global.cs.u32 %r23, [%rd18];\n\
         \tadd.u32 %r38, %r32, %r36;\n\
         \tbar.sync 0;\n\
         \t@!%p6 bra L_BP24MV_NEXT;\n\
         \tmov.b32 {{%h0, %h1}}, %r21;\n\
         \tmov.b32 {{%h2, %h3}}, %r23;\n\
         \tcvt.f32.f16 %f2, %h0;\n\
         \tcvt.f32.f16 %f18, %h1;\n\
         \tcvt.f32.f16 %f3, %h2;\n\
         \tcvt.f32.f16 %f19, %h3;\n\
         \tmov.f32 %f4, 0f00000000;\n\
         \tmov.f32 %f5, 0f00000000;\n\
         \tmov.f32 %f6, 0f00000000;"
    );
    let wa = ["%r12", "%r13"];
    let wb = ["%r16", "%r17"];
    let x_regs = ["%f7", "%f8", "%f9", "%f10"];
    for grp4 in 0..8usize {
        let byte_off = grp4 * 16;
        let _ = writeln!(
            out,
            "\tld.shared.v4.f32 {{%f7, %f8, %f9, %f10}}, [%r38 + {byte_off}];\n\
             \tadd.f32 %f11, %f7, %f8;\n\
             \tadd.f32 %f12, %f9, %f10;\n\
             \tadd.f32 %f11, %f11, %f12;\n\
             \tadd.f32 %f6, %f6, %f11;"
        );
        let wi = grp4 / 4;
        let slot_base = ((grp4 % 4) * 4) as u32;
        for (j, &xr) in x_regs.iter().enumerate() {
            let bp = (slot_base + j as u32) * 2;
            if bp < 21 {
                let sh = 21 - bp;
                let _ = writeln!(out, "\tshl.b32 %r24, {}, {sh};", wa[wi]);
                let _ = writeln!(out, "\tshl.b32 %r25, {}, {sh};", wb[wi]);
            } else {
                let sh = bp - 21;
                let _ = writeln!(out, "\tshr.u32 %r24, {}, {sh};", wa[wi]);
                let _ = writeln!(out, "\tshr.u32 %r25, {}, {sh};", wb[wi]);
            }
            // (r & 0x00600000) | 0x40800000 -> 4.0 + q_hi (exact!)
            let _ = writeln!(
                out,
                "\tlop3.b32 %r24, %r24, 6291456, 1082130432, 234;\n\
                 \tlop3.b32 %r25, %r25, 6291456, 1082130432, 234;\n\
                 \tmov.b32 %f13, %r24;\n\
                 \tmov.b32 %f14, %r25;\n\
                 \tfma.rn.f32 %f4, %f13, {xr}, %f4;\n\
                 \tfma.rn.f32 %f5, %f14, {xr}, %f5;"
            );
        }
    }
    // Centered base: (4 + q_hi) * (16 * s) + (m - 56.5 * s) == s * (16 * q_hi + 7.5) + m!
    let _ = writeln!(
        out,
        "\tfma.rn.f32 %f18, %f2, 0fc2620000, %f18;\n\
         \tfma.rn.f32 %f19, %f3, 0fc2620000, %f19;\n\
         \tmul.f32 %f2, %f2, 0f41800000;\n\
         \tmul.f32 %f3, %f3, 0f41800000;\n\
         \tfma.rn.f32 %f0, %f4, %f2, %f0;\n\
         \tfma.rn.f32 %f0, %f6, %f18, %f0;\n\
         \tfma.rn.f32 %f1, %f5, %f3, %f1;\n\
         \tfma.rn.f32 %f1, %f6, %f19, %f1;\n\
         L_BP24MV_NEXT:\n\
         \txor.b32 %r36, %r36, 2304;\n\
         \tadd.u32 %r34, %r34, 512;\n\
         \tbra L_BP24MV_LOOP;\n\
         L_BP24MV_RED:\n\
         \tand.b32 %r27, %r2, 16;\n\
         \tsetp.eq.u32 %p7, %r27, 0;\n\
         \tselp.u32 %r27, 65535, 4294901760, %p7;"
    );
    emit_half_warp_reduce_sum(out, "%f0", "%f15", "%r27");
    emit_half_warp_reduce_sum(out, "%f1", "%f15", "%r27");
    let _ = writeln!(
        out,
        "\t@!%p0 bra L_BP24MV_DONE;\n\
         \tsetp.ne.u32 %p3, %r3, 0;\n\
         \t@%p3 bra L_BP24MV_DONE;\n\
         \tsetp.eq.u64 %p4, %rd3, 0;\n\
         \t@%p4 bra L_BP24MV_ST;\n\
         \tmul.wide.u32 %rd21, %r6, 4;\n\
         \tadd.u64 %rd17, %rd3, %rd21;\n\
         \tld.global.f32 %f16, [%rd17];\n\
         \tadd.f32 %f0, %f0, %f16;\n\
         \t@%p1 ld.global.f32 %f17, [%rd17 + 4];\n\
         \t@%p1 add.f32 %f1, %f1, %f17;\n\
         L_BP24MV_ST:\n\
         \tmul.wide.u32 %rd21, %r6, 4;\n\
         \tadd.u64 %rd21, %rd5, %rd21;\n\
         \tst.global.f32 [%rd21], %f0;\n\
         \t@%p1 st.global.f32 [%rd21 + 4], %f1;\n\
         L_BP24MV_DONE:\n\
         \tret;\n\
         }}"
    );
}

/// Mode 2 (Exact 6-bit) — Amortized `BitPlane24` Tree Verify GEMM (`M = 1..16`).
fn emit_bp24_verify_gemm(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_bp24_verify_gemm(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_q2,\n\
         \t.param .u64 p_sm,\n\
         \t.param .u64 p_res,\n\
         \t.param .u64 p_bias,\n\
         \t.param .u64 p_y,\n\
         \t.param .u32 p_m,\n\
         \t.param .u32 p_rows,\n\
         \t.param .u32 p_cols\n\
         )\n\
         {{\n\
         \t.shared .align 4 .f32 sh_acc[64];\n\
         \t.reg .pred %p<7>;\n\
         \t.reg .b16 %h<2>;\n\
         \t.reg .u32 %r<32>;\n\
         \t.reg .u64 %rd<16>;\n\
         \t.reg .f32 %f<18>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_q2];\n\
         \tld.param.u64 %rd2, [p_sm];\n\
         \tld.param.u64 %rd12, [p_res];\n\
         \tld.param.u64 %rd3, [p_bias];\n\
         \tld.param.u64 %rd4, [p_y];\n\
         \tld.param.u32 %r0, [p_m];\n\
         \tld.param.u32 %r1, [p_rows];\n\
         \tld.param.u32 %r2, [p_cols];\n\
         \tmov.u32 %r3, %tid.x;\n\
         \tand.b32 %r4, %r3, 31;\n\
         \tshr.u32 %r5, %r3, 5;\n\
         \tmov.u32 %r6, %ctaid.x;\n\
         \tshl.b32 %r7, %r6, 2;\n\
         \tadd.u32 %r7, %r7, %r5;\n\
         \tsetp.ge.u32 %p0, %r7, %r1;\n\
         \t@%p0 bra L_BP24V_DONE;\n\
         \tshl.b32 %r8, %r5, 4;\n\
         \tsetp.lt.u32 %p1, %r4, 16;\n\
         \t@!%p1 bra L_BP24V_INIT;\n\
         \tadd.u32 %r9, %r8, %r4;\n\
         \tshl.b32 %r9, %r9, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r9;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tst.shared.f32 [%r10], %f0;\n\
         L_BP24V_INIT:\n\
         \tbar.warp.sync 0xffffffff;\n\
         \tshr.u32 %r11, %r2, 2;  // q2 row bytes = cols / 4\n\
         \tshr.u32 %r12, %r2, 3;  // sm row bytes = cols / 8\n\
         \tshr.u32 %r30, %r2, 1;  // res row bytes = cols / 2\n\
         \tmul.wide.u32 %rd5, %r7, %r11;\n\
         \tadd.u64 %rd5, %rd1, %rd5;\n\
         \tmul.wide.u32 %rd6, %r7, %r12;\n\
         \tadd.u64 %rd6, %rd2, %rd6;\n\
         \tmul.wide.u32 %rd13, %r7, %r30;\n\
         \tadd.u64 %rd13, %rd12, %rd13;\n\
         \tmov.u32 %r13, 0;\n\
         L_BP24V_K:\n\
         \tsetp.ge.u32 %p2, %r13, %r2;\n\
         \t@%p2 bra L_BP24V_EPI;\n\
         \tshl.b32 %r14, %r4, 5;\n\
         \tadd.u32 %r14, %r13, %r14;\n\
         \tsetp.lt.u32 %p6, %r14, %r2;\n\
         \tmov.u32 %r15, 0;\n\
         \tmov.u32 %r16, 0;\n\
         \tmov.u32 %r24, 0;\n\
         \tmov.u32 %r25, 0;\n\
         \tmov.u32 %r26, 0;\n\
         \tmov.u32 %r27, 0;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.f32 %f14, 0f00000000;\n\
         \t@!%p6 bra L_BP24V_M_START;\n\
         \tshr.u32 %r20, %r14, 2;\n\
         \tcvt.u64.u32 %rd7, %r20;\n\
         \tadd.u64 %rd7, %rd5, %rd7;\n\
         \tld.global.cs.v2.u32 {{%r15, %r16}}, [%rd7];\n\
         \tshr.u32 %r20, %r14, 3;\n\
         \tcvt.u64.u32 %rd8, %r20;\n\
         \tadd.u64 %rd8, %rd6, %rd8;\n\
         \tld.global.cs.u32 %r18, [%rd8];\n\
         \tshr.u32 %r20, %r14, 1;\n\
         \tcvt.u64.u32 %rd14, %r20;\n\
         \tadd.u64 %rd14, %rd13, %rd14;\n\
         \tld.global.cs.v4.u32 {{%r24, %r25, %r26, %r27}}, [%rd14];\n\
         \tmov.b32 {{%h0, %h1}}, %r18;\n\
         \tcvt.f32.f16 %f0, %h0;\n\
         \tcvt.f32.f16 %f14, %h1;\n\
         \tfma.rn.f32 %f14, %f0, 0fc3000000, %f14;\n\
         L_BP24V_M_START:\n\
         \tmov.u32 %r21, 0;\n\
         L_BP24V_M:\n\
         \tsetp.ge.u32 %p3, %r21, %r0;\n\
         \t@%p3 bra L_BP24V_NEXT_K;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \t@!%p6 bra L_BP24V_MRED;\n\
         \tmov.f32 %f2, 0f00000000;\n\
         \tmad.lo.u32 %r22, %r21, %r2, %r14;\n\
         \tmul.wide.u32 %rd9, %r22, 4;\n\
         \tadd.u64 %rd9, %rd0, %rd9;"
    );
    let bw = ["%r15", "%r16"];
    let rw = ["%r24", "%r25", "%r26", "%r27"];
    let x_regs = ["%f3", "%f4", "%f5", "%f6"];
    for grp4 in 0..8usize {
        let off = grp4 * 16;
        let _ = writeln!(
            out,
            "\tld.global.ca.v4.f32 {{%f3, %f4, %f5, %f6}}, [%rd9 + {off}];\n\
             \tadd.f32 %f7, %f3, %f4;\n\
             \tadd.f32 %f8, %f5, %f6;\n\
             \tadd.f32 %f7, %f7, %f8;\n\
             \tadd.f32 %f2, %f2, %f7;"
        );
        let bwi = grp4 / 4;
        let bslot_base = ((grp4 % 4) * 4) as u32;
        let rwi = grp4 / 2;
        let rslot_base = ((grp4 % 2) * 4) as u32;
        for (j, &xr) in x_regs.iter().enumerate() {
            let bp = (bslot_base + j as u32) * 2;
            if bp < 20 {
                let _ = writeln!(out, "\tshl.b32 %r23, {}, {};", bw[bwi], 20 - bp);
            } else if bp > 20 {
                let _ = writeln!(out, "\tshr.u32 %r23, {}, {};", bw[bwi], bp - 20);
            } else {
                let _ = writeln!(out, "\tmov.u32 %r23, {};", bw[bwi]);
            }
            let _ = writeln!(out, "\tand.b32 %r23, %r23, 3145728;");
            let rp = (rslot_base + j as u32) * 4;
            if rp < 16 {
                let _ = writeln!(out, "\tshl.b32 %r29, {}, {};", rw[rwi], 16 - rp);
            } else if rp > 16 {
                let _ = writeln!(out, "\tshr.u32 %r29, {}, {};", rw[rwi], rp - 16);
            } else {
                let _ = writeln!(out, "\tmov.u32 %r29, {};", rw[rwi]);
            }
            let _ = writeln!(
                out,
                "\tand.b32 %r29, %r29, 983040;\n\
                 \tlop3.b32 %r23, %r23, %r29, 1124073472, 254;\n\
                 \tmov.b32 %f9, %r23;\n\
                 \tfma.rn.f32 %f1, %f9, {xr}, %f1;"
            );
        }
    }
    let _ = writeln!(
        out,
        "\tmul.f32 %f1, %f1, %f0;\n\
         \tfma.rn.f32 %f1, %f2, %f14, %f1;\n\
         L_BP24V_MRED:"
    );
    emit_warp_reduce_sum(out, "%f1", "%f10");
    let _ = writeln!(
        out,
        "\tsetp.eq.u32 %p4, %r4, 0;\n\
         \t@!%p4 bra L_BP24V_M_NEXT;\n\
         \tadd.u32 %r22, %r8, %r21;\n\
         \tshl.b32 %r22, %r22, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r22;\n\
         \tld.shared.f32 %f11, [%r10];\n\
         \tadd.f32 %f11, %f11, %f1;\n\
         \tst.shared.f32 [%r10], %f11;\n\
         L_BP24V_M_NEXT:\n\
         \tadd.u32 %r21, %r21, 1;\n\
         \tbra L_BP24V_M;\n\
         L_BP24V_NEXT_K:\n\
         \tadd.u32 %r13, %r13, 1024;\n\
         \tbra L_BP24V_K;\n\
         L_BP24V_EPI:\n\
         \tbar.warp.sync 0xffffffff;\n\
         \tsetp.ge.u32 %p5, %r4, %r0;\n\
         \t@%p5 bra L_BP24V_DONE;\n\
         \tadd.u32 %r9, %r8, %r4;\n\
         \tshl.b32 %r9, %r9, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r9;\n\
         \tld.shared.f32 %f11, [%r10];\n\
         \tsetp.eq.u64 %p4, %rd3, 0;\n\
         \t@%p4 bra L_BP24V_ST;\n\
         \tmul.wide.u32 %rd10, %r7, 4;\n\
         \tadd.u64 %rd10, %rd3, %rd10;\n\
         \tld.global.f32 %f12, [%rd10];\n\
         \tadd.f32 %f11, %f11, %f12;\n\
         L_BP24V_ST:\n\
         \tmad.lo.u32 %r22, %r4, %r1, %r7;\n\
         \tmul.wide.u32 %rd11, %r22, 4;\n\
         \tadd.u64 %rd11, %rd4, %rd11;\n\
         \tst.global.f32 [%rd11], %f11;\n\
         L_BP24V_DONE:\n\
         \tret;\n\
         }}"
    );
}
