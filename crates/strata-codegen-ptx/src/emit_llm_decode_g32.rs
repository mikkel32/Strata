//! Milestone 67 — Roofline v2 Group-32 (`W8Group32` & `W5Group32Asym`) Zero-Spill PTX Kernels.
//!
//! - `W8Group32` (`Q8_0`, 8.5 bpw): 16 weights/lane (`ld.global.cs.v4.u32`), 512 weights/warp iter
//!   (100% lane utilization on `cols = 1536`), zero-`cvt` IEEE-754 `0x43800000 | (b << 15) - 384.0`.
//! - `W5Group32Asym` (`Q5_1`, 6.0 bpw): 16-lane half-warp = 512 weights/iter (100% lane utilization
//!   on `cols = 1536`, 97.1% on `cols = 8960`), naturally aligned `ld.global.cs.v4.u32` +
//!   `ld.global.cs.v2.u32`, 30/32 contiguous 5-bit fields unpacked via 2 INT32 ops (`shl/shr` +
//!   `lop3` -> `32.0 + q`), plus `m_adj = fma(-32.0, s, m)` (only 2.9 INT32 ops/byte = 100% HBM bound!).

use std::fmt::Write;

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

/// Append all M67 Group-32 (`W8Group32` + `W5Group32Asym`) PTX kernels.
pub(crate) fn emit_llm_decode_g32_kernels(out: &mut String) {
    emit_llm_embed_row_w8_g32(out, false);
    out.push('\n');
    emit_llm_embed_row_w8_g32(out, true);
    out.push('\n');
    emit_llm_matvec_w8_g32(out, false);
    out.push('\n');
    emit_llm_matvec_w8_g32(out, true);
    out.push('\n');
    emit_llm_gemm_smallm_w8_g32(out);
    out.push('\n');
    emit_llm_matvec_w5_g32_asym(out, false);
    out.push('\n');
    emit_llm_matvec_w5_g32_asym(out, true);
    out.push('\n');
    emit_llm_gemm_smallm_w5_g32_asym(out);
    out.push('\n');
    emit_llm_matvec_w4_g32_asym(out, false);
    out.push('\n');
    emit_llm_matvec_w4_g32_asym(out, true);
    out.push('\n');
    emit_llm_gemm_smallm_w4_g32_asym(out);
}

/// Decode one row of a `W8Group32` (`Q8_0`) embedding table directly into `out[0..d]` (`f32`).
fn emit_llm_embed_row_w8_g32(out: &mut String, indirect: bool) {
    let kname = if indirect {
        "strata_rt_llm_embed_row_w8_g32_indirect"
    } else {
        "strata_rt_llm_embed_row_w8_g32"
    };
    let pfx = if indirect { "EMBW8I" } else { "EMBW8" };
    if indirect {
        let _ = writeln!(
            out,
            ".visible .entry {kname}(\n\
             \t.param .u64 p_q,\n\
             \t.param .u64 p_s,\n\
             \t.param .u64 p_out,\n\
             \t.param .u64 p_meta,\n\
             \t.param .u32 p_d,\n\
             \t.param .u32 p_vocab\n\
             )"
        );
    } else {
        let _ = writeln!(
            out,
            ".visible .entry {kname}(\n\
             \t.param .u64 p_q,\n\
             \t.param .u64 p_s,\n\
             \t.param .u64 p_out,\n\
             \t.param .u32 p_tok,\n\
             \t.param .u32 p_d\n\
             )"
        );
    }
    let _ = writeln!(
        out,
        "{{\n\
         \t.reg .pred %p<2>;\n\
         \t.reg .b16 %h<2>;\n\
         \t.reg .u32 %r<16>;\n\
         \t.reg .u64 %rd<10>;\n\
         \t.reg .f32 %f<6>;\n\
         \tld.param.u64 %rd0, [p_q];\n\
         \tld.param.u64 %rd1, [p_s];\n\
         \tld.param.u64 %rd2, [p_out];"
    );
    if indirect {
        let _ = writeln!(
            out,
            "\tld.param.u64 %rd3, [p_meta];\n\
             \tld.param.u32 %r1, [p_d];\n\
             \tld.param.u32 %r2, [p_vocab];\n\
             \tmov.u32 %r3, %ctaid.x;\n\
             \tmov.u32 %r4, %ntid.x;\n\
             \tmov.u32 %r5, %tid.x;\n\
             \tmad.lo.u32 %r6, %r3, %r4, %r5;\n\
             \tsetp.ge.u32 %p0, %r6, %r1;\n\
             \t@%p0 bra L_{pfx}_DONE;\n\
             \tld.global.u32 %r0, [%rd3];\n\
             \trem.u32 %r0, %r0, %r2;"
        );
    } else {
        let _ = writeln!(
            out,
            "\tld.param.u32 %r0, [p_tok];\n\
             \tld.param.u32 %r1, [p_d];\n\
             \tmov.u32 %r3, %ctaid.x;\n\
             \tmov.u32 %r4, %ntid.x;\n\
             \tmov.u32 %r5, %tid.x;\n\
             \tmad.lo.u32 %r6, %r3, %r4, %r5;\n\
             \tsetp.ge.u32 %p0, %r6, %r1;\n\
             \t@%p0 bra L_{pfx}_DONE;"
        );
    }
    let _ = writeln!(
        out,
        "\t// Byte offset in q_words = tok * d + idx; scale idx = tok * (d / 32) + (idx / 32)\n\
         \tmul.wide.u32 %rd4, %r0, %r1;\n\
         \tcvt.u64.u32 %rd5, %r6;\n\
         \tadd.u64 %rd6, %rd4, %rd5;\n\
         \tadd.u64 %rd6, %rd0, %rd6;\n\
         \tld.global.u8 %r7, [%rd6];\n\
         \tshl.b32 %r7, %r7, 15;\n\
         \tor.b32 %r7, %r7, 1132462080;\n\
         \tmov.b32 %f0, %r7;\n\
         \tsub.f32 %f0, %f0, 0f43c00000;\n\
         \tshr.u32 %r8, %r1, 5;\n\
         \tshr.u32 %r9, %r6, 5;\n\
         \tmul.wide.u32 %rd7, %r0, %r8;\n\
         \tcvt.u64.u32 %rd8, %r9;\n\
         \tadd.u64 %rd7, %rd7, %rd8;\n\
         \tshl.b64 %rd7, %rd7, 1;\n\
         \tadd.u64 %rd7, %rd1, %rd7;\n\
         \tld.global.b16 %h0, [%rd7];\n\
         \tcvt.f32.f16 %f1, %h0;\n\
         \tmul.f32 %f2, %f0, %f1;\n\
         \tshl.b64 %rd9, %rd5, 2;\n\
         \tadd.u64 %rd9, %rd2, %rd9;\n\
         \tst.global.f32 [%rd9], %f2;\n\
         L_{pfx}_DONE:\n\
         \tret;\n\
         }}"
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_w8_4byte_dual(
    out: &mut String,
    w_a: &str,
    w_b: &str,
    x_regs: [&str; 4],
    acc_a: &str,
    acc_b: &str,
    r_a: &str,
    r_b: &str,
    f_a: &str,
    f_b: &str,
) {
    for (j, &x_reg) in x_regs.iter().enumerate() {
        match j {
            0 => {
                let _ = writeln!(out, "\tshl.b32 {r_a}, {w_a}, 15;");
                let _ = writeln!(out, "\tshl.b32 {r_b}, {w_b}, 15;");
            }
            1 => {
                let _ = writeln!(out, "\tshl.b32 {r_a}, {w_a}, 7;");
                let _ = writeln!(out, "\tshl.b32 {r_b}, {w_b}, 7;");
            }
            2 => {
                let _ = writeln!(out, "\tshr.u32 {r_a}, {w_a}, 1;");
                let _ = writeln!(out, "\tshr.u32 {r_b}, {w_b}, 1;");
            }
            _ => {
                let _ = writeln!(out, "\tshr.u32 {r_a}, {w_a}, 9;");
                let _ = writeln!(out, "\tshr.u32 {r_b}, {w_b}, 9;");
            }
        }
        // (r & 0x007f8000) | 0x43800000 -> 256.0 + u8; then - 384.0 -> exact [-128..+127].
        let _ = writeln!(out, "\tlop3.b32 {r_a}, {r_a}, 8355840, 1132462080, 234;");
        let _ = writeln!(out, "\tlop3.b32 {r_b}, {r_b}, 8355840, 1132462080, 234;");
        let _ = writeln!(out, "\tmov.b32 {f_a}, {r_a};");
        let _ = writeln!(out, "\tmov.b32 {f_b}, {r_b};");
        let _ = writeln!(out, "\tsub.f32 {f_a}, {f_a}, 0f43c00000;");
        let _ = writeln!(out, "\tsub.f32 {f_b}, {f_b}, 0f43c00000;");
        let _ = writeln!(out, "\tfma.rn.f32 {acc_a}, {f_a}, {x_reg}, {acc_a};");
        let _ = writeln!(out, "\tfma.rn.f32 {acc_b}, {f_b}, {x_reg}, {acc_b};");
    }
}

/// Roofline 128-bit `W8Group32` (`Q8_0`, 8.5 bpw) GEMV (8 warps/CTA, 2 rows/warp = 16 rows/CTA)
/// OR Fused `Gate+Up SwiGLU` (8 warps/CTA, 1 fused row/warp = 8 rows/CTA).
/// 16 weights/lane => 512 weights/warp iter (100% lane utilization on `cols = 1536`!).
fn emit_llm_matvec_w8_g32(out: &mut String, is_gate_up_swiglu: bool) {
    let kname = if is_gate_up_swiglu {
        "strata_rt_llm_gate_up_swiglu_w8_g32"
    } else {
        "strata_rt_llm_matvec_w8_g32"
    };
    let pfx = if is_gate_up_swiglu { "GUW8" } else { "MVW8" };
    if is_gate_up_swiglu {
        let _ = writeln!(
            out,
            ".visible .entry {kname}(\n\
             \t.param .u64 p_x,\n\
             \t.param .u64 p_qa,\n\
             \t.param .u64 p_sa,\n\
             \t.param .u64 p_qb,\n\
             \t.param .u64 p_sb,\n\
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
             \t.param .u64 p_q,\n\
             \t.param .u64 p_s,\n\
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
         \t.reg .pred %p<8>;\n\
         \t.reg .b16 %h<4>;\n\
         \t.reg .u32 %r<28>;\n\
         \t.reg .u64 %rd<22>;\n\
         \t.reg .f32 %f<20>;\n\
         \tld.param.u64 %rd0, [p_x];"
    );
    if is_gate_up_swiglu {
        let _ = writeln!(
            out,
            "\tld.param.u64 %rd1, [p_qa];\n\
             \tld.param.u64 %rd2, [p_sa];\n\
             \tld.param.u64 %rd3, [p_qb];\n\
             \tld.param.u64 %rd4, [p_sb];\n\
             \tld.param.u64 %rd5, [p_y];"
        );
    } else {
        let _ = writeln!(
            out,
            "\tld.param.u64 %rd1, [p_q];\n\
             \tld.param.u64 %rd2, [p_s];\n\
             \tld.param.u64 %rd3, [p_bias];\n\
             \tld.param.u64 %rd5, [p_y];"
        );
    }
    let _ = writeln!(
        out,
        "\tld.param.u32 %r0, [p_rows];\n\
         \tld.param.u32 %r1, [p_cols];\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tand.b32 %r3, %r2, 31;  // lane\n\
         \tshr.u32 %r4, %r2, 5;   // warp 0..7\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tshr.u32 %r10, %r1, 4;  // s_row_bytes = (cols / 32) * 2"
    );
    if is_gate_up_swiglu {
        let _ = writeln!(
            out,
            "\tshl.b32 %r6, %r5, 3;\n\
             \tadd.u32 %r6, %r6, %r4;\n\
             \tsetp.ge.u32 %p0, %r6, %r0;\n\
             \t@%p0 bra L_{pfx}_DONE;\n\
             \tmul.wide.u32 %rd6, %r6, %r1;\n\
             \tadd.u64 %rd7, %rd1, %rd6;  // qa row\n\
             \tadd.u64 %rd8, %rd3, %rd6;  // qb row\n\
             \tmul.wide.u32 %rd9, %r6, %r10;\n\
             \tadd.u64 %rd10, %rd2, %rd9; // sa row\n\
             \tadd.u64 %rd11, %rd4, %rd9; // sb row"
        );
    } else {
        let _ = writeln!(
            out,
            "\tshl.b32 %r6, %r5, 4;\n\
             \tshl.b32 %r7, %r4, 1;\n\
             \tadd.u32 %r6, %r6, %r7;\n\
             \tsetp.ge.u32 %p0, %r6, %r0;\n\
             \t@%p0 bra L_{pfx}_DONE;\n\
             \tadd.u32 %r7, %r6, 1;\n\
             \tsetp.lt.u32 %p1, %r7, %r0;\n\
             \tmul.wide.u32 %rd6, %r6, %r1;\n\
             \tadd.u64 %rd7, %rd1, %rd6;  // q row A\n\
             \tcvt.u64.u32 %rd12, %r1;\n\
             \tadd.u64 %rd13, %rd7, %rd12;\n\
             \tselp.u64 %rd8, %rd13, %rd7, %p1;\n\
             \tmul.wide.u32 %rd9, %r6, %r10;\n\
             \tadd.u64 %rd10, %rd2, %rd9; // s row A\n\
             \tcvt.u64.u32 %rd14, %r10;\n\
             \tadd.u64 %rd15, %rd10, %rd14;\n\
             \tselp.u64 %rd11, %rd15, %rd10, %p1;"
        );
    }
    let _ = writeln!(
        out,
        "\tmov.f32 %f0, 0f00000000;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \tshl.b32 %r8, %r3, 4; // k = lane * 16 (512 weights / warp iter!)\n\
         L_{pfx}_LOOP:\n\
         \tsetp.ge.u32 %p2, %r8, %r1;\n\
         \t@%p2 bra L_{pfx}_RED;\n\
         \tcvt.u64.u32 %rd16, %r8;\n\
         \tadd.u64 %rd17, %rd7, %rd16;\n\
         \tadd.u64 %rd18, %rd8, %rd16;\n\
         \tld.global.cs.v4.u32 {{%r12, %r13, %r14, %r15}}, [%rd17];\n\
         \tld.global.cs.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd18];\n\
         \tshr.u32 %r20, %r8, 5; // group idx = k / 32\n\
         \tmul.wide.u32 %rd19, %r20, 2;\n\
         \tadd.u64 %rd17, %rd10, %rd19;\n\
         \tadd.u64 %rd18, %rd11, %rd19;\n\
         \tld.global.cs.b16 %h0, [%rd17];\n\
         \tld.global.cs.b16 %h1, [%rd18];\n\
         \tcvt.f32.f16 %f2, %h0;\n\
         \tcvt.f32.f16 %f3, %h1;\n\
         \tmul.wide.u32 %rd20, %r8, 4;\n\
         \tadd.u64 %rd20, %rd0, %rd20;\n\
         \tmov.f32 %f4, 0f00000000;\n\
         \tmov.f32 %f5, 0f00000000;"
    );
    let wa = ["%r12", "%r13", "%r14", "%r15"];
    let wb = ["%r16", "%r17", "%r18", "%r19"];
    for w_idx in 0..4usize {
        let byte_off = w_idx * 16;
        let _ = writeln!(
            out,
            "\tld.global.ca.v4.f32 {{%f6, %f7, %f8, %f9}}, [%rd20 + {byte_off}];"
        );
        emit_w8_4byte_dual(
            out,
            wa[w_idx],
            wb[w_idx],
            ["%f6", "%f7", "%f8", "%f9"],
            "%f4",
            "%f5",
            "%r21",
            "%r22",
            "%f10",
            "%f11",
        );
    }
    let _ = writeln!(
        out,
        "\tfma.rn.f32 %f0, %f4, %f2, %f0;\n\
         \tfma.rn.f32 %f1, %f5, %f3, %f1;\n\
         \tadd.u32 %r8, %r8, 512;\n\
         \tbra L_{pfx}_LOOP;\n\
         L_{pfx}_RED:"
    );
    emit_warp_reduce_sum(out, "%f0", "%f12");
    emit_warp_reduce_sum(out, "%f1", "%f12");
    if is_gate_up_swiglu {
        let _ = writeln!(
            out,
            "\tsetp.ne.u32 %p3, %r3, 0;\n\
             \t@%p3 bra L_{pfx}_DONE;\n\
             \tneg.f32 %f13, %f0;\n\
             \tmul.f32 %f13, %f13, 0f3fb8aa3b;\n\
             \tex2.approx.f32 %f13, %f13;\n\
             \tadd.f32 %f13, %f13, 0f3f800000;\n\
             \tdiv.rn.f32 %f14, %f0, %f13;\n\
             \tmul.f32 %f14, %f14, %f1;\n\
             \tmul.wide.u32 %rd21, %r6, 4;\n\
             \tadd.u64 %rd21, %rd5, %rd21;\n\
             \tst.global.f32 [%rd21], %f14;\n\
             L_{pfx}_DONE:\n\
             \tret;\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "\tsetp.ne.u32 %p3, %r3, 0;\n\
             \t@%p3 bra L_{pfx}_DONE;\n\
             \tsetp.eq.u64 %p4, %rd3, 0;\n\
             \t@%p4 bra L_{pfx}_ST;\n\
             \tmul.wide.u32 %rd21, %r6, 4;\n\
             \tadd.u64 %rd17, %rd3, %rd21;\n\
             \tld.global.f32 %f13, [%rd17];\n\
             \tadd.f32 %f0, %f0, %f13;\n\
             \t@%p1 ld.global.f32 %f14, [%rd17 + 4];\n\
             \t@%p1 add.f32 %f1, %f1, %f14;\n\
             L_{pfx}_ST:\n\
             \tmul.wide.u32 %rd21, %r6, 4;\n\
             \tadd.u64 %rd21, %rd5, %rd21;\n\
             \tst.global.f32 [%rd21], %f0;\n\
             \t@%p1 st.global.f32 [%rd21 + 4], %f1;\n\
             L_{pfx}_DONE:\n\
             \tret;\n\
             }}"
        );
    }
}

/// Batched Small-M (`M = 1..16`) Weight-Reuse `W8Group32` GEMM (1x HBM traffic across all `M` tokens!).
fn emit_llm_gemm_smallm_w8_g32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_gemm_smallm_w8_g32(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_s,\n\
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
         \t.reg .u32 %r<24>;\n\
         \t.reg .u64 %rd<14>;\n\
         \t.reg .f32 %f<16>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_q];\n\
         \tld.param.u64 %rd2, [p_s];\n\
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
         \t@%p0 bra L_SMW8_DONE;\n\
         \tsetp.lt.u32 %p1, %r4, 16;\n\
         \tshl.b32 %r8, %r5, 4;\n\
         \tadd.u32 %r9, %r8, %r4;\n\
         \tshl.b32 %r9, %r9, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r9;\n\
         \t@%p1 st.shared.f32 [%r10], 0f00000000;\n\
         \tshr.u32 %r12, %r2, 4;\n\
         \tmul.wide.u32 %rd5, %r7, %r2;\n\
         \tadd.u64 %rd5, %rd1, %rd5;\n\
         \tmul.wide.u32 %rd6, %r7, %r12;\n\
         \tadd.u64 %rd6, %rd2, %rd6;\n\
         \tmov.u32 %r13, 0;\n\
         L_SMW8_K:\n\
         \tsetp.ge.u32 %p2, %r13, %r2;\n\
         \t@%p2 bra L_SMW8_EPI;\n\
         \tshl.b32 %r14, %r4, 4;\n\
         \tadd.u32 %r14, %r13, %r14;\n\
         \tsetp.lt.u32 %p6, %r14, %r2;\n\
         \tmov.u32 %r15, 0;\n\
         \tmov.u32 %r16, 0;\n\
         \tmov.u32 %r17, 0;\n\
         \tmov.u32 %r18, 0;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \t@!%p6 bra L_SMW8_MLOOP_INIT;\n\
         \tcvt.u64.u32 %rd7, %r14;\n\
         \tadd.u64 %rd7, %rd5, %rd7;\n\
         \tld.global.cs.v4.u32 {{%r15, %r16, %r17, %r18}}, [%rd7];\n\
         \tshr.u32 %r20, %r14, 5;\n\
         \tmul.wide.u32 %rd8, %r20, 2;\n\
         \tadd.u64 %rd8, %rd6, %rd8;\n\
         \tld.global.cs.b16 %h0, [%rd8];\n\
         \tcvt.f32.f16 %f0, %h0;\n\
         L_SMW8_MLOOP_INIT:\n\
         \tmov.u32 %r21, 0;\n\
         L_SMW8_M:\n\
         \tsetp.ge.u32 %p3, %r21, %r0;\n\
         \t@%p3 bra L_SMW8_NEXT_K;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \t@!%p6 bra L_SMW8_MRED;\n\
         \tmad.lo.u32 %r22, %r21, %r2, %r14;\n\
         \tmul.wide.u32 %rd9, %r22, 4;\n\
         \tadd.u64 %rd9, %rd0, %rd9;"
    );
    let w_regs = ["%r15", "%r16", "%r17", "%r18"];
    for (w_idx, &w_r) in w_regs.iter().enumerate() {
        let byte_off = w_idx * 16;
        let _ = writeln!(
            out,
            "\tld.global.ca.v4.f32 {{%f2, %f3, %f4, %f5}}, [%rd9 + {byte_off}];"
        );
        for (j, &x_reg) in ["%f2", "%f3", "%f4", "%f5"].iter().enumerate() {
            match j {
                0 => {
                    let _ = writeln!(out, "\tshl.b32 %r23, {w_r}, 15;");
                }
                1 => {
                    let _ = writeln!(out, "\tshl.b32 %r23, {w_r}, 7;");
                }
                2 => {
                    let _ = writeln!(out, "\tshr.u32 %r23, {w_r}, 1;");
                }
                _ => {
                    let _ = writeln!(out, "\tshr.u32 %r23, {w_r}, 9;");
                }
            }
            let _ = writeln!(
                out,
                "\tlop3.b32 %r23, %r23, 8355840, 1132462080, 234;\n\
                 \tmov.b32 %f6, %r23;\n\
                 \tsub.f32 %f6, %f6, 0f43c00000;\n\
                 \tfma.rn.f32 %f1, %f6, {x_reg}, %f1;"
            );
        }
    }
    let _ = writeln!(
        out,
        "\tmul.f32 %f1, %f1, %f0;\n\
         L_SMW8_MRED:"
    );
    emit_warp_reduce_sum(out, "%f1", "%f7");
    let _ = writeln!(
        out,
        "\tsetp.eq.u32 %p4, %r4, 0;\n\
         \t@!%p4 bra L_SMW8_M_NEXT;\n\
         \tadd.u32 %r22, %r8, %r21;\n\
         \tshl.b32 %r22, %r22, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r22;\n\
         \tld.shared.f32 %f8, [%r10];\n\
         \tadd.f32 %f8, %f8, %f1;\n\
         \tst.shared.f32 [%r10], %f8;\n\
         L_SMW8_M_NEXT:\n\
         \tadd.u32 %r21, %r21, 1;\n\
         \tbra L_SMW8_M;\n\
         L_SMW8_NEXT_K:\n\
         \tadd.u32 %r13, %r13, 512;\n\
         \tbra L_SMW8_K;\n\
         L_SMW8_EPI:\n\
         \tbar.warp.sync 0xffffffff;\n\
         \tsetp.ge.u32 %p5, %r4, %r0;\n\
         \t@%p5 bra L_SMW8_DONE;\n\
         \tadd.u32 %r9, %r8, %r4;\n\
         \tshl.b32 %r9, %r9, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r9;\n\
         \tld.shared.f32 %f8, [%r10];\n\
         \tsetp.eq.u64 %p4, %rd3, 0;\n\
         \t@%p4 bra L_SMW8_ST;\n\
         \tmul.wide.u32 %rd10, %r7, 4;\n\
         \tadd.u64 %rd10, %rd3, %rd10;\n\
         \tld.global.f32 %f9, [%rd10];\n\
         \tadd.f32 %f8, %f8, %f9;\n\
         L_SMW8_ST:\n\
         \tmad.lo.u32 %r22, %r4, %r1, %r7;\n\
         \tmul.wide.u32 %rd11, %r22, 4;\n\
         \tadd.u64 %rd11, %rd4, %rd11;\n\
         \tst.global.f32 [%rd11], %f8;\n\
         L_SMW8_DONE:\n\
         \tret;\n\
         }}"
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_w5_g32_contig_dual(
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
    let bit_pos = slot * 5;
    if bit_pos < 18 {
        let sh = 18 - bit_pos;
        let _ = writeln!(out, "\tshl.b32 {r_a}, {w_a}, {sh};");
        let _ = writeln!(out, "\tshl.b32 {r_b}, {w_b}, {sh};");
    } else {
        let sh = bit_pos - 18;
        let _ = writeln!(out, "\tshr.u32 {r_a}, {w_a}, {sh};");
        let _ = writeln!(out, "\tshr.u32 {r_b}, {w_b}, {sh};");
    }
    // (r & 0x007c0000) | 0x42000000 -> 32.0 + q (exact!)
    let _ = writeln!(out, "\tlop3.b32 {r_a}, {r_a}, 8126464, 1107296256, 234;");
    let _ = writeln!(out, "\tlop3.b32 {r_b}, {r_b}, 8126464, 1107296256, 234;");
    let _ = writeln!(out, "\tmov.b32 {f_a}, {r_a};");
    let _ = writeln!(out, "\tmov.b32 {f_b}, {r_b};");
    let _ = writeln!(out, "\tfma.rn.f32 {acc_a}, {f_a}, {x_reg}, {acc_a};");
    let _ = writeln!(out, "\tfma.rn.f32 {acc_b}, {f_b}, {x_reg}, {acc_b};");
}

#[allow(clippy::too_many_arguments)]
fn emit_w5_g32_top2_dual(
    out: &mut String,
    wa: [&str; 5],
    wb: [&str; 5],
    x30: &str,
    x31: &str,
    acc_a: &str,
    acc_b: &str,
    t0: &str,
    t1: &str,
    t2: &str,
    f0: &str,
) {
    // q30 for A & B: w0[30..31]>>12 & 0x000c0000 | w1[30..31]>>10 & 0x00300000 | w2[30]>>8 & 0x00400000
    for (ws, acc) in [(wa, acc_a), (wb, acc_b)] {
        let _ = writeln!(
            out,
            "\tshr.u32 {t0}, {}, 12;\n\
             \tand.b32 {t0}, {t0}, 786432;\n\
             \tshr.u32 {t1}, {}, 10;\n\
             \tand.b32 {t1}, {t1}, 3145728;\n\
             \tshr.u32 {t2}, {}, 8;\n\
             \tand.b32 {t2}, {t2}, 4194304;\n\
             \tlop3.b32 {t0}, {t0}, {t1}, {t2}, 254;\n\
             \tor.b32 {t0}, {t0}, 1107296256;\n\
             \tmov.b32 {f0}, {t0};\n\
             \tfma.rn.f32 {acc}, {f0}, {x30}, {acc};",
            ws[0], ws[1], ws[2]
        );
    }
    // q31 for A & B: w2[31]>>13 & 0x00040000 | w3[30..31]>>11 & 0x00180000 | w4[30..31]>>9 & 0x00600000
    for (ws, acc) in [(wa, acc_a), (wb, acc_b)] {
        let _ = writeln!(
            out,
            "\tshr.u32 {t0}, {}, 13;\n\
             \tand.b32 {t0}, {t0}, 262144;\n\
             \tshr.u32 {t1}, {}, 11;\n\
             \tand.b32 {t1}, {t1}, 1572864;\n\
             \tshr.u32 {t2}, {}, 9;\n\
             \tand.b32 {t2}, {t2}, 6291456;\n\
             \tlop3.b32 {t0}, {t0}, {t1}, {t2}, 254;\n\
             \tor.b32 {t0}, {t0}, 1107296256;\n\
             \tmov.b32 {f0}, {t0};\n\
             \tfma.rn.f32 {acc}, {f0}, {x31}, {acc};",
            ws[2], ws[3], ws[4]
        );
    }
}

/// Roofline `W5Group32Asym` (`Q5_1`, 6.0 bpw) GEMV (4 warps = 128 threads/CTA = 8 half-warps ->
/// 16 rows/CTA -> 96 CTAs on `down_proj` for zero wave quantization!) OR Fused `Gate+Up SwiGLU`
/// (8 fused rows/CTA -> 1120 CTAs!).
///
/// Cooperatively caches each 512-float `x` tile ONCE per CTA in bank-conflict-free padded
/// `__shared__ float sh_x[16 * 36]` (`2.25 KiB`) while prefetching `q128`/`q64` weights concurrently!
fn emit_llm_matvec_w5_g32_asym(out: &mut String, is_gate_up_swiglu: bool) {
    let kname = if is_gate_up_swiglu {
        "strata_rt_llm_gate_up_swiglu_w5_g32_asym"
    } else {
        "strata_rt_llm_matvec_w5_g32_asym"
    };
    let pfx = if is_gate_up_swiglu { "GUW5A" } else { "MVW5A" };
    if is_gate_up_swiglu {
        let _ = writeln!(
            out,
            ".visible .entry {kname}(\n\
             \t.param .u64 p_x,\n\
             \t.param .u64 p_q128a,\n\
             \t.param .u64 p_q64a,\n\
             \t.param .u64 p_q128b,\n\
             \t.param .u64 p_q64b,\n\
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
             \t.param .u64 p_q128,\n\
             \t.param .u64 p_q64,\n\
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
         \t.shared .align 16 .f32 sh_x[1152]; // 2-slot ping-pong x (16x36 floats) = 1 bar.sync/tile!\n\
         \t.reg .pred %p<9>;\n\
         \t.reg .b16 %h<6>;\n\
         \t.reg .u32 %r<39>;\n\
         \t.reg .u64 %rd<22>;\n\
         \t.reg .f32 %f<24>;\n\
         \tld.param.u64 %rd0, [p_x];"
    );
    if is_gate_up_swiglu {
        let _ = writeln!(
            out,
            "\tld.param.u64 %rd1, [p_q128a];\n\
             \tld.param.u64 %rd2, [p_q64a];\n\
             \tld.param.u64 %rd3, [p_q128b];\n\
             \tld.param.u64 %rd4, [p_q64b];\n\
             \tld.param.u64 %rd5, [p_y];"
        );
    } else {
        let _ = writeln!(
            out,
            "\tld.param.u64 %rd1, [p_q128];\n\
             \tld.param.u64 %rd2, [p_q64];\n\
             \tld.param.u64 %rd3, [p_bias];\n\
             \tld.param.u64 %rd5, [p_y];"
        );
    }
    let _ = writeln!(
        out,
        "\tld.param.u32 %r0, [p_rows];\n\
         \tld.param.u32 %r1, [p_cols];\n\
         \tmov.u32 %r2, %tid.x;   // 0..127 (4 warps = 8 half-warps)\n\
         \tand.b32 %r3, %r2, 15;  // half-lane 0..15\n\
         \tshr.u32 %r4, %r2, 4;   // half-warp 0..7\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tshr.u32 %r9, %r1, 1;   // q128_row_bytes = cols/2\n\
         \tshr.u32 %r10, %r1, 2;  // q64_row_bytes  = cols/4\n\
         \t// Precompute CTA-cooperative sh_x store address for thread `tid` (4 floats/thread = 512 floats/CTA)\n\
         \tshr.u32 %r28, %r2, 3;       // blk = tid / 8 (0..15)\n\
         \tand.b32 %r29, %r2, 7;       // sub4 = tid & 7\n\
         \tmul.lo.u32 %r30, %r28, 36;\n\
         \tshl.b32 %r29, %r29, 2;\n\
         \tadd.u32 %r30, %r30, %r29;\n\
         \tshl.b32 %r30, %r30, 2;      // byte off in sh_x for st.shared.v4\n\
         \tmov.u32 %r31, sh_x;\n\
         \tadd.u32 %r30, %r31, %r30;   // sh_store_ptr\n\
         \tmul.lo.u32 %r32, %r3, 144;  // half_lane * 36 * 4\n\
         \tadd.u32 %r32, %r31, %r32;   // sh_load_base for this half-lane"
    );
    if is_gate_up_swiglu {
        // 8 fused rows / CTA (1 row per half-warp); clamp out-of-bounds rows safely so bar.sync never diverges!
        let _ = writeln!(
            out,
            "\tshl.b32 %r6, %r5, 3;\n\
             \tadd.u32 %r6, %r6, %r4;\n\
             \tsetp.lt.u32 %p0, %r6, %r0; // valid row\n\
             \tselp.u32 %r33, %r6, 0, %p0;\n\
             \tmul.wide.u32 %rd6, %r33, %r9;\n\
             \tadd.u64 %rd7, %rd1, %rd6;  // q128a row\n\
             \tadd.u64 %rd8, %rd3, %rd6;  // q128b row\n\
             \tmul.wide.u32 %rd9, %r33, %r10;\n\
             \tadd.u64 %rd10, %rd2, %rd9; // q64a row\n\
             \tadd.u64 %rd11, %rd4, %rd9; // q64b row"
        );
    } else {
        // 16 rows / CTA (128 threads = 4 warps = 8 half-warps -> dual-row ILP + 16x sh_x reuse!)
        let _ = writeln!(
            out,
            "\tshl.b32 %r6, %r5, 4;\n\
             \tshl.b32 %r7, %r4, 1;\n\
             \tadd.u32 %r6, %r6, %r7;\n\
             \tsetp.lt.u32 %p0, %r6, %r0; // valid row A\n\
             \tadd.u32 %r7, %r6, 1;\n\
             \tsetp.lt.u32 %p1, %r7, %r0; // valid row B\n\
             \tselp.u32 %r33, %r6, 0, %p0;\n\
             \tmul.wide.u32 %rd6, %r33, %r9;\n\
             \tadd.u64 %rd7, %rd1, %rd6;  // q128 row A\n\
             \tcvt.u64.u32 %rd12, %r9;\n\
             \tadd.u64 %rd13, %rd7, %rd12;\n\
             \tselp.u64 %rd8, %rd13, %rd7, %p1;\n\
             \tmul.wide.u32 %rd9, %r33, %r10;\n\
             \tadd.u64 %rd10, %rd2, %rd9; // q64 row A\n\
             \tcvt.u64.u32 %rd14, %r10;\n\
             \tadd.u64 %rd15, %rd10, %rd14;\n\
             \tselp.u64 %rd11, %rd15, %rd10, %p1;"
        );
    }
    let _ = writeln!(
        out,
        "\tmov.f32 %f0, 0f00000000;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \tmov.u32 %r34, 0; // k_base (CTA-uniform: 0, 512, 1024, ...)\n\
         \tmov.u32 %r36, 0; // ping-pong byte offset: 0 <-> 2304 (eliminates 2nd bar.sync!)\n\
         L_{pfx}_LOOP:\n\
         \tsetp.ge.u32 %p2, %r34, %r1;\n\
         \t@%p2 bra L_{pfx}_RED;\n\
         \t// 1. Coalesced CTA load of x[k_base .. k_base + 512] into sh_x[stage] (4 floats/thread)\n\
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
         \t// 2. Prefetch weights concurrently while waiting on single CTA barrier!\n\
         \tshl.b32 %r8, %r3, 5;\n\
         \tadd.u32 %r8, %r34, %r8; // k = k_base + half_lane * 32\n\
         \tsetp.lt.u32 %p6, %r8, %r1;\n\
         \t@%p6 shr.u32 %r11, %r8, 1;\n\
         \t@%p6 cvt.u64.u32 %rd16, %r11;\n\
         \t@%p6 add.u64 %rd17, %rd7, %rd16;\n\
         \t@%p6 add.u64 %rd18, %rd8, %rd16;\n\
         \t@%p6 ld.global.cs.v4.u32 {{%r12, %r13, %r14, %r15}}, [%rd17];\n\
         \t@%p6 ld.global.cs.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd18];\n\
         \t@%p6 shr.u32 %r11, %r8, 2;\n\
         \t@%p6 cvt.u64.u32 %rd16, %r11;\n\
         \t@%p6 add.u64 %rd17, %rd10, %rd16;\n\
         \t@%p6 add.u64 %rd18, %rd11, %rd16;\n\
         \t@%p6 ld.global.cs.v2.u32 {{%r20, %r21}}, [%rd17];\n\
         \t@%p6 ld.global.cs.v2.u32 {{%r22, %r23}}, [%rd18];\n\
         \tadd.u32 %r38, %r32, %r36;\n\
         \tbar.sync 0;\n\
         \t@!%p6 bra L_{pfx}_NEXT;\n\
         \tmov.b32 {{%h0, %h1}}, %r21;\n\
         \tmov.b32 {{%h2, %h3}}, %r23;\n\
         \tcvt.f32.f16 %f2, %h0;  // s_a\n\
         \tcvt.f32.f16 %f18, %h1; // m_a\n\
         \tcvt.f32.f16 %f3, %h2;  // s_b\n\
         \tcvt.f32.f16 %f19, %h3; // m_b\n\
         \tmov.f32 %f4, 0f00000000;\n\
         \tmov.f32 %f5, 0f00000000;\n\
         \tmov.f32 %f6, 0f00000000;"
    );
    let wa = ["%r12", "%r13", "%r14", "%r15", "%r20"];
    let wb = ["%r16", "%r17", "%r18", "%r19", "%r22"];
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
                let wi = elem / 6;
                let slot = (elem % 6) as u32;
                emit_w5_g32_contig_dual(
                    out, wa[wi], wb[wi], slot, xr, "%f4", "%f5", "%r24", "%r25", "%f13", "%f14",
                );
            }
        }
        if grp4 == 7 {
            emit_w5_g32_top2_dual(
                out, wa, wb, "%f9", "%f10", "%f4", "%f5", "%r24", "%r25", "%r26", "%f13",
            );
        }
    }
    let _ = writeln!(
        out,
        "\tfma.rn.f32 %f18, %f2, 0fc2000000, %f18;\n\
         \tfma.rn.f32 %f19, %f3, 0fc2000000, %f19;\n\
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
             \tmul.wide.u32 %rd21, %r6, 4;\n\
             \tadd.u64 %rd21, %rd5, %rd21;\n\
             \tst.global.f32 [%rd21], %f17;\n\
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
             \tmul.wide.u32 %rd21, %r6, 4;\n\
             \tadd.u64 %rd17, %rd3, %rd21;\n\
             \tld.global.f32 %f16, [%rd17];\n\
             \tadd.f32 %f0, %f0, %f16;\n\
             \t@%p1 ld.global.f32 %f17, [%rd17 + 4];\n\
             \t@%p1 add.f32 %f1, %f1, %f17;\n\
             L_{pfx}_ST:\n\
             \tmul.wide.u32 %rd21, %r6, 4;\n\
             \tadd.u64 %rd21, %rd5, %rd21;\n\
             \tst.global.f32 [%rd21], %f0;\n\
             \t@%p1 st.global.f32 [%rd21 + 4], %f1;\n\
             L_{pfx}_DONE:\n\
             \tret;\n\
             }}"
        );
    }
}

/// Batched Small-M (`M = 1..16`) Weight-Reuse `W5Group32Asym` GEMM (1x HBM traffic across all `M` tokens!).
fn emit_llm_gemm_smallm_w5_g32_asym(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_gemm_smallm_w5_g32_asym(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_q128,\n\
         \t.param .u64 p_q64,\n\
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
         \t.reg .u32 %r<29>;\n\
         \t.reg .u64 %rd<14>;\n\
         \t.reg .f32 %f<18>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_q128];\n\
         \tld.param.u64 %rd2, [p_q64];\n\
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
         \t@%p0 bra L_SMW5A_DONE;\n\
         \tsetp.lt.u32 %p1, %r4, 16;\n\
         \tshl.b32 %r8, %r5, 4;\n\
         \tadd.u32 %r9, %r8, %r4;\n\
         \tshl.b32 %r9, %r9, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r9;\n\
         \t@%p1 st.shared.f32 [%r10], 0f00000000;\n\
         \tshr.u32 %r11, %r2, 1;\n\
         \tshr.u32 %r12, %r2, 2;\n\
         \tmul.wide.u32 %rd5, %r7, %r11;\n\
         \tadd.u64 %rd5, %rd1, %rd5;\n\
         \tmul.wide.u32 %rd6, %r7, %r12;\n\
         \tadd.u64 %rd6, %rd2, %rd6;\n\
         \tmov.u32 %r13, 0;\n\
         L_SMW5A_K:\n\
         \tsetp.ge.u32 %p2, %r13, %r2;\n\
         \t@%p2 bra L_SMW5A_EPI;\n\
         \tshl.b32 %r14, %r4, 5;\n\
         \tadd.u32 %r14, %r13, %r14;\n\
         \tsetp.lt.u32 %p6, %r14, %r2;\n\
         \tmov.u32 %r15, 0;\n\
         \tmov.u32 %r16, 0;\n\
         \tmov.u32 %r17, 0;\n\
         \tmov.u32 %r18, 0;\n\
         \tmov.u32 %r24, 0;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.f32 %f14, 0f00000000;\n\
         \t@!%p6 bra L_SMW5A_MLOOP_INIT;\n\
         \tshr.u32 %r19, %r14, 1;\n\
         \tcvt.u64.u32 %rd7, %r19;\n\
         \tadd.u64 %rd7, %rd5, %rd7;\n\
         \tld.global.cs.v4.u32 {{%r15, %r16, %r17, %r18}}, [%rd7];\n\
         \tshr.u32 %r19, %r14, 2;\n\
         \tcvt.u64.u32 %rd8, %r19;\n\
         \tadd.u64 %rd8, %rd6, %rd8;\n\
         \tld.global.cs.v2.u32 {{%r24, %r25}}, [%rd8];\n\
         \tmov.b32 {{%h0, %h1}}, %r25;\n\
         \tcvt.f32.f16 %f0, %h0;\n\
         \tcvt.f32.f16 %f14, %h1;\n\
         \tfma.rn.f32 %f14, %f0, 0fc2000000, %f14; // m - 32*s\n\
         L_SMW5A_MLOOP_INIT:\n\
         \tmov.u32 %r21, 0;\n\
         L_SMW5A_M:\n\
         \tsetp.ge.u32 %p3, %r21, %r0;\n\
         \t@%p3 bra L_SMW5A_NEXT_K;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \t@!%p6 bra L_SMW5A_MRED;\n\
         \tmad.lo.u32 %r22, %r21, %r2, %r14;\n\
         \tmul.wide.u32 %rd9, %r22, 4;\n\
         \tadd.u64 %rd9, %rd0, %rd9;\n\
         \tmov.f32 %f2, 0f00000000;"
    );
    let ws = ["%r15", "%r16", "%r17", "%r18", "%r24"];
    let x_regs = ["%f3", "%f4", "%f5", "%f6"];
    for grp4 in 0..8usize {
        let byte_off = grp4 * 16;
        let _ = writeln!(
            out,
            "\tld.global.ca.v4.f32 {{%f3, %f4, %f5, %f6}}, [%rd9 + {byte_off}];\n\
             \tadd.f32 %f7, %f3, %f4;\n\
             \tadd.f32 %f8, %f5, %f6;\n\
             \tadd.f32 %f7, %f7, %f8;\n\
             \tadd.f32 %f2, %f2, %f7;"
        );
        for (j, &xr) in x_regs.iter().enumerate() {
            let elem = grp4 * 4 + j;
            if elem < 30 {
                let wi = elem / 6;
                let slot = (elem % 6) as u32;
                let bit_pos = slot * 5;
                if bit_pos < 18 {
                    let sh = 18 - bit_pos;
                    let _ = writeln!(out, "\tshl.b32 %r23, {}, {sh};", ws[wi]);
                } else {
                    let sh = bit_pos - 18;
                    let _ = writeln!(out, "\tshr.u32 %r23, {}, {sh};", ws[wi]);
                }
                let _ = writeln!(
                    out,
                    "\tlop3.b32 %r23, %r23, 8126464, 1107296256, 234;\n\
                     \tmov.b32 %f9, %r23;\n\
                     \tfma.rn.f32 %f1, %f9, {xr}, %f1;"
                );
            }
        }
        if grp4 == 7 {
            let _ = writeln!(
                out,
                "\tshr.u32 %r23, %r15, 12;\n\
                 \tand.b32 %r23, %r23, 786432;\n\
                 \tshr.u32 %r26, %r16, 10;\n\
                 \tand.b32 %r26, %r26, 3145728;\n\
                 \tshr.u32 %r27, %r17, 8;\n\
                 \tand.b32 %r27, %r27, 4194304;\n\
                 \tlop3.b32 %r23, %r23, %r26, %r27, 254;\n\
                 \tor.b32 %r23, %r23, 1107296256;\n\
                 \tmov.b32 %f9, %r23;\n\
                 \tfma.rn.f32 %f1, %f9, %f5, %f1;\n\
                 \tshr.u32 %r23, %r17, 13;\n\
                 \tand.b32 %r23, %r23, 262144;\n\
                 \tshr.u32 %r26, %r18, 11;\n\
                 \tand.b32 %r26, %r26, 1572864;\n\
                 \tshr.u32 %r27, %r24, 9;\n\
                 \tand.b32 %r27, %r27, 6291456;\n\
                 \tlop3.b32 %r23, %r23, %r26, %r27, 254;\n\
                 \tor.b32 %r23, %r23, 1107296256;\n\
                 \tmov.b32 %f9, %r23;\n\
                 \tfma.rn.f32 %f1, %f9, %f6, %f1;"
            );
        }
    }
    let _ = writeln!(
        out,
        "\tmul.f32 %f1, %f1, %f0;\n\
         \tfma.rn.f32 %f1, %f2, %f14, %f1;\n\
         L_SMW5A_MRED:"
    );
    emit_warp_reduce_sum(out, "%f1", "%f10");
    let _ = writeln!(
        out,
        "\tsetp.eq.u32 %p4, %r4, 0;\n\
         \t@!%p4 bra L_SMW5A_M_NEXT;\n\
         \tadd.u32 %r22, %r8, %r21;\n\
         \tshl.b32 %r22, %r22, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r22;\n\
         \tld.shared.f32 %f11, [%r10];\n\
         \tadd.f32 %f11, %f11, %f1;\n\
         \tst.shared.f32 [%r10], %f11;\n\
         L_SMW5A_M_NEXT:\n\
         \tadd.u32 %r21, %r21, 1;\n\
         \tbra L_SMW5A_M;\n\
         L_SMW5A_NEXT_K:\n\
         \tadd.u32 %r13, %r13, 1024;\n\
         \tbra L_SMW5A_K;\n\
         L_SMW5A_EPI:\n\
         \tbar.warp.sync 0xffffffff;\n\
         \tsetp.ge.u32 %p5, %r4, %r0;\n\
         \t@%p5 bra L_SMW5A_DONE;\n\
         \tadd.u32 %r9, %r8, %r4;\n\
         \tshl.b32 %r9, %r9, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r9;\n\
         \tld.shared.f32 %f11, [%r10];\n\
         \tsetp.eq.u64 %p4, %rd3, 0;\n\
         \t@%p4 bra L_SMW5A_ST;\n\
         \tmul.wide.u32 %rd10, %r7, 4;\n\
         \tadd.u64 %rd10, %rd3, %rd10;\n\
         \tld.global.f32 %f12, [%rd10];\n\
         \tadd.f32 %f11, %f11, %f12;\n\
         L_SMW5A_ST:\n\
         \tmad.lo.u32 %r22, %r4, %r1, %r7;\n\
         \tmul.wide.u32 %rd11, %r22, 4;\n\
         \tadd.u64 %rd11, %rd4, %rd11;\n\
         \tst.global.f32 [%rd11], %f11;\n\
         L_SMW5A_DONE:\n\
         \tret;\n\
         }}"
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_w4_g32_nibble_dual(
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
    let bit_pos = slot * 4;
    if bit_pos < 19 {
        let sh = 19 - bit_pos;
        let _ = writeln!(out, "\tshl.b32 {r_a}, {w_a}, {sh};");
        let _ = writeln!(out, "\tshl.b32 {r_b}, {w_b}, {sh};");
    } else {
        let sh = bit_pos - 19;
        let _ = writeln!(out, "\tshr.u32 {r_a}, {w_a}, {sh};");
        let _ = writeln!(out, "\tshr.u32 {r_b}, {w_b}, {sh};");
    }
    // (r & 0x00780000) | 0x41800000 -> 16.0 + q (exact 0-ULP IEEE-754!)
    let _ = writeln!(out, "\tlop3.b32 {r_a}, {r_a}, 7864320, 1098907648, 234;");
    let _ = writeln!(out, "\tlop3.b32 {r_b}, {r_b}, 7864320, 1098907648, 234;");
    let _ = writeln!(out, "\tmov.b32 {f_a}, {r_a};");
    let _ = writeln!(out, "\tmov.b32 {f_b}, {r_b};");
    let _ = writeln!(out, "\tfma.rn.f32 {acc_a}, {f_a}, {x_reg}, {acc_a};");
    let _ = writeln!(out, "\tfma.rn.f32 {acc_b}, {f_b}, {x_reg}, {acc_b};");
}

/// Roofline `W4Group32Asym` (`Q4_1`, 5.0 bpw) GEMV & Fused `Gate+Up SwiGLU` with 1-barrier
/// double-buffered ping-pong `sh_x[1152]` (`v4.u32` 16B weight load + `u32` `[s_f16, m_f16]`).
fn emit_llm_matvec_w4_g32_asym(out: &mut String, is_gate_up_swiglu: bool) {
    let kname = if is_gate_up_swiglu {
        "strata_rt_llm_gate_up_swiglu_w4_g32_asym"
    } else {
        "strata_rt_llm_matvec_w4_g32_asym"
    };
    let pfx = if is_gate_up_swiglu { "GUW4A" } else { "MVW4A" };
    if is_gate_up_swiglu {
        let _ = writeln!(
            out,
            ".visible .entry {kname}(\n\
             \t.param .u64 p_x,\n\
             \t.param .u64 p_q128a,\n\
             \t.param .u64 p_sma,\n\
             \t.param .u64 p_q128b,\n\
             \t.param .u64 p_smb,\n\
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
             \t.param .u64 p_q128,\n\
             \t.param .u64 p_sm,\n\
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
         \t.reg .u64 %rd<22>;\n\
         \t.reg .f32 %f<24>;\n\
         \tld.param.u64 %rd0, [p_x];"
    );
    if is_gate_up_swiglu {
        let _ = writeln!(
            out,
            "\tld.param.u64 %rd1, [p_q128a];\n\
             \tld.param.u64 %rd2, [p_sma];\n\
             \tld.param.u64 %rd3, [p_q128b];\n\
             \tld.param.u64 %rd4, [p_smb];\n\
             \tld.param.u64 %rd5, [p_y];"
        );
    } else {
        let _ = writeln!(
            out,
            "\tld.param.u64 %rd1, [p_q128];\n\
             \tld.param.u64 %rd2, [p_sm];\n\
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
         \tshr.u32 %r9, %r1, 1;   // q128_row_bytes = cols / 2\n\
         \tshr.u32 %r10, %r1, 3;  // sm_row_bytes   = (cols / 32) * 4 = cols / 8\n\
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
             \tadd.u64 %rd8, %rd3, %rd6;\n\
             \tmul.wide.u32 %rd9, %r33, %r10;\n\
             \tadd.u64 %rd10, %rd2, %rd9;\n\
             \tadd.u64 %rd11, %rd4, %rd9;"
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
             \tselp.u64 %rd8, %rd13, %rd7, %p1;\n\
             \tmul.wide.u32 %rd9, %r33, %r10;\n\
             \tadd.u64 %rd10, %rd2, %rd9;\n\
             \tcvt.u64.u32 %rd14, %r10;\n\
             \tadd.u64 %rd15, %rd10, %rd14;\n\
             \tselp.u64 %rd11, %rd15, %rd10, %p1;"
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
         \t@%p8 mul.wide.u32 %rd20, %r35, 4;\n\
         \t@%p8 add.u64 %rd20, %rd0, %rd20;\n\
         \t@%p8 ld.global.ca.v4.f32 {{%f7, %f8, %f9, %f10}}, [%rd20];\n\
         \tadd.u32 %r37, %r30, %r36;\n\
         \tst.shared.v4.f32 [%r37], {{%f7, %f8, %f9, %f10}};\n\
         \tshl.b32 %r8, %r3, 5;\n\
         \tadd.u32 %r8, %r34, %r8;\n\
         \tsetp.lt.u32 %p6, %r8, %r1;\n\
         \t@%p6 shr.u32 %r11, %r8, 1;\n\
         \t@%p6 cvt.u64.u32 %rd16, %r11;\n\
         \t@%p6 add.u64 %rd17, %rd7, %rd16;\n\
         \t@%p6 add.u64 %rd18, %rd8, %rd16;\n\
         \t@%p6 ld.global.cs.v4.u32 {{%r12, %r13, %r14, %r15}}, [%rd17];\n\
         \t@%p6 ld.global.cs.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd18];\n\
         \t@%p6 shr.u32 %r11, %r8, 3;\n\
         \t@%p6 cvt.u64.u32 %rd16, %r11;\n\
         \t@%p6 add.u64 %rd17, %rd10, %rd16;\n\
         \t@%p6 add.u64 %rd18, %rd11, %rd16;\n\
         \t@%p6 ld.global.cs.u32 %r21, [%rd17];\n\
         \t@%p6 ld.global.cs.u32 %r23, [%rd18];\n\
         \tadd.u32 %r38, %r32, %r36;\n\
         \tbar.sync 0;\n\
         \t@!%p6 bra L_{pfx}_NEXT;\n\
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
    let wa = ["%r12", "%r13", "%r14", "%r15"];
    let wb = ["%r16", "%r17", "%r18", "%r19"];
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
        let wi = grp4 / 2;
        let slot_base = ((grp4 % 2) * 4) as u32;
        for (j, &xr) in x_regs.iter().enumerate() {
            emit_w4_g32_nibble_dual(
                out,
                wa[wi],
                wb[wi],
                slot_base + (j as u32),
                xr,
                "%f4",
                "%f5",
                "%r24",
                "%r25",
                "%f13",
                "%f14",
            );
        }
    }
    let _ = writeln!(
        out,
        "\tfma.rn.f32 %f18, %f2, 0fc1800000, %f18;\n\
         \tfma.rn.f32 %f19, %f3, 0fc1800000, %f19;\n\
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
             \tmul.wide.u32 %rd21, %r6, 4;\n\
             \tadd.u64 %rd21, %rd5, %rd21;\n\
             \tst.global.f32 [%rd21], %f17;\n\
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
             \tmul.wide.u32 %rd21, %r6, 4;\n\
             \tadd.u64 %rd17, %rd3, %rd21;\n\
             \tld.global.f32 %f16, [%rd17];\n\
             \tadd.f32 %f0, %f0, %f16;\n\
             \t@%p1 ld.global.f32 %f17, [%rd17 + 4];\n\
             \t@%p1 add.f32 %f1, %f1, %f17;\n\
             L_{pfx}_ST:\n\
             \tmul.wide.u32 %rd21, %r6, 4;\n\
             \tadd.u64 %rd21, %rd5, %rd21;\n\
             \tst.global.f32 [%rd21], %f0;\n\
             \t@%p1 st.global.f32 [%rd21 + 4], %f1;\n\
             L_{pfx}_DONE:\n\
             \tret;\n\
             }}"
        );
    }
}

/// Batched Small-M (`M = 1..16`) Weight-Reuse `W4Group32Asym` GEMM (1x HBM traffic across `M` tokens!).
fn emit_llm_gemm_smallm_w4_g32_asym(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_gemm_smallm_w4_g32_asym(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_q128,\n\
         \t.param .u64 p_sm,\n\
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
         \t.reg .u32 %r<28>;\n\
         \t.reg .u64 %rd<14>;\n\
         \t.reg .f32 %f<18>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_q128];\n\
         \tld.param.u64 %rd2, [p_sm];\n\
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
         \t@%p0 bra L_SMW4A_DONE;\n\
         \tshl.b32 %r8, %r5, 4;\n\
         \tsetp.lt.u32 %p1, %r4, 16;\n\
         \t@!%p1 bra L_SMW4A_INIT_DONE;\n\
         \tadd.u32 %r9, %r8, %r4;\n\
         \tshl.b32 %r9, %r9, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r9;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tst.shared.f32 [%r10], %f0;\n\
         L_SMW4A_INIT_DONE:\n\
         \tbar.warp.sync 0xffffffff;\n\
         \tshr.u32 %r11, %r2, 1;\n\
         \tshr.u32 %r12, %r2, 3;\n\
         \tmul.wide.u32 %rd5, %r7, %r11;\n\
         \tadd.u64 %rd5, %rd1, %rd5;\n\
         \tmul.wide.u32 %rd6, %r7, %r12;\n\
         \tadd.u64 %rd6, %rd2, %rd6;\n\
         \tmov.u32 %r13, 0;\n\
         L_SMW4A_K:\n\
         \tsetp.ge.u32 %p2, %r13, %r2;\n\
         \t@%p2 bra L_SMW4A_EPI;\n\
         \tshl.b32 %r14, %r4, 5;\n\
         \tadd.u32 %r14, %r13, %r14;\n\
         \tsetp.lt.u32 %p6, %r14, %r2;\n\
         \tmov.u32 %r15, 0;\n\
         \tmov.u32 %r16, 0;\n\
         \tmov.u32 %r17, 0;\n\
         \tmov.u32 %r18, 0;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.f32 %f14, 0f00000000;\n\
         \t@!%p6 bra L_SMW4A_M_START;\n\
         \tshr.u32 %r20, %r14, 1;\n\
         \tcvt.u64.u32 %rd7, %r20;\n\
         \tadd.u64 %rd7, %rd5, %rd7;\n\
         \tld.global.cs.v4.u32 {{%r15, %r16, %r17, %r18}}, [%rd7];\n\
         \tshr.u32 %r20, %r14, 3;\n\
         \tcvt.u64.u32 %rd8, %r20;\n\
         \tadd.u64 %rd8, %rd6, %rd8;\n\
         \tld.global.cs.u32 %r19, [%rd8];\n\
         \tmov.b32 {{%h0, %h1}}, %r19;\n\
         \tcvt.f32.f16 %f0, %h0;\n\
         \tcvt.f32.f16 %f14, %h1;\n\
         \tfma.rn.f32 %f14, %f0, 0fc1800000, %f14;\n\
         L_SMW4A_M_START:\n\
         \tmov.u32 %r21, 0;\n\
         L_SMW4A_M:\n\
         \tsetp.ge.u32 %p3, %r21, %r0;\n\
         \t@%p3 bra L_SMW4A_NEXT_K;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \t@!%p6 bra L_SMW4A_MRED;\n\
         \tmov.f32 %f2, 0f00000000;\n\
         \tmad.lo.u32 %r22, %r21, %r2, %r14;\n\
         \tmul.wide.u32 %rd9, %r22, 4;\n\
         \tadd.u64 %rd9, %rd0, %rd9;"
    );
    let ws = ["%r15", "%r16", "%r17", "%r18"];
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
        let wi = grp4 / 2;
        let slot_base = ((grp4 % 2) * 4) as u32;
        for (j, &xr) in x_regs.iter().enumerate() {
            let bit_pos = (slot_base + j as u32) * 4;
            if bit_pos < 19 {
                let _ = writeln!(out, "\tshl.b32 %r23, {}, {};", ws[wi], 19 - bit_pos);
            } else {
                let _ = writeln!(out, "\tshr.u32 %r23, {}, {};", ws[wi], bit_pos - 19);
            }
            let _ = writeln!(
                out,
                "\tlop3.b32 %r23, %r23, 7864320, 1098907648, 234;\n\
                 \tmov.b32 %f9, %r23;\n\
                 \tfma.rn.f32 %f1, %f9, {xr}, %f1;"
            );
        }
    }
    let _ = writeln!(
        out,
        "\tmul.f32 %f1, %f1, %f0;\n\
         \tfma.rn.f32 %f1, %f2, %f14, %f1;\n\
         L_SMW4A_MRED:"
    );
    emit_warp_reduce_sum(out, "%f1", "%f10");
    let _ = writeln!(
        out,
        "\tsetp.eq.u32 %p4, %r4, 0;\n\
         \t@!%p4 bra L_SMW4A_M_NEXT;\n\
         \tadd.u32 %r22, %r8, %r21;\n\
         \tshl.b32 %r22, %r22, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r22;\n\
         \tld.shared.f32 %f11, [%r10];\n\
         \tadd.f32 %f11, %f11, %f1;\n\
         \tst.shared.f32 [%r10], %f11;\n\
         L_SMW4A_M_NEXT:\n\
         \tadd.u32 %r21, %r21, 1;\n\
         \tbra L_SMW4A_M;\n\
         L_SMW4A_NEXT_K:\n\
         \tadd.u32 %r13, %r13, 1024;\n\
         \tbra L_SMW4A_K;\n\
         L_SMW4A_EPI:\n\
         \tbar.warp.sync 0xffffffff;\n\
         \tsetp.ge.u32 %p5, %r4, %r0;\n\
         \t@%p5 bra L_SMW4A_DONE;\n\
         \tadd.u32 %r9, %r8, %r4;\n\
         \tshl.b32 %r9, %r9, 2;\n\
         \tmov.u32 %r10, sh_acc;\n\
         \tadd.u32 %r10, %r10, %r9;\n\
         \tld.shared.f32 %f11, [%r10];\n\
         \tsetp.eq.u64 %p4, %rd3, 0;\n\
         \t@%p4 bra L_SMW4A_ST;\n\
         \tmul.wide.u32 %rd10, %r7, 4;\n\
         \tadd.u64 %rd10, %rd3, %rd10;\n\
         \tld.global.f32 %f12, [%rd10];\n\
         \tadd.f32 %f11, %f11, %f12;\n\
         L_SMW4A_ST:\n\
         \tmad.lo.u32 %r22, %r4, %r1, %r7;\n\
         \tmul.wide.u32 %rd11, %r22, 4;\n\
         \tadd.u64 %rd11, %rd4, %rd11;\n\
         \tst.global.f32 [%rd11], %f11;\n\
         L_SMW4A_DONE:\n\
         \tret;\n\
         }}"
    );
}
