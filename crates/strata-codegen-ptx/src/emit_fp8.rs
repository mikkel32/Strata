//! Milestone 41 — True Delayed-Scaling FP8 (`e4m3fn` Fwd / `e5m2` Bwd) PTX Codegen.
//!
//! 1. Architecture-native FP8 Tensor Core GEMM with Fused `amax` Epilogue (`sm_89`, `sm_90`, `sm_90a`, `sm_100a`):
//!    - `strata_rt_fp8_gemm_e4m3_amax`: real `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
//!    - `strata_rt_fp8_gemm_e5m2_e4m3_amax`: real `mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32`
//!
//!    Verified into 0-spill ELF64 CUBINs via NVIDIA `cuLink*` on `sm_89`, `sm_90`, and `sm_100a`!
//! 2. Universal Bit-Exact FP8 Quantize+`amax`, Dequantize, and Zero-Sync Delayed-Scaling History Update
//!    (runs LIVE on local `sm_75` AND `sm_80`/`sm_89`/`sm_90`/`sm_100a`!):
//!    - `strata_rt_fp8_quantize_e4m3_amax`
//!    - `strata_rt_fp8_quantize_e5m2_amax`
//!    - `strata_rt_fp8_dequant_e4m3`
//!    - `strata_rt_fp8_dequant_e5m2`
//!    - `strata_rt_fp8_delayed_scale_update`

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M41 FP8 kernels for `target`.
pub fn emit_fp8_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_fp8_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M41 FP8 kernels appropriate for `target`.
pub(crate) fn emit_fp8_kernels(target: PtxTarget, out: &mut String) {
    emit_fp8_quantize_e4m3_amax(target, out);
    out.push('\n');
    emit_fp8_quantize_e5m2_amax(target, out);
    out.push('\n');
    emit_fp8_dequant_e4m3(out);
    out.push('\n');
    emit_fp8_dequant_e5m2(out);
    out.push('\n');
    emit_fp8_delayed_scale_update(out);
    if target.supports_fp8_mma() {
        out.push('\n');
        emit_fp8_mma_gemm_amax(target, false, out);
        out.push('\n');
        emit_fp8_mma_gemm_amax(target, true, out);
    }
}

/// Emit inline exact bit-accurate `f32 -> u32 (low 8 bits)` OCP `E4M3FN` encoder (RNE + finite sat).
/// Matches `strata_types::Fp8E4m3::from_f32` bit-for-bit on ALL encodings (normal, subnormal, sat, NaN).
pub(crate) fn emit_f32_to_e4m3_u32(
    src_f: &str,
    dst_u: &str,
    u_tmps: [&str; 5],
    f0: &str,
    preds: [&str; 2],
    lbl: &str,
    out: &mut String,
) {
    let [t0, t1, t2, t3, t4] = u_tmps;
    let [p0, p1] = preds;
    let max_hex = ptx_f32_hex(448.0);
    let min_norm_hex = ptx_f32_hex(0.015_625); // 2^-6
    let scale_sub_hex = ptx_f32_hex(512.0); // 2^9

    let _ = writeln!(out, "    mov.b32 {t0}, {src_f};"); // raw f32 bits
    let _ = writeln!(out, "    shr.u32 {t1}, {t0}, 24;");
    let _ = writeln!(out, "    and.b32 {t1}, {t1}, 0x80;"); // sign byte
    let _ = writeln!(out, "    and.b32 {t2}, {t0}, 0x7fffffff;"); // abs_bits
    let _ = writeln!(out, "    mov.b32 {f0}, {t2};"); // |x| as f32

    // NaN check: abs_bits > 0x7f800000
    let _ = writeln!(out, "    setp.gt.u32 {p0}, {t2}, 0x7f800000;");
    let _ = writeln!(out, "    @!{p0} bra {lbl}_NOTNAN;");
    let _ = writeln!(out, "    or.b32 {dst_u}, {t1}, 0x7f;");
    let _ = writeln!(out, "    bra {lbl}_DONE;");

    // Saturation check: |x| >= 448.0 -> 0x7e
    let _ = writeln!(out, "{lbl}_NOTNAN:");
    let _ = writeln!(out, "    setp.ge.f32 {p0}, {f0}, {max_hex};");
    let _ = writeln!(out, "    @!{p0} bra {lbl}_NOTSAT;");
    let _ = writeln!(out, "    or.b32 {dst_u}, {t1}, 0x7e;");
    let _ = writeln!(out, "    bra {lbl}_DONE;");

    // Subnormal check: |x| < 2^-6
    let _ = writeln!(out, "{lbl}_NOTSAT:");
    let _ = writeln!(out, "    setp.lt.f32 {p0}, {f0}, {min_norm_hex};");
    let _ = writeln!(out, "    @!{p0} bra {lbl}_NORM;");
    let _ = writeln!(out, "    mul.f32 {f0}, {f0}, {scale_sub_hex};");
    let _ = writeln!(out, "    cvt.rni.u32.f32 {t3}, {f0};"); // exact IEEE RNE to integer [0..8]
    let _ = writeln!(out, "    min.u32 {t3}, {t3}, 8;");
    let _ = writeln!(out, "    or.b32 {dst_u}, {t1}, {t3};");
    let _ = writeln!(out, "    bra {lbl}_DONE;");

    // Normal range: e4_exp = f32_exp - 120 (in 1..=15), RNE top 3 mantissa bits
    let _ = writeln!(out, "{lbl}_NORM:");
    let _ = writeln!(out, "    shr.u32 {t3}, {t2}, 23;");
    let _ = writeln!(out, "    sub.u32 {t3}, {t3}, 120;"); // e4_exp
    let _ = writeln!(out, "    and.b32 {t4}, {t2}, 0x007fffff;"); // mant
    let _ = writeln!(out, "    shr.u32 {t0}, {t4}, 20;"); // top3
    let _ = writeln!(out, "    and.b32 {t4}, {t4}, 0x000fffff;"); // rem
    let _ = writeln!(out, "    shl.b32 {t3}, {t3}, 3;");
    let _ = writeln!(out, "    or.b32 {t3}, {t3}, {t0};"); // combined
    let _ = writeln!(out, "    setp.gt.u32 {p0}, {t4}, 0x00080000;");
    let _ = writeln!(out, "    setp.eq.u32 {p1}, {t4}, 0x00080000;");
    let _ = writeln!(out, "    and.b32 {t0}, {t0}, 1;");
    let _ = writeln!(out, "    setp.ne.and.u32 {p1}, {t0}, 0, {p1};");
    let _ = writeln!(out, "    or.pred {p0}, {p0}, {p1};");
    let _ = writeln!(out, "    @{p0} add.u32 {t3}, {t3}, 1;");
    let _ = writeln!(out, "    min.u32 {t3}, {t3}, 0x7e;"); // never emit 0x7f NaN
    let _ = writeln!(out, "    or.b32 {dst_u}, {t1}, {t3};");
    let _ = writeln!(out, "{lbl}_DONE:");
}

/// Emit inline exact bit-accurate `f32 -> u32 (low 8 bits)` IEEE `E5M2` encoder (RNE + finite sat).
pub(crate) fn emit_f32_to_e5m2_u32(
    src_f: &str,
    dst_u: &str,
    u_tmps: [&str; 5],
    f0: &str,
    preds: [&str; 2],
    lbl: &str,
    out: &mut String,
) {
    let [t0, t1, t2, t3, t4] = u_tmps;
    let [p0, p1] = preds;
    let max_hex = ptx_f32_hex(57344.0);
    let min_norm_hex = ptx_f32_hex(1.0 / 16384.0); // 2^-14
    let scale_sub_hex = ptx_f32_hex(65536.0); // 2^16

    let _ = writeln!(out, "    mov.b32 {t0}, {src_f};");
    let _ = writeln!(out, "    shr.u32 {t1}, {t0}, 24;");
    let _ = writeln!(out, "    and.b32 {t1}, {t1}, 0x80;");
    let _ = writeln!(out, "    and.b32 {t2}, {t0}, 0x7fffffff;");
    let _ = writeln!(out, "    mov.b32 {f0}, {t2};");

    let _ = writeln!(out, "    setp.gt.u32 {p0}, {t2}, 0x7f800000;");
    let _ = writeln!(out, "    @!{p0} bra {lbl}_NOTNAN;");
    let _ = writeln!(out, "    or.b32 {dst_u}, {t1}, 0x7e;");
    let _ = writeln!(out, "    bra {lbl}_DONE;");

    let _ = writeln!(out, "{lbl}_NOTNAN:");
    let _ = writeln!(out, "    setp.ge.f32 {p0}, {f0}, {max_hex};");
    let _ = writeln!(out, "    @!{p0} bra {lbl}_NOTSAT;");
    let _ = writeln!(out, "    or.b32 {dst_u}, {t1}, 0x7b;");
    let _ = writeln!(out, "    bra {lbl}_DONE;");

    let _ = writeln!(out, "{lbl}_NOTSAT:");
    let _ = writeln!(out, "    setp.lt.f32 {p0}, {f0}, {min_norm_hex};");
    let _ = writeln!(out, "    @!{p0} bra {lbl}_NORM;");
    let _ = writeln!(out, "    mul.f32 {f0}, {f0}, {scale_sub_hex};");
    let _ = writeln!(out, "    cvt.rni.u32.f32 {t3}, {f0};");
    let _ = writeln!(out, "    min.u32 {t3}, {t3}, 4;");
    let _ = writeln!(out, "    or.b32 {dst_u}, {t1}, {t3};");
    let _ = writeln!(out, "    bra {lbl}_DONE;");

    let _ = writeln!(out, "{lbl}_NORM:");
    let _ = writeln!(out, "    shr.u32 {t3}, {t2}, 23;");
    let _ = writeln!(out, "    sub.u32 {t3}, {t3}, 112;"); // f32_exp - (127 - 15)
    let _ = writeln!(out, "    and.b32 {t4}, {t2}, 0x007fffff;");
    let _ = writeln!(out, "    shr.u32 {t0}, {t4}, 21;"); // top2
    let _ = writeln!(out, "    and.b32 {t4}, {t4}, 0x001fffff;"); // rem
    let _ = writeln!(out, "    shl.b32 {t3}, {t3}, 2;");
    let _ = writeln!(out, "    or.b32 {t3}, {t3}, {t0};");
    let _ = writeln!(out, "    setp.gt.u32 {p0}, {t4}, 0x00100000;");
    let _ = writeln!(out, "    setp.eq.u32 {p1}, {t4}, 0x00100000;");
    let _ = writeln!(out, "    and.b32 {t0}, {t0}, 1;");
    let _ = writeln!(out, "    setp.ne.and.u32 {p1}, {t0}, 0, {p1};");
    let _ = writeln!(out, "    or.pred {p0}, {p0}, {p1};");
    let _ = writeln!(out, "    @{p0} add.u32 {t3}, {t3}, 1;");
    let _ = writeln!(out, "    min.u32 {t3}, {t3}, 0x7b;");
    let _ = writeln!(out, "    or.b32 {dst_u}, {t1}, {t3};");
    let _ = writeln!(out, "{lbl}_DONE:");
}

/// Emit inline exact bit-accurate OCP `E4M3FN` (`src_u` low 8 bits) -> `f32` (`dst_f`).
pub(crate) fn emit_e4m3_u32_to_f32(
    src_u: &str,
    dst_f: &str,
    u_tmps: [&str; 4],
    p0: &str,
    lbl: &str,
    out: &mut String,
) {
    let [t_sign, t_exp, t_mant, t_bits] = u_tmps;
    let sub_unit = ptx_f32_hex(1.0 / 512.0);
    let _ = writeln!(out, "    and.b32 {t_sign}, {src_u}, 0x80;");
    let _ = writeln!(out, "    shl.b32 {t_sign}, {t_sign}, 24;");
    let _ = writeln!(out, "    shr.u32 {t_exp}, {src_u}, 3;");
    let _ = writeln!(out, "    and.b32 {t_exp}, {t_exp}, 0x0f;");
    let _ = writeln!(out, "    and.b32 {t_mant}, {src_u}, 0x07;");
    let _ = writeln!(out, "    setp.eq.u32 {p0}, {t_exp}, 0x0f;");
    let _ = writeln!(out, "    setp.eq.and.u32 {p0}, {t_mant}, 0x07, {p0};");
    let _ = writeln!(out, "    @!{p0} bra {lbl}_NN;");
    let _ = writeln!(out, "    or.b32 {t_bits}, {t_sign}, 0x7fc00000;");
    let _ = writeln!(out, "    mov.b32 {dst_f}, {t_bits};");
    let _ = writeln!(out, "    bra {lbl}_DN;");
    let _ = writeln!(out, "{lbl}_NN:");
    let _ = writeln!(out, "    setp.eq.u32 {p0}, {t_exp}, 0;");
    let _ = writeln!(out, "    @!{p0} bra {lbl}_NM;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 {dst_f}, {t_mant};");
    let _ = writeln!(out, "    mul.f32 {dst_f}, {dst_f}, {sub_unit};");
    let _ = writeln!(out, "    mov.b32 {t_bits}, {dst_f};");
    let _ = writeln!(out, "    or.b32 {t_bits}, {t_bits}, {t_sign};");
    let _ = writeln!(out, "    mov.b32 {dst_f}, {t_bits};");
    let _ = writeln!(out, "    bra {lbl}_DN;");
    let _ = writeln!(out, "{lbl}_NM:");
    let _ = writeln!(out, "    add.u32 {t_exp}, {t_exp}, 120;");
    let _ = writeln!(out, "    shl.b32 {t_exp}, {t_exp}, 23;");
    let _ = writeln!(out, "    shl.b32 {t_mant}, {t_mant}, 20;");
    let _ = writeln!(out, "    or.b32 {t_bits}, {t_sign}, {t_exp};");
    let _ = writeln!(out, "    or.b32 {t_bits}, {t_bits}, {t_mant};");
    let _ = writeln!(out, "    mov.b32 {dst_f}, {t_bits};");
    let _ = writeln!(out, "{lbl}_DN:");
}

/// Emit inline exact bit-accurate IEEE `E5M2` (`src_u` low 8 bits) -> `f32` (`dst_f`).
///
/// Mathematical identity: IEEE E5M2 has identical 1-5-2 bit placement & bias (15) to the top 8 bits
/// of IEEE FP16 (`binary16`), including zero, subnormals, normals, Inf, and NaN.
pub(crate) fn emit_e5m2_u32_to_f32(
    src_u: &str,
    dst_f: &str,
    tmp_u: &str,
    tmp_h0: &str,
    tmp_h1: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    shl.b32 {tmp_u}, {src_u}, 8;");
    let _ = writeln!(out, "    mov.b32 {{{tmp_h0}, {tmp_h1}}}, {tmp_u};");
    let _ = writeln!(out, "    cvt.f32.f16 {dst_f}, {tmp_h0};");
}

/// Fused FP32 -> OCP `E4M3FN` Quantize + Exact Per-Tensor `amax` Reduction (`Grid=(ceil(N/256),1,1)`, `Block=(256,1,1)`).
fn emit_fp8_quantize_e4m3_amax(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M41 Bit-Exact FP8 E4M3FN Quantize + Fused amax Reduction (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_fp8_quantize_e4m3_amax(");
    let _ = writeln!(out, "    .param .u64 p_in_f32,");
    let _ = writeln!(out, "    .param .u64 p_scale_ptr,");
    let _ = writeln!(out, "    .param .u64 p_out_u8,");
    let _ = writeln!(out, "    .param .u64 p_amax_out,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<8>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_m[32];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_scale_ptr];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_amax_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");

    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    shl.b32 %r3, %r1, 8;");
    let _ = writeln!(out, "    add.u32 %r3, %r3, %r2;"); // idx
    let _ = writeln!(out, "    shr.u32 %r4, %r2, 5;"); // warp
    let _ = writeln!(out, "    and.b32 %r5, %r2, 31;"); // lane
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd1];"); // scale

    let _ = writeln!(out, "    mov.f32 %f1, {zero};"); // local_amax
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    @!%p0 bra L_Q43_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd4];");
    let _ = writeln!(out, "    abs.f32 %f1, %f2;"); // |x| for amax
    let _ = writeln!(out, "    mul.f32 %f3, %f2, %f0;"); // x * scale
    emit_f32_to_e4m3_u32(
        "%f3",
        "%r6",
        ["%r7", "%r8", "%r9", "%r10", "%r11"],
        "%f4",
        ["%p1", "%p2"],
        "L_Q43_ENC",
        out,
    );
    let _ = writeln!(out, "    cvt.u64.u32 %rd5, %r3;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd5;");
    let _ = writeln!(out, "    st.global.u8 [%rd5], %r6;");

    // Warp + CTA max reduction -> 1 atomic max.u32 (exact monotonic IEEE non-negative float bits!)
    let _ = writeln!(out, "L_Q43_RED:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f4, %f1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %f1, %f1, %f4;");
    }
    let _ = writeln!(out, "    mov.u64 %rd6, smem_m;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r5, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_Q43_B1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd6, %rd7;");
    let _ = writeln!(out, "    st.shared.f32 [%rd7], %f1;");
    let _ = writeln!(out, "L_Q43_B1:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd3, 0;");
    let _ = writeln!(out, "    and.pred %p1, %p1, %p2;");
    let _ = writeln!(out, "    @!%p1 bra L_Q43_EXIT;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd6];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd6+{}];", w * 4);
        let _ = writeln!(out, "    max.f32 %f1, %f1, %f4;");
    }
    let _ = writeln!(out, "    mov.b32 %r12, %f1;");
    let _ = writeln!(out, "    atom.global.max.u32 %r13, [%rd3], %r12;");
    let _ = writeln!(out, "L_Q43_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused FP32 -> IEEE `E5M2` Quantize + Exact Per-Tensor `amax` Reduction (`Grid=(ceil(N/256),1,1)`, `Block=(256,1,1)`).
fn emit_fp8_quantize_e5m2_amax(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M41 Bit-Exact FP8 E5M2 Quantize + Fused amax Reduction (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_fp8_quantize_e5m2_amax(");
    let _ = writeln!(out, "    .param .u64 p_in_f32,");
    let _ = writeln!(out, "    .param .u64 p_scale_ptr,");
    let _ = writeln!(out, "    .param .u64 p_out_u8,");
    let _ = writeln!(out, "    .param .u64 p_amax_out,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<8>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_m[32];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_scale_ptr];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_amax_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");

    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    shl.b32 %r3, %r1, 8;");
    let _ = writeln!(out, "    add.u32 %r3, %r3, %r2;");
    let _ = writeln!(out, "    shr.u32 %r4, %r2, 5;");
    let _ = writeln!(out, "    and.b32 %r5, %r2, 31;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd1];");

    let _ = writeln!(out, "    mov.f32 %f1, {zero};");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    @!%p0 bra L_Q52_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd4];");
    let _ = writeln!(out, "    abs.f32 %f1, %f2;");
    let _ = writeln!(out, "    mul.f32 %f3, %f2, %f0;");
    emit_f32_to_e5m2_u32(
        "%f3",
        "%r6",
        ["%r7", "%r8", "%r9", "%r10", "%r11"],
        "%f4",
        ["%p1", "%p2"],
        "L_Q52_ENC",
        out,
    );
    let _ = writeln!(out, "    cvt.u64.u32 %rd5, %r3;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd5;");
    let _ = writeln!(out, "    st.global.u8 [%rd5], %r6;");

    let _ = writeln!(out, "L_Q52_RED:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f4, %f1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %f1, %f1, %f4;");
    }
    let _ = writeln!(out, "    mov.u64 %rd6, smem_m;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r5, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_Q52_B1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd6, %rd7;");
    let _ = writeln!(out, "    st.shared.f32 [%rd7], %f1;");
    let _ = writeln!(out, "L_Q52_B1:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd3, 0;");
    let _ = writeln!(out, "    and.pred %p1, %p1, %p2;");
    let _ = writeln!(out, "    @!%p1 bra L_Q52_EXIT;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd6];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd6+{}];", w * 4);
        let _ = writeln!(out, "    max.f32 %f1, %f1, %f4;");
    }
    let _ = writeln!(out, "    mov.b32 %r12, %f1;");
    let _ = writeln!(out, "    atom.global.max.u32 %r13, [%rd3], %r12;");
    let _ = writeln!(out, "L_Q52_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Bit-exact OCP `E4M3FN` -> FP32 dequantizer with `inv_scale`.
fn emit_fp8_dequant_e4m3(out: &mut String) {
    let sub_unit = ptx_f32_hex(1.0 / 512.0);
    let _ = writeln!(out, ".visible .entry strata_rt_fp8_dequant_e4m3(");
    let _ = writeln!(out, "    .param .u64 p_in_u8,");
    let _ = writeln!(out, "    .param .u64 p_inv_scale_ptr,");
    let _ = writeln!(out, "    .param .u64 p_out_f32,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_inv_scale_ptr];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out_f32];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    shl.b32 %r3, %r1, 8;");
    let _ = writeln!(out, "    add.u32 %r3, %r3, %r2;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_D43_EXIT;");

    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd1];"); // inv_scale
    let _ = writeln!(out, "    cvt.u64.u32 %rd3, %r3;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd3;");
    let _ = writeln!(out, "    ld.global.u8 %r4, [%rd3];");
    let _ = writeln!(out, "    and.b32 %r5, %r4, 0x80;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 24;"); // sign_bit
    let _ = writeln!(out, "    shr.u32 %r6, %r4, 3;");
    let _ = writeln!(out, "    and.b32 %r6, %r6, 0x0f;"); // exp
    let _ = writeln!(out, "    and.b32 %r7, %r4, 0x07;"); // mant

    let _ = writeln!(out, "    setp.eq.u32 %p1, %r6, 0x0f;");
    let _ = writeln!(out, "    setp.eq.and.u32 %p1, %r7, 0x07, %p1;");
    let _ = writeln!(out, "    @!%p1 bra L_D43_NOTNAN;");
    let _ = writeln!(out, "    or.b32 %r8, %r5, 0x7fc00000;");
    let _ = writeln!(out, "    mov.b32 %f1, %r8;");
    let _ = writeln!(out, "    bra L_D43_STORE;");

    let _ = writeln!(out, "L_D43_NOTNAN:");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r6, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_D43_NORM;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f1, %r7;");
    let _ = writeln!(out, "    mul.f32 %f1, %f1, {sub_unit};");
    let _ = writeln!(out, "    mov.b32 %r8, %f1;");
    let _ = writeln!(out, "    or.b32 %r8, %r8, %r5;");
    let _ = writeln!(out, "    mov.b32 %f1, %r8;");
    let _ = writeln!(out, "    bra L_D43_STORE;");

    let _ = writeln!(out, "L_D43_NORM:");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 120;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 23;");
    let _ = writeln!(out, "    shl.b32 %r7, %r7, 20;");
    let _ = writeln!(out, "    or.b32 %r8, %r5, %r6;");
    let _ = writeln!(out, "    or.b32 %r8, %r8, %r7;");
    let _ = writeln!(out, "    mov.b32 %f1, %r8;");

    let _ = writeln!(out, "L_D43_STORE:");
    let _ = writeln!(out, "    mul.f32 %f1, %f1, %f0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd2, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd4], %f1;");
    let _ = writeln!(out, "L_D43_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Bit-exact IEEE `E5M2` -> FP32 dequantizer with `inv_scale`.
fn emit_fp8_dequant_e5m2(out: &mut String) {
    let sub_unit = ptx_f32_hex(1.0 / 65536.0);
    let _ = writeln!(out, ".visible .entry strata_rt_fp8_dequant_e5m2(");
    let _ = writeln!(out, "    .param .u64 p_in_u8,");
    let _ = writeln!(out, "    .param .u64 p_inv_scale_ptr,");
    let _ = writeln!(out, "    .param .u64 p_out_f32,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_inv_scale_ptr];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out_f32];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    shl.b32 %r3, %r1, 8;");
    let _ = writeln!(out, "    add.u32 %r3, %r3, %r2;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_D52_EXIT;");

    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd1];");
    let _ = writeln!(out, "    cvt.u64.u32 %rd3, %r3;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd3;");
    let _ = writeln!(out, "    ld.global.u8 %r4, [%rd3];");
    let _ = writeln!(out, "    and.b32 %r5, %r4, 0x80;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 24;");
    let _ = writeln!(out, "    shr.u32 %r6, %r4, 2;");
    let _ = writeln!(out, "    and.b32 %r6, %r6, 0x1f;"); // exp
    let _ = writeln!(out, "    and.b32 %r7, %r4, 0x03;"); // mant

    let _ = writeln!(out, "    setp.eq.u32 %p1, %r6, 0x1f;");
    let _ = writeln!(out, "    @!%p1 bra L_D52_FIN;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r7, 0;");
    let _ = writeln!(out, "    selp.u32 %r8, 0x7f800000, 0x7fc00000, %p2;");
    let _ = writeln!(out, "    or.b32 %r8, %r8, %r5;");
    let _ = writeln!(out, "    mov.b32 %f1, %r8;");
    let _ = writeln!(out, "    bra L_D52_STORE;");

    let _ = writeln!(out, "L_D52_FIN:");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r6, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_D52_NORM;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f1, %r7;");
    let _ = writeln!(out, "    mul.f32 %f1, %f1, {sub_unit};");
    let _ = writeln!(out, "    mov.b32 %r8, %f1;");
    let _ = writeln!(out, "    or.b32 %r8, %r8, %r5;");
    let _ = writeln!(out, "    mov.b32 %f1, %r8;");
    let _ = writeln!(out, "    bra L_D52_STORE;");

    let _ = writeln!(out, "L_D52_NORM:");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 112;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 23;");
    let _ = writeln!(out, "    shl.b32 %r7, %r7, 21;");
    let _ = writeln!(out, "    or.b32 %r8, %r5, %r6;");
    let _ = writeln!(out, "    or.b32 %r8, %r8, %r7;");
    let _ = writeln!(out, "    mov.b32 %f1, %r8;");

    let _ = writeln!(out, "L_D52_STORE:");
    let _ = writeln!(out, "    mul.f32 %f1, %f1, %f0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd2, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd4], %f1;");
    let _ = writeln!(out, "L_D52_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Zero-Host-Sync GPU Delayed Scaling-Factor History Update (`Grid=(1,1,1)`, `Block=(1,1,1)`).
///
/// Updates `history[head] = amax_in[0]`, computes `max_amax = max(history[0..hist_len])`,
/// writes `scale = clamp((fp8_max / max_amax) / 2^margin, 1e-12, 1e12)`, `inv_scale = 1/scale`,
/// advances `head = (head + 1) % hist_len`, and resets `amax_in[0] = 0.0`!
fn emit_fp8_delayed_scale_update(out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let one = ptx_f32_hex(1.0);
    let lo_clamp = ptx_f32_hex(1e-12);
    let hi_clamp = ptx_f32_hex(1e12);
    let _ = writeln!(out, ".visible .entry strata_rt_fp8_delayed_scale_update(");
    let _ = writeln!(out, "    .param .u64 p_amax_in,");
    let _ = writeln!(out, "    .param .u64 p_history,");
    let _ = writeln!(out, "    .param .u64 p_head,");
    let _ = writeln!(out, "    .param .u64 p_scale_out,");
    let _ = writeln!(out, "    .param .u64 p_inv_scale_out,");
    let _ = writeln!(out, "    .param .u32 p_hist_len,");
    let _ = writeln!(out, "    .param .f32 p_fp8_max,");
    let _ = writeln!(out, "    .param .u32 p_margin");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<7>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_amax_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_history];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_head];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_scale_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_inv_scale_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_hist_len];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_fp8_max];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_margin];");

    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd0];"); // cur amax
    let _ = writeln!(out, "    mov.f32 %f2, {zero};");
    let _ = writeln!(out, "    st.global.f32 [%rd0], %f2;"); // reset amax for next step!
    let _ = writeln!(out, "    ld.global.u32 %r2, [%rd2];"); // head
    let _ = writeln!(out, "    rem.u32 %r2, %r2, %r0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd5;");
    let _ = writeln!(out, "    st.global.f32 [%rd5], %f1;"); // history[head] = amax
    let _ = writeln!(out, "    add.u32 %r2, %r2, 1;");
    let _ = writeln!(out, "    rem.u32 %r2, %r2, %r0;");
    let _ = writeln!(out, "    st.global.u32 [%rd2], %r2;");

    // Scan max(history[0..hist_len])
    let _ = writeln!(out, "    mov.f32 %f3, {zero};");
    let _ = writeln!(out, "    mov.u32 %r3, 0;");
    let _ = writeln!(out, "L_DSU_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    @!%p0 bra L_DSU_COMP;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd6];");
    let _ = writeln!(out, "    max.f32 %f3, %f3, %f4;");
    let _ = writeln!(out, "    add.u32 %r3, %r3, 1;");
    let _ = writeln!(out, "    bra L_DSU_LOOP;");

    let _ = writeln!(out, "L_DSU_COMP:");
    let _ = writeln!(out, "    setp.gt.f32 %p1, %f3, {zero};");
    let _ = writeln!(out, "    mov.f32 %f5, {one};");
    let _ = writeln!(out, "    @!%p1 bra L_DSU_ST;");
    let _ = writeln!(out, "    min.u32 %r4, %r1, 12;");
    let _ = writeln!(out, "    mov.u32 %r5, 1;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, %r4;"); // 2^margin
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f6, %r5;");
    let _ = writeln!(out, "    div.rn.f32 %f5, %f0, %f3;"); // fp8_max / hist_max
    let _ = writeln!(out, "    div.rn.f32 %f5, %f5, %f6;"); // / 2^margin
    let _ = writeln!(out, "    max.f32 %f5, %f5, {lo_clamp};");
    let _ = writeln!(out, "    min.f32 %f5, %f5, {hi_clamp};");

    let _ = writeln!(out, "L_DSU_ST:");
    let _ = writeln!(out, "    rcp.rn.f32 %f7, %f5;");
    let _ = writeln!(out, "    st.global.f32 [%rd3], %f5;");
    let _ = writeln!(out, "    st.global.f32 [%rd4], %f7;");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Real `sm_89` / `sm_90` / `sm_90a` / `sm_100a` `64x64x32` FP8 Tensor Core GEMM + Fused `amax` Epilogue!
///
/// - `a_is_e5m2 == false`: `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (Forward GEMM)
/// - `a_is_e5m2 == true`:  `mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32` (Backward dX/dW GEMM)
///
/// Computes `C_f32[M, N] = (A_fp8[M, K] @ B_fp8[N, K]^T) * inv_scale_a * inv_scale_b` and atomically
/// reduces `amax_out[0] = max(amax_out[0], max(|C_f32|))` in one pass with 0 stack & 0 spills!
fn emit_fp8_mma_gemm_amax(target: PtxTarget, a_is_e5m2: bool, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let (name, mma_op, pfx) = if a_is_e5m2 {
        (
            "strata_rt_fp8_gemm_e5m2_e4m3_amax",
            "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32",
            "FP8B",
        )
    } else {
        (
            "strata_rt_fp8_gemm_e4m3_amax",
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
            "FP8F",
        )
    };
    let _ = writeln!(
        out,
        "// Strata M41 Real Hardware FP8 Tensor Core 64x64x32 GEMM + Fused amax ({mma_op}, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry {name}(");
    let _ = writeln!(out, "    .param .u64 p_a_fp8,");
    let _ = writeln!(out, "    .param .u64 p_b_fp8,");
    let _ = writeln!(out, "    .param .u64 p_c_f32,");
    let _ = writeln!(out, "    .param .u64 p_inv_scale_a,");
    let _ = writeln!(out, "    .param .u64 p_inv_scale_b,");
    let _ = writeln!(out, "    .param .u64 p_amax_out,");
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<24>;");
    let _ = writeln!(out, "    .reg .b32 %ra<8>;"); // A fragments (2 row-tiles x 4 regs)
    let _ = writeln!(out, "    .reg .b32 %rb<8>;"); // B fragments (4 col-tiles x 2 regs)
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %fc<32>;"); // 2x4 m16n8 accumulators = 32 FP32 regs!
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    // 64x32 A (2048 B) + 64x32 B (2048 B) + 4-warp amax (16 B) = 4,112 B SRAM!
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[2048];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b[2048];");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_m[16];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a_fp8];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b_fp8];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_c_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_inv_scale_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_inv_scale_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_amax_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");

    // 4 warps = 128 threads in 2x2 warp grid covering 64x64 C tile
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r3, %r3, 6;"); // m0 = ctaid.y * 64
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r4, %r4, 6;"); // n0 = ctaid.x * 64
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;"); // 0..127
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r7, %r5, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r8, %r6, 1;"); // wy (0..1)
    let _ = writeln!(out, "    shl.b32 %r8, %r8, 5;"); // wm = wy * 32
    let _ = writeln!(out, "    and.b32 %r9, %r6, 1;"); // wx (0..1)
    let _ = writeln!(out, "    shl.b32 %r9, %r9, 5;"); // wn = wx * 32
    let _ = writeln!(out, "    shr.u32 %r10, %r7, 2;"); // groupID = lane >> 2 (0..7)
    let _ = writeln!(out, "    and.b32 %r11, %r7, 3;"); // tid_in_group = lane & 3 (0..3)
    let _ = writeln!(out, "    shl.b32 %r12, %r11, 2;"); // k_off = tid_in_group * 4 (0, 4, 8, 12)

    for i in 0_u32..32 {
        let _ = writeln!(out, "    mov.f32 %fc{i}, {zero};");
    }

    // Cooperative load geometry: 128 threads load 2048 B = 512 u32 words (4 u32/thread, row = tid/8 + s*16, col4 = (tid%8)*4)
    let _ = writeln!(out, "    shr.u32 %r13, %r5, 3;"); // l_row0 = tid >> 3 (0..15)
    let _ = writeln!(out, "    and.b32 %r14, %r5, 7;");
    let _ = writeln!(out, "    shl.b32 %r14, %r14, 2;"); // l_k = (tid & 7) * 4 (0..28)

    let _ = writeln!(out, "    mov.u64 %rd6, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd7, smem_b;");
    let _ = writeln!(out, "    mov.u32 %r15, 0;"); // k0 = 0
    let _ = writeln!(out, "L_{pfx}_KLOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r15, %r1;");
    let _ = writeln!(out, "    @!%p0 bra L_{pfx}_EPILOGUE;");

    // Stage 64x32 tile of A and 64x32 tile of B into SRAM (4 u32 loads per thread each!)
    let _ = writeln!(out, "    add.u32 %r16, %r15, %r14;"); // gk
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r16, %r1;");
    for s in 0_u32..4 {
        let row_add = s * 16;
        // Load A[m0 + l_row, k0 + l_k] (4 bytes)
        let _ = writeln!(out, "    add.u32 %r17, %r13, {row_add};"); // lr
        let _ = writeln!(out, "    add.u32 %r18, %r3, %r17;"); // gm
        let _ = writeln!(out, "    setp.lt.u32 %p2, %r18, %r0;");
        let _ = writeln!(out, "    and.pred %p2, %p2, %p1;");
        let _ = writeln!(out, "    mov.u32 %r19, 0;");
        let _ = writeln!(out, "    @!%p2 bra L_{pfx}_SA{s};");
        let _ = writeln!(out, "    mad.lo.u32 %r20, %r18, %r1, %r16;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r20;");
        let _ = writeln!(out, "    add.u64 %rd8, %rd0, %rd8;");
        let _ = writeln!(out, "    ld.global.u32 %r19, [%rd8];");
        let _ = writeln!(out, "L_{pfx}_SA{s}:");
        let _ = writeln!(out, "    shl.b32 %r20, %r17, 5;");
        let _ = writeln!(out, "    add.u32 %r20, %r20, %r14;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r20;");
        let _ = writeln!(out, "    add.u64 %rd8, %rd6, %rd8;");
        let _ = writeln!(out, "    st.shared.u32 [%rd8], %r19;");

        // Load B[n0 + l_row, k0 + l_k] (4 bytes)
        let _ = writeln!(out, "    add.u32 %r18, %r4, %r17;"); // gn
        let _ = writeln!(out, "    setp.lt.u32 %p2, %r18, %r2;");
        let _ = writeln!(out, "    and.pred %p2, %p2, %p1;");
        let _ = writeln!(out, "    mov.u32 %r19, 0;");
        let _ = writeln!(out, "    @!%p2 bra L_{pfx}_SB{s};");
        let _ = writeln!(out, "    mad.lo.u32 %r20, %r18, %r1, %r16;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r20;");
        let _ = writeln!(out, "    add.u64 %rd8, %rd1, %rd8;");
        let _ = writeln!(out, "    ld.global.u32 %r19, [%rd8];");
        let _ = writeln!(out, "L_{pfx}_SB{s}:");
        let _ = writeln!(out, "    shl.b32 %r20, %r17, 5;");
        let _ = writeln!(out, "    add.u32 %r20, %r20, %r14;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r20;");
        let _ = writeln!(out, "    add.u64 %rd8, %rd7, %rd8;");
        let _ = writeln!(out, "    st.shared.u32 [%rd8], %r19;");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // Load A fragments (2 row-tiles of 16: wm + 0, wm + 16)
    for mi in 0_u32..2 {
        let base_r = mi * 16;
        let a_reg = mi * 4;
        let _ = writeln!(out, "    add.u32 %r17, %r8, %r10;");
        if base_r > 0 {
            let _ = writeln!(out, "    add.u32 %r17, %r17, {base_r};");
        }
        let _ = writeln!(out, "    shl.b32 %r17, %r17, 5;");
        let _ = writeln!(out, "    add.u32 %r17, %r17, %r12;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r17;");
        let _ = writeln!(out, "    add.u64 %rd8, %rd6, %rd8;");
        let _ = writeln!(out, "    ld.shared.b32 %ra{}, [%rd8];", a_reg);
        let _ = writeln!(out, "    ld.shared.b32 %ra{}, [%rd8+256];", a_reg + 1); // +8 rows * 32B
        let _ = writeln!(out, "    ld.shared.b32 %ra{}, [%rd8+16];", a_reg + 2); // +16 cols
        let _ = writeln!(out, "    ld.shared.b32 %ra{}, [%rd8+272];", a_reg + 3);
    }

    // Load B fragments (4 col-tiles of 8: wn + 0, 8, 16, 24)
    for ni in 0_u32..4 {
        let base_c = ni * 8;
        let b_reg = ni * 2;
        let _ = writeln!(out, "    add.u32 %r17, %r9, %r10;");
        if base_c > 0 {
            let _ = writeln!(out, "    add.u32 %r17, %r17, {base_c};");
        }
        let _ = writeln!(out, "    shl.b32 %r17, %r17, 5;");
        let _ = writeln!(out, "    add.u32 %r17, %r17, %r12;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r17;");
        let _ = writeln!(out, "    add.u64 %rd8, %rd7, %rd8;");
        let _ = writeln!(out, "    ld.shared.b32 %rb{}, [%rd8];", b_reg);
        let _ = writeln!(out, "    ld.shared.b32 %rb{}, [%rd8+16];", b_reg + 1);
    }

    // Issue 2 x 4 = 8 real FP8 Tensor Core `mma.sync.aligned.m16n8k32` instructions!
    for mi in 0_u32..2 {
        for ni in 0_u32..4 {
            let c = (mi * 4 + ni) * 4;
            let a = mi * 4;
            let b = ni * 2;
            let _ = writeln!(
                out,
                "    {mma_op} {{%fc{}, %fc{}, %fc{}, %fc{}}}, {{%ra{}, %ra{}, %ra{}, %ra{}}}, {{%rb{}, %rb{}}}, {{%fc{}, %fc{}, %fc{}, %fc{}}};",
                c,
                c + 1,
                c + 2,
                c + 3,
                a,
                a + 1,
                a + 2,
                a + 3,
                b,
                b + 1,
                c,
                c + 1,
                c + 2,
                c + 3
            );
        }
    }

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r15, %r15, 32;");
    let _ = writeln!(out, "    bra L_{pfx}_KLOOP;");

    // ---- FUSED DEQUANTIZE + STORE + AMAX EPILOGUE ----
    let _ = writeln!(out, "L_{pfx}_EPILOGUE:");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd3];"); // inv_scale_a
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd4];"); // inv_scale_b
    let _ = writeln!(out, "    mul.f32 %f0, %f0, %f1;"); // combined dequant scale
    let _ = writeln!(out, "    mov.f32 %f2, {zero};"); // local_amax
    let _ = writeln!(out, "    shl.b32 %r21, %r11, 1;"); // tid_in_group * 2

    for mi in 0_u32..2 {
        for ni in 0_u32..4 {
            let c = (mi * 4 + ni) * 4;
            let r_off = mi * 16;
            let c_off = ni * 8;
            // Two rows: row0 = m0 + wm + r_off + groupID, row1 = row0 + 8; two cols: col0 = n0 + wn + c_off + tid_in_group*2, col1 = col0 + 1
            for (sub, (dr, dc)) in [(0_u32, 0_u32), (0, 1), (8, 0), (8, 1)].iter().enumerate() {
                let fc = format!("%fc{}", c + sub as u32);
                let _ = writeln!(out, "    add.u32 %r17, %r3, %r8;");
                let _ = writeln!(out, "    add.u32 %r17, %r17, %r10;");
                if r_off + dr > 0 {
                    let _ = writeln!(out, "    add.u32 %r17, %r17, {};", r_off + dr);
                }
                let _ = writeln!(out, "    add.u32 %r18, %r4, %r9;");
                let _ = writeln!(out, "    add.u32 %r18, %r18, %r21;");
                if c_off + dc > 0 {
                    let _ = writeln!(out, "    add.u32 %r18, %r18, {};", c_off + dc);
                }
                let _ = writeln!(out, "    setp.lt.u32 %p1, %r17, %r0;");
                let _ = writeln!(out, "    setp.lt.u32 %p2, %r18, %r2;");
                let _ = writeln!(out, "    and.pred %p1, %p1, %p2;");
                let _ = writeln!(out, "    @!%p1 bra L_{pfx}_SK_{c}_{sub};");
                let _ = writeln!(out, "    mul.f32 %f3, {fc}, %f0;");
                let _ = writeln!(out, "    abs.f32 %f4, %f3;");
                let _ = writeln!(out, "    max.f32 %f2, %f2, %f4;");
                let _ = writeln!(out, "    mad.lo.u32 %r19, %r17, %r2, %r18;");
                let _ = writeln!(out, "    mul.wide.u32 %rd8, %r19, 4;");
                let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd8;");
                let _ = writeln!(out, "    st.global.f32 [%rd8], %f3;");
                let _ = writeln!(out, "L_{pfx}_SK_{c}_{sub}:");
            }
        }
    }

    // Fused CTA amax reduction -> 1 atomic max.u32!
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f4, %f2, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %f2, %f2, %f4;");
    }
    let _ = writeln!(out, "    mov.u64 %rd9, smem_m;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r7, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_{pfx}_MB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd9, %rd10;");
    let _ = writeln!(out, "    st.shared.f32 [%rd10], %f2;");
    let _ = writeln!(out, "L_{pfx}_MB:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r5, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd5, 0;");
    let _ = writeln!(out, "    and.pred %p1, %p1, %p2;");
    let _ = writeln!(out, "    @!%p1 bra L_{pfx}_EXIT;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd9];");
    for w in 1_u32..4 {
        let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd9+{}];", w * 4);
        let _ = writeln!(out, "    max.f32 %f2, %f2, %f4;");
    }
    let _ = writeln!(out, "    mov.b32 %r22, %f2;");
    let _ = writeln!(out, "    atom.global.max.u32 %r23, [%rd5], %r22;");
    let _ = writeln!(out, "L_{pfx}_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
