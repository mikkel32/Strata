//! Milestone 45 — Fine-Grained Block-Scaled FP8 (`1x128` Activations / `128x128` Weights) PTX Codegen.
//!
//! Implements DeepSeek-V3 / Qwen4-grade block-scaled FP8 training & inference kernels:
//! 1. `strata_rt_fp8_quant_1x128_e4m3` & `strata_rt_fp8_quant_1x128_e5m2`:
//!    Single-pass warp-shuffle quantization of `[M, K]` FP32 -> `[M, K]` FP8 + `[M, ceil(K/128)]` FP32 `inv_scales`.
//! 2. `strata_rt_fp8_quant_128x128_e4m3`:
//!    256-thread CTA block quantization of `[N, K]` FP32 weights -> `[N, K]` FP8 + `[ceil(N/128), ceil(K/128)]` FP32 `inv_scales`.
//! 3. `strata_rt_fp8_blockscaled_gemm_e4m3` & `strata_rt_fp8_blockscaled_gemm_e5m2_e4m3`:
//!    - On `sm_89`/`sm_90`/`sm_90a`/`sm_100a`: **3-stage `cp.async.cg.shared.global` + XOR-swizzled SRAM +
//!      real `mma.sync.aligned.m16n8k32.row.col.f32.{e4m3|e5m2}.e4m3.f32`** with inner `K=128` FP32 block-scale
//!      promotion (`fma.rn.f32 %fc, %tb, s_a * s_b, %fc`) and optional fused global `amax` epilogue.
//!    - On `sm_75`/`sm_80`: bit-exact FP8 SRAM-cached dequant + inner `K=128` FP32 block-promoted GEMM
//!      with identical ABI so local Turing/Ampere execution & `torch.autograd.gradcheck` verify exact parity.

use std::fmt::Write;

use crate::emit_fp8::{
    emit_e4m3_u32_to_f32, emit_e5m2_u32_to_f32, emit_f32_to_e4m3_u32, emit_f32_to_e5m2_u32,
};
use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M45 block-scaled FP8 kernels for `target`.
pub fn emit_fp8_blockscaled_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_fp8_blockscaled_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M45 fine-grained block-scaled FP8 kernels for `target`.
pub(crate) fn emit_fp8_blockscaled_kernels(target: PtxTarget, out: &mut String) {
    emit_fp8_quant_1x128(target, false, out);
    out.push('\n');
    emit_fp8_quant_1x128(target, true, out);
    out.push('\n');
    emit_fp8_quant_128x128_e4m3(target, out);
    out.push('\n');
    if target.supports_fp8_mma() {
        emit_fp8_blockscaled_gemm_mma(target, false, out);
        out.push('\n');
        emit_fp8_blockscaled_gemm_mma(target, true, out);
    } else {
        emit_fp8_blockscaled_gemm_emul(target, false, out);
        out.push('\n');
        emit_fp8_blockscaled_gemm_emul(target, true, out);
    }
}

/// Fused 1-warp-per-`(row, kb)` `1x128` FP8 quantization (`Grid=(ceil(K/128), M, 1)`, `Block=(32, 1, 1)`).
fn emit_fp8_quant_1x128(target: PtxTarget, is_e5m2: bool, out: &mut String) {
    let (name, fp8_max, pfx) = if is_e5m2 {
        ("strata_rt_fp8_quant_1x128_e5m2", 57344.0_f32, "Q128_52")
    } else {
        ("strata_rt_fp8_quant_1x128_e4m3", 448.0_f32, "Q128_43")
    };
    let zero = ptx_f32_hex(0.0);
    let eps = ptx_f32_hex(1e-12);
    let max_hex = ptx_f32_hex(fp8_max);
    let inv_max_hex = ptx_f32_hex(1.0 / fp8_max);

    let _ = writeln!(
        out,
        "// Strata M45 Block-Scaled 1x128 FP8 Quantizer ({name}, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry {name}(");
    let _ = writeln!(out, "    .param .u64 p_in_f32,");
    let _ = writeln!(out, "    .param .u64 p_out_u8,");
    let _ = writeln!(out, "    .param .u64 p_inv_scales,");
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_k");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<18>;");
    let _ = writeln!(out, "    .reg .u64 %rd<8>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_inv_scales];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.y;"); // row
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;"); // kb
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_{pfx}_EXIT;");

    // col0 = kb * 128 + lane * 4
    let _ = writeln!(out, "    shl.b32 %r5, %r3, 7;");
    let _ = writeln!(out, "    shl.b32 %r6, %r4, 2;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r6;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r2, %r1;"); // row * K (elem offset)

    let _ = writeln!(out, "    mov.f32 %f4, {zero};"); // local amax
    for j in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %f{j}, {zero};");
        let _ = writeln!(out, "    add.u32 %r7, %r5, {j};");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");
        let _ = writeln!(out, "    @!%p1 bra L_{pfx}_LD{j};");
        let _ = writeln!(out, "    cvt.u64.u32 %rd4, %r7;");
        let _ = writeln!(out, "    add.u64 %rd4, %rd3, %rd4;");
        let _ = writeln!(out, "    shl.b64 %rd4, %rd4, 2;");
        let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd4;");
        let _ = writeln!(out, "    ld.global.f32 %f{j}, [%rd4];");
        let _ = writeln!(out, "    abs.f32 %f5, %f{j};");
        let _ = writeln!(out, "    max.f32 %f4, %f4, %f5;");
        let _ = writeln!(out, "L_{pfx}_LD{j}:");
    }

    // 5-step warp butterfly amax reduction -> exact 1x128 tile amax in all 32 lanes
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f5, %f4, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %f4, %f4, %f5;");
    }

    let _ = writeln!(out, "    max.f32 %f4, %f4, {eps};");
    let _ = writeln!(out, "    mul.f32 %f6, %f4, {inv_max_hex};"); // inv_scale = amax / fp8_max
    let _ = writeln!(out, "    mov.f32 %f8, {max_hex};");
    let _ = writeln!(out, "    div.rn.f32 %f7, %f8, %f4;"); // scale = fp8_max / amax

    // Lane 0 writes inv_scales[row * kb_cnt + kb]
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r4, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_{pfx}_QUANT;");
    let _ = writeln!(out, "    add.u32 %r8, %r1, 127;");
    let _ = writeln!(out, "    shr.u32 %r8, %r8, 7;"); // kb_cnt
    let _ = writeln!(out, "    mad.lo.u32 %r9, %r2, %r8, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd5;");
    let _ = writeln!(out, "    st.global.f32 [%rd5], %f6;");

    let _ = writeln!(out, "L_{pfx}_QUANT:");
    for j in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r7, %r5, {j};");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");
        let _ = writeln!(out, "    @!%p1 bra L_{pfx}_ST{j};");
        let _ = writeln!(out, "    mul.f32 %f9, %f{j}, %f7;");
        let enc_lbl = format!("L_{pfx}_ENC{j}");
        if is_e5m2 {
            emit_f32_to_e5m2_u32(
                "%f9",
                "%r10",
                ["%r11", "%r12", "%r13", "%r14", "%r15"],
                "%f10",
                ["%p2", "%p3"],
                &enc_lbl,
                out,
            );
        } else {
            emit_f32_to_e4m3_u32(
                "%f9",
                "%r10",
                ["%r11", "%r12", "%r13", "%r14", "%r15"],
                "%f10",
                ["%p2", "%p3"],
                &enc_lbl,
                out,
            );
        }
        let _ = writeln!(out, "    cvt.u64.u32 %rd4, %r7;");
        let _ = writeln!(out, "    add.u64 %rd4, %rd3, %rd4;");
        let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd4;");
        let _ = writeln!(out, "    st.global.u8 [%rd4], %r10;");
        let _ = writeln!(out, "L_{pfx}_ST{j}:");
    }

    let _ = writeln!(out, "L_{pfx}_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused 256-thread CTA `128x128` E4M3FN Weight Block Quantizer (`Grid=(ceil(K/128), ceil(N/128), 1)`, `Block=(256, 1, 1)`).
fn emit_fp8_quant_128x128_e4m3(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let eps = ptx_f32_hex(1e-12);
    let max_hex = ptx_f32_hex(448.0);
    let inv_max_hex = ptx_f32_hex(1.0 / 448.0);

    let _ = writeln!(
        out,
        "// Strata M45 Block-Scaled 128x128 FP8 E4M3 Weight Quantizer (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_fp8_quant_128x128_e4m3(");
    let _ = writeln!(out, "    .param .u64 p_in_f32,");
    let _ = writeln!(out, "    .param .u64 p_out_u8,");
    let _ = writeln!(out, "    .param .u64 p_inv_scales,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_k");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<22>;");
    let _ = writeln!(out, "    .reg .u64 %rd<8>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_m[32];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_inv_scales];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.y;"); // nb
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;"); // kb
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;"); // 0..255
    let _ = writeln!(out, "    shr.u32 %r5, %r4, 5;"); // warp 0..7
    let _ = writeln!(out, "    and.b32 %r6, %r4, 31;"); // lane 0..31
    let _ = writeln!(out, "    shl.b32 %r7, %r2, 7;"); // n0 = nb * 128
    let _ = writeln!(out, "    shl.b32 %r8, %r3, 7;"); // k0 = kb * 128
    let _ = writeln!(out, "    shl.b32 %r9, %r6, 2;"); // lane * 4
    let _ = writeln!(out, "    add.u32 %r9, %r8, %r9;"); // col0 = k0 + lane * 4

    // Pass 1: reduce exact block amax across 16 row-strides x 4 cols = 64 elements/thread
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    mov.u32 %r10, 0;"); // s = 0..15
    let _ = writeln!(out, "L_QW_P1:");
    let _ = writeln!(out, "    shl.b32 %r11, %r10, 3;"); // s * 8
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r5;"); // lr = s*8 + warp (0..127)
    let _ = writeln!(out, "    add.u32 %r12, %r7, %r11;"); // gn
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r12, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_QW_P1_NEXT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r12, %r1;");
    for j in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r13, %r9, {j};");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r13, %r1;");
        let _ = writeln!(out, "    @!%p1 bra L_QW_P1_C{j};");
        let _ = writeln!(out, "    cvt.u64.u32 %rd4, %r13;");
        let _ = writeln!(out, "    add.u64 %rd4, %rd3, %rd4;");
        let _ = writeln!(out, "    shl.b64 %rd4, %rd4, 2;");
        let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd4;");
        let _ = writeln!(out, "    ld.global.f32 %f1, [%rd4];");
        let _ = writeln!(out, "    abs.f32 %f1, %f1;");
        let _ = writeln!(out, "    max.f32 %f0, %f0, %f1;");
        let _ = writeln!(out, "L_QW_P1_C{j}:");
    }
    let _ = writeln!(out, "L_QW_P1_NEXT:");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r10, 16;");
    let _ = writeln!(out, "    @%p0 bra L_QW_P1;");

    // Warp + CTA reduction of amax -> thread 0 computes scale & stores inv_scale
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f1, %f0, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %f0, %f0, %f1;");
    }
    let _ = writeln!(out, "    mov.u64 %rd5, smem_m;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r6, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_QW_B1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd5, %rd6;");
    let _ = writeln!(out, "    st.shared.f32 [%rd6], %f0;");
    let _ = writeln!(out, "L_QW_B1:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r4, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_QW_B2;");
    let _ = writeln!(out, "    ld.shared.f32 %f0, [%rd5];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd5+{}];", w * 4);
        let _ = writeln!(out, "    max.f32 %f0, %f0, %f1;");
    }
    let _ = writeln!(out, "    max.f32 %f0, %f0, {eps};");
    let _ = writeln!(out, "    mul.f32 %f2, %f0, {inv_max_hex};"); // inv_scale
    let _ = writeln!(out, "    mov.f32 %f4, {max_hex};");
    let _ = writeln!(out, "    div.rn.f32 %f3, %f4, %f0;"); // scale
    let _ = writeln!(out, "    st.shared.f32 [%rd5], %f3;");
    let _ = writeln!(out, "    add.u32 %r14, %r1, 127;");
    let _ = writeln!(out, "    shr.u32 %r14, %r14, 7;"); // kb_cnt
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r2, %r14, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r15, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd6;");
    let _ = writeln!(out, "    st.global.f32 [%rd6], %f2;");
    let _ = writeln!(out, "L_QW_B2:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd5];"); // broadcast scale

    // Pass 2: quantize all 64 elements/thread (L1/L2 hot!)
    let _ = writeln!(out, "    mov.u32 %r10, 0;");
    let _ = writeln!(out, "L_QW_P2:");
    let _ = writeln!(out, "    shl.b32 %r11, %r10, 3;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r5;");
    let _ = writeln!(out, "    add.u32 %r12, %r7, %r11;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r12, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_QW_P2_NEXT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r12, %r1;");
    for j in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r13, %r9, {j};");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r13, %r1;");
        let _ = writeln!(out, "    @!%p1 bra L_QW_P2_C{j};");
        let _ = writeln!(out, "    cvt.u64.u32 %rd4, %r13;");
        let _ = writeln!(out, "    add.u64 %rd4, %rd3, %rd4;");
        let _ = writeln!(out, "    shl.b64 %rd6, %rd4, 2;");
        let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd6;");
        let _ = writeln!(out, "    ld.global.f32 %f1, [%rd6];");
        let _ = writeln!(out, "    mul.f32 %f1, %f1, %f3;");
        emit_f32_to_e4m3_u32(
            "%f1",
            "%r15",
            ["%r16", "%r17", "%r18", "%r19", "%r20"],
            "%f5",
            ["%p2", "%p3"],
            &format!("L_QW_E{j}"),
            out,
        );
        let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd4;");
        let _ = writeln!(out, "    st.global.u8 [%rd7], %r15;");
        let _ = writeln!(out, "L_QW_P2_C{j}:");
    }
    let _ = writeln!(out, "L_QW_P2_NEXT:");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r10, 16;");
    let _ = writeln!(out, "    @%p0 bra L_QW_P2;");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Native `sm_89`/`sm_90`/`sm_90a`/`sm_100a` 3-Stage `cp.async.cg` + XOR-Swizzled SRAM +
/// `mma.sync.aligned.m16n8k32` + Inner `K=128` FP32 Block-Scale Promotion GEMM.
///
/// `Grid = (ceil(N/64), ceil(M/64), 1)`, `Block = (128, 1, 1)` (4 warps, 12.8 KiB SRAM, 0 spills).
fn emit_fp8_blockscaled_gemm_mma(target: PtxTarget, a_is_e5m2: bool, out: &mut String) {
    let (name, mma_op, pfx) = if a_is_e5m2 {
        (
            "strata_rt_fp8_blockscaled_gemm_e5m2_e4m3",
            "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32",
            "BS52",
        )
    } else {
        (
            "strata_rt_fp8_blockscaled_gemm_e4m3",
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
            "BS43",
        )
    };
    let zero = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        "// Strata M45 Native Block-Scaled FP8 3-Stage cp.async.cg + m16n8k32 GEMM ({name}, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry {name}(");
    let _ = writeln!(out, "    .param .u64 p_a_u8,");
    let _ = writeln!(out, "    .param .u64 p_b_u8,");
    let _ = writeln!(out, "    .param .u64 p_sa_f32,");
    let _ = writeln!(out, "    .param .u64 p_sb_f32,");
    let _ = writeln!(out, "    .param .u64 p_c_f32,");
    let _ = writeln!(out, "    .param .u64 p_amax_out,");
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_b_scale_mode");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<36>;");
    let _ = writeln!(out, "    .reg .b32 %ra<8>;");
    let _ = writeln!(out, "    .reg .b32 %rb<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %fc<32>;"); // Master FP32 accumulators
    let _ = writeln!(out, "    .reg .f32 %tb<32>;"); // Per-K128-block FP32 accumulators
    let _ = writeln!(out, "    .reg .f32 %fsa<4>;");
    let _ = writeln!(out, "    .reg .f32 %fsb<8>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    // 3-stage ring buffer: 3 * (64x32 A + 64x32 B) = 12,288 B + 512 B block scales + 16 B amax
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[6144];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b[6144];");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_sa[256];");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_sb[256];");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_m[16];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_sa_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_sb_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_c_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_amax_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_b_scale_mode];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r4, %r4, 6;"); // m0 = ctaid.y * 64
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 6;"); // n0 = ctaid.x * 64
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;"); // 0..127
    let _ = writeln!(out, "    shr.u32 %r7, %r6, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r8, %r6, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r9, %r7, 1;");
    let _ = writeln!(out, "    shl.b32 %r9, %r9, 5;"); // wm = (warp>>1) * 32
    let _ = writeln!(out, "    and.b32 %r10, %r7, 1;");
    let _ = writeln!(out, "    shl.b32 %r10, %r10, 5;"); // wn = (warp&1) * 32
    let _ = writeln!(out, "    shr.u32 %r11, %r8, 2;"); // groupID 0..7
    let _ = writeln!(out, "    and.b32 %r12, %r8, 3;"); // tid_in_group 0..3
    let _ = writeln!(out, "    shl.b32 %r13, %r12, 2;"); // k_off = tid_in_group * 4 (0,4,8,12)

    // 16-byte cooperative load geometry: 128 threads -> 64 rows x 2 chunks of 16B!
    let _ = writeln!(out, "    shr.u32 %r14, %r6, 1;"); // l_row = tid >> 1 (0..63)
    let _ = writeln!(out, "    and.b32 %r15, %r6, 1;");
    let _ = writeln!(out, "    shl.b32 %r15, %r15, 4;"); // l_col16 = (tid & 1) * 16 (0 or 16)
    // XOR swizzle bit: flip 16B half on odd rows (`swz_col = l_col16 ^ ((l_row & 1) << 4)`)
    let _ = writeln!(out, "    and.b32 %r16, %r14, 1;");
    let _ = writeln!(out, "    shl.b32 %r16, %r16, 4;");
    let _ = writeln!(out, "    xor.b32 %r16, %r15, %r16;"); // swz_col16
    let _ = writeln!(out, "    shl.b32 %r17, %r14, 5;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r16;"); // static per-stage byte offset (0..2032)

    // Alignment predicate: K % 16 == 0 enables fast 16B `cp.async.cg.shared.global`
    let _ = writeln!(out, "    and.b32 %r18, %r1, 15;");
    let _ = writeln!(out, "    setp.eq.u32 %p5, %r18, 0;");
    // Row in-bounds predicates for A and B loaders
    let _ = writeln!(out, "    add.u32 %r18, %r4, %r14;"); // ga_row
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r18, %r0;");
    let _ = writeln!(out, "    add.u32 %r19, %r5, %r14;"); // gb_row
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r19, %r2;");

    let _ = writeln!(out, "    mov.u64 %rd6, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd7, smem_b;");
    let _ = writeln!(out, "    mov.u64 %rd8, smem_sa;");
    let _ = writeln!(out, "    mov.u64 %rd9, smem_sb;");

    for i in 0_u32..32 {
        let _ = writeln!(out, "    mov.f32 %fc{i}, {zero};");
    }

    // Total 32-element K-steps = ceil(K / 32), kb_cnt = ceil(K / 128)
    let _ = writeln!(out, "    add.u32 %r20, %r1, 31;");
    let _ = writeln!(out, "    shr.u32 %r20, %r20, 5;"); // n_ksteps
    let _ = writeln!(out, "    add.u32 %r21, %r1, 127;");
    let _ = writeln!(out, "    shr.u32 %r21, %r21, 7;"); // kb_cnt
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r20, 0;");
    let _ = writeln!(out, "    @%p0 bra L_{pfx}_EPILOGUE;");

    // Helper closure: issue 16B `cp.async.cg.shared.global` (with scalar tail fallback) for k_step `%r_step` into stage `%r_st`
    let emit_stage_async = |tag: &str, step_reg: &str, st_reg: &str, out: &mut String| {
        // stage byte base = st * 2048 + l_smem_off
        let _ = writeln!(out, "    shl.b32 %r26, {st_reg}, 11;");
        let _ = writeln!(out, "    add.u32 %r26, %r26, %r17;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd10, %r26;");
        let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd10;"); // smem_a dst
        let _ = writeln!(out, "    add.u64 %rd12, %rd7, %rd10;"); // smem_b dst

        let _ = writeln!(out, "    shl.b32 %r27, {step_reg}, 5;"); // k0 = step * 32
        let _ = writeln!(out, "    add.u32 %r27, %r27, %r15;"); // gk = k0 + l_col16
        let _ = writeln!(out, "    add.u32 %r28, %r27, 15;");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r28, %r1;");
        let _ = writeln!(out, "    and.pred %p1, %p1, %p5;"); // vec16_k_ok

        // ---- Load A 16B ----
        let _ = writeln!(out, "    and.pred %p2, %p6, %p1;");
        let _ = writeln!(out, "    @!%p2 bra L_{pfx}_{tag}_ASC;");
        let _ = writeln!(out, "    mul.wide.u32 %rd13, %r18, %r1;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r27;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd13, %rd14;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd0, %rd13;");
        let _ = writeln!(out, "    cp.async.cg.shared.global [%rd11], [%rd13], 16;");
        let _ = writeln!(out, "    bra L_{pfx}_{tag}_ADONE;");
        let _ = writeln!(out, "L_{pfx}_{tag}_ASC:");
        let _ = writeln!(out, "    mov.b32 %r29, 0;");
        let _ = writeln!(
            out,
            "    st.shared.v4.u32 [%rd11], {{%r29, %r29, %r29, %r29}};"
        );
        let _ = writeln!(out, "    @!%p6 bra L_{pfx}_{tag}_ADONE;");
        let _ = writeln!(out, "    mul.wide.u32 %rd13, %r18, %r1;");
        let _ = writeln!(out, "    mov.u32 %r30, 0;");
        let _ = writeln!(out, "L_{pfx}_{tag}_AL:");
        let _ = writeln!(out, "    add.u32 %r31, %r27, %r30;");
        let _ = writeln!(out, "    setp.ge.u32 %p3, %r31, %r1;");
        let _ = writeln!(out, "    @%p3 bra L_{pfx}_{tag}_ADONE;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r31;");
        let _ = writeln!(out, "    add.u64 %rd14, %rd13, %rd14;");
        let _ = writeln!(out, "    add.u64 %rd14, %rd0, %rd14;");
        let _ = writeln!(out, "    ld.global.u8 %r32, [%rd14];");
        let _ = writeln!(out, "    cvt.u64.u32 %rd15, %r30;");
        let _ = writeln!(out, "    add.u64 %rd15, %rd11, %rd15;");
        let _ = writeln!(out, "    st.shared.u8 [%rd15], %r32;");
        let _ = writeln!(out, "    add.u32 %r30, %r30, 1;");
        let _ = writeln!(out, "    setp.lt.u32 %p3, %r30, 16;");
        let _ = writeln!(out, "    @%p3 bra L_{pfx}_{tag}_AL;");
        let _ = writeln!(out, "L_{pfx}_{tag}_ADONE:");

        // ---- Load B 16B ----
        let _ = writeln!(out, "    and.pred %p2, %p7, %p1;");
        let _ = writeln!(out, "    @!%p2 bra L_{pfx}_{tag}_BSC;");
        let _ = writeln!(out, "    mul.wide.u32 %rd13, %r19, %r1;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r27;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd13, %rd14;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd1, %rd13;");
        let _ = writeln!(out, "    cp.async.cg.shared.global [%rd12], [%rd13], 16;");
        let _ = writeln!(out, "    bra L_{pfx}_{tag}_BDONE;");
        let _ = writeln!(out, "L_{pfx}_{tag}_BSC:");
        let _ = writeln!(out, "    mov.b32 %r29, 0;");
        let _ = writeln!(
            out,
            "    st.shared.v4.u32 [%rd12], {{%r29, %r29, %r29, %r29}};"
        );
        let _ = writeln!(out, "    @!%p7 bra L_{pfx}_{tag}_BDONE;");
        let _ = writeln!(out, "    mul.wide.u32 %rd13, %r19, %r1;");
        let _ = writeln!(out, "    mov.u32 %r30, 0;");
        let _ = writeln!(out, "L_{pfx}_{tag}_BL:");
        let _ = writeln!(out, "    add.u32 %r31, %r27, %r30;");
        let _ = writeln!(out, "    setp.ge.u32 %p3, %r31, %r1;");
        let _ = writeln!(out, "    @%p3 bra L_{pfx}_{tag}_BDONE;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r31;");
        let _ = writeln!(out, "    add.u64 %rd14, %rd13, %rd14;");
        let _ = writeln!(out, "    add.u64 %rd14, %rd1, %rd14;");
        let _ = writeln!(out, "    ld.global.u8 %r32, [%rd14];");
        let _ = writeln!(out, "    cvt.u64.u32 %rd15, %r30;");
        let _ = writeln!(out, "    add.u64 %rd15, %rd12, %rd15;");
        let _ = writeln!(out, "    st.shared.u8 [%rd15], %r32;");
        let _ = writeln!(out, "    add.u32 %r30, %r30, 1;");
        let _ = writeln!(out, "    setp.lt.u32 %p3, %r30, 16;");
        let _ = writeln!(out, "    @%p3 bra L_{pfx}_{tag}_BL;");
        let _ = writeln!(out, "L_{pfx}_{tag}_BDONE:");
        let _ = writeln!(out, "    cp.async.commit_group;");
    };

    // Prime 3-stage pipeline: stage 0 (step 0) and stage 1 (step 1 if n_ksteps > 1)
    let _ = writeln!(out, "    mov.u32 %r22, 0;"); // step 0
    let _ = writeln!(out, "    mov.u32 %r23, 0;"); // stage 0
    emit_stage_async("P0", "%r22", "%r23", out);

    let _ = writeln!(out, "    setp.gt.u32 %p0, %r20, 1;");
    let _ = writeln!(out, "    @!%p0 bra L_{pfx}_PRIME_WAIT;");
    let _ = writeln!(out, "    mov.u32 %r22, 1;");
    let _ = writeln!(out, "    mov.u32 %r23, 1;");
    emit_stage_async("P1", "%r22", "%r23", out);

    let _ = writeln!(out, "L_{pfx}_PRIME_WAIT:");
    // Zero per-K128 block accumulators before first block
    for i in 0_u32..32 {
        let _ = writeln!(out, "    mov.f32 %tb{i}, {zero};");
    }

    let _ = writeln!(out, "    mov.u32 %r22, 0;"); // cur_step = 0
    let _ = writeln!(out, "    mov.u32 %r23, 0;"); // cur_stage = 0 (mod 3)
    let _ = writeln!(out, "L_{pfx}_LOOP:");
    // True 3-stage overlap: prefetch (cur_step + 2) into stage ((cur_stage + 2) % 3)
    // and wait only for the oldest group (`cur_stage`), keeping 1-2 async transfers in flight!
    let _ = writeln!(out, "    add.u32 %r24, %r22, 2;"); // prefetch_step = cur_step + 2
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r24, %r20;");
    let _ = writeln!(out, "    @!%p0 bra L_{pfx}_DRAIN_WAIT;");
    let _ = writeln!(out, "    add.u32 %r25, %r23, 2;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r25, 3;");
    let _ = writeln!(out, "    @%p1 sub.u32 %r25, %r25, 3;");
    emit_stage_async("PF", "%r24", "%r25", out);
    let _ = writeln!(out, "    cp.async.wait_group 2;");
    let _ = writeln!(out, "    bra L_{pfx}_STAGE_READY;");
    let _ = writeln!(out, "L_{pfx}_DRAIN_WAIT:");
    let _ = writeln!(out, "    add.u32 %r24, %r22, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r24, %r20;");
    let _ = writeln!(out, "    @!%p0 bra L_{pfx}_FINAL_WAIT;");
    let _ = writeln!(out, "    cp.async.wait_group 1;");
    let _ = writeln!(out, "    bra L_{pfx}_STAGE_READY;");
    let _ = writeln!(out, "L_{pfx}_FINAL_WAIT:");
    let _ = writeln!(out, "    cp.async.wait_group 0;");
    let _ = writeln!(out, "L_{pfx}_STAGE_READY:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Compute stage base pointers for `cur_stage`
    let _ = writeln!(out, "    shl.b32 %r26, %r23, 11;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd10, %r26;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd10;"); // smem_a[cur_stage]
    let _ = writeln!(out, "    add.u64 %rd12, %rd7, %rd10;"); // smem_b[cur_stage]

    // Load A fragments (2 x 16 rows) with XOR swizzle matching `(row & 1) << 4`
    for mi in 0_u32..2 {
        let base_r = mi * 16;
        let a_reg = mi * 4;
        let _ = writeln!(out, "    add.u32 %r27, %r9, %r11;");
        if base_r > 0 {
            let _ = writeln!(out, "    add.u32 %r27, %r27, {base_r};");
        }
        // Notice: row0 and row0+8 have the SAME parity `(row & 1)`!
        let _ = writeln!(out, "    and.b32 %r28, %r27, 1;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;"); // swz0 = (row & 1) * 16
        let _ = writeln!(out, "    xor.b32 %r29, %r28, 16;"); // swz1 = swz0 ^ 16
        let _ = writeln!(out, "    shl.b32 %r30, %r27, 5;"); // row * 32
        let _ = writeln!(out, "    add.u32 %r31, %r30, %r13;"); // row*32 + k_off
        let _ = writeln!(out, "    add.u32 %r32, %r31, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r32;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd11, %rd13;");
        let _ = writeln!(out, "    ld.shared.b32 %ra{}, [%rd13];", a_reg);
        let _ = writeln!(out, "    ld.shared.b32 %ra{}, [%rd13+256];", a_reg + 1);
        let _ = writeln!(out, "    add.u32 %r32, %r31, %r29;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r32;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd11, %rd13;");
        let _ = writeln!(out, "    ld.shared.b32 %ra{}, [%rd13];", a_reg + 2);
        let _ = writeln!(out, "    ld.shared.b32 %ra{}, [%rd13+256];", a_reg + 3);
    }

    // Load B fragments (4 x 8 cols) with XOR swizzle matching `(col & 1) << 4`
    for ni in 0_u32..4 {
        let base_c = ni * 8;
        let b_reg = ni * 2;
        let _ = writeln!(out, "    add.u32 %r27, %r10, %r11;");
        if base_c > 0 {
            let _ = writeln!(out, "    add.u32 %r27, %r27, {base_c};");
        }
        let _ = writeln!(out, "    and.b32 %r28, %r27, 1;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    xor.b32 %r29, %r28, 16;");
        let _ = writeln!(out, "    shl.b32 %r30, %r27, 5;");
        let _ = writeln!(out, "    add.u32 %r31, %r30, %r13;");
        let _ = writeln!(out, "    add.u32 %r32, %r31, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r32;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd12, %rd13;");
        let _ = writeln!(out, "    ld.shared.b32 %rb{}, [%rd13];", b_reg);
        let _ = writeln!(out, "    add.u32 %r32, %r31, %r29;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r32;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd12, %rd13;");
        let _ = writeln!(out, "    ld.shared.b32 %rb{}, [%rd13];", b_reg + 1);
    }

    // 2 x 4 = 8 real FP8 Tensor Core `mma.sync.aligned.m16n8k32` into `%tb0..31`!
    for mi in 0_u32..2 {
        for ni in 0_u32..4 {
            let c = (mi * 4 + ni) * 4;
            let a = mi * 4;
            let b = ni * 2;
            let _ = writeln!(
                out,
                "    {mma_op} {{%tb{}, %tb{}, %tb{}, %tb{}}}, {{%ra{}, %ra{}, %ra{}, %ra{}}}, {{%rb{}, %rb{}}}, {{%tb{}, %tb{}, %tb{}, %tb{}}};",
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

    // Check if end of 128-element K-block (`(cur_step & 3) == 3 || cur_step + 1 == n_ksteps`)
    let _ = writeln!(out, "    and.b32 %r27, %r22, 3;");
    let _ = writeln!(out, "    add.u32 %r28, %r22, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r27, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r28, %r20;");
    let _ = writeln!(out, "    or.pred %p1, %p1, %p2;");
    let _ = writeln!(out, "    @!%p1 bra L_{pfx}_SKIP_PROMO;");

    // ---- INNER K=128 FP32 BLOCK-SCALE PROMOTION ----
    // Threads 0..63 load smem_sa[tid] = s_a[m0+tid, kb]; threads 64..127 load smem_sb[tid-64] = s_b[row(n0+tid-64), kb]
    let _ = writeln!(out, "    shr.u32 %r29, %r22, 2;"); // kb = cur_step >> 2
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r6, 64;");
    let _ = writeln!(out, "    @!%p2 bra L_{pfx}_LDSB;");
    let _ = writeln!(out, "    add.u32 %r30, %r4, %r6;");
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r30, %r0;");
    let _ = writeln!(out, "    @!%p3 bra L_{pfx}_STSA;");
    let _ = writeln!(out, "    mad.lo.u32 %r31, %r30, %r21, %r29;");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r31, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd13;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd13];");
    let _ = writeln!(out, "L_{pfx}_STSA:");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd8, %rd14;");
    let _ = writeln!(out, "    st.shared.f32 [%rd14], %f0;");
    let _ = writeln!(out, "    bra L_{pfx}_SBAR;");

    let _ = writeln!(out, "L_{pfx}_LDSB:");
    let _ = writeln!(out, "    sub.u32 %r30, %r6, 64;");
    let _ = writeln!(out, "    add.u32 %r31, %r5, %r30;"); // gn = n0 + (tid - 64)
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r31, %r2;");
    let _ = writeln!(out, "    @!%p3 bra L_{pfx}_STSB;");
    let _ = writeln!(out, "    setp.eq.u32 %p4, %r3, 0;"); // b_scale_mode == 0 -> 128x128
    let _ = writeln!(out, "    @%p4 shr.u32 %r31, %r31, 7;");
    let _ = writeln!(out, "    mad.lo.u32 %r32, %r31, %r21, %r29;");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r32, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd3, %rd13;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd13];");
    let _ = writeln!(out, "L_{pfx}_STSB:");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r30, 4;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd9, %rd14;");
    let _ = writeln!(out, "    st.shared.f32 [%rd14], %f0;");

    let _ = writeln!(out, "L_{pfx}_SBAR:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Load the 4 A-row scales and 8 B-col scales for this thread's 32 accumulators
    let _ = writeln!(out, "    add.u32 %r30, %r9, %r11;"); // wm + groupID
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r30, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd8, %rd13;");
    let _ = writeln!(out, "    ld.shared.f32 %fsa0, [%rd13];");
    let _ = writeln!(out, "    ld.shared.f32 %fsa1, [%rd13+32];"); // +8 rows
    let _ = writeln!(out, "    ld.shared.f32 %fsa2, [%rd13+64];"); // +16 rows
    let _ = writeln!(out, "    ld.shared.f32 %fsa3, [%rd13+96];"); // +24 rows

    let _ = writeln!(out, "    shl.b32 %r31, %r12, 1;"); // tid_in_group * 2
    let _ = writeln!(out, "    add.u32 %r31, %r10, %r31;"); // wn + tid_in_group * 2
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r31, 4;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd9, %rd14;");
    for ni in 0_u32..4 {
        let off = ni * 32; // +8 cols * 4B
        let _ = writeln!(out, "    ld.shared.f32 %fsb{}, [%rd14+{}];", ni * 2, off);
        let _ = writeln!(
            out,
            "    ld.shared.f32 %fsb{}, [%rd14+{}];",
            ni * 2 + 1,
            off + 4
        );
    }

    // Promote %tb0..31 -> %fc0..31 and reset %tb0..31 to 0.0
    for mi in 0_u32..2 {
        for ni in 0_u32..4 {
            let c = (mi * 4 + ni) * 4;
            let sa0 = mi * 2;
            let sa1 = mi * 2 + 1;
            let sb0 = ni * 2;
            let sb1 = ni * 2 + 1;
            let pairs = [
                (0_u32, sa0, sb0),
                (1, sa0, sb1),
                (2, sa1, sb0),
                (3, sa1, sb1),
            ];
            for (sub, sa, sb) in pairs {
                let idx = c + sub;
                let _ = writeln!(out, "    mul.f32 %f0, %fsa{sa}, %fsb{sb};");
                let _ = writeln!(out, "    fma.rn.f32 %fc{idx}, %tb{idx}, %f0, %fc{idx};");
                let _ = writeln!(out, "    mov.f32 %tb{idx}, {zero};");
            }
        }
    }

    let _ = writeln!(out, "L_{pfx}_SKIP_PROMO:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r22, %r22, 1;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r23, 3;");
    let _ = writeln!(out, "    @%p0 mov.u32 %r23, 0;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r22, %r20;");
    let _ = writeln!(out, "    @%p0 bra L_{pfx}_LOOP;");

    // ---- STORE + OPTIONAL FUSED AMAX EPILOGUE ----
    let _ = writeln!(out, "L_{pfx}_EPILOGUE:");
    let _ = writeln!(out, "    mov.f32 %f2, {zero};");
    let _ = writeln!(out, "    shl.b32 %r31, %r12, 1;");
    for mi in 0_u32..2 {
        for ni in 0_u32..4 {
            let c = (mi * 4 + ni) * 4;
            let r_off = mi * 16;
            let c_off = ni * 8;
            for (sub, (dr, dc)) in [(0_u32, 0_u32), (0, 1), (8, 0), (8, 1)].iter().enumerate() {
                let fc = format!("%fc{}", c + sub as u32);
                let _ = writeln!(out, "    add.u32 %r27, %r4, %r9;");
                let _ = writeln!(out, "    add.u32 %r27, %r27, %r11;");
                if r_off + dr > 0 {
                    let _ = writeln!(out, "    add.u32 %r27, %r27, {};", r_off + dr);
                }
                let _ = writeln!(out, "    add.u32 %r28, %r5, %r10;");
                let _ = writeln!(out, "    add.u32 %r28, %r28, %r31;");
                if c_off + dc > 0 {
                    let _ = writeln!(out, "    add.u32 %r28, %r28, {};", c_off + dc);
                }
                let _ = writeln!(out, "    setp.lt.u32 %p1, %r27, %r0;");
                let _ = writeln!(out, "    setp.lt.u32 %p2, %r28, %r2;");
                let _ = writeln!(out, "    and.pred %p1, %p1, %p2;");
                let _ = writeln!(out, "    @!%p1 bra L_{pfx}_SK_{c}_{sub};");
                let _ = writeln!(out, "    abs.f32 %f3, {fc};");
                let _ = writeln!(out, "    max.f32 %f2, %f2, %f3;");
                let _ = writeln!(out, "    mad.lo.u32 %r29, %r27, %r2, %r28;");
                let _ = writeln!(out, "    mul.wide.u32 %rd13, %r29, 4;");
                let _ = writeln!(out, "    add.u64 %rd13, %rd4, %rd13;");
                let _ = writeln!(out, "    st.global.f32 [%rd13], {fc};");
                let _ = writeln!(out, "L_{pfx}_SK_{c}_{sub}:");
            }
        }
    }

    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f3, %f2, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %f2, %f2, %f3;");
    }
    let _ = writeln!(out, "    mov.u64 %rd14, smem_m;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r8, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_{pfx}_MB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd14, %rd15;");
    let _ = writeln!(out, "    st.shared.f32 [%rd15], %f2;");
    let _ = writeln!(out, "L_{pfx}_MB:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r6, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd5, 0;");
    let _ = writeln!(out, "    and.pred %p1, %p1, %p2;");
    let _ = writeln!(out, "    @!%p1 bra L_{pfx}_EXIT;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd14];");
    for w in 1_u32..4 {
        let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd14+{}];", w * 4);
        let _ = writeln!(out, "    max.f32 %f2, %f2, %f3;");
    }
    let _ = writeln!(out, "    mov.b32 %r32, %f2;");
    let _ = writeln!(out, "    atom.global.max.u32 %r33, [%rd5], %r32;");
    let _ = writeln!(out, "L_{pfx}_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Exact Bit-Accurate Emulation Path (`sm_75`/`sm_80`) for Block-Scaled FP8 GEMM.
///
/// Identical ABI and math to `emit_fp8_blockscaled_gemm_mma`: decodes FP8 bytes into SRAM-cached
/// FP32 `64x32` tiles and performs inner `K=128` block-scale promotion (`4x4` per thread, 256 threads/CTA).
/// `Grid = (ceil(N/64), ceil(M/64), 1)`, `Block = (256, 1, 1)` (16.6 KiB SRAM, 0 spills).
fn emit_fp8_blockscaled_gemm_emul(target: PtxTarget, a_is_e5m2: bool, out: &mut String) {
    let (name, pfx) = if a_is_e5m2 {
        ("strata_rt_fp8_blockscaled_gemm_e5m2_e4m3", "BE52")
    } else {
        ("strata_rt_fp8_blockscaled_gemm_e4m3", "BE43")
    };
    let zero = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        "// Strata M45 Exact Block-Scaled FP8 Emulation GEMM ({name}, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry {name}(");
    let _ = writeln!(out, "    .param .u64 p_a_u8,");
    let _ = writeln!(out, "    .param .u64 p_b_u8,");
    let _ = writeln!(out, "    .param .u64 p_sa_f32,");
    let _ = writeln!(out, "    .param .u64 p_sb_f32,");
    let _ = writeln!(out, "    .param .u64 p_c_f32,");
    let _ = writeln!(out, "    .param .u64 p_amax_out,");
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_b_scale_mode");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<14>;");
    let _ = writeln!(out, "    .reg .f32 %fc<16>;");
    let _ = writeln!(out, "    .reg .f32 %tb<16>;");
    let _ = writeln!(out, "    .reg .f32 %fa<4>;");
    let _ = writeln!(out, "    .reg .f32 %fb<4>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_af[8192];"); // 64 x 32 f32
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_bf[8192];"); // 64 x 32 f32
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_sa[256];");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_sb[256];");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_m[32];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_sa_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_sb_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_c_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_amax_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_b_scale_mode];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r4, %r4, 6;"); // m0
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 6;"); // n0
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;"); // 0..255
    let _ = writeln!(out, "    shr.u32 %r7, %r6, 4;"); // ty 0..15 -> row_base = ty * 4
    let _ = writeln!(out, "    shl.b32 %r7, %r7, 2;");
    let _ = writeln!(out, "    and.b32 %r8, %r6, 15;"); // tx 0..15 -> col_base = tx * 4
    let _ = writeln!(out, "    shl.b32 %r8, %r8, 2;");

    let _ = writeln!(out, "    mov.u64 %rd6, smem_af;");
    let _ = writeln!(out, "    mov.u64 %rd7, smem_bf;");
    let _ = writeln!(out, "    mov.u64 %rd8, smem_sa;");
    let _ = writeln!(out, "    mov.u64 %rd9, smem_sb;");

    for i in 0_u32..16 {
        let _ = writeln!(out, "    mov.f32 %fc{i}, {zero};");
        let _ = writeln!(out, "    mov.f32 %tb{i}, {zero};");
    }

    let _ = writeln!(out, "    add.u32 %r9, %r1, 31;");
    let _ = writeln!(out, "    shr.u32 %r9, %r9, 5;"); // n_ksteps
    let _ = writeln!(out, "    add.u32 %r10, %r1, 127;");
    let _ = writeln!(out, "    shr.u32 %r10, %r10, 7;"); // kb_cnt
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r9, 0;");
    let _ = writeln!(out, "    @%p0 bra L_{pfx}_EPILOGUE;");

    // Cooperative decode geometry: 256 threads load 64x32 = 2048 elems (8 elems/thread: row = tid/32 + s*8, col = tid%32)
    let _ = writeln!(out, "    shr.u32 %r11, %r6, 5;"); // warp 0..7
    let _ = writeln!(out, "    and.b32 %r12, %r6, 31;"); // lane 0..31 (col in 0..31)

    let _ = writeln!(out, "    mov.u32 %r13, 0;"); // cur_step = 0
    let _ = writeln!(out, "L_{pfx}_KLOOP:");
    let _ = writeln!(out, "    shl.b32 %r14, %r13, 5;"); // k0 = cur_step * 32
    let _ = writeln!(out, "    add.u32 %r15, %r14, %r12;"); // gk = k0 + lane
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r15, %r1;");

    // Decode 8 rows of A and 8 rows of B per thread into smem_af / smem_bf
    let _ = writeln!(out, "    mov.u32 %r16, 0;");
    let _ = writeln!(out, "L_{pfx}_LD:");
    let _ = writeln!(out, "    shl.b32 %r17, %r16, 3;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r11;"); // lr 0..63
    let _ = writeln!(out, "    shl.b32 %r18, %r17, 5;");
    let _ = writeln!(out, "    add.u32 %r18, %r18, %r12;"); // smem elem idx
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r18, 4;");

    // A[m0 + lr, gk] -> smem_af
    let _ = writeln!(out, "    add.u32 %r19, %r4, %r17;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r19, %r0;");
    let _ = writeln!(out, "    and.pred %p2, %p2, %p1;");
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    @!%p2 bra L_{pfx}_STA;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r19, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r15;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd0, %rd11;");
    let _ = writeln!(out, "    ld.global.u8 %r20, [%rd11];");
    if a_is_e5m2 {
        emit_e5m2_u32_to_f32("%r20", "%f0", "%r21", "%rh0", "%rh1", out);
    } else {
        emit_e4m3_u32_to_f32(
            "%r20",
            "%f0",
            ["%r21", "%r22", "%r23", "%r24"],
            "%p3",
            &format!("L_{pfx}_DA"),
            out,
        );
    }
    let _ = writeln!(out, "L_{pfx}_STA:");
    let _ = writeln!(out, "    add.u64 %rd12, %rd6, %rd10;");
    let _ = writeln!(out, "    st.shared.f32 [%rd12], %f0;");

    // B[n0 + lr, gk] -> smem_bf (always E4M3FN)
    let _ = writeln!(out, "    add.u32 %r19, %r5, %r17;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r19, %r2;");
    let _ = writeln!(out, "    and.pred %p2, %p2, %p1;");
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    @!%p2 bra L_{pfx}_STB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r19, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r15;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd1, %rd11;");
    let _ = writeln!(out, "    ld.global.u8 %r20, [%rd11];");
    emit_e4m3_u32_to_f32(
        "%r20",
        "%f0",
        ["%r21", "%r22", "%r23", "%r24"],
        "%p3",
        &format!("L_{pfx}_DB"),
        out,
    );
    let _ = writeln!(out, "L_{pfx}_STB:");
    let _ = writeln!(out, "    add.u64 %rd12, %rd7, %rd10;");
    let _ = writeln!(out, "    st.shared.f32 [%rd12], %f0;");

    let _ = writeln!(out, "    add.u32 %r16, %r16, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r16, 8;");
    let _ = writeln!(out, "    @%p2 bra L_{pfx}_LD;");
    let _ = writeln!(out, "    bar.sync 0;");

    // 4x4 outer product over kk = 0..31 into %tb0..15
    let _ = writeln!(out, "    shl.b32 %r17, %r7, 5;"); // row_base * 32
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd6, %rd10;"); // &smem_af[row_base][0]
    let _ = writeln!(out, "    shl.b32 %r18, %r8, 5;"); // col_base * 32
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r18, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd7, %rd11;"); // &smem_bf[col_base][0]

    let _ = writeln!(out, "    mov.u32 %r16, 0;"); // kk = 0..31
    let _ = writeln!(out, "L_{pfx}_DOT:");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r16, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd10, %rd12;");
    for i in 0_u32..4 {
        let _ = writeln!(out, "    ld.shared.f32 %fa{i}, [%rd13+{}];", i * 128);
    }
    let _ = writeln!(out, "    add.u64 %rd13, %rd11, %rd12;");
    for j in 0_u32..4 {
        let _ = writeln!(out, "    ld.shared.f32 %fb{j}, [%rd13+{}];", j * 128);
    }
    for i in 0_u32..4 {
        for j in 0_u32..4 {
            let idx = i * 4 + j;
            let _ = writeln!(out, "    fma.rn.f32 %tb{idx}, %fa{i}, %fb{j}, %tb{idx};");
        }
    }
    let _ = writeln!(out, "    add.u32 %r16, %r16, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r16, 32;");
    let _ = writeln!(out, "    @%p2 bra L_{pfx}_DOT;");

    // Check end of K=128 block
    let _ = writeln!(out, "    and.b32 %r17, %r13, 3;");
    let _ = writeln!(out, "    add.u32 %r18, %r13, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r17, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r18, %r9;");
    let _ = writeln!(out, "    or.pred %p1, %p1, %p2;");
    let _ = writeln!(out, "    @!%p1 bra L_{pfx}_SKIP_PROMO;");

    // Stage block scales smem_sa[0..63] and smem_sb[0..63]
    let _ = writeln!(out, "    shr.u32 %r19, %r13, 2;"); // kb
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r6, 64;");
    let _ = writeln!(out, "    @!%p2 bra L_{pfx}_CSB;");
    let _ = writeln!(out, "    add.u32 %r20, %r4, %r6;");
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r20, %r0;");
    let _ = writeln!(out, "    @!%p3 bra L_{pfx}_STSA;");
    let _ = writeln!(out, "    mad.lo.u32 %r21, %r20, %r10, %r19;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r21, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd2, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd12];");
    let _ = writeln!(out, "L_{pfx}_STSA:");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd8, %rd13;");
    let _ = writeln!(out, "    st.shared.f32 [%rd13], %f0;");
    let _ = writeln!(out, "    bra L_{pfx}_SBAR;");

    let _ = writeln!(out, "L_{pfx}_CSB:");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r6, 128;");
    let _ = writeln!(out, "    @!%p2 bra L_{pfx}_SBAR;");
    let _ = writeln!(out, "    sub.u32 %r20, %r6, 64;");
    let _ = writeln!(out, "    add.u32 %r21, %r5, %r20;");
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r21, %r2;");
    let _ = writeln!(out, "    @!%p3 bra L_{pfx}_STSB;");
    let _ = writeln!(out, "    setp.eq.u32 %p4, %r3, 0;");
    let _ = writeln!(out, "    @%p4 shr.u32 %r21, %r21, 7;");
    let _ = writeln!(out, "    mad.lo.u32 %r22, %r21, %r10, %r19;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r22, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd3, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd12];");
    let _ = writeln!(out, "L_{pfx}_STSB:");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd9, %rd13;");
    let _ = writeln!(out, "    st.shared.f32 [%rd13], %f0;");

    let _ = writeln!(out, "L_{pfx}_SBAR:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd8, %rd12;");
    for i in 0_u32..4 {
        let _ = writeln!(out, "    ld.shared.f32 %fa{i}, [%rd12+{}];", i * 4);
    }
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd9, %rd13;");
    for j in 0_u32..4 {
        let _ = writeln!(out, "    ld.shared.f32 %fb{j}, [%rd13+{}];", j * 4);
    }
    for i in 0_u32..4 {
        for j in 0_u32..4 {
            let idx = i * 4 + j;
            let _ = writeln!(out, "    mul.f32 %f0, %fa{i}, %fb{j};");
            let _ = writeln!(out, "    fma.rn.f32 %fc{idx}, %tb{idx}, %f0, %fc{idx};");
            let _ = writeln!(out, "    mov.f32 %tb{idx}, {zero};");
        }
    }

    let _ = writeln!(out, "L_{pfx}_SKIP_PROMO:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r13, %r9;");
    let _ = writeln!(out, "    @%p0 bra L_{pfx}_KLOOP;");

    // ---- STORE + FUSED AMAX EPILOGUE ----
    let _ = writeln!(out, "L_{pfx}_EPILOGUE:");
    let _ = writeln!(out, "    mov.f32 %f2, {zero};");
    for i in 0_u32..4 {
        for j in 0_u32..4 {
            let idx = i * 4 + j;
            let _ = writeln!(out, "    add.u32 %r19, %r4, %r7;");
            if i > 0 {
                let _ = writeln!(out, "    add.u32 %r19, %r19, {i};");
            }
            let _ = writeln!(out, "    add.u32 %r20, %r5, %r8;");
            if j > 0 {
                let _ = writeln!(out, "    add.u32 %r20, %r20, {j};");
            }
            let _ = writeln!(out, "    setp.lt.u32 %p1, %r19, %r0;");
            let _ = writeln!(out, "    setp.lt.u32 %p2, %r20, %r2;");
            let _ = writeln!(out, "    and.pred %p1, %p1, %p2;");
            let _ = writeln!(out, "    @!%p1 bra L_{pfx}_SK_{idx};");
            let _ = writeln!(out, "    abs.f32 %f3, %fc{idx};");
            let _ = writeln!(out, "    max.f32 %f2, %f2, %f3;");
            let _ = writeln!(out, "    mad.lo.u32 %r21, %r19, %r2, %r20;");
            let _ = writeln!(out, "    mul.wide.u32 %rd12, %r21, 4;");
            let _ = writeln!(out, "    add.u64 %rd12, %rd4, %rd12;");
            let _ = writeln!(out, "    st.global.f32 [%rd12], %fc{idx};");
            let _ = writeln!(out, "L_{pfx}_SK_{idx}:");
        }
    }

    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f3, %f2, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %f2, %f2, %f3;");
    }
    let _ = writeln!(out, "    mov.u64 %rd12, smem_m;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r12, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_{pfx}_MB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd12, %rd13;");
    let _ = writeln!(out, "    st.shared.f32 [%rd13], %f2;");
    let _ = writeln!(out, "L_{pfx}_MB:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r6, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd5, 0;");
    let _ = writeln!(out, "    and.pred %p1, %p1, %p2;");
    let _ = writeln!(out, "    @!%p1 bra L_{pfx}_EXIT;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd12];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd12+{}];", w * 4);
        let _ = writeln!(out, "    max.f32 %f2, %f2, %f3;");
    }
    let _ = writeln!(out, "    mov.b32 %r25, %f2;");
    let _ = writeln!(out, "    atom.global.max.u32 %r26, [%rd5], %r25;");
    let _ = writeln!(out, "L_{pfx}_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_blockscaled_ptx_verifies_across_all_six_architectures() {
        for target in [
            PtxTarget::Sm75,
            PtxTarget::Sm80,
            PtxTarget::Sm89,
            PtxTarget::Sm90,
            PtxTarget::Sm90a,
            PtxTarget::Sm100a,
        ] {
            let ptx = emit_fp8_blockscaled_only_ptx(target).expect("verify");
            assert!(ptx.contains(".entry strata_rt_fp8_quant_1x128_e4m3"));
            assert!(ptx.contains(".entry strata_rt_fp8_quant_1x128_e5m2"));
            assert!(ptx.contains(".entry strata_rt_fp8_quant_128x128_e4m3"));
            assert!(ptx.contains(".entry strata_rt_fp8_blockscaled_gemm_e4m3"));
            assert!(ptx.contains(".entry strata_rt_fp8_blockscaled_gemm_e5m2_e4m3"));
            if target.supports_fp8_mma() {
                assert!(ptx.contains("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"));
                assert!(ptx.contains("mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32"));
                assert!(ptx.contains("cp.async.cg.shared.global"));
            } else {
                assert!(!ptx.contains("cp.async."));
            }
        }
    }
}
