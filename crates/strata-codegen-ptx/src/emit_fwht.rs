//! Milestone 47 — In-Register Orthogonal Fast Walsh-Hadamard Transforms (`Op::Fwht`)
//! and Fused Single-Pass FWHT + `1x128` Block-Scaled FP8 E4M3FN Quantization.
//!
//! All butterfly stages execute strictly inside warp registers via `shfl.sync.bfly.b32`
//! with **ZERO SRAM traffic**, **ZERO HBM intermediates**, and **0 stack / 0 spills**
//! across `sm_75`, `sm_80`, `sm_89`, `sm_90`, `sm_90a`, and `sm_100a`.

use std::fmt::Write;

use crate::emit_fp8::emit_f32_to_e4m3_u32;
use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M47 FWHT kernels.
pub fn emit_fwht_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_fwht_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M47 in-register FWHT kernels into the vision/runtime module.
pub(crate) fn emit_fwht_kernels(target: PtxTarget, out: &mut String) {
    emit_fwht_b32(target, out);
    out.push('\n');
    emit_fwht_b64(target, out);
    out.push('\n');
    emit_fwht_b128(target, out);
    out.push('\n');
    emit_fwht_fp8_quant_b128(target, out);
}

struct H32Regs<'a> {
    lane: &'a str,
    tmp_r: &'a str,
    tmp_f: &'a str,
    tmp_add: &'a str,
    tmp_sub: &'a str,
    pred: &'a str,
}

/// Emit 5 warp-shuffle Sylvester Hadamard stages (`H_32`) on a slice of `.f32` value registers.
///
/// For each bit `mask in [1, 2, 4, 8, 16]`:
/// - `lane & mask == 0`: `v_new = v + peer`
/// - `lane & mask != 0`: `v_new = peer - v`
fn emit_warp_h32_stages(vals: &[&str], regs: H32Regs<'_>, out: &mut String) {
    let H32Regs {
        lane: lane_reg,
        tmp_r,
        tmp_f,
        tmp_add,
        tmp_sub,
        pred,
    } = regs;
    for mask in [1_u32, 2, 4, 8, 16] {
        let _ = writeln!(out, "    and.b32 {tmp_r}, {lane_reg}, {mask};");
        let _ = writeln!(out, "    setp.ne.u32 {pred}, {tmp_r}, 0;");
        for &v in vals {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 {tmp_f}, {v}, {mask}, 31, 0xffffffff;"
            );
            let _ = writeln!(out, "    add.f32 {tmp_add}, {v}, {tmp_f};");
            let _ = writeln!(out, "    sub.f32 {tmp_sub}, {tmp_f}, {v};");
            let _ = writeln!(out, "    selp.f32 {v}, {tmp_sub}, {tmp_add}, {pred};");
        }
    }
}

/// Normalized `H_32 / sqrt(32)` in-register FWHT.
/// Grid: `(ceil(num_blocks / 4), 1, 1)`, Block: `(128, 1, 1)` (4 warps = 4 blocks/CTA).
fn emit_fwht_b32(target: PtxTarget, out: &mut String) {
    let inv_sqrt = ptx_f32_hex(1.0_f32 / 32.0_f32.sqrt());
    let _ = writeln!(
        out,
        "// Strata M47 In-Register Warp-Shuffle FWHT H_32 (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_fwht_b32(");
    let _ = writeln!(out, "    .param .u64 p_in,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_num_blocks");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<5>;");
    let _ = writeln!(out, "    .reg .f32 %f<5>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_num_blocks];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r3, %r2, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r4, %r2, 31;"); // lane 0..31
    let _ = writeln!(out, "    shl.b32 %r5, %r1, 2;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r3;"); // block_idx
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_FW32_EXIT;");

    let _ = writeln!(out, "    shl.b32 %r6, %r5, 5;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, %r4;"); // elem_idx
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd3];");
    emit_warp_h32_stages(
        &["%f0"],
        H32Regs {
            lane: "%r4",
            tmp_r: "%r7",
            tmp_f: "%f1",
            tmp_add: "%f2",
            tmp_sub: "%f3",
            pred: "%p1",
        },
        out,
    );
    let _ = writeln!(out, "    mul.f32 %f0, %f0, {inv_sqrt};");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd2;");
    let _ = writeln!(out, "    st.global.f32 [%rd4], %f0;");
    let _ = writeln!(out, "L_FW32_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Normalized `H_64 / sqrt(64)` in-register FWHT (2 floats/lane `v2.f32`, 0 SRAM).
/// Grid: `(ceil(num_blocks / 4), 1, 1)`, Block: `(128, 1, 1)`.
fn emit_fwht_b64(target: PtxTarget, out: &mut String) {
    let inv_sqrt = ptx_f32_hex(1.0_f32 / 64.0_f32.sqrt());
    let _ = writeln!(
        out,
        "// Strata M47 In-Register Warp-Shuffle FWHT H_64 (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_fwht_b64(");
    let _ = writeln!(out, "    .param .u64 p_in,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_num_blocks");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<9>;");
    let _ = writeln!(out, "    .reg .u64 %rd<5>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_num_blocks];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r3, %r2, 5;");
    let _ = writeln!(out, "    and.b32 %r4, %r2, 31;");
    let _ = writeln!(out, "    shl.b32 %r5, %r1, 2;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_FW64_EXIT;");

    // Lane l owns elements [blk*64 + l*2, blk*64 + l*2 + 1]
    let _ = writeln!(out, "    shl.b32 %r6, %r5, 6;");
    let _ = writeln!(out, "    shl.b32 %r8, %r4, 1;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.v2.f32 {{%f0, %f1}}, [%rd3];");
    // In-register H_2 (stride 1)
    let _ = writeln!(out, "    add.f32 %f2, %f0, %f1;");
    let _ = writeln!(out, "    sub.f32 %f1, %f0, %f1;");
    let _ = writeln!(out, "    mov.f32 %f0, %f2;");
    // Across-warp H_32 (strides 2, 4, 8, 16, 32)
    emit_warp_h32_stages(
        &["%f0", "%f1"],
        H32Regs {
            lane: "%r4",
            tmp_r: "%r7",
            tmp_f: "%f2",
            tmp_add: "%f3",
            tmp_sub: "%f4",
            pred: "%p1",
        },
        out,
    );
    let _ = writeln!(out, "    mul.f32 %f0, %f0, {inv_sqrt};");
    let _ = writeln!(out, "    mul.f32 %f1, %f1, {inv_sqrt};");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd2;");
    let _ = writeln!(out, "    st.global.v2.f32 [%rd4], {{%f0, %f1}};");
    let _ = writeln!(out, "L_FW64_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Normalized `H_128 / sqrt(128)` in-register FWHT (4 floats/lane `v4.f32`, 0 SRAM).
/// Grid: `(ceil(num_blocks / 4), 1, 1)`, Block: `(128, 1, 1)`.
fn emit_fwht_b128(target: PtxTarget, out: &mut String) {
    let inv_sqrt = ptx_f32_hex(1.0_f32 / 128.0_f32.sqrt());
    let _ = writeln!(
        out,
        "// Strata M47 In-Register Warp-Shuffle FWHT H_128 (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_fwht_b128(");
    let _ = writeln!(out, "    .param .u64 p_in,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_num_blocks");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<9>;");
    let _ = writeln!(out, "    .reg .u64 %rd<5>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_num_blocks];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r3, %r2, 5;");
    let _ = writeln!(out, "    and.b32 %r4, %r2, 31;");
    let _ = writeln!(out, "    shl.b32 %r5, %r1, 2;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_FW128_EXIT;");

    // Lane l owns 4 contiguous floats [blk*128 + l*4 .. +3]
    let _ = writeln!(out, "    shl.b32 %r6, %r5, 7;");
    let _ = writeln!(out, "    shl.b32 %r8, %r4, 2;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd3];");
    // In-register H_4 (strides 1 and 2)
    let _ = writeln!(out, "    add.f32 %f4, %f0, %f1;");
    let _ = writeln!(out, "    sub.f32 %f5, %f0, %f1;");
    let _ = writeln!(out, "    add.f32 %f6, %f2, %f3;");
    let _ = writeln!(out, "    sub.f32 %f7, %f2, %f3;");
    let _ = writeln!(out, "    add.f32 %f0, %f4, %f6;");
    let _ = writeln!(out, "    sub.f32 %f2, %f4, %f6;");
    let _ = writeln!(out, "    add.f32 %f1, %f5, %f7;");
    let _ = writeln!(out, "    sub.f32 %f3, %f5, %f7;");
    // Across-warp H_32 (strides 4, 8, 16, 32, 64)
    emit_warp_h32_stages(
        &["%f0", "%f1", "%f2", "%f3"],
        H32Regs {
            lane: "%r4",
            tmp_r: "%r7",
            tmp_f: "%f4",
            tmp_add: "%f5",
            tmp_sub: "%f6",
            pred: "%p1",
        },
        out,
    );
    for k in 0_u32..4 {
        let _ = writeln!(out, "    mul.f32 %f{k}, %f{k}, {inv_sqrt};");
    }
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd2;");
    let _ = writeln!(out, "    st.global.v4.f32 [%rd4], {{%f0, %f1, %f2, %f3}};");
    let _ = writeln!(out, "L_FW128_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused Single-Pass In-Register `H_128` FWHT + `1x128` Block-Scaled FP8 E4M3FN Quantization.
///
/// Computes `y = H_128(x) / sqrt(128)` entirely in registers, finds the warp-wide `amax`,
/// stores `inv_scale = max(amax, 1e-12) / 448.0`, and writes 4 packed E4M3FN bytes per lane
/// via `st.global.u32` — **ZERO intermediate HBM round-trip!**
/// Grid: `(ceil(num_blocks / 4), 1, 1)`, Block: `(128, 1, 1)`.
fn emit_fwht_fp8_quant_b128(target: PtxTarget, out: &mut String) {
    let inv_sqrt = ptx_f32_hex(1.0_f32 / 128.0_f32.sqrt());
    let min_amax = ptx_f32_hex(1e-12_f32);
    let fp8_max = ptx_f32_hex(448.0_f32);
    let inv_fp8_max = ptx_f32_hex(1.0_f32 / 448.0_f32);
    let _ = writeln!(
        out,
        "// Strata M47 Fused Single-Pass In-Register FWHT H_128 + FP8 E4M3FN Quant (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_fwht_fp8_quant_b128(");
    let _ = writeln!(out, "    .param .u64 p_in,");
    let _ = writeln!(out, "    .param .u64 p_out_u8,");
    let _ = writeln!(out, "    .param .u64 p_inv_scales,");
    let _ = writeln!(out, "    .param .u32 p_num_blocks");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<20>;");
    let _ = writeln!(out, "    .reg .u64 %rd<7>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_inv_scales];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_num_blocks];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r3, %r2, 5;");
    let _ = writeln!(out, "    and.b32 %r4, %r2, 31;");
    let _ = writeln!(out, "    shl.b32 %r5, %r1, 2;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_FWQ_EXIT;");

    let _ = writeln!(out, "    shl.b32 %r6, %r5, 7;");
    let _ = writeln!(out, "    shl.b32 %r8, %r4, 2;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd3;");
    let _ = writeln!(out, "    ld.global.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];");

    // In-register H_4
    let _ = writeln!(out, "    add.f32 %f4, %f0, %f1;");
    let _ = writeln!(out, "    sub.f32 %f5, %f0, %f1;");
    let _ = writeln!(out, "    add.f32 %f6, %f2, %f3;");
    let _ = writeln!(out, "    sub.f32 %f7, %f2, %f3;");
    let _ = writeln!(out, "    add.f32 %f0, %f4, %f6;");
    let _ = writeln!(out, "    sub.f32 %f2, %f4, %f6;");
    let _ = writeln!(out, "    add.f32 %f1, %f5, %f7;");
    let _ = writeln!(out, "    sub.f32 %f3, %f5, %f7;");
    // Across-warp H_32
    emit_warp_h32_stages(
        &["%f0", "%f1", "%f2", "%f3"],
        H32Regs {
            lane: "%r4",
            tmp_r: "%r7",
            tmp_f: "%f4",
            tmp_add: "%f5",
            tmp_sub: "%f6",
            pred: "%p1",
        },
        out,
    );
    // Normalize & compute per-lane max-abs
    for k in 0_u32..4 {
        let _ = writeln!(out, "    mul.f32 %f{k}, %f{k}, {inv_sqrt};");
    }
    let _ = writeln!(out, "    abs.f32 %f8, %f0;");
    let _ = writeln!(out, "    abs.f32 %f9, %f1;");
    let _ = writeln!(out, "    max.f32 %f8, %f8, %f9;");
    let _ = writeln!(out, "    abs.f32 %f9, %f2;");
    let _ = writeln!(out, "    max.f32 %f8, %f8, %f9;");
    let _ = writeln!(out, "    abs.f32 %f9, %f3;");
    let _ = writeln!(out, "    max.f32 %f8, %f8, %f9;");
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f9, %f8, {mask}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %f8, %f8, %f9;");
    }
    let _ = writeln!(out, "    max.f32 %f8, %f8, {min_amax};"); // amax_safe
    let _ = writeln!(out, "    mul.f32 %f9, %f8, {inv_fp8_max};"); // inv_scale
    let _ = writeln!(out, "    div.rn.f32 %f10, {fp8_max}, %f8;"); // scale = 448 / amax_safe

    let _ = writeln!(out, "    setp.eq.u32 %p1, %r4, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_FWQ_NOSC;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd5;");
    let _ = writeln!(out, "    st.global.f32 [%rd5], %f9;");
    let _ = writeln!(out, "L_FWQ_NOSC:");

    // Scale and quantize 4 floats to packed u32 (4 E4M3FN bytes)
    let _ = writeln!(out, "    mov.u32 %r18, 0;");
    for k in 0_u32..4 {
        let _ = writeln!(out, "    mul.f32 %f11, %f{k}, %f10;");
        emit_f32_to_e4m3_u32(
            "%f11",
            "%r19",
            ["%r10", "%r11", "%r12", "%r13", "%r14"],
            "%f4",
            ["%p2", "%p3"],
            &format!("L_FWQ_E{k}"),
            out,
        );
        if k > 0 {
            let _ = writeln!(out, "    shl.b32 %r19, %r19, {};", k * 8);
        }
        let _ = writeln!(out, "    or.b32 %r18, %r18, %r19;");
    }
    let _ = writeln!(out, "    cvt.u64.u32 %rd6, %r6;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd6;");
    let _ = writeln!(out, "    st.global.u32 [%rd6], %r18;");
    let _ = writeln!(out, "L_FWQ_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
