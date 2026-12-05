//! Milestone 32 — Live Silicon Micro-Probe PTX Kernels (`strata-hw-probe`).
//!
//! Four zero-spill, cross-target (`sm_75`/`sm_80`/`sm_90`) micro-benchmark PTX kernels designed
//! to complete in < 50 ms total and measure actual physical GPU ceilings:
//! 1. `strata_probe_hbm_bw`: vectorized 128-bit (`v4.f32`) HBM streaming copy (>> L2 cache).
//! 2. `strata_probe_l2_bw`: vectorized 128-bit L2-resident read loop (`< L2/2`).
//! 3. `strata_probe_fp32_fma`: 8-accumulator independent `fma.rn.f32` peak throughput probe.
//! 4. `strata_probe_tc_mma`: 4-accumulator independent Tensor Core `mma.sync` peak TFLOP/s probe.

use std::fmt::Write;

use crate::emit_flash_attn_tc::emit_mma_k16;
use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all 4 live silicon micro-probe kernels.
pub fn emit_hw_probe_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_probe_hbm_bw(&mut out);
    out.push('\n');
    emit_probe_l2_bw(&mut out);
    out.push('\n');
    emit_probe_fp32_fma(&mut out);
    out.push('\n');
    emit_probe_tc_mma(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Probe 1: Vectorized `v4.f32` (16-byte) streaming copy `dst[i] = src[i]` measuring sustained HBM GB/s.
/// Grid: `(ceil(n_vec4 / 256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_probe_hbm_bw(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_probe_hbm_bw(");
    let _ = writeln!(out, "    .param .u64 p_src,");
    let _ = writeln!(out, "    .param .u64 p_dst,");
    let _ = writeln!(out, "    .param .u32 p_n_vec4");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_src];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_dst];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_vec4];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;");
    let _ = writeln!(out, "    mov.u32 %r5, %nctaid.x;");
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r5, %r2;");
    let _ = writeln!(out, "L_HBM_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_HBM_DONE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r4, 16;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd2;");
    let _ = writeln!(
        out,
        "    ld.global.cs.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd3];"
    );
    let _ = writeln!(
        out,
        "    st.global.cs.v4.f32 [%rd4], {{%f0, %f1, %f2, %f3}};"
    );
    let _ = writeln!(out, "    add.u32 %r4, %r4, %r5;");
    let _ = writeln!(out, "    bra L_HBM_LOOP;");
    let _ = writeln!(out, "L_HBM_DONE:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Probe 2: L2-resident read-bandwidth probe: every thread executes `iters` passes of 4x unrolled
/// `ld.global.ca.v4.f32` (`64` bytes/iter) wrapped within power-of-two `mask_vec4` inside L2!
/// Grid: `(sm_count * 4, 1, 1)`, Block: `(256, 1, 1)`.
fn emit_probe_l2_bw(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_probe_l2_bw(");
    let _ = writeln!(out, "    .param .u64 p_buf,");
    let _ = writeln!(out, "    .param .u64 p_sink,");
    let _ = writeln!(out, "    .param .u32 p_mask_vec4,");
    let _ = writeln!(out, "    .param .u32 p_iters");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<18>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_buf];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_sink];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_mask_vec4];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_iters];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;");
    let _ = writeln!(out, "    mov.f32 %f16, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r6, 0;");
    let _ = writeln!(out, "L_L2_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_L2_DONE;");
    for u in 0_u32..4 {
        let fbase = u * 4;
        let _ = writeln!(out, "    add.u32 %r7, %r5, {};", u * 257);
        let _ = writeln!(out, "    and.b32 %r7, %r7, %r0;");
        let _ = writeln!(out, "    mul.wide.u32 %rd2, %r7, 16;");
        let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
        let _ = writeln!(
            out,
            "    ld.global.ca.v4.f32 {{%f{fbase}, %f{}, %f{}, %f{}}}, [%rd3];",
            fbase + 1,
            fbase + 2,
            fbase + 3
        );
    }
    for u in 0_u32..4 {
        let fbase = u * 4;
        let _ = writeln!(out, "    add.f32 %f16, %f16, %f{fbase};");
        let _ = writeln!(out, "    add.f32 %f16, %f16, %f{};", fbase + 1);
        let _ = writeln!(out, "    add.f32 %f16, %f16, %f{};", fbase + 2);
        let _ = writeln!(out, "    add.f32 %f16, %f16, %f{};", fbase + 3);
    }
    let _ = writeln!(out, "    add.u32 %r5, %r5, 1031;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 1;");
    let _ = writeln!(out, "    bra L_L2_LOOP;");
    let _ = writeln!(out, "L_L2_DONE:");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r4, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_L2_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd5], %f16;");
    let _ = writeln!(out, "L_L2_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Probe 3: Sustained FP32 FMA peak probe: 8 independent FMA chains × 8 unrolls = 64 FMAs (128 FLOPs)
/// per loop iteration per thread. Grid: `(sm_count * 4, 1, 1)`, Block: `(256, 1, 1)`.
fn emit_probe_fp32_fma(out: &mut String) {
    let a_hex = ptx_f32_hex(0.999_999);
    let b_hex = ptx_f32_hex(0.000_001);
    let _ = writeln!(out, ".visible .entry strata_probe_fp32_fma(");
    let _ = writeln!(out, "    .param .u64 p_sink,");
    let _ = writeln!(out, "    .param .u32 p_iters");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<5>;");
    let _ = writeln!(out, "    .reg .u64 %rd<3>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_sink];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_iters];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f8, %r2;");
    let _ = writeln!(out, "    mul.f32 %f8, %f8, {b_hex};");
    let _ = writeln!(out, "    mov.f32 %f9, {a_hex};");
    for i in 0_u32..8 {
        let _ = writeln!(out, "    mov.f32 %f{i}, %f8;");
    }
    let _ = writeln!(out, "    mov.u32 %r3, 0;");
    let _ = writeln!(out, "L_FMA_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_FMA_DONE;");
    for _ in 0..8 {
        for i in 0_u32..8 {
            let _ = writeln!(out, "    fma.rn.f32 %f{i}, %f{i}, %f9, %f8;");
        }
    }
    let _ = writeln!(out, "    add.u32 %r3, %r3, 1;");
    let _ = writeln!(out, "    bra L_FMA_LOOP;");
    let _ = writeln!(out, "L_FMA_DONE:");
    for i in 1_u32..8 {
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f{i};");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_FMA_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd1, %r1, 4;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd0, %rd1;");
    let _ = writeln!(out, "    st.global.f32 [%rd2], %f0;");
    let _ = writeln!(out, "L_FMA_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Probe 4: Sustained Tensor Core `mma.sync` peak TFLOP/s probe:
/// 4 independent `m16n8k16` accumulator quads × 4 unrolls = 16 `m16n8k16` MMAs
/// (`16 * 2 * 16 * 8 * 16 = 65,536` FLOPs per warp per iteration!).
/// Grid: `(sm_count * 2, 1, 1)`, Block: `(256, 1, 1)` (8 warps/CTA -> saturates all Tensor Cores!).
fn emit_probe_tc_mma(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_probe_tc_mma(");
    let _ = writeln!(out, "    .param .u64 p_sink,");
    let _ = writeln!(out, "    .param .u32 p_iters");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<5>;");
    let _ = writeln!(out, "    .reg .b32 %rb<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<3>;");
    let _ = writeln!(out, "    .reg .f32 %f<16>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_sink];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_iters];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    // Pack valid small half/bf16 constants (`0x3800_3800` in FP16 = 0.5, `0x3F00_3F00` in BF16 = 0.5)
    let half_pair = if target == PtxTarget::Sm75 {
        "0x38003800"
    } else {
        "0x3F003F00"
    };
    for i in 0_u32..6 {
        let _ = writeln!(out, "    mov.b32 %rb{i}, {half_pair};");
    }
    for i in 0_u32..16 {
        let _ = writeln!(out, "    mov.f32 %f{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.u32 %r3, 0;");
    let _ = writeln!(out, "L_TCMMA_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_TCMMA_DONE;");
    for _ in 0..4 {
        for q in 0_u32..4 {
            let d0 = q * 4;
            emit_mma_k16(
                target,
                &format!("%f{d0}"),
                &format!("%f{}", d0 + 1),
                &format!("%f{}", d0 + 2),
                &format!("%f{}", d0 + 3),
                "%rb0",
                "%rb1",
                "%rb2",
                "%rb3",
                "%rb4",
                "%rb5",
                out,
            );
        }
    }
    let _ = writeln!(out, "    add.u32 %r3, %r3, 1;");
    let _ = writeln!(out, "    bra L_TCMMA_LOOP;");
    let _ = writeln!(out, "L_TCMMA_DONE:");
    for i in 1_u32..16 {
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f{i};");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_TCMMA_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd1, %r1, 4;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd0, %rd1;");
    let _ = writeln!(out, "    st.global.f32 [%rd2], %f0;");
    let _ = writeln!(out, "L_TCMMA_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
