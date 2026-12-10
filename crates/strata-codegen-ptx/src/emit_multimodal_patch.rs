//! Milestone 102 — Unified 4-Modality Zero-Copy GPU Patchifier & AST Graph PTX Kernels.
//!
//! Verified into **0 stack / 0 local-memory spill ELF64 CUBINs** across all 8 SM targets
//! (`sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a, sm_120, sm_120a`).
//!
//! Kernels (all projecting directly into ONE shared latent spine `[Tokens, D]`):
//! 1. `strata_rt_mm_vision_patch_u8_fwd`: Raw VRAM `uint8` RGB `[B, H, W, 3]` -> `[B, Py*Px, D]`
//!    with fused `u8/255 - 0.5` normalization + `P x P` patch projection (0 FP32 image HBM!).
//! 2. `strata_rt_mm_audio_patch_fwd` & `strata_rt_mm_audio_patch_bwd_dx`: Strided 1D temporal
//!    Audio/Mel `[B, C, T]` -> `[B, T/S, D]` projection with exact atomic-free backward `d_audio`.
//! 3. `strata_rt_mm_ast_pool_fwd` & `strata_rt_mm_ast_pool_bwd`: CSR Rust AST/Call-Graph
//!    residual neighborhood message-passing `out[u] = 0.5*x[u] + 0.5*mean_{v in N(u)} x[v]`
//!    and exact transpose-CSR atomic-free backward `d_feat`.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M102 Multimodal Patchifier & AST-Graph kernels.
pub fn emit_multimodal_patch_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_multimodal_patch_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M102 Multimodal Patchifier & AST-Graph kernels into the shared runtime module.
pub(crate) fn emit_multimodal_patch_kernels(target: PtxTarget, out: &mut String) {
    emit_mm_vision_patch_u8_fwd(target, out);
    out.push('\n');
    emit_mm_audio_patch_fwd(target, out);
    out.push('\n');
    emit_mm_audio_patch_bwd_dx(target, out);
    out.push('\n');
    emit_mm_ast_pool_fwd(target, out);
    out.push('\n');
    emit_mm_ast_pool_bwd(target, out);
}

/// Zero-HBM-Intermediate `uint8` 2D Vision Patchifier `[B, H, W, 3]` -> `[B, Py*Px, D]`.
/// Grid: `(B * Py * Px, D.div_ceil(64), 1)`, Block: `(64, 1, 1)`.
fn emit_mm_vision_patch_u8_fwd(target: PtxTarget, out: &mut String) {
    let inv255 = ptx_f32_hex(1.0 / 255.0);
    let neg_half = ptx_f32_hex(-0.5);

    let _ = writeln!(
        out,
        "// Strata M102 Direct uint8 2D Vision Patchify (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_mm_vision_patch_u8_fwd(");
    let _ = writeln!(out, "    .param .u64 p_img_u8,");
    let _ = writeln!(out, "    .param .u64 p_weight,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_batch,");
    let _ = writeln!(out, "    .param .u32 p_height,");
    let _ = writeln!(out, "    .param .u32 p_width,");
    let _ = writeln!(out, "    .param .u32 p_patch,");
    let _ = writeln!(out, "    .param .u32 p_d_out");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<22>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_img_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_weight];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_batch];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_height];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_width];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_patch];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_d_out];");

    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 6;");
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r6;"); // d
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r4;");
    let _ = writeln!(out, "    @%p0 bra L_MVP_EXIT;");

    let _ = writeln!(out, "    div.u32 %r7, %r1, %r3;"); // py_cnt
    let _ = writeln!(out, "    div.u32 %r8, %r2, %r3;"); // px_cnt
    let _ = writeln!(out, "    mul.lo.u32 %r9, %r7, %r8;"); // n_patches
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;"); // bp_idx
    let _ = writeln!(out, "    div.u32 %r11, %r10, %r9;"); // b
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r11, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_MVP_EXIT;");
    let _ = writeln!(out, "    rem.u32 %r12, %r10, %r9;"); // p_idx
    let _ = writeln!(out, "    div.u32 %r13, %r12, %r8;"); // py
    let _ = writeln!(out, "    rem.u32 %r14, %r12, %r8;"); // px
    let _ = writeln!(out, "    mul.lo.u32 %r13, %r13, %r3;"); // y0
    let _ = writeln!(out, "    mul.lo.u32 %r14, %r14, %r3;"); // x0

    // Load bias[d]
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd4;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f0, [%rd5];");

    // Weight row &weight[d, 0], K = P * P * 3
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r3, %r3;");
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r15, 3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r5, %r15;");
    let _ = writeln!(out, "    shl.b64 %rd6, %rd6, 2;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd6;");

    // Base img pointer for batch b: &img_u8[b * H * W * 3]
    let _ = writeln!(out, "    mul.lo.u32 %r16, %r1, %r2;");
    let _ = writeln!(out, "    mul.lo.u32 %r16, %r16, 3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r11, %r16;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd7;");

    let _ = writeln!(out, "    mov.u32 %r17, 0;"); // dy = 0..P
    let _ = writeln!(out, "    mov.u32 %r18, 0;"); // k_idx
    let _ = writeln!(out, "L_MVP_Y:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r17, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_MVP_STORE;");
    let _ = writeln!(out, "    add.u32 %r19, %r13, %r17;"); // y = y0 + dy
    let _ = writeln!(out, "    mov.u32 %r20, 0;"); // dx = 0..P
    let _ = writeln!(out, "L_MVP_X:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r20, %r3;");
    let _ = writeln!(out, "    @%p2 bra L_MVP_NEXT_Y;");
    let _ = writeln!(out, "    add.u32 %r21, %r14, %r20;"); // x = x0 + dx
    let _ = writeln!(out, "    mad.lo.u32 %r21, %r19, %r2, %r21;"); // y * W + x
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r21, 3;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd7, %rd8;");

    // Unrolled RGB channels (0, 1, 2)
    for ch in 0u32..3 {
        let _ = writeln!(out, "    ld.global.ca.u8 %r21, [%rd8 + {ch}];");
        let _ = writeln!(out, "    cvt.rn.f32.u32 %f1, %r21;");
        let _ = writeln!(out, "    fma.rn.f32 %f1, %f1, {inv255}, {neg_half};");
        let _ = writeln!(out, "    mul.wide.u32 %rd9, %r18, 4;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd6, %rd9;");
        let _ = writeln!(out, "    ld.global.ca.f32 %f2, [%rd10];");
        let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, %f2, %f0;");
        let _ = writeln!(out, "    add.u32 %r18, %r18, 1;");
    }

    let _ = writeln!(out, "    add.u32 %r20, %r20, 1;");
    let _ = writeln!(out, "    bra L_MVP_X;");

    let _ = writeln!(out, "L_MVP_NEXT_Y:");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 1;");
    let _ = writeln!(out, "    bra L_MVP_Y;");

    let _ = writeln!(out, "L_MVP_STORE:");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r10, %r4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r5;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd9;");
    let _ = writeln!(out, "    shl.b64 %rd11, %rd11, 2;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd3, %rd11;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f0;");

    let _ = writeln!(out, "L_MVP_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// 1D Strided Audio/Mel Patchifier Forward `[B, C, T]` -> `[B, T/S, D]`.
/// Grid: `(B * (T / S), D.div_ceil(64), 1)`, Block: `(64, 1, 1)`.
fn emit_mm_audio_patch_fwd(target: PtxTarget, out: &mut String) {
    let _ = writeln!(
        out,
        "// Strata M102 1D Audio/Mel Strided Patchify Forward (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_mm_audio_patch_fwd(");
    let _ = writeln!(out, "    .param .u64 p_audio,");
    let _ = writeln!(out, "    .param .u64 p_weight,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_batch,");
    let _ = writeln!(out, "    .param .u32 p_n_ch,");
    let _ = writeln!(out, "    .param .u32 p_t_len,");
    let _ = writeln!(out, "    .param .u32 p_stride,");
    let _ = writeln!(out, "    .param .u32 p_d_out");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<18>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_audio];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_weight];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_batch];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_n_ch];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_t_len];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_stride];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_d_out];");

    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 6;");
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r6;"); // d
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r4;");
    let _ = writeln!(out, "    @%p0 bra L_MAP_EXIT;");

    let _ = writeln!(out, "    div.u32 %r7, %r2, %r3;"); // n_patches = T / S
    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.x;"); // bp_idx
    let _ = writeln!(out, "    div.u32 %r9, %r8, %r7;"); // b
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r9, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_MAP_EXIT;");
    let _ = writeln!(out, "    rem.u32 %r10, %r8, %r7;"); // p
    let _ = writeln!(out, "    mul.lo.u32 %r10, %r10, %r3;"); // t0 = p * S

    // Load bias[d]
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd4;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f0, [%rd5];");

    // &weight[d, 0], K = C * S
    let _ = writeln!(out, "    mul.lo.u32 %r11, %r1, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r5, %r11;");
    let _ = writeln!(out, "    shl.b64 %rd6, %rd6, 2;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd6;");

    // Base audio[b, 0, 0]
    let _ = writeln!(out, "    mul.lo.u32 %r12, %r1, %r2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, %r12;");
    let _ = writeln!(out, "    shl.b64 %rd7, %rd7, 2;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd7;");

    let _ = writeln!(out, "    mov.u32 %r13, 0;"); // c = 0..C
    let _ = writeln!(out, "    mov.u32 %r14, 0;"); // k = c * S + s
    let _ = writeln!(out, "L_MAP_C:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r13, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_MAP_STORE;");
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r13, %r2, %r10;"); // c * T + t0
    let _ = writeln!(out, "    mov.u32 %r16, 0;"); // s = 0..S
    let _ = writeln!(out, "L_MAP_S:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r16, %r3;");
    let _ = writeln!(out, "    @%p2 bra L_MAP_NEXT_C;");
    let _ = writeln!(out, "    add.u32 %r17, %r15, %r16;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd7, %rd8;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f1, [%rd9];");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd6, %rd10;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f2, [%rd10];");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, %f2, %f0;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, 1;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 1;");
    let _ = writeln!(out, "    bra L_MAP_S;");

    let _ = writeln!(out, "L_MAP_NEXT_C:");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 1;");
    let _ = writeln!(out, "    bra L_MAP_C;");

    let _ = writeln!(out, "L_MAP_STORE:");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r8, %r4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd10, %r5;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd10;");
    let _ = writeln!(out, "    shl.b64 %rd11, %rd11, 2;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd3, %rd11;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f0;");

    let _ = writeln!(out, "L_MAP_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// 1D Strided Audio/Mel Patchifier Exact Analytical Input Backward (`d_audio[b, c, t]`, zero atomics).
/// Grid: `((B * C * T).div_ceil(256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_mm_audio_patch_bwd_dx(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        "// Strata M102 1D Audio/Mel Patchify Backward dX (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_mm_audio_patch_bwd_dx(");
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_weight,");
    let _ = writeln!(out, "    .param .u64 p_d_audio,");
    let _ = writeln!(out, "    .param .u32 p_batch,");
    let _ = writeln!(out, "    .param .u32 p_n_ch,");
    let _ = writeln!(out, "    .param .u32 p_t_len,");
    let _ = writeln!(out, "    .param .u32 p_stride,");
    let _ = writeln!(out, "    .param .u32 p_d_out");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<18>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_weight];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_d_audio];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_batch];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_n_ch];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_t_len];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_stride];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_d_out];");

    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r8, %r5, %r6, %r7;"); // idx
    let _ = writeln!(out, "    mul.lo.u32 %r9, %r1, %r2;"); // C * T
    let _ = writeln!(out, "    mul.lo.u32 %r10, %r0, %r9;"); // B * C * T
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r10;");
    let _ = writeln!(out, "    @%p0 bra L_MAB_EXIT;");

    let _ = writeln!(out, "    div.u32 %r11, %r8, %r9;"); // b
    let _ = writeln!(out, "    rem.u32 %r12, %r8, %r9;"); // c * T + t
    let _ = writeln!(out, "    div.u32 %r13, %r12, %r2;"); // c
    let _ = writeln!(out, "    rem.u32 %r14, %r12, %r2;"); // t

    let _ = writeln!(out, "    div.u32 %r15, %r2, %r3;"); // n_patches = T / S
    let _ = writeln!(out, "    div.u32 %r16, %r14, %r3;"); // p = t / S
    let _ = writeln!(out, "    rem.u32 %r17, %r14, %r3;"); // s = t % S
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r16, %r15;");
    let _ = writeln!(out, "    @%p1 bra L_MAB_STORE;");

    // dy row bp = b * n_patches + p; k = c * S + s; K = C * S
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r11, %r15, %r16;"); // bp
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r11, %r4;");
    let _ = writeln!(out, "    shl.b64 %rd3, %rd3, 2;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd3;"); // &dy[bp, 0]

    let _ = writeln!(out, "    mad.lo.u32 %r13, %r13, %r3, %r17;"); // k = c * S + s
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r1, %r3;"); // K = C * S

    let _ = writeln!(out, "    mov.u32 %r16, 0;"); // d = 0..D
    let _ = writeln!(out, "L_MAB_D:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r16, %r4;");
    let _ = writeln!(out, "    @%p2 bra L_MAB_STORE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r16, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd3, %rd4;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f1, [%rd5];"); // dy[bp, d]
    let _ = writeln!(out, "    mad.lo.u32 %r17, %r16, %r15, %r13;"); // d * K + k
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd6;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f2, [%rd7];"); // weight[d, k]
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, %f2, %f0;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 1;");
    let _ = writeln!(out, "    bra L_MAB_D;");

    let _ = writeln!(out, "L_MAB_STORE:");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd2, %rd8;");
    let _ = writeln!(out, "    st.global.f32 [%rd9], %f0;");

    let _ = writeln!(out, "L_MAB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// CSR Rust AST / Call-Graph Residual Mean-Pool Message Passing Forward.
/// `out[u, d] = deg(u)==0 ? feat[u, d] : 0.5 * feat[u, d] + 0.5 / deg(u) * sum_{v in N(u)} feat[v, d]`.
/// Grid: `(n_nodes, d_dim.div_ceil(64), 1)`, Block: `(64, 1, 1)`.
fn emit_mm_ast_pool_fwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let half = ptx_f32_hex(0.5);

    let _ = writeln!(
        out,
        "// Strata M102 CSR AST/Call-Graph Neighborhood Pool Forward (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_mm_ast_pool_fwd(");
    let _ = writeln!(out, "    .param .u64 p_feat,");
    let _ = writeln!(out, "    .param .u64 p_row_off,");
    let _ = writeln!(out, "    .param .u64 p_col_idx,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_n_nodes,");
    let _ = writeln!(out, "    .param .u32 p_d_dim");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<5>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_feat];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_row_off];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_col_idx];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_nodes];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d_dim];");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // u
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_AGF_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r3, %r3, 6;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    add.u32 %r3, %r3, %r4;"); // d
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_AGF_EXIT;");

    // Self feature feat[u, d]
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r1, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd4;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f0, [%rd5];");

    // Edge range [start, end)
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd6;");
    let _ = writeln!(out, "    ld.global.ca.u32 %r6, [%rd6];");
    let _ = writeln!(out, "    ld.global.ca.u32 %r7, [%rd6 + 4];");
    let _ = writeln!(out, "    sub.u32 %r8, %r7, %r6;"); // deg(u)
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r8, 0;");
    let _ = writeln!(out, "    @%p1 bra L_AGF_STORE;");

    let _ = writeln!(out, "    mov.f32 %f1, {zero};");
    let _ = writeln!(out, "L_AGF_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r6, %r7;");
    let _ = writeln!(out, "    @%p2 bra L_AGF_BLEND;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd7;");
    let _ = writeln!(out, "    ld.global.ca.u32 %r9, [%rd7];"); // neighbor v
    let _ = writeln!(out, "    mad.lo.u32 %r9, %r9, %r1, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd0, %rd8;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f2, [%rd8];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 1;");
    let _ = writeln!(out, "    bra L_AGF_LOOP;");

    let _ = writeln!(out, "L_AGF_BLEND:");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f3, %r8;");
    let _ = writeln!(out, "    div.rn.f32 %f1, %f1, %f3;");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "    mul.f32 %f0, %f0, {half};");

    let _ = writeln!(out, "L_AGF_STORE:");
    let _ = writeln!(out, "    add.u64 %rd9, %rd3, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd9], %f0;");

    let _ = writeln!(out, "L_AGF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Exact Atomic-Free Transpose-CSR Backward for AST/Call-Graph Neighborhood Pool.
/// `d_feat[v, d] = (fwd_deg[v]==0 ? 1.0 : 0.5)*dy[v, d] + 0.5 * sum_{u : v in N(u)} (dy[u, d] / fwd_deg[u])`.
/// Grid: `(n_nodes, d_dim.div_ceil(64), 1)`, Block: `(64, 1, 1)`.
fn emit_mm_ast_pool_bwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let half = ptx_f32_hex(0.5);

    let _ = writeln!(
        out,
        "// Strata M102 CSR AST/Call-Graph Atomic-Free Backward (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_mm_ast_pool_bwd(");
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_fwd_row_off,");
    let _ = writeln!(out, "    .param .u64 p_t_row_off,");
    let _ = writeln!(out, "    .param .u64 p_t_col_idx,");
    let _ = writeln!(out, "    .param .u64 p_d_feat,");
    let _ = writeln!(out, "    .param .u32 p_n_nodes,");
    let _ = writeln!(out, "    .param .u32 p_d_dim");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<5>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_fwd_row_off];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_t_row_off];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_t_col_idx];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_d_feat];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_nodes];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d_dim];");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // v
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_AGB_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r3, %r3, 6;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    add.u32 %r3, %r3, %r4;"); // d
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_AGB_EXIT;");

    // Self gradient contribution from dy[v, d]
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r1, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f0, [%rd6];");

    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd1, %rd7;");
    let _ = writeln!(out, "    ld.global.ca.u32 %r6, [%rd8];");
    let _ = writeln!(out, "    ld.global.ca.u32 %r7, [%rd8 + 4];");
    let _ = writeln!(out, "    setp.ne.u32 %p1, %r6, %r7;"); // fwd_deg[v] > 0?
    let _ = writeln!(out, "    @%p1 mul.f32 %f0, %f0, {half};");

    // Incoming transpose-CSR edges u where v in N(u)
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd7;");
    let _ = writeln!(out, "    ld.global.ca.u32 %r6, [%rd8];");
    let _ = writeln!(out, "    ld.global.ca.u32 %r7, [%rd8 + 4];");
    let _ = writeln!(out, "    mov.f32 %f1, {zero};");
    let _ = writeln!(out, "L_AGB_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r6, %r7;");
    let _ = writeln!(out, "    @%p2 bra L_AGB_STORE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd3, %rd9;");
    let _ = writeln!(out, "    ld.global.ca.u32 %r8, [%rd9];"); // source node u
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd10;");
    let _ = writeln!(out, "    ld.global.ca.u32 %r9, [%rd10];");
    let _ = writeln!(out, "    ld.global.ca.u32 %r10, [%rd10 + 4];");
    let _ = writeln!(out, "    sub.u32 %r9, %r10, %r9;"); // fwd_deg[u] (> 0)
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r8, %r1, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd0, %rd11;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f2, [%rd11];"); // dy[u, d]
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f3, %r9;");
    let _ = writeln!(out, "    div.rn.f32 %f2, %f2, %f3;");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 1;");
    let _ = writeln!(out, "    bra L_AGB_LOOP;");

    let _ = writeln!(out, "L_AGB_STORE:");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, {half}, %f0;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd4, %rd5;");
    let _ = writeln!(out, "    st.global.f32 [%rd9], %f0;");

    let _ = writeln!(out, "L_AGB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
