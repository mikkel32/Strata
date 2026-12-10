//! Native Consumer Blackwell (`sm_120` / `sm_120a`, PTX 8.7) Code Generator & Cross-Arch NVFP4 STE Kernels.
//!
//! Covers:
//! 1. Native `sm_120` general compute + PDL kernels (RTX 5090 / RTX PRO 6000 / GB202).
//! 2. Native `sm_120a` warp-level block-scaled NVFP4 (`E2M1` + `UE4M3` micro-blocks of 16) Tensor Core
//!    `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`
//!    kernels for forward (`Y = X @ W^T`), backward (`dX = dY @ W`, `dW = dY^T @ X`), and routed-MoE
//!    grouped NVFP4 (`strata_sm120_grouped_nvfp4_moe_fwd` / `bwd`).
//! 3. Cross-architecture (`sm_75`..`sm_120a`) bit-exact NVFP4 (`E2M1` + `UE4M3`) STE quantize/pack/dequantize
//!    PTX kernel (`strata_rt_nvfp4_quant_dequant_f32`) runnable live on every supported NVIDIA GPU.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit verified Blackwell `sm_120` / `sm_120a` PTX 8.7 module.
///
/// - On `PtxTarget::Sm120`: emits native `sm_120` general compute + PDL kernels and cross-arch NVFP4 STE.
/// - On `PtxTarget::Sm120a` (and `Sm100a`): additionally emits native warp-level `m16n8k64` NVFP4 Tensor
///   Core forward, backward (`dX`, `dW`), and grouped-MoE kernels.
pub fn emit_blackwell_sm120_ptx(target: PtxTarget) -> Result<String, PtxError> {
    if !matches!(
        target,
        PtxTarget::Sm120 | PtxTarget::Sm120a | PtxTarget::Sm100a
    ) {
        return Err(PtxError::EmitError(format!(
            "Blackwell sm_120 codegen requires `sm_120`, `sm_120a`, or `sm_100a`, found `{}`",
            target.sm_str()
        )));
    }
    let mut out = crate::emit_header(target);
    emit_sm120_general_kernels(target, &mut out);
    if target.supports_sm120_fp4_mma() {
        out.push('\n');
        emit_sm120_fp4_tc_kernels(&mut out);
    }
    out.push('\n');
    emit_nvfp4_ste_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit standalone verified cross-arch (`sm_75`..`sm_120a`) NVFP4 STE quantize/dequantize PTX.
pub fn emit_nvfp4_ste_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_nvfp4_ste_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

pub(crate) fn emit_sm120_general_kernels(target: PtxTarget, out: &mut String) {
    let _ = writeln!(
        out,
        "// Strata Consumer Blackwell ({}) General Compute + PDL Fused Affine Residual Kernel",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_sm120_pdl_fused_rmsnorm_scale(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_w,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_rows,");
    let _ = writeln!(out, "    .param .u32 p_cols,");
    let _ = writeln!(out, "    .param .f32 p_eps");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<14>;");
    let _ = writeln!(out, "    .shared .align 4 .f32 smem_red[8];");
    if target.supports_pdl() {
        let _ = writeln!(out, "    griddepcontrol.wait;");
    }
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_rows];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_cols];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_eps];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_SM120_RMS_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %ntid.x;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r2, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd3, %rd3, 2;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd3;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd3;");
    let _ = writeln!(out, "    mov.f32 %f1, {};", ptx_f32_hex(0.0));
    let _ = writeln!(out, "    mov.u32 %r5, %r3;");
    let _ = writeln!(out, "L_SM120_RMS_SUM:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r5, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_SM120_RMS_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd4, %rd6;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f2, [%rd7];");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f2, %f2, %f1;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r4;");
    let _ = writeln!(out, "    bra L_SM120_RMS_SUM;");
    let _ = writeln!(out, "L_SM120_RMS_RED:");
    for offset in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f3, %f1, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
    }
    let _ = writeln!(out, "    and.b32 %r6, %r3, 31;");
    let _ = writeln!(out, "    shr.u32 %r7, %r3, 5;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r6, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_SM120_RMS_SKIP_SM;");
    let _ = writeln!(out, "    mov.u64 %rd8, smem_red;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd9;");
    let _ = writeln!(out, "    st.shared.f32 [%rd8], %f1;");
    let _ = writeln!(out, "L_SM120_RMS_SKIP_SM:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    mov.u64 %rd8, smem_red;");
    let _ = writeln!(out, "    mov.f32 %f4, {};", ptx_f32_hex(0.0));
    let _ = writeln!(out, "    shr.u32 %r8, %r4, 5;");
    let _ = writeln!(out, "    mov.u32 %r9, 0;");
    let _ = writeln!(out, "L_SM120_RMS_WLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r9, %r8;");
    let _ = writeln!(out, "    @%p3 bra L_SM120_RMS_SCALE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd8, %rd9;");
    let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd10];");
    let _ = writeln!(out, "    add.f32 %f4, %f4, %f5;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 1;");
    let _ = writeln!(out, "    bra L_SM120_RMS_WLOOP;");
    let _ = writeln!(out, "L_SM120_RMS_SCALE:");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f6, %r1;");
    let _ = writeln!(out, "    div.approx.f32 %f7, %f4, %f6;");
    let _ = writeln!(out, "    add.f32 %f7, %f7, %f0;");
    let _ = writeln!(out, "    rsqrt.approx.f32 %f8, %f7;");
    let _ = writeln!(out, "    mov.u32 %r5, %r3;");
    let _ = writeln!(out, "L_SM120_RMS_WRITE:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r5, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_SM120_RMS_DONE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd4, %rd6;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd6;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd5, %rd6;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f9, [%rd7];");
    let _ = writeln!(out, "    ld.global.ca.f32 %f10, [%rd10];");
    let _ = writeln!(out, "    mul.f32 %f11, %f9, %f8;");
    let _ = writeln!(out, "    mul.f32 %f12, %f11, %f10;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f12;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r4;");
    let _ = writeln!(out, "    bra L_SM120_RMS_WRITE;");
    let _ = writeln!(out, "L_SM120_RMS_DONE:");
    if target.supports_pdl() {
        let _ = writeln!(out, "    griddepcontrol.launch_dependents;");
    }
    let _ = writeln!(out, "L_SM120_RMS_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

pub(crate) fn emit_sm120_fp4_tc_kernels(out: &mut String) {
    emit_sm120_nvfp4_mma_kernel(out, "strata_sm120_nvfp4_gemm_fwd", false);
    out.push('\n');
    emit_sm120_nvfp4_mma_kernel(out, "strata_sm120_nvfp4_gemm_bwd_dx", false);
    out.push('\n');
    emit_sm120_nvfp4_mma_kernel(out, "strata_sm120_nvfp4_gemm_bwd_dw", false);
    out.push('\n');
    emit_sm120_nvfp4_mma_kernel(out, "strata_sm120_grouped_nvfp4_moe_fwd", true);
    out.push('\n');
    emit_sm120_nvfp4_mma_kernel(out, "strata_sm120_grouped_nvfp4_moe_bwd", true);
}

/// Emit a native `sm_120a` warp-level block-scaled NVFP4 (`E2M1` + `UE4M3`, `scale_vec::4X`) Tensor Core
/// kernel (`16x8x64` per warp MMA) for forward, backward (`dX`/`dW`), or routed-MoE grouped GEMM.
///
/// Layout:
/// - `A`: `[M, K/2]` packed `e2m1` nibbles (2 per byte, K multiple of 64).
/// - `SFA`: `[M, K/16]` packed `ue4m3` micro-block scale bytes (4 bytes per K=64 step).
/// - `B`: `[N, K/2]` packed `e2m1` nibbles (column-major operand for `.row.col`).
/// - `SFB`: `[N, K/16]` packed `ue4m3` micro-block scale bytes.
/// - `Out`: `[M, N]` FP32 output scaled by `global_scale`.
///
/// When `grouped_moe` is true, `p_cu_seqlens` provides CSR `[E+1]` token offsets and `ctaid.z` selects expert `e`.
fn emit_sm120_nvfp4_mma_kernel(out: &mut String, name: &str, grouped_moe: bool) {
    let _ = writeln!(
        out,
        "// Native Blackwell sm_120a NVFP4 Tensor Core Kernel: `{name}` (m16n8k64.kind::mxf4nvf4.block_scale.scale_vec::4X.ue4m3)"
    );
    let _ = writeln!(out, ".visible .entry {name}(");
    let _ = writeln!(out, "    .param .u64 p_a,");
    let _ = writeln!(out, "    .param .u64 p_sfa,");
    let _ = writeln!(out, "    .param .u64 p_b,");
    let _ = writeln!(out, "    .param .u64 p_sfb,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    if grouped_moe {
        let _ = writeln!(out, "    .param .u64 p_cu_seqlens,");
    }
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .f32 p_global_scale");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<24>;");
    let _ = writeln!(out, "    .reg .b32 %ra<4>;");
    let _ = writeln!(out, "    .reg .b32 %rb<2>;");
    let _ = writeln!(out, "    .reg .u32 %sfa;");
    let _ = writeln!(out, "    .reg .u32 %sfb;");
    let _ = writeln!(out, "    .reg .u64 %rd<18>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_sfa];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_sfb];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_out];");
    if grouped_moe {
        let _ = writeln!(out, "    ld.param.u64 %rd5, [p_cu_seqlens];");
    }
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_k];");
    let _ = writeln!(out, "    ld.param.f32 %f4, [p_global_scale];");

    // 1 warp (32 threads) computes a 16x8 output tile; CTA can hold 4 warps (128 threads = 64x8 tile).
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    and.b32 %r4, %r3, 31;"); // lane = tid & 31
    let _ = writeln!(out, "    shr.u32 %r5, %r3, 5;"); // warp = tid >> 5
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r7, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r8, %r7, 6;"); // tile_m_base = ctaid.y * 64
    let _ = writeln!(out, "    shl.b32 %r9, %r5, 4;"); // warp_m = warp * 16
    let _ = writeln!(out, "    add.u32 %r8, %r8, %r9;"); // row_base
    let _ = writeln!(out, "    shl.b32 %r10, %r6, 3;"); // col_base = ctaid.x * 8

    if grouped_moe {
        // Expert index = ctaid.z; load CSR [start, end) and offset A/SFA/Out + expert B/SFB slices.
        let _ = writeln!(out, "    mov.u32 %r19, %ctaid.z;");
        let _ = writeln!(out, "    mul.wide.u32 %rd6, %r19, 4;");
        let _ = writeln!(out, "    add.u64 %rd7, %rd5, %rd6;");
        let _ = writeln!(out, "    ld.global.u32 %r20, [%rd7];"); // start_tok
        let _ = writeln!(out, "    ld.global.u32 %r21, [%rd7+4];"); // end_tok
        let _ = writeln!(out, "    sub.u32 %r0, %r21, %r20;"); // active expert M = end - start
        let _ = writeln!(out, "    setp.ge.u32 %p4, %r8, %r0;");
        let _ = writeln!(out, "    @%p4 bra L_{name}_EXIT;");
        // Offset A, SFA, Out by start_tok rows; offset B, SFB by expert_id * N rows.
        let _ = writeln!(out, "    shr.u32 %r22, %r2, 1;"); // k_half
        let _ = writeln!(out, "    mul.wide.u32 %rd8, %r20, %r22;");
        let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd8;");
        let _ = writeln!(out, "    shr.u32 %r23, %r2, 4;"); // k_blocks = k / 16
        let _ = writeln!(out, "    mul.wide.u32 %rd8, %r20, %r23;");
        let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd8;");
        let _ = writeln!(out, "    mul.wide.u32 %rd8, %r20, %r1;");
        let _ = writeln!(out, "    shl.b64 %rd8, %rd8, 2;");
        let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd8;");
        let _ = writeln!(out, "    mul.lo.u32 %r20, %r19, %r1;"); // expert * N
        let _ = writeln!(out, "    mul.wide.u32 %rd8, %r20, %r22;");
        let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd8;");
        let _ = writeln!(out, "    mul.wide.u32 %rd8, %r20, %r23;");
        let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd8;");
    }

    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r0;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r10, %r1;");
    let _ = writeln!(out, "    or.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @%p0 bra L_{name}_EXIT;");

    // Zero 4 FP32 MMA accumulators.
    let zero = ptx_f32_hex(0.0);
    for i in 0..4 {
        let _ = writeln!(out, "    mov.f32 %f{i}, {zero};");
    }

    // Fragment coordinates per lane for m16n8k64:
    // group_id = lane >> 2 (0..7), tid_in_group = lane & 3 (0..3)
    let _ = writeln!(out, "    shr.u32 %r11, %r4, 2;"); // group_id (0..7)
    let _ = writeln!(out, "    and.b32 %r12, %r4, 3;"); // tid_in_group (0..3)
    let _ = writeln!(out, "    shr.u32 %r13, %r2, 1;"); // k_bytes = K / 2
    let _ = writeln!(out, "    shr.u32 %r14, %r2, 4;"); // k_scale_bytes = K / 16
    let _ = writeln!(out, "    mov.u32 %r15, 0;"); // k_step = 0..K by 64

    let _ = writeln!(out, "L_{name}_KLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r15, %r2;");
    let _ = writeln!(out, "    @%p2 bra L_{name}_STORE;");

    // Load A fragment (4 x b32 = 32 e2m1 elements per lane): rows (row_base + group_id) and (+8),
    // k_byte offsets: k_step/2 + tid_in_group*4 and +16.
    let _ = writeln!(out, "    add.u32 %r16, %r8, %r11;"); // row0
    let _ = writeln!(out, "    add.u32 %r17, %r16, 8;"); // row1
    let _ = writeln!(out, "    shr.u32 %r18, %r15, 1;"); // k_byte_base
    let _ = writeln!(out, "    mad.lo.u32 %r18, %r12, 4, %r18;"); // + tid_in_group * 4
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r16, %r13;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd10, %r18;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd0, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd10;");
    let _ = writeln!(out, "    ld.global.ca.b32 %ra0, [%rd11];");
    let _ = writeln!(out, "    ld.global.ca.b32 %ra2, [%rd11+16];");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r17, %r13;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd0, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd10;");
    let _ = writeln!(out, "    ld.global.ca.b32 %ra1, [%rd11];");
    let _ = writeln!(out, "    ld.global.ca.b32 %ra3, [%rd11+16];");

    // Load B fragment (2 x b32 = 16 e2m1 elements per lane): col = col_base + group_id.
    let _ = writeln!(out, "    add.u32 %r16, %r10, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r16, %r13;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd2, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd10;");
    let _ = writeln!(out, "    ld.global.ca.b32 %rb0, [%rd12];");
    let _ = writeln!(out, "    ld.global.ca.b32 %rb1, [%rd12+16];");

    // Load packed 4x UE4M3 micro-block scale factors for A (row_base + (lane & 15)) and B (col_base + (lane & 7)).
    let _ = writeln!(out, "    shr.u32 %r18, %r15, 4;"); // k_block_base = k_step / 16
    let _ = writeln!(out, "    and.b32 %r16, %r4, 15;");
    let _ = writeln!(out, "    add.u32 %r16, %r8, %r16;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r16, %r14;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd10, %r18;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd1, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd13, %rd10;");
    let _ = writeln!(out, "    ld.global.ca.u32 %sfa, [%rd13];");

    let _ = writeln!(out, "    and.b32 %r16, %r4, 7;");
    let _ = writeln!(out, "    add.u32 %r16, %r10, %r16;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r16, %r14;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd3, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd14, %rd10;");
    let _ = writeln!(out, "    ld.global.ca.u32 %sfb, [%rd14];");

    // Native Consumer Blackwell sm_120a Block-Scaled NVFP4 Tensor Core MMA (m16n8k64)!
    let _ = writeln!(
        out,
        "    mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {{%f0, %f1, %f2, %f3}}, {{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, {{%f0, %f1, %f2, %f3}}, %sfa, {{0, 0}}, %sfb, {{0, 0}};"
    );

    let _ = writeln!(out, "    add.u32 %r15, %r15, 64;");
    let _ = writeln!(out, "    bra L_{name}_KLOOP;");

    // Apply global FP32 tensor scale and store 2x2 FP32 output elements per lane.
    let _ = writeln!(out, "L_{name}_STORE:");
    for i in 0..4 {
        let _ = writeln!(out, "    mul.f32 %f{i}, %f{i}, %f4;");
    }
    let _ = writeln!(out, "    add.u32 %r16, %r8, %r11;"); // out_row0
    let _ = writeln!(out, "    add.u32 %r17, %r16, 8;"); // out_row1
    let _ = writeln!(out, "    shl.b32 %r18, %r12, 1;"); // tid_in_group * 2
    let _ = writeln!(out, "    add.u32 %r18, %r10, %r18;"); // out_col0
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r16, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd16, %r18;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd15, %rd16;");
    let _ = writeln!(out, "    shl.b64 %rd15, %rd15, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd4, %rd15;");
    let _ = writeln!(out, "    st.global.f32 [%rd17], %f0;");
    let _ = writeln!(out, "    st.global.f32 [%rd17+4], %f1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r17, %r1;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd15, %rd16;");
    let _ = writeln!(out, "    shl.b64 %rd15, %rd15, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd4, %rd15;");
    let _ = writeln!(out, "    st.global.f32 [%rd17], %f2;");
    let _ = writeln!(out, "    st.global.f32 [%rd17+4], %f3;");

    let _ = writeln!(out, "L_{name}_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Cross-architecture (`sm_75`..`sm_120a`) bit-exact NVFP4 (`E2M1` + `UE4M3`, `block=16`) STE
/// quantize + pack + dequantize PTX kernel.
///
/// One thread processes one 16-element micro-block:
/// - `p_in`: `[num_blocks * 16]` FP32 input tensor.
/// - `p_out_deq`: `[num_blocks * 16]` FP32 dequantized output (exact E2M1 * UE4M3 * global_scale).
/// - `p_packed_u8`: `[num_blocks * 8]` packed E2M1 bytes (low nibble = even elem, high nibble = odd elem).
/// - `p_scales_u8`: `[num_blocks]` packed FP8 E4M3FN positive (`UE4M3`, `0..=126`) micro-block scales.
/// - `p_global_scale`: FP32 global tensor scale (`tensor_amax / (6.0 * 448.0)`, floored to `1e-12`).
/// - `p_num_blocks`: number of 16-element micro-blocks.
pub(crate) fn emit_nvfp4_ste_kernels(_target: PtxTarget, out: &mut String) {
    let _ = writeln!(
        out,
        "// Strata Cross-Arch NVFP4 (E2M1 + UE4M3 block=16) Bit-Exact STE Quantize/Pack/Dequantize Kernel"
    );
    let _ = writeln!(out, ".visible .entry strata_rt_nvfp4_quant_dequant_f32(");
    let _ = writeln!(out, "    .param .u64 p_in,");
    let _ = writeln!(out, "    .param .u64 p_out_deq,");
    let _ = writeln!(out, "    .param .u64 p_packed_u8,");
    let _ = writeln!(out, "    .param .u64 p_scales_u8,");
    let _ = writeln!(out, "    .param .f32 p_global_scale,");
    let _ = writeln!(out, "    .param .u32 p_num_blocks");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<12>;");
    let _ = writeln!(out, "    .reg .u32 %r<20>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %fx<16>;");
    let _ = writeln!(out, "    .reg .f32 %f<16>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out_deq];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_packed_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_scales_u8];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_global_scale];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_num_blocks];");

    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;"); // blk_idx
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_NVFP4_EXIT;");

    // Load 16 FP32 elements via 4 x ld.global.v4.f32 (64 bytes).
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r4, 64;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd4;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5];"
    );
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd5+16];"
    );
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fx8, %fx9, %fx10, %fx11}}, [%rd5+32];"
    );
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fx12, %fx13, %fx14, %fx15}}, [%rd5+48];"
    );

    // Block amax over 16 elements.
    let _ = writeln!(out, "    abs.f32 %f1, %fx0;");
    for i in 1..16 {
        let _ = writeln!(out, "    abs.f32 %f2, %fx{i};");
        let _ = writeln!(out, "    max.f32 %f1, %f1, %f2;");
    }

    // raw_scale = clamp(amax / (6.0 * global_scale), 0.0, 448.0)
    let _ = writeln!(out, "    mul.f32 %f3, %f0, {};", ptx_f32_hex(6.0));
    let _ = writeln!(out, "    max.f32 %f3, %f3, {};", ptx_f32_hex(1.0e-30));
    let _ = writeln!(out, "    div.rn.f32 %f4, %f1, %f3;");
    let _ = writeln!(out, "    min.f32 %f4, %f4, {};", ptx_f32_hex(448.0));
    let _ = writeln!(out, "    max.f32 %f4, %f4, {};", ptx_f32_hex(0.0));

    // Encode %f4 into exact FP8 E4M3FN positive byte %r5 (0..=126) and reconstruct exact %f5 = decode(E4M3FN(%r5)).
    // Threshold for normal E4M3FN: 2^-6 = 0.015625.
    let _ = writeln!(out, "    setp.lt.f32 %p1, %f4, {};", ptx_f32_hex(0.015_625));
    let _ = writeln!(out, "    @%p1 bra L_NVFP4_SUBNORM_SCALE;");
    // Normal E4M3FN path:
    let _ = writeln!(out, "    mov.b32 %r6, %f4;");
    let _ = writeln!(out, "    shr.u32 %r7, %r6, 23;"); // exp32 (121..135)
    let _ = writeln!(out, "    sub.u32 %r7, %r7, 120;"); // e_field = exp32 - 127 + 7 (1..15)
    let _ = writeln!(out, "    and.b32 %r8, %r6, 0x007fffff;"); // mant32
    let _ = writeln!(out, "    shr.u32 %r9, %r8, 20;"); // top 3 mantissa bits
    let _ = writeln!(out, "    shl.b32 %r5, %r7, 3;");
    let _ = writeln!(out, "    or.b32 %r5, %r5, %r9;");
    // Round-to-nearest-even carry from bottom 20 mantissa bits:
    let _ = writeln!(out, "    and.b32 %r10, %r8, 0x000fffff;");
    let _ = writeln!(out, "    setp.gt.u32 %p2, %r10, 0x00080000;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r10, 0x00080000;");
    let _ = writeln!(out, "    and.b32 %r11, %r5, 1;");
    let _ = writeln!(out, "    setp.ne.u32 %p4, %r11, 0;");
    let _ = writeln!(out, "    and.pred %p3, %p3, %p4;");
    let _ = writeln!(out, "    or.pred %p2, %p2, %p3;");
    let _ = writeln!(out, "    selp.u32 %r12, 1, 0, %p2;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r12;");
    let _ = writeln!(out, "    min.u32 %r5, %r5, 126;"); // max finite E4M3FN = 0x7E (448.0)
    // Decode normal E4M3FN %r5 back to exact f32 %f5:
    let _ = writeln!(out, "    shr.u32 %r7, %r5, 3;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 120;"); // (e_field - 7) + 127
    let _ = writeln!(out, "    and.b32 %r9, %r5, 7;");
    let _ = writeln!(out, "    shl.b32 %r7, %r7, 23;");
    let _ = writeln!(out, "    shl.b32 %r9, %r9, 20;");
    let _ = writeln!(out, "    or.b32 %r6, %r7, %r9;");
    let _ = writeln!(out, "    mov.b32 %f5, %r6;");
    let _ = writeln!(out, "    bra L_NVFP4_SCALE_READY;");

    // Subnormal E4M3FN path (0..=8; 8 promotes to normal 0x08 = 2^-6):
    let _ = writeln!(out, "L_NVFP4_SUBNORM_SCALE:");
    let _ = writeln!(out, "    mul.f32 %f6, %f4, {};", ptx_f32_hex(512.0));
    let _ = writeln!(out, "    cvt.rni.u32.f32 %r5, %f6;");
    let _ = writeln!(out, "    min.u32 %r5, %r5, 8;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f5, %r5;");
    let _ = writeln!(out, "    mul.f32 %f5, %f5, {};", ptx_f32_hex(1.0 / 512.0));

    let _ = writeln!(out, "L_NVFP4_SCALE_READY:");
    // Store 1-byte UE4M3 scale.
    let _ = writeln!(out, "    cvt.u64.u32 %rd6, %r4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd6;");
    let _ = writeln!(out, "    st.global.u8 [%rd7], %r5;");

    // Effective block step = s_q * global_scale; inv_step = (step > 0) ? 1/step : 0.
    let _ = writeln!(out, "    mul.f32 %f6, %f5, %f0;");
    let _ = writeln!(out, "    setp.gt.f32 %p5, %f6, {};", ptx_f32_hex(0.0));
    let _ = writeln!(out, "    max.f32 %f7, %f6, {};", ptx_f32_hex(1.0e-30));
    let _ = writeln!(out, "    div.rn.f32 %f8, {}, %f7;", ptx_f32_hex(1.0));
    let _ = writeln!(out, "    selp.f32 %f8, %f8, {}, %p5;", ptx_f32_hex(0.0));

    // Quantize all 16 elements to exact E2M1 nibbles (RNE ties to even!), pack into %r13 (bytes 0..3) and %r14 (bytes 4..7),
    // and write exact dequantized FP32 values back to %fx0..%fx15.
    let _ = writeln!(out, "    mov.u32 %r13, 0;");
    let _ = writeln!(out, "    mov.u32 %r14, 0;");
    for i in 0_u32..16 {
        let _ = writeln!(out, "    mul.f32 %f9, %fx{i}, %f8;"); // normalized v
        let _ = writeln!(out, "    abs.f32 %f10, %f9;");
        let _ = writeln!(out, "    setp.lt.f32 %p6, %f9, {};", ptx_f32_hex(0.0));
        // Exact RNE E2M1 decision tree (7 thresholds):
        let _ = writeln!(out, "    setp.le.f32 %p7, %f10, {};", ptx_f32_hex(0.25));
        let _ = writeln!(out, "    setp.lt.f32 %p8, %f10, {};", ptx_f32_hex(0.75));
        let _ = writeln!(out, "    setp.le.f32 %p9, %f10, {};", ptx_f32_hex(1.25));
        let _ = writeln!(out, "    setp.lt.f32 %p10, %f10, {};", ptx_f32_hex(1.75));
        let _ = writeln!(out, "    setp.le.f32 %p11, %f10, {};", ptx_f32_hex(2.5));
        // Start from high side (6.0), walk down via selp:
        let _ = writeln!(out, "    setp.lt.f32 %p1, %f10, {};", ptx_f32_hex(3.5));
        let _ = writeln!(out, "    setp.le.f32 %p2, %f10, {};", ptx_f32_hex(5.0));
        // mag code %r15, mag float %f11
        let _ = writeln!(out, "    selp.u32 %r15, 6, 7, %p2;");
        let _ = writeln!(
            out,
            "    selp.f32 %f11, {}, {}, %p2;",
            ptx_f32_hex(4.0),
            ptx_f32_hex(6.0)
        );
        let _ = writeln!(out, "    selp.u32 %r15, 5, %r15, %p1;");
        let _ = writeln!(out, "    selp.f32 %f11, {}, %f11, %p1;", ptx_f32_hex(3.0));
        let _ = writeln!(out, "    selp.u32 %r15, 4, %r15, %p11;");
        let _ = writeln!(out, "    selp.f32 %f11, {}, %f11, %p11;", ptx_f32_hex(2.0));
        let _ = writeln!(out, "    selp.u32 %r15, 3, %r15, %p10;");
        let _ = writeln!(out, "    selp.f32 %f11, {}, %f11, %p10;", ptx_f32_hex(1.5));
        let _ = writeln!(out, "    selp.u32 %r15, 2, %r15, %p9;");
        let _ = writeln!(out, "    selp.f32 %f11, {}, %f11, %p9;", ptx_f32_hex(1.0));
        let _ = writeln!(out, "    selp.u32 %r15, 1, %r15, %p8;");
        let _ = writeln!(out, "    selp.f32 %f11, {}, %f11, %p8;", ptx_f32_hex(0.5));
        let _ = writeln!(out, "    selp.u32 %r15, 0, %r15, %p7;");
        let _ = writeln!(out, "    selp.f32 %f11, {}, %f11, %p7;", ptx_f32_hex(0.0));
        // Apply sign bit to nibble (only if mag != 0, canonical +0) and dequantized value:
        let _ = writeln!(out, "    setp.ne.u32 %p3, %r15, 0;");
        let _ = writeln!(out, "    and.pred %p6, %p6, %p3;");
        let _ = writeln!(out, "    selp.u32 %r16, 8, 0, %p6;");
        let _ = writeln!(out, "    or.b32 %r15, %r15, %r16;");
        let _ = writeln!(out, "    neg.f32 %f12, %f11;");
        let _ = writeln!(out, "    selp.f32 %f11, %f12, %f11, %p6;");
        let _ = writeln!(out, "    mul.f32 %fx{i}, %f11, %f6;");
        // Pack nibble into %r13 (i=0..7) or %r14 (i=8..15)
        let target_reg = if i < 8 { "%r13" } else { "%r14" };
        let shift = (i % 8) * 4;
        if shift > 0 {
            let _ = writeln!(out, "    shl.b32 %r15, %r15, {shift};");
        }
        let _ = writeln!(out, "    or.b32 {target_reg}, {target_reg}, %r15;");
    }

    // Store packed 8 bytes (2 x u32) and 16 dequantized FP32 values (4 x v4.f32).
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r4, 8;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd2, %rd8;");
    let _ = writeln!(out, "    st.global.u32 [%rd9], %r13;");
    let _ = writeln!(out, "    st.global.u32 [%rd9+4], %r14;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd4;");
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd10], {{%fx0, %fx1, %fx2, %fx3}};"
    );
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd10+16], {{%fx4, %fx5, %fx6, %fx7}};"
    );
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd10+32], {{%fx8, %fx9, %fx10, %fx11}};"
    );
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd10+48], {{%fx12, %fx13, %fx14, %fx15}};"
    );

    let _ = writeln!(out, "L_NVFP4_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
