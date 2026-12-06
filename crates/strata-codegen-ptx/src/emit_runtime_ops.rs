use std::fmt::Write;

use strata_ir::{
    RegTile, SramRingBuffer, TileBufId, TileKernel, TileOp, TileParam, TileRegId, TileSchedule,
};
use strata_types::{DType, DimExpr, Shape};

use crate::emit_chunked_ce::emit_chunked_ce_kernels;
use crate::emit_flash_attn::emit_flash_attn_kernels;
use crate::emit_flash_attn_tc::emit_flash_attn_tc_kernels;
use crate::emit_gated_recurrence::emit_gated_recurrence_kernels;
use crate::emit_gemm::{emit_tiled_gemm_entry, emit_unary_in_reg, ptx_f32_hex};
use crate::emit_jagged_bitcos_mma::emit_jagged_bitcos_kernels;
use crate::emit_jagged_t158_mma::emit_jagged_t158_mma_entry;
use crate::emit_mma_splitk::emit_mma_splitk_kernels;
use crate::emit_runtime_moe::emit_runtime_moe_kernels;
use crate::emit_runtime_nd::emit_runtime_nd_kernels;
use crate::emit_runtime_nn::emit_runtime_nn_kernels;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit the complete pure-Rust verified PTX runtime kernel suite for native GPU execution
/// (`strata run --device cuda`) and GPU-resident Transformer/MoE training.
///
/// Reuses Strata's M8 `128x128x8` FP32 GEMM, M8 `64x64x32` `ldmatrix.x4`+`mma.sync` Tensor Core
/// GEMM, and M9 zero-div `t1.58` (`TwoBitFast` / `Radix3x5` / `BitcosSparse`) kernels directly,
/// paired with fused GPU kernels for elementwise ops, transpose, half-precision cast, on-GPU
/// `TwoBitFast` ternary quantization, embeddings, warp-shuffle RMSNorm/Cross-Entropy/reductions,
/// FlashAttention-style causal attention fwd/bwd, SwiGLU fwd/bwd, zero-padding Top-2 MoE, and AdamW.
pub fn emit_runtime_ops_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);

    // 1. Reuse M8 HPC Dense GEMM (`strata_rt_gemm` FP32 128x128x8 + `strata_rt_gemm_tc` Tensor Core 64x64x32).
    let dense_kernel = synthetic_gemm_kernel("strata_rt_gemm", DType::Bf16, false);
    emit_tiled_gemm_entry(&dense_kernel, target, &mut out);
    out.push('\n');

    // 1b. M29 Split-K + 3-Stage Pipelined TC GEMM + Fused Register Epilogues + Fused SwiGLU + 128x128x32 TC GEMM.
    emit_mma_splitk_kernels(target, &mut out);
    out.push('\n');

    // 2. Reuse M9 Zero-Div t1.58 GEMMs (`strata_rt_t158` Radix3x5 FP32 LUT, `_twobit` 32x64x32 TC, `_bitcos`).
    let t158_kernel = synthetic_gemm_kernel("strata_rt_t158", DType::F32, true);
    emit_tiled_gemm_entry(&t158_kernel, target, &mut out);
    out.push('\n');

    // 2b. M14 Crown Jewel: Fused Jagged CSR + t1.58 TwoBitFast + ldmatrix.x4 + mma.sync MoE.
    emit_jagged_t158_mma_entry("strata_rt_jagged_t158_tc", None, target, &mut out);
    out.push('\n');

    // 2c. M28 Sub-1.58-Bit BitcosSparse + Jagged CSR + TensorCore MMA MoE (Fwd & STE Bwd dX).
    emit_jagged_bitcos_kernels(target, &mut out);
    out.push('\n');

    // 2d. M28 Fused SRAM Chunked Gated Linear Recurrence (TC mma.sync Fwd + Exact FP32 Fwd/Bwd).
    emit_gated_recurrence_kernels(target, &mut out);
    out.push('\n');

    // 3. Core GPU tensor primitives (transpose, cast, quantize, elementwise, embed, AdamW, reduce).
    emit_transpose_f32(&mut out);
    out.push('\n');
    emit_f32_to_half(target, &mut out);
    out.push('\n');
    emit_f32_to_half_t3d(target, &mut out);
    out.push('\n');
    emit_quantize_t158_twobit(&mut out);
    out.push('\n');
    emit_unpack_t158_twobit_ops(target, &mut out);
    out.push('\n');
    emit_elem_binary(&mut out);
    out.push('\n');
    emit_elem_unary(&mut out);
    out.push('\n');
    emit_fill_and_axpy(&mut out);
    out.push('\n');
    emit_grad_clip_ops(&mut out);
    out.push('\n');
    emit_embed_ops(&mut out);
    out.push('\n');
    emit_adamw_step(&mut out);
    out.push('\n');
    emit_adamw_graph_ops(&mut out);
    out.push('\n');
    emit_gemm_ext(&mut out);
    out.push('\n');
    emit_chunked_ce_kernels(target, &mut out);
    out.push('\n');

    // 4. Fused NN & MoE kernels (RMSNorm, causal attention, SwiGLU, Top-2 MoE, Cross-Entropy, reductions).
    emit_runtime_nn_kernels(&mut out);
    out.push('\n');

    // 5. M14 SRAM-Tiled FlashAttention-2 Forward & Single-Pass LSE-Recomputed Backward (0 O(T^2) HBM).
    emit_flash_attn_kernels(&mut out);
    out.push('\n');

    // 5b. M27 Tensor Core FlashAttention-2 (D=64 & D=128, GQA, Causal, Window, FP16 sm_75 / BF16 sm_80+).
    emit_flash_attn_tc_kernels(target, &mut out);
    out.push('\n');

    // 6. M15 General N-D & Jagged MoE Runtime Kernels (ALL 31 TensorIR Ops 100% Native on GPU).
    emit_runtime_nd_kernels(&mut out);
    out.push('\n');
    emit_runtime_moe_kernels(target, &mut out);

    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

pub(crate) fn synthetic_gemm_kernel(name: &str, out_dtype: DType, is_t158: bool) -> TileKernel {
    let b_dtype = if is_t158 { DType::T1_58 } else { out_dtype };
    let mut k_loop_ops = vec![
        TileOp::AsyncCopyHbmToSram {
            param_index: 0,
            dst_ring: TileBufId(0),
            stage: 0,
        },
        TileOp::AsyncCopyHbmToSram {
            param_index: 1,
            dst_ring: TileBufId(1),
            stage: 0,
        },
        TileOp::WaitGroup { pending: 0 },
        TileOp::BarrierSync,
        TileOp::LoadSramToReg {
            src_ring: TileBufId(0),
            stage: 0,
            dst_reg: TileRegId(0),
        },
        TileOp::LoadSramToReg {
            src_ring: TileBufId(1),
            stage: 0,
            dst_reg: TileRegId(1),
        },
    ];
    let mut reg_tiles = vec![
        RegTile {
            id: TileRegId(0),
            name: "a_reg".to_owned(),
            dtype: out_dtype,
            rows: 16,
            cols: 16,
        },
        RegTile {
            id: TileRegId(1),
            name: "b_reg".to_owned(),
            dtype: b_dtype,
            rows: 16,
            cols: 16,
        },
    ];
    let b_mma_reg = if is_t158 {
        reg_tiles.push(RegTile {
            id: TileRegId(2),
            name: "b_unpacked".to_owned(),
            dtype: out_dtype,
            rows: 16,
            cols: 16,
        });
        k_loop_ops.push(TileOp::UnpackSubByteInReg {
            src_reg: TileRegId(1),
            dst_reg: TileRegId(2),
            src_dtype: DType::T1_58,
            dst_dtype: out_dtype,
        });
        TileRegId(2)
    } else {
        TileRegId(1)
    };
    let acc_reg = TileRegId(reg_tiles.len() as u32);
    reg_tiles.push(RegTile {
        id: acc_reg,
        name: "acc".to_owned(),
        dtype: DType::F32,
        rows: 16,
        cols: 16,
    });
    k_loop_ops.push(TileOp::TileMma {
        a_reg: TileRegId(0),
        b_reg: b_mma_reg,
        acc_reg,
    });

    TileKernel {
        name: name.to_owned(),
        dim_params: vec![],
        params: vec![
            TileParam {
                name: "a".to_owned(),
                dtype: out_dtype,
                shape: Shape::new(vec![DimExpr::Const(64), DimExpr::Const(64)]),
            },
            TileParam {
                name: "b".to_owned(),
                dtype: b_dtype,
                shape: Shape::new(vec![DimExpr::Const(64), DimExpr::Const(64)]),
            },
        ],
        out_dtype,
        out_shape: Shape::new(vec![DimExpr::Const(64), DimExpr::Const(64)]),
        dim_m: DimExpr::Const(64),
        dim_k: DimExpr::Const(64),
        dim_n: DimExpr::Const(64),
        schedule: TileSchedule {
            tile_m: 64,
            tile_n: 64,
            tile_k: 32,
            split_k: 1,
            pipe_stages: 2,
            warps_per_cta: 4,
        },
        sram_rings: vec![
            SramRingBuffer {
                id: TileBufId(0),
                name: "a_ring".to_owned(),
                dtype: out_dtype,
                tile_rows: 64,
                tile_cols: 32,
                stages: 2,
            },
            SramRingBuffer {
                id: TileBufId(1),
                name: "b_ring".to_owned(),
                dtype: b_dtype,
                tile_rows: 32,
                tile_cols: 64,
                stages: 2,
            },
        ],
        reg_tiles,
        k_loop_ops,
        epilogue_ops: vec![],
    }
}

fn emit_transpose_f32(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_transpose_f32(");
    let _ = writeln!(out, "    .param .u64 p_in,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_rows,");
    let _ = writeln!(out, "    .param .u32 p_cols");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<8>;");
    let _ = writeln!(out, "    .reg .f32 %f<2>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_rows];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_cols];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;"); // col
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    mov.u32 %r7, %ntid.y;");
    let _ = writeln!(out, "    mov.u32 %r8, %tid.y;");
    let _ = writeln!(out, "    mad.lo.u32 %r9, %r6, %r7, %r8;"); // row
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r9, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r5, %r1;");
    let _ = writeln!(out, "    and.pred %p2, %p0, %p1;");
    let _ = writeln!(out, "    @!%p2 bra L_TR_EXIT;");
    let _ = writeln!(out, "    mad.lo.u32 %r10, %r9, %r1, %r5;");
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r5, %r0, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd3];");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd5], %f0;");
    let _ = writeln!(out, "L_TR_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_f32_to_half(target: PtxTarget, out: &mut String) {
    let cvt_op = if target.supports_cp_async() {
        "cvt.rn.bf16.f32"
    } else {
        "cvt.rn.f16.f32"
    };
    let _ = writeln!(out, ".visible .entry strata_rt_f32_to_half(");
    let _ = writeln!(out, "    .param .u64 p_in,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .b16 %hb<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<2>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_F2H_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd3];");
    let _ = writeln!(out, "    {cvt_op} %hb0, %f0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r4, 2;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.b16 [%rd5], %hb0;");
    let _ = writeln!(out, "L_F2H_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused 3D `[E, D0, D1]` f32 -> transposed `[E, D1, D0]` half/bf16 (coalesced along output col `D0`).
fn emit_f32_to_half_t3d(target: PtxTarget, out: &mut String) {
    let cvt_op = if target.supports_cp_async() {
        "cvt.rn.bf16.f32"
    } else {
        "cvt.rn.f16.f32"
    };
    let _ = writeln!(out, ".visible .entry strata_rt_f32_to_half_t3d(");
    let _ = writeln!(out, "    .param .u64 p_in,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_e,");
    let _ = writeln!(out, "    .param .u32 p_d0,");
    let _ = writeln!(out, "    .param .u32 p_d1");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .b16 %hb<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<2>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_e];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d0];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_d1];");
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.z;"); // e
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r7, %r4, %r5, %r6;"); // i0 in [0..D0)
    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.y;");
    let _ = writeln!(out, "    mov.u32 %r9, %ntid.y;");
    let _ = writeln!(out, "    mov.u32 %r10, %tid.y;");
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r8, %r9, %r10;"); // i1 in [0..D1)
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r11, %r2;");
    let _ = writeln!(out, "    and.pred %p3, %p0, %p1;");
    let _ = writeln!(out, "    and.pred %p3, %p3, %p2;");
    let _ = writeln!(out, "    @!%p3 bra L_F2HT3_EXIT;");
    let _ = writeln!(out, "    mad.lo.u32 %r12, %r3, %r1, %r7;"); // e*D0 + i0
    let _ = writeln!(out, "    mad.lo.u32 %r12, %r12, %r2, %r11;"); // in_idx
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd3];");
    let _ = writeln!(out, "    {cvt_op} %hb0, %f0;");
    let _ = writeln!(out, "    mad.lo.u32 %r13, %r3, %r2, %r11;"); // e*D1 + i1
    let _ = writeln!(out, "    mad.lo.u32 %r13, %r13, %r1, %r7;"); // out_idx
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r13, 2;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.b16 [%rd5], %hb0;");
    let _ = writeln!(out, "L_F2HT3_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused packed 2-bit `t1.58` (`[E, D0, D1]`) -> transposed `[E, D1, D0]` half/bf16 AND f32 unpack.
fn emit_unpack_t158_twobit_ops(target: PtxTarget, out: &mut String) {
    let cvt_op = if target.supports_cp_async() {
        "cvt.rn.bf16.f32"
    } else {
        "cvt.rn.f16.f32"
    };
    let pos1 = ptx_f32_hex(1.0);
    let neg1 = ptx_f32_hex(-1.0);
    let zero = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        ".visible .entry strata_rt_unpack_t158_twobit_to_half_t3d("
    );
    let _ = writeln!(out, "    .param .u64 p_in_u8,");
    let _ = writeln!(out, "    .param .u64 p_out_half,");
    let _ = writeln!(out, "    .param .u32 p_e,");
    let _ = writeln!(out, "    .param .u32 p_d0,");
    let _ = writeln!(out, "    .param .u32 p_d1");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .b16 %hb<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<18>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<2>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out_half];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_e];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d0];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_d1];");
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.z;");
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r7, %r4, %r5, %r6;"); // i0 in [0..D0)
    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.y;");
    let _ = writeln!(out, "    mov.u32 %r9, %ntid.y;");
    let _ = writeln!(out, "    mov.u32 %r10, %tid.y;");
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r8, %r9, %r10;"); // i1 in [0..D1)
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r11, %r2;");
    let _ = writeln!(out, "    and.pred %p3, %p0, %p1;");
    let _ = writeln!(out, "    and.pred %p3, %p3, %p2;");
    let _ = writeln!(out, "    @!%p3 bra L_UT2HT3_EXIT;");
    let _ = writeln!(out, "    mad.lo.u32 %r12, %r3, %r1, %r7;");
    let _ = writeln!(out, "    mad.lo.u32 %r12, %r12, %r2, %r11;"); // flat in_idx
    let _ = writeln!(out, "    shr.u32 %r13, %r12, 2;");
    let _ = writeln!(out, "    and.b32 %r14, %r12, 3;");
    let _ = writeln!(out, "    shl.b32 %r14, %r14, 1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd2, %r13;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.u8 %r15, [%rd3];");
    let _ = writeln!(out, "    shr.u32 %r15, %r15, %r14;");
    let _ = writeln!(out, "    and.b32 %r15, %r15, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p4, %r15, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p5, %r15, 3;");
    let _ = writeln!(out, "    selp.f32 %f0, {pos1}, {zero}, %p4;");
    let _ = writeln!(out, "    selp.f32 %f0, {neg1}, %f0, %p5;");
    let _ = writeln!(out, "    {cvt_op} %hb0, %f0;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r3, %r2, %r11;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r1, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r16, 2;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.b16 [%rd5], %hb0;");
    let _ = writeln!(out, "L_UT2HT3_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
    out.push('\n');

    let _ = writeln!(out, ".visible .entry strata_rt_unpack_t158_twobit_to_f32(");
    let _ = writeln!(out, "    .param .u64 p_in_u8,");
    let _ = writeln!(out, "    .param .u64 p_out_f32,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<2>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out_f32];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_UT2F_EXIT;");
    let _ = writeln!(out, "    shr.u32 %r5, %r4, 2;");
    let _ = writeln!(out, "    and.b32 %r6, %r4, 3;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd2, %r5;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.u8 %r7, [%rd3];");
    let _ = writeln!(out, "    shr.u32 %r7, %r7, %r6;");
    let _ = writeln!(out, "    and.b32 %r7, %r7, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r7, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r7, 3;");
    let _ = writeln!(out, "    selp.f32 %f0, {pos1}, {zero}, %p1;");
    let _ = writeln!(out, "    selp.f32 %f0, {neg1}, %f0, %p2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd5], %f0;");
    let _ = writeln!(out, "L_UT2F_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Quantize FP32 master weights directly on GPU into packed `TwoBitFast` bytes (`00=0, 01=+1, 11=-1`)
/// AND write dequantized `{-1.0, 0.0, +1.0}` FP32 STE weights to `p_out_f32` for exact backward reuse!
fn emit_quantize_t158_twobit(out: &mut String) {
    let pos_th = ptx_f32_hex(0.5);
    let neg_th = ptx_f32_hex(-0.5);
    let pos1 = ptx_f32_hex(1.0);
    let neg1 = ptx_f32_hex(-1.0);
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_quantize_t158_twobit(");
    let _ = writeln!(out, "    .param .u64 p_w_f32,");
    let _ = writeln!(out, "    .param .u64 p_out_u8,");
    let _ = writeln!(out, "    .param .u64 p_out_f32,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_w_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_out_f32];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;"); // byte_idx
    let _ = writeln!(out, "    shl.b32 %r5, %r4, 2;"); // elem0 = byte_idx * 4
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_QT_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r6, 0;"); // packed byte
    for slot in 0_u32..4 {
        let sh = slot * 2;
        let _ = writeln!(out, "    add.u32 %r7, %r5, {slot};");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r0;");
        let _ = writeln!(out, "    mov.u32 %r8, 0;");
        let _ = writeln!(out, "    @!%p1 bra L_QT_S{slot};");
        let _ = writeln!(out, "    mul.wide.u32 %rd2, %r7, 4;");
        let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
        let _ = writeln!(out, "    ld.global.f32 %f0, [%rd3];");
        let _ = writeln!(out, "    setp.ge.f32 %p2, %f0, {pos_th};");
        let _ = writeln!(out, "    setp.le.f32 %p3, %f0, {neg_th};");
        let _ = writeln!(out, "    selp.u32 %r8, 1, 0, %p2;");
        let _ = writeln!(out, "    selp.u32 %r8, 3, %r8, %p3;");
        let _ = writeln!(out, "    selp.f32 %f1, {pos1}, {zero}, %p2;");
        let _ = writeln!(out, "    selp.f32 %f1, {neg1}, %f1, %p3;");
        let _ = writeln!(out, "    setp.ne.u64 %p4, %rd6, 0;");
        let _ = writeln!(out, "    add.u64 %rd7, %rd6, %rd2;");
        let _ = writeln!(out, "    @%p4 st.global.f32 [%rd7], %f1;");
        if sh > 0 {
            let _ = writeln!(out, "    shl.b32 %r8, %r8, {sh};");
        }
        let _ = writeln!(out, "    or.b32 %r6, %r6, %r8;");
        let _ = writeln!(out, "L_QT_S{slot}:");
    }
    let _ = writeln!(out, "    cvt.u64.u32 %rd4, %r4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.u8 [%rd5], %r6;");
    let _ = writeln!(out, "L_QT_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Elementwise binary kernel (`op`: 0=add, 1=sub, 2=mul, 3=div, 4=eq_mask;
/// `b_mode`: 0=same idx, 1=scalar b[0], 2=row broadcast b[i % inner], 3=col broadcast b[i / inner]).
fn emit_elem_binary(out: &mut String) {
    let one_hex = ptx_f32_hex(1.0);
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_elem_binary(");
    let _ = writeln!(out, "    .param .u64 p_a,");
    let _ = writeln!(out, "    .param .u64 p_b,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_op,");
    let _ = writeln!(out, "    .param .u32 p_bmode,");
    let _ = writeln!(out, "    .param .u32 p_inner");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<10>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_op];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_bmode];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_inner];");
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r7, %r4, %r5, %r6;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r7, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_BIN_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd3;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd4];");
    // Select b index according to b_mode
    let _ = writeln!(out, "    mov.u32 %r8, %r7;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 1;");
    let _ = writeln!(out, "    selp.u32 %r8, 0, %r8, %p1;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r2, 2;");
    let _ = writeln!(out, "    @!%p2 bra L_BIN_M3;");
    let _ = writeln!(out, "    rem.u32 %r8, %r7, %r3;");
    let _ = writeln!(out, "L_BIN_M3:");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r2, 3;");
    let _ = writeln!(out, "    @!%p3 bra L_BIN_LD_B;");
    let _ = writeln!(out, "    div.u32 %r8, %r7, %r3;");
    let _ = writeln!(out, "L_BIN_LD_B:");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd6];");
    let _ = writeln!(out, "    add.f32 %f2, %f0, %f1;");
    let _ = writeln!(out, "    setp.eq.u32 %p4, %r1, 0;");
    let _ = writeln!(out, "    @%p4 bra L_BIN_ST;");
    let _ = writeln!(out, "    setp.eq.u32 %p5, %r1, 1;");
    let _ = writeln!(out, "    @!%p5 bra L_BIN_OP2;");
    let _ = writeln!(out, "    sub.f32 %f2, %f0, %f1;");
    let _ = writeln!(out, "    bra L_BIN_ST;");
    let _ = writeln!(out, "L_BIN_OP2:");
    let _ = writeln!(out, "    setp.eq.u32 %p6, %r1, 2;");
    let _ = writeln!(out, "    @!%p6 bra L_BIN_OP3;");
    let _ = writeln!(out, "    mul.f32 %f2, %f0, %f1;");
    let _ = writeln!(out, "    bra L_BIN_ST;");
    let _ = writeln!(out, "L_BIN_OP3:");
    let _ = writeln!(out, "    setp.eq.u32 %p7, %r1, 3;");
    let _ = writeln!(out, "    @!%p7 bra L_BIN_OP4;");
    let _ = writeln!(out, "    div.rn.f32 %f2, %f0, %f1;");
    let _ = writeln!(out, "    bra L_BIN_ST;");
    let _ = writeln!(out, "L_BIN_OP4:");
    let _ = writeln!(out, "    setp.eq.f32 %p8, %f0, %f1;");
    let _ = writeln!(out, "    selp.f32 %f2, {one_hex}, {zero_hex}, %p8;");
    let _ = writeln!(out, "L_BIN_ST:");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd3;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f2;");
    let _ = writeln!(out, "L_BIN_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_elem_unary(out: &mut String) {
    use strata_ir::UnaryOp;
    let ops = [
        (0_u32, UnaryOp::Neg),
        (1, UnaryOp::Exp),
        (2, UnaryOp::Log),
        (3, UnaryOp::Rsqrt),
        (4, UnaryOp::Sin),
        (5, UnaryOp::Cos),
        (6, UnaryOp::Tanh),
        (7, UnaryOp::Relu),
        (8, UnaryOp::Silu),
        (9, UnaryOp::Gelu),
        (10, UnaryOp::GtZero),
    ];
    let _ = writeln!(out, ".visible .entry strata_rt_elem_unary(");
    let _ = writeln!(out, "    .param .u64 p_in,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_op");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_op];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_UN_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd3];");
    for &(code, kind) in &ops {
        let _ = writeln!(out, "    setp.ne.u32 %p1, %r1, {code};");
        let _ = writeln!(out, "    @%p1 bra L_UN_NEXT_{code};");
        emit_unary_in_reg(kind, "%f0", "%f1", "%p2", out);
        let _ = writeln!(out, "    bra L_UN_ST;");
        let _ = writeln!(out, "L_UN_NEXT_{code}:");
    }
    let _ = writeln!(out, "L_UN_ST:");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd2;");
    let _ = writeln!(out, "    st.global.f32 [%rd4], %f0;");
    let _ = writeln!(out, "L_UN_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_fill_and_axpy(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_fill_f32(");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .f32 p_val,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<4>;");
    let _ = writeln!(out, "    .reg .f32 %f<2>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_out];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_val];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_FILL_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd1, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd0, %rd1;");
    let _ = writeln!(out, "    st.global.f32 [%rd2], %f0;");
    let _ = writeln!(out, "L_FILL_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
    out.push('\n');

    let _ = writeln!(out, ".visible .entry strata_rt_add_inplace_f32(");
    let _ = writeln!(out, "    .param .u64 p_dst,");
    let _ = writeln!(out, "    .param .u64 p_src,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<3>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dst];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_src];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_ADDI_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd3];");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd4];");
    let _ = writeln!(out, "    add.f32 %f2, %f0, %f1;");
    let _ = writeln!(out, "    st.global.f32 [%rd3], %f2;");
    let _ = writeln!(out, "L_ADDI_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_embed_ops(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_embed_gather(");
    let _ = writeln!(out, "    .param .u64 p_emb,");
    let _ = writeln!(out, "    .param .u64 p_ids,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_t,");
    let _ = writeln!(out, "    .param .u32 p_d");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<2>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_emb];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_t];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;");
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r0, %r1;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r6;");
    let _ = writeln!(out, "    @%p0 bra L_EG_EXIT;");
    let _ = writeln!(out, "    div.u32 %r7, %r5, %r1;"); // tok_pos
    let _ = writeln!(out, "    rem.u32 %r8, %r5, %r1;"); // dim_idx
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd3;");
    let _ = writeln!(out, "    ld.global.u32 %r9, [%rd4];"); // token_id
    let _ = writeln!(out, "    mad.lo.u32 %r10, %r9, %r1, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd6];");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f0;");
    let _ = writeln!(out, "L_EG_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
    out.push('\n');

    let _ = writeln!(out, ".visible .entry strata_rt_embed_scatter_add(");
    let _ = writeln!(out, "    .param .u64 p_dout,");
    let _ = writeln!(out, "    .param .u64 p_ids,");
    let _ = writeln!(out, "    .param .u64 p_demb,");
    let _ = writeln!(out, "    .param .u32 p_t,");
    let _ = writeln!(out, "    .param .u32 p_d");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<3>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dout];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_ids];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_demb];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_t];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;");
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r0, %r1;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r6;");
    let _ = writeln!(out, "    @%p0 bra L_ESA_EXIT;");
    let _ = writeln!(out, "    div.u32 %r7, %r5, %r1;");
    let _ = writeln!(out, "    rem.u32 %r8, %r5, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd3;");
    let _ = writeln!(out, "    ld.global.u32 %r9, [%rd4];");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd6];");
    let _ = writeln!(out, "    mad.lo.u32 %r10, %r9, %r1, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd7;");
    let _ = writeln!(out, "    atom.global.add.f32 %f1, [%rd8], %f0;");
    let _ = writeln!(out, "L_ESA_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused in-place GPU AdamW step (zero host sync, bias-corrected).
fn emit_adamw_step(out: &mut String) {
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(out, ".visible .entry strata_rt_adamw_step(");
    let _ = writeln!(out, "    .param .u64 p_w,");
    let _ = writeln!(out, "    .param .u64 p_g,");
    let _ = writeln!(out, "    .param .u64 p_m,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .f32 p_lr,");
    let _ = writeln!(out, "    .param .f32 p_wd,");
    let _ = writeln!(out, "    .param .f32 p_beta1,");
    let _ = writeln!(out, "    .param .f32 p_beta2,");
    let _ = writeln!(out, "    .param .f32 p_bc1_inv,");
    let _ = writeln!(out, "    .param .f32 p_bc2_inv,");
    let _ = writeln!(out, "    .param .f32 p_eps");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<20>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_g];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_m];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_v];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_lr];");
    let _ = writeln!(out, "    ld.param.f32 %f1, [p_wd];");
    let _ = writeln!(out, "    ld.param.f32 %f2, [p_beta1];");
    let _ = writeln!(out, "    ld.param.f32 %f3, [p_beta2];");
    let _ = writeln!(out, "    ld.param.f32 %f4, [p_bc1_inv];");
    let _ = writeln!(out, "    ld.param.f32 %f5, [p_bc2_inv];");
    let _ = writeln!(out, "    ld.param.f32 %f6, [p_eps];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_AW_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f7, [%rd5];"); // w
    let _ = writeln!(out, "    ld.global.f32 %f8, [%rd6];"); // g
    let _ = writeln!(out, "    ld.global.f32 %f9, [%rd7];"); // m
    let _ = writeln!(out, "    ld.global.f32 %f10, [%rd8];"); // v
    // m = beta1*m + (1-beta1)*g
    let _ = writeln!(out, "    sub.f32 %f11, {one_hex}, %f2;");
    let _ = writeln!(out, "    mul.f32 %f12, %f2, %f9;");
    let _ = writeln!(out, "    fma.rn.f32 %f9, %f11, %f8, %f12;");
    // v = beta2*v + (1-beta2)*g*g
    let _ = writeln!(out, "    sub.f32 %f13, {one_hex}, %f3;");
    let _ = writeln!(out, "    mul.f32 %f14, %f8, %f8;");
    let _ = writeln!(out, "    mul.f32 %f15, %f3, %f10;");
    let _ = writeln!(out, "    fma.rn.f32 %f10, %f13, %f14, %f15;");
    // m_hat = m * bc1_inv, v_hat = v * bc2_inv
    let _ = writeln!(out, "    mul.f32 %f16, %f9, %f4;");
    let _ = writeln!(out, "    mul.f32 %f17, %f10, %f5;");
    let _ = writeln!(out, "    sqrt.approx.f32 %f17, %f17;");
    let _ = writeln!(out, "    add.f32 %f17, %f17, %f6;");
    let _ = writeln!(out, "    div.rn.f32 %f18, %f16, %f17;");
    // w = w * (1 - lr*wd) - lr * (m_hat / (sqrt(v_hat) + eps))
    let _ = writeln!(out, "    mul.f32 %f19, %f0, %f1;");
    let _ = writeln!(out, "    sub.f32 %f19, {one_hex}, %f19;");
    let _ = writeln!(out, "    mul.f32 %f7, %f7, %f19;");
    let _ = writeln!(out, "    neg.f32 %f18, %f18;");
    let _ = writeln!(out, "    fma.rn.f32 %f7, %f0, %f18, %f7;");
    let _ = writeln!(out, "    st.global.f32 [%rd5], %f7;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f9;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f10;");
    let _ = writeln!(out, "L_AW_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M18 CUDA-Graph-native AdamW step counter tick + graph-replayable AdamW update.
///
/// `state` is a 4-float GPU buffer `[b1_pow, b2_pow, bc1_inv, bc2_inv]` initialized to
/// `[1.0, 1.0, 1.0, 1.0]`. Each CUDA Graph replay launches `strata_rt_adamw_tick` (1 thread)
/// followed by `strata_rt_adamw_step_graph` for every parameter, giving exact bias-corrected
/// AdamW across unlimited graph replays with ZERO host intervention or graph re-instantiation.
fn emit_adamw_graph_ops(out: &mut String) {
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(out, ".visible .entry strata_rt_adamw_tick(");
    let _ = writeln!(out, "    .param .u64 p_state,");
    let _ = writeln!(out, "    .param .f32 p_beta1,");
    let _ = writeln!(out, "    .param .f32 p_beta2");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<2>;");
    let _ = writeln!(out, "    .reg .u64 %rd<2>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");
    let _ = writeln!(out, "    mov.u32 %r0, %tid.x;");
    let _ = writeln!(out, "    setp.ne.u32 %p0, %r0, 0;");
    let _ = writeln!(out, "    @%p0 bra L_AWT_EXIT;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_state];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_beta1];");
    let _ = writeln!(out, "    ld.param.f32 %f1, [p_beta2];");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd0];");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd0+4];");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f0;");
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f1;");
    let _ = writeln!(out, "    sub.f32 %f4, {one_hex}, %f2;");
    let _ = writeln!(out, "    sub.f32 %f5, {one_hex}, %f3;");
    let _ = writeln!(out, "    div.rn.f32 %f6, {one_hex}, %f4;");
    let _ = writeln!(out, "    div.rn.f32 %f7, {one_hex}, %f5;");
    let _ = writeln!(out, "    st.global.f32 [%rd0], %f2;");
    let _ = writeln!(out, "    st.global.f32 [%rd0+4], %f3;");
    let _ = writeln!(out, "    st.global.f32 [%rd0+8], %f6;");
    let _ = writeln!(out, "    st.global.f32 [%rd0+12], %f7;");
    let _ = writeln!(out, "L_AWT_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
    out.push('\n');

    let _ = writeln!(out, ".visible .entry strata_rt_adamw_step_graph(");
    let _ = writeln!(out, "    .param .u64 p_w,");
    let _ = writeln!(out, "    .param .u64 p_g,");
    let _ = writeln!(out, "    .param .u64 p_m,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_state,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .f32 p_lr,");
    let _ = writeln!(out, "    .param .f32 p_wd,");
    let _ = writeln!(out, "    .param .f32 p_beta1,");
    let _ = writeln!(out, "    .param .f32 p_beta2,");
    let _ = writeln!(out, "    .param .f32 p_eps");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<20>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_g];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_m];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_state];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_lr];");
    let _ = writeln!(out, "    ld.param.f32 %f1, [p_wd];");
    let _ = writeln!(out, "    ld.param.f32 %f2, [p_beta1];");
    let _ = writeln!(out, "    ld.param.f32 %f3, [p_beta2];");
    let _ = writeln!(out, "    ld.param.f32 %f6, [p_eps];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_AWG_EXIT;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd9+8];");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd9+12];");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f7, [%rd5];");
    let _ = writeln!(out, "    ld.global.f32 %f8, [%rd6];");
    let _ = writeln!(out, "    ld.global.f32 %f9, [%rd7];");
    let _ = writeln!(out, "    ld.global.f32 %f10, [%rd8];");
    let _ = writeln!(out, "    sub.f32 %f11, {one_hex}, %f2;");
    let _ = writeln!(out, "    mul.f32 %f12, %f2, %f9;");
    let _ = writeln!(out, "    fma.rn.f32 %f9, %f11, %f8, %f12;");
    let _ = writeln!(out, "    sub.f32 %f13, {one_hex}, %f3;");
    let _ = writeln!(out, "    mul.f32 %f14, %f8, %f8;");
    let _ = writeln!(out, "    mul.f32 %f15, %f3, %f10;");
    let _ = writeln!(out, "    fma.rn.f32 %f10, %f13, %f14, %f15;");
    let _ = writeln!(out, "    mul.f32 %f16, %f9, %f4;");
    let _ = writeln!(out, "    mul.f32 %f17, %f10, %f5;");
    let _ = writeln!(out, "    sqrt.approx.f32 %f17, %f17;");
    let _ = writeln!(out, "    add.f32 %f17, %f17, %f6;");
    let _ = writeln!(out, "    div.rn.f32 %f18, %f16, %f17;");
    let _ = writeln!(out, "    mul.f32 %f19, %f0, %f1;");
    let _ = writeln!(out, "    sub.f32 %f19, {one_hex}, %f19;");
    let _ = writeln!(out, "    mul.f32 %f7, %f7, %f19;");
    let _ = writeln!(out, "    neg.f32 %f18, %f18;");
    let _ = writeln!(out, "    fma.rn.f32 %f7, %f0, %f18, %f7;");
    let _ = writeln!(out, "    st.global.f32 [%rd5], %f7;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f9;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f10;");
    let _ = writeln!(out, "L_AWG_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M23 HPC Shared-Memory + 4x4 Register-Micro-Tiled (`64x64x16`, `block=(16,16,1)`) Fused 2D
/// Transposed-Input + Accumulate-Epilogue GEMM (`strata_rt_gemm_ext`):
/// - Each thread computes a `4x4` output micro-tile (`16` FP32 accumulators in registers) using
///   128-bit vectorized `ld.shared.v4.f32` from bank-conflict-free transposed `smem_a[16][64]` &
///   `smem_b[16][64]` (8 KiB SRAM -> high occupancy, 0 register spills).
/// - 100% predicated global loads & stores handle arbitrary odd/prime unaligned `(M, K, N)`.
///
/// `flags` bitmask:
/// - bit 0 (`1`): `trans_a` (`A` has shape `[K, M]`, reads `A[k * M + row]`)
/// - bit 1 (`2`): `trans_b` (`B` has shape `[N, K]`, reads `B[col * K + k]`)
/// - bit 2 (`4`): `has_acc` (`C[row, col] = sum + acc[row, col]`)
/// - bit 3 (`8`): `round_bf16` (IEEE-754 RNE BF16 rounding before store)
fn emit_gemm_ext(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_gemm_ext(");
    let _ = writeln!(out, "    .param .u64 p_a,");
    let _ = writeln!(out, "    .param .u64 p_b,");
    let _ = writeln!(out, "    .param .u64 p_c,");
    let _ = writeln!(out, "    .param .u64 p_acc,");
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_flags");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<12>;");
    let _ = writeln!(out, "    .reg .u32 %r<36>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %fc<16>;");
    let _ = writeln!(out, "    .reg .f32 %fa<4>;");
    let _ = writeln!(out, "    .reg .f32 %fb<4>;");
    let _ = writeln!(out, "    .reg .f32 %ft<4>;");
    // smem_a stored as [k_loc: 0..16][m_loc: 0..64] so inner loop uses 128-bit ld.shared.v4.f32!
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_a[1024];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_b[1024];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_c];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_acc];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_flags];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r4, %r4, 6;"); // cta_n = ctaid.x * 64
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 6;"); // cta_m = ctaid.y * 64
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;"); // tx 0..15
    let _ = writeln!(out, "    mov.u32 %r7, %tid.y;"); // ty 0..15
    let _ = writeln!(out, "    shl.b32 %r8, %r7, 4;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, %r6;"); // tid = ty*16 + tx (0..255)
    let _ = writeln!(out, "    shl.b32 %r9, %r7, 2;"); // m_off = ty * 4
    let _ = writeln!(out, "    shl.b32 %r10, %r6, 2;"); // n_off = tx * 4

    let _ = writeln!(out, "    and.b32 %r11, %r3, 1;");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r11, 0;"); // trans_a
    let _ = writeln!(out, "    and.b32 %r12, %r3, 2;");
    let _ = writeln!(out, "    setp.ne.u32 %p3, %r12, 0;"); // trans_b
    let _ = writeln!(out, "    and.b32 %r13, %r3, 4;");
    let _ = writeln!(out, "    setp.ne.u32 %p4, %r13, 0;"); // has_acc
    let _ = writeln!(out, "    and.b32 %r14, %r3, 8;");
    let _ = writeln!(out, "    setp.ne.u32 %p5, %r14, 0;"); // round_bf16

    let _ = writeln!(out, "    mov.u64 %rd11, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd12, smem_b;");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd11, %rd13;"); // &smem_a[0, ty*4]
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd12, %rd14;"); // &smem_b[0, tx*4]

    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fc{i}, {zero_hex};");
    }

    let _ = writeln!(out, "    mov.u32 %r16, 0;"); // k0 = 0, 16, ...
    let _ = writeln!(out, "L_GE_KTILE:");
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r16, %r1;");
    let _ = writeln!(out, "    @%p6 bra L_GE_EPILOGUE;");

    // Stage 64x16 tile of A -> smem_a[k_loc][m_loc] and 16x64 tile of B -> smem_b[k_loc][n_loc]
    // with layout-aware coalesced global indexing for ALL four transpose modes (NN, NT, TN, TT)!
    for s in 0_u32..4 {
        let off = s * 256;
        if off == 0 {
            let _ = writeln!(out, "    mov.u32 %r17, %r8;");
        } else {
            let _ = writeln!(out, "    add.u32 %r17, %r8, {off};");
        }
        // Coalesced A mapping: !trans_a => (m=idx>>4, k=idx&15); trans_a => (m=idx&63, k=idx>>6)
        let _ = writeln!(out, "    shr.u32 %r18, %r17, 4;");
        let _ = writeln!(out, "    and.b32 %r19, %r17, 15;");
        let _ = writeln!(out, "    and.b32 %r22, %r17, 63;");
        let _ = writeln!(out, "    shr.u32 %r23, %r17, 6;");
        let _ = writeln!(out, "    selp.u32 %r18, %r22, %r18, %p2;"); // m_loc (0..63)
        let _ = writeln!(out, "    selp.u32 %r19, %r23, %r19, %p2;"); // k_loc (0..15)
        let _ = writeln!(out, "    add.u32 %r20, %r5, %r18;"); // g_row
        let _ = writeln!(out, "    add.u32 %r21, %r16, %r19;"); // g_ka
        let _ = writeln!(out, "    setp.lt.u32 %p0, %r20, %r0;");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r21, %r1;");
        let _ = writeln!(out, "    and.pred %p7, %p0, %p1;");
        let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};");
        let _ = writeln!(out, "    @!%p7 bra L_GE_SA_{s};");
        let _ = writeln!(out, "    mad.lo.u32 %r22, %r20, %r1, %r21;");
        let _ = writeln!(out, "    mad.lo.u32 %r23, %r21, %r0, %r20;");
        let _ = writeln!(out, "    selp.u32 %r22, %r23, %r22, %p2;");
        let _ = writeln!(out, "    mul.wide.u32 %rd4, %r22, 4;");
        let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd4;");
        let _ = writeln!(out, "    ld.global.f32 %ft0, [%rd5];");
        let _ = writeln!(out, "L_GE_SA_{s}:");
        let _ = writeln!(out, "    shl.b32 %r24, %r19, 6;");
        let _ = writeln!(out, "    add.u32 %r24, %r24, %r18;"); // k_loc*64 + m_loc
        let _ = writeln!(out, "    mul.wide.u32 %rd6, %r24, 4;");
        let _ = writeln!(out, "    add.u64 %rd7, %rd11, %rd6;");
        let _ = writeln!(out, "    st.shared.f32 [%rd7], %ft0;");

        // Coalesced B mapping: !trans_b => (k=idx>>6, n=idx&63); trans_b => (k=idx&15, n=idx>>4)
        let _ = writeln!(out, "    shr.u32 %r25, %r17, 6;");
        let _ = writeln!(out, "    and.b32 %r26, %r17, 63;");
        let _ = writeln!(out, "    and.b32 %r29, %r17, 15;");
        let _ = writeln!(out, "    shr.u32 %r30, %r17, 4;");
        let _ = writeln!(out, "    selp.u32 %r25, %r29, %r25, %p3;"); // k_loc (0..15)
        let _ = writeln!(out, "    selp.u32 %r26, %r30, %r26, %p3;"); // n_loc (0..63)
        let _ = writeln!(out, "    add.u32 %r27, %r16, %r25;"); // g_kb
        let _ = writeln!(out, "    add.u32 %r28, %r4, %r26;"); // g_col
        let _ = writeln!(out, "    setp.lt.u32 %p0, %r27, %r1;");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r28, %r2;");
        let _ = writeln!(out, "    and.pred %p8, %p0, %p1;");
        let _ = writeln!(out, "    mov.f32 %ft1, {zero_hex};");
        let _ = writeln!(out, "    @!%p8 bra L_GE_SB_{s};");
        let _ = writeln!(out, "    mad.lo.u32 %r29, %r27, %r2, %r28;");
        let _ = writeln!(out, "    mad.lo.u32 %r30, %r28, %r1, %r27;");
        let _ = writeln!(out, "    selp.u32 %r29, %r30, %r29, %p3;");
        let _ = writeln!(out, "    mul.wide.u32 %rd8, %r29, 4;");
        let _ = writeln!(out, "    add.u64 %rd9, %rd1, %rd8;");
        let _ = writeln!(out, "    ld.global.f32 %ft1, [%rd9];");
        let _ = writeln!(out, "L_GE_SB_{s}:");
        let _ = writeln!(out, "    shl.b32 %r24, %r25, 6;");
        let _ = writeln!(out, "    add.u32 %r24, %r24, %r26;"); // k_loc*64 + n_loc
        let _ = writeln!(out, "    mul.wide.u32 %rd10, %r24, 4;");
        let _ = writeln!(out, "    add.u64 %rd15, %rd12, %rd10;");
        let _ = writeln!(out, "    st.shared.f32 [%rd15], %ft1;");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // Inner K=0..16 loop: 2x 128-bit vectorized SRAM loads -> 16 register FMAs (4x4 outer product)!
    let _ = writeln!(out, "    mov.u64 %rd4, %rd13;");
    let _ = writeln!(out, "    mov.u64 %rd5, %rd14;");
    let _ = writeln!(out, "    mov.u32 %r31, 0;");
    let _ = writeln!(out, "L_GE_INNER:");
    let _ = writeln!(out, "    setp.ge.u32 %p9, %r31, 16;");
    let _ = writeln!(out, "    @%p9 bra L_GE_INNER_DONE;");
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd4];"
    );
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd5];"
    );
    for mi in 0..4 {
        for ni in 0..4 {
            let acc = mi * 4 + ni;
            let _ = writeln!(out, "    fma.rn.f32 %fc{acc}, %fa{mi}, %fb{ni}, %fc{acc};");
        }
    }
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, 256;"); // +64 floats
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, 256;");
    let _ = writeln!(out, "    add.u32 %r31, %r31, 1;");
    let _ = writeln!(out, "    bra L_GE_INNER;");
    let _ = writeln!(out, "L_GE_INNER_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 16;");
    let _ = writeln!(out, "    bra L_GE_KTILE;");

    // Epilogue: predicated 4x4 micro-tile writeback (handles arbitrary unaligned M, N!).
    let _ = writeln!(out, "L_GE_EPILOGUE:");
    let _ = writeln!(out, "    add.u32 %r32, %r5, %r9;"); // base_row = cta_m + ty*4
    let _ = writeln!(out, "    add.u32 %r33, %r4, %r10;"); // base_col = cta_n + tx*4
    for mi in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r18, %r32, {mi};");
        let _ = writeln!(out, "    setp.lt.u32 %p0, %r18, %r0;");
        let _ = writeln!(out, "    @!%p0 bra L_GE_SKIP_ROW_{mi};");
        for ni in 0_u32..4 {
            let acc = (mi * 4 + ni) as usize;
            let _ = writeln!(out, "    add.u32 %r19, %r33, {ni};");
            let _ = writeln!(out, "    setp.lt.u32 %p1, %r19, %r2;");
            let _ = writeln!(out, "    @!%p1 bra L_GE_SKIP_EL_{mi}_{ni};");
            let _ = writeln!(out, "    mad.lo.u32 %r20, %r18, %r2, %r19;");
            let _ = writeln!(out, "    mul.wide.u32 %rd6, %r20, 4;");
            let _ = writeln!(out, "    mov.f32 %ft2, %fc{acc};");
            let _ = writeln!(out, "    @!%p4 bra L_GE_NOACC_{mi}_{ni};");
            let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd6;");
            let _ = writeln!(out, "    ld.global.f32 %ft3, [%rd7];");
            let _ = writeln!(out, "    add.f32 %ft2, %ft2, %ft3;");
            let _ = writeln!(out, "L_GE_NOACC_{mi}_{ni}:");
            let _ = writeln!(out, "    @!%p5 bra L_GE_ST_{mi}_{ni};");
            let _ = writeln!(out, "    mov.b32 %r21, %ft2;");
            let _ = writeln!(out, "    and.b32 %r22, %r21, 0x7F800000;");
            let _ = writeln!(out, "    setp.eq.u32 %p10, %r22, 0x7F800000;");
            let _ = writeln!(out, "    shr.u32 %r23, %r21, 16;");
            let _ = writeln!(out, "    and.b32 %r23, %r23, 1;");
            let _ = writeln!(out, "    add.u32 %r24, %r23, 0x7FFF;");
            let _ = writeln!(out, "    add.u32 %r25, %r21, %r24;");
            let _ = writeln!(out, "    and.b32 %r25, %r25, 0xFFFF0000;");
            let _ = writeln!(out, "    and.b32 %r26, %r21, 0xFFFF0000;");
            let _ = writeln!(out, "    selp.u32 %r25, %r26, %r25, %p10;");
            let _ = writeln!(out, "    mov.b32 %ft2, %r25;");
            let _ = writeln!(out, "L_GE_ST_{mi}_{ni}:");
            let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd6;");
            let _ = writeln!(out, "    st.global.f32 [%rd8], %ft2;");
            let _ = writeln!(out, "L_GE_SKIP_EL_{mi}_{ni}:");
        }
        let _ = writeln!(out, "L_GE_SKIP_ROW_{mi}:");
    }
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M24 On-GPU global gradient norm (`strata_rt_l2_sum_sq_f32`) and in-place scaling
/// (`strata_rt_scale_inplace_f32`) for zero-host-copy global L2 gradient clipping.
fn emit_grad_clip_ops(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_scale_inplace_f32(.param .u64 p_buf, .param .u32 p_n, .param .f32 p_scale) {{"
    );
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<4>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_buf];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_scale];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_SC_DONE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd1, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd0, %rd1;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd2];");
    let _ = writeln!(out, "    mul.f32 %f2, %f1, %f0;");
    let _ = writeln!(out, "    st.global.f32 [%rd2], %f2;");
    let _ = writeln!(out, "L_SC_DONE:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}\n");

    let z0 = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_l2_sum_sq_f32(.param .u64 p_buf, .param .u64 p_out, .param .u32 p_n) {{"
    );
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_w[8];");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_buf];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %nctaid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r1, %r2, %r3;");
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r4, %r2;");
    let _ = writeln!(out, "    mov.f32 %f0, {z0};");
    let _ = writeln!(out, "L_L2_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_L2_REDUCE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd3];");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, %f1, %f0;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r6;");
    let _ = writeln!(out, "    bra L_L2_LOOP;");
    let _ = writeln!(out, "L_L2_REDUCE:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f0, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    }
    let _ = writeln!(out, "    shr.u32 %r7, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r8, %r3, 31;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r8, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_L2_AFTER_ST;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r7, 4;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_w;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "    st.shared.f32 [%rd5], %f0;");
    let _ = writeln!(out, "L_L2_AFTER_ST:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r7, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_L2_DONE;");
    let _ = writeln!(out, "    mov.f32 %f0, {z0};");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r8, 8;");
    let _ = writeln!(out, "    @!%p3 bra L_L2_W0_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r8, 4;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_w;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, %rd4;");
    let _ = writeln!(out, "    ld.shared.f32 %f0, [%rd5];");
    let _ = writeln!(out, "L_L2_W0_RED:");
    for off in [4_u32, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f0, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p4, %r8, 0;");
    let _ = writeln!(out, "    @!%p4 bra L_L2_DONE;");
    let _ = writeln!(out, "    atom.global.add.f32 %f3, [%rd1], %f0;");
    let _ = writeln!(out, "L_L2_DONE:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
