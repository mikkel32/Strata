use std::fmt::Write;

use strata_ir::{
    RegTile, SramRingBuffer, TileBufId, TileKernel, TileOp, TileParam, TileRegId, TileSchedule,
};
use strata_types::{DType, DimExpr, Shape};

use crate::emit_flash_attn::emit_flash_attn_kernels;
use crate::emit_gemm::{emit_tiled_gemm_entry, emit_unary_in_reg, ptx_f32_hex};
use crate::emit_jagged_t158_mma::emit_jagged_t158_mma_entry;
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

    // 2. Reuse M9 Zero-Div t1.58 GEMMs (`strata_rt_t158` Radix3x5 FP32 LUT, `_twobit` 32x64x32 TC, `_bitcos`).
    let t158_kernel = synthetic_gemm_kernel("strata_rt_t158", DType::F32, true);
    emit_tiled_gemm_entry(&t158_kernel, target, &mut out);
    out.push('\n');

    // 2b. M14 Crown Jewel: Fused Jagged CSR + t1.58 TwoBitFast + ldmatrix.x4 + mma.sync MoE.
    emit_jagged_t158_mma_entry("strata_rt_jagged_t158_tc", None, target, &mut out);
    out.push('\n');

    // 3. Core GPU tensor primitives (transpose, cast, quantize, elementwise, embed, AdamW, reduce).
    emit_transpose_f32(&mut out);
    out.push('\n');
    emit_f32_to_half(target, &mut out);
    out.push('\n');
    emit_quantize_t158_twobit(&mut out);
    out.push('\n');
    emit_elem_binary(&mut out);
    out.push('\n');
    emit_elem_unary(&mut out);
    out.push('\n');
    emit_fill_and_axpy(&mut out);
    out.push('\n');
    emit_embed_ops(&mut out);
    out.push('\n');
    emit_adamw_step(&mut out);
    out.push('\n');

    // 4. Fused NN & MoE kernels (RMSNorm, causal attention, SwiGLU, Top-2 MoE, Cross-Entropy, reductions).
    emit_runtime_nn_kernels(&mut out);
    out.push('\n');

    // 5. M14 SRAM-Tiled FlashAttention-2 Forward & Single-Pass LSE-Recomputed Backward (0 O(T^2) HBM).
    emit_flash_attn_kernels(&mut out);
    out.push('\n');

    // 6. M15 General N-D & Jagged MoE Runtime Kernels (ALL 31 TensorIR Ops 100% Native on GPU).
    emit_runtime_nd_kernels(&mut out);
    out.push('\n');
    emit_runtime_moe_kernels(target, &mut out);

    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

fn synthetic_gemm_kernel(name: &str, out_dtype: DType, is_t158: bool) -> TileKernel {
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
        let _ = writeln!(out, "    add.u64 %rd7, %rd6, %rd2;");
        let _ = writeln!(out, "    st.global.f32 [%rd7], %f1;");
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
