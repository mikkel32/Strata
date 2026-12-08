//! Milestone 18 — Bespoke Fused Subgraph PTX Code Generator (`FusedElemCluster` & `FusedRowReduceCluster`).
//!
//! Compiles arbitrary vertical+horizontal fused `TensorIR` DAG clusters directly into zero-spill,
//! register-resident NVIDIA PTX 8.0+ kernels (`sm_75`/`sm_80`/`sm_90`) validated by both
//! `strata_codegen_ptx::verify_ptx` and real NVIDIA `cuLink*` CUBIN compilation.

use std::collections::BTreeMap;
use std::fmt::Write;

use strata_ir::BinaryOp;
use strata_opt::{
    BroadcastMode, FunctionFusionPlan, FusedElemCluster, FusedOp, FusedRowReduceCluster,
};
use strata_types::{DType, ReduceKind};

use crate::emit_compiled_tc::emit_fused_tc_gemm_cluster;
use crate::emit_gemm::{emit_unary_in_reg, ptx_f32_hex, sanitize_symbol};
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit one verified PTX module containing every bespoke fused kernel across all functions in `plans`.
/// Returns `Ok(None)` if no multi-op fused clusters were produced.
pub fn emit_fused_plans_ptx(
    plans: &BTreeMap<String, FunctionFusionPlan>,
    target: PtxTarget,
) -> Result<Option<String>, PtxError> {
    let mut out = crate::emit_header(target);
    let mut count = 0_usize;

    for plan in plans.values() {
        for ec in plan.all_elem_clusters() {
            emit_fused_elem_cluster(ec, &mut out);
            out.push('\n');
            count += 1;
        }
        for rc in plan.all_reduce_clusters() {
            emit_fused_row_reduce_cluster(rc, &mut out);
            out.push('\n');
            count += 1;
        }
        for tc in plan.all_tc_gemm_clusters() {
            emit_fused_tc_gemm_cluster(tc, target, &mut out);
            out.push('\n');
            count += 1;
        }
    }

    if count == 0 {
        return Ok(None);
    }

    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(Some(out))
}

/// Emit a single register-resident multi-input, multi-output fused elementwise DAG PTX kernel.
///
/// Supports zero-div `Full`, `Scalar`, `RowLastDim` (`[1, C]`), and `ColRepeatLast` (`[R, 1]`)
/// broadcasts!
/// - When no 2D broadcast is present: ABI `(p_in_*, p_out_*, p_n)`, Grid `(ceil(n/256), 1, 1)`.
/// - When 2D broadcast is present:    ABI `(p_in_*, p_out_*, p_rows, p_cols)`, Grid `(rows, ceil(cols/256), 1)`.
pub(crate) fn emit_fused_elem_cluster(cluster: &FusedElemCluster, out: &mut String) {
    let sym = sanitize_symbol(&cluster.symbol);
    let n_in = cluster.inputs.len();
    let n_out = cluster.outputs.len();
    let n_nodes = cluster.nodes.len();
    let use_2d = cluster.inputs.iter().any(|i| {
        matches!(
            i.broadcast,
            BroadcastMode::RowLastDim | BroadcastMode::ColRepeatLast
        )
    });
    // Reserve `%f0..%f{n_nodes-1}` for SSA nodes + 12 scratch registers.
    let f_regs = n_nodes + 12;
    // `%rd0` = full byte off, `%rd1` = col byte off, `%rd2` = row byte off, `%rd3..` = ptrs + addr
    let in_rd_base = 3_usize;
    let rd_regs = in_rd_base + n_in + n_out + 4;
    let r_regs = 16;

    let _ = writeln!(
        out,
        "// Strata M18/M39 Fused Elem DAG Kernel: @{} | ops={} | ins={} | outs={} | 2d_bcast={}",
        sym,
        cluster.fused_insts.len(),
        n_in,
        n_out,
        use_2d
    );
    let _ = writeln!(out, ".visible .entry {sym}(");
    for i in 0..n_in {
        let _ = writeln!(out, "    .param .u64 p_in_{i},");
    }
    for o in 0..n_out {
        let _ = writeln!(out, "    .param .u64 p_out_{o},");
    }
    if use_2d {
        let _ = writeln!(out, "    .param .u32 p_rows,");
        let _ = writeln!(out, "    .param .u32 p_cols");
    } else {
        let _ = writeln!(out, "    .param .u32 p_n");
    }
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<{r_regs}>;");
    let _ = writeln!(out, "    .reg .u64 %rd<{rd_regs}>;");
    let _ = writeln!(out, "    .reg .f32 %f<{f_regs}>;");

    if use_2d {
        let _ = writeln!(out, "    ld.param.u32 %r0, [p_rows];");
        let _ = writeln!(out, "    ld.param.u32 %r1, [p_cols];");
        let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // row
        let _ = writeln!(out, "    mov.u32 %r3, %ctaid.y;");
        let _ = writeln!(out, "    mov.u32 %r5, %ntid.x;");
        let _ = writeln!(out, "    mov.u32 %r6, %tid.x;");
        let _ = writeln!(out, "    mad.lo.u32 %r4, %r3, %r5, %r6;"); // col
        let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
        let _ = writeln!(out, "    setp.ge.u32 %p1, %r4, %r1;");
        let _ = writeln!(out, "    or.pred %p0, %p0, %p1;");
        let _ = writeln!(out, "    @%p0 bra L_FE_EXIT;");
        let _ = writeln!(out, "    mad.lo.u32 %r7, %r2, %r1, %r4;"); // row * cols + col
        let _ = writeln!(out, "    mul.wide.u32 %rd0, %r7, 4;"); // full byte offset
        let _ = writeln!(out, "    mul.wide.u32 %rd1, %r4, 4;"); // col byte offset (RowLastDim)
        let _ = writeln!(out, "    mul.wide.u32 %rd2, %r2, 4;"); // row byte offset (ColRepeatLast)
    } else {
        let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
        let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
        let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
        let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
        let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;"); // tid
        let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
        let _ = writeln!(out, "    @%p0 bra L_FE_EXIT;");
        let _ = writeln!(out, "    mul.wide.u32 %rd0, %r4, 4;"); // full byte offset
        let _ = writeln!(out, "    mov.u64 %rd1, %rd0;");
        let _ = writeln!(out, "    mov.u64 %rd2, %rd0;");
    }

    for i in 0..n_in {
        let rd = in_rd_base + i;
        let _ = writeln!(out, "    ld.param.u64 %rd{rd}, [p_in_{i}];");
    }
    for o in 0..n_out {
        let rd = in_rd_base + n_in + o;
        let _ = writeln!(out, "    ld.param.u64 %rd{rd}, [p_out_{o}];");
    }

    let tmp_f_base = n_nodes;
    let addr_rd = format!("%rd{}", in_rd_base + n_in + n_out);

    for (idx, node) in cluster.nodes.iter().enumerate() {
        let dst = format!("%f{idx}");
        emit_fused_op_node_shifted(
            node, &dst, 0, tmp_f_base, &addr_rd, "%rd0", "%rd1", "%rd2", in_rd_base, out,
        );
    }

    for (o_idx, fo) in cluster.outputs.iter().enumerate() {
        let base_rd = in_rd_base + n_in + o_idx;
        let src_f = format!("%f{}", fo.local_node);
        let _ = writeln!(out, "    add.u64 {addr_rd}, %rd{base_rd}, %rd0;");
        let _ = writeln!(out, "    st.global.f32 [{addr_rd}], {src_f};");
    }

    let _ = writeln!(out, "L_FE_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Emit a single warp-shuffle fused row-reduction kernel (`pre_nodes -> reduce(row) -> post_nodes`).
///
/// ABI:
/// `(.param .u64 p_pre_0, ..., .param .u64 p_post_0, ..., .param .u64 p_out, .param .u32 p_rows, .param .u32 p_cols)`
/// Grid: `(rows, 1, 1)`, Block: `(32, 1, 1)` (1 warp per row).
pub(crate) fn emit_fused_row_reduce_cluster(cluster: &FusedRowReduceCluster, out: &mut String) {
    let sym = sanitize_symbol(&cluster.symbol);
    let n_pre_in = cluster.inputs.len();
    let n_post_in = cluster.post_inputs.len();
    let n_pre_nodes = cluster.pre_nodes.len();
    let n_post_nodes = cluster.post_nodes.len();
    let max_nodes = n_pre_nodes.max(n_post_nodes).max(2);
    // %f0 = warp accumulator, %f1..%f{max_nodes} = node regs, then 12 scratch regs.
    let f_regs = max_nodes + 16;
    let rd_regs = n_pre_in + n_post_in + 8;

    let zero_hex = ptx_f32_hex(0.0);
    let neg_inf_hex = ptx_f32_hex(f32::NEG_INFINITY);

    let _ = writeln!(
        out,
        "// Strata M18 Fused Row-Reduce Kernel: @{} | ops={} | kind={:?}",
        sym,
        cluster.fused_insts.len(),
        cluster.reduce_kind
    );
    let _ = writeln!(out, ".visible .entry {sym}(");
    for i in 0..n_pre_in {
        let _ = writeln!(out, "    .param .u64 p_pre_{i},");
    }
    for i in 0..n_post_in {
        let _ = writeln!(out, "    .param .u64 p_post_{i},");
    }
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_rows,");
    let _ = writeln!(out, "    .param .u32 p_cols");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<{rd_regs}>;");
    let _ = writeln!(out, "    .reg .f32 %f<{f_regs}>;");

    let _ = writeln!(out, "    ld.param.u32 %r0, [p_rows];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_cols];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // row
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_FR_EXIT;");

    for i in 0..n_pre_in {
        let rd = 3 + i;
        let _ = writeln!(out, "    ld.param.u64 %rd{rd}, [p_pre_{i}];");
    }
    for i in 0..n_post_in {
        let rd = 3 + n_pre_in + i;
        let _ = writeln!(out, "    ld.param.u64 %rd{rd}, [p_post_{i}];");
    }
    let out_rd = 3 + n_pre_in + n_post_in;
    let addr_rd = format!("%rd{}", out_rd + 1);
    let _ = writeln!(out, "    ld.param.u64 %rd{out_rd}, [p_out];");

    let init_hex = match cluster.reduce_kind {
        ReduceKind::Max => neg_inf_hex,
        ReduceKind::Sum | ReduceKind::Mean => zero_hex,
    };
    let _ = writeln!(out, "    mov.f32 %f0, {init_hex};");
    let _ = writeln!(out, "    mul.lo.u32 %r4, %r2, %r1;"); // row * cols
    let _ = writeln!(out, "    mov.u32 %r5, %r3;"); // col = lane
    let _ = writeln!(out, "L_FR_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r5, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_FR_SHFL;");
    let _ = writeln!(out, "    add.u32 %r6, %r4, %r5;"); // elem_idx
    let _ = writeln!(out, "    mul.wide.u32 %rd0, %r6, 4;"); // full byte_off
    let _ = writeln!(out, "    mul.wide.u32 %rd1, %r5, 4;"); // col byte_off (RowLastDim)
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r2, 4;"); // row byte_off (ColRepeatLast)

    let tmp_f_base = max_nodes + 2;
    // Emit pre-reduction elementwise DAG into `%f1..%f{n_pre_nodes}`!
    for (idx, node) in cluster.pre_nodes.iter().enumerate() {
        let dst = format!("%f{}", 1 + idx);
        emit_fused_op_node_shifted(
            node, &dst, 1, tmp_f_base, &addr_rd, "%rd0", "%rd1", "%rd2", 3, out,
        );
    }
    let val_f = format!("%f{}", 1 + cluster.reduce_src_node);
    match cluster.reduce_kind {
        ReduceKind::Sum | ReduceKind::Mean => {
            let _ = writeln!(out, "    add.f32 %f0, %f0, {val_f};");
        }
        ReduceKind::Max => {
            let _ = writeln!(out, "    max.f32 %f0, %f0, {val_f};");
        }
    }
    let _ = writeln!(out, "    add.u32 %r5, %r5, 32;");
    let _ = writeln!(out, "    bra L_FR_LOOP;");

    // Warp butterfly reduction
    let _ = writeln!(out, "L_FR_SHFL:");
    let shfl_tmp = format!("%f{tmp_f_base}");
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 {shfl_tmp}, %f0, {mask}, 0x1f, 0xffffffff;"
        );
        match cluster.reduce_kind {
            ReduceKind::Sum | ReduceKind::Mean => {
                let _ = writeln!(out, "    add.f32 %f0, %f0, {shfl_tmp};");
            }
            ReduceKind::Max => {
                let _ = writeln!(out, "    max.f32 %f0, %f0, {shfl_tmp};");
            }
        }
    }
    if cluster.reduce_kind == ReduceKind::Mean {
        let _ = writeln!(out, "    cvt.rn.f32.u32 {shfl_tmp}, %r1;");
        let _ = writeln!(out, "    div.rn.f32 %f0, %f0, {shfl_tmp};");
    }

    // Lane 0 runs post-reduction scalar epilogue and writes `out[row]`!
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r3, 0;");
    let _ = writeln!(out, "    @%p2 bra L_FR_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd1, %r2, 4;"); // row byte offset
    let _ = writeln!(out, "    mov.f32 %f1, %f0;"); // post node 0 = reduced value!

    let post_in_rd_base = 3 + n_pre_in;
    for (idx, node) in cluster.post_nodes.iter().enumerate().skip(1) {
        let dst = format!("%f{}", 1 + idx);
        emit_fused_op_node_shifted(
            node,
            &dst,
            1,
            tmp_f_base,
            &addr_rd,
            "%rd1",
            "%rd1",
            "%rd1",
            post_in_rd_base,
            out,
        );
    }

    let final_f = format!("%f{}", 1 + cluster.output.local_node);
    if cluster.output.dtype == DType::Bf16 {
        emit_inline_bf16_round(&final_f, out);
    }
    let _ = writeln!(out, "    add.u64 {addr_rd}, %rd{out_rd}, %rd1;");
    let _ = writeln!(out, "    st.global.f32 [{addr_rd}], {final_f};");
    let _ = writeln!(out, "L_FR_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

#[allow(clippy::too_many_arguments)]
fn emit_fused_op_node_shifted(
    node: &FusedOp,
    dst: &str,
    node_f_shift: usize,
    tmp_f_base: usize,
    addr_rd: &str,
    full_off_rd: &str,
    col_off_rd: &str,
    row_off_rd: &str,
    in_rd_base: usize,
    out: &mut String,
) {
    let one_hex = ptx_f32_hex(1.0);
    let neg1_hex = ptx_f32_hex(-1.0);
    let zero_hex = ptx_f32_hex(0.0);
    let p05_hex = ptx_f32_hex(0.5);
    let n05_hex = ptx_f32_hex(-0.5);
    let p3_hex = ptx_f32_hex(3.0);

    match node {
        FusedOp::LoadInput {
            input_idx,
            broadcast,
        } => {
            let base_rd = in_rd_base + input_idx;
            match broadcast {
                BroadcastMode::Scalar => {
                    let _ = writeln!(out, "    ld.global.f32 {dst}, [%rd{base_rd}];");
                }
                BroadcastMode::Full => {
                    let _ = writeln!(out, "    add.u64 {addr_rd}, %rd{base_rd}, {full_off_rd};");
                    let _ = writeln!(out, "    ld.global.f32 {dst}, [{addr_rd}];");
                }
                BroadcastMode::RowLastDim => {
                    let _ = writeln!(out, "    add.u64 {addr_rd}, %rd{base_rd}, {col_off_rd};");
                    let _ = writeln!(out, "    ld.global.f32 {dst}, [{addr_rd}];");
                }
                BroadcastMode::ColRepeatLast => {
                    let _ = writeln!(out, "    add.u64 {addr_rd}, %rd{base_rd}, {row_off_rd};");
                    let _ = writeln!(out, "    ld.global.f32 {dst}, [{addr_rd}];");
                }
            }
        }
        FusedOp::ConstF32(v) => {
            let _ = writeln!(out, "    mov.f32 {dst}, {};", ptx_f32_hex(*v));
        }
        FusedOp::Binary {
            kind,
            lhs,
            rhs,
            round_bf16,
        } => {
            let lf = format!("%f{}", node_f_shift + lhs);
            let rf = format!("%f{}", node_f_shift + rhs);
            match kind {
                BinaryOp::Add => {
                    let _ = writeln!(out, "    add.f32 {dst}, {lf}, {rf};");
                }
                BinaryOp::Sub => {
                    let _ = writeln!(out, "    sub.f32 {dst}, {lf}, {rf};");
                }
                BinaryOp::Mul => {
                    let _ = writeln!(out, "    mul.f32 {dst}, {lf}, {rf};");
                }
                BinaryOp::Div => {
                    let _ = writeln!(out, "    div.rn.f32 {dst}, {lf}, {rf};");
                }
                BinaryOp::EqMask => {
                    let _ = writeln!(out, "    setp.eq.f32 %p3, {lf}, {rf};");
                    let _ = writeln!(out, "    selp.f32 {dst}, {one_hex}, {zero_hex}, %p3;");
                }
            }
            if *round_bf16 {
                emit_inline_bf16_round(dst, out);
            }
        }
        FusedOp::Unary {
            kind,
            input,
            round_bf16,
        } => {
            let xf = format!("%f{}", node_f_shift + input);
            let tmp_f = format!("%f{tmp_f_base}");
            let _ = writeln!(out, "    mov.f32 {dst}, {xf};");
            emit_unary_in_reg(*kind, dst, &tmp_f, "%p3", out);
            if *round_bf16 {
                emit_inline_bf16_round(dst, out);
            }
        }
        FusedOp::RoundBf16 { input } => {
            let xf = format!("%f{}", node_f_shift + input);
            let _ = writeln!(out, "    mov.f32 {dst}, {xf};");
            emit_inline_bf16_round(dst, out);
        }
        FusedOp::QuantizeSte { input, dtype } => {
            let xf = format!("%f{}", node_f_shift + input);
            let tf = format!("%f{tmp_f_base}");
            match dtype {
                DType::T1_58 => {
                    let _ = writeln!(out, "    setp.ge.f32 %p3, {xf}, {p05_hex};");
                    let _ = writeln!(out, "    setp.le.f32 %p4, {xf}, {n05_hex};");
                    let _ = writeln!(out, "    selp.f32 {dst}, {one_hex}, {zero_hex}, %p3;");
                    let _ = writeln!(out, "    selp.f32 {dst}, {neg1_hex}, {dst}, %p4;");
                }
                DType::U2 => {
                    let _ = writeln!(out, "    max.f32 {tf}, {xf}, {zero_hex};");
                    let _ = writeln!(out, "    min.f32 {tf}, {tf}, {p3_hex};");
                    let _ = writeln!(out, "    add.f32 {tf}, {tf}, {p05_hex};");
                    let _ = writeln!(out, "    cvt.rzi.u32.f32 %r8, {tf};");
                    let _ = writeln!(out, "    cvt.rn.f32.u32 {dst}, %r8;");
                }
                DType::F32
                | DType::Bf16
                | DType::Fp8E4m3
                | DType::Fp8E5m2
                | DType::Fp4
                | DType::I32
                | DType::BitPlane { .. }
                | DType::ProceduralWeight { .. } => {
                    let _ = writeln!(out, "    mov.f32 {dst}, {xf};");
                }
            }
        }
    }
}

/// Bit-exact IEEE-754 RNE `f32 -> bf16 -> f32` rounding in registers using `%r8..%r13` and `%p5`.
fn emit_inline_bf16_round(reg_f: &str, out: &mut String) {
    emit_inline_bf16_round_with_base(reg_f, 8, "%p5", out);
}

/// Bit-exact IEEE-754 RNE `f32 -> bf16 -> f32` rounding using 6 scratch regs `%r{base}..%r{base+5}`.
pub(crate) fn emit_inline_bf16_round_with_base(
    reg_f: &str,
    r_base: usize,
    pred: &str,
    out: &mut String,
) {
    let r0 = r_base;
    let r1 = r_base + 1;
    let r2 = r_base + 2;
    let r3 = r_base + 3;
    let r4 = r_base + 4;
    let r5 = r_base + 5;
    let _ = writeln!(out, "    mov.b32 %r{r0}, {reg_f};");
    let _ = writeln!(out, "    and.b32 %r{r1}, %r{r0}, 0x7F800000;");
    let _ = writeln!(out, "    setp.eq.u32 {pred}, %r{r1}, 0x7F800000;");
    let _ = writeln!(out, "    shr.u32 %r{r2}, %r{r0}, 16;");
    let _ = writeln!(out, "    and.b32 %r{r2}, %r{r2}, 1;");
    let _ = writeln!(out, "    add.u32 %r{r3}, %r{r2}, 0x7FFF;");
    let _ = writeln!(out, "    add.u32 %r{r4}, %r{r0}, %r{r3};");
    let _ = writeln!(out, "    and.b32 %r{r4}, %r{r4}, 0xFFFF0000;");
    let _ = writeln!(out, "    and.b32 %r{r5}, %r{r0}, 0xFFFF0000;");
    let _ = writeln!(out, "    selp.u32 %r{r4}, %r{r5}, %r{r4}, {pred};");
    let _ = writeln!(out, "    mov.b32 {reg_f}, %r{r4};");
}
