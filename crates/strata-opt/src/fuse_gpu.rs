//! Milestone 18 — Arbitrary-DAG GPU Subgraph Fusion Planner (`TensorIR` -> `GpuFusionPlan`).
//!
//! Partitions arbitrary compiled `TensorIR` blocks (top-level functions AND bounded `ForLoop`
//! bodies, both forward and `strata-autodiff` backward graphs) into guaranteed cycle-free,
//! maximal vertical + horizontal fusible GPU kernel clusters:
//! - **Multi-input, multi-output elementwise DAG clusters (`FusedElemCluster`)**: fuses
//!   `Binary`, `Unary`, `Fill`, `Cast`, `MoveTier`, inline scalar `Broadcast`, and `t1.58`/`u2`
//!   STE quantize/unpack chains into a single register-resident kernel with ZERO intermediate HBM.
//! - **Fused row-reduction clusters (`FusedRowReduceCluster`)**: fuses an upstream single-use
//!   elementwise chain + last-axis `Reduce { Sum | Max | Mean }` + optional downstream scalar
//!   elementwise epilogue (e.g. `mul(x,x) -> reduce_mean -> add(eps) -> rsqrt`, `sub -> exp ->
//!   reduce_sum -> log`, `sub -> mul -> reduce_mean`) into a single warp-shuffle PTX kernel.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use strata_ir::{
    BinaryOp, BlockId, Function, InstId, Module, Op, Terminator, UnaryOp, ValueId, ValueOrigin,
};
use strata_types::{DType, ReduceKind, Shape, TernaryLayout};

use crate::tc_fusion::{
    BroadcastMode, FusedTcGemmCluster, TcFusionConfig, classify_broadcast, plan_tc_gemm_clusters,
};

/// Maximum external pointer inputs per fused PTX kernel (keeps `.param` footprint compact).
pub const MAX_FUSED_INPUTS: usize = 16;
/// Maximum live-out pointer outputs per fused PTX kernel (prevents register spills in `ptxas`).
pub const MAX_FUSED_OUTPUTS: usize = 8;

/// An external input to a fused cluster, distinguishing full-shape element loads from zero-div
/// scalar, row (`[1, C]`), and column (`[R, 1]`) broadcasts (eliminating standalone broadcast HBM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedInput {
    pub value: ValueId,
    pub broadcast: BroadcastMode,
}

/// One live-out tensor written by a fused cluster to HBM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedOutput {
    pub value: ValueId,
    pub local_node: usize,
    pub dtype: DType,
}

/// Pure register-level SSA operation inside a fused GPU kernel body.
#[derive(Debug, Clone, PartialEq)]
pub enum FusedOp {
    /// Load element from external input `input_idx` using zero-div `broadcast` addressing.
    LoadInput {
        input_idx: usize,
        broadcast: BroadcastMode,
    },
    /// Immediate f32 constant (folded from `Op::Fill` with zero HBM traffic).
    ConstF32(f32),
    /// Binary float op on two local node registers.
    Binary {
        kind: BinaryOp,
        lhs: usize,
        rhs: usize,
        round_bf16: bool,
    },
    /// Unary float op on one local node register.
    Unary {
        kind: UnaryOp,
        input: usize,
        round_bf16: bool,
    },
    /// Bit-exact IEEE-754 RNE `f32 -> bf16 -> f32` rounding in registers.
    RoundBf16 { input: usize },
    /// Straight-Through Estimator (STE) threshold quantize in registers (`t1.58` or `u2`).
    QuantizeSte { input: usize, dtype: DType },
}

/// A verified multi-input, multi-output vertical+horizontal fused elementwise GPU cluster.
#[derive(Debug, Clone, PartialEq)]
pub struct FusedElemCluster {
    pub id: usize,
    pub symbol: String,
    pub shape: Shape,
    pub inputs: Vec<FusedInput>,
    pub nodes: Vec<FusedOp>,
    pub outputs: Vec<FusedOutput>,
    pub fused_insts: Vec<InstId>,
}

/// A verified fused row-reduction GPU cluster (`pre_nodes -> Reduce(last_axis) -> post_nodes`).
#[derive(Debug, Clone, PartialEq)]
pub struct FusedRowReduceCluster {
    pub id: usize,
    pub symbol: String,
    pub pre_shape: Shape,
    pub reduce_kind: ReduceKind,
    pub reduce_axis: usize,
    pub inputs: Vec<FusedInput>,
    pub pre_nodes: Vec<FusedOp>,
    pub reduce_src_node: usize,
    /// Post-reduction scalar ops where local node `0` is the reduced scalar value.
    pub post_nodes: Vec<FusedOp>,
    pub post_inputs: Vec<FusedInput>,
    pub output: FusedOutput,
    pub fused_insts: Vec<InstId>,
}

/// A fused 2D `MatMul` kernel that absorbs upstream 2D `Transpose`s (`TN`/`NT`/`TT`) and/or a
/// downstream single-use `Add(acc, mm)` residual/gradient-accumulation epilogue into one launch.
#[derive(Debug, Clone, PartialEq)]
pub struct FusedGemmCluster {
    pub lhs: ValueId,
    pub rhs: ValueId,
    pub trans_a: bool,
    pub trans_b: bool,
    pub acc: Option<ValueId>,
    pub output: ValueId,
    pub out_dtype: DType,
    pub fused_insts: Vec<InstId>,
}

/// One scheduled execution step in a fused block plan (strictly topologically ordered).
#[derive(Debug, Clone, PartialEq)]
pub enum ExecStep {
    /// Execute a single unfused `TensorIR` instruction natively on GPU.
    Single(InstId),
    /// Launch a bespoke fused elementwise DAG PTX kernel (1 launch for `fused_insts.len()` ops!).
    FusedElem(usize),
    /// Launch a bespoke fused row-reduction PTX kernel (`pre -> reduce -> post` in 1 launch!).
    FusedRowReduce(usize),
    /// Launch a fused 2D transposed-input / accumulate-epilogue FP32 GEMM kernel.
    FusedGemm(usize),
    /// Launch a compiler-synthesized M39 Tensor Core (`ldmatrix.x4` + `mma.sync`) prologue+epilogue kernel!
    FusedTcGemm(usize),
}

/// Complete cycle-free fusion plan for one linear instruction block (function entry or loop body).
#[derive(Debug, Clone, PartialEq)]
pub struct BlockFusionPlan {
    pub steps: Vec<ExecStep>,
    pub elem_clusters: Vec<FusedElemCluster>,
    pub reduce_clusters: Vec<FusedRowReduceCluster>,
    pub gemm_clusters: Vec<FusedGemmCluster>,
    pub tc_gemm_clusters: Vec<FusedTcGemmCluster>,
    pub unfused_op_count: usize,
    pub fused_op_count: usize,
    pub eliminated_intermediates: usize,
}

/// Fusion plans for every instruction list inside a function (entry block + nested `ForLoop`s).
#[derive(Debug, Clone, PartialEq)]
pub struct FunctionFusionPlan {
    pub fn_name: String,
    pub entry: BlockFusionPlan,
    /// Map from `ForLoop` `InstId` -> fusion plan for that loop's `body.insts`.
    pub loop_bodies: BTreeMap<InstId, BlockFusionPlan>,
}

impl FunctionFusionPlan {
    #[must_use]
    pub fn all_elem_clusters(&self) -> Vec<&FusedElemCluster> {
        let mut out: Vec<&FusedElemCluster> = self.entry.elem_clusters.iter().collect();
        for lp in self.loop_bodies.values() {
            out.extend(lp.elem_clusters.iter());
        }
        out
    }

    #[must_use]
    pub fn all_reduce_clusters(&self) -> Vec<&FusedRowReduceCluster> {
        let mut out: Vec<&FusedRowReduceCluster> = self.entry.reduce_clusters.iter().collect();
        for lp in self.loop_bodies.values() {
            out.extend(lp.reduce_clusters.iter());
        }
        out
    }

    #[must_use]
    pub fn all_gemm_clusters(&self) -> Vec<&FusedGemmCluster> {
        let mut out: Vec<&FusedGemmCluster> = self.entry.gemm_clusters.iter().collect();
        for lp in self.loop_bodies.values() {
            out.extend(lp.gemm_clusters.iter());
        }
        out
    }

    #[must_use]
    pub fn all_tc_gemm_clusters(&self) -> Vec<&FusedTcGemmCluster> {
        let mut out: Vec<&FusedTcGemmCluster> = self.entry.tc_gemm_clusters.iter().collect();
        for lp in self.loop_bodies.values() {
            out.extend(lp.tc_gemm_clusters.iter());
        }
        out
    }
}

/// Build verified cycle-free GPU fusion plans for every function in `module` (default `AutoBf16` TC policy).
pub fn plan_module_gpu_fusion(
    module: &Module,
) -> Result<BTreeMap<String, FunctionFusionPlan>, String> {
    plan_module_gpu_fusion_with_config(module, &TcFusionConfig::default())
}

/// Build verified cycle-free GPU fusion plans for every function in `module` under an explicit
/// Milestone 39 `TcFusionConfig` (controlling Tensor Core lowering & live `SiliconSpec` superopt).
pub fn plan_module_gpu_fusion_with_config(
    module: &Module,
    cfg: &TcFusionConfig,
) -> Result<BTreeMap<String, FunctionFusionPlan>, String> {
    strata_ir::verify(module).map_err(|errs| {
        errs.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ")
    })?;
    let mut plans = BTreeMap::new();
    let mut next_cluster_id = 0_usize;
    for (_, func) in module.functions.iter() {
        let plan = plan_function_gpu_fusion(module, func, cfg, &mut next_cluster_id)?;
        plans.insert(func.name.clone(), plan);
    }
    Ok(plans)
}

fn plan_function_gpu_fusion(
    module: &Module,
    func: &Function,
    cfg: &TcFusionConfig,
    next_cluster_id: &mut usize,
) -> Result<FunctionFusionPlan, String> {
    let entry = func
        .blocks
        .get(BlockId(0))
        .ok_or_else(|| format!("function `{}` missing entry block", func.name))?;
    let mut external_live = HashSet::new();
    let Terminator::Return(ret_id) = entry.terminator;
    external_live.insert(ret_id);

    let entry_plan = plan_block_fusion(
        module,
        func,
        &entry.insts,
        &external_live,
        cfg,
        next_cluster_id,
        &func.name,
    );

    let mut loop_bodies = BTreeMap::new();
    collect_loop_plans(
        module,
        func,
        &entry.insts,
        cfg,
        next_cluster_id,
        &mut loop_bodies,
    );

    Ok(FunctionFusionPlan {
        fn_name: func.name.clone(),
        entry: entry_plan,
        loop_bodies,
    })
}

fn collect_loop_plans(
    module: &Module,
    func: &Function,
    insts: &[InstId],
    cfg: &TcFusionConfig,
    next_cluster_id: &mut usize,
    out: &mut BTreeMap<InstId, BlockFusionPlan>,
) {
    for &iid in insts {
        let Some(inst) = func.insts.get(iid) else {
            continue;
        };
        if let Op::ForLoop { body, .. } = &inst.op {
            let mut yield_live = HashSet::new();
            for &yv in &body.yield_values {
                yield_live.insert(yv);
            }
            let tag = format!("{}_loop{}", func.name, iid.0);
            let plan = plan_block_fusion(
                module,
                func,
                &body.insts,
                &yield_live,
                cfg,
                next_cluster_id,
                &tag,
            );
            out.insert(iid, plan);
            collect_loop_plans(module, func, &body.insts, cfg, next_cluster_id, out);
        }
    }
}

pub(crate) fn value_tensor_info<'a>(
    module: &'a Module,
    func: &'a Function,
    vid: ValueId,
) -> Option<(DType, &'a Shape)> {
    let vdef = func.values.get(vid)?;
    let tty = module.value_type_of(vdef.ty)?.as_tensor()?;
    Some((tty.dtype, &tty.shape))
}

fn is_scalar_shape(shape: &Shape) -> bool {
    shape
        .dims()
        .iter()
        .all(|d| matches!(d, strata_types::DimExpr::Const(1)))
}

pub(crate) fn op_operands(op: &Op) -> Vec<ValueId> {
    match op {
        Op::ConstTensor { .. } | Op::Fill { .. } => vec![],
        Op::MoveTier { src, .. } => vec![*src],
        Op::MatMul { lhs, rhs }
        | Op::Binary { lhs, rhs, .. }
        | Op::Concat { lhs, rhs, .. }
        | Op::GroupedMatMul { lhs, rhs } => vec![*lhs, *rhs],
        Op::Unary { input, .. }
        | Op::Reduce { input, .. }
        | Op::Broadcast { input, .. }
        | Op::Reshape { input, .. }
        | Op::Transpose { input, .. }
        | Op::Slice { input, .. }
        | Op::Cast { input, .. }
        | Op::UnpackT158 { input, .. }
        | Op::PackT158 { input }
        | Op::PackT158Layout { input, .. }
        | Op::UnpackSubByte { input, .. }
        | Op::PackSubByte { input, .. }
        | Op::Collective { input, .. }
        | Op::Fwht { input, .. } => vec![*input],
        Op::Gather { src, indices, .. } => vec![*src, *indices],
        Op::ScatterAdd {
            dst, indices, src, ..
        } => vec![*dst, *indices, *src],
        Op::RouteTopK { logits, .. } => vec![*logits],
        Op::JaggedGather { src, route, .. } | Op::JaggedScatterAdd { src, route, .. } => {
            vec![*src, *route]
        }
        Op::GroupedMatMulGradW { lhs, grad_out } => vec![*lhs, *grad_out],
        Op::RouteTopKGrad {
            routed_out,
            grad_y,
            route,
        } => vec![*routed_out, *grad_y, *route],
        Op::JaggedFill { like, .. } => vec![*like],
        Op::MakeTuple { elements } => elements.clone(),
        Op::TupleGet { tuple, .. } => vec![*tuple],
        Op::ForLoop { init_args, .. } => init_args.clone(),
        Op::Call { args, .. } => args.clone(),
    }
}

/// Collect ALL values read inside a nested `ForLoop` body that originate outside the loop body.
pub(crate) fn collect_all_uses_in_inst(func: &Function, iid: InstId, out: &mut Vec<ValueId>) {
    let Some(inst) = func.insts.get(iid) else {
        return;
    };
    out.extend(op_operands(&inst.op));
    if let Op::ForLoop { body, .. } = &inst.op {
        for &bi in &body.insts {
            collect_all_uses_in_inst(func, bi, out);
        }
        out.extend(body.yield_values.iter().copied());
    }
}

/// Check if an instruction can participate in a register-resident `FusedElemCluster`.
fn fusible_elem_shape(module: &Module, func: &Function, iid: InstId) -> Option<Shape> {
    let inst = func.insts.get(iid)?;
    let (res_dt, res_shape) = value_tensor_info(module, func, inst.result)?;
    match &inst.op {
        Op::Binary { lhs, rhs, .. } => {
            let (ld, ls) = value_tensor_info(module, func, *lhs)?;
            let (rd, rs) = value_tensor_info(module, func, *rhs)?;
            if matches!(ld, DType::F32 | DType::Bf16)
                && matches!(rd, DType::F32 | DType::Bf16)
                && ls == rs
                && ls == res_shape
            {
                Some(res_shape.clone())
            } else {
                None
            }
        }
        Op::Unary { input, .. } => {
            let (id, is) = value_tensor_info(module, func, *input)?;
            if matches!(id, DType::F32 | DType::Bf16) && is == res_shape {
                Some(res_shape.clone())
            } else {
                None
            }
        }
        Op::Fill { .. } => {
            if matches!(res_dt, DType::F32 | DType::Bf16) {
                Some(res_shape.clone())
            } else {
                None
            }
        }
        Op::Cast { input, target } => {
            let (id, is) = value_tensor_info(module, func, *input)?;
            if matches!(id, DType::F32 | DType::Bf16)
                && matches!(target, DType::F32 | DType::Bf16)
                && is == res_shape
            {
                Some(res_shape.clone())
            } else {
                None
            }
        }
        Op::Broadcast { input, .. } => {
            let (id, is) = value_tensor_info(module, func, *input)?;
            // Inline scalar, row-last-dim (`[1, C]`), and col-repeat-last (`[R, 1]`) broadcasts
            // directly into fused elementwise & row-reduce kernels with zero broadcast HBM!
            if matches!(id, DType::F32 | DType::Bf16) && classify_broadcast(is, res_shape).is_some()
            {
                Some(res_shape.clone())
            } else {
                None
            }
        }
        Op::MoveTier { src, .. } => {
            let (id, is) = value_tensor_info(module, func, *src)?;
            if matches!(id, DType::F32 | DType::Bf16) && is == res_shape {
                Some(res_shape.clone())
            } else {
                None
            }
        }
        Op::PackT158 { input }
        | Op::PackT158Layout {
            input,
            layout:
                TernaryLayout::Radix3x5 | TernaryLayout::TwoBitFast | TernaryLayout::BitcosSparse,
        } => {
            let (id, is) = value_tensor_info(module, func, *input)?;
            if matches!(id, DType::F32 | DType::Bf16) && is == res_shape {
                Some(res_shape.clone())
            } else {
                None
            }
        }
        Op::PackSubByte { input, target } => {
            let (id, is) = value_tensor_info(module, func, *input)?;
            if matches!(id, DType::F32 | DType::Bf16)
                && matches!(target, DType::T1_58 | DType::U2)
                && is == res_shape
            {
                Some(res_shape.clone())
            } else {
                None
            }
        }
        Op::UnpackT158 { input, target } | Op::UnpackSubByte { input, target } => {
            let (id, is) = value_tensor_info(module, func, *input)?;
            // Only fuse unpack if its producer is an in-block Pack (STE pattern!), keeping
            // external packed `t1.58` weights eligible for M9 Radix3x5 matmul fusion!
            if matches!(id, DType::T1_58 | DType::U2)
                && matches!(target, DType::F32 | DType::Bf16)
                && is == res_shape
            {
                let prod_inst = func.values.get(*input).and_then(|v| match v.origin {
                    ValueOrigin::Inst(i) => Some(i),
                    ValueOrigin::Param(_) | ValueOrigin::LoopParam(_) => None,
                });
                if let Some(pi) = prod_inst
                    && let Some(p_op) = func.insts.get(pi).map(|i| &i.op)
                    && matches!(
                        p_op,
                        Op::PackT158 { .. }
                            | Op::PackT158Layout { .. }
                            | Op::PackSubByte { .. }
                            | Op::MoveTier { .. }
                    )
                {
                    return Some(res_shape.clone());
                }
            }
            None
        }
        Op::ConstTensor { .. }
        | Op::MatMul { .. }
        | Op::Reduce { .. }
        | Op::Reshape { .. }
        | Op::Transpose { .. }
        | Op::Slice { .. }
        | Op::Concat { .. }
        | Op::Gather { .. }
        | Op::ScatterAdd { .. }
        | Op::RouteTopK { .. }
        | Op::JaggedGather { .. }
        | Op::GroupedMatMul { .. }
        | Op::GroupedMatMulGradW { .. }
        | Op::JaggedScatterAdd { .. }
        | Op::RouteTopKGrad { .. }
        | Op::JaggedFill { .. }
        | Op::Collective { .. }
        | Op::Fwht { .. }
        | Op::MakeTuple { .. }
        | Op::TupleGet { .. }
        | Op::ForLoop { .. }
        | Op::Call { .. } => None,
    }
}

fn is_meaningful_compute(op: &Op) -> bool {
    matches!(
        op,
        Op::Binary { .. }
            | Op::Unary { .. }
            | Op::Cast { .. }
            | Op::Broadcast { .. }
            | Op::PackT158 { .. }
            | Op::PackT158Layout { .. }
            | Op::PackSubByte { .. }
    )
}

struct DraftGroup {
    shape: Shape,
    positions: Vec<usize>,
    defined_vals: HashSet<ValueId>,
    sealed: bool,
}

fn plan_block_fusion(
    module: &Module,
    func: &Function,
    insts: &[InstId],
    external_live: &HashSet<ValueId>,
    cfg: &TcFusionConfig,
    next_cluster_id: &mut usize,
    symbol_prefix: &str,
) -> BlockFusionPlan {
    // 1. Build value -> block position map and total use counts inside & outside block.
    let mut val_to_pos: HashMap<ValueId, usize> = HashMap::new();
    let mut total_uses: HashMap<ValueId, usize> = HashMap::new();
    for (pos, &iid) in insts.iter().enumerate() {
        if let Some(inst) = func.insts.get(iid) {
            val_to_pos.insert(inst.result, pos);
        }
        let mut uses = Vec::new();
        collect_all_uses_in_inst(func, iid, &mut uses);
        for u in uses {
            *total_uses.entry(u).or_insert(0) += 1;
        }
    }
    for &ev in external_live {
        *total_uses.entry(ev).or_insert(0) += 1;
    }

    // Track if a MoveTier chain comes from a packed T1_58 ConstTensor/Param (keep out of elem fusion
    // so MatMul still hits M9 Radix3x5 directly!).
    let mut is_external_packed_t158: HashSet<ValueId> = HashSet::new();
    for (vid, vdef) in func.values.iter() {
        if let Some(tty) = module.value_type_of(vdef.ty).and_then(|v| v.as_tensor())
            && tty.dtype == DType::T1_58
        {
            let def_inst = match vdef.origin {
                ValueOrigin::Inst(i) => func.insts.get(i),
                ValueOrigin::Param(_) | ValueOrigin::LoopParam(_) => None,
            };
            match def_inst {
                None => {
                    is_external_packed_t158.insert(vid);
                }
                Some(inst) => match &inst.op {
                    Op::ConstTensor { .. } => {
                        is_external_packed_t158.insert(vid);
                    }
                    Op::MoveTier { src, .. } if is_external_packed_t158.contains(src) => {
                        is_external_packed_t158.insert(vid);
                    }
                    _ => {}
                },
            }
        }
    }

    // 1.4. M39 Compiler-Synthesized Tensor Core (`ldmatrix.x4` + `mma.sync`) Prologue+Epilogue Fusion!
    let tc_plan = plan_tc_gemm_clusters(
        module,
        func,
        insts,
        &val_to_pos,
        &total_uses,
        external_live,
        &is_external_packed_t158,
        cfg,
        next_cluster_id,
        symbol_prefix,
    );
    let tc_gemm_clusters = tc_plan.tc_clusters;
    let pos_to_tc_cluster = tc_plan.pos_to_tc_cluster;
    let absorbed_by_tc = tc_plan.absorbed_positions;
    let dead_tc_prologues = tc_plan.dead_prologue_positions;

    // 1.5. Fused 2D FP32 GEMM + upstream Transpose (`TN`/`NT`/`TT`) + downstream `Add(acc, mm)` epilogue!
    // Runs on remaining non-TC 2D MatMuls (exact FP32 mode).
    let mut gemm_clusters: Vec<FusedGemmCluster> = Vec::new();
    let mut pos_to_gemm_cluster: Vec<Option<usize>> = vec![None; insts.len()];
    let mut absorbed_by_gemm: HashSet<usize> = HashSet::new();
    let mut transpose_absorbed_uses: HashMap<usize, usize> = HashMap::new();
    let mut dead_transposes: HashSet<usize> = HashSet::new();

    for (pos, &iid) in insts.iter().enumerate() {
        if absorbed_by_tc.contains(&pos) || dead_tc_prologues.contains(&pos) {
            continue;
        }
        let Some(inst) = func.insts.get(iid) else {
            continue;
        };
        let Op::MatMul { lhs, rhs } = &inst.op else {
            continue;
        };
        let Some((res_dt, res_shape)) = value_tensor_info(module, func, inst.result) else {
            continue;
        };
        if !matches!(res_dt, DType::F32 | DType::Bf16) || res_shape.dims().len() != 2 {
            continue;
        }
        // Keep external packed t1.58 weights on the M9 Radix3x5 fast path.
        let rhs_is_ext_t158 = func
            .values
            .get(*rhs)
            .and_then(|v| match v.origin {
                ValueOrigin::Inst(i) => func.insts.get(i),
                ValueOrigin::Param(_) | ValueOrigin::LoopParam(_) => None,
            })
            .is_some_and(|ri| match &ri.op {
                Op::UnpackT158 { input, .. } => is_external_packed_t158.contains(input),
                _ => false,
            });
        if rhs_is_ext_t158 {
            continue;
        }

        let mut actual_lhs = *lhs;
        let mut trans_a = false;
        let mut t_a_pos: Option<usize> = None;
        if let Some(&lp) = val_to_pos.get(lhs)
            && let Some(li) = func.insts.get(insts[lp])
            && let Op::Transpose { input, dim0, dim1 } = &li.op
            && dim0 != dim1
            && value_tensor_info(module, func, *input)
                .is_some_and(|(d, s)| matches!(d, DType::F32 | DType::Bf16) && s.dims().len() == 2)
        {
            actual_lhs = *input;
            trans_a = true;
            t_a_pos = Some(lp);
        }

        let mut actual_rhs = *rhs;
        let mut trans_b = false;
        let mut t_b_pos: Option<usize> = None;
        if let Some(&rp) = val_to_pos.get(rhs)
            && let Some(ri) = func.insts.get(insts[rp])
            && let Op::Transpose { input, dim0, dim1 } = &ri.op
            && dim0 != dim1
            && value_tensor_info(module, func, *input)
                .is_some_and(|(d, s)| matches!(d, DType::F32 | DType::Bf16) && s.dims().len() == 2)
        {
            actual_rhs = *input;
            trans_b = true;
            t_b_pos = Some(rp);
        }

        // Check for a single-use downstream `Add(acc, mm)` where `acc` is ready BEFORE `pos`.
        let mut acc: Option<ValueId> = None;
        let mut output = inst.result;
        let mut out_dtype = res_dt;
        let mut add_pos_opt: Option<usize> = None;
        if total_uses.get(&inst.result).copied().unwrap_or(0) == 1
            && !external_live.contains(&inst.result)
            && let Some(ap) = (pos + 1..insts.len()).find(|&p| {
                !absorbed_by_gemm.contains(&p)
                    && !absorbed_by_tc.contains(&p)
                    && !dead_tc_prologues.contains(&p)
                    && func
                        .insts
                        .get(insts[p])
                        .is_some_and(|ai| op_operands(&ai.op).contains(&inst.result))
            })
            && let Some(ai) = func.insts.get(insts[ap])
            && let Op::Binary {
                kind: BinaryOp::Add,
                lhs: al,
                rhs: ar,
            } = &ai.op
            && let Some((adt, ash)) = value_tensor_info(module, func, ai.result)
            && matches!(adt, DType::F32 | DType::Bf16)
            && ash == res_shape
        {
            let other = if *al == inst.result { *ar } else { *al };
            let other_ready = val_to_pos.get(&other).is_none_or(|&op_p| op_p < pos);
            if other_ready && other != inst.result {
                acc = Some(other);
                output = ai.result;
                out_dtype = adt;
                add_pos_opt = Some(ap);
            }
        }

        if trans_a || trans_b || acc.is_some() {
            if let Some(tp) = t_a_pos {
                *transpose_absorbed_uses.entry(tp).or_insert(0) += 1;
            }
            if let Some(tp) = t_b_pos {
                *transpose_absorbed_uses.entry(tp).or_insert(0) += 1;
            }
            let gc_idx = gemm_clusters.len();
            let mut fused_insts = vec![iid];
            absorbed_by_gemm.insert(pos);
            pos_to_gemm_cluster[pos] = Some(gc_idx);
            if let Some(ap) = add_pos_opt {
                fused_insts.push(insts[ap]);
                absorbed_by_gemm.insert(ap);
                pos_to_gemm_cluster[ap] = Some(gc_idx);
            }
            gemm_clusters.push(FusedGemmCluster {
                lhs: actual_lhs,
                rhs: actual_rhs,
                trans_a,
                trans_b,
                acc,
                output,
                out_dtype,
                fused_insts,
            });
        }
    }

    for (&tp, &absorbed_cnt) in &transpose_absorbed_uses {
        if let Some(ti) = func.insts.get(insts[tp])
            && !external_live.contains(&ti.result)
            && total_uses.get(&ti.result).copied().unwrap_or(0) == absorbed_cnt
        {
            dead_transposes.insert(tp);
        }
    }

    // Any value directly referenced as a rewritten root by a TC/GEMM cluster MUST be treated as
    // externally live by downstream elementwise & row-reduce clusters (so MoveTier/Transpose
    // fusion inside an ElemCluster never hides a root value that a TC cluster reads directly!).
    let mut cluster_external_live = external_live.clone();
    for tc in &tc_gemm_clusters {
        cluster_external_live.insert(tc.lhs);
        cluster_external_live.insert(tc.rhs);
        for ei in &tc.epilogue_inputs {
            cluster_external_live.insert(ei.value);
        }
    }
    for gc in &gemm_clusters {
        cluster_external_live.insert(gc.lhs);
        cluster_external_live.insert(gc.rhs);
        if let Some(a) = gc.acc {
            cluster_external_live.insert(a);
        }
    }

    // 2. Cycle-free greedy maximal DAG partitioning:
    // Maintain open groups; any non-fusible or different-shape consumer SEALS groups it touches,
    // and `indirect_groups[pos]` tracks groups reachable through a non-group barrier so merging
    // NEVER introduces a cycle in the quotient DAG!
    let mut groups: Vec<DraftGroup> = Vec::new();
    let mut pos_to_group: Vec<Option<usize>> = vec![None; insts.len()];
    let mut indirect_groups: Vec<HashSet<usize>> = vec![HashSet::new(); insts.len()];

    for (pos, &iid) in insts.iter().enumerate() {
        let Some(inst) = func.insts.get(iid) else {
            continue;
        };
        let mut uses = Vec::new();
        collect_all_uses_in_inst(func, iid, &mut uses);

        // Compute direct & indirect group dependencies of this instruction.
        let mut direct_dep_groups = BTreeSet::new();
        let mut ind_deps = HashSet::new();
        for &u in &uses {
            if let Some(&upos) = val_to_pos.get(&u) {
                if let Some(gid) = pos_to_group[upos] {
                    direct_dep_groups.insert(gid);
                }
                ind_deps.extend(indirect_groups[upos].iter().copied());
            }
        }

        // Check if this instruction is elementwise-fusible (excluding packed external t1.58 and GEMM/TC-absorbed ops).
        let cand_shape = if absorbed_by_tc.contains(&pos)
            || dead_tc_prologues.contains(&pos)
            || absorbed_by_gemm.contains(&pos)
            || dead_transposes.contains(&pos)
            || is_external_packed_t158.contains(&inst.result)
            || uses.iter().any(|u| is_external_packed_t158.contains(u))
        {
            None
        } else {
            fusible_elem_shape(module, func, iid)
        };

        let Some(shape) = cand_shape else {
            // Non-fusible barrier: seal every group it depends on and propagate indirect deps.
            for &gid in &direct_dep_groups {
                groups[gid].sealed = true;
                ind_deps.insert(gid);
            }
            indirect_groups[pos] = ind_deps;
            continue;
        };

        // Find all open, unsealed, same-shape groups that are NOT in `ind_deps` (cycle-safe!).
        let mut mergeable: Vec<usize> = direct_dep_groups
            .iter()
            .copied()
            .filter(|&gid| {
                !groups[gid].sealed && groups[gid].shape == shape && !ind_deps.contains(&gid)
            })
            .collect();

        // Horizontal fusion: if this op has no same-shape direct parent (e.g., sibling op in RoPE
        // or AdamW), also attach to the most recent open unsealed group of the SAME shape if it
        // shares an input operand (or is a Fill) and won't create a cycle or exceed I/O caps!
        if mergeable.is_empty() && !matches!(inst.op, Op::MoveTier { .. }) {
            let my_inputs: HashSet<ValueId> = uses.iter().copied().collect();
            for (gid, g) in groups.iter().enumerate().rev() {
                if g.sealed || g.shape != shape || ind_deps.contains(&gid) {
                    continue;
                }
                let shares_input = g.positions.iter().any(|&p| {
                    func.insts
                        .get(insts[p])
                        .is_some_and(|gi| op_operands(&gi.op).iter().any(|v| my_inputs.contains(v)))
                });
                if shares_input && g.positions.len() < 48 {
                    mergeable.push(gid);
                    break;
                }
            }
        }

        // Seal any different-shape direct parent groups and mark them as indirect dependencies!
        for &gid in &direct_dep_groups {
            if !mergeable.contains(&gid) {
                groups[gid].sealed = true;
                ind_deps.insert(gid);
            }
        }

        // Check pairwise cycle safety + I/O limits when merging multiple groups.
        let chosen_gid = if let Some(&primary) = mergeable.first() {
            // Try merging secondary groups into `primary` if cycle-safe and within limits.
            let mut merged_positions = groups[primary].positions.clone();
            let mut extra_gids = Vec::new();
            for &other in mergeable.iter().skip(1) {
                let primary_ind_other = groups[primary]
                    .positions
                    .iter()
                    .any(|&p| indirect_groups[p].contains(&other));
                let other_ind_primary = groups[other]
                    .positions
                    .iter()
                    .any(|&p| indirect_groups[p].contains(&primary));
                if !primary_ind_other
                    && !other_ind_primary
                    && merged_positions.len() + groups[other].positions.len() < 64
                {
                    merged_positions.extend(groups[other].positions.iter().copied());
                    extra_gids.push(other);
                } else {
                    groups[other].sealed = true;
                    ind_deps.insert(other);
                }
            }
            merged_positions.push(pos);
            merged_positions.sort_unstable();
            if can_fit_io_limits(
                module,
                func,
                insts,
                &merged_positions,
                &cluster_external_live,
            ) {
                for other in extra_gids {
                    let old_pos = std::mem::take(&mut groups[other].positions);
                    let old_defs = std::mem::take(&mut groups[other].defined_vals);
                    groups[other].sealed = true;
                    for p in old_pos {
                        pos_to_group[p] = Some(primary);
                        groups[primary].positions.push(p);
                    }
                    groups[primary].defined_vals.extend(old_defs);
                    // Rewrite indirect refs pointing to `other` -> `primary`.
                    for s in &mut indirect_groups {
                        if s.remove(&other) {
                            s.insert(primary);
                        }
                    }
                }
                groups[primary].positions.push(pos);
                groups[primary].positions.sort_unstable();
                groups[primary].defined_vals.insert(inst.result);
                primary
            } else {
                // Exceeded input/output limits -> seal parents and open a fresh group.
                for &gid in &mergeable {
                    groups[gid].sealed = true;
                    ind_deps.insert(gid);
                }
                let gid = groups.len();
                let mut defs = HashSet::new();
                defs.insert(inst.result);
                groups.push(DraftGroup {
                    shape,
                    positions: vec![pos],
                    defined_vals: defs,
                    sealed: false,
                });
                gid
            }
        } else {
            let gid = groups.len();
            let mut defs = HashSet::new();
            defs.insert(inst.result);
            groups.push(DraftGroup {
                shape,
                positions: vec![pos],
                defined_vals: defs,
                sealed: false,
            });
            gid
        };

        pos_to_group[pos] = Some(chosen_gid);
        indirect_groups[pos] = ind_deps;
    }

    // 3. Opportunistically upgrade single-consumer `elem_group -> last-axis Reduce -> post_elem`
    //    into `FusedRowReduceCluster`!
    let mut absorbed_by_reduce: HashSet<usize> = HashSet::new();
    let mut reduce_clusters: Vec<FusedRowReduceCluster> = Vec::new();
    let mut pos_to_reduce_cluster: HashMap<usize, usize> = HashMap::new();

    for (pos, &iid) in insts.iter().enumerate() {
        let Some(inst) = func.insts.get(iid) else {
            continue;
        };
        let Op::Reduce { kind, input, axis } = &inst.op else {
            continue;
        };
        let Some((in_dt, in_shape)) = value_tensor_info(module, func, *input) else {
            continue;
        };
        // Last-axis row reduction only (`axis + 1 == rank`) so warp-shuffle reduction applies cleanly!
        if !matches!(in_dt, DType::F32 | DType::Bf16) || *axis + 1 != in_shape.dims().len() {
            continue;
        }
        // Check if `input` was produced by an elem group whose ONLY external output is `input`!
        let mut pre_positions: Vec<usize> = Vec::new();
        if let Some(&in_pos) = val_to_pos.get(input)
            && let Some(gid) = pos_to_group[in_pos]
            && !absorbed_by_reduce.contains(&in_pos)
        {
            let g_pos = &groups[gid].positions;
            let live_outs = compute_group_live_outs(func, insts, g_pos, &cluster_external_live);
            if live_outs.len() == 1
                && live_outs[0] == *input
                && total_uses.get(input).copied().unwrap_or(0) == 1
                && g_pos.iter().all(|&p| p < pos)
            {
                pre_positions = g_pos.clone();
            }
        }

        // Check for immediate downstream single-use post-reduction scalar ops (`add(eps) -> rsqrt`, `log`, `neg`)!
        let mut post_positions: Vec<usize> = Vec::new();
        let mut cur_val = inst.result;
        let mut cur_pos = pos;
        let red_shape = value_tensor_info(module, func, inst.result)
            .map(|(_, s)| s.clone())
            .unwrap_or_else(|| in_shape.clone());
        while total_uses.get(&cur_val).copied().unwrap_or(0) == 1
            && !external_live.contains(&cur_val)
        {
            let Some(next_pos) = (cur_pos + 1..insts.len()).find(|&p| {
                func.insts
                    .get(insts[p])
                    .is_some_and(|ni| op_operands(&ni.op).contains(&cur_val))
            }) else {
                break;
            };
            // Stop if any instruction between `cur_pos` and `next_pos` depends on `cur_val` or
            // if `next_pos` isn't a pure unary or binary-with-Fill/scalar op of the exact reduced shape!
            let Some(next_inst) = func.insts.get(insts[next_pos]) else {
                break;
            };
            let ok_post = match &next_inst.op {
                Op::Unary { input: u, .. } => *u == cur_val,
                Op::Binary { lhs, rhs, .. } => {
                    let other = if *lhs == cur_val { *rhs } else { *lhs };
                    // Only absorb if `other` is defined before `pos` or is an in-place Fill right before!
                    val_to_pos.get(&other).is_none_or(|&op_p| op_p < pos)
                        || val_to_pos.get(&other).is_some_and(|&op_p| {
                            matches!(
                                func.insts.get(insts[op_p]).map(|i| &i.op),
                                Some(Op::Fill { .. })
                            )
                        })
                }
                _ => false,
            };
            let same_shape = value_tensor_info(module, func, next_inst.result)
                .is_some_and(|(_, s)| *s == red_shape);
            if !ok_post
                || !same_shape
                || next_pos != cur_pos + 1
                    && !(next_pos == cur_pos + 2
                        && matches!(
                            func.insts.get(insts[cur_pos + 1]).map(|i| &i.op),
                            Some(Op::Fill { .. })
                        ))
            {
                break;
            }
            if next_pos == cur_pos + 2 {
                post_positions.push(cur_pos + 1);
            }
            post_positions.push(next_pos);
            cur_val = next_inst.result;
            cur_pos = next_pos;
        }

        if pre_positions.is_empty() && post_positions.is_empty() {
            continue;
        }
        // Ensure no post_position was already in an elem group with other unabsorbed live-outs.
        let post_conflict = post_positions.iter().any(|&p| {
            absorbed_by_reduce.contains(&p)
                || pos_to_group[p].is_some_and(|gid| {
                    groups[gid]
                        .positions
                        .iter()
                        .any(|&gp| !post_positions.contains(&gp) && !pre_positions.contains(&gp))
                })
        });
        if post_conflict {
            post_positions.clear();
            if pre_positions.is_empty() {
                continue;
            }
        }

        if let Some(rc) = build_row_reduce_cluster(
            module,
            func,
            insts,
            &pre_positions,
            pos,
            &post_positions,
            *kind,
            *axis,
            in_shape,
            next_cluster_id,
            symbol_prefix,
        ) {
            let rc_idx = reduce_clusters.len();
            for &p in &pre_positions {
                absorbed_by_reduce.insert(p);
                pos_to_group[p] = None;
            }
            absorbed_by_reduce.insert(pos);
            for &p in &post_positions {
                absorbed_by_reduce.insert(p);
                pos_to_group[p] = None;
            }
            let emit_pos = post_positions.last().copied().unwrap_or(pos);
            pos_to_reduce_cluster.insert(emit_pos, rc_idx);
            reduce_clusters.push(rc);
        }
    }

    // 4. Materialize valid multi-op `FusedElemCluster`s (skip trivial 1-op groups).
    let mut elem_clusters: Vec<FusedElemCluster> = Vec::new();
    let mut group_to_elem_idx: HashMap<usize, usize> = HashMap::new();
    let mut absorbed_by_elem: HashSet<usize> = HashSet::new();

    for (gid, g) in groups.iter().enumerate() {
        let active_pos: Vec<usize> = g
            .positions
            .iter()
            .copied()
            .filter(|p| !absorbed_by_reduce.contains(p))
            .collect();
        let compute_cnt = active_pos
            .iter()
            .filter(|&&p| {
                func.insts
                    .get(insts[p])
                    .is_some_and(|i| is_meaningful_compute(&i.op))
            })
            .count();
        if active_pos.len() < 2 || compute_cnt == 0 {
            continue;
        }
        if let Some(cluster) = build_elem_cluster(
            module,
            func,
            insts,
            &active_pos,
            &g.shape,
            &cluster_external_live,
            next_cluster_id,
            symbol_prefix,
        ) {
            let ec_idx = elem_clusters.len();
            for &p in &active_pos {
                absorbed_by_elem.insert(p);
            }
            group_to_elem_idx.insert(gid, ec_idx);
            elem_clusters.push(cluster);
        }
    }

    // 5. Emit the final strictly-topological `Vec<ExecStep>` via Kahn's algorithm on the quotient DAG!
    // Every unabsorbed position is a node; every elem/reduce/gemm cluster is a single merged node.
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum QNode {
        Single(usize),
        Elem(usize),
        Reduce(usize),
        Gemm(usize),
        TcGemm(usize),
    }

    let mut pos_to_qnode: Vec<Option<QNode>> = Vec::with_capacity(insts.len());
    let mut qnode_min_pos: HashMap<QNode, usize> = HashMap::new();
    let mut all_qnodes: Vec<QNode> = Vec::new();
    let mut seen_qnode: HashSet<QNode> = HashSet::new();

    for pos in 0..insts.len() {
        if dead_transposes.contains(&pos) || dead_tc_prologues.contains(&pos) {
            pos_to_qnode.push(None);
            continue;
        }
        let qn = if let Some(tc_idx) = pos_to_tc_cluster[pos] {
            QNode::TcGemm(tc_idx)
        } else if let Some(gc_idx) = pos_to_gemm_cluster[pos] {
            QNode::Gemm(gc_idx)
        } else if absorbed_by_reduce.contains(&pos) {
            let rc_idx = reduce_clusters
                .iter()
                .position(|rc| rc.fused_insts.contains(&insts[pos]))
                .unwrap_or(0);
            QNode::Reduce(rc_idx)
        } else if absorbed_by_elem.contains(&pos) {
            let ec_idx = pos_to_group[pos]
                .and_then(|gid| group_to_elem_idx.get(&gid).copied())
                .unwrap_or(0);
            QNode::Elem(ec_idx)
        } else {
            QNode::Single(pos)
        };
        pos_to_qnode.push(Some(qn));
        qnode_min_pos.entry(qn).or_insert(pos);
        if seen_qnode.insert(qn) {
            all_qnodes.push(qn);
        }
    }

    let mut qnode_idx: HashMap<QNode, usize> = HashMap::new();
    for (i, &qn) in all_qnodes.iter().enumerate() {
        qnode_idx.insert(qn, i);
    }
    let mut indeg = vec![0_usize; all_qnodes.len()];
    let mut edges: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); all_qnodes.len()];

    for (pos, &iid) in insts.iter().enumerate() {
        let Some(dst_qn) = pos_to_qnode[pos] else {
            continue;
        };
        let dst_i = qnode_idx[&dst_qn];
        let mut uses = Vec::new();
        if let QNode::TcGemm(tc_idx) = dst_qn {
            let tc = &tc_gemm_clusters[tc_idx];
            uses.push(tc.lhs);
            uses.push(tc.rhs);
            for ei in &tc.epilogue_inputs {
                uses.push(ei.value);
            }
        } else if let QNode::Gemm(gc_idx) = dst_qn {
            let gc = &gemm_clusters[gc_idx];
            uses.push(gc.lhs);
            uses.push(gc.rhs);
            if let Some(a) = gc.acc {
                uses.push(a);
            }
        } else {
            collect_all_uses_in_inst(func, iid, &mut uses);
        }
        for u in uses {
            if let Some(&upos) = val_to_pos.get(&u)
                && let Some(src_qn) = pos_to_qnode[upos]
                && src_qn != dst_qn
            {
                let src_i = qnode_idx[&src_qn];
                if edges[src_i].insert(dst_i) {
                    indeg[dst_i] += 1;
                }
            }
        }
    }
    let _ = pos_to_reduce_cluster.len();

    // Deterministic min-heap (ordered by original source position) for topological schedule!
    let mut ready: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (i, &qn) in all_qnodes.iter().enumerate() {
        if indeg[i] == 0 {
            ready.insert((qnode_min_pos[&qn], i));
        }
    }
    let mut steps = Vec::with_capacity(all_qnodes.len());
    while let Some(&first) = ready.first() {
        ready.remove(&first);
        let i = first.1;
        match all_qnodes[i] {
            QNode::Single(p) => steps.push(ExecStep::Single(insts[p])),
            QNode::Elem(ec) => steps.push(ExecStep::FusedElem(ec)),
            QNode::Reduce(rc) => steps.push(ExecStep::FusedRowReduce(rc)),
            QNode::Gemm(gc) => steps.push(ExecStep::FusedGemm(gc)),
            QNode::TcGemm(tc) => steps.push(ExecStep::FusedTcGemm(tc)),
        }
        for &nxt in &edges[i] {
            indeg[nxt] -= 1;
            if indeg[nxt] == 0 {
                ready.insert((qnode_min_pos[&all_qnodes[nxt]], nxt));
            }
        }
    }

    // Defensive fallback if an unexpected edge prevented scheduling (guarantees 100% soundness!).
    if steps.len() != all_qnodes.len() {
        return BlockFusionPlan {
            steps: insts.iter().copied().map(ExecStep::Single).collect(),
            elem_clusters: vec![],
            reduce_clusters: vec![],
            gemm_clusters: vec![],
            tc_gemm_clusters: vec![],
            unfused_op_count: insts.len(),
            fused_op_count: insts.len(),
            eliminated_intermediates: 0,
        };
    }

    let mut eliminated = dead_transposes.len() + dead_tc_prologues.len();
    for ec in &elem_clusters {
        eliminated += ec.fused_insts.len().saturating_sub(ec.outputs.len());
    }
    for rc in &reduce_clusters {
        eliminated += rc.fused_insts.len().saturating_sub(1);
    }
    for gc in &gemm_clusters {
        eliminated += gc.fused_insts.len().saturating_sub(1);
    }
    for tc in &tc_gemm_clusters {
        eliminated += tc.fused_insts.len().saturating_sub(tc.outputs.len());
    }

    BlockFusionPlan {
        unfused_op_count: insts.len(),
        fused_op_count: steps.len(),
        steps,
        elem_clusters,
        reduce_clusters,
        gemm_clusters,
        tc_gemm_clusters,
        eliminated_intermediates: eliminated,
    }
}

fn compute_group_live_outs(
    func: &Function,
    insts: &[InstId],
    positions: &[usize],
    external_live: &HashSet<ValueId>,
) -> Vec<ValueId> {
    let pos_set: HashSet<usize> = positions.iter().copied().collect();
    let mut defined: HashSet<ValueId> = HashSet::new();
    for &p in positions {
        if let Some(i) = func.insts.get(insts[p]) {
            defined.insert(i.result);
        }
    }
    let mut live_set: HashSet<ValueId> = HashSet::new();
    for &v in external_live {
        if defined.contains(&v) {
            live_set.insert(v);
        }
    }
    for (p, &iid) in insts.iter().enumerate() {
        if pos_set.contains(&p) {
            continue;
        }
        let mut uses = Vec::new();
        collect_all_uses_in_inst(func, iid, &mut uses);
        for u in uses {
            if defined.contains(&u) {
                live_set.insert(u);
            }
        }
    }
    let mut out = Vec::new();
    for &p in positions {
        if let Some(i) = func.insts.get(insts[p])
            && live_set.contains(&i.result)
        {
            out.push(i.result);
        }
    }
    out
}

fn can_fit_io_limits(
    module: &Module,
    func: &Function,
    insts: &[InstId],
    positions: &[usize],
    external_live: &HashSet<ValueId>,
) -> bool {
    let mut defined: HashSet<ValueId> = HashSet::new();
    for &p in positions {
        if let Some(i) = func.insts.get(insts[p]) {
            defined.insert(i.result);
        }
    }
    let mut inputs: HashSet<ValueId> = HashSet::new();
    for &p in positions {
        if let Some(i) = func.insts.get(insts[p]) {
            for u in op_operands(&i.op) {
                if !defined.contains(&u) {
                    inputs.insert(u);
                }
            }
        }
    }
    let outs = compute_group_live_outs(func, insts, positions, external_live);
    // Do not allow SubByte tensors as direct live outputs of fused elementwise clusters (they must
    // be unpacked inside the cluster!).
    let all_float_outs = outs.iter().all(|&v| {
        value_tensor_info(module, func, v)
            .is_some_and(|(dt, _)| matches!(dt, DType::F32 | DType::Bf16))
    });
    let all_float_ins = inputs.iter().all(|&v| {
        value_tensor_info(module, func, v)
            .is_some_and(|(dt, _)| matches!(dt, DType::F32 | DType::Bf16))
    });
    all_float_outs
        && all_float_ins
        && inputs.len() <= MAX_FUSED_INPUTS
        && outs.len() <= MAX_FUSED_OUTPUTS
}

#[allow(clippy::too_many_arguments)]
fn build_elem_cluster(
    module: &Module,
    func: &Function,
    insts: &[InstId],
    positions: &[usize],
    shape: &Shape,
    external_live: &HashSet<ValueId>,
    next_cluster_id: &mut usize,
    symbol_prefix: &str,
) -> Option<FusedElemCluster> {
    if !can_fit_io_limits(module, func, insts, positions, external_live) {
        return None;
    }
    let live_outs = compute_group_live_outs(func, insts, positions, external_live);
    if live_outs.is_empty() {
        return None;
    }

    let mut inputs: Vec<FusedInput> = Vec::new();
    let mut input_map: HashMap<(ValueId, BroadcastMode), usize> = HashMap::new();
    let mut nodes: Vec<FusedOp> = Vec::new();
    let mut val_to_node: HashMap<ValueId, usize> = HashMap::new();

    fn ensure_input(
        vid: ValueId,
        broadcast: BroadcastMode,
        inputs: &mut Vec<FusedInput>,
        input_map: &mut HashMap<(ValueId, BroadcastMode), usize>,
        nodes: &mut Vec<FusedOp>,
        val_to_node: &mut HashMap<ValueId, usize>,
    ) -> usize {
        if broadcast == BroadcastMode::Full
            && let Some(&nidx) = val_to_node.get(&vid)
        {
            return nidx;
        }
        let in_idx = if let Some(&idx) = input_map.get(&(vid, broadcast)) {
            idx
        } else {
            let idx = inputs.len();
            inputs.push(FusedInput {
                value: vid,
                broadcast,
            });
            input_map.insert((vid, broadcast), idx);
            idx
        };
        let nidx = nodes.len();
        nodes.push(FusedOp::LoadInput {
            input_idx: in_idx,
            broadcast,
        });
        if broadcast == BroadcastMode::Full {
            val_to_node.insert(vid, nidx);
        }
        nidx
    }

    let mut fused_insts = Vec::with_capacity(positions.len());
    for &p in positions {
        let iid = insts[p];
        let inst = func.insts.get(iid)?;
        let (res_dt, _) = value_tensor_info(module, func, inst.result)?;
        let round_bf16 = res_dt == DType::Bf16;
        let node_idx = match &inst.op {
            Op::Fill { scalar } => {
                let n = nodes.len();
                nodes.push(FusedOp::ConstF32(*scalar as f32));
                n
            }
            Op::Binary { kind, lhs, rhs } => {
                let l = ensure_input(
                    *lhs,
                    BroadcastMode::Full,
                    &mut inputs,
                    &mut input_map,
                    &mut nodes,
                    &mut val_to_node,
                );
                let r = ensure_input(
                    *rhs,
                    BroadcastMode::Full,
                    &mut inputs,
                    &mut input_map,
                    &mut nodes,
                    &mut val_to_node,
                );
                let n = nodes.len();
                nodes.push(FusedOp::Binary {
                    kind: *kind,
                    lhs: l,
                    rhs: r,
                    round_bf16,
                });
                n
            }
            Op::Unary { kind, input } => {
                let x = ensure_input(
                    *input,
                    BroadcastMode::Full,
                    &mut inputs,
                    &mut input_map,
                    &mut nodes,
                    &mut val_to_node,
                );
                let n = nodes.len();
                nodes.push(FusedOp::Unary {
                    kind: *kind,
                    input: x,
                    round_bf16,
                });
                n
            }
            Op::Cast { input, target } => {
                let x = ensure_input(
                    *input,
                    BroadcastMode::Full,
                    &mut inputs,
                    &mut input_map,
                    &mut nodes,
                    &mut val_to_node,
                );
                if *target == DType::Bf16 {
                    let n = nodes.len();
                    nodes.push(FusedOp::RoundBf16 { input: x });
                    n
                } else {
                    x
                }
            }
            Op::MoveTier { src, .. }
            | Op::UnpackT158 { input: src, .. }
            | Op::UnpackSubByte { input: src, .. } => {
                let x = ensure_input(
                    *src,
                    BroadcastMode::Full,
                    &mut inputs,
                    &mut input_map,
                    &mut nodes,
                    &mut val_to_node,
                );
                if round_bf16 {
                    let n = nodes.len();
                    nodes.push(FusedOp::RoundBf16 { input: x });
                    n
                } else {
                    x
                }
            }
            Op::Broadcast { input, .. } => {
                let (_, src_sh) = value_tensor_info(module, func, *input)?;
                let bm = classify_broadcast(src_sh, shape)?;
                ensure_input(
                    *input,
                    bm,
                    &mut inputs,
                    &mut input_map,
                    &mut nodes,
                    &mut val_to_node,
                )
            }
            Op::PackT158 { input } | Op::PackT158Layout { input, .. } => {
                let x = ensure_input(
                    *input,
                    BroadcastMode::Full,
                    &mut inputs,
                    &mut input_map,
                    &mut nodes,
                    &mut val_to_node,
                );
                let n = nodes.len();
                nodes.push(FusedOp::QuantizeSte {
                    input: x,
                    dtype: DType::T1_58,
                });
                n
            }
            Op::PackSubByte { input, target } => {
                let x = ensure_input(
                    *input,
                    BroadcastMode::Full,
                    &mut inputs,
                    &mut input_map,
                    &mut nodes,
                    &mut val_to_node,
                );
                let n = nodes.len();
                nodes.push(FusedOp::QuantizeSte {
                    input: x,
                    dtype: *target,
                });
                n
            }
            _ => return None,
        };
        val_to_node.insert(inst.result, node_idx);
        fused_insts.push(iid);
    }

    let mut outputs = Vec::with_capacity(live_outs.len());
    for vid in live_outs {
        let local_node = *val_to_node.get(&vid)?;
        let (dtype, _) = value_tensor_info(module, func, vid)?;
        outputs.push(FusedOutput {
            value: vid,
            local_node,
            dtype,
        });
    }

    let id = *next_cluster_id;
    *next_cluster_id += 1;
    let symbol = format!("strata_fused_elem_{symbol_prefix}_{id}");
    Some(FusedElemCluster {
        id,
        symbol,
        shape: shape.clone(),
        inputs,
        nodes,
        outputs,
        fused_insts,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_row_reduce_cluster(
    module: &Module,
    func: &Function,
    insts: &[InstId],
    pre_positions: &[usize],
    reduce_pos: usize,
    post_positions: &[usize],
    reduce_kind: ReduceKind,
    reduce_axis: usize,
    pre_shape: &Shape,
    next_cluster_id: &mut usize,
    symbol_prefix: &str,
) -> Option<FusedRowReduceCluster> {
    let red_inst = func.insts.get(insts[reduce_pos])?;
    let Op::Reduce {
        input: red_in_val, ..
    } = &red_inst.op
    else {
        return None;
    };

    let mut inputs: Vec<FusedInput> = Vec::new();
    let mut input_map: HashMap<(ValueId, BroadcastMode), usize> = HashMap::new();
    let mut pre_nodes: Vec<FusedOp> = Vec::new();
    let mut val_to_pre: HashMap<ValueId, usize> = HashMap::new();

    #[allow(clippy::too_many_arguments)]
    fn ensure_pre(
        module: &Module,
        func: &Function,
        vid: ValueId,
        broadcast: BroadcastMode,
        inputs: &mut Vec<FusedInput>,
        input_map: &mut HashMap<(ValueId, BroadcastMode), usize>,
        nodes: &mut Vec<FusedOp>,
        val_to_pre: &mut HashMap<ValueId, usize>,
    ) -> Option<usize> {
        if broadcast == BroadcastMode::Full
            && let Some(&n) = val_to_pre.get(&vid)
        {
            return Some(n);
        }
        let (dt, _) = value_tensor_info(module, func, vid)?;
        if !matches!(dt, DType::F32 | DType::Bf16) {
            return None;
        }
        let idx = if let Some(&existing) = input_map.get(&(vid, broadcast)) {
            existing
        } else {
            let idx = inputs.len();
            if idx >= MAX_FUSED_INPUTS {
                return None;
            }
            inputs.push(FusedInput {
                value: vid,
                broadcast,
            });
            input_map.insert((vid, broadcast), idx);
            idx
        };
        let n = nodes.len();
        nodes.push(FusedOp::LoadInput {
            input_idx: idx,
            broadcast,
        });
        if broadcast == BroadcastMode::Full {
            val_to_pre.insert(vid, n);
        }
        Some(n)
    }

    let mut fused_insts = Vec::new();
    for &p in pre_positions {
        let iid = insts[p];
        let inst = func.insts.get(iid)?;
        let (res_dt, _) = value_tensor_info(module, func, inst.result)?;
        let round_bf16 = res_dt == DType::Bf16;
        let n = match &inst.op {
            Op::Fill { scalar } => {
                let n = pre_nodes.len();
                pre_nodes.push(FusedOp::ConstF32(*scalar as f32));
                n
            }
            Op::Binary { kind, lhs, rhs } => {
                let l = ensure_pre(
                    module,
                    func,
                    *lhs,
                    BroadcastMode::Full,
                    &mut inputs,
                    &mut input_map,
                    &mut pre_nodes,
                    &mut val_to_pre,
                )?;
                let r = ensure_pre(
                    module,
                    func,
                    *rhs,
                    BroadcastMode::Full,
                    &mut inputs,
                    &mut input_map,
                    &mut pre_nodes,
                    &mut val_to_pre,
                )?;
                let n = pre_nodes.len();
                pre_nodes.push(FusedOp::Binary {
                    kind: *kind,
                    lhs: l,
                    rhs: r,
                    round_bf16,
                });
                n
            }
            Op::Unary { kind, input } => {
                let x = ensure_pre(
                    module,
                    func,
                    *input,
                    BroadcastMode::Full,
                    &mut inputs,
                    &mut input_map,
                    &mut pre_nodes,
                    &mut val_to_pre,
                )?;
                let n = pre_nodes.len();
                pre_nodes.push(FusedOp::Unary {
                    kind: *kind,
                    input: x,
                    round_bf16,
                });
                n
            }
            Op::Broadcast { input, .. } => {
                let (_, src_sh) = value_tensor_info(module, func, *input)?;
                let bm = classify_broadcast(src_sh, pre_shape)?;
                ensure_pre(
                    module,
                    func,
                    *input,
                    bm,
                    &mut inputs,
                    &mut input_map,
                    &mut pre_nodes,
                    &mut val_to_pre,
                )?
            }
            Op::MoveTier { src, .. } | Op::Cast { input: src, .. } => {
                let x = ensure_pre(
                    module,
                    func,
                    *src,
                    BroadcastMode::Full,
                    &mut inputs,
                    &mut input_map,
                    &mut pre_nodes,
                    &mut val_to_pre,
                )?;
                if round_bf16 {
                    let n = pre_nodes.len();
                    pre_nodes.push(FusedOp::RoundBf16 { input: x });
                    n
                } else {
                    x
                }
            }
            _ => return None,
        };
        val_to_pre.insert(inst.result, n);
        fused_insts.push(iid);
    }

    let reduce_src_node = ensure_pre(
        module,
        func,
        *red_in_val,
        BroadcastMode::Full,
        &mut inputs,
        &mut input_map,
        &mut pre_nodes,
        &mut val_to_pre,
    )?;
    fused_insts.push(insts[reduce_pos]);

    // Post-reduction scalar chain (node 0 = reduced row value).
    let mut post_nodes: Vec<FusedOp> = vec![FusedOp::ConstF32(0.0)]; // placeholder for reduced scalar at idx 0
    let mut post_inputs: Vec<FusedInput> = Vec::new();
    let mut val_to_post: HashMap<ValueId, usize> = HashMap::new();
    val_to_post.insert(red_inst.result, 0);
    let mut final_val = red_inst.result;
    let mut final_node = 0_usize;

    for &p in post_positions {
        let iid = insts[p];
        let inst = func.insts.get(iid)?;
        let (res_dt, _) = value_tensor_info(module, func, inst.result)?;
        let round_bf16 = res_dt == DType::Bf16;
        let n = match &inst.op {
            Op::Fill { scalar } => {
                let n = post_nodes.len();
                post_nodes.push(FusedOp::ConstF32(*scalar as f32));
                n
            }
            Op::Unary { kind, input } => {
                let x = *val_to_post.get(input)?;
                let n = post_nodes.len();
                post_nodes.push(FusedOp::Unary {
                    kind: *kind,
                    input: x,
                    round_bf16,
                });
                n
            }
            Op::Binary { kind, lhs, rhs } => {
                let resolve_p = |v: ValueId,
                                 p_nodes: &mut Vec<FusedOp>,
                                 p_ins: &mut Vec<FusedInput>|
                 -> Option<usize> {
                    if let Some(&n) = val_to_post.get(&v) {
                        return Some(n);
                    }
                    let (dt, sh) = value_tensor_info(module, func, v)?;
                    if !matches!(dt, DType::F32 | DType::Bf16) {
                        return None;
                    }
                    let idx = p_ins.len();
                    if inputs.len() + idx >= MAX_FUSED_INPUTS {
                        return None;
                    }
                    let bm = if is_scalar_shape(sh) {
                        BroadcastMode::Scalar
                    } else {
                        BroadcastMode::Full
                    };
                    p_ins.push(FusedInput {
                        value: v,
                        broadcast: bm,
                    });
                    let n = p_nodes.len();
                    p_nodes.push(FusedOp::LoadInput {
                        input_idx: idx,
                        broadcast: bm,
                    });
                    Some(n)
                };
                let l = resolve_p(*lhs, &mut post_nodes, &mut post_inputs)?;
                let r = resolve_p(*rhs, &mut post_nodes, &mut post_inputs)?;
                let n = post_nodes.len();
                post_nodes.push(FusedOp::Binary {
                    kind: *kind,
                    lhs: l,
                    rhs: r,
                    round_bf16,
                });
                n
            }
            _ => return None,
        };
        val_to_post.insert(inst.result, n);
        final_val = inst.result;
        final_node = n;
        fused_insts.push(iid);
    }

    let (out_dt, _) = value_tensor_info(module, func, final_val)?;
    let id = *next_cluster_id;
    *next_cluster_id += 1;
    let symbol = format!("strata_fused_red_{symbol_prefix}_{id}");
    Some(FusedRowReduceCluster {
        id,
        symbol,
        pre_shape: pre_shape.clone(),
        reduce_kind,
        reduce_axis,
        inputs,
        pre_nodes,
        reduce_src_node,
        post_nodes,
        post_inputs,
        output: FusedOutput {
            value: final_val,
            local_node: final_node,
            dtype: out_dt,
        },
        fused_insts,
    })
}
