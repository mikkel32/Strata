use std::collections::{BTreeMap, HashMap, HashSet};

use strata_ir::{BlockId, Function, Module, Op, ValueId, ValueOrigin};
use strata_types::{DimExpr, DimVarId, TensorType};

use crate::trace::CheckpointRegion;

/// Summary of a forward activation saved across the forward->backward boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedTensorInfo {
    pub value: ValueId,
    pub bytes: u64,
    pub op_kind: &'static str,
}

/// Rematerialization plan governing which cross-stage forward values are kept in HBM
/// vs. recomputed on demand in the backward pass to honor `vram_cap_bytes`.
#[derive(Debug, Clone)]
pub struct RematPlan {
    pub saved: HashSet<ValueId>,
    pub rematerialize: HashSet<ValueId>,
    pub baseline_hbm_bytes: u64,
    pub optimized_hbm_bytes: u64,
    pub saved_info: Vec<SavedTensorInfo>,
}

/// Static VRAM-budget rematerialization solver.
///
/// Computes the static HBM footprint of all forward tensors required by backward VJP rules.
/// When `vram_cap_bytes` is exceeded, selectively marks cheap elementwise, unpack, norm,
/// reduction, and layout subgraphs for recomputation in the backward pass until saved
/// activation memory fits under `vram_cap_bytes` (or no further rematerializable tensors exist).
#[must_use]
pub fn plan_rematerialization(
    module: &Module,
    fwd_fn: &Function,
    needed_by_bwd: &HashSet<ValueId>,
    vram_cap_bytes: Option<u64>,
    concrete_dims: &BTreeMap<String, u64>,
) -> RematPlan {
    plan_rematerialization_with_regions(
        module,
        fwd_fn,
        needed_by_bwd,
        vram_cap_bytes,
        concrete_dims,
        &[],
    )
}

pub(crate) fn plan_rematerialization_with_regions(
    module: &Module,
    fwd_fn: &Function,
    needed_by_bwd: &HashSet<ValueId>,
    vram_cap_bytes: Option<u64>,
    concrete_dims: &BTreeMap<String, u64>,
    regions: &[CheckpointRegion],
) -> RematPlan {
    let dim_env = build_dim_env(fwd_fn, concrete_dims);
    let param_set: HashSet<ValueId> = fwd_fn.params.iter().map(|p| p.value).collect();

    // Exclude function parameters (already resident as model weights/inputs) from activation budget.
    let mut saved: HashSet<ValueId> = needed_by_bwd
        .iter()
        .copied()
        .filter(|v| !param_set.contains(v))
        .collect();

    let byte_sizes: HashMap<ValueId, u64> = fwd_fn
        .values
        .iter()
        .map(|(vid, vdef)| {
            let bytes = module
                .type_of(vdef.ty)
                .map_or(0, |t| tensor_static_bytes(t, &dim_env));
            (vid, bytes)
        })
        .collect();

    let baseline_hbm_bytes: u64 = saved
        .iter()
        .map(|v| byte_sizes.get(v).copied().unwrap_or(0))
        .sum();

    let mut rematerialize: HashSet<ValueId> = HashSet::new();
    let mut current_bytes = baseline_hbm_bytes;

    if let Some(cap) = vram_cap_bytes {
        while current_bytes > cap {
            // Pick the saved tensor with highest memory-saved / recompute-cost ratio
            // whose transitive non-saved inputs can be recomputed from parameters or saved checkpoints.
            let mut best_choice: Option<(ValueId, Vec<ValueId>, f64)> = None;

            let mut candidates: Vec<ValueId> = saved.iter().copied().collect();
            candidates.sort();
            for vid in candidates {
                let bytes = byte_sizes.get(&vid).copied().unwrap_or(0);
                if bytes == 0 {
                    continue;
                }
                let Some((remat_nodes, total_cost, extra_anchors)) =
                    collect_remat_closure(fwd_fn, vid, &saved, &param_set, &rematerialize)
                else {
                    continue;
                };
                // Check net byte savings after anchoring any newly-required checkpoint boundary.
                let anchor_cost_bytes: u64 = extra_anchors
                    .iter()
                    .filter(|a| !saved.contains(a) && !param_set.contains(a))
                    .map(|a| byte_sizes.get(a).copied().unwrap_or(0))
                    .sum();
                if bytes <= anchor_cost_bytes {
                    continue;
                }
                let net_saved = bytes - anchor_cost_bytes;
                let score = (net_saved as f64) / (total_cost.max(1) as f64);
                let replace = match &best_choice {
                    None => true,
                    Some((_, _, best_score)) => score > *best_score,
                };
                if replace {
                    best_choice = Some((vid, remat_nodes, score));
                }
            }

            let Some((chosen, closure_nodes, _)) = best_choice else {
                break;
            };

            saved.remove(&chosen);
            for node in closure_nodes {
                rematerialize.insert(node);
            }
            // Any non-rematerializable producer of the closure must be checkpointed in `saved`.
            let anchors = closure_anchors(fwd_fn, &rematerialize, &param_set);
            for anchor in anchors {
                saved.insert(anchor);
            }

            current_bytes = saved
                .iter()
                .map(|v| byte_sizes.get(v).copied().unwrap_or(0))
                .sum();
        }

        // Pass 2 (Layer-Boundary Activation Checkpointing): if `vram_cap` is still exceeded
        // after cheap-op remat, selectively checkpoint multi-iteration `ForLoop` regions
        // (pinning their tiny carried residual streams and rematerializing interior `MatMul`s
        // on demand during each region's backward sweep!).
        if current_bytes > cap
            && regions.len() >= 2
            && let Some(entry) = fwd_fn.blocks.get(BlockId(0))
        {
            // Keep the final iteration's activations ready for immediate backward; checkpoint earlier ones.
            for region in regions.iter().take(regions.len() - 1) {
                if current_bytes <= cap {
                    break;
                }
                if region.inst_end > entry.insts.len() || region.inst_start >= region.inst_end {
                    continue;
                }
                let anchor_set: HashSet<ValueId> = region
                    .in_anchors
                    .iter()
                    .chain(region.out_anchors.iter())
                    .copied()
                    .collect();
                let mut interior: Vec<ValueId> = Vec::new();
                let mut interior_set: HashSet<ValueId> = HashSet::new();
                let mut region_ok = true;
                for &iid in &entry.insts[region.inst_start..region.inst_end] {
                    let Some(inst) = fwd_fn.insts.get(iid) else {
                        region_ok = false;
                        break;
                    };
                    if anchor_set.contains(&inst.result) {
                        continue;
                    }
                    let recomputable = matches!(
                        inst.op,
                        Op::ConstTensor { .. }
                            | Op::Fill { .. }
                            | Op::MoveTier { .. }
                            | Op::Reshape { .. }
                            | Op::Broadcast { .. }
                            | Op::Transpose { .. }
                            | Op::Slice { .. }
                            | Op::Concat { .. }
                            | Op::Cast { .. }
                            | Op::UnpackT158 { .. }
                            | Op::PackT158 { .. }
                            | Op::PackT158Layout { .. }
                            | Op::UnpackSubByte { .. }
                            | Op::PackSubByte { .. }
                            | Op::Unary { .. }
                            | Op::Binary { .. }
                            | Op::Reduce { .. }
                            | Op::MatMul { .. }
                    );
                    if !recomputable {
                        region_ok = false;
                        break;
                    }
                    interior.push(inst.result);
                    interior_set.insert(inst.result);
                }
                if !region_ok || interior.is_empty() {
                    continue;
                }
                // Verify no instruction after `region.inst_end` directly reads an interior value.
                let escaped = entry.insts[region.inst_end..].iter().any(|&iid| {
                    fwd_fn.insts.get(iid).is_some_and(|inst| {
                        op_operands(&inst.op)
                            .iter()
                            .any(|op_v| interior_set.contains(op_v))
                    })
                });
                if escaped {
                    continue;
                }
                let saved_in_region: u64 = interior
                    .iter()
                    .filter(|v| saved.contains(v))
                    .map(|v| byte_sizes.get(v).copied().unwrap_or(0))
                    .sum();
                let extra_anchor_bytes: u64 = anchor_set
                    .iter()
                    .filter(|a| !saved.contains(a) && !param_set.contains(a))
                    .map(|a| byte_sizes.get(a).copied().unwrap_or(0))
                    .sum();
                if saved_in_region <= extra_anchor_bytes {
                    continue;
                }
                for &a in &anchor_set {
                    if !param_set.contains(&a) {
                        saved.insert(a);
                        rematerialize.remove(&a);
                    }
                }
                for &v in &interior {
                    saved.remove(&v);
                    rematerialize.insert(v);
                }
                current_bytes = saved
                    .iter()
                    .map(|v| byte_sizes.get(v).copied().unwrap_or(0))
                    .sum();
            }
        }
    }

    let mut saved_list: Vec<ValueId> = saved.iter().copied().collect();
    saved_list.sort();
    let saved_info = saved_list
        .into_iter()
        .map(|v| SavedTensorInfo {
            value: v,
            bytes: byte_sizes.get(&v).copied().unwrap_or(0),
            op_kind: op_label(fwd_fn, v),
        })
        .collect();

    RematPlan {
        saved,
        rematerialize,
        baseline_hbm_bytes,
        optimized_hbm_bytes: current_bytes,
        saved_info,
    }
}

/// Simulate peak live cross-stage activation HBM across a value-and-grad function.
///
/// Counts every tensor defined before `split_inst_idx` (the forward/backward boundary)
/// that remains live past `split_inst_idx`, excluding function parameters.
#[must_use]
pub fn simulate_saved_activation_hbm(
    module: &Module,
    grad_fn: &Function,
    fwd_inst_count: usize,
    concrete_dims: &BTreeMap<String, u64>,
) -> u64 {
    let dim_env = build_dim_env(grad_fn, concrete_dims);
    let param_set: HashSet<ValueId> = grad_fn.params.iter().map(|p| p.value).collect();
    let Some(entry) = grad_fn.blocks.get(BlockId(0)) else {
        return 0;
    };

    let mut fwd_defined: HashSet<ValueId> = HashSet::new();
    for &iid in entry.insts.iter().take(fwd_inst_count) {
        if let Some(inst) = grad_fn.insts.get(iid) {
            fwd_defined.insert(inst.result);
        }
    }

    let mut cross_live: HashSet<ValueId> = HashSet::new();
    for &iid in entry.insts.iter().skip(fwd_inst_count) {
        if let Some(inst) = grad_fn.insts.get(iid) {
            for operand in op_operands(&inst.op) {
                if fwd_defined.contains(&operand) && !param_set.contains(&operand) {
                    cross_live.insert(operand);
                }
            }
        }
    }

    cross_live
        .iter()
        .filter_map(|&vid| grad_fn.values.get(vid))
        .filter_map(|vdef| module.type_of(vdef.ty))
        .map(|ty| tensor_static_bytes(ty, &dim_env))
        .sum()
}

fn collect_remat_closure(
    fwd_fn: &Function,
    target: ValueId,
    saved: &HashSet<ValueId>,
    params: &HashSet<ValueId>,
    already_remat: &HashSet<ValueId>,
) -> Option<(Vec<ValueId>, u64, Vec<ValueId>)> {
    let mut visited = HashSet::new();
    let mut stack = vec![target];
    let mut nodes = Vec::new();
    let mut anchors = Vec::new();
    let mut total_cost: u64 = 0;

    while let Some(vid) = stack.pop() {
        if !visited.insert(vid) {
            continue;
        }
        if params.contains(&vid) {
            continue;
        }
        if vid != target && saved.contains(&vid) && !already_remat.contains(&vid) {
            continue;
        }
        let Some(cost) = remat_cost(fwd_fn, vid) else {
            if vid == target {
                return None;
            }
            anchors.push(vid);
            continue;
        };
        total_cost = total_cost.saturating_add(cost);
        nodes.push(vid);
        for op_arg in value_operands(fwd_fn, vid) {
            stack.push(op_arg);
        }
    }
    Some((nodes, total_cost, anchors))
}

fn closure_anchors(
    fwd_fn: &Function,
    remat_set: &HashSet<ValueId>,
    params: &HashSet<ValueId>,
) -> Vec<ValueId> {
    let mut anchors = Vec::new();
    for &vid in remat_set {
        for dep in value_operands(fwd_fn, vid) {
            if !remat_set.contains(&dep) && !params.contains(&dep) {
                anchors.push(dep);
            }
        }
    }
    anchors
}

/// Returns `Some(relative_recompute_cost)` for cheap rematerializable ops,
/// or `None` for expensive ops (`MatMul`, `Gather`, `ScatterAdd`) that should be checkpointed.
fn remat_cost(fwd_fn: &Function, vid: ValueId) -> Option<u64> {
    let vdef = fwd_fn.values.get(vid)?;
    let ValueOrigin::Inst(iid) = vdef.origin else {
        return None;
    };
    let inst = fwd_fn.insts.get(iid)?;
    match &inst.op {
        Op::ConstTensor { .. } | Op::Fill { .. } => Some(1),
        Op::MoveTier { .. }
        | Op::Reshape { .. }
        | Op::Broadcast { .. }
        | Op::Transpose { .. }
        | Op::Slice { .. }
        | Op::Concat { .. }
        | Op::Cast { .. } => Some(1),
        Op::UnpackT158 { .. }
        | Op::PackT158 { .. }
        | Op::PackT158Layout { .. }
        | Op::UnpackSubByte { .. }
        | Op::PackSubByte { .. }
        | Op::JaggedFill { .. } => Some(2),
        Op::Unary { .. } | Op::Binary { .. } => Some(2),
        Op::Reduce { .. } => Some(3),
        Op::MatMul { .. }
        | Op::Gather { .. }
        | Op::ScatterAdd { .. }
        | Op::RouteTopK { .. }
        | Op::JaggedGather { .. }
        | Op::GroupedMatMul { .. }
        | Op::GroupedMatMulGradW { .. }
        | Op::JaggedScatterAdd { .. }
        | Op::RouteTopKGrad { .. }
        | Op::Collective { .. }
        | Op::Fwht { .. }
        | Op::MakeTuple { .. }
        | Op::TupleGet { .. }
        | Op::ForLoop { .. }
        | Op::Call { .. } => None,
    }
}

fn op_label(fwd_fn: &Function, vid: ValueId) -> &'static str {
    let Some(vdef) = fwd_fn.values.get(vid) else {
        return "unknown";
    };
    let ValueOrigin::Inst(iid) = vdef.origin else {
        return "param";
    };
    let Some(inst) = fwd_fn.insts.get(iid) else {
        return "unknown";
    };
    match &inst.op {
        Op::ConstTensor { .. } => "const_tensor",
        Op::Fill { .. } => "fill",
        Op::MoveTier { .. } => "move_tier",
        Op::MatMul { .. } => "matmul",
        Op::Binary { kind, .. } => kind.mnemonic(),
        Op::Unary { kind, .. } => kind.mnemonic(),
        Op::Reduce { kind, .. } => kind.mnemonic(),
        Op::Broadcast { .. } => "broadcast",
        Op::Reshape { .. } => "reshape",
        Op::Transpose { .. } => "transpose",
        Op::Slice { .. } => "slice",
        Op::Concat { .. } => "concat",
        Op::Gather { .. } => "gather",
        Op::ScatterAdd { .. } => "scatter_add",
        Op::Cast { .. } => "cast",
        Op::UnpackT158 { .. } => "unpack_t158",
        Op::PackT158 { .. } | Op::PackT158Layout { .. } => "pack_t158",
        Op::UnpackSubByte { .. } => "unpack_subbyte",
        Op::PackSubByte { .. } => "pack_subbyte",
        Op::RouteTopK { .. } => "route_topk",
        Op::JaggedGather { .. } => "jagged_gather",
        Op::GroupedMatMul { .. } => "grouped_matmul",
        Op::GroupedMatMulGradW { .. } => "grouped_matmul_grad_w",
        Op::JaggedScatterAdd { .. } => "jagged_scatter_add",
        Op::RouteTopKGrad { .. } => "route_topk_grad",
        Op::JaggedFill { .. } => "jagged_fill",
        Op::Collective { kind, .. } => kind.mnemonic(),
        Op::Fwht { .. } => "fwht",
        Op::MakeTuple { .. } => "make_tuple",
        Op::TupleGet { .. } => "tuple_get",
        Op::ForLoop { .. } => "for_loop",
        Op::Call { .. } => "call",
    }
}

fn value_operands(fwd_fn: &Function, vid: ValueId) -> Vec<ValueId> {
    let Some(vdef) = fwd_fn.values.get(vid) else {
        return Vec::new();
    };
    let ValueOrigin::Inst(iid) = vdef.origin else {
        return Vec::new();
    };
    fwd_fn
        .insts
        .get(iid)
        .map_or_else(Vec::new, |inst| op_operands(&inst.op))
}

pub(crate) fn op_operands(op: &Op) -> Vec<ValueId> {
    match op {
        Op::ConstTensor { .. } | Op::Fill { .. } => Vec::new(),
        Op::MoveTier { src, .. } => vec![*src],
        Op::MatMul { lhs, rhs }
        | Op::Binary { lhs, rhs, .. }
        | Op::Concat { lhs, rhs, .. }
        | Op::GroupedMatMul { lhs, rhs } => {
            vec![*lhs, *rhs]
        }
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
        Op::Gather { src, indices, .. } => vec![*src, *indices],
        Op::ScatterAdd {
            dst, indices, src, ..
        } => vec![*dst, *indices, *src],
        Op::MakeTuple { elements } => elements.clone(),
        Op::TupleGet { tuple, .. } => vec![*tuple],
        Op::ForLoop { init_args, .. } => init_args.clone(),
        Op::Call { args, .. } => args.clone(),
    }
}

fn build_dim_env(
    func: &Function,
    concrete_dims: &BTreeMap<String, u64>,
) -> BTreeMap<DimVarId, DimExpr> {
    let mut env = BTreeMap::new();
    for dp in &func.dim_params {
        if let Some(&v) = concrete_dims.get(&dp.name) {
            env.insert(dp.id, DimExpr::constant(v));
        }
    }
    env
}

pub(crate) fn tensor_static_bytes(ty: &TensorType, dim_env: &BTreeMap<DimVarId, DimExpr>) -> u64 {
    let Some(sub) = ty.shape.substitute(dim_env) else {
        return 0;
    };
    let Some(elems) = sub.concrete_num_elements() else {
        return 0;
    };
    ty.dtype.storage_bytes(elems)
}
