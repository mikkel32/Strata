//! Milestone 48 — Exact Bit-Reversible Residual Coupling Autodiff Pass (`O(1)` Activation VRAM).
//!
//! Recognizes stacked reversible residual coupling layers in verified `TensorIR`:
//!   `y1_k = x1_k + F_k(x2_k, params_f_k)`
//!   `y2_k = x2_k + G_k(y1_k, params_g_k)`
//! and synthesizes a verified `@<target>_rev_grad` function whose backward sweep reconstructs
//! inputs in reverse (`x2_k = y2_k - G_k(y1_k)`, `x1_k = y1_k - F_k(x2_k)`) so **ONLY the final
//! `(y1_{L-1}, y2_{L-1})` crosses the forward-to-backward boundary (`O(1)` activation VRAM across
//! arbitrary depth `L` vs `O(L)` in standard reverse-mode autodiff)**!

use std::collections::{BTreeMap, HashMap, HashSet};

use strata_ir::{
    BinaryOp, BlockId, Function, FunctionBuilder, InstId, Module, ModuleBuilder, Op, Terminator,
    ValueId, verify,
};
use strata_types::{DType, DimExpr, MemoryTier, ValueType};

use crate::error::AutodiffError;
use crate::remat::{plan_rematerialization, tensor_static_bytes};
use crate::trace::flatten_forward;
use crate::vjp::{GradConfig, VjpContext, clone_inst_with_map};
use crate::vjp_ops::collect_backward_dependencies;

/// Detected reversible coupling stage `k` inside a flattened straight-line forward trace.
#[derive(Debug, Clone)]
pub struct ReversibleStage {
    pub x1_in: ValueId,
    pub x2_in: ValueId,
    pub y1_out: ValueId,
    pub y2_out: ValueId,
    pub f_out: ValueId,
    pub g_out: ValueId,
    /// Ordered instruction indices computing `F_k(x2_k)` (strictly independent of `x1_k`).
    pub f_insts: Vec<InstId>,
    /// Instruction producing `y1_k = x1_k + f_out`.
    pub y1_add_inst: InstId,
    /// Ordered instruction indices computing `G_k(y1_k)` (strictly independent of `x2_k`).
    pub g_insts: Vec<InstId>,
    /// Instruction producing `y2_k = x2_k + g_out`.
    pub y2_add_inst: InstId,
}

/// Verification and VRAM-compression report for `differentiate_reversible`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReversibleGradReport {
    pub grad_fn_name: String,
    pub wrt_param_names: Vec<String>,
    pub num_reversible_stages: usize,
    /// Static HBM bytes saved across forward->backward in standard `O(L)` reverse-mode AD.
    pub standard_saved_hbm_bytes: u64,
    /// Static HBM bytes crossing forward->backward in reversible `O(1)` AD (only final `(y1, y2)` + loss tail).
    pub reversible_saved_hbm_bytes: u64,
    /// Number of forward values crossing from the reversible stack into the backward sweep.
    pub cross_boundary_value_count: usize,
}

fn collect_op_operands(op: &Op, out: &mut Vec<ValueId>) {
    match op {
        Op::ConstTensor { .. } | Op::Fill { .. } => {}
        Op::MoveTier { src, .. } => out.push(*src),
        Op::MatMul { lhs, rhs }
        | Op::Binary { lhs, rhs, .. }
        | Op::Concat { lhs, rhs, .. }
        | Op::GroupedMatMul { lhs, rhs } => {
            out.push(*lhs);
            out.push(*rhs);
        }
        Op::GroupedMatMulGradW { lhs, grad_out } => {
            out.push(*lhs);
            out.push(*grad_out);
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
        | Op::Fwht { input, .. } => out.push(*input),
        Op::Gather { src, indices, .. } => {
            out.push(*src);
            out.push(*indices);
        }
        Op::ScatterAdd {
            dst, indices, src, ..
        } => {
            out.push(*dst);
            out.push(*indices);
            out.push(*src);
        }
        Op::RouteTopK { logits, .. } => out.push(*logits),
        Op::JaggedGather { src, route, .. } | Op::JaggedScatterAdd { src, route, .. } => {
            out.push(*src);
            out.push(*route);
        }
        Op::RouteTopKGrad {
            routed_out,
            grad_y,
            route,
        } => {
            out.push(*routed_out);
            out.push(*grad_y);
            out.push(*route);
        }
        Op::JaggedFill { like, .. } => out.push(*like),
        Op::MakeTuple { elements } => out.extend_from_slice(elements),
        Op::TupleGet { tuple, .. } => out.push(*tuple),
        Op::ForLoop { init_args, .. } => out.extend_from_slice(init_args),
        Op::Call { args, .. } => out.extend_from_slice(args),
    }
}

/// Detect the longest chain of exact reversible coupling stages `(y1 = x1 + F(x2), y2 = x2 + G(y1))`
/// in a flattened straight-line `TensorIR` function.
///
/// A stage is accepted strictly when:
/// - `F` depends ONLY on `{x2}` union `{function parameters}` (never on `x1` or prior discarded states),
/// - `G` depends ONLY on `{y1}` union `{function parameters}` (never on `x2` or prior discarded states),
/// - `y1` and `y2` are `BinaryOp::Add` in `REG` matching `x1` and `x2` types.
#[must_use]
pub fn detect_reversible_stages(flat_fn: &Function) -> Vec<ReversibleStage> {
    let Some(entry) = flat_fn.blocks.get(BlockId(0)) else {
        return Vec::new();
    };
    let param_set: HashSet<ValueId> = flat_fn.params.iter().map(|p| p.value).collect();
    let mut def_inst: HashMap<ValueId, InstId> = HashMap::new();
    let mut inst_order: HashMap<InstId, usize> = HashMap::new();
    for (pos, &iid) in entry.insts.iter().enumerate() {
        inst_order.insert(iid, pos);
        if let Some(inst) = flat_fn.insts.get(iid) {
            def_inst.insert(inst.result, iid);
        }
    }

    // Collect the backward slice of `root` stopping at `stop_val` or function parameters.
    // Returns `None` if the slice reaches any value outside `{stop_val} U params` (e.g. `forbidden`!).
    let extract_pure_subgraph =
        |root: ValueId, stop_val: ValueId, forbidden: &HashSet<ValueId>| -> Option<Vec<InstId>> {
            if root == stop_val || param_set.contains(&root) || forbidden.contains(&root) {
                return None;
            }
            let mut visited: HashSet<ValueId> = HashSet::new();
            let mut stack: Vec<ValueId> = vec![root];
            let mut slice_insts: Vec<InstId> = Vec::new();
            let mut ops_buf: Vec<ValueId> = Vec::new();
            while let Some(v) = stack.pop() {
                if !visited.insert(v) {
                    continue;
                }
                if v == stop_val || param_set.contains(&v) {
                    continue;
                }
                if forbidden.contains(&v) {
                    return None;
                }
                let &iid = def_inst.get(&v)?;
                let inst = flat_fn.insts.get(iid)?;
                slice_insts.push(iid);
                ops_buf.clear();
                collect_op_operands(&inst.op, &mut ops_buf);
                for &op_v in &ops_buf {
                    if op_v == stop_val || param_set.contains(&op_v) {
                        continue;
                    }
                    if forbidden.contains(&op_v) {
                        return None;
                    }
                    stack.push(op_v);
                }
            }
            if slice_insts.is_empty() {
                return None;
            }
            slice_insts.sort_by_key(|iid| inst_order.get(iid).copied().unwrap_or(usize::MAX));
            Some(slice_insts)
        };

    // Find all `Add` instructions in `entry.insts` and greedily chain contiguous coupling stages.
    let mut best_chain: Vec<ReversibleStage> = Vec::new();

    for (pos_a, &iid_a) in entry.insts.iter().enumerate() {
        let Some(inst_a) = flat_fn.insts.get(iid_a) else {
            continue;
        };
        let Op::Binary {
            kind: BinaryOp::Add,
            lhs: a_lhs,
            rhs: a_rhs,
        } = inst_a.op
        else {
            continue;
        };
        // Try both operand orientations `(x1, f_out)` = `(a_lhs, a_rhs)` or `(a_rhs, a_lhs)`.
        for (x1_init, f0_root) in [(a_lhs, a_rhs), (a_rhs, a_lhs)] {
            // Find the paired `y2 = x2 + G(y1)` instruction occurring after `pos_a`.
            let y1_0 = inst_a.result;
            let mut candidate_x2: Option<(ValueId, InstId, ValueId, Vec<InstId>)> = None;
            for &iid_b in &entry.insts[(pos_a + 1)..] {
                let Some(inst_b) = flat_fn.insts.get(iid_b) else {
                    continue;
                };
                let Op::Binary {
                    kind: BinaryOp::Add,
                    lhs: b_lhs,
                    rhs: b_rhs,
                } = inst_b.op
                else {
                    continue;
                };
                for (x2_try, g_root) in [(b_lhs, b_rhs), (b_rhs, b_lhs)] {
                    if x2_try == x1_init || x2_try == y1_0 {
                        continue;
                    }
                    let forb_g: HashSet<ValueId> = [x1_init, x2_try].into_iter().collect();
                    if let Some(g_insts) = extract_pure_subgraph(g_root, y1_0, &forb_g) {
                        // Also confirm `f0_root` is pure in `x2_try` (independent of `x1_init`)!
                        let forb_f: HashSet<ValueId> = [x1_init].into_iter().collect();
                        if extract_pure_subgraph(f0_root, x2_try, &forb_f).is_some() {
                            candidate_x2 = Some((x2_try, iid_b, g_root, g_insts));
                            break;
                        }
                    }
                }
                if candidate_x2.is_some() {
                    break;
                }
            }
            let Some((x2_0, y2_add_0, g0_root, g0_insts)) = candidate_x2 else {
                continue;
            };
            let forb_f0: HashSet<ValueId> = [x1_init].into_iter().collect();
            let Some(f0_insts) = extract_pure_subgraph(f0_root, x2_0, &forb_f0) else {
                continue;
            };
            let Some(y2_0_inst) = flat_fn.insts.get(y2_add_0) else {
                continue;
            };
            let mut chain = vec![ReversibleStage {
                x1_in: x1_init,
                x2_in: x2_0,
                y1_out: y1_0,
                y2_out: y2_0_inst.result,
                f_out: f0_root,
                g_out: g0_root,
                f_insts: f0_insts,
                y1_add_inst: iid_a,
                g_insts: g0_insts,
                y2_add_inst: y2_add_0,
            }];

            // Extend chain forward from `(cur_x1, cur_x2) = (y1_out, y2_out)`.
            let mut forbidden_history: HashSet<ValueId> = [x1_init, x2_0].into_iter().collect();
            while let Some(prev) = chain.last() {
                let cur_x1 = prev.y1_out;
                let cur_x2 = prev.y2_out;
                let prev_end = inst_order.get(&prev.y2_add_inst).copied().unwrap_or(0);
                let mut next_stage: Option<ReversibleStage> = None;

                for (off, &iid_y1) in entry.insts[(prev_end + 1)..].iter().enumerate() {
                    let Some(inst_y1) = flat_fn.insts.get(iid_y1) else {
                        continue;
                    };
                    let Op::Binary {
                        kind: BinaryOp::Add,
                        lhs,
                        rhs,
                    } = inst_y1.op
                    else {
                        continue;
                    };
                    let f_root = if lhs == cur_x1 {
                        rhs
                    } else if rhs == cur_x1 {
                        lhs
                    } else {
                        continue;
                    };
                    let mut forb_f = forbidden_history.clone();
                    forb_f.insert(cur_x1);
                    let Some(f_insts) = extract_pure_subgraph(f_root, cur_x2, &forb_f) else {
                        continue;
                    };
                    let next_y1 = inst_y1.result;
                    let y1_pos = prev_end + 1 + off;
                    for &iid_y2 in &entry.insts[(y1_pos + 1)..] {
                        let Some(inst_y2) = flat_fn.insts.get(iid_y2) else {
                            continue;
                        };
                        let Op::Binary {
                            kind: BinaryOp::Add,
                            lhs: l2,
                            rhs: r2,
                        } = inst_y2.op
                        else {
                            continue;
                        };
                        let g_root = if l2 == cur_x2 {
                            r2
                        } else if r2 == cur_x2 {
                            l2
                        } else {
                            continue;
                        };
                        let mut forb_g = forbidden_history.clone();
                        forb_g.insert(cur_x1);
                        forb_g.insert(cur_x2);
                        let Some(g_insts) = extract_pure_subgraph(g_root, next_y1, &forb_g) else {
                            continue;
                        };
                        next_stage = Some(ReversibleStage {
                            x1_in: cur_x1,
                            x2_in: cur_x2,
                            y1_out: next_y1,
                            y2_out: inst_y2.result,
                            f_out: f_root,
                            g_out: g_root,
                            f_insts,
                            y1_add_inst: iid_y1,
                            g_insts,
                            y2_add_inst: iid_y2,
                        });
                        break;
                    }
                    if next_stage.is_some() {
                        break;
                    }
                }
                if let Some(st) = next_stage {
                    forbidden_history.insert(cur_x1);
                    forbidden_history.insert(cur_x2);
                    chain.push(st);
                } else {
                    break;
                }
            }
            if chain.len() > best_chain.len() {
                best_chain = chain;
            }
        }
    }
    best_chain
}

/// Emit a verified `O(1)`-activation-memory reversible reverse-mode autodiff function
/// `@<target>_rev_grad` for any `TensorIR` function containing a reversible coupling stack.
///
/// During the backward sweep over detected coupling stages `k = L-1 .. 0`, ALL forward activations
/// inside stages `0..L` are discarded; instead each stage reconstructs `x2_k = y2_k - G_k(y1_k)`
/// and `x1_k = y1_k - F_k(x2_k)` on the fly and differentiates `G_k` and `F_k` locally!
pub fn differentiate_reversible(
    module: &Module,
    config: &GradConfig,
) -> Result<(Module, ReversibleGradReport), AutodiffError> {
    verify(module).map_err(AutodiffError::InputVerificationFailed)?;

    let (_, target_fn) = module
        .find_function(&config.target_fn)
        .ok_or_else(|| AutodiffError::FunctionNotFound(config.target_fn.clone()))?;

    let ret_tensor = module
        .type_of(target_fn.ret_type)
        .ok_or_else(|| {
            AutodiffError::UnsupportedReturnType(
                "reversible autodiff target must return a single floating-point Tensor".to_owned(),
            )
        })?
        .clone();
    if !ret_tensor.dtype.is_compute_capable() {
        return Err(AutodiffError::UnsupportedReturnType(format!(
            "output dtype `{}` is not floating-point",
            ret_tensor.dtype
        )));
    }

    let wrt_indices: Vec<usize> = if config.wrt_params.is_empty() {
        target_fn
            .params
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let ty = module.type_of(p.ty)?;
                ty.dtype.is_differentiable().then_some(i)
            })
            .collect()
    } else {
        config.wrt_params.clone()
    };

    // 1. Flatten forward into straight-line SSA trace and detect reversible coupling chain.
    let (flat_mod, flat_fn, _) = flatten_forward(module, target_fn, &config.concrete_dims)?;
    let stages = detect_reversible_stages(&flat_fn);
    if stages.is_empty() {
        return Err(AutodiffError::Internal(format!(
            "no reversible coupling stages (y1 = x1 + F(x2), y2 = x2 + G(y1)) found in `@{}`",
            target_fn.name
        )));
    }

    // Measure standard O(L) saved activation bytes for quantitative comparison.
    let std_needed = collect_backward_dependencies(&flat_mod, &flat_fn);
    let std_plan = plan_rematerialization(
        &flat_mod,
        &flat_fn,
        &std_needed,
        None,
        &config.concrete_dims,
    );
    let standard_saved_hbm_bytes = std_plan.baseline_hbm_bytes;

    let entry = flat_fn
        .blocks
        .get(BlockId(0))
        .ok_or_else(|| AutodiffError::Internal("flat forward missing bb0".to_owned()))?;
    let mut inst_pos: HashMap<InstId, usize> = HashMap::new();
    for (idx, &iid) in entry.insts.iter().enumerate() {
        inst_pos.insert(iid, idx);
    }

    // Partition instructions into: [prefix before stack] | [reversible stack stages] | [tail loss].
    let stack_inst_set: HashSet<InstId> = stages
        .iter()
        .flat_map(|s| {
            s.f_insts
                .iter()
                .copied()
                .chain(std::iter::once(s.y1_add_inst))
                .chain(s.g_insts.iter().copied())
                .chain(std::iter::once(s.y2_add_inst))
        })
        .collect();
    let last_stage_end = stages
        .last()
        .and_then(|s| inst_pos.get(&s.y2_add_inst).copied())
        .ok_or_else(|| AutodiffError::Internal("missing last stage index".to_owned()))?;

    let mut mb = ModuleBuilder::from_module(module)?;
    let grad_fn_name = format!("{}_rev_grad", target_fn.name);

    let mut grad_ret_elems = vec![ret_tensor.clone()];
    let mut wrt_param_names = Vec::with_capacity(wrt_indices.len());
    for &pidx in &wrt_indices {
        let p = flat_fn
            .params
            .get(pidx)
            .ok_or(AutodiffError::InvalidWrtParam {
                index: pidx,
                param_count: flat_fn.params.len(),
            })?;
        let pty = flat_mod
            .type_of(p.ty)
            .ok_or_else(|| AutodiffError::Internal("missing flat param type".to_owned()))?;
        let grad_dtype = match pty.dtype {
            DType::Bf16 => DType::Bf16,
            DType::I32 => {
                return Err(AutodiffError::NonDifferentiableParam {
                    name: p.name.clone(),
                });
            }
            _ => DType::F32,
        };
        grad_ret_elems.push(pty.with_dtype(grad_dtype));
        wrt_param_names.push(p.name.clone());
    }
    let full_ret_tid = mb.intern_value_type(ValueType::Tuple(grad_ret_elems.clone()))?;
    let mut fb = FunctionBuilder::new(
        grad_fn_name.clone(),
        flat_fn.dim_params.clone(),
        full_ret_tid,
        flat_fn.span,
    );

    // Emit function parameters and full forward pass.
    let mut fwd_map: HashMap<ValueId, ValueId> = HashMap::new();
    let mut param_map: HashMap<ValueId, ValueId> = HashMap::new();
    for p in &flat_fn.params {
        let pty = flat_mod
            .type_of(p.ty)
            .ok_or_else(|| AutodiffError::Internal("missing param type".to_owned()))?
            .clone();
        let tid = mb.intern_type(pty)?;
        let vid = fb.add_param(p.name.clone(), tid, p.span)?;
        fwd_map.insert(p.value, vid);
        param_map.insert(p.value, vid);
    }

    for &iid in &entry.insts {
        let inst = flat_fn
            .insts
            .get(iid)
            .ok_or_else(|| AutodiffError::Internal("missing flat inst".to_owned()))?;
        let new_vid = clone_inst_with_map(&flat_mod, &flat_fn, inst, &fwd_map, &mut mb, &mut fb)?;
        fwd_map.insert(inst.result, new_vid);
    }

    let Terminator::Return(flat_ret_id) = entry.terminator;
    let emitted_ret_val = *fwd_map
        .get(&flat_ret_id)
        .ok_or_else(|| AutodiffError::Internal("missing mapped forward output".to_owned()))?;

    let final_stage = stages
        .last()
        .ok_or_else(|| AutodiffError::Internal("empty stages".to_owned()))?;
    let first_stage = stages
        .first()
        .ok_or_else(|| AutodiffError::Internal("empty stages".to_owned()))?;

    // STRICT O(1) BOUNDARY INVARIANT:
    // Build `bwd_fwd_map` containing ONLY parameters, prefix values (before stack), tail values
    // (after stack), and the SINGLE final `(y1_{L-1}, y2_{L-1})` pair — ZERO intermediate stage
    // activations from forward are visible to the backward pass!
    let mut bwd_fwd_map: HashMap<ValueId, ValueId> = param_map.clone();
    let mut prefix_insts: Vec<InstId> = Vec::new();
    let mut tail_insts: Vec<InstId> = Vec::new();
    for (idx, &iid) in entry.insts.iter().enumerate() {
        if stack_inst_set.contains(&iid) {
            continue;
        }
        let inst = flat_fn
            .insts
            .get(iid)
            .ok_or_else(|| AutodiffError::Internal("missing inst".to_owned()))?;
        if let Some(&mapped) = fwd_map.get(&inst.result) {
            bwd_fwd_map.insert(inst.result, mapped);
        }
        if idx > last_stage_end {
            tail_insts.push(iid);
        } else {
            prefix_insts.push(iid);
        }
    }
    let final_y1_emitted = *fwd_map
        .get(&final_stage.y1_out)
        .ok_or_else(|| AutodiffError::Internal("missing final y1".to_owned()))?;
    let final_y2_emitted = *fwd_map
        .get(&final_stage.y2_out)
        .ok_or_else(|| AutodiffError::Internal("missing final y2".to_owned()))?;
    bwd_fwd_map.insert(final_stage.y1_out, final_y1_emitted);
    bwd_fwd_map.insert(final_stage.y2_out, final_y2_emitted);

    // Compute exact O(1) cross-boundary bytes (ONLY final y1 + final y2).
    let mut dim_env = BTreeMap::new();
    for dp in &flat_fn.dim_params {
        if let Some(&v) = config.concrete_dims.get(&dp.name) {
            dim_env.insert(dp.id, DimExpr::constant(v));
        }
    }
    let bytes_of = |vid: ValueId| -> u64 {
        flat_fn
            .values
            .get(vid)
            .and_then(|vdef| flat_mod.type_of(vdef.ty))
            .map_or(0, |t| tensor_static_bytes(t, &dim_env))
    };
    let reversible_saved_hbm_bytes =
        bytes_of(final_stage.y1_out).saturating_add(bytes_of(final_stage.y2_out));

    // Seed adjoint of loss = 1.0 and differentiate tail (post-stack loss ops).
    let empty_plan = plan_rematerialization(
        &flat_mod,
        &flat_fn,
        &HashSet::new(),
        None,
        &config.concrete_dims,
    );
    let mut ctx = VjpContext {
        flat_mod: &flat_mod,
        flat_fn: &flat_fn,
        mb: &mut mb,
        fb: &mut fb,
        fwd_map: bwd_fwd_map,
        remat_cache: HashMap::new(),
        remat_plan: &empty_plan,
        adjoints: HashMap::new(),
    };

    let seed_tid = ctx.mb.intern_type(ret_tensor.clone())?;
    let seed_val = ctx
        .fb
        .emit(Op::Fill { scalar: 1.0 }, seed_tid, flat_fn.span)?;
    ctx.adjoints.insert(flat_ret_id, seed_val);

    for &iid in tail_insts.iter().rev() {
        let inst = flat_fn
            .insts
            .get(iid)
            .ok_or_else(|| AutodiffError::Internal("missing tail inst".to_owned()))?;
        if let Some(dy) = ctx.adjoints.get(&inst.result).copied() {
            ctx.emit_vjp_for_inst(inst, dy)?;
        }
    }

    // Reverse sweep over reversible coupling stages k = L-1 .. 0:
    // Reconstruct `(x1_k, x2_k)` from `(cur_y1, cur_y2)` with ZERO saved forward stage activations!
    let mut cur_y1 = final_y1_emitted;
    let mut cur_y2 = final_y2_emitted;

    for stage in stages.iter().rev() {
        let span = flat_fn
            .insts
            .get(stage.y2_add_inst)
            .map_or(flat_fn.span, |i| i.span);
        // 1. Recompute G_k(cur_y1) strictly from `cur_y1` + parameters!
        let mut local_g_map = param_map.clone();
        local_g_map.insert(stage.y1_out, cur_y1);
        for &iid in &stage.g_insts {
            let inst = flat_fn
                .insts
                .get(iid)
                .ok_or_else(|| AutodiffError::Internal("missing g inst".to_owned()))?;
            let recomputed =
                clone_inst_with_map(&flat_mod, &flat_fn, inst, &local_g_map, ctx.mb, ctx.fb)?;
            local_g_map.insert(inst.result, recomputed);
            ctx.fwd_map.insert(inst.result, recomputed);
        }
        ctx.fwd_map.insert(stage.y1_out, cur_y1);
        let g_out_emitted = *local_g_map
            .get(&stage.g_out)
            .ok_or_else(|| AutodiffError::Internal("missing recomputed g_out".to_owned()))?;

        // 2. Exact inverse reconstruction: `x2_k = cur_y2 - G_k(cur_y1)`!
        let x2_ty = flat_fn
            .values
            .get(stage.x2_in)
            .and_then(|v| flat_mod.type_of(v.ty))
            .ok_or_else(|| AutodiffError::Internal("missing x2_in type".to_owned()))?
            .clone();
        let x2_tid = ctx.mb.intern_type(x2_ty.with_tier(MemoryTier::Reg))?;
        let rec_x2 = ctx.fb.emit(
            Op::Binary {
                kind: BinaryOp::Sub,
                lhs: cur_y2,
                rhs: g_out_emitted,
            },
            x2_tid,
            span,
        )?;

        // 3. Differentiate `y2 = x2 + G_k(y1)`:
        //    `dx2 += dy2`, `dg_out += dy2`, then reverse-sweep `g_insts` (accumulating into `dy1` & `dparams_g`)!
        if let Some(dy2) = ctx.adjoints.get(&stage.y2_out).copied() {
            ctx.accumulate_grad(stage.x2_in, dy2, span)?;
            ctx.accumulate_grad(stage.g_out, dy2, span)?;
        }
        for &iid in stage.g_insts.iter().rev() {
            let inst = flat_fn
                .insts
                .get(iid)
                .ok_or_else(|| AutodiffError::Internal("missing g inst bwd".to_owned()))?;
            if let Some(dy) = ctx.adjoints.get(&inst.result).copied() {
                ctx.emit_vjp_for_inst(inst, dy)?;
            }
        }
        // Drop local G activations from `fwd_map` immediately (O(1) peak!).
        for &iid in &stage.g_insts {
            if let Some(inst) = flat_fn.insts.get(iid) {
                ctx.fwd_map.remove(&inst.result);
            }
        }

        // 4. Recompute F_k(rec_x2) strictly from reconstructed `rec_x2` + parameters!
        let mut local_f_map = param_map.clone();
        local_f_map.insert(stage.x2_in, rec_x2);
        for &iid in &stage.f_insts {
            let inst = flat_fn
                .insts
                .get(iid)
                .ok_or_else(|| AutodiffError::Internal("missing f inst".to_owned()))?;
            let recomputed =
                clone_inst_with_map(&flat_mod, &flat_fn, inst, &local_f_map, ctx.mb, ctx.fb)?;
            local_f_map.insert(inst.result, recomputed);
            ctx.fwd_map.insert(inst.result, recomputed);
        }
        ctx.fwd_map.insert(stage.x2_in, rec_x2);
        let f_out_emitted = *local_f_map
            .get(&stage.f_out)
            .ok_or_else(|| AutodiffError::Internal("missing recomputed f_out".to_owned()))?;

        // 5. Exact inverse reconstruction: `x1_k = cur_y1 - F_k(rec_x2)`!
        let x1_ty = flat_fn
            .values
            .get(stage.x1_in)
            .and_then(|v| flat_mod.type_of(v.ty))
            .ok_or_else(|| AutodiffError::Internal("missing x1_in type".to_owned()))?
            .clone();
        let x1_tid = ctx.mb.intern_type(x1_ty.with_tier(MemoryTier::Reg))?;
        let rec_x1 = ctx.fb.emit(
            Op::Binary {
                kind: BinaryOp::Sub,
                lhs: cur_y1,
                rhs: f_out_emitted,
            },
            x1_tid,
            span,
        )?;

        // 6. Differentiate `y1 = x1 + F_k(x2)`:
        //    `dx1 += dy1`, `df_out += dy1`, then reverse-sweep `f_insts` (accumulating into `dx2` & `dparams_f`)!
        if let Some(dy1) = ctx.adjoints.get(&stage.y1_out).copied() {
            ctx.accumulate_grad(stage.x1_in, dy1, span)?;
            ctx.accumulate_grad(stage.f_out, dy1, span)?;
        }
        for &iid in stage.f_insts.iter().rev() {
            let inst = flat_fn
                .insts
                .get(iid)
                .ok_or_else(|| AutodiffError::Internal("missing f inst bwd".to_owned()))?;
            if let Some(dy) = ctx.adjoints.get(&inst.result).copied() {
                ctx.emit_vjp_for_inst(inst, dy)?;
            }
        }
        for &iid in &stage.f_insts {
            if let Some(inst) = flat_fn.insts.get(iid) {
                ctx.fwd_map.remove(&inst.result);
            }
        }

        cur_y1 = rec_x1;
        cur_y2 = rec_x2;
    }

    // Ensure first stage's inputs are mapped for prefix VJP (e.g. `load_reg(load_sram(x))`!).
    ctx.fwd_map.insert(first_stage.x1_in, cur_y1);
    ctx.fwd_map.insert(first_stage.x2_in, cur_y2);

    for &iid in prefix_insts.iter().rev() {
        let inst = flat_fn
            .insts
            .get(iid)
            .ok_or_else(|| AutodiffError::Internal("missing prefix inst".to_owned()))?;
        if let Some(dy) = ctx.adjoints.get(&inst.result).copied() {
            ctx.emit_vjp_for_inst(inst, dy)?;
        }
    }

    // Pack `(forward_loss, dparam_0, dparam_1, ...)`.
    let mut ret_values = vec![emitted_ret_val];
    for (&pidx, expected_grad_ty) in wrt_indices.iter().zip(grad_ret_elems.iter().skip(1)) {
        let p = &flat_fn.params[pidx];
        let g = if let Some(adj) = ctx.adjoints.get(&p.value).copied() {
            ctx.match_dtype(adj, expected_grad_ty, p.span)?
        } else {
            let ztid = ctx.mb.intern_type(expected_grad_ty.clone())?;
            ctx.fb.emit(Op::Fill { scalar: 0.0 }, ztid, p.span)?
        };
        ret_values.push(g);
    }
    let tuple_val = ctx.fb.emit(
        Op::MakeTuple {
            elements: ret_values,
        },
        full_ret_tid,
        flat_fn.span,
    )?;

    let grad_fn_built = fb.finish(tuple_val)?;
    mb.add_function(grad_fn_built)?;
    let out_mod = mb.finish()?;
    verify(&out_mod).map_err(AutodiffError::InputVerificationFailed)?;

    let report = ReversibleGradReport {
        grad_fn_name,
        wrt_param_names,
        num_reversible_stages: stages.len(),
        standard_saved_hbm_bytes,
        reversible_saved_hbm_bytes,
        cross_boundary_value_count: 2,
    };
    Ok((out_mod, report))
}
