use std::collections::{HashMap, HashSet};

use strata_ir::{
    BlockId, Function, FunctionBuilder, Inst, InstId, IrBuildError, LoopBounds, Module,
    ModuleBuilder, Op, Terminator, ValueId,
};

/// Collect every SSA `ValueId` directly read by `op` (including inside nested `ForLoop` bodies).
#[must_use]
pub(crate) fn direct_operands(func: &Function, op: &Op) -> Vec<ValueId> {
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
        Op::Call { args, .. } => args.clone(),
        Op::ForLoop {
            init_args, body, ..
        } => {
            let mut ops = init_args.clone();
            for &iid in &body.insts {
                if let Some(inner) = func.insts.get(iid) {
                    ops.extend(direct_operands(func, &inner.op));
                }
            }
            ops.extend(&body.yield_values);
            ops
        }
    }
}

/// Remap every operand `ValueId` inside `op` using `map`.
pub(crate) fn remap_op(op: &Op, map: &HashMap<ValueId, ValueId>) -> Result<Op, IrBuildError> {
    let get = |v: ValueId| -> Result<ValueId, IrBuildError> {
        map.get(&v)
            .copied()
            .ok_or_else(|| IrBuildError::Internal(format!("unmapped SSA value {v}")))
    };
    Ok(match op {
        Op::ConstTensor { data } => Op::ConstTensor { data: data.clone() },
        Op::Fill { scalar } => Op::Fill { scalar: *scalar },
        Op::MoveTier { src, from, to } => Op::MoveTier {
            src: get(*src)?,
            from: *from,
            to: *to,
        },
        Op::MatMul { lhs, rhs } => Op::MatMul {
            lhs: get(*lhs)?,
            rhs: get(*rhs)?,
        },
        Op::Binary { kind, lhs, rhs } => Op::Binary {
            kind: *kind,
            lhs: get(*lhs)?,
            rhs: get(*rhs)?,
        },
        Op::Unary { kind, input } => Op::Unary {
            kind: *kind,
            input: get(*input)?,
        },
        Op::Reduce { kind, input, axis } => Op::Reduce {
            kind: *kind,
            input: get(*input)?,
            axis: *axis,
        },
        Op::Broadcast { input, target } => Op::Broadcast {
            input: get(*input)?,
            target: target.clone(),
        },
        Op::Reshape { input, target } => Op::Reshape {
            input: get(*input)?,
            target: target.clone(),
        },
        Op::Transpose { input, dim0, dim1 } => Op::Transpose {
            input: get(*input)?,
            dim0: *dim0,
            dim1: *dim1,
        },
        Op::Slice {
            input,
            axis,
            start,
            len,
        } => Op::Slice {
            input: get(*input)?,
            axis: *axis,
            start: start.clone(),
            len: len.clone(),
        },
        Op::Concat { lhs, rhs, axis } => Op::Concat {
            lhs: get(*lhs)?,
            rhs: get(*rhs)?,
            axis: *axis,
        },
        Op::Gather { src, indices, axis } => Op::Gather {
            src: get(*src)?,
            indices: get(*indices)?,
            axis: *axis,
        },
        Op::ScatterAdd {
            dst,
            indices,
            src,
            axis,
        } => Op::ScatterAdd {
            dst: get(*dst)?,
            indices: get(*indices)?,
            src: get(*src)?,
            axis: *axis,
        },
        Op::Cast { input, target } => Op::Cast {
            input: get(*input)?,
            target: *target,
        },
        Op::UnpackT158 { input, target } => Op::UnpackT158 {
            input: get(*input)?,
            target: *target,
        },
        Op::PackT158 { input } => Op::PackT158 {
            input: get(*input)?,
        },
        Op::PackT158Layout { input, layout } => Op::PackT158Layout {
            input: get(*input)?,
            layout: *layout,
        },
        Op::UnpackSubByte { input, target } => Op::UnpackSubByte {
            input: get(*input)?,
            target: *target,
        },
        Op::PackSubByte { input, target } => Op::PackSubByte {
            input: get(*input)?,
            target: *target,
        },
        Op::RouteTopK { logits, top_k } => Op::RouteTopK {
            logits: get(*logits)?,
            top_k: *top_k,
        },
        Op::JaggedGather {
            src,
            route,
            weighted,
        } => Op::JaggedGather {
            src: get(*src)?,
            route: get(*route)?,
            weighted: *weighted,
        },
        Op::GroupedMatMul { lhs, rhs } => Op::GroupedMatMul {
            lhs: get(*lhs)?,
            rhs: get(*rhs)?,
        },
        Op::GroupedMatMulGradW { lhs, grad_out } => Op::GroupedMatMulGradW {
            lhs: get(*lhs)?,
            grad_out: get(*grad_out)?,
        },
        Op::JaggedScatterAdd {
            src,
            route,
            weighted,
        } => Op::JaggedScatterAdd {
            src: get(*src)?,
            route: get(*route)?,
            weighted: *weighted,
        },
        Op::RouteTopKGrad {
            routed_out,
            grad_y,
            route,
        } => Op::RouteTopKGrad {
            routed_out: get(*routed_out)?,
            grad_y: get(*grad_y)?,
            route: get(*route)?,
        },
        Op::JaggedFill { like, scalar } => Op::JaggedFill {
            like: get(*like)?,
            scalar: *scalar,
        },
        Op::Collective {
            kind,
            input,
            axis,
            world_size,
        } => Op::Collective {
            kind: *kind,
            input: get(*input)?,
            axis: *axis,
            world_size: *world_size,
        },
        Op::Fwht { input, block_size } => Op::Fwht {
            input: get(*input)?,
            block_size: *block_size,
        },
        Op::MakeTuple { elements } => {
            let mut out = Vec::with_capacity(elements.len());
            for &e in elements {
                out.push(get(e)?);
            }
            Op::MakeTuple { elements: out }
        }
        Op::TupleGet { tuple, index } => Op::TupleGet {
            tuple: get(*tuple)?,
            index: *index,
        },
        Op::Call {
            callee,
            dim_args,
            args,
        } => {
            let mut out = Vec::with_capacity(args.len());
            for &a in args {
                out.push(get(a)?);
            }
            Op::Call {
                callee: *callee,
                dim_args: dim_args.clone(),
                args: out,
            }
        }
        Op::ForLoop { .. } => {
            return Err(IrBuildError::Internal(
                "ForLoop must be rebuilt via rebuild_inst_list".to_owned(),
            ));
        }
    })
}

/// Rebuild a function keeping only instructions in `keep` (when `Some`) and applying value aliases.
pub(crate) fn rebuild_function(
    src_mod: &Module,
    src_fn: &Function,
    mb: &mut ModuleBuilder,
    aliases: &HashMap<ValueId, ValueId>,
    keep: Option<&HashSet<InstId>>,
) -> Result<Function, IrBuildError> {
    let ret_vty = src_mod
        .value_type_of(src_fn.ret_type)
        .ok_or_else(|| IrBuildError::Internal("missing ret type".to_owned()))?
        .clone();
    let ret_tid = mb.intern_value_type(ret_vty)?;
    let mut fb = FunctionBuilder::new(
        src_fn.name.clone(),
        src_fn.dim_params.clone(),
        ret_tid,
        src_fn.span,
    );
    fb.set_step_megakernel(src_fn.is_step_megakernel, src_fn.vram_cap_bytes);

    let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
    for p in &src_fn.params {
        let pty = src_mod
            .value_type_of(p.ty)
            .ok_or_else(|| IrBuildError::Internal("missing param type".to_owned()))?
            .clone();
        let tid = mb.intern_value_type(pty)?;
        let vid = fb.add_param(p.name.clone(), tid, p.span)?;
        val_map.insert(p.value, vid);
    }

    let entry = src_fn
        .blocks
        .get(BlockId(0))
        .ok_or_else(|| IrBuildError::Internal("missing entry bb0".to_owned()))?;
    rebuild_inst_list(
        src_mod,
        src_fn,
        &entry.insts,
        mb,
        &mut fb,
        &mut val_map,
        aliases,
        keep,
    )?;

    let Terminator::Return(ret_id) = entry.terminator;
    let resolved_ret = resolve_alias(ret_id, aliases);
    let new_ret = *val_map
        .get(&resolved_ret)
        .ok_or_else(|| IrBuildError::Internal(format!("missing remapped ret {ret_id}")))?;
    fb.finish(new_ret)
}

#[allow(clippy::too_many_arguments)]
fn rebuild_inst_list(
    src_mod: &Module,
    src_fn: &Function,
    inst_ids: &[InstId],
    mb: &mut ModuleBuilder,
    fb: &mut FunctionBuilder,
    val_map: &mut HashMap<ValueId, ValueId>,
    aliases: &HashMap<ValueId, ValueId>,
    keep: Option<&HashSet<InstId>>,
) -> Result<(), IrBuildError> {
    for &iid in inst_ids {
        let inst: &Inst = src_fn
            .insts
            .get(iid)
            .ok_or_else(|| IrBuildError::Internal(format!("missing inst {iid}")))?;

        if let Some(&alias_target) = aliases.get(&inst.result) {
            let root = resolve_alias(alias_target, aliases);
            if let Some(&mapped) = val_map.get(&root) {
                val_map.insert(inst.result, mapped);
                continue;
            }
        }
        if let Some(keep_set) = keep
            && !keep_set.contains(&iid)
        {
            continue;
        }

        let orig_tid = src_fn
            .values
            .get(inst.result)
            .ok_or_else(|| IrBuildError::Internal("missing val def".to_owned()))?
            .ty;
        let orig_vty = src_mod
            .value_type_of(orig_tid)
            .ok_or_else(|| IrBuildError::Internal("missing value type".to_owned()))?
            .clone();
        let new_tid = mb.intern_value_type(orig_vty)?;

        let new_vid = if let Op::ForLoop {
            start,
            end,
            step,
            init_args,
            body,
        } = &inst.op
        {
            let mut mapped_inits = Vec::with_capacity(init_args.len());
            let mut init_tids = Vec::with_capacity(init_args.len());
            for &arg in init_args {
                let r = resolve_alias(arg, aliases);
                let mv = *val_map
                    .get(&r)
                    .ok_or_else(|| IrBuildError::Internal("missing loop init".to_owned()))?;
                mapped_inits.push(mv);
                let tid = fb
                    .value_type_id(mv)
                    .ok_or_else(|| IrBuildError::Internal("missing loop init ty".to_owned()))?;
                init_tids.push(tid);
            }
            let new_params = fb.begin_loop(body.iv.clone(), &init_tids, inst.span)?;
            for (&old_p, &new_p) in body.iter_params.iter().zip(&new_params) {
                val_map.insert(old_p, new_p);
            }
            rebuild_inst_list(src_mod, src_fn, &body.insts, mb, fb, val_map, aliases, keep)?;
            let mut mapped_yields = Vec::with_capacity(body.yield_values.len());
            for &yv in &body.yield_values {
                let r = resolve_alias(yv, aliases);
                let mv = *val_map
                    .get(&r)
                    .ok_or_else(|| IrBuildError::Internal("missing loop yield".to_owned()))?;
                mapped_yields.push(mv);
            }
            fb.end_loop(
                LoopBounds {
                    start: start.clone(),
                    end: end.clone(),
                    step: step.clone(),
                },
                mapped_inits,
                mapped_yields,
                new_tid,
                inst.span,
            )?
        } else {
            let mut resolved_map = val_map.clone();
            for (&orig, &target) in aliases {
                let root = resolve_alias(target, aliases);
                if let Some(&mapped) = val_map.get(&root) {
                    resolved_map.insert(orig, mapped);
                }
            }
            let new_op = remap_op(&inst.op, &resolved_map)?;
            fb.emit(new_op, new_tid, inst.span)?
        };

        val_map.insert(inst.result, new_vid);
    }
    Ok(())
}

pub(crate) fn resolve_alias(mut vid: ValueId, aliases: &HashMap<ValueId, ValueId>) -> ValueId {
    let mut guard = 0;
    while let Some(&next) = aliases.get(&vid) {
        if next == vid || guard > 64 {
            break;
        }
        vid = next;
        guard += 1;
    }
    vid
}
