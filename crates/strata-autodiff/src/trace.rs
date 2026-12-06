use std::collections::{BTreeMap, HashMap};

use strata_ir::{
    BlockId, Function, FunctionBuilder, InstId, Module, ModuleBuilder, Op, Terminator, ValueId,
};
use strata_types::{DimExpr, DimVarId, SliceStart, ValueType};

use crate::error::AutodiffError;

/// A contiguous flattened `ForLoop` iteration region eligible for automatic activation checkpointing.
#[derive(Debug, Clone)]
pub(crate) struct CheckpointRegion {
    pub(crate) inst_start: usize,
    pub(crate) inst_end: usize,
    pub(crate) in_anchors: Vec<ValueId>,
    pub(crate) out_anchors: Vec<ValueId>,
}

/// Flatten a target function into a single-block, call-inlined, loop-unrolled SSA forward trace,
/// returning any multi-iteration `ForLoop` regions as automatic activation-checkpoint boundaries.
pub(crate) fn flatten_forward(
    module: &Module,
    target_fn: &Function,
    concrete_dims: &BTreeMap<String, u64>,
) -> Result<(Module, Function, Vec<CheckpointRegion>), AutodiffError> {
    let mut mb = ModuleBuilder::new();
    let ret_ty = mb.intern_value_type(
        module
            .value_type_of(target_fn.ret_type)
            .ok_or_else(|| AutodiffError::Internal("missing return type".to_owned()))?
            .clone(),
    )?;

    let mut fb = FunctionBuilder::new(
        format!("{}_flat_fwd", target_fn.name),
        target_fn.dim_params.clone(),
        ret_ty,
        target_fn.span,
    );

    let mut dim_env: BTreeMap<DimVarId, DimExpr> = BTreeMap::new();
    for dp in &target_fn.dim_params {
        if let Some(&val) = concrete_dims.get(&dp.name) {
            dim_env.insert(dp.id, DimExpr::constant(val));
        } else {
            dim_env.insert(dp.id, DimExpr::var(dp.id));
        }
    }

    let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
    for p in &target_fn.params {
        let pty = module
            .value_type_of(p.ty)
            .ok_or_else(|| AutodiffError::Internal("missing param type".to_owned()))?
            .clone();
        let tid = mb.intern_value_type(pty)?;
        let new_vid = fb.add_param(p.name.clone(), tid, p.span)?;
        val_map.insert(p.value, new_vid);
    }

    let entry = target_fn
        .blocks
        .get(BlockId(0))
        .ok_or_else(|| AutodiffError::Internal("missing entry block bb0".to_owned()))?;
    let loop_env: HashMap<String, u64> = HashMap::new();
    let mut tuple_elems: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    let mut regions: Vec<CheckpointRegion> = Vec::new();

    inline_inst_list(
        module,
        target_fn,
        &entry.insts,
        &dim_env,
        &loop_env,
        &mut val_map,
        &mut tuple_elems,
        &mut regions,
        &mut mb,
        &mut fb,
    )?;

    let Terminator::Return(ret_id) = entry.terminator;
    let mapped_ret = *val_map
        .get(&ret_id)
        .ok_or_else(|| AutodiffError::Internal("unmapped return value".to_owned()))?;
    let flat_fn = fb.finish(mapped_ret)?;
    mb.add_function(flat_fn.clone())?;
    let flat_mod = mb.finish()?;
    Ok((flat_mod, flat_fn, regions))
}

#[allow(clippy::too_many_arguments)]
fn inline_inst_list(
    module: &Module,
    src_fn: &Function,
    inst_ids: &[InstId],
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    loop_env: &HashMap<String, u64>,
    val_map: &mut HashMap<ValueId, ValueId>,
    tuple_elems: &mut HashMap<ValueId, Vec<ValueId>>,
    regions: &mut Vec<CheckpointRegion>,
    mb: &mut ModuleBuilder,
    fb: &mut FunctionBuilder,
) -> Result<(), AutodiffError> {
    for &inst_id in inst_ids {
        let inst = src_fn
            .insts
            .get(inst_id)
            .ok_or_else(|| AutodiffError::Internal(format!("missing inst {inst_id}")))?;
        let orig_ty_id = src_fn
            .values
            .get(inst.result)
            .ok_or_else(|| AutodiffError::Internal(format!("missing val {}", inst.result)))?
            .ty;
        let orig_vty = module
            .value_type_of(orig_ty_id)
            .ok_or_else(|| AutodiffError::Internal(format!("missing type {orig_ty_id}")))?;
        let sub_vty = orig_vty.substitute(dim_env).ok_or_else(|| {
            AutodiffError::Internal("dimension substitution failed during flattening".to_owned())
        })?;
        let res_ty_id = mb.intern_value_type(sub_vty.clone())?;

        let map_val =
            |v: ValueId, vm: &HashMap<ValueId, ValueId>| -> Result<ValueId, AutodiffError> {
                vm.get(&v)
                    .copied()
                    .ok_or_else(|| AutodiffError::Internal(format!("unmapped SSA value {v}")))
            };

        let new_vid = match &inst.op {
            Op::ConstTensor { data } => {
                fb.emit(Op::ConstTensor { data: data.clone() }, res_ty_id, inst.span)?
            }
            Op::Fill { scalar } => fb.emit(Op::Fill { scalar: *scalar }, res_ty_id, inst.span)?,
            Op::MoveTier { src, from, to } => fb.emit(
                Op::MoveTier {
                    src: map_val(*src, val_map)?,
                    from: *from,
                    to: *to,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::MatMul { lhs, rhs } => fb.emit(
                Op::MatMul {
                    lhs: map_val(*lhs, val_map)?,
                    rhs: map_val(*rhs, val_map)?,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::Binary { kind, lhs, rhs } => fb.emit(
                Op::Binary {
                    kind: *kind,
                    lhs: map_val(*lhs, val_map)?,
                    rhs: map_val(*rhs, val_map)?,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::Unary { kind, input } => fb.emit(
                Op::Unary {
                    kind: *kind,
                    input: map_val(*input, val_map)?,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::Reduce { kind, input, axis } => fb.emit(
                Op::Reduce {
                    kind: *kind,
                    input: map_val(*input, val_map)?,
                    axis: *axis,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::Broadcast { input, target } => {
                let target_sub = target.substitute(dim_env).ok_or_else(|| {
                    AutodiffError::Internal("broadcast shape substitution failed".to_owned())
                })?;
                fb.emit(
                    Op::Broadcast {
                        input: map_val(*input, val_map)?,
                        target: target_sub,
                    },
                    res_ty_id,
                    inst.span,
                )?
            }
            Op::Reshape { input, target } => {
                let target_sub = target.substitute(dim_env).ok_or_else(|| {
                    AutodiffError::Internal("reshape shape substitution failed".to_owned())
                })?;
                fb.emit(
                    Op::Reshape {
                        input: map_val(*input, val_map)?,
                        target: target_sub,
                    },
                    res_ty_id,
                    inst.span,
                )?
            }
            Op::Transpose { input, dim0, dim1 } => fb.emit(
                Op::Transpose {
                    input: map_val(*input, val_map)?,
                    dim0: *dim0,
                    dim1: *dim1,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::Slice {
                input,
                axis,
                start,
                len,
            } => {
                let resolved_start = match start {
                    SliceStart::Const(v) => SliceStart::Const(*v),
                    SliceStart::Dim(d) => {
                        let sub = d.substitute(dim_env).ok_or_else(|| {
                            AutodiffError::Internal("slice dim substitution failed".to_owned())
                        })?;
                        if let Some(c) = sub.as_const() {
                            SliceStart::Const(c)
                        } else {
                            SliceStart::Dim(sub)
                        }
                    }
                    SliceStart::LoopVar { var, scale, bias } => {
                        let iv = *loop_env.get(var).ok_or_else(|| {
                            AutodiffError::Internal(format!("unbound loop var `{var}`"))
                        })?;
                        SliceStart::Const(iv.saturating_mul(*scale).saturating_add(*bias))
                    }
                };
                let len_sub = len.substitute(dim_env).ok_or_else(|| {
                    AutodiffError::Internal("slice len substitution failed".to_owned())
                })?;
                fb.emit(
                    Op::Slice {
                        input: map_val(*input, val_map)?,
                        axis: *axis,
                        start: resolved_start,
                        len: len_sub,
                    },
                    res_ty_id,
                    inst.span,
                )?
            }
            Op::Concat { lhs, rhs, axis } => fb.emit(
                Op::Concat {
                    lhs: map_val(*lhs, val_map)?,
                    rhs: map_val(*rhs, val_map)?,
                    axis: *axis,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::Gather { src, indices, axis } => fb.emit(
                Op::Gather {
                    src: map_val(*src, val_map)?,
                    indices: map_val(*indices, val_map)?,
                    axis: *axis,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::ScatterAdd {
                dst,
                indices,
                src,
                axis,
            } => fb.emit(
                Op::ScatterAdd {
                    dst: map_val(*dst, val_map)?,
                    indices: map_val(*indices, val_map)?,
                    src: map_val(*src, val_map)?,
                    axis: *axis,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::Cast { input, target } => fb.emit(
                Op::Cast {
                    input: map_val(*input, val_map)?,
                    target: *target,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::UnpackT158 { input, target } => fb.emit(
                Op::UnpackT158 {
                    input: map_val(*input, val_map)?,
                    target: *target,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::PackT158 { input } => fb.emit(
                Op::PackT158 {
                    input: map_val(*input, val_map)?,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::PackT158Layout { input, layout } => fb.emit(
                Op::PackT158Layout {
                    input: map_val(*input, val_map)?,
                    layout: *layout,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::UnpackSubByte { input, target } => fb.emit(
                Op::UnpackSubByte {
                    input: map_val(*input, val_map)?,
                    target: *target,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::PackSubByte { input, target } => fb.emit(
                Op::PackSubByte {
                    input: map_val(*input, val_map)?,
                    target: *target,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::RouteTopK { logits, top_k } => fb.emit(
                Op::RouteTopK {
                    logits: map_val(*logits, val_map)?,
                    top_k: *top_k,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::JaggedGather {
                src,
                route,
                weighted,
            } => fb.emit(
                Op::JaggedGather {
                    src: map_val(*src, val_map)?,
                    route: map_val(*route, val_map)?,
                    weighted: *weighted,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::GroupedMatMul { lhs, rhs } => fb.emit(
                Op::GroupedMatMul {
                    lhs: map_val(*lhs, val_map)?,
                    rhs: map_val(*rhs, val_map)?,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::GroupedMatMulGradW { lhs, grad_out } => fb.emit(
                Op::GroupedMatMulGradW {
                    lhs: map_val(*lhs, val_map)?,
                    grad_out: map_val(*grad_out, val_map)?,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::JaggedScatterAdd {
                src,
                route,
                weighted,
            } => fb.emit(
                Op::JaggedScatterAdd {
                    src: map_val(*src, val_map)?,
                    route: map_val(*route, val_map)?,
                    weighted: *weighted,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::RouteTopKGrad {
                routed_out,
                grad_y,
                route,
            } => fb.emit(
                Op::RouteTopKGrad {
                    routed_out: map_val(*routed_out, val_map)?,
                    grad_y: map_val(*grad_y, val_map)?,
                    route: map_val(*route, val_map)?,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::JaggedFill { like, scalar } => fb.emit(
                Op::JaggedFill {
                    like: map_val(*like, val_map)?,
                    scalar: *scalar,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::Collective {
                kind,
                input,
                axis,
                world_size,
            } => fb.emit(
                Op::Collective {
                    kind: *kind,
                    input: map_val(*input, val_map)?,
                    axis: *axis,
                    world_size: *world_size,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::Fwht { input, block_size } => fb.emit(
                Op::Fwht {
                    input: map_val(*input, val_map)?,
                    block_size: *block_size,
                },
                res_ty_id,
                inst.span,
            )?,
            Op::MakeTuple { elements } => {
                let mut mapped = Vec::with_capacity(elements.len());
                for &e in elements {
                    mapped.push(map_val(e, val_map)?);
                }
                let vid = fb.emit(
                    Op::MakeTuple {
                        elements: mapped.clone(),
                    },
                    res_ty_id,
                    inst.span,
                )?;
                tuple_elems.insert(vid, mapped);
                vid
            }
            Op::TupleGet { tuple, index } => {
                let mapped_tuple = map_val(*tuple, val_map)?;
                if let Some(elems) = tuple_elems.get(&mapped_tuple)
                    && let Some(&elem_vid) = elems.get(*index)
                {
                    elem_vid
                } else {
                    fb.emit(
                        Op::TupleGet {
                            tuple: mapped_tuple,
                            index: *index,
                        },
                        res_ty_id,
                        inst.span,
                    )?
                }
            }
            Op::Call {
                callee,
                dim_args,
                args,
            } => {
                let callee_fn = module
                    .functions
                    .get(*callee)
                    .ok_or_else(|| AutodiffError::Internal(format!("missing callee {callee}")))?;
                let mut callee_dims: BTreeMap<DimVarId, DimExpr> = BTreeMap::new();
                for (dp, da) in callee_fn.dim_params.iter().zip(dim_args) {
                    let sub = da.substitute(dim_env).ok_or_else(|| {
                        AutodiffError::Internal("callee dim arg substitution failed".to_owned())
                    })?;
                    callee_dims.insert(dp.id, sub);
                }
                let mut callee_map: HashMap<ValueId, ValueId> = HashMap::new();
                for (param, &arg_vid) in callee_fn.params.iter().zip(args) {
                    callee_map.insert(param.value, map_val(arg_vid, val_map)?);
                }
                let callee_entry = callee_fn.blocks.get(BlockId(0)).ok_or_else(|| {
                    AutodiffError::Internal("callee missing entry block".to_owned())
                })?;
                inline_inst_list(
                    module,
                    callee_fn,
                    &callee_entry.insts,
                    &callee_dims,
                    &HashMap::new(),
                    &mut callee_map,
                    tuple_elems,
                    regions,
                    mb,
                    fb,
                )?;
                let Terminator::Return(callee_ret) = callee_entry.terminator;
                map_val(callee_ret, &callee_map)?
            }
            Op::ForLoop {
                start,
                end,
                step,
                init_args,
                body,
            } => {
                let s = start
                    .substitute(dim_env)
                    .and_then(|d| d.as_const())
                    .ok_or_else(|| {
                        AutodiffError::NonConcreteLoopBound(format!(
                            "loop start `{start}` must be concrete for autodiff"
                        ))
                    })?;
                let e = end
                    .substitute(dim_env)
                    .and_then(|d| d.as_const())
                    .ok_or_else(|| {
                        AutodiffError::NonConcreteLoopBound(format!(
                            "loop end `{end}` must be concrete for autodiff"
                        ))
                    })?;
                let st = step
                    .substitute(dim_env)
                    .and_then(|d| d.as_const())
                    .ok_or_else(|| {
                        AutodiffError::NonConcreteLoopBound(format!(
                            "loop step `{step}` must be concrete for autodiff"
                        ))
                    })?;
                if st == 0 {
                    return Err(AutodiffError::NonConcreteLoopBound("step is 0".to_owned()));
                }

                let mut carried: Vec<ValueId> = Vec::with_capacity(init_args.len());
                for &aid in init_args {
                    carried.push(map_val(aid, val_map)?);
                }
                let mut inner_loop_env = loop_env.clone();
                let mut cur = s;
                let multi_iter = e > s.saturating_add(st);
                while cur < e {
                    let inst_start = fb.emitted_entry_inst_count();
                    let in_anchors = carried.clone();
                    inner_loop_env.insert(body.iv.clone(), cur);
                    let mut iter_map = val_map.clone();
                    for (&pvid, &cval) in body.iter_params.iter().zip(&carried) {
                        iter_map.insert(pvid, cval);
                    }
                    inline_inst_list(
                        module,
                        src_fn,
                        &body.insts,
                        dim_env,
                        &inner_loop_env,
                        &mut iter_map,
                        tuple_elems,
                        regions,
                        mb,
                        fb,
                    )?;
                    let mut next_carried = Vec::with_capacity(body.yield_values.len());
                    for &yvid in &body.yield_values {
                        next_carried.push(map_val(yvid, &iter_map)?);
                    }
                    let inst_end = fb.emitted_entry_inst_count();
                    if multi_iter && inst_end > inst_start {
                        regions.push(CheckpointRegion {
                            inst_start,
                            inst_end,
                            in_anchors,
                            out_anchors: next_carried.clone(),
                        });
                    }
                    carried = next_carried;
                    cur = cur.saturating_add(st);
                }

                if carried.len() == 1 {
                    carried[0]
                } else {
                    match &sub_vty {
                        ValueType::Tuple(_) => {
                            let vid = fb.emit(
                                Op::MakeTuple {
                                    elements: carried.clone(),
                                },
                                res_ty_id,
                                inst.span,
                            )?;
                            tuple_elems.insert(vid, carried);
                            vid
                        }
                        ValueType::Tensor(_) | ValueType::Jagged(_) => {
                            return Err(AutodiffError::Internal(
                                "multi-carried loop with non-tuple result type".to_owned(),
                            ));
                        }
                    }
                }
            }
        };

        val_map.insert(inst.result, new_vid);
    }
    Ok(())
}
