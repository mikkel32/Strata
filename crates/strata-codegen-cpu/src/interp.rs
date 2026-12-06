use std::collections::{BTreeMap, HashMap};

use strata_ir::{
    BlockId, ConstTensorData, FuncId, Function, InstId, Module, Op, Terminator, ValueId, verify,
};
use strata_types::{DimExpr, DimVarId, Shape, SliceStart, ValueType};

use crate::error::CpuExecError;
use crate::layout_ops::{
    eval_broadcast, eval_concat, eval_gather, eval_reduce, eval_reshape, eval_scatter_add,
    eval_slice, eval_transpose,
};
use crate::moe_ops::{
    eval_grouped_matmul, eval_grouped_matmul_grad_w, eval_jagged_binary, eval_jagged_fill,
    eval_jagged_gather, eval_jagged_scatter_add, eval_jagged_unary, eval_route_topk,
    eval_route_topk_grad,
};
use crate::ops::{
    eval_binary, eval_cast, eval_fill, eval_matmul, eval_pack_subbyte, eval_pack_t158,
    eval_pack_t158_layout, eval_unary, eval_unpack_subbyte, eval_unpack_t158,
};
use crate::value::{JaggedValue, RuntimeValue, TensorData, TensorValue};

const MAX_CALL_DEPTH: usize = 64;

/// Verify and execute `@main` returning a single tensor on the deterministic CPU oracle.
pub fn run_main(module: &Module) -> Result<TensorValue, CpuExecError> {
    run_function(module, "main", &[])
}

/// Verify and execute the named function, unwrapping a single-tensor return value.
pub fn run_function(
    module: &Module,
    name: &str,
    args: &[TensorValue],
) -> Result<TensorValue, CpuExecError> {
    let val = run_function_value(module, name, args)?;
    val.into_tensor().ok_or_else(|| {
        CpuExecError::Internal(format!(
            "function `@{name}` returned a tuple; call `run_function_value` instead"
        ))
    })
}

/// Verify `module` and execute the named function, supporting single-tensor and tuple returns.
pub fn run_function_value(
    module: &Module,
    name: &str,
    args: &[TensorValue],
) -> Result<RuntimeValue, CpuExecError> {
    verify(module).map_err(CpuExecError::VerificationFailed)?;

    let (func_id, func) = module
        .find_function(name)
        .ok_or_else(|| CpuExecError::FunctionNotFound(name.to_owned()))?;

    if args.len() != func.params.len() {
        return Err(CpuExecError::ArityMismatch {
            function: name.to_owned(),
            expected: func.params.len(),
            found: args.len(),
        });
    }

    let mut dim_env: BTreeMap<DimVarId, DimExpr> = BTreeMap::new();
    for (param, arg) in func.params.iter().zip(args) {
        let param_ty = module
            .type_of(param.ty)
            .ok_or_else(|| CpuExecError::Internal(format!("missing type {}", param.ty)))?;
        if arg.dtype() != param_ty.dtype {
            return Err(CpuExecError::DTypeMismatch {
                expected: param_ty.dtype,
                found: arg.dtype(),
            });
        }
        if arg.tier != param_ty.tier {
            return Err(CpuExecError::TierMismatch {
                expected: param_ty.tier,
                found: arg.tier,
            });
        }
        if arg.shape.len() != param_ty.shape.rank() {
            return Err(CpuExecError::ShapeMismatch {
                expected: vec![0; param_ty.shape.rank()],
                found: arg.shape.clone(),
            });
        }
        for (pat_dim, &actual_usize) in param_ty.shape.dims().iter().zip(&arg.shape) {
            let act_expr = DimExpr::constant(actual_usize as u64);
            if !DimExpr::unify(pat_dim, &act_expr, &mut dim_env) {
                return Err(CpuExecError::ShapeMismatch {
                    expected: param_ty
                        .shape
                        .substitute(&dim_env)
                        .and_then(|s| s.concrete_dims())
                        .unwrap_or_default(),
                    found: arg.shape.clone(),
                });
            }
        }
    }

    for dp in &func.dim_params {
        if !dim_env.contains_key(&dp.id) {
            return Err(CpuExecError::UnresolvedDimParam {
                function: func.name.clone(),
                param_name: dp.name.clone(),
            });
        }
    }

    eval_function(module, func_id, &dim_env, args, 0)
}

struct ExecFrame<'a> {
    module: &'a Module,
    func: &'a Function,
    dim_env: &'a BTreeMap<DimVarId, DimExpr>,
    env: HashMap<ValueId, RuntimeValue>,
    loop_env: HashMap<String, u64>,
    depth: usize,
}

fn eval_function(
    module: &Module,
    func_id: FuncId,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    args: &[TensorValue],
    depth: usize,
) -> Result<RuntimeValue, CpuExecError> {
    if depth >= MAX_CALL_DEPTH {
        return Err(CpuExecError::RecursionLimitExceeded(MAX_CALL_DEPTH));
    }
    let func = module
        .functions
        .get(func_id)
        .ok_or_else(|| CpuExecError::Internal(format!("missing function {func_id}")))?;

    let mut env: HashMap<ValueId, RuntimeValue> = HashMap::new();
    for (param, arg) in func.params.iter().zip(args) {
        env.insert(param.value, RuntimeValue::Tensor(arg.clone()));
    }

    let entry = func
        .blocks
        .get(BlockId(0))
        .ok_or_else(|| CpuExecError::Internal(format!("function `{}` missing bb0", func.name)))?;

    let mut frame = ExecFrame {
        module,
        func,
        dim_env,
        env,
        loop_env: HashMap::new(),
        depth,
    };

    frame.eval_inst_list(&entry.insts)?;

    match entry.terminator {
        Terminator::Return(ret_id) => Ok(frame.lookup_val(ret_id)?.clone()),
    }
}

impl<'a> ExecFrame<'a> {
    fn lookup_val(&self, vid: ValueId) -> Result<&RuntimeValue, CpuExecError> {
        self.env
            .get(&vid)
            .ok_or_else(|| CpuExecError::Internal(format!("undefined runtime value {vid}")))
    }

    fn lookup_tensor(&self, vid: ValueId) -> Result<&TensorValue, CpuExecError> {
        self.lookup_val(vid)?.as_tensor().ok_or_else(|| {
            CpuExecError::Internal(format!(
                "expected tensor runtime value for {vid}, found jagged/tuple"
            ))
        })
    }

    fn lookup_jagged(&self, vid: ValueId) -> Result<&JaggedValue, CpuExecError> {
        self.lookup_val(vid)?.as_jagged().ok_or_else(|| {
            CpuExecError::Internal(format!(
                "expected jagged runtime value for {vid}, found tensor/tuple"
            ))
        })
    }

    fn eval_inst_list(&mut self, inst_ids: &[InstId]) -> Result<(), CpuExecError> {
        for &inst_id in inst_ids {
            let inst =
                self.func.insts.get(inst_id).ok_or_else(|| {
                    CpuExecError::Internal(format!("missing instruction {inst_id}"))
                })?;
            let res_ty_id = self
                .func
                .values
                .get(inst.result)
                .ok_or_else(|| CpuExecError::Internal(format!("missing value {}", inst.result)))?
                .ty;
            let res_vty = self
                .module
                .value_type_of(res_ty_id)
                .ok_or_else(|| CpuExecError::Internal(format!("missing type {res_ty_id}")))?;

            let result_val = match &inst.op {
                Op::ConstTensor { data } => {
                    let res_ty = expect_tensor_vty(res_vty)?;
                    let shape = resolve_concrete_shape(&res_ty.shape, self.dim_env, self.func)?;
                    let tensor_data = match data {
                        ConstTensorData::F32(v) => TensorData::F32(v.clone()),
                        ConstTensorData::Bf16(v) => TensorData::Bf16(v.clone()),
                        ConstTensorData::Fp8E4m3(v) => TensorData::Fp8E4m3(v.clone()),
                        ConstTensorData::Fp8E5m2(v) => TensorData::Fp8E5m2(v.clone()),
                        ConstTensorData::T1_58(p) => TensorData::T1_58(p.clone()),
                        ConstTensorData::U2(p) => TensorData::U2(p.clone()),
                        ConstTensorData::Fp4(p) => TensorData::Fp4(p.clone()),
                        ConstTensorData::I32(v) => TensorData::I32(v.clone()),
                    };
                    RuntimeValue::Tensor(TensorValue {
                        shape,
                        tier: res_ty.tier,
                        data: tensor_data,
                    })
                }
                Op::Fill { scalar } => {
                    let res_ty = expect_tensor_vty(res_vty)?;
                    let shape = resolve_concrete_shape(&res_ty.shape, self.dim_env, self.func)?;
                    RuntimeValue::Tensor(eval_fill(res_ty.dtype, shape, res_ty.tier, *scalar)?)
                }
                Op::MoveTier { src, from, to } => {
                    let val = self.lookup_tensor(*src)?;
                    if val.tier != *from {
                        return Err(CpuExecError::TierMismatch {
                            expected: *from,
                            found: val.tier,
                        });
                    }
                    RuntimeValue::Tensor(TensorValue {
                        shape: val.shape.clone(),
                        tier: *to,
                        data: val.data.clone(),
                    })
                }
                Op::MatMul { lhs, rhs } => RuntimeValue::Tensor(eval_matmul(
                    self.lookup_tensor(*lhs)?,
                    self.lookup_tensor(*rhs)?,
                )?),
                Op::Binary { kind, lhs, rhs } => {
                    match (self.lookup_val(*lhs)?, self.lookup_val(*rhs)?) {
                        (RuntimeValue::Tensor(l), RuntimeValue::Tensor(r)) => {
                            RuntimeValue::Tensor(eval_binary(*kind, l, r)?)
                        }
                        (RuntimeValue::Jagged(l), RuntimeValue::Jagged(r)) => {
                            RuntimeValue::Jagged(eval_jagged_binary(*kind, l, r)?)
                        }
                        _ => {
                            return Err(CpuExecError::Internal(
                                "mismatched runtime operand kinds for binary op".to_owned(),
                            ));
                        }
                    }
                }
                Op::Unary { kind, input } => match self.lookup_val(*input)? {
                    RuntimeValue::Tensor(t) => RuntimeValue::Tensor(eval_unary(*kind, t)?),
                    RuntimeValue::Jagged(j) => RuntimeValue::Jagged(eval_jagged_unary(*kind, j)?),
                    RuntimeValue::Tuple(_) => {
                        return Err(CpuExecError::Internal(
                            "unary op cannot execute on tuple".to_owned(),
                        ));
                    }
                },
                Op::Reduce { kind, input, axis } => {
                    RuntimeValue::Tensor(eval_reduce(*kind, self.lookup_tensor(*input)?, *axis)?)
                }
                Op::Broadcast { input, target } => {
                    let shape = resolve_concrete_shape(target, self.dim_env, self.func)?;
                    RuntimeValue::Tensor(eval_broadcast(self.lookup_tensor(*input)?, shape)?)
                }
                Op::Reshape { input, target } => {
                    let shape = resolve_concrete_shape(target, self.dim_env, self.func)?;
                    RuntimeValue::Tensor(eval_reshape(self.lookup_tensor(*input)?, shape)?)
                }
                Op::Transpose { input, dim0, dim1 } => {
                    RuntimeValue::Tensor(eval_transpose(self.lookup_tensor(*input)?, *dim0, *dim1)?)
                }
                Op::Slice {
                    input,
                    axis,
                    start,
                    len,
                } => {
                    let start_u64 = match start {
                        SliceStart::Const(v) => *v,
                        SliceStart::Dim(d) => resolve_concrete_dim_u64(d, self.dim_env, self.func)?,
                        SliceStart::LoopVar { var, scale, bias } => {
                            let iv = *self.loop_env.get(var).ok_or_else(|| {
                                CpuExecError::Internal(format!("unbound loop variable `{var}`"))
                            })?;
                            iv.saturating_mul(*scale).saturating_add(*bias)
                        }
                    };
                    let start_usize = usize::try_from(start_u64)
                        .map_err(|_| CpuExecError::Internal("slice start overflow".to_owned()))?;
                    let len_usize = resolve_concrete_dim(len, self.dim_env, self.func)?;
                    RuntimeValue::Tensor(eval_slice(
                        self.lookup_tensor(*input)?,
                        *axis,
                        start_usize,
                        len_usize,
                    )?)
                }
                Op::Concat { lhs, rhs, axis } => RuntimeValue::Tensor(eval_concat(
                    self.lookup_tensor(*lhs)?,
                    self.lookup_tensor(*rhs)?,
                    *axis,
                )?),
                Op::Gather { src, indices, axis } => RuntimeValue::Tensor(eval_gather(
                    self.lookup_tensor(*src)?,
                    self.lookup_tensor(*indices)?,
                    *axis,
                )?),
                Op::ScatterAdd {
                    dst,
                    indices,
                    src,
                    axis,
                } => RuntimeValue::Tensor(eval_scatter_add(
                    self.lookup_tensor(*dst)?,
                    self.lookup_tensor(*indices)?,
                    self.lookup_tensor(*src)?,
                    *axis,
                )?),
                Op::Cast { input, target } => {
                    RuntimeValue::Tensor(eval_cast(self.lookup_tensor(*input)?, *target)?)
                }
                Op::UnpackT158 { input, target } => {
                    RuntimeValue::Tensor(eval_unpack_t158(self.lookup_tensor(*input)?, *target)?)
                }
                Op::PackT158 { input } => {
                    RuntimeValue::Tensor(eval_pack_t158(self.lookup_tensor(*input)?)?)
                }
                Op::PackT158Layout { input, layout } => RuntimeValue::Tensor(
                    eval_pack_t158_layout(self.lookup_tensor(*input)?, *layout)?,
                ),
                Op::UnpackSubByte { input, target } => {
                    RuntimeValue::Tensor(eval_unpack_subbyte(self.lookup_tensor(*input)?, *target)?)
                }
                Op::PackSubByte { input, target } => {
                    RuntimeValue::Tensor(eval_pack_subbyte(self.lookup_tensor(*input)?, *target)?)
                }
                Op::RouteTopK { logits, top_k } => {
                    RuntimeValue::Jagged(eval_route_topk(self.lookup_tensor(*logits)?, *top_k)?)
                }
                Op::JaggedGather {
                    src,
                    route,
                    weighted,
                } => RuntimeValue::Jagged(eval_jagged_gather(
                    self.lookup_tensor(*src)?,
                    self.lookup_jagged(*route)?,
                    *weighted,
                )?),
                Op::GroupedMatMul { lhs, rhs } => RuntimeValue::Jagged(eval_grouped_matmul(
                    self.lookup_jagged(*lhs)?,
                    self.lookup_tensor(*rhs)?,
                )?),
                Op::GroupedMatMulGradW { lhs, grad_out } => {
                    RuntimeValue::Tensor(eval_grouped_matmul_grad_w(
                        self.lookup_jagged(*lhs)?,
                        self.lookup_jagged(*grad_out)?,
                    )?)
                }
                Op::JaggedScatterAdd {
                    src,
                    route,
                    weighted,
                } => RuntimeValue::Tensor(eval_jagged_scatter_add(
                    self.lookup_jagged(*src)?,
                    self.lookup_jagged(*route)?,
                    *weighted,
                )?),
                Op::RouteTopKGrad {
                    routed_out,
                    grad_y,
                    route,
                } => RuntimeValue::Tensor(eval_route_topk_grad(
                    self.lookup_jagged(*routed_out)?,
                    self.lookup_tensor(*grad_y)?,
                    self.lookup_jagged(*route)?,
                )?),
                Op::JaggedFill { like, scalar } => {
                    RuntimeValue::Jagged(eval_jagged_fill(self.lookup_jagged(*like)?, *scalar)?)
                }
                Op::Collective {
                    kind,
                    input,
                    axis,
                    world_size,
                } => RuntimeValue::Tensor(eval_collective_cpu(
                    *kind,
                    self.lookup_tensor(*input)?,
                    *axis,
                    *world_size,
                )?),
                Op::Fwht { input, block_size } => {
                    RuntimeValue::Tensor(eval_fwht_cpu(self.lookup_tensor(*input)?, *block_size)?)
                }
                Op::MakeTuple { elements } => {
                    let mut out = Vec::with_capacity(elements.len());
                    for &eid in elements {
                        out.push(self.lookup_tensor(eid)?.clone());
                    }
                    RuntimeValue::Tuple(out)
                }
                Op::TupleGet { tuple, index } => {
                    let elems = self.lookup_val(*tuple)?.as_tuple().ok_or_else(|| {
                        CpuExecError::Internal(format!("tuple_get on non-tuple {tuple}"))
                    })?;
                    let elem = elems.get(*index).ok_or_else(|| {
                        CpuExecError::Internal(format!("tuple_get index {index} out of bounds"))
                    })?;
                    RuntimeValue::Tensor(elem.clone())
                }
                Op::ForLoop {
                    start,
                    end,
                    step,
                    init_args,
                    body,
                } => {
                    let s = resolve_concrete_dim_u64(start, self.dim_env, self.func)?;
                    let e = resolve_concrete_dim_u64(end, self.dim_env, self.func)?;
                    let st = resolve_concrete_dim_u64(step, self.dim_env, self.func)?;
                    if st == 0 {
                        return Err(CpuExecError::Internal("for loop step is 0".to_owned()));
                    }
                    let mut carried: Vec<TensorValue> = Vec::with_capacity(init_args.len());
                    for &aid in init_args {
                        carried.push(self.lookup_tensor(aid)?.clone());
                    }
                    let prev_iv = self.loop_env.get(&body.iv).copied();
                    let mut cur = s;
                    while cur < e {
                        self.loop_env.insert(body.iv.clone(), cur);
                        for (&pvid, val) in body.iter_params.iter().zip(&carried) {
                            self.env.insert(pvid, RuntimeValue::Tensor(val.clone()));
                        }
                        self.eval_inst_list(&body.insts)?;
                        let mut next_carried = Vec::with_capacity(body.yield_values.len());
                        for &yvid in &body.yield_values {
                            next_carried.push(self.lookup_tensor(yvid)?.clone());
                        }
                        carried = next_carried;
                        cur = cur.saturating_add(st);
                    }
                    if let Some(prev) = prev_iv {
                        self.loop_env.insert(body.iv.clone(), prev);
                    } else {
                        self.loop_env.remove(&body.iv);
                    }
                    if carried.len() == 1 {
                        RuntimeValue::Tensor(carried.into_iter().next().ok_or_else(|| {
                            CpuExecError::Internal("empty loop carried state".to_owned())
                        })?)
                    } else {
                        RuntimeValue::Tuple(carried)
                    }
                }
                Op::Call {
                    callee,
                    dim_args,
                    args: arg_ids,
                } => {
                    let callee_fn = self.module.functions.get(*callee).ok_or_else(|| {
                        CpuExecError::Internal(format!("missing callee {callee}"))
                    })?;
                    let mut callee_dim_env: BTreeMap<DimVarId, DimExpr> = BTreeMap::new();
                    for (dp, da) in callee_fn.dim_params.iter().zip(dim_args) {
                        let resolved = da.substitute(self.dim_env).ok_or_else(|| {
                            CpuExecError::NonConcreteShape(format!(
                                "failed to evaluate dim arg `{da}` in call to `@{}`",
                                callee_fn.name
                            ))
                        })?;
                        callee_dim_env.insert(dp.id, resolved);
                    }
                    let mut call_args = Vec::with_capacity(arg_ids.len());
                    for &aid in arg_ids {
                        call_args.push(self.lookup_tensor(aid)?.clone());
                    }
                    eval_function(
                        self.module,
                        *callee,
                        &callee_dim_env,
                        &call_args,
                        self.depth + 1,
                    )?
                }
            };

            self.env.insert(inst.result, result_val);
        }
        Ok(())
    }
}

fn expect_tensor_vty(vty: &ValueType) -> Result<&strata_types::TensorType, CpuExecError> {
    vty.as_tensor()
        .ok_or_else(|| CpuExecError::Internal(format!("expected Tensor type, found `{vty}`")))
}

fn resolve_concrete_dim_u64(
    dim: &DimExpr,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    func: &Function,
) -> Result<u64, CpuExecError> {
    let sub = dim.substitute(dim_env).ok_or_else(|| {
        CpuExecError::NonConcreteShape(format!(
            "failed dimension substitution for `{}` in `@{}`",
            dim.format_with(&func.dim_params),
            func.name
        ))
    })?;
    sub.as_const().ok_or_else(|| {
        CpuExecError::NonConcreteShape(format!(
            "dimension `{}` is not concrete in `@{}`",
            sub.format_with(&func.dim_params),
            func.name
        ))
    })
}

fn resolve_concrete_dim(
    dim: &DimExpr,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    func: &Function,
) -> Result<usize, CpuExecError> {
    let v = resolve_concrete_dim_u64(dim, dim_env, func)?;
    usize::try_from(v).map_err(|_| CpuExecError::Internal("dimension overflows usize".to_owned()))
}

fn resolve_concrete_shape(
    shape: &Shape,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    func: &Function,
) -> Result<Vec<usize>, CpuExecError> {
    let substituted = shape.substitute(dim_env).ok_or_else(|| {
        CpuExecError::NonConcreteShape(format!(
            "invalid dimension substitution for `{}` in `@{}`",
            shape.format_with(&func.dim_params),
            func.name
        ))
    })?;
    substituted.concrete_dims().ok_or_else(|| {
        CpuExecError::NonConcreteShape(format!(
            "shape `{}` is not concrete in `@{}`",
            substituted.format_with(&func.dim_params),
            func.name
        ))
    })
}

fn eval_collective_cpu(
    kind: strata_types::CollectiveOp,
    input: &TensorValue,
    axis: usize,
    world_size: u32,
) -> Result<TensorValue, CpuExecError> {
    let w = (world_size as usize).max(1);
    let vals_f32 = input
        .data
        .to_f32_vec()
        .map_err(|e| CpuExecError::Internal(format!("collective unpack error: {e}")))?;
    let mut out_shape = input.shape.clone();
    let out_f32 = match kind {
        strata_types::CollectiveOp::AllReduce => {
            let wf = w as f32;
            vals_f32.iter().map(|&v| v * wf).collect::<Vec<f32>>()
        }
        strata_types::CollectiveOp::AllGather => {
            if axis >= out_shape.len() {
                return Err(CpuExecError::Internal(
                    "all_gather axis out of range".to_owned(),
                ));
            }
            let outer: usize = out_shape[..axis].iter().product();
            let dim = out_shape[axis];
            let inner: usize = out_shape[axis + 1..].iter().product();
            out_shape[axis] = dim * w;
            let mut out = vec![0.0_f32; outer * (dim * w) * inner];
            for o in 0..outer {
                for r in 0..w {
                    for d in 0..dim {
                        for k in 0..inner {
                            out[((o * w + r) * dim + d) * inner + k] =
                                vals_f32[(o * dim + d) * inner + k];
                        }
                    }
                }
            }
            out
        }
        strata_types::CollectiveOp::ReduceScatter => {
            if axis >= out_shape.len() || !out_shape[axis].is_multiple_of(w) {
                return Err(CpuExecError::Internal(
                    "reduce_scatter axis invalid or not divisible by world_size".to_owned(),
                ));
            }
            let outer: usize = out_shape[..axis].iter().product();
            let dim = out_shape[axis];
            let chunk = dim / w;
            let inner: usize = out_shape[axis + 1..].iter().product();
            out_shape[axis] = chunk;
            let mut out = vec![0.0_f32; outer * chunk * inner];
            for o in 0..outer {
                for d in 0..chunk {
                    for k in 0..inner {
                        let mut acc = 0.0_f32;
                        for r in 0..w {
                            acc += vals_f32[((o * w + r) * chunk + d) * inner + k];
                        }
                        out[(o * chunk + d) * inner + k] = acc;
                    }
                }
            }
            out
        }
        strata_types::CollectiveOp::AllToAll => {
            if axis >= out_shape.len() || !out_shape[axis].is_multiple_of(w) {
                return Err(CpuExecError::Internal(
                    "all_to_all axis invalid or not divisible by world_size".to_owned(),
                ));
            }
            let outer: usize = out_shape[..axis].iter().product();
            let dim = out_shape[axis];
            let chunk = dim / w;
            let inner: usize = out_shape[axis + 1..].iter().product();
            let mut out = vec![0.0_f32; vals_f32.len()];
            for o in 0..outer {
                for r in 0..w {
                    let dst_r = w - 1 - r;
                    for d in 0..chunk {
                        for k in 0..inner {
                            out[((o * w + dst_r) * chunk + d) * inner + k] =
                                vals_f32[((o * w + r) * chunk + d) * inner + k];
                        }
                    }
                }
            }
            out
        }
    };
    let data = match input.dtype() {
        strata_types::DType::Bf16 => TensorData::Bf16(
            out_f32
                .into_iter()
                .map(strata_types::Bf16::from_f32)
                .collect(),
        ),
        _ => TensorData::F32(out_f32),
    };
    Ok(TensorValue {
        shape: out_shape,
        tier: strata_types::MemoryTier::Hbm,
        data,
    })
}

fn eval_fwht_cpu(input: &TensorValue, block_size: u32) -> Result<TensorValue, CpuExecError> {
    let bs = block_size as usize;
    if !matches!(bs, 32 | 64 | 128) {
        return Err(CpuExecError::Internal(format!(
            "fwht requires block_size in {{32, 64, 128}}, got {bs}"
        )));
    }
    let Some(&last_dim) = input.shape.last() else {
        return Err(CpuExecError::Internal(
            "fwht requires rank >= 1 tensor".to_owned(),
        ));
    };
    if last_dim == 0 || !last_dim.is_multiple_of(bs) {
        return Err(CpuExecError::Internal(format!(
            "fwht inner dim {last_dim} not divisible by block_size {bs}"
        )));
    }
    let mut vals = input.to_f32_vec()?;
    let inv_sqrt = 1.0_f32 / (bs as f32).sqrt();
    for blk in vals.chunks_exact_mut(bs) {
        let mut stride = 1_usize;
        while stride < bs {
            let step = stride * 2;
            let mut base = 0_usize;
            while base < bs {
                for j in 0..stride {
                    let a = blk[base + j];
                    let b = blk[base + j + stride];
                    blk[base + j] = a + b;
                    blk[base + j + stride] = a - b;
                }
                base += step;
            }
            stride = step;
        }
        for v in blk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
    let data = match input.dtype() {
        strata_types::DType::Bf16 => {
            TensorData::Bf16(vals.into_iter().map(strata_types::Bf16::from_f32).collect())
        }
        _ => TensorData::F32(vals),
    };
    Ok(TensorValue {
        shape: input.shape.clone(),
        tier: input.tier,
        data,
    })
}
