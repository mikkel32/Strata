use std::collections::{BTreeMap, HashMap};

use strata_ir::{
    BlockId, ConstTensorData, FuncId, Function, Module, Op, Terminator, ValueId, verify,
};
use strata_types::{DimExpr, DimVarId, Shape};

use crate::error::CpuExecError;
use crate::ops::{
    eval_binary, eval_cast, eval_fill, eval_matmul, eval_pack_t158, eval_transpose, eval_unary,
    eval_unpack_t158,
};
use crate::value::{TensorData, TensorValue};

const MAX_CALL_DEPTH: usize = 64;

/// Verify and execute `@main` on the deterministic CPU reference backend.
pub fn run_main(module: &Module) -> Result<TensorValue, CpuExecError> {
    run_function(module, "main", &[])
}

/// Verify `module` and execute the named function with supplied concrete `TensorValue` inputs.
pub fn run_function(
    module: &Module,
    name: &str,
    args: &[TensorValue],
) -> Result<TensorValue, CpuExecError> {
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

    // Infer symbolic dimension parameters from concrete caller inputs.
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

fn eval_function(
    module: &Module,
    func_id: FuncId,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    args: &[TensorValue],
    depth: usize,
) -> Result<TensorValue, CpuExecError> {
    if depth >= MAX_CALL_DEPTH {
        return Err(CpuExecError::RecursionLimitExceeded(MAX_CALL_DEPTH));
    }
    let func = module
        .functions
        .get(func_id)
        .ok_or_else(|| CpuExecError::Internal(format!("missing function {func_id}")))?;

    let mut env: HashMap<ValueId, TensorValue> = HashMap::new();
    for (param, arg) in func.params.iter().zip(args) {
        env.insert(param.value, arg.clone());
    }

    let entry = func
        .blocks
        .get(BlockId(0))
        .ok_or_else(|| CpuExecError::Internal(format!("function `{}` missing bb0", func.name)))?;

    for &inst_id in &entry.insts {
        let inst = func
            .insts
            .get(inst_id)
            .ok_or_else(|| CpuExecError::Internal(format!("missing instruction {inst_id}")))?;
        let res_ty_id = func
            .values
            .get(inst.result)
            .ok_or_else(|| CpuExecError::Internal(format!("missing value {}", inst.result)))?
            .ty;
        let res_ty = module
            .type_of(res_ty_id)
            .ok_or_else(|| CpuExecError::Internal(format!("missing type {res_ty_id}")))?;

        let result_val = match &inst.op {
            Op::ConstTensor { data } => {
                let shape = resolve_concrete_shape(&res_ty.shape, dim_env, func)?;
                let tensor_data = match data {
                    ConstTensorData::F32(v) => TensorData::F32(v.clone()),
                    ConstTensorData::Bf16(v) => TensorData::Bf16(v.clone()),
                    ConstTensorData::T1_58(p) => TensorData::T1_58(p.clone()),
                };
                TensorValue {
                    shape,
                    tier: res_ty.tier,
                    data: tensor_data,
                }
            }
            Op::Fill { scalar } => {
                let shape = resolve_concrete_shape(&res_ty.shape, dim_env, func)?;
                eval_fill(res_ty.dtype, shape, res_ty.tier, *scalar)?
            }
            Op::MoveTier { src, from, to } => {
                let val = lookup_val(&env, *src)?;
                if val.tier != *from {
                    return Err(CpuExecError::TierMismatch {
                        expected: *from,
                        found: val.tier,
                    });
                }
                TensorValue {
                    shape: val.shape.clone(),
                    tier: *to,
                    data: val.data.clone(),
                }
            }
            Op::MatMul { lhs, rhs } => {
                let l = lookup_val(&env, *lhs)?;
                let r = lookup_val(&env, *rhs)?;
                eval_matmul(l, r)?
            }
            Op::Binary { kind, lhs, rhs } => {
                let l = lookup_val(&env, *lhs)?;
                let r = lookup_val(&env, *rhs)?;
                eval_binary(*kind, l, r)?
            }
            Op::Unary { kind, input } => {
                let inp = lookup_val(&env, *input)?;
                eval_unary(*kind, inp)?
            }
            Op::Transpose { input } => {
                let inp = lookup_val(&env, *input)?;
                eval_transpose(inp)?
            }
            Op::Cast { input, target } => {
                let inp = lookup_val(&env, *input)?;
                eval_cast(inp, *target)?
            }
            Op::UnpackT158 { input, target } => {
                let inp = lookup_val(&env, *input)?;
                eval_unpack_t158(inp, *target)?
            }
            Op::PackT158 { input } => {
                let inp = lookup_val(&env, *input)?;
                eval_pack_t158(inp)?
            }
            Op::Call {
                callee,
                dim_args,
                args: arg_ids,
            } => {
                let callee_fn = module
                    .functions
                    .get(*callee)
                    .ok_or_else(|| CpuExecError::Internal(format!("missing callee {callee}")))?;
                let mut callee_dim_env: BTreeMap<DimVarId, DimExpr> = BTreeMap::new();
                for (dp, da) in callee_fn.dim_params.iter().zip(dim_args) {
                    let resolved = da.substitute(dim_env).ok_or_else(|| {
                        CpuExecError::NonConcreteShape(format!(
                            "failed to evaluate dim arg `{da}` in call to `@{}`",
                            callee_fn.name
                        ))
                    })?;
                    callee_dim_env.insert(dp.id, resolved);
                }
                let mut call_args = Vec::with_capacity(arg_ids.len());
                for &aid in arg_ids {
                    call_args.push(lookup_val(&env, aid)?.clone());
                }
                eval_function(module, *callee, &callee_dim_env, &call_args, depth + 1)?
            }
        };

        env.insert(inst.result, result_val);
    }

    match entry.terminator {
        Terminator::Return(ret_id) => Ok(lookup_val(&env, ret_id)?.clone()),
    }
}

fn lookup_val(
    env: &HashMap<ValueId, TensorValue>,
    vid: ValueId,
) -> Result<&TensorValue, CpuExecError> {
    env.get(&vid)
        .ok_or_else(|| CpuExecError::Internal(format!("undefined runtime value {vid}")))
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
