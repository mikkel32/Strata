use std::collections::{BTreeMap, HashMap};

use strata_ir::{
    BinaryOp, BlockId, ConstTensorData, FuncId, Function, InstId, Module, Op, Terminator, UnaryOp,
    ValueId, verify,
};
use strata_types::{DimExpr, DimVarId, ReduceKind, Shape, SliceStart};

use crate::error::CpuExecError;
use crate::value::{TensorData, TensorValue};

#[derive(Debug, Clone)]
enum F64Data {
    Float(Vec<f64>),
    I32(Vec<i32>),
}

#[derive(Debug, Clone)]
struct F64Tensor {
    shape: Vec<usize>,
    data: F64Data,
}

impl F64Tensor {
    fn as_floats(&self) -> Result<&[f64], CpuExecError> {
        match &self.data {
            F64Data::Float(v) => Ok(v),
            F64Data::I32(_) => Err(CpuExecError::Internal(
                "expected float f64 tensor".to_owned(),
            )),
        }
    }

    fn as_i32(&self) -> Result<&[i32], CpuExecError> {
        match &self.data {
            F64Data::I32(v) => Ok(v),
            F64Data::Float(_) => Err(CpuExecError::Internal("expected i32 tensor".to_owned())),
        }
    }
}

#[derive(Debug, Clone)]
enum F64Val {
    Tensor(F64Tensor),
    Tuple(Vec<F64Tensor>),
}

/// High-precision `f64` reference evaluator for verifying `f32` central finite-difference
/// gradients without `f32` cancellation error and for double-precision numerical parity checks.
pub fn run_function_f64(
    module: &Module,
    name: &str,
    args: &[TensorValue],
) -> Result<Vec<f64>, CpuExecError> {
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
    let mut f64_args = Vec::with_capacity(args.len());
    for (param, arg) in func.params.iter().zip(args) {
        let param_ty = module
            .type_of(param.ty)
            .ok_or_else(|| CpuExecError::Internal("missing param type".to_owned()))?;
        for (pat, &actual) in param_ty.shape.dims().iter().zip(&arg.shape) {
            let _ = DimExpr::unify(pat, &DimExpr::constant(actual as u64), &mut dim_env);
        }
        let data = match &arg.data {
            TensorData::F32(v) => F64Data::Float(v.iter().map(|&x| f64::from(x)).collect()),
            TensorData::Bf16(v) => {
                F64Data::Float(v.iter().map(|&x| f64::from(x.to_f32())).collect())
            }
            TensorData::T1_58(p) => {
                F64Data::Float(p.unpack()?.into_iter().map(f64::from).collect())
            }
            TensorData::I32(v) => F64Data::I32(v.clone()),
        };
        f64_args.push(F64Tensor {
            shape: arg.shape.clone(),
            data,
        });
    }
    let res = eval_fn_f64(module, func_id, &dim_env, &f64_args, 0)?;
    match res {
        F64Val::Tensor(t) => Ok(t.as_floats()?.to_vec()),
        F64Val::Tuple(_) => Err(CpuExecError::Internal(
            "run_function_f64 expects single-tensor return".to_owned(),
        )),
    }
}

/// Evaluate a function with explicit `f64` input buffers for perturbation-exact central differences.
pub fn run_function_f64_inputs(
    module: &Module,
    name: &str,
    shapes: &[Vec<usize>],
    float_or_i32: &[Result<Vec<f64>, Vec<i32>>],
) -> Result<Vec<f64>, CpuExecError> {
    verify(module).map_err(CpuExecError::VerificationFailed)?;
    let (func_id, func) = module
        .find_function(name)
        .ok_or_else(|| CpuExecError::FunctionNotFound(name.to_owned()))?;
    let mut dim_env: BTreeMap<DimVarId, DimExpr> = BTreeMap::new();
    let mut f64_args = Vec::with_capacity(shapes.len());
    for ((param, shape), buf) in func.params.iter().zip(shapes).zip(float_or_i32) {
        let param_ty = module
            .type_of(param.ty)
            .ok_or_else(|| CpuExecError::Internal("missing param type".to_owned()))?;
        for (pat, &actual) in param_ty.shape.dims().iter().zip(shape) {
            let _ = DimExpr::unify(pat, &DimExpr::constant(actual as u64), &mut dim_env);
        }
        let data = match buf {
            Ok(v) => F64Data::Float(v.clone()),
            Err(v) => F64Data::I32(v.clone()),
        };
        f64_args.push(F64Tensor {
            shape: shape.clone(),
            data,
        });
    }
    let res = eval_fn_f64(module, func_id, &dim_env, &f64_args, 0)?;
    match res {
        F64Val::Tensor(t) => Ok(t.as_floats()?.to_vec()),
        F64Val::Tuple(_) => Err(CpuExecError::Internal(
            "run_function_f64_inputs expects single-tensor return".to_owned(),
        )),
    }
}

fn eval_fn_f64(
    module: &Module,
    func_id: FuncId,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    args: &[F64Tensor],
    depth: usize,
) -> Result<F64Val, CpuExecError> {
    if depth >= 64 {
        return Err(CpuExecError::RecursionLimitExceeded(64));
    }
    let func = module
        .functions
        .get(func_id)
        .ok_or_else(|| CpuExecError::Internal("missing fn".to_owned()))?;
    let mut env: HashMap<ValueId, F64Val> = HashMap::new();
    for (p, a) in func.params.iter().zip(args) {
        env.insert(p.value, F64Val::Tensor(a.clone()));
    }
    let entry = func
        .blocks
        .get(BlockId(0))
        .ok_or_else(|| CpuExecError::Internal("missing bb0".to_owned()))?;
    let mut loop_env: HashMap<String, u64> = HashMap::new();
    eval_list_f64(
        module,
        func,
        &entry.insts,
        dim_env,
        &mut env,
        &mut loop_env,
        depth,
    )?;
    let Terminator::Return(ret_id) = entry.terminator;
    env.get(&ret_id)
        .cloned()
        .ok_or_else(|| CpuExecError::Internal("missing ret val".to_owned()))
}

fn eval_list_f64(
    module: &Module,
    func: &Function,
    insts: &[InstId],
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    env: &mut HashMap<ValueId, F64Val>,
    loop_env: &mut HashMap<String, u64>,
    depth: usize,
) -> Result<(), CpuExecError> {
    let get_t = |vid: ValueId, e: &HashMap<ValueId, F64Val>| -> Result<F64Tensor, CpuExecError> {
        match e.get(&vid) {
            Some(F64Val::Tensor(t)) => Ok(t.clone()),
            _ => Err(CpuExecError::Internal(format!("missing f64 tensor {vid}"))),
        }
    };

    for &iid in insts {
        let inst = func
            .insts
            .get(iid)
            .ok_or_else(|| CpuExecError::Internal("missing inst".to_owned()))?;
        let res_tid = func
            .values
            .get(inst.result)
            .ok_or_else(|| CpuExecError::Internal("missing val".to_owned()))?
            .ty;

        let out: F64Val = match &inst.op {
            Op::ConstTensor { data } => {
                let shape = resolve_shape(module, res_tid, dim_env)?;
                let d = match data {
                    ConstTensorData::F32(v) => {
                        F64Data::Float(v.iter().map(|&x| f64::from(x)).collect())
                    }
                    ConstTensorData::Bf16(v) => {
                        F64Data::Float(v.iter().map(|&x| f64::from(x.to_f32())).collect())
                    }
                    ConstTensorData::T1_58(p) => {
                        F64Data::Float(p.unpack()?.into_iter().map(f64::from).collect())
                    }
                    ConstTensorData::I32(v) => F64Data::I32(v.clone()),
                };
                F64Val::Tensor(F64Tensor { shape, data: d })
            }
            Op::Fill { scalar } => {
                let ty = module
                    .type_of(res_tid)
                    .ok_or_else(|| CpuExecError::Internal("missing ty".to_owned()))?;
                let shape = resolve_shape(module, res_tid, dim_env)?;
                let n: usize = shape.iter().product();
                let d = match ty.dtype {
                    strata_types::DType::I32 => F64Data::I32(vec![*scalar as i32; n]),
                    strata_types::DType::F32
                    | strata_types::DType::Bf16
                    | strata_types::DType::T1_58 => F64Data::Float(vec![*scalar; n]),
                };
                F64Val::Tensor(F64Tensor { shape, data: d })
            }
            Op::MoveTier { src, .. }
            | Op::Cast { input: src, .. }
            | Op::UnpackT158 { input: src, .. } => F64Val::Tensor(get_t(*src, env)?),
            Op::PackT158 { input } => {
                let t = get_t(*input, env)?;
                let q = t
                    .as_floats()?
                    .iter()
                    .map(|&v| {
                        if v >= 0.5 {
                            1.0
                        } else if v <= -0.5 {
                            -1.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                F64Val::Tensor(F64Tensor {
                    shape: t.shape,
                    data: F64Data::Float(q),
                })
            }
            Op::MatMul { lhs, rhs } => {
                let a = get_t(*lhs, env)?;
                let b = get_t(*rhs, env)?;
                let rank = a.shape.len();
                let batches: usize = a.shape[..rank - 2].iter().product();
                let m = a.shape[rank - 2];
                let k = a.shape[rank - 1];
                let n = b.shape[rank - 1];
                let av = a.as_floats()?;
                let bv = b.as_floats()?;
                let mut out = vec![0.0_f64; batches * m * n];
                for batch in 0..batches {
                    for i in 0..m {
                        for j in 0..n {
                            let mut acc = 0.0_f64;
                            for p in 0..k {
                                acc +=
                                    av[batch * m * k + i * k + p] * bv[batch * k * n + p * n + j];
                            }
                            out[batch * m * n + i * n + j] = acc;
                        }
                    }
                }
                let mut shape = a.shape[..rank - 2].to_vec();
                shape.push(m);
                shape.push(n);
                F64Val::Tensor(F64Tensor {
                    shape,
                    data: F64Data::Float(out),
                })
            }
            Op::Binary { kind, lhs, rhs } => {
                let a = get_t(*lhs, env)?;
                let b = get_t(*rhs, env)?;
                let out = a
                    .as_floats()?
                    .iter()
                    .zip(b.as_floats()?)
                    .map(|(&x, &y)| match kind {
                        BinaryOp::Add => x + y,
                        BinaryOp::Sub => x - y,
                        BinaryOp::Mul => x * y,
                        BinaryOp::Div => x / y,
                        BinaryOp::EqMask => {
                            if (x - y).abs() == 0.0 {
                                1.0
                            } else {
                                0.0
                            }
                        }
                    })
                    .collect();
                F64Val::Tensor(F64Tensor {
                    shape: a.shape,
                    data: F64Data::Float(out),
                })
            }
            Op::Unary { kind, input } => {
                let a = get_t(*input, env)?;
                let out = a
                    .as_floats()?
                    .iter()
                    .map(|&x| match kind {
                        UnaryOp::Neg => -x,
                        UnaryOp::Exp => x.exp(),
                        UnaryOp::Log => x.ln(),
                        UnaryOp::Rsqrt => 1.0 / x.sqrt(),
                        UnaryOp::Sin => x.sin(),
                        UnaryOp::Cos => x.cos(),
                        UnaryOp::Tanh => x.tanh(),
                        UnaryOp::Relu => x.max(0.0),
                        UnaryOp::Silu => x / (1.0 + (-x).exp()),
                        UnaryOp::Gelu => {
                            let c: f64 = 0.797_884_560_802_865_4;
                            let k: f64 = 0.044_715;
                            0.5 * x * (1.0 + (c * (x + k * x * x * x)).tanh())
                        }
                        UnaryOp::GtZero => {
                            if x > 0.0 {
                                1.0
                            } else {
                                0.0
                            }
                        }
                    })
                    .collect();
                F64Val::Tensor(F64Tensor {
                    shape: a.shape,
                    data: F64Data::Float(out),
                })
            }
            Op::Reduce { kind, input, axis } => {
                let a = get_t(*input, env)?;
                let mut out_shape = a.shape.clone();
                let axis_len = a.shape[*axis];
                out_shape[*axis] = 1;
                let in_s = strides(&a.shape);
                let out_s = strides(&out_shape);
                let out_len: usize = out_shape.iter().product();
                let av = a.as_floats()?;
                let mut out = vec![0.0_f64; out_len];
                for (oi, slot) in out.iter_mut().enumerate() {
                    let mut c = unflat(oi, &out_shape, &out_s);
                    *slot = match kind {
                        ReduceKind::Sum => (0..axis_len)
                            .map(|k| {
                                c[*axis] = k;
                                av[flat(&c, &in_s)]
                            })
                            .sum(),
                        ReduceKind::Mean => {
                            let s: f64 = (0..axis_len)
                                .map(|k| {
                                    c[*axis] = k;
                                    av[flat(&c, &in_s)]
                                })
                                .sum();
                            s / (axis_len as f64)
                        }
                        ReduceKind::Max => {
                            let mut best = f64::NEG_INFINITY;
                            for k in 0..axis_len {
                                c[*axis] = k;
                                let v = av[flat(&c, &in_s)];
                                if v > best {
                                    best = v;
                                }
                            }
                            best
                        }
                    };
                }
                F64Val::Tensor(F64Tensor {
                    shape: out_shape,
                    data: F64Data::Float(out),
                })
            }
            Op::Broadcast { input, target } => {
                let a = get_t(*input, env)?;
                let out_shape = resolve_concrete_shape_direct(target, dim_env)?;
                let in_s = strides(&a.shape);
                let out_s = strides(&out_shape);
                let out_len: usize = out_shape.iter().product();
                let av = a.as_floats()?;
                let mut out = Vec::with_capacity(out_len);
                for oi in 0..out_len {
                    let mut c = unflat(oi, &out_shape, &out_s);
                    for (coord, &dim) in c.iter_mut().zip(&a.shape) {
                        if dim == 1 {
                            *coord = 0;
                        }
                    }
                    out.push(av[flat(&c, &in_s)]);
                }
                F64Val::Tensor(F64Tensor {
                    shape: out_shape,
                    data: F64Data::Float(out),
                })
            }
            Op::Reshape { input, target } => {
                let a = get_t(*input, env)?;
                let out_shape = resolve_concrete_shape_direct(target, dim_env)?;
                F64Val::Tensor(F64Tensor {
                    shape: out_shape,
                    data: a.data,
                })
            }
            Op::Transpose { input, dim0, dim1 } => {
                let a = get_t(*input, env)?;
                let mut out_shape = a.shape.clone();
                out_shape.swap(*dim0, *dim1);
                let in_s = strides(&a.shape);
                let out_s = strides(&out_shape);
                let out_len: usize = out_shape.iter().product();
                let av = a.as_floats()?;
                let mut out = Vec::with_capacity(out_len);
                for oi in 0..out_len {
                    let mut c = unflat(oi, &out_shape, &out_s);
                    c.swap(*dim0, *dim1);
                    out.push(av[flat(&c, &in_s)]);
                }
                F64Val::Tensor(F64Tensor {
                    shape: out_shape,
                    data: F64Data::Float(out),
                })
            }
            Op::Slice {
                input,
                axis,
                start,
                len,
            } => {
                let a = get_t(*input, env)?;
                let st = match start {
                    SliceStart::Const(v) => *v,
                    SliceStart::LoopVar { var, scale, bias } => {
                        let iv = *loop_env
                            .get(var)
                            .ok_or_else(|| CpuExecError::Internal("unbound iv".to_owned()))?;
                        iv * (*scale) + (*bias)
                    }
                } as usize;
                let l = len
                    .substitute(dim_env)
                    .and_then(|d| d.as_const())
                    .ok_or_else(|| CpuExecError::Internal("non-concrete len".to_owned()))?
                    as usize;
                let mut out_shape = a.shape.clone();
                out_shape[*axis] = l;
                let in_s = strides(&a.shape);
                let out_s = strides(&out_shape);
                let out_len: usize = out_shape.iter().product();
                let av = a.as_floats()?;
                let mut out = Vec::with_capacity(out_len);
                for oi in 0..out_len {
                    let mut c = unflat(oi, &out_shape, &out_s);
                    c[*axis] += st;
                    out.push(av[flat(&c, &in_s)]);
                }
                F64Val::Tensor(F64Tensor {
                    shape: out_shape,
                    data: F64Data::Float(out),
                })
            }
            Op::Concat { lhs, rhs, axis } => {
                let a = get_t(*lhs, env)?;
                let b = get_t(*rhs, env)?;
                let split = a.shape[*axis];
                let mut out_shape = a.shape.clone();
                out_shape[*axis] += b.shape[*axis];
                let as_ = strides(&a.shape);
                let bs_ = strides(&b.shape);
                let os_ = strides(&out_shape);
                let out_len: usize = out_shape.iter().product();
                let av = a.as_floats()?;
                let bv = b.as_floats()?;
                let mut out = Vec::with_capacity(out_len);
                for oi in 0..out_len {
                    let mut c = unflat(oi, &out_shape, &os_);
                    if c[*axis] < split {
                        out.push(av[flat(&c, &as_)]);
                    } else {
                        c[*axis] -= split;
                        out.push(bv[flat(&c, &bs_)]);
                    }
                }
                F64Val::Tensor(F64Tensor {
                    shape: out_shape,
                    data: F64Data::Float(out),
                })
            }
            Op::Gather { src, indices, axis } => {
                let s = get_t(*src, env)?;
                let idx = get_t(*indices, env)?;
                let idx_v: Vec<usize> = idx.as_i32()?.iter().map(|&v| v as usize).collect();
                let mut out_shape = s.shape.clone();
                out_shape[*axis] = idx_v.len();
                let in_s = strides(&s.shape);
                let out_s = strides(&out_shape);
                let out_len: usize = out_shape.iter().product();
                let sv = s.as_floats()?;
                let mut out = Vec::with_capacity(out_len);
                for oi in 0..out_len {
                    let mut c = unflat(oi, &out_shape, &out_s);
                    c[*axis] = idx_v[c[*axis]];
                    out.push(sv[flat(&c, &in_s)]);
                }
                F64Val::Tensor(F64Tensor {
                    shape: out_shape,
                    data: F64Data::Float(out),
                })
            }
            Op::ScatterAdd {
                dst,
                indices,
                src,
                axis,
            } => {
                let d = get_t(*dst, env)?;
                let idx = get_t(*indices, env)?;
                let s = get_t(*src, env)?;
                let idx_v: Vec<usize> = idx.as_i32()?.iter().map(|&v| v as usize).collect();
                let ds = strides(&d.shape);
                let ss = strides(&s.shape);
                let mut out = d.as_floats()?.to_vec();
                for (si, &val) in s.as_floats()?.iter().enumerate() {
                    let mut c = unflat(si, &s.shape, &ss);
                    c[*axis] = idx_v[c[*axis]];
                    out[flat(&c, &ds)] += val;
                }
                F64Val::Tensor(F64Tensor {
                    shape: d.shape,
                    data: F64Data::Float(out),
                })
            }
            Op::MakeTuple { elements } => {
                let mut out = Vec::with_capacity(elements.len());
                for &e in elements {
                    out.push(get_t(e, env)?);
                }
                F64Val::Tuple(out)
            }
            Op::TupleGet { tuple, index } => match env.get(tuple) {
                Some(F64Val::Tuple(v)) => F64Val::Tensor(
                    v.get(*index)
                        .cloned()
                        .ok_or_else(|| CpuExecError::Internal("tuple_get oob".to_owned()))?,
                ),
                _ => return Err(CpuExecError::Internal("tuple_get non-tuple".to_owned())),
            },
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
                    .unwrap_or(0);
                let e = end
                    .substitute(dim_env)
                    .and_then(|d| d.as_const())
                    .unwrap_or(0);
                let st = step
                    .substitute(dim_env)
                    .and_then(|d| d.as_const())
                    .unwrap_or(1);
                let mut carried = Vec::with_capacity(init_args.len());
                for &aid in init_args {
                    carried.push(get_t(aid, env)?);
                }
                let prev = loop_env.get(&body.iv).copied();
                let mut cur = s;
                while cur < e {
                    loop_env.insert(body.iv.clone(), cur);
                    for (&pvid, val) in body.iter_params.iter().zip(&carried) {
                        env.insert(pvid, F64Val::Tensor(val.clone()));
                    }
                    eval_list_f64(module, func, &body.insts, dim_env, env, loop_env, depth)?;
                    let mut next = Vec::with_capacity(body.yield_values.len());
                    for &yv in &body.yield_values {
                        next.push(get_t(yv, env)?);
                    }
                    carried = next;
                    cur += st;
                }
                if let Some(p) = prev {
                    loop_env.insert(body.iv.clone(), p);
                } else {
                    loop_env.remove(&body.iv);
                }
                if carried.len() == 1 {
                    F64Val::Tensor(
                        carried
                            .into_iter()
                            .next()
                            .ok_or_else(|| CpuExecError::Internal("empty loop".to_owned()))?,
                    )
                } else {
                    F64Val::Tuple(carried)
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
                    .ok_or_else(|| CpuExecError::Internal("missing callee".to_owned()))?;
                let mut cdim = BTreeMap::new();
                for (dp, da) in callee_fn.dim_params.iter().zip(dim_args) {
                    if let Some(sub) = da.substitute(dim_env) {
                        cdim.insert(dp.id, sub);
                    }
                }
                let mut cargs = Vec::with_capacity(args.len());
                for &a in args {
                    cargs.push(get_t(a, env)?);
                }
                eval_fn_f64(module, *callee, &cdim, &cargs, depth + 1)?
            }
        };
        env.insert(inst.result, out);
    }
    Ok(())
}

fn resolve_shape(
    module: &Module,
    tid: strata_ir::TypeId,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
) -> Result<Vec<usize>, CpuExecError> {
    let ty = module
        .type_of(tid)
        .ok_or_else(|| CpuExecError::Internal("missing tensor type".to_owned()))?;
    resolve_concrete_shape_direct(&ty.shape, dim_env)
}

fn resolve_concrete_shape_direct(
    shape: &Shape,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
) -> Result<Vec<usize>, CpuExecError> {
    shape
        .substitute(dim_env)
        .and_then(|s| s.concrete_dims())
        .ok_or_else(|| CpuExecError::NonConcreteShape(shape.to_string()))
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1_usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

fn unflat(mut idx: usize, shape: &[usize], st: &[usize]) -> Vec<usize> {
    let mut c = vec![0_usize; shape.len()];
    for i in 0..shape.len() {
        c[i] = idx / st[i];
        idx %= st[i];
    }
    c
}

fn flat(coords: &[usize], st: &[usize]) -> usize {
    coords.iter().zip(st).map(|(&c, &s)| c * s).sum()
}
