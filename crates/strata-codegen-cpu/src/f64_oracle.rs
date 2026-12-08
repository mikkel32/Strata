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
struct F64Jagged {
    num_tokens: usize,
    num_experts: usize,
    hidden_dim: Option<usize>,
    offsets: Vec<u32>,
    token_indices: Vec<u32>,
    expert_indices: Vec<u32>,
    gates: Vec<f64>,
    data: Option<Vec<f64>>,
}

#[derive(Debug, Clone)]
enum F64Val {
    Tensor(F64Tensor),
    Jagged(F64Jagged),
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
            TensorData::Fp8E4m3(v) => {
                F64Data::Float(v.iter().map(|&x| f64::from(x.to_f32())).collect())
            }
            TensorData::Fp8E5m2(v) => {
                F64Data::Float(v.iter().map(|&x| f64::from(x.to_f32())).collect())
            }
            TensorData::T1_58(p) => {
                F64Data::Float(p.unpack()?.into_iter().map(f64::from).collect())
            }
            TensorData::U2(p) => F64Data::Float(p.unpack().into_iter().map(f64::from).collect()),
            TensorData::Fp4(p) => {
                F64Data::Float(p.unpack_f32().into_iter().map(f64::from).collect())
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
        F64Val::Jagged(_) | F64Val::Tuple(_) => Err(CpuExecError::Internal(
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
        F64Val::Jagged(_) | F64Val::Tuple(_) => Err(CpuExecError::Internal(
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
    let get_j = |vid: ValueId, e: &HashMap<ValueId, F64Val>| -> Result<F64Jagged, CpuExecError> {
        match e.get(&vid) {
            Some(F64Val::Jagged(j)) => Ok(j.clone()),
            _ => Err(CpuExecError::Internal(format!("missing f64 jagged {vid}"))),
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
                    ConstTensorData::Fp8E4m3(v) => {
                        F64Data::Float(v.iter().map(|&x| f64::from(x.to_f32())).collect())
                    }
                    ConstTensorData::Fp8E5m2(v) => {
                        F64Data::Float(v.iter().map(|&x| f64::from(x.to_f32())).collect())
                    }
                    ConstTensorData::T1_58(p) => {
                        F64Data::Float(p.unpack()?.into_iter().map(f64::from).collect())
                    }
                    ConstTensorData::U2(p) => {
                        F64Data::Float(p.unpack().into_iter().map(f64::from).collect())
                    }
                    ConstTensorData::Fp4(p) => {
                        F64Data::Float(p.unpack_f32().into_iter().map(f64::from).collect())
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
                    | strata_types::DType::Fp8E4m3
                    | strata_types::DType::Fp8E5m2
                    | strata_types::DType::T1_58
                    | strata_types::DType::U2
                    | strata_types::DType::Fp4
                    | strata_types::DType::BitPlane { .. }
                    | strata_types::DType::ProceduralWeight { .. } => {
                        F64Data::Float(vec![*scalar; n])
                    }
                };
                F64Val::Tensor(F64Tensor { shape, data: d })
            }
            Op::MoveTier { src, .. }
            | Op::Cast { input: src, .. }
            | Op::UnpackT158 { input: src, .. }
            | Op::UnpackSubByte { input: src, .. } => F64Val::Tensor(get_t(*src, env)?),
            Op::PackT158 { input } | Op::PackT158Layout { input, .. } => {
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
            Op::PackSubByte { input, target } => {
                let t = get_t(*input, env)?;
                let q = match target {
                    strata_types::DType::U2 => t
                        .as_floats()?
                        .iter()
                        .map(|&v| v.round().clamp(0.0, 3.0))
                        .collect(),
                    strata_types::DType::Fp4 => {
                        let f32s: Vec<f32> = t.as_floats()?.iter().map(|&v| v as f32).collect();
                        strata_types::PackedFp4::quantize_f32(&f32s)?
                            .unpack_f32()
                            .into_iter()
                            .map(f64::from)
                            .collect()
                    }
                    strata_types::DType::BitPlane { .. }
                    | strata_types::DType::ProceduralWeight { .. } => t.as_floats()?.to_vec(),
                    strata_types::DType::T1_58
                    | strata_types::DType::F32
                    | strata_types::DType::Bf16
                    | strata_types::DType::Fp8E4m3
                    | strata_types::DType::Fp8E5m2
                    | strata_types::DType::I32 => t.as_floats()?.to_vec(),
                };
                F64Val::Tensor(F64Tensor {
                    shape: t.shape,
                    data: F64Data::Float(q),
                })
            }
            Op::RouteTopK { logits, top_k } => {
                let l = get_t(*logits, env)?;
                let t_count = l.shape[0];
                let e_count = l.shape[1];
                let lv = l.as_floats()?;
                let mut buckets: Vec<Vec<(u32, f64)>> = vec![Vec::new(); e_count];
                for t in 0..t_count {
                    let row = &lv[t * e_count..(t + 1) * e_count];
                    let mut pairs: Vec<(usize, f64)> = row.iter().copied().enumerate().collect();
                    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let top = &pairs[..*top_k];
                    let max_v = top
                        .iter()
                        .map(|&(_, v)| v)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = top.iter().map(|&(_, v)| (v - max_v).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    for (&(e, _), &ev) in top.iter().zip(&exps) {
                        buckets[e].push((t as u32, ev / denom));
                    }
                }
                let mut offsets = Vec::with_capacity(e_count + 1);
                let mut token_indices = Vec::with_capacity(t_count * top_k);
                let mut expert_indices = Vec::with_capacity(t_count * top_k);
                let mut gates = Vec::with_capacity(t_count * top_k);
                let mut cur = 0_u32;
                offsets.push(0);
                for (e, b) in buckets.into_iter().enumerate() {
                    for (tok, g) in b {
                        token_indices.push(tok);
                        expert_indices.push(e as u32);
                        gates.push(g);
                        cur += 1;
                    }
                    offsets.push(cur);
                }
                F64Val::Jagged(F64Jagged {
                    num_tokens: t_count,
                    num_experts: e_count,
                    hidden_dim: None,
                    offsets,
                    token_indices,
                    expert_indices,
                    gates,
                    data: None,
                })
            }
            Op::JaggedGather {
                src,
                route,
                weighted,
            } => {
                let s = get_t(*src, env)?;
                let r = get_j(*route, env)?;
                let d = s.shape[1];
                let sv = s.as_floats()?;
                let mut packed = vec![0.0_f64; r.token_indices.len() * d];
                for (slot, (&tok, &g)) in r.token_indices.iter().zip(&r.gates).enumerate() {
                    let t = tok as usize;
                    let w = if *weighted { g } else { 1.0 };
                    for c in 0..d {
                        packed[slot * d + c] = sv[t * d + c] * w;
                    }
                }
                F64Val::Jagged(F64Jagged {
                    hidden_dim: Some(d),
                    data: Some(packed),
                    ..r
                })
            }
            Op::GroupedMatMul { lhs, rhs } => {
                let l = get_j(*lhs, env)?;
                let r = get_t(*rhs, env)?;
                let d_in = l
                    .hidden_dim
                    .ok_or_else(|| CpuExecError::Internal("missing d_in".to_owned()))?;
                let d_out = r.shape[2];
                let lv = l
                    .data
                    .as_ref()
                    .ok_or_else(|| CpuExecError::Internal("missing lhs data".to_owned()))?;
                let rv = r.as_floats()?;
                let mut out = vec![0.0_f64; l.token_indices.len() * d_out];
                for e in 0..l.num_experts {
                    let st = l.offsets[e] as usize;
                    let en = l.offsets[e + 1] as usize;
                    for slot in st..en {
                        for j in 0..d_out {
                            let mut acc = 0.0_f64;
                            for p in 0..d_in {
                                acc += lv[slot * d_in + p] * rv[e * d_in * d_out + p * d_out + j];
                            }
                            out[slot * d_out + j] = acc;
                        }
                    }
                }
                F64Val::Jagged(F64Jagged {
                    hidden_dim: Some(d_out),
                    data: Some(out),
                    ..l
                })
            }
            Op::GroupedMatMulGradW { lhs, grad_out } => {
                let l = get_j(*lhs, env)?;
                let g = get_j(*grad_out, env)?;
                let d_in = l
                    .hidden_dim
                    .ok_or_else(|| CpuExecError::Internal("missing d_in".to_owned()))?;
                let d_out = g
                    .hidden_dim
                    .ok_or_else(|| CpuExecError::Internal("missing d_out".to_owned()))?;
                let lv = l
                    .data
                    .as_ref()
                    .ok_or_else(|| CpuExecError::Internal("missing lv".to_owned()))?;
                let gv = g
                    .data
                    .as_ref()
                    .ok_or_else(|| CpuExecError::Internal("missing gv".to_owned()))?;
                let mut dw = vec![0.0_f64; l.num_experts * d_in * d_out];
                for e in 0..l.num_experts {
                    let st = l.offsets[e] as usize;
                    let en = l.offsets[e + 1] as usize;
                    for slot in st..en {
                        for p in 0..d_in {
                            for j in 0..d_out {
                                dw[e * d_in * d_out + p * d_out + j] +=
                                    lv[slot * d_in + p] * gv[slot * d_out + j];
                            }
                        }
                    }
                }
                F64Val::Tensor(F64Tensor {
                    shape: vec![l.num_experts, d_in, d_out],
                    data: F64Data::Float(dw),
                })
            }
            Op::JaggedScatterAdd {
                src,
                route,
                weighted,
            } => {
                let s = get_j(*src, env)?;
                let r = get_j(*route, env)?;
                let d = s
                    .hidden_dim
                    .ok_or_else(|| CpuExecError::Internal("missing d".to_owned()))?;
                let sv = s
                    .data
                    .as_ref()
                    .ok_or_else(|| CpuExecError::Internal("missing sv".to_owned()))?;
                let mut out = vec![0.0_f64; r.num_tokens * d];
                for (slot, (&tok, &g)) in r.token_indices.iter().zip(&r.gates).enumerate() {
                    let t = tok as usize;
                    let w = if *weighted { g } else { 1.0 };
                    for c in 0..d {
                        out[t * d + c] += w * sv[slot * d + c];
                    }
                }
                F64Val::Tensor(F64Tensor {
                    shape: vec![r.num_tokens, d],
                    data: F64Data::Float(out),
                })
            }
            Op::RouteTopKGrad {
                routed_out,
                grad_y,
                route,
            } => {
                let ro = get_j(*routed_out, env)?;
                let gy = get_t(*grad_y, env)?;
                let r = get_j(*route, env)?;
                let d = ro
                    .hidden_dim
                    .ok_or_else(|| CpuExecError::Internal("missing d".to_owned()))?;
                let rv = ro
                    .data
                    .as_ref()
                    .ok_or_else(|| CpuExecError::Internal("missing rv".to_owned()))?;
                let gyv = gy.as_floats()?;
                let mut dg = vec![0.0_f64; r.token_indices.len()];
                let mut wsum = vec![0.0_f64; r.num_tokens];
                for slot in 0..r.token_indices.len() {
                    let t = r.token_indices[slot] as usize;
                    let mut dot = 0.0_f64;
                    for c in 0..d {
                        dot += gyv[t * d + c] * rv[slot * d + c];
                    }
                    dg[slot] = dot;
                    wsum[t] += r.gates[slot] * dot;
                }
                let mut dl = vec![0.0_f64; r.num_tokens * r.num_experts];
                for (slot, &dg_val) in dg.iter().enumerate() {
                    let t = r.token_indices[slot] as usize;
                    let e = r.expert_indices[slot] as usize;
                    dl[t * r.num_experts + e] += r.gates[slot] * (dg_val - wsum[t]);
                }
                F64Val::Tensor(F64Tensor {
                    shape: vec![r.num_tokens, r.num_experts],
                    data: F64Data::Float(dl),
                })
            }
            Op::JaggedFill { like, scalar } => {
                let l = get_j(*like, env)?;
                let d = l
                    .hidden_dim
                    .ok_or_else(|| CpuExecError::Internal("missing d".to_owned()))?;
                let n = l.token_indices.len() * d;
                F64Val::Jagged(F64Jagged {
                    data: Some(vec![*scalar; n]),
                    ..l
                })
            }
            Op::Collective {
                kind,
                input,
                axis,
                world_size,
            } => {
                let t = get_t(*input, env)?;
                let vals = t.as_floats()?;
                let (out_shape, out_vals) =
                    eval_collective_f64(*kind, &t.shape, vals, *axis, *world_size)?;
                F64Val::Tensor(F64Tensor {
                    shape: out_shape,
                    data: F64Data::Float(out_vals),
                })
            }
            Op::Fwht { input, block_size } => {
                let t = get_t(*input, env)?;
                let bs = *block_size as usize;
                let mut vals = t.as_floats()?.to_vec();
                let inv_sqrt = 1.0_f64 / (bs as f64).sqrt();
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
                F64Val::Tensor(F64Tensor {
                    shape: t.shape.clone(),
                    data: F64Data::Float(vals),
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
                let apply = |x: f64, y: f64| match kind {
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
                };
                match (env.get(lhs).cloned(), env.get(rhs).cloned()) {
                    (Some(F64Val::Tensor(a)), Some(F64Val::Tensor(b))) => {
                        let out = a
                            .as_floats()?
                            .iter()
                            .zip(b.as_floats()?)
                            .map(|(&x, &y)| apply(x, y))
                            .collect();
                        F64Val::Tensor(F64Tensor {
                            shape: a.shape,
                            data: F64Data::Float(out),
                        })
                    }
                    (Some(F64Val::Jagged(a)), Some(F64Val::Jagged(b))) => {
                        let av = a
                            .data
                            .as_ref()
                            .ok_or_else(|| CpuExecError::Internal("missing a".to_owned()))?;
                        let bv = b
                            .data
                            .as_ref()
                            .ok_or_else(|| CpuExecError::Internal("missing b".to_owned()))?;
                        let out = av.iter().zip(bv).map(|(&x, &y)| apply(x, y)).collect();
                        F64Val::Jagged(F64Jagged {
                            data: Some(out),
                            ..a
                        })
                    }
                    _ => {
                        return Err(CpuExecError::Internal(
                            "mismatched f64 binary operands".to_owned(),
                        ));
                    }
                }
            }
            Op::Unary { kind, input } => {
                let apply = |x: f64| match kind {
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
                };
                match env.get(input).cloned() {
                    Some(F64Val::Tensor(a)) => {
                        let out = a.as_floats()?.iter().map(|&x| apply(x)).collect();
                        F64Val::Tensor(F64Tensor {
                            shape: a.shape,
                            data: F64Data::Float(out),
                        })
                    }
                    Some(F64Val::Jagged(a)) => {
                        let av = a
                            .data
                            .as_ref()
                            .ok_or_else(|| CpuExecError::Internal("missing a".to_owned()))?;
                        let out = av.iter().map(|&x| apply(x)).collect();
                        F64Val::Jagged(F64Jagged {
                            data: Some(out),
                            ..a
                        })
                    }
                    _ => {
                        return Err(CpuExecError::Internal(
                            "invalid f64 unary operand".to_owned(),
                        ));
                    }
                }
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
                    SliceStart::Dim(d) => d
                        .substitute(dim_env)
                        .and_then(|x| x.as_const())
                        .ok_or_else(|| {
                            CpuExecError::Internal("non-concrete slice dim".to_owned())
                        })?,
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

fn eval_collective_f64(
    kind: strata_types::CollectiveOp,
    shape: &[usize],
    vals: &[f64],
    axis: usize,
    world_size: u32,
) -> Result<(Vec<usize>, Vec<f64>), CpuExecError> {
    let w = (world_size as usize).max(1);
    let mut out_shape = shape.to_vec();
    let out = match kind {
        strata_types::CollectiveOp::AllReduce => {
            let wf = w as f64;
            vals.iter().map(|&v| v * wf).collect()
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
            let mut out = vec![0.0_f64; outer * (dim * w) * inner];
            for o in 0..outer {
                for r in 0..w {
                    for d in 0..dim {
                        for k in 0..inner {
                            out[((o * w + r) * dim + d) * inner + k] =
                                vals[(o * dim + d) * inner + k];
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
            let mut out = vec![0.0_f64; outer * chunk * inner];
            for o in 0..outer {
                for d in 0..chunk {
                    for k in 0..inner {
                        let mut acc = 0.0_f64;
                        for r in 0..w {
                            acc += vals[((o * w + r) * chunk + d) * inner + k];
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
            let mut out = vec![0.0_f64; vals.len()];
            for o in 0..outer {
                for r in 0..w {
                    let dst_r = w - 1 - r;
                    for d in 0..chunk {
                        for k in 0..inner {
                            out[((o * w + dst_r) * chunk + d) * inner + k] =
                                vals[((o * w + r) * chunk + d) * inner + k];
                        }
                    }
                }
            }
            out
        }
    };
    Ok((out_shape, out))
}
