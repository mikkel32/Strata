//! Helper kernels & shape/dimension utilities for Milestone 15's zero-fallback GPU `TensorIR`
//! executor (`executor.rs`), keeping every module cohesive and strictly under ~400 lines.

use std::collections::BTreeMap;
use std::rc::Rc;

use strata_codegen_cpu::{JaggedValue, RuntimeValue, TensorData, TensorValue};
use strata_ir::{ConstTensorData, Function};
use strata_types::{
    Bf16, DType, DimExpr, DimVarId, MemoryTier, PackedFp4, PackedT158, PackedU2, Shape,
    TernaryLayout,
};

use crate::gpu_ops::GpuKernelLib;
use crate::{CudaSession, DeviceBuffer, RuntimeError};

/// GPU-resident zero-padding CSR `Jagged` MoE value (100% in VRAM, zero host round-trips).
#[derive(Debug, Clone)]
pub(crate) struct GpuJagged {
    pub dtype: DType,
    pub tier: MemoryTier,
    pub num_tokens: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_dim: Option<usize>,
    pub offsets: Rc<DeviceBuffer>,
    pub tok_ids: Rc<DeviceBuffer>,
    pub exp_ids: Rc<DeviceBuffer>,
    pub gates: Rc<DeviceBuffer>,
    pub data: Option<Rc<DeviceBuffer>>,
}

/// GPU-resident SSA runtime value covering every Strata tensor, sub-byte, `Jagged`, and tuple type.
#[derive(Debug, Clone)]
pub(crate) enum GpuVal {
    F32 {
        shape: Vec<usize>,
        tier: MemoryTier,
        logical_dtype: DType,
        buf: Rc<DeviceBuffer>,
    },
    I32 {
        shape: Vec<usize>,
        tier: MemoryTier,
        buf: Rc<DeviceBuffer>,
    },
    SubByte {
        shape: Vec<usize>,
        tier: MemoryTier,
        dtype: DType,
        layout: TernaryLayout,
        f32_buf: Rc<DeviceBuffer>,
        radix_buf: Option<(PackedT158, Rc<DeviceBuffer>)>,
    },
    Jagged(GpuJagged),
    Tuple(Vec<GpuVal>),
}

impl GpuVal {
    pub(crate) fn with_tier(&self, tier: MemoryTier) -> Self {
        match self {
            Self::F32 {
                shape,
                logical_dtype,
                buf,
                ..
            } => Self::F32 {
                shape: shape.clone(),
                tier,
                logical_dtype: *logical_dtype,
                buf: Rc::clone(buf),
            },
            Self::I32 { shape, buf, .. } => Self::I32 {
                shape: shape.clone(),
                tier,
                buf: Rc::clone(buf),
            },
            Self::SubByte {
                shape,
                dtype,
                layout,
                f32_buf,
                radix_buf,
                ..
            } => Self::SubByte {
                shape: shape.clone(),
                tier,
                dtype: *dtype,
                layout: *layout,
                f32_buf: Rc::clone(f32_buf),
                radix_buf: radix_buf.as_ref().map(|(p, b)| (p.clone(), Rc::clone(b))),
            },
            Self::Jagged(j) => {
                let mut jc = j.clone();
                jc.tier = tier;
                Self::Jagged(jc)
            }
            Self::Tuple(elems) => Self::Tuple(elems.clone()),
        }
    }

    pub(crate) fn as_b32_buf(
        &self,
    ) -> Result<(&[usize], MemoryTier, DType, &DeviceBuffer), RuntimeError> {
        match self {
            Self::F32 {
                shape,
                tier,
                logical_dtype,
                buf,
            } => Ok((shape, *tier, *logical_dtype, buf.as_ref())),
            Self::I32 { shape, tier, buf } => Ok((shape, *tier, DType::I32, buf.as_ref())),
            Self::SubByte {
                shape,
                tier,
                dtype,
                f32_buf,
                ..
            } => Ok((shape, *tier, *dtype, f32_buf.as_ref())),
            Self::Jagged(_) | Self::Tuple(_) => Err(RuntimeError::InvalidArgument(
                "expected dense tensor operand on GPU".to_owned(),
            )),
        }
    }

    pub(crate) fn wrap_b32_like(
        &self,
        shape: Vec<usize>,
        tier: MemoryTier,
        buf: Rc<DeviceBuffer>,
    ) -> Result<Self, RuntimeError> {
        match self {
            Self::F32 { logical_dtype, .. } => Ok(Self::F32 {
                shape,
                tier,
                logical_dtype: *logical_dtype,
                buf,
            }),
            Self::I32 { .. } => Ok(Self::I32 { shape, tier, buf }),
            Self::SubByte { dtype, layout, .. } => Ok(Self::SubByte {
                shape,
                tier,
                dtype: *dtype,
                layout: *layout,
                f32_buf: buf,
                radix_buf: None,
            }),
            Self::Jagged(_) | Self::Tuple(_) => Err(RuntimeError::InvalidArgument(
                "cannot wrap non-dense tensor as dense GPU buffer".to_owned(),
            )),
        }
    }

    pub(crate) fn to_host(&self) -> Result<RuntimeValue, RuntimeError> {
        match self {
            Self::F32 {
                shape,
                tier,
                logical_dtype,
                buf,
            } => {
                let len: usize = shape.iter().product();
                let vals = buf.copy_to_host_f32(len)?;
                let data = match logical_dtype {
                    DType::F32 => TensorData::F32(vals),
                    DType::Bf16 => TensorData::Bf16(vals.into_iter().map(Bf16::from_f32).collect()),
                    DType::Fp8E4m3 => TensorData::Fp8E4m3(
                        vals.into_iter()
                            .map(strata_types::Fp8E4m3::from_f32)
                            .collect(),
                    ),
                    DType::Fp8E5m2 => TensorData::Fp8E5m2(
                        vals.into_iter()
                            .map(strata_types::Fp8E5m2::from_f32)
                            .collect(),
                    ),
                    DType::T1_58
                    | DType::U2
                    | DType::Fp4
                    | DType::I32
                    | DType::BitPlane { .. }
                    | DType::ProceduralWeight { .. } => TensorData::F32(vals),
                };
                Ok(RuntimeValue::Tensor(TensorValue {
                    shape: shape.clone(),
                    tier: *tier,
                    data,
                }))
            }
            Self::I32 { shape, tier, buf } => {
                let len: usize = shape.iter().product();
                let raw = buf.copy_to_host_u32(len)?;
                Ok(RuntimeValue::Tensor(TensorValue {
                    shape: shape.clone(),
                    tier: *tier,
                    data: TensorData::I32(raw.into_iter().map(|u| u as i32).collect()),
                }))
            }
            Self::SubByte {
                shape,
                tier,
                dtype,
                layout,
                f32_buf,
                radix_buf,
            } => {
                let data = match dtype {
                    DType::T1_58 => {
                        if let Some((p, _)) = radix_buf
                            && p.layout() == *layout
                        {
                            TensorData::T1_58(p.clone())
                        } else {
                            let len: usize = shape.iter().product();
                            let vals = f32_buf.copy_to_host_f32(len)?;
                            TensorData::T1_58(
                                PackedT158::quantize_f32_with_layout(&vals, *layout)
                                    .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?,
                            )
                        }
                    }
                    DType::U2 => {
                        let len: usize = shape.iter().product();
                        let vals = f32_buf.copy_to_host_f32(len)?;
                        TensorData::U2(
                            PackedU2::quantize_f32(&vals)
                                .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?,
                        )
                    }
                    DType::Fp4 => {
                        let len: usize = shape.iter().product();
                        let vals = f32_buf.copy_to_host_f32(len)?;
                        TensorData::Fp4(
                            PackedFp4::quantize_f32(&vals)
                                .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?,
                        )
                    }
                    DType::F32
                    | DType::Bf16
                    | DType::Fp8E4m3
                    | DType::Fp8E5m2
                    | DType::I32
                    | DType::BitPlane { .. }
                    | DType::ProceduralWeight { .. } => {
                        let len: usize = shape.iter().product();
                        TensorData::F32(f32_buf.copy_to_host_f32(len)?)
                    }
                };
                Ok(RuntimeValue::Tensor(TensorValue {
                    shape: shape.clone(),
                    tier: *tier,
                    data,
                }))
            }
            Self::Jagged(j) => {
                let total_slots = j.num_tokens * j.top_k;
                let offsets = j.offsets.copy_to_host_u32(j.num_experts + 1)?;
                let token_indices = j.tok_ids.copy_to_host_u32(total_slots)?;
                let expert_indices = j.exp_ids.copy_to_host_u32(total_slots)?;
                let gates = j.gates.copy_to_host_f32(total_slots)?;
                let data = match (&j.data, j.hidden_dim) {
                    (Some(buf), Some(d)) => {
                        let vals = buf.copy_to_host_f32(total_slots * d)?;
                        let td = match j.dtype {
                            DType::Bf16 => {
                                TensorData::Bf16(vals.into_iter().map(Bf16::from_f32).collect())
                            }
                            DType::Fp8E4m3 => TensorData::Fp8E4m3(
                                vals.into_iter()
                                    .map(strata_types::Fp8E4m3::from_f32)
                                    .collect(),
                            ),
                            DType::Fp8E5m2 => TensorData::Fp8E5m2(
                                vals.into_iter()
                                    .map(strata_types::Fp8E5m2::from_f32)
                                    .collect(),
                            ),
                            DType::F32
                            | DType::T1_58
                            | DType::U2
                            | DType::Fp4
                            | DType::I32
                            | DType::BitPlane { .. }
                            | DType::ProceduralWeight { .. } => TensorData::F32(vals),
                        };
                        Some(td)
                    }
                    _ => None,
                };
                Ok(RuntimeValue::Jagged(JaggedValue {
                    dtype: j.dtype,
                    tier: j.tier,
                    num_tokens: j.num_tokens,
                    num_experts: j.num_experts,
                    top_k: j.top_k,
                    hidden_dim: j.hidden_dim,
                    offsets,
                    token_indices,
                    expert_indices,
                    gates,
                    data,
                }))
            }
            Self::Tuple(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for elem in elems {
                    let RuntimeValue::Tensor(tv) = elem.to_host()? else {
                        return Err(RuntimeError::InvalidArgument(
                            "tuple return element must be Tensor".to_owned(),
                        ));
                    };
                    out.push(tv);
                }
                Ok(RuntimeValue::Tuple(out))
            }
        }
    }
}

pub(crate) fn upload_tensor(
    session: &CudaSession,
    tv: &TensorValue,
) -> Result<GpuVal, RuntimeError> {
    match &tv.data {
        TensorData::F32(v) => Ok(GpuVal::F32 {
            shape: tv.shape.clone(),
            tier: tv.tier,
            logical_dtype: DType::F32,
            buf: Rc::new(session.alloc_and_upload_f32(v)?),
        }),
        TensorData::Bf16(v) => {
            let f32s: Vec<f32> = v.iter().map(|b| b.to_f32()).collect();
            Ok(GpuVal::F32 {
                shape: tv.shape.clone(),
                tier: tv.tier,
                logical_dtype: DType::Bf16,
                buf: Rc::new(session.alloc_and_upload_f32(&f32s)?),
            })
        }
        TensorData::Fp8E4m3(v) => {
            let f32s: Vec<f32> = v.iter().map(|b| b.to_f32()).collect();
            Ok(GpuVal::F32 {
                shape: tv.shape.clone(),
                tier: tv.tier,
                logical_dtype: DType::Fp8E4m3,
                buf: Rc::new(session.alloc_and_upload_f32(&f32s)?),
            })
        }
        TensorData::Fp8E5m2(v) => {
            let f32s: Vec<f32> = v.iter().map(|b| b.to_f32()).collect();
            Ok(GpuVal::F32 {
                shape: tv.shape.clone(),
                tier: tv.tier,
                logical_dtype: DType::Fp8E5m2,
                buf: Rc::new(session.alloc_and_upload_f32(&f32s)?),
            })
        }
        TensorData::T1_58(p) => {
            let trits = p
                .unpack()
                .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;
            let f32s: Vec<f32> = trits.into_iter().map(f32::from).collect();
            let f32_buf = Rc::new(session.alloc_and_upload_f32(&f32s)?);
            let radix = if p.layout() == TernaryLayout::Radix3x5 {
                p.clone()
            } else {
                p.convert_layout(TernaryLayout::Radix3x5)
                    .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
            };
            let radix_buf = if let Some(bytes) = radix.storage_bytes_slice() {
                let d_bytes = Rc::new(session.alloc_and_upload_u8(bytes)?);
                Some((radix, d_bytes))
            } else {
                None
            };
            Ok(GpuVal::SubByte {
                shape: tv.shape.clone(),
                tier: tv.tier,
                dtype: DType::T1_58,
                layout: p.layout(),
                f32_buf,
                radix_buf,
            })
        }
        TensorData::U2(p) => {
            let f32s: Vec<f32> = p.unpack().into_iter().map(f32::from).collect();
            Ok(GpuVal::SubByte {
                shape: tv.shape.clone(),
                tier: tv.tier,
                dtype: DType::U2,
                layout: TernaryLayout::Radix3x5,
                f32_buf: Rc::new(session.alloc_and_upload_f32(&f32s)?),
                radix_buf: None,
            })
        }
        TensorData::Fp4(p) => {
            let f32s = p.unpack_f32();
            Ok(GpuVal::SubByte {
                shape: tv.shape.clone(),
                tier: tv.tier,
                dtype: DType::Fp4,
                layout: TernaryLayout::Radix3x5,
                f32_buf: Rc::new(session.alloc_and_upload_f32(&f32s)?),
                radix_buf: None,
            })
        }
        TensorData::I32(v) => {
            let u32s: Vec<u32> = v.iter().map(|&x| x as u32).collect();
            Ok(GpuVal::I32 {
                shape: tv.shape.clone(),
                tier: tv.tier,
                buf: Rc::new(session.alloc_and_upload_u32(&u32s)?),
            })
        }
    }
}

pub(crate) fn upload_const(
    session: &CudaSession,
    data: &ConstTensorData,
    shape: Vec<usize>,
    tier: MemoryTier,
) -> Result<GpuVal, RuntimeError> {
    let tv = TensorValue {
        shape,
        tier,
        data: match data {
            ConstTensorData::F32(v) => TensorData::F32(v.clone()),
            ConstTensorData::Bf16(v) => TensorData::Bf16(v.clone()),
            ConstTensorData::Fp8E4m3(v) => TensorData::Fp8E4m3(v.clone()),
            ConstTensorData::Fp8E5m2(v) => TensorData::Fp8E5m2(v.clone()),
            ConstTensorData::T1_58(p) => TensorData::T1_58(p.clone()),
            ConstTensorData::U2(p) => TensorData::U2(p.clone()),
            ConstTensorData::Fp4(p) => TensorData::Fp4(p.clone()),
            ConstTensorData::I32(v) => TensorData::I32(v.clone()),
        },
    };
    upload_tensor(session, &tv)
}

pub(crate) fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1_usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

pub(crate) fn resolve_dim_u64(
    dim: &DimExpr,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    func: &Function,
) -> Result<u64, RuntimeError> {
    let sub = dim.substitute(dim_env).ok_or_else(|| {
        RuntimeError::InvalidArgument(format!(
            "failed dim substitution `{}` in `@{}`",
            dim.format_with(&func.dim_params),
            func.name
        ))
    })?;
    sub.as_const().ok_or_else(|| {
        RuntimeError::InvalidArgument(format!(
            "non-concrete dim `{}` in `@{}`",
            sub.format_with(&func.dim_params),
            func.name
        ))
    })
}

pub(crate) fn resolve_shape(
    shape: &Shape,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    func: &Function,
) -> Result<Vec<usize>, RuntimeError> {
    let sub = shape.substitute(dim_env).ok_or_else(|| {
        RuntimeError::InvalidArgument(format!(
            "failed shape substitution `{}` in `@{}`",
            shape.format_with(&func.dim_params),
            func.name
        ))
    })?;
    sub.concrete_dims().ok_or_else(|| {
        RuntimeError::InvalidArgument(format!(
            "non-concrete shape `{}` in `@{}`",
            sub.format_with(&func.dim_params),
            func.name
        ))
    })
}

pub(crate) fn infer_dim_env_from_args(
    module: &strata_ir::Module,
    func: &Function,
    args: &[GpuVal],
) -> Result<BTreeMap<DimVarId, DimExpr>, RuntimeError> {
    let mut env = BTreeMap::new();
    for (param, arg) in func.params.iter().zip(args) {
        let Some(p_def) = func.values.get(param.value) else {
            continue;
        };
        let Some(p_vty) = module.value_type_of(p_def.ty) else {
            continue;
        };
        if let Some(tty) = p_vty.as_tensor()
            && let Ok((arg_shape, _, _, _)) = arg.as_b32_buf()
        {
            for (d_expr, &actual) in tty.shape.dims().iter().zip(arg_shape) {
                if let DimExpr::Var(v) = d_expr {
                    env.insert(*v, DimExpr::Const(actual as u64));
                }
            }
        }
    }
    Ok(env)
}

/// Dispatch `Op::RouteTopK` 100% natively in GPU VRAM with zero host sync.
pub(crate) fn gpu_route_topk(
    kernels: &GpuKernelLib<'_>,
    logits: &GpuVal,
    top_k: usize,
    launches: &mut u64,
) -> Result<GpuVal, RuntimeError> {
    let GpuVal::F32 {
        shape,
        logical_dtype,
        buf: logits_buf,
        ..
    } = logits
    else {
        return Err(RuntimeError::InvalidArgument(
            "route_topk requires float [T, E] logits on GPU".to_owned(),
        ));
    };
    if shape.len() != 2 {
        return Err(RuntimeError::InvalidArgument(
            "route_topk requires 2D [T, E] logits".to_owned(),
        ));
    }
    let (t_cnt, e_cnt) = (shape[0], shape[1]);
    let total_slots = t_cnt * top_k;
    let s = kernels.session;
    let top_exp = s.alloc_bytes(total_slots * 4)?;
    let top_gate = s.alloc_bytes(total_slots * 4)?;
    kernels.route_topk_select(
        logits_buf,
        &top_exp,
        &top_gate,
        t_cnt as u32,
        e_cnt as u32,
        top_k as u32,
    )?;
    *launches += 1;

    let offsets = Rc::new(s.alloc_bytes((e_cnt + 1) * 4)?);
    let tok_ids = Rc::new(s.alloc_bytes(total_slots * 4)?);
    let exp_ids = Rc::new(s.alloc_bytes(total_slots * 4)?);
    let gates = Rc::new(s.alloc_bytes(total_slots * 4)?);
    kernels.route_csr_pack(
        &top_exp,
        &top_gate,
        &offsets,
        &tok_ids,
        &exp_ids,
        &gates,
        t_cnt as u32,
        e_cnt as u32,
        top_k as u32,
    )?;
    *launches += 1;

    Ok(GpuVal::Jagged(GpuJagged {
        dtype: *logical_dtype,
        tier: MemoryTier::Reg,
        num_tokens: t_cnt,
        num_experts: e_cnt,
        top_k,
        hidden_dim: None,
        offsets,
        tok_ids,
        exp_ids,
        gates,
        data: None,
    }))
}
