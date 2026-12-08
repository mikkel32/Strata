use strata_ir::{BinaryOp, UnaryOp};
use strata_types::{
    Bf16, DType, Fp8E4m3, Fp8E5m2, MemoryTier, PackT158Error, PackedFp4, PackedT158, PackedU2,
    TernaryLayout,
};

use crate::error::CpuExecError;
use crate::value::{TensorData, TensorValue};

pub fn eval_fill(
    dtype: DType,
    shape: Vec<usize>,
    tier: MemoryTier,
    scalar: f64,
) -> Result<TensorValue, CpuExecError> {
    let mut n: usize = 1;
    for &d in &shape {
        n = n
            .checked_mul(d)
            .ok_or_else(|| CpuExecError::Internal("tensor element count overflow".to_owned()))?;
    }
    let data = match dtype {
        DType::F32 => TensorData::F32(vec![scalar as f32; n]),
        DType::Bf16 => TensorData::Bf16(vec![Bf16::from_f32(scalar as f32); n]),
        DType::Fp8E4m3 => TensorData::Fp8E4m3(vec![Fp8E4m3::from_f32(scalar as f32); n]),
        DType::Fp8E5m2 => TensorData::Fp8E5m2(vec![Fp8E5m2::from_f32(scalar as f32); n]),
        DType::T1_58 => {
            let trit: i8 = if scalar == -1.0 {
                -1
            } else if scalar == 0.0 {
                0
            } else if scalar == 1.0 {
                1
            } else {
                return Err(CpuExecError::PackError(PackT158Error::InvalidTrit {
                    index: 0,
                    value: scalar.to_string(),
                }));
            };
            TensorData::T1_58(PackedT158::pack(&vec![trit; n])?)
        }
        DType::U2 => TensorData::U2(PackedU2::pack(&vec![
            scalar.round().clamp(0.0, 3.0) as u8;
            n
        ])?),
        DType::Fp4 => TensorData::Fp4(PackedFp4::quantize_f32(&vec![scalar as f32; n])?),
        DType::I32 => TensorData::I32(vec![scalar as i32; n]),
        DType::BitPlane { .. } | DType::ProceduralWeight { .. } => {
            TensorData::F32(vec![scalar as f32; n])
        }
    };
    Ok(TensorValue { shape, tier, data })
}

/// Deterministic row-major 2D or batched N-D matrix multiplication with `f32` accumulation
/// (matching NVIDIA Tensor Core BF16-in / FP32-accumulate semantics).
pub fn eval_matmul(lhs: &TensorValue, rhs: &TensorValue) -> Result<TensorValue, CpuExecError> {
    let rank = lhs.shape.len();
    if rank < 2 || rhs.shape.len() != rank {
        return Err(CpuExecError::Internal(format!(
            "matmul requires matching rank >= 2 tensors, got {:?} and {:?}",
            lhs.shape, rhs.shape
        )));
    }
    let batch_dims = &lhs.shape[..rank - 2];
    if batch_dims != &rhs.shape[..rank - 2] {
        return Err(CpuExecError::ShapeMismatch {
            expected: lhs.shape.clone(),
            found: rhs.shape.clone(),
        });
    }
    let m = lhs.shape[rank - 2];
    let k = lhs.shape[rank - 1];
    let k_rhs = rhs.shape[rank - 2];
    let n = rhs.shape[rank - 1];
    if k != k_rhs {
        return Err(CpuExecError::ShapeMismatch {
            expected: vec![k, n],
            found: rhs.shape.clone(),
        });
    }

    let batches: usize = batch_dims.iter().product();
    let lhs_stride = m * k;
    let rhs_stride = k * n;
    let out_stride = m * n;

    let data = match (&lhs.data, &rhs.data) {
        (TensorData::F32(a), TensorData::F32(b)) => {
            let mut out = vec![0.0_f32; batches * out_stride];
            for batch in 0..batches {
                let a_off = batch * lhs_stride;
                let b_off = batch * rhs_stride;
                let o_off = batch * out_stride;
                if m * k * n >= 32 * 32 * 32 {
                    let res = crate::simd_kernels::gemm_f32_blocked_mt(
                        &a[a_off..a_off + lhs_stride],
                        &b[b_off..b_off + rhs_stride],
                        m,
                        k,
                        n,
                    );
                    out[o_off..o_off + out_stride].copy_from_slice(&res);
                } else {
                    for i in 0..m {
                        for j in 0..n {
                            let mut acc = 0.0_f32;
                            for p in 0..k {
                                acc += a[a_off + i * k + p] * b[b_off + p * n + j];
                            }
                            out[o_off + i * n + j] = acc;
                        }
                    }
                }
            }
            TensorData::F32(out)
        }
        (TensorData::Bf16(a), TensorData::Bf16(b)) => {
            let mut out = vec![Bf16::ZERO; batches * out_stride];
            for batch in 0..batches {
                let a_off = batch * lhs_stride;
                let b_off = batch * rhs_stride;
                let o_off = batch * out_stride;
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0.0_f32;
                        for p in 0..k {
                            acc += a[a_off + i * k + p].to_f32() * b[b_off + p * n + j].to_f32();
                        }
                        out[o_off + i * n + j] = Bf16::from_f32(acc);
                    }
                }
            }
            TensorData::Bf16(out)
        }
        (TensorData::Fp8E4m3(a), TensorData::Fp8E4m3(b)) => {
            let mut out = vec![Fp8E4m3::ZERO; batches * out_stride];
            for batch in 0..batches {
                let a_off = batch * lhs_stride;
                let b_off = batch * rhs_stride;
                let o_off = batch * out_stride;
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0.0_f32;
                        for p in 0..k {
                            acc += a[a_off + i * k + p].to_f32() * b[b_off + p * n + j].to_f32();
                        }
                        out[o_off + i * n + j] = Fp8E4m3::from_f32(acc);
                    }
                }
            }
            TensorData::Fp8E4m3(out)
        }
        (TensorData::Fp8E5m2(a), TensorData::Fp8E5m2(b)) => {
            let mut out = vec![Fp8E5m2::ZERO; batches * out_stride];
            for batch in 0..batches {
                let a_off = batch * lhs_stride;
                let b_off = batch * rhs_stride;
                let o_off = batch * out_stride;
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0.0_f32;
                        for p in 0..k {
                            acc += a[a_off + i * k + p].to_f32() * b[b_off + p * n + j].to_f32();
                        }
                        out[o_off + i * n + j] = Fp8E5m2::from_f32(acc);
                    }
                }
            }
            TensorData::Fp8E5m2(out)
        }
        (
            TensorData::T1_58(_) | TensorData::U2(_) | TensorData::Fp4(_) | TensorData::I32(_),
            TensorData::F32(_)
            | TensorData::Bf16(_)
            | TensorData::Fp8E4m3(_)
            | TensorData::Fp8E5m2(_)
            | TensorData::T1_58(_)
            | TensorData::U2(_)
            | TensorData::Fp4(_)
            | TensorData::I32(_),
        )
        | (
            TensorData::F32(_)
            | TensorData::Bf16(_)
            | TensorData::Fp8E4m3(_)
            | TensorData::Fp8E5m2(_),
            TensorData::T1_58(_) | TensorData::U2(_) | TensorData::Fp4(_) | TensorData::I32(_),
        ) => {
            return Err(CpuExecError::Internal(
                "non-float dtype cannot execute matmul directly".to_owned(),
            ));
        }
        (
            TensorData::F32(_),
            TensorData::Bf16(_) | TensorData::Fp8E4m3(_) | TensorData::Fp8E5m2(_),
        )
        | (
            TensorData::Bf16(_),
            TensorData::F32(_) | TensorData::Fp8E4m3(_) | TensorData::Fp8E5m2(_),
        )
        | (
            TensorData::Fp8E4m3(_),
            TensorData::F32(_) | TensorData::Bf16(_) | TensorData::Fp8E5m2(_),
        )
        | (
            TensorData::Fp8E5m2(_),
            TensorData::F32(_) | TensorData::Bf16(_) | TensorData::Fp8E4m3(_),
        ) => {
            return Err(CpuExecError::DTypeMismatch {
                expected: lhs.dtype(),
                found: rhs.dtype(),
            });
        }
    };

    let mut out_shape = batch_dims.to_vec();
    out_shape.push(m);
    out_shape.push(n);
    Ok(TensorValue {
        shape: out_shape,
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_binary(
    kind: BinaryOp,
    lhs: &TensorValue,
    rhs: &TensorValue,
) -> Result<TensorValue, CpuExecError> {
    if lhs.shape != rhs.shape {
        return Err(CpuExecError::ShapeMismatch {
            expected: lhs.shape.clone(),
            found: rhs.shape.clone(),
        });
    }
    let apply = |x: f32, y: f32| -> f32 {
        match kind {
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
        }
    };

    let data = match (&lhs.data, &rhs.data) {
        (TensorData::F32(a), TensorData::F32(b)) => {
            TensorData::F32(a.iter().zip(b).map(|(&x, &y)| apply(x, y)).collect())
        }
        (TensorData::Bf16(a), TensorData::Bf16(b)) => TensorData::Bf16(
            a.iter()
                .zip(b)
                .map(|(&x, &y)| Bf16::from_f32(apply(x.to_f32(), y.to_f32())))
                .collect(),
        ),
        (TensorData::Fp8E4m3(a), TensorData::Fp8E4m3(b)) => TensorData::Fp8E4m3(
            a.iter()
                .zip(b)
                .map(|(&x, &y)| Fp8E4m3::from_f32(apply(x.to_f32(), y.to_f32())))
                .collect(),
        ),
        (TensorData::Fp8E5m2(a), TensorData::Fp8E5m2(b)) => TensorData::Fp8E5m2(
            a.iter()
                .zip(b)
                .map(|(&x, &y)| Fp8E5m2::from_f32(apply(x.to_f32(), y.to_f32())))
                .collect(),
        ),
        (
            TensorData::T1_58(_) | TensorData::U2(_) | TensorData::Fp4(_) | TensorData::I32(_),
            TensorData::F32(_)
            | TensorData::Bf16(_)
            | TensorData::Fp8E4m3(_)
            | TensorData::Fp8E5m2(_)
            | TensorData::T1_58(_)
            | TensorData::U2(_)
            | TensorData::Fp4(_)
            | TensorData::I32(_),
        )
        | (
            TensorData::F32(_)
            | TensorData::Bf16(_)
            | TensorData::Fp8E4m3(_)
            | TensorData::Fp8E5m2(_),
            TensorData::T1_58(_) | TensorData::U2(_) | TensorData::Fp4(_) | TensorData::I32(_),
        ) => {
            return Err(CpuExecError::Internal(
                "non-float dtype cannot execute elementwise arithmetic".to_owned(),
            ));
        }
        (
            TensorData::F32(_),
            TensorData::Bf16(_) | TensorData::Fp8E4m3(_) | TensorData::Fp8E5m2(_),
        )
        | (
            TensorData::Bf16(_),
            TensorData::F32(_) | TensorData::Fp8E4m3(_) | TensorData::Fp8E5m2(_),
        )
        | (
            TensorData::Fp8E4m3(_),
            TensorData::F32(_) | TensorData::Bf16(_) | TensorData::Fp8E5m2(_),
        )
        | (
            TensorData::Fp8E5m2(_),
            TensorData::F32(_) | TensorData::Bf16(_) | TensorData::Fp8E4m3(_),
        ) => {
            return Err(CpuExecError::DTypeMismatch {
                expected: lhs.dtype(),
                found: rhs.dtype(),
            });
        }
    };

    Ok(TensorValue {
        shape: lhs.shape.clone(),
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_unary(kind: UnaryOp, input: &TensorValue) -> Result<TensorValue, CpuExecError> {
    let apply = |x: f32| -> f32 {
        match kind {
            UnaryOp::Neg => -x,
            UnaryOp::Exp => x.exp(),
            UnaryOp::Log => x.ln(),
            UnaryOp::Rsqrt => 1.0 / x.sqrt(),
            UnaryOp::Sin => x.sin(),
            UnaryOp::Cos => x.cos(),
            UnaryOp::Tanh => x.tanh(),
            UnaryOp::Relu => {
                if x > 0.0 {
                    x
                } else {
                    0.0
                }
            }
            UnaryOp::Silu => x / (1.0 + (-x).exp()),
            UnaryOp::Gelu => {
                const SQRT_2_OVER_PI: f32 = 0.797_884_6;
                const COEFF: f32 = 0.044_715;
                let inner = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
                0.5 * x * (1.0 + inner.tanh())
            }
            UnaryOp::GtZero => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    };

    let data = match &input.data {
        TensorData::F32(v) => TensorData::F32(v.iter().map(|&x| apply(x)).collect()),
        TensorData::Bf16(v) => TensorData::Bf16(
            v.iter()
                .map(|&x| Bf16::from_f32(apply(x.to_f32())))
                .collect(),
        ),
        TensorData::Fp8E4m3(v) => TensorData::Fp8E4m3(
            v.iter()
                .map(|&x| Fp8E4m3::from_f32(apply(x.to_f32())))
                .collect(),
        ),
        TensorData::Fp8E5m2(v) => TensorData::Fp8E5m2(
            v.iter()
                .map(|&x| Fp8E5m2::from_f32(apply(x.to_f32())))
                .collect(),
        ),
        TensorData::T1_58(_) | TensorData::U2(_) | TensorData::Fp4(_) | TensorData::I32(_) => {
            return Err(CpuExecError::Internal(
                "non-float dtype cannot execute unary activation".to_owned(),
            ));
        }
    };

    Ok(TensorValue {
        shape: input.shape.clone(),
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_cast(input: &TensorValue, target: DType) -> Result<TensorValue, CpuExecError> {
    let floats: Vec<f32> = match &input.data {
        TensorData::F32(v) => v.clone(),
        TensorData::Bf16(v) => v.iter().map(|&x| x.to_f32()).collect(),
        TensorData::Fp8E4m3(v) => v.iter().map(|&x| x.to_f32()).collect(),
        TensorData::Fp8E5m2(v) => v.iter().map(|&x| x.to_f32()).collect(),
        TensorData::T1_58(_) | TensorData::U2(_) | TensorData::Fp4(_) | TensorData::I32(_) => {
            return Err(CpuExecError::Internal(
                "cast only converts between compute dtypes f32, bf16, fp8_e4m3, and fp8_e5m2"
                    .to_owned(),
            ));
        }
    };
    let data = match target {
        DType::F32 => TensorData::F32(floats),
        DType::Bf16 => TensorData::Bf16(floats.into_iter().map(Bf16::from_f32).collect()),
        DType::Fp8E4m3 => TensorData::Fp8E4m3(floats.into_iter().map(Fp8E4m3::from_f32).collect()),
        DType::Fp8E5m2 => TensorData::Fp8E5m2(floats.into_iter().map(Fp8E5m2::from_f32).collect()),
        DType::T1_58
        | DType::U2
        | DType::Fp4
        | DType::I32
        | DType::BitPlane { .. }
        | DType::ProceduralWeight { .. } => {
            return Err(CpuExecError::Internal(
                "cast only converts between compute dtypes f32, bf16, fp8_e4m3, and fp8_e5m2"
                    .to_owned(),
            ));
        }
    };
    Ok(TensorValue {
        shape: input.shape.clone(),
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_unpack_t158(input: &TensorValue, target: DType) -> Result<TensorValue, CpuExecError> {
    let TensorData::T1_58(packed) = &input.data else {
        return Err(CpuExecError::DTypeMismatch {
            expected: DType::T1_58,
            found: input.dtype(),
        });
    };
    let trits = packed.unpack()?;
    let data = match target {
        DType::F32 => TensorData::F32(trits.into_iter().map(f32::from).collect()),
        DType::Bf16 => TensorData::Bf16(
            trits
                .into_iter()
                .map(|t| Bf16::from_f32(f32::from(t)))
                .collect(),
        ),
        DType::Fp8E4m3 => TensorData::Fp8E4m3(
            trits
                .into_iter()
                .map(|t| Fp8E4m3::from_f32(f32::from(t)))
                .collect(),
        ),
        DType::Fp8E5m2 => TensorData::Fp8E5m2(
            trits
                .into_iter()
                .map(|t| Fp8E5m2::from_f32(f32::from(t)))
                .collect(),
        ),
        DType::T1_58
        | DType::U2
        | DType::Fp4
        | DType::I32
        | DType::BitPlane { .. }
        | DType::ProceduralWeight { .. } => {
            return Err(CpuExecError::Internal(
                "unpack_t158 target must be compute float dtype".to_owned(),
            ));
        }
    };
    Ok(TensorValue {
        shape: input.shape.clone(),
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_pack_t158(input: &TensorValue) -> Result<TensorValue, CpuExecError> {
    eval_pack_t158_layout(input, TernaryLayout::Radix3x5)
}

pub fn eval_pack_t158_layout(
    input: &TensorValue,
    layout: TernaryLayout,
) -> Result<TensorValue, CpuExecError> {
    let floats: Vec<f32> = match &input.data {
        TensorData::F32(v) => v.clone(),
        TensorData::Bf16(v) => v.iter().map(|&x| x.to_f32()).collect(),
        TensorData::Fp8E4m3(v) => v.iter().map(|&x| x.to_f32()).collect(),
        TensorData::Fp8E5m2(v) => v.iter().map(|&x| x.to_f32()).collect(),
        TensorData::T1_58(_) | TensorData::U2(_) | TensorData::Fp4(_) | TensorData::I32(_) => {
            return Err(CpuExecError::Internal(
                "pack_t158 expects compute float dtype".to_owned(),
            ));
        }
    };
    let packed = PackedT158::quantize_f32_with_layout(&floats, layout)?;
    Ok(TensorValue {
        shape: input.shape.clone(),
        tier: MemoryTier::Reg,
        data: TensorData::T1_58(packed),
    })
}

pub fn eval_pack_subbyte(input: &TensorValue, target: DType) -> Result<TensorValue, CpuExecError> {
    let floats: Vec<f32> = match &input.data {
        TensorData::F32(v) => v.clone(),
        TensorData::Bf16(v) => v.iter().map(|&x| x.to_f32()).collect(),
        TensorData::Fp8E4m3(v) => v.iter().map(|&x| x.to_f32()).collect(),
        TensorData::Fp8E5m2(v) => v.iter().map(|&x| x.to_f32()).collect(),
        TensorData::T1_58(_) | TensorData::U2(_) | TensorData::Fp4(_) | TensorData::I32(_) => {
            return Err(CpuExecError::Internal(
                "pack_subbyte expects compute float dtype".to_owned(),
            ));
        }
    };
    let data = match target {
        DType::T1_58 => TensorData::T1_58(PackedT158::quantize_f32(&floats)?),
        DType::U2 => TensorData::U2(PackedU2::quantize_f32(&floats)?),
        DType::Fp4 => TensorData::Fp4(PackedFp4::quantize_f32(&floats)?),
        DType::BitPlane { .. } | DType::ProceduralWeight { .. } => TensorData::F32(floats),
        DType::F32 | DType::Bf16 | DType::Fp8E4m3 | DType::Fp8E5m2 | DType::I32 => {
            return Err(CpuExecError::Internal(format!(
                "pack_subbyte target must be sub-byte, found `{target}`"
            )));
        }
    };
    Ok(TensorValue {
        shape: input.shape.clone(),
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_unpack_subbyte(
    input: &TensorValue,
    target: DType,
) -> Result<TensorValue, CpuExecError> {
    let floats: Vec<f32> = match &input.data {
        TensorData::T1_58(p) => p.unpack()?.into_iter().map(f32::from).collect(),
        TensorData::U2(p) => p.unpack().into_iter().map(f32::from).collect(),
        TensorData::Fp4(p) => p.unpack_f32(),
        TensorData::F32(_)
        | TensorData::Bf16(_)
        | TensorData::Fp8E4m3(_)
        | TensorData::Fp8E5m2(_)
        | TensorData::I32(_) => {
            return Err(CpuExecError::Internal(format!(
                "unpack_subbyte requires sub-byte input, found `{}`",
                input.dtype()
            )));
        }
    };
    let data = match target {
        DType::F32 => TensorData::F32(floats),
        DType::Bf16 => TensorData::Bf16(floats.into_iter().map(Bf16::from_f32).collect()),
        DType::Fp8E4m3 => TensorData::Fp8E4m3(floats.into_iter().map(Fp8E4m3::from_f32).collect()),
        DType::Fp8E5m2 => TensorData::Fp8E5m2(floats.into_iter().map(Fp8E5m2::from_f32).collect()),
        DType::T1_58
        | DType::U2
        | DType::Fp4
        | DType::I32
        | DType::BitPlane { .. }
        | DType::ProceduralWeight { .. } => {
            return Err(CpuExecError::Internal(
                "unpack_subbyte target must be compute float dtype".to_owned(),
            ));
        }
    };
    Ok(TensorValue {
        shape: input.shape.clone(),
        tier: MemoryTier::Reg,
        data,
    })
}
