use strata_ir::{BinaryOp, UnaryOp};
use strata_types::{Bf16, DType, MemoryTier, PackT158Error, PackedT158};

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
    };
    Ok(TensorValue { shape, tier, data })
}

/// Deterministic row-major 2D matrix multiplication with `f32` accumulation
/// (matching NVIDIA Tensor Core BF16-in / FP32-accumulate semantics).
pub fn eval_matmul(lhs: &TensorValue, rhs: &TensorValue) -> Result<TensorValue, CpuExecError> {
    if lhs.shape.len() != 2 || rhs.shape.len() != 2 {
        return Err(CpuExecError::Internal(format!(
            "matmul requires rank-2 tensors, got {:?} and {:?}",
            lhs.shape, rhs.shape
        )));
    }
    let m = lhs.shape[0];
    let k = lhs.shape[1];
    let k_rhs = rhs.shape[0];
    let n = rhs.shape[1];
    if k != k_rhs {
        return Err(CpuExecError::ShapeMismatch {
            expected: vec![k, n],
            found: rhs.shape.clone(),
        });
    }

    let data = match (&lhs.data, &rhs.data) {
        (TensorData::F32(a), TensorData::F32(b)) => {
            let mut out = vec![0.0_f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0_f32;
                    for p in 0..k {
                        acc += a[i * k + p] * b[p * n + j];
                    }
                    out[i * n + j] = acc;
                }
            }
            TensorData::F32(out)
        }
        (TensorData::Bf16(a), TensorData::Bf16(b)) => {
            let mut out = vec![Bf16::ZERO; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0_f32;
                    for p in 0..k {
                        acc += a[i * k + p].to_f32() * b[p * n + j].to_f32();
                    }
                    out[i * n + j] = Bf16::from_f32(acc);
                }
            }
            TensorData::Bf16(out)
        }
        (TensorData::T1_58(_), TensorData::F32(_) | TensorData::Bf16(_) | TensorData::T1_58(_))
        | (TensorData::F32(_) | TensorData::Bf16(_), TensorData::T1_58(_)) => {
            return Err(CpuExecError::Internal(
                "t1.58 cannot execute matmul directly; unpack first".to_owned(),
            ));
        }
        (TensorData::F32(_), TensorData::Bf16(_)) | (TensorData::Bf16(_), TensorData::F32(_)) => {
            return Err(CpuExecError::DTypeMismatch {
                expected: lhs.dtype(),
                found: rhs.dtype(),
            });
        }
    };

    Ok(TensorValue {
        shape: vec![m, n],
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
        (TensorData::T1_58(_), TensorData::F32(_) | TensorData::Bf16(_) | TensorData::T1_58(_))
        | (TensorData::F32(_) | TensorData::Bf16(_), TensorData::T1_58(_)) => {
            return Err(CpuExecError::Internal(
                "t1.58 cannot execute elementwise arithmetic directly".to_owned(),
            ));
        }
        (TensorData::F32(_), TensorData::Bf16(_)) | (TensorData::Bf16(_), TensorData::F32(_)) => {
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
        }
    };

    let data = match &input.data {
        TensorData::F32(v) => TensorData::F32(v.iter().map(|&x| apply(x)).collect()),
        TensorData::Bf16(v) => TensorData::Bf16(
            v.iter()
                .map(|&x| Bf16::from_f32(apply(x.to_f32())))
                .collect(),
        ),
        TensorData::T1_58(_) => {
            return Err(CpuExecError::Internal(
                "t1.58 cannot execute unary activation directly".to_owned(),
            ));
        }
    };

    Ok(TensorValue {
        shape: input.shape.clone(),
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_transpose(input: &TensorValue) -> Result<TensorValue, CpuExecError> {
    if input.shape.len() != 2 {
        return Err(CpuExecError::Internal(format!(
            "transpose requires rank-2 tensor, got {:?}",
            input.shape
        )));
    }
    let rows = input.shape[0];
    let cols = input.shape[1];
    let data = match &input.data {
        TensorData::F32(v) => {
            let mut out = vec![0.0_f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    out[c * rows + r] = v[r * cols + c];
                }
            }
            TensorData::F32(out)
        }
        TensorData::Bf16(v) => {
            let mut out = vec![Bf16::ZERO; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    out[c * rows + r] = v[r * cols + c];
                }
            }
            TensorData::Bf16(out)
        }
        TensorData::T1_58(packed) => {
            let trits = packed.unpack()?;
            let mut out = vec![0_i8; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    out[c * rows + r] = trits[r * cols + c];
                }
            }
            TensorData::T1_58(PackedT158::pack(&out)?)
        }
    };

    Ok(TensorValue {
        shape: vec![cols, rows],
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_cast(input: &TensorValue, target: DType) -> Result<TensorValue, CpuExecError> {
    let data = match (&input.data, target) {
        (TensorData::F32(v), DType::F32) => TensorData::F32(v.clone()),
        (TensorData::F32(v), DType::Bf16) => {
            TensorData::Bf16(v.iter().map(|&x| Bf16::from_f32(x)).collect())
        }
        (TensorData::Bf16(v), DType::F32) => {
            TensorData::F32(v.iter().map(|&x| x.to_f32()).collect())
        }
        (TensorData::Bf16(v), DType::Bf16) => TensorData::Bf16(v.clone()),
        (TensorData::T1_58(_), DType::F32 | DType::Bf16 | DType::T1_58)
        | (TensorData::F32(_) | TensorData::Bf16(_), DType::T1_58) => {
            return Err(CpuExecError::Internal(
                "cast only converts between compute dtypes f32 and bf16".to_owned(),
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
        DType::T1_58 => {
            return Err(CpuExecError::Internal(
                "unpack_t158 target cannot be t1.58".to_owned(),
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
    let floats: Vec<f32> = match &input.data {
        TensorData::F32(v) => v.clone(),
        TensorData::Bf16(v) => v.iter().map(|&x| x.to_f32()).collect(),
        TensorData::T1_58(_) => {
            return Err(CpuExecError::Internal(
                "pack_t158 expects compute dtype f32 or bf16".to_owned(),
            ));
        }
    };
    let packed = PackedT158::quantize_f32(&floats)?;
    Ok(TensorValue {
        shape: input.shape.clone(),
        tier: MemoryTier::Reg,
        data: TensorData::T1_58(packed),
    })
}
