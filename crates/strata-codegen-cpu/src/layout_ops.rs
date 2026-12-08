use strata_types::{Bf16, DType, MemoryTier, PackedFp4, PackedT158, PackedU2, ReduceKind};

use crate::error::CpuExecError;
use crate::value::{TensorData, TensorValue};

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1_usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

fn unflatten(mut linear: usize, shape: &[usize], strides: &[usize]) -> Vec<usize> {
    let mut coords = vec![0_usize; shape.len()];
    for i in 0..shape.len() {
        coords[i] = linear / strides[i];
        linear %= strides[i];
    }
    coords
}

fn flatten(coords: &[usize], strides: &[usize]) -> usize {
    coords.iter().zip(strides).map(|(&c, &s)| c * s).sum()
}

/// Apply an index-remapping transform uniformly across all `TensorData` element types.
fn remap_elements(
    data: &TensorData,
    out_len: usize,
    map_src_idx: impl Fn(usize) -> usize,
) -> Result<TensorData, CpuExecError> {
    match data {
        TensorData::F32(v) => {
            let mut out = Vec::with_capacity(out_len);
            for i in 0..out_len {
                out.push(v[map_src_idx(i)]);
            }
            Ok(TensorData::F32(out))
        }
        TensorData::Bf16(v) => {
            let mut out = Vec::with_capacity(out_len);
            for i in 0..out_len {
                out.push(v[map_src_idx(i)]);
            }
            Ok(TensorData::Bf16(out))
        }
        TensorData::Fp8E4m3(v) => {
            let mut out = Vec::with_capacity(out_len);
            for i in 0..out_len {
                out.push(v[map_src_idx(i)]);
            }
            Ok(TensorData::Fp8E4m3(out))
        }
        TensorData::Fp8E5m2(v) => {
            let mut out = Vec::with_capacity(out_len);
            for i in 0..out_len {
                out.push(v[map_src_idx(i)]);
            }
            Ok(TensorData::Fp8E5m2(out))
        }
        TensorData::T1_58(p) => {
            let trits = p.unpack()?;
            let mut out = Vec::with_capacity(out_len);
            for i in 0..out_len {
                out.push(trits[map_src_idx(i)]);
            }
            Ok(TensorData::T1_58(PackedT158::pack_with_layout(
                &out,
                p.layout(),
            )?))
        }
        TensorData::U2(p) => {
            let vals = p.unpack();
            let mut out = Vec::with_capacity(out_len);
            for i in 0..out_len {
                out.push(vals[map_src_idx(i)]);
            }
            Ok(TensorData::U2(PackedU2::pack(&out)?))
        }
        TensorData::Fp4(p) => {
            let vals = p.unpack_f32();
            let mut out = Vec::with_capacity(out_len);
            for i in 0..out_len {
                out.push(vals[map_src_idx(i)]);
            }
            Ok(TensorData::Fp4(PackedFp4::quantize_f32(&out)?))
        }
        TensorData::I32(v) => {
            let mut out = Vec::with_capacity(out_len);
            for i in 0..out_len {
                out.push(v[map_src_idx(i)]);
            }
            Ok(TensorData::I32(out))
        }
    }
}

pub fn eval_reduce(
    kind: ReduceKind,
    input: &TensorValue,
    axis: usize,
) -> Result<TensorValue, CpuExecError> {
    if axis >= input.shape.len() {
        return Err(CpuExecError::Internal(format!(
            "reduce axis {axis} out of bounds for {:?}",
            input.shape
        )));
    }
    let mut out_shape = input.shape.clone();
    let axis_len = input.shape[axis];
    out_shape[axis] = 1;

    let in_strides = row_major_strides(&input.shape);
    let out_strides = row_major_strides(&out_shape);
    let out_len: usize = out_shape.iter().product();

    let vals_f32: Vec<f32> = match &input.data {
        TensorData::F32(v) => v.clone(),
        TensorData::Bf16(v) => v.iter().map(|b| b.to_f32()).collect(),
        TensorData::Fp8E4m3(v) => v.iter().map(|b| b.to_f32()).collect(),
        TensorData::Fp8E5m2(v) => v.iter().map(|b| b.to_f32()).collect(),
        TensorData::T1_58(_) | TensorData::U2(_) | TensorData::Fp4(_) | TensorData::I32(_) => {
            return Err(CpuExecError::Internal(
                "reduce requires floating-point tensor".to_owned(),
            ));
        }
    };

    let mut acc_out = vec![0.0_f32; out_len];
    for (out_idx, slot) in acc_out.iter_mut().enumerate() {
        let mut coords = unflatten(out_idx, &out_shape, &out_strides);
        match kind {
            ReduceKind::Sum => {
                let mut s = 0.0_f32;
                for k in 0..axis_len {
                    coords[axis] = k;
                    s += vals_f32[flatten(&coords, &in_strides)];
                }
                *slot = s;
            }
            ReduceKind::Mean => {
                let mut s = 0.0_f32;
                for k in 0..axis_len {
                    coords[axis] = k;
                    s += vals_f32[flatten(&coords, &in_strides)];
                }
                *slot = s / (axis_len as f32);
            }
            ReduceKind::Max => {
                let mut best = f32::NEG_INFINITY;
                for k in 0..axis_len {
                    coords[axis] = k;
                    let v = vals_f32[flatten(&coords, &in_strides)];
                    if v > best {
                        best = v;
                    }
                }
                *slot = best;
            }
        }
    }

    let data = match input.dtype() {
        DType::F32 => TensorData::F32(acc_out),
        DType::Bf16 => TensorData::Bf16(acc_out.into_iter().map(Bf16::from_f32).collect()),
        DType::Fp8E4m3 => TensorData::Fp8E4m3(
            acc_out
                .into_iter()
                .map(strata_types::Fp8E4m3::from_f32)
                .collect(),
        ),
        DType::Fp8E5m2 => TensorData::Fp8E5m2(
            acc_out
                .into_iter()
                .map(strata_types::Fp8E5m2::from_f32)
                .collect(),
        ),
        DType::T1_58
        | DType::U2
        | DType::Fp4
        | DType::I32
        | DType::BitPlane { .. }
        | DType::ProceduralWeight { .. } => {
            return Err(CpuExecError::Internal(
                "reduce requires floating-point tensor".to_owned(),
            ));
        }
    };

    Ok(TensorValue {
        shape: out_shape,
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_broadcast(
    input: &TensorValue,
    target_shape: Vec<usize>,
) -> Result<TensorValue, CpuExecError> {
    if input.shape.len() != target_shape.len() {
        return Err(CpuExecError::ShapeMismatch {
            expected: target_shape,
            found: input.shape.clone(),
        });
    }
    let in_strides = row_major_strides(&input.shape);
    let out_strides = row_major_strides(&target_shape);
    let out_len: usize = target_shape.iter().product();

    let data = remap_elements(&input.data, out_len, |out_idx| {
        let mut coords = unflatten(out_idx, &target_shape, &out_strides);
        for (coord, &dim) in coords.iter_mut().zip(&input.shape) {
            if dim == 1 {
                *coord = 0;
            }
        }
        flatten(&coords, &in_strides)
    })?;

    Ok(TensorValue {
        shape: target_shape,
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_reshape(
    input: &TensorValue,
    target_shape: Vec<usize>,
) -> Result<TensorValue, CpuExecError> {
    let target_len: usize = target_shape.iter().product();
    if target_len != input.num_elements() {
        return Err(CpuExecError::ShapeMismatch {
            expected: target_shape,
            found: input.shape.clone(),
        });
    }
    Ok(TensorValue {
        shape: target_shape,
        tier: MemoryTier::Reg,
        data: input.data.clone(),
    })
}

pub fn eval_transpose(
    input: &TensorValue,
    dim0: usize,
    dim1: usize,
) -> Result<TensorValue, CpuExecError> {
    if dim0 >= input.shape.len() || dim1 >= input.shape.len() || dim0 == dim1 {
        return Err(CpuExecError::Internal(format!(
            "invalid transpose axes ({dim0}, {dim1}) for {:?}",
            input.shape
        )));
    }
    let mut out_shape = input.shape.clone();
    out_shape.swap(dim0, dim1);
    let in_strides = row_major_strides(&input.shape);
    let out_strides = row_major_strides(&out_shape);
    let out_len: usize = out_shape.iter().product();

    let data = remap_elements(&input.data, out_len, |out_idx| {
        let mut coords = unflatten(out_idx, &out_shape, &out_strides);
        coords.swap(dim0, dim1);
        flatten(&coords, &in_strides)
    })?;

    Ok(TensorValue {
        shape: out_shape,
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_slice(
    input: &TensorValue,
    axis: usize,
    start: usize,
    len: usize,
) -> Result<TensorValue, CpuExecError> {
    if axis >= input.shape.len() || start.saturating_add(len) > input.shape[axis] {
        return Err(CpuExecError::Internal(format!(
            "slice [{start}..{}) out of bounds on axis {axis} of {:?}",
            start + len,
            input.shape
        )));
    }
    let mut out_shape = input.shape.clone();
    out_shape[axis] = len;
    let in_strides = row_major_strides(&input.shape);
    let out_strides = row_major_strides(&out_shape);
    let out_len: usize = out_shape.iter().product();

    let data = remap_elements(&input.data, out_len, |out_idx| {
        let mut coords = unflatten(out_idx, &out_shape, &out_strides);
        coords[axis] += start;
        flatten(&coords, &in_strides)
    })?;

    Ok(TensorValue {
        shape: out_shape,
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_concat(
    lhs: &TensorValue,
    rhs: &TensorValue,
    axis: usize,
) -> Result<TensorValue, CpuExecError> {
    if lhs.shape.len() != rhs.shape.len() || axis >= lhs.shape.len() {
        return Err(CpuExecError::ShapeMismatch {
            expected: lhs.shape.clone(),
            found: rhs.shape.clone(),
        });
    }
    let split = lhs.shape[axis];
    let mut out_shape = lhs.shape.clone();
    out_shape[axis] += rhs.shape[axis];
    let lhs_strides = row_major_strides(&lhs.shape);
    let rhs_strides = row_major_strides(&rhs.shape);
    let out_strides = row_major_strides(&out_shape);
    let out_len: usize = out_shape.iter().product();

    let data = match (&lhs.data, &rhs.data) {
        (TensorData::F32(a), TensorData::F32(b)) => {
            let mut out = Vec::with_capacity(out_len);
            for out_idx in 0..out_len {
                let mut coords = unflatten(out_idx, &out_shape, &out_strides);
                if coords[axis] < split {
                    out.push(a[flatten(&coords, &lhs_strides)]);
                } else {
                    coords[axis] -= split;
                    out.push(b[flatten(&coords, &rhs_strides)]);
                }
            }
            TensorData::F32(out)
        }
        (TensorData::Bf16(a), TensorData::Bf16(b)) => {
            let mut out = Vec::with_capacity(out_len);
            for out_idx in 0..out_len {
                let mut coords = unflatten(out_idx, &out_shape, &out_strides);
                if coords[axis] < split {
                    out.push(a[flatten(&coords, &lhs_strides)]);
                } else {
                    coords[axis] -= split;
                    out.push(b[flatten(&coords, &rhs_strides)]);
                }
            }
            TensorData::Bf16(out)
        }
        (TensorData::Fp8E4m3(a), TensorData::Fp8E4m3(b)) => {
            let mut out = Vec::with_capacity(out_len);
            for out_idx in 0..out_len {
                let mut coords = unflatten(out_idx, &out_shape, &out_strides);
                if coords[axis] < split {
                    out.push(a[flatten(&coords, &lhs_strides)]);
                } else {
                    coords[axis] -= split;
                    out.push(b[flatten(&coords, &rhs_strides)]);
                }
            }
            TensorData::Fp8E4m3(out)
        }
        (TensorData::Fp8E5m2(a), TensorData::Fp8E5m2(b)) => {
            let mut out = Vec::with_capacity(out_len);
            for out_idx in 0..out_len {
                let mut coords = unflatten(out_idx, &out_shape, &out_strides);
                if coords[axis] < split {
                    out.push(a[flatten(&coords, &lhs_strides)]);
                } else {
                    coords[axis] -= split;
                    out.push(b[flatten(&coords, &rhs_strides)]);
                }
            }
            TensorData::Fp8E5m2(out)
        }
        (TensorData::T1_58(pa), TensorData::T1_58(pb)) => {
            let a = pa.unpack()?;
            let b = pb.unpack()?;
            let mut out = Vec::with_capacity(out_len);
            for out_idx in 0..out_len {
                let mut coords = unflatten(out_idx, &out_shape, &out_strides);
                if coords[axis] < split {
                    out.push(a[flatten(&coords, &lhs_strides)]);
                } else {
                    coords[axis] -= split;
                    out.push(b[flatten(&coords, &rhs_strides)]);
                }
            }
            TensorData::T1_58(PackedT158::pack_with_layout(&out, pa.layout())?)
        }
        (TensorData::U2(pa), TensorData::U2(pb)) => {
            let a = pa.unpack();
            let b = pb.unpack();
            let mut out = Vec::with_capacity(out_len);
            for out_idx in 0..out_len {
                let mut coords = unflatten(out_idx, &out_shape, &out_strides);
                if coords[axis] < split {
                    out.push(a[flatten(&coords, &lhs_strides)]);
                } else {
                    coords[axis] -= split;
                    out.push(b[flatten(&coords, &rhs_strides)]);
                }
            }
            TensorData::U2(PackedU2::pack(&out)?)
        }
        (TensorData::Fp4(pa), TensorData::Fp4(pb)) => {
            let a = pa.unpack_f32();
            let b = pb.unpack_f32();
            let mut out = Vec::with_capacity(out_len);
            for out_idx in 0..out_len {
                let mut coords = unflatten(out_idx, &out_shape, &out_strides);
                if coords[axis] < split {
                    out.push(a[flatten(&coords, &lhs_strides)]);
                } else {
                    coords[axis] -= split;
                    out.push(b[flatten(&coords, &rhs_strides)]);
                }
            }
            TensorData::Fp4(PackedFp4::quantize_f32(&out)?)
        }
        (TensorData::I32(a), TensorData::I32(b)) => {
            let mut out = Vec::with_capacity(out_len);
            for out_idx in 0..out_len {
                let mut coords = unflatten(out_idx, &out_shape, &out_strides);
                if coords[axis] < split {
                    out.push(a[flatten(&coords, &lhs_strides)]);
                } else {
                    coords[axis] -= split;
                    out.push(b[flatten(&coords, &rhs_strides)]);
                }
            }
            TensorData::I32(out)
        }
        (
            TensorData::F32(_),
            TensorData::Bf16(_)
            | TensorData::Fp8E4m3(_)
            | TensorData::Fp8E5m2(_)
            | TensorData::T1_58(_)
            | TensorData::U2(_)
            | TensorData::Fp4(_)
            | TensorData::I32(_),
        )
        | (
            TensorData::Bf16(_),
            TensorData::F32(_)
            | TensorData::Fp8E4m3(_)
            | TensorData::Fp8E5m2(_)
            | TensorData::T1_58(_)
            | TensorData::U2(_)
            | TensorData::Fp4(_)
            | TensorData::I32(_),
        )
        | (
            TensorData::Fp8E4m3(_),
            TensorData::F32(_)
            | TensorData::Bf16(_)
            | TensorData::Fp8E5m2(_)
            | TensorData::T1_58(_)
            | TensorData::U2(_)
            | TensorData::Fp4(_)
            | TensorData::I32(_),
        )
        | (
            TensorData::Fp8E5m2(_),
            TensorData::F32(_)
            | TensorData::Bf16(_)
            | TensorData::Fp8E4m3(_)
            | TensorData::T1_58(_)
            | TensorData::U2(_)
            | TensorData::Fp4(_)
            | TensorData::I32(_),
        )
        | (
            TensorData::T1_58(_),
            TensorData::F32(_)
            | TensorData::Bf16(_)
            | TensorData::Fp8E4m3(_)
            | TensorData::Fp8E5m2(_)
            | TensorData::U2(_)
            | TensorData::Fp4(_)
            | TensorData::I32(_),
        )
        | (
            TensorData::U2(_),
            TensorData::F32(_)
            | TensorData::Bf16(_)
            | TensorData::Fp8E4m3(_)
            | TensorData::Fp8E5m2(_)
            | TensorData::T1_58(_)
            | TensorData::Fp4(_)
            | TensorData::I32(_),
        )
        | (
            TensorData::Fp4(_),
            TensorData::F32(_)
            | TensorData::Bf16(_)
            | TensorData::Fp8E4m3(_)
            | TensorData::Fp8E5m2(_)
            | TensorData::T1_58(_)
            | TensorData::U2(_)
            | TensorData::I32(_),
        )
        | (
            TensorData::I32(_),
            TensorData::F32(_)
            | TensorData::Bf16(_)
            | TensorData::Fp8E4m3(_)
            | TensorData::Fp8E5m2(_)
            | TensorData::T1_58(_)
            | TensorData::U2(_)
            | TensorData::Fp4(_),
        ) => {
            return Err(CpuExecError::DTypeMismatch {
                expected: lhs.dtype(),
                found: rhs.dtype(),
            });
        }
    };

    Ok(TensorValue {
        shape: out_shape,
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_gather(
    src: &TensorValue,
    indices: &TensorValue,
    axis: usize,
) -> Result<TensorValue, CpuExecError> {
    let TensorData::I32(idx_vals) = &indices.data else {
        return Err(CpuExecError::DTypeMismatch {
            expected: DType::I32,
            found: indices.dtype(),
        });
    };
    let limit = src.shape[axis];
    let mut validated = Vec::with_capacity(idx_vals.len());
    for &raw in idx_vals {
        let Ok(u) = usize::try_from(raw) else {
            return Err(CpuExecError::Internal(format!(
                "negative gather index {raw}"
            )));
        };
        if u >= limit {
            return Err(CpuExecError::Internal(format!(
                "gather index {u} out of bounds for axis {axis} length {limit}"
            )));
        }
        validated.push(u);
    }

    let mut out_shape = src.shape.clone();
    out_shape[axis] = validated.len();
    let in_strides = row_major_strides(&src.shape);
    let out_strides = row_major_strides(&out_shape);
    let out_len: usize = out_shape.iter().product();

    let data = remap_elements(&src.data, out_len, |out_idx| {
        let mut coords = unflatten(out_idx, &out_shape, &out_strides);
        coords[axis] = validated[coords[axis]];
        flatten(&coords, &in_strides)
    })?;

    Ok(TensorValue {
        shape: out_shape,
        tier: MemoryTier::Reg,
        data,
    })
}

pub fn eval_scatter_add(
    dst: &TensorValue,
    indices: &TensorValue,
    src: &TensorValue,
    axis: usize,
) -> Result<TensorValue, CpuExecError> {
    let TensorData::I32(idx_vals) = &indices.data else {
        return Err(CpuExecError::DTypeMismatch {
            expected: DType::I32,
            found: indices.dtype(),
        });
    };
    let limit = dst.shape[axis];
    let mut validated = Vec::with_capacity(idx_vals.len());
    for &raw in idx_vals {
        let Ok(u) = usize::try_from(raw) else {
            return Err(CpuExecError::Internal(format!(
                "negative scatter_add index {raw}"
            )));
        };
        if u >= limit {
            return Err(CpuExecError::Internal(format!(
                "scatter_add index {u} out of bounds for axis {axis} length {limit}"
            )));
        }
        validated.push(u);
    }

    let dst_strides = row_major_strides(&dst.shape);
    let src_strides = row_major_strides(&src.shape);
    let src_len: usize = src.shape.iter().product();

    let data = match (&dst.data, &src.data) {
        (TensorData::F32(d), TensorData::F32(s)) => {
            let mut out = d.clone();
            for (src_idx, &val) in s.iter().enumerate().take(src_len) {
                let mut coords = unflatten(src_idx, &src.shape, &src_strides);
                coords[axis] = validated[coords[axis]];
                out[flatten(&coords, &dst_strides)] += val;
            }
            TensorData::F32(out)
        }
        (TensorData::Bf16(d), TensorData::Bf16(s)) => {
            let mut acc: Vec<f32> = d.iter().map(|b| b.to_f32()).collect();
            for (src_idx, &val) in s.iter().enumerate().take(src_len) {
                let mut coords = unflatten(src_idx, &src.shape, &src_strides);
                coords[axis] = validated[coords[axis]];
                acc[flatten(&coords, &dst_strides)] += val.to_f32();
            }
            TensorData::Bf16(acc.into_iter().map(Bf16::from_f32).collect())
        }
        (TensorData::Fp8E4m3(d), TensorData::Fp8E4m3(s)) => {
            let mut acc: Vec<f32> = d.iter().map(|b| b.to_f32()).collect();
            for (src_idx, &val) in s.iter().enumerate().take(src_len) {
                let mut coords = unflatten(src_idx, &src.shape, &src_strides);
                coords[axis] = validated[coords[axis]];
                acc[flatten(&coords, &dst_strides)] += val.to_f32();
            }
            TensorData::Fp8E4m3(
                acc.into_iter()
                    .map(strata_types::Fp8E4m3::from_f32)
                    .collect(),
            )
        }
        (TensorData::Fp8E5m2(d), TensorData::Fp8E5m2(s)) => {
            let mut acc: Vec<f32> = d.iter().map(|b| b.to_f32()).collect();
            for (src_idx, &val) in s.iter().enumerate().take(src_len) {
                let mut coords = unflatten(src_idx, &src.shape, &src_strides);
                coords[axis] = validated[coords[axis]];
                acc[flatten(&coords, &dst_strides)] += val.to_f32();
            }
            TensorData::Fp8E5m2(
                acc.into_iter()
                    .map(strata_types::Fp8E5m2::from_f32)
                    .collect(),
            )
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
        )
        | (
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
                expected: dst.dtype(),
                found: src.dtype(),
            });
        }
    };

    Ok(TensorValue {
        shape: dst.shape.clone(),
        tier: MemoryTier::Reg,
        data,
    })
}
