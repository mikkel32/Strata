use strata_ir::{BinaryOp, UnaryOp};
use strata_types::{Bf16, DType, MemoryTier};

use crate::error::CpuExecError;
use crate::ops::{eval_binary, eval_unary};
use crate::value::{JaggedValue, TensorData, TensorValue};

/// Deterministic top-K routing with top-K softmax gating and zero-padding CSR expert packing.
///
/// For each token `t in 0..T`, selects the `K` experts with highest `logits[t, e]`
/// (ties broken deterministically by smaller expert index), computes softmax strictly over
/// the selected `K` logits, and packs the `T * K` routed assignments grouped contiguously
/// by expert `e in 0..E` with CSR `offsets[0..=E]` and zero padding.
pub fn eval_route_topk(logits: &TensorValue, top_k: usize) -> Result<JaggedValue, CpuExecError> {
    if logits.shape.len() != 2 {
        return Err(CpuExecError::Internal(
            "route_topk requires 2D [T, E] logits".to_owned(),
        ));
    }
    let t_count = logits.shape[0];
    let e_count = logits.shape[1];
    if top_k == 0 || top_k > e_count {
        return Err(CpuExecError::Internal(format!(
            "route_topk invalid k={top_k} for E={e_count}"
        )));
    }
    let vals = logits.to_f32_vec()?;

    // Per-expert buckets holding (token_idx, gate_weight)
    let mut buckets: Vec<Vec<(u32, f32)>> = vec![Vec::new(); e_count];

    for t in 0..t_count {
        let row = &vals[t * e_count..(t + 1) * e_count];
        let mut pairs: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top = &pairs[..top_k];

        let max_logit = top
            .iter()
            .map(|&(_, v)| v)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut exps = Vec::with_capacity(top_k);
        let mut denom = 0.0_f32;
        for &(_, v) in top {
            let e = (v - max_logit).exp();
            exps.push(e);
            denom += e;
        }
        for (&(expert_idx, _), &e_val) in top.iter().zip(&exps) {
            let gate = e_val / denom;
            buckets[expert_idx].push((t as u32, gate));
        }
    }

    let total_slots = t_count * top_k;
    let mut offsets = Vec::with_capacity(e_count + 1);
    let mut token_indices = Vec::with_capacity(total_slots);
    let mut expert_indices = Vec::with_capacity(total_slots);
    let mut gates = Vec::with_capacity(total_slots);

    let mut cursor = 0_u32;
    offsets.push(0);
    for (e, bucket) in buckets.into_iter().enumerate() {
        for (tok, gate) in bucket {
            token_indices.push(tok);
            expert_indices.push(e as u32);
            gates.push(gate);
            cursor += 1;
        }
        offsets.push(cursor);
    }

    Ok(JaggedValue {
        dtype: logits.dtype(),
        tier: MemoryTier::Reg,
        num_tokens: t_count,
        num_experts: e_count,
        top_k,
        hidden_dim: None,
        offsets,
        token_indices,
        expert_indices,
        gates,
        data: None,
    })
}

/// Pack dense `[T, D]` token activations into a zero-padding `Jagged<T, [E, *, D], K>` buffer.
///
/// When `weighted == true` (backward of `jagged_scatter_add`), multiplies each gathered row by
/// its routing gate `gates[slot]`.
pub fn eval_jagged_gather(
    src: &TensorValue,
    route: &JaggedValue,
    weighted: bool,
) -> Result<JaggedValue, CpuExecError> {
    if src.shape.len() != 2 || src.shape[0] != route.num_tokens {
        return Err(CpuExecError::ShapeMismatch {
            expected: vec![route.num_tokens, src.shape.get(1).copied().unwrap_or(0)],
            found: src.shape.clone(),
        });
    }
    let d = src.shape[1];
    let total_slots = route.token_indices.len();
    let src_f32 = src.to_f32_vec()?;
    let mut packed = vec![0.0_f32; total_slots * d];

    for (slot, (&tok, &gate)) in route.token_indices.iter().zip(&route.gates).enumerate() {
        let t = tok as usize;
        let w = if weighted { gate } else { 1.0 };
        let src_row = &src_f32[t * d..(t + 1) * d];
        let dst_row = &mut packed[slot * d..(slot + 1) * d];
        for (dst, &val) in dst_row.iter_mut().zip(src_row) {
            *dst = val * w;
        }
    }

    let data = encode_float_data(src.dtype(), packed)?;
    Ok(JaggedValue {
        dtype: src.dtype(),
        tier: MemoryTier::Reg,
        num_tokens: route.num_tokens,
        num_experts: route.num_experts,
        top_k: route.top_k,
        hidden_dim: Some(d),
        offsets: route.offsets.clone(),
        token_indices: route.token_indices.clone(),
        expert_indices: route.expert_indices.clone(),
        gates: route.gates.clone(),
        data: Some(data),
    })
}

/// Zero-padding grouped GEMM: for each expert `e in 0..E`, multiplies the contiguous active slice
/// `lhs[offsets[e]..offsets[e+1], D_in]` by `rhs[e, D_in, D_out]`, skipping empty experts.
pub fn eval_grouped_matmul(
    lhs: &JaggedValue,
    rhs: &TensorValue,
) -> Result<JaggedValue, CpuExecError> {
    let d_in = lhs.hidden_dim.ok_or_else(|| {
        CpuExecError::Internal("grouped_matmul lhs missing hidden_dim".to_owned())
    })?;
    if rhs.shape.len() != 3 || rhs.shape[0] != lhs.num_experts || rhs.shape[1] != d_in {
        return Err(CpuExecError::ShapeMismatch {
            expected: vec![
                lhs.num_experts,
                d_in,
                rhs.shape.get(2).copied().unwrap_or(0),
            ],
            found: rhs.shape.clone(),
        });
    }
    let d_out = rhs.shape[2];
    let lhs_data = lhs
        .data
        .as_ref()
        .ok_or_else(|| CpuExecError::Internal("grouped_matmul lhs missing data".to_owned()))?;
    let a = lhs_data.to_f32_vec()?;
    let b = rhs.to_f32_vec()?;

    let total_slots = lhs.token_indices.len();
    let mut out = vec![0.0_f32; total_slots * d_out];

    for e in 0..lhs.num_experts {
        let start = lhs.offsets[e] as usize;
        let end = lhs.offsets[e + 1] as usize;
        if start == end {
            continue;
        }
        let w_base = e * d_in * d_out;
        for slot in start..end {
            let x_base = slot * d_in;
            let y_base = slot * d_out;
            for j in 0..d_out {
                let mut acc = 0.0_f32;
                for p in 0..d_in {
                    acc += a[x_base + p] * b[w_base + p * d_out + j];
                }
                out[y_base + j] = acc;
            }
        }
    }

    let data = encode_float_data(lhs.dtype, out)?;
    Ok(JaggedValue {
        dtype: lhs.dtype,
        tier: MemoryTier::Reg,
        num_tokens: lhs.num_tokens,
        num_experts: lhs.num_experts,
        top_k: lhs.top_k,
        hidden_dim: Some(d_out),
        offsets: lhs.offsets.clone(),
        token_indices: lhs.token_indices.clone(),
        expert_indices: lhs.expert_indices.clone(),
        gates: lhs.gates.clone(),
        data: Some(data),
    })
}

/// Expert weight gradient `dW[e, D_in, D_out] = sum_{slot in expert e} lhs[slot]^T @ grad_out[slot]`.
pub fn eval_grouped_matmul_grad_w(
    lhs: &JaggedValue,
    grad_out: &JaggedValue,
) -> Result<TensorValue, CpuExecError> {
    let d_in = lhs
        .hidden_dim
        .ok_or_else(|| CpuExecError::Internal("grouped_matmul_grad_w missing d_in".to_owned()))?;
    let d_out = grad_out
        .hidden_dim
        .ok_or_else(|| CpuExecError::Internal("grouped_matmul_grad_w missing d_out".to_owned()))?;
    let a = lhs
        .data
        .as_ref()
        .ok_or_else(|| CpuExecError::Internal("missing lhs data".to_owned()))?
        .to_f32_vec()?;
    let g = grad_out
        .data
        .as_ref()
        .ok_or_else(|| CpuExecError::Internal("missing grad_out data".to_owned()))?
        .to_f32_vec()?;

    let mut dw = vec![0.0_f32; lhs.num_experts * d_in * d_out];
    for e in 0..lhs.num_experts {
        let start = lhs.offsets[e] as usize;
        let end = lhs.offsets[e + 1] as usize;
        let w_base = e * d_in * d_out;
        for slot in start..end {
            let x_base = slot * d_in;
            let g_base = slot * d_out;
            for p in 0..d_in {
                let xv = a[x_base + p];
                for j in 0..d_out {
                    dw[w_base + p * d_out + j] += xv * g[g_base + j];
                }
            }
        }
    }

    Ok(TensorValue {
        shape: vec![lhs.num_experts, d_in, d_out],
        tier: MemoryTier::Reg,
        data: encode_float_data(lhs.dtype, dw)?,
    })
}

/// Scatter-accumulate routed `Jagged<T, [E, *, D], K>` features back to dense `[T, D]`.
///
/// When `weighted == true` (forward MoE combine), weights each routed output by `gates[slot]`.
/// When `weighted == false` (backward of `jagged_gather`), accumulates unweighted gradients.
pub fn eval_jagged_scatter_add(
    src: &JaggedValue,
    route: &JaggedValue,
    weighted: bool,
) -> Result<TensorValue, CpuExecError> {
    let d = src.hidden_dim.ok_or_else(|| {
        CpuExecError::Internal("jagged_scatter_add missing hidden_dim".to_owned())
    })?;
    let s_vals = src
        .data
        .as_ref()
        .ok_or_else(|| CpuExecError::Internal("jagged_scatter_add missing data".to_owned()))?
        .to_f32_vec()?;

    let mut out = vec![0.0_f32; route.num_tokens * d];
    for (slot, (&tok, &gate)) in route.token_indices.iter().zip(&route.gates).enumerate() {
        let t = tok as usize;
        let w = if weighted { gate } else { 1.0 };
        let src_row = &s_vals[slot * d..(slot + 1) * d];
        let dst_row = &mut out[t * d..(t + 1) * d];
        for (dst, &val) in dst_row.iter_mut().zip(src_row) {
            *dst += w * val;
        }
    }

    Ok(TensorValue {
        shape: vec![route.num_tokens, d],
        tier: MemoryTier::Reg,
        data: encode_float_data(src.dtype, out)?,
    })
}

/// Exact top-K softmax Jacobian gradient `dL/dlogits [T, E]` through `jagged_scatter_add`.
pub fn eval_route_topk_grad(
    routed_out: &JaggedValue,
    grad_y: &TensorValue,
    route: &JaggedValue,
) -> Result<TensorValue, CpuExecError> {
    let d = routed_out
        .hidden_dim
        .ok_or_else(|| CpuExecError::Internal("route_topk_grad missing hidden_dim".to_owned()))?;
    let r_vals = routed_out
        .data
        .as_ref()
        .ok_or_else(|| CpuExecError::Internal("route_topk_grad missing data".to_owned()))?
        .to_f32_vec()?;
    let gy_vals = grad_y.to_f32_vec()?;

    let total_slots = route.token_indices.len();
    let mut slot_dg = vec![0.0_f32; total_slots];
    let mut token_weighted_sum = vec![0.0_f32; route.num_tokens];

    for slot in 0..total_slots {
        let t = route.token_indices[slot] as usize;
        let mut dot = 0.0_f32;
        for c in 0..d {
            dot += gy_vals[t * d + c] * r_vals[slot * d + c];
        }
        slot_dg[slot] = dot;
        token_weighted_sum[t] += route.gates[slot] * dot;
    }

    let mut d_logits = vec![0.0_f32; route.num_tokens * route.num_experts];
    for (slot, &dg_val) in slot_dg.iter().enumerate() {
        let t = route.token_indices[slot] as usize;
        let e = route.expert_indices[slot] as usize;
        let g = route.gates[slot];
        d_logits[t * route.num_experts + e] += g * (dg_val - token_weighted_sum[t]);
    }

    Ok(TensorValue {
        shape: vec![route.num_tokens, route.num_experts],
        tier: MemoryTier::Reg,
        data: encode_float_data(grad_y.dtype(), d_logits)?,
    })
}

pub fn eval_jagged_binary(
    kind: BinaryOp,
    lhs: &JaggedValue,
    rhs: &JaggedValue,
) -> Result<JaggedValue, CpuExecError> {
    let d = lhs
        .hidden_dim
        .ok_or_else(|| CpuExecError::Internal("jagged binary missing hidden_dim".to_owned()))?;
    let l_data = lhs
        .data
        .as_ref()
        .ok_or_else(|| CpuExecError::Internal("jagged binary missing lhs data".to_owned()))?;
    let r_data = rhs
        .data
        .as_ref()
        .ok_or_else(|| CpuExecError::Internal("jagged binary missing rhs data".to_owned()))?;
    let flat_shape = vec![lhs.token_indices.len(), d];
    let lt = TensorValue {
        shape: flat_shape.clone(),
        tier: MemoryTier::Reg,
        data: l_data.clone(),
    };
    let rt = TensorValue {
        shape: flat_shape,
        tier: MemoryTier::Reg,
        data: r_data.clone(),
    };
    let res = eval_binary(kind, &lt, &rt)?;
    let mut out = lhs.clone();
    out.data = Some(res.data);
    Ok(out)
}

pub fn eval_jagged_unary(kind: UnaryOp, input: &JaggedValue) -> Result<JaggedValue, CpuExecError> {
    let d = input
        .hidden_dim
        .ok_or_else(|| CpuExecError::Internal("jagged unary missing hidden_dim".to_owned()))?;
    let data = input
        .data
        .as_ref()
        .ok_or_else(|| CpuExecError::Internal("jagged unary missing data".to_owned()))?;
    let t = TensorValue {
        shape: vec![input.token_indices.len(), d],
        tier: MemoryTier::Reg,
        data: data.clone(),
    };
    let res = eval_unary(kind, &t)?;
    let mut out = input.clone();
    out.data = Some(res.data);
    Ok(out)
}

pub fn eval_jagged_fill(like: &JaggedValue, scalar: f64) -> Result<JaggedValue, CpuExecError> {
    let d = like
        .hidden_dim
        .ok_or_else(|| CpuExecError::Internal("jagged_fill missing hidden_dim".to_owned()))?;
    let n = like.token_indices.len() * d;
    let data = encode_float_data(like.dtype, vec![scalar as f32; n])?;
    let mut out = like.clone();
    out.data = Some(data);
    Ok(out)
}

fn encode_float_data(dtype: DType, vals: Vec<f32>) -> Result<TensorData, CpuExecError> {
    match dtype {
        DType::F32 => Ok(TensorData::F32(vals)),
        DType::Bf16 => Ok(TensorData::Bf16(
            vals.into_iter().map(Bf16::from_f32).collect(),
        )),
        DType::Fp8E4m3 => Ok(TensorData::Fp8E4m3(
            vals.into_iter()
                .map(strata_types::Fp8E4m3::from_f32)
                .collect(),
        )),
        DType::Fp8E5m2 => Ok(TensorData::Fp8E5m2(
            vals.into_iter()
                .map(strata_types::Fp8E5m2::from_f32)
                .collect(),
        )),
        DType::T1_58
        | DType::U2
        | DType::Fp4
        | DType::I32
        | DType::BitPlane { .. }
        | DType::ProceduralWeight { .. } => Err(CpuExecError::Internal(format!(
            "expected float dtype for MoE compute, found `{dtype}`"
        ))),
    }
}
