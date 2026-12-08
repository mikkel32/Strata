use std::collections::BTreeMap;

use strata_ir::{EpilogueOp, TileKernel, TileModule, TileOp, UnaryOp, verify_tile_module};
use strata_types::{Bf16, DType, DimExpr, DimVarId, MemoryTier};

use crate::error::CpuExecError;
use crate::value::{TensorData, TensorValue};

/// Verify `tile_mod` and execute the named `TileKernel` on CPU by explicitly running its
/// tiled `(m_tile, n_tile, k_tile)` loop nest, SRAM staging, register sub-byte unpacking,
/// tile MMA accumulation, and fused epilogue — acting as the golden parity oracle for `TileIR`.
pub fn run_tile_kernel(
    tile_mod: &TileModule,
    name: &str,
    args: &[TensorValue],
) -> Result<TensorValue, CpuExecError> {
    verify_tile_module(tile_mod, None).map_err(|errs| {
        CpuExecError::Internal(
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;

    let kernel = tile_mod
        .kernels
        .iter()
        .find(|k| k.name == name)
        .ok_or_else(|| CpuExecError::FunctionNotFound(name.to_owned()))?;

    if args.len() != kernel.params.len() {
        return Err(CpuExecError::ArityMismatch {
            function: name.to_owned(),
            expected: kernel.params.len(),
            found: args.len(),
        });
    }

    let mut dim_env: BTreeMap<DimVarId, DimExpr> = BTreeMap::new();
    for (param, arg) in kernel.params.iter().zip(args) {
        if arg.dtype() != param.dtype {
            return Err(CpuExecError::DTypeMismatch {
                expected: param.dtype,
                found: arg.dtype(),
            });
        }
        if arg.tier != MemoryTier::Hbm {
            return Err(CpuExecError::TierMismatch {
                expected: MemoryTier::Hbm,
                found: arg.tier,
            });
        }
        for (pat, &act) in param.shape.dims().iter().zip(&arg.shape) {
            let _ = DimExpr::unify(pat, &DimExpr::constant(act as u64), &mut dim_env);
        }
    }

    let m = resolve_dim(kernel, &kernel.dim_m, &dim_env)?;
    let k_dim = resolve_dim(kernel, &kernel.dim_k, &dim_env)?;
    let n = resolve_dim(kernel, &kernel.dim_n, &dim_env)?;

    let tm = kernel.schedule.tile_m as usize;
    let tn = kernel.schedule.tile_n as usize;
    let tk = kernel.schedule.tile_k as usize;

    // Identify A and B HBM parameter indices from the kernel's AsyncCopyHbmToSram ops.
    let copy_params: Vec<usize> = kernel
        .k_loop_ops
        .iter()
        .filter_map(|op| match op {
            TileOp::AsyncCopyHbmToSram { param_index, .. } => Some(*param_index),
            _ => None,
        })
        .collect();
    if copy_params.len() < 2 {
        return Err(CpuExecError::Internal(
            "TileKernel must copy at least A and B tiles in k_loop_ops".to_owned(),
        ));
    }
    let a_vals = args[copy_params[0]].to_f32_vec()?;
    let b_vals = args[copy_params[1]].to_f32_vec()?;

    let mut out_f32 = vec![0.0_f32; m * n];

    // Execute explicit tiled CTA grid (m0, n0) x K-tile loop (k0) matching TileIR schedule.
    let mut m0 = 0;
    while m0 < m {
        let m_len = (m - m0).min(tm);
        let mut n0 = 0;
        while n0 < n {
            let n_len = (n - n0).min(tn);
            let mut acc_tile = vec![0.0_f32; m_len * n_len];

            let mut k0 = 0;
            while k0 < k_dim {
                let k_len = (k_dim - k0).min(tk);

                // Stage A[m0..m0+m_len, k0..k0+k_len] and B[k0..k0+k_len, n0..n0+n_len] into tile buffers.
                let mut a_tile = vec![0.0_f32; m_len * k_len];
                for i in 0..m_len {
                    for p in 0..k_len {
                        a_tile[i * k_len + p] = a_vals[(m0 + i) * k_dim + (k0 + p)];
                    }
                }
                let mut b_tile = vec![0.0_f32; k_len * n_len];
                for p in 0..k_len {
                    for j in 0..n_len {
                        b_tile[p * n_len + j] = b_vals[(k0 + p) * n + (n0 + j)];
                    }
                }

                // Tile MMA accumulation in FP32 registers.
                for i in 0..m_len {
                    for j in 0..n_len {
                        let mut sum = acc_tile[i * n_len + j];
                        for p in 0..k_len {
                            sum += a_tile[i * k_len + p] * b_tile[p * n_len + j];
                        }
                        acc_tile[i * n_len + j] = sum;
                    }
                }

                k0 += tk;
            }

            // Round MMA result to compute dtype if bf16 before epilogue ops (matching TensorIR semantics).
            let mma_dtype = kernel
                .reg_tiles
                .iter()
                .find(|r| r.name == "acc")
                .map_or(kernel.out_dtype, |r| r.dtype);
            if mma_dtype == DType::Bf16 {
                for v in &mut acc_tile {
                    *v = Bf16::from_f32(*v).to_f32();
                }
            }

            // Execute fused epilogue directly in register tile without HBM round-trips.
            let mut cur_dtype = mma_dtype;
            for op in &kernel.epilogue_ops {
                if let TileOp::FusedEpilogue { op: ep, .. } = op {
                    match ep {
                        EpilogueOp::AddBiasParam { param_index } => {
                            let bias = args[*param_index].to_f32_vec()?;
                            for i in 0..m_len {
                                for j in 0..n_len {
                                    let b_val = bias[(m0 + i) * n + (n0 + j)];
                                    let sum = acc_tile[i * n_len + j] + b_val;
                                    acc_tile[i * n_len + j] = round_for_dtype(sum, cur_dtype);
                                }
                            }
                        }
                        EpilogueOp::AddScalar { scalar } => {
                            for v in &mut acc_tile {
                                *v = round_for_dtype(*v + (*scalar as f32), cur_dtype);
                            }
                        }
                        EpilogueOp::MulScalar { scalar } => {
                            for v in &mut acc_tile {
                                *v = round_for_dtype(*v * (*scalar as f32), cur_dtype);
                            }
                        }
                        EpilogueOp::Unary(u) => {
                            for v in &mut acc_tile {
                                *v = round_for_dtype(apply_unary(*u, *v), cur_dtype);
                            }
                        }
                        EpilogueOp::Cast(target) => {
                            cur_dtype = *target;
                            for v in &mut acc_tile {
                                *v = round_for_dtype(*v, cur_dtype);
                            }
                        }
                    }
                }
            }

            // Store tile from SRAM to HBM output.
            for i in 0..m_len {
                for j in 0..n_len {
                    out_f32[(m0 + i) * n + (n0 + j)] = acc_tile[i * n_len + j];
                }
            }

            n0 += tn;
        }
        m0 += tm;
    }

    let data = match kernel.out_dtype {
        DType::F32 => TensorData::F32(out_f32),
        DType::Bf16 => TensorData::Bf16(out_f32.into_iter().map(Bf16::from_f32).collect()),
        DType::Fp8E4m3 => TensorData::Fp8E4m3(
            out_f32
                .into_iter()
                .map(strata_types::Fp8E4m3::from_f32)
                .collect(),
        ),
        DType::Fp8E5m2 => TensorData::Fp8E5m2(
            out_f32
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
            return Err(CpuExecError::Internal(format!(
                "unsupported TileIR output dtype `{}`",
                kernel.out_dtype
            )));
        }
    };

    Ok(TensorValue {
        shape: vec![m, n],
        tier: MemoryTier::Hbm,
        data,
    })
}

fn round_for_dtype(v: f32, dtype: DType) -> f32 {
    match dtype {
        DType::Bf16 => Bf16::from_f32(v).to_f32(),
        DType::Fp8E4m3 => strata_types::Fp8E4m3::from_f32(v).to_f32(),
        DType::Fp8E5m2 => strata_types::Fp8E5m2::from_f32(v).to_f32(),
        DType::F32
        | DType::T1_58
        | DType::U2
        | DType::Fp4
        | DType::I32
        | DType::BitPlane { .. }
        | DType::ProceduralWeight { .. } => v,
    }
}

fn apply_unary(kind: UnaryOp, x: f32) -> f32 {
    match kind {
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
}

fn resolve_dim(
    kernel: &TileKernel,
    dim: &DimExpr,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
) -> Result<usize, CpuExecError> {
    let val = dim
        .substitute(dim_env)
        .and_then(|d| d.as_const())
        .ok_or_else(|| {
            CpuExecError::NonConcreteShape(format!(
                "non-concrete dim `{}` in tile kernel `@{}`",
                dim.format_with(&kernel.dim_params),
                kernel.name
            ))
        })?;
    usize::try_from(val).map_err(|_| CpuExecError::Internal("tile dim overflow".to_owned()))
}
