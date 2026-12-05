use std::collections::{BTreeMap, HashMap};
use std::fmt;

use strata_ir::{
    BinaryOp, BlockId, EpilogueOp, Function, Module, Op, RegTile, SramRingBuffer, TileBufId,
    TileKernel, TileModule, TileOp, TileParam, TileRegId, TileSchedule, ValueId, ValueOrigin,
    verify, verify_tile_module,
};
use strata_roofline::{GemmProblem, GpuTarget, ScheduleEval, evaluate_tile_schedule};
use strata_types::{DType, DimExpr, DimVarId, MemoryTier, Shape};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileLowerError {
    InputVerificationFailed(String),
    TileVerificationFailed(String),
    NoTileableKernelFound,
    NoLegalSchedule { kernel: String, target: GpuTarget },
}

impl fmt::Display for TileLowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputVerificationFailed(msg) => write!(f, "input IR invalid: {msg}"),
            Self::TileVerificationFailed(msg) => write!(f, "TileIR verification failed: {msg}"),
            Self::NoTileableKernelFound => {
                f.write_str("no matmul kernel found in module eligible for TileIR lowering")
            }
            Self::NoLegalSchedule { kernel, target } => {
                write!(
                    f,
                    "no legal tile schedule fits {target} SRAM/register budget for `@{kernel}`"
                )
            }
        }
    }
}

impl std::error::Error for TileLowerError {}

/// Roofline-guided tile-size, split-K, and async software-pipeline (`pipe(stages: N)`) auto-search.
///
/// Enumerates candidate `(tile_m, tile_n, tile_k, split_k, stages)` schedules against `target`'s
/// analytical roofline model and returns the highest-throughput schedule fitting SRAM & register caps.
#[must_use]
pub fn search_best_schedule(
    m: u64,
    k: u64,
    n: u64,
    dtype_a: DType,
    dtype_b: DType,
    compute_dtype: DType,
    target: GpuTarget,
) -> Option<ScheduleEval> {
    let profile = target.profile();
    let tile_mn_choices: &[u32] = &[32, 64, 128];
    let tile_k_choices: &[u32] = &[16, 32, 64];
    let stage_choices: &[u32] = &[2, 3, 4];
    let split_k_choices: &[u32] = &[1, 2, 4];

    let mut best: Option<ScheduleEval> = None;

    for &tm in tile_mn_choices {
        for &tn in tile_mn_choices {
            for &tk in tile_k_choices {
                for &stages in stage_choices {
                    for &split_k in split_k_choices {
                        let warps = if tm >= 128 && tn >= 128 { 8 } else { 4 };
                        let sched = TileSchedule {
                            tile_m: tm,
                            tile_n: tn,
                            tile_k: tk,
                            split_k,
                            pipe_stages: stages,
                            warps_per_cta: warps,
                        };
                        let eval = evaluate_tile_schedule(
                            GemmProblem {
                                m,
                                k,
                                n,
                                dtype_a,
                                dtype_b,
                                compute_dtype,
                            },
                            sched,
                            profile,
                        );
                        if !eval.fits_hardware {
                            continue;
                        }
                        let better = match best {
                            None => true,
                            Some(cur) => eval.predicted_tflops > cur.predicted_tflops,
                        };
                        if better {
                            best = Some(eval);
                        }
                    }
                }
            }
        }
    }
    best
}

/// Lower all matmul-rooted kernels in `module` from `TensorIR` to verified `TileIR`
/// with roofline-selected tiles, multi-stage async `SRAM` ring buffers, register sub-byte unpacking,
/// and fused epilogues.
pub fn lower_to_tile_ir(
    module: &Module,
    target: GpuTarget,
    concrete_dims: &BTreeMap<String, u64>,
) -> Result<TileModule, TileLowerError> {
    verify(module).map_err(|errs| {
        TileLowerError::InputVerificationFailed(
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;

    let mut kernels = Vec::new();
    for (_, func) in module.functions.iter() {
        if let Some(kernel) = try_lower_fn_to_tile(module, func, target, concrete_dims)? {
            kernels.push(kernel);
        }
    }

    if kernels.is_empty() {
        return Err(TileLowerError::NoTileableKernelFound);
    }

    let tile_mod = TileModule { kernels };
    verify_tile_module(&tile_mod, Some(target.profile().sram_per_sm_bytes)).map_err(|errs| {
        TileLowerError::TileVerificationFailed(
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;
    Ok(tile_mod)
}

fn try_lower_fn_to_tile(
    module: &Module,
    func: &Function,
    target: GpuTarget,
    concrete_dims: &BTreeMap<String, u64>,
) -> Result<Option<TileKernel>, TileLowerError> {
    let Some(entry) = func.blocks.get(BlockId(0)) else {
        return Ok(None);
    };

    // Find the primary 2D MatMul instruction in the function.
    let mm_inst = entry.insts.iter().find_map(|&iid| {
        let inst = func.insts.get(iid)?;
        if let Op::MatMul { lhs, rhs } = &inst.op {
            Some((inst.result, *lhs, *rhs))
        } else {
            None
        }
    });
    let Some((mm_res, lhs_vid, rhs_vid)) = mm_inst else {
        return Ok(None);
    };

    let Some(lhs_ty) = val_ty(module, func, lhs_vid) else {
        return Ok(None);
    };
    let Some(rhs_ty) = val_ty(module, func, rhs_vid) else {
        return Ok(None);
    };
    let Some(ret_ty) = module.type_of(func.ret_type) else {
        return Ok(None);
    };
    if lhs_ty.shape.rank() != 2 || rhs_ty.shape.rank() != 2 || ret_ty.tier != MemoryTier::Hbm {
        return Ok(None);
    }

    // Trace A and B back to HBM parameter indices and detect `t1.58` packed inputs.
    let Some((a_param_idx, a_unpacked)) = trace_to_hbm_param(func, lhs_vid) else {
        return Ok(None);
    };
    let Some((b_param_idx, b_unpacked)) = trace_to_hbm_param(func, rhs_vid) else {
        return Ok(None);
    };

    let a_hbm_dtype =
        val_ty(module, func, func.params[a_param_idx].value).map_or(lhs_ty.dtype, |t| t.dtype);
    let b_hbm_dtype =
        val_ty(module, func, func.params[b_param_idx].value).map_or(rhs_ty.dtype, |t| t.dtype);
    let compute_dtype = lhs_ty.dtype;

    let dim_m = lhs_ty.shape.dims()[0].clone();
    let dim_k = lhs_ty.shape.dims()[1].clone();
    let dim_n = rhs_ty.shape.dims()[1].clone();

    let mut dim_env: BTreeMap<DimVarId, DimExpr> = BTreeMap::new();
    for dp in &func.dim_params {
        if let Some(&v) = concrete_dims.get(&dp.name) {
            dim_env.insert(dp.id, DimExpr::constant(v));
        }
    }
    let m_est = dim_m
        .substitute(&dim_env)
        .and_then(|d| d.as_const())
        .unwrap_or(1024);
    let k_est = dim_k
        .substitute(&dim_env)
        .and_then(|d| d.as_const())
        .unwrap_or(1024);
    let n_est = dim_n
        .substitute(&dim_env)
        .and_then(|d| d.as_const())
        .unwrap_or(1024);

    let eval = search_best_schedule(
        m_est,
        k_est,
        n_est,
        a_hbm_dtype,
        b_hbm_dtype,
        compute_dtype,
        target,
    )
    .ok_or_else(|| TileLowerError::NoLegalSchedule {
        kernel: func.name.clone(),
        target,
    })?;
    let sched = eval.schedule;

    // Collect fused epilogue ops following MatMul in `REG`.
    let mut epilogue_chain = Vec::new();
    let mut cur_val = mm_res;
    let fill_scalars: HashMap<ValueId, f64> = entry
        .insts
        .iter()
        .filter_map(|&iid| {
            let inst = func.insts.get(iid)?;
            if let Op::Fill { scalar } = inst.op {
                Some((inst.result, scalar))
            } else {
                None
            }
        })
        .collect();

    for &iid in &entry.insts {
        let Some(inst) = func.insts.get(iid) else {
            continue;
        };
        match &inst.op {
            Op::Binary {
                kind: BinaryOp::Add,
                lhs,
                rhs,
            } if *lhs == cur_val || *rhs == cur_val => {
                let other = if *lhs == cur_val { *rhs } else { *lhs };
                if let Some((bias_idx, false)) = trace_to_hbm_param(func, other) {
                    epilogue_chain.push(EpilogueOp::AddBiasParam {
                        param_index: bias_idx,
                    });
                    cur_val = inst.result;
                } else if let Some(&s) = fill_scalars.get(&other) {
                    epilogue_chain.push(EpilogueOp::AddScalar { scalar: s });
                    cur_val = inst.result;
                }
            }
            Op::Binary {
                kind: BinaryOp::Mul,
                lhs,
                rhs,
            } if *lhs == cur_val || *rhs == cur_val => {
                let other = if *lhs == cur_val { *rhs } else { *lhs };
                if let Some(&s) = fill_scalars.get(&other) {
                    epilogue_chain.push(EpilogueOp::MulScalar { scalar: s });
                    cur_val = inst.result;
                }
            }
            Op::Unary { kind, input } if *input == cur_val => {
                epilogue_chain.push(EpilogueOp::Unary(*kind));
                cur_val = inst.result;
            }
            Op::Cast { input, target } if *input == cur_val => {
                epilogue_chain.push(EpilogueOp::Cast(*target));
                cur_val = inst.result;
            }
            _ => {}
        }
    }

    // Build TileIR buffers and multi-stage async ring pipeline.
    let sram_a = TileBufId(0);
    let sram_b = TileBufId(1);
    let sram_out = TileBufId(2);
    let sram_rings = vec![
        SramRingBuffer {
            id: sram_a,
            name: "a_ring".to_owned(),
            dtype: a_hbm_dtype,
            tile_rows: sched.tile_m,
            tile_cols: sched.tile_k,
            stages: sched.pipe_stages,
        },
        SramRingBuffer {
            id: sram_b,
            name: "b_ring".to_owned(),
            dtype: b_hbm_dtype,
            tile_rows: sched.tile_k,
            tile_cols: sched.tile_n,
            stages: sched.pipe_stages,
        },
        SramRingBuffer {
            id: sram_out,
            name: "out_stage".to_owned(),
            dtype: ret_ty.dtype,
            tile_rows: sched.tile_m,
            tile_cols: sched.tile_n,
            stages: 1,
        },
    ];

    let mut reg_tiles = Vec::new();
    let reg_a_raw = TileRegId(0);
    reg_tiles.push(RegTile {
        id: reg_a_raw,
        name: "a_frag".to_owned(),
        dtype: a_hbm_dtype,
        rows: sched.tile_m,
        cols: sched.tile_k,
    });
    let reg_b_raw = TileRegId(1);
    reg_tiles.push(RegTile {
        id: reg_b_raw,
        name: "b_frag".to_owned(),
        dtype: b_hbm_dtype,
        rows: sched.tile_k,
        cols: sched.tile_n,
    });
    let reg_acc = TileRegId(2);
    reg_tiles.push(RegTile {
        id: reg_acc,
        name: "acc".to_owned(),
        dtype: compute_dtype,
        rows: sched.tile_m,
        cols: sched.tile_n,
    });

    let mut k_loop_ops = vec![
        TileOp::AsyncCopyHbmToSram {
            param_index: a_param_idx,
            dst_ring: sram_a,
            stage: 0,
        },
        TileOp::AsyncCopyHbmToSram {
            param_index: b_param_idx,
            dst_ring: sram_b,
            stage: 0,
        },
        TileOp::WaitGroup {
            pending: sched.pipe_stages.saturating_sub(1),
        },
        TileOp::BarrierSync,
        TileOp::LoadSramToReg {
            src_ring: sram_a,
            stage: 0,
            dst_reg: reg_a_raw,
        },
        TileOp::LoadSramToReg {
            src_ring: sram_b,
            stage: 0,
            dst_reg: reg_b_raw,
        },
    ];

    let mut next_reg = 3_u32;
    let a_mma_reg = if a_unpacked && a_hbm_dtype == DType::T1_58 {
        let unpacked = TileRegId(next_reg);
        next_reg += 1;
        reg_tiles.push(RegTile {
            id: unpacked,
            name: "a_unpacked".to_owned(),
            dtype: compute_dtype,
            rows: sched.tile_m,
            cols: sched.tile_k,
        });
        k_loop_ops.push(TileOp::UnpackSubByteInReg {
            src_reg: reg_a_raw,
            dst_reg: unpacked,
            src_dtype: a_hbm_dtype,
            dst_dtype: compute_dtype,
        });
        unpacked
    } else {
        reg_a_raw
    };

    let b_mma_reg = if b_unpacked && b_hbm_dtype == DType::T1_58 {
        let unpacked = TileRegId(next_reg);
        reg_tiles.push(RegTile {
            id: unpacked,
            name: "b_unpacked".to_owned(),
            dtype: compute_dtype,
            rows: sched.tile_k,
            cols: sched.tile_n,
        });
        k_loop_ops.push(TileOp::UnpackSubByteInReg {
            src_reg: reg_b_raw,
            dst_reg: unpacked,
            src_dtype: b_hbm_dtype,
            dst_dtype: compute_dtype,
        });
        unpacked
    } else {
        reg_b_raw
    };

    k_loop_ops.push(TileOp::TileMma {
        a_reg: a_mma_reg,
        b_reg: b_mma_reg,
        acc_reg: reg_acc,
    });

    let mut epilogue_ops: Vec<TileOp> = epilogue_chain
        .into_iter()
        .map(|op| TileOp::FusedEpilogue {
            acc_reg: reg_acc,
            op,
        })
        .collect();
    epilogue_ops.push(TileOp::StoreRegToSram {
        src_reg: reg_acc,
        dst_ring: sram_out,
        stage: 0,
    });
    epilogue_ops.push(TileOp::BarrierSync);
    epilogue_ops.push(TileOp::StoreSramToHbm {
        src_ring: sram_out,
        stage: 0,
    });

    let tile_params: Vec<TileParam> = func
        .params
        .iter()
        .filter_map(|p| {
            let t = module.type_of(p.ty)?;
            Some(TileParam {
                name: p.name.clone(),
                dtype: t.dtype,
                shape: t.shape.clone(),
            })
        })
        .collect();

    Ok(Some(TileKernel {
        name: func.name.clone(),
        dim_params: func.dim_params.clone(),
        params: tile_params,
        out_dtype: ret_ty.dtype,
        out_shape: Shape::new(vec![dim_m.clone(), dim_n.clone()]),
        dim_m,
        dim_k,
        dim_n,
        schedule: sched,
        sram_rings,
        reg_tiles,
        k_loop_ops,
        epilogue_ops,
    }))
}

fn trace_to_hbm_param(func: &Function, vid: ValueId) -> Option<(usize, bool)> {
    let mut cur = vid;
    let mut unpacked = false;
    for _ in 0..8 {
        let vdef = func.values.get(cur)?;
        match vdef.origin {
            ValueOrigin::Param(idx) => return Some((idx, unpacked)),
            ValueOrigin::Inst(iid) => {
                let inst = func.insts.get(iid)?;
                match &inst.op {
                    Op::MoveTier { src, .. } => cur = *src,
                    Op::UnpackT158 { input, .. } => {
                        unpacked = true;
                        cur = *input;
                    }
                    _ => return None,
                }
            }
            ValueOrigin::LoopParam(_) => return None,
        }
    }
    None
}

fn val_ty<'m>(
    module: &'m Module,
    func: &Function,
    vid: ValueId,
) -> Option<&'m strata_types::TensorType> {
    let tid = func.values.get(vid)?.ty;
    module.type_of(tid)
}
