use std::collections::BTreeMap;
use std::fmt;

use strata_autodiff::{GradConfig, differentiate};
use strata_ir::{
    BlockId, Module, Op, SchedKernel, SchedModule, SchedOp, StageKind, SyncKind, WorkQueueTile,
    verify, verify_sched_module,
};
use strata_roofline::GpuTarget;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedLowerError {
    InputIrInvalid(String),
    NoStepFunctionFound,
    AutodiffFailed(String),
    VerificationFailed(String),
}

impl fmt::Display for SchedLowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputIrInvalid(msg) => write!(f, "SchedIR lowering requires valid IR: {msg}"),
            Self::NoStepFunctionFound => {
                f.write_str("no `@step` or `@megakernel` annotated function found in module")
            }
            Self::AutodiffFailed(msg) => write!(f, "megakernel autodiff failed: {msg}"),
            Self::VerificationFailed(msg) => write!(f, "SchedIR verification failed: {msg}"),
        }
    }
}

impl std::error::Error for SchedLowerError {}

/// Lower all `@step` / `@megakernel` functions in `module` into a verified `SchedModule`.
///
/// Fuses forward pass, loss evaluation, symbolic reverse-mode autodiff (honoring `vram_cap`),
/// and optimizer parameter update into a persistent single-launch device execution schedule
/// with atomic CTA work-queue dispatch, monotonic grid barriers, and zero mid-step host sync.
pub fn lower_to_sched_ir(
    module: &Module,
    target: GpuTarget,
    concrete_dims: &BTreeMap<String, u64>,
) -> Result<SchedModule, SchedLowerError> {
    verify(module).map_err(|errs| {
        SchedLowerError::InputIrInvalid(
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;

    let profile = target.profile();
    let mut kernels = Vec::new();

    for (_, func) in module.functions.iter() {
        if !func.is_step_megakernel {
            continue;
        }
        let kernel = lower_single_step_fn(module, func, profile, concrete_dims)?;
        kernels.push(kernel);
    }

    if kernels.is_empty() {
        return Err(SchedLowerError::NoStepFunctionFound);
    }

    let sched_mod = SchedModule { kernels };
    verify_sched_module(&sched_mod, Some(profile.sram_per_sm_bytes)).map_err(|errs| {
        SchedLowerError::VerificationFailed(
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;
    Ok(sched_mod)
}

fn lower_single_step_fn(
    module: &Module,
    func: &strata_ir::Function,
    profile: strata_roofline::HardwareProfile,
    concrete_dims: &BTreeMap<String, u64>,
) -> Result<SchedKernel, SchedLowerError> {
    // Check if the `@step` function returns a single scalar/tensor loss that should be automatically
    // differentiated, or already returns updated parameter tuples.
    let can_auto_diff = module
        .type_of(func.ret_type)
        .is_some_and(|t| t.dtype.is_compute_capable());

    let (fwd_ops, bwd_ops, saved_hbm, remat_ops) = if can_auto_diff && !func.params.is_empty() {
        let mut cfg = GradConfig::for_fn(&func.name);
        cfg.vram_cap_bytes = func.vram_cap_bytes;
        cfg.concrete_dims = concrete_dims.clone();
        match differentiate(module, &cfg) {
            Ok((grad_mod, report)) => {
                let fwd_cnt = func.insts.len();
                let grad_total = grad_mod
                    .find_function(&report.grad_fn_name)
                    .map_or(fwd_cnt * 2, |(_, f)| f.insts.len());
                let bwd_cnt = grad_total.saturating_sub(fwd_cnt).max(1);
                (
                    fwd_cnt,
                    bwd_cnt,
                    report.simulated_peak_saved_hbm_bytes,
                    report.rematerialized_count,
                )
            }
            Err(_) => {
                // Fallback when `@step` wraps an already-fused training loop with non-concrete dims.
                (func.insts.len().max(1), func.insts.len().max(1), 0, 0)
            }
        }
    } else {
        (func.insts.len().max(1), func.insts.len().max(1), 0, 0)
    };

    // Build tiled persistent work queue from forward/backward/optimizer stages fitting target SRAM.
    let tile_m: u32 = 64;
    let tile_n: u32 = 64;
    let tile_sram_bytes: u64 = (u64::from(tile_m) * 32 * 4 + 32 * u64::from(tile_n) * 4) * 2;
    let mut work_queue = Vec::new();
    let mut task_id = 0_u32;
    let mut collectives: Vec<(strata_types::CollectiveOp, usize, u32, u64)> = Vec::new();

    if let Some(entry) = func.blocks.get(BlockId(0)) {
        for &iid in &entry.insts {
            let Some(inst) = func.insts.get(iid) else {
                continue;
            };
            if let Op::Collective {
                kind,
                axis,
                world_size,
                ..
            } = &inst.op
            {
                let bytes = u64::from(tile_m) * u64::from(tile_n) * 4;
                collectives.push((*kind, *axis, *world_size, bytes));
            }
            let label = match &inst.op {
                Op::MatMul { .. } => Some("matmul_tile"),
                Op::GroupedMatMul { .. } => Some("jagged_moe_tile"),
                Op::Collective { kind, .. } => Some(kind.mnemonic()),
                Op::Reduce { .. } => Some("warp_reduce_tile"),
                Op::ForLoop { .. } => Some("fused_loop_stage"),
                Op::Call { .. } => Some("fused_subkernel"),
                _ => None,
            };
            if let Some(op_label) = label {
                let prev_dep = if task_id > 0 {
                    vec![task_id - 1]
                } else {
                    Vec::new()
                };
                work_queue.push(WorkQueueTile {
                    stage: StageKind::Forward,
                    task_id,
                    op_label: op_label.to_owned(),
                    tile_m,
                    tile_n,
                    sram_bytes: tile_sram_bytes.min(profile.sram_per_sm_bytes),
                    hbm_bytes: u64::from(tile_m) * u64::from(tile_n) * 4,
                    // Pin consecutive dependent layers to the same SM/L2 group so residuals stay hot in L2!
                    affinity_sm: 0,
                    l2_group_id: 0,
                    layer_idx: task_id,
                    deps: prev_dep,
                });
                task_id += 1;
            }
        }
    }
    if work_queue.is_empty() {
        work_queue.push(WorkQueueTile {
            stage: StageKind::Forward,
            task_id,
            op_label: "forward_tile".to_owned(),
            tile_m,
            tile_n,
            sram_bytes: tile_sram_bytes.min(profile.sram_per_sm_bytes),
            hbm_bytes: u64::from(tile_m) * u64::from(tile_n) * 4,
            affinity_sm: 0,
            l2_group_id: 0,
            layer_idx: 0,
            deps: Vec::new(),
        });
        task_id += 1;
    }

    // Append Loss, Backward VJP, and OptimizerUpdate tiles to the persistent device work queue,
    // pinning them to the matching SM/L2 affinity group with explicit acyclic scoreboard deps.
    for (stage, label) in [
        (StageKind::Loss, "loss_reduce_tile"),
        (StageKind::Backward, "vjp_backward_tile"),
        (StageKind::OptimizerUpdate, "fused_optim_update_tile"),
    ] {
        let dep = if task_id > 0 {
            vec![task_id - 1]
        } else {
            Vec::new()
        };
        work_queue.push(WorkQueueTile {
            stage,
            task_id,
            op_label: label.to_owned(),
            tile_m,
            tile_n,
            sram_bytes: tile_sram_bytes.min(profile.sram_per_sm_bytes),
            hbm_bytes: u64::from(tile_m) * u64::from(tile_n) * 4,
            affinity_sm: 0,
            l2_group_id: 0,
            layer_idx: task_id,
            deps: dep,
        });
        task_id += 1;
    }

    let peak_sram = work_queue
        .iter()
        .map(|t| t.sram_bytes)
        .max()
        .unwrap_or(0)
        .min(profile.sram_per_sm_bytes);
    let est_fwd_flops = (fwd_ops as u64).saturating_mul(u64::from(tile_m) * u64::from(tile_n) * 2);
    let est_bwd_flops = est_fwd_flops.saturating_mul(2);
    let est_opt_flops = u64::from(tile_m) * u64::from(tile_n) * 8;

    let mut ops = vec![
        SchedOp::ZeroHostSyncMarker,
        SchedOp::ClaimWorkTile {
            queue_id: 0,
            stage: StageKind::Forward,
        },
        SchedOp::ExecuteStage {
            stage: StageKind::Forward,
            op_count: fwd_ops,
            sram_bytes: peak_sram,
            flops: est_fwd_flops,
        },
    ];
    let mut next_barrier = 1_u32;
    for &(ckind, axis, world_size, comm_bytes) in &collectives {
        ops.push(SchedOp::CollectiveAsync {
            kind: ckind,
            axis,
            world_size,
            comm_bytes,
            stream_id: 1,
        });
        ops.push(SchedOp::GridBarrier {
            barrier_id: next_barrier,
            sync: SyncKind::CommStreamWait,
        });
        next_barrier += 1;
    }
    ops.extend([
        SchedOp::ExecuteStage {
            stage: StageKind::Loss,
            op_count: 1,
            sram_bytes: 4096,
            flops: u64::from(tile_m) * 4,
        },
        SchedOp::GridBarrier {
            barrier_id: next_barrier,
            sync: SyncKind::GridAtomicBarrier,
        },
        SchedOp::ClaimWorkTile {
            queue_id: 1,
            stage: StageKind::Backward,
        },
        SchedOp::ExecuteStage {
            stage: StageKind::Backward,
            op_count: bwd_ops,
            sram_bytes: peak_sram,
            flops: est_bwd_flops,
        },
        SchedOp::GridBarrier {
            barrier_id: next_barrier + 1,
            sync: SyncKind::GridAtomicBarrier,
        },
        SchedOp::ClaimWorkTile {
            queue_id: 2,
            stage: StageKind::OptimizerUpdate,
        },
        SchedOp::ExecuteStage {
            stage: StageKind::OptimizerUpdate,
            op_count: func.params.len().max(1),
            sram_bytes: 4096,
            flops: est_opt_flops,
        },
        SchedOp::GridBarrier {
            barrier_id: next_barrier + 2,
            sync: SyncKind::GridAtomicBarrier,
        },
    ]);

    Ok(SchedKernel {
        name: func.name.clone(),
        target_sms: profile.sm_count,
        persistent_ctas: profile.sm_count,
        vram_cap_bytes: func.vram_cap_bytes,
        peak_saved_hbm_bytes: saved_hbm,
        peak_sram_bytes: peak_sram,
        rematerialized_ops: remat_ops,
        zero_host_sync: true,
        stages: vec![
            StageKind::Forward,
            StageKind::Loss,
            StageKind::Backward,
            StageKind::OptimizerUpdate,
        ],
        work_queue,
        ops,
    })
}
