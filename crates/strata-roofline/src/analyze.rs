use std::collections::BTreeMap;
use std::fmt;

use strata_ir::{BlockId, Function, InstId, Module, Op, TileSchedule, UnaryOp, ValueId, verify};
use strata_syntax::Diagnostic;
use strata_types::{DType, DimExpr, DimVarId, MemoryTier, TensorType};

use crate::hardware::{GpuTarget, HardwareProfile};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RooflineError {
    VerificationFailed(String),
    FunctionNotFound(String),
    UnresolvedDimension {
        function: String,
        dim: String,
    },
    UnsupportedMemoryTier {
        function: String,
        tier: MemoryTier,
        target: GpuTarget,
    },
}

impl fmt::Display for RooflineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VerificationFailed(msg) => write!(f, "roofline requires valid IR: {msg}"),
            Self::FunctionNotFound(name) => write!(f, "function `@{name}` not found"),
            Self::UnresolvedDimension { function, dim } => write!(
                f,
                "cannot compute roofline for `@{function}`: symbolic dimension `{dim}` requires `--dims {dim}=<N>`"
            ),
            Self::UnsupportedMemoryTier {
                function,
                tier,
                target,
            } => write!(
                f,
                "[E0401] function `@{function}` uses memory tier `{tier}` which is unsupported on {target} ({}): `TMEM` requires NVIDIA Blackwell (`b200` / `sm_100a`)",
                target.sm_arch()
            ),
        }
    }
}

impl std::error::Error for RooflineError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bottleneck {
    MemoryBound,
    ComputeBound,
    SramCapacityBound,
    RegisterPressureBound,
    CommunicationBound,
}

impl fmt::Display for Bottleneck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MemoryBound => f.write_str("HBM Memory-Bound"),
            Self::ComputeBound => f.write_str("Compute-Bound"),
            Self::SramCapacityBound => f.write_str("SRAM Capacity-Bound"),
            Self::RegisterPressureBound => f.write_str("Register Pressure-Bound"),
            Self::CommunicationBound => f.write_str("NVLink Communication-Bound"),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RooflineReport {
    pub function: String,
    pub target: GpuTarget,
    pub compute_dtype: DType,
    pub total_flops: u64,
    pub hbm_bytes_read: u64,
    pub hbm_bytes_written: u64,
    pub hbm_bytes_total: u64,
    pub comm_bytes_total: u64,
    pub comm_time_us: f64,
    pub sram_working_set_bytes: u64,
    pub tmem_working_set_bytes: u64,
    pub estimated_regs_per_thread: u32,
    pub arithmetic_intensity: f64,
    pub ridge_point: f64,
    pub peak_tflops: f64,
    pub attainable_tflops: f64,
    pub bottleneck: Bottleneck,
    pub warnings: Vec<Diagnostic>,
}

impl fmt::Display for RooflineReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Roofline Analysis: @{} on {} ({})",
            self.function,
            self.target,
            self.target.sm_arch()
        )?;
        writeln!(f, "  Compute DType       : {}", self.compute_dtype)?;
        writeln!(
            f,
            "  Static FLOPs        : {} ({:.3} GFLOP)",
            self.total_flops,
            self.total_flops as f64 / 1e9
        )?;
        writeln!(
            f,
            "  HBM Traffic         : {} B (read: {} B, write: {} B)",
            self.hbm_bytes_total, self.hbm_bytes_read, self.hbm_bytes_written
        )?;
        if self.comm_bytes_total > 0 {
            writeln!(
                f,
                "  NVLink Comm Traffic : {} B (est. {:.2} us)",
                self.comm_bytes_total, self.comm_time_us
            )?;
        }
        writeln!(
            f,
            "  SRAM Working Set    : {} B",
            self.sram_working_set_bytes
        )?;
        if self.tmem_working_set_bytes > 0 {
            writeln!(
                f,
                "  TMEM Working Set    : {} B",
                self.tmem_working_set_bytes
            )?;
        }
        writeln!(
            f,
            "  Est. Regs / Thread  : {}",
            self.estimated_regs_per_thread
        )?;
        writeln!(
            f,
            "  Arithmetic Intensity: {:.2} FLOP/byte (ridge: {:.2} FLOP/byte)",
            self.arithmetic_intensity, self.ridge_point
        )?;
        writeln!(
            f,
            "  Attainable Peak     : {:.2} / {:.2} TFLOP/s ({:.1}%)",
            self.attainable_tflops,
            self.peak_tflops,
            if self.peak_tflops > 0.0 {
                (self.attainable_tflops / self.peak_tflops) * 100.0
            } else {
                0.0
            }
        )?;
        write!(f, "  Bottleneck          : {}", self.bottleneck)
    }
}

/// Evaluate static roofline metrics for `fn_name` against `target` with symbolic `dims`.
pub fn analyze_function(
    module: &Module,
    fn_name: &str,
    target: GpuTarget,
    dims: &BTreeMap<String, u64>,
) -> Result<RooflineReport, RooflineError> {
    analyze_function_with_profile(module, fn_name, target.profile(), dims)
}

/// Evaluate roofline metrics for `fn_name` using a concrete (datasheet or live-probed) `HardwareProfile`.
pub fn analyze_function_with_profile(
    module: &Module,
    fn_name: &str,
    profile: HardwareProfile,
    dims: &BTreeMap<String, u64>,
) -> Result<RooflineReport, RooflineError> {
    verify(module).map_err(|errs| {
        RooflineError::VerificationFailed(
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;

    let (_, func) = module
        .find_function(fn_name)
        .ok_or_else(|| RooflineError::FunctionNotFound(fn_name.to_owned()))?;

    let dim_env = resolve_dim_env(func, dims)?;
    let target = profile.target;

    let mut acc = MetricsAcc::default();
    let mut warnings = Vec::new();

    if let Some(entry) = func.blocks.get(BlockId(0)) {
        walk_insts(
            module,
            func,
            &entry.insts,
            &dim_env,
            1,
            &mut acc,
            &mut warnings,
        )?;
    }

    if acc.uses_tmem && profile.tmem_per_sm_bytes == 0 {
        return Err(RooflineError::UnsupportedMemoryTier {
            function: func.name.clone(),
            tier: MemoryTier::Tmem,
            target,
        });
    }
    if acc.tmem_bytes > profile.tmem_per_sm_bytes && profile.tmem_per_sm_bytes > 0 {
        warnings.push(
            Diagnostic::warning(
                "W0305",
                format!(
                    "TMEM working set ({} B) exceeds {} per-SM Tensor Memory capacity ({} B)",
                    acc.tmem_bytes, target, profile.tmem_per_sm_bytes
                ),
                func.span,
            )
            .with_label(func.span, "Blackwell TMEM columns exceed 256 KiB/SM limit")
            .with_help("tile `tcgen05` accumulator columns to <= 512 columns (256 KiB/SM)"),
        );
    }

    let compute_dtype = acc.primary_compute_dtype.unwrap_or(DType::F32);
    let hbm_total = acc.hbm_read.saturating_add(acc.hbm_written);
    let ai = if hbm_total > 0 {
        (acc.flops as f64) / (hbm_total as f64)
    } else {
        0.0
    };
    let peak_tflops = profile.peak_tflops_for_dtype(compute_dtype);
    let ridge = profile.ridge_point(compute_dtype);
    let mem_ceiling_tflops = (ai * profile.hbm_bw_gb_s) / 1_000.0;
    let attainable = peak_tflops.min(mem_ceiling_tflops);
    let comm_time_us = (acc.comm_bytes as f64) / (profile.nvlink_bw_gb_s * 1_000.0);
    let compute_time_us = if peak_tflops > 0.0 {
        (acc.flops as f64) / (peak_tflops * 1_000_000.0)
    } else {
        0.0
    };
    let is_comm_bound = acc.comm_bytes > 0 && comm_time_us > compute_time_us;
    if is_comm_bound {
        warnings.push(
            Diagnostic::warning(
                "W0306",
                format!(
                    "kernel `@{}` is NVLink communication-bound on {} (comm {:.2} us > compute {:.2} us; {} B over {:.0} GB/s NVLink)",
                    func.name, target, comm_time_us, compute_time_us, acc.comm_bytes, profile.nvlink_bw_gb_s
                ),
                func.span,
            )
            .with_label(func.span, "collective interconnect time exceeds local compute time")
            .with_help(
                "overlap collectives on a dedicated comm stream (`strata opt --sched`) or fuse/quantize communicated activations",
            ),
        );
    }

    // Estimate registers per thread for 128-thread CTA (4 warps) holding peak live REG working set.
    let est_regs_per_thread = (acc.peak_reg_bytes.div_ceil(4) / 128).clamp(16, 512) as u32;

    if acc.sram_bytes > profile.sram_per_sm_bytes {
        warnings.push(
            Diagnostic::warning(
                "W0304",
                format!(
                    "untiled SRAM working set ({} B) exceeds {} per-SM capacity ({} B)",
                    acc.sram_bytes, target, profile.sram_per_sm_bytes
                ),
                func.span,
            )
            .with_label(func.span, "kernel staging footprint requires tiling to fit on-chip SRAM")
            .with_help(
                "lower through `strata opt --tile` with roofline-selected `(tile_m, tile_n, tile_k, stages)`",
            ),
        );
    }
    if est_regs_per_thread > profile.max_regs_per_thread {
        warnings.push(
            Diagnostic::warning(
                "W0304",
                format!(
                    "estimated register pressure ({est_regs_per_thread} regs/thread) exceeds {} limit ({})",
                    target, profile.max_regs_per_thread
                ),
                func.span,
            )
            .with_label(func.span, "register spills to local memory predicted")
            .with_help("reduce register tile size (`tile_m`/`tile_n`) or enable rematerialization"),
        );
    }

    let bottleneck = if is_comm_bound {
        Bottleneck::CommunicationBound
    } else if ai < ridge {
        warnings.push(
            Diagnostic::warning(
                "W0301",
                format!(
                    "kernel `@{}` is HBM memory-bound on {} (AI = {:.2} FLOP/B < ridge {:.2} FLOP/B)",
                    func.name, target, ai, ridge
                ),
                func.span,
            )
            .with_label(
                func.span,
                format!("attains {:.1}% of peak {:.1} TFLOP/s", (attainable / peak_tflops) * 100.0, peak_tflops),
            )
            .with_help(
                "fuse adjacent elementwise epilogues in REG, pack weights as `t1.58`, or increase tile reuse in SRAM",
            ),
        );
        Bottleneck::MemoryBound
    } else if acc.sram_bytes > profile.sram_per_sm_bytes {
        Bottleneck::SramCapacityBound
    } else if est_regs_per_thread > profile.max_regs_per_thread {
        Bottleneck::RegisterPressureBound
    } else {
        Bottleneck::ComputeBound
    };

    Ok(RooflineReport {
        function: func.name.clone(),
        target,
        compute_dtype,
        total_flops: acc.flops,
        hbm_bytes_read: acc.hbm_read,
        hbm_bytes_written: acc.hbm_written,
        hbm_bytes_total: hbm_total,
        comm_bytes_total: acc.comm_bytes,
        comm_time_us,
        sram_working_set_bytes: acc.sram_bytes,
        tmem_working_set_bytes: acc.tmem_bytes,
        estimated_regs_per_thread: est_regs_per_thread,
        arithmetic_intensity: ai,
        ridge_point: ridge,
        peak_tflops,
        attainable_tflops: attainable,
        bottleneck,
        warnings,
    })
}

/// Evaluation of a candidate tiled GEMM schedule against a target GPU roofline profile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScheduleEval {
    pub schedule: TileSchedule,
    pub sram_bytes: u64,
    pub est_regs_per_thread: u32,
    pub tile_arithmetic_intensity: f64,
    pub predicted_tflops: f64,
    pub fits_hardware: bool,
}

/// GEMM dimensions and operand dtypes for roofline schedule scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmProblem {
    pub m: u64,
    pub k: u64,
    pub n: u64,
    pub dtype_a: DType,
    pub dtype_b: DType,
    pub compute_dtype: DType,
}

/// Analytically score a tiled GEMM `(M, K, N)` schedule against `profile` for roofline auto-search.
#[must_use]
pub fn evaluate_tile_schedule(
    problem: GemmProblem,
    schedule: TileSchedule,
    profile: HardwareProfile,
) -> ScheduleEval {
    let GemmProblem {
        m,
        k,
        n,
        dtype_a,
        dtype_b,
        compute_dtype,
    } = problem;
    let tm = u64::from(schedule.tile_m);
    let tn = u64::from(schedule.tile_n);
    let tk = u64::from(schedule.tile_k);
    let stages = u64::from(schedule.pipe_stages);

    let a_tile_bytes = dtype_a.storage_bytes(tm * tk);
    let b_tile_bytes = dtype_b.storage_bytes(tk * tn);
    let sram_bytes = (a_tile_bytes + b_tile_bytes) * stages;

    let threads_per_cta = u64::from(schedule.warps_per_cta) * 32;
    // Register accumulator (FP32) + A/B fragment registers + overhead.
    let acc_regs = (tm * tn).div_ceil(threads_per_cta);
    let frag_regs = ((tm * tk) + (tk * tn)).div_ceil(threads_per_cta);
    let est_regs_per_thread = (acc_regs + frag_regs + 24) as u32;

    let fits_sram = sram_bytes <= profile.sram_per_sm_bytes;
    let fits_regs = est_regs_per_thread <= profile.max_regs_per_thread
        && (u64::from(est_regs_per_thread) * threads_per_cta) <= u64::from(profile.regs_per_sm);
    let fits_hardware = fits_sram && fits_regs;

    // Effective per-CTA tiled HBM traffic & FLOPs including split-K reduction overhead.
    let tiles_m = m.div_ceil(tm);
    let tiles_n = n.div_ceil(tn);
    let split_k = u64::from(schedule.split_k);
    let total_ctas = tiles_m * tiles_n * split_k;
    let total_flops = 2 * m * n * k;

    let hbm_a = tiles_n * dtype_a.storage_bytes(m * k);
    let hbm_b = tiles_m * dtype_b.storage_bytes(k * n);
    let hbm_c = split_k * compute_dtype.storage_bytes(m * n);
    let total_bytes = (hbm_a + hbm_b + hbm_c).max(1);
    let tile_ai = (total_flops as f64) / (total_bytes as f64);

    let peak = profile.peak_tflops_for_dtype(compute_dtype);
    let mem_tflops = (tile_ai * profile.hbm_bw_gb_s) / 1_000.0;

    // Wave occupancy and async pipeline latency hiding factor.
    let sm_util = (total_ctas as f64 / f64::from(profile.sm_count)).min(1.0);
    let pipe_eff = match schedule.pipe_stages {
        1 => 0.72,
        2 => 0.88,
        3 => 0.96,
        _ => 0.98,
    };
    let split_k_penalty = if split_k > 1 { 0.94 } else { 1.0 };

    let predicted_tflops = if fits_hardware {
        peak.min(mem_tflops) * sm_util * pipe_eff * split_k_penalty
    } else {
        0.0
    };

    ScheduleEval {
        schedule,
        sram_bytes,
        est_regs_per_thread,
        tile_arithmetic_intensity: tile_ai,
        predicted_tflops,
        fits_hardware,
    }
}

#[derive(Default)]
struct MetricsAcc {
    flops: u64,
    hbm_read: u64,
    hbm_written: u64,
    sram_bytes: u64,
    tmem_bytes: u64,
    uses_tmem: bool,
    comm_bytes: u64,
    peak_reg_bytes: u64,
    primary_compute_dtype: Option<DType>,
}

fn walk_insts(
    module: &Module,
    func: &Function,
    inst_ids: &[InstId],
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    trip_mult: u64,
    acc: &mut MetricsAcc,
    warnings: &mut Vec<Diagnostic>,
) -> Result<(), RooflineError> {
    for &iid in inst_ids {
        let Some(inst) = func.insts.get(iid) else {
            continue;
        };
        let res_ty = func
            .values
            .get(inst.result)
            .and_then(|v| module.type_of(v.ty));

        if let Some(ty) = res_ty {
            if ty.tier == MemoryTier::Reg {
                let bytes = tensor_bytes(ty, dim_env, func)?;
                acc.peak_reg_bytes = acc.peak_reg_bytes.max(bytes);
            } else if ty.tier == MemoryTier::Tmem {
                acc.uses_tmem = true;
                let bytes = tensor_bytes(ty, dim_env, func)?;
                acc.tmem_bytes = acc.tmem_bytes.max(bytes);
            }
        }

        match &inst.op {
            Op::MoveTier { src, from, to } => {
                if let Some(ty) = res_ty {
                    let bytes = tensor_bytes(ty, dim_env, func)?;
                    match (from, to) {
                        (MemoryTier::Hbm, MemoryTier::Sram) => {
                            acc.hbm_read =
                                acc.hbm_read.saturating_add(bytes.saturating_mul(trip_mult));
                            acc.sram_bytes = acc.sram_bytes.max(bytes);
                        }
                        (MemoryTier::Sram, MemoryTier::Hbm) => {
                            acc.hbm_written = acc
                                .hbm_written
                                .saturating_add(bytes.saturating_mul(trip_mult));
                            acc.sram_bytes = acc.sram_bytes.max(bytes);
                        }
                        (MemoryTier::Reg, MemoryTier::Sram)
                        | (MemoryTier::Sram, MemoryTier::Reg) => {
                            acc.sram_bytes = acc.sram_bytes.max(bytes);
                        }
                        (MemoryTier::Sram, MemoryTier::Tmem)
                        | (MemoryTier::Tmem, MemoryTier::Sram) => {
                            acc.uses_tmem = true;
                            acc.sram_bytes = acc.sram_bytes.max(bytes);
                            acc.tmem_bytes = acc.tmem_bytes.max(bytes);
                        }
                        (MemoryTier::Reg, MemoryTier::Tmem)
                        | (MemoryTier::Tmem, MemoryTier::Reg) => {
                            acc.uses_tmem = true;
                            acc.tmem_bytes = acc.tmem_bytes.max(bytes);
                        }
                        _ => {}
                    }
                    // Warn if an unpacked float tensor derived from `UnpackT158` is spilled to SRAM/HBM.
                    if *to != MemoryTier::Reg
                        && ty.dtype.is_compute_capable()
                        && is_from_unpack(func, *src)
                    {
                        warnings.push(
                            Diagnostic::warning(
                                "W0303",
                                "unpacked `t1.58` tensor spilled out of `REG`",
                                inst.span,
                            )
                            .with_label(inst.span, "moves unpacked float data to SRAM/HBM")
                            .with_help(
                                "keep `t1.58` packed in HBM/SRAM and run `strata-opt` bit-unpack sinking",
                            ),
                        );
                    }
                }
            }
            Op::MatMul { lhs, rhs } => {
                let lhs_ty = val_tensor_ty(module, func, *lhs);
                let rhs_ty = val_tensor_ty(module, func, *rhs);
                if let (Some(l), Some(r)) = (lhs_ty, rhs_ty) {
                    let effective_dtype = if unpacked_source_dtype(module, func, *lhs)
                        == Some(DType::Fp4)
                        && unpacked_source_dtype(module, func, *rhs) == Some(DType::Fp4)
                    {
                        DType::Fp4
                    } else {
                        l.dtype
                    };
                    acc.primary_compute_dtype = Some(effective_dtype);
                    let rank = l.shape.rank();
                    let mut batch: u64 = 1;
                    for d in &l.shape.dims()[..rank - 2] {
                        batch = batch.saturating_mul(eval_dim(d, dim_env, func)?);
                    }
                    let m = eval_dim(&l.shape.dims()[rank - 2], dim_env, func)?;
                    let k = eval_dim(&l.shape.dims()[rank - 1], dim_env, func)?;
                    let n = eval_dim(&r.shape.dims()[rank - 1], dim_env, func)?;
                    let flops = 2_u64
                        .saturating_mul(batch)
                        .saturating_mul(m)
                        .saturating_mul(n)
                        .saturating_mul(k)
                        .saturating_mul(trip_mult);
                    acc.flops = acc.flops.saturating_add(flops);
                }
            }
            Op::Binary { .. } => {
                if let Some(ty) = res_ty {
                    acc.primary_compute_dtype.get_or_insert(ty.dtype);
                    let elems = tensor_elems(ty, dim_env, func)?;
                    acc.flops = acc.flops.saturating_add(elems.saturating_mul(trip_mult));
                }
            }
            Op::Unary { kind, .. } => {
                if let Some(ty) = res_ty {
                    acc.primary_compute_dtype.get_or_insert(ty.dtype);
                    let elems = tensor_elems(ty, dim_env, func)?;
                    let ops_per_elem: u64 = match kind {
                        UnaryOp::Neg | UnaryOp::Relu | UnaryOp::GtZero => 1,
                        UnaryOp::Exp
                        | UnaryOp::Log
                        | UnaryOp::Rsqrt
                        | UnaryOp::Sin
                        | UnaryOp::Cos
                        | UnaryOp::Tanh => 4,
                        UnaryOp::Silu => 5,
                        UnaryOp::Gelu => 8,
                    };
                    acc.flops = acc.flops.saturating_add(
                        elems.saturating_mul(ops_per_elem).saturating_mul(trip_mult),
                    );
                }
            }
            Op::Reduce { input, .. } => {
                if let Some(in_ty) = val_tensor_ty(module, func, *input) {
                    acc.primary_compute_dtype.get_or_insert(in_ty.dtype);
                    let elems = tensor_elems(in_ty, dim_env, func)?;
                    acc.flops = acc.flops.saturating_add(elems.saturating_mul(trip_mult));
                }
            }
            Op::ForLoop {
                start,
                end,
                step,
                body,
                ..
            } => {
                let s = eval_dim(start, dim_env, func)?;
                let e = eval_dim(end, dim_env, func)?;
                let st = eval_dim(step, dim_env, func)?.max(1);
                let iters = e.saturating_sub(s).div_ceil(st);
                walk_insts(
                    module,
                    func,
                    &body.insts,
                    dim_env,
                    trip_mult.saturating_mul(iters),
                    acc,
                    warnings,
                )?;
            }
            Op::Call {
                callee, dim_args, ..
            } => {
                if let Some(callee_fn) = module.functions.get(*callee) {
                    let mut callee_env = BTreeMap::new();
                    for (dp, da) in callee_fn.dim_params.iter().zip(dim_args) {
                        let resolved = eval_dim(da, dim_env, func)?;
                        callee_env.insert(dp.id, DimExpr::constant(resolved));
                    }
                    if let Some(centry) = callee_fn.blocks.get(BlockId(0)) {
                        walk_insts(
                            module,
                            callee_fn,
                            &centry.insts,
                            &callee_env,
                            trip_mult,
                            acc,
                            warnings,
                        )?;
                    }
                }
            }
            Op::GroupedMatMul { lhs, rhs } => {
                let lj = func
                    .values
                    .get(*lhs)
                    .and_then(|v| module.value_type_of(v.ty))
                    .and_then(strata_types::ValueType::as_jagged);
                let rty = val_tensor_ty(module, func, *rhs);
                if let (Some(j), Some(r)) = (lj, rty)
                    && let (Some(t_dim), Some(d_in_dim)) = (&j.num_tokens, &j.hidden_dim)
                {
                    acc.primary_compute_dtype = Some(j.dtype);
                    let t_val = eval_dim(t_dim, dim_env, func)?;
                    let k_val = eval_dim(&j.top_k, dim_env, func)?;
                    let d_in = eval_dim(d_in_dim, dim_env, func)?;
                    let d_out = eval_dim(&r.shape.dims()[2], dim_env, func)?;
                    // Zero-padding sparse MoE executes exactly 2 * (T * K) * D_in * D_out FLOPs.
                    let flops = 2_u64
                        .saturating_mul(t_val)
                        .saturating_mul(k_val)
                        .saturating_mul(d_in)
                        .saturating_mul(d_out)
                        .saturating_mul(trip_mult);
                    acc.flops = acc.flops.saturating_add(flops);
                }
            }
            Op::Collective {
                kind,
                input,
                world_size,
                ..
            } => {
                let w = u64::from((*world_size).max(1));
                if w > 1 {
                    let in_bytes = val_tensor_ty(module, func, *input)
                        .map(|t| tensor_bytes(t, dim_env, func))
                        .transpose()?
                        .unwrap_or(0);
                    let out_bytes = res_ty
                        .map(|t| tensor_bytes(t, dim_env, func))
                        .transpose()?
                        .unwrap_or(in_bytes);
                    // Ring/mesh collective bus bytes per rank:
                    // AllReduce = 2 * (W-1)/W * N; ReduceScatter/AllGather/AllToAll = (W-1)/W * max(in, out).
                    let bus_bytes = match kind {
                        strata_types::CollectiveOp::AllReduce => (2 * (w - 1) * in_bytes) / w,
                        strata_types::CollectiveOp::ReduceScatter => ((w - 1) * in_bytes) / w,
                        strata_types::CollectiveOp::AllGather => ((w - 1) * out_bytes) / w,
                        strata_types::CollectiveOp::AllToAll => ((w - 1) * in_bytes) / w,
                    };
                    acc.comm_bytes = acc
                        .comm_bytes
                        .saturating_add(bus_bytes.saturating_mul(trip_mult));
                }
            }
            Op::Fwht { block_size, .. } => {
                if let Some(ty) = res_ty {
                    let elems = tensor_elems(ty, dim_env, func)?;
                    let stages = u64::from((*block_size).trailing_zeros()).max(1);
                    // N * log2(B) butterfly adds/subs + N normalization multiplies.
                    let flops = elems
                        .saturating_mul(stages.saturating_add(1))
                        .saturating_mul(trip_mult);
                    acc.flops = acc.flops.saturating_add(flops);
                }
            }
            Op::ConstTensor { .. }
            | Op::Fill { .. }
            | Op::Broadcast { .. }
            | Op::Reshape { .. }
            | Op::Transpose { .. }
            | Op::Slice { .. }
            | Op::Concat { .. }
            | Op::Gather { .. }
            | Op::ScatterAdd { .. }
            | Op::Cast { .. }
            | Op::UnpackT158 { .. }
            | Op::PackT158 { .. }
            | Op::PackT158Layout { .. }
            | Op::UnpackSubByte { .. }
            | Op::PackSubByte { .. }
            | Op::RouteTopK { .. }
            | Op::JaggedGather { .. }
            | Op::GroupedMatMulGradW { .. }
            | Op::JaggedScatterAdd { .. }
            | Op::RouteTopKGrad { .. }
            | Op::JaggedFill { .. }
            | Op::MakeTuple { .. }
            | Op::TupleGet { .. } => {}
        }
    }
    Ok(())
}

fn is_from_unpack(func: &Function, vid: ValueId) -> bool {
    let Some(vdef) = func.values.get(vid) else {
        return false;
    };
    let strata_ir::ValueOrigin::Inst(iid) = vdef.origin else {
        return false;
    };
    matches!(
        func.insts.get(iid).map(|i| &i.op),
        Some(Op::UnpackT158 { .. } | Op::UnpackSubByte { .. })
    )
}

fn unpacked_source_dtype(module: &Module, func: &Function, vid: ValueId) -> Option<DType> {
    let vdef = func.values.get(vid)?;
    let strata_ir::ValueOrigin::Inst(iid) = vdef.origin else {
        return None;
    };
    match &func.insts.get(iid)?.op {
        Op::UnpackT158 { .. } => Some(DType::T1_58),
        Op::UnpackSubByte { input, .. } => Some(val_tensor_ty(module, func, *input)?.dtype),
        _ => None,
    }
}

fn val_tensor_ty<'m>(module: &'m Module, func: &Function, vid: ValueId) -> Option<&'m TensorType> {
    let tid = func.values.get(vid)?.ty;
    module.type_of(tid)
}

fn resolve_dim_env(
    func: &Function,
    dims: &BTreeMap<String, u64>,
) -> Result<BTreeMap<DimVarId, DimExpr>, RooflineError> {
    let mut env = BTreeMap::new();
    for dp in &func.dim_params {
        let Some(&val) = dims.get(&dp.name) else {
            return Err(RooflineError::UnresolvedDimension {
                function: func.name.clone(),
                dim: dp.name.clone(),
            });
        };
        env.insert(dp.id, DimExpr::constant(val));
    }
    Ok(env)
}

fn eval_dim(
    dim: &DimExpr,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    func: &Function,
) -> Result<u64, RooflineError> {
    dim.substitute(dim_env)
        .and_then(|d| d.as_const())
        .ok_or_else(|| RooflineError::UnresolvedDimension {
            function: func.name.clone(),
            dim: dim.format_with(&func.dim_params),
        })
}

fn tensor_elems(
    ty: &TensorType,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    func: &Function,
) -> Result<u64, RooflineError> {
    let mut prod: u64 = 1;
    for d in ty.shape.dims() {
        prod = prod.saturating_mul(eval_dim(d, dim_env, func)?);
    }
    Ok(prod)
}

fn tensor_bytes(
    ty: &TensorType,
    dim_env: &BTreeMap<DimVarId, DimExpr>,
    func: &Function,
) -> Result<u64, RooflineError> {
    Ok(ty.dtype.storage_bytes(tensor_elems(ty, dim_env, func)?))
}

/// M42 Distributed FSDP2 (`all_gather` prefetch) + ZeRO-2 (`reduce_scatter` drain)
/// communication-hiding roofline report for multi-GPU NVLink / PCIe clusters.
#[derive(Debug, Clone, PartialEq)]
pub struct CommOverlapReport {
    pub function: String,
    pub target: GpuTarget,
    pub world_size: u32,
    pub use_nvlink: bool,
    pub interconnect_bw_gb_s: f64,
    pub step_compute_us: f64,
    pub all_gather_bytes: u64,
    pub reduce_scatter_bytes: u64,
    pub total_comm_bytes: u64,
    pub comm_time_us: f64,
    pub hidden_comm_us: f64,
    pub exposed_comm_us: f64,
    pub comm_hidden_pct: f64,
    pub scaling_efficiency_pct: f64,
}

impl fmt::Display for CommOverlapReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let link = if self.use_nvlink {
            "NVLink"
        } else {
            "PCIe-Gen5"
        };
        writeln!(
            f,
            "Distributed FSDP2/ZeRO-2 Overlap Analysis: @{} on {}x {} ({link} {:.0} GB/s)",
            self.function, self.world_size, self.target, self.interconnect_bw_gb_s
        )?;
        writeln!(f, "  Fwd+Bwd Compute Time: {:.2} us", self.step_compute_us)?;
        writeln!(
            f,
            "  FSDP2 AllGather     : {} B (fwd + bwd prefetch)",
            self.all_gather_bytes
        )?;
        writeln!(
            f,
            "  ZeRO-2 ReduceScatter: {} B (async grad drain)",
            self.reduce_scatter_bytes
        )?;
        writeln!(
            f,
            "  Total Collective    : {:.2} us (hidden: {:.2} us = {:.1}%, exposed: {:.2} us)",
            self.comm_time_us, self.hidden_comm_us, self.comm_hidden_pct, self.exposed_comm_us
        )?;
        write!(
            f,
            "  Effective Scaling   : {:.1}% (overlapped step {:.2} us)",
            self.scaling_efficiency_pct,
            self.step_compute_us + self.exposed_comm_us
        )
    }
}

/// Model exact FSDP2 `all_gather` + ZeRO-2 `reduce_scatter` overlap against Fwd+Bwd compute
/// (`3x` forward FLOPs) on `world_size` GPUs over NVLink or PCIe.
///
/// Ring collective volume per step per rank:
/// - FSDP2 `all_gather` (fwd + bwd prefetch): `2 * ((W - 1) / W) * param_bytes`
/// - ZeRO-2 `reduce_scatter` (grad drain): `((W - 1) / W) * param_bytes`
///
/// When `report.comm_bytes_total > 0`, explicit IR collective traffic is added on top.
#[must_use]
pub fn analyze_distributed_overlap(
    report: &RooflineReport,
    profile: HardwareProfile,
    world_size: u32,
    use_nvlink: bool,
) -> CommOverlapReport {
    let w = world_size.max(1);
    let bw_gb_s = if use_nvlink {
        profile.nvlink_bw_gb_s
    } else {
        64.0 // PCIe Gen5 x16 unidirectional
    };
    // Full training step compute (Fwd + 2x Bwd = 3x forward FLOPs) at attainable roofline TFLOP/s.
    let eff_tflops = report.attainable_tflops.max(1e-6);
    let step_flops = (report.total_flops as f64) * 3.0;
    let step_compute_us = step_flops / (eff_tflops * 1_000_000.0);

    // Sharded parameter bytes approximated from HBM read footprint (weights + activations)
    // or explicit IR collective bytes when present.
    let param_bytes = if report.comm_bytes_total > 0 {
        report.comm_bytes_total
    } else {
        (report.hbm_bytes_read / 2).max(report.hbm_bytes_total / 3)
    };
    let ring_factor = if w > 1 {
        f64::from(w - 1) / f64::from(w)
    } else {
        0.0
    };
    let all_gather_bytes = (2.0 * ring_factor * (param_bytes as f64)).round() as u64;
    let reduce_scatter_bytes = (ring_factor * (param_bytes as f64)).round() as u64;
    let total_comm_bytes = all_gather_bytes.saturating_add(reduce_scatter_bytes);
    // Ring collectives achieve ~85% of bidirectional NVLink bus efficiency on real SXM fabrics.
    let eff_bus_gb_s = bw_gb_s * 0.85;
    let comm_time_us = (total_comm_bytes as f64) / (eff_bus_gb_s * 1_000.0);
    // Double-buffered layer-pipelined overlap hides up to 92% of compute window (leaving first
    // prefetch + final drain bubble = ~8% of single-layer time).
    let hideable_window = step_compute_us * 0.92;
    let hidden_comm_us = comm_time_us.min(hideable_window);
    let exposed_comm_us = (comm_time_us - hidden_comm_us).max(0.0);
    let comm_hidden_pct = if comm_time_us > 1e-9 {
        (hidden_comm_us / comm_time_us) * 100.0
    } else {
        100.0
    };
    let total_step_us = step_compute_us + exposed_comm_us;
    let scaling_efficiency_pct = if total_step_us > 1e-9 {
        (step_compute_us / total_step_us) * 100.0
    } else {
        100.0
    };

    CommOverlapReport {
        function: report.function.clone(),
        target: report.target,
        world_size: w,
        use_nvlink,
        interconnect_bw_gb_s: bw_gb_s,
        step_compute_us,
        all_gather_bytes,
        reduce_scatter_bytes,
        total_comm_bytes,
        comm_time_us,
        hidden_comm_us,
        exposed_comm_us,
        comm_hidden_pct,
        scaling_efficiency_pct,
    }
}
