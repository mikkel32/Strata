use std::fmt::{self, Write};

/// Execution phase inside a persistent `@step` / `@megakernel` training step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StageKind {
    Forward,
    Loss,
    Backward,
    OptimizerUpdate,
}

impl StageKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::Loss => "loss",
            Self::Backward => "backward",
            Self::OptimizerUpdate => "optimizer_update",
        }
    }
}

impl fmt::Display for StageKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Device synchronization primitive used between stages (never a host-CPU sync!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SyncKind {
    /// Block-local `bar.sync 0`.
    CtaBarrier,
    /// Cooperative device-wide atomic arrive/sense barrier (`atom.global.add` + `membar.gl`).
    GridAtomicBarrier,
    /// Hardware CUDA event dependency between compute stream and async collective comm stream.
    CommStreamWait,
}

impl fmt::Display for SyncKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CtaBarrier => f.write_str("cta.bar.sync"),
            Self::GridAtomicBarrier => f.write_str("grid.atomic_barrier"),
            Self::CommStreamWait => f.write_str("stream.event_wait"),
        }
    }
}

/// One tile work unit placed in the persistent CTA work queue (with M42 SM-pinned L2 cache affinity).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkQueueTile {
    pub stage: StageKind,
    pub task_id: u32,
    pub op_label: String,
    pub tile_m: u32,
    pub tile_n: u32,
    pub sram_bytes: u64,
    pub hbm_bytes: u64,
    /// Target SM partition (`0..target_sms`) so consecutive dependent layers keep residuals hot in L2.
    pub affinity_sm: u32,
    /// L2 residual residency group shared across dependent layers on the same SM queue.
    pub l2_group_id: u32,
    /// Multi-layer DAG depth index.
    pub layer_idx: u32,
    /// Acyclic producer `task_id` dependencies enforced via `.gpu` acquire-release scoreboard.
    pub deps: Vec<u32>,
}

/// Exhaustively matched `SchedIR` instructions inside a persistent megakernel schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedOp {
    /// Atomically pop the next work tile from the persistent device work queue.
    ClaimWorkTile { queue_id: u32, stage: StageKind },
    /// M42 SM-pinned L2-affinity private queue pop (zero global queue atomic contention!).
    ClaimAffinityQueue {
        sm_id: u32,
        l2_group_id: u32,
        stage: StageKind,
    },
    /// Hardware `.gpu` acquire spin-wait on producer task scoreboard slot.
    ScoreboardWait { dep_task_id: u32 },
    /// Hardware `.gpu` release store marking task completion on scoreboard slot.
    ScoreboardSignal { task_id: u32 },
    /// Execute a fused tile stage (forward, loss, backward, or optimizer parameter update).
    ExecuteStage {
        stage: StageKind,
        op_count: usize,
        sram_bytes: u64,
        flops: u64,
    },
    /// Monotonic device-wide synchronization point between dependent stages.
    GridBarrier { barrier_id: u32, sync: SyncKind },
    /// Overlapped asynchronous multi-GPU collective launched on dedicated NCCL `comm_stream`.
    CollectiveAsync {
        kind: strata_types::CollectiveOp,
        axis: usize,
        world_size: u32,
        comm_bytes: u64,
        stream_id: u32,
    },
    /// Explicit invariant marker certifying zero mid-step host-CPU synchronization.
    ZeroHostSyncMarker,
}

/// Persistent `@step` megakernel schedule fusing forward, loss, backward VJP, and optimizer update
/// into a single device launch with work-queue tile dispatch and zero host synchronization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedKernel {
    pub name: String,
    pub target_sms: u32,
    pub persistent_ctas: u32,
    pub vram_cap_bytes: Option<u64>,
    pub peak_saved_hbm_bytes: u64,
    pub peak_sram_bytes: u64,
    pub rematerialized_ops: usize,
    pub zero_host_sync: bool,
    pub stages: Vec<StageKind>,
    pub work_queue: Vec<WorkQueueTile>,
    pub ops: Vec<SchedOp>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedModule {
    pub kernels: Vec<SchedKernel>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedVerifyError {
    pub kernel: String,
    pub message: String,
}

impl fmt::Display for SchedVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SchedIR verify error in `@{}`: {}",
            self.kernel, self.message
        )
    }
}

impl std::error::Error for SchedVerifyError {}

/// Strictly verify every `SchedIR` megakernel invariant:
/// 1. Persistent CTA grid and non-empty work queue.
/// 2. Zero mid-step host-CPU synchronization (`zero_host_sync == true` + marker present).
/// 3. Deadlock-free monotonic grid barrier ordering (`Forward -> Loss -> Barrier -> Backward -> Barrier -> OptimizerUpdate`).
/// 4. Static VRAM cap compliance (`peak_saved_hbm_bytes <= vram_cap_bytes`) and per-SM SRAM bounds.
pub fn verify_sched_module(
    module: &SchedModule,
    max_sram_bytes: Option<u64>,
) -> Result<(), Vec<SchedVerifyError>> {
    let mut errors = Vec::new();
    for k in &module.kernels {
        let mut err = |msg: String| {
            errors.push(SchedVerifyError {
                kernel: k.name.clone(),
                message: msg,
            });
        };

        if k.persistent_ctas == 0 || k.target_sms == 0 {
            err("persistent_ctas and target_sms must be >= 1".to_owned());
        }
        if !k.zero_host_sync {
            err("persistent @step megakernel must guarantee zero_host_sync == true".to_owned());
        }
        if k.work_queue.is_empty() {
            err("megakernel work_queue cannot be empty".to_owned());
        }
        // Verify M42 SM-pinned L2-affinity queue bounds and strict acyclic dependency ordering.
        let mut known_tasks = std::collections::BTreeSet::new();
        for tile in &k.work_queue {
            if k.target_sms > 0 && tile.affinity_sm >= k.target_sms {
                err(format!(
                    "tile#{} affinity_sm ({}) out of range for target_sms ({})",
                    tile.task_id, tile.affinity_sm, k.target_sms
                ));
            }
            if !known_tasks.insert(tile.task_id) {
                err(format!(
                    "duplicate task_id {} in megakernel work_queue",
                    tile.task_id
                ));
            }
            for &dep in &tile.deps {
                if dep >= tile.task_id || !known_tasks.contains(&dep) {
                    err(format!(
                        "tile#{} has non-acyclic or forward scoreboard dependency on tile#{dep}",
                        tile.task_id
                    ));
                }
            }
        }
        if let Some(cap) = k.vram_cap_bytes
            && k.peak_saved_hbm_bytes > cap
        {
            err(format!(
                "saved activation HBM ({} B) exceeds @step vram_cap ({cap} B)",
                k.peak_saved_hbm_bytes
            ));
        }
        if let Some(sram_limit) = max_sram_bytes
            && k.peak_sram_bytes > sram_limit
        {
            err(format!(
                "peak SRAM ({} B) exceeds target SM SRAM capacity ({sram_limit} B)",
                k.peak_sram_bytes
            ));
        }

        // Verify monotonic barrier IDs, stage ordering, and zero-host-sync marker.
        let mut last_barrier: Option<u32> = None;
        let mut seen_marker = false;
        let mut fwd_synced = false;
        let mut bwd_synced = false;
        let mut seen_fwd = false;
        let mut seen_bwd = false;

        for op in &k.ops {
            match op {
                SchedOp::ClaimWorkTile { .. } => {}
                SchedOp::ClaimAffinityQueue { sm_id, .. } => {
                    if k.target_sms > 0 && *sm_id >= k.target_sms {
                        err(format!(
                            "ClaimAffinityQueue sm_id ({sm_id}) exceeds target_sms ({})",
                            k.target_sms
                        ));
                    }
                }
                SchedOp::ScoreboardWait { dep_task_id } => {
                    if !known_tasks.contains(dep_task_id) {
                        err(format!(
                            "ScoreboardWait references unknown producer task_id {dep_task_id}"
                        ));
                    }
                }
                SchedOp::ScoreboardSignal { task_id } => {
                    if !known_tasks.contains(task_id) {
                        err(format!(
                            "ScoreboardSignal references unknown task_id {task_id}"
                        ));
                    }
                }
                SchedOp::ExecuteStage {
                    stage, sram_bytes, ..
                } => {
                    if let Some(limit) = max_sram_bytes
                        && *sram_bytes > limit
                    {
                        err(format!(
                            "stage `{stage}` SRAM ({sram_bytes} B) exceeds limit ({limit} B)"
                        ));
                    }
                    match stage {
                        StageKind::Forward | StageKind::Loss => {
                            seen_fwd = true;
                        }
                        StageKind::Backward => {
                            if seen_fwd && !fwd_synced {
                                err(
                                    "Backward stage started without preceding GridAtomicBarrier after Forward/Loss"
                                        .to_owned(),
                                );
                            }
                            seen_bwd = true;
                        }
                        StageKind::OptimizerUpdate => {
                            if seen_bwd && !bwd_synced {
                                err(
                                    "OptimizerUpdate stage started without preceding GridAtomicBarrier after Backward"
                                        .to_owned(),
                                );
                            }
                        }
                    }
                }
                SchedOp::GridBarrier { barrier_id, sync } => {
                    if let Some(prev) = last_barrier
                        && *barrier_id <= prev
                    {
                        err(format!(
                            "GridBarrier IDs must be strictly monotonic (saw {barrier_id} after {prev}) to prevent sense-flag deadlock"
                        ));
                    }
                    last_barrier = Some(*barrier_id);
                    if *sync == SyncKind::GridAtomicBarrier {
                        if seen_fwd {
                            fwd_synced = true;
                        }
                        if seen_bwd {
                            bwd_synced = true;
                        }
                    }
                }
                SchedOp::CollectiveAsync {
                    world_size,
                    stream_id,
                    ..
                } => {
                    if *world_size == 0 {
                        err("CollectiveAsync requires world_size >= 1".to_owned());
                    }
                    if *stream_id == 0 {
                        err(
                            "CollectiveAsync must run on dedicated non-zero comm stream for compute/comm overlap"
                                .to_owned(),
                        );
                    }
                }
                SchedOp::ZeroHostSyncMarker => {
                    seen_marker = true;
                }
            }
        }
        if !seen_marker {
            err("missing ZeroHostSyncMarker in persistent megakernel schedule".to_owned());
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Deterministically print a verified `SchedIR` module.
#[must_use]
pub fn print_sched_module(module: &SchedModule) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "sched_module {{");
    for k in &module.kernels {
        let cap_str = k
            .vram_cap_bytes
            .map_or_else(|| "none".to_owned(), |c| format!("{c}B"));
        let _ = writeln!(
            out,
            "  @megakernel @{} (persistent_ctas={}, sms={}, vram_cap={}, saved_hbm={}B, remat_ops={}, peak_sram={}B, zero_host_sync={}) {{",
            k.name,
            k.persistent_ctas,
            k.target_sms,
            cap_str,
            k.peak_saved_hbm_bytes,
            k.rematerialized_ops,
            k.peak_sram_bytes,
            k.zero_host_sync
        );
        let _ = writeln!(out, "    work_queue ({} tiles):", k.work_queue.len());
        for t in &k.work_queue {
            let _ = writeln!(
                out,
                "      tile#{}: stage={} op={} [{}x{}] sm={} l2_grp={} layer={} deps={:?} sram={}B hbm={}B",
                t.task_id,
                t.stage,
                t.op_label,
                t.tile_m,
                t.tile_n,
                t.affinity_sm,
                t.l2_group_id,
                t.layer_idx,
                t.deps,
                t.sram_bytes,
                t.hbm_bytes
            );
        }
        let _ = writeln!(out, "    schedule:");
        for op in &k.ops {
            match op {
                SchedOp::ClaimWorkTile { queue_id, stage } => {
                    let _ = writeln!(out, "      claim_tile queue={queue_id} stage={stage}");
                }
                SchedOp::ClaimAffinityQueue {
                    sm_id,
                    l2_group_id,
                    stage,
                } => {
                    let _ = writeln!(
                        out,
                        "      claim_l2_queue sm={sm_id} l2_grp={l2_group_id} stage={stage}"
                    );
                }
                SchedOp::ScoreboardWait { dep_task_id } => {
                    let _ = writeln!(out, "      scoreboard.acquire_wait task#{dep_task_id}");
                }
                SchedOp::ScoreboardSignal { task_id } => {
                    let _ = writeln!(out, "      scoreboard.release_signal task#{task_id}");
                }
                SchedOp::ExecuteStage {
                    stage,
                    op_count,
                    sram_bytes,
                    flops,
                } => {
                    let _ = writeln!(
                        out,
                        "      exec_stage {stage} (ops={op_count}, sram={sram_bytes}B, flops={flops})"
                    );
                }
                SchedOp::GridBarrier { barrier_id, sync } => {
                    let _ = writeln!(out, "      {sync} #{barrier_id}");
                }
                SchedOp::CollectiveAsync {
                    kind,
                    axis,
                    world_size,
                    comm_bytes,
                    stream_id,
                } => {
                    let _ = writeln!(
                        out,
                        "      async_collective {kind} (axis={axis}, world_size={world_size}, bytes={comm_bytes}B, comm_stream={stream_id})"
                    );
                }
                SchedOp::ZeroHostSyncMarker => {
                    let _ = writeln!(out, "      assert.zero_host_sync");
                }
            }
        }
        let _ = writeln!(out, "  }}");
    }
    let _ = writeln!(out, "}}");
    out
}
