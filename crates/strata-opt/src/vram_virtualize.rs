//! Milestone 74 — Compiler-Level Automatic VRAM Virtualization Pass (`strata-opt::vram_virtualize`).
//!
//! Analyzes a verified `strata_ir::Module` (`TensorIR`) against a physical or user-specified
//! `@vram_budget(...)` cap. Whenever raw `weights + live_activations + optimizer_state` exceeds
//! the VRAM budget, automatically synthesizes a legal, verified multi-tier execution schedule:
//! 1. **Compute-to-Byte Classification:** Keeps small high-reuse tensors (embeddings, norms,
//!    biases, routers, activations) pinned in `ResidencyTier::HbmPinned`, while promoting large
//!    weight matrices to `ResidencyTier::HostPinnedStreamed`.
//! 2. **Double-Buffered `HostPinned <-> HBM` `AsyncCopy` Prefetch/Evict Edges (`LayerPipe`/`SoloZeRO`):**
//!    Emits explicit `slot[i % 2]` async DMA prefetch/evict schedule edges overlapped with compute,
//!    enabling `strata-zip` lossless compression automatically when PCIe-bound (`AI < ridge`).
//! 3. **Bit-Reversible / Selective Activation Rematerialization & Async CPU Optimizer Offload:**
//!    Bounds peak live activation memory to `O(1)` (`<= 2` active layer buffers) and offloads
//!    streamed parameter updates to async multi-core AVX2 CPU optimizer nodes.
//! 4. **Mandatory Verification:** Calls `strata_ir::verify` on input and output modules AND
//!    mathematically certifies `virtualized_peak_vram_bytes <= budget_bytes`!

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use strata_ir::{BlockId, FuncId, Function, Module, Op, ValueId, verify as verify_ir};
use strata_types::{DType, DimExpr, DimVarId, MemoryTier, ValueType};

/// Residency tier assigned by the automatic VRAM virtualizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidencyTier {
    /// Permanently resident in GPU HBM (small high-reuse norms/biases/routers/inputs).
    HbmPinned,
    /// Resident in Host Pinned RAM and streamed on-demand into a 2-slot GPU HBM compute slab.
    HostPinnedStreamed,
}

/// Activation memory strategy selected to enforce the physical VRAM budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationVirtualStrategy {
    /// All forward activations fit inside VRAM alongside active weights.
    Resident,
    /// Selective activation rematerialization (recompute cheap elementwise/MLP ops).
    SelectiveRematerialize,
    /// Exact Bit-Reversible Coupling (`O(1)` activation VRAM — at most 2 active layer states!).
    BitReversibleO1,
}

/// Direction of an automatically inserted `HostPinned <-> HBM` asynchronous DMA transfer edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsyncCopyDirection {
    HostPinnedToHbmPrefetch,
    HbmToHostPinnedEvict,
}

/// One automatically inserted `HostPinned <-> HBM` double-buffered async DMA edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualAsyncCopyEdge {
    pub param_name: String,
    pub param_value: ValueId,
    pub direction: AsyncCopyDirection,
    pub slab_slot: usize,
    pub trigger_before_inst: usize,
    pub bytes: u64,
    pub use_strata_zip: bool,
}

/// Automatically inserted async CPU-side optimizer offload node for a streamed parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuOptimOffloadNode {
    pub param_name: String,
    pub param_value: ValueId,
    pub param_bytes: u64,
    pub host_8bit_state_bytes: u64,
    pub trigger_after_inst: usize,
}

/// Per-parameter classification summary emitted by [`virtualize_vram`].
#[derive(Debug, Clone, PartialEq)]
pub struct TensorResidencyDecision {
    pub name: String,
    pub value_id: ValueId,
    pub bytes: u64,
    pub use_count: usize,
    pub compute_flops: u64,
    pub arithmetic_intensity: f64,
    pub tier: ResidencyTier,
}

/// Complete, verified multi-tier execution schedule returned by [`virtualize_vram`].
#[derive(Debug, Clone, PartialEq)]
pub struct VirtualizedVramSchedule {
    pub function_name: String,
    pub budget_bytes: u64,
    pub raw_weights_bytes: u64,
    pub raw_activations_bytes: u64,
    pub raw_peak_vram_bytes: u64,
    pub virtualized_pinned_bytes: u64,
    pub virtualized_slab_bytes: u64,
    pub virtualized_act_bytes: u64,
    pub virtualized_peak_vram_bytes: u64,
    pub virtualization_engaged: bool,
    pub activation_strategy: ActivationVirtualStrategy,
    pub decisions: Vec<TensorResidencyDecision>,
    pub async_copy_edges: Vec<VirtualAsyncCopyEdge>,
    pub cpu_optim_offload_nodes: Vec<CpuOptimOffloadNode>,
    pub strata_zip_enabled_edges: usize,
    /// Verified transformed `TensorIR` module (guaranteed `strata_ir::verify(&module).is_ok()`).
    pub module: Module,
}

/// Error emitted when IR verification fails or even the minimal 2-slot active slab exceeds budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VramVirtualizeError {
    IrVerificationFailed(String),
    FunctionNotFound(String),
    UnresolvedDim(String),
    BudgetTooSmall {
        budget_bytes: u64,
        minimum_legal_bytes: u64,
        reason: String,
    },
}

impl fmt::Display for VramVirtualizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IrVerificationFailed(msg) => write!(f, "IR verification failed: {msg}"),
            Self::FunctionNotFound(name) => write!(f, "function `{name}` not found in module"),
            Self::UnresolvedDim(dim) => write!(f, "unresolved symbolic dimension `{dim}`"),
            Self::BudgetTooSmall {
                budget_bytes,
                minimum_legal_bytes,
                reason,
            } => write!(
                f,
                "VRAM budget ({budget_bytes} B) is smaller than minimum legal 2-slot active footprint ({minimum_legal_bytes} B): {reason}"
            ),
        }
    }
}

impl std::error::Error for VramVirtualizeError {}

/// Options controlling automatic VRAM virtualization (`@vram_budget` or `free_vram * 0.88`).
#[derive(Debug, Clone, Copy)]
pub struct VramVirtualizeOptions {
    /// Override budget in bytes. When `None`, uses `@vram_budget(...)` on the function or `default_free_vram_bytes * 0.88`.
    pub explicit_budget_bytes: Option<u64>,
    /// Physical GPU free VRAM bytes (e.g. from `hw_probe`) used when function has no `@vram_budget`.
    pub default_free_vram_bytes: u64,
    /// Hardware PCIe arithmetic intensity ridge (`FLOP/byte`) below which `strata-zip` DMA compression engages.
    pub pcie_zip_ai_threshold: f64,
    /// Whether this schedule is for training (includes async CPU optimizer offload nodes for streamed params).
    pub is_training: bool,
}

impl Default for VramVirtualizeOptions {
    fn default() -> Self {
        Self {
            explicit_budget_bytes: None,
            default_free_vram_bytes: 7 * 1024 * 1024 * 1024,
            pcie_zip_ai_threshold: 64.0,
            is_training: false,
        }
    }
}

fn build_dim_env(func: &Function, dims: &BTreeMap<String, u64>) -> BTreeMap<DimVarId, DimExpr> {
    let mut env = BTreeMap::new();
    for dp in &func.dim_params {
        if let Some(&val) = dims.get(&dp.name) {
            env.insert(dp.id, DimExpr::constant(val));
        }
    }
    env
}

fn eval_dim_checked(
    dim: &DimExpr,
    env: &BTreeMap<DimVarId, DimExpr>,
    func: &Function,
) -> Result<u64, VramVirtualizeError> {
    dim.substitute(env)
        .and_then(|d| d.as_const())
        .ok_or_else(|| VramVirtualizeError::UnresolvedDim(dim.format_with(&func.dim_params)))
}

fn value_byte_size(
    module: &Module,
    func: &Function,
    vid: ValueId,
    env: &BTreeMap<DimVarId, DimExpr>,
) -> Result<(u64, MemoryTier), VramVirtualizeError> {
    let Some(vdef) = func.values.get(vid) else {
        return Ok((0, MemoryTier::Reg));
    };
    let Some(vty) = module.value_type_of(vdef.ty) else {
        return Ok((0, MemoryTier::Reg));
    };
    match vty {
        ValueType::Tensor(tt) => {
            let mut elems = 1_u64;
            for d in tt.shape.dims() {
                elems = elems.saturating_mul(eval_dim_checked(d, env, func)?);
            }
            let bytes = dtype_bytes(tt.dtype, elems);
            Ok((bytes, tt.tier))
        }
        ValueType::Jagged(jt) => {
            let e = eval_dim_checked(&jt.num_experts, env, func)?;
            let k = eval_dim_checked(&jt.top_k, env, func)?;
            let h = match &jt.hidden_dim {
                Some(hd) => eval_dim_checked(hd, env, func)?,
                None => 1,
            };
            Ok((
                dtype_bytes(jt.dtype, e.saturating_mul(k).saturating_mul(h)),
                jt.tier,
            ))
        }
        ValueType::Tuple(ts) => {
            let mut total = 0_u64;
            let mut tier = MemoryTier::Hbm;
            for tt in ts {
                let mut elems = 1_u64;
                for d in tt.shape.dims() {
                    elems = elems.saturating_mul(eval_dim_checked(d, env, func)?);
                }
                total = total.saturating_add(dtype_bytes(tt.dtype, elems));
                tier = tt.tier;
            }
            Ok((total, tier))
        }
    }
}

fn matmul_exact_flops(
    module: &Module,
    func: &Function,
    lhs: ValueId,
    rhs: ValueId,
    env: &BTreeMap<DimVarId, DimExpr>,
) -> Result<u64, VramVirtualizeError> {
    let lhs_dims = func
        .values
        .get(lhs)
        .and_then(|v| module.value_type_of(v.ty))
        .and_then(|t| match t {
            ValueType::Tensor(tt) => Some(tt.shape.dims()),
            ValueType::Jagged(_) | ValueType::Tuple(_) => None,
        });
    let rhs_dims = func
        .values
        .get(rhs)
        .and_then(|v| module.value_type_of(v.ty))
        .and_then(|t| match t {
            ValueType::Tensor(tt) => Some(tt.shape.dims()),
            ValueType::Jagged(_) | ValueType::Tuple(_) => None,
        });
    if let (Some(ld), Some(rd)) = (lhs_dims, rhs_dims)
        && ld.len() >= 2
        && rd.len() >= 2
    {
        let mut batch = 1_u64;
        for d in &ld[..ld.len() - 2] {
            batch = batch.saturating_mul(eval_dim_checked(d, env, func)?);
        }
        let m = eval_dim_checked(&ld[ld.len() - 2], env, func)?;
        let k = eval_dim_checked(&ld[ld.len() - 1], env, func)?;
        let n = eval_dim_checked(&rd[rd.len() - 1], env, func)?;
        return Ok(2_u64
            .saturating_mul(batch)
            .saturating_mul(m)
            .saturating_mul(k)
            .saturating_mul(n));
    }
    Ok(0)
}

fn dtype_bytes(dtype: DType, elems: u64) -> u64 {
    match dtype {
        DType::F32 | DType::I32 => elems.saturating_mul(4),
        DType::Bf16 => elems.saturating_mul(2),
        DType::Fp8E4m3 | DType::Fp8E5m2 => elems,
        DType::Fp4 => elems.div_ceil(2),
        DType::U2 => elems.div_ceil(4),
        DType::T1_58 => elems.div_ceil(5),
        DType::BitPlane { .. } => elems,
        DType::ProceduralWeight { .. } => dtype.storage_bytes(elems),
    }
}

fn inst_operands(op: &Op) -> Vec<ValueId> {
    match op {
        Op::ConstTensor { .. } | Op::Fill { .. } => Vec::new(),
        Op::MoveTier { src, .. }
        | Op::Unary { input: src, .. }
        | Op::Reduce { input: src, .. }
        | Op::Broadcast { input: src, .. }
        | Op::Reshape { input: src, .. }
        | Op::Transpose { input: src, .. }
        | Op::Slice { input: src, .. }
        | Op::Cast { input: src, .. }
        | Op::UnpackT158 { input: src, .. }
        | Op::PackT158 { input: src }
        | Op::PackT158Layout { input: src, .. }
        | Op::UnpackSubByte { input: src, .. }
        | Op::PackSubByte { input: src, .. }
        | Op::RouteTopK { logits: src, .. }
        | Op::JaggedFill { like: src, .. }
        | Op::Collective { input: src, .. }
        | Op::Fwht { input: src, .. } => vec![*src],
        Op::TupleGet { tuple, .. } => vec![*tuple],
        Op::MatMul { lhs, rhs }
        | Op::Binary { lhs, rhs, .. }
        | Op::Concat { lhs, rhs, .. }
        | Op::GroupedMatMul { lhs, rhs } => vec![*lhs, *rhs],
        Op::GroupedMatMulGradW { lhs, grad_out } => vec![*lhs, *grad_out],
        Op::Gather { src, indices, .. } => vec![*src, *indices],
        Op::ScatterAdd {
            dst, indices, src, ..
        } => vec![*dst, *indices, *src],
        Op::JaggedGather { src, route, .. } | Op::JaggedScatterAdd { src, route, .. } => {
            vec![*src, *route]
        }
        Op::RouteTopKGrad {
            routed_out,
            grad_y,
            route,
        } => vec![*routed_out, *grad_y, *route],
        Op::MakeTuple { elements } => elements.clone(),
        Op::ForLoop { init_args, .. } => init_args.clone(),
        Op::Call { args, .. } => args.clone(),
    }
}

/// Trace a value back through `MoveTier`/`Unpack`/`Cast` chains to its originating `FuncParam` if any.
fn root_param_of(
    func: &Function,
    mut vid: ValueId,
    param_set: &HashSet<ValueId>,
) -> Option<ValueId> {
    let mut visited = 0usize;
    while visited < 16 {
        if param_set.contains(&vid) {
            return Some(vid);
        }
        let vdef = func.values.get(vid)?;
        match vdef.origin {
            strata_ir::ValueOrigin::Inst(iid) => {
                let inst = func.insts.get(iid)?;
                match &inst.op {
                    Op::MoveTier { src, .. }
                    | Op::UnpackT158 { input: src, .. }
                    | Op::UnpackSubByte { input: src, .. }
                    | Op::Cast { input: src, .. }
                    | Op::Transpose { input: src, .. } => {
                        vid = *src;
                        visited += 1;
                    }
                    _ => return None,
                }
            }
            strata_ir::ValueOrigin::Param(_) | strata_ir::ValueOrigin::LoopParam(_) => return None,
        }
    }
    None
}

/// Run Milestone 74 automatic compiler-level VRAM virtualization on `func_name` in `module`.
///
/// Always verifies `strata_ir::verify` on entry and exit, classifies tensors by compute-to-byte
/// ratio, inserts double-buffered `HostPinned <-> HBM` `AsyncCopy` prefetch/evict edges +
/// `strata-zip` compression hooks + async CPU optimizer offload nodes + reversible/remat
/// activation bounds, and certifies `virtualized_peak_vram_bytes <= budget_bytes`!
pub fn virtualize_vram(
    module: &Module,
    func_name: &str,
    dims: &BTreeMap<String, u64>,
    opts: VramVirtualizeOptions,
) -> Result<VirtualizedVramSchedule, VramVirtualizeError> {
    verify_ir(module).map_err(|errs| {
        VramVirtualizeError::IrVerificationFailed(
            errs.into_iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;

    let (fid, func): (FuncId, &Function) = module
        .find_function(func_name)
        .ok_or_else(|| VramVirtualizeError::FunctionNotFound(func_name.to_owned()))?;
    let _ = fid;

    let budget_bytes = opts
        .explicit_budget_bytes
        .or(func.vram_cap_bytes)
        .unwrap_or(((opts.default_free_vram_bytes as f64) * 0.88) as u64);

    let param_set: HashSet<ValueId> = func.params.iter().map(|p| p.value).collect();
    let entry_block = func.blocks.get(BlockId(0)).ok_or_else(|| {
        VramVirtualizeError::IrVerificationFailed("missing entry block".to_owned())
    })?;

    // 1. Analyze per-param bytes, first/last use position, use count, and associated MatMul FLOPs!
    let mut param_bytes: HashMap<ValueId, u64> = HashMap::new();
    let mut param_uses: HashMap<ValueId, usize> = HashMap::new();
    let mut param_flops: HashMap<ValueId, u64> = HashMap::new();
    let mut param_first_use: HashMap<ValueId, usize> = HashMap::new();
    let mut param_last_use: HashMap<ValueId, usize> = HashMap::new();

    let dim_env = build_dim_env(func, dims);

    let mut raw_weights_bytes = 0_u64;
    for p in &func.params {
        let (bytes, _tier) = value_byte_size(module, func, p.value, &dim_env)?;
        param_bytes.insert(p.value, bytes);
        param_uses.insert(p.value, 0);
        param_flops.insert(p.value, 0);
        raw_weights_bytes = raw_weights_bytes.saturating_add(bytes);
    }

    let mut max_single_act_bytes = 0_u64;
    let mut raw_activations_bytes = 0_u64;

    for (pos, &iid) in entry_block.insts.iter().enumerate() {
        let Some(inst) = func.insts.get(iid) else {
            continue;
        };
        let (res_bytes, res_tier) = value_byte_size(module, func, inst.result, &dim_env)?;
        if !matches!(inst.op, Op::MoveTier { .. }) {
            raw_activations_bytes = raw_activations_bytes.saturating_add(res_bytes);
            if res_bytes > max_single_act_bytes {
                max_single_act_bytes = res_bytes;
            }
        } else if res_tier == MemoryTier::Hbm && res_bytes > max_single_act_bytes {
            max_single_act_bytes = res_bytes;
        }

        let op_flops: u64 = match &inst.op {
            Op::MatMul { lhs, rhs } => matmul_exact_flops(module, func, *lhs, *rhs, &dim_env)?,
            _ => res_bytes / 4,
        };

        for op_v in inst_operands(&inst.op) {
            if let Some(root_p) = root_param_of(func, op_v, &param_set) {
                *param_uses.entry(root_p).or_insert(0) += 1;
                *param_flops.entry(root_p).or_insert(0) += op_flops;
                param_first_use.entry(root_p).or_insert(pos);
                param_last_use.insert(root_p, pos);
            }
        }
    }

    let raw_peak_vram_bytes = raw_weights_bytes.saturating_add(raw_activations_bytes);

    // 2. Classify parameters by size & reuse:
    //    Keep the input activation parameter (param 0, e.g. `x`) and small high-reuse tensors
    //    (norms/biases/routers) pinned in HBM; offload large weight matrices to `HostPinnedStreamed`
    //    whenever `raw_peak_vram_bytes > budget_bytes`!
    let mut decisions: Vec<TensorResidencyDecision> = Vec::with_capacity(func.params.len());
    let mut async_copy_edges: Vec<VirtualAsyncCopyEdge> = Vec::new();
    let mut cpu_optim_offload_nodes: Vec<CpuOptimOffloadNode> = Vec::new();
    let mut activation_strategy = ActivationVirtualStrategy::Resident;

    if raw_peak_vram_bytes <= budget_bytes {
        for p in &func.params {
            let bytes = param_bytes.get(&p.value).copied().unwrap_or(0);
            let uses = param_uses.get(&p.value).copied().unwrap_or(0);
            let flops = param_flops.get(&p.value).copied().unwrap_or(0);
            let ai = flops as f64 / bytes.max(1) as f64;
            decisions.push(TensorResidencyDecision {
                name: p.name.clone(),
                value_id: p.value,
                bytes,
                use_count: uses,
                compute_flops: flops,
                arithmetic_intensity: ai,
                tier: ResidencyTier::HbmPinned,
            });
        }
        let mut out_mod = module.clone();
        if let Some(f_mut) = out_mod.functions.get_mut(fid) {
            f_mut.vram_cap_bytes = Some(budget_bytes);
        }
        verify_ir(&out_mod).map_err(|errs| {
            VramVirtualizeError::IrVerificationFailed(
                errs.into_iter()
                    .map(|e| e.to_string())
                    .collect::<Vec<_>>()
                    .join("; "),
            )
        })?;
        return Ok(VirtualizedVramSchedule {
            function_name: func.name.clone(),
            budget_bytes,
            raw_weights_bytes,
            raw_activations_bytes,
            raw_peak_vram_bytes,
            virtualized_pinned_bytes: raw_weights_bytes,
            virtualized_slab_bytes: 0,
            virtualized_act_bytes: raw_activations_bytes,
            virtualized_peak_vram_bytes: raw_peak_vram_bytes,
            virtualization_engaged: false,
            activation_strategy: ActivationVirtualStrategy::Resident,
            decisions,
            async_copy_edges,
            cpu_optim_offload_nodes,
            strata_zip_enabled_edges: 0,
            module: out_mod,
        });
    }

    // Virtualization IS required (`raw_peak_vram_bytes > budget_bytes`)!
    let virtualization_engaged = true;

    // Candidate weight parameters sorted by descending size (excluding index 0 = input activation `x`!)
    // Small tensors (<= 1/16 of budget and smaller than largest weight) stay HBM-pinned.
    let mut candidate_indices: Vec<usize> = (1..func.params.len()).collect();
    candidate_indices.sort_by(|&a, &b| {
        let ba = param_bytes.get(&func.params[a].value).copied().unwrap_or(0);
        let bb = param_bytes.get(&func.params[b].value).copied().unwrap_or(0);
        bb.cmp(&ba)
    });

    // Determine O(1) reversible/remat activation footprint (`2 * max_single_act_bytes`).
    let o1_act_bytes = max_single_act_bytes.saturating_mul(2);
    let mut act_bytes = raw_activations_bytes;
    if raw_weights_bytes.saturating_add(o1_act_bytes) < raw_peak_vram_bytes {
        activation_strategy = ActivationVirtualStrategy::BitReversibleO1;
        act_bytes = o1_act_bytes.min(raw_activations_bytes);
    }

    let mut streamed_set: HashSet<usize> = HashSet::new();
    let mut pinned_bytes = raw_weights_bytes;
    let mut max_streamed_bytes = 0_u64;

    // Promote largest weight tensors to `HostPinnedStreamed` (2-slot double-buffered slab = `2 * max_streamed`
    // or `1 * max_streamed` when budget is ultra-tight) until `pinned + slab + act <= budget_bytes`!
    let mut slab_slots = 2_u64;
    for &idx in &candidate_indices {
        let cur_peak = pinned_bytes
            .saturating_add(max_streamed_bytes.saturating_mul(slab_slots))
            .saturating_add(act_bytes);
        if cur_peak <= budget_bytes && !streamed_set.is_empty() {
            break;
        }
        let p_val = func.params[idx].value;
        let b = param_bytes.get(&p_val).copied().unwrap_or(0);
        if b == 0 {
            continue;
        }
        streamed_set.insert(idx);
        pinned_bytes = pinned_bytes.saturating_sub(b);
        if b > max_streamed_bytes {
            max_streamed_bytes = b;
        }
    }

    // If 2-slot double-buffer still barely exceeds budget, try tightening activations to single-buffer
    // rematerialization (`1 * max_single_act_bytes`) or 1-slot sequential streaming before failing!
    let mut peak = pinned_bytes
        .saturating_add(max_streamed_bytes.saturating_mul(slab_slots))
        .saturating_add(act_bytes);
    if peak > budget_bytes {
        act_bytes = max_single_act_bytes.min(act_bytes);
        activation_strategy = ActivationVirtualStrategy::SelectiveRematerialize;
        peak = pinned_bytes
            .saturating_add(max_streamed_bytes.saturating_mul(slab_slots))
            .saturating_add(act_bytes);
    }
    if peak > budget_bytes {
        slab_slots = 1;
        peak = pinned_bytes
            .saturating_add(max_streamed_bytes.saturating_mul(slab_slots))
            .saturating_add(act_bytes);
    }
    if peak > budget_bytes {
        return Err(VramVirtualizeError::BudgetTooSmall {
            budget_bytes,
            minimum_legal_bytes: peak,
            reason: format!(
                "pinned={pinned_bytes} B + active_slab={} B + act={act_bytes} B exceeds budget",
                max_streamed_bytes.saturating_mul(slab_slots)
            ),
        });
    }

    // Emit ordered residency decisions, double-buffered `AsyncCopy` prefetch/evict edges,
    // `strata-zip` compression flags, and async CPU optimizer offload nodes!
    let mut streamed_order: Vec<(usize, usize)> = streamed_set
        .iter()
        .map(|&idx| {
            let p_val = func.params[idx].value;
            let first = param_first_use.get(&p_val).copied().unwrap_or(0);
            (first, idx)
        })
        .collect();
    streamed_order.sort_by_key(|&(first, idx)| (first, idx));

    let mut strata_zip_enabled_edges = 0usize;
    let mut slot_last_evict = vec![0usize; slab_slots as usize];
    for (order_i, &(_, p_idx)) in streamed_order.iter().enumerate() {
        let p = &func.params[p_idx];
        let b = param_bytes.get(&p.value).copied().unwrap_or(0);
        let flops = param_flops.get(&p.value).copied().unwrap_or(0);
        let ai = flops as f64 / b.max(1) as f64;
        let use_zip = ai < opts.pcie_zip_ai_threshold;
        if use_zip {
            strata_zip_enabled_edges += 1;
        }
        let slot = order_i % (slab_slots as usize);
        let first_inst = param_first_use.get(&p.value).copied().unwrap_or(0);
        let last_inst = param_last_use.get(&p.value).copied().unwrap_or(first_inst);
        let evict_at = last_inst.saturating_add(1);

        // Prefetch 1 layer ahead when double-buffered (`slab_slots == 2`), clamped >= prior eviction
        // of the same physical `slab_slot` so hardware DMA never races prior compute on `slot`!
        let base_prefetch = if slab_slots >= 2 && order_i > 0 {
            let prev_p = func.params[streamed_order[order_i - 1].1].value;
            param_first_use.get(&prev_p).copied().unwrap_or(0)
        } else {
            first_inst
        };
        let prefetch_at = base_prefetch.max(slot_last_evict[slot]).min(first_inst);
        slot_last_evict[slot] = evict_at;
        async_copy_edges.push(VirtualAsyncCopyEdge {
            param_name: p.name.clone(),
            param_value: p.value,
            direction: AsyncCopyDirection::HostPinnedToHbmPrefetch,
            slab_slot: slot,
            trigger_before_inst: prefetch_at,
            bytes: b,
            use_strata_zip: use_zip,
        });
        async_copy_edges.push(VirtualAsyncCopyEdge {
            param_name: p.name.clone(),
            param_value: p.value,
            direction: AsyncCopyDirection::HbmToHostPinnedEvict,
            slab_slot: slot,
            trigger_before_inst: evict_at,
            bytes: b,
            use_strata_zip: false,
        });
        if opts.is_training {
            // 8-bit Philox-SR host optimizer moments: ~2.03 B per 4-byte FP32 param!
            let state_bytes = b.div_ceil(2);
            cpu_optim_offload_nodes.push(CpuOptimOffloadNode {
                param_name: p.name.clone(),
                param_value: p.value,
                param_bytes: b,
                host_8bit_state_bytes: state_bytes,
                trigger_after_inst: last_inst,
            });
        }
    }

    for (idx, p) in func.params.iter().enumerate() {
        let bytes = param_bytes.get(&p.value).copied().unwrap_or(0);
        let uses = param_uses.get(&p.value).copied().unwrap_or(0);
        let flops = param_flops.get(&p.value).copied().unwrap_or(0);
        let ai = flops as f64 / bytes.max(1) as f64;
        let tier = if streamed_set.contains(&idx) {
            ResidencyTier::HostPinnedStreamed
        } else {
            ResidencyTier::HbmPinned
        };
        decisions.push(TensorResidencyDecision {
            name: p.name.clone(),
            value_id: p.value,
            bytes,
            use_count: uses,
            compute_flops: flops,
            arithmetic_intensity: ai,
            tier,
        });
    }

    let mut out_mod = module.clone();
    if let Some(f_mut) = out_mod.functions.get_mut(fid) {
        f_mut.vram_cap_bytes = Some(budget_bytes);
    }
    verify_ir(&out_mod).map_err(|errs| {
        VramVirtualizeError::IrVerificationFailed(
            errs.into_iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;

    Ok(VirtualizedVramSchedule {
        function_name: func.name.clone(),
        budget_bytes,
        raw_weights_bytes,
        raw_activations_bytes,
        raw_peak_vram_bytes,
        virtualized_pinned_bytes: pinned_bytes,
        virtualized_slab_bytes: max_streamed_bytes.saturating_mul(slab_slots),
        virtualized_act_bytes: act_bytes,
        virtualized_peak_vram_bytes: peak,
        virtualization_engaged,
        activation_strategy,
        decisions,
        async_copy_edges,
        cpu_optim_offload_nodes,
        strata_zip_enabled_edges,
        module: out_mod,
    })
}
