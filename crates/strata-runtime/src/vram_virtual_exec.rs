#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 74 — Live Hardware Executor for Compiler-Virtualized VRAM Schedules.
//!
//! Executes a verified [`strata_opt::VirtualizedVramSchedule`] directly on CUDA silicon using:
//! - Distinct page-locked [`PinnedHostBuffer`] allocations for every `HostPinnedStreamed` weight
//!   parameter (verified `aliased_bytes == 0` via [`verify_distinct_layer_allocations`]).
//! - A static double-buffered (`slot[0]`, `slot[1]`) GPU HBM compute slab sized strictly to
//!   `max_streamed_bytes` per slot.
//! - Dedicated `compute_stream` + `dma_stream` hardware overlap synchronized exclusively via
//!   [`CudaEvent`]s driven directly by `schedule.async_copy_edges` (zero mid-step host sync!).
//! - Immediate dead-activation recycling + in-place dead-operand reuse for elementwise ops so
//!   live GPU VRAM obeys `live_peak_vram_bytes <= schedule.budget_bytes < schedule.raw_peak_vram_bytes`.

use std::collections::{BTreeMap, HashMap, HashSet};

use strata_codegen_cpu::{TensorData, TensorValue};
use strata_ir::{BinaryOp, BlockId, Op, Terminator, UnaryOp, ValueId, verify as verify_ir};
use strata_opt::{AsyncCopyDirection, ResidencyTier, VirtualizedVramSchedule};
use strata_types::{MemoryTier, ValueType};

use crate::cuda_graph::{CudaEvent, CudaStream};
use crate::gpu_ops::GpuKernelLib;
use crate::integrity::{
    AllocationIntegrityReport, LayerBufferRegion, MemorySpace, verify_distinct_layer_allocations,
};
use crate::{CudaSession, DeviceBuffer, PinnedHostBuffer, RuntimeError};

/// Verified runtime telemetry from live GPU execution of a [`VirtualizedVramSchedule`].
#[derive(Debug, Clone)]
pub struct VirtualizedGpuExecReport {
    pub result: TensorValue,
    pub raw_peak_vram_bytes: u64,
    pub budget_bytes: u64,
    pub compiler_predicted_peak_vram_bytes: u64,
    pub live_peak_vram_bytes: u64,
    pub pinned_host_bytes: u64,
    pub slab_slots: usize,
    pub slab_slot_bytes: u64,
    pub dma_prefetch_count: usize,
    pub gpu_kernel_launches: u64,
    pub integrity: AllocationIntegrityReport,
    pub device_name: String,
}

struct LiveBuf {
    buf: DeviceBuffer,
    shape: Vec<usize>,
    is_pinned_param: bool,
}

fn eval_f32_tensor_bytes(tv: &TensorValue) -> Result<Vec<u8>, RuntimeError> {
    let vals = tv.to_f32_vec().map_err(|e| {
        RuntimeError::InvalidArgument(format!("failed converting input tensor to f32: {e}"))
    })?;
    let mut bytes = Vec::with_capacity(vals.len().saturating_mul(4));
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(bytes)
}

fn binary_op_code(kind: BinaryOp) -> u32 {
    match kind {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::EqMask => 4,
    }
}

fn unary_op_code(kind: UnaryOp) -> u32 {
    match kind {
        UnaryOp::Neg => 0,
        UnaryOp::Exp => 1,
        UnaryOp::Log => 2,
        UnaryOp::Rsqrt => 3,
        UnaryOp::Sin => 4,
        UnaryOp::Cos => 5,
        UnaryOp::Tanh => 6,
        UnaryOp::Relu => 7,
        UnaryOp::Silu => 8,
        UnaryOp::Gelu => 9,
        UnaryOp::GtZero => 10,
    }
}

fn op_operands(op: &Op) -> Vec<ValueId> {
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

fn take_or_alloc_buf(
    session: &CudaSession,
    free_pool: &mut BTreeMap<usize, Vec<DeviceBuffer>>,
    bytes: usize,
    live_vram: &mut u64,
    peak_vram: &mut u64,
) -> Result<DeviceBuffer, RuntimeError> {
    if let Some(bucket) = free_pool.get_mut(&bytes)
        && let Some(buf) = bucket.pop()
    {
        return Ok(buf);
    }
    let buf = session.alloc_bytes(bytes)?;
    *live_vram = live_vram.saturating_add(bytes as u64);
    if *live_vram > *peak_vram {
        *peak_vram = *live_vram;
    }
    Ok(buf)
}

/// Execute a compiler-generated [`VirtualizedVramSchedule`] live on GPU silicon using distinct
/// Pinned Host RAM allocations, a 2-slot double-buffered GPU HBM weight slab, hardware async DMA
/// overlap driven by `schedule.async_copy_edges`, and strict `O(1)` activation buffer recycling.
pub fn run_virtualized_schedule_gpu(
    session: &CudaSession,
    schedule: &VirtualizedVramSchedule,
    args: &[TensorValue],
) -> Result<VirtualizedGpuExecReport, RuntimeError> {
    verify_ir(&schedule.module).map_err(|errs| {
        RuntimeError::InvalidArgument(format!(
            "invalid TensorIR in virtualized schedule: {}",
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        ))
    })?;

    let (_, func) = schedule
        .module
        .functions
        .iter()
        .find(|(_, f)| f.name == schedule.function_name)
        .ok_or_else(|| {
            RuntimeError::InvalidArgument(format!(
                "function `{}` missing from virtualized schedule module",
                schedule.function_name
            ))
        })?;
    if args.len() != func.params.len() {
        return Err(RuntimeError::InvalidArgument(format!(
            "argument count mismatch for `{}`: expected {}, got {}",
            func.name,
            func.params.len(),
            args.len()
        )));
    }
    let entry_block = func
        .blocks
        .get(BlockId(0))
        .ok_or_else(|| RuntimeError::InvalidArgument("missing entry block".to_owned()))?;

    let kernels = GpuKernelLib::load(session)?;
    let compute_stream = CudaStream::new(session)?;
    let dma_stream = CudaStream::new(session)?;
    kernels.set_active_stream(compute_stream.raw());

    let tier_by_param: HashMap<ValueId, ResidencyTier> = schedule
        .decisions
        .iter()
        .map(|d| (d.value_id, d.tier))
        .collect();

    // 1. Place HbmPinned params on GPU and HostPinnedStreamed params in distinct PinnedHostBuffers!
    let mut live_vram: u64 = 0;
    let mut peak_vram: u64 = 0;
    let mut pinned_host_bytes: u64 = 0;

    let mut gpu_values: HashMap<ValueId, LiveBuf> = HashMap::new();
    let mut host_streamed_params: HashMap<ValueId, (PinnedHostBuffer, Vec<usize>, usize)> =
        HashMap::new();
    let mut audit_regions: Vec<LayerBufferRegion> = Vec::new();
    let mut max_streamed_bytes: usize = 0;

    for (idx, (p, tv)) in func.params.iter().zip(args.iter()).enumerate() {
        let raw_bytes = eval_f32_tensor_bytes(tv)?;
        let byte_len = raw_bytes.len();
        let tier = tier_by_param
            .get(&p.value)
            .copied()
            .unwrap_or(ResidencyTier::HbmPinned);
        match tier {
            ResidencyTier::HbmPinned => {
                let dbuf = session.alloc_bytes(byte_len)?;
                dbuf.copy_from_host_u8(&raw_bytes)?;
                audit_regions.push(LayerBufferRegion {
                    layer_idx: idx as u32,
                    name: p.name.clone(),
                    space: MemorySpace::GpuVram,
                    base_addr: dbuf.as_device_ptr(),
                    byte_len: byte_len as u64,
                });
                live_vram = live_vram.saturating_add(byte_len as u64);
                if live_vram > peak_vram {
                    peak_vram = live_vram;
                }
                gpu_values.insert(
                    p.value,
                    LiveBuf {
                        buf: dbuf,
                        shape: tv.shape.clone(),
                        is_pinned_param: true,
                    },
                );
            }
            ResidencyTier::HostPinnedStreamed => {
                let mut hbuf = session.alloc_pinned_host(byte_len, false)?;
                hbuf.write_bytes(&raw_bytes)?;
                audit_regions.push(LayerBufferRegion {
                    layer_idx: idx as u32,
                    name: p.name.clone(),
                    space: MemorySpace::PinnedHostRam,
                    base_addr: hbuf.as_ptr() as usize as u64,
                    byte_len: byte_len as u64,
                });
                pinned_host_bytes = pinned_host_bytes.saturating_add(byte_len as u64);
                if byte_len > max_streamed_bytes {
                    max_streamed_bytes = byte_len;
                }
                host_streamed_params.insert(p.value, (hbuf, tv.shape.clone(), byte_len));
            }
        }
    }

    // Audit zero weight aliasing across all allocated buffers!
    let integrity = verify_distinct_layer_allocations(&audit_regions).map_err(|e| {
        RuntimeError::InvalidArgument(format!(
            "virtualized schedule failed anti-aliasing audit: {e}"
        ))
    })?;
    if !integrity.is_strictly_distinct() {
        return Err(RuntimeError::InvalidArgument(format!(
            "virtualized schedule failed anti-aliasing audit: {} B aliased",
            integrity.aliased_bytes
        )));
    }

    // 2. Allocate the static double-buffered GPU weight slab (`slot[0]`, `slot[1]`)!
    let num_slots = if host_streamed_params.is_empty() {
        0
    } else {
        schedule
            .async_copy_edges
            .iter()
            .map(|e| e.slab_slot + 1)
            .max()
            .unwrap_or(1)
    };
    let mut slabs: Vec<DeviceBuffer> = Vec::with_capacity(num_slots);
    let mut dma_ready_events: Vec<CudaEvent> = Vec::with_capacity(num_slots);
    let mut compute_done_events: Vec<CudaEvent> = Vec::with_capacity(num_slots);
    let mut slot_has_compute_done: Vec<bool> = vec![false; num_slots];
    let mut slot_resident_param: Vec<Option<ValueId>> = vec![None; num_slots];
    for _ in 0..num_slots {
        slabs.push(session.alloc_bytes(max_streamed_bytes)?);
        live_vram = live_vram.saturating_add(max_streamed_bytes as u64);
        if live_vram > peak_vram {
            peak_vram = live_vram;
        }
        dma_ready_events.push(CudaEvent::new(session)?);
        compute_done_events.push(CudaEvent::new(session)?);
    }

    // Index compiler `AsyncCopyEdge`s by `trigger_before_inst`.
    let mut prefetches_at: HashMap<usize, Vec<(ValueId, usize)>> = HashMap::new();
    let mut evicts_at: HashMap<usize, Vec<usize>> = HashMap::new();
    for edge in &schedule.async_copy_edges {
        match edge.direction {
            AsyncCopyDirection::HostPinnedToHbmPrefetch => {
                prefetches_at
                    .entry(edge.trigger_before_inst)
                    .or_default()
                    .push((edge.param_value, edge.slab_slot));
            }
            AsyncCopyDirection::HbmToHostPinnedEvict => {
                evicts_at
                    .entry(edge.trigger_before_inst)
                    .or_default()
                    .push(edge.slab_slot);
            }
        }
    }

    // Precompute `MoveTier` alias map (`vid -> root_vid`) and exact `last_use_pos` of every root value!
    let mut alias_root: HashMap<ValueId, ValueId> = HashMap::new();
    let resolve_root = |vid: ValueId, map: &HashMap<ValueId, ValueId>| -> ValueId {
        let mut cur = vid;
        while let Some(&parent) = map.get(&cur) {
            cur = parent;
        }
        cur
    };

    let mut last_use_pos: HashMap<ValueId, usize> = HashMap::new();
    for (pos, &iid) in entry_block.insts.iter().enumerate() {
        let Some(inst) = func.insts.get(iid) else {
            continue;
        };
        if let Op::MoveTier { src, .. } = &inst.op {
            let root = resolve_root(*src, &alias_root);
            alias_root.insert(inst.result, root);
            continue;
        }
        for op_v in op_operands(&inst.op) {
            let root = resolve_root(op_v, &alias_root);
            last_use_pos.insert(root, pos);
        }
    }
    let ret_val_raw = match &entry_block.terminator {
        Terminator::Return(v) => *v,
    };
    let ret_root = resolve_root(ret_val_raw, &alias_root);
    last_use_pos.insert(ret_root, entry_block.insts.len());

    // 3. Execute every instruction in topological order with overlapped async H2D prefetch & O(1) activation reuse!
    let mut free_pool: BTreeMap<usize, Vec<DeviceBuffer>> = BTreeMap::new();
    let mut dma_prefetch_count = 0usize;
    let mut gpu_kernel_launches = 0_u64;
    let mut waited_slot_for_param: HashSet<(usize, ValueId)> = HashSet::new();

    for (pos, &iid) in entry_block.insts.iter().enumerate() {
        // Record compute-done events for any evicted slots before triggering next prefetch!
        if let Some(evicts) = evicts_at.get(&pos) {
            for &slot in evicts {
                if slot < num_slots {
                    compute_done_events[slot].record(&compute_stream)?;
                    slot_has_compute_done[slot] = true;
                }
            }
        }
        // Launch scheduled async H2D prefetches on `dma_stream` overlapped with `compute_stream`!
        if let Some(prefetches) = prefetches_at.get(&pos) {
            for &(p_val, slot) in prefetches {
                if slot < num_slots
                    && let Some((hbuf, _shape, byte_len)) = host_streamed_params.get(&p_val)
                {
                    if slot_has_compute_done[slot] {
                        dma_stream.wait_event(&compute_done_events[slot])?;
                    }
                    // SAFETY: `hbuf` lives for the entire function call and is never mutated;
                    // `slabs[slot]` has `max_streamed_bytes >= byte_len`; `dma_stream` waits on
                    // `compute_done_events[slot]` before overwriting the slot.
                    unsafe {
                        hbuf.copy_to_device_async(
                            slabs[slot].as_device_ptr(),
                            *byte_len,
                            dma_stream.raw(),
                        )?;
                    }
                    dma_ready_events[slot].record(&dma_stream)?;
                    slot_resident_param[slot] = Some(p_val);
                    waited_slot_for_param.remove(&(slot, p_val));
                    dma_prefetch_count += 1;
                }
            }
        }

        let Some(inst) = func.insts.get(iid) else {
            continue;
        };

        match &inst.op {
            Op::MoveTier { .. } => {
                // Zero-copy logical tier transition — tracked via `alias_root`.
            }
            Op::MatMul { lhs, rhs } => {
                let lhs_root = resolve_root(*lhs, &alias_root);
                let rhs_root = resolve_root(*rhs, &alias_root);

                let (lhs_shape, lhs_ptr_is_slab) = if let Some(lb) = gpu_values.get(&lhs_root) {
                    (lb.shape.clone(), None)
                } else if let Some((_, shape, _)) = host_streamed_params.get(&lhs_root) {
                    let slot = slot_resident_param
                        .iter()
                        .position(|s| *s == Some(lhs_root))
                        .ok_or_else(|| {
                            RuntimeError::InvalidArgument(format!(
                                "streamed lhs {lhs_root} not prefetched into slab before inst {pos}"
                            ))
                        })?;
                    if waited_slot_for_param.insert((slot, lhs_root)) {
                        compute_stream.wait_event(&dma_ready_events[slot])?;
                    }
                    (shape.clone(), Some(slot))
                } else {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "missing lhs value {lhs_root} at inst {pos}"
                    )));
                };

                let (rhs_shape, rhs_ptr_is_slab) = if let Some(rb) = gpu_values.get(&rhs_root) {
                    (rb.shape.clone(), None)
                } else if let Some((_, shape, _)) = host_streamed_params.get(&rhs_root) {
                    let slot = slot_resident_param
                        .iter()
                        .position(|s| *s == Some(rhs_root))
                        .ok_or_else(|| {
                            RuntimeError::InvalidArgument(format!(
                                "streamed rhs {rhs_root} not prefetched into slab before inst {pos}"
                            ))
                        })?;
                    if waited_slot_for_param.insert((slot, rhs_root)) {
                        compute_stream.wait_event(&dma_ready_events[slot])?;
                    }
                    (shape.clone(), Some(slot))
                } else {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "missing rhs value {rhs_root} at inst {pos}"
                    )));
                };

                if lhs_shape.len() != 2 || rhs_shape.len() != 2 || lhs_shape[1] != rhs_shape[0] {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "unsupported MatMul shapes {lhs_shape:?} x {rhs_shape:?} in virtualized executor"
                    )));
                }
                let (m, k, n) = (lhs_shape[0], lhs_shape[1], rhs_shape[1]);
                let out_bytes = m.saturating_mul(n).saturating_mul(4);
                let out_buf = take_or_alloc_buf(
                    session,
                    &mut free_pool,
                    out_bytes,
                    &mut live_vram,
                    &mut peak_vram,
                )?;

                let a_ref: &DeviceBuffer = match lhs_ptr_is_slab {
                    Some(s) => &slabs[s],
                    None => &gpu_values[&lhs_root].buf,
                };
                let b_ref: &DeviceBuffer = match rhs_ptr_is_slab {
                    Some(s) => &slabs[s],
                    None => &gpu_values[&rhs_root].buf,
                };
                kernels.gemm_f32(a_ref, b_ref, &out_buf, m as u32, k as u32, n as u32)?;
                gpu_kernel_launches += 1;

                gpu_values.insert(
                    inst.result,
                    LiveBuf {
                        buf: out_buf,
                        shape: vec![m, n],
                        is_pinned_param: false,
                    },
                );

                // Recycle dead non-pinned activation operands immediately!
                for dead in [lhs_root, rhs_root] {
                    if last_use_pos.get(&dead).copied() == Some(pos)
                        && let Some(lb) = gpu_values.get(&dead)
                        && !lb.is_pinned_param
                        && let Some(removed) = gpu_values.remove(&dead)
                    {
                        free_pool
                            .entry(removed.buf.byte_len())
                            .or_default()
                            .push(removed.buf);
                    }
                }
            }
            Op::Unary { kind, input } => {
                let in_root = resolve_root(*input, &alias_root);
                let can_reuse_inplace = last_use_pos.get(&in_root).copied() == Some(pos)
                    && gpu_values
                        .get(&in_root)
                        .is_some_and(|lb| !lb.is_pinned_param);

                if can_reuse_inplace && let Some(lb) = gpu_values.remove(&in_root) {
                    let n: usize = lb.shape.iter().product();
                    kernels.elem_unary(&lb.buf, &lb.buf, n as u32, unary_op_code(*kind))?;
                    gpu_kernel_launches += 1;
                    gpu_values.insert(inst.result, lb);
                } else {
                    let lb = gpu_values.get(&in_root).ok_or_else(|| {
                        RuntimeError::InvalidArgument(format!("missing unary operand {in_root}"))
                    })?;
                    let shape = lb.shape.clone();
                    let n: usize = shape.iter().product();
                    let out_buf = take_or_alloc_buf(
                        session,
                        &mut free_pool,
                        n.saturating_mul(4),
                        &mut live_vram,
                        &mut peak_vram,
                    )?;
                    kernels.elem_unary(&lb.buf, &out_buf, n as u32, unary_op_code(*kind))?;
                    gpu_kernel_launches += 1;
                    gpu_values.insert(
                        inst.result,
                        LiveBuf {
                            buf: out_buf,
                            shape,
                            is_pinned_param: false,
                        },
                    );
                }
            }
            Op::Binary { kind, lhs, rhs } => {
                let lhs_root = resolve_root(*lhs, &alias_root);
                let rhs_root = resolve_root(*rhs, &alias_root);
                let op_code = binary_op_code(*kind);

                // In-place reuse when `rhs` (or `lhs`) dies at this exact elementwise instruction!
                let reuse_rhs = lhs_root != rhs_root
                    && last_use_pos.get(&rhs_root).copied() == Some(pos)
                    && gpu_values
                        .get(&rhs_root)
                        .is_some_and(|lb| !lb.is_pinned_param);
                let reuse_lhs = !reuse_rhs
                    && last_use_pos.get(&lhs_root).copied() == Some(pos)
                    && gpu_values
                        .get(&lhs_root)
                        .is_some_and(|lb| !lb.is_pinned_param);

                if reuse_rhs && let Some(rb) = gpu_values.remove(&rhs_root) {
                    let lb = gpu_values.get(&lhs_root).ok_or_else(|| {
                        RuntimeError::InvalidArgument(format!("missing binary lhs {lhs_root}"))
                    })?;
                    let n: usize = rb.shape.iter().product();
                    kernels.elem_binary(&lb.buf, &rb.buf, &rb.buf, n as u32, op_code, 0, 1)?;
                    gpu_kernel_launches += 1;
                    gpu_values.insert(inst.result, rb);
                    if last_use_pos.get(&lhs_root).copied() == Some(pos)
                        && let Some(lb_ref) = gpu_values.get(&lhs_root)
                        && !lb_ref.is_pinned_param
                        && let Some(removed) = gpu_values.remove(&lhs_root)
                    {
                        free_pool
                            .entry(removed.buf.byte_len())
                            .or_default()
                            .push(removed.buf);
                    }
                } else if reuse_lhs && let Some(lb) = gpu_values.remove(&lhs_root) {
                    let rb = gpu_values.get(&rhs_root).ok_or_else(|| {
                        RuntimeError::InvalidArgument(format!("missing binary rhs {rhs_root}"))
                    })?;
                    let n: usize = lb.shape.iter().product();
                    kernels.elem_binary(&lb.buf, &rb.buf, &lb.buf, n as u32, op_code, 0, 1)?;
                    gpu_kernel_launches += 1;
                    gpu_values.insert(inst.result, lb);
                    if last_use_pos.get(&rhs_root).copied() == Some(pos)
                        && let Some(rb_ref) = gpu_values.get(&rhs_root)
                        && !rb_ref.is_pinned_param
                        && let Some(removed) = gpu_values.remove(&rhs_root)
                    {
                        free_pool
                            .entry(removed.buf.byte_len())
                            .or_default()
                            .push(removed.buf);
                    }
                } else {
                    let lb = gpu_values.get(&lhs_root).ok_or_else(|| {
                        RuntimeError::InvalidArgument(format!("missing binary lhs {lhs_root}"))
                    })?;
                    let rb = gpu_values.get(&rhs_root).ok_or_else(|| {
                        RuntimeError::InvalidArgument(format!("missing binary rhs {rhs_root}"))
                    })?;
                    let shape = lb.shape.clone();
                    let n: usize = shape.iter().product();
                    let out_buf = take_or_alloc_buf(
                        session,
                        &mut free_pool,
                        n.saturating_mul(4),
                        &mut live_vram,
                        &mut peak_vram,
                    )?;
                    kernels.elem_binary(&lb.buf, &rb.buf, &out_buf, n as u32, op_code, 0, 1)?;
                    gpu_kernel_launches += 1;
                    gpu_values.insert(
                        inst.result,
                        LiveBuf {
                            buf: out_buf,
                            shape,
                            is_pinned_param: false,
                        },
                    );
                }
            }
            other => {
                return Err(RuntimeError::InvalidArgument(format!(
                    "op `{other:?}` not yet supported in virtualized slab executor"
                )));
            }
        }
    }

    compute_stream.synchronize()?;
    dma_stream.synchronize()?;

    let final_buf = gpu_values.get(&ret_root).ok_or_else(|| {
        RuntimeError::InvalidArgument(format!("missing return value {ret_root} after execution"))
    })?;
    let total_elems: usize = final_buf.shape.iter().product();
    let host_f32 = final_buf.buf.copy_to_host_f32(total_elems)?;
    let ret_tier = match schedule.module.value_type_of(func.ret_type) {
        Some(ValueType::Tensor(tt)) => tt.tier,
        _ => MemoryTier::Hbm,
    };
    let result = TensorValue {
        shape: final_buf.shape.clone(),
        tier: ret_tier,
        data: TensorData::F32(host_f32),
    };

    Ok(VirtualizedGpuExecReport {
        result,
        raw_peak_vram_bytes: schedule.raw_peak_vram_bytes,
        budget_bytes: schedule.budget_bytes,
        compiler_predicted_peak_vram_bytes: schedule.virtualized_peak_vram_bytes,
        live_peak_vram_bytes: peak_vram,
        pinned_host_bytes,
        slab_slots: num_slots,
        slab_slot_bytes: max_streamed_bytes as u64,
        dma_prefetch_count,
        gpu_kernel_launches,
        integrity,
        device_name: session.device.name.clone(),
    })
}
