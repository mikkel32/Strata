//! Zero-Fallback General Compiled-Graph GPU Execution Engine (`strata run --device cuda`).
//!
//! Executes **ALL 31 `strata_ir::Op` variants** natively in GPU VRAM (`DeviceBuffer`s) with
//! **ZERO CPU fallback**: 2D & batched N-D `MatMul`, fused M9 `t1.58` matmul, `Binary`/`Unary`
//! (dense & `Jagged`), N-D `Reduce`/`Broadcast`/`Reshape`/`Transpose`/`Slice`/`Concat`/`Gather`/
//! `ScatterAdd`, `t1.58`/`u2`/`fp4` STE quantize/unpack, ALL 7 zero-padding CSR `Jagged` MoE
//! forward/backward ops, `MakeTuple`/`TupleGet`, bounded `ForLoop`s carrying GPU `DeviceBuffer`s,
//! and inter-procedural `Call`s passing GPU `DeviceBuffer`s with zero host round-trips!

use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use strata_autodiff::{GradConfig, GradReport, differentiate};
use strata_codegen_cpu::{RuntimeValue, TensorValue};
use strata_ir::{
    BinaryOp, BlockId, ConstTensorData, Function, InstId, Module, Op, Terminator, UnaryOp, ValueId,
    verify as verify_ir,
};
use strata_opt::{
    BlockFusionPlan, ExecStep, FusedElemCluster, FusedGemmCluster, FusedRowReduceCluster,
    FusedTcGemmCluster, TcFusionConfig,
};
use strata_types::{DType, DimExpr, DimVarId, MemoryTier, ReduceKind, SliceStart, TernaryLayout};

use crate::cuda_graph::{CudaGraphExec, CudaStream};
use crate::executor_fused::{
    BufferArena, CompiledFusedModule, GpuExecMode, launch_elem_cluster, launch_row_reduce_cluster,
    launch_tc_gemm_cluster,
};
use crate::executor_ops::{
    GpuJagged, GpuVal, gpu_route_topk, infer_dim_env_from_args, resolve_dim_u64, resolve_shape,
    row_major_strides, upload_const, upload_tensor,
};
use crate::gpu_ops::GpuKernelLib;
use crate::{CudaSession, DeviceBuffer, RuntimeError};

/// Statistics returned alongside a 100%-native GPU execution result.
#[derive(Debug, Clone)]
pub struct GpuExecReport {
    pub result: RuntimeValue,
    pub gpu_kernel_launches: u64,
    pub cpu_fallback_ops: u64,
    pub peak_vram_bytes: u64,
    pub device_name: String,
    pub fused_clusters: usize,
}

/// Execute any verified Strata `TensorIR` function 100% natively on the active CUDA GPU
/// with ZERO CPU fallback (`cpu_fallback_ops == 0`) using M18 automatic DAG fusion.
pub fn run_function_gpu(
    session: &CudaSession,
    module: &Module,
    fn_name: &str,
    args: &[TensorValue],
) -> Result<GpuExecReport, RuntimeError> {
    run_function_gpu_with_mode(session, module, fn_name, args, GpuExecMode::Fused)
}

/// Execute any verified Strata `TensorIR` function on GPU under an explicit `GpuExecMode`
/// (`Unfused`, `Fused`, or `FusedCudaGraph`).
pub fn run_function_gpu_with_mode(
    session: &CudaSession,
    module: &Module,
    fn_name: &str,
    args: &[TensorValue],
    mode: GpuExecMode,
) -> Result<GpuExecReport, RuntimeError> {
    let kernels = GpuKernelLib::load(session)?;
    run_function_gpu_with_lib(&kernels, module, fn_name, args, mode)
}

/// Execute any verified Strata `TensorIR` function on GPU reusing an already-loaded `GpuKernelLib`.
pub fn run_function_gpu_with_lib(
    kernels: &GpuKernelLib<'_>,
    module: &Module,
    fn_name: &str,
    args: &[TensorValue],
    mode: GpuExecMode,
) -> Result<GpuExecReport, RuntimeError> {
    let session = kernels.session;
    verify_ir(module).map_err(|errs| {
        RuntimeError::InvalidArgument(format!(
            "invalid TensorIR passed to GPU executor: {}",
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        ))
    })?;
    let fused = match mode {
        GpuExecMode::Unfused => None,
        GpuExecMode::Fused | GpuExecMode::FusedCudaGraph => Some(CompiledFusedModule::compile(
            session,
            module,
            kernels.target,
        )?),
        GpuExecMode::TensorCoreFused | GpuExecMode::TensorCoreCudaGraph => {
            let silicon = crate::hw_probe::probe_live_hardware(
                session,
                std::path::Path::new(".strata-cache/hw_profile.json"),
                false,
            )
            .ok()
            .map(|p| p.to_silicon_spec());
            Some(CompiledFusedModule::compile_with_config(
                session,
                module,
                kernels.target,
                &TcFusionConfig::force_tc(silicon),
            )?)
        }
    };
    let fused_clusters = fused
        .as_ref()
        .map_or(0, CompiledFusedModule::total_clusters);
    let mut launches = 0_u64;
    let mut gpu_args = Vec::with_capacity(args.len());
    for tv in args {
        gpu_args.push(upload_tensor(session, tv)?);
    }
    let out_gpu = eval_function_gpu_vals_ex(
        kernels,
        fused.as_ref(),
        None,
        module,
        fn_name,
        &gpu_args,
        None,
        &mut launches,
    )?;
    session.synchronize()?;
    let result = out_gpu.to_host()?;
    Ok(GpuExecReport {
        result,
        gpu_kernel_launches: launches,
        cpu_fallback_ops: 0,
        peak_vram_bytes: session.peak_vram_bytes(),
        device_name: session.device.to_string(),
        fused_clusters,
    })
}

/// Zero-copy execution of any compiled `TensorIR` function directly on externally-owned GPU
/// `CUdeviceptr` inputs (e.g., PyTorch CUDA tensors) on caller's `CUstream`, writing the f32
/// output tensor into `out_ptr` via asynchronous DtoD copy with zero host transfers.
///
/// # Safety
/// Every `(ptr, shape)` in `inputs` and `out_ptr` (`out_len * 4` bytes) must point to valid,
/// live GPU memory on `kernels.session`'s CUDA context, and `stream` must be null or a valid
/// `CUstream` on that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn run_compiled_f32_zero_copy(
    kernels: &GpuKernelLib<'_>,
    fused: Option<&CompiledFusedModule>,
    module: &Module,
    fn_name: &str,
    inputs: &[(crate::CuDevicePtr, Vec<usize>)],
    out_ptr: crate::CuDevicePtr,
    out_len: usize,
    stream: crate::CuStream,
) -> Result<u64, RuntimeError> {
    let mut gpu_args = Vec::with_capacity(inputs.len());
    for (ptr, shape) in inputs {
        let len: usize = shape.iter().product();
        // SAFETY: Caller guarantees `ptr` is valid for `len * 4` bytes for the duration of this call.
        let borrowed = unsafe { kernels.session.borrow_device_ptr(*ptr, len * 4) };
        gpu_args.push(GpuVal::F32 {
            shape: shape.clone(),
            tier: MemoryTier::Hbm,
            logical_dtype: DType::F32,
            buf: Rc::new(borrowed),
        });
    }
    let prev_stream = kernels.active_stream();
    kernels.set_active_stream(stream);
    let mut launches = 0_u64;
    let res = eval_function_gpu_vals_ex(
        kernels,
        fused,
        None,
        module,
        fn_name,
        &gpu_args,
        None,
        &mut launches,
    );
    let copy_res = res.and_then(|out_val| {
        let (out_shape, _, _, out_buf) = out_val.as_b32_buf()?;
        let got_len: usize = out_shape.iter().product();
        if got_len != out_len {
            return Err(RuntimeError::InvalidArgument(format!(
                "compiled output length mismatch: function returned {got_len} elems, caller allocated {out_len}"
            )));
        }
        // SAFETY: Caller guarantees `out_ptr` holds `out_len * 4` bytes and `stream` is valid.
        unsafe {
            kernels
                .session
                .copy_dtod_async(out_ptr, out_buf.as_device_ptr(), out_len * 4, stream)?;
        }
        Ok(launches)
    });
    kernels.set_active_stream(prev_stream);
    copy_res
}

/// Compute safe direct-write output buffer bindings for an entry block's returned tensor(s)
/// so final gradient kernels write straight into caller's pre-allocated GPU `outputs` with zero
/// duplicate slab allocation and zero trailing `cuMemcpyDtoDAsync` copies!
///
/// # Safety
/// Every `(ptr, len)` in `outputs` must be valid live GPU memory of at least `len * 4` bytes on
/// `session`'s CUDA context for the entire execution (or CUDA Graph lifetime).
unsafe fn build_out_overrides(
    session: &CudaSession,
    func: &Function,
    input_ptrs: &[crate::CuDevicePtr],
    outputs: &[(crate::CuDevicePtr, usize)],
) -> HashMap<ValueId, Rc<DeviceBuffer>> {
    let mut overrides = HashMap::new();
    let Some(entry) = func.blocks.get(BlockId(0)) else {
        return overrides;
    };
    let mut val_to_op: HashMap<ValueId, &Op> = HashMap::with_capacity(entry.insts.len());
    for &iid in &entry.insts {
        if let Some(inst) = func.insts.get(iid) {
            val_to_op.insert(inst.result, &inst.op);
        }
    }
    let Terminator::Return(ret_id) = entry.terminator;
    let ret_elems: Vec<ValueId> = match val_to_op.get(&ret_id) {
        Some(Op::MakeTuple { elements }) => elements.clone(),
        _ => vec![ret_id],
    };
    if ret_elems.len() != outputs.len() {
        return overrides;
    }
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    for &iid in &entry.insts {
        let mut uses = Vec::new();
        collect_inst_uses(func, iid, &mut uses);
        for u in uses {
            *use_counts.entry(u).or_insert(0) += 1;
        }
    }
    let param_ids: HashSet<ValueId> = func.params.iter().map(|p| p.value).collect();
    let mut claimed: HashSet<ValueId> = HashSet::new();
    for (&elem_id, &(dst_ptr, out_len)) in ret_elems.iter().zip(outputs) {
        if dst_ptr == 0 || out_len == 0 || input_ptrs.contains(&dst_ptr) {
            continue;
        }
        let mut chain = Vec::with_capacity(8);
        let mut cur = elem_id;
        let mut steps = 0_usize;
        while steps < 32 {
            chain.push(cur);
            match val_to_op.get(&cur) {
                Some(Op::MoveTier { src, .. } | Op::Reshape { input: src, .. }) => {
                    cur = *src;
                    steps += 1;
                }
                // Walk single-use `Binary(Add)` gradient accumulation spines (`acc = existing + layer_grad`)
                // so multi-layer weight gradients accumulate directly in-place inside caller's `out_ptrs`!
                Some(Op::Binary {
                    kind: BinaryOp::Add,
                    lhs,
                    rhs,
                }) if lhs != rhs
                    && use_counts.get(lhs).copied().unwrap_or(0) == 1
                    && !param_ids.contains(lhs)
                    && val_to_op.contains_key(lhs) =>
                {
                    cur = *lhs;
                    steps += 1;
                }
                _ => break,
            }
        }
        if param_ids.contains(&cur) {
            continue;
        }
        let Some(prod_op) = val_to_op.get(&cur) else {
            continue;
        };
        if matches!(
            prod_op,
            Op::ConstTensor { .. }
                | Op::ForLoop { .. }
                | Op::Call { .. }
                | Op::MakeTuple { .. }
                | Op::TupleGet { .. }
                | Op::MoveTier { .. }
                | Op::Reshape { .. }
                | Op::Cast { .. }
                | Op::UnpackT158 { .. }
                | Op::UnpackSubByte { .. }
                | Op::PackT158 { .. }
                | Op::PackT158Layout { .. }
                | Op::PackSubByte { .. }
                | Op::Collective { .. }
                | Op::Fwht { .. }
        ) {
            continue;
        }
        if chain.iter().any(|v| claimed.contains(v)) {
            continue;
        }
        for &v in &chain {
            claimed.insert(v);
        }
        // SAFETY: Caller guarantees `dst_ptr` holds `out_len * 4` bytes for execution/graph lifetime.
        let borrowed = Rc::new(unsafe { session.borrow_device_ptr(dst_ptr, out_len * 4) });
        // Bind every ValueId along the zero-copy MoveTier/Reshape chain so BOTH fused clusters
        // (whose output ValueId is the outer MoveTier) and unfused ops (producing `cur`) write
        // directly into caller's pre-allocated output pointer!
        for &v in &chain {
            overrides.insert(v, Rc::clone(&borrowed));
        }
    }
    overrides
}

/// Extended GPU function evaluator supporting M18 compiled fused subgraphs and capture-safe
/// `BufferArena` allocation/replay for hardware CUDA Graphs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_function_gpu_vals_ex(
    kernels: &GpuKernelLib<'_>,
    fused: Option<&CompiledFusedModule>,
    arena: Option<&mut BufferArena>,
    module: &Module,
    fn_name: &str,
    args: &[GpuVal],
    explicit_dim_env: Option<&BTreeMap<DimVarId, DimExpr>>,
    launches: &mut u64,
) -> Result<GpuVal, RuntimeError> {
    eval_function_gpu_vals_bound(
        kernels,
        fused,
        arena,
        module,
        fn_name,
        args,
        explicit_dim_env,
        HashMap::new(),
        launches,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_function_gpu_vals_bound(
    kernels: &GpuKernelLib<'_>,
    fused: Option<&CompiledFusedModule>,
    arena: Option<&mut BufferArena>,
    module: &Module,
    fn_name: &str,
    args: &[GpuVal],
    explicit_dim_env: Option<&BTreeMap<DimVarId, DimExpr>>,
    out_overrides: HashMap<ValueId, Rc<DeviceBuffer>>,
    launches: &mut u64,
) -> Result<GpuVal, RuntimeError> {
    let (_, func) = module.find_function(fn_name).ok_or_else(|| {
        RuntimeError::InvalidArgument(format!("function `{fn_name}` not found in module"))
    })?;
    if func.params.len() != args.len() {
        return Err(RuntimeError::InvalidArgument(format!(
            "function `{fn_name}` expects {} args, got {}",
            func.params.len(),
            args.len()
        )));
    }
    let dim_env = match explicit_dim_env {
        Some(e) => e.clone(),
        None => infer_dim_env_from_args(module, func, args)?,
    };
    let mut ctx = GpuFnCtx {
        kernels,
        fused,
        arena,
        module,
        func,
        dim_env,
        loop_env: BTreeMap::new(),
        env: BTreeMap::new(),
        t158_sources: BTreeMap::new(),
        packed_t158_3d: HashMap::new(),
        lazy_t3d_f32: HashMap::new(),
        const_vals: HashSet::new(),
        out_overrides,
        launches,
    };
    for (param, arg) in func.params.iter().zip(args) {
        ctx.env.insert(param.value, arg.clone());
    }
    let entry = func.blocks.get(BlockId(0)).ok_or_else(|| {
        RuntimeError::InvalidArgument(format!("function `{fn_name}` has no entry block"))
    })?;
    let entry_plan = fused.and_then(|f| f.plan_for(&func.name)).map(|p| &p.entry);
    let Terminator::Return(ret_id) = entry.terminator;
    ctx.eval_block(&entry.insts, entry_plan, &[ret_id])?;
    ctx.env
        .get(&ret_id)
        .cloned()
        .ok_or_else(|| RuntimeError::InvalidArgument("missing return value".to_owned()))
}

fn collect_inst_uses(func: &Function, iid: InstId, out: &mut Vec<ValueId>) {
    let Some(inst) = func.insts.get(iid) else {
        return;
    };
    match &inst.op {
        Op::ConstTensor { .. } | Op::Fill { .. } => {}
        Op::MoveTier { src, .. } => out.push(*src),
        Op::MatMul { lhs, rhs }
        | Op::Binary { lhs, rhs, .. }
        | Op::Concat { lhs, rhs, .. }
        | Op::GroupedMatMul { lhs, rhs } => {
            out.push(*lhs);
            out.push(*rhs);
        }
        Op::Unary { input, .. }
        | Op::Reduce { input, .. }
        | Op::Broadcast { input, .. }
        | Op::Reshape { input, .. }
        | Op::Transpose { input, .. }
        | Op::Slice { input, .. }
        | Op::Cast { input, .. }
        | Op::UnpackT158 { input, .. }
        | Op::PackT158 { input }
        | Op::PackT158Layout { input, .. }
        | Op::UnpackSubByte { input, .. }
        | Op::PackSubByte { input, .. }
        | Op::Collective { input, .. }
        | Op::Fwht { input, .. } => out.push(*input),
        Op::Gather { src, indices, .. } => {
            out.push(*src);
            out.push(*indices);
        }
        Op::ScatterAdd {
            dst, indices, src, ..
        } => {
            out.push(*dst);
            out.push(*indices);
            out.push(*src);
        }
        Op::RouteTopK { logits, .. } => out.push(*logits),
        Op::JaggedGather { src, route, .. } | Op::JaggedScatterAdd { src, route, .. } => {
            out.push(*src);
            out.push(*route);
        }
        Op::GroupedMatMulGradW { lhs, grad_out } => {
            out.push(*lhs);
            out.push(*grad_out);
        }
        Op::RouteTopKGrad {
            routed_out,
            grad_y,
            route,
        } => {
            out.push(*routed_out);
            out.push(*grad_y);
            out.push(*route);
        }
        Op::JaggedFill { like, .. } => out.push(*like),
        Op::MakeTuple { elements } => out.extend(elements.iter().copied()),
        Op::TupleGet { tuple, .. } => out.push(*tuple),
        Op::ForLoop {
            init_args, body, ..
        } => {
            out.extend(init_args.iter().copied());
            for &bi in &body.insts {
                collect_inst_uses(func, bi, out);
            }
            out.extend(body.yield_values.iter().copied());
        }
        Op::Call { args, .. } => out.extend(args.iter().copied()),
    }
}

/// Cached hardware CUDA Graph + recycled `BufferArena` directly bound zero-copy to caller's
/// GPU input & output pointers (zero input staging slots, zero host sync on replay!).
#[derive(Debug)]
struct CachedAutogradGraph {
    _stream: CudaStream,
    exec: CudaGraphExec,
    arena: BufferArena,
    bound_inputs: Vec<(crate::CuDevicePtr, Vec<usize>)>,
    bound_outputs: Vec<(crate::CuDevicePtr, usize)>,
    launches_per_call: u64,
}

/// Zero-copy compiled `.str` autograd program (`strata-autodiff` VJP + `vram_cap` remat +
/// M39 Tensor-Core fusion + optional cached hardware CUDA Graph with recycled `BufferArena`).
#[derive(Debug)]
pub struct CompiledZeroCopyAutograd {
    pub grad_module: Module,
    pub grad_report: GradReport,
    pub fused: CompiledFusedModule,
    has_host_routing: bool,
    graph: Option<CachedAutogradGraph>,
    pool: BufferArena,
}

fn module_has_route_topk(module: &Module) -> bool {
    fn ops_have_route(func: &Function, insts: &[InstId]) -> bool {
        for &iid in insts {
            if let Some(inst) = func.insts.get(iid) {
                match &inst.op {
                    Op::RouteTopK { .. } => return true,
                    Op::ForLoop { body, .. } if ops_have_route(func, &body.insts) => return true,
                    _ => {}
                }
            }
        }
        false
    }
    for (_, func) in module.functions.iter() {
        for (_, bb) in func.blocks.iter() {
            if ops_have_route(func, &bb.insts) {
                return true;
            }
        }
    }
    false
}

impl CompiledZeroCopyAutograd {
    /// Differentiate `fn_name` in `module` via `strata-autodiff` (with optional `vram_cap`),
    /// synthesize M39 Tensor-Core fused PTX using live `SiliconSpec`, and JIT-load it.
    pub fn compile(
        session: &CudaSession,
        target: strata_codegen_ptx::PtxTarget,
        module: &Module,
        fn_name: &str,
        wrt_indices: &[usize],
        vram_cap: Option<u64>,
        force_tc: bool,
    ) -> Result<Self, RuntimeError> {
        let mut gcfg = GradConfig::for_fn(fn_name).with_wrt(wrt_indices.to_vec());
        if let Some(cap) = vram_cap {
            gcfg = gcfg.with_vram_cap(cap);
        }
        let (grad_module, grad_report) = differentiate(module, &gcfg)
            .map_err(|e| RuntimeError::InvalidArgument(format!("autodiff failed: {e}")))?;
        let fused = if force_tc {
            let silicon = crate::hw_probe::probe_live_hardware(
                session,
                std::path::Path::new(".strata-cache/hw_profile.json"),
                false,
            )
            .ok()
            .map(|p| p.to_silicon_spec());
            CompiledFusedModule::compile_with_config(
                session,
                &grad_module,
                target,
                &TcFusionConfig::force_tc(silicon),
            )?
        } else {
            CompiledFusedModule::compile(session, &grad_module, target)?
        };
        let has_host_routing = module_has_route_topk(&grad_module);
        Ok(Self {
            grad_module,
            grad_report,
            fused,
            has_host_routing,
            graph: None,
            pool: BufferArena::new_pool(),
        })
    }

    #[must_use]
    pub fn cuda_graph_nodes(&self) -> usize {
        self.graph.as_ref().map_or(0, |g| g.exec.node_count())
    }

    #[must_use]
    pub fn arena_slab_bytes(&self) -> u64 {
        self.graph.as_ref().map_or_else(
            || self.pool.total_slab_bytes(),
            |g| g.arena.total_slab_bytes(),
        )
    }

    #[must_use]
    pub fn top_slab_bytes(&self, k: usize) -> Vec<u64> {
        self.graph.as_ref().map_or_else(
            || self.pool.top_slab_bytes(k),
            |g| g.arena.top_slab_bytes(k),
        )
    }

    /// Execute the compiled forward + autodiff backward tuple `(loss, g_0, ...)` zero-copy into
    /// caller-provided `outputs: &[(CuDevicePtr, usize)]` on `caller_stream`.
    ///
    /// # Safety
    /// All device pointers in `inputs` and `outputs` must be valid live GPU memory on `kernels.session`'s
    /// CUDA context, and `caller_stream` must be null or a valid `CUstream` on that context.
    pub unsafe fn run_zero_copy(
        &mut self,
        kernels: &GpuKernelLib<'_>,
        inputs: &[(crate::CuDevicePtr, Vec<usize>)],
        outputs: &[(crate::CuDevicePtr, usize)],
        use_cuda_graph: bool,
        caller_stream: crate::CuStream,
    ) -> Result<u64, RuntimeError> {
        if use_cuda_graph && !self.has_host_routing {
            let need_capture = self.graph.as_ref().is_none_or(|g| {
                g.bound_inputs.as_slice() != inputs || g.bound_outputs.as_slice() != outputs
            });
            if need_capture {
                // SAFETY: Caller guarantees all `inputs` and `outputs` pointers are valid on this context.
                unsafe { self.capture_graph(kernels, inputs, outputs)? };
            }
            let g = self.graph.as_ref().ok_or_else(|| {
                RuntimeError::InvalidArgument("missing captured autograd CUDA Graph".to_owned())
            })?;
            // Single zero-copy, zero-sync hardware `cuGraphLaunch` directly on caller's `CUstream`!
            // SAFETY: Caller guarantees `caller_stream` is valid on this CUDA context.
            unsafe { g.exec.launch_on_raw_stream(caller_stream)? };
            return Ok(g.launches_per_call);
        }

        // Direct recycled-memory stream execution (used when `RouteTopK` is present or graphs disabled).
        let mut gpu_args = Vec::with_capacity(inputs.len());
        for (ptr, shape) in inputs {
            let len: usize = shape.iter().product();
            // SAFETY: Caller guarantees `ptr` holds `len * 4` bytes.
            let borrowed = unsafe { kernels.session.borrow_device_ptr(*ptr, len * 4) };
            gpu_args.push(GpuVal::F32 {
                shape: shape.clone(),
                tier: MemoryTier::Hbm,
                logical_dtype: DType::F32,
                buf: Rc::new(borrowed),
            });
        }
        let in_ptrs: Vec<crate::CuDevicePtr> = inputs.iter().map(|(p, _)| *p).collect();
        let out_overrides = self
            .grad_module
            .find_function(&self.grad_report.grad_fn_name)
            .map(|(_, f)| {
                // SAFETY: Caller guarantees `outputs` are valid for the duration of this call.
                unsafe { build_out_overrides(kernels.session, f, &in_ptrs, outputs) }
            })
            .unwrap_or_default();
        let prev_stream = kernels.active_stream();
        kernels.set_active_stream(caller_stream);
        let mut launches = 0_u64;
        let res = eval_function_gpu_vals_bound(
            kernels,
            Some(&self.fused),
            Some(&mut self.pool),
            &self.grad_module,
            &self.grad_report.grad_fn_name,
            &gpu_args,
            None,
            out_overrides,
            &mut launches,
        );
        let copy_res = res.and_then(|out_val| {
            let elems = match out_val {
                GpuVal::Tuple(v) => v,
                single => vec![single],
            };
            if elems.len() != outputs.len() {
                return Err(RuntimeError::InvalidArgument(format!(
                    "autograd returned {} outputs, caller supplied {}",
                    elems.len(),
                    outputs.len()
                )));
            }
            for (val, (dst_ptr, out_len)) in elems.iter().zip(outputs) {
                let (sh, _, _, buf) = val.as_b32_buf()?;
                let got_len: usize = sh.iter().product();
                if got_len != *out_len {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "autograd output len mismatch: got {got_len}, expected {out_len}"
                    )));
                }
                if buf.as_device_ptr() != *dst_ptr {
                    // SAFETY: Caller guarantees `dst_ptr` holds `out_len * 4` bytes.
                    unsafe {
                        kernels.session.copy_dtod_async(
                            *dst_ptr,
                            buf.as_device_ptr(),
                            out_len * 4,
                            caller_stream,
                        )?;
                    }
                }
            }
            Ok(launches)
        });
        kernels.set_active_stream(prev_stream);
        copy_res
    }

    unsafe fn capture_graph(
        &mut self,
        kernels: &GpuKernelLib<'_>,
        inputs: &[(crate::CuDevicePtr, Vec<usize>)],
        outputs: &[(crate::CuDevicePtr, usize)],
    ) -> Result<(), RuntimeError> {
        let stream = CudaStream::new(kernels.session)?;
        let mut gpu_args = Vec::with_capacity(inputs.len());
        for (ptr, sh) in inputs {
            let len: usize = sh.iter().product();
            // SAFETY: Caller guarantees `ptr` holds `len * 4` bytes for the graph's lifetime.
            let borrowed = unsafe { kernels.session.borrow_device_ptr(*ptr, (len * 4).max(4)) };
            gpu_args.push(GpuVal::F32 {
                shape: sh.clone(),
                tier: MemoryTier::Hbm,
                logical_dtype: DType::F32,
                buf: Rc::new(borrowed),
            });
        }

        let in_ptrs: Vec<crate::CuDevicePtr> = inputs.iter().map(|(p, _)| *p).collect();
        let make_overrides = || {
            self.grad_module
                .find_function(&self.grad_report.grad_fn_name)
                .map(|(_, f)| {
                    // SAFETY: Caller guarantees `outputs` are valid for the graph's lifetime.
                    unsafe { build_out_overrides(kernels.session, f, &in_ptrs, outputs) }
                })
                .unwrap_or_default()
        };

        // Pass 1 (Record): discover exact minimum recycled physical slab set (outputs bound directly!).
        let mut arena = BufferArena::new_record();
        let mut dry_launches = 0_u64;
        let prev_stream = kernels.active_stream();
        kernels.set_active_stream(stream.raw());
        let dry_res = eval_function_gpu_vals_bound(
            kernels,
            Some(&self.fused),
            Some(&mut arena),
            &self.grad_module,
            &self.grad_report.grad_fn_name,
            &gpu_args,
            None,
            make_overrides(),
            &mut dry_launches,
        );
        kernels.set_active_stream(prev_stream);
        drop(dry_res?);
        stream.synchronize()?;

        // Pass 2 (Capture): replay deterministic slab indices inside `cuStreamBeginCapture`!
        let mut arena = arena.into_replay();
        let mut launches_per_call = 0_u64;
        let exec = CudaGraphExec::capture(&stream, |raw_stream| {
            kernels.set_active_stream(raw_stream);
            let res = (|| -> Result<(), RuntimeError> {
                let out_val = eval_function_gpu_vals_bound(
                    kernels,
                    Some(&self.fused),
                    Some(&mut arena),
                    &self.grad_module,
                    &self.grad_report.grad_fn_name,
                    &gpu_args,
                    None,
                    make_overrides(),
                    &mut launches_per_call,
                )?;
                let elems = match out_val {
                    GpuVal::Tuple(v) => v,
                    single => vec![single],
                };
                if elems.len() != outputs.len() {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "captured autograd returned {} outputs, expected {}",
                        elems.len(),
                        outputs.len()
                    )));
                }
                for (val, &(dst_ptr, out_len)) in elems.iter().zip(outputs) {
                    let (sh, _, _, src_buf) = val.as_b32_buf()?;
                    let got_len: usize = sh.iter().product();
                    if got_len != out_len {
                        return Err(RuntimeError::InvalidArgument(format!(
                            "captured autograd output len mismatch: got {got_len}, expected {out_len}"
                        )));
                    }
                    if src_buf.as_device_ptr() != dst_ptr {
                        // SAFETY: Caller guarantees `dst_ptr` holds `out_len * 4` bytes on this context.
                        unsafe {
                            kernels.session.copy_dtod_async(
                                dst_ptr,
                                src_buf.as_device_ptr(),
                                out_len * 4,
                                raw_stream,
                            )?;
                        }
                    }
                }
                Ok(())
            })();
            kernels.set_active_stream(prev_stream);
            res
        })?;

        self.graph = Some(CachedAutogradGraph {
            _stream: stream,
            exec,
            arena,
            bound_inputs: inputs.to_vec(),
            bound_outputs: outputs.to_vec(),
            launches_per_call,
        });
        Ok(())
    }
}

struct GpuFnCtx<'a, 'b, 'c> {
    kernels: &'a GpuKernelLib<'b>,
    fused: Option<&'a CompiledFusedModule>,
    arena: Option<&'c mut BufferArena>,
    module: &'a Module,
    func: &'a Function,
    dim_env: BTreeMap<DimVarId, DimExpr>,
    loop_env: BTreeMap<String, u64>,
    env: BTreeMap<ValueId, GpuVal>,
    t158_sources: BTreeMap<ValueId, ValueId>,
    /// Compact 2-bit packed `t1.58` 3D `[E, D0, D1]` expert weights `(u8_buf, orig_shape, transposed_12)`
    /// avoiding 16x-larger FP32 dequantization & transpose scratch buffers in `GroupedMatMul`.
    packed_t158_3d: HashMap<ValueId, (Rc<DeviceBuffer>, Vec<usize>, bool)>,
    /// Lazy 3D `[E, D0, D1]` transposed `(1, 2)` view `(f32_buf, orig_shape)` fused directly into
    /// `f32_to_half_t3d` inside `Op::GroupedMatMul`.
    lazy_t3d_f32: HashMap<ValueId, (Rc<DeviceBuffer>, Vec<usize>)>,
    /// Values backed by immutable cached `ConstTensor` buffers (must never be overwritten in-place).
    const_vals: HashSet<ValueId>,
    out_overrides: HashMap<ValueId, Rc<DeviceBuffer>>,
    launches: &'a mut u64,
}

/// Returns true iff every transitive consumer of `root` in `func`'s entry block is only
/// `MoveTier`, `UnpackT158`, `Transpose(1,2)`, or the `rhs` of `GroupedMatMul` (and not returned).
fn is_grouped_mm_rhs_only(func: &Function, root: ValueId) -> bool {
    let Some(entry) = func.blocks.get(BlockId(0)) else {
        return false;
    };
    let Terminator::Return(ret_id) = entry.terminator;
    let mut work = vec![root];
    let mut seen: HashSet<ValueId> = HashSet::new();
    let mut found_gmm = false;
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if v == ret_id {
            return false;
        }
        for &iid in &entry.insts {
            let Some(inst) = func.insts.get(iid) else {
                continue;
            };
            let mut uses = Vec::new();
            collect_inst_uses(func, iid, &mut uses);
            if !uses.contains(&v) {
                continue;
            }
            match &inst.op {
                Op::MoveTier { .. } | Op::UnpackT158 { .. } => {
                    work.push(inst.result);
                }
                Op::Transpose { dim0, dim1, .. }
                    if (*dim0 == 1 && *dim1 == 2) || (*dim0 == 2 && *dim1 == 1) =>
                {
                    work.push(inst.result);
                }
                Op::GroupedMatMul { lhs, rhs } if *rhs == v && *lhs != v => {
                    found_gmm = true;
                }
                _ => return false,
            }
        }
    }
    found_gmm
}

impl GpuFnCtx<'_, '_, '_> {
    fn get(&self, id: ValueId) -> Result<&GpuVal, RuntimeError> {
        self.env
            .get(&id)
            .ok_or_else(|| RuntimeError::InvalidArgument(format!("missing GPU SSA value {id}")))
    }

    fn alloc_buf(&mut self, bytes: usize) -> Result<Rc<DeviceBuffer>, RuntimeError> {
        match &mut self.arena {
            Some(a) => a.alloc_bytes(self.kernels.session, bytes),
            None => Ok(Rc::new(self.kernels.session.alloc_bytes(bytes)?)),
        }
    }

    /// Allocate output buffer for SSA value `id`, writing directly into caller's pre-allocated
    /// `out_overrides` buffer when `id` is a bound function output!
    fn alloc_for(&mut self, id: ValueId, bytes: usize) -> Result<Rc<DeviceBuffer>, RuntimeError> {
        if let Some(ov) = self.out_overrides.get(&id)
            && ov.byte_len() == bytes
        {
            return Ok(Rc::clone(ov));
        }
        self.alloc_buf(bytes)
    }

    fn alloc_u32(&mut self, data: &[u32]) -> Result<Rc<DeviceBuffer>, RuntimeError> {
        match &mut self.arena {
            Some(a) => a.alloc_u32(self.kernels.session, data),
            None => Ok(Rc::new(self.kernels.session.alloc_and_upload_u32(data)?)),
        }
    }

    fn alloc_const(
        &mut self,
        data: &ConstTensorData,
        shape: Vec<usize>,
        tier: MemoryTier,
    ) -> Result<GpuVal, RuntimeError> {
        match &mut self.arena {
            Some(a) => a.alloc_const(self.kernels.session, data, shape, tier),
            None => upload_const(self.kernels.session, data, shape, tier),
        }
    }

    fn eval_block(
        &mut self,
        insts: &[InstId],
        block_plan: Option<&BlockFusionPlan>,
        keep_alive: &[ValueId],
    ) -> Result<(), RuntimeError> {
        let keep_set: HashSet<ValueId> = keep_alive.iter().copied().collect();
        let mut block_defs: HashSet<ValueId> = HashSet::new();
        for &iid in insts {
            if let Some(inst) = self.func.insts.get(iid) {
                block_defs.insert(inst.result);
            }
        }

        match (block_plan, self.fused) {
            (Some(bp), Some(fused)) => {
                // Compute exact last-use step for every block-local ValueId so dead GPU buffers
                // drop immediately and are recycled by `BufferArena` (3x-5x lower peak VRAM!).
                let mut last_use: HashMap<ValueId, usize> = HashMap::new();
                for (s_idx, step) in bp.steps.iter().enumerate() {
                    let mut uses = Vec::new();
                    match step {
                        ExecStep::Single(iid) => collect_inst_uses(self.func, *iid, &mut uses),
                        ExecStep::FusedElem(cidx) => {
                            if let Some(c) = bp.elem_clusters.get(*cidx) {
                                for fi in &c.inputs {
                                    uses.push(fi.value);
                                }
                            }
                        }
                        ExecStep::FusedRowReduce(ridx) => {
                            if let Some(c) = bp.reduce_clusters.get(*ridx) {
                                for fi in &c.inputs {
                                    uses.push(fi.value);
                                }
                                for fi in &c.post_inputs {
                                    uses.push(fi.value);
                                }
                            }
                        }
                        ExecStep::FusedGemm(gidx) => {
                            if let Some(c) = bp.gemm_clusters.get(*gidx) {
                                uses.push(c.lhs);
                                uses.push(c.rhs);
                                if let Some(a) = c.acc {
                                    uses.push(a);
                                }
                            }
                        }
                        ExecStep::FusedTcGemm(tc_idx) => {
                            if let Some(c) = bp.tc_gemm_clusters.get(*tc_idx) {
                                uses.push(c.lhs);
                                uses.push(c.rhs);
                                for ei in &c.epilogue_inputs {
                                    uses.push(ei.value);
                                }
                            }
                        }
                    }
                    for u in uses {
                        last_use.insert(u, s_idx);
                    }
                }
                let mut evict_at: HashMap<usize, Vec<ValueId>> = HashMap::new();
                for (&v, &step_idx) in &last_use {
                    if block_defs.contains(&v) && !keep_set.contains(&v) {
                        evict_at.entry(step_idx).or_default().push(v);
                    }
                }
                // Also immediately evict any 0-use block-local value at the step that defines it!
                for (s_idx, step) in bp.steps.iter().enumerate() {
                    let mut defs = Vec::new();
                    match step {
                        ExecStep::Single(iid) => {
                            if let Some(inst) = self.func.insts.get(*iid) {
                                defs.push(inst.result);
                            }
                        }
                        ExecStep::FusedElem(cidx) => {
                            if let Some(c) = bp.elem_clusters.get(*cidx) {
                                defs.extend(c.outputs.iter().map(|o| o.value));
                            }
                        }
                        ExecStep::FusedRowReduce(ridx) => {
                            if let Some(c) = bp.reduce_clusters.get(*ridx) {
                                defs.push(c.output.value);
                            }
                        }
                        ExecStep::FusedGemm(gidx) => {
                            if let Some(c) = bp.gemm_clusters.get(*gidx) {
                                defs.push(c.output);
                            }
                        }
                        ExecStep::FusedTcGemm(tc_idx) => {
                            if let Some(c) = bp.tc_gemm_clusters.get(*tc_idx) {
                                defs.extend(c.outputs.iter().map(|o| o.value));
                            }
                        }
                    }
                    for v in defs {
                        if !last_use.contains_key(&v) && !keep_set.contains(&v) {
                            evict_at.entry(s_idx).or_default().push(v);
                        }
                    }
                }

                let mut deferred_evict: HashSet<ValueId> = HashSet::new();
                for (s_idx, step) in bp.steps.iter().enumerate() {
                    match step {
                        ExecStep::Single(iid) => self.eval_single_inst(*iid)?,
                        ExecStep::FusedElem(cidx) => {
                            let cluster = bp.elem_clusters.get(*cidx).ok_or_else(|| {
                                RuntimeError::InvalidArgument(
                                    "fused elem cluster index out of range".to_owned(),
                                )
                            })?;
                            let dead_here = evict_at.get(&s_idx).map_or(&[][..], Vec::as_slice);
                            self.eval_elem_cluster(fused, cluster, dead_here)?;
                        }
                        ExecStep::FusedRowReduce(ridx) => {
                            let cluster = bp.reduce_clusters.get(*ridx).ok_or_else(|| {
                                RuntimeError::InvalidArgument(
                                    "fused row-reduce cluster index out of range".to_owned(),
                                )
                            })?;
                            self.eval_row_reduce_cluster(fused, cluster)?;
                        }
                        ExecStep::FusedGemm(gidx) => {
                            let cluster = bp.gemm_clusters.get(*gidx).ok_or_else(|| {
                                RuntimeError::InvalidArgument(
                                    "fused gemm cluster index out of range".to_owned(),
                                )
                            })?;
                            self.eval_gemm_cluster(cluster)?;
                        }
                        ExecStep::FusedTcGemm(tc_idx) => {
                            let cluster = bp.tc_gemm_clusters.get(*tc_idx).ok_or_else(|| {
                                RuntimeError::InvalidArgument(
                                    "fused tc gemm cluster index out of range".to_owned(),
                                )
                            })?;
                            let dead_here = evict_at.get(&s_idx).map_or(&[][..], Vec::as_slice);
                            self.eval_tc_gemm_cluster(fused, cluster, dead_here)?;
                        }
                    }
                    if let Some(dead) = evict_at.get(&s_idx) {
                        for v in dead {
                            self.packed_t158_3d.remove(v);
                            self.lazy_t3d_f32.remove(v);
                            if let Some(old_src) = self.t158_sources.remove(v)
                                && deferred_evict.contains(&old_src)
                                && !self
                                    .t158_sources
                                    .iter()
                                    .any(|(k_id, s)| *s == old_src && self.env.contains_key(k_id))
                            {
                                deferred_evict.remove(&old_src);
                                self.env.remove(&old_src);
                            }
                            // Keep a t1.58 origin only while some STILL-LIVE value aliases it;
                            // mark it deferred so it drops the instant its last alias dies!
                            let aliased_by_live = self
                                .t158_sources
                                .iter()
                                .any(|(k_id, src)| src == v && self.env.contains_key(k_id));
                            if aliased_by_live {
                                deferred_evict.insert(*v);
                            } else {
                                self.env.remove(v);
                            }
                        }
                    }
                }
                Ok(())
            }
            _ => {
                for &iid in insts {
                    self.eval_single_inst(iid)?;
                }
                Ok(())
            }
        }
    }

    fn eval_single_inst(&mut self, iid: InstId) -> Result<(), RuntimeError> {
        let inst =
            self.func.insts.get(iid).ok_or_else(|| {
                RuntimeError::InvalidArgument("missing IR instruction".to_owned())
            })?;
        let res_def = self
            .func
            .values
            .get(inst.result)
            .ok_or_else(|| RuntimeError::InvalidArgument("missing ValueDef".to_owned()))?;
        let res_vty = self
            .module
            .value_type_of(res_def.ty)
            .ok_or_else(|| RuntimeError::InvalidArgument("missing TypeId".to_owned()))?;

        let out_val = self.eval_op(iid, inst.result, &inst.op, res_vty)?;
        self.env.insert(inst.result, out_val);
        Ok(())
    }

    fn eval_elem_cluster(
        &mut self,
        fused: &CompiledFusedModule,
        cluster: &FusedElemCluster,
        dead_at_step: &[ValueId],
    ) -> Result<(), RuntimeError> {
        let out_shape = resolve_shape(&cluster.shape, &self.dim_env, self.func)?;
        let n: usize = out_shape.iter().product();
        let mut in_ptrs = Vec::with_capacity(cluster.inputs.len());
        for fi in &cluster.inputs {
            let (_, _, _, buf) = self.get(fi.value)?.as_b32_buf()?;
            in_ptrs.push(buf.as_device_ptr());
        }
        // Safe in-place buffer reuse when a single-output elementwise cluster consumes a dead
        // full-shape local buffer with no other live aliases (every thread reads idx before writing idx!).
        let inplace_buf: Option<Rc<DeviceBuffer>> = if cluster.outputs.len() == 1
            && !self.out_overrides.contains_key(&cluster.outputs[0].value)
        {
            cluster.inputs.iter().find_map(|fi| {
                if fi.broadcast != strata_opt::BroadcastMode::Full
                    || !dead_at_step.contains(&fi.value)
                    || self.const_vals.contains(&fi.value)
                {
                    return None;
                }
                // Ensure every occurrence of `fi.value` in `cluster.inputs` is 1-to-1 Full.
                if cluster.inputs.iter().any(|other| {
                    other.value == fi.value && other.broadcast != strata_opt::BroadcastMode::Full
                }) {
                    return None;
                }
                let GpuVal::F32 { buf, .. } = self.get(fi.value).ok()? else {
                    return None;
                };
                let expected_rc = if self.arena.is_some() { 2 } else { 1 };
                if Rc::strong_count(buf) == expected_rc && buf.byte_len() == n * 4 {
                    Some(Rc::clone(buf))
                } else {
                    None
                }
            })
        } else {
            None
        };
        let mut out_bufs = Vec::with_capacity(cluster.outputs.len());
        let mut out_tiers = Vec::with_capacity(cluster.outputs.len());
        for (o_idx, fo) in cluster.outputs.iter().enumerate() {
            let tier = self
                .func
                .values
                .get(fo.value)
                .and_then(|vd| self.module.value_type_of(vd.ty))
                .and_then(|vt| vt.as_tensor())
                .map_or(MemoryTier::Reg, |t| t.tier);
            if o_idx == 0
                && let Some(ref reused) = inplace_buf
            {
                out_bufs.push(Rc::clone(reused));
            } else {
                out_bufs.push(self.alloc_for(fo.value, n * 4)?);
            }
            out_tiers.push(tier);
        }
        let vals = launch_elem_cluster(
            self.kernels,
            fused,
            cluster,
            &in_ptrs,
            &out_shape,
            &out_bufs,
            &out_tiers,
        )?;
        *self.launches += 1;
        for (fo, val) in cluster.outputs.iter().zip(vals) {
            self.env.insert(fo.value, val);
        }
        Ok(())
    }

    fn eval_row_reduce_cluster(
        &mut self,
        fused: &CompiledFusedModule,
        cluster: &FusedRowReduceCluster,
    ) -> Result<(), RuntimeError> {
        let pre_shape = resolve_shape(&cluster.pre_shape, &self.dim_env, self.func)?;
        let cols = *pre_shape.last().ok_or_else(|| {
            RuntimeError::InvalidArgument("row-reduce cluster has rank-0 shape".to_owned())
        })?;
        let total: usize = pre_shape.iter().product();
        let rows = total.checked_div(cols).unwrap_or(0);
        let mut out_shape = pre_shape;
        if let Some(last) = out_shape.last_mut() {
            *last = 1;
        }
        let mut pre_ptrs = Vec::with_capacity(cluster.inputs.len());
        for fi in &cluster.inputs {
            let (_, _, _, buf) = self.get(fi.value)?.as_b32_buf()?;
            pre_ptrs.push(buf.as_device_ptr());
        }
        let mut post_ptrs = Vec::with_capacity(cluster.post_inputs.len());
        for fi in &cluster.post_inputs {
            let (_, _, _, buf) = self.get(fi.value)?.as_b32_buf()?;
            post_ptrs.push(buf.as_device_ptr());
        }
        let out_tier = self
            .func
            .values
            .get(cluster.output.value)
            .and_then(|vd| self.module.value_type_of(vd.ty))
            .and_then(|vt| vt.as_tensor())
            .map_or(MemoryTier::Reg, |t| t.tier);
        let out_buf = self.alloc_for(cluster.output.value, rows.max(1) * 4)?;
        let val = launch_row_reduce_cluster(
            self.kernels,
            fused,
            cluster,
            &pre_ptrs,
            &post_ptrs,
            rows as u32,
            cols as u32,
            out_shape,
            out_tier,
            out_buf,
        )?;
        *self.launches += 1;
        self.env.insert(cluster.output.value, val);
        Ok(())
    }

    fn eval_gemm_cluster(&mut self, cluster: &FusedGemmCluster) -> Result<(), RuntimeError> {
        let lv = self.get(cluster.lhs)?.clone();
        let rv = self.get(cluster.rhs)?.clone();
        let (a_shape, _, _, a_buf) = lv.as_b32_buf()?;
        let (b_shape, _, _, b_buf) = rv.as_b32_buf()?;
        let (m, k_dim) = if cluster.trans_a {
            (a_shape[1], a_shape[0])
        } else {
            (a_shape[0], a_shape[1])
        };
        let n = if cluster.trans_b {
            b_shape[0]
        } else {
            b_shape[1]
        };
        let acc_ptr = match cluster.acc {
            Some(aid) => {
                let (_, _, _, acc_buf) = self.get(aid)?.as_b32_buf()?;
                acc_buf.as_device_ptr()
            }
            None => 0_u64,
        };
        let mut flags = 0_u32;
        if cluster.trans_a {
            flags |= 1;
        }
        if cluster.trans_b {
            flags |= 2;
        }
        if cluster.acc.is_some() {
            flags |= 4;
        }
        if cluster.out_dtype == DType::Bf16 {
            flags |= 8;
        }
        let out_tier = self
            .func
            .values
            .get(cluster.output)
            .and_then(|vd| self.module.value_type_of(vd.ty))
            .and_then(|vt| vt.as_tensor())
            .map_or(MemoryTier::Reg, |t| t.tier);
        let out_buf = self.alloc_for(cluster.output, m * n * 4)?;
        self.kernels.gemm_ext_f32(
            a_buf,
            b_buf,
            &out_buf,
            acc_ptr,
            m as u32,
            k_dim as u32,
            n as u32,
            flags,
        )?;
        *self.launches += 1;
        self.env.insert(
            cluster.output,
            GpuVal::F32 {
                shape: vec![m, n],
                tier: out_tier,
                logical_dtype: cluster.out_dtype,
                buf: out_buf,
            },
        );
        Ok(())
    }

    fn eval_tc_gemm_cluster(
        &mut self,
        fused: &CompiledFusedModule,
        cluster: &FusedTcGemmCluster,
        dead_at_step: &[ValueId],
    ) -> Result<(), RuntimeError> {
        let lv = self.get(cluster.lhs)?.clone();
        let rv = self.get(cluster.rhs)?.clone();
        let (a_shape, _, _, a_buf) = lv.as_b32_buf()?;
        let (b_shape, _, _, b_buf) = rv.as_b32_buf()?;
        let (m, k_dim) = if cluster.lhs_prologue.is_transposed() {
            (a_shape[1], a_shape[0])
        } else {
            (a_shape[0], a_shape[1])
        };
        let n = if cluster.rhs_prologue.is_transposed() {
            b_shape[0]
        } else {
            b_shape[1]
        };

        let mut epi_ptrs = Vec::with_capacity(cluster.epilogue_inputs.len());
        for ei in &cluster.epilogue_inputs {
            let (_, _, _, ebuf) = self.get(ei.value)?.as_b32_buf()?;
            epi_ptrs.push(ebuf.as_device_ptr());
        }
        // Safe in-place reuse of a dead Full-shape epilogue input (e.g., multi-layer dW accumulator)
        // when it is distinct from GEMM operands A and B (read only after K-loop, 1-to-1 per tile).
        let inplace_buf: Option<Rc<DeviceBuffer>> = if cluster.outputs.len() == 1
            && !self.out_overrides.contains_key(&cluster.outputs[0].value)
        {
            cluster.epilogue_inputs.iter().find_map(|ei| {
                if ei.broadcast != strata_opt::BroadcastMode::Full
                    || ei.value == cluster.lhs
                    || ei.value == cluster.rhs
                    || !dead_at_step.contains(&ei.value)
                    || self.const_vals.contains(&ei.value)
                {
                    return None;
                }
                if cluster.epilogue_inputs.iter().any(|other| {
                    other.value == ei.value && other.broadcast != strata_opt::BroadcastMode::Full
                }) {
                    return None;
                }
                let GpuVal::F32 { buf, .. } = self.get(ei.value).ok()? else {
                    return None;
                };
                let expected_rc = if self.arena.is_some() { 2 } else { 1 };
                if Rc::strong_count(buf) == expected_rc && buf.byte_len() == m * n * 4 {
                    Some(Rc::clone(buf))
                } else {
                    None
                }
            })
        } else {
            None
        };
        let mut out_bufs = Vec::with_capacity(cluster.outputs.len());
        let mut out_tiers = Vec::with_capacity(cluster.outputs.len());
        for (o_idx, fo) in cluster.outputs.iter().enumerate() {
            let tier = self
                .func
                .values
                .get(fo.value)
                .and_then(|vd| self.module.value_type_of(vd.ty))
                .and_then(|vt| vt.as_tensor())
                .map_or(MemoryTier::Reg, |t| t.tier);
            if o_idx == 0
                && let Some(ref reused) = inplace_buf
            {
                out_bufs.push(Rc::clone(reused));
            } else {
                out_bufs.push(self.alloc_for(fo.value, m * n * 4)?);
            }
            out_tiers.push(tier);
        }

        let vals = launch_tc_gemm_cluster(
            self.kernels,
            fused,
            cluster,
            a_buf.as_device_ptr(),
            b_buf.as_device_ptr(),
            &epi_ptrs,
            &out_bufs,
            &out_tiers,
            m as u32,
            k_dim as u32,
            n as u32,
        )?;
        *self.launches += 1;
        for (fo, val) in cluster.outputs.iter().zip(vals) {
            self.env.insert(fo.value, val);
        }
        Ok(())
    }

    fn eval_op(
        &mut self,
        inst_id: InstId,
        result_id: ValueId,
        op: &Op,
        res_vty: &strata_types::ValueType,
    ) -> Result<GpuVal, RuntimeError> {
        let k = self.kernels;
        match op {
            Op::ConstTensor { data } => {
                let tty = res_vty.as_tensor().ok_or_else(|| {
                    RuntimeError::InvalidArgument("ConstTensor must have Tensor type".to_owned())
                })?;
                let shape = resolve_shape(&tty.shape, &self.dim_env, self.func)?;
                self.const_vals.insert(result_id);
                self.alloc_const(data, shape, tty.tier)
            }
            Op::Fill { scalar } => {
                let tty = res_vty.as_tensor().ok_or_else(|| {
                    RuntimeError::InvalidArgument("Fill must have Tensor type".to_owned())
                })?;
                let shape = resolve_shape(&tty.shape, &self.dim_env, self.func)?;
                let len: usize = shape.iter().product();
                match tty.dtype {
                    DType::I32 => {
                        let buf = self.alloc_u32(&vec![*scalar as i32 as u32; len])?;
                        Ok(GpuVal::I32 {
                            shape,
                            tier: tty.tier,
                            buf,
                        })
                    }
                    DType::F32 | DType::Bf16 | DType::Fp8E4m3 | DType::Fp8E5m2 => {
                        let buf = self.alloc_buf(len * 4)?;
                        k.fill_f32(&buf, *scalar as f32, len as u32)?;
                        *self.launches += 1;
                        Ok(GpuVal::F32 {
                            shape,
                            tier: tty.tier,
                            logical_dtype: tty.dtype,
                            buf,
                        })
                    }
                    DType::T1_58
                    | DType::U2
                    | DType::Fp4
                    | DType::BitPlane { .. }
                    | DType::ProceduralWeight { .. } => {
                        let buf = self.alloc_buf(len * 4)?;
                        k.fill_f32(&buf, *scalar as f32, len as u32)?;
                        *self.launches += 1;
                        Ok(GpuVal::SubByte {
                            shape,
                            tier: tty.tier,
                            dtype: tty.dtype,
                            layout: TernaryLayout::Radix3x5,
                            f32_buf: buf,
                            radix_buf: None,
                        })
                    }
                }
            }
            Op::MoveTier { src, to, .. } => {
                if let Some(&orig) = self.t158_sources.get(src) {
                    self.t158_sources.insert(result_id, orig);
                }
                if let Some(p3d) = self.packed_t158_3d.get(src).cloned() {
                    self.packed_t158_3d.insert(result_id, p3d);
                }
                if let Some(lt3d) = self.lazy_t3d_f32.get(src).cloned() {
                    self.lazy_t3d_f32.insert(result_id, lt3d);
                }
                if self.const_vals.contains(src) {
                    self.const_vals.insert(result_id);
                }
                Ok(self.get(*src)?.with_tier(*to))
            }
            Op::Cast { input, target } => {
                let mut val = self.get(*input)?.with_tier(MemoryTier::Reg);
                if let GpuVal::F32 {
                    shape,
                    logical_dtype,
                    buf,
                    ..
                } = &mut val
                {
                    if *target == DType::Bf16 && *logical_dtype != DType::Bf16 {
                        let n: usize = shape.iter().product();
                        let rounded = self.alloc_buf(n * 4)?;
                        k.round_bf16_f32(buf, &rounded, n as u32)?;
                        *self.launches += 1;
                        *buf = rounded;
                    }
                    *logical_dtype = *target;
                }
                Ok(val)
            }
            Op::UnpackT158 { input, target } | Op::UnpackSubByte { input, target } => {
                let orig = self.t158_sources.get(input).copied().unwrap_or(*input);
                self.t158_sources.insert(result_id, orig);
                if let Some(p3d) = self
                    .packed_t158_3d
                    .get(input)
                    .or_else(|| self.packed_t158_3d.get(&orig))
                    .cloned()
                {
                    self.packed_t158_3d.insert(result_id, p3d);
                }
                match self.get(orig)? {
                    GpuVal::SubByte {
                        shape,
                        tier,
                        f32_buf,
                        ..
                    } => Ok(GpuVal::F32 {
                        shape: shape.clone(),
                        tier: *tier,
                        logical_dtype: *target,
                        buf: Rc::clone(f32_buf),
                    }),
                    _ => Err(RuntimeError::InvalidArgument(
                        "Unpack expects SubByte/T158 tensor on GPU".to_owned(),
                    )),
                }
            }
            Op::PackT158 { input } => {
                self.eval_pack_subbyte(result_id, *input, DType::T1_58, TernaryLayout::Radix3x5)
            }
            Op::PackT158Layout { input, layout } => {
                self.eval_pack_subbyte(result_id, *input, DType::T1_58, *layout)
            }
            Op::PackSubByte { input, target } => {
                self.eval_pack_subbyte(result_id, *input, *target, TernaryLayout::Radix3x5)
            }
            Op::MatMul { lhs, rhs } => self.eval_matmul(result_id, *lhs, *rhs),
            Op::Binary { kind, lhs, rhs } => self.eval_binary(result_id, *kind, *lhs, *rhs),
            Op::Unary { kind, input } => self.eval_unary(result_id, *kind, *input),
            Op::Reduce { kind, input, axis } => self.eval_reduce(result_id, *kind, *input, *axis),
            Op::Broadcast { input, target } => {
                let target_shape = resolve_shape(target, &self.dim_env, self.func)?;
                let src = self.get(*input)?.clone();
                let (in_shape, _, _, in_buf) = src.as_b32_buf()?;
                let rank = target_shape.len();
                let in_strides_raw = row_major_strides(in_shape);
                let mut meta = Vec::with_capacity(rank * 2);
                for &d in &target_shape {
                    meta.push(d as u32);
                }
                for (st, &dim) in in_strides_raw.iter().zip(in_shape) {
                    meta.push(if dim == 1 { 0 } else { *st as u32 });
                }
                let total: usize = target_shape.iter().product();
                let d_meta = self.alloc_u32(&meta)?;
                let out_buf = self.alloc_buf(total * 4)?;
                k.broadcast_nd(in_buf, &out_buf, &d_meta, total as u32, rank as u32)?;
                *self.launches += 1;
                src.wrap_b32_like(target_shape, MemoryTier::Reg, out_buf)
            }
            Op::Reshape { input, target } => {
                if self.const_vals.contains(input) {
                    self.const_vals.insert(result_id);
                }
                let target_shape = resolve_shape(target, &self.dim_env, self.func)?;
                let src = self.get(*input)?.clone();
                match src {
                    GpuVal::F32 {
                        logical_dtype, buf, ..
                    } => Ok(GpuVal::F32 {
                        shape: target_shape,
                        tier: MemoryTier::Reg,
                        logical_dtype,
                        buf,
                    }),
                    GpuVal::I32 { buf, .. } => Ok(GpuVal::I32 {
                        shape: target_shape,
                        tier: MemoryTier::Reg,
                        buf,
                    }),
                    GpuVal::SubByte {
                        dtype,
                        layout,
                        f32_buf,
                        radix_buf,
                        ..
                    } => Ok(GpuVal::SubByte {
                        shape: target_shape,
                        tier: MemoryTier::Reg,
                        dtype,
                        layout,
                        f32_buf,
                        radix_buf,
                    }),
                    GpuVal::Jagged(_) | GpuVal::Tuple(_) => Err(RuntimeError::InvalidArgument(
                        "Reshape requires dense tensor".to_owned(),
                    )),
                }
            }
            Op::Transpose { input, dim0, dim1 } => {
                let src = self.get(*input)?.clone();
                let (in_shape, _, _, in_buf) = src.as_b32_buf()?;
                let (a0, a1) = if dim0 < dim1 {
                    (*dim0, *dim1)
                } else {
                    (*dim1, *dim0)
                };
                let mut out_shape = in_shape.to_vec();
                out_shape.swap(a0, a1);
                let tc_mode = self.fused.is_some_and(CompiledFusedModule::tc_forced);
                // Zero-allocation lazy 3D `(1, 2)` transpose view for `GroupedMatMul` expert weights!
                if tc_mode
                    && in_shape.len() == 3
                    && a0 == 1
                    && a1 == 2
                    && let GpuVal::F32 { buf: rc_buf, .. } = &src
                {
                    if let Some((u8_buf, orig_sh, was_t)) = self.packed_t158_3d.get(input).cloned()
                    {
                        self.packed_t158_3d
                            .insert(result_id, (u8_buf, orig_sh, !was_t));
                        return src.wrap_b32_like(out_shape, MemoryTier::Reg, Rc::clone(rc_buf));
                    }
                    if is_grouped_mm_rhs_only(self.func, result_id) {
                        self.lazy_t3d_f32
                            .insert(result_id, (Rc::clone(rc_buf), in_shape.to_vec()));
                        return src.wrap_b32_like(out_shape, MemoryTier::Reg, Rc::clone(rc_buf));
                    }
                }
                let total: usize = out_shape.iter().product();
                let out_buf = self.alloc_for(result_id, total * 4)?;
                if in_shape.len() == 2 {
                    k.transpose_f32(in_buf, &out_buf, in_shape[0] as u32, in_shape[1] as u32)?;
                } else {
                    let outer: usize = in_shape[..a0].iter().product();
                    let d0 = in_shape[a0];
                    let mid: usize = in_shape[a0 + 1..a1].iter().product();
                    let d1 = in_shape[a1];
                    let inner: usize = in_shape[a1 + 1..].iter().product();
                    k.transpose_nd(
                        in_buf,
                        &out_buf,
                        outer as u32,
                        d0 as u32,
                        mid as u32,
                        d1 as u32,
                        inner as u32,
                    )?;
                }
                *self.launches += 1;
                src.wrap_b32_like(out_shape, MemoryTier::Reg, out_buf)
            }
            Op::Slice {
                input,
                axis,
                start,
                len,
            } => {
                let start_u64 = match start {
                    SliceStart::Const(v) => *v,
                    SliceStart::Dim(d) => resolve_dim_u64(d, &self.dim_env, self.func)?,
                    SliceStart::LoopVar { var, scale, bias } => {
                        let iv = *self.loop_env.get(var).ok_or_else(|| {
                            RuntimeError::InvalidArgument(format!("unbound loop var `{var}`"))
                        })?;
                        iv.saturating_mul(*scale).saturating_add(*bias)
                    }
                };
                let len_u = resolve_dim_u64(len, &self.dim_env, self.func)? as usize;
                let src = self.get(*input)?.clone();
                let (in_shape, _, _, in_buf) = src.as_b32_buf()?;
                let outer: usize = in_shape[..*axis].iter().product();
                let in_ax = in_shape[*axis];
                let inner: usize = in_shape[*axis + 1..].iter().product();
                let mut out_shape = in_shape.to_vec();
                out_shape[*axis] = len_u;
                let total: usize = out_shape.iter().product();
                let out_buf = self.alloc_buf(total * 4)?;
                k.slice_nd(
                    in_buf,
                    &out_buf,
                    outer as u32,
                    in_ax as u32,
                    len_u as u32,
                    inner as u32,
                    start_u64 as u32,
                )?;
                *self.launches += 1;
                src.wrap_b32_like(out_shape, MemoryTier::Reg, out_buf)
            }
            Op::Concat { lhs, rhs, axis } => {
                let l = self.get(*lhs)?.clone();
                let r = self.get(*rhs)?.clone();
                let (l_shape, _, _, l_buf) = l.as_b32_buf()?;
                let (r_shape, _, _, r_buf) = r.as_b32_buf()?;
                let outer: usize = l_shape[..*axis].iter().product();
                let lhs_ax = l_shape[*axis];
                let rhs_ax = r_shape[*axis];
                let inner: usize = l_shape[*axis + 1..].iter().product();
                let mut out_shape = l_shape.to_vec();
                out_shape[*axis] = lhs_ax + rhs_ax;
                let total: usize = out_shape.iter().product();
                let out_buf = self.alloc_buf(total * 4)?;
                k.concat_nd(
                    l_buf,
                    r_buf,
                    &out_buf,
                    outer as u32,
                    lhs_ax as u32,
                    rhs_ax as u32,
                    inner as u32,
                )?;
                *self.launches += 1;
                l.wrap_b32_like(out_shape, MemoryTier::Reg, out_buf)
            }
            Op::Gather { src, indices, axis } => {
                let sv = self.get(*src)?.clone();
                let iv = self.get(*indices)?.clone();
                let (s_shape, _, _, s_buf) = sv.as_b32_buf()?;
                let GpuVal::I32 {
                    shape: idx_shape,
                    buf: idx_buf,
                    ..
                } = iv
                else {
                    return Err(RuntimeError::InvalidArgument(
                        "Gather indices must be I32 tensor".to_owned(),
                    ));
                };
                let idx_len: usize = idx_shape.iter().product();
                let outer: usize = s_shape[..*axis].iter().product();
                let src_ax = s_shape[*axis];
                let inner: usize = s_shape[*axis + 1..].iter().product();
                let mut out_shape = s_shape.to_vec();
                out_shape[*axis] = idx_len;
                let total: usize = out_shape.iter().product();
                let out_buf = self.alloc_buf(total * 4)?;
                k.gather_nd(
                    s_buf,
                    &idx_buf,
                    &out_buf,
                    outer as u32,
                    src_ax as u32,
                    idx_len as u32,
                    inner as u32,
                )?;
                *self.launches += 1;
                sv.wrap_b32_like(out_shape, MemoryTier::Reg, out_buf)
            }
            Op::ScatterAdd {
                dst,
                indices,
                src,
                axis,
            } => {
                let dv = self.get(*dst)?.clone();
                let sv = self.get(*src)?.clone();
                let iv = self.get(*indices)?.clone();
                let (
                    GpuVal::F32 {
                        shape: d_shape,
                        logical_dtype,
                        buf: d_buf,
                        ..
                    },
                    GpuVal::F32 { buf: s_buf, .. },
                    GpuVal::I32 {
                        shape: idx_shape,
                        buf: idx_buf,
                        ..
                    },
                ) = (&dv, &sv, &iv)
                else {
                    return Err(RuntimeError::InvalidArgument(
                        "ScatterAdd requires float dst/src and I32 indices".to_owned(),
                    ));
                };
                let total: usize = d_shape.iter().product();
                let out_buf = self.alloc_buf(total * 4)?;
                // SAFETY: `k.active_stream()` is either null (default stream) or a live stream on this session.
                unsafe {
                    out_buf.copy_from_device_async(d_buf, total * 4, k.active_stream())?;
                }
                let outer: usize = d_shape[..*axis].iter().product();
                let dst_ax = d_shape[*axis];
                let idx_len: usize = idx_shape.iter().product();
                let inner: usize = d_shape[*axis + 1..].iter().product();
                k.scatter_add_nd(
                    s_buf,
                    idx_buf,
                    &out_buf,
                    outer as u32,
                    dst_ax as u32,
                    idx_len as u32,
                    inner as u32,
                )?;
                *self.launches += 1;
                Ok(GpuVal::F32 {
                    shape: d_shape.clone(),
                    tier: MemoryTier::Reg,
                    logical_dtype: *logical_dtype,
                    buf: out_buf,
                })
            }
            Op::RouteTopK { logits, top_k } => {
                let lv = self.get(*logits)?.clone();
                gpu_route_topk(k, &lv, *top_k, self.launches)
            }
            Op::JaggedGather {
                src,
                route,
                weighted,
            } => {
                let sv = self.get(*src)?.clone();
                let rv = self.get(*route)?.clone();
                let (
                    GpuVal::F32 {
                        shape: s_shape,
                        logical_dtype,
                        buf: s_buf,
                        ..
                    },
                    GpuVal::Jagged(j),
                ) = (&sv, &rv)
                else {
                    return Err(RuntimeError::InvalidArgument(
                        "JaggedGather requires float [T, D] src and Jagged route".to_owned(),
                    ));
                };
                let d = s_shape[1];
                let total_slots = j.num_tokens * j.top_k;
                let out_buf = self.alloc_buf(total_slots * d * 4)?;
                k.jagged_gather_gen(
                    s_buf,
                    &j.tok_ids,
                    &j.gates,
                    &out_buf,
                    total_slots as u32,
                    d as u32,
                    *weighted,
                )?;
                *self.launches += 1;
                Ok(GpuVal::Jagged(GpuJagged {
                    dtype: *logical_dtype,
                    tier: MemoryTier::Reg,
                    num_tokens: j.num_tokens,
                    num_experts: j.num_experts,
                    top_k: j.top_k,
                    hidden_dim: Some(d),
                    offsets: Rc::clone(&j.offsets),
                    tok_ids: Rc::clone(&j.tok_ids),
                    exp_ids: Rc::clone(&j.exp_ids),
                    gates: Rc::clone(&j.gates),
                    data: Some(out_buf),
                }))
            }
            Op::GroupedMatMul { lhs, rhs } => {
                let lv = self.get(*lhs)?.clone();
                let rv = self.get(*rhs)?.clone();
                let (
                    GpuVal::Jagged(j),
                    GpuVal::F32 {
                        shape: w_shape,
                        buf: w_buf,
                        ..
                    },
                ) = (&lv, &rv)
                else {
                    return Err(RuntimeError::InvalidArgument(
                        "GroupedMatMul requires Jagged lhs and 3D float rhs".to_owned(),
                    ));
                };
                let d_in = j.hidden_dim.ok_or_else(|| {
                    RuntimeError::InvalidArgument("GroupedMatMul lhs missing hidden_dim".to_owned())
                })?;
                let x_buf = j.data.as_ref().ok_or_else(|| {
                    RuntimeError::InvalidArgument("GroupedMatMul lhs missing data".to_owned())
                })?;
                let d_out = w_shape[2];
                let total_slots = j.num_tokens * j.top_k;
                let out_buf = self.alloc_buf(total_slots * d_out * 4)?;
                let max_toks = j.num_tokens.max(1) as u32;
                let tc_mode = self.fused.is_some_and(CompiledFusedModule::tc_forced);
                if tc_mode
                    && let Some((w_u8, orig_sh, is_t12)) = self.packed_t158_3d.get(rhs).cloned()
                {
                    if !is_t12
                        && d_in >= 32
                        && d_in.is_multiple_of(32)
                        && d_out >= 16
                        && d_out.is_multiple_of(16)
                    {
                        let x_half = self.alloc_buf(total_slots * d_in * 2)?;
                        k.f32_to_half(x_buf, &x_half, (total_slots * d_in) as u32)?;
                        k.jagged_t158_tc_async(
                            &x_half,
                            &j.offsets,
                            &w_u8,
                            &out_buf,
                            d_in as u32,
                            d_out as u32,
                            max_toks,
                            j.num_experts as u32,
                        )?;
                        *self.launches += 2;
                    } else if is_t12 && d_in >= 16 && d_out >= 16 {
                        let x_half = self.alloc_buf(total_slots * d_in * 2)?;
                        let w_elems = j.num_experts * d_in * d_out;
                        let w_half = self.alloc_buf(w_elems * 2)?;
                        k.f32_to_half(x_buf, &x_half, (total_slots * d_in) as u32)?;
                        k.unpack_t158_twobit_to_half_t3d(
                            &w_u8,
                            &w_half,
                            orig_sh[0] as u32,
                            orig_sh[1] as u32,
                            orig_sh[2] as u32,
                        )?;
                        k.jagged_dense_tc_async(
                            &x_half,
                            &j.offsets,
                            &w_half,
                            &out_buf,
                            d_in as u32,
                            d_out as u32,
                            max_toks,
                            j.num_experts as u32,
                        )?;
                        *self.launches += 3;
                    } else {
                        let w_elems = j.num_experts * d_in * d_out;
                        let tmp_f32 = self.alloc_buf(w_elems * 4)?;
                        k.unpack_t158_twobit_to_f32(&w_u8, &tmp_f32, w_elems as u32)?;
                        let use_buf = if is_t12 {
                            let tr = self.alloc_buf(w_elems * 4)?;
                            k.transpose_nd(
                                &tmp_f32,
                                &tr,
                                orig_sh[0] as u32,
                                orig_sh[1] as u32,
                                1,
                                orig_sh[2] as u32,
                                1,
                            )?;
                            *self.launches += 1;
                            tr
                        } else {
                            tmp_f32
                        };
                        k.jagged_moe_f32(
                            x_buf,
                            &j.offsets,
                            &use_buf,
                            &out_buf,
                            d_in as u32,
                            d_out as u32,
                            max_toks,
                            j.num_experts as u32,
                        )?;
                        *self.launches += 2;
                    }
                } else if tc_mode
                    && let Some((w_orig, orig_sh)) = self.lazy_t3d_f32.get(rhs).cloned()
                    && d_in >= 16
                    && d_out >= 16
                {
                    let x_half = self.alloc_buf(total_slots * d_in * 2)?;
                    let w_elems = j.num_experts * d_in * d_out;
                    let w_half = self.alloc_buf(w_elems * 2)?;
                    k.f32_to_half(x_buf, &x_half, (total_slots * d_in) as u32)?;
                    k.f32_to_half_t3d(
                        &w_orig,
                        &w_half,
                        orig_sh[0] as u32,
                        orig_sh[1] as u32,
                        orig_sh[2] as u32,
                    )?;
                    k.jagged_dense_tc_async(
                        &x_half,
                        &j.offsets,
                        &w_half,
                        &out_buf,
                        d_in as u32,
                        d_out as u32,
                        max_toks,
                        j.num_experts as u32,
                    )?;
                    *self.launches += 3;
                } else if tc_mode
                    && self.t158_sources.contains_key(rhs)
                    && d_in >= 32
                    && d_in.is_multiple_of(32)
                    && d_out >= 16
                    && d_out.is_multiple_of(16)
                {
                    let x_half = self.alloc_buf(total_slots * d_in * 2)?;
                    k.f32_to_half(x_buf, &x_half, (total_slots * d_in) as u32)?;
                    let w_elems = j.num_experts * d_in * d_out;
                    let w_u8 = self.alloc_buf(w_elems.div_ceil(4))?;
                    k.quantize_t158_twobit_packed_only(w_buf, &w_u8, w_elems as u32)?;
                    k.jagged_t158_tc_async(
                        &x_half,
                        &j.offsets,
                        &w_u8,
                        &out_buf,
                        d_in as u32,
                        d_out as u32,
                        max_toks,
                        j.num_experts as u32,
                    )?;
                    *self.launches += 3;
                } else if tc_mode && d_in >= 16 && d_out >= 16 {
                    let x_half = self.alloc_buf(total_slots * d_in * 2)?;
                    let w_elems = j.num_experts * d_in * d_out;
                    let w_half = self.alloc_buf(w_elems * 2)?;
                    k.f32_to_half(x_buf, &x_half, (total_slots * d_in) as u32)?;
                    k.f32_to_half(w_buf, &w_half, w_elems as u32)?;
                    k.jagged_dense_tc_async(
                        &x_half,
                        &j.offsets,
                        &w_half,
                        &out_buf,
                        d_in as u32,
                        d_out as u32,
                        max_toks,
                        j.num_experts as u32,
                    )?;
                    *self.launches += 3;
                } else {
                    k.jagged_moe_f32(
                        x_buf,
                        &j.offsets,
                        w_buf,
                        &out_buf,
                        d_in as u32,
                        d_out as u32,
                        max_toks,
                        j.num_experts as u32,
                    )?;
                    *self.launches += 1;
                }
                Ok(GpuVal::Jagged(GpuJagged {
                    dtype: j.dtype,
                    tier: MemoryTier::Reg,
                    num_tokens: j.num_tokens,
                    num_experts: j.num_experts,
                    top_k: j.top_k,
                    hidden_dim: Some(d_out),
                    offsets: Rc::clone(&j.offsets),
                    tok_ids: Rc::clone(&j.tok_ids),
                    exp_ids: Rc::clone(&j.exp_ids),
                    gates: Rc::clone(&j.gates),
                    data: Some(out_buf),
                }))
            }
            Op::GroupedMatMulGradW { lhs, grad_out } => {
                let lv = self.get(*lhs)?.clone();
                let gv = self.get(*grad_out)?.clone();
                let (GpuVal::Jagged(jl), GpuVal::Jagged(jg)) = (&lv, &gv) else {
                    return Err(RuntimeError::InvalidArgument(
                        "GroupedMatMulGradW requires Jagged lhs & grad_out".to_owned(),
                    ));
                };
                let d_in = jl.hidden_dim.ok_or_else(|| {
                    RuntimeError::InvalidArgument("missing d_in in GroupedMatMulGradW".to_owned())
                })?;
                let d_out = jg.hidden_dim.ok_or_else(|| {
                    RuntimeError::InvalidArgument("missing d_out in GroupedMatMulGradW".to_owned())
                })?;
                let x_buf = jl
                    .data
                    .as_ref()
                    .ok_or_else(|| RuntimeError::InvalidArgument("missing lhs data".to_owned()))?;
                let g_buf = jg.data.as_ref().ok_or_else(|| {
                    RuntimeError::InvalidArgument("missing grad_out data".to_owned())
                })?;
                let dw_buf = self.alloc_for(result_id, jl.num_experts * d_in * d_out * 4)?;
                let tc_mode = self.fused.is_some_and(CompiledFusedModule::tc_forced);
                if tc_mode && d_in >= 16 && d_out >= 16 {
                    let total_slots = jl.num_tokens * jl.top_k;
                    let x_half = self.alloc_buf(total_slots * d_in * 2)?;
                    let g_half = self.alloc_buf(total_slots * d_out * 2)?;
                    k.f32_to_half(x_buf, &x_half, (total_slots * d_in) as u32)?;
                    k.f32_to_half(g_buf, &g_half, (total_slots * d_out) as u32)?;
                    k.grouped_mm_grad_w_tc_async(
                        &x_half,
                        &g_half,
                        &jl.offsets,
                        &dw_buf,
                        d_in as u32,
                        d_out as u32,
                        jl.num_experts as u32,
                    )?;
                    *self.launches += 3;
                } else {
                    k.grouped_mm_grad_w(
                        x_buf,
                        g_buf,
                        &jl.offsets,
                        &dw_buf,
                        d_in as u32,
                        d_out as u32,
                        jl.num_experts as u32,
                    )?;
                    *self.launches += 1;
                }
                Ok(GpuVal::F32 {
                    shape: vec![jl.num_experts, d_in, d_out],
                    tier: MemoryTier::Reg,
                    logical_dtype: jl.dtype,
                    buf: dw_buf,
                })
            }
            Op::JaggedScatterAdd {
                src,
                route,
                weighted,
            } => {
                let sv = self.get(*src)?.clone();
                let rv = self.get(*route)?.clone();
                let (GpuVal::Jagged(js), GpuVal::Jagged(jr)) = (&sv, &rv) else {
                    return Err(RuntimeError::InvalidArgument(
                        "JaggedScatterAdd requires Jagged src and route".to_owned(),
                    ));
                };
                let d = js.hidden_dim.ok_or_else(|| {
                    RuntimeError::InvalidArgument("JaggedScatterAdd missing hidden_dim".to_owned())
                })?;
                let s_buf = js.data.as_ref().ok_or_else(|| {
                    RuntimeError::InvalidArgument("JaggedScatterAdd missing data".to_owned())
                })?;
                let out_len = jr.num_tokens * d;
                let out_buf = self.alloc_for(result_id, out_len * 4)?;
                k.fill_f32(&out_buf, 0.0, out_len as u32)?;
                *self.launches += 1;
                let total_slots = jr.num_tokens * jr.top_k;
                k.jagged_scatter_add_gen(
                    s_buf,
                    &jr.tok_ids,
                    &jr.gates,
                    &out_buf,
                    total_slots as u32,
                    d as u32,
                    *weighted,
                )?;
                *self.launches += 1;
                Ok(GpuVal::F32 {
                    shape: vec![jr.num_tokens, d],
                    tier: MemoryTier::Reg,
                    logical_dtype: js.dtype,
                    buf: out_buf,
                })
            }
            Op::RouteTopKGrad {
                routed_out,
                grad_y,
                route,
            } => {
                let ro = self.get(*routed_out)?.clone();
                let gy = self.get(*grad_y)?.clone();
                let rt = self.get(*route)?.clone();
                let (
                    GpuVal::Jagged(jro),
                    GpuVal::F32 {
                        logical_dtype,
                        buf: gy_buf,
                        ..
                    },
                    GpuVal::Jagged(jrt),
                ) = (&ro, &gy, &rt)
                else {
                    return Err(RuntimeError::InvalidArgument(
                        "RouteTopKGrad expects Jagged routed_out, float grad_y, Jagged route"
                            .to_owned(),
                    ));
                };
                let d = jro.hidden_dim.ok_or_else(|| {
                    RuntimeError::InvalidArgument("RouteTopKGrad missing hidden_dim".to_owned())
                })?;
                let ro_buf = jro.data.as_ref().ok_or_else(|| {
                    RuntimeError::InvalidArgument("RouteTopKGrad missing data".to_owned())
                })?;
                let total_slots = jrt.num_tokens * jrt.top_k;
                let slot_dg = self.alloc_buf(total_slots * 4)?;
                let tok_wsum = self.alloc_buf(jrt.num_tokens * 4)?;
                k.fill_f32(&tok_wsum, 0.0, jrt.num_tokens as u32)?;
                *self.launches += 1;
                k.route_grad_dot(
                    ro_buf,
                    gy_buf,
                    &jrt.tok_ids,
                    &jrt.gates,
                    &slot_dg,
                    &tok_wsum,
                    total_slots as u32,
                    d as u32,
                )?;
                *self.launches += 1;
                let d_logits = self.alloc_for(result_id, jrt.num_tokens * jrt.num_experts * 4)?;
                k.fill_f32(&d_logits, 0.0, (jrt.num_tokens * jrt.num_experts) as u32)?;
                *self.launches += 1;
                k.route_grad_finish(
                    &jrt.tok_ids,
                    &jrt.exp_ids,
                    &jrt.gates,
                    &slot_dg,
                    &tok_wsum,
                    &d_logits,
                    total_slots as u32,
                    jrt.num_experts as u32,
                )?;
                *self.launches += 1;
                Ok(GpuVal::F32 {
                    shape: vec![jrt.num_tokens, jrt.num_experts],
                    tier: MemoryTier::Reg,
                    logical_dtype: *logical_dtype,
                    buf: d_logits,
                })
            }
            Op::JaggedFill { like, scalar } => {
                let lv = self.get(*like)?.clone();
                let GpuVal::Jagged(j) = lv else {
                    return Err(RuntimeError::InvalidArgument(
                        "JaggedFill expects Jagged operand".to_owned(),
                    ));
                };
                let d = j.hidden_dim.ok_or_else(|| {
                    RuntimeError::InvalidArgument("JaggedFill missing hidden_dim".to_owned())
                })?;
                let n = j.num_tokens * j.top_k * d;
                let buf = self.alloc_buf(n * 4)?;
                k.fill_f32(&buf, *scalar as f32, n as u32)?;
                *self.launches += 1;
                Ok(GpuVal::Jagged(GpuJagged {
                    data: Some(buf),
                    ..j
                }))
            }
            Op::Collective {
                kind,
                input,
                axis,
                world_size,
            } => {
                let iv = self.get(*input)?.clone();
                let GpuVal::F32 {
                    shape,
                    logical_dtype,
                    buf,
                    ..
                } = iv
                else {
                    return Err(RuntimeError::InvalidArgument(
                        "Collective requires float HBM tensor operand".to_owned(),
                    ));
                };
                let (out_shape, out_buf) =
                    crate::nccl::eval_collective_gpu(k, *kind, &buf, &shape, *axis, *world_size)?;
                *self.launches += 1;
                Ok(GpuVal::F32 {
                    shape: out_shape,
                    tier: MemoryTier::Hbm,
                    logical_dtype,
                    buf: Rc::new(out_buf),
                })
            }
            Op::Fwht { input, block_size } => {
                let iv = self.get(*input)?.clone();
                let GpuVal::F32 {
                    shape,
                    tier,
                    logical_dtype,
                    buf,
                } = iv
                else {
                    return Err(RuntimeError::InvalidArgument(
                        "Fwht requires float tensor operand".to_owned(),
                    ));
                };
                let num_elems: usize = shape.iter().product();
                let out_buf = self.alloc_buf(num_elems * 4)?;
                k.fwht_f32_async(&buf, &out_buf, num_elems as u32, *block_size)?;
                *self.launches += 1;
                Ok(GpuVal::F32 {
                    shape,
                    tier,
                    logical_dtype,
                    buf: out_buf,
                })
            }
            Op::MakeTuple { elements } => {
                let mut out = Vec::with_capacity(elements.len());
                for &id in elements {
                    out.push(self.get(id)?.clone());
                }
                Ok(GpuVal::Tuple(out))
            }
            Op::TupleGet { tuple, index } => {
                let GpuVal::Tuple(elems) = self.get(*tuple)? else {
                    return Err(RuntimeError::InvalidArgument(
                        "TupleGet expects Tuple operand".to_owned(),
                    ));
                };
                elems.get(*index).cloned().ok_or_else(|| {
                    RuntimeError::InvalidArgument("TupleGet index out of bounds".to_owned())
                })
            }
            Op::ForLoop {
                start,
                end,
                step,
                init_args,
                body,
            } => {
                let s_val = resolve_dim_u64(start, &self.dim_env, self.func)?;
                let e_val = resolve_dim_u64(end, &self.dim_env, self.func)?;
                let st_val = resolve_dim_u64(step, &self.dim_env, self.func)?;
                if st_val == 0 {
                    return Err(RuntimeError::InvalidArgument(
                        "for loop step is 0".to_owned(),
                    ));
                }
                let mut carried = Vec::with_capacity(init_args.len());
                for &aid in init_args {
                    carried.push(self.get(aid)?.clone());
                }
                let loop_plan = self
                    .fused
                    .and_then(|f| f.plan_for(&self.func.name))
                    .and_then(|p| p.loop_bodies.get(&inst_id));
                let mut loop_local_defs: HashSet<ValueId> =
                    body.iter_params.iter().copied().collect();
                for &bi in &body.insts {
                    if let Some(inst) = self.func.insts.get(bi) {
                        loop_local_defs.insert(inst.result);
                    }
                }
                let prev_iv = self.loop_env.get(&body.iv).copied();
                let mut cur = s_val;
                while cur < e_val {
                    self.loop_env.insert(body.iv.clone(), cur);
                    for (&pvid, val) in body.iter_params.iter().zip(&carried) {
                        self.env.insert(pvid, val.clone());
                    }
                    self.eval_block(&body.insts, loop_plan, &body.yield_values)?;
                    let mut next_carried = Vec::with_capacity(body.yield_values.len());
                    for &yvid in &body.yield_values {
                        next_carried.push(self.get(yvid)?.clone());
                    }
                    // Immediately drop loop-local iter params & yielded temps so BufferArena recycles them!
                    for &pvid in &body.iter_params {
                        self.env.remove(&pvid);
                    }
                    for &yvid in &body.yield_values {
                        if loop_local_defs.contains(&yvid) {
                            self.env.remove(&yvid);
                        }
                    }
                    carried = next_carried;
                    cur = cur.saturating_add(st_val);
                }
                if let Some(prev) = prev_iv {
                    self.loop_env.insert(body.iv.clone(), prev);
                } else {
                    self.loop_env.remove(&body.iv);
                }
                if carried.len() == 1 {
                    carried.into_iter().next().ok_or_else(|| {
                        RuntimeError::InvalidArgument("empty loop carried state".to_owned())
                    })
                } else {
                    Ok(GpuVal::Tuple(carried))
                }
            }
            Op::Call {
                callee,
                dim_args,
                args,
            } => {
                let callee_fn = self.module.functions.get(*callee).ok_or_else(|| {
                    RuntimeError::InvalidArgument("missing callee FuncId".to_owned())
                })?;
                let mut callee_dim_env = BTreeMap::new();
                for (dp, da) in callee_fn.dim_params.iter().zip(dim_args) {
                    let resolved = da.substitute(&self.dim_env).ok_or_else(|| {
                        RuntimeError::InvalidArgument(format!(
                            "failed dim arg substitution `{da}` calling `@{}`",
                            callee_fn.name
                        ))
                    })?;
                    callee_dim_env.insert(dp.id, resolved);
                }
                let mut sub_args = Vec::with_capacity(args.len());
                for &a_id in args {
                    sub_args.push(self.get(a_id)?.clone());
                }
                eval_function_gpu_vals_ex(
                    self.kernels,
                    self.fused,
                    self.arena.as_deref_mut(),
                    self.module,
                    &callee_fn.name,
                    &sub_args,
                    Some(&callee_dim_env),
                    self.launches,
                )
            }
        }
    }

    fn eval_pack_subbyte(
        &mut self,
        result_id: ValueId,
        input: ValueId,
        dtype: DType,
        layout: TernaryLayout,
    ) -> Result<GpuVal, RuntimeError> {
        let GpuVal::F32 { shape, buf, .. } = self.get(input)?.clone() else {
            return Err(RuntimeError::InvalidArgument(
                "PackSubByte/PackT158 requires float tensor on GPU".to_owned(),
            ));
        };
        let n: usize = shape.iter().product();
        let tc_mode = self.fused.is_some_and(CompiledFusedModule::tc_forced);
        // True sub-byte 2-bit packed `t1.58` storage (16x smaller than FP32!) when consumed
        // exclusively by `GroupedMatMul` expert projections (forward + transposed backward).
        if tc_mode
            && dtype == DType::T1_58
            && shape.len() == 3
            && is_grouped_mm_rhs_only(self.func, result_id)
        {
            let w_u8 = self.alloc_buf(n.div_ceil(4))?;
            self.kernels
                .quantize_t158_twobit_packed_only(&buf, &w_u8, n as u32)?;
            *self.launches += 1;
            self.packed_t158_3d
                .insert(result_id, (Rc::clone(&w_u8), shape.clone(), false));
            return Ok(GpuVal::SubByte {
                shape,
                tier: MemoryTier::Reg,
                dtype,
                layout,
                f32_buf: w_u8,
                radix_buf: None,
            });
        }
        let q_buf = self.alloc_buf(n * 4)?;
        match dtype {
            DType::T1_58 => self
                .kernels
                .quantize_subbyte_f32(&buf, &q_buf, n as u32, 0)?,
            DType::U2 => self
                .kernels
                .quantize_subbyte_f32(&buf, &q_buf, n as u32, 1)?,
            DType::Fp4 => self.kernels.quantize_mxfp4_f32(&buf, &q_buf, n as u32)?,
            DType::BitPlane { .. } | DType::ProceduralWeight { .. } => {
                return Ok(GpuVal::SubByte {
                    shape,
                    tier: MemoryTier::Reg,
                    dtype,
                    layout,
                    f32_buf: buf,
                    radix_buf: None,
                });
            }
            DType::F32 | DType::Bf16 | DType::Fp8E4m3 | DType::Fp8E5m2 | DType::I32 => {
                return Err(RuntimeError::InvalidArgument(format!(
                    "cannot pack non-subbyte dtype `{dtype}`"
                )));
            }
        }
        *self.launches += 1;
        Ok(GpuVal::SubByte {
            shape,
            tier: MemoryTier::Reg,
            dtype,
            layout,
            f32_buf: q_buf,
            radix_buf: None,
        })
    }

    fn eval_matmul(
        &mut self,
        result_id: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<GpuVal, RuntimeError> {
        let GpuVal::F32 {
            shape: a_shape,
            logical_dtype: a_dt,
            buf: a_buf,
            ..
        } = self.get(lhs)?.clone()
        else {
            return Err(RuntimeError::InvalidArgument(
                "MatMul lhs must be float tensor on GPU".to_owned(),
            ));
        };
        let rank = a_shape.len();
        if rank < 2 {
            return Err(RuntimeError::InvalidArgument(
                "MatMul requires rank >= 2".to_owned(),
            ));
        }
        let m = a_shape[rank - 2];
        let k_dim = a_shape[rank - 1];

        // 2D fast path: fused M9 Zero-Div Radix3x5 GPU kernel when RHS came from packed T158!
        if rank == 2
            && let Some(&packed_id) = self.t158_sources.get(&rhs)
            && let Ok(GpuVal::SubByte {
                shape: b_shape,
                radix_buf: Some((packed, b_buf)),
                ..
            }) = self.get(packed_id).cloned()
            && b_shape.len() == 2
            && packed.layout() == TernaryLayout::Radix3x5
        {
            let n = b_shape[1];
            let out_buf = self.alloc_for(result_id, m * n * 4)?;
            self.kernels.t158_radix_f32(
                &a_buf,
                &b_buf,
                &out_buf,
                m as u32,
                k_dim as u32,
                n as u32,
            )?;
            *self.launches += 1;
            if a_dt == DType::Bf16 {
                self.kernels
                    .round_bf16_f32(&out_buf, &out_buf, (m * n) as u32)?;
                *self.launches += 1;
            }
            return Ok(GpuVal::F32 {
                shape: vec![m, n],
                tier: MemoryTier::Reg,
                logical_dtype: a_dt,
                buf: out_buf,
            });
        }

        let GpuVal::F32 {
            shape: b_shape,
            buf: b_buf,
            ..
        } = self.get(rhs)?.clone()
        else {
            return Err(RuntimeError::InvalidArgument(
                "MatMul rhs must be float tensor on GPU".to_owned(),
            ));
        };
        let n = b_shape[rank - 1];
        let batches: usize = a_shape[..rank - 2].iter().product();
        let mut out_shape = a_shape[..rank - 2].to_vec();
        out_shape.push(m);
        out_shape.push(n);
        let out_buf = self.alloc_for(result_id, batches * m * n * 4)?;
        if rank == 2 {
            self.kernels
                .gemm_f32(&a_buf, &b_buf, &out_buf, m as u32, k_dim as u32, n as u32)?;
            *self.launches += 1;
        } else if self.fused.is_some_and(CompiledFusedModule::tc_forced)
            && m >= 16
            && k_dim >= 16
            && n >= 16
        {
            // Single 3D-grid (`grid.z = batches`) Batched Tensor Core `mma.sync` launch!
            let a_half = self.alloc_buf(batches * m * k_dim * 2)?;
            let b_half = self.alloc_buf(batches * k_dim * n * 2)?;
            self.kernels
                .f32_to_half(&a_buf, &a_half, (batches * m * k_dim) as u32)?;
            self.kernels
                .f32_to_half(&b_buf, &b_half, (batches * k_dim * n) as u32)?;
            self.kernels.batched_gemm_tc_async(
                &a_half,
                &b_half,
                &out_buf,
                batches as u32,
                m as u32,
                k_dim as u32,
                n as u32,
            )?;
            *self.launches += 3;
        } else {
            self.kernels.batched_gemm_f32(
                &a_buf,
                &b_buf,
                &out_buf,
                batches as u32,
                m as u32,
                k_dim as u32,
                n as u32,
            )?;
            *self.launches += 1;
        }
        if a_dt == DType::Bf16 {
            self.kernels
                .round_bf16_f32(&out_buf, &out_buf, (batches * m * n) as u32)?;
            *self.launches += 1;
        }
        Ok(GpuVal::F32 {
            shape: out_shape,
            tier: MemoryTier::Reg,
            logical_dtype: a_dt,
            buf: out_buf,
        })
    }

    fn eval_binary(
        &mut self,
        result_id: ValueId,
        kind: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<GpuVal, RuntimeError> {
        let op_code = match kind {
            BinaryOp::Add => 0,
            BinaryOp::Sub => 1,
            BinaryOp::Mul => 2,
            BinaryOp::Div => 3,
            BinaryOp::EqMask => 4,
        };
        let lv = self.get(lhs)?.clone();
        let rv = self.get(rhs)?.clone();
        match (lv, rv) {
            (
                GpuVal::F32 {
                    shape,
                    tier,
                    logical_dtype,
                    buf: a_buf,
                },
                GpuVal::F32 { buf: b_buf, .. },
            ) => {
                let n: usize = shape.iter().product();
                let out_buf = self.alloc_for(result_id, n * 4)?;
                self.kernels
                    .elem_binary(&a_buf, &b_buf, &out_buf, n as u32, op_code, 0, 1)?;
                *self.launches += 1;
                if logical_dtype == DType::Bf16 {
                    self.kernels.round_bf16_f32(&out_buf, &out_buf, n as u32)?;
                    *self.launches += 1;
                }
                Ok(GpuVal::F32 {
                    shape,
                    tier,
                    logical_dtype,
                    buf: out_buf,
                })
            }
            (GpuVal::Jagged(jl), GpuVal::Jagged(jr)) => {
                let d = jl.hidden_dim.ok_or_else(|| {
                    RuntimeError::InvalidArgument("Jagged Binary missing hidden_dim".to_owned())
                })?;
                let a_buf = jl.data.as_ref().ok_or_else(|| {
                    RuntimeError::InvalidArgument("Jagged Binary missing lhs data".to_owned())
                })?;
                let b_buf = jr.data.as_ref().ok_or_else(|| {
                    RuntimeError::InvalidArgument("Jagged Binary missing rhs data".to_owned())
                })?;
                let n = jl.num_tokens * jl.top_k * d;
                let out_buf = self.alloc_buf(n * 4)?;
                self.kernels
                    .elem_binary(a_buf, b_buf, &out_buf, n as u32, op_code, 0, 1)?;
                *self.launches += 1;
                Ok(GpuVal::Jagged(GpuJagged {
                    data: Some(out_buf),
                    ..jl
                }))
            }
            _ => Err(RuntimeError::InvalidArgument(
                "GPU Binary expects matching float Tensor or Jagged operands".to_owned(),
            )),
        }
    }

    fn eval_unary(
        &mut self,
        result_id: ValueId,
        kind: UnaryOp,
        input: ValueId,
    ) -> Result<GpuVal, RuntimeError> {
        let op_code = match kind {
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
        };
        match self.get(input)?.clone() {
            GpuVal::F32 {
                shape,
                tier,
                logical_dtype,
                buf: x_buf,
            } => {
                let n: usize = shape.iter().product();
                let out_buf = self.alloc_for(result_id, n * 4)?;
                self.kernels
                    .elem_unary(&x_buf, &out_buf, n as u32, op_code)?;
                *self.launches += 1;
                if logical_dtype == DType::Bf16 {
                    self.kernels.round_bf16_f32(&out_buf, &out_buf, n as u32)?;
                    *self.launches += 1;
                }
                Ok(GpuVal::F32 {
                    shape,
                    tier,
                    logical_dtype,
                    buf: out_buf,
                })
            }
            GpuVal::Jagged(j) => {
                let d = j.hidden_dim.ok_or_else(|| {
                    RuntimeError::InvalidArgument("Jagged Unary missing hidden_dim".to_owned())
                })?;
                let x_buf = j.data.as_ref().ok_or_else(|| {
                    RuntimeError::InvalidArgument("Jagged Unary missing data".to_owned())
                })?;
                let n = j.num_tokens * j.top_k * d;
                let out_buf = self.alloc_buf(n * 4)?;
                self.kernels
                    .elem_unary(x_buf, &out_buf, n as u32, op_code)?;
                *self.launches += 1;
                Ok(GpuVal::Jagged(GpuJagged {
                    data: Some(out_buf),
                    ..j
                }))
            }
            _ => Err(RuntimeError::InvalidArgument(
                "GPU Unary expects float Tensor or Jagged operand".to_owned(),
            )),
        }
    }

    fn eval_reduce(
        &mut self,
        result_id: ValueId,
        kind: ReduceKind,
        input: ValueId,
        axis: usize,
    ) -> Result<GpuVal, RuntimeError> {
        let GpuVal::F32 {
            shape,
            tier,
            logical_dtype,
            buf: x_buf,
        } = self.get(input)?.clone()
        else {
            return Err(RuntimeError::InvalidArgument(
                "GPU Reduce requires float tensor".to_owned(),
            ));
        };
        let rk = match kind {
            ReduceKind::Sum => 0,
            ReduceKind::Max => 1,
            ReduceKind::Mean => 2,
        };
        let outer: usize = shape[..axis].iter().product();
        let axis_len = shape[axis];
        let inner: usize = shape[axis + 1..].iter().product();
        let mut out_shape = shape;
        out_shape[axis] = 1;
        let out_buf = self.alloc_for(result_id, outer * inner * 4)?;
        if inner == 1 {
            self.kernels
                .reduce_row(&x_buf, &out_buf, outer as u32, axis_len as u32, rk)?;
        } else {
            self.kernels.reduce_nd(
                &x_buf,
                &out_buf,
                outer as u32,
                axis_len as u32,
                inner as u32,
                rk,
            )?;
        }
        *self.launches += 1;
        if logical_dtype == DType::Bf16 {
            self.kernels
                .round_bf16_f32(&out_buf, &out_buf, (outer * inner) as u32)?;
            *self.launches += 1;
        }
        Ok(GpuVal::F32 {
            shape: out_shape,
            tier,
            logical_dtype,
            buf: out_buf,
        })
    }
}
