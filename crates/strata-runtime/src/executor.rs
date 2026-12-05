//! Zero-Fallback General Compiled-Graph GPU Execution Engine (`strata run --device cuda`).
//!
//! Executes **ALL 31 `strata_ir::Op` variants** natively in GPU VRAM (`DeviceBuffer`s) with
//! **ZERO CPU fallback**: 2D & batched N-D `MatMul`, fused M9 `t1.58` matmul, `Binary`/`Unary`
//! (dense & `Jagged`), N-D `Reduce`/`Broadcast`/`Reshape`/`Transpose`/`Slice`/`Concat`/`Gather`/
//! `ScatterAdd`, `t1.58`/`u2`/`fp4` STE quantize/unpack, ALL 7 zero-padding CSR `Jagged` MoE
//! forward/backward ops, `MakeTuple`/`TupleGet`, bounded `ForLoop`s carrying GPU `DeviceBuffer`s,
//! and inter-procedural `Call`s passing GPU `DeviceBuffer`s with zero host round-trips!

use std::collections::BTreeMap;
use std::rc::Rc;

use strata_codegen_cpu::{RuntimeValue, TensorValue};
use strata_ir::{
    BinaryOp, BlockId, ConstTensorData, Function, InstId, Module, Op, Terminator, UnaryOp, ValueId,
    verify as verify_ir,
};
use strata_opt::{
    BlockFusionPlan, ExecStep, FusedElemCluster, FusedGemmCluster, FusedRowReduceCluster,
};
use strata_types::{DType, DimExpr, DimVarId, MemoryTier, ReduceKind, SliceStart, TernaryLayout};

use crate::executor_fused::{
    BufferArena, CompiledFusedModule, GpuExecMode, launch_elem_cluster, launch_row_reduce_cluster,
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
        launches,
    };
    for (param, arg) in func.params.iter().zip(args) {
        ctx.env.insert(param.value, arg.clone());
    }
    let entry = func.blocks.get(BlockId(0)).ok_or_else(|| {
        RuntimeError::InvalidArgument(format!("function `{fn_name}` has no entry block"))
    })?;
    let entry_plan = fused.and_then(|f| f.plan_for(&func.name)).map(|p| &p.entry);
    ctx.eval_block(&entry.insts, entry_plan)?;
    let Terminator::Return(ret_id) = entry.terminator;
    ctx.env
        .get(&ret_id)
        .cloned()
        .ok_or_else(|| RuntimeError::InvalidArgument("missing return value".to_owned()))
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
    launches: &'a mut u64,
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
    ) -> Result<(), RuntimeError> {
        match (block_plan, self.fused) {
            (Some(bp), Some(fused)) => {
                for step in &bp.steps {
                    match step {
                        ExecStep::Single(iid) => self.eval_single_inst(*iid)?,
                        ExecStep::FusedElem(cidx) => {
                            let cluster = bp.elem_clusters.get(*cidx).ok_or_else(|| {
                                RuntimeError::InvalidArgument(
                                    "fused elem cluster index out of range".to_owned(),
                                )
                            })?;
                            self.eval_elem_cluster(fused, cluster)?;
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
    ) -> Result<(), RuntimeError> {
        let out_shape = resolve_shape(&cluster.shape, &self.dim_env, self.func)?;
        let n: usize = out_shape.iter().product();
        let mut in_ptrs = Vec::with_capacity(cluster.inputs.len());
        for fi in &cluster.inputs {
            let (_, _, _, buf) = self.get(fi.value)?.as_b32_buf()?;
            in_ptrs.push(buf.as_device_ptr());
        }
        let mut out_bufs = Vec::with_capacity(cluster.outputs.len());
        let mut out_tiers = Vec::with_capacity(cluster.outputs.len());
        for fo in &cluster.outputs {
            let tier = self
                .func
                .values
                .get(fo.value)
                .and_then(|vd| self.module.value_type_of(vd.ty))
                .and_then(|vt| vt.as_tensor())
                .map_or(MemoryTier::Reg, |t| t.tier);
            out_bufs.push(self.alloc_buf(n * 4)?);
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
        let out_buf = self.alloc_buf(rows.max(1) * 4)?;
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
        let out_buf = self.alloc_buf(m * n * 4)?;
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
                    DType::F32 | DType::Bf16 => {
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
                    DType::T1_58 | DType::U2 | DType::Fp4 => {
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
                self.eval_pack_subbyte(*input, DType::T1_58, TernaryLayout::Radix3x5)
            }
            Op::PackT158Layout { input, layout } => {
                self.eval_pack_subbyte(*input, DType::T1_58, *layout)
            }
            Op::PackSubByte { input, target } => {
                self.eval_pack_subbyte(*input, *target, TernaryLayout::Radix3x5)
            }
            Op::MatMul { lhs, rhs } => self.eval_matmul(*lhs, *rhs),
            Op::Binary { kind, lhs, rhs } => self.eval_binary(*kind, *lhs, *rhs),
            Op::Unary { kind, input } => self.eval_unary(*kind, *input),
            Op::Reduce { kind, input, axis } => self.eval_reduce(*kind, *input, *axis),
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
                let total: usize = out_shape.iter().product();
                let out_buf = self.alloc_buf(total * 4)?;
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
                let dw_buf = self.alloc_buf(jl.num_experts * d_in * d_out * 4)?;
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
                let out_buf = self.alloc_buf(out_len * 4)?;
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
                let d_logits = self.alloc_buf(jrt.num_tokens * jrt.num_experts * 4)?;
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
                let prev_iv = self.loop_env.get(&body.iv).copied();
                let mut cur = s_val;
                while cur < e_val {
                    self.loop_env.insert(body.iv.clone(), cur);
                    for (&pvid, val) in body.iter_params.iter().zip(&carried) {
                        self.env.insert(pvid, val.clone());
                    }
                    self.eval_block(&body.insts, loop_plan)?;
                    let mut next_carried = Vec::with_capacity(body.yield_values.len());
                    for &yvid in &body.yield_values {
                        next_carried.push(self.get(yvid)?.clone());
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
        let q_buf = self.alloc_buf(n * 4)?;
        match dtype {
            DType::T1_58 => self
                .kernels
                .quantize_subbyte_f32(&buf, &q_buf, n as u32, 0)?,
            DType::U2 => self
                .kernels
                .quantize_subbyte_f32(&buf, &q_buf, n as u32, 1)?,
            DType::Fp4 => self.kernels.quantize_mxfp4_f32(&buf, &q_buf, n as u32)?,
            DType::F32 | DType::Bf16 | DType::I32 => {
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

    fn eval_matmul(&mut self, lhs: ValueId, rhs: ValueId) -> Result<GpuVal, RuntimeError> {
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
            let out_buf = self.alloc_buf(m * n * 4)?;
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
        let out_buf = self.alloc_buf(batches * m * n * 4)?;
        if rank == 2 {
            self.kernels
                .gemm_f32(&a_buf, &b_buf, &out_buf, m as u32, k_dim as u32, n as u32)?;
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
        }
        *self.launches += 1;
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
                let out_buf = self.alloc_buf(n * 4)?;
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

    fn eval_unary(&mut self, kind: UnaryOp, input: ValueId) -> Result<GpuVal, RuntimeError> {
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
                let out_buf = self.alloc_buf(n * 4)?;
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
        let out_buf = self.alloc_buf(outer * inner * 4)?;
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
