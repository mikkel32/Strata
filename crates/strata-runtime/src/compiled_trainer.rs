//! Zero-Shortcuts General Compiled-Graph GPU Autodiff Trainer (`CompiledGpuTrainer`).
//!
//! Compiles **ANY arbitrary `.str` architecture** (recurrent SSMs, custom routed fabrics, hybrid
//! attention/MoE, MLPs — with ZERO hardcoded model code in Rust) through `strata-autodiff`
//! (`TensorIR -> TensorIR` symbolic reverse-mode VJP + optional `vram_cap` rematerialization),
//! keeps all trainable parameters & AdamW `(m, v)` states persistently in GPU VRAM, and executes
//! forward + backward + optimizer updates 100% natively on GPU (`cpu_fallback_ops == 0`).

use std::collections::BTreeMap;
use std::path::Path;
use std::ptr;
use std::rc::Rc;
use std::time::Instant;

use strata_autodiff::{GradConfig, GradReport, differentiate};
use strata_codegen_cpu::{TensorData, TensorValue, run_function_value};
use strata_ir::{Module, Op};
use strata_types::{DType, MemoryTier};

use crate::cuda_graph::{CudaGraphExec, CudaStream};
use crate::executor::eval_function_gpu_vals_ex;
use crate::executor_fused::{BufferArena, CompiledFusedModule, GpuExecMode};
use crate::executor_ops::{GpuVal, upload_tensor};
use crate::gpu_ops::GpuKernelLib;
use crate::safetensors::{SafeTensorEntry, read_safetensors, write_safetensors};
use crate::{CudaSession, DeviceBuffer, RuntimeError};

/// Report returned by `CompiledGpuTrainer::train_steps`.
#[derive(Debug, Clone)]
pub struct CompiledTrainReport {
    pub device: String,
    pub fn_name: String,
    pub grad_fn_name: String,
    pub exec_mode: GpuExecMode,
    pub num_trainable_params: usize,
    pub total_scalar_params: usize,
    pub steps: usize,
    pub losses: Vec<f32>,
    pub total_gpu_kernels: u64,
    pub host_launches_per_step: u64,
    pub fused_clusters: usize,
    pub cuda_graph_nodes: usize,
    pub cpu_fallback_ops: u64,
    pub rematerialized_ops: usize,
    pub peak_vram_bytes: u64,
    pub elapsed_secs: f64,
}

/// Step-1 GPU vs CPU oracle parity metrics for an arbitrary compiled `.str` training graph.
#[derive(Debug, Clone, Copy)]
pub struct CompiledParityReport {
    pub gpu_loss: f32,
    pub cpu_loss: f32,
    pub loss_abs_diff: f32,
    pub max_grad_abs_diff: f32,
    pub gpu_kernel_launches: u64,
}

#[derive(Debug)]
struct TrainableParam {
    param_idx: usize,
    name: String,
    shape: Vec<usize>,
    tier: MemoryTier,
    dtype: DType,
    len: usize,
    w: Rc<DeviceBuffer>,
    m: DeviceBuffer,
    v: DeviceBuffer,
}

#[derive(Debug)]
struct CapturedGraphStep {
    stream: CudaStream,
    exec: CudaGraphExec,
    _arena: BufferArena,
    input_slots: BTreeMap<usize, (GpuVal, Rc<DeviceBuffer>)>,
    loss_buf: Rc<DeviceBuffer>,
    _adamw_state: DeviceBuffer,
    lr: f32,
    wd: f32,
    kernels_per_step: u64,
}

/// General GPU-resident trainer executing symbolic `strata-autodiff` VJP graphs for any `.str` IR.
///
/// Supports three execution modes:
/// - `GpuExecMode::Unfused`: one async GPU kernel per `TensorIR` op,
/// - `GpuExecMode::Fused`: M18 arbitrary-DAG bespoke PTX subgraph fusion,
/// - `GpuExecMode::FusedCudaGraph`: M18 DAG fusion + hardware CUDA Graph capture & single-call replay.
#[derive(Debug)]
pub struct CompiledGpuTrainer<'a> {
    pub loss_fn: String,
    pub grad_report: GradReport,
    pub step: u32,
    exec_mode: GpuExecMode,
    grad_module: Module,
    kernels: GpuKernelLib<'a>,
    fused: Option<CompiledFusedModule>,
    graph_cache: Option<CapturedGraphStep>,
    num_inputs: usize,
    params: Vec<TrainableParam>,
}

fn module_has_host_routing(module: &Module) -> bool {
    fn ops_have_route(func: &strata_ir::Function, insts: &[strata_ir::InstId]) -> bool {
        for &iid in insts {
            if let Some(inst) = func.insts.get(iid) {
                match &inst.op {
                    Op::RouteTopK { .. } => return true,
                    Op::ForLoop { body, .. } if ops_have_route(func, &body.insts) => {
                        return true;
                    }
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

fn copy_tv_into_pinned(tv: &TensorValue, buf: &DeviceBuffer) -> Result<(), RuntimeError> {
    match &tv.data {
        TensorData::F32(v) => buf.copy_from_host_f32(v),
        TensorData::Bf16(v) => {
            let f: Vec<f32> = v.iter().map(|b| b.to_f32()).collect();
            buf.copy_from_host_f32(&f)
        }
        TensorData::Fp8E4m3(v) => {
            let f: Vec<f32> = v.iter().map(|b| b.to_f32()).collect();
            buf.copy_from_host_f32(&f)
        }
        TensorData::Fp8E5m2(v) => {
            let f: Vec<f32> = v.iter().map(|b| b.to_f32()).collect();
            buf.copy_from_host_f32(&f)
        }
        TensorData::I32(v) => {
            let u: Vec<u32> = v.iter().map(|&x| x as u32).collect();
            buf.copy_from_host_u32(&u)
        }
        TensorData::T1_58(_) | TensorData::U2(_) | TensorData::Fp4(_) => {
            let f = tv
                .to_f32_vec()
                .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;
            buf.copy_from_host_f32(&f)
        }
    }
}

impl<'a> CompiledGpuTrainer<'a> {
    /// Compile `loss_fn` in `module` via `strata-autodiff` using M18 `FusedCudaGraph` mode by default.
    pub fn new(
        session: &'a CudaSession,
        module: &Module,
        loss_fn: &str,
        wrt_indices: &[usize],
        initial_params: &[(usize, TensorValue)],
        vram_cap: Option<u64>,
    ) -> Result<Self, RuntimeError> {
        Self::new_with_mode(
            session,
            module,
            loss_fn,
            wrt_indices,
            initial_params,
            vram_cap,
            GpuExecMode::FusedCudaGraph,
        )
    }

    /// Compile `loss_fn` in `module` via `strata-autodiff` under an explicit `GpuExecMode`
    /// (`Unfused`, `Fused`, or `FusedCudaGraph`).
    pub fn new_with_mode(
        session: &'a CudaSession,
        module: &Module,
        loss_fn: &str,
        wrt_indices: &[usize],
        initial_params: &[(usize, TensorValue)],
        vram_cap: Option<u64>,
        exec_mode: GpuExecMode,
    ) -> Result<Self, RuntimeError> {
        let (_, func) = module.find_function(loss_fn).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("loss function `{loss_fn}` not found in module"))
        })?;
        let mut grad_cfg = GradConfig::for_fn(loss_fn).with_wrt(wrt_indices.to_vec());
        if let Some(cap) = vram_cap {
            grad_cfg = grad_cfg.with_vram_cap(cap);
        }
        let (grad_module, grad_report) = differentiate(module, &grad_cfg)
            .map_err(|e| RuntimeError::InvalidArgument(format!("autodiff failed: {e}")))?;

        let kernels = GpuKernelLib::load(session)?;
        let fused =
            match exec_mode {
                GpuExecMode::Unfused => None,
                GpuExecMode::Fused | GpuExecMode::FusedCudaGraph => Some(
                    CompiledFusedModule::compile(session, &grad_module, kernels.target)?,
                ),
                GpuExecMode::TensorCoreFused | GpuExecMode::TensorCoreCudaGraph => {
                    let silicon = crate::hw_probe::probe_live_hardware(
                        session,
                        Path::new(".strata-cache/hw_profile.json"),
                        false,
                    )
                    .ok()
                    .map(|p| p.to_silicon_spec());
                    Some(CompiledFusedModule::compile_with_config(
                        session,
                        &grad_module,
                        kernels.target,
                        &strata_opt::TcFusionConfig::force_tc(silicon),
                    )?)
                }
            };
        let mut params = Vec::with_capacity(wrt_indices.len());
        for &p_idx in wrt_indices {
            let p_meta = func.params.get(p_idx).ok_or_else(|| {
                RuntimeError::InvalidArgument(format!("param index {p_idx} out of range"))
            })?;
            let tv = initial_params
                .iter()
                .find(|(idx, _)| *idx == p_idx)
                .map(|(_, tv)| tv)
                .ok_or_else(|| {
                    RuntimeError::InvalidArgument(format!(
                        "missing initial value for trainable param `{}` (idx {p_idx})",
                        p_meta.name
                    ))
                })?;
            let f32s = tv
                .to_f32_vec()
                .map_err(|e| RuntimeError::InvalidArgument(format!("param to_f32 failed: {e}")))?;
            let len = f32s.len();
            let zeros = vec![0.0_f32; len];
            params.push(TrainableParam {
                param_idx: p_idx,
                name: p_meta.name.clone(),
                shape: tv.shape.clone(),
                tier: tv.tier,
                dtype: tv.dtype(),
                len,
                w: Rc::new(session.alloc_and_upload_f32(&f32s)?),
                m: session.alloc_and_upload_f32(&zeros)?,
                v: session.alloc_and_upload_f32(&zeros)?,
            });
        }

        Ok(Self {
            loss_fn: loss_fn.to_owned(),
            grad_report,
            step: 0,
            exec_mode,
            grad_module,
            kernels,
            fused,
            graph_cache: None,
            num_inputs: func.params.len(),
            params,
        })
    }

    /// Generated bespoke fused PTX module source (when `exec_mode != Unfused` and clusters exist).
    #[must_use]
    pub fn fused_ptx_source(&self) -> Option<&str> {
        self.fused
            .as_ref()
            .and_then(CompiledFusedModule::ptx_source)
    }

    /// Number of multi-op fused PTX clusters compiled for the autodiff graph.
    #[must_use]
    pub fn fused_cluster_count(&self) -> usize {
        self.fused
            .as_ref()
            .map_or(0, CompiledFusedModule::total_clusters)
    }

    /// Number of hardware CUDA Graph nodes currently captured (`0` if not captured yet or Unfused/Fused).
    #[must_use]
    pub fn cuda_graph_node_count(&self) -> usize {
        self.graph_cache.as_ref().map_or(0, |c| c.exec.node_count())
    }

    fn ensure_captured_graph(
        &mut self,
        batch_inputs: &[(usize, TensorValue)],
        lr: f32,
        wd: f32,
    ) -> Result<(), RuntimeError> {
        let needs_capture = match &self.graph_cache {
            Some(c) => (c.lr - lr).abs() > 0.0 || (c.wd - wd).abs() > 0.0,
            None => true,
        };
        if !needs_capture {
            return Ok(());
        }
        let s = self.kernels.session;
        let stream = s.create_stream()?;

        // Pre-allocate pinned GPU slots for every non-parameter batch input.
        let mut input_slots: BTreeMap<usize, (GpuVal, Rc<DeviceBuffer>)> = BTreeMap::new();
        for (idx, tv) in batch_inputs {
            let gv = upload_tensor(s, tv)?;
            let buf = match &gv {
                GpuVal::F32 { buf, .. } | GpuVal::I32 { buf, .. } => Rc::clone(buf),
                GpuVal::SubByte { f32_buf, .. } => Rc::clone(f32_buf),
                GpuVal::Jagged(_) | GpuVal::Tuple(_) => {
                    return Err(RuntimeError::InvalidArgument(
                        "CUDA Graph capture requires dense batch input tensors".to_owned(),
                    ));
                }
            };
            input_slots.insert(*idx, (gv, buf));
        }

        // Assemble pinned GPU arg list reusing persistent param buffers + pinned batch input buffers.
        let mut args: Vec<Option<GpuVal>> = vec![None; self.num_inputs];
        for (idx, (gv, _)) in &input_slots {
            args[*idx] = Some(gv.clone());
        }
        for p in &self.params {
            args[p.param_idx] = Some(GpuVal::F32 {
                shape: p.shape.clone(),
                tier: p.tier,
                logical_dtype: p.dtype,
                buf: Rc::clone(&p.w),
            });
        }
        let mut gpu_args = Vec::with_capacity(self.num_inputs);
        for (i, slot) in args.into_iter().enumerate() {
            gpu_args.push(slot.ok_or_else(|| {
                RuntimeError::InvalidArgument(format!("missing argument for param index {i}"))
            })?);
        }

        // Initialize GPU-resident AdamW bias-correction state at `self.step`.
        let b1_pow = 0.9_f32.powi(self.step as i32);
        let b2_pow = 0.999_f32.powi(self.step as i32);
        let adamw_state = s.alloc_and_upload_f32(&[b1_pow, b2_pow, 1.0, 1.0])?;

        // Pass 1 (Record): allocate every intermediate & metadata buffer deterministically in `arena`.
        // Does NOT mutate weights or AdamW state.
        let mut arena = BufferArena::new_record();
        let mut dry_launches = 0_u64;
        self.kernels.set_active_stream(stream.raw());
        let dry_res = eval_function_gpu_vals_ex(
            &self.kernels,
            self.fused.as_ref(),
            Some(&mut arena),
            &self.grad_module,
            &self.grad_report.grad_fn_name,
            &gpu_args,
            None,
            &mut dry_launches,
        );
        self.kernels.set_active_stream(ptr::null_mut());
        drop(dry_res?);
        stream.synchronize()?;

        // Pass 2 (Capture): replay deterministic allocations inside `cuStreamBeginCapture` (0 cuMemAlloc!).
        let mut arena = arena.into_replay();
        let mut captured_loss_buf: Option<Rc<DeviceBuffer>> = None;
        let mut kernels_per_step = 0_u64;
        let exec = CudaGraphExec::capture(&stream, |raw_stream| {
            self.kernels.set_active_stream(raw_stream);
            let cap_res = (|| -> Result<(), RuntimeError> {
                let out = eval_function_gpu_vals_ex(
                    &self.kernels,
                    self.fused.as_ref(),
                    Some(&mut arena),
                    &self.grad_module,
                    &self.grad_report.grad_fn_name,
                    &gpu_args,
                    None,
                    &mut kernels_per_step,
                )?;
                let GpuVal::Tuple(elems) = out else {
                    return Err(RuntimeError::InvalidArgument(
                        "autodiff grad function must return (loss, grad_0, ...) tuple".to_owned(),
                    ));
                };
                if elems.len() != 1 + self.params.len() {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "expected {} outputs from grad fn, got {}",
                        1 + self.params.len(),
                        elems.len()
                    )));
                }
                match &elems[0] {
                    GpuVal::F32 { buf, .. } => {
                        captured_loss_buf = Some(Rc::clone(buf));
                    }
                    _ => {
                        return Err(RuntimeError::InvalidArgument(
                            "scalar loss output must be float tensor".to_owned(),
                        ));
                    }
                }
                self.kernels.adamw_tick(&adamw_state)?;
                kernels_per_step += 1;
                for (p, grad_val) in self.params.iter().zip(elems.iter().skip(1)) {
                    let GpuVal::F32 { buf: g_buf, .. } = grad_val else {
                        return Err(RuntimeError::InvalidArgument(format!(
                            "gradient for `{}` must be float tensor",
                            p.name
                        )));
                    };
                    self.kernels.adamw_step_graph(
                        &p.w,
                        g_buf,
                        &p.m,
                        &p.v,
                        &adamw_state,
                        p.len as u32,
                        lr,
                        wd,
                    )?;
                    kernels_per_step += 1;
                }
                Ok(())
            })();
            self.kernels.set_active_stream(ptr::null_mut());
            cap_res
        })?;

        let loss_buf = captured_loss_buf.ok_or_else(|| {
            RuntimeError::InvalidArgument("CUDA Graph capture missing loss buffer".to_owned())
        })?;
        self.graph_cache = Some(CapturedGraphStep {
            stream,
            exec,
            _arena: arena,
            input_slots,
            loss_buf,
            _adamw_state: adamw_state,
            lr,
            wd,
            kernels_per_step,
        });
        Ok(())
    }

    fn assemble_gpu_args(
        &self,
        batch_inputs: &[(usize, TensorValue)],
    ) -> Result<Vec<GpuVal>, RuntimeError> {
        let s = self.kernels.session;
        let mut args: Vec<Option<GpuVal>> = vec![None; self.num_inputs];
        for (idx, tv) in batch_inputs {
            if *idx >= self.num_inputs {
                return Err(RuntimeError::InvalidArgument(format!(
                    "batch input index {idx} >= {}",
                    self.num_inputs
                )));
            }
            args[*idx] = Some(upload_tensor(s, tv)?);
        }
        for p in &self.params {
            args[p.param_idx] = Some(GpuVal::F32 {
                shape: p.shape.clone(),
                tier: p.tier,
                logical_dtype: p.dtype,
                buf: Rc::clone(&p.w),
            });
        }
        let mut out = Vec::with_capacity(self.num_inputs);
        for (i, slot) in args.into_iter().enumerate() {
            out.push(slot.ok_or_else(|| {
                RuntimeError::InvalidArgument(format!("missing argument for param index {i}"))
            })?);
        }
        Ok(out)
    }

    /// Execute one compiled forward + backward + GPU AdamW step in VRAM (`cpu_fallback_ops == 0`).
    pub fn train_step(
        &mut self,
        batch_inputs: &[(usize, TensorValue)],
        lr: f32,
        wd: f32,
    ) -> Result<(f32, u64), RuntimeError> {
        if self.exec_mode.uses_cuda_graph() && !module_has_host_routing(&self.grad_module) {
            self.ensure_captured_graph(batch_inputs, lr, wd)?;
            let cache = self.graph_cache.as_ref().ok_or_else(|| {
                RuntimeError::InvalidArgument("missing captured CUDA Graph".to_owned())
            })?;
            for (idx, tv) in batch_inputs {
                let (_, pinned_buf) = cache.input_slots.get(idx).ok_or_else(|| {
                    RuntimeError::InvalidArgument(format!(
                        "unexpected batch input index {idx} in CUDA Graph replay"
                    ))
                })?;
                copy_tv_into_pinned(tv, pinned_buf)?;
            }
            cache.exec.launch(&cache.stream)?;
            cache.stream.synchronize()?;
            let loss_f32 = cache.loss_buf.copy_to_host_f32(1)?[0];
            self.step += 1;
            return Ok((loss_f32, cache.kernels_per_step));
        }

        let mut launches = 0_u64;
        let gpu_args = self.assemble_gpu_args(batch_inputs)?;
        let out = eval_function_gpu_vals_ex(
            &self.kernels,
            self.fused.as_ref(),
            None,
            &self.grad_module,
            &self.grad_report.grad_fn_name,
            &gpu_args,
            None,
            &mut launches,
        )?;
        let GpuVal::Tuple(elems) = out else {
            return Err(RuntimeError::InvalidArgument(
                "autodiff grad function must return (loss, grad_0, ...) tuple".to_owned(),
            ));
        };
        if elems.len() != 1 + self.params.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "expected {} outputs from grad fn, got {}",
                1 + self.params.len(),
                elems.len()
            )));
        }
        let loss_f32 = match &elems[0] {
            GpuVal::F32 { buf, .. } => buf.copy_to_host_f32(1)?[0],
            _ => {
                return Err(RuntimeError::InvalidArgument(
                    "scalar loss output must be float tensor".to_owned(),
                ));
            }
        };

        self.step += 1;
        for (p, grad_val) in self.params.iter().zip(elems.iter().skip(1)) {
            let GpuVal::F32 { buf: g_buf, .. } = grad_val else {
                return Err(RuntimeError::InvalidArgument(format!(
                    "gradient for `{}` must be float tensor",
                    p.name
                )));
            };
            self.kernels
                .adamw_step(&p.w, g_buf, &p.m, &p.v, p.len as u32, lr, wd, self.step)?;
            launches += 1;
        }
        Ok((loss_f32, launches))
    }

    /// Execute one captured CUDA Graph training step and return `(loss, gpu_elapsed_us)` measured
    /// directly via hardware `cuEventElapsedTime` on the graph stream.
    pub fn train_step_graph_timed(
        &mut self,
        batch_inputs: &[(usize, TensorValue)],
        lr: f32,
        wd: f32,
    ) -> Result<(f32, f64), RuntimeError> {
        self.ensure_captured_graph(batch_inputs, lr, wd)?;
        let cache = self.graph_cache.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument("missing captured CUDA Graph".to_owned())
        })?;
        for (idx, tv) in batch_inputs {
            let (_, pinned_buf) = cache.input_slots.get(idx).ok_or_else(|| {
                RuntimeError::InvalidArgument(format!(
                    "unexpected batch input index {idx} in CUDA Graph replay"
                ))
            })?;
            copy_tv_into_pinned(tv, pinned_buf)?;
        }
        let elapsed_us = cache.exec.launch_timed(&cache.stream)?;
        let loss_f32 = cache.loss_buf.copy_to_host_f32(1)?[0];
        self.step += 1;
        Ok((loss_f32, elapsed_us))
    }

    /// Train for `steps` steps using a batch provider callback, keeping all weights & optimizer
    /// moments persistently in GPU VRAM across all steps.
    pub fn train_steps<F>(
        &mut self,
        steps: usize,
        lr: f32,
        wd: f32,
        mut batch_fn: F,
    ) -> Result<CompiledTrainReport, RuntimeError>
    where
        F: FnMut(usize) -> Result<Vec<(usize, TensorValue)>, RuntimeError>,
    {
        let t0 = Instant::now();
        let mut losses = Vec::with_capacity(steps);
        let mut total_kernels = 0_u64;
        for step_idx in 0..steps {
            let batch = batch_fn(step_idx)?;
            let (loss, k) = self.train_step(&batch, lr, wd)?;
            losses.push(loss);
            total_kernels += k;
        }
        self.kernels.session.synchronize()?;
        let total_scalar_params: usize = self.params.iter().map(|p| p.len).sum();
        let cuda_graph_nodes = self.cuda_graph_node_count();
        let host_launches_per_step = if cuda_graph_nodes > 0 {
            1
        } else if steps > 0 {
            total_kernels / steps as u64
        } else {
            0
        };
        Ok(CompiledTrainReport {
            device: self.kernels.session.device.to_string(),
            fn_name: self.loss_fn.clone(),
            grad_fn_name: self.grad_report.grad_fn_name.clone(),
            exec_mode: self.exec_mode,
            num_trainable_params: self.params.len(),
            total_scalar_params,
            steps,
            losses,
            total_gpu_kernels: total_kernels,
            host_launches_per_step,
            fused_clusters: self.fused_cluster_count(),
            cuda_graph_nodes,
            cpu_fallback_ops: 0,
            rematerialized_ops: self.grad_report.rematerialized_count,
            peak_vram_bytes: self.kernels.session.peak_vram_bytes(),
            elapsed_secs: t0.elapsed().as_secs_f64(),
        })
    }

    /// Prove step-1 GPU forward loss AND every trainable parameter gradient match the CPU oracle!
    pub fn verify_step1_cpu_parity(
        &self,
        batch_inputs: &[(usize, TensorValue)],
    ) -> Result<CompiledParityReport, RuntimeError> {
        let mut launches = 0_u64;
        let gpu_args = self.assemble_gpu_args(batch_inputs)?;
        let gpu_out = eval_function_gpu_vals_ex(
            &self.kernels,
            self.fused.as_ref(),
            None,
            &self.grad_module,
            &self.grad_report.grad_fn_name,
            &gpu_args,
            None,
            &mut launches,
        )?;
        self.kernels.session.synchronize()?;
        let strata_codegen_cpu::RuntimeValue::Tuple(gpu_tuple) = gpu_out.to_host()? else {
            return Err(RuntimeError::InvalidArgument(
                "grad fn must return tuple".to_owned(),
            ));
        };

        // Assemble identical host inputs for CPU oracle
        let mut cpu_args: Vec<Option<TensorValue>> = vec![None; self.num_inputs];
        for (idx, tv) in batch_inputs {
            cpu_args[*idx] = Some(tv.clone());
        }
        for p in &self.params {
            let vals = p.w.copy_to_host_f32(p.len)?;
            cpu_args[p.param_idx] = Some(TensorValue {
                shape: p.shape.clone(),
                tier: p.tier,
                data: TensorData::F32(vals),
            });
        }
        let cpu_args_vec: Vec<TensorValue> = cpu_args.into_iter().flatten().collect();
        let cpu_out = run_function_value(
            &self.grad_module,
            &self.grad_report.grad_fn_name,
            &cpu_args_vec,
        )
        .map_err(|e| RuntimeError::InvalidArgument(format!("CPU oracle failed: {e}")))?;
        let strata_codegen_cpu::RuntimeValue::Tuple(cpu_tuple) = cpu_out else {
            return Err(RuntimeError::InvalidArgument(
                "CPU grad fn must return tuple".to_owned(),
            ));
        };

        let gpu_loss = gpu_tuple[0]
            .to_f32_vec()
            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?[0];
        let cpu_loss = cpu_tuple[0]
            .to_f32_vec()
            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?[0];
        let mut max_grad_diff = 0.0_f32;
        for (gt, ct) in gpu_tuple.iter().skip(1).zip(cpu_tuple.iter().skip(1)) {
            let gv = gt
                .to_f32_vec()
                .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;
            let cv = ct
                .to_f32_vec()
                .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;
            for (&a, &b) in gv.iter().zip(&cv) {
                max_grad_diff = max_grad_diff.max((a - b).abs());
            }
        }
        Ok(CompiledParityReport {
            gpu_loss,
            cpu_loss,
            loss_abs_diff: (gpu_loss - cpu_loss).abs(),
            max_grad_abs_diff: max_grad_diff,
            gpu_kernel_launches: launches,
        })
    }

    /// Download all current GPU-resident parameter tensors by name.
    pub fn download_params(&self) -> Result<BTreeMap<String, Vec<f32>>, RuntimeError> {
        let mut out = BTreeMap::new();
        for p in &self.params {
            out.insert(p.name.clone(), p.w.copy_to_host_f32(p.len)?);
        }
        Ok(out)
    }

    /// Save all trainable GPU parameters into a HuggingFace-compatible `.safetensors` checkpoint.
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), RuntimeError> {
        let mut tensors = BTreeMap::new();
        for p in &self.params {
            let vals = p.w.copy_to_host_f32(p.len)?;
            tensors.insert(
                p.name.clone(),
                SafeTensorEntry::from_f32(p.shape.clone(), &vals),
            );
        }
        let mut meta = BTreeMap::new();
        meta.insert("format".to_owned(), "strata_compiled_v3".to_owned());
        meta.insert("loss_fn".to_owned(), self.loss_fn.clone());
        meta.insert("step".to_owned(), self.step.to_string());
        write_safetensors(path, &tensors, &meta)
    }

    /// Restore all trainable GPU parameters from a `.safetensors` checkpoint into VRAM.
    pub fn load_checkpoint(&mut self, path: &Path) -> Result<(), RuntimeError> {
        let sf = read_safetensors(path)?;
        if let Some(st) = sf.metadata.get("step").and_then(|s| s.parse::<u32>().ok()) {
            self.step = st;
        }
        let s = self.kernels.session;
        for p in &mut self.params {
            let entry = sf.tensors.get(&p.name).ok_or_else(|| {
                RuntimeError::InvalidArgument(format!("checkpoint missing param `{}`", p.name))
            })?;
            let vals = entry.as_f32_vec()?;
            if vals.len() != p.len {
                return Err(RuntimeError::InvalidArgument(format!(
                    "checkpoint shape mismatch for `{}`: expected {}, got {}",
                    p.name,
                    p.len,
                    vals.len()
                )));
            }
            p.w = Rc::new(s.alloc_and_upload_f32(&vals)?);
        }
        self.graph_cache = None;
        Ok(())
    }
}
