#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 18 — Fused Subgraph GPU Executor & Zero-Alloc CUDA Graph Capture Buffer Arena.
//!
//! Compiles `strata_opt::plan_module_gpu_fusion` plans into bespoke zero-spill PTX kernels via
//! `strata_codegen_ptx::emit_fused_plans_ptx`, caches their `CUfunction` handles, and provides
//! `BufferArena` (`Record` -> `Replay`) so arbitrary compiled `TensorIR` DAGs capture cleanly into
//! hardware CUDA Graphs (`cuStreamBeginCapture`) with zero `cuMemAlloc` inside capture.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::rc::Rc;

use strata_codegen_ptx::{PtxTarget, emit_fused_plans_ptx};
use strata_ir::{ConstTensorData, Module};
use strata_opt::{
    FunctionFusionPlan, FusedElemCluster, FusedRowReduceCluster, plan_module_gpu_fusion,
};
use strata_types::{DType, MemoryTier, TernaryLayout};

use crate::executor_ops::{GpuVal, upload_const};
use crate::gpu_ops::GpuKernelLib;
use crate::{CuFunction, CudaSession, DeviceBuffer, LoadedModule, RuntimeError};

/// Execution strategy for compiled Strata `TensorIR` graphs on GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuExecMode {
    /// One kernel per `TensorIR` op (async stream dispatch, no DAG fusion, no CUDA Graph).
    Unfused,
    /// Automatic arbitrary-DAG PTX fusion (`FusedElemCluster` + `FusedRowReduceCluster`), async stream.
    Fused,
    /// Automatic arbitrary-DAG PTX fusion + hardware CUDA Graph capture & single-call replay.
    FusedCudaGraph,
}

/// Compiled & JIT-loaded bespoke fused PTX kernels for every function in a `Module`.
#[derive(Debug)]
pub struct CompiledFusedModule {
    plans: BTreeMap<String, FunctionFusionPlan>,
    ptx_source: Option<String>,
    loaded: Option<LoadedModule>,
    funcs: RefCell<HashMap<String, CuFunction>>,
}

impl CompiledFusedModule {
    /// Plan arbitrary-DAG GPU fusion for `module`, emit verified bespoke PTX kernels, and JIT-load them.
    pub fn compile(
        session: &CudaSession,
        module: &Module,
        target: PtxTarget,
    ) -> Result<Self, RuntimeError> {
        let plans = plan_module_gpu_fusion(module).map_err(|e| {
            RuntimeError::InvalidArgument(format!("GPU fusion planning failed: {e}"))
        })?;
        let ptx_source = emit_fused_plans_ptx(&plans, target)
            .map_err(|e| RuntimeError::InvalidArgument(format!("fused PTX emit failed: {e}")))?;
        let loaded = match &ptx_source {
            Some(ptx) => Some(session.load_ptx(ptx)?),
            None => None,
        };
        Ok(Self {
            plans,
            ptx_source,
            loaded,
            funcs: RefCell::new(HashMap::new()),
        })
    }

    #[must_use]
    pub fn plan_for(&self, fn_name: &str) -> Option<&FunctionFusionPlan> {
        self.plans.get(fn_name)
    }

    #[must_use]
    pub fn ptx_source(&self) -> Option<&str> {
        self.ptx_source.as_deref()
    }

    /// Total fused multi-op clusters compiled across all functions and loop bodies in the module.
    #[must_use]
    pub fn total_clusters(&self) -> usize {
        self.plans
            .values()
            .map(|p| {
                p.all_elem_clusters().len()
                    + p.all_reduce_clusters().len()
                    + p.all_gemm_clusters().len()
            })
            .sum()
    }

    /// Resolve (and cache) a fused kernel symbol from the JIT-loaded fused PTX module.
    pub(crate) fn get_func(
        &self,
        session: &CudaSession,
        symbol: &str,
    ) -> Result<CuFunction, RuntimeError> {
        if let Some(&f) = self.funcs.borrow().get(symbol) {
            return Ok(f);
        }
        let loaded = self.loaded.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("fused module has no loaded PTX for `{symbol}`"))
        })?;
        let f = session.get_function(loaded, symbol)?;
        self.funcs.borrow_mut().insert(symbol.to_owned(), f);
        Ok(f)
    }
}

/// Deterministic GPU buffer arena enabling zero-`cuMemAlloc` hardware CUDA Graph capture.
///
/// - **Pass 1 (`Record`)**: allocates every intermediate & metadata `DeviceBuffer` normally and
///   retains an `Rc<DeviceBuffer>` handle so every device address stays pinned and alive.
/// - **Pass 2 (`Replay`)**: runs inside `cuStreamBeginCapture` and replays the exact pre-allocated
///   buffers in deterministic order with ZERO `cuMemAlloc` and ZERO host-to-device copies!
#[derive(Debug)]
pub(crate) enum BufferArena {
    Record {
        bufs: Vec<Rc<DeviceBuffer>>,
        consts: Vec<GpuVal>,
    },
    Replay {
        bufs: Vec<Rc<DeviceBuffer>>,
        consts: Vec<GpuVal>,
        buf_cursor: usize,
        const_cursor: usize,
    },
}

impl BufferArena {
    pub(crate) fn new_record() -> Self {
        Self::Record {
            bufs: Vec::new(),
            consts: Vec::new(),
        }
    }

    pub(crate) fn into_replay(self) -> Self {
        match self {
            Self::Record { bufs, consts }
            | Self::Replay {
                bufs,
                consts,
                buf_cursor: _,
                const_cursor: _,
            } => Self::Replay {
                bufs,
                consts,
                buf_cursor: 0,
                const_cursor: 0,
            },
        }
    }

    pub(crate) fn alloc_bytes(
        &mut self,
        session: &CudaSession,
        bytes: usize,
    ) -> Result<Rc<DeviceBuffer>, RuntimeError> {
        let req = bytes.max(1);
        match self {
            Self::Record { bufs, .. } => {
                let b = Rc::new(session.alloc_bytes(req)?);
                bufs.push(Rc::clone(&b));
                Ok(b)
            }
            Self::Replay {
                bufs, buf_cursor, ..
            } => {
                let b = bufs.get(*buf_cursor).ok_or_else(|| {
                    RuntimeError::InvalidArgument(format!(
                        "CUDA graph buffer arena exhausted at slot {buf_cursor}"
                    ))
                })?;
                if b.byte_len() < req {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "CUDA graph buffer slot {buf_cursor} too small: have {}B, need {req}B",
                        b.byte_len()
                    )));
                }
                *buf_cursor += 1;
                Ok(Rc::clone(b))
            }
        }
    }

    pub(crate) fn alloc_u32(
        &mut self,
        session: &CudaSession,
        data: &[u32],
    ) -> Result<Rc<DeviceBuffer>, RuntimeError> {
        let req = std::mem::size_of_val(data).max(1);
        match self {
            Self::Record { bufs, .. } => {
                let b = Rc::new(session.alloc_and_upload_u32(data)?);
                bufs.push(Rc::clone(&b));
                Ok(b)
            }
            Self::Replay {
                bufs, buf_cursor, ..
            } => {
                let b = bufs.get(*buf_cursor).ok_or_else(|| {
                    RuntimeError::InvalidArgument(format!(
                        "CUDA graph u32 arena exhausted at slot {buf_cursor}"
                    ))
                })?;
                if b.byte_len() < req {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "CUDA graph u32 slot {buf_cursor} too small: have {}B, need {req}B",
                        b.byte_len()
                    )));
                }
                *buf_cursor += 1;
                Ok(Rc::clone(b))
            }
        }
    }

    pub(crate) fn alloc_const(
        &mut self,
        session: &CudaSession,
        data: &ConstTensorData,
        shape: Vec<usize>,
        tier: MemoryTier,
    ) -> Result<GpuVal, RuntimeError> {
        match self {
            Self::Record { consts, .. } => {
                let v = upload_const(session, data, shape, tier)?;
                consts.push(v.clone());
                Ok(v)
            }
            Self::Replay {
                consts,
                const_cursor,
                ..
            } => {
                let v = consts.get(*const_cursor).ok_or_else(|| {
                    RuntimeError::InvalidArgument(format!(
                        "CUDA graph const arena exhausted at slot {const_cursor}"
                    ))
                })?;
                *const_cursor += 1;
                Ok(v.clone())
            }
        }
    }
}

/// Launch a compiled `FusedElemCluster` PTX kernel onto `kernels.active_stream()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_elem_cluster(
    kernels: &GpuKernelLib<'_>,
    fused: &CompiledFusedModule,
    cluster: &FusedElemCluster,
    in_ptrs: &[u64],
    out_shape: &[usize],
    out_bufs: &[Rc<DeviceBuffer>],
    out_tiers: &[MemoryTier],
) -> Result<Vec<GpuVal>, RuntimeError> {
    let n: usize = out_shape.iter().product();
    let func = fused.get_func(kernels.session, &cluster.symbol)?;
    let mut ptr_storage: Vec<u64> = Vec::with_capacity(in_ptrs.len() + out_bufs.len());
    ptr_storage.extend_from_slice(in_ptrs);
    for b in out_bufs {
        ptr_storage.push(b.as_device_ptr());
    }
    let mut n_u32 = n as u32;
    let mut params: Vec<*mut c_void> = Vec::with_capacity(ptr_storage.len() + 1);
    for p in &mut ptr_storage {
        params.push((p as *mut u64).cast());
    }
    params.push((&mut n_u32 as *mut u32).cast());

    if n > 0 {
        // SAFETY: `func` belongs to `fused.loaded` and `params` matches `emit_fused_elem_cluster`'s ABI.
        unsafe {
            kernels.session.launch_function_on_stream(
                func,
                ((n as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                kernels.active_stream(),
                &mut params,
            )?;
        }
    }

    let mut results = Vec::with_capacity(cluster.outputs.len());
    for ((fo, buf), &tier) in cluster.outputs.iter().zip(out_bufs).zip(out_tiers) {
        let val = match fo.dtype {
            DType::T1_58 | DType::U2 | DType::Fp4 => GpuVal::SubByte {
                shape: out_shape.to_vec(),
                tier,
                dtype: fo.dtype,
                layout: TernaryLayout::Radix3x5,
                f32_buf: Rc::clone(buf),
                radix_buf: None,
            },
            DType::F32 | DType::Bf16 | DType::I32 => GpuVal::F32 {
                shape: out_shape.to_vec(),
                tier,
                logical_dtype: fo.dtype,
                buf: Rc::clone(buf),
            },
        };
        results.push(val);
    }
    Ok(results)
}

/// Launch a compiled warp-shuffle `FusedRowReduceCluster` PTX kernel onto `kernels.active_stream()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_row_reduce_cluster(
    kernels: &GpuKernelLib<'_>,
    fused: &CompiledFusedModule,
    cluster: &FusedRowReduceCluster,
    pre_ptrs: &[u64],
    post_ptrs: &[u64],
    rows: u32,
    cols: u32,
    out_shape: Vec<usize>,
    out_tier: MemoryTier,
    out_buf: Rc<DeviceBuffer>,
) -> Result<GpuVal, RuntimeError> {
    let func = fused.get_func(kernels.session, &cluster.symbol)?;
    let mut ptr_storage: Vec<u64> = Vec::with_capacity(pre_ptrs.len() + post_ptrs.len() + 1);
    ptr_storage.extend_from_slice(pre_ptrs);
    ptr_storage.extend_from_slice(post_ptrs);
    ptr_storage.push(out_buf.as_device_ptr());
    let mut rows_u32 = rows;
    let mut cols_u32 = cols;
    let mut params: Vec<*mut c_void> = Vec::with_capacity(ptr_storage.len() + 2);
    for p in &mut ptr_storage {
        params.push((p as *mut u64).cast());
    }
    params.push((&mut rows_u32 as *mut u32).cast());
    params.push((&mut cols_u32 as *mut u32).cast());

    if rows > 0 {
        // SAFETY: `func` belongs to `fused.loaded` and `params` matches `emit_fused_row_reduce_cluster`'s ABI.
        unsafe {
            kernels.session.launch_function_on_stream(
                func,
                (rows, 1, 1),
                (32, 1, 1),
                0,
                kernels.active_stream(),
                &mut params,
            )?;
        }
    }

    Ok(GpuVal::F32 {
        shape: out_shape,
        tier: out_tier,
        logical_dtype: cluster.output.dtype,
        buf: out_buf,
    })
}
