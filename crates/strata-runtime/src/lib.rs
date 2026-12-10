#![deny(unsafe_op_in_unsafe_fn)]

pub mod adaptive_spec;
pub mod async_prefetch;
pub mod autotuner;
pub mod autotuner_tc;
pub mod basis_moe;
pub mod bitcos;
pub mod bitplane_spec;
pub mod bittune_ops;
pub mod bpe;
mod bpe_hf;
pub mod byte_patch;
pub mod compiled_trainer;
pub mod cpu_async_optim;
pub mod cpu_cold_ffn;
pub mod cpu_cold_moe;
pub mod cuda_graph;
pub mod dataset;
pub mod decode_graph;
pub mod diffedit;
pub mod dist_serve;
pub mod draft_fit;
pub mod evolve_runner;
pub mod executor;
mod executor_fused;
mod executor_ops;
mod ffi;
pub mod gguf;
pub mod gpu_genesis;
mod gpu_genesis_m1;
pub mod gpu_llm;
pub mod gpu_ops;
mod gpu_ops_nd;
mod gpu_ops_vision;
pub mod hetero_moe;
pub mod hw_probe;
pub mod integrity;
pub mod invent_jit;
pub mod invent_v2;
pub mod jepa_mm;
pub mod json_mini;
pub mod l2_persist;
pub mod layer_pipe;
pub mod lossless_codec;
pub mod model_loader;
pub mod nccl;
pub mod neurogenesis;
pub mod ngram_prefetch;
pub mod nvme_stream;
pub mod offload;
pub mod pretrain;
pub mod profiler;
pub mod qwen4_ops;
pub mod radix_tiers;
pub mod safetensors;
pub mod sampler;
pub mod shard;
pub mod solo_zero;
pub mod spec_decode;
pub mod superopt_runner;
pub mod tiered_kv;
pub mod trainer;
mod trainer_cpu;
pub mod vram_arena;
pub mod vram_virtual_exec;

pub use cuda_graph::{CudaEvent, CudaGraphExec, CudaStream};
pub use executor_fused::{CompiledFusedModule, GpuExecMode};
pub use ffi::{CuDevicePtr, CuFunction, CuStream};
pub use nccl::{Fsdp2Zero2Engine, MultiRankGpuGroup, OverlappedCommContext};

use std::cell::{Cell, RefCell};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::fmt;
use std::ptr;
use std::rc::Rc;

use strata_codegen_ptx::PtxTarget;

use crate::ffi::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, CU_JIT_ERROR_LOG_BUFFER,
    CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
    CU_JIT_INPUT_PTX, CU_JIT_LOG_VERBOSE, CU_JIT_MAX_REGISTERS, CU_JIT_TARGET,
    CU_SHAREDMEM_CARVEOUT_MAX_SHARED, CU_TARGET_COMPUTE_75, CU_TARGET_COMPUTE_80,
    CU_TARGET_COMPUTE_89, CU_TARGET_COMPUTE_90, CU_TARGET_COMPUTE_90A, CU_TARGET_COMPUTE_100A,
    CU_TARGET_COMPUTE_120, CU_TARGET_COMPUTE_120A, CUDA_ERROR_NO_BINARY_FOR_GPU, CUDA_SUCCESS,
    CuContext, CuDevice, CuEvent, CuLinkState, CuModule, CuResult, CudaApi, to_c_string,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeError {
    DriverNotAvailable(String),
    NoCudaDevice,
    CudaApiError { op: &'static str, code: i32 },
    PtxJitFailed { code: i32, log: String },
    InvalidArgument(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DriverNotAvailable(msg) => write!(f, "CUDA driver unavailable: {msg}"),
            Self::NoCudaDevice => f.write_str("no CUDA-capable GPU detected"),
            Self::CudaApiError { op, code } => {
                write!(f, "CUDA driver call `{op}` failed (CUresult={code})")
            }
            Self::PtxJitFailed { code, log } => {
                write!(f, "PTX JIT compilation failed (CUresult={code}): {log}")
            }
            Self::InvalidArgument(msg) => write!(f, "runtime invalid argument: {msg}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

fn check_cu(op: &'static str, code: CuResult) -> Result<(), RuntimeError> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(RuntimeError::CudaApiError { op, code })
    }
}

/// Hardware summary of a detected NVIDIA CUDA device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub total_vram_bytes: u64,
    pub sm_count: i32,
}

impl CudaDeviceInfo {
    /// Highest Strata PTX target directly executable on this GPU.
    ///
    /// - Datacenter Blackwell `sm_100` (`10.0`) -> `PtxTarget::Sm100a` (`tcgen05` / TMEM).
    /// - Consumer Blackwell `sm_120` (`12.0`, e.g., RTX 5090 / RTX PRO 6000) -> `PtxTarget::Sm120`
    ///   (native PTX 8.7 general compute; use `PtxTarget::Sm120a` explicitly for FP4 `m16n8k64` TC).
    /// - Other `>= 9.x` compute capabilities safely target forward-compatible `PtxTarget::Sm90`.
    #[must_use]
    pub const fn best_ptx_target(&self) -> Option<PtxTarget> {
        if self.compute_major == 12 && self.compute_minor == 0 {
            Some(PtxTarget::Sm120)
        } else if self.compute_major == 10 && self.compute_minor == 0 {
            Some(PtxTarget::Sm100a)
        } else if self.compute_major >= 9 {
            Some(PtxTarget::Sm90)
        } else if self.compute_major == 8 && self.compute_minor >= 9 {
            Some(PtxTarget::Sm89)
        } else if self.compute_major == 8 {
            Some(PtxTarget::Sm80)
        } else if self.compute_major == 7 && self.compute_minor >= 5 {
            Some(PtxTarget::Sm75)
        } else {
            None
        }
    }

    /// Safe forward-compatible baseline PTX target for JIT fallback (e.g., if a host CUDA driver
    /// predates PTX 8.7 on a newer `sm_120`/`sm_12x` GPU).
    #[must_use]
    pub const fn safe_fallback_ptx_target(&self) -> Option<PtxTarget> {
        if self.compute_major >= 9 {
            Some(PtxTarget::Sm90)
        } else {
            self.best_ptx_target()
        }
    }
}

impl fmt::Display for CudaDeviceInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GPU {}: {} (sm_{}{}, {} SMs, {:.2} GiB VRAM)",
            self.ordinal,
            self.name,
            self.compute_major,
            self.compute_minor,
            self.sm_count,
            self.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        )
    }
}

/// Probe all installed NVIDIA CUDA devices dynamically without linking CUDA at build time.
pub fn detect_cuda_devices() -> Result<Vec<CudaDeviceInfo>, RuntimeError> {
    let api = CudaApi::load().map_err(RuntimeError::DriverNotAvailable)?;
    // SAFETY: `cuInit(0)` is safe to invoke repeatedly after dynamically loading the CUDA driver.
    check_cu("cuInit", unsafe { (api.cu_init)(0) })?;

    let mut count: c_int = 0;
    check_cu("cuDeviceGetCount", unsafe {
        (api.cu_device_get_count)(&mut count)
    })?;
    if count <= 0 {
        return Err(RuntimeError::NoCudaDevice);
    }

    let mut devices = Vec::with_capacity(count as usize);
    for ordinal in 0..count {
        let mut dev: CuDevice = 0;
        check_cu("cuDeviceGet", unsafe {
            (api.cu_device_get)(&mut dev, ordinal)
        })?;

        let mut name_buf = [0_u8; 256];
        check_cu("cuDeviceGetName", unsafe {
            (api.cu_device_get_name)(
                name_buf.as_mut_ptr().cast::<c_char>(),
                name_buf.len() as c_int,
                dev,
            )
        })?;
        let name = CStr::from_bytes_until_nul(&name_buf).map_or_else(
            |_| "Unknown NVIDIA GPU".to_owned(),
            |c| c.to_string_lossy().into_owned(),
        );

        let mut major: c_int = 0;
        let mut minor: c_int = 0;
        let mut sm_count: c_int = 0;
        let mut total_mem: usize = 0;
        check_cu("cuDeviceGetAttribute(MAJOR)", unsafe {
            (api.cu_device_get_attribute)(
                &mut major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                dev,
            )
        })?;
        check_cu("cuDeviceGetAttribute(MINOR)", unsafe {
            (api.cu_device_get_attribute)(
                &mut minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                dev,
            )
        })?;
        check_cu("cuDeviceGetAttribute(SM_COUNT)", unsafe {
            (api.cu_device_get_attribute)(
                &mut sm_count,
                CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                dev,
            )
        })?;
        check_cu("cuDeviceTotalMem", unsafe {
            (api.cu_device_total_mem)(&mut total_mem, dev)
        })?;

        devices.push(CudaDeviceInfo {
            ordinal,
            name,
            compute_major: major,
            compute_minor: minor,
            total_vram_bytes: total_mem as u64,
            sm_count,
        });
    }
    Ok(devices)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CtxOwnership {
    Created,
    Primary(CuDevice),
    Borrowed,
}

pub(crate) struct SessionInner {
    pub(crate) api: CudaApi,
    ctx: CuContext,
    ownership: CtxOwnership,
    current_vram: Cell<u64>,
    peak_vram: Cell<u64>,
    alloc_calls: Cell<u64>,
}

impl fmt::Debug for SessionInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionInner")
            .field("ownership", &self.ownership)
            .field("current_vram", &self.current_vram.get())
            .field("peak_vram", &self.peak_vram.get())
            .finish()
    }
}

impl Drop for SessionInner {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            match self.ownership {
                CtxOwnership::Created => {
                    // SAFETY: Context was created by `cuCtxCreate` and is destroyed once here.
                    let _ = unsafe { (self.api.cu_ctx_destroy)(self.ctx) };
                }
                CtxOwnership::Primary(dev) => {
                    // SAFETY: Primary context was retained once via `cuDevicePrimaryCtxRetain`.
                    let _ = unsafe { (self.api.cu_device_primary_ctx_release)(dev) };
                }
                CtxOwnership::Borrowed => {}
            }
            self.ctx = ptr::null_mut();
        }
    }
}

/// Active CUDA context with VRAM accounting, PTX JIT loader, and CUDA-event kernel timer.
#[derive(Debug)]
pub struct CudaSession {
    pub(crate) inner: Rc<SessionInner>,
    pub device: CudaDeviceInfo,
    pub(crate) profiler_active: Cell<bool>,
    pub(crate) profiler_pending: RefCell<Option<(String, u64, u64)>>,
    pub(crate) profiler_traces: RefCell<Vec<profiler::RawLaunchTrace>>,
}

impl CudaSession {
    pub fn new(device_ordinal: i32) -> Result<Self, RuntimeError> {
        let devices = detect_cuda_devices()?;
        let device = devices
            .into_iter()
            .find(|d| d.ordinal == device_ordinal)
            .ok_or(RuntimeError::NoCudaDevice)?;

        let api = CudaApi::load().map_err(RuntimeError::DriverNotAvailable)?;
        check_cu("cuInit", unsafe { (api.cu_init)(0) })?;
        let mut dev: CuDevice = 0;
        check_cu("cuDeviceGet", unsafe {
            (api.cu_device_get)(&mut dev, device_ordinal)
        })?;
        let mut ctx: CuContext = ptr::null_mut();
        check_cu("cuCtxCreate", unsafe {
            (api.cu_ctx_create)(&mut ctx, 0, dev)
        })?;

        Ok(Self {
            inner: Rc::new(SessionInner {
                api,
                ctx,
                ownership: CtxOwnership::Created,
                current_vram: Cell::new(0),
                peak_vram: Cell::new(0),
                alloc_calls: Cell::new(0),
            }),
            device,
            profiler_active: Cell::new(false),
            profiler_pending: RefCell::new(None),
            profiler_traces: RefCell::new(Vec::new()),
        })
    }

    /// Attach to the caller's already-active CUDA context (e.g., PyTorch's CUDA context) without
    /// taking ownership of context teardown. If no context is bound yet, retains and activates the
    /// device's **Primary CUDA Context** (`cuDevicePrimaryCtxRetain`) so subsequent PyTorch/CUDA
    /// Runtime initialization shares the exact same `CUcontext` seamlessly.
    pub fn attach_or_new(device_ordinal: i32) -> Result<Self, RuntimeError> {
        let api = CudaApi::load().map_err(RuntimeError::DriverNotAvailable)?;
        check_cu("cuInit", unsafe { (api.cu_init)(0) })?;
        let devices = detect_cuda_devices()?;
        let device = devices
            .into_iter()
            .find(|d| d.ordinal == device_ordinal)
            .ok_or(RuntimeError::NoCudaDevice)?;

        let mut cur_ctx: CuContext = ptr::null_mut();
        let code = unsafe { (api.cu_ctx_get_current)(&mut cur_ctx) };
        if code == CUDA_SUCCESS && !cur_ctx.is_null() {
            return Ok(Self {
                inner: Rc::new(SessionInner {
                    api,
                    ctx: cur_ctx,
                    ownership: CtxOwnership::Borrowed,
                    current_vram: Cell::new(0),
                    peak_vram: Cell::new(0),
                    alloc_calls: Cell::new(0),
                }),
                device,
                profiler_active: Cell::new(false),
                profiler_pending: RefCell::new(None),
                profiler_traces: RefCell::new(Vec::new()),
            });
        }

        let mut dev: CuDevice = 0;
        check_cu("cuDeviceGet", unsafe {
            (api.cu_device_get)(&mut dev, device_ordinal)
        })?;
        let mut primary_ctx: CuContext = ptr::null_mut();
        check_cu("cuDevicePrimaryCtxRetain", unsafe {
            (api.cu_device_primary_ctx_retain)(&mut primary_ctx, dev)
        })?;
        check_cu("cuCtxSetCurrent", unsafe {
            (api.cu_ctx_set_current)(primary_ctx)
        })?;
        Ok(Self {
            inner: Rc::new(SessionInner {
                api,
                ctx: primary_ctx,
                ownership: CtxOwnership::Primary(dev),
                current_vram: Cell::new(0),
                peak_vram: Cell::new(0),
                alloc_calls: Cell::new(0),
            }),
            device,
            profiler_active: Cell::new(false),
            profiler_pending: RefCell::new(None),
            profiler_traces: RefCell::new(Vec::new()),
        })
    }

    /// Create a new non-blocking hardware CUDA stream on this session.
    pub fn create_stream(&self) -> Result<CudaStream, RuntimeError> {
        CudaStream::new(self)
    }

    #[must_use]
    pub fn current_vram_bytes(&self) -> u64 {
        self.inner.current_vram.get()
    }

    #[must_use]
    pub fn peak_vram_bytes(&self) -> u64 {
        self.inner.peak_vram.get()
    }

    /// Exact count of `cuMemAlloc` driver calls issued on this session since creation or last reset.
    #[must_use]
    pub fn alloc_calls(&self) -> u64 {
        self.inner.alloc_calls.get()
    }

    /// Reset the `cuMemAlloc` telemetry counter (e.g. immediately before steady-state training steps).
    pub fn reset_alloc_calls(&self) {
        self.inner.alloc_calls.set(0);
    }

    /// Allocate a page-locked (pinned) host memory buffer via `cuMemHostAlloc` for asynchronous
    /// overlapped PCIe DMA (`cuMemcpyHtoDAsync` / `cuMemcpyDtoHAsync`).
    pub fn alloc_pinned_host(
        &self,
        bytes: usize,
        write_combined: bool,
    ) -> Result<PinnedHostBuffer, RuntimeError> {
        let alloc_size = bytes.max(1);
        let flags = if write_combined {
            crate::ffi::CU_MEMHOSTALLOC_PORTABLE | crate::ffi::CU_MEMHOSTALLOC_WRITECOMBINED
        } else {
            crate::ffi::CU_MEMHOSTALLOC_PORTABLE
        };
        let mut host_ptr: *mut c_void = ptr::null_mut();
        check_cu("cuMemHostAlloc", unsafe {
            (self.inner.api.cu_mem_host_alloc)(&mut host_ptr, alloc_size, flags)
        })?;
        Ok(PinnedHostBuffer {
            session: Rc::clone(&self.inner),
            ptr: host_ptr.cast::<u8>(),
            bytes: alloc_size,
        })
    }

    /// Asynchronously copy `bytes` from pinned host pointer `src_host` to device pointer `dst_dev`
    /// on `stream` (returns immediately on host; hardware DMA engine performs PCIe transfer).
    ///
    /// # Safety
    /// `src_host` must remain valid & unmutated until DMA completes on `stream`; `dst_dev` must
    /// point to at least `bytes` of valid device memory; `stream` must be null or valid on this context.
    pub unsafe fn copy_htod_async(
        &self,
        dst_dev: CuDevicePtr,
        src_host: *const u8,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), RuntimeError> {
        if bytes == 0 {
            return Ok(());
        }
        check_cu("cuMemcpyHtoDAsync", unsafe {
            (self.inner.api.cu_memcpy_htod_async)(dst_dev, src_host.cast::<c_void>(), bytes, stream)
        })
    }

    /// Asynchronously copy `bytes` from device pointer `src_dev` to pinned host pointer `dst_host`
    /// on `stream` (returns immediately on host; hardware DMA engine performs PCIe transfer).
    ///
    /// # Safety
    /// `dst_host` must remain valid & untouched until DMA completes on `stream`; `src_dev` must
    /// point to at least `bytes` of valid device memory; `stream` must be null or valid on this context.
    pub unsafe fn copy_dtoh_async(
        &self,
        dst_host: *mut u8,
        src_dev: CuDevicePtr,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), RuntimeError> {
        if bytes == 0 {
            return Ok(());
        }
        check_cu("cuMemcpyDtoHAsync", unsafe {
            (self.inner.api.cu_memcpy_dtoh_async)(dst_host.cast::<c_void>(), src_dev, bytes, stream)
        })
    }

    pub fn synchronize(&self) -> Result<(), RuntimeError> {
        check_cu("cuCtxSynchronize", unsafe {
            (self.inner.api.cu_ctx_synchronize)()
        })
    }

    pub fn alloc_bytes(&self, bytes: usize) -> Result<DeviceBuffer, RuntimeError> {
        let alloc_size = bytes.max(1);
        let mut ptr_dev: CuDevicePtr = 0;
        check_cu("cuMemAlloc", unsafe {
            (self.inner.api.cu_mem_alloc)(&mut ptr_dev, alloc_size)
        })?;
        self.inner
            .alloc_calls
            .set(self.inner.alloc_calls.get().saturating_add(1));
        let cur = self
            .inner
            .current_vram
            .get()
            .saturating_add(alloc_size as u64);
        self.inner.current_vram.set(cur);
        if cur > self.inner.peak_vram.get() {
            self.inner.peak_vram.set(cur);
        }
        Ok(DeviceBuffer {
            session: Rc::clone(&self.inner),
            ptr: ptr_dev,
            bytes: alloc_size,
            owns_mem: true,
        })
    }

    /// Wrap an externally-owned GPU `CUdeviceptr` (e.g., PyTorch `tensor.data_ptr()`) as a
    /// zero-copy borrowed `DeviceBuffer` that does NOT call `cuMemFree` on drop.
    ///
    /// # Safety
    /// `ptr` must remain valid and allocated on this CUDA context for at least `bytes` bytes
    /// until the returned `DeviceBuffer` (and any clones of its `Rc`) are dropped.
    pub unsafe fn borrow_device_ptr(&self, ptr: CuDevicePtr, bytes: usize) -> DeviceBuffer {
        DeviceBuffer {
            session: Rc::clone(&self.inner),
            ptr,
            bytes,
            owns_mem: false,
        }
    }

    /// Raw unmanaged GPU allocation for C-ABI callers (`strata_py_alloc`), freed via `raw_free_ptr`.
    pub fn raw_alloc_bytes(&self, bytes: usize) -> Result<CuDevicePtr, RuntimeError> {
        let alloc_size = bytes.max(1);
        let mut ptr_dev: CuDevicePtr = 0;
        check_cu("cuMemAlloc", unsafe {
            (self.inner.api.cu_mem_alloc)(&mut ptr_dev, alloc_size)
        })?;
        self.inner
            .alloc_calls
            .set(self.inner.alloc_calls.get().saturating_add(1));
        Ok(ptr_dev)
    }

    /// Free a raw GPU pointer allocated by `raw_alloc_bytes`.
    ///
    /// # Safety
    /// `ptr` must have been allocated by `raw_alloc_bytes` on this context and not yet freed.
    pub unsafe fn raw_free_ptr(&self, ptr: CuDevicePtr) -> Result<(), RuntimeError> {
        if ptr == 0 {
            return Ok(());
        }
        check_cu("cuMemFree", unsafe { (self.inner.api.cu_mem_free)(ptr) })
    }

    /// Copy raw host bytes to an arbitrary `CUdeviceptr`.
    ///
    /// # Safety
    /// `dst` must be a valid GPU allocation of at least `src.len()` bytes.
    pub unsafe fn raw_htod_bytes(&self, dst: CuDevicePtr, src: &[u8]) -> Result<(), RuntimeError> {
        if src.is_empty() {
            return Ok(());
        }
        check_cu("cuMemcpyHtoD", unsafe {
            (self.inner.api.cu_memcpy_htod)(dst, src.as_ptr().cast::<c_void>(), src.len())
        })
    }

    /// Copy raw bytes from an arbitrary `CUdeviceptr` to host memory.
    ///
    /// # Safety
    /// `src` must be a valid GPU allocation of at least `dst.len()` bytes.
    pub unsafe fn raw_dtoh_bytes(
        &self,
        dst: &mut [u8],
        src: CuDevicePtr,
    ) -> Result<(), RuntimeError> {
        if dst.is_empty() {
            return Ok(());
        }
        check_cu("cuMemcpyDtoH", unsafe {
            (self.inner.api.cu_memcpy_dtoh)(dst.as_mut_ptr().cast::<c_void>(), src, dst.len())
        })
    }

    pub fn alloc_and_upload_f32(&self, data: &[f32]) -> Result<DeviceBuffer, RuntimeError> {
        let buf = self.alloc_bytes(std::mem::size_of_val(data))?;
        buf.copy_from_host_f32(data)?;
        Ok(buf)
    }

    pub fn alloc_and_upload_u8(&self, data: &[u8]) -> Result<DeviceBuffer, RuntimeError> {
        let buf = self.alloc_bytes(data.len())?;
        buf.copy_from_host_u8(data)?;
        Ok(buf)
    }

    pub fn alloc_and_upload_u16(&self, data: &[u16]) -> Result<DeviceBuffer, RuntimeError> {
        let buf = self.alloc_bytes(std::mem::size_of_val(data))?;
        buf.copy_from_host_u16(data)?;
        Ok(buf)
    }

    pub fn alloc_and_upload_u32(&self, data: &[u32]) -> Result<DeviceBuffer, RuntimeError> {
        let buf = self.alloc_bytes(std::mem::size_of_val(data))?;
        buf.copy_from_host_u32(data)?;
        Ok(buf)
    }

    /// JIT-compile PTX source into a live CUDA device module via `cuModuleLoadDataEx`.
    pub fn load_ptx(&self, ptx_source: &str) -> Result<LoadedModule, RuntimeError> {
        let c_ptx = to_c_string(ptx_source).map_err(RuntimeError::InvalidArgument)?;
        let mut error_log = vec![0_u8; 8192];
        let mut options = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut option_values: [*mut c_void; 2] = [
            error_log.as_mut_ptr().cast::<c_void>(),
            error_log.len() as *mut c_void,
        ];
        let mut module: CuModule = ptr::null_mut();
        let code = unsafe {
            (self.inner.api.cu_module_load_data_ex)(
                &mut module,
                c_ptx.as_ptr().cast::<c_void>(),
                options.len() as u32,
                options.as_mut_ptr(),
                option_values.as_mut_ptr(),
            )
        };
        if code != CUDA_SUCCESS {
            let log = CStr::from_bytes_until_nul(&error_log).map_or_else(
                |_| "<non-utf8 JIT log>".to_owned(),
                |c| c.to_string_lossy().into_owned(),
            );
            return Err(RuntimeError::PtxJitFailed { code, log });
        }
        Ok(LoadedModule {
            session: Rc::clone(&self.inner),
            module,
        })
    }

    /// Load a precompiled ELF64 SASS CUBIN image directly onto the active GPU via `cuModuleLoadDataEx`.
    pub fn load_cubin(&self, cubin: &[u8]) -> Result<LoadedModule, RuntimeError> {
        let mut error_log = vec![0_u8; 8192];
        let mut options = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut option_values: [*mut c_void; 2] = [
            error_log.as_mut_ptr().cast::<c_void>(),
            ptr::without_provenance_mut(error_log.len()),
        ];
        let mut module: CuModule = ptr::null_mut();
        let code = unsafe {
            (self.inner.api.cu_module_load_data_ex)(
                &mut module,
                cubin.as_ptr().cast::<c_void>(),
                options.len() as u32,
                options.as_mut_ptr(),
                option_values.as_mut_ptr(),
            )
        };
        if code != CUDA_SUCCESS {
            let log = CStr::from_bytes_until_nul(&error_log).map_or_else(
                |_| "<non-utf8 CUBIN log>".to_owned(),
                |c| c.to_string_lossy().into_owned(),
            );
            return Err(RuntimeError::PtxJitFailed { code, log });
        }
        Ok(LoadedModule {
            session: Rc::clone(&self.inner),
            module,
        })
    }

    /// Load a precompiled CUBIN, automatically falling back to forward-compatible driver PTX JIT
    /// if the CUBIN's SASS target does not match the live GPU (`CUresult=209`,
    /// `CUDA_ERROR_NO_BINARY_FOR_GPU`, e.g. `sm_90` CUBIN loaded on `sm_120`/`sm_12x` silicon).
    pub fn load_cubin_or_ptx(
        &self,
        cubin: &[u8],
        ptx_source: &str,
    ) -> Result<LoadedModule, RuntimeError> {
        match self.load_cubin(cubin) {
            Ok(m) => Ok(m),
            Err(RuntimeError::PtxJitFailed { code, .. })
                if code == CUDA_ERROR_NO_BINARY_FOR_GPU =>
            {
                self.load_ptx(ptx_source)
            }
            Err(e) => Err(e),
        }
    }

    /// Emit and JIT-load PTX for this device's `best_ptx_target()`, falling back seamlessly to
    /// `safe_fallback_ptx_target()` (`sm_90` PTX) if the installed CUDA driver rejects newer PTX
    /// versions or target ISA headers (guaranteeing zero `CUresult=209` startup failures on `sm_120`).
    pub fn load_emitted_ptx_with_fallback<E: fmt::Display>(
        &self,
        mut emit: impl FnMut(PtxTarget) -> Result<String, E>,
    ) -> Result<(PtxTarget, LoadedModule), RuntimeError> {
        let primary = self.device.best_ptx_target().ok_or_else(|| {
            RuntimeError::InvalidArgument(format!(
                "GPU sm_{}{} is below minimum supported sm_75",
                self.device.compute_major, self.device.compute_minor
            ))
        })?;
        let ptx = emit(primary)
            .map_err(|e| RuntimeError::InvalidArgument(format!("PTX emit failed: {e}")))?;
        match self.load_ptx(&ptx) {
            Ok(module) => Ok((primary, module)),
            Err(primary_err) => {
                if let Some(fallback) = self.device.safe_fallback_ptx_target()
                    && fallback != primary
                    && let Ok(fb_ptx) = emit(fallback)
                    && let Ok(module) = self.load_ptx(&fb_ptx)
                {
                    return Ok((fallback, module));
                }
                Err(primary_err)
            }
        }
    }

    /// Output returned by NVIDIA's real in-driver `ptxas` compiler (`cuLinkComplete`).
    pub fn compile_ptx_for_target_with_log(
        &self,
        ptx_source: &str,
        target: PtxTarget,
    ) -> Result<(Vec<u8>, String), RuntimeError> {
        self.compile_ptx_for_target_with_opts(ptx_source, target, None)
    }

    /// Compile PTX via NVIDIA's real in-driver `ptxas` (`cuLink*`) with an optional register cap
    /// (`CU_JIT_MAX_REGISTERS`), returning the ELF64 CUBIN and verbose `ptxas` info log.
    pub fn compile_ptx_for_target_with_opts(
        &self,
        ptx_source: &str,
        target: PtxTarget,
        max_registers: Option<u32>,
    ) -> Result<(Vec<u8>, String), RuntimeError> {
        // NVIDIA's in-driver `ptxas` inside `cuLink*` shares process-global diagnostic state;
        // serializing linker invocations prevents concurrent threads from racing on `info_log`.
        static CULINK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _culink_guard = CULINK_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cu_target = match target {
            PtxTarget::Sm75 => CU_TARGET_COMPUTE_75,
            PtxTarget::Sm80 => CU_TARGET_COMPUTE_80,
            PtxTarget::Sm89 => CU_TARGET_COMPUTE_89,
            PtxTarget::Sm90 => CU_TARGET_COMPUTE_90,
            PtxTarget::Sm90a => CU_TARGET_COMPUTE_90A,
            PtxTarget::Sm100a => CU_TARGET_COMPUTE_100A,
            PtxTarget::Sm120 => CU_TARGET_COMPUTE_120,
            PtxTarget::Sm120a => CU_TARGET_COMPUTE_120A,
        };
        let mut info_log = vec![0_u8; 32768];
        let mut error_log = vec![0_u8; 16384];
        let mut options = vec![
            CU_JIT_TARGET,
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_LOG_VERBOSE,
        ];
        let mut option_values: Vec<*mut c_void> = vec![
            ptr::without_provenance_mut(cu_target),
            info_log.as_mut_ptr().cast::<c_void>(),
            ptr::without_provenance_mut(info_log.len()),
            error_log.as_mut_ptr().cast::<c_void>(),
            ptr::without_provenance_mut(error_log.len()),
            ptr::without_provenance_mut(1),
        ];
        if let Some(cap) = max_registers
            && cap > 0
        {
            options.push(CU_JIT_MAX_REGISTERS);
            option_values.push(ptr::without_provenance_mut(cap as usize));
        }
        let mut link_state: CuLinkState = ptr::null_mut();
        let create_code = unsafe {
            (self.inner.api.cu_link_create)(
                options.len() as u32,
                options.as_mut_ptr(),
                option_values.as_mut_ptr(),
                &mut link_state,
            )
        };
        if create_code != CUDA_SUCCESS {
            let log = CStr::from_bytes_until_nul(&error_log).map_or_else(
                |_| "<non-utf8 JIT log>".to_owned(),
                |c| c.to_string_lossy().into_owned(),
            );
            return Err(RuntimeError::PtxJitFailed {
                code: create_code,
                log,
            });
        }

        let c_name = to_c_string("strata_module.ptx").map_err(RuntimeError::InvalidArgument)?;
        let mut ptx_bytes = ptx_source.as_bytes().to_vec();
        ptx_bytes.push(0);

        let result = (|| -> Result<(Vec<u8>, String), RuntimeError> {
            let add_code = unsafe {
                (self.inner.api.cu_link_add_data)(
                    link_state,
                    CU_JIT_INPUT_PTX,
                    ptx_bytes.as_mut_ptr().cast::<c_void>(),
                    ptx_bytes.len(),
                    c_name.as_ptr(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            };
            if add_code != CUDA_SUCCESS {
                let log = CStr::from_bytes_until_nul(&error_log).map_or_else(
                    |_| "<non-utf8 JIT log>".to_owned(),
                    |c| c.to_string_lossy().into_owned(),
                );
                return Err(RuntimeError::PtxJitFailed {
                    code: add_code,
                    log,
                });
            }

            let mut cubin_ptr: *mut c_void = ptr::null_mut();
            let mut cubin_size: usize = 0;
            let comp_code = unsafe {
                (self.inner.api.cu_link_complete)(link_state, &mut cubin_ptr, &mut cubin_size)
            };
            if comp_code != CUDA_SUCCESS || cubin_ptr.is_null() || cubin_size == 0 {
                let log = CStr::from_bytes_until_nul(&error_log).map_or_else(
                    |_| "<non-utf8 JIT log>".to_owned(),
                    |c| c.to_string_lossy().into_owned(),
                );
                return Err(RuntimeError::PtxJitFailed {
                    code: comp_code,
                    log,
                });
            }
            // SAFETY: `cuLinkComplete` guarantees `cubin_ptr` is valid for `cubin_size` bytes until `cuLinkDestroy`.
            let slice = unsafe { std::slice::from_raw_parts(cubin_ptr.cast::<u8>(), cubin_size) };
            let info = CStr::from_bytes_until_nul(&info_log)
                .map_or_else(|_| String::new(), |c| c.to_string_lossy().into_owned());
            Ok((slice.to_vec(), info))
        })();

        // SAFETY: `link_state` was created by `cuLinkCreate_v2` and is destroyed once here.
        let _ = unsafe { (self.inner.api.cu_link_destroy)(link_state) };
        result
    }

    /// Compile PTX source to a real NVIDIA SASS CUBIN for an arbitrary target (`sm_75`/`sm_80`/`sm_90`).
    pub fn compile_ptx_for_target(
        &self,
        ptx_source: &str,
        target: PtxTarget,
    ) -> Result<Vec<u8>, RuntimeError> {
        self.compile_ptx_for_target_with_log(ptx_source, target)
            .map(|(cubin, _)| cubin)
    }

    /// Launch a compiled PTX kernel and return measured GPU execution time in microseconds
    /// using hardware CUDA events (`cuEventElapsedTime`).
    pub fn launch_kernel_timed(
        &self,
        module: &LoadedModule,
        kernel_name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        kernel_params: &mut [*mut c_void],
    ) -> Result<LaunchTiming, RuntimeError> {
        let c_name = to_c_string(kernel_name).map_err(RuntimeError::InvalidArgument)?;
        let mut func: CuFunction = ptr::null_mut();
        check_cu("cuModuleGetFunction", unsafe {
            (self.inner.api.cu_module_get_function)(&mut func, module.module, c_name.as_ptr())
        })?;

        let mut start_ev: CuEvent = ptr::null_mut();
        let mut end_ev: CuEvent = ptr::null_mut();
        check_cu("cuEventCreate(start)", unsafe {
            (self.inner.api.cu_event_create)(&mut start_ev, 0)
        })?;
        if let Err(e) = check_cu("cuEventCreate(end)", unsafe {
            (self.inner.api.cu_event_create)(&mut end_ev, 0)
        }) {
            let _ = unsafe { (self.inner.api.cu_event_destroy)(start_ev) };
            return Err(e);
        }

        let res = (|| -> Result<f64, RuntimeError> {
            check_cu("cuEventRecord(start)", unsafe {
                (self.inner.api.cu_event_record)(start_ev, ptr::null_mut())
            })?;
            check_cu("cuLaunchKernel", unsafe {
                (self.inner.api.cu_launch_kernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_mem_bytes,
                    ptr::null_mut(),
                    kernel_params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            })?;
            check_cu("cuEventRecord(end)", unsafe {
                (self.inner.api.cu_event_record)(end_ev, ptr::null_mut())
            })?;
            check_cu("cuEventSynchronize", unsafe {
                (self.inner.api.cu_event_synchronize)(end_ev)
            })?;
            let mut elapsed_ms: f32 = 0.0;
            check_cu("cuEventElapsedTime", unsafe {
                (self.inner.api.cu_event_elapsed_time)(&mut elapsed_ms, start_ev, end_ev)
            })?;
            Ok(f64::from(elapsed_ms) * 1_000.0)
        })();

        let _ = unsafe { (self.inner.api.cu_event_destroy)(start_ev) };
        let _ = unsafe { (self.inner.api.cu_event_destroy)(end_ev) };

        let elapsed_us = res?;
        Ok(LaunchTiming {
            elapsed_us,
            peak_vram_bytes: self.peak_vram_bytes(),
        })
    }

    /// Resolve a kernel entry symbol to a reusable `CUfunction` handle.
    pub fn get_function(
        &self,
        module: &LoadedModule,
        kernel_name: &str,
    ) -> Result<CuFunction, RuntimeError> {
        let c_name = to_c_string(kernel_name).map_err(RuntimeError::InvalidArgument)?;
        let mut func: CuFunction = ptr::null_mut();
        check_cu("cuModuleGetFunction", unsafe {
            (self.inner.api.cu_module_get_function)(&mut func, module.module, c_name.as_ptr())
        })?;
        Ok(func)
    }

    /// Launch a compiled kernel asynchronously on the default CUDA stream (zero host sync!).
    pub fn launch_kernel_async(
        &self,
        module: &LoadedModule,
        kernel_name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        kernel_params: &mut [*mut c_void],
    ) -> Result<(), RuntimeError> {
        let func = self.get_function(module, kernel_name)?;
        check_cu("cuLaunchKernel", unsafe {
            (self.inner.api.cu_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem_bytes,
                ptr::null_mut(),
                kernel_params.as_mut_ptr(),
                ptr::null_mut(),
            )
        })
    }

    /// Opt a `CUfunction` into extended dynamic shared memory (> 48 KiB on Turing/Ampere/Hopper).
    ///
    /// # Safety
    /// `func` must be a valid `CUfunction` belonging to a still-live `LoadedModule`.
    pub unsafe fn set_func_max_dynamic_shared_bytes(
        &self,
        func: CuFunction,
        bytes: usize,
    ) -> Result<(), RuntimeError> {
        if let Some(f) = self.inner.api.cu_func_set_attribute {
            check_cu(
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                unsafe {
                    f(
                        func,
                        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        bytes as c_int,
                    )
                },
            )?;
        }
        Ok(())
    }

    /// Request maximum shared-memory carveout (`64 KiB` on Turing `sm_75`, allowing `2` `24 KiB` CTAs/SM!).
    ///
    /// # Safety
    /// `func` must be a valid `CUfunction` belonging to a still-live `LoadedModule`.
    pub unsafe fn set_func_shared_carveout_max(
        &self,
        func: CuFunction,
    ) -> Result<(), RuntimeError> {
        if let Some(f) = self.inner.api.cu_func_set_attribute {
            check_cu(
                "cuFuncSetAttribute(PREFERRED_SHARED_MEMORY_CARVEOUT)",
                unsafe {
                    f(
                        func,
                        CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                        CU_SHAREDMEM_CARVEOUT_MAX_SHARED,
                    )
                },
            )?;
        }
        Ok(())
    }

    /// Record optional kernel metadata for the next `launch_function_on_stream` when profiling is active.
    /// Zero allocation and zero overhead when `profiler_active` is false.
    pub(crate) fn tag_next_launch(&self, name: &str, flops: u64, bytes: u64) {
        if self.profiler_active.get() {
            let mut slot = self.profiler_pending.borrow_mut();
            if let Some((_, prev_flops, prev_bytes)) = slot.as_ref() {
                let f = if *prev_flops > 0 { *prev_flops } else { flops };
                let b = if *prev_bytes > 0 { *prev_bytes } else { bytes };
                *slot = Some((name.to_owned(), f, b));
            } else {
                *slot = Some((name.to_owned(), flops, bytes));
            }
        }
    }

    /// Launch a resolved `CUfunction` asynchronously onto `stream` (zero host sync,
    /// zero event creation — compatible with `cuStreamBeginCapture` CUDA Graph capture!).
    ///
    /// # Safety
    /// `func` must belong to a still-live `LoadedModule` in this session, and every pointer in
    /// `kernel_params` must match the kernel's `.param` ABI.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_function_on_stream(
        &self,
        func: CuFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: CuStream,
        kernel_params: &mut [*mut c_void],
    ) -> Result<(), RuntimeError> {
        if !self.profiler_active.get() {
            return check_cu("cuLaunchKernel", unsafe {
                (self.inner.api.cu_launch_kernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_mem_bytes,
                    stream,
                    kernel_params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            });
        }
        let start_ev = CudaEvent::new_timed(self)?;
        let end_ev = CudaEvent::new_timed(self)?;
        // SAFETY: `stream` is null or a valid `CUstream` on this session's CUDA context.
        unsafe { start_ev.record_on_raw_stream(stream)? };
        check_cu("cuLaunchKernel", unsafe {
            (self.inner.api.cu_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem_bytes,
                stream,
                kernel_params.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        // SAFETY: `stream` is null or a valid `CUstream` on this session's CUDA context.
        unsafe { end_ev.record_on_raw_stream(stream)? };
        let (name, flops, bytes) = self
            .profiler_pending
            .borrow_mut()
            .take()
            .unwrap_or_else(|| ("unknown_kernel".to_owned(), 0, 0));
        self.profiler_traces
            .borrow_mut()
            .push(profiler::RawLaunchTrace {
                name,
                grid,
                block,
                shared_mem_bytes,
                flops,
                bytes,
                start_ev,
                end_ev,
            });
        Ok(())
    }

    /// Launch a named kernel asynchronously onto `stream` (zero host sync).
    ///
    /// # Safety
    /// `stream` must be null (default stream) or a valid `CUstream` on this context, and
    /// `kernel_params` must match the kernel's `.param` ABI.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kernel_on_stream(
        &self,
        module: &LoadedModule,
        kernel_name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: CuStream,
        kernel_params: &mut [*mut c_void],
    ) -> Result<(), RuntimeError> {
        let func = self.get_function(module, kernel_name)?;
        // SAFETY: `func` was just resolved from `module` on this session.
        unsafe {
            self.launch_function_on_stream(
                func,
                grid,
                block,
                shared_mem_bytes,
                stream,
                kernel_params,
            )
        }
    }

    /// Asynchronous device-to-device copy on `stream` (CUDA-Graph capture-safe!).
    ///
    /// # Safety
    /// `stream` must be null or a live `CUstream` on this context, and `dst`/`src` must be valid
    /// device allocations of at least `bytes` bytes.
    pub unsafe fn copy_dtod_async(
        &self,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), RuntimeError> {
        if bytes == 0 {
            return Ok(());
        }
        check_cu("cuMemcpyDtoDAsync", unsafe {
            (self.inner.api.cu_memcpy_dtod_async)(dst, src, bytes, stream)
        })
    }

    /// Asynchronous host-to-device f32 upload on `stream`.
    ///
    /// # Safety
    /// `stream` must be null or a live `CUstream` on this context, and `dst` must hold `src.len()*4` bytes.
    pub unsafe fn copy_htod_f32_async(
        &self,
        dst: CuDevicePtr,
        src: &[f32],
        stream: CuStream,
    ) -> Result<(), RuntimeError> {
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        check_cu("cuMemcpyHtoDAsync", unsafe {
            (self.inner.api.cu_memcpy_htod_async)(dst, src.as_ptr().cast::<c_void>(), bytes, stream)
        })
    }

    /// Asynchronous device-to-host f32 download on `stream`.
    ///
    /// # Safety
    /// `stream` must be null or a live `CUstream` on this context, and `src` must hold `dst.len()*4` bytes.
    pub unsafe fn copy_dtoh_f32_async(
        &self,
        dst: &mut [f32],
        src: CuDevicePtr,
        stream: CuStream,
    ) -> Result<(), RuntimeError> {
        let bytes = std::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        check_cu("cuMemcpyDtoHAsync", unsafe {
            (self.inner.api.cu_memcpy_dtoh_async)(
                dst.as_mut_ptr().cast::<c_void>(),
                src,
                bytes,
                stream,
            )
        })
    }
}

/// Real NVIDIA in-driver `ptxas` compilation metadata parsed from `cuLink*` verbose info logs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PtxasCompileStats {
    pub kernels_compiled: usize,
    pub max_registers: u32,
    pub max_stack_frame_bytes: u32,
    pub max_lmem_bytes: u32,
    pub total_spill_stores: u32,
    pub total_spill_loads: u32,
}

/// Parse `cuLinkComplete` verbose `ptxas` info logs to extract register pressure and spill stats.
///
/// Handles both standalone `ptxas` (`ptxas info : Compiling entry function ... / Used N registers ...`)
/// and CUDA Driver `cuLink*` verbose format (`info : Function properties for ... / used N registers, ... N stack, ... N bytes lmem`).
#[must_use]
pub fn parse_ptxas_log(info_log: &str) -> PtxasCompileStats {
    let mut stats = PtxasCompileStats::default();
    for line in info_log.lines() {
        let trimmed = line.trim();
        let body = if let Some(rest) = trimmed.strip_prefix("ptxas info") {
            rest.trim_start_matches([' ', ':'])
        } else if let Some(rest) = trimmed.strip_prefix("info") {
            rest.trim_start_matches([' ', ':'])
        } else {
            trimmed
        };
        if body.contains("Compiling entry function") || body.contains("Function properties for") {
            stats.kernels_compiled += 1;
        }
        for needle in ["Used ", "used "] {
            if let Some(pos) = body.find(needle) {
                let after = &body[pos + needle.len()..];
                let mut toks = after.split_whitespace();
                if let (Some(num_str), Some(unit)) = (toks.next(), toks.next())
                    && unit.starts_with("register")
                    && let Ok(n) = num_str.parse::<u32>()
                {
                    stats.max_registers = stats.max_registers.max(n);
                }
            }
        }
        for needle in ["bytes stack frame", " stack"] {
            if let Some(pos) = body.find(needle) {
                let before = body[..pos].trim_end();
                if let Some(num_str) = before.split_whitespace().last()
                    && let Ok(n) = num_str.parse::<u32>()
                {
                    stats.max_stack_frame_bytes = stats.max_stack_frame_bytes.max(n);
                }
            }
        }
        if let Some(pos) = body.find("bytes lmem") {
            let before = body[..pos].trim_end();
            if let Some(num_str) = before.split_whitespace().last()
                && let Ok(n) = num_str.parse::<u32>()
            {
                stats.max_lmem_bytes = stats.max_lmem_bytes.max(n);
            }
        }
        if let Some(pos) = body.find("bytes spill stores") {
            let before = body[..pos].trim_end();
            if let Some(num_str) = before.split_whitespace().last()
                && let Ok(n) = num_str.parse::<u32>()
            {
                stats.total_spill_stores = stats.total_spill_stores.saturating_add(n);
            }
        }
        if let Some(pos) = body.find("bytes spill loads") {
            let before = body[..pos].trim_end();
            if let Some(num_str) = before.split_whitespace().last()
                && let Ok(n) = num_str.parse::<u32>()
            {
                stats.total_spill_loads = stats.total_spill_loads.saturating_add(n);
            }
        }
    }
    stats
}

/// Measured CUDA event timing and peak tracked device VRAM for a kernel launch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaunchTiming {
    pub elapsed_us: f64,
    pub peak_vram_bytes: u64,
}

/// RAII GPU VRAM allocation automatically freed on drop (unless borrowed zero-copy via `borrow_device_ptr`).
#[derive(Debug)]
pub struct DeviceBuffer {
    session: Rc<SessionInner>,
    ptr: CuDevicePtr,
    bytes: usize,
    owns_mem: bool,
}

impl DeviceBuffer {
    #[must_use]
    pub const fn as_device_ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.bytes
    }

    pub fn copy_from_host_f32(&self, src: &[f32]) -> Result<(), RuntimeError> {
        let nbytes = std::mem::size_of_val(src);
        if nbytes > self.bytes {
            return Err(RuntimeError::InvalidArgument(
                "HtoD f32 buffer overflow".to_owned(),
            ));
        }
        check_cu("cuMemcpyHtoD", unsafe {
            (self.session.api.cu_memcpy_htod)(self.ptr, src.as_ptr().cast::<c_void>(), nbytes)
        })
    }

    pub fn copy_from_host_u8(&self, src: &[u8]) -> Result<(), RuntimeError> {
        if src.len() > self.bytes {
            return Err(RuntimeError::InvalidArgument(
                "HtoD u8 buffer overflow".to_owned(),
            ));
        }
        check_cu("cuMemcpyHtoD", unsafe {
            (self.session.api.cu_memcpy_htod)(self.ptr, src.as_ptr().cast::<c_void>(), src.len())
        })
    }

    pub fn copy_from_host_u8_at_offset(
        &self,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), RuntimeError> {
        let end = byte_offset
            .checked_add(src.len())
            .ok_or_else(|| RuntimeError::InvalidArgument("HtoD offset overflow".to_owned()))?;
        if end > self.bytes {
            return Err(RuntimeError::InvalidArgument(format!(
                "HtoD u8 offset overflow: {byte_offset} + {} > {}",
                src.len(),
                self.bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        check_cu("cuMemcpyHtoD", unsafe {
            (self.session.api.cu_memcpy_htod)(
                self.ptr + byte_offset as u64,
                src.as_ptr().cast::<c_void>(),
                src.len(),
            )
        })
    }

    pub fn copy_from_host_u16(&self, src: &[u16]) -> Result<(), RuntimeError> {
        let nbytes = std::mem::size_of_val(src);
        if nbytes > self.bytes {
            return Err(RuntimeError::InvalidArgument(
                "HtoD u16 buffer overflow".to_owned(),
            ));
        }
        check_cu("cuMemcpyHtoD", unsafe {
            (self.session.api.cu_memcpy_htod)(self.ptr, src.as_ptr().cast::<c_void>(), nbytes)
        })
    }

    pub fn copy_from_host_u32(&self, src: &[u32]) -> Result<(), RuntimeError> {
        let nbytes = std::mem::size_of_val(src);
        if nbytes > self.bytes {
            return Err(RuntimeError::InvalidArgument(
                "HtoD u32 buffer overflow".to_owned(),
            ));
        }
        check_cu("cuMemcpyHtoD", unsafe {
            (self.session.api.cu_memcpy_htod)(self.ptr, src.as_ptr().cast::<c_void>(), nbytes)
        })
    }

    pub fn copy_to_host_f32(&self, len: usize) -> Result<Vec<f32>, RuntimeError> {
        let nbytes = len * std::mem::size_of::<f32>();
        if nbytes > self.bytes {
            return Err(RuntimeError::InvalidArgument(
                "DtoH f32 buffer overflow".to_owned(),
            ));
        }
        let mut out = vec![0.0_f32; len];
        check_cu("cuMemcpyDtoH", unsafe {
            (self.session.api.cu_memcpy_dtoh)(out.as_mut_ptr().cast::<c_void>(), self.ptr, nbytes)
        })?;
        Ok(out)
    }

    pub fn copy_to_host_u32(&self, len: usize) -> Result<Vec<u32>, RuntimeError> {
        let nbytes = len * std::mem::size_of::<u32>();
        if nbytes > self.bytes {
            return Err(RuntimeError::InvalidArgument(
                "DtoH u32 buffer overflow".to_owned(),
            ));
        }
        let mut out = vec![0_u32; len];
        check_cu("cuMemcpyDtoH", unsafe {
            (self.session.api.cu_memcpy_dtoh)(out.as_mut_ptr().cast::<c_void>(), self.ptr, nbytes)
        })?;
        Ok(out)
    }

    pub fn copy_from_device(&self, src: &Self, bytes: usize) -> Result<(), RuntimeError> {
        if bytes > self.bytes || bytes > src.bytes {
            return Err(RuntimeError::InvalidArgument(
                "DtoD device buffer overflow".to_owned(),
            ));
        }
        if bytes == 0 {
            return Ok(());
        }
        check_cu("cuMemcpyDtoD", unsafe {
            (self.session.api.cu_memcpy_dtod)(self.ptr, src.ptr, bytes)
        })
    }

    /// Capture-safe asynchronous device-to-device copy on `stream`.
    ///
    /// # Safety
    /// `stream` must be null or a valid `CUstream` on this CUDA context.
    pub unsafe fn copy_from_device_async(
        &self,
        src: &Self,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), RuntimeError> {
        if bytes > self.bytes || bytes > src.bytes {
            return Err(RuntimeError::InvalidArgument(
                "DtoD async device buffer overflow".to_owned(),
            ));
        }
        if bytes == 0 {
            return Ok(());
        }
        check_cu("cuMemcpyDtoDAsync", unsafe {
            (self.session.api.cu_memcpy_dtod_async)(self.ptr, src.ptr, bytes, stream)
        })
    }

    /// Asynchronously fill `count` 32-bit words with `value` via CUDA's hardware DMA memset engine.
    ///
    /// # Safety
    /// `ptr` must point to at least `count * 4` writable device bytes on `stream`.
    pub unsafe fn memset_d32_raw_async(
        &self,
        ptr: CuDevicePtr,
        value: u32,
        count: usize,
        stream: CuStream,
    ) -> Result<bool, RuntimeError> {
        if count == 0 {
            return Ok(true);
        }
        let Some(f) = self.session.api.cu_memset_d32_async else {
            return Ok(false);
        };
        check_cu("cuMemsetD32Async", unsafe { f(ptr, value, count, stream) })?;
        Ok(true)
    }

    pub fn copy_to_host_u8(&self, len: usize) -> Result<Vec<u8>, RuntimeError> {
        if len > self.bytes {
            return Err(RuntimeError::InvalidArgument(
                "DtoH u8 buffer overflow".to_owned(),
            ));
        }
        let mut out = vec![0_u8; len];
        check_cu("cuMemcpyDtoH", unsafe {
            (self.session.api.cu_memcpy_dtoh)(out.as_mut_ptr().cast::<c_void>(), self.ptr, len)
        })?;
        Ok(out)
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.owns_mem && self.ptr != 0 {
            let mut cur_ctx: CuContext = ptr::null_mut();
            let code = unsafe { (self.session.api.cu_ctx_get_current)(&mut cur_ctx) };
            if code == CUDA_SUCCESS && cur_ctx == self.session.ctx {
                let _ = unsafe { (self.session.api.cu_mem_free)(self.ptr) };
            }
            let cur = self
                .session
                .current_vram
                .get()
                .saturating_sub(self.bytes as u64);
            self.session.current_vram.set(cur);
            self.ptr = 0;
        }
    }
}

/// RAII page-locked (pinned) host memory buffer (`cuMemHostAlloc` / `cuMemFreeHost`) enabling
/// true hardware-overlapped asynchronous PCIe DMA transfers on non-blocking CUDA streams.
pub struct PinnedHostBuffer {
    session: Rc<SessionInner>,
    ptr: *mut u8,
    bytes: usize,
}

impl fmt::Debug for PinnedHostBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedHostBuffer")
            .field("ptr", &(self.ptr as usize))
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl PinnedHostBuffer {
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.bytes
    }

    #[must_use]
    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[must_use]
    pub const fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` was allocated by `cuMemHostAlloc` for `self.bytes` bytes and is valid for `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
    }

    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` was allocated by `cuMemHostAlloc` for `self.bytes` bytes and uniquely borrowed via `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }

    /// Copy `src` bytes into this pinned host staging buffer starting at byte offset 0.
    pub fn write_bytes(&mut self, src: &[u8]) -> Result<(), RuntimeError> {
        if src.len() > self.bytes {
            return Err(RuntimeError::InvalidArgument(format!(
                "pinned host write overflow: {} > {}",
                src.len(),
                self.bytes
            )));
        }
        self.as_bytes_mut()[..src.len()].copy_from_slice(src);
        Ok(())
    }

    /// Asynchronously DMA `len` bytes from this pinned host buffer to `dst_dev` on `stream`.
    ///
    /// # Safety
    /// Caller must ensure `dst_dev` has at least `len` valid bytes and must not overwrite this
    /// host buffer until a CUDA event recorded after this copy on `stream` completes.
    pub unsafe fn copy_to_device_async(
        &self,
        dst_dev: CuDevicePtr,
        len: usize,
        stream: CuStream,
    ) -> Result<(), RuntimeError> {
        if len > self.bytes {
            return Err(RuntimeError::InvalidArgument(format!(
                "pinned H2D copy length {len} exceeds buffer size {}",
                self.bytes
            )));
        }
        if len == 0 {
            return Ok(());
        }
        check_cu("cuMemcpyHtoDAsync", unsafe {
            (self.session.api.cu_memcpy_htod_async)(dst_dev, self.ptr.cast::<c_void>(), len, stream)
        })
    }

    /// Asynchronously DMA `len` bytes from `src_dev` into this pinned host buffer on `stream`.
    ///
    /// # Safety
    /// Caller must ensure `src_dev` has at least `len` valid bytes and must not read/write this
    /// host buffer until a CUDA event recorded after this copy on `stream` completes.
    pub unsafe fn copy_from_device_async(
        &mut self,
        src_dev: CuDevicePtr,
        len: usize,
        stream: CuStream,
    ) -> Result<(), RuntimeError> {
        if len > self.bytes {
            return Err(RuntimeError::InvalidArgument(format!(
                "pinned D2H copy length {len} exceeds buffer size {}",
                self.bytes
            )));
        }
        if len == 0 {
            return Ok(());
        }
        check_cu("cuMemcpyDtoHAsync", unsafe {
            (self.session.api.cu_memcpy_dtoh_async)(self.ptr.cast::<c_void>(), src_dev, len, stream)
        })
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let mut cur_ctx: CuContext = ptr::null_mut();
            let code = unsafe { (self.session.api.cu_ctx_get_current)(&mut cur_ctx) };
            if code == CUDA_SUCCESS && cur_ctx == self.session.ctx {
                let _ = unsafe { (self.session.api.cu_mem_free_host)(self.ptr.cast::<c_void>()) };
            }
            self.ptr = ptr::null_mut();
        }
    }
}

/// RAII JIT-compiled CUDA PTX module automatically unloaded on drop.
#[derive(Debug)]
pub struct LoadedModule {
    session: Rc<SessionInner>,
    module: CuModule,
}

/// Exact IEEE-754 binary32 -> binary16 (FP16) conversion with round-to-nearest-even (RNE).
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7C00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let full_mant = (mant | 0x0080_0000) as u64;
        let shift = (14 - exp16) as u32;
        let half_mant = (full_mant >> shift) as u16;
        let rem = full_mant & ((1_u64 << shift) - 1);
        let mid = 1_u64 << (shift - 1);
        let round_up = rem > mid || (rem == mid && (half_mant & 1) == 1);
        return sign | half_mant.wrapping_add(u16::from(round_up));
    }
    let mant16 = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (mant16 & 1) == 1);
    let packed = ((exp16 as u16) << 10) | mant16;
    sign | packed.wrapping_add(u16::from(round_up))
}

/// Exact IEEE-754 binary16 (FP16) -> binary32 (FP32) conversion.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let e = exp + (127 - 15);
    f32::from_bits(sign | (e << 23) | (mant << 13))
}

impl Drop for LoadedModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let mut cur_ctx: CuContext = ptr::null_mut();
            let code = unsafe { (self.session.api.cu_ctx_get_current)(&mut cur_ctx) };
            if code == CUDA_SUCCESS && cur_ctx == self.session.ctx {
                let _ = unsafe { (self.session.api.cu_module_unload)(self.module) };
            }
            self.module = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::ffi::c_void;

    use strata_codegen_cpu::{TensorData, TensorValue, run_function};
    use strata_codegen_ptx::emit_module_ptx;
    use strata_ir::lower_program;
    use strata_syntax::parse;
    use strata_types::{MemoryTier, PackedT158, TernaryStorage, check_program};

    use crate::{CudaSession, detect_cuda_devices};

    /// Serialize live GPU tests so concurrent `cargo test` threads never contend on the GPU
    /// during `cuEventElapsedTime` latency measurements.
    static GPU_BENCH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn live_gpu_jit_and_cpu_oracle_parity_when_cuda_available() {
        let _guard = GPU_BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(devices) = detect_cuda_devices() else {
            // CPU-only environment: graceful capability detection succeeded.
            return;
        };
        let Some(dev) = devices.first() else {
            return;
        };
        let Some(ptx_target) = dev.best_ptx_target() else {
            return;
        };

        let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

        // 1. Live GPU parity for tiled f32 GEMM + fused SiLU epilogue!
        let src = r#"
            fn gemm_silu(
                a_hbm: Tensor<f32, [20, 24], HBM>,
                b_hbm: Tensor<f32, [24, 18], HBM>,
            ) -> Tensor<f32, [20, 18], HBM> {
                let a = load_reg(load_sram(a_hbm));
                let b = load_reg(load_sram(b_hbm));
                let y = silu(matmul(a, b));
                return store_hbm(store_sram(y));
            }

            fn ternary_gemm(
                x_hbm: Tensor<f32, [20, 24], HBM>,
                w_hbm: Tensor<t1.58, [24, 18], HBM>,
            ) -> Tensor<f32, [20, 18], HBM> {
                let x = load_reg(load_sram(x_hbm));
                let w = unpack<f32>(load_reg(load_sram(w_hbm)));
                let y = relu(matmul(x, w));
                return store_hbm(store_sram(y));
            }
        "#;
        let ast = parse(src).expect("parse");
        let typed = check_program(&ast).expect("check");
        let module = lower_program(&typed).expect("lower");

        let ptx = emit_module_ptx(&module, ptx_target, &BTreeMap::new()).expect("emit ptx");
        let loaded = session
            .load_ptx(&ptx)
            .expect("NVIDIA driver cuModuleLoadDataEx must JIT-compile Strata PTX cleanly");

        let (m, k, n) = (20_u32, 24_u32, 18_u32);
        let a_host: Vec<f32> = (0..(m * k))
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let b_host: Vec<f32> = (0..(k * n))
            .map(|i| ((i as f32) * 0.17).cos() * 0.5)
            .collect();

        let cpu_out = run_function(
            &module,
            "gemm_silu",
            &[
                TensorValue {
                    shape: vec![m as usize, k as usize],
                    tier: MemoryTier::Hbm,
                    data: TensorData::F32(a_host.clone()),
                },
                TensorValue {
                    shape: vec![k as usize, n as usize],
                    tier: MemoryTier::Hbm,
                    data: TensorData::F32(b_host.clone()),
                },
            ],
        )
        .expect("cpu oracle")
        .to_f32_vec()
        .expect("f32");

        let d_a = session.alloc_and_upload_f32(&a_host).expect("alloc A");
        let d_b = session.alloc_and_upload_f32(&b_host).expect("alloc B");
        let d_out = session
            .alloc_bytes((m * n) as usize * std::mem::size_of::<f32>())
            .expect("alloc C");

        let mut pa = d_a.as_device_ptr();
        let mut pb = d_b.as_device_ptr();
        let mut pc = d_out.as_device_ptr();
        let mut pm = m;
        let mut pk = k;
        let mut pn = n;
        let mut params: [*mut c_void; 6] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
        ];

        let timing = session
            .launch_kernel_timed(
                &loaded,
                "gemm_silu",
                (n.div_ceil(128), m.div_ceil(128), 1),
                (16, 16, 1),
                0,
                &mut params,
            )
            .expect("launch gemm_silu on real GPU");
        assert!(timing.elapsed_us >= 0.0);
        assert!(timing.peak_vram_bytes > 0);

        let gpu_out = d_out.copy_to_host_f32((m * n) as usize).expect("dtoh");
        for (idx, (g, c)) in gpu_out.iter().zip(&cpu_out).enumerate() {
            assert!(
                (g - c).abs() <= 1e-5,
                "GPU vs CPU parity failed on gemm_silu[{idx}]: gpu={g}, cpu={c}"
            );
        }

        // 2. Live GPU parity for fused register-level t1.58 (Radix3x5) unpack + GEMM + ReLU!
        let trits: Vec<i8> = (0..(k * n))
            .map(|i| match i % 3 {
                0 => 1,
                1 => -1,
                _ => 0,
            })
            .collect();
        let packed = PackedT158::pack(&trits).expect("pack t1.58");
        let cpu_t158 = run_function(
            &module,
            "ternary_gemm",
            &[
                TensorValue {
                    shape: vec![m as usize, k as usize],
                    tier: MemoryTier::Hbm,
                    data: TensorData::F32(a_host.clone()),
                },
                TensorValue {
                    shape: vec![k as usize, n as usize],
                    tier: MemoryTier::Hbm,
                    data: TensorData::T1_58(packed.clone()),
                },
            ],
        )
        .expect("cpu t158")
        .to_f32_vec()
        .expect("f32");

        let packed_bytes = match packed.storage_bytes_slice() {
            Some(b) => b,
            None => panic!("expected Radix3x5 bytes"),
        };
        let d_w = session.alloc_and_upload_u8(packed_bytes).expect("alloc W");
        let d_out2 = session
            .alloc_bytes((m * n) as usize * std::mem::size_of::<f32>())
            .expect("alloc C2");
        let mut pw = d_w.as_device_ptr();
        let mut pc2 = d_out2.as_device_ptr();
        let mut params2: [*mut c_void; 6] = [
            (&mut pa as *mut u64).cast(),
            (&mut pw as *mut u64).cast(),
            (&mut pc2 as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        session
            .launch_kernel_timed(
                &loaded,
                "ternary_gemm",
                (n.div_ceil(64), m.div_ceil(64), 1),
                (16, 16, 1),
                0,
                &mut params2,
            )
            .expect("launch ternary_gemm on real GPU");
        let gpu_t158 = d_out2
            .copy_to_host_f32((m * n) as usize)
            .expect("dtoh t158");
        for (idx, (g, c)) in gpu_t158.iter().zip(&cpu_t158).enumerate() {
            assert!(
                (g - c).abs() <= 1e-5,
                "GPU vs CPU parity failed on ternary_gemm[{idx}]: gpu={g}, cpu={c}"
            );
        }

        // 3. Live GPU parity for warp-shuffle `reduce_sum` + zero-padding `Jagged` grouped MoE!
        let moe_src = r#"
            fn moe_fwd(
                x_hbm: Tensor<f32, [6, 8], HBM>,
                logits_hbm: Tensor<f32, [6, 4], HBM>,
                w_hbm: Tensor<f32, [4, 8, 6], HBM>,
            ) -> Tensor<f32, [6, 6], HBM> {
                let x = load_reg(load_sram(x_hbm));
                let logits = load_reg(load_sram(logits_hbm));
                let w = load_reg(load_sram(w_hbm));
                let route = route_topk(logits, 2);
                let routed = jagged_gather(x, route);
                let out = silu(grouped_matmul(routed, w));
                return store_hbm(store_sram(jagged_scatter_add(out, route)));
            }

            fn row_sum(x_hbm: Tensor<f32, [6, 40], HBM>) -> Tensor<f32, [6, 1], HBM> {
                let x = load_reg(load_sram(x_hbm));
                return store_hbm(store_sram(reduce_sum(x, 1)));
            }
        "#;
        let moe_mod =
            lower_program(&check_program(&parse(moe_src).expect("parse")).expect("check"))
                .expect("lower");
        let moe_ptx = emit_module_ptx(&moe_mod, ptx_target, &BTreeMap::new()).expect("emit moe");
        let moe_loaded = session
            .load_ptx(&moe_ptx)
            .expect("JIT moe + warp_reduce PTX");

        // Run warp-shuffle row_sum on live GPU and compare vs CPU oracle.
        let r_host: Vec<f32> = (0..(6 * 40)).map(|i| ((i as f32) * 0.11).sin()).collect();
        let cpu_sum = run_function(
            &moe_mod,
            "row_sum",
            &[TensorValue {
                shape: vec![6, 40],
                tier: MemoryTier::Hbm,
                data: TensorData::F32(r_host.clone()),
            }],
        )
        .expect("cpu row_sum")
        .to_f32_vec()
        .expect("f32");

        let d_in = session.alloc_and_upload_f32(&r_host).expect("d_in");
        let d_sum = session.alloc_bytes(6 * 4).expect("d_sum");
        let mut p_in = d_in.as_device_ptr();
        let mut p_sum = d_sum.as_device_ptr();
        let mut p_rows = 6_u32;
        let mut p_cols = 40_u32;
        let mut sum_params: [*mut c_void; 4] = [
            (&mut p_in as *mut u64).cast(),
            (&mut p_sum as *mut u64).cast(),
            (&mut p_rows as *mut u32).cast(),
            (&mut p_cols as *mut u32).cast(),
        ];
        session
            .launch_kernel_timed(
                &moe_loaded,
                "row_sum_warp_reduce_sum",
                (6, 1, 1),
                (32, 1, 1),
                0,
                &mut sum_params,
            )
            .expect("launch warp reduce");
        let gpu_sum = d_sum.copy_to_host_f32(6).expect("dtoh sum");
        for (idx, (g, c)) in gpu_sum.iter().zip(&cpu_sum).enumerate() {
            assert!(
                (g - c).abs() <= 1e-5,
                "GPU warp-shuffle reduce_sum[{idx}] diverged: gpu={g}, cpu={c}"
            );
        }

        // Run zero-padding Jagged grouped MoE kernel on live GPU with empty expert 3 (`offsets=[0,4,8,12,12]`)!
        let d_in_dim = 8_u32;
        let d_out_dim = 6_u32;
        let offsets: Vec<u32> = vec![0, 5, 8, 12, 12]; // expert 3 empty!
        let x_packed: Vec<f32> = (0..(12 * 8))
            .map(|i| ((i as f32) * 0.21).cos() * 0.5)
            .collect();
        let w_exp: Vec<f32> = (0..(4 * 8 * 6))
            .map(|i| ((i as f32) * 0.19).sin() * 0.5)
            .collect();

        let d_xp = session.alloc_and_upload_f32(&x_packed).expect("xp");
        let d_off = session.alloc_and_upload_u32(&offsets).expect("off");
        let d_we = session.alloc_and_upload_f32(&w_exp).expect("we");
        let d_yo = session.alloc_bytes(12 * 6 * 4).expect("yo");
        let mut p_xp = d_xp.as_device_ptr();
        let mut p_off = d_off.as_device_ptr();
        let mut p_we = d_we.as_device_ptr();
        let mut p_yo = d_yo.as_device_ptr();
        let mut p_di = d_in_dim;
        let mut p_do = d_out_dim;
        let mut moe_params: [*mut c_void; 6] = [
            (&mut p_xp as *mut u64).cast(),
            (&mut p_off as *mut u64).cast(),
            (&mut p_we as *mut u64).cast(),
            (&mut p_yo as *mut u64).cast(),
            (&mut p_di as *mut u32).cast(),
            (&mut p_do as *mut u32).cast(),
        ];
        session
            .launch_kernel_timed(
                &moe_loaded,
                "moe_fwd_jagged_moe",
                (d_out_dim.div_ceil(64), 1, 4),
                (16, 16, 1),
                0,
                &mut moe_params,
            )
            .expect("launch jagged moe kernel");
        session.synchronize().expect("sync");
        let gpu_moe = d_yo.copy_to_host_f32(12 * 6).expect("dtoh moe");

        // Compare against exact CPU math for each expert slice.
        for e in 0..4 {
            let st = offsets[e] as usize;
            let en = offsets[e + 1] as usize;
            for slot in st..en {
                for j in 0..6 {
                    let mut acc = 0.0_f32;
                    for p in 0..8 {
                        acc += x_packed[slot * 8 + p] * w_exp[e * 48 + p * 6 + j];
                    }
                    let expected = acc / (1.0 + (-acc).exp());
                    let got = gpu_moe[slot * 6 + j];
                    assert!(
                        (got - expected).abs() <= 1e-5,
                        "GPU Jagged MoE mismatch at expert {e} slot {slot}[{j}]: gpu={got}, expected={expected}"
                    );
                }
            }
        }
        let _ = TernaryStorage::Radix3x5(vec![]);
    }

    #[test]
    fn live_gpu_m8_hpc_gemm_and_tensor_core_speedup_and_parity() {
        let _guard = GPU_BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(devices) = detect_cuda_devices() else {
            return;
        };
        let Some(dev) = devices.first() else {
            return;
        };
        let Some(ptx_target) = dev.best_ptx_target() else {
            return;
        };
        let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

        let src = r#"
            fn dense_bf16_gemm<M, K, N>(
                a_hbm: Tensor<bf16, [M, K], HBM>,
                b_hbm: Tensor<bf16, [K, N], HBM>,
            ) -> Tensor<bf16, [M, N], HBM> {
                let a = load_reg(load_sram(a_hbm));
                let b = load_reg(load_sram(b_hbm));
                let y = silu(matmul(a, b));
                return store_hbm(store_sram(y));
            }
        "#;
        let ast = parse(src).expect("parse");
        let typed = check_program(&ast).expect("check");
        let module = lower_program(&typed).expect("lower");
        let ptx = emit_module_ptx(
            &module,
            ptx_target,
            &BTreeMap::from([
                ("M".to_owned(), 2048),
                ("K".to_owned(), 2048),
                ("N".to_owned(), 2048),
            ]),
        )
        .expect("emit M8 PTX");
        let loaded = session
            .load_ptx(&ptx)
            .expect("NVIDIA driver must JIT-compile M8 FP32 64x64 and Tensor Core mma.sync PTX");

        // 1. Exact numerical parity for BOTH FP32 64x64/4x4 and Tensor Core `_tc` on aligned + edge shapes!
        for &(m, k, n) in &[(134_u32, 68_u32, 138_u32), (256_u32, 128_u32, 256_u32)] {
            let a_f32: Vec<f32> = (0..(m * k))
                .map(|i| ((i as f32) * 0.07).sin() * 0.25)
                .collect();
            let b_f32: Vec<f32> = (0..(k * n))
                .map(|i| ((i as f32) * 0.11).cos() * 0.25)
                .collect();

            // Exact reference FP32 GEMM + SiLU
            let mut ref_f32 = vec![0.0_f32; (m * n) as usize];
            for row in 0..m as usize {
                for col in 0..n as usize {
                    let mut acc = 0.0_f64;
                    for p in 0..k as usize {
                        acc += f64::from(a_f32[row * k as usize + p])
                            * f64::from(b_f32[p * n as usize + col]);
                    }
                    let x = acc as f32;
                    ref_f32[row * n as usize + col] = x / (1.0 + (-x).exp());
                }
            }

            let d_a = session.alloc_and_upload_f32(&a_f32).expect("d_a");
            let d_b = session.alloc_and_upload_f32(&b_f32).expect("d_b");
            let d_c = session.alloc_bytes((m * n) as usize * 4).expect("d_c");
            let (mut pa, mut pb, mut pc) = (
                d_a.as_device_ptr(),
                d_b.as_device_ptr(),
                d_c.as_device_ptr(),
            );
            let (mut pm, mut pk, mut pn) = (m, k, n);
            let mut params: [*mut c_void; 6] = [
                (&mut pa as *mut u64).cast(),
                (&mut pb as *mut u64).cast(),
                (&mut pc as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pk as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
            ];
            session
                .launch_kernel_timed(
                    &loaded,
                    "dense_bf16_gemm",
                    (n.div_ceil(128), m.div_ceil(128), 1),
                    (16, 16, 1),
                    0,
                    &mut params,
                )
                .expect("launch FP32 128x128 GEMM");
            let got_f32 = d_c.copy_to_host_f32((m * n) as usize).expect("dtoh f32");
            for (idx, (&g, &e)) in got_f32.iter().zip(&ref_f32).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-5,
                    "M8 FP32 64x64 mismatch on ({m}x{k}x{n})[{idx}]: got={g}, exp={e}"
                );
            }

            // Tensor Core `_tc` parity (FP16 on sm_75, BF16 on sm_80+)
            let a_u16: Vec<u16> = if ptx_target.supports_cp_async() {
                a_f32
                    .iter()
                    .map(|&v| strata_types::Bf16::from_f32(v).to_bits())
                    .collect()
            } else {
                a_f32.iter().map(|&v| crate::f32_to_f16_bits(v)).collect()
            };
            let b_u16: Vec<u16> = if ptx_target.supports_cp_async() {
                b_f32
                    .iter()
                    .map(|&v| strata_types::Bf16::from_f32(v).to_bits())
                    .collect()
            } else {
                b_f32.iter().map(|&v| crate::f32_to_f16_bits(v)).collect()
            };
            let d_a16 = session.alloc_and_upload_u16(&a_u16).expect("d_a16");
            let d_b16 = session.alloc_and_upload_u16(&b_u16).expect("d_b16");
            let d_ctc = session.alloc_bytes((m * n) as usize * 4).expect("d_ctc");
            let (mut pa16, mut pb16, mut pctc) = (
                d_a16.as_device_ptr(),
                d_b16.as_device_ptr(),
                d_ctc.as_device_ptr(),
            );
            let mut tc_params: [*mut c_void; 6] = [
                (&mut pa16 as *mut u64).cast(),
                (&mut pb16 as *mut u64).cast(),
                (&mut pctc as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pk as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
            ];
            session
                .launch_kernel_timed(
                    &loaded,
                    "dense_bf16_gemm_tc",
                    (n.div_ceil(64), m.div_ceil(64), 1),
                    (128, 1, 1),
                    0,
                    &mut tc_params,
                )
                .expect("launch Tensor Core mma.sync GEMM");
            let got_tc = d_ctc.copy_to_host_f32((m * n) as usize).expect("dtoh tc");
            let mut max_tc_err = 0.0_f32;
            for (idx, (&g, &e)) in got_tc.iter().zip(&ref_f32).enumerate() {
                let err = (g - e).abs();
                if err > max_tc_err {
                    max_tc_err = err;
                }
                assert!(
                    err <= 1e-2,
                    "M8 Tensor Core mismatch on ({m}x{k}x{n})[{idx}]: got={g}, exp={e}, err={err}"
                );
            }
            eprintln!("M8 PARITY OK ({m}x{k}x{n}): FP32<=1e-5, TensorCore max_err={max_tc_err:.6}");
        }

        // 2. Live RTX 2070 SUPER Benchmarks across 512^3, 1024^3, and 2048^3 (warmup=5, median of 25)!
        let mut best_512_us = f64::INFINITY;
        let mut max_fp32_tflops = 0.0_f64;
        let mut max_tc_tflops = 0.0_f64;

        for &sz in &[512_u32, 1024_u32, 2048_u32] {
            let flops = 2.0 * f64::from(sz) * f64::from(sz) * f64::from(sz);
            let a_f32 = vec![0.125_f32; (sz * sz) as usize];
            let b_f32 = vec![0.125_f32; (sz * sz) as usize];
            let d_a = session.alloc_and_upload_f32(&a_f32).expect("d_a");
            let d_b = session.alloc_and_upload_f32(&b_f32).expect("d_b");
            let d_c = session.alloc_bytes((sz * sz) as usize * 4).expect("d_c");
            let (mut pa, mut pb, mut pc) = (
                d_a.as_device_ptr(),
                d_b.as_device_ptr(),
                d_c.as_device_ptr(),
            );
            let (mut pm, mut pk, mut pn) = (sz, sz, sz);
            let mut params: [*mut c_void; 6] = [
                (&mut pa as *mut u64).cast(),
                (&mut pb as *mut u64).cast(),
                (&mut pc as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pk as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
            ];
            for _ in 0..5 {
                let _ = session.launch_kernel_timed(
                    &loaded,
                    "dense_bf16_gemm",
                    (sz.div_ceil(128), sz.div_ceil(128), 1),
                    (16, 16, 1),
                    0,
                    &mut params,
                );
            }
            let mut fp32_times = Vec::with_capacity(25);
            for _ in 0..25 {
                let t = session
                    .launch_kernel_timed(
                        &loaded,
                        "dense_bf16_gemm",
                        (sz.div_ceil(128), sz.div_ceil(128), 1),
                        (16, 16, 1),
                        0,
                        &mut params,
                    )
                    .expect("fp32 bench");
                fp32_times.push(t.elapsed_us);
            }
            fp32_times.sort_by(|a, b| a.total_cmp(b));
            let fp32_us = fp32_times[fp32_times.len() / 2];
            let fp32_tflops = flops / (fp32_us * 1e-6) / 1e12;
            max_fp32_tflops = max_fp32_tflops.max(fp32_tflops);

            let half_val = if ptx_target.supports_cp_async() {
                strata_types::Bf16::from_f32(0.125).to_bits()
            } else {
                crate::f32_to_f16_bits(0.125)
            };
            let a_u16 = vec![half_val; (sz * sz) as usize];
            let b_u16 = vec![half_val; (sz * sz) as usize];
            let d_a16 = session.alloc_and_upload_u16(&a_u16).expect("d_a16");
            let d_b16 = session.alloc_and_upload_u16(&b_u16).expect("d_b16");
            let (mut pa16, mut pb16) = (d_a16.as_device_ptr(), d_b16.as_device_ptr());
            let mut tc_params: [*mut c_void; 6] = [
                (&mut pa16 as *mut u64).cast(),
                (&mut pb16 as *mut u64).cast(),
                (&mut pc as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pk as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
            ];
            for _ in 0..5 {
                let _ = session.launch_kernel_timed(
                    &loaded,
                    "dense_bf16_gemm_tc",
                    (sz.div_ceil(64), sz.div_ceil(64), 1),
                    (128, 1, 1),
                    0,
                    &mut tc_params,
                );
            }
            let mut tc_times = Vec::with_capacity(25);
            for _ in 0..25 {
                let t = session
                    .launch_kernel_timed(
                        &loaded,
                        "dense_bf16_gemm_tc",
                        (sz.div_ceil(64), sz.div_ceil(64), 1),
                        (128, 1, 1),
                        0,
                        &mut tc_params,
                    )
                    .expect("tc bench");
                tc_times.push(t.elapsed_us);
            }
            tc_times.sort_by(|a, b| a.total_cmp(b));
            let tc_us = tc_times[tc_times.len() / 2];
            let tc_tflops = flops / (tc_us * 1e-6) / 1e12;
            max_tc_tflops = max_tc_tflops.max(tc_tflops);
            if sz == 512 {
                best_512_us = fp32_us.min(tc_us);
            }
            eprintln!(
                "M8 LIVE GPU ({sz}^3): FP32 128x128={fp32_us:.2} us ({fp32_tflops:.2} TFLOP/s) | TensorCore ldmatrix+mma={tc_us:.2} us ({tc_tflops:.2} TFLOP/s)"
            );
        }

        // M8 Hard Exit Criteria: >= 5x speedup over v1.0 302.02 us baseline on 512^3, AND >5 TFLOP/s FP32 or >15 TFLOP/s Tensor Core!
        let speedup_512 = 302.02 / best_512_us;
        eprintln!(
            "M8 SUMMARY: 512^3 speedup vs v1.0 (302.02 us) = {speedup_512:.2}x | peak FP32={max_fp32_tflops:.2} TFLOP/s | peak TensorCore={max_tc_tflops:.2} TFLOP/s"
        );
        assert!(
            speedup_512 >= 5.0,
            "M8 requires >= 5x speedup over v1.0 302.02 us on 512^3, got {speedup_512:.2}x ({best_512_us:.2} us)"
        );
        assert!(
            max_fp32_tflops > 5.0 || max_tc_tflops > 15.0,
            "M8 requires >5 TFLOP/s FP32 or >15 TFLOP/s Tensor Core on 2048^3, got FP32={max_fp32_tflops:.2}, TC={max_tc_tflops:.2}"
        );
    }

    #[test]
    fn live_gpu_m9_t158_all_layouts_parity_and_beat_dense_memory_bound() {
        let _guard = GPU_BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(devices) = detect_cuda_devices() else {
            return;
        };
        let Some(dev) = devices.first() else {
            return;
        };
        let Some(ptx_target) = dev.best_ptx_target() else {
            return;
        };
        let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

        let src = r#"
            fn dense_ref<M, K, N>(
                a_hbm: Tensor<bf16, [M, K], HBM>,
                b_hbm: Tensor<bf16, [K, N], HBM>,
            ) -> Tensor<bf16, [M, N], HBM> {
                let a = load_reg(load_sram(a_hbm));
                let b = load_reg(load_sram(b_hbm));
                let y = silu(matmul(a, b));
                return store_hbm(store_sram(y));
            }

            fn ternary_f32<M, K, N>(
                x_hbm: Tensor<f32, [M, K], HBM>,
                w_hbm: Tensor<t1.58, [K, N], HBM>,
            ) -> Tensor<f32, [M, N], HBM> {
                let x = load_reg(load_sram(x_hbm));
                let w = unpack<f32>(load_reg(load_sram(w_hbm)));
                let y = silu(matmul(x, w));
                return store_hbm(store_sram(y));
            }

            fn ternary_bf16<M, K, N>(
                x_hbm: Tensor<bf16, [M, K], HBM>,
                w_hbm: Tensor<t1.58, [K, N], HBM>,
            ) -> Tensor<bf16, [M, N], HBM> {
                let x = load_reg(load_sram(x_hbm));
                let w = unpack<bf16>(load_reg(load_sram(w_hbm)));
                let y = silu(matmul(x, w));
                return store_hbm(store_sram(y));
            }
        "#;
        let ast = parse(src).expect("parse");
        let typed = check_program(&ast).expect("check");
        let module = lower_program(&typed).expect("lower");
        let ptx = emit_module_ptx(
            &module,
            ptx_target,
            &BTreeMap::from([
                ("M".to_owned(), 128),
                ("K".to_owned(), 2048),
                ("N".to_owned(), 2048),
            ]),
        )
        .expect("emit M9 PTX");
        let loaded = session
            .load_ptx(&ptx)
            .expect("NVIDIA driver must JIT-compile ALL M9 zero-div t1.58 kernels cleanly");

        // 1. Exact numerical parity for ALL 3 t1.58 codecs on aligned AND unaligned shapes!
        for &(m, k, n) in &[(19_u32, 37_u32, 43_u32), (64_u32, 128_u32, 96_u32)] {
            let a_f32: Vec<f32> = (0..(m * k))
                .map(|i| ((i as f32) * 0.09).sin() * 0.25)
                .collect();
            // Sparse ternary weights (>55% zeros) so BitcosSparse compresses < 1.58 bpw too.
            let trits: Vec<i8> = (0..(k * n))
                .map(|i| match i % 7 {
                    0 => 1,
                    3 => -1,
                    _ => 0,
                })
                .collect();

            // Exact reference FP32 GEMM + SiLU
            let mut ref_out = vec![0.0_f32; (m * n) as usize];
            for row in 0..m as usize {
                for col in 0..n as usize {
                    let mut acc = 0.0_f64;
                    for p in 0..k as usize {
                        acc += f64::from(a_f32[row * k as usize + p])
                            * f64::from(trits[p * n as usize + col]);
                    }
                    let x = acc as f32;
                    ref_out[row * n as usize + col] = x / (1.0 + (-x).exp());
                }
            }

            let d_af32 = session.alloc_and_upload_f32(&a_f32).expect("d_af32");
            let a_u16: Vec<u16> = if ptx_target.supports_cp_async() {
                a_f32
                    .iter()
                    .map(|&v| strata_types::Bf16::from_f32(v).to_bits())
                    .collect()
            } else {
                a_f32.iter().map(|&v| crate::f32_to_f16_bits(v)).collect()
            };
            let d_a16 = session.alloc_and_upload_u16(&a_u16).expect("d_a16");
            let d_c = session.alloc_bytes((m * n) as usize * 4).expect("d_c");

            let (mut pm, mut pk, mut pn) = (m, k, n);
            let mut pc = d_c.as_device_ptr();

            // 1a. Radix3x5 FP32 LUT parity (<= 1e-5)
            let p_r3 = PackedT158::pack_with_layout(&trits, strata_types::TernaryLayout::Radix3x5)
                .expect("pack radix3x5");
            let d_wr3 = session
                .alloc_and_upload_u8(p_r3.storage_bytes_slice().expect("r3 bytes"))
                .expect("d_wr3");
            let mut pa_f = d_af32.as_device_ptr();
            let mut pw_r3 = d_wr3.as_device_ptr();
            let mut params_r3f: [*mut c_void; 6] = [
                (&mut pa_f as *mut u64).cast(),
                (&mut pw_r3 as *mut u64).cast(),
                (&mut pc as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pk as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
            ];
            session
                .launch_kernel_timed(
                    &loaded,
                    "ternary_f32",
                    (n.div_ceil(64), m.div_ceil(64), 1),
                    (16, 16, 1),
                    0,
                    &mut params_r3f,
                )
                .expect("launch Radix3x5 FP32 LUT");
            let got_r3f = d_c.copy_to_host_f32((m * n) as usize).expect("dtoh r3f");
            for (idx, (&g, &e)) in got_r3f.iter().zip(&ref_out).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-5,
                    "M9 Radix3x5 FP32 mismatch ({m}x{k}x{n})[{idx}]: got={g}, exp={e}"
                );
            }

            // 1b. Radix3x5 TensorCore LUT parity (<= 1e-2)
            let mut pa_h = d_a16.as_device_ptr();
            let mut params_r3tc: [*mut c_void; 6] = [
                (&mut pa_h as *mut u64).cast(),
                (&mut pw_r3 as *mut u64).cast(),
                (&mut pc as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pk as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
            ];
            session
                .launch_kernel_timed(
                    &loaded,
                    "ternary_bf16",
                    (n.div_ceil(32), m.div_ceil(16), 1),
                    (64, 1, 1),
                    0,
                    &mut params_r3tc,
                )
                .expect("launch Radix3x5 TensorCore LUT");
            let got_r3tc = d_c.copy_to_host_f32((m * n) as usize).expect("dtoh r3tc");
            let mut max_r3tc_err = 0.0_f32;
            for (idx, (&g, &e)) in got_r3tc.iter().zip(&ref_out).enumerate() {
                let err = (g - e).abs();
                max_r3tc_err = max_r3tc_err.max(err);
                assert!(
                    err <= 1e-2,
                    "M9 Radix3x5 TensorCore mismatch ({m}x{k}x{n})[{idx}]: got={g}, exp={e}"
                );
            }

            // 1c. TwoBitFast Branchless Bit-Parallel TensorCore parity (<= 1e-2)
            let p_tb =
                PackedT158::pack_with_layout(&trits, strata_types::TernaryLayout::TwoBitFast)
                    .expect("pack twobit");
            let d_wtb = session
                .alloc_and_upload_u8(p_tb.storage_bytes_slice().expect("tb bytes"))
                .expect("d_wtb");
            let mut pw_tb = d_wtb.as_device_ptr();
            let mut params_tb: [*mut c_void; 6] = [
                (&mut pa_h as *mut u64).cast(),
                (&mut pw_tb as *mut u64).cast(),
                (&mut pc as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pk as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
            ];
            session
                .launch_kernel_timed(
                    &loaded,
                    "ternary_bf16_twobit",
                    (n.div_ceil(64), m.div_ceil(32), 1),
                    (128, 1, 1),
                    0,
                    &mut params_tb,
                )
                .expect("launch TwoBitFast TensorCore");
            let got_tb = d_c.copy_to_host_f32((m * n) as usize).expect("dtoh tb");
            let mut max_tb_err = 0.0_f32;
            for (idx, (&g, &e)) in got_tb.iter().zip(&ref_out).enumerate() {
                let err = (g - e).abs();
                max_tb_err = max_tb_err.max(err);
                assert!(
                    err <= 1e-2,
                    "M9 TwoBitFast mismatch ({m}x{k}x{n})[{idx}]: got={g}, exp={e}"
                );
            }

            // 1d. BitcosSparse Warp-Cooperative hardware popc.b32 parity (<= 1e-5)
            let p_bc =
                PackedT158::pack_with_layout(&trits, strata_types::TernaryLayout::BitcosSparse)
                    .expect("pack bitcos");
            let (_nnz, bm_bytes, sign_bytes) = p_bc.bitcos_parts().expect("bitcos parts");
            let mut bm_words = vec![0_u32; bm_bytes.len().div_ceil(4)];
            for (i, &b) in bm_bytes.iter().enumerate() {
                bm_words[i / 4] |= u32::from(b) << ((i % 4) * 8);
            }
            let mut sign_words = vec![0_u32; sign_bytes.len().div_ceil(4).max(1)];
            for (i, &b) in sign_bytes.iter().enumerate() {
                sign_words[i / 4] |= u32::from(b) << ((i % 4) * 8);
            }
            let mut prefix_words = Vec::with_capacity(bm_words.len());
            let mut acc_nnz = 0_u32;
            for &w in &bm_words {
                prefix_words.push(acc_nnz);
                acc_nnz += w.count_ones();
            }
            let d_bm = session.alloc_and_upload_u32(&bm_words).expect("d_bm");
            let d_sg = session.alloc_and_upload_u32(&sign_words).expect("d_sg");
            let d_pr = session.alloc_and_upload_u32(&prefix_words).expect("d_pr");
            let (mut p_bm, mut p_sg, mut p_pr) = (
                d_bm.as_device_ptr(),
                d_sg.as_device_ptr(),
                d_pr.as_device_ptr(),
            );
            let mut params_bc: [*mut c_void; 8] = [
                (&mut pa_f as *mut u64).cast(),
                (&mut p_bm as *mut u64).cast(),
                (&mut p_sg as *mut u64).cast(),
                (&mut p_pr as *mut u64).cast(),
                (&mut pc as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pk as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
            ];
            session
                .launch_kernel_timed(
                    &loaded,
                    "ternary_f32_bitcos",
                    (n.div_ceil(32), m.div_ceil(16), 1),
                    (32, 4, 1),
                    0,
                    &mut params_bc,
                )
                .expect("launch BitcosSparse");
            let got_bc = d_c.copy_to_host_f32((m * n) as usize).expect("dtoh bc");
            for (idx, (&g, &e)) in got_bc.iter().zip(&ref_out).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-5,
                    "M9 BitcosSparse mismatch ({m}x{k}x{n})[{idx}]: got={g}, exp={e}"
                );
            }
            eprintln!(
                "M9 PARITY OK ({m}x{k}x{n}): Radix3x5_F32<=1e-5, BitcosSparse<=1e-5, Radix3x5_TC={max_r3tc_err:.6}, TwoBitFast_TC={max_tb_err:.6}"
            );
        }

        // 2. Live RTX 2070 SUPER Benchmarks across memory-bound M=1,8,32,128 (K=2048,N=2048) + 512^3 + 2048^3!
        let bench_shapes: &[(u32, u32, u32)] = &[
            (1, 2048, 2048),
            (8, 2048, 2048),
            (32, 2048, 2048),
            (128, 2048, 2048),
            (512, 512, 512),
            (2048, 2048, 2048),
        ];
        let half_val = if ptx_target.supports_cp_async() {
            strata_types::Bf16::from_f32(0.125).to_bits()
        } else {
            crate::f32_to_f16_bits(0.125)
        };
        let mut t158_512_us = f64::INFINITY;
        let mut beat_dense_mem_bound_count = 0_u32;

        for &(m, k, n) in bench_shapes {
            let a_f32 = vec![0.125_f32; (m * k) as usize];
            let b_f32 = vec![0.125_f32; (k * n) as usize];
            let a_u16 = vec![half_val; (m * k) as usize];
            let b_u16 = vec![half_val; (k * n) as usize];
            let trits: Vec<i8> = (0..(k * n)).map(|i| ((i % 3) as i8) - 1).collect();
            let p_tb =
                PackedT158::pack_with_layout(&trits, strata_types::TernaryLayout::TwoBitFast)
                    .expect("pack tb");
            let p_r3 = PackedT158::pack_with_layout(&trits, strata_types::TernaryLayout::Radix3x5)
                .expect("pack r3");

            let d_af32 = session.alloc_and_upload_f32(&a_f32).expect("d_af32");
            let d_bf32 = session.alloc_and_upload_f32(&b_f32).expect("d_bf32");
            let d_a16 = session.alloc_and_upload_u16(&a_u16).expect("d_a16");
            let d_b16 = session.alloc_and_upload_u16(&b_u16).expect("d_b16");
            let d_wtb = session
                .alloc_and_upload_u8(p_tb.storage_bytes_slice().expect("tb"))
                .expect("d_wtb");
            let d_wr3 = session
                .alloc_and_upload_u8(p_r3.storage_bytes_slice().expect("r3"))
                .expect("d_wr3");
            let d_c = session.alloc_bytes((m * n) as usize * 4).expect("d_c");

            let (mut pm, mut pk, mut pn) = (m, k, n);
            let mut pc = d_c.as_device_ptr();

            let mut time_kernel = |sym: &str,
                                   grid: (u32, u32, u32),
                                   block: (u32, u32, u32),
                                   mut pa: u64,
                                   mut pb: u64|
             -> f64 {
                let mut ps: [*mut c_void; 6] = [
                    (&mut pa as *mut u64).cast(),
                    (&mut pb as *mut u64).cast(),
                    (&mut pc as *mut u64).cast(),
                    (&mut pm as *mut u32).cast(),
                    (&mut pk as *mut u32).cast(),
                    (&mut pn as *mut u32).cast(),
                ];
                for _ in 0..5 {
                    let _ = session.launch_kernel_timed(&loaded, sym, grid, block, 0, &mut ps);
                }
                let mut times = Vec::with_capacity(25);
                for _ in 0..25 {
                    let t = session
                        .launch_kernel_timed(&loaded, sym, grid, block, 0, &mut ps)
                        .expect("launch bench");
                    times.push(t.elapsed_us);
                }
                times.sort_by(|a, b| a.total_cmp(b));
                times[times.len() / 2]
            };

            let dense_f32_us = time_kernel(
                "dense_ref",
                (n.div_ceil(128), m.div_ceil(128), 1),
                (16, 16, 1),
                d_af32.as_device_ptr(),
                d_bf32.as_device_ptr(),
            );
            let dense_tc_us = time_kernel(
                "dense_ref_tc",
                (n.div_ceil(64), m.div_ceil(64), 1),
                (128, 1, 1),
                d_a16.as_device_ptr(),
                d_b16.as_device_ptr(),
            );
            let twobit_us = time_kernel(
                "ternary_bf16_twobit",
                (n.div_ceil(64), m.div_ceil(32), 1),
                (128, 1, 1),
                d_a16.as_device_ptr(),
                d_wtb.as_device_ptr(),
            );
            let radix3_tc_us = time_kernel(
                "ternary_bf16",
                (n.div_ceil(32), m.div_ceil(16), 1),
                (64, 1, 1),
                d_a16.as_device_ptr(),
                d_wr3.as_device_ptr(),
            );
            let radix3_f32_us = time_kernel(
                "ternary_f32",
                (n.div_ceil(64), m.div_ceil(64), 1),
                (16, 16, 1),
                d_af32.as_device_ptr(),
                d_wr3.as_device_ptr(),
            );

            let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
            let tb_tflops = flops / (twobit_us * 1e-6) / 1e12;
            let vs_tc = dense_tc_us / twobit_us;
            let vs_f32 = dense_f32_us / twobit_us;
            eprintln!(
                "M9 LIVE GPU ({m}x{k}x{n}): TwoBitFast={twobit_us:.2} us ({tb_tflops:.2} TFLOP/s) | Radix3_TC={radix3_tc_us:.2} us | Radix3_F32={radix3_f32_us:.2} us | DenseTC={dense_tc_us:.2} us ({vs_tc:.2}x) | DenseF32={dense_f32_us:.2} us ({vs_f32:.2}x)"
            );
            if m == 512 && k == 512 && n == 512 {
                t158_512_us = twobit_us;
            }
            if m <= 32 && twobit_us < dense_tc_us && twobit_us < dense_f32_us {
                beat_dense_mem_bound_count += 1;
            }
        }

        let speedup_vs_v1 = 954.40 / t158_512_us;
        eprintln!(
            "M9 SUMMARY: 512^3 TwoBitFast={t158_512_us:.2} us ({speedup_vs_v1:.2}x faster than v1.0 954.40 us!) | beat dense TC+F32 in {beat_dense_mem_bound_count}/3 memory-bound shapes"
        );
        assert!(
            speedup_vs_v1 >= 10.0,
            "M9 requires >= 10x speedup over v1.0 954.40 us on 512^3, got {speedup_vs_v1:.2}x ({t158_512_us:.2} us)"
        );
        assert!(
            beat_dense_mem_bound_count >= 2,
            "M9 requires t1.58 TwoBitFast to beat BOTH dense FP32 AND dense Tensor Core in memory-bound regimes (M<=32), beat {beat_dense_mem_bound_count}/3"
        );
    }

    #[test]
    fn real_nvidia_ptxas_compiles_all_sm75_sm80_sm90_ptx_to_cubin() {
        let Ok(devices) = detect_cuda_devices() else {
            return;
        };
        let Some(dev) = devices.first() else {
            return;
        };
        let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

        let full_src = r#"
            fn dense_bf16<M, K, N>(
                a_hbm: Tensor<bf16, [M, K], HBM>,
                b_hbm: Tensor<bf16, [K, N], HBM>,
            ) -> Tensor<bf16, [M, N], HBM> {
                let a = load_reg(load_sram(a_hbm));
                let b = load_reg(load_sram(b_hbm));
                let y = silu(matmul(a, b));
                return store_hbm(store_sram(y));
            }

            fn ternary_f32<M, K, N>(
                x_hbm: Tensor<f32, [M, K], HBM>,
                w_hbm: Tensor<t1.58, [K, N], HBM>,
            ) -> Tensor<f32, [M, N], HBM> {
                let x = load_reg(load_sram(x_hbm));
                let w = unpack<f32>(load_reg(load_sram(w_hbm)));
                let y = relu(matmul(x, w));
                return store_hbm(store_sram(y));
            }

            fn ternary_bf16<M, K, N>(
                x_hbm: Tensor<bf16, [M, K], HBM>,
                w_hbm: Tensor<t1.58, [K, N], HBM>,
            ) -> Tensor<bf16, [M, N], HBM> {
                let x = load_reg(load_sram(x_hbm));
                let w = unpack<bf16>(load_reg(load_sram(w_hbm)));
                let y = silu(matmul(x, w));
                return store_hbm(store_sram(y));
            }

            fn moe_fwd(
                x_hbm: Tensor<f32, [16, 16], HBM>,
                logits_hbm: Tensor<f32, [16, 4], HBM>,
                w_hbm: Tensor<f32, [4, 16, 16], HBM>,
            ) -> Tensor<f32, [16, 16], HBM> {
                let x = load_reg(load_sram(x_hbm));
                let logits = load_reg(load_sram(logits_hbm));
                let w = load_reg(load_sram(w_hbm));
                let route = route_topk(logits, 2);
                let routed = jagged_gather(x, route);
                let out = silu(grouped_matmul(routed, w));
                return store_hbm(store_sram(jagged_scatter_add(out, route)));
            }

            fn row_sum(x_hbm: Tensor<f32, [8, 64], HBM>) -> Tensor<f32, [8, 1], HBM> {
                let x = load_reg(load_sram(x_hbm));
                return store_hbm(store_sram(reduce_sum(x, 1)));
            }

            @step(vram_cap: 134217728)
            fn persistent_step(
                w_hbm: Tensor<f32, [8, 8], HBM>,
                x_hbm: Tensor<f32, [8, 8], HBM>,
            ) -> Tensor<f32, [8, 8], HBM> {
                let w = load_reg(load_sram(w_hbm));
                let x = load_reg(load_sram(x_hbm));
                return store_hbm(store_sram(silu(matmul(x, w))));
            }
        "#;
        let module =
            lower_program(&check_program(&parse(full_src).expect("parse")).expect("check"))
                .expect("lower");
        let dims = BTreeMap::from([
            ("M".to_owned(), 2048),
            ("K".to_owned(), 2048),
            ("N".to_owned(), 2048),
        ]);

        for (target, expected_sm) in [
            (strata_codegen_ptx::PtxTarget::Sm75, 75_u32),
            (strata_codegen_ptx::PtxTarget::Sm80, 80_u32),
            (strata_codegen_ptx::PtxTarget::Sm90, 90_u32),
        ] {
            let ptx = emit_module_ptx(&module, target, &dims).expect("emit module PTX");
            let (cubin, info_log) = session
                .compile_ptx_for_target_with_log(&ptx, target)
                .unwrap_or_else(|e| {
                    panic!(
                        "REAL NVIDIA ptxas (cuLinkAddData) REJECTED module PTX on {}: {e}",
                        target.sm_str()
                    )
                });
            // Verify genuine ELF64 CUBIN header (\x7fELF) and exact target architecture in e_flags!
            // Modern CUDA ELF ABI encodes SM architecture in `(e_flags >> 8) & 0xFF` (0x4B=75, 0x50=80, 0x5A=90)
            // or legacy `e_flags & 0xFF`.
            assert_eq!(&cubin[0..4], b"\x7fELF", "CUBIN must be valid ELF binary");
            let e_flags = u32::from_le_bytes([cubin[48], cubin[49], cubin[50], cubin[51]]);
            let elf_sm = if (e_flags & 0xFF) == expected_sm {
                e_flags & 0xFF
            } else {
                (e_flags >> 8) & 0xFF
            };
            assert_eq!(
                elf_sm, expected_sm,
                "ELF CUBIN e_flags must encode sm_{expected_sm}, got {e_flags:#x}"
            );

            let rt_ptx =
                strata_codegen_ptx::emit_runtime_ops_ptx(target).expect("emit runtime ops PTX");
            let (rt_cubin, _rt_log) = session
                .compile_ptx_for_target_with_log(&rt_ptx, target)
                .unwrap_or_else(|e| {
                    panic!(
                        "REAL NVIDIA ptxas (cuLinkAddData) REJECTED runtime ops PTX on {}: {e}",
                        target.sm_str()
                    )
                });
            assert_eq!(&rt_cubin[0..4], b"\x7fELF");
            let rt_flags =
                u32::from_le_bytes([rt_cubin[48], rt_cubin[49], rt_cubin[50], rt_cubin[51]]);
            let rt_sm = if (rt_flags & 0xFF) == expected_sm {
                rt_flags & 0xFF
            } else {
                (rt_flags >> 8) & 0xFF
            };
            assert_eq!(rt_sm, expected_sm);
            eprintln!(
                "M13 REAL NVIDIA ptxas ELF CUBIN VERIFIED (sm_{expected_sm}, e_flags={e_flags:#x}): module={} B, runtime_ops={} B\n{}",
                cubin.len(),
                rt_cubin.len(),
                info_log.trim()
            );
        }

        // Negative proof: real NVIDIA ptxas MUST reject illegal bf16 mma on sm_75 and bad syntax on sm_80!
        let illegal_bf16_on_sm75 = ".version 7.5\n.target sm_75\n.address_size 64\n.visible .entry bad() {\n  .reg .b32 %r<8>;\n  .reg .f32 %f<4>;\n  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0,%f1,%f2,%f3}, {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%f0,%f1,%f2,%f3};\n  ret;\n}\n";
        let neg_err = session
            .compile_ptx_for_target(illegal_bf16_on_sm75, strata_codegen_ptx::PtxTarget::Sm75)
            .expect_err("real NVIDIA ptxas MUST reject bf16 mma on sm_75");
        eprintln!("M13 NEGATIVE ptxas PROOF (expected rejection): {neg_err}");
    }

    #[test]
    fn live_gpu_m14_crown_jewel_jagged_t158_mma_and_flash_attn2() {
        let _guard = GPU_BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(devices) = detect_cuda_devices() else {
            return;
        };
        let Some(dev) = devices.first() else {
            return;
        };
        let Some(ptx_target) = dev.best_ptx_target() else {
            return;
        };
        let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

        // 1. Prove BOTH Crown Jewel (`strata_rt_jagged_t158_tc`) AND FlashAttention-2 (`fwd`/`bwd`)
        //    compile cleanly under REAL NVIDIA ptxas with 0 spills across sm_75, sm_80, AND sm_90!
        for target in [
            strata_codegen_ptx::PtxTarget::Sm75,
            strata_codegen_ptx::PtxTarget::Sm80,
            strata_codegen_ptx::PtxTarget::Sm90,
        ] {
            let rt_ptx = strata_codegen_ptx::emit_runtime_ops_ptx(target).expect("rt PTX");
            let (cubin, info_log) = session
                .compile_ptx_for_target_with_log(&rt_ptx, target)
                .unwrap_or_else(|e| {
                    panic!(
                        "M14 REAL NVIDIA ptxas REJECTED runtime PTX on {}: {e}",
                        target.sm_str()
                    )
                });
            assert_eq!(&cubin[0..4], b"\x7fELF");
            assert!(
                !info_log.contains("bytes spill stores")
                    || info_log.contains("0 bytes spill stores"),
                "M14 ptxas detected register spills on {}:\n{info_log}",
                target.sm_str()
            );
            // Verify zero `div.` or `rem.` inside `strata_rt_jagged_t158_tc`!
            let jt_start = rt_ptx
                .find(".visible .entry strata_rt_jagged_t158_tc(")
                .expect("jagged_t158_tc entry");
            let jt_body = &rt_ptx[jt_start..];
            let jt_end = jt_body.find("\n}\n").expect("jagged_t158_tc end");
            for line in jt_body[..jt_end].lines() {
                let code = line.split("//").next().unwrap_or("").trim();
                assert!(
                    !code.starts_with("div.") && !code.starts_with("rem."),
                    "M14 Crown Jewel must have ZERO div/rem, found `{code}` on {}",
                    target.sm_str()
                );
            }
        }

        let klib = crate::gpu_ops::GpuKernelLib::load(&session).expect("load runtime GPU kernels");

        // 2. Crown Jewel Jagged+t1.58+MMA Numerical Parity (skewed CSR + empty expert + unaligned dims!)
        for (counts, d_in, d_out) in [
            (vec![19_u32, 7, 11, 0], 37_u32, 43_u32),
            (vec![64_u32, 32, 16, 0, 12, 4, 0, 0], 64_u32, 128_u32),
        ] {
            let num_experts = counts.len() as u32;
            let mut offsets = vec![0_u32; counts.len() + 1];
            let mut max_toks = 0_u32;
            for (e, &c) in counts.iter().enumerate() {
                offsets[e + 1] = offsets[e] + c;
                max_toks = max_toks.max(c);
            }
            let total_routed = *offsets.last().expect("offsets") as usize;
            let x_f32: Vec<f32> = (0..total_routed * d_in as usize)
                .map(|i| (((i * 29 + 11) % 19) as f32 - 9.0) * 0.125)
                .collect();
            let x_u16: Vec<u16> = if ptx_target.supports_cp_async() {
                x_f32
                    .iter()
                    .map(|&v| strata_types::Bf16::from_f32(v).to_bits())
                    .collect()
            } else {
                x_f32.iter().map(|&v| crate::f32_to_f16_bits(v)).collect()
            };

            let mut w_trits_per_exp = Vec::with_capacity(counts.len());
            let mut w_twobit_all = Vec::new();
            for e in 0..counts.len() {
                let trits: Vec<i8> = (0..(d_in * d_out) as usize)
                    .map(|i| match (i * 13 + e * 7 + 3) % 3 {
                        0 => -1,
                        1 => 0,
                        _ => 1,
                    })
                    .collect();
                let packed =
                    PackedT158::pack_with_layout(&trits, strata_types::TernaryLayout::TwoBitFast)
                        .expect("pack twobit");
                w_twobit_all.extend_from_slice(packed.storage_bytes_slice().expect("bytes"));
                w_trits_per_exp.push(trits);
            }

            // Golden CPU reference
            let mut ref_out = vec![0.0_f32; total_routed * d_out as usize];
            for e in 0..counts.len() {
                let s0 = offsets[e] as usize;
                let s1 = offsets[e + 1] as usize;
                for row in s0..s1 {
                    for n in 0..d_out as usize {
                        let mut acc = 0.0_f32;
                        for kk in 0..d_in as usize {
                            acc += x_f32[row * d_in as usize + kk]
                                * f32::from(w_trits_per_exp[e][kk * d_out as usize + n]);
                        }
                        ref_out[row * d_out as usize + n] = acc;
                    }
                }
            }

            let d_x = session.alloc_and_upload_u16(&x_u16).expect("d_x");
            let d_off = session.alloc_and_upload_u32(&offsets).expect("d_off");
            let d_w = session.alloc_and_upload_u8(&w_twobit_all).expect("d_w");
            let d_out_buf = session
                .alloc_bytes(total_routed * d_out as usize * 4)
                .expect("d_out");
            let _ = klib
                .jagged_t158_tc(
                    &d_x,
                    &d_off,
                    &d_w,
                    &d_out_buf,
                    d_in,
                    d_out,
                    max_toks,
                    num_experts,
                )
                .expect("launch jagged_t158_tc");
            let got = d_out_buf
                .copy_to_host_f32(total_routed * d_out as usize)
                .expect("dtoh");
            let mut max_err = 0.0_f32;
            for (idx, (&g, &r)) in got.iter().zip(&ref_out).enumerate() {
                let err = (g - r).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err <= 1e-2,
                    "M14 Crown Jewel mismatch ({d_in}x{d_out})[{idx}]: got={g}, ref={r}, err={err}"
                );
            }
            eprintln!(
                "M14 CROWN JEWEL PARITY OK (E={num_experts}, D={d_in}, H={d_out}, routed={total_routed}): max_err={max_err:.6}"
            );
        }

        // 3. Crown Jewel LIVE RTX 2070 SUPER Benchmark on Suite C (T=1024, D=1024, H=2048, E=16 Zipf + empty expert 15)!
        let (t_tok, d_in, d_out, num_exp) = (1024_u32, 1024_u32, 2048_u32, 16_u32);
        let zipf_counts: [u32; 16] = [
            512, 320, 224, 192, 160, 128, 128, 96, 64, 64, 64, 32, 32, 16, 16, 0,
        ];
        let mut offsets = vec![0_u32; 17];
        let mut max_e_toks = 0_u32;
        for (e, &c) in zipf_counts.iter().enumerate() {
            offsets[e + 1] = offsets[e] + c;
            max_e_toks = max_e_toks.max(c);
        }
        let total_routed = offsets[16] as usize; // 2048 = 2 * 1024 (top-2)
        let half_val = if ptx_target.supports_cp_async() {
            strata_types::Bf16::from_f32(0.125).to_bits()
        } else {
            crate::f32_to_f16_bits(0.125)
        };
        let d_x = session
            .alloc_and_upload_u16(&vec![half_val; total_routed * d_in as usize])
            .expect("d_x bench");
        let d_off = session.alloc_and_upload_u32(&offsets).expect("d_off bench");
        // Packed TwoBitFast weights: 16 * 1024 * 2048 / 4 = 8 MiB (vs 128 MiB FP32 = 16x smaller!)
        let w_bytes_len = (num_exp as usize) * ((d_in as usize) * (d_out as usize) / 4);
        let d_w = session
            .alloc_and_upload_u8(&vec![0x55_u8; w_bytes_len])
            .expect("d_w bench");
        let d_out_buf = session
            .alloc_bytes(total_routed * d_out as usize * 4)
            .expect("d_out bench");
        for _ in 0..5 {
            let _ = klib
                .jagged_t158_tc(
                    &d_x, &d_off, &d_w, &d_out_buf, d_in, d_out, max_e_toks, num_exp,
                )
                .expect("warmup");
        }
        let mut jt_us = Vec::with_capacity(25);
        for _ in 0..25 {
            jt_us.push(
                klib.jagged_t158_tc(
                    &d_x, &d_off, &d_w, &d_out_buf, d_in, d_out, max_e_toks, num_exp,
                )
                .expect("bench"),
            );
        }
        jt_us.sort_by(|a, b| a.total_cmp(b));
        let med_us = jt_us[jt_us.len() / 2];
        let med_ms = med_us / 1000.0;
        let flops = 2.0 * (total_routed as f64) * f64::from(d_in) * f64::from(d_out);
        let tflops = flops / (med_us * 1e-6) / 1e12;
        let speedup_vs_m11 = 2138.0 / med_us;
        let speedup_vs_v1 = 9157.0 / med_us;
        eprintln!(
            "M14 LIVE GPU CROWN JEWEL (T={t_tok} top-2, D={d_in}, H={d_out}, E={num_exp}, 8 MiB w_t158): {med_ms:.3} ms ({tflops:.2} TFLOP/s) | {speedup_vs_m11:.2}x vs M11 FP32 MoE (2.138 ms) | {speedup_vs_v1:.2}x vs v1.0 (9.157 ms)"
        );
        assert!(
            med_ms < 1.0,
            "M14 Crown Jewel must crush 2.138 ms down to sub-millisecond (< 1.0 ms), got {med_ms:.3} ms"
        );

        // 4. SRAM-Tiled FlashAttention-2 Forward & Single-Pass LSE-Recomputed Backward Parity!
        for (bsz, seq, heads, hdim) in [(2_usize, 40_usize, 4_usize, 32_usize), (2, 64, 4, 64)] {
            let n = bsz * seq * heads * hdim;
            let d_model = heads * hdim;
            let scale = 1.0 / (hdim as f32).sqrt();
            let q: Vec<f32> = (0..n)
                .map(|i| (((i * 17 + 5) % 23) as f32 - 11.0) * 0.08)
                .collect();
            let k: Vec<f32> = (0..n)
                .map(|i| (((i * 31 + 3) % 19) as f32 - 9.0) * 0.08)
                .collect();
            let v: Vec<f32> = (0..n)
                .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.08)
                .collect();
            let dout: Vec<f32> = (0..n)
                .map(|i| (((i * 19 + 1) % 17) as f32 - 8.0) * 0.1)
                .collect();

            // Independent exact CPU reference (f64 accumulation)
            let mut ref_out = vec![0.0_f32; n];
            let mut ref_dq = vec![0.0_f32; n];
            let mut ref_dk = vec![0.0_f32; n];
            let mut ref_dv = vec![0.0_f32; n];
            for b in 0..bsz {
                for h in 0..heads {
                    for i in 0..seq {
                        let q_off = (b * seq + i) * d_model + h * hdim;
                        let mut scores = vec![0.0_f64; i + 1];
                        let mut max_s = f64::NEG_INFINITY;
                        for (j, s_slot) in scores.iter_mut().enumerate() {
                            let k_off = (b * seq + j) * d_model + h * hdim;
                            let mut dot = 0.0_f64;
                            for dd in 0..hdim {
                                dot += f64::from(q[q_off + dd]) * f64::from(k[k_off + dd]);
                            }
                            let s = dot * f64::from(scale);
                            *s_slot = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut probs = vec![0.0_f64; i + 1];
                        let mut sum_p = 0.0_f64;
                        for (j, &s) in scores.iter().enumerate() {
                            let e = (s - max_s).exp();
                            probs[j] = e;
                            sum_p += e;
                        }
                        for p in &mut probs {
                            *p /= sum_p;
                        }
                        for dd in 0..hdim {
                            let mut acc = 0.0_f64;
                            for (j, &p) in probs.iter().enumerate() {
                                let v_off = (b * seq + j) * d_model + h * hdim;
                                acc += p * f64::from(v[v_off + dd]);
                            }
                            ref_out[q_off + dd] = acc as f32;
                        }
                        let mut d_i = 0.0_f64;
                        for dd in 0..hdim {
                            d_i += f64::from(dout[q_off + dd]) * f64::from(ref_out[q_off + dd]);
                        }
                        for (j, &p) in probs.iter().enumerate() {
                            let kv_off = (b * seq + j) * d_model + h * hdim;
                            let mut dp = 0.0_f64;
                            for dd in 0..hdim {
                                dp += f64::from(dout[q_off + dd]) * f64::from(v[kv_off + dd]);
                            }
                            let ds = p * (dp - d_i) * f64::from(scale);
                            for dd in 0..hdim {
                                ref_dq[q_off + dd] += (ds * f64::from(k[kv_off + dd])) as f32;
                                ref_dk[kv_off + dd] += (ds * f64::from(q[q_off + dd])) as f32;
                                ref_dv[kv_off + dd] += (p * f64::from(dout[q_off + dd])) as f32;
                            }
                        }
                    }
                }
            }

            let d_q = session.alloc_and_upload_f32(&q).expect("d_q");
            let d_k = session.alloc_and_upload_f32(&k).expect("d_k");
            let d_v = session.alloc_and_upload_f32(&v).expect("d_v");
            let d_dout = session.alloc_and_upload_f32(&dout).expect("d_dout");
            let d_o = session.alloc_bytes(n * 4).expect("d_o");
            let d_lse = session.alloc_bytes(bsz * heads * seq * 4).expect("d_lse");
            let d_dq = session.alloc_bytes(n * 4).expect("d_dq");
            let d_dk = session.alloc_bytes(n * 4).expect("d_dk");
            let d_dv = session.alloc_bytes(n * 4).expect("d_dv");
            klib.fill_f32(&d_dk, 0.0, n as u32).expect("zero dk");
            klib.fill_f32(&d_dv, 0.0, n as u32).expect("zero dv");

            let _ = klib
                .flash_attn_fwd(
                    &d_q,
                    &d_k,
                    &d_v,
                    &d_o,
                    &d_lse,
                    bsz as u32,
                    seq as u32,
                    heads as u32,
                    hdim as u32,
                    scale,
                )
                .expect("flash_attn_fwd");
            let _ = klib
                .flash_attn_bwd(
                    &d_q,
                    &d_k,
                    &d_v,
                    &d_o,
                    &d_dout,
                    &d_lse,
                    &d_dq,
                    &d_dk,
                    &d_dv,
                    bsz as u32,
                    seq as u32,
                    heads as u32,
                    hdim as u32,
                    scale,
                )
                .expect("flash_attn_bwd");

            let got_o = d_o.copy_to_host_f32(n).expect("o");
            let got_dq = d_dq.copy_to_host_f32(n).expect("dq");
            let got_dk = d_dk.copy_to_host_f32(n).expect("dk");
            let got_dv = d_dv.copy_to_host_f32(n).expect("dv");
            let max_diff = |a: &[f32], b: &[f32]| -> f32 {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max)
            };
            let eo = max_diff(&got_o, &ref_out);
            let edq = max_diff(&got_dq, &ref_dq);
            let edk = max_diff(&got_dk, &ref_dk);
            let edv = max_diff(&got_dv, &ref_dv);
            eprintln!(
                "M14 FLASH-ATTN-2 PARITY OK (B={bsz}, T={seq}, H={heads}, D={hdim}): out={eo:.2e} dq={edq:.2e} dk={edk:.2e} dv={edv:.2e}"
            );
            assert!(eo <= 1e-4, "flash_attn_fwd out err {eo}");
            assert!(edq <= 1e-4, "flash_attn_bwd dq err {edq}");
            assert!(edk <= 1e-4, "flash_attn_bwd dk err {edk}");
            assert!(edv <= 1e-4, "flash_attn_bwd dv err {edv}");
        }

        // 5. Live RTX 2070 SUPER FlashAttention-2 Benchmark at (B=8, T=256, H=4, hdim=64)
        let (bsz, seq, heads, hdim) = (8_u32, 256_u32, 4_u32, 64_u32);
        let n = (bsz * seq * heads * hdim) as usize;
        let scale = 1.0 / (hdim as f32).sqrt();
        let d_q = session.alloc_and_upload_f32(&vec![0.1_f32; n]).expect("q");
        let d_k = session.alloc_and_upload_f32(&vec![0.1_f32; n]).expect("k");
        let d_v = session.alloc_and_upload_f32(&vec![0.1_f32; n]).expect("v");
        let d_o = session.alloc_bytes(n * 4).expect("o");
        let d_dout = session
            .alloc_and_upload_f32(&vec![0.05_f32; n])
            .expect("dout");
        let d_lse = session
            .alloc_bytes((bsz * heads * seq) as usize * 4)
            .expect("lse");
        let d_dq = session.alloc_bytes(n * 4).expect("dq");
        let d_dk = session.alloc_bytes(n * 4).expect("dk");
        let d_dv = session.alloc_bytes(n * 4).expect("dv");
        for _ in 0..3 {
            let _ =
                klib.flash_attn_fwd(&d_q, &d_k, &d_v, &d_o, &d_lse, bsz, seq, heads, hdim, scale);
            let _ = klib.flash_attn_bwd(
                &d_q, &d_k, &d_v, &d_o, &d_dout, &d_lse, &d_dq, &d_dk, &d_dv, bsz, seq, heads,
                hdim, scale,
            );
        }
        let mut fwd_us = Vec::with_capacity(20);
        let mut bwd_us = Vec::with_capacity(20);
        for _ in 0..20 {
            fwd_us.push(
                klib.flash_attn_fwd(&d_q, &d_k, &d_v, &d_o, &d_lse, bsz, seq, heads, hdim, scale)
                    .expect("fwd"),
            );
            bwd_us.push(
                klib.flash_attn_bwd(
                    &d_q, &d_k, &d_v, &d_o, &d_dout, &d_lse, &d_dq, &d_dk, &d_dv, bsz, seq, heads,
                    hdim, scale,
                )
                .expect("bwd"),
            );
        }
        fwd_us.sort_by(|a, b| a.total_cmp(b));
        bwd_us.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "M14 LIVE GPU FLASH-ATTN-2 (B={bsz}, T={seq}, H={heads}, D={hdim}, 0 O(T^2) HBM, LSE={} KiB): fwd={:.3} ms | bwd={:.3} ms",
            (bsz * heads * seq * 4) / 1024,
            fwd_us[fwd_us.len() / 2] / 1000.0,
            bwd_us[bwd_us.len() / 2] / 1000.0
        );
    }

    #[test]
    fn best_ptx_target_routes_datacenter_sm100_vs_consumer_sm120() {
        use super::{CudaDeviceInfo, PtxTarget};
        let mk = |major: i32, minor: i32| CudaDeviceInfo {
            ordinal: 0,
            name: format!("Mock sm_{major}{minor}"),
            compute_major: major,
            compute_minor: minor,
            total_vram_bytes: 0,
            sm_count: 1,
        };
        assert_eq!(mk(7, 0).best_ptx_target(), None);
        assert_eq!(mk(7, 5).best_ptx_target(), Some(PtxTarget::Sm75));
        assert_eq!(mk(8, 0).best_ptx_target(), Some(PtxTarget::Sm80));
        assert_eq!(mk(8, 6).best_ptx_target(), Some(PtxTarget::Sm80));
        assert_eq!(mk(8, 9).best_ptx_target(), Some(PtxTarget::Sm89));
        assert_eq!(mk(9, 0).best_ptx_target(), Some(PtxTarget::Sm90));
        assert_eq!(mk(10, 0).best_ptx_target(), Some(PtxTarget::Sm100a));
        assert_eq!(mk(10, 3).best_ptx_target(), Some(PtxTarget::Sm90));
        assert_eq!(mk(12, 0).best_ptx_target(), Some(PtxTarget::Sm120));
        assert_eq!(mk(12, 0).safe_fallback_ptx_target(), Some(PtxTarget::Sm90));
        assert_eq!(mk(12, 1).best_ptx_target(), Some(PtxTarget::Sm90));
    }
}
