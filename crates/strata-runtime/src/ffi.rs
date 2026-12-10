#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::fmt;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuLinkState = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;
pub type CuDevicePtr = u64;

pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_WRITECOMBINED: c_uint = 0x04;

pub const CUDA_SUCCESS: CuResult = 0;
pub const CUDA_ERROR_NO_BINARY_FOR_GPU: CuResult = 209;
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
pub const CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK: c_int = 12;
pub const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: c_int = 13;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
pub const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: c_int = 39;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: c_int = 81;
pub const CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: c_int = 82;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub const CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR: c_int = 106;
pub const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;
pub const CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: c_int = 109;
pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 0x06;
pub const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;
pub const CU_ACCESS_PROPERTY_NORMAL: c_int = 0;
pub const CU_ACCESS_PROPERTY_STREAMING: c_int = 1;
pub const CU_ACCESS_PROPERTY_PERSISTING: c_int = 2;

/// Official CUDA Driver API `CUaccessPolicyWindow` layout for L2 cache persistence (`sm_80+`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuAccessPolicyWindow {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: c_int,
    pub miss_prop: c_int,
}

/// Official CUDA Driver API `CUstreamAttrValue` union wrapper (64-byte aligned container).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuStreamAttrValue {
    pub access_policy_window: CuAccessPolicyWindow,
    pub _pad: [u64; 4],
}
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 9;
pub const CU_SHAREDMEM_CARVEOUT_MAX_SHARED: c_int = 100;
pub const CU_JIT_MAX_REGISTERS: c_int = 0;
pub const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
pub const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
pub const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
pub const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
pub const CU_JIT_TARGET: c_int = 9;
pub const CU_JIT_LOG_VERBOSE: c_int = 12;
pub const CU_JIT_INPUT_PTX: c_int = 1;
pub const CU_TARGET_COMPUTE_75: usize = 75;
pub const CU_TARGET_COMPUTE_80: usize = 80;
pub const CU_TARGET_COMPUTE_89: usize = 89;
pub const CU_TARGET_COMPUTE_90: usize = 90;
pub const CU_COMPUTE_ACCELERATED_TARGET_BASE: usize = 0x10000;
pub const CU_TARGET_COMPUTE_90A: usize = CU_COMPUTE_ACCELERATED_TARGET_BASE + 90;
pub const CU_TARGET_COMPUTE_100A: usize = CU_COMPUTE_ACCELERATED_TARGET_BASE + 100;
pub const CU_TARGET_COMPUTE_120: usize = 120;
pub const CU_TARGET_COMPUTE_120A: usize = CU_COMPUTE_ACCELERATED_TARGET_BASE + 120;

pub type FnCuInit = unsafe extern "system" fn(c_uint) -> CuResult;
pub type FnCuDeviceGetCount = unsafe extern "system" fn(*mut c_int) -> CuResult;
pub type FnCuDeviceGet = unsafe extern "system" fn(*mut CuDevice, c_int) -> CuResult;
pub type FnCuDeviceGetName = unsafe extern "system" fn(*mut c_char, c_int, CuDevice) -> CuResult;
pub type FnCuDeviceGetAttribute =
    unsafe extern "system" fn(*mut c_int, c_int, CuDevice) -> CuResult;
pub type FnCuDeviceTotalMem = unsafe extern "system" fn(*mut usize, CuDevice) -> CuResult;
pub type FnCuDeviceGetUuid = unsafe extern "system" fn(*mut [u8; 16], CuDevice) -> CuResult;
pub type FnCuMemGetInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult;
pub type FnCuFuncSetAttribute = unsafe extern "system" fn(CuFunction, c_int, c_int) -> CuResult;
pub type FnCuCtxCreate = unsafe extern "system" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
pub type FnCuCtxDestroy = unsafe extern "system" fn(CuContext) -> CuResult;
pub type FnCuCtxGetCurrent = unsafe extern "system" fn(*mut CuContext) -> CuResult;
pub type FnCuCtxSetCurrent = unsafe extern "system" fn(CuContext) -> CuResult;
pub type FnCuDevicePrimaryCtxRetain =
    unsafe extern "system" fn(*mut CuContext, CuDevice) -> CuResult;
pub type FnCuDevicePrimaryCtxRelease = unsafe extern "system" fn(CuDevice) -> CuResult;
pub type FnCuCtxSynchronize = unsafe extern "system" fn() -> CuResult;
pub type FnCuCtxSetLimit = unsafe extern "system" fn(c_int, usize) -> CuResult;
pub type FnCuCtxResetPersistingL2Cache = unsafe extern "system" fn() -> CuResult;
pub type FnCuStreamSetAttribute =
    unsafe extern "system" fn(CuStream, c_int, *const CuStreamAttrValue) -> CuResult;
pub type FnCuMemAlloc = unsafe extern "system" fn(*mut CuDevicePtr, usize) -> CuResult;
pub type FnCuMemFree = unsafe extern "system" fn(CuDevicePtr) -> CuResult;
pub type FnCuMemHostAlloc = unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> CuResult;
pub type FnCuMemFreeHost = unsafe extern "system" fn(*mut c_void) -> CuResult;
pub type FnCuMemcpyHtoD = unsafe extern "system" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
pub type FnCuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
pub type FnCuMemcpyDtoD = unsafe extern "system" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult;
pub type FnCuMemcpyHtoDAsync =
    unsafe extern "system" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
pub type FnCuMemcpyDtoHAsync =
    unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
pub type FnCuMemcpyDtoDAsync =
    unsafe extern "system" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult;
pub type FnCuMemsetD32Async =
    unsafe extern "system" fn(CuDevicePtr, c_uint, usize, CuStream) -> CuResult;
pub type FnCuStreamCreate = unsafe extern "system" fn(*mut CuStream, c_uint) -> CuResult;
pub type FnCuStreamCreateWithPriority =
    unsafe extern "system" fn(*mut CuStream, c_uint, c_int) -> CuResult;
pub type FnCuCtxGetStreamPriorityRange =
    unsafe extern "system" fn(*mut c_int, *mut c_int) -> CuResult;
pub type FnCuStreamDestroy = unsafe extern "system" fn(CuStream) -> CuResult;
pub type FnCuStreamSynchronize = unsafe extern "system" fn(CuStream) -> CuResult;
pub type FnCuStreamWaitEvent = unsafe extern "system" fn(CuStream, CuEvent, c_uint) -> CuResult;
pub type FnCuStreamBeginCapture = unsafe extern "system" fn(CuStream, c_int) -> CuResult;
pub type FnCuStreamEndCapture = unsafe extern "system" fn(CuStream, *mut CuGraph) -> CuResult;
pub type FnCuGraphGetNodes =
    unsafe extern "system" fn(CuGraph, *mut *mut c_void, *mut usize) -> CuResult;
pub type FnCuGraphInstantiateWithFlags =
    unsafe extern "system" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult;
pub type FnCuGraphLaunch = unsafe extern "system" fn(CuGraphExec, CuStream) -> CuResult;
pub type FnCuGraphExecDestroy = unsafe extern "system" fn(CuGraphExec) -> CuResult;
pub type FnCuGraphDestroy = unsafe extern "system" fn(CuGraph) -> CuResult;
pub type FnCuModuleLoadDataEx = unsafe extern "system" fn(
    *mut CuModule,
    *const c_void,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> CuResult;
pub type FnCuLinkCreate =
    unsafe extern "system" fn(c_uint, *mut c_int, *mut *mut c_void, *mut CuLinkState) -> CuResult;
pub type FnCuLinkAddData = unsafe extern "system" fn(
    CuLinkState,
    c_int,
    *mut c_void,
    usize,
    *const c_char,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> CuResult;
pub type FnCuLinkComplete =
    unsafe extern "system" fn(CuLinkState, *mut *mut c_void, *mut usize) -> CuResult;
pub type FnCuLinkDestroy = unsafe extern "system" fn(CuLinkState) -> CuResult;
pub type FnCuModuleUnload = unsafe extern "system" fn(CuModule) -> CuResult;
pub type FnCuModuleGetFunction =
    unsafe extern "system" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
pub type FnCuLaunchKernel = unsafe extern "system" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
pub type FnCuEventCreate = unsafe extern "system" fn(*mut CuEvent, c_uint) -> CuResult;
pub type FnCuEventDestroy = unsafe extern "system" fn(CuEvent) -> CuResult;
pub type FnCuEventRecord = unsafe extern "system" fn(CuEvent, CuStream) -> CuResult;
pub type FnCuEventSynchronize = unsafe extern "system" fn(CuEvent) -> CuResult;
pub type FnCuEventElapsedTime = unsafe extern "system" fn(*mut f32, CuEvent, CuEvent) -> CuResult;

#[cfg(windows)]
mod os_dl {
    use std::ffi::{c_char, c_int, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> c_int;
    }

    pub unsafe fn open_cuda_lib() -> Option<*mut c_void> {
        let h = unsafe { LoadLibraryA(c"nvcuda.dll".as_ptr()) };
        if h.is_null() { None } else { Some(h) }
    }

    pub unsafe fn open_named_lib(names: &[&std::ffi::CStr]) -> Option<*mut c_void> {
        for name in names {
            let h = unsafe { LoadLibraryA(name.as_ptr()) };
            if !h.is_null() {
                return Some(h);
            }
        }
        None
    }

    pub unsafe fn get_sym(lib: *mut c_void, name: &std::ffi::CStr) -> Option<*mut c_void> {
        let p = unsafe { GetProcAddress(lib, name.as_ptr()) };
        if p.is_null() { None } else { Some(p) }
    }

    pub unsafe fn close_lib(lib: *mut c_void) {
        let _ = unsafe { FreeLibrary(lib) };
    }
}

#[cfg(unix)]
mod os_dl {
    use std::ffi::{c_char, c_int, c_void};

    const RTLD_NOW: c_int = 2;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub unsafe fn open_cuda_lib() -> Option<*mut c_void> {
        for cand in [c"libcuda.so.1", c"libcuda.so"] {
            let h = unsafe { dlopen(cand.as_ptr(), RTLD_NOW) };
            if !h.is_null() {
                return Some(h);
            }
        }
        None
    }

    pub unsafe fn open_named_lib(names: &[&std::ffi::CStr]) -> Option<*mut c_void> {
        for cand in names {
            let h = unsafe { dlopen(cand.as_ptr(), RTLD_NOW) };
            if !h.is_null() {
                return Some(h);
            }
        }
        None
    }

    pub unsafe fn get_sym(lib: *mut c_void, name: &std::ffi::CStr) -> Option<*mut c_void> {
        let p = unsafe { dlsym(lib, name.as_ptr()) };
        if p.is_null() { None } else { Some(p) }
    }

    pub unsafe fn close_lib(lib: *mut c_void) {
        let _ = unsafe { dlclose(lib) };
    }
}

/// Dynamically loaded CUDA Driver API function table.
pub struct CudaApi {
    lib: *mut c_void,
    pub cu_init: FnCuInit,
    pub cu_device_get_count: FnCuDeviceGetCount,
    pub cu_device_get: FnCuDeviceGet,
    pub cu_device_get_name: FnCuDeviceGetName,
    pub cu_device_get_attribute: FnCuDeviceGetAttribute,
    pub cu_device_total_mem: FnCuDeviceTotalMem,
    pub cu_device_get_uuid: Option<FnCuDeviceGetUuid>,
    pub cu_mem_get_info: FnCuMemGetInfo,
    pub cu_func_set_attribute: Option<FnCuFuncSetAttribute>,
    pub cu_ctx_create: FnCuCtxCreate,
    pub cu_ctx_destroy: FnCuCtxDestroy,
    pub cu_ctx_get_current: FnCuCtxGetCurrent,
    pub cu_ctx_set_current: FnCuCtxSetCurrent,
    pub cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    pub cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    pub cu_ctx_synchronize: FnCuCtxSynchronize,
    pub cu_ctx_set_limit: Option<FnCuCtxSetLimit>,
    pub cu_ctx_reset_persisting_l2_cache: Option<FnCuCtxResetPersistingL2Cache>,
    pub cu_stream_set_attribute: Option<FnCuStreamSetAttribute>,
    pub cu_mem_alloc: FnCuMemAlloc,
    pub cu_mem_free: FnCuMemFree,
    pub cu_mem_host_alloc: FnCuMemHostAlloc,
    pub cu_mem_free_host: FnCuMemFreeHost,
    pub cu_memcpy_htod: FnCuMemcpyHtoD,
    pub cu_memcpy_dtoh: FnCuMemcpyDtoH,
    pub cu_memcpy_dtod: FnCuMemcpyDtoD,
    pub cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
    pub cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
    pub cu_memcpy_dtod_async: FnCuMemcpyDtoDAsync,
    pub cu_memset_d32_async: Option<FnCuMemsetD32Async>,
    pub cu_stream_create: FnCuStreamCreate,
    pub cu_stream_create_with_priority: Option<FnCuStreamCreateWithPriority>,
    pub cu_ctx_get_stream_priority_range: Option<FnCuCtxGetStreamPriorityRange>,
    pub cu_stream_destroy: FnCuStreamDestroy,
    pub cu_stream_synchronize: FnCuStreamSynchronize,
    pub cu_stream_wait_event: FnCuStreamWaitEvent,
    pub cu_stream_begin_capture: FnCuStreamBeginCapture,
    pub cu_stream_end_capture: FnCuStreamEndCapture,
    pub cu_graph_get_nodes: FnCuGraphGetNodes,
    pub cu_graph_instantiate_with_flags: FnCuGraphInstantiateWithFlags,
    pub cu_graph_launch: FnCuGraphLaunch,
    pub cu_graph_exec_destroy: FnCuGraphExecDestroy,
    pub cu_graph_destroy: FnCuGraphDestroy,
    pub cu_module_load_data_ex: FnCuModuleLoadDataEx,
    pub cu_link_create: FnCuLinkCreate,
    pub cu_link_add_data: FnCuLinkAddData,
    pub cu_link_complete: FnCuLinkComplete,
    pub cu_link_destroy: FnCuLinkDestroy,
    pub cu_module_unload: FnCuModuleUnload,
    pub cu_module_get_function: FnCuModuleGetFunction,
    pub cu_launch_kernel: FnCuLaunchKernel,
    pub cu_event_create: FnCuEventCreate,
    pub cu_event_destroy: FnCuEventDestroy,
    pub cu_event_record: FnCuEventRecord,
    pub cu_event_synchronize: FnCuEventSynchronize,
    pub cu_event_elapsed_time: FnCuEventElapsedTime,
}

impl fmt::Debug for CudaApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaApi").finish_non_exhaustive()
    }
}

unsafe fn load_fn<T: Copy>(
    lib: *mut c_void,
    primary: &CStr,
    fallback: Option<&CStr>,
) -> Result<T, String> {
    let raw = unsafe { os_dl::get_sym(lib, primary) }
        .or_else(|| fallback.and_then(|fb| unsafe { os_dl::get_sym(lib, fb) }))
        .ok_or_else(|| format!("missing CUDA driver symbol `{}`", primary.to_string_lossy()))?;
    // SAFETY: Caller supplies the exact ABI-matched `extern "system" fn` type for this symbol.
    Ok(unsafe { std::mem::transmute_copy(&raw) })
}

impl CudaApi {
    pub fn load() -> Result<Self, String> {
        let Some(lib) = (unsafe { os_dl::open_cuda_lib() }) else {
            return Err(
                "NVIDIA CUDA driver library (`nvcuda.dll` / `libcuda.so`) not found".to_owned(),
            );
        };
        let loaded = (|| -> Result<Self, String> {
            // SAFETY: Every signature matches the official NVIDIA CUDA Driver API v2 ABI.
            unsafe {
                Ok(Self {
                    lib,
                    cu_init: load_fn(lib, c"cuInit", None)?,
                    cu_device_get_count: load_fn(lib, c"cuDeviceGetCount", None)?,
                    cu_device_get: load_fn(lib, c"cuDeviceGet", None)?,
                    cu_device_get_name: load_fn(lib, c"cuDeviceGetName", None)?,
                    cu_device_get_attribute: load_fn(lib, c"cuDeviceGetAttribute", None)?,
                    cu_device_total_mem: load_fn(
                        lib,
                        c"cuDeviceTotalMem_v2",
                        Some(c"cuDeviceTotalMem"),
                    )?,
                    cu_device_get_uuid: load_fn(
                        lib,
                        c"cuDeviceGetUuid_v2",
                        Some(c"cuDeviceGetUuid"),
                    )
                    .ok(),
                    cu_mem_get_info: load_fn(lib, c"cuMemGetInfo_v2", Some(c"cuMemGetInfo"))?,
                    cu_func_set_attribute: load_fn(lib, c"cuFuncSetAttribute", None).ok(),
                    cu_ctx_create: load_fn(lib, c"cuCtxCreate_v2", Some(c"cuCtxCreate"))?,
                    cu_ctx_destroy: load_fn(lib, c"cuCtxDestroy_v2", Some(c"cuCtxDestroy"))?,
                    cu_ctx_get_current: load_fn(lib, c"cuCtxGetCurrent", None)?,
                    cu_ctx_set_current: load_fn(lib, c"cuCtxSetCurrent", None)?,
                    cu_device_primary_ctx_retain: load_fn(lib, c"cuDevicePrimaryCtxRetain", None)?,
                    cu_device_primary_ctx_release: load_fn(
                        lib,
                        c"cuDevicePrimaryCtxRelease_v2",
                        Some(c"cuDevicePrimaryCtxRelease"),
                    )?,
                    cu_ctx_synchronize: load_fn(lib, c"cuCtxSynchronize", None)?,
                    cu_ctx_set_limit: load_fn(lib, c"cuCtxSetLimit", None).ok(),
                    cu_ctx_reset_persisting_l2_cache: load_fn(
                        lib,
                        c"cuCtxResetPersistingL2Cache",
                        None,
                    )
                    .ok(),
                    cu_stream_set_attribute: load_fn(lib, c"cuStreamSetAttribute", None).ok(),
                    cu_mem_alloc: load_fn(lib, c"cuMemAlloc_v2", Some(c"cuMemAlloc"))?,
                    cu_mem_free: load_fn(lib, c"cuMemFree_v2", Some(c"cuMemFree"))?,
                    cu_mem_host_alloc: load_fn(lib, c"cuMemHostAlloc", None)?,
                    cu_mem_free_host: load_fn(lib, c"cuMemFreeHost", None)?,
                    cu_memcpy_htod: load_fn(lib, c"cuMemcpyHtoD_v2", Some(c"cuMemcpyHtoD"))?,
                    cu_memcpy_dtoh: load_fn(lib, c"cuMemcpyDtoH_v2", Some(c"cuMemcpyDtoH"))?,
                    cu_memcpy_dtod: load_fn(lib, c"cuMemcpyDtoD_v2", Some(c"cuMemcpyDtoD"))?,
                    cu_memcpy_htod_async: load_fn(
                        lib,
                        c"cuMemcpyHtoDAsync_v2",
                        Some(c"cuMemcpyHtoDAsync"),
                    )?,
                    cu_memcpy_dtoh_async: load_fn(
                        lib,
                        c"cuMemcpyDtoHAsync_v2",
                        Some(c"cuMemcpyDtoHAsync"),
                    )?,
                    cu_memcpy_dtod_async: load_fn(
                        lib,
                        c"cuMemcpyDtoDAsync_v2",
                        Some(c"cuMemcpyDtoDAsync"),
                    )?,
                    cu_memset_d32_async: load_fn(
                        lib,
                        c"cuMemsetD32Async_v2",
                        Some(c"cuMemsetD32Async"),
                    )
                    .ok(),
                    cu_stream_create: load_fn(lib, c"cuStreamCreate", None)?,
                    cu_stream_create_with_priority: load_fn(
                        lib,
                        c"cuStreamCreateWithPriority",
                        None,
                    )
                    .ok(),
                    cu_ctx_get_stream_priority_range: load_fn(
                        lib,
                        c"cuCtxGetStreamPriorityRange",
                        None,
                    )
                    .ok(),
                    cu_stream_destroy: load_fn(
                        lib,
                        c"cuStreamDestroy_v2",
                        Some(c"cuStreamDestroy"),
                    )?,
                    cu_stream_synchronize: load_fn(lib, c"cuStreamSynchronize", None)?,
                    cu_stream_wait_event: load_fn(lib, c"cuStreamWaitEvent", None)?,
                    cu_stream_begin_capture: load_fn(
                        lib,
                        c"cuStreamBeginCapture_v2",
                        Some(c"cuStreamBeginCapture"),
                    )?,
                    cu_stream_end_capture: load_fn(lib, c"cuStreamEndCapture", None)?,
                    cu_graph_get_nodes: load_fn(lib, c"cuGraphGetNodes", None)?,
                    cu_graph_instantiate_with_flags: load_fn(
                        lib,
                        c"cuGraphInstantiateWithFlags",
                        None,
                    )?,
                    cu_graph_launch: load_fn(lib, c"cuGraphLaunch", None)?,
                    cu_graph_exec_destroy: load_fn(lib, c"cuGraphExecDestroy", None)?,
                    cu_graph_destroy: load_fn(lib, c"cuGraphDestroy", None)?,
                    cu_module_load_data_ex: load_fn(lib, c"cuModuleLoadDataEx", None)?,
                    cu_link_create: load_fn(lib, c"cuLinkCreate_v2", Some(c"cuLinkCreate"))?,
                    cu_link_add_data: load_fn(lib, c"cuLinkAddData_v2", Some(c"cuLinkAddData"))?,
                    cu_link_complete: load_fn(lib, c"cuLinkComplete", None)?,
                    cu_link_destroy: load_fn(lib, c"cuLinkDestroy", None)?,
                    cu_module_unload: load_fn(lib, c"cuModuleUnload", None)?,
                    cu_module_get_function: load_fn(lib, c"cuModuleGetFunction", None)?,
                    cu_launch_kernel: load_fn(lib, c"cuLaunchKernel", None)?,
                    cu_event_create: load_fn(lib, c"cuEventCreate", None)?,
                    cu_event_destroy: load_fn(lib, c"cuEventDestroy_v2", Some(c"cuEventDestroy"))?,
                    cu_event_record: load_fn(lib, c"cuEventRecord", None)?,
                    cu_event_synchronize: load_fn(lib, c"cuEventSynchronize", None)?,
                    cu_event_elapsed_time: load_fn(lib, c"cuEventElapsedTime", None)?,
                })
            }
        })();
        if loaded.is_err() {
            unsafe { os_dl::close_lib(lib) };
        }
        loaded
    }
}

impl Drop for CudaApi {
    fn drop(&mut self) {
        if !self.lib.is_null() {
            unsafe { os_dl::close_lib(self.lib) };
            self.lib = std::ptr::null_mut();
        }
    }
}

pub fn to_c_string(s: &str) -> Result<CString, String> {
    CString::new(s).map_err(|_| "string contains interior NUL byte".to_owned())
}

pub(crate) unsafe fn dl_open_named(names: &[&CStr]) -> Option<*mut c_void> {
    unsafe { os_dl::open_named_lib(names) }
}

pub(crate) unsafe fn dl_get_sym(lib: *mut c_void, name: &CStr) -> Option<*mut c_void> {
    unsafe { os_dl::get_sym(lib, name) }
}

pub(crate) unsafe fn dl_close(lib: *mut c_void) {
    unsafe { os_dl::close_lib(lib) }
}
