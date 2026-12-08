#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 19 — `strata-py` Zero-Copy C-ABI CUDA Bridge for PyTorch (`torch.library.custom_op`)
//! and Standalone Python `ctypes`.
//!
//! Exposes a clean, pure-Rust C-ABI shared library (`strata_py.dll` / `libstrata_py.so`) that
//! attaches directly to the caller's active CUDA context (or creates one if none exists) and
//! launches Strata's compiled PTX kernels (`Jagged t1.58 MMA MoE`, SRAM-tiled `FlashAttention-2`
//! fwd/bwd, `TwoBitFast` ternary quantization & Tensor Core linear fwd/bwd, and arbitrary
//! M18-fused `.str` programs) **zero-copy** on raw caller `CUdeviceptr` (`u64`) and `CUstream`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::ptr;

use strata_ir::{Module, lower_program};
use strata_opt::TcFusionConfig;
use strata_runtime::async_prefetch::AsyncPciePrefetcher;
use strata_runtime::bitcos::BitcosBlockedMoE;
use strata_runtime::cpu_async_optim::AsyncCpuOptimPool;
use strata_runtime::executor::{CompiledZeroCopyAutograd, run_compiled_f32_zero_copy};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::offload::AsyncActivationOffloader;
use strata_runtime::vram_arena::VramArena;
use strata_runtime::{CompiledFusedModule, CuStream, CudaSession};
use strata_syntax::parse_with_imports;
use strata_types::check_program;

mod bittune_ffi;
mod genesis_ffi;
mod memory_ffi;
mod qwen4_ffi;
mod solo_zero_ffi;
mod vision_ffi;

struct CompiledStrModule {
    module: Module,
    fused: CompiledFusedModule,
}

pub(crate) struct StrataPyState {
    modules: ManuallyDrop<HashMap<u64, CompiledStrModule>>,
    autograd_modules: ManuallyDrop<HashMap<u64, CompiledZeroCopyAutograd>>,
    pub(crate) vram_arenas: ManuallyDrop<HashMap<u64, VramArena>>,
    pub(crate) prefetchers: ManuallyDrop<HashMap<u64, AsyncPciePrefetcher>>,
    pub(crate) offloaders: ManuallyDrop<HashMap<u64, AsyncActivationOffloader>>,
    pub(crate) cpu_optim_pools: ManuallyDrop<HashMap<u64, AsyncCpuOptimPool>>,
    pub(crate) bittune_mod: ManuallyDrop<Option<bittune_ffi::LoadedBitTune>>,
    pub(crate) next_handle: u64,
    pub(crate) kernels: ManuallyDrop<GpuKernelLib<'static>>,
    pub(crate) session_ptr: *mut CudaSession,
}

impl StrataPyState {
    pub(crate) fn session(&self) -> &CudaSession {
        // SAFETY: `session_ptr` was allocated via `Box::into_raw` and lives until `Drop` frees it
        // AFTER `modules` and `kernels` are dropped.
        unsafe { &*self.session_ptr }
    }
}

impl Drop for StrataPyState {
    fn drop(&mut self) {
        // SAFETY: Drop dependents (`modules`, `autograd_modules`, `kernels`) strictly BEFORE freeing `session_ptr`.
        unsafe {
            ManuallyDrop::drop(&mut self.modules);
            ManuallyDrop::drop(&mut self.autograd_modules);
            ManuallyDrop::drop(&mut self.vram_arenas);
            ManuallyDrop::drop(&mut self.prefetchers);
            ManuallyDrop::drop(&mut self.offloaders);
            ManuallyDrop::drop(&mut self.cpu_optim_pools);
            ManuallyDrop::drop(&mut self.bittune_mod);
            ManuallyDrop::drop(&mut self.kernels);
            if !self.session_ptr.is_null() {
                drop(Box::from_raw(self.session_ptr));
                self.session_ptr = ptr::null_mut();
            }
        }
    }
}

thread_local! {
    static PY_STATE: RefCell<Option<StrataPyState>> = const { RefCell::new(None) };
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_error(msg: impl Into<String>) -> i32 {
    LAST_ERROR.with(|e| {
        *e.borrow_mut() = msg.into();
    });
    -1
}

fn clear_error() {
    LAST_ERROR.with(|e| e.borrow_mut().clear());
}

pub(crate) fn raw_stream(stream_u64: u64) -> CuStream {
    ptr::without_provenance_mut::<c_void>(stream_u64 as usize)
}

pub(crate) fn with_state<F>(f: F) -> i32
where
    F: FnOnce(&mut StrataPyState) -> Result<(), String>,
{
    clear_error();
    PY_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            match init_state_internal(0) {
                Ok(st) => *guard = Some(st),
                Err(msg) => return set_error(msg),
            }
        }
        let Some(state) = guard.as_mut() else {
            return set_error("strata-py runtime state unavailable");
        };
        match f(state) {
            Ok(()) => 0,
            Err(msg) => set_error(msg),
        }
    })
}

fn init_state_internal(device_ordinal: i32) -> Result<StrataPyState, String> {
    let session =
        CudaSession::attach_or_new(device_ordinal).map_err(|e| format!("CUDA init failed: {e}"))?;
    let session_ptr = Box::into_raw(Box::new(session));
    // SAFETY: `session_ptr` stays pinned at a stable heap address until `StrataPyState::drop`.
    let session_ref: &'static CudaSession = unsafe { &*session_ptr };
    let kernels = match GpuKernelLib::load(session_ref) {
        Ok(k) => k,
        Err(e) => {
            // SAFETY: `kernels` creation failed; free `session_ptr` immediately.
            unsafe { drop(Box::from_raw(session_ptr)) };
            return Err(format!("PTX kernel suite load failed: {e}"));
        }
    };
    Ok(StrataPyState {
        modules: ManuallyDrop::new(HashMap::new()),
        autograd_modules: ManuallyDrop::new(HashMap::new()),
        vram_arenas: ManuallyDrop::new(HashMap::new()),
        prefetchers: ManuallyDrop::new(HashMap::new()),
        offloaders: ManuallyDrop::new(HashMap::new()),
        cpu_optim_pools: ManuallyDrop::new(HashMap::new()),
        bittune_mod: ManuallyDrop::new(None),
        next_handle: 1,
        kernels: ManuallyDrop::new(kernels),
        session_ptr,
    })
}

fn default_std_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        for anc in cwd.ancestors() {
            if anc.join("std").is_dir() {
                roots.push(anc.to_path_buf());
                break;
            }
        }
    }
    roots
}

/// Initialize (or attach to caller's active) CUDA context on `device_ordinal` and JIT-load
/// Strata's pure-Rust PTX runtime kernel suite. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub extern "C" fn strata_py_init(device_ordinal: i32) -> i32 {
    clear_error();
    PY_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_some() {
            return 0;
        }
        match init_state_internal(device_ordinal) {
            Ok(st) => {
                *guard = Some(st);
                0
            }
            Err(msg) => set_error(msg),
        }
    })
}

/// Copy the most recent error message (NUL-terminated UTF-8) into `out_buf` (`buf_len` bytes).
/// Returns byte length copied (excluding NUL).
///
/// # Safety
/// If `buf_len > 0`, `out_buf` must be valid for `buf_len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_last_error(out_buf: *mut c_char, buf_len: usize) -> i32 {
    LAST_ERROR.with(|e| {
        let msg = e.borrow();
        if out_buf.is_null() || buf_len == 0 {
            return msg.len() as i32;
        }
        let bytes = msg.as_bytes();
        let n = bytes.len().min(buf_len - 1);
        // SAFETY: Caller guarantees `out_buf` has `buf_len` writable bytes and `n < buf_len`.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf.cast::<u8>(), n);
            *out_buf.add(n) = 0;
        }
        n as i32
    })
}

/// Write the active GPU device summary (NUL-terminated UTF-8) into `out_buf`.
///
/// # Safety
/// If `buf_len > 0`, `out_buf` must be valid for `buf_len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_device_info(out_buf: *mut c_char, buf_len: usize) -> i32 {
    with_state(|st| {
        let desc = st.session().device.to_string();
        if out_buf.is_null() || buf_len == 0 {
            return Err("null output buffer for device info".to_owned());
        }
        let bytes = desc.as_bytes();
        let n = bytes.len().min(buf_len - 1);
        // SAFETY: Caller guarantees `out_buf` has `buf_len` writable bytes.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf.cast::<u8>(), n);
            *out_buf.add(n) = 0;
        }
        Ok(())
    })
}

/// Allocate `bytes` of raw CUDA device memory (`CUdeviceptr`) for standalone `ctypes` callers.
///
/// # Safety
/// `out_ptr` must be a valid non-null pointer to a `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_alloc(bytes: usize, out_ptr: *mut u64) -> i32 {
    if out_ptr.is_null() {
        return set_error("out_ptr is null");
    }
    with_state(|st| {
        let ptr_dev = st
            .session()
            .raw_alloc_bytes(bytes)
            .map_err(|e| e.to_string())?;
        // SAFETY: `out_ptr` checked non-null above.
        unsafe { *out_ptr = ptr_dev };
        Ok(())
    })
}

/// Free a raw `CUdeviceptr` allocated by `strata_py_alloc`.
///
/// # Safety
/// `ptr` must have been returned by `strata_py_alloc` and not previously freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_free(ptr_dev: u64) -> i32 {
    with_state(|st| {
        // SAFETY: Caller guarantees ownership of `ptr_dev`.
        unsafe { st.session().raw_free_ptr(ptr_dev) }.map_err(|e| e.to_string())
    })
}

/// Copy `bytes` from host pointer `src` to GPU `CUdeviceptr` `dst`.
///
/// # Safety
/// `src` must be valid for `bytes` readable host bytes and `dst` for `bytes` GPU bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_htod_bytes(dst: u64, src: *const u8, bytes: usize) -> i32 {
    if bytes > 0 && src.is_null() {
        return set_error("src host pointer is null");
    }
    with_state(|st| {
        // SAFETY: Caller guarantees `src` is valid for `bytes` bytes.
        let slice = if bytes == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(src, bytes) }
        };
        // SAFETY: Caller guarantees `dst` holds `bytes` GPU bytes.
        unsafe { st.session().raw_htod_bytes(dst, slice) }.map_err(|e| e.to_string())
    })
}

/// Copy `bytes` from GPU `CUdeviceptr` `src` to host pointer `dst`.
///
/// # Safety
/// `dst` must be valid for `bytes` writable host bytes and `src` for `bytes` GPU bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_dtoh_bytes(dst: *mut u8, src: u64, bytes: usize) -> i32 {
    if bytes > 0 && dst.is_null() {
        return set_error("dst host pointer is null");
    }
    with_state(|st| {
        // SAFETY: Caller guarantees `dst` is valid for `bytes` writable bytes.
        let slice = if bytes == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(dst, bytes) }
        };
        // SAFETY: Caller guarantees `src` holds `bytes` GPU bytes.
        unsafe { st.session().raw_dtoh_bytes(slice, src) }.map_err(|e| e.to_string())
    })
}

/// Synchronize the active CUDA context (`cuCtxSynchronize`).
#[unsafe(no_mangle)]
pub extern "C" fn strata_py_sync() -> i32 {
    with_state(|st| st.session().synchronize().map_err(|e| e.to_string()))
}

/// Convert `n` FP32 elements (`src_f32`) to target half (`FP16` on `sm_75`, `BF16` on `sm_80+`)
/// into `dst_half` on caller `stream` (zero-copy).
///
/// # Safety
/// `src_f32` (`n*4` B) and `dst_half` (`n*2` B) must be valid GPU allocations; `stream` valid or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_f32_to_half(
    src_f32: u64,
    dst_half: u64,
    n: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b_src = unsafe { s.borrow_device_ptr(src_f32, (n as usize) * 4) };
        let b_dst = unsafe { s.borrow_device_ptr(dst_half, (n as usize) * 2) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.f32_to_half(&b_src, &b_dst, n);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Pack `num_elems` FP32 master weights into Strata's `TwoBitFast` 2-bit ternary layout
/// (`ceil(num_elems / 4)` bytes, 4 trits/byte) + FP32 STE trits (`dst_ste_f32`) directly on GPU
/// on caller `stream` (zero-copy).
///
/// # Safety
/// `src_f32` (`num_elems*4` B), `dst_twobit` (`ceil(num_elems/4)` B), and `dst_ste_f32`
/// (`num_elems*4` B) must be valid GPU allocations; `stream` valid or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_pack_t158_twobit(
    src_f32: u64,
    dst_twobit: u64,
    dst_ste_f32: u64,
    num_elems: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b_src = unsafe { s.borrow_device_ptr(src_f32, (num_elems as usize) * 4) };
        let b_u8 = unsafe { s.borrow_device_ptr(dst_twobit, (num_elems as usize).div_ceil(4)) };
        let b_ste = unsafe { s.borrow_device_ptr(dst_ste_f32, (num_elems as usize) * 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .quantize_t158_twobit(&b_src, &b_u8, &b_ste, num_elems);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Execute Strata's M9 `TwoBitFast` (`lop3.b32` + `ldmatrix.x4` + `mma.sync`) `t1.58` Tensor Core
/// Linear Forward (`[M, K] half @ [K/4, N] t1.58 -> [M, N] f32`) zero-copy on caller `stream`.
///
/// # Safety
/// Device pointers must be valid for their declared matrix sizes and `stream` must be valid or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_t158_linear_fwd(
    x_half: u64,
    w_twobit: u64,
    out_f32: u64,
    m: u32,
    k: u32,
    n: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x_half, (m as usize) * (k as usize) * 2) };
        let bw = unsafe { s.borrow_device_ptr(w_twobit, ((k / 4) as usize) * (n as usize)) };
        let bo = unsafe { s.borrow_device_ptr(out_f32, (m as usize) * (n as usize) * 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.t158_twobit_tc(&bx, &bw, &bo, m, k, n);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Execute `t1.58` STE Linear Backward (`dX = dOut @ W_q^T`, `dW = X^T @ dOut`) zero-copy on caller `stream`.
///
/// # Safety
/// Device pointers must be valid f32 buffers for `[M,N]`, `[M,K]`, `[K,N]`, `[M,K]`, `[K,N]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_t158_linear_bwd(
    dout_f32: u64,
    x_f32: u64,
    wq_f32: u64,
    dx_f32: u64,
    dw_f32: u64,
    m: u32,
    k: u32,
    n: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdo = unsafe { s.borrow_device_ptr(dout_f32, (m as usize) * (n as usize) * 4) };
        let bx = unsafe { s.borrow_device_ptr(x_f32, (m as usize) * (k as usize) * 4) };
        let bw = unsafe { s.borrow_device_ptr(wq_f32, (k as usize) * (n as usize) * 4) };
        let bdx = unsafe { s.borrow_device_ptr(dx_f32, (m as usize) * (k as usize) * 4) };
        let bdw = unsafe { s.borrow_device_ptr(dw_f32, (k as usize) * (n as usize) * 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        // dX [M, K] = dOut [M, N] @ W_q^T [N, K] (flags=2 -> trans_b)
        let r1 = st.kernels.gemm_ext_f32(&bdo, &bw, &bdx, 0, m, n, k, 2);
        // dW [K, N] = X^T [K, M] @ dOut [M, N] (flags=1 -> trans_a)
        let r2 = r1.and_then(|()| st.kernels.gemm_ext_f32(&bx, &bdo, &bdw, 0, k, m, n, 1));
        st.kernels.set_active_stream(prev);
        r2.map_err(|e| e.to_string())
    })
}

/// Execute Strata's M14 Crown Jewel zero-padding CSR `Jagged + t1.58 TwoBitFast + mma.sync` MoE
/// kernel zero-copy on caller `stream`!
///
/// # Safety
/// All device pointers must be valid GPU allocations sized for `total_routed`, `num_experts+1`,
/// `num_experts * (d_in/4) * d_out`, and `total_routed * d_out * 4`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_jagged_t158_moe_fwd(
    x_half: u64,
    offsets_u32: u64,
    w_twobit: u64,
    out_f32: u64,
    total_routed: u32,
    d_in: u32,
    d_out: u32,
    max_expert_tokens: u32,
    num_experts: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx =
            unsafe { s.borrow_device_ptr(x_half, (total_routed as usize) * (d_in as usize) * 2) };
        let boff = unsafe { s.borrow_device_ptr(offsets_u32, ((num_experts + 1) as usize) * 4) };
        let bw = unsafe {
            s.borrow_device_ptr(
                w_twobit,
                (num_experts as usize) * ((d_in / 4) as usize) * (d_out as usize),
            )
        };
        let bo =
            unsafe { s.borrow_device_ptr(out_f32, (total_routed as usize) * (d_out as usize) * 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.jagged_t158_tc_async(
            &bx,
            &boff,
            &bw,
            &bo,
            d_in,
            d_out,
            max_expert_tokens,
            num_experts,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Execute Strata's M14 SRAM-Tiled FlashAttention-2 Forward (`0 O(T^2)` HBM, saves `O(T)` `lse`)
/// zero-copy on caller `stream`!
///
/// # Safety
/// `q`, `k`, `v`, `out` must be valid `[B, H, T, D]` f32 GPU pointers; `lse` valid `[B, H, T]` f32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_flash_attn_fwd(
    q: u64,
    k: u64,
    v: u64,
    out: u64,
    lse: u64,
    batch: u32,
    seq: u32,
    heads: u32,
    hdim: u32,
    scale: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let qkv_bytes = (batch as usize) * (heads as usize) * (seq as usize) * (hdim as usize) * 4;
        let lse_bytes = (batch as usize) * (heads as usize) * (seq as usize) * 4;
        let bq = unsafe { s.borrow_device_ptr(q, qkv_bytes) };
        let bk = unsafe { s.borrow_device_ptr(k, qkv_bytes) };
        let bv = unsafe { s.borrow_device_ptr(v, qkv_bytes) };
        let bo = unsafe { s.borrow_device_ptr(out, qkv_bytes) };
        let bl = unsafe { s.borrow_device_ptr(lse, lse_bytes) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .flash_attn_fwd_async(&bq, &bk, &bv, &bo, &bl, batch, seq, heads, hdim, scale);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Execute Strata's M14 SRAM-Tiled FlashAttention-2 LSE-Recomputed Backward (`0 O(T^2)` HBM)
/// zero-copy on caller `stream`!
///
/// # Safety
/// All tensor pointers must be valid `[B, H, T, D]` (and `lse` `[B, H, T]`) f32 GPU buffers;
/// `dk` and `dv` must be zero-initialized before launch (or zeroed by caller).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_flash_attn_bwd(
    q: u64,
    k: u64,
    v: u64,
    out: u64,
    dout: u64,
    lse: u64,
    dq: u64,
    dk: u64,
    dv: u64,
    batch: u32,
    seq: u32,
    heads: u32,
    hdim: u32,
    scale: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let qkv_bytes = (batch as usize) * (heads as usize) * (seq as usize) * (hdim as usize) * 4;
        let lse_bytes = (batch as usize) * (heads as usize) * (seq as usize) * 4;
        let qkv_elems = (batch as usize) * (heads as usize) * (seq as usize) * (hdim as usize);
        let bq = unsafe { s.borrow_device_ptr(q, qkv_bytes) };
        let bk = unsafe { s.borrow_device_ptr(k, qkv_bytes) };
        let bv = unsafe { s.borrow_device_ptr(v, qkv_bytes) };
        let bo = unsafe { s.borrow_device_ptr(out, qkv_bytes) };
        let bdo = unsafe { s.borrow_device_ptr(dout, qkv_bytes) };
        let bl = unsafe { s.borrow_device_ptr(lse, lse_bytes) };
        let bdq = unsafe { s.borrow_device_ptr(dq, qkv_bytes) };
        let bdk = unsafe { s.borrow_device_ptr(dk, qkv_bytes) };
        let bdv = unsafe { s.borrow_device_ptr(dv, qkv_bytes) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        // Zero dk & dv asynchronously on `stream` before atomic accumulation in flash_attn_bwd.
        let r0 = st
            .kernels
            .fill_f32(&bdk, 0.0, qkv_elems as u32)
            .and_then(|()| st.kernels.fill_f32(&bdv, 0.0, qkv_elems as u32))
            .and_then(|()| {
                st.kernels.flash_attn_bwd_async(
                    &bq, &bk, &bv, &bo, &bdo, &bl, &bdq, &bdk, &bdv, batch, seq, heads, hdim, scale,
                )
            });
        st.kernels.set_active_stream(prev);
        r0.map_err(|e| e.to_string())
    })
}

/// Execute Strata's M27 Tensor Core FlashAttention-2 Forward (`D=64` or `D=128`, FP16 on `sm_75`,
/// BF16 on `sm_80+`, GQA, causal, sliding-window, `[B,H,T,D]` or `[B,T,H,D]`) zero-copy on `stream`.
///
/// # Safety
/// `q`, `k`, `v`, `out` must be valid half-precision GPU pointers; `lse` valid `[B, H_q, T]` f32.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_flash_attn_tc_fwd(
    q_half: u64,
    k_half: u64,
    v_half: u64,
    out_half: u64,
    lse_f32: u64,
    batch: u32,
    seq: u32,
    heads_q: u32,
    heads_kv: u32,
    hdim: u32,
    scale: f32,
    causal: u32,
    window: u32,
    layout_bthd: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let q_bytes = (batch as usize) * (heads_q as usize) * (seq as usize) * (hdim as usize) * 2;
        let kv_bytes =
            (batch as usize) * (heads_kv as usize) * (seq as usize) * (hdim as usize) * 2;
        let lse_bytes = (batch as usize) * (heads_q as usize) * (seq as usize) * 4;
        let bq = unsafe { s.borrow_device_ptr(q_half, q_bytes) };
        let bk = unsafe { s.borrow_device_ptr(k_half, kv_bytes) };
        let bv = unsafe { s.borrow_device_ptr(v_half, kv_bytes) };
        let bo = unsafe { s.borrow_device_ptr(out_half, q_bytes) };
        let bl = unsafe { s.borrow_device_ptr(lse_f32, lse_bytes) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.flash_attn_tc_fwd_async(
            &bq,
            &bk,
            &bv,
            &bo,
            &bl,
            batch,
            seq,
            heads_q,
            heads_kv,
            hdim,
            scale,
            causal != 0,
            window,
            layout_bthd != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Execute Strata's M27 Tensor Core FlashAttention-2 Backward (`D=64` or `D=128`, 5x TC MMA, GQA,
/// causal, sliding-window, `[B,H,T,D]` or `[B,T,H,D]`) zero-copy on `stream`.
/// Writes FP32 gradients into `dq_f32`, `dk_f32`, `dv_f32`.
///
/// # Safety
/// All half and FP32 GPU pointers must be valid for their declared shapes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_flash_attn_tc_bwd(
    q_half: u64,
    k_half: u64,
    v_half: u64,
    out_half: u64,
    dout_half: u64,
    lse_f32: u64,
    drow_f32: u64,
    dq_f32: u64,
    dk_f32: u64,
    dv_f32: u64,
    batch: u32,
    seq: u32,
    heads_q: u32,
    heads_kv: u32,
    hdim: u32,
    scale: f32,
    causal: u32,
    window: u32,
    layout_bthd: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let q_bytes = (batch as usize) * (heads_q as usize) * (seq as usize) * (hdim as usize) * 2;
        let kv_bytes =
            (batch as usize) * (heads_kv as usize) * (seq as usize) * (hdim as usize) * 2;
        let lse_bytes = (batch as usize) * (heads_q as usize) * (seq as usize) * 4;
        let bq = unsafe { s.borrow_device_ptr(q_half, q_bytes) };
        let bk = unsafe { s.borrow_device_ptr(k_half, kv_bytes) };
        let bv = unsafe { s.borrow_device_ptr(v_half, kv_bytes) };
        let bo = unsafe { s.borrow_device_ptr(out_half, q_bytes) };
        let bdo = unsafe { s.borrow_device_ptr(dout_half, q_bytes) };
        let bl = unsafe { s.borrow_device_ptr(lse_f32, lse_bytes) };
        let bdrow = unsafe { s.borrow_device_ptr(drow_f32, lse_bytes) };
        let bdq = unsafe { s.borrow_device_ptr(dq_f32, q_bytes * 2) };
        let bdk = unsafe { s.borrow_device_ptr(dk_f32, kv_bytes * 2) };
        let bdv = unsafe { s.borrow_device_ptr(dv_f32, kv_bytes * 2) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.flash_attn_tc_bwd_async(
            &bq,
            &bk,
            &bv,
            &bo,
            &bdo,
            &bl,
            &bdrow,
            &bdq,
            &bdk,
            &bdv,
            batch,
            seq,
            heads_q,
            heads_kv,
            hdim,
            scale,
            causal != 0,
            window,
            layout_bthd != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Pack `[num_experts, d_in, d_out]` `i8` ternary trits (`-1, 0, +1`) into M28 Tile-Blocked
/// `<1.58 bpw` `BitcosSparse` arrays (`nz_masks`, `tile_offsets`, `sign_words`).
///
/// # Safety
/// Caller buffers must have sufficient capacity: `out_nz` (`E*(d_in/32)*(d_out/64)*64` u32s),
/// `out_tile_off` (`E*(d_in/32)*(d_out/64)+1` u32s), `out_signs` (`max_sign_words` u32s).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_pack_bitcos_blocked(
    trits_i8: *const i8,
    num_experts: u32,
    d_in: u32,
    d_out: u32,
    out_nz: *mut u32,
    out_tile_off: *mut u32,
    out_signs: *mut u32,
    max_sign_words: usize,
    out_sign_words_written: *mut usize,
) -> i32 {
    clear_error();
    if trits_i8.is_null()
        || out_nz.is_null()
        || out_tile_off.is_null()
        || out_signs.is_null()
        || out_sign_words_written.is_null()
    {
        return set_error("null pointer passed to strata_py_pack_bitcos_blocked");
    }
    let total = (num_experts as usize) * (d_in as usize) * (d_out as usize);
    let trits = unsafe { std::slice::from_raw_parts(trits_i8, total) };
    let packed = match BitcosBlockedMoE::pack_from_trits(
        trits,
        num_experts as usize,
        d_in as usize,
        d_out as usize,
    ) {
        Ok(p) => p,
        Err(e) => return set_error(e.to_string()),
    };
    if packed.sign_words.len() > max_sign_words {
        return set_error(format!(
            "sign_words buffer too small: need {}, got {max_sign_words}",
            packed.sign_words.len()
        ));
    }
    unsafe {
        ptr::copy_nonoverlapping(packed.nz_masks.as_ptr(), out_nz, packed.nz_masks.len());
        ptr::copy_nonoverlapping(
            packed.tile_offsets.as_ptr(),
            out_tile_off,
            packed.tile_offsets.len(),
        );
        ptr::copy_nonoverlapping(
            packed.sign_words.as_ptr(),
            out_signs,
            packed.sign_words.len(),
        );
        *out_sign_words_written = packed.sign_words.len();
    }
    0
}

/// Execute M28 Sub-1.58-Bit `BitcosSparse + Jagged CSR + mma.sync` MoE Forward zero-copy on `stream`.
///
/// # Safety
/// All GPU pointers must be valid for their declared shapes and `stream` valid or 0.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_jagged_bitcos_moe_fwd(
    x_half: u64,
    offsets_u32: u64,
    nz_masks_u32: u64,
    tile_offsets_u32: u64,
    sign_words_u32: u64,
    out_f32: u64,
    total_routed: u32,
    d_in: u32,
    d_out: u32,
    max_expert_tokens: u32,
    num_experts: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let num_tiles = (num_experts as usize) * ((d_in / 32) as usize) * ((d_out / 64) as usize);
        let bx =
            unsafe { s.borrow_device_ptr(x_half, (total_routed as usize) * (d_in as usize) * 2) };
        let boff = unsafe { s.borrow_device_ptr(offsets_u32, ((num_experts + 1) as usize) * 4) };
        let bnz = unsafe { s.borrow_device_ptr(nz_masks_u32, num_tiles * 64 * 4) };
        let bto = unsafe { s.borrow_device_ptr(tile_offsets_u32, (num_tiles + 1) * 4) };
        let bsgn = unsafe { s.borrow_device_ptr(sign_words_u32, num_tiles * 65 * 4) };
        let bo =
            unsafe { s.borrow_device_ptr(out_f32, (total_routed as usize) * (d_out as usize) * 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.jagged_bitcos_tc_async(
            &bx,
            &boff,
            &bnz,
            &bto,
            &bsgn,
            &bo,
            d_in,
            d_out,
            max_expert_tokens,
            num_experts,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Execute M28 Sub-1.58-Bit `BitcosSparse` Jagged MoE STE Backward (`dX` + optional `dW`) on `stream`.
///
/// # Safety
/// All GPU pointers must be valid for their declared shapes (`dw_f32` may be 0 to skip `dW`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_jagged_bitcos_moe_bwd(
    x_f32: u64,
    dy_f32: u64,
    dy_half: u64,
    offsets_u32: u64,
    nz_masks_u32: u64,
    tile_offsets_u32: u64,
    sign_words_u32: u64,
    dx_f32: u64,
    dw_f32: u64,
    total_routed: u32,
    d_in: u32,
    d_out: u32,
    max_expert_tokens: u32,
    num_experts: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let num_tiles = (num_experts as usize) * ((d_in / 32) as usize) * ((d_out / 64) as usize);
        let bdyh =
            unsafe { s.borrow_device_ptr(dy_half, (total_routed as usize) * (d_out as usize) * 2) };
        let boff = unsafe { s.borrow_device_ptr(offsets_u32, ((num_experts + 1) as usize) * 4) };
        let bnz = unsafe { s.borrow_device_ptr(nz_masks_u32, num_tiles * 64 * 4) };
        let bto = unsafe { s.borrow_device_ptr(tile_offsets_u32, (num_tiles + 1) * 4) };
        let bsgn = unsafe { s.borrow_device_ptr(sign_words_u32, num_tiles * 65 * 4) };
        let bdx =
            unsafe { s.borrow_device_ptr(dx_f32, (total_routed as usize) * (d_in as usize) * 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let mut res = st.kernels.jagged_bitcos_bwd_dx_async(
            &bdyh,
            &boff,
            &bnz,
            &bto,
            &bsgn,
            &bdx,
            d_in,
            d_out,
            max_expert_tokens,
            num_experts,
        );
        if res.is_ok() && dw_f32 != 0 && x_f32 != 0 && dy_f32 != 0 {
            let bx = unsafe {
                s.borrow_device_ptr(x_f32, (total_routed as usize) * (d_in as usize) * 4)
            };
            let bdy = unsafe {
                s.borrow_device_ptr(dy_f32, (total_routed as usize) * (d_out as usize) * 4)
            };
            let bdw = unsafe {
                s.borrow_device_ptr(
                    dw_f32,
                    (num_experts as usize) * (d_in as usize) * (d_out as usize) * 4,
                )
            };
            res = st
                .kernels
                .grouped_mm_grad_w(&bx, &bdy, &boff, &bdw, d_in, d_out, num_experts);
        }
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Execute M28 Fused SRAM Chunked Gated Linear Recurrence Forward (`C=32, D=64`) zero-copy on `stream`.
///
/// # Safety
/// `q`, `k`, `v`, `y` are `[B, H, T, 64]` f32; `g` is `[B, H, T]` f32; `h0`/`h_final` optional `[B,H,64,64]` f32 (or 0);
/// `h_chunks` optional `[B, H, ceil(T/32), 64, 64]` f32 (or 0).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_gated_recurrence_fwd(
    q_f32: u64,
    k_f32: u64,
    v_f32: u64,
    g_f32: u64,
    h0_f32: u64,
    y_f32: u64,
    h_chunks_f32: u64,
    h_final_f32: u64,
    batch: u32,
    heads: u32,
    seq: u32,
    hdim: u32,
    use_tc: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let q_bytes = (batch as usize) * (heads as usize) * (seq as usize) * (hdim as usize) * 4;
        let g_bytes = (batch as usize) * (heads as usize) * (seq as usize) * 4;
        let bq = unsafe { s.borrow_device_ptr(q_f32, q_bytes) };
        let bk = unsafe { s.borrow_device_ptr(k_f32, q_bytes) };
        let bv = unsafe { s.borrow_device_ptr(v_f32, q_bytes) };
        let bg = unsafe { s.borrow_device_ptr(g_f32, g_bytes) };
        let by = unsafe { s.borrow_device_ptr(y_f32, q_bytes) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.gated_recurrence_fwd_async(
            &bq,
            &bk,
            &bv,
            &bg,
            h0_f32,
            &by,
            h_chunks_f32,
            h_final_f32,
            batch,
            heads,
            seq,
            hdim,
            use_tc != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Execute M28 Fused SRAM Chunked Gated Linear Recurrence Exact Recomputed Backward (`C=32, D=64`) zero-copy.
///
/// # Safety
/// All required buffers must be valid f32 GPU pointers; `dh_final_f32` and `dh0_f32` may be 0.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_gated_recurrence_bwd(
    q_f32: u64,
    k_f32: u64,
    v_f32: u64,
    g_f32: u64,
    h_chunks_f32: u64,
    dy_f32: u64,
    dh_final_f32: u64,
    dq_f32: u64,
    dk_f32: u64,
    dv_f32: u64,
    dg_f32: u64,
    dh0_f32: u64,
    batch: u32,
    heads: u32,
    seq: u32,
    hdim: u32,
    use_tc: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let q_bytes = (batch as usize) * (heads as usize) * (seq as usize) * (hdim as usize) * 4;
        let g_bytes = (batch as usize) * (heads as usize) * (seq as usize) * 4;
        let chunks = seq.div_ceil(32) as usize;
        let hc_bytes =
            (batch as usize) * (heads as usize) * chunks * (hdim as usize) * (hdim as usize) * 4;
        let bq = unsafe { s.borrow_device_ptr(q_f32, q_bytes) };
        let bk = unsafe { s.borrow_device_ptr(k_f32, q_bytes) };
        let bv = unsafe { s.borrow_device_ptr(v_f32, q_bytes) };
        let bg = unsafe { s.borrow_device_ptr(g_f32, g_bytes) };
        let bhc = unsafe { s.borrow_device_ptr(h_chunks_f32, hc_bytes) };
        let bdy = unsafe { s.borrow_device_ptr(dy_f32, q_bytes) };
        let bdq = unsafe { s.borrow_device_ptr(dq_f32, q_bytes) };
        let bdk = unsafe { s.borrow_device_ptr(dk_f32, q_bytes) };
        let bdv = unsafe { s.borrow_device_ptr(dv_f32, q_bytes) };
        let bdg = unsafe { s.borrow_device_ptr(dg_f32, g_bytes) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.gated_recurrence_bwd_async(
            &bq,
            &bk,
            &bv,
            &bg,
            &bhc,
            &bdy,
            dh_final_f32,
            &bdq,
            &bdk,
            &bdv,
            &bdg,
            dh0_f32,
            batch,
            heads,
            seq,
            hdim,
            use_tc != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Execute M29 Split-K + Pipelined Tensor Core GEMM + Fused Register Epilogue zero-copy on `stream`.
///
/// # Safety
/// All required GPU pointers must be valid for their declared shapes (`bias_f32`, `res_f32`, and
/// `partial_f32` may be 0 when unused).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_gemm_tc_splitk(
    a_half: u64,
    b_half: u64,
    bias_f32: u64,
    res_f32: u64,
    partial_f32: u64,
    out_f32: u64,
    m: u32,
    k: u32,
    n: u32,
    split_k: u32,
    epilogue_mode: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let ba = unsafe { s.borrow_device_ptr(a_half, (m as usize) * (k as usize) * 2) };
        let bb = unsafe { s.borrow_device_ptr(b_half, (k as usize) * (n as usize) * 2) };
        let bo = unsafe { s.borrow_device_ptr(out_f32, (m as usize) * (n as usize) * 4) };
        let bp = if split_k > 1 && partial_f32 != 0 {
            Some(unsafe {
                s.borrow_device_ptr(
                    partial_f32,
                    (split_k as usize) * (m as usize) * (n as usize) * 4,
                )
            })
        } else {
            None
        };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.gemm_tc_splitk_async(
            &ba,
            &bb,
            bias_f32,
            res_f32,
            bp.as_ref(),
            &bo,
            m,
            k,
            n,
            split_k,
            epilogue_mode,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Execute M29 Dual-Projection Fused `SwiGLU` TC GEMM (`silu(X@W_gate)*(X@W_up)`) zero-copy on `stream`.
///
/// # Safety
/// All GPU pointers must be valid for `[M, K]`, `[K, H]`, `[K, H]` half and `[M, H]` f32.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_fused_swiglu_tc(
    x_half: u64,
    w_gate_half: u64,
    w_up_half: u64,
    out_f32: u64,
    m: u32,
    k: u32,
    h: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x_half, (m as usize) * (k as usize) * 2) };
        let bwg = unsafe { s.borrow_device_ptr(w_gate_half, (k as usize) * (h as usize) * 2) };
        let bwu = unsafe { s.borrow_device_ptr(w_up_half, (k as usize) * (h as usize) * 2) };
        let bo = unsafe { s.borrow_device_ptr(out_f32, (m as usize) * (h as usize) * 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .fused_swiglu_tc_async(&bx, &bwg, &bwu, &bo, m, k, h);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Execute M29 High-AI `128x128x32` Tensor Core GEMM (with optional fused SiLU) zero-copy on `stream`.
///
/// # Safety
/// All GPU pointers must be valid for `[M, K]`, `[K, N]` half and `[M, N]` f32.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_gemm_tc_128x128(
    a_half: u64,
    b_half: u64,
    out_f32: u64,
    m: u32,
    k: u32,
    n: u32,
    apply_silu: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let ba = unsafe { s.borrow_device_ptr(a_half, (m as usize) * (k as usize) * 2) };
        let bb = unsafe { s.borrow_device_ptr(b_half, (k as usize) * (n as usize) * 2) };
        let bo = unsafe { s.borrow_device_ptr(out_f32, (m as usize) * (n as usize) * 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .gemm_tc_128x128_async(&ba, &bb, &bo, m, k, n, apply_silu != 0);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Compile arbitrary Strata `.str` source code (parse -> typecheck -> lower -> verify -> M18
/// arbitrary-DAG PTX fusion -> JIT-load) and write an opaque module handle to `out_handle`.
///
/// # Safety
/// `src_utf8` must be valid for `src_len` readable UTF-8 bytes and `out_handle` non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_compile_str(
    src_utf8: *const c_char,
    src_len: usize,
    out_handle: *mut u64,
) -> i32 {
    if src_utf8.is_null() || out_handle.is_null() {
        return set_error("src_utf8 or out_handle is null");
    }
    // SAFETY: Caller guarantees `src_utf8` is valid for `src_len` bytes.
    let raw_bytes = unsafe { std::slice::from_raw_parts(src_utf8.cast::<u8>(), src_len) };
    let Ok(src_str) = std::str::from_utf8(raw_bytes) else {
        return set_error("Strata source is not valid UTF-8");
    };
    with_state(|st| {
        let roots = default_std_roots();
        let root_refs: Vec<&Path> = roots.iter().map(PathBuf::as_path).collect();
        let ast = parse_with_imports(src_str, &root_refs).map_err(|diags| {
            diags
                .iter()
                .map(|d| d.render("<strata_py>", src_str, false))
                .collect::<Vec<_>>()
                .join("\n")
        })?;
        let typed = check_program(&ast).map_err(|diags| {
            diags
                .iter()
                .map(|d| d.render("<strata_py>", src_str, false))
                .collect::<Vec<_>>()
                .join("\n")
        })?;
        let module = lower_program(&typed).map_err(|e| format!("IR lowering failed: {e}"))?;
        let fused = CompiledFusedModule::compile(st.session(), &module, st.kernels.target)
            .map_err(|e| format!("GPU fusion compile failed: {e}"))?;
        let handle = st.next_handle;
        st.next_handle += 1;
        st.modules
            .insert(handle, CompiledStrModule { module, fused });
        // SAFETY: `out_handle` checked non-null above.
        unsafe { *out_handle = handle };
        Ok(())
    })
}

/// Execute a compiled `.str` function (`handle`) zero-copy on raw GPU f32 `CUdeviceptr` inputs
/// and write the f32 output directly into `out_ptr` on caller `stream`.
///
/// # Safety
/// `fn_name` must be a valid NUL-terminated C string; `in_ptrs` and `in_ranks` must hold
/// `num_inputs` entries; `in_shapes_flat` must hold `sum(in_ranks)` entries; all device pointers
/// must be valid GPU allocations on the active context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_run_compiled_f32(
    handle: u64,
    fn_name: *const c_char,
    num_inputs: usize,
    in_ptrs: *const u64,
    in_ranks: *const usize,
    in_shapes_flat: *const usize,
    out_ptr: u64,
    out_len: usize,
    stream: u64,
) -> i32 {
    if fn_name.is_null() {
        return set_error("fn_name is null");
    }
    let Ok(name_str) = (unsafe { CStr::from_ptr(fn_name) }).to_str() else {
        return set_error("fn_name is not valid UTF-8");
    };
    if num_inputs > 0 && (in_ptrs.is_null() || in_ranks.is_null() || in_shapes_flat.is_null()) {
        return set_error("input pointer/shape arrays are null");
    }
    let mut inputs = Vec::with_capacity(num_inputs);
    if num_inputs > 0 {
        let ptrs = unsafe { std::slice::from_raw_parts(in_ptrs, num_inputs) };
        let ranks = unsafe { std::slice::from_raw_parts(in_ranks, num_inputs) };
        let total_dims: usize = ranks.iter().sum();
        let flat = unsafe { std::slice::from_raw_parts(in_shapes_flat, total_dims) };
        let mut cursor = 0_usize;
        for (&p, &r) in ptrs.iter().zip(ranks) {
            let shape = flat[cursor..cursor + r].to_vec();
            cursor += r;
            inputs.push((p, shape));
        }
    }
    with_state(|st| {
        let compiled = st
            .modules
            .get(&handle)
            .ok_or_else(|| format!("unknown compiled module handle {handle}"))?;
        // SAFETY: Caller guarantees all GPU pointers & `stream` are valid.
        unsafe {
            run_compiled_f32_zero_copy(
                &st.kernels,
                Some(&compiled.fused),
                &compiled.module,
                name_str,
                &inputs,
                out_ptr,
                out_len,
                raw_stream(stream),
            )
        }
        .map(|_| ())
        .map_err(|e| e.to_string())
    })
}

/// Free a previously compiled `.str` module handle returned by `strata_py_compile_str`.
#[unsafe(no_mangle)]
pub extern "C" fn strata_py_free_module(handle: u64) -> i32 {
    with_state(|st| {
        st.modules
            .remove(&handle)
            .ok_or_else(|| format!("unknown module handle {handle}"))?;
        Ok(())
    })
}

/// Execute M29 Tensor Core `mma.sync` Grouped MoE Weight Gradient `dW[e] = X_e^T @ dY_e` zero-copy.
///
/// # Safety
/// `x_half` (`[T_total, D_in]` f16/bf16), `dy_half` (`[T_total, D_out]` f16/bf16), `offsets_u32`
/// (`[E+1]` u32), and `dw_f32` (`[E, D_in, D_out]` f32) must be valid GPU pointers on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_grouped_mm_grad_w_tc(
    x_half: u64,
    dy_half: u64,
    offsets_u32: u64,
    dw_f32: u64,
    total_routed: u32,
    d_in: u32,
    d_out: u32,
    num_experts: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx =
            unsafe { s.borrow_device_ptr(x_half, (total_routed as usize) * (d_in as usize) * 2) };
        let bdy =
            unsafe { s.borrow_device_ptr(dy_half, (total_routed as usize) * (d_out as usize) * 2) };
        let boff = unsafe { s.borrow_device_ptr(offsets_u32, (num_experts as usize + 1) * 4) };
        let bdw = unsafe {
            s.borrow_device_ptr(
                dw_f32,
                (num_experts as usize) * (d_in as usize) * (d_out as usize) * 4,
            )
        };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res =
            st.kernels
                .grouped_mm_grad_w_tc_async(&bx, &bdy, &boff, &bdw, d_in, d_out, num_experts);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Execute Strata's fused single-kernel PTX AdamW update zero-copy on GPU pointers (`f32`).
///
/// # Safety
/// `w_f32`, `g_f32`, `m_f32`, and `v_f32` must each point to `num_elems` valid `f32` elements on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_adamw_step(
    w_f32: u64,
    g_f32: u64,
    m_f32: u64,
    v_f32: u64,
    num_elems: u32,
    lr: f32,
    wd: f32,
    step: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bytes = (num_elems as usize) * 4;
        let bw = unsafe { s.borrow_device_ptr(w_f32, bytes) };
        let bg = unsafe { s.borrow_device_ptr(g_f32, bytes) };
        let bm = unsafe { s.borrow_device_ptr(m_f32, bytes) };
        let bv = unsafe { s.borrow_device_ptr(v_f32, bytes) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .adamw_step(&bw, &bg, &bm, &bv, num_elems, lr, wd, step);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

pub(crate) fn write_c_string_buf(
    text: &str,
    buf: *mut c_char,
    buf_len: usize,
) -> Result<(), String> {
    if buf.is_null() || buf_len == 0 {
        return Err("output buffer is null or zero-length".to_owned());
    }
    let bytes = text.as_bytes();
    let copy_len = bytes.len().min(buf_len - 1);
    // SAFETY: Caller guarantees `buf` is writable for `buf_len` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), copy_len);
        *buf.add(copy_len) = 0;
    }
    Ok(())
}

/// Probe live physical GPU attributes & empirical HBM/L2/FP32/TC ceilings into JSON `out_buf`.
///
/// # Safety
/// `out_buf` must be writable for `out_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_hw_probe_json(
    force_reprobe: u32,
    out_buf: *mut c_char,
    out_len: usize,
) -> i32 {
    with_state(|st| {
        let cache = PathBuf::from(".strata-cache/hw_profile.json");
        let prof =
            strata_runtime::hw_probe::probe_live_hardware(st.session(), &cache, force_reprobe != 0)
                .map_err(|e| e.to_string())?;
        write_c_string_buf(&prof.to_json(), out_buf, out_len)
    })
}

/// Run the live wave-quantized evolutionary superoptimizer for TC GEMM `(m, k, n)` and write
/// the JSON winning schedule summary into `out_buf`.
///
/// # Safety
/// `out_buf` must be writable for `out_len` bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_superopt_tc_gemm_json(
    m: u32,
    k: u32,
    n: u32,
    budget_ms: u32,
    force_retune: u32,
    out_buf: *mut c_char,
    out_len: usize,
) -> i32 {
    with_state(|st| {
        let hw_cache = PathBuf::from(".strata-cache/hw_profile.json");
        let so_cache = PathBuf::from(".strata-cache/superopt_schedules.json");
        let hw = strata_runtime::hw_probe::probe_live_hardware(st.session(), &hw_cache, false)
            .map_err(|e| e.to_string())?;
        let rep = strata_runtime::superopt_runner::superopt_tc_gemm(
            st.session(),
            &hw,
            &so_cache,
            m,
            k,
            n,
            u64::from(budget_ms.max(250)),
            20,
            force_retune != 0,
        )
        .map_err(|e| e.to_string())?;
        let w = &rep.winner;
        let json = format!(
            "{{\"kernel\":\"tc_gemm\",\"shape\":[{},{},{}],\"winner\":\"{}\",\"measured_us\":{:.2},\"achieved_tflops\":{:.2},\"registers_used\":{},\"ctas_per_sm\":{},\"wave_efficiency\":{:.3},\"cache_hit\":{},\"generations\":{},\"candidates_evaluated\":{},\"candidates_pruned_spill\":{}}}",
            m,
            k,
            n,
            w.winner.label(),
            w.measured_us,
            w.achieved_tflops,
            w.registers_used,
            w.ctas_per_sm,
            w.wave_efficiency,
            rep.cache_hit,
            rep.generations_run,
            rep.candidates_evaluated,
            rep.candidates_pruned_spill,
        );
        write_c_string_buf(&json, out_buf, out_len)
    })
}

/// Solve the live VRAM-budgeted execution plan for DINOv3 ViT-B/16 using real `cuMemGetInfo_v2`
/// free VRAM and write JSON into `out_buf`.
///
/// # Safety
/// `out_buf` must be writable for `out_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_plan_vram_dinov3_json(
    target_global_batch: u32,
    safety_fraction: f32,
    out_buf: *mut c_char,
    out_len: usize,
) -> i32 {
    with_state(|st| {
        let (free_vram, _total) = strata_runtime::hw_probe::query_live_vram_bytes(st.session())
            .map_err(|e| e.to_string())?;
        let spec = strata_opt::ModelMemorySpec::dinov3_vit_b16(target_global_batch.max(1));
        let plan = strata_opt::plan_vram_execution(&spec, free_vram, f64::from(safety_fraction))?;
        write_c_string_buf(&plan.to_json(), out_buf, out_len)
    })
}

/// Compile arbitrary Strata `.str` source code with explicit Milestone 39 Tensor-Core fusion
/// (`force_tc != 0` synthesizes `ldmatrix.x4` + `mma.sync` kernels using live `SiliconSpec`).
///
/// # Safety
/// `src_utf8` must be valid for `src_len` readable UTF-8 bytes and `out_handle` non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_compile_str_tc(
    src_utf8: *const c_char,
    src_len: usize,
    force_tc: u32,
    out_handle: *mut u64,
) -> i32 {
    if src_utf8.is_null() || out_handle.is_null() {
        return set_error("src_utf8 or out_handle is null");
    }
    let raw_bytes = unsafe { std::slice::from_raw_parts(src_utf8.cast::<u8>(), src_len) };
    let Ok(src_str) = std::str::from_utf8(raw_bytes) else {
        return set_error("Strata source is not valid UTF-8");
    };
    with_state(|st| {
        let roots = default_std_roots();
        let root_refs: Vec<&Path> = roots.iter().map(PathBuf::as_path).collect();
        let ast = parse_with_imports(src_str, &root_refs).map_err(|diags| {
            diags
                .iter()
                .map(|d| d.render("<strata_py>", src_str, false))
                .collect::<Vec<_>>()
                .join("\n")
        })?;
        let typed = check_program(&ast).map_err(|diags| {
            diags
                .iter()
                .map(|d| d.render("<strata_py>", src_str, false))
                .collect::<Vec<_>>()
                .join("\n")
        })?;
        let module = lower_program(&typed).map_err(|e| format!("IR lowering failed: {e}"))?;
        let fused = if force_tc != 0 {
            let silicon = strata_runtime::hw_probe::probe_live_hardware(
                st.session(),
                Path::new(".strata-cache/hw_profile.json"),
                false,
            )
            .ok()
            .map(|p| p.to_silicon_spec());
            CompiledFusedModule::compile_with_config(
                st.session(),
                &module,
                st.kernels.target,
                &TcFusionConfig::force_tc(silicon),
            )
            .map_err(|e| format!("GPU TC fusion compile failed: {e}"))?
        } else {
            CompiledFusedModule::compile(st.session(), &module, st.kernels.target)
                .map_err(|e| format!("GPU fusion compile failed: {e}"))?
        };
        let handle = st.next_handle;
        st.next_handle += 1;
        st.modules
            .insert(handle, CompiledStrModule { module, fused });
        unsafe { *out_handle = handle };
        Ok(())
    })
}

/// Compile a `.str` scalar-loss function through `strata-autodiff` (symbolic reverse-mode VJP +
/// optional `vram_cap` rematerialization) + M39 Tensor-Core fusion (`force_tc != 0`) into a
/// reusable zero-copy forward+backward handle (capable of hardware CUDA Graph replay).
///
/// # Safety
/// `src_utf8` (`src_len` B), `fn_name` (NUL-terminated), `wrt_indices` (`num_wrt` entries),
/// and `out_handle` must be valid pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_compile_autograd_str(
    src_utf8: *const c_char,
    src_len: usize,
    fn_name: *const c_char,
    wrt_indices: *const usize,
    num_wrt: usize,
    vram_cap_bytes: u64,
    force_tc: u32,
    out_handle: *mut u64,
) -> i32 {
    if src_utf8.is_null() || fn_name.is_null() || out_handle.is_null() {
        return set_error("src_utf8, fn_name, or out_handle is null");
    }
    if num_wrt > 0 && wrt_indices.is_null() {
        return set_error("wrt_indices is null");
    }
    let raw_bytes = unsafe { std::slice::from_raw_parts(src_utf8.cast::<u8>(), src_len) };
    let Ok(src_str) = std::str::from_utf8(raw_bytes) else {
        return set_error("Strata source is not valid UTF-8");
    };
    let Ok(name_str) = (unsafe { CStr::from_ptr(fn_name) }).to_str() else {
        return set_error("fn_name is not valid UTF-8");
    };
    let wrt: Vec<usize> = if num_wrt == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(wrt_indices, num_wrt) }.to_vec()
    };

    with_state(|st| {
        let roots = default_std_roots();
        let root_refs: Vec<&Path> = roots.iter().map(PathBuf::as_path).collect();
        let ast = parse_with_imports(src_str, &root_refs).map_err(|diags| {
            diags
                .iter()
                .map(|d| d.render("<strata_py>", src_str, false))
                .collect::<Vec<_>>()
                .join("\n")
        })?;
        let typed = check_program(&ast).map_err(|diags| {
            diags
                .iter()
                .map(|d| d.render("<strata_py>", src_str, false))
                .collect::<Vec<_>>()
                .join("\n")
        })?;
        let module = lower_program(&typed).map_err(|e| format!("IR lowering failed: {e}"))?;
        let vram_cap = if vram_cap_bytes > 0 {
            Some(vram_cap_bytes)
        } else {
            None
        };
        let compiled = CompiledZeroCopyAutograd::compile(
            st.session(),
            st.kernels.target,
            &module,
            name_str,
            &wrt,
            vram_cap,
            force_tc != 0,
        )
        .map_err(|e| format!("autograd compile failed: {e}"))?;
        let handle = st.next_handle;
        st.next_handle += 1;
        st.autograd_modules.insert(handle, compiled);
        unsafe { *out_handle = handle };
        Ok(())
    })
}

/// Execute a compiled `.str` autograd handle (`(loss, grad_0, ...)`) zero-copy on caller GPU pointers.
///
/// # Safety
/// All pointer/shape/length arrays and GPU `CUdeviceptr`s must be valid on the active CUDA context.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_run_compiled_autograd(
    handle: u64,
    num_inputs: usize,
    in_ptrs: *const u64,
    in_ranks: *const usize,
    in_shapes_flat: *const usize,
    num_outputs: usize,
    out_ptrs: *const u64,
    out_lens: *const usize,
    use_cuda_graph: u32,
    stream: u64,
) -> i32 {
    if num_inputs > 0 && (in_ptrs.is_null() || in_ranks.is_null() || in_shapes_flat.is_null()) {
        return set_error("input pointer/shape arrays are null");
    }
    if num_outputs > 0 && (out_ptrs.is_null() || out_lens.is_null()) {
        return set_error("output pointer/len arrays are null");
    }
    let mut inputs = Vec::with_capacity(num_inputs);
    if num_inputs > 0 {
        let ptrs = unsafe { std::slice::from_raw_parts(in_ptrs, num_inputs) };
        let ranks = unsafe { std::slice::from_raw_parts(in_ranks, num_inputs) };
        let total_dims: usize = ranks.iter().sum();
        let flat = unsafe { std::slice::from_raw_parts(in_shapes_flat, total_dims) };
        let mut cursor = 0_usize;
        for (&p, &r) in ptrs.iter().zip(ranks) {
            let shape = flat[cursor..cursor + r].to_vec();
            cursor += r;
            inputs.push((p, shape));
        }
    }
    let mut outputs = Vec::with_capacity(num_outputs);
    if num_outputs > 0 {
        let ptrs = unsafe { std::slice::from_raw_parts(out_ptrs, num_outputs) };
        let lens = unsafe { std::slice::from_raw_parts(out_lens, num_outputs) };
        for (&p, &l) in ptrs.iter().zip(lens) {
            outputs.push((p, l));
        }
    }

    with_state(|st| {
        let kernels = &*st.kernels;
        let compiled = st
            .autograd_modules
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown autograd module handle {handle}"))?;
        // SAFETY: Caller guarantees all GPU pointers & `stream` are valid.
        unsafe {
            compiled.run_zero_copy(
                kernels,
                &inputs,
                &outputs,
                use_cuda_graph != 0,
                raw_stream(stream),
            )
        }
        .map(|_| ())
        .map_err(|e| e.to_string())
    })
}

/// Write JSON compiler telemetry for a compiled autograd `.str` handle into `out_buf`.
///
/// # Safety
/// `out_buf` must be writable for `out_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_compiled_autograd_stats_json(
    handle: u64,
    out_buf: *mut c_char,
    out_len: usize,
) -> i32 {
    with_state(|st| {
        let c = st
            .autograd_modules
            .get(&handle)
            .ok_or_else(|| format!("unknown autograd module handle {handle}"))?;
        let top_slabs: Vec<String> = c
            .top_slab_bytes(10)
            .into_iter()
            .map(|b| b.to_string())
            .collect();
        let json = format!(
            "{{\"grad_fn\":\"{}\",\"tc_clusters\":{},\"elem_clusters\":{},\"reduce_clusters\":{},\"total_clusters\":{},\"remat_ops\":{},\"cuda_graph_nodes\":{},\"arena_slab_bytes\":{},\"top_slabs\":[{}]}}",
            c.grad_report.grad_fn_name,
            c.fused.total_tc_clusters(),
            c.fused.total_elem_clusters(),
            c.fused.total_reduce_clusters(),
            c.fused.total_clusters(),
            c.grad_report.rematerialized_count,
            c.cuda_graph_nodes(),
            c.arena_slab_bytes(),
            top_slabs.join(","),
        );
        write_c_string_buf(&json, out_buf, out_len)
    })
}

/// Free a compiled autograd module handle returned by `strata_py_compile_autograd_str`.
#[unsafe(no_mangle)]
pub extern "C" fn strata_py_free_autograd_module(handle: u64) -> i32 {
    with_state(|st| {
        st.autograd_modules
            .remove(&handle)
            .ok_or_else(|| format!("unknown autograd module handle {handle}"))?;
        Ok(())
    })
}

/// M41 Zero-Sync 3D-Grid Jagged CSR Dense TC MoE Backward `dX` (unpacks 2-bit `w_u8` into `w_t_half`
/// scratch if `w_u8 != 0`, then launches 1 single 3D-grid `jagged_dense_tc_async` — ZERO `.cpu()` sync!).
///
/// # Safety
/// All non-zero GPU pointers must be valid for their declared shapes on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_jagged_t158_moe_bwd_dx(
    dy_half: u64,
    offsets_u32: u64,
    w_twobit_u8: u64,
    w_t_half_scratch: u64,
    dx_f32: u64,
    d_in: u32,
    d_out: u32,
    max_expert_tokens: u32,
    num_experts: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdy = unsafe { s.borrow_device_ptr(dy_half, 1) };
        let boff = unsafe { s.borrow_device_ptr(offsets_u32, 4) };
        let bwt = unsafe { s.borrow_device_ptr(w_t_half_scratch, 2) };
        let bdx = unsafe { s.borrow_device_ptr(dx_f32, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = (|| -> Result<(), strata_runtime::RuntimeError> {
            if w_twobit_u8 != 0 {
                let bwu8 = unsafe { s.borrow_device_ptr(w_twobit_u8, 1) };
                st.kernels
                    .unpack_t158_twobit_to_half_t3d(&bwu8, &bwt, num_experts, d_in, d_out)?;
            }
            st.kernels.jagged_dense_tc_async(
                &bdy,
                &boff,
                &bwt,
                &bdx,
                d_out,
                d_in,
                max_expert_tokens,
                num_experts,
            )
        })();
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M41 Zero-Sync Chunked CE Online-LSE Update on `stream`.
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_chunked_ce_lse_update(
    z_f32: u64,
    targets_u32: u64,
    row_max: u64,
    row_sum: u64,
    tgt_logit: u64,
    n_tok: u32,
    chunk_v: u32,
    v0: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bz = unsafe { s.borrow_device_ptr(z_f32, 4) };
        let bt = unsafe { s.borrow_device_ptr(targets_u32, 4) };
        let bmax = unsafe { s.borrow_device_ptr(row_max, 4) };
        let bsum = unsafe { s.borrow_device_ptr(row_sum, 4) };
        let btl = unsafe { s.borrow_device_ptr(tgt_logit, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .chunked_ce_lse_update_async(&bz, &bt, &bmax, &bsum, &btl, n_tok, chunk_v, v0);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M41 Zero-Sync Chunked CE Finalize LSE + Mean Loss into GPU scalar `loss_out[0]`.
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_chunked_ce_finalize_mean(
    row_max: u64,
    row_sum: u64,
    tgt_logit: u64,
    lse_out: u64,
    loss_out: u64,
    n_tok: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bmax = unsafe { s.borrow_device_ptr(row_max, 4) };
        let bsum = unsafe { s.borrow_device_ptr(row_sum, 4) };
        let btl = unsafe { s.borrow_device_ptr(tgt_logit, 4) };
        let blse = unsafe { s.borrow_device_ptr(lse_out, 4) };
        let bloss = unsafe { s.borrow_device_ptr(loss_out, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .chunked_ce_finalize_mean_async(&bmax, &bsum, &btl, &blse, &bloss, n_tok);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M41 Zero-Div Zero-Sync 2D-Grid Chunked CE Backward -> FP16/BF16 `dZ_half`.
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_chunked_ce_grad_half_2d(
    z_f32: u64,
    lse: u64,
    targets_u32: u64,
    grad_loss_ptr: u64,
    dz_half_out: u64,
    n_tok: u32,
    chunk_v: u32,
    v0: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bz = unsafe { s.borrow_device_ptr(z_f32, 4) };
        let blse = unsafe { s.borrow_device_ptr(lse, 4) };
        let bt = unsafe { s.borrow_device_ptr(targets_u32, 4) };
        let bgl = unsafe { s.borrow_device_ptr(grad_loss_ptr, 4) };
        let bdz = unsafe { s.borrow_device_ptr(dz_half_out, 2) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .chunked_ce_grad_half_2d_async(&bz, &blse, &bt, &bgl, &bdz, n_tok, chunk_v, v0);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M41 Native PTX RMSNorm Forward (`x`, `gamma`, `y`, `rrms` FP32).
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_rmsnorm_fwd(
    x: u64,
    gamma: u64,
    y: u64,
    rrms: u64,
    rows: u32,
    dim: u32,
    eps: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 4) };
        let bg = unsafe { s.borrow_device_ptr(gamma, 4) };
        let by = unsafe { s.borrow_device_ptr(y, 4) };
        let br = unsafe { s.borrow_device_ptr(rrms, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.rmsnorm_fwd(&bx, &bg, &by, &br, rows, dim, eps);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M41 Native PTX RMSNorm Backward (`x`, `gamma`, `dy`, `rrms` -> `dx`, `dgamma` FP32).
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_rmsnorm_bwd(
    x: u64,
    gamma: u64,
    dy: u64,
    rrms: u64,
    dx: u64,
    dgamma: u64,
    rows: u32,
    dim: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 4) };
        let bg = unsafe { s.borrow_device_ptr(gamma, 4) };
        let bdy = unsafe { s.borrow_device_ptr(dy, 4) };
        let br = unsafe { s.borrow_device_ptr(rrms, 4) };
        let bdx = unsafe { s.borrow_device_ptr(dx, 4) };
        let bdg = unsafe { s.borrow_device_ptr(dgamma, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = (|| -> Result<(), strata_runtime::RuntimeError> {
            st.kernels.fill_f32(&bdg, 0.0, dim)?;
            st.kernels
                .rmsnorm_bwd(&bx, &bg, &bdy, &br, &bdx, &bdg, rows, dim)
        })();
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

// ============================================================================
// Milestone 45 — Hardware L2 Persistence & Block-Scaled FP8 (1x128 / 128x128)
// ============================================================================

/// M45 Query live hardware L2 persistence capabilities as JSON.
///
/// # Safety
/// `buf` must be writable for `buf_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_l2_persist_caps_json(buf: *mut c_char, buf_len: usize) -> i32 {
    with_state(|st| {
        let caps = strata_runtime::l2_persist::query_l2_persist_caps(st.session())
            .map_err(|e| e.to_string())?;
        let json = format!(
            "{{\"supported\": {}, \"l2_cache_bytes\": {}, \"max_persisting_l2_bytes\": {}, \"max_access_policy_window_bytes\": {}, \"recommended_budget_bytes\": {}}}",
            caps.is_supported(),
            caps.l2_cache_bytes,
            caps.max_persisting_l2_bytes,
            caps.max_access_policy_window_bytes,
            caps.recommended_budget_bytes()
        );
        if buf.is_null() || buf_len == 0 {
            return Err("null output buffer for L2 persist caps".to_owned());
        }
        let bytes = json.as_bytes();
        let n = bytes.len().min(buf_len - 1);
        // SAFETY: Caller guarantees `buf` is writable for `buf_len` bytes.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), n);
            *buf.add(n) = 0;
        }
        Ok(())
    })
}

/// M45 Set persisting L2 cache size limit on active CUDA context (graceful 0 on `sm_75`).
///
/// # Safety
/// `actual_out` may be null or point to a writable `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_l2_set_persist_limit(bytes: u64, actual_out: *mut u64) -> i32 {
    with_state(|st| {
        let actual = strata_runtime::l2_persist::set_persisting_l2_limit(st.session(), bytes)
            .map_err(|e| e.to_string())?;
        if !actual_out.is_null() {
            unsafe { *actual_out = actual };
        }
        Ok(())
    })
}

/// M45 Pin `[base_ptr, base_ptr + num_bytes)` in L2 cache on `stream` via `CU_ACCESS_PROPERTY_PERSISTING`.
///
/// # Safety
/// `stream` must be a valid CUDA stream handle or 0; `armed_out` may be null or writable `u32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_l2_pin_window(
    base_ptr: u64,
    num_bytes: u64,
    hit_ratio: f32,
    streaming_on_miss: u32,
    stream: u64,
    armed_out: *mut u32,
) -> i32 {
    with_state(|st| {
        let armed = unsafe {
            strata_runtime::l2_persist::pin_l2_window_on_stream(
                st.session(),
                raw_stream(stream),
                base_ptr,
                num_bytes,
                hit_ratio,
                streaming_on_miss != 0,
            )
        }
        .map_err(|e| e.to_string())?;
        if !armed_out.is_null() {
            unsafe { *armed_out = u32::from(armed) };
        }
        Ok(())
    })
}

/// M45 Clear active L2 persistence window on `stream`.
///
/// # Safety
/// `stream` must be a valid CUDA stream handle or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_l2_clear_window(stream: u64) -> i32 {
    with_state(|st| {
        let _ = unsafe {
            strata_runtime::l2_persist::clear_l2_window_on_stream(st.session(), raw_stream(stream))
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// M45 Reset all persisting L2 cache lines on active CUDA context.
#[unsafe(no_mangle)]
pub extern "C" fn strata_py_l2_reset_cache() -> i32 {
    with_state(|st| {
        let _ = strata_runtime::l2_persist::reset_persisting_l2_cache(st.session())
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// M45 Fine-Grained `1x128` Block-Scaled FP8 Quantizer (`e4m3` or `e5m2`) on `stream`.
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_fp8_quant_1x128(
    in_f32: u64,
    out_u8: u64,
    inv_scales: u64,
    m: u32,
    k: u32,
    is_e5m2: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bi = unsafe { s.borrow_device_ptr(in_f32, 4) };
        let bo = unsafe { s.borrow_device_ptr(out_u8, 1) };
        let bs = unsafe { s.borrow_device_ptr(inv_scales, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .fp8_quant_1x128_async(&bi, &bo, &bs, m, k, is_e5m2 != 0);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M45 Fine-Grained `128x128` Block-Scaled FP8 E4M3 Weight Quantizer on `stream`.
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_fp8_quant_128x128_e4m3(
    in_f32: u64,
    out_u8: u64,
    inv_scales: u64,
    n: u32,
    k: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bi = unsafe { s.borrow_device_ptr(in_f32, 4) };
        let bo = unsafe { s.borrow_device_ptr(out_u8, 1) };
        let bs = unsafe { s.borrow_device_ptr(inv_scales, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.fp8_quant_128x128_e4m3_async(&bi, &bo, &bs, n, k);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M45 Block-Scaled FP8 GEMM (`C[M,N] = A_fp8[M,K] @ B_fp8[N,K]^T`) with inner `K=128` FP32 promotion.
///
/// # Safety
/// All GPU pointers must be valid on `stream` (`amax_out` may be 0).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_fp8_blockscaled_gemm(
    a_u8: u64,
    b_u8: u64,
    sa_f32: u64,
    sb_f32: u64,
    c_f32: u64,
    amax_out: u64,
    m: u32,
    k: u32,
    n: u32,
    a_is_e5m2: u32,
    b_scale_mode: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let ba = unsafe { s.borrow_device_ptr(a_u8, 1) };
        let bb = unsafe { s.borrow_device_ptr(b_u8, 1) };
        let bsa = unsafe { s.borrow_device_ptr(sa_f32, 4) };
        let bsb = unsafe { s.borrow_device_ptr(sb_f32, 4) };
        let bc = unsafe { s.borrow_device_ptr(c_f32, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.fp8_blockscaled_gemm_async(
            &ba,
            &bb,
            &bsa,
            &bsb,
            &bc,
            amax_out,
            m,
            k,
            n,
            a_is_e5m2 != 0,
            b_scale_mode,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M47 In-Register Orthogonal Fast Walsh-Hadamard Transform (`block_size in {32, 64, 128}`).
///
/// # Safety
/// `in_f32` and `out_f32` must be valid GPU allocations of `num_elems * 4` bytes on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_fwht_f32(
    in_f32: u64,
    out_f32: u64,
    num_elems: u32,
    block_size: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bi = unsafe { s.borrow_device_ptr(in_f32, 4) };
        let bo = unsafe { s.borrow_device_ptr(out_f32, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.fwht_f32_async(&bi, &bo, num_elems, block_size);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M47 Fused Single-Pass In-Register `H_128` FWHT + `1x128` Block-Scaled FP8 E4M3FN Quantizer.
///
/// # Safety
/// All GPU pointers must be valid on `stream` (`num_elems % 128 == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_fwht_fp8_quant_b128(
    in_f32: u64,
    out_u8: u64,
    inv_scales: u64,
    num_elems: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bi = unsafe { s.borrow_device_ptr(in_f32, 4) };
        let bo = unsafe { s.borrow_device_ptr(out_u8, 1) };
        let bs = unsafe { s.borrow_device_ptr(inv_scales, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .fwht_fp8_quant_b128_async(&bi, &bo, &bs, num_elems);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M47 Host-Side 32-Lane Interleaved 12-Bit rANS Lossless Encoder (`strata-zip`).
///
/// # Safety
/// All host pointers must be non-null and large enough for the encoded outputs.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_zip_rans_encode_u16(
    in_host_u16: *const u16,
    num_elems: usize,
    chunk_elems: usize,
    is_bf16: u32,
    out_lut_u32: *mut u32,
    out_init_states_u32: *mut u32,
    out_word_offsets_u32: *mut u32,
    out_words_u16: *mut u16,
    out_words_cap: usize,
    out_words_len: *mut usize,
    out_low_bytes_u8: *mut u8,
) -> i32 {
    if in_host_u16.is_null()
        || out_lut_u32.is_null()
        || out_init_states_u32.is_null()
        || out_word_offsets_u32.is_null()
        || out_words_u16.is_null()
        || out_words_len.is_null()
        || out_low_bytes_u8.is_null()
    {
        return set_error("strata_py_zip_rans_encode_u16: null pointer");
    }
    let data = unsafe { std::slice::from_raw_parts(in_host_u16, num_elems) };
    let enc = match strata_runtime::lossless_codec::encode_u16_rans(data, chunk_elems, is_bf16 != 0)
    {
        Ok(e) => e,
        Err(e) => return set_error(e.to_string()),
    };
    if enc.rans_words.len() > out_words_cap {
        return set_error(format!(
            "strata_py_zip_rans_encode_u16: rans_words len {} exceeds cap {}",
            enc.rans_words.len(),
            out_words_cap
        ));
    }
    unsafe {
        std::ptr::copy_nonoverlapping(enc.lut.as_ptr(), out_lut_u32, enc.lut.len());
        std::ptr::copy_nonoverlapping(
            enc.init_states.as_ptr(),
            out_init_states_u32,
            enc.init_states.len(),
        );
        std::ptr::copy_nonoverlapping(
            enc.word_offsets.as_ptr(),
            out_word_offsets_u32,
            enc.word_offsets.len(),
        );
        std::ptr::copy_nonoverlapping(enc.rans_words.as_ptr(), out_words_u16, enc.rans_words.len());
        std::ptr::copy_nonoverlapping(
            enc.low_bytes.as_ptr(),
            out_low_bytes_u8,
            enc.low_bytes.len(),
        );
        *out_words_len = enc.rans_words.len();
    }
    0
}

/// M47 Lossless 32-Lane Interleaved 12-Bit rANS GPU Decode -> exact `u16` tensor.
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_zip_rans_decode_u16(
    lut_u32: u64,
    init_states_u32: u64,
    word_offsets_u32: u64,
    rans_words_u16: u64,
    low_bytes_u8: u64,
    out_u16: u64,
    num_chunks: u32,
    chunk_elems: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bl = unsafe { s.borrow_device_ptr(lut_u32, 4) };
        let bi = unsafe { s.borrow_device_ptr(init_states_u32, 4) };
        let bw = unsafe { s.borrow_device_ptr(word_offsets_u32, 4) };
        let br = unsafe { s.borrow_device_ptr(rans_words_u16, 2) };
        let blo = unsafe { s.borrow_device_ptr(low_bytes_u8, 1) };
        let bo = unsafe { s.borrow_device_ptr(out_u16, 2) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.zip_rans_decode_u16_async(
            &bl,
            &bi,
            &bw,
            &br,
            &blo,
            &bo,
            num_chunks,
            chunk_elems,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M47 Fused In-Register Lossless rANS Decompress + BF16/FP16 GEMV (`y = W_zip @ x`).
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_zip_rans_gemv_u16(
    lut_u32: u64,
    init_states_u32: u64,
    word_offsets_u32: u64,
    rans_words_u16: u64,
    low_bytes_u8: u64,
    x_f32: u64,
    y_f32: u64,
    n: u32,
    k: u32,
    is_bf16: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bl = unsafe { s.borrow_device_ptr(lut_u32, 4) };
        let bi = unsafe { s.borrow_device_ptr(init_states_u32, 4) };
        let bw = unsafe { s.borrow_device_ptr(word_offsets_u32, 4) };
        let br = unsafe { s.borrow_device_ptr(rans_words_u16, 2) };
        let blo = unsafe { s.borrow_device_ptr(low_bytes_u8, 1) };
        let bx = unsafe { s.borrow_device_ptr(x_f32, 4) };
        let by = unsafe { s.borrow_device_ptr(y_f32, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.zip_rans_gemv_u16_async(
            &bl,
            &bi,
            &bw,
            &br,
            &blo,
            &bx,
            &by,
            n,
            k,
            is_bf16 != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M47 `Strata-BasisMoE` Forward (`y = x @ W_base + z @ U_e + gamma_s * x @ S_{1:8}`).
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_basis_moe_fwd(
    x_f32: u64,
    w_base_f32: u64,
    u_f32: u64,
    v_f32: u64,
    s_packed_u32: u64,
    gamma_s_f32: u64,
    expert_ids_u32: u64,
    z_scratch_f32: u64,
    y_out_f32: u64,
    t: u32,
    n: u32,
    k: u32,
    r: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x_f32, 4) };
        let bwb = unsafe { s.borrow_device_ptr(w_base_f32, 4) };
        let bu = unsafe { s.borrow_device_ptr(u_f32, 4) };
        let bv = unsafe { s.borrow_device_ptr(v_f32, 4) };
        let bs = unsafe { s.borrow_device_ptr(s_packed_u32, 4) };
        let bg = unsafe { s.borrow_device_ptr(gamma_s_f32, 4) };
        let be = unsafe { s.borrow_device_ptr(expert_ids_u32, 4) };
        let bz = unsafe { s.borrow_device_ptr(z_scratch_f32, 4) };
        let by = unsafe { s.borrow_device_ptr(y_out_f32, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .basis_moe_fwd_async(&bx, &bwb, &bu, &bv, &bs, &bg, &be, &bz, &by, t, n, k, r);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M47 `Strata-BasisMoE` Exact 1:8 Sparse Residual Backward (`dX_inout += dX_s`, `dgamma_inout += dgamma_s`).
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_basis_moe_bwd_sparse(
    dy_f32: u64,
    x_f32: u64,
    s_packed_u32: u64,
    gamma_s_f32: u64,
    expert_ids_u32: u64,
    dx_inout_f32: u64,
    dgamma_inout_f32: u64,
    t: u32,
    n: u32,
    k: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdy = unsafe { s.borrow_device_ptr(dy_f32, 4) };
        let bx = unsafe { s.borrow_device_ptr(x_f32, 4) };
        let bs = unsafe { s.borrow_device_ptr(s_packed_u32, 4) };
        let bg = unsafe { s.borrow_device_ptr(gamma_s_f32, 4) };
        let be = unsafe { s.borrow_device_ptr(expert_ids_u32, 4) };
        let bdx = unsafe { s.borrow_device_ptr(dx_inout_f32, 4) };
        let bdg = unsafe { s.borrow_device_ptr(dgamma_inout_f32, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .basis_moe_bwd_sparse_async(&bdy, &bx, &bs, &bg, &be, &bdx, &bdg, t, n, k);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M47 Host-Side 1:8 Sparse Ternary Residual Packer (`[N, K]` f32 -> `[N, K/64]` u32 + LS `gamma_s`).
///
/// # Safety
/// `res_host_f32` must point to `n * k` floats; `out_s_packed_u32` to `n * (k / 64)` u32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_basis_moe_pack_sparse(
    res_host_f32: *const f32,
    n: usize,
    k: usize,
    out_s_packed_u32: *mut u32,
    out_gamma_s_f32: *mut f32,
) -> i32 {
    if res_host_f32.is_null() || out_s_packed_u32.is_null() || out_gamma_s_f32.is_null() {
        return set_error("strata_py_basis_moe_pack_sparse: null pointer");
    }
    if k == 0 || !k.is_multiple_of(64) {
        return set_error(format!("basis_moe pack_sparse requires K%64==0, got {k}"));
    }
    let res = unsafe { std::slice::from_raw_parts(res_host_f32, n * k) };
    let (packed, gs) = strata_runtime::basis_moe::pack_sparse_1to8_residual(res, n, k);
    unsafe {
        std::ptr::copy_nonoverlapping(packed.as_ptr(), out_s_packed_u32, packed.len());
        *out_gamma_s_f32 = gs;
    }
    0
}

/// M48 Fused Block-Scaled (`B=256`) 8-Bit AdamW with Philox-4x32-7 Stochastic Rounding & Optional Half Mirror.
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`. `w_half` may be `0` when `half_mode == 0`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_adamw_8bit_sr_step(
    w_f32: u64,
    g_f32: u64,
    m_i8: u64,
    sv_u8: u64,
    scale_m_f32: u64,
    scale_sv_f32: u64,
    w_half: u64,
    n: u32,
    step: u32,
    seed: u32,
    half_mode: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bw = unsafe { s.borrow_device_ptr(w_f32, 4) };
        let bg = unsafe { s.borrow_device_ptr(g_f32, 4) };
        let bm = unsafe { s.borrow_device_ptr(m_i8, 1) };
        let bsv = unsafe { s.borrow_device_ptr(sv_u8, 1) };
        let bsm = unsafe { s.borrow_device_ptr(scale_m_f32, 4) };
        let bssv = unsafe { s.borrow_device_ptr(scale_sv_f32, 4) };
        let bh_opt = (w_half != 0).then(|| unsafe { s.borrow_device_ptr(w_half, 2) });
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.adamw_8bit_sr_step_async(
            &bw,
            &bg,
            &bm,
            &bsv,
            &bsm,
            &bssv,
            bh_opt.as_ref(),
            n,
            step,
            seed,
            half_mode,
            lr,
            beta1,
            beta2,
            eps,
            wd,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M48 Fused Block-Scaled (`B=256`) 8-Bit Muon Nesterov Momentum Buffer Update with Philox-4x32-7 SR.
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_muon_8bit_sr_step(
    g_f32: u64,
    buf_i8: u64,
    scale_buf_f32: u64,
    out_g_f32: u64,
    n: u32,
    step: u32,
    seed: u32,
    nesterov: u32,
    momentum: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bg = unsafe { s.borrow_device_ptr(g_f32, 4) };
        let bb = unsafe { s.borrow_device_ptr(buf_i8, 1) };
        let bs = unsafe { s.borrow_device_ptr(scale_buf_f32, 4) };
        let bo = unsafe { s.borrow_device_ptr(out_g_f32, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.muon_8bit_sr_step_async(
            &bg,
            &bb,
            &bs,
            &bo,
            n,
            step,
            seed,
            nesterov != 0,
            momentum,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M55 In-Place Zero-Overhead GPU FSM Grammar Bitmask (`logits[M, V]`, `bitmask[S, ceil(V/32)]`).
///
/// # Safety
/// All GPU device pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_apply_grammar_bitmask(
    logits_f32: u64,
    bitmask_u32: u64,
    state_ids_u32: u64,
    m_tokens: u32,
    vocab: u32,
    words_per_state: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.qwen4_apply_grammar_bitmask_async(
            strata_runtime::qwen4_ops::Qwen4GrammarMaskArgs {
                logits: logits_f32,
                bitmask: bitmask_u32,
                state_ids: state_ids_u32,
                m_tokens,
                vocab,
                words_per_state,
            },
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M55 Fused W4A16 248K LM Head + Zero-Overhead GPU FSM Grammar Bitmask + Stage-2 Exact Sampler.
///
/// # Safety
/// All non-zero GPU device pointers must be valid on `stream`. `bitmask_u32` may be `0` for unmasked.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_lm_head_w4_grammar_sample(
    x_f32: u64,
    w_q: u64,
    w_s: u64,
    bitmask_u32: u64,
    state_ids_u32: u64,
    cand_vals: u64,
    cand_ids: u64,
    out_token: u64,
    out_prob: u64,
    m_tokens: u32,
    vocab: u32,
    d_model: u32,
    words_per_state: u32,
    n_splits_v: u32,
    top_k: u32,
    seed: u32,
    step: u32,
    greedy: u32,
    inv_temp: f32,
    top_p: f32,
    min_p: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.qwen4_lm_head_w4_grammar_sample_async(
            strata_runtime::qwen4_ops::Qwen4LmHeadGrammarArgs {
                x: x_f32,
                w_q,
                w_s,
                bitmask: bitmask_u32,
                state_ids: state_ids_u32,
                cand_vals,
                cand_ids,
                out_token,
                out_prob,
                m_tokens,
                vocab,
                d_model,
                words_per_state,
                n_splits_v,
                top_k,
                seed,
                step,
                greedy: greedy != 0,
                inv_temp,
                top_p,
                min_p,
            },
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M55 Anti-Aliasing Hardware Memory Auditor FFI (`verify_distinct_layer_allocations`).
///
/// Writes `[unique_vram_bytes, unique_host_bytes, unique_mmap_bytes, aliased_bytes]` into `out_stats_4`.
/// Returns `0` iff `aliased_bytes == 0` (strictly distinct), or `-1` with detailed error message otherwise.
///
/// # Safety
/// `layer_ids`, `spaces`, `base_addrs`, `byte_lens` must point to `count` elements; `out_stats_4` to 4 u64s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_verify_distinct_layers(
    layer_ids: *const u32,
    spaces: *const u32,
    base_addrs: *const u64,
    byte_lens: *const u64,
    count: usize,
    out_stats_4: *mut u64,
) -> i32 {
    if count == 0
        || layer_ids.is_null()
        || spaces.is_null()
        || base_addrs.is_null()
        || byte_lens.is_null()
        || out_stats_4.is_null()
    {
        return set_error("strata_py_verify_distinct_layers: null pointer or zero count");
    }
    let lids = unsafe { std::slice::from_raw_parts(layer_ids, count) };
    let spcs = unsafe { std::slice::from_raw_parts(spaces, count) };
    let addrs = unsafe { std::slice::from_raw_parts(base_addrs, count) };
    let lens = unsafe { std::slice::from_raw_parts(byte_lens, count) };
    let mut regions = Vec::with_capacity(count);
    for i in 0..count {
        let Some(space) = strata_runtime::integrity::MemorySpace::from_u32(spcs[i]) else {
            return set_error(format!(
                "strata_py_verify_distinct_layers: invalid memory space code {}",
                spcs[i]
            ));
        };
        regions.push(strata_runtime::integrity::LayerBufferRegion {
            layer_idx: lids[i],
            name: format!("layer_{}_reg_{i}", lids[i]),
            space,
            base_addr: addrs[i],
            byte_len: lens[i],
        });
    }
    let report = match strata_runtime::integrity::audit_layer_allocations(&regions) {
        Ok(r) => r,
        Err(e) => return set_error(e.to_string()),
    };
    unsafe {
        let out = std::slice::from_raw_parts_mut(out_stats_4, 4);
        out[0] = report.unique_vram_bytes;
        out[1] = report.unique_host_bytes;
        out[2] = report.unique_mmap_bytes;
        out[3] = report.aliased_bytes;
    }
    if report.is_strictly_distinct() {
        0
    } else {
        set_error(strata_runtime::integrity::IntegrityError::AliasedMemory { report }.to_string())
    }
}

/// M57 Matrix-Absorbed `FlashMLA` Split-KV Decode & Multi-Token Verify (`kv_mode: 0=FP16, 1=FP8`).
///
/// # Safety
/// All non-zero GPU device pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_flash_mla_decode(
    q_abs: u64,
    q_rope: u64,
    c_kv: u64,
    k_rope: u64,
    c_scales: u64,
    page_table: u64,
    partial_o: u64,
    partial_m: u64,
    partial_l: u64,
    out: u64,
    m_tokens: u32,
    n_heads: u32,
    d_c: u32,
    d_r: u32,
    seq_len: u32,
    page_size: u32,
    n_splits: u32,
    kv_mode: u32,
    scale: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res =
            st.kernels
                .flash_mla_decode_async(strata_runtime::qwen4_ops::FlashMlaDecodeArgs {
                    q_abs,
                    q_rope,
                    c_kv,
                    k_rope,
                    c_scales,
                    page_table,
                    partial_o,
                    partial_m,
                    partial_l,
                    out,
                    m_tokens,
                    n_heads,
                    d_c,
                    d_r,
                    seq_len,
                    page_size,
                    n_splits,
                    kv_mode,
                    scale,
                });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 58: Segmented Batched Multi-LoRA (`shrink` + in-place `expand_add` for 64+
/// heterogeneous-rank adapters `r in {4, 8, 16, 32, 64}`).
///
/// # Safety
/// All non-zero GPU device pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_multi_lora_bgmv(
    x_f16: u64,
    a_pool_f16: u64,
    b_pool_f16: u64,
    y_f16: u64,
    adapter_ids_i32: u64,
    a_offsets_u64: u64,
    b_offsets_u64: u64,
    ranks_u32: u64,
    scales_f32: u64,
    tmp_f32: u64,
    batch_tokens: u32,
    k_in: u32,
    n_out: u32,
    max_rank: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .multi_lora_bgmv_async(strata_runtime::qwen4_ops::MultiLoraBgmvArgs {
                x_f16,
                a_pool_f16,
                b_pool_f16,
                y_f16,
                adapter_ids_i32,
                a_offsets_u64,
                b_offsets_u64,
                ranks_u32,
                scales_f32,
                tmp_f32,
                batch_tokens,
                k_in,
                n_out,
                max_rank,
            });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 58: S-LoRA 8-Token Tile-Grouped Multi-LoRA MBGMM (`8x` adapter weight reuse!).
///
/// # Safety
/// All non-zero GPU device pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_multi_lora_grouped_bgmv(
    x_f16: u64,
    a_pool_f16: u64,
    b_pool_f16: u64,
    y_f16: u64,
    tile_aids_u32: u64,
    tile_starts_u32: u64,
    tile_lens_u32: u64,
    seg_tok_ids_u32: u64,
    a_offsets_u64: u64,
    b_offsets_u64: u64,
    ranks_u32: u64,
    scales_f32: u64,
    tmp_f32: u64,
    num_tiles: u32,
    k_in: u32,
    n_out: u32,
    max_rank: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.multi_lora_grouped_bgmv_async(
            strata_runtime::qwen4_ops::MultiLoraGroupedBgmvArgs {
                x_f16,
                a_pool_f16,
                b_pool_f16,
                y_f16,
                tile_aids_u32,
                tile_starts_u32,
                tile_lens_u32,
                seg_tok_ids_u32,
                a_offsets_u64,
                b_offsets_u64,
                ranks_u32,
                scales_f32,
                tmp_f32,
                num_tiles,
                k_in,
                n_out,
                max_rank,
            },
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 59: Sub-20us One-Shot Direct P2P AllReduce (`<= 64 KiB`, 128-bit `v4.f32`).
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_p2p_allreduce_oneshot(
    peer_ptrs: u64,
    out: u64,
    world_size: u32,
    n_elems: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.p2p_allreduce_oneshot_f32_async(
            strata_runtime::qwen4_ops::P2pAllReduceOneShotArgs {
                peer_ptrs,
                out,
                world_size,
                n_elems,
            },
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 59: Bandwidth-Optimal Two-Shot P2P Reduce-Scatter Phase 1 (`> 64 KiB`).
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_p2p_allreduce_twoshot_rs(
    peer_ptrs: u64,
    shard_out: u64,
    world_size: u32,
    shard_start: u32,
    shard_len: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.p2p_allreduce_twoshot_rs_f32_async(
            strata_runtime::qwen4_ops::P2pTwoShotRsArgs {
                peer_ptrs,
                shard_out,
                world_size,
                shard_start,
                shard_len,
            },
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 59: Bandwidth-Optimal Two-Shot P2P All-Gather Phase 2 (`> 64 KiB`).
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_p2p_allreduce_twoshot_ag(
    reduced_ptrs: u64,
    out: u64,
    world_size: u32,
    shard_stride: u32,
    n_elems: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.p2p_allreduce_twoshot_ag_f32_async(
            strata_runtime::qwen4_ops::P2pTwoShotAgArgs {
                reduced_ptrs,
                out,
                world_size,
                shard_stride,
                n_elems,
            },
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 59: Fused One-Shot P2P AllReduce + Residual Add + RMSNorm epilogue.
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_p2p_allreduce_resid_rmsnorm(
    peer_ptrs: u64,
    residual: u64,
    gamma: u64,
    out_resid: u64,
    out_norm: u64,
    world_size: u32,
    m_rows: u32,
    d_model: u32,
    eps: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.p2p_allreduce_resid_rmsnorm_f32_async(
            strata_runtime::qwen4_ops::P2pAllReduceResidRmsNormArgs {
                peer_ptrs,
                residual,
                gamma,
                out_resid,
                out_norm,
                world_size,
                m_rows,
                d_model,
                eps,
            },
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 59: Async Expert-Parallel (EP) All-to-All Token Dispatch kernel.
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_ep_alltoall_dispatch(
    src: u64,
    peer_dst_ptrs: u64,
    dest_rank: u64,
    dest_slot: u64,
    num_tokens: u32,
    d_model: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.ep_alltoall_dispatch_f32_async(
            strata_runtime::qwen4_ops::EpAllToAllDispatchArgs {
                src,
                peer_dst_ptrs,
                dest_rank,
                dest_slot,
                num_tokens,
                d_model,
            },
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 60: FP32 AdaLN-Zero Forward (`LayerNorm(x) * (1 + scale) + shift`).
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dit_adaln_mod_f32(
    x: u64,
    shift: u64,
    scale: u64,
    y: u64,
    mean: u64,
    rstd: u64,
    b: u32,
    n: u32,
    d: u32,
    eps: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .dit_adaln_mod_f32_async(strata_runtime::qwen4_ops::DitAdaLnModArgs {
                x,
                shift,
                scale,
                y,
                mean,
                rstd,
                b,
                n,
                d,
                eps,
            });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 60: FP32 AdaLN-Zero Analytical Backward.
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dit_adaln_mod_bwd_f32(
    dy: u64,
    x: u64,
    scale: u64,
    mean: u64,
    rstd: u64,
    dx: u64,
    dshift: u64,
    dscale: u64,
    b: u32,
    n: u32,
    d: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res =
            st.kernels
                .dit_adaln_mod_bwd_f32_async(strata_runtime::qwen4_ops::DitAdaLnModBwdArgs {
                    dy,
                    x,
                    scale,
                    mean,
                    rstd,
                    dx,
                    dshift,
                    dscale,
                    b,
                    n,
                    d,
                });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 60: FP32 Gated Residual Forward (`x + gate * y`).
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dit_gated_res_f32(
    x: u64,
    y: u64,
    gate: u64,
    out: u64,
    b: u32,
    n: u32,
    d: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .dit_gated_res_f32_async(strata_runtime::qwen4_ops::DitGatedResArgs {
                x_or_dout: x,
                y,
                gate,
                out_or_dx: out,
                dy: 0,
                dgate: 0,
                b,
                n,
                d,
            });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 60: FP32 Gated Residual Backward.
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dit_gated_res_bwd_f32(
    dout: u64,
    y: u64,
    gate: u64,
    dx: u64,
    dy: u64,
    dgate: u64,
    b: u32,
    n: u32,
    d: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res =
            st.kernels
                .dit_gated_res_bwd_f32_async(strata_runtime::qwen4_ops::DitGatedResArgs {
                    x_or_dout: dout,
                    y,
                    gate,
                    out_or_dx: dx,
                    dy,
                    dgate,
                    b,
                    n,
                    d,
                });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 60: Single-Pass FP16 AdaLN-Zero Forward.
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dit_adaln_mod_f16(
    x: u64,
    shift: u64,
    scale: u64,
    y: u64,
    b: u32,
    n: u32,
    d: u32,
    eps: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .dit_adaln_mod_f16_async(strata_runtime::qwen4_ops::DitAdaLnModArgs {
                x,
                shift,
                scale,
                y,
                mean: 0,
                rstd: 0,
                b,
                n,
                d,
                eps,
            });
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 60: Super-Fused FP16 `x_next = x + gate*y` + `out_mod = AdaLN(x_next, shift2, scale2)`.
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dit_gated_res_adaln_f16(
    x: u64,
    y: u64,
    gate: u64,
    shift2: u64,
    scale2: u64,
    x_next: u64,
    out_mod: u64,
    b: u32,
    n: u32,
    d: u32,
    eps: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.dit_gated_res_adaln_f16_async(
            strata_runtime::qwen4_ops::DitGatedResAdaLnF16Args {
                x,
                y,
                gate,
                shift2,
                scale2,
                x_next,
                out_mod,
                b,
                n,
                d,
                eps,
            },
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 60: Fused 3D Spatio-Temporal Axial RoPE (`is_f16 != 0` -> FP16, `0` -> FP32).
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dit_rope3d(
    q: u64,
    k: u64,
    cos3d: u64,
    sin3d: u64,
    bh: u32,
    n: u32,
    dh: u32,
    is_f16: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.dit_rope3d_async(
            strata_runtime::qwen4_ops::DitRope3dArgs {
                q,
                k,
                cos3d,
                sin3d,
                bh,
                n,
                dh,
            },
            is_f16 != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 60: Fused Flow-Matching CFG + Euler Step (`is_f16 != 0` -> FP16, `0` -> FP32).
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dit_flow_cfg_euler(
    x: u64,
    v_uncond: u64,
    v_cond: u64,
    x_out: u64,
    n_elems: u32,
    cfg: f32,
    dt: f32,
    is_f16: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.dit_flow_cfg_euler_async(
            strata_runtime::qwen4_ops::DitFlowCfgEulerArgs {
                x,
                v_uncond,
                v_cond,
                x_out,
                n_elems,
                cfg,
                dt,
            },
            is_f16 != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Milestone 60: Tensor Core Block-Sparse / Sliding-3D Video FlashAttention (`D_h = 64` FP16).
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dit_video_flash_attn_f16(
    q: u64,
    k: u64,
    v: u64,
    out: u64,
    bh: u32,
    n: u32,
    tokens_per_frame: u32,
    frame_window: u32,
    scale: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.dit_video_flash_attn_f16_async(
            strata_runtime::qwen4_ops::DitVideoFlashAttnArgs {
                q,
                k,
                v,
                out,
                bh,
                n,
                tokens_per_frame,
                frame_window,
                scale,
            },
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}
