#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 72 — C-ABI FFI Exports for `Strata-SoloZeRO` Zero-GPU-Time Asynchronous Multi-Core
//! AVX2+FMA CPU Optimizer (`AsyncCpuOptimPool`).

use std::ffi::c_char;

use strata_runtime::cpu_async_optim::{
    AdamWStepParams, AsyncCpuOptimPool, HalfCastFormat, OptimPrecision,
};

use crate::{set_error, with_state, write_c_string_buf};

/// Create a persistent asynchronous multi-core AVX2+FMA CPU optimizer pool for `num_layers`.
///
/// `use_int8_sr`: `0` = exact FP32 AdamW (PyTorch parity), `1` = 4×-compressed Blockwise 8-Bit Philox-SR.
///
/// # Safety
/// `out_handle` must be non-null and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_cpu_optim_create(
    num_layers: usize,
    use_int8_sr: u32,
    max_threads: usize,
    out_handle: *mut u64,
) -> i32 {
    if out_handle.is_null() {
        return set_error("out_handle is null");
    }
    let prec = if use_int8_sr != 0 {
        OptimPrecision::Int8PhiloxSr
    } else {
        OptimPrecision::Fp32
    };
    with_state(|st| {
        let pool =
            AsyncCpuOptimPool::new(num_layers, prec, max_threads).map_err(|e| e.to_string())?;
        let handle = st.next_handle;
        st.next_handle += 1;
        st.cpu_optim_pools.insert(handle, pool);
        // SAFETY: `out_handle` checked non-null above.
        unsafe { *out_handle = handle };
        Ok(())
    })
}

/// Register stable host pointers for `layer_idx` (`w_f32_ptr`, optional `w_half_ptr`, `grad_f32_ptr`).
///
/// `half_fmt`: `0 = None`, `1 = FP16`, `2 = BF16`.
///
/// # Safety
/// Caller guarantees the registered host buffers remain alive and unaliased until `wait_all` / `free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_cpu_optim_register_layer(
    handle: u64,
    layer_idx: usize,
    w_f32_ptr: u64,
    w_half_ptr: u64,
    half_fmt: u32,
    grad_f32_ptr: u64,
    num_elems: usize,
) -> i32 {
    with_state(|st| {
        let pool = st
            .cpu_optim_pools
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown cpu_optim handle {handle}"))?;
        // SAFETY: Caller guarantees registered host addresses stay valid between submit and wait.
        unsafe {
            pool.register_layer_ptrs(
                layer_idx,
                w_f32_ptr as usize,
                w_half_ptr as usize,
                HalfCastFormat::from_u32(half_fmt),
                grad_f32_ptr as usize,
                num_elems,
            )
            .map_err(|e| e.to_string())
        }
    })
}

/// Non-blocking submit of `layer_idx`'s AdamW + fused half-cast step (`< 5 us`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn strata_py_cpu_optim_submit_layer(
    handle: u64,
    layer_idx: usize,
    step: u64,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    grad_scale: f32,
) -> i32 {
    with_state(|st| {
        let pool = st
            .cpu_optim_pools
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown cpu_optim handle {handle}"))?;
        pool.submit_layer(
            layer_idx,
            AdamWStepParams {
                step,
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
                grad_scale,
            },
        )
        .map_err(|e| e.to_string())
    })
}

/// Wait ONLY for `layer_idx` to finish its asynchronous CPU optimizer update.
#[unsafe(no_mangle)]
pub extern "C" fn strata_py_cpu_optim_wait_layer(handle: u64, layer_idx: usize) -> i32 {
    with_state(|st| {
        let pool = st
            .cpu_optim_pools
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown cpu_optim handle {handle}"))?;
        pool.wait_layer(layer_idx).map_err(|e| e.to_string())
    })
}

/// Join all pending layer optimizer updates for the current step and return JSON overlap telemetry.
///
/// # Safety
/// `out_buf` must be writable for `out_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_cpu_optim_wait_all_json(
    handle: u64,
    out_buf: *mut c_char,
    out_len: usize,
) -> i32 {
    with_state(|st| {
        let pool = st
            .cpu_optim_pools
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown cpu_optim handle {handle}"))?;
        let t = pool.wait_all().map_err(|e| e.to_string())?;
        let json = format!(
            "{{\"total_cpu_optim_ms\":{:.6},\"gpu_wait_stall_ms\":{:.6},\"overlap_pct\":{:.4},\"layers_updated\":{},\"total_params_updated\":{},\"used_avx2\":{},\"optimizer_state_bytes\":{}}}",
            t.total_cpu_optim_ms,
            t.gpu_wait_stall_ms,
            t.overlap_pct,
            t.layers_updated,
            t.total_params_updated,
            t.used_avx2,
            t.optimizer_state_bytes,
        );
        write_c_string_buf(&json, out_buf, out_len)
    })
}

/// Shutdown and free an `AsyncCpuOptimPool` handle cleanly.
#[unsafe(no_mangle)]
pub extern "C" fn strata_py_cpu_optim_free(handle: u64) -> i32 {
    with_state(|st| {
        st.cpu_optim_pools
            .remove(&handle)
            .ok_or_else(|| format!("unknown cpu_optim handle {handle}"))?;
        Ok(())
    })
}
