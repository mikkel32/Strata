#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 40 — C-ABI FFI exports for `VramArena`, `AsyncPciePrefetcher`, and `AsyncActivationOffloader`.

use std::ffi::c_char;
use std::ptr;

use strata_runtime::async_prefetch::AsyncPciePrefetcher;
use strata_runtime::offload::AsyncActivationOffloader;
use strata_runtime::vram_arena::{BufferRequest, VramArena};

use crate::{raw_stream, set_error, with_state, write_c_string_buf};

/// Plan static buffer lifetimes `[birth, death]` and allocate ONE contiguous GPU VRAM slab.
///
/// # Safety
/// `ids`, `bytes`, `births`, `deaths` must each point to `count` valid elements and `out_handle` be non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_vram_arena_create(
    ids: *const usize,
    bytes: *const u64,
    births: *const usize,
    deaths: *const usize,
    count: usize,
    out_handle: *mut u64,
) -> i32 {
    if out_handle.is_null() {
        return set_error("out_handle is null");
    }
    if count > 0 && (ids.is_null() || bytes.is_null() || births.is_null() || deaths.is_null()) {
        return set_error("vram_arena request array pointer is null");
    }
    let mut reqs = Vec::with_capacity(count);
    if count > 0 {
        // SAFETY: Caller guarantees arrays hold `count` valid entries.
        let s_ids = unsafe { std::slice::from_raw_parts(ids, count) };
        let s_bytes = unsafe { std::slice::from_raw_parts(bytes, count) };
        let s_births = unsafe { std::slice::from_raw_parts(births, count) };
        let s_deaths = unsafe { std::slice::from_raw_parts(deaths, count) };
        for i in 0..count {
            reqs.push(BufferRequest {
                id: s_ids[i],
                bytes: s_bytes[i],
                birth_op: s_births[i],
                death_op: s_deaths[i],
            });
        }
    }
    with_state(|st| {
        let arena = VramArena::from_requests(st.session(), &reqs).map_err(|e| e.to_string())?;
        let handle = st.next_handle;
        st.next_handle += 1;
        st.vram_arenas.insert(handle, arena);
        // SAFETY: `out_handle` verified non-null above.
        unsafe { *out_handle = handle };
        Ok(())
    })
}

/// Look up the zero-alloc `CUdeviceptr` of buffer `id` inside `VramArena` `handle`.
///
/// # Safety
/// `out_ptr` must be non-null and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_vram_arena_ptr(
    handle: u64,
    id: usize,
    out_ptr: *mut u64,
) -> i32 {
    if out_ptr.is_null() {
        return set_error("out_ptr is null");
    }
    with_state(|st| {
        let arena = st
            .vram_arenas
            .get(&handle)
            .ok_or_else(|| format!("unknown vram_arena handle {handle}"))?;
        let p = arena.device_ptr(id).map_err(|e| e.to_string())?;
        // SAFETY: `out_ptr` checked non-null above.
        unsafe { *out_ptr = p };
        Ok(())
    })
}

/// Snapshot `cuMemAlloc` call counter at the beginning of a training step.
#[unsafe(no_mangle)]
pub extern "C" fn strata_py_vram_arena_begin_step(handle: u64) -> i32 {
    with_state(|st| {
        let session_ptr = st.session_ptr;
        let arena = st
            .vram_arenas
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown vram_arena handle {handle}"))?;
        // SAFETY: `session_ptr` is valid for the lifetime of `StrataPyState`.
        arena.begin_step(unsafe { &*session_ptr });
        Ok(())
    })
}

/// End training step and serialize `VramArenaTelemetry` JSON into `out_buf`.
///
/// # Safety
/// `out_buf` must be writable for `out_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_vram_arena_end_step_json(
    handle: u64,
    out_buf: *mut c_char,
    out_len: usize,
) -> i32 {
    with_state(|st| {
        let session_ptr = st.session_ptr;
        let arena = st
            .vram_arenas
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown vram_arena handle {handle}"))?;
        // SAFETY: `session_ptr` is valid for the lifetime of `StrataPyState`.
        let t = arena.end_step(unsafe { &*session_ptr });
        let json = format!(
            "{{\"requested_peak_bytes\":{},\"allocated_slab_bytes\":{},\"fragmentation_pct\":{:.6},\"buffer_count\":{},\"alloc_calls_during_step\":{}}}",
            t.requested_peak_bytes,
            t.allocated_slab_bytes,
            t.fragmentation_pct,
            t.buffer_count,
            t.alloc_calls_during_step,
        );
        write_c_string_buf(&json, out_buf, out_len)
    })
}

/// Free a `VramArena` handle and release its single GPU slab.
#[unsafe(no_mangle)]
pub extern "C" fn strata_py_vram_arena_free(handle: u64) -> i32 {
    with_state(|st| {
        st.vram_arenas
            .remove(&handle)
            .ok_or_else(|| format!("unknown vram_arena handle {handle}"))?;
        Ok(())
    })
}

/// Allocate a double-buffered pinned-host async PCIe prefetcher (`slot_bytes` per slot).
///
/// # Safety
/// `out_handle` must be non-null and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_prefetcher_create(
    slot_bytes: usize,
    out_handle: *mut u64,
) -> i32 {
    if out_handle.is_null() {
        return set_error("out_handle is null");
    }
    with_state(|st| {
        let pf = AsyncPciePrefetcher::new(st.session(), slot_bytes).map_err(|e| e.to_string())?;
        let handle = st.next_handle;
        st.next_handle += 1;
        st.prefetchers.insert(handle, pf);
        // SAFETY: `out_handle` checked non-null above.
        unsafe { *out_handle = handle };
        Ok(())
    })
}

/// Enqueue `len` host bytes from `host_ptr` into the next pinned staging slot + async PCIe H2D DMA.
///
/// # Safety
/// `host_ptr` must be readable for `len` bytes during this call; `out_slot` must be non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_prefetcher_enqueue(
    handle: u64,
    host_ptr: u64,
    len: usize,
    out_slot: *mut usize,
) -> i32 {
    if out_slot.is_null() {
        return set_error("out_slot is null");
    }
    with_state(|st| {
        let pf = st
            .prefetchers
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown prefetcher handle {handle}"))?;
        let src = ptr::without_provenance::<u8>(host_ptr as usize);
        // SAFETY: Caller guarantees `host_ptr` is readable for `len` bytes.
        let slot = unsafe { pf.enqueue_raw_host(src, len) }.map_err(|e| e.to_string())?;
        // SAFETY: `out_slot` checked non-null above.
        unsafe { *out_slot = slot };
        Ok(())
    })
}

/// Hardware-synchronize `stream` onto the next prefetched GPU slot and return `(slot, dev_ptr, len)`.
///
/// # Safety
/// `out_slot`, `out_dev_ptr`, `out_len` must be non-null and `stream` valid on this CUDA context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_prefetcher_acquire(
    handle: u64,
    stream: u64,
    out_slot: *mut usize,
    out_dev_ptr: *mut u64,
    out_len: *mut usize,
) -> i32 {
    if out_slot.is_null() || out_dev_ptr.is_null() || out_len.is_null() {
        return set_error("prefetcher acquire output pointer is null");
    }
    with_state(|st| {
        let pf = st
            .prefetchers
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown prefetcher handle {handle}"))?;
        // SAFETY: Caller guarantees `stream` is valid on this CUDA context.
        let (slot, ptr_dev, len) =
            unsafe { pf.acquire_on_raw_stream(raw_stream(stream)) }.map_err(|e| e.to_string())?;
        // SAFETY: Output pointers verified non-null above.
        unsafe {
            *out_slot = slot;
            *out_dev_ptr = ptr_dev;
            *out_len = len;
        }
        Ok(())
    })
}

/// Record `compute_done[slot]` onto `stream` so the DMA stream can refill `slot` (0 host sync!).
///
/// # Safety
/// `stream` must be null or a valid `CUstream` on this CUDA context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_prefetcher_release(
    handle: u64,
    slot: usize,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let pf = st
            .prefetchers
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown prefetcher handle {handle}"))?;
        // SAFETY: Caller guarantees `stream` is valid on this CUDA context.
        unsafe { pf.release_on_raw_stream(slot, raw_stream(stream)) }.map_err(|e| e.to_string())
    })
}

/// Free an `AsyncPciePrefetcher` handle.
#[unsafe(no_mangle)]
pub extern "C" fn strata_py_prefetcher_free(handle: u64) -> i32 {
    with_state(|st| {
        st.prefetchers
            .remove(&handle)
            .ok_or_else(|| format!("unknown prefetcher handle {handle}"))?;
        Ok(())
    })
}

/// Allocate a double-buffered 1-layer-ahead lossless async PCIe activation offloader.
///
/// # Safety
/// `out_handle` must be non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_offloader_create(
    num_layers: usize,
    max_layer_bytes: usize,
    out_handle: *mut u64,
) -> i32 {
    if out_handle.is_null() {
        return set_error("out_handle is null");
    }
    with_state(|st| {
        let off = AsyncActivationOffloader::new(st.session(), num_layers, max_layer_bytes)
            .map_err(|e| e.to_string())?;
        let handle = st.next_handle;
        st.next_handle += 1;
        st.offloaders.insert(handle, off);
        // SAFETY: `out_handle` checked non-null above.
        unsafe { *out_handle = handle };
        Ok(())
    })
}

/// Asynchronously offload layer `layer` activation (`src_dev_ptr`, `bytes`) from GPU to pinned CPU RAM.
///
/// # Safety
/// `src_dev_ptr` must remain valid until D2H completes on `dma_stream`; `stream` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_offloader_offload(
    handle: u64,
    layer: usize,
    src_dev_ptr: u64,
    bytes: usize,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let off = st
            .offloaders
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown offloader handle {handle}"))?;
        // SAFETY: Caller guarantees `src_dev_ptr` & `stream` are valid.
        unsafe { off.offload_layer_async(layer, src_dev_ptr, bytes, raw_stream(stream)) }
            .map_err(|e| e.to_string())
    })
}

/// Hardware-wait on `stream` until layer `layer`'s D2H offload finished before overwriting `src_dev_ptr`.
///
/// # Safety
/// `stream` must be null or valid on this CUDA context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_offloader_wait_offload(
    handle: u64,
    layer: usize,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let off = st
            .offloaders
            .get(&handle)
            .ok_or_else(|| format!("unknown offloader handle {handle}"))?;
        // SAFETY: Caller guarantees `stream` is valid.
        unsafe { off.wait_offload_on_raw_stream(layer, raw_stream(stream)) }
            .map_err(|e| e.to_string())
    })
}

/// Launch 1-layer-ahead async H2D prefetch of `layer` from pinned host RAM into GPU staging slot `layer & 1`.
///
/// # Safety
/// `out_slot` must be non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_offloader_prefetch(
    handle: u64,
    layer: usize,
    out_slot: *mut usize,
) -> i32 {
    if out_slot.is_null() {
        return set_error("out_slot is null");
    }
    with_state(|st| {
        let off = st
            .offloaders
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown offloader handle {handle}"))?;
        let slot = off.prefetch_layer_async(layer).map_err(|e| e.to_string())?;
        // SAFETY: `out_slot` checked non-null above.
        unsafe { *out_slot = slot };
        Ok(())
    })
}

/// Hardware-wait on `stream` for `layer`'s H2D prefetch and return `(dev_ptr, valid_bytes)`.
///
/// # Safety
/// `out_dev_ptr`, `out_bytes` must be non-null and `stream` valid on this CUDA context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_offloader_acquire(
    handle: u64,
    layer: usize,
    stream: u64,
    out_dev_ptr: *mut u64,
    out_bytes: *mut usize,
) -> i32 {
    if out_dev_ptr.is_null() || out_bytes.is_null() {
        return set_error("offloader acquire output pointer is null");
    }
    with_state(|st| {
        let off = st
            .offloaders
            .get(&handle)
            .ok_or_else(|| format!("unknown offloader handle {handle}"))?;
        // SAFETY: Caller guarantees `stream` is valid.
        let (p, n) = unsafe { off.acquire_layer_on_raw_stream(layer, raw_stream(stream)) }
            .map_err(|e| e.to_string())?;
        // SAFETY: Output pointers verified non-null above.
        unsafe {
            *out_dev_ptr = p;
            *out_bytes = n;
        }
        Ok(())
    })
}

/// Record `slot_consumed` on `stream` so `layer - 2` can immediately prefetch into `layer & 1`.
///
/// # Safety
/// `stream` must be null or valid on this CUDA context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_offloader_release(
    handle: u64,
    layer: usize,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let off = st
            .offloaders
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown offloader handle {handle}"))?;
        // SAFETY: Caller guarantees `stream` is valid.
        unsafe { off.release_layer_on_raw_stream(layer, raw_stream(stream)) }
            .map_err(|e| e.to_string())
    })
}

/// Serialize `OffloadTelemetry` JSON for `handle` into `out_buf`.
///
/// # Safety
/// `out_buf` must be writable for `out_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_offloader_telemetry_json(
    handle: u64,
    out_buf: *mut c_char,
    out_len: usize,
) -> i32 {
    with_state(|st| {
        let off = st
            .offloaders
            .get(&handle)
            .ok_or_else(|| format!("unknown offloader handle {handle}"))?;
        let t = off.telemetry();
        let json = format!(
            "{{\"num_layers\":{},\"max_layer_bytes\":{},\"pinned_host_bytes\":{},\"gpu_staging_bytes\":{},\"total_offloaded_bytes\":{},\"total_prefetched_bytes\":{}}}",
            t.num_layers,
            t.max_layer_bytes,
            t.pinned_host_bytes,
            t.gpu_staging_bytes,
            t.total_offloaded_bytes,
            t.total_prefetched_bytes,
        );
        write_c_string_buf(&json, out_buf, out_len)
    })
}

/// Free an `AsyncActivationOffloader` handle.
#[unsafe(no_mangle)]
pub extern "C" fn strata_py_offloader_free(handle: u64) -> i32 {
    with_state(|st| {
        st.offloaders
            .remove(&handle)
            .ok_or_else(|| format!("unknown offloader handle {handle}"))?;
        Ok(())
    })
}
