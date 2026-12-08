#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 73 — C-ABI FFI Exports for `Strata-BitTune` Zero-Spill Fused DoRA Kernels.

use strata_runtime::CudaSession;
use strata_runtime::bittune_ops::BitTuneModule;

use crate::{raw_stream, with_state};

pub(crate) type LoadedBitTune = BitTuneModule;

fn ensure_bittune<'a>(
    session: &CudaSession,
    slot: &'a mut Option<BitTuneModule>,
) -> Result<&'a BitTuneModule, String> {
    if slot.is_none() {
        *slot = Some(BitTuneModule::load(session).map_err(|e| e.to_string())?);
    }
    slot.as_ref()
        .ok_or_else(|| "BitTune module unavailable".to_owned())
}

/// Fused rank-`r` DoRA exact row-norm without materializing `[out_dim, in_dim]`.
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_bittune_dora_row_norm_f32(
    w0_norm_sq: u64,
    b_ptr: u64,
    wa_ptr: u64,
    bga_ptr: u64,
    out_norm: u64,
    out_dim: u32,
    rank: u32,
    scale: f32,
    eps_sq: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let session_ptr = st.session_ptr;
        // SAFETY: `session_ptr` is valid for the lifetime of `StrataPyState`.
        let session = unsafe { &*session_ptr };
        let bt = ensure_bittune(session, &mut st.bittune_mod)?;
        // SAFETY: Caller guarantees device pointers match `out_dim` and `rank` on `stream`.
        unsafe {
            bt.launch_row_norm_f32(
                session,
                w0_norm_sq,
                b_ptr,
                wa_ptr,
                bga_ptr,
                out_norm,
                out_dim,
                rank,
                scale,
                eps_sq,
                raw_stream(stream),
            )
        }
        .map_err(|e| e.to_string())
    })
}

/// Fused DoRA forward epilogue (`FP32` or `FP16`): `Y = (Y_base + Y_lora) * (m / (col_norm + eps))`.
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_bittune_dora_epilogue_fwd(
    y_base: u64,
    y_lora: u64,
    m_vec: u64,
    col_norm: u64,
    y_out: u64,
    m_rows: u32,
    out_dim: u32,
    eps: f32,
    is_f16: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let session_ptr = st.session_ptr;
        let session = unsafe { &*session_ptr };
        let bt = ensure_bittune(session, &mut st.bittune_mod)?;
        // SAFETY: Caller guarantees device pointers match `[m_rows, out_dim]` on `stream`.
        unsafe {
            bt.launch_epilogue_fwd(
                session,
                y_base,
                y_lora,
                m_vec,
                col_norm,
                y_out,
                m_rows,
                out_dim,
                eps,
                is_f16 != 0,
                raw_stream(stream),
            )
        }
        .map_err(|e| e.to_string())
    })
}

/// Zero-atomic fused DoRA backward epilogue (`FP32`): computes `d_raw`, `d_m`, `d_col_norm` in 1 pass.
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_bittune_dora_epilogue_bwd_f32(
    dy: u64,
    y_base: u64,
    y_lora: u64,
    m_vec: u64,
    col_norm: u64,
    d_raw: u64,
    d_m: u64,
    d_col_norm: u64,
    m_rows: u32,
    out_dim: u32,
    eps: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let session_ptr = st.session_ptr;
        let session = unsafe { &*session_ptr };
        let bt = ensure_bittune(session, &mut st.bittune_mod)?;
        // SAFETY: Caller guarantees device pointers match `[m_rows, out_dim]` on `stream`.
        unsafe {
            bt.launch_epilogue_bwd_f32(
                session,
                dy,
                y_base,
                y_lora,
                m_vec,
                col_norm,
                d_raw,
                d_m,
                d_col_norm,
                m_rows,
                out_dim,
                eps,
                raw_stream(stream),
            )
        }
        .map_err(|e| e.to_string())
    })
}
