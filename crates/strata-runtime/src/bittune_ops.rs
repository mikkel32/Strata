#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 73 — `Strata-BitTune` Runtime Launcher for Zero-Spill Fused DoRA Kernels.

use std::ffi::c_void;

use strata_codegen_ptx::emit_bittune_only_ptx;

use crate::{CuDevicePtr, CuFunction, CuStream, CudaSession, LoadedModule, RuntimeError};

/// Loaded GPU kernel handles for Milestone 73 `Strata-BitTune` fused DoRA operations.
#[derive(Debug)]
pub struct BitTuneModule {
    _module: LoadedModule,
    f_row_norm: CuFunction,
    f_fwd_f32: CuFunction,
    f_fwd_f16: CuFunction,
    f_bwd_f32: CuFunction,
}

impl BitTuneModule {
    /// Compile and load the 4 zero-spill `Strata-BitTune` DoRA kernels on `session`.
    pub fn load(session: &CudaSession) -> Result<Self, RuntimeError> {
        let target = session
            .device
            .best_ptx_target()
            .ok_or(RuntimeError::NoCudaDevice)?;
        let ptx = emit_bittune_only_ptx(target)
            .map_err(|e| RuntimeError::InvalidArgument(format!("BitTune PTX emit failed: {e}")))?;
        let module = session.load_ptx(&ptx)?;
        let f_row_norm = session.get_function(&module, "strata_bittune_dora_row_norm_f32")?;
        let f_fwd_f32 = session.get_function(&module, "strata_bittune_dora_epilogue_fwd_f32")?;
        let f_fwd_f16 = session.get_function(&module, "strata_bittune_dora_epilogue_fwd_f16")?;
        let f_bwd_f32 = session.get_function(&module, "strata_bittune_dora_epilogue_bwd_f32")?;
        Ok(Self {
            _module: module,
            f_row_norm,
            f_fwd_f32,
            f_fwd_f16,
            f_bwd_f32,
        })
    }

    /// Launch exact rank-`r` DoRA row-norm kernel on `stream`.
    ///
    /// # Safety
    /// Caller guarantees device pointers match `out_dim` and `rank` on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_row_norm_f32(
        &self,
        session: &CudaSession,
        mut w0_norm_sq: CuDevicePtr,
        mut b_ptr: CuDevicePtr,
        mut wa_ptr: CuDevicePtr,
        mut bga_ptr: CuDevicePtr,
        mut out_norm: CuDevicePtr,
        mut out_dim: u32,
        mut rank: u32,
        mut scale: f32,
        mut eps_sq: f32,
        stream: CuStream,
    ) -> Result<(), RuntimeError> {
        let mut args: [*mut c_void; 9] = [
            (&mut w0_norm_sq as *mut CuDevicePtr).cast(),
            (&mut b_ptr as *mut CuDevicePtr).cast(),
            (&mut wa_ptr as *mut CuDevicePtr).cast(),
            (&mut bga_ptr as *mut CuDevicePtr).cast(),
            (&mut out_norm as *mut CuDevicePtr).cast(),
            (&mut out_dim as *mut u32).cast(),
            (&mut rank as *mut u32).cast(),
            (&mut scale as *mut f32).cast(),
            (&mut eps_sq as *mut f32).cast(),
        ];
        // SAFETY: forwarded from caller contract.
        unsafe {
            session.launch_function_on_stream(
                self.f_row_norm,
                (out_dim.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Launch fused DoRA forward epilogue (`FP32` or `FP16`) on `stream`.
    ///
    /// # Safety
    /// Caller guarantees device pointers match `[m_rows, out_dim]` on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_epilogue_fwd(
        &self,
        session: &CudaSession,
        mut y_base: CuDevicePtr,
        mut y_lora: CuDevicePtr,
        mut m_vec: CuDevicePtr,
        mut col_norm: CuDevicePtr,
        mut y_out: CuDevicePtr,
        mut m_rows: u32,
        mut out_dim: u32,
        mut eps: f32,
        is_f16: bool,
        stream: CuStream,
    ) -> Result<(), RuntimeError> {
        let func = if is_f16 {
            self.f_fwd_f16
        } else {
            self.f_fwd_f32
        };
        let mut args: [*mut c_void; 8] = [
            (&mut y_base as *mut CuDevicePtr).cast(),
            (&mut y_lora as *mut CuDevicePtr).cast(),
            (&mut m_vec as *mut CuDevicePtr).cast(),
            (&mut col_norm as *mut CuDevicePtr).cast(),
            (&mut y_out as *mut CuDevicePtr).cast(),
            (&mut m_rows as *mut u32).cast(),
            (&mut out_dim as *mut u32).cast(),
            (&mut eps as *mut f32).cast(),
        ];
        // SAFETY: forwarded from caller contract.
        unsafe {
            session.launch_function_on_stream(
                func,
                (out_dim.div_ceil(256), m_rows, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Launch zero-atomic fused DoRA backward epilogue (`FP32`) on `stream`.
    ///
    /// # Safety
    /// Caller guarantees device pointers match `[m_rows, out_dim]` on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_epilogue_bwd_f32(
        &self,
        session: &CudaSession,
        mut dy: CuDevicePtr,
        mut y_base: CuDevicePtr,
        mut y_lora: CuDevicePtr,
        mut m_vec: CuDevicePtr,
        mut col_norm: CuDevicePtr,
        mut d_raw: CuDevicePtr,
        mut d_m: CuDevicePtr,
        mut d_col_norm: CuDevicePtr,
        mut m_rows: u32,
        mut out_dim: u32,
        mut eps: f32,
        stream: CuStream,
    ) -> Result<(), RuntimeError> {
        let mut args: [*mut c_void; 11] = [
            (&mut dy as *mut CuDevicePtr).cast(),
            (&mut y_base as *mut CuDevicePtr).cast(),
            (&mut y_lora as *mut CuDevicePtr).cast(),
            (&mut m_vec as *mut CuDevicePtr).cast(),
            (&mut col_norm as *mut CuDevicePtr).cast(),
            (&mut d_raw as *mut CuDevicePtr).cast(),
            (&mut d_m as *mut CuDevicePtr).cast(),
            (&mut d_col_norm as *mut CuDevicePtr).cast(),
            (&mut m_rows as *mut u32).cast(),
            (&mut out_dim as *mut u32).cast(),
            (&mut eps as *mut f32).cast(),
        ];
        // SAFETY: forwarded from caller contract.
        unsafe {
            session.launch_function_on_stream(
                self.f_bwd_f32,
                (out_dim.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }
}
