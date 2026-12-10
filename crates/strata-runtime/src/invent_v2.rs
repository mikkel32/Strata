#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 103 — GPU Runtime Launchers for `strata invent v2` Joint Block+Loss PTX Kernels.

use std::ffi::c_void;

use crate::gpu_ops::GpuKernelLib;
use crate::{DeviceBuffer, RuntimeError};

impl GpuKernelLib<'_> {
    /// M103 Joint-v2 Core Forward (`d_dim` must be divisible by 4).
    #[allow(clippy::too_many_arguments)]
    pub fn invent_v2_core_fwd_async(
        &self,
        x: &DeviceBuffer,
        u: &DeviceBuffer,
        g: &DeviceBuffer,
        fast: &DeviceBuffer,
        y: &DeviceBuffer,
        n_rows: u32,
        d_dim: u32,
        alpha_gate: f32,
        bias_gate: f32,
        couple_beta: f32,
        fwht_mix: f32,
    ) -> Result<(), RuntimeError> {
        if n_rows == 0 || d_dim == 0 {
            return Ok(());
        }
        if !d_dim.is_multiple_of(4) {
            return Err(RuntimeError::InvalidArgument(format!(
                "invent_v2_core_fwd requires d_dim % 4 == 0, got {d_dim}"
            )));
        }
        let mut p0 = x.as_device_ptr();
        let mut p1 = u.as_device_ptr();
        let mut p2 = g.as_device_ptr();
        let mut p3 = fast.as_device_ptr();
        let mut p4 = y.as_device_ptr();
        let (mut pn, mut pd) = (n_rows, d_dim);
        let (mut pa, mut pb, mut pc, mut pf) = (alpha_gate, bias_gate, couple_beta, fwht_mix);
        let mut params: [*mut c_void; 11] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut pn).cast(),
            (&raw mut pd).cast(),
            (&raw mut pa).cast(),
            (&raw mut pb).cast(),
            (&raw mut pc).cast(),
            (&raw mut pf).cast(),
        ];
        self.launch_vision(
            "strata_rt_invent_v2_core_fwd",
            (n_rows, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M103 Joint-v2 Core Exact Analytical Backward (`d_dim` must be divisible by 4).
    #[allow(clippy::too_many_arguments)]
    pub fn invent_v2_core_bwd_async(
        &self,
        dy: &DeviceBuffer,
        x: &DeviceBuffer,
        u: &DeviceBuffer,
        g: &DeviceBuffer,
        dx: &DeviceBuffer,
        du: &DeviceBuffer,
        dg: &DeviceBuffer,
        dfast: &DeviceBuffer,
        n_rows: u32,
        d_dim: u32,
        alpha_gate: f32,
        bias_gate: f32,
        couple_beta: f32,
        fwht_mix: f32,
    ) -> Result<(), RuntimeError> {
        if n_rows == 0 || d_dim == 0 {
            return Ok(());
        }
        if !d_dim.is_multiple_of(4) {
            return Err(RuntimeError::InvalidArgument(format!(
                "invent_v2_core_bwd requires d_dim % 4 == 0, got {d_dim}"
            )));
        }
        let mut p0 = dy.as_device_ptr();
        let mut p1 = x.as_device_ptr();
        let mut p2 = u.as_device_ptr();
        let mut p3 = g.as_device_ptr();
        let mut p4 = dx.as_device_ptr();
        let mut p5 = du.as_device_ptr();
        let mut p6 = dg.as_device_ptr();
        let mut p7 = dfast.as_device_ptr();
        let (mut pn, mut pd) = (n_rows, d_dim);
        let (mut pa, mut pb, mut pc, mut pf) = (alpha_gate, bias_gate, couple_beta, fwht_mix);
        let mut params: [*mut c_void; 14] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut p5).cast(),
            (&raw mut p6).cast(),
            (&raw mut p7).cast(),
            (&raw mut pn).cast(),
            (&raw mut pd).cast(),
            (&raw mut pa).cast(),
            (&raw mut pb).cast(),
            (&raw mut pc).cast(),
            (&raw mut pf).cast(),
        ];
        self.launch_vision(
            "strata_rt_invent_v2_core_bwd",
            (n_rows, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M103 Joint-v2 Surprise Loss Shaper Forward.
    #[allow(clippy::too_many_arguments)]
    pub fn invent_v2_loss_weight_fwd_async(
        &self,
        ce: &DeviceBuffer,
        out: &DeviceBuffer,
        n: u32,
        surp_w: f32,
        scale: f32,
        anchor: f32,
    ) -> Result<(), RuntimeError> {
        if n == 0 {
            return Ok(());
        }
        let mut p0 = ce.as_device_ptr();
        let mut p1 = out.as_device_ptr();
        let mut pn = n;
        let (mut pw, mut ps, mut pa) = (surp_w, scale, anchor);
        let mut params: [*mut c_void; 6] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut pn).cast(),
            (&raw mut pw).cast(),
            (&raw mut ps).cast(),
            (&raw mut pa).cast(),
        ];
        self.launch_vision(
            "strata_rt_invent_v2_loss_weight_fwd",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M103 Joint-v2 Surprise Loss Shaper Exact Analytical Backward.
    #[allow(clippy::too_many_arguments)]
    pub fn invent_v2_loss_weight_bwd_async(
        &self,
        dout: &DeviceBuffer,
        ce: &DeviceBuffer,
        dce: &DeviceBuffer,
        n: u32,
        surp_w: f32,
        scale: f32,
        anchor: f32,
    ) -> Result<(), RuntimeError> {
        if n == 0 {
            return Ok(());
        }
        let mut p0 = dout.as_device_ptr();
        let mut p1 = ce.as_device_ptr();
        let mut p2 = dce.as_device_ptr();
        let mut pn = n;
        let (mut pw, mut ps, mut pa) = (surp_w, scale, anchor);
        let mut params: [*mut c_void; 7] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut pn).cast(),
            (&raw mut pw).cast(),
            (&raw mut ps).cast(),
            (&raw mut pa).cast(),
        ];
        self.launch_vision(
            "strata_rt_invent_v2_loss_weight_bwd",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }
}
