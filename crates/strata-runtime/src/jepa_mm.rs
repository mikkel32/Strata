#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 102 — GPU Runtime Wrappers for JEPA VICReg, `< 25 us` Outcome Value Head & 4-Modality Patchifiers.

use std::ffi::c_void;

use crate::gpu_ops::GpuKernelLib;
use crate::{DeviceBuffer, RuntimeError};

impl GpuKernelLib<'_> {
    /// M102 JEPA + VICReg Invariance + Variance Floor Forward.
    #[allow(clippy::too_many_arguments)]
    pub fn jepa_vicreg_fwd_async(
        &self,
        pred: &DeviceBuffer,
        target: &DeviceBuffer,
        mean_out: &DeviceBuffer,
        std_out: &DeviceBuffer,
        loss_out: &DeviceBuffer,
        n_rows: u32,
        d_dim: u32,
        var_gamma: f32,
        inv_w: f32,
        var_w: f32,
    ) -> Result<(), RuntimeError> {
        if n_rows == 0 || d_dim == 0 {
            return Ok(());
        }
        let mut p0 = pred.as_device_ptr();
        let mut p1 = target.as_device_ptr();
        let mut p2 = mean_out.as_device_ptr();
        let mut p3 = std_out.as_device_ptr();
        let mut p4 = loss_out.as_device_ptr();
        let (mut pn, mut pd) = (n_rows, d_dim);
        let (mut pg, mut pi, mut pv) = (var_gamma, inv_w, var_w);
        let mut params: [*mut c_void; 10] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut pn).cast(),
            (&raw mut pd).cast(),
            (&raw mut pg).cast(),
            (&raw mut pi).cast(),
            (&raw mut pv).cast(),
        ];
        self.launch_vision(
            "strata_rt_jepa_vicreg_fwd",
            (d_dim.div_ceil(4), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M102 JEPA + VICReg Exact Analytical Backward.
    #[allow(clippy::too_many_arguments)]
    pub fn jepa_vicreg_bwd_async(
        &self,
        pred: &DeviceBuffer,
        target: &DeviceBuffer,
        mean_in: &DeviceBuffer,
        std_in: &DeviceBuffer,
        d_pred: &DeviceBuffer,
        n_rows: u32,
        d_dim: u32,
        var_gamma: f32,
        inv_w: f32,
        var_w: f32,
        grad_scale: f32,
    ) -> Result<(), RuntimeError> {
        if n_rows == 0 || d_dim == 0 {
            return Ok(());
        }
        let mut p0 = pred.as_device_ptr();
        let mut p1 = target.as_device_ptr();
        let mut p2 = mean_in.as_device_ptr();
        let mut p3 = std_in.as_device_ptr();
        let mut p4 = d_pred.as_device_ptr();
        let (mut pn, mut pd) = (n_rows, d_dim);
        let (mut pg, mut pi, mut pv, mut ps) = (var_gamma, inv_w, var_w, grad_scale);
        let mut params: [*mut c_void; 11] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut pn).cast(),
            (&raw mut pd).cast(),
            (&raw mut pg).cast(),
            (&raw mut pi).cast(),
            (&raw mut pv).cast(),
            (&raw mut ps).cast(),
        ];
        let total = n_rows.saturating_mul(d_dim);
        self.launch_vision(
            "strata_rt_jepa_vicreg_bwd",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M102 Single-CTA `< 25 us` Outcome Value Head `V(h_t)` Forward (`h_dim <= 128`).
    #[allow(clippy::too_many_arguments)]
    pub fn jepa_value_head_fwd_async(
        &self,
        h: &DeviceBuffer,
        w1: &DeviceBuffer,
        b1: &DeviceBuffer,
        w2: &DeviceBuffer,
        b2: &DeviceBuffer,
        v_out: &DeviceBuffer,
        batch: u32,
        d_in: u32,
        h_dim: u32,
    ) -> Result<(), RuntimeError> {
        if h_dim > 128 {
            return Err(RuntimeError::InvalidArgument(format!(
                "jepa_value_head_fwd requires h_dim <= 128, got {h_dim}"
            )));
        }
        if batch == 0 || d_in == 0 || h_dim == 0 {
            return Ok(());
        }
        let mut p0 = h.as_device_ptr();
        let mut p1 = w1.as_device_ptr();
        let mut p2 = b1.as_device_ptr();
        let mut p3 = w2.as_device_ptr();
        let mut p4 = b2.as_device_ptr();
        let mut p5 = v_out.as_device_ptr();
        let (mut pb, mut pd, mut ph) = (batch, d_in, h_dim);
        let mut params: [*mut c_void; 9] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut p5).cast(),
            (&raw mut pb).cast(),
            (&raw mut pd).cast(),
            (&raw mut ph).cast(),
        ];
        self.launch_vision(
            "strata_rt_jepa_value_head_fwd",
            (batch, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M102 Direct `uint8` 2D Vision Patchifier Forward `[B, H, W, 3]` -> `[B, Py*Px, D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mm_vision_patch_u8_fwd_async(
        &self,
        img_u8: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: &DeviceBuffer,
        out: &DeviceBuffer,
        batch: u32,
        height: u32,
        width: u32,
        patch: u32,
        d_out: u32,
    ) -> Result<(), RuntimeError> {
        if batch == 0 || patch == 0 || height < patch || width < patch || d_out == 0 {
            return Ok(());
        }
        let n_patches = (height / patch).saturating_mul(width / patch);
        let mut p0 = img_u8.as_device_ptr();
        let mut p1 = weight.as_device_ptr();
        let mut p2 = bias.as_device_ptr();
        let mut p3 = out.as_device_ptr();
        let (mut pb, mut ph, mut pw, mut pp, mut pd) = (batch, height, width, patch, d_out);
        let mut params: [*mut c_void; 9] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut pb).cast(),
            (&raw mut ph).cast(),
            (&raw mut pw).cast(),
            (&raw mut pp).cast(),
            (&raw mut pd).cast(),
        ];
        self.launch_vision(
            "strata_rt_mm_vision_patch_u8_fwd",
            (batch.saturating_mul(n_patches), d_out.div_ceil(64), 1),
            (64, 1, 1),
            &mut params,
        )
    }

    /// M102 1D Strided Audio/Mel Patchifier Forward `[B, C, T]` -> `[B, T/S, D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mm_audio_patch_fwd_async(
        &self,
        audio: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: &DeviceBuffer,
        out: &DeviceBuffer,
        batch: u32,
        n_ch: u32,
        t_len: u32,
        stride: u32,
        d_out: u32,
    ) -> Result<(), RuntimeError> {
        if batch == 0 || n_ch == 0 || stride == 0 || t_len < stride || d_out == 0 {
            return Ok(());
        }
        let n_patches = t_len / stride;
        let mut p0 = audio.as_device_ptr();
        let mut p1 = weight.as_device_ptr();
        let mut p2 = bias.as_device_ptr();
        let mut p3 = out.as_device_ptr();
        let (mut pb, mut pc, mut pt, mut ps, mut pd) = (batch, n_ch, t_len, stride, d_out);
        let mut params: [*mut c_void; 9] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut pb).cast(),
            (&raw mut pc).cast(),
            (&raw mut pt).cast(),
            (&raw mut ps).cast(),
            (&raw mut pd).cast(),
        ];
        self.launch_vision(
            "strata_rt_mm_audio_patch_fwd",
            (batch.saturating_mul(n_patches), d_out.div_ceil(64), 1),
            (64, 1, 1),
            &mut params,
        )
    }

    /// M102 1D Strided Audio/Mel Patchifier Exact Analytical Input Backward (`d_audio`).
    #[allow(clippy::too_many_arguments)]
    pub fn mm_audio_patch_bwd_dx_async(
        &self,
        dy: &DeviceBuffer,
        weight: &DeviceBuffer,
        d_audio: &DeviceBuffer,
        batch: u32,
        n_ch: u32,
        t_len: u32,
        stride: u32,
        d_out: u32,
    ) -> Result<(), RuntimeError> {
        if batch == 0 || n_ch == 0 || stride == 0 || t_len < stride || d_out == 0 {
            return Ok(());
        }
        let mut p0 = dy.as_device_ptr();
        let mut p1 = weight.as_device_ptr();
        let mut p2 = d_audio.as_device_ptr();
        let (mut pb, mut pc, mut pt, mut ps, mut pd) = (batch, n_ch, t_len, stride, d_out);
        let mut params: [*mut c_void; 8] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut pb).cast(),
            (&raw mut pc).cast(),
            (&raw mut pt).cast(),
            (&raw mut ps).cast(),
            (&raw mut pd).cast(),
        ];
        let total = batch.saturating_mul(n_ch).saturating_mul(t_len);
        self.launch_vision(
            "strata_rt_mm_audio_patch_bwd_dx",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M102 CSR Rust AST / Call-Graph Residual Neighborhood Pool Forward.
    pub fn mm_ast_pool_fwd_async(
        &self,
        feat: &DeviceBuffer,
        row_off: &DeviceBuffer,
        col_idx: &DeviceBuffer,
        out: &DeviceBuffer,
        n_nodes: u32,
        d_dim: u32,
    ) -> Result<(), RuntimeError> {
        if n_nodes == 0 || d_dim == 0 {
            return Ok(());
        }
        let mut p0 = feat.as_device_ptr();
        let mut p1 = row_off.as_device_ptr();
        let mut p2 = col_idx.as_device_ptr();
        let mut p3 = out.as_device_ptr();
        let (mut pn, mut pd) = (n_nodes, d_dim);
        let mut params: [*mut c_void; 6] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut pn).cast(),
            (&raw mut pd).cast(),
        ];
        self.launch_vision(
            "strata_rt_mm_ast_pool_fwd",
            (n_nodes, d_dim.div_ceil(64), 1),
            (64, 1, 1),
            &mut params,
        )
    }

    /// M102 CSR Rust AST / Call-Graph Exact Atomic-Free Transpose-CSR Backward.
    #[allow(clippy::too_many_arguments)]
    pub fn mm_ast_pool_bwd_async(
        &self,
        dy: &DeviceBuffer,
        fwd_row_off: &DeviceBuffer,
        t_row_off: &DeviceBuffer,
        t_col_idx: &DeviceBuffer,
        d_feat: &DeviceBuffer,
        n_nodes: u32,
        d_dim: u32,
    ) -> Result<(), RuntimeError> {
        if n_nodes == 0 || d_dim == 0 {
            return Ok(());
        }
        let mut p0 = dy.as_device_ptr();
        let mut p1 = fwd_row_off.as_device_ptr();
        let mut p2 = t_row_off.as_device_ptr();
        let mut p3 = t_col_idx.as_device_ptr();
        let mut p4 = d_feat.as_device_ptr();
        let (mut pn, mut pd) = (n_nodes, d_dim);
        let mut params: [*mut c_void; 7] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut pn).cast(),
            (&raw mut pd).cast(),
        ];
        self.launch_vision(
            "strata_rt_mm_ast_pool_bwd",
            (n_nodes, d_dim.div_ceil(64), 1),
            (64, 1, 1),
            &mut params,
        )
    }
}
