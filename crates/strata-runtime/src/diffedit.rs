//! Milestone 99 — Parallel Masked Block Diffusion (`Strata-DiffEdit`) GPU Runtime Wrappers.

use std::ffi::c_void;

use crate::gpu_ops::GpuKernelLib;
use crate::{DeviceBuffer, RuntimeError};

impl GpuKernelLib<'_> {
    /// M99 Masked Diffusion ELBO Forward (`loss[i] = mask[i] * inv_t[i] * CE(logits[i], y[i])`).
    #[allow(clippy::too_many_arguments)]
    pub fn diffedit_elbo_fwd_async(
        &self,
        logits: &DeviceBuffer,
        targets: &DeviceBuffer,
        mask: &DeviceBuffer,
        inv_t: &DeviceBuffer,
        loss_out: &DeviceBuffer,
        lse_out: &DeviceBuffer,
        n_tok: u32,
        vocab: u32,
    ) -> Result<(), RuntimeError> {
        if n_tok == 0 || vocab == 0 {
            return Ok(());
        }
        let mut p0 = logits.as_device_ptr();
        let mut p1 = targets.as_device_ptr();
        let mut p2 = mask.as_device_ptr();
        let mut p3 = inv_t.as_device_ptr();
        let mut p4 = loss_out.as_device_ptr();
        let mut p5 = lse_out.as_device_ptr();
        let (mut pn, mut pv) = (n_tok, vocab);
        let mut params: [*mut c_void; 8] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut p5).cast(),
            (&raw mut pn).cast(),
            (&raw mut pv).cast(),
        ];
        self.launch_vision(
            "strata_rt_diffedit_elbo_fwd",
            (n_tok.div_ceil(4), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M99 Masked Diffusion ELBO Exact Analytical Backward.
    #[allow(clippy::too_many_arguments)]
    pub fn diffedit_elbo_bwd_async(
        &self,
        logits: &DeviceBuffer,
        targets: &DeviceBuffer,
        mask: &DeviceBuffer,
        inv_t: &DeviceBuffer,
        lse: &DeviceBuffer,
        dloss: &DeviceBuffer,
        dlogits: &DeviceBuffer,
        n_tok: u32,
        vocab: u32,
    ) -> Result<(), RuntimeError> {
        if n_tok == 0 || vocab == 0 {
            return Ok(());
        }
        let mut p0 = logits.as_device_ptr();
        let mut p1 = targets.as_device_ptr();
        let mut p2 = mask.as_device_ptr();
        let mut p3 = inv_t.as_device_ptr();
        let mut p4 = lse.as_device_ptr();
        let mut p5 = dloss.as_device_ptr();
        let mut p6 = dlogits.as_device_ptr();
        let (mut pn, mut pv) = (n_tok, vocab);
        let mut params: [*mut c_void; 9] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut p5).cast(),
            (&raw mut p6).cast(),
            (&raw mut pn).cast(),
            (&raw mut pv).cast(),
        ];
        self.launch_vision(
            "strata_rt_diffedit_elbo_bwd",
            (n_tok, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M99 100% GPU Confidence-Ordered Parallel Unmasking Step (`span_len <= 256`).
    #[allow(clippy::too_many_arguments)]
    pub fn diffedit_conf_remask_step_async(
        &self,
        logits: &DeviceBuffer,
        tokens: &DeviceBuffer,
        conf_out: &DeviceBuffer,
        batch: u32,
        span_len: u32,
        vocab: u32,
        mask_id: u32,
        n_unmask: u32,
    ) -> Result<(), RuntimeError> {
        if span_len > 256 {
            return Err(RuntimeError::InvalidArgument(format!(
                "diffedit_conf_remask_step requires span_len <= 256, got {span_len}"
            )));
        }
        if batch == 0 || span_len == 0 || vocab == 0 {
            return Ok(());
        }
        let mut p0 = logits.as_device_ptr();
        let mut p1 = tokens.as_device_ptr();
        let mut p2 = conf_out.as_device_ptr();
        let (mut pb, mut pl, mut pv, mut pm, mut pu) = (batch, span_len, vocab, mask_id, n_unmask);
        let mut params: [*mut c_void; 8] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut pb).cast(),
            (&raw mut pl).cast(),
            (&raw mut pv).cast(),
            (&raw mut pm).cast(),
            (&raw mut pu).cast(),
        ];
        self.launch_vision(
            "strata_rt_diffedit_conf_remask_step",
            (batch, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }
}
