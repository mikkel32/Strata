//! Milestone 33 — Typed Zero-Copy GPU Launch Wrappers for Strata 7.0 Vision & DINOv3 Kernels:
//! 1. Single-Kernel Zero-HBM Multi-Crop Augmentation + Tensor Core Patchify + iBOT Mask (Fwd & Bwd).
//! 2. Packed Varlen Block-Diagonal Bidirectional TC FlashAttention-2 + Fused 2D Axial RoPE (Fwd & Bwd).
//! 3. Fused ViT Epilogues (LayerNorm, Bias+LayerScale+Philox DropPath+Residual, Bias+GELU).

use std::ffi::c_void;

use crate::gpu_ops::GpuKernelLib;
use crate::{DeviceBuffer, RuntimeError};

impl<'a> GpuKernelLib<'a> {
    /// M33 Single-Kernel Zero-HBM Multi-Crop Augmentation + Tensor Core Patchify + iBOT Mask Fwd.
    #[allow(clippy::too_many_arguments)]
    pub fn vision_multicrop_patchify_fwd_async(
        &self,
        imgs_u8: &DeviceBuffer,
        crop_meta_i32: &DeviceBuffer,
        crop_aug_f32: &DeviceBuffer,
        tile_map_i32: &DeviceBuffer,
        w_half: &DeviceBuffer,
        bias_f32: &DeviceBuffer,
        cls_f32: &DeviceBuffer,
        reg_f32: &DeviceBuffer,
        mask_tok_f32: &DeviceBuffer,
        mask_u8: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        coords_f32: &DeviceBuffer,
        n_tiles: u32,
        h_in: u32,
        w_in: u32,
        patch_size: u32,
        d_model: u32,
    ) -> Result<(), RuntimeError> {
        if d_model == 0 || !d_model.is_multiple_of(64) {
            return Err(RuntimeError::InvalidArgument(format!(
                "vision_multicrop_patchify requires d_model % 64 == 0, got {d_model}"
            )));
        }
        let mut p0 = imgs_u8.as_device_ptr();
        let mut p1 = crop_meta_i32.as_device_ptr();
        let mut p2 = crop_aug_f32.as_device_ptr();
        let mut p3 = tile_map_i32.as_device_ptr();
        let mut p4 = w_half.as_device_ptr();
        let mut p5 = bias_f32.as_device_ptr();
        let mut p6 = cls_f32.as_device_ptr();
        let mut p7 = reg_f32.as_device_ptr();
        let mut p8 = mask_tok_f32.as_device_ptr();
        let mut p9 = mask_u8.as_device_ptr();
        let mut p10 = out_f32.as_device_ptr();
        let mut p11 = coords_f32.as_device_ptr();
        let (mut ph, mut pw, mut pp, mut pd) = (h_in, w_in, patch_size, d_model);
        let mut params: [*mut c_void; 16] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut p6 as *mut u64).cast(),
            (&mut p7 as *mut u64).cast(),
            (&mut p8 as *mut u64).cast(),
            (&mut p9 as *mut u64).cast(),
            (&mut p10 as *mut u64).cast(),
            (&mut p11 as *mut u64).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut pw as *mut u32).cast(),
            (&mut pp as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vision_multicrop_patchify_fwd",
            (n_tiles, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M33 Exact Zero-RGB-HBM Multi-Crop Patchify Backward:
    /// 1. Reduces token-level params (`dBias`, `dCls`, `dReg`, `dMaskTok`).
    /// 2. Extracts each unmasked augmented patch pixel **EXACTLY ONCE** into `x_half`
    ///    (`[TotalTokens, K_patch]` half; caller pre-zeros so special/masked rows stay 0)
    ///    for a single Tensor Core GEMM `dW = X^T @ dY`.
    #[allow(clippy::too_many_arguments)]
    pub fn vision_multicrop_patchify_bwd_async(
        &self,
        imgs_u8: &DeviceBuffer,
        crop_meta_i32: &DeviceBuffer,
        crop_aug_f32: &DeviceBuffer,
        tile_map_i32: &DeviceBuffer,
        dtok_f32: &DeviceBuffer,
        mask_u8: &DeviceBuffer,
        x_half: &DeviceBuffer,
        dbias_f32: &DeviceBuffer,
        dcls_f32: &DeviceBuffer,
        dreg_f32: &DeviceBuffer,
        dmask_f32: &DeviceBuffer,
        n_crops: u32,
        n_tiles: u32,
        num_regs: u32,
        h_in: u32,
        w_in: u32,
        patch_size: u32,
        d_model: u32,
    ) -> Result<(), RuntimeError> {
        // 1. Zero tiny token-param grad buffers & crop-parallel reduce across all SMs!
        self.fill_f32(dbias_f32, 0.0, d_model)?;
        self.fill_f32(dcls_f32, 0.0, d_model)?;
        if num_regs > 0 {
            self.fill_f32(dreg_f32, 0.0, num_regs * d_model)?;
        }
        self.fill_f32(dmask_f32, 0.0, d_model)?;
        {
            let mut p0 = dtok_f32.as_device_ptr();
            let mut p1 = crop_meta_i32.as_device_ptr();
            let mut p2 = mask_u8.as_device_ptr();
            let mut p3 = dbias_f32.as_device_ptr();
            let mut p4 = dcls_f32.as_device_ptr();
            let mut p5 = dreg_f32.as_device_ptr();
            let mut p6 = dmask_f32.as_device_ptr();
            let (mut nc, mut nr, mut pd) = (n_crops, num_regs, d_model);
            let mut params: [*mut c_void; 10] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(),
                (&mut p4 as *mut u64).cast(),
                (&mut p5 as *mut u64).cast(),
                (&mut p6 as *mut u64).cast(),
                (&mut nc as *mut u32).cast(),
                (&mut nr as *mut u32).cast(),
                (&mut pd as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_vision_patchify_bwd_tokens",
                (d_model.div_ceil(128), n_crops, 1),
                (128, 1, 1),
                &mut params,
            )?;
        }
        // 2. 1-sample-per-pixel unmasked patch extractor -> x_half [TotalTokens, P*P*3]
        let mut p0 = imgs_u8.as_device_ptr();
        let mut p1 = crop_meta_i32.as_device_ptr();
        let mut p2 = crop_aug_f32.as_device_ptr();
        let mut p3 = tile_map_i32.as_device_ptr();
        let mut p4 = mask_u8.as_device_ptr();
        let mut p5 = x_half.as_device_ptr();
        let (mut ph, mut pw, mut pp) = (h_in, w_in, patch_size);
        let mut params: [*mut c_void; 9] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut pw as *mut u32).cast(),
            (&mut pp as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vision_patchify_bwd_extract",
            (n_tiles, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M33 Packed Varlen Block-Diagonal Bidirectional TC FlashAttention-2 + Fused 2D Axial RoPE Fwd (`D=64`).
    #[allow(clippy::too_many_arguments)]
    pub fn varlen_vit_attn_tc_fwd_d64_async(
        &self,
        q_half: &DeviceBuffer,
        k_half: &DeviceBuffer,
        v_half: &DeviceBuffer,
        o_half: &DeviceBuffer,
        lse_f32: &DeviceBuffer,
        cu_seqlens_u32: &DeviceBuffer,
        tile_map_u32: &DeviceBuffer,
        coords_f32: &DeviceBuffer,
        inv_freq_f32: &DeviceBuffer,
        n_tiles: u32,
        heads: u32,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = q_half.as_device_ptr();
        let mut p1 = k_half.as_device_ptr();
        let mut p2 = v_half.as_device_ptr();
        let mut p3 = o_half.as_device_ptr();
        let mut p4 = lse_f32.as_device_ptr();
        let mut p5 = cu_seqlens_u32.as_device_ptr();
        let mut p6 = tile_map_u32.as_device_ptr();
        let mut p7 = coords_f32.as_device_ptr();
        let mut p8 = inv_freq_f32.as_device_ptr();
        let mut ph = heads;
        let mut ps = scale;
        let mut params: [*mut c_void; 11] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut p6 as *mut u64).cast(),
            (&mut p7 as *mut u64).cast(),
            (&mut p8 as *mut u64).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut ps as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_varlen_vit_attn_tc_fwd_d64",
            (n_tiles, heads, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M33 Packed Varlen Bidirectional 5-MMA TC FlashAttn-2 Backward + Fused Inverse 2D Axial RoPE (`D=64`).
    /// `dk_half` & `dv_half` are stored directly in half (`f16` on `sm_75`, `bf16` on `sm_80+`) for 2x lower VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn varlen_vit_attn_tc_bwd_d64_async(
        &self,
        q_half: &DeviceBuffer,
        k_half: &DeviceBuffer,
        v_half: &DeviceBuffer,
        o_half: &DeviceBuffer,
        do_half: &DeviceBuffer,
        lse_f32: &DeviceBuffer,
        drow_f32: &DeviceBuffer,
        dq_f32: &DeviceBuffer,
        dk_half: &DeviceBuffer,
        dv_half: &DeviceBuffer,
        cu_seqlens_u32: &DeviceBuffer,
        tile_map_u32: &DeviceBuffer,
        coords_f32: &DeviceBuffer,
        inv_freq_f32: &DeviceBuffer,
        total_tokens: u32,
        n_tiles: u32,
        heads: u32,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        // 1. Zero dQ_f32 asynchronously on active stream
        self.fill_f32(dq_f32, 0.0, total_tokens * heads * 64)?;
        // 2. Compute D_row[tok, h] = dot(O, dO)
        {
            let mut p0 = o_half.as_device_ptr();
            let mut p1 = do_half.as_device_ptr();
            let mut p2 = drow_f32.as_device_ptr();
            let (mut pt, mut ph) = (total_tokens, heads);
            let mut params: [*mut c_void; 5] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut pt as *mut u32).cast(),
                (&mut ph as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_varlen_vit_attn_bwd_prep",
                (total_tokens, heads, 1),
                (32, 1, 1),
                &mut params,
            )?;
        }
        // 3. 5-MMA bidirectional backward + fused inverse 2D Axial RoPE on dQ & dK!
        let mut p0 = q_half.as_device_ptr();
        let mut p1 = k_half.as_device_ptr();
        let mut p2 = v_half.as_device_ptr();
        let mut p3 = do_half.as_device_ptr();
        let mut p4 = lse_f32.as_device_ptr();
        let mut p5 = drow_f32.as_device_ptr();
        let mut p6 = dq_f32.as_device_ptr();
        let mut p7 = dk_half.as_device_ptr();
        let mut p8 = dv_half.as_device_ptr();
        let mut p9 = cu_seqlens_u32.as_device_ptr();
        let mut p10 = tile_map_u32.as_device_ptr();
        let mut p11 = coords_f32.as_device_ptr();
        let mut p12 = inv_freq_f32.as_device_ptr();
        let mut ph = heads;
        let mut ps = scale;
        let mut params: [*mut c_void; 15] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut p6 as *mut u64).cast(),
            (&mut p7 as *mut u64).cast(),
            (&mut p8 as *mut u64).cast(),
            (&mut p9 as *mut u64).cast(),
            (&mut p10 as *mut u64).cast(),
            (&mut p11 as *mut u64).cast(),
            (&mut p12 as *mut u64).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut ps as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_varlen_vit_attn_tc_bwd_d64",
            (n_tiles, heads, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M33 Fused Warp-Shuffle LayerNorm Forward.
    #[allow(clippy::too_many_arguments)]
    pub fn vit_layernorm_fwd_async(
        &self,
        x: &DeviceBuffer,
        gamma: &DeviceBuffer,
        beta: &DeviceBuffer,
        y: &DeviceBuffer,
        mean: &DeviceBuffer,
        rstd: &DeviceBuffer,
        n: u32,
        d: u32,
        eps: f32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = x.as_device_ptr();
        let mut p1 = gamma.as_device_ptr();
        let mut p2 = beta.as_device_ptr();
        let mut p3 = y.as_device_ptr();
        let mut p4 = mean.as_device_ptr();
        let mut p5 = rstd.as_device_ptr();
        let (mut pn, mut pd, mut pe) = (n, d, eps);
        let mut params: [*mut c_void; 9] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pe as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_layernorm_fwd",
            (n, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M33 Fused Warp-Shuffle LayerNorm Backward (zeros `dgamma` & `dbeta` on stream first).
    #[allow(clippy::too_many_arguments)]
    pub fn vit_layernorm_bwd_async(
        &self,
        dy: &DeviceBuffer,
        x: &DeviceBuffer,
        gamma: &DeviceBuffer,
        mean: &DeviceBuffer,
        rstd: &DeviceBuffer,
        dx: &DeviceBuffer,
        dgamma: &DeviceBuffer,
        dbeta: &DeviceBuffer,
        n: u32,
        d: u32,
    ) -> Result<(), RuntimeError> {
        self.fill_f32(dgamma, 0.0, d)?;
        self.fill_f32(dbeta, 0.0, d)?;
        let mut p0 = dy.as_device_ptr();
        let mut p1 = x.as_device_ptr();
        let mut p2 = gamma.as_device_ptr();
        let mut p3 = mean.as_device_ptr();
        let mut p4 = rstd.as_device_ptr();
        let mut p5 = dx.as_device_ptr();
        let mut p6 = dgamma.as_device_ptr();
        let mut p7 = dbeta.as_device_ptr();
        let (mut pn, mut pd) = (n, d);
        let mut params: [*mut c_void; 10] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut p6 as *mut u64).cast(),
            (&mut p7 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_layernorm_bwd",
            (n, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M33 Single-Pass Fused Bias + LayerScale + Philox DropPath + Residual Add Forward.
    #[allow(clippy::too_many_arguments)]
    pub fn vit_layerscale_droppath_res_fwd_async(
        &self,
        x: &DeviceBuffer,
        residual: &DeviceBuffer,
        bias_ptr: u64,
        gamma: &DeviceBuffer,
        tok_to_sample_ptr: u64,
        out: &DeviceBuffer,
        n_tokens: u32,
        d: u32,
        drop_prob: f32,
        seed_lo: u32,
        seed_hi: u32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = x.as_device_ptr();
        let mut p1 = residual.as_device_ptr();
        let mut p2 = bias_ptr;
        let mut p3 = gamma.as_device_ptr();
        let mut p4 = tok_to_sample_ptr;
        let mut p5 = out.as_device_ptr();
        let (mut pn, mut pd, mut pdrop, mut ps0, mut ps1) =
            (n_tokens, d, drop_prob, seed_lo, seed_hi);
        let mut params: [*mut c_void; 11] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pdrop as *mut f32).cast(),
            (&mut ps0 as *mut u32).cast(),
            (&mut ps1 as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_layerscale_droppath_res_fwd",
            (d.div_ceil(128), n_tokens, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M33 Single-Pass Fused Bias + LayerScale + Philox DropPath + Residual Backward.
    #[allow(clippy::too_many_arguments)]
    pub fn vit_layerscale_droppath_res_bwd_async(
        &self,
        dout: &DeviceBuffer,
        x: &DeviceBuffer,
        bias_ptr: u64,
        gamma: &DeviceBuffer,
        tok_to_sample_ptr: u64,
        dx: &DeviceBuffer,
        dgamma: &DeviceBuffer,
        dbias: Option<&DeviceBuffer>,
        n_tokens: u32,
        d: u32,
        drop_prob: f32,
        seed_lo: u32,
        seed_hi: u32,
    ) -> Result<(), RuntimeError> {
        self.fill_f32(dgamma, 0.0, d)?;
        if let Some(db) = dbias {
            self.fill_f32(db, 0.0, d)?;
        }
        let mut p0 = dout.as_device_ptr();
        let mut p1 = x.as_device_ptr();
        let mut p2 = bias_ptr;
        let mut p3 = gamma.as_device_ptr();
        let mut p4 = tok_to_sample_ptr;
        let mut p5 = dx.as_device_ptr();
        let mut p6 = dgamma.as_device_ptr();
        let mut p7 = dbias.map_or(0_u64, DeviceBuffer::as_device_ptr);
        let (mut pn, mut pd, mut pdrop, mut ps0, mut ps1) =
            (n_tokens, d, drop_prob, seed_lo, seed_hi);
        let mut params: [*mut c_void; 13] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut p6 as *mut u64).cast(),
            (&mut p7 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pdrop as *mut f32).cast(),
            (&mut ps0 as *mut u32).cast(),
            (&mut ps1 as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_layerscale_droppath_res_bwd",
            (d.div_ceil(128), n_tokens, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M33 Fused Bias + GELU Forward.
    pub fn vit_gelu_bias_fwd_async(
        &self,
        x: &DeviceBuffer,
        bias_ptr: u64,
        out: &DeviceBuffer,
        n: u32,
        d: u32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = x.as_device_ptr();
        let mut p1 = bias_ptr;
        let mut p2 = out.as_device_ptr();
        let (mut pn, mut pd) = (n, d);
        let mut params: [*mut c_void; 5] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_gelu_bias_fwd",
            ((n * d).div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M33 Fused Bias + GELU Backward.
    #[allow(clippy::too_many_arguments)]
    pub fn vit_gelu_bias_bwd_async(
        &self,
        dy: &DeviceBuffer,
        x: &DeviceBuffer,
        bias_ptr: u64,
        dx: &DeviceBuffer,
        dbias: Option<&DeviceBuffer>,
        n: u32,
        d: u32,
    ) -> Result<(), RuntimeError> {
        if let Some(db) = dbias {
            self.fill_f32(db, 0.0, d)?;
        }
        let mut p0 = dy.as_device_ptr();
        let mut p1 = x.as_device_ptr();
        let mut p2 = bias_ptr;
        let mut p3 = dx.as_device_ptr();
        let mut p4 = dbias.map_or(0_u64, DeviceBuffer::as_device_ptr);
        let (mut pn, mut pd) = (n, d);
        let mut params: [*mut c_void; 7] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_gelu_bias_bwd",
            ((n * d).div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }
}
