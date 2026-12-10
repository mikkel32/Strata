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

    /// M33/M38 FA4 Packed Varlen Block-Diagonal Bidirectional TC Attention + Fused 2D Axial RoPE Fwd
    /// supporting universal `head_dim in {64, 80, 96, 128}` and zero-copy packed-QKV `qkv_row_stride_elems`.
    #[allow(clippy::too_many_arguments)]
    pub fn varlen_vit_attn_tc_fwd_async(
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
        head_dim: u32,
        qkv_row_stride_elems: u32,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        let sym = match head_dim {
            64 => "strata_rt_varlen_vit_attn_tc_fwd_d64",
            80 => "strata_rt_varlen_vit_attn_tc_fwd_d80",
            96 => "strata_rt_varlen_vit_attn_tc_fwd_d96",
            128 => "strata_rt_varlen_vit_attn_tc_fwd_d128",
            other => {
                return Err(RuntimeError::InvalidArgument(format!(
                    "varlen_vit_attn_tc_fwd requires head_dim in {{64, 80, 96, 128}}, got {other}"
                )));
            }
        };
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
        let mut pstride = qkv_row_stride_elems;
        let mut ps = scale;
        let mut params: [*mut c_void; 12] = [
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
            (&mut pstride as *mut u32).cast(),
            (&mut ps as *mut f32).cast(),
        ];
        self.launch_vision(sym, (n_tiles, heads, 1), (128, 1, 1), &mut params)
    }

    /// Compatibility helper for `D=64` contiguous `[Tot, H, 64]` Varlen ViT Attention Fwd.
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
        self.varlen_vit_attn_tc_fwd_async(
            q_half,
            k_half,
            v_half,
            o_half,
            lse_f32,
            cu_seqlens_u32,
            tile_map_u32,
            coords_f32,
            inv_freq_f32,
            n_tiles,
            heads,
            64,
            heads * 64,
            scale,
        )
    }

    /// M33/M38 FA4 Packed Varlen Bidirectional 5-MMA TC Backward + Deferred Single-Pass `dQ` Inverse
    /// 2D Axial RoPE + Native Half/FP32 Cast supporting universal `head_dim in {64, 80, 96, 128}` and
    /// zero-copy packed-QKV `qkv_row_stride_elems` (`H*D` or `3*H*D`)!
    #[allow(clippy::too_many_arguments)]
    pub fn varlen_vit_attn_tc_bwd_async(
        &self,
        q_half: &DeviceBuffer,
        k_half: &DeviceBuffer,
        v_half: &DeviceBuffer,
        o_half: &DeviceBuffer,
        do_half: &DeviceBuffer,
        lse_f32: &DeviceBuffer,
        drow_f32: &DeviceBuffer,
        dq_f32: &DeviceBuffer,
        dq_out: &DeviceBuffer,
        dk_half: &DeviceBuffer,
        dv_half: &DeviceBuffer,
        cu_seqlens_u32: &DeviceBuffer,
        tile_map_u32: &DeviceBuffer,
        coords_f32: &DeviceBuffer,
        inv_freq_f32: &DeviceBuffer,
        total_tokens: u32,
        n_tiles: u32,
        heads: u32,
        head_dim: u32,
        qkv_row_stride_elems: u32,
        dq_out_is_half: bool,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        let sym = match head_dim {
            64 => "strata_rt_varlen_vit_attn_tc_bwd_d64",
            80 => "strata_rt_varlen_vit_attn_tc_bwd_d80",
            96 => "strata_rt_varlen_vit_attn_tc_bwd_d96",
            128 => "strata_rt_varlen_vit_attn_tc_bwd_d128",
            other => {
                return Err(RuntimeError::InvalidArgument(format!(
                    "varlen_vit_attn_tc_bwd requires head_dim in {{64, 80, 96, 128}}, got {other}"
                )));
            }
        };
        // 1. Zero dQ_f32 asynchronously on active stream
        self.fill_f32(dq_f32, 0.0, total_tokens * heads * head_dim)?;
        // 2. Compute D_row[tok, h] = dot(O, dO)
        {
            let mut p0 = o_half.as_device_ptr();
            let mut p1 = do_half.as_device_ptr();
            let mut p2 = drow_f32.as_device_ptr();
            let (mut pt, mut ph, mut pd) = (total_tokens, heads, head_dim);
            let mut params: [*mut c_void; 6] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut pt as *mut u32).cast(),
                (&mut ph as *mut u32).cast(),
                (&mut pd as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_varlen_vit_attn_bwd_prep",
                (total_tokens, heads, 1),
                (32, 1, 1),
                &mut params,
            )?;
        }
        // 3. FA4 5-MMA bidirectional backward (accumulates dQ_rot via red.global.add.f32, writes dK/dV!)
        {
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
            let mut pstride = qkv_row_stride_elems;
            let mut ps = scale;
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
                (&mut p12 as *mut u64).cast(),
                (&mut ph as *mut u32).cast(),
                (&mut pstride as *mut u32).cast(),
                (&mut ps as *mut f32).cast(),
            ];
            self.launch_vision(sym, (n_tiles, heads, 1), (128, 1, 1), &mut params)?;
        }
        // 4. Single-pass exact linear inverse 2D RoPE R(-theta) + cast directly into dq_out!
        let mut p0 = dq_f32.as_device_ptr();
        let mut p1 = dq_out.as_device_ptr();
        let mut p2 = coords_f32.as_device_ptr();
        let mut p3 = inv_freq_f32.as_device_ptr();
        let (mut pt, mut ph, mut pd, mut pstride, mut pih) = (
            total_tokens,
            heads,
            head_dim,
            qkv_row_stride_elems,
            u32::from(dq_out_is_half),
        );
        let mut params: [*mut c_void; 9] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pstride as *mut u32).cast(),
            (&mut pih as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_varlen_dq_inv_rope_cast",
            (total_tokens, heads, 1),
            (64, 1, 1),
            &mut params,
        )
    }

    /// Compatibility helper for `D=64` contiguous `[Tot, H, 64]` Varlen ViT Attention Bwd (in-place `dq_f32`).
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
        self.varlen_vit_attn_tc_bwd_async(
            q_half,
            k_half,
            v_half,
            o_half,
            do_half,
            lse_f32,
            drow_f32,
            dq_f32,
            dq_f32,
            dk_half,
            dv_half,
            cu_seqlens_u32,
            tile_map_u32,
            coords_f32,
            inv_freq_f32,
            total_tokens,
            n_tiles,
            heads,
            64,
            heads * 64,
            false,
            scale,
        )
    }

    /// M33/M36 Fused Warp-Shuffle LayerNorm Forward (native `f32` or target `half` I/O).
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
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let mut p0 = x.as_device_ptr();
        let mut p1 = gamma.as_device_ptr();
        let mut p2 = beta.as_device_ptr();
        let mut p3 = y.as_device_ptr();
        let mut p4 = mean.as_device_ptr();
        let mut p5 = rstd.as_device_ptr();
        let (mut pn, mut pd, mut pe, mut pih) = (n, d, eps, u32::from(is_half));
        let mut params: [*mut c_void; 10] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pe as *mut f32).cast(),
            (&mut pih as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_layernorm_fwd",
            (n, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M33/M36 Fused Warp-Shuffle LayerNorm Backward (SRAM-accumulated `dgamma`/`dbeta`, native `f32`/`half`).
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
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        self.fill_f32(dgamma, 0.0, d)?;
        self.fill_f32(dbeta, 0.0, d)?;
        if n == 0 || d == 0 {
            return Ok(());
        }
        let mut p0 = dy.as_device_ptr();
        let mut p1 = x.as_device_ptr();
        let mut p2 = gamma.as_device_ptr();
        let mut p3 = mean.as_device_ptr();
        let mut p4 = rstd.as_device_ptr();
        let mut p5 = dx.as_device_ptr();
        let mut p6 = dgamma.as_device_ptr();
        let mut p7 = dbeta.as_device_ptr();
        let (mut pn, mut pd, mut pih) = (n, d, u32::from(is_half));
        let mut params: [*mut c_void; 11] = [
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
            (&mut pih as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_layernorm_bwd",
            (n.min(128), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M33/M36 2D Grid-Stride Fused Bias + LayerScale + Philox DropPath + Residual Add Forward.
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
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if n_tokens == 0 || d == 0 {
            return Ok(());
        }
        // M46 fast path: vectorized `v2.b32` (4 halfs/lane = 128 ch/warp, 256B/warp)
        if is_half && d.is_multiple_of(128) {
            let d_tiles = d / 128;
            let y_splits = (240_u32.div_ceil(d_tiles)).clamp(1, n_tokens.div_ceil(32).max(1));
            let tok_chunk = n_tokens.div_ceil(y_splits);
            let mut p0 = x.as_device_ptr();
            let mut p1 = residual.as_device_ptr();
            let mut p2 = bias_ptr;
            let mut p3 = gamma.as_device_ptr();
            let mut p4 = tok_to_sample_ptr;
            let mut p5 = out.as_device_ptr();
            let (mut pn, mut pd, mut pdrop, mut ps0, mut ps1, mut pchk) =
                (n_tokens, d, drop_prob, seed_lo, seed_hi, tok_chunk);
            let mut params: [*mut c_void; 12] = [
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
                (&mut pchk as *mut u32).cast(),
            ];
            return self.launch_vision(
                "strata_rt_vit_layerscale_droppath_res_fwd_h4",
                (d_tiles, y_splits, 1),
                (32, 8, 1),
                &mut params,
            );
        }
        let mut p0 = x.as_device_ptr();
        let mut p1 = residual.as_device_ptr();
        let mut p2 = bias_ptr;
        let mut p3 = gamma.as_device_ptr();
        let mut p4 = tok_to_sample_ptr;
        let mut p5 = out.as_device_ptr();
        let (mut pn, mut pd, mut pdrop, mut ps0, mut ps1, mut pih) =
            (n_tokens, d, drop_prob, seed_lo, seed_hi, u32::from(is_half));
        let mut params: [*mut c_void; 12] = [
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
            (&mut pih as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_layerscale_droppath_res_fwd",
            (d.div_ceil(128), n_tokens.min(256), 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M33/M36 2D Grid-Stride Fused Bias + LayerScale + Philox DropPath + Residual Backward.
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
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        self.fill_f32(dgamma, 0.0, d)?;
        if let Some(db) = dbias {
            self.fill_f32(db, 0.0, d)?;
        }
        if n_tokens == 0 || d == 0 {
            return Ok(());
        }
        // M46 fast path: vectorized `v2.b32` (4 halfs/lane = 128 ch/warp, 256B/warp, SRAM-reduced atomics)
        if is_half && d.is_multiple_of(128) {
            let d_tiles = d / 128;
            let y_splits = (160_u32.div_ceil(d_tiles)).clamp(1, n_tokens.div_ceil(32).max(1));
            let tok_chunk = n_tokens.div_ceil(y_splits);
            let mut p0 = dout.as_device_ptr();
            let mut p1 = x.as_device_ptr();
            let mut p2 = bias_ptr;
            let mut p3 = gamma.as_device_ptr();
            let mut p4 = tok_to_sample_ptr;
            let mut p5 = dx.as_device_ptr();
            let mut p6 = dgamma.as_device_ptr();
            let mut p7 = dbias.map_or(0_u64, DeviceBuffer::as_device_ptr);
            let (mut pn, mut pd, mut pdrop, mut ps0, mut ps1, mut pchk) =
                (n_tokens, d, drop_prob, seed_lo, seed_hi, tok_chunk);
            let mut params: [*mut c_void; 14] = [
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
                (&mut pchk as *mut u32).cast(),
            ];
            return self.launch_vision(
                "strata_rt_vit_layerscale_droppath_res_bwd_h4",
                (d_tiles, y_splits, 1),
                (32, 8, 1),
                &mut params,
            );
        }
        let mut p0 = dout.as_device_ptr();
        let mut p1 = x.as_device_ptr();
        let mut p2 = bias_ptr;
        let mut p3 = gamma.as_device_ptr();
        let mut p4 = tok_to_sample_ptr;
        let mut p5 = dx.as_device_ptr();
        let mut p6 = dgamma.as_device_ptr();
        let mut p7 = dbias.map_or(0_u64, DeviceBuffer::as_device_ptr);
        let (mut pn, mut pd, mut pdrop, mut ps0, mut ps1, mut pih) =
            (n_tokens, d, drop_prob, seed_lo, seed_hi, u32::from(is_half));
        let mut params: [*mut c_void; 14] = [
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
            (&mut pih as *mut u32).cast(),
        ];
        let d_tiles = d.div_ceil(128).max(1);
        let y_grid = 160_u32.div_ceil(d_tiles).clamp(1, n_tokens.min(32));
        self.launch_vision(
            "strata_rt_vit_layerscale_droppath_res_bwd",
            (d_tiles, y_grid, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M33/M36 2D Grid-Stride Fused Bias + GELU Forward (native `f32`/`half`, zero `rem.u32`).
    pub fn vit_gelu_bias_fwd_async(
        &self,
        x: &DeviceBuffer,
        bias_ptr: u64,
        out: &DeviceBuffer,
        n: u32,
        d: u32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let mut p0 = x.as_device_ptr();
        let mut p1 = bias_ptr;
        let mut p2 = out.as_device_ptr();
        let (mut pn, mut pd, mut pih) = (n, d, u32::from(is_half));
        let mut params: [*mut c_void; 6] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pih as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_gelu_bias_fwd",
            (d.div_ceil(128), n.min(128), 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M33/M36 2D Grid-Stride Fused Bias + GELU Backward (register-accumulated `dbias`, native `f32`/`half`).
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
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if let Some(db) = dbias {
            self.fill_f32(db, 0.0, d)?;
        }
        if n == 0 || d == 0 {
            return Ok(());
        }
        let mut p0 = dy.as_device_ptr();
        let mut p1 = x.as_device_ptr();
        let mut p2 = bias_ptr;
        let mut p3 = dx.as_device_ptr();
        let mut p4 = dbias.map_or(0_u64, DeviceBuffer::as_device_ptr);
        let (mut pn, mut pd, mut pih) = (n, d, u32::from(is_half));
        let mut params: [*mut c_void; 8] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pih as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_gelu_bias_bwd",
            (d.div_ceil(128), n.min(64), 1),
            (128, 1, 1),
            &mut params,
        )
    }

    // -------------------------------------------------------------------------
    // Milestone 34 — Fused DINOv3 SSL Loss Engine (65k Proto/Sinkhorn, Gram, KoLeo)
    // -------------------------------------------------------------------------

    /// M34 Fused Row-Wise L2 Normalization (`f32 -> optional f32 + optional half + optional inv_norm`).
    #[allow(clippy::too_many_arguments)]
    pub fn l2_norm_rows_async(
        &self,
        x_f32: &DeviceBuffer,
        x_hat_f32_ptr: u64,
        x_hat_half_ptr: u64,
        inv_norm_ptr: u64,
        n: u32,
        d: u32,
        eps: f32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = x_f32.as_device_ptr();
        let (mut p1, mut p2, mut p3) = (x_hat_f32_ptr, x_hat_half_ptr, inv_norm_ptr);
        let (mut pn, mut pd, mut pe) = (n, d, eps);
        let mut params: [*mut c_void; 7] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pe as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_l2_norm_rows",
            (n, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M34 Exact Row-Wise L2-Normalization Jacobian Backward (`scale * inv_norm * (dx_hat - <x_hat,dx_hat>*x_hat)`).
    /// When `x_is_raw` is true, `x_or_hat` holds unnormalized `x` (avoids duplicating `x_hat_f32`!).
    #[allow(clippy::too_many_arguments)]
    pub fn l2_norm_bwd_rows_async(
        &self,
        dx_hat: &DeviceBuffer,
        x_or_hat: &DeviceBuffer,
        inv_norm: &DeviceBuffer,
        dx_out: &DeviceBuffer,
        n: u32,
        d: u32,
        scale: f32,
        x_is_raw: bool,
    ) -> Result<(), RuntimeError> {
        self.l2_norm_bwd_rows_scaled_async(
            dx_hat, x_or_hat, inv_norm, dx_out, n, d, scale, x_is_raw, 0,
        )
    }

    /// M37 Scaled Row-Wise L2-Normalization Jacobian Backward reading optional `grad_loss_ptr` directly on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn l2_norm_bwd_rows_scaled_async(
        &self,
        dx_hat: &DeviceBuffer,
        x_or_hat: &DeviceBuffer,
        inv_norm: &DeviceBuffer,
        dx_out: &DeviceBuffer,
        n: u32,
        d: u32,
        scale: f32,
        x_is_raw: bool,
        grad_loss_ptr: u64,
    ) -> Result<(), RuntimeError> {
        let mut p0 = dx_hat.as_device_ptr();
        let mut p1 = x_or_hat.as_device_ptr();
        let mut p2 = inv_norm.as_device_ptr();
        let mut p3 = dx_out.as_device_ptr();
        let (mut pn, mut pd, mut ps, mut pr, mut pgl) =
            (n, d, scale, u32::from(x_is_raw), grad_loss_ptr);
        let mut params: [*mut c_void; 9] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut ps as *mut f32).cast(),
            (&mut pr as *mut u32).cast(),
            (&mut pgl as *mut u64).cast(),
        ];
        self.launch_vision(
            "strata_rt_l2_norm_bwd_rows",
            (n, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M34 Fused 1-Pass Sinkhorn-Knopp Column Update + Row Sum Accumulation on chunk `[N_t, c_len]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sinkhorn_col_and_row_accum_async(
        &self,
        zt_chunk: &DeviceBuffer,
        u_t: &DeviceBuffer,
        v_k: &DeviceBuffer,
        row_sum: &DeviceBuffer,
        n_t: u32,
        c_len: u32,
        k_off: u32,
        k_total: u32,
        inv_tau_t: f32,
        shift: f32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        let mut p0 = zt_chunk.as_device_ptr();
        let mut p1 = u_t.as_device_ptr();
        let mut p2 = v_k.as_device_ptr();
        let mut p3 = row_sum.as_device_ptr();
        let (mut pnt, mut pcl, mut pko, mut pkt, mut pit, mut psh, mut pih) = (
            n_t,
            c_len,
            k_off,
            k_total,
            inv_tau_t,
            shift,
            u32::from(is_half),
        );
        let mut params: [*mut c_void; 11] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut pnt as *mut u32).cast(),
            (&mut pcl as *mut u32).cast(),
            (&mut pko as *mut u32).cast(),
            (&mut pkt as *mut u32).cast(),
            (&mut pit as *mut f32).cast(),
            (&mut psh as *mut f32).cast(),
            (&mut pih as *mut u32).cast(),
        ];
        // M37 Single-Pass Register-Cached 16-warp (512t) v4.b32 Sinkhorn (256 rows x 4 steps, 16 cols/tile!)
        let grid_x = if is_half && c_len.is_multiple_of(8) && n_t <= 1024 {
            c_len.div_ceil(16).clamp(1, 80)
        } else {
            c_len.div_ceil(512).clamp(1, 80)
        };
        self.launch_vision(
            "strata_rt_sinkhorn_col_and_row_accum",
            (grid_x, 1, 1),
            (512, 1, 1),
            &mut params,
        )
    }

    /// M37 Single-Pass Sinkhorn Row-Sum Accumulator (Iter 0 Pass 2 after fused `zt_sinkhorn0_tc`).
    #[allow(clippy::too_many_arguments)]
    pub fn sinkhorn_row_accum_only_async(
        &self,
        zt_chunk: &DeviceBuffer,
        v_k: &DeviceBuffer,
        row_sum: &DeviceBuffer,
        n_t: u32,
        c_len: u32,
        k_off: u32,
        inv_tau_t: f32,
        shift: f32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = zt_chunk.as_device_ptr();
        let mut p1 = v_k.as_device_ptr();
        let mut p2 = row_sum.as_device_ptr();
        let (mut pnt, mut pcl, mut pko, mut pit, mut psh) = (n_t, c_len, k_off, inv_tau_t, shift);
        let mut params: [*mut c_void; 8] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut pnt as *mut u32).cast(),
            (&mut pcl as *mut u32).cast(),
            (&mut pko as *mut u32).cast(),
            (&mut pit as *mut f32).cast(),
            (&mut psh as *mut f32).cast(),
        ];
        let grid_x = c_len.div_ceil(32).clamp(1, 80);
        self.launch_vision(
            "strata_rt_sinkhorn_row_accum_only",
            (grid_x, 1, 1),
            (512, 1, 1),
            &mut params,
        )
    }

    /// M34 Finalize Sinkhorn Row Scaling (`u_t[t] = scale / max(row_sum[t], 1e-12)`).
    pub fn sinkhorn_row_norm_async(
        &self,
        row_sum: &DeviceBuffer,
        u_t: &DeviceBuffer,
        n_t: u32,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = row_sum.as_device_ptr();
        let mut p1 = u_t.as_device_ptr();
        let (mut pnt, mut ps) = (n_t, scale);
        let mut params: [*mut c_void; 4] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut pnt as *mut u32).cast(),
            (&mut ps as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_sinkhorn_row_norm",
            (n_t.div_ceil(128), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M34 Chunked Student Online-LSE + Sinkhorn Cross-Entropy Dot Accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn dinov3_proto_fwd_chunk_async(
        &self,
        zs_chunk: &DeviceBuffer,
        zt_chunk: &DeviceBuffer,
        u_t: &DeviceBuffer,
        v_k: &DeviceBuffer,
        pair_off: &DeviceBuffer,
        pair_t: &DeviceBuffer,
        pair_w: &DeviceBuffer,
        m_s: &DeviceBuffer,
        l_s: &DeviceBuffer,
        dot_sum: &DeviceBuffer,
        n_s: u32,
        c_len: u32,
        k_off: u32,
        inv_tau_s: f32,
        inv_tau_t: f32,
        shift: f32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        let mut p0 = zs_chunk.as_device_ptr();
        let mut p1 = zt_chunk.as_device_ptr();
        let mut p2 = u_t.as_device_ptr();
        let mut p3 = v_k.as_device_ptr();
        let mut p4 = pair_off.as_device_ptr();
        let mut p5 = pair_t.as_device_ptr();
        let mut p6 = pair_w.as_device_ptr();
        let mut p7 = m_s.as_device_ptr();
        let mut p8 = l_s.as_device_ptr();
        let mut p9 = dot_sum.as_device_ptr();
        let (mut pns, mut pcl, mut pko, mut pits, mut pitt, mut psh, mut pih) = (
            n_s,
            c_len,
            k_off,
            inv_tau_s,
            inv_tau_t,
            shift,
            u32::from(is_half),
        );
        let mut params: [*mut c_void; 17] = [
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
            (&mut pns as *mut u32).cast(),
            (&mut pcl as *mut u32).cast(),
            (&mut pko as *mut u32).cast(),
            (&mut pits as *mut f32).cast(),
            (&mut pitt as *mut f32).cast(),
            (&mut psh as *mut f32).cast(),
            (&mut pih as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_dinov3_proto_fwd_chunk",
            (n_s, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M34 Finalize Chunked DINOv3 Prototype Loss & `lse_s` (zeros `loss_out` first).
    #[allow(clippy::too_many_arguments)]
    pub fn dinov3_proto_finalize_loss_async(
        &self,
        m_s: &DeviceBuffer,
        l_s: &DeviceBuffer,
        row_w: &DeviceBuffer,
        dot_sum: &DeviceBuffer,
        lse_s: &DeviceBuffer,
        loss_out: &DeviceBuffer,
        n_s: u32,
    ) -> Result<(), RuntimeError> {
        self.fill_f32(loss_out, 0.0, 1)?;
        let mut p0 = m_s.as_device_ptr();
        let mut p1 = l_s.as_device_ptr();
        let mut p2 = row_w.as_device_ptr();
        let mut p3 = dot_sum.as_device_ptr();
        let mut p4 = lse_s.as_device_ptr();
        let mut p5 = loss_out.as_device_ptr();
        let mut pns = n_s;
        let mut params: [*mut c_void; 7] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut pns as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_dinov3_proto_finalize_loss",
            (n_s.div_ceil(128).max(1), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M34 Chunked In-Place Student Prototype Logit Gradient Transform (`zs_chunk <- G_chunk`).
    #[allow(clippy::too_many_arguments)]
    pub fn dinov3_proto_bwd_chunk_async(
        &self,
        zs_chunk: &DeviceBuffer,
        zt_chunk: &DeviceBuffer,
        u_t: &DeviceBuffer,
        v_k: &DeviceBuffer,
        pair_off: &DeviceBuffer,
        pair_t: &DeviceBuffer,
        pair_w: &DeviceBuffer,
        row_w: &DeviceBuffer,
        lse_s: &DeviceBuffer,
        n_s: u32,
        c_len: u32,
        k_off: u32,
        inv_tau_s: f32,
        inv_tau_t: f32,
        shift: f32,
        grad_loss_ptr: &DeviceBuffer,
        boost: f32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        let mut p0 = zs_chunk.as_device_ptr();
        let mut p1 = zt_chunk.as_device_ptr();
        let mut p2 = u_t.as_device_ptr();
        let mut p3 = v_k.as_device_ptr();
        let mut p4 = pair_off.as_device_ptr();
        let mut p5 = pair_t.as_device_ptr();
        let mut p6 = pair_w.as_device_ptr();
        let mut p7 = row_w.as_device_ptr();
        let mut p8 = lse_s.as_device_ptr();
        let mut p15 = grad_loss_ptr.as_device_ptr();
        let (mut pns, mut pcl, mut pko, mut pits, mut pitt, mut psh, mut pbo, mut pih) = (
            n_s,
            c_len,
            k_off,
            inv_tau_s,
            inv_tau_t,
            shift,
            boost,
            u32::from(is_half),
        );
        let mut params: [*mut c_void; 18] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut p6 as *mut u64).cast(),
            (&mut p7 as *mut u64).cast(),
            (&mut p8 as *mut u64).cast(),
            (&mut pns as *mut u32).cast(),
            (&mut pcl as *mut u32).cast(),
            (&mut pko as *mut u32).cast(),
            (&mut pits as *mut f32).cast(),
            (&mut pitt as *mut f32).cast(),
            (&mut psh as *mut f32).cast(),
            (&mut p15 as *mut u64).cast(),
            (&mut pbo as *mut f32).cast(),
            (&mut pih as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_dinov3_proto_bwd_chunk",
            (c_len.div_ceil(128), n_s, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M34 Zero-Materialization Tiled Tensor Core Gram Anchoring Forward + Unscaled `dX_S_hat`.
    #[allow(clippy::too_many_arguments)]
    pub fn gram_anchoring_tc_fwd_bwd_async(
        &self,
        xs_hat_h: &DeviceBuffer,
        xg_hat_h: &DeviceBuffer,
        dx_hat_f32: &DeviceBuffer,
        loss_sq_sum: &DeviceBuffer,
        b: u32,
        n: u32,
        d: u32,
        clamp_pos: bool,
        need_grad: bool,
    ) -> Result<(), RuntimeError> {
        if d == 0 || !d.is_multiple_of(8) {
            return Err(RuntimeError::InvalidArgument(format!(
                "gram_anchoring_tc requires D % 8 == 0, got {d}"
            )));
        }
        self.fill_f32(loss_sq_sum, 0.0, 1)?;
        if need_grad {
            self.fill_f32(dx_hat_f32, 0.0, b * n * d)?;
        }
        let mut p0 = xs_hat_h.as_device_ptr();
        let mut p1 = xg_hat_h.as_device_ptr();
        let mut p2 = dx_hat_f32.as_device_ptr();
        let mut p3 = loss_sq_sum.as_device_ptr();
        let (mut pb, mut pn, mut pd, mut pcp, mut png) =
            (b, n, d, u32::from(clamp_pos), u32::from(need_grad));
        let mut params: [*mut c_void; 9] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut pb as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pcp as *mut u32).cast(),
            (&mut png as *mut u32).cast(),
        ];
        if n >= 128 {
            let t_tiles = n.div_ceil(128);
            let tri_tiles = t_tiles * (t_tiles + 1) / 2;
            self.launch_vision(
                "strata_rt_gram_anchoring_tc_128_fwd_bwd",
                (tri_tiles.max(1), b.max(1), 1),
                (256, 1, 1),
                &mut params,
            )
        } else {
            let t_tiles = n.div_ceil(64);
            let tri_tiles = t_tiles * (t_tiles + 1) / 2;
            self.launch_vision(
                "strata_rt_gram_anchoring_tc_fwd_bwd",
                (tri_tiles.max(1), b.max(1), 1),
                (256, 1, 1),
                &mut params,
            )
        }
    }

    /// M37 Fused `64x128` 8-Warp Double-Buffered `Z_t = X_t @ P_t^T` + Sinkhorn Iter-0 Col-Sum!
    #[allow(clippy::too_many_arguments)]
    pub fn dinov3_zt_sinkhorn0_tc_async(
        &self,
        xt_h: &DeviceBuffer,
        pt_h: &DeviceBuffer,
        zt_out_h: &DeviceBuffer,
        col_sum: &DeviceBuffer,
        n_t: u32,
        c_len: u32,
        d: u32,
        k_off: u32,
        inv_tau_t: f32,
        shift: f32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = xt_h.as_device_ptr();
        let mut p1 = pt_h.as_device_ptr();
        let mut p2 = zt_out_h.as_device_ptr();
        let mut p3 = col_sum.as_device_ptr();
        let (mut pnt, mut pcl, mut pd, mut pko, mut pitt, mut psh) =
            (n_t, c_len, d, k_off, inv_tau_t, shift);
        let mut params: [*mut c_void; 10] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut pnt as *mut u32).cast(),
            (&mut pcl as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pko as *mut u32).cast(),
            (&mut pitt as *mut f32).cast(),
            (&mut psh as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_dinov3_zt_sinkhorn0_tc",
            (n_t.div_ceil(128).max(1), c_len.div_ceil(128).max(1), 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M37 Fused `64x128` 8-Warp Double-Buffered TC Student Prototype Forward (ZERO `Z_s` HBM!).
    #[allow(clippy::too_many_arguments)]
    pub fn dinov3_proto_fwd_tc_async(
        &self,
        xs_h: &DeviceBuffer,
        ps_h: &DeviceBuffer,
        zt_h: &DeviceBuffer,
        u_t: &DeviceBuffer,
        v_k: &DeviceBuffer,
        pair_off: &DeviceBuffer,
        pair_t: &DeviceBuffer,
        pair_w: &DeviceBuffer,
        part_m: &DeviceBuffer,
        part_l: &DeviceBuffer,
        dot_sum: &DeviceBuffer,
        n_s: u32,
        c_len: u32,
        d: u32,
        k_off: u32,
        inv_tau_s: f32,
        inv_tau_t: f32,
        shift: f32,
        is_ibot_1to1: bool,
        n_stripes: u32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = xs_h.as_device_ptr();
        let mut p1 = ps_h.as_device_ptr();
        let mut p2 = zt_h.as_device_ptr();
        let mut p3 = u_t.as_device_ptr();
        let mut p4 = v_k.as_device_ptr();
        let mut p5 = pair_off.as_device_ptr();
        let mut p6 = pair_t.as_device_ptr();
        let mut p7 = pair_w.as_device_ptr();
        let mut p8 = part_m.as_device_ptr();
        let mut p9 = part_l.as_device_ptr();
        let mut p10 = dot_sum.as_device_ptr();
        let (mut pns, mut pcl, mut pd, mut pko, mut pits, mut pitt, mut psh, mut p1to1, mut pns_st) = (
            n_s,
            c_len,
            d,
            k_off,
            inv_tau_s,
            inv_tau_t,
            shift,
            u32::from(is_ibot_1to1),
            n_stripes.max(1),
        );
        let mut params: [*mut c_void; 20] = [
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
            (&mut pns as *mut u32).cast(),
            (&mut pcl as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pko as *mut u32).cast(),
            (&mut pits as *mut f32).cast(),
            (&mut pitt as *mut f32).cast(),
            (&mut psh as *mut f32).cast(),
            (&mut p1to1 as *mut u32).cast(),
            (&mut pns_st as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_dinov3_proto_fwd_tc",
            (n_s.div_ceil(128).max(1), n_stripes.max(1), 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M37 Pure `128x128` 8-Warp DB TC Student Online-LSE ONLY (ZERO `Z_t`, ZERO `smem` staging!).
    #[allow(clippy::too_many_arguments)]
    pub fn dinov3_proto_lse_tc_async(
        &self,
        xs_h: &DeviceBuffer,
        ps_h: &DeviceBuffer,
        part_m: &DeviceBuffer,
        part_l: &DeviceBuffer,
        n_s: u32,
        c_len: u32,
        d: u32,
        inv_tau_s: f32,
        n_stripes: u32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = xs_h.as_device_ptr();
        let mut p1 = ps_h.as_device_ptr();
        let mut p2 = part_m.as_device_ptr();
        let mut p3 = part_l.as_device_ptr();
        let (mut pns, mut pcl, mut pd, mut pits, mut pnst) = (n_s, c_len, d, inv_tau_s, n_stripes);
        let mut params: [*mut c_void; 9] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut pns as *mut u32).cast(),
            (&mut pcl as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pits as *mut f32).cast(),
            (&mut pnst as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_dinov3_proto_lse_tc",
            (n_s.div_ceil(128).max(1), n_stripes.max(1), 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M37 Reduce `n_stripes` partial `(part_m, part_l)` into exact `lse_s` and scalar `loss_out`.
    /// Passing `dot_sum_ptr = 0` skips `-dot_sum` so `bwd_dz_dot_tc_1to1` can subtract it directly.
    #[allow(clippy::too_many_arguments)]
    pub fn dinov3_proto_finalize_stripes_async(
        &self,
        part_m: &DeviceBuffer,
        part_l: &DeviceBuffer,
        row_w: &DeviceBuffer,
        dot_sum_ptr: u64,
        lse_s: &DeviceBuffer,
        loss_out: &DeviceBuffer,
        n_s: u32,
        n_stripes: u32,
    ) -> Result<(), RuntimeError> {
        self.fill_f32(loss_out, 0.0, 1)?;
        let mut p0 = part_m.as_device_ptr();
        let mut p1 = part_l.as_device_ptr();
        let mut p2 = row_w.as_device_ptr();
        let mut p3 = dot_sum_ptr;
        let mut p4 = lse_s.as_device_ptr();
        let mut p5 = loss_out.as_device_ptr();
        let (mut pns, mut pst) = (n_s, n_stripes);
        let mut params: [*mut c_void; 8] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut pns as *mut u32).cast(),
            (&mut pst as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_dinov3_proto_finalize_stripes",
            (n_s.div_ceil(128).max(1), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M37 Dedicated Zero-Bloat 1-to-1 `128x128` DB TC Backward `dZ` + Fused `dot_sum` -> `loss_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn dinov3_proto_bwd_dz_dot_tc_1to1_async(
        &self,
        xs_h: &DeviceBuffer,
        ps_h: &DeviceBuffer,
        zt_h: &DeviceBuffer,
        dz_out_h: &DeviceBuffer,
        u_t: &DeviceBuffer,
        v_k: &DeviceBuffer,
        pair_w: &DeviceBuffer,
        row_w: &DeviceBuffer,
        lse_s: &DeviceBuffer,
        grad_loss_ptr: &DeviceBuffer,
        loss_out_ptr: u64,
        n_s: u32,
        c_len: u32,
        d: u32,
        k_off: u32,
        inv_tau_s: f32,
        inv_tau_t: f32,
        shift: f32,
        boost: f32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = xs_h.as_device_ptr();
        let mut p1 = ps_h.as_device_ptr();
        let mut p2 = zt_h.as_device_ptr();
        let mut p3 = dz_out_h.as_device_ptr();
        let mut p4 = u_t.as_device_ptr();
        let mut p5 = v_k.as_device_ptr();
        let mut p6 = pair_w.as_device_ptr();
        let mut p7 = row_w.as_device_ptr();
        let mut p8 = lse_s.as_device_ptr();
        let mut p9 = grad_loss_ptr.as_device_ptr();
        let mut p10 = loss_out_ptr;
        let (mut pns, mut pcl, mut pd, mut pko, mut pits, mut pitt, mut psh, mut pbo) =
            (n_s, c_len, d, k_off, inv_tau_s, inv_tau_t, shift, boost);
        let mut params: [*mut c_void; 19] = [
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
            (&mut pns as *mut u32).cast(),
            (&mut pcl as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pko as *mut u32).cast(),
            (&mut pits as *mut f32).cast(),
            (&mut pitt as *mut f32).cast(),
            (&mut psh as *mut f32).cast(),
            (&mut pbo as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_dinov3_proto_bwd_dz_dot_tc_1to1",
            (n_s.div_ceil(128).max(1), c_len.div_ceil(128).max(1), 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M37 Single-Tile `128x128` 8-Warp DB TC Additive Shifted-LSE (zero stripes, zero Z_s HBM!).
    #[allow(clippy::too_many_arguments)]
    pub fn dinov3_proto_lse_add_tc_async(
        &self,
        xs_h: &DeviceBuffer,
        ps_h: &DeviceBuffer,
        row_sum_exp: &DeviceBuffer,
        n_s: u32,
        c_len: u32,
        d: u32,
        inv_tau_s: f32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = xs_h.as_device_ptr();
        let mut p1 = ps_h.as_device_ptr();
        let mut p2 = row_sum_exp.as_device_ptr();
        let (mut pns, mut pcl, mut pd, mut pits) = (n_s, c_len, d, inv_tau_s);
        let mut params: [*mut c_void; 7] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut pns as *mut u32).cast(),
            (&mut pcl as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pits as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_dinov3_proto_lse_add_tc",
            (n_s.div_ceil(128).max(1), c_len.div_ceil(128).max(1), 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M37 Finalize Additive Shifted-LSE (`lse_s = inv_tau_s + ln(row_sum_exp)` + `loss_out = sum(rw*lse_s)`).
    #[allow(clippy::too_many_arguments)]
    pub fn dinov3_finalize_add_lse_async(
        &self,
        row_sum_exp: &DeviceBuffer,
        row_w: &DeviceBuffer,
        lse_s: &DeviceBuffer,
        loss_out: &DeviceBuffer,
        n_s: u32,
        inv_tau_s: f32,
    ) -> Result<(), RuntimeError> {
        self.fill_f32(loss_out, 0.0, 1)?;
        let mut p0 = row_sum_exp.as_device_ptr();
        let mut p1 = row_w.as_device_ptr();
        let mut p2 = lse_s.as_device_ptr();
        let mut p3 = loss_out.as_device_ptr();
        let (mut pns, mut pits) = (n_s, inv_tau_s);
        let mut params: [*mut c_void; 6] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut pns as *mut u32).cast(),
            (&mut pits as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_dinov3_finalize_add_lse",
            (n_s.div_ceil(128).max(1), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M37 Fused `64x64` 4-Warp TC Backward `dZ` Generator (ZERO `Z_s` HBM, in-place safe!).
    #[allow(clippy::too_many_arguments)]
    pub fn dinov3_proto_bwd_dz_tc_async(
        &self,
        xs_h: &DeviceBuffer,
        ps_h: &DeviceBuffer,
        zt_h: &DeviceBuffer,
        dz_out_h: &DeviceBuffer,
        u_t: &DeviceBuffer,
        v_k: &DeviceBuffer,
        pair_off: &DeviceBuffer,
        pair_t: &DeviceBuffer,
        pair_w: &DeviceBuffer,
        row_w: &DeviceBuffer,
        lse_s: &DeviceBuffer,
        grad_loss_ptr: &DeviceBuffer,
        n_s: u32,
        c_len: u32,
        d: u32,
        k_off: u32,
        inv_tau_s: f32,
        inv_tau_t: f32,
        shift: f32,
        boost: f32,
        is_ibot_1to1: bool,
    ) -> Result<(), RuntimeError> {
        let mut p0 = xs_h.as_device_ptr();
        let mut p1 = ps_h.as_device_ptr();
        let mut p2 = zt_h.as_device_ptr();
        let mut p3 = dz_out_h.as_device_ptr();
        let mut p4 = u_t.as_device_ptr();
        let mut p5 = v_k.as_device_ptr();
        let mut p6 = pair_off.as_device_ptr();
        let mut p7 = pair_t.as_device_ptr();
        let mut p8 = pair_w.as_device_ptr();
        let mut p9 = row_w.as_device_ptr();
        let mut p10 = lse_s.as_device_ptr();
        let mut p11 = grad_loss_ptr.as_device_ptr();
        let (mut pns, mut pcl, mut pd, mut pko, mut pits, mut pitt, mut psh, mut pbo, mut p1to1) = (
            n_s,
            c_len,
            d,
            k_off,
            inv_tau_s,
            inv_tau_t,
            shift,
            boost,
            u32::from(is_ibot_1to1),
        );
        let mut params: [*mut c_void; 21] = [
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
            (&mut pns as *mut u32).cast(),
            (&mut pcl as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pko as *mut u32).cast(),
            (&mut pits as *mut f32).cast(),
            (&mut pitt as *mut f32).cast(),
            (&mut psh as *mut f32).cast(),
            (&mut pbo as *mut f32).cast(),
            (&mut p1to1 as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_dinov3_proto_bwd_dz_tc",
            (n_s.div_ceil(128).max(1), c_len.div_ceil(128).max(1), 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M37 Fused Half->FP32 Row-Wise L2-Norm Jacobian Backward reading optional `grad_loss_ptr` on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn l2_norm_bwd_half_to_f32_async(
        &self,
        dx_hat_h: &DeviceBuffer,
        x_raw_f32: &DeviceBuffer,
        inv_norm: &DeviceBuffer,
        dx_out_f32: &DeviceBuffer,
        n: u32,
        d: u32,
        scale: f32,
        grad_loss_ptr: u64,
    ) -> Result<(), RuntimeError> {
        let mut p0 = dx_hat_h.as_device_ptr();
        let mut p1 = x_raw_f32.as_device_ptr();
        let mut p2 = inv_norm.as_device_ptr();
        let mut p3 = dx_out_f32.as_device_ptr();
        let (mut pn, mut pd, mut ps, mut pgl) = (n, d, scale, grad_loss_ptr);
        let mut params: [*mut c_void; 8] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut ps as *mut f32).cast(),
            (&mut pgl as *mut u64).cast(),
        ];
        self.launch_vision(
            "strata_rt_l2_norm_bwd_half_to_f32",
            (n.max(1), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M34 Fused Warp-Shuffle KoLeo Uniformity Regularizer Forward + `dX_hat` Backward.
    #[allow(clippy::too_many_arguments)]
    pub fn koleo_fwd_bwd_async(
        &self,
        x_hat: &DeviceBuffer,
        dx_hat: &DeviceBuffer,
        loss_out: &DeviceBuffer,
        n: u32,
        d: u32,
        eps: f32,
        need_grad: bool,
    ) -> Result<(), RuntimeError> {
        self.fill_f32(loss_out, 0.0, 1)?;
        if need_grad {
            self.fill_f32(dx_hat, 0.0, n * d)?;
        }
        let mut p0 = x_hat.as_device_ptr();
        let mut p1 = dx_hat.as_device_ptr();
        let mut p2 = loss_out.as_device_ptr();
        let (mut pn, mut pd, mut pe, mut png) = (n, d, eps, u32::from(need_grad));
        let mut params: [*mut c_void; 7] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pe as *mut f32).cast(),
            (&mut png as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_koleo_fwd_bwd",
            (n, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M37 Single-FFI-Launch End-to-End KoLeo (`l2_norm` + `koleo_fwd_bwd` + `l2_norm_bwd` in-place!).
    #[allow(clippy::too_many_arguments)]
    pub fn koleo_fused_fwd_bwd_async(
        &self,
        x_raw: &DeviceBuffer,
        x_hat_tmp: &DeviceBuffer,
        inv_norm_tmp: &DeviceBuffer,
        dx_out: &DeviceBuffer,
        loss_out: &DeviceBuffer,
        n: u32,
        d: u32,
        eps: f32,
        need_grad: bool,
    ) -> Result<(), RuntimeError> {
        let inv_ptr = if need_grad {
            inv_norm_tmp.as_device_ptr()
        } else {
            0
        };
        self.l2_norm_rows_async(x_raw, x_hat_tmp.as_device_ptr(), 0, inv_ptr, n, d, 1e-6)?;
        self.koleo_fwd_bwd_async(x_hat_tmp, dx_out, loss_out, n, d, eps, need_grad)?;
        if need_grad {
            self.l2_norm_bwd_rows_async(dx_out, x_hat_tmp, inv_norm_tmp, dx_out, n, d, 1.0, false)?;
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Milestone 35 — Single-Pass Multi-Tensor AdamW + Global L2 GradClip + EMA
    // -------------------------------------------------------------------------

    /// M35 Multi-Tensor Vectorized Global Squared Gradient L2 Norm (zeros `sum_sq_out` first).
    pub fn multi_grad_norm_sq_async(
        &self,
        param_desc: &DeviceBuffer,
        chunk_map: &DeviceBuffer,
        sum_sq_out: &DeviceBuffer,
        n_chunks: u32,
    ) -> Result<(), RuntimeError> {
        self.fill_f32(sum_sq_out, 0.0, 1)?;
        let mut p0 = param_desc.as_device_ptr();
        let mut p1 = chunk_map.as_device_ptr();
        let mut p2 = sum_sq_out.as_device_ptr();
        let mut p3 = n_chunks;
        let mut params: [*mut c_void; 4] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_multi_grad_norm_sq",
            (n_chunks.max(1), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M35 Zero-Host-Sync GPU Clip Scale Computation (`clip_scale = min(1, max_norm / norm)`).
    pub fn compute_clip_scale_async(
        &self,
        sum_sq: &DeviceBuffer,
        clip_scale_out: &DeviceBuffer,
        grad_norm_out_ptr: u64,
        max_norm: f32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = sum_sq.as_device_ptr();
        let mut p1 = clip_scale_out.as_device_ptr();
        let mut p2 = grad_norm_out_ptr;
        let mut p3 = max_norm;
        let mut params: [*mut c_void; 4] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_compute_clip_scale",
            (1, 1, 1),
            (1, 1, 1),
            &mut params,
        )
    }

    /// M35 Single-Pass Vectorized Multi-Tensor `AdamW + GradClip + EMA Teacher + ZeroGrad`.
    #[allow(clippy::too_many_arguments)]
    pub fn multi_adamw_ema_step_async(
        &self,
        param_desc: &DeviceBuffer,
        chunk_map: &DeviceBuffer,
        sched_f32: &DeviceBuffer,
        clip_scale_ptr: u64,
        n_chunks: u32,
        zero_grad: bool,
    ) -> Result<(), RuntimeError> {
        let mut p0 = param_desc.as_device_ptr();
        let mut p1 = chunk_map.as_device_ptr();
        let mut p2 = sched_f32.as_device_ptr();
        let mut p3 = clip_scale_ptr;
        let (mut p4, mut p5) = (n_chunks, u32::from(zero_grad));
        let mut params: [*mut c_void; 6] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u32).cast(),
            (&mut p5 as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_multi_adamw_ema_step",
            (n_chunks.max(1), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M78 Single-Pass Vectorized (`v4.f32`) Multi-Tensor Invented Optimizer Step.
    #[allow(clippy::too_many_arguments)]
    pub fn multi_invented_opt_step_async(
        &self,
        param_desc: &DeviceBuffer,
        chunk_map: &DeviceBuffer,
        sched_f32: &DeviceBuffer,
        clip_scale_ptr: u64,
        n_chunks: u32,
        zero_grad: bool,
        modes_packed: u32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = param_desc.as_device_ptr();
        let mut p1 = chunk_map.as_device_ptr();
        let mut p2 = sched_f32.as_device_ptr();
        let mut p3 = clip_scale_ptr;
        let (mut p4, mut p5, mut p6) = (n_chunks, u32::from(zero_grad), modes_packed);
        let mut params: [*mut c_void; 7] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u32).cast(),
            (&mut p5 as *mut u32).cast(),
            (&mut p6 as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_multi_invented_opt_step",
            (n_chunks.max(1), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M79 1-Warp SRAM-Resident Fused Sequence-Mixer Forward (`D = 32`).
    #[allow(clippy::too_many_arguments)]
    pub fn invented_mixer_fwd_async(
        &self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        alpha: &DeviceBuffer,
        beta: &DeviceBuffer,
        out: &DeviceBuffer,
        s_ckpt: &DeviceBuffer,
        s_final_ptr: u64,
        bh: u32,
        seq_len: u32,
        state_rule: u32,
        nonlin_c: f32,
        surp_gain: f32,
        skip_gain: f32,
        local_gain: f32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = q.as_device_ptr();
        let mut p1 = k.as_device_ptr();
        let mut p2 = v.as_device_ptr();
        let mut p3 = alpha.as_device_ptr();
        let mut p4 = beta.as_device_ptr();
        let mut p5 = out.as_device_ptr();
        let mut p6 = s_ckpt.as_device_ptr();
        let mut p7 = s_final_ptr;
        let (mut p8, mut p9, mut p10) = (bh, seq_len, state_rule);
        let (mut p11, mut p12, mut p13, mut p14) = (nonlin_c, surp_gain, skip_gain, local_gain);
        let mut params: [*mut c_void; 15] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut p6 as *mut u64).cast(),
            (&mut p7 as *mut u64).cast(),
            (&mut p8 as *mut u32).cast(),
            (&mut p9 as *mut u32).cast(),
            (&mut p10 as *mut u32).cast(),
            (&mut p11 as *mut f32).cast(),
            (&mut p12 as *mut f32).cast(),
            (&mut p13 as *mut f32).cast(),
            (&mut p14 as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_invented_mixer_fwd",
            (bh.max(1), 1, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    /// M79 1-Warp Exact Chunk-Recomputed Reverse-Mode Sequence-Mixer Backward (`D = 32`).
    #[allow(clippy::too_many_arguments)]
    pub fn invented_mixer_bwd_async(
        &self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        alpha: &DeviceBuffer,
        beta: &DeviceBuffer,
        dy: &DeviceBuffer,
        s_ckpt: &DeviceBuffer,
        dq: &DeviceBuffer,
        dk: &DeviceBuffer,
        dv: &DeviceBuffer,
        dalpha: &DeviceBuffer,
        dbeta: &DeviceBuffer,
        bh: u32,
        seq_len: u32,
        state_rule: u32,
        nonlin_c: f32,
        surp_gain: f32,
        skip_gain: f32,
        local_gain: f32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = q.as_device_ptr();
        let mut p1 = k.as_device_ptr();
        let mut p2 = v.as_device_ptr();
        let mut p3 = alpha.as_device_ptr();
        let mut p4 = beta.as_device_ptr();
        let mut p5 = dy.as_device_ptr();
        let mut p6 = s_ckpt.as_device_ptr();
        let mut p7 = dq.as_device_ptr();
        let mut p8 = dk.as_device_ptr();
        let mut p9 = dv.as_device_ptr();
        let mut p10 = dalpha.as_device_ptr();
        let mut p11 = dbeta.as_device_ptr();
        let (mut p12, mut p13, mut p14) = (bh, seq_len, state_rule);
        let (mut p15, mut p16, mut p17, mut p18) = (nonlin_c, surp_gain, skip_gain, local_gain);
        let mut params: [*mut c_void; 19] = [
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
            (&mut p12 as *mut u32).cast(),
            (&mut p13 as *mut u32).cast(),
            (&mut p14 as *mut u32).cast(),
            (&mut p15 as *mut f32).cast(),
            (&mut p16 as *mut f32).cast(),
            (&mut p17 as *mut f32).cast(),
            (&mut p18 as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_invented_mixer_bwd",
            (bh.max(1), 1, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    /// M43 Block-Scaled 16-Bit (`i16` `m` + `u16` `sqrt(v)` + FP32 block scales) Single-Pass
    /// Multi-Tensor `AdamW + GradClip + EMA Teacher + Dual Student/Teacher FP16 Mirror`.
    #[allow(clippy::too_many_arguments)]
    pub fn multi_adamw_ema_step_q16_async(
        &self,
        param_desc: &DeviceBuffer,
        scales_ptrs: &DeviceBuffer,
        chunk_map: &DeviceBuffer,
        sched_f32: &DeviceBuffer,
        clip_scale_ptr: u64,
        n_chunks: u32,
        zero_grad: bool,
    ) -> Result<(), RuntimeError> {
        let mut p0 = param_desc.as_device_ptr();
        let mut p1 = scales_ptrs.as_device_ptr();
        let mut p2 = chunk_map.as_device_ptr();
        let mut p3 = sched_f32.as_device_ptr();
        let mut p4 = clip_scale_ptr;
        let (mut p5, mut p6) = (n_chunks, u32::from(zero_grad));
        let mut params: [*mut c_void; 7] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u32).cast(),
            (&mut p6 as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_multi_adamw_ema_step_q16",
            (n_chunks.max(1), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    // -------------------------------------------------------------------------
    // Milestone 38 — Cross-Op Super-Fused ViT & Transformer Block Kernels
    // -------------------------------------------------------------------------

    /// M38 Single-Pass Fused `Bias + LayerScale + Philox DropPath + Residual + LayerNorm` Forward.
    #[allow(clippy::too_many_arguments)]
    pub fn vit_ls_dp_res_ln_fwd_async(
        &self,
        a: &DeviceBuffer,
        x: &DeviceBuffer,
        bias_ptr: u64,
        ls: &DeviceBuffer,
        ln_w: &DeviceBuffer,
        ln_b: &DeviceBuffer,
        tok_to_sample_ptr: u64,
        res_out: &DeviceBuffer,
        ln_out: &DeviceBuffer,
        mean: &DeviceBuffer,
        rstd: &DeviceBuffer,
        n: u32,
        d: u32,
        drop_prob: f32,
        seed_lo: u32,
        seed_hi: u32,
        eps: f32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let mut p0 = a.as_device_ptr();
        let mut p1 = x.as_device_ptr();
        let mut p2 = bias_ptr;
        let mut p3 = ls.as_device_ptr();
        let mut p4 = ln_w.as_device_ptr();
        let mut p5 = ln_b.as_device_ptr();
        let mut p6 = tok_to_sample_ptr;
        let mut p7 = res_out.as_device_ptr();
        let mut p8 = ln_out.as_device_ptr();
        let mut p9 = mean.as_device_ptr();
        let mut p10 = rstd.as_device_ptr();
        let (mut pn, mut pd, mut pdp, mut psl, mut psh, mut peps, mut pih) =
            (n, d, drop_prob, seed_lo, seed_hi, eps, u32::from(is_half));
        let mut params: [*mut c_void; 18] = [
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
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pdp as *mut f32).cast(),
            (&mut psl as *mut u32).cast(),
            (&mut psh as *mut u32).cast(),
            (&mut peps as *mut f32).cast(),
            (&mut pih as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_ls_dp_res_ln_fwd",
            (n, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M38 Single-Pass Fused `Bias + LayerScale + Philox DropPath + Residual + LayerNorm` Backward.
    #[allow(clippy::too_many_arguments)]
    pub fn vit_ls_dp_res_ln_bwd_async(
        &self,
        dln_out: &DeviceBuffer,
        dres_in_ptr: u64,
        a: &DeviceBuffer,
        res_out: &DeviceBuffer,
        bias_ptr: u64,
        ls: &DeviceBuffer,
        ln_w: &DeviceBuffer,
        mean: &DeviceBuffer,
        rstd: &DeviceBuffer,
        tok_to_sample_ptr: u64,
        da: &DeviceBuffer,
        dx: &DeviceBuffer,
        dls: &DeviceBuffer,
        dbias: Option<&DeviceBuffer>,
        dln_w: &DeviceBuffer,
        dln_b: &DeviceBuffer,
        n: u32,
        d: u32,
        drop_prob: f32,
        seed_lo: u32,
        seed_hi: u32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        self.fill_f32(dls, 0.0, d)?;
        self.fill_f32(dln_w, 0.0, d)?;
        self.fill_f32(dln_b, 0.0, d)?;
        if let Some(db) = dbias {
            self.fill_f32(db, 0.0, d)?;
        }
        if n == 0 || d == 0 {
            return Ok(());
        }
        let mut p0 = dln_out.as_device_ptr();
        let mut p1 = dres_in_ptr;
        let mut p2 = a.as_device_ptr();
        let mut p3 = res_out.as_device_ptr();
        let mut p4 = bias_ptr;
        let mut p5 = ls.as_device_ptr();
        let mut p6 = ln_w.as_device_ptr();
        let mut p7 = mean.as_device_ptr();
        let mut p8 = rstd.as_device_ptr();
        let mut p9 = tok_to_sample_ptr;
        let mut p10 = da.as_device_ptr();
        let mut p11 = dx.as_device_ptr();
        let mut p12 = dls.as_device_ptr();
        let mut p13 = dbias.map_or(0, DeviceBuffer::as_device_ptr);
        let mut p14 = dln_w.as_device_ptr();
        let mut p15 = dln_b.as_device_ptr();
        let (mut pn, mut pd, mut pdp, mut psl, mut psh, mut pih) =
            (n, d, drop_prob, seed_lo, seed_hi, u32::from(is_half));
        let mut params: [*mut c_void; 22] = [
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
            (&mut p13 as *mut u64).cast(),
            (&mut p14 as *mut u64).cast(),
            (&mut p15 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pdp as *mut f32).cast(),
            (&mut psl as *mut u32).cast(),
            (&mut psh as *mut u32).cast(),
            (&mut pih as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_ls_dp_res_ln_bwd",
            (n.min(160), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M38 `128x128` 2-CTA/SM Tensor Core `FC1 + Bias + GELU` Fused Forward (`pre_out_ptr == 0` skips pre!).
    #[allow(clippy::too_many_arguments)]
    pub fn vit_fc1_gelu_tc_fwd_async(
        &self,
        x_half: &DeviceBuffer,
        w_half: &DeviceBuffer,
        bias_ptr: u64,
        pre_out_ptr: u64,
        out_half: &DeviceBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<(), RuntimeError> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let mut p0 = x_half.as_device_ptr();
        let mut p1 = w_half.as_device_ptr();
        let mut p2 = bias_ptr;
        let mut p3 = pre_out_ptr;
        let mut p4 = out_half.as_device_ptr();
        let (mut pm, mut pk, mut pn) = (m, k, n);
        let mut params: [*mut c_void; 8] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        let grid_x = m.div_ceil(128) * 8;
        let grid_y = n.div_ceil(128).div_ceil(8);
        self.launch_vision(
            "strata_rt_vit_fc1_gelu_tc_fwd",
            (grid_x, grid_y, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M38 Single-Pass `GELU-Bwd + dbias + m1_recompute` (`m1_out_ptr == 0` skips recompute).
    #[allow(clippy::too_many_arguments)]
    pub fn vit_gelu_bwd_recompute_async(
        &self,
        dy: &DeviceBuffer,
        pre: &DeviceBuffer,
        dpre: &DeviceBuffer,
        m1_out_ptr: u64,
        dbias: Option<&DeviceBuffer>,
        n: u32,
        d: u32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if let Some(db) = dbias {
            self.fill_f32(db, 0.0, d)?;
        }
        if n == 0 || d == 0 {
            return Ok(());
        }
        let mut p0 = dy.as_device_ptr();
        let mut p1 = pre.as_device_ptr();
        let mut p2 = dpre.as_device_ptr();
        let mut p3 = m1_out_ptr;
        let mut p4 = dbias.map_or(0, DeviceBuffer::as_device_ptr);
        let (mut pn, mut pd, mut pih) = (n, d, u32::from(is_half));
        let mut params: [*mut c_void; 8] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut pih as *mut u32).cast(),
        ];
        let grid_y = n.div_ceil(16).clamp(1, 128);
        self.launch_vision(
            "strata_rt_vit_gelu_bwd_recompute",
            (d.div_ceil(128), grid_y, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M38 Single-Pass Fused `SwiGLU` Forward: `out = silu(gate) * up`.
    pub fn vit_swiglu_fwd_async(
        &self,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        out: &DeviceBuffer,
        total: u32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if total == 0 {
            return Ok(());
        }
        let mut p0 = gate.as_device_ptr();
        let mut p1 = up.as_device_ptr();
        let mut p2 = out.as_device_ptr();
        let (mut pt, mut pih) = (total, u32::from(is_half));
        let mut params: [*mut c_void; 5] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut pih as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_swiglu_fwd",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M38 Single-Pass Fused `SwiGLU` Backward + Optional `h_out = silu(gate) * up` Recompute.
    #[allow(clippy::too_many_arguments)]
    pub fn vit_swiglu_bwd_async(
        &self,
        dh: &DeviceBuffer,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        dgate: &DeviceBuffer,
        dup: &DeviceBuffer,
        h_out_ptr: u64,
        total: u32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if total == 0 {
            return Ok(());
        }
        let mut p0 = dh.as_device_ptr();
        let mut p1 = gate.as_device_ptr();
        let mut p2 = up.as_device_ptr();
        let mut p3 = dgate.as_device_ptr();
        let mut p4 = dup.as_device_ptr();
        let mut p5 = h_out_ptr;
        let (mut pt, mut pih) = (total, u32::from(is_half));
        let mut params: [*mut c_void; 8] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut pih as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_vit_swiglu_bwd",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M41 Fused Halo-Tiled SRAM `7x7` Depthwise Conv2d + LayerNorm Forward (NHWC, 0 HBM intermediate).
    #[allow(clippy::too_many_arguments)]
    pub fn convnext_dwconv7_ln_fwd_async(
        &self,
        x: &DeviceBuffer,
        w: &DeviceBuffer,
        b_ptr: u64,
        gamma: &DeviceBuffer,
        beta: &DeviceBuffer,
        y_out: &DeviceBuffer,
        mean_out: &DeviceBuffer,
        rstd_out: &DeviceBuffer,
        n: u32,
        h: u32,
        w_dim: u32,
        c: u32,
        eps: f32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if n == 0 || h == 0 || w_dim == 0 || c == 0 {
            return Ok(());
        }
        // M46 fast path: vectorized 64-ch/pass 128B full-cache-line `b32` DWConv+LN (0 smem_dw!)
        if is_half && (c == 64 || c == 128) {
            let mut p0 = x.as_device_ptr();
            let mut p1 = w.as_device_ptr();
            let mut p2 = b_ptr;
            let mut p3 = gamma.as_device_ptr();
            let mut p4 = beta.as_device_ptr();
            let mut p5 = y_out.as_device_ptr();
            let mut p6 = mean_out.as_device_ptr();
            let mut p7 = rstd_out.as_device_ptr();
            let (mut pn, mut ph, mut pw, mut pc, mut peps) = (n, h, w_dim, c, eps);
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
                (&mut ph as *mut u32).cast(),
                (&mut pw as *mut u32).cast(),
                (&mut pc as *mut u32).cast(),
                (&mut peps as *mut f32).cast(),
            ];
            return self.launch_vision(
                "strata_rt_convnext_dwconv7_ln_fwd_h2",
                (w_dim.div_ceil(8), h.div_ceil(4), n),
                (256, 1, 1),
                &mut params,
            );
        }
        let mut p0 = x.as_device_ptr();
        let mut p1 = w.as_device_ptr();
        let mut p2 = b_ptr;
        let mut p3 = gamma.as_device_ptr();
        let mut p4 = beta.as_device_ptr();
        let mut p5 = y_out.as_device_ptr();
        let mut p6 = mean_out.as_device_ptr();
        let mut p7 = rstd_out.as_device_ptr();
        let (mut pn, mut ph, mut pw, mut pc, mut peps, mut pih) =
            (n, h, w_dim, c, eps, u32::from(is_half));
        let mut params: [*mut c_void; 14] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut p6 as *mut u64).cast(),
            (&mut p7 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut pw as *mut u32).cast(),
            (&mut pc as *mut u32).cast(),
            (&mut peps as *mut f32).cast(),
            (&mut pih as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_convnext_dwconv7_ln_fwd",
            (w_dim.div_ceil(8), h.div_ceil(4), n),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M41 Exact Fused `7x7` DWConv + LayerNorm Backward (recomputes DWConv in SRAM -> `dX`, `dW`, `db`, `dgamma`, `dbeta`).
    #[allow(clippy::too_many_arguments)]
    pub fn convnext_dwconv7_ln_bwd_async(
        &self,
        x: &DeviceBuffer,
        w: &DeviceBuffer,
        b_ptr: u64,
        dy: &DeviceBuffer,
        gamma: &DeviceBuffer,
        mean: &DeviceBuffer,
        rstd: &DeviceBuffer,
        d_dw_scratch: &DeviceBuffer,
        dx_out: &DeviceBuffer,
        dw_out: &DeviceBuffer,
        db_out_ptr: u64,
        dgamma_out: &DeviceBuffer,
        dbeta_out: &DeviceBuffer,
        n: u32,
        h: u32,
        w_dim: u32,
        c: u32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if n == 0 || h == 0 || w_dim == 0 || c == 0 {
            return Ok(());
        }
        // Zero reduction buffers on active stream (0 host sync!)
        self.fill_f32(dgamma_out, 0.0, c)?;
        self.fill_f32(dbeta_out, 0.0, c)?;
        self.fill_f32(dw_out, 0.0, c * 49)?;
        if db_out_ptr != 0 {
            let db_buf = unsafe { self.session.borrow_device_ptr(db_out_ptr, (c as usize) * 4) };
            self.fill_f32(&db_buf, 0.0, c)?;
        }
        // M46 fast path: vectorized 64-ch/pass 128B `b32` DWConv+LN Bwd with compact half `d_dw_h`!
        if is_half && (c == 64 || c == 128) {
            {
                let mut p0 = x.as_device_ptr();
                let mut p1 = w.as_device_ptr();
                let mut p2 = b_ptr;
                let mut p3 = dy.as_device_ptr();
                let mut p4 = gamma.as_device_ptr();
                let mut p5 = mean.as_device_ptr();
                let mut p6 = rstd.as_device_ptr();
                let mut p7 = d_dw_scratch.as_device_ptr();
                let mut p8 = dgamma_out.as_device_ptr();
                let mut p9 = dbeta_out.as_device_ptr();
                let (mut pn, mut ph, mut pw, mut pc) = (n, h, w_dim, c);
                let mut params: [*mut c_void; 14] = [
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
                    (&mut pn as *mut u32).cast(),
                    (&mut ph as *mut u32).cast(),
                    (&mut pw as *mut u32).cast(),
                    (&mut pc as *mut u32).cast(),
                ];
                self.launch_vision(
                    "strata_rt_convnext_dwconv7_ln_bwd_prep_h2",
                    (w_dim.div_ceil(8), h.div_ceil(4), n),
                    (256, 1, 1),
                    &mut params,
                )?;
            }
            {
                let c_tiles = c / 64;
                let mut p0 = d_dw_scratch.as_device_ptr();
                let mut p1 = w.as_device_ptr();
                let mut p2 = dx_out.as_device_ptr();
                let (mut pn, mut ph, mut pw, mut pc, mut pct) = (n, h, w_dim, c, c_tiles);
                let mut params: [*mut c_void; 8] = [
                    (&mut p0 as *mut u64).cast(),
                    (&mut p1 as *mut u64).cast(),
                    (&mut p2 as *mut u64).cast(),
                    (&mut pn as *mut u32).cast(),
                    (&mut ph as *mut u32).cast(),
                    (&mut pw as *mut u32).cast(),
                    (&mut pc as *mut u32).cast(),
                    (&mut pct as *mut u32).cast(),
                ];
                self.launch_vision(
                    "strata_rt_convnext_dwconv7_bwd_dx_h2",
                    (w_dim.div_ceil(8), h.div_ceil(4), n * c_tiles),
                    (256, 1, 1),
                    &mut params,
                )?;
            }
            {
                let c_tiles = c / 64;
                let mut p0 = x.as_device_ptr();
                let mut p1 = d_dw_scratch.as_device_ptr();
                let mut p2 = dw_out.as_device_ptr();
                let mut p3 = db_out_ptr;
                let (mut pn, mut ph, mut pw, mut pc) = (n, h, w_dim, c);
                let mut params: [*mut c_void; 8] = [
                    (&mut p0 as *mut u64).cast(),
                    (&mut p1 as *mut u64).cast(),
                    (&mut p2 as *mut u64).cast(),
                    (&mut p3 as *mut u64).cast(),
                    (&mut pn as *mut u32).cast(),
                    (&mut ph as *mut u32).cast(),
                    (&mut pw as *mut u32).cast(),
                    (&mut pc as *mut u32).cast(),
                ];
                let base_ctas = c_tiles.saturating_mul(n).max(1);
                let h_splits = (160_u32.div_ceil(base_ctas)).clamp(1, h);
                return self.launch_vision(
                    "strata_rt_convnext_dwconv7_bwd_dw_h2",
                    (c_tiles, n, h_splits),
                    (256, 1, 1),
                    &mut params,
                );
            }
        }
        // 1. Recompute 7x7 DWConv in SRAM + LN backward -> d_dw_scratch, dgamma, dbeta
        {
            let mut p0 = x.as_device_ptr();
            let mut p1 = w.as_device_ptr();
            let mut p2 = b_ptr;
            let mut p3 = dy.as_device_ptr();
            let mut p4 = gamma.as_device_ptr();
            let mut p5 = mean.as_device_ptr();
            let mut p6 = rstd.as_device_ptr();
            let mut p7 = d_dw_scratch.as_device_ptr();
            let mut p8 = dgamma_out.as_device_ptr();
            let mut p9 = dbeta_out.as_device_ptr();
            let (mut pn, mut ph, mut pw, mut pc, mut pih) = (n, h, w_dim, c, u32::from(is_half));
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
                (&mut pn as *mut u32).cast(),
                (&mut ph as *mut u32).cast(),
                (&mut pw as *mut u32).cast(),
                (&mut pc as *mut u32).cast(),
                (&mut pih as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_convnext_dwconv7_ln_bwd_prep",
                (w_dim.div_ceil(8), h.div_ceil(4), n),
                (256, 1, 1),
                &mut params,
            )?;
        }
        // 2. Halo-tiled 4x8 SRAM transposed 7x7 DWConv -> coalesced dX (0 atomics!)
        {
            let c_tiles = c.div_ceil(32);
            let mut p0 = d_dw_scratch.as_device_ptr();
            let mut p1 = w.as_device_ptr();
            let mut p2 = dx_out.as_device_ptr();
            let (mut pn, mut ph, mut pw, mut pc, mut pct, mut pih) =
                (n, h, w_dim, c, c_tiles, u32::from(is_half));
            let mut params: [*mut c_void; 9] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut ph as *mut u32).cast(),
                (&mut pw as *mut u32).cast(),
                (&mut pc as *mut u32).cast(),
                (&mut pct as *mut u32).cast(),
                (&mut pih as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_convnext_dwconv7_bwd_dx",
                (w_dim.div_ceil(8), h.div_ceil(4), n * c_tiles),
                (256, 1, 1),
                &mut params,
            )?;
        }
        // 3. Exact dW[C, 49] + dbias[C]
        {
            let mut p0 = x.as_device_ptr();
            let mut p1 = d_dw_scratch.as_device_ptr();
            let mut p2 = dw_out.as_device_ptr();
            let mut p3 = db_out_ptr;
            let (mut pn, mut ph, mut pw, mut pc, mut pih) = (n, h, w_dim, c, u32::from(is_half));
            let mut params: [*mut c_void; 9] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut ph as *mut u32).cast(),
                (&mut pw as *mut u32).cast(),
                (&mut pc as *mut u32).cast(),
                (&mut pih as *mut u32).cast(),
            ];
            // Target ~128-256 CTAs total to saturate SMs while slashing global atomic contention 7x-14x!
            let c_tiles = c.div_ceil(32);
            let base_ctas = c_tiles.saturating_mul(n).max(1);
            let h_grid = (160_u32.div_ceil(base_ctas)).clamp(1, h);
            self.launch_vision(
                "strata_rt_convnext_dwconv7_bwd_dw",
                (c_tiles, h_grid, n),
                (256, 1, 1),
                &mut params,
            )
        }
    }

    /// M41 Fused Bias + Tanh-GELU + Global Response Normalization (GRN) Forward.
    #[allow(clippy::too_many_arguments)]
    pub fn convnext_gelu_grn_fwd_async(
        &self,
        x_pre: &DeviceBuffer,
        bias_ptr: u64,
        gamma: &DeviceBuffer,
        beta: &DeviceBuffer,
        gx_out: &DeviceBuffer,
        inv_mean_out: &DeviceBuffer,
        y_out: &DeviceBuffer,
        n: u32,
        hw: u32,
        c4: u32,
        eps: f32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if n == 0 || hw == 0 || c4 == 0 {
            return Ok(());
        }
        // M46 fast path: vectorized `v2.b32` (4 halfs/lane = 256B/warp) HW-split GELU+GRN Fwd!
        if is_half && c4.is_multiple_of(128) {
            self.fill_f32(gx_out, 0.0, n * c4)?;
            let c_tiles = c4 / 128;
            let base_ctas = c_tiles.saturating_mul(n).max(1);
            let hw_splits = (160_u32.div_ceil(base_ctas)).clamp(1, hw.div_ceil(256).max(1));
            let hw_chunk = hw.div_ceil(hw_splits);
            {
                let mut p0 = x_pre.as_device_ptr();
                let mut p1 = bias_ptr;
                let mut p2 = gx_out.as_device_ptr();
                let (mut pn, mut phw, mut pc, mut pchk) = (n, hw, c4, hw_chunk);
                let mut params: [*mut c_void; 7] = [
                    (&mut p0 as *mut u64).cast(),
                    (&mut p1 as *mut u64).cast(),
                    (&mut p2 as *mut u64).cast(),
                    (&mut pn as *mut u32).cast(),
                    (&mut phw as *mut u32).cast(),
                    (&mut pc as *mut u32).cast(),
                    (&mut pchk as *mut u32).cast(),
                ];
                self.launch_vision(
                    "strata_rt_convnext_gelu_grn_stats_h4",
                    (c_tiles, n, hw_splits),
                    (32, 8, 1),
                    &mut params,
                )?;
            }
            {
                let mut p0 = gx_out.as_device_ptr();
                let mut p1 = inv_mean_out.as_device_ptr();
                let (mut pn, mut pc, mut peps) = (n, c4, eps);
                let mut params: [*mut c_void; 5] = [
                    (&mut p0 as *mut u64).cast(),
                    (&mut p1 as *mut u64).cast(),
                    (&mut pn as *mut u32).cast(),
                    (&mut pc as *mut u32).cast(),
                    (&mut peps as *mut f32).cast(),
                ];
                self.launch_vision(
                    "strata_rt_convnext_grn_sqrt_inv_mean",
                    (n, 1, 1),
                    (256, 1, 1),
                    &mut params,
                )?;
            }
            {
                let mut p0 = x_pre.as_device_ptr();
                let mut p1 = bias_ptr;
                let mut p2 = gx_out.as_device_ptr();
                let mut p3 = inv_mean_out.as_device_ptr();
                let mut p4 = gamma.as_device_ptr();
                let mut p5 = beta.as_device_ptr();
                let mut p6 = y_out.as_device_ptr();
                let (mut pn, mut phw, mut pc) = (n, hw, c4);
                let mut params: [*mut c_void; 10] = [
                    (&mut p0 as *mut u64).cast(),
                    (&mut p1 as *mut u64).cast(),
                    (&mut p2 as *mut u64).cast(),
                    (&mut p3 as *mut u64).cast(),
                    (&mut p4 as *mut u64).cast(),
                    (&mut p5 as *mut u64).cast(),
                    (&mut p6 as *mut u64).cast(),
                    (&mut pn as *mut u32).cast(),
                    (&mut phw as *mut u32).cast(),
                    (&mut pc as *mut u32).cast(),
                ];
                return self.launch_vision(
                    "strata_rt_convnext_gelu_grn_apply_h4",
                    (c_tiles, hw.div_ceil(256), n),
                    (32, 8, 1),
                    &mut params,
                );
            }
        }
        // Pass 1: Gx[n, c] = sqrt(sum_hw GELU(x_pre + bias)^2 + eps)
        {
            let mut p0 = x_pre.as_device_ptr();
            let mut p1 = bias_ptr;
            let mut p2 = gx_out.as_device_ptr();
            let (mut pn, mut phw, mut pc, mut peps, mut pih) = (n, hw, c4, eps, u32::from(is_half));
            let mut params: [*mut c_void; 8] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut phw as *mut u32).cast(),
                (&mut pc as *mut u32).cast(),
                (&mut peps as *mut f32).cast(),
                (&mut pih as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_convnext_gelu_grn_stats",
                (c4.div_ceil(32), n, 1),
                (32, 8, 1),
                &mut params,
            )?;
        }
        // Pass 2: inv_mean_gx[n] = 1 / (mean_c(Gx[n, :]) + eps)
        {
            let mut p0 = gx_out.as_device_ptr();
            let mut p1 = inv_mean_out.as_device_ptr();
            let (mut pn, mut pc, mut peps) = (n, c4, eps);
            let mut params: [*mut c_void; 5] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut pc as *mut u32).cast(),
                (&mut peps as *mut f32).cast(),
            ];
            self.launch_vision(
                "strata_rt_convnext_grn_inv_mean",
                (n, 1, 1),
                (256, 1, 1),
                &mut params,
            )?;
        }
        // Pass 3: Apply GRN -> y_out = GELU(x_pre+bias) * (1 + gamma * Gx * inv_mean) + beta
        {
            let mut p0 = x_pre.as_device_ptr();
            let mut p1 = bias_ptr;
            let mut p2 = gx_out.as_device_ptr();
            let mut p3 = inv_mean_out.as_device_ptr();
            let mut p4 = gamma.as_device_ptr();
            let mut p5 = beta.as_device_ptr();
            let mut p6 = y_out.as_device_ptr();
            let (mut pn, mut phw, mut pc, mut pih) = (n, hw, c4, u32::from(is_half));
            let mut params: [*mut c_void; 11] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(),
                (&mut p4 as *mut u64).cast(),
                (&mut p5 as *mut u64).cast(),
                (&mut p6 as *mut u64).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut phw as *mut u32).cast(),
                (&mut pc as *mut u32).cast(),
                (&mut pih as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_convnext_gelu_grn_apply",
                (c4.div_ceil(32), hw.div_ceil(256), n),
                (32, 8, 1),
                &mut params,
            )
        }
    }

    /// M41 Exact Fused GRN + Tanh-GELU Backward + Optional `y_grn` Recompute & `dbias1`.
    #[allow(clippy::too_many_arguments)]
    pub fn convnext_gelu_grn_bwd_async(
        &self,
        dy: &DeviceBuffer,
        x_pre: &DeviceBuffer,
        bias_ptr: u64,
        gx: &DeviceBuffer,
        inv_mean: &DeviceBuffer,
        gamma: &DeviceBuffer,
        beta: &DeviceBuffer,
        adot_scratch: &DeviceBuffer,
        dx_coeff_scratch: &DeviceBuffer,
        dx_out: &DeviceBuffer,
        dbias_out_ptr: u64,
        dgamma_out: &DeviceBuffer,
        dbeta_out: &DeviceBuffer,
        y_recomp_out_ptr: u64,
        n: u32,
        hw: u32,
        c4: u32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if n == 0 || hw == 0 || c4 == 0 {
            return Ok(());
        }
        self.fill_f32(dgamma_out, 0.0, c4)?;
        self.fill_f32(dbeta_out, 0.0, c4)?;
        if dbias_out_ptr != 0 {
            let db_buf = unsafe {
                self.session
                    .borrow_device_ptr(dbias_out_ptr, (c4 as usize) * 4)
            };
            self.fill_f32(&db_buf, 0.0, c4)?;
        }
        // M46 fast path: vectorized `v2.b32` (4 halfs/lane = 256B/warp) HW-split GELU+GRN Bwd!
        if is_half && c4.is_multiple_of(128) {
            self.fill_f32(adot_scratch, 0.0, n * c4)?;
            let c_tiles = c4 / 128;
            let base_ctas = c_tiles.saturating_mul(n).max(1);
            let hw_splits = (160_u32.div_ceil(base_ctas)).clamp(1, hw.div_ceil(256).max(1));
            let hw_chunk = hw.div_ceil(hw_splits);
            {
                let mut p0 = dy.as_device_ptr();
                let mut p1 = x_pre.as_device_ptr();
                let mut p2 = bias_ptr;
                let mut p3 = adot_scratch.as_device_ptr();
                let mut p4 = dbeta_out.as_device_ptr();
                let (mut pn, mut phw, mut pc, mut pchk) = (n, hw, c4, hw_chunk);
                let mut params: [*mut c_void; 9] = [
                    (&mut p0 as *mut u64).cast(),
                    (&mut p1 as *mut u64).cast(),
                    (&mut p2 as *mut u64).cast(),
                    (&mut p3 as *mut u64).cast(),
                    (&mut p4 as *mut u64).cast(),
                    (&mut pn as *mut u32).cast(),
                    (&mut phw as *mut u32).cast(),
                    (&mut pc as *mut u32).cast(),
                    (&mut pchk as *mut u32).cast(),
                ];
                self.launch_vision(
                    "strata_rt_convnext_gelu_grn_bwd_stats_h4",
                    (c_tiles, n, hw_splits),
                    (32, 8, 1),
                    &mut params,
                )?;
            }
            {
                let mut p0 = adot_scratch.as_device_ptr();
                let mut p1 = gx.as_device_ptr();
                let mut p2 = inv_mean.as_device_ptr();
                let mut p3 = gamma.as_device_ptr();
                let mut p4 = dx_coeff_scratch.as_device_ptr();
                let mut p5 = dgamma_out.as_device_ptr();
                let (mut pn, mut pc) = (n, c4);
                let mut params: [*mut c_void; 8] = [
                    (&mut p0 as *mut u64).cast(),
                    (&mut p1 as *mut u64).cast(),
                    (&mut p2 as *mut u64).cast(),
                    (&mut p3 as *mut u64).cast(),
                    (&mut p4 as *mut u64).cast(),
                    (&mut p5 as *mut u64).cast(),
                    (&mut pn as *mut u32).cast(),
                    (&mut pc as *mut u32).cast(),
                ];
                self.launch_vision(
                    "strata_rt_convnext_grn_bwd_coeff_dg",
                    (n, 1, 1),
                    (256, 1, 1),
                    &mut params,
                )?;
            }
            {
                let mut p0 = dy.as_device_ptr();
                let mut p1 = x_pre.as_device_ptr();
                let mut p2 = bias_ptr;
                let mut p3 = gx.as_device_ptr();
                let mut p4 = inv_mean.as_device_ptr();
                let mut p5 = gamma.as_device_ptr();
                let mut p6 = beta.as_device_ptr();
                let mut p7 = dx_coeff_scratch.as_device_ptr();
                let mut p8 = dx_out.as_device_ptr();
                let mut p9 = dbias_out_ptr;
                let mut p10 = y_recomp_out_ptr;
                let (mut pn, mut phw, mut pc) = (n, hw, c4);
                let mut params: [*mut c_void; 14] = [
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
                    (&mut pn as *mut u32).cast(),
                    (&mut phw as *mut u32).cast(),
                    (&mut pc as *mut u32).cast(),
                ];
                return self.launch_vision(
                    "strata_rt_convnext_gelu_grn_bwd_dx_h4",
                    (c_tiles, hw.div_ceil(256), n),
                    (32, 8, 1),
                    &mut params,
                );
            }
        }
        // Pass 1: a_dot[n, c], dgamma, dbeta
        {
            let mut p0 = dy.as_device_ptr();
            let mut p1 = x_pre.as_device_ptr();
            let mut p2 = bias_ptr;
            let mut p3 = gx.as_device_ptr();
            let mut p4 = inv_mean.as_device_ptr();
            let mut p5 = adot_scratch.as_device_ptr();
            let mut p6 = dgamma_out.as_device_ptr();
            let mut p7 = dbeta_out.as_device_ptr();
            let (mut pn, mut phw, mut pc, mut pih) = (n, hw, c4, u32::from(is_half));
            let mut params: [*mut c_void; 12] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(),
                (&mut p4 as *mut u64).cast(),
                (&mut p5 as *mut u64).cast(),
                (&mut p6 as *mut u64).cast(),
                (&mut p7 as *mut u64).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut phw as *mut u32).cast(),
                (&mut pc as *mut u32).cast(),
                (&mut pih as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_convnext_gelu_grn_bwd_stats",
                (c4.div_ceil(32), n, 1),
                (32, 8, 1),
                &mut params,
            )?;
        }
        // Pass 2: dx_coeff[n, c]
        {
            let mut p0 = adot_scratch.as_device_ptr();
            let mut p1 = gx.as_device_ptr();
            let mut p2 = inv_mean.as_device_ptr();
            let mut p3 = gamma.as_device_ptr();
            let mut p4 = dx_coeff_scratch.as_device_ptr();
            let (mut pn, mut pc) = (n, c4);
            let mut params: [*mut c_void; 7] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(),
                (&mut p4 as *mut u64).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut pc as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_convnext_grn_bwd_coeff",
                (n, 1, 1),
                (256, 1, 1),
                &mut params,
            )?;
        }
        // Pass 3: dx_pre + optional dbias1 + optional y_grn recompute
        {
            let mut p0 = dy.as_device_ptr();
            let mut p1 = x_pre.as_device_ptr();
            let mut p2 = bias_ptr;
            let mut p3 = gx.as_device_ptr();
            let mut p4 = inv_mean.as_device_ptr();
            let mut p5 = gamma.as_device_ptr();
            let mut p6 = beta.as_device_ptr();
            let mut p7 = dx_coeff_scratch.as_device_ptr();
            let mut p8 = dx_out.as_device_ptr();
            let mut p9 = dbias_out_ptr;
            let mut p10 = y_recomp_out_ptr;
            let (mut pn, mut phw, mut pc, mut pih) = (n, hw, c4, u32::from(is_half));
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
                (&mut pn as *mut u32).cast(),
                (&mut phw as *mut u32).cast(),
                (&mut pc as *mut u32).cast(),
                (&mut pih as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_convnext_gelu_grn_bwd_dx",
                (c4.div_ceil(32), hw.div_ceil(256), n),
                (32, 8, 1),
                &mut params,
            )
        }
    }

    /// M41 Bit-Exact FP8 (`e4m3fn` or `e5m2`) Quantize + Fused Per-Tensor `amax` Reduction.
    pub fn fp8_quantize_amax_async(
        &self,
        in_f32: &DeviceBuffer,
        scale_ptr: &DeviceBuffer,
        out_u8: &DeviceBuffer,
        amax_out_ptr: u64,
        n: u32,
        is_e5m2: bool,
    ) -> Result<(), RuntimeError> {
        if n == 0 {
            return Ok(());
        }
        let mut p0 = in_f32.as_device_ptr();
        let mut p1 = scale_ptr.as_device_ptr();
        let mut p2 = out_u8.as_device_ptr();
        let mut p3 = amax_out_ptr;
        let mut pn = n;
        let mut params: [*mut c_void; 5] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        let name = if is_e5m2 {
            "strata_rt_fp8_quantize_e5m2_amax"
        } else {
            "strata_rt_fp8_quantize_e4m3_amax"
        };
        self.launch_vision(name, (n.div_ceil(256), 1, 1), (256, 1, 1), &mut params)
    }

    /// M41 Bit-Exact FP8 (`e4m3fn` or `e5m2`) -> FP32 Dequantize with `inv_scale`.
    pub fn fp8_dequant_async(
        &self,
        in_u8: &DeviceBuffer,
        inv_scale_ptr: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        n: u32,
        is_e5m2: bool,
    ) -> Result<(), RuntimeError> {
        if n == 0 {
            return Ok(());
        }
        let mut p0 = in_u8.as_device_ptr();
        let mut p1 = inv_scale_ptr.as_device_ptr();
        let mut p2 = out_f32.as_device_ptr();
        let mut pn = n;
        let mut params: [*mut c_void; 4] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        let name = if is_e5m2 {
            "strata_rt_fp8_dequant_e5m2"
        } else {
            "strata_rt_fp8_dequant_e4m3"
        };
        self.launch_vision(name, (n.div_ceil(256), 1, 1), (256, 1, 1), &mut params)
    }

    /// M41 Zero-Host-Sync GPU Delayed Scaling-Factor History Update (`history[head] = amax`, update `scale`/`inv_scale`, reset `amax = 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_delayed_scale_update_async(
        &self,
        amax_in: &DeviceBuffer,
        history: &DeviceBuffer,
        head: &DeviceBuffer,
        scale_out: &DeviceBuffer,
        inv_scale_out: &DeviceBuffer,
        hist_len: u32,
        fp8_max: f32,
        margin: u32,
    ) -> Result<(), RuntimeError> {
        let mut p0 = amax_in.as_device_ptr();
        let mut p1 = history.as_device_ptr();
        let mut p2 = head.as_device_ptr();
        let mut p3 = scale_out.as_device_ptr();
        let mut p4 = inv_scale_out.as_device_ptr();
        let (mut phl, mut pmax, mut pmar) = (hist_len.max(1), fp8_max, margin);
        let mut params: [*mut c_void; 8] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut phl as *mut u32).cast(),
            (&mut pmax as *mut f32).cast(),
            (&mut pmar as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_fp8_delayed_scale_update",
            (1, 1, 1),
            (1, 1, 1),
            &mut params,
        )
    }

    /// M45 Fine-Grained `1x128` Block-Scaled FP8 Quantizer (`[M, K]` FP32 -> `[M, K]` FP8 + `[M, ceil(K/128)]` `inv_scales`).
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_quant_1x128_async(
        &self,
        in_f32: &DeviceBuffer,
        out_u8: &DeviceBuffer,
        inv_scales: &DeviceBuffer,
        m: u32,
        k: u32,
        is_e5m2: bool,
    ) -> Result<(), RuntimeError> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        let mut p0 = in_f32.as_device_ptr();
        let mut p1 = out_u8.as_device_ptr();
        let mut p2 = inv_scales.as_device_ptr();
        let (mut pm, mut pk) = (m, k);
        let mut params: [*mut c_void; 5] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
        ];
        let name = if is_e5m2 {
            "strata_rt_fp8_quant_1x128_e5m2"
        } else {
            "strata_rt_fp8_quant_1x128_e4m3"
        };
        self.launch_vision(name, (k.div_ceil(128), m, 1), (32, 1, 1), &mut params)
    }

    /// M45 Fine-Grained `128x128` Block-Scaled FP8 E4M3 Weight Quantizer (`[N, K]` -> `[N, K]` u8 + `[ceil(N/128), ceil(K/128)]` `inv_scales`).
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_quant_128x128_e4m3_async(
        &self,
        in_f32: &DeviceBuffer,
        out_u8: &DeviceBuffer,
        inv_scales: &DeviceBuffer,
        n: u32,
        k: u32,
    ) -> Result<(), RuntimeError> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        let mut p0 = in_f32.as_device_ptr();
        let mut p1 = out_u8.as_device_ptr();
        let mut p2 = inv_scales.as_device_ptr();
        let (mut pn, mut pk) = (n, k);
        let mut params: [*mut c_void; 5] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_fp8_quant_128x128_e4m3",
            (k.div_ceil(128), n.div_ceil(128), 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M45 Block-Scaled FP8 GEMM (`C[M,N] = A_fp8[M,K] @ B_fp8[N,K]^T`) with inner `K=128` FP32 promotion.
    ///
    /// - `b_scale_mode == 0`: `sb_f32` is `[ceil(N/128), ceil(K/128)]` (`128x128` weights).
    /// - `b_scale_mode == 1`: `sb_f32` is `[N, ceil(K/128)]` (`1x128` per-row scales for backward `dX`/`dW`).
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_blockscaled_gemm_async(
        &self,
        a_u8: &DeviceBuffer,
        b_u8: &DeviceBuffer,
        sa_f32: &DeviceBuffer,
        sb_f32: &DeviceBuffer,
        c_f32: &DeviceBuffer,
        amax_out_ptr: u64,
        m: u32,
        k: u32,
        n: u32,
        a_is_e5m2: bool,
        b_scale_mode: u32,
    ) -> Result<(), RuntimeError> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let mut p0 = a_u8.as_device_ptr();
        let mut p1 = b_u8.as_device_ptr();
        let mut p2 = sa_f32.as_device_ptr();
        let mut p3 = sb_f32.as_device_ptr();
        let mut p4 = c_f32.as_device_ptr();
        let mut p5 = amax_out_ptr;
        let (mut pm, mut pk, mut pn, mut pbm) = (m, k, n, b_scale_mode);
        let mut params: [*mut c_void; 10] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pbm as *mut u32).cast(),
        ];
        let name = if a_is_e5m2 {
            "strata_rt_fp8_blockscaled_gemm_e5m2_e4m3"
        } else {
            "strata_rt_fp8_blockscaled_gemm_e4m3"
        };
        let block_x = if self.target.supports_fp8_mma() {
            128
        } else {
            256
        };
        self.launch_vision(
            name,
            (n.div_ceil(64), m.div_ceil(64), 1),
            (block_x, 1, 1),
            &mut params,
        )
    }

    /// M41 Zero-Sync Finalizer updating per-tensor ternary absmean `gamma` after fused AdamW+Repack.
    pub fn finalize_ternary_gammas_async(
        &self,
        param_desc: &DeviceBuffer,
        n_tensors: u32,
    ) -> Result<(), RuntimeError> {
        if n_tensors == 0 {
            return Ok(());
        }
        let mut pd = param_desc.as_device_ptr();
        let mut pn = n_tensors;
        let mut params: [*mut c_void; 2] =
            [(&mut pd as *mut u64).cast(), (&mut pn as *mut u32).cast()];
        self.launch_vision(
            "strata_rt_finalize_ternary_gammas",
            (n_tensors.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M47 In-Register Orthogonal Fast Walsh-Hadamard Transform (`block_size in {32, 64, 128}`).
    pub fn fwht_f32_async(
        &self,
        in_f32: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        num_elems: u32,
        block_size: u32,
    ) -> Result<(), RuntimeError> {
        if num_elems == 0 {
            return Ok(());
        }
        let sym = match block_size {
            32 => "strata_rt_fwht_b32",
            64 => "strata_rt_fwht_b64",
            128 => "strata_rt_fwht_b128",
            other => {
                return Err(RuntimeError::InvalidArgument(format!(
                    "fwht requires block_size in {{32, 64, 128}}, got {other}"
                )));
            }
        };
        if !num_elems.is_multiple_of(block_size) {
            return Err(RuntimeError::InvalidArgument(format!(
                "fwht num_elems={num_elems} not divisible by block_size={block_size}"
            )));
        }
        let num_blocks = num_elems / block_size;
        let mut p0 = in_f32.as_device_ptr();
        let mut p1 = out_f32.as_device_ptr();
        let mut pnb = num_blocks;
        let mut params: [*mut c_void; 3] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut pnb as *mut u32).cast(),
        ];
        self.launch_vision(
            sym,
            (num_blocks.div_ceil(4), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M47 Fused Single-Pass In-Register `H_128` FWHT + `1x128` Block-Scaled FP8 E4M3FN Quantizer.
    pub fn fwht_fp8_quant_b128_async(
        &self,
        in_f32: &DeviceBuffer,
        out_u8: &DeviceBuffer,
        inv_scales: &DeviceBuffer,
        num_elems: u32,
    ) -> Result<(), RuntimeError> {
        if num_elems == 0 {
            return Ok(());
        }
        if !num_elems.is_multiple_of(128) {
            return Err(RuntimeError::InvalidArgument(format!(
                "fwht_fp8_quant_b128 requires num_elems % 128 == 0, got {num_elems}"
            )));
        }
        let num_blocks = num_elems / 128;
        let mut p0 = in_f32.as_device_ptr();
        let mut p1 = out_u8.as_device_ptr();
        let mut p2 = inv_scales.as_device_ptr();
        let mut pnb = num_blocks;
        let mut params: [*mut c_void; 4] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut pnb as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_fwht_fp8_quant_b128",
            (num_blocks.div_ceil(4), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M47 Lossless 32-Lane Interleaved 12-Bit rANS GPU Decode -> exact `u16` (BF16/FP16).
    #[allow(clippy::too_many_arguments)]
    pub fn zip_rans_decode_u16_async(
        &self,
        lut_u32: &DeviceBuffer,
        init_states_u32: &DeviceBuffer,
        word_offsets_u32: &DeviceBuffer,
        rans_words_u16: &DeviceBuffer,
        low_bytes_u8: &DeviceBuffer,
        out_u16: &DeviceBuffer,
        num_chunks: u32,
        chunk_elems: u32,
    ) -> Result<(), RuntimeError> {
        if num_chunks == 0 || chunk_elems == 0 {
            return Ok(());
        }
        let mut p0 = lut_u32.as_device_ptr();
        let mut p1 = init_states_u32.as_device_ptr();
        let mut p2 = word_offsets_u32.as_device_ptr();
        let mut p3 = rans_words_u16.as_device_ptr();
        let mut p4 = low_bytes_u8.as_device_ptr();
        let mut p5 = out_u16.as_device_ptr();
        let (mut pnc, mut pce) = (num_chunks, chunk_elems);
        let mut params: [*mut c_void; 8] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut pnc as *mut u32).cast(),
            (&mut pce as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_zip_rans_decode_u16",
            (num_chunks.div_ceil(8), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M58 (`strata-zip v2`) GPU-Parallel Lossless rANS Byte-Stream Decoder (`FP8`, `W4/W5`, cold KV).
    #[allow(clippy::too_many_arguments)]
    pub fn zip_rans_decode_bytes_async(
        &self,
        lut_u32: &DeviceBuffer,
        init_states_u32: &DeviceBuffer,
        word_offsets_u32: &DeviceBuffer,
        rans_words_u16: &DeviceBuffer,
        out_bytes_u8: &DeviceBuffer,
        num_chunks: u32,
        chunk_bytes: u32,
    ) -> Result<(), RuntimeError> {
        if num_chunks == 0 || chunk_bytes == 0 {
            return Ok(());
        }
        let mut p0 = lut_u32.as_device_ptr();
        let mut p1 = init_states_u32.as_device_ptr();
        let mut p2 = word_offsets_u32.as_device_ptr();
        let mut p3 = rans_words_u16.as_device_ptr();
        let mut p4 = out_bytes_u8.as_device_ptr();
        let (mut pnc, mut pcb) = (num_chunks, chunk_bytes);
        let mut params: [*mut c_void; 7] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut pnc as *mut u32).cast(),
            (&mut pcb as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_zip_rans_decode_bytes",
            (num_chunks.div_ceil(8), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M47 Fused In-Register Lossless rANS Decompress + BF16/FP16 GEMV (`y = W_zip @ x`).
    #[allow(clippy::too_many_arguments)]
    pub fn zip_rans_gemv_u16_async(
        &self,
        lut_u32: &DeviceBuffer,
        init_states_u32: &DeviceBuffer,
        word_offsets_u32: &DeviceBuffer,
        rans_words_u16: &DeviceBuffer,
        low_bytes_u8: &DeviceBuffer,
        x_f32: &DeviceBuffer,
        y_f32: &DeviceBuffer,
        n: u32,
        k: u32,
        is_bf16: bool,
    ) -> Result<(), RuntimeError> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        let mut p0 = lut_u32.as_device_ptr();
        let mut p1 = init_states_u32.as_device_ptr();
        let mut p2 = word_offsets_u32.as_device_ptr();
        let mut p3 = rans_words_u16.as_device_ptr();
        let mut p4 = low_bytes_u8.as_device_ptr();
        let mut p5 = x_f32.as_device_ptr();
        let mut p6 = y_f32.as_device_ptr();
        let (mut pn, mut pk, mut pbf) = (n, k, u32::from(is_bf16));
        let mut params: [*mut c_void; 10] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut p6 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pbf as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_zip_rans_gemv_u16",
            (n.div_ceil(8), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M47 `Strata-BasisMoE` Forward (`z = x @ V_e`, then fused `y = x @ W_base + z @ U_e + gamma_s * x @ S_{1:8}`).
    #[allow(clippy::too_many_arguments)]
    pub fn basis_moe_fwd_async(
        &self,
        x_f32: &DeviceBuffer,
        w_base_f32: &DeviceBuffer,
        u_f32: &DeviceBuffer,
        v_f32: &DeviceBuffer,
        s_packed_u32: &DeviceBuffer,
        gamma_s_f32: &DeviceBuffer,
        expert_ids_u32: &DeviceBuffer,
        z_scratch_f32: &DeviceBuffer,
        y_out_f32: &DeviceBuffer,
        t: u32,
        n: u32,
        k: u32,
        r: u32,
    ) -> Result<(), RuntimeError> {
        if t == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if !k.is_multiple_of(64) {
            return Err(RuntimeError::InvalidArgument(format!(
                "basis_moe requires K % 64 == 0, got {k}"
            )));
        }
        if r > 0 {
            let mut p0 = x_f32.as_device_ptr();
            let mut p1 = v_f32.as_device_ptr();
            let mut p2 = expert_ids_u32.as_device_ptr();
            let mut p3 = z_scratch_f32.as_device_ptr();
            let (mut pt, mut pk, mut pr) = (t, k, r);
            let mut params: [*mut c_void; 7] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(),
                (&mut pt as *mut u32).cast(),
                (&mut pk as *mut u32).cast(),
                (&mut pr as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_basis_moe_proj_v",
                (r, t, 1),
                (32, 1, 1),
                &mut params,
            )?;
        }
        let mut p0 = x_f32.as_device_ptr();
        let mut p1 = z_scratch_f32.as_device_ptr();
        let mut p2 = w_base_f32.as_device_ptr();
        let mut p3 = u_f32.as_device_ptr();
        let mut p4 = s_packed_u32.as_device_ptr();
        let mut p5 = gamma_s_f32.as_device_ptr();
        let mut p6 = expert_ids_u32.as_device_ptr();
        let mut p7 = y_out_f32.as_device_ptr();
        let (mut pt, mut pn, mut pk, mut pr) = (t, n, k, r);
        let mut params: [*mut c_void; 12] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut p6 as *mut u64).cast(),
            (&mut p7 as *mut u64).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pr as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_basis_moe_fwd_fused",
            (n.div_ceil(4), t, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M47 `Strata-BasisMoE` Exact 1:8 Sparse Residual Backward (`dX_inout += dX_s`, `dgamma_inout += dgamma_s`).
    #[allow(clippy::too_many_arguments)]
    pub fn basis_moe_bwd_sparse_async(
        &self,
        dy_f32: &DeviceBuffer,
        x_f32: &DeviceBuffer,
        s_packed_u32: &DeviceBuffer,
        gamma_s_f32: &DeviceBuffer,
        expert_ids_u32: &DeviceBuffer,
        dx_inout_f32: &DeviceBuffer,
        dgamma_inout_f32: &DeviceBuffer,
        t: u32,
        n: u32,
        k: u32,
    ) -> Result<(), RuntimeError> {
        if t == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let mut p0 = dy_f32.as_device_ptr();
        let mut p1 = x_f32.as_device_ptr();
        let mut p2 = s_packed_u32.as_device_ptr();
        let mut p3 = gamma_s_f32.as_device_ptr();
        let mut p4 = expert_ids_u32.as_device_ptr();
        let mut p5 = dx_inout_f32.as_device_ptr();
        let mut p6 = dgamma_inout_f32.as_device_ptr();
        let (mut pt, mut pn, mut pk) = (t, n, k);
        let mut params: [*mut c_void; 10] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut p6 as *mut u64).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_basis_moe_bwd_sparse",
            (n.div_ceil(4), t, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M48 Fused Block-Scaled (`B=256`) 8-Bit AdamW with Philox-4x32-7 Stochastic Rounding & Optional Half Mirror.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_8bit_sr_step_async(
        &self,
        w_f32: &DeviceBuffer,
        g_f32: &DeviceBuffer,
        m_i8: &DeviceBuffer,
        sv_u8: &DeviceBuffer,
        scale_m_f32: &DeviceBuffer,
        scale_sv_f32: &DeviceBuffer,
        w_half: Option<&DeviceBuffer>,
        n: u32,
        step: u32,
        seed: u32,
        half_mode: u32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
    ) -> Result<(), RuntimeError> {
        if n == 0 {
            return Ok(());
        }
        let s = step.max(1) as i32;
        let bc1 = (1.0_f64 - f64::from(beta1).powi(s)).max(1e-12);
        let bc2 = (1.0_f64 - f64::from(beta2).powi(s)).max(1e-12);
        let mut inv_bc1 = (1.0_f64 / bc1) as f32;
        let mut inv_sqrt_bc2 = (1.0_f64 / bc2.sqrt()) as f32;
        let mut p0 = w_f32.as_device_ptr();
        let mut p1 = g_f32.as_device_ptr();
        let mut p2 = m_i8.as_device_ptr();
        let mut p3 = sv_u8.as_device_ptr();
        let mut p4 = scale_m_f32.as_device_ptr();
        let mut p5 = scale_sv_f32.as_device_ptr();
        let mut p6 = w_half.map_or(0_u64, DeviceBuffer::as_device_ptr);
        let (mut pn, mut pstep, mut pseed, mut phm) =
            (n, step, seed, if p6 == 0 { 0 } else { half_mode });
        let (mut plr, mut pb1, mut pb2, mut peps, mut pwd) = (lr, beta1, beta2, eps, wd);
        let mut params: [*mut c_void; 18] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut p6 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pstep as *mut u32).cast(),
            (&mut pseed as *mut u32).cast(),
            (&mut phm as *mut u32).cast(),
            (&mut plr as *mut f32).cast(),
            (&mut pb1 as *mut f32).cast(),
            (&mut pb2 as *mut f32).cast(),
            (&mut peps as *mut f32).cast(),
            (&mut pwd as *mut f32).cast(),
            (&mut inv_bc1 as *mut f32).cast(),
            (&mut inv_sqrt_bc2 as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_adamw_8bit_sr_step",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M48 Fused Block-Scaled (`B=256`) 8-Bit Muon Nesterov Momentum Buffer Update with Philox-4x32-7 SR.
    #[allow(clippy::too_many_arguments)]
    pub fn muon_8bit_sr_step_async(
        &self,
        g_f32: &DeviceBuffer,
        buf_i8: &DeviceBuffer,
        scale_buf_f32: &DeviceBuffer,
        out_g_f32: &DeviceBuffer,
        n: u32,
        step: u32,
        seed: u32,
        nesterov: bool,
        momentum: f32,
    ) -> Result<(), RuntimeError> {
        if n == 0 {
            return Ok(());
        }
        let mut p0 = g_f32.as_device_ptr();
        let mut p1 = buf_i8.as_device_ptr();
        let mut p2 = scale_buf_f32.as_device_ptr();
        let mut p3 = out_g_f32.as_device_ptr();
        let (mut pn, mut pstep, mut pseed, mut pnest) = (n, step, seed, u32::from(nesterov));
        let mut pmom = momentum;
        let mut params: [*mut c_void; 9] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pstep as *mut u32).cast(),
            (&mut pseed as *mut u32).cast(),
            (&mut pnest as *mut u32).cast(),
            (&mut pmom as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_muon_8bit_sr_step",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M80 Sub-1-Bit LUT-Native Multiplication-Free K-Inverted SRAM Gather-Add Forward (`0.50 / 0.67 / 0.75 bpw`).
    ///
    /// Executes our Single-Kernel K-Inverted SRAM-LUT algorithm (`1.00x` exact zero-redundant LUT
    /// compute, ZERO global LUT buffer, ONE `bar.sync 0`, `M_SUB = 4` code-sharing over `14 TB/s` SRAM!).
    #[allow(clippy::too_many_arguments)]
    pub fn lut_vq_fwd_async(
        &self,
        x_f32: &DeviceBuffer,
        codes_u32: &DeviceBuffer,
        codebook_f32: &DeviceBuffer,
        scales_f32: &DeviceBuffer,
        y_f32: &DeviceBuffer,
        y_unscaled_ptr: u64,
        m: u32,
        n: u32,
        k: u32,
        g_dim: u32,
        is_u6: bool,
    ) -> Result<(), RuntimeError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if is_u6 {
            if g_dim != 8 || !k.is_multiple_of(8) {
                return Err(RuntimeError::InvalidArgument(format!(
                    "lut_vq_fwd u6 requires g_dim=8 and K%8==0, got g_dim={g_dim}, K={k}"
                )));
            }
        } else if (g_dim != 12 && g_dim != 16) || !k.is_multiple_of(g_dim) {
            return Err(RuntimeError::InvalidArgument(format!(
                "lut_vq_fwd u8 requires g_dim in {{12,16}} and K%g_dim==0, got g_dim={g_dim}, K={k}"
            )));
        }
        let g_blocks = k / g_dim;
        let mn = m.saturating_mul(n);
        let stream = self.active_stream();
        // Use hardware DMA `cuMemsetD32Async` (~0.4 us) instead of launching a separate zero kernel!
        let zeroed_y =
            unsafe { y_f32.memset_d32_raw_async(y_f32.as_device_ptr(), 0, mn as usize, stream)? };
        if !zeroed_y {
            self.fill_f32(y_f32, 0.0, mn)?;
        }
        if y_unscaled_ptr != 0 {
            let zeroed_yu =
                unsafe { y_f32.memset_d32_raw_async(y_unscaled_ptr, 0, mn as usize, stream)? };
            if !zeroed_yu {
                // SAFETY: caller guarantees `y_unscaled_ptr` points to >= `m * n` f32s on active stream.
                let yu_buf = unsafe {
                    self.session
                        .borrow_device_ptr(y_unscaled_ptr, (mn as usize) * 4)
                };
                self.fill_f32(&yu_buf, 0.0, mn)?;
            }
        }

        let mut p0 = x_f32.as_device_ptr();
        let mut p1 = codes_u32.as_device_ptr();
        let mut p2 = codebook_f32.as_device_ptr();
        let mut p3 = scales_f32.as_device_ptr();
        let mut p4 = y_f32.as_device_ptr();
        let mut p5 = y_unscaled_ptr;
        let (mut pm, mut pn, mut pgb, mut pgd) = (m, n, g_blocks, g_dim);
        if is_u6 {
            let mut params: [*mut c_void; 9] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(),
                (&mut p4 as *mut u64).cast(),
                (&mut p5 as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut pgb as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_lut_vq_kinv_u6_f32",
                (g_blocks.div_ceil(16), m.div_ceil(4), 1),
                (256, 1, 1),
                &mut params,
            )
        } else if m == 1 {
            // Ultra-fast M=1 K-Inverted B_TILE=16, N_SPLIT=4 kernel (4x fewer atomics, 0 collisions!)
            let n_split: u32 = if n >= 1024 { 4 } else { 1 };
            let mut n_chunk = n.div_ceil(n_split);
            let mut params: [*mut c_void; 10] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(),
                (&mut p4 as *mut u64).cast(),
                (&mut p5 as *mut u64).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut pgb as *mut u32).cast(),
                (&mut pgd as *mut u32).cast(),
                (&mut n_chunk as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_lut_vq_kinv16_m1_u8_f32",
                (g_blocks.div_ceil(16), n_split, 1),
                (256, 1, 1),
                &mut params,
            )
        } else {
            let mut params: [*mut c_void; 10] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(),
                (&mut p4 as *mut u64).cast(),
                (&mut p5 as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut pgb as *mut u32).cast(),
                (&mut pgd as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_lut_vq_kinv_u8_f32",
                (g_blocks.div_ceil(4), m.div_ceil(4), 1),
                (256, 1, 1),
                &mut params,
            )
        }
    }

    /// M80 Atomic-Free Global STE Backward for Sub-1-Bit LUT-VQ: computes exact `dX [M, K]` and
    /// `dC [K_cb, g_dim]` using SRAM-privatized `G_code [M, G, K_cb]` (0 global atomics!).
    #[allow(clippy::too_many_arguments)]
    pub fn lut_vq_bwd_async(
        &self,
        x_f32: &DeviceBuffer,
        dy_f32: &DeviceBuffer,
        codes_u32: &DeviceBuffer,
        codebook_f32: &DeviceBuffer,
        scales_f32: &DeviceBuffer,
        dx_f32: &DeviceBuffer,
        dc_f32: &DeviceBuffer,
        gcode_scratch_f32: &DeviceBuffer,
        m: u32,
        n: u32,
        k: u32,
        g_dim: u32,
        is_u6: bool,
    ) -> Result<(), RuntimeError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let g_blocks = k / g_dim;
        let k_cb: u32 = if is_u6 { 64 } else { 256 };
        // Pass 1: SRAM-privatized G_code[m, b, c] + exact STE dX[m, b*g_dim..+g_dim]
        {
            let mut p0 = dy_f32.as_device_ptr();
            let mut p1 = codes_u32.as_device_ptr();
            let mut p2 = codebook_f32.as_device_ptr();
            let mut p3 = scales_f32.as_device_ptr();
            let mut p4 = dx_f32.as_device_ptr();
            let mut p5 = gcode_scratch_f32.as_device_ptr();
            let (mut pm, mut pn, mut pgb, mut pgd, mut pkc, mut pu6) =
                (m, n, g_blocks, g_dim, k_cb, u32::from(is_u6));
            let mut params: [*mut c_void; 12] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(),
                (&mut p4 as *mut u64).cast(),
                (&mut p5 as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut pgb as *mut u32).cast(),
                (&mut pgd as *mut u32).cast(),
                (&mut pkc as *mut u32).cast(),
                (&mut pu6 as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_lut_vq_bwd_gcode_dx_f32",
                (g_blocks, m, 1),
                (256, 1, 1),
                &mut params,
            )?;
        }
        // Pass 2: Atomic-free dC[c, j] = sum_{m, b} G_code[m, b, c] * X[m, b*g_dim + j]
        {
            let mut p0 = x_f32.as_device_ptr();
            let mut p1 = gcode_scratch_f32.as_device_ptr();
            let mut p2 = dc_f32.as_device_ptr();
            let (mut ptmb, mut pgd, mut pkc) = (m.saturating_mul(g_blocks), g_dim, k_cb);
            let mut params: [*mut c_void; 6] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut ptmb as *mut u32).cast(),
                (&mut pgd as *mut u32).cast(),
                (&mut pkc as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_lut_vq_bwd_dc_f32",
                (k_cb, 1, 1),
                (256, 1, 1),
                &mut params,
            )
        }
    }

    /// M81 (Iteration 2) On-the-Fly Procedural Weight Synthesis Forward (`0` dense `[N, K]` HBM reads!):
    /// `Y = Y_kron(A, B, X) + (X @ V) @ U^T + gamma * MicroHash_theta(X)`.
    /// Uses Tensor-Core `mma.sync.m16n8k8` Kronecker Stage 1 & 2 (`fp16_weights = true`), decoupled
    /// low-register `lr_v + lr_u`, and K-Inverted SRAM Hash-LUT (`B_HASH = 16`, `0` HBM weight reads!).
    #[allow(clippy::too_many_arguments)]
    pub fn procedural_gemm_fwd_async(
        &self,
        x_f32: &DeviceBuffer,
        a_w: &DeviceBuffer,
        b_w: &DeviceBuffer,
        u_w: &DeviceBuffer,
        v_w: &DeviceBuffer,
        theta_w: &DeviceBuffer,
        z_scratch_f32: &DeviceBuffer,
        h_scratch_f32: &DeviceBuffer,
        y_f32: &DeviceBuffer,
        m: u32,
        n1: u32,
        n2: u32,
        k1: u32,
        k2: u32,
        p_terms: u32,
        rank: u32,
        h_len: u32,
        gamma: f32,
        fp16_weights: bool,
    ) -> Result<(), RuntimeError> {
        if m == 0 || n1 == 0 || n2 == 0 || k1 == 0 || k2 == 0 {
            return Ok(());
        }
        if fp16_weights
            && p_terms > 0
            && (!k1.is_multiple_of(8) || !k2.is_multiple_of(8) || !n2.is_multiple_of(8))
        {
            return Err(RuntimeError::InvalidArgument(format!(
                "procedural_gemm_fwd_async FP16 Tensor-Core path requires k1, k2, n2 divisible by 8 (got n1={n1}, n2={n2}, k1={k1}, k2={k2})"
            )));
        }
        let n_tot = n1.saturating_mul(n2);
        let k_tot = k1.saturating_mul(k2);
        let stream = self.active_stream();
        let do_hash = gamma != 0.0 && h_len >= 64;

        let g_blocks = k_tot / 64;
        let h_blk = (h_len / 64).max(1);
        let m_tiles = m.div_ceil(4);
        let lut_bytes = if do_hash {
            (m_tiles as u64) * (g_blocks as u64) * (h_blk as u64) * 8
        } else {
            0
        };
        let h_part_byte_off = (lut_bytes + 15) & !15;
        let h_part_bytes = (m_tiles as u64) * (g_blocks as u64) * 4 * (rank as u64) * 4;
        let z_avail_bytes = (m as u64) * (p_terms as u64) * (k1 as u64) * (n2 as u64) * 4;
        // Iteration 8: 4-Launch Zero-Memset Zero-Atomic Fused Pipeline!
        // Replaces memset(H) + lr_v + hash_build_lut with ONE single kernel reading X once!
        let use_fused_m4_lrv = fp16_weights
            && rank > 0
            && rank <= 64
            && rank.is_multiple_of(8)
            && k_tot >= 64
            && k_tot.is_multiple_of(64)
            && p_terms > 0
            && (h_part_byte_off + h_part_bytes) <= z_avail_bytes;

        if use_fused_m4_lrv {
            let mut px = x_f32.as_device_ptr();
            let mut pv = v_w.as_device_ptr();
            let mut pt = theta_w.as_device_ptr();
            let mut plut = z_scratch_f32.as_device_ptr();
            let mut phpart = z_scratch_f32.as_device_ptr() + h_part_byte_off;
            let (mut pm, mut pr, mut pgb, mut phb, mut pg, mut pdh) =
                (m, rank, g_blocks, h_blk, gamma, u32::from(do_hash));
            let mut params_lrv: [*mut c_void; 11] = [
                (&mut px as *mut u64).cast(),
                (&mut pv as *mut u64).cast(),
                (&mut pt as *mut u64).cast(),
                (&mut plut as *mut u64).cast(),
                (&mut phpart as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pr as *mut u32).cast(),
                (&mut pgb as *mut u32).cast(),
                (&mut phb as *mut u32).cast(),
                (&mut pg as *mut f32).cast(),
                (&mut pdh as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_proc_fused_lrv_hash_build_m4_f16w",
                (g_blocks, m_tiles, 1),
                (64, 1, 1),
                &mut params_lrv,
            )?;

            let mut pu = u_w.as_device_ptr();
            let mut py = y_f32.as_device_ptr();
            let (mut pn, mut phpg) = (n_tot, g_blocks);
            let mut params_f4: [*mut c_void; 11] = [
                (&mut phpart as *mut u64).cast(),
                (&mut pu as *mut u64).cast(),
                (&mut plut as *mut u64).cast(),
                (&mut py as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut pr as *mut u32).cast(),
                (&mut pgb as *mut u32).cast(),
                (&mut phb as *mut u32).cast(),
                (&mut pdh as *mut u32).cast(),
                (&mut phpg as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_proc_fused_lru_hash_m4_f16w",
                (n_tot.div_ceil(64), m_tiles, 1),
                (256, 1, 1),
                &mut params_f4,
            )?;
        } else {
            // General path (FP32 exact gradcheck, R > 64, P == 0, or tiny scratch buffers)
            if rank > 0 {
                let h_elems = m.saturating_mul(rank);
                let zeroed_h = unsafe {
                    h_scratch_f32.memset_d32_raw_async(
                        h_scratch_f32.as_device_ptr(),
                        0,
                        h_elems as usize,
                        stream,
                    )?
                };
                if !zeroed_h {
                    self.fill_f32(h_scratch_f32, 0.0, h_elems)?;
                }
                let k_splits = if k_tot >= 1024 {
                    if fp16_weights {
                        (80u32 / m_tiles.max(1)).clamp(20, 64)
                    } else {
                        64u32
                    }
                } else {
                    1u32
                };
                let mut k_chunk = k_tot.div_ceil(k_splits).max(32);
                let grid_y = k_tot.div_ceil(k_chunk).max(1);
                let mut p0 = x_f32.as_device_ptr();
                let mut p1 = v_w.as_device_ptr();
                let mut p2 = h_scratch_f32.as_device_ptr();
                let (mut pm, mut pk, mut pr) = (m, k_tot, rank);
                let mut params_v: [*mut c_void; 7] = [
                    (&mut p0 as *mut u64).cast(),
                    (&mut p1 as *mut u64).cast(),
                    (&mut p2 as *mut u64).cast(),
                    (&mut pm as *mut u32).cast(),
                    (&mut pk as *mut u32).cast(),
                    (&mut pr as *mut u32).cast(),
                    (&mut k_chunk as *mut u32).cast(),
                ];
                if fp16_weights {
                    self.launch_vision(
                        "strata_rt_proc_lr_v_v8_f16w",
                        (rank.div_ceil(64), grid_y, m_tiles),
                        (128, 1, 1),
                        &mut params_v,
                    )?;
                } else {
                    self.launch_vision(
                        "strata_rt_proc_lr_v_f32",
                        (rank.div_ceil(32), grid_y, m_tiles),
                        (32, 1, 1),
                        &mut params_v,
                    )?;
                }
            }

            let use_m4_hash = fp16_weights && m >= 2;
            if do_hash {
                let mut p0 = x_f32.as_device_ptr();
                let mut p1 = theta_w.as_device_ptr();
                let mut p2 = z_scratch_f32.as_device_ptr();
                let (mut pm, mut pgb, mut phb, mut pg) = (m, g_blocks, h_blk, gamma);
                if use_m4_hash {
                    let mut params_bl4: [*mut c_void; 7] = [
                        (&mut p0 as *mut u64).cast(),
                        (&mut p1 as *mut u64).cast(),
                        (&mut p2 as *mut u64).cast(),
                        (&mut pm as *mut u32).cast(),
                        (&mut pgb as *mut u32).cast(),
                        (&mut phb as *mut u32).cast(),
                        (&mut pg as *mut f32).cast(),
                    ];
                    self.launch_vision(
                        "strata_rt_proc_hash_build_lut_m4_f16w",
                        (g_blocks, m_tiles, 1),
                        (64, 1, 1),
                        &mut params_bl4,
                    )?;
                } else {
                    let mut params_bl: [*mut c_void; 6] = [
                        (&mut p0 as *mut u64).cast(),
                        (&mut p1 as *mut u64).cast(),
                        (&mut p2 as *mut u64).cast(),
                        (&mut pgb as *mut u32).cast(),
                        (&mut phb as *mut u32).cast(),
                        (&mut pg as *mut f32).cast(),
                    ];
                    let kname = if fp16_weights {
                        "strata_rt_proc_hash_build_lut_f16w"
                    } else {
                        "strata_rt_proc_hash_build_lut_f32"
                    };
                    self.launch_vision(kname, (g_blocks, m, 1), (64, 1, 1), &mut params_bl)?;
                }
            }

            if rank > 0 || do_hash {
                let mut ph = h_scratch_f32.as_device_ptr();
                let mut pu = u_w.as_device_ptr();
                let mut plut = z_scratch_f32.as_device_ptr();
                let mut py = y_f32.as_device_ptr();
                let (mut pm, mut pn, mut pr, mut pgb, mut phb, mut pdh, mut phpg) =
                    (m, n_tot, rank, g_blocks, h_blk, u32::from(do_hash), 0u32);
                if use_m4_hash {
                    let mut params_f4: [*mut c_void; 11] = [
                        (&mut ph as *mut u64).cast(),
                        (&mut pu as *mut u64).cast(),
                        (&mut plut as *mut u64).cast(),
                        (&mut py as *mut u64).cast(),
                        (&mut pm as *mut u32).cast(),
                        (&mut pn as *mut u32).cast(),
                        (&mut pr as *mut u32).cast(),
                        (&mut pgb as *mut u32).cast(),
                        (&mut phb as *mut u32).cast(),
                        (&mut pdh as *mut u32).cast(),
                        (&mut phpg as *mut u32).cast(),
                    ];
                    self.launch_vision(
                        "strata_rt_proc_fused_lru_hash_m4_f16w",
                        (n_tot.div_ceil(64), m_tiles, 1),
                        (256, 1, 1),
                        &mut params_f4,
                    )?;
                } else {
                    let mut params_f: [*mut c_void; 9] = [
                        (&mut ph as *mut u64).cast(),
                        (&mut pu as *mut u64).cast(),
                        (&mut plut as *mut u64).cast(),
                        (&mut py as *mut u64).cast(),
                        (&mut pn as *mut u32).cast(),
                        (&mut pr as *mut u32).cast(),
                        (&mut pgb as *mut u32).cast(),
                        (&mut phb as *mut u32).cast(),
                        (&mut pdh as *mut u32).cast(),
                    ];
                    let kname = if fp16_weights {
                        "strata_rt_proc_fused_lru_hash_f16w"
                    } else {
                        "strata_rt_proc_fused_lru_hash_f32"
                    };
                    self.launch_vision(
                        kname,
                        (n_tot.div_ceil(64), m, 1),
                        (256, 1, 1),
                        &mut params_f,
                    )?;
                }
            } else {
                let mn = m.saturating_mul(n_tot);
                let zeroed_y = unsafe {
                    y_f32.memset_d32_raw_async(y_f32.as_device_ptr(), 0, mn as usize, stream)?
                };
                if !zeroed_y {
                    self.fill_f32(y_f32, 0.0, mn)?;
                }
            }
        }

        // 3. Kronecker Stage 1 + Stage 2 (reuses `z_scratch` cleanly as transposed `Z_T`!)
        if p_terms > 0 {
            let mut p0 = x_f32.as_device_ptr();
            let mut p1 = b_w.as_device_ptr();
            let mut p2 = z_scratch_f32.as_device_ptr();
            let (mut pm, mut pp, mut pk1, mut pk2, mut pn2) = (m, p_terms, k1, k2, n2);
            let mut params1: [*mut c_void; 8] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pp as *mut u32).cast(),
                (&mut pk1 as *mut u32).cast(),
                (&mut pk2 as *mut u32).cast(),
                (&mut pn2 as *mut u32).cast(),
            ];
            if fp16_weights {
                let use_k1_64 = m >= 4
                    && k1.is_multiple_of(64)
                    && n2.is_multiple_of(64)
                    && k2.is_multiple_of(32);
                if use_k1_64 {
                    self.launch_vision(
                        "strata_rt_proc_kron1_tc_64x64_f16w",
                        (n2 / 64, k1 / 64, m.saturating_mul(p_terms)),
                        (128, 1, 1),
                        &mut params1,
                    )?;
                } else {
                    self.launch_vision(
                        "strata_rt_proc_kron1_tc_f16w",
                        (n2.div_ceil(32), k1.div_ceil(32), m.saturating_mul(p_terms)),
                        (128, 1, 1),
                        &mut params1,
                    )?;
                }
                let use_k2_64 = m >= 4
                    && n1.is_multiple_of(64)
                    && n2.is_multiple_of(64)
                    && k1.is_multiple_of(32);
                let target_splits = if use_k2_64 {
                    if m <= 4 {
                        16u32
                    } else if m <= 8 {
                        4u32
                    } else {
                        2u32
                    }
                } else if m <= 2 {
                    8u32
                } else if m <= 4 {
                    4u32
                } else if m <= 8 {
                    2u32
                } else {
                    1u32 // M >= 16: 32x32 with p_splits=1 -> 64 CTAs & ZERO GLOBAL ATOMICS!
                };
                let mut p_splits = p_terms.min(target_splits).max(1);
                let mut pa = a_w.as_device_ptr();
                let mut pz = z_scratch_f32.as_device_ptr();
                let mut py = y_f32.as_device_ptr();
                let (mut pm2, mut pn1_2, mut pn2_2, mut pk1_2, mut pp2) = (m, n1, n2, k1, p_terms);
                let mut params2: [*mut c_void; 9] = [
                    (&mut pa as *mut u64).cast(),
                    (&mut pz as *mut u64).cast(),
                    (&mut py as *mut u64).cast(),
                    (&mut pm2 as *mut u32).cast(),
                    (&mut pn1_2 as *mut u32).cast(),
                    (&mut pn2_2 as *mut u32).cast(),
                    (&mut pk1_2 as *mut u32).cast(),
                    (&mut pp2 as *mut u32).cast(),
                    (&mut p_splits as *mut u32).cast(),
                ];
                if use_k2_64 {
                    self.launch_vision(
                        "strata_rt_proc_kron2_tc_64x64_f16w",
                        (n2 / 64, n1 / 64, m.saturating_mul(p_splits)),
                        (128, 1, 1),
                        &mut params2,
                    )?;
                } else {
                    self.launch_vision(
                        "strata_rt_proc_kron2_tc_f16w",
                        (n2.div_ceil(32), n1.div_ceil(32), m.saturating_mul(p_splits)),
                        (128, 1, 1),
                        &mut params2,
                    )?;
                }
            } else {
                self.launch_vision(
                    "strata_rt_proc_kron1_f32",
                    (k1.div_ceil(4), p_terms, m.div_ceil(4)),
                    (64, 1, 1),
                    &mut params1,
                )?;
                let mut pa = a_w.as_device_ptr();
                let mut pz = z_scratch_f32.as_device_ptr();
                let mut py = y_f32.as_device_ptr();
                let (mut pm2, mut pn1_2, mut pn2_2, mut pk1_2, mut pp2) = (m, n1, n2, k1, p_terms);
                let mut params2: [*mut c_void; 8] = [
                    (&mut pa as *mut u64).cast(),
                    (&mut pz as *mut u64).cast(),
                    (&mut py as *mut u64).cast(),
                    (&mut pm2 as *mut u32).cast(),
                    (&mut pn1_2 as *mut u32).cast(),
                    (&mut pn2_2 as *mut u32).cast(),
                    (&mut pk1_2 as *mut u32).cast(),
                    (&mut pp2 as *mut u32).cast(),
                ];
                self.launch_vision(
                    "strata_rt_proc_kron2_f32",
                    (n_tot.div_ceil(128), m.div_ceil(4), 1),
                    (128, 1, 1),
                    &mut params2,
                )?;
            }
        }
        Ok(())
    }

    /// M81 Atomic-Free Global Block-64 Micro-Hash Backward: adds `gamma * dY @ W_hash` into `dx_f32`
    /// and writes exact `dTheta` into `dtheta_f32` using SRAM-privatized `ghash_scratch_f32 [M, K/64, H/64]`
    /// (ZERO global atomics, ZERO dense `[N, K]` materialization!).
    #[allow(clippy::too_many_arguments)]
    pub fn procedural_hash_bwd_async(
        &self,
        x_f32: &DeviceBuffer,
        dy_f32: &DeviceBuffer,
        theta_f32: &DeviceBuffer,
        dx_f32: &DeviceBuffer,
        dtheta_f32: &DeviceBuffer,
        ghash_scratch_f32: &DeviceBuffer,
        m: u32,
        n: u32,
        k: u32,
        h_len: u32,
        gamma: f32,
        need_dx: bool,
        need_dtheta: bool,
    ) -> Result<(), RuntimeError> {
        if m == 0 || n == 0 || k == 0 || h_len < 64 || gamma == 0.0 {
            if need_dtheta && h_len > 0 {
                let zeroed = unsafe {
                    dtheta_f32.memset_d32_raw_async(
                        dtheta_f32.as_device_ptr(),
                        0,
                        h_len as usize,
                        self.active_stream(),
                    )?
                };
                if !zeroed {
                    self.fill_f32(dtheta_f32, 0.0, h_len)?;
                }
            }
            return Ok(());
        }
        let g_blocks = k / 64;
        let h_blk = h_len / 64;

        // Pass 1: SRAM-privatized G_hash[m, b, v] + exact dX += G_hash @ theta
        if need_dx || need_dtheta {
            let mut p0 = dy_f32.as_device_ptr();
            let mut p1 = theta_f32.as_device_ptr();
            let mut p2 = dx_f32.as_device_ptr();
            let mut p3 = ghash_scratch_f32.as_device_ptr();
            let (mut pn, mut pgb, mut phb, mut pg, mut pndx) =
                (n, g_blocks, h_blk, gamma, u32::from(need_dx));
            let mut params: [*mut c_void; 9] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut pgb as *mut u32).cast(),
                (&mut phb as *mut u32).cast(),
                (&mut pg as *mut f32).cast(),
                (&mut pndx as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_proc_hash_bwd_ghash_dx_f32",
                (g_blocks, m, 1),
                (256, 1, 1),
                &mut params,
            )?;
        }

        // Pass 2: Atomic-free dTheta[v, j] = sum_{m, b} G_hash[m, b, v] * X[m, 16*b + j]
        if need_dtheta {
            let mut p0 = x_f32.as_device_ptr();
            let mut p1 = ghash_scratch_f32.as_device_ptr();
            let mut p2 = dtheta_f32.as_device_ptr();
            let (mut ptmg, mut phb) = (m.saturating_mul(g_blocks), h_blk);
            let mut params: [*mut c_void; 5] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut ptmg as *mut u32).cast(),
                (&mut phb as *mut u32).cast(),
            ];
            self.launch_vision(
                "strata_rt_proc_hash_bwd_dtheta_f32",
                (h_blk, 1, 1),
                (256, 1, 1),
                &mut params,
            )?;
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Milestone 83 — Single-Kernel SRAM-Resident Nonlinear TTT-MLP / TTT-SwiGLU
    //                (`TTT-SGD-Mom` & 2-Step In-SRAM Newton-Schulz `TTT-Muon`)
    // -------------------------------------------------------------------------

    /// M83 Single-Kernel `30 KiB` SRAM-Resident Nonlinear Living-Weights Forward (`D = 32`).
    ///
    /// - `act_mode`: `0` = `TTT-MLP-SiLU`, `1` = `TTT-SwiGLU`.
    /// - `opt_mode`: `0` = `TTT-SGD-Mom`, `1` = `TTT-Muon` (2-step in-SRAM Newton-Schulz).
    /// - `state_out_ptr` / `ckpt_ptr`: pass `0` to skip (`ckpt_ptr = 0` gives strict `O(1)` memory!).
    #[allow(clippy::too_many_arguments)]
    pub fn ttt_living_fwd_d32_async(
        &self,
        q_f32: &DeviceBuffer,
        k_f32: &DeviceBuffer,
        v_f32: &DeviceBuffer,
        eta_f32: &DeviceBuffer,
        lambda_f32: &DeviceBuffer,
        state_in_f32: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        state_out_ptr: u64,
        ckpt_ptr: u64,
        bh: u32,
        seq_len: u32,
        b_ttt: u32,
        act_mode: u32,
        opt_mode: u32,
        mu: f32,
        ckpt_stride: u32,
    ) -> Result<(), RuntimeError> {
        if bh == 0 || seq_len == 0 {
            return Ok(());
        }
        if b_ttt == 0 {
            return Err(RuntimeError::InvalidArgument(
                "ttt_living_fwd_d32_async requires b_ttt >= 1".to_string(),
            ));
        }
        let mut p0 = q_f32.as_device_ptr();
        let mut p1 = k_f32.as_device_ptr();
        let mut p2 = v_f32.as_device_ptr();
        let mut p3 = eta_f32.as_device_ptr();
        let mut p4 = lambda_f32.as_device_ptr();
        let mut p5 = state_in_f32.as_device_ptr();
        let mut p6 = out_f32.as_device_ptr();
        let mut p7 = state_out_ptr;
        let mut p8 = ckpt_ptr;
        let (mut pbh, mut pt, mut pb, mut pact, mut popt, mut pmu, mut pstr) = (
            bh,
            seq_len,
            b_ttt,
            act_mode,
            opt_mode,
            mu,
            ckpt_stride.max(1),
        );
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
            (&mut pbh as *mut u32).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut pb as *mut u32).cast(),
            (&mut pact as *mut u32).cast(),
            (&mut popt as *mut u32).cast(),
            (&mut pmu as *mut f32).cast(),
            (&mut pstr as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_ttt_living_fwd_d32",
            (bh, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M83 Vectorized `v4.f32` Fast-Weight State Snapshot & Speculative Rollback (`< 5 us`, `0.00e0`).
    pub fn ttt_state_copy_async(
        &self,
        src_f32: &DeviceBuffer,
        dst_f32: &DeviceBuffer,
        num_floats: u32,
    ) -> Result<(), RuntimeError> {
        if num_floats == 0 {
            return Ok(());
        }
        if !num_floats.is_multiple_of(4) {
            return Err(RuntimeError::InvalidArgument(format!(
                "ttt_state_copy_async requires num_floats % 4 == 0 (got {num_floats})"
            )));
        }
        let mut p0 = src_f32.as_device_ptr();
        let mut p1 = dst_f32.as_device_ptr();
        let mut pn4 = num_floats / 4;
        let mut params: [*mut c_void; 3] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut pn4 as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_ttt_state_copy_f32",
            (pn4.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    // -------------------------------------------------------------------------
    // Milestone 84 — Exact Second-Order Bilevel Meta-Backward (`46.5 KiB` SRAM)
    // -------------------------------------------------------------------------

    /// M84 Single-Kernel `46.5 KiB` Static-SRAM Chunk-Checkpointed Exact Second-Order Bilevel
    /// Meta-Backward for Nonlinear `TTT-MLP` (`SiLU`) & `TTT-SwiGLU` (`TTT-SGD-Mom` & `TTT-Muon`).
    #[allow(clippy::too_many_arguments)]
    pub fn ttt_living_bwd_d32_async(
        &self,
        q_f32: &DeviceBuffer,
        k_f32: &DeviceBuffer,
        v_f32: &DeviceBuffer,
        eta_f32: &DeviceBuffer,
        lambda_f32: &DeviceBuffer,
        ckpt_f32: &DeviceBuffer,
        dout_f32: &DeviceBuffer,
        dstate_out_ptr: u64,
        dq_f32: &DeviceBuffer,
        dk_f32: &DeviceBuffer,
        dv_f32: &DeviceBuffer,
        deta_f32: &DeviceBuffer,
        dlambda_f32: &DeviceBuffer,
        dstate_in_ptr: u64,
        w_scratch_f32: &DeviceBuffer,
        bh: u32,
        seq_len: u32,
        b_ttt: u32,
        act_mode: u32,
        opt_mode: u32,
        mu: f32,
        ckpt_stride: u32,
    ) -> Result<(), RuntimeError> {
        if bh == 0 || seq_len == 0 {
            return Ok(());
        }
        if b_ttt == 0 {
            return Err(RuntimeError::InvalidArgument(
                "ttt_living_bwd_d32_async requires b_ttt >= 1".to_string(),
            ));
        }
        let mut p0 = q_f32.as_device_ptr();
        let mut p1 = k_f32.as_device_ptr();
        let mut p2 = v_f32.as_device_ptr();
        let mut p3 = eta_f32.as_device_ptr();
        let mut p4 = lambda_f32.as_device_ptr();
        let mut p5 = ckpt_f32.as_device_ptr();
        let mut p6 = dout_f32.as_device_ptr();
        let mut p7 = dstate_out_ptr;
        let mut p8 = dq_f32.as_device_ptr();
        let mut p9 = dk_f32.as_device_ptr();
        let mut p10 = dv_f32.as_device_ptr();
        let mut p11 = deta_f32.as_device_ptr();
        let mut p12 = dlambda_f32.as_device_ptr();
        let mut p13 = dstate_in_ptr;
        let mut p14 = w_scratch_f32.as_device_ptr();
        let (mut pbh, mut pt, mut pb, mut pact, mut popt, mut pmu, mut pstr) = (
            bh,
            seq_len,
            b_ttt,
            act_mode,
            opt_mode,
            mu,
            ckpt_stride.max(1),
        );
        let mut params: [*mut c_void; 22] = [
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
            (&mut p13 as *mut u64).cast(),
            (&mut p14 as *mut u64).cast(),
            (&mut pbh as *mut u32).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut pb as *mut u32).cast(),
            (&mut pact as *mut u32).cast(),
            (&mut popt as *mut u32).cast(),
            (&mut pmu as *mut f32).cast(),
            (&mut pstr as *mut u32).cast(),
        ];
        self.launch_vision(
            "strata_rt_ttt_living_bwd_d32",
            (bh, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    // -------------------------------------------------------------------------
    // Milestone 86 — Generalized Meta-Invented Plasticity Fwd/Bwd (`D = 32`)
    // -------------------------------------------------------------------------

    /// M86 Generalized Invented-Plasticity `30.5 KiB` SRAM Forward (`err_clip_c`, `surp_gamma`,
    /// `surp_beta`, `spec_rho`, `anchor_kappa`).
    #[allow(clippy::too_many_arguments)]
    pub fn ttt_plastic_fwd_d32_async(
        &self,
        q_f32: &DeviceBuffer,
        k_f32: &DeviceBuffer,
        v_f32: &DeviceBuffer,
        eta_f32: &DeviceBuffer,
        lambda_f32: &DeviceBuffer,
        state_in_f32: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        state_out_ptr: u64,
        ckpt_ptr: u64,
        bh: u32,
        seq_len: u32,
        b_ttt: u32,
        act_mode: u32,
        ckpt_stride: u32,
        mu: f32,
        err_clip_c: f32,
        surp_gamma: f32,
        surp_beta: f32,
        spec_rho: f32,
        anchor_kappa: f32,
    ) -> Result<(), RuntimeError> {
        if bh == 0 || seq_len == 0 {
            return Ok(());
        }
        if b_ttt == 0 {
            return Err(RuntimeError::InvalidArgument(
                "ttt_plastic_fwd_d32_async requires b_ttt >= 1".to_string(),
            ));
        }
        let mut p0 = q_f32.as_device_ptr();
        let mut p1 = k_f32.as_device_ptr();
        let mut p2 = v_f32.as_device_ptr();
        let mut p3 = eta_f32.as_device_ptr();
        let mut p4 = lambda_f32.as_device_ptr();
        let mut p5 = state_in_f32.as_device_ptr();
        let mut p6 = out_f32.as_device_ptr();
        let mut p7 = state_out_ptr;
        let mut p8 = ckpt_ptr;
        let (mut pbh, mut pt, mut pb, mut pact, mut pstr) =
            (bh, seq_len, b_ttt, act_mode, ckpt_stride.max(1));
        let (mut pmu, mut pc, mut pg, mut pbt, mut prho, mut pkap) = (
            mu,
            err_clip_c,
            surp_gamma,
            surp_beta,
            spec_rho,
            anchor_kappa,
        );
        let mut params: [*mut c_void; 20] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut p3 as *mut u64).cast(),
            (&mut p4 as *mut u64).cast(),
            (&mut p5 as *mut u64).cast(),
            (&mut p6 as *mut u64).cast(),
            (&mut p7 as *mut u64).cast(),
            (&mut p8 as *mut u64).cast(),
            (&mut pbh as *mut u32).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut pb as *mut u32).cast(),
            (&mut pact as *mut u32).cast(),
            (&mut pstr as *mut u32).cast(),
            (&mut pmu as *mut f32).cast(),
            (&mut pc as *mut f32).cast(),
            (&mut pg as *mut f32).cast(),
            (&mut pbt as *mut f32).cast(),
            (&mut prho as *mut f32).cast(),
            (&mut pkap as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_ttt_plastic_fwd_d32",
            (bh, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M86 Generalized Invented-Plasticity `46.5 KiB` SRAM Exact Second-Order Bilevel Backward.
    #[allow(clippy::too_many_arguments)]
    pub fn ttt_plastic_bwd_d32_async(
        &self,
        q_f32: &DeviceBuffer,
        k_f32: &DeviceBuffer,
        v_f32: &DeviceBuffer,
        eta_f32: &DeviceBuffer,
        lambda_f32: &DeviceBuffer,
        state_in_f32: &DeviceBuffer,
        ckpt_f32: &DeviceBuffer,
        dout_f32: &DeviceBuffer,
        dstate_out_ptr: u64,
        dq_f32: &DeviceBuffer,
        dk_f32: &DeviceBuffer,
        dv_f32: &DeviceBuffer,
        deta_f32: &DeviceBuffer,
        dlambda_f32: &DeviceBuffer,
        dstate_in_ptr: u64,
        w_scratch_f32: &DeviceBuffer,
        bh: u32,
        seq_len: u32,
        b_ttt: u32,
        act_mode: u32,
        ckpt_stride: u32,
        mu: f32,
        err_clip_c: f32,
        surp_gamma: f32,
        surp_beta: f32,
        spec_rho: f32,
        anchor_kappa: f32,
    ) -> Result<(), RuntimeError> {
        if bh == 0 || seq_len == 0 {
            return Ok(());
        }
        if b_ttt == 0 {
            return Err(RuntimeError::InvalidArgument(
                "ttt_plastic_bwd_d32_async requires b_ttt >= 1".to_string(),
            ));
        }
        let mut p0 = q_f32.as_device_ptr();
        let mut p1 = k_f32.as_device_ptr();
        let mut p2 = v_f32.as_device_ptr();
        let mut p3 = eta_f32.as_device_ptr();
        let mut p4 = lambda_f32.as_device_ptr();
        let mut p5 = state_in_f32.as_device_ptr();
        let mut p6 = ckpt_f32.as_device_ptr();
        let mut p7 = dout_f32.as_device_ptr();
        let mut p8 = dstate_out_ptr;
        let mut p9 = dq_f32.as_device_ptr();
        let mut p10 = dk_f32.as_device_ptr();
        let mut p11 = dv_f32.as_device_ptr();
        let mut p12 = deta_f32.as_device_ptr();
        let mut p13 = dlambda_f32.as_device_ptr();
        let mut p14 = dstate_in_ptr;
        let mut p15 = w_scratch_f32.as_device_ptr();
        let (mut pbh, mut pt, mut pb, mut pact, mut pstr) =
            (bh, seq_len, b_ttt, act_mode, ckpt_stride.max(1));
        let (mut pmu, mut pc, mut pg, mut pbt, mut prho, mut pkap) = (
            mu,
            err_clip_c,
            surp_gamma,
            surp_beta,
            spec_rho,
            anchor_kappa,
        );
        let mut params: [*mut c_void; 27] = [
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
            (&mut p13 as *mut u64).cast(),
            (&mut p14 as *mut u64).cast(),
            (&mut p15 as *mut u64).cast(),
            (&mut pbh as *mut u32).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut pb as *mut u32).cast(),
            (&mut pact as *mut u32).cast(),
            (&mut pstr as *mut u32).cast(),
            (&mut pmu as *mut f32).cast(),
            (&mut pc as *mut f32).cast(),
            (&mut pg as *mut f32).cast(),
            (&mut pbt as *mut f32).cast(),
            (&mut prho as *mut f32).cast(),
            (&mut pkap as *mut f32).cast(),
        ];
        self.launch_vision(
            "strata_rt_ttt_plastic_bwd_d32",
            (bh, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// 2D Box-Biased & Rectangular Cross-Attention FlashAttention-2 Forward (`D <= 128`, `0` O(Q*M) HBM).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_bias_fwd_async(
        &self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        bias_ptr: u64,
        out: &DeviceBuffer,
        lse: &DeviceBuffer,
        bsz: u32,
        hq: u32,
        hkv: u32,
        qlen: u32,
        kvlen: u32,
        hdim: u32,
        scale: f32,
        causal: bool,
        window: u32,
        bias_stride_b: u64,
        bias_stride_h: u64,
    ) -> Result<(), RuntimeError> {
        if hdim == 0 || hdim > 128 {
            return Err(RuntimeError::InvalidArgument(format!(
                "flash_attn_bias requires 1 <= hdim <= 128, got {hdim}"
            )));
        }
        if hkv == 0 || !hq.is_multiple_of(hkv) {
            return Err(RuntimeError::InvalidArgument(format!(
                "flash_attn_bias requires heads_q ({hq}) divisible by heads_kv ({hkv})"
            )));
        }
        if bsz == 0 || hq == 0 || qlen == 0 || kvlen == 0 {
            return Ok(());
        }
        let (mut pq, mut pk, mut pv, mut pb, mut po, mut pl) = (
            q.as_device_ptr(),
            k.as_device_ptr(),
            v.as_device_ptr(),
            bias_ptr,
            out.as_device_ptr(),
            lse.as_device_ptr(),
        );
        let (mut p_bsz, mut p_hq, mut p_hkv, mut p_ql, mut p_kvl, mut p_hd) =
            (bsz, hq, hkv, qlen, kvlen, hdim);
        let mut p_sc = scale;
        let mut p_cs = u32::from(causal);
        let mut p_win = window;
        let (mut p_sb, mut p_sh) = (bias_stride_b, bias_stride_h);
        let mut params: [*mut c_void; 17] = [
            (&raw mut pq).cast(),
            (&raw mut pk).cast(),
            (&raw mut pv).cast(),
            (&raw mut pb).cast(),
            (&raw mut po).cast(),
            (&raw mut pl).cast(),
            (&raw mut p_bsz).cast(),
            (&raw mut p_hq).cast(),
            (&raw mut p_hkv).cast(),
            (&raw mut p_ql).cast(),
            (&raw mut p_kvl).cast(),
            (&raw mut p_hd).cast(),
            (&raw mut p_sc).cast(),
            (&raw mut p_cs).cast(),
            (&raw mut p_win).cast(),
            (&raw mut p_sb).cast(),
            (&raw mut p_sh).cast(),
        ];
        self.launch_vision(
            "strata_rt_flash_attn_bias_fwd",
            (qlen.div_ceil(4), hq, bsz),
            (128, 1, 1),
            &mut params,
        )
    }

    /// 2D Box-Biased & Rectangular Cross-Attention FlashAttention-2 Backward (`dQ`, `dK`, `dV`, optional `dBias`).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_bias_bwd_async(
        &self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        bias_ptr: u64,
        out: &DeviceBuffer,
        dout: &DeviceBuffer,
        lse: &DeviceBuffer,
        dq: &DeviceBuffer,
        dk: &DeviceBuffer,
        dv: &DeviceBuffer,
        dbias_ptr: u64,
        bsz: u32,
        hq: u32,
        hkv: u32,
        qlen: u32,
        kvlen: u32,
        hdim: u32,
        scale: f32,
        causal: bool,
        window: u32,
        bias_stride_b: u64,
        bias_stride_h: u64,
        dbias_atomic: bool,
    ) -> Result<(), RuntimeError> {
        if hdim == 0 || hdim > 128 {
            return Err(RuntimeError::InvalidArgument(format!(
                "flash_attn_bias_bwd requires 1 <= hdim <= 128, got {hdim}"
            )));
        }
        if hkv == 0 || !hq.is_multiple_of(hkv) {
            return Err(RuntimeError::InvalidArgument(format!(
                "flash_attn_bias_bwd requires heads_q ({hq}) divisible by heads_kv ({hkv})"
            )));
        }
        if bsz == 0 || hq == 0 || qlen == 0 || kvlen == 0 {
            return Ok(());
        }
        {
            let (mut pq, mut pk, mut pv, mut pb, mut po, mut pdo, mut pl, mut pdq, mut pdb) = (
                q.as_device_ptr(),
                k.as_device_ptr(),
                v.as_device_ptr(),
                bias_ptr,
                out.as_device_ptr(),
                dout.as_device_ptr(),
                lse.as_device_ptr(),
                dq.as_device_ptr(),
                dbias_ptr,
            );
            let (mut p_bsz, mut p_hq, mut p_hkv, mut p_ql, mut p_kvl, mut p_hd) =
                (bsz, hq, hkv, qlen, kvlen, hdim);
            let mut p_sc = scale;
            let mut p_cs = u32::from(causal);
            let mut p_win = window;
            let (mut p_sb, mut p_sh) = (bias_stride_b, bias_stride_h);
            let mut p_at = u32::from(dbias_atomic);
            let mut params: [*mut c_void; 21] = [
                (&raw mut pq).cast(),
                (&raw mut pk).cast(),
                (&raw mut pv).cast(),
                (&raw mut pb).cast(),
                (&raw mut po).cast(),
                (&raw mut pdo).cast(),
                (&raw mut pl).cast(),
                (&raw mut pdq).cast(),
                (&raw mut pdb).cast(),
                (&raw mut p_bsz).cast(),
                (&raw mut p_hq).cast(),
                (&raw mut p_hkv).cast(),
                (&raw mut p_ql).cast(),
                (&raw mut p_kvl).cast(),
                (&raw mut p_hd).cast(),
                (&raw mut p_sc).cast(),
                (&raw mut p_cs).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_sb).cast(),
                (&raw mut p_sh).cast(),
                (&raw mut p_at).cast(),
            ];
            self.launch_vision(
                "strata_rt_flash_attn_bias_bwd_dq_dbias",
                (qlen.div_ceil(4), hq, bsz),
                (128, 1, 1),
                &mut params,
            )?;
        }
        {
            let (mut pq, mut pk, mut pv, mut pb, mut po, mut pdo, mut pl, mut pdk, mut pdv) = (
                q.as_device_ptr(),
                k.as_device_ptr(),
                v.as_device_ptr(),
                bias_ptr,
                out.as_device_ptr(),
                dout.as_device_ptr(),
                lse.as_device_ptr(),
                dk.as_device_ptr(),
                dv.as_device_ptr(),
            );
            let (mut p_bsz, mut p_hq, mut p_hkv, mut p_ql, mut p_kvl, mut p_hd) =
                (bsz, hq, hkv, qlen, kvlen, hdim);
            let mut p_sc = scale;
            let mut p_cs = u32::from(causal);
            let mut p_win = window;
            let (mut p_sb, mut p_sh) = (bias_stride_b, bias_stride_h);
            let mut params: [*mut c_void; 20] = [
                (&raw mut pq).cast(),
                (&raw mut pk).cast(),
                (&raw mut pv).cast(),
                (&raw mut pb).cast(),
                (&raw mut po).cast(),
                (&raw mut pdo).cast(),
                (&raw mut pl).cast(),
                (&raw mut pdk).cast(),
                (&raw mut pdv).cast(),
                (&raw mut p_bsz).cast(),
                (&raw mut p_hq).cast(),
                (&raw mut p_hkv).cast(),
                (&raw mut p_ql).cast(),
                (&raw mut p_kvl).cast(),
                (&raw mut p_hd).cast(),
                (&raw mut p_sc).cast(),
                (&raw mut p_cs).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_sb).cast(),
                (&raw mut p_sh).cast(),
            ];
            self.launch_vision(
                "strata_rt_flash_attn_bias_bwd_dkv",
                (kvlen.div_ceil(4), hkv, bsz),
                (128, 1, 1),
                &mut params,
            )
        }
    }

    /// Standalone Fused ConvNeXt `7x7` Depthwise Conv2d Forward + Optional Bias (NHWC).
    #[allow(clippy::too_many_arguments)]
    pub fn convnext_dwconv7_fwd_async(
        &self,
        x: &DeviceBuffer,
        w: &DeviceBuffer,
        b_ptr: u64,
        y_out: &DeviceBuffer,
        n: u32,
        h: u32,
        w_dim: u32,
        c: u32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if n == 0 || h == 0 || w_dim == 0 || c == 0 {
            return Ok(());
        }
        let c_tiles = c.div_ceil(32);
        let (mut p0, mut p1, mut p2, mut p3) = (
            x.as_device_ptr(),
            w.as_device_ptr(),
            b_ptr,
            y_out.as_device_ptr(),
        );
        let (mut pn, mut ph, mut pw, mut pc, mut pct, mut pih) =
            (n, h, w_dim, c, c_tiles, u32::from(is_half));
        let mut params: [*mut c_void; 10] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut pn).cast(),
            (&raw mut ph).cast(),
            (&raw mut pw).cast(),
            (&raw mut pc).cast(),
            (&raw mut pct).cast(),
            (&raw mut pih).cast(),
        ];
        self.launch_vision(
            "strata_rt_convnext_dwconv7_fwd",
            (w_dim.div_ceil(8), h.div_ceil(4), n * c_tiles),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Standalone Fused ConvNeXt `7x7` Depthwise Conv2d Backward (`dX`, `dW`, optional `dbias`, NHWC).
    #[allow(clippy::too_many_arguments)]
    pub fn convnext_dwconv7_bwd_async(
        &self,
        x: &DeviceBuffer,
        w: &DeviceBuffer,
        dy_f32: &DeviceBuffer,
        dx_out: &DeviceBuffer,
        dw_out: &DeviceBuffer,
        db_out_ptr: u64,
        n: u32,
        h: u32,
        w_dim: u32,
        c: u32,
        is_half: bool,
    ) -> Result<(), RuntimeError> {
        if n == 0 || h == 0 || w_dim == 0 || c == 0 {
            return Ok(());
        }
        self.fill_f32(dw_out, 0.0, c * 49)?;
        if db_out_ptr != 0 {
            let db_buf = unsafe { self.session.borrow_device_ptr(db_out_ptr, (c as usize) * 4) };
            self.fill_f32(&db_buf, 0.0, c)?;
        }
        {
            let c_tiles = c.div_ceil(32);
            let (mut p0, mut p1, mut p2) = (
                dy_f32.as_device_ptr(),
                w.as_device_ptr(),
                dx_out.as_device_ptr(),
            );
            let (mut pn, mut ph, mut pw, mut pc, mut pct, mut pih) =
                (n, h, w_dim, c, c_tiles, u32::from(is_half));
            let mut params: [*mut c_void; 9] = [
                (&raw mut p0).cast(),
                (&raw mut p1).cast(),
                (&raw mut p2).cast(),
                (&raw mut pn).cast(),
                (&raw mut ph).cast(),
                (&raw mut pw).cast(),
                (&raw mut pc).cast(),
                (&raw mut pct).cast(),
                (&raw mut pih).cast(),
            ];
            self.launch_vision(
                "strata_rt_convnext_dwconv7_bwd_dx",
                (w_dim.div_ceil(8), h.div_ceil(4), n * c_tiles),
                (256, 1, 1),
                &mut params,
            )?;
        }
        {
            let (mut p0, mut p1, mut p2, mut p3) = (
                x.as_device_ptr(),
                dy_f32.as_device_ptr(),
                dw_out.as_device_ptr(),
                db_out_ptr,
            );
            let (mut pn, mut ph, mut pw, mut pc, mut pih) = (n, h, w_dim, c, u32::from(is_half));
            let mut params: [*mut c_void; 9] = [
                (&raw mut p0).cast(),
                (&raw mut p1).cast(),
                (&raw mut p2).cast(),
                (&raw mut p3).cast(),
                (&raw mut pn).cast(),
                (&raw mut ph).cast(),
                (&raw mut pw).cast(),
                (&raw mut pc).cast(),
                (&raw mut pih).cast(),
            ];
            let c_tiles = c.div_ceil(32);
            let base_ctas = c_tiles.saturating_mul(n).max(1);
            let h_grid = (160_u32.div_ceil(base_ctas)).clamp(1, h);
            self.launch_vision(
                "strata_rt_convnext_dwconv7_bwd_dw",
                (c_tiles, h_grid, n),
                (256, 1, 1),
                &mut params,
            )
        }
    }

    /// Cross-Arch NVFP4 (`E2M1` + `UE4M3`, `block=16`) STE Quantize + Pack + Dequantize.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_quant_dequant_f32_async(
        &self,
        x_in: &DeviceBuffer,
        out_deq: &DeviceBuffer,
        packed_u8: &DeviceBuffer,
        scales_u8: &DeviceBuffer,
        global_scale: f32,
        num_blocks: u32,
    ) -> Result<(), RuntimeError> {
        if num_blocks == 0 {
            return Ok(());
        }
        let (mut p0, mut p1, mut p2, mut p3) = (
            x_in.as_device_ptr(),
            out_deq.as_device_ptr(),
            packed_u8.as_device_ptr(),
            scales_u8.as_device_ptr(),
        );
        let mut p_gs = global_scale;
        let mut p_nb = num_blocks;
        let mut params: [*mut c_void; 6] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p_gs).cast(),
            (&raw mut p_nb).cast(),
        ];
        self.launch_vision(
            "strata_rt_nvfp4_quant_dequant_f32",
            (num_blocks.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    // -------------------------------------------------------------------------
    // Milestone 97 — Continuous Latent Thought & Adaptive Recurrent Depth
    // -------------------------------------------------------------------------

    /// M97 Fused Continuous Latent-Thought Tick Forward (`h_new`, `p_halt`, `delta_k`, `aux_norms`).
    #[allow(clippy::too_many_arguments)]
    pub fn latent_thought_tick_fwd_async(
        &self,
        h_prev: &DeviceBuffer,
        h_0: &DeviceBuffer,
        h_delta: &DeviceBuffer,
        scale: &DeviceBuffer,
        shift: &DeviceBuffer,
        w_halt: &DeviceBuffer,
        active_mask_ptr: u64,
        h_new: &DeviceBuffer,
        p_halt: &DeviceBuffer,
        delta_k: &DeviceBuffer,
        aux_norms: &DeviceBuffer,
        n_tok: u32,
        hdim: u32,
        b_halt: f32,
        alpha_anchor: f32,
        gamma_conv: f32,
        eps: f32,
    ) -> Result<(), RuntimeError> {
        if n_tok == 0 || hdim == 0 {
            return Ok(());
        }
        let mut p0 = h_prev.as_device_ptr();
        let mut p1 = h_0.as_device_ptr();
        let mut p2 = h_delta.as_device_ptr();
        let mut p3 = scale.as_device_ptr();
        let mut p4 = shift.as_device_ptr();
        let mut p5 = w_halt.as_device_ptr();
        let mut p6 = active_mask_ptr;
        let mut p7 = h_new.as_device_ptr();
        let mut p8 = p_halt.as_device_ptr();
        let mut p9 = delta_k.as_device_ptr();
        let mut p10 = aux_norms.as_device_ptr();
        let (mut pn, mut pd) = (n_tok, hdim);
        let (mut pb, mut pa, mut pg, mut pe) = (b_halt, alpha_anchor, gamma_conv, eps);
        let mut params: [*mut c_void; 17] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut p5).cast(),
            (&raw mut p6).cast(),
            (&raw mut p7).cast(),
            (&raw mut p8).cast(),
            (&raw mut p9).cast(),
            (&raw mut p10).cast(),
            (&raw mut pn).cast(),
            (&raw mut pd).cast(),
            (&raw mut pb).cast(),
            (&raw mut pa).cast(),
            (&raw mut pg).cast(),
            (&raw mut pe).cast(),
        ];
        self.launch_vision(
            "strata_rt_latent_thought_tick_fwd",
            (n_tok, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M97 Exact Analytical Backward for Continuous Latent-Thought Tick.
    #[allow(clippy::too_many_arguments)]
    pub fn latent_thought_tick_bwd_async(
        &self,
        h_prev: &DeviceBuffer,
        h_delta: &DeviceBuffer,
        h_new: &DeviceBuffer,
        scale: &DeviceBuffer,
        w_halt: &DeviceBuffer,
        p_halt: &DeviceBuffer,
        aux_norms: &DeviceBuffer,
        dh_new: &DeviceBuffer,
        dp_halt: &DeviceBuffer,
        ddelta_k: &DeviceBuffer,
        dh_prev: &DeviceBuffer,
        dh_0: &DeviceBuffer,
        dh_delta: &DeviceBuffer,
        dscale: &DeviceBuffer,
        dshift: &DeviceBuffer,
        dw_halt: &DeviceBuffer,
        db_halt: &DeviceBuffer,
        n_tok: u32,
        hdim: u32,
        alpha_anchor: f32,
        gamma_conv: f32,
    ) -> Result<(), RuntimeError> {
        self.fill_f32(dscale, 0.0, hdim)?;
        self.fill_f32(dshift, 0.0, hdim)?;
        self.fill_f32(dw_halt, 0.0, hdim)?;
        self.fill_f32(db_halt, 0.0, 1)?;
        if n_tok == 0 || hdim == 0 {
            return Ok(());
        }
        let mut p0 = h_prev.as_device_ptr();
        let mut p1 = h_delta.as_device_ptr();
        let mut p2 = h_new.as_device_ptr();
        let mut p3 = scale.as_device_ptr();
        let mut p4 = w_halt.as_device_ptr();
        let mut p5 = p_halt.as_device_ptr();
        let mut p6 = aux_norms.as_device_ptr();
        let mut p7 = dh_new.as_device_ptr();
        let mut p8 = dp_halt.as_device_ptr();
        let mut p9 = ddelta_k.as_device_ptr();
        let mut p10 = dh_prev.as_device_ptr();
        let mut p11 = dh_0.as_device_ptr();
        let mut p12 = dh_delta.as_device_ptr();
        let mut p13 = dscale.as_device_ptr();
        let mut p14 = dshift.as_device_ptr();
        let mut p15 = dw_halt.as_device_ptr();
        let mut p16 = db_halt.as_device_ptr();
        let (mut pn, mut pd) = (n_tok, hdim);
        let (mut pa, mut pg) = (alpha_anchor, gamma_conv);
        let mut params: [*mut c_void; 21] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut p5).cast(),
            (&raw mut p6).cast(),
            (&raw mut p7).cast(),
            (&raw mut p8).cast(),
            (&raw mut p9).cast(),
            (&raw mut p10).cast(),
            (&raw mut p11).cast(),
            (&raw mut p12).cast(),
            (&raw mut p13).cast(),
            (&raw mut p14).cast(),
            (&raw mut p15).cast(),
            (&raw mut p16).cast(),
            (&raw mut pn).cast(),
            (&raw mut pd).cast(),
            (&raw mut pa).cast(),
            (&raw mut pg).cast(),
        ];
        self.launch_vision(
            "strata_rt_latent_thought_tick_bwd",
            (n_tok, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M97 Exact Stick-Breaking Expected-Depth Mixture + KL Ponder Prior Forward (`K <= 16`).
    #[allow(clippy::too_many_arguments)]
    pub fn latent_thought_mix_fwd_async(
        &self,
        h_stack: &DeviceBuffer,
        p_halt: &DeviceBuffer,
        q_prior: &DeviceBuffer,
        h_out: &DeviceBuffer,
        w_out: &DeviceBuffer,
        e_ticks: &DeviceBuffer,
        kl_out: &DeviceBuffer,
        k_max: u32,
        n_tok: u32,
        hdim: u32,
    ) -> Result<(), RuntimeError> {
        if k_max == 0 || k_max > 16 {
            return Err(RuntimeError::InvalidArgument(format!(
                "latent_thought_mix_fwd requires 1 <= k_max <= 16, got {k_max}"
            )));
        }
        if n_tok == 0 || hdim == 0 {
            return Ok(());
        }
        let mut p0 = h_stack.as_device_ptr();
        let mut p1 = p_halt.as_device_ptr();
        let mut p2 = q_prior.as_device_ptr();
        let mut p3 = h_out.as_device_ptr();
        let mut p4 = w_out.as_device_ptr();
        let mut p5 = e_ticks.as_device_ptr();
        let mut p6 = kl_out.as_device_ptr();
        let (mut pk, mut pn, mut pd) = (k_max, n_tok, hdim);
        let mut params: [*mut c_void; 10] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut p5).cast(),
            (&raw mut p6).cast(),
            (&raw mut pk).cast(),
            (&raw mut pn).cast(),
            (&raw mut pd).cast(),
        ];
        self.launch_vision(
            "strata_rt_latent_thought_mix_fwd",
            (n_tok, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M97 Exact Reverse-Scan Analytical Backward for Stick-Breaking Mixture + KL Prior.
    #[allow(clippy::too_many_arguments)]
    pub fn latent_thought_mix_bwd_async(
        &self,
        h_stack: &DeviceBuffer,
        p_halt: &DeviceBuffer,
        w_out: &DeviceBuffer,
        q_prior: &DeviceBuffer,
        dh_out: &DeviceBuffer,
        dw_ext_ptr: u64,
        de_ticks: &DeviceBuffer,
        dkl: &DeviceBuffer,
        dh_stack: &DeviceBuffer,
        dp_halt: &DeviceBuffer,
        k_max: u32,
        n_tok: u32,
        hdim: u32,
    ) -> Result<(), RuntimeError> {
        if k_max == 0 || k_max > 16 {
            return Err(RuntimeError::InvalidArgument(format!(
                "latent_thought_mix_bwd requires 1 <= k_max <= 16, got {k_max}"
            )));
        }
        if n_tok == 0 || hdim == 0 {
            return Ok(());
        }
        let mut p0 = h_stack.as_device_ptr();
        let mut p1 = p_halt.as_device_ptr();
        let mut p2 = w_out.as_device_ptr();
        let mut p3 = q_prior.as_device_ptr();
        let mut p4 = dh_out.as_device_ptr();
        let mut p5 = dw_ext_ptr;
        let mut p6 = de_ticks.as_device_ptr();
        let mut p7 = dkl.as_device_ptr();
        let mut p8 = dh_stack.as_device_ptr();
        let mut p9 = dp_halt.as_device_ptr();
        let (mut pk, mut pn, mut pd) = (k_max, n_tok, hdim);
        let mut params: [*mut c_void; 13] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut p5).cast(),
            (&raw mut p6).cast(),
            (&raw mut p7).cast(),
            (&raw mut p8).cast(),
            (&raw mut p9).cast(),
            (&raw mut pk).cast(),
            (&raw mut pn).cast(),
            (&raw mut pd).cast(),
        ];
        self.launch_vision(
            "strata_rt_latent_thought_mix_bwd",
            (n_tok, 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }
}
