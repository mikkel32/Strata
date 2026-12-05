//! Milestone 33+ — Zero-Copy C-ABI CUDA Bridge for Strata 7.0 Vision & DINOv3 Kernels.

#![deny(unsafe_op_in_unsafe_fn)]

use crate::{raw_stream, with_state};

/// M33 Single-Kernel Zero-HBM Multi-Crop Aug + Tensor Core Patchify + iBOT Mask Forward.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_vision_multicrop_patchify_fwd(
    imgs_u8: u64,
    crop_meta_i32: u64,
    crop_aug_f32: u64,
    tile_map_i32: u64,
    w_half: u64,
    bias_f32: u64,
    cls_f32: u64,
    reg_f32: u64,
    mask_tok_f32: u64,
    mask_u8: u64,
    out_f32: u64,
    coords_f32: u64,
    n_tiles: u32,
    h_in: u32,
    w_in: u32,
    patch_size: u32,
    d_model: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(imgs_u8, 1) };
        let b1 = unsafe { s.borrow_device_ptr(crop_meta_i32, 1) };
        let b2 = unsafe { s.borrow_device_ptr(crop_aug_f32, 1) };
        let b3 = unsafe { s.borrow_device_ptr(tile_map_i32, 1) };
        let b4 = unsafe { s.borrow_device_ptr(w_half, 1) };
        let b5 = unsafe { s.borrow_device_ptr(bias_f32, 1) };
        let b6 = unsafe { s.borrow_device_ptr(cls_f32, 1) };
        let b7 = unsafe { s.borrow_device_ptr(reg_f32, 1) };
        let b8 = unsafe { s.borrow_device_ptr(mask_tok_f32, 1) };
        let b9 = unsafe { s.borrow_device_ptr(mask_u8, 1) };
        let b10 = unsafe { s.borrow_device_ptr(out_f32, 1) };
        let b11 = unsafe { s.borrow_device_ptr(coords_f32, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.vision_multicrop_patchify_fwd_async(
            &b0, &b1, &b2, &b3, &b4, &b5, &b6, &b7, &b8, &b9, &b10, &b11, n_tiles, h_in, w_in,
            patch_size, d_model,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33 Exact Zero-RGB-HBM Multi-Crop Patchify Backward (token grads + 1-sample-per-pixel `x_half`).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_vision_multicrop_patchify_bwd(
    imgs_u8: u64,
    crop_meta_i32: u64,
    crop_aug_f32: u64,
    tile_map_i32: u64,
    dtok_f32: u64,
    mask_u8: u64,
    x_half: u64,
    dbias_f32: u64,
    dcls_f32: u64,
    dreg_f32: u64,
    dmask_f32: u64,
    n_crops: u32,
    n_tiles: u32,
    num_regs: u32,
    h_in: u32,
    w_in: u32,
    patch_size: u32,
    d_model: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(imgs_u8, 1) };
        let b1 = unsafe { s.borrow_device_ptr(crop_meta_i32, 1) };
        let b2 = unsafe { s.borrow_device_ptr(crop_aug_f32, 1) };
        let b3 = unsafe { s.borrow_device_ptr(tile_map_i32, 1) };
        let b4 = unsafe { s.borrow_device_ptr(dtok_f32, 1) };
        let b5 = unsafe { s.borrow_device_ptr(mask_u8, 1) };
        let b6 = unsafe { s.borrow_device_ptr(x_half, 1) };
        let b7 = unsafe { s.borrow_device_ptr(dbias_f32, 1) };
        let b8 = unsafe { s.borrow_device_ptr(dcls_f32, 1) };
        let b9 = unsafe { s.borrow_device_ptr(dreg_f32, 1) };
        let b10 = unsafe { s.borrow_device_ptr(dmask_f32, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.vision_multicrop_patchify_bwd_async(
            &b0, &b1, &b2, &b3, &b4, &b5, &b6, &b7, &b8, &b9, &b10, n_crops, n_tiles, num_regs,
            h_in, w_in, patch_size, d_model,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33 Packed Varlen Block-Diagonal Bidirectional TC FlashAttn-2 + Fused 2D Axial RoPE Forward.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_varlen_vit_attn_fwd(
    q_half: u64,
    k_half: u64,
    v_half: u64,
    o_half: u64,
    lse_f32: u64,
    cu_seqlens_u32: u64,
    tile_map_u32: u64,
    coords_f32: u64,
    inv_freq_f32: u64,
    n_tiles: u32,
    heads: u32,
    scale: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bq = unsafe { s.borrow_device_ptr(q_half, 1) };
        let bk = unsafe { s.borrow_device_ptr(k_half, 1) };
        let bv = unsafe { s.borrow_device_ptr(v_half, 1) };
        let bo = unsafe { s.borrow_device_ptr(o_half, 1) };
        let blse = unsafe { s.borrow_device_ptr(lse_f32, 1) };
        let bcu = unsafe { s.borrow_device_ptr(cu_seqlens_u32, 1) };
        let btm = unsafe { s.borrow_device_ptr(tile_map_u32, 1) };
        let bco = unsafe { s.borrow_device_ptr(coords_f32, 1) };
        let bif = unsafe { s.borrow_device_ptr(inv_freq_f32, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.varlen_vit_attn_tc_fwd_d64_async(
            &bq, &bk, &bv, &bo, &blse, &bcu, &btm, &bco, &bif, n_tiles, heads, scale,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33 Packed Varlen Bidirectional 5-MMA TC FlashAttn-2 Backward + Fused Inverse 2D Axial RoPE.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_varlen_vit_attn_bwd(
    q_half: u64,
    k_half: u64,
    v_half: u64,
    o_half: u64,
    do_half: u64,
    lse_f32: u64,
    drow_f32: u64,
    dq_f32: u64,
    dk_half: u64,
    dv_half: u64,
    cu_seqlens_u32: u64,
    tile_map_u32: u64,
    coords_f32: u64,
    inv_freq_f32: u64,
    total_tokens: u32,
    n_tiles: u32,
    heads: u32,
    scale: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bq = unsafe { s.borrow_device_ptr(q_half, 1) };
        let bk = unsafe { s.borrow_device_ptr(k_half, 1) };
        let bv = unsafe { s.borrow_device_ptr(v_half, 1) };
        let bo = unsafe { s.borrow_device_ptr(o_half, 1) };
        let bdo = unsafe { s.borrow_device_ptr(do_half, 1) };
        let blse = unsafe { s.borrow_device_ptr(lse_f32, 1) };
        let bdr = unsafe { s.borrow_device_ptr(drow_f32, 1) };
        let bdq = unsafe { s.borrow_device_ptr(dq_f32, 1) };
        let bdk = unsafe { s.borrow_device_ptr(dk_half, 1) };
        let bdv = unsafe { s.borrow_device_ptr(dv_half, 1) };
        let bcu = unsafe { s.borrow_device_ptr(cu_seqlens_u32, 1) };
        let btm = unsafe { s.borrow_device_ptr(tile_map_u32, 1) };
        let bco = unsafe { s.borrow_device_ptr(coords_f32, 1) };
        let bif = unsafe { s.borrow_device_ptr(inv_freq_f32, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.varlen_vit_attn_tc_bwd_d64_async(
            &bq,
            &bk,
            &bv,
            &bo,
            &bdo,
            &blse,
            &bdr,
            &bdq,
            &bdk,
            &bdv,
            &bcu,
            &btm,
            &bco,
            &bif,
            total_tokens,
            n_tiles,
            heads,
            scale,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33 Fused Warp-Shuffle ViT LayerNorm Forward.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_vit_layernorm_fwd(
    x: u64,
    gamma: u64,
    beta: u64,
    y: u64,
    mean: u64,
    rstd: u64,
    n: u32,
    d: u32,
    eps: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bg = unsafe { s.borrow_device_ptr(gamma, 1) };
        let bb = unsafe { s.borrow_device_ptr(beta, 1) };
        let by = unsafe { s.borrow_device_ptr(y, 1) };
        let bm = unsafe { s.borrow_device_ptr(mean, 1) };
        let br = unsafe { s.borrow_device_ptr(rstd, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .vit_layernorm_fwd_async(&bx, &bg, &bb, &by, &bm, &br, n, d, eps);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33 Fused Warp-Shuffle ViT LayerNorm Backward.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_vit_layernorm_bwd(
    dy: u64,
    x: u64,
    gamma: u64,
    mean: u64,
    rstd: u64,
    dx: u64,
    dgamma: u64,
    dbeta: u64,
    n: u32,
    d: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdy = unsafe { s.borrow_device_ptr(dy, 1) };
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bg = unsafe { s.borrow_device_ptr(gamma, 1) };
        let bm = unsafe { s.borrow_device_ptr(mean, 1) };
        let br = unsafe { s.borrow_device_ptr(rstd, 1) };
        let bdx = unsafe { s.borrow_device_ptr(dx, 1) };
        let bdg = unsafe { s.borrow_device_ptr(dgamma, 1) };
        let bdb = unsafe { s.borrow_device_ptr(dbeta, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .vit_layernorm_bwd_async(&bdy, &bx, &bg, &bm, &br, &bdx, &bdg, &bdb, n, d);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33 Single-Pass Fused Bias + LayerScale + Philox DropPath + Residual Forward.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_vit_layerscale_droppath_res_fwd(
    x: u64,
    residual: u64,
    bias: u64,
    gamma: u64,
    tok_to_sample: u64,
    out: u64,
    n_tokens: u32,
    d: u32,
    drop_prob: f32,
    seed_lo: u32,
    seed_hi: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let br = unsafe { s.borrow_device_ptr(residual, 1) };
        let bg = unsafe { s.borrow_device_ptr(gamma, 1) };
        let bo = unsafe { s.borrow_device_ptr(out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.vit_layerscale_droppath_res_fwd_async(
            &bx,
            &br,
            bias,
            &bg,
            tok_to_sample,
            &bo,
            n_tokens,
            d,
            drop_prob,
            seed_lo,
            seed_hi,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33 Single-Pass Fused Bias + LayerScale + Philox DropPath + Residual Backward.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_vit_layerscale_droppath_res_bwd(
    dout: u64,
    x: u64,
    bias: u64,
    gamma: u64,
    tok_to_sample: u64,
    dx: u64,
    dgamma: u64,
    dbias: u64,
    n_tokens: u32,
    d: u32,
    drop_prob: f32,
    seed_lo: u32,
    seed_hi: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdo = unsafe { s.borrow_device_ptr(dout, 1) };
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bg = unsafe { s.borrow_device_ptr(gamma, 1) };
        let bdx = unsafe { s.borrow_device_ptr(dx, 1) };
        let bdg = unsafe { s.borrow_device_ptr(dgamma, 1) };
        let bdb = if dbias != 0 {
            Some(unsafe { s.borrow_device_ptr(dbias, 1) })
        } else {
            None
        };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.vit_layerscale_droppath_res_bwd_async(
            &bdo,
            &bx,
            bias,
            &bg,
            tok_to_sample,
            &bdx,
            &bdg,
            bdb.as_ref(),
            n_tokens,
            d,
            drop_prob,
            seed_lo,
            seed_hi,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33 Fused Bias + GELU Forward.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_vit_gelu_bias_fwd(
    x: u64,
    bias: u64,
    out: u64,
    n: u32,
    d: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bo = unsafe { s.borrow_device_ptr(out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.vit_gelu_bias_fwd_async(&bx, bias, &bo, n, d);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33 Fused Bias + GELU Backward.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_vit_gelu_bias_bwd(
    dy: u64,
    x: u64,
    bias: u64,
    dx: u64,
    dbias: u64,
    n: u32,
    d: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdy = unsafe { s.borrow_device_ptr(dy, 1) };
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bdx = unsafe { s.borrow_device_ptr(dx, 1) };
        let bdb = if dbias != 0 {
            Some(unsafe { s.borrow_device_ptr(dbias, 1) })
        } else {
            None
        };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .vit_gelu_bias_bwd_async(&bdy, &bx, bias, &bdx, bdb.as_ref(), n, d);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}
