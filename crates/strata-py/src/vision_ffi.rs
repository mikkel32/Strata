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

/// M33/M36 Fused Warp-Shuffle ViT LayerNorm Forward (native `f32`/`half`).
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
    is_half: u32,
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
        let res = st.kernels.vit_layernorm_fwd_async(
            &bx,
            &bg,
            &bb,
            &by,
            &bm,
            &br,
            n,
            d,
            eps,
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33/M36 Fused Warp-Shuffle ViT LayerNorm Backward (native `f32`/`half`).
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
    is_half: u32,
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
        let res = st.kernels.vit_layernorm_bwd_async(
            &bdy,
            &bx,
            &bg,
            &bm,
            &br,
            &bdx,
            &bdg,
            &bdb,
            n,
            d,
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33/M36 2D Grid-Stride Fused Bias + LayerScale + Philox DropPath + Residual Forward.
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
    is_half: u32,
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
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33/M36 2D Grid-Stride Fused Bias + LayerScale + Philox DropPath + Residual Backward.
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
    is_half: u32,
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
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33/M36 2D Grid-Stride Fused Bias + GELU Forward (native `f32`/`half`).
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
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bo = unsafe { s.borrow_device_ptr(out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .vit_gelu_bias_fwd_async(&bx, bias, &bo, n, d, is_half != 0);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M33/M36 2D Grid-Stride Fused Bias + GELU Backward (native `f32`/`half`).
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
    is_half: u32,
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
        let res = st.kernels.vit_gelu_bias_bwd_async(
            &bdy,
            &bx,
            bias,
            &bdx,
            bdb.as_ref(),
            n,
            d,
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

// =============================================================================
// Milestone 34 — Fused DINOv3 SSL Loss Engine C-ABI Exports
// =============================================================================

/// M34 Fused Row-Wise L2 Normalization.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_l2_norm_rows(
    x_f32: u64,
    x_hat_f32: u64,
    x_hat_half: u64,
    inv_norm: u64,
    n: u32,
    d: u32,
    eps: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x_f32, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .l2_norm_rows_async(&bx, x_hat_f32, x_hat_half, inv_norm, n, d, eps);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M34 Exact Row-Wise L2-Normalization Jacobian Backward.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_l2_norm_bwd_rows(
    dx_hat: u64,
    x_or_hat: u64,
    inv_norm: u64,
    dx_out: u64,
    n: u32,
    d: u32,
    scale: f32,
    x_is_raw: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(dx_hat, 1) };
        let b1 = unsafe { s.borrow_device_ptr(x_or_hat, 1) };
        let b2 = unsafe { s.borrow_device_ptr(inv_norm, 1) };
        let b3 = unsafe { s.borrow_device_ptr(dx_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .l2_norm_bwd_rows_async(&b0, &b1, &b2, &b3, n, d, scale, x_is_raw != 0);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M34 Fused 1-Pass Sinkhorn-Knopp Column Update + Row Sum Accumulation.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_sinkhorn_col_and_row_accum(
    zt_chunk: u64,
    u_t: u64,
    v_k: u64,
    row_sum: u64,
    n_t: u32,
    c_len: u32,
    k_off: u32,
    k_total: u32,
    inv_tau_t: f32,
    shift: f32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(zt_chunk, 1) };
        let b1 = unsafe { s.borrow_device_ptr(u_t, 1) };
        let b2 = unsafe { s.borrow_device_ptr(v_k, 1) };
        let b3 = unsafe { s.borrow_device_ptr(row_sum, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.sinkhorn_col_and_row_accum_async(
            &b0,
            &b1,
            &b2,
            &b3,
            n_t,
            c_len,
            k_off,
            k_total,
            inv_tau_t,
            shift,
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M34 Finalize Sinkhorn Row Scaling.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_sinkhorn_row_norm(
    row_sum: u64,
    u_t: u64,
    n_t: u32,
    scale: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(row_sum, 1) };
        let b1 = unsafe { s.borrow_device_ptr(u_t, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.sinkhorn_row_norm_async(&b0, &b1, n_t, scale);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M34 Chunked Student Online-LSE + Cross-Entropy Dot Accumulation.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dinov3_proto_fwd_chunk(
    zs_chunk: u64,
    zt_chunk: u64,
    u_t: u64,
    v_k: u64,
    pair_off: u64,
    pair_t: u64,
    pair_w: u64,
    m_s: u64,
    l_s: u64,
    dot_sum: u64,
    n_s: u32,
    c_len: u32,
    k_off: u32,
    inv_tau_s: f32,
    inv_tau_t: f32,
    shift: f32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(zs_chunk, 1) };
        let b1 = unsafe { s.borrow_device_ptr(zt_chunk, 1) };
        let b2 = unsafe { s.borrow_device_ptr(u_t, 1) };
        let b3 = unsafe { s.borrow_device_ptr(v_k, 1) };
        let b4 = unsafe { s.borrow_device_ptr(pair_off, 1) };
        let b5 = unsafe { s.borrow_device_ptr(pair_t, 1) };
        let b6 = unsafe { s.borrow_device_ptr(pair_w, 1) };
        let b7 = unsafe { s.borrow_device_ptr(m_s, 1) };
        let b8 = unsafe { s.borrow_device_ptr(l_s, 1) };
        let b9 = unsafe { s.borrow_device_ptr(dot_sum, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.dinov3_proto_fwd_chunk_async(
            &b0,
            &b1,
            &b2,
            &b3,
            &b4,
            &b5,
            &b6,
            &b7,
            &b8,
            &b9,
            n_s,
            c_len,
            k_off,
            inv_tau_s,
            inv_tau_t,
            shift,
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M34 Finalize Chunked DINOv3 Prototype Loss & `lse_s`.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dinov3_proto_finalize_loss(
    m_s: u64,
    l_s: u64,
    row_w: u64,
    dot_sum: u64,
    lse_s: u64,
    loss_out: u64,
    n_s: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(m_s, 1) };
        let b1 = unsafe { s.borrow_device_ptr(l_s, 1) };
        let b2 = unsafe { s.borrow_device_ptr(row_w, 1) };
        let b3 = unsafe { s.borrow_device_ptr(dot_sum, 1) };
        let b4 = unsafe { s.borrow_device_ptr(lse_s, 1) };
        let b5 = unsafe { s.borrow_device_ptr(loss_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .dinov3_proto_finalize_loss_async(&b0, &b1, &b2, &b3, &b4, &b5, n_s);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M34 Chunked In-Place Student Prototype Logit Gradient Transform.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dinov3_proto_bwd_chunk(
    zs_chunk: u64,
    zt_chunk: u64,
    u_t: u64,
    v_k: u64,
    pair_off: u64,
    pair_t: u64,
    pair_w: u64,
    row_w: u64,
    lse_s: u64,
    n_s: u32,
    c_len: u32,
    k_off: u32,
    inv_tau_s: f32,
    inv_tau_t: f32,
    shift: f32,
    grad_loss_ptr: u64,
    boost: f32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(zs_chunk, 1) };
        let b1 = unsafe { s.borrow_device_ptr(zt_chunk, 1) };
        let b2 = unsafe { s.borrow_device_ptr(u_t, 1) };
        let b3 = unsafe { s.borrow_device_ptr(v_k, 1) };
        let b4 = unsafe { s.borrow_device_ptr(pair_off, 1) };
        let b5 = unsafe { s.borrow_device_ptr(pair_t, 1) };
        let b6 = unsafe { s.borrow_device_ptr(pair_w, 1) };
        let b7 = unsafe { s.borrow_device_ptr(row_w, 1) };
        let b8 = unsafe { s.borrow_device_ptr(lse_s, 1) };
        let bgl = unsafe { s.borrow_device_ptr(grad_loss_ptr, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.dinov3_proto_bwd_chunk_async(
            &b0,
            &b1,
            &b2,
            &b3,
            &b4,
            &b5,
            &b6,
            &b7,
            &b8,
            n_s,
            c_len,
            k_off,
            inv_tau_s,
            inv_tau_t,
            shift,
            &bgl,
            boost,
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M34 Zero-Materialization Tiled TC Gram Anchoring Forward + Unscaled `dX_S_hat`.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_gram_anchoring_tc_fwd_bwd(
    xs_hat_h: u64,
    xg_hat_h: u64,
    dx_hat_f32: u64,
    loss_sq_sum: u64,
    b: u32,
    n: u32,
    d: u32,
    clamp_pos: u32,
    need_grad: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(xs_hat_h, 1) };
        let b1 = unsafe { s.borrow_device_ptr(xg_hat_h, 1) };
        let b2 = unsafe { s.borrow_device_ptr(dx_hat_f32, 1) };
        let b3 = unsafe { s.borrow_device_ptr(loss_sq_sum, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.gram_anchoring_tc_fwd_bwd_async(
            &b0,
            &b1,
            &b2,
            &b3,
            b,
            n,
            d,
            clamp_pos != 0,
            need_grad != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M34 Fused Warp-Shuffle KoLeo Uniformity Regularizer Forward + `dX_hat`.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_koleo_fwd_bwd(
    x_hat: u64,
    dx_hat: u64,
    loss_out: u64,
    n: u32,
    d: u32,
    eps: f32,
    need_grad: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(x_hat, 1) };
        let b1 = unsafe { s.borrow_device_ptr(dx_hat, 1) };
        let b2 = unsafe { s.borrow_device_ptr(loss_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .koleo_fwd_bwd_async(&b0, &b1, &b2, n, d, eps, need_grad != 0);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

// =============================================================================
// Milestone 35 — Single-Pass Multi-Tensor AdamW + Global L2 GradClip + EMA
// =============================================================================

/// M35 Multi-Tensor Vectorized Global Squared Gradient L2 Norm.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_multi_grad_norm_sq(
    param_desc: u64,
    chunk_map: u64,
    sum_sq_out: u64,
    n_chunks: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(param_desc, 1) };
        let b1 = unsafe { s.borrow_device_ptr(chunk_map, 1) };
        let b2 = unsafe { s.borrow_device_ptr(sum_sq_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.multi_grad_norm_sq_async(&b0, &b1, &b2, n_chunks);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M35 Zero-Host-Sync GPU Clip Scale Computation.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_compute_clip_scale(
    sum_sq: u64,
    clip_scale_out: u64,
    grad_norm_out: u64,
    max_norm: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(sum_sq, 1) };
        let b1 = unsafe { s.borrow_device_ptr(clip_scale_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .compute_clip_scale_async(&b0, &b1, grad_norm_out, max_norm);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M35 Single-Pass Vectorized Multi-Tensor `AdamW + GradClip + EMA Teacher + ZeroGrad`.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_multi_adamw_ema_step(
    param_desc: u64,
    chunk_map: u64,
    sched_f32: u64,
    clip_scale_ptr: u64,
    n_chunks: u32,
    zero_grad: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(param_desc, 1) };
        let b1 = unsafe { s.borrow_device_ptr(chunk_map, 1) };
        let b2 = unsafe { s.borrow_device_ptr(sched_f32, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.multi_adamw_ema_step_async(
            &b0,
            &b1,
            &b2,
            clip_scale_ptr,
            n_chunks,
            zero_grad != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}
