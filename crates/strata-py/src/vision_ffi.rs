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

/// M43 Block-Scaled 16-Bit (`i16` `m` + `u16` `sqrt(v)`) Multi-Tensor `AdamW + GradClip + EMA`.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_multi_adamw_ema_step_q16(
    param_desc: u64,
    scales_ptrs: u64,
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
        let b1 = unsafe { s.borrow_device_ptr(scales_ptrs, 1) };
        let b2 = unsafe { s.borrow_device_ptr(chunk_map, 1) };
        let b3 = unsafe { s.borrow_device_ptr(sched_f32, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.multi_adamw_ema_step_q16_async(
            &b0,
            &b1,
            &b2,
            &b3,
            clip_scale_ptr,
            n_chunks,
            zero_grad != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

// =============================================================================
// Milestone 37 — Roofline-Optimal Fused TC 65k DINOv3 Proto, Sinkhorn & KoLeo
// =============================================================================

/// M37 Fused `64x128` 8-Warp Double-Buffered `Z_t = X_t @ P_t^T` + Sinkhorn Iter-0 Col-Sum.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dinov3_zt_sinkhorn0_tc(
    xt_h: u64,
    pt_h: u64,
    zt_out_h: u64,
    col_sum: u64,
    n_t: u32,
    c_len: u32,
    d: u32,
    k_off: u32,
    inv_tau_t: f32,
    shift: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(xt_h, 1) };
        let b1 = unsafe { s.borrow_device_ptr(pt_h, 1) };
        let b2 = unsafe { s.borrow_device_ptr(zt_out_h, 1) };
        let b3 = unsafe { s.borrow_device_ptr(col_sum, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.dinov3_zt_sinkhorn0_tc_async(
            &b0, &b1, &b2, &b3, n_t, c_len, d, k_off, inv_tau_t, shift,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M37 Single-Pass Sinkhorn Row-Sum Accumulator (Iter 0 Pass 2 after fused `zt_sinkhorn0_tc`).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_sinkhorn_row_accum_only(
    zt_chunk: u64,
    v_k: u64,
    row_sum: u64,
    n_t: u32,
    c_len: u32,
    k_off: u32,
    inv_tau_t: f32,
    shift: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(zt_chunk, 1) };
        let b1 = unsafe { s.borrow_device_ptr(v_k, 1) };
        let b2 = unsafe { s.borrow_device_ptr(row_sum, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .sinkhorn_row_accum_only_async(&b0, &b1, &b2, n_t, c_len, k_off, inv_tau_t, shift);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M37 Fused `64x128` 8-Warp Double-Buffered TC Student Prototype Forward (ZERO `Z_s` HBM!).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dinov3_proto_fwd_tc(
    xs_h: u64,
    ps_h: u64,
    zt_h: u64,
    u_t: u64,
    v_k: u64,
    pair_off: u64,
    pair_t: u64,
    pair_w: u64,
    part_m: u64,
    part_l: u64,
    dot_sum: u64,
    n_s: u32,
    c_len: u32,
    d: u32,
    k_off: u32,
    inv_tau_s: f32,
    inv_tau_t: f32,
    shift: f32,
    is_ibot_1to1: u32,
    n_stripes: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(xs_h, 1) };
        let b1 = unsafe { s.borrow_device_ptr(ps_h, 1) };
        let b2 = unsafe { s.borrow_device_ptr(zt_h, 1) };
        let b3 = unsafe { s.borrow_device_ptr(u_t, 1) };
        let b4 = unsafe { s.borrow_device_ptr(v_k, 1) };
        let b5 = unsafe { s.borrow_device_ptr(pair_off, 1) };
        let b6 = unsafe { s.borrow_device_ptr(pair_t, 1) };
        let b7 = unsafe { s.borrow_device_ptr(pair_w, 1) };
        let b8 = unsafe { s.borrow_device_ptr(part_m, 1) };
        let b9 = unsafe { s.borrow_device_ptr(part_l, 1) };
        let b10 = unsafe { s.borrow_device_ptr(dot_sum, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.dinov3_proto_fwd_tc_async(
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
            &b10,
            n_s,
            c_len,
            d,
            k_off,
            inv_tau_s,
            inv_tau_t,
            shift,
            is_ibot_1to1 != 0,
            n_stripes,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M37 Reduce `n_stripes` partial `(part_m, part_l)` into exact `lse_s` and scalar `loss_out`.
/// M37 Pure `128x128` 8-Warp DB TC Student Online-LSE ONLY (ZERO `Z_t`, ZERO `smem` staging!).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dinov3_proto_lse_tc(
    xs_h: u64,
    ps_h: u64,
    part_m: u64,
    part_l: u64,
    n_s: u32,
    c_len: u32,
    d: u32,
    inv_tau_s: f32,
    n_stripes: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(xs_h, 1) };
        let b1 = unsafe { s.borrow_device_ptr(ps_h, 1) };
        let b2 = unsafe { s.borrow_device_ptr(part_m, 1) };
        let b3 = unsafe { s.borrow_device_ptr(part_l, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .dinov3_proto_lse_tc_async(&b0, &b1, &b2, &b3, n_s, c_len, d, inv_tau_s, n_stripes);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dinov3_proto_finalize_stripes(
    part_m: u64,
    part_l: u64,
    row_w: u64,
    dot_sum: u64,
    lse_s: u64,
    loss_out: u64,
    n_s: u32,
    n_stripes: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(part_m, 1) };
        let b1 = unsafe { s.borrow_device_ptr(part_l, 1) };
        let b2 = unsafe { s.borrow_device_ptr(row_w, 1) };
        let b4 = unsafe { s.borrow_device_ptr(lse_s, 1) };
        let b5 = unsafe { s.borrow_device_ptr(loss_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .dinov3_proto_finalize_stripes_async(&b0, &b1, &b2, dot_sum, &b4, &b5, n_s, n_stripes);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M37 Dedicated Zero-Bloat 1-to-1 `128x128` DB TC Backward `dZ` + Fused `dot_sum` -> `loss_out`.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dinov3_proto_bwd_dz_dot_tc_1to1(
    xs_h: u64,
    ps_h: u64,
    zt_h: u64,
    dz_out_h: u64,
    u_t: u64,
    v_k: u64,
    pair_w: u64,
    row_w: u64,
    lse_s: u64,
    grad_loss_ptr: u64,
    loss_out_ptr: u64,
    n_s: u32,
    c_len: u32,
    d: u32,
    k_off: u32,
    inv_tau_s: f32,
    inv_tau_t: f32,
    shift: f32,
    boost: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(xs_h, 1) };
        let b1 = unsafe { s.borrow_device_ptr(ps_h, 1) };
        let b2 = unsafe { s.borrow_device_ptr(zt_h, 1) };
        let b3 = unsafe { s.borrow_device_ptr(dz_out_h, 1) };
        let b4 = unsafe { s.borrow_device_ptr(u_t, 1) };
        let b5 = unsafe { s.borrow_device_ptr(v_k, 1) };
        let b6 = unsafe { s.borrow_device_ptr(pair_w, 1) };
        let b7 = unsafe { s.borrow_device_ptr(row_w, 1) };
        let b8 = unsafe { s.borrow_device_ptr(lse_s, 1) };
        let b9 = unsafe { s.borrow_device_ptr(grad_loss_ptr, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.dinov3_proto_bwd_dz_dot_tc_1to1_async(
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
            loss_out_ptr,
            n_s,
            c_len,
            d,
            k_off,
            inv_tau_s,
            inv_tau_t,
            shift,
            boost,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M37 Fused `64x128` 8-Warp Double-Buffered TC Backward `dZ` Generator (ZERO `Z_s` HBM, in-place!).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dinov3_proto_bwd_dz_tc(
    xs_h: u64,
    ps_h: u64,
    zt_h: u64,
    dz_out_h: u64,
    u_t: u64,
    v_k: u64,
    pair_off: u64,
    pair_t: u64,
    pair_w: u64,
    row_w: u64,
    lse_s: u64,
    grad_loss_ptr: u64,
    n_s: u32,
    c_len: u32,
    d: u32,
    k_off: u32,
    inv_tau_s: f32,
    inv_tau_t: f32,
    shift: f32,
    boost: f32,
    is_ibot_1to1: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(xs_h, 1) };
        let b1 = unsafe { s.borrow_device_ptr(ps_h, 1) };
        let b2 = unsafe { s.borrow_device_ptr(zt_h, 1) };
        let b3 = unsafe { s.borrow_device_ptr(dz_out_h, 1) };
        let b4 = unsafe { s.borrow_device_ptr(u_t, 1) };
        let b5 = unsafe { s.borrow_device_ptr(v_k, 1) };
        let b6 = unsafe { s.borrow_device_ptr(pair_off, 1) };
        let b7 = unsafe { s.borrow_device_ptr(pair_t, 1) };
        let b8 = unsafe { s.borrow_device_ptr(pair_w, 1) };
        let b9 = unsafe { s.borrow_device_ptr(row_w, 1) };
        let b10 = unsafe { s.borrow_device_ptr(lse_s, 1) };
        let b11 = unsafe { s.borrow_device_ptr(grad_loss_ptr, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.dinov3_proto_bwd_dz_tc_async(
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
            &b10,
            &b11,
            n_s,
            c_len,
            d,
            k_off,
            inv_tau_s,
            inv_tau_t,
            shift,
            boost,
            is_ibot_1to1 != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M37 Fused Half->FP32 Row-Wise L2-Norm Jacobian Backward with optional `grad_loss_ptr`.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_l2_norm_bwd_half_to_f32(
    dx_hat_h: u64,
    x_raw_f32: u64,
    inv_norm: u64,
    dx_out_f32: u64,
    n: u32,
    d: u32,
    scale: f32,
    grad_loss_ptr: u64,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(dx_hat_h, 1) };
        let b1 = unsafe { s.borrow_device_ptr(x_raw_f32, 1) };
        let b2 = unsafe { s.borrow_device_ptr(inv_norm, 1) };
        let b3 = unsafe { s.borrow_device_ptr(dx_out_f32, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.l2_norm_bwd_half_to_f32_async(
            &b0,
            &b1,
            &b2,
            &b3,
            n,
            d,
            scale,
            grad_loss_ptr,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M37 Scaled Row-Wise L2-Norm Jacobian Backward reading optional `grad_loss_ptr` on GPU.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_l2_norm_bwd_rows_scaled(
    dx_hat: u64,
    x_or_hat: u64,
    inv_norm: u64,
    dx_out: u64,
    n: u32,
    d: u32,
    scale: f32,
    x_is_raw: u32,
    grad_loss_ptr: u64,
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
        let res = st.kernels.l2_norm_bwd_rows_scaled_async(
            &b0,
            &b1,
            &b2,
            &b3,
            n,
            d,
            scale,
            x_is_raw != 0,
            grad_loss_ptr,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M37 Single-FFI-Launch End-to-End KoLeo (`l2_norm` + `koleo_fwd_bwd` + `l2_norm_bwd`).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_koleo_fused_fwd_bwd(
    x_raw: u64,
    x_hat_tmp: u64,
    inv_norm_tmp: u64,
    dx_out: u64,
    loss_out: u64,
    n: u32,
    d: u32,
    eps: f32,
    need_grad: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(x_raw, 1) };
        let b1 = unsafe { s.borrow_device_ptr(x_hat_tmp, 1) };
        let b2 = unsafe { s.borrow_device_ptr(inv_norm_tmp, 1) };
        let b3 = unsafe { s.borrow_device_ptr(dx_out, 1) };
        let b4 = unsafe { s.borrow_device_ptr(loss_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.koleo_fused_fwd_bwd_async(
            &b0,
            &b1,
            &b2,
            &b3,
            &b4,
            n,
            d,
            eps,
            need_grad != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M37 Single-Tile `128x128` DB TC Additive Shifted-LSE (zero stripes, zero Z_s HBM!).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dinov3_proto_lse_add_tc(
    xs_h: u64,
    ps_h: u64,
    row_sum_exp: u64,
    n_s: u32,
    c_len: u32,
    d: u32,
    inv_tau_s: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(xs_h, 1) };
        let b1 = unsafe { s.borrow_device_ptr(ps_h, 1) };
        let b2 = unsafe { s.borrow_device_ptr(row_sum_exp, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .dinov3_proto_lse_add_tc_async(&b0, &b1, &b2, n_s, c_len, d, inv_tau_s);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M37 Finalize Additive Shifted-LSE (`lse_s = inv_tau_s + ln(row_sum_exp)` + `loss_out`).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_dinov3_finalize_add_lse(
    row_sum_exp: u64,
    row_w: u64,
    lse_s: u64,
    loss_out: u64,
    n_s: u32,
    inv_tau_s: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(row_sum_exp, 1) };
        let b1 = unsafe { s.borrow_device_ptr(row_w, 1) };
        let b2 = unsafe { s.borrow_device_ptr(lse_s, 1) };
        let b3 = unsafe { s.borrow_device_ptr(loss_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .dinov3_finalize_add_lse_async(&b0, &b1, &b2, &b3, n_s, inv_tau_s);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M37 Batched Multi-Slice Multi-Iteration Sinkhorn-Knopp in ONE single C-ABI call!
///
/// # Safety
/// `zt_ptrs`, `k_offs`, and `c_lens` must point to valid host arrays of length `n_slices`.
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_sinkhorn_slices(
    zt_ptrs: *const u64,
    k_offs: *const u32,
    c_lens: *const u32,
    n_slices: u32,
    u_t: u64,
    v_k: u64,
    row_sum: u64,
    n_t: u32,
    k_total: u32,
    n_iters: u32,
    inv_tau_t: f32,
    shift: f32,
    is_half: u32,
    stream: u64,
) -> i32 {
    if n_slices == 0 || zt_ptrs.is_null() || k_offs.is_null() || c_lens.is_null() {
        return 0;
    }
    let ns = n_slices as usize;
    let ptrs = unsafe { std::slice::from_raw_parts(zt_ptrs, ns) };
    let offs = unsafe { std::slice::from_raw_parts(k_offs, ns) };
    let lens = unsafe { std::slice::from_raw_parts(c_lens, ns) };
    with_state(|st| {
        let s = st.session();
        let bu = unsafe { s.borrow_device_ptr(u_t, 1) };
        let bv = unsafe { s.borrow_device_ptr(v_k, 1) };
        let br = unsafe { s.borrow_device_ptr(row_sum, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let mut res = Ok(());
        'outer: for it in 0..n_iters {
            if let Err(e) = st.kernels.fill_f32(&br, 0.0, n_t) {
                res = Err(e);
                break 'outer;
            }
            for i in 0..ns {
                let bzt = unsafe { s.borrow_device_ptr(ptrs[i], 1) };
                if let Err(e) = st.kernels.sinkhorn_col_and_row_accum_async(
                    &bzt,
                    &bu,
                    &bv,
                    &br,
                    n_t,
                    lens[i],
                    offs[i],
                    k_total,
                    inv_tau_t,
                    shift,
                    is_half != 0,
                ) {
                    res = Err(e);
                    break 'outer;
                }
            }
            let row_scale = if it + 1 == n_iters {
                1.0_f32
            } else {
                1.0_f32 / (n_t.max(1) as f32)
            };
            if let Err(e) = st.kernels.sinkhorn_row_norm_async(&br, &bu, n_t, row_scale) {
                res = Err(e);
                break 'outer;
            }
        }
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

// =========================================================================
// Milestone 38 — FA4 Universal D=64..128 + Packed-QKV & Super-Fused ViT Blocks
// =========================================================================

/// M38 FA4 Varlen Bidirectional TC Attention + Fused 2D Axial RoPE Forward supporting universal
/// `head_dim in {64, 80, 96, 128}` and zero-copy packed-QKV `qkv_row_stride_elems` (`H*D` or `3*H*D`).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_varlen_vit_attn_v2_fwd(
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
    head_dim: u32,
    qkv_row_stride_elems: u32,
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
        let res = st.kernels.varlen_vit_attn_tc_fwd_async(
            &bq,
            &bk,
            &bv,
            &bo,
            &blse,
            &bcu,
            &btm,
            &bco,
            &bif,
            n_tiles,
            heads,
            head_dim,
            qkv_row_stride_elems,
            scale,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M38 FA4 Varlen Bidirectional 5-MMA TC Backward + Single-Pass Deferred `dQ` Inverse RoPE & Cast
/// supporting universal `head_dim in {64, 80, 96, 128}` and zero-copy packed-QKV `dqkv`!
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_varlen_vit_attn_v2_bwd(
    q_half: u64,
    k_half: u64,
    v_half: u64,
    o_half: u64,
    do_half: u64,
    lse_f32: u64,
    drow_f32: u64,
    dq_f32: u64,
    dq_out: u64,
    dk_half: u64,
    dv_half: u64,
    cu_seqlens_u32: u64,
    tile_map_u32: u64,
    coords_f32: u64,
    inv_freq_f32: u64,
    total_tokens: u32,
    n_tiles: u32,
    heads: u32,
    head_dim: u32,
    qkv_row_stride_elems: u32,
    dq_out_is_half: u32,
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
        let bdqf = unsafe { s.borrow_device_ptr(dq_f32, 1) };
        let bdqo = unsafe { s.borrow_device_ptr(dq_out, 1) };
        let bdk = unsafe { s.borrow_device_ptr(dk_half, 1) };
        let bdv = unsafe { s.borrow_device_ptr(dv_half, 1) };
        let bcu = unsafe { s.borrow_device_ptr(cu_seqlens_u32, 1) };
        let btm = unsafe { s.borrow_device_ptr(tile_map_u32, 1) };
        let bco = unsafe { s.borrow_device_ptr(coords_f32, 1) };
        let bif = unsafe { s.borrow_device_ptr(inv_freq_f32, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.varlen_vit_attn_tc_bwd_async(
            &bq,
            &bk,
            &bv,
            &bo,
            &bdo,
            &blse,
            &bdr,
            &bdqf,
            &bdqo,
            &bdk,
            &bdv,
            &bcu,
            &btm,
            &bco,
            &bif,
            total_tokens,
            n_tiles,
            heads,
            head_dim,
            qkv_row_stride_elems,
            dq_out_is_half != 0,
            scale,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M38 Single-Pass Fused `Bias + LayerScale + Philox DropPath + Residual + LayerNorm` Forward.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_vit_ls_dp_res_ln_fwd(
    a: u64,
    x: u64,
    bias: u64,
    ls: u64,
    ln_w: u64,
    ln_b: u64,
    tok_to_sample: u64,
    res_out: u64,
    ln_out: u64,
    mean: u64,
    rstd: u64,
    n: u32,
    d: u32,
    drop_prob: f32,
    seed_lo: u32,
    seed_hi: u32,
    eps: f32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let ba = unsafe { s.borrow_device_ptr(a, 1) };
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bls = unsafe { s.borrow_device_ptr(ls, 1) };
        let blnw = unsafe { s.borrow_device_ptr(ln_w, 1) };
        let blnb = unsafe { s.borrow_device_ptr(ln_b, 1) };
        let bres = unsafe { s.borrow_device_ptr(res_out, 1) };
        let blno = unsafe { s.borrow_device_ptr(ln_out, 1) };
        let bmean = unsafe { s.borrow_device_ptr(mean, 1) };
        let brstd = unsafe { s.borrow_device_ptr(rstd, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.vit_ls_dp_res_ln_fwd_async(
            &ba,
            &bx,
            bias,
            &bls,
            &blnw,
            &blnb,
            tok_to_sample,
            &bres,
            &blno,
            &bmean,
            &brstd,
            n,
            d,
            drop_prob,
            seed_lo,
            seed_hi,
            eps,
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M38 Single-Pass Fused `Bias + LayerScale + Philox DropPath + Residual + LayerNorm` Backward.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_vit_ls_dp_res_ln_bwd(
    dln_out: u64,
    dres_in: u64,
    a: u64,
    res_out: u64,
    bias: u64,
    ls: u64,
    ln_w: u64,
    mean: u64,
    rstd: u64,
    tok_to_sample: u64,
    da: u64,
    dx: u64,
    dls: u64,
    dbias: u64,
    dln_w: u64,
    dln_b: u64,
    n: u32,
    d: u32,
    drop_prob: f32,
    seed_lo: u32,
    seed_hi: u32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdln = unsafe { s.borrow_device_ptr(dln_out, 1) };
        let ba = unsafe { s.borrow_device_ptr(a, 1) };
        let bres = unsafe { s.borrow_device_ptr(res_out, 1) };
        let bls = unsafe { s.borrow_device_ptr(ls, 1) };
        let blnw = unsafe { s.borrow_device_ptr(ln_w, 1) };
        let bmean = unsafe { s.borrow_device_ptr(mean, 1) };
        let brstd = unsafe { s.borrow_device_ptr(rstd, 1) };
        let bda = unsafe { s.borrow_device_ptr(da, 1) };
        let bdx = unsafe { s.borrow_device_ptr(dx, 1) };
        let bdls = unsafe { s.borrow_device_ptr(dls, 1) };
        let bdb = if dbias != 0 {
            Some(unsafe { s.borrow_device_ptr(dbias, 1) })
        } else {
            None
        };
        let bdlnw = unsafe { s.borrow_device_ptr(dln_w, 1) };
        let bdlnb = unsafe { s.borrow_device_ptr(dln_b, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.vit_ls_dp_res_ln_bwd_async(
            &bdln,
            dres_in,
            &ba,
            &bres,
            bias,
            &bls,
            &blnw,
            &bmean,
            &brstd,
            tok_to_sample,
            &bda,
            &bdx,
            &bdls,
            bdb.as_ref(),
            &bdlnw,
            &bdlnb,
            n,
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

/// M38 `128x128` 2-CTA/SM Tensor Core `FC1 + Bias + GELU` Fused Forward.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_vit_fc1_gelu_tc_fwd(
    x_half: u64,
    w_half: u64,
    bias: u64,
    pre_out: u64,
    out_half: u64,
    m: u32,
    k: u32,
    n: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x_half, 1) };
        let bw = unsafe { s.borrow_device_ptr(w_half, 1) };
        let bo = unsafe { s.borrow_device_ptr(out_half, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .vit_fc1_gelu_tc_fwd_async(&bx, &bw, bias, pre_out, &bo, m, k, n);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M38 Single-Pass Fused `GELU-Bwd + dbias + m1_recompute`.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_vit_gelu_bwd_recompute(
    dy: u64,
    pre: u64,
    dpre: u64,
    m1_out: u64,
    dbias: u64,
    n: u32,
    d: u32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdy = unsafe { s.borrow_device_ptr(dy, 1) };
        let bpre = unsafe { s.borrow_device_ptr(pre, 1) };
        let bdpre = unsafe { s.borrow_device_ptr(dpre, 1) };
        let bdb = if dbias != 0 {
            Some(unsafe { s.borrow_device_ptr(dbias, 1) })
        } else {
            None
        };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.vit_gelu_bwd_recompute_async(
            &bdy,
            &bpre,
            &bdpre,
            m1_out,
            bdb.as_ref(),
            n,
            d,
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M38 Single-Pass Fused `SwiGLU` Forward: `out = silu(gate) * up`.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_vit_swiglu_fwd(
    gate: u64,
    up: u64,
    out: u64,
    total: u32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bg = unsafe { s.borrow_device_ptr(gate, 1) };
        let bu = unsafe { s.borrow_device_ptr(up, 1) };
        let bo = unsafe { s.borrow_device_ptr(out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .vit_swiglu_fwd_async(&bg, &bu, &bo, total, is_half != 0);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M38 Single-Pass Fused `SwiGLU` Backward + Optional `h = silu(gate) * up` Recompute.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_vit_swiglu_bwd(
    dh: u64,
    gate: u64,
    up: u64,
    dgate: u64,
    dup: u64,
    h_out: u64,
    total: u32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdh = unsafe { s.borrow_device_ptr(dh, 1) };
        let bg = unsafe { s.borrow_device_ptr(gate, 1) };
        let bu = unsafe { s.borrow_device_ptr(up, 1) };
        let bdg = unsafe { s.borrow_device_ptr(dgate, 1) };
        let bdu = unsafe { s.borrow_device_ptr(dup, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res =
            st.kernels
                .vit_swiglu_bwd_async(&bdh, &bg, &bu, &bdg, &bdu, h_out, total, is_half != 0);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M41 Fused Halo-Tiled SRAM `7x7` Depthwise Conv2d + LayerNorm Forward (NHWC).
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_convnext_dwconv7_ln_fwd(
    x: u64,
    w: u64,
    b: u64,
    gamma: u64,
    beta: u64,
    y_out: u64,
    mean_out: u64,
    rstd_out: u64,
    n: u32,
    h: u32,
    w_dim: u32,
    c: u32,
    eps: f32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bw = unsafe { s.borrow_device_ptr(w, 1) };
        let bg = unsafe { s.borrow_device_ptr(gamma, 1) };
        let bbt = unsafe { s.borrow_device_ptr(beta, 1) };
        let by = unsafe { s.borrow_device_ptr(y_out, 1) };
        let bm = unsafe { s.borrow_device_ptr(mean_out, 1) };
        let br = unsafe { s.borrow_device_ptr(rstd_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.convnext_dwconv7_ln_fwd_async(
            &bx,
            &bw,
            b,
            &bg,
            &bbt,
            &by,
            &bm,
            &br,
            n,
            h,
            w_dim,
            c,
            eps,
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M41 Exact Fused `7x7` DWConv + LayerNorm Backward (SRAM recompute -> `dX`, `dW`, `db`, `dgamma`, `dbeta`).
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_convnext_dwconv7_ln_bwd(
    x: u64,
    w: u64,
    b: u64,
    dy: u64,
    gamma: u64,
    mean: u64,
    rstd: u64,
    d_dw_scratch: u64,
    dx_out: u64,
    dw_out: u64,
    db_out: u64,
    dgamma_out: u64,
    dbeta_out: u64,
    n: u32,
    h: u32,
    w_dim: u32,
    c: u32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bw = unsafe { s.borrow_device_ptr(w, 1) };
        let bdy = unsafe { s.borrow_device_ptr(dy, 1) };
        let bg = unsafe { s.borrow_device_ptr(gamma, 1) };
        let bm = unsafe { s.borrow_device_ptr(mean, 1) };
        let br = unsafe { s.borrow_device_ptr(rstd, 1) };
        let bddw = unsafe { s.borrow_device_ptr(d_dw_scratch, 1) };
        let bdx = unsafe { s.borrow_device_ptr(dx_out, 1) };
        let bdw = unsafe { s.borrow_device_ptr(dw_out, 1) };
        let bdg = unsafe { s.borrow_device_ptr(dgamma_out, 1) };
        let bdb = unsafe { s.borrow_device_ptr(dbeta_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.convnext_dwconv7_ln_bwd_async(
            &bx,
            &bw,
            b,
            &bdy,
            &bg,
            &bm,
            &br,
            &bddw,
            &bdx,
            &bdw,
            db_out,
            &bdg,
            &bdb,
            n,
            h,
            w_dim,
            c,
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M41 Fused Bias + Tanh-GELU + Global Response Normalization (GRN) Forward.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_convnext_gelu_grn_fwd(
    x_pre: u64,
    bias: u64,
    gamma: u64,
    beta: u64,
    gx_out: u64,
    inv_mean_out: u64,
    y_out: u64,
    n: u32,
    hw: u32,
    c4: u32,
    eps: f32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x_pre, 1) };
        let bg = unsafe { s.borrow_device_ptr(gamma, 1) };
        let bb = unsafe { s.borrow_device_ptr(beta, 1) };
        let bgx = unsafe { s.borrow_device_ptr(gx_out, 1) };
        let bim = unsafe { s.borrow_device_ptr(inv_mean_out, 1) };
        let by = unsafe { s.borrow_device_ptr(y_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.convnext_gelu_grn_fwd_async(
            &bx,
            bias,
            &bg,
            &bb,
            &bgx,
            &bim,
            &by,
            n,
            hw,
            c4,
            eps,
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M41 Exact Fused GRN + Tanh-GELU Backward + Optional `y_grn` Recompute & `dbias1`.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_convnext_gelu_grn_bwd(
    dy: u64,
    x_pre: u64,
    bias: u64,
    gx: u64,
    inv_mean: u64,
    gamma: u64,
    beta: u64,
    adot_scratch: u64,
    dx_coeff_scratch: u64,
    dx_out: u64,
    dbias_out: u64,
    dgamma_out: u64,
    dbeta_out: u64,
    y_recomp_out: u64,
    n: u32,
    hw: u32,
    c4: u32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdy = unsafe { s.borrow_device_ptr(dy, 1) };
        let bx = unsafe { s.borrow_device_ptr(x_pre, 1) };
        let bgx = unsafe { s.borrow_device_ptr(gx, 1) };
        let bim = unsafe { s.borrow_device_ptr(inv_mean, 1) };
        let bg = unsafe { s.borrow_device_ptr(gamma, 1) };
        let bb = unsafe { s.borrow_device_ptr(beta, 1) };
        let badot = unsafe { s.borrow_device_ptr(adot_scratch, 1) };
        let bdc = unsafe { s.borrow_device_ptr(dx_coeff_scratch, 1) };
        let bdx = unsafe { s.borrow_device_ptr(dx_out, 1) };
        let bdg = unsafe { s.borrow_device_ptr(dgamma_out, 1) };
        let bdb = unsafe { s.borrow_device_ptr(dbeta_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.convnext_gelu_grn_bwd_async(
            &bdy,
            &bx,
            bias,
            &bgx,
            &bim,
            &bg,
            &bb,
            &badot,
            &bdc,
            &bdx,
            dbias_out,
            &bdg,
            &bdb,
            y_recomp_out,
            n,
            hw,
            c4,
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M41 Bit-Exact FP8 (`e4m3fn` or `e5m2`) Quantize + Fused Per-Tensor `amax` Reduction.
///
/// # Safety
/// All non-zero GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_fp8_quantize_amax(
    in_f32: u64,
    scale_ptr: u64,
    out_u8: u64,
    amax_out: u64,
    n: u32,
    is_e5m2: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bi = unsafe { s.borrow_device_ptr(in_f32, 1) };
        let bs = unsafe { s.borrow_device_ptr(scale_ptr, 4) };
        let bo = unsafe { s.borrow_device_ptr(out_u8, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .fp8_quantize_amax_async(&bi, &bs, &bo, amax_out, n, is_e5m2 != 0);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M41 Bit-Exact FP8 (`e4m3fn` or `e5m2`) -> FP32 Dequantize.
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_fp8_dequant(
    in_u8: u64,
    inv_scale_ptr: u64,
    out_f32: u64,
    n: u32,
    is_e5m2: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bi = unsafe { s.borrow_device_ptr(in_u8, 1) };
        let bs = unsafe { s.borrow_device_ptr(inv_scale_ptr, 4) };
        let bo = unsafe { s.borrow_device_ptr(out_f32, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.fp8_dequant_async(&bi, &bs, &bo, n, is_e5m2 != 0);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M41 Zero-Sync GPU Delayed Scaling-Factor History Update.
///
/// # Safety
/// All GPU pointers must be valid on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_fp8_delayed_scale_update(
    amax_in: u64,
    history: u64,
    head: u64,
    scale_out: u64,
    inv_scale_out: u64,
    hist_len: u32,
    fp8_max: f32,
    margin: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let ba = unsafe { s.borrow_device_ptr(amax_in, 4) };
        let bh = unsafe { s.borrow_device_ptr(history, 4) };
        let bhd = unsafe { s.borrow_device_ptr(head, 4) };
        let bsc = unsafe { s.borrow_device_ptr(scale_out, 4) };
        let bisc = unsafe { s.borrow_device_ptr(inv_scale_out, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .fp8_delayed_scale_update_async(&ba, &bh, &bhd, &bsc, &bisc, hist_len, fp8_max, margin);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M41 Zero-Sync Finalizer updating per-tensor ternary absmean `gamma` after fused AdamW+Repack.
///
/// # Safety
/// `param_desc` must be valid on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_finalize_ternary_gammas(
    param_desc: u64,
    n_tensors: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bd = unsafe { s.borrow_device_ptr(param_desc, 64) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.finalize_ternary_gammas_async(&bd, n_tensors);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// 2D Box-Biased & Rectangular Cross-Attention FlashAttention-2 Forward (`D <= 128`).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`. `bias` may be `0`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_flash_attn_bias_fwd(
    q: u64,
    k: u64,
    v: u64,
    bias: u64,
    out: u64,
    lse: u64,
    bsz: u32,
    hq: u32,
    hkv: u32,
    qlen: u32,
    kvlen: u32,
    hdim: u32,
    scale: f32,
    causal: u32,
    window: u32,
    bias_stride_b: u64,
    bias_stride_h: u64,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bq = unsafe { s.borrow_device_ptr(q, 4) };
        let bk = unsafe { s.borrow_device_ptr(k, 4) };
        let bv = unsafe { s.borrow_device_ptr(v, 4) };
        let bo = unsafe { s.borrow_device_ptr(out, 4) };
        let bl = unsafe { s.borrow_device_ptr(lse, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.flash_attn_bias_fwd_async(
            &bq,
            &bk,
            &bv,
            bias,
            &bo,
            &bl,
            bsz,
            hq,
            hkv,
            qlen,
            kvlen,
            hdim,
            scale,
            causal != 0,
            window,
            bias_stride_b,
            bias_stride_h,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// 2D Box-Biased & Rectangular Cross-Attention FlashAttention-2 Backward (`dQ`, `dK`, `dV`, optional `dBias`).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`. `bias`/`dbias` may be `0`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_flash_attn_bias_bwd(
    q: u64,
    k: u64,
    v: u64,
    bias: u64,
    out: u64,
    dout: u64,
    lse: u64,
    dq: u64,
    dk: u64,
    dv: u64,
    dbias: u64,
    bsz: u32,
    hq: u32,
    hkv: u32,
    qlen: u32,
    kvlen: u32,
    hdim: u32,
    scale: f32,
    causal: u32,
    window: u32,
    bias_stride_b: u64,
    bias_stride_h: u64,
    dbias_atomic: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bq = unsafe { s.borrow_device_ptr(q, 4) };
        let bk = unsafe { s.borrow_device_ptr(k, 4) };
        let bv = unsafe { s.borrow_device_ptr(v, 4) };
        let bo = unsafe { s.borrow_device_ptr(out, 4) };
        let bdo = unsafe { s.borrow_device_ptr(dout, 4) };
        let bl = unsafe { s.borrow_device_ptr(lse, 4) };
        let bdq = unsafe { s.borrow_device_ptr(dq, 4) };
        let bdk = unsafe { s.borrow_device_ptr(dk, 4) };
        let bdv = unsafe { s.borrow_device_ptr(dv, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.flash_attn_bias_bwd_async(
            &bq,
            &bk,
            &bv,
            bias,
            &bo,
            &bdo,
            &bl,
            &bdq,
            &bdk,
            &bdv,
            dbias,
            bsz,
            hq,
            hkv,
            qlen,
            kvlen,
            hdim,
            scale,
            causal != 0,
            window,
            bias_stride_b,
            bias_stride_h,
            dbias_atomic != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Standalone Fused ConvNeXt `7x7` Depthwise Conv2d Forward + Optional Bias (NHWC).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`. `b` may be `0`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_convnext_dwconv7_fwd(
    x: u64,
    w: u64,
    b: u64,
    y_out: u64,
    n: u32,
    h: u32,
    w_dim: u32,
    c: u32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 4) };
        let bw = unsafe { s.borrow_device_ptr(w, 4) };
        let by = unsafe { s.borrow_device_ptr(y_out, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res =
            st.kernels
                .convnext_dwconv7_fwd_async(&bx, &bw, b, &by, n, h, w_dim, c, is_half != 0);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Standalone Fused ConvNeXt `7x7` Depthwise Conv2d Backward (`dX`, `dW`, optional `dbias`, NHWC).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`. `db_out` may be `0`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_convnext_dwconv7_bwd(
    x: u64,
    w: u64,
    dy_f32: u64,
    dx_out: u64,
    dw_out: u64,
    db_out: u64,
    n: u32,
    h: u32,
    w_dim: u32,
    c: u32,
    is_half: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 4) };
        let bw = unsafe { s.borrow_device_ptr(w, 4) };
        let bdy = unsafe { s.borrow_device_ptr(dy_f32, 4) };
        let bdx = unsafe { s.borrow_device_ptr(dx_out, 4) };
        let bdw = unsafe { s.borrow_device_ptr(dw_out, 4) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.convnext_dwconv7_bwd_async(
            &bx,
            &bw,
            &bdy,
            &bdx,
            &bdw,
            db_out,
            n,
            h,
            w_dim,
            c,
            is_half != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// Cross-Arch NVFP4 (`E2M1` + `UE4M3`, `block=16`) STE Quantize + Pack + Dequantize.
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_nvfp4_quant_dequant_f32(
    x_in: u64,
    out_deq: u64,
    packed_u8: u64,
    scales_u8: u64,
    global_scale: f32,
    num_blocks: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x_in, 4) };
        let bo = unsafe { s.borrow_device_ptr(out_deq, 4) };
        let bp = unsafe { s.borrow_device_ptr(packed_u8, 1) };
        let bs = unsafe { s.borrow_device_ptr(scales_u8, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res =
            st.kernels
                .nvfp4_quant_dequant_f32_async(&bx, &bo, &bp, &bs, global_scale, num_blocks);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}
