"""Milestone 33+ — PyTorch `torch.library.custom_op` & Autograd Wrappers for Strata 7.0 Vision Kernels:
- `vision_multicrop_patchify`: Single-kernel zero-HBM GPU multi-crop aug + TC patchify + iBOT mask.
- `varlen_vit_attention_rope`: Packed varlen block-diagonal bidirectional TC FlashAttn-2 + 2D Axial RoPE.
- `vit_layernorm`: Fused warp-shuffle LayerNorm.
- `vit_layerscale_droppath_res`: Single-pass Bias + LayerScale + Philox DropPath + Residual Add.
- `vit_gelu_bias`: Fused Bias + GELU (tanh-approx).
"""

from __future__ import annotations

import math

import torch

from ._ffi import StrataRuntimeError, get_lib


def _cur_stream(t: torch.Tensor) -> int:
    return int(torch.cuda.current_stream(t.device).cuda_stream)


def _tc_half_dtype(device: torch.device) -> torch.dtype:
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def build_varlen_tile_map(cu_seqlens: torch.Tensor, tile_size: int = 64) -> torch.Tensor:
    """Build zero-waste `[N_tiles, 2]` `(crop_idx, tile_in_crop)` map on `cu_seqlens.device`."""
    lens = (cu_seqlens[1:] - cu_seqlens[:-1]).cpu().tolist()
    pairs: list[tuple[int, int]] = []
    for c_idx, slen in enumerate(lens):
        nt = (int(slen) + tile_size - 1) // tile_size
        for t in range(nt):
            pairs.append((c_idx, t))
    return torch.tensor(pairs, dtype=torch.int32, device=cu_seqlens.device)


def build_patch_tile_map(crop_meta: torch.Tensor, tile_patches: int = 16) -> torch.Tensor:
    """Build zero-waste `[N_tiles, 2]` `(crop_idx, patch_tile_idx)` map (`16` patches/CTA)."""
    meta = crop_meta.cpu().tolist()
    pairs: list[tuple[int, int]] = []
    for c_idx, row in enumerate(meta):
        n_patches = int(row[1]) * int(row[2])
        nt = (n_patches + tile_patches - 1) // tile_patches
        for t in range(nt):
            pairs.append((c_idx, t))
    return torch.tensor(pairs, dtype=torch.int32, device=crop_meta.device)


def build_2d_rope_inv_freq(head_dim: int = 64, base: float = 100.0, device: torch.device | None = None) -> torch.Tensor:
    """Build `[head_dim // 4]` inverse angular frequencies for 2D Axial RoPE (DINOv3 default base=100)."""
    assert head_dim == 64, f"2D Axial RoPE requires head_dim=64, got {head_dim}"
    idx = torch.arange(0, head_dim // 4, dtype=torch.float32, device=device)
    return 1.0 / (base ** (idx / (head_dim // 4)))


# ---------------------------------------------------------------------------
# 1. Single-Kernel Zero-HBM Multi-Crop Augmentation + TC Patchify + iBOT Mask
# ---------------------------------------------------------------------------
class _VisionMultiCropPatchifyFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        imgs_u8: torch.Tensor,
        crop_meta: torch.Tensor,
        crop_aug: torch.Tensor,
        patch_tile_map: torch.Tensor,
        w_patch: torch.Tensor,
        bias: torch.Tensor,
        cls_tok: torch.Tensor,
        reg_toks: torch.Tensor,
        mask_tok: torch.Tensor,
        mask_u8: torch.Tensor,
        total_tokens: int,
        patch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not imgs_u8.is_cuda:
            raise StrataRuntimeError("vision_multicrop_patchify requires CUDA tensors")
        dev = imgs_u8.device
        hdtype = _tc_half_dtype(dev)
        imgs_c = imgs_u8.contiguous().to(torch.uint8)
        meta_c = crop_meta.contiguous().to(torch.int32)
        aug_c = crop_aug.contiguous().float()
        tmap_c = patch_tile_map.contiguous().to(torch.int32)
        wh = w_patch.contiguous().to(hdtype)
        bc = bias.contiguous().float()
        clsc = cls_tok.contiguous().float()
        regc = reg_toks.contiguous().float()
        mtc = mask_tok.contiguous().float()
        mc = mask_u8.contiguous().to(torch.uint8)

        _b, h_in, w_in, _c = imgs_c.shape
        d_model = int(w_patch.shape[1])
        out = torch.empty((total_tokens, d_model), dtype=torch.float32, device=dev)
        coords = torch.empty((total_tokens, 2), dtype=torch.float32, device=dev)

        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vision_multicrop_patchify_fwd(
                imgs_c.data_ptr(),
                meta_c.data_ptr(),
                aug_c.data_ptr(),
                tmap_c.data_ptr(),
                wh.data_ptr(),
                bc.data_ptr(),
                clsc.data_ptr(),
                regc.data_ptr(),
                mtc.data_ptr(),
                mc.data_ptr(),
                out.data_ptr(),
                coords.data_ptr(),
                int(tmap_c.shape[0]),
                int(h_in),
                int(w_in),
                int(patch_size),
                d_model,
                _cur_stream(imgs_c),
            ),
            "strata_py_vision_multicrop_patchify_fwd",
        )
        ctx.save_for_backward(imgs_c, meta_c, aug_c, tmap_c, mc)
        ctx.patch_size = int(patch_size)
        ctx.d_model = d_model
        ctx.num_regs = int(regc.shape[0])
        ctx.w_dtype = w_patch.dtype
        ctx.k_patch = int(w_patch.shape[0])
        ctx.total_tokens = int(total_tokens)
        ctx.hdtype = hdtype
        ctx.mark_non_differentiable(coords)
        return out, coords

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, _grad_coords: torch.Tensor):  # type: ignore[override]
        imgs_c, meta_c, aug_c, tmap_c, mc = ctx.saved_tensors
        dev = grad_out.device
        dtok = grad_out.contiguous().float()
        x_half = torch.zeros((ctx.total_tokens, ctx.k_patch), dtype=ctx.hdtype, device=dev)
        dbias = torch.empty((ctx.d_model,), dtype=torch.float32, device=dev)
        dcls = torch.empty((ctx.d_model,), dtype=torch.float32, device=dev)
        dreg = torch.empty((ctx.num_regs, ctx.d_model), dtype=torch.float32, device=dev)
        dmask = torch.empty((ctx.d_model,), dtype=torch.float32, device=dev)
        _b, h_in, w_in, _c = imgs_c.shape

        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vision_multicrop_patchify_bwd(
                imgs_c.data_ptr(),
                meta_c.data_ptr(),
                aug_c.data_ptr(),
                tmap_c.data_ptr(),
                dtok.data_ptr(),
                mc.data_ptr(),
                x_half.data_ptr(),
                dbias.data_ptr(),
                dcls.data_ptr(),
                dreg.data_ptr(),
                dmask.data_ptr(),
                int(meta_c.shape[0]),
                int(tmap_c.shape[0]),
                ctx.num_regs,
                int(h_in),
                int(w_in),
                ctx.patch_size,
                ctx.d_model,
                _cur_stream(dtok),
            ),
            "strata_py_vision_multicrop_patchify_bwd",
        )
        dw = torch.matmul(x_half.t(), dtok.to(ctx.hdtype)).float()
        del x_half
        return (
            None,
            None,
            None,
            None,
            dw.to(ctx.w_dtype),
            dbias,
            dcls,
            dreg,
            dmask,
            None,
            None,
            None,
        )


def vision_multicrop_patchify(
    imgs_u8: torch.Tensor,
    crop_meta: torch.Tensor,
    crop_aug: torch.Tensor,
    patch_tile_map: torch.Tensor,
    w_patch: torch.Tensor,
    bias: torch.Tensor,
    cls_tok: torch.Tensor,
    reg_toks: torch.Tensor,
    mask_tok: torch.Tensor,
    mask_u8: torch.Tensor,
    total_tokens: int,
    patch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused zero-HBM GPU multi-crop aug + TC patchify + iBOT mask -> `(tokens [N, D], coords [N, 2])`."""
    return _VisionMultiCropPatchifyFn.apply(
        imgs_u8,
        crop_meta,
        crop_aug,
        patch_tile_map,
        w_patch,
        bias,
        cls_tok,
        reg_toks,
        mask_tok,
        mask_u8,
        total_tokens,
        patch_size,
    )


# ---------------------------------------------------------------------------
# 2. Varlen Block-Diagonal Bidirectional TC FlashAttn-2 + Fused 2D Axial RoPE
# ---------------------------------------------------------------------------
class _VarlenVitAttnRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        tile_map: torch.Tensor,
        coords: torch.Tensor,
        inv_freq: torch.Tensor,
        scale: float | None,
    ) -> torch.Tensor:
        if not q.is_cuda:
            raise StrataRuntimeError("varlen_vit_attention_rope requires CUDA tensors")
        dev = q.device
        hdtype = _tc_half_dtype(dev)
        qh = q.contiguous().to(hdtype)
        kh = k.contiguous().to(hdtype)
        vh = v.contiguous().to(hdtype)
        cu = cu_seqlens.contiguous().to(torch.int32)
        tm = tile_map.contiguous().to(torch.int32)
        co = coords.contiguous().float()
        invf = inv_freq.contiguous().float()
        tot, heads, d_head = int(qh.shape[0]), int(qh.shape[1]), int(qh.shape[2])
        if d_head != 64:
            raise StrataRuntimeError(f"varlen_vit_attention_rope requires head_dim=64, got {d_head}")
        sc = float(scale) if scale is not None else (1.0 / math.sqrt(d_head))
        out = torch.empty_like(qh)
        lse = torch.empty((tot, heads), dtype=torch.float32, device=dev)

        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_varlen_vit_attn_fwd(
                qh.data_ptr(),
                kh.data_ptr(),
                vh.data_ptr(),
                out.data_ptr(),
                lse.data_ptr(),
                cu.data_ptr(),
                tm.data_ptr(),
                co.data_ptr(),
                invf.data_ptr(),
                int(tm.shape[0]),
                heads,
                sc,
                _cur_stream(qh),
            ),
            "strata_py_varlen_vit_attn_fwd",
        )
        ctx.save_for_backward(qh, kh, vh, out, lse, cu, tm, co, invf)
        ctx.scale = sc
        ctx.in_dtype = q.dtype
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        qh, kh, vh, out, lse, cu, tm, co, invf = ctx.saved_tensors
        dev = qh.device
        doh = grad_out.contiguous().to(qh.dtype)
        tot, heads, _d = int(qh.shape[0]), int(qh.shape[1]), int(qh.shape[2])
        drow = torch.empty((tot, heads), dtype=torch.float32, device=dev)
        dq = torch.empty((tot, heads, 64), dtype=torch.float32, device=dev)
        dk = torch.empty_like(kh)
        dv = torch.empty_like(vh)

        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_varlen_vit_attn_bwd(
                qh.data_ptr(),
                kh.data_ptr(),
                vh.data_ptr(),
                out.data_ptr(),
                doh.data_ptr(),
                lse.data_ptr(),
                drow.data_ptr(),
                dq.data_ptr(),
                dk.data_ptr(),
                dv.data_ptr(),
                cu.data_ptr(),
                tm.data_ptr(),
                co.data_ptr(),
                invf.data_ptr(),
                tot,
                int(tm.shape[0]),
                heads,
                ctx.scale,
                _cur_stream(qh),
            ),
            "strata_py_varlen_vit_attn_bwd",
        )
        return dq.to(ctx.in_dtype), dk.to(ctx.in_dtype), dv.to(ctx.in_dtype), None, None, None, None, None


def varlen_vit_attention_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    tile_map: torch.Tensor,
    coords: torch.Tensor,
    inv_freq: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Packed Varlen Bidirectional TC FlashAttn-2 + Fused 2D Axial RoPE (`[TotalTokens, H, 64]`)."""
    return _VarlenVitAttnRopeFn.apply(q, k, v, cu_seqlens, tile_map, coords, inv_freq, scale)


# ---------------------------------------------------------------------------
# 3. Fused ViT Epilogues (Native f32/half LayerNorm, Bias+LayerScale+Philox DropPath+Res, Bias+GELU)
# ---------------------------------------------------------------------------
def _prepare_epilogue_tensor(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return `(x_native, is_half)` matching the GPU target's native half (`f16` sm_75, `bf16` sm_80+)."""
    hd = _tc_half_dtype(x.device)
    if x.dtype == hd:
        return x.contiguous(), 1
    if x.dtype == torch.float32:
        return x.contiguous(), 0
    return x.contiguous().to(hd), 1


class _VitLayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float):  # type: ignore[override]
        xc, is_half = _prepare_epilogue_tensor(x)
        gc = gamma.contiguous().float()
        bc = beta.contiguous().float()
        n, d = int(xc.shape[0]), int(xc.shape[1])
        y = torch.empty_like(xc)
        mean = torch.empty((n,), dtype=torch.float32, device=xc.device)
        rstd = torch.empty((n,), dtype=torch.float32, device=xc.device)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_layernorm_fwd(
                xc.data_ptr(), gc.data_ptr(), bc.data_ptr(), y.data_ptr(),
                mean.data_ptr(), rstd.data_ptr(), n, d, float(eps), is_half, _cur_stream(xc),
            ),
            "strata_py_vit_layernorm_fwd",
        )
        ctx.save_for_backward(xc, gc, mean, rstd)
        ctx.is_half = is_half
        ctx.in_dtype = x.dtype
        return y if y.dtype == x.dtype else y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):  # type: ignore[override]
        xc, gc, mean, rstd = ctx.saved_tensors
        dyc = grad_y.contiguous()
        if dyc.dtype != xc.dtype:
            dyc = dyc.to(xc.dtype)
        n, d = int(xc.shape[0]), int(xc.shape[1])
        dx = torch.empty_like(xc)
        dg = torch.empty_like(gc)
        db = torch.empty_like(gc)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_layernorm_bwd(
                dyc.data_ptr(), xc.data_ptr(), gc.data_ptr(), mean.data_ptr(), rstd.data_ptr(),
                dx.data_ptr(), dg.data_ptr(), db.data_ptr(), n, d, ctx.is_half, _cur_stream(xc),
            ),
            "strata_py_vit_layernorm_bwd",
        )
        return (dx if dx.dtype == ctx.in_dtype else dx.to(ctx.in_dtype)), dg, db, None


def vit_layernorm(
    x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return _VitLayerNormFn.apply(x, gamma, beta, eps)


class _VitLayerScaleDropPathResFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor,
        bias: torch.Tensor | None,
        gamma: torch.Tensor,
        tok_to_sample: torch.Tensor | None,
        drop_prob: float,
        seed_lo: int,
        seed_hi: int,
    ) -> torch.Tensor:
        xc, is_half = _prepare_epilogue_tensor(x)
        rc = residual.contiguous()
        if rc.dtype != xc.dtype:
            rc = rc.to(xc.dtype)
        bc = bias.contiguous().float() if bias is not None else None
        gc = gamma.contiguous().float()
        t2s = tok_to_sample.contiguous().to(torch.int32) if tok_to_sample is not None else None
        n, d = int(xc.shape[0]), int(xc.shape[1])
        out = torch.empty_like(xc)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_layerscale_droppath_res_fwd(
                xc.data_ptr(),
                rc.data_ptr(),
                bc.data_ptr() if bc is not None else 0,
                gc.data_ptr(),
                t2s.data_ptr() if t2s is not None else 0,
                out.data_ptr(),
                n,
                d,
                float(drop_prob),
                int(seed_lo) & 0xFFFFFFFF,
                int(seed_hi) & 0xFFFFFFFF,
                is_half,
                _cur_stream(xc),
            ),
            "strata_py_vit_layerscale_droppath_res_fwd",
        )
        ctx.save_for_backward(xc, gc, *(t for t in (bc, t2s) if t is not None))
        ctx.has_bias = bc is not None
        ctx.has_t2s = t2s is not None
        ctx.drop_prob = float(drop_prob)
        ctx.seed_lo = int(seed_lo) & 0xFFFFFFFF
        ctx.seed_hi = int(seed_hi) & 0xFFFFFFFF
        ctx.is_half = is_half
        ctx.in_dtype = x.dtype
        return out if out.dtype == x.dtype else out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        saved = list(ctx.saved_tensors)
        xc, gc = saved[0], saved[1]
        idx = 2
        bc = saved[idx] if ctx.has_bias else None
        if ctx.has_bias:
            idx += 1
        t2s = saved[idx] if ctx.has_t2s else None
        doc = grad_out.contiguous()
        if doc.dtype != xc.dtype:
            doc = doc.to(xc.dtype)
        n, d = int(xc.shape[0]), int(xc.shape[1])
        dx = torch.empty_like(xc)
        dg = torch.empty_like(gc)
        db = torch.empty_like(bc) if bc is not None else None
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_layerscale_droppath_res_bwd(
                doc.data_ptr(),
                xc.data_ptr(),
                bc.data_ptr() if bc is not None else 0,
                gc.data_ptr(),
                t2s.data_ptr() if t2s is not None else 0,
                dx.data_ptr(),
                dg.data_ptr(),
                db.data_ptr() if db is not None else 0,
                n,
                d,
                ctx.drop_prob,
                ctx.seed_lo,
                ctx.seed_hi,
                ctx.is_half,
                _cur_stream(xc),
            ),
            "strata_py_vit_layerscale_droppath_res_bwd",
        )
        return (dx if dx.dtype == ctx.in_dtype else dx.to(ctx.in_dtype)), grad_out, db, dg, None, None, None, None


def vit_layerscale_droppath_res(
    x: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | None = None,
    tok_to_sample: torch.Tensor | None = None,
    drop_prob: float = 0.0,
    seed_lo: int = 12345,
    seed_hi: int = 67890,
) -> torch.Tensor:
    return _VitLayerScaleDropPathResFn.apply(
        x, residual, bias, gamma, tok_to_sample, drop_prob, seed_lo, seed_hi
    )


class _VitGeluBiasFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, bias: torch.Tensor | None):  # type: ignore[override]
        xc, is_half = _prepare_epilogue_tensor(x)
        bc = bias.contiguous().float() if bias is not None else None
        n, d = int(xc.shape[0]), int(xc.shape[1])
        out = torch.empty_like(xc)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_gelu_bias_fwd(
                xc.data_ptr(), bc.data_ptr() if bc is not None else 0, out.data_ptr(),
                n, d, is_half, _cur_stream(xc),
            ),
            "strata_py_vit_gelu_bias_fwd",
        )
        ctx.save_for_backward(xc, *([bc] if bc is not None else []))
        ctx.has_bias = bc is not None
        ctx.is_half = is_half
        ctx.in_dtype = x.dtype
        return out if out.dtype == x.dtype else out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        saved = ctx.saved_tensors
        xc = saved[0]
        bc = saved[1] if ctx.has_bias else None
        dyc = grad_out.contiguous()
        if dyc.dtype != xc.dtype:
            dyc = dyc.to(xc.dtype)
        n, d = int(xc.shape[0]), int(xc.shape[1])
        dx = torch.empty_like(xc)
        db = torch.empty_like(bc) if bc is not None else None
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_gelu_bias_bwd(
                dyc.data_ptr(), xc.data_ptr(), bc.data_ptr() if bc is not None else 0,
                dx.data_ptr(), db.data_ptr() if db is not None else 0,
                n, d, ctx.is_half, _cur_stream(xc),
            ),
            "strata_py_vit_gelu_bias_bwd",
        )
        return (dx if dx.dtype == ctx.in_dtype else dx.to(ctx.in_dtype)), db


def vit_gelu_bias(x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    return _VitGeluBiasFn.apply(x, bias)


# ---------------------------------------------------------------------------
# 4. Milestone 34 — Fused DINOv3 SSL Loss Engine (65k Proto/Sinkhorn, Gram, KoLeo)
# ---------------------------------------------------------------------------
def build_dino_crop_pairs(
    batch_imgs: int,
    n_global: int = 2,
    n_local: int = 8,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build CSR cross-crop pairing `(pair_off, pair_t, pair_w, row_w)` for DINO `[CLS]` loss.

    Student crops are ordered per image as `[g0..g_{nG-1}, l0..l_{nL-1}]` (`N_s = B*(nG+nL)`).
    Teacher crops are ordered per image as `[g0..g_{nG-1}]` (`N_t = B*nG`).
    Every student crop pairs with every teacher global crop of the same image EXCEPT identical
    global views `(g_i, g_i)`.
    """
    n_crops_per_img = n_global + n_local
    n_s = batch_imgs * n_crops_per_img
    total_pairs = batch_imgs * (n_global * (n_global - 1) + n_local * n_global)
    w_each = 1.0 / max(total_pairs, 1)

    offsets = [0]
    t_list: list[int] = []
    w_list: list[float] = []
    row_w: list[float] = []
    for b in range(batch_imgs):
        t_base = b * n_global
        for c in range(n_crops_per_img):
            rw = 0.0
            for g in range(n_global):
                if c < n_global and c == g:
                    continue
                t_list.append(t_base + g)
                w_list.append(w_each)
                rw += w_each
            offsets.append(len(t_list))
            row_w.append(rw)
    assert len(offsets) == n_s + 1
    return (
        torch.tensor(offsets, dtype=torch.int32, device=device),
        torch.tensor(t_list, dtype=torch.int32, device=device),
        torch.tensor(w_list, dtype=torch.float32, device=device),
        torch.tensor(row_w, dtype=torch.float32, device=device),
    )


def build_ibot_pairs(
    n_masked: int, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 1-to-1 CSR pairing `(pair_off, pair_t, pair_w, row_w)` for iBOT masked patch loss."""
    w = 1.0 / max(n_masked, 1)
    pair_off = torch.arange(0, n_masked + 1, dtype=torch.int32, device=device)
    pair_t = torch.arange(0, n_masked, dtype=torch.int32, device=device)
    pair_w = torch.full((n_masked,), w, dtype=torch.float32, device=device)
    row_w = torch.full((n_masked,), w, dtype=torch.float32, device=device)
    return pair_off, pair_t, pair_w, row_w


def _l2_norm_cuda(
    x: torch.Tensor, want_f32: bool, want_half: bool, want_inv: bool, eps: float
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    xc = x.contiguous().float()
    n, d = int(xc.shape[0]), int(xc.shape[1])
    dev = xc.device
    xf = torch.empty((n, d), dtype=torch.float32, device=dev) if want_f32 else None
    xh = torch.empty((n, d), dtype=_tc_half_dtype(dev), device=dev) if want_half else None
    inv = torch.empty((n,), dtype=torch.float32, device=dev) if want_inv else None
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_l2_norm_rows(
            xc.data_ptr(),
            xf.data_ptr() if xf is not None else 0,
            xh.data_ptr() if xh is not None else 0,
            inv.data_ptr() if inv is not None else 0,
            n,
            d,
            float(eps),
            _cur_stream(xc),
        ),
        "strata_py_l2_norm_rows",
    )
    return xf, xh, inv


def _l2_norm_bwd_cuda(
    dx_hat: torch.Tensor,
    x_or_hat: torch.Tensor,
    inv_norm: torch.Tensor,
    scale: float,
    x_is_raw: bool = False,
    in_place: bool = False,
) -> torch.Tensor:
    n, d = int(x_or_hat.shape[0]), int(x_or_hat.shape[1])
    dx_c = dx_hat.contiguous()
    out = dx_c if in_place else torch.empty((n, d), dtype=torch.float32, device=x_or_hat.device)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_l2_norm_bwd_rows(
            dx_c.data_ptr(),
            x_or_hat.contiguous().data_ptr(),
            inv_norm.contiguous().data_ptr(),
            out.data_ptr(),
            n,
            d,
            float(scale),
            1 if x_is_raw else 0,
            _cur_stream(x_or_hat),
        ),
        "strata_py_l2_norm_bwd_rows",
    )
    return out


class _Dinov3ProtoLossFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x_s: torch.Tensor,
        x_t: torch.Tensor,
        p_s: torch.Tensor,
        p_t: torch.Tensor,
        pair_off: torch.Tensor,
        pair_t: torch.Tensor,
        pair_w: torch.Tensor,
        row_w: torch.Tensor,
        tau_s: float,
        tau_t: float,
        n_sinkhorn: int,
        chunk_size: int,
        eps: float,
        use_tc_half: bool,
    ) -> torch.Tensor:
        if not x_s.is_cuda:
            raise StrataRuntimeError("dinov3_proto_loss requires CUDA tensors")
        dev = x_s.device
        stream = _cur_stream(x_s)
        lib = get_lib()

        n_s, _d = int(x_s.shape[0]), int(x_s.shape[1])
        n_t = int(x_t.shape[0])
        k_tot = int(p_s.shape[0])
        c_max = min(int(chunk_size), k_tot)
        inv_tau_s = 1.0 / float(tau_s)
        inv_tau_t = 1.0 / float(tau_t)
        shift = inv_tau_t
        is_half_i = 1 if use_tc_half else 0
        chunk_dtype = _tc_half_dtype(dev) if use_tc_half else torch.float32

        po_c = pair_off.contiguous().to(torch.int32)
        pt_c = pair_t.contiguous().to(torch.int32)
        pw_c = pair_w.contiguous().float()
        rw_c = row_w.contiguous().float()

        # Zero duplicate FP32 copies when use_tc_half=True (saves 64 MiB at K=65,536!)
        xs_f, xs_h, inv_xs = _l2_norm_cuda(x_s, not use_tc_half, use_tc_half, True, eps)
        xt_f, xt_h, _ = _l2_norm_cuda(x_t.detach(), not use_tc_half, use_tc_half, False, eps)
        ps_f, ps_h, inv_ps = _l2_norm_cuda(p_s, not use_tc_half, use_tc_half, True, eps)
        same_p = p_t.data_ptr() == p_s.data_ptr()
        if same_p:
            pt_f, pt_h = ps_f, ps_h
        else:
            pt_f, pt_h, _ = _l2_norm_cuda(p_t.detach(), not use_tc_half, use_tc_half, False, eps)

        xs_m = xs_h if use_tc_half else xs_f
        xt_m = xt_h if use_tc_half else xt_f
        ps_m = ps_h if use_tc_half else ps_f
        pt_m = pt_h if use_tc_half else pt_f
        assert xs_m is not None and xt_m is not None and ps_m is not None and pt_m is not None

        # Fixed O(N * C) chunk scratch buffers — ZERO [N, 65536] HBM & ZERO copy!
        zs_buf = torch.empty((n_s, c_max), dtype=chunk_dtype, device=dev)
        zt_buf = torch.empty((n_t, c_max), dtype=chunk_dtype, device=dev)
        u_t = torch.ones((n_t,), dtype=torch.float32, device=dev)
        v_k = torch.ones((k_tot,), dtype=torch.float32, device=dev)
        row_sum = torch.empty((n_t,), dtype=torch.float32, device=dev)

        # 1. Exact 3-Iteration Chunked Sinkhorn-Knopp (native half TC mm -> out=zt_v, zero copy!)
        for it in range(int(n_sinkhorn)):
            row_sum.zero_()
            for k0 in range(0, k_tot, c_max):
                clen = min(c_max, k_tot - k0)
                zt_v = zt_buf.view(-1)[: n_t * clen].view(n_t, clen)
                torch.mm(xt_m, pt_m[k0 : k0 + clen].t(), out=zt_v)
                lib.check(
                    lib.cdll.strata_py_sinkhorn_col_and_row_accum(
                        zt_v.data_ptr(),
                        u_t.data_ptr(),
                        v_k.data_ptr(),
                        row_sum.data_ptr(),
                        n_t,
                        clen,
                        k0,
                        k_tot,
                        inv_tau_t,
                        shift,
                        is_half_i,
                        stream,
                    ),
                    "strata_py_sinkhorn_col_and_row_accum",
                )
            row_scale = 1.0 if (it == int(n_sinkhorn) - 1) else (1.0 / max(n_t, 1))
            lib.check(
                lib.cdll.strata_py_sinkhorn_row_norm(
                    row_sum.data_ptr(), u_t.data_ptr(), n_t, float(row_scale), stream
                ),
                "strata_py_sinkhorn_row_norm",
            )

        # 2. Chunked Student Online-LSE + Cross-Entropy Dot Accumulation
        m_s = torch.full((n_s,), -1e30, dtype=torch.float32, device=dev)
        l_s = torch.zeros((n_s,), dtype=torch.float32, device=dev)
        dot_sum = torch.zeros((1,), dtype=torch.float32, device=dev)
        lse_s = torch.empty((n_s,), dtype=torch.float32, device=dev)
        loss_out = torch.empty((1,), dtype=torch.float32, device=dev)

        for k0 in range(0, k_tot, c_max):
            clen = min(c_max, k_tot - k0)
            zs_v = zs_buf.view(-1)[: n_s * clen].view(n_s, clen)
            zt_v = zt_buf.view(-1)[: n_t * clen].view(n_t, clen)
            torch.mm(xs_m, ps_m[k0 : k0 + clen].t(), out=zs_v)
            torch.mm(xt_m, pt_m[k0 : k0 + clen].t(), out=zt_v)
            lib.check(
                lib.cdll.strata_py_dinov3_proto_fwd_chunk(
                    zs_v.data_ptr(),
                    zt_v.data_ptr(),
                    u_t.data_ptr(),
                    v_k.data_ptr(),
                    po_c.data_ptr(),
                    pt_c.data_ptr(),
                    pw_c.data_ptr(),
                    m_s.data_ptr(),
                    l_s.data_ptr(),
                    dot_sum.data_ptr(),
                    n_s,
                    clen,
                    k0,
                    inv_tau_s,
                    inv_tau_t,
                    shift,
                    is_half_i,
                    stream,
                ),
                "strata_py_dinov3_proto_fwd_chunk",
            )

        lib.check(
            lib.cdll.strata_py_dinov3_proto_finalize_loss(
                m_s.data_ptr(),
                l_s.data_ptr(),
                rw_c.data_ptr(),
                dot_sum.data_ptr(),
                lse_s.data_ptr(),
                loss_out.data_ptr(),
                n_s,
                stream,
            ),
            "strata_py_dinov3_proto_finalize_loss",
        )

        # Save raw x_s/p_s (already in VRAM — 0 extra bytes!) + compact half mats & O(N+K) Sinkhorn
        assert inv_xs is not None and inv_ps is not None
        ctx.save_for_backward(
            x_s, p_s, xs_m, inv_xs, ps_m, inv_ps, xt_m, pt_m, u_t, v_k, lse_s, po_c, pt_c, pw_c, rw_c
        )
        ctx.inv_tau_s = inv_tau_s
        ctx.inv_tau_t = inv_tau_t
        ctx.shift = shift
        ctx.chunk_size = c_max
        ctx.use_tc_half = use_tc_half
        ctx.xs_dtype = x_s.dtype
        ctx.ps_dtype = p_s.dtype
        return loss_out.squeeze(0)

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):  # type: ignore[override]
        x_s, p_s, xs_m, inv_xs, ps_m, inv_ps, xt_m, pt_m, u_t, v_k, lse_s, po_c, pt_c, pw_c, rw_c = (
            ctx.saved_tensors
        )
        dev = xs_m.device
        stream = _cur_stream(xs_m)
        lib = get_lib()
        n_s, d = int(xs_m.shape[0]), int(xs_m.shape[1])
        n_t = int(xt_m.shape[0])
        k_tot = int(ps_m.shape[0])
        c_max = ctx.chunk_size
        gl_t = grad_loss.contiguous().float()
        use_tc = bool(ctx.use_tc_half)
        is_half_i = 1 if use_tc else 0
        chunk_dtype = _tc_half_dtype(dev) if use_tc else torch.float32

        # Zero-host-sync GPU grad_loss pointer + analytical FP16 boost (100% CUDA-Graph safe!)
        boost = min(64.0 * max(n_s, 1) / max(ctx.inv_tau_s, 1.0), 65536.0) if use_tc else 1.0
        inv_boost = 1.0 / boost

        dxs_hat = torch.zeros((n_s, d), dtype=torch.float32, device=dev)
        dps_hat = torch.empty((k_tot, d), dtype=torch.float32, device=dev)
        zs_buf = torch.empty((n_s, c_max), dtype=chunk_dtype, device=dev)
        zt_buf = torch.empty((n_t, c_max), dtype=chunk_dtype, device=dev)
        tmp_dxs_h = torch.empty((n_s, d), dtype=chunk_dtype, device=dev) if use_tc else None
        tmp_dps_h = torch.empty((c_max, d), dtype=chunk_dtype, device=dev) if use_tc else None

        for k0 in range(0, k_tot, c_max):
            clen = min(c_max, k_tot - k0)
            zs_v = zs_buf.view(-1)[: n_s * clen].view(n_s, clen)
            zt_v = zt_buf.view(-1)[: n_t * clen].view(n_t, clen)
            torch.mm(xs_m, ps_m[k0 : k0 + clen].t(), out=zs_v)
            torch.mm(xt_m, pt_m[k0 : k0 + clen].t(), out=zt_v)
            lib.check(
                lib.cdll.strata_py_dinov3_proto_bwd_chunk(
                    zs_v.data_ptr(),
                    zt_v.data_ptr(),
                    u_t.data_ptr(),
                    v_k.data_ptr(),
                    po_c.data_ptr(),
                    pt_c.data_ptr(),
                    pw_c.data_ptr(),
                    rw_c.data_ptr(),
                    lse_s.data_ptr(),
                    n_s,
                    clen,
                    k0,
                    ctx.inv_tau_s,
                    ctx.inv_tau_t,
                    ctx.shift,
                    gl_t.data_ptr(),
                    float(boost),
                    is_half_i,
                    stream,
                ),
                "strata_py_dinov3_proto_bwd_chunk",
            )
            if use_tc:
                assert tmp_dxs_h is not None and tmp_dps_h is not None
                torch.mm(zs_v, ps_m[k0 : k0 + clen], out=tmp_dxs_h)
                dxs_hat.add_(tmp_dxs_h, alpha=inv_boost)
                dps_h_v = tmp_dps_h[:clen]
                torch.mm(zs_v.t(), xs_m, out=dps_h_v)
                dps_hat[k0 : k0 + clen].copy_(dps_h_v).mul_(inv_boost)
            else:
                dxs_hat.addmm_(zs_v, ps_m[k0 : k0 + clen])
                torch.mm(zs_v.t(), xs_m, out=dps_hat[k0 : k0 + clen])

        # In-place L2 Jacobian using raw x_s / p_s (ZERO extra 64 MiB copy!)
        dxs = _l2_norm_bwd_cuda(
            dxs_hat, x_s.contiguous().float() if use_tc else xs_m, inv_xs, 1.0,
            x_is_raw=use_tc, in_place=True,
        ).to(ctx.xs_dtype)
        dps = _l2_norm_bwd_cuda(
            dps_hat, p_s.contiguous().float() if use_tc else ps_m, inv_ps, 1.0,
            x_is_raw=use_tc, in_place=True,
        ).to(ctx.ps_dtype)
        return (
            dxs,
            None,
            dps,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def dinov3_proto_loss(
    x_student: torch.Tensor,
    x_teacher: torch.Tensor,
    p_student: torch.Tensor,
    p_teacher: torch.Tensor | None = None,
    pair_off: torch.Tensor | None = None,
    pair_t: torch.Tensor | None = None,
    pair_w: torch.Tensor | None = None,
    row_w: torch.Tensor | None = None,
    tau_s: float = 0.1,
    tau_t: float = 0.04,
    n_sinkhorn: int = 3,
    chunk_size: int = 2048,
    eps: float = 1e-6,
    use_tc_half: bool = False,
) -> torch.Tensor:
    """Zero-materialization chunked 65k-prototype DINO/iBOT loss + 3-iter Sinkhorn-Knopp."""
    pt = p_student.detach() if p_teacher is None else p_teacher
    if pair_off is None or pair_t is None or pair_w is None or row_w is None:
        if x_student.shape[0] != x_teacher.shape[0]:
            raise StrataRuntimeError(
                "pair_off/pair_t/pair_w/row_w required when x_student.shape[0] != x_teacher.shape[0]"
            )
        pair_off, pair_t, pair_w, row_w = build_ibot_pairs(int(x_student.shape[0]), x_student.device)
    return _Dinov3ProtoLossFn.apply(
        x_student,
        x_teacher,
        p_student,
        pt,
        pair_off,
        pair_t,
        pair_w,
        row_w,
        float(tau_s),
        float(tau_t),
        int(n_sinkhorn),
        int(chunk_size),
        float(eps),
        bool(use_tc_half),
    )


class _GramAnchoringLossFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x_student: torch.Tensor,
        x_gram_teacher: torch.Tensor,
        clamp_pos: bool,
        eps: float,
    ) -> torch.Tensor:
        if not x_student.is_cuda:
            raise StrataRuntimeError("gram_anchoring_loss requires CUDA tensors")
        b, n, d = int(x_student.shape[0]), int(x_student.shape[1]), int(x_student.shape[2])
        dev = x_student.device
        need_grad = bool(ctx.needs_input_grad[0])

        # ZERO xs_f allocation (48 MiB saved at 512px!) — x_is_raw=True reuses x_student directly!
        xs_flat = x_student.contiguous().float().view(b * n, d)
        _, xs_h, inv_s = _l2_norm_cuda(xs_flat, False, True, need_grad, eps)
        _, xg_h, _ = _l2_norm_cuda(x_gram_teacher.detach().reshape(b * n, d), False, True, False, eps)
        assert xs_h is not None and xg_h is not None

        dx_hat = (
            torch.empty((b * n, d), dtype=torch.float32, device=dev)
            if need_grad
            else torch.empty((1,), dtype=torch.float32, device=dev)
        )
        loss_sq_sum = torch.empty((1,), dtype=torch.float32, device=dev)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_gram_anchoring_tc_fwd_bwd(
                xs_h.data_ptr(),
                xg_h.data_ptr(),
                dx_hat.data_ptr(),
                loss_sq_sum.data_ptr(),
                b,
                n,
                d,
                1 if clamp_pos else 0,
                1 if need_grad else 0,
                _cur_stream(x_student),
            ),
            "strata_py_gram_anchoring_tc_fwd_bwd",
        )
        del xs_h, xg_h
        denom = float(b * n * n)
        loss = loss_sq_sum.squeeze(0) / denom
        if need_grad:
            assert inv_s is not None
            # In-place L2 Jacobian (another 48 MiB saved at 512px -> total 96 MiB = 4.0x less VRAM!)
            dx_s = (
                _l2_norm_bwd_cuda(dx_hat, xs_flat, inv_s, 4.0 / denom, x_is_raw=True, in_place=True)
                .view(b, n, d)
                .to(x_student.dtype)
            )
            ctx.save_for_backward(dx_s)
        else:
            ctx.save_for_backward(torch.empty((0,), device=dev))
        return loss

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):  # type: ignore[override]
        (dx_s,) = ctx.saved_tensors
        return dx_s * grad_loss.to(dx_s.dtype), None, None, None


def gram_anchoring_loss(
    x_student: torch.Tensor,
    x_gram_teacher: torch.Tensor,
    clamp_pos: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Zero-materialization 64x64 Tiled Tensor Core DINOv3 Gram Anchoring loss (`O(B*N*D)` HBM)."""
    return _GramAnchoringLossFn.apply(x_student, x_gram_teacher, bool(clamp_pos), float(eps))


class _KoLeoLossFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:  # type: ignore[override]
        if not x.is_cuda:
            raise StrataRuntimeError("koleo_loss requires CUDA tensors")
        n, d = int(x.shape[0]), int(x.shape[1])
        dev = x.device
        need_grad = bool(ctx.needs_input_grad[0])
        x_hat, _, inv_n = _l2_norm_cuda(x, True, False, need_grad, 1e-6)
        assert x_hat is not None
        dx_hat = (
            torch.empty((n, d), dtype=torch.float32, device=dev)
            if need_grad
            else torch.empty((1,), dtype=torch.float32, device=dev)
        )
        loss_out = torch.empty((1,), dtype=torch.float32, device=dev)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_koleo_fwd_bwd(
                x_hat.data_ptr(),
                dx_hat.data_ptr(),
                loss_out.data_ptr(),
                n,
                d,
                float(eps),
                1 if need_grad else 0,
                _cur_stream(x),
            ),
            "strata_py_koleo_fwd_bwd",
        )
        if need_grad:
            assert inv_n is not None
            dx = _l2_norm_bwd_cuda(dx_hat, x_hat, inv_n, 1.0, x_is_raw=False, in_place=True).to(x.dtype)
            ctx.save_for_backward(dx)
        else:
            ctx.save_for_backward(torch.empty((0,), device=dev))
        return loss_out.squeeze(0)

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):  # type: ignore[override]
        (dx,) = ctx.saved_tensors
        return dx * grad_loss.to(dx.dtype), None


def koleo_loss(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Fused Warp-Shuffle KoLeo uniformity regularizer (`O(N*D)` HBM, zero `[N, N]` matrix)."""
    return _KoLeoLossFn.apply(x, float(eps))
