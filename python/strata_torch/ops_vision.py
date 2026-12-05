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
# 3. Fused ViT Epilogues (LayerNorm, Bias+LayerScale+Philox DropPath+Residual, Bias+GELU)
# ---------------------------------------------------------------------------
class _VitLayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float):  # type: ignore[override]
        xc = x.contiguous().float()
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
                mean.data_ptr(), rstd.data_ptr(), n, d, float(eps), _cur_stream(xc),
            ),
            "strata_py_vit_layernorm_fwd",
        )
        ctx.save_for_backward(xc, gc, mean, rstd)
        ctx.in_dtype = x.dtype
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):  # type: ignore[override]
        xc, gc, mean, rstd = ctx.saved_tensors
        dyc = grad_y.contiguous().float()
        n, d = int(xc.shape[0]), int(xc.shape[1])
        dx = torch.empty_like(xc)
        dg = torch.empty_like(gc)
        db = torch.empty_like(gc)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_layernorm_bwd(
                dyc.data_ptr(), xc.data_ptr(), gc.data_ptr(), mean.data_ptr(), rstd.data_ptr(),
                dx.data_ptr(), dg.data_ptr(), db.data_ptr(), n, d, _cur_stream(xc),
            ),
            "strata_py_vit_layernorm_bwd",
        )
        return dx.to(ctx.in_dtype), dg, db, None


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
        xc = x.contiguous().float()
        rc = residual.contiguous().float()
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
        ctx.in_dtype = x.dtype
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        saved = list(ctx.saved_tensors)
        xc, gc = saved[0], saved[1]
        idx = 2
        bc = saved[idx] if ctx.has_bias else None
        if ctx.has_bias:
            idx += 1
        t2s = saved[idx] if ctx.has_t2s else None
        doc = grad_out.contiguous().float()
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
                _cur_stream(xc),
            ),
            "strata_py_vit_layerscale_droppath_res_bwd",
        )
        return dx.to(ctx.in_dtype), grad_out, db, dg, None, None, None, None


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
        xc = x.contiguous().float()
        bc = bias.contiguous().float() if bias is not None else None
        n, d = int(xc.shape[0]), int(xc.shape[1])
        out = torch.empty_like(xc)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_gelu_bias_fwd(
                xc.data_ptr(), bc.data_ptr() if bc is not None else 0, out.data_ptr(), n, d, _cur_stream(xc)
            ),
            "strata_py_vit_gelu_bias_fwd",
        )
        ctx.save_for_backward(xc, *([bc] if bc is not None else []))
        ctx.has_bias = bc is not None
        ctx.in_dtype = x.dtype
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        saved = ctx.saved_tensors
        xc = saved[0]
        bc = saved[1] if ctx.has_bias else None
        dyc = grad_out.contiguous().float()
        n, d = int(xc.shape[0]), int(xc.shape[1])
        dx = torch.empty_like(xc)
        db = torch.empty_like(bc) if bc is not None else None
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_gelu_bias_bwd(
                dyc.data_ptr(), xc.data_ptr(), bc.data_ptr() if bc is not None else 0,
                dx.data_ptr(), db.data_ptr() if db is not None else 0, n, d, _cur_stream(xc),
            ),
            "strata_py_vit_gelu_bias_bwd",
        )
        return dx.to(ctx.in_dtype), db


def vit_gelu_bias(x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    return _VitGeluBiasFn.apply(x, bias)
