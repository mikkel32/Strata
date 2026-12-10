"""Milestone 33+ — PyTorch `torch.library.custom_op` & Autograd Wrappers for Strata 7.0 Vision Kernels:
- `vision_multicrop_patchify`: Single-kernel zero-HBM GPU multi-crop aug + TC patchify + iBOT mask.
- `varlen_vit_attention_rope`: Packed varlen block-diagonal bidirectional TC FlashAttn-2 + 2D Axial RoPE.
- `vit_layernorm`: Fused warp-shuffle LayerNorm.
- `vit_layerscale_droppath_res`: Single-pass Bias + LayerScale + Philox DropPath + Residual Add.
- `vit_gelu_bias`: Fused Bias + GELU (tanh-approx).
"""

from __future__ import annotations

import ctypes
import math

import torch

from ._ffi import StrataRuntimeError, get_lib


def _cur_stream(t: torch.Tensor) -> int:
    return int(torch.cuda.current_stream(t.device).cuda_stream)


def _tc_half_dtype(device: torch.device) -> torch.dtype:
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def build_varlen_tile_map(
    cu_seqlens: torch.Tensor, tile_size: int = 64, lpt_sort: bool = True
) -> torch.Tensor:
    """Build zero-waste `[N_tiles, 2]` `(crop_idx, tile_in_crop)` map on `cu_seqlens.device`.

    When `lpt_sort=True` (FA4 default), orders crops by descending sequence length (Longest
    Processing Time First) so long global crops dispatch first and short local crops fill SM tails!
    """
    lens = (cu_seqlens[1:] - cu_seqlens[:-1]).cpu().tolist()
    order = list(enumerate(lens))
    if lpt_sort:
        order.sort(key=lambda pair: (-int(pair[1]), pair[0]))
    pairs: list[tuple[int, int]] = []
    for c_idx, slen in order:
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


def build_2d_rope_inv_freq(
    head_dim: int = 64, base: float = 100.0, device: torch.device | None = None
) -> torch.Tensor:
    """Build `[head_dim // 4]` inverse angular frequencies for 2D Axial RoPE (`D in {64,80,96,128}`)."""
    if head_dim not in (64, 80, 96, 128):
        raise StrataRuntimeError(
            f"2D Axial RoPE requires head_dim in {{64, 80, 96, 128}}, got {head_dim}"
        )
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
# 2. M33/M38 FA4 Varlen Block-Diagonal Bidirectional TC Attn + 2D Axial RoPE
#    Universal D in {64, 80, 96, 128} + Zero-Copy Packed-QKV Stride!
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
        bwd_tile_map: torch.Tensor | None,
    ) -> torch.Tensor:
        if not q.is_cuda:
            raise StrataRuntimeError("varlen_vit_attention_rope requires CUDA tensors")
        dev = q.device
        hdtype = _tc_half_dtype(dev)
        qh = q if (q.dtype == hdtype and q.is_contiguous()) else q.contiguous().to(hdtype)
        kh = k if (k.dtype == hdtype and k.is_contiguous()) else k.contiguous().to(hdtype)
        vh = v if (v.dtype == hdtype and v.is_contiguous()) else v.contiguous().to(hdtype)
        cu = cu_seqlens if (cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous()) else cu_seqlens.contiguous().to(torch.int32)
        tm = tile_map if (tile_map.dtype == torch.int32 and tile_map.is_contiguous()) else tile_map.contiguous().to(torch.int32)
        co = coords if (coords.dtype == torch.float32 and coords.is_contiguous()) else coords.contiguous().float()
        invf = inv_freq if (inv_freq.dtype == torch.float32 and inv_freq.is_contiguous()) else inv_freq.contiguous().float()
        tot, heads, d_head = int(qh.shape[0]), int(qh.shape[1]), int(qh.shape[2])
        if d_head not in (64, 80, 96, 128):
            raise StrataRuntimeError(
                f"varlen_vit_attention_rope requires head_dim in {{64, 80, 96, 128}}, got {d_head}"
            )
        sc = float(scale) if scale is not None else (1.0 / math.sqrt(d_head))
        out = torch.empty_like(qh)
        lse = torch.empty((tot, heads), dtype=torch.float32, device=dev)

        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_varlen_vit_attn_v2_fwd(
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
                d_head,
                heads * d_head,
                sc,
                _cur_stream(qh),
            ),
            "strata_py_varlen_vit_attn_v2_fwd",
        )
        if d_head == 64:
            btm = tm
        elif bwd_tile_map is not None:
            btm = bwd_tile_map.contiguous().to(torch.int32)
        else:
            btm = build_varlen_tile_map(cu, tile_size=32, lpt_sort=True)
        ctx.save_for_backward(qh, kh, vh, out, lse, cu, btm, co, invf)
        ctx.scale = sc
        ctx.d_head = d_head
        ctx.in_dtype = q.dtype
        return out if out.dtype == q.dtype else out.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        qh, kh, vh, out, lse, cu, btm, co, invf = ctx.saved_tensors
        dev = qh.device
        doh = grad_out if (grad_out.dtype == qh.dtype and grad_out.is_contiguous()) else grad_out.contiguous().to(qh.dtype)
        tot, heads, d_head = int(qh.shape[0]), int(qh.shape[1]), int(ctx.d_head)
        drow = torch.empty((tot, heads), dtype=torch.float32, device=dev)
        dq_f32 = torch.empty((tot, heads, d_head), dtype=torch.float32, device=dev)
        dq_is_half = 1 if ctx.in_dtype == qh.dtype else 0
        dq_out = torch.empty_like(qh) if dq_is_half else dq_f32
        dk = torch.empty_like(kh)
        dv = torch.empty_like(vh)

        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_varlen_vit_attn_v2_bwd(
                qh.data_ptr(),
                kh.data_ptr(),
                vh.data_ptr(),
                out.data_ptr(),
                doh.data_ptr(),
                lse.data_ptr(),
                drow.data_ptr(),
                dq_f32.data_ptr(),
                dq_out.data_ptr(),
                dk.data_ptr(),
                dv.data_ptr(),
                cu.data_ptr(),
                btm.data_ptr(),
                co.data_ptr(),
                invf.data_ptr(),
                tot,
                int(btm.shape[0]),
                heads,
                d_head,
                heads * d_head,
                dq_is_half,
                ctx.scale,
                _cur_stream(qh),
            ),
            "strata_py_varlen_vit_attn_v2_bwd",
        )
        return (
            dq_out if dq_out.dtype == ctx.in_dtype else dq_out.to(ctx.in_dtype),
            dk if dk.dtype == ctx.in_dtype else dk.to(ctx.in_dtype),
            dv if dv.dtype == ctx.in_dtype else dv.to(ctx.in_dtype),
            None,
            None,
            None,
            None,
            None,
            None,
        )


def varlen_vit_attention_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    tile_map: torch.Tensor,
    coords: torch.Tensor,
    inv_freq: torch.Tensor,
    scale: float | None = None,
    bwd_tile_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """FA4 Packed Varlen Bidirectional TC Attn + 2D Axial RoPE (`[Tot, H, D]`, `D in {64,80,96,128}`)."""
    return _VarlenVitAttnRopeFn.apply(
        q, k, v, cu_seqlens, tile_map, coords, inv_freq, scale, bwd_tile_map
    )


class _VarlenVitQkvAttnRopeFn(torch.autograd.Function):
    """M38 Zero-Copy Packed-QKV FA4 Varlen Attention (`[Tot, 3, H, D]` -> `[Tot, H, D]`, 0 copies!)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        qkv: torch.Tensor,
        cu_seqlens: torch.Tensor,
        tile_map: torch.Tensor,
        coords: torch.Tensor,
        inv_freq: torch.Tensor,
        scale: float | None,
        bwd_tile_map: torch.Tensor | None,
    ) -> torch.Tensor:
        if not qkv.is_cuda:
            raise StrataRuntimeError("varlen_vit_qkv_attention_rope requires CUDA tensors")
        dev = qkv.device
        hdtype = _tc_half_dtype(dev)
        qkv_h = qkv if (qkv.dtype == hdtype and qkv.is_contiguous()) else qkv.contiguous().to(hdtype)
        tot, three, heads, d_head = (
            int(qkv_h.shape[0]),
            int(qkv_h.shape[1]),
            int(qkv_h.shape[2]),
            int(qkv_h.shape[3]),
        )
        if three != 3:
            raise StrataRuntimeError(f"expected packed QKV shape [Tot, 3, H, D], got {tuple(qkv_h.shape)}")
        if d_head not in (64, 80, 96, 128):
            raise StrataRuntimeError(
                f"varlen_vit_qkv_attention_rope requires head_dim in {{64, 80, 96, 128}}, got {d_head}"
            )
        cu = cu_seqlens if (cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous()) else cu_seqlens.contiguous().to(torch.int32)
        tm = tile_map if (tile_map.dtype == torch.int32 and tile_map.is_contiguous()) else tile_map.contiguous().to(torch.int32)
        co = coords if (coords.dtype == torch.float32 and coords.is_contiguous()) else coords.contiguous().float()
        invf = inv_freq if (inv_freq.dtype == torch.float32 and inv_freq.is_contiguous()) else inv_freq.contiguous().float()
        sc = float(scale) if scale is not None else (1.0 / math.sqrt(d_head))
        out = torch.empty((tot, heads, d_head), dtype=hdtype, device=dev)
        lse = torch.empty((tot, heads), dtype=torch.float32, device=dev)

        base_ptr = qkv_h.data_ptr()
        hd_bytes = heads * d_head * 2
        row_stride_elems = 3 * heads * d_head

        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_varlen_vit_attn_v2_fwd(
                base_ptr,
                base_ptr + hd_bytes,
                base_ptr + 2 * hd_bytes,
                out.data_ptr(),
                lse.data_ptr(),
                cu.data_ptr(),
                tm.data_ptr(),
                co.data_ptr(),
                invf.data_ptr(),
                int(tm.shape[0]),
                heads,
                d_head,
                row_stride_elems,
                sc,
                _cur_stream(qkv_h),
            ),
            "strata_py_varlen_vit_attn_v2_fwd",
        )
        if d_head == 64:
            btm = tm
        elif bwd_tile_map is not None:
            btm = bwd_tile_map.contiguous().to(torch.int32)
        else:
            btm = build_varlen_tile_map(cu, tile_size=32, lpt_sort=True)
        ctx.save_for_backward(qkv_h, out, lse, cu, btm, co, invf)
        ctx.scale = sc
        ctx.in_dtype = qkv.dtype
        return out if out.dtype == qkv.dtype else out.to(qkv.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        qkv_h, out, lse, cu, btm, co, invf = ctx.saved_tensors
        dev = qkv_h.device
        tot, _three, heads, d_head = (
            int(qkv_h.shape[0]),
            int(qkv_h.shape[1]),
            int(qkv_h.shape[2]),
            int(qkv_h.shape[3]),
        )
        doh = grad_out if (grad_out.dtype == qkv_h.dtype and grad_out.is_contiguous()) else grad_out.contiguous().to(qkv_h.dtype)
        drow = torch.empty((tot, heads), dtype=torch.float32, device=dev)
        dq_f32 = torch.empty((tot, heads, d_head), dtype=torch.float32, device=dev)
        dqkv = torch.empty_like(qkv_h)

        base_ptr = qkv_h.data_ptr()
        dbase_ptr = dqkv.data_ptr()
        hd_bytes = heads * d_head * 2
        row_stride_elems = 3 * heads * d_head

        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_varlen_vit_attn_v2_bwd(
                base_ptr,
                base_ptr + hd_bytes,
                base_ptr + 2 * hd_bytes,
                out.data_ptr(),
                doh.data_ptr(),
                lse.data_ptr(),
                drow.data_ptr(),
                dq_f32.data_ptr(),
                dbase_ptr,
                dbase_ptr + hd_bytes,
                dbase_ptr + 2 * hd_bytes,
                cu.data_ptr(),
                btm.data_ptr(),
                co.data_ptr(),
                invf.data_ptr(),
                tot,
                int(btm.shape[0]),
                heads,
                d_head,
                row_stride_elems,
                1,
                ctx.scale,
                _cur_stream(qkv_h),
            ),
            "strata_py_varlen_vit_attn_v2_bwd",
        )
        return (
            dqkv if dqkv.dtype == ctx.in_dtype else dqkv.to(ctx.in_dtype),
            None,
            None,
            None,
            None,
            None,
            None,
        )


def varlen_vit_qkv_attention_rope(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    tile_map: torch.Tensor,
    coords: torch.Tensor,
    inv_freq: torch.Tensor,
    scale: float | None = None,
    bwd_tile_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-copy packed `[Tot, 3, H, D]` FA4 Varlen TC Attn + 2D Axial RoPE (`D in {64,80,96,128}`)."""
    return _VarlenVitQkvAttnRopeFn.apply(
        qkv, cu_seqlens, tile_map, coords, inv_freq, scale, bwd_tile_map
    )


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
# 3b. Milestone 38 — Cross-Op Super-Fused ViT & Transformer Block Ops
# ---------------------------------------------------------------------------
class _VitLsDpResLnFn(torch.autograd.Function):
    """Single-pass fused `Bias + LayerScale + Philox DropPath + Residual + LayerNorm`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        a: torch.Tensor,
        x: torch.Tensor,
        bias: torch.Tensor | None,
        ls: torch.Tensor,
        ln_w: torch.Tensor,
        ln_b: torch.Tensor,
        tok_to_sample: torch.Tensor | None,
        drop_prob: float,
        seed_lo: int,
        seed_hi: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ac, is_half = _prepare_epilogue_tensor(a)
        xc = x if (x.dtype == ac.dtype and x.is_contiguous()) else x.contiguous().to(ac.dtype)
        bc = bias.contiguous().float() if bias is not None else None
        lsc = ls.contiguous().float()
        lnwc = ln_w.contiguous().float()
        lnbc = ln_b.contiguous().float()
        t2s = tok_to_sample.contiguous().to(torch.int32) if tok_to_sample is not None else None
        n, d = int(ac.shape[0]), int(ac.shape[1])
        res_out = torch.empty_like(ac)
        ln_out = torch.empty_like(ac)
        mean = torch.empty((n,), dtype=torch.float32, device=ac.device)
        rstd = torch.empty((n,), dtype=torch.float32, device=ac.device)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_ls_dp_res_ln_fwd(
                ac.data_ptr(),
                xc.data_ptr(),
                bc.data_ptr() if bc is not None else 0,
                lsc.data_ptr(),
                lnwc.data_ptr(),
                lnbc.data_ptr(),
                t2s.data_ptr() if t2s is not None else 0,
                res_out.data_ptr(),
                ln_out.data_ptr(),
                mean.data_ptr(),
                rstd.data_ptr(),
                n,
                d,
                float(drop_prob),
                int(seed_lo) & 0xFFFFFFFF,
                int(seed_hi) & 0xFFFFFFFF,
                float(eps),
                is_half,
                _cur_stream(ac),
            ),
            "strata_py_vit_ls_dp_res_ln_fwd",
        )
        saved = [ac, res_out, lsc, lnwc, mean, rstd]
        if bc is not None:
            saved.append(bc)
        if t2s is not None:
            saved.append(t2s)
        ctx.save_for_backward(*saved)
        ctx.has_bias = bc is not None
        ctx.has_t2s = t2s is not None
        ctx.drop_prob = float(drop_prob)
        ctx.seed_lo = int(seed_lo) & 0xFFFFFFFF
        ctx.seed_hi = int(seed_hi) & 0xFFFFFFFF
        ctx.is_half = is_half
        ctx.in_dtype = a.dtype
        return (
            res_out if res_out.dtype == a.dtype else res_out.to(a.dtype),
            ln_out if ln_out.dtype == a.dtype else ln_out.to(a.dtype),
        )

    @staticmethod
    def backward(ctx, grad_res: torch.Tensor | None, grad_ln: torch.Tensor | None):  # type: ignore[override]
        saved = ctx.saved_tensors
        ac, res_out, lsc, lnwc, mean, rstd = saved[:6]
        idx = 6
        bc = saved[idx] if ctx.has_bias else None
        if ctx.has_bias:
            idx += 1
        t2s = saved[idx] if ctx.has_t2s else None
        n, d = int(ac.shape[0]), int(ac.shape[1])

        if grad_ln is None:
            dln = torch.zeros_like(ac)
        else:
            dln = grad_ln if (grad_ln.dtype == ac.dtype and grad_ln.is_contiguous()) else grad_ln.contiguous().to(ac.dtype)
        dres = None
        if grad_res is not None:
            dres = grad_res if (grad_res.dtype == ac.dtype and grad_res.is_contiguous()) else grad_res.contiguous().to(ac.dtype)

        da = torch.empty_like(ac)
        dx = torch.empty_like(ac)
        dls = torch.empty_like(lsc)
        db = torch.empty_like(bc) if bc is not None else None
        dlnw = torch.empty_like(lnwc)
        dlnb = torch.empty_like(lnwc)

        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_ls_dp_res_ln_bwd(
                dln.data_ptr(),
                dres.data_ptr() if dres is not None else 0,
                ac.data_ptr(),
                res_out.data_ptr(),
                bc.data_ptr() if bc is not None else 0,
                lsc.data_ptr(),
                lnwc.data_ptr(),
                mean.data_ptr(),
                rstd.data_ptr(),
                t2s.data_ptr() if t2s is not None else 0,
                da.data_ptr(),
                dx.data_ptr(),
                dls.data_ptr(),
                db.data_ptr() if db is not None else 0,
                dlnw.data_ptr(),
                dlnb.data_ptr(),
                n,
                d,
                ctx.drop_prob,
                ctx.seed_lo,
                ctx.seed_hi,
                ctx.is_half,
                _cur_stream(ac),
            ),
            "strata_py_vit_ls_dp_res_ln_bwd",
        )
        return (
            da if da.dtype == ctx.in_dtype else da.to(ctx.in_dtype),
            dx if dx.dtype == ctx.in_dtype else dx.to(ctx.in_dtype),
            db,
            dls,
            dlnw,
            dlnb,
            None,
            None,
            None,
            None,
            None,
        )


def vit_ls_dp_res_ln(
    a: torch.Tensor,
    x: torch.Tensor,
    ls: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    tok_to_sample: torch.Tensor | None = None,
    drop_prob: float = 0.0,
    seed_lo: int = 12345,
    seed_hi: int = 67890,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused `Bias + LayerScale + DropPath + Residual + LayerNorm` -> `(res_out, ln_out)`."""
    return _VitLsDpResLnFn.apply(
        a, x, bias, ls, ln_w, ln_b, tok_to_sample, drop_prob, seed_lo, seed_hi, eps
    )


# Global lightweight op-level activation capture hooks (so continual learning / GPM
# covariance collection sees activations even inside fused Strata ops like `mirrored_linear`
# and `convnext_dwconv7` that bypass `nn.Module.register_forward_pre_hook`).
_FUSED_ACTIVATION_HOOKS: list = []


def register_fused_activation_hook(fn) -> object:
    """Register a callback `fn(weight_param, x_input, op_kind)` fired inside Strata fused ops.

    Returns a removable handle with `.remove()`. Zero overhead when no hooks are registered.
    """
    _FUSED_ACTIVATION_HOOKS.append(fn)

    class _Handle:
        def remove(self) -> None:
            try:
                _FUSED_ACTIVATION_HOOKS.remove(fn)
            except ValueError:
                pass

    return _Handle()


def _notify_fused_activation(weight: torch.Tensor, x: torch.Tensor, op_kind: str) -> None:
    if not _FUSED_ACTIVATION_HOOKS:
        return
    for hook in tuple(_FUSED_ACTIVATION_HOOKS):
        hook(weight, x, op_kind)


class _MirroredLinearFn(torch.autograd.Function):
    """M43 Zero-Weight-Cast TC Linear using a pre-mirrored FP16/BF16 weight tensor updated by AdamW+EMA.

    Forward and backward `dX` read `w_half` directly (eliminating 2 full FP32->FP16 weight casts
    per linear layer per step!), while returning exact FP32-accumulated `dw` to `w_f32`.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        w_f32: torch.Tensor,
        w_half: torch.Tensor | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if _FUSED_ACTIVATION_HOOKS:
            _notify_fused_activation(w_f32, x, "linear")
        dev = x.device
        hdtype = _tc_half_dtype(dev)
        xh = x if (x.dtype == hdtype and x.is_contiguous()) else x.contiguous().to(hdtype)
        wh = (
            w_half
            if (w_half is not None and w_half.dtype == hdtype and w_half.is_contiguous())
            else (w_f32 if (w_f32.dtype == hdtype and w_f32.is_contiguous()) else w_f32.contiguous().to(hdtype))
        )
        if bias is not None:
            bh = bias if (bias.dtype == hdtype and bias.is_contiguous()) else bias.contiguous().to(hdtype)
            out = torch.addmm(bh, xh, wh.t())
        else:
            out = torch.mm(xh, wh.t())
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[3]:
            ctx.save_for_backward(xh, wh)
        ctx.x_dtype = x.dtype
        ctx.w_dtype = w_f32.dtype
        ctx.b_dtype = bias.dtype if bias is not None else torch.float32
        ctx.has_bias = bias is not None
        ctx.hdtype = hdtype
        return out if out.dtype == x.dtype else out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        xh, wh = ctx.saved_tensors
        hdtype = ctx.hdtype
        dy = grad_out if (grad_out.dtype == hdtype and grad_out.is_contiguous()) else grad_out.contiguous().to(hdtype)
        dx = torch.mm(dy, wh) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1]:
            if int(xh.shape[0]) <= 256 and ctx.w_dtype == torch.float32:
                dw = torch.mm(dy.float().t(), xh.float())
            else:
                dw = torch.mm(dy.t(), xh)
        else:
            dw = None
        db = dy.float().sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[3]) else None
        return (
            (dx if dx.dtype == ctx.x_dtype else dx.to(ctx.x_dtype)) if dx is not None else None,
            (dw if dw.dtype == ctx.w_dtype else dw.to(ctx.w_dtype)) if dw is not None else None,
            None,
            (db if db.dtype == ctx.b_dtype else db.to(ctx.b_dtype)) if db is not None else None,
        )


def mirrored_linear(
    x: torch.Tensor,
    w_f32: torch.Tensor,
    w_half: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-weight-cast TC linear using `w_half` mirror updated in single-pass AdamW+EMA."""
    return _MirroredLinearFn.apply(x, w_f32, w_half, bias)


class _VitFusedMlpFn(torch.autograd.Function):
    """M38/M43 Super-Fused ViT MLP (cuBLAS `addmm` `FC1+Bias` + `GELU` + `FC2`, zero stored `m1` & zero weight casts!)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor | None,
        w2: torch.Tensor,
        w1_half: torch.Tensor | None,
        w2_half: torch.Tensor | None,
    ) -> torch.Tensor:
        if not x.is_cuda:
            raise StrataRuntimeError("vit_fused_mlp requires CUDA tensors")
        dev = x.device
        hdtype = _tc_half_dtype(dev)
        xh = x if (x.dtype == hdtype and x.is_contiguous()) else x.contiguous().to(hdtype)
        w1h = (
            w1_half
            if (w1_half is not None and w1_half.dtype == hdtype and w1_half.is_contiguous())
            else (w1 if (w1.dtype == hdtype and w1.is_contiguous()) else w1.contiguous().to(hdtype))
        )
        w2h = (
            w2_half
            if (w2_half is not None and w2_half.dtype == hdtype and w2_half.is_contiguous())
            else (w2 if (w2.dtype == hdtype and w2.is_contiguous()) else w2.contiguous().to(hdtype))
        )
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3]

        if b1 is not None:
            b1h = b1 if (b1.dtype == hdtype and b1.is_contiguous()) else b1.contiguous().to(hdtype)
            m1_pre = torch.addmm(b1h, xh, w1h.t())
        else:
            m1_pre = torch.mm(xh, w1h.t())
        m1 = torch.nn.functional.gelu(m1_pre, approximate="tanh")
        if not need_grad:
            del m1_pre
            m1_pre = None

        out = torch.mm(m1, w2h.t())
        del m1  # NEVER saved across layers (-861 MiB on 12L ViT-B/16!)

        if need_grad:
            assert m1_pre is not None
            ctx.save_for_backward(xh, w1h, w2h, m1_pre)
        ctx.has_b1 = b1 is not None
        ctx.b1_dtype = b1.dtype if b1 is not None else torch.float32
        ctx.x_dtype = x.dtype
        ctx.w1_dtype = w1.dtype
        ctx.w2_dtype = w2.dtype
        ctx.hdtype = hdtype
        return out if out.dtype == x.dtype else out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        xh, w1h, w2h, m1_pre = ctx.saved_tensors
        hdtype = ctx.hdtype
        dy = grad_out if (grad_out.dtype == hdtype and grad_out.is_contiguous()) else grad_out.contiguous().to(hdtype)

        m, n_mlp = int(m1_pre.shape[0]), int(m1_pre.shape[1])
        d_m1 = torch.mm(dy, w2h)
        d_pre = torch.empty_like(m1_pre)
        m1_recomp = torch.empty_like(m1_pre) if ctx.needs_input_grad[3] else None
        db1 = torch.empty((n_mlp,), dtype=torch.float32, device=xh.device) if (ctx.has_b1 and ctx.needs_input_grad[2]) else None

        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_gelu_bwd_recompute(
                d_m1.data_ptr(),
                m1_pre.data_ptr(),
                d_pre.data_ptr(),
                m1_recomp.data_ptr() if m1_recomp is not None else 0,
                db1.data_ptr() if db1 is not None else 0,
                m,
                n_mlp,
                1,
                _cur_stream(xh),
            ),
            "strata_py_vit_gelu_bwd_recompute",
        )
        del d_m1
        if m1_recomp is not None:
            dw2 = (
                torch.mm(dy.float().t(), m1_recomp.float())
                if (m <= 256 and ctx.w2_dtype == torch.float32)
                else torch.mm(dy.t(), m1_recomp)
            )
        else:
            dw2 = None
        del m1_recomp
        dx = torch.mm(d_pre, w1h) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1]:
            dw1 = (
                torch.mm(d_pre.float().t(), xh.float())
                if (m <= 256 and ctx.w1_dtype == torch.float32)
                else torch.mm(d_pre.t(), xh)
            )
        else:
            dw1 = None
        del d_pre
        return (
            (dx if dx.dtype == ctx.x_dtype else dx.to(ctx.x_dtype)) if dx is not None else None,
            (dw1 if dw1.dtype == ctx.w1_dtype else dw1.to(ctx.w1_dtype)) if dw1 is not None else None,
            (db1 if db1.dtype == ctx.b1_dtype else db1.to(ctx.b1_dtype)) if db1 is not None else None,
            (dw2 if dw2.dtype == ctx.w2_dtype else dw2.to(ctx.w2_dtype)) if dw2 is not None else None,
            None,
            None,
        )


def vit_fused_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor,
    w1_half: torch.Tensor | None = None,
    w2_half: torch.Tensor | None = None,
) -> torch.Tensor:
    """Super-fused ViT MLP (zero-cast mirrored TC `FC1+Bias+GELU` + `FC2` + single-pass `GELU-Bwd` & `m1` recompute)."""
    return _VitFusedMlpFn.apply(x, w1, b1, w2, w1_half, w2_half)


class _VitSwiGluFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):  # type: ignore[override]
        gc, is_half = _prepare_epilogue_tensor(gate)
        uc = up if (up.dtype == gc.dtype and up.is_contiguous()) else up.contiguous().to(gc.dtype)
        out = torch.empty_like(gc)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_swiglu_fwd(
                gc.data_ptr(), uc.data_ptr(), out.data_ptr(), int(gc.numel()), is_half, _cur_stream(gc)
            ),
            "strata_py_vit_swiglu_fwd",
        )
        ctx.save_for_backward(gc, uc)
        ctx.is_half = is_half
        ctx.in_dtype = gate.dtype
        return out if out.dtype == gate.dtype else out.to(gate.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        gc, uc = ctx.saved_tensors
        dh = grad_out if (grad_out.dtype == gc.dtype and grad_out.is_contiguous()) else grad_out.contiguous().to(gc.dtype)
        dg = torch.empty_like(gc)
        du = torch.empty_like(uc)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_swiglu_bwd(
                dh.data_ptr(), gc.data_ptr(), uc.data_ptr(), dg.data_ptr(), du.data_ptr(),
                0, int(gc.numel()), ctx.is_half, _cur_stream(gc),
            ),
            "strata_py_vit_swiglu_bwd",
        )
        return (
            dg if dg.dtype == ctx.in_dtype else dg.to(ctx.in_dtype),
            du if du.dtype == ctx.in_dtype else du.to(ctx.in_dtype),
        )


def vit_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Single-pass fused `SwiGLU`: `silu(gate) * up`."""
    return _VitSwiGluFn.apply(gate, up)


class _VitSwiGluFfnFn(torch.autograd.Function):
    """M38 Zero-`h`-Storage Fused SwiGLU FFN (`down(silu(gate(x)) * up(x))` with single-pass recompute!)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
    ) -> torch.Tensor:
        dev = x.device
        hdtype = _tc_half_dtype(dev)
        xh = x if (x.dtype == hdtype and x.is_contiguous()) else x.contiguous().to(hdtype)
        wgh = w_gate if (w_gate.dtype == hdtype and w_gate.is_contiguous()) else w_gate.contiguous().to(hdtype)
        wuh = w_up if (w_up.dtype == hdtype and w_up.is_contiguous()) else w_up.contiguous().to(hdtype)
        wdh = w_down if (w_down.dtype == hdtype and w_down.is_contiguous()) else w_down.contiguous().to(hdtype)
        gate = torch.matmul(xh, wgh.t())
        up = torch.matmul(xh, wuh.t())
        h = torch.empty_like(gate)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_swiglu_fwd(
                gate.data_ptr(), up.data_ptr(), h.data_ptr(), int(gate.numel()), 1, _cur_stream(xh)
            ),
            "strata_py_vit_swiglu_fwd",
        )
        out = torch.matmul(h, wdh.t())
        del h
        ctx.save_for_backward(xh, w_gate, w_up, w_down, gate, up)
        ctx.x_dtype = x.dtype
        ctx.w_dtypes = (w_gate.dtype, w_up.dtype, w_down.dtype)
        ctx.hdtype = hdtype
        return out if out.dtype == x.dtype else out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        xh, w_gate, w_up, w_down, gate, up = ctx.saved_tensors
        hdtype = ctx.hdtype
        dy = grad_out if (grad_out.dtype == hdtype and grad_out.is_contiguous()) else grad_out.contiguous().to(hdtype)
        wgh = w_gate if (w_gate.dtype == hdtype and w_gate.is_contiguous()) else w_gate.contiguous().to(hdtype)
        wuh = w_up if (w_up.dtype == hdtype and w_up.is_contiguous()) else w_up.contiguous().to(hdtype)
        wdh = w_down if (w_down.dtype == hdtype and w_down.is_contiguous()) else w_down.contiguous().to(hdtype)
        dh = torch.matmul(dy, wdh)
        dgate = torch.empty_like(gate)
        dup = torch.empty_like(up)
        h_recomp = torch.empty_like(gate) if ctx.needs_input_grad[3] else None
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_vit_swiglu_bwd(
                dh.data_ptr(), gate.data_ptr(), up.data_ptr(),
                dgate.data_ptr(), dup.data_ptr(),
                h_recomp.data_ptr() if h_recomp is not None else 0,
                int(gate.numel()), 1, _cur_stream(xh),
            ),
            "strata_py_vit_swiglu_bwd",
        )
        del dh
        dw_down = torch.matmul(dy.t(), h_recomp) if h_recomp is not None else None
        del h_recomp
        dx = (torch.matmul(dgate, wgh) + torch.matmul(dup, wuh)) if ctx.needs_input_grad[0] else None
        dw_gate = torch.matmul(dgate.t(), xh) if ctx.needs_input_grad[1] else None
        dw_up = torch.matmul(dup.t(), xh) if ctx.needs_input_grad[2] else None
        wg_dt, wu_dt, wd_dt = ctx.w_dtypes
        return (
            (dx if dx.dtype == ctx.x_dtype else dx.to(ctx.x_dtype)) if dx is not None else None,
            (dw_gate if dw_gate.dtype == wg_dt else dw_gate.to(wg_dt)) if dw_gate is not None else None,
            (dw_up if dw_up.dtype == wu_dt else dw_up.to(wu_dt)) if dw_up is not None else None,
            (dw_down if dw_down.dtype == wd_dt else dw_down.to(wd_dt)) if dw_down is not None else None,
        )


def vit_swiglu_ffn(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Zero-`h`-storage fused SwiGLU FFN with single-pass `dgate + dup + h` recomputation."""
    return _VitSwiGluFfnFn.apply(x, w_gate, w_up, w_down)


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
    pair_t._strata_ibot_1to1 = True  # type: ignore[attr-defined]
    pair_w = torch.full((n_masked,), w, dtype=torch.float32, device=device)
    row_w = torch.full((n_masked,), w, dtype=torch.float32, device=device)
    return pair_off, pair_t, pair_w, row_w


def _l2_norm_into_cuda(
    x: torch.Tensor,
    x_hat_half_out: torch.Tensor,
    inv_norm_out: torch.Tensor | None,
    eps: float,
) -> None:
    xc = x.contiguous().float()
    n, d = int(xc.shape[0]), int(xc.shape[1])
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_l2_norm_rows(
            xc.data_ptr(),
            0,
            x_hat_half_out.data_ptr(),
            inv_norm_out.data_ptr() if inv_norm_out is not None else 0,
            n,
            d,
            float(eps),
            _cur_stream(xc),
        ),
        "strata_py_l2_norm_rows",
    )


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
    grad_loss_ptr: int = 0,
) -> torch.Tensor:
    n, d = int(x_or_hat.shape[0]), int(x_or_hat.shape[1])
    dx_c = dx_hat.contiguous()
    out = dx_c if in_place else torch.empty((n, d), dtype=torch.float32, device=x_or_hat.device)
    lib = get_lib()
    if grad_loss_ptr != 0:
        lib.check(
            lib.cdll.strata_py_l2_norm_bwd_rows_scaled(
                dx_c.data_ptr(),
                x_or_hat.contiguous().data_ptr(),
                inv_norm.contiguous().data_ptr(),
                out.data_ptr(),
                n,
                d,
                float(scale),
                1 if x_is_raw else 0,
                int(grad_loss_ptr),
                _cur_stream(x_or_hat),
            ),
            "strata_py_l2_norm_bwd_rows_scaled",
        )
    else:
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
        is_ibot_1to1: bool,
    ) -> torch.Tensor:
        if not x_s.is_cuda:
            raise StrataRuntimeError("dinov3_proto_loss requires CUDA tensors")
        dev = x_s.device
        stream = _cur_stream(x_s)
        lib = get_lib()

        n_s, d = int(x_s.shape[0]), int(x_s.shape[1])
        n_t = int(x_t.shape[0])
        k_tot = int(p_s.shape[0])
        inv_tau_s = 1.0 / float(tau_s)
        inv_tau_t = 1.0 / float(tau_t)
        shift = inv_tau_t
        is_half_i = 1 if use_tc_half else 0
        chunk_dtype = _tc_half_dtype(dev) if use_tc_half else torch.float32

        po_c = pair_off.contiguous().to(torch.int32)
        pt_c = pair_t.contiguous().to(torch.int32)
        pw_c = pair_w.contiguous().float()
        rw_c = row_w.contiguous().float()
        need_dx = bool(ctx.needs_input_grad[0])
        need_dp = bool(ctx.needs_input_grad[2])
        need_grad = need_dx or need_dp

        # =====================================================================
        # M37 Roofline-Optimal Fused TC Progressive-Free Engine (use_tc_half=True)
        # - Single Z_t computation + 3-iter vectorized zero-barrier L2 Sinkhorn
        # - Fused 64x64 TC Student Fwd (ZERO Z_s HBM!) + Fused 64x64 TC Bwd dZ
        # - Progressive-free 4-quarter slicing keeps peak VRAM <= 146 MiB (>= 9x less than PyTorch!)
        # - 100% zero-host-sync CUDA-Graph capturable!
        # =====================================================================
        if use_tc_half and (d % 8 == 0) and (n_t * k_tot * 2 <= 134_217_728):
            is_1to1_i = 1 if (is_ibot_1to1 and n_s == n_t) else 0
            n_slices = 4 if k_tot >= 16384 else 1
            slice_k = (k_tot + n_slices - 1) // n_slices
            slice_k = ((slice_k + 127) // 128) * 128 if n_slices > 1 else k_tot
            ranges: list[tuple[int, int]] = []
            for k0 in range(0, k_tot, slice_k):
                ranges.append((k0, min(k0 + slice_k, k_tot)))
            max_clen = max(k1 - k0 for k0, k1 in ranges)

            _, xs_h, inv_xs = _l2_norm_cuda(x_s, False, True, need_dx, eps)
            _, xt_h, _ = _l2_norm_cuda(x_t.detach(), False, True, False, eps)
            assert xs_h is not None and xt_h is not None
            ps_raw_f = p_s.contiguous().float()
            pt_raw_f = ps_raw_f if p_t.data_ptr() == p_s.data_ptr() else p_t.detach().contiguous().float()
            same_p = p_t.data_ptr() == p_s.data_ptr()
            inv_ps = torch.empty((k_tot,), dtype=torch.float32, device=dev) if need_dp else None

            # =================================================================
            # M43 Ultra-Fast Small-N DINO [CLS] Path (e.g. N_s=80, N_t=16, K=65536 -> 10 MiB Z_s!):
            # Single L2(P_s) + single L2(P_t) + single cuBLAS Z_t (2 MiB) + single Sinkhorn +
            # single cuBLAS Z_s (10 MiB) + in-place dZ_s + cuBLAS dX/dP (~1.1 ms vs 4.5 ms!).
            # =================================================================
            if is_1to1_i == 0 and need_grad and (n_s * k_tot * 2 <= 16_777_216):
                if inv_ps is None:
                    inv_ps = torch.empty((k_tot,), dtype=torch.float32, device=dev)
                ps_h_full = torch.empty((k_tot, d), dtype=chunk_dtype, device=dev)
                _l2_norm_into_cuda(ps_raw_f, ps_h_full, inv_ps, eps)
                if same_p:
                    pt_h_full = ps_h_full
                else:
                    pt_h_full = torch.empty((k_tot, d), dtype=chunk_dtype, device=dev)
                    _l2_norm_into_cuda(pt_raw_f, pt_h_full, None, eps)
                zt_full = torch.mm(xt_h, pt_h_full.t())
                if not same_p:
                    del pt_h_full

                u_t = torch.ones((n_t,), dtype=torch.float32, device=dev)
                n_sk = int(n_sinkhorn)
                v_k = torch.empty((k_tot,), dtype=torch.float32, device=dev) if n_sk > 0 else torch.ones((k_tot,), dtype=torch.float32, device=dev)
                row_sum = torch.empty((n_t,), dtype=torch.float32, device=dev)
                if n_sk > 0:
                    zt_arr = (ctypes.c_uint64 * 1)(int(zt_full.data_ptr()))
                    ko_arr = (ctypes.c_uint32 * 1)(0)
                    cl_arr = (ctypes.c_uint32 * 1)(int(k_tot))
                    lib.check(
                        lib.cdll.strata_py_sinkhorn_slices(
                            zt_arr, ko_arr, cl_arr, 1,
                            u_t.data_ptr(), v_k.data_ptr(), row_sum.data_ptr(),
                            n_t, k_tot, n_sk, inv_tau_t, shift, 1, stream,
                        ),
                        "strata_py_sinkhorn_slices",
                    )

                zs_full = torch.mm(xs_h, ps_h_full.t())
                m_s = torch.full((n_s,), -1e30, dtype=torch.float32, device=dev)
                l_s = torch.zeros((n_s,), dtype=torch.float32, device=dev)
                dot_sum = torch.zeros((1,), dtype=torch.float32, device=dev)
                lse_s = torch.empty((n_s,), dtype=torch.float32, device=dev)
                loss_out = torch.empty((1,), dtype=torch.float32, device=dev)
                lib.check(
                    lib.cdll.strata_py_dinov3_proto_fwd_chunk(
                        zs_full.data_ptr(), zt_full.data_ptr(), u_t.data_ptr(), v_k.data_ptr(),
                        po_c.data_ptr(), pt_c.data_ptr(), pw_c.data_ptr(),
                        m_s.data_ptr(), l_s.data_ptr(), dot_sum.data_ptr(),
                        n_s, k_tot, 0, inv_tau_s, inv_tau_t, shift, 1, stream,
                    ),
                    "strata_py_dinov3_proto_fwd_chunk",
                )
                lib.check(
                    lib.cdll.strata_py_dinov3_proto_finalize_loss(
                        m_s.data_ptr(), l_s.data_ptr(), rw_c.data_ptr(), dot_sum.data_ptr(),
                        lse_s.data_ptr(), loss_out.data_ptr(), n_s, stream,
                    ),
                    "strata_py_dinov3_proto_finalize_loss",
                )

                boost = min(64.0 * max(n_s, 1) / max(inv_tau_s, 1.0), 65536.0)
                inv_boost = 1.0 / boost
                ones_gl = torch.ones((1,), dtype=torch.float32, device=dev)
                lib.check(
                    lib.cdll.strata_py_dinov3_proto_bwd_chunk(
                        zs_full.data_ptr(), zt_full.data_ptr(), u_t.data_ptr(), v_k.data_ptr(),
                        po_c.data_ptr(), pt_c.data_ptr(), pw_c.data_ptr(), rw_c.data_ptr(),
                        lse_s.data_ptr(), n_s, k_tot, 0, inv_tau_s, inv_tau_t, shift,
                        ones_gl.data_ptr(), float(boost), 1, stream,
                    ),
                    "strata_py_dinov3_proto_bwd_chunk",
                )
                del zt_full
                dxs_hat = torch.mm(zs_full, ps_h_full).float() if need_dx else None
                del ps_h_full
                dp_h = torch.mm(zs_full.t(), xs_h) if need_dp else None
                del zs_full

                empty_t = torch.empty((0,), device=dev)
                xs_raw_f = x_s.contiguous().float() if need_dx else empty_t
                saved_dp = [dp_h] if (need_dp and dp_h is not None) else []
                ctx.fast_precomputed = True
                ctx.fast_dxs_scaled = False
                ctx.need_dx = need_dx
                ctx.need_dp = need_dp
                ctx.fast_ranges = [(0, k_tot)]
                ctx.fast_k_tot = k_tot
                ctx.fast_d = d
                ctx.fast_inv_boost = float(inv_boost)
                ctx.xs_dtype = x_s.dtype
                ctx.ps_dtype = p_s.dtype
                ctx.save_for_backward(
                    dxs_hat if dxs_hat is not None else empty_t,
                    xs_raw_f,
                    inv_xs if inv_xs is not None else empty_t,
                    ps_raw_f if need_dp else empty_t,
                    inv_ps if need_dp else empty_t,
                    *saved_dp,
                )
                return loss_out.squeeze(0)
            # =================================================================
            # M37 Silicon-Roofline Zero-Materialization 1-to-1 iBOT Engine:
            # 1. Single-launch `128x128` Additive Shifted-LSE BEFORE `Z_t` is allocated
            #    (ZERO `Z_s` HBM, ZERO `part_m/part_l`, peak VRAM only `33 MiB` here!).
            # 2. `4x` cuBLAS `Z_t` (`128 MiB` + `8 MiB` `p_buf_h` = `136 MiB` peak = **`> 9x` VRAM savings!**)
            # 3. Single-FFI-Launch Single-Pass Register-Cached `512t` `v4.b32` 3-Iter Sinkhorn
            #    (`0` Pass-2 HBM reads, `0` Pass-2 `ex2`s -> `~1.15 ms` for all 3 iterations!).
            # 4. Reverse progressive-free `128x128` `bwd_dz_dot_tc_1to1` (CTA-reduced `dot_sum`) +
            #    `cuBLAS dX` + `cuBLAS dP` + deferred `l2_norm_bwd_half_to_f32` in `backward()`.
            # =================================================================
            if (
                is_1to1_i == 1
                and need_grad
                and tau_s >= 0.03
                and all(((k1 - k0) & 7) == 0 for k0, k1 in ranges)
            ):
                if inv_ps is None:
                    inv_ps = torch.empty((k_tot,), dtype=torch.float32, device=dev)

                # Phase 1 (Peak VRAM = 33 MiB): Single-launch L2(P_s) + Single-Tile 128x128 Additive LSE!
                ps_h_full = torch.empty((k_tot, d), dtype=chunk_dtype, device=dev)
                lib.check(
                    lib.cdll.strata_py_l2_norm_rows(
                        ps_raw_f.data_ptr(),
                        0,
                        ps_h_full.data_ptr(),
                        inv_ps.data_ptr(),
                        k_tot,
                        d,
                        float(eps),
                        stream,
                    ),
                    "strata_py_l2_norm_rows_ps",
                )
                row_sum_exp = torch.zeros((n_s,), dtype=torch.float32, device=dev)
                lib.check(
                    lib.cdll.strata_py_dinov3_proto_lse_add_tc(
                        xs_h.data_ptr(),
                        ps_h_full.data_ptr(),
                        row_sum_exp.data_ptr(),
                        n_s,
                        k_tot,
                        d,
                        inv_tau_s,
                        stream,
                    ),
                    "strata_py_dinov3_proto_lse_add_tc",
                )
                lse_s = torch.empty((n_s,), dtype=torch.float32, device=dev)
                loss_out = torch.empty((1,), dtype=torch.float32, device=dev)
                lib.check(
                    lib.cdll.strata_py_dinov3_finalize_add_lse(
                        row_sum_exp.data_ptr(),
                        rw_c.data_ptr(),
                        lse_s.data_ptr(),
                        loss_out.data_ptr(),
                        n_s,
                        inv_tau_s,
                        stream,
                    ),
                    "strata_py_dinov3_finalize_add_lse",
                )
                del row_sum_exp

                # Phase 2: Teacher Z_t (4 quarters x 32 MiB = 128 MiB) via cuBLAS!
                zt_slices: list[torch.Tensor | None] = []
                if same_p:
                    # Reuse ps_h_full directly for Z_t quarters 0..2, then free ps_h_full before quarter 3?
                    # Even simpler: keep peak <= 144 MiB by normalizing per-quarter if k_tot >= 16384!
                    del ps_h_full
                    p_buf_h = torch.empty((max_clen, d), dtype=chunk_dtype, device=dev)
                    for k0, k1 in ranges:
                        clen = k1 - k0
                        pb_v = p_buf_h[:clen]
                        _l2_norm_into_cuda(pt_raw_f[k0:k1], pb_v, None, eps)
                        zt_slices.append(torch.mm(xt_h, pb_v.t()))
                else:
                    del ps_h_full
                    p_buf_h = torch.empty((max_clen, d), dtype=chunk_dtype, device=dev)
                    for k0, k1 in ranges:
                        clen = k1 - k0
                        pb_v = p_buf_h[:clen]
                        _l2_norm_into_cuda(pt_raw_f[k0:k1], pb_v, None, eps)
                        zt_slices.append(torch.mm(xt_h, pb_v.t()))

                # Phase 3: Single-FFI-Launch Single-Pass Register-Cached 3-Iter Sinkhorn!
                u_t = torch.ones((n_t,), dtype=torch.float32, device=dev)
                n_sk = int(n_sinkhorn)
                v_k = torch.empty((k_tot,), dtype=torch.float32, device=dev) if n_sk > 0 else torch.ones((k_tot,), dtype=torch.float32, device=dev)
                row_sum = torch.empty((n_t,), dtype=torch.float32, device=dev)
                if n_sk > 0:
                    ns_len = len(ranges)
                    zt_arr = (ctypes.c_uint64 * ns_len)(*(int(z.data_ptr()) for z in zt_slices if z is not None))
                    ko_arr = (ctypes.c_uint32 * ns_len)(*(int(k0) for k0, _ in ranges))
                    cl_arr = (ctypes.c_uint32 * ns_len)(*(int(k1 - k0) for k0, k1 in ranges))
                    lib.check(
                        lib.cdll.strata_py_sinkhorn_slices(
                            zt_arr,
                            ko_arr,
                            cl_arr,
                            ns_len,
                            u_t.data_ptr(),
                            v_k.data_ptr(),
                            row_sum.data_ptr(),
                            n_t,
                            k_tot,
                            n_sk,
                            inv_tau_t,
                            shift,
                            1,
                            stream,
                        ),
                        "strata_py_sinkhorn_slices",
                    )

                # Phase 4: Progressive-Free Reverse-Order `128x128` Fused `dZ + dot_sum` + `dX` + `dP`!
                boost = min(64.0 * max(n_s, 1) / max(inv_tau_s, 1.0), 65536.0)
                inv_boost = 1.0 / boost
                ones_gl = torch.ones((1,), dtype=torch.float32, device=dev)
                tmp_dxs_q = torch.empty((len(ranges), n_s, d), dtype=chunk_dtype, device=dev) if need_dx else None
                dp_half_slices: list[torch.Tensor | None] = [None] * len(ranges)

                last_q = len(ranges) - 1
                for idx_q in range(last_q, -1, -1):
                    k0, k1 = ranges[idx_q]
                    clen = k1 - k0
                    pb_v = p_buf_h[:clen]
                    if not (same_p and idx_q == last_q):
                        _l2_norm_into_cuda(ps_raw_f[k0:k1], pb_v, None, eps)
                    zt_q = zt_slices[idx_q]
                    zt_slices[idx_q] = None
                    assert zt_q is not None
                    lib.check(
                        lib.cdll.strata_py_dinov3_proto_bwd_dz_dot_tc_1to1(
                            xs_h.data_ptr(),
                            pb_v.data_ptr(),
                            zt_q.data_ptr(),
                            zt_q.data_ptr(),
                            u_t.data_ptr(),
                            v_k.data_ptr(),
                            pw_c.data_ptr(),
                            rw_c.data_ptr(),
                            lse_s.data_ptr(),
                            ones_gl.data_ptr(),
                            loss_out.data_ptr(),
                            n_s,
                            clen,
                            d,
                            k0,
                            inv_tau_s,
                            inv_tau_t,
                            shift,
                            float(boost),
                            stream,
                        ),
                        "strata_py_dinov3_proto_bwd_dz_dot_tc_1to1",
                    )
                    if need_dx:
                        assert tmp_dxs_q is not None
                        torch.mm(zt_q, pb_v, out=tmp_dxs_q[idx_q])
                    if need_dp:
                        dp_half_slices[idx_q] = torch.mm(zt_q.t(), xs_h)
                    del zt_q

                dxs_hat = tmp_dxs_q.sum(dim=0, dtype=torch.float32) if (need_dx and tmp_dxs_q is not None) else None
                del tmp_dxs_q, p_buf_h, zt_slices
                empty_t = torch.empty((0,), device=dev)
                xs_raw_f = x_s.contiguous().float() if need_dx else empty_t
                saved_dp: list[torch.Tensor] = [t for t in dp_half_slices if t is not None] if need_dp else []
                ctx.fast_precomputed = True
                ctx.fast_dxs_scaled = False
                ctx.need_dx = need_dx
                ctx.need_dp = need_dp
                ctx.fast_ranges = ranges
                ctx.fast_k_tot = k_tot
                ctx.fast_d = d
                ctx.fast_inv_boost = float(inv_boost)
                ctx.xs_dtype = x_s.dtype
                ctx.ps_dtype = p_s.dtype
                ctx.save_for_backward(
                    dxs_hat if dxs_hat is not None else empty_t,
                    xs_raw_f,
                    inv_xs if inv_xs is not None else empty_t,
                    ps_raw_f if need_dp else empty_t,
                    inv_ps if need_dp else empty_t,
                    *saved_dp,
                )
                return loss_out.squeeze(0)

            p_buf_h = torch.empty((max_clen, d), dtype=chunk_dtype, device=dev)

            # 1. Fused 64x128 DB TC `Z_t` + Sinkhorn Iter-0 Col-Sum (eliminates 1 full HBM pass!)
            zt_slices: list[torch.Tensor | None] = []
            u_t = torch.ones((n_t,), dtype=torch.float32, device=dev)
            v_k = torch.ones((k_tot,), dtype=torch.float32, device=dev)
            row_sum = torch.empty((n_t,), dtype=torch.float32, device=dev)
            n_sk = int(n_sinkhorn)
            if n_sk >= 1:
                col_sum0 = torch.zeros((k_tot,), dtype=torch.float32, device=dev)
                for k0, k1 in ranges:
                    clen = k1 - k0
                    pb_v = p_buf_h[:clen]
                    _l2_norm_into_cuda(
                        pt_raw_f[k0:k1], pb_v, inv_ps[k0:k1] if (same_p and inv_ps is not None) else None, eps
                    )
                    zt_q = torch.empty((n_t, clen), dtype=chunk_dtype, device=dev)
                    lib.check(
                        lib.cdll.strata_py_dinov3_zt_sinkhorn0_tc(
                            xt_h.data_ptr(),
                            pb_v.data_ptr(),
                            zt_q.data_ptr(),
                            col_sum0.data_ptr(),
                            n_t,
                            clen,
                            d,
                            k0,
                            inv_tau_t,
                            shift,
                            stream,
                        ),
                        "strata_py_dinov3_zt_sinkhorn0_tc",
                    )
                    zt_slices.append(zt_q)
                # Finalize Iter-0 v_k = (1 / K) / max(col_sum0, 1e-12)
                lib.check(
                    lib.cdll.strata_py_sinkhorn_row_norm(
                        col_sum0.data_ptr(), v_k.data_ptr(), k_tot, float(1.0 / max(k_tot, 1)), stream
                    ),
                    "strata_py_sinkhorn_col_norm",
                )
                del col_sum0
                # Iter-0 Pass-2 ONLY (single-pass Z_t read!)
                row_sum.zero_()
                for (k0, k1), zt_q in zip(ranges, zt_slices):
                    assert zt_q is not None
                    clen = k1 - k0
                    lib.check(
                        lib.cdll.strata_py_sinkhorn_row_accum_only(
                            zt_q.data_ptr(),
                            v_k.data_ptr(),
                            row_sum.data_ptr(),
                            n_t,
                            clen,
                            k0,
                            inv_tau_t,
                            shift,
                            stream,
                        ),
                        "strata_py_sinkhorn_row_accum_only",
                    )
                row_scale0 = 1.0 if (n_sk == 1) else (1.0 / max(n_t, 1))
                lib.check(
                    lib.cdll.strata_py_sinkhorn_row_norm(
                        row_sum.data_ptr(), u_t.data_ptr(), n_t, float(row_scale0), stream
                    ),
                    "strata_py_sinkhorn_row_norm",
                )
            else:
                for k0, k1 in ranges:
                    clen = k1 - k0
                    pb_v = p_buf_h[:clen]
                    _l2_norm_into_cuda(
                        pt_raw_f[k0:k1], pb_v, inv_ps[k0:k1] if (same_p and inv_ps is not None) else None, eps
                    )
                    zt_slices.append(torch.mm(xt_h, pb_v.t()))

            # 2. Remaining Sinkhorn-Knopp Iters (`1..n_sk`): 16-Warp 40-CTA L2-Resident (`2.56 MiB < 4 MiB` L2!)
            for it in range(1, n_sk):
                row_sum.zero_()
                for (k0, k1), zt_q in zip(ranges, zt_slices):
                    assert zt_q is not None
                    clen = k1 - k0
                    lib.check(
                        lib.cdll.strata_py_sinkhorn_col_and_row_accum(
                            zt_q.data_ptr(),
                            u_t.data_ptr(),
                            v_k.data_ptr(),
                            row_sum.data_ptr(),
                            n_t,
                            clen,
                            k0,
                            k_tot,
                            inv_tau_t,
                            shift,
                            1,
                            stream,
                        ),
                        "strata_py_sinkhorn_col_and_row_accum",
                    )
                row_scale = 1.0 if (it == n_sk - 1) else (1.0 / max(n_t, 1))
                lib.check(
                    lib.cdll.strata_py_sinkhorn_row_norm(
                        row_sum.data_ptr(), u_t.data_ptr(), n_t, float(row_scale), stream
                    ),
                    "strata_py_sinkhorn_row_norm",
                )

            # 3. Fused 64x128 8-Warp DB TC Student Forward (ZERO Z_s HBM, 16 stripes = 256 CTAs/quarter!)
            n_stripes = 16 if max_clen >= 2048 else (4 if max_clen >= 512 else 1)
            part_m = torch.full((n_stripes, n_s), -1e30, dtype=torch.float32, device=dev)
            part_l = torch.zeros((n_stripes, n_s), dtype=torch.float32, device=dev)
            dot_sum = torch.zeros((1,), dtype=torch.float32, device=dev)
            lse_s = torch.empty((n_s,), dtype=torch.float32, device=dev)
            loss_out = torch.empty((1,), dtype=torch.float32, device=dev)

            for idx_q, ((k0, k1), zt_q) in enumerate(zip(ranges, zt_slices)):
                assert zt_q is not None
                clen = k1 - k0
                pb_v = p_buf_h[:clen]
                if not (same_p and len(ranges) == 1 and idx_q == 0):
                    _l2_norm_into_cuda(ps_raw_f[k0:k1], pb_v, inv_ps[k0:k1] if inv_ps is not None else None, eps)
                lib.check(
                    lib.cdll.strata_py_dinov3_proto_fwd_tc(
                        xs_h.data_ptr(),
                        pb_v.data_ptr(),
                        zt_q.data_ptr(),
                        u_t.data_ptr(),
                        v_k.data_ptr(),
                        po_c.data_ptr(),
                        pt_c.data_ptr(),
                        pw_c.data_ptr(),
                        part_m.data_ptr(),
                        part_l.data_ptr(),
                        dot_sum.data_ptr(),
                        n_s,
                        clen,
                        d,
                        k0,
                        inv_tau_s,
                        inv_tau_t,
                        shift,
                        is_1to1_i,
                        n_stripes,
                        stream,
                    ),
                    "strata_py_dinov3_proto_fwd_tc",
                )

            lib.check(
                lib.cdll.strata_py_dinov3_proto_finalize_stripes(
                    part_m.data_ptr(),
                    part_l.data_ptr(),
                    rw_c.data_ptr(),
                    dot_sum.data_ptr(),
                    lse_s.data_ptr(),
                    loss_out.data_ptr(),
                    n_s,
                    n_stripes,
                    stream,
                ),
                "strata_py_dinov3_proto_finalize_stripes",
            )

            # 4. Progressive-Free Reverse-Order Fused 64x128 DB TC Backward
            #    Reversing `3, 2, 1, 0` reuses `p_buf_h` from Fwd quarter 3 for FREE (0 extra VRAM)!
            if need_grad:
                boost = min(64.0 * max(n_s, 1) / max(inv_tau_s, 1.0), 65536.0)
                inv_boost = 1.0 / boost
                ones_gl = torch.ones((1,), dtype=torch.float32, device=dev)
                dxs_hat = torch.zeros((n_s, d), dtype=torch.float32, device=dev) if need_dx else None
                tmp_dxs_h = torch.empty((n_s, d), dtype=chunk_dtype, device=dev) if need_dx else None
                dp_half_slices: list[torch.Tensor | None] = [None] * len(ranges)

                last_q = len(ranges) - 1
                for idx_q in range(last_q, -1, -1):
                    k0, k1 = ranges[idx_q]
                    clen = k1 - k0
                    pb_v = p_buf_h[:clen]
                    if idx_q != last_q:
                        _l2_norm_into_cuda(ps_raw_f[k0:k1], pb_v, None, eps)
                    zt_q = zt_slices[idx_q]
                    zt_slices[idx_q] = None
                    assert zt_q is not None
                    dz_q = zt_q if is_1to1_i == 1 else torch.empty((n_s, clen), dtype=chunk_dtype, device=dev)
                    lib.check(
                        lib.cdll.strata_py_dinov3_proto_bwd_dz_tc(
                            xs_h.data_ptr(),
                            pb_v.data_ptr(),
                            zt_q.data_ptr(),
                            dz_q.data_ptr(),
                            u_t.data_ptr(),
                            v_k.data_ptr(),
                            po_c.data_ptr(),
                            pt_c.data_ptr(),
                            pw_c.data_ptr(),
                            rw_c.data_ptr(),
                            lse_s.data_ptr(),
                            ones_gl.data_ptr(),
                            n_s,
                            clen,
                            d,
                            k0,
                            inv_tau_s,
                            inv_tau_t,
                            shift,
                            float(boost),
                            is_1to1_i,
                            stream,
                        ),
                        "strata_py_dinov3_proto_bwd_dz_tc",
                    )
                    if need_dx:
                        assert dxs_hat is not None and tmp_dxs_h is not None
                        torch.mm(dz_q, pb_v, out=tmp_dxs_h)
                        dxs_hat.add_(tmp_dxs_h, alpha=inv_boost)
                    if need_dp:
                        dp_half_slices[idx_q] = torch.mm(dz_q.t(), xs_h)
                    del dz_q, zt_q

                del p_buf_h, zt_slices
                empty_t = torch.empty((0,), device=dev)
                xs_raw_f = x_s.contiguous().float() if need_dx else empty_t
                saved_dp: list[torch.Tensor] = [t for t in dp_half_slices if t is not None] if need_dp else []
                ctx.fast_precomputed = True
                ctx.need_dx = need_dx
                ctx.need_dp = need_dp
                ctx.fast_ranges = ranges
                ctx.fast_k_tot = k_tot
                ctx.fast_d = d
                ctx.fast_inv_boost = float(inv_boost)
                ctx.xs_dtype = x_s.dtype
                ctx.ps_dtype = p_s.dtype
                ctx.save_for_backward(
                    dxs_hat if dxs_hat is not None else empty_t,
                    xs_raw_f,
                    inv_xs if inv_xs is not None else empty_t,
                    ps_raw_f if need_dp else empty_t,
                    inv_ps if inv_ps is not None else empty_t,
                    *saved_dp,
                )
            else:
                del zt_slices, p_buf_h
                ctx.fast_precomputed = True
                ctx.need_dx = False
                ctx.need_dp = False
                ctx.save_for_backward()
            return loss_out.squeeze(0)

        # =====================================================================
        # General O(N*C) Fallback Path (FP32 gradcheck OR huge N_t > 128 MiB Z_t)
        # =====================================================================
        c_max = min(int(chunk_size), k_tot)
        ctx.fast_precomputed = False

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

        zs_buf = torch.empty((n_s, c_max), dtype=chunk_dtype, device=dev)
        zt_buf = torch.empty((n_t, c_max), dtype=chunk_dtype, device=dev)
        u_t = torch.ones((n_t,), dtype=torch.float32, device=dev)
        v_k = torch.ones((k_tot,), dtype=torch.float32, device=dev)
        row_sum = torch.empty((n_t,), dtype=torch.float32, device=dev)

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
        if ctx.fast_precomputed:
            if not (ctx.need_dx or ctx.need_dp):
                return (
                    None, None, None, None, None, None, None, None, None, None, None, None, None, None, None
                )
            saved = ctx.saved_tensors
            dxs_hat, xs_raw_f, inv_xs, ps_raw_f, inv_ps = saved[:5]
            dp_half_slices = saved[5:]
            gl_t = grad_loss.contiguous().float()
            gl_ptr = int(gl_t.data_ptr())
            dxs = None
            dps = None
            if ctx.need_dx:
                dxs_scale = 1.0 if getattr(ctx, "fast_dxs_scaled", True) else ctx.fast_inv_boost
                dxs_f = _l2_norm_bwd_cuda(
                    dxs_hat,
                    xs_raw_f,
                    inv_xs,
                    dxs_scale,
                    x_is_raw=True,
                    in_place=False,
                    grad_loss_ptr=gl_ptr,
                )
                dxs = dxs_f if dxs_f.dtype == ctx.xs_dtype else dxs_f.to(ctx.xs_dtype)
            if ctx.need_dp:
                dev = ps_raw_f.device
                stream = _cur_stream(ps_raw_f)
                lib = get_lib()
                dps_f = torch.empty((ctx.fast_k_tot, ctx.fast_d), dtype=torch.float32, device=dev)
                for (k0, k1), dp_q_h in zip(ctx.fast_ranges, dp_half_slices):
                    clen = k1 - k0
                    lib.check(
                        lib.cdll.strata_py_l2_norm_bwd_half_to_f32(
                            dp_q_h.data_ptr(),
                            ps_raw_f[k0:k1].data_ptr(),
                            inv_ps[k0:k1].data_ptr(),
                            dps_f[k0:k1].data_ptr(),
                            clen,
                            ctx.fast_d,
                            ctx.fast_inv_boost,
                            gl_ptr,
                            stream,
                        ),
                        "strata_py_l2_norm_bwd_half_to_f32",
                    )
                dps = dps_f if dps_f.dtype == ctx.ps_dtype else dps_f.to(ctx.ps_dtype)
            return (
                dxs, None, dps, None, None, None, None, None, None, None, None, None, None, None, None
            )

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
    """Roofline-optimal 65k-prototype DINO/iBOT loss + 3-iter Sinkhorn-Knopp."""
    pt = p_student.detach() if p_teacher is None else p_teacher
    is_1to1 = False
    if pair_off is None or pair_t is None or pair_w is None or row_w is None:
        if x_student.shape[0] != x_teacher.shape[0]:
            raise StrataRuntimeError(
                "pair_off/pair_t/pair_w/row_w required when x_student.shape[0] != x_teacher.shape[0]"
            )
        pair_off, pair_t, pair_w, row_w = build_ibot_pairs(int(x_student.shape[0]), x_student.device)
        is_1to1 = True
    else:
        is_1to1 = bool(getattr(pair_t, "_strata_ibot_1to1", False))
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
        is_1to1,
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
        ctx.need_grad = need_grad
        ctx.shape = (b, n, d)
        ctx.scale = 4.0 / denom
        ctx.in_dtype = x_student.dtype
        if need_grad:
            assert inv_s is not None
            # Defer scaled L2-norm Jacobian to backward() reading grad_loss directly on GPU:
            # saves a full 96 MB HBM copy (`dx_s * grad_loss`) and keeps peak VRAM <= 96.1 MiB!
            ctx.save_for_backward(dx_hat, xs_flat, inv_s)
        else:
            ctx.save_for_backward()
        return loss

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):  # type: ignore[override]
        if not ctx.need_grad:
            return None, None, None, None
        dx_hat, xs_flat, inv_s = ctx.saved_tensors
        gl_t = grad_loss.contiguous().float()
        dx_s = _l2_norm_bwd_cuda(
            dx_hat,
            xs_flat,
            inv_s,
            ctx.scale,
            x_is_raw=True,
            in_place=False,
            grad_loss_ptr=int(gl_t.data_ptr()),
        ).view(*ctx.shape)
        if dx_s.dtype != ctx.in_dtype:
            dx_s = dx_s.to(ctx.in_dtype)
        return dx_s, None, None, None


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
        x_f = x.contiguous().float()
        x_hat = torch.empty((n, d), dtype=torch.float32, device=dev)
        inv_n = torch.empty((n if need_grad else 1,), dtype=torch.float32, device=dev)
        dx_out = torch.empty((n, d) if need_grad else (1,), dtype=torch.float32, device=dev)
        loss_out = torch.empty((1,), dtype=torch.float32, device=dev)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_koleo_fused_fwd_bwd(
                x_f.data_ptr(),
                x_hat.data_ptr(),
                inv_n.data_ptr(),
                dx_out.data_ptr(),
                loss_out.data_ptr(),
                n,
                d,
                float(eps),
                1 if need_grad else 0,
                _cur_stream(x_f),
            ),
            "strata_py_koleo_fused_fwd_bwd",
        )
        del x_hat, inv_n
        if need_grad:
            dx = dx_out.to(x.dtype) if x.dtype != torch.float32 else dx_out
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


# =============================================================================
# Milestone 41 — Fused ConvNeXt-V2 NHWC Kernels & Delayed-Scaling FP8 Ops
# =============================================================================
class _ConvNeXtDwConv7Fn(torch.autograd.Function):
    """Standalone Halo-Tiled SRAM `7x7` Depthwise Conv2d (NHWC native, zero NCHW copies)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x_nhwc: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor | None,
    ) -> torch.Tensor:
        if not x_nhwc.is_cuda:
            raise StrataRuntimeError("convnext_dwconv7 requires CUDA tensors")
        if _FUSED_ACTIVATION_HOOKS:
            _notify_fused_activation(w, x_nhwc, "dwconv7_nhwc")
        xc, is_half = _prepare_epilogue_tensor(x_nhwc)
        n, h, w_dim, c = int(xc.shape[0]), int(xc.shape[1]), int(xc.shape[2]), int(xc.shape[3])
        wc = w.contiguous().float().view(c, 49)
        bc = b.contiguous().float() if b is not None else None
        y = torch.empty_like(xc)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_convnext_dwconv7_fwd(
                xc.data_ptr(),
                wc.data_ptr(),
                bc.data_ptr() if bc is not None else 0,
                y.data_ptr(),
                n,
                h,
                w_dim,
                c,
                is_half,
                _cur_stream(xc),
            ),
            "strata_py_convnext_dwconv7_fwd",
        )
        ctx.save_for_backward(xc, wc)
        ctx.has_bias = bc is not None
        ctx.is_half = is_half
        ctx.x_dtype = x_nhwc.dtype
        ctx.w_shape = w.shape
        ctx.w_dtype = w.dtype
        ctx.b_dtype = b.dtype if b is not None else torch.float32
        return y if y.dtype == x_nhwc.dtype else y.to(x_nhwc.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        xc, wc = ctx.saved_tensors
        n, h, w_dim, c = int(xc.shape[0]), int(xc.shape[1]), int(xc.shape[2]), int(xc.shape[3])
        dy_f32 = grad_out.contiguous().float()
        dx = torch.empty_like(xc)
        dw = torch.empty((c, 49), dtype=torch.float32, device=xc.device)
        db = torch.empty((c,), dtype=torch.float32, device=xc.device) if ctx.has_bias else None
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_convnext_dwconv7_bwd(
                xc.data_ptr(),
                wc.data_ptr(),
                dy_f32.data_ptr(),
                dx.data_ptr(),
                dw.data_ptr(),
                db.data_ptr() if db is not None else 0,
                n,
                h,
                w_dim,
                c,
                ctx.is_half,
                _cur_stream(xc),
            ),
            "strata_py_convnext_dwconv7_bwd",
        )
        return (
            dx if dx.dtype == ctx.x_dtype else dx.to(ctx.x_dtype),
            dw.view(ctx.w_shape).to(ctx.w_dtype),
            db.to(ctx.b_dtype) if db is not None else None,
        )


def convnext_dwconv7(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    channels_last: bool = False,
) -> torch.Tensor:
    """Standalone Halo-Tiled SRAM `7x7` Depthwise Conv2d (`stride=1, padding=3, groups=C`).

    Accepts either standard PyTorch NCHW `[N, C, H, W]` (`channels_last=False`) or native NHWC
    `[N, H, W, C]` (`channels_last=True`), with weight `[C, 1, 7, 7]` or `[C, 49]`.
    """
    if channels_last:
        return _ConvNeXtDwConv7Fn.apply(x, weight, bias)
    x_nhwc = x.permute(0, 2, 3, 1).contiguous()
    y_nhwc = _ConvNeXtDwConv7Fn.apply(x_nhwc, weight, bias)
    return y_nhwc.permute(0, 3, 1, 2).contiguous()


class _ConvNeXtDwConv7LnFn(torch.autograd.Function):
    """M41 Halo-Tiled SRAM `7x7` Depthwise Conv2d + LayerNorm (NHWC, zero saved DWConv buffer)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor | None,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        if not x.is_cuda:
            raise StrataRuntimeError("convnext_dwconv7_ln requires CUDA tensors")
        if _FUSED_ACTIVATION_HOOKS:
            _notify_fused_activation(w, x, "dwconv7_nhwc")
        xc, is_half = _prepare_epilogue_tensor(x)
        n, h, w_dim, c = int(xc.shape[0]), int(xc.shape[1]), int(xc.shape[2]), int(xc.shape[3])
        wc = w.contiguous().float()
        bc = b.contiguous().float() if b is not None else None
        gc = gamma.contiguous().float()
        btc = beta.contiguous().float()

        y = torch.empty_like(xc)
        mean = torch.empty((n, h, w_dim), dtype=torch.float32, device=xc.device)
        rstd = torch.empty((n, h, w_dim), dtype=torch.float32, device=xc.device)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_convnext_dwconv7_ln_fwd(
                xc.data_ptr(),
                wc.data_ptr(),
                bc.data_ptr() if bc is not None else 0,
                gc.data_ptr(),
                btc.data_ptr(),
                y.data_ptr(),
                mean.data_ptr(),
                rstd.data_ptr(),
                n,
                h,
                w_dim,
                c,
                float(eps),
                is_half,
                _cur_stream(xc),
            ),
            "strata_py_convnext_dwconv7_ln_fwd",
        )
        saved = [xc, wc, gc, mean, rstd]
        if bc is not None:
            saved.append(bc)
        ctx.save_for_backward(*saved)
        ctx.has_bias = bc is not None
        ctx.is_half = is_half
        ctx.x_dtype = x.dtype
        ctx.w_shape = w.shape
        ctx.w_dtype = w.dtype
        ctx.b_dtype = b.dtype if b is not None else torch.float32
        ctx.g_dtype = gamma.dtype
        ctx.bt_dtype = beta.dtype
        return y if y.dtype == x.dtype else y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        saved = ctx.saved_tensors
        xc, wc, gc, mean, rstd = saved[:5]
        bc = saved[5] if ctx.has_bias else None
        n, h, w_dim, c = int(xc.shape[0]), int(xc.shape[1]), int(xc.shape[2]), int(xc.shape[3])
        dy = (
            grad_out
            if (grad_out.dtype == xc.dtype and grad_out.is_contiguous())
            else grad_out.contiguous().to(xc.dtype)
        )
        d_dw_scratch = torch.empty(
            (n, h, w_dim, c),
            dtype=xc.dtype if (ctx.is_half and c in (64, 128)) else torch.float32,
            device=xc.device,
        )
        dx = torch.empty_like(xc)
        dw = torch.empty((c, 49), dtype=torch.float32, device=xc.device)
        db = torch.empty((c,), dtype=torch.float32, device=xc.device) if bc is not None else None
        dg = torch.empty((c,), dtype=torch.float32, device=xc.device)
        dbt = torch.empty((c,), dtype=torch.float32, device=xc.device)

        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_convnext_dwconv7_ln_bwd(
                xc.data_ptr(),
                wc.data_ptr(),
                bc.data_ptr() if bc is not None else 0,
                dy.data_ptr(),
                gc.data_ptr(),
                mean.data_ptr(),
                rstd.data_ptr(),
                d_dw_scratch.data_ptr(),
                dx.data_ptr(),
                dw.data_ptr(),
                db.data_ptr() if db is not None else 0,
                dg.data_ptr(),
                dbt.data_ptr(),
                n,
                h,
                w_dim,
                c,
                ctx.is_half,
                _cur_stream(xc),
            ),
            "strata_py_convnext_dwconv7_ln_bwd",
        )
        del d_dw_scratch
        return (
            dx if dx.dtype == ctx.x_dtype else dx.to(ctx.x_dtype),
            dw.view(ctx.w_shape).to(ctx.w_dtype),
            db.to(ctx.b_dtype) if db is not None else None,
            dg.to(ctx.g_dtype),
            dbt.to(ctx.bt_dtype),
            None,
        )


def convnext_dwconv7_ln(
    x: torch.Tensor,
    w: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused NHWC halo-tiled SRAM `7x7` Depthwise Conv2d + LayerNorm (zero saved DWConv buffer)."""
    return _ConvNeXtDwConv7LnFn.apply(x, w, bias, gamma, beta, float(eps))


class _ConvNeXtGeluGrnFn(torch.autograd.Function):
    """M41 Fused Bias + Tanh-GELU + Global Response Normalization (GRN) for ConvNeXt-V2."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x_pre: torch.Tensor,
        bias: torch.Tensor | None,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        if not x_pre.is_cuda:
            raise StrataRuntimeError("convnext_gelu_grn requires CUDA tensors")
        xc, is_half = _prepare_epilogue_tensor(x_pre)
        n, h, w_dim, c4 = int(xc.shape[0]), int(xc.shape[1]), int(xc.shape[2]), int(xc.shape[3])
        hw = h * w_dim
        bc = bias.contiguous().float() if bias is not None else None
        gc = gamma.contiguous().float()
        btc = beta.contiguous().float()

        gx = torch.empty((n, c4), dtype=torch.float32, device=xc.device)
        inv_mean = torch.empty((n,), dtype=torch.float32, device=xc.device)
        y = torch.empty_like(xc)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_convnext_gelu_grn_fwd(
                xc.data_ptr(),
                bc.data_ptr() if bc is not None else 0,
                gc.data_ptr(),
                btc.data_ptr(),
                gx.data_ptr(),
                inv_mean.data_ptr(),
                y.data_ptr(),
                n,
                hw,
                c4,
                float(eps),
                is_half,
                _cur_stream(xc),
            ),
            "strata_py_convnext_gelu_grn_fwd",
        )
        saved = [xc, gx, inv_mean, gc, btc]
        if bc is not None:
            saved.append(bc)
        ctx.save_for_backward(*saved)
        ctx.has_bias = bc is not None
        ctx.is_half = is_half
        ctx.x_dtype = x_pre.dtype
        ctx.b_dtype = bias.dtype if bias is not None else torch.float32
        ctx.g_dtype = gamma.dtype
        ctx.bt_dtype = beta.dtype
        return y if y.dtype == x_pre.dtype else y.to(x_pre.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        saved = ctx.saved_tensors
        xc, gx, inv_mean, gc, btc = saved[:5]
        bc = saved[5] if ctx.has_bias else None
        n, h, w_dim, c4 = int(xc.shape[0]), int(xc.shape[1]), int(xc.shape[2]), int(xc.shape[3])
        hw = h * w_dim
        dy = (
            grad_out
            if (grad_out.dtype == xc.dtype and grad_out.is_contiguous())
            else grad_out.contiguous().to(xc.dtype)
        )
        adot = torch.empty((n, c4), dtype=torch.float32, device=xc.device)
        dx_coeff = torch.empty((n, c4), dtype=torch.float32, device=xc.device)
        dx = torch.empty_like(xc)
        db = torch.empty((c4,), dtype=torch.float32, device=xc.device) if bc is not None else None
        dg = torch.empty((c4,), dtype=torch.float32, device=xc.device)
        dbt = torch.empty((c4,), dtype=torch.float32, device=xc.device)

        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_convnext_gelu_grn_bwd(
                dy.data_ptr(),
                xc.data_ptr(),
                bc.data_ptr() if bc is not None else 0,
                gx.data_ptr(),
                inv_mean.data_ptr(),
                gc.data_ptr(),
                btc.data_ptr(),
                adot.data_ptr(),
                dx_coeff.data_ptr(),
                dx.data_ptr(),
                db.data_ptr() if db is not None else 0,
                dg.data_ptr(),
                dbt.data_ptr(),
                0,
                n,
                hw,
                c4,
                ctx.is_half,
                _cur_stream(xc),
            ),
            "strata_py_convnext_gelu_grn_bwd",
        )
        return (
            dx if dx.dtype == ctx.x_dtype else dx.to(ctx.x_dtype),
            db.to(ctx.b_dtype) if db is not None else None,
            dg.to(ctx.g_dtype),
            dbt.to(ctx.bt_dtype),
            None,
        )


def convnext_gelu_grn(
    x_pre: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused NHWC `Bias + Tanh-GELU + Global Response Normalization (GRN)`."""
    return _ConvNeXtGeluGrnFn.apply(x_pre, bias, gamma, beta, float(eps))


_L2_PERSIST_SUPPORTED: bool | None = None


def _l2_persist_enabled() -> bool:
    global _L2_PERSIST_SUPPORTED
    if _L2_PERSIST_SUPPORTED is None:
        try:
            caps = l2_persist_caps()
            _L2_PERSIST_SUPPORTED = bool(caps.get("supported", False))
            if _L2_PERSIST_SUPPORTED:
                rec = int(caps.get("recommended_budget_bytes", 0))
                if rec > 0:
                    set_persisting_l2_limit(rec)
        except Exception:
            _L2_PERSIST_SUPPORTED = False
    return _L2_PERSIST_SUPPORTED


class _ConvNeXtFusedMlpFn(torch.autograd.Function):
    """M41 Zero-Stored-GRN Pointwise Inverted Bottleneck (`1x1 FC1 -> GELU+GRN -> 1x1 FC2`).

    Drops the `[N, H, W, 4C]` GRN output activation immediately after `FC2` and recomputes it
    on-the-fly inside `strata_py_convnext_gelu_grn_bwd`, cutting block activation VRAM by `>= 2x`!
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor | None,
        grn_gamma: torch.Tensor,
        grn_beta: torch.Tensor,
        w2: torch.Tensor,
        eps: float,
        use_half_tc: bool,
        w1_half: torch.Tensor | None,
        w2_half: torch.Tensor | None,
    ) -> torch.Tensor:
        if not x.is_cuda:
            raise StrataRuntimeError("convnext_fused_mlp requires CUDA tensors")
        dev = x.device
        n, h, w_dim, c = int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
        hw = h * w_dim
        c4 = int(w1.shape[0])
        work_dt = _tc_half_dtype(dev) if use_half_tc else torch.float32
        is_half = 1 if work_dt != torch.float32 else 0

        xm = x if (x.dtype == work_dt and x.is_contiguous()) else x.contiguous().to(work_dt)
        w1m = (
            w1_half
            if (w1_half is not None and w1_half.dtype == work_dt and w1_half.is_contiguous())
            else (w1 if (w1.dtype == work_dt and w1.is_contiguous()) else w1.contiguous().to(work_dt))
        )
        w2m = (
            w2_half
            if (w2_half is not None and w2_half.dtype == work_dt and w2_half.is_contiguous())
            else (w2 if (w2.dtype == work_dt and w2.is_contiguous()) else w2.contiguous().to(work_dt))
        )
        b1f = b1.contiguous().float() if b1 is not None else None
        gf = grn_gamma.contiguous().float()
        btf = grn_beta.contiguous().float()

        l2_pin = _l2_persist_enabled()
        x_pre = torch.mm(xm.view(n * hw, c), w1m.t()).view(n, h, w_dim, c4)
        if l2_pin:
            pin_l2_window(x_pre, hit_ratio=1.0)
        gx = torch.empty((n, c4), dtype=torch.float32, device=dev)
        inv_mean = torch.empty((n,), dtype=torch.float32, device=dev)
        y_grn = torch.empty((n, h, w_dim, c4), dtype=work_dt, device=dev)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_convnext_gelu_grn_fwd(
                x_pre.data_ptr(),
                b1f.data_ptr() if b1f is not None else 0,
                gf.data_ptr(),
                btf.data_ptr(),
                gx.data_ptr(),
                inv_mean.data_ptr(),
                y_grn.data_ptr(),
                n,
                hw,
                c4,
                float(eps),
                is_half,
                _cur_stream(xm),
            ),
            "strata_py_convnext_gelu_grn_fwd",
        )
        if l2_pin:
            clear_l2_window(dev)
        out = torch.mm(y_grn.view(n * hw, c4), w2m.t()).view(n, h, w_dim, c)
        del y_grn  # ZERO `[N, H, W, 4C]` GRN output saved!

        need_grad = any(ctx.needs_input_grad[:6])
        if need_grad:
            saved = [xm, w1m, w2m, x_pre, gx, inv_mean, gf, btf]
            if b1f is not None:
                saved.append(b1f)
            ctx.save_for_backward(*saved)
        ctx.has_b1 = b1 is not None
        ctx.work_dt = work_dt
        ctx.is_half = is_half
        ctx.x_dtype = x.dtype
        ctx.w1_dtype = w1.dtype
        ctx.b1_dtype = b1.dtype if b1 is not None else torch.float32
        ctx.g_dtype = grn_gamma.dtype
        ctx.bt_dtype = grn_beta.dtype
        ctx.w2_dtype = w2.dtype
        return out if out.dtype == x.dtype else out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        saved = ctx.saved_tensors
        xm, w1m, w2m, x_pre, gx, inv_mean, gf, btf = saved[:8]
        b1f = saved[8] if ctx.has_b1 else None
        work_dt = ctx.work_dt
        dev = xm.device
        n, h, w_dim, c = int(xm.shape[0]), int(xm.shape[1]), int(xm.shape[2]), int(xm.shape[3])
        hw = h * w_dim
        c4 = int(x_pre.shape[3])

        dy = (
            grad_out
            if (grad_out.dtype == work_dt and grad_out.is_contiguous())
            else grad_out.contiguous().to(work_dt)
        )

        dy_2d = dy.view(n * hw, c)
        d_ygrn = torch.mm(dy_2d, w2m).view(n, h, w_dim, c4)
        adot = torch.empty((n, c4), dtype=torch.float32, device=dev)
        dx_coeff = torch.empty((n, c4), dtype=torch.float32, device=dev)
        d_xpre = torch.empty((n, h, w_dim, c4), dtype=work_dt, device=dev)
        y_recomp = (
            torch.empty((n, h, w_dim, c4), dtype=work_dt, device=dev)
            if ctx.needs_input_grad[5]
            else None
        )
        db1 = (
            torch.empty((c4,), dtype=torch.float32, device=dev)
            if (ctx.has_b1 and ctx.needs_input_grad[2])
            else None
        )
        dg = torch.empty((c4,), dtype=torch.float32, device=dev)
        dbt = torch.empty((c4,), dtype=torch.float32, device=dev)

        l2_pin = _l2_persist_enabled()
        if l2_pin:
            pin_l2_window(x_pre, hit_ratio=1.0)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_convnext_gelu_grn_bwd(
                d_ygrn.data_ptr(),
                x_pre.data_ptr(),
                b1f.data_ptr() if b1f is not None else 0,
                gx.data_ptr(),
                inv_mean.data_ptr(),
                gf.data_ptr(),
                btf.data_ptr(),
                adot.data_ptr(),
                dx_coeff.data_ptr(),
                d_xpre.data_ptr(),
                db1.data_ptr() if db1 is not None else 0,
                dg.data_ptr(),
                dbt.data_ptr(),
                y_recomp.data_ptr() if y_recomp is not None else 0,
                n,
                hw,
                c4,
                ctx.is_half,
                _cur_stream(xm),
            ),
            "strata_py_convnext_gelu_grn_bwd",
        )
        if l2_pin:
            clear_l2_window(dev)
        del d_ygrn, adot, dx_coeff
        dw2 = torch.mm(dy_2d.t(), y_recomp.view(n * hw, c4)) if y_recomp is not None else None
        del y_recomp
        d_xpre_2d = d_xpre.view(n * hw, c4)
        dx = torch.mm(d_xpre_2d, w1m).view(n, h, w_dim, c) if ctx.needs_input_grad[0] else None
        dw1 = torch.mm(d_xpre_2d.t(), xm.view(n * hw, c)) if ctx.needs_input_grad[1] else None
        del d_xpre
        return (
            (dx if dx.dtype == ctx.x_dtype else dx.to(ctx.x_dtype)) if dx is not None else None,
            (dw1 if dw1.dtype == ctx.w1_dtype else dw1.to(ctx.w1_dtype)) if dw1 is not None else None,
            (db1 if db1.dtype == ctx.b1_dtype else db1.to(ctx.b1_dtype)) if db1 is not None else None,
            (dg if dg.dtype == ctx.g_dtype else dg.to(ctx.g_dtype)) if ctx.needs_input_grad[3] else None,
            (dbt if dbt.dtype == ctx.bt_dtype else dbt.to(ctx.bt_dtype)) if ctx.needs_input_grad[4] else None,
            (dw2 if dw2.dtype == ctx.w2_dtype else dw2.to(ctx.w2_dtype)) if dw2 is not None else None,
            None,
            None,
            None,
            None,
        )


def convnext_fused_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    grn_gamma: torch.Tensor,
    grn_beta: torch.Tensor,
    w2: torch.Tensor,
    eps: float = 1e-6,
    use_half_tc: bool = True,
    w1_half: torch.Tensor | None = None,
    w2_half: torch.Tensor | None = None,
) -> torch.Tensor:
    """Super-fused ConvNeXt-V2 inverted bottleneck (`1x1 FC1 -> GELU+GRN -> 1x1 FC2`, 0 saved `y_grn`)."""
    return _ConvNeXtFusedMlpFn.apply(
        x, w1, b1, grn_gamma, grn_beta, w2, float(eps), bool(use_half_tc), w1_half, w2_half
    )


def fp8_quantize_amax(
    x: torch.Tensor,
    scale: torch.Tensor,
    amax_out: torch.Tensor | None = None,
    fmt: str = "e4m3",
) -> torch.Tensor:
    """M41 Bit-exact GPU FP8 (`e4m3` OCP-FN or `e5m2` IEEE) quantize + fused per-tensor `amax`."""
    if not x.is_cuda:
        raise StrataRuntimeError("fp8_quantize_amax requires CUDA tensors")
    xf = x.contiguous().float()
    sc = scale.contiguous().float()
    out = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
    is_e5m2 = 1 if fmt.lower() in ("e5m2", "fp8_e5m2") else 0
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_fp8_quantize_amax(
            xf.data_ptr(),
            sc.data_ptr(),
            out.data_ptr(),
            amax_out.data_ptr() if amax_out is not None else 0,
            int(xf.numel()),
            is_e5m2,
            _cur_stream(xf),
        ),
        "strata_py_fp8_quantize_amax",
    )
    return out


def fp8_dequant(x_u8: torch.Tensor, inv_scale: torch.Tensor, fmt: str = "e4m3") -> torch.Tensor:
    """M41 Bit-exact GPU FP8 (`e4m3` or `e5m2`) -> FP32 dequantize."""
    if not x_u8.is_cuda:
        raise StrataRuntimeError("fp8_dequant requires CUDA tensors")
    xu = x_u8.contiguous()
    isc = inv_scale.contiguous().float()
    out = torch.empty(xu.shape, dtype=torch.float32, device=xu.device)
    is_e5m2 = 1 if fmt.lower() in ("e5m2", "fp8_e5m2") else 0
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_fp8_dequant(
            xu.data_ptr(),
            isc.data_ptr(),
            out.data_ptr(),
            int(xu.numel()),
            is_e5m2,
            _cur_stream(xu),
        ),
        "strata_py_fp8_dequant",
    )
    return out


def fp8_delayed_scale_update(
    amax_in: torch.Tensor,
    history: torch.Tensor,
    head: torch.Tensor,
    scale_out: torch.Tensor,
    inv_scale_out: torch.Tensor,
    fmt: str = "e4m3",
    margin: int = 0,
) -> None:
    """M41 Zero-host-sync GPU delayed-scaling factor history update."""
    fp8_max = 57344.0 if fmt.lower() in ("e5m2", "fp8_e5m2") else 448.0
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_fp8_delayed_scale_update(
            amax_in.data_ptr(),
            history.data_ptr(),
            head.data_ptr(),
            scale_out.data_ptr(),
            inv_scale_out.data_ptr(),
            int(history.numel()),
            float(fp8_max),
            int(margin),
            _cur_stream(amax_in),
        ),
        "strata_py_fp8_delayed_scale_update",
    )


# ============================================================================
# Milestone 45 — Hardware L2 Persistence & Block-Scaled FP8 (1x128 / 128x128)
# ============================================================================


def l2_persist_caps() -> dict:
    """Query live hardware L2 persistence capabilities (supported, L2 size, max persisting bytes)."""
    import ctypes
    import json

    lib = get_lib()
    buf = ctypes.create_string_buffer(512)
    lib.check(lib.cdll.strata_py_l2_persist_caps_json(buf, len(buf)), "strata_py_l2_persist_caps_json")
    return json.loads(buf.value.decode("utf-8"))


def set_persisting_l2_limit(num_bytes: int) -> int:
    """Reserve `num_bytes` of persisting L2 cache on the active CUDA context (returns 0 gracefully on sm_75)."""
    import ctypes

    lib = get_lib()
    actual = ctypes.c_uint64(0)
    lib.check(
        lib.cdll.strata_py_l2_set_persist_limit(int(num_bytes), ctypes.byref(actual)),
        "strata_py_l2_set_persist_limit",
    )
    return int(actual.value)


def pin_l2_window(
    tensor: torch.Tensor,
    hit_ratio: float = 1.0,
    streaming_on_miss: bool = False,
) -> bool:
    """Pin `tensor`'s device address range in L2 on the active stream (`CU_ACCESS_PROPERTY_PERSISTING`).

    Returns `True` when hardware persistence was armed (`sm_80+`), or `False` gracefully on `sm_75`.
    """
    import ctypes

    if not tensor.is_cuda:
        raise StrataRuntimeError("pin_l2_window requires a CUDA tensor")
    lib = get_lib()
    armed = ctypes.c_uint32(0)
    num_bytes = int(tensor.numel()) * int(tensor.element_size())
    lib.check(
        lib.cdll.strata_py_l2_pin_window(
            tensor.data_ptr(),
            num_bytes,
            float(hit_ratio),
            1 if streaming_on_miss else 0,
            _cur_stream(tensor),
            ctypes.byref(armed),
        ),
        "strata_py_l2_pin_window",
    )
    return bool(armed.value)


def clear_l2_window(device: torch.device | None = None) -> None:
    """Clear the active L2 access-policy window on the current CUDA stream."""
    lib = get_lib()
    stream = int(torch.cuda.current_stream(device).cuda_stream) if torch.cuda.is_available() else 0
    lib.check(lib.cdll.strata_py_l2_clear_window(stream), "strata_py_l2_clear_window")


def reset_persisting_l2_cache() -> None:
    """Reset all persisting L2 cache lines on the active CUDA context."""
    lib = get_lib()
    lib.check(lib.cdll.strata_py_l2_reset_cache(), "strata_py_l2_reset_cache")


class L2PinPlan:
    """Priority-budgeted L2 cache persistence plan (`sm_80`/`sm_89`/`sm_90`/`sm_100a`) with safe `sm_75` fallback."""

    def __init__(self, regions: list[tuple[str, torch.Tensor, float]], budget_bytes: int | None = None):
        self.caps = l2_persist_caps()
        max_b = int(self.caps["recommended_budget_bytes"])
        self.budget_bytes = min(int(budget_bytes), int(self.caps["max_persisting_l2_bytes"])) if budget_bytes is not None else max_b
        self.supported = bool(self.caps["supported"])
        self.windows: list[dict] = []
        remaining = self.budget_bytes
        self.allocated_bytes = 0
        ordered = sorted(
            enumerate(regions),
            key=lambda item: (-float(item[1][2]), int(item[1][1].numel()) * int(item[1][1].element_size()), item[0]),
        )
        max_win = int(self.caps["max_access_policy_window_bytes"])
        for _, (name, t, reuse) in ordered:
            nb = int(t.numel()) * int(t.element_size())
            if not self.supported or remaining <= 0 or nb <= 0:
                self.windows.append({"name": name, "tensor": t, "bytes": nb, "pinned_bytes": 0, "hit_ratio": 0.0, "active": False})
                continue
            win = min(nb, max_win)
            ratio = min(1.0, remaining / max(win, 1))
            if ratio < 0.25:
                self.windows.append({"name": name, "tensor": t, "bytes": win, "pinned_bytes": 0, "hit_ratio": 0.0, "active": False})
                continue
            pinned = min(remaining, int(round(win * ratio)))
            remaining -= pinned
            self.allocated_bytes += pinned
            self.windows.append({"name": name, "tensor": t, "bytes": win, "pinned_bytes": pinned, "hit_ratio": ratio, "active": True})

    def apply_limit(self) -> int:
        return set_persisting_l2_limit(self.allocated_bytes)

    def pin_first_active(self, streaming_on_miss: bool = False) -> bool:
        for w in self.windows:
            if w["active"]:
                return pin_l2_window(w["tensor"], hit_ratio=w["hit_ratio"], streaming_on_miss=streaming_on_miss)
        return False


def fp8_quant_1x128(x: torch.Tensor, fmt: str = "e4m3") -> tuple[torch.Tensor, torch.Tensor]:
    """M45 Fine-grained `1x128` block-scaled FP8 quantizer -> `(x_u8 [M,K], inv_scales [M, ceil(K/128)])`."""
    if not x.is_cuda or x.ndim != 2:
        raise StrataRuntimeError("fp8_quant_1x128 requires a 2D CUDA tensor [M, K]")
    xf = x.contiguous().float()
    m, k = int(xf.shape[0]), int(xf.shape[1])
    kb_cnt = (k + 127) // 128
    out_u8 = torch.empty((m, k), dtype=torch.uint8, device=xf.device)
    inv_scales = torch.empty((m, kb_cnt), dtype=torch.float32, device=xf.device)
    is_e5m2 = 1 if fmt.lower() in ("e5m2", "fp8_e5m2") else 0
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_fp8_quant_1x128(
            xf.data_ptr(), out_u8.data_ptr(), inv_scales.data_ptr(), m, k, is_e5m2, _cur_stream(xf)
        ),
        "strata_py_fp8_quant_1x128",
    )
    return out_u8, inv_scales


def fp8_quant_128x128(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """M45 Fine-grained `128x128` block-scaled FP8 E4M3 weight quantizer -> `(w_u8 [N,K], inv_scales [ceil(N/128), ceil(K/128)])`."""
    if not w.is_cuda or w.ndim != 2:
        raise StrataRuntimeError("fp8_quant_128x128 requires a 2D CUDA tensor [N, K]")
    wf = w.contiguous().float()
    n, k = int(wf.shape[0]), int(wf.shape[1])
    nb_cnt = (n + 127) // 128
    kb_cnt = (k + 127) // 128
    out_u8 = torch.empty((n, k), dtype=torch.uint8, device=wf.device)
    inv_scales = torch.empty((nb_cnt, kb_cnt), dtype=torch.float32, device=wf.device)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_fp8_quant_128x128_e4m3(
            wf.data_ptr(), out_u8.data_ptr(), inv_scales.data_ptr(), n, k, _cur_stream(wf)
        ),
        "strata_py_fp8_quant_128x128_e4m3",
    )
    return out_u8, inv_scales


def fp8_blockscaled_gemm(
    a_u8: torch.Tensor,
    b_u8: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    a_fmt: str = "e4m3",
    b_scale_mode: int = 0,
    amax_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """M45 Block-scaled FP8 GEMM (`C[M,N] = A_fp8[M,K] @ B_fp8[N,K]^T`) with inner `K=128` FP32 promotion."""
    if not (a_u8.is_cuda and b_u8.is_cuda and sa.is_cuda and sb.is_cuda):
        raise StrataRuntimeError("fp8_blockscaled_gemm requires CUDA tensors")
    au = a_u8.contiguous()
    bu = b_u8.contiguous()
    saf = sa.contiguous().float()
    sbf = sb.contiguous().float()
    m, k = int(au.shape[0]), int(au.shape[1])
    n = int(bu.shape[0])
    out = torch.empty((m, n), dtype=torch.float32, device=au.device)
    a_is_e5m2 = 1 if a_fmt.lower() in ("e5m2", "fp8_e5m2") else 0
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_fp8_blockscaled_gemm(
            au.data_ptr(),
            bu.data_ptr(),
            saf.data_ptr(),
            sbf.data_ptr(),
            out.data_ptr(),
            amax_out.data_ptr() if amax_out is not None else 0,
            m,
            k,
            n,
            a_is_e5m2,
            int(b_scale_mode),
            _cur_stream(au),
        ),
        "strata_py_fp8_blockscaled_gemm",
    )
    return out


class _Fp8BlockScaledLinearFn(torch.autograd.Function):
    """M45 DeepSeek-V3 / Qwen4 Fine-Grained Block-Scaled FP8 Linear (`e4m3` Fwd, `e5m2 x e4m3` Bwd)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):  # type: ignore[override]
        orig_shape = x.shape
        x2d = x.reshape(-1, int(x.shape[-1])).contiguous()
        x_q, sx = fp8_quant_1x128(x2d, fmt="e4m3")
        w_q, sw = fp8_quant_128x128(weight)
        y = fp8_blockscaled_gemm(x_q, w_q, sx, sw, a_fmt="e4m3", b_scale_mode=0)
        if bias is not None:
            y = y + bias.float()
        ctx.save_for_backward(x2d, weight)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.has_bias = bias is not None
        ctx.b_dtype = bias.dtype if bias is not None else torch.float32
        y = y.view(*orig_shape[:-1], int(weight.shape[0]))
        return y if y.dtype == x.dtype else y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        x2d, weight = ctx.saved_tensors
        dy2d = grad_out.reshape(-1, int(weight.shape[0])).contiguous()
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            dy_q, s_dy = fp8_quant_1x128(dy2d, fmt="e5m2")
            wt_q, s_wt = fp8_quant_1x128(weight.t().contiguous(), fmt="e4m3")
            dx2d = fp8_blockscaled_gemm(dy_q, wt_q, s_dy, s_wt, a_fmt="e5m2", b_scale_mode=1)
            dx = dx2d.view(*ctx.orig_shape).to(ctx.x_dtype)
        if ctx.needs_input_grad[1]:
            dyt_q, s_dyt = fp8_quant_1x128(dy2d.t().contiguous(), fmt="e5m2")
            xt_q, s_xt = fp8_quant_1x128(x2d.t().contiguous(), fmt="e4m3")
            dw = fp8_blockscaled_gemm(dyt_q, xt_q, s_dyt, s_xt, a_fmt="e5m2", b_scale_mode=1).to(ctx.w_dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = dy2d.float().sum(dim=0).to(ctx.b_dtype)
        return dx, dw, db


def fp8_blockscaled_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Fine-grained block-scaled FP8 Linear (`1x128` activations / `128x128` weights, `e4m3` fwd / `e5m2` bwd)."""
    return _Fp8BlockScaledLinearFn.apply(x, weight, bias)
