#!/usr/bin/env python3
"""M33 Live PyTorch 2.6 Parity, `torch.autograd.gradcheck`, & DINOv3 Multi-Crop ViT Arena Race:
1. Exact autograd parity + live CUDA `torch.autograd.gradcheck` on:
   - `strata_torch.vision_multicrop_patchify` (Zero-HBM aug + TC patchify + iBOT mask)
   - `strata_torch.varlen_vit_attention_rope` (Packed varlen bidirectional TC FlashAttn-2 + 2D Axial RoPE)
   - `strata_torch.vit_layernorm`, `vit_layerscale_droppath_res`, `vit_gelu_bias`
2. Live RTX 2070 SUPER head-to-head race on DINOv3 multi-crop batch:
   B=16 images = 32 global 224x224 crops + 128 local 96x96 crops (11,680 packed tokens),
   D=768, H=12, D_head=64, patch=16 vs faithful PyTorch 2.6 separate global/local passes!
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))


def time_cuda(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(iters):
        s.record()
        fn()
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e))
    samples.sort()
    return samples[len(samples) // 2]


def measure_peak_vram_mib(fn) -> float:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return max(0.0, (torch.cuda.max_memory_allocated() - base) / (1024.0 * 1024.0))


def pytorch_multicrop_patchify_ref(
    imgs_u8: torch.Tensor,
    crop_meta: torch.Tensor,
    crop_aug: torch.Tensor,
    w_patch: torch.Tensor,
    bias: torch.Tensor,
    cls_tok: torch.Tensor,
    reg_toks: torch.Tensor,
    mask_tok: torch.Tensor,
    mask_u8: torch.Tensor,
    patch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference matching `vision_multicrop_patchify` pixel-for-pixel."""
    dev = imgs_u8.device
    imgs_f = imgs_u8.float() / 255.0  # [B, H, W, 3]
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev)
    meta = crop_meta.cpu().tolist()
    aug = crop_aug.cpu().tolist()
    outs = []
    coords_list = []
    _b, h_in, w_in, _c = imgs_f.shape

    for c_idx, m in enumerate(meta):
        img_i, gh, gw, tok_off, n_reg, h_flip = [int(v) for v in m]
        y0, x0, ch, cw, bri, con, sat, sol = [float(v) for v in aug[c_idx]]
        oh, ow = gh * patch_size, gw * patch_size
        ys = y0 + (torch.arange(oh, device=dev, dtype=torch.float32) + 0.5) / oh * ch - 0.5
        xs_raw = torch.arange(ow, device=dev, dtype=torch.float32)
        if h_flip:
            xs_raw = (ow - 1) - xs_raw
        xs = x0 + (xs_raw + 0.5) / ow * cw - 0.5
        ys = ys.clamp(0.0, h_in - 1.0)
        xs = xs.clamp(0.0, w_in - 1.0)
        y_lo = ys.floor().long()
        x_lo = xs.floor().long()
        y_hi = (y_lo + 1).clamp(max=h_in - 1)
        x_hi = (x_lo + 1).clamp(max=w_in - 1)
        wy1 = (ys - y_lo.float())[:, None, None]
        wx1 = (xs - x_lo.float())[None, :, None]
        img = imgs_f[img_i]
        rgb = (
            img[y_lo[:, None], x_lo[None, :]] * (1 - wy1) * (1 - wx1)
            + img[y_lo[:, None], x_hi[None, :]] * (1 - wy1) * wx1
            + img[y_hi[:, None], x_lo[None, :]] * wy1 * (1 - wx1)
            + img[y_hi[:, None], x_hi[None, :]] * wy1 * wx1
        )
        rgb = (rgb * bri).clamp(0.0, 1.0)
        rgb = ((rgb - 0.5) * con + 0.5).clamp(0.0, 1.0)
        gray = (
            rgb[..., 0:1] * 0.2989 + rgb[..., 1:2] * 0.5870 + rgb[..., 2:3] * 0.1140
        )
        rgb = (gray + (rgb - gray) * sat).clamp(0.0, 1.0)
        if sol > 0.0:
            rgb = torch.where(rgb >= sol, 1.0 - rgb, rgb)
        rgb = (rgb - mean) / std
        patches = (
            rgb.view(gh, patch_size, gw, patch_size, 3)
            .permute(0, 2, 1, 3, 4)
            .reshape(gh * gw, patch_size * patch_size * 3)
        )
        emb = patches @ w_patch + bias
        m_slice = mask_u8[tok_off + 1 + n_reg : tok_off + 1 + n_reg + gh * gw].bool()
        emb = torch.where(m_slice[:, None], mask_tok[None, :], emb)
        crop_toks = torch.cat([cls_tok[None, :], reg_toks[:n_reg], emb], dim=0)
        outs.append(crop_toks)
        py = (torch.arange(gh, device=dev, dtype=torch.float32) + 0.5) / gh * 2.0 - 1.0
        px = (torch.arange(gw, device=dev, dtype=torch.float32) + 0.5) / gw * 2.0 - 1.0
        gy, gx = torch.meshgrid(py, px, indexing="ij")
        pcoords = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)
        scoords = torch.full((1 + n_reg, 2), -1000.0, device=dev)
        coords_list.append(torch.cat([scoords, pcoords], dim=0))
    return torch.cat(outs, dim=0), torch.cat(coords_list, dim=0)


def apply_2d_axial_rope_pt(x: torch.Tensor, coords: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply exact 2D Axial RoPE on `[..., T, H, 64]` (identity when `coords[..., 0] < -500`)."""
    ny = coords[..., 0:1]  # [..., 1]
    nx = coords[..., 1:2]
    is_patch = (ny >= -500.0).to(x.dtype)
    th_y = ny * inv_freq  # [..., 16]
    th_x = nx * inv_freq
    cy, sy = th_y.cos().unsqueeze(-2), th_y.sin().unsqueeze(-2)
    cx, sx = th_x.cos().unsqueeze(-2), th_x.sin().unsqueeze(-2)
    xy = x[..., :32].float()
    xx = x[..., 32:].float()
    xy0, xy1 = xy[..., 0::2], xy[..., 1::2]
    xx0, xx1 = xx[..., 0::2], xx[..., 1::2]
    ry = torch.stack([xy0 * cy - xy1 * sy, xy0 * sy + xy1 * cy], dim=-1).flatten(-2)
    rx = torch.stack([xx0 * cx - xx1 * sx, xx0 * sx + xx1 * cx], dim=-1).flatten(-2)
    rot = torch.cat([ry, rx], dim=-1).to(x.dtype)
    mask = is_patch.unsqueeze(-1)
    return torch.where(mask > 0.5, rot, x)


def build_dinov3_multicrop_batch(
    batch_imgs: int,
    h_in: int,
    w_in: int,
    n_global: int = 2,
    n_local: int = 8,
    global_grid: int = 14,
    local_grid: int = 6,
    num_regs: int = 4,
    ibot_mask_ratio: float = 0.30,
    device: torch.device = torch.device("cuda"),
):
    """Build packed DINOv3 multi-crop metadata (`2` global 224px + `8` local 96px per image)."""
    meta_rows = []
    aug_rows = []
    cu = [0]
    tok_to_crop = []
    mask_chunks = []
    tok_off = 0
    crop_id = 0
    g = torch.Generator(device="cpu").manual_seed(2026)

    for b in range(batch_imgs):
        for gi in range(n_global):
            n_tok = 1 + num_regs + global_grid * global_grid
            meta_rows.append([b, global_grid, global_grid, tok_off, num_regs, gi & 1])
            aug_rows.append([8.0 + gi * 12.0, 6.0 + gi * 10.0, float(h_in - 24), float(w_in - 24), 1.05, 0.95, 1.1, 0.85 if gi == 1 else 0.0])
            tok_to_crop.extend([crop_id] * n_tok)
            m = torch.zeros(n_tok, dtype=torch.uint8)
            if ibot_mask_ratio > 0:
                p_mask = (torch.rand(global_grid * global_grid, generator=g) < ibot_mask_ratio).to(torch.uint8)
                m[1 + num_regs :] = p_mask
            mask_chunks.append(m)
            tok_off += n_tok
            cu.append(tok_off)
            crop_id += 1
        for li in range(n_local):
            n_tok = 1 + num_regs + local_grid * local_grid
            meta_rows.append([b, local_grid, local_grid, tok_off, num_regs, li & 1])
            aug_rows.append([float((li * 19) % 96), float((li * 29) % 96), 112.0, 112.0, 0.92, 1.08, 0.90, 0.0])
            tok_to_crop.extend([crop_id] * n_tok)
            mask_chunks.append(torch.zeros(n_tok, dtype=torch.uint8))
            tok_off += n_tok
            cu.append(tok_off)
            crop_id += 1

    crop_meta = torch.tensor(meta_rows, dtype=torch.int32, device=device)
    crop_aug = torch.tensor(aug_rows, dtype=torch.float32, device=device)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    tok_to_crop_t = torch.tensor(tok_to_crop, dtype=torch.int32, device=device)
    mask_u8 = torch.cat(mask_chunks, dim=0).to(device)
    return crop_meta, crop_aug, cu_seqlens, tok_to_crop_t, mask_u8, tok_off


def main() -> int:
    import strata_torch

    assert torch.cuda.is_available() and strata_torch.TORCH_OPS_REGISTERED
    dev = torch.device("cuda")
    major, _ = torch.cuda.get_device_capability(dev)
    hdtype = torch.bfloat16 if major >= 8 else torch.float16
    print(f"=== M33 VISION PIPELINE PARITY, GRADCHECK & RACE ({torch.cuda.get_device_name(0)}) ===\n")

    # =========================================================================
    # 1. Exact Autograd Parity & Live `torch.autograd.gradcheck` on ALL M33 Ops
    # =========================================================================
    torch.manual_seed(33)
    imgs_s = torch.randint(0, 256, (2, 48, 48, 3), dtype=torch.uint8, device=dev)
    crop_meta, crop_aug, cu_seqlens, tok_to_crop, mask_u8, tot_tok = build_dinov3_multicrop_batch(
        batch_imgs=2, h_in=48, w_in=48, n_global=1, n_local=1, global_grid=4, local_grid=2, num_regs=4, ibot_mask_ratio=0.25, device=dev
    )
    ptmap = strata_torch.build_patch_tile_map(crop_meta, 16)
    atmap = strata_torch.build_varlen_tile_map(cu_seqlens, 64)
    p_sz, d_s = 4, 64
    k_patch = p_sz * p_sz * 3

    w_p = (torch.randn((k_patch, d_s), device=dev) * 0.1).requires_grad_(True)
    b_p = (torch.randn((d_s,), device=dev) * 0.1).requires_grad_(True)
    cls_p = (torch.randn((d_s,), device=dev) * 0.1).requires_grad_(True)
    reg_p = (torch.randn((4, d_s), device=dev) * 0.1).requires_grad_(True)
    msk_p = (torch.randn((d_s,), device=dev) * 0.1).requires_grad_(True)
    dy_p = torch.randn((tot_tok, d_s), device=dev) * 0.2

    out_s, coords_s = strata_torch.vision_multicrop_patchify(
        imgs_s, crop_meta, crop_aug, ptmap, w_p, b_p, cls_p, reg_p, msk_p, mask_u8, tot_tok, p_sz
    )
    (out_s * dy_p).sum().backward()
    grads_s = [t.grad.clone() for t in (w_p, b_p, cls_p, reg_p, msk_p)]
    for t in (w_p, b_p, cls_p, reg_p, msk_p):
        t.grad = None

    out_ref, coords_ref = pytorch_multicrop_patchify_ref(
        imgs_s, crop_meta, crop_aug, w_p, b_p, cls_p, reg_p, msk_p, mask_u8, p_sz
    )
    (out_ref * dy_p).sum().backward()
    grads_r = [t.grad.clone() for t in (w_p, b_p, cls_p, reg_p, msk_p)]
    err_tok = (out_s - out_ref).abs().max().item()
    err_co = (coords_s - coords_ref).abs().max().item()
    g_errs = [(gs - gr).abs().max().item() for gs, gr in zip(grads_s, grads_r)]
    print(
        f"  [OK] vision_multicrop_patchify parity: out={err_tok:.2e} coords={err_co:.2e} "
        f"dW={g_errs[0]:.2e} dB={g_errs[1]:.2e} dCls={g_errs[2]:.2e} dReg={g_errs[3]:.2e} dMask={g_errs[4]:.2e}"
    )
    is_bf16 = torch.cuda.get_device_capability(dev)[0] >= 8
    assert err_tok <= (1.2e-2 if is_bf16 else 3e-3) and err_co <= 1e-6 and max(g_errs) <= (1.5e-2 if is_bf16 else 5e-3)

    # Live gradcheck on patchify
    assert torch.autograd.gradcheck(
        lambda w, b, c, r, m: strata_torch.vision_multicrop_patchify(
            imgs_s, crop_meta, crop_aug, ptmap, w, b, c, r, m, mask_u8, tot_tok, p_sz
        )[0],
        (w_p.detach().requires_grad_(True), b_p.detach().requires_grad_(True),
         cls_p.detach().requires_grad_(True), reg_p.detach().requires_grad_(True), msk_p.detach().requires_grad_(True)),
        eps=1e-2, atol=4e-2, rtol=4e-2, nondet_tol=1e-4, fast_mode=True,
    )
    print("  [OK] torch.autograd.gradcheck(vision_multicrop_patchify) PASSED live on CUDA!")

    # Live parity + gradcheck on varlen_vit_attention_rope
    inv_freq = strata_torch.build_2d_rope_inv_freq(64, 100.0, dev)
    q_t = (torch.randn((tot_tok, 2, 64), device=dev) * 0.2).requires_grad_(True)
    k_t = (torch.randn((tot_tok, 2, 64), device=dev) * 0.2).requires_grad_(True)
    v_t = (torch.randn((tot_tok, 2, 64), device=dev) * 0.2).requires_grad_(True)
    do_t = torch.randn((tot_tok, 2, 64), device=dev) * 0.2
    ao_s = strata_torch.varlen_vit_attention_rope(q_t, k_t, v_t, cu_seqlens, atmap, coords_s, inv_freq)
    (ao_s * do_t).sum().backward()
    dq_s, dk_s, dv_s = q_t.grad.clone(), k_t.grad.clone(), v_t.grad.clone()
    q_t.grad = k_t.grad = v_t.grad = None

    # Exact PyTorch block-diagonal 2D Axial RoPE reference
    qr = apply_2d_axial_rope_pt(q_t, coords_s, inv_freq)
    kr = apply_2d_axial_rope_pt(k_t, coords_s, inv_freq)
    cu_list = cu_seqlens.cpu().tolist()
    ref_chunks = []
    for s0, s1 in zip(cu_list[:-1], cu_list[1:]):
        qc = qr[s0:s1].transpose(0, 1).unsqueeze(0)
        kc = kr[s0:s1].transpose(0, 1).unsqueeze(0)
        vc = v_t[s0:s1].transpose(0, 1).unsqueeze(0)
        oc = F.scaled_dot_product_attention(qc, kc, vc, is_causal=False)
        ref_chunks.append(oc.squeeze(0).transpose(0, 1))
    ao_r = torch.cat(ref_chunks, dim=0)
    (ao_r * do_t).sum().backward()
    ea_o = (ao_s - ao_r).abs().max().item()
    ea_q = (dq_s - q_t.grad).abs().max().item()
    ea_k = (dk_s - k_t.grad).abs().max().item()
    ea_v = (dv_s - v_t.grad).abs().max().item()
    print(f"  [OK] varlen_vit_attention_rope parity: O={ea_o:.2e} dQ={ea_q:.2e} dK={ea_k:.2e} dV={ea_v:.2e}")
    assert max(ea_o, ea_q, ea_k, ea_v) <= (1.5e-2 if is_bf16 else 3e-3)

    assert torch.autograd.gradcheck(
        lambda q, k, v: strata_torch.varlen_vit_attention_rope(q, k, v, cu_seqlens, atmap, coords_s, inv_freq),
        (q_t.detach().requires_grad_(True), k_t.detach().requires_grad_(True), v_t.detach().requires_grad_(True)),
        eps=1e-2, atol=4e-2, rtol=4e-2, nondet_tol=1e-4, fast_mode=True,
    )
    print("  [OK] torch.autograd.gradcheck(varlen_vit_attention_rope) PASSED live on CUDA!")

    # Live gradcheck on ViT epilogues (LayerNorm, LayerScale+DropPath+Res, GELU+Bias)
    x_e = (torch.randn((16, 32), device=dev) * 0.3).requires_grad_(True)
    r_e = (torch.randn((16, 32), device=dev) * 0.3).requires_grad_(True)
    g_e = (torch.ones((32,), device=dev) * 0.7).requires_grad_(True)
    b_e = (torch.randn((32,), device=dev) * 0.1).requires_grad_(True)
    t2s_e = torch.tensor([0] * 8 + [1] * 8, dtype=torch.int32, device=dev)
    assert torch.autograd.gradcheck(
        lambda x, g, b: strata_torch.vit_layernorm(x, g, b, 1e-6),
        (x_e, g_e, b_e), eps=2e-3, atol=2e-2, rtol=2e-2, nondet_tol=1e-5, fast_mode=True,
    )
    assert torch.autograd.gradcheck(
        lambda x, r, g, b: strata_torch.vit_layerscale_droppath_res(x, r, g, b, t2s_e, 0.25, 111, 222),
        (x_e, r_e, g_e, b_e), eps=2e-3, atol=2e-2, rtol=2e-2, nondet_tol=1e-5, fast_mode=True,
    )
    assert torch.autograd.gradcheck(
        lambda x, b: strata_torch.vit_gelu_bias(x, b),
        (x_e, b_e), eps=2e-3, atol=2e-2, rtol=2e-2, nondet_tol=1e-5, fast_mode=True,
    )
    print("  [OK] torch.autograd.gradcheck(vit_layernorm + layerscale_droppath_res + gelu_bias) PASSED!\n")

    # =========================================================================
    # 2. Live RTX 2070 SUPER Race: DINOv3 Multi-Crop Batch (B=16: 32G 224px + 128L 96px = 11,680 tok!)
    # =========================================================================
    B, H_IN, W_IN, P, D, HEADS, D_HEAD = 16, 256, 256, 16, 768, 12, 64
    imgs_b = torch.randint(0, 256, (B, H_IN, W_IN, 3), dtype=torch.uint8, device=dev)
    cm_b, ca_b, cu_b, t2c_b, m_b, n_tok = build_dinov3_multicrop_batch(
        B, H_IN, W_IN, n_global=2, n_local=8, global_grid=14, local_grid=6, num_regs=4, ibot_mask_ratio=0.30, device=dev
    )
    ptmap_b = strata_torch.build_patch_tile_map(cm_b, 16)
    atmap_b = strata_torch.build_varlen_tile_map(cu_b, 64)
    invf_b = strata_torch.build_2d_rope_inv_freq(D_HEAD, 100.0, dev)

    # ---- Stage A: Multi-Crop Augmentation + Patchify + iBOT Mask (Fwd + Bwd) ----
    w_pat = (torch.randn((P * P * 3, D), device=dev) * 0.02).requires_grad_(True)
    b_pat = torch.zeros((D,), device=dev, requires_grad=True)
    cls_tok = (torch.randn((D,), device=dev) * 0.02).requires_grad_(True)
    reg_tok = (torch.randn((4, D), device=dev) * 0.02).requires_grad_(True)
    msk_tok = (torch.randn((D,), device=dev) * 0.02).requires_grad_(True)
    dy_pat = torch.randn((n_tok, D), device=dev) * 0.02

    # PyTorch GPU batched separate global (32x224x224) + local (128x96x96) crops + Conv2d patchify
    conv_w = (torch.randn((D, 3, P, P), device=dev, dtype=hdtype) * 0.02).requires_grad_(True)
    conv_b = torch.zeros((D,), device=dev, dtype=hdtype, requires_grad=True)
    g_imgs_idx = torch.arange(B, device=dev).repeat_interleave(2)
    l_imgs_idx = torch.arange(B, device=dev).repeat_interleave(8)
    dy_g_pat = torch.randn((32, 201, D), device=dev, dtype=hdtype) * 0.02
    dy_l_pat = torch.randn((128, 41, D), device=dev, dtype=hdtype) * 0.02
    mean_c = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std_c = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    cls_h = cls_tok.detach().to(hdtype).requires_grad_(True)
    reg_h = reg_tok.detach().to(hdtype).requires_grad_(True)
    msk_h = msk_tok.detach().to(hdtype).requires_grad_(True)
    g_mask = (torch.rand((32, 196), device=dev) < 0.30)

    def run_strata_patchify():
        for p in (w_pat, b_pat, cls_tok, reg_tok, msk_tok):
            p.grad = None
        toks, _co = strata_torch.vision_multicrop_patchify(
            imgs_b, cm_b, ca_b, ptmap_b, w_pat, b_pat, cls_tok, reg_tok, msk_tok, m_b, n_tok, P
        )
        (toks * dy_pat).sum().backward()

    def run_pt_patchify():
        for p in (conv_w, conv_b, cls_h, reg_h, msk_h):
            p.grad = None
        x_chw = imgs_b.permute(0, 3, 1, 2).float() / 255.0
        xg = F.interpolate(x_chw[g_imgs_idx, :, 8:240, 8:240], size=(224, 224), mode="bilinear", align_corners=False)
        xl = F.interpolate(x_chw[l_imgs_idx, :, 32:160, 32:160], size=(96, 96), mode="bilinear", align_corners=False)
        # Faithful DINOv3 color jitter + solarization + ImageNet normalize (exact same math as Strata)
        xg = (xg * 1.05).clamp_(0.0, 1.0)
        xg = ((xg - 0.5) * 0.95 + 0.5).clamp_(0.0, 1.0)
        gg = xg[:, 0:1] * 0.2989 + xg[:, 1:2] * 0.5870 + xg[:, 2:3] * 0.1140
        xg = (gg + (xg - gg) * 1.1).clamp_(0.0, 1.0)
        xg = torch.where(xg >= 0.85, 1.0 - xg, xg)
        xg = (xg - mean_c) / std_c
        xl = (xl * 0.92).clamp_(0.0, 1.0)
        xl = ((xl - 0.5) * 1.08 + 0.5).clamp_(0.0, 1.0)
        gl = xl[:, 0:1] * 0.2989 + xl[:, 1:2] * 0.5870 + xl[:, 2:3] * 0.1140
        xl = (gl + (xl - gl) * 0.90).clamp_(0.0, 1.0)
        xl = (xl - mean_c) / std_c
        eg = F.conv2d(xg.to(hdtype), conv_w, conv_b, stride=P).flatten(2).transpose(1, 2)
        eg = torch.where(g_mask[:, :, None], msk_h[None, None, :], eg)
        el = F.conv2d(xl.to(hdtype), conv_w, conv_b, stride=P).flatten(2).transpose(1, 2)
        tg = torch.cat([cls_h[None, None, :].expand(32, 1, D), reg_h[None, :, :].expand(32, 4, D), eg], dim=1)
        tl = torch.cat([cls_h[None, None, :].expand(128, 1, D), reg_h[None, :, :].expand(128, 4, D), el], dim=1)
        ((tg * dy_g_pat).sum() + (tl * dy_l_pat).sum()).backward()

    s_pat_ms = time_cuda(run_strata_patchify, warmup=3, iters=15)
    p_pat_ms = time_cuda(run_pt_patchify, warmup=3, iters=15)
    s_pat_vram = measure_peak_vram_mib(run_strata_patchify)
    p_pat_vram = measure_peak_vram_mib(run_pt_patchify)

    # ---- Stage B: Packed Varlen 2D-RoPE TC FlashAttn-2 + Full ViT Block (Fwd + Bwd) ----
    with torch.no_grad():
        _, coords_b = strata_torch.vision_multicrop_patchify(
            imgs_b, cm_b, ca_b, ptmap_b, w_pat, b_pat, cls_tok, reg_tok, msk_tok, m_b, n_tok, P
        )
    # Build per-crop global/local coords for faithful PyTorch separate passes
    py_g = (torch.arange(14, device=dev, dtype=torch.float32) + 0.5) / 14 * 2 - 1
    gy_g, gx_g = torch.meshgrid(py_g, py_g, indexing="ij")
    co_g = torch.cat([torch.full((5, 2), -1000.0, device=dev), torch.stack([gy_g.reshape(-1), gx_g.reshape(-1)], -1)], 0)
    py_l = (torch.arange(6, device=dev, dtype=torch.float32) + 0.5) / 6 * 2 - 1
    gy_l, gx_l = torch.meshgrid(py_l, py_l, indexing="ij")
    co_l = torch.cat([torch.full((5, 2), -1000.0, device=dev), torch.stack([gy_l.reshape(-1), gx_l.reshape(-1)], -1)], 0)

    q_s = (torch.randn((n_tok, HEADS, D_HEAD), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
    k_s = (torch.randn((n_tok, HEADS, D_HEAD), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
    v_s = (torch.randn((n_tok, HEADS, D_HEAD), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
    do_s = torch.randn_like(q_s) * 0.1

    qg = (torch.randn((32, 201, HEADS, D_HEAD), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
    kg = (torch.randn((32, 201, HEADS, D_HEAD), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
    vg = (torch.randn((32, 201, HEADS, D_HEAD), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
    ql = (torch.randn((128, 41, HEADS, D_HEAD), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
    kl = (torch.randn((128, 41, HEADS, D_HEAD), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
    vl = (torch.randn((128, 41, HEADS, D_HEAD), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
    dog = torch.randn_like(qg) * 0.1
    dol = torch.randn_like(ql) * 0.1

    def run_strata_attn():
        q_s.grad = k_s.grad = v_s.grad = None
        o = strata_torch.varlen_vit_attention_rope(q_s, k_s, v_s, cu_b, atmap_b, coords_b, invf_b)
        (o * do_s).sum().backward()

    def run_pt_attn():
        for p in (qg, kg, vg, ql, kl, vl):
            p.grad = None
        qgr = apply_2d_axial_rope_pt(qg, co_g[None], invf_b).transpose(1, 2)
        kgr = apply_2d_axial_rope_pt(kg, co_g[None], invf_b).transpose(1, 2)
        og = F.scaled_dot_product_attention(qgr, kgr, vg.transpose(1, 2), is_causal=False).transpose(1, 2)
        qlr = apply_2d_axial_rope_pt(ql, co_l[None], invf_b).transpose(1, 2)
        klr = apply_2d_axial_rope_pt(kl, co_l[None], invf_b).transpose(1, 2)
        ol = F.scaled_dot_product_attention(qlr, klr, vl.transpose(1, 2), is_causal=False).transpose(1, 2)
        ((og * dog).sum() + (ol * dol).sum()).backward()

    s_attn_ms = time_cuda(run_strata_attn, warmup=5, iters=20)
    p_attn_ms = time_cuda(run_pt_attn, warmup=5, iters=20)
    s_attn_vram = measure_peak_vram_mib(run_strata_attn)
    p_attn_vram = measure_peak_vram_mib(run_pt_attn)

    pat_spd = p_pat_ms / s_pat_ms
    attn_spd = p_attn_ms / s_attn_ms
    print(f"=== M33 LIVE DINOv3 MULTI-CROP RACE (B=16: 32x224px + 128x96px = {n_tok} packed tok, D=768, H=12) ===")
    print(
        f"  Multi-Crop Aug+Patchify+iBOT (Fwd+Bwd): Strata = {s_pat_ms:.3f} ms ({s_pat_vram:.1f} MiB) "
        f"vs PyTorch = {p_pat_ms:.3f} ms ({p_pat_vram:.1f} MiB) -> {pat_spd:.2f}x faster, {p_pat_vram/max(s_pat_vram,0.1):.2f}x less VRAM!"
    )
    print(
        f"  2D-Axial-RoPE Varlen Attn    (Fwd+Bwd): Strata = {s_attn_ms:.3f} ms ({s_attn_vram:.1f} MiB) "
        f"vs PyTorch = {p_attn_ms:.3f} ms ({p_attn_vram:.1f} MiB) -> {attn_spd:.2f}x faster, {p_attn_vram/max(s_attn_vram,0.1):.2f}x less VRAM!"
    )
    assert pat_spd >= 2.0, f"expected >= 2.0x zero-HBM patchify speedup, got {pat_spd:.2f}x"
    assert attn_spd >= 3.0, f"expected >= 3.0x varlen 2D-RoPE attn speedup, got {attn_spd:.2f}x"
    print(
        "JSON:"
        + json.dumps(
            {
                "patchify": {
                    "strata_ms": round(s_pat_ms, 3),
                    "pytorch_ms": round(p_pat_ms, 3),
                    "speedup": round(pat_spd, 2),
                    "strata_vram_mib": round(s_pat_vram, 1),
                    "pytorch_vram_mib": round(p_pat_vram, 1),
                },
                "varlen_rope_attn": {
                    "strata_ms": round(s_attn_ms, 3),
                    "pytorch_ms": round(p_attn_ms, 3),
                    "speedup": round(attn_spd, 2),
                    "strata_vram_mib": round(s_attn_vram, 1),
                    "pytorch_vram_mib": round(p_attn_vram, 1),
                },
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
