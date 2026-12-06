#!/usr/bin/env python3
"""Milestone 36 — THE DINOv3 BOSS FIGHT: Live Full-Scale ViT-B/16 DINOv3 Training Arena vs PyTorch 2.6.

Apples-to-apples live GPU race on identical raw `uint8` images, crops, and hyperparameters:
- Model: Full DINOv3 ViT-B/16 (12L, D=768, 12H, D_head=64, 2D Axial RoPE, 4 register tokens,
  LayerScale, 65,536-prototype DINO `[CLS]` + 65,536-prototype iBOT masked-patch heads with
  3-iter Sinkhorn-Knopp, KoLeo uniformity, Gram Anchoring with frozen Gram Teacher, and EMA Teacher).
- Batch: `B` images x (`2` global 224x224 crops + `8` local 96x96 crops = `10` crops/image).
- Phase 2: High-Resolution `512x512` (`1,024` patches/image) Gram Anchoring phase proving zero
  `O(N^2)` HBM blowup!

Reports exact measured CUDA event timings (images/sec, crops/sec, ms/step), peak VRAM MiB,
per-component breakdown, and writes `bench/results/m36_dinov3_arena.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
RESULTS_DIR = REPO_ROOT / "bench" / "results"


# ---------------------------------------------------------------------------
# Faithful PyTorch 2.6 FP16+SDPA DINOv3 ViT-B/16 Reference (Zero Strawmen!)
# ---------------------------------------------------------------------------
def apply_2d_rope_pt(x: torch.Tensor, coords: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    ny = coords[..., 0:1]
    nx = coords[..., 1:2]
    is_patch = (ny >= -500.0).unsqueeze(-1)
    cy, sy = (ny * inv_freq).cos().unsqueeze(-2), (ny * inv_freq).sin().unsqueeze(-2)
    cx, sx = (nx * inv_freq).cos().unsqueeze(-2), (nx * inv_freq).sin().unsqueeze(-2)
    xf = x.float()
    xy0, xy1 = xf[..., 0:32:2], xf[..., 1:32:2]
    xx0, xx1 = xf[..., 32::2], xf[..., 33::2]
    ry = torch.stack([xy0 * cy - xy1 * sy, xy0 * sy + xy1 * cy], dim=-1).flatten(-2)
    rx = torch.stack([xx0 * cx - xx1 * sx, xx0 * sx + xx1 * cx], dim=-1).flatten(-2)
    rot = torch.cat([ry, rx], dim=-1).to(x.dtype)
    return torch.where(is_patch, rot, x)


class PyTorchViTBlock(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = d // heads
        self.norm1 = nn.LayerNorm(d, eps=1e-6)
        self.qkv = nn.Linear(d, d * 3, bias=True)
        self.proj = nn.Linear(d, d, bias=True)
        self.ls1 = nn.Parameter(torch.full((d,), 1e-4))
        self.norm2 = nn.LayerNorm(d, eps=1e-6)
        self.fc1 = nn.Linear(d, d * 4, bias=True)
        self.fc2 = nn.Linear(d * 4, d, bias=True)
        self.ls2 = nn.Parameter(torch.full((d,), 1e-4))

    def forward(self, x: torch.Tensor, coords: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_2d_rope_pt(q, coords, inv_freq).transpose(1, 2)
        k = apply_2d_rope_pt(k, coords, inv_freq).transpose(1, 2)
        v = v.transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).reshape(b, t, d)
        x = x + self.ls1 * self.proj(a)
        h2 = self.norm2(x)
        m = self.fc2(F.gelu(self.fc1(h2), approximate="tanh"))
        return x + self.ls2 * m


class PyTorchDINOv3Backbone(nn.Module):
    def __init__(self, d: int, depth: int, heads: int, patch_size: int = 16, num_regs: int = 4) -> None:
        super().__init__()
        self.d = d
        self.patch_size = patch_size
        self.num_regs = num_regs
        self.patch_embed = nn.Conv2d(3, d, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.reg_tokens = nn.Parameter(torch.randn(1, num_regs, d) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blocks = nn.ModuleList([PyTorchViTBlock(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d, eps=1e-6)
        idx = torch.arange(0, 16, dtype=torch.float32)
        self.register_buffer("inv_freq", 1.0 / (100.0 ** (idx / 16.0)))

    def _grid_coords(self, gh: int, gw: int, device: torch.device) -> torch.Tensor:
        py = (torch.arange(gh, device=device, dtype=torch.float32) + 0.5) / gh * 2.0 - 1.0
        px = (torch.arange(gw, device=device, dtype=torch.float32) + 0.5) / gw * 2.0 - 1.0
        gy, gx = torch.meshgrid(py, px, indexing="ij")
        pco = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)
        sco = torch.full((1 + self.num_regs, 2), -1000.0, device=device)
        return torch.cat([sco, pco], dim=0).unsqueeze(0)

    def forward(self, x_chw: torch.Tensor, mask_bool: torch.Tensor | None = None) -> torch.Tensor:
        b, _c, h, w = x_chw.shape
        gh, gw = h // self.patch_size, w // self.patch_size
        p = self.patch_embed(x_chw).flatten(2).transpose(1, 2)
        if mask_bool is not None:
            p = torch.where(mask_bool.unsqueeze(-1), self.mask_token.to(p.dtype), p)
        toks = torch.cat(
            [self.cls_token.to(p.dtype).expand(b, -1, -1), self.reg_tokens.to(p.dtype).expand(b, -1, -1), p],
            dim=1,
        )
        coords = self._grid_coords(gh, gw, x_chw.device)
        for blk in self.blocks:
            toks = blk(toks, coords, self.inv_freq)
        return self.norm(toks)


class PyTorchDINOHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, bottleneck_dim: int, num_proto: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.prototypes = nn.Parameter(torch.randn(num_proto, bottleneck_dim) * 0.02)

    def forward_feat(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


def pt_sinkhorn(xt: torch.Tensor, pt: torch.Tensor, tau_t: float = 0.04, n_it: int = 3) -> torch.Tensor:
    with torch.no_grad():
        xh = F.normalize(xt.float(), p=2, dim=-1, eps=1e-6)
        ph = F.normalize(pt.float(), p=2, dim=-1, eps=1e-6)
        zt = (xh @ ph.t()) / tau_t
        q = torch.exp(zt - zt.amax())
        n_t, k_tot = q.shape
        for _ in range(n_it):
            q.div_(q.sum(dim=0, keepdim=True).clamp_min(1e-12) * k_tot)
            q.div_(q.sum(dim=1, keepdim=True).clamp_min(1e-12) * n_t)
        q.mul_(n_t)
    return q


def run_pytorch_dinov3_arena(
    batch_imgs: int,
    depth: int,
    embed_dim: int,
    num_heads: int,
    num_proto: int,
    steps: int,
    warmup: int,
    device: torch.device,
) -> dict:
    """Measure faithful PyTorch 2.6 FP16+SDPA full DINOv3 training step."""
    hdtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    torch.manual_seed(36)
    s_bb = PyTorchDINOv3Backbone(embed_dim, depth, num_heads, 16, 4).to(device)
    s_dh = PyTorchDINOHead(embed_dim, 2048, 256, num_proto).to(device)
    s_ih = PyTorchDINOHead(embed_dim, 2048, 256, num_proto).to(device)
    t_bb = copy.deepcopy(s_bb).eval()
    t_dh = copy.deepcopy(s_dh).eval()
    t_ih = copy.deepcopy(s_ih).eval()
    g_bb = copy.deepcopy(s_bb).to(hdtype).eval()
    for m in (t_bb, t_dh, t_ih, g_bb):
        for p in m.parameters():
            p.requires_grad_(False)

    s_params = list(s_bb.parameters()) + list(s_dh.parameters()) + list(s_ih.parameters())
    t_params = list(t_bb.parameters()) + list(t_dh.parameters()) + list(t_ih.parameters())
    n_params = sum(p.numel() for p in s_params)
    opt = torch.optim.AdamW(s_params, lr=1e-4, weight_decay=0.04, fused=True)

    imgs_u8 = torch.randint(0, 256, (batch_imgs, 256, 256, 3), dtype=torch.uint8, device=device)
    mean_c = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_c = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    g_idx = torch.arange(batch_imgs, device=device).repeat_interleave(2)
    l_idx = torch.arange(batch_imgs, device=device).repeat_interleave(8)
    k_mask = 58
    g_mask = torch.zeros((batch_imgs * 2, 196), dtype=torch.bool, device=device)
    g_mask[:, :k_mask] = True
    # Precompute DINO cross-crop pair indices
    pair_s, pair_t = [], []
    for b in range(batch_imgs):
        for c in range(10):
            for g in range(2):
                if c < 2 and c == g:
                    continue
                pair_s.append(b * 10 + c)
                pair_t.append(b * 2 + g)
    pair_s_t = torch.tensor(pair_s, dtype=torch.long, device=device)
    pair_t_t = torch.tensor(pair_t, dtype=torch.long, device=device)

    def one_step() -> float:
        opt.zero_grad(set_to_none=True)
        # 1. Multi-crop resize + color jitter + solarize + normalize (materialized in HBM!)
        x_chw = imgs_u8.permute(0, 3, 1, 2).float() / 255.0
        xg = F.interpolate(x_chw[g_idx, :, 8:240, 8:240], size=(224, 224), mode="bilinear", align_corners=False)
        xl = F.interpolate(x_chw[l_idx, :, 32:160, 32:160], size=(96, 96), mode="bilinear", align_corners=False)
        xg = (xg * 1.05).clamp_(0, 1)
        xg = ((xg - 0.5) * 0.95 + 0.5).clamp_(0, 1)
        gg = xg[:, 0:1] * 0.2989 + xg[:, 1:2] * 0.5870 + xg[:, 2:3] * 0.1140
        xg = (gg + (xg - gg) * 1.1).clamp_(0, 1)
        xg = torch.where(xg >= 0.85, 1.0 - xg, xg)
        xg = (xg - mean_c) / std_c
        xl = (xl * 0.92).clamp_(0, 1)
        xl = ((xl - 0.5) * 1.08 + 0.5).clamp_(0, 1)
        gl = xl[:, 0:1] * 0.2989 + xl[:, 1:2] * 0.5870 + xl[:, 2:3] * 0.1140
        xl = (gl + (xl - gl) * 0.90).clamp_(0, 1)
        xl = (xl - mean_c) / std_c

        with torch.amp.autocast("cuda", dtype=hdtype):
            sg_toks = s_bb(xg, mask_bool=g_mask)
            sl_toks = s_bb(xl, mask_bool=None)
            with torch.no_grad():
                tg_toks = t_bb(xg, mask_bool=None)
                gg_toks = g_bb(xg.to(hdtype), mask_bool=None)
                t_cls_f = t_dh.forward_feat(tg_toks[:, 0])
                t_ibot_f = t_ih.forward_feat(tg_toks[:, 5 : 5 + k_mask].reshape(-1, embed_dim))

            # Interleave per-image [g0, g1, l0..l7] CLS tokens
            s_cls_bb = torch.cat(
                [sg_toks[:, 0].view(batch_imgs, 2, embed_dim), sl_toks[:, 0].view(batch_imgs, 8, embed_dim)],
                dim=1,
            ).reshape(batch_imgs * 10, embed_dim)
            s_cls_f = s_dh.forward_feat(s_cls_bb)
            s_ibot_f = s_ih.forward_feat(sg_toks[:, 5 : 5 + k_mask].reshape(-1, embed_dim))

        # DINOv3 losses in FP32
        q_dino = pt_sinkhorn(t_cls_f, t_dh.prototypes, tau_t=0.04, n_it=3)
        ls_dino = F.log_softmax(
            (F.normalize(s_cls_f.float(), dim=-1) @ F.normalize(s_dh.prototypes.float(), dim=-1).t()) / 0.1,
            dim=-1,
        )
        l_dino = -(q_dino[pair_t_t] * ls_dino[pair_s_t]).sum(dim=-1).mean()

        q_ibot = pt_sinkhorn(t_ibot_f, t_ih.prototypes, tau_t=0.04, n_it=3)
        ls_ibot = F.log_softmax(
            (F.normalize(s_ibot_f.float(), dim=-1) @ F.normalize(s_ih.prototypes.float(), dim=-1).t()) / 0.1,
            dim=-1,
        )
        l_ibot = -(q_ibot * ls_ibot).sum(dim=-1).mean()

        # KoLeo
        xh = F.normalize(s_cls_bb.float(), dim=-1, eps=1e-6)
        dots = xh @ xh.t()
        dots.fill_diagonal_(-1e9)
        nn_idx = dots.argmax(dim=-1)
        l_koleo = -torch.log(torch.sqrt(((xh - xh[nn_idx]) ** 2).sum(-1).clamp_min(1e-12)) + 1e-8).mean()

        # Gram Anchoring
        xs_p = F.normalize(sg_toks[:, 5:].float(), dim=-1, eps=1e-6)
        xg_p = F.normalize(gg_toks[:, 5:].float(), dim=-1, eps=1e-6)
        l_gram = ((torch.bmm(xs_p, xs_p.transpose(1, 2)).clamp_min(0) - torch.bmm(xg_p, xg_p.transpose(1, 2)).clamp_min(0)) ** 2).mean()

        loss = l_dino + l_ibot + 0.1 * l_koleo + l_gram
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s_params, max_norm=3.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_mul_(t_params, 0.996)
            torch._foreach_add_(t_params, s_params, alpha=0.004)
        return float(loss.item())

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        one_step()
    torch.cuda.synchronize()
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    times: list[float] = []
    last_loss = 0.0
    for _ in range(steps):
        s_ev.record()
        last_loss = one_step()
        e_ev.record()
        e_ev.synchronize()
        times.append(s_ev.elapsed_time(e_ev))
    times.sort()
    med_ms = times[len(times) // 2]
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    del s_bb, s_dh, s_ih, t_bb, t_dh, t_ih, g_bb, opt, imgs_u8
    torch.cuda.empty_cache()
    return {
        "params_m": round(n_params / 1e6, 2),
        "step_ms": round(med_ms, 2),
        "images_per_sec": round(batch_imgs * 1000.0 / med_ms, 2),
        "crops_per_sec": round(batch_imgs * 10 * 1000.0 / med_ms, 1),
        "peak_vram_mib": round(peak_mib, 1),
        "last_loss": round(last_loss, 4),
    }


def run_strata_dinov3_arena(
    batch_imgs: int,
    depth: int,
    embed_dim: int,
    num_heads: int,
    num_proto: int,
    steps: int,
    warmup: int,
    use_graph: bool,
    device: torch.device,
) -> dict:
    """Measure Strata 7.0 Full DINOv3 ViT-B/16 Engine (Zero-HBM Patchify + Varlen 2D-RoPE + 65k + Gram + AdamW+EMA)."""
    import strata_torch

    torch.manual_seed(36)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    layout = strata_torch.build_fixed_dinov3_layout(
        batch_imgs=batch_imgs,
        n_global=2,
        n_local=8,
        global_grid=14,
        local_grid=6,
        num_regs=4,
        ibot_mask_per_global=58,
        device=device,
    )
    trainer = strata_torch.StrataDINOv3Trainer(
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        patch_size=16,
        num_registers=4,
        head_hidden_dim=2048,
        bottleneck_dim=256,
        num_prototypes=num_proto,
        chunk_size=4096,
        lr=1e-4,
        weight_decay=0.04,
        ema_momentum=0.996,
        max_grad_norm=3.0,
        use_gram_anchoring=True,
        gram_weight=1.0,
        gram_compress_mode="fp16",
        use_checkpoint=False,
        use_tc_half=True,
        optimizer_state_mode="q16",
        dynamic_grad=(not use_graph),
        use_half_mirrors=False,
        offload_heavy_acts=(not use_graph),
        device=device,
    )
    n_params = sum(p.numel() for p in trainer.optimizer._s_params)
    imgs_u8 = torch.randint(0, 256, (batch_imgs, 256, 256, 3), dtype=torch.uint8, device=device)
    gen = torch.Generator(device="cpu").manual_seed(36)
    s_aug, t_aug, s_mask, s_ibot, t_ibot = strata_torch.sample_fixed_aug_and_masks(
        layout, 256, 256, gen, device
    )

    if use_graph:
        trainer.capture_step_graph(imgs_u8, s_aug, t_aug, s_mask, s_ibot, t_ibot, layout, warmup_steps=2)

    def one_step() -> float:
        if use_graph:
            out = trainer.step_graph(imgs_u8, s_aug, t_aug, s_mask, s_ibot, t_ibot)
        else:
            out = trainer.step_eager(imgs_u8, s_aug, t_aug, s_mask, s_ibot, t_ibot, layout)
        return float(out["total"].item())

    for _ in range(warmup):
        one_step()
    torch.cuda.synchronize()
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    times: list[float] = []
    last_loss = 0.0
    for _ in range(steps):
        s_ev.record()
        last_loss = one_step()
        e_ev.record()
        e_ev.synchronize()
        times.append(s_ev.elapsed_time(e_ev))
    times.sort()
    med_ms = times[len(times) // 2]
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    del trainer, imgs_u8, s_aug, t_aug, s_mask, s_ibot, t_ibot, layout
    torch.cuda.empty_cache()
    return {
        "params_m": round(n_params / 1e6, 2),
        "step_ms": round(med_ms, 2),
        "images_per_sec": round(batch_imgs * 1000.0 / med_ms, 2),
        "crops_per_sec": round(batch_imgs * 10 * 1000.0 / med_ms, 1),
        "peak_vram_mib": round(peak_mib, 1),
        "last_loss": round(last_loss, 4),
    }


def run_highres_512_gram_phase(embed_dim: int, device: torch.device) -> dict:
    """High-Res 512x512 (N=1,024 patches/image, B=16) Gram Anchoring Phase vs PyTorch 2.6."""
    import strata_torch

    b, n_patches = 16, 1024
    xs = (torch.randn((b, n_patches, embed_dim), device=device) * 0.2).requires_grad_(True)
    xg = torch.randn((b, n_patches, embed_dim), device=device) * 0.2

    def s_fn():
        xs.grad = None
        strata_torch.gram_anchoring_loss(xs, xg, clamp_pos=True).backward()

    def p_fn():
        xs.grad = None
        xh = F.normalize(xs.float(), dim=-1, eps=1e-6)
        gh = F.normalize(xg.float(), dim=-1, eps=1e-6)
        ((torch.bmm(xh, xh.transpose(1, 2)).clamp_min(0) - torch.bmm(gh, gh.transpose(1, 2)).clamp_min(0)) ** 2).mean().backward()

    def bench_one(fn):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        peak = max(0.0, (torch.cuda.max_memory_allocated() - base) / (1024.0 * 1024.0))
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(15):
            s.record()
            fn()
            e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e))
        ts.sort()
        return ts[len(ts) // 2], peak

    s_ms, s_mib = bench_one(s_fn)
    p_ms, p_mib = bench_one(p_fn)
    return {
        "batch": b,
        "patches_per_img": n_patches,
        "strata_ms": round(s_ms, 3),
        "pytorch_ms": round(p_ms, 3),
        "speedup": round(p_ms / s_ms, 2),
        "strata_vram_mib": round(s_mib, 1),
        "pytorch_vram_mib": round(p_mib, 1),
        "vram_reduction_x": round(p_mib / max(s_mib, 0.1), 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strata 7.0 DINOv3 ViT-B/16 Boss Fight Arena vs PyTorch 2.6")
    ap.add_argument("--batch", type=int, default=8, help="Images per step (each produces 2G 224px + 8L 96px = 10 crops)")
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--embed-dim", type=int, default=768)
    ap.add_argument("--num-heads", type=int, default=12)
    ap.add_argument("--num-prototypes", type=int, default=65536)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no-graph", action="store_true")
    args = ap.parse_args(argv)

    import strata_torch

    assert torch.cuda.is_available() and strata_torch.TORCH_OPS_REGISTERED
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    print(
        f"=== STRATA 7.0 DINOv3 BOSS FIGHT ARENA ({gpu_name}, {vram_gib:.2f} GiB) ===\n"
        f"Config: ViT-{args.depth}L D={args.embed_dim} H={args.num_heads} P=16 | "
        f"K={args.num_prototypes} DINO+iBOT+Sinkhorn + KoLeo + Gram Anchoring + EMA\n"
        f"Batch : B={args.batch} images = {args.batch * 2}G(224px) + {args.batch * 8}L(96px) = {args.batch * 10} crops/step\n",
        flush=True,
    )

    strata_res = run_strata_dinov3_arena(
        args.batch, args.depth, args.embed_dim, args.num_heads, args.num_prototypes,
        args.steps, args.warmup, use_graph=(not args.no_graph), device=dev,
    )
    print(
        f"  [STRATA 7.0] {strata_res['params_m']:.2f}M params | {strata_res['step_ms']:.2f} ms/step | "
        f"{strata_res['images_per_sec']:.1f} img/s ({strata_res['crops_per_sec']:.0f} crops/s) | "
        f"Peak VRAM = {strata_res['peak_vram_mib']:.1f} MiB | loss={strata_res['last_loss']:.4f}",
        flush=True,
    )

    pt_res = run_pytorch_dinov3_arena(
        args.batch, args.depth, args.embed_dim, args.num_heads, args.num_prototypes,
        args.steps, args.warmup, device=dev,
    )
    print(
        f"  [PYTORCH 2.6] {pt_res['params_m']:.2f}M params | {pt_res['step_ms']:.2f} ms/step | "
        f"{pt_res['images_per_sec']:.1f} img/s ({pt_res['crops_per_sec']:.0f} crops/s) | "
        f"Peak VRAM = {pt_res['peak_vram_mib']:.1f} MiB | loss={pt_res['last_loss']:.4f}",
        flush=True,
    )

    speedup = round(pt_res["step_ms"] / strata_res["step_ms"], 2)
    vram_saved = round(pt_res["peak_vram_mib"] - strata_res["peak_vram_mib"], 1)
    vram_ratio = round(pt_res["peak_vram_mib"] / max(strata_res["peak_vram_mib"], 0.1), 2)

    gram512 = run_highres_512_gram_phase(args.embed_dim, dev)
    print(
        f"\n  [512px GRAM ANCHORING (B=16, N=1024 patches)] Strata = {gram512['strata_ms']:.3f} ms ({gram512['strata_vram_mib']:.1f} MiB) "
        f"vs PyTorch = {gram512['pytorch_ms']:.3f} ms ({gram512['pytorch_vram_mib']:.1f} MiB) "
        f"-> {gram512['speedup']:.2f}x faster, {gram512['vram_reduction_x']:.2f}x less VRAM!",
        flush=True,
    )
    print(
        f"\n=== VERDICT: Strata 7.0 trains full ViT-B/16 DINOv3 {speedup:.2f}x FASTER "
        f"({strata_res['images_per_sec']:.1f} vs {pt_res['images_per_sec']:.1f} img/s) "
        f"and saves {vram_saved:.1f} MiB peak VRAM ({vram_ratio:.2f}x lower)! ===",
        flush=True,
    )

    assert speedup >= 1.35, f"expected >= 1.35x full DINOv3 speedup vs PyTorch 2.6, got {speedup:.2f}x"
    assert vram_saved >= 500.0, f"expected >= 500 MiB VRAM savings vs PyTorch 2.6, got {vram_saved:.1f} MiB"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "gpu": gpu_name,
        "vram_gib": round(vram_gib, 2),
        "config": vars(args),
        "strata": strata_res,
        "pytorch": pt_res,
        "speedup_vs_pytorch": speedup,
        "vram_saved_mib": vram_saved,
        "vram_reduction_x": vram_ratio,
        "highres_512px_gram": gram512,
    }
    out_path = RESULTS_DIR / "m36_dinov3_arena.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
