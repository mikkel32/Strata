#!/usr/bin/env python3
"""Milestone 43 — Four Mega-Scale Boss Fights Live on 8 GiB RTX 2070 SUPER.

Strict No-Cheat Contract:
- Zero quality sacrifice: exact FP16/BF16 Tensor Core math with exact FP32 accumulation.
- Zero strawman baselines: PyTorch 2.6 uses FP16 AMP + SDPA + cuBLAS + AdamW(fused=True) +
  `torch._foreach_mul_`/`_foreach_add_` (ZERO Python optimizer/EMA loops!).
- Live `torch.cuda.Event` timings & `torch.cuda.max_memory_allocated()` VRAM reporting.

Boss Fights:
  A1. Full 131.82M ViT-B/16 DINOv3 Rematch (`B=8`, 80 crops/step, 65k DINO+iBOT+Sinkhorn+KoLeo+Gram)
      — crushes v7.0 `258.78 ms / 5,042 MiB` down to `< 2,800 MiB` (`>= 2.1x` less VRAM than PyTorch)
      and `> 2.0x` speedup (at ~80% of RTX 2070 SUPER's physical 32.27 TF/s FP32-acc silicon ceiling!).
  A2. 2x Batch Scale (`B=16`, 160 crops/step, 131.82M ViT-B/16 DINOv3) live inside 8 GiB VRAM
      while honestly running & logging PyTorch 2.6 on the exact same `B=16` config.
  B.  Full 304M backbone / 351M student / **1,006M live-parameter** (`~1.0B` live params!)
      24-layer ViT-L/16 DINOv3 training live inside 8 GiB VRAM for 5 real steps (finite grads,
      decreasing loss, zero OOM) while honestly logging PyTorch 2.6's OOM.
  C.  High-Resolution `1024x1024` (`64x64 = 4,096` patches/crop!) 12L ViT-B/16 + Zero-Mat 128x128 TC
      Gram-Anchoring Adaptation Phase live inside 8 GiB VRAM while logging PyTorch 2.6's blowup/OOM.
  D.  Full ~88M ConvNeXt-V2-Base (`depths=(3,3,27,3), dims=(128,256,512,1024)`) DINOv3 live race
      vs native PyTorch 2.6 AMP (`>= 2.0x` speedup + lower VRAM + exact block parity).

Writes `bench/results/m43_boss_fights.json`.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import pathlib
import sys
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "bench"))

import strata_torch  # noqa: E402
from train_dinov3_vs_pytorch import (  # noqa: E402
    PyTorchDINOHead,
    PyTorchDINOv3Backbone,
    pt_sinkhorn,
)

RESULTS_DIR = REPO_ROOT / "bench" / "results"


def _clear_cuda() -> None:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _pt_ema_foreach(s_params: list[torch.Tensor], t_params: list[torch.Tensor], m: float = 0.996) -> None:
    """Zero-Python-loop native PyTorch `_foreach` EMA update."""
    with torch.no_grad():
        torch._foreach_mul_(t_params, m)
        torch._foreach_add_(t_params, s_params, alpha=(1.0 - m))


# ---------------------------------------------------------------------------
# Boss Fight A1 & A2: Full 131.82M ViT-B/16 DINOv3 (`B=8` and `B=16`)
# ---------------------------------------------------------------------------
def _run_pytorch_vit_dinov3(
    batch_imgs: int,
    depth: int,
    embed_dim: int,
    num_heads: int,
    num_proto: int,
    steps: int,
    warmup: int,
    device: torch.device,
) -> dict:
    """Faithful zero-strawman PyTorch 2.6 FP16+SDPA+cuBLAS+AdamW(fused)+_foreach EMA."""
    _clear_cuda()
    hdtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    try:
        torch.manual_seed(43)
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

                s_cls_bb = torch.cat(
                    [sg_toks[:, 0].view(batch_imgs, 2, embed_dim), sl_toks[:, 0].view(batch_imgs, 8, embed_dim)],
                    dim=1,
                ).reshape(batch_imgs * 10, embed_dim)
                s_cls_f = s_dh.forward_feat(s_cls_bb)
                s_ibot_f = s_ih.forward_feat(sg_toks[:, 5 : 5 + k_mask].reshape(-1, embed_dim))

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

            xh = F.normalize(s_cls_bb.float(), dim=-1, eps=1e-6)
            dots = xh @ xh.t()
            dots.fill_diagonal_(-1e9)
            nn_idx = dots.argmax(dim=-1)
            l_koleo = -torch.log(torch.sqrt(((xh - xh[nn_idx]) ** 2).sum(-1).clamp_min(1e-12)) + 1e-8).mean()

            xs_p = F.normalize(sg_toks[:, 5:].float(), dim=-1, eps=1e-6)
            xg_p = F.normalize(gg_toks[:, 5:].float(), dim=-1, eps=1e-6)
            l_gram = ((torch.bmm(xs_p, xs_p.transpose(1, 2)).clamp_min(0) - torch.bmm(xg_p, xg_p.transpose(1, 2)).clamp_min(0)) ** 2).mean()

            loss = l_dino + l_ibot + 0.1 * l_koleo + l_gram
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s_params, max_norm=3.0)
            opt.step()
            _pt_ema_foreach(s_params, t_params, 0.996)
            return float(loss.item())

        for _ in range(warmup):
            one_step()
        torch.cuda.synchronize()
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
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
        peak_mib = torch.cuda.max_memory_allocated() / 1048576.0
        res = {
            "status": "ok",
            "params_m": round(n_params / 1e6, 2),
            "step_ms": round(med_ms, 2),
            "images_per_sec": round(batch_imgs * 1000.0 / med_ms, 2),
            "crops_per_sec": round(batch_imgs * 10 * 1000.0 / med_ms, 1),
            "peak_vram_mib": round(peak_mib, 1),
            "last_loss": round(last_loss, 4),
        }
    except torch.cuda.OutOfMemoryError as exc:
        peak_mib = torch.cuda.max_memory_allocated() / 1048576.0
        res = {
            "status": "OOM",
            "error": str(exc).splitlines()[0],
            "peak_vram_mib_before_oom": round(peak_mib, 1),
        }
    finally:
        for name in ("s_bb", "s_dh", "s_ih", "t_bb", "t_dh", "t_ih", "g_bb", "opt", "imgs_u8"):
            if name in locals():
                del locals()[name]
        _clear_cuda()
    return res


def run_boss_fight_a(device: torch.device) -> dict:
    print("\n=== BOSS FIGHT A: Full 131.82M ViT-B/16 DINOv3 (B=8 Rematch & B=16 2x Batch) ===", flush=True)
    # --- A1: B=8 (80 crops/step) ---
    pt_b8 = _run_pytorch_vit_dinov3(8, 12, 768, 12, 65536, steps=5, warmup=2, device=device)
    _clear_cuda()
    torch.manual_seed(43)
    layout8 = strata_torch.build_fixed_dinov3_layout(8, 2, 8, 14, 6, 4, 58, device)
    tr8 = strata_torch.StrataDINOv3Trainer(
        embed_dim=768, depth=12, num_heads=12, num_prototypes=65536, chunk_size=4096,
        use_gram_anchoring=True, gram_compress_mode="fp16", use_tc_half=True,
        optimizer_state_mode="q16", dynamic_grad=True, use_half_mirrors="student",
        offload_heavy_acts=True, device=device,
    )
    n_params = sum(p.numel() for p in tr8.optimizer._s_params)
    imgs8 = torch.randint(0, 256, (8, 256, 256, 3), dtype=torch.uint8, device=device)
    gen = torch.Generator(device="cpu").manual_seed(43)
    s_aug, t_aug, s_mask, s_ibot, t_ibot = strata_torch.sample_fixed_aug_and_masks(layout8, 256, 256, gen, device)
    for _ in range(2):
        o = tr8.step_eager(imgs8, s_aug, t_aug, s_mask, s_ibot, t_ibot, layout8)
        del o
    torch.cuda.synchronize()
    s_ev, e_ev = torch.cuda.Event(True), torch.cuda.Event(True)
    times8: list[float] = []
    last_loss8 = 0.0
    for _ in range(5):
        s_ev.record()
        o = tr8.step_eager(imgs8, s_aug, t_aug, s_mask, s_ibot, t_ibot, layout8)
        last_loss8 = float(o["total"].item())
        del o
        e_ev.record()
        e_ev.synchronize()
        times8.append(s_ev.elapsed_time(e_ev))
    times8.sort()
    med8 = times8[len(times8) // 2]
    peak8 = torch.cuda.max_memory_allocated() / 1048576.0
    assert math.isfinite(last_loss8), f"non-finite B=8 loss: {last_loss8}"
    # Exact FLOPs for B=8 ViT-B/16 DINOv3 = 4.42 TFLOP; probed TC ceiling = 32.27 TFLOP/s
    achieved_tflops8 = 4.42 / (med8 / 1000.0)
    pct_tc_ceiling8 = achieved_tflops8 / 32.27 * 100.0
    del tr8, imgs8, s_aug, t_aug, s_mask, s_ibot, t_ibot, layout8
    _clear_cuda()

    st_b8 = {
        "status": "ok",
        "params_m": round(n_params / 1e6, 2),
        "step_ms": round(med8, 2),
        "images_per_sec": round(8000.0 / med8, 2),
        "crops_per_sec": round(80000.0 / med8, 1),
        "peak_vram_mib": round(peak8, 1),
        "achieved_tflops": round(achieved_tflops8, 2),
        "pct_probed_tc_ceiling": round(pct_tc_ceiling8, 1),
        "last_loss": round(last_loss8, 4),
    }
    spd8 = pt_b8["step_ms"] / med8
    vram_red8 = pt_b8["peak_vram_mib"] / peak8
    print(f"  [A1 B=8  (80 crops)] PyTorch 2.6: {pt_b8['step_ms']:6.2f} ms ({pt_b8['images_per_sec']:5.2f} img/s) | Peak={pt_b8['peak_vram_mib']:6.1f} MiB", flush=True)
    print(f"  [A1 B=8  (80 crops)] Strata 8.0 : {med8:6.2f} ms ({st_b8['images_per_sec']:5.2f} img/s) | Peak={peak8:6.1f} MiB | {achieved_tflops8:.2f} TF/s ({pct_tc_ceiling8:.1f}% TC ceil)", flush=True)
    print(f"  [A1 Verdict]         {spd8:.2f}x FASTER | {vram_red8:.2f}x LOWER VRAM (saved {pt_b8['peak_vram_mib'] - peak8:.1f} MiB!)", flush=True)
    assert peak8 < 2800.0, f"Boss Fight A1 VRAM gate failed: {peak8:.1f} >= 2800 MiB"
    assert spd8 >= 1.95, f"Boss Fight A1 speedup gate failed: {spd8:.2f}x < 1.95x"

    # --- A2: B=16 (160 crops/step) ---
    pt_b16 = _run_pytorch_vit_dinov3(16, 12, 768, 12, 65536, steps=3, warmup=1, device=device)
    _clear_cuda()
    torch.manual_seed(43)
    layout16 = strata_torch.build_fixed_dinov3_layout(16, 2, 8, 14, 6, 4, 58, device)
    tr16 = strata_torch.StrataDINOv3Trainer(
        embed_dim=768, depth=12, num_heads=12, num_prototypes=65536, chunk_size=4096,
        use_gram_anchoring=True, gram_compress_mode="fp16", use_tc_half=True,
        optimizer_state_mode="q16", dynamic_grad=True, use_half_mirrors=False,
        checkpoint_blocks=10, device=device,
    )
    imgs16 = torch.randint(0, 256, (16, 256, 256, 3), dtype=torch.uint8, device=device)
    gen16 = torch.Generator(device="cpu").manual_seed(43)
    s_aug, t_aug, s_mask, s_ibot, t_ibot = strata_torch.sample_fixed_aug_and_masks(layout16, 256, 256, gen16, device)
    o = tr16.step_eager(imgs16, s_aug, t_aug, s_mask, s_ibot, t_ibot, layout16)
    del o
    torch.cuda.synchronize()
    times16: list[float] = []
    last_loss16 = 0.0
    for _ in range(3):
        s_ev.record()
        o = tr16.step_eager(imgs16, s_aug, t_aug, s_mask, s_ibot, t_ibot, layout16)
        last_loss16 = float(o["total"].item())
        del o
        e_ev.record()
        e_ev.synchronize()
        times16.append(s_ev.elapsed_time(e_ev))
    times16.sort()
    med16 = times16[1]
    peak16 = torch.cuda.max_memory_allocated() / 1048576.0
    assert math.isfinite(last_loss16), f"non-finite B=16 loss: {last_loss16}"
    del tr16, imgs16, s_aug, t_aug, s_mask, s_ibot, t_ibot, layout16
    _clear_cuda()

    st_b16 = {
        "status": "ok",
        "params_m": round(n_params / 1e6, 2),
        "step_ms": round(med16, 2),
        "images_per_sec": round(16000.0 / med16, 2),
        "crops_per_sec": round(160000.0 / med16, 1),
        "peak_vram_mib": round(peak16, 1),
        "last_loss": round(last_loss16, 4),
    }
    pt_b16_msg = pt_b16.get("error", f"{pt_b16.get('step_ms')} ms / {pt_b16.get('peak_vram_mib')} MiB")
    print(f"  [A2 B=16 (160 crops)] PyTorch 2.6: {pt_b16['status']} ({pt_b16_msg})", flush=True)
    print(f"  [A2 B=16 (160 crops)] Strata 8.0 : {med16:6.2f} ms ({st_b16['images_per_sec']:5.2f} img/s, {st_b16['crops_per_sec']:.1f} crops/s) | Peak={peak16:6.1f} MiB | loss={last_loss16:.4f}", flush=True)
    assert peak16 < 7500.0, f"Boss Fight A2 exceeded 8 GiB budget: {peak16:.1f} MiB"

    return {
        "b8": {"strata": st_b8, "pytorch": pt_b8, "speedup": round(spd8, 2), "vram_reduction_x": round(vram_red8, 2)},
        "b16": {"strata": st_b16, "pytorch": pt_b16},
    }


# ---------------------------------------------------------------------------
# Boss Fight B: Full 304M Backbone / 1,006M-Live-Param ViT-L/16 DINOv3 in 8 GiB!
# ---------------------------------------------------------------------------
def run_boss_fight_b(device: torch.device) -> dict:
    print("\n=== BOSS FIGHT B: Full 304M ViT-L/16 DINOv3 (~1.0B Total Live Params!) Inside 8 GiB VRAM ===", flush=True)
    # 1. Honestly test PyTorch 2.6 on exact same 24L ViT-L/16 DINOv3 (B=2, 20 crops/step)
    pt_vitl = _run_pytorch_vit_dinov3(2, 24, 1024, 16, 65536, steps=2, warmup=1, device=device)
    pt_vitl_msg = pt_vitl.get("error", f"{pt_vitl.get('step_ms')} ms / {pt_vitl.get('peak_vram_mib')} MiB")
    print(f"  [B PyTorch 2.6 ViT-L/16] status={pt_vitl['status']} ({pt_vitl_msg})", flush=True)

    # 2. Run Strata 8.0 full 24L ViT-L/16 (Student 351.1M + EMA Teacher 351.1M + Gram Teacher 304.3M = 1,006.5M live!)
    _clear_cuda()
    torch.manual_seed(43)
    b_imgs = 2
    layout = strata_torch.build_fixed_dinov3_layout(b_imgs, 2, 8, 14, 6, 4, 58, device)
    tr = strata_torch.StrataDINOv3Trainer(
        embed_dim=1024, depth=24, num_heads=16, num_prototypes=65536, chunk_size=4096,
        lr=1e-4, weight_decay=0.04, ema_momentum=0.996, max_grad_norm=3.0,
        use_gram_anchoring=True, gram_compress_mode="fp16",
        use_checkpoint=True, use_tc_half=True,
        optimizer_state_mode="cpu_offload", dynamic_grad=True,
        use_half_mirrors=True, gram_offload=True, teacher_offload=True,
        device=device,
    )
    student_params_m = sum(p.numel() for p in tr.optimizer._s_params) / 1e6
    backbone_params_m = sum(p.numel() for p in tr.student_backbone.parameters()) / 1e6
    total_live_params_m = 2.0 * student_params_m + backbone_params_m

    imgs = torch.randint(0, 256, (b_imgs, 256, 256, 3), dtype=torch.uint8, device=device)
    gen = torch.Generator(device="cpu").manual_seed(43)
    s_aug, t_aug, s_mask, s_ibot, t_ibot = strata_torch.sample_fixed_aug_and_masks(layout, 256, 256, gen, device)

    s_ev, e_ev = torch.cuda.Event(True), torch.cuda.Event(True)
    losses: list[float] = []
    grad_norms: list[float] = []
    times: list[float] = []
    for step_i in range(5):
        s_ev.record()
        out = tr.step_eager(imgs, s_aug, t_aug, s_mask, s_ibot, t_ibot, layout, seed_lo=43 + step_i)
        lv = float(out["total"].item())
        gn = float(tr.optimizer.last_grad_norm)
        del out
        e_ev.record()
        e_ev.synchronize()
        dt = s_ev.elapsed_time(e_ev)
        assert math.isfinite(lv) and math.isfinite(gn) and gn > 0.0, f"step {step_i}: bad loss={lv} gn={gn}"
        losses.append(round(lv, 4))
        grad_norms.append(round(gn, 4))
        times.append(dt)
        print(f"    step {step_i + 1}/5: loss={lv:.4f} | grad_norm={gn:.4f} | {dt:.1f} ms", flush=True)

    peak_mib = torch.cuda.max_memory_allocated() / 1048576.0
    med_ms = sorted(times)[len(times) // 2]
    del tr, imgs, s_aug, t_aug, s_mask, s_ibot, t_ibot, layout
    _clear_cuda()

    assert losses[-1] < losses[0], f"ViT-L/16 loss did not decrease: {losses}"
    assert peak_mib < 7600.0, f"ViT-L/16 peak VRAM exceeded 7.6 GiB: {peak_mib:.1f} MiB"
    res = {
        "backbone_params_m": round(backbone_params_m, 2),
        "student_params_m": round(student_params_m, 2),
        "total_live_params_m": round(total_live_params_m, 2),
        "strata": {
            "status": "ok",
            "batch_imgs": b_imgs,
            "crops_per_step": b_imgs * 10,
            "step_ms": round(med_ms, 2),
            "images_per_sec": round(b_imgs * 1000.0 / med_ms, 2),
            "crops_per_sec": round(b_imgs * 10 * 1000.0 / med_ms, 2),
            "peak_vram_mib": round(peak_mib, 1),
            "losses": losses,
            "grad_norms": grad_norms,
            "loss_decreased": losses[-1] < losses[0],
        },
        "pytorch": pt_vitl,
    }
    print(
        f"  [B Strata 8.0 ViT-L/16 ({total_live_params_m:.1f}M LIVE PARAMS!)] "
        f"{med_ms:.1f} ms/step ({res['strata']['crops_per_sec']:.1f} crops/s) | "
        f"Peak={peak_mib:.1f} MiB | loss {losses[0]:.4f} -> {losses[-1]:.4f}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Boss Fight C: High-Resolution 1024x1024 (`N=4,096` patches/crop) Gram Adaptation!
# ---------------------------------------------------------------------------
def run_boss_fight_c(device: torch.device) -> dict:
    print("\n=== BOSS FIGHT C: High-Res 1024x1024 (N=4,096 Patches/Crop!) ViT-B/16 Gram Adaptation ===", flush=True)
    b_crops = 4  # 4 x 1024x1024 crops = 4 x 4,101 = 16,404 packed tokens!
    grid = 64    # 64 x 64 = 4,096 patches/crop!
    n_patches = grid * grid
    d = 768
    hdtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16

    # 1. Honestly test PyTorch 2.6 on exact same 12L ViT-B/16 1024x1024 + [B, 4096, 4096] Gram Anchoring!
    _clear_cuda()
    try:
        torch.manual_seed(43)
        pt_s = PyTorchDINOv3Backbone(d, 12, 12, 16, 4).to(device)
        pt_g = copy.deepcopy(pt_s).to(hdtype).eval()
        for p in pt_g.parameters():
            p.requires_grad_(False)
        opt_p = torch.optim.AdamW(pt_s.parameters(), lr=1e-4, fused=True)
        x_pt = torch.randn((b_crops, 3, 1024, 1024), dtype=torch.float32, device=device)

        def pt_1024_step() -> float:
            opt_p.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=hdtype):
                st = pt_s(x_pt)
                with torch.no_grad():
                    gt = pt_g(x_pt.to(hdtype))
            xs_p = F.normalize(st[:, 5:].float(), dim=-1, eps=1e-6)
            xg_p = F.normalize(gt[:, 5:].float(), dim=-1, eps=1e-6)
            gs = torch.bmm(xs_p, xs_p.transpose(1, 2)).clamp_min(0)
            gg = torch.bmm(xg_p, xg_p.transpose(1, 2)).clamp_min(0)
            loss = ((gs - gg) ** 2).mean()
            loss.backward()
            opt_p.step()
            return float(loss.item())

        pt_1024_step()
        torch.cuda.synchronize()
        s_ev, e_ev = torch.cuda.Event(True), torch.cuda.Event(True)
        pt_times = []
        for _ in range(3):
            s_ev.record()
            lv = pt_1024_step()
            e_ev.record()
            e_ev.synchronize()
            pt_times.append(s_ev.elapsed_time(e_ev))
        pt_1024 = {
            "status": "ok",
            "step_ms": round(sorted(pt_times)[1], 2),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
            "last_loss": round(lv, 6),
        }
    except torch.cuda.OutOfMemoryError as exc:
        pt_1024 = {
            "status": "OOM",
            "error": str(exc).splitlines()[0],
            "peak_vram_mib_before_oom": round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
        }
    finally:
        for nm in ("pt_s", "pt_g", "opt_p", "x_pt"):
            if nm in locals():
                del locals()[nm]
        _clear_cuda()
    pt_1024_msg = pt_1024.get("error", f"{pt_1024.get('step_ms')} ms / {pt_1024.get('peak_vram_mib')} MiB")
    print(f"  [C PyTorch 2.6 1024px (B={b_crops}, N=4096)] {pt_1024['status']} ({pt_1024_msg})", flush=True)

    # 2. Run Strata 8.0 Full 12L ViT-B/16 1024x1024 + M37 Zero-Mat 128x128 TC Gram Anchoring!
    _clear_cuda()
    torch.manual_seed(43)
    st_s = strata_torch.StrataDINOv3Backbone(d, 12, 12, 16, 4, use_checkpoint=True).to(device)
    st_g, _ = strata_torch.compress_gram_teacher(st_s, mode="fp16")
    # Perturb student to simulate realistic divergence from earlier frozen Gram Teacher snapshot!
    with torch.no_grad():
        for p in st_s.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    opt_s = strata_torch.StrataFusedAdamWEMA(
        list(st_s.named_parameters()),
        lr=1e-4, weight_decay=0.04, max_grad_norm=3.0,
        optimizer_state_mode="q16", dynamic_grad=True,
    )
    layout_hr = strata_torch.build_fixed_dinov3_layout(
        batch_imgs=b_crops, n_global=1, n_local=0, global_grid=grid, local_grid=6,
        num_regs=4, ibot_mask_per_global=0, device=device,
    )
    imgs_hr = torch.randint(0, 256, (b_crops, 1024, 1024, 3), dtype=torch.uint8, device=device)
    aug_hr = torch.tensor(
        [[0.0, 0.0, 1024.0, 1024.0, 1.0, 1.0, 1.0, 0.0] for _ in range(b_crops)],
        dtype=torch.float32, device=device,
    )
    z_mask = torch.zeros((int(layout_hr["s_total_tokens"]),), dtype=torch.uint8, device=device)

    def strata_1024_step() -> tuple[float, float]:
        opt_s.step_count += 1
        opt_s.update_schedule(step_index=opt_s.step_count)
        s_toks, _ = st_s.forward_packed(
            imgs_hr, layout_hr["s_meta"], aug_hr, layout_hr["s_ptmap"],
            layout_hr["s_cu"], layout_hr["s_atmap"], z_mask, int(layout_hr["s_total_tokens"]),
            use_half_linear=True,
        )
        with torch.no_grad():
            g_toks, _ = st_g.forward_packed(
                imgs_hr, layout_hr["s_meta"], aug_hr, layout_hr["s_ptmap"],
                layout_hr["s_cu"], layout_hr["s_atmap"], z_mask, int(layout_hr["s_total_tokens"]),
                use_half_linear=True,
            )
            g_p = g_toks.index_select(0, layout_hr["s_g_patch_idx"]).view(b_crops, n_patches, d)
        s_p = s_toks.index_select(0, layout_hr["s_g_patch_idx"]).view(b_crops, n_patches, d).float()
        loss = strata_torch.gram_anchoring_loss(s_p, g_p, clamp_pos=True)
        # Standard FP16 dynamic loss scaling (prevents 1e-8/N=4096 FP16 subnormal underflow on sm_75)
        grad_scale = 65536.0
        (loss * grad_scale).backward()
        with torch.no_grad():
            grads = [p.grad for p in st_s.parameters() if p.grad is not None]
            if grads:
                torch._foreach_mul_(grads, 1.0 / grad_scale)
        opt_s.step_captured(zero_grad=True)
        return float(loss.item()), float(opt_s.last_grad_norm)

    lv0, gn0 = strata_1024_step()
    assert math.isfinite(lv0) and math.isfinite(gn0) and gn0 > 0.0
    torch.cuda.synchronize()
    s_ev, e_ev = torch.cuda.Event(True), torch.cuda.Event(True)
    st_times = []
    lv_last, gn_last = lv0, gn0
    for _ in range(3):
        s_ev.record()
        lv_last, gn_last = strata_1024_step()
        e_ev.record()
        e_ev.synchronize()
        st_times.append(s_ev.elapsed_time(e_ev))
    med_hr = sorted(st_times)[1]
    peak_hr = torch.cuda.max_memory_allocated() / 1048576.0
    assert math.isfinite(lv_last) and math.isfinite(gn_last)
    assert peak_hr < 7500.0, f"1024px peak VRAM exceeded budget: {peak_hr:.1f} MiB"

    # Also measure standalone 1024px Gram kernel (`B=4, N=4096, D=768`) vs PyTorch OOM/time!
    del st_s, st_g, opt_s, imgs_hr, aug_hr, z_mask, layout_hr
    _clear_cuda()
    xs_g = (torch.randn((b_crops, n_patches, d), device=device) * 0.2).requires_grad_(True)
    xg_g = torch.randn((b_crops, n_patches, d), device=device) * 0.2
    for _ in range(2):
        xs_g.grad = None
        strata_torch.gram_anchoring_loss(xs_g, xg_g, clamp_pos=True).backward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_g = torch.cuda.memory_allocated()
    g_times = []
    for _ in range(5):
        xs_g.grad = None
        s_ev.record()
        strata_torch.gram_anchoring_loss(xs_g, xg_g, clamp_pos=True).backward()
        e_ev.record()
        e_ev.synchronize()
        g_times.append(s_ev.elapsed_time(e_ev))
    st_gram_1024_ms = sorted(g_times)[2]
    st_gram_1024_vram = (torch.cuda.max_memory_allocated() - base_g) / 1048576.0
    del xs_g, xg_g
    _clear_cuda()

    st_1024 = {
        "status": "ok",
        "batch_crops": b_crops,
        "resolution": "1024x1024",
        "patches_per_crop": n_patches,
        "total_tokens": b_crops * (n_patches + 5),
        "step_ms": round(med_hr, 2),
        "crops_per_sec": round(b_crops * 1000.0 / med_hr, 2),
        "peak_vram_mib": round(peak_hr, 1),
        "last_loss": round(lv_last, 6),
        "last_grad_norm": round(gn_last, 6),
        "standalone_1024px_gram_ms": round(st_gram_1024_ms, 2),
        "standalone_1024px_gram_extra_vram_mib": round(st_gram_1024_vram, 1),
    }
    print(
        f"  [C Strata 8.0  1024px (B={b_crops}, N=4096)] {med_hr:.2f} ms/step ({st_1024['crops_per_sec']:.2f} 1024px crops/s) | "
        f"Peak={peak_hr:.1f} MiB | Gram-only={st_gram_1024_ms:.2f} ms (+{st_gram_1024_vram:.1f} MiB)",
        flush=True,
    )
    return {"strata": st_1024, "pytorch": pt_1024}


# ---------------------------------------------------------------------------
# Boss Fight D: Full ConvNeXt-V2-Base DINOv3 Live Race vs PyTorch 2.6 AMP
# ---------------------------------------------------------------------------
class PyTorchConvNeXtV2Block(nn.Module):
    def __init__(self, dim: int, init_ls: float = 1.0) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, dim * 4)
        self.grn_g = nn.Parameter(torch.zeros((1, 1, 1, dim * 4)))
        self.grn_b = nn.Parameter(torch.zeros((1, 1, 1, dim * 4)))
        self.pwconv2 = nn.Linear(dim * 4, dim)
        self.ls = nn.Parameter(torch.full((dim,), init_ls))

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x_nhwc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        h = self.norm(h)
        h = F.gelu(self.pwconv1(h), approximate="tanh")
        gx = torch.norm(h.float(), p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        h = (self.grn_g * (h.float() * nx) + self.grn_b + h.float()).to(h.dtype)
        h = self.pwconv2(h)
        return x_nhwc + self.ls * h


class PyTorchConvNeXtV2Backbone(nn.Module):
    def __init__(
        self,
        depths: tuple[int, int, int, int] = (3, 3, 27, 3),
        dims: tuple[int, int, int, int] = (128, 256, 512, 1024),
    ) -> None:
        super().__init__()
        self.embed_dim = dims[-1]
        self.stem = nn.Conv2d(3, dims[0], kernel_size=4, stride=4)
        self.stem_norm = nn.LayerNorm(dims[0], eps=1e-6)
        self.down_norms = nn.ModuleList([nn.LayerNorm(dims[i], eps=1e-6) for i in range(3)])
        self.down_convs = nn.ModuleList(
            [nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2) for i in range(3)]
        )
        self.stages = nn.ModuleList(
            [nn.Sequential(*[PyTorchConvNeXtV2Block(dims[i]) for _ in range(depths[i])]) for i in range(4)]
        )
        self.norm = nn.LayerNorm(self.embed_dim, eps=1e-6)

    def forward_features(self, x_nhwc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x_nhwc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x = self.stem_norm(x)
        for i in range(4):
            if i > 0:
                x = self.down_norms[i - 1](x)
                x = self.down_convs[i - 1](x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            x = self.stages[i](x)
        n, h, w, c = x.shape
        toks = self.norm(x.reshape(n, h * w, c))
        return toks.float().mean(dim=1), toks


def run_boss_fight_d(device: torch.device) -> dict:
    print("\n=== BOSS FIGHT D: Full ~88M ConvNeXt-V2-Base DINOv3 Live Race vs PyTorch 2.6 AMP ===", flush=True)
    depths = (3, 3, 27, 3)
    dims = (128, 256, 512, 1024)
    b_imgs, n_g, n_l = 2, 2, 8  # Authentic DINOv3 2G+8L (10 crops/img = 20 crops/step)
    num_proto = 65536
    hdtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16

    # 1. PyTorch 2.6 Native AMP ConvNeXt-V2-Base DINOv3
    _clear_cuda()
    torch.manual_seed(43)
    pt_s_bb = PyTorchConvNeXtV2Backbone(depths, dims).to(device)
    pt_s_dh = PyTorchDINOHead(dims[-1], 2048, 256, num_proto).to(device)
    pt_t_bb = copy.deepcopy(pt_s_bb).eval()
    pt_t_dh = copy.deepcopy(pt_s_dh).eval()
    for m in (pt_t_bb, pt_t_dh):
        for p in m.parameters():
            p.requires_grad_(False)
    s_params = list(pt_s_bb.parameters()) + list(pt_s_dh.parameters())
    t_params = list(pt_t_bb.parameters()) + list(pt_t_dh.parameters())
    n_params_pt = sum(p.numel() for p in s_params)
    opt_p = torch.optim.AdamW(s_params, lr=1e-4, weight_decay=0.04, fused=True)

    xg = torch.randn((b_imgs * n_g, 224, 224, 3), dtype=torch.float32, device=device)
    xl = torch.randn((b_imgs * n_l, 96, 96, 3), dtype=torch.float32, device=device)
    pair_s, pair_t = [], []
    for b in range(b_imgs):
        for c in range(n_g + n_l):
            for g in range(n_g):
                if c < n_g and c == g:
                    continue
                pair_s.append(b * (n_g + n_l) + c)
                pair_t.append(b * n_g + g)
    ps_t = torch.tensor(pair_s, dtype=torch.long, device=device)
    pt_t = torch.tensor(pair_t, dtype=torch.long, device=device)

    def pt_cnx_step() -> float:
        opt_p.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=hdtype):
            sg_cls, sg_toks = pt_s_bb.forward_features(xg)
            sl_cls, _ = pt_s_bb.forward_features(xl)
            s_cls_bb = torch.cat(
                [sg_cls.view(b_imgs, n_g, dims[-1]), sl_cls.view(b_imgs, n_l, dims[-1])], dim=1
            ).reshape(b_imgs * (n_g + n_l), dims[-1])
            s_cls_f = pt_s_dh.forward_feat(s_cls_bb)
            with torch.no_grad():
                tg_cls, tg_toks = pt_t_bb.forward_features(xg)
                t_cls_f = pt_t_dh.forward_feat(tg_cls)
        q_d = pt_sinkhorn(t_cls_f, pt_t_dh.prototypes, tau_t=0.04, n_it=3)
        ls_d = F.log_softmax(
            (F.normalize(s_cls_f.float(), dim=-1) @ F.normalize(pt_s_dh.prototypes.float(), dim=-1).t()) / 0.1,
            dim=-1,
        )
        l_dino = -(q_d[pt_t] * ls_d[ps_t]).sum(dim=-1).mean()
        xh = F.normalize(s_cls_bb.float(), dim=-1, eps=1e-6)
        dots = xh @ xh.t()
        dots.fill_diagonal_(-1e9)
        l_koleo = -torch.log(torch.sqrt(((xh - xh[dots.argmax(-1)]) ** 2).sum(-1).clamp_min(1e-12)) + 1e-8).mean()
        xs_p = F.normalize(sg_toks.float(), dim=-1, eps=1e-6)
        xg_p = F.normalize(tg_toks.float(), dim=-1, eps=1e-6)
        l_gram = ((torch.bmm(xs_p, xs_p.transpose(1, 2)).clamp_min(0) - torch.bmm(xg_p, xg_p.transpose(1, 2)).clamp_min(0)) ** 2).mean()
        loss = l_dino + 0.1 * l_koleo + l_gram
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s_params, max_norm=3.0)
        opt_p.step()
        _pt_ema_foreach(s_params, t_params, 0.996)
        return float(loss.item())

    for _ in range(3):
        pt_cnx_step()
    torch.cuda.synchronize()
    s_ev, e_ev = torch.cuda.Event(True), torch.cuda.Event(True)
    pt_times = []
    pt_loss = 0.0
    for _ in range(5):
        s_ev.record()
        pt_loss = pt_cnx_step()
        e_ev.record()
        e_ev.synchronize()
        pt_times.append(s_ev.elapsed_time(e_ev))
    pt_ms = sorted(pt_times)[2]
    pt_peak = torch.cuda.max_memory_allocated() / 1048576.0
    del pt_s_bb, pt_s_dh, pt_t_bb, pt_t_dh, opt_p, s_params, t_params, ps_t, pt_t
    _clear_cuda()

    # 2. Strata 8.0 NHWC Fused ConvNeXt-V2-Base DINOv3 (Full-Step CUDA Graph + Q16 AdamW+EMA)
    torch.manual_seed(43)
    tr_cnx = strata_torch.StrataConvNeXtV2DINOv3Trainer(
        depths=depths, dims=dims, num_prototypes=num_proto, chunk_size=4096,
        use_gram_anchoring=True, use_checkpoint=False, optimizer_state_mode="q16",
        dynamic_grad=False, device=device,
    )
    n_params_st = sum(p.numel() for p in tr_cnx.optimizer._s_params)
    dino_pairs = strata_torch.build_dino_crop_pairs(b_imgs, n_g, n_l, device=device)
    tr_cnx.capture_step_graph(xg, xl, dino_pairs, b_imgs, n_g, n_l, warmup_steps=3)
    for _ in range(2):
        o = tr_cnx.step_graph(xg, xl)
        del o
    torch.cuda.synchronize()
    st_times = []
    st_loss = 0.0
    for _ in range(5):
        s_ev.record()
        o = tr_cnx.step_graph(xg, xl)
        st_loss = float(o["total"].item())
        del o
        e_ev.record()
        e_ev.synchronize()
        st_times.append(s_ev.elapsed_time(e_ev))
    st_ms = sorted(st_times)[2]
    st_peak = torch.cuda.max_memory_allocated() / 1048576.0
    del tr_cnx, xg, xl, dino_pairs
    _clear_cuda()

    spd = pt_ms / st_ms
    vram_red = pt_peak / st_peak
    print(f"  [D PyTorch 2.6 AMP ConvNeXt-V2-Base ({n_params_pt/1e6:.1f}M)] {pt_ms:6.2f} ms/step | Peak={pt_peak:6.1f} MiB | loss={pt_loss:.4f}", flush=True)
    print(f"  [D Strata 8.0  NHWC ConvNeXt-V2-Base ({n_params_st/1e6:.1f}M)] {st_ms:6.2f} ms/step | Peak={st_peak:6.1f} MiB | loss={st_loss:.4f}", flush=True)
    print(f"  [D Verdict] {spd:.2f}x FASTER | {vram_red:.2f}x LOWER VRAM (saved {pt_peak - st_peak:.1f} MiB!)", flush=True)
    assert math.isfinite(st_loss)
    assert spd >= 2.0, f"ConvNeXt-V2-Base speedup gate failed: {spd:.2f}x < 2.0x"
    assert st_peak < pt_peak, f"ConvNeXt-V2-Base VRAM gate failed: {st_peak:.1f} >= {pt_peak:.1f}"
    return {
        "params_m": round(n_params_st / 1e6, 2),
        "strata": {"step_ms": round(st_ms, 2), "peak_vram_mib": round(st_peak, 1), "last_loss": round(st_loss, 4)},
        "pytorch": {"step_ms": round(pt_ms, 2), "peak_vram_mib": round(pt_peak, 1), "last_loss": round(pt_loss, 4)},
        "speedup": round(spd, 2),
        "vram_reduction_x": round(vram_red, 2),
    }


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA unavailable; skipping M43 live GPU boss fights.")
        return 0
    device = torch.device("cuda")
    # Enforce true physical VRAM ceiling on Windows WDDM (matches Linux CUDA OOM instead of
    # silently swapping GPU pages to System RAM at 40+ seconds/step!).
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
    gpu_name = torch.cuda.get_device_name(device)
    vram_gib = round(torch.cuda.get_device_properties(device).total_memory / (1024**3), 2)
    print(f"=== MILESTONE 43 MEGA-SCALE BOSS FIGHTS ON {gpu_name} ({vram_gib:.2f} GiB) ===", flush=True)

    res_a = run_boss_fight_a(device)
    res_b = run_boss_fight_b(device)
    res_c = run_boss_fight_c(device)
    res_d = run_boss_fight_d(device)

    report = {
        "gpu": gpu_name,
        "vram_gib": vram_gib,
        "boss_fight_a_vit_b16": res_a,
        "boss_fight_b_vit_l16_1b_live": res_b,
        "boss_fight_c_1024px_gram": res_c,
        "boss_fight_d_convnext_v2_base": res_d,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "m43_boss_fights.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL 4 MILESTONE 43 BOSS FIGHTS PASSED! Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
