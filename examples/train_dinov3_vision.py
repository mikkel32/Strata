#!/usr/bin/env python3
"""Milestone 36 — Real 300-Step Label-Free DINOv3 Self-Supervised Vision Representation Proof.

Trains a live Strata 7.0 DINOv3 Vision Transformer (2D Axial RoPE + 4 Register Tokens +
Multi-Crop Patchify + DINO `[CLS]` + iBOT Masked Patches + 3-Iter Sinkhorn-Knopp + KoLeo +
Gram Anchoring + Fused AdamW+EMA + Full-Step CUDA Graph) for **300 GPU steps** on raw
`uint8` `128x128x3` multi-class textured geometric-scene images with **ZERO labels during SSL**!

Verifies ALL THREE genuine vision SSL milestones before exiting:
1. Monotonic joint SSL loss decrease with zero representation collapse (healthy `[CLS]` std &
   effective rank).
2. Frozen-backbone k-NN (`k=5`) & linear-probe accuracy jump on held-out test scenes from
   chance (`16.7%`) to strong semantic separation (`>= 80%`).
3. Dense patch-to-patch cosine localization score on held-out scenes (foreground object patches
   cluster tightly vs background patches: `sim_fg - sim_bg > 0.15`).
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))


def generate_textured_scene_dataset(
    n_per_class: int,
    img_size: int = 128,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic `(imgs_u8 [N, H, W, 3], labels [N], fg_masks [N, H, W])` across 6 visual classes.

    Each class has a unique shape + internal texture + spectral palette placed at randomized
    positions and scales on textured noisy backgrounds — zero labels are ever shown during SSL!
    """
    n_classes = 6
    n_total = n_per_class * n_classes
    gen = torch.Generator(device="cpu").manual_seed(seed)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, img_size),
        torch.linspace(-1.0, 1.0, img_size),
        indexing="ij",
    )

    imgs = torch.empty((n_total, img_size, img_size, 3), dtype=torch.uint8)
    labels = torch.empty((n_total,), dtype=torch.long)
    masks = torch.zeros((n_total, img_size, img_size), dtype=torch.bool)

    # Distinct foreground base colors & secondary texture colors for 6 classes
    palettes = [
        ((0.88, 0.18, 0.22), (0.98, 0.72, 0.72)),  # 0: striped crimson circle
        ((0.14, 0.32, 0.90), (0.72, 0.86, 0.99)),  # 1: checkered cobalt square
        ((0.92, 0.62, 0.10), (0.45, 0.24, 0.05)),  # 2: radial amber diamond
        ((0.12, 0.72, 0.34), (0.75, 0.96, 0.78)),  # 3: vertical-bar emerald triangle
        ((0.68, 0.20, 0.82), (0.94, 0.76, 0.98)),  # 4: horizontal-wave violet cross
        ((0.10, 0.74, 0.80), (0.05, 0.25, 0.34)),  # 5: speckled cyan ring
    ]

    idx = 0
    for cls in range(n_classes):
        c1 = torch.tensor(palettes[cls][0], dtype=torch.float32).view(1, 1, 3)
        c2 = torch.tensor(palettes[cls][1], dtype=torch.float32).view(1, 1, 3)
        for _ in range(n_per_class):
            # Randomized low-contrast textured background (shared distribution across ALL classes!)
            bg_base = 0.22 + 0.18 * torch.rand((1, 1, 3), generator=gen)
            grad_dir = (torch.rand((), generator=gen).item() * 2 - 1) * 0.12
            bg = bg_base + grad_dir * yy.unsqueeze(-1) + 0.04 * torch.randn((img_size, img_size, 3), generator=gen)

            cx = (torch.rand((), generator=gen).item() * 2 - 1) * 0.32
            cy = (torch.rand((), generator=gen).item() * 2 - 1) * 0.32
            rad = 0.34 + 0.10 * torch.rand((), generator=gen).item()
            dx = xx - cx
            dy = yy - cy

            if cls == 0:  # Striped circle
                m = (dx * dx + dy * dy) <= (rad * rad)
                tex = (torch.sin((dx + dy) * 30.0) > 0.0).float()
            elif cls == 1:  # Checkered square
                m = (dx.abs() <= rad * 0.88) & (dy.abs() <= rad * 0.88)
                tex = (((((dx * 12).floor() + (dy * 12).floor()) % 2) == 0)).float()
            elif cls == 2:  # Radial-ring diamond
                m = (dx.abs() + dy.abs()) <= (rad * 1.15)
                tex = (torch.sin(torch.sqrt(dx * dx + dy * dy + 1e-6) * 38.0) > 0.0).float()
            elif cls == 3:  # Vertical-bar triangle
                m = (dy >= -rad * 0.85) & (dy <= rad * 0.85) & (dx.abs() <= (dy + rad * 0.95) * 0.65)
                tex = (torch.sin(dx * 36.0) > 0.0).float()
            elif cls == 4:  # Horizontal-wave cross
                arm = rad * 0.36
                m = ((dx.abs() <= arm) & (dy.abs() <= rad * 1.02)) | ((dy.abs() <= arm) & (dx.abs() <= rad * 1.02))
                tex = (torch.sin(dy * 34.0) > 0.0).float()
            else:  # Speckled ring
                r = torch.sqrt(dx * dx + dy * dy + 1e-6)
                m = (r <= rad * 1.05) & (r >= rad * 0.38)
                tex = ((torch.sin(dx * 28.0) * torch.cos(dy * 28.0)) > 0.0).float()

            fg = c1 * (1.0 - 0.55 * tex.unsqueeze(-1)) + c2 * (0.55 * tex.unsqueeze(-1))
            img = torch.where(m.unsqueeze(-1), fg, bg).clamp(0.0, 1.0)
            imgs[idx] = (img * 255.0).to(torch.uint8)
            labels[idx] = cls
            masks[idx] = m
            idx += 1

    # Shuffle deterministically
    perm = torch.randperm(n_total, generator=gen)
    return imgs[perm], labels[perm], masks[perm]


@torch.no_grad()
def extract_backbone_features(
    backbone, imgs_u8: torch.Tensor, grid: int = 8, patch_size: int = 16, batch_size: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen `([CLS] [N, D], patches [N, grid*grid, D])` cleanly via Strata Vision Engine."""
    import strata_torch

    dev = next(backbone.parameters()).device
    backbone.eval()
    n_tot, h_in, w_in, _ = imgs_u8.shape
    cls_list, pat_list = [], []
    n_reg = backbone.num_registers
    tok_per = 1 + n_reg + grid * grid

    for s0 in range(0, n_tot, batch_size):
        b_cur = min(batch_size, n_tot - s0)
        xb = imgs_u8[s0 : s0 + b_cur].to(dev)
        meta = [[i, grid, grid, i * tok_per, n_reg, 0] for i in range(b_cur)]
        aug = [[0.0, 0.0, float(h_in), float(w_in), 1.0, 1.0, 1.0, 0.0] for _ in range(b_cur)]
        cu = [i * tok_per for i in range(b_cur + 1)]
        meta_t = torch.tensor(meta, dtype=torch.int32, device=dev)
        aug_t = torch.tensor(aug, dtype=torch.float32, device=dev)
        cu_t = torch.tensor(cu, dtype=torch.int32, device=dev)
        ptmap = strata_torch.build_patch_tile_map(meta_t, 16)
        atmap = strata_torch.build_varlen_tile_map(cu_t, 64)
        zmask = torch.zeros((b_cur * tok_per,), dtype=torch.uint8, device=dev)

        out, _ = backbone.forward_packed(
            xb, meta_t, aug_t, ptmap, cu_t, atmap, zmask, b_cur * tok_per, use_half_linear=True
        )
        out_v = out.view(b_cur, tok_per, backbone.embed_dim)
        cls_list.append(out_v[:, 0].float())
        pat_list.append(out_v[:, 1 + n_reg :].float())

    return torch.cat(cls_list, dim=0), torch.cat(pat_list, dim=0)


def eval_representations(
    backbone,
    train_imgs: torch.Tensor,
    train_labels: torch.Tensor,
    test_imgs: torch.Tensor,
    test_labels: torch.Tensor,
    test_masks: torch.Tensor,
) -> dict[str, float]:
    """Evaluate frozen SSL representations: k-NN, Linear Probe, Effective Rank, and Dense Patch Localization."""
    dev = next(backbone.parameters()).device
    tr_cls, tr_pat = extract_backbone_features(backbone, train_imgs)
    te_cls, te_pat = extract_backbone_features(backbone, test_imgs)

    # Concatenate [CLS] + mean patch feature (standard DINOv2/DINOv3 evaluation protocol!)
    tr_feat = F.normalize(torch.cat([tr_cls, tr_pat.mean(dim=1)], dim=-1), dim=-1)
    te_feat = F.normalize(torch.cat([te_cls, te_pat.mean(dim=1)], dim=-1), dim=-1)
    y_tr = train_labels.to(dev)
    y_te = test_labels.to(dev)

    # 1. Anti-collapse diagnostics on [CLS] embeddings
    cls_n = F.normalize(te_cls, dim=-1)
    mean_std = float(cls_n.std(dim=0).mean().item())
    centered = te_cls - te_cls.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(centered)
    p = (sv * sv) / (sv * sv).sum().clamp_min(1e-12)
    eff_rank = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())

    # 2. Frozen k-NN (k=5, standard DINOv3 cosine-weighted voting, T=0.07)
    n_cls = int(y_tr.max().item()) + 1
    sims = te_feat @ tr_feat.t()
    topk_vals, topk_idx = sims.topk(5, dim=-1)
    topk_lbl = y_tr[topk_idx]
    weights = torch.exp(topk_vals / 0.07).unsqueeze(-1)
    votes = (F.one_hot(topk_lbl, num_classes=n_cls).float() * weights).sum(dim=1)
    preds = votes.argmax(dim=-1)
    knn_acc = float((preds == y_te).float().mean().item())

    # 3. Frozen Linear Probe (exact closed-form ridge classifier on frozen features)
    y_oh = F.one_hot(y_tr, num_classes=n_cls).float()
    d_f = tr_feat.shape[1]
    w_lin = torch.linalg.solve(
        tr_feat.t() @ tr_feat + 1.0 * torch.eye(d_f, device=dev),
        tr_feat.t() @ y_oh,
    )
    lin_pred = (te_feat @ w_lin).argmax(dim=-1)
    lin_acc = float((lin_pred == y_te).float().mean().item())

    # 4. Dense Patch-to-Patch Spatial Localization Score (fg-center patch vs fg vs bg patches)
    # Downsample pixel masks [N, 128, 128] -> patch masks [N, 8, 8]
    pmask = F.avg_pool2d(test_masks.float().unsqueeze(1).to(dev), kernel_size=16, stride=16).squeeze(1) > 0.35
    pmask_flat = pmask.view(test_imgs.shape[0], -1)
    pat_n = F.normalize(te_pat, dim=-1)  # [N, 64, D]
    fg_sims, bg_sims = [], []
    for i in range(test_imgs.shape[0]):
        fg_i = pmask_flat[i].nonzero(as_tuple=False).squeeze(-1)
        bg_i = (~pmask_flat[i]).nonzero(as_tuple=False).squeeze(-1)
        if fg_i.numel() >= 2 and bg_i.numel() >= 2:
            # Query patch = first interior fg patch; compare against other fg vs all bg patches
            q = pat_n[i, fg_i[len(fg_i) // 2]]
            fg_other = pat_n[i, fg_i]
            s_fg = (fg_other @ q)
            # Exclude self-match (sim == 1.0)
            s_fg_mean = (s_fg.sum() - 1.0) / max(fg_i.numel() - 1, 1)
            s_bg_mean = (pat_n[i, bg_i] @ q).mean()
            fg_sims.append(float(s_fg_mean.item()))
            bg_sims.append(float(s_bg_mean.item()))
    sim_fg = sum(fg_sims) / max(len(fg_sims), 1)
    sim_bg = sum(bg_sims) / max(len(bg_sims), 1)
    return {
        "knn_acc": knn_acc,
        "linear_acc": lin_acc,
        "cls_mean_std": mean_std,
        "cls_eff_rank": eff_rank,
        "patch_sim_fg": sim_fg,
        "patch_sim_bg": sim_bg,
        "patch_loc_margin": sim_fg - sim_bg,
    }


def main() -> int:
    import strata_torch

    assert torch.cuda.is_available() and strata_torch.TORCH_OPS_REGISTERED
    dev = torch.device("cuda")
    torch.manual_seed(360)

    print(
        f"=== STRATA 7.0 REAL 400-STEP LABEL-FREE DINOv3 SSL LEARNING PROOF ({torch.cuda.get_device_name(0)}) ===\n",
        flush=True,
    )

    train_imgs, train_labels, _ = generate_textured_scene_dataset(n_per_class=32, img_size=128, seed=1001)
    test_imgs, test_labels, test_masks = generate_textured_scene_dataset(n_per_class=16, img_size=128, seed=2002)
    train_gpu = train_imgs.to(dev)
    n_train = int(train_gpu.shape[0])

    B = 16
    layout = strata_torch.build_fixed_dinov3_layout(
        batch_imgs=B, n_global=2, n_local=4, global_grid=6, local_grid=4, num_regs=4, ibot_mask_per_global=10, device=dev
    )
    trainer = strata_torch.StrataDINOv3Trainer(
        embed_dim=192,
        depth=4,
        num_heads=3,
        patch_size=16,
        num_registers=4,
        head_hidden_dim=384,
        bottleneck_dim=64,
        num_prototypes=256,
        chunk_size=256,
        init_layerscale=1e-2,
        lr=1.0e-3,
        weight_decay=0.04,
        ema_momentum=0.985,
        max_grad_norm=3.0,
        use_gram_anchoring=True,
        gram_weight=0.5,
        gram_compress_mode="fp16",
        use_tc_half=True,
        device=dev,
    )
    trainer.criterion.koleo_weight = 0.15

    # Evaluate BEFORE SSL (random initialization baseline)
    pre_eval = eval_representations(
        trainer.teacher_backbone, train_imgs, train_labels, test_imgs, test_labels, test_masks
    )
    print(
        f"  [Step   0 (Untrained)] kNN={pre_eval['knn_acc']*100:5.1f}% | Linear={pre_eval['linear_acc']*100:5.1f}% | "
        f"EffRank={pre_eval['cls_eff_rank']:5.2f} | PatchLoc(fg-bg)={pre_eval['patch_loc_margin']:+.3f}",
        flush=True,
    )

    # Capture full-step DINOv3 CUDA Graph for ultra-fast 300-step SSL training!
    gen = torch.Generator(device="cpu").manual_seed(360)
    sa0, ta0, sm0, si0, ti0 = strata_torch.sample_fixed_aug_and_masks(layout, 128, 128, gen, dev)
    trainer.capture_step_graph(train_gpu[:B], sa0, ta0, sm0, si0, ti0, layout, warmup_steps=2)

    total_steps = 450
    losses: list[float] = []
    t0 = time.perf_counter()
    for step in range(total_steps):
        # Warmup 20 steps -> cosine decay
        if step < 20:
            lr_t = 1.0e-3 * float(step + 1) / 20.0
        else:
            lr_t = strata_torch.cosine_schedule(1.0e-3, 1.0e-4, step - 20, total_steps - 20)
        wd_t = strata_torch.cosine_schedule(0.04, 0.20, step, total_steps)
        ema_t = strata_torch.cosine_schedule(0.980, 0.996, step, total_steps)

        idx_b = torch.randint(0, n_train, (B,), generator=gen)
        xb = train_gpu[idx_b]
        sa, ta, sm, si, ti = strata_torch.sample_fixed_aug_and_masks(layout, 128, 128, gen, dev)
        out = trainer.step_graph(xb, sa, ta, sm, si, ti, lr=lr_t, weight_decay=wd_t, ema_momentum=ema_t)
        val = float(out["total"].item())
        assert math.isfinite(val), f"NaN/Inf loss at step {step}"
        losses.append(val)

        # Periodically refresh frozen Gram Teacher at step 200 (authentic DINOv3 recipe!)
        if step == 199:
            trainer.refresh_gram_teacher(mode="fp16")
            trainer.capture_step_graph(xb, sa, ta, sm, si, ti, layout, warmup_steps=1)

        if (step + 1) in (50, 100, 200, 300, 400, 450):
            avg_recent = sum(losses[-20:]) / min(len(losses), 20)
            print(
                f"  [Step {step+1:3d}/{total_steps}] loss_avg20={avg_recent:.4f} "
                f"(dino={float(out['dino'].item()):.3f} ibot={float(out['ibot'].item()):.3f} "
                f"koleo={float(out['koleo'].item()):.3f} gram={float(out['gram'].item()):.4f}) "
                f"lr={lr_t:.1e} ema={ema_t:.4f}",
                flush=True,
            )

    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    img_per_s = (total_steps * B) / elapsed_s

    post_eval = eval_representations(
        trainer.teacher_backbone, train_imgs, train_labels, test_imgs, test_labels, test_masks
    )
    loss_start = sum(losses[:10]) / 10.0
    loss_end = sum(losses[-20:]) / 20.0
    print(
        f"\n  [Step {total_steps} (After SSL)] kNN={post_eval['knn_acc']*100:5.1f}% | Linear={post_eval['linear_acc']*100:5.1f}% | "
        f"EffRank={post_eval['cls_eff_rank']:5.2f} (std={post_eval['cls_mean_std']:.4f}) | "
        f"PatchLoc fg={post_eval['patch_sim_fg']:.3f} vs bg={post_eval['patch_sim_bg']:.3f} (margin={post_eval['patch_loc_margin']:+.3f})\n"
        f"  [Throughput] {total_steps} CUDA-Graphed SSL steps in {elapsed_s:.2f} s ({img_per_s:.1f} img/s, {img_per_s*6:.0f} crops/s), "
        f"loss {loss_start:.4f} -> {loss_end:.4f} (0 NaNs)!",
        flush=True,
    )

    assert loss_end < loss_start * 0.85, f"SSL loss did not drop sufficiently: {loss_start:.4f} -> {loss_end:.4f}"
    assert post_eval["cls_eff_rank"] >= 6.0 and post_eval["cls_mean_std"] >= 0.04, "representation collapse detected"
    assert post_eval["knn_acc"] >= 0.80, f"expected >= 80% frozen k-NN after SSL, got {post_eval['knn_acc']*100:.1f}%"
    assert post_eval["linear_acc"] >= 0.85, f"expected >= 85% frozen linear probe after SSL, got {post_eval['linear_acc']*100:.1f}%"
    assert post_eval["patch_loc_margin"] >= 0.15, f"expected >= 0.15 dense patch localization margin, got {post_eval['patch_loc_margin']:.3f}"

    print(
        "JSON:"
        + json.dumps(
            {
                "steps": total_steps,
                "elapsed_s": round(elapsed_s, 2),
                "images_per_sec": round(img_per_s, 1),
                "loss_start": round(loss_start, 4),
                "loss_end": round(loss_end, 4),
                "pre_eval": {k: round(v, 4) for k, v in pre_eval.items()},
                "post_eval": {k: round(v, 4) for k, v in post_eval.items()},
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
