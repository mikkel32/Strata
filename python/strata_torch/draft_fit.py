"""Milestone 70 — `strata_torch.draft_fit`: On-Device Eagle-3 / FR-Spec Parallel Drafter Distiller.

Trains a compact 1-layer residual hidden-state drafter (`< 8 MiB`) using PyTorch Tensor Cores +
Strata's `Strata8BitAdamW` optimizer with Cosine Feature Alignment + Top-K KL Logit Distillation,
and exports weights compatible with `strata draft-fit` `.stpk` archives.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from strata_torch.optim import Strata8BitAdamW
except Exception:
    Strata8BitAdamW = None  # type: ignore[assignment]


@dataclass
class DraftFitResult:
    hidden_size: int
    rank: int
    short_vocab: int
    steps: int
    initial_loss: float
    final_loss: float
    top1_acc: float
    train_ms: float
    drafter_bytes: int


class Eagle3ResidualDrafter(nn.Module):
    """Compact 1-layer Eagle-3 / FR-Spec residual hidden-state drafter (`< 8 MiB`)."""

    def __init__(
        self,
        hidden_size: int,
        short_vocab: int,
        rank: int = 128,
        init_head_weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.short_vocab = short_vocab
        self.rank = rank
        self.w_h = nn.Linear(hidden_size, rank, bias=False)
        self.w_e = nn.Linear(hidden_size, rank, bias=True)
        self.w_out = nn.Linear(rank, hidden_size, bias=False)
        nn.init.zeros_(self.w_out.weight)
        self.head = nn.Linear(hidden_size, short_vocab, bias=True)
        if init_head_weight is not None and init_head_weight.shape == (short_vocab, hidden_size):
            with torch.no_grad():
                self.head.weight.copy_(init_head_weight)
                self.head.bias.zero_()

    def forward(self, h_cur: torch.Tensor, e_next: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = F.silu(self.w_h(h_cur) + self.w_e(e_next))
        h_next = h_cur + self.w_out(z)
        logits = self.head(h_next)
        return h_next, logits


def distill_drafter_gpu(
    h_cur: torch.Tensor,
    e_next: torch.Tensor,
    h_tgt: torch.Tensor,
    target_topk_probs: torch.Tensor,
    short_embeds: Optional[torch.Tensor] = None,
    rank: int = 128,
    steps: int = 80,
    lr: float = 4e-3,
    feat_weight: float = 2.0,
    kl_weight: float = 1.0,
) -> Tuple[Eagle3ResidualDrafter, DraftFitResult]:
    """Distill an `Eagle3ResidualDrafter` on GPU via `Strata8BitAdamW` (or AdamW fallback)."""
    device = h_cur.device
    hidden_size = h_cur.shape[-1]
    short_vocab = target_topk_probs.shape[-1]
    model = Eagle3ResidualDrafter(
        hidden_size=hidden_size,
        short_vocab=short_vocab,
        rank=rank,
        init_head_weight=short_embeds,
    ).to(device)

    if Strata8BitAdamW is not None and device.type == "cuda":
        opt = Strata8BitAdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    target_top1 = target_topk_probs.argmax(dim=-1)
    t0 = time.perf_counter()
    initial_loss = 0.0
    final_loss = 0.0
    top1_acc = 0.0

    for step in range(1, max(steps, 1) + 1):
        prog = step / max(steps, 1)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        h_hat, logits = model(h_cur, e_next)
        log_p = F.log_softmax(logits, dim=-1)
        kl_loss = -(target_topk_probs * log_p).sum(dim=-1).mean()
        feat_loss = F.mse_loss(h_hat, h_tgt)
        loss = kl_weight * kl_loss + feat_weight * feat_loss
        loss.backward()
        opt.step()

        lv = float(loss.detach().item())
        if step == 1:
            initial_loss = lv
        final_loss = lv
        with torch.no_grad():
            top1_acc = float((logits.argmax(dim=-1) == target_top1).float().mean().item())

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_ms = (time.perf_counter() - t0) * 1000.0
    drafter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    return model, DraftFitResult(
        hidden_size=hidden_size,
        rank=rank,
        short_vocab=short_vocab,
        steps=steps,
        initial_loss=initial_loss,
        final_loss=final_loss,
        top1_acc=top1_acc,
        train_ms=train_ms,
        drafter_bytes=drafter_bytes,
    )


def export_drafter_state(model: Eagle3ResidualDrafter) -> Dict[str, torch.Tensor]:
    """Export tensors matching Strata's canonical `strata_draft.*` `.stpk` schema."""
    return {
        "strata_draft.w_h": model.w_h.weight.detach().float().cpu().contiguous(),
        "strata_draft.w_e": model.w_e.weight.detach().float().cpu().contiguous(),
        "strata_draft.b_mid": model.w_e.bias.detach().float().cpu().contiguous(),
        "strata_draft.w_out": model.w_out.weight.detach().float().cpu().contiguous(),
        "strata_draft.w_head": model.head.weight.detach().float().cpu().contiguous(),
        "strata_draft.b_head": model.head.bias.detach().float().cpu().contiguous(),
    }
