"""Online `DFlash2` Speculative-Draft Co-Distillation Hook (`strata_torch.spec`).

Provides a lightweight hook (`DFlash2CoDistillHook` / `co_distill`) that taps teacher hidden
states and streams Top-K (`K=64`) teacher logits (ZERO full-vocabulary `[B, T, V]` teacher
materialization!) during the final 10% of training—or a brief post-fold alignment pass—to keep
a `DFlash2` speculative draft model aligned with updated target weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wsp import chunked_topk_kl


@torch.no_grad()
def streaming_topk_logits(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None = None,
    k: int = 64,
    chunk_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract exact Top-K logits & token indices `[N, K]` by streaming vocabulary chunks
    (peak logit VRAM `O(N * chunk_size)` instead of `O(N * V)`!)."""
    h = hidden.detach().reshape(-1, int(hidden.shape[-1]))
    w = lm_head_weight.detach()
    b = lm_head_bias.detach() if lm_head_bias is not None else None
    n_tok = int(h.shape[0])
    vocab = int(w.shape[0])
    k_eff = min(int(k), vocab)

    best_vals: torch.Tensor | None = None
    best_idx: torch.Tensor | None = None

    for v0 in range(0, vocab, int(chunk_size)):
        v1 = min(v0 + int(chunk_size), vocab)
        wc = w[v0:v1].to(dtype=h.dtype)
        bc = b[v0:v1].to(dtype=h.dtype) if b is not None else None
        logits_c = F.linear(h, wc, bc).float()
        kc = min(k_eff, v1 - v0)
        vals_c, idx_c = torch.topk(logits_c, k=kc, dim=-1)
        idx_c = idx_c + v0
        if best_vals is None:
            best_vals, best_idx = vals_c, idx_c
        else:
            assert best_idx is not None
            cat_v = torch.cat([best_vals, vals_c], dim=-1)
            cat_i = torch.cat([best_idx, idx_c], dim=-1)
            top_v, sel = torch.topk(cat_v, k=k_eff, dim=-1)
            top_i = torch.gather(cat_i, dim=-1, index=sel)
            best_vals, best_idx = top_v, top_i

    assert best_vals is not None and best_idx is not None
    return best_vals, best_idx


class DFlash2DraftHead(nn.Module):
    """Lightweight `DFlash2` block-parallel speculative draft projector aligning hidden states
    and next-token distributions to the updated teacher model."""

    def __init__(
        self,
        hidden_dim: int,
        vocab_size: int,
        draft_dim: int | None = None,
        shared_lm_head: nn.Linear | None = None,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.draft_dim = int(draft_dim or hidden_dim)
        self.vocab_size = int(vocab_size)
        dt = dtype or torch.float32
        self.norm = nn.LayerNorm(self.hidden_dim, device=device, dtype=dt)
        self.fc1 = nn.Linear(self.hidden_dim, self.draft_dim, bias=False, device=device, dtype=dt)
        self.fc2 = nn.Linear(self.draft_dim, self.hidden_dim, bias=False, device=device, dtype=dt)
        if shared_lm_head is not None:
            self.lm_head = shared_lm_head
            self._owns_head = False
        else:
            self.lm_head = nn.Linear(self.hidden_dim, self.vocab_size, bias=False, device=device, dtype=dt)
            self._owns_head = True

    def forward_hidden(self, teacher_hidden: torch.Tensor) -> torch.Tensor:
        h = self.norm(teacher_hidden)
        return teacher_hidden + self.fc2(F.silu(self.fc1(h)))

    def forward(self, teacher_hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(teacher_hidden))


@dataclass
class CoDistillStepStats:
    active: bool
    step: int
    kl_loss: float
    hidden_cos_loss: float
    total_loss: float
    top1_agreement: float
    top5_agreement: float


class DFlash2CoDistillHook:
    """Lightweight online co-distillation hook tapping teacher hidden states + Top-K logits
    during the final `tail_fraction` (default 10%) of training or a dedicated post-fold pass."""

    def __init__(
        self,
        teacher_tap_module: nn.Module,
        teacher_lm_head: nn.Module,
        draft_model: DFlash2DraftHead,
        draft_optimizer: torch.optim.Optimizer,
        total_steps: int = 100,
        start_fraction: float = 0.90,
        topk: int = 64,
        temperature: float = 1.0,
        hidden_align_weight: float = 0.25,
        vocab_chunk_size: int = 4096,
    ) -> None:
        self.teacher_tap_module = teacher_tap_module
        self.teacher_lm_head = teacher_lm_head
        self.draft_model = draft_model
        self.draft_optimizer = draft_optimizer
        self.total_steps = max(1, int(total_steps))
        self.start_step = int(self.total_steps * float(start_fraction))
        self.topk = int(topk)
        self.temperature = float(temperature)
        self.hidden_align_weight = float(hidden_align_weight)
        self.vocab_chunk_size = int(vocab_chunk_size)

        self._captured_hidden: torch.Tensor | None = None
        self._step_count = 0
        self._history: list[CoDistillStepStats] = []
        self._hook_handle = teacher_tap_module.register_forward_hook(self._on_teacher_forward)

    def _on_teacher_forward(self, _mod: nn.Module, _inp: tuple, out: object) -> None:
        if self._step_count < self.start_step:
            return
        t = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(t, torch.Tensor):
            self._captured_hidden = t.detach()

    def is_active_at(self, step: int | None = None) -> bool:
        s = self._step_count if step is None else int(step)
        return s >= self.start_step

    def step(self, force: bool = False) -> CoDistillStepStats:
        """Run one zero-full-vocab Top-K KL + hidden-cosine alignment update on `draft_model`."""
        cur_step = self._step_count
        self._step_count += 1
        if (not force and cur_step < self.start_step) or self._captured_hidden is None:
            return CoDistillStepStats(False, cur_step, 0.0, 0.0, 0.0, 0.0, 0.0)

        h_teacher = self._captured_hidden
        self._captured_hidden = None
        h_flat = h_teacher.reshape(-1, int(h_teacher.shape[-1]))

        t_w = getattr(self.teacher_lm_head, "weight")
        t_b = getattr(self.teacher_lm_head, "bias", None)

        # Stream exact teacher Top-K logits with ZERO `[N, V]` allocation!
        with torch.no_grad():
            t_topk_vals, t_topk_idx = streaming_topk_logits(
                h_flat, t_w, t_b, k=self.topk, chunk_size=self.vocab_chunk_size
            )

        self.draft_optimizer.zero_grad(set_to_none=True)
        h_draft = self.draft_model.forward_hidden(h_flat.to(next(self.draft_model.parameters()).dtype))
        d_w = self.draft_model.lm_head.weight
        d_b = self.draft_model.lm_head.bias

        kl = chunked_topk_kl(
            h_draft,
            d_w,
            t_topk_idx,
            t_topk_vals,
            bias=d_b,
            temperature=self.temperature,
            chunk_size=self.vocab_chunk_size,
        )
        cos_sim = F.cosine_similarity(h_draft.float(), h_flat.float(), dim=-1).mean()
        cos_loss = 1.0 - cos_sim
        total = kl + self.hidden_align_weight * cos_loss
        total.backward()
        self.draft_optimizer.step()

        # Measure live Top-1 / Top-5 teacher-draft token agreement on the tapped Top-K slice!
        with torch.no_grad():
            d_topk_vals, d_topk_idx = streaming_topk_logits(
                h_draft, d_w, d_b, k=min(5, self.topk), chunk_size=self.vocab_chunk_size
            )
            top1_agree = float((d_topk_idx[:, 0] == t_topk_idx[:, 0]).float().mean().item())
            top5_agree = float((d_topk_idx == t_topk_idx[:, :1]).any(dim=-1).float().mean().item())
            _ = d_topk_vals

        st = CoDistillStepStats(
            active=True,
            step=cur_step,
            kl_loss=float(kl.item()),
            hidden_cos_loss=float(cos_loss.item()),
            total_loss=float(total.item()),
            top1_agreement=top1_agree,
            top5_agreement=top5_agree,
        )
        self._history.append(st)
        return st

    def summary(self) -> dict[str, float | int]:
        if not self._history:
            return {"active_steps": 0, "initial_kl": 0.0, "final_kl": 0.0, "final_top1_agreement": 0.0}
        return {
            "active_steps": len(self._history),
            "initial_kl": self._history[0].kl_loss,
            "final_kl": self._history[-1].kl_loss,
            "initial_top1_agreement": self._history[0].top1_agreement,
            "final_top1_agreement": self._history[-1].top1_agreement,
            "final_top5_agreement": self._history[-1].top5_agreement,
        }

    def close(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None


def co_distill(
    teacher_tap_module: nn.Module,
    teacher_lm_head: nn.Module,
    draft_model: DFlash2DraftHead,
    draft_optimizer: torch.optim.Optimizer,
    total_steps: int = 100,
    start_fraction: float = 0.90,
    topk: int = 64,
    temperature: float = 1.0,
    hidden_align_weight: float = 0.25,
    vocab_chunk_size: int = 4096,
) -> DFlash2CoDistillHook:
    """Attach an online `DFlash2` speculative-draft co-distillation hook (`strata.spec.co_distill`)."""
    return DFlash2CoDistillHook(
        teacher_tap_module=teacher_tap_module,
        teacher_lm_head=teacher_lm_head,
        draft_model=draft_model,
        draft_optimizer=draft_optimizer,
        total_steps=total_steps,
        start_fraction=start_fraction,
        topk=topk,
        temperature=temperature,
        hidden_align_weight=hidden_align_weight,
        vocab_chunk_size=vocab_chunk_size,
    )


__all__ = [
    "CoDistillStepStats",
    "DFlash2CoDistillHook",
    "DFlash2DraftHead",
    "co_distill",
    "streaming_topk_logits",
]
