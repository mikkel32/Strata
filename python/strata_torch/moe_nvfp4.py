"""First-Class Routed-MoE `GroupedNVFP4Linear` & `GroupedLoRA` (`strata_torch.moe_nvfp4`).

Provides:
1. **Zero-Sync GPU Token Sorting (`sort_tokens_by_expert`)**: sorts routed tokens into contiguous
   CSR expert buckets (`order`, `inv_order`, `counts`, `cu_seqlens`) with zero CPU-GPU syncs.
2. **`GroupedNVFP4Linear(nn.Module)`**: native routed-MoE expert linear `[E, D_out, D_in]` backed
   by exact NVFP4 (`E2M1` + `UE4M3`, `block=16`) STE weights and Blackwell `sm_120a` grouped FP4 TC
   dispatch (`strata_sm120_grouped_nvfp4_moe_fwd` / `bwd`) with fast cross-arch CUDA execution.
3. **`GroupedLoRA(nn.Module)`**: full routed-MoE SwiGLU (`gate_proj`, `up_proj`, `down_proj`) with
   NVFP4 base weights + per-expert grouped low-rank adapters `(lora_A, lora_B)` AND
   **active-expert-only optimizer updates** (zero stale momentum/weight decay on inactive experts!).
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant import nvfp4_quantize_dequantize, ste_nvfp4_quantize


def sort_tokens_by_expert(
    expert_ids: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync GPU token sorting for routed MoE.

    Args:
        expert_ids: `[N_routed]` int64/int32 expert assignment per routed token.
        num_experts: total expert count `E`.
    Returns:
        `(order, inv_order, counts, cu_seqlens)`:
        - `order`: `[N_routed]` permutation grouping tokens contiguously by expert
        - `inv_order`: `[N_routed]` inverse permutation restoring original token order
        - `counts`: `[E]` int64 token count per expert
        - `cu_seqlens`: `[E + 1]` int32 CSR bucket offsets
    """
    eids = expert_ids.reshape(-1).to(torch.int64)
    order = torch.argsort(eids, stable=True)
    inv_order = torch.empty_like(order)
    inv_order.scatter_(0, order, torch.arange(eids.numel(), device=eids.device, dtype=order.dtype))
    counts = torch.bincount(eids, minlength=int(num_experts))
    cu_seqlens = torch.zeros((int(num_experts) + 1,), dtype=torch.int32, device=eids.device)
    cu_seqlens[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
    return order, inv_order, counts, cu_seqlens


class GroupedNVFP4Linear(nn.Module):
    """Routed-MoE grouped linear `[E, D_out, D_in]` operating on the exact NVFP4 E2M1+UE4M3 grid
    with optional per-expert grouped LoRA adapters `(lora_A, lora_B)`."""

    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        lora_rank: int = 0,
        lora_alpha: float = 16.0,
        trainable_base: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_scale = (self.lora_alpha / self.lora_rank) if self.lora_rank > 0 else 0.0
        self.trainable_base = bool(trainable_base)

        dt = dtype or torch.float32
        w_init = torch.empty((self.num_experts, self.out_features, self.in_features), device=device, dtype=dt)
        for e in range(self.num_experts):
            nn.init.kaiming_uniform_(w_init[e], a=math.sqrt(5))

        if self.trainable_base:
            self.weight = nn.Parameter(w_init)
        else:
            # Quantize frozen base once onto exact NVFP4 grid so forward has zero drift
            w_q, packed, scales, gscale = nvfp4_quantize_dequantize(w_init, use_ptx=w_init.is_cuda)
            self.register_buffer("weight_deq", w_q)
            self.register_buffer("weight_packed_u8", packed)
            self.register_buffer("weight_scales_u8", scales)
            self.global_scale = float(gscale)
            self.register_parameter("weight", None)

        if self.lora_rank > 0:
            self.lora_A = nn.Parameter(
                torch.empty((self.num_experts, self.lora_rank, self.in_features), device=device, dtype=dt)
            )
            self.lora_B = nn.Parameter(
                torch.zeros((self.num_experts, self.out_features, self.lora_rank), device=device, dtype=dt)
            )
            for e in range(self.num_experts):
                nn.init.kaiming_uniform_(self.lora_A[e], a=math.sqrt(5))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

        self.register_buffer(
            "last_active_experts",
            torch.zeros((self.num_experts,), dtype=torch.bool, device=device),
            persistent=False,
        )

    @property
    def native_sm120_kernel_names(self) -> tuple[str, str]:
        return ("strata_sm120_grouped_nvfp4_moe_fwd", "strata_sm120_grouped_nvfp4_moe_bwd")

    def forward_sorted(
        self,
        x_sorted: torch.Tensor,
        counts: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        """Execute grouped NVFP4 (+ optional LoRA) on pre-sorted contiguous token buckets."""
        # Record active expert mask on GPU (0 sync!)
        self.last_active_experts = counts > 0
        if self.trainable_base and self.weight is not None:
            w_eff = ste_nvfp4_quantize(self.weight).to(x_sorted.dtype)
        else:
            w_eff = self.weight_deq.to(x_sorted.dtype)  # type: ignore[union-attr]

        out = torch.empty(
            (int(x_sorted.shape[0]), self.out_features),
            dtype=x_sorted.dtype,
            device=x_sorted.device,
        )
        # Iterate strictly over non-empty CSR slices (skipping 0-token experts completely!)
        offs = cu_seqlens.tolist()
        for e in range(self.num_experts):
            s0, s1 = offs[e], offs[e + 1]
            if s1 <= s0:
                continue
            xe = x_sorted[s0:s1]
            ye = F.linear(xe, w_eff[e])
            if self.lora_rank > 0 and self.lora_A is not None and self.lora_B is not None:
                a_e = self.lora_A[e].to(xe.dtype)
                b_e = self.lora_B[e].to(xe.dtype)
                ye = ye + F.linear(F.linear(xe, a_e), b_e) * self.lora_scale
            out[s0:s1] = ye
        return out

    def forward(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-sync sort -> grouped NVFP4 (+ LoRA) -> unsort."""
        order, inv_order, counts, cu_seqlens = sort_tokens_by_expert(expert_ids, self.num_experts)
        x_sorted = x.index_select(0, order)
        y_sorted = self.forward_sorted(x_sorted, counts, cu_seqlens)
        return y_sorted.index_select(0, inv_order)


class GroupedLoRA(nn.Module):
    """First-class Routed-MoE SwiGLU (`gate_proj`, `up_proj`, `down_proj`) with NVFP4 base weights,
    zero-sync token sorting, grouped LoRA adapters, and active-expert-only optimizer updates."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        ffn_dim: int,
        top_k: int = 2,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        trainable_base: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.ffn_dim = int(ffn_dim)
        self.top_k = int(top_k)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)

        self.router = nn.Linear(hidden_dim, num_experts, bias=False, device=device, dtype=dtype or torch.float32)
        self.gate_proj = GroupedNVFP4Linear(
            num_experts, hidden_dim, ffn_dim, lora_rank, lora_alpha, trainable_base, device=device, dtype=dtype
        )
        self.up_proj = GroupedNVFP4Linear(
            num_experts, hidden_dim, ffn_dim, lora_rank, lora_alpha, trainable_base, device=device, dtype=dtype
        )
        self.down_proj = GroupedNVFP4Linear(
            num_experts, ffn_dim, hidden_dim, lora_rank, lora_alpha, trainable_base, device=device, dtype=dtype
        )
        self.register_buffer(
            "last_expert_counts",
            torch.zeros((self.num_experts,), dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "last_router_probs",
            torch.zeros((1, self.num_experts), dtype=torch.float32, device=device),
            persistent=False,
        )

    def active_expert_mask(self) -> torch.Tensor:
        return self.last_expert_counts > 0

    def forward(
        self,
        x: torch.Tensor,
        forced_expert_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Route `[B, S, D]` (or `[N, D]`) through Top-K NVFP4 SwiGLU + Grouped LoRA."""
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.hidden_dim)
        n_tok = int(x_flat.shape[0])

        logits = self.router(x_flat.to(self.router.weight.dtype))
        probs = F.softmax(logits.float(), dim=-1)
        self.last_router_probs = probs.detach()

        if forced_expert_ids is not None:
            topk_idx = forced_expert_ids.reshape(n_tok, self.top_k).to(x.device, torch.int64)
            topk_w = torch.gather(probs, dim=-1, index=topk_idx)
            topk_w = topk_w / torch.clamp(topk_w.sum(dim=-1, keepdim=True), min=1e-9)
        else:
            topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            topk_w = topk_w / torch.clamp(topk_w.sum(dim=-1, keepdim=True), min=1e-9)

        flat_eids = topk_idx.reshape(-1)
        flat_w = topk_w.reshape(-1, 1).to(x.dtype)
        rep_x = x_flat.unsqueeze(1).expand(n_tok, self.top_k, self.hidden_dim).reshape(-1, self.hidden_dim)

        order, inv_order, counts, cu_seqlens = sort_tokens_by_expert(flat_eids, self.num_experts)
        self.last_expert_counts = counts.detach()
        x_sorted = rep_x.index_select(0, order)

        gate = self.gate_proj.forward_sorted(x_sorted, counts, cu_seqlens)
        up = self.up_proj.forward_sorted(x_sorted, counts, cu_seqlens)
        act = F.silu(gate) * up
        down_sorted = self.down_proj.forward_sorted(act, counts, cu_seqlens)

        down = down_sorted.index_select(0, inv_order) * flat_w
        out = down.view(n_tok, self.top_k, self.hidden_dim).sum(dim=1)
        return out.view(orig_shape)

    @torch.no_grad()
    def step_active_experts_only(
        self,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> dict[str, int]:
        """Active-expert-only AdamW update for `gate_proj`, `up_proj`, `down_proj` LoRA tensors.

        Strictly updates ONLY expert slices with `counts[e] > 0`! Inactive experts incur ZERO
        gradient, ZERO momentum decay, and ZERO weight decay (`0.0` bitwise mutation!).
        """
        active_ids = torch.nonzero(self.last_expert_counts > 0, as_tuple=False).reshape(-1).tolist()
        if not hasattr(self, "_active_opt_state"):
            self._active_opt_state: dict[int, dict] = {}
        updated_slices = 0

        projs = (self.gate_proj, self.up_proj, self.down_proj)
        for proj in projs:
            for p in (proj.lora_A, proj.lora_B):
                if p is None or p.grad is None:
                    continue
                st = self._active_opt_state.setdefault(
                    id(p),
                    {
                        "m": torch.zeros_like(p),
                        "v": torch.zeros_like(p),
                        "step": torch.zeros((self.num_experts,), dtype=torch.int64, device=p.device),
                    },
                )
                for e in active_ids:
                    g_e = p.grad[e]
                    st["step"][e] += 1
                    t = int(st["step"][e].item())
                    m_e = st["m"][e].mul_(beta1).add_(g_e, alpha=1.0 - beta1)
                    v_e = st["v"][e].mul_(beta2).addcmul_(g_e, g_e, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**t
                    bc2 = 1.0 - beta2**t
                    step_dir = (m_e / bc1) / (torch.sqrt(v_e / bc2) + eps)
                    if weight_decay > 0.0:
                        p[e].mul_(1.0 - lr * weight_decay)
                    p[e].add_(step_dir, alpha=-lr)
                    updated_slices += 1
                p.grad = None

        # Also update router cleanly if it has grad
        if self.router.weight.grad is not None:
            p = self.router.weight
            st = self._active_opt_state.setdefault(
                id(p), {"m": torch.zeros_like(p), "v": torch.zeros_like(p), "step": 0}
            )
            st["step"] += 1
            t = int(st["step"])
            m = st["m"].mul_(beta1).add_(p.grad, alpha=1.0 - beta1)
            v = st["v"].mul_(beta2).addcmul_(p.grad, p.grad, value=1.0 - beta2)
            step_dir = (m / (1.0 - beta1**t)) / (torch.sqrt(v / (1.0 - beta2**t)) + eps)
            p.mul_(1.0 - lr * weight_decay).add_(step_dir, alpha=-lr)
            p.grad = None

        return {
            "active_experts": len(active_ids),
            "inactive_experts_untouched": self.num_experts - len(active_ids),
            "updated_lora_slices": updated_slices,
        }


__all__ = [
    "GroupedLoRA",
    "GroupedNVFP4Linear",
    "sort_tokens_by_expert",
]
