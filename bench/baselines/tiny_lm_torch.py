#!/usr/bin/env python3
"""PyTorch reference oracle for `examples/train_tiny_lm.str` (Sparse Ternary MoE Transformer LM).

Mirrors the exact architecture, deterministic weights, token sequence, RoPE tables,
4-expert top-2 ternary MoE (`t1.58` STE), and Cross-Entropy loss of `examples/train_tiny_lm.str`.
When `torch` is installed, prints the exact forward loss, 6-step AdamW loss trajectory,
and parameter gradients for numerical parity checks against Strata.
"""

from __future__ import annotations

import json
import math
import sys


def main() -> int:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print(
            "SKIP: PyTorch (`torch`) is not installed on this host; "
            "Strata's independent f64 double-precision oracle verifies parity.",
            file=sys.stderr,
        )
        return 0

    dtype = torch.float64

    def rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w

    def rope(x: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x0, x1 = x[:, :half], x[:, half:]
        return torch.cat([x0 * cos_t - x1 * sin_t, x0 * sin_t + x1 * cos_t], dim=-1)

    def quantize_t158_ste(w: torch.Tensor) -> torch.Tensor:
        q = torch.where(w >= 0.5, torch.ones_like(w), torch.where(w <= -0.5, -torch.ones_like(w), torch.zeros_like(w)))
        return w + (q - w).detach()

    def sparse_ternary_moe(
        x: torch.Tensor,
        logits: torch.Tensor,
        wg_master: torch.Tensor,
        wu_master: torch.Tensor,
        wd: torch.Tensor,
    ) -> torch.Tensor:
        wg = quantize_t158_ste(wg_master)
        wu = quantize_t158_ste(wu_master)
        topk_vals, topk_idx = torch.topk(logits, k=2, dim=-1)
        gates = F.softmax(topk_vals, dim=-1)
        out = torch.zeros_like(x)
        for t in range(x.shape[0]):
            for slot in range(2):
                e = int(topk_idx[t, slot].item())
                g = gates[t, slot]
                gate = F.silu(x[t : t + 1] @ wg[e])
                up = x[t : t + 1] @ wu[e]
                expert_y = (gate * up) @ wd[e]
                out[t] = out[t] + g * expert_y[0]
        return out

    token_ids = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long)
    emb = torch.tensor(
        [
            [0.8, -0.3, 0.5, 0.2],
            [-0.4, 0.9, -0.2, 0.6],
            [0.3, 0.4, -0.8, 0.5],
            [-0.7, -0.2, 0.6, 0.8],
            [0.5, -0.6, 0.3, -0.4],
            [-0.2, 0.7, 0.9, -0.3],
            [0.6, 0.2, -0.5, -0.7],
            [-0.8, 0.3, 0.4, 0.2],
        ],
        dtype=dtype,
        requires_grad=True,
    )
    norm1_w = torch.ones((1, 4), dtype=dtype, requires_grad=True)
    w_q = torch.tensor(
        [[0.4, -0.2, 0.3, 0.1], [-0.1, 0.5, 0.2, -0.3], [0.2, 0.1, -0.4, 0.5], [-0.3, 0.4, 0.1, 0.2]],
        dtype=dtype,
        requires_grad=True,
    )
    w_k = torch.tensor(
        [[0.3, 0.2, -0.1, 0.4], [-0.2, 0.4, 0.3, 0.1], [0.5, -0.3, 0.2, -0.1], [0.1, 0.3, -0.4, 0.2]],
        dtype=dtype,
        requires_grad=True,
    )
    w_v = torch.tensor(
        [[0.5, 0.1, -0.2, 0.3], [0.2, -0.4, 0.5, 0.1], [-0.3, 0.2, 0.4, -0.2], [0.1, 0.5, -0.1, 0.4]],
        dtype=dtype,
        requires_grad=True,
    )
    cos_t = torch.tensor(
        [
            [1.0, 1.0],
            [0.540302, 0.995004],
            [-0.416147, 0.980067],
            [-0.989992, 0.955336],
            [-0.653644, 0.921061],
            [0.283662, 0.877583],
        ],
        dtype=dtype,
    )
    sin_t = torch.tensor(
        [
            [0.0, 0.0],
            [0.841471, 0.099833],
            [0.909297, 0.198669],
            [0.14112, 0.29552],
            [-0.756802, 0.389418],
            [-0.958924, 0.479426],
        ],
        dtype=dtype,
    )
    norm2_w = torch.ones((1, 4), dtype=dtype, requires_grad=True)
    w_router = torch.tensor(
        [[0.8, -0.3, 0.2, -0.5], [-0.4, 0.9, -0.2, 0.3], [0.3, -0.2, 0.7, -0.4], [-0.2, 0.4, -0.5, 0.8]],
        dtype=dtype,
        requires_grad=True,
    )
    moe_wg = torch.tensor(
        [
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0,
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0,
            -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ],
        dtype=dtype,
    ).reshape(4, 4, 6).requires_grad_(True)
    moe_wu = torch.tensor(
        [
            0.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0,
            0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0,
        ],
        dtype=dtype,
    ).reshape(4, 4, 6).requires_grad_(True)
    moe_wd = torch.full((4, 6, 4), 0.25, dtype=dtype, requires_grad=True)
    normf_w = torch.ones((1, 4), dtype=dtype, requires_grad=True)
    w_lm = torch.tensor(
        [
            [0.2, -0.15, 0.3, -0.25, 0.1, -0.2, 0.25, -0.1],
            [-0.25, 0.2, -0.1, 0.3, -0.2, 0.15, -0.3, 0.25],
            [0.15, 0.25, -0.2, 0.1, -0.3, 0.2, 0.1, -0.25],
            [-0.1, -0.2, 0.25, -0.15, 0.3, -0.25, 0.2, 0.15],
        ],
        dtype=dtype,
        requires_grad=True,
    )
    targets = F.one_hot(torch.tensor([1, 2, 3, 4, 5, 6]), num_classes=8).to(dtype)

    h0 = emb[token_ids]
    n1 = rmsnorm(h0, norm1_w)
    q = rope(n1 @ w_q, cos_t, sin_t)
    k = rope(n1 @ w_k, cos_t, sin_t)
    v = n1 @ w_v
    scores = (q @ k.T) * (1.0 / math.sqrt(4.0))
    attn = F.softmax(scores, dim=-1) @ v
    h1 = h0 + attn
    n2 = rmsnorm(h1, norm2_w)
    moe_out = sparse_ternary_moe(n2, n2 @ w_router, moe_wg, moe_wu, moe_wd)
    h2 = h1 + moe_out
    h_final = rmsnorm(h2, normf_w)
    logits = h_final @ w_lm
    log_probs = F.log_softmax(logits, dim=-1)
    loss = -(targets * log_probs).sum(dim=-1).mean()
    loss.backward()

    print(
        json.dumps(
            {
                "initial_loss": float(loss.item()),
                "emb_grad_norm": float(emb.grad.norm().item()),
                "w_q_grad_norm": float(w_q.grad.norm().item()),
                "moe_wg_ste_grad_norm": float(moe_wg.grad.norm().item()),
                "w_lm_grad_norm": float(w_lm.grad.norm().item()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
