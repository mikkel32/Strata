"""Strata GPU-fused optimizers (`StrataFusedAdamW` & `StrataMuon`) with automatic ternary cache invalidation.

Both optimizers invoke Strata's native single-kernel PTX `strata_rt_adamw_step` on contiguous FP32
CUDA parameters and automatically call `module.mark_dirty()` on registered `StrataTernaryLinear` /
`StrataJaggedTernaryMoE` modules after each `.step()` so packed weights stay 100% synchronized.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable

import torch
from torch.optim import Optimizer

from . import ops


def _collect_dirty_hooks(modules: torch.nn.Module | Iterable[torch.nn.Module] | None) -> list[torch.nn.Module]:
    if modules is None:
        return []
    roots = [modules] if isinstance(modules, torch.nn.Module) else list(modules)
    hooks: list[torch.nn.Module] = []
    seen: set[int] = set()
    for root in roots:
        for mod in root.modules():
            if hasattr(mod, "mark_dirty") and callable(mod.mark_dirty) and id(mod) not in seen:
                seen.add(id(mod))
                hooks.append(mod)
    return hooks


def _zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization (`a*X + b*(XX^T)X + c*(XX^T)^2 X`) on Tensor Cores."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    major = torch.cuda.get_device_capability(g.device)[0] if g.is_cuda else 0
    work_dtype = torch.bfloat16 if major >= 8 else (torch.float16 if g.is_cuda else torch.float32)
    x = g.to(work_dtype)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.t()
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.t()
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.t()
    return x.to(g.dtype)


class StrataFusedAdamW(Optimizer):
    """Fused single-kernel PTX AdamW optimizer with automatic ternary packed-weight cache invalidation."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        modules: torch.nn.Module | Iterable[torch.nn.Module] | None = None,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self._dirty_modules = _collect_dirty_hooks(modules)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            use_ptx_fast = (
                ops.TORCH_OPS_REGISTERED
                and abs(beta1 - 0.9) < 1e-6
                and abs(beta2 - 0.999) < 1e-6
                and abs(eps - 1e-8) < 1e-11
            )
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["step"] += 1
                step_num = int(state["step"])
                m = state["exp_avg"]
                v = state["exp_avg_sq"]

                if (
                    use_ptx_fast
                    and p.is_cuda
                    and p.dtype == torch.float32
                    and p.is_contiguous()
                    and grad.dtype == torch.float32
                ):
                    g_c = grad if grad.is_contiguous() else grad.contiguous()
                    stream = int(torch.cuda.current_stream(p.device).cuda_stream)
                    ops.adamw_step_ptrs(
                        p.data_ptr(),
                        g_c.data_ptr(),
                        m.data_ptr(),
                        v.data_ptr(),
                        p.numel(),
                        lr,
                        wd,
                        step_num,
                        stream,
                    )
                    # Bump PyTorch tensor version so version-tracked caches see in-place PTX mutation!
                    p.add_(0.0)
                else:
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**step_num
                    bc2 = 1.0 - beta2**step_num
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(m, denom, value=-lr / bc1)

        for mod in self._dirty_modules:
            mod.mark_dirty()
        return loss


class StrataMuon(Optimizer):
    """Production Muon optimizer: Newton-Schulz orthogonalized momentum for 2D hidden matrices +
    Strata fused PTX AdamW for 1D, 3D (MoE experts), embeddings, and heads.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        ns_steps: int = 5,
        adamw_lr: float = 3e-4,
        weight_decay: float = 0.01,
        max_muon_dim: int = 8192,
        modules: torch.nn.Module | Iterable[torch.nn.Module] | None = None,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            ns_steps=ns_steps,
            adamw_lr=adamw_lr,
            weight_decay=weight_decay,
            max_muon_dim=max_muon_dim,
        )
        super().__init__(params, defaults)
        self._dirty_modules = _collect_dirty_hooks(modules)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            muon_lr = float(group["lr"])
            mom = float(group["momentum"])
            ns_steps = int(group["ns_steps"])
            adamw_lr = float(group["adamw_lr"])
            wd = float(group["weight_decay"])
            max_dim = int(group["max_muon_dim"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                is_muon = (
                    p.ndim == 2
                    and min(p.shape) >= 32
                    and max(p.shape) <= max_dim
                )
                if is_muon:
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(grad)
                    g_nesterov = grad.add(buf, alpha=mom)
                    orth = _zeropower_via_newtonschulz5(g_nesterov, steps=ns_steps)
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if wd != 0.0:
                        p.mul_(1.0 - muon_lr * wd)
                    p.add_(orth, alpha=-muon_lr * scale)
                else:
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    step_num = int(state["step"])
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    if (
                        ops.TORCH_OPS_REGISTERED
                        and p.is_cuda
                        and p.dtype == torch.float32
                        and p.is_contiguous()
                        and grad.dtype == torch.float32
                    ):
                        g_c = grad if grad.is_contiguous() else grad.contiguous()
                        stream = int(torch.cuda.current_stream(p.device).cuda_stream)
                        ops.adamw_step_ptrs(
                            p.data_ptr(),
                            g_c.data_ptr(),
                            m.data_ptr(),
                            v.data_ptr(),
                            p.numel(),
                            adamw_lr,
                            wd,
                            step_num,
                            stream,
                        )
                        p.add_(0.0)
                    else:
                        if wd != 0.0:
                            p.mul_(1.0 - adamw_lr * wd)
                        m.mul_(0.9).add_(grad, alpha=0.1)
                        v.mul_(0.999).addcmul_(grad, grad, value=0.001)
                        bc1 = 1.0 - 0.9**step_num
                        bc2 = 1.0 - 0.999**step_num
                        p.addcdiv_(m, (v.sqrt() / math.sqrt(bc2)).add_(1e-8), value=-adamw_lr / bc1)

        for mod in self._dirty_modules:
            mod.mark_dirty()
        return loss
