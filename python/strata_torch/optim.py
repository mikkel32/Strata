"""Strata GPU-fused optimizers (`StrataFusedAdamW` & `StrataMuon`) with M41 Single-Pass Multi-Tensor
AdamW + Global L2 GradClip + In-Kernel `TwoBitFast` Ternary Repack + Student FP16 Mirror + ZeroGrad.
"""

from __future__ import annotations

import math
import struct
from typing import Callable, Iterable

import torch
from torch.optim import Optimizer

from ._ffi import get_lib
from . import ops


def _collect_dirty_hooks(
    modules: torch.nn.Module | Iterable[torch.nn.Module] | None,
) -> list[torch.nn.Module]:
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


def _collect_all_modules(
    modules: torch.nn.Module | Iterable[torch.nn.Module] | None,
) -> list[torch.nn.Module]:
    if modules is None:
        return []
    roots = [modules] if isinstance(modules, torch.nn.Module) else list(modules)
    out: list[torch.nn.Module] = []
    seen: set[int] = set()
    for root in roots:
        for mod in root.modules():
            if id(mod) not in seen:
                seen.add(id(mod))
                out.append(mod)
    return out


def _tc_half_dtype(device: torch.device) -> torch.dtype:
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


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
    """M41 Single-Pass Multi-Tensor PTX AdamW + Global L2 GradClip + In-Kernel `TwoBitFast` Ternary
    Repack + Student FP16 Weight Mirror + ZeroGrad (3-4 launches total, 0 host syncs!).

    Automatically falls back cleanly to per-tensor PTX / PyTorch for non-CUDA or multi-group setups.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        max_grad_norm: float = 0.0,
        use_multi_tensor: bool = True,
        modules: torch.nn.Module | Iterable[torch.nn.Module] | None = None,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.max_grad_norm = float(max_grad_norm)
        self._dirty_modules = _collect_dirty_hooks(modules)
        self._all_modules = _collect_all_modules(modules)
        self._use_multi = bool(use_multi_tensor)
        self._mt_ready = False
        self._mt_step = 0
        self._mt_params: list[torch.nn.Parameter] = []
        self._mt_m: list[torch.Tensor] = []
        self._mt_v: list[torch.Tensor] = []
        self._mt_aux_ptrs: list[tuple[int, int, int, int]] = []  # (aux32, half40, flags, gmeta56)
        self._mt_aux_refs: list[tuple[torch.Tensor, ...]] = []
        self._mt_last_grad_ptrs: list[int] = []
        self._mt_last_aux_ptrs: list[tuple[int, int, int, int]] = []
        self._mt_param_to_moe: dict[int, tuple[torch.nn.Module, str]] = {}
        self._mt_param_to_ce: dict[int, torch.nn.Module] = {}
        self._mt_fused_moe_mods: list[torch.nn.Module] = []
        self._mt_external_dirty: list[torch.nn.Module] = []
        self._mt_has_ternary = False
        self._mt_desc: torch.Tensor | None = None
        self._mt_chunks: torch.Tensor | None = None
        self._mt_n_chunks = 0
        self._mt_sum_sq: torch.Tensor | None = None
        self._mt_clip_scale: torch.Tensor | None = None
        self._mt_sched_gpu: torch.Tensor | None = None
        self._mt_sched_ring: torch.Tensor | None = None
        self._mt_sched_events: list[torch.cuda.Event | None] = []

    def _can_use_multi_tensor(self) -> bool:
        if not (self._use_multi and ops.TORCH_OPS_REGISTERED and len(self.param_groups) == 1):
            return False
        ps = self.param_groups[0]["params"]
        if not ps:
            return False
        dev = ps[0].device
        if dev.type != "cuda":
            return False
        return all(
            p.is_cuda and p.device == dev and p.dtype == torch.float32 and p.is_contiguous()
            for p in ps
        )

    def _init_multi_tensor(self) -> None:
        from .nn import StrataChunkedCrossEntropy, StrataJaggedTernaryMoE

        ps = list(self.param_groups[0]["params"])
        dev = ps[0].device
        hdtype = _tc_half_dtype(dev)

        # Map parameter data_ptr -> fused ternary repack or FP16/BF16 student mirror owner!
        tern_map: dict[int, tuple[torch.nn.Module, str, torch.Tensor, torch.Tensor]] = {}
        half_map: dict[int, tuple[torch.nn.Module, torch.Tensor]] = {}
        fused_moes: set[int] = set()
        self._mt_fused_moe_mods = []
        self._mt_param_to_moe = {}
        self._mt_param_to_ce = {}
        for mod in self._all_modules:
            if isinstance(mod, StrataJaggedTernaryMoE) and mod.codec == "twobit":
                mod._ensure_packed()
                c = mod._cache
                if "up_u8" in c and "g_up_meta" in c:
                    mod._fused_repack_active = True
                    fused_moes.add(id(mod))
                    self._mt_fused_moe_mods.append(mod)
                    tern_map[mod.w_up.data_ptr()] = (mod, "up", c["up_u8"], c["g_up_meta"])
                    tern_map[mod.w_down.data_ptr()] = (mod, "dn", c["dn_u8"], c["g_dn_meta"])
            elif isinstance(mod, StrataChunkedCrossEntropy) and mod.use_tc:
                if mod._weight_half is None or mod._weight_half.device != dev:
                    mod._weight_half = mod.weight.detach().to(hdtype).contiguous()
                half_map[mod.weight.data_ptr()] = (mod, mod._weight_half)

        self._mt_external_dirty = [m for m in self._dirty_modules if id(m) not in fused_moes]
        self._mt_params = []
        self._mt_m = []
        self._mt_v = []
        self._mt_aux_ptrs = []
        self._mt_aux_refs = []
        self._mt_last_grad_ptrs = []
        self._mt_last_aux_ptrs = []
        self._mt_has_ternary = False

        chunks: list[tuple[int, int]] = []
        for idx, p in enumerate(ps):
            st = self.state[p]
            if len(st) == 0:
                st["step"] = 0
                st["exp_avg"] = torch.zeros_like(p)
                st["exp_avg_sq"] = torch.zeros_like(p)
            self._mt_params.append(p)
            self._mt_m.append(st["exp_avg"])
            self._mt_v.append(st["exp_avg_sq"])
            p_ptr = p.data_ptr()
            flags = 1  # decoupled weight decay on all params (matching original AdamW)
            aux32 = 0
            half40 = 0
            gmeta56 = 0
            refs: tuple[torch.Tensor, ...] = ()
            if p_ptr in tern_map:
                moe_mod, which, u8_buf, gm_buf = tern_map[p_ptr]
                aux32 = u8_buf.data_ptr()
                gmeta56 = gm_buf.data_ptr()
                flags |= 4  # M41 in-kernel TwoBitFast ternary repack + absmean gamma!
                self._mt_has_ternary = True
                self._mt_param_to_moe[idx] = (moe_mod, which)
                refs = (u8_buf, gm_buf)
            elif p_ptr in half_map:
                ce_mod, half_buf = half_map[p_ptr]
                half40 = half_buf.data_ptr()
                flags |= 2  # M41 in-kernel student FP16/BF16 mirror!
                self._mt_param_to_ce[idx] = ce_mod
                refs = (half_buf,)
            self._mt_aux_ptrs.append((aux32, half40, flags, gmeta56))
            self._mt_aux_refs.append(refs)
            self._mt_last_grad_ptrs.append(-1)
            n_el = int(p.numel())
            for off in range(0, n_el, 4096):
                chunks.append((idx, off))

        self._mt_desc = torch.empty((len(ps) * 64,), dtype=torch.uint8, device=dev)
        self._mt_chunks = torch.tensor(chunks, dtype=torch.int32, device=dev)
        self._mt_n_chunks = len(chunks)
        self._mt_sum_sq = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._mt_clip_scale = torch.ones((1,), dtype=torch.float32, device=dev)
        self._mt_sched_gpu = torch.zeros((8,), dtype=torch.float32, device=dev)
        self._mt_sched_ring = torch.zeros((16, 8), dtype=torch.float32, pin_memory=True)
        self._mt_sched_events = [None] * 16
        self._mt_ready = True

    def _sync_multi_descriptors(self) -> None:
        cur_ptrs = [
            (p.grad.data_ptr() if (p.grad is not None and p.grad.is_contiguous() and p.grad.dtype == torch.float32) else 0)
            for p in self._mt_params
        ]
        # Make any non-contiguous grad contiguous
        for i, p in enumerate(self._mt_params):
            if p.grad is not None and (not p.grad.is_contiguous() or p.grad.dtype != torch.float32):
                p.grad = p.grad.contiguous().float()
                cur_ptrs[i] = p.grad.data_ptr()

        # Re-validate live auxiliary buffer pointers (prevents use-after-free if eval()/load_state_dict()
        # re-populated a module cache between steps) and re-arm fused repack!
        cur_aux: list[tuple[int, int, int, int]] = list(self._mt_aux_ptrs)
        for idx, (moe_mod, which) in self._mt_param_to_moe.items():
            c = moe_mod._cache  # type: ignore[attr-defined]
            u8_key = "up_u8" if which == "up" else "dn_u8"
            gm_key = "g_up_meta" if which == "up" else "g_dn_meta"
            if u8_key not in c or gm_key not in c:
                moe_mod._ensure_packed()  # type: ignore[attr-defined]
                c = moe_mod._cache  # type: ignore[attr-defined]
            u8_buf, gm_buf = c[u8_key], c[gm_key]
            moe_mod._fused_repack_active = True  # type: ignore[attr-defined]
            moe_mod._strata_dirty = False  # type: ignore[attr-defined]
            cur_aux[idx] = (u8_buf.data_ptr(), 0, cur_aux[idx][2], gm_buf.data_ptr())
            self._mt_aux_refs[idx] = (u8_buf, gm_buf)
        for idx, ce_mod in self._mt_param_to_ce.items():
            half_buf = ce_mod._weight_half  # type: ignore[attr-defined]
            if half_buf is not None:
                cur_aux[idx] = (0, half_buf.data_ptr(), cur_aux[idx][2], 0)
                self._mt_aux_refs[idx] = (half_buf,)
        self._mt_aux_ptrs = cur_aux

        if cur_ptrs == self._mt_last_grad_ptrs and cur_aux == self._mt_last_aux_ptrs:
            return
        desc = bytearray()
        for p, g_ptr, m, v, (aux32, half40, flags, gmeta56) in zip(
            self._mt_params, cur_ptrs, self._mt_m, self._mt_v, cur_aux
        ):
            desc += struct.pack(
                "<6Q2IQ",
                p.data_ptr(),
                g_ptr,
                m.data_ptr(),
                v.data_ptr(),
                aux32,
                half40,
                int(p.numel()),
                flags,
                gmeta56,
            )
        assert self._mt_desc is not None
        self._mt_desc.copy_(torch.frombuffer(desc, dtype=torch.uint8))
        self._mt_last_grad_ptrs = cur_ptrs
        self._mt_last_aux_ptrs = list(cur_aux)

    def prepare_static_grads(self) -> None:
        """Pre-allocate persistent static FP32 grad buffers so descriptor pointers never change."""
        if self._can_use_multi_tensor():
            if not self._mt_ready:
                self._init_multi_tensor()
            for p in self._mt_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            self._sync_multi_descriptors()

    @torch.no_grad()
    def step(
        self,
        closure: Callable[[], torch.Tensor] | None = None,
        zero_grad: bool = False,
        clip_norm: float | None = None,
    ) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self._can_use_multi_tensor():
            if not self._mt_ready:
                self._init_multi_tensor()
            self._sync_multi_descriptors()
            g = self.param_groups[0]
            lr = float(g["lr"])
            beta1, beta2 = float(g["betas"][0]), float(g["betas"][1])
            eps = float(g["eps"])
            wd = float(g["weight_decay"])
            eff_clip = self.max_grad_norm if clip_norm is None else float(clip_norm)

            self._mt_step += 1
            t = self._mt_step
            assert (
                self._mt_sched_ring is not None
                and self._mt_sched_gpu is not None
                and self._mt_desc is not None
                and self._mt_chunks is not None
                and self._mt_sum_sq is not None
                and self._mt_clip_scale is not None
            )
            slot = (t - 1) & 15
            prev_ev = self._mt_sched_events[slot]
            if prev_ev is not None:
                prev_ev.synchronize()
            row = self._mt_sched_ring[slot]
            row[0] = lr
            row[1] = wd
            row[2] = 0.0
            row[3] = beta1
            row[4] = beta2
            row[5] = 1.0 / (1.0 - beta1**t)
            row[6] = 1.0 / (1.0 - beta2**t)
            row[7] = eps
            cur_stream = torch.cuda.current_stream(self._mt_sched_gpu.device)
            self._mt_sched_gpu.copy_(row, non_blocking=True)
            ev = prev_ev if prev_ev is not None else torch.cuda.Event(enable_timing=False)
            ev.record(cur_stream)
            self._mt_sched_events[slot] = ev

            lib = get_lib()
            stream = int(cur_stream.cuda_stream)
            clip_ptr = 0
            if eff_clip > 0.0:
                lib.check(
                    lib.cdll.strata_py_multi_grad_norm_sq(
                        self._mt_desc.data_ptr(),
                        self._mt_chunks.data_ptr(),
                        self._mt_sum_sq.data_ptr(),
                        self._mt_n_chunks,
                        stream,
                    ),
                    "strata_py_multi_grad_norm_sq",
                )
                lib.check(
                    lib.cdll.strata_py_compute_clip_scale(
                        self._mt_sum_sq.data_ptr(),
                        self._mt_clip_scale.data_ptr(),
                        0,
                        eff_clip,
                        stream,
                    ),
                    "strata_py_compute_clip_scale",
                )
                clip_ptr = self._mt_clip_scale.data_ptr()

            lib.check(
                lib.cdll.strata_py_multi_adamw_ema_step(
                    self._mt_desc.data_ptr(),
                    self._mt_chunks.data_ptr(),
                    self._mt_sched_gpu.data_ptr(),
                    clip_ptr,
                    self._mt_n_chunks,
                    1 if zero_grad else 0,
                    stream,
                ),
                "strata_py_multi_adamw_ema_step",
            )
            if self._mt_has_ternary:
                ops.finalize_ternary_gammas_ptrs(
                    self._mt_desc.data_ptr(), len(self._mt_params), stream
                )
                for mod in self._mt_fused_moe_mods:
                    mod._pack_count += 1  # type: ignore[attr-defined]
            for mod in self._mt_external_dirty:
                mod.mark_dirty()
            return loss

        # Fallback: per-parameter PTX / PyTorch AdamW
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
                if zero_grad:
                    p.grad.zero_()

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
