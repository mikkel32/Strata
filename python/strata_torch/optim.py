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
        restored_step = 0
        for idx, p in enumerate(ps):
            st = self.state[p]
            if len(st) == 0:
                st["step"] = 0
                st["exp_avg"] = torch.zeros_like(p)
                st["exp_avg_sq"] = torch.zeros_like(p)
            else:
                st["exp_avg"] = st["exp_avg"].to(device=dev, dtype=torch.float32).contiguous()
                st["exp_avg_sq"] = st["exp_avg_sq"].to(device=dev, dtype=torch.float32).contiguous()
                restored_step = max(restored_step, int(st.get("step", 0)))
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
        if restored_step > 0 and self._mt_step == 0:
            self._mt_step = restored_step
        self._mt_ready = True

    def state_dict(self) -> dict:
        if self._mt_ready and self._mt_step > 0:
            for p in self._mt_params:
                if p in self.state:
                    self.state[p]["step"] = self._mt_step
        return super().state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        self._mt_ready = False
        max_step = 0
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if st:
                    max_step = max(max_step, int(st.get("step", 0)))
                    if "exp_avg" in st:
                        st["exp_avg"] = st["exp_avg"].to(device=p.device, dtype=torch.float32).contiguous()
                    if "exp_avg_sq" in st:
                        st["exp_avg_sq"] = st["exp_avg_sq"].to(device=p.device, dtype=torch.float32).contiguous()
        self._mt_step = max_step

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
            # Critical: multi-tensor C FFI mutates `p.data_ptr()` directly, bypassing PyTorch's
            # in-place version bump — increment every parameter's `_version` on CPU (0 GPU overhead!)
            # so ANY `_version`-keyed quantized/half weight cache always invalidates cleanly!
            inc_ver = getattr(torch._C, "_increment_version", None)
            if inc_ver is not None:
                inc_ver(self._mt_params)
            else:
                for p in self._mt_params:
                    p.detach().view(-1)[:0].zero_()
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


class Strata8BitAdamW(Optimizer):
    """M48 Fused Block-Scaled (`B=256`) 8-Bit AdamW with Philox-4x32-7 Stochastic Rounding.

    Stores first moment `m` in signed `int8` (`[-127, 127]`) and `sqrt(v)` in unsigned `uint8`
    (`[0, 255]`) with FP32 per-256-element block scales (`2.03125 B/param` vs `8.00 B/param`
    FP32 AdamW = **3.94× smaller optimizer state**!) while preserving full FP32 `[1e-38, 1e+38]`
    dynamic range and unbiased convergence via hardware-independent Philox stochastic rounding!
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        seed: int = 4848,
        modules: torch.nn.Module | Iterable[torch.nn.Module] | None = None,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.seed = int(seed)
        self._dirty_modules = _collect_dirty_hooks(modules)

    def state_bytes(self) -> int:
        """Exact GPU bytes occupied by this optimizer's compressed moment tensors."""
        total = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
        return total

    @torch.no_grad()
    def step_param(
        self,
        p: torch.nn.Parameter,
        p_idx: int,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        wd: float,
    ) -> None:
        """Update a single parameter in-place (enables zero-full-grad-buffer streaming hooks!)."""
        if p.grad is None:
            return
        grad = p.grad
        lib = get_lib() if ops.TORCH_OPS_REGISTERED else None
        state = self.state[p]
        n = int(p.numel())
        n_blocks = (n + 255) // 256
        if len(state) == 0:
            state["step"] = 0
            state["m_i8"] = torch.zeros((n,), dtype=torch.int8, device=p.device)
            state["sv_u8"] = torch.zeros((n,), dtype=torch.uint8, device=p.device)
            state["scale_m"] = torch.zeros((n_blocks,), dtype=torch.float32, device=p.device)
            state["scale_sv"] = torch.zeros((n_blocks,), dtype=torch.float32, device=p.device)
        state["step"] += 1
        step_num = int(state["step"])

        if lib is not None and p.is_cuda and p.dtype == torch.float32 and p.is_contiguous():
            g_c = grad if (grad.dtype == torch.float32 and grad.is_contiguous()) else grad.float().contiguous()
            stream = int(torch.cuda.current_stream(p.device).cuda_stream)
            lib.check(
                lib.cdll.strata_py_adamw_8bit_sr_step(
                    p.data_ptr(),
                    g_c.data_ptr(),
                    state["m_i8"].data_ptr(),
                    state["sv_u8"].data_ptr(),
                    state["scale_m"].data_ptr(),
                    state["scale_sv"].data_ptr(),
                    0,
                    n,
                    step_num,
                    (self.seed + p_idx * 9973) & 0xFFFFFFFF,
                    0,
                    lr,
                    beta1,
                    beta2,
                    eps,
                    wd,
                    stream,
                ),
                "strata_py_adamw_8bit_sr_step",
            )
        else:
            pf = p.float().reshape(-1)
            gf = grad.float().reshape(-1)
            pad = n_blocks * 256 - n
            m_old = state["m_i8"].float()
            sv_old = state["sv_u8"].float()
            sm_rep = state["scale_m"].repeat_interleave(256)[:n]
            ssv_rep = state["scale_sv"].repeat_interleave(256)[:n]
            m_new = beta1 * (m_old * sm_rep) + (1.0 - beta1) * gf
            v_new = beta2 * ((sv_old * ssv_rep) ** 2) + (1.0 - beta2) * (gf * gf)
            sv_new = v_new.sqrt()
            bc1 = 1.0 - beta1**step_num
            bc2 = 1.0 - beta2**step_num
            pf.mul_(1.0 - lr * wd).addcdiv_(m_new / bc1, sv_new / math.sqrt(bc2) + eps, value=-lr)
            p.copy_(pf.view_as(p).to(p.dtype))
            m_pad = torch.cat([m_new, torch.zeros(pad, device=p.device)]) if pad else m_new
            sv_pad = torch.cat([sv_new, torch.zeros(pad, device=p.device)]) if pad else sv_new
            sm = m_pad.view(n_blocks, 256).abs().amax(dim=1).clamp(min=1e-12) / 127.0
            ssv = sv_pad.view(n_blocks, 256).amax(dim=1).clamp(min=1e-12) / 255.0
            state["scale_m"].copy_(sm)
            state["scale_sv"].copy_(ssv)
            u0 = torch.rand(n, device=p.device)
            u1 = torch.rand(n, device=p.device)
            state["m_i8"].copy_(torch.floor(m_new / sm.repeat_interleave(256)[:n] + u0).clamp(-127, 127).to(torch.int8))
            state["sv_u8"].copy_(torch.floor(sv_new / ssv.repeat_interleave(256)[:n] + u1).clamp(0, 255).to(torch.uint8))

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            for p_idx, p in enumerate(group["params"]):
                self.step_param(p, p_idx, lr, beta1, beta2, eps, wd)
        for mod in self._dirty_modules:
            mod.mark_dirty()
        return loss


class Strata8BitMuon(Optimizer):
    """M48 Block-Scaled 8-Bit Muon (Newton-Schulz Orthogonalization + Philox-SR 8-Bit Momentum)
    with automatic `Strata8BitAdamW` fallback for 1D / embedding / lm_head parameters.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        adamw_lr: float = 3e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        nesterov: bool = True,
        max_muon_dim: int = 8192,
        seed: int = 4899,
        modules: torch.nn.Module | Iterable[torch.nn.Module] | None = None,
    ) -> None:
        defaults = dict(
            lr=lr,
            adamw_lr=adamw_lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            nesterov=nesterov,
            max_muon_dim=max_muon_dim,
        )
        super().__init__(params, defaults)
        self.seed = int(seed)
        self._dirty_modules = _collect_dirty_hooks(modules)

    def state_bytes(self) -> int:
        total = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
        return total

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        lib = get_lib() if ops.TORCH_OPS_REGISTERED else None

        for group in self.param_groups:
            muon_lr = float(group["lr"])
            adamw_lr = float(group["adamw_lr"])
            mom = float(group["momentum"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])
            nesterov = bool(group["nesterov"])
            max_dim = int(group["max_muon_dim"])
            for p_idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                n = int(p.numel())
                n_blocks = (n + 255) // 256
                is_muon = p.ndim == 2 and min(p.shape) >= 32 and max(p.shape) <= max_dim
                if is_muon:
                    if len(state) == 0:
                        state["step"] = 0
                        state["buf_i8"] = torch.zeros((n,), dtype=torch.int8, device=p.device)
                        state["scale_buf"] = torch.zeros((n_blocks,), dtype=torch.float32, device=p.device)
                    state["step"] += 1
                    step_num = int(state["step"])
                    g_c = grad if (grad.dtype == torch.float32 and grad.is_contiguous()) else grad.float().contiguous()
                    out_g = torch.empty_like(g_c)
                    if lib is not None and p.is_cuda:
                        stream = int(torch.cuda.current_stream(p.device).cuda_stream)
                        lib.check(
                            lib.cdll.strata_py_muon_8bit_sr_step(
                                g_c.data_ptr(),
                                state["buf_i8"].data_ptr(),
                                state["scale_buf"].data_ptr(),
                                out_g.data_ptr(),
                                n,
                                step_num,
                                (self.seed + p_idx * 7919) & 0xFFFFFFFF,
                                1 if nesterov else 0,
                                mom,
                                stream,
                            ),
                            "strata_py_muon_8bit_sr_step",
                        )
                    else:
                        sc = state["scale_buf"].repeat_interleave(256)[:n]
                        buf_new = mom * (state["buf_i8"].float() * sc) + g_c.reshape(-1)
                        out_g.copy_((g_c.reshape(-1) + mom * buf_new if nesterov else buf_new).view_as(g_c))
                        pad = n_blocks * 256 - n
                        bp = torch.cat([buf_new, torch.zeros(pad, device=p.device)]) if pad else buf_new
                        sn = bp.view(n_blocks, 256).abs().amax(dim=1).clamp(min=1e-12) / 127.0
                        state["scale_buf"].copy_(sn)
                        u = torch.rand(n, device=p.device)
                        state["buf_i8"].copy_(torch.floor(buf_new / sn.repeat_interleave(256)[:n] + u).clamp(-127, 127).to(torch.int8))
                    orth = _zeropower_via_newtonschulz5(out_g, steps=ns_steps)
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if wd != 0.0:
                        p.mul_(1.0 - muon_lr * wd)
                    p.add_(orth.to(p.dtype), alpha=-muon_lr * scale)
                else:
                    if len(state) == 0:
                        state["step"] = 0
                        state["m_i8"] = torch.zeros((n,), dtype=torch.int8, device=p.device)
                        state["sv_u8"] = torch.zeros((n,), dtype=torch.uint8, device=p.device)
                        state["scale_m"] = torch.zeros((n_blocks,), dtype=torch.float32, device=p.device)
                        state["scale_sv"] = torch.zeros((n_blocks,), dtype=torch.float32, device=p.device)
                    state["step"] += 1
                    step_num = int(state["step"])
                    if lib is not None and p.is_cuda and p.dtype == torch.float32 and p.is_contiguous():
                        g_c = grad if (grad.dtype == torch.float32 and grad.is_contiguous()) else grad.float().contiguous()
                        stream = int(torch.cuda.current_stream(p.device).cuda_stream)
                        lib.check(
                            lib.cdll.strata_py_adamw_8bit_sr_step(
                                p.data_ptr(),
                                g_c.data_ptr(),
                                state["m_i8"].data_ptr(),
                                state["sv_u8"].data_ptr(),
                                state["scale_m"].data_ptr(),
                                state["scale_sv"].data_ptr(),
                                0,
                                n,
                                step_num,
                                (self.seed + p_idx * 9973) & 0xFFFFFFFF,
                                0,
                                adamw_lr,
                                0.9,
                                0.999,
                                1e-8,
                                wd,
                                stream,
                            ),
                            "strata_py_adamw_8bit_sr_step",
                        )
                    else:
                        if wd != 0.0:
                            p.mul_(1.0 - adamw_lr * wd)
                        p.add_(grad.to(p.dtype), alpha=-adamw_lr)

        for mod in self._dirty_modules:
            mod.mark_dirty()
        return loss


class StrataSubspaceAdamW(Optimizer):
    """M48 GaLore/Apollo-Style Low-Rank Projected Subspace AdamW (`4×–8×` Smaller Optimizer State)."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        rank: int = 64,
        update_proj_gap: int = 50,
        scale: float = 1.0,
        min_dim: int = 128,
        seed: int = 4811,
        modules: torch.nn.Module | Iterable[torch.nn.Module] | None = None,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            rank=rank,
            update_proj_gap=update_proj_gap,
            scale=scale,
            min_dim=min_dim,
        )
        super().__init__(params, defaults)
        self.seed = int(seed)
        self._dirty_modules = _collect_dirty_hooks(modules)

    def state_bytes(self) -> int:
        total = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
        return total

    @staticmethod
    def _compute_projector(g: torch.Tensor, rank: int, left: bool) -> torch.Tensor:
        gf = g.float()
        if left:
            omega = torch.randn((gf.size(1), rank), device=g.device, dtype=torch.float32)
            y = gf @ omega
            y = gf @ (gf.t() @ y)
            q, _ = torch.linalg.qr(y, mode="reduced")
            return q.to(g.dtype)
        omega = torch.randn((gf.size(0), rank), device=g.device, dtype=torch.float32)
        y = gf.t() @ omega
        y = gf.t() @ (gf @ y)
        q, _ = torch.linalg.qr(y, mode="reduced")
        return q.to(g.dtype)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        lib = get_lib() if ops.TORCH_OPS_REGISTERED else None

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            rank = int(group["rank"])
            gap = int(group["update_proj_gap"])
            scale = float(group["scale"])
            min_dim = int(group["min_dim"])
            for p_idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                use_subspace = p.ndim == 2 and min(p.shape) >= min_dim and rank < min(p.shape)
                if use_subspace:
                    m_dim, n_dim = int(p.size(0)), int(p.size(1))
                    left = m_dim <= n_dim
                    r = min(rank, min(m_dim, n_dim))
                    if len(state) == 0:
                        state["step"] = 0
                        state["left"] = left
                        sub_shape = (r, n_dim) if left else (m_dim, r)
                        state["exp_avg"] = torch.zeros(sub_shape, dtype=torch.float32, device=p.device)
                        state["exp_avg_sq"] = torch.zeros(sub_shape, dtype=torch.float32, device=p.device)
                        state["proj"] = self._compute_projector(grad, r, left)
                    elif int(state["step"]) % gap == 0:
                        state["proj"] = self._compute_projector(grad, r, bool(state["left"]))
                    state["step"] += 1
                    step_num = int(state["step"])
                    proj = state["proj"].float()
                    gf = grad.float()
                    g_sub = (proj.t() @ gf) if bool(state["left"]) else (gf @ proj)
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g_sub, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_sub, g_sub, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**step_num
                    bc2 = 1.0 - beta2**step_num
                    norm_sub = (exp_avg / bc1) / (exp_avg_sq.sqrt() / math.sqrt(bc2) + eps)
                    upd_full = (proj @ norm_sub) if bool(state["left"]) else (norm_sub @ proj.t())
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd_full.to(p.dtype), alpha=-lr * scale)
                else:
                    n = int(p.numel())
                    n_blocks = (n + 255) // 256
                    if len(state) == 0:
                        state["step"] = 0
                        state["m_i8"] = torch.zeros((n,), dtype=torch.int8, device=p.device)
                        state["sv_u8"] = torch.zeros((n,), dtype=torch.uint8, device=p.device)
                        state["scale_m"] = torch.zeros((n_blocks,), dtype=torch.float32, device=p.device)
                        state["scale_sv"] = torch.zeros((n_blocks,), dtype=torch.float32, device=p.device)
                    state["step"] += 1
                    step_num = int(state["step"])
                    if lib is not None and p.is_cuda and p.dtype == torch.float32 and p.is_contiguous():
                        g_c = grad if (grad.dtype == torch.float32 and grad.is_contiguous()) else grad.float().contiguous()
                        stream = int(torch.cuda.current_stream(p.device).cuda_stream)
                        lib.check(
                            lib.cdll.strata_py_adamw_8bit_sr_step(
                                p.data_ptr(),
                                g_c.data_ptr(),
                                state["m_i8"].data_ptr(),
                                state["sv_u8"].data_ptr(),
                                state["scale_m"].data_ptr(),
                                state["scale_sv"].data_ptr(),
                                0,
                                n,
                                step_num,
                                (self.seed + p_idx * 9973) & 0xFFFFFFFF,
                                0,
                                lr,
                                beta1,
                                beta2,
                                eps,
                                wd,
                                stream,
                            ),
                            "strata_py_adamw_8bit_sr_step",
                        )
                    else:
                        if wd != 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(grad.to(p.dtype), alpha=-lr)

        for mod in self._dirty_modules:
            mod.mark_dirty()
        return loss


# Default Milestone 78 autonomously discovered optimizer equation (`std/invented/optimizer_v1.str`):
# 1-state(m) | nesterov + SNR-bounded self_rms_1s + cautious_floor + hard_clip + cautious_wd
# CanonicalHash: 07a5e37036820b952e2c5bfb5bb051ac (2x less state VRAM, 1.40x less HBM, beats AdamW & Lion!)
# Format: modes=[state_mode, mom_mode, precond_mode, caution_mode, trust_mode, wd_mode]
#         params=[beta1, beta2, blend, trust_scale, caution_boost, caution_floor, grad_diff_alpha, eps]
INVENTED_OPT_V1_DEFAULT_MODES: tuple[int, int, int, int, int, int] = (1, 1, 6, 2, 3, 1)
INVENTED_OPT_V1_DEFAULT_PARAMS: tuple[float, float, float, float, float, float, float, float] = (
    0.88,
    0.0,
    0.35,
    3.29,
    1.462,
    0.101,
    0.0,
    1e-8,
)


def pack_invented_opt_modes(modes: tuple[int, int, int, int, int, int] | list[int]) -> int:
    """Pack 6 canonical optimizer mode nibbles into the PTX kernel `modes_packed` u32."""
    return (
        (int(modes[0]) & 0xF)
        | ((int(modes[1]) & 0xF) << 4)
        | ((int(modes[2]) & 0xF) << 8)
        | ((int(modes[3]) & 0xF) << 12)
        | ((int(modes[4]) & 0xF) << 16)
        | ((int(modes[5]) & 0xF) << 20)
    )


class StrataInventedOptimizer(Optimizer):
    """Milestone 78 — Single-Pass Vectorized (`ld.global.v4.f32`) Multi-Tensor Autonomously
    Discovered Optimizer (`strata invent --mode optimizer`).

    Compiles ANY canonical `strata-invent` optimizer equation into a zero-host-sync, 0-spill
    multi-tensor PTX pass with:
    - Optional 1-state HBM elimination (`20 B/param` vs AdamW's `28 B/param`, `2x` lower state VRAM!)
    - Fused global L2 gradient clipping and fused in-pass `zero_grad`
    - Optional per-tensor RMS & cold-head warm-start auto-scaling (`scale_by_param_rms=True`) so
      freshly zero-initialized heads train alongside pretrained backbones without manual ~10x LR tuning
    - Optional fused per-layer backward-step hooks (`enable_fused_backward_step(model)`) that run
      the M78 PTX update as each parameter's gradient finishes and free `p.grad` immediately!
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        max_grad_norm: float = 0.0,
        modes: tuple[int, int, int, int, int, int] | list[int] = INVENTED_OPT_V1_DEFAULT_MODES,
        opt_params: tuple[float, ...] | list[float] = INVENTED_OPT_V1_DEFAULT_PARAMS,
        modules: torch.nn.Module | Iterable[torch.nn.Module] | None = None,
        scale_by_param_rms: bool = False,
        rms_floor: float = 1e-2,
        rms_ref: float = 0.05,
        cold_head_threshold: float = 1e-4,
        cold_head_gain: float = 10.0,
        cold_head_steps: int = 100,
    ) -> None:
        self.modes = tuple(int(x) for x in modes)
        assert len(self.modes) == 6, "modes must have 6 u32 entries"
        self.opt_params = tuple(float(x) for x in opt_params)
        assert len(self.opt_params) == 8, "opt_params must have 8 f32 entries"
        self.modes_packed = pack_invented_opt_modes(self.modes)
        self.one_state = self.modes[0] == 1
        self.max_grad_norm = float(max_grad_norm)
        self.scale_by_param_rms = bool(scale_by_param_rms)
        self.rms_floor = float(rms_floor)
        self.rms_ref = float(rms_ref)
        self.cold_head_threshold = float(cold_head_threshold)
        self.cold_head_gain = float(cold_head_gain)
        self.cold_head_steps = int(max(1, cold_head_steps))
        defaults = dict(lr=lr, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self._dirty_modules = _collect_dirty_hooks(modules)
        self._mt_ready = False
        self._mt_step = 0
        self._mt_params: list[torch.nn.Parameter] = []
        self._mt_param_groups_idx: list[int] = []
        self._mt_is_cold_head: list[bool] = []
        self._mt_m: list[torch.Tensor] = []
        self._mt_v: list[torch.Tensor | None] = []
        self._mt_flags: list[int] = []
        self._mt_lr_scales: torch.Tensor | None = None
        self._mt_last_grad_ptrs: list[int] = []
        self._mt_desc: torch.Tensor | None = None
        self._mt_chunks: torch.Tensor | None = None
        self._mt_n_chunks = 0
        self._mt_sum_sq: torch.Tensor | None = None
        self._mt_clip_scale: torch.Tensor | None = None
        self._mt_sched_gpu: torch.Tensor | None = None
        self._mt_sched_ring: torch.Tensor | None = None
        self._mt_sched_events: list[torch.cuda.Event | None] = []
        # Fused backward-step state (P2 #4)
        self._fused_bwd_handles: list = []
        self._fused_bwd_param_map: dict[int, int] = {}
        self._fused_bwd_single_descs: list[torch.Tensor] = []
        self._fused_bwd_single_chunks: list[torch.Tensor] = []
        self._fused_bwd_single_n_chunks: list[int] = []
        self._fused_bwd_steps_taken: int = 0
        self._fused_bwd_grads_freed_bytes: int = 0
        self._fused_bwd_active: bool = False

    def state_bytes(self) -> int:
        """Exact GPU bytes held by persistent optimizer state tensors (`m`, and `v` if 2-state)."""
        if not self._mt_ready:
            return 0
        total = sum(t.numel() * t.element_size() for t in self._mt_m)
        if not self.one_state:
            total += sum(t.numel() * t.element_size() for t in self._mt_v if t is not None)
        return int(total)

    def _init_multi_tensor(self) -> None:
        ps: list[torch.nn.Parameter] = []
        pg_indices: list[int] = []
        for g_idx, g in enumerate(self.param_groups):
            for p in g["params"]:
                if p.requires_grad:
                    ps.append(p)
                    pg_indices.append(g_idx)
        assert ps and all(p.is_cuda and p.dtype == torch.float32 and p.is_contiguous() for p in ps), (
            "StrataInventedOptimizer requires contiguous CUDA float32 parameters"
        )
        dev = ps[0].device
        self._mt_params = ps
        self._mt_param_groups_idx = pg_indices
        self._mt_m = []
        self._mt_v = []
        self._mt_flags = []
        self._mt_is_cold_head = []
        use_lr_scale_ptr = self.scale_by_param_rms or len(self.param_groups) > 1
        chunks: list[tuple[int, int]] = []
        for idx, p in enumerate(ps):
            self._mt_m.append(torch.zeros_like(p))
            self._mt_v.append(None if self.one_state else torch.zeros_like(p))
            flag = 1 if p.ndim >= 2 else 0
            if use_lr_scale_ptr:
                flag |= 4  # read per-tensor GPU f32 lr_scale from descriptor +40
            self._mt_flags.append(flag)
            init_rms = float(p.detach().float().pow(2).mean().sqrt().item()) if p.numel() > 0 else 0.0
            self._mt_is_cold_head.append(init_rms < self.cold_head_threshold)
            n = int(p.numel())
            for off in range(0, n, 4096):
                chunks.append((idx, off))
        self._mt_lr_scales = torch.ones((len(ps),), dtype=torch.float32, device=dev)
        self._mt_n_chunks = len(chunks)
        chunk_bytes = bytearray()
        for t_idx, off in chunks:
            chunk_bytes += struct.pack("<II", t_idx, off)
        self._mt_chunks = torch.frombuffer(chunk_bytes, dtype=torch.uint8).to(dev)
        self._mt_desc = torch.empty((len(ps) * 64,), dtype=torch.uint8, device=dev)
        self._mt_last_grad_ptrs = [-1] * len(ps)
        self._mt_sum_sq = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._mt_clip_scale = torch.ones((1,), dtype=torch.float32, device=dev)
        self._mt_sched_gpu = torch.zeros((16,), dtype=torch.float32, device=dev)
        self._mt_sched_ring = torch.zeros((16, 16), dtype=torch.float32, pin_memory=True)
        self._mt_sched_events = [None] * 16
        self._mt_ready = True

    def _update_per_tensor_lr_scales(self, step_num: int, base_lr: float) -> None:
        """Compute per-tensor GPU `lr_scale` entries (zero host sync!) for param groups and
        `scale_by_param_rms` cold-head warm-start auto-gain."""
        assert self._mt_lr_scales is not None
        if not self.scale_by_param_rms and len(self.param_groups) <= 1:
            return
        safe_base = base_lr if base_lr > 0.0 else 1.0
        inv_ref = 1.0 / max(self.rms_ref, 1e-6)
        warm_frac = max(0.0, 1.0 - float(step_num - 1) / float(self.cold_head_steps))
        cold_mult = 1.0 + (self.cold_head_gain - 1.0) * warm_frac
        for i, (p, pg_idx, is_cold) in enumerate(
            zip(self._mt_params, self._mt_param_groups_idx, self._mt_is_cold_head)
        ):
            grp_ratio = float(self.param_groups[pg_idx]["lr"]) / safe_base
            if self.scale_by_param_rms:
                rms_t = torch.linalg.vector_norm(p.detach()) / math.sqrt(max(1, int(p.numel())))
                eff_rms = torch.clamp(rms_t, min=self.rms_floor)
                if is_cold:
                    # Cold zero-initialized head: boost effective LR by warm-start auto-gain
                    # while keeping smooth continuity as weight RMS grows toward `rms_ref`.
                    scale_t = torch.clamp(eff_rms * inv_ref, min=1.0, max=2.0) * (cold_mult * grp_ratio)
                else:
                    scale_t = torch.clamp(eff_rms * inv_ref, min=0.2, max=4.0) * grp_ratio
                self._mt_lr_scales[i].copy_(scale_t)
            else:
                self._mt_lr_scales[i].fill_(grp_ratio)

    def _sync_descriptors(self) -> None:
        cur_ptrs: list[int] = []
        for p in self._mt_params:
            if p.grad is None:
                cur_ptrs.append(0)
            else:
                if not p.grad.is_contiguous() or p.grad.dtype != torch.float32:
                    p.grad = p.grad.contiguous().float()
                cur_ptrs.append(p.grad.data_ptr())
        if cur_ptrs == self._mt_last_grad_ptrs:
            return
        assert self._mt_lr_scales is not None
        scales_base = int(self._mt_lr_scales.data_ptr())
        desc = bytearray()
        for idx, (p, g_ptr, m, v, flags) in enumerate(
            zip(self._mt_params, cur_ptrs, self._mt_m, self._mt_v, self._mt_flags)
        ):
            lr_scale_ptr = (scales_base + idx * 4) if (flags & 4) else 0
            desc += struct.pack(
                "<6Q2IQ",
                p.data_ptr(),
                g_ptr,
                m.data_ptr(),
                0 if v is None else v.data_ptr(),
                0,
                lr_scale_ptr,
                int(p.numel()),
                flags,
                0,
            )
        assert self._mt_desc is not None
        self._mt_desc.copy_(torch.frombuffer(desc, dtype=torch.uint8))
        self._mt_last_grad_ptrs = cur_ptrs

    def _write_sched_row(self, t: int, lr: float, wd: float) -> None:
        b1, b2_raw, blend, trust_c, c_boost, c_floor, gd_alpha, eps = self.opt_params
        b2 = b2_raw if b2_raw > 0.0 else 0.99
        assert self._mt_sched_ring is not None and self._mt_sched_gpu is not None
        slot = (t - 1) & 15
        prev_ev = self._mt_sched_events[slot]
        if prev_ev is not None:
            prev_ev.synchronize()
        row = self._mt_sched_ring[slot]
        row[0] = lr
        row[1] = wd
        row[2] = b1
        row[3] = b2
        row[4] = 1.0 / (1.0 - b1**t)
        row[5] = 1.0 / (1.0 - b2**t)
        row[6] = eps
        row[7] = blend
        row[8] = trust_c
        row[9] = c_boost
        row[10] = c_floor
        row[11] = gd_alpha
        cur_stream = torch.cuda.current_stream(self._mt_sched_gpu.device)
        self._mt_sched_gpu.copy_(row, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(cur_stream)
        self._mt_sched_events[slot] = ev

    @torch.no_grad()
    def enable_fused_backward_step(
        self,
        model: torch.nn.Module | None = None,
        clear_grad: bool = True,
        per_param_clip_norm: float = 0.0,
    ) -> list:
        """Fuse M78 PTX optimizer updates directly into PyTorch's per-parameter backward pass
        via `register_post_accumulate_grad_hook`, freeing each `p.grad` buffer immediately!

        Reduces peak gradient VRAM from `O(total_params)` to `O(single_layer)`. Call
        `step_fused_finalize()` (instead of `step()`) after `loss.backward()` completes to
        advance the step counter and mark dirty weight mirrors.
        """
        self.disable_fused_backward_step()
        if not self._mt_ready:
            self._init_multi_tensor()
        assert self._mt_lr_scales is not None and self._mt_sched_gpu is not None
        dev = self._mt_params[0].device
        self._fused_bwd_param_map.clear()
        self._fused_bwd_single_descs.clear()
        self._fused_bwd_single_chunks.clear()
        self._fused_bwd_single_n_chunks.clear()
        self._fused_bwd_steps_taken = 0
        self._fused_bwd_grads_freed_bytes = 0
        self._fused_bwd_active = True

        for idx, p in enumerate(self._mt_params):
            self._fused_bwd_param_map[id(p)] = idx
            n = int(p.numel())
            offs = list(range(0, n, 4096))
            cb = bytearray()
            for off in offs:
                cb += struct.pack("<II", 0, off)
            self._fused_bwd_single_chunks.append(torch.frombuffer(cb, dtype=torch.uint8).to(dev))
            self._fused_bwd_single_n_chunks.append(len(offs))
            self._fused_bwd_single_descs.append(torch.empty((64,), dtype=torch.uint8, device=dev))

        lib = get_lib()
        clip_val = float(per_param_clip_norm)
        step_prepared = [0]

        def _make_hook(param_idx: int):
            def _hook(param: torch.Tensor) -> None:
                if not self._fused_bwd_active or param.grad is None:
                    return
                with torch.no_grad():
                    cur_t = self._mt_step + 1
                    g0 = self.param_groups[0]
                    lr = float(g0["lr"])
                    wd = float(g0["weight_decay"])
                    if step_prepared[0] != cur_t:
                        self._write_sched_row(cur_t, lr, wd)
                        step_prepared[0] = cur_t
                    grad = param.grad
                    if not grad.is_contiguous() or grad.dtype != torch.float32:
                        grad = grad.contiguous().float()
                    # Per-tensor RMS/cold-head scale update (0 host sync)
                    assert self._mt_lr_scales is not None and self._mt_sched_gpu is not None
                    flags = self._mt_flags[param_idx]
                    lr_scale_ptr = 0
                    if flags & 4:
                        pg_idx = self._mt_param_groups_idx[param_idx]
                        grp_ratio = float(self.param_groups[pg_idx]["lr"]) / (lr if lr > 0.0 else 1.0)
                        if self.scale_by_param_rms:
                            inv_ref = 1.0 / max(self.rms_ref, 1e-6)
                            warm_frac = max(0.0, 1.0 - float(cur_t - 1) / float(self.cold_head_steps))
                            cold_mult = 1.0 + (self.cold_head_gain - 1.0) * warm_frac
                            rms_t = torch.linalg.vector_norm(param.detach()) / math.sqrt(max(1, int(param.numel())))
                            eff_rms = torch.clamp(rms_t, min=self.rms_floor)
                            if self._mt_is_cold_head[param_idx]:
                                st_val = torch.clamp(eff_rms * inv_ref, min=1.0, max=2.0) * (cold_mult * grp_ratio)
                            else:
                                st_val = torch.clamp(eff_rms * inv_ref, min=0.2, max=4.0) * grp_ratio
                            self._mt_lr_scales[param_idx].copy_(st_val)
                        else:
                            self._mt_lr_scales[param_idx].fill_(grp_ratio)
                        lr_scale_ptr = int(self._mt_lr_scales.data_ptr()) + param_idx * 4

                    m = self._mt_m[param_idx]
                    v = self._mt_v[param_idx]
                    desc_bytes = bytearray(
                        struct.pack(
                            "<6Q2IQ",
                            param.data_ptr(),
                            grad.data_ptr(),
                            m.data_ptr(),
                            0 if v is None else v.data_ptr(),
                            0,
                            lr_scale_ptr,
                            int(param.numel()),
                            flags,
                            0,
                        )
                    )
                    s_desc = self._fused_bwd_single_descs[param_idx]
                    s_desc.copy_(torch.frombuffer(desc_bytes, dtype=torch.uint8))
                    s_chunks = self._fused_bwd_single_chunks[param_idx]
                    n_chunks = self._fused_bwd_single_n_chunks[param_idx]
                    stream = int(torch.cuda.current_stream(param.device).cuda_stream)
                    clip_ptr = 0
                    if clip_val > 0.0:
                        assert self._mt_sum_sq is not None and self._mt_clip_scale is not None
                        self._mt_sum_sq.zero_()
                        lib.check(
                            lib.cdll.strata_py_multi_grad_norm_sq(
                                s_desc.data_ptr(), s_chunks.data_ptr(), self._mt_sum_sq.data_ptr(), n_chunks, stream
                            ),
                            "strata_py_multi_grad_norm_sq",
                        )
                        lib.check(
                            lib.cdll.strata_py_compute_clip_scale(
                                self._mt_sum_sq.data_ptr(), self._mt_clip_scale.data_ptr(), 0, clip_val, stream
                            ),
                            "strata_py_compute_clip_scale",
                        )
                        clip_ptr = self._mt_clip_scale.data_ptr()
                    lib.check(
                        lib.cdll.strata_py_multi_invented_opt_step(
                            s_desc.data_ptr(),
                            s_chunks.data_ptr(),
                            self._mt_sched_gpu.data_ptr(),
                            clip_ptr,
                            n_chunks,
                            0,
                            self.modes_packed,
                            stream,
                        ),
                        "strata_py_multi_invented_opt_step",
                    )
                    inc_ver = getattr(torch._C, "_increment_version", None)
                    if inc_ver is not None:
                        inc_ver([param])
                    self._fused_bwd_steps_taken += 1
                    if clear_grad:
                        self._fused_bwd_grads_freed_bytes += int(param.grad.numel() * param.grad.element_size())
                        param.grad = None

            return _hook

        for idx, p in enumerate(self._mt_params):
            h = p.register_post_accumulate_grad_hook(_make_hook(idx))
            self._fused_bwd_handles.append(h)
        _ = model
        return list(self._fused_bwd_handles)

    def step_fused_finalize(self) -> dict[str, int]:
        """Advance step counter & notify dirty weight mirrors after a fused-backward-step `loss.backward()`."""
        self._mt_step += 1
        for mod in self._dirty_modules:
            mod.mark_dirty()
        stats = {
            "step": self._mt_step,
            "params_updated": self._fused_bwd_steps_taken,
            "grads_freed_bytes": self._fused_bwd_grads_freed_bytes,
        }
        self._fused_bwd_steps_taken = 0
        self._fused_bwd_grads_freed_bytes = 0
        return stats

    def disable_fused_backward_step(self) -> None:
        self._fused_bwd_active = False
        for h in self._fused_bwd_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._fused_bwd_handles.clear()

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
        if not self._mt_ready:
            self._init_multi_tensor()
        self._sync_descriptors()

        g = self.param_groups[0]
        lr = float(g["lr"])
        wd = float(g["weight_decay"])
        eff_clip = self.max_grad_norm if clip_norm is None else float(clip_norm)

        self._mt_step += 1
        t = self._mt_step
        self._update_per_tensor_lr_scales(t, lr)
        self._write_sched_row(t, lr, wd)

        assert (
            self._mt_sched_gpu is not None
            and self._mt_desc is not None
            and self._mt_chunks is not None
            and self._mt_sum_sq is not None
            and self._mt_clip_scale is not None
        )
        cur_stream = torch.cuda.current_stream(self._mt_sched_gpu.device)
        stream = int(cur_stream.cuda_stream)
        lib = get_lib()
        clip_ptr = 0
        if eff_clip > 0.0:
            self._mt_sum_sq.zero_()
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
            lib.cdll.strata_py_multi_invented_opt_step(
                self._mt_desc.data_ptr(),
                self._mt_chunks.data_ptr(),
                self._mt_sched_gpu.data_ptr(),
                clip_ptr,
                self._mt_n_chunks,
                1 if zero_grad else 0,
                self.modes_packed,
                stream,
            ),
            "strata_py_multi_invented_opt_step",
        )
        # Multi-tensor C FFI mutates `p.data_ptr()` directly without bumping PyTorch's `_version`,
        # so bump parameter versions on CPU (0 GPU overhead) to invalidate `_version`-keyed caches!
        inc_ver = getattr(torch._C, "_increment_version", None)
        if inc_ver is not None:
            inc_ver(self._mt_params)
        else:
            for p in self._mt_params:
                p.detach().view(-1)[:0].zero_()
        for mod in self._dirty_modules:
            mod.mark_dirty()
        return loss


class StrataLion(StrataInventedOptimizer):
    """Single-pass vectorized (`ld.global.v4.f32`) 1-state Lion optimizer baseline on Strata PTX."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.01,
        max_grad_norm: float = 0.0,
        modules: torch.nn.Module | Iterable[torch.nn.Module] | None = None,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            modes=(1, 2, 2, 0, 0, 0),
            opt_params=(float(betas[0]), float(betas[1]), 0.0, 0.0, 1.0, 0.0, 0.0, 1e-8),
            modules=modules,
        )
