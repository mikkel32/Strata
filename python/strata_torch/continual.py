"""First-Class GENESIS-3 Continual Learning Module (`strata_torch.continual`).

Provides `StrataZeroForgetConsolidator`, unifying:
1. Direct op-level activation covariance capture inside Strata's fused kernels
   (`mirrored_linear`, `convnext_dwconv7`, `convnext_dwconv7_ln`) so fused ops that bypass
   `nn.Module.register_forward_pre_hook` are protected identically to standard `nn.Linear`.
2. Full vision/backbone support extending Gradient Projection Memory (GPM) null-space
   protection and Fisher EWC anchoring to `nn.Conv2d` (unfolded patch covariance for dense
   and depthwise/grouped convolutions) and `nn.BatchNorm1d`/`nn.BatchNorm2d` (channel-wise
   Fisher + running mean/variance freeze/anchoring).
3. Orthogonal gradient projection (`G_perp = G - (G U) U^T`), Online EWC penalty, and
   protected-subspace projection leakage telemetry (`||U^T dW||_F / ||dW||_F`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ops_vision


@dataclass
class ContinualProtectionStats:
    """Summary of captured covariances, SVD protected subspaces, and BatchNorm anchors."""

    protected_linear_layers: int = 0
    protected_fused_linear_layers: int = 0
    protected_conv2d_layers: int = 0
    protected_dwconv_layers: int = 0
    protected_bn_layers: int = 0
    avg_subspace_rank_ratio: float = 0.0
    captured_samples: int = 0
    per_layer_rank: dict[str, tuple[int, int]] = field(default_factory=dict)


class StrataZeroForgetConsolidator:
    """First-class GENESIS-3 zero-forgetting continual learning engine for Transformers, ViTs,
    ConvNeXt, ResNets, and hybrid Strata models.

    Workflow:
        consolidator = StrataZeroForgetConsolidator(model, energy_threshold=0.95)
        consolidator.collect_covariances(calib_loader, forward_fn=...)
        consolidator.snapshot_anchor()
        # During continual updates on new domain:
        loss = task_loss + consolidator.ewc_loss()
        loss.backward()
        consolidator.project_gradients_()
        optimizer.step()
        leakage = consolidator.measure_subspace_leakage()
    """

    def __init__(
        self,
        model: nn.Module,
        energy_threshold: float = 0.95,
        max_rank_ratio: float = 0.75,
        ewc_lambda: float = 1.0,
        freeze_bn_stats: bool = True,
        bn_stat_anchor_weight: float = 0.1,
        max_conv_patches_per_batch: int = 1024,
    ) -> None:
        self.model = model
        self.energy_threshold = float(energy_threshold)
        self.max_rank_ratio = float(max_rank_ratio)
        self.ewc_lambda = float(ewc_lambda)
        self.freeze_bn_stats = bool(freeze_bn_stats)
        self.bn_stat_anchor_weight = float(bn_stat_anchor_weight)
        self.max_conv_patches_per_batch = int(max_conv_patches_per_batch)

        # Map `id(param)` -> canonical parameter name so op-level hooks inside fused ops
        # (`mirrored_linear`, `convnext_dwconv7`) resolve straight to the owning weight!
        self._param_id_to_name: dict[int, str] = {}
        self._name_to_param: dict[str, nn.Parameter] = {}
        for name, param in model.named_parameters():
            self._param_id_to_name[id(param)] = name
            self._name_to_param[name] = param

        # Captured unnormalized covariance matrices `C_l = X^T X` (FP32 CPU/GPU):
        # - Linear / fused linear: `[D_in, D_in]`
        # - Dense Conv2d: `[C_in*kH*kW, C_in*kH*kW]`
        # - Depthwise Conv2d (groups == C): `[C, kH*kW, kH*kW]`
        self._covs: dict[str, torch.Tensor] = {}
        self._cov_counts: dict[str, int] = {}
        self._layer_kinds: dict[str, str] = {}
        self._subspaces: dict[str, torch.Tensor] = {}
        self._anchor_weights: dict[str, torch.Tensor] = {}
        self._fisher_diag: dict[str, torch.Tensor] = {}
        self._bn_anchors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._bn_modules: dict[str, nn.modules.batchnorm._BatchNorm] = {}
        self._fused_captures: set[str] = set()

        for mod_name, mod in model.named_modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                self._bn_modules[mod_name] = mod

    def _accumulate_2d_cov(self, pname: str, x_2d: torch.Tensor, kind: str) -> None:
        if x_2d.numel() == 0:
            return
        xf = x_2d.detach().float()
        if xf.shape[0] > self.max_conv_patches_per_batch and kind != "linear":
            step = max(1, int(xf.shape[0]) // self.max_conv_patches_per_batch)
            xf = xf[::step][: self.max_conv_patches_per_batch]
        gram = xf.t().matmul(xf)
        n_rows = int(xf.shape[0])
        if pname not in self._covs:
            self._covs[pname] = gram
            self._cov_counts[pname] = n_rows
            self._layer_kinds[pname] = kind
        else:
            self._covs[pname].add_(gram)
            self._cov_counts[pname] += n_rows

    def _accumulate_dwconv_cov(
        self,
        pname: str,
        x_nchw: torch.Tensor,
        kernel_size: tuple[int, int],
        padding: tuple[int, int],
        stride: tuple[int, int],
        dilation: tuple[int, int],
    ) -> None:
        """Per-channel unfolded patch covariance `[C, kH*kW, kH*kW]` for depthwise Conv2d."""
        xf = x_nchw.detach().float()
        n, c, _, _ = xf.shape
        kh, kw = kernel_size
        k2 = kh * kw
        # Unfold all channels: `[N, C*k2, L]` -> `[C, N*L, k2]`
        unf = F.unfold(xf, kernel_size=kernel_size, dilation=dilation, padding=padding, stride=stride)
        L = int(unf.shape[-1])
        patches = unf.view(n, c, k2, L).permute(1, 0, 3, 2).reshape(c, n * L, k2)
        if patches.shape[1] > self.max_conv_patches_per_batch:
            step = max(1, int(patches.shape[1]) // self.max_conv_patches_per_batch)
            patches = patches[:, ::step, :][:, : self.max_conv_patches_per_batch, :]
        # `[C, k2, k2]`
        gram = torch.bmm(patches.transpose(1, 2), patches)
        n_rows = int(patches.shape[1])
        if pname not in self._covs:
            self._covs[pname] = gram
            self._cov_counts[pname] = n_rows
            self._layer_kinds[pname] = "dwconv"
        else:
            self._covs[pname].add_(gram)
            self._cov_counts[pname] += n_rows

    @torch.no_grad()
    def collect_covariances(
        self,
        batches: Iterable,
        forward_fn: Callable[[nn.Module, object], object] | None = None,
        max_batches: int = 32,
    ) -> ContinualProtectionStats:
        """Collect activation covariances across BOTH standard PyTorch modules (`nn.Linear`,
        `nn.Conv2d`, `nn.BatchNorm*`) AND Strata fused ops (`mirrored_linear`, `convnext_dwconv7`,
        `convnext_dwconv7_ln`), then compute exact SVD protected subspaces `U_l`.
        """
        was_training = self.model.training
        self.model.eval()
        mod_handles = []

        # 1. Standard PyTorch module pre-hooks (`nn.Linear`, `nn.Conv2d`)
        for mod_name, mod in self.model.named_modules():
            if isinstance(mod, nn.Linear) and mod.weight is not None:
                pname = self._param_id_to_name.get(id(mod.weight), f"{mod_name}.weight")

                def _lin_pre(_m, inp, _pname=pname):
                    if not inp or not isinstance(inp[0], torch.Tensor):
                        return
                    x = inp[0]
                    self._accumulate_2d_cov(_pname, x.reshape(-1, int(x.shape[-1])), "linear")

                mod_handles.append(mod.register_forward_pre_hook(_lin_pre))
            elif isinstance(mod, nn.Conv2d) and mod.weight is not None:
                pname = self._param_id_to_name.get(id(mod.weight), f"{mod_name}.weight")
                k_sz = (int(mod.kernel_size[0]), int(mod.kernel_size[1]))
                pad = (int(mod.padding[0]), int(mod.padding[1]))
                stride = (int(mod.stride[0]), int(mod.stride[1]))
                dil = (int(mod.dilation[0]), int(mod.dilation[1]))
                is_dw = mod.groups == mod.in_channels == mod.out_channels and mod.groups > 1

                def _conv_pre(
                    _m,
                    inp,
                    _pname=pname,
                    _k=k_sz,
                    _p=pad,
                    _s=stride,
                    _d=dil,
                    _dw=is_dw,
                ):
                    if not inp or not isinstance(inp[0], torch.Tensor):
                        return
                    x = inp[0]
                    if _dw:
                        self._accumulate_dwconv_cov(_pname, x, _k, _p, _s, _d)
                    else:
                        unf = F.unfold(x.detach().float(), kernel_size=_k, dilation=_d, padding=_p, stride=_s)
                        # `[N, C_in*kH*kW, L]` -> `[N*L, C_in*kH*kW]`
                        x2d = unf.transpose(1, 2).reshape(-1, int(unf.shape[1]))
                        self._accumulate_2d_cov(_pname, x2d, "conv2d")

                mod_handles.append(mod.register_forward_pre_hook(_conv_pre))

        # 2. Direct Strata fused-op hook (`mirrored_linear`, `convnext_dwconv7`, `convnext_dwconv7_ln`)
        def _fused_hook(weight: torch.Tensor, x_in: torch.Tensor, op_kind: str) -> None:
            pname = self._param_id_to_name.get(id(weight))
            if pname is None:
                return
            self._fused_captures.add(pname)
            if op_kind == "linear":
                self._accumulate_2d_cov(pname, x_in.reshape(-1, int(x_in.shape[-1])), "fused_linear")
            elif op_kind == "dwconv7_nhwc":
                # `x_in` is NHWC `[N, H, W, C]` -> permute to NCHW for exact 7x7 patch covariance
                x_nchw = x_in.detach().permute(0, 3, 1, 2).contiguous()
                self._accumulate_dwconv_cov(pname, x_nchw, (7, 7), (3, 3), (1, 1), (1, 1))

        fused_handle = ops_vision.register_fused_activation_hook(_fused_hook)

        n_batches = 0
        try:
            for batch in batches:
                if n_batches >= max_batches:
                    break
                if forward_fn is not None:
                    forward_fn(self.model, batch)
                elif isinstance(batch, (tuple, list)):
                    self.model(*batch)
                elif isinstance(batch, dict):
                    self.model(**batch)
                else:
                    self.model(batch)
                n_batches += 1
        finally:
            for h in mod_handles:
                h.remove()
            fused_handle.remove()
            if was_training:
                self.model.train()

        # 3. Compute exact SVD / eigh principal subspaces U_l for every captured layer!
        return self._build_subspaces_from_covariances(n_batches)

    @torch.no_grad()
    def _build_subspaces_from_covariances(self, captured_samples: int) -> ContinualProtectionStats:
        stats = ContinualProtectionStats(captured_samples=captured_samples)
        rank_ratios: list[float] = []

        for pname, gram in self._covs.items():
            cnt = max(1, self._cov_counts.get(pname, 1))
            cov = gram / float(cnt)
            kind = self._layer_kinds.get(pname, "linear")

            if kind == "dwconv":
                # `cov`: `[C, k2, k2]` -> eigendecompose each channel symmetrically
                evals, evecs = torch.linalg.eigh(cov.float())
                evals = torch.clamp(evals.flip(-1), min=0.0)
                evecs = evecs.flip(-1)  # `[C, k2, k2]` descending
                c_dim, k2 = int(evals.shape[0]), int(evals.shape[1])
                cum = torch.cumsum(evals, dim=-1)
                tot = torch.clamp(cum[:, -1:], min=1e-12)
                frac = cum / tot
                max_k = max(1, int(k2 * self.max_rank_ratio))
                ranks = (frac < self.energy_threshold).sum(dim=-1) + 1
                k_common = int(torch.clamp(ranks.max(), min=1, max=max_k).item())
                # Keep uniform rank `k_common` across channels for vectorized batched projection!
                self._subspaces[pname] = evecs[:, :, :k_common].contiguous()
                stats.protected_dwconv_layers += 1
                stats.per_layer_rank[pname] = (k_common, k2)
                rank_ratios.append(k_common / float(k2))
            else:
                # 2D symmetric PSD covariance `[D, D]`
                d = int(cov.shape[0])
                evals, evecs = torch.linalg.eigh(cov.float())
                evals = torch.clamp(evals.flip(0), min=0.0)
                evecs = evecs.flip(1)  # columns descending
                total_e = float(evals.sum().item())
                if total_e <= 1e-12:
                    continue
                cum = torch.cumsum(evals, dim=0) / total_e
                r = int((cum < self.energy_threshold).sum().item()) + 1
                max_r = max(1, int(d * self.max_rank_ratio))
                r = min(max(1, r), max_r, d)
                self._subspaces[pname] = evecs[:, :r].contiguous()
                stats.per_layer_rank[pname] = (r, d)
                rank_ratios.append(r / float(d))
                if kind == "fused_linear":
                    stats.protected_fused_linear_layers += 1
                elif kind == "conv2d":
                    stats.protected_conv2d_layers += 1
                else:
                    stats.protected_linear_layers += 1

        # Snapshot BatchNorm running stats!
        for bn_name, bn in self._bn_modules.items():
            if bn.running_mean is not None and bn.running_var is not None:
                self._bn_anchors[bn_name] = (
                    bn.running_mean.detach().clone().float(),
                    bn.running_var.detach().clone().float(),
                )
                stats.protected_bn_layers += 1

        stats.avg_subspace_rank_ratio = (
            sum(rank_ratios) / len(rank_ratios) if rank_ratios else 0.0
        )
        return stats

    def collect_fisher_diagonal(
        self,
        batches: Iterable,
        loss_fn: Callable[[nn.Module, object], torch.Tensor],
        max_batches: int = 16,
    ) -> int:
        """Estimate diagonal Fisher information for all trainable params (including BatchNorm
        `weight`/`bias`, Conv2d, and fused Linear parameters) for Online EWC."""
        was_training = self.model.training
        self.model.eval()
        accum: dict[str, torch.Tensor] = {}
        n_steps = 0
        try:
            for batch in batches:
                if n_steps >= max_batches:
                    break
                self.model.zero_grad(set_to_none=True)
                loss = loss_fn(self.model, batch)
                loss.backward()
                with torch.no_grad():
                    for name, p in self.model.named_parameters():
                        if p.grad is None:
                            continue
                        g2 = p.grad.detach().float().pow(2)
                        if name not in accum:
                            accum[name] = g2
                        else:
                            accum[name].add_(g2)
                n_steps += 1
        finally:
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()

        if n_steps > 0:
            for name, g2 in accum.items():
                f_cur = g2 / float(n_steps)
                if name in self._fisher_diag:
                    self._fisher_diag[name] = 0.5 * self._fisher_diag[name] + 0.5 * f_cur
                else:
                    self._fisher_diag[name] = f_cur
        return len(self._fisher_diag)

    @torch.no_grad()
    def snapshot_anchor(self) -> None:
        """Snapshot current model weights and BatchNorm running stats as the continual anchor."""
        for name, p in self.model.named_parameters():
            self._anchor_weights[name] = p.detach().clone().float()
        for bn_name, bn in self._bn_modules.items():
            if bn.running_mean is not None and bn.running_var is not None:
                self._bn_anchors[bn_name] = (
                    bn.running_mean.detach().clone().float(),
                    bn.running_var.detach().clone().float(),
                )

    def apply_bn_protection(self) -> None:
        """Freeze BatchNorm running statistics (`eval()` mode on BN modules) while keeping
        convolutional/linear layers trainable, eliminating covariate-shift drift."""
        if not self.freeze_bn_stats:
            return
        for bn in self._bn_modules.values():
            bn.eval()

    @torch.no_grad()
    def restore_bn_running_stats(self, ema: float = 0.0) -> None:
        """Pin (ema=0.0) or softly anchor BatchNorm running mean/var toward base snapshot."""
        for bn_name, (mean_ref, var_ref) in self._bn_anchors.items():
            bn = self._bn_modules.get(bn_name)
            if bn is None or bn.running_mean is None or bn.running_var is None:
                continue
            bn.running_mean.mul_(ema).add_(mean_ref.to(bn.running_mean.device, bn.running_mean.dtype), alpha=1.0 - ema)
            bn.running_var.mul_(ema).add_(var_ref.to(bn.running_var.device, bn.running_var.dtype), alpha=1.0 - ema)

    def ewc_loss(self) -> torch.Tensor:
        """Compute Online Fisher EWC + BatchNorm affine/running-stat quadratic anchor penalty."""
        first_p = next(self.model.parameters(), None)
        dev = first_p.device if first_p is not None else torch.device("cpu")
        reg = torch.zeros((), dtype=torch.float32, device=dev)
        if self.ewc_lambda <= 0.0:
            return reg
        for name, p in self.model.named_parameters():
            if not p.requires_grad or name not in self._anchor_weights:
                continue
            anchor = self._anchor_weights[name].to(device=p.device, dtype=torch.float32)
            diff = p.float() - anchor
            if name in self._fisher_diag:
                f_diag = self._fisher_diag[name].to(device=p.device, dtype=torch.float32)
                reg = reg + 0.5 * (f_diag * diff.pow(2)).sum()
            elif any(name.startswith(bn_name + ".") for bn_name in self._bn_modules):
                reg = reg + 0.5 * self.bn_stat_anchor_weight * diff.pow(2).sum()
        return reg * self.ewc_lambda

    @torch.no_grad()
    def project_gradients_(self) -> dict[str, float]:
        """Project every protected layer's gradient into the orthogonal complement of `U_l`:
        `G_perp = G - (G @ U_l) @ U_l^T`.

        Supports `nn.Linear`, Strata fused `mirrored_linear`, dense `nn.Conv2d` (`[C_out, C_in*kH*kW]`),
        and depthwise `nn.Conv2d` (`[C, 1, kH, kW]` or `[C, 49]`). Returns projection telemetry.
        """
        total_orig_sq = 0.0
        total_proj_sq = 0.0
        layers_projected = 0

        for pname, u_basis in self._subspaces.items():
            p = self._name_to_param.get(pname)
            if p is None or p.grad is None:
                continue
            kind = self._layer_kinds.get(pname, "linear")
            g = p.grad.float()
            orig_sq = float(g.pow(2).sum().item())
            total_orig_sq += orig_sq
            u = u_basis.to(device=g.device, dtype=torch.float32)

            if kind == "dwconv":
                # `g`: `[C, 1, kH, kW]` or `[C, k2]`; `u`: `[C, k2, r]`
                c_dim, k2, _ = u.shape
                g2 = g.reshape(c_dim, 1, k2)
                # `proj = (g2 @ u) @ u^T`: `[C, 1, k2]`
                proj = torch.bmm(torch.bmm(g2, u), u.transpose(1, 2))
                g_perp = (g2 - proj).reshape_as(g)
            else:
                # Linear `[D_out, D_in]` or Conv2d `[C_out, C_in, kH, kW]` -> `[C_out, D_in]`
                d_in = int(u.shape[0])
                if g.numel() % d_in != 0:
                    continue
                g2 = g.reshape(-1, d_in)
                proj = (g2.matmul(u)).matmul(u.t())
                g_perp = (g2 - proj).reshape_as(g)

            total_proj_sq += float(g_perp.pow(2).sum().item())
            p.grad.copy_(g_perp.to(p.grad.dtype))
            layers_projected += 1

        removed_frac = 1.0 - (total_proj_sq / max(total_orig_sq, 1e-30))
        return {
            "layers_projected": float(layers_projected),
            "grad_energy_removed_frac": max(0.0, min(1.0, removed_frac)),
        }

    @torch.no_grad()
    def measure_subspace_leakage(self) -> dict[str, object]:
        """Measure protected-subspace projection leakage `||dW @ U_l||_F / ||dW||_F` across all
        protected layers relative to the base anchor snapshot (used by `strata_torch.audit`)."""
        per_layer: dict[str, float] = {}
        leak_sq_sum = 0.0
        delta_sq_sum = 0.0
        for pname, u_basis in self._subspaces.items():
            p = self._name_to_param.get(pname)
            anchor = self._anchor_weights.get(pname)
            if p is None or anchor is None:
                continue
            dw = p.detach().float() - anchor.to(device=p.device, dtype=torch.float32)
            dw_sq = float(dw.pow(2).sum().item())
            if dw_sq <= 1e-24:
                per_layer[pname] = 0.0
                continue
            u = u_basis.to(device=dw.device, dtype=torch.float32)
            kind = self._layer_kinds.get(pname, "linear")
            if kind == "dwconv":
                c_dim, k2, _ = u.shape
                coeff = torch.bmm(dw.reshape(c_dim, 1, k2), u)
            else:
                d_in = int(u.shape[0])
                if dw.numel() % d_in != 0:
                    continue
                coeff = dw.reshape(-1, d_in).matmul(u)
            lk_sq = float(coeff.pow(2).sum().item())
            per_layer[pname] = (lk_sq / dw_sq) ** 0.5
            leak_sq_sum += lk_sq
            delta_sq_sum += dw_sq

        global_leak = (leak_sq_sum / delta_sq_sum) ** 0.5 if delta_sq_sum > 1e-24 else 0.0
        return {
            "global_leakage_ratio": global_leak,
            "max_layer_leakage_ratio": max(per_layer.values(), default=0.0),
            "protected_layers": len(per_layer),
            "fused_layers_captured": sorted(self._fused_captures),
            "per_layer_leakage": per_layer,
        }


__all__ = [
    "ContinualProtectionStats",
    "StrataZeroForgetConsolidator",
]
