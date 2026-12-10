"""Native Checkpoint Telemetry (`strata_torch.audit`).

Generates a compact per-checkpoint JSON + Markdown audit report covering:
(a) MoE router load-balance (`CV`, min/max load ratio, dead-expert count) and Shannon entropy drift.
(b) GENESIS-3 protected-subspace projection leakage (`||U^T ΔW||_F / ||ΔW||_F`).
(c) Post-fold quantization survival (`||q(W + ΔW) - q(W)||_F / ||ΔW||_F`) and `SNR_dB` grouped by
    tensor role (`attn`, `moe`, `head`, `conv`, `other`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping

import torch
import torch.nn as nn

from .continual import StrataZeroForgetConsolidator
from .quant import fold_quantized


def classify_tensor_group(name: str) -> str:
    """Group parameter names into canonical checkpoint telemetry buckets (`attn`, `moe`, `head`, `conv`, `other`)."""
    n = name.lower()
    if any(k in n for k in ("lm_head", "embed", "wte", "classifier", "head")):
        return "head"
    if any(k in n for k in ("expert", "moe", "router", "gate_proj", "up_proj", "down_proj", "w1", "w2", "w3")):
        return "moe"
    if any(k in n for k in ("attn", "q_proj", "k_proj", "v_proj", "o_proj", "qkv", "out_proj", "deltanet")):
        return "attn"
    if any(k in n for k in ("conv", "dwconv", "patch", "stem")):
        return "conv"
    return "other"


@torch.no_grad()
def compute_moe_router_metrics(
    router_probs: Mapping[str, torch.Tensor],
    ref_router_probs: Mapping[str, torch.Tensor] | None = None,
    dead_threshold: float = 1e-4,
) -> dict[str, Any]:
    """Compute MoE router load-balance (`CV`, dead experts, min/max load) & Shannon entropy drift."""
    per_layer: dict[str, dict[str, float | int]] = {}
    cvs: list[float] = []
    ent_drifts: list[float] = []
    kls: list[float] = []
    total_dead = 0

    for layer, probs in router_probs.items():
        p = probs.detach().float().reshape(-1, int(probs.shape[-1]))
        n_exp = int(p.shape[-1])
        mean_load = p.mean(dim=0)  # `[E]`
        ideal = 1.0 / float(max(1, n_exp))
        std_load = float(mean_load.std(unbiased=False).item())
        cv = std_load / max(ideal, 1e-12)
        min_ratio = float(mean_load.min().item()) / ideal
        max_ratio = float(mean_load.max().item()) / ideal
        dead = int((mean_load < dead_threshold).sum().item())
        total_dead += dead

        # Mean per-token routing entropy normalized by `log(E)`
        p_clamped = torch.clamp(p, min=1e-12)
        entropy = float((-(p_clamped * torch.log(p_clamped)).sum(dim=-1)).mean().item())
        max_ent = math.log(max(2, n_exp))
        norm_ent = entropy / max_ent

        ent_drift = 0.0
        kl_drift = 0.0
        if ref_router_probs is not None and layer in ref_router_probs:
            p_ref = ref_router_probs[layer].detach().float().to(p.device).reshape(-1, n_exp)
            pr_c = torch.clamp(p_ref, min=1e-12)
            ref_ent = float((-(pr_c * torch.log(pr_c)).sum(dim=-1)).mean().item())
            ent_drift = entropy - ref_ent
            # KL between mean routing distributions `KL(mean_cur || mean_ref)`
            m_cur = torch.clamp(mean_load, min=1e-12)
            m_ref = torch.clamp(p_ref.mean(dim=0), min=1e-12)
            kl_drift = float((m_cur * (torch.log(m_cur) - torch.log(m_ref))).sum().item())

        cvs.append(cv)
        ent_drifts.append(ent_drift)
        kls.append(kl_drift)
        per_layer[layer] = {
            "num_experts": n_exp,
            "load_cv": round(cv, 5),
            "min_load_ratio": round(min_ratio, 4),
            "max_load_ratio": round(max_ratio, 4),
            "dead_experts": dead,
            "shannon_entropy": round(entropy, 5),
            "normalized_entropy": round(norm_ent, 5),
            "entropy_drift": round(ent_drift, 5),
            "kl_drift": round(kl_drift, 6),
        }

    return {
        "layers_audited": len(per_layer),
        "mean_load_cv": round(sum(cvs) / len(cvs), 5) if cvs else 0.0,
        "total_dead_experts": total_dead,
        "mean_entropy_drift": round(sum(ent_drifts) / len(ent_drifts), 5) if ent_drifts else 0.0,
        "mean_kl_drift": round(sum(kls) / len(kls), 6) if kls else 0.0,
        "per_layer": per_layer,
    }


@torch.no_grad()
def compute_quant_survival_by_group(
    base_weights: Mapping[str, torch.Tensor],
    updated_weights: Mapping[str, torch.Tensor],
    fmt: Literal["nvfp4", "q3_k", "q2_k"] = "nvfp4",
    error_diffusion: bool = True,
) -> dict[str, Any]:
    """Compute post-fold quantization survival `||q(W+ΔW) - q(W)||_F / ||ΔW||_F` and `SNR_dB`
    per tensor group (`attn`, `moe`, `head`, `conv`, `other`)."""
    groups: dict[str, dict[str, list[float]]] = {}
    per_tensor: dict[str, dict[str, float | str]] = {}

    for name, w0 in base_weights.items():
        if name not in updated_weights:
            continue
        w1 = updated_weights[name]
        if w0.ndim < 2 or w0.numel() < 16:
            continue
        dw = w1.detach().float().to(w0.device) - w0.detach().float()
        if float(dw.norm().item()) <= 1e-12:
            continue
        res = fold_quantized(w0.detach().float(), dw, fmt=fmt, error_diffusion=error_diffusion)
        grp = classify_tensor_group(name)
        g = groups.setdefault(grp, {"survival": [], "snr_db": [], "rtn_snr_db": []})
        g["survival"].append(res.survival_ratio)
        g["snr_db"].append(res.snr_db)
        g["rtn_snr_db"].append(res.rtn_snr_db)
        per_tensor[name] = {
            "group": grp,
            "survival_ratio": round(res.survival_ratio, 5),
            "snr_db": round(res.snr_db, 3),
            "rtn_snr_db": round(res.rtn_snr_db, 3),
        }

    group_summary: dict[str, dict[str, float | int]] = {}
    for grp, vals in sorted(groups.items()):
        n = len(vals["survival"])
        group_summary[grp] = {
            "tensors": n,
            "mean_survival_ratio": round(sum(vals["survival"]) / n, 5),
            "min_survival_ratio": round(min(vals["survival"]), 5),
            "mean_snr_db": round(sum(vals["snr_db"]) / n, 3),
            "mean_rtn_snr_db": round(sum(vals["rtn_snr_db"]) / n, 3),
            "snr_gain_db": round((sum(vals["snr_db"]) - sum(vals["rtn_snr_db"])) / n, 3),
        }

    return {
        "quant_format": fmt,
        "tensors_audited": len(per_tensor),
        "by_group": group_summary,
        "per_tensor": per_tensor,
    }


@dataclass
class CheckpointAuditReport:
    """Compact checkpoint telemetry report (`strata_torch.audit`)."""

    step: int
    checkpoint_tag: str
    moe_router: dict[str, Any] = field(default_factory=dict)
    subspace_leakage: dict[str, Any] = field(default_factory=dict)
    quant_survival: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "checkpoint_tag": self.checkpoint_tag,
            "moe_router": self.moe_router,
            "subspace_leakage": self.subspace_leakage,
            "quant_survival": self.quant_survival,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Strata Checkpoint Audit — `{self.checkpoint_tag}` (step {self.step})",
            "",
            "## (a) MoE Router Load-Balance & Entropy Drift",
            f"- Layers audited: `{self.moe_router.get('layers_audited', 0)}` | "
            f"Mean CV: `{self.moe_router.get('mean_load_cv', 0.0):.4f}` | "
            f"Dead experts: `{self.moe_router.get('total_dead_experts', 0)}` | "
            f"Mean Entropy Drift: `{self.moe_router.get('mean_entropy_drift', 0.0):+.4f}` | "
            f"Mean KL Drift: `{self.moe_router.get('mean_kl_drift', 0.0):.6f}`",
            "",
            "## (b) GENESIS-3 Protected-Subspace Projection Leakage",
            f"- Protected layers: `{self.subspace_leakage.get('protected_layers', 0)}` | "
            f"Global Leakage `||U^T dW|| / ||dW||`: `{self.subspace_leakage.get('global_leakage_ratio', 0.0):.6f}` | "
            f"Max Layer Leakage: `{self.subspace_leakage.get('max_layer_leakage_ratio', 0.0):.6f}`",
            "",
            f"## (c) Post-Fold Quantization Survival & SNR ({self.quant_survival.get('quant_format', 'nvfp4')})",
            "| Group | Tensors | Mean Survival `||q(W+dW)-q(W)||/||dW||` | Fold SNR (dB) | RTN SNR (dB) | Gain (dB) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for grp, st in self.quant_survival.get("by_group", {}).items():
            lines.append(
                f"| `{grp}` | {st['tensors']} | {st['mean_survival_ratio']:.4f} | "
                f"{st['mean_snr_db']:.2f} | {st['mean_rtn_snr_db']:.2f} | {st['snr_gain_db']:+.2f} |"
            )
        return "\n".join(lines) + "\n"

    def save(self, out_dir: str | Path) -> dict[str, str]:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        j_path = p / f"audit_{self.checkpoint_tag}_step{self.step}.json"
        m_path = p / f"audit_{self.checkpoint_tag}_step{self.step}.md"
        j_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        m_path.write_text(self.to_markdown(), encoding="utf-8")
        return {"json": str(j_path), "markdown": str(m_path)}


class CheckpointAuditor:
    """Stateful native checkpoint telemetry auditor (`strata.audit`)."""

    def __init__(self, quant_fmt: Literal["nvfp4", "q3_k", "q2_k"] = "nvfp4") -> None:
        self.quant_fmt = quant_fmt
        self._ref_router_probs: dict[str, torch.Tensor] = {}

    def snapshot_reference_router(self, router_probs: Mapping[str, torch.Tensor]) -> None:
        self._ref_router_probs = {k: v.detach().clone().cpu() for k, v in router_probs.items()}

    def audit(
        self,
        step: int,
        checkpoint_tag: str,
        model: nn.Module | None = None,
        base_weights: Mapping[str, torch.Tensor] | None = None,
        updated_weights: Mapping[str, torch.Tensor] | None = None,
        router_probs: Mapping[str, torch.Tensor] | None = None,
        consolidator: StrataZeroForgetConsolidator | None = None,
    ) -> CheckpointAuditReport:
        if updated_weights is None and model is not None:
            updated_weights = {n: p.detach() for n, p in model.named_parameters()}
        if router_probs is None and model is not None:
            router_probs = {}
            for name, mod in model.named_modules():
                rp = getattr(mod, "last_router_probs", None)
                if isinstance(rp, torch.Tensor) and rp.numel() > 1:
                    router_probs[name or "moe"] = rp

        moe_rep = compute_moe_router_metrics(
            router_probs or {},
            ref_router_probs=self._ref_router_probs if self._ref_router_probs else None,
        )
        leak_rep = (
            consolidator.measure_subspace_leakage()
            if consolidator is not None
            else {"protected_layers": 0, "global_leakage_ratio": 0.0, "max_layer_leakage_ratio": 0.0, "per_layer_leakage": {}}
        )
        quant_rep = (
            compute_quant_survival_by_group(base_weights, updated_weights or {}, fmt=self.quant_fmt)
            if base_weights is not None
            else {"quant_format": self.quant_fmt, "tensors_audited": 0, "by_group": {}, "per_tensor": {}}
        )
        return CheckpointAuditReport(
            step=int(step),
            checkpoint_tag=str(checkpoint_tag),
            moe_router=moe_rep,
            subspace_leakage=leak_rep,
            quant_survival=quant_rep,
        )


def audit_checkpoint(
    step: int,
    checkpoint_tag: str,
    model: nn.Module | None = None,
    base_weights: Mapping[str, torch.Tensor] | None = None,
    updated_weights: Mapping[str, torch.Tensor] | None = None,
    router_probs: Mapping[str, torch.Tensor] | None = None,
    ref_router_probs: Mapping[str, torch.Tensor] | None = None,
    consolidator: StrataZeroForgetConsolidator | None = None,
    quant_fmt: Literal["nvfp4", "q3_k", "q2_k"] = "nvfp4",
) -> CheckpointAuditReport:
    """One-call native checkpoint telemetry report (`strata.audit`)."""
    auditor = CheckpointAuditor(quant_fmt=quant_fmt)
    if ref_router_probs is not None:
        auditor.snapshot_reference_router(ref_router_probs)
    return auditor.audit(
        step=step,
        checkpoint_tag=checkpoint_tag,
        model=model,
        base_weights=base_weights,
        updated_weights=updated_weights,
        router_probs=router_probs,
        consolidator=consolidator,
    )


__all__ = [
    "CheckpointAuditReport",
    "CheckpointAuditor",
    "audit_checkpoint",
    "classify_tensor_group",
    "compute_moe_router_metrics",
    "compute_quant_survival_by_group",
]
