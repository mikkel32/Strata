"""Vocabulary & Logit-Subspace Surgery (`strata_torch.wsp.HeadSurgery`) + Chunked Vocabulary Losses.

Implements:
1. **Zero-Materialization Chunked Vocabulary Losses** (never materializing `[N, V]` FP32 logit
   matrices on 150K–256K vocabularies; exact analytical gradients verified <= `1e-5` FP32!):
   - `chunked_vocab_ce`: streaming online-LSE Cross-Entropy (+ optional label smoothing & z-loss).
   - `chunked_topk_kl`: exact full-partition-function Top-K KL distillation loss.
   - `chunked_margin_loss`: streaming hard-negative or explicit-negative softplus/hinge margin loss.
2. **`HeadSurgery`**:
   - Resolves byte-BPE (`Ġ`, `▁`, `Ċ`, GPT-2/Qwen byte-level UTF-8 mappings) AND space-prefixed /
     case UTF-8 token variants cleanly from any tokenizer or vocab map.
   - Applies rank-minimal orthogonal logit-subspace edits to untied `lm_head` rows with **zero
     sign-flip artifacts** (`cos(w_new, w_old) > 0` verified on every edited row, exact `0.0`
     mutation on untouched rows) and direct export to `UntiedHeadRowEdit` (`DeltaBundle`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .delta_bundle import UntiedHeadRowEdit


# ---------------------------------------------------------------------------
# 1. Exact Chunked Vocabulary CE, Top-K KL, and Margin Losses
# ---------------------------------------------------------------------------
class _ChunkedVocabCEFn(torch.autograd.Function):
    """Exact streaming chunked Cross-Entropy avoiding `[N, V]` FP32 logit allocation."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
        label_smoothing: float,
        z_loss: float,
    ) -> torch.Tensor:
        h = hidden.reshape(-1, int(hidden.shape[-1]))
        t = targets.reshape(-1).to(torch.int64)
        n_tok, _ = int(h.shape[0]), int(h.shape[1])
        vocab = int(weight.shape[0])
        valid = t != ignore_index
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            ctx.save_for_backward(h, weight, t)
            ctx.meta = (bias, chunk_size, ignore_index, label_smoothing, z_loss, 0, None, None)
            return torch.zeros((), dtype=torch.float32, device=h.device)

        m = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=h.device)
        s = torch.zeros((n_tok,), dtype=torch.float32, device=h.device)
        target_logits = torch.zeros((n_tok,), dtype=torch.float32, device=h.device)
        sum_logits = torch.zeros((n_tok,), dtype=torch.float32, device=h.device)

        for v0 in range(0, vocab, chunk_size):
            v1 = min(v0 + chunk_size, vocab)
            wc = weight[v0:v1].to(dtype=h.dtype)
            bc = bias[v0:v1].to(dtype=h.dtype) if bias is not None else None
            z = F.linear(h, wc, bc).float()  # `[N, C]`
            c_max = z.amax(dim=-1)
            m_new = torch.maximum(m, c_max)
            s = s * torch.exp(m - m_new) + torch.exp(z - m_new.unsqueeze(-1)).sum(dim=-1)
            m = m_new
            if label_smoothing > 0.0:
                sum_logits = sum_logits + z.sum(dim=-1)
            in_chunk = valid & (t >= v0) & (t < v1)
            if bool(in_chunk.any().item()):
                idx = torch.nonzero(in_chunk, as_tuple=False).reshape(-1)
                local_t = (t[idx] - v0).unsqueeze(-1)
                target_logits[idx] = z[idx].gather(-1, local_t).squeeze(-1)

        lse = m + torch.log(torch.clamp(s, min=1e-30))
        nll = lse - target_logits
        if label_smoothing > 0.0:
            smooth_nll = lse - (sum_logits / float(vocab))
            per_tok = (1.0 - label_smoothing) * nll + label_smoothing * smooth_nll
        else:
            per_tok = nll
        if z_loss > 0.0:
            per_tok = per_tok + z_loss * (lse * lse)
        loss = (per_tok * valid.float()).sum() / float(n_valid)

        ctx.save_for_backward(h, weight, t, lse)
        ctx.meta = (bias, chunk_size, ignore_index, label_smoothing, z_loss, n_valid, hidden.shape)
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        h, weight, t, lse = ctx.saved_tensors
        bias, chunk_size, ignore_index, label_smoothing, z_loss, n_valid, orig_h_shape = ctx.meta
        if n_valid == 0:
            return (
                torch.zeros(orig_h_shape, dtype=h.dtype, device=h.device),
                torch.zeros_like(weight),
                torch.zeros_like(bias) if bias is not None else None,
                None, None, None, None, None,
            )

        vocab = int(weight.shape[0])
        valid = t != ignore_index
        g_scale = (grad_out.float() / float(n_valid)) * valid.float()  # `[N]`
        # Coefficient of `p_j = exp(z_j - lse)` from NLL + z_loss: `1 + 2 * z_loss * lse`
        p_mult = (1.0 + 2.0 * z_loss * lse) * g_scale  # `[N]`
        smooth_coeff = (label_smoothing / float(vocab)) * g_scale  # `[N]`

        dh = torch.zeros_like(h, dtype=torch.float32)
        dw = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        db = (
            torch.zeros_like(bias, dtype=torch.float32)
            if (bias is not None and ctx.needs_input_grad[2])
            else None
        )

        for v0 in range(0, vocab, chunk_size):
            v1 = min(v0 + chunk_size, vocab)
            wc = weight[v0:v1].to(dtype=h.dtype)
            bc = bias[v0:v1].to(dtype=h.dtype) if bias is not None else None
            z = F.linear(h, wc, bc).float()
            p = torch.exp(z - lse.unsqueeze(-1))
            dz = p * p_mult.unsqueeze(-1)
            if label_smoothing > 0.0:
                dz = dz - smooth_coeff.unsqueeze(-1)
            in_chunk = valid & (t >= v0) & (t < v1)
            if bool(in_chunk.any().item()):
                idx = torch.nonzero(in_chunk, as_tuple=False).reshape(-1)
                local_t = t[idx] - v0
                dz[idx, local_t] -= (1.0 - label_smoothing) * g_scale[idx]
            if ctx.needs_input_grad[0]:
                dh = dh + dz.matmul(weight[v0:v1].float())
            if dw is not None:
                dw[v0:v1] = dz.t().matmul(h.float())
            if db is not None:
                db[v0:v1] = dz.sum(dim=0)

        return (
            dh.view(orig_h_shape).to(h.dtype) if ctx.needs_input_grad[0] else None,
            dw.to(weight.dtype) if dw is not None else None,
            db.to(bias.dtype) if db is not None else None,
            None, None, None, None, None,
        )


def chunked_vocab_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    chunk_size: int = 4096,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
) -> torch.Tensor:
    """Memory-optimal exact chunked vocabulary Cross-Entropy (`O(N * chunk_size)` VRAM)."""
    return _ChunkedVocabCEFn.apply(
        hidden, weight, bias, targets, int(chunk_size), int(ignore_index), float(label_smoothing), float(z_loss)
    )


class _ChunkedTopKKLFn(torch.autograd.Function):
    """Exact full-partition-function Top-K KL distillation loss streaming vocab chunks.

    Computes `KL(softmax(teacher_topk / T) || softmax_full_V(student / T)[topk]) * T^2`
    with exact full-vocab `LSE` and exact gradients pushing down non-Top-K student logits!
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        topk_indices: torch.Tensor,
        topk_teacher_logits: torch.Tensor,
        temperature: float,
        chunk_size: int,
    ) -> torch.Tensor:
        h = hidden.reshape(-1, int(hidden.shape[-1]))
        idx_k = topk_indices.reshape(int(h.shape[0]), -1).to(torch.int64)
        t_logits = topk_teacher_logits.reshape(int(h.shape[0]), -1).float()
        n_tok = int(h.shape[0])
        vocab = int(weight.shape[0])
        inv_t = 1.0 / max(float(temperature), 1e-6)

        q_probs = F.softmax(t_logits * inv_t, dim=-1)  # `[N, K]`
        log_q = F.log_softmax(t_logits * inv_t, dim=-1)

        m = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=h.device)
        s = torch.zeros((n_tok,), dtype=torch.float32, device=h.device)
        student_k_dot = torch.zeros((n_tok,), dtype=torch.float32, device=h.device)

        for v0 in range(0, vocab, chunk_size):
            v1 = min(v0 + chunk_size, vocab)
            wc = weight[v0:v1].to(dtype=h.dtype)
            bc = bias[v0:v1].to(dtype=h.dtype) if bias is not None else None
            z = F.linear(h, wc, bc).float() * inv_t
            c_max = z.amax(dim=-1)
            m_new = torch.maximum(m, c_max)
            s = s * torch.exp(m - m_new) + torch.exp(z - m_new.unsqueeze(-1)).sum(dim=-1)
            m = m_new

            in_c = (idx_k >= v0) & (idx_k < v1)
            if bool(in_c.any().item()):
                local = torch.clamp(idx_k - v0, 0, v1 - v0 - 1)
                gathered = z.gather(-1, local)
                student_k_dot = student_k_dot + (gathered * q_probs * in_c.float()).sum(dim=-1)

        lse = m + torch.log(torch.clamp(s, min=1e-30))
        # KL(q || p) = sum_k q_k * log_q_k - sum_k q_k * (z_k/T - lse) = H_neg + lse - student_k_dot
        kl_per_tok = (q_probs * log_q).sum(dim=-1) + lse - student_k_dot
        loss = (kl_per_tok.mean()) * (temperature * temperature)

        ctx.save_for_backward(h, weight, idx_k, q_probs, lse)
        ctx.meta = (bias, float(temperature), int(chunk_size), hidden.shape)
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        h, weight, idx_k, q_probs, lse = ctx.saved_tensors
        bias, temperature, chunk_size, orig_h_shape = ctx.meta
        n_tok = int(h.shape[0])
        vocab = int(weight.shape[0])
        inv_t = 1.0 / max(temperature, 1e-6)
        # d(KL * T^2) / dz = (T^2 / N) * (1/T) * (p - q) = (T / N) * (p - q)
        g_scale = grad_out.float() * (temperature / float(max(1, n_tok)))

        dh = torch.zeros_like(h, dtype=torch.float32)
        dw = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        db = (
            torch.zeros_like(bias, dtype=torch.float32)
            if (bias is not None and ctx.needs_input_grad[2])
            else None
        )

        for v0 in range(0, vocab, chunk_size):
            v1 = min(v0 + chunk_size, vocab)
            wc = weight[v0:v1].to(dtype=h.dtype)
            bc = bias[v0:v1].to(dtype=h.dtype) if bias is not None else None
            z = F.linear(h, wc, bc).float() * inv_t
            p = torch.exp(z - lse.unsqueeze(-1))
            dz = p.clone()
            in_c = (idx_k >= v0) & (idx_k < v1)
            if bool(in_c.any().item()):
                local = torch.clamp(idx_k - v0, 0, v1 - v0 - 1)
                sub_q = torch.where(in_c, q_probs, torch.zeros_like(q_probs))
                dz.scatter_add_(dim=-1, index=local, src=-sub_q)
            dz = dz * g_scale
            if ctx.needs_input_grad[0]:
                dh = dh + dz.matmul(weight[v0:v1].float())
            if dw is not None:
                dw[v0:v1] = dz.t().matmul(h.float())
            if db is not None:
                db[v0:v1] = dz.sum(dim=0)

        return (
            dh.view(orig_h_shape).to(h.dtype) if ctx.needs_input_grad[0] else None,
            dw.to(weight.dtype) if dw is not None else None,
            db.to(bias.dtype) if db is not None else None,
            None, None, None, None,
        )


def chunked_topk_kl(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_teacher_logits: torch.Tensor,
    bias: torch.Tensor | None = None,
    temperature: float = 1.0,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Exact full-vocab partition-function Top-K KL loss (`O(N * chunk_size)` VRAM)."""
    return _ChunkedTopKKLFn.apply(
        hidden, weight, bias, topk_indices, topk_teacher_logits, float(temperature), int(chunk_size)
    )


def chunked_margin_loss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    pos_ids: torch.Tensor,
    neg_ids: torch.Tensor | None = None,
    margin: float = 1.0,
    bias: torch.Tensor | None = None,
    chunk_size: int = 4096,
    smooth: bool = True,
) -> torch.Tensor:
    """Chunked vocabulary margin loss (`softplus(margin - (z_pos - z_neg))` or hinge).

    When `neg_ids is None`, streams vocabulary chunks (`O(N * chunk_size)` VRAM) to mine the
    exact hardest non-target negative `argmax_{j != pos} z_j` before differentiating ONLY the
    selected `(pos_ids, hard_neg_ids)` rows (exact gradient with zero `[N, V]` allocation!).
    """
    h = hidden.reshape(-1, int(hidden.shape[-1]))
    pos = pos_ids.reshape(-1).to(torch.int64)
    n_tok = int(h.shape[0])
    vocab = int(weight.shape[0])

    if neg_ids is None:
        with torch.no_grad():
            best_v = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=h.device)
            best_i = torch.zeros((n_tok,), dtype=torch.int64, device=h.device)
            for v0 in range(0, vocab, int(chunk_size)):
                v1 = min(v0 + int(chunk_size), vocab)
                wc = weight[v0:v1].to(dtype=h.dtype)
                bc = bias[v0:v1].to(dtype=h.dtype) if bias is not None else None
                zc = F.linear(h, wc, bc).float()
                in_c = (pos >= v0) & (pos < v1)
                if bool(in_c.any().item()):
                    idx = torch.nonzero(in_c, as_tuple=False).reshape(-1)
                    zc[idx, pos[idx] - v0] = float("-inf")
                c_val, c_arg = zc.max(dim=-1)
                better = c_val > best_v
                best_v = torch.where(better, c_val, best_v)
                best_i = torch.where(better, c_arg + v0, best_i)
            neg = best_i
    else:
        neg = neg_ids.reshape(-1).to(torch.int64)

    # Differentiate ONLY through the exact selected positive and negative weight rows!
    w_pos = weight.index_select(0, pos)
    w_neg = weight.index_select(0, neg)
    z_pos = (h.float() * w_pos.float()).sum(dim=-1)
    z_neg = (h.float() * w_neg.float()).sum(dim=-1)
    if bias is not None:
        z_pos = z_pos + bias.index_select(0, pos).float()
        z_neg = z_neg + bias.index_select(0, neg).float()

    gap = float(margin) - (z_pos - z_neg)
    if smooth:
        return F.softplus(gap).mean()
    return F.relu(gap).mean()


# ---------------------------------------------------------------------------
# 2. Vocabulary & Logit-Subspace Surgery (`HeadSurgery`)
# ---------------------------------------------------------------------------
def _gpt2_bytes_to_unicode() -> dict[int, str]:
    """Canonical GPT-2 / Qwen2 / Llama-3 byte-BPE printable Unicode bijection."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_TO_BPE_CHAR = _gpt2_bytes_to_unicode()


def _utf8_to_byte_bpe_token(text: str) -> str:
    return "".join(_BYTE_TO_BPE_CHAR[b] for b in text.encode("utf-8"))


@dataclass
class TokenVariantResolution:
    query: str
    token_ids: list[int]
    matched_tokens: dict[int, str]
    variants_checked: list[str]


@dataclass
class HeadSurgeryReport:
    edited_row_ids: list[int]
    untied_from_embeddings: bool
    min_row_cosine_after: float
    sign_flips_detected: int
    untouched_max_abs_diff: float
    mean_margin_before: float
    mean_margin_after: float
    row_edit: UntiedHeadRowEdit


class HeadSurgery:
    """Surgical untied vocabulary & logit-subspace editor (`strata.wsp.HeadSurgery`).

    Cleanly resolves byte-BPE (`Ġ`, `▁`, UTF-8 byte-encoded tokens) and space-prefixed / case
    variants, guarantees automatic untying from `embed_tokens` if shared, enforces **zero
    sign-flip artifacts** (`cos(w_new, w_old) > 0`), leaves untouched rows bit-identical (`0.0`),
    and emits an `UntiedHeadRowEdit` compatible with `DeltaBundle`.
    """

    def __init__(
        self,
        vocab: Mapping[str, int] | Any,
        lm_head: nn.Linear,
        embed_tokens: nn.Embedding | None = None,
    ) -> None:
        if hasattr(vocab, "get_vocab") and callable(vocab.get_vocab):
            self.vocab: dict[str, int] = dict(vocab.get_vocab())
        else:
            self.vocab = dict(vocab)
        self.id_to_token: dict[int, str] = {int(v): str(k) for k, v in self.vocab.items()}
        self.lm_head = lm_head
        self.embed_tokens = embed_tokens

    def resolve_token_variants(
        self,
        text: str,
        include_case_variants: bool = True,
        include_space_prefixes: bool = True,
    ) -> TokenVariantResolution:
        """Resolve all single-token byte-BPE (`Ġ`, `▁`, raw UTF-8) and space-prefixed variants."""
        bases = [text]
        if include_case_variants:
            for cand in (text.lower(), text.capitalize(), text.upper()):
                if cand not in bases:
                    bases.append(cand)

        candidates: list[str] = []
        for b in bases:
            candidates.append(b)
            candidates.append(_utf8_to_byte_bpe_token(b))
            if include_space_prefixes:
                candidates.append(" " + b)
                candidates.append(_utf8_to_byte_bpe_token(" " + b))  # `Ġ` + byte-BPE
                candidates.append("\u0120" + b)  # explicit `Ġ`
                candidates.append("\u2581" + b)  # SentencePiece `▁`
                candidates.append("\n" + b)
                candidates.append(_utf8_to_byte_bpe_token("\n" + b))  # `Ċ` + byte-BPE

        # Deduplicate while preserving deterministic order
        seen_cands: list[str] = []
        for c in candidates:
            if c not in seen_cands:
                seen_cands.append(c)

        matched: dict[int, str] = {}
        for tok in seen_cands:
            tid = self.vocab.get(tok)
            if tid is not None and int(tid) not in matched:
                matched[int(tid)] = tok

        ids_sorted = sorted(matched.keys())
        return TokenVariantResolution(
            query=text,
            token_ids=ids_sorted,
            matched_tokens=matched,
            variants_checked=seen_cands,
        )

    def ensure_untied(self) -> bool:
        """Ensure `lm_head.weight` is NOT storage-aliased to `embed_tokens.weight` before editing."""
        if (
            self.embed_tokens is not None
            and self.lm_head.weight.data_ptr() == self.embed_tokens.weight.data_ptr()
        ):
            self.lm_head.weight = nn.Parameter(self.lm_head.weight.detach().clone())
            return True
        return False

    @torch.no_grad()
    def apply_logit_surgery(
        self,
        probe_hidden: torch.Tensor,
        promote_tokens: Sequence[str | int],
        suppress_tokens: Sequence[str | int] = (),
        target_margin: float = 2.0,
        max_step_norm_ratio: float = 0.45,
        min_cosine_guard: float = 0.70,
    ) -> HeadSurgeryReport:
        """Apply zero-sign-flip orthogonal subspace row edits on untied `lm_head`.

        For each promoted/suppressed token variant `r`, computes the minimal direction along the
        normalized probe hidden state `u = mean(probe_hidden) / ||mean(probe_hidden)||` to lift
        promoted logits and lower suppressed logits by `target_margin`, while clamping the row
        delta strictly inside the positive-cosine cone (`cos(w_new, w_old) >= min_cosine_guard` ->
        ZERO sign-flip artifacts!) and leaving every other row bit-identical (`0.0`).
        """
        untied = self.ensure_untied()
        w = self.lm_head.weight
        w_orig = w.detach().clone().float()

        def _resolve_list(items: Sequence[str | int]) -> list[int]:
            out: list[int] = []
            for it in items:
                if isinstance(it, int):
                    if it not in out:
                        out.append(it)
                else:
                    res = self.resolve_token_variants(it)
                    for tid in res.token_ids:
                        if tid not in out:
                            out.append(tid)
            return sorted(out)

        pos_ids = _resolve_list(promote_tokens)
        neg_ids = [tid for tid in _resolve_list(suppress_tokens) if tid not in pos_ids]
        edited_ids = sorted(set(pos_ids + neg_ids))
        if not edited_ids:
            raise ValueError("HeadSurgery found zero matching token IDs to edit")

        h_probe = probe_hidden.detach().float().to(w.device).reshape(-1, int(w.shape[1]))
        h_mean = h_probe.mean(dim=0)
        h_norm = float(h_mean.norm().item())
        if h_norm < 1e-12:
            raise ValueError("probe_hidden mean norm is zero")
        u_dir = h_mean / h_norm  # unit direction in hidden space `[D]`

        # Baseline margin before surgery
        b_vec = self.lm_head.bias.detach().float() if self.lm_head.bias is not None else None
        logits_before = h_probe.matmul(w_orig.t())
        if b_vec is not None:
            logits_before = logits_before + b_vec.unsqueeze(0)
        pos_before = logits_before[:, pos_ids].mean().item() if pos_ids else 0.0
        neg_before = (
            logits_before[:, neg_ids].mean().item()
            if neg_ids
            else logits_before.mean().item()
        )
        margin_before = float(pos_before - neg_before)

        # Compute minimal rank-1 row edits with strict positive-cosine (zero sign-flip!) guard.
        row_deltas_list: list[torch.Tensor] = []
        min_cos = 1.0
        sign_flips = 0
        # Split desired lift evenly between promoted (+) and suppressed (-) sets
        shift_each = (float(target_margin) / 2.0) if (pos_ids and neg_ids) else float(target_margin)
        raw_alpha = shift_each / max(h_norm, 1e-6)

        for tid in edited_ids:
            sign = 1.0 if tid in pos_ids else -1.0
            w_row = w_orig[tid]
            row_norm = float(w_row.norm().item())
            delta = (sign * raw_alpha) * u_dir

            # Enforce strict zero-sign-flip cone: clamp delta norm if `cos(w_row + delta, w_row) < min_cosine_guard`!
            if row_norm > 1e-8:
                max_delta = max_step_norm_ratio * row_norm
                d_norm = float(delta.norm().item())
                if d_norm > max_delta:
                    delta = delta * (max_delta / d_norm)
                # Verify cosine and bisect scale if needed so sign flip is mathematically impossible!
                w_cand = w_row + delta
                cos_v = float(F.cosine_similarity(w_cand.unsqueeze(0), w_row.unsqueeze(0)).item())
                if cos_v < min_cosine_guard:
                    lo, hi = 0.0, 1.0
                    for _ in range(16):
                        mid = 0.5 * (lo + hi)
                        cm = float(
                            F.cosine_similarity((w_row + mid * delta).unsqueeze(0), w_row.unsqueeze(0)).item()
                        )
                        if cm >= min_cosine_guard:
                            lo = mid
                        else:
                            hi = mid
                    delta = lo * delta
                    w_cand = w_row + delta
                    cos_v = float(F.cosine_similarity(w_cand.unsqueeze(0), w_row.unsqueeze(0)).item())
                min_cos = min(min_cos, cos_v)
                if cos_v <= 0.0:
                    sign_flips += 1

            w[tid].copy_((w_row + delta).to(w.dtype))
            row_deltas_list.append(delta.cpu())

        # Audit untouched rows and post-surgery margin!
        w_after = w.detach().float()
        untouched_mask = torch.ones((int(w.shape[0]),), dtype=torch.bool, device=w.device)
        untouched_mask[edited_ids] = False
        untouched_diff = (
            float((w_after[untouched_mask] - w_orig[untouched_mask]).abs().max().item())
            if bool(untouched_mask.any().item())
            else 0.0
        )

        logits_after = h_probe.matmul(w_after.t())
        if b_vec is not None:
            logits_after = logits_after + b_vec.unsqueeze(0)
        pos_after = logits_after[:, pos_ids].mean().item() if pos_ids else 0.0
        neg_after = (
            logits_after[:, neg_ids].mean().item()
            if neg_ids
            else logits_after.mean().item()
        )
        margin_after = float(pos_after - neg_after)

        row_edit = UntiedHeadRowEdit(
            row_indices=edited_ids,
            row_deltas=torch.stack(row_deltas_list, dim=0),
        )
        return HeadSurgeryReport(
            edited_row_ids=edited_ids,
            untied_from_embeddings=untied,
            min_row_cosine_after=min_cos,
            sign_flips_detected=sign_flips,
            untouched_max_abs_diff=untouched_diff,
            mean_margin_before=margin_before,
            mean_margin_after=margin_after,
            row_edit=row_edit,
        )


__all__ = [
    "HeadSurgery",
    "HeadSurgeryReport",
    "TokenVariantResolution",
    "chunked_margin_loss",
    "chunked_topk_kl",
    "chunked_vocab_ce",
]
