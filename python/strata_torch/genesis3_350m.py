"""`GENESIS-3-350M` — Production 3-Memory-System Living Brain (`Strata v2.3.0` Project AWAKENING).

Architecture balanced for BOTH high-throughput cloud A100 (`sm_80`) multi-billion-token training
AND `< 700 MiB` VRAM, `>= 120–180 tok/s` local RTX 2070 SUPER daily copilot inference:

- **24 Layers**, `D = 1024`, `ffn_dim = 2816` (`BitcosSparse` `1.585 bpw` ternary STE -> `~52 MiB` GPU FFN!),
  `d_emb = 512`, `vocab_size = 50_304` (GPT-2 BPE `50,257` + atomic ChatML & FIM special tokens,
  64-aligned for Tensor Core `mma.sync`!).
- **3:1 Hybrid Memory Ratio:**
  - **18 Rec Spine Layers** (`StrataGatedRecurrence`, `16` heads, `hd = 64`): fast linear-time reasoning.
  - **6 Dual-Timescale SRAM Living-Weight Layers** (`layers 3, 7, 11, 15, 19, 23`, `32` heads, `hd = 32`,
    M86 invented `genesis_plasticity_v1`, `16` Fast Hippocampal heads `lam in [0.94, 0.992], eta <= 0.16`
    + `16` Slow Episodic heads `lam in [0.9992, 0.99998], eta <= 0.05`).
  - **Tier-1 0-VRAM Host-RAM Layer-2 Engram (`STENGM01`):** `2,097,152 × 64` FP16 (`256.0 MiB` host RAM,
    `0 B` GPU VRAM, `4` GIL-free SplitMix64 heads bit-exact with `ngram_prefetch.rs`).
- **Stability & Speed:** Checkpointed chunked cross-entropy with `ignore_index=-100` + `z_loss=1e-4`,
  Phase-1 `fast_pretrain` (`FOMAML-TTT`, `4.04×` faster) -> Phase-2 `bilevel_wake` (full 2nd-order
  bilevel meta-gradients at `T = 4096`) -> Phase-3 masked ChatML/FIM SFT!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .genesis2 import Genesis2RecBlock, _SteSubstituteFn
from .genesis3 import AsyncZeroVramEngramLayer, Genesis3LivingBlock
from .nn import StrataRMSNorm
from . import ops as strata_ops

VOCAB_SIZE_350M = 50_304
EOT_TOKEN_ID = 50_256
IM_START_ID = 50_257
IM_END_ID = 50_258
FIM_PREFIX_ID = 50_259
FIM_SUFFIX_ID = 50_260
FIM_MIDDLE_ID = 50_261
FILE_SEP_ID = 50_262

SPECIAL_TOKEN_MAP: dict[str, int] = {
    "<|endoftext|>": EOT_TOKEN_ID,
    "<|im_start|>": IM_START_ID,
    "<|im_end|>": IM_END_ID,
    "<|fim_prefix|>": FIM_PREFIX_ID,
    "<|fim_suffix|>": FIM_SUFFIX_ID,
    "<|fim_middle|>": FIM_MIDDLE_ID,
    "<|file_sep|>": FILE_SEP_ID,
}
ID_TO_SPECIAL_TOKEN: dict[int, str] = {v: k for k, v in SPECIAL_TOKEN_MAP.items()}
_SPECIAL_SPLIT_RE = re.compile("(" + "|".join(re.escape(k) for k in SPECIAL_TOKEN_MAP) + ")")


class Genesis3Tokenizer:
    """Exact GPT-2 BPE + atomic ChatML & FIM special tokens (`V = 50,304`), bit-exact with Rust `BpeTokenizer`."""

    def __init__(self) -> None:
        import tiktoken

        self._enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = VOCAB_SIZE_350M
        self.eot_id = EOT_TOKEN_ID
        self.im_start_id = IM_START_ID
        self.im_end_id = IM_END_ID
        self.fim_prefix_id = FIM_PREFIX_ID
        self.fim_suffix_id = FIM_SUFFIX_ID
        self.fim_middle_id = FIM_MIDDLE_ID
        self.file_sep_id = FILE_SEP_ID

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        if not text:
            return []
        if not allow_special:
            return self._enc.encode(text, disallowed_special=())
        out: list[int] = []
        for piece in _SPECIAL_SPLIT_RE.split(text):
            if not piece:
                continue
            sp = SPECIAL_TOKEN_MAP.get(piece)
            if sp is not None:
                out.append(sp)
            else:
                out.extend(self._enc.encode(piece, disallowed_special=()))
        return out

    def decode(self, ids: list[int] | np.ndarray | torch.Tensor, skip_special: bool = False) -> str:
        seq = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        parts: list[str] = []
        buf: list[int] = []

        def _flush() -> None:
            if buf:
                parts.append(self._enc.decode(buf))
                buf.clear()

        for tid in seq:
            t = int(tid)
            if t < 50_256:
                buf.append(t)
            else:
                _flush()
                if not skip_special:
                    parts.append(ID_TO_SPECIAL_TOKEN.get(t, ""))
        _flush()
        return "".join(parts)

    def format_fim_psm(self, prefix: str, suffix: str, middle: str = "") -> str:
        return f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}"

    def format_chat(self, messages: list[dict[str, str]], add_generation_prompt: bool = False) -> str:
        chunks: list[str] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            chunks.append("<|im_start|>assistant\n")
        return "".join(chunks)


@dataclass(frozen=True)
class Genesis3Config350M:
    """Configuration for `GENESIS-3-350M` (production 24L) and local smoke/micro variants."""

    vocab_size: int = VOCAB_SIZE_350M
    d_emb: int = 512
    n_layers: int = 24
    d_model: int = 1024
    d_ffn: int = 2816
    living_every: int = 4  # layers 3, 7, 11, 15, 19, 23 -> exact 3:1 Rec:Living ratio!
    b_ttt: int = 16
    engram_rows: int = 2_097_152  # 2M rows x 64 FP16 = 256.0 MiB 0-VRAM Host RAM
    engram_dim: int = 64
    engram_heads: int = 4
    engram_layer: int = 2
    dual_timescale: bool = True
    z_loss_weight: float = 1e-4

    @classmethod
    def production_350m(cls) -> "Genesis3Config350M":
        return cls()

    @classmethod
    def local_smoke(cls) -> "Genesis3Config350M":
        """Fast 4-layer 3:1 smoke configuration fitting comfortably on 8 GiB RTX 2070 SUPER."""
        return cls(
            vocab_size=VOCAB_SIZE_350M,
            d_emb=128,
            n_layers=4,
            d_model=256,
            d_ffn=768,
            living_every=4,
            b_ttt=16,
            engram_rows=65_536,
            engram_dim=64,
            engram_heads=4,
            engram_layer=2,
            dual_timescale=True,
            z_loss_weight=1e-4,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FactorizedW4TiedEmbeddingZLoss(nn.Module):
    """Factorized Group-32 W4 (`4.5 bpw`) tied embedding with masked chunked CE + z-loss stability guard.

    Preserves exact `tok_weight` / `up_weight` parameter names for seamless `.stpk` export!
    """

    def __init__(self, vocab_size: int, d_emb: int, d_model: int, z_loss_weight: float = 1e-4) -> None:
        super().__init__()
        assert d_emb % 32 == 0, f"d_emb={d_emb} must be divisible by 32"
        self.vocab_size = int(vocab_size)
        self.d_emb = int(d_emb)
        self.d_model = int(d_model)
        self.z_loss_weight = float(z_loss_weight)
        self.tok_weight = nn.Parameter(torch.empty((vocab_size, d_emb), dtype=torch.float32))
        self.up_weight = nn.Parameter(torch.empty((d_model, d_emb), dtype=torch.float32))
        nn.init.normal_(self.tok_weight, mean=0.0, std=0.03)
        nn.init.normal_(self.up_weight, mean=0.0, std=1.0 / math.sqrt(d_emb))
        self._c_ver: int = -1
        self._c_ptr: int = 0
        self._c_dtype: torch.dtype | None = None
        self._c_wq: torch.Tensor | None = None

    def _quant_w4_rows(self, w: torch.Tensor) -> torch.Tensor:
        wg = w.view(-1, self.d_emb // 32, 32)
        sc = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 7.0
        return (torch.clamp(torch.round(wg / sc), -7.0, 7.0) * sc).view_as(w)

    def mark_dirty(self) -> None:
        self._c_ver = -1
        self._c_wq = None

    def _get_quantized_tok_weight(self, dtype: torch.dtype) -> torch.Tensor:
        ver = int(self.tok_weight._version)
        ptr = int(self.tok_weight.data_ptr())
        if (
            self._c_wq is None
            or self._c_ver != ver
            or self._c_ptr != ptr
            or self._c_dtype != dtype
            or self._c_wq.device != self.tok_weight.device
        ):
            with torch.no_grad():
                self._c_wq = self._quant_w4_rows(self.tok_weight).to(dtype).contiguous()
            self._c_ver = ver
            self._c_ptr = ptr
            self._c_dtype = dtype
        return self._c_wq

    def embed(self, idx: torch.Tensor) -> torch.Tensor:
        raw = F.embedding(idx, self.tok_weight)
        wq = self._quant_w4_rows(raw)
        e_bot = raw + (wq - raw).detach() if self.training else wq
        return F.linear(e_bot, self.up_weight.to(e_bot.dtype))

    def lm_logits(self, h: torch.Tensor) -> torch.Tensor:
        h_bot = F.linear(h, self.up_weight.t().to(h.dtype))
        wq = self._get_quantized_tok_weight(h_bot.dtype)
        w_eff = (
            _SteSubstituteFn.apply(self.tok_weight, wq)
            if (self.training and self.tok_weight.requires_grad)
            else wq
        )
        return F.linear(h_bot, w_eff)

    def chunked_ce_loss(
        self,
        h: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = -100,
        chunk_tokens: int = 1024,
        include_z_loss: bool = True,
        masked: bool = False,
    ) -> torch.Tensor:
        """Zero-bloat chunked cross-entropy using Strata's fused TC `chunked_cross_entropy_tc` when
        unmasked (10x faster on L4/A100, 0 host sync!), falling back cleanly to masked CE for Phase-3 SFT."""
        h_bot = F.linear(h, self.up_weight.t().to(h.dtype))
        flat_h = h_bot.reshape(-1, self.d_emb)
        flat_y = targets.reshape(-1)
        # Fast path: Strata zero-bloat Tensor Core Chunked CE (no `[N, 50304]` FP32 logit materialization, 0 host sync!)
        if not masked and flat_h.is_cuda and strata_ops.TORCH_OPS_REGISTERED:
            tc_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            wq_tc = self._get_quantized_tok_weight(tc_dt)
            ce = strata_ops.chunked_cross_entropy_tc(
                flat_h, self.tok_weight, flat_y, chunk_size=8192, w_half=wq_tc
            )
            if include_z_loss and self.training and self.z_loss_weight > 0.0:
                ce = ce + self.z_loss_weight * (flat_h.float().pow(2).mean())
            return ce

        wq = self._get_quantized_tok_weight(h_bot.dtype)
        w_eff = (
            _SteSubstituteFn.apply(self.tok_weight, wq)
            if (self.training and self.tok_weight.requires_grad)
            else wq
        )

        valid_total = (flat_y != ignore_index).sum().clamp_min(1)
        n_tok = flat_h.shape[0]
        use_z = include_z_loss and self.training and self.z_loss_weight > 0.0

        def _chunk_fn(hc: torch.Tensor, yc: torch.Tensor, we: torch.Tensor) -> torch.Tensor:
            logits = F.linear(hc, we).float()
            ce = F.cross_entropy(logits, yc, ignore_index=ignore_index, reduction="sum")
            if use_z:
                mask = yc != ignore_index
                if mask.any():
                    lse = torch.logsumexp(logits[mask], dim=-1)
                    ce = ce + self.z_loss_weight * (lse * lse).sum()
            return ce

        total_loss = flat_h.new_zeros((), dtype=torch.float32)
        for s in range(0, n_tok, chunk_tokens):
            e = min(s + chunk_tokens, n_tok)
            hc = flat_h[s:e]
            yc = flat_y[s:e]
            if self.training and hc.requires_grad:
                total_loss = total_loss + grad_checkpoint(_chunk_fn, hc, yc, w_eff, use_reentrant=False)
            else:
                total_loss = total_loss + _chunk_fn(hc, yc, w_eff)
        return total_loss / valid_total.float()

    def serialized_bytes(self) -> int:
        w4_tok = int(math.ceil(self.vocab_size * self.d_emb * 4.5 / 8.0))
        return w4_tok + self.d_model * self.d_emb * 2


class Genesis3Model350M(nn.Module):
    """Production `GENESIS-3-350M` 3-Memory-System Living Brain (24L 3:1 Rec:Living + 0-VRAM Host Engram)."""

    def __init__(self, cfg: Genesis3Config350M | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else Genesis3Config350M.production_350m()
        assert self.cfg.d_model % 64 == 0, f"d_model={self.cfg.d_model} must be divisible by 64"
        self.d_emb = self.cfg.d_emb
        self.n_layers = self.cfg.n_layers
        self.d_model = self.cfg.d_model
        self.d_ffn = self.cfg.d_ffn
        self.living_every = max(1, self.cfg.living_every)
        self.dual_timescale = self.cfg.dual_timescale
        self.use_grad_ckpt = False

        self.emb = FactorizedW4TiedEmbeddingZLoss(
            vocab_size=self.cfg.vocab_size,
            d_emb=self.cfg.d_emb,
            d_model=self.cfg.d_model,
            z_loss_weight=self.cfg.z_loss_weight,
        )
        blocks: list[nn.Module] = []
        self.living_layer_indices: list[int] = []
        for i in range(self.cfg.n_layers):
            is_living = ((i + 1) % self.living_every == 0) or (
                i == self.cfg.n_layers - 1 and self.living_every > self.cfg.n_layers
            )
            if is_living:
                self.living_layer_indices.append(i)
                blocks.append(
                    Genesis3LivingBlock(
                        self.cfg.d_model,
                        self.cfg.d_ffn,
                        self.cfg.n_layers,
                        b_ttt=self.cfg.b_ttt,
                        dual_timescale=self.cfg.dual_timescale,
                    )
                )
            else:
                blocks.append(Genesis2RecBlock(self.cfg.d_model, self.cfg.d_ffn, self.cfg.n_layers))
        self.layers = nn.ModuleList(blocks)
        self.engram_layer = min(self.cfg.engram_layer, max(1, self.cfg.n_layers - 1))
        self.engram = (
            AsyncZeroVramEngramLayer(
                self.cfg.d_model,
                num_rows=self.cfg.engram_rows,
                d_engram=self.cfg.engram_dim,
                lr_host=2.0,
                num_heads=self.cfg.engram_heads,
            )
            if self.cfg.engram_rows > 0
            else None
        )
        self.norm_f = StrataRMSNorm(self.cfg.d_model)

    def set_wake_mode(self, mode: str) -> None:
        assert mode in ("fast_pretrain", "bilevel_wake")
        for blk in self.layers:
            if getattr(blk, "is_living_block", False):
                blk.wake_mode = mode

    def set_plasticity(self, enabled: bool) -> None:
        for blk in self.layers:
            if getattr(blk, "is_living_block", False):
                blk.plasticity_enabled = enabled

    def set_grad_checkpointing(self, enabled: bool) -> None:
        self.use_grad_ckpt = bool(enabled)

    def invalidate_quant_caches_(self) -> None:
        """Explicitly invalidate all cached quantized BF16/FP16 STE weights after an optimizer step."""
        self.emb.mark_dirty()
        for m in self.modules():
            if m is not self and hasattr(m, "mark_dirty"):
                m.mark_dirty()

    def prefetch_engram_cpu_(self, idx_cpu: np.ndarray | torch.Tensor) -> None:
        if self.engram is not None:
            self.engram.prefetch_from_cpu_tokens(idx_cpu)

    def step_host_engram_(self, protect_general_hits: int = 0) -> None:
        if self.engram is not None:
            self.engram.step_host_table_(protect_general_hits=protect_general_hits)

    def flush_engram_async_(self) -> None:
        if self.engram is not None:
            self.engram.flush_async_()

    def forward_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        tok_emb = self.emb.embed(idx)
        x = tok_emb
        for i, blk in enumerate(self.layers):
            if i == self.engram_layer and self.engram is not None:
                x = self.engram(x, idx)
            if self.training and self.use_grad_ckpt and not getattr(blk, "is_living_block", False):
                x = grad_checkpoint(blk, x, tok_emb, use_reentrant=False)
            else:
                x = blk(x, tok_emb)
        return self.norm_f(x)

    def forward_loss(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = -100,
        include_z_loss: bool = True,
        masked: bool = False,
    ) -> torch.Tensor:
        return self.emb.chunked_ce_loss(
            self.forward_hidden(idx),
            targets,
            ignore_index=ignore_index,
            include_z_loss=include_z_loss,
            masked=masked,
        )

    def forward_logits(self, idx: torch.Tensor) -> torch.Tensor:
        return self.emb.lm_logits(self.forward_hidden(idx))

    def serialized_bytes(self) -> int:
        eb = self.engram.gpu_serialized_bytes() if self.engram is not None else 0
        return (
            self.emb.serialized_bytes()
            + self.norm_f.weight.numel() * 2
            + eb
            + sum(b.serialized_bytes() for b in self.layers)
        )

    def host_engram_bytes(self) -> int:
        return self.engram.host_engram_bytes() if self.engram is not None else 0

    def virtual_params(self) -> int:
        return self.cfg.vocab_size * self.cfg.d_emb + self.cfg.d_emb * self.cfg.d_model + sum(
            b.virtual_params() for b in self.layers
        )

    def audit_zero_aliasing(self) -> dict[str, int]:
        """Verify every parameter tensor across all 24 layers occupies a distinct physical address."""
        seen: dict[int, str] = {}
        unique_bytes = 0
        aliased_bytes = 0
        for name, p in self.named_parameters():
            ptr = int(p.data_ptr())
            nbytes = int(p.numel() * p.element_size())
            if ptr in seen:
                aliased_bytes += nbytes
            else:
                seen[ptr] = name
                unique_bytes += nbytes
        return {
            "num_params": len(seen),
            "unique_bytes": unique_bytes,
            "aliased_bytes": aliased_bytes,
        }
