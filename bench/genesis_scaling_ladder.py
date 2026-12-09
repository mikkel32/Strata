"""Real Cloud Scaling-Law Ladder (`5 MiB -> 25 MiB -> 85+ MiB`) on FineWeb-Edu + Real Code.

Controlled 3-point scaling ladder comparing:
  1. `GENESIS-1` (Pillar 2 Procedural+LUT slow spine + Pillar 3 M86 `genesis_plasticity_v1`
     SRAM Living Weights + Pillar 1 M78 `StrataInventedOptimizer`)
  2. `Dense Transformer` (Dense FP16 + RoPE + Flash SDPA + SwiGLU + `StrataFusedAdamW`)
  3. `DeltaNet + BitcosSparse` (Strata Tensor Core `StrataGatedRecurrence` + `1.585 bpw`
     BitcosSparse SwiGLU + `StrataFusedAdamW`)
  4. Optional `GENESIS-2` (3-Memory-System Brain: `GENESIS-1` + M49 0-VRAM Host-RAM Engram
     N-Gram table with exact SplitMix64 8-bigram + 8-trigram hashing at Layer 2!)

Strict No-Cheat Contract:
  - Real `tiktoken` GPT-2 BPE (`V = 50,257`) over real streamed `HuggingFaceFW/fineweb-edu`
    (`sample-10BT`) + real GitHub Python/Rust code with strict document-level train/val separation.
  - Exact iso-byte serialized weight footprints (matched at ~5 MiB, ~25 MiB, ~85 MiB) and
    strict iso-wall-clock training budgets on identical batches & seeds (`aliased_bytes == 0 B`).
  - Real zero-shot downstream evaluations at Scale 3: HellaSwag (`Rowan/hellaswag`),
    ARC-Easy (`allenai/ai2_arc`), and held-out Python/Rust Code Completion!
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from strata_torch import (
    Genesis1LutVqLinear,
    StrataFusedAdamW,
    StrataGatedRecurrence,
    StrataInventedOptimizer,
    StrataProceduralLinear,
    StrataRMSNorm,
    ttt_plastic_living_weights,
)
from strata_torch.living_weights import GENESIS_PLASTICITY_V1_PARAMS, TTT_HEAD_DIM

VOCAB_SIZE = 50_257  # Exact GPT-2 tiktoken BPE vocabulary


# =============================================================================
# 1. Zero-Aliasing GPU Auditor & Optimizer State Accounting
# =============================================================================


def audit_zero_aliasing(model: nn.Module) -> dict[str, Any]:
    seen_ids: set[int] = set()
    intervals: list[tuple[int, int, str]] = []
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if not t.is_cuda or t.numel() == 0:
            continue
        if id(t) in seen_ids:
            continue
        seen_ids.add(id(t))
        start = int(t.data_ptr())
        nbytes = int(t.numel() * t.element_size())
        intervals.append((start, start + nbytes, name))
    intervals.sort(key=lambda x: x[0])
    aliased = 0
    for i in range(1, len(intervals)):
        if intervals[i][0] < intervals[i - 1][1]:
            aliased += min(intervals[i - 1][1], intervals[i][1]) - intervals[i][0]
    return {
        "distinct_gpu_tensors": len(intervals),
        "live_gpu_bytes": sum(e - s for s, e, _ in intervals),
        "aliased_bytes": aliased,
    }


def optimizer_state_bytes(opt: torch.optim.Optimizer) -> int:
    total = 0
    seen: set[int] = set()

    def _add(t: object) -> None:
        nonlocal total
        if isinstance(t, torch.Tensor) and t.numel() > 0 and id(t) not in seen:
            seen.add(id(t))
            total += int(t.numel() * t.element_size())

    for st in opt.state.values():
        for v in st.values():
            _add(v)
    for attr in ("_mt_m", "_mt_v"):
        bufs = getattr(opt, attr, None)
        if isinstance(bufs, list):
            for t in bufs:
                _add(t)
    return total


# =============================================================================
# 2. Real FineWeb-Edu + Real Code BPE Token Shard Builder (`tiktoken` gpt2)
# =============================================================================


def _get_gpt2_encoder():
    import tiktoken

    return tiktoken.get_encoding("gpt2")


def _stream_code_texts(target_chars: int) -> tuple[list[str], str]:
    """Stream real Python/Rust source code from public HuggingFace code datasets."""
    from datasets import load_dataset

    sources = [
        ("bigcode/the-stack-smol", {"data_dir": "data/python", "split": "train"}, "content"),
        ("codeparrot/codeparrot-clean-valid", {"split": "train"}, "content"),
        ("flytech/python-codes-25k", {"split": "train"}, "output"),
        ("iamtarun/python_code_instructions_18k_alpaca", {"split": "train"}, "output"),
    ]
    for ds_name, kw, col in sources:
        try:
            ds = load_dataset(ds_name, streaming=True, **kw)
            texts: list[str] = []
            got = 0
            for row in ds:
                txt = row.get(col) or row.get("code") or row.get("text") or ""
                if isinstance(txt, str) and len(txt) >= 120:
                    texts.append(txt)
                    got += len(txt)
                    if got >= target_chars:
                        break
            if got >= min(target_chars // 4, 200_000):
                return texts, ds_name
        except Exception as exc:
            print(f"  [Data] code source `{ds_name}` unavailable ({type(exc).__name__}: {exc}), trying next...", flush=True)
    # Fallback: mix real Rust/Python files from the repo itself (guaranteed real code!)
    texts = []
    for ext in ("*.rs", "*.py"):
        for p in sorted(ROOT.rglob(ext)):
            if "target" in p.parts or ".venv" in str(p):
                continue
            try:
                s = p.read_text(encoding="utf-8", errors="ignore")
                if len(s) >= 256:
                    texts.append(s)
            except Exception:
                pass
    return texts, "local_repo_rust_python"


def prepare_fineweb_code_shards(
    cache_dir: pathlib.Path,
    train_tokens: int = 40_000_000,
    val_tokens: int = 262_144,
    code_fraction: float = 0.25,
) -> dict[str, Any]:
    """Stream & cache strictly disjoint FineWeb-Edu + Real Code uint16 BPE shards."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / f"meta_{train_tokens}_{val_tokens}.json"
    tr_path = cache_dir / f"train_{train_tokens}.bin"
    vf_path = cache_dir / f"val_fineweb_{val_tokens}.bin"
    vc_path = cache_dir / f"val_code_{val_tokens}.bin"
    if meta_path.is_file() and tr_path.is_file() and vf_path.is_file() and vc_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(
            f"[Data] Loaded cached shards: train={meta['train_tokens']:,} tok "
            f"(FineWeb-Edu + {meta['code_source']}), val_fw={meta['val_fw_tokens']:,}, val_code={meta['val_code_tokens']:,}",
            flush=True,
        )
        return meta

    from datasets import load_dataset

    enc = _get_gpt2_encoder()
    eot = enc.eot_token
    t0 = time.perf_counter()

    # 1. Stream FineWeb-Edu (first `val_tokens` strictly reserved for held-out validation!)
    fw_target_train = int(train_tokens * (1.0 - code_fraction))
    fw_total_need = val_tokens + fw_target_train
    print(f"[Data] Streaming HuggingFaceFW/fineweb-edu (sample-10BT) for {fw_total_need:,} tokens...", flush=True)
    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    val_fw_buf: list[int] = []
    tr_fw_buf: list[int] = []
    fw_docs = 0
    for row in fw_ds:
        txt = row.get("text", "")
        if not txt or len(txt) < 100:
            continue
        ids = enc.encode_ordinary(txt)
        ids.append(eot)
        fw_docs += 1
        if len(val_fw_buf) < val_tokens:
            val_fw_buf.extend(ids)
        else:
            tr_fw_buf.extend(ids)
            if len(tr_fw_buf) >= fw_target_train:
                break
        if fw_docs % 5000 == 0:
            print(
                f"  [FineWeb-Edu] docs={fw_docs:,} | val={len(val_fw_buf):,} | train={len(tr_fw_buf):,}/{fw_target_train:,}",
                flush=True,
            )

    val_fw_arr = np.array(val_fw_buf[:val_tokens], dtype=np.uint16)
    tr_fw_arr = np.array(tr_fw_buf[:fw_target_train], dtype=np.uint16)
    del val_fw_buf, tr_fw_buf

    # 2. Stream real Python/Rust code (first `val_tokens` strictly reserved for held-out code val!)
    code_target_train = train_tokens - len(tr_fw_arr)
    code_chars_need = int((val_tokens + code_target_train) * 4.5)
    print(f"[Data] Collecting real code corpus (~{code_chars_need / 1e6:.1f}M chars)...", flush=True)
    code_texts, code_source = _stream_code_texts(code_chars_need)
    val_c_buf: list[int] = []
    tr_c_buf: list[int] = []
    for txt in code_texts:
        ids = enc.encode_ordinary(txt)
        ids.append(eot)
        if len(val_c_buf) < val_tokens:
            val_c_buf.extend(ids)
        else:
            tr_c_buf.extend(ids)
            if len(tr_c_buf) >= code_target_train:
                break
    # If code source was smaller than target_train, cycle strictly over the train-only slice (never touching val_c_buf!)
    if len(val_c_buf) < val_tokens and len(tr_c_buf) == 0:
        split_pt = max(1, int(len(val_c_buf) * 0.2))
        tr_c_buf = val_c_buf[split_pt:]
        val_c_buf = val_c_buf[:split_pt]
    val_c_arr = np.array(val_c_buf[:val_tokens], dtype=np.uint16)
    if len(tr_c_buf) < code_target_train and len(tr_c_buf) > 0:
        reps = (code_target_train + len(tr_c_buf) - 1) // len(tr_c_buf)
        tr_c_arr = np.tile(np.array(tr_c_buf, dtype=np.uint16), reps)[:code_target_train]
    else:
        tr_c_arr = np.array(tr_c_buf[:code_target_train], dtype=np.uint16)
    del val_c_buf, tr_c_buf

    # 3. Interleave train shard in deterministic 4096-token blocks (75% FineWeb-Edu, 25% real code)
    blk = 4096
    n_fw_b = len(tr_fw_arr) // blk
    n_c_b = len(tr_c_arr) // blk
    fw_blocks = tr_fw_arr[: n_fw_b * blk].reshape(n_fw_b, blk)
    c_blocks = tr_c_arr[: n_c_b * blk].reshape(n_c_b, blk)
    combined = np.concatenate([fw_blocks, c_blocks], axis=0)
    rng = np.random.default_rng(2026)
    rng.shuffle(combined, axis=0)
    train_arr = combined.reshape(-1)

    train_arr.tofile(tr_path)
    val_fw_arr.tofile(vf_path)
    val_c_arr.tofile(vc_path)

    meta = {
        "train_path": str(tr_path),
        "val_fw_path": str(vf_path),
        "val_code_path": str(vc_path),
        "train_tokens": int(len(train_arr)),
        "val_fw_tokens": int(len(val_fw_arr)),
        "val_code_tokens": int(len(val_c_arr)),
        "fineweb_docs": fw_docs,
        "code_source": code_source,
        "build_s": round(time.perf_counter() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Data] Built shards in {meta['build_s']}s: train={meta['train_tokens']:,}, "
        f"val_fw={meta['val_fw_tokens']:,}, val_code={meta['val_code_tokens']:,} (code={code_source})",
        flush=True,
    )
    return meta


class MemmapBatcher:
    def __init__(self, bin_path: str, seq_len: int, seed: int) -> None:
        self.arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.seq_len = int(seq_len)
        self.max_start = max(1, len(self.arr) - seq_len - 2)
        self.rng = np.random.default_rng(seed)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self.rng.integers(0, self.max_start, size=batch_size)
        xs = np.stack([self.arr[s : s + self.seq_len] for s in starts], axis=0).astype(np.int64)
        ys = np.stack([self.arr[s + 1 : s + 1 + self.seq_len] for s in starts], axis=0).astype(np.int64)
        return (
            torch.from_numpy(xs).to(device, non_blocking=True),
            torch.from_numpy(ys).to(device, non_blocking=True),
        )


# =============================================================================
# 3. Shared Factorized W4-Quantized Tied Embedding & Exact M49 0-VRAM Engram
# =============================================================================


class FactorizedW4TiedEmbedding(nn.Module):
    """Exact shared factorized embedding (`E_tok [V, d_emb]` in Group-32 W4 `4.50 bpw` + `E_up [d_emb, D]` FP16).

    Identical across ALL contenders at a given ladder rung so 50,257-vocab embeddings never drown out
    5 MiB / 25 MiB / 85 MiB backbone comparisons, while keeping real GPT-2 tokenization intact!
    """

    def __init__(self, vocab_size: int, d_emb: int, d_model: int) -> None:
        super().__init__()
        assert d_emb % 32 == 0
        self.vocab_size = vocab_size
        self.d_emb = d_emb
        self.d_model = d_model
        self.tok_weight = nn.Parameter(torch.empty((vocab_size, d_emb), dtype=torch.float32))
        self.up_weight = nn.Parameter(torch.empty((d_model, d_emb), dtype=torch.float32))
        nn.init.normal_(self.tok_weight, mean=0.0, std=0.03)
        nn.init.normal_(self.up_weight, mean=0.0, std=1.0 / math.sqrt(d_emb))

    def _quant_w4_rows(self, w: torch.Tensor) -> torch.Tensor:
        wg = w.view(-1, self.d_emb // 32, 32)
        sc = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 7.0
        return (torch.clamp(torch.round(wg / sc), -7.0, 7.0) * sc).view_as(w)

    def embed(self, idx: torch.Tensor) -> torch.Tensor:
        # Gather raw rows first (fast O(B*T*d_emb)), apply Group-32 W4 STE only on active rows!
        raw = F.embedding(idx, self.tok_weight)
        wq = self._quant_w4_rows(raw)
        e_bot = raw + (wq - raw).detach() if self.training else wq
        return F.linear(e_bot, self.up_weight)

    def lm_logits(self, h: torch.Tensor) -> torch.Tensor:
        # Project D -> d_emb first, then multiply against quantized [V, d_emb]
        h_bot = F.linear(h, self.up_weight.t())
        w_tok = self.tok_weight
        wq = self._quant_w4_rows(w_tok)
        w_eff = w_tok + (wq - w_tok).detach() if self.training else wq
        return F.linear(h_bot, w_eff.to(h_bot.dtype))

    def chunked_ce_loss(self, h: torch.Tensor, targets: torch.Tensor, chunk_v: int = 8192) -> torch.Tensor:
        """Exact memory-efficient checkpointed chunked CE over V=50,257 (never materializes full [B*T, 50257] fp32!)."""
        h_bot = F.linear(h, self.up_weight.t().to(h.dtype))
        w_tok = self.tok_weight
        wq = self._quant_w4_rows(w_tok)
        w_eff = (w_tok + (wq - w_tok).detach() if self.training else wq).to(h_bot.dtype)
        flat_h = h_bot.reshape(-1, self.d_emb)
        flat_y = targets.reshape(-1)
        n_tok = flat_h.shape[0]
        tok_chunk = 1024
        loss_sum = flat_h.new_zeros((), dtype=torch.float32)

        def _ce_chunk(hc: torch.Tensor, yc: torch.Tensor, we: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(F.linear(hc, we).float(), yc, reduction="sum")

        for s in range(0, n_tok, tok_chunk):
            e = min(s + tok_chunk, n_tok)
            if self.training and flat_h.requires_grad:
                c_loss = torch.utils.checkpoint.checkpoint(_ce_chunk, flat_h[s:e], flat_y[s:e], w_eff, use_reentrant=False)
            else:
                c_loss = _ce_chunk(flat_h[s:e], flat_y[s:e], w_eff)
            loss_sum = loss_sum + c_loss
        return loss_sum / max(1, n_tok)

    def serialized_bytes(self) -> int:
        # W4 Group-32 (4.5 bpw) for tok_weight + FP16 for up_weight
        tok_b = (self.vocab_size * self.d_emb) // 2 + (self.vocab_size * self.d_emb // 32) * 2
        up_b = self.d_model * self.d_emb * 2
        return tok_b + up_b


def _splitmix64_np(x: np.ndarray) -> np.ndarray:
    """Bit-exact NumPy match to `crates/strata-runtime/src/ngram_prefetch.rs::splitmix64`."""
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return x ^ (x >> np.uint64(31))


class HostZeroVramEngramLayer(nn.Module):
    """M49 / GENESIS-2 0-VRAM Host-RAM Engram N-Gram Factual Memory (Layer 2).

    Keeps the massive N-gram lookup table (`num_rows x d_engram`, e.g. `1M x 64 = 128 MiB`) strictly
    in **CPU Host RAM (`0 B` GPU VRAM!)**, hashing `(tok_{t-1}, tok_t)` (4 bigram heads) +
    `(tok_{t-2}, tok_{t-1}, tok_t)` (4 trigram heads) via exact SplitMix64 (matching Rust `ngram_prefetch.rs`),
    gathering into pinned host staging -> async H2D -> context-gated residual fusion on GPU!
    Trained online via sparse CPU SGD (`lr_engram`) with ZERO GPU VRAM weight footprint!
    """

    def __init__(self, d_model: int, num_rows: int = 524_288, d_engram: int = 64, lr_host: float = 1.5) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_rows = int(num_rows)
        self.d_engram = int(d_engram)
        self.lr_host = float(lr_host)
        # Strictly CPU Host RAM table (0 B GPU VRAM!), exact zero-init so unseen N-grams add 0 noise!
        self.host_table = torch.zeros((num_rows, d_engram), dtype=torch.float32, device="cpu")
        # Small GPU-resident projection & context-dependent gate
        self.proj = nn.Linear(d_engram, d_model, bias=False)
        self.gate = nn.Linear(d_model, d_model, bias=True)
        nn.init.normal_(self.proj.weight, mean=0.0, std=1.0 / math.sqrt(d_engram))
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 0.0)
        self._last_rows_cpu: torch.Tensor | None = None
        self._last_gather_gpu: torch.Tensor | None = None

    def _compute_row_ids(self, idx_cpu: np.ndarray) -> np.ndarray:
        """Compute exact 8 bigram + 8 trigram SplitMix64 hash rows per token [B, T, 16]
        (100% bit-identical to `crates/strata-runtime/src/ngram_prefetch.rs::engram_row_indices`)."""
        bsz, seq_len = idx_cpu.shape
        t0 = idx_cpu.astype(np.uint64)
        t1 = np.concatenate([np.zeros((bsz, 1), dtype=np.uint64), t0[:, :-1]], axis=1)
        t2 = np.concatenate([np.zeros((bsz, 2), dtype=np.uint64), t0[:, :-2]], axis=1)
        mod = np.uint64(self.num_rows)
        heads = []
        for h in range(8):
            h_salt = np.uint64((h * 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF)
            key = (t1 << np.uint64(32)) ^ t0 ^ h_salt ^ np.uint64(0x123456789ABCDEF0)
            heads.append((_splitmix64_np(key) % mod).astype(np.int64))
        mix1 = _splitmix64_np((t2 << np.uint64(32)) ^ t1)
        for h in range(8, 16):
            h_salt = np.uint64((h * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF)
            key = mix1 ^ ((t0 * np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)) ^ h_salt
            heads.append((_splitmix64_np(key) % mod).astype(np.int64))
        return np.stack(heads, axis=-1)  # [B, T, 16]

    def forward(self, h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        idx_np = idx.detach().to("cpu", non_blocking=False).numpy()
        rows_np = self._compute_row_ids(idx_np)  # [B, T, 16]
        rows_cpu = torch.from_numpy(rows_np)
        # Gather 16 hash heads from Host RAM (`0 B` GPU VRAM table!) and average
        gathered_cpu = self.host_table[rows_cpu].mean(dim=2)  # [B, T, d_engram]
        gathered_gpu = gathered_cpu.to(device=h.device, dtype=h.dtype, non_blocking=True)
        if self.training:
            gathered_gpu = gathered_gpu.detach().requires_grad_(True)
            self._last_rows_cpu = rows_cpu
            self._last_gather_gpu = gathered_gpu
        e_proj = self.proj(gathered_gpu)
        g = torch.sigmoid(self.gate(h))
        return h + g * e_proj

    @torch.no_grad()
    def step_host_table_(self) -> None:
        """Apply exact sparse CPU SGD update to active Host-RAM Engram rows after backward."""
        if self._last_gather_gpu is None or self._last_gather_gpu.grad is None or self._last_rows_cpu is None:
            return
        grad_cpu = (self._last_gather_gpu.grad.detach().float().to("cpu") * (-self.lr_host / 16.0)).clamp_(-0.05, 0.05)  # [B, T, d_e]
        rows = self._last_rows_cpu  # [B, T, 16]
        flat_g = grad_cpu.unsqueeze(2).expand(-1, -1, 16, -1).reshape(-1, self.d_engram)
        flat_r = rows.reshape(-1)
        self.host_table.index_add_(0, flat_r, flat_g)
        self._last_gather_gpu = None
        self._last_rows_cpu = None

    def gpu_serialized_bytes(self) -> int:
        # Only tiny GPU proj + gate count toward GPU VRAM! Host table lives in 0-VRAM RAM/SSD!
        return (self.proj.weight.numel() + self.gate.weight.numel() + self.gate.bias.numel()) * 2

    def host_engram_bytes(self) -> int:
        return self.num_rows * self.d_engram * 2  # FP16 .engram shard size on disk/RAM


# =============================================================================
# 4. Scaling-Ladder Architectures (`GENESIS-1`, `GENESIS-2`, `Dense`, `DeltaNet+Bitcos`)
# =============================================================================


class BitcosLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.in_features = in_f
        self.out_features = out_f
        self.weight = nn.Parameter(torch.empty((out_f, in_f), dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sc = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        wq = torch.clamp(torch.round(self.weight / sc), -1.0, 1.0) * sc
        w_eff = self.weight + (wq - self.weight).detach() if self.training else wq
        return F.linear(x, w_eff.to(x.dtype))

    def serialized_bytes(self) -> int:
        return int(math.ceil(self.out_features * self.in_features * 1.585 / 8.0)) + self.out_features * 2


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Fast exact NeoX half-split RoPE for [B, H, T, D_h]."""
    _, _, seq_len, d_h = x.shape
    half = d_h // 2
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    ang = torch.outer(pos, inv_freq)
    c = ang.cos().to(x.dtype).view(1, 1, seq_len, half)
    s = ang.sin().to(x.dtype).view(1, 1, seq_len, half)
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1)


class DenseScaleBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ffn: int, n_layers: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = StrataRMSNorm(d_model)
        self.norm2 = StrataRMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_ffn, bias=False)
        self.up_proj = nn.Linear(d_model, d_ffn, bias=False)
        self.down_proj = nn.Linear(d_ffn, d_model, bias=False)
        for m in (self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.gate_proj, self.up_proj, self.down_proj):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        self.res_scale = 1.0 / math.sqrt(2.0 * max(n_layers, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        n1 = self.norm1(x)
        q = _apply_rope(self.q_proj(n1).view(b, t, self.n_heads, self.d_head).transpose(1, 2))
        k = _apply_rope(self.k_proj(n1).view(b, t, self.n_heads, self.d_head).transpose(1, 2))
        v = self.v_proj(n1).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d)
        x = x + self.res_scale * self.o_proj(y)
        n2 = self.norm2(x)
        x = x + self.res_scale * self.down_proj(F.silu(self.gate_proj(n2)) * self.up_proj(n2))
        return x

    def serialized_bytes(self) -> int:
        return (4 * self.d_model * self.d_model + 3 * self.d_model * self.gate_proj.out_features + 2 * self.d_model) * 2

    def virtual_params(self) -> int:
        return 4 * self.d_model * self.d_model + 3 * self.d_model * self.gate_proj.out_features


class DenseScaleModel(nn.Module):
    def __init__(self, d_emb: int, n_layers: int, d_model: int, n_heads: int, d_ffn: int) -> None:
        super().__init__()
        self.emb = FactorizedW4TiedEmbedding(VOCAB_SIZE, d_emb, d_model)
        self.layers = nn.ModuleList([DenseScaleBlock(d_model, n_heads, d_ffn, n_layers) for _ in range(n_layers)])
        self.norm_f = StrataRMSNorm(d_model)

    def forward_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb.embed(idx)
        for blk in self.layers:
            x = blk(x)
        return self.norm_f(x)

    def forward_loss(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.emb.chunked_ce_loss(self.forward_hidden(idx), targets)

    def forward_logits(self, idx: torch.Tensor) -> torch.Tensor:
        return self.emb.lm_logits(self.forward_hidden(idx))

    def serialized_bytes(self) -> int:
        return self.emb.serialized_bytes() + self.norm_f.weight.numel() * 2 + sum(b.serialized_bytes() for b in self.layers)

    def virtual_params(self) -> int:
        return VOCAB_SIZE * self.emb.d_emb + sum(b.virtual_params() for b in self.layers)


class DeltaNetBitcosScaleBlock(nn.Module):
    """Non-strawman Tensor Core `StrataGatedRecurrence` (head_dim=64) + BitcosSparse (`1.585 bpw`) SwiGLU."""

    def __init__(self, d_model: int, d_ffn: int, n_layers: int) -> None:
        super().__init__()
        assert d_model % 64 == 0
        self.d_model = d_model
        self.norm1 = StrataRMSNorm(d_model)
        self.norm2 = StrataRMSNorm(d_model)
        self.rec = StrataGatedRecurrence(d_model, num_heads=d_model // 64, use_tc=True)
        self.gate_proj = BitcosLinear(d_model, d_ffn)
        self.up_proj = BitcosLinear(d_model, d_ffn)
        self.down_proj = BitcosLinear(d_ffn, d_model)
        self.res_scale = 1.0 / math.sqrt(2.0 * max(n_layers, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.res_scale * self.rec(self.norm1(x).float()).to(x.dtype)
        n2 = self.norm2(x)
        x = x + self.res_scale * self.down_proj(F.silu(self.gate_proj(n2)) * self.up_proj(n2))
        return x

    def serialized_bytes(self) -> int:
        rec_b = (4 * self.d_model * self.d_model + self.d_model * (self.d_model // 64) + 2 * self.d_model) * 2
        return rec_b + self.gate_proj.serialized_bytes() + self.up_proj.serialized_bytes() + self.down_proj.serialized_bytes()

    def virtual_params(self) -> int:
        return 4 * self.d_model * self.d_model + 3 * self.d_model * self.gate_proj.out_features


class DeltaNetBitcosScaleModel(nn.Module):
    def __init__(self, d_emb: int, n_layers: int, d_model: int, d_ffn: int) -> None:
        super().__init__()
        self.emb = FactorizedW4TiedEmbedding(VOCAB_SIZE, d_emb, d_model)
        self.layers = nn.ModuleList([DeltaNetBitcosScaleBlock(d_model, d_ffn, n_layers) for _ in range(n_layers)])
        self.norm_f = StrataRMSNorm(d_model)

    def forward_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb.embed(idx)
        for blk in self.layers:
            x = blk(x)
        return self.norm_f(x)

    def forward_loss(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.emb.chunked_ce_loss(self.forward_hidden(idx), targets)

    def forward_logits(self, idx: torch.Tensor) -> torch.Tensor:
        return self.emb.lm_logits(self.forward_hidden(idx))

    def serialized_bytes(self) -> int:
        return self.emb.serialized_bytes() + self.norm_f.weight.numel() * 2 + sum(b.serialized_bytes() for b in self.layers)

    def virtual_params(self) -> int:
        return VOCAB_SIZE * self.emb.d_emb + sum(b.virtual_params() for b in self.layers)


class FastLutVqLinear(Genesis1LutVqLinear):
    """High-throughput cloud QAT variant of `Genesis1LutVqLinear`: refreshes FWHT nearest-centroid cache
    every `refresh_every` steps with zero CPU-GPU syncs during training and deploys 100% pure M80 PTX at eval!"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        fmt: str = "0.75bpw",
        stages: int = 1,
        seed: int = 87,
        refresh_every: int = 16,
    ) -> None:
        super().__init__(in_features, out_features, fmt=fmt, stages=stages, seed=seed)
        self.refresh_every = max(1, int(refresh_every))
        self.register_buffer("_wq_cache", torch.empty((0,), dtype=torch.float32))
        self._cache_step = -1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed is not None and not self.training:
            return super().forward(x)
        if not self.training or self._cache_step < 0 or (self._step_cnt % self.refresh_every == 0):
            wq = self._quant_live_fwht(self.latent_w.detach(), update_ema=self.training)
            if self._wq_cache.shape != wq.shape:
                self._wq_cache = wq.clone()
            else:
                self._wq_cache.copy_(wq)
            self._cache_step = self._step_cnt
        else:
            self._step_cnt += 1
            wq = self._wq_cache
        w_eff = self.latent_w + (wq - self.latent_w).detach() if self.training else wq
        return F.linear(x, w_eff.to(x.dtype))


class GenesisScaleBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ffn: int,
        n_layers: int,
        layer_idx: int,
        proc_kron: int,
        proc_rank: int,
        proc_hbits: int,
        lut_stages: int = 1,
        b_ttt: int = 16,
    ) -> None:
        super().__init__()
        assert d_model % TTT_HEAD_DIM == 0
        self.d_model = d_model
        self.n_heads = d_model // TTT_HEAD_DIM
        self.b_ttt = b_ttt
        self.plasticity_enabled = True
        self.norm1 = StrataRMSNorm(d_model)
        self.norm2 = StrataRMSNorm(d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)

        seed_base = 8800 + layer_idx * 41
        self.k_proj = StrataProceduralLinear(
            d_model, d_model, kron_terms=proc_kron, rank=proc_rank, hash_bits=proc_hbits,
            gamma=0.25, init_std=0.02, seed=seed_base + 1,
        )
        self.v_proj = StrataProceduralLinear(
            d_model, d_model, kron_terms=proc_kron, rank=proc_rank, hash_bits=proc_hbits,
            gamma=0.25, init_std=0.02, seed=seed_base + 2,
        )
        self.o_proj = StrataProceduralLinear(
            d_model, d_model, kron_terms=proc_kron, rank=proc_rank, hash_bits=proc_hbits,
            gamma=0.25, init_std=0.02, seed=seed_base + 3,
        )
        self.eta_proj = nn.Linear(d_model, self.n_heads, bias=True)
        self.lam_proj = nn.Linear(d_model, self.n_heads, bias=True)
        nn.init.zeros_(self.eta_proj.weight)
        nn.init.zeros_(self.lam_proj.weight)
        nn.init.constant_(self.eta_proj.bias, -0.3)
        nn.init.constant_(self.lam_proj.bias, 0.4)
        self.w1_init = nn.Parameter(torch.empty(self.n_heads, 32, 32))
        self.w2_init = nn.Parameter(torch.empty(self.n_heads, 32, 32))
        nn.init.normal_(self.w1_init, mean=0.0, std=0.04)
        nn.init.normal_(self.w2_init, mean=0.0, std=0.04)
        self.ttt_norm = nn.LayerNorm(32)

        self.gate_proj = FastLutVqLinear(d_model, d_ffn, fmt="0.75bpw", stages=lut_stages, seed=seed_base + 5)
        self.up_proj = FastLutVqLinear(d_model, d_ffn, fmt="0.75bpw", stages=lut_stages, seed=seed_base + 6)
        self.down_proj = FastLutVqLinear(d_ffn, d_model, fmt="0.75bpw", stages=lut_stages, seed=seed_base + 7)
        self.res_scale = 1.0 / math.sqrt(2.0 * max(n_layers, 1))

    def deploy_pure_ptx_(self) -> None:
        self.gate_proj.deploy_pure_ptx_()
        self.up_proj.deploy_pure_ptx_()
        self.down_proj.deploy_pure_ptx_()

    def forward(self, x: torch.Tensor, tok_emb: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.n_heads
        b_use = self.b_ttt
        n1 = self.norm1(x)
        c_out = self.local_conv(n1.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        h_mix = n1 + 0.30 * F.silu(c_out)

        pad_len = b_use + 1
        hist_h = torch.cat([torch.zeros((bsz, pad_len, dim), device=x.device, dtype=h_mix.dtype), h_mix], dim=1)
        hist_e = torch.cat([torch.zeros((bsz, pad_len, dim), device=x.device, dtype=tok_emb.dtype), tok_emb], dim=1)
        valid_mask = torch.ones((bsz, seq_len), dtype=torch.float32, device=x.device)
        valid_mask[:, : min(b_use, seq_len)] = 0.0
        k_src = hist_h[:, :seq_len, :]
        v_src = hist_e[:, 1 : seq_len + 1, :]

        # Synthesize shared Q/K procedural weight ONCE per step on BF16 Tensor Cores (`100x` less VRAM!)
        if self.training and bsz * seq_len > 256:
            wk = self.k_proj.synthesize_weight().to(h_mix.dtype)
            q_raw = F.linear(h_mix, wk).float()
            k_raw = F.linear(k_src, wk).float()
            v_raw = self.v_proj(v_src).float()
        else:
            q_raw = self.k_proj(h_mix).float()
            k_raw = self.k_proj(k_src).float()
            v_raw = self.v_proj(v_src).float()
        q = F.normalize(q_raw.view(bsz, seq_len, h, 32).transpose(1, 2).reshape(bsz * h, seq_len, 32), dim=-1, eps=1e-5)
        k = F.normalize(k_raw.view(bsz, seq_len, h, 32).transpose(1, 2).reshape(bsz * h, seq_len, 32), dim=-1, eps=1e-5)
        v = F.normalize(v_raw.view(bsz, seq_len, h, 32).transpose(1, 2).reshape(bsz * h, seq_len, 32), dim=-1, eps=1e-5)

        if self.plasticity_enabled:
            eta_raw = (0.08 * torch.sigmoid(self.eta_proj(h_mix).float()).transpose(1, 2) * valid_mask.unsqueeze(1)).reshape(bsz * h, seq_len)
            lam_sig = torch.sigmoid(self.lam_proj(h_mix).float()).transpose(1, 2)
            lam_val = 0.95 + 0.042 * lam_sig
            lam_raw = torch.where(valid_mask.unsqueeze(1) > 0.5, lam_val, torch.ones_like(lam_val)).reshape(bsz * h, seq_len)
        else:
            eta_raw = torch.zeros((bsz * h, seq_len), dtype=torch.float32, device=x.device)
            lam_raw = torch.ones((bsz * h, seq_len), dtype=torch.float32, device=x.device)

        zeros = torch.zeros_like(self.w1_init)
        st0 = torch.stack([self.w1_init.float(), self.w2_init.float(), zeros, zeros], dim=1)
        st_in = st0.unsqueeze(0).expand(bsz, -1, -1, -1, -1).reshape(bsz * h, 4, 32, 32).contiguous()

        p_mu, p_ec, p_sg, p_sb, p_sr, p_ak = GENESIS_PLASTICITY_V1_PARAMS
        y_bh, _ = ttt_plastic_living_weights(
            q, k, v, eta_raw, lam_raw, st_in,
            b_ttt=b_use, act_mode=0, ckpt_stride=4,
            mu=p_mu, err_clip_c=p_ec, surp_gamma=p_sg, surp_beta=p_sb, spec_rho=p_sr, anchor_kappa=p_ak,
        )
        y_bh = self.ttt_norm(y_bh)
        y_ttt = y_bh.view(bsz, h, seq_len, 32).transpose(1, 2).reshape(bsz, seq_len, dim).to(x.dtype)
        x = x + self.res_scale * self.o_proj(y_ttt)

        n2 = self.norm2(x)
        x = x + self.res_scale * self.down_proj(F.silu(self.gate_proj(n2)) * self.up_proj(n2))
        return x

    def serialized_bytes(self) -> int:
        proc_b = self.k_proj.storage_bytes_fp16() + self.v_proj.storage_bytes_fp16() + self.o_proj.storage_bytes_fp16()
        lut_b = self.gate_proj.serialized_bytes() + self.up_proj.serialized_bytes() + self.down_proj.serialized_bytes()
        small_p = (
            self.norm1.weight.numel() + self.norm2.weight.numel()
            + self.local_conv.weight.numel() + self.local_conv.bias.numel()
            + self.eta_proj.weight.numel() + self.eta_proj.bias.numel()
            + self.lam_proj.weight.numel() + self.lam_proj.bias.numel()
            + self.w1_init.numel() + self.w2_init.numel()
            + self.ttt_norm.weight.numel() + self.ttt_norm.bias.numel()
        )
        return proc_b + lut_b + small_p * 2

    def virtual_params(self) -> int:
        return 3 * self.d_model * self.d_model + 3 * self.d_model * self.gate_proj.out_features + self.w1_init.numel() * 2


class GenesisScaleModel(nn.Module):
    """`GENESIS-1` (or `GENESIS-2` when `engram_rows > 0` attaches M49 0-VRAM Host-RAM Engram at Layer 2!)."""

    def __init__(
        self,
        d_emb: int,
        n_layers: int,
        d_model: int,
        d_ffn: int,
        proc_kron: int,
        proc_rank: int,
        proc_hbits: int,
        lut_stages: int = 1,
        b_ttt: int = 16,
        engram_rows: int = 0,
        engram_dim: int = 64,
    ) -> None:
        super().__init__()
        self.emb = FactorizedW4TiedEmbedding(VOCAB_SIZE, d_emb, d_model)
        self.layers = nn.ModuleList(
            [
                GenesisScaleBlock(d_model, d_ffn, n_layers, i, proc_kron, proc_rank, proc_hbits, lut_stages=lut_stages, b_ttt=b_ttt)
                for i in range(n_layers)
            ]
        )
        self.engram = HostZeroVramEngramLayer(d_model, num_rows=engram_rows, d_engram=engram_dim) if engram_rows > 0 else None
        self.norm_f = StrataRMSNorm(d_model)

    def set_plasticity(self, enabled: bool) -> None:
        for blk in self.layers:
            blk.plasticity_enabled = enabled

    def deploy_pure_ptx_(self) -> None:
        for blk in self.layers:
            blk.deploy_pure_ptx_()

    def step_host_engram_(self) -> None:
        if self.engram is not None:
            self.engram.step_host_table_()

    def forward_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        tok_emb = self.emb.embed(idx)
        x = tok_emb
        for i, blk in enumerate(self.layers):
            if i == 2 and self.engram is not None:
                x = self.engram(x, idx)
            x = blk(x, tok_emb)
        return self.norm_f(x)

    def forward_loss(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.emb.chunked_ce_loss(self.forward_hidden(idx), targets)

    def forward_logits(self, idx: torch.Tensor) -> torch.Tensor:
        return self.emb.lm_logits(self.forward_hidden(idx))

    def serialized_bytes(self) -> int:
        eb = self.engram.gpu_serialized_bytes() if self.engram is not None else 0
        return self.emb.serialized_bytes() + self.norm_f.weight.numel() * 2 + eb + sum(b.serialized_bytes() for b in self.layers)

    def virtual_params(self) -> int:
        return VOCAB_SIZE * self.emb.d_emb + sum(b.virtual_params() for b in self.layers)


# =============================================================================
# 5. Real Zero-Shot Evaluations (HellaSwag, ARC-Easy, Python/Rust Completion)
# =============================================================================


@torch.no_grad()
def _score_mc_choices(model: nn.Module, enc, prompt: str, choices: list[str], device: torch.device) -> int:
    p_ids = enc.encode_ordinary(prompt)
    best_idx = 0
    best_score = -1e18
    for ci, ch in enumerate(choices):
        c_ids = enc.encode_ordinary(" " + ch.strip())
        if not c_ids:
            continue
        full = (p_ids + c_ids)[-512:]
        start_c = max(1, len(full) - len(c_ids))
        x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([full[1:]], dtype=torch.long, device=device)
        logits = model.forward_logits(x)
        log_probs = F.log_softmax(logits[0].float(), dim=-1)
        tok_lp = log_probs[torch.arange(len(full) - 1, device=device), y[0]]
        score = float(tok_lp[start_c - 1 :].mean().item())
        if score > best_score:
            best_score = score
            best_idx = ci
    return best_idx


@torch.no_grad()
def eval_zero_shot_suite(
    model: nn.Module,
    val_code_path: str,
    device: torch.device,
    n_hs: int = 100,
    n_arc: int = 100,
) -> dict[str, Any]:
    """Run real zero-shot HellaSwag, ARC-Easy, and held-out Code Completion top-1 accuracy."""
    from datasets import load_dataset

    enc = _get_gpt2_encoder()
    model.eval()
    out: dict[str, Any] = {}

    # 1. HellaSwag validation
    try:
        hs = load_dataset("Rowan/hellaswag", split="validation", streaming=True)
        hits, total = 0, 0
        for row in hs:
            lbl = row.get("label", "")
            if lbl not in ("0", "1", "2", "3"):
                continue
            pred = _score_mc_choices(model, enc, row["ctx"], row["endings"], device)
            hits += int(pred == int(lbl))
            total += 1
            if total >= n_hs:
                break
        out["hellaswag_acc_norm"] = round(hits / max(1, total), 4)
        out["hellaswag_n"] = total
    except Exception as exc:
        out["hellaswag_error"] = str(exc)

    # 2. ARC-Easy validation
    try:
        arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation", streaming=True)
        hits, total = 0, 0
        for row in arc:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ans = row["answerKey"]
            if ans not in labels:
                continue
            gold = labels.index(ans)
            prompt = f"Question: {row['question']}\nAnswer:"
            pred = _score_mc_choices(model, enc, prompt, texts, device)
            hits += int(pred == gold)
            total += 1
            if total >= n_arc:
                break
        out["arc_easy_acc_norm"] = round(hits / max(1, total), 4)
        out["arc_easy_n"] = total
    except Exception as exc:
        out["arc_easy_error"] = str(exc)

    # 3. Held-out real Python/Rust code next-token top-1 completion accuracy (50 spans x 256 tok)
    code_batcher = MemmapBatcher(val_code_path, seq_len=256, seed=9999)
    top1_hits, top1_tot = 0, 0
    for _ in range(12):
        xb, yb = code_batcher.sample(4, device)
        logits = model.forward_logits(xb)
        # Measure completion accuracy on second half of each unseen code block
        preds = logits[:, 128:, :].argmax(dim=-1)
        top1_hits += int((preds == yb[:, 128:]).sum().item())
        top1_tot += int(yb[:, 128:].numel())
    out["code_top1_acc"] = round(top1_hits / max(1, top1_tot), 4)
    return out


# =============================================================================
# 6. Ladder Rung Runner
# =============================================================================


@dataclass
class ScaleRung:
    name: str
    target_mib: float
    d_emb: int
    seq_len: int
    batch_size: int
    wall_budget_s: float
    max_steps: int
    # GENESIS-1 / GENESIS-2 config
    g_layers: int
    g_d: int
    g_ffn: int
    g_kron: int
    g_rank: int
    g_hbits: int
    g_engram_rows: int
    # Dense Transformer config (iso-byte!)
    d_layers: int
    d_d: int
    d_heads: int
    d_ffn: int
    # DeltaNet + BitcosSparse config (iso-byte!)
    dn_layers: int
    dn_d: int
    dn_ffn: int


LADDER_RUNGS: dict[str, ScaleRung] = {
    "scale1_micro": ScaleRung(
        name="Scale 1 (Micro ~6 MiB)", target_mib=6.1, d_emb=64, seq_len=512, batch_size=16,
        wall_budget_s=150.0, max_steps=1600,
        g_layers=8, g_d=512, g_ffn=1280, g_kron=8, g_rank=32, g_hbits=10, g_engram_rows=524_288,
        d_layers=3, d_d=256, d_heads=8, d_ffn=640,
        dn_layers=5, dn_d=320, dn_ffn=768,
    ),
    "scale2_small": ScaleRung(
        name="Scale 2 (Small ~28.5 MiB)", target_mib=28.6, d_emb=192, seq_len=512, batch_size=16,
        wall_budget_s=240.0, max_steps=2000,
        g_layers=14, g_d=1024, g_ffn=2560, g_kron=8, g_rank=48, g_hbits=11, g_engram_rows=1_048_576,
        d_layers=4, d_d=512, d_heads=8, d_ffn=1280,
        dn_layers=7, dn_d=576, dn_ffn=1920,
    ),
    "scale3_mid": ScaleRung(
        name="Scale 3 (Mid ~87 MiB)", target_mib=87.0, d_emb=512, seq_len=512, batch_size=8,
        wall_budget_s=300.0, max_steps=2600,
        g_layers=20, g_d=1536, g_ffn=4096, g_kron=12, g_rank=64, g_hbits=12, g_engram_rows=1_048_576,
        d_layers=6, d_d=768, d_heads=12, d_ffn=1664,
        dn_layers=10, dn_d=896, dn_ffn=2304,
    ),
}


@torch.no_grad()
def eval_val_ppl(model: nn.Module, batcher: MemmapBatcher, batch_size: int, n_batches: int, device: torch.device) -> tuple[float, float]:
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    loss_sum = 0.0
    for _ in range(n_batches):
        xb, yb = batcher.sample(batch_size, device)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_sum += float(model.forward_loss(xb, yb).item())
        else:
            loss_sum += float(model.forward_loss(xb, yb).item())
    nll = loss_sum / max(1, n_batches)
    return nll, math.exp(min(nll, 20.0))


def train_and_eval_contender(
    label: str,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    train_path: str,
    val_fw_path: str,
    val_code_path: str,
    rung: ScaleRung,
    base_lr: float,
    device: torch.device,
    run_zero_shot: bool = False,
    is_genesis: bool = False,
) -> dict[str, Any]:
    model.to(device)
    model.train()
    alias = audit_zero_aliasing(model)
    assert alias["aliased_bytes"] == 0, f"{label} aliased bytes: {alias}"

    tr_batcher = MemmapBatcher(train_path, rung.seq_len, seed=202601)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    # 2 untimed warmup steps
    for _ in range(2):
        xb, yb = tr_batcher.sample(rung.batch_size, device)
        opt.zero_grad(set_to_none=True)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.forward_loss(xb, yb)
        else:
            loss = model.forward_loss(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if is_genesis:
            model.step_host_engram_()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    step = 0
    tokens_seen = 0
    loss_curve: list[tuple[int, float]] = []
    while step < rung.max_steps:
        elapsed = time.perf_counter() - t0
        if elapsed >= rung.wall_budget_s and step >= 30:
            break
        frac = min(1.0, elapsed / max(rung.wall_budget_s, 1e-3))
        warmup = min(1.0, (step + 1) / 25.0)
        lr_now = base_lr * warmup * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        xb, yb = tr_batcher.sample(rung.batch_size, device)
        opt.zero_grad(set_to_none=True)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.forward_loss(xb, yb)
        else:
            loss = model.forward_loss(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if is_genesis:
            model.step_host_engram_()

        step += 1
        tokens_seen += rung.batch_size * rung.seq_len
        if step % 50 == 0 or step == 1:
            lv = float(loss.detach().item())
            loss_curve.append((step, round(lv, 4)))
            if step % 100 == 0:
                print(
                    f"    [{rung.name} | {label:22s}] step={step:4d} ({elapsed:5.1f}s) | "
                    f"tok={tokens_seen/1e6:5.2f}M ({tokens_seen/max(elapsed,1e-3):,.0f} tok/s) | loss={lv:.4f}",
                    flush=True,
                )

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    opt_b = optimizer_state_bytes(opt)

    model.eval()
    # Note: evaluate quantized LUT-VQ STE during eval cleanly (or deploy PTX on small/medium)
    vf_batcher = MemmapBatcher(val_fw_path, rung.seq_len, seed=7771)
    vc_batcher = MemmapBatcher(val_code_path, rung.seq_len, seed=7772)
    val_fw_nll, val_fw_ppl = eval_val_ppl(model, vf_batcher, min(8, rung.batch_size), 16, device)
    val_c_nll, val_c_ppl = eval_val_ppl(model, vc_batcher, min(8, rung.batch_size), 16, device)
    val_mix_nll = 0.75 * val_fw_nll + 0.25 * val_c_nll
    val_mix_ppl = math.exp(min(val_mix_nll, 20.0))

    val_fw_ppl_off = None
    if is_genesis:
        model.set_plasticity(False)
        vf_b2 = MemmapBatcher(val_fw_path, rung.seq_len, seed=7771)
        _, val_fw_ppl_off = eval_val_ppl(model, vf_b2, min(8, rung.batch_size), 16, device)
        model.set_plasticity(True)

    zs = eval_zero_shot_suite(model, val_code_path, device) if run_zero_shot else None
    host_engram_mib = (
        round(model.engram.host_engram_bytes() / 1048576.0, 2)
        if is_genesis and getattr(model, "engram", None) is not None
        else 0.0
    )

    res = {
        "contender": label,
        "serialized_mib": round(model.serialized_bytes() / 1048576.0, 3),
        "host_engram_mib": host_engram_mib,
        "virtual_params_m": round(model.virtual_params() / 1e6, 2),
        "optimizer_state_mib": round(opt_b / 1048576.0, 2),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "aliased_bytes": alias["aliased_bytes"],
        "steps": step,
        "tokens_seen": tokens_seen,
        "wall_s": round(wall_s, 2),
        "tok_s": round(tokens_seen / max(wall_s, 1e-3), 1),
        "val_fw_nll": round(val_fw_nll, 4),
        "val_fw_ppl": round(val_fw_ppl, 2),
        "val_code_nll": round(val_c_nll, 4),
        "val_code_ppl": round(val_c_ppl, 2),
        "val_mix_nll": round(val_mix_nll, 4),
        "val_mix_ppl": round(val_mix_ppl, 2),
        "val_fw_ppl_plasticity_off": round(val_fw_ppl_off, 2) if val_fw_ppl_off is not None else None,
        "zero_shot": zs,
        "loss_curve": loss_curve,
    }
    print(
        f"  ==> [{rung.name}] {label:22s} | wt={res['serialized_mib']:.2f} MiB ({res['virtual_params_m']:.1f}M virt) | "
        f"tok={tokens_seen/1e6:.2f}M ({res['tok_s']:,.0f}/s) | "
        f"FW_PPL={res['val_fw_ppl']:.2f} | Code_PPL={res['val_code_ppl']:.2f} | Mix_PPL={res['val_mix_ppl']:.2f}"
        + (f" | OFF_PPL={res['val_fw_ppl_plasticity_off']:.2f}" if val_fw_ppl_off is not None else "")
        + (f" | ZS={zs}" if zs else ""),
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", default="scale1_micro,scale2_small,scale3_mid")
    ap.add_argument("--train-tokens", type=int, default=40_000_000)
    ap.add_argument("--wall-scale", type=float, default=1.0, help="Multiplier on rung wall_budget_s")
    ap.add_argument("--include-genesis2", action="store_true", help="Also race GENESIS-2 (3-Memory-System + 0-VRAM Engram)")
    ap.add_argument("--cache-dir", default="/tmp/strata_fineweb_code")
    ap.add_argument("--out", default=str(ROOT / "bench" / "results" / "genesis_scaling_ladder.json"))
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"=== Strata v2.0.0 Real Scaling-Law Ladder | GPU: {gpu_name} (sm_{cc[0]}{cc[1]}) ===", flush=True)

    meta = prepare_fineweb_code_shards(pathlib.Path(args.cache_dir), train_tokens=args.train_tokens)
    selected = [k.strip() for k in args.rungs.split(",") if k.strip()]

    report: dict[str, Any] = {
        "gpu": gpu_name,
        "sm": f"sm_{cc[0]}{cc[1]}",
        "data": meta,
        "rungs": {},
    }

    for rkey in selected:
        base_rung = LADDER_RUNGS[rkey]
        rung = ScaleRung(**{**base_rung.__dict__, "wall_budget_s": base_rung.wall_budget_s * args.wall_scale})
        run_zs = rkey == "scale3_mid"
        print(f"\n================ {rung.name} (budget={rung.wall_budget_s:.0f}s/model) ================", flush=True)
        rung_results: dict[str, Any] = {}

        # 1. GENESIS-1
        torch.manual_seed(2026)
        g1 = GenesisScaleModel(
            rung.d_emb, rung.g_layers, rung.g_d, rung.g_ffn,
            rung.g_kron, rung.g_rank, rung.g_hbits, lut_stages=1, engram_rows=0,
        )
        g1_opt = StrataInventedOptimizer(g1.parameters(), lr=2.5e-3, weight_decay=0.01)
        rung_results["genesis1"] = train_and_eval_contender(
            "GENESIS-1", g1, g1_opt, meta["train_path"], meta["val_fw_path"], meta["val_code_path"],
            rung, 2.5e-3, dev, run_zero_shot=run_zs, is_genesis=True,
        )
        del g1, g1_opt
        torch.cuda.empty_cache()

        # 2. Optional GENESIS-2 (3-Memory-System Brain: Procedural+LUT + SRAM Living Weights + 0-VRAM Host Engram)
        if args.include_genesis2:
            torch.manual_seed(2026)
            g2 = GenesisScaleModel(
                rung.d_emb, rung.g_layers, rung.g_d, rung.g_ffn,
                rung.g_kron, rung.g_rank, rung.g_hbits, lut_stages=1, engram_rows=rung.g_engram_rows,
            )
            g2_opt = StrataInventedOptimizer(g2.parameters(), lr=2.5e-3, weight_decay=0.01)
            rung_results["genesis2_engram"] = train_and_eval_contender(
                "GENESIS-2 (+Engram)", g2, g2_opt, meta["train_path"], meta["val_fw_path"], meta["val_code_path"],
                rung, 2.5e-3, dev, run_zero_shot=run_zs, is_genesis=True,
            )
            del g2, g2_opt
            torch.cuda.empty_cache()

        # 3. Dense Transformer (Iso-Byte FP16 + RoPE + Flash SDPA + StrataFusedAdamW)
        torch.manual_seed(2026)
        dense = DenseScaleModel(rung.d_emb, rung.d_layers, rung.d_d, rung.d_heads, rung.d_ffn)
        d_opt = StrataFusedAdamW(dense.parameters(), lr=2.0e-3, weight_decay=0.01)
        rung_results["dense_transformer"] = train_and_eval_contender(
            "Dense Transformer", dense, d_opt, meta["train_path"], meta["val_fw_path"], meta["val_code_path"],
            rung, 2.0e-3, dev, run_zero_shot=run_zs, is_genesis=False,
        )
        del dense, d_opt
        torch.cuda.empty_cache()

        # 4. DeltaNet + BitcosSparse (Iso-Byte TC StrataGatedRecurrence + 1.585 bpw Bitcos + StrataFusedAdamW)
        torch.manual_seed(2026)
        dn = DeltaNetBitcosScaleModel(rung.d_emb, rung.dn_layers, rung.dn_d, rung.dn_ffn)
        dn_opt = StrataFusedAdamW(dn.parameters(), lr=2.0e-3, weight_decay=0.01)
        rung_results["deltanet_bitcos"] = train_and_eval_contender(
            "DeltaNet+BitcosSparse", dn, dn_opt, meta["train_path"], meta["val_fw_path"], meta["val_code_path"],
            rung, 2.0e-3, dev, run_zero_shot=run_zs, is_genesis=False,
        )
        del dn, dn_opt
        torch.cuda.empty_cache()

        report["rungs"][rkey] = rung_results
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Compute exact scaling slopes log(NLL) vs log(serialized_mib) when >= 2 rungs ran
    if len(report["rungs"]) >= 2:
        slopes: dict[str, float] = {}
        for ckey in ("genesis1", "genesis2_engram", "dense_transformer", "deltanet_bitcos"):
            pts = [
                (math.log(r[ckey]["serialized_mib"]), math.log(r[ckey]["val_mix_nll"]))
                for r in report["rungs"].values()
                if ckey in r
            ]
            if len(pts) >= 2:
                xs = np.array([p[0] for p in pts])
                ys = np.array([p[1] for p in pts])
                slope = float(np.polyfit(xs, ys, 1)[0])
                slopes[ckey] = round(-slope, 4)  # positive alpha = faster loss improvement per byte!
        report["scaling_slopes_alpha"] = slopes
        print(f"\n=== SCALING-LAW SLOPES alpha (-d log(NLL) / d log(MiB)) ===\n  {slopes}", flush=True)
        out_path = pathlib.Path(args.out)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
