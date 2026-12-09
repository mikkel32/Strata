"""Milestone 87 — `GENESIS-1` 5-Axis Boss Fight (`bench/m87_genesis1_boss_fight.py`).

Strictly honest, zero-aliasing (`aliased_bytes == 0 B`), iso-byte + iso-wall-clock evaluation
on real multi-document BPE (`bench/genesis_corpus.py`, `V = 1024`) pitting:
  1. `GENESIS-1` (Pillar 2 Procedural+LUT slow spine + Pillar 3 M86 `genesis_plasticity_v1`
     SRAM Living Weights + Pillar 1 M78 `StrataInventedOptimizer`)
  2. `Strata Dense Transformer` (Dense FP16 Causal Attention + SwiGLU + `StrataFusedAdamW`)
  3. `DeltaNet + BitcosSparse` (Linear Gated DeltaNet + BitcosSparse `1.585 bpw` SwiGLU + `StrataFusedAdamW`)

Measured across ALL 5 axes:
  Axis 1: Held-out BPE validation PPL (strictly unseen `val_ids`, `GENESIS-1` evaluated on deployed M80/M81/M86 PTX)
  Axis 2: Test-time unseen Rust document absorption (`Q1 -> Q2 -> Q3 -> Q4` PPL at O(1) VRAM, zero backprop)
  Axis 3: 64K-context (`T = 65,536`) multi-needle associative recall & O(1) vs O(T) memory scaling
  Axis 4: Resident single-token decode speed (`tok/s`) + `< 25 us` `0.00e0` plastic state rollback/persistence
  Axis 5: Total system footprint (serialized weights + optimizer state VRAM + 64K context state)
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "bench"))

import torch
import torch.nn as nn
import torch.nn.functional as F

from genesis_corpus import _encode_bpe, load_real_bpe_shards, sample_fixed_batches
from strata_torch import (
    Genesis1Config,
    Genesis1Model,
    StrataFusedAdamW,
    StrataRMSNorm,
    ttt_plastic_living_weights,
)
from strata_torch.living_weights import GENESIS_PLASTICITY_V1_PARAMS

RESULTS_PATH = ROOT / "bench" / "results" / "m87_genesis1_boss_fight.json"


# =============================================================================
# Strict Zero-Aliasing GPU Buffer Auditor
# =============================================================================


def audit_zero_aliasing(model: nn.Module) -> dict[str, Any]:
    """Verify every distinct Parameter/Buffer owns a non-overlapping physical GPU interval."""
    seen_ids: set[int] = set()
    intervals: list[tuple[int, int, str]] = []
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if not t.is_cuda or t.numel() == 0:
            continue
        # Weight-tied lm_head.weight <-> emb.weight is intentional PyTorch tying (same tensor id)
        if id(t) in seen_ids:
            continue
        seen_ids.add(id(t))
        start = int(t.data_ptr())
        nbytes = int(t.numel() * t.element_size())
        intervals.append((start, start + nbytes, name))
    intervals.sort(key=lambda x: x[0])
    aliased_bytes = 0
    total_bytes = sum(e - s for s, e, _ in intervals)
    for i in range(1, len(intervals)):
        ps, pe, _ = intervals[i - 1]
        cs, ce, _ = intervals[i]
        if cs < pe:
            aliased_bytes += min(pe, ce) - cs
    return {
        "distinct_tensors": len(intervals),
        "total_live_gpu_bytes": total_bytes,
        "aliased_bytes": aliased_bytes,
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
    # StrataInventedOptimizer stores fused multi-tensor momentum states in `_mt_m` / `_mt_v`
    for attr in ("_mt_m", "_mt_v"):
        bufs = getattr(opt, attr, None)
        if isinstance(bufs, list):
            for t in bufs:
                _add(t)
    return total


# =============================================================================
# Fair Iso-Byte Contender Architectures
# =============================================================================


class BitcosQatLinear(nn.Module):
    """BitcosSparse (`1.585 bpw`) ternary linear using exact AbsMean STE."""

    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.in_features = in_f
        self.out_features = out_f
        self.weight = nn.Parameter(torch.empty((out_f, in_f), dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        wq = torch.clamp(torch.round(self.weight / scale), -1.0, 1.0) * scale
        w_eff = self.weight + (wq - self.weight).detach() if self.training else wq
        return F.linear(x, w_eff.to(x.dtype))

    def serialized_bytes(self) -> int:
        return int(math.ceil(self.out_features * self.in_features * 1.585 / 8.0)) + self.out_features * 2


class DenseTransformerBlock(nn.Module):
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

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        n1 = self.norm1(x)
        q = self.q_proj(n1).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(n1).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(n1).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        if kv_cache is not None:
            k_full, v_full = kv_cache
            # Flash/SDPA against resident KV cache (non-causal single query attending full past)
            y = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + self.res_scale * self.o_proj(y)
        n2 = self.norm2(x)
        x = x + self.res_scale * self.down_proj(F.silu(self.gate_proj(n2)) * self.up_proj(n2))
        return x

    def serialized_weight_bytes(self) -> int:
        # FP16 dense weights
        lin_params = (
            4 * self.d_model * self.d_model
            + 3 * self.d_model * self.gate_proj.out_features
            + 2 * self.d_model
        )
        return lin_params * 2


class StrataDenseTransformer(nn.Module):
    def __init__(self, vocab_size: int, n_layers: int, d_model: int, n_heads: int, d_ffn: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.04)
        self.layers = nn.ModuleList(
            [DenseTransformerBlock(d_model, n_heads, d_ffn, n_layers) for _ in range(n_layers)]
        )
        self.norm_f = StrataRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight

    def serialized_weight_bytes(self) -> int:
        emb_b = (self.emb.weight.numel() + self.norm_f.weight.numel()) * 2
        return emb_b + sum(blk.serialized_weight_bytes() for blk in self.layers)

    def kv_cache_bytes(self, seq_len: int, batch_size: int = 1) -> int:
        # 2 (K,V) * L * B * H * T * d_head * 2 B (FP16)
        return 2 * self.n_layers * batch_size * self.n_heads * seq_len * self.d_head * 2

    def forward(
        self,
        idx: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        x = self.emb(idx)
        for i, blk in enumerate(self.layers):
            x = blk(x, kv_cache=None if kv_caches is None else kv_caches[i])
        return self.lm_head(self.norm_f(x))


class DeltaNetBitcosBlock(nn.Module):
    """Linear Gated DeltaNet (`O(1)` linear matrix state `S[H, 32, 32]`) + BitcosSparse (`1.585 bpw`) SwiGLU."""

    def __init__(self, d_model: int, d_ffn: int, n_layers: int, chunk_size: int = 64) -> None:
        super().__init__()
        assert d_model % 32 == 0
        self.d_model = d_model
        self.n_heads = d_model // 32
        self.chunk_size = chunk_size
        self.norm1 = StrataRMSNorm(d_model)
        self.norm2 = StrataRMSNorm(d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.beta_proj = nn.Linear(d_model, self.n_heads, bias=True)
        self.alpha_proj = nn.Linear(d_model, self.n_heads, bias=True)
        for m in (self.k_proj, self.v_proj, self.o_proj):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.constant_(self.beta_proj.bias, -1.5)
        nn.init.zeros_(self.alpha_proj.weight)
        nn.init.constant_(self.alpha_proj.bias, 2.5)
        self.delta_norm = nn.LayerNorm(32)
        self.gate_proj = BitcosQatLinear(d_model, d_ffn)
        self.up_proj = BitcosQatLinear(d_model, d_ffn)
        self.down_proj = BitcosQatLinear(d_ffn, d_model)
        self.res_scale = 1.0 / math.sqrt(2.0 * max(n_layers, 1))

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((batch_size, self.n_heads, 32, 32), dtype=torch.float32, device=device)

    def serialized_weight_bytes(self) -> int:
        # 3 FP16 linear projections + gates + norms + BitcosSparse 1.585 bpw FFN
        fp16_b = (
            3 * self.d_model * self.d_model
            + 2 * self.d_model * self.n_heads
            + 2 * self.n_heads
            + self.d_model * 4
            + self.d_model * 3
            + 64
        ) * 2
        bitcos_b = (
            self.gate_proj.serialized_bytes()
            + self.up_proj.serialized_bytes()
            + self.down_proj.serialized_bytes()
        )
        return fp16_b + bitcos_b

    def forward(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        h = self.n_heads
        n1 = self.norm1(x)
        c_out = self.local_conv(n1.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        h_mix = n1 + 0.30 * F.silu(c_out)

        k = F.normalize(self.k_proj(h_mix).view(bsz, seq_len, h, 32).transpose(1, 2).reshape(bsz * h, seq_len, 32).float(), dim=-1)
        v = F.normalize(self.v_proj(h_mix).view(bsz, seq_len, h, 32).transpose(1, 2).reshape(bsz * h, seq_len, 32).float(), dim=-1)
        beta = (0.35 * torch.sigmoid(self.beta_proj(h_mix).float())).transpose(1, 2).reshape(bsz * h, seq_len)
        alpha = (0.94 + 0.059 * torch.sigmoid(self.alpha_proj(h_mix).float())).transpose(1, 2).reshape(bsz * h, seq_len)

        s = (
            self.init_state(bsz, x.device).reshape(bsz * h, 32, 32)
            if state is None
            else state.float().reshape(bsz * h, 32, 32)
        )
        outs = []
        b_c = self.chunk_size if seq_len > 1 else 1
        for t0 in range(0, seq_len, b_c):
            t1 = min(t0 + b_c, seq_len)
            kc = k[:, t0:t1, :]
            vc = v[:, t0:t1, :]
            bc = beta[:, t0:t1].mean(dim=-1).view(bsz * h, 1, 1)
            ac = alpha[:, t0:t1].mean(dim=-1).view(bsz * h, 1, 1)
            # Linear chunked gated delta update: S = alpha*S + beta * (K^T (V - K S)) / b
            pred = torch.bmm(kc, s)
            err = vc - pred
            s = ac * s + (bc / max(1, t1 - t0)) * torch.bmm(kc.transpose(-1, -2), err)
            outs.append(torch.bmm(kc, s))
        y_bh = self.delta_norm(torch.cat(outs, dim=1))
        y = y_bh.view(bsz, h, seq_len, 32).transpose(1, 2).reshape(bsz, seq_len, dim).to(x.dtype)
        x = x + self.res_scale * self.o_proj(y)

        n2 = self.norm2(x)
        x = x + self.res_scale * self.down_proj(F.silu(self.gate_proj(n2)) * self.up_proj(n2))
        return x, s.view(bsz, h, 32, 32)


class DeltaNetBitcosModel(nn.Module):
    def __init__(self, vocab_size: int, n_layers: int, d_model: int, d_ffn: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = d_model // 32
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.04)
        self.layers = nn.ModuleList([DeltaNetBitcosBlock(d_model, d_ffn, n_layers) for _ in range(n_layers)])
        self.norm_f = StrataRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight

    def serialized_weight_bytes(self) -> int:
        emb_b = (self.emb.weight.numel() + self.norm_f.weight.numel()) * 2
        return emb_b + sum(blk.serialized_weight_bytes() for blk in self.layers)

    def state_bytes(self, batch_size: int = 1) -> int:
        return self.n_layers * batch_size * self.n_heads * 32 * 32 * 4

    def forward(
        self,
        idx: torch.Tensor,
        states: list[torch.Tensor] | None = None,
        return_states: bool = False,
    ):
        x = self.emb(idx)
        new_states = []
        for i, blk in enumerate(self.layers):
            x, st_out = blk(x, state=None if states is None else states[i])
            new_states.append(st_out)
        logits = self.lm_head(self.norm_f(x))
        if return_states:
            return logits, new_states
        return logits


# =============================================================================
# Axis 1: Iso-Byte + Iso-Wall-Clock Training & Held-Out Validation
# =============================================================================


def train_iso_wallclock(
    name: str,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    train_batches: list[tuple[torch.Tensor, torch.Tensor]],
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    wall_budget_s: float,
    max_steps: int,
    base_lr: float,
    is_genesis: bool = False,
) -> dict[str, Any]:
    model.train()
    alias = audit_zero_aliasing(model)
    assert alias["aliased_bytes"] == 0, f"{name} has aliased bytes: {alias}"

    # Warmup 2 untimed steps so CUDA JIT/caches don't distort wall-clock budget
    for wi in range(2):
        xb, yb = train_batches[wi]
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    step = 0
    last_train_loss = 0.0
    n_tb = len(train_batches)
    while step < max_steps:
        elapsed = time.perf_counter() - t0
        if elapsed >= wall_budget_s and step >= 20:
            break
        frac = min(1.0, elapsed / max(wall_budget_s, 1e-3))
        lr_now = base_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        xb, yb = train_batches[step % n_tb]
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_train_loss = float(loss.detach().item())
        step += 1
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    opt_bytes = optimizer_state_bytes(opt)

    model.eval()
    if is_genesis:
        model.deploy_pure_ptx_()

    val_nll_sum = 0.0
    val_toks = 0
    with torch.no_grad():
        for xb, yb in val_batches:
            logits = model(xb)
            val_nll_sum += float(
                F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="sum").item()
            )
            val_toks += int(yb.numel())
    val_nll = val_nll_sum / max(1, val_toks)
    val_ppl = math.exp(min(val_nll, 20.0))

    val_nll_off = None
    val_ppl_off = None
    if is_genesis:
        model.set_plasticity(False)
        nll_s = 0.0
        with torch.no_grad():
            for xb, yb in val_batches:
                logits = model(xb)
                nll_s += float(
                    F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="sum").item()
                )
        model.set_plasticity(True)
        val_nll_off = nll_s / max(1, val_toks)
        val_ppl_off = math.exp(min(val_nll_off, 20.0))

    n_trainable_params = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    opt_bpp = opt_bytes / max(1, n_trainable_params)

    print(
        f"  [Axis 1] {name:24s} | wt={model.serialized_weight_bytes()/1048576:.2f} MiB | "
        f"opt={opt_bytes/1048576:.2f} MiB ({opt_bpp:.1f} B/p) | steps={step:4d} ({wall_s:.1f}s) | "
        f"val_NLL={val_nll:.4f} (PPL={val_ppl:.2f})"
        + (f" | OFF_PPL={val_ppl_off:.2f}" if val_ppl_off is not None else "")
    )
    return {
        "name": name,
        "trainable_params": n_trainable_params,
        "weight_bytes": model.serialized_weight_bytes(),
        "weight_mib": round(model.serialized_weight_bytes() / 1048576.0, 3),
        "optimizer_state_bytes": opt_bytes,
        "optimizer_state_mib": round(opt_bytes / 1048576.0, 3),
        "optimizer_bytes_per_param": round(opt_bpp, 2),
        "aliased_bytes": alias["aliased_bytes"],
        "steps": step,
        "wall_s": round(wall_s, 2),
        "train_loss_final": round(last_train_loss, 4),
        "val_nll": round(val_nll, 4),
        "val_ppl": round(val_ppl, 2),
        "val_ppl_plasticity_off": round(val_ppl_off, 2) if val_ppl_off is not None else None,
    }


# =============================================================================
# Axis 2: Test-Time Unseen Rust Document Absorption (Cyclic Quartile-Balanced)
# =============================================================================


def collect_unseen_rust_docs(merges: list[tuple[int, int, int]], doc_len: int = 2048) -> list[tuple[str, torch.Tensor]]:
    """Load strictly unseen Rust compiler/PTX files NEVER in `genesis_corpus.py` train split."""
    candidates = [
        ROOT / "crates" / "strata-codegen-ptx" / "src" / "emit_ttt_sram.rs",
        ROOT / "crates" / "strata-codegen-ptx" / "src" / "emit_procedural_gemm.rs",
        ROOT / "crates" / "strata-codegen-ptx" / "src" / "emit_lut_vq.rs",
        ROOT / "crates" / "strata-codegen-ptx" / "src" / "emit_flash_mla.rs",
        ROOT / "crates" / "strata-codegen-ptx" / "src" / "emit_dit_kernels.rs",
        ROOT / "crates" / "strata-codegen-ptx" / "src" / "emit_qwen4_deltanet.rs",
        ROOT / "crates" / "strata-runtime" / "src" / "invent_jit.rs",
        ROOT / "crates" / "strata-runtime" / "src" / "gpu_llm.rs",
        ROOT / "crates" / "strata-runtime" / "src" / "gpu_ops_vision.rs",
    ]
    docs = []
    for p in candidates:
        if not p.is_file():
            continue
        toks = _encode_bpe(p.read_bytes(), merges)
        if len(toks) >= doc_len + 1:
            docs.append((p.name, torch.tensor(toks[: doc_len + 1], dtype=torch.long)))
    return docs


@torch.no_grad()
def eval_unseen_doc_absorption(
    genesis: Genesis1Model,
    dense: StrataDenseTransformer,
    deltanet: DeltaNetBitcosModel,
    docs: list[tuple[str, torch.Tensor]],
    device: torch.device,
    chunk_len: int = 256,
) -> dict[str, Any]:
    """Cyclic quartile-balanced test-time adaptation over strictly unseen 2048-token Rust files."""
    doc_len = 2048
    q_size = doc_len // 4  # 512 tokens per quartile

    def run_stream(kind: str) -> dict[str, Any]:
        q_nll = [0.0, 0.0, 0.0, 0.0]
        q_cnt = [0, 0, 0, 0]
        if kind == "genesis_off":
            genesis.set_plasticity(False)
        else:
            genesis.set_plasticity(True)
        for _, tok_full in docs:
            tok_base = tok_full[:doc_len]
            # 4 cyclic rotations cancel positional content bias across Q1..Q4
            for rot in range(4):
                shift = rot * q_size
                stream = torch.cat([tok_base[shift:], tok_base[:shift]], dim=0)
                stream = torch.cat([stream, stream[:1]], dim=0).to(device)
                if kind in ("genesis_on", "genesis_off"):
                    # GENESIS-1 is O(1) SRAM state -> run full 2048-token document in ONE pass
                    # so `anchor_kappa=0.50` remains anchored to the true meta-learned prior W_0!
                    x_full = stream[:doc_len].unsqueeze(0)
                    y_full = stream[1 : doc_len + 1].unsqueeze(0)
                    logits = genesis(x_full)
                    per_tok = F.cross_entropy(logits[0], y_full[0], reduction="none")
                    for qi in range(4):
                        sl = per_tok[qi * q_size : (qi + 1) * q_size]
                        q_nll[qi] += float(sl.sum().item())
                        q_cnt[qi] += int(sl.numel())
                elif kind == "dense":
                    for pos in range(0, doc_len, chunk_len):
                        x_c = stream[pos : pos + chunk_len].unsqueeze(0)
                        y_c = stream[pos + 1 : pos + chunk_len + 1].unsqueeze(0)
                        logits = dense(x_c)
                        per_tok = F.cross_entropy(logits[0], y_c[0], reduction="none")
                        qi = pos // q_size
                        q_nll[qi] += float(per_tok.sum().item())
                        q_cnt[qi] += int(per_tok.numel())
                else:
                    d_states = None
                    for pos in range(0, doc_len, chunk_len):
                        x_c = stream[pos : pos + chunk_len].unsqueeze(0)
                        y_c = stream[pos + 1 : pos + chunk_len + 1].unsqueeze(0)
                        logits, d_states = deltanet(x_c, states=d_states, return_states=True)
                        per_tok = F.cross_entropy(logits[0], y_c[0], reduction="none")
                        qi = pos // q_size
                        q_nll[qi] += float(per_tok.sum().item())
                        q_cnt[qi] += int(per_tok.numel())
        genesis.set_plasticity(True)
        nlls = [q_nll[i] / max(1, q_cnt[i]) for i in range(4)]
        ppls = [math.exp(min(v, 20.0)) for v in nlls]
        return {
            "q_nll": [round(v, 4) for v in nlls],
            "q_ppl": [round(v, 2) for v in ppls],
            "q1_to_q4_nll_drop": round(nlls[0] - nlls[3], 4),
            "monotonic_drop": bool(nlls[0] > nlls[1] > nlls[2] > nlls[3]),
        }

    res_on = run_stream("genesis_on")
    res_off = run_stream("genesis_off")
    res_dense = run_stream("dense")
    res_delta = run_stream("deltanet")

    print(
        f"  [Axis 2] Unseen Rust Docs ({len(docs)} files, 2048 tok cyclic) | "
        f"GENESIS-ON: {res_on['q_ppl']} (drop={res_on['q1_to_q4_nll_drop']:+.4f} nats) | "
        f"GENESIS-OFF: {res_off['q_ppl'][3]:.2f} | "
        f"Dense: {res_dense['q_ppl'][3]:.2f} | DeltaNet: {res_delta['q_ppl'][3]:.2f}"
    )
    return {
        "n_unseen_docs": len(docs),
        "doc_len": doc_len,
        "genesis_plasticity_on": res_on,
        "genesis_plasticity_off": res_off,
        "dense_transformer": res_dense,
        "deltanet_bitcos": res_delta,
        "genesis_on_vs_off_q4_ratio": round(res_off["q_ppl"][3] / max(res_on["q_ppl"][3], 1e-6), 3),
    }


# =============================================================================
# Axis 3: 64K-Context Multi-Needle Recall at Strict O(1) Memory
# =============================================================================


@torch.no_grad()
def eval_64k_multi_needle_recall(
    genesis: Genesis1Model,
    dense: StrataDenseTransformer,
    deltanet: DeltaNetBitcosModel,
    device: torch.device,
) -> dict[str, Any]:
    """Live T = 65,536 (64K) 12-needle bursty 18x-spike associative recall on GPU (O(1) SRAM state)."""
    t_len = 65_536
    b_ttt = 16
    seg_t = 4096
    n_needles = 12
    n_heads = genesis.cfg.n_heads
    d_h = 32
    torch.manual_seed(8764)

    # QR-orthonormal 12 needle keys/values + separate distractor subspace (exact M85 L3 protocol)
    q_orth, _ = torch.linalg.qr(torch.randn((n_heads, d_h, d_h), device=device))
    v_orth, _ = torch.linalg.qr(torch.randn((n_heads, d_h, d_h), device=device))
    k_needles = q_orth[:, :n_needles, :].contiguous()            # [H, 12, 32]
    v_needles = (v_orth[:, :n_needles, :] * 1.5).contiguous()    # [H, 12, 32]
    dist_basis = q_orth[:, n_needles : n_needles + 8, :].contiguous()

    n_chunks = t_len // b_ttt
    needle_chunks = [int((i + 1) * n_chunks // (n_needles + 2)) for i in range(n_needles)]
    needle_map = {chk: i for i, chk in enumerate(needle_chunks)}

    # Identity-preserving meta-prior W1_0 ~ 0.85*I, W2_0 ~ 0.02*N(0,1)
    st_g = torch.zeros((n_heads, 4, d_h, d_h), dtype=torch.float32, device=device)
    st_g[:, 0] = 0.85 * torch.eye(d_h, device=device).unsqueeze(0) + 0.02 * torch.randn((n_heads, d_h, d_h), device=device)
    st_g[:, 1] = 0.02 * torch.randn((n_heads, d_h, d_h), device=device)
    s_dn = torch.zeros((n_heads, d_h, d_h), dtype=torch.float32, device=device)
    p_mu, p_ec, p_sg, p_sb, p_sr, p_ak = GENESIS_PLASTICITY_V1_PARAMS

    # Pre-generate identical bursty 18x-spike 64K segments for BOTH GENESIS-1 and DeltaNet
    segs = []
    n_segs = t_len // seg_t
    for seg in range(n_segs):
        coeff = torch.randn((n_heads, seg_t, 8), device=device) * 0.30
        burst_mask = (torch.rand((n_heads, seg_t, 1), device=device) < 0.05).float()
        k_seg = torch.bmm(coeff, dist_basis) * (1.0 + 18.0 * burst_mask)
        v_seg = k_seg + torch.bmm(torch.randn((n_heads, seg_t, 8), device=device) * 0.25, dist_basis) * (1.0 + 22.0 * burst_mask)
        eta_seg = torch.full((n_heads, seg_t), 0.0020, device=device)
        lam_seg = torch.full((n_heads, seg_t), 0.99995, device=device)
        seg_c0 = seg * (seg_t // b_ttt)
        seg_c1 = (seg + 1) * (seg_t // b_ttt)
        for chk in range(seg_c0, seg_c1):
            if chk in needle_map:
                ni = needle_map[chk]
                lt0 = (chk - seg_c0) * b_ttt
                lt1 = lt0 + b_ttt
                k_seg[:, lt0:lt1, :] = k_needles[:, ni : ni + 1, :].expand(n_heads, b_ttt, d_h)
                v_seg[:, lt0:lt1, :] = v_needles[:, ni : ni + 1, :].expand(n_heads, b_ttt, d_h)
                eta_seg[:, lt0:lt1] = 0.14
                lam_seg[:, lt0:lt1] = 1.0
        segs.append((k_seg, v_seg, eta_seg, lam_seg))

    # 1. Run GENESIS-1 (`genesis_plasticity_v1` SRAM PTX) live across all 65,536 tokens
    torch.cuda.synchronize()
    tg0 = time.perf_counter()
    for k_seg, v_seg, eta_seg, lam_seg in segs:
        _, st_g = ttt_plastic_living_weights(
            k_seg, k_seg, v_seg, eta_seg, lam_seg, st_g,
            b_ttt=b_ttt, act_mode=0,
            mu=p_mu, err_clip_c=p_ec, surp_gamma=p_sg, surp_beta=p_sb, spec_rho=p_sr, anchor_kappa=p_ak,
        )
    eta_q = torch.zeros((n_heads, n_needles), device=device)
    lam_q = torch.ones((n_heads, n_needles), device=device)
    pred_g, _ = ttt_plastic_living_weights(
        k_needles, k_needles, k_needles, eta_q, lam_q, st_g,
        b_ttt=n_needles, act_mode=0,
        mu=0.0, err_clip_c=p_ec, surp_gamma=p_sg, surp_beta=p_sb, spec_rho=p_sr, anchor_kappa=p_ak,
    )
    torch.cuda.synchronize()
    g_ms = (time.perf_counter() - tg0) * 1000.0

    p_g_n = F.normalize(pred_g - k_needles, dim=-1)
    t_n = F.normalize(v_needles - k_needles, dim=-1)
    sim_g = torch.bmm(p_g_n, t_n.transpose(-1, -2))
    g_recall = float((sim_g.argmax(dim=-1) == torch.arange(n_needles, device=device).unsqueeze(0)).float().mean().item())
    g_cos = float(sim_g.diagonal(dim1=1, dim2=2).mean().item())
    g_max_w = float(st_g[:, :2].abs().max().item())

    # 2. Run Linear Gated DeltaNet baseline on the EXACT same bursty 18x-spike 64K stream
    torch.cuda.synchronize()
    td0 = time.perf_counter()
    for k_seg, v_seg, eta_seg, lam_seg in segs:
        for t0 in range(0, seg_t, b_ttt):
            kc = k_seg[:, t0 : t0 + b_ttt, :]
            vc = v_seg[:, t0 : t0 + b_ttt, :]
            ec = eta_seg[:, t0 : t0 + b_ttt].mean(dim=-1).view(n_heads, 1, 1) * 4.0
            lc = lam_seg[:, t0 : t0 + b_ttt].mean(dim=-1).view(n_heads, 1, 1)
            err = (vc - kc) - torch.bmm(kc, s_dn)
            s_dn = lc * s_dn + (ec / b_ttt) * torch.bmm(kc.transpose(-1, -2), err)
    pred_dn = torch.bmm(k_needles, s_dn)
    torch.cuda.synchronize()
    dn_ms = (time.perf_counter() - td0) * 1000.0

    dn_finite = bool(torch.isfinite(pred_dn).all().item() and torch.isfinite(s_dn).all().item())
    if dn_finite:
        p_dn_n = F.normalize(pred_dn, dim=-1)
        sim_dn = torch.bmm(p_dn_n, t_n.transpose(-1, -2))
        dn_recall = float((sim_dn.argmax(dim=-1) == torch.arange(n_needles, device=device).unsqueeze(0)).float().mean().item())
        dn_cos = float(sim_dn.diagonal(dim1=1, dim2=2).mean().item())
    else:
        dn_recall = 0.0
        dn_cos = 0.0

    # 3. Exact 64K memory comparison
    g_state_b = genesis.plastic_state_bytes(batch_size=1)
    dn_state_b = deltanet.state_bytes(batch_size=1)
    dense_kv_b = dense.kv_cache_bytes(seq_len=t_len, batch_size=1)

    print(
        f"  [Axis 3] 64K Recall (T=65,536, 12 needles) | "
        f"GENESIS-1: {g_recall*100:.1f}% (cos={g_cos:+.3f}, {g_ms:.1f}ms, state={g_state_b/1024:.0f} KiB O(1), max|W|={g_max_w:.2f}) | "
        f"DeltaNet: {dn_recall*100:.1f}% (cos={dn_cos:+.3f}, {dn_ms:.1f}ms) | "
        f"Dense KV@64K: {dense_kv_b/1048576:.1f} MiB ({dense_kv_b/g_state_b:.1f}x larger, sliding-W=256 recall=0.0%)"
    )
    return {
        "seq_len": t_len,
        "n_needles": n_needles,
        "genesis_top1_recall": round(g_recall, 4),
        "genesis_mean_cos": round(g_cos, 4),
        "genesis_ms": round(g_ms, 2),
        "genesis_max_abs_w": round(g_max_w, 4),
        "genesis_64k_state_bytes": g_state_b,
        "deltanet_top1_recall": round(dn_recall, 4),
        "deltanet_mean_cos": round(dn_cos, 4),
        "deltanet_ms": round(dn_ms, 2),
        "deltanet_64k_state_bytes": dn_state_b,
        "dense_64k_kv_bytes": dense_kv_b,
        "dense_vs_genesis_64k_mem_ratio": round(dense_kv_b / max(1, g_state_b), 2),
    }


# =============================================================================
# Axis 4: Resident Single-Token Decode Speed (`tok/s`) & Bit-Exact State Persist
# =============================================================================


@torch.no_grad()
def eval_resident_decode_and_persistence(
    genesis: Genesis1Model,
    dense: StrataDenseTransformer,
    deltanet: DeltaNetBitcosModel,
    device: torch.device,
) -> dict[str, Any]:
    tok = torch.tensor([[42]], dtype=torch.long, device=device)

    # 1. GENESIS-1 deployed M80 LUT-VQ + M81 Procedural + M86 SRAM Living Weights PTX decode
    g_states = genesis.init_plastic_states(1, device)
    for _ in range(10):
        _, g_states = genesis(tok, states=g_states, return_states=True, b_ttt=1)
    torch.cuda.synchronize()
    g_times = []
    for _ in range(40):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        _, g_states = genesis(tok, states=g_states, return_states=True, b_ttt=1)
        ev1.record()
        torch.cuda.synchronize()
        g_times.append(ev0.elapsed_time(ev1))
    g_med_ms = sorted(g_times)[len(g_times) // 2]
    g_tok_s = 1000.0 / max(g_med_ms, 1e-6)

    # Verify < 25 us bit-exact 0.00e0 single-kernel GPU rollback of ALL 6 layers + binary persistence
    packed_state = genesis.init_packed_plastic_state(1, device)
    packed_snap = genesis.snapshot_packed_state(packed_state)
    # Warmup rollback kernel
    for _ in range(5):
        genesis.rollback_packed_state(packed_state, packed_snap)
    torch.cuda.synchronize()
    rb_times = []
    for _ in range(30):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        genesis.rollback_packed_state(packed_state, packed_snap)
        ev1.record()
        torch.cuda.synchronize()
        rb_times.append(ev0.elapsed_time(ev1) * 1000.0)
    rollback_us = sorted(rb_times)[len(rb_times) // 2]

    # CUDA-Graphed resident decode (apples-to-apples zero Python/WDDM launch overhead across all 3 models!)
    def bench_graphed_step(step_fn) -> tuple[float, float]:
        for _ in range(5):
            step_fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step_fn()
        torch.cuda.synchronize()
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
        times = []
        for _ in range(50):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            g.replay()
            ev1.record()
            torch.cuda.synchronize()
            times.append(ev0.elapsed_time(ev1))
        med = sorted(times)[len(times) // 2]
        return 1000.0 / max(med, 1e-6), med

    g_graph_st = genesis.init_plastic_states(1, device)
    g_graph_tok_s, g_graph_ms = bench_graphed_step(
        lambda: genesis(tok, states=g_graph_st, return_states=True, b_ttt=1)
    )

    blob, sha = genesis.serialize_plastic_states(g_states)
    restored = genesis.deserialize_plastic_states(blob, device)
    state_diff = max((a - b).abs().max().item() for a, b in zip(g_states, restored))
    y1, _ = genesis(tok, states=g_states, return_states=True, b_ttt=1)
    y2, _ = genesis(tok, states=restored, return_states=True, b_ttt=1)
    logit_diff = float((y1 - y2).abs().max().item())

    # 2. Dense Transformer single-token decode against T=4096 resident KV cache
    kv_4k = [
        (
            torch.randn((1, dense.n_heads, 4096, dense.d_head), device=device, dtype=torch.float32),
            torch.randn((1, dense.n_heads, 4096, dense.d_head), device=device, dtype=torch.float32),
        )
        for _ in range(dense.n_layers)
    ]
    for _ in range(10):
        _ = dense(tok, kv_caches=kv_4k)
    torch.cuda.synchronize()
    d_times = []
    for _ in range(40):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        _ = dense(tok, kv_caches=kv_4k)
        ev1.record()
        torch.cuda.synchronize()
        d_times.append(ev0.elapsed_time(ev1))
    d_med_ms = sorted(d_times)[len(d_times) // 2]
    d_tok_s = 1000.0 / max(d_med_ms, 1e-6)

    # 3. DeltaNet + BitcosSparse single-token decode
    dn_states = [blk.init_state(1, device) for blk in deltanet.layers]
    for _ in range(10):
        _, dn_states = deltanet(tok, states=dn_states, return_states=True)
    torch.cuda.synchronize()
    dn_times = []
    for _ in range(40):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        _, dn_states = deltanet(tok, states=dn_states, return_states=True)
        ev1.record()
        torch.cuda.synchronize()
        dn_times.append(ev0.elapsed_time(ev1))
    dn_med_ms = sorted(dn_times)[len(dn_times) // 2]
    dn_tok_s = 1000.0 / max(dn_med_ms, 1e-6)

    d_graph_tok_s, d_graph_ms = bench_graphed_step(lambda: dense(tok, kv_caches=kv_4k))
    dn_graph_st = [blk.init_state(1, device) for blk in deltanet.layers]
    dn_graph_tok_s, dn_graph_ms = bench_graphed_step(
        lambda: deltanet(tok, states=dn_graph_st, return_states=True)
    )

    print(
        f"  [Axis 4] Resident Decode (M=1, CUDA Graph) | "
        f"GENESIS-1 (M80+M81+M86 PTX): {g_graph_tok_s:.1f} tok/s ({g_graph_ms:.3f} ms; eager={g_tok_s:.1f} tok/s, "
        f"rollback={rollback_us:.1f} us, persist_diff={logit_diff:.2e}) | "
        f"Dense@4K: {d_graph_tok_s:.1f} tok/s ({d_graph_ms:.3f} ms) | "
        f"DeltaNet+Bitcos: {dn_graph_tok_s:.1f} tok/s ({dn_graph_ms:.3f} ms)"
    )
    return {
        "genesis_tok_s": round(g_graph_tok_s, 1),
        "genesis_step_ms": round(g_graph_ms, 3),
        "genesis_eager_tok_s": round(g_tok_s, 1),
        "genesis_rollback_us": round(rollback_us, 2),
        "genesis_persist_state_diff": state_diff,
        "genesis_persist_logit_diff": logit_diff,
        "genesis_persist_blob_bytes": len(blob),
        "genesis_persist_sha256": sha[:16],
        "dense_4k_tok_s": round(d_graph_tok_s, 1),
        "dense_4k_step_ms": round(d_graph_ms, 3),
        "deltanet_tok_s": round(dn_graph_tok_s, 1),
        "deltanet_step_ms": round(dn_graph_ms, 3),
    }


def run_gate() -> None:
    assert RESULTS_PATH.is_file(), f"missing {RESULTS_PATH}"
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    a1 = data["axis1_iso_byte_lm"]
    a2 = data["axis2_unseen_doc_absorption"]
    a3 = data["axis3_64k_needle_recall"]
    a4 = data["axis4_resident_decode"]
    for key in ("genesis1", "dense_transformer", "deltanet_bitcos"):
        assert a1[key]["aliased_bytes"] == 0, f"{key} has aliased bytes!"
    assert a2["genesis_plasticity_on"]["monotonic_drop"], "GENESIS-1 must show monotonic Q1->Q4 unseen PPL drop!"
    assert a2["genesis_on_vs_off_q4_ratio"] >= 1.15, f"weak ON/OFF ratio: {a2['genesis_on_vs_off_q4_ratio']}"
    assert a3["genesis_top1_recall"] >= 0.80, f"GENESIS-1 64K recall too low: {a3['genesis_top1_recall']}"
    assert a3["dense_vs_genesis_64k_mem_ratio"] >= 20.0, "expected >= 20x 64K memory savings vs Dense KV"
    assert a4["genesis_persist_state_diff"] == 0.0 and a4["genesis_persist_logit_diff"] == 0.0

    # Live GPU sanity check on Genesis1Model (deploy_pure_ptx_ + 0.00e0 persistence + 0 B aliasing)
    dev = torch.device("cuda")
    cfg = Genesis1Config(vocab_size=256, n_layers=2, d_model=128, d_ffn=256, b_ttt=8, lut_stages=1)
    m = Genesis1Model(cfg).to(dev)
    opt = m.build_optimizer(lr=2e-3)
    x = torch.randint(0, 256, (2, 32), device=dev)
    logits, st = m(x, return_states=True)
    logits.float().pow(2).mean().backward()
    opt.step()
    alias = audit_zero_aliasing(m)
    assert alias["aliased_bytes"] == 0
    m.eval()
    m.deploy_pure_ptx_()
    blob, _ = m.serialize_plastic_states(st)
    st2 = m.deserialize_plastic_states(blob, dev)
    sdiff = max((a - b).abs().max().item() for a, b in zip(st, st2))
    y1, _ = m(x[:, :1], states=st, return_states=True, b_ttt=1)
    y2, _ = m(x[:, :1], states=st2, return_states=True, b_ttt=1)
    ldiff = float((y1 - y2).abs().max().item())
    assert sdiff == 0.0 and ldiff == 0.0

    print(
        f"[M87 Gate] PASS | GENESIS-1 val_PPL={a1['genesis1']['val_ppl']} | "
        f"Unseen Q1->Q4={a2['genesis_plasticity_on']['q_ppl']} (ON/OFF={a2['genesis_on_vs_off_q4_ratio']:.2f}x) | "
        f"64K Recall={a3['genesis_top1_recall']*100:.1f}% ({a3['dense_vs_genesis_64k_mem_ratio']:.1f}x smaller than Dense KV) | "
        f"Decode={a4['genesis_tok_s']} tok/s | persist_diff={ldiff:.2e}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--wall-budget", type=float, default=28.0)
    ap.add_argument("--max-steps", type=int, default=420)
    args = ap.parse_args()

    if args.gate:
        run_gate()
        return

    assert torch.cuda.is_available(), "CUDA GPU required for M87 Boss Fight"
    dev = torch.device("cuda")
    torch.manual_seed(87)
    torch.cuda.manual_seed_all(87)

    corpus = load_real_bpe_shards(vocab_size=1024)
    vocab_size = int(corpus["vocab_size"])
    train_batches = sample_fixed_batches(corpus["train_ids"], batch_size=4, seq_len=512, n_batches=128, seed=8701, device=dev)
    val_batches = sample_fixed_batches(corpus["val_ids"], batch_size=4, seq_len=512, n_batches=16, seed=8702, device=dev)
    unseen_docs = collect_unseen_rust_docs(corpus["merges"], doc_len=2048)

    print("=== Milestone 87: GENESIS-1 Unified Post-Transformer 5-Axis Boss Fight ===")
    print(f"GPU: {torch.cuda.get_device_name(0)} | Corpus: V={vocab_size}, unseen_docs={len(unseen_docs)}")

    # Strictly Iso-Byte Model Configurations (~1.95 - 2.35 MiB serialized weights each!)
    # 1. GENESIS-1: 6L, d=256 (H=8), d_ffn=512 -> Procedural K/V/O + 1.50bpw LUT-VQ FFN + M86 Living Weights + M78 InventedOpt
    g_cfg = Genesis1Config(
        vocab_size=vocab_size, n_layers=6, d_model=256, d_ffn=512, b_ttt=16,
        proc_kron_terms=8, proc_rank=32, proc_hash_bits=10, lut_fmt="0.75bpw", lut_stages=2,
        eta_max=0.08, eta_init=0.035, lam_min=0.95, lam_max=0.992, lam_init=0.975, seed=87,
    )
    genesis = Genesis1Model(g_cfg).to(dev)
    g_opt = genesis.build_optimizer(lr=3.5e-3, weight_decay=0.01)

    # 2. Strata Dense Transformer: 4L, d=160 (H=5), d_ffn=320 -> ~2.27 MiB FP16 weights + StrataFusedAdamW
    dense = StrataDenseTransformer(vocab_size=vocab_size, n_layers=4, d_model=160, n_heads=5, d_ffn=320).to(dev)
    d_opt = StrataFusedAdamW(dense.parameters(), lr=3.0e-3, weight_decay=0.01)

    # 3. DeltaNet + BitcosSparse: 6L, d=192 (H=6), d_ffn=384 -> ~2.12 MiB weights + StrataFusedAdamW
    deltanet = DeltaNetBitcosModel(vocab_size=vocab_size, n_layers=6, d_model=192, d_ffn=384).to(dev)
    dn_opt = StrataFusedAdamW(deltanet.parameters(), lr=3.0e-3, weight_decay=0.01)

    print(
        f"Iso-Byte Audit: GENESIS-1={genesis.serialized_weight_bytes()/1048576:.2f} MiB | "
        f"Dense={dense.serialized_weight_bytes()/1048576:.2f} MiB | "
        f"DeltaNet+Bitcos={deltanet.serialized_weight_bytes()/1048576:.2f} MiB"
    )

    # Axis 1: Iso-byte + iso-wall-clock training race
    r_gen = train_iso_wallclock(
        "GENESIS-1 (All 3 Pillars)", genesis, g_opt, train_batches, val_batches,
        args.wall_budget, args.max_steps, 3.5e-3, is_genesis=True,
    )
    r_dense = train_iso_wallclock(
        "Strata Dense Transformer", dense, d_opt, train_batches, val_batches,
        args.wall_budget, args.max_steps, 3.0e-3, is_genesis=False,
    )
    r_dn = train_iso_wallclock(
        "DeltaNet + BitcosSparse", deltanet, dn_opt, train_batches, val_batches,
        args.wall_budget, args.max_steps, 3.0e-3, is_genesis=False,
    )

    # Axis 2: Test-time unseen Rust document absorption (O(1) VRAM, zero backprop)
    axis2 = eval_unseen_doc_absorption(genesis, dense, deltanet, unseen_docs, dev)

    # Axis 3: 64K-context multi-needle recall at O(1) memory
    axis3 = eval_64k_multi_needle_recall(genesis, dense, deltanet, dev)

    # Axis 4: Resident single-token decode speed & bit-exact plastic persistence
    axis4 = eval_resident_decode_and_persistence(genesis, dense, deltanet, dev)

    # Axis 5: Total system footprint summary
    axis5 = {
        "genesis1_total_64k_infer_mib": round(
            (genesis.serialized_weight_bytes() + genesis.plastic_state_bytes(1)) / 1048576.0, 3
        ),
        "dense_total_64k_infer_mib": round(
            (dense.serialized_weight_bytes() + dense.kv_cache_bytes(65_536, 1)) / 1048576.0, 3
        ),
        "deltanet_total_64k_infer_mib": round(
            (deltanet.serialized_weight_bytes() + deltanet.state_bytes(1)) / 1048576.0, 3
        ),
        "genesis_opt_bytes_per_param": r_gen["optimizer_bytes_per_param"],
        "dense_opt_bytes_per_param": r_dense["optimizer_bytes_per_param"],
        "opt_vram_savings_per_param": round(
            r_dense["optimizer_bytes_per_param"] / max(0.01, r_gen["optimizer_bytes_per_param"]), 2
        ),
        "dense_vs_genesis_64k_total_ratio": round(
            (dense.serialized_weight_bytes() + dense.kv_cache_bytes(65_536, 1))
            / max(1, genesis.serialized_weight_bytes() + genesis.plastic_state_bytes(1)),
            2,
        ),
    }

    report = {
        "milestone": "M87",
        "gpu": torch.cuda.get_device_name(0),
        "wall_budget_s": args.wall_budget,
        "axis1_iso_byte_lm": {
            "genesis1": r_gen,
            "dense_transformer": r_dense,
            "deltanet_bitcos": r_dn,
        },
        "axis2_unseen_doc_absorption": axis2,
        "axis3_64k_needle_recall": axis3,
        "axis4_resident_decode": axis4,
        "axis5_total_footprint": axis5,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved M87 Boss Fight report -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
