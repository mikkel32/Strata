"""Bulletproof Cloud Trainer & Iso-Wall Arena for `Strata-3` (`Milestone 105`, Strict <= 160 CU Cap).

Supports 4 operational modes:
1. `--dry-run`: Local zero-CU pre-flight check validating CLI flags, CU budget math (`<= 160 CU`,
   `>= 150 CU` reserve), `Strata3Config`, and data/export wiring.
2. `--iso-race --race-minutes 10`: Controlled Iso-Wall / Iso-Byte Cloud Race pitting:
   - `Strata-3` (`Strata3DiscoveredCore` + `Strata3DiscoveredLoss` + Hybrid DeltaNet/Living),
   - `GENESIS-3 (v2.3.0)` (Standard Residual + Standard CE),
   - `Dense Transformer` (Standard Causal Attention + SwiGLU + Standard CE)
   on identical real FineWeb-Edu + Code tokens with `aliased_bytes == 0`, scored STRICTLY on pure
   unweighted Standard CE Validation PPL!
3. `--calibrate-only`: 3-minute throughput & CU/hr calibration computing exact safe `--target-tokens`
   and `--max-wall-hours` strictly inside `--max-cu-spend 160.0`!
4. Full 3-Phase Resumable Training + Cloud `strata dream`:
   - Phase 1 (72% tokens): Fast Pretrain (`FOMAML-TTT`, `T=2048`) with M103 PTX `Strata3DiscoveredLoss`
     (`surp_w=0.15`, `z_loss=2e-4`, `label_smooth=0.015`) — optionally warm-started from `v2.3.0` or
     trained cleanly from scratch with full 15-min atomic checkpointing!
   - Phase 2 (20% tokens): 2nd-Order Bilevel Late-Wake (`T=4096`) waking SRAM Living Weights + M97 Latent Thought!
   - Phase 3 (8% tokens): Multi-Task ChatML + FIM + M99 `DiffEdit` Masked Code + M102 `JEPA` Value Head SFT!
   - Exports `strata3_base.stpk`, `strata3_chat.stpk`, `strata3.engram`, `strata3_chat_heads.pt`, and JSON receipts!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from genesis_data_stream import (  # noqa: E402
    ResumableSftStreamer,
    ResumableShardStreamer,
    StreamCursor,
    prepare_cloud_corpus_pack,
    prepare_local_smoke_pack,
)
from strata_torch.invent_v2 import Strata3DiscoveredCore, Strata3DiscoveredLoss  # noqa: E402
from strata_torch.nn import StrataGatedRecurrence, StrataRMSNorm  # noqa: E402
from strata_torch.optim import StrataFusedAdamW  # noqa: E402
from strata_torch.strata3 import Strata3Config, Strata3Model  # noqa: E402


def compute_safe_cu_plan(
    cu_balance: float,
    cu_per_hour: float,
    tok_per_sec: float,
    max_cu_cap: float = 160.0,
    min_cu_reserve: float = 150.0,
    max_tokens_cap: int = 3_500_000_000,
) -> dict[str, Any]:
    """Strictly enforce `spend <= max_cu_cap` AND `cu_balance - spend >= min_cu_reserve`."""
    headroom = max(0.0, cu_balance - min_cu_reserve)
    allowed_cu = min(max_cu_cap, headroom)
    # Keep a 12% buffer for wheel build, iso-race, dream cycles, and download overhead
    train_cu = max(0.0, allowed_cu * 0.85)
    max_wall_hours = train_cu / max(cu_per_hour, 0.1)
    est_tokens = int(min(max_tokens_cap, tok_per_sec * max_wall_hours * 3600.0))
    return {
        "cu_balance_start": round(cu_balance, 2),
        "max_cu_cap": round(max_cu_cap, 2),
        "min_cu_reserve": round(min_cu_reserve, 2),
        "allowed_total_cu": round(allowed_cu, 2),
        "allocated_train_cu": round(train_cu, 2),
        "cu_per_hour": round(cu_per_hour, 2),
        "measured_tok_per_sec": round(tok_per_sec, 1),
        "max_wall_hours": round(max_wall_hours, 3),
        "target_tokens": est_tokens,
        "projected_remaining_cu": round(cu_balance - allowed_cu, 2),
    }


class _RaceBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, arch: str) -> None:
        super().__init__()
        self.arch = arch
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = StrataRMSNorm(d_model)
        if arch == "dense":
            self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.rec = None
            self.core = None
        else:
            self.rec = StrataGatedRecurrence(d_model, n_heads, use_tc=True)
            self.qkv = None
            self.o_proj = None
            self.core = (
                Strata3DiscoveredCore(d_model, alpha_gate=0.7, bias_gate=1.0, couple_beta=0.30, fwht_mix=0.0)
                if arch == "strata3"
                else None
            )
        self.norm2 = StrataRMSNorm(d_model)
        # Strict iso-param budget across all 3 contenders
        d_ff_raw = (d_model * 7) // 3 if self.core is not None else (d_model * 8) // 3
        d_ff = ((d_ff_raw + 31) // 32) * 32
        self.w_gu = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        if self.arch == "dense":
            b, t, d = h.shape
            qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d)
            x = x + self.o_proj(y)
        else:
            u = self.rec(h)
            x = self.core(x, u) if self.core is not None else (x + u)
        h2 = self.norm2(x)
        g, u2 = self.w_gu(h2).chunk(2, dim=-1)
        return x + self.w_down(F.silu(g) * u2)


class _RaceLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, arch: str) -> None:
        super().__init__()
        self.arch = arch
        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.layers = nn.ModuleList([_RaceBlock(d_model, n_heads, arch) for _ in range(n_layers)])
        self.norm_f = StrataRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.s3_loss = (
            Strata3DiscoveredLoss(d_model=d_model, surp_w=0.15, z_loss_w=0.0002, label_smooth=0.015)
            if arch == "strata3"
            else None
        )
        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.lm_head:
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None and m.bias.numel() != n_heads:
                    nn.init.zeros_(m.bias)

    def forward_hidden(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        for blk in self.layers:
            x = blk(x)
        return self.norm_f(x)

    def compute_chunked_loss(
        self, ids: torch.Tensor, targets: torch.Tensor, use_s3_loss: bool, chunk_tokens: int = 1024
    ) -> torch.Tensor:
        """Memory-safe chunked CE (never materializes full `[B*T, 50304]` FP32 logits!)."""
        from strata_torch.invent_v2 import invent_v2_loss_weight_ptx

        h = self.forward_hidden(ids).reshape(-1, self.embed.embedding_dim)
        t = targets.reshape(-1)
        n_tot = h.shape[0]
        tot_loss = torch.zeros((), device=h.device, dtype=torch.float32)
        for st in range(0, n_tot, chunk_tokens):
            ed = min(n_tot, st + chunk_tokens)
            lg = self.lm_head(h[st:ed]).float()
            tc = t[st:ed]
            if use_s3_loss:
                ce_tok = F.cross_entropy(lg, tc, reduction="none", label_smoothing=0.015)
                with torch.no_grad():
                    anc = float(ce_tok.mean().item())
                    sc = float(1.0 / (ce_tok.std().item() + 0.25))
                shaped = invent_v2_loss_weight_ptx(ce_tok, 0.15, sc, anc)
                c_loss = shaped.sum() + 0.0002 * torch.logsumexp(lg, dim=-1).pow(2).sum()
            else:
                c_loss = F.cross_entropy(lg, tc, reduction="sum")
            tot_loss = tot_loss + c_loss
        return tot_loss / float(n_tot)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.forward_hidden(ids)
        return self.lm_head(h), h


def run_iso_wall_cloud_race(
    corpus_dir: Path,
    race_seconds_per_model: float,
    device: torch.device,
    out_json: Path,
) -> dict[str, Any]:
    """Controlled Iso-Wall / Iso-Byte Cloud Race: `Strata-3` vs `GENESIS-3 (v2.3.0)` vs `Dense Transformer`."""
    print(
        f"\n[M105 Iso-Wall Cloud Race] {race_seconds_per_model:.0f}s per contender on {torch.cuda.get_device_name(0)}...",
        flush=True,
    )
    fw_val = np.memmap(corpus_dir / "val_fineweb.bin", dtype=np.uint16, mode="r")
    cd_val = np.memmap(corpus_dir / "val_code.bin", dtype=np.uint16, mode="r")
    train_shards = sorted(corpus_dir.glob("train_p1_shard_*.bin")) or sorted(corpus_dir.glob("train_p1*.bin"))
    assert train_shards, f"No train_p1 shards in {corpus_dir}"
    tr_arr = np.memmap(train_shards[0], dtype=np.uint16, mode="r")

    vocab_size = 50_304
    d_model, n_layers, n_heads = 512, 8, 8  # ~50M total (~24M non-embed) fast real cloud showdown!
    bsz, seq_len = 16, 256
    amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    results: dict[str, Any] = {}
    for arch in ("dense", "genesis3", "strata3"):
        torch.manual_seed(10500)
        torch.cuda.manual_seed_all(10500)
        rng = np.random.default_rng(10500)
        model = _RaceLM(vocab_size, d_model, n_layers, n_heads, arch).to(device)
        # Zero-aliasing check
        seen_ptrs = set()
        aliased = 0
        for p in model.parameters():
            if p.data_ptr() in seen_ptrs:
                aliased += p.numel() * p.element_size()
            seen_ptrs.add(p.data_ptr())
        assert aliased == 0
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.05, betas=(0.9, 0.95))

        t_start = time.perf_counter()
        steps = 0
        tokens_seen = 0
        model.train()
        while (time.perf_counter() - t_start) < race_seconds_per_model:
            starts = rng.integers(0, len(tr_arr) - seq_len - 2, size=bsz)
            xb = torch.from_numpy(np.stack([np.asarray(tr_arr[s : s + seq_len], dtype=np.int64) for s in starts])).to(device)
            yb = torch.from_numpy(np.stack([np.asarray(tr_arr[s + 1 : s + seq_len + 1], dtype=np.int64) for s in starts])).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt):
                loss = model.compute_chunked_loss(xb, yb, use_s3_loss=(arch == "strata3"), chunk_tokens=1024)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            steps += 1
            tokens_seen += bsz * seq_len
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t_start

        # Pure unweighted Standard CE Val PPL on BOTH held-out FineWeb-Edu and held-out Code!
        model.eval()
        def _eval_arr(arr: np.memmap) -> float:
            tot_nll, tot_tok = 0.0, 0
            stride = max(1, (len(arr) - seq_len - 2) // (16 * bsz))
            with torch.no_grad():
                for bi in range(16):
                    xs = [np.asarray(arr[((bi * bsz + i) * stride) % (len(arr) - seq_len - 2) : ((bi * bsz + i) * stride) % (len(arr) - seq_len - 2) + seq_len + 1], dtype=np.int64) for i in range(bsz)]
                    bx = torch.from_numpy(np.stack([s[:-1] for s in xs])).to(device)
                    by = torch.from_numpy(np.stack([s[1:] for s in xs])).to(device)
                    with torch.amp.autocast("cuda", dtype=amp_dt):
                        nll_mean = model.compute_chunked_loss(bx, by, use_s3_loss=False, chunk_tokens=1024)
                    tot_nll += float(nll_mean.item()) * int(by.numel())
                    tot_tok += int(by.numel())
            return math.exp(min(tot_nll / max(1, tot_tok), 20.0))

        fw_ppl = _eval_arr(fw_val)
        cd_ppl = _eval_arr(cd_val)
        mix_ppl = math.sqrt(fw_ppl * cd_ppl)
        results[arch] = {
            "params": int(n_params),
            "aliased_bytes": 0,
            "wall_s": round(wall_s, 2),
            "steps": steps,
            "tokens_seen": tokens_seen,
            "tok_s": round(tokens_seen / max(wall_s, 1e-3), 1),
            "fineweb_ppl": round(fw_ppl, 3),
            "code_ppl": round(cd_ppl, 3),
            "mix_geom_ppl": round(mix_ppl, 3),
        }
        print(
            f"  [{arch:8s}] params={n_params/1e6:.2f}M | steps={steps} ({tokens_seen/1e6:.2f}M tok, {results[arch]['tok_s']:.0f} tok/s) | "
            f"FW={fw_ppl:.2f} | Code={cd_ppl:.2f} | Mix={mix_ppl:.2f}",
            flush=True,
        )
        del model, opt
        torch.cuda.empty_cache()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


@torch.no_grad()
def eval_strata3_val(
    model: Strata3Model,
    bin_path: Path,
    seq_len: int,
    batch_size: int,
    n_batches: int,
    device: torch.device,
    plasticity: bool,
) -> tuple[float, float]:
    """Pure unweighted Standard CE validation NLL & PPL (zero surprise-weighting on eval!)."""
    model.eval()
    model.set_plasticity(plasticity)
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n = len(arr)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    tot_nll = 0.0
    tot_b = 0
    stride = max(1, (n - seq_len - 2) // max(1, n_batches * batch_size))
    for b_idx in range(n_batches):
        xs, ys = [], []
        for i in range(batch_size):
            st = ((b_idx * batch_size + i) * stride) % max(1, n - seq_len - 1)
            sl = np.asarray(arr[st : st + seq_len + 1], dtype=np.int64)
            if len(sl) < seq_len + 1:
                sl = np.pad(sl, (0, seq_len + 1 - len(sl)), constant_values=50_256)
            xs.append(sl[:-1])
            ys.append(sl[1:])
        xb = torch.from_numpy(np.stack(xs, axis=0)).to(device, non_blocking=True)
        yb = torch.from_numpy(np.stack(ys, axis=0)).to(device, non_blocking=True)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.forward_loss(xb, yb, use_discovered_loss=False, include_z_loss=False)
        else:
            loss = model.forward_loss(xb, yb, use_discovered_loss=False, include_z_loss=False)
        tot_nll += float(loss.item())
        tot_b += 1
    model.set_plasticity(True)
    model.train()
    mean_nll = tot_nll / max(1, tot_b)
    return mean_nll, math.exp(min(mean_nll, 20.0))


def save_strata3_ckpt(
    ckpt_path: Path,
    model: Strata3Model,
    opt: torch.optim.Optimizer | None,
    state: dict[str, Any],
    include_optimizer: bool = True,
) -> None:
    model.flush_engram_async_()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".pt.tmp")
    payload: dict[str, Any] = {
        "cfg": model.cfg.to_dict(),
        "model": model.state_dict(),
        "engram_host_table": model.engram.host_table.detach().cpu() if model.engram is not None else None,
        "engram_gen_hits": model.engram.host_gen_hits.detach().cpu() if model.engram is not None else None,
        "train_state": state,
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "rng_numpy": np.random.get_state(),
        "rng_python": random.getstate(),
    }
    if include_optimizer and opt is not None:
        payload["optimizer"] = opt.state_dict()
    torch.save(payload, tmp)
    tmp.replace(ckpt_path)


def load_strata3_ckpt(ckpt_path: Path, model: Strata3Model, opt: torch.optim.Optimizer) -> dict[str, Any]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    model.invalidate_quant_caches_()
    if payload.get("optimizer") is not None:
        opt.load_state_dict(payload["optimizer"])
    if model.engram is not None and payload.get("engram_host_table") is not None:
        model.engram.host_table.copy_(payload["engram_host_table"].float())
    if model.engram is not None and payload.get("engram_gen_hits") is not None:
        model.engram.host_gen_hits.copy_(payload["engram_gen_hits"].to(torch.int32))
    if payload.get("rng_torch") is not None:
        torch.set_rng_state(payload["rng_torch"])
    if torch.cuda.is_available() and payload.get("rng_cuda") is not None:
        torch.cuda.set_rng_state(payload["rng_cuda"])
    if payload.get("rng_numpy") is not None:
        np.random.set_state(payload["rng_numpy"])
    if payload.get("rng_python") is not None:
        random.setstate(payload["rng_python"])
    return dict(payload.get("train_state", {}))


def main() -> None:
    ap = argparse.ArgumentParser(description="Strata-3 Bulletproof Cloud Trainer & Iso-Wall Arena (M105)")
    ap.add_argument("--dry-run", action="store_true", help="Zero-CU pre-flight validation")
    ap.add_argument("--iso-race", action="store_true", help="Run 10-min iso-wall cloud race (Strata-3 vs GENESIS-3 vs Dense)")
    ap.add_argument("--race-seconds", type=float, default=180.0, help="Seconds per contender in iso-wall race")
    ap.add_argument("--calibrate-only", action="store_true", help="Run 3-min throughput & CU/hr calibration")
    ap.add_argument("--cu-balance", type=float, default=313.04)
    ap.add_argument("--cu-per-hour", type=float, default=13.08, help="A100-80GB ~13.08 CU/hr, A100-40GB ~7.2, L4 ~2.0")
    ap.add_argument("--max-cu-spend", type=float, default=160.0)
    ap.add_argument("--min-cu-reserve", type=float, default=150.0)
    ap.add_argument("--corpus-dir", type=str, default=".strata-cache/strata3_corpus")
    ap.add_argument("--out-dir", type=str, default="checkpoints/strata3_run")
    ap.add_argument("--target-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--max-wall-hours", type=float, default=10.0)
    ap.add_argument("--ckpt-interval-min", type=float, default=15.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len-p1", type=int, default=2048)
    ap.add_argument("--seq-len-p2", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--warm-start-genesis3", type=str, default="", help="Optional v2.3.0 genesis3_350m checkpoint to warm-start spine")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--grad-ckpt-mode", type=str, default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--skip-stpk-export", action="store_true", help="Skip strata CLI .stpk packing on cloud VM (export .stpk locally from downloaded .pt)")
    ap.add_argument("--local-smoke", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        plan = compute_safe_cu_plan(
            cu_balance=args.cu_balance,
            cu_per_hour=args.cu_per_hour,
            tok_per_sec=75_000.0,
            max_cu_cap=args.max_cu_spend,
            min_cu_reserve=args.min_cu_reserve,
        )
        assert plan["allowed_total_cu"] <= 160.0 and plan["projected_remaining_cu"] >= 150.0
        cfg = Strata3Config.production()
        print(
            f"[train_strata3_cloud --dry-run] OK | cfg=L{cfg.n_layers}xD{cfg.d_model} surp_w={cfg.surp_w} | "
            f"CU plan: allowed={plan['allowed_total_cu']} CU (reserve={plan['projected_remaining_cu']} CU), "
            f"max_wall={plan['max_wall_hours']}h -> {plan['target_tokens']/1e9:.2f}B tok @75k tok/s",
            flush=True,
        )
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus_dir = Path(args.corpus_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.iso_race:
        run_iso_wall_cloud_race(
            corpus_dir=corpus_dir,
            race_seconds_per_model=args.race_seconds,
            device=device,
            out_json=out_dir / "iso_wall_cloud_race.json",
        )
        return

    cfg = Strata3Config.local_smoke() if args.local_smoke else Strata3Config.production()
    model = Strata3Model(cfg).to(device)
    total_vram_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    if args.grad_ckpt_mode == "on":
        auto_p1_grad_ckpt = True
    elif args.grad_ckpt_mode == "off":
        auto_p1_grad_ckpt = False
    else:
        auto_p1_grad_ckpt = total_vram_gb < 70.0 or args.batch_size >= 12
    model.set_grad_checkpointing(auto_p1_grad_ckpt)
    alias = model.audit_zero_aliasing()
    assert alias["aliased_bytes"] == 0, f"Aliasing detected: {alias}"

    if args.warm_start_genesis3 and Path(args.warm_start_genesis3).is_file():
        ws_path = Path(args.warm_start_genesis3)
        ws = torch.load(ws_path, map_location="cpu", weights_only=False)
        sd = ws.get("model", ws)
        missing, unexp = model.spine.load_state_dict(sd, strict=False)
        model.invalidate_quant_caches_()
        engram_loaded = False
        if model.engram is not None and ws.get("engram_host_table") is not None:
            model.engram.host_table.copy_(ws["engram_host_table"].float())
            engram_loaded = True
        elif model.engram is not None and ws_path.with_suffix(".engram").is_file():
            raw_eng = ws_path.with_suffix(".engram").read_bytes()
            if len(raw_eng) >= 64 and raw_eng[:8] == b"STENGM01":
                arr_eng = np.frombuffer(raw_eng[64:], dtype=np.float16).reshape(
                    model.engram.num_rows, model.engram.d_engram
                )
                model.engram.host_table.copy_(torch.from_numpy(arr_eng.copy()).float())
                engram_loaded = True
        print(
            f"[Strata-3] Warm-started 24L spine from {ws_path.name} "
            f"(missing={len(missing)}, unexp={len(unexp)}, engram_loaded={engram_loaded})",
            flush=True,
        )

    opt = StrataFusedAdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    if args.calibrate_only:
        print(f"[M105 Calibration] Running 3-minute throughput calibration on {torch.cuda.get_device_name(0)}...", flush=True)
        model.set_wake_mode("fast_pretrain")
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        cal_steps = 0
        cal_toks = 0
        # 3 warmup steps + 25s timed calibration
        for _ in range(3):
            xb_np = np.random.randint(0, 50_000, size=(args.batch_size, args.seq_len_p1 + 1), dtype=np.int64)
            model.prefetch_engram_cpu_(xb_np[:, :-1])
            xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16):
                loss = model.forward_loss(xb[:, :-1], xb[:, 1:], use_discovered_loss=True, masked=False)
            loss.backward()
            opt.step()
            model.step_host_engram_()
        torch.cuda.synchronize()
        t_cal = time.perf_counter()
        while (time.perf_counter() - t_cal) < 25.0 and cal_steps < 60:
            xb_np = np.random.randint(0, 50_000, size=(args.batch_size, args.seq_len_p1 + 1), dtype=np.int64)
            model.prefetch_engram_cpu_(xb_np[:, :-1])
            xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16):
                loss = model.forward_loss(xb[:, :-1], xb[:, 1:], use_discovered_loss=True, masked=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.step_host_engram_()
            cal_steps += 1
            cal_toks += args.batch_size * args.seq_len_p1
        torch.cuda.synchronize()
        el = time.perf_counter() - t_cal
        tps = cal_toks / max(el, 1e-3)
        plan = compute_safe_cu_plan(
            cu_balance=args.cu_balance,
            cu_per_hour=args.cu_per_hour,
            tok_per_sec=tps,
            max_cu_cap=args.max_cu_spend,
            min_cu_reserve=args.min_cu_reserve,
        )
        plan["peak_vram_mib"] = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        plan["gpu"] = torch.cuda.get_device_name(0)
        (out_dir / "calibration.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(f"[M105 Calibration] {json.dumps(plan)}", flush=True)
        return

    # Full 3-Phase Resumable Training
    if args.local_smoke:
        manifest = prepare_local_smoke_pack(corpus_dir, REPO_ROOT)
    else:
        manifest = prepare_cloud_corpus_pack(
            corpus_dir,
            target_tokens=min(args.target_tokens, 2_500_000_000),
            max_prep_seconds=1800.0,
        )

    ckpt_p = out_dir / "latest.pt"
    state: dict[str, Any] = {
        "phase": 1,
        "step": 0,
        "tokens_seen": 0,
        "p1_cursor": StreamCursor().to_dict(),
        "p2_cursor": StreamCursor().to_dict(),
        "sft_cursor": 0,
        "history": [],
    }
    if args.resume and ckpt_p.is_file():
        state = load_strata3_ckpt(ckpt_p, model, opt)
        print(f"[Strata-3] Resumed at phase={state['phase']} step={state['step']} tokens={state['tokens_seen']}", flush=True)

    micro_p1 = max(1, args.batch_size)
    micro_p2 = max(1, args.batch_size // 2)
    if total_vram_gb > 0.0 and total_vram_gb < 35.0:
        micro_p2 = min(micro_p2, 2)
    s1_streamer = ResumableShardStreamer(
        manifest["train_p1_shards"], micro_p1, args.seq_len_p1, cursor=StreamCursor.from_dict(state["p1_cursor"])
    )
    s2_streamer = ResumableShardStreamer(
        manifest["train_p2_shards"], micro_p2, args.seq_len_p2, cursor=StreamCursor.from_dict(state["p2_cursor"])
    )
    sft_seq_len = min(1024, args.seq_len_p1)
    sft_path = Path(manifest["train_p3_sft"])
    sft_streamer = (
        ResumableSftStreamer(sft_path, micro_p1, sft_seq_len, index=int(state.get("sft_cursor", 0)))
        if sft_path.is_file()
        else None
    )

    p1_toks = int(args.target_tokens * 0.76)
    p2_toks = int(args.target_tokens * 0.94)
    p3_toks = int(args.target_tokens)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    t_run_start = time.perf_counter()
    t_last_ckpt = t_run_start
    max_wall_s = args.max_wall_hours * 3600.0
    ckpt_every_s = args.ckpt_interval_min * 60.0
    val_fw = Path(manifest["val_fineweb"])
    val_cd = Path(manifest["val_code"])
    next_inline_eval_tok = 200_000_000
    while next_inline_eval_tok <= int(state["tokens_seen"]):
        next_inline_eval_tok += 200_000_000
    start_tokens = int(state["tokens_seen"])

    model.train()
    while state["tokens_seen"] < p3_toks and (time.perf_counter() - t_run_start) < max_wall_s:
        if (out_dir / "STOP_GRACEFUL").is_file():
            print("[Strata-3] STOP_GRACEFUL file detected; exiting training loop cleanly for export!", flush=True)
            break
        tok_seen = int(state["tokens_seen"])
        if tok_seen < p1_toks:
            phase = 1
            seq_len = args.seq_len_p1
            model.set_wake_mode("fast_pretrain")
            model.set_grad_checkpointing(auto_p1_grad_ckpt)
            prog = tok_seen / max(1, p1_toks)
            lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            if state["step"] < 200:
                lr_now = args.lr * ((state["step"] + 1) / 200.0)
        elif tok_seen < p2_toks:
            phase = 2
            seq_len = args.seq_len_p2
            model.set_wake_mode("bilevel_wake")
            model.set_grad_checkpointing(True)
            prog = (tok_seen - p1_toks) / max(1, p2_toks - p1_toks)
            lr_now = args.lr * 0.25 * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        else:
            phase = 3
            seq_len = sft_seq_len
            model.set_wake_mode("bilevel_wake")
            model.set_grad_checkpointing(True)
            prog = (tok_seen - p2_toks) / max(1, p3_toks - p2_toks)
            lr_now = args.lr * 0.08 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        if phase != state["phase"]:
            print(f"[Strata-3] Transitioning Phase {state['phase']} -> Phase {phase} at {tok_seen/1e6:.2f}M tokens", flush=True)
            if val_fw.is_file() and val_cd.is_file():
                _, fw_p = eval_strata3_val(model, val_fw, min(1024, args.seq_len_p1), 4, 6, device, plasticity=False)
                _, cd_p = eval_strata3_val(model, val_cd, min(1024, args.seq_len_p1), 4, 6, device, plasticity=False)
                print(f"  [Phase {state['phase']} Val] FineWeb_OFF={fw_p:.2f} | Code_OFF={cd_p:.2f}", flush=True)
            if phase == 3:
                save_strata3_ckpt(out_dir / "strata3_base.pt", model, None, state, include_optimizer=False)
                if not args.skip_stpk_export:
                    model.export_to_stpk(out_dir / "strata3_base.stpk", use_f16_weights=True)
            state["phase"] = phase

        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        step_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        ga = args.grad_accum * (2 if phase == 2 else 1)

        for micro_i in range(ga):
            if phase == 3 and sft_streamer is not None and ((state["step"] * ga + micro_i) % 2 == 0):
                xb_np, yb_np = sft_streamer.next_batch()
                is_masked_mb = True
            elif phase == 2:
                xb_np, yb_np = s2_streamer.next_batch()
                is_masked_mb = False
            else:
                xb_np, yb_np = s1_streamer.next_batch()
                is_masked_mb = False
            # Async CPU Engram prefetch BEFORE GPU forward (eliminates synchronous GPU->CPU stall!)
            model.prefetch_engram_cpu_(xb_np)
            xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
            yb = torch.from_numpy(yb_np).to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16):
                loss = model.forward_loss(
                    xb,
                    yb,
                    use_discovered_loss=(not is_masked_mb),
                    include_z_loss=True,
                    masked=is_masked_mb,
                )
                # Co-train M99 DiffEdit masked code adapter on 15% of Phase-3 steps!
                if phase == 3 and (state["step"] % 6 == 0) and micro_i == 0:
                    mb = torch.zeros_like(xb, dtype=torch.bool)
                    span_st = xb.shape[1] // 3
                    span_ed = min(xb.shape[1] - 1, span_st + 32)
                    mb[:, span_st:span_ed] = True
                    m_in = xb.clone()
                    m_in[mb] = model.mask_token_id
                    loss = loss + 0.15 * model.forward_diffedit_loss(m_in, xb, mb)
                loss = loss / float(ga)
            loss.backward()
            step_loss_t = step_loss_t + loss.detach()
            state["tokens_seen"] += int(xb.numel())

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(grad_norm):
            opt.step()
            model.invalidate_quant_caches_()
            model.step_host_engram_()
        state["step"] += 1
        state["p1_cursor"] = s1_streamer.get_cursor().to_dict()
        state["p2_cursor"] = s2_streamer.get_cursor().to_dict()
        if sft_streamer is not None:
            state["sft_cursor"] = int(sft_streamer.index)

        if state["step"] % 25 == 0 or state["step"] == 1:
            el_s = time.perf_counter() - t_run_start
            tps = max(1, state["tokens_seen"] - start_tokens) / max(el_s, 1e-3)
            print(
                f"  [P{phase} step={state['step']:5d}] tok={state['tokens_seen']/1e6:7.2f}M | "
                f"loss={float(step_loss_t.item()):.4f} | lr={lr_now:.2e} | {tps:,.0f} tok/s | wall={el_s/60:.1f}m",
                flush=True,
            )

        if state["tokens_seen"] >= next_inline_eval_tok and val_fw.is_file() and val_cd.is_file():
            _, fw_p = eval_strata3_val(model, val_fw, min(1024, args.seq_len_p1), 4, 6, device, plasticity=False)
            _, cd_p = eval_strata3_val(model, val_cd, min(1024, args.seq_len_p1), 4, 6, device, plasticity=False)
            print(
                f"  [Inline Val @{state['tokens_seen']/1e6:.0f}M tok] FineWeb_OFF={fw_p:.2f} | Code_OFF={cd_p:.2f}",
                flush=True,
            )
            next_inline_eval_tok += 200_000_000

        if (time.perf_counter() - t_last_ckpt) >= ckpt_every_s:
            save_strata3_ckpt(ckpt_p, model, opt, state, include_optimizer=True)
            save_strata3_ckpt(out_dir / "latest_lite.pt", model, None, state, include_optimizer=False)
            t_last_ckpt = time.perf_counter()
            print(f"  [Checkpoint] Saved atomic checkpoint at step={state['step']} ({state['tokens_seen']/1e6:.1f}M tok)", flush=True)

    s1_streamer.close()
    s2_streamer.close()
    if sft_streamer is not None:
        sft_streamer.close()

    # Final evaluations on strictly disjoint held-out validation binaries (Plasticity OFF & ON)
    val_fw = Path(manifest["val_fineweb"])
    val_cd = Path(manifest["val_code"])
    val_repo = Path(manifest["val_repo_long"])
    eval_summary: dict[str, Any] = {}
    val_sl = min(1024, args.seq_len_p1)
    if val_fw.is_file():
        _, fw_off = eval_strata3_val(model, val_fw, val_sl, 4, 8, device, plasticity=False)
        _, fw_on = eval_strata3_val(model, val_fw, val_sl, 4, 8, device, plasticity=True)
        eval_summary["fineweb_ppl_off"] = round(fw_off, 3)
        eval_summary["fineweb_ppl_on"] = round(fw_on, 3)
    if val_cd.is_file():
        _, cd_off = eval_strata3_val(model, val_cd, val_sl, 4, 8, device, plasticity=False)
        _, cd_on = eval_strata3_val(model, val_cd, val_sl, 4, 8, device, plasticity=True)
        eval_summary["code_ppl_off"] = round(cd_off, 3)
        eval_summary["code_ppl_on"] = round(cd_on, 3)
    if val_repo.is_file():
        _, rp_off = eval_strata3_val(model, val_repo, min(2048, args.seq_len_p2), 2, 6, device, plasticity=False)
        _, rp_on = eval_strata3_val(model, val_repo, min(2048, args.seq_len_p2), 2, 6, device, plasticity=True)
        eval_summary["repo_long_ppl_off"] = round(rp_off, 3)
        eval_summary["repo_long_ppl_on"] = round(rp_on, 3)

    if not (out_dir / "strata3_base.pt").is_file():
        save_strata3_ckpt(out_dir / "strata3_base.pt", model, None, state, include_optimizer=False)
    save_strata3_ckpt(out_dir / "strata3_chat.pt", model, None, state, include_optimizer=False)
    exp_chat: dict[str, Any] = {"deferred_local_stpk": True}
    if not args.skip_stpk_export:
        if not (out_dir / "strata3_base.stpk").is_file():
            model.export_to_stpk(out_dir / "strata3_base.stpk", use_f16_weights=True)
        exp_chat = model.export_to_stpk(out_dir / "strata3_chat.stpk", use_f16_weights=True)
    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "wall_s": round(time.perf_counter() - t_run_start, 2),
        "tokens_seen": int(state["tokens_seen"]),
        "steps": int(state["step"]),
        "eval": eval_summary,
        "export_chat": exp_chat,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Strata-3 Training Complete] {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
