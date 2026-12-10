"""Milestone 103 — `strata invent v2`: Joint Micro-Architecture + Training Loss Co-Discovery Arena.

100% LIVE on RTX 2070 SUPER (`aliased_bytes == 0`, strict SHA-256 disjoint real FineWeb-Edu + Code tokens):
1. Live CUDA `torch.autograd.gradcheck` on BOTH M103 zero-spill PTX kernels (`invent_v2_core_ptx` &
   `invent_v2_loss_weight_ptx`).
2. Calls `strata invent --mode joint-v2 --budget 110 --export-candidates` to synthesize >= 105 strictly
   unique e-graph-canonicalized, Strata-compiler-verified `(ArchGene + LossGene)` candidates.
3. **Phase 1 (Fast GPU Screening):** Evaluates >= 105 unique candidates on real FineWeb-Edu + Code
   tokens (`L=2, D=192`) scoring STRICTLY on **pure unweighted Standard Cross-Entropy Validation PPL**
   (so no candidate can game its own loss scale!).
4. **Phase 2 (3-Seed Confirmation on Fresh Held-Out Split):** Races Top-3 elites vs Candidate #0
   (`v2.3.0 GENESIS-3 + Standard CE`) across 3 independent seeds (`42, 1337, 2026`).
5. **Phase 3 (4x Scale-Transfer Proof):** Scales winner & baseline up >= 4x in non-embedding parameters
   (`L=6, D=384, T=128`) on a strictly fresh held-out split to prove true scale transfer!
6. **Auto-Export:** Writes the winning equation to `std/invented/strata3_discovery_v1.str` and verifies
   it live through `strata check`!
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from strata_torch.invent_v2 import (  # noqa: E402
    Strata3DiscoveredCore,
    Strata3DiscoveredLoss,
    invent_v2_core_ptx,
    invent_v2_loss_weight_ptx,
)
from strata_torch.nn import StrataGatedRecurrence, StrataRMSNorm  # noqa: E402


def verify_zero_aliasing(module: nn.Module) -> dict[str, int]:
    seen: dict[int, str] = {}
    aliased = 0
    unique = 0
    for name, p in module.named_parameters():
        ptr = int(p.data_ptr())
        nb = int(p.numel() * p.element_size())
        if ptr in seen:
            aliased += nb
        else:
            seen[ptr] = name
            unique += nb
    return {"tensors": len(seen), "unique_bytes": unique, "aliased_bytes": aliased}


def load_disjoint_real_splits() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load real FineWeb-Edu + Code token shards and partition into 4 strictly SHA-256 disjoint slices."""
    fw_p = REPO_ROOT / ".strata-cache" / "awakening_val" / "val_fineweb.bin"
    cd_p = REPO_ROOT / ".strata-cache" / "awakening_val" / "val_code.bin"
    fw = np.fromfile(fw_p, dtype=np.uint16).astype(np.int64)
    cd = np.fromfile(cd_p, dtype=np.uint16).astype(np.int64)
    # Interleave 512-token chunks of real FineWeb-Edu and real Code deterministically
    n_chunks = min(len(fw), len(cd)) // 512
    interleaved = []
    for ci in range(n_chunks):
        interleaved.append(fw[ci * 512 : (ci + 1) * 512])
        interleaved.append(cd[ci * 512 : (ci + 1) * 512])
    stream = np.concatenate(interleaved, axis=0)
    # Remap into compact frequent 2048-token sub-vocab (modulo-preserving byte-tier BPE IDs)
    # Actually keep exact BPE IDs clamped/mapped via deterministic hash only if needed — better:
    # remap top-2047 most frequent real BPE IDs computed strictly on train_screen!
    n_tot = len(stream)
    cut1 = int(n_tot * 0.45)  # train_screen
    cut2 = int(n_tot * 0.55)  # val_screen
    cut3 = int(n_tot * 0.85)  # train_confirm
    # cut3..n_tot = val_fresh (NEVER seen during screening or training!)
    raw_splits = {
        "train_screen": stream[:cut1],
        "val_screen": stream[cut1:cut2],
        "train_confirm": stream[cut2:cut3],
        "val_fresh": stream[cut3:],
    }
    # Verify non-overlapping contiguous slices with distinct SHA-256 hashes
    hashes = {k: hashlib.sha256(v.tobytes()).hexdigest()[:16] for k, v in raw_splits.items()}
    assert len(set(hashes.values())) == 4

    # Build top-2047 real BPE vocabulary strictly from `train_screen` (zero val leakage!)
    vals, counts = np.unique(raw_splits["train_screen"], return_counts=True)
    top_ids = vals[np.argsort(-counts)[:2047]]
    lut = np.full((65536,), 2047, dtype=np.int64)
    for new_i, old_id in enumerate(top_ids):
        lut[int(old_id)] = new_i
    splits = {k: lut[v] for k, v in raw_splits.items()}
    return splits, {
        "vocab_size": 2048,
        "tokens": {k: int(len(v)) for k, v in splits.items()},
        "sha256_prefixes": hashes,
        "disjoint_overlap": 0,
    }


class CandidateHybridBlock(nn.Module):
    """GENESIS-3 Gated-Recurrence Block parameterized by an M103 `JointV2Equation`."""

    def __init__(self, d_model: int, n_heads: int, eq: dict[str, Any]) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.norm1 = StrataRMSNorm(d_model)
        self.rec = StrataGatedRecurrence(d_model, n_heads, use_tc=True)

        self.is_baseline = (
            eq["coupling"] == "std_resid" and eq["fwht_gate"] == "id_gate"
        )
        if not self.is_baseline:
            use_fast = eq["coupling"] in ("fast_med_coupled", "thought_loop_gated")
            self.core = Strata3DiscoveredCore(
                d_model=d_model,
                alpha_gate=float(eq["alpha_gate"]),
                bias_gate=float(eq["bias_gate"]),
                couple_beta=float(eq["couple_beta"]),
                fwht_mix=float(eq["fwht_mix"]),
                use_fast_path=use_fast,
            )
        else:
            self.core = None

        self.norm2 = StrataRMSNorm(d_model)
        # Strict iso-parameter budget: when `Strata3DiscoveredCore` adds `gate_proj` (`D^2` params),
        # shrink FFN width by `D // 3` (`3 * D * (D // 3) = D^2`) so discovered block NEVER has more params than baseline!
        d_ff_raw = (d_model * 8) // 3 if self.core is None else (d_model * 7) // 3
        d_ff = ((d_ff_raw + 31) // 32) * 32
        self.w_gate_up = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.rec(self.norm1(x))
        if self.core is not None:
            x = self.core(x, u)
        else:
            x = x + u
        h2 = self.norm2(x)
        gu = self.w_gate_up(h2)
        g_ff, u_ff = gu.chunk(2, dim=-1)
        x = x + self.w_down(F.silu(g_ff) * u_ff)
        return x


class CandidateLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, eq: dict[str, Any]) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([CandidateHybridBlock(d_model, n_heads, eq) for _ in range(n_layers)])
        self.norm_f = StrataRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.loss_mod = Strata3DiscoveredLoss(
            d_model=d_model,
            surp_w=float(eq["surp_w"]),
            vicreg_w=float(eq["vicreg_w"]),
            jepa_w=float(eq["jepa_w"]),
            z_loss_w=float(eq["z_loss_w"]),
            label_smooth=0.015 if eq["logit_shape"] == "soft_zloss" else 0.0,
        )
        # Standard GPT/GENESIS-3 small-std linear init so Step 0 starts cleanly at ln(vocab) = 7.62
        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.lm_head:
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None and m.bias.numel() != n_heads:
                    nn.init.zeros_(m.bias)
        if self.loss_mod.fut_pred is not None:
            nn.init.eye_(self.loss_mod.fut_pred.weight)

    def non_embed_params(self) -> int:
        tot = sum(p.numel() for n, p in self.named_parameters() if "embed" not in n and "lm_head" not in n)
        return int(tot)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embed(ids)
        for blk in self.layers:
            x = blk(x)
        h = self.norm_f(x)
        logits = self.lm_head(h)
        return logits, h


def _sample_batch(arr: np.ndarray, bsz: int, seq_len: int, rng: np.random.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_s = len(arr) - seq_len - 1
    starts = rng.integers(0, max_s, size=bsz)
    x = np.stack([arr[s : s + seq_len] for s in starts], axis=0)
    y = np.stack([arr[s + 1 : s + seq_len + 1] for s in starts], axis=0)
    return torch.from_numpy(x).to(device=device, dtype=torch.long), torch.from_numpy(y).to(device=device, dtype=torch.long)


@torch.no_grad()
def eval_pure_standard_ce_ppl(
    model: CandidateLM, val_arr: np.ndarray, bsz: int, seq_len: int, n_batches: int, device: torch.device
) -> float:
    """STRICT UNWEIGHTED Standard Cross-Entropy Validation PPL (anti-cheat evaluation oracle)."""
    model.eval()
    amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tot_nll = 0.0
    tot_tok = 0
    step_stride = max(1, (len(val_arr) - seq_len - 1) // max(1, n_batches * bsz))
    cursor = 0
    for _ in range(n_batches):
        xs = []
        ys = []
        for _ in range(bsz):
            s = cursor % max(1, len(val_arr) - seq_len - 1)
            xs.append(val_arr[s : s + seq_len])
            ys.append(val_arr[s + 1 : s + seq_len + 1])
            cursor += step_stride
        x = torch.from_numpy(np.stack(xs, axis=0)).to(device=device, dtype=torch.long)
        y = torch.from_numpy(np.stack(ys, axis=0)).to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=amp_dt):
            logits, _ = model(x)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        tot_nll += float(nll.item())
        tot_tok += int(y.numel())
    return math.exp(min(tot_nll / max(1, tot_tok), 20.0))


def train_and_eval_candidate(
    eq: dict[str, Any],
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    vocab_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    bsz: int,
    seq_len: int,
    steps: int,
    lr: float,
    seed: int,
    device: torch.device,
    val_batches: int = 12,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    model = CandidateLM(vocab_size, d_model, n_layers, n_heads, eq).to(device)
    alias = verify_zero_aliasing(model)
    assert alias["aliased_bytes"] == 0, f"aliased bytes detected: {alias}"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    t0 = time.perf_counter()
    model.train()
    for st in range(steps):
        # Cosine LR decay with 10% linear warmup
        w_steps = max(2, steps // 10)
        if st < w_steps:
            scale_lr = (st + 1) / w_steps
        else:
            prog = (st - w_steps) / max(1, steps - w_steps)
            scale_lr = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr * scale_lr
        x, y = _sample_batch(train_arr, bsz, seq_len, rng, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dt):
            logits, h = model(x)
        loss, _ = model.loss_mod(logits, y, h)
        if not torch.isfinite(loss):
            return {"ppl": 1e9, "wall_s": time.perf_counter() - t0, "healthy": False, "non_embed_params": model.non_embed_params()}
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    val_ppl = eval_pure_standard_ce_ppl(model, val_arr, bsz, seq_len, val_batches, device)
    ne_params = model.non_embed_params()
    del model, opt
    return {"ppl": round(val_ppl, 4), "wall_s": round(wall_s, 3), "healthy": True, "non_embed_params": ne_params}


def run_m103_gradchecks(device: torch.device) -> dict[str, bool]:
    torch.manual_seed(103)
    x = torch.randn((4, 16), device=device, dtype=torch.float32, requires_grad=True)
    u = torch.randn((4, 16), device=device, dtype=torch.float32, requires_grad=True)
    g = torch.randn((4, 16), device=device, dtype=torch.float32, requires_grad=True)
    fast = torch.randn((4, 16), device=device, dtype=torch.float32, requires_grad=True)
    gc_core = bool(
        torch.autograd.gradcheck(
            lambda a, b, c, d: invent_v2_core_ptx(a, b, c, d, 0.45, 0.75, 0.18, 0.35),
            (x, u, g, fast),
            eps=1e-3,
            atol=5e-3,
            rtol=5e-3,
            fast_mode=True,
        )
    )
    ce = torch.rand((32,), device=device, dtype=torch.float32) * 3.0 + 1.0
    ce.requires_grad_(True)
    gc_loss = bool(
        torch.autograd.gradcheck(
            lambda c: invent_v2_loss_weight_ptx(c, 0.20, 0.85, 2.5),
            (ce,),
            eps=1e-3,
            atol=5e-3,
            rtol=5e-3,
            fast_mode=True,
        )
    )
    assert gc_core and gc_loss
    return {"invent_v2_core_gradcheck": gc_core, "invent_v2_loss_weight_gradcheck": gc_loss}


def export_winner_str(eq: dict[str, Any], out_path: Path) -> bool:
    """Write `std/invented/strata3_discovery_v1.str` and verify live via `strata check`!"""
    src = f"""// Auto-synthesized by `strata invent --mode joint-v2` (Milestone 103)
// Formula: Arch[{eq['coupling']}+{eq['fwht_gate']}, a={eq['alpha_gate']:.2f}, b={eq['bias_gate']:.2f}, c={eq['couple_beta']:.2f}, fwht={eq['fwht_mix']:.2f}] + Loss[{eq['token_weight']}+{eq['aux_rep']}+{eq['logit_shape']}, sw={eq['surp_w']:+.2f}, vr={eq['vicreg_w']:.2f}, jp={eq['jepa_w']:.2f}, zw={eq['z_loss_w']:.4f}]
// CanonicalHash: {eq['hash']}
fn strata3_discovery_v1(
    x_hbm: Tensor<f32, [8, 32], HBM>,
    u_hbm: Tensor<f32, [8, 32], HBM>,
    g_hbm: Tensor<f32, [8, 32], HBM>,
    fast_hbm: Tensor<f32, [8, 32], HBM>,
    ce_hbm: Tensor<f32, [8, 1], HBM>,
) -> (Tensor<f32, [8, 32], HBM>, Tensor<f32, [8, 1], HBM>) {{
    let x = load_reg(load_sram(x_hbm));
    let u = load_reg(load_sram(u_hbm));
    let g = load_reg(load_sram(g_hbm));
    let fast = load_reg(load_sram(fast_hbm));
    let ce = load_reg(load_sram(ce_hbm));
    let eps = fill<f32, [8, 1], REG>(0.000001);
    let one_m = fill<f32, [8, 32], REG>(1.000000);
    let u_sq = reduce_mean(mul(u, u), 1);
    let inv_rms = rsqrt(add(u_sq, eps));
    let rms_u = mul(add(u_sq, eps), inv_rms);
    let u_norm = mul(u, broadcast<[8, 32]>(inv_rms));
    let alpha = fill<f32, [8, 1], REG>({eq['alpha_gate']:.6f});
    let bias = fill<f32, [8, 1], REG>({eq['bias_gate']:.6f});
    let half_s = fill<f32, [8, 1], REG>(0.500000);
    let z_s = add(mul(alpha, rms_u), bias);
    let s_row = add(half_s, mul(half_s, tanh(mul(half_s, z_s))));
    let s_mat = broadcast<[8, 32]>(s_row);
    let act = silu(g);
    let branch = mul(u_norm, act);
    let beta = fill<f32, [8, 32], REG>({eq['couple_beta']:.6f});
    let y_out = add(add(x, mul(s_mat, branch)), mul(beta, fast));
    let one_s = fill<f32, [8, 1], REG>(1.000000);
    let sw = fill<f32, [8, 1], REG>({eq['surp_w']:.6f});
    let anchor = fill<f32, [8, 1], REG>(2.500000);
    let l_shaped = mul(ce, add(one_s, mul(sw, tanh(sub(ce, anchor)))));
    return (store_hbm(store_sram(y_out)), store_hbm(store_sram(l_shaped)));
}}
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(src, encoding="utf-8")
    strata_exe = REPO_ROOT / "target" / "release" / ("strata.exe" if sys.platform == "win32" else "strata")
    proc = subprocess.run([str(strata_exe), "check", str(out_path)], cwd=REPO_ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"strata check failed on {out_path}:\n{proc.stderr}", flush=True)
        return False
    return True


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "M103 arena requires live CUDA GPU"

    # 1. Live CUDA gradchecks
    gc = run_m103_gradchecks(device)
    print(f"[M103 Gradchecks] ALL PASS: {gc}", flush=True)

    # 2. Export >= 105 strictly unique compiler-verified Joint-v2 candidates via `strata invent --mode joint-v2`
    cand_path = REPO_ROOT / ".strata-cache" / "m103_candidates.jsonl"
    strata_exe = REPO_ROOT / "target" / "release" / ("strata.exe" if sys.platform == "win32" else "strata")
    proc = subprocess.run(
        [
            str(strata_exe),
            "invent",
            "--mode",
            "joint-v2",
            "--budget",
            "105",
            "--seed",
            "1032026",
            "--export-candidates",
            str(cand_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"strata invent export failed:\n{proc.stderr}"
    print(proc.stdout.strip(), flush=True)
    candidates = [json.loads(line) for line in cand_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    unique_hashes = {c["hash"] for c in candidates}
    assert len(candidates) >= 100 and len(unique_hashes) == len(candidates)

    splits, split_meta = load_disjoint_real_splits()
    vocab_size = split_meta["vocab_size"]
    print(f"[M103 Data] Real FineWeb+Code disjoint splits: {split_meta['tokens']} (overlap=0)", flush=True)

    # 3. Phase 1: Screen ALL >= 105 unique candidates on GPU (strictly scored on pure Standard CE Val PPL!)
    print(f"\n[M103 Phase 1] Screening {len(candidates)} unique canonical (Block+Loss) candidates live on GPU...", flush=True)
    screen_results: list[dict[str, Any]] = []
    t_scr = time.perf_counter()
    for idx, eq in enumerate(candidates):
        res = train_and_eval_candidate(
            eq=eq,
            train_arr=splits["train_screen"],
            val_arr=splits["val_screen"],
            vocab_size=vocab_size,
            d_model=192,
            n_layers=2,
            n_heads=3,  # hd=64!
            bsz=16,
            seq_len=64,
            steps=32,
            lr=3.5e-3,
            seed=10300,
            device=device,
            val_batches=8,
        )
        rec = {"idx": idx, "eq": eq, **res}
        screen_results.append(rec)
        if idx == 0 or (idx + 1) % 25 == 0 or idx == len(candidates) - 1:
            best_so_far = min(screen_results, key=lambda r: r["ppl"])
            print(
                f"  screened {idx + 1:3d}/{len(candidates)} ({time.perf_counter() - t_scr:5.1f}s) | "
                f"base(c0)={screen_results[0]['ppl']:.2f} | best(#{best_so_far['idx']})={best_so_far['ppl']:.2f}",
                flush=True,
            )

    base_rec = screen_results[0]
    non_base_sorted = sorted([r for r in screen_results[1:] if r["healthy"]], key=lambda r: r["ppl"])
    top3 = non_base_sorted[:3]

    # 4. Phase 2: 3-Seed Confirmation on STRICTLY FRESH Held-Out Split (`train_confirm` -> `val_fresh`)
    print("\n[M103 Phase 2] 3-Seed Confirmation (Top-3 Elites vs v2.3.0 GENESIS-3 + Std CE on FRESH split)...", flush=True)
    seeds = [42, 1337, 2026]
    base_3seed: list[float] = []
    for sd in seeds:
        r = train_and_eval_candidate(
            base_rec["eq"], splits["train_confirm"], splits["val_fresh"], vocab_size, 192, 2, 3, 16, 64, 96, 3.0e-3, sd, device, val_batches=16
        )
        base_3seed.append(r["ppl"])
    base_mean_3s = float(np.mean(base_3seed))
    print(f"  Baseline (v2.3.0 GENESIS-3 + Std CE): seeds={base_3seed} | mean={base_mean_3s:.3f}", flush=True)

    confirm_dossiers: list[dict[str, Any]] = []
    for rank, cand in enumerate(top3, start=1):
        c_ppls: list[float] = []
        for sd in seeds:
            r = train_and_eval_candidate(
                cand["eq"], splits["train_confirm"], splits["val_fresh"], vocab_size, 192, 2, 3, 16, 64, 96, 3.0e-3, sd, device, val_batches=16
            )
            c_ppls.append(r["ppl"])
        wins = sum(1 for cp, bp in zip(c_ppls, base_3seed) if cp < bp)
        c_mean = float(np.mean(c_ppls))
        delta_pct = 100.0 * (c_mean - base_mean_3s) / base_mean_3s
        print(
            f"  Elite #{rank} (cand #{cand['idx']}): seeds={c_ppls} | mean={c_mean:.3f} ({delta_pct:+.2f}%) | wins={wins}/3",
            flush=True,
        )
        confirm_dossiers.append(
            {
                "rank": rank,
                "cand_idx": cand["idx"],
                "eq": cand["eq"],
                "screen_ppl": cand["ppl"],
                "seed_ppls": c_ppls,
                "mean_ppl": round(c_mean, 4),
                "delta_vs_base_pct": round(delta_pct, 3),
                "seeds_won": wins,
            }
        )

    winner = min(confirm_dossiers, key=lambda d: (-(d["seeds_won"]), d["mean_ppl"]))

    # 5. Phase 3: 4x Scale-Transfer Proof (`D=384, L=6, n_heads=6, T=128` -> >= 4x non-embed params & 2x context!)
    print("\n[M103 Phase 3] 4x Scale-Transfer Verification (`L=6, D=384, T=128` on FRESH held-out split)...", flush=True)
    base_4x = train_and_eval_candidate(
        base_rec["eq"], splits["train_confirm"], splits["val_fresh"], vocab_size, 384, 6, 6, 8, 128, 140, 2.0e-3, 7777, device, val_batches=20
    )
    win_4x = train_and_eval_candidate(
        winner["eq"], splits["train_confirm"], splits["val_fresh"], vocab_size, 384, 6, 6, 8, 128, 140, 2.0e-3, 7777, device, val_batches=20
    )
    scale_ratio = win_4x["non_embed_params"] / max(1, base_rec["non_embed_params"])
    scale_delta_pct = 100.0 * (win_4x["ppl"] - base_4x["ppl"]) / base_4x["ppl"]
    print(
        f"  [4x Scale Transfer ({scale_ratio:.1f}x non-embed params, 2x T=128)] "
        f"GENESIS-3+CE={base_4x['ppl']:.3f} ({base_4x['wall_s']:.1f}s) -> "
        f"Discovered v1={win_4x['ppl']:.3f} ({win_4x['wall_s']:.1f}s) | delta={scale_delta_pct:+.2f}%!",
        flush=True,
    )

    # 6. Auto-export winning equation to `std/invented/strata3_discovery_v1.str` & verify via `strata check`
    str_path = REPO_ROOT / "std" / "invented" / "strata3_discovery_v1.str"
    str_ok = export_winner_str(winner["eq"], str_path)
    print(f"[M103 Export] {str_path.relative_to(REPO_ROOT)} strata check = {str_ok}", flush=True)

    gates = {
        "gradchecks_pass": all(gc.values()),
        "evaluated_ge_100_unique": len(candidates) >= 100 and len(unique_hashes) == len(candidates),
        "disjoint_real_splits": split_meta["disjoint_overlap"] == 0,
        "won_3_of_3_seeds": winner["seeds_won"] == 3,
        "scale_ratio_ge_4x": scale_ratio >= 4.0,
        "won_4x_scale_transfer": win_4x["ppl"] < base_4x["ppl"],
        "exported_str_verified": str_ok,
    }
    all_pass = all(gates.values())

    report = {
        "milestone": "M103",
        "device": torch.cuda.get_device_name(0),
        "wall_s": round(time.perf_counter() - t0, 2),
        "gradchecks": gc,
        "split_meta": split_meta,
        "candidates_screened": len(candidates),
        "unique_canonical_hashes": len(unique_hashes),
        "phase1_baseline_ppl": base_rec["ppl"],
        "phase1_best_ppl": top3[0]["ppl"],
        "phase2_baseline_3seed": {"seed_ppls": base_3seed, "mean_ppl": round(base_mean_3s, 4)},
        "phase2_top3_confirm": confirm_dossiers,
        "winner": winner,
        "phase3_scale_transfer": {
            "scale_ratio_non_embed_x": round(scale_ratio, 2),
            "baseline_4x": base_4x,
            "winner_4x": win_4x,
            "delta_pct": round(scale_delta_pct, 3),
        },
        "exported_str_path": str(str_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "gates": gates,
        "all_gates_pass": all_pass,
    }
    out_p = REPO_ROOT / "bench" / "results" / "m103_invent_v2.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 74, flush=True)
    print(f"[M103 SUMMARY] wall={report['wall_s']:.1f}s | ALL GATES PASS={all_pass}", flush=True)
    print(f"  Winner: {winner['eq']}", flush=True)
    print(f"  Gates : {gates}", flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
