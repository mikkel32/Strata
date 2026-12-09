"""Milestone 90 / GENESIS-3 Breakthrough 3 — 10-Cycle Zero-Forgetting Continual Learning Crucible.

Races 3 sleep-consolidation strategies consecutively across **10 genuinely distinct, real Strata Rust crates**
(`C1: strata-syntax`, `C2: strata-types`, `C3: strata-ir`, `C4: strata-autodiff`, `C5: strata-opt`,
`C6: strata-invent`, `C7: strata-codegen-cpu`, `C8: strata-codegen-ptx`, `C9: strata-runtime`,
`C10: strata-serve`) starting from our real L4-pretrained `checkpoints/genesis_brain.pt` (`96.2M` virt):
  1. **Naive SFT (10 cycles):** Standard domain fine-tuning — proves catastrophic base & Cycle-1 erosion.
  2. **v2.1 Sleep (10 cycles):** Isotropic L2 anchor + replay — proves compounding FineWeb-Edu drift.
  3. **`GENESIS-3` Zero-Forgetting Sleep (10 cycles):** 0-VRAM Engram Fisher-protected symbol routing +
     exact General Activation SVD Null-Space Projection (`G_perp = G(I - U U^T)`) + immutable Base-Brain
     General KL Pin (`KL(p_M0 || p_student)`) + Online Cumulative Fisher EWC + bounded prior reservoir!

ALL evaluations strictly enforce:
  - Plasticity OFF (fresh empty session, ZERO `.stgp` loaded!)
  - Strictly disjoint 20% held-out `.rs` files per crate (NEVER seen during sleep!)
  - Strictly disjoint held-out FineWeb-Edu eval split `[131072:]` (NEVER seen during replay or SVD!)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "bench"))

from genesis_scaling_ladder import eval_val_ppl  # noqa: E402
from strata_torch.genesis import StrataInventedOptimizer  # noqa: E402
from strata_torch.sleep_consolidate import (  # noqa: E402
    ArrayBatcher,
    _load_brain_from_pt,
    _tokenize_domain_files,
)
from strata_torch.sleep_consolidate_v3 import (  # noqa: E402
    ZeroForgettingSleepContext,
    consolidate_one_cycle_v3,
)
from strata_torch.stpk_export import export_genesis_model_to_stpk  # noqa: E402


TEN_CRATES: list[str] = [
    "strata-syntax",
    "strata-types",
    "strata-ir",
    "strata-autodiff",
    "strata-opt",
    "strata-invent",
    "strata-codegen-cpu",
    "strata-codegen-ptx",
    "strata-runtime",
    "strata-serve",
]


def _eval_crate_and_gen(
    model: torch.nn.Module,
    crate_val_arrs: dict[str, np.ndarray],
    gen_val_arr: np.ndarray,
    device: torch.device,
    seq_len: int = 256,
    eval_batches: int = 6,
) -> tuple[float, dict[str, float]]:
    model.eval()
    if hasattr(model, "set_plasticity"):
        model.set_plasticity(False)
    gb = ArrayBatcher(gen_val_arr, seq_len, seed=9902)
    _, gen_ppl = eval_val_ppl(model, gb, 4, 10, device)
    c_ppls: dict[str, float] = {}
    for cname, arr in crate_val_arrs.items():
        cb = ArrayBatcher(arr, seq_len, seed=9910)
        _, cp = eval_val_ppl(model, cb, 4, eval_batches, device)
        c_ppls[cname] = round(cp, 3)
    return round(gen_ppl, 3), c_ppls


def run_baseline_ten_cycles(
    mode: str,
    model_pt: Path,
    crate_splits: dict[str, tuple[np.ndarray, np.ndarray]],
    gen_replay_arr: np.ndarray,
    gen_val_arr: np.ndarray,
    base_gen_ppl: float,
    base_crate_ppls: dict[str, float],
    steps_per_cycle: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run 10 consecutive cycles of either `naive_sft` or `v21_sleep` for honest apples-to-apples comparison."""
    torch.manual_seed(2026)
    student, _ = _load_brain_from_pt(model_pt, device)
    gen_replay_b = ArrayBatcher(gen_replay_arr, 256, seed=2026 + 2)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    crate_val_arrs = {k: v[1] for k, v in crate_splits.items()}

    history: list[dict[str, Any]] = []
    c1_after_c1_ppl = 0.0
    t_all = time.perf_counter()

    for cyc_idx, cname in enumerate(TEN_CRATES, start=1):
        sleep_arr = crate_splits[cname][0]
        sb = ArrayBatcher(sleep_arr, 256, seed=2026 + cyc_idx * 17)
        anchor = {n: p.detach().clone() for n, p in student.named_parameters()}
        lr = 3.5e-4 if mode == "v21_sleep" else 4.0e-4
        opt = StrataInventedOptimizer(student.parameters(), lr=lr, weight_decay=0.01)
        student.train()
        student.set_plasticity(False)

        for step in range(1, steps_per_cycle + 1):
            frac = step / max(1, steps_per_cycle)
            cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            xs, ys = sb.sample(4, device)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = student.forward_loss(xs, ys)
            else:
                loss = student.forward_loss(xs, ys)
            if mode == "v21_sleep":
                xr, yr = gen_replay_b.sample(4, device)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss_rep = student.forward_loss(xr, yr)
                else:
                    loss_rep = student.forward_loss(xr, yr)
                anc_sum = loss.new_zeros(())
                n_p = 0
                for n, p in student.named_parameters():
                    anc_sum = anc_sum + (p - anchor[n]).pow(2).mean()
                    n_p += 1
                loss = loss + 1.25 * loss_rep + 25.0 * (anc_sum / max(1, n_p))
            loss.backward()
            if student.engram is not None:
                student.engram.step_host_table_()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()

        # Quick cycle telemetry (disjoint FineWeb + C1 + current crate)
        sub_eval = {TEN_CRATES[0]: crate_val_arrs[TEN_CRATES[0]], cname: crate_val_arrs[cname]}
        gen_ppl, pmap = _eval_crate_and_gen(student, sub_eval, gen_val_arr, device)
        if cyc_idx == 1:
            c1_after_c1_ppl = pmap[TEN_CRATES[0]]
        drift_pct = 100.0 * (gen_ppl - base_gen_ppl) / max(base_gen_ppl, 1e-6)
        history.append(
            {
                "cycle": cyc_idx,
                "crate": cname,
                "gen_ppl": gen_ppl,
                "gen_drift_pct": round(drift_pct, 2),
                "c1_ppl": pmap[TEN_CRATES[0]],
                "cur_crate_ppl": pmap[cname],
            }
        )
        print(
            f"  [{mode:10s} C{cyc_idx:2d}/10 {cname:18s}] FineWeb={gen_ppl:6.2f} ({drift_pct:+6.2f}%) | "
            f"C1={pmap[TEN_CRATES[0]]:6.2f} | cur={pmap[cname]:6.2f}",
            flush=True,
        )

    final_gen_ppl, final_ppls = _eval_crate_and_gen(student, crate_val_arrs, gen_val_arr, device)
    final_drift_pct = 100.0 * (final_gen_ppl - base_gen_ppl) / max(base_gen_ppl, 1e-6)
    c1_base = base_crate_ppls[TEN_CRATES[0]]
    c1_gain_at_c1 = max(1e-6, c1_base - c1_after_c1_ppl)
    c1_gain_at_c10 = c1_base - final_ppls[TEN_CRATES[0]]
    c1_retention_pct = 100.0 * (c1_gain_at_c10 / c1_gain_at_c1)
    mean_base_priv = math.exp(sum(math.log(max(v, 1.0)) for v in base_crate_ppls.values()) / len(base_crate_ppls))
    mean_final_priv = math.exp(sum(math.log(max(v, 1.0)) for v in final_ppls.values()) / len(final_ppls))
    mean_priv_gain_pct = 100.0 * (mean_base_priv - mean_final_priv) / max(mean_base_priv, 1e-6)

    del student
    torch.cuda.empty_cache()
    return {
        "mode": mode,
        "wall_s": round(time.perf_counter() - t_all, 2),
        "final_gen_ppl": final_gen_ppl,
        "cumulative_gen_drift_pct": round(final_drift_pct, 2),
        "c1_base_ppl": c1_base,
        "c1_after_c1_ppl": c1_after_c1_ppl,
        "c1_after_c10_ppl": final_ppls[TEN_CRATES[0]],
        "c1_retention_pct": round(c1_retention_pct, 2),
        "mean_10crate_base_ppl": round(mean_base_priv, 3),
        "mean_10crate_final_ppl": round(mean_final_priv, 3),
        "mean_10crate_gain_pct": round(mean_priv_gain_pct, 2),
        "per_crate_final_ppl": final_ppls,
        "history": history,
    }


def run_genesis3_ten_cycles(
    model_pt: Path,
    crate_splits: dict[str, tuple[np.ndarray, np.ndarray]],
    gen_replay_arr: np.ndarray,
    gen_val_arr: np.ndarray,
    base_gen_ppl: float,
    base_crate_ppls: dict[str, float],
    steps_per_cycle: int,
    out_stpk: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Run 10 consecutive cycles of `GENESIS-3` Zero-Forgetting Sleep Consolidation!"""
    torch.manual_seed(2026)
    student, ckpt = _load_brain_from_pt(model_pt, device)
    base_teacher, _ = _load_brain_from_pt(model_pt, device)
    base_teacher.eval()
    for p in base_teacher.parameters():
        p.requires_grad_(False)

    crate_val_arrs = {k: v[1] for k, v in crate_splits.items()}
    t_all = time.perf_counter()
    ctx = ZeroForgettingSleepContext(
        student,
        gen_replay_arr,
        device,
        seq_len=256,
        null_rank=48,
        null_energy=0.90,
        engram_fisher_scale=10.0,
        seed=2026,
    )

    history: list[dict[str, Any]] = []
    c1_after_c1_ppl = 0.0

    for cyc_idx, cname in enumerate(TEN_CRATES, start=1):
        sleep_arr = crate_splits[cname][0]
        stats = consolidate_one_cycle_v3(
            student,
            base_teacher,
            ctx,
            sleep_arr,
            stgp_path=None,
            steps=steps_per_cycle,
            batch_size=4,
            lr=3.0e-4,
            engram_lr=2.5,
            kl_base_weight=2.2,
            prior_replay_weight=0.90,
            fisher_ewc_weight=45.0,
            null_proj_strength=1.0,
            prior_alpha=0.0,
            freeze_embeddings=True,
            seed=2026 + cyc_idx * 17,
        )
        ctx.register_cycle_memory(student, sleep_arr, reservoir_tokens=24_576, seed=2026 + cyc_idx * 31)

        sub_eval = {TEN_CRATES[0]: crate_val_arrs[TEN_CRATES[0]], cname: crate_val_arrs[cname]}
        gen_ppl, pmap = _eval_crate_and_gen(student, sub_eval, gen_val_arr, device)
        if cyc_idx == 1:
            c1_after_c1_ppl = pmap[TEN_CRATES[0]]
        drift_pct = 100.0 * (gen_ppl - base_gen_ppl) / max(base_gen_ppl, 1e-6)
        history.append(
            {
                "cycle": cyc_idx,
                "crate": cname,
                "gen_ppl": gen_ppl,
                "gen_drift_pct": round(drift_pct, 2),
                "c1_ppl": pmap[TEN_CRATES[0]],
                "cur_crate_ppl": pmap[cname],
                "kl_base": stats["final_kl_base"],
                "wall_s": stats["wall_s"],
            }
        )
        print(
            f"  [GENESIS-3  C{cyc_idx:2d}/10 {cname:18s}] FineWeb={gen_ppl:6.2f} ({drift_pct:+6.2f}%) | "
            f"C1={pmap[TEN_CRATES[0]]:6.2f} | cur={pmap[cname]:6.2f} | kl_M0={stats['final_kl_base']:.4f}",
            flush=True,
        )

    final_gen_ppl, final_ppls = _eval_crate_and_gen(student, crate_val_arrs, gen_val_arr, device)
    final_drift_pct = 100.0 * (final_gen_ppl - base_gen_ppl) / max(base_gen_ppl, 1e-6)
    c1_base = base_crate_ppls[TEN_CRATES[0]]
    c1_gain_at_c1 = max(1e-6, c1_base - c1_after_c1_ppl)
    c1_gain_at_c10 = c1_base - final_ppls[TEN_CRATES[0]]
    c1_retention_pct = 100.0 * (c1_gain_at_c10 / c1_gain_at_c1)
    mean_base_priv = math.exp(sum(math.log(max(v, 1.0)) for v in base_crate_ppls.values()) / len(base_crate_ppls))
    mean_final_priv = math.exp(sum(math.log(max(v, 1.0)) for v in final_ppls.values()) / len(final_ppls))
    mean_priv_gain_pct = 100.0 * (mean_base_priv - mean_final_priv) / max(mean_base_priv, 1e-6)

    # Export final 10-cycle consolidated `.stpk` + `.engram` + `.pt`!
    out_stpk.parent.mkdir(parents=True, exist_ok=True)
    out_pt = out_stpk.with_suffix(".pt")
    torch.save(
        {
            **ckpt,
            "model_state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
            "engram_host_table": student.engram.host_table.detach().cpu().to(torch.float16)
            if student.engram is not None
            else None,
            "ten_cycle_crates": TEN_CRATES,
        },
        out_pt,
    )
    export_info = export_genesis_model_to_stpk(student, out_stpk, preset="lossless", use_f16_weights=True)

    del student, base_teacher
    torch.cuda.empty_cache()
    return {
        "mode": "genesis3_zero_forget",
        "wall_s": round(time.perf_counter() - t_all, 2),
        "final_gen_ppl": final_gen_ppl,
        "cumulative_gen_drift_pct": round(final_drift_pct, 2),
        "c1_base_ppl": c1_base,
        "c1_after_c1_ppl": c1_after_c1_ppl,
        "c1_after_c10_ppl": final_ppls[TEN_CRATES[0]],
        "c1_retention_pct": round(c1_retention_pct, 2),
        "mean_10crate_base_ppl": round(mean_base_priv, 3),
        "mean_10crate_final_ppl": round(mean_final_priv, 3),
        "mean_10crate_gain_pct": round(mean_priv_gain_pct, 2),
        "per_crate_final_ppl": final_ppls,
        "history": history,
        "export": export_info,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(REPO_ROOT / "checkpoints" / "genesis_brain.pt"))
    ap.add_argument("--replay", default=str(REPO_ROOT / ".strata-cache" / "val_fineweb_262144.bin"))
    ap.add_argument("--steps-per-cycle", type=int, default=45)
    ap.add_argument("--out-stpk", default=str(REPO_ROOT / "checkpoints" / "genesis3_10cycle_consolidated.stpk"))
    ap.add_argument("--out-json", default=str(REPO_ROOT / "bench" / "results" / "m90_ten_cycle_continual_sleep.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = tiktoken.get_encoding("gpt2")
    model_pt = Path(args.model)
    assert model_pt.is_file(), f"Missing model checkpoint: {model_pt}"

    # Tokenize all 10 distinct real Strata Rust crates with STRICT 80/20 file-level disjoint split!
    crate_splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cname in TEN_CRATES:
        cdir = REPO_ROOT / "crates" / cname
        tr_arr, va_arr = _tokenize_domain_files(cdir, enc)
        crate_splits[cname] = (tr_arr, va_arr)
        print(f"[Data] {cname:20s}: sleep_train={len(tr_arr):7,} tok | strictly_heldout={len(va_arr):6,} tok", flush=True)

    # Strictly disjoint 50/50 split of real FineWeb-Edu shard: [:131072] replay/SVD vs [131072:] UNTOUCHED eval!
    gen_raw = np.memmap(args.replay, dtype=np.uint16, mode="r")
    half = len(gen_raw) // 2
    gen_replay_arr = np.array(gen_raw[:half], dtype=np.uint16)
    gen_val_arr = np.array(gen_raw[half:], dtype=np.uint16)

    # Measure Cycle-0 pre-sleep base metrics ONCE across all 10 held-out crates + held-out FineWeb-Edu!
    base_m, _ = _load_brain_from_pt(model_pt, device)
    base_gen_ppl, base_crate_ppls = _eval_crate_and_gen(
        base_m, {k: v[1] for k, v in crate_splits.items()}, gen_val_arr, device
    )
    del base_m
    torch.cuda.empty_cache()
    mean_base_c = math.exp(sum(math.log(max(v, 1.0)) for v in base_crate_ppls.values()) / len(base_crate_ppls))
    print(
        f"\n[BASE C0 (Plasticity OFF)] Disjoint FineWeb-Edu PPL={base_gen_ppl:.2f} | "
        f"10-Crate Held-Out Mean PPL={mean_base_c:.2f} | C1 (strata-syntax)={base_crate_ppls[TEN_CRATES[0]]:.2f}\n",
        flush=True,
    )

    print("=== [1/3] Running Naive SFT (10 consecutive real crates) ===", flush=True)
    res_naive = run_baseline_ten_cycles(
        "naive_sft", model_pt, crate_splits, gen_replay_arr, gen_val_arr,
        base_gen_ppl, base_crate_ppls, args.steps_per_cycle, device,
    )

    print("\n=== [2/3] Running v2.1 Sleep (Isotropic L2 + Replay, 10 consecutive crates) ===", flush=True)
    res_v21 = run_baseline_ten_cycles(
        "v21_sleep", model_pt, crate_splits, gen_replay_arr, gen_val_arr,
        base_gen_ppl, base_crate_ppls, args.steps_per_cycle, device,
    )

    print("\n=== [3/3] Running GENESIS-3 Zero-Forgetting Sleep (Null-Space + Fisher + Engram + M0-KL, 10 crates) ===", flush=True)
    res_g3 = run_genesis3_ten_cycles(
        model_pt, crate_splits, gen_replay_arr, gen_val_arr,
        base_gen_ppl, base_crate_ppls, args.steps_per_cycle, Path(args.out_stpk), device,
    )

    print("\n================ 10-CYCLE CONTINUAL LEARNING SCOREBOARD (PLASTICITY OFF!) ================", flush=True)
    for r in (res_naive, res_v21, res_g3):
        print(
            f"  {r['mode']:22s} | FineWeb={r['final_gen_ppl']:6.2f} ({r['cumulative_gen_drift_pct']:+6.2f}% drift) | "
            f"C1 Retain={r['c1_retention_pct']:6.1f}% ({r['c1_base_ppl']:.1f}->{r['c1_after_c1_ppl']:.1f}->{r['c1_after_c10_ppl']:.1f}) | "
            f"10-Crate Mean={r['mean_10crate_base_ppl']:.1f}->{r['mean_10crate_final_ppl']:.1f} ({r['mean_10crate_gain_pct']:+.1f}%)",
            flush=True,
        )

    out = {
        "crates": TEN_CRATES,
        "steps_per_cycle": args.steps_per_cycle,
        "base_gen_ppl": base_gen_ppl,
        "base_crate_ppls": base_crate_ppls,
        "naive_sft": res_naive,
        "v21_sleep": res_v21,
        "genesis3_zero_forget": res_g3,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[M90] Saved full 10-cycle continual learning ledger -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
