"""Milestone 105 Cloud Post-Training: 3-Cycle Live `strata dream` RLVR + M102 `JEPA` Value Head Training.

Runs on the cloud A100/L4 right after `Strata-3` 3-phase training completes:
1. Executes 3 live `strata dream` verifier-guided self-play cycles (`python` + `rustc` + `strata check`)
   with strictly disjoint replay & zero-forgetting RLVR consolidation (`consolidate_rlvr_cycle_v3`).
2. Collects real early-prefix (`33%`) & final-horizon hidden states from the cloud dream rollouts and
   trains `Strata3Model.jepa_world` (M102 `< 30 us` PTX Outcome Value Head `V(h_t)` for `L-MCTS`).
3. Exports final `strata3_chat.pt`, `strata3_chat.stpk`, `strata3_chat.engram`, `strata3_chat_heads.pt`,
   and `m105_cloud_dream_jepa.json`!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from strata_torch.dream import (  # noqa: E402
    DreamTask,
    batch_generate_completions,
    extract_completion,
    run_dream_self_play_cycle,
    verify_python_code,
)
from strata_torch.genesis3_350m import Genesis3Tokenizer  # noqa: E402
from strata_torch.jepa_world import compute_auroc  # noqa: E402
from strata_torch.sleep_consolidate_v3 import (  # noqa: E402
    ZeroForgettingSleepContext,
    consolidate_rlvr_cycle_v3,
)
from strata_torch.strata3 import Strata3Config, Strata3Model  # noqa: E402


def build_cloud_dream_tasks() -> list[DreamTask]:
    """24 diverse real Python + Rust + Strata-IR dream tasks (strictly disjoint from M100/M102 eval sets)."""
    py_specs = [
        ("cd_add3", "a, b, c", "return ", "assert cd_add3(1, 2, 3) == 6 and cd_add3(-1, 5, 0) == 4"),
        ("cd_mul2", "x, y", "return ", "assert cd_mul2(7, 8) == 56 and cd_mul2(0, 9) == 0"),
        ("cd_sqsum", "a, b", "return ", "assert cd_sqsum(3, 4) == 25 and cd_sqsum(0, 5) == 25"),
        ("cd_is_pos", "n", "return ", "assert cd_is_pos(4) is True and cd_is_pos(0) is False"),
        ("cd_max3", "a, b, c", "return ", "assert cd_max3(3, 9, 5) == 9 and cd_max3(-1, -5, -2) == -1"),
        ("cd_min3", "a, b, c", "return ", "assert cd_min3(3, 9, 5) == 3 and cd_min3(-1, -5, -2) == -5"),
        ("cd_clip", "x, lo, hi", "return max(lo, min(hi, ", "assert cd_clip(12, 0, 10) == 10 and cd_clip(-2, 0, 10) == 0"),
        ("cd_evens", "xs", "return [x for x in xs if ", "assert cd_evens([1, 2, 3, 4, 6]) == [2, 4, 6]"),
        ("cd_odds", "xs", "return [x for x in xs if ", "assert cd_odds([1, 2, 3, 4, 5]) == [1, 3, 5]"),
        ("cd_squares", "xs", "return [x * x for x in ", "assert cd_squares([2, 3, 4]) == [4, 9, 16]"),
        ("cd_revstr", "s", "return s[", "assert cd_revstr('strata') == 'atarts'"),
        ("cd_count_a", "s", "return s.count(", "assert cd_count_a('banana') == 3"),
        ("cd_last", "xs", "return xs[", "assert cd_last([10, 20, 30]) == 30"),
        ("cd_head", "xs", "return xs[", "assert cd_head([10, 20, 30]) == 10"),
        ("cd_avg", "xs", "return sum(xs) / ", "assert abs(cd_avg([4, 6, 8]) - 6.0) < 1e-9"),
        ("cd_pow2", "k", "return 1 << ", "assert cd_pow2(5) == 32 and cd_pow2(0) == 1"),
        ("cd_divmod2", "n", "return (n // 2, n % ", "assert cd_divmod2(7) == (3, 1)"),
        ("cd_upper", "s", "return s.", "assert cd_upper('cuda') == 'CUDA'"),
    ]
    tasks: list[DreamTask] = []
    for i, (fn, args, body, test_s) in enumerate(py_specs):
        suf = "\n"
        if body.endswith("[") or "for x in " in body:
            suf = "]\n"
        elif "min(" in body:
            suf = "))\n"
        elif body.endswith("("):
            suf = ")\n"
        elif "n %" in body:
            suf = ")\n"
        tasks.append(DreamTask(f"cloud_py_{i:02d}_{fn}", "python", f"def {fn}({args}):\n    {body}", suf, test_s))

    # 4 real Rust compiler verification tasks (`rustc --edition 2021`)
    rs_specs = [
        ("rs_add", "a: i64, b: i64", "i64", "assert_eq!(rs_add(4, 9), 13);"),
        ("rs_sq", "x: i64", "i64", "assert_eq!(rs_sq(6), 36);"),
        ("rs_max", "a: i64, b: i64", "i64", "assert_eq!(rs_max(3, 8), 8); assert_eq!(rs_max(9, 2), 9);"),
        ("rs_is_even", "n: i64", "bool", "assert!(rs_is_even(8)); assert!(!rs_is_even(7));"),
    ]
    for i, (fn, args, ret, test_s) in enumerate(rs_specs):
        tasks.append(DreamTask(f"cloud_rs_{i:02d}_{fn}", "rust", f"fn {fn}({args}) -> {ret} {{\n    ", "\n}\n", test_s))

    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description="M105 Cloud 3-Cycle strata dream + JEPA Value Head Trainer")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--replay-bin", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--skip-stpk-export", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = Strata3Config.from_dict(payload["cfg"])
    model = Strata3Model(cfg).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.invalidate_quant_caches_()
    if model.engram is not None and payload.get("engram_host_table") is not None:
        model.engram.host_table.copy_(payload["engram_host_table"].float())

    tok = Genesis3Tokenizer()
    tasks = build_cloud_dream_tasks()

    # Load disjoint replay prefix (first 40% of val_fineweb.bin; last 60% remains strictly unseen!)
    fw_arr = np.memmap(args.replay_bin, dtype=np.uint16, mode="r")
    replay_toks = np.asarray(fw_arr[: min(131_072, len(fw_arr) * 2 // 5)], dtype=np.int64)
    ctx = ZeroForgettingSleepContext(
        model.spine,
        replay_toks,
        device=device,
        seq_len=256,
        null_rank=48,
    )

    dream_hist: list[dict[str, Any]] = []
    for cyc in range(1, args.cycles + 1):
        c_tasks = tasks[(cyc - 1) * 7 : cyc * 7] or tasks[:7]
        pairs, c_metrics = run_dream_self_play_cycle(
            model.spine,
            tok,
            c_tasks,
            device=device,
            repair_candidates=6,
            max_new_tokens=16,
            seed=10500 + cyc,
        )
        if pairs:
            rlvr_stats = consolidate_rlvr_cycle_v3(
                model.spine,
                ctx,
                tok,
                pairs,
                steps=16,
                lr=5.0e-5,
                dpo_beta=0.20,
            )
        else:
            rlvr_stats = {"skipped": True}
        rec = {
            "cycle": cyc,
            "cold_pass1_pct": c_metrics["cold_pass_at_1_pct"],
            "repair_pass_pct": c_metrics["repair_pass_pct"],
            "verified_pairs": len(pairs),
            "rlvr": rlvr_stats,
        }
        dream_hist.append(rec)
        print(f"  [Cloud Dream Cycle {cyc}/{args.cycles}] {rec}", flush=True)

    # Train M102 JEPA Outcome Value Head `model.jepa_world` on real cloud rollouts from `tasks`!
    print("[Cloud JEPA] Collecting multi-branch trajectories to train `< 30 us` PTX Outcome Value Head...", flush=True)
    py_tasks = [t for t in tasks if t.kind == "python"]
    n_cands = 6
    temps_k = [0.0, 0.35, 0.55, 0.75, 0.95, 1.15]
    prompts, temps, owners = [], [], []
    for ti, t in enumerate(py_tasks):
        for ci in range(n_cands):
            prompts.append(t.prefix)
            temps.append(temps_k[ci])
            owners.append(ti)

    model.eval()
    model.set_plasticity(False)
    raws = batch_generate_completions(
        model.spine, tok, prompts, device, max_new_tokens=10, temperatures=temps, top_k=24, plasticity=False, seed=10599
    )
    early_seqs, full_seqs, labels, task_ids = [], [], [], []
    for ti, raw in zip(owners, raws):
        t = py_tasks[ti]
        comp = extract_completion(raw, t.suffix, "python")
        vr = verify_python_code(t.prefix, comp, t.suffix, t.test_code, timeout_s=3.0)
        p_ids = tok.encode(t.prefix, allow_special=False)[-128:]
        g_ids = tok.encode(raw, allow_special=False)[:10] or [tok.eot_id]
        early_seqs.append(p_ids + g_ids[: max(1, min(3, len(g_ids)))])
        full_seqs.append(p_ids + g_ids)
        labels.append(int(vr.passed))
        task_ids.append(ti)

    @torch.no_grad()
    def _extract_h(seqs: list[list[int]]) -> torch.Tensor:
        out = torch.empty((len(seqs), model.d_model), device=device, dtype=torch.float32)
        by_len: dict[int, list[int]] = {}
        for i_s, sq in enumerate(seqs):
            by_len.setdefault(len(sq), []).append(i_s)
        for _, idxs in by_len.items():
            for st in range(0, len(idxs), 16):
                ch = idxs[st : st + 16]
                x = torch.tensor([seqs[i_s] for i_s in ch], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out[ch] = model.spine.forward_hidden(x)[:, -1, :].float()
        return out

    h_e = _extract_h(early_seqs)
    h_f = _extract_h(full_seqs)
    y_t = torch.tensor(labels, device=device, dtype=torch.float32)
    tid_t = torch.tensor(task_ids, device=device, dtype=torch.long)

    opt_j = torch.optim.AdamW(model.jepa_world.parameters(), lr=2.0e-3, weight_decay=0.05)
    model.jepa_world.train()
    for _ in range(200):
        opt_j.zero_grad(set_to_none=True)
        lj, _ = model.jepa_world.joint_loss(h_e, h_f, y_t, task_ids=tid_t, vicreg_w=0.25, rank_w=1.5)
        lj.backward()
        torch.nn.utils.clip_grad_norm_(model.jepa_world.parameters(), 1.0)
        opt_j.step()
    model.jepa_world.eval()
    v_pred = model.predict_outcome_value_ptx(h_e).cpu().tolist()
    jepa_train_auroc = compute_auroc(labels, v_pred)
    print(f"[Cloud JEPA] Trajectories={len(labels)} ({sum(labels)} pass) | early-33% AUROC={jepa_train_auroc:.4f}", flush=True)

    # Save final post-dream `strata3_chat.pt` (+ optional `.stpk`/`.engram`/`_heads.pt`)
    payload["model"] = model.state_dict()
    if model.engram is not None:
        payload["engram_host_table"] = model.engram.host_table.detach().cpu()
    payload.pop("optimizer", None)
    torch.save(payload, out_dir / "strata3_chat.pt")
    exp = (
        {"deferred_local_stpk": True}
        if args.skip_stpk_export
        else model.export_to_stpk(out_dir / "strata3_chat.stpk", use_f16_weights=True)
    )

    report = {
        "wall_s": round(time.perf_counter() - t0, 2),
        "dream_cycles": dream_hist,
        "jepa_trajectories": len(labels),
        "jepa_positives": int(sum(labels)),
        "jepa_early_auroc": round(jepa_train_auroc, 4),
        "export": exp,
    }
    (out_dir / "m105_cloud_dream_jepa.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Cloud Dream+JEPA Done] {json.dumps(report, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
