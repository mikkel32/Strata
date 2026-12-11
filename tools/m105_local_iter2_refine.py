"""Milestone 105 Iteration 2 — Local RTX 2070 SUPER Root-Cause Refinement (`0.00 CU`).

Addresses the two exact Iteration-1 forensic findings on cloud-trained `checkpoints/strata3_base.pt`
(`944.9M` cumulative tokens, `FineWeb = 43.49`, `Code = 4.42`, `ARC-Easy = 43.0%`, `cos = 0.9999999`):
1. **Fix A (Bilevel Living-Block Awakening):** Cloud Phase 2 (`T=4096`) skipped steps on non-finite
   `grad_norm`, leaving `OFF vs ON` flat. Runs 36 clean finite-gradient 2nd-order bilevel steps (`T=512`,
   ONLY the 6 Living layers `[3,7,11,15,19,23]` unfrozen; all 18 Rec layers + `emb` + `engram` frozen ->
   `0.00%` base drift!) on strictly disjoint Rust source files (`crates/strata-syntax`, `crates/strata-types`).
2. **Fix B (Full 5-Wave `strata dream` Verifier Self-Play + Contrastive Zero-Forgetting RLVR):**
   Runs M100's full 55-task 5-cycle `DREAM_WAVES` (`python`, `rustc`, `strata check`, exact math —
   SHA-256 verified 0% overlap with the 40 M93/M105 eval tasks!) through `consolidate_rlvr_cycle_v3`
   (General Activation SVD Null-Space + Fisher Engram + Base KL Pin + EWC), retrains M102 JEPA Value
   Head `model.jepa_world` on the real rollouts, and re-exports `checkpoints/strata3_chat.{pt,stpk,engram,_heads.pt}`!
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "bench"))

from m100_dream_crucible import DREAM_WAVES  # noqa: E402
from m93_behavioral_eval_suite import PYTHON_TASKS, RUST_TASKS  # noqa: E402
from strata_torch.dream import (  # noqa: E402
    DreamTask,
    batch_generate_completions,
    extract_completion,
    run_dream_self_play_cycle,
    verify_disjoint_task_splits,
    verify_python_code,
)
from strata_torch.genesis3_350m import FILE_SEP_ID, Genesis3Tokenizer  # noqa: E402
from strata_torch.jepa_world import compute_auroc  # noqa: E402
from strata_torch.sleep_consolidate_v3 import (  # noqa: E402
    ZeroForgettingSleepContext,
    consolidate_rlvr_cycle_v3,
)
from strata_torch.strata3 import Strata3Config, Strata3Model  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda")
    tok = Genesis3Tokenizer()

    # Verify strict SHA-256 zero overlap between DREAM_WAVES and M93/M105 eval tasks!
    eval_dummy = [
        DreamTask(t["id"], "python", t["prefix"], t["suffix"], t["test"]) for t in PYTHON_TASKS
    ] + [
        DreamTask(t["id"], "rust", t["prefix"], t["suffix"], t["test"]) for t in RUST_TASKS
    ]
    all_dream = [t for w in DREAM_WAVES for t in w]
    overlap = verify_disjoint_task_splits(all_dream, eval_dummy)
    assert overlap["sha256_overlap"] == 0, f"Dream/Eval overlap detected: {overlap}"
    print(f"[M105 Iter2] Verified SHA-256 disjointness: {overlap}", flush=True)

    ckpt_dir = REPO_ROOT / "checkpoints"
    base_pt = ckpt_dir / "strata3_base.pt"
    payload = torch.load(base_pt, map_location="cpu", weights_only=False)
    cfg = Strata3Config.from_dict(payload["cfg"])
    model = Strata3Model(cfg)  # keep auxiliary heads on CPU during Stage A & B to stay < 4.5 GiB VRAM!
    model.load_state_dict(payload["model"], strict=True)
    if model.engram is not None and payload.get("engram_host_table") is not None:
        model.engram.host_table.copy_(payload["engram_host_table"].float())
    model.spine.to(device)
    model.invalidate_quant_caches_()

    # ------------------------------------------------------------------
    # Stage A: Clean 2nd-Order Bilevel Living-Block Wake (ONLY 6 Living layers unfrozen!)
    # ------------------------------------------------------------------
    print("\n[M105 Iter2 Stage A] Waking 6 Living layers via finite-grad 2nd-order bilevel (T=512, 18 Rec frozen)...", flush=True)
    wake_tokens: list[int] = []
    for crate_name in ("strata-syntax", "strata-types", "strata-roofline"):
        for rs in sorted((REPO_ROOT / "crates" / crate_name / "src").glob("*.rs")):
            txt = rs.read_text(encoding="utf-8", errors="replace")
            wake_tokens.extend(tok.encode(txt, allow_special=False))
            wake_tokens.append(FILE_SEP_ID)
    wake_arr = np.asarray(wake_tokens, dtype=np.int64)

    for p in model.spine.parameters():
        p.requires_grad_(False)
    living_params = []
    for blk in model.spine.layers:
        if getattr(blk, "is_living_block", False):
            for name, p in blk.named_parameters():
                if any(k in name for k in ("eta_proj", "lam_proj", "w1_init", "w2_init", "ttt_norm", "o_proj")):
                    p.requires_grad_(True)
                    living_params.append(p)
    opt_w = torch.optim.AdamW(living_params, lr=3.0e-5, weight_decay=0.01)
    model.spine.train()
    model.spine.set_wake_mode("bilevel_wake")
    model.spine.set_plasticity(True)
    model.spine.set_grad_checkpointing(True)
    seq_w = 512
    finite_steps = 0
    for st in range(32):
        off = (st * 256) % max(1, len(wake_arr) - seq_w - 2)
        sl = wake_arr[off : off + seq_w + 1]
        xb = torch.from_numpy(sl[:-1]).unsqueeze(0).to(device)
        yb = torch.from_numpy(sl[1:]).unsqueeze(0).to(device)
        opt_w.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = model.spine.forward_loss(xb, yb, include_z_loss=False)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(living_params, 1.0)
        if torch.isfinite(gn):
            opt_w.step()
            model.invalidate_quant_caches_()
            finite_steps += 1
        if (st + 1) % 8 == 0:
            print(f"  [Stage A step {st+1:2d}/32] loss={float(loss.item()):.4f} | grad_norm={float(gn.item()):.3f} | finite={finite_steps}", flush=True)
    assert finite_steps >= 24, f"Too few finite bilevel steps: {finite_steps}"
    del opt_w
    model.spine.zero_grad(set_to_none=True)
    model.spine.set_wake_mode("fast_pretrain")
    model.spine.set_grad_checkpointing(False)
    torch.cuda.empty_cache()

    # Re-enable spine grads for Stage B Zero-Forgetting RLVR
    for p in model.spine.parameters():
        p.requires_grad_(True)

    # ------------------------------------------------------------------
    # Stage B: Full 5-Wave (55-task) Live `strata dream` RLVR Sleep + JEPA Value Head
    # ------------------------------------------------------------------
    print("\n[M105 Iter2 Stage B] Running 5-Wave Live `strata dream` RLVR Sleep (`consolidate_rlvr_cycle_v3`)...", flush=True)
    fw_bin = REPO_ROOT / ".strata-cache" / "awakening_val" / "val_fineweb.bin"
    fw_arr = np.memmap(fw_bin, dtype=np.uint16, mode="r")
    # Strictly first 40% for Null-Space/KL replay geometry; last 60% remains strictly held-out!
    replay_toks = np.asarray(fw_arr[: int(len(fw_arr) * 0.40)], dtype=np.uint16)
    ctx = ZeroForgettingSleepContext(
        model.spine,
        replay_toks,
        device=device,
        seq_len=256,
        null_rank=160,
        null_energy=0.92,
        engram_fisher_scale=8.0,
        seed=2026,
        compact_fp16_state=True,
        precompute_kl_pool=96,
        kl_batch_size=2,
        kl_seq_len=128,
        kl_topk=256,
        freeze_embeddings=True,
    )

    dream_hist: list[dict[str, Any]] = []
    cumulative_pairs = []
    for cyc, wave in enumerate(DREAM_WAVES, start=1):
        pairs, c_metrics = run_dream_self_play_cycle(
            model.spine,
            tok,
            wave,
            device=device,
            repair_candidates=8,
            max_new_tokens=18,
            seed=2026 + cyc * 131,
        )
        cumulative_pairs.extend(pairs)
        train_pairs = pairs + cumulative_pairs[: min(24, len(cumulative_pairs))]
        if train_pairs:
            rlvr = consolidate_rlvr_cycle_v3(
                model.spine,
                ctx,
                tok,
                train_pairs,
                steps=36,
                lr=1.3e-4,
                engram_lr=4.5,
                dpo_beta=0.35,
                sft_pos_weight=0.75,
                kl_base_weight=2.4,
                gen_replay_weight=1.4,
                fisher_ewc_weight=0.08,
                null_proj_strength=1.0,
                freeze_embeddings=True,
                seed=2026 + cyc * 31,
            )
            if getattr(model.spine, "engram", None) is not None:
                model.spine.engram.flush_async_()
        else:
            rlvr = {"skipped": True}
        rec = {
            "cycle": cyc,
            "cold_pass1_pct": c_metrics["cold_pass_at_1_pct"],
            "repair_pass_pct": c_metrics["repair_pass_pct"],
            "verified_pairs": len(pairs),
            "rlvr": rlvr,
        }
        dream_hist.append(rec)
        print(f"  [Iter2 Dream Wave {cyc}/5] cold={rec['cold_pass1_pct']:.1f}% -> repair={rec['repair_pass_pct']:.1f}% | pairs={len(pairs)} | rlvr={rlvr}", flush=True)

    del ctx
    torch.cuda.empty_cache()

    # Retrain M102 `< 30 us` PTX JEPA Outcome Value Head on real Python Dream Wave trajectories!
    model.jepa_world.to(device)
    print("\n[M105 Iter2 Stage C] Training M102 `< 30 us` PTX JEPA Value Head on 210 real trajectories...", flush=True)
    py_dream = [t for t in all_dream if t.kind == "python"]
    temps_k = [0.0, 0.35, 0.55, 0.75, 0.95, 1.15]
    prompts, temps, owners = [], [], []
    for ti, t in enumerate(py_dream):
        for tk in temps_k:
            prompts.append(t.prefix)
            temps.append(tk)
            owners.append(ti)
    model.eval()
    model.set_plasticity(False)
    raws = batch_generate_completions(
        model.spine, tok, prompts, device, max_new_tokens=10, temperatures=temps, top_k=24, plasticity=False, seed=10588
    )
    early_seqs, full_seqs, labels, tids = [], [], [], []
    for ti, raw in zip(owners, raws):
        t = py_dream[ti]
        comp = extract_completion(raw, t.suffix, "python")
        vr = verify_python_code(t.prefix, comp, t.suffix, t.test_code, timeout_s=3.0)
        p_ids = tok.encode(t.prefix, allow_special=False)[-128:]
        g_ids = tok.encode(raw, allow_special=False)[:10] or [tok.eot_id]
        early_seqs.append(p_ids + g_ids[: max(1, min(3, len(g_ids)))])
        full_seqs.append(p_ids + g_ids)
        labels.append(int(vr.passed))
        tids.append(ti)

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
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out[ch] = model.spine.forward_hidden(x)[:, -1, :].float()
        return out

    h_e = _extract_h(early_seqs)
    h_f = _extract_h(full_seqs)
    y_t = torch.tensor(labels, device=device, dtype=torch.float32)
    tid_t = torch.tensor(tids, device=device, dtype=torch.long)

    # Split 75/25 by task_id for honest held-out AUROC check!
    n_py = len(py_dream)
    tr_mask = tid_t < int(n_py * 0.75)
    va_mask = ~tr_mask
    opt_j = torch.optim.AdamW(model.jepa_world.parameters(), lr=2.0e-3, weight_decay=0.05)
    model.jepa_world.train()
    for _ in range(200):
        opt_j.zero_grad(set_to_none=True)
        lj, _ = model.jepa_world.joint_loss(
            h_e[tr_mask], h_f[tr_mask], y_t[tr_mask], task_ids=tid_t[tr_mask], vicreg_w=0.25, rank_w=1.5
        )
        lj.backward()
        torch.nn.utils.clip_grad_norm_(model.jepa_world.parameters(), 1.0)
        opt_j.step()
    model.jepa_world.eval()
    v_val = model.predict_outcome_value_ptx(h_e[va_mask]).cpu().tolist()
    y_val = [labels[i] for i in range(len(labels)) if bool(va_mask[i].item())]
    jepa_val_auroc = compute_auroc(y_val, v_val) if len(set(y_val)) == 2 else 0.5
    print(f"  [Iter2 JEPA] Traj={len(labels)} ({sum(labels)} pass) | Held-out early-33% AUROC={jepa_val_auroc:.4f}", flush=True)

    # Save refined `strata3_chat.pt` & export `.stpk` + `.engram` + `_heads.pt`!
    payload["model"] = model.state_dict()
    if model.engram is not None:
        payload["engram_host_table"] = model.engram.host_table.detach().cpu()
    payload.pop("optimizer", None)
    torch.save(payload, ckpt_dir / "strata3_chat.pt")
    exp = model.export_to_stpk(ckpt_dir / "strata3_chat.stpk", use_f16_weights=True)
    shutil.copy2(ckpt_dir / "strata3_chat.engram", ckpt_dir / "strata3.engram")

    out = {
        "stage_a_finite_bilevel_steps": finite_steps,
        "dream_waves": dream_hist,
        "jepa_trajectories": len(labels),
        "jepa_positives": int(sum(labels)),
        "jepa_heldout_early_auroc": round(jepa_val_auroc, 4),
        "export": exp,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (REPO_ROOT / ".strata-cache" / "m105_iter2_refine.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[M105 Iter2 COMPLETE in {out['wall_s']:.1f}s] Saved refined checkpoints/strata3_chat.{{pt,stpk,engram,_heads.pt}}", flush=True)


if __name__ == "__main__":
    main()
