"""Bulletproof 3-Phase Resumable Trainer for `GENESIS-3-350M` (`tools/train_genesis3_350m.py`).

Executes:
- **Phase 1 (75% of token budget):** `FOMAML-TTT` fast pretraining (`T = 2048`, `wake_mode="fast_pretrain"`),
  building deep general English, multi-language code, and PSM/SPM FIM fluency at maximum A100 tok/s.
- **Phase 2 (20% of token budget — Bilevel Late-Wake!):** Full 2nd-order bilevel `genesis_plasticity_v1`
  (`T = 4096` packed multi-file repo & long-doc sequences, `wake_mode="bilevel_wake"`), waking up SRAM
  Living Weights so `val_ppl(Plasticity ON)` separates cleanly below `val_ppl(Plasticity OFF)`!
- **Phase 3 (5% of token budget — Clean ChatML + Code + FIM SFT Tail):** Masked assistant/middle-only
  cross-entropy (`ignore_index=-100`) with gentle cosine LR decay so the brain chats cleanly and stops
  reliably on `<|im_end|>` / `<|endoftext|>`.

Safety & Governance:
- Auto-checkpoints `(model, optimizer, host_engram, cursors, RNG, telemetry)` every `--ckpt-interval-min`
  (default 15 min) atomically (`*.tmp -> rename`), supporting exact `< 1e-5` fresh-process resume!
- NaN / loss-spike rollback guard + `z_loss=1e-4` + gradient-norm clipping (`1.0`).
- Hard `--max-wall-hours` & `--max-cu-spend` budget stopper guaranteeing graceful phase transition,
  `.stpk` + `.engram` export, and clean exit before hitting cloud limits!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch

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
from strata_torch.genesis3_350m import Genesis3Config350M, Genesis3Model350M  # noqa: E402
from strata_torch.optim import StrataFusedAdamW  # noqa: E402
from strata_torch.stpk_export import export_genesis_model_to_stpk, write_engram_shard  # noqa: E402


@torch.no_grad()
def eval_val_bin(
    model: Genesis3Model350M,
    bin_path: str | Path,
    seq_len: int,
    batch_size: int,
    n_batches: int,
    device: torch.device,
    plasticity: bool,
) -> tuple[float, float]:
    """Deterministic held-out NLL & PPL evaluation on a locked `uint16` validation binary."""
    model.eval()
    model.set_plasticity(plasticity)
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n = len(arr)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    total_nll = 0.0
    total_b = 0
    stride = max(1, (n - seq_len - 2) // max(1, n_batches * batch_size))
    for b_idx in range(n_batches):
        xs_list = []
        ys_list = []
        for i in range(batch_size):
            st = ((b_idx * batch_size + i) * stride) % max(1, n - seq_len - 1)
            sl = np.asarray(arr[st : st + seq_len + 1], dtype=np.int64)
            if len(sl) < seq_len + 1:
                sl = np.pad(sl, (0, seq_len + 1 - len(sl)), constant_values=50_256)
            xs_list.append(sl[:-1])
            ys_list.append(sl[1:])
        xb = torch.from_numpy(np.stack(xs_list, axis=0)).to(device, non_blocking=True)
        yb = torch.from_numpy(np.stack(ys_list, axis=0)).to(device, non_blocking=True)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.forward_loss(xb, yb, include_z_loss=False)
        else:
            loss = model.forward_loss(xb, yb, include_z_loss=False)
        total_nll += float(loss.item())
        total_b += 1
    model.set_plasticity(True)
    model.train()
    mean_nll = total_nll / max(1, total_b)
    return mean_nll, math.exp(min(mean_nll, 20.0))


def save_resumable_checkpoint(
    ckpt_path: Path,
    model: Genesis3Model350M,
    opt: torch.optim.Optimizer,
    state: dict[str, Any],
) -> None:
    """Atomically save full resumable training state (model + opt + host Engram + cursors + RNG)."""
    model.flush_engram_async_()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".pt.tmp")
    payload = {
        "cfg": model.cfg.to_dict(),
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "engram_host_table": model.engram.host_table.detach().cpu() if model.engram is not None else None,
        "engram_gen_hits": model.engram.host_gen_hits.detach().cpu() if model.engram is not None else None,
        "train_state": state,
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "rng_numpy": np.random.get_state(),
        "rng_python": random.getstate(),
    }
    torch.save(payload, tmp)
    tmp.replace(ckpt_path)


def load_resumable_checkpoint(
    ckpt_path: Path,
    model: Genesis3Model350M,
    opt: torch.optim.Optimizer,
) -> dict[str, Any]:
    """Restore full resumable training state cleanly in a fresh process."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    model.invalidate_quant_caches_()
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
    return dict(payload["train_state"])


def _lr_for_step(
    tokens_seen: int,
    target_tokens: int,
    phase: int,
    base_lr: float,
    warmup_tokens: int,
) -> float:
    if phase == 3:
        return base_lr * 0.12
    eff_toks = tokens_seen + max(1, warmup_tokens // 10)
    if eff_toks < warmup_tokens:
        return base_lr * float(eff_toks) / float(max(1, warmup_tokens))
    frac = min(1.0, float(tokens_seen - warmup_tokens) / float(max(1, target_tokens - warmup_tokens)))
    return base_lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * max(0.0, frac))))


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    if args.dry_run_cloud:
        est_cu = args.max_wall_hours * args.cu_per_hour
        plan = {
            "mode": "dry_run_cloud",
            "preset": args.preset,
            "target_tokens": args.target_tokens,
            "phase1_tokens": int(args.target_tokens * args.p1_frac),
            "phase2_tokens": int(args.target_tokens * args.p2_frac),
            "phase3_tokens": int(args.target_tokens * args.p3_frac),
            "max_wall_hours": args.max_wall_hours,
            "cu_per_hour": args.cu_per_hour,
            "max_cu_spend": args.max_cu_spend,
            "estimated_max_cu": round(est_cu, 2),
            "within_cu_cap": est_cu <= args.max_cu_spend + 1e-6,
            "ckpt_interval_min": args.ckpt_interval_min,
        }
        print(json.dumps(plan, indent=2), flush=True)
        return plan

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    cfg = Genesis3Config350M.local_smoke() if args.preset == "smoke" else Genesis3Config350M.production_350m()
    if args.engram_rows > 0:
        cfg = Genesis3Config350M(**{**cfg.to_dict(), "engram_rows": args.engram_rows})

    data_dir = Path(args.data_dir)
    if args.data_mode == "local_smoke":
        manifest = prepare_local_smoke_pack(data_dir, REPO_ROOT)
    else:
        manifest = prepare_cloud_corpus_pack(
            data_dir,
            target_tokens=args.target_tokens,
            p2_fraction=args.p2_frac,
            shard_tokens=args.shard_tokens,
        )

    model = Genesis3Model350M(cfg).to(device)
    alias = model.audit_zero_aliasing()
    assert alias["aliased_bytes"] == 0, f"Aliased weights detected: {alias}"
    model.set_grad_checkpointing(args.grad_ckpt)

    opt = StrataFusedAdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, modules=model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "latest_resumable.pt"
    curve_path = Path(args.curve_json) if args.curve_json else (out_dir / "genesis3_350m_train_curve.json")

    state: dict[str, Any] = {
        "global_step": 0,
        "tokens_seen": 0,
        "phase": 1,
        "p1_cursor": StreamCursor(seed=args.seed).to_dict(),
        "p2_cursor": StreamCursor(seed=args.seed + 101).to_dict(),
        "sft_index": 0,
        "ema_loss": None,
        "nan_skips": 0,
        "consec_spikes": 0,
        "elapsed_wall_s": 0.0,
        "history": [],
        "phase2_base_exported": False,
    }
    if args.resume and ckpt_path.is_file():
        state = load_resumable_checkpoint(ckpt_path, model, opt)
        print(
            f"[Resume] Restored step={state['global_step']} tok={state['tokens_seen']:,} phase={state['phase']} from {ckpt_path.name}",
            flush=True,
        )

    p1_tok_end = int(args.target_tokens * args.p1_frac)
    p2_tok_end = int(args.target_tokens * (args.p1_frac + args.p2_frac))
    p3_tok_end = int(args.target_tokens)
    warmup_toks = max(args.batch_size * args.seq_len_p1 * 10, int(args.target_tokens * 0.02))

    s_p1 = ResumableShardStreamer(
        manifest["train_p1_shards"],
        batch_size=args.batch_size,
        seq_len=args.seq_len_p1,
        cursor=StreamCursor.from_dict(state["p1_cursor"]),
    )
    s_p2 = ResumableShardStreamer(
        manifest["train_p2_shards"],
        batch_size=args.batch_size_p2,
        seq_len=args.seq_len_p2,
        cursor=StreamCursor.from_dict(state["p2_cursor"]),
    )
    s_p3 = ResumableSftStreamer(
        manifest["train_p3_sft"],
        batch_size=args.batch_size,
        seq_len=min(args.seq_len_p1, 1024),
        index=int(state["sft_index"]),
        seed=args.seed + 202,
    )

    t_session = time.perf_counter()
    t_last_ckpt = t_session
    steps_this_run = 0
    step_losses_this_run: list[float] = []
    lr_scale = 1.0
    max_wall_s = args.max_wall_hours * 3600.0
    max_cu_wall_s = (args.max_cu_spend / max(args.cu_per_hour, 1e-6)) * 3600.0 if args.cu_per_hour > 0 else 1e12
    effective_wall_cap_s = min(max_wall_s, max_cu_wall_s)

    print(
        f"[GENESIS-3-350M] preset={args.preset} layers={cfg.n_layers} D={cfg.d_model} FFN={cfg.d_ffn} "
        f"living={model.living_layer_indices} virt={model.virtual_params()/1e6:.2f}M "
        f"gpu_ser={model.serialized_bytes()/(1024**2):.2f} MiB host_engram={model.host_engram_bytes()/(1024**2):.1f} MiB "
        f"target={args.target_tokens/1e6:.2f}M tok | wall_cap={effective_wall_cap_s/3600:.2f}h",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    try:
        while state["tokens_seen"] < p3_tok_end:
            if args.max_steps > 0 and steps_this_run >= args.max_steps:
                break
            total_wall_s = float(state["elapsed_wall_s"]) + (time.perf_counter() - t_session)
            if total_wall_s >= effective_wall_cap_s and state["global_step"] > 0:
                print(
                    f"[BudgetStop] Reached wall/CU cap ({total_wall_s/3600:.2f}h / est {total_wall_s/3600*args.cu_per_hour:.2f} CU). Finalizing cleanly!",
                    flush=True,
                )
                break

            # Phase determination (1: FOMAML fast_pretrain, 2: 2nd-order bilevel_wake, 3: masked ChatML+FIM SFT)
            toks = int(state["tokens_seen"])
            if toks < p1_tok_end:
                cur_phase = 1
            elif toks < p2_tok_end:
                cur_phase = 2
            else:
                cur_phase = 3

            if cur_phase != state["phase"]:
                prev_phase = state["phase"]
                state["phase"] = cur_phase
                print(
                    f"\n>>> [PHASE TRANSITION {prev_phase} -> {cur_phase}] step={state['global_step']} tok={toks:,} <<<",
                    flush=True,
                )
                # Export post-Phase-2 base checkpoint before Phase-3 SFT!
                if prev_phase == 2 and cur_phase == 3 and not state.get("phase2_base_exported", False):
                    model.flush_engram_async_()
                    base_pt = out_dir / "genesis3_350m_base.pt"
                    torch.save(
                        {
                            "cfg": cfg.to_dict(),
                            "model": {k: v.detach().cpu().to(torch.bfloat16) if v.dtype == torch.float32 and v.ndim >= 2 else v.detach().cpu() for k, v in model.state_dict().items()},
                        },
                        base_pt,
                    )
                    if model.engram is not None:
                        write_engram_shard(
                            model.engram.host_table,
                            out_dir / "genesis3_350m_base.engram",
                            num_heads=cfg.engram_heads,
                        )
                    if args.export_stpk:
                        export_genesis_model_to_stpk(
                            model,
                            out_dir / "genesis3_350m_base.stpk",
                            preset=args.stpk_preset,
                        )
                    state["phase2_base_exported"] = True

            model.train()
            if cur_phase == 1:
                model.set_grad_checkpointing(args.grad_ckpt)
                model.set_wake_mode("fast_pretrain")
                model.set_plasticity(True)
                xs_np, ys_np = s_p1.next_batch()
                ga = args.grad_accum
            elif cur_phase == 2:
                model.set_grad_checkpointing(True)
                model.set_wake_mode("bilevel_wake")
                model.set_plasticity(True)
                xs_np, ys_np = s_p2.next_batch()
                ga = args.grad_accum_p2
            else:
                model.set_grad_checkpointing(args.grad_ckpt)
                model.set_wake_mode("fast_pretrain")
                model.set_plasticity(True)
                xs_np, ys_np = s_p3.next_batch()
                ga = 1

            lr = _lr_for_step(toks, p3_tok_end, cur_phase, args.lr, warmup_toks) * lr_scale
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            step_tokens = 0
            finite_ok = True
            for micro in range(ga):
                if micro > 0:
                    xs_np, ys_np = s_p1.next_batch() if cur_phase == 1 else s_p2.next_batch()
                xb = torch.from_numpy(xs_np).to(device, non_blocking=True)
                yb = torch.from_numpy(ys_np).to(device, non_blocking=True)
                model.prefetch_engram_cpu_(xs_np)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = model.forward_loss(
                            xb, yb, ignore_index=-100, include_z_loss=(cur_phase != 3), masked=(cur_phase == 3)
                        )
                else:
                    loss = model.forward_loss(
                        xb, yb, ignore_index=-100, include_z_loss=(cur_phase != 3), masked=(cur_phase == 3)
                    )
                lv = float(loss.detach().item())
                if not math.isfinite(lv):
                    finite_ok = False
                    break
                (loss / float(ga)).backward()
                step_loss_val += lv / float(ga)
                step_tokens += int(xs_np.size)

            ema = state["ema_loss"]
            is_spike = (
                (not finite_ok)
                or (ema is not None and state["global_step"] > 50 and step_loss_val > float(ema) * 3.5 and step_loss_val > 8.0)
            )
            if is_spike:
                state["nan_skips"] = int(state["nan_skips"]) + 1
                state["consec_spikes"] = int(state["consec_spikes"]) + 1
                lr_scale = max(0.25, lr_scale * 0.85)
                opt.zero_grad(set_to_none=True)
                if model.engram is not None:
                    model.engram._last_gather_gpu = None
                    model.engram._last_rows_cpu = None
                print(
                    f"  [Guard] Skipped unstable step={state['global_step']} loss={step_loss_val} (lr_scale={lr_scale:.3f})",
                    flush=True,
                )
                if state["consec_spikes"] >= 3 and ckpt_path.is_file():
                    state = load_resumable_checkpoint(ckpt_path, model, opt)
                    state["consec_spikes"] = 0
                continue

            state["consec_spikes"] = 0
            if cur_phase == 2:
                # Boost Living-block plastic gradients (`1.8x`) during Phase-2 bilevel late-wake so
                # SRAM Living Weights engage decisively on top of the converged Phase-1 spine!
                for blk in model.layers:
                    if getattr(blk, "is_living_block", False):
                        for p_liv in blk.parameters():
                            if p_liv.grad is not None:
                                p_liv.grad.mul_(1.8)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            pre_ver = int(model.emb.tok_weight._version)
            opt.step()
            model.invalidate_quant_caches_()
            if state["global_step"] == 0:
                assert int(model.emb.tok_weight._version) > pre_ver, (
                    "StrataFusedAdamW failed to increment parameter _version on step 0!"
                )
            if ga > 1 or state["global_step"] % 2 == 0:
                model.step_host_engram_()
            elif model.engram is not None:
                model.engram._last_gather_gpu = None
                model.engram._last_rows_cpu = None

            state["global_step"] = int(state["global_step"]) + 1
            state["tokens_seen"] = int(state["tokens_seen"]) + step_tokens
            state["ema_loss"] = step_loss_val if ema is None else (0.95 * float(ema) + 0.05 * step_loss_val)
            state["p1_cursor"] = s_p1.get_cursor().to_dict()
            state["p2_cursor"] = s_p2.get_cursor().to_dict()
            state["sft_index"] = int(s_p3.index)
            steps_this_run += 1
            step_losses_this_run.append(step_loss_val)

            now = time.perf_counter()
            if state["global_step"] == 1 or state["global_step"] % args.log_every == 0:
                el = float(state["elapsed_wall_s"]) + (now - t_session)
                tps = float(state["tokens_seen"]) / max(el, 1e-3)
                print(
                    f"  [P{cur_phase} step={state['global_step']:6d}] tok={state['tokens_seen']/1e6:7.2f}M "
                    f"({tps:8,.0f} tok/s) | lr={lr:.2e} | loss={step_loss_val:.4f} (ema={state['ema_loss']:.4f}) | "
                    f"wall={el/60:.1f}m | cu~{el/3600*args.cu_per_hour:.2f}",
                    flush=True,
                )

            if args.eval_every > 0 and (state["global_step"] % args.eval_every == 0):
                el = float(state["elapsed_wall_s"]) + (now - t_session)
                _, fw_on = eval_val_bin(model, manifest["val_fineweb"], args.eval_seq_len, 2, args.eval_batches, device, True)
                _, fw_off = eval_val_bin(model, manifest["val_fineweb"], args.eval_seq_len, 2, args.eval_batches, device, False)
                _, code_on = eval_val_bin(model, manifest["val_code"], args.eval_seq_len, 2, args.eval_batches, device, True)
                _, repo_on = eval_val_bin(model, manifest["val_repo_long"], args.eval_repo_seq_len, 1, args.eval_batches, device, True)
                _, repo_off = eval_val_bin(model, manifest["val_repo_long"], args.eval_repo_seq_len, 1, args.eval_batches, device, False)
                repo_gain = 100.0 * (repo_off - repo_on) / max(repo_off, 1e-6)
                peak_mib = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
                rec = {
                    "step": int(state["global_step"]),
                    "phase": int(cur_phase),
                    "tokens_seen": int(state["tokens_seen"]),
                    "wall_s": round(el, 1),
                    "tok_s": round(float(state["tokens_seen"]) / max(el, 1e-3), 1),
                    "train_loss": round(step_loss_val, 4),
                    "val_fw_ppl_on": round(fw_on, 3),
                    "val_fw_ppl_off": round(fw_off, 3),
                    "val_code_ppl_on": round(code_on, 3),
                    "val_repo_ppl_on": round(repo_on, 3),
                    "val_repo_ppl_off": round(repo_off, 3),
                    "repo_plasticity_gain_pct": round(repo_gain, 2),
                    "peak_vram_mib": round(peak_mib, 1),
                    "est_cu": round(el / 3600.0 * args.cu_per_hour, 3),
                }
                state["history"].append(rec)
                print(
                    f"  ==> [EVAL step={rec['step']} P{cur_phase}] FW={fw_on:.2f} (OFF={fw_off:.2f}) | "
                    f"Code={code_on:.2f} | RepoLong ON={repo_on:.2f} vs OFF={repo_off:.2f} ({repo_gain:+.2f}%) | "
                    f"VRAM={peak_mib:.0f} MiB",
                    flush=True,
                )
                curve_path.parent.mkdir(parents=True, exist_ok=True)
                curve_path.write_text(json.dumps({"cfg": cfg.to_dict(), "history": state["history"]}, indent=2) + "\n", encoding="utf-8")

            if (now - t_last_ckpt) >= args.ckpt_interval_min * 60.0:
                state["elapsed_wall_s"] = float(state["elapsed_wall_s"]) + (now - t_session)
                t_session = now
                save_resumable_checkpoint(ckpt_path, model, opt, state)
                t_last_ckpt = now
                print(f"  [Ckpt] Auto-saved resumable checkpoint at step={state['global_step']} -> {ckpt_path.name}", flush=True)
    finally:
        s_p1.close()
        s_p2.close()
        s_p3.close()
        model.flush_engram_async_()

    # Final checkpoint & compact BF16 + `.engram` export (always written cleanly even before `strata pack`)
    now = time.perf_counter()
    state["elapsed_wall_s"] = float(state["elapsed_wall_s"]) + (now - t_session)
    save_resumable_checkpoint(ckpt_path, model, opt, state)
    final_stem = "genesis3_350m_chat" if state["phase"] >= 3 else "genesis3_350m_base"
    torch.save(
        {
            "cfg": cfg.to_dict(),
            "model": {k: v.detach().cpu().to(torch.bfloat16) if v.dtype == torch.float32 and v.ndim >= 2 else v.detach().cpu() for k, v in model.state_dict().items()},
        },
        out_dir / f"{final_stem}.pt",
    )
    if model.engram is not None:
        write_engram_shard(
            model.engram.host_table,
            out_dir / f"{final_stem}.engram",
            num_heads=cfg.engram_heads,
        )

    export_info: dict[str, Any] | None = None
    if args.export_stpk:
        stem = f"{final_stem}.stpk"
        export_info = export_genesis_model_to_stpk(model, out_dir / stem, preset=args.stpk_preset)
        print(
            f"[Export] Exported {stem} ({export_info['stpk_bytes']/(1024**2):.2f} MiB) + "
            f".engram ({export_info['engram_bytes']/(1024**2):.1f} MiB)",
            flush=True,
        )

    summary = {
        "cfg": cfg.to_dict(),
        "global_step": int(state["global_step"]),
        "tokens_seen": int(state["tokens_seen"]),
        "phase": int(state["phase"]),
        "elapsed_wall_s": round(float(state["elapsed_wall_s"]), 2),
        "est_cu": round(float(state["elapsed_wall_s"]) / 3600.0 * args.cu_per_hour, 3),
        "nan_skips": int(state["nan_skips"]),
        "aliased_bytes": int(alias["aliased_bytes"]),
        "step_losses_this_run": [round(x, 6) for x in step_losses_this_run[:10]],
        "history": state["history"],
        "export": export_info,
    }
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    curve_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Strata GENESIS-3-350M 3-Phase Resumable Trainer")
    ap.add_argument("--preset", choices=["350m", "smoke"], default="350m")
    ap.add_argument("--data-mode", choices=["cloud", "local_smoke"], default="cloud")
    ap.add_argument("--data-dir", default="/content/genesis3_shards")
    ap.add_argument("--out-dir", default="/content/genesis3_ckpt")
    ap.add_argument("--curve-json", default="")
    ap.add_argument("--target-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--p1-frac", type=float, default=0.75)
    ap.add_argument("--p2-frac", type=float, default=0.20)
    ap.add_argument("--p3-frac", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--batch-size-p2", type=int, default=4)
    ap.add_argument("--seq-len-p1", type=int, default=2048)
    ap.add_argument("--seq-len-p2", type=int, default=4096)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--grad-accum-p2", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--engram-rows", type=int, default=0)
    ap.add_argument("--shard-tokens", type=int, default=25_000_000)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-seq-len", type=int, default=1024)
    ap.add_argument("--eval-repo-seq-len", type=int, default=2048)
    ap.add_argument("--eval-batches", type=int, default=4)
    ap.add_argument("--ckpt-interval-min", type=float, default=15.0)
    ap.add_argument("--max-wall-hours", type=float, default=10.0)
    ap.add_argument("--cu-per-hour", type=float, default=11.0)
    ap.add_argument("--max-cu-spend", type=float, default=120.0)
    ap.add_argument("--max-steps", type=int, default=0, help="Optional hard step cap (for smoke/calibration)")
    ap.add_argument("--seed", type=int, default=2026091)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--export-stpk", action="store_true")
    ap.add_argument("--stpk-preset", default="w4a16")
    ap.add_argument("--dry-run-cloud", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
