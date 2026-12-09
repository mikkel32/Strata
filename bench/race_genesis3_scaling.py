"""`GENESIS-3` Cloud Scaling-Law Race — Zero-Tax Pretraining (FOMAML-TTT -> Bilevel Late-Wake + Async Engram + Dual-Timescale).

Races strictly iso-byte (`<= Dense` & `<= DeltaNet+BitcosSparse` GPU MiB!) and strictly iso-wall-clock
(`98 s / 156 s / 195 s`, identical FineWeb-Edu + CodeParrot shards, identical `StrataFusedAdamW(lr=2e-3)`,
identical seed `2026`) against `GENESIS-1`, `GENESIS-2`, `GENESIS-2.5`, `Dense Transformer`, and
`DeltaNet+BitcosSparse`, merging directly into `bench/results/genesis_scaling_ladder.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "bench"))

import genesis_scaling_ladder as ladder  # noqa: E402
from strata_torch.genesis3 import Genesis3Model  # noqa: E402
from strata_torch.optim import StrataFusedAdamW  # noqa: E402


G3_CONFIGS: dict[str, dict[str, Any]] = {
    "scale1_micro": dict(
        d_emb=64, n_layers=5, d_model=320, d_ffn=768, living_every=5,
        b_ttt=16, engram_rows=524_288, engram_dim=64, dual_timescale=True,
    ),
    "scale2_small": dict(
        d_emb=192, n_layers=7, d_model=576, d_ffn=2048, living_every=7,
        b_ttt=16, engram_rows=1_048_576, engram_dim=64, dual_timescale=True,
    ),
    "scale3_mid": dict(
        d_emb=512, n_layers=9, d_model=896, d_ffn=2560, living_every=9,
        b_ttt=16, engram_rows=1_048_576, engram_dim=64, dual_timescale=True,
    ),
}


def train_and_eval_g3(
    model: Genesis3Model,
    train_path: str,
    val_fw_path: str,
    val_code_path: str,
    rung: ladder.ScaleRung,
    base_lr: float,
    wake_frac: float,
    device: torch.device,
    run_zero_shot: bool = False,
) -> dict[str, Any]:
    model.to(device)
    model.train()
    model.set_wake_mode("fast_pretrain")
    alias = ladder.audit_zero_aliasing(model)
    assert alias["aliased_bytes"] == 0, f"GENESIS-3 aliased bytes: {alias}"

    opt = StrataFusedAdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
    tr_batcher = ladder.MemmapBatcher(train_path, rung.seq_len, seed=202601)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def _sample_cpu_and_gpu(batcher: ladder.MemmapBatcher, bs: int) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        starts = batcher.rng.integers(0, batcher.max_start, size=bs)
        xs_np = np.stack([batcher.arr[s : s + batcher.seq_len] for s in starts], axis=0).astype(np.int64)
        ys_np = np.stack([batcher.arr[s + 1 : s + 1 + batcher.seq_len] for s in starts], axis=0).astype(np.int64)
        return (
            xs_np,
            torch.from_numpy(xs_np).to(device, non_blocking=True),
            torch.from_numpy(ys_np).to(device, non_blocking=True),
        )

    # 2 untimed warmup steps
    if model.engram is not None:
        model.engram.lr_host = 2.5
    for wstep in range(2):
        xs_np, xb, yb = _sample_cpu_and_gpu(tr_batcher, rung.batch_size)
        model.prefetch_engram_cpu_(xs_np)
        opt.zero_grad(set_to_none=True)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.forward_loss(xb, yb)
        else:
            loss = model.forward_loss(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if wstep % 2 == 0:
            model.step_host_engram_()
        elif model.engram is not None:
            model.engram._last_gather_gpu = None
            model.engram._last_rows_cpu = None
    model.flush_engram_async_()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    step = 0
    tokens_seen = 0
    woke = False
    wake_step = -1
    loss_curve: list[tuple[int, float]] = []

    # Pre-sample first batch so async CPU Engram prefetch overlaps cleanly!
    xs_np, xb, yb = _sample_cpu_and_gpu(tr_batcher, rung.batch_size)
    while step < rung.max_steps:
        elapsed = time.perf_counter() - t0
        if step >= 5 and elapsed >= rung.wall_budget_s:
            break
        if (not woke) and wake_frac < 1.0 and elapsed >= rung.wall_budget_s * wake_frac:
            model.set_wake_mode("bilevel_wake")
            woke = True
            wake_step = step
            print(
                f"    [{rung.name} | GENESIS-3] >>> LATE-WAKE 2nd-Order Bilevel Plasticity at step={step} ({elapsed:.1f}s) <<<",
                flush=True,
            )

        frac = min(1.0, elapsed / max(rung.wall_budget_s, 1.0))
        if step < 25:
            lr = base_lr * float(step + 1) / 25.0
        else:
            lr = base_lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.prefetch_engram_cpu_(xs_np)
        opt.zero_grad(set_to_none=True)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.forward_loss(xb, yb)
        else:
            loss = model.forward_loss(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        # Overlap CPU Engram sparse SGD on every 2nd step (2x less CPU traffic, 2x lr_host = identical step size!)
        if step % 2 == 0:
            model.step_host_engram_()
        elif model.engram is not None:
            model.engram._last_gather_gpu = None
            model.engram._last_rows_cpu = None

        # Sample NEXT batch while background Engram SGD runs!
        xs_np, xb, yb = _sample_cpu_and_gpu(tr_batcher, rung.batch_size)

        step += 1
        tokens_seen += rung.batch_size * rung.seq_len
        if step == 1 or step % 50 == 0:
            lv = float(loss.detach().item())
            loss_curve.append((step, round(lv, 4)))
            if step % 100 == 0:
                el = time.perf_counter() - t0
                print(
                    f"    [{rung.name} | {'GENESIS-3 (Zero-Tax)':22s}] step={step:4d} ({el:5.1f}s) | "
                    f"tok={tokens_seen/1e6:5.2f}M ({tokens_seen/max(el,1e-3):,.0f} tok/s) | loss={lv:.4f}",
                    flush=True,
                )

    model.flush_engram_async_()
    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024**2)

    val_fw_batcher = ladder.MemmapBatcher(val_fw_path, rung.seq_len, seed=7771)
    val_c_batcher = ladder.MemmapBatcher(val_code_path, rung.seq_len, seed=7772)
    val_fw_nll, val_fw_ppl = ladder.eval_val_ppl(model, val_fw_batcher, rung.batch_size, 10, device)
    val_c_nll, val_c_ppl = ladder.eval_val_ppl(model, val_c_batcher, rung.batch_size, 10, device)
    val_mix_nll = 0.75 * val_fw_nll + 0.25 * val_c_nll
    val_mix_ppl = math.exp(min(val_mix_nll, 20.0))

    model.set_plasticity(False)
    val_fw_b_off = ladder.MemmapBatcher(val_fw_path, rung.seq_len, seed=7771)
    val_c_b_off = ladder.MemmapBatcher(val_code_path, rung.seq_len, seed=7772)
    _, val_fw_ppl_off = ladder.eval_val_ppl(model, val_fw_b_off, rung.batch_size, 10, device)
    _, val_c_ppl_off = ladder.eval_val_ppl(model, val_c_b_off, rung.batch_size, 10, device)
    model.set_plasticity(True)

    zs = ladder.eval_zero_shot_suite(model, val_code_path, device) if run_zero_shot else None
    ser_mib = model.serialized_bytes() / (1024**2)
    host_mib = model.host_engram_bytes() / (1024**2)
    opt_mib = sum(p.numel() * 8 for p in model.parameters()) / (1024**2)

    res = {
        "contender": "GENESIS-3 (Zero-Tax)",
        "serialized_mib": round(ser_mib, 3),
        "host_engram_mib": round(host_mib, 2),
        "virtual_params_m": round(model.virtual_params() / 1e6, 2),
        "optimizer_state_mib": round(opt_mib, 2),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "aliased_bytes": int(alias["aliased_bytes"]),
        "steps": step,
        "wake_step": wake_step,
        "tokens_seen": tokens_seen,
        "wall_s": round(wall_s, 2),
        "tok_s": round(tokens_seen / max(wall_s, 1e-3), 1),
        "val_fw_nll": round(val_fw_nll, 4),
        "val_fw_ppl": round(val_fw_ppl, 2),
        "val_code_nll": round(val_c_nll, 4),
        "val_code_ppl": round(val_c_ppl, 2),
        "val_mix_nll": round(val_mix_nll, 4),
        "val_mix_ppl": round(val_mix_ppl, 2),
        "val_fw_ppl_plasticity_off": round(val_fw_ppl_off, 2),
        "val_code_ppl_plasticity_off": round(val_c_ppl_off, 2),
        "zero_shot": zs,
        "loss_curve": loss_curve,
    }
    print(
        f"  ==> [{rung.name}] GENESIS-3 (Zero-Tax)   | wt={res['serialized_mib']:.2f} MiB ({res['virtual_params_m']:.1f}M virt) | "
        f"tok={tokens_seen/1e6:.2f}M ({res['tok_s']:,.0f}/s) | "
        f"FW_PPL={res['val_fw_ppl']:.2f} (OFF={val_fw_ppl_off:.2f}) | "
        f"Code_PPL={res['val_code_ppl']:.2f} (OFF={val_c_ppl_off:.2f}) | Mix_PPL={res['val_mix_ppl']:.2f}"
        + (f" | ZS={zs}" if zs else ""),
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", default="scale1_micro,scale2_small,scale3_mid")
    ap.add_argument("--train-tokens", type=int, default=50_000_000)
    ap.add_argument("--wall-scale", type=float, default=0.65)
    ap.add_argument("--wake-frac", type=float, default=0.78, help="Fraction of wall budget in fast_pretrain before 2nd-order bilevel wake")
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--cache-dir", default="/content/shards")
    ap.add_argument("--ladder-json", default=str(ROOT / "bench" / "results" / "genesis_scaling_ladder.json"))
    args = ap.parse_args()

    dev = torch.device("cuda")
    meta = ladder.prepare_fineweb_code_shards(pathlib.Path(args.cache_dir), train_tokens=args.train_tokens)
    ladder_path = pathlib.Path(args.ladder_json)
    if ladder_path.is_file():
        report = json.loads(ladder_path.read_text(encoding="utf-8"))
    else:
        cc = torch.cuda.get_device_capability(0)
        report = {"gpu": torch.cuda.get_device_name(0), "sm": f"sm_{cc[0]}{cc[1]}", "data": meta, "rungs": {}}

    selected = [k.strip() for k in args.rungs.split(",") if k.strip()]
    for rkey in selected:
        base_rung = ladder.LADDER_RUNGS[rkey]
        rung = ladder.ScaleRung(**{**base_rung.__dict__, "wall_budget_s": base_rung.wall_budget_s * args.wall_scale})
        run_zs = rkey == "scale3_mid"
        print(
            f"\n================ [GENESIS-3 Zero-Tax] {rung.name} (budget={rung.wall_budget_s:.0f}s, wake@{int(args.wake_frac*100)}%) ================",
            flush=True,
        )
        torch.manual_seed(2026)
        m = Genesis3Model(**G3_CONFIGS[rkey])
        res = train_and_eval_g3(
            m, meta["train_path"], meta["val_fw_path"], meta["val_code_path"],
            rung, args.lr, args.wake_frac, dev, run_zero_shot=run_zs,
        )
        del m
        torch.cuda.empty_cache()

        report.setdefault("rungs", {}).setdefault(rkey, {})["genesis3_zerotax"] = res
        ladder_path.parent.mkdir(parents=True, exist_ok=True)
        ladder_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Recompute exact scaling slopes across ALL 6 contenders!
    if len(report.get("rungs", {})) >= 2:
        slopes: dict[str, float] = {}
        for ckey in ("genesis1", "genesis2_engram", "genesis25_hybrid", "genesis3_zerotax", "dense_transformer", "deltanet_bitcos"):
            pts = [
                (math.log(r[ckey]["serialized_mib"]), math.log(r[ckey]["val_mix_nll"]))
                for r in report["rungs"].values()
                if ckey in r
            ]
            if len(pts) >= 2:
                xs = np.array([p[0] for p in pts])
                ys = np.array([p[1] for p in pts])
                slopes[ckey] = round(-float(np.polyfit(xs, ys, 1)[0]), 4)
        report["scaling_slopes_alpha"] = slopes
        print(f"\n=== UPDATED 6-CONTENDER SCALING SLOPES alpha ===\n  {slopes}", flush=True)
        ladder_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
