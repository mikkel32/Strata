"""Iteration-2 Scaling-Law Breakthrough Study: `GENESIS-2.5` (3-Memory-System Hybrid Brain).

Directly tests our forensic hypothesis from Iteration 1 on NVIDIA L4 (`sm_89`):
- Iteration 1 diagnosed two concrete scaling walls in v2.0.0 `GENESIS-1` at Scale 2 (~28.5 MiB):
  1. 100%-layer 2nd-order `NS_2` SRAM Living Weights created a `10.7x` training throughput cliff (`5.1k` vs `54.6k tok/s`).
  2. Cold-start 1-stage `0.75 bpw` LUT-VQ on all FFN projections hurt deep 14–20L gradient flow.
- Iteration 2 (`GENESIS-2.5`) combines all 3 memory systems in an exact `3:1` hybrid ratio:
  * Tier 1 (`0 B` GPU VRAM): Zero-init M49 Layer-2 Host-RAM Engram (`STENGM01`)
  * Tier 2 (`3/4` layers): Tensor Core `StrataGatedRecurrence` + `BitcosSparse` (`1.585 bpw`) FFN
  * Tier 3 (`1/4` layers): M86 `genesis_plasticity_v1` SRAM Living Weights + Procedural `k/v/o` + `BitcosSparse` FFN

Races strictly iso-byte (`<= Dense MiB`) and strictly iso-wall-clock against Iteration 1's cached
`Dense Transformer`, `DeltaNet+BitcosSparse`, `GENESIS-1`, and `GENESIS-2` results on the EXACT
same FineWeb-Edu + CodeParrot shards and seeds, merging directly into `genesis_scaling_ladder.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "bench"))

import genesis_scaling_ladder as ladder  # noqa: E402
from strata_torch.genesis import StrataInventedOptimizer  # noqa: E402
from strata_torch.genesis2 import Genesis2HybridModel  # noqa: E402


G25_CONFIGS: dict[str, dict[str, Any]] = {
    "scale1_micro": dict(
        d_emb=64, n_layers=5, d_model=320, d_ffn=768, living_every=4,
        proc_kron=8, proc_rank=16, proc_hbits=10, b_ttt=16, engram_rows=524_288, engram_dim=64,
    ),
    "scale2_small": dict(
        d_emb=192, n_layers=8, d_model=576, d_ffn=1920, living_every=4,
        proc_kron=8, proc_rank=32, proc_hbits=11, b_ttt=16, engram_rows=1_048_576, engram_dim=64,
    ),
    "scale3_mid": dict(
        d_emb=512, n_layers=12, d_model=896, d_ffn=1920, living_every=4,
        proc_kron=8, proc_rank=48, proc_hbits=12, b_ttt=16, engram_rows=1_048_576, engram_dim=64,
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", default="scale1_micro,scale2_small,scale3_mid")
    ap.add_argument("--train-tokens", type=int, default=50_000_000)
    ap.add_argument("--wall-scale", type=float, default=0.65)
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
        print(f"\n================ [Iteration 2: GENESIS-2.5 Hybrid] {rung.name} (budget={rung.wall_budget_s:.0f}s) ================", flush=True)
        torch.manual_seed(2026)
        cfg = G25_CONFIGS[rkey]
        m = Genesis2HybridModel(**cfg)
        opt = StrataInventedOptimizer(m.parameters(), lr=2.2e-3, weight_decay=0.01)
        res = ladder.train_and_eval_contender(
            "GENESIS-2.5 (3-Mem)",
            m,
            opt,
            meta["train_path"],
            meta["val_fw_path"],
            meta["val_code_path"],
            rung,
            2.2e-3,
            dev,
            run_zero_shot=run_zs,
            is_genesis=True,
        )
        del m, opt
        torch.cuda.empty_cache()

        report.setdefault("rungs", {}).setdefault(rkey, {})["genesis25_hybrid"] = res
        ladder_path.parent.mkdir(parents=True, exist_ok=True)
        ladder_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Recompute exact scaling slopes across ALL 5 contenders!
    if len(report.get("rungs", {})) >= 2:
        slopes: dict[str, float] = {}
        for ckey in ("genesis1", "genesis2_engram", "genesis25_hybrid", "dense_transformer", "deltanet_bitcos"):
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
        print(f"\n=== UPDATED 5-CONTENDER SCALING SLOPES alpha ===\n  {slopes}", flush=True)
        ladder_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
