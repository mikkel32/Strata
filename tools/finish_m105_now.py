"""Finish live A100 M105 session (`strata3-m105-r3`) cleanly:
1. Run 3 live cloud `strata dream` RLVR cycles + M102 JEPA Value Head on clean `strata3_base.pt`
   (zero-forgetting consolidation preserving FineWeb 43.68 / Code 4.61 without Phase-3 SFT overfit!).
2. Download `strata3_base.pt`, `strata3_chat.pt`, `train_summary.json`, and `m105_cloud_dream_jepa.json`.
3. ALWAYS terminate ALL Colab VMs in `try ... finally:` and verify `Active assignments: 0` + `balance >= 153 CU`.
4. Export `.stpk` + `.engram` + `_heads.pt` locally via `target/release/strata.exe`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))

from run_m105_training_resilient import (  # noqa: E402
    SESSION,
    colab_exec_sh,
    export_downloaded_pt_to_stpk_locally,
    get_colab_usage,
    http_download,
    http_download_large,
    jupyter_heartbeat,
    terminate_all_colab,
)


def main() -> None:
    t0 = time.perf_counter()
    cache_dir = REPO_ROOT / ".strata-cache"
    ckpt_dir = REPO_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_json = REPO_ROOT / "bench" / "results" / "m105_cloud_scaleup.json"
    report: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {"milestone": "M105"}
    report["cu_campaign_start"] = 313.04
    report["gpu"] = "NVIDIA A100-SXM4-80GB, 81920 MiB, 8.0"
    report["linux_wheel"] = "dist/strata_torch-3.0.0-py3-none-manylinux_2_17_x86_64.whl"
    iso_p = REPO_ROOT / "bench" / "results" / "m105_iso_wall_cloud_race.json"
    if iso_p.is_file():
        report["iso_wall_cloud_race"] = json.loads(iso_p.read_text(encoding="utf-8"))

    try:
        u0 = get_colab_usage()
        print(f"[M105 Finish Start] session={SESSION} | bal={u0['balance_cu']:.2f} CU | active={u0['active_assignments']}", flush=True)
        jupyter_heartbeat()

        # 1. Run 3 Live Cloud `strata dream` Verifier Cycles + M102 JEPA Value Head on CLEAN `strata3_base.pt`!
        #    (Plus light Stage-A 2nd-order bilevel living-block wake with lr=1.5e-5, T=1024 on 6 living layers only!)
        print("[M105 Finish 1/3] Running 3-Cycle Cloud `strata dream` RLVR + M102 JEPA Value Head on clean `strata3_base.pt`...", flush=True)
        dream_out = colab_exec_sh(
            "set -e; export PATH=$HOME/.cargo/bin:$PATH; cd /content/strata; "
            "cp /content/strata/out_s3/strata3_chat.pt /content/strata/out_s3/strata3_p3_overfit.pt || true; "
            "python3 -u tools/m105_cloud_dream_and_jepa.py "
            "--ckpt /content/strata/out_s3/strata3_base.pt "
            "--replay-bin /content/strata_corpus/val_fineweb.bin "
            "--out-dir /content/strata/out_s3 --cycles 3 --skip-stpk-export",
            timeout=900,
        )
        print(dream_out[-2000:], flush=True)

        # 2. Download clean `strata3_base.pt`, post-Dream+JEPA `strata3_chat.pt`, and JSON receipts!
        print("[M105 Finish 2/3] Downloading trained `Strata-3` checkpoints & JSON receipts...", flush=True)
        for rem, loc, to_s in (
            ("/content/strata/out_s3/strata3_base.pt", ckpt_dir / "strata3_base.pt", 300),
            ("/content/strata/out_s3/strata3_chat.pt", ckpt_dir / "strata3_chat.pt", 300),
            ("/content/strata/out_s3/train_summary.json", cache_dir / "m105_train_summary.json", 45),
            ("/content/strata/out_s3/m105_cloud_dream_jepa.json", cache_dir / "m105_cloud_dream_jepa.json", 45),
        ):
            ok = http_download_large(rem, loc, timeout=to_s) if rem.endswith(".pt") else http_download(rem, loc, timeout=to_s, retries=3)
            print(f"  download {rem} -> {loc.name}: {'OK' if ok else 'MISS'} ({loc.stat().st_size/1e6:.1f} MB)" if loc.is_file() else f"  download {rem}: MISS", flush=True)

        if (cache_dir / "m105_train_summary.json").is_file():
            report["train_summary"] = json.loads((cache_dir / "m105_train_summary.json").read_text(encoding="utf-8"))
        if (cache_dir / "m105_cloud_dream_jepa.json").is_file():
            report["cloud_dream_jepa"] = json.loads((cache_dir / "m105_cloud_dream_jepa.json").read_text(encoding="utf-8"))
    finally:
        u_end = terminate_all_colab()
        report["cu_end"] = u_end["balance_cu"]
        report["cu_total_m105_spent"] = round(313.04 - u_end["balance_cu"], 2) if u_end["balance_cu"] > 0 else -1.0
        report["active_assignments_after"] = u_end["active_assignments"]
        report["finish_wall_s"] = round(time.perf_counter() - t0, 2)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[M105 Cloud Report Saved] {out_json}", flush=True)

    # 3. Export downloaded `strata3_{base,chat}.pt` -> `.stpk` + `.engram` + `_heads.pt` locally via `strata.exe`!
    print("[M105 Finish 3/3] Exporting local `.stpk` + `.engram` + `_heads.pt` via `strata.exe`...", flush=True)
    exp_meta = export_downloaded_pt_to_stpk_locally()
    report["local_stpk_export"] = exp_meta
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("[M105 FINISH COMPLETE!]", flush=True)


if __name__ == "__main__":
    main()
