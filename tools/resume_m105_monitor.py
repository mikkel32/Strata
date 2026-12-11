"""Hang-Free HTTP-Only Monitor & Safe Guard for Live M105 Colab A100 Session (`strata3-m105`).

Designed to NEVER hang and NEVER leave zombie VMs:
- Polls ONLY via Colab HTTP File API (`colab download` / `colab upload`) + `colab usage`
  with strict Python `timeout=45` on every single subprocess call (ZERO `colab exec` WebSocket locks!).
- Hard bounded poll count + real-time CU floor (`--cu-floor 167.84`, strictly protecting `>= 150 CU` reserve):
  - At `balance <= cu_floor + 14.0` (`181.84 CU`): uploads `/content/strata/out_s3/STOP_GRACEFUL`
    via HTTP and waits up to 10 minutes for graceful checkpoint & `.stpk` export!
  - At `balance <= cu_floor` (`167.84 CU`): immediately calls `colab stop --all` to guarantee `>= 150 CU`!
- Detects stale log (> 20 min without progress) and exits immediately with status code 2 so the operator
  can inspect/recover without burning CU silently.
- When `/content/strata/out_s3/train.done` appears, downloads `train.rc` and `train_summary.json`
  and exits cleanly with status 0 so we can inspect the real held-out FineWeb/Code PPL before deciding
  whether to extend pretraining (inside CU cap) or immediately run Step 6 (Dream + JEPA) & download!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SESSION = "strata3-m105"


def run_bounded(cmd: list[str], timeout: int = 45) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
    except subprocess.TimeoutExpired:
        return -1, f"TIMEOUT({timeout}s)"
    except Exception as exc:
        return -2, f"EXC({exc})"


def get_usage() -> dict[str, Any]:
    rc, out = run_bounded(["colab", "usage"], timeout=35)
    bal_m = re.search(r"Current balance:\s*([0-9.]+)", out)
    rate_m = re.search(r"Usage rate:\s*([0-9.]+)/hr", out)
    act_m = re.search(r"Active assignments:\s*(\d+)", out)
    return {
        "ok": rc == 0,
        "balance_cu": float(bal_m.group(1)) if bal_m else -1.0,
        "rate_cu_hr": float(rate_m.group(1)) if rate_m else 0.0,
        "active_assignments": int(act_m.group(1)) if act_m else -1,
    }


def http_download(remote_path: str, local_path: Path, timeout: int = 45) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    rc, _ = run_bounded(["colab", "download", "-s", SESSION, remote_path, str(local_path)], timeout=timeout)
    return rc == 0 and local_path.is_file()


def http_upload_empty_signal(remote_path: str) -> bool:
    sig = REPO_ROOT / ".strata-cache" / "STOP_GRACEFUL.tmp"
    sig.parent.mkdir(parents=True, exist_ok=True)
    sig.write_text("stop\n", encoding="utf-8")
    rc, _ = run_bounded(["colab", "upload", "-s", SESSION, str(sig), remote_path], timeout=35)
    return rc == 0


def emergency_stop_all() -> None:
    print("[M105 EMERGENCY CU GUARD] Running `colab stop --all` to preserve >= 150 CU reserve!", flush=True)
    run_bounded(["colab", "stop", "--all"], timeout=60)
    time.sleep(3)
    _, sess = run_bounded(["colab", "sessions"], timeout=35)
    u = get_usage()
    print(f"[M105 EMERGENCY STOP RESULT] sessions={sess} | balance={u['balance_cu']:.2f} CU | active={u['active_assignments']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Hang-free HTTP monitor for M105 Colab training")
    ap.add_argument("--cu-start", type=float, default=312.84)
    ap.add_argument("--cu-floor", type=float, default=167.84)
    ap.add_argument("--poll-seconds", type=int, default=120)
    ap.add_argument("--max-polls", type=int, default=260, help="Hard loop bound (260 * 120s = 8.67h max)")
    ap.add_argument("--stale-limit", type=int, default=11, help="Exit with code 2 if log unchanged for N consecutive polls (22m)")
    args = ap.parse_args()

    cache_dir = REPO_ROOT / ".strata-cache"
    log_local = cache_dir / "m105_train_live.log"
    done_local = cache_dir / "m105_train.done"
    rc_local = cache_dir / "m105_train.rc"
    sum_local = cache_dir / "m105_train_summary.json"
    done_local.unlink(missing_ok=True)

    last_log_size = -1
    stale_polls = 0
    graceful_sent = False

    print(
        f"[M105 HTTP Monitor] Watching session={SESSION} every {args.poll_seconds}s "
        f"(max_polls={args.max_polls}, cu_floor={args.cu_floor:.2f} CU)",
        flush=True,
    )

    for poll_i in range(1, args.max_polls + 1):
        u = get_usage()
        bal = u["balance_cu"]
        spent = (args.cu_start - bal) if bal > 0 else -1.0

        # Check if VM disappeared unexpectedly
        if u["ok"] and u["active_assignments"] == 0:
            print(f"[M105 HTTP Monitor #{poll_i}] Active assignments == 0 (VM stopped/preempted); exiting.", flush=True)
            sys.exit(3)

        # Hard CU emergency stop (NEVER breach reserve!)
        if bal > 0 and bal <= args.cu_floor:
            emergency_stop_all()
            sys.exit(4)

        # Soft graceful stop 14 CU above floor (gives ~60m headroom for Dream + Download + final export)
        if not graceful_sent and bal > 0 and bal <= (args.cu_floor + 14.0):
            print(
                f"[M105 CU GUARD] bal={bal:.2f} <= {args.cu_floor + 14.0:.2f} CU -> uploading STOP_GRACEFUL!",
                flush=True,
            )
            if http_upload_empty_signal("/content/strata/out_s3/STOP_GRACEFUL"):
                graceful_sent = True

        # Download train.log via HTTP (never touches Jupyter kernel!)
        tail_line = "(log download retry)"
        if http_download("/content/strata/out_s3/train.log", log_local, timeout=45):
            sz = log_local.stat().st_size
            lines = [ln.strip() for ln in log_local.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            tail_line = lines[-1] if lines else "(empty log)"
            if sz == last_log_size:
                stale_polls += 1
            else:
                stale_polls = 0
                last_log_size = sz
        else:
            stale_polls += 1

        print(
            f"[M105 HTTP #{poll_i:3d}] bal={bal:.2f} CU (spent={spent:.2f} CU, floor={args.cu_floor:.2f}) | {tail_line}",
            flush=True,
        )

        # Check if train.done exists via HTTP download!
        if http_download("/content/strata/out_s3/train.done", done_local, timeout=30):
            http_download("/content/strata/out_s3/train.rc", rc_local, timeout=30)
            rc_val = rc_local.read_text(encoding="utf-8", errors="replace").strip() if rc_local.is_file() else "?"
            print(f"[M105 HTTP Monitor] train.done detected! exit_code={rc_val}", flush=True)
            if http_download("/content/strata/out_s3/train_summary.json", sum_local, timeout=45):
                print("[M105 train_summary.json]:", flush=True)
                print(sum_local.read_text(encoding="utf-8", errors="replace"), flush=True)
            sys.exit(0 if rc_val == "0" else 1)

        if stale_polls >= args.stale_limit:
            print(
                f"[M105 HTTP Monitor] WARNING: train.log unchanged for {stale_polls} consecutive polls "
                f"({stale_polls * args.poll_seconds / 60:.1f} min). Exiting with code 2 for inspection!",
                flush=True,
            )
            sys.exit(2)

        time.sleep(args.poll_seconds)

    print("[M105 HTTP Monitor] Reached max_polls cap without train.done; exiting with code 5.", flush=True)
    sys.exit(5)


if __name__ == "__main__":
    main()
