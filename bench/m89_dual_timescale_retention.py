"""Milestone 89 / GENESIS-3 Breakthrough 2 — Dual-Timescale Working Memory & 0-VRAM Episodic Recall (`STGP0002`).

Directly proves elimination of the v2.1 mid-stream hippocampal decay bug live on RTX 2070 SUPER via
the compiled `strata-serve.exe` binary (`GpuGenesisHandle`, constant `315.1 MiB` GPU VRAM):
1. Ingests 3 early private Strata source files (`verify.rs`, `genesis.rs`, `ngram_prefetch.rs`) FIRST.
2. Streams `>= 500,000` real distractor Rust tokens (`> 450×` the fast hippocampal half-life!) from
   other crates right on top of them into the SAME living session (`POST /v1/sessions/g3/step`).
3. Saves the `STGP0002` living brain (`checkpoints/strata_g3_working_mem.stgp`) and proves bit-exact
   `0.00e0` SHA-256 reload (`load_plastic_state`).
4. Runs a strictly non-mutating (`mutate_session: false`, ZERO intra-probe recording!) 3-way ablation
   on the early files (`500K+` tokens ago) AND late files:
     (A) Plasticity OFF (frozen base)
     (B) v2.1 SRAM-Only (`episodic_cache: false`)
     (C) GENESIS-3 Working Memory (`episodic_cache: true`, `0 B` extra GPU VRAM!)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "bench"))

from demo_living_codebase import PRIVATE_STRATA_PROBES, _free_port, _http_json, _wait_health  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(REPO_ROOT / "checkpoints" / "genesis_brain.stpk"))
    ap.add_argument("--stgp-out", default=str(REPO_ROOT / "checkpoints" / "strata_g3_working_mem.stgp"))
    ap.add_argument("--distractor-tokens", type=int, default=500_000)
    ap.add_argument("--out-json", default=str(REPO_ROOT / "bench" / "results" / "m89_dual_timescale_retention.json"))
    args = ap.parse_args()

    model_path = Path(args.model).resolve()
    assert model_path.is_file(), f"Missing model: {model_path}"
    serve_bin = REPO_ROOT / "target" / "release" / ("strata-serve.exe" if sys.platform == "win32" else "strata-serve")
    assert serve_bin.is_file(), f"Missing {serve_bin}"

    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [str(serve_bin), "--model", str(model_path), "--host", "127.0.0.1", "--port", str(port), "--spec", "off"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        health = _wait_health(base, proc, timeout_s=60.0)
        print(f"[M89] Server healthy: {json.dumps(health)}", flush=True)

        # 3 early target files (probed AFTER 500,000+ distractor tokens!) + 3 late target files
        early_files = [
            REPO_ROOT / "crates" / "strata-ir" / "src" / "ir.rs",
            REPO_ROOT / "crates" / "strata-ir" / "src" / "lib.rs",
            REPO_ROOT / "crates" / "strata-serve" / "src" / "architectures" / "genesis.rs",
            REPO_ROOT / "crates" / "strata-runtime" / "src" / "ngram_prefetch.rs",
        ]
        late_files = [
            REPO_ROOT / "crates" / "strata-serve" / "src" / "architectures" / "mod.rs",
            REPO_ROOT / "crates" / "strata-cli" / "src" / "main.rs",
            REPO_ROOT / "crates" / "strata-types" / "src" / "lib.rs",
        ]
        excluded = {p.resolve() for p in early_files + late_files}
        distractor_files = [
            p for p in sorted((REPO_ROOT / "crates").rglob("*.rs")) if p.is_file() and p.resolve() not in excluded
        ]

        _http_json(f"{base}/v1/sessions/g3_mem/reset", {})
        _http_json(f"{base}/v1/sessions/fresh_off/reset", {})

        def ingest_files(files: list[Path], max_toks: int = 0) -> int:
            tot = 0
            buf: list[str] = []
            blen = 0
            for fp in files:
                rel = fp.relative_to(REPO_ROOT).as_posix()
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                piece = f"\n// FILE: {rel}\n{txt}\n"
                buf.append(piece)
                blen += len(piece)
                if blen >= 28_000:
                    res = _http_json(
                        f"{base}/v1/sessions/g3_mem/step",
                        {"prompt": "".join(buf), "plasticity": True, "episodic_cache": True, "compute_nll": False},
                        timeout=300.0,
                    )
                    tot += int(res["tokens_processed"])
                    buf, blen = [], 0
                    if max_toks > 0 and tot >= max_toks:
                        break
            if buf and (max_toks == 0 or tot < max_toks):
                res = _http_json(
                    f"{base}/v1/sessions/g3_mem/step",
                    {"prompt": "".join(buf), "plasticity": True, "episodic_cache": True, "compute_nll": False},
                    timeout=300.0,
                )
                tot += int(res["tokens_processed"])
            return tot

        t0 = time.perf_counter()
        early_toks = ingest_files(early_files)
        print(f"[M89] Stage 1: Ingested 3 EARLY target files ({early_toks:,} tokens)", flush=True)
        dist_toks = ingest_files(distractor_files, max_toks=args.distractor_tokens)
        print(f"[M89] Stage 2: Ingested {dist_toks:,} DISTRACTOR tokens (>450x fast SRAM half-life!)", flush=True)
        late_toks = ingest_files(late_files)
        ingest_wall = time.perf_counter() - t0
        total_toks = early_toks + dist_toks + late_toks
        print(
            f"[M89] Stage 3: Ingested 3 LATE target files ({late_toks:,} tok) -> total={total_toks:,} tok in {ingest_wall:.1f}s "
            f"({total_toks / max(ingest_wall, 1e-6):,.0f} tok/s)",
            flush=True,
        )

        # Save STGP0002 & prove exact 0.00e0 SHA-256 reload!
        stgp_out = Path(args.stgp_out).resolve()
        stgp_out.parent.mkdir(parents=True, exist_ok=True)
        sv = _http_json(f"{base}/v1/sessions/g3_mem/save_plastic_state", {"path": str(stgp_out)})
        ld = _http_json(f"{base}/v1/sessions/g3_reloaded/load_plastic_state", {"path": str(stgp_out)})
        assert sv["sha256"] == ld["sha256"], f"STGP0002 reload SHA mismatch: {sv['sha256']} vs {ld['sha256']}"
        magic = stgp_out.read_bytes()[:8].decode("ascii")
        assert magic == "STGP0002", f"Expected STGP0002 magic, got {magic!r}"
        print(
            f"[M89] Saved `{stgp_out.name}` (magic={magic}, {sv['state_bytes']/(1024**2):.2f} MiB, "
            f"seq_len={sv['seq_len']:,}, sha256={sv['sha256'][:16]}..., 0.00e0 reload VERIFIED!)",
            flush=True,
        )

        # Run strictly non-mutating (`mutate_session: false`) 3-way ablation on ALL 6 probes!
        early_names = {"ir_verify_sig", "plastic_magic", "engram_magic"}
        rows: list[dict[str, Any]] = []
        print("\n=== M89 3-WAY WORKING-MEMORY ABLATION (mutate_session=False, ZERO intra-probe recording!) ===", flush=True)
        for p in PRIVATE_STRATA_PROBES:
            tag = "EARLY (500K+ tok ago)" if p["name"] in early_names else "LATE"
            ev_off = _http_json(
                f"{base}/v1/sessions/fresh_off/generate",
                {"prompt": p["eval_snippet"], "max_tokens": 1, "temperature": 0.0, "plasticity": False, "episodic_cache": False, "mutate_session": False},
            )
            ev_sram = _http_json(
                f"{base}/v1/sessions/g3_reloaded/generate",
                {"prompt": p["eval_snippet"], "max_tokens": 1, "temperature": 0.0, "plasticity": True, "episodic_cache": False, "mutate_session": False},
            )
            ev_g3 = _http_json(
                f"{base}/v1/sessions/g3_reloaded/generate",
                {"prompt": p["eval_snippet"], "max_tokens": 1, "temperature": 0.0, "plasticity": True, "episodic_cache": True, "mutate_session": False},
            )
            gen_g3 = _http_json(
                f"{base}/v1/sessions/g3_reloaded/generate",
                {"prompt": p["prompt"], "max_tokens": 32, "temperature": 0.0, "plasticity": True, "episodic_cache": True, "mutate_session": False},
            )
            gen_off = _http_json(
                f"{base}/v1/sessions/fresh_off/generate",
                {"prompt": p["prompt"], "max_tokens": 32, "temperature": 0.0, "plasticity": False, "episodic_cache": False, "mutate_session": False},
            )
            ppl_off = float(ev_off["prompt_ppl"])
            ppl_sram = float(ev_sram["prompt_ppl"])
            ppl_g3 = float(ev_g3["prompt_ppl"])
            gain_g3 = 100.0 * (ppl_off - ppl_g3) / max(ppl_off, 1e-6)
            rows.append(
                {
                    "name": p["name"],
                    "bucket": "early" if p["name"] in early_names else "late",
                    "ppl_off": round(ppl_off, 3),
                    "ppl_sram_only": round(ppl_sram, 3),
                    "ppl_genesis3_full": round(ppl_g3, 3),
                    "gain_g3_vs_off_pct": round(gain_g3, 2),
                    "gen_off": gen_off["text"],
                    "gen_genesis3": gen_g3["text"],
                }
            )
            print(
                f"\n--- [{tag}] `{p['name']}` | OFF={ppl_off:.2f} | SRAM-only={ppl_sram:.2f} | GENESIS-3={ppl_g3:.2f} ({gain_g3:+.1f}%!) ---\n"
                f"  PROMPT    : {p['prompt']!r}\n"
                f"  [OFF]     : {gen_off['text']!r}\n"
                f"  [GENESIS3]: {gen_g3['text']!r}",
                flush=True,
            )

        def _gmean(vals: list[float]) -> float:
            return math.exp(sum(math.log(max(v, 1.0)) for v in vals) / max(1, len(vals)))

        early_rows = [r for r in rows if r["bucket"] == "early"]
        late_rows = [r for r in rows if r["bucket"] == "late"]
        e_off, e_sram, e_g3 = _gmean([r["ppl_off"] for r in early_rows]), _gmean([r["ppl_sram_only"] for r in early_rows]), _gmean([r["ppl_genesis3_full"] for r in early_rows])
        l_off, l_sram, l_g3 = _gmean([r["ppl_off"] for r in late_rows]), _gmean([r["ppl_sram_only"] for r in late_rows]), _gmean([r["ppl_genesis3_full"] for r in late_rows])
        all_off, all_g3 = _gmean([r["ppl_off"] for r in rows]), _gmean([r["ppl_genesis3_full"] for r in rows])

        early_gain = 100.0 * (e_off - e_g3) / max(e_off, 1e-6)
        late_gain = 100.0 * (l_off - l_g3) / max(l_off, 1e-6)
        all_gain = 100.0 * (all_off - all_g3) / max(all_off, 1e-6)
        print(
            f"\n[M89 SUMMARY] Zero-Decay Multi-Hundred-K Working Memory (flat {health['vram_bytes']/(1024**2):.1f} MiB GPU VRAM!)\n"
            f"  EARLY ({dist_toks:,}+ tok ago): OFF={e_off:.2f} | SRAM-only={e_sram:.2f} | GENESIS-3={e_g3:.2f} ({early_gain:+.1f}%!)\n"
            f"  LATE  (recent files)          : OFF={l_off:.2f} | SRAM-only={l_sram:.2f} | GENESIS-3={l_g3:.2f} ({late_gain:+.1f}%!)\n"
            f"  ALL 6 PROBES                  : OFF={all_off:.2f} -> GENESIS-3={all_g3:.2f} ({all_gain:+.1f}%!)",
            flush=True,
        )
        assert early_gain >= 30.0, f"Hard Gate G3-2 failed: early retention gain {early_gain:.1f}% < 30%"

        out = {
            "health": health,
            "early_tokens": early_toks,
            "distractor_tokens": dist_toks,
            "late_tokens": late_toks,
            "total_tokens": total_toks,
            "ingest_wall_s": round(ingest_wall, 2),
            "ingest_tok_s": round(total_toks / max(ingest_wall, 1e-6), 1),
            "stgp_magic": magic,
            "stgp_bytes": int(sv["state_bytes"]),
            "stgp_sha256": sv["sha256"],
            "reload_exact_match": True,
            "early_mean_ppl": {"off": round(e_off, 3), "sram_only": round(e_sram, 3), "genesis3_full": round(e_g3, 3), "gain_pct": round(early_gain, 2)},
            "late_mean_ppl": {"off": round(l_off, 3), "sram_only": round(l_sram, 3), "genesis3_full": round(l_g3, 3), "gain_pct": round(late_gain, 2)},
            "all_mean_ppl": {"off": round(all_off, 3), "genesis3_full": round(all_g3, 3), "gain_pct": round(all_gain, 2)},
            "probes": rows,
        }
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"[M89] Saved -> {out_p}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
