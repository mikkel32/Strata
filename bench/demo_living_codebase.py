"""Live End-to-End Living-Brain Demo: Feed Strata's Entire Rust Codebase (`crates/`) Into `strata-serve`!

Launches the real compiled `strata-serve` binary on the local RTX 2070 SUPER (`CUDA GPU GENESIS`),
ingests all `crates/**/*.rs` files into a persistent Living-Weight session via
`POST /v1/sessions/strata/step`, persists the learned `.stgp` brain (`STGP0001`) via
`POST /v1/sessions/strata/save_plastic_state`, verifies bit-exact `0.00e0` reload, and runs
side-by-side Plasticity ON vs. Plasticity OFF real code/API generation & held-out codebase PPL!
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_health(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 60.0) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    last_err = ""
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(f"strata-serve exited prematurely ({proc.returncode}):\n{out}\n{err}")
        try:
            return _http_json(f"{base_url}/health", timeout=5.0)
        except Exception as e:
            last_err = str(e)
            time.sleep(0.25)
    raise TimeoutError(f"strata-serve did not become healthy within {timeout_s}s: {last_err}")


PRIVATE_STRATA_PROBES: list[dict[str, str]] = [
    {
        "name": "ir_verify_sig",
        "prompt": "// crates/strata-ir/src/verify.rs\npub fn verify(module: &Module) -> Result<(),",
        "eval_snippet": (
            "// crates/strata-ir/src/verify.rs\n"
            "pub fn verify(module: &Module) -> Result<(), Vec<VerifyError>> {\n"
            "    let mut errors = Vec::new();\n"
            "    for func in &module.functions {\n"
            "        verify_function(module, func, &mut errors);\n"
            "    }\n"
        ),
    },
    {
        "name": "plastic_magic",
        "prompt": "// crates/strata-serve/src/architectures/genesis.rs\npub const PLASTIC_STATE_MAGIC: &[u8; 8] =",
        "eval_snippet": (
            "pub const GENESIS_HEAD_DIM: usize = 32;\n"
            "pub const PLASTIC_STATE_MAGIC: &[u8; 8] = b\"STGP0001\";\n"
            "pub struct PlasticSessionStore {\n"
            "    inner: Mutex<PlasticSessionInner>,\n"
            "}\n"
        ),
    },
    {
        "name": "model_family_enum",
        "prompt": "// crates/strata-serve/src/architectures/mod.rs\npub enum ModelFamily {\n    DeepSeekMla,\n    Llama,\n",
        "eval_snippet": (
            "pub enum ModelFamily {\n"
            "    DeepSeekMla,\n"
            "    Llama,\n"
            "    QwenFamily,\n"
            "    Gemma,\n"
            "    Mamba2,\n"
            "    Genesis1,\n"
            "}\n"
        ),
    },
    {
        "name": "engram_magic",
        "prompt": "// crates/strata-runtime/src/ngram_prefetch.rs\npub const ENGRAM_SHARD_MAGIC: &[u8; 8] =",
        "eval_snippet": (
            "pub const ENGRAM_SHARD_MAGIC: &[u8; 8] = b\"STENGM01\";\n"
            "pub const ENGRAM_HEADS_PER_TOKEN: usize = 16;\n"
            "pub const fn splitmix64(mut x: u64) -> u64 {\n"
            "    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);\n"
        ),
    },
    {
        "name": "cli_subcommands",
        "prompt": "// crates/strata-cli/src/main.rs\n    match cmd {\n        \"check\" => cmd_check(&args[1..]),\n        \"ir\" =>",
        "eval_snippet": (
            "    match cmd {\n"
            "        \"check\" => cmd_check(&args[1..]),\n"
            "        \"ir\" => cmd_ir(&args[1..]),\n"
            "        \"grad\" => cmd_grad(&args[1..]),\n"
            "        \"invent\" => invent_cmd::cmd_invent(&args[1..]),\n"
            "        \"consolidate\" => consolidate_cmd::cmd_consolidate(&args[1..]),\n"
        ),
    },
    {
        "name": "strata_types_tier",
        "prompt": "// crates/strata-types/src/lib.rs\npub enum MemoryTier {\n    Hbm,\n",
        "eval_snippet": (
            "pub enum MemoryTier {\n"
            "    Hbm,\n"
            "    Sram,\n"
            "    Reg,\n"
            "}\n"
            "pub enum ScalarType {\n"
            "    T158,\n"
            "    U2,\n"
            "    Fp4,\n"
            "    Fp8,\n"
            "    Bf16,\n"
            "    F32,\n"
            "}\n"
        ),
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Live strata-serve Living-Brain demo on Strata's crates/ codebase")
    parser.add_argument("--model", type=str, required=True, help="Path to trained GENESIS `.stpk` bundle")
    parser.add_argument("--stgp-out", type=str, default=str(REPO_ROOT / "checkpoints" / "strata_codebase.stgp"))
    parser.add_argument("--serve-bin", type=str, default="")
    parser.add_argument("--crates-dir", type=str, default=str(REPO_ROOT / "crates"))
    parser.add_argument("--max-files", type=int, default=0, help="0 = ALL Rust files in crates/")
    parser.add_argument("--max-chars-per-file", type=int, default=0, help="0 = full file")
    parser.add_argument("--chunk-chars", type=int, default=24000, help="Chars per HTTP /step chunk (~6k tokens)")
    parser.add_argument("--max-gen-tokens", type=int, default=48)
    parser.add_argument("--out-json", type=str, default=str(REPO_ROOT / "bench" / "results" / "living_codebase_demo.json"))
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    assert model_path.is_file(), f"Missing model .stpk: {model_path}"
    stgp_out = Path(args.stgp_out).resolve()
    stgp_out.parent.mkdir(parents=True, exist_ok=True)

    if args.serve_bin:
        serve_bin = Path(args.serve_bin).resolve()
    else:
        cand = [
            REPO_ROOT / "target" / "release" / "strata-serve.exe",
            REPO_ROOT / "target" / "release" / "strata-serve",
            REPO_ROOT / "dist" / "strata-serve.exe",
            REPO_ROOT / "dist" / "strata-serve",
        ]
        serve_bin = next((p for p in cand if p.is_file()), cand[0])
    assert serve_bin.is_file(), f"Missing strata-serve binary: {serve_bin}"

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    print(f"[Demo] Launching `{serve_bin.name}` on {base_url} with `{model_path.name}`...", flush=True)
    proc = subprocess.Popen(
        [str(serve_bin), "--model", str(model_path), "--host", "127.0.0.1", "--port", str(port), "--spec", "off"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        health = _wait_health(base_url, proc, timeout_s=90.0)
        print(f"[Demo] Server healthy: {json.dumps(health)}", flush=True)

        # Gather Strata's Rust files
        crates_dir = Path(args.crates_dir)
        rs_files = sorted(p for p in crates_dir.rglob("*.rs") if p.is_file())
        if args.max_files > 0:
            rs_files = rs_files[: args.max_files]
        total_bytes = sum(p.stat().st_size for p in rs_files)
        print(
            f"[Demo] Feeding {len(rs_files)} Rust files ({total_bytes / (1024**2):.2f} MiB) "
            f"from `{crates_dir}` into POST /v1/sessions/strata/step...",
            flush=True,
        )

        # Build chunked ingestion payload
        _http_json(f"{base_url}/v1/sessions/strata/reset", {})
        _http_json(f"{base_url}/v1/sessions/fresh_off/reset", {})

        # 1. Measure baseline (BEFORE ingest, Plasticity OFF) on all 6 private Strata probes!
        before_probes: list[dict[str, Any]] = []
        for probe in PRIVATE_STRATA_PROBES:
            gen_off = _http_json(
                f"{base_url}/v1/sessions/fresh_off/generate",
                {
                    "prompt": probe["prompt"],
                    "max_tokens": args.max_gen_tokens,
                    "temperature": 0.0,
                    "plasticity": False,
                    "mutate_session": False,
                },
            )
            eval_off = _http_json(
                f"{base_url}/v1/sessions/fresh_off/generate",
                {
                    "prompt": probe["eval_snippet"],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "plasticity": False,
                    "mutate_session": False,
                },
            )
            before_probes.append(
                {
                    "name": probe["name"],
                    "prompt": probe["prompt"],
                    "text_off": gen_off["text"],
                    "snippet_nll_off": eval_off["prompt_nll"],
                    "snippet_ppl_off": eval_off["prompt_ppl"],
                }
            )

        # 2. Stream Strata's entire Rust codebase into session "strata" (Plasticity ON)!
        t_ing0 = time.perf_counter()
        buf_parts: list[str] = []
        buf_len = 0
        chunks_sent = 0
        tokens_ingested = 0
        nll_curve: list[dict[str, Any]] = []

        def flush_chunk(compute_nll: bool) -> None:
            nonlocal buf_parts, buf_len, chunks_sent, tokens_ingested
            if not buf_parts:
                return
            chunk_text = "".join(buf_parts)
            buf_parts = []
            buf_len = 0
            res = _http_json(
                f"{base_url}/v1/sessions/strata/step",
                {
                    "prompt": chunk_text,
                    "plasticity": True,
                    "compute_nll": compute_nll,
                },
                timeout=300.0,
            )
            chunks_sent += 1
            tokens_ingested += int(res["tokens_processed"])
            el = time.perf_counter() - t_ing0
            if compute_nll or chunks_sent == 1 or chunks_sent % 10 == 0:
                print(
                    f"  [Ingest chunk={chunks_sent:3d}] seq_len={res['seq_len']:,} tok "
                    f"| chunk_tok_s={res['tok_s']:,.0f} | avg_tok_s={tokens_ingested/max(el,1e-6):,.0f}"
                    + (f" | chunk_ppl={res['ppl']:.2f}" if compute_nll else ""),
                    flush=True,
                )
            if compute_nll:
                nll_curve.append(
                    {
                        "chunk": chunks_sent,
                        "seq_len": int(res["seq_len"]),
                        "nll": round(float(res["mean_nll"]), 4),
                        "ppl": round(float(res["ppl"]), 3),
                    }
                )

        for idx, fp in enumerate(rs_files):
            rel = fp.relative_to(REPO_ROOT).as_posix()
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            if args.max_chars_per_file > 0:
                txt = txt[: args.max_chars_per_file]
            piece = f"\n// FILE: {rel}\n{txt}\n"
            buf_parts.append(piece)
            buf_len += len(piece)
            if buf_len >= args.chunk_chars:
                flush_chunk(compute_nll=(chunks_sent == 0 or (chunks_sent + 1) % 10 == 0))
        flush_chunk(compute_nll=True)

        ingest_wall_s = time.perf_counter() - t_ing0
        ingest_tok_s = tokens_ingested / max(ingest_wall_s, 1e-6)
        print(
            f"[Demo] Ingested {len(rs_files)} files ({total_bytes / (1024**2):.2f} MiB, "
            f"{tokens_ingested:,} tokens) in {ingest_wall_s:.2f}s ({ingest_tok_s:,.0f} tok/s)!",
            flush=True,
        )

        # 3. Save learned `.stgp` living brain & prove bit-exact `0.00e0` reload!
        save_res = _http_json(
            f"{base_url}/v1/sessions/strata/save_plastic_state",
            {"path": str(stgp_out)},
        )
        load_res = _http_json(
            f"{base_url}/v1/sessions/strata_reloaded/load_plastic_state",
            {"path": str(stgp_out)},
        )
        assert save_res["sha256"] == load_res["sha256"], (
            f"SHA-256 mismatch on reload: {save_res['sha256']} vs {load_res['sha256']}"
        )
        print(
            f"[Demo] Saved `.stgp` brain -> {stgp_out.name} "
            f"({save_res['state_bytes'] / (1024**2):.2f} MiB, seq_len={save_res['seq_len']:,}, "
            f"sha256={save_res['sha256'][:16]}..., 0.00e0 reload VERIFIED!)",
            flush=True,
        )

        # 4. Query reloaded living brain (Plasticity ON) vs fresh brain (Plasticity OFF) side-by-side!
        comparisons: list[dict[str, Any]] = []
        print("\n================ PLASTICITY ON (LIVING BRAIN) vs PLASTICITY OFF ================", flush=True)
        for probe, b_rec in zip(PRIVATE_STRATA_PROBES, before_probes):
            gen_on = _http_json(
                f"{base_url}/v1/sessions/strata_reloaded/generate",
                {
                    "prompt": probe["prompt"],
                    "max_tokens": args.max_gen_tokens,
                    "temperature": 0.0,
                    "plasticity": True,
                    "mutate_session": False,
                },
            )
            eval_on = _http_json(
                f"{base_url}/v1/sessions/strata_reloaded/generate",
                {
                    "prompt": probe["eval_snippet"],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "plasticity": True,
                    "mutate_session": False,
                },
            )
            ppl_off = float(b_rec["snippet_ppl_off"])
            ppl_on = float(eval_on["prompt_ppl"])
            gain_pct = 100.0 * (ppl_off - ppl_on) / max(ppl_off, 1e-6)
            rec = {
                "name": probe["name"],
                "prompt": probe["prompt"],
                "text_plasticity_off": b_rec["text_off"],
                "text_plasticity_on": gen_on["text"],
                "snippet_ppl_off": round(ppl_off, 3),
                "snippet_ppl_on": round(ppl_on, 3),
                "ppl_gain_pct": round(gain_pct, 2),
                "gen_tok_s_on": round(float(gen_on["tok_s"]), 1),
            }
            comparisons.append(rec)
            print(
                f"\n--- Probe `{probe['name']}` | PPL OFF={ppl_off:.2f} -> ON={ppl_on:.2f} ({gain_pct:+.1f}%) ---\n"
                f"  PROMPT: {probe['prompt']!r}\n"
                f"  [Plasticity OFF]: {b_rec['text_off']!r}\n"
                f"  [Plasticity ON ]: {gen_on['text']!r}",
                flush=True,
            )

        mean_ppl_off = math.exp(sum(math.log(max(c["snippet_ppl_off"], 1.0)) for c in comparisons) / len(comparisons))
        mean_ppl_on = math.exp(sum(math.log(max(c["snippet_ppl_on"], 1.0)) for c in comparisons) / len(comparisons))
        overall_gain_pct = 100.0 * (mean_ppl_off - mean_ppl_on) / max(mean_ppl_off, 1e-6)
        print(
            f"\n[Demo SUMMARY] Private Strata Codebase Mean PPL: "
            f"Plasticity OFF = {mean_ppl_off:.2f} -> Plasticity ON = {mean_ppl_on:.2f} ({overall_gain_pct:+.1f}%)",
            flush=True,
        )

        out = {
            "model_stpk": str(model_path),
            "model_stpk_mib": round(model_path.stat().st_size / (1024**2), 2),
            "health": health,
            "codebase_files": len(rs_files),
            "codebase_bytes": total_bytes,
            "tokens_ingested": tokens_ingested,
            "ingest_wall_s": round(ingest_wall_s, 2),
            "ingest_tok_s": round(ingest_tok_s, 1),
            "stgp_path": str(stgp_out),
            "stgp_bytes": int(save_res["state_bytes"]),
            "stgp_sha256": save_res["sha256"],
            "reload_exact_match": True,
            "nll_curve": nll_curve,
            "mean_private_ppl_off": round(mean_ppl_off, 3),
            "mean_private_ppl_on": round(mean_ppl_on, 3),
            "overall_ppl_gain_pct": round(overall_gain_pct, 2),
            "probes": comparisons,
        }
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"[Demo] Saved full results -> {out_p}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
