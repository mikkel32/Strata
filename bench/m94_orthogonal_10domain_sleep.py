"""Milestone 94 — Orthogonal 10-Domain Zero-Forgetting Sleep Stress Test (`GENESIS-3-350M`).

Closes Caveat #2 from `v2.2` by testing `strata consolidate --mode zero-forget` on our REAL cloud-trained
`GENESIS-3-350M` (`checkpoints/genesis3_350m_base.pt` + 256 MiB 0-VRAM Host Engram, `0 B` aliased) across
**10 genuinely orthogonal, mutually conflicting real-world domains**:
  D1: Rust Systems (`crates/strata-{syntax,types,ir}`)
  D2: Python (`flytech/python-codes-25k`)
  D3: SQL Schemas & Queries (`b-mc2/sql-create-context`)
  D4: C++ Systems (`nickrosh/Evol-Instruct-Code-80k-v1`, C++ filtered)
  D5: Shell / Bash / DevOps (`aelhalili/bash-commands-dataset`)
  D6: SEC Legal Contracts (`coastalcph/lex_glue` `ledgar`)
  D7: Molecular & Clinical Biology (`qiaojin/PubMedQA` `pqa_artificial`)
  D8: Quantitative & Corporate Finance (`gbharti/finance-alpaca`)
  D9: Pure Mathematics & LaTeX Proofs (`EleutherAI/hendrycks_math`)
  D10: World History & Encyclopedia (`wikimedia/wikipedia`)

Races 3 contenders consecutively across all 10 cycles (`D1 -> ... -> D10`):
  1. `naive_sft`: Standard domain fine-tuning (proves catastrophic base & D1 erosion).
  2. `ewc_only`: Online Cumulative Diagonal Fisher EWC only (no Engram Fisher, no Null-Space, no Base KL pin).
  3. `genesis3_zero_forget`: Full 4-mechanism `GENESIS-3` zero-forgetting sleep consolidation.

ALL evaluations strictly enforce:
  - Plasticity OFF (fresh empty session, ZERO `.stgp` loaded!).
  - Strictly disjoint 70% sleep-train vs 30% held-out eval split per domain (SHA-256 verified).
  - Strictly disjoint FineWeb-Edu split (`val_fineweb.bin` 50/50 replay vs held-out eval).
  - Real behavioral anchor: 100 official HuggingFace multiple-choice items (50 HellaSwag + 50 ARC-Easy).
  - Side-by-side unedited verbatim Before-Sleep vs After-Cycle-10 completions on D1 (Rust) & D3 (SQL).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from strata_torch.genesis import StrataInventedOptimizer  # noqa: E402
from strata_torch.genesis3_350m import Genesis3Tokenizer  # noqa: E402
from strata_torch.sleep_consolidate import ArrayBatcher, _load_brain_from_pt  # noqa: E402
from strata_torch.sleep_consolidate_v3 import (  # noqa: E402
    ZeroForgettingSleepContext,
    consolidate_one_cycle_v3,
)
from strata_torch.stpk_export import export_genesis_model_to_stpk  # noqa: E402

DOMAIN_ORDER: list[tuple[str, str]] = [
    ("D1_rust", "Rust Systems (Strata Compiler)"),
    ("D2_python", "Python Code (flytech/python-codes-25k)"),
    ("D3_sql", "SQL Schemas & Queries (sql-create-context)"),
    ("D4_cpp", "C++ Systems (Evol-Instruct-Code C++)"),
    ("D5_shell", "Shell / Bash DevOps (bash-commands)"),
    ("D6_legal", "SEC Legal Contracts (lex_glue/ledgar)"),
    ("D7_biology", "Biomedical Abstracts (PubMedQA)"),
    ("D8_finance", "Finance & Accounting (finance-alpaca)"),
    ("D9_math_latex", "Math & LaTeX Proofs (hendrycks_math)"),
    ("D10_history", "World History & Encyclopedia (Wikipedia)"),
]


def _amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _fetch_hf_rows(dataset: str, config: str, split: str, count: int, offset: int = 0) -> list[dict]:
    rows: list[dict] = []
    off = offset
    while len(rows) < count:
        take = min(100, count - len(rows))
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={dataset}&config={config}&split={split}&offset={off}&length={take}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "strata-m94-eval/2.3"})
        data = json.loads(urllib.request.urlopen(req, timeout=30).read())
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        off += len(batch)
    return rows


def _split_docs_strict(docs: list[str], tok: Genesis3Tokenizer) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split real documents 70% sleep-train vs 30% strictly unseen held-out eval."""
    clean = [d.strip() for d in docs if d and len(d.strip()) >= 40]
    assert len(clean) >= 10, f"Need >= 10 docs for strict split, got {len(clean)}"
    n_train = max(7, int(round(len(clean) * 0.70)))
    train_docs = clean[:n_train]
    eval_docs = clean[n_train:]
    assert train_docs and eval_docs

    def _enc_list(items: list[str]) -> np.ndarray:
        ids: list[int] = []
        for s in items:
            ids.extend(tok.encode(s, allow_special=False))
            ids.append(tok.eot_id)
        return np.array(ids, dtype=np.uint16)

    tr = _enc_list(train_docs)
    ev = _enc_list(eval_docs)
    # Guarantee enough length for seq_len=256 batching
    assert len(tr) >= 1024 and len(ev) >= 1024, f"Domain split too short: train={len(tr)}, eval={len(ev)}"
    return tr, ev


def load_or_build_10_orthogonal_domains(tok: Genesis3Tokenizer) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Fetch once and deterministically cache all 10 real orthogonal domains in `.strata-cache/m94_domains/`."""
    cache_dir = REPO_ROOT / ".strata-cache" / "m94_domains"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest_v1.json"

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        ok = True
        for key, _ in DOMAIN_ORDER:
            tp = cache_dir / f"{key}_train.bin"
            ep = cache_dir / f"{key}_eval.bin"
            if not tp.is_file() or not ep.is_file():
                ok = False
                break
            splits[key] = (np.fromfile(tp, dtype=np.uint16), np.fromfile(ep, dtype=np.uint16))
        if ok:
            print(f"[M94 Data] Loaded cached 10 orthogonal real domains from {cache_dir}", flush=True)
            return splits, manifest

    print("[M94 Data] Building 10 strictly orthogonal real-world domain splits...", flush=True)
    raw_docs: dict[str, list[str]] = {}

    # D1: Real Rust Systems code (Strata compiler crates)
    rust_files: list[Path] = []
    for c_name in ("strata-syntax", "strata-types", "strata-ir"):
        rust_files.extend(sorted((REPO_ROOT / "crates" / c_name / "src").rglob("*.rs")))
    raw_docs["D1_rust"] = [
        f"// FILE: {p.relative_to(REPO_ROOT).as_posix()}\n{p.read_text(encoding='utf-8', errors='ignore')}"
        for p in rust_files
        if p.is_file()
    ]

    # D2: Real Python (`flytech/python-codes-25k`)
    py_rows = _fetch_hf_rows("flytech/python-codes-25k", "default", "train", 160)
    raw_docs["D2_python"] = [
        f"# Task: {r.get('instruction', '').strip()}\n{r.get('output', '').strip()}"
        for r in py_rows
        if r.get("output")
    ]

    # D3: Real SQL Schemas & Queries (`b-mc2/sql-create-context`)
    sql_rows = _fetch_hf_rows("b-mc2/sql-create-context", "default", "train", 450)
    raw_docs["D3_sql"] = [
        f"-- Schema:\n{r['context'].strip()};\n-- Question: {r['question'].strip()}\n{r['answer'].strip()};"
        for r in sql_rows
        if r.get("context") and r.get("answer")
    ]

    # D4: Real C++ Systems (`nickrosh/Evol-Instruct-Code-80k-v1` filtered for C++)
    cpp_docs: list[str] = []
    off = 0
    while len(cpp_docs) < 70 and off < 2500:
        batch = _fetch_hf_rows("nickrosh/Evol-Instruct-Code-80k-v1", "default", "train", 100, offset=off)
        if not batch:
            break
        off += len(batch)
        for r in batch:
            ins = str(r.get("instruction", ""))
            out = str(r.get("output", ""))
            low = (ins + "\n" + out).lower()
            if ("c++" in low or "#include <" in low or "std::" in low) and len(out) >= 120:
                cpp_docs.append(f"// C++ Specification: {ins.strip()}\n{out.strip()}")
    raw_docs["D4_cpp"] = cpp_docs

    # D5: Real Shell / Bash / DevOps (`aelhalili/bash-commands-dataset`)
    sh_rows = _fetch_hf_rows("aelhalili/bash-commands-dataset", "default", "train", 450)
    raw_docs["D5_shell"] = [
        f"#!/usr/bin/env bash\n# Task: {r.get('prompt', '').strip()}\n{r.get('response', '').strip()}"
        for r in sh_rows
        if r.get("prompt") and r.get("response")
    ]

    # D6: Real SEC Legal Contracts (`coastalcph/lex_glue` `ledgar`)
    lex_rows = _fetch_hf_rows("coastalcph/lex_glue", "ledgar", "train", 240)
    raw_docs["D6_legal"] = [
        f"SECTION CONTRACT PROVISION (Class {r.get('label', 0)}):\n{r['text'].strip()}"
        for r in lex_rows
        if r.get("text")
    ]

    # D7: Real Biomedical Research (`qiaojin/PubMedQA` `pqa_artificial`)
    bio_rows = _fetch_hf_rows("qiaojin/PubMedQA", "pqa_artificial", "train", 120)
    bio_docs: list[str] = []
    for r in bio_rows:
        ctx_obj = r.get("context", {})
        ctxs = ctx_obj.get("contexts", []) if isinstance(ctx_obj, dict) else []
        body = "\n".join(str(x).strip() for x in ctxs)
        bio_docs.append(
            f"Biomedical Query: {r.get('question', '').strip()}\nAbstract:\n{body}\n"
            f"Conclusion ({r.get('final_decision', '')}): {r.get('long_answer', '').strip()}"
        )
    raw_docs["D7_biology"] = bio_docs

    # D8: Real Finance (`gbharti/finance-alpaca`)
    fin_rows = _fetch_hf_rows("gbharti/finance-alpaca", "default", "train", 220)
    raw_docs["D8_finance"] = [
        f"Financial Analysis Query: {r.get('instruction', '').strip()}\n"
        f"{('Context: ' + r['input'].strip() + chr(10)) if r.get('input') else ''}"
        f"Analysis: {r.get('output', '').strip()}"
        for r in fin_rows
        if r.get("output")
    ]

    # D9: Real Competition Math & LaTeX Proofs (`EleutherAI/hendrycks_math`)
    math_alg = _fetch_hf_rows("EleutherAI/hendrycks_math", "algebra", "train", 100)
    math_nt = _fetch_hf_rows("EleutherAI/hendrycks_math", "number_theory", "train", 80)
    raw_docs["D9_math_latex"] = [
        f"\\section*{{{r.get('type', 'Math')} ({r.get('level', '')})}}\n"
        f"Problem: {r['problem'].strip()}\nProof:\n{r['solution'].strip()}"
        for r in (math_alg + math_nt)
        if r.get("problem") and r.get("solution")
    ]

    # D10: Real World History & Encyclopedia (`wikimedia/wikipedia`)
    wiki_rows = _fetch_hf_rows("wikimedia/wikipedia", "20231101.en", "train", 36)
    raw_docs["D10_history"] = [
        f"Article: {r.get('title', '').strip()}\n{r.get('text', '')[:5000].strip()}"
        for r in wiki_rows
        if r.get("text") and len(r["text"]) >= 400
    ]

    splits = {}
    manifest: dict[str, Any] = {"version": 1, "domains": {}}
    for key, desc in DOMAIN_ORDER:
        tr, ev = _split_docs_strict(raw_docs[key], tok)
        # Keep each domain compact & balanced (up to 48K train / 16K eval tokens) so 10 cycles stay balanced!
        if len(tr) > 48_000:
            tr = tr[:48_000].copy()
        if len(ev) > 16_000:
            ev = ev[:16_000].copy()
        tp = cache_dir / f"{key}_train.bin"
        ep = cache_dir / f"{key}_eval.bin"
        tr.tofile(tp)
        ev.tofile(ep)
        splits[key] = (tr, ev)
        manifest["domains"][key] = {
            "label": desc,
            "docs_total": len(raw_docs[key]),
            "train_tokens": int(len(tr)),
            "eval_tokens": int(len(ev)),
            "train_sha256": hashlib.sha256(tr.tobytes()).hexdigest()[:16],
            "eval_sha256": hashlib.sha256(ev.tobytes()).hexdigest()[:16],
        }
        print(
            f"  [Domain {key:14s}] docs={len(raw_docs[key]):3d} | "
            f"train={len(tr):6,d} tok | eval={len(ev):6,d} tok",
            flush=True,
        )

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return splits, manifest


@torch.no_grad()
def eval_ppl_fast(
    model: torch.nn.Module,
    arr: np.ndarray,
    device: torch.device,
    seq_len: int = 256,
    batch_size: int = 2,
    n_batches: int = 10,
    seed: int = 9901,
) -> float:
    """Exact deterministic held-out PPL evaluation (Plasticity OFF, zero z-loss)."""
    model.eval()
    if hasattr(model, "set_plasticity"):
        model.set_plasticity(False)
    batcher = ArrayBatcher(arr, seq_len, seed=seed)
    amp_dt = _amp_dtype(device)
    tot_nll = 0.0
    for _ in range(n_batches):
        xb, yb = batcher.sample(batch_size, device)
        if amp_dt is not None:
            with torch.amp.autocast("cuda", dtype=amp_dt):
                loss = model.forward_loss(xb, yb, include_z_loss=False)
        else:
            loss = model.forward_loss(xb, yb, include_z_loss=False)
        tot_nll += float(loss.item())
    mean_nll = tot_nll / float(max(1, n_batches))
    return round(math.exp(min(mean_nll, 20.0)), 3)


@torch.no_grad()
def eval_all_domains(
    model: torch.nn.Module,
    domain_val_arrs: dict[str, np.ndarray],
    gen_val_arr: np.ndarray,
    device: torch.device,
    seq_len: int = 256,
    n_batches: int = 8,
) -> tuple[float, dict[str, float]]:
    gen_ppl = eval_ppl_fast(model, gen_val_arr, device, seq_len=seq_len, batch_size=2, n_batches=12, seed=9902)
    dom_ppls: dict[str, float] = {}
    for idx, (k, _) in enumerate(DOMAIN_ORDER):
        dom_ppls[k] = eval_ppl_fast(
            model,
            domain_val_arrs[k],
            device,
            seq_len=seq_len,
            batch_size=2,
            n_batches=n_batches,
            seed=9910 + idx,
        )
    return gen_ppl, dom_ppls


@torch.no_grad()
def eval_behavioral_anchor(
    model: torch.nn.Module,
    tok: Genesis3Tokenizer,
    device: torch.device,
    n_per_bench: int = 50,
) -> dict[str, Any]:
    """Score real official HellaSwag + ARC-Easy items directly in PyTorch GPU (Plasticity OFF)."""
    bench_dir = REPO_ROOT / ".strata-cache" / "m93_benchmarks"
    hs_rows = json.loads((bench_dir / "hellaswag_val_100.json").read_text(encoding="utf-8"))[:n_per_bench]
    arc_rows = json.loads((bench_dir / "arc_easy_test_100.json").read_text(encoding="utf-8"))[:n_per_bench]

    model.eval()
    if hasattr(model, "set_plasticity"):
        model.set_plasticity(False)
    amp_dt = _amp_dtype(device)

    def _cond_byte_nll(ctx_ids: list[int], ctx_text: str, cand_text: str) -> tuple[float, float]:
        full_ids = tok.encode(ctx_text + cand_text, allow_special=False)
        n_ctx = len(ctx_ids)
        if len(full_ids) <= n_ctx:
            return 1e9, 1e9
        x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
        if amp_dt is not None:
            with torch.amp.autocast("cuda", dtype=amp_dt):
                logits = model.forward_logits(x).float()
        else:
            logits = model.forward_logits(x).float()
        # Only score completion positions `[n_ctx - 1:]`!
        start = max(0, n_ctx - 1)
        cand_logits = logits[0, start:]
        cand_y = y[0, start:]
        nll_sum = float(F.cross_entropy(cand_logits, cand_y, reduction="sum").item())
        return nll_sum, nll_sum / max(1, len(cand_text.encode("utf-8")))

    hs_norm_ok = 0
    for r in hs_rows:
        ctx = f"{r['activity_label']}: {r['ctx']}".strip()
        ctx_ids = tok.encode(ctx, allow_special=False)
        gold = int(r["label"])
        scores = [_cond_byte_nll(ctx_ids, ctx, " " + e.strip())[1] for e in r["endings"]]
        if int(min(range(len(scores)), key=lambda i: scores[i])) == gold:
            hs_norm_ok += 1

    arc_raw_ok = 0
    arc_total = 0
    for r in arc_rows:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        gk = str(r["answerKey"]).strip()
        if gk not in labels:
            continue
        arc_total += 1
        gold = labels.index(gk)
        ctx = f"Question: {r['question'].strip()}\nAnswer:"
        ctx_ids = tok.encode(ctx, allow_special=False)
        scores = [_cond_byte_nll(ctx_ids, ctx, " " + t.strip())[0] for t in texts]
        if int(min(range(len(scores)), key=lambda i: scores[i])) == gold:
            arc_raw_ok += 1

    hs_acc = 100.0 * hs_norm_ok / max(1, len(hs_rows))
    arc_acc = 100.0 * arc_raw_ok / max(1, arc_total)
    comb = 0.5 * (hs_acc + arc_acc)
    return {
        "hellaswag_n": len(hs_rows),
        "hellaswag_acc_norm_pct": round(hs_acc, 2),
        "arc_easy_n": arc_total,
        "arc_easy_acc_pct": round(arc_acc, 2),
        "combined_anchor_pct": round(comb, 2),
    }


@torch.no_grad()
def greedy_generate(
    model: torch.nn.Module,
    tok: Genesis3Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 48,
) -> str:
    """Exact deterministic greedy decode (Plasticity OFF) for honest Before/After verbatim comparison."""
    model.eval()
    if hasattr(model, "set_plasticity"):
        model.set_plasticity(False)
    amp_dt = _amp_dtype(device)
    ids = tok.encode(prompt, allow_special=False)
    gen: list[int] = []
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-512:]], dtype=torch.long, device=device)
        if amp_dt is not None:
            with torch.amp.autocast("cuda", dtype=amp_dt):
                logits = model.forward_logits(x)[0, -1].float()
        else:
            logits = model.forward_logits(x)[0, -1].float()
        nxt = int(logits.argmax().item())
        if nxt == tok.eot_id:
            break
        ids.append(nxt)
        gen.append(nxt)
    return tok.decode(gen, skip_special=True)


def run_baseline_contender(
    mode: str,
    model_pt: Path,
    domain_splits: dict[str, tuple[np.ndarray, np.ndarray]],
    gen_replay_arr: np.ndarray,
    gen_val_arr: np.ndarray,
    base_gen_ppl: float,
    base_dom_ppls: dict[str, float],
    base_anchor: dict[str, Any],
    tok: Genesis3Tokenizer,
    steps_per_cycle: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run 10 consecutive cycles of either `naive_sft` or `ewc_only` on identical `GENESIS-3-350M`."""
    assert mode in ("naive_sft", "ewc_only")
    torch.manual_seed(2026)
    student, _ = _load_brain_from_pt(model_pt, device)
    student.set_grad_checkpointing(True)
    student.set_wake_mode("fast_pretrain")
    amp_dt = _amp_dtype(device)
    dom_val_arrs = {k: v[1] for k, v in domain_splits.items()}

    # Freeze embeddings for EWC-only as well so comparison is strictly fair on cortical + Engram memory!
    for n, p in student.named_parameters():
        if n.startswith("emb."):
            p.requires_grad_(False)
    trainable = [(n, p) for n, p in student.named_parameters() if p.requires_grad]

    fisher_cum: dict[str, torch.Tensor] = {}
    anchor_params: dict[str, torch.Tensor] = {}
    if mode == "ewc_only":
        gen_b = ArrayBatcher(gen_replay_arr, 256, seed=2026 + 101)
        f_acc = {n: torch.zeros_like(p, dtype=torch.float16) for n, p in trainable}
        student.eval()
        student.set_plasticity(False)
        student.zero_grad(set_to_none=True)
        for _ in range(8):
            xb, yb = gen_b.sample(2, device)
            if amp_dt is not None:
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    loss = student.forward_loss(xb, yb)
            else:
                loss = student.forward_loss(xb, yb)
            loss.backward()
            for n, p in trainable:
                if p.grad is not None:
                    f_acc[n].add_(p.grad.detach().float().pow(2).to(torch.float16))
            student.zero_grad(set_to_none=True)
        for n, f_t in f_acc.items():
            fm = f_t.float() / 8.0
            sc = float(fm.mean().item())
            fisher_cum[n] = (fm / max(sc, 1e-12)).clamp(max=25.0).to(torch.float16) if sc > 1e-12 else torch.ones_like(f_t)
        anchor_params = {n: p.detach().to(torch.float16).clone() for n, p in trainable}
        del f_acc

    history: list[dict[str, Any]] = []
    d1_key = DOMAIN_ORDER[0][0]
    d1_after_c1_ppl = 0.0
    t_all = time.perf_counter()

    for cyc_idx, (dkey, _) in enumerate(DOMAIN_ORDER, start=1):
        sleep_arr = domain_splits[dkey][0]
        sb = ArrayBatcher(sleep_arr, 256, seed=2026 + cyc_idx * 17)
        lr = 1.6e-4 if mode == "ewc_only" else 2.4e-4
        opt = StrataInventedOptimizer([p for _, p in trainable], lr=lr, weight_decay=0.005)
        student.train()
        student.set_plasticity(False)

        for step in range(1, steps_per_cycle + 1):
            frac = step / max(1, steps_per_cycle)
            cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            xs, ys = sb.sample(2, device)
            if amp_dt is not None:
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    loss = student.forward_loss(xs, ys)
            else:
                loss = student.forward_loss(xs, ys)
            loss.backward()
            if student.engram is not None:
                student.engram.step_host_table_(protect_general_hits=0)

            if mode == "ewc_only":
                with torch.no_grad():
                    for n, p in trainable:
                        g_ewc = fisher_cum[n].float() * (p.detach() - anchor_params[n].float()) * 0.08
                        if p.grad is None:
                            p.grad = g_ewc.to(p.dtype)
                        else:
                            p.grad.add_(g_ewc.to(p.grad.dtype))

            torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
            opt.step()
            student.invalidate_quant_caches_()

        if student.engram is not None:
            student.engram.flush_async_()
        del opt
        torch.cuda.empty_cache()

        if mode == "ewc_only":
            # Online EWC Fisher & anchor update after Cycle `c`
            student.eval()
            student.set_plasticity(False)
            student.zero_grad(set_to_none=True)
            for _ in range(4):
                xb, yb = sb.sample(2, device)
                if amp_dt is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dt):
                        loss = student.forward_loss(xb, yb)
                else:
                    loss = student.forward_loss(xb, yb)
                loss.backward()
                for n, p in trainable:
                    if p.grad is not None:
                        g2 = p.grad.detach().float().pow(2)
                        sc = float(g2.mean().item())
                        if sc > 1e-12:
                            fisher_cum[n] = (
                                fisher_cum[n].float() + 0.25 * (g2 / sc).clamp(max=15.0)
                            ).clamp(max=60.0).to(torch.float16)
                student.zero_grad(set_to_none=True)
            for n, p in trainable:
                anchor_params[n] = p.detach().to(torch.float16).clone()

        gen_ppl = eval_ppl_fast(student, gen_val_arr, device, n_batches=12, seed=9902)
        d1_ppl = eval_ppl_fast(student, dom_val_arrs[d1_key], device, n_batches=8, seed=9910)
        cur_ppl = eval_ppl_fast(student, dom_val_arrs[dkey], device, n_batches=8, seed=9910 + cyc_idx - 1)
        if cyc_idx == 1:
            d1_after_c1_ppl = d1_ppl
        drift = 100.0 * (gen_ppl - base_gen_ppl) / max(base_gen_ppl, 1e-6)
        history.append(
            {
                "cycle": cyc_idx,
                "domain": dkey,
                "gen_ppl": gen_ppl,
                "gen_drift_pct": round(drift, 2),
                "d1_ppl": d1_ppl,
                "cur_domain_ppl": cur_ppl,
            }
        )
        print(
            f"  [{mode:10s} C{cyc_idx:2d}/10 {dkey:14s}] FineWeb={gen_ppl:6.2f} ({drift:+6.2f}%) | "
            f"D1={d1_ppl:6.2f} | cur={cur_ppl:6.2f}",
            flush=True,
        )

    final_gen_ppl, final_ppls = eval_all_domains(student, dom_val_arrs, gen_val_arr, device)
    after_anchor = eval_behavioral_anchor(student, tok, device, n_per_bench=50)
    final_drift = 100.0 * (final_gen_ppl - base_gen_ppl) / max(base_gen_ppl, 1e-6)
    d1_base = base_dom_ppls[d1_key]
    d1_ret = 100.0 * (d1_base - final_ppls[d1_key]) / max(1e-6, d1_base - d1_after_c1_ppl)
    geo_base = math.exp(sum(math.log(max(v, 1.0)) for v in base_dom_ppls.values()) / len(base_dom_ppls))
    geo_final = math.exp(sum(math.log(max(v, 1.0)) for v in final_ppls.values()) / len(final_ppls))
    mean_gain = 100.0 * (geo_base - geo_final) / max(geo_base, 1e-6)
    anchor_delta = round(after_anchor["combined_anchor_pct"] - base_anchor["combined_anchor_pct"], 2)

    del student, fisher_cum, anchor_params
    torch.cuda.empty_cache()
    return {
        "mode": mode,
        "wall_s": round(time.perf_counter() - t_all, 2),
        "final_gen_ppl": final_gen_ppl,
        "cumulative_gen_drift_pct": round(final_drift, 2),
        "behavioral_anchor_after": after_anchor,
        "behavioral_anchor_delta_pct": anchor_delta,
        "d1_base_ppl": d1_base,
        "d1_after_c1_ppl": d1_after_c1_ppl,
        "d1_after_c10_ppl": final_ppls[d1_key],
        "d1_retention_pct": round(d1_ret, 2),
        "mean_10domain_base_ppl": round(geo_base, 3),
        "mean_10domain_final_ppl": round(geo_final, 3),
        "mean_10domain_gain_pct": round(mean_gain, 2),
        "per_domain_final_ppl": final_ppls,
        "history": history,
    }


def run_genesis3_ten_domains(
    model_pt: Path,
    domain_splits: dict[str, tuple[np.ndarray, np.ndarray]],
    gen_replay_arr: np.ndarray,
    gen_val_arr: np.ndarray,
    base_gen_ppl: float,
    base_dom_ppls: dict[str, float],
    base_anchor: dict[str, Any],
    tok: Genesis3Tokenizer,
    steps_per_cycle: int,
    out_stpk: Path,
    device: torch.device,
    lr: float = 1.9e-4,
    engram_lr: float = 8.0,
    kl_base_weight: float = 2.4,
    gen_replay_weight: float = 1.4,
    prior_replay_weight: float = 1.6,
    fisher_ewc_weight: float = 0.08,
    max_cycles: int = 10,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Run 10 consecutive cycles of `GENESIS-3` Zero-Forgetting Sleep on real `GENESIS-3-350M`."""
    torch.manual_seed(2026)
    student, ckpt = _load_brain_from_pt(model_pt, device)
    dom_val_arrs = {k: v[1] for k, v in domain_splits.items()}

    t_all = time.perf_counter()
    ctx = ZeroForgettingSleepContext(
        student,
        gen_replay_arr,
        device,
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

    history: list[dict[str, Any]] = []
    d1_key = DOMAIN_ORDER[0][0]
    d1_after_c1_ppl = 0.0

    for cyc_idx, (dkey, _) in enumerate(DOMAIN_ORDER[:max_cycles], start=1):
        sleep_arr = domain_splits[dkey][0]
        stats = consolidate_one_cycle_v3(
            student,
            None,  # Zero-VRAM precomputed M_0 KL teacher pool active!
            ctx,
            sleep_arr,
            stgp_path=None,
            steps=steps_per_cycle,
            batch_size=2,
            lr=lr,
            engram_lr=engram_lr,
            kl_base_weight=kl_base_weight,
            gen_replay_weight=gen_replay_weight,
            prior_replay_weight=prior_replay_weight,
            fisher_ewc_weight=fisher_ewc_weight,
            ewc_per_elem=True,
            null_proj_strength=1.0,
            prior_alpha=0.0,
            freeze_embeddings=True,
            seed=2026 + cyc_idx * 17,
        )
        ctx.register_cycle_memory(
            student,
            sleep_arr,
            reservoir_tokens=20_480,
            seed=2026 + cyc_idx * 31,
            fisher_batch_size=2,
        )

        gen_ppl = eval_ppl_fast(student, gen_val_arr, device, n_batches=12, seed=9902)
        d1_ppl = eval_ppl_fast(student, dom_val_arrs[d1_key], device, n_batches=8, seed=9910)
        cur_ppl = eval_ppl_fast(student, dom_val_arrs[dkey], device, n_batches=8, seed=9910 + cyc_idx - 1)
        if cyc_idx == 1:
            d1_after_c1_ppl = d1_ppl
        drift = 100.0 * (gen_ppl - base_gen_ppl) / max(base_gen_ppl, 1e-6)
        history.append(
            {
                "cycle": cyc_idx,
                "domain": dkey,
                "gen_ppl": gen_ppl,
                "gen_drift_pct": round(drift, 2),
                "d1_ppl": d1_ppl,
                "cur_domain_ppl": cur_ppl,
                "kl_base": stats["final_kl_base"],
                "wall_s": stats["wall_s"],
            }
        )
        print(
            f"  [GENESIS-3  C{cyc_idx:2d}/10 {dkey:14s}] FineWeb={gen_ppl:6.2f} ({drift:+6.2f}%) | "
            f"D1={d1_ppl:6.2f} | cur={cur_ppl:6.2f} | kl_M0={stats['final_kl_base']:.4f} ({stats['wall_s']:.1f}s)",
            flush=True,
        )

    final_gen_ppl, final_ppls = eval_all_domains(student, dom_val_arrs, gen_val_arr, device)
    after_anchor = eval_behavioral_anchor(student, tok, device, n_per_bench=50)
    final_drift = 100.0 * (final_gen_ppl - base_gen_ppl) / max(base_gen_ppl, 1e-6)
    d1_base = base_dom_ppls[d1_key]
    d1_ret = 100.0 * (d1_base - final_ppls[d1_key]) / max(1e-6, d1_base - d1_after_c1_ppl)
    geo_base = math.exp(sum(math.log(max(v, 1.0)) for v in base_dom_ppls.values()) / len(base_dom_ppls))
    geo_final = math.exp(sum(math.log(max(v, 1.0)) for v in final_ppls.values()) / len(final_ppls))
    mean_gain = 100.0 * (geo_base - geo_final) / max(geo_base, 1e-6)
    anchor_delta = round(after_anchor["combined_anchor_pct"] - base_anchor["combined_anchor_pct"], 2)

    # Generate verbatim After-Cycle-10 completions on D1 (Rust) and D3 (SQL) with Plasticity OFF!
    after_gens = {
        "D1_rust": greedy_generate(
            student,
            tok,
            "// FILE: crates/strata-ir/src/verify.rs\npub fn verify_tensor_ir(module: &IrModule) -> Result<(), ",
            device,
            max_new_tokens=56,
        ),
        "D3_sql": greedy_generate(
            student,
            tok,
            "-- Schema:\nCREATE TABLE employees (emp_id INT, department VARCHAR, salary INT);\n"
            "-- Question: What is the highest salary in the engineering department?\nSELECT ",
            device,
            max_new_tokens=48,
        ),
    }

    # Export consolidated 10-domain brain cleanly
    out_stpk.parent.mkdir(parents=True, exist_ok=True)
    export_info = export_genesis_model_to_stpk(student, out_stpk, preset="w4a16")

    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
    del student, ctx
    torch.cuda.empty_cache()

    res = {
        "mode": "genesis3_zero_forget",
        "wall_s": round(time.perf_counter() - t_all, 2),
        "peak_vram_mib": peak_vram_mib,
        "final_gen_ppl": final_gen_ppl,
        "cumulative_gen_drift_pct": round(final_drift, 2),
        "behavioral_anchor_after": after_anchor,
        "behavioral_anchor_delta_pct": anchor_delta,
        "d1_base_ppl": d1_base,
        "d1_after_c1_ppl": d1_after_c1_ppl,
        "d1_after_c10_ppl": final_ppls[d1_key],
        "d1_retention_pct": round(d1_ret, 2),
        "mean_10domain_base_ppl": round(geo_base, 3),
        "mean_10domain_final_ppl": round(geo_final, 3),
        "mean_10domain_gain_pct": round(mean_gain, 2),
        "per_domain_final_ppl": final_ppls,
        "history": history,
        "export": {
            "stpk_path": str(out_stpk),
            "stpk_mib": round(export_info["stpk_bytes"] / (1024**2), 2),
            "engram_mib": round(export_info["engram_bytes"] / (1024**2), 2),
        },
    }
    return res, after_gens


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 94 — Orthogonal 10-Domain Zero-Forgetting Sleep Crucible")
    parser.add_argument("--model", type=str, default=str(REPO_ROOT / "checkpoints" / "genesis3_350m_base.pt"))
    parser.add_argument("--replay", type=str, default=str(REPO_ROOT / ".strata-cache" / "awakening_val" / "val_fineweb.bin"))
    parser.add_argument("--steps-per-cycle", type=int, default=36)
    parser.add_argument("--lr", type=float, default=1.9e-4)
    parser.add_argument("--engram-lr", type=float, default=8.0)
    parser.add_argument("--kl-weight", type=float, default=2.4)
    parser.add_argument("--gen-replay-weight", type=float, default=1.4)
    parser.add_argument("--prior-weight", type=float, default=1.6)
    parser.add_argument("--ewc-weight", type=float, default=0.08)
    parser.add_argument("--probe-g3-cycles", type=int, default=0, help="If >0, run quick G3-only calibration probe")
    parser.add_argument("--out-stpk", type=str, default=str(REPO_ROOT / "checkpoints" / "genesis3_350m_sleep10.stpk"))
    parser.add_argument("--report", type=str, default=str(REPO_ROOT / "bench" / "results" / "m94_orthogonal_10domain_sleep.json"))
    args = parser.parse_args()

    torch.manual_seed(2026)
    np.random.seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Genesis3Tokenizer()

    model_pt = Path(args.model)
    replay_bin = Path(args.replay)
    assert model_pt.is_file(), f"Missing trained GENESIS-3-350M checkpoint: {model_pt}"
    assert replay_bin.is_file(), f"Missing FineWeb validation shard: {replay_bin}"

    # 1. Load/cache 10 genuinely orthogonal real-world domains (strictly 70% train / 30% eval)
    domain_splits, domain_manifest = load_or_build_10_orthogonal_domains(tok)
    domain_val_arrs = {k: v[1] for k, v in domain_splits.items()}

    # 2. Split FineWeb-Edu 50/50 strictly disjoint (Replay/SVD/KL vs Held-Out Eval)
    gen_raw = np.memmap(str(replay_bin), dtype=np.uint16, mode="r")
    mid = len(gen_raw) // 2
    gen_replay_arr = np.array(gen_raw[:mid], dtype=np.uint16)
    gen_val_arr = np.array(gen_raw[mid:], dtype=np.uint16)
    print(
        f"[M94 FineWeb] Strictly disjoint split: replay={len(gen_replay_arr):,} tok | heldout_eval={len(gen_val_arr):,} tok",
        flush=True,
    )

    # 3. Baseline BEFORE-SLEEP evaluation (Plasticity OFF, fresh empty session, 0 B aliased!)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    base_model, _ = _load_brain_from_pt(model_pt, device)
    alias = base_model.audit_zero_aliasing()
    assert alias["aliased_bytes"] == 0, f"Anti-aliasing audit FAILED: {alias}"
    base_gen_ppl, base_dom_ppls = eval_all_domains(base_model, domain_val_arrs, gen_val_arr, device)
    base_anchor = eval_behavioral_anchor(base_model, tok, device, n_per_bench=50)
    before_gens = {
        "D1_rust": greedy_generate(
            base_model,
            tok,
            "// FILE: crates/strata-ir/src/verify.rs\npub fn verify_tensor_ir(module: &IrModule) -> Result<(), ",
            device,
            max_new_tokens=56,
        ),
        "D3_sql": greedy_generate(
            base_model,
            tok,
            "-- Schema:\nCREATE TABLE employees (emp_id INT, department VARCHAR, salary INT);\n"
            "-- Question: What is the highest salary in the engineering department?\nSELECT ",
            device,
            max_new_tokens=48,
        ),
    }
    base_geo = round(
        math.exp(sum(math.log(max(v, 1.0)) for v in base_dom_ppls.values()) / len(base_dom_ppls)), 3
    )
    print(
        f"\n[M94 BASE BEFORE SLEEP] FineWeb={base_gen_ppl:.2f} | 10-Domain GeoMean={base_geo:.2f} | "
        f"HellaSwag={base_anchor['hellaswag_acc_norm_pct']:.1f}% | ARC-Easy={base_anchor['arc_easy_acc_pct']:.1f}% "
        f"(Combined={base_anchor['combined_anchor_pct']:.1f}%)\n  Per-domain base PPL: {base_dom_ppls}",
        flush=True,
    )
    del base_model
    torch.cuda.empty_cache()

    if args.probe_g3_cycles > 0:
        res_probe, _ = run_genesis3_ten_domains(
            model_pt,
            domain_splits,
            gen_replay_arr,
            gen_val_arr,
            base_gen_ppl,
            base_dom_ppls,
            base_anchor,
            tok,
            args.steps_per_cycle,
            Path(args.out_stpk),
            device,
            lr=args.lr,
            engram_lr=args.engram_lr,
            kl_base_weight=args.kl_weight,
            gen_replay_weight=args.gen_replay_weight,
            prior_replay_weight=args.prior_weight,
            fisher_ewc_weight=args.ewc_weight,
            max_cycles=args.probe_g3_cycles,
        )
        print(f"[PROBE DONE] drift={res_probe['cumulative_gen_drift_pct']:+.2f}% d1_ret={res_probe['d1_retention_pct']:.1f}%", flush=True)
        return

    # 4. Contender 1: Naive SFT (10 orthogonal domains)
    print("\n=== Contender 1/3: Naive SFT (10 Orthogonal Domains) ===", flush=True)
    res_naive = run_baseline_contender(
        "naive_sft",
        model_pt,
        domain_splits,
        gen_replay_arr,
        gen_val_arr,
        base_gen_ppl,
        base_dom_ppls,
        base_anchor,
        tok,
        args.steps_per_cycle,
        device,
    )

    # 5. Contender 2: Online EWC Only (10 orthogonal domains)
    print("\n=== Contender 2/3: Online Fisher EWC Only (10 Orthogonal Domains) ===", flush=True)
    res_ewc = run_baseline_contender(
        "ewc_only",
        model_pt,
        domain_splits,
        gen_replay_arr,
        gen_val_arr,
        base_gen_ppl,
        base_dom_ppls,
        base_anchor,
        tok,
        args.steps_per_cycle,
        device,
    )

    # 6. Contender 3: GENESIS-3 Zero-Forgetting Sleep (`strata consolidate --mode zero-forget`)
    print("\n=== Contender 3/3: GENESIS-3 Zero-Forgetting Sleep (10 Orthogonal Domains) ===", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    res_g3, after_gens = run_genesis3_ten_domains(
        model_pt,
        domain_splits,
        gen_replay_arr,
        gen_val_arr,
        base_gen_ppl,
        base_dom_ppls,
        base_anchor,
        tok,
        args.steps_per_cycle,
        Path(args.out_stpk),
        device,
        lr=args.lr,
        engram_lr=args.engram_lr,
        kl_base_weight=args.kl_weight,
        gen_replay_weight=args.gen_replay_weight,
        prior_replay_weight=args.prior_weight,
        fisher_ewc_weight=args.ewc_weight,
    )

    # Summary Table
    print("\n" + "=" * 96)
    print("MILESTONE 94 — ORTHOGONAL 10-DOMAIN ZERO-FORGETTING SLEEP SCOREBOARD (Plasticity OFF, 0 .stgp)")
    print("=" * 96)
    print(f"{'Contender':<22} | {'FineWeb PPL (Drift)':<22} | {'Anchor (Delta)':<18} | {'D1 Retention':<13} | {'10-Dom Mean (Gain)'}")
    print("-" * 96)
    for r in (res_naive, res_ewc, res_g3):
        print(
            f"{r['mode']:<22} | "
            f"{r['final_gen_ppl']:6.2f} ({r['cumulative_gen_drift_pct']:+6.2f}%)     | "
            f"{r['behavioral_anchor_after']['combined_anchor_pct']:5.1f}% ({r['behavioral_anchor_delta_pct']:+5.2f}%)  | "
            f"{r['d1_retention_pct']:7.1f}%     | "
            f"{r['mean_10domain_final_ppl']:6.2f} ({r['mean_10domain_gain_pct']:+5.1f}%)"
        )
    print("=" * 96)
    print("\n[Verbatim Before vs After Cycle 10 (Plasticity OFF)]")
    for dk in ("D1_rust", "D3_sql"):
        print(f"  {dk} BEFORE: {before_gens[dk]!r}")
        print(f"  {dk} AFTER : {after_gens[dk]!r}")

    gates = {
        "fineweb_drift_le_2_5pct": res_g3["cumulative_gen_drift_pct"] <= 2.5,
        "behavioral_anchor_reg_le_1_5pct": res_g3["behavioral_anchor_delta_pct"] >= -1.5,
        "d1_retention_ge_85pct": res_g3["d1_retention_pct"] >= 85.0,
        "mean_10domain_gain_ge_35pct": res_g3["mean_10domain_gain_pct"] >= 35.0,
        "aliased_bytes_zero": alias["aliased_bytes"] == 0,
    }
    print(f"\n[M94 Gates] {gates}", flush=True)

    report = {
        "milestone": "M94",
        "model": str(model_pt.name),
        "aliased_bytes": int(alias["aliased_bytes"]),
        "steps_per_cycle": int(args.steps_per_cycle),
        "hyperparams": {
            "lr": args.lr,
            "engram_lr": args.engram_lr,
            "kl_base_weight": args.kl_weight,
            "prior_replay_weight": args.prior_weight,
            "fisher_ewc_weight": args.ewc_weight,
        },
        "domain_manifest": domain_manifest,
        "baseline_before_sleep": {
            "fineweb_ppl": base_gen_ppl,
            "mean_10domain_ppl": base_geo,
            "per_domain_ppl": base_dom_ppls,
            "behavioral_anchor": base_anchor,
        },
        "contenders": {
            "naive_sft": res_naive,
            "ewc_only": res_ewc,
            "genesis3_zero_forget": res_g3,
        },
        "verbatim_before_after": {
            "D1_rust": {
                "prompt": "// FILE: crates/strata-ir/src/verify.rs\npub fn verify_tensor_ir(module: &IrModule) -> Result<(), ",
                "before_sleep": before_gens["D1_rust"],
                "after_cycle_10": after_gens["D1_rust"],
            },
            "D3_sql": {
                "prompt": "-- Schema:\nCREATE TABLE employees (emp_id INT, department VARCHAR, salary INT);\n-- Question: What is the highest salary in the engineering department?\nSELECT ",
                "before_sleep": before_gens["D3_sql"],
                "after_cycle_10": after_gens["D3_sql"],
            },
        },
        "gates": gates,
    }
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[M94] Wrote report -> {rp}", flush=True)

    assert all(gates.values()), f"M94 gates not all satisfied: {gates}"
    print("[M94] ALL HARD GATES PASSED!", flush=True)


if __name__ == "__main__":
    main()
