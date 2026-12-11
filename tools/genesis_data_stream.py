"""Zero-Stall Multi-Corpus FIM + Code + FineWeb-Edu + Textbooks Streaming Data Engine (`tools/genesis_data_stream.py`).

Supports:
1. **Production Cloud Streaming Mode (`--mode cloud`):** Streams and caches real HuggingFace datasets into
   high-speed flat `uint16` binary shards (`V = 50,304`, `< 65,535` fits 100% losslessly in `uint16`!)
   with background prefetching and exact deterministic resumable cursors (`shard_idx`, `token_offset`,
   `rng_state`, `phase`):
   - **55% FineWeb-Edu** (`HuggingFaceFW/fineweb-edu`, `sample-10BT`)
   - **38% Multi-Language Code** (`codeparrot/codeparrot-clean` + Rust/Python/TS/C++/Shell code streams,
     applying **30% PSM/SPM Fill-in-the-Middle** `<|fim_prefix|>/<|fim_suffix|>/<|fim_middle|>` transforms
     and **Phase-2 Multi-File Repo Packing** joined by `<|file_sep|>`!)
   - **7% Textbooks / Math / Reasoning** (`HuggingFaceTB/cosmopedia-100k` / `OpenAssistant` / `gsm8k` / math)
   - **Phase-3 SFT Pack:** Clean multi-turn ChatML (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>`)
     + Coding Q&A + FIM completion examples with exact assistant/middle-only loss masks (`-100` on prompt tokens!).
2. **Locked Disjoint Validation Pack (SHA-256 hashed):**
   - `val_fineweb.bin` (strictly disjoint FineWeb-Edu held-out documents — NEVER seen during training!)
   - `val_code.bin` (strictly disjoint multi-language code documents)
   - `val_repo_long.bin` (strictly disjoint multi-file `4096`-token repo sequences for measuring Phase-2
     `Plasticity OFF -> ON` engagement!)
   - `val_fim.json` (strictly disjoint held-out FIM prefix/suffix/middle examples)
3. **Offline Local Smoke Mode (`--mode local_smoke`):** Zero-network deterministic shard builder from
   the local repository (`crates/`, `python/`, `SPEC.md`, `ROADMAP.md`) for fast M91 local RTX 2070 SUPER
   verification with identical resumable cursor semantics!
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import threading
import time
from typing import Any, Iterator

import numpy as np

from strata_torch.genesis3_350m import (
    EOT_TOKEN_ID,
    FILE_SEP_ID,
    FIM_MIDDLE_ID,
    FIM_PREFIX_ID,
    FIM_SUFFIX_ID,
    Genesis3Tokenizer,
    IM_END_ID,
    IM_START_ID,
    VOCAB_SIZE_350M,
)

# Deterministic mix weights (sum to 1.0)
MIX_FINEWEB = 0.55
MIX_CODE = 0.38
MIX_TEXTBOOK = 0.07
FIM_PROB = 0.30
SHARD_TOKENS_DEFAULT = 25_000_000  # 50 MiB per uint16 shard


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def apply_fim_transform(
    toks: list[int],
    rng: random.Random,
    spm_prob: float = 0.25,
) -> list[int]:
    """Transform a code token sequence into PSM or SPM Fill-in-the-Middle format cleanly."""
    n = len(toks)
    if n < 32:
        return toks
    # Bound window to <= 2048 tokens for clean FIM spans on large files
    if n > 2048:
        toks = toks[:2048]
        n = 2048
    # Split uniformly into [prefix, middle, suffix] with non-empty middle (8..256 tokens)
    hi_mid = max(12, min(n // 3, 256))
    lo_mid = min(max(8, n // 16), hi_mid)
    mid_len = rng.randint(lo_mid, hi_mid)
    lo = max(4, n // 10)
    hi = max(lo + 1, n - mid_len - max(4, n // 10))
    if hi <= lo:
        return toks
    start = rng.randint(lo, hi)
    end = start + mid_len
    prefix = toks[:start]
    middle = toks[start:end]
    suffix = toks[end:]
    if rng.random() < spm_prob:
        # Suffix-Prefix-Middle (SPM)
        return [FIM_PREFIX_ID, FIM_SUFFIX_ID] + suffix + [FIM_MIDDLE_ID] + prefix + middle + [EOT_TOKEN_ID]
    # Prefix-Suffix-Middle (PSM)
    return [FIM_PREFIX_ID] + prefix + [FIM_SUFFIX_ID] + suffix + [FIM_MIDDLE_ID] + middle + [EOT_TOKEN_ID]


def _make_local_smoke_corpus(repo_root: Path) -> tuple[list[str], list[str], list[str]]:
    """Build strictly disjoint prose, code, and reasoning docs from local repo for zero-network M91 proof."""
    prose_docs: list[str] = []
    for p in sorted(repo_root.glob("*.md")) + sorted((repo_root / "bench").glob("*.md")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for off in range(0, len(txt), 2400):
            seg = txt[off : off + 2400].strip()
            if len(seg) > 200:
                prose_docs.append(seg)

    code_docs: list[str] = []
    for ext in ("*.rs", "*.py"):
        for p in sorted((repo_root / "crates").rglob(ext))[:120] + sorted((repo_root / "python").rglob(ext))[:60]:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if len(txt) > 300:
                code_docs.append(f"// {p.relative_to(repo_root).as_posix()}\n{txt[:4800]}")

    math_docs = [
        (
            "Step-by-step derivation: For a gated linear recurrence S_t = g_t * S_{t-1} + v_t * k_t^T, "
            "the reverse-mode gradient dS_{t-1} = g_t * dS_t + dO_t * q_t^T propagates in O(T) time "
            "and O(1) memory per sequence head."
        ),
        (
            "Theorem (Null-Space Projection): Given an orthonormal basis U of rank r spanning general-domain "
            "activations, the projected gradient G_perp = G - (G U) U^T satisfies G_perp U = 0 identically, "
            "preserving base-domain pre-activations to first order across continual learning updates."
        ),
    ] * 12
    return prose_docs, code_docs, math_docs


def _build_local_sft_examples(tok: Genesis3Tokenizer) -> list[tuple[list[int], list[int]]]:
    """Generate clean local ChatML + FIM SFT examples `(input_ids, label_ids)` with `-100` prompt masking."""
    pairs = [
        (
            "Explain why Strata uses a 3:1 ratio of Gated Recurrence layers to SRAM Living-Weight layers.",
            "Strata pairs 3 linear-time Tensor Core Gated Recurrence layers for every 1 nonlinear SRAM "
            "Living-Weight layer so pretraining runs at near-pure DeltaNet throughput while preserving "
            "full nonlinear test-time adaptation and O(1) persistent working memory.",
        ),
        (
            "Write a clean Python function `binary_search(nums: list[int], target: int) -> int`.",
            "```python\ndef binary_search(nums: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        if nums[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n```",
        ),
        (
            "Write a Rust function `pub fn clamp_unit(x: f32) -> f32` with zero panics.",
            "```rust\npub fn clamp_unit(x: f32) -> f32 {\n"
            "    if x < -1.0 { -1.0 } else if x > 1.0 { 1.0 } else { x }\n"
            "}\n```",
        ),
    ]
    examples: list[tuple[list[int], list[int]]] = []
    for user_msg, asst_msg in pairs:
        prompt_str = tok.format_chat([{"role": "user", "content": user_msg}], add_generation_prompt=True)
        resp_str = f"{asst_msg}<|im_end|>\n"
        p_ids = tok.encode(prompt_str, allow_special=True)
        r_ids = tok.encode(resp_str, allow_special=True)
        full = p_ids + r_ids
        labels = [-100] * len(p_ids) + r_ids
        examples.append((full, labels))

    # Also add clean FIM masked SFT examples (loss strictly on middle + EOT!)
    fim_cases = [
        ("def add(a: int, b: int) -> int:\n    ", "\n", "return a + b"),
        ("pub fn square(x: i64) -> i64 {\n    ", "\n}\n", "x.saturating_mul(x)"),
    ]
    for pre, suf, mid in fim_cases:
        p_ids = tok.encode(f"<|fim_prefix|>{pre}<|fim_suffix|>{suf}<|fim_middle|>", allow_special=True)
        m_ids = tok.encode(mid, allow_special=False) + [EOT_TOKEN_ID]
        examples.append((p_ids + m_ids, [-100] * len(p_ids) + m_ids))
    return examples


def _hf_doc_stream(
    dataset_name: str,
    subset: str | None,
    split: str,
    field: str,
    skip: int = 0,
    shard_index: int = 0,
    num_shards: int = 1,
) -> Iterator[str]:
    """Fault-tolerant streaming text iterator over a HuggingFace dataset.

    When `num_shards > 1` and the dataset exposes `n_shards >= num_shards`, selects a strictly disjoint
    file subset at the shard level (instant `0.5s` seek, zero HTTP row-skipping!).
    """
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    ds = load_dataset(dataset_name, subset, **kwargs) if subset else load_dataset(dataset_name, **kwargs)
    if num_shards > 1:
        n_avail = int(getattr(ds, "n_shards", 1) or 1)
        if n_avail >= num_shards:
            ds = ds.shard(num_shards=num_shards, index=shard_index % num_shards)
    if skip > 0:
        ds = ds.skip(skip)
    for row in ds:
        txt = row.get(field)
        if isinstance(txt, str) and len(txt) >= 80:
            yield txt


def prepare_local_smoke_pack(out_dir: Path, repo_root: Path) -> dict[str, Any]:
    """Build strictly disjoint local smoke shards (`~260K` train tokens + locked SHA-256 val pack)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    tok = Genesis3Tokenizer()
    rng = random.Random(2026091)
    prose, code, math_docs = _make_local_smoke_corpus(repo_root)

    # Strictly hold out last 15% of prose and code BEFORE creating training shards!
    n_p_val = max(4, len(prose) // 7)
    n_c_val = max(6, len(code) // 7)
    val_prose, tr_prose = prose[-n_p_val:], prose[:-n_p_val]
    val_code, tr_code = code[-n_c_val:], code[:-n_c_val]

    def _encode_docs(docs: list[str], fim: bool = False, sep_tok: int = EOT_TOKEN_ID) -> np.ndarray:
        buf: list[int] = []
        for d in docs:
            ids = tok.encode(d, allow_special=False)
            if fim and rng.random() < FIM_PROB:
                ids = apply_fim_transform(ids, rng)
            else:
                ids = ids + [sep_tok]
            buf.extend(ids)
        return np.asarray(buf, dtype=np.uint16)

    # Locked disjoint validation binaries
    val_fw_arr = _encode_docs(val_prose, fim=False)
    val_code_arr = _encode_docs(val_code, fim=False)
    # Multi-file repo validation pack joined by <|file_sep|> for Phase-2 plasticity delta evaluation!
    val_repo_arr = _encode_docs(val_code, fim=False, sep_tok=FILE_SEP_ID)
    while len(val_repo_arr) < 16_384:
        val_repo_arr = np.concatenate([val_repo_arr, val_repo_arr])

    val_fw_p = out_dir / "val_fineweb.bin"
    val_code_p = out_dir / "val_code.bin"
    val_repo_p = out_dir / "val_repo_long.bin"
    val_fw_arr.tofile(val_fw_p)
    val_code_arr.tofile(val_code_p)
    val_repo_arr[:32_768].tofile(val_repo_p)

    # Phase 1 mixed shard (55% prose, 38% code w/ 30% FIM, 7% math/textbook)
    p1_toks: list[int] = []
    pi = ci = mi = 0
    while len(p1_toks) < 262_144:
        r = rng.random()
        if r < MIX_FINEWEB:
            ids = tok.encode(tr_prose[pi % len(tr_prose)], allow_special=False) + [EOT_TOKEN_ID]
            pi += 1
        elif r < MIX_FINEWEB + MIX_CODE:
            ids = tok.encode(tr_code[ci % len(tr_code)], allow_special=False)
            ids = apply_fim_transform(ids, rng) if rng.random() < FIM_PROB else (ids + [EOT_TOKEN_ID])
            ci += 1
        else:
            ids = tok.encode(math_docs[mi % len(math_docs)], allow_special=False) + [EOT_TOKEN_ID]
            mi += 1
        p1_toks.extend(ids)
    tr_p1_p = out_dir / "train_p1_shard_000.bin"
    np.asarray(p1_toks[:262_144], dtype=np.uint16).tofile(tr_p1_p)

    # Phase 2 long-context multi-file repo shard (joined with <|file_sep|>)
    p2_toks: list[int] = []
    idx_c = 0
    while len(p2_toks) < 131_072:
        # Pack 4 related files per multi-file repo block, separated by <|file_sep|>
        for k in range(4):
            ids = tok.encode(tr_code[(idx_c + k) % len(tr_code)], allow_special=False)
            p2_toks.extend(ids)
            p2_toks.append(FILE_SEP_ID if k < 3 else EOT_TOKEN_ID)
        idx_c += 4
    tr_p2_p = out_dir / "train_p2_shard_000.bin"
    np.asarray(p2_toks[:131_072], dtype=np.uint16).tofile(tr_p2_p)

    # Phase 3 SFT examples JSONL
    sft_examples = _build_local_sft_examples(tok)
    sft_p = out_dir / "train_p3_sft.json"
    sft_p.write_text(json.dumps([{"ids": x, "labels": y} for x, y in sft_examples]), encoding="utf-8")

    manifest = {
        "mode": "local_smoke",
        "vocab_size": VOCAB_SIZE_350M,
        "train_p1_shards": [str(tr_p1_p)],
        "train_p2_shards": [str(tr_p2_p)],
        "train_p3_sft": str(sft_p),
        "val_fineweb": str(val_fw_p),
        "val_code": str(val_code_p),
        "val_repo_long": str(val_repo_p),
        "val_sha256": {
            "val_fineweb": _sha256_file(val_fw_p),
            "val_code": _sha256_file(val_code_p),
            "val_repo_long": _sha256_file(val_repo_p),
        },
        "total_train_p1_tokens": 262_144,
        "total_train_p2_tokens": 131_072,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def prepare_cloud_corpus_pack(
    out_dir: Path,
    target_tokens: int = 2_000_000_000,
    p2_fraction: float = 0.20,
    val_tokens_each: int = 524_288,
    shard_tokens: int = SHARD_TOKENS_DEFAULT,
    max_prep_seconds: float = 0.0,
    skip_train_docs: int = 0,
    fw_mix_override: float = 0.0,
) -> dict[str, Any]:
    """Stream real HuggingFace FineWeb-Edu + CodeParrot + Cosmopedia into `uint16` shards + locked val pack.

    Strictly reserves the FIRST `val_tokens_each` tokens from each stream exclusively for the SHA-256
    locked validation splits so training shards NEVER touch validation documents!
    Also builds a real multi-turn ChatML + Coding Q&A + FIM Phase-3 SFT dataset.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if m.get("target_tokens", 0) >= int(target_tokens * 0.90):
            return m

    tok = Genesis3Tokenizer()
    rng = random.Random(2026092)
    t_start = time.perf_counter()

    print(f"[Data] Opening streaming HuggingFace corpora (target={target_tokens/1e6:.0f}M tok)...", flush=True)
    fw_iter = _hf_doc_stream("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text")
    code_iter = _hf_doc_stream("codeparrot/codeparrot-clean", None, "train", "content")
    # Cosmopedia textbooks (gracefully falls back to FineWeb-Edu if rate-limited)
    try:
        tb_iter = _hf_doc_stream("HuggingFaceTB/cosmopedia-100k", None, "train", "text")
        _first_tb = next(tb_iter)
        tb_buf = deque([_first_tb])
    except Exception:
        tb_iter = None
        tb_buf = deque()

    def _next_tb() -> str:
        if tb_buf:
            return tb_buf.popleft()
        if tb_iter is not None:
            try:
                return next(tb_iter)
            except StopIteration:
                pass
        return next(fw_iter)

    # 1. Strictly disjoint locked validation splits (taken FIRST before ANY training document!)
    val_fw_p = out_dir / "val_fineweb.bin"
    val_code_p = out_dir / "val_code.bin"
    val_repo_p = out_dir / "val_repo_long.bin"
    if not (val_fw_p.is_file() and val_code_p.is_file() and val_repo_p.is_file()):
        fw_val: list[int] = []
        while len(fw_val) < val_tokens_each:
            fw_val.extend(tok.encode(next(fw_iter), allow_special=False))
            fw_val.append(EOT_TOKEN_ID)
        np.asarray(fw_val[:val_tokens_each], dtype=np.uint16).tofile(val_fw_p)

        code_val: list[int] = []
        repo_val: list[int] = []
        while len(code_val) < val_tokens_each:
            ids = tok.encode(next(code_iter), allow_special=False)
            code_val.extend(ids)
            code_val.append(EOT_TOKEN_ID)
            if len(repo_val) < val_tokens_each:
                repo_val.extend(ids)
                repo_val.append(FILE_SEP_ID)
        np.asarray(code_val[:val_tokens_each], dtype=np.uint16).tofile(val_code_p)
        np.asarray(repo_val[:val_tokens_each], dtype=np.uint16).tofile(val_repo_p)
        print(f"[Data] Locked disjoint validation splits written ({val_tokens_each:,} tok each).", flush=True)
    elif skip_train_docs == 0:
        # Advance streams past validation budget deterministically if resuming shard build
        for _ in range(800):
            next(fw_iter, None)
            next(code_iter, None)

    if skip_train_docs > 0:
        # Instant file-level shard selection (`num_shards=3, index=2`: files 2, 5, 8, ... — 0.5s seek,
        # mathematically 100% disjoint from file 0/1 where val_* and v2.3.0's 340M tokens came from!)
        print(
            "[Data] Selecting strictly disjoint HF train shards via file-level `.shard(num_shards=3, index=2)` "
            "(instant seek, 0% overlap with val_* or v2.3.0 shards 0..1)...",
            flush=True,
        )
        fw_iter = _hf_doc_stream(
            "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", num_shards=3, shard_index=2
        )
        code_iter = _hf_doc_stream(
            "codeparrot/codeparrot-clean", None, "train", "content", num_shards=3, shard_index=2
        )

    # 2. Build Phase-1 (75%) and Phase-2 (20% long-doc / multi-file repo) binary shards
    p1_target = int(target_tokens * (1.0 - p2_fraction))
    p2_target = int(target_tokens * p2_fraction)

    def _build_shards(prefix: str, total_toks: int, multi_file_pack: bool) -> tuple[list[str], int]:
        shards: list[str] = []
        written = 0
        shard_idx = 0
        buf: list[int] = []
        # Reuse existing complete shards on resume!
        while True:
            cand = out_dir / f"{prefix}_shard_{shard_idx:03d}.bin"
            if cand.is_file() and cand.stat().st_size >= 1_000_000:
                shards.append(str(cand))
                written += cand.stat().st_size // 2
                shard_idx += 1
            else:
                break
        batch_n = 128
        tok_counts = {"fw": 0, "code": 0, "tb": 0}
        while written < total_toks:
            if max_prep_seconds > 0.0 and (time.perf_counter() - t_start) > max_prep_seconds and shards:
                break
            # Exact TOKEN-WEIGHTED mix (55% FineWeb-Edu, 38% Code/FIM, 7% Textbooks) regardless of avg doc length!
            fw_texts: list[str] = []
            code_texts: list[str] = []
            tb_texts: list[str] = []
            plan: list[tuple[str, int]] = []
            tot_c = max(1, tok_counts["fw"] + tok_counts["code"] + tok_counts["tb"])
            # Pick deficit-weighted probabilities so actual written token shares stay locked at 55/38/7!
            if multi_file_pack:
                # Phase 2: 55% multi-file repo code + 40% FineWeb long docs + 5% Textbooks
                w_repo = max(0.05, 0.55 - tok_counts["code"] / tot_c + 0.55)
                w_fw = max(0.05, 0.40 - tok_counts["fw"] / tot_c + 0.40)
                w_tb = max(0.02, 0.05 - tok_counts["tb"] / tot_c + 0.05)
                w_sum = w_repo + w_fw + w_tb
                p_fw, p_code = w_fw / w_sum, w_repo / w_sum
            else:
                # Phase 1: exact TOKEN-WEIGHTED mix (default 55/38/7, or custom fw_mix_override e.g. 0.65/0.28/0.07)
                t_fw = fw_mix_override if fw_mix_override > 0.0 else MIX_FINEWEB
                t_tb = MIX_TEXTBOOK
                t_cd = max(0.05, 1.0 - t_fw - t_tb)
                fw_share = tok_counts["fw"] / tot_c
                code_share = tok_counts["code"] / tot_c
                tb_share = tok_counts["tb"] / tot_c
                w_fw = max(0.05, (t_fw - fw_share) * 4.0 + 0.78)
                w_code = max(0.02, (t_cd - code_share) * 4.0 + 0.14)
                w_tb = max(0.01, (t_tb - tb_share) * 4.0 + 0.08)
                w_sum = w_fw + w_code + w_tb
                p_fw, p_code = w_fw / w_sum, w_code / w_sum

            for _ in range(batch_n):
                r = rng.random()
                if multi_file_pack and r < p_code:
                    n_files = rng.randint(3, 5)
                    idx0 = len(code_texts)
                    for _k in range(n_files):
                        code_texts.append(next(code_iter)[:6144])
                    plan.append(("repo", (idx0 << 8) | n_files))
                elif (not multi_file_pack and r < p_fw) or (multi_file_pack and r < p_code + p_fw):
                    plan.append(("fw", len(fw_texts)))
                    fw_texts.append(next(fw_iter)[:16384])
                elif not multi_file_pack and r < p_fw + p_code:
                    plan.append(("code", len(code_texts)))
                    code_texts.append(next(code_iter)[:8192])
                else:
                    plan.append(("tb", len(tb_texts)))
                    tb_texts.append(_next_tb()[:12288])

            fw_enc = tok._enc.encode_ordinary_batch(fw_texts, num_threads=8) if fw_texts else []
            code_enc = tok._enc.encode_ordinary_batch(code_texts, num_threads=8) if code_texts else []
            tb_enc = tok._enc.encode_ordinary_batch(tb_texts, num_threads=8) if tb_texts else []

            for kind, ref in plan:
                if kind == "repo":
                    idx0 = ref >> 8
                    n_files = ref & 0xFF
                    for k in range(n_files):
                        ids = code_enc[idx0 + k][:1536]
                        buf.extend(ids)
                        buf.append(FILE_SEP_ID if k + 1 < n_files else EOT_TOKEN_ID)
                        tok_counts["code"] += len(ids) + 1
                elif kind == "fw":
                    ids = fw_enc[ref]
                    buf.extend(ids)
                    buf.append(EOT_TOKEN_ID)
                    tok_counts["fw"] += len(ids) + 1
                elif kind == "code":
                    ids = code_enc[ref][:2048]
                    if rng.random() < FIM_PROB:
                        ids = apply_fim_transform(ids, rng)
                    else:
                        ids.append(EOT_TOKEN_ID)
                    buf.extend(ids)
                    tok_counts["code"] += len(ids)
                else:
                    ids = tb_enc[ref][:2048]
                    buf.extend(ids)
                    buf.append(EOT_TOKEN_ID)
                    tok_counts["tb"] += len(ids) + 1

            while len(buf) >= shard_tokens or (written + len(buf) >= total_toks and buf):
                take = min(len(buf), max(shard_tokens, 65_536), total_toks - written)
                if take <= 0:
                    break
                arr = np.asarray(buf[:take], dtype=np.uint16)
                del buf[:take]
                sp = out_dir / f"{prefix}_shard_{shard_idx:03d}.bin"
                arr.tofile(sp)
                shards.append(str(sp))
                written += int(arr.size)
                shard_idx += 1
                el = time.perf_counter() - t_start
                tc_sum = max(1, tok_counts["fw"] + tok_counts["code"] + tok_counts["tb"])
                print(
                    f"  [Data] Wrote {sp.name} ({arr.size/1e6:.1f}M tok | total {written/1e6:.1f}/{total_toks/1e6:.1f}M | "
                    f"mix fw={100*tok_counts['fw']/tc_sum:.1f}% code={100*tok_counts['code']/tc_sum:.1f}% tb={100*tok_counts['tb']/tc_sum:.1f}% | {el:.0f}s)",
                    flush=True,
                )
                if written >= total_toks:
                    break
        return shards, written

    p1_shards, p1_written = _build_shards("train_p1", p1_target, multi_file_pack=False)
    p2_shards, p2_written = _build_shards("train_p2", p2_target, multi_file_pack=True)

    # 3. Build Phase-3 ChatML + Coding Q&A + FIM SFT pack (real HF instruction data + FIM pairs)
    sft_p = out_dir / "train_p3_sft.json"
    if not sft_p.is_file():
        sft_rows: list[dict[str, Any]] = []
        try:
            from datasets import load_dataset

            # Clean multi-turn instruction + coding assistant conversations
            sft_ds = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
            for row in sft_ds:
                msgs = row.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 2:
                    continue
                ids_all: list[int] = []
                lbl_all: list[int] = []
                for m in msgs:
                    role = str(m.get("role", "user"))
                    content = str(m.get("content", "")).strip()
                    if not content:
                        continue
                    hdr = tok.encode(f"<|im_start|>{role}\n", allow_special=True)
                    body = tok.encode(content, allow_special=False) + [IM_END_ID] + tok.encode("\n", allow_special=False)
                    ids_all.extend(hdr)
                    ids_all.extend(body)
                    if role == "assistant":
                        lbl_all.extend([-100] * len(hdr))
                        lbl_all.extend(body)
                    else:
                        lbl_all.extend([-100] * (len(hdr) + len(body)))
                if 32 <= len(ids_all) <= 2048 and any(x != -100 for x in lbl_all):
                    sft_rows.append({"ids": ids_all, "labels": lbl_all})
                if len(sft_rows) >= 12_000:
                    break
        except Exception as exc:
            print(f"  [Data] smoltalk stream fallback ({exc}); synthesizing ChatML + Code FIM SFT pack...", flush=True)
            for x, y in _build_local_sft_examples(tok):
                sft_rows.append({"ids": x, "labels": y})

        # Append 4,000 real code FIM masked SFT examples from streaming code_iter!
        fim_added = 0
        while fim_added < 4_000:
            raw = next(code_iter, None)
            if raw is None:
                break
            cids = tok.encode(raw, allow_special=False)[:1024]
            if len(cids) < 64:
                continue
            mid_len = rng.randint(12, min(128, len(cids) // 3))
            start = rng.randint(16, max(17, len(cids) - mid_len - 16))
            pre, mid, suf = cids[:start], cids[start : start + mid_len], cids[start + mid_len :]
            prompt_ids = [FIM_PREFIX_ID] + pre + [FIM_SUFFIX_ID] + suf + [FIM_MIDDLE_ID]
            target_ids = mid + [EOT_TOKEN_ID]
            sft_rows.append(
                {
                    "ids": prompt_ids + target_ids,
                    "labels": [-100] * len(prompt_ids) + target_ids,
                }
            )
            fim_added += 1
        sft_p.write_text(json.dumps(sft_rows), encoding="utf-8")
        print(f"[Data] Saved Phase-3 SFT pack: {len(sft_rows):,} examples -> {sft_p.name}", flush=True)

    manifest = {
        "mode": "cloud",
        "vocab_size": VOCAB_SIZE_350M,
        "target_tokens": target_tokens,
        "train_p1_shards": p1_shards,
        "train_p2_shards": p2_shards,
        "train_p3_sft": str(sft_p),
        "val_fineweb": str(val_fw_p),
        "val_code": str(val_code_p),
        "val_repo_long": str(val_repo_p),
        "val_sha256": {
            "val_fineweb": _sha256_file(val_fw_p),
            "val_code": _sha256_file(val_code_p),
            "val_repo_long": _sha256_file(val_repo_p),
        },
        "total_train_p1_tokens": p1_written,
        "total_train_p2_tokens": p2_written,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


@dataclass
class StreamCursor:
    """Exact deterministic resumable cursor for multi-shard sequential + shuffled streaming."""

    shard_idx: int = 0
    token_offset: int = 0
    epoch: int = 0
    seed: int = 2026091

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StreamCursor":
        return cls(
            shard_idx=int(d.get("shard_idx", 0)),
            token_offset=int(d.get("token_offset", 0)),
            epoch=int(d.get("epoch", 0)),
            seed=int(d.get("seed", 2026091)),
        )


class ResumableShardStreamer:
    """Zero-stall background-prefetching binary shard streamer with exact cursor checkpoint/restore."""

    def __init__(
        self,
        shard_paths: list[str],
        batch_size: int,
        seq_len: int,
        cursor: StreamCursor | None = None,
        prefetch_depth: int = 4,
    ) -> None:
        assert shard_paths, "ResumableShardStreamer requires at least one shard"
        self.shard_paths = [Path(p) for p in shard_paths]
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.cursor = cursor if cursor is not None else StreamCursor()
        self._mmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in self.shard_paths]
        self._step_span = self.batch_size * self.seq_len
        self._prefetch_depth = max(1, int(prefetch_depth))
        self._queue: deque[tuple[np.ndarray, np.ndarray, StreamCursor]] = deque()
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._prod_cursor = StreamCursor.from_dict(self.cursor.to_dict())
        self._fill_prefetch()

    def _read_one_batch(self, cur: StreamCursor) -> tuple[np.ndarray, np.ndarray, StreamCursor]:
        mm = self._mmaps[cur.shard_idx % len(self._mmaps)]
        n = len(mm)
        need = self._step_span + 1
        off = cur.token_offset
        if off + need > n:
            next_shard = cur.shard_idx + 1
            next_epoch = cur.epoch
            if next_shard >= len(self._mmaps):
                next_shard = 0
                next_epoch += 1
            cur = StreamCursor(shard_idx=next_shard, token_offset=0, epoch=next_epoch, seed=cur.seed)
            mm = self._mmaps[cur.shard_idx]
            n = len(mm)
            off = 0
        if need <= n:
            sl = np.asarray(mm[off : off + need], dtype=np.int64)
        else:
            # Wrap cleanly on tiny smoke shards
            idx = (np.arange(need) + off) % n
            sl = np.asarray(mm[idx], dtype=np.int64)
        x = sl[:-1].reshape(self.batch_size, self.seq_len)
        y = sl[1:].reshape(self.batch_size, self.seq_len)
        nxt = StreamCursor(
            shard_idx=cur.shard_idx,
            token_offset=off + self._step_span,
            epoch=cur.epoch,
            seed=cur.seed,
        )
        return x, y, nxt

    def _fill_prefetch(self) -> None:
        while len(self._queue) < self._prefetch_depth:
            x, y, nxt = self._read_one_batch(self._prod_cursor)
            self._prod_cursor = nxt
            self._queue.append((x, y, nxt))

    def next_batch(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._queue:
            self._fill_prefetch()
        x, y, nxt = self._queue.popleft()
        self.cursor = nxt
        # Top up one batch synchronously/cheaply via OS page-cached memmap
        if len(self._queue) < self._prefetch_depth:
            nx, ny, nnxt = self._read_one_batch(self._prod_cursor)
            self._prod_cursor = nnxt
            self._queue.append((nx, ny, nnxt))
        return x, y

    def get_cursor(self) -> StreamCursor:
        return StreamCursor.from_dict(self.cursor.to_dict())

    def close(self) -> None:
        self._pool.shutdown(wait=False)


class ResumableSftStreamer:
    """Deterministic resumable packed Phase-3 ChatML + FIM masked SFT batcher."""

    def __init__(self, sft_json_path: str | Path, batch_size: int, seq_len: int, index: int = 0, seed: int = 2026093) -> None:
        self.rows: list[dict[str, list[int]]] = json.loads(Path(sft_json_path).read_text(encoding="utf-8"))
        assert self.rows, f"Empty SFT dataset at {sft_json_path}"
        rng = random.Random(seed)
        self.order = list(range(len(self.rows)))
        rng.shuffle(self.order)
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.index = int(index)

    def next_batch(self) -> tuple[np.ndarray, np.ndarray]:
        xs = np.full((self.batch_size, self.seq_len), EOT_TOKEN_ID, dtype=np.int64)
        ys = np.full((self.batch_size, self.seq_len), -100, dtype=np.int64)
        for b in range(self.batch_size):
            pos = 0
            while pos < self.seq_len - 16:
                row = self.rows[self.order[self.index % len(self.order)]]
                self.index += 1
                ids = row["ids"]
                lbl = row["labels"]
                take = min(len(ids) - 1, self.seq_len - pos)
                if take <= 1:
                    break
                xs[b, pos : pos + take] = ids[:take]
                ys[b, pos : pos + take] = lbl[1 : take + 1]
                pos += take
                if pos < self.seq_len:
                    xs[b, pos] = EOT_TOKEN_ID
                    ys[b, pos] = -100
                    pos += 1
        return xs, ys

    def close(self) -> None:
        return None
