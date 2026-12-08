"""Real multi-document byte-level BPE corpus & shard builder for Project GENESIS (M78-M87).

Constructs a deterministic real-text dataset directly from genuine repository prose, technical
documentation (`SPEC.md`, `ROADMAP.md`, `bench/*.md`, `examples/data/shakespeare_corpus.txt`),
and Rust/Python source documents with a strict **document-level 80% train / 20% unseen validation
split** (ZERO document overlap or token leakage between train and held-out validation).

Trains a fast, deterministic byte-level BPE merge vocabulary (`V = 1024` by default) and caches
the encoded `int32` shards in `.strata-cache/genesis_bpe_v{V}.pt` so every tournament and
crucible uses identical, reproducible real-BPE token distributions with zero external downloads.
"""

from __future__ import annotations

import pathlib
from collections import Counter

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".strata-cache"


def _collect_real_documents() -> list[tuple[str, bytes]]:
    """Collect genuine multi-domain prose & technical documents deterministically."""
    docs: list[tuple[str, bytes]] = []
    candidates: list[pathlib.Path] = [
        ROOT / "examples" / "data" / "shakespeare_corpus.txt",
        ROOT / "SPEC.md",
        ROOT / "ROADMAP.md",
        ROOT / "README.md",
        ROOT / "bench" / "ARENA_REPORT.md",
    ]
    # Add diverse Rust compiler/runtime source modules as technical code domain
    for sub in (
        "crates/strata-syntax/src",
        "crates/strata-types/src",
        "crates/strata-ir/src",
        "crates/strata-autodiff/src",
        "crates/strata-opt/src",
        "crates/strata-invent/src",
    ):
        d = ROOT / sub
        if d.is_dir():
            for p in sorted(d.rglob("*.rs")):
                candidates.append(p)

    seen: set[pathlib.Path] = set()
    for p in candidates:
        rp = p.resolve()
        if rp in seen or not p.is_file():
            continue
        seen.add(rp)
        raw = p.read_bytes()
        if len(raw) >= 512:
            docs.append((str(p.relative_to(ROOT)), raw))
    return docs


def _train_fast_bpe(train_bytes: bytes, vocab_size: int = 1024) -> list[tuple[int, int, int]]:
    """Train deterministic byte-level BPE merges (`256 -> vocab_size`) on training bytes only!"""
    assert vocab_size >= 256
    # Subsample up to 220 KiB of train bytes for fast (<1.5s) deterministic BPE table learning
    sample = list(train_bytes[:220_000])
    merges: list[tuple[int, int, int]] = []
    n_merges = vocab_size - 256
    for m_idx in range(n_merges):
        pair_counts: Counter[tuple[int, int]] = Counter()
        for i in range(len(sample) - 1):
            pair_counts[(sample[i], sample[i + 1])] += 1
        if not pair_counts:
            break
        (a, b), best_cnt = pair_counts.most_common(1)[0]
        if best_cnt < 4:
            break
        new_id = 256 + m_idx
        merges.append((a, b, new_id))
        merged: list[int] = []
        i = 0
        n = len(sample)
        while i < n:
            if i + 1 < n and sample[i] == a and sample[i + 1] == b:
                merged.append(new_id)
                i += 2
            else:
                merged.append(sample[i])
                i += 1
        sample = merged
    return merges


def _encode_bpe(raw: bytes, merges: list[tuple[int, int, int]]) -> list[int]:
    ids = list(raw)
    for a, b, new_id in merges:
        out: list[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids


def load_real_bpe_shards(
    vocab_size: int = 1024,
    max_train_bytes: int = 480_000,
    max_val_bytes: int = 120_000,
) -> dict[str, object]:
    """Load or build cached real BPE train & held-out val shards (`strict 80%/20% doc split`)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"genesis_bpe_v{vocab_size}.pt"
    if cache_path.is_file():
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        if int(data.get("vocab_size", 0)) == vocab_size:
            return data

    docs = _collect_real_documents()
    # Deterministic document-level 80% train / 20% unseen val split (every 5th doc is held out!)
    train_parts: list[bytes] = []
    val_parts: list[bytes] = []
    train_names: list[str] = []
    val_names: list[str] = []
    for idx, (name, raw) in enumerate(docs):
        if idx % 5 == 4:
            val_parts.append(raw)
            val_names.append(name)
        else:
            train_parts.append(raw)
            train_names.append(name)

    train_bytes = b"\n\n".join(train_parts)[:max_train_bytes]
    val_bytes = b"\n\n".join(val_parts)[:max_val_bytes]

    # Train BPE merges STRICTLY on train_bytes (zero val leakage!)
    merges = _train_fast_bpe(train_bytes, vocab_size=vocab_size)
    train_ids = torch.tensor(_encode_bpe(train_bytes, merges), dtype=torch.long)
    val_ids = torch.tensor(_encode_bpe(val_bytes, merges), dtype=torch.long)
    actual_vocab = 256 + len(merges)

    payload: dict[str, object] = {
        "vocab_size": vocab_size,
        "actual_vocab": actual_vocab,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "train_bytes": len(train_bytes),
        "val_bytes": len(val_bytes),
        "train_docs": len(train_names),
        "val_docs": len(val_names),
        "compression_ratio": round(len(train_bytes) / max(1, len(train_ids)), 3),
        "merges": merges,
    }
    torch.save(payload, cache_path)
    return payload


def sample_fixed_batches(
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    seed: int,
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Pre-sample deterministic `(x, y)` sequences on GPU for zero-noise fair races."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    max_start = int(tokens.numel()) - seq_len - 1
    assert max_start > 16, f"corpus too small ({tokens.numel()}) for seq_len={seq_len}"
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(n_batches):
        starts = torch.randint(0, max_start, (batch_size,), generator=g)
        xs = torch.stack([tokens[s : s + seq_len] for s in starts], dim=0).to(device)
        ys = torch.stack([tokens[s + 1 : s + 1 + seq_len] for s in starts], dim=0).to(device)
        batches.append((xs, ys))
    return batches
