"""GENESIS-1 / GENESIS-2 -> `.stpk` (`STPK0001`) + `.engram` (`STENGM01`) Production Exporter.

Exports a trained `GenesisScaleModel` (or `Genesis1LanguageModel`) cleanly into:
1. A HuggingFace-compatible directory (`config.json`, `tokenizer.json`, `model.safetensors`),
2. An exact 64-byte-aligned `.stpk` (`STPK0001`) bundle via `strata pack`,
3. Optional companion 0-VRAM `.engram` (`STENGM01`) binary shard for `GENESIS-2` Layer-2 N-gram memory,
4. Exact `.stgp` (`STGP0001`) plastic-state reader/writer matching `crates/strata-serve/src/architectures/genesis.rs`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch


PLASTIC_STATE_MAGIC = b"STGP0001"
ENGRAM_SHARD_MAGIC = b"STENGM01"


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def build_gpt2_hf_tokenizer_json(out_path: Path, vocab_size: int = 50_257) -> Path:
    """Synthesize an exact HuggingFace `tokenizer.json` from `tiktoken.get_encoding('gpt2')`.

    When `vocab_size > 50_257` (`GENESIS-3-350M` uses `50_304`), also registers atomic ChatML &
    Fill-in-the-Middle special tokens (`50257..50262`) cleanly in `added_tokens` and `vocab`.
    """
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    b2u = _gpt2_bytes_to_unicode()
    ranks: dict[bytes, int] = enc._mergeable_ranks

    def bytes_to_piece(raw: bytes) -> str:
        return "".join(b2u[b] for b in raw)

    vocab: dict[str, int] = {}
    id_to_bytes: list[bytes] = [b""] * len(ranks)
    for raw, tid in ranks.items():
        id_to_bytes[tid] = raw
        vocab[bytes_to_piece(raw)] = tid

    # Reconstruct exact GPT-2 BPE merges for rank 256..50255:
    # A valid BPE merge (a, b) -> a+b must have both parts already in vocab at strictly lower rank;
    # among all valid splits of `raw`, pick the one formed last (minimum max(rank[a], rank[b])).
    merges: list[str] = []
    for tid in range(256, len(id_to_bytes)):
        raw = id_to_bytes[tid]
        best_pair: tuple[bytes, bytes] | None = None
        best_key = (1 << 30, 1 << 30)
        for split in range(1, len(raw)):
            left = raw[:split]
            right = raw[split:]
            rl = ranks.get(left)
            rr = ranks.get(right)
            if rl is not None and rr is not None and rl < tid and rr < tid:
                key = (max(rl, rr), min(rl, rr))
                if key < best_key:
                    best_key = key
                    best_pair = (left, right)
        if best_pair is not None:
            merges.append(f"{bytes_to_piece(best_pair[0])} {bytes_to_piece(best_pair[1])}")

    eot_id = enc.eot_token
    added_tokens: list[dict[str, Any]] = [
        {
            "id": int(eot_id),
            "content": "<|endoftext|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
    ]
    if vocab_size > 50_257:
        for tid, tok_str in (
            (50_257, "<|im_start|>"),
            (50_258, "<|im_end|>"),
            (50_259, "<|fim_prefix|>"),
            (50_260, "<|fim_suffix|>"),
            (50_261, "<|fim_middle|>"),
            (50_262, "<|file_sep|>"),
        ):
            if tid < vocab_size:
                vocab[tok_str] = tid
                added_tokens.append(
                    {
                        "id": tid,
                        "content": tok_str,
                        "single_word": False,
                        "lstrip": False,
                        "rstrip": False,
                        "normalized": False,
                        "special": True,
                    }
                )
    doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": False,
            "use_regex": True,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc), encoding="utf-8")
    return out_path


def write_safetensors(tensors: dict[str, torch.Tensor], out_path: Path, metadata: dict[str, str] | None = None) -> None:
    """Pure-Python `.safetensors` writer supporting F32, F16, and BF16 with zero extra dependencies."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().cpu().contiguous()
        if t.dtype == torch.float32:
            dtype_str = "F32"
            raw = t.numpy().astype("<f4", copy=False).tobytes()
        elif t.dtype == torch.float16:
            dtype_str = "F16"
            raw = t.numpy().astype("<f2", copy=False).tobytes()
        elif t.dtype == torch.bfloat16:
            dtype_str = "BF16"
            raw = t.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
        else:
            dtype_str = "F32"
            raw = t.float().numpy().astype("<f4", copy=False).tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_str,
            "shape": list(t.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def write_engram_shard(host_table_f32: torch.Tensor, out_path: Path | str, num_heads: int = 16) -> int:
    """Write exact `STENGM01` 64B-header + FP16 `[num_rows, d_engram]` shard (matches `ngram_prefetch.rs`).

    Header bytes `[28..32]` record `num_heads` (`4` for `GENESIS-3`, `16` for legacy `GENESIS-2`,
    backward-compatible with readers that treat `0` as `16`).
    """
    out_path = Path(out_path)
    t = host_table_f32.detach().cpu().to(torch.float16).contiguous()
    if t.ndim != 2:
        raise ValueError(f"Expected 2D host_table, got {tuple(t.shape)}")
    num_rows, d_engram = int(t.shape[0]), int(t.shape[1])
    header = bytearray(64)
    header[0:8] = ENGRAM_SHARD_MAGIC
    struct.pack_into("<I", header, 8, 1)  # version = 1
    struct.pack_into("<I", header, 12, d_engram)
    struct.pack_into("<Q", header, 16, num_rows)
    struct.pack_into("<I", header, 24, 1)  # dtype = 1 (FP16)
    struct.pack_into("<I", header, 28, int(num_heads))  # num_heads (0/16 legacy, 4 GENESIS-3)
    raw = t.numpy().astype("<f2", copy=False).tobytes()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(raw)
    return 64 + len(raw)


def _extract_effective_linear_weight(mod: Any) -> torch.Tensor:
    """Reconstruct the exact FP32 effective weight `[out, in]` of Procedural / Bitcos / LUT-VQ / nn.Linear modules."""
    if hasattr(mod, "effective_weight"):
        return mod.effective_weight().detach().float().cpu()
    if hasattr(mod, "synthesize_weight"):
        return mod.synthesize_weight().detach().float().cpu()
    if hasattr(mod, "a") and hasattr(mod, "b") and hasattr(mod, "u") and hasattr(mod, "v") and hasattr(mod, "theta"):
        dev = mod.a.device
        eye = torch.eye(int(mod.in_features), device=dev, dtype=torch.float32)
        w_t = mod(eye).detach().float()
        if getattr(mod, "bias", None) is not None:
            w_t = w_t - mod.bias.detach().float().unsqueeze(0)
        return w_t.t().contiguous().cpu()
    if hasattr(mod, "_quant_live_fwht") and hasattr(mod, "latent_w"):
        return mod._quant_live_fwht(mod.latent_w.detach(), update_ema=False).float().cpu()
    if hasattr(mod, "weight"):
        return mod.weight.detach().float().cpu()
    raise TypeError(f"Unsupported linear module type: {type(mod)}")


@torch.no_grad()
def export_genesis_model_to_stpk(
    model: Any,
    out_stpk_path: Path | str,
    strata_bin: Path | str | None = None,
    preset: str = "lossless",
    use_f16_weights: bool = True,
) -> dict[str, Any]:
    """Export a trained `GenesisScaleModel` (GENESIS-1 or GENESIS-2) into a `.stpk` (+ optional `.engram`) bundle."""
    out_stpk = Path(out_stpk_path).resolve()
    out_stpk.parent.mkdir(parents=True, exist_ok=True)
    w_dtype = torch.float16 if use_f16_weights else torch.float32

    # Collect model geometry
    emb = model.emb
    vocab_size = int(emb.vocab_size)
    d_emb = int(emb.d_emb)
    d_model = int(emb.d_model)
    n_layers = len(model.layers)
    d_ffn = int(model.layers[0].gate_proj.out_features)
    has_engram = getattr(model, "engram", None) is not None
    engram_dim = int(model.engram.d_engram) if has_engram else 0
    engram_rows = int(model.engram.num_rows) if has_engram else 0

    tensors: dict[str, torch.Tensor] = {}

    # Factorized W4-quantized tied embedding (quantize rows cleanly so runtime matches eval bit-for-bit!)
    tok_q = emb._quant_w4_rows(emb.tok_weight.detach().float()).cpu().to(w_dtype)
    tensors["model.embed_tokens.tok_weight"] = tok_q
    tensors["model.embed_tokens.up_weight"] = emb.up_weight.detach().float().cpu().to(w_dtype)
    tensors["model.norm.weight"] = model.norm_f.weight.detach().float().cpu()

    for l_idx, blk in enumerate(model.layers):
        p = f"model.layers.{l_idx}"
        tensors[f"{p}.input_layernorm.weight"] = blk.norm1.weight.detach().float().cpu()
        tensors[f"{p}.post_attention_layernorm.weight"] = blk.norm2.weight.detach().float().cpu()
        if hasattr(blk, "rec"):
            # Hybrid Tier-2 Spine: StrataGatedRecurrence (`head_dim=64`)
            tensors[f"{p}.rec.q_proj.weight"] = blk.rec.q_proj.weight.detach().float().cpu().to(w_dtype)
            tensors[f"{p}.rec.k_proj.weight"] = blk.rec.k_proj.weight.detach().float().cpu().to(w_dtype)
            tensors[f"{p}.rec.v_proj.weight"] = blk.rec.v_proj.weight.detach().float().cpu().to(w_dtype)
            tensors[f"{p}.rec.o_proj.weight"] = blk.rec.o_proj.weight.detach().float().cpu().to(w_dtype)
            tensors[f"{p}.rec.g_proj.weight"] = blk.rec.g_proj.weight.detach().float().cpu()
            tensors[f"{p}.rec.g_proj.bias"] = blk.rec.g_proj.bias.detach().float().cpu()
        else:
            # Hybrid Tier-3 Working Memory: M86 SRAM Living Weights (`head_dim=32`)
            tensors[f"{p}.local_conv.weight"] = blk.local_conv.weight.detach().float().cpu().squeeze(1)  # [D, 4]
            tensors[f"{p}.local_conv.bias"] = blk.local_conv.bias.detach().float().cpu()
            k_w = _extract_effective_linear_weight(blk.k_proj).to(w_dtype)
            tensors[f"{p}.self_attn.k_proj.weight"] = k_w
            tensors[f"{p}.self_attn.v_proj.weight"] = _extract_effective_linear_weight(blk.v_proj).to(w_dtype)
            tensors[f"{p}.self_attn.o_proj.weight"] = _extract_effective_linear_weight(blk.o_proj).to(w_dtype)
            tensors[f"{p}.plastic.eta_proj.weight"] = blk.eta_proj.weight.detach().float().cpu()
            tensors[f"{p}.plastic.eta_proj.bias"] = blk.eta_proj.bias.detach().float().cpu()
            tensors[f"{p}.plastic.lam_proj.weight"] = blk.lam_proj.weight.detach().float().cpu()
            tensors[f"{p}.plastic.lam_proj.bias"] = blk.lam_proj.bias.detach().float().cpu()
            tensors[f"{p}.plastic.w1_init"] = blk.w1_init.detach().float().cpu()
            tensors[f"{p}.plastic.w2_init"] = blk.w2_init.detach().float().cpu()
            tensors[f"{p}.plastic.ttt_norm.weight"] = blk.ttt_norm.weight.detach().float().cpu()
            tensors[f"{p}.plastic.ttt_norm.bias"] = blk.ttt_norm.bias.detach().float().cpu()
        # FFN weights (reconstructed exact quantized Bitcos / LUT-VQ manifold)
        tensors[f"{p}.mlp.gate_proj.weight"] = _extract_effective_linear_weight(blk.gate_proj).to(w_dtype)
        tensors[f"{p}.mlp.up_proj.weight"] = _extract_effective_linear_weight(blk.up_proj).to(w_dtype)
        tensors[f"{p}.mlp.down_proj.weight"] = _extract_effective_linear_weight(blk.down_proj).to(w_dtype)

    engram_path: Path | None = None
    engram_bytes = 0
    engram_heads = int(getattr(model.engram, "num_heads", 16)) if has_engram else 0
    if has_engram:
        # Store tiny GPU projection & gate under `model.mem_l2.*` (never colliding with `is_engram_name`!)
        tensors["model.mem_l2.proj.weight"] = model.engram.proj.weight.detach().float().cpu().to(w_dtype)
        tensors["model.mem_l2.gate.weight"] = model.engram.gate.weight.detach().float().cpu().to(w_dtype)
        tensors["model.mem_l2.gate.bias"] = model.engram.gate.bias.detach().float().cpu()
        # Write the 0-VRAM Host-RAM Engram table directly as companion `<stem>.engram` (`STENGM01`)
        engram_path = out_stpk.with_suffix(".engram")
        engram_bytes = write_engram_shard(model.engram.host_table, engram_path, num_heads=engram_heads)

    is_dual = bool(getattr(model, "dual_timescale", False))
    eta_max_fast = 0.0
    eta_max_slow = 0.0
    for blk in model.layers:
        if getattr(blk, "is_living_block", False) and hasattr(blk, "_eta_max"):
            em = blk._eta_max.detach().float().reshape(-1)
            eta_max_fast = float(em[0].item())
            eta_max_slow = float(em[-1].item())
            break
    eos_ids = [50_256, 50_258] if vocab_size > 50_258 else [50_256]
    cfg: dict[str, Any] = {
        "model_type": "genesis3" if is_dual else ("genesis2" if has_engram else "genesis1"),
        "vocab_size": vocab_size,
        "hidden_size": d_model,
        "num_hidden_layers": n_layers,
        "num_attention_heads": max(1, d_model // 32),
        "num_key_value_heads": max(1, d_model // 32),
        "head_dim": 32,
        "intermediate_size": d_ffn,
        "engram_layer": int(getattr(model, "engram_layer", min(2, max(1, n_layers - 1)))) if has_engram else 0,
        "engram_dim": engram_dim,
        "engram_heads": engram_heads,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "bos_token_id": 50256,
        "eos_token_id": eos_ids,
    }
    if eta_max_fast > 0.0:
        cfg["eta_max_fast"] = eta_max_fast
    if eta_max_slow > 0.0:
        cfg["eta_max_slow"] = eta_max_slow

    with tempfile.TemporaryDirectory(prefix="strata_genesis_export_") as tmp:
        stage = Path(tmp)
        (stage / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        build_gpt2_hf_tokenizer_json(stage / "tokenizer.json", vocab_size=vocab_size)
        write_safetensors(
            tensors,
            stage / "model.safetensors",
            metadata={
                "format": "strata-genesis",
                "d_emb": str(d_emb),
                "b_ttt": str(getattr(model.layers[0], "b_ttt", 16)),
                "engram_rows": str(engram_rows),
            },
        )

        # Find `strata` CLI binary
        if strata_bin is None:
            repo_root = Path(__file__).resolve().parents[2]
            candidates = [
                repo_root / "target" / "release" / "strata.exe",
                repo_root / "target" / "release" / "strata",
                repo_root / "dist" / "strata.exe",
                repo_root / "dist" / "strata",
                shutil.which("strata"),
            ]
            resolved = next((Path(c) for c in candidates if c is not None and Path(c).is_file()), None)
        else:
            resolved = Path(strata_bin)

        if resolved is None or not resolved.is_file():
            raise FileNotFoundError("Could not locate `strata` CLI binary for `strata pack`")

        cmd = [str(resolved), "pack", "--model", str(stage), "--out", str(out_stpk), "--preset", preset]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"`strata pack` failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    return {
        "stpk_path": str(out_stpk),
        "stpk_bytes": out_stpk.stat().st_size,
        "engram_path": str(engram_path) if engram_path is not None else None,
        "engram_bytes": engram_bytes,
        "model_type": cfg["model_type"],
        "vocab_size": vocab_size,
        "d_emb": d_emb,
        "d_model": d_model,
        "n_layers": n_layers,
        "d_ffn": d_ffn,
        "engram_rows": engram_rows,
        "engram_dim": engram_dim,
    }


def read_stgp_plastic_state(path: Path | str) -> dict[str, Any]:
    """Read an exact `STGP0001` or `STGP0002` living-session plastic-state binary written by `strata-serve`."""
    blob = Path(path).read_bytes()
    if len(blob) < 28 or blob[:8] not in (PLASTIC_STATE_MAGIC, b"STGP0002"):
        raise ValueError(f"Invalid STGP0001/STGP0002 header in {path}")
    is_v2_blob = blob[:8] == b"STGP0002"
    pos = 8
    n_layers, seq_len, hidden_len, logits_len = struct.unpack_from("<IQII", blob, pos)
    pos += 20
    ssm_layers: list[np.ndarray] = []
    conv_layers: list[np.ndarray] = []
    for _ in range(n_layers):
        ssm_len, conv_len = struct.unpack_from("<II", blob, pos)
        pos += 8
        ssm = np.frombuffer(blob, dtype="<f4", count=ssm_len, offset=pos).copy()
        pos += ssm_len * 4
        conv = np.frombuffer(blob, dtype="<f4", count=conv_len, offset=pos).copy()
        pos += conv_len * 4
        ssm_layers.append(ssm)
        conv_layers.append(conv)
    hidden = np.frombuffer(blob, dtype="<f4", count=hidden_len, offset=pos).copy()
    pos += hidden_len * 4
    logits = np.frombuffer(blob, dtype="<f4", count=logits_len, offset=pos).copy()
    pos += logits_len * 4
    episodic_entries = 0
    if is_v2_blob:
        pos += 16  # episodic_ctx [u32; 4]
        (episodic_entries,) = struct.unpack_from("<I", blob, pos)
        pos += 4 + episodic_entries * 14
    if pos != len(blob):
        raise ValueError(f"Trailing bytes in STGP blob: parsed {pos} / {len(blob)}")
    return {
        "n_layers": n_layers,
        "seq_len": seq_len,
        "ssm_layers": ssm_layers,  # Each `[n_heads * 4 * 32 * 32]` -> reshape `[H, 4, 32, 32]`
        "conv_layers": conv_layers,
        "hidden": hidden,
        "logits": logits,
        "episodic_entries": episodic_entries,
        "sha256": hashlib.sha256(blob).hexdigest(),
        "bytes": len(blob),
    }


def write_stgp_plastic_state(
    path: Path | str,
    ssm_layers: list[np.ndarray],
    conv_layers: list[np.ndarray],
    seq_len: int,
    hidden: np.ndarray,
    logits: np.ndarray,
) -> str:
    """Write an exact IEEE-754 `STGP0001` living-session plastic-state binary (matches Rust `genesis.rs`)."""
    out = bytearray()
    out.extend(PLASTIC_STATE_MAGIC)
    out.extend(struct.pack("<IQII", len(ssm_layers), int(seq_len), int(hidden.size), int(logits.size)))
    for ssm, conv in zip(ssm_layers, conv_layers):
        s_arr = np.ascontiguousarray(ssm, dtype="<f4").ravel()
        c_arr = np.ascontiguousarray(conv, dtype="<f4").ravel()
        out.extend(struct.pack("<II", int(s_arr.size), int(c_arr.size)))
        out.extend(s_arr.tobytes())
        out.extend(c_arr.tobytes())
    out.extend(np.ascontiguousarray(hidden, dtype="<f4").ravel().tobytes())
    out.extend(np.ascontiguousarray(logits, dtype="<f4").ravel().tobytes())
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(bytes(out))
    return hashlib.sha256(out).hexdigest()
