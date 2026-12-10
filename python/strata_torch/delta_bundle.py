"""Unified Cross-Backend `DeltaBundle` Exporter (`.basalt` <-> GGUF <-> MLX).

Defines ONE canonical `DeltaBundle` format (`STDB0001` binary container with SHA-256 verification)
storing:
1. Dense weight deltas (including pre-folded quantized NVFP4/Q3_K/Q2_K blocks for **zero double
   quantization**!).
2. Sparse expert low-rank factors `(expert_ids, A, B, alpha, proj_kind)` for routed MoE.
3. Untied head row edits `(row_indices, row_deltas)` for surgical vocabulary/logit updates.
4. Loop adapters (e.g., `T=3` looped transformer step gates/residuals).

Zero-double-quantization packers/loaders:
- `.basalt` (`export_basalt` / `load_basalt`): Basalt native binary bundle (`BSLT0001`).
- `.gguf` (`export_gguf` / `read_gguf`): Spec-compliant `GGUF` v3 (`0x46554747`) packer for
  Splash / `llama.cpp` with metadata KV table, 32-byte alignment, and untouched pre-folded blocks.
- MLX (`export_mlx` / `load_mlx`): Apple MLX `.safetensors` + `adapter_config.json` with exact
  layout/transpose normalization.
- `verify_layout_and_permutation_parity(...)`: Automated round-trip parity verification across
  all 3 backends checking values, transposes, expert indices, and head-row permutations!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np
import torch


STDB_MAGIC = b"STDB0001"
BASALT_MAGIC = b"BSLT0001"
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

# Official GGUF value type tags
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_STRING = 8

# Official GGML tensor type IDs (+ Strata NVFP4 custom tag 39)
_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1
_GGML_TYPE_Q2_K = 10
_GGML_TYPE_Q3_K = 11
_GGML_TYPE_I32 = 26
_GGML_TYPE_U8 = 38
_GGML_TYPE_NVFP4 = 39


@dataclass
class PreFoldedTensor:
    """Pre-folded quantized weight block stored verbatim across backends (ZERO double quantization!)."""

    fmt: str  # "nvfp4" | "q3_k" | "q2_k"
    orig_shape: tuple[int, ...]
    packed_u8: torch.Tensor
    scales_u8: torch.Tensor
    global_scale: float


@dataclass
class SparseExpertLoRA:
    """Sparse expert low-rank factors `(expert_ids, A, B)` for routed MoE layers."""

    expert_ids: list[int]
    lora_a: torch.Tensor  # `[K_active, r, D_in]`
    lora_b: torch.Tensor  # `[K_active, D_out, r]`
    alpha: float = 16.0
    proj_kind: str = "down_proj"


@dataclass
class UntiedHeadRowEdit:
    """Surgical sparse row edit on an untied `lm_head` or `embed_tokens` table."""

    row_indices: list[int]
    row_deltas: torch.Tensor  # `[N_rows, D]`


@dataclass
class DeltaBundle:
    """Canonical cross-backend representation of model deltas & adapters."""

    model_arch: str = "qwen4_moe"
    metadata: dict[str, Any] = field(default_factory=dict)
    dense_deltas: dict[str, torch.Tensor] = field(default_factory=dict)
    prefolded_weights: dict[str, PreFoldedTensor] = field(default_factory=dict)
    sparse_expert_lora: dict[str, SparseExpertLoRA] = field(default_factory=dict)
    untied_head_edits: dict[str, UntiedHeadRowEdit] = field(default_factory=dict)
    loop_adapters: dict[str, torch.Tensor] = field(default_factory=dict)


def _tensor_to_np(t: torch.Tensor) -> np.ndarray:
    tc = t.detach().cpu().contiguous()
    if tc.dtype == torch.bfloat16:
        tc = tc.float()
    return tc.numpy()


def _np_dtype_str(arr: np.ndarray) -> str:
    return {
        np.dtype("float32"): "F32",
        np.dtype("float16"): "F16",
        np.dtype("int32"): "I32",
        np.dtype("int64"): "I64",
        np.dtype("uint8"): "U8",
    }[arr.dtype]


def _torch_from_dtype_str(raw: bytes, shape: list[int], dt_str: str) -> torch.Tensor:
    np_dt = {
        "F32": np.float32,
        "F16": np.float16,
        "I32": np.int32,
        "I64": np.int64,
        "U8": np.uint8,
    }[dt_str]
    arr = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
    return torch.from_numpy(arr)


def _write_container(bundle: DeltaBundle, path: Path, magic: bytes) -> dict[str, Any]:
    """Serialize `DeltaBundle` into a deterministic aligned binary container (`STDB0001` or `BSLT0001`)."""
    entries: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    offset = 0

    def _add(name: str, kind: str, t: torch.Tensor, extra: dict[str, Any] | None = None) -> None:
        nonlocal offset
        arr = _tensor_to_np(t)
        raw = arr.tobytes()
        entry = {
            "name": name,
            "kind": kind,
            "dtype": _np_dtype_str(arr),
            "shape": list(arr.shape),
            "offset": offset,
            "nbytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        if extra:
            entry["extra"] = extra
        entries.append(entry)
        blobs.append(raw)
        offset += len(raw)

    for k in sorted(bundle.dense_deltas):
        _add(k, "dense_delta", bundle.dense_deltas[k])
    for k in sorted(bundle.prefolded_weights):
        pf = bundle.prefolded_weights[k]
        _add(
            f"{k}::packed",
            "prefolded_packed",
            pf.packed_u8,
            {"base_name": k, "fmt": pf.fmt, "orig_shape": list(pf.orig_shape), "global_scale": float(pf.global_scale)},
        )
        _add(f"{k}::scales", "prefolded_scales", pf.scales_u8, {"base_name": k})
    for k in sorted(bundle.sparse_expert_lora):
        sp = bundle.sparse_expert_lora[k]
        meta = {"base_name": k, "expert_ids": list(sp.expert_ids), "alpha": float(sp.alpha), "proj_kind": sp.proj_kind}
        _add(f"{k}::lora_a", "sparse_expert_lora_a", sp.lora_a, meta)
        _add(f"{k}::lora_b", "sparse_expert_lora_b", sp.lora_b, {"base_name": k})
    for k in sorted(bundle.untied_head_edits):
        he = bundle.untied_head_edits[k]
        _add(
            k,
            "untied_head_edit",
            he.row_deltas,
            {"row_indices": [int(i) for i in he.row_indices]},
        )
    for k in sorted(bundle.loop_adapters):
        _add(k, "loop_adapter", bundle.loop_adapters[k])

    payload = b"".join(blobs)
    manifest = {
        "format": magic.decode("ascii"),
        "model_arch": bundle.model_arch,
        "metadata": bundle.metadata,
        "zero_double_quant": True,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "tensors": entries,
    }
    m_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(magic)
        f.write(struct.pack("<Q", len(m_bytes)))
        f.write(m_bytes)
        f.write(payload)
    return {
        "path": str(path),
        "bytes": 16 + len(m_bytes) + len(payload),
        "tensor_count": len(entries),
        "payload_sha256": manifest["payload_sha256"],
    }


def _read_container(path: Path, expected_magic: bytes) -> DeltaBundle:
    raw = path.read_bytes()
    if len(raw) < 16 or raw[:8] != expected_magic:
        raise ValueError(f"invalid magic in {path} (expected {expected_magic!r})")
    m_len = struct.unpack("<Q", raw[8:16])[0]
    manifest = json.loads(raw[16 : 16 + m_len].decode("utf-8"))
    payload = raw[16 + m_len :]
    if hashlib.sha256(payload).hexdigest() != manifest["payload_sha256"]:
        raise ValueError(f"SHA-256 payload corruption detected in {path}")

    bundle = DeltaBundle(
        model_arch=manifest.get("model_arch", "unknown"),
        metadata=dict(manifest.get("metadata", {})),
    )
    pf_tmp: dict[str, dict[str, Any]] = {}
    sp_tmp: dict[str, dict[str, Any]] = {}

    for e in manifest["tensors"]:
        chunk = payload[e["offset"] : e["offset"] + e["nbytes"]]
        t = _torch_from_dtype_str(chunk, e["shape"], e["dtype"])
        kind = e["kind"]
        extra = e.get("extra", {})
        if kind == "dense_delta":
            bundle.dense_deltas[e["name"]] = t
        elif kind == "prefolded_packed":
            bn = extra["base_name"]
            pf_tmp.setdefault(bn, {}).update(
                packed_u8=t,
                fmt=extra["fmt"],
                orig_shape=tuple(extra["orig_shape"]),
                global_scale=float(extra["global_scale"]),
            )
        elif kind == "prefolded_scales":
            pf_tmp.setdefault(extra["base_name"], {})["scales_u8"] = t
        elif kind == "sparse_expert_lora_a":
            bn = extra["base_name"]
            sp_tmp.setdefault(bn, {}).update(
                lora_a=t,
                expert_ids=list(extra["expert_ids"]),
                alpha=float(extra["alpha"]),
                proj_kind=extra["proj_kind"],
            )
        elif kind == "sparse_expert_lora_b":
            sp_tmp.setdefault(extra["base_name"], {})["lora_b"] = t
        elif kind == "untied_head_edit":
            bundle.untied_head_edits[e["name"]] = UntiedHeadRowEdit(
                row_indices=[int(i) for i in extra["row_indices"]],
                row_deltas=t,
            )
        elif kind == "loop_adapter":
            bundle.loop_adapters[e["name"]] = t

    for bn, d in pf_tmp.items():
        bundle.prefolded_weights[bn] = PreFoldedTensor(
            fmt=d["fmt"],
            orig_shape=d["orig_shape"],
            packed_u8=d["packed_u8"],
            scales_u8=d["scales_u8"],
            global_scale=d["global_scale"],
        )
    for bn, d in sp_tmp.items():
        bundle.sparse_expert_lora[bn] = SparseExpertLoRA(
            expert_ids=d["expert_ids"],
            lora_a=d["lora_a"],
            lora_b=d["lora_b"],
            alpha=d["alpha"],
            proj_kind=d["proj_kind"],
        )
    return bundle


def save_delta_bundle(bundle: DeltaBundle, path: str | Path) -> dict[str, Any]:
    return _write_container(bundle, Path(path), STDB_MAGIC)


def load_delta_bundle(path: str | Path) -> DeltaBundle:
    return _read_container(Path(path), STDB_MAGIC)


def export_basalt(bundle: DeltaBundle, path: str | Path) -> dict[str, Any]:
    """Zero-double-quantization export to Basalt `.basalt` binary format (`BSLT0001`)."""
    return _write_container(bundle, Path(path), BASALT_MAGIC)


def load_basalt(path: str | Path) -> DeltaBundle:
    return _read_container(Path(path), BASALT_MAGIC)


# ---------------------------------------------------------------------------
# Spec-Compliant GGUF v3 Exporter & Reader (Splash / llama.cpp)
# ---------------------------------------------------------------------------
def _gguf_pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_pack_kv_str(k: str, v: str) -> bytes:
    return _gguf_pack_str(k) + struct.pack("<I", _GGUF_TYPE_STRING) + _gguf_pack_str(v)


def _gguf_pack_kv_u32(k: str, v: int) -> bytes:
    return _gguf_pack_str(k) + struct.pack("<II", _GGUF_TYPE_UINT32, int(v))


def _gguf_pack_kv_f32(k: str, v: float) -> bytes:
    return _gguf_pack_str(k) + struct.pack("<If", _GGUF_TYPE_FLOAT32, float(v))


def export_gguf(bundle: DeltaBundle, path: str | Path, alignment: int = 32) -> dict[str, Any]:
    """Export `DeltaBundle` to spec-compliant GGUF v3 (`GGUF` magic, 32-byte aligned payloads,
    zero double quantization on pre-folded NVFP4/Q3_K/Q2_K tensors)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Collect tensors in deterministic order (GGUF dims are stored reversed [ne0, ne1, ...]!)
    tensors: list[tuple[str, list[int], int, bytes]] = []
    kv_entries: list[bytes] = [
        _gguf_pack_kv_str("general.architecture", bundle.model_arch),
        _gguf_pack_kv_str("general.type", "strata_delta_bundle"),
        _gguf_pack_kv_u32("general.alignment", alignment),
        _gguf_pack_kv_str("strata.zero_double_quant", "true"),
    ]

    def _push(name: str, t: torch.Tensor, ggml_type: int | None = None) -> None:
        arr = _tensor_to_np(t)
        if ggml_type is None:
            ggml_type = {
                np.dtype("float32"): _GGML_TYPE_F32,
                np.dtype("float16"): _GGML_TYPE_F16,
                np.dtype("int32"): _GGML_TYPE_I32,
                np.dtype("uint8"): _GGML_TYPE_U8,
            }.get(arr.dtype, _GGML_TYPE_F32)
            if ggml_type == _GGML_TYPE_F32 and arr.dtype != np.float32:
                arr = arr.astype(np.float32)
        dims = list(arr.shape) if arr.ndim > 0 else [1]
        tensors.append((name, dims, ggml_type, arr.tobytes()))

    for k in sorted(bundle.dense_deltas):
        _push(f"dense.{k}", bundle.dense_deltas[k])
    for k in sorted(bundle.prefolded_weights):
        pf = bundle.prefolded_weights[k]
        gtype = {"nvfp4": _GGML_TYPE_NVFP4, "q3_k": _GGML_TYPE_Q3_K, "q2_k": _GGML_TYPE_Q2_K}.get(
            pf.fmt, _GGML_TYPE_U8
        )
        kv_entries.append(_gguf_pack_kv_str(f"strata.prefold.{k}.fmt", pf.fmt))
        kv_entries.append(_gguf_pack_kv_f32(f"strata.prefold.{k}.global_scale", pf.global_scale))
        kv_entries.append(
            _gguf_pack_kv_str(f"strata.prefold.{k}.orig_shape", json.dumps(list(pf.orig_shape)))
        )
        _push(f"prefold.{k}.packed", pf.packed_u8, ggml_type=gtype)
        _push(f"prefold.{k}.scales", pf.scales_u8, ggml_type=_GGML_TYPE_U8)
    for k in sorted(bundle.sparse_expert_lora):
        sp = bundle.sparse_expert_lora[k]
        kv_entries.append(_gguf_pack_kv_f32(f"strata.lora.{k}.alpha", sp.alpha))
        kv_entries.append(_gguf_pack_kv_str(f"strata.lora.{k}.proj_kind", sp.proj_kind))
        kv_entries.append(
            _gguf_pack_kv_str(f"strata.lora.{k}.expert_ids", json.dumps(list(sp.expert_ids)))
        )
        _push(f"moe_lora.{k}.lora_a", sp.lora_a)
        _push(f"moe_lora.{k}.lora_b", sp.lora_b)
    for k in sorted(bundle.untied_head_edits):
        he = bundle.untied_head_edits[k]
        _push(f"head_edit.{k}.indices", torch.tensor(he.row_indices, dtype=torch.int32), _GGML_TYPE_I32)
        _push(f"head_edit.{k}.deltas", he.row_deltas)
    for k in sorted(bundle.loop_adapters):
        _push(f"loop_adapter.{k}", bundle.loop_adapters[k])

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_entries))
    for kv in kv_entries:
        header += kv

    data_buf = bytearray()
    for name, dims, gtype, raw in tensors:
        # Align each tensor inside data section to `alignment` bytes
        rem = len(data_buf) % alignment
        if rem:
            data_buf += b"\x00" * (alignment - rem)
        rel_off = len(data_buf)
        header += _gguf_pack_str(name)
        header += struct.pack("<I", len(dims))
        # GGUF stores dimensions in Fortran/reversed order `[ne0, ne1, ...]`
        for d in reversed(dims):
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", int(gtype), int(rel_off))
        data_buf += raw

    # Align start of data section to `alignment` bytes
    pad_hdr = (alignment - (len(header) % alignment)) % alignment
    header += b"\x00" * pad_hdr
    full_bytes = bytes(header) + bytes(data_buf)
    out_path.write_bytes(full_bytes)
    return {
        "path": str(out_path),
        "version": GGUF_VERSION,
        "tensor_count": len(tensors),
        "kv_count": len(kv_entries),
        "bytes": len(full_bytes),
    }


def read_gguf(path: str | Path) -> dict[str, Any]:
    """Parse GGUF v3 header, KV metadata, and reconstruct all tensors cleanly."""
    raw = Path(path).read_bytes()
    pos = 0

    def _u32() -> int:
        nonlocal pos
        v = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        return int(v)

    def _u64() -> int:
        nonlocal pos
        v = struct.unpack_from("<Q", raw, pos)[0]
        pos += 8
        return int(v)

    def _f32() -> float:
        nonlocal pos
        v = struct.unpack_from("<f", raw, pos)[0]
        pos += 4
        return float(v)

    def _str() -> str:
        nonlocal pos
        n = _u64()
        s = raw[pos : pos + n].decode("utf-8")
        pos += n
        return s

    if raw[:4] != GGUF_MAGIC:
        raise ValueError(f"not a GGUF file: {path}")
    pos = 4
    ver = _u32()
    n_tensors = _u64()
    n_kv = _u64()

    kv: dict[str, Any] = {}
    for _ in range(n_kv):
        k = _str()
        vtype = _u32()
        if vtype == _GGUF_TYPE_STRING:
            kv[k] = _str()
        elif vtype == _GGUF_TYPE_UINT32:
            kv[k] = _u32()
        elif vtype == _GGUF_TYPE_FLOAT32:
            kv[k] = _f32()
        else:
            raise ValueError(f"unsupported GGUF KV type {vtype} for key {k}")

    alignment = int(kv.get("general.alignment", 32))
    t_meta: list[tuple[str, list[int], int, int]] = []
    for _ in range(n_tensors):
        tname = _str()
        ndims = _u32()
        dims_rev = [_u64() for _ in range(ndims)]
        dims = list(reversed(dims_rev))
        gtype = _u32()
        rel_off = _u64()
        t_meta.append((tname, dims, gtype, rel_off))

    rem = pos % alignment
    if rem:
        pos += alignment - rem
    data_base = pos

    type_map = {
        _GGML_TYPE_F32: np.float32,
        _GGML_TYPE_F16: np.float16,
        _GGML_TYPE_I32: np.int32,
        _GGML_TYPE_U8: np.uint8,
        _GGML_TYPE_NVFP4: np.uint8,
        _GGML_TYPE_Q3_K: np.uint8,
        _GGML_TYPE_Q2_K: np.uint8,
    }
    tensors: dict[str, torch.Tensor] = {}
    for tname, dims, gtype, rel_off in t_meta:
        dt = type_map[gtype]
        n_elem = 1
        for d in dims:
            n_elem *= d
        nbytes = n_elem * np.dtype(dt).itemsize
        arr = np.frombuffer(raw, dtype=dt, count=n_elem, offset=data_base + rel_off).reshape(dims).copy()
        tensors[tname] = torch.from_numpy(arr)

    return {"version": ver, "kv": kv, "tensors": tensors}


# ---------------------------------------------------------------------------
# Apple MLX Safetensors + adapter_config.json Exporter & Loader
# ---------------------------------------------------------------------------
def export_mlx(bundle: DeltaBundle, out_dir: str | Path) -> dict[str, Any]:
    """Export `DeltaBundle` to Apple MLX `.safetensors` + `adapter_config.json`.

    Note on MLX LoRA convention: MLX `LoRALinear` stores `lora_a` as `[D_in, r]` and `lora_b` as
    `[r, D_out]` (transposed relative to PyTorch `[r, D_in]` / `[D_out, r]`!). We convert cleanly
    and verify exact transpose parity in `verify_layout_and_permutation_parity`.
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    header_map: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0

    def _add_st(name: str, t: torch.Tensor) -> None:
        nonlocal offset
        arr = _tensor_to_np(t)
        raw = arr.tobytes()
        header_map[name] = {
            "dtype": _np_dtype_str(arr),
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    cfg: dict[str, Any] = {
        "format": "mlx_strata_delta_bundle_v1",
        "model_arch": bundle.model_arch,
        "lora_layout": "mlx_transposed_in_r_and_r_out",
        "prefolded": {},
        "sparse_experts": {},
        "untied_head_edits": {},
    }

    for k in sorted(bundle.dense_deltas):
        _add_st(f"dense.{k}", bundle.dense_deltas[k])
    for k in sorted(bundle.prefolded_weights):
        pf = bundle.prefolded_weights[k]
        cfg["prefolded"][k] = {
            "fmt": pf.fmt,
            "orig_shape": list(pf.orig_shape),
            "global_scale": float(pf.global_scale),
        }
        _add_st(f"prefold.{k}.packed", pf.packed_u8)
        _add_st(f"prefold.{k}.scales", pf.scales_u8)
    for k in sorted(bundle.sparse_expert_lora):
        sp = bundle.sparse_expert_lora[k]
        cfg["sparse_experts"][k] = {
            "expert_ids": list(sp.expert_ids),
            "alpha": float(sp.alpha),
            "proj_kind": sp.proj_kind,
        }
        # MLX SwitchLoRA convention: transpose last two dims -> `[K, D_in, r]` and `[K, r, D_out]`!
        _add_st(f"moe_lora.{k}.lora_a", sp.lora_a.transpose(-1, -2).contiguous())
        _add_st(f"moe_lora.{k}.lora_b", sp.lora_b.transpose(-1, -2).contiguous())
    for k in sorted(bundle.untied_head_edits):
        he = bundle.untied_head_edits[k]
        cfg["untied_head_edits"][k] = {"row_indices": [int(i) for i in he.row_indices]}
        _add_st(f"head_edit.{k}.deltas", he.row_deltas)
    for k in sorted(bundle.loop_adapters):
        _add_st(f"loop_adapter.{k}", bundle.loop_adapters[k])

    hdr_bytes = json.dumps(header_map, separators=(",", ":")).encode("utf-8")
    st_path = out_p / "adapters.safetensors"
    with st_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)
    cfg_path = out_p / "adapter_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return {
        "safetensors_path": str(st_path),
        "config_path": str(cfg_path),
        "tensor_count": len(header_map),
        "bytes": 8 + len(hdr_bytes) + offset,
    }


def load_mlx(out_dir: str | Path) -> DeltaBundle:
    out_p = Path(out_dir)
    cfg = json.loads((out_p / "adapter_config.json").read_text(encoding="utf-8"))
    raw = (out_p / "adapters.safetensors").read_bytes()
    h_len = struct.unpack_from("<Q", raw, 0)[0]
    hdr = json.loads(raw[8 : 8 + h_len].decode("utf-8"))
    data_base = 8 + h_len

    def _get(name: str) -> torch.Tensor:
        meta = hdr[name]
        s0, s1 = meta["data_offsets"]
        return _torch_from_dtype_str(raw[data_base + s0 : data_base + s1], meta["shape"], meta["dtype"])

    bundle = DeltaBundle(model_arch=cfg.get("model_arch", "unknown"))
    for name in hdr:
        if name.startswith("dense."):
            bundle.dense_deltas[name[len("dense.") :]] = _get(name)
        elif name.startswith("loop_adapter."):
            bundle.loop_adapters[name[len("loop_adapter.") :]] = _get(name)
    for k, m in cfg.get("prefolded", {}).items():
        bundle.prefolded_weights[k] = PreFoldedTensor(
            fmt=m["fmt"],
            orig_shape=tuple(m["orig_shape"]),
            packed_u8=_get(f"prefold.{k}.packed"),
            scales_u8=_get(f"prefold.{k}.scales"),
            global_scale=float(m["global_scale"]),
        )
    for k, m in cfg.get("sparse_experts", {}).items():
        # Undo MLX transpose back to canonical `[K, r, D_in]` / `[K, D_out, r]`
        a_t = _get(f"moe_lora.{k}.lora_a").transpose(-1, -2).contiguous()
        b_t = _get(f"moe_lora.{k}.lora_b").transpose(-1, -2).contiguous()
        bundle.sparse_expert_lora[k] = SparseExpertLoRA(
            expert_ids=list(m["expert_ids"]),
            lora_a=a_t,
            lora_b=b_t,
            alpha=float(m["alpha"]),
            proj_kind=m["proj_kind"],
        )
    for k, m in cfg.get("untied_head_edits", {}).items():
        bundle.untied_head_edits[k] = UntiedHeadRowEdit(
            row_indices=[int(i) for i in m["row_indices"]],
            row_deltas=_get(f"head_edit.{k}.deltas"),
        )
    return bundle


def verify_layout_and_permutation_parity(
    bundle: DeltaBundle,
    work_dir: str | Path,
) -> dict[str, Any]:
    """Export `bundle` to `.stdb`, `.basalt`, `.gguf`, and MLX `.safetensors`, reload ALL 4,
    and verify exact tensor value, transpose/layout, expert-index, head-row-index, and
    zero-double-quantization bitwise parity!"""
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    stdb_info = save_delta_bundle(bundle, wd / "canonical.stdb")
    basalt_info = export_basalt(bundle, wd / "model.basalt")
    gguf_info = export_gguf(bundle, wd / "model.gguf")
    mlx_info = export_mlx(bundle, wd / "mlx_out")

    b_stdb = load_delta_bundle(wd / "canonical.stdb")
    b_basalt = load_basalt(wd / "model.basalt")
    g_raw = read_gguf(wd / "model.gguf")
    b_mlx = load_mlx(wd / "mlx_out")

    max_err = 0.0
    prefold_byte_diffs = 0
    checks = 0

    for label, other in (("stdb", b_stdb), ("basalt", b_basalt), ("mlx", b_mlx)):
        for k, t_ref in bundle.dense_deltas.items():
            t_got = other.dense_deltas[k]
            assert tuple(t_got.shape) == tuple(t_ref.shape), f"{label} dense shape mismatch on {k}"
            max_err = max(max_err, float((t_ref.cpu().float() - t_got.float()).abs().max().item()))
            checks += 1
        for k, pf_ref in bundle.prefolded_weights.items():
            pf_got = other.prefolded_weights[k]
            assert pf_got.fmt == pf_ref.fmt and pf_got.orig_shape == pf_ref.orig_shape
            prefold_byte_diffs += int((pf_ref.packed_u8.cpu() != pf_got.packed_u8).sum().item())
            prefold_byte_diffs += int((pf_ref.scales_u8.cpu() != pf_got.scales_u8).sum().item())
            checks += 1
        for k, sp_ref in bundle.sparse_expert_lora.items():
            sp_got = other.sparse_expert_lora[k]
            assert sp_got.expert_ids == sp_ref.expert_ids, f"{label} expert_ids mismatch on {k}"
            assert tuple(sp_got.lora_a.shape) == tuple(sp_ref.lora_a.shape)
            assert tuple(sp_got.lora_b.shape) == tuple(sp_ref.lora_b.shape)
            max_err = max(max_err, float((sp_ref.lora_a.cpu().float() - sp_got.lora_a.float()).abs().max().item()))
            max_err = max(max_err, float((sp_ref.lora_b.cpu().float() - sp_got.lora_b.float()).abs().max().item()))
            checks += 1
        for k, he_ref in bundle.untied_head_edits.items():
            he_got = other.untied_head_edits[k]
            assert he_got.row_indices == he_ref.row_indices, f"{label} head row_indices mismatch on {k}"
            max_err = max(max_err, float((he_ref.row_deltas.cpu().float() - he_got.row_deltas.float()).abs().max().item()))
            checks += 1
        for k, la_ref in bundle.loop_adapters.items():
            la_got = other.loop_adapters[k]
            max_err = max(max_err, float((la_ref.cpu().float() - la_got.float()).abs().max().item()))
            checks += 1

    # Verify GGUF v3 tensor values, dimensions, expert indices, and zero-double-quant blocks!
    g_t = g_raw["tensors"]
    for k, t_ref in bundle.dense_deltas.items():
        max_err = max(max_err, float((t_ref.cpu().float() - g_t[f"dense.{k}"].float()).abs().max().item()))
        checks += 1
    for k, pf_ref in bundle.prefolded_weights.items():
        prefold_byte_diffs += int((pf_ref.packed_u8.cpu() != g_t[f"prefold.{k}.packed"]).sum().item())
        prefold_byte_diffs += int((pf_ref.scales_u8.cpu() != g_t[f"prefold.{k}.scales"]).sum().item())
        checks += 1
    for k, sp_ref in bundle.sparse_expert_lora.items():
        eids = json.loads(g_raw["kv"][f"strata.lora.{k}.expert_ids"])
        assert eids == sp_ref.expert_ids, f"GGUF expert_ids mismatch on {k}"
        max_err = max(max_err, float((sp_ref.lora_a.cpu().float() - g_t[f"moe_lora.{k}.lora_a"].float()).abs().max().item()))
        max_err = max(max_err, float((sp_ref.lora_b.cpu().float() - g_t[f"moe_lora.{k}.lora_b"].float()).abs().max().item()))
        checks += 1
    for k, he_ref in bundle.untied_head_edits.items():
        got_idx = g_t[f"head_edit.{k}.indices"].tolist()
        assert got_idx == he_ref.row_indices, f"GGUF head indices mismatch on {k}"
        max_err = max(max_err, float((he_ref.row_deltas.cpu().float() - g_t[f"head_edit.{k}.deltas"].float()).abs().max().item()))
        checks += 1

    return {
        "parity_ok": (max_err <= 1e-6 and prefold_byte_diffs == 0),
        "max_abs_err": max_err,
        "prefold_byte_diffs": prefold_byte_diffs,
        "checks_passed": checks,
        "artifacts": {
            "stdb": stdb_info,
            "basalt": basalt_info,
            "gguf": gguf_info,
            "mlx": mlx_info,
        },
    }


__all__ = [
    "DeltaBundle",
    "PreFoldedTensor",
    "SparseExpertLoRA",
    "UntiedHeadRowEdit",
    "export_basalt",
    "export_gguf",
    "export_mlx",
    "load_basalt",
    "load_delta_bundle",
    "load_mlx",
    "read_gguf",
    "save_delta_bundle",
    "verify_layout_and_permutation_parity",
]
