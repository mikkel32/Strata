"""Low-level zero-copy ctypes FFI binding to Strata's compiled Rust shared library (`strata_py`)."""

from __future__ import annotations

import ctypes
import os
import pathlib
import sys
from typing import Optional

_C_U64 = ctypes.c_uint64
_C_U32 = ctypes.c_uint32
_C_I32 = ctypes.c_int32
_C_F32 = ctypes.c_float
_C_SIZE = ctypes.c_size_t
_C_CHAR_P = ctypes.c_char_p


class StrataRuntimeError(RuntimeError):
    """Raised when a native `strata-py` C-ABI call returns a non-zero status code."""


def _candidate_lib_paths() -> list[pathlib.Path]:
    names = {
        "win32": ["strata_py.dll"],
        "darwin": ["libstrata_py.dylib"],
    }.get(sys.platform, ["libstrata_py.so"])

    cands: list[pathlib.Path] = []
    env_override = os.environ.get("STRATA_PY_LIB")
    if env_override:
        cands.append(pathlib.Path(env_override))

    # Check bundled wheel directory first, then local Cargo release/debug builds.
    pkg_dir = pathlib.Path(__file__).resolve().parent
    for name in names:
        cands.append(pkg_dir / name)

    repo_root = pkg_dir.parent.parent
    for profile in ("release", "debug"):
        for name in names:
            cands.append(repo_root / "target" / profile / name)
    return cands


def find_library_path() -> pathlib.Path:
    env_override = os.environ.get("STRATA_PY_LIB")
    if env_override:
        p = pathlib.Path(env_override)
        if p.is_file():
            return p
    names = {
        "win32": ["strata_py.dll"],
        "darwin": ["libstrata_py.dylib"],
    }.get(sys.platform, ["libstrata_py.so"])
    pkg_dir = pathlib.Path(__file__).resolve().parent
    for name in names:
        bundled = pkg_dir / name
        if bundled.is_file():
            return bundled
    repo_root = pkg_dir.parent.parent
    local_hits = [
        repo_root / "target" / profile / name
        for profile in ("release", "debug")
        for name in names
        if (repo_root / "target" / profile / name).is_file()
    ]
    if local_hits:
        return max(local_hits, key=lambda p: p.stat().st_mtime)
    searched = "\n  ".join(str(p) for p in _candidate_lib_paths())
    raise StrataRuntimeError(
        "Could not find compiled `strata-py` shared library. Build it with "
        f"`cargo build --release -p strata-py` (or set STRATA_PY_LIB). Searched:\n  {searched}"
    )


class StrataLib:
    """Typed ctypes handle over `strata_py.dll` / `libstrata_py.so`."""

    def __init__(self, path: Optional[pathlib.Path] = None) -> None:
        self.path = path or find_library_path()
        self.cdll = ctypes.CDLL(str(self.path))
        self._bind_signatures()

    def _bind_signatures(self) -> None:
        c = self.cdll
        c.strata_py_init.argtypes = [_C_I32]
        c.strata_py_init.restype = _C_I32

        c.strata_py_last_error.argtypes = [ctypes.c_void_p, _C_SIZE]
        c.strata_py_last_error.restype = _C_I32

        c.strata_py_device_info.argtypes = [ctypes.c_void_p, _C_SIZE]
        c.strata_py_device_info.restype = _C_I32

        c.strata_py_alloc.argtypes = [_C_SIZE, ctypes.POINTER(_C_U64)]
        c.strata_py_alloc.restype = _C_I32

        c.strata_py_free.argtypes = [_C_U64]
        c.strata_py_free.restype = _C_I32

        c.strata_py_htod_bytes.argtypes = [_C_U64, ctypes.c_void_p, _C_SIZE]
        c.strata_py_htod_bytes.restype = _C_I32

        c.strata_py_dtoh_bytes.argtypes = [ctypes.c_void_p, _C_U64, _C_SIZE]
        c.strata_py_dtoh_bytes.restype = _C_I32

        c.strata_py_sync.argtypes = []
        c.strata_py_sync.restype = _C_I32

        c.strata_py_f32_to_half.argtypes = [_C_U64, _C_U64, _C_U32, _C_U64]
        c.strata_py_f32_to_half.restype = _C_I32

        c.strata_py_pack_t158_twobit.argtypes = [_C_U64, _C_U64, _C_U64, _C_U32, _C_U64]
        c.strata_py_pack_t158_twobit.restype = _C_I32

        c.strata_py_t158_linear_fwd.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_t158_linear_fwd.restype = _C_I32

        c.strata_py_t158_linear_bwd.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_t158_linear_bwd.restype = _C_I32

        c.strata_py_jagged_t158_moe_fwd.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_jagged_t158_moe_fwd.restype = _C_I32

        c.strata_py_flash_attn_fwd.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_F32,
            _C_U64,
        ]
        c.strata_py_flash_attn_fwd.restype = _C_I32

        c.strata_py_flash_attn_bwd.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_F32,
            _C_U64,
        ]
        c.strata_py_flash_attn_bwd.restype = _C_I32

        c.strata_py_flash_attn_tc_fwd.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_F32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_flash_attn_tc_fwd.restype = _C_I32

        c.strata_py_flash_attn_tc_bwd.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_F32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_flash_attn_tc_bwd.restype = _C_I32

        c.strata_py_pack_bitcos_blocked.argtypes = [
            ctypes.c_void_p,
            _C_U32,
            _C_U32,
            _C_U32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            _C_SIZE,
            ctypes.POINTER(_C_SIZE),
        ]
        c.strata_py_pack_bitcos_blocked.restype = _C_I32

        c.strata_py_jagged_bitcos_moe_fwd.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_jagged_bitcos_moe_fwd.restype = _C_I32

        c.strata_py_jagged_bitcos_moe_bwd.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_jagged_bitcos_moe_bwd.restype = _C_I32

        c.strata_py_gated_recurrence_fwd.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_gated_recurrence_fwd.restype = _C_I32

        c.strata_py_gated_recurrence_bwd.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_gated_recurrence_bwd.restype = _C_I32

        c.strata_py_gemm_tc_splitk.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_gemm_tc_splitk.restype = _C_I32

        c.strata_py_fused_swiglu_tc.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_fused_swiglu_tc.restype = _C_I32

        c.strata_py_gemm_tc_128x128.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_gemm_tc_128x128.restype = _C_I32

        c.strata_py_grouped_mm_grad_w_tc.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_grouped_mm_grad_w_tc.restype = _C_I32

        c.strata_py_adamw_step.argtypes = [
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U64,
            _C_U32,
            _C_F32,
            _C_F32,
            _C_U32,
            _C_U64,
        ]
        c.strata_py_adamw_step.restype = _C_I32

        c.strata_py_compile_str.argtypes = [_C_CHAR_P, _C_SIZE, ctypes.POINTER(_C_U64)]
        c.strata_py_compile_str.restype = _C_I32

        c.strata_py_run_compiled_f32.argtypes = [
            _C_U64,
            _C_CHAR_P,
            _C_SIZE,
            ctypes.POINTER(_C_U64),
            ctypes.POINTER(_C_SIZE),
            ctypes.POINTER(_C_SIZE),
            _C_U64,
            _C_SIZE,
            _C_U64,
        ]
        c.strata_py_run_compiled_f32.restype = _C_I32

        c.strata_py_free_module.argtypes = [_C_U64]
        c.strata_py_free_module.restype = _C_I32

        c.strata_py_hw_probe_json.argtypes = [_C_U32, ctypes.c_void_p, _C_SIZE]
        c.strata_py_hw_probe_json.restype = _C_I32

        c.strata_py_superopt_tc_gemm_json.argtypes = [
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            _C_U32,
            ctypes.c_void_p,
            _C_SIZE,
        ]
        c.strata_py_superopt_tc_gemm_json.restype = _C_I32

        c.strata_py_plan_vram_dinov3_json.argtypes = [
            _C_U32,
            _C_F32,
            ctypes.c_void_p,
            _C_SIZE,
        ]
        c.strata_py_plan_vram_dinov3_json.restype = _C_I32

        # Milestone 33: Zero-HBM Multi-Crop Patchify, Varlen TC FlashAttn-2 + 2D Axial RoPE, ViT Epilogues
        c.strata_py_vision_multicrop_patchify_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_vision_multicrop_patchify_fwd.restype = _C_I32

        c.strata_py_vision_multicrop_patchify_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_vision_multicrop_patchify_bwd.restype = _C_I32

        c.strata_py_varlen_vit_attn_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_varlen_vit_attn_fwd.restype = _C_I32

        c.strata_py_varlen_vit_attn_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_varlen_vit_attn_bwd.restype = _C_I32

        c.strata_py_vit_layernorm_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_vit_layernorm_fwd.restype = _C_I32

        c.strata_py_vit_layernorm_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_vit_layernorm_bwd.restype = _C_I32

        c.strata_py_vit_layerscale_droppath_res_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_vit_layerscale_droppath_res_fwd.restype = _C_I32

        c.strata_py_vit_layerscale_droppath_res_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_vit_layerscale_droppath_res_bwd.restype = _C_I32

        c.strata_py_vit_gelu_bias_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_vit_gelu_bias_fwd.restype = _C_I32

        c.strata_py_vit_gelu_bias_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_vit_gelu_bias_bwd.restype = _C_I32

        # Milestone 34: Fused DINOv3 SSL Loss Engine (65k Proto/Sinkhorn, Tiled TC Gram, KoLeo)
        c.strata_py_l2_norm_rows.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_l2_norm_rows.restype = _C_I32

        c.strata_py_l2_norm_bwd_rows.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_l2_norm_bwd_rows.restype = _C_I32

        c.strata_py_sinkhorn_col_and_row_accum.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_sinkhorn_col_and_row_accum.restype = _C_I32

        c.strata_py_sinkhorn_row_norm.argtypes = [_C_U64, _C_U64, _C_U32, _C_F32, _C_U64]
        c.strata_py_sinkhorn_row_norm.restype = _C_I32

        c.strata_py_dinov3_proto_fwd_chunk.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_F32, _C_F32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_dinov3_proto_fwd_chunk.restype = _C_I32

        c.strata_py_dinov3_proto_finalize_loss.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U64,
        ]
        c.strata_py_dinov3_proto_finalize_loss.restype = _C_I32

        c.strata_py_dinov3_proto_bwd_chunk.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_F32, _C_F32, _C_F32, _C_U64, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_dinov3_proto_bwd_chunk.restype = _C_I32

        c.strata_py_gram_anchoring_tc_fwd_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_gram_anchoring_tc_fwd_bwd.restype = _C_I32

        c.strata_py_koleo_fwd_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_koleo_fwd_bwd.restype = _C_I32

        # Milestone 35: Single-Pass Multi-Tensor AdamW + Global L2 GradClip + EMA Teacher
        c.strata_py_multi_grad_norm_sq.argtypes = [_C_U64, _C_U64, _C_U64, _C_U32, _C_U64]
        c.strata_py_multi_grad_norm_sq.restype = _C_I32

        c.strata_py_compute_clip_scale.argtypes = [_C_U64, _C_U64, _C_U64, _C_F32, _C_U64]
        c.strata_py_compute_clip_scale.restype = _C_I32

        c.strata_py_multi_adamw_ema_step.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_multi_adamw_ema_step.restype = _C_I32

        c.strata_py_multi_adamw_ema_step_q16.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_multi_adamw_ema_step_q16.restype = _C_I32

        # Milestone 37: Fused TC 65k DINOv3 Proto Fwd/Bwd & Half->F32 L2 Bwd
        c.strata_py_dinov3_proto_lse_tc.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_dinov3_proto_lse_tc.restype = _C_I32

        c.strata_py_dinov3_proto_fwd_tc.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_F32, _C_F32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_dinov3_proto_fwd_tc.restype = _C_I32

        c.strata_py_dinov3_proto_finalize_stripes.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_dinov3_proto_finalize_stripes.restype = _C_I32

        c.strata_py_dinov3_proto_bwd_dz_dot_tc_1to1.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_dinov3_proto_bwd_dz_dot_tc_1to1.restype = _C_I32

        c.strata_py_dinov3_proto_bwd_dz_tc.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_F32, _C_F32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_dinov3_proto_bwd_dz_tc.restype = _C_I32

        c.strata_py_l2_norm_bwd_half_to_f32.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_F32, _C_U64, _C_U64,
        ]
        c.strata_py_l2_norm_bwd_half_to_f32.restype = _C_I32

        c.strata_py_l2_norm_bwd_rows_scaled.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_F32, _C_U32, _C_U64, _C_U64,
        ]
        c.strata_py_l2_norm_bwd_rows_scaled.restype = _C_I32

        c.strata_py_sinkhorn_row_accum_only.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_sinkhorn_row_accum_only.restype = _C_I32

        c.strata_py_dinov3_zt_sinkhorn0_tc.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_dinov3_zt_sinkhorn0_tc.restype = _C_I32

        c.strata_py_koleo_fused_fwd_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_koleo_fused_fwd_bwd.restype = _C_I32

        c.strata_py_dinov3_proto_lse_add_tc.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_dinov3_proto_lse_add_tc.restype = _C_I32

        c.strata_py_dinov3_finalize_add_lse.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_dinov3_finalize_add_lse.restype = _C_I32

        c.strata_py_sinkhorn_slices.argtypes = [
            ctypes.POINTER(_C_U64),
            ctypes.POINTER(_C_U32),
            ctypes.POINTER(_C_U32),
            _C_U32,
            _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32,
            _C_F32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_sinkhorn_slices.restype = _C_I32

        # Milestone 38: FA4 Universal D=64..128 + Packed-QKV & Super-Fused ViT Blocks
        c.strata_py_varlen_vit_attn_v2_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_varlen_vit_attn_v2_fwd.restype = _C_I32

        c.strata_py_varlen_vit_attn_v2_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_varlen_vit_attn_v2_bwd.restype = _C_I32

        c.strata_py_vit_ls_dp_res_ln_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_U32, _C_U32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_vit_ls_dp_res_ln_fwd.restype = _C_I32

        c.strata_py_vit_ls_dp_res_ln_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_vit_ls_dp_res_ln_bwd.restype = _C_I32

        c.strata_py_vit_fc1_gelu_tc_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_vit_fc1_gelu_tc_fwd.restype = _C_I32

        c.strata_py_vit_gelu_bwd_recompute.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_vit_gelu_bwd_recompute.restype = _C_I32

        c.strata_py_vit_swiglu_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_vit_swiglu_fwd.restype = _C_I32

        c.strata_py_vit_swiglu_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_vit_swiglu_bwd.restype = _C_I32

        # Milestone 39 — True Native `.str` Tensor-Core Megakernel Compiler & Autograd Bridge
        c.strata_py_compile_str_tc.argtypes = [
            _C_CHAR_P, _C_SIZE, _C_U32, ctypes.POINTER(_C_U64),
        ]
        c.strata_py_compile_str_tc.restype = _C_I32

        c.strata_py_compile_autograd_str.argtypes = [
            _C_CHAR_P, _C_SIZE, _C_CHAR_P, ctypes.POINTER(_C_SIZE), _C_SIZE,
            _C_U64, _C_U32, ctypes.POINTER(_C_U64),
        ]
        c.strata_py_compile_autograd_str.restype = _C_I32

        c.strata_py_run_compiled_autograd.argtypes = [
            _C_U64, _C_SIZE, ctypes.POINTER(_C_U64), ctypes.POINTER(_C_SIZE),
            ctypes.POINTER(_C_SIZE), _C_SIZE, ctypes.POINTER(_C_U64),
            ctypes.POINTER(_C_SIZE), _C_U32, _C_U64,
        ]
        c.strata_py_run_compiled_autograd.restype = _C_I32

        c.strata_py_compiled_autograd_stats_json.argtypes = [
            _C_U64, ctypes.c_void_p, _C_SIZE,
        ]
        c.strata_py_compiled_autograd_stats_json.restype = _C_I32

        c.strata_py_free_autograd_module.argtypes = [_C_U64]
        c.strata_py_free_autograd_module.restype = _C_I32

        # Milestone 40 — Static-Lifetime VramArena, Double-Buffered Async PCIe Prefetcher & Activation Offloader
        c.strata_py_vram_arena_create.argtypes = [
            ctypes.POINTER(_C_SIZE),
            ctypes.POINTER(_C_U64),
            ctypes.POINTER(_C_SIZE),
            ctypes.POINTER(_C_SIZE),
            _C_SIZE,
            ctypes.POINTER(_C_U64),
        ]
        c.strata_py_vram_arena_create.restype = _C_I32

        c.strata_py_vram_arena_ptr.argtypes = [_C_U64, _C_SIZE, ctypes.POINTER(_C_U64)]
        c.strata_py_vram_arena_ptr.restype = _C_I32

        c.strata_py_vram_arena_begin_step.argtypes = [_C_U64]
        c.strata_py_vram_arena_begin_step.restype = _C_I32

        c.strata_py_vram_arena_end_step_json.argtypes = [_C_U64, ctypes.c_void_p, _C_SIZE]
        c.strata_py_vram_arena_end_step_json.restype = _C_I32

        c.strata_py_vram_arena_free.argtypes = [_C_U64]
        c.strata_py_vram_arena_free.restype = _C_I32

        c.strata_py_prefetcher_create.argtypes = [_C_SIZE, ctypes.POINTER(_C_U64)]
        c.strata_py_prefetcher_create.restype = _C_I32

        c.strata_py_prefetcher_enqueue.argtypes = [_C_U64, _C_U64, _C_SIZE, ctypes.POINTER(_C_SIZE)]
        c.strata_py_prefetcher_enqueue.restype = _C_I32

        c.strata_py_prefetcher_acquire.argtypes = [
            _C_U64, _C_U64, ctypes.POINTER(_C_SIZE), ctypes.POINTER(_C_U64), ctypes.POINTER(_C_SIZE),
        ]
        c.strata_py_prefetcher_acquire.restype = _C_I32

        c.strata_py_prefetcher_release.argtypes = [_C_U64, _C_SIZE, _C_U64]
        c.strata_py_prefetcher_release.restype = _C_I32

        c.strata_py_prefetcher_free.argtypes = [_C_U64]
        c.strata_py_prefetcher_free.restype = _C_I32

        c.strata_py_offloader_create.argtypes = [_C_SIZE, _C_SIZE, ctypes.POINTER(_C_U64)]
        c.strata_py_offloader_create.restype = _C_I32

        c.strata_py_offloader_offload.argtypes = [_C_U64, _C_SIZE, _C_U64, _C_SIZE, _C_U64]
        c.strata_py_offloader_offload.restype = _C_I32

        c.strata_py_offloader_wait_offload.argtypes = [_C_U64, _C_SIZE, _C_U64]
        c.strata_py_offloader_wait_offload.restype = _C_I32

        c.strata_py_offloader_prefetch.argtypes = [_C_U64, _C_SIZE, ctypes.POINTER(_C_SIZE)]
        c.strata_py_offloader_prefetch.restype = _C_I32

        c.strata_py_offloader_acquire.argtypes = [
            _C_U64, _C_SIZE, _C_U64, ctypes.POINTER(_C_U64), ctypes.POINTER(_C_SIZE),
        ]
        c.strata_py_offloader_acquire.restype = _C_I32

        c.strata_py_offloader_release.argtypes = [_C_U64, _C_SIZE, _C_U64]
        c.strata_py_offloader_release.restype = _C_I32

        c.strata_py_offloader_telemetry_json.argtypes = [_C_U64, ctypes.c_void_p, _C_SIZE]
        c.strata_py_offloader_telemetry_json.restype = _C_I32

        c.strata_py_offloader_free.argtypes = [_C_U64]
        c.strata_py_offloader_free.restype = _C_I32

        # Milestone 41 — ConvNeXt-V2 Vision Kernels, Delayed-Scaling FP8 & 104M Hybrid LM Turbo
        c.strata_py_convnext_dwconv7_ln_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_convnext_dwconv7_ln_fwd.restype = _C_I32

        c.strata_py_convnext_dwconv7_ln_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_convnext_dwconv7_ln_bwd.restype = _C_I32

        c.strata_py_convnext_gelu_grn_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_convnext_gelu_grn_fwd.restype = _C_I32

        c.strata_py_convnext_gelu_grn_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_convnext_gelu_grn_bwd.restype = _C_I32

        c.strata_py_fp8_quantize_amax.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_fp8_quantize_amax.restype = _C_I32

        c.strata_py_fp8_dequant.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_fp8_dequant.restype = _C_I32

        c.strata_py_fp8_delayed_scale_update.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_fp8_delayed_scale_update.restype = _C_I32

        c.strata_py_finalize_ternary_gammas.argtypes = [_C_U64, _C_U32, _C_U64]
        c.strata_py_finalize_ternary_gammas.restype = _C_I32

        c.strata_py_jagged_t158_moe_bwd_dx.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_jagged_t158_moe_bwd_dx.restype = _C_I32

        c.strata_py_chunked_ce_lse_update.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_chunked_ce_lse_update.restype = _C_I32

        c.strata_py_chunked_ce_finalize_mean.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U64,
        ]
        c.strata_py_chunked_ce_finalize_mean.restype = _C_I32

        c.strata_py_chunked_ce_grad_half_2d.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_chunked_ce_grad_half_2d.restype = _C_I32

        c.strata_py_rmsnorm_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_rmsnorm_fwd.restype = _C_I32

        c.strata_py_rmsnorm_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_rmsnorm_bwd.restype = _C_I32

        # Milestone 45 — L2 Cache Persistence & Fine-Grained Block-Scaled FP8 (1x128 / 128x128)
        c.strata_py_l2_persist_caps_json.argtypes = [ctypes.c_void_p, _C_SIZE]
        c.strata_py_l2_persist_caps_json.restype = _C_I32

        c.strata_py_l2_set_persist_limit.argtypes = [_C_U64, ctypes.POINTER(_C_U64)]
        c.strata_py_l2_set_persist_limit.restype = _C_I32

        c.strata_py_l2_pin_window.argtypes = [
            _C_U64, _C_U64, _C_F32, _C_U32, _C_U64, ctypes.POINTER(_C_U32),
        ]
        c.strata_py_l2_pin_window.restype = _C_I32

        c.strata_py_l2_clear_window.argtypes = [_C_U64]
        c.strata_py_l2_clear_window.restype = _C_I32

        c.strata_py_l2_reset_cache.argtypes = []
        c.strata_py_l2_reset_cache.restype = _C_I32

        c.strata_py_fp8_quant_1x128.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_fp8_quant_1x128.restype = _C_I32

        c.strata_py_fp8_quant_128x128_e4m3.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_fp8_quant_128x128_e4m3.restype = _C_I32

        c.strata_py_fp8_blockscaled_gemm.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_fp8_blockscaled_gemm.restype = _C_I32

        # Milestone 47 — In-Register FWHT, Lossless strata-zip rANS & Strata-BasisMoE (<1.1 bpw)
        c.strata_py_fwht_f32.argtypes = [_C_U64, _C_U64, _C_U32, _C_U32, _C_U64]
        c.strata_py_fwht_f32.restype = _C_I32

        c.strata_py_fwht_fp8_quant_b128.argtypes = [_C_U64, _C_U64, _C_U64, _C_U32, _C_U64]
        c.strata_py_fwht_fp8_quant_b128.restype = _C_I32

        c.strata_py_zip_rans_encode_u16.argtypes = [
            ctypes.c_void_p, _C_SIZE, _C_SIZE, _C_U32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, _C_SIZE, ctypes.POINTER(_C_SIZE), ctypes.c_void_p,
        ]
        c.strata_py_zip_rans_encode_u16.restype = _C_I32

        c.strata_py_zip_rans_decode_u16.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_zip_rans_decode_u16.restype = _C_I32

        c.strata_py_zip_rans_gemv_u16.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_zip_rans_gemv_u16.restype = _C_I32

        c.strata_py_basis_moe_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_basis_moe_fwd.restype = _C_I32

        c.strata_py_basis_moe_bwd_sparse.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_basis_moe_bwd_sparse.restype = _C_I32

        c.strata_py_basis_moe_pack_sparse.argtypes = [
            ctypes.c_void_p, _C_SIZE, _C_SIZE, ctypes.c_void_p, ctypes.POINTER(_C_F32),
        ]
        c.strata_py_basis_moe_pack_sparse.restype = _C_I32

        # Milestone 48: Fused Block-Scaled 8-Bit AdamW & Muon with Philox-4x32-7 Stochastic Rounding
        c.strata_py_adamw_8bit_sr_step.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32,
            _C_F32, _C_F32, _C_F32, _C_F32, _C_F32,
            _C_U64,
        ]
        c.strata_py_adamw_8bit_sr_step.restype = _C_I32

        c.strata_py_muon_8bit_sr_step.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_F32,
            _C_U64,
        ]
        c.strata_py_muon_8bit_sr_step.restype = _C_I32

        # Milestone 49: Qwen4-35B-A3B Core Decode & Parallel-Verify (M=1..16) Kernels
        c.strata_py_qwen4_gated_resid_rmsnorm.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_qwen4_gated_resid_rmsnorm.restype = _C_I32

        c.strata_py_qwen4_moe_prologue_top8.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_qwen4_moe_prologue_top8.restype = _C_I32

        c.strata_py_qwen4_engram_fuse.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_qwen4_engram_fuse.restype = _C_I32

        c.strata_py_qwen4_deltanet_step.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_qwen4_deltanet_step.restype = _C_I32

        c.strata_py_qwen4_deltanet_copy_slot.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_qwen4_deltanet_copy_slot.restype = _C_I32

        c.strata_py_qwen4_deltanet_commit_slot.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U64,
        ]
        c.strata_py_qwen4_deltanet_commit_slot.restype = _C_I32

        c.strata_py_qwen4_rope64_nvfp4_kv_append.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_qwen4_rope64_nvfp4_kv_append.restype = _C_I32

        c.strata_py_qwen4_qsa_fp8_indexer.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_qwen4_qsa_fp8_indexer.restype = _C_I32

        c.strata_py_qwen4_qsa_flash_decode_nvfp4.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_qwen4_qsa_flash_decode_nvfp4.restype = _C_I32

        # Milestone 50: W4A16/W5A16 Decode-MoE, Expert-Union Coalescing & 248K Fused LM Head + Sampler
        c.strata_py_qwen4_moe_build_expert_union.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_qwen4_moe_build_expert_union.restype = _C_I32

        c.strata_py_qwen4_w4a16_decode_moe.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_qwen4_w4a16_decode_moe.restype = _C_I32

        c.strata_py_qwen4_lm_head_sample.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32,
            _C_F32, _C_F32, _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_qwen4_lm_head_sample.restype = _C_I32

        # Milestone 51: DFlash 2, Tree Selector, 0-Sync GPU Rejection Sampler & Persistent Decode Megakernel
        c.strata_py_qwen4_dflash2_fuse_taps.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_qwen4_dflash2_fuse_taps.restype = _C_I32

        c.strata_py_qwen4_dflash2_w4_linear.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_qwen4_dflash2_w4_linear.restype = _C_I32

        c.strata_py_qwen4_dflash2_gqa_attn.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_qwen4_dflash2_gqa_attn.restype = _C_I32

        c.strata_py_qwen4_dflash2_tree_select.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_qwen4_dflash2_tree_select.restype = _C_I32

        c.strata_py_qwen4_spec_reject_sample.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_qwen4_spec_reject_sample.restype = _C_I32

        c.strata_py_qwen4_persistent_decode_megakernel.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_qwen4_persistent_decode_megakernel.restype = _C_I32

        c.strata_py_qwen4_w4a16_decode_moe_tc.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_qwen4_w4a16_decode_moe_tc.restype = _C_I32

        # Milestone 55: Anti-Aliasing Hardware Memory Auditor & Zero-Overhead GPU FSM Grammar Masking
        c.strata_py_apply_grammar_bitmask.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_apply_grammar_bitmask.restype = _C_I32

        c.strata_py_lm_head_w4_grammar_sample.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32,
            _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_lm_head_w4_grammar_sample.restype = _C_I32

        c.strata_py_verify_distinct_layers.argtypes = [
            ctypes.POINTER(_C_U32),
            ctypes.POINTER(_C_U32),
            ctypes.POINTER(_C_U64),
            ctypes.POINTER(_C_U64),
            _C_SIZE,
            ctypes.POINTER(_C_U64),
        ]
        c.strata_py_verify_distinct_layers.restype = _C_I32

        # Milestone 57: Matrix-Absorbed FlashMLA Split-KV Decode (FP16 & FP8 Paged Latent KV)
        c.strata_py_flash_mla_decode.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_flash_mla_decode.restype = _C_I32

        # Milestone 58: Segmented Batched Multi-LoRA BGMV & 8-Token Tile-Grouped S-LoRA MBGMM
        c.strata_py_multi_lora_bgmv.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_multi_lora_bgmv.restype = _C_I32

        c.strata_py_multi_lora_grouped_bgmv.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_multi_lora_grouped_bgmv.restype = _C_I32

        # Milestone 59: Sub-20us Direct P2P AllReduce, Fused AllReduce+RMSNorm & Async EP All-to-All
        c.strata_py_p2p_allreduce_oneshot.argtypes = [
            _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_p2p_allreduce_oneshot.restype = _C_I32

        c.strata_py_p2p_allreduce_twoshot_rs.argtypes = [
            _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_p2p_allreduce_twoshot_rs.restype = _C_I32

        c.strata_py_p2p_allreduce_twoshot_ag.argtypes = [
            _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_p2p_allreduce_twoshot_ag.restype = _C_I32

        c.strata_py_p2p_allreduce_resid_rmsnorm.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_p2p_allreduce_resid_rmsnorm.restype = _C_I32

        c.strata_py_ep_alltoall_dispatch.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_ep_alltoall_dispatch.restype = _C_I32

        # Milestone 60: Hyper-Fused Video-DiT / Flux Kernels (AdaLN-Zero Fwd/Bwd, GatedRes, 3D RoPE, Flow CFG+Euler, TC Video FlashAttn)
        c.strata_py_dit_adaln_mod_f32.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_dit_adaln_mod_f32.restype = _C_I32

        c.strata_py_dit_adaln_mod_bwd_f32.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_dit_adaln_mod_bwd_f32.restype = _C_I32

        c.strata_py_dit_gated_res_f32.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_dit_gated_res_f32.restype = _C_I32

        c.strata_py_dit_gated_res_bwd_f32.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_dit_gated_res_bwd_f32.restype = _C_I32

        c.strata_py_dit_adaln_mod_f16.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_dit_adaln_mod_f16.restype = _C_I32

        c.strata_py_dit_gated_res_adaln_f16.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_dit_gated_res_adaln_f16.restype = _C_I32

        c.strata_py_dit_rope3d.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_dit_rope3d.restype = _C_I32

        c.strata_py_dit_flow_cfg_euler.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_F32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_dit_flow_cfg_euler.restype = _C_I32

        c.strata_py_dit_video_flash_attn_f16.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_dit_video_flash_attn_f16.restype = _C_I32

        # Milestone 72: Strata-SoloZeRO Zero-GPU-Time Async Multi-Core AVX2+FMA CPU Optimizer
        c.strata_py_cpu_optim_create.argtypes = [
            _C_SIZE, _C_U32, _C_SIZE, ctypes.POINTER(_C_U64),
        ]
        c.strata_py_cpu_optim_create.restype = _C_I32

        c.strata_py_cpu_optim_register_layer.argtypes = [
            _C_U64, _C_SIZE, _C_U64, _C_U64, _C_U32, _C_U64, _C_SIZE,
        ]
        c.strata_py_cpu_optim_register_layer.restype = _C_I32

        c.strata_py_cpu_optim_submit_layer.argtypes = [
            _C_U64, _C_SIZE, _C_U64, _C_F32, _C_F32, _C_F32, _C_F32, _C_F32, _C_F32,
        ]
        c.strata_py_cpu_optim_submit_layer.restype = _C_I32

        c.strata_py_cpu_optim_wait_layer.argtypes = [_C_U64, _C_SIZE]
        c.strata_py_cpu_optim_wait_layer.restype = _C_I32

        c.strata_py_cpu_optim_wait_all_json.argtypes = [_C_U64, ctypes.c_void_p, _C_SIZE]
        c.strata_py_cpu_optim_wait_all_json.restype = _C_I32

        c.strata_py_cpu_optim_free.argtypes = [_C_U64]
        c.strata_py_cpu_optim_free.restype = _C_I32

        # Milestone 73: Strata-BitTune Zero-Spill Fused DoRA Kernels
        c.strata_py_bittune_dora_row_norm_f32.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_bittune_dora_row_norm_f32.restype = _C_I32

        c.strata_py_bittune_dora_epilogue_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_bittune_dora_epilogue_fwd.restype = _C_I32

        c.strata_py_bittune_dora_epilogue_bwd_f32.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_bittune_dora_epilogue_bwd_f32.restype = _C_I32

        # Milestone 78: Project GENESIS Invented Multi-Tensor Vectorized Optimizer
        c.strata_py_multi_invented_opt_step.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_multi_invented_opt_step.restype = _C_I32

        c.strata_py_audit_invented_opt_6arch.argtypes = [
            ctypes.POINTER(_C_U32), ctypes.POINTER(_C_F32),
            ctypes.POINTER(_C_U32), ctypes.POINTER(_C_U32),
        ]
        c.strata_py_audit_invented_opt_6arch.restype = _C_I32

        c.strata_py_generate_opt_candidates.argtypes = [
            _C_U64, _C_U32,
            ctypes.POINTER(_C_U32), ctypes.POINTER(_C_F32),
            ctypes.POINTER(_C_U64), ctypes.POINTER(_C_U32),
        ]
        c.strata_py_generate_opt_candidates.restype = _C_I32

        c.strata_py_export_opt_str.argtypes = [
            ctypes.POINTER(_C_U32), ctypes.POINTER(_C_F32), _C_U32, ctypes.c_char_p,
        ]
        c.strata_py_export_opt_str.restype = _C_I32

        # Milestone 79: Fused 1-Warp SRAM Sequence-Mixer Fwd/Bwd & Block Discovery
        c.strata_py_invented_mixer_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_F32, _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_invented_mixer_fwd.restype = _C_I32

        c.strata_py_invented_mixer_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_F32, _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_invented_mixer_bwd.restype = _C_I32

        c.strata_py_generate_mixer_candidates.argtypes = [
            _C_U64, _C_U32,
            ctypes.POINTER(_C_U32), ctypes.POINTER(_C_F32),
            ctypes.POINTER(_C_U64), ctypes.POINTER(_C_U32),
        ]
        c.strata_py_generate_mixer_candidates.restype = _C_I32

        c.strata_py_audit_invented_mixer_6arch.argtypes = [
            ctypes.POINTER(_C_U32), ctypes.POINTER(_C_U32),
        ]
        c.strata_py_audit_invented_mixer_6arch.restype = _C_I32

        c.strata_py_export_mixer_str.argtypes = [
            ctypes.POINTER(_C_U32), ctypes.POINTER(_C_F32), _C_U32, ctypes.c_char_p,
        ]
        c.strata_py_export_mixer_str.restype = _C_I32

        # Milestone 80: Sub-1-Bit LUT-Native Codebook Compute (0.50-0.75 bpw)
        c.strata_py_lut_vq_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_lut_vq_fwd.restype = _C_I32

        c.strata_py_lut_vq_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_lut_vq_bwd.restype = _C_I32

        c.strata_py_lut_vq_pack_codes.argtypes = [
            ctypes.c_void_p, _C_U32, _C_U32, _C_U32, ctypes.c_void_p, _C_U32,
        ]
        c.strata_py_lut_vq_pack_codes.restype = _C_I32

        c.strata_py_audit_lut_vq_6arch.argtypes = [
            ctypes.POINTER(_C_U32), ctypes.POINTER(_C_U32),
        ]
        c.strata_py_audit_lut_vq_6arch.restype = _C_I32

        # Milestone 81: On-the-Fly Procedural Weight Synthesis
        c.strata_py_procedural_gemm_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32,
            _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_procedural_gemm_fwd.restype = _C_I32

        c.strata_py_procedural_hash_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_procedural_hash_bwd.restype = _C_I32

        c.strata_py_audit_procedural_6arch.argtypes = [
            ctypes.POINTER(_C_U32), ctypes.POINTER(_C_U32),
        ]
        c.strata_py_audit_procedural_6arch.restype = _C_I32

        # Milestone 83: Single-Kernel SRAM-Resident Nonlinear TTT-MLP/SwiGLU + Muon Forward
        c.strata_py_ttt_living_fwd_d32.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_ttt_living_fwd_d32.restype = _C_I32

        c.strata_py_ttt_state_copy.argtypes = [_C_U64, _C_U64, _C_U32, _C_U64]
        c.strata_py_ttt_state_copy.restype = _C_I32

        c.strata_py_audit_ttt_sram_6arch.argtypes = [
            ctypes.POINTER(_C_U32), ctypes.POINTER(_C_U32),
        ]
        c.strata_py_audit_ttt_sram_6arch.restype = _C_I32

        # Milestone 84: Exact Second-Order Bilevel TTT Meta-Backward (`46.5 KiB` SRAM)
        c.strata_py_ttt_living_bwd_d32.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_ttt_living_bwd_d32.restype = _C_I32

        c.strata_py_audit_ttt_bwd_6arch.argtypes = [
            ctypes.POINTER(_C_U32), ctypes.POINTER(_C_U32),
        ]
        c.strata_py_audit_ttt_bwd_6arch.restype = _C_I32

        # Milestone 86: Generalized Meta-Invented Plasticity Fwd/Bwd & Discovery FFI
        c.strata_py_ttt_plastic_fwd_d32.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32,
            _C_F32, _C_F32, _C_F32, _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_ttt_plastic_fwd_d32.restype = _C_I32

        c.strata_py_ttt_plastic_bwd_d32.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32,
            _C_F32, _C_F32, _C_F32, _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_ttt_plastic_bwd_d32.restype = _C_I32

        c.strata_py_generate_ttt_plastic_candidates.argtypes = [
            _C_U64, _C_U32,
            ctypes.POINTER(_C_U32), ctypes.POINTER(_C_F32),
            ctypes.POINTER(_C_U64), ctypes.POINTER(_C_U32),
        ]
        c.strata_py_generate_ttt_plastic_candidates.restype = _C_I32

        c.strata_py_export_ttt_plastic_str.argtypes = [
            _C_U32, ctypes.POINTER(_C_F32), ctypes.c_char_p,
        ]
        c.strata_py_export_ttt_plastic_str.restype = _C_I32

        c.strata_py_audit_ttt_plastic_6arch.argtypes = [
            ctypes.POINTER(_C_U32), ctypes.POINTER(_C_U32),
        ]
        c.strata_py_audit_ttt_plastic_6arch.restype = _C_I32

        # M97 — 2D Box-Biased FlashAttn, Standalone ConvNeXt DWConv7, Cross-Arch NVFP4 STE
        c.strata_py_flash_attn_bias_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32,
            _C_F32, _C_U32, _C_U32, _C_U64, _C_U64, _C_U64,
        ]
        c.strata_py_flash_attn_bias_fwd.restype = _C_I32

        c.strata_py_flash_attn_bias_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32,
            _C_F32, _C_U32, _C_U32, _C_U64, _C_U64, _C_U32, _C_U64,
        ]
        c.strata_py_flash_attn_bias_bwd.restype = _C_I32

        c.strata_py_convnext_dwconv7_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_convnext_dwconv7_fwd.restype = _C_I32

        c.strata_py_convnext_dwconv7_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_convnext_dwconv7_bwd.restype = _C_I32

        c.strata_py_nvfp4_quant_dequant_f32.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_F32, _C_U32, _C_U64,
        ]
        c.strata_py_nvfp4_quant_dequant_f32.restype = _C_I32

        # M97 — Continuous Latent Thought & Adaptive Recurrent Depth
        c.strata_py_latent_thought_tick_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_latent_thought_tick_fwd.restype = _C_I32

        c.strata_py_latent_thought_tick_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_latent_thought_tick_bwd.restype = _C_I32

        c.strata_py_latent_thought_mix_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_latent_thought_mix_fwd.restype = _C_I32

        c.strata_py_latent_thought_mix_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_latent_thought_mix_bwd.restype = _C_I32

        # M98 — Tokenizer-Free Dynamic Entropy Byte-Patching
        c.strata_py_byte_entropy_f32.argtypes = [_C_U64, _C_U64, _C_U32, _C_U32, _C_U64]
        c.strata_py_byte_entropy_f32.restype = _C_I32

        c.strata_py_byte_patch_boundaries.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_byte_patch_boundaries.restype = _C_I32

        c.strata_py_byte_csr_pool_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_byte_csr_pool_fwd.restype = _C_I32

        c.strata_py_byte_csr_pool_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_byte_csr_pool_bwd.restype = _C_I32

        c.strata_py_byte_patch_unpool_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_byte_patch_unpool_fwd.restype = _C_I32

        c.strata_py_byte_patch_unpool_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_byte_patch_unpool_bwd.restype = _C_I32

        # M99 — Parallel Masked Block Diffusion (`Strata-DiffEdit`)
        c.strata_py_diffedit_elbo_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_diffedit_elbo_fwd.restype = _C_I32

        c.strata_py_diffedit_elbo_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_diffedit_elbo_bwd.restype = _C_I32

        c.strata_py_diffedit_conf_remask_step.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_diffedit_conf_remask_step.restype = _C_I32

        # M101 — Bounded Neurogenesis Capsule Routing & Sparse Residual Fusion
        c.strata_py_neuro_route_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_neuro_route_fwd.restype = _C_I32

        c.strata_py_neuro_capsule_fuse_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_neuro_capsule_fuse_fwd.restype = _C_I32

        c.strata_py_neuro_capsule_fuse_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_F32, _C_U64,
        ]
        c.strata_py_neuro_capsule_fuse_bwd.restype = _C_I32

        # M102 — JEPA VICReg, <25us Outcome Value Head & Unified 4-Modality Patchifiers
        c.strata_py_jepa_vicreg_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_jepa_vicreg_fwd.restype = _C_I32

        c.strata_py_jepa_vicreg_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_jepa_vicreg_bwd.restype = _C_I32

        c.strata_py_jepa_value_head_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_jepa_value_head_fwd.restype = _C_I32

        c.strata_py_mm_vision_patch_u8_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_mm_vision_patch_u8_fwd.restype = _C_I32

        c.strata_py_mm_audio_patch_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_mm_audio_patch_fwd.restype = _C_I32

        c.strata_py_mm_audio_patch_bwd_dx.argtypes = [
            _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_U32, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_mm_audio_patch_bwd_dx.restype = _C_I32

        c.strata_py_mm_ast_pool_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_mm_ast_pool_fwd.restype = _C_I32

        c.strata_py_mm_ast_pool_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U32, _C_U32, _C_U64,
        ]
        c.strata_py_mm_ast_pool_bwd.restype = _C_I32

        # M103 — `strata invent v2` Joint Micro-Architecture + Training Loss Co-Discovery
        c.strata_py_invent_v2_core_fwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_invent_v2_core_fwd.restype = _C_I32

        c.strata_py_invent_v2_core_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64,
            _C_U32, _C_U32, _C_F32, _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_invent_v2_core_bwd.restype = _C_I32

        c.strata_py_invent_v2_loss_weight_fwd.argtypes = [
            _C_U64, _C_U64, _C_U32, _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_invent_v2_loss_weight_fwd.restype = _C_I32

        c.strata_py_invent_v2_loss_weight_bwd.argtypes = [
            _C_U64, _C_U64, _C_U64, _C_U32, _C_F32, _C_F32, _C_F32, _C_U64,
        ]
        c.strata_py_invent_v2_loss_weight_bwd.restype = _C_I32

    def check(self, code: int, op: str) -> None:
        if code != 0:
            buf = ctypes.create_string_buffer(2048)
            self.cdll.strata_py_last_error(buf, len(buf))
            msg = buf.value.decode("utf-8", errors="replace")
            raise StrataRuntimeError(f"`{op}` failed (code={code}): {msg}")

    def init(self, device_ordinal: int = 0) -> None:
        self.check(self.cdll.strata_py_init(device_ordinal), "strata_py_init")

    def device_info(self) -> str:
        buf = ctypes.create_string_buffer(512)
        self.check(self.cdll.strata_py_device_info(buf, len(buf)), "strata_py_device_info")
        return buf.value.decode("utf-8", errors="replace")


_SINGLETON: Optional[StrataLib] = None


def get_lib() -> StrataLib:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = StrataLib()
        _SINGLETON.init(0)
    return _SINGLETON
