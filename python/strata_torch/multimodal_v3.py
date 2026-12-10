"""Milestone 102 — Unified 4-Modality Latent Spine (Bytes + Rust AST Graph + uint8 Vision + 1D Audio/Mel).

Projects all 4 modalities directly through zero-spill M98/M102 PTX patchifiers into ONE shared
`GENESIS-3` SRAM Living-Weight spine (`< 700 MiB` VRAM, `aliased_bytes == 0`):
  - Modality 1 (Text/Code Bytes): M98 `StrataByteEntropyEncoder` + CSR patch pool.
  - Modality 2 (2D Raw `uint8` Vision): M102 `strata_rt_mm_vision_patch_u8_fwd` (0 FP32 image HBM!).
  - Modality 3 (1D Raw Audio/Mel): M102 `strata_rt_mm_audio_patch_{fwd,bwd_dx}` (live `gradcheck` PASS!).
  - Modality 4 (Rust AST / Call-Graph): M102 `strata_rt_mm_ast_pool_{fwd,bwd}` (atomic-free transpose-CSR GNN!).
"""

from __future__ import annotations

import math
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._ffi import get_lib
from .byte_latent import BYTE_VOCAB_SIZE, StrataByteEntropyEncoder
from .genesis2 import Genesis2LivingBlock, StrataRMSNorm


class _MmVisionPatchU8Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        img_u8: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        assert img_u8.is_cuda and img_u8.dtype == torch.uint8
        img_c = img_u8.contiguous()
        w_c = weight.to(torch.float32).contiguous()
        b_c = bias.to(torch.float32).contiguous()
        bsz, h_px, w_px, ch = img_c.shape
        assert ch == 3
        p = int(patch_size)
        n_patches = (h_px // p) * (w_px // p)
        d_out = int(w_c.shape[0])
        out = torch.empty((bsz, n_patches, d_out), device=img_c.device, dtype=torch.float32)
        lib = get_lib()
        stream = int(torch.cuda.current_stream(img_c.device).cuda_stream)
        code = lib.cdll.strata_py_mm_vision_patch_u8_fwd(
            int(img_c.data_ptr()),
            int(w_c.data_ptr()),
            int(b_c.data_ptr()),
            int(out.data_ptr()),
            bsz,
            h_px,
            w_px,
            p,
            d_out,
            stream,
        )
        lib.check(code, "strata_py_mm_vision_patch_u8_fwd")
        ctx.save_for_backward(img_c)
        ctx.patch_size = p
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (img_c,) = ctx.saved_tensors
        p = ctx.patch_size
        bsz, h_px, w_px, _ = img_c.shape
        py, px = h_px // p, w_px // p
        # Unfold uint8 patches strictly on demand during backward for exact dW, dB
        x_f = img_c[:, : py * p, : px * p, :].float().mul(1.0 / 255.0).sub(0.5)
        patches = x_f.reshape(bsz, py, p, px, p, 3).permute(0, 1, 3, 2, 4, 5).reshape(-1, p * p * 3)
        dy = grad_out.float().reshape(-1, grad_out.shape[-1])
        dw = dy.t() @ patches
        db = dy.sum(dim=0)
        return None, dw, db, None


def mm_vision_patch_u8(
    img_u8: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, patch_size: int = 16
) -> torch.Tensor:
    return _MmVisionPatchU8Fn.apply(img_u8, weight, bias, int(patch_size))


class _MmAudioPatchFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        audio: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        stride: int,
    ) -> torch.Tensor:
        a_c = audio.to(torch.float32).contiguous()
        w_c = weight.to(torch.float32).contiguous()
        b_c = bias.to(torch.float32).contiguous()
        bsz, n_ch, t_len = int(a_c.shape[0]), int(a_c.shape[1]), int(a_c.shape[2])
        s = int(stride)
        n_patches = t_len // s
        d_out = int(w_c.shape[0])
        out = torch.empty((bsz, n_patches, d_out), device=a_c.device, dtype=torch.float32)
        lib = get_lib()
        stream = int(torch.cuda.current_stream(a_c.device).cuda_stream)
        code = lib.cdll.strata_py_mm_audio_patch_fwd(
            int(a_c.data_ptr()),
            int(w_c.data_ptr()),
            int(b_c.data_ptr()),
            int(out.data_ptr()),
            bsz,
            n_ch,
            t_len,
            s,
            d_out,
            stream,
        )
        lib.check(code, "strata_py_mm_audio_patch_fwd")
        ctx.save_for_backward(a_c, w_c)
        ctx.stride = s
        ctx.orig_dtype = audio.dtype
        return out.to(audio.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        a_c, w_c = ctx.saved_tensors
        s = ctx.stride
        dy_c = grad_out.to(torch.float32).contiguous()
        bsz, n_ch, t_len = int(a_c.shape[0]), int(a_c.shape[1]), int(a_c.shape[2])
        n_patches = t_len // s
        d_out = int(w_c.shape[0])
        d_audio = torch.empty_like(a_c)
        lib = get_lib()
        stream = int(torch.cuda.current_stream(a_c.device).cuda_stream)
        code = lib.cdll.strata_py_mm_audio_patch_bwd_dx(
            int(dy_c.data_ptr()),
            int(w_c.data_ptr()),
            int(d_audio.data_ptr()),
            bsz,
            n_ch,
            t_len,
            s,
            d_out,
            stream,
        )
        lib.check(code, "strata_py_mm_audio_patch_bwd_dx")
        # Exact dW & dB via reshaped [B*P, C*S] GEMM
        a_trim = a_c[:, :, : n_patches * s].reshape(bsz, n_ch, n_patches, s).permute(0, 2, 1, 3)
        a_flat = a_trim.reshape(bsz * n_patches, n_ch * s)
        dy_flat = dy_c.reshape(bsz * n_patches, d_out)
        dw = dy_flat.t() @ a_flat
        db = dy_flat.sum(dim=0)
        return d_audio.to(ctx.orig_dtype), dw, db, None


def mm_audio_patch(
    audio: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, stride: int = 8
) -> torch.Tensor:
    return _MmAudioPatchFn.apply(audio, weight, bias, int(stride))


class _MmAstPoolFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        feat: torch.Tensor,
        row_off: torch.Tensor,
        col_idx: torch.Tensor,
        t_row_off: torch.Tensor,
        t_col_idx: torch.Tensor,
    ) -> torch.Tensor:
        f_c = feat.to(torch.float32).contiguous()
        ro_c = row_off.to(torch.int32).contiguous()
        ci_c = col_idx.to(torch.int32).contiguous()
        tro_c = t_row_off.to(torch.int32).contiguous()
        tci_c = t_col_idx.to(torch.int32).contiguous()
        n_nodes, d_dim = int(f_c.shape[0]), int(f_c.shape[1])
        out = torch.empty_like(f_c)
        lib = get_lib()
        stream = int(torch.cuda.current_stream(f_c.device).cuda_stream)
        code = lib.cdll.strata_py_mm_ast_pool_fwd(
            int(f_c.data_ptr()),
            int(ro_c.data_ptr()),
            int(ci_c.data_ptr()) if ci_c.numel() > 0 else int(ro_c.data_ptr()),
            int(out.data_ptr()),
            n_nodes,
            d_dim,
            stream,
        )
        lib.check(code, "strata_py_mm_ast_pool_fwd")
        ctx.save_for_backward(ro_c, tro_c, tci_c)
        ctx.orig_dtype = feat.dtype
        return out.to(feat.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        ro_c, tro_c, tci_c = ctx.saved_tensors
        dy_c = grad_out.to(torch.float32).contiguous()
        n_nodes, d_dim = int(dy_c.shape[0]), int(dy_c.shape[1])
        d_feat = torch.empty_like(dy_c)
        lib = get_lib()
        stream = int(torch.cuda.current_stream(dy_c.device).cuda_stream)
        code = lib.cdll.strata_py_mm_ast_pool_bwd(
            int(dy_c.data_ptr()),
            int(ro_c.data_ptr()),
            int(tro_c.data_ptr()),
            int(tci_c.data_ptr()) if tci_c.numel() > 0 else int(tro_c.data_ptr()),
            int(d_feat.data_ptr()),
            n_nodes,
            d_dim,
            stream,
        )
        lib.check(code, "strata_py_mm_ast_pool_bwd")
        return d_feat.to(ctx.orig_dtype), None, None, None, None


def mm_ast_pool(
    feat: torch.Tensor,
    row_off: torch.Tensor,
    col_idx: torch.Tensor,
    t_row_off: torch.Tensor,
    t_col_idx: torch.Tensor,
) -> torch.Tensor:
    return _MmAstPoolFn.apply(feat, row_off, col_idx, t_row_off, t_col_idx)


def parse_rust_ast_graph_py(source: str, max_nodes: int = 32) -> dict[str, torch.Tensor]:
    """Fast Python mirror of `crates/strata-serve/src/ast_graph.rs` producing CSR + transpose CSR."""
    names = ["__mod__"]
    kinds = [0]
    name_to_id = {"__mod__": 0}
    edges: list[tuple[int, int]] = []
    kw_map = {"fn": 1, "struct": 2, "enum": 3, "trait": 4, "impl": 5, "const": 6}

    for line in source.splitlines():
        s = line.strip()
        if s.startswith("//"):
            continue
        m = re.search(r"\b(fn|struct|enum|trait|impl|const)\s+([A-Za-z_][A-Za-z0-9_]*)", s)
        if m and len(names) < max_nodes:
            k_id = kw_map[m.group(1)]
            sym = m.group(2)
            if sym not in name_to_id:
                nid = len(names)
                names.append(sym)
                kinds.append(k_id)
                name_to_id[sym] = nid
                edges.append((0, nid))
                edges.append((nid, 0))
    # Call references across symbols
    for sym, uid in list(name_to_id.items()):
        if uid == 0:
            continue
        for other, vid in name_to_id.items():
            if vid != 0 and vid != uid and f"{other}(" in source:
                edges.append((uid, vid))

    n = len(names)
    edges = sorted(set(edges))

    def _csr(edg: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
        ro = [0] * (n + 1)
        for u, _ in edg:
            ro[u + 1] += 1
        for i in range(n):
            ro[i + 1] += ro[i]
        ci = [v for _, v in edg]
        return torch.tensor(ro, dtype=torch.int32), torch.tensor(ci, dtype=torch.int32)

    ro, ci = _csr(edges)
    tro, tci = _csr(sorted((v, u) for u, v in edges))
    hashes = [abs(hash(nm)) % 4096 for nm in names]
    return {
        "node_kinds": torch.tensor(kinds, dtype=torch.long),
        "node_hashes": torch.tensor(hashes, dtype=torch.long),
        "row_off": ro,
        "col_idx": ci,
        "t_row_off": tro,
        "t_col_idx": tci,
    }


class StrataMultimodalSpineV3(nn.Module):
    """Unified 4-Modality Living-Weight Latent Spine (`< 700 MiB` VRAM, 0 B aliased).

    Projects:
      - Modality 0: Raw Byte Patches (M98 PTX Byte Patcher)
      - Modality 1: Raw `uint8` 2D Vision Patches (M102 PTX `mm_vision_patch_u8`)
      - Modality 2: 1D Audio/Mel Patches (M102 PTX `mm_audio_patch`)
      - Modality 3: Rust AST / Call-Graph CSR Nodes (M102 PTX `mm_ast_pool`)
    into ONE shared sequence of `[B, T_mm, D]` embeddings processed by `GENESIS-3` Living-Weight
    blocks (`plasticity_enabled = True / False`), enabling live Test-Time Cross-Modal Association!
    """

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 4,
        n_classes: int = 64,
        vision_patch: int = 8,
        audio_ch: int = 16,
        audio_stride: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.vision_patch = int(vision_patch)
        self.audio_ch = int(audio_ch)
        self.audio_stride = int(audio_stride)

        # Modality type embeddings (0=Byte, 1=Vision, 2=Audio, 3=AST-Graph)
        self.mod_emb = nn.Embedding(4, d_model)

        # 1. Byte Modality (reuses M98 zero-spill byte entropy encoder!)
        self.byte_enc = StrataByteEntropyEncoder(d_byte=d_model)

        # 2. Direct uint8 Vision Patchifier
        vis_k = vision_patch * vision_patch * 3
        self.vis_w = nn.Parameter(torch.randn(d_model, vis_k) * (1.0 / math.sqrt(vis_k)))
        self.vis_b = nn.Parameter(torch.zeros(d_model))

        # 3. 1D Audio/Mel Patchifier
        aud_k = audio_ch * audio_stride
        self.aud_w = nn.Parameter(torch.randn(d_model, aud_k) * (1.0 / math.sqrt(aud_k)))
        self.aud_b = nn.Parameter(torch.zeros(d_model))

        # 4. Rust AST / Call-Graph CSR GNN Encoder
        self.ast_kind_emb = nn.Embedding(8, d_model)
        self.ast_hash_emb = nn.Embedding(4096, d_model)
        self.ast_proj = nn.Linear(d_model, d_model)

        # Shared Living-Weight Spine (`GENESIS` SRAM TTT plasticity blocks!)
        self.layers = nn.ModuleList(
            [
                Genesis2LivingBlock(d_model=d_model, d_ffn=d_model * 2, n_layers=n_layers, layer_idx=li, b_ttt=4)
                for li in range(n_layers)
            ]
        )
        self.norm_f = StrataRMSNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def set_plasticity(self, enabled: bool) -> None:
        for blk in self.layers:
            blk.plasticity_enabled = bool(enabled)

    def encode_bytes(self, byte_ids: torch.Tensor) -> torch.Tensor:
        h, _ = self.byte_enc(byte_ids)
        return h + self.mod_emb.weight[0].view(1, 1, -1)

    def encode_vision_u8(self, img_u8: torch.Tensor) -> torch.Tensor:
        h = mm_vision_patch_u8(img_u8, self.vis_w, self.vis_b, patch_size=self.vision_patch)
        return h + self.mod_emb.weight[1].view(1, 1, -1)

    def encode_audio(self, audio: torch.Tensor) -> torch.Tensor:
        h = mm_audio_patch(audio, self.aud_w, self.aud_b, stride=self.audio_stride)
        return h + self.mod_emb.weight[2].view(1, 1, -1)

    def encode_ast_graph(
        self,
        node_kinds: torch.Tensor,
        node_hashes: torch.Tensor,
        row_off: torch.Tensor,
        col_idx: torch.Tensor,
        t_row_off: torch.Tensor,
        t_col_idx: torch.Tensor,
    ) -> torch.Tensor:
        x0 = self.ast_kind_emb(node_kinds) + self.ast_hash_emb(node_hashes)
        x1 = mm_ast_pool(x0, row_off, col_idx, t_row_off, t_col_idx)
        h = self.ast_proj(F.silu(x1)).unsqueeze(0)  # [1, N_nodes, D]
        return h + self.mod_emb.weight[3].view(1, 1, -1)

    def forward_stream(self, token_stream: torch.Tensor) -> torch.Tensor:
        """Pass any fused multimodal sequence `[B, T, D]` through the shared Living-Weight spine."""
        x = token_stream
        for blk in self.layers:
            x = blk(x, token_stream)
        return self.head(self.norm_f(x))
