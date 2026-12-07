"""Milestone 60 — Hyper-Fused Video-DiT / Flux Engine & Bounded-Error Diffusion Cache (`strata_torch.diffusion`).

Provides zero-copy PyTorch CUDA wrappers & exact autograd (`torch.autograd.gradcheck`-verified):
- `dit_adaln_mod`: Fused AdaLN-Zero (`LayerNorm(x) * (1 + scale) + shift`) Fwd + Bwd (FP32) & Single-Pass FP16.
- `dit_gated_res`: Fused Gated Residual (`x + gate * y`) Fwd + Bwd (FP32).
- `dit_gated_res_adaln_f16`: Super-Fused `x_next = x + gate*y` + `out_mod = AdaLN(x_next, shift2, scale2)` in 1 pass.
- `build_3d_axial_rope_tables` & `dit_rope3d`: Fused 3D Spatio-Temporal Axial RoPE `(t, h, w)` (Fwd + Bwd).
- `dit_video_flash_attn_f16`: Tensor Core (`mma.sync.aligned.m16n8k8`) Block-Sparse / Sliding-3D Video FlashAttention.
- `dit_flow_cfg_euler`: Fused Flow-Matching Classifier-Free Guidance + Euler step.
- `TaylorSeerFeatureCache`: Bounded-error residual-drift feature cache (TeaCache / TaylorSeer style).
- `StrataVideoDiTBlock` & `StrataVideoDiT`: Full multi-layer Image/Video-DiT with zero-copy ping-pong workspace.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._ffi import get_lib
from . import ops_vision


def _stream_ptr(t: torch.Tensor) -> int:
    return int(torch.cuda.current_stream(t.device).cuda_stream)


class _DitAdaLnModFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float):
        x_c = x.contiguous()
        sh_c = shift.contiguous()
        sc_c = scale.contiguous()
        b, n, d = x_c.shape
        y = torch.empty_like(x_c)
        mean = torch.empty((b, n), dtype=torch.float32, device=x_c.device)
        rstd = torch.empty((b, n), dtype=torch.float32, device=x_c.device)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_dit_adaln_mod_f32(
                x_c.data_ptr(),
                sh_c.data_ptr(),
                sc_c.data_ptr(),
                y.data_ptr(),
                mean.data_ptr(),
                rstd.data_ptr(),
                b,
                n,
                d,
                float(eps),
                _stream_ptr(x_c),
            ),
            "strata_py_dit_adaln_mod_f32",
        )
        ctx.save_for_backward(x_c, sc_c, mean, rstd)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, sc_c, mean, rstd = ctx.saved_tensors
        dy_c = dy.contiguous()
        b, n, d = x_c.shape
        dx = torch.empty_like(x_c)
        dshift = torch.zeros((b, d), dtype=torch.float32, device=x_c.device)
        dscale = torch.zeros((b, d), dtype=torch.float32, device=x_c.device)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_dit_adaln_mod_bwd_f32(
                dy_c.data_ptr(),
                x_c.data_ptr(),
                sc_c.data_ptr(),
                mean.data_ptr(),
                rstd.data_ptr(),
                dx.data_ptr(),
                dshift.data_ptr(),
                dscale.data_ptr(),
                b,
                n,
                d,
                _stream_ptr(x_c),
            ),
            "strata_py_dit_adaln_mod_bwd_f32",
        )
        return dx, dshift, dscale, None


def dit_adaln_mod(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused AdaLN-Zero (`LayerNorm(x) * (1 + scale) + shift`).
    Supports exact FP32 autograd (`gradcheck`) AND single-pass 128-bit FP16 inference!
    """
    if x.dtype == torch.float16 and not (x.requires_grad or shift.requires_grad or scale.requires_grad):
        x_c = x.contiguous()
        sh_c = shift.contiguous()
        sc_c = scale.contiguous()
        b, n, d = x_c.shape
        if out is None:
            out = torch.empty_like(x_c)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_dit_adaln_mod_f16(
                x_c.data_ptr(),
                sh_c.data_ptr(),
                sc_c.data_ptr(),
                out.data_ptr(),
                b,
                n,
                d,
                float(eps),
                _stream_ptr(x_c),
            ),
            "strata_py_dit_adaln_mod_f16",
        )
        return out
    return _DitAdaLnModFn.apply(x.float(), shift.float(), scale.float(), float(eps))


class _DitGatedResFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, y: torch.Tensor, gate: torch.Tensor):
        x_c = x.contiguous()
        y_c = y.contiguous()
        g_c = gate.contiguous()
        b, n, d = x_c.shape
        out = torch.empty_like(x_c)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_dit_gated_res_f32(
                x_c.data_ptr(),
                y_c.data_ptr(),
                g_c.data_ptr(),
                out.data_ptr(),
                b,
                n,
                d,
                _stream_ptr(x_c),
            ),
            "strata_py_dit_gated_res_f32",
        )
        ctx.save_for_backward(y_c, g_c)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        y_c, g_c = ctx.saved_tensors
        do_c = dout.contiguous()
        b, n, d = y_c.shape
        dx = torch.empty_like(y_c)
        dy = torch.empty_like(y_c)
        dgate = torch.zeros((b, d), dtype=torch.float32, device=y_c.device)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_dit_gated_res_bwd_f32(
                do_c.data_ptr(),
                y_c.data_ptr(),
                g_c.data_ptr(),
                dx.data_ptr(),
                dy.data_ptr(),
                dgate.data_ptr(),
                b,
                n,
                d,
                _stream_ptr(y_c),
            ),
            "strata_py_dit_gated_res_bwd_f32",
        )
        return dx, dy, dgate


def dit_gated_res(x: torch.Tensor, y: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Exact FP32 Fused Gated Residual (`x + gate * y`) with analytical backward (`gradcheck` exact!)."""
    return _DitGatedResFn.apply(x.float(), y.float(), gate.float())


def dit_gated_res_adaln_f16(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    shift2: Optional[torch.Tensor] = None,
    scale2: Optional[torch.Tensor] = None,
    x_next: Optional[torch.Tensor] = None,
    out_mod: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Super-Fused FP16 `x_next = x + gate*y` + optional `out_mod = AdaLN(x_next, shift2, scale2)`."""
    x_c = x.contiguous()
    y_c = y.contiguous()
    g_c = gate.contiguous()
    b, n, d = x_c.shape
    if x_next is None:
        x_next = torch.empty_like(x_c)
    has_mod = shift2 is not None and scale2 is not None
    if has_mod and out_mod is None:
        out_mod = torch.empty_like(x_c)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_dit_gated_res_adaln_f16(
            x_c.data_ptr(),
            y_c.data_ptr(),
            g_c.data_ptr(),
            0 if not has_mod else shift2.contiguous().data_ptr(),
            0 if not has_mod else scale2.contiguous().data_ptr(),
            x_next.data_ptr(),
            0 if not has_mod else out_mod.data_ptr(),
            b,
            n,
            d,
            float(eps),
            _stream_ptr(x_c),
        ),
        "strata_py_dit_gated_res_adaln_f16",
    )
    return x_next, (out_mod if has_mod else None)


def build_3d_axial_rope_tables(
    t_frames: int,
    h_patches: int,
    w_patches: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device = torch.device("cuda"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact 3D Spatio-Temporal Axial RoPE `(t, h, w)` `[N, D_h/2]` FP32 `(cos3d, sin3d)` tables."""
    assert head_dim % 2 == 0
    half = head_dim // 2
    # Allocate pairs cleanly across (t, h, w) axes (e.g., for D_h=64 -> half=32 -> 8t + 12h + 12w).
    pt = max(1, half // 4)
    ph = (half - pt) // 2
    pw = half - pt - ph

    def axis_freqs(n_pairs: int) -> torch.Tensor:
        idx = torch.arange(n_pairs, dtype=torch.float32, device=device)
        return 1.0 / (theta ** (idx / max(1, n_pairs)))

    ft, fh, fw = axis_freqs(pt), axis_freqs(ph), axis_freqs(pw)
    gt = torch.arange(t_frames, dtype=torch.float32, device=device)
    gh = torch.arange(h_patches, dtype=torch.float32, device=device)
    gw = torch.arange(w_patches, dtype=torch.float32, device=device)
    tt, hh, ww = torch.meshgrid(gt, gh, gw, indexing="ij")
    tt = tt.reshape(-1, 1) * ft.unsqueeze(0)
    hh = hh.reshape(-1, 1) * fh.unsqueeze(0)
    ww = ww.reshape(-1, 1) * fw.unsqueeze(0)
    angles = torch.cat([tt, hh, ww], dim=-1).contiguous()
    return torch.cos(angles).contiguous(), torch.sin(angles).contiguous()


class _DitRope3dFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos3d: torch.Tensor, sin3d: torch.Tensor):
        q_out = q.contiguous().clone()
        k_out = k.contiguous().clone()
        bh, n, dh = q_out.shape
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_dit_rope3d(
                q_out.data_ptr(),
                k_out.data_ptr(),
                cos3d.contiguous().data_ptr(),
                sin3d.contiguous().data_ptr(),
                bh,
                n,
                dh,
                0,
                _stream_ptr(q_out),
            ),
            "strata_py_dit_rope3d",
        )
        ctx.save_for_backward(cos3d, sin3d)
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor):
        cos3d, sin3d = ctx.saved_tensors
        dq_out = dq.contiguous().clone()
        dk_out = dk.contiguous().clone()
        bh, n, dh = dq_out.shape
        neg_sin = (-sin3d).contiguous()
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_dit_rope3d(
                dq_out.data_ptr(),
                dk_out.data_ptr(),
                cos3d.contiguous().data_ptr(),
                neg_sin.data_ptr(),
                bh,
                n,
                dh,
                0,
                _stream_ptr(dq_out),
            ),
            "strata_py_dit_rope3d_bwd",
        )
        return dq_out, dk_out, None, None


def dit_rope3d(
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    cos3d: torch.Tensor,
    sin3d: torch.Tensor,
    inplace: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply fused 3D Spatio-Temporal Axial RoPE `(t, h, w)` to `Q` and `K` (`[BH, N, D_h]`)."""
    if q.dtype == torch.float32 and k is not None and (q.requires_grad or k.requires_grad):
        return _DitRope3dFn.apply(q, k, cos3d, sin3d)
    q_w = q if (inplace and q.is_contiguous()) else q.contiguous().clone()
    k_w = None if k is None else (k if (inplace and k.is_contiguous()) else k.contiguous().clone())
    bh, n, dh = q_w.shape
    is_f16 = 1 if q_w.dtype == torch.float16 else 0
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_dit_rope3d(
            q_w.data_ptr(),
            0 if k_w is None else k_w.data_ptr(),
            cos3d.contiguous().data_ptr(),
            sin3d.contiguous().data_ptr(),
            bh,
            n,
            dh,
            is_f16,
            _stream_ptr(q_w),
        ),
        "strata_py_dit_rope3d",
    )
    return q_w, k_w


def dit_video_flash_attn_f16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tokens_per_frame: int,
    frame_window: int,
    scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Tensor Core (`mma.sync.aligned.m16n8k8`) Block-Sparse / Sliding-3D Video FlashAttention (`D_h=64`, FP16)."""
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    bh, n, dh = q_c.shape
    assert dh == 64, f"dit_video_flash_attn_f16 requires head_dim=64, got {dh}"
    if scale is None:
        scale = 1.0 / math.sqrt(dh)
    if out is None:
        out = torch.empty_like(q_c)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_dit_video_flash_attn_f16(
            q_c.data_ptr(),
            k_c.data_ptr(),
            v_c.data_ptr(),
            out.data_ptr(),
            bh,
            n,
            int(tokens_per_frame),
            int(frame_window),
            float(scale),
            _stream_ptr(q_c),
        ),
        "strata_py_dit_video_flash_attn_f16",
    )
    return out


def dit_flow_cfg_euler(
    x: torch.Tensor,
    v_uncond: torch.Tensor,
    v_cond: torch.Tensor,
    cfg: float,
    dt: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Flow-Matching CFG + Euler step: `x_out = x + dt * (v_uncond + cfg * (v_cond - v_uncond))`."""
    x_c = x.contiguous()
    vu_c = v_uncond.contiguous()
    vc_c = v_cond.contiguous()
    if out is None:
        out = torch.empty_like(x_c)
    is_f16 = 1 if x_c.dtype == torch.float16 else 0
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_dit_flow_cfg_euler(
            x_c.data_ptr(),
            vu_c.data_ptr(),
            vc_c.data_ptr(),
            out.data_ptr(),
            int(x_c.numel()),
            float(cfg),
            float(dt),
            is_f16,
            _stream_ptr(x_c),
        ),
        "strata_py_dit_flow_cfg_euler",
    )
    return out


class TaylorSeerFeatureCache:
    """Bounded-error diffusion residual feature cache (TeaCache / TaylorSeer style).

    Tracks relative L1 drift `||h_t - h_{t-1}||_1 / (||h_{t-1}||_1 + eps)` on the first-layer
    modulated latent; when cumulative drift stays strictly below `rel_l1_thresh`, extrapolates
    the transformer residual delta with 1st-order Taylor/cached reuse (skipping inner DiT blocks)
    while automatically resetting on any drift excursion so image/video quality stays bounded!
    """

    def __init__(self, rel_l1_thresh: float = 0.08, max_consecutive_skips: int = 2):
        self.rel_l1_thresh = float(rel_l1_thresh)
        self.max_consecutive_skips = int(max_consecutive_skips)
        self.prev_in: Optional[torch.Tensor] = None
        self.cached_delta: Optional[torch.Tensor] = None
        self.prev_delta: Optional[torch.Tensor] = None
        self.accum_drift: float = 0.0
        self.consecutive_skips: int = 0
        self.steps_total: int = 0
        self.steps_cached: int = 0

    def reset(self) -> None:
        self.prev_in = None
        self.cached_delta = None
        self.prev_delta = None
        self.accum_drift = 0.0
        self.consecutive_skips = 0
        self.steps_total = 0
        self.steps_cached = 0

    def should_skip(self, h_mod: torch.Tensor) -> bool:
        self.steps_total += 1
        if self.prev_in is None or self.cached_delta is None:
            return False
        if self.consecutive_skips >= self.max_consecutive_skips:
            return False
        num = (h_mod - self.prev_in).abs().mean().item()
        den = self.prev_in.abs().mean().item() + 1e-6
        rel = num / den
        if self.accum_drift + rel < self.rel_l1_thresh:
            self.accum_drift += rel
            self.consecutive_skips += 1
            self.steps_cached += 1
            return True
        return False

    def predict_delta(self) -> torch.Tensor:
        assert self.cached_delta is not None
        if self.prev_delta is not None:
            # Damped 1st-order Taylor extrapolation for smooth denoising trajectory.
            return self.cached_delta + 0.25 * (self.cached_delta - self.prev_delta)
        return self.cached_delta

    def update(self, h_mod: torch.Tensor, delta: torch.Tensor) -> None:
        self.prev_in = h_mod.detach().clone()
        self.prev_delta = None if self.cached_delta is None else self.cached_delta.detach().clone()
        self.cached_delta = delta.detach().clone()
        self.accum_drift = 0.0
        self.consecutive_skips = 0


class StrataVideoDiTBlock(nn.Module):
    """Hyper-Fused Video-DiT / Flux Block using Strata M60 PTX Kernels + Shared Workspace."""

    def __init__(self, d_model: int = 1024, n_heads: int = 16, mlp_ratio: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.mlp_dim = d_model * mlp_ratio
        self.w_qkv = nn.Parameter(torch.empty(3 * d_model, d_model, dtype=torch.float16))
        self.w_o = nn.Parameter(torch.empty(d_model, d_model, dtype=torch.float16))
        self.w_fc1 = nn.Parameter(torch.empty(self.mlp_dim, d_model, dtype=torch.float16))
        self.b_fc1 = nn.Parameter(torch.zeros(self.mlp_dim, dtype=torch.float16))
        self.w_fc2 = nn.Parameter(torch.empty(d_model, self.mlp_dim, dtype=torch.float16))
        self.w_adaln = nn.Parameter(torch.empty(6 * d_model, d_model, dtype=torch.float16))
        for p in (self.w_qkv, self.w_o, self.w_fc1, self.w_fc2, self.w_adaln):
            nn.init.normal_(p, mean=0.0, std=0.02)

    @torch.no_grad()
    def forward_fused(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        cos3d: torch.Tensor,
        sin3d: torch.Tensor,
        tokens_per_frame: int,
        frame_window: int,
        ws: dict,
        is_first: bool = False,
        x_mod_in: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, n, d = x.shape
        h = self.n_heads
        dh = self.head_dim
        # 6-way AdaLN modulation vector [B, 6*D]
        mods = F.linear(F.silu(cond), self.w_adaln).view(b, 6, d)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods.unbind(dim=1)

        if x_mod_in is None:
            x_mod = dit_adaln_mod(x, shift_msa, scale_msa, out=ws["mod"])
        else:
            x_mod = x_mod_in

        # Packed QKV projection -> [B, N, 3*D]
        qkv = torch.mm(x_mod.view(b * n, d), self.w_qkv.t(), out=ws["qkv"]).view(b, n, 3, h, dh)
        q = qkv[:, :, 0].permute(0, 2, 1, 3).reshape(b * h, n, dh).contiguous()
        k = qkv[:, :, 1].permute(0, 2, 1, 3).reshape(b * h, n, dh).contiguous()
        v = qkv[:, :, 2].permute(0, 2, 1, 3).reshape(b * h, n, dh).contiguous()

        # In-place 3D Spatio-Temporal Axial RoPE (zero extra tensor allocation!)
        dit_rope3d(q, k, cos3d, sin3d, inplace=True)

        # Tensor Core Block-Sparse / Sliding-3D Video FlashAttention!
        attn_out = dit_video_flash_attn_f16(
            q, k, v, tokens_per_frame=tokens_per_frame, frame_window=frame_window, out=ws["attn"]
        )
        attn_flat = attn_out.view(b, h, n, dh).permute(0, 2, 1, 3).reshape(b * n, d)
        proj = torch.mm(attn_flat, self.w_o.t(), out=ws["proj"]).view(b, n, d)

        # SUPER-FUSED: x_mid = x + gate_msa * proj AND x_mod2 = AdaLN(x_mid, shift_mlp, scale_mlp) in 1 pass!
        x_mid, x_mod2 = dit_gated_res_adaln_f16(
            x, proj, gate_msa, shift_mlp, scale_mlp, x_next=ws["x_alt"], out_mod=ws["mod"]
        )

        # Fused Bias + GELU into pre-allocated shared workspace (zero per-layer alloc!)
        h_mlp = torch.addmm(self.b_fc1, x_mod2.view(b * n, d), self.w_fc1.t(), out=ws["mlp_h"])
        h_mlp = F.gelu(h_mlp, approximate="tanh")
        mlp_out = torch.mm(h_mlp, self.w_fc2.t(), out=ws["proj"]).view(b, n, d)

        # Final Gated Residual write back into x
        x_out, _ = dit_gated_res_adaln_f16(x_mid, mlp_out, gate_mlp, x_next=x)
        return x_out


class StrataVideoDiT(nn.Module):
    """12-Layer Hyper-Fused Video-DiT / Flux Backbone with Zero-Copy Ping-Pong Workspace."""

    def __init__(self, depth: int = 12, d_model: int = 1024, n_heads: int = 16, mlp_ratio: int = 4):
        super().__init__()
        self.depth = depth
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.blocks = nn.ModuleList(
            [StrataVideoDiTBlock(d_model, n_heads, mlp_ratio) for _ in range(depth)]
        )

    def alloc_workspace(self, b: int, n: int, device: torch.device) -> dict:
        d = self.d_model
        h = self.n_heads
        dh = self.head_dim
        return {
            "mod": torch.empty((b, n, d), dtype=torch.float16, device=device),
            "x_alt": torch.empty((b, n, d), dtype=torch.float16, device=device),
            "qkv": torch.empty((b * n, 3 * d), dtype=torch.float16, device=device),
            "attn": torch.empty((b * h, n, dh), dtype=torch.float16, device=device),
            "proj": torch.empty((b * n, d), dtype=torch.float16, device=device),
            "mlp_h": torch.empty((b * n, d * 4), dtype=torch.float16, device=device),
        }

    @torch.no_grad()
    def forward_fused(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        cos3d: torch.Tensor,
        sin3d: torch.Tensor,
        tokens_per_frame: int,
        frame_window: int,
        ws: Optional[dict] = None,
        cache: Optional[TaylorSeerFeatureCache] = None,
    ) -> torch.Tensor:
        b, n, d = x.shape
        if ws is None:
            ws = self.alloc_workspace(b, n, x.device)
        x_in = x.clone()
        if cache is not None:
            mods0 = F.linear(F.silu(cond), self.blocks[0].w_adaln).view(b, 6, d)
            h_probe = dit_adaln_mod(x_in, mods0[:, 0], mods0[:, 1]).clone()
            if cache.should_skip(h_probe):
                return x_in + cache.predict_delta()
        cur = x_in.clone()
        for idx, blk in enumerate(self.blocks):
            cur = blk.forward_fused(
                cur, cond, cos3d, sin3d, tokens_per_frame, frame_window, ws, is_first=(idx == 0)
            )
        if cache is not None:
            cache.update(h_probe, cur - x_in)
        return cur
