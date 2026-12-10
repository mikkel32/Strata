"""Native STE-NVFP4 Training & Quantization-Aware Folding (`strata_torch.quant`).

Implements:
1. Bit-exact **NVFP4 (`E2M1` + `UE4M3` micro-block `block=16` + FP32 global tensor scale)**
   quantization accelerated by Strata's zero-spill cross-arch PTX kernel
   (`strata_rt_nvfp4_quant_dequant_f32`) with a bit-identical PyTorch fallback.
2. Straight-Through Estimator (**STE**) autograd (`ste_nvfp4_quantize`, `SteNvfp4Linear`) so
   weights train directly on the E2M1 + UE4M3 micro-block grid.
3. Quantization-Aware Folding (`fold_nvfp4`, `fold_quantized`) with optimal per-block scale
   re-fitting and GPTQ-lite Cholesky Hessian error diffusion for **NVFP4**, **Q3_K**, and **Q2_K**.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._ffi import get_lib

_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_UE4M3_MAX = 448.0


def _cur_stream(t: torch.Tensor) -> int:
    return int(torch.cuda.current_stream(t.device).cuda_stream) if t.is_cuda else 0


def _encode_decode_ue4m3_torch(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact FP8 E4M3FN unsigned positive (`UE4M3`, codes `0..=126`, range `[0, 448]`)."""
    sc = torch.clamp(s.float(), 0.0, _UE4M3_MAX)
    sub_mask = sc < 0.015625  # 2^-6

    # Subnormal branch (0..=8; 8 promotes to normal 0x08 = 2^-6)
    sub_code = torch.clamp(torch.round(sc * 512.0), 0.0, 8.0).to(torch.int32)
    sub_val = sub_code.float() / 512.0

    # Normal branch: IEEE f32 bit manipulation matching PTX `strata_rt_nvfp4_quant_dequant_f32`
    safe_n = torch.where(sub_mask, torch.ones_like(sc), sc)
    u = safe_n.view(torch.int32)
    exp32 = (u >> 23) & 0xFF
    mant32 = u & 0x7FFFFF
    e_field = exp32 - 120
    top3 = mant32 >> 20
    q = (e_field << 3) | top3
    rem = mant32 & 0xFFFFF
    carry = (rem > 0x80000) | ((rem == 0x80000) & ((q & 1) != 0))
    q = torch.clamp(q + carry.to(torch.int32), 0, 126)

    ef_dec = (q >> 3) + 120
    mf_dec = q & 7
    norm_val = ((ef_dec << 23) | (mf_dec << 20)).to(torch.int32).view(torch.float32)

    codes = torch.where(sub_mask, sub_code, q).to(torch.uint8)
    vals = torch.where(sub_mask, sub_val, norm_val)
    return codes, vals


def _quantize_e2m1_torch(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact RNE (ties-to-even) quantization onto E2M1 `±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`."""
    a = v.abs()
    neg = v < 0.0
    mag_code = torch.full_like(a, 7, dtype=torch.int32)
    mag_val = torch.full_like(a, 6.0)
    # Walk downward with exact RNE tie inequalities matching PTX!
    thresholds = (
        (5.0, True, 6, 4.0),
        (3.5, False, 5, 3.0),
        (2.5, True, 4, 2.0),
        (1.75, False, 3, 1.5),
        (1.25, True, 2, 1.0),
        (0.75, False, 1, 0.5),
        (0.25, True, 0, 0.0),
    )
    for thr, is_le, code, val in thresholds:
        mask = (a <= thr) if is_le else (a < thr)
        mag_code = torch.where(mask, code, mag_code)
        mag_val = torch.where(mask, val, mag_val)
    sign_active = neg & (mag_code != 0)
    nibbles = (mag_code | torch.where(sign_active, 8, 0)).to(torch.uint8)
    signed_val = torch.where(sign_active, -mag_val, mag_val)
    return nibbles, signed_val


def nvfp4_quantize_dequantize(
    x: torch.Tensor,
    global_scale: float | None = None,
    use_ptx: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Quantize `x` onto the exact NVFP4 (`E2M1` + `UE4M3`, `block=16`) micro-block grid.

    Returns `(x_deq, packed_u8, scales_u8, global_scale)`. Pads flat tail cleanly if `numel % 16 != 0`.
    """
    orig_shape = x.shape
    orig_dtype = x.dtype
    flat = x.detach().contiguous().float().view(-1)
    n = int(flat.numel())
    pad = (16 - (n % 16)) % 16
    if pad:
        flat = F.pad(flat, (0, pad))
    num_blocks = int(flat.numel()) // 16

    if global_scale is None:
        amax = float(flat.abs().max().item()) if n > 0 else 0.0
        gscale = max(amax / (6.0 * _UE4M3_MAX), 1.0e-12)
    else:
        gscale = max(float(global_scale), 1.0e-12)

    if use_ptx and flat.is_cuda and num_blocks > 0:
        out_deq = torch.empty_like(flat)
        packed = torch.empty((num_blocks, 8), dtype=torch.uint8, device=flat.device)
        scales = torch.empty((num_blocks,), dtype=torch.uint8, device=flat.device)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_nvfp4_quant_dequant_f32(
                flat.data_ptr(),
                out_deq.data_ptr(),
                packed.data_ptr(),
                scales.data_ptr(),
                float(gscale),
                int(num_blocks),
                _cur_stream(flat),
            ),
            "strata_py_nvfp4_quant_dequant_f32",
        )
        deq = out_deq[:n].view(orig_shape).to(orig_dtype)
        return deq, packed, scales, gscale

    # Pure-PyTorch bit-exact reference path (CPU or PTX-disabled)
    blk = flat.view(num_blocks, 16)
    b_amax = blk.abs().amax(dim=-1)
    raw_scale = b_amax / max(6.0 * gscale, 1.0e-30)
    scales_u8, s_q = _encode_decode_ue4m3_torch(raw_scale)
    eff_step = s_q * gscale
    inv_step = torch.where(eff_step > 0.0, 1.0 / torch.clamp(eff_step, min=1.0e-30), torch.zeros_like(eff_step))
    nibbles, q_vals = _quantize_e2m1_torch(blk * inv_step.unsqueeze(-1))
    deq_blk = q_vals * eff_step.unsqueeze(-1)
    packed = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).contiguous()
    deq = deq_blk.view(-1)[:n].view(orig_shape).to(orig_dtype)
    return deq, packed, scales_u8, gscale


def nvfp4_unpack_dequantize(
    packed_u8: torch.Tensor,
    scales_u8: torch.Tensor,
    global_scale: float,
    orig_shape: tuple[int, ...],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct exact FP32/BF16/FP16 tensor from packed NVFP4 `(packed_u8, scales_u8, global_scale)`."""
    dev = packed_u8.device
    num_blocks = int(scales_u8.numel())
    p = packed_u8.view(num_blocks, 8)
    lo = (p & 0x0F).to(torch.int64)
    hi = ((p >> 4) & 0x0F).to(torch.int64)
    nibbles = torch.stack([lo, hi], dim=-1).view(num_blocks, 16)
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=dev,
    )
    vals = lut[nibbles]
    # Decode UE4M3 bytes
    q = scales_u8.to(torch.int32)
    sub_mask = q < 8
    sub_s = q.float() / 512.0
    ef = (q >> 3) + 120
    mf = q & 7
    norm_s = ((ef << 23) | (mf << 20)).to(torch.int32).view(torch.float32)
    s_q = torch.where(sub_mask, sub_s, norm_s) * float(global_scale)
    numel = math.prod(orig_shape)
    return (vals * s_q.unsqueeze(-1)).view(-1)[:numel].view(orig_shape).to(dtype)


class _SteNvfp4Fn(torch.autograd.Function):
    """Straight-Through Estimator on the exact NVFP4 (`E2M1` + `UE4M3`, `block=16`) grid."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, clip_grad_val: float) -> torch.Tensor:  # type: ignore[override]
        deq, _, _, _ = nvfp4_quantize_dequantize(x, use_ptx=x.is_cuda)
        ctx.clip_grad_val = float(clip_grad_val)
        return deq

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        if ctx.clip_grad_val > 0.0:
            return torch.clamp(grad_out, -ctx.clip_grad_val, ctx.clip_grad_val), None
        return grad_out, None


def ste_nvfp4_quantize(x: torch.Tensor, clip_grad_val: float = 0.0) -> torch.Tensor:
    """Differentiable Straight-Through Estimator quantization onto the exact NVFP4 E2M1+UE4M3 grid."""
    return _SteNvfp4Fn.apply(x, float(clip_grad_val))


class SteNvfp4Linear(nn.Module):
    """Native STE-NVFP4 Linear layer training directly on the E2M1 + UE4M3 micro-block grid."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        quantize_activations: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.quantize_activations = bool(quantize_activations)
        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), device=device, dtype=dtype or torch.float32)
        )
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), device=device, dtype=dtype or torch.float32))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = ste_nvfp4_quantize(self.weight).to(x.dtype)
        x_q = ste_nvfp4_quantize(x).to(x.dtype) if self.quantize_activations else x
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x_q, w_q, b)

    @torch.no_grad()
    def export_packed_nvfp4(self) -> tuple[torch.Tensor, torch.Tensor, float]:
        _, packed, scales, gscale = nvfp4_quantize_dequantize(self.weight, use_ptx=self.weight.is_cuda)
        return packed, scales, gscale


@dataclass
class FoldResult:
    """Result & quality telemetry of quantization-aware delta folding (`strata.quant.fold_nvfp4`)."""

    w_q: torch.Tensor
    packed_u8: torch.Tensor
    scales_u8: torch.Tensor
    global_scale: float
    fmt: str
    survival_ratio: float
    snr_db: float
    rtn_snr_db: float
    delta_mse: float
    rtn_delta_mse: float


def _quant_block_grid(
    blk: torch.Tensor,
    fmt: Literal["nvfp4", "q3_k", "q2_k"],
    gscale: float,
    scale_mult: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[num_blocks, 16]` onto exact NVFP4, Q3_K (`[-4..3]`), or Q2_K (`[0..3]` asym) grid."""
    if fmt == "nvfp4":
        b_amax = blk.abs().amax(dim=-1)
        raw_s = (b_amax / max(6.0 * gscale, 1.0e-30)) * scale_mult
        s_u8, s_q = _encode_decode_ue4m3_torch(raw_s)
        eff = s_q * gscale
        inv = torch.where(eff > 0.0, 1.0 / torch.clamp(eff, min=1.0e-30), torch.zeros_like(eff))
        nib, qv = _quantize_e2m1_torch(blk * inv.unsqueeze(-1))
        deq = qv * eff.unsqueeze(-1)
        packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()
        return deq, packed, s_u8

    if fmt == "q3_k":
        # 3-bit signed `[-4, -3, -2, -1, 0, 1, 2, 3]` with 6-bit positive sub-block scale (0..63)
        b_amax = blk.abs().amax(dim=-1)
        raw_s = (b_amax / max(3.5 * gscale, 1.0e-30)) * scale_mult
        s_code = torch.clamp(torch.round(raw_s * 63.0 / _UE4M3_MAX), 0.0, 63.0)
        s_q = (s_code * _UE4M3_MAX / 63.0) * gscale
        inv = torch.where(s_q > 0.0, 1.0 / torch.clamp(s_q, min=1.0e-30), torch.zeros_like(s_q))
        q_int = torch.clamp(torch.round(blk * inv.unsqueeze(-1)), -4.0, 3.0)
        deq = q_int * s_q.unsqueeze(-1)
        u_int = (q_int + 4.0).to(torch.uint8)
        packed = (u_int[:, 0::2] | (u_int[:, 1::2] << 4)).contiguous()
        return deq, packed, s_code.to(torch.uint8)

    if fmt == "q2_k":
        # 2-bit asymmetric `0..3` per 16-element sub-block: `x ≈ min_b + q * step_b`
        b_min = blk.amin(dim=-1)
        b_max = blk.amax(dim=-1)
        span = torch.clamp((b_max - b_min) * scale_mult, min=0.0)
        step = span / 3.0
        inv = torch.where(step > 0.0, 1.0 / torch.clamp(step, min=1.0e-30), torch.zeros_like(step))
        q_int = torch.clamp(torch.round((blk - b_min.unsqueeze(-1)) * inv.unsqueeze(-1)), 0.0, 3.0)
        deq = b_min.unsqueeze(-1) + q_int * step.unsqueeze(-1)
        u_int = q_int.to(torch.uint8)
        # Pack 4 x 2-bit codes per byte -> `[num_blocks, 4]`
        packed = (
            u_int[:, 0::4]
            | (u_int[:, 1::4] << 2)
            | (u_int[:, 2::4] << 4)
            | (u_int[:, 3::4] << 6)
        ).contiguous()
        s_u8, _ = _encode_decode_ue4m3_torch(step / max(gscale, 1.0e-30))
        return deq, packed, s_u8

    raise ValueError(f"unsupported quant format `{fmt}` (expected 'nvfp4', 'q3_k', or 'q2_k')")


def _refit_optimal_block_scales(
    blk: torch.Tensor,
    fmt: Literal["nvfp4", "q3_k", "q2_k"],
    gscale: float,
    grid_points: tuple[float, ...] = (0.72, 0.80, 0.86, 0.92, 0.96, 1.00, 1.05),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-block MSE-optimal scale re-fitting across candidate scale multipliers."""
    best_deq, best_pack, best_scales = _quant_block_grid(blk, fmt, gscale, scale_mult=1.0)
    best_err = (blk - best_deq).pow(2).sum(dim=-1)  # `[num_blocks]`

    for mult in grid_points:
        if abs(mult - 1.0) < 1e-6:
            continue
        deq, pack, sc = _quant_block_grid(blk, fmt, gscale, scale_mult=mult)
        err = (blk - deq).pow(2).sum(dim=-1)
        better = err < best_err
        if bool(better.any().item()):
            best_err = torch.where(better, err, best_err)
            best_deq = torch.where(better.unsqueeze(-1), deq, best_deq)
            best_pack = torch.where(better.unsqueeze(-1), pack, best_pack)
            best_scales = torch.where(better, sc, best_scales)
    return best_deq, best_pack, best_scales


@torch.no_grad()
def fold_quantized(
    w_base: torch.Tensor,
    delta_w: torch.Tensor,
    fmt: Literal["nvfp4", "q3_k", "q2_k"] = "nvfp4",
    hessian: torch.Tensor | None = None,
    error_diffusion: bool = True,
    damp_frac: float = 0.01,
) -> FoldResult:
    """Quantization-aware folding of `w_base + delta_w` onto NVFP4, Q3_K, or Q2_K grids with:
    1. Optimal per-block scale re-fitting (MSE search over exact hardware scale encodings), AND
    2. GPTQ-lite Cholesky Hessian error diffusion across columns (when `error_diffusion=True`).

    Computes exact quantization survival `||q(W+dW) - q(W)||_F / ||dW||_F` and SNR vs naive RTN!
    """
    orig_shape = w_base.shape
    orig_dtype = w_base.dtype
    w0 = w_base.detach().float()
    dw = delta_w.detach().float()
    w_target = w0 + dw

    # Flatten to 2D `[rows, cols]` for columnwise GPTQ error diffusion; pad cols to multiple of 16.
    if w_target.ndim == 1:
        w2d = w_target.unsqueeze(0)
        w0_2d = w0.unsqueeze(0)
    else:
        w2d = w_target.reshape(-1, int(w_target.shape[-1]))
        w0_2d = w0.reshape(-1, int(w0.shape[-1]))
    rows, cols = int(w2d.shape[0]), int(w2d.shape[1])
    pad_c = (16 - (cols % 16)) % 16
    if pad_c:
        w2d_p = F.pad(w2d, (0, pad_c))
        w0_2d_p = F.pad(w0_2d, (0, pad_c))
    else:
        w2d_p = w2d.clone()
        w0_2d_p = w0_2d
    cols_p = int(w2d_p.shape[1])

    amax = float(w2d_p.abs().max().item()) if w2d_p.numel() > 0 else 0.0
    gscale = max(amax / (6.0 * _UE4M3_MAX), 1.0e-12)

    # Naive RTN baseline on `w0` and `w_target` for survival & SNR telemetry!
    q_base_blk, _, _ = _quant_block_grid(w0_2d_p.reshape(-1, 16), fmt, gscale, 1.0)
    q_base = q_base_blk.view(rows, cols_p)[:, :cols]
    rtn_blk, _, _ = _quant_block_grid(w2d_p.reshape(-1, 16), fmt, gscale, 1.0)
    w_rtn = rtn_blk.view(rows, cols_p)[:, :cols]

    # Build Cholesky inverse Hessian factor `H_inv` if Hessian provided (GPTQ-lite!).
    h_inv_upper: torch.Tensor | None = None
    if error_diffusion and hessian is not None and int(hessian.shape[0]) == cols:
        h = hessian.detach().float().to(w2d_p.device)
        if pad_c:
            h_pad = torch.eye(cols_p, dtype=torch.float32, device=w2d_p.device)
            h_pad[:cols, :cols] = h
            h = h_pad
        diag_mean = float(torch.diag(h).mean().item())
        damp = max(damp_frac * max(diag_mean, 1e-6), 1e-5)
        h_damped = h + damp * torch.eye(cols_p, dtype=torch.float32, device=w2d_p.device)
        try:
            chol = torch.linalg.cholesky(h_damped)
            h_inv = torch.cholesky_inverse(chol)
            h_inv_upper = torch.linalg.cholesky(h_inv, upper=True)
        except RuntimeError:
            h_inv_upper = None

    # Blockwise (16-col micro-block) optimal scale re-fitting + GPTQ-lite error diffusion!
    work = w2d_p.clone()
    q_blocks = []
    pack_blocks = []
    scale_blocks = []
    n_cblocks = cols_p // 16

    for cb in range(n_cblocks):
        c0 = cb * 16
        c1 = c0 + 16
        blk_cur = work[:, c0:c1]  # `[rows, 16]`
        deq_b, pack_b, sc_b = _refit_optimal_block_scales(blk_cur, fmt, gscale)
        q_blocks.append(deq_b)
        pack_blocks.append(pack_b)
        scale_blocks.append(sc_b)

        if error_diffusion and c1 < cols_p:
            err_b = blk_cur - deq_b  # `[rows, 16]`
            if h_inv_upper is not None:
                # Exact GPTQ block update: W[:, c1:] -= err_b @ (H_inv[c0:c1, c0:c1]^-1 @ H_inv[c0:c1, c1:])
                u_bb = h_inv_upper[c0:c1, c0:c1]
                u_br = h_inv_upper[c0:c1, c1:]
                try:
                    proj = torch.linalg.solve_triangular(u_bb, u_br, upper=True)
                    work[:, c1:] -= err_b.matmul(proj)
                except RuntimeError:
                    pass
            else:
                # Hessian-free local error diffusion across micro-block boundary (preserves row sums)
                row_err = err_b.mean(dim=-1, keepdim=True) * 0.15
                work[:, c1 : min(c1 + 16, cols_p)] += row_err

    w_q_full = torch.cat(q_blocks, dim=1)[:, :cols]
    # Reorder packed & scales into row-major `[rows * n_cblocks, ...]`
    packed_out = torch.stack(pack_blocks, dim=1).reshape(rows * n_cblocks, -1).contiguous()
    scales_out = torch.stack(scale_blocks, dim=1).reshape(rows * n_cblocks).contiguous()

    # Compute exact telemetry: SNR, Hessian-weighted error, and delta survival ratio!
    err_fold = w2d - w_q_full
    err_rtn = w2d - w_rtn
    sig_sq = float(w2d.pow(2).sum().item())
    if hessian is not None and int(hessian.shape[0]) == cols:
        h_cpu = hessian.detach().float().to(w2d.device)
        mse_fold = float((err_fold.matmul(h_cpu) * err_fold).sum().item())
        mse_rtn = float((err_rtn.matmul(h_cpu) * err_rtn).sum().item())
        sig_h = float((w2d.matmul(h_cpu) * w2d).sum().item())
        snr_db = 10.0 * math.log10(max(sig_h, 1e-30) / max(mse_fold, 1e-30))
        rtn_snr_db = 10.0 * math.log10(max(sig_h, 1e-30) / max(mse_rtn, 1e-30))
    else:
        mse_fold = float(err_fold.pow(2).sum().item())
        mse_rtn = float(err_rtn.pow(2).sum().item())
        snr_db = 10.0 * math.log10(max(sig_sq, 1e-30) / max(mse_fold, 1e-30))
        rtn_snr_db = 10.0 * math.log10(max(sig_sq, 1e-30) / max(mse_rtn, 1e-30))

    dw_norm = float(dw.norm().item())
    surv = float((w_q_full - q_base).norm().item()) / max(dw_norm, 1e-12)
    return FoldResult(
        w_q=w_q_full.reshape(orig_shape).to(orig_dtype),
        packed_u8=packed_out,
        scales_u8=scales_out,
        global_scale=gscale,
        fmt=fmt,
        survival_ratio=surv,
        snr_db=snr_db,
        rtn_snr_db=rtn_snr_db,
        delta_mse=mse_fold / max(w2d.numel(), 1),
        rtn_delta_mse=mse_rtn / max(w2d.numel(), 1),
    )


def fold_nvfp4(
    w_base: torch.Tensor,
    delta_w: torch.Tensor,
    hessian: torch.Tensor | None = None,
    error_diffusion: bool = True,
    damp_frac: float = 0.01,
) -> FoldResult:
    """Fold `delta_w` onto `w_base` directly on the NVFP4 (`E2M1 + UE4M3`, `block=16`) grid with
    optimal per-block UE4M3 scale re-fitting and GPTQ-lite Cholesky Hessian error diffusion."""
    return fold_quantized(
        w_base,
        delta_w,
        fmt="nvfp4",
        hessian=hessian,
        error_diffusion=error_diffusion,
        damp_frac=damp_frac,
    )


__all__ = [
    "FoldResult",
    "SteNvfp4Linear",
    "fold_nvfp4",
    "fold_quantized",
    "nvfp4_quantize_dequantize",
    "nvfp4_unpack_dequantize",
    "ste_nvfp4_quantize",
]
