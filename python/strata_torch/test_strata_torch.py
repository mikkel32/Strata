#!/usr/bin/env python3
"""Milestone 19 Live GPU Proof Suite for `strata_torch` (`strata-py` zero-copy C-ABI & PyTorch custom_op).

Runs live on any CUDA GPU via pure Python `ctypes` + `numpy` (zero extra Python build tools),
and additionally verifies `torch.library.custom_op` + `@register_fake` + `@register_autograd`
when PyTorch with CUDA is installed.
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

# Allow running directly as `python python/strata_torch/test_strata_torch.py`
_PY_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

import strata_torch  # noqa: E402
from strata_torch import (  # noqa: E402
    CudaBuffer,
    compile as strata_compile,
    f32_to_half_ptrs,
    flash_attn_bwd_ptrs,
    flash_attn_fwd_ptrs,
    get_lib,
    jagged_t158_moe_fwd_ptrs,
    pack_t158_ptrs,
    t158_linear_bwd_ptrs,
    t158_linear_fwd_ptrs,
)


def _quantize_trits_np(w: np.ndarray) -> np.ndarray:
    out = np.zeros_like(w, dtype=np.float32)
    out[w >= 0.5] = 1.0
    out[w <= -0.5] = -1.0
    return out


def test_ctypes_t158_linear_fwd_bwd() -> None:
    rng = np.random.default_rng(1901)
    m, k, n = 32, 64, 64
    x = rng.uniform(-0.75, 0.75, size=(m, k)).astype(np.float32)
    w_master = rng.uniform(-1.0, 1.0, size=(k, n)).astype(np.float32)
    dout = rng.uniform(-0.5, 0.5, size=(m, n)).astype(np.float32)

    d_x = CudaBuffer.from_numpy(x)
    d_x_half = CudaBuffer(m * k * 2)
    d_w = CudaBuffer.from_numpy(w_master)
    d_w_u8 = CudaBuffer((k * n + 3) // 4)
    d_w_ste = CudaBuffer(k * n * 4)
    d_out = CudaBuffer(m * n * 4)
    d_dout = CudaBuffer.from_numpy(dout)
    d_dx = CudaBuffer(m * k * 4)
    d_dw = CudaBuffer(k * n * 4)

    f32_to_half_ptrs(d_x.ptr, d_x_half.ptr, m * k)
    pack_t158_ptrs(d_w.ptr, d_w_u8.ptr, d_w_ste.ptr, k * n)
    t158_linear_fwd_ptrs(d_x_half.ptr, d_w_u8.ptr, d_out.ptr, m, k, n)
    t158_linear_bwd_ptrs(d_dout.ptr, d_x.ptr, d_w_ste.ptr, d_dx.ptr, d_dw.ptr, m, k, n)
    get_lib().check(get_lib().cdll.strata_py_sync(), "sync")

    got_out = d_out.to_numpy((m, n), np.float32)
    got_dx = d_dx.to_numpy((m, k), np.float32)
    got_dw = d_dw.to_numpy((k, n), np.float32)

    w_q = _quantize_trits_np(w_master)
    ref_out = x @ w_q
    ref_dx = dout @ w_q.T
    ref_dw = x.T @ dout

    err_fwd = float(np.max(np.abs(got_out - ref_out)))
    err_dx = float(np.max(np.abs(got_dx - ref_dx)))
    err_dw = float(np.max(np.abs(got_dw - ref_dw)))
    print(
        f"  [M19 Python ctypes t158_linear 32x64x64] fwd_err={err_fwd:.2e} dx_err={err_dx:.2e} dw_err={err_dw:.2e}",
        flush=True,
    )
    assert err_fwd <= 1e-2, f"t158_linear fwd mismatch: {err_fwd}"
    assert err_dx <= 1e-4, f"t158_linear dX mismatch: {err_dx}"
    assert err_dw <= 1e-4, f"t158_linear dW mismatch: {err_dw}"


def test_ctypes_jagged_t158_moe() -> None:
    rng = np.random.default_rng(1902)
    counts = [16, 8, 0, 24]
    offsets = np.zeros(len(counts) + 1, dtype=np.uint32)
    offsets[1:] = np.cumsum(counts, dtype=np.uint32)
    total_routed = int(offsets[-1])
    d_in, d_out = 64, 64
    num_experts = len(counts)

    x = rng.uniform(-0.6, 0.6, size=(total_routed, d_in)).astype(np.float32)
    w_master = rng.uniform(-1.0, 1.0, size=(num_experts, d_in, d_out)).astype(np.float32)

    d_x = CudaBuffer.from_numpy(x)
    d_x_half = CudaBuffer(total_routed * d_in * 2)
    d_off = CudaBuffer.from_numpy(offsets)
    d_w = CudaBuffer.from_numpy(w_master)
    d_w_u8 = CudaBuffer((num_experts * d_in * d_out + 3) // 4)
    d_w_ste = CudaBuffer(num_experts * d_in * d_out * 4)
    d_out_buf = CudaBuffer(total_routed * d_out * 4)

    f32_to_half_ptrs(d_x.ptr, d_x_half.ptr, total_routed * d_in)
    pack_t158_ptrs(d_w.ptr, d_w_u8.ptr, d_w_ste.ptr, num_experts * d_in * d_out)
    jagged_t158_moe_fwd_ptrs(
        d_x_half.ptr,
        d_off.ptr,
        d_w_u8.ptr,
        d_out_buf.ptr,
        total_routed,
        d_in,
        d_out,
        max(counts),
        num_experts,
    )
    get_lib().check(get_lib().cdll.strata_py_sync(), "sync")
    got = d_out_buf.to_numpy((total_routed, d_out), np.float32)

    w_q = _quantize_trits_np(w_master)
    ref = np.zeros((total_routed, d_out), dtype=np.float32)
    for e in range(num_experts):
        s0, s1 = int(offsets[e]), int(offsets[e + 1])
        if s1 > s0:
            ref[s0:s1] = x[s0:s1] @ w_q[e]

    err = float(np.max(np.abs(got - ref)))
    print(f"  [M19 Python ctypes jagged_t158_moe E=4 D=64->64] max_err={err:.2e}", flush=True)
    assert err <= 1e-2, f"jagged_t158_moe mismatch: {err}"


def test_ctypes_flash_attention_fwd_bwd() -> None:
    rng = np.random.default_rng(1903)
    b, t, h, d = 2, 32, 2, 32
    scale = 1.0 / math.sqrt(d)
    # FlashAttention-2 native layout: [B, T, H, D]
    q = rng.uniform(-0.5, 0.5, size=(b, t, h, d)).astype(np.float32)
    k = rng.uniform(-0.5, 0.5, size=(b, t, h, d)).astype(np.float32)
    v = rng.uniform(-0.5, 0.5, size=(b, t, h, d)).astype(np.float32)
    dout = rng.uniform(-0.5, 0.5, size=(b, t, h, d)).astype(np.float32)

    dq_b = CudaBuffer.from_numpy(q)
    dk_b = CudaBuffer.from_numpy(k)
    dv_b = CudaBuffer.from_numpy(v)
    dout_b = CudaBuffer.from_numpy(dout)
    d_out = CudaBuffer(q.nbytes)
    d_lse = CudaBuffer(b * h * t * 4)
    d_dq = CudaBuffer(q.nbytes)
    d_dk = CudaBuffer(k.nbytes)
    d_dv = CudaBuffer(v.nbytes)

    flash_attn_fwd_ptrs(dq_b.ptr, dk_b.ptr, dv_b.ptr, d_out.ptr, d_lse.ptr, b, t, h, d, scale)
    flash_attn_bwd_ptrs(
        dq_b.ptr,
        dk_b.ptr,
        dv_b.ptr,
        d_out.ptr,
        dout_b.ptr,
        d_lse.ptr,
        d_dq.ptr,
        d_dk.ptr,
        d_dv.ptr,
        b,
        t,
        h,
        d,
        scale,
    )
    get_lib().check(get_lib().cdll.strata_py_sync(), "sync")

    got_o = d_out.to_numpy((b, t, h, d), np.float32)
    got_dq = d_dq.to_numpy((b, t, h, d), np.float32)
    got_dk = d_dk.to_numpy((b, t, h, d), np.float32)
    got_dv = d_dv.to_numpy((b, t, h, d), np.float32)

    # Exact causal FlashAttention reference in float64 on [B, T, H, D]
    mask = np.triu(np.full((t, t), -1e30, dtype=np.float64), k=1)
    scores = np.einsum("bthd,bshd->bhts", q.astype(np.float64), k.astype(np.float64)) * scale + mask
    scores -= scores.max(axis=-1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=-1, keepdims=True)
    ref_o = np.einsum("bhts,bshd->bthd", p, v.astype(np.float64))
    ref_dv = np.einsum("bhts,bthd->bshd", p, dout.astype(np.float64))
    dp = np.einsum("bthd,bshd->bhts", dout.astype(np.float64), v.astype(np.float64))
    d_row = np.sum(dout.astype(np.float64) * ref_o, axis=-1, keepdims=True)  # [B, T, H, 1]
    d_row_bht = np.transpose(d_row, (0, 2, 1, 3))  # [B, H, T, 1]
    ds = p * (dp - d_row_bht) * scale
    ref_dq = np.einsum("bhts,bshd->bthd", ds, k.astype(np.float64))
    ref_dk = np.einsum("bhts,bthd->bshd", ds, q.astype(np.float64))

    err_o = float(np.max(np.abs(got_o - ref_o)))
    err_dq = float(np.max(np.abs(got_dq - ref_dq)))
    err_dk = float(np.max(np.abs(got_dk - ref_dk)))
    err_dv = float(np.max(np.abs(got_dv - ref_dv)))
    print(
        f"  [M19 Python ctypes FlashAttn-2 B=2 T=32 H=2 D=32] "
        f"out={err_o:.2e} dQ={err_dq:.2e} dK={err_dk:.2e} dV={err_dv:.2e}",
        flush=True,
    )
    assert err_o <= 1e-4 and err_dq <= 1e-4 and err_dk <= 1e-4 and err_dv <= 1e-4


def test_ctypes_compile_arbitrary_str() -> None:
    src = """
fn fused_mlp(
    x_hbm: Tensor<f32, [8, 16], HBM>,
    w_hbm: Tensor<f32, [16, 16], HBM>,
    bias_hbm: Tensor<f32, [8, 16], HBM>,
) -> Tensor<f32, [8, 16], HBM> {
    let x = load_reg(load_sram(x_hbm));
    let w = load_reg(load_sram(w_hbm));
    let b = load_reg(load_sram(bias_hbm));
    let y = silu(add(matmul(x, w), b));
    return store_hbm(store_sram(y));
}
"""
    mod = strata_compile(src)
    rng = np.random.default_rng(1904)
    x = rng.uniform(-0.5, 0.5, size=(8, 16)).astype(np.float32)
    w = rng.uniform(-0.5, 0.5, size=(16, 16)).astype(np.float32)
    b = rng.uniform(-0.2, 0.2, size=(8, 16)).astype(np.float32)

    dx = CudaBuffer.from_numpy(x)
    dw = CudaBuffer.from_numpy(w)
    db = CudaBuffer.from_numpy(b)
    dout = CudaBuffer(x.nbytes)
    mod.run_f32_ptrs(
        "fused_mlp",
        [(dx.ptr, (8, 16)), (dw.ptr, (16, 16)), (db.ptr, (8, 16))],
        dout.ptr,
        8 * 16,
    )
    get_lib().check(get_lib().cdll.strata_py_sync(), "sync")
    got = dout.to_numpy((8, 16), np.float32)
    z = x @ w + b
    ref = z / (1.0 + np.exp(-z))
    err = float(np.max(np.abs(got - ref)))
    print(f"  [M19 Python ctypes compile(.str) fused_mlp] max_err={err:.2e}", flush=True)
    assert err <= 1e-5, f"compiled .str mismatch: {err}"
    mod.close()


def test_optional_pytorch_custom_ops() -> None:
    if not strata_torch.TORCH_OPS_REGISTERED:
        print("  [M19 PyTorch] torch not installed locally; ctypes GPU zero-copy verified.", flush=True)
        return
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        print("  [M19 PyTorch] CUDA unavailable in torch; skipping torch CUDA check.", flush=True)
        return
    torch.manual_seed(2026)

    # 1. Exact STE t1.58 linear autograd parity vs PyTorch reference!
    x = torch.randn(32, 64, device="cuda", requires_grad=True)
    w = torch.randn(64, 64, device="cuda", requires_grad=True)
    y = torch.ops.strata.t158_linear(x, w)
    g_out = torch.randn_like(y)
    y.backward(g_out)
    assert x.grad is not None and w.grad is not None
    w_q = torch.where(w.detach() >= 0.5, 1.0, torch.where(w.detach() <= -0.5, -1.0, 0.0))
    ref_dx = g_out @ w_q.t()
    ref_dw = x.detach().t() @ g_out
    dx_err = float((x.grad - ref_dx).abs().max().item())
    dw_err = float((w.grad - ref_dw).abs().max().item())
    assert dx_err <= 1e-4 and dw_err <= 1e-4, f"PyTorch t158_linear grad mismatch: dx={dx_err}, dw={dw_err}"

    # 2. Exact PyTorch F.scaled_dot_product_attention (causal) autograd parity!
    q = (torch.randn(2, 16, 2, 16, device="cuda") * 0.3).detach().requires_grad_(True)
    k = (torch.randn(2, 16, 2, 16, device="cuda") * 0.3).detach().requires_grad_(True)
    v = (torch.randn(2, 16, 2, 16, device="cuda") * 0.3).detach().requires_grad_(True)
    scale = 1.0 / math.sqrt(16)
    o = torch.ops.strata.flash_attention(q, k, v, scale)
    go = torch.randn_like(o)
    o.backward(go)
    assert q.grad is not None and k.grad is not None and v.grad is not None

    q_ref = q.detach().transpose(1, 2).contiguous().requires_grad_(True)
    k_ref = k.detach().transpose(1, 2).contiguous().requires_grad_(True)
    v_ref = v.detach().transpose(1, 2).contiguous().requires_grad_(True)
    o_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=True, scale=scale).transpose(1, 2)
    o_ref.backward(go)
    fa_o_err = float((o.detach() - o_ref.detach()).abs().max().item())
    fa_dq_err = float((q.grad - q_ref.grad.transpose(1, 2)).abs().max().item())
    fa_dk_err = float((k.grad - k_ref.grad.transpose(1, 2)).abs().max().item())
    fa_dv_err = float((v.grad - v_ref.grad.transpose(1, 2)).abs().max().item())
    assert max(fa_o_err, fa_dq_err, fa_dk_err, fa_dv_err) <= 1e-4, (
        f"PyTorch SDPA parity failed: o={fa_o_err}, dq={fa_dq_err}, dk={fa_dk_err}, dv={fa_dv_err}"
    )

    # 3. Real `torch.autograd.gradcheck` finite-difference Jacobian proof on `strata::flash_attention`!
    qg = (torch.randn(1, 6, 1, 8, device="cuda", dtype=torch.float32) * 0.4).detach().requires_grad_(True)
    kg = (torch.randn(1, 6, 1, 8, device="cuda", dtype=torch.float32) * 0.4).detach().requires_grad_(True)
    vg = (torch.randn(1, 6, 1, 8, device="cuda", dtype=torch.float32) * 0.4).detach().requires_grad_(True)
    gc_ok = torch.autograd.gradcheck(
        lambda a, b, c: torch.ops.strata.flash_attention(a, b, c, 1.0 / math.sqrt(8)),
        (qg, kg, vg),
        eps=1e-3,
        atol=2e-2,
        rtol=1e-2,
        nondet_tol=1e-4,
        check_undefined_grad=False,
    )
    assert gc_ok, "torch.autograd.gradcheck failed for strata::flash_attention"

    print(
        f"  [M19/M26 PyTorch torch.library.custom_op + gradcheck] PASSED live on CUDA! "
        f"(t158 dx={dx_err:.2e} dw={dw_err:.2e} | SDPA o={fa_o_err:.2e} dq={fa_dq_err:.2e} dk={fa_dk_err:.2e} dv={fa_dv_err:.2e} | gradcheck=OK)",
        flush=True,
    )


def main() -> int:
    lib = get_lib()
    print(f"=== M19 strata_torch Zero-Copy Bridge Test ({lib.device_info()}) ===", flush=True)
    test_ctypes_t158_linear_fwd_bwd()
    test_ctypes_jagged_t158_moe()
    test_ctypes_flash_attention_fwd_bwd()
    test_ctypes_compile_arbitrary_str()
    test_optional_pytorch_custom_ops()
    print("ALL M19 STRATA_TORCH TESTS PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
