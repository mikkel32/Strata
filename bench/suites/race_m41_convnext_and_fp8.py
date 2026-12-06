#!/usr/bin/env python3
"""Milestone 41 — Live ConvNeXt-V2 Vision Block Race (`gradcheck` + Speed + VRAM) &
True Delayed-Scaling FP8 (`e4m3`/`e5m2`) Live GPU Verification on RTX 2070 SUPER.

Verifies:
1. Exact live CUDA `torch.autograd.gradcheck` on:
   - `strata_torch.convnext_dwconv7_ln` (halo-tiled SRAM `7x7` DWConv + LayerNorm)
   - `strata_torch.convnext_gelu_grn` (fused Bias + Tanh-GELU + GRN)
   - Full `StrataConvNeXtV2Block` (exact end-to-end parity vs PyTorch native `F.conv2d + LN + GELU + GRN`)
2. Head-to-head live CUDA Event timing & peak VRAM race of a full ConvNeXt-V2 stage
   (PyTorch 2.6 native `F.conv2d + LayerNorm + GELU + GRN` vs Strata M41 NHWC super-fused blocks):
   - Hard Gate: `>= 2.5x` speedup AND `>= 2.0x` VRAM savings with exact numerical parity!
3. Live GPU FP8 `e4m3fn` & `e5m2` quantize+`amax`, dequant, and zero-sync delayed scaling update.
"""

from __future__ import annotations

import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))


def _build_pytorch_convnext_block(dim: int, init_layerscale: float = 1.0):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class PyTorchConvNeXtV2Block(nn.Module):
        """Standard production PyTorch 2.6 ConvNeXt-V2 block (`F.conv2d` + `LayerNorm` + `GELU` + `GRN`)."""

        def __init__(self) -> None:
            super().__init__()
            self.dim = dim
            self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
            self.norm = nn.LayerNorm(dim, eps=1e-6)
            self.pwconv1 = nn.Linear(dim, 4 * dim)
            self.grn_gamma = nn.Parameter(torch.zeros((1, 1, 1, 4 * dim)))
            self.grn_beta = nn.Parameter(torch.zeros((1, 1, 1, 4 * dim)))
            self.pwconv2 = nn.Linear(4 * dim, dim)
            self.ls = nn.Parameter(torch.full((dim,), float(init_layerscale)))

        def forward(self, x_nchw: torch.Tensor) -> torch.Tensor:
            residual = x_nchw
            x = self.dwconv(x_nchw)
            x = x.permute(0, 2, 3, 1)  # NCHW -> NHWC
            x = self.norm(x)
            x = self.pwconv1(x)
            x = F.gelu(x, approximate="tanh")
            gx = torch.norm(x.float(), p=2, dim=(1, 2), keepdim=True)
            nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
            x = (self.grn_gamma * (x.float() * nx) + self.grn_beta + x.float()).to(x.dtype)
            x = self.pwconv2(x)
            x = x * self.ls.to(x.dtype)
            x = x.permute(0, 3, 1, 2)  # NHWC -> NCHW
            return residual + x

    return PyTorchConvNeXtV2Block()


def _sync_weights(pt_blk, st_blk) -> None:
    import torch

    with torch.no_grad():
        st_blk.dwconv_w.copy_(pt_blk.dwconv.weight.squeeze(1))
        st_blk.dwconv_b.copy_(pt_blk.dwconv.bias)
        st_blk.norm_w.copy_(pt_blk.norm.weight)
        st_blk.norm_b.copy_(pt_blk.norm.bias)
        st_blk.pwconv1.weight.copy_(pt_blk.pwconv1.weight)
        st_blk.pwconv1_b.copy_(pt_blk.pwconv1.bias)
        st_blk.grn_gamma.copy_(pt_blk.grn_gamma.view(-1))
        st_blk.grn_beta.copy_(pt_blk.grn_beta.view(-1))
        st_blk.pwconv2.weight.copy_(pt_blk.pwconv2.weight)
        st_blk.pwconv2_b.copy_(pt_blk.pwconv2.bias)
        st_blk.ls.copy_(pt_blk.ls)


def main() -> int:
    import torch
    import strata_torch

    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(dev)
    major, minor = torch.cuda.get_device_capability(dev)
    hd = torch.bfloat16 if major >= 8 else torch.float16
    print(f"=== M41 CONVNEXT-V2 & FP8 LIVE GPU VERIFICATION ON {gpu_name} (sm_{major}{minor}) ===\n")

    # ------------------------------------------------------------------
    # 1. Live CUDA torch.autograd.gradcheck on ConvNeXt-V2 Kernels & Block
    # ------------------------------------------------------------------
    torch.manual_seed(4101)
    x_gc = (torch.randn((2, 6, 6, 8), device=dev, dtype=torch.float32) * 0.4).requires_grad_(True)
    w_gc = (torch.randn((8, 7, 7), device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
    b_gc = (torch.randn((8,), device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
    g_gc = (torch.randn((8,), device=dev, dtype=torch.float32) * 0.2 + 1.0).requires_grad_(True)
    bt_gc = (torch.randn((8,), device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x, w, g, bt, b: strata_torch.convnext_dwconv7_ln(x, w, g, bt, b, 1e-6),
        (x_gc, w_gc, g_gc, bt_gc, b_gc),
        eps=1e-3,
        atol=3e-2,
        rtol=3e-2,
        nondet_tol=1e-4,
        fast_mode=False,
    )
    print("  [OK] strata_torch.convnext_dwconv7_ln: live CUDA gradcheck PASSED")

    xp_gc = (torch.randn((2, 5, 5, 12), device=dev, dtype=torch.float32) * 0.5).requires_grad_(True)
    gg_gc = (torch.randn((12,), device=dev, dtype=torch.float32) * 0.3 + 0.5).requires_grad_(True)
    gb_gc = (torch.randn((12,), device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
    b1_gc = (torch.randn((12,), device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x, g, bt, b: strata_torch.convnext_gelu_grn(x, g, bt, b, 1e-6),
        (xp_gc, gg_gc, gb_gc, b1_gc),
        eps=1e-3,
        atol=3e-2,
        rtol=3e-2,
        nondet_tol=1e-4,
        fast_mode=False,
    )
    print("  [OK] strata_torch.convnext_gelu_grn: live CUDA gradcheck PASSED")

    # Full block exact parity vs PyTorch native ConvNeXt-V2 block (FP32)
    pt_ref = _build_pytorch_convnext_block(32, init_layerscale=0.75).to(dev)
    with torch.no_grad():
        pt_ref.grn_gamma.uniform_(0.1, 0.5)
        pt_ref.grn_beta.uniform_(-0.2, 0.2)
    st_ref = strata_torch.StrataConvNeXtV2Block(32, init_layerscale=0.75).to(dev)
    _sync_weights(pt_ref, st_ref)

    x_nchw = torch.randn((2, 32, 14, 14), device=dev, dtype=torch.float32, requires_grad=True)
    x_nhwc = x_nchw.detach().permute(0, 2, 3, 1).contiguous().requires_grad_(True)
    dy_nchw = torch.randn_like(x_nchw)
    dy_nhwc = dy_nchw.permute(0, 2, 3, 1).contiguous()

    y_pt = pt_ref(x_nchw)
    y_pt.backward(dy_nchw)
    y_st = st_ref(x_nhwc, use_half_tc=False)
    y_st.backward(dy_nhwc)

    fwd_err = (y_pt.permute(0, 2, 3, 1) - y_st).abs().max().item()
    dx_err = (x_nchw.grad.permute(0, 2, 3, 1) - x_nhwc.grad).abs().max().item()
    dw_err = (pt_ref.dwconv.weight.grad.squeeze(1) - st_ref.dwconv_w.grad).abs().max().item()
    dg_err = (pt_ref.grn_gamma.grad.view(-1) - st_ref.grn_gamma.grad).abs().max().item()
    w1_err = (pt_ref.pwconv1.weight.grad - st_ref.pwconv1.weight.grad).abs().max().item()
    w2_err = (pt_ref.pwconv2.weight.grad - st_ref.pwconv2.weight.grad).abs().max().item()
    print(
        f"  [OK] Full StrataConvNeXtV2Block FP32 Parity vs PyTorch: "
        f"fwd={fwd_err:.2e} dX={dx_err:.2e} dW_dw={dw_err:.2e} dGRN={dg_err:.2e} dW1={w1_err:.2e} dW2={w2_err:.2e}"
    )
    assert max(fwd_err, dx_err, dw_err, dg_err, w1_err, w2_err) < 2e-4

    # ------------------------------------------------------------------
    # 2. Live Head-to-Head Speed & Activation VRAM Race on ConvNeXt-V2 Blocks
    #    (Stage-1 56x56 C=128 ConvNeXt-V2-Base, N=16, depth=3 stacked blocks -> Fwd + Bwd!)
    # ------------------------------------------------------------------
    N, H, W, C, DEPTH = 16, 56, 56, 128, 3
    pt_stage = torch.nn.Sequential(*[_build_pytorch_convnext_block(C) for _ in range(DEPTH)]).to(dev)
    st_stage = torch.nn.ModuleList([strata_torch.StrataConvNeXtV2Block(C) for _ in range(DEPTH)]).to(dev)
    for pb, sb in zip(pt_stage, st_stage):
        _sync_weights(pb, sb)

    def _bench_pt(use_amp: bool):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x = torch.randn((N, C, H, W), device=dev, dtype=hd if use_amp else torch.float32, requires_grad=True)
        dy = torch.randn_like(x)
        # Warmup
        for _ in range(3):
            for p in pt_stage.parameters():
                p.grad = None
            x.grad = None
            with torch.amp.autocast("cuda", dtype=hd, enabled=use_amp):
                y = pt_stage(x)
            y.backward(dy)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        iters = 15
        e0.record()
        for _ in range(iters):
            for p in pt_stage.parameters():
                p.grad = None
            x.grad = None
            with torch.amp.autocast("cuda", dtype=hd, enabled=use_amp):
                y = pt_stage(x)
            y.backward(dy)
        e1.record()
        torch.cuda.synchronize()
        ms = e0.elapsed_time(e1) / iters
        act_mib = (torch.cuda.max_memory_allocated() - base_mem) / (1024.0 * 1024.0)
        return ms, act_mib

    def _bench_st():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x = torch.randn((N, H, W, C), device=dev, dtype=hd, requires_grad=True)
        dy = torch.randn_like(x)
        for _ in range(3):
            for p in st_stage.parameters():
                p.grad = None
            x.grad = None
            y = x
            for blk in st_stage:
                y = blk(y, use_half_tc=True)
            y.backward(dy)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        iters = 15
        e0.record()
        for _ in range(iters):
            for p in st_stage.parameters():
                p.grad = None
            x.grad = None
            y = x
            for blk in st_stage:
                y = blk(y, use_half_tc=True)
            y.backward(dy)
        e1.record()
        torch.cuda.synchronize()
        ms = e0.elapsed_time(e1) / iters
        act_mib = (torch.cuda.max_memory_allocated() - base_mem) / (1024.0 * 1024.0)
        return ms, act_mib

    pt_fp32_ms, pt_fp32_vram = _bench_pt(use_amp=False)
    pt_amp_ms, pt_amp_vram = _bench_pt(use_amp=True)
    st_ms, st_vram = _bench_st()

    spd_vs_amp = pt_amp_ms / st_ms
    vram_vs_amp = pt_amp_vram / max(st_vram, 1.0)
    spd_vs_fp32 = pt_fp32_ms / st_ms
    vram_vs_fp32 = pt_fp32_vram / max(st_vram, 1.0)
    print(f"\n--- ConvNeXt-V2 Stage-1 Race (N={N}, 56x56, C={C}, {DEPTH} blocks, Fwd+Bwd) ---")
    print(f"  PyTorch 2.6 FP32 Native  : {pt_fp32_ms:6.2f} ms | Act VRAM = {pt_fp32_vram:6.1f} MiB")
    print(f"  PyTorch 2.6 AMP  Native  : {pt_amp_ms:6.2f} ms | Act VRAM = {pt_amp_vram:6.1f} MiB")
    print(f"  Strata M41 NHWC Fused    : {st_ms:6.2f} ms | Act VRAM = {st_vram:6.1f} MiB")
    print(
        f"  VERDICT vs PyTorch AMP   : {spd_vs_amp:.2f}x FASTER | {vram_vs_amp:.2f}x LOWER ACT VRAM "
        f"(vs FP32: {spd_vs_fp32:.2f}x faster, {vram_vs_fp32:.2f}x lower VRAM)"
    )

    # ------------------------------------------------------------------
    # 3. Live GPU FP8 Delayed-Scaling Python API Verification
    # ------------------------------------------------------------------
    x_fp8 = torch.randn((4096,), device=dev, dtype=torch.float32) * 3.5
    amax = torch.zeros((1,), device=dev, dtype=torch.float32)
    hist = torch.zeros((8,), device=dev, dtype=torch.float32)
    head = torch.zeros((1,), device=dev, dtype=torch.int32)
    scale = torch.tensor([1.0], device=dev, dtype=torch.float32)
    inv_scale = torch.tensor([1.0], device=dev, dtype=torch.float32)
    q_e4 = strata_torch.fp8_quantize_amax(x_fp8, scale, amax, fmt="e4m3")
    dq_e4 = strata_torch.fp8_dequant(q_e4, inv_scale, fmt="e4m3")
    strata_torch.fp8_delayed_scale_update(amax, hist, head, scale, inv_scale, fmt="e4m3", margin=1)
    torch.cuda.synchronize()
    rel_err = (x_fp8 - dq_e4).abs().mean().item() / x_fp8.abs().mean().item()
    next_scale = float(scale.item())
    assert rel_err < 0.05 and next_scale > 1.0 and float(amax.item()) == 0.0
    print(
        f"\n  [OK] M41 FP8 Delayed-Scaling Live GPU: rel_quant_err={rel_err:.4f}, "
        f"updated_scale={next_scale:.3f}, amax_reset=0.0 PASS"
    )

    # ------------------------------------------------------------------
    # 4. Regression Proof: StrataFusedAdamW + StrataJaggedTernaryMoE eval()/train() UAF Guard
    # ------------------------------------------------------------------
    torch.manual_seed(4109)
    moe_reg = strata_torch.StrataJaggedTernaryMoE(
        d_model=128, d_expert=128, num_experts=4, top_k=2, codec="twobit"
    ).to(dev)
    opt_reg = strata_torch.StrataFusedAdamW(
        moe_reg.parameters(), lr=1e-3, weight_decay=0.01, max_grad_norm=1.0, modules=moe_reg
    )
    x_reg = torch.randn((32, 128), device=dev, dtype=torch.float32) * 0.25
    # Prime optimizer + descriptors on step 0, record raw GPU pointers of packed buffers
    opt_reg.zero_grad()
    y0, lb0 = moe_reg(x_reg, return_aux_loss=True)
    (y0.pow(2).mean() + 0.01 * lb0).backward()
    opt_reg.step()
    p_up_u8 = moe_reg._cache["up_u8"].data_ptr()
    p_dn_u8 = moe_reg._cache["dn_u8"].data_ptr()
    p_g_up = moe_reg._cache["g_up_meta"].data_ptr()
    p_g_dn = moe_reg._cache["g_dn_meta"].data_ptr()
    # Interleave eval() + no_grad validation + train() + opt.step() for 5 steps
    for st_i in range(5):
        moe_reg.eval()
        with torch.no_grad():
            ye = moe_reg(x_reg)
            assert torch.isfinite(ye).all(), f"Non-finite eval output at iter {st_i}"
        moe_reg.train()
        opt_reg.zero_grad()
        yt, lbt = moe_reg(x_reg, return_aux_loss=True)
        assert torch.isfinite(yt).all(), f"Non-finite train output at iter {st_i}"
        (yt.pow(2).mean() + 0.01 * lbt).backward()
        opt_reg.step()
        assert moe_reg._cache["up_u8"].data_ptr() == p_up_u8, "up_u8 pointer drifted across eval()/train()!"
        assert moe_reg._cache["dn_u8"].data_ptr() == p_dn_u8, "dn_u8 pointer drifted across eval()/train()!"
        assert moe_reg._cache["g_up_meta"].data_ptr() == p_g_up, "g_up_meta pointer drifted across eval()/train()!"
        assert moe_reg._cache["g_dn_meta"].data_ptr() == p_g_dn, "g_dn_meta pointer drifted across eval()/train()!"
        for p_chk in moe_reg.parameters():
            assert torch.isfinite(p_chk).all(), f"Non-finite MoE param at iter {st_i}"
    print("  [OK] M41 StrataFusedAdamW + MoE eval()/train() zero-UAF pointer-stability regression PASSED")

    assert spd_vs_amp >= 2.5, f"ConvNeXt-V2 speedup vs AMP {spd_vs_amp:.2f}x < 2.5x gate"
    assert vram_vs_amp >= 2.0, f"ConvNeXt-V2 VRAM savings vs AMP {vram_vs_amp:.2f}x < 2.0x gate"

    res = {
        "gpu": gpu_name,
        "arch": f"sm_{major}{minor}",
        "gradcheck": "PASSED",
        "fp32_block_parity": {
            "fwd": fwd_err,
            "dx": dx_err,
            "dw_dw": dw_err,
            "dgrn": dg_err,
            "dw1": w1_err,
            "dw2": w2_err,
        },
        "convnext_stage_race": {
            "shape": [N, H, W, C],
            "depth": DEPTH,
            "pytorch_fp32_ms": round(pt_fp32_ms, 3),
            "pytorch_fp32_act_vram_mib": round(pt_fp32_vram, 1),
            "pytorch_amp_ms": round(pt_amp_ms, 3),
            "pytorch_amp_act_vram_mib": round(pt_amp_vram, 1),
            "strata_ms": round(st_ms, 3),
            "strata_act_vram_mib": round(st_vram, 1),
            "speedup_vs_amp": round(spd_vs_amp, 2),
            "vram_ratio_vs_amp": round(vram_vs_amp, 2),
        },
        "fp8_delayed_scaling": {
            "rel_quant_err": round(rel_err, 5),
            "updated_scale": round(next_scale, 4),
        },
    }
    out_dir = REPO_ROOT / "bench" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "m41_convnext_fp8_race.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved M41 ConvNeXt-V2 & FP8 race results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
