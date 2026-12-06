#!/usr/bin/env python3
"""Strata 8.0 — Live Linux A100/H100/L4/G4 SOTA Arena vs PyTorch Eager,
`torch.compile(mode="max-autotune")` (Triton), and Official FlashAttention-2.

Every number is measured live on real CUDA silicon via `torch.cuda.Event(enable_timing=True)`.
Zero Python loops in any PyTorch baseline. Saves `bench/results/linux_sota_arena.json`.
"""

from __future__ import annotations

import copy
import json
import pathlib
import statistics
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
RESULTS_DIR = REPO_ROOT / "bench" / "results"


def time_cuda_ms(fn, warmup: int = 5, iters: int = 15) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e))
    return float(statistics.median(samples))


def peak_delta_mib(fn) -> float:
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return max(0.0, (torch.cuda.max_memory_allocated() - base) / 1048576.0)


def try_compile(fn, mode: str = "max-autotune"):
    """Compile with TorchInductor + Triton when supported on Linux; returns None on failure."""
    try:
        import triton  # noqa: F401

        return torch.compile(fn, mode=mode)
    except Exception:
        return None


def apply_2d_rope_vec(x: torch.Tensor, coords: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    ny = coords[..., 0:1]
    nx = coords[..., 1:2]
    is_patch = (ny >= -500.0).unsqueeze(-1)
    cy, sy = (ny * inv_freq).cos().unsqueeze(-2), (ny * inv_freq).sin().unsqueeze(-2)
    cx, sx = (nx * inv_freq).cos().unsqueeze(-2), (nx * inv_freq).sin().unsqueeze(-2)
    xf = x.float()
    xy0, xy1 = xf[..., 0:half:2], xf[..., 1:half:2]
    xx0, xx1 = xf[..., half::2], xf[..., half + 1 :: 2]
    ry = torch.stack([xy0 * cy - xy1 * sy, xy0 * sy + xy1 * cy], dim=-1).flatten(-2)
    rx = torch.stack([xx0 * cx - xx1 * sx, xx0 * sx + xx1 * cx], dim=-1).flatten(-2)
    rot = torch.cat([ry, rx], dim=-1).to(x.dtype)
    return torch.where(is_patch, rot, x)


def main() -> int:
    import strata_torch

    assert torch.cuda.is_available() and strata_torch.TORCH_OPS_REGISTERED
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(dev)
    major, minor = torch.cuda.get_device_capability(dev)
    hdtype = torch.bfloat16 if major >= 8 else torch.float16
    stream = torch.cuda.current_stream(dev).cuda_stream

    has_triton = False
    triton_ver = "none"
    try:
        import triton

        has_triton = True
        triton_ver = getattr(triton, "__version__", "unknown")
    except Exception:
        pass

    has_fa2 = False
    fa2_fn = None
    try:
        from flash_attn import flash_attn_func

        has_fa2 = True
        fa2_fn = flash_attn_func
    except Exception:
        pass

    hw = strata_torch.hw_profile(force_reprobe=True)
    print(
        f"=== STRATA 8.0 LINUX SOTA ARENA ({gpu_name} | sm_{major}{minor} | {hdtype}) ===\n"
        f"  PyTorch: {torch.__version__} | Triton: {triton_ver} | Official flash_attn: {has_fa2}\n"
        f"  Probed Ceilings: TC={hw['measured_tc_tflops']:.2f} TF/s | FP32={hw['measured_fp32_tflops']:.2f} TF/s | "
        f"HBM={hw['measured_hbm_bw_gb_s']:.1f} GB/s | L2={hw.get('measured_l2_bw_gb_s', 0.0):.1f} GB/s\n",
        flush=True,
    )

    results: dict[str, Any] = {
        "gpu": gpu_name,
        "sm_arch": f"sm_{major}{minor}",
        "dtype": str(hdtype),
        "torch_version": torch.__version__,
        "triton_version": triton_ver,
        "has_flash_attn_pkg": has_fa2,
        "hw_profile": hw,
    }

    # ------------------------------------------------------------------
    # 1. Dense TC GEMM + SiLU + Split-K + SwiGLU vs cuBLAS & torch.compile(max-autotune)
    # ------------------------------------------------------------------
    cat1: dict[str, Any] = {}
    for dim in (2048, 4096):
        a = (torch.randn((dim, dim), device=dev, dtype=hdtype) * 0.04).contiguous()
        b = (torch.randn((dim, dim), device=dev, dtype=hdtype) * 0.04).contiguous()
        c_out = torch.empty((dim, dim), device=dev, dtype=torch.float32)
        flops = 2.0 * (dim**3)
        s_raw = time_cuda_ms(
            lambda: strata_torch.gemm_tc_128x128_ptrs(a.data_ptr(), b.data_ptr(), c_out.data_ptr(), dim, dim, dim, False, stream)
        )
        s_silu = time_cuda_ms(
            lambda: strata_torch.gemm_tc_128x128_ptrs(a.data_ptr(), b.data_ptr(), c_out.data_ptr(), dim, dim, dim, True, stream)
        )
        p_raw = time_cuda_ms(lambda: torch.matmul(a, b))
        p_silu = time_cuda_ms(lambda: F.silu(torch.matmul(a, b)))

        def _mm_silu(x, y):
            return F.silu(torch.matmul(x, y))

        c_silu_fn = try_compile(_mm_silu, "max-autotune")
        tc_silu = None
        if c_silu_fn is not None:
            try:
                tc_silu = time_cuda_ms(lambda: c_silu_fn(a, b), warmup=5, iters=15)
            except Exception:
                tc_silu = None
        cat1[f"gemm_{dim}"] = {
            "strata_raw_ms": round(s_raw, 4),
            "strata_raw_tflops": round(flops / (s_raw * 1e9), 2),
            "cublas_raw_ms": round(p_raw, 4),
            "cublas_raw_tflops": round(flops / (p_raw * 1e9), 2),
            "strata_silu_ms": round(s_silu, 4),
            "strata_silu_tflops": round(flops / (s_silu * 1e9), 2),
            "eager_silu_ms": round(p_silu, 4),
            "compile_max_autotune_silu_ms": round(tc_silu, 4) if tc_silu else None,
        }
        print(
            f"  [1] GEMM {dim}^3+SiLU: Strata={s_silu:.3f}ms ({flops/(s_silu*1e9):.1f} TF/s) | "
            f"Eager={p_silu:.3f}ms | torch.compile(max-autotune)={f'{tc_silu:.3f}ms' if tc_silu else 'N/A'}",
            flush=True,
        )
        del a, b, c_out

    # Skinny Split-K 64x4096x1024
    m_sk, k_sk, n_sk = 64, 4096, 1024
    a_sk = (torch.randn((m_sk, k_sk), device=dev, dtype=hdtype) * 0.05).contiguous()
    b_sk = (torch.randn((k_sk, n_sk), device=dev, dtype=hdtype) * 0.05).contiguous()
    part = torch.empty((8, m_sk, n_sk), device=dev, dtype=torch.float32)
    out_sk = torch.empty((m_sk, n_sk), device=dev, dtype=torch.float32)
    s_sk = time_cuda_ms(
        lambda: strata_torch.gemm_tc_splitk_ptrs(
            a_sk.data_ptr(), b_sk.data_ptr(), 0, 0, part.data_ptr(), out_sk.data_ptr(), m_sk, k_sk, n_sk, 4, 0, stream
        )
    )
    p_sk = time_cuda_ms(lambda: torch.matmul(a_sk, b_sk))
    c_sk_fn = try_compile(lambda x, y: torch.matmul(x, y), "max-autotune")
    tc_sk = time_cuda_ms(lambda: c_sk_fn(a_sk, b_sk)) if c_sk_fn is not None else None
    cat1["skinny_splitk_64x4096x1024"] = {
        "strata_ms": round(s_sk, 4),
        "cublas_ms": round(p_sk, 4),
        "compile_ms": round(tc_sk, 4) if tc_sk else None,
        "vs_cublas": round(p_sk / s_sk, 3),
        "vs_compile": round(tc_sk / s_sk, 3) if tc_sk else None,
    }
    print(
        f"  [1] Skinny Split-K 64x4096x1024: Strata={s_sk:.4f}ms | cuBLAS={p_sk:.4f}ms ({p_sk/s_sk:.2f}x) | "
        f"torch.compile={f'{tc_sk:.4f}ms ({tc_sk/s_sk:.2f}x)' if tc_sk else 'N/A'}",
        flush=True,
    )
    del a_sk, b_sk, part, out_sk
    results["cat1_gemm"] = cat1

    # ------------------------------------------------------------------
    # 2. Causal FlashAttention-2 TC (`B=8, T=1024, H=8, D=64 & D=128`) vs SDPA FlashAttn-2 & Official flash_attn
    # ------------------------------------------------------------------
    cat2: dict[str, Any] = {}
    for d_head in (64, 128):
        b_sz, t_sz, h_sz = 8, 1024, 8
        q = (torch.randn((b_sz, h_sz, t_sz, d_head), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
        k = (torch.randn((b_sz, h_sz, t_sz, d_head), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
        v = (torch.randn((b_sz, h_sz, t_sz, d_head), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
        do = torch.randn_like(q)

        def s_fa_fwd():
            with torch.no_grad():
                strata_torch.flash_attention_tc(q, k, v, causal=True)

        def s_fa_fb():
            q.grad = k.grad = v.grad = None
            y = strata_torch.flash_attention_tc(q, k, v, causal=True)
            y.backward(do)

        def sdpa_fwd():
            with torch.no_grad():
                F.scaled_dot_product_attention(q, k, v, is_causal=True)

        def sdpa_fb():
            q.grad = k.grad = v.grad = None
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y.backward(do)

        sf = time_cuda_ms(s_fa_fwd)
        sfb = time_cuda_ms(s_fa_fb)
        pf = time_cuda_ms(sdpa_fwd)
        pfb = time_cuda_ms(sdpa_fb)

        fa2_f, fa2_fb = None, None
        if fa2_fn is not None:
            q_f = q.detach().transpose(1, 2).contiguous().requires_grad_(True)
            k_f = k.detach().transpose(1, 2).contiguous().requires_grad_(True)
            v_f = v.detach().transpose(1, 2).contiguous().requires_grad_(True)
            do_f = do.transpose(1, 2).contiguous()
            fa2_f = time_cuda_ms(lambda: fa2_fn(q_f, k_f, v_f, causal=True))

            def _fa2_b():
                q_f.grad = k_f.grad = v_f.grad = None
                fa2_fn(q_f, k_f, v_f, causal=True).backward(do_f)

            fa2_fb = time_cuda_ms(_fa2_b)

        cat2[f"causal_D={d_head}"] = {
            "strata_fwd_ms": round(sf, 4),
            "sdpa_fa2_fwd_ms": round(pf, 4),
            "official_fa2_fwd_ms": round(fa2_f, 4) if fa2_f else None,
            "strata_fwdbwd_ms": round(sfb, 4),
            "sdpa_fa2_fwdbwd_ms": round(pfb, 4),
            "official_fa2_fwdbwd_ms": round(fa2_fb, 4) if fa2_fb else None,
            "fwd_vs_sdpa": round(pf / sf, 3),
            "fwdbwd_vs_sdpa": round(pfb / sfb, 3),
        }
        print(
            f"  [2] Causal FlashAttn D={d_head}: Strata={sf:.3f}/{sfb:.3f}ms | SDPA-FA2={pf:.3f}/{pfb:.3f}ms "
            f"({pf/sf:.2f}x/{pfb/sfb:.2f}x) | flash_attn={f'{fa2_f:.3f}/{fa2_fb:.3f}ms' if fa2_f else 'not-installed'}",
            flush=True,
        )
        del q, k, v, do
    results["cat2_flash_attn"] = cat2

    # ------------------------------------------------------------------
    # 3. 65k iBOT + 3-Iter Sinkhorn vs Eager & torch.compile(max-autotune)
    # ------------------------------------------------------------------
    n_tok, d_bot, k_proto = 1024, 256, 65536
    xs = (torch.randn((n_tok, d_bot), device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
    xt = torch.randn((n_tok, d_bot), device=dev, dtype=torch.float32) * 0.2
    ps = (torch.randn((k_proto, d_bot), device=dev, dtype=torch.float32) * 0.05).requires_grad_(True)
    pt = torch.randn((k_proto, d_bot), device=dev, dtype=torch.float32) * 0.05
    pairs = strata_torch.build_ibot_pairs(n_tok, device=dev)

    def ibot_strata():
        xs.grad = ps.grad = None
        loss = strata_torch.dinov3_proto_loss(xs, xt, ps, pt, *pairs, tau_s=0.1, tau_t=0.04, n_sinkhorn=3, chunk_size=2048, use_tc_half=True)
        loss.backward()

    def ibot_pt_core(xs_i, xt_i, ps_i, pt_i):
        xs_n = F.normalize(xs_i, p=2, dim=-1, eps=1e-6)
        ps_n = F.normalize(ps_i, p=2, dim=-1, eps=1e-6)
        with torch.no_grad():
            xt_n = F.normalize(xt_i, p=2, dim=-1, eps=1e-6)
            pt_n = F.normalize(pt_i, p=2, dim=-1, eps=1e-6)
            with torch.amp.autocast("cuda", dtype=hdtype):
                zt = (F.linear(xt_n, pt_n) / 0.04).float()
            q = torch.exp(zt - zt.amax())
            for _ in range(3):
                q = q / (q.sum(dim=0, keepdim=True).clamp_min(1e-12) * k_proto)
                q = q / (q.sum(dim=1, keepdim=True).clamp_min(1e-12) * n_tok)
            q = q * n_tok
        with torch.amp.autocast("cuda", dtype=hdtype):
            zs = (F.linear(xs_n, ps_n) / 0.1).float()
        return -(q * F.log_softmax(zs, dim=-1)).sum(dim=-1).mean()

    def ibot_eager():
        xs.grad = ps.grad = None
        ibot_pt_core(xs, xt, ps, pt).backward()

    ibot_compiled_core = try_compile(ibot_pt_core, "max-autotune")
    s_ib = time_cuda_ms(ibot_strata, warmup=3, iters=10)
    s_ib_v = peak_delta_mib(ibot_strata)
    p_ib = time_cuda_ms(ibot_eager, warmup=3, iters=10)
    p_ib_v = peak_delta_mib(ibot_eager)
    tc_ib, tc_ib_v = None, None
    if ibot_compiled_core is not None:
        try:

            def ibot_tc():
                xs.grad = ps.grad = None
                ibot_compiled_core(xs, xt, ps, pt).backward()

            tc_ib = time_cuda_ms(ibot_tc, warmup=3, iters=10)
            tc_ib_v = peak_delta_mib(ibot_tc)
        except Exception as exc:
            print(f"    (torch.compile iBOT skipped: {exc})", flush=True)
    results["cat3_ibot_65k"] = {
        "strata_ms": round(s_ib, 4),
        "strata_vram_mib": round(s_ib_v, 2),
        "eager_ms": round(p_ib, 4),
        "eager_vram_mib": round(p_ib_v, 2),
        "compile_ms": round(tc_ib, 4) if tc_ib else None,
        "compile_vram_mib": round(tc_ib_v, 2) if tc_ib_v else None,
        "vs_eager": round(p_ib / s_ib, 3),
        "vs_compile": round(tc_ib / s_ib, 3) if tc_ib else None,
        "vram_vs_eager": round(p_ib_v / max(s_ib_v, 1e-3), 3),
    }
    print(
        f"  [3] 65k iBOT+Sinkhorn: Strata={s_ib:.3f}ms ({s_ib_v:.1f} MiB) | Eager={p_ib:.3f}ms ({p_ib_v:.1f} MiB, {p_ib/s_ib:.2f}x) | "
        f"torch.compile={f'{tc_ib:.3f}ms ({tc_ib_v:.1f} MiB, {tc_ib/s_ib:.2f}x)' if tc_ib else 'N/A'}",
        flush=True,
    )
    del xs, xt, ps, pt

    # ------------------------------------------------------------------
    # 4. 512px & 1024px Gram Anchoring vs Eager & torch.compile(max-autotune)
    # ------------------------------------------------------------------
    cat4: dict[str, Any] = {}
    for label, b_sz, n_p, d_dim in [("512px_B16_N1024", 16, 1024, 768), ("1024px_B4_N4096", 4, 4096, 768)]:
        xs_g = (torch.randn((b_sz, n_p, d_dim), device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
        xg_g = torch.randn((b_sz, n_p, d_dim), device=dev, dtype=torch.float32) * 0.1

        def g_strata():
            xs_g.grad = None
            strata_torch.gram_anchoring_loss(xs_g, xg_g, clamp_pos=True).backward()

        def g_core(a_t, b_t):
            an = F.normalize(a_t, p=2, dim=-1, eps=1e-6)
            bn = F.normalize(b_t, p=2, dim=-1, eps=1e-6)
            with torch.amp.autocast("cuda", dtype=hdtype):
                gs = torch.bmm(an, an.transpose(1, 2)).float().clamp_min(0.0)
                gg = torch.bmm(bn, bn.transpose(1, 2)).float().clamp_min(0.0)
            return ((gs - gg) ** 2).mean()

        def g_eager():
            xs_g.grad = None
            g_core(xs_g, xg_g).backward()

        g_c_core = try_compile(g_core, "max-autotune")
        sg = time_cuda_ms(g_strata, warmup=3, iters=10)
        sg_v = peak_delta_mib(g_strata)
        pg = time_cuda_ms(g_eager, warmup=3, iters=10)
        pg_v = peak_delta_mib(g_eager)
        tcg, tcg_v = None, None
        if g_c_core is not None:
            try:

                def g_tc():
                    xs_g.grad = None
                    g_c_core(xs_g, xg_g).backward()

                tcg = time_cuda_ms(g_tc, warmup=3, iters=10)
                tcg_v = peak_delta_mib(g_tc)
            except Exception as exc:
                print(f"    (torch.compile Gram {label} skipped: {exc})", flush=True)
        cat4[label] = {
            "strata_ms": round(sg, 4),
            "strata_vram_mib": round(sg_v, 2),
            "eager_ms": round(pg, 4),
            "eager_vram_mib": round(pg_v, 2),
            "compile_ms": round(tcg, 4) if tcg else None,
            "compile_vram_mib": round(tcg_v, 2) if tcg_v else None,
            "vs_eager": round(pg / sg, 3),
            "vs_compile": round(tcg / sg, 3) if tcg else None,
            "vram_vs_eager": round(pg_v / max(sg_v, 1e-3), 3),
        }
        print(
            f"  [4] Gram {label}: Strata={sg:.3f}ms ({sg_v:.1f} MiB) | Eager={pg:.3f}ms ({pg_v:.1f} MiB, {pg/sg:.2f}x) | "
            f"torch.compile={f'{tcg:.3f}ms ({tcg_v:.1f} MiB, {tcg/sg:.2f}x)' if tcg else 'N/A'}",
            flush=True,
        )
        del xs_g, xg_g
    results["cat4_gram"] = cat4

    # ------------------------------------------------------------------
    # 5. ConvNeXt-V2 Stage-1 (`3L x [16, 56, 56, 128]`) vs Eager & torch.compile(max-autotune)
    # ------------------------------------------------------------------
    n_b, h_sz, w_sz, dim, depth = 16, 56, 56, 128, 3

    class PtConvNeXtBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
            self.ln = nn.LayerNorm(dim, eps=1e-6)
            self.pw1 = nn.Linear(dim, dim * 4)
            self.gg = nn.Parameter(torch.zeros((1, 1, 1, dim * 4)))
            self.gb = nn.Parameter(torch.zeros((1, 1, 1, dim * 4)))
            self.pw2 = nn.Linear(dim * 4, dim)
            self.ls = nn.Parameter(torch.full((dim,), 1e-2))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            res = x
            y = self.dw(x).permute(0, 2, 3, 1)
            y = F.gelu(self.pw1(self.ln(y)), approximate="tanh")
            gx = torch.norm(y.float(), p=2, dim=(1, 2), keepdim=True)
            nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
            y = (self.gg * (y.float() * nx) + self.gb + y.float()).to(y.dtype)
            y = (self.pw2(y) * self.ls.to(y.dtype)).permute(0, 3, 1, 2)
            return res + y

    pt_cn = nn.Sequential(*[PtConvNeXtBlock() for _ in range(depth)]).to(dev)
    st_cn = nn.ModuleList([strata_torch.StrataConvNeXtV2Block(dim, init_layerscale=1e-2) for _ in range(depth)]).to(dev)
    x_nhwc = (torch.randn((n_b, h_sz, w_sz, dim), device=dev, dtype=hdtype) * 0.2).requires_grad_(True)
    x_nchw = x_nhwc.detach().permute(0, 3, 1, 2).contiguous().requires_grad_(True)
    gy_nhwc = torch.randn_like(x_nhwc)
    gy_nchw = gy_nhwc.permute(0, 3, 1, 2).contiguous()

    def cn_strata():
        x_nhwc.grad = None
        for p in st_cn.parameters():
            p.grad = None
        y = x_nhwc
        for blk in st_cn:
            y = blk(y, use_half_tc=True)
        y.backward(gy_nhwc)

    def cn_eager():
        x_nchw.grad = None
        for p in pt_cn.parameters():
            p.grad = None
        with torch.amp.autocast("cuda", dtype=hdtype):
            y = pt_cn(x_nchw)
        y.backward(gy_nchw)

    pt_cn_compiled = try_compile(pt_cn, "max-autotune")
    s_cn = time_cuda_ms(cn_strata, warmup=3, iters=12)
    s_cn_v = peak_delta_mib(cn_strata)
    p_cn = time_cuda_ms(cn_eager, warmup=3, iters=12)
    p_cn_v = peak_delta_mib(cn_eager)
    tc_cn, tc_cn_v = None, None
    if pt_cn_compiled is not None:
        try:

            def cn_tc():
                x_nchw.grad = None
                for p in pt_cn.parameters():
                    p.grad = None
                with torch.amp.autocast("cuda", dtype=hdtype):
                    y = pt_cn_compiled(x_nchw)
                y.backward(gy_nchw)

            tc_cn = time_cuda_ms(cn_tc, warmup=3, iters=12)
            tc_cn_v = peak_delta_mib(cn_tc)
        except Exception as exc:
            print(f"    (torch.compile ConvNeXt skipped: {exc})", flush=True)
    results["cat5_convnext_v2_stage1"] = {
        "strata_ms": round(s_cn, 4),
        "strata_vram_mib": round(s_cn_v, 2),
        "eager_ms": round(p_cn, 4),
        "eager_vram_mib": round(p_cn_v, 2),
        "compile_ms": round(tc_cn, 4) if tc_cn else None,
        "compile_vram_mib": round(tc_cn_v, 2) if tc_cn_v else None,
        "vs_eager": round(p_cn / s_cn, 3),
        "vs_compile": round(tc_cn / s_cn, 3) if tc_cn else None,
        "vram_vs_eager": round(p_cn_v / max(s_cn_v, 1e-3), 3),
    }
    print(
        f"  [5] ConvNeXt-V2 Stage-1: Strata={s_cn:.3f}ms ({s_cn_v:.1f} MiB) | Eager={p_cn:.3f}ms ({p_cn_v:.1f} MiB, {p_cn/s_cn:.2f}x) | "
        f"torch.compile={f'{tc_cn:.3f}ms ({tc_cn_v:.1f} MiB, {tc_cn/s_cn:.2f}x)' if tc_cn else 'N/A'}",
        flush=True,
    )
    del pt_cn, st_cn, x_nhwc, x_nchw

    # ------------------------------------------------------------------
    # 6. Full 12L ViT-B/16 DINOv3 Multi-Crop Backbone (`B=16`, 160 crops, 11,680 tokens) vs Eager & torch.compile
    # ------------------------------------------------------------------
    b_vit = 16
    g_len, l_len = 201, 41
    n_g, n_l = b_vit * 2, b_vit * 8
    lens = [g_len] * n_g + [l_len] * n_l
    cu = [0]
    for ln in lens:
        cu.append(cu[-1] + ln)
    tot_tok = cu[-1]
    cu_t = torch.tensor(cu, dtype=torch.int32, device=dev)
    tm_f = strata_torch.build_varlen_tile_map(cu_t, 64)
    tm_b = strata_torch.build_varlen_tile_map(cu_t, 32)

    def _mk_co(seq_len: int) -> torch.Tensor:
        co = torch.full((seq_len, 2), -1000.0, device=dev, dtype=torch.float32)
        side = int(round((seq_len - 5) ** 0.5))
        py = (torch.arange(side, device=dev, dtype=torch.float32) + 0.5) / side * 2.0 - 1.0
        gy, gx = torch.meshgrid(py, py, indexing="ij")
        co[5:] = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)
        return co

    gco, lco = _mk_co(g_len), _mk_co(l_len)
    packed_co = torch.cat([gco] * n_g + [lco] * n_l, dim=0).contiguous()

    st_vit = strata_torch.StrataDINOv3Backbone(embed_dim=768, depth=12, num_heads=12).to(dev)
    st_vit.attach_half_mirrors(dev)

    class PtViTBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n1 = nn.LayerNorm(768, eps=1e-6)
            self.qkv = nn.Linear(768, 768 * 3)
            self.proj = nn.Linear(768, 768)
            self.ls1 = nn.Parameter(torch.full((768,), 1e-4))
            self.n2 = nn.LayerNorm(768, eps=1e-6)
            self.fc1 = nn.Linear(768, 3072)
            self.fc2 = nn.Linear(3072, 768)
            self.ls2 = nn.Parameter(torch.full((768,), 1e-4))

        def forward(self, x: torch.Tensor, co: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
            b, t, d = x.shape
            qkv = self.qkv(self.n1(x)).view(b, t, 3, 12, 64)
            q, k, v = qkv.unbind(dim=2)
            q = apply_2d_rope_vec(q, co, inv).transpose(1, 2)
            k = apply_2d_rope_vec(k, co, inv).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), is_causal=False).transpose(1, 2).reshape(b, t, d)
            x = x + self.ls1 * self.proj(a)
            return x + self.ls2 * self.fc2(F.gelu(self.fc1(self.n2(x)), approximate="tanh"))

    class PtViTStack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([PtViTBlock() for _ in range(12)])
            self.norm = nn.LayerNorm(768, eps=1e-6)
            self.register_buffer("inv", strata_torch.build_2d_rope_inv_freq(64, 100.0))

        def forward(self, xg: torch.Tensor, xl: torch.Tensor, cg: torch.Tensor, cl: torch.Tensor):
            for blk in self.blocks:
                xg = blk(xg, cg, self.inv)
                xl = blk(xl, cl, self.inv)
            return self.norm(xg), self.norm(xl)

    pt_vit = PtViTStack().to(dev)
    x_st = (torch.randn((tot_tok, 768), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
    gy_st = torch.randn_like(x_st)
    xg_pt = (torch.randn((n_g, g_len, 768), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
    xl_pt = (torch.randn((n_l, l_len, 768), device=dev, dtype=hdtype) * 0.1).requires_grad_(True)
    gy_g, gy_l = torch.randn_like(xg_pt), torch.randn_like(xl_pt)

    def vit_strata():
        x_st.grad = None
        for p in st_vit.parameters():
            p.grad = None
        y = st_vit.forward_tokens(x_st, cu_t, tm_f, packed_co, use_half_linear=True, bwd_tile_map=tm_b)
        y.backward(gy_st)

    def vit_eager():
        xg_pt.grad = xl_pt.grad = None
        for p in pt_vit.parameters():
            p.grad = None
        with torch.amp.autocast("cuda", dtype=hdtype):
            og, ol = pt_vit(xg_pt, xl_pt, gco.unsqueeze(0), lco.unsqueeze(0))
        torch.autograd.backward((og, ol), (gy_g, gy_l))

    pt_vit_c = try_compile(pt_vit, "max-autotune")
    s_vit = time_cuda_ms(vit_strata, warmup=3, iters=10)
    s_vit_v = peak_delta_mib(vit_strata)
    p_vit = time_cuda_ms(vit_eager, warmup=3, iters=10)
    p_vit_v = peak_delta_mib(vit_eager)
    tc_vit, tc_vit_v = None, None
    if pt_vit_c is not None:
        try:

            def vit_tc():
                xg_pt.grad = xl_pt.grad = None
                for p in pt_vit.parameters():
                    p.grad = None
                with torch.amp.autocast("cuda", dtype=hdtype):
                    og, ol = pt_vit_c(xg_pt, xl_pt, gco.unsqueeze(0), lco.unsqueeze(0))
                torch.autograd.backward((og, ol), (gy_g, gy_l))

            tc_vit = time_cuda_ms(vit_tc, warmup=3, iters=10)
            tc_vit_v = peak_delta_mib(vit_tc)
        except Exception as exc:
            print(f"    (torch.compile 12L ViT skipped: {exc})", flush=True)
    results["cat6_vit_b16_12l_b16"] = {
        "strata_ms": round(s_vit, 4),
        "strata_vram_mib": round(s_vit_v, 2),
        "eager_ms": round(p_vit, 4),
        "eager_vram_mib": round(p_vit_v, 2),
        "compile_ms": round(tc_vit, 4) if tc_vit else None,
        "compile_vram_mib": round(tc_vit_v, 2) if tc_vit_v else None,
        "vs_eager": round(p_vit / s_vit, 3),
        "vs_compile": round(tc_vit / s_vit, 3) if tc_vit else None,
        "vram_vs_eager": round(p_vit_v / max(s_vit_v, 1e-3), 3),
    }
    print(
        f"  [6] 12L ViT-B/16 (B=16, 11,680 tok): Strata={s_vit:.3f}ms ({s_vit_v:.1f} MiB) | "
        f"Eager={p_vit:.3f}ms ({p_vit_v:.1f} MiB, {p_vit/s_vit:.2f}x) | "
        f"torch.compile={f'{tc_vit:.3f}ms ({tc_vit_v:.1f} MiB, {tc_vit/s_vit:.2f}x)' if tc_vit else 'N/A'}",
        flush=True,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RESULTS_DIR / "linux_sota_arena.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
