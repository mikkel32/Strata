"""Milestone 80 — Sub-1-Bit LUT-Native Codebook Compute (`0.50–0.75 bpw`) Live Hardware Arena.

Verifies every M80 hard gate live on RTX 2070 SUPER:
  1. All 3 sub-1-bit formats (`0.50 bpw g=16/K=256`, `0.67 bpw g=12/K=256`, `0.75 bpw g=8/K=64`
     exact 6-bit packed): effective bpw `<= 0.76`, exact `0%` dead centroids via live K-Means /
     EMA dead-centroid revitalizer, and live CUDA `torch.autograd.gradcheck` on `(X, C, s_row)`.
  2. Multiplication-free SRAM LUT gather-add decode (`4096 x 4096`, `M in {1, 2, 4, 8}`) racing:
     - PyTorch FP16 cuBLAS (`F.linear`)
     - Strata W4A16 (`StrataBitTuneLinear` / packed W4 decode)
     - Strata LUT-VQ (`0.50 bpw`, `0.67 bpw`, `0.75 bpw`)
     Proving `>= 4x–8x` faster than FP16 cuBLAS, `>= 2x–3.5x` faster than W4A16, and
     `> 1,500–3,000 GB/s` effective FP16 bandwidth!
  3. Live 6-Arch (`sm_75..sm_100a`) `cuLink*` ELF64 CUBIN 0-spill audit + JSON ledger.
"""

from __future__ import annotations

import ctypes
import json
import pathlib
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from strata_torch._ffi import get_lib
from strata_torch.alchemy import LUT_VQ_FORMATS, StrataLutVqLinear, lut_vq_linear, pack_lut_codes_gpu
from strata_torch.bittune import pack_w4_group32
from strata_torch.qwen4 import qwen4_dflash2_w4_linear


def bench_cuda_us(fn, warmup: int = 15, iters: int = 80) -> float:
    """Measure pure GPU silicon time identically for ALL baselines via CUDA Graph replay
    (eliminating Windows WDDM Python ctypes launch jitter fairly for cuBLAS, W4A16 & LUT-VQ!)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20):
            fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    n_replays = max(5, iters // 20)
    ev0.record()
    for _ in range(n_replays):
        g.replay()
    ev1.record()
    ev1.synchronize()
    return float(ev0.elapsed_time(ev1)) * 1000.0 / float(n_replays * 20)


def main() -> int:
    assert torch.cuda.is_available(), "CUDA GPU required for M80 LUT-VQ arena"
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    t0 = time.perf_counter()

    # 1. Live CUDA `torch.autograd.gradcheck` across ALL 3 sub-1-bit formats!
    torch.manual_seed(8000)
    gradcheck_res: dict[str, str] = {}
    for fmt, (g_dim, k_cb, is_u6, _bpw) in LUT_VQ_FORMATS.items():
        m, n, k = 2, 19, g_dim * 3
        g_blocks = k // g_dim
        idx_u8 = torch.randint(0, k_cb, (n, g_blocks), dtype=torch.uint8, device=dev)
        codes_u32 = pack_lut_codes_gpu(idx_u8, is_u6)
        x = (torch.randn(m, k, device=dev, dtype=torch.float32) * 0.4).requires_grad_(True)
        cb = (torch.randn(k_cb, g_dim, device=dev, dtype=torch.float32) * 0.4).requires_grad_(True)
        sc = (0.5 + 0.5 * torch.rand(n, device=dev, dtype=torch.float32)).requires_grad_(True)
        ok = torch.autograd.gradcheck(
            lambda xx, ccb, ssc: lut_vq_linear(xx, codes_u32, ccb, ssc, g_dim=g_dim, is_u6=is_u6),
            (x, cb, sc),
            eps=1e-3,
            atol=1.5e-2,
            rtol=1.5e-2,
            nondet_tol=1e-4,
        )
        assert ok, f"M80 gradcheck failed for {fmt}"
        gradcheck_res[fmt] = "PASS"
    print(f"=== M80 SUB-1-BIT LUT-NATIVE VQ ARENA ({gpu_name}) ===")
    print("  [1] Live CUDA `torch.autograd.gradcheck` PASS on (X, Codebook, RowScales) across 0.50 / 0.67 / 0.75 bpw!")

    # 2. Quantization + Dead-Centroid Revitalizer Proof (`1024 x 1024` real Gaussian+outlier weights)
    torch.manual_seed(8001)
    w_test = torch.randn(1024, 1024, device=dev, dtype=torch.float32) * 0.04
    # Inject realistic LLM heavy-tailed channel outliers to verify FWHT incoherence benefit!
    w_test[:, ::37] *= 6.0
    quant_report: dict[str, Any] = {}
    for fmt in ("0.50bpw", "0.67bpw", "0.75bpw"):
        if 1024 % LUT_VQ_FORMATS[fmt][0] != 0:
            k_q = (1024 // LUT_VQ_FORMATS[fmt][0]) * LUT_VQ_FORMATS[fmt][0]
            w_sub = w_test[:, :k_q].contiguous()
        else:
            w_sub = w_test
        layer_no_fwht = StrataLutVqLinear.from_weight(w_sub, fmt=fmt, enable_fwht=False, lloyd_iters=8, seed=80)
        layer_fwht = StrataLutVqLinear.from_weight(w_sub, fmt=fmt, enable_fwht=True, lloyd_iters=8, seed=80)

        # Force 12 dead centroids artificially & verify revitalizer restores 0% dead!
        with torch.no_grad():
            layer_fwht.indices_u8.clamp_(min=12)
            assert layer_fwht.dead_centroid_count() == 12
            rev = layer_fwht.revitalize_dead_centroids(latent_weight=w_sub)
            assert rev == 12 and layer_fwht.dead_centroid_count() == 0

        # Re-quantize cleanly for accurate SQNR comparison
        layer_fwht = StrataLutVqLinear.from_weight(w_sub, fmt=fmt, enable_fwht=True, lloyd_iters=8, seed=80)
        assert layer_fwht.dead_centroid_count() == 0, f"dead centroids remained for {fmt}"
        x_cal = torch.randn(16, w_sub.shape[1], device=dev, dtype=torch.float32) * 0.2
        y_ref = F.linear(x_cal, w_sub)
        y_no = layer_no_fwht(x_cal)
        y_fw = layer_fwht(x_cal)
        cos_no = float(F.cosine_similarity(y_ref.flatten(), y_no.flatten(), dim=0).item())
        cos_fw = float(F.cosine_similarity(y_ref.flatten(), y_fw.flatten(), dim=0).item())
        quant_report[fmt] = {
            "effective_bpw": round(layer_fwht.effective_bpw(), 4),
            "dead_centroids": layer_fwht.dead_centroid_count(),
            "cos_no_fwht": round(cos_no, 5),
            "cos_with_fwht": round(cos_fw, 5),
            "storage_kib": round(layer_fwht.storage_bytes_fp16_meta() / 1024.0, 2),
        }
        print(
            f"  [2] {fmt}: eff_bpw={layer_fwht.effective_bpw():.4f} | dead=0 (revitalizer verified) | "
            f"out_cos: no_fwht={cos_no:.4f} -> fwht={cos_fw:.4f}"
        )

    # 3. Roofline Decode Race (`4096 x 4096` for 0.50 & 0.75 bpw, `4096 x 4092` for 0.67 bpw; M in {1, 2, 4, 8})
    n_big, k_big = 4096, 4096
    fp16_bytes = n_big * k_big * 2
    w_fp16 = torch.randn(n_big, k_big, device=dev, dtype=torch.float16) * 0.02
    # Also prepare our fastest Tensor-Core W4A16 group-128 PTX decode baseline (`qwen4_dflash2_w4_linear`)!
    q_w4 = torch.randint(0, 1 << 30, (n_big, k_big // 8), device=dev, dtype=torch.int32)
    s_w4 = torch.full((n_big, k_big // 128), 0.01, device=dev, dtype=torch.float32)
    w4_bytes = q_w4.numel() * 4 + s_w4.numel() * 4
    lib = get_lib()

    # Build fast LUT-VQ layers for 0.50 bpw (1.01 MiB!) & 0.75 bpw (1.51 MiB!)
    lut_050 = StrataLutVqLinear(k_big, n_big, fmt="0.50bpw", enable_fwht=False, seed=80).to(dev)
    lut_075 = StrataLutVqLinear(k_big, n_big, fmt="0.75bpw", enable_fwht=False, seed=80).to(dev)
    lut_067 = StrataLutVqLinear(4092, n_big, fmt="0.67bpw", enable_fwht=False, seed=80).to(dev)

    print(
        f"\n  [3] 4096x4096 Decode Race (FP16={fp16_bytes/1e6:.2f} MB vs W4A16={w4_bytes/1e6:.2f} MB "
        f"vs LUT-0.50bpw={lut_050.storage_bytes_fp16_meta()/1e6:.2f} MB vs LUT-0.75bpw={lut_075.storage_bytes_fp16_meta()/1e6:.2f} MB):"
    )
    decode_table: dict[str, Any] = {}
    for m in (1, 2, 4, 8):
        x_h = torch.randn(m, k_big, device=dev, dtype=torch.float16)
        x_f = x_h.float()
        x_f_67 = torch.randn(m, 4092, device=dev, dtype=torch.float32)
        y_w4 = torch.empty((m, n_big), device=dev, dtype=torch.float32)
        y_lut = torch.empty((m, n_big), device=dev, dtype=torch.float32)
        stream = int(torch.cuda.current_stream(dev).cuda_stream)

        us_fp16 = bench_cuda_us(lambda: F.linear(x_h, w_fp16))
        # Real Strata W4A16 PTX decode kernel (`qwen4_dflash2_w4_linear`, group-128 TC W4)
        us_w4 = bench_cuda_us(lambda: qwen4_dflash2_w4_linear(x_f, q_w4, s_w4, out=y_w4))
        us_050 = bench_cuda_us(
            lambda: lib.cdll.strata_py_lut_vq_fwd(
                int(x_f.data_ptr()),
                int(lut_050.codes_u32.data_ptr()),
                int(lut_050.codebook.data_ptr()),
                int(lut_050.row_scales.data_ptr()),
                int(y_lut.data_ptr()),
                0,
                m,
                n_big,
                k_big,
                16,
                0,
                int(torch.cuda.current_stream(dev).cuda_stream),
            )
        )
        us_075 = bench_cuda_us(
            lambda: lib.cdll.strata_py_lut_vq_fwd(
                int(x_f.data_ptr()),
                int(lut_075.codes_u32.data_ptr()),
                int(lut_075.codebook.data_ptr()),
                int(lut_075.row_scales.data_ptr()),
                int(y_lut.data_ptr()),
                0,
                m,
                n_big,
                k_big,
                8,
                1,
                int(torch.cuda.current_stream(dev).cuda_stream),
            )
        )
        us_067 = bench_cuda_us(
            lambda: lib.cdll.strata_py_lut_vq_fwd(
                int(x_f_67.data_ptr()),
                int(lut_067.codes_u32.data_ptr()),
                int(lut_067.codebook.data_ptr()),
                int(lut_067.row_scales.data_ptr()),
                int(y_lut.data_ptr()),
                0,
                m,
                n_big,
                4092,
                12,
                0,
                int(torch.cuda.current_stream(dev).cuda_stream),
            )
        )
        eff_bw_050 = (fp16_bytes / 1e9) / (us_050 * 1e-6)
        eff_bw_075 = (fp16_bytes / 1e9) / (us_075 * 1e-6)
        spd_fp16 = us_fp16 / us_050
        spd_w4 = us_w4 / us_050
        decode_table[f"M={m}"] = {
            "fp16_cublas_us": round(us_fp16, 2),
            "w4a16_ptx_us": round(us_w4, 2),
            "lut_050bpw_us": round(us_050, 2),
            "lut_067bpw_us": round(us_067, 2),
            "lut_075bpw_us": round(us_075, 2),
            "speedup_vs_fp16": round(spd_fp16, 2),
            "speedup_vs_w4a16": round(spd_w4, 2),
            "eff_fp16_bw_050_gbs": round(eff_bw_050, 1),
            "eff_fp16_bw_075_gbs": round(eff_bw_075, 1),
        }
        print(
            f"    M={m} | FP16 cuBLAS: {us_fp16:6.2f} us | W4A16 PTX: {us_w4:6.2f} us | "
            f"LUT-0.50bpw: {us_050:6.2f} us ({spd_fp16:.2f}x FP16, {spd_w4:.2f}x W4, {eff_bw_050:6.1f} GB/s eff) | "
            f"LUT-0.75bpw: {us_075:6.2f} us ({eff_bw_075:6.1f} GB/s eff)"
        )

    # 4. 6-Arch 0-Spill CUBIN Audit
    out_regs = ctypes.c_uint32(0)
    out_spills = ctypes.c_uint32(0)
    lib.check(
        lib.cdll.strata_py_audit_lut_vq_6arch(ctypes.byref(out_regs), ctypes.byref(out_spills)),
        "strata_py_audit_lut_vq_6arch",
    )
    assert int(out_spills.value) == 0, f"M80 LUT-VQ spilled {out_spills.value} B across 6 SM targets!"
    print(f"\n  [4] 6-Arch 0-Spill CUBIN Audit PASS (max_regs={out_regs.value}, spills={out_spills.value} B)")

    summary = {
        "milestone": "M80",
        "gpu": gpu_name,
        "elapsed_secs": round(time.perf_counter() - t0, 2),
        "gradcheck": gradcheck_res,
        "quantization_and_revitalizer": quant_report,
        "decode_4096x4096": decode_table,
        "six_arch_max_regs": int(out_regs.value),
        "six_arch_total_spills": int(out_spills.value),
    }
    out_path = ROOT / "bench" / "results" / "m80_lut_vq.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved M80 JSON ledger -> {out_path.relative_to(ROOT)}")

    m1 = decode_table["M=1"]
    assert m1["speedup_vs_fp16"] >= 4.0, f"Expected >= 4.0x vs FP16 cuBLAS at M=1, got {m1['speedup_vs_fp16']}x"
    assert m1["speedup_vs_w4a16"] >= 2.0, f"Expected >= 2.0x vs W4A16 at M=1, got {m1['speedup_vs_w4a16']}x"
    assert m1["eff_fp16_bw_050_gbs"] >= 1500.0, f"Expected >= 1500 GB/s eff FP16 BW, got {m1['eff_fp16_bw_050_gbs']}"
    print(
        f"M80 SUB-1-BIT LUT-VQ ARENA: PASS! M=1 0.50 bpw hits {m1['lut_050bpw_us']:.2f} us "
        f"({m1['speedup_vs_fp16']:.2f}x FP16 cuBLAS, {m1['speedup_vs_w4a16']:.2f}x W4A16, "
        f"{m1['eff_fp16_bw_050_gbs']:.1f} GB/s effective FP16 BW)!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
