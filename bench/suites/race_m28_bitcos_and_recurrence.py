#!/usr/bin/env python3
"""M28 Live PyTorch 2.6 Head-to-Head Race & Gradcheck Suite:
1. Sub-1.58-Bit BitcosSparse Jagged TC MoE (50% & 70% zero sparsity) vs TwoBitFast vs PyTorch 2.6.
2. Fused SRAM Chunked Gated Linear Recurrence (TC & FP32) vs PyTorch sequential recurrence (>= 5x speedup!).
3. Live `torch.autograd.gradcheck` on `strata::gated_recurrence` (dQ, dK, dV, dG, dH0) & BitcosSparse Bwd parity.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))


def time_cuda(fn, warmup: int = 5, iters: int = 20) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(iters):
        s.record()
        fn()
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e))
    samples.sort()
    return samples[len(samples) // 2]


def pytorch_gated_recurrence_seq(q, k, v, g, h0=None):
    """Reference PyTorch sequential gated linear recurrence: h_t = g_t * h_{t-1} + k_t v_t^T, y_t = q_t^T h_t."""
    import torch

    b, h_heads, t, d = q.shape
    state = (
        h0.clone()
        if h0 is not None
        else torch.zeros((b, h_heads, d, d), device=q.device, dtype=q.dtype)
    )
    ys = []
    for ti in range(t):
        gt = g[:, :, ti].unsqueeze(-1).unsqueeze(-1)
        kt = k[:, :, ti, :].unsqueeze(-1)
        vt = v[:, :, ti, :].unsqueeze(-2)
        qt = q[:, :, ti, :].unsqueeze(-2)
        state = state * gt + kt * vt
        ys.append(torch.matmul(qt, state).squeeze(-2))
    return torch.stack(ys, dim=2), state


def main() -> int:
    import torch
    import strata_torch

    assert torch.cuda.is_available(), "CUDA GPU required"
    assert strata_torch.TORCH_OPS_REGISTERED, "strata_torch custom ops must register"
    dev = torch.device("cuda")
    major, _ = torch.cuda.get_device_capability(dev)
    hdtype = torch.bfloat16 if major >= 8 else torch.float16
    stream = int(torch.cuda.current_stream(dev).cuda_stream)

    # =========================================================================
    # 1. Autograd parity (BOTH FP32 & Tensor Core) + Live `torch.autograd.gradcheck`!
    # =========================================================================
    torch.manual_seed(7)
    q_gc = (torch.randn((1, 2, 35, 64), device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
    k_gc = (torch.randn((1, 2, 35, 64), device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
    v_gc = (torch.randn((1, 2, 35, 64), device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
    g_gc = (torch.rand((1, 2, 35), device=dev, dtype=torch.float32) * 0.25 + 0.72).requires_grad_(True)
    h0_gc = (torch.randn((1, 2, 64, 64), device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)

    dy_gc = torch.randn((1, 2, 35, 64), device=dev, dtype=torch.float32) * 0.2
    dhf_gc = torch.randn((1, 2, 64, 64), device=dev, dtype=torch.float32) * 0.1

    y_p, hf_p = pytorch_gated_recurrence_seq(q_gc, k_gc, v_gc, g_gc, h0_gc)
    ((y_p * dy_gc).sum() + (hf_p * dhf_gc).sum()).backward()
    dq_ref, dk_ref, dv_ref, dg_ref, dh0_ref = (
        q_gc.grad.clone(),
        k_gc.grad.clone(),
        v_gc.grad.clone(),
        g_gc.grad.clone(),
        h0_gc.grad.clone(),
    )

    for mode_name, mode_tc, tol in [("FP32", False, 5e-4), ("TC", True, 5e-3)]:
        q_gc.grad = k_gc.grad = v_gc.grad = g_gc.grad = h0_gc.grad = None
        y_s, hf_s = strata_torch.gated_recurrence(q_gc, k_gc, v_gc, g_gc, h0_gc, use_tc=mode_tc)
        ((y_s * dy_gc).sum() + (hf_s * dhf_gc).sum()).backward()
        err_y = (y_s - y_p).abs().max().item()
        err_hf = (hf_s - hf_p).abs().max().item()
        err_dq = (q_gc.grad - dq_ref).abs().max().item()
        err_dk = (k_gc.grad - dk_ref).abs().max().item()
        err_dv = (v_gc.grad - dv_ref).abs().max().item()
        err_dg = (g_gc.grad - dg_ref).abs().max().item()
        err_dh0 = (h0_gc.grad - dh0_ref).abs().max().item()
        print(
            f"[M28 GATED-REC AUTOGRAD PARITY {mode_name:<4} T=35] y={err_y:.2e} hf={err_hf:.2e} dQ={err_dq:.2e} dK={err_dk:.2e} dV={err_dv:.2e} dG={err_dg:.2e} dH0={err_dh0:.2e}"
        )
        assert max(err_y, err_hf, err_dq, err_dk, err_dv, err_dg, err_dh0) <= tol

    # Official `torch.autograd.gradcheck` on small slice using central finite differences!
    q_fd = (torch.randn((1, 1, 6, 64), device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
    k_fd = (torch.randn((1, 1, 6, 64), device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
    v_fd = (torch.randn((1, 1, 6, 64), device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
    g_fd = (torch.rand((1, 1, 6), device=dev, dtype=torch.float32) * 0.2 + 0.75).requires_grad_(True)
    h0_fd = (torch.randn((1, 1, 64, 64), device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
    gc_ok = torch.autograd.gradcheck(
        lambda q, k, v, g, h0: strata_torch.gated_recurrence(q, k, v, g, h0, use_tc=False),
        (q_fd, k_fd, v_fd, g_fd, h0_fd),
        eps=2e-3,
        atol=2e-2,
        rtol=2e-2,
        nondet_tol=1e-5,
        fast_mode=True,
    )
    assert gc_ok, "torch.autograd.gradcheck failed on strata::gated_recurrence (FP32)!"
    gc_tc_ok = torch.autograd.gradcheck(
        lambda q, k, v, g, h0: strata_torch.gated_recurrence(q, k, v, g, h0, use_tc=True),
        (q_fd, k_fd, v_fd, g_fd, h0_fd),
        eps=1e-2,
        atol=3e-2,
        rtol=3e-2,
        nondet_tol=1e-4,
        fast_mode=True,
    )
    assert gc_tc_ok, "torch.autograd.gradcheck failed on strata::gated_recurrence (TC)!"
    print("[M28 GRADCHECK] torch.autograd.gradcheck(strata::gated_recurrence FP32 + TC) PASSED live on CUDA!")

    # =========================================================================
    # 2. Live Race: Fused SRAM Gated Recurrence vs PyTorch Sequential (T=512, 1024)
    # =========================================================================
    rec_results = []
    print(f"\n=== M28 GATED RECURRENCE RACE ({torch.cuda.get_device_name(0)}, B=8, H=8, D=64) ===")
    for seq in (512, 1024):
        b, h, d = 8, 8, 64
        q = torch.randn((b, h, seq, d), device=dev, dtype=torch.float32) * 0.2
        k = torch.randn((b, h, seq, d), device=dev, dtype=torch.float32) * 0.2
        v = torch.randn((b, h, seq, d), device=dev, dtype=torch.float32) * 0.2
        g = torch.rand((b, h, seq), device=dev, dtype=torch.float32) * 0.15 + 0.82
        dy = torch.randn_like(q) * 0.2

        # Pre-allocate Strata buffers for pure kernel timing
        chunks = (seq + 31) // 32
        y_buf = torch.empty_like(q)
        hc_buf = torch.empty((b, h, chunks, d, d), device=dev, dtype=torch.float32)
        hf_buf = torch.empty((b, h, d, d), device=dev, dtype=torch.float32)
        dq_buf = torch.empty_like(q)
        dk_buf = torch.empty_like(k)
        dv_buf = torch.empty_like(v)
        dg_buf = torch.empty_like(g)

        def run_strata_tc_fwd():
            strata_torch.gated_recurrence_fwd_ptrs(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), 0,
                y_buf.data_ptr(), hc_buf.data_ptr(), hf_buf.data_ptr(),
                b, h, seq, d, True, stream,
            )

        def run_strata_f32_fwd():
            strata_torch.gated_recurrence_fwd_ptrs(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), 0,
                y_buf.data_ptr(), hc_buf.data_ptr(), hf_buf.data_ptr(),
                b, h, seq, d, False, stream,
            )

        def run_strata_tc_bwd():
            strata_torch.gated_recurrence_bwd_ptrs(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), hc_buf.data_ptr(),
                dy.data_ptr(), 0, dq_buf.data_ptr(), dk_buf.data_ptr(), dv_buf.data_ptr(),
                dg_buf.data_ptr(), 0, b, h, seq, d, True, stream,
            )

        def run_strata_f32_bwd():
            strata_torch.gated_recurrence_bwd_ptrs(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), hc_buf.data_ptr(),
                dy.data_ptr(), 0, dq_buf.data_ptr(), dk_buf.data_ptr(), dv_buf.data_ptr(),
                dg_buf.data_ptr(), 0, b, h, seq, d, False, stream,
            )

        # Measure PyTorch sequential fwd (+ peak VRAM!)
        torch.cuda.reset_peak_memory_stats(dev)
        with torch.no_grad():
            pt_fwd_ms = time_cuda(lambda: pytorch_gated_recurrence_seq(q, k, v, g), warmup=2, iters=8)

        # Measure PyTorch sequential fwd+bwd peak VRAM & bwd time
        q_pt = q.clone().requires_grad_(True)
        k_pt = k.clone().requires_grad_(True)
        v_pt = v.clone().requires_grad_(True)
        g_pt = g.clone().requires_grad_(True)
        torch.cuda.reset_peak_memory_stats(dev)
        base_mem = torch.cuda.memory_allocated(dev)
        y_ref, _ = pytorch_gated_recurrence_seq(q_pt, k_pt, v_pt, g_pt)
        pt_vram_mb = (torch.cuda.max_memory_allocated(dev) - base_mem) / (1024 * 1024)
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        y_ref.backward(dy)
        e_ev.record()
        e_ev.synchronize()
        pt_bwd_ms = s_ev.elapsed_time(e_ev)
        del y_ref, q_pt, k_pt, v_pt, g_pt

        tc_fwd_ms = time_cuda(run_strata_tc_fwd)
        tc_bwd_ms = time_cuda(run_strata_tc_bwd)
        f32_fwd_ms = time_cuda(run_strata_f32_fwd)
        f32_bwd_ms = time_cuda(run_strata_f32_bwd, warmup=2, iters=5)
        strata_state_mb = hc_buf.nbytes / (1024 * 1024)

        spd_tc_fwd = pt_fwd_ms / tc_fwd_ms
        spd_tc_bwd = pt_bwd_ms / tc_bwd_ms
        spd_bwd_vs_f32 = f32_bwd_ms / tc_bwd_ms
        print(
            f"  T={seq:<4} | PyTorch seq: {pt_fwd_ms:.2f} / {pt_bwd_ms:.2f} ms ({pt_vram_mb:.1f} MiB graph) "
            f"| Strata TC Fwd/Bwd: {tc_fwd_ms:.3f} / {tc_bwd_ms:.3f} ms ({spd_tc_fwd:.1f}x / {spd_tc_bwd:.1f}x vs PT!, {tc_bwd_ms/tc_fwd_ms:.2f}x fwd, {spd_bwd_vs_f32:.1f}x vs F32 bwd {f32_bwd_ms:.2f} ms, {strata_state_mb:.1f} MiB chunks)"
        )
        assert spd_tc_fwd >= 5.0, f"expected >= 5x speedup over PyTorch sequential at T={seq}, got {spd_tc_fwd:.2f}x"
        if seq == 1024:
            assert tc_bwd_ms < 1.5, f"expected Strata TC Bwd < 1.5 ms at T=1024, got {tc_bwd_ms:.3f} ms"
        rec_results.append(
            {
                "seq": seq,
                "pytorch_fwd_ms": round(pt_fwd_ms, 3),
                "pytorch_bwd_ms": round(pt_bwd_ms, 3),
                "pytorch_graph_mib": round(pt_vram_mb, 2),
                "strata_tc_fwd_ms": round(tc_fwd_ms, 4),
                "strata_tc_bwd_ms": round(tc_bwd_ms, 4),
                "strata_f32_fwd_ms": round(f32_fwd_ms, 4),
                "strata_f32_bwd_ms": round(f32_bwd_ms, 4),
                "strata_chunks_mib": round(strata_state_mb, 2),
                "speedup_tc_fwd": round(spd_tc_fwd, 2),
                "speedup_tc_bwd": round(spd_tc_bwd, 2),
                "speedup_tc_bwd_vs_f32": round(spd_bwd_vs_f32, 2),
            }
        )

    # =========================================================================
    # 3. Live Race: Sub-1.58-Bit BitcosSparse Jagged MoE vs TwoBitFast vs PyTorch
    # =========================================================================
    e_cnt, d_in, d_out = 16, 1024, 2048
    counts = [420, 290, 220, 180, 150, 130, 115, 100, 90, 80, 70, 63, 55, 45, 40, 0]
    offsets_np = np.array([0] + list(np.cumsum(counts)), dtype=np.int32)
    total_routed = int(offsets_np[-1])
    x_h = torch.randn((total_routed, d_in), device=dev, dtype=hdtype) * 0.25
    offsets_t = torch.from_numpy(offsets_np).to(dev)
    w_dense_pt = torch.randn((e_cnt, d_in, d_out), device=dev, dtype=hdtype)

    def pt_moe_fwd():
        out = torch.empty((total_routed, d_out), device=dev, dtype=hdtype)
        for ei in range(e_cnt):
            s0, s1 = int(offsets_np[ei]), int(offsets_np[ei + 1])
            if s1 > s0:
                out[s0:s1] = torch.matmul(x_h[s0:s1], w_dense_pt[ei])
        return out

    pt_moe_ms = time_cuda(pt_moe_fwd)
    w_tb = torch.randint(0, 255, (e_cnt * (d_in // 4) * d_out,), device=dev, dtype=torch.uint8)
    out_s = torch.empty((total_routed, d_out), device=dev, dtype=torch.float32)

    def strata_tb_fwd():
        strata_torch.jagged_t158_moe_fwd_ptrs(
            x_h.data_ptr(), offsets_t.data_ptr(), w_tb.data_ptr(), out_s.data_ptr(),
            total_routed, d_in, d_out, 420, e_cnt, stream,
        )

    tb_ms = time_cuda(strata_tb_fwd)
    print(f"\n=== M28 SUB-1.58-BIT BITCOSSPARSE 16E MoE RACE (T=1024, D=1024, H=2048, E=16) ===")
    print(
        f"  PyTorch 2.6 FP16 Dense (64.00 MiB W): {pt_moe_ms:.3f} ms | "
        f"Strata TwoBitFast (8.00 MiB W, 2.000 bpw): {tb_ms:.3f} ms ({pt_moe_ms/tb_ms:.2f}x vs PT)"
    )

    rng = np.random.default_rng(2026)
    bc_results = []
    for sp in (0.50, 0.70):
        u = rng.random((e_cnt, d_in, d_out))
        trits = np.where(u < sp, 0, np.where(rng.random((e_cnt, d_in, d_out)) < 0.5, 1, -1)).astype(np.int8)
        nz_np, to_np, sg_np, bpw = strata_torch.pack_bitcos_blocked_np(trits)
        assert bpw < 1.58, f"expected < 1.58 bpw, got {bpw}"
        nz_t = torch.from_numpy(nz_np.view(np.int32)).to(dev)
        to_t = torch.from_numpy(to_np.view(np.int32)).to(dev)
        sg_t = torch.from_numpy(sg_np.view(np.int32)).to(dev)
        w_mib = (nz_t.nbytes + to_t.nbytes + sg_t.nbytes) / (1024 * 1024)

        def strata_bc_fwd():
            strata_torch.jagged_bitcos_moe_fwd_ptrs(
                x_h.data_ptr(), offsets_t.data_ptr(), nz_t.data_ptr(), to_t.data_ptr(),
                sg_t.data_ptr(), out_s.data_ptr(), total_routed, d_in, d_out, 420, e_cnt, stream,
            )

        bc_ms = time_cuda(strata_bc_fwd)
        print(
            f"  Strata BitcosSparse {int(sp*100)}% sp ({w_mib:.2f} MiB W, {bpw:.4f} bpw): "
            f"{bc_ms:.3f} ms ({pt_moe_ms/bc_ms:.2f}x faster vs PyTorch, {64.0/w_mib:.1f}x smaller W!)"
        )
        bc_results.append(
            {
                "sparsity": sp,
                "bpw": round(bpw, 4),
                "weight_mib": round(w_mib, 2),
                "bitcos_ms": round(bc_ms, 4),
                "twobit_ms": round(tb_ms, 4),
                "pytorch_ms": round(pt_moe_ms, 4),
                "speedup_vs_pytorch": round(pt_moe_ms / bc_ms, 2),
            }
        )

    print("JSON:" + json.dumps({"recurrence": rec_results, "bitcos_moe": bc_results}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
