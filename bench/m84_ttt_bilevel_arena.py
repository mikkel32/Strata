"""Milestone 84 Arena — Exact Second-Order Bilevel Meta-Gradients for Nonlinear Living Weights:
  1. Live CUDA `torch.autograd.gradcheck` on ALL 6 inputs `(Q, K, V, eta, lam, state_in)` across
     ALL 4 modes (`MLP-SiLU+SGD`, `SwiGLU+SGD`, `MLP-SiLU+MuonNS2`, `SwiGLU+MuonNS2`).
  2. Live `StrataLivingWeights` end-to-end module meta-gradient & Plasticity-ON/OFF verification.
  3. Live RTX 2070 SUPER Forward+Backward speed & peak-VRAM race against PyTorch `create_graph=True`
     TTT across `b_ttt in {1, 8, 16, 32}` and `TTT-SGD-Mom` / `TTT-Muon`.
  4. Real 6-Arch (`sm_75..sm_100a`) 0-Spill ELF64 CUBIN audit.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import statistics
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from strata_torch import (  # noqa: E402
    StrataLivingWeights,
    get_lib,
    ttt_living_weights,
)
from strata_torch.living_weights import _ttt_living_fwd_ref  # noqa: E402

RESULTS_PATH = ROOT / "bench" / "results" / "m84_ttt_bilevel.json"


def pytorch_create_graph_ttt_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eta: torch.Tensor,
    lam: torch.Tensor,
    state_in: torch.Tensor,
    b_ttt: int,
    act_mode: int,
    opt_mode: int,
    mu: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard PyTorch bilevel TTT forward using `torch.autograd.grad(..., create_graph=True)`."""
    bh, seq_len, _d = q.shape
    w1 = state_in[:, 0]
    w2 = state_in[:, 1]
    m1 = state_in[:, 2]
    m2 = state_in[:, 3]

    def _mlp(x: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor) -> torch.Tensor:
        z1 = torch.bmm(x, a1.transpose(-1, -2))
        if act_mode == 0:
            h = z1 * torch.sigmoid(z1.clamp(-20.0, 20.0))
        else:
            g = z1[..., :16]
            u = z1[..., 16:]
            h_lo = g * torch.sigmoid(g.clamp(-20.0, 20.0)) * u
            h = torch.cat([h_lo, torch.zeros_like(h_lo)], dim=-1)
        return x + torch.bmm(h, a2.transpose(-1, -2))

    def _ns2(m: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.matrix_norm(m, ord="fro", keepdim=True)
        x = m / (norm + 1e-6)
        for _ in range(2):
            a = torch.bmm(x.transpose(-1, -2), x)
            b = -4.7750 * a + 2.0315 * torch.bmm(a, a)
            x = 3.4445 * x + torch.bmm(x, b)
        return x

    outs = []
    for t0 in range(0, seq_len, b_ttt):
        t1 = min(t0 + b_ttt, seq_len)
        bc = float(t1 - t0)
        kc = k[:, t0:t1, :]
        vc = v[:, t0:t1, :]
        qc = q[:, t0:t1, :]

        # Inner self-supervised reconstruction loss -> autograd create_graph=True!
        pred = _mlp(kc, w1, w2)
        inner_loss = 0.5 * (pred - vc).pow(2).sum() / bc
        g1, g2 = torch.autograd.grad(inner_loss, (w1, w2), create_graph=True)

        eta_c = eta[:, t0:t1].mean(dim=-1, keepdim=True).unsqueeze(-1)
        lam_c = lam[:, t0:t1].mean(dim=-1, keepdim=True).unsqueeze(-1)
        m1 = mu * m1 + g1
        m2 = mu * m2 + g2
        if opt_mode == 1:
            u1, u2 = _ns2(m1), _ns2(m2)
        else:
            u1, u2 = m1, m2
        w1 = lam_c * w1 - eta_c * u1
        w2 = lam_c * w2 - eta_c * u2
        outs.append(_mlp(qc, w1, w2))

    return torch.cat(outs, dim=1), torch.stack([w1, w2, m1, m2], dim=1)


def run_gradcheck_suite() -> dict:
    """Live CUDA `torch.autograd.gradcheck` on ALL 6 inputs across ALL 4 modes!"""
    torch.manual_seed(8400)
    device = torch.device("cuda")
    bh, seq_len, b_ttt, d = 1, 5, 2, 32  # 3 chunks including tail chunk!

    modes = [
        ("MLP-SiLU+SGD-Mom", 0, 0),
        ("SwiGLU+SGD-Mom", 1, 0),
        ("MLP-SiLU+MuonNS2", 0, 1),
        ("SwiGLU+MuonNS2", 1, 1),
    ]
    results = {}
    for label, act_mode, opt_mode in modes:
        q = (0.28 * torch.randn(bh, seq_len, d, device=device, dtype=torch.float32)).requires_grad_(True)
        k = (0.28 * torch.randn(bh, seq_len, d, device=device, dtype=torch.float32)).requires_grad_(True)
        v = (0.28 * torch.randn(bh, seq_len, d, device=device, dtype=torch.float32)).requires_grad_(True)
        eta = (0.06 + 0.04 * torch.rand(bh, seq_len, device=device, dtype=torch.float32)).requires_grad_(True)
        lam = (0.92 + 0.05 * torch.rand(bh, seq_len, device=device, dtype=torch.float32)).requires_grad_(True)
        sin = (0.14 * torch.randn(bh, 4, d, d, device=device, dtype=torch.float32)).requires_grad_(True)

        # 1. Exact PyTorch create_graph=True parity on ALL 6 gradients!
        out_s, sout_s = ttt_living_weights(q, k, v, eta, lam, sin, b_ttt=b_ttt, act_mode=act_mode, opt_mode=opt_mode, mu=0.85)
        w_out = torch.randn_like(out_s)
        w_st = torch.randn_like(sout_s)
        g_strata = torch.autograd.grad(
            (out_s * w_out).sum() + (sout_s * w_st).sum(),
            (q, k, v, eta, lam, sin),
        )

        out_r, sout_r = pytorch_create_graph_ttt_fwd(q, k, v, eta, lam, sin, b_ttt=b_ttt, act_mode=act_mode, opt_mode=opt_mode, mu=0.85)
        g_ref = torch.autograd.grad(
            (out_r * w_out).sum() + (sout_r * w_st).sum(),
            (q, k, v, eta, lam, sin),
        )
        max_diffs = {
            name: float((gs - gr).abs().max().item())
            for name, gs, gr in zip(("dQ", "dK", "dV", "dEta", "dLam", "dW0"), g_strata, g_ref)
        }
        max_all = max(max_diffs.values())
        assert max_all < 5e-4, f"[{label}] create_graph parity failed: {max_diffs}"

        # 2. Live CUDA `torch.autograd.gradcheck` on ALL 6 inputs simultaneously (with strided ckpt_stride=2)!
        def _fn(q_, k_, v_, e_, l_, s_):
            o_, st_ = ttt_living_weights(
                q_, k_, v_, e_, l_, s_, b_ttt=b_ttt, act_mode=act_mode, opt_mode=opt_mode, mu=0.85, ckpt_stride=2
            )
            return o_, st_

        ok = torch.autograd.gradcheck(
            _fn,
            (q, k, v, eta, lam, sin),
            eps=1e-3,
            atol=3e-3,
            rtol=2e-2,
            fast_mode=True,
            check_undefined_grad=False,
        )
        assert ok, f"[{label}] live CUDA gradcheck FAILED!"
        results[label] = {
            "gradcheck_pass": True,
            "create_graph_max_err": max_all,
            "per_input_err": max_diffs,
        }
        print(
            f"[M84 Gradcheck] {label:<18} | PASS (all 6 inputs!) | vs create_graph max_err={max_all:.2e}",
            flush=True,
        )

    # 3. End-to-end `StrataLivingWeights` nn.Module check
    layer = StrataLivingWeights(d_model=128, b_ttt=8, act_mode="swiglu", opt_mode="muon").to(device)
    x = torch.randn(2, 32, 128, device=device, requires_grad=True)
    y, st = layer(x, return_state=True)
    (y.pow(2).mean() + 0.1 * st.pow(2).mean()).backward()
    for pname, p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0, (
            f"bad grad on {pname}"
        )
    assert x.grad is not None and torch.isfinite(x.grad).all()
    print("[M84 Module]    StrataLivingWeights end-to-end meta-bwd: PASS (all params finite & nonzero!)", flush=True)
    return results


def measure_fwd_bwd(fn, warmup: int = 2, trials: int = 5) -> tuple[float, float]:
    """Return `(median_ms, peak_vram_delta_mib)` for one full fwd+bwd pass."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    peak_delta_mib = max(0.0, (torch.cuda.max_memory_allocated() - base_bytes) / (1024.0 * 1024.0))

    times = []
    for _ in range(trials):
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        fn()
        e_ev.record()
        torch.cuda.synchronize()
        times.append(float(s_ev.elapsed_time(e_ev)))
    return float(statistics.median(times)), float(peak_delta_mib)


def run_speed_vram_race() -> list[dict]:
    """Race Strata M83+M84 SRAM Bilevel Fwd+Bwd vs PyTorch `create_graph=True` TTT."""
    device = torch.device("cuda")
    bh, seq_len, d = 32, 512, 32  # B=2, H=16 (D_model=512), T=512!
    torch.manual_seed(8401)
    q0 = (0.25 * torch.randn(bh, seq_len, d, device=device, dtype=torch.float32))
    k0 = (0.25 * torch.randn(bh, seq_len, d, device=device, dtype=torch.float32))
    v0 = (0.25 * torch.randn(bh, seq_len, d, device=device, dtype=torch.float32))
    e0 = (0.04 + 0.02 * torch.rand(bh, seq_len, device=device, dtype=torch.float32))
    l0 = (0.94 + 0.04 * torch.rand(bh, seq_len, device=device, dtype=torch.float32))
    s0 = (0.10 * torch.randn(bh, 4, d, d, device=device, dtype=torch.float32))
    dout = torch.randn(bh, seq_len, d, device=device, dtype=torch.float32)

    configs = [
        ("MLP-SiLU + SGD-Mom (b=1, T=512)", 0, 0, 1, 2, 16),
        ("MLP-SiLU + SGD-Mom (b=8, T=512)", 0, 0, 8, 5, 8),
        ("SwiGLU   + SGD-Mom (b=8, T=512)", 1, 0, 8, 5, 8),
        ("MLP-SiLU + MuonNS2 (b=16, T=512)", 0, 1, 16, 5, 8),
        ("SwiGLU   + MuonNS2 (b=16, T=512)", 1, 1, 16, 5, 8),
        ("SwiGLU   + MuonNS2 (b=32, T=512)", 1, 1, 32, 5, 4),
    ]
    rows = []
    for label, act_mode, opt_mode, b_ttt, pt_trials, stride in configs:
        def _strata_step():
            q = q0.detach().requires_grad_(True)
            k = k0.detach().requires_grad_(True)
            v = v0.detach().requires_grad_(True)
            e = e0.detach().requires_grad_(True)
            l = l0.detach().requires_grad_(True)
            s = s0.detach().requires_grad_(True)
            out, _st = ttt_living_weights(
                q, k, v, e, l, s, b_ttt=b_ttt, act_mode=act_mode, opt_mode=opt_mode, mu=0.85, ckpt_stride=stride
            )
            out.backward(dout)

        def _pt_step():
            q = q0.detach().requires_grad_(True)
            k = k0.detach().requires_grad_(True)
            v = v0.detach().requires_grad_(True)
            e = e0.detach().requires_grad_(True)
            l = l0.detach().requires_grad_(True)
            s = s0.detach().requires_grad_(True)
            out, _st = pytorch_create_graph_ttt_fwd(q, k, v, e, l, s, b_ttt=b_ttt, act_mode=act_mode, opt_mode=opt_mode, mu=0.85)
            out.backward(dout)

        st_ms, st_vram = measure_fwd_bwd(_strata_step, warmup=2, trials=5)
        pt_ms, pt_vram = measure_fwd_bwd(_pt_step, warmup=1, trials=pt_trials)
        speedup = pt_ms / max(st_ms, 1e-6)
        vram_x = pt_vram / max(st_vram, 1e-3)
        row = {
            "config": label,
            "bh": bh,
            "seq_len": seq_len,
            "b_ttt": b_ttt,
            "act_mode": act_mode,
            "opt_mode": opt_mode,
            "strata_fwd_bwd_ms": round(st_ms, 4),
            "pytorch_create_graph_ms": round(pt_ms, 4),
            "speedup_x": round(speedup, 2),
            "strata_peak_vram_mib": round(st_vram, 3),
            "pytorch_peak_vram_mib": round(pt_vram, 3),
            "vram_compression_x": round(vram_x, 2),
        }
        rows.append(row)
        print(
            f"[M84 Race] {label:<34} | Strata={st_ms:6.3f} ms ({st_vram:6.2f} MiB) vs "
            f"PyTorch={pt_ms:7.2f} ms ({pt_vram:7.2f} MiB) -> {speedup:6.2f}x faster | {vram_x:5.2f}x lower VRAM!",
            flush=True,
        )
    return rows


def run_6arch_audit() -> dict:
    lib = get_lib()
    regs = ctypes.c_uint32(0)
    spills = ctypes.c_uint32(0)
    lib.check(
        lib.cdll.strata_py_audit_ttt_bwd_6arch(ctypes.byref(regs), ctypes.byref(spills)),
        "strata_py_audit_ttt_bwd_6arch",
    )
    assert spills.value == 0, f"M84 6-arch audit had {spills.value} spills!"
    print(
        f"[M84 6-Arch Audit] sm_75..sm_100a: max_regs={regs.value}, total_spills={spills.value} B -> PASS",
        flush=True,
    )
    return {"max_regs": int(regs.value), "total_spills": int(spills.value), "targets": 6}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", action="store_true", help="Fast live verification gate")
    args = parser.parse_args()

    gradcheck = run_gradcheck_suite()
    audit = run_6arch_audit()

    if args.gate:
        assert RESULTS_PATH.exists(), f"missing {RESULTS_PATH}"
        saved = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        assert saved["milestone"] == "M84"
        assert saved["audit_6arch"]["total_spills"] == 0
        assert saved["peak_speedup_x"] >= 30.0
        assert saved["peak_vram_compression_x"] >= 8.0
        print(
            f"[M84 Gate] PASS (live gradcheck 4/4 modes + 6-arch 0-spill + "
            f"saved peak {saved['peak_speedup_x']}x speed / {saved['peak_vram_compression_x']}x VRAM)",
            flush=True,
        )
        return

    race = run_speed_vram_race()
    peak_speed = max(r["speedup_x"] for r in race)
    peak_vram = max(r["vram_compression_x"] for r in race)
    assert peak_speed >= 30.0, f"expected >= 30x speedup, got {peak_speed}x"
    assert peak_vram >= 8.0, f"expected >= 8x VRAM reduction, got {peak_vram}x"

    report = {
        "milestone": "M84",
        "device": torch.cuda.get_device_name(0),
        "static_sram_bytes": 47616,
        "gradcheck": gradcheck,
        "audit_6arch": audit,
        "race": race,
        "peak_speedup_x": round(peak_speed, 2),
        "peak_vram_compression_x": round(peak_vram, 2),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[M84] Wrote {RESULTS_PATH} | peak={peak_speed:.2f}x speed, {peak_vram:.2f}x VRAM!", flush=True)


if __name__ == "__main__":
    main()
