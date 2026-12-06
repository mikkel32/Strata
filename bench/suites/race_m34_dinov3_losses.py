#!/usr/bin/env python3
"""M34 Live PyTorch 2.6 Parity, `torch.autograd.gradcheck`, & DINOv3 SSL Loss VRAM/Speed Race:
1. Exact autograd parity + live CUDA `torch.autograd.gradcheck` on ALL THREE M34 losses:
   - `strata_torch.dinov3_proto_loss` (DINO cross-crop + iBOT 1-to-1 + 3-iter Sinkhorn-Knopp)
   - `strata_torch.gram_anchoring_loss` (Zero-Materialization Tiled TC Gram, raw & clamp_pos)
   - `strata_torch.koleo_loss` (Warp-Shuffle Exact Nearest-Neighbor KoLeo)
2. Live RTX 2070 SUPER head-to-head VRAM & latency races vs faithful PyTorch 2.6:
   - 65,536-prototype iBOT (`N=1,024, D=256, K=65,536`) & DINO `[CLS]` (`B=16: N_s=160, N_t=32, K=65,536`)
   - High-Res 512x512 (`B=16, N=1,024, D=768`) & 224x224 (`B=32, N=196, D=768`) Gram Anchoring
   - KoLeo Uniformity Regularizer (`N=64, D=768`)
"""

from __future__ import annotations

import json
import pathlib
import sys

import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))


def time_cuda(fn, warmup: int = 3, iters: int = 15) -> float:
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


def measure_peak_vram_mib(fn) -> float:
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return max(0.0, (torch.cuda.max_memory_allocated() - base) / (1024.0 * 1024.0))


def pytorch_dinov3_proto_ref(
    x_s: torch.Tensor,
    x_t: torch.Tensor,
    p_s: torch.Tensor,
    p_t: torch.Tensor,
    pair_off: torch.Tensor,
    pair_t: torch.Tensor,
    pair_w: torch.Tensor,
    tau_s: float = 0.1,
    tau_t: float = 0.04,
    n_sinkhorn: int = 3,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Faithful PyTorch 2.6 DINOv3 Sinkhorn-Knopp + Cross-Entropy prototype loss (materializes [N, K])."""
    xs = F.normalize(x_s.float(), p=2, dim=-1, eps=eps)
    ps = F.normalize(p_s.float(), p=2, dim=-1, eps=eps)
    with torch.no_grad():
        xt = F.normalize(x_t.detach().float(), p=2, dim=-1, eps=eps)
        pt = F.normalize(p_t.detach().float(), p=2, dim=-1, eps=eps)
        zt = (xt @ pt.t()) / tau_t
        q = torch.exp(zt - (1.0 / tau_t))  # [N_t, K]
        n_t, k_tot = q.shape
        for _ in range(n_sinkhorn):
            q = q / (q.sum(dim=0, keepdim=True).clamp_min(1e-12) * k_tot)
            q = q / (q.sum(dim=1, keepdim=True).clamp_min(1e-12) * n_t)
        q = q * n_t  # each teacher row sums to 1.0

    zs = (xs @ ps.t()) / tau_s
    log_p = F.log_softmax(zs, dim=-1)
    # Build per-student target distribution weighted by CSR pairs
    po = pair_off.cpu().tolist()
    pt_l = pair_t.cpu().tolist()
    pw_l = pair_w.cpu().tolist()
    loss = torch.zeros((), dtype=torch.float32, device=x_s.device)
    for s_idx in range(xs.shape[0]):
        for p_i in range(po[s_idx], po[s_idx + 1]):
            loss = loss - pw_l[p_i] * (q[pt_l[p_i]] * log_p[s_idx]).sum()
    return loss


def pytorch_dinov3_ibot_fast_ref(
    x_s: torch.Tensor,
    x_t: torch.Tensor,
    p_s: torch.Tensor,
    p_t: torch.Tensor,
    tau_s: float = 0.1,
    tau_t: float = 0.04,
    n_sinkhorn: int = 3,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Vectorized faithful PyTorch 1-to-1 iBOT Sinkhorn + Cross-Entropy (materializes [N, K])."""
    xs = F.normalize(x_s.float(), p=2, dim=-1, eps=eps)
    ps = F.normalize(p_s.float(), p=2, dim=-1, eps=eps)
    with torch.no_grad():
        xt = F.normalize(x_t.detach().float(), p=2, dim=-1, eps=eps)
        pt = F.normalize(p_t.detach().float(), p=2, dim=-1, eps=eps)
        zt = (xt @ pt.t()) / tau_t
        q = torch.exp(zt - zt.amax())
        n_t, k_tot = q.shape
        for _ in range(n_sinkhorn):
            q.div_(q.sum(dim=0, keepdim=True).clamp_min(1e-12) * k_tot)
            q.div_(q.sum(dim=1, keepdim=True).clamp_min(1e-12) * n_t)
        q.mul_(n_t)
    zs = (xs @ ps.t()) / tau_s
    log_p = F.log_softmax(zs, dim=-1)
    return -(q * log_p).sum(dim=-1).mean()


def pytorch_gram_ref(
    x_s: torch.Tensor, x_g: torch.Tensor, clamp_pos: bool = False, eps: float = 1e-6
) -> torch.Tensor:
    xs = F.normalize(x_s.float(), p=2, dim=-1, eps=eps)
    with torch.no_grad():
        xg = F.normalize(x_g.detach().float(), p=2, dim=-1, eps=eps)
        gg = torch.bmm(xg, xg.transpose(1, 2))
        if clamp_pos:
            gg = gg.clamp_min(0.0)
    gs = torch.bmm(xs, xs.transpose(1, 2))
    if clamp_pos:
        gs = gs.clamp_min(0.0)
    return ((gs - gg) ** 2).mean()


def pytorch_koleo_ref(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    xh = F.normalize(x.float(), p=2, dim=-1, eps=1e-6)
    dots = xh @ xh.t()
    dots.fill_diagonal_(-1e9)
    nn_idx = dots.argmax(dim=-1)
    diff = xh - xh[nn_idx]
    dist = torch.sqrt((diff * diff).sum(dim=-1).clamp_min(1e-12))
    return -torch.log(dist + eps).mean()


def main() -> int:
    import strata_torch

    assert torch.cuda.is_available() and strata_torch.TORCH_OPS_REGISTERED
    dev = torch.device("cuda")
    print(f"=== M34 FUSED DINOv3 SSL LOSS ENGINE PARITY, GRADCHECK & RACE ({torch.cuda.get_device_name(0)}) ===\n")

    # =========================================================================
    # 1. Exact Parity & Live CUDA `torch.autograd.gradcheck` on ALL M34 Losses
    # =========================================================================
    torch.manual_seed(34)

    # 1a. DINO Cross-Crop Prototype Loss + 3-Iter Sinkhorn-Knopp (B=2, 2G + 2L = 8 student, 4 teacher, K=96)
    xs_d = (torch.randn((8, 16), device=dev) * 0.5).requires_grad_(True)
    xt_d = torch.randn((4, 16), device=dev) * 0.5
    ps_d = (torch.randn((96, 16), device=dev) * 0.5).requires_grad_(True)
    pt_d = torch.randn((96, 16), device=dev) * 0.5
    po_d, pt_i, pw_d, rw_d = strata_torch.build_dino_crop_pairs(2, n_global=2, n_local=2, device=dev)

    ls = strata_torch.dinov3_proto_loss(
        xs_d, xt_d, ps_d, pt_d, po_d, pt_i, pw_d, rw_d, tau_s=0.1, tau_t=0.05, n_sinkhorn=3, chunk_size=32
    )
    ls.backward()
    gxs_s, gps_s = xs_d.grad.clone(), ps_d.grad.clone()
    xs_d.grad = ps_d.grad = None

    lr = pytorch_dinov3_proto_ref(xs_d, xt_d, ps_d, pt_d, po_d, pt_i, pw_d, tau_s=0.1, tau_t=0.05, n_sinkhorn=3)
    lr.backward()
    ed_l = (ls - lr).abs().item()
    ed_x = (gxs_s - xs_d.grad).abs().max().item()
    ed_p = (gps_s - ps_d.grad).abs().max().item()
    print(f"  [OK] dinov3_proto_loss (DINO cross-crop + Sinkhorn) parity: loss={ed_l:.2e} dX={ed_x:.2e} dP={ed_p:.2e}")
    assert ed_l <= 1e-4 and ed_x <= 1e-4 and ed_p <= 1e-4

    assert torch.autograd.gradcheck(
        lambda x, p: strata_torch.dinov3_proto_loss(
            x, xt_d, p, pt_d, po_d, pt_i, pw_d, rw_d, tau_s=0.1, tau_t=0.05, n_sinkhorn=3, chunk_size=32
        ),
        (xs_d.detach().requires_grad_(True), ps_d.detach().requires_grad_(True)),
        eps=2e-3, atol=2e-2, rtol=2e-2, nondet_tol=1e-5, fast_mode=True,
    )
    print("  [OK] torch.autograd.gradcheck(dinov3_proto_loss) PASSED live on CUDA!")

    # 1a-ii. M37 Fast-Path 1-to-1 iBOT TC-Half Parity (`use_tc_half=True` vs exact FP32 reference)
    xs_ib = (torch.randn((64, 32), device=dev) * 0.4).requires_grad_(True)
    xt_ib = torch.randn((64, 32), device=dev) * 0.4
    ps_ib = (torch.randn((256, 32), device=dev) * 0.4).requires_grad_(True)
    pt_ib = torch.randn((256, 32), device=dev) * 0.4
    po_ib, pti_ib, pw_ib, rw_ib = strata_torch.build_ibot_pairs(64, dev)
    lib_s = strata_torch.dinov3_proto_loss(
        xs_ib, xt_ib, ps_ib, pt_ib, po_ib, pti_ib, pw_ib, rw_ib,
        tau_s=0.1, tau_t=0.04, n_sinkhorn=3, use_tc_half=True,
    )
    lib_s.backward()
    gx_ib, gp_ib = xs_ib.grad.clone(), ps_ib.grad.clone()
    xs_ib.grad = ps_ib.grad = None
    lib_r = pytorch_dinov3_ibot_fast_ref(xs_ib, xt_ib, ps_ib, pt_ib, tau_s=0.1, tau_t=0.04, n_sinkhorn=3)
    lib_r.backward()
    eib_l = (lib_s - lib_r).abs().item()
    eib_x = (gx_ib - xs_ib.grad).abs().max().item()
    eib_p = (gp_ib - ps_ib.grad).abs().max().item()
    print(f"  [OK] M37 1-to-1 iBOT TC-Half parity: loss={eib_l:.2e} dX={eib_x:.2e} dP={eib_p:.2e}")
    is_bf16 = torch.cuda.get_device_capability(dev)[0] >= 8
    assert eib_l <= (2.5e-2 if is_bf16 else 5e-3) and eib_x <= (1.5e-2 if is_bf16 else 2e-3) and eib_p <= (1.5e-2 if is_bf16 else 2e-3)

    # 1b. Zero-Materialization Tiled TC Gram Anchoring (both 64x64 N=37 & M37 128x128 N=137 + clamp_pos)
    for n_chk in (37, 137):
        xs_g = (torch.randn((2, n_chk, 32), device=dev) * 0.5).requires_grad_(True)
        xg_g = torch.randn((2, n_chk, 32), device=dev) * 0.5
        for cp in (False, True):
            xs_g.grad = None
            lg_s = strata_torch.gram_anchoring_loss(xs_g, xg_g, clamp_pos=cp)
            lg_s.backward()
            gx_s = xs_g.grad.clone()
            xs_g.grad = None
            lg_r = pytorch_gram_ref(xs_g, xg_g, clamp_pos=cp)
            lg_r.backward()
            eg_l = (lg_s - lg_r).abs().item()
            eg_x = (gx_s - xs_g.grad).abs().max().item()
            print(f"  [OK] gram_anchoring_loss (N={n_chk}, clamp_pos={cp}) parity: loss={eg_l:.2e} dX={eg_x:.2e}")
            assert eg_l <= (8e-3 if is_bf16 else 1e-3) and eg_x <= (8e-3 if is_bf16 else 1e-3)

    xs_g = (torch.randn((2, 37, 32), device=dev) * 0.5).requires_grad_(True)
    xg_g = torch.randn((2, 37, 32), device=dev) * 0.5
    assert torch.autograd.gradcheck(
        lambda x: strata_torch.gram_anchoring_loss(x, xg_g, clamp_pos=False),
        (xs_g.detach().requires_grad_(True),),
        eps=5e-3, atol=3e-2, rtol=3e-2, nondet_tol=1e-4, fast_mode=True,
    )
    print("  [OK] torch.autograd.gradcheck(gram_anchoring_loss) PASSED live on CUDA!")

    # 1c. Warp-Shuffle KoLeo Uniformity Regularizer
    xk = (torch.randn((16, 32), device=dev) * 0.5).requires_grad_(True)
    lk_s = strata_torch.koleo_loss(xk, eps=1e-8)
    lk_s.backward()
    gxk_s = xk.grad.clone()
    xk.grad = None
    lk_r = pytorch_koleo_ref(xk, eps=1e-8)
    lk_r.backward()
    ek_l = (lk_s - lk_r).abs().item()
    ek_x = (gxk_s - xk.grad).abs().max().item()
    print(f"  [OK] koleo_loss parity: loss={ek_l:.2e} dX={ek_x:.2e}")
    assert ek_l <= 1e-5 and ek_x <= 1e-5

    assert torch.autograd.gradcheck(
        lambda x: strata_torch.koleo_loss(x, eps=1e-8),
        (xk.detach().requires_grad_(True),),
        eps=2e-3, atol=2e-2, rtol=2e-2, nondet_tol=1e-5, fast_mode=True,
    )
    print("  [OK] torch.autograd.gradcheck(koleo_loss) PASSED live on CUDA!\n")

    # =========================================================================
    # 2. Live RTX 2070 SUPER Head-to-Head VRAM & Latency Races vs PyTorch 2.6
    # =========================================================================
    # ---- Race 1: 65,536-Prototype iBOT + 3-Iter Sinkhorn (N=1,024 masked patches, D=256, K=65,536) ----
    N_IBOT, D_HEAD, K_PROTO = 1024, 256, 65536
    xs_i = (torch.randn((N_IBOT, D_HEAD), device=dev) * 0.2).requires_grad_(True)
    xt_i = torch.randn((N_IBOT, D_HEAD), device=dev) * 0.2
    ps_i = (torch.randn((K_PROTO, D_HEAD), device=dev) * 0.1).requires_grad_(True)
    pt_i_w = torch.randn((K_PROTO, D_HEAD), device=dev) * 0.1
    po_i, pti_i, pw_i, rw_i = strata_torch.build_ibot_pairs(N_IBOT, dev)

    def run_strata_ibot_65k():
        xs_i.grad = ps_i.grad = None
        loss = strata_torch.dinov3_proto_loss(
            xs_i, xt_i, ps_i, pt_i_w, po_i, pti_i, pw_i, rw_i,
            tau_s=0.1, tau_t=0.04, n_sinkhorn=3, chunk_size=4096, use_tc_half=True,
        )
        loss.backward()

    def run_pt_ibot_65k():
        xs_i.grad = ps_i.grad = None
        loss = pytorch_dinov3_ibot_fast_ref(xs_i, xt_i, ps_i, pt_i_w, tau_s=0.1, tau_t=0.04, n_sinkhorn=3)
        loss.backward()

    s_ibot_vram = measure_peak_vram_mib(run_strata_ibot_65k)
    p_ibot_vram = measure_peak_vram_mib(run_pt_ibot_65k)
    s_ibot_ms = time_cuda(run_strata_ibot_65k, warmup=2, iters=10)
    p_ibot_ms = time_cuda(run_pt_ibot_65k, warmup=2, iters=10)
    ibot_vram_x = p_ibot_vram / max(s_ibot_vram, 0.1)
    ibot_spd = p_ibot_ms / s_ibot_ms
    del xs_i, xt_i, ps_i, pt_i_w
    torch.cuda.empty_cache()

    # ---- Race 2: High-Res 512x512 Gram Anchoring (B=16, N=1,024 patches, D=768) ----
    B_G512, N_G512, D_G = 16, 1024, 768
    xs_512 = (torch.randn((B_G512, N_G512, D_G), device=dev) * 0.2).requires_grad_(True)
    xg_512 = torch.randn((B_G512, N_G512, D_G), device=dev) * 0.2

    def run_strata_gram_512():
        xs_512.grad = None
        loss = strata_torch.gram_anchoring_loss(xs_512, xg_512, clamp_pos=True)
        loss.backward()

    def run_pt_gram_512():
        xs_512.grad = None
        loss = pytorch_gram_ref(xs_512, xg_512, clamp_pos=True)
        loss.backward()

    s_g512_vram = measure_peak_vram_mib(run_strata_gram_512)
    p_g512_vram = measure_peak_vram_mib(run_pt_gram_512)
    s_g512_ms = time_cuda(run_strata_gram_512, warmup=3, iters=15)
    p_g512_ms = time_cuda(run_pt_gram_512, warmup=3, iters=15)
    g512_vram_x = p_g512_vram / max(s_g512_vram, 0.1)
    g512_spd = p_g512_ms / s_g512_ms
    del xs_512, xg_512
    torch.cuda.empty_cache()

    # ---- Race 3: Standard 224x224 Gram Anchoring (B=32, N=196 patches, D=768) ----
    xs_224 = (torch.randn((32, 196, D_G), device=dev) * 0.2).requires_grad_(True)
    xg_224 = torch.randn((32, 196, D_G), device=dev) * 0.2

    def run_strata_gram_224():
        xs_224.grad = None
        strata_torch.gram_anchoring_loss(xs_224, xg_224, clamp_pos=True).backward()

    def run_pt_gram_224():
        xs_224.grad = None
        pytorch_gram_ref(xs_224, xg_224, clamp_pos=True).backward()

    s_g224_ms = time_cuda(run_strata_gram_224, warmup=5, iters=20)
    p_g224_ms = time_cuda(run_pt_gram_224, warmup=5, iters=20)
    g224_spd = p_g224_ms / s_g224_ms

    # ---- Race 4: KoLeo Uniformity (N=64, D=768) ----
    xk_b = (torch.randn((64, D_G), device=dev) * 0.2).requires_grad_(True)

    def run_strata_koleo():
        xk_b.grad = None
        strata_torch.koleo_loss(xk_b).backward()

    def run_pt_koleo():
        xk_b.grad = None
        pytorch_koleo_ref(xk_b).backward()

    s_kl_ms = time_cuda(run_strata_koleo, warmup=5, iters=25)
    p_kl_ms = time_cuda(run_pt_koleo, warmup=5, iters=25)
    kl_spd = p_kl_ms / s_kl_ms

    # ---- Race 5: M37 Ultra-High-Res 1024x1024 Gram Anchoring (B=4, N=4,096 patches, D=768) ----
    B_G1024, N_G1024 = 4, 4096
    xs_1024 = (torch.randn((B_G1024, N_G1024, D_G), device=dev) * 0.2).requires_grad_(True)
    xg_1024 = torch.randn((B_G1024, N_G1024, D_G), device=dev) * 0.2

    def run_strata_gram_1024():
        xs_1024.grad = None
        strata_torch.gram_anchoring_loss(xs_1024, xg_1024, clamp_pos=True).backward()

    def run_pt_gram_1024():
        xs_1024.grad = None
        pytorch_gram_ref(xs_1024, xg_1024, clamp_pos=True).backward()

    # Exact parity on 1024x1024 (B=1, N=4096, D=768) before timing!
    xs_1k_p = xs_1024[:1].detach().clone().requires_grad_(True)
    xg_1k_p = xg_1024[:1].detach().clone()
    l1k_s = strata_torch.gram_anchoring_loss(xs_1k_p, xg_1k_p, clamp_pos=True)
    l1k_s.backward()
    g1k_s = xs_1k_p.grad.clone()
    xs_1k_p.grad = None
    l1k_r = pytorch_gram_ref(xs_1k_p, xg_1k_p, clamp_pos=True)
    l1k_r.backward()
    e1k_l = (l1k_s - l1k_r).abs().item()
    e1k_x = (g1k_s - xs_1k_p.grad).abs().max().item()
    assert e1k_l <= (5e-3 if is_bf16 else 1e-4) and e1k_x <= (5e-3 if is_bf16 else 1e-4), f"1024px Gram parity failed: loss={e1k_l:.2e} dX={e1k_x:.2e}"
    del xs_1k_p, xg_1k_p, g1k_s
    torch.cuda.empty_cache()

    s_g1024_vram = measure_peak_vram_mib(run_strata_gram_1024)
    p_g1024_vram = measure_peak_vram_mib(run_pt_gram_1024)
    s_g1024_ms = time_cuda(run_strata_gram_1024, warmup=2, iters=8)
    p_g1024_ms = time_cuda(run_pt_gram_1024, warmup=2, iters=8)
    g1024_vram_x = p_g1024_vram / max(s_g1024_vram, 0.1)
    g1024_spd = p_g1024_ms / s_g1024_ms
    del xs_1024, xg_1024
    torch.cuda.empty_cache()

    print("=== M34/M37 LIVE DINOv3 SSL LOSS ENGINE RACE vs PyTorch 2.6 ===")
    print(
        f"  65,536-Proto iBOT + Sinkhorn (N=1024, D=256): Strata = {s_ibot_ms:.3f} ms ({s_ibot_vram:.1f} MiB) "
        f"vs PyTorch = {p_ibot_ms:.3f} ms ({p_ibot_vram:.1f} MiB) -> {ibot_spd:.2f}x faster, {ibot_vram_x:.2f}x less VRAM!"
    )
    print(
        f"  512px Gram Anchoring (B=16, N=1024, D=768)  : Strata = {s_g512_ms:.3f} ms ({s_g512_vram:.1f} MiB) "
        f"vs PyTorch = {p_g512_ms:.3f} ms ({p_g512_vram:.1f} MiB) -> {g512_spd:.2f}x faster, {g512_vram_x:.2f}x less VRAM!"
    )
    print(
        f"  1024px Gram Anchoring (B=4, N=4096, D=768)  : Strata = {s_g1024_ms:.3f} ms ({s_g1024_vram:.1f} MiB) "
        f"vs PyTorch = {p_g1024_ms:.3f} ms ({p_g1024_vram:.1f} MiB) -> {g1024_spd:.2f}x faster, {g1024_vram_x:.2f}x less VRAM! (parity loss={e1k_l:.2e} dX={e1k_x:.2e})"
    )
    print(
        f"  224px Gram Anchoring (B=32, N=196, D=768)   : Strata = {s_g224_ms:.3f} ms "
        f"vs PyTorch = {p_g224_ms:.3f} ms -> {g224_spd:.2f}x faster!"
    )
    print(
        f"  KoLeo Uniformity     (N=64, D=768)          : Strata = {s_kl_ms:.3f} ms "
        f"vs PyTorch = {p_kl_ms:.3f} ms -> {kl_spd:.2f}x faster!"
    )

    assert ibot_vram_x >= 8.5, f"expected >= 8.5x VRAM reduction on 65k prototypes, got {ibot_vram_x:.2f}x"
    assert g512_vram_x >= 3.5, f"expected >= 3.5x VRAM reduction on 512px Gram Anchoring, got {g512_vram_x:.2f}x"
    assert g1024_vram_x >= 8.0, f"expected >= 8.0x VRAM reduction on 1024px Gram Anchoring, got {g1024_vram_x:.2f}x"
    assert s_g512_ms <= 5.0, f"expected <= 5.0 ms on 512px Gram Anchoring, got {s_g512_ms:.3f} ms"
    assert kl_spd >= 4.5, f"expected >= 4.5x speedup on KoLeo, got {kl_spd:.2f}x"
    print(
        "JSON:"
        + json.dumps(
            {
                "ibot_65k": {
                    "strata_ms": round(s_ibot_ms, 3),
                    "pytorch_ms": round(p_ibot_ms, 3),
                    "speedup": round(ibot_spd, 2),
                    "strata_vram_mib": round(s_ibot_vram, 1),
                    "pytorch_vram_mib": round(p_ibot_vram, 1),
                    "vram_reduction_x": round(ibot_vram_x, 2),
                },
                "gram_512px": {
                    "strata_ms": round(s_g512_ms, 3),
                    "pytorch_ms": round(p_g512_ms, 3),
                    "speedup": round(g512_spd, 2),
                    "strata_vram_mib": round(s_g512_vram, 1),
                    "pytorch_vram_mib": round(p_g512_vram, 1),
                    "vram_reduction_x": round(g512_vram_x, 2),
                },
                "gram_1024px": {
                    "strata_ms": round(s_g1024_ms, 3),
                    "pytorch_ms": round(p_g1024_ms, 3),
                    "speedup": round(g1024_spd, 2),
                    "strata_vram_mib": round(s_g1024_vram, 1),
                    "pytorch_vram_mib": round(p_g1024_vram, 1),
                    "vram_reduction_x": round(g1024_vram_x, 2),
                },
                "gram_224px": {
                    "strata_ms": round(s_g224_ms, 3),
                    "pytorch_ms": round(p_g224_ms, 3),
                    "speedup": round(g224_spd, 2),
                },
                "koleo": {
                    "strata_ms": round(s_kl_ms, 3),
                    "pytorch_ms": round(p_kl_ms, 3),
                    "speedup": round(kl_spd, 2),
                },
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
