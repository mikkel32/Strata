"""Milestone 39 — Live RTX 2070 SUPER Race: Pure `.str`-Compiled Native ViT/DINOv3 & Hybrid MoE Blocks
vs PyTorch 2.6 FP16 + cuBLAS + SDPA!

ZERO Rust model bypasses: 100% of the Strata forward + symbolic autodiff backward graphs are
compiled directly from `examples/dinov3_block_native.str` and `examples/hybrid_moe_block_native.str`
through `strata-syntax -> strata-types -> strata-ir -> strata-autodiff -> strata-opt (M39 tc_fusion
+ M32 superopt) -> strata-codegen-ptx (0-spill ldmatrix.x4 + mma.sync) -> CUDA Graph`!
"""

from __future__ import annotations

import gc
import json
import math
import pathlib
import sys
import statistics

import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

import strata_torch  # noqa: E402


def bench_cuda_ms(fn, warmup: int = 5, iters: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1))
    return float(statistics.median(times))


def pytorch_dinov3_block_loss(
    x, ln1_w, ln1_b, wq, bq, wk, bk, wv, bv, cos, sin, scale, wo, bo, ls1,
    ln2_w, ln2_b, w1, b1, w2, b2, ls2, use_amp: bool = True,
):
    T, D = x.shape
    H, Dh = 12, 64
    amp_dt = torch.bfloat16 if torch.cuda.get_device_capability(x.device)[0] >= 8 else torch.float16
    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
        h = x
        for _ in range(8):
            xn1 = F.layer_norm(h, (D,), ln1_w.view(-1), ln1_b.view(-1), eps=1e-5)
            q_raw = F.linear(xn1, wq, bq.view(-1))
            k_raw = F.linear(xn1, wk, bk.view(-1))
            v_raw = F.linear(xn1, wv, bv.view(-1))
            q0, q1 = q_raw.split(D // 2, dim=1)
            q_rot = torch.cat([q0 * cos - q1 * sin, q0 * sin + q1 * cos], dim=1)
            k0, k1 = k_raw.split(D // 2, dim=1)
            k_rot = torch.cat([k0 * cos - k1 * sin, k0 * sin + k1 * cos], dim=1)

            qh = q_rot.view(T, H, Dh).transpose(0, 1).unsqueeze(0)
            kh = k_rot.view(T, H, Dh).transpose(0, 1).unsqueeze(0)
            vh = v_raw.view(T, H, Dh).transpose(0, 1).unsqueeze(0)
            ctx_h = F.scaled_dot_product_attention(qh, kh, vh, scale=float(scale.item()))
            ctx = ctx_h.squeeze(0).transpose(0, 1).reshape(T, D)

            h1 = h + F.linear(ctx, wo, bo.view(-1)) * ls1
            xn2 = F.layer_norm(h1, (D,), ln2_w.view(-1), ln2_b.view(-1), eps=1e-5)
            m1 = F.gelu(F.linear(xn2, w1, b1.view(-1)), approximate="tanh")
            h = h1 + F.linear(m1, w2, b2.view(-1)) * ls2
    return (h.float() * h.float()).mean().view(1, 1)


def _ste_t158(w: torch.Tensor) -> torch.Tensor:
    q = torch.where(w >= 0.5, torch.ones_like(w), torch.where(w <= -0.5, -torch.ones_like(w), torch.zeros_like(w)))
    return w + (q - w).detach()


def pytorch_hybrid_moe_block_loss(
    x, norm1_w, w_in, w_rec, b_rec, w_g, w_o, norm2_w, w_router, moe_wg, moe_wu, moe_wd,
    use_amp: bool = True,
):
    T, D = x.shape
    E = moe_wg.shape[0]
    amp_dt = torch.bfloat16 if torch.cuda.get_device_capability(x.device)[0] >= 8 else torch.float16
    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
        n1 = x * torch.rsqrt((x * x).mean(dim=1, keepdim=True) + 1e-5) * norm1_w
        u_in = F.silu(n1 @ w_in)
        g_mix = F.silu(n1 @ w_g)
        h = u_in
        for _ in range(4):
            step_proj = torch.tanh(h @ w_rec + b_rec)
            h = h * 0.75 + step_proj * 0.25
        h1 = x + (h * g_mix) @ w_o

        n2 = h1 * torch.rsqrt((h1 * h1).mean(dim=1, keepdim=True) + 1e-5) * norm2_w
        logits = n2 @ w_router
        topv, topi = torch.topk(logits.float(), k=2, dim=-1)
        gates = F.softmax(topv, dim=-1).to(n2.dtype)

        wg_q = _ste_t158(moe_wg)
        wu_q = _ste_t158(moe_wu)
        # Fast vectorized PyTorch sparse expert dispatch (no per-token loop)
        moe_out = torch.zeros_like(n2)
        flat_tok = torch.arange(T, device=x.device).unsqueeze(1).expand(T, 2).reshape(-1)
        flat_exp = topi.reshape(-1)
        flat_g = gates.reshape(-1, 1)
        order = torch.argsort(flat_exp, stable=True)
        s_tok = flat_tok[order]
        s_exp = flat_exp[order]
        s_g = flat_g[order]
        counts = torch.bincount(s_exp, minlength=E).tolist()
        x_sorted = n2[s_tok]
        y_parts = []
        off = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            xe = x_sorted[off : off + c]
            ge = F.silu(xe @ wg_q[e])
            ue = xe @ wu_q[e]
            ye = (ge * ue) @ moe_wd[e]
            y_parts.append(ye)
            off += c
        y_sorted = torch.cat(y_parts, dim=0) * s_g
        moe_out.index_add_(0, s_tok, y_sorted.to(moe_out.dtype))
        y = h1 + moe_out
    return (y.float() * y.float()).mean().view(1, 1)


def race_dinov3_native_str() -> dict:
    print("\n=== [1] Pure `.str` Native 8-Layer DINOv3 ViT-B/16 Stack (L=8, T=256, D=768, H=12, Dh=64, MLP=3072) ===")
    src = (REPO_ROOT / "examples" / "dinov3_block_native.str").read_text(encoding="utf-8")
    torch.manual_seed(42)
    dev = torch.device("cuda")
    T, D, M = 256, 768, 3072

    def mk(shape, scale=0.04, grad=True):
        t = (torch.randn(shape, device=dev, dtype=torch.float32) * scale).contiguous()
        t.requires_grad_(grad)
        return t

    x = mk((T, D), 0.3, True)
    ln1_w = torch.ones((1, D), device=dev, dtype=torch.float32, requires_grad=True)
    ln1_b = torch.zeros((1, D), device=dev, dtype=torch.float32, requires_grad=True)
    wq = mk((D, D), 0.03)
    bq = mk((1, D), 0.02)
    wk = mk((D, D), 0.03)
    bk = mk((1, D), 0.02)
    wv = mk((D, D), 0.03)
    bv = mk((1, D), 0.02)
    ang = torch.randn((T, D // 2), device=dev, dtype=torch.float32) * 0.5
    cos = torch.cos(ang).contiguous()
    sin = torch.sin(ang).contiguous()
    scale = torch.tensor([[[1.0 / math.sqrt(64.0)]]], device=dev, dtype=torch.float32)
    wo = mk((D, D), 0.03)
    bo = mk((1, D), 0.02)
    ls1 = torch.full((1, D), 0.15, device=dev, dtype=torch.float32, requires_grad=True)
    ln2_w = torch.ones((1, D), device=dev, dtype=torch.float32, requires_grad=True)
    ln2_b = torch.zeros((1, D), device=dev, dtype=torch.float32, requires_grad=True)
    w1 = mk((M, D), 0.03)
    b1 = mk((1, M), 0.02)
    w2 = mk((D, M), 0.03)
    b2 = mk((1, D), 0.02)
    ls2 = torch.full((1, D), 0.15, device=dev, dtype=torch.float32, requires_grad=True)

    all_inputs = [
        x, ln1_w, ln1_b, wq, bq, wk, bk, wv, bv, cos, sin, scale,
        wo, bo, ls1, ln2_w, ln2_b, w1, b1, w2, b2, ls2,
    ]
    # Differentiate wrt ALL 19 trainable tensors (x + all weights/biases/scales; exclude cos/sin/scale)
    wrt_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]

    # Reference FP32 PyTorch exact loss & grads
    ref_inputs = [t.detach().clone().requires_grad_(i in wrt_indices) for i, t in enumerate(all_inputs)]
    ref_loss = pytorch_dinov3_block_loss(*ref_inputs, use_amp=False)
    ref_loss.backward()
    ref_grads = [ref_inputs[i].grad.detach().clone() for i in wrt_indices]

    # Compile pure `.str` through strata-autodiff + M39 TC fusion + CUDA Graph (with remat cap!)
    # Measure honest physical GPU VRAM before/after Strata compile & capture!
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_before_strata = torch.cuda.mem_get_info()[0]

    compiled = strata_torch.compile_autograd(
        src,
        "dinov3_vit_b16_loss",
        wrt_indices,
        vram_cap_bytes=8 * 1024 * 1024,
        tc=True,
        use_cuda_graph=True,
    )
    strata_inputs = [t.detach().clone() for t in all_inputs]
    out_tensors = [
        torch.empty((1, 1), dtype=torch.float32, device=dev),
        *[torch.empty_like(strata_inputs[i]) for i in wrt_indices],
    ]
    st_loss, st_grads = compiled.run_torch(strata_inputs, out_tensors=out_tensors)
    torch.cuda.synchronize()
    vram_after_strata = torch.cuda.mem_get_info()[0]
    stats = compiled.stats()

    loss_err = float((st_loss - ref_loss.detach()).abs().max().item())
    max_grad_err = max(float((sg - rg).abs().max().item()) for sg, rg in zip(st_grads, ref_grads))
    print(f"  Compiler stats: {stats}")
    print(f"  Parity vs PyTorch FP32: loss_err={loss_err:.3e}, max_grad_err={max_grad_err:.3e}")
    is_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    assert loss_err <= (1.5e-2 if is_bf16 else 2e-3), f"DINOv3 native .str loss parity failed: {loss_err}"
    assert max_grad_err <= (2.5e-2 if is_bf16 else 5e-3), f"DINOv3 native .str grad parity failed: {max_grad_err}"
    assert stats["tc_clusters"] >= 10, f"expected >= 10 synthesized TC clusters, got {stats}"
    assert stats["cuda_graph_nodes"] > 0, f"expected captured CUDA Graph, got {stats}"

    strata_ms = bench_cuda_ms(lambda: compiled.run_torch(strata_inputs, out_tensors=out_tensors))
    out_bytes = sum(t.numel() * t.element_size() for t in out_tensors)
    strata_arena_mib = stats["arena_slab_bytes"] / (1024 * 1024)
    strata_work_mib = (stats["arena_slab_bytes"] + out_bytes) / (1024 * 1024)
    strata_phys_mib = max(0, vram_before_strata - vram_after_strata) / (1024 * 1024)

    # Free Strata compiled graph before measuring PyTorch peak VRAM cleanly!
    compiled.close()
    del out_tensors, strata_inputs
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Race PyTorch 2.6 FP16 + cuBLAS + SDPA (exact same inputs & wrt grads!)
    pt_inputs = [t.detach().clone().requires_grad_(i in wrt_indices) for i, t in enumerate(all_inputs)]
    base_pt_mem = torch.cuda.memory_allocated()

    def pt_step():
        for i in wrt_indices:
            pt_inputs[i].grad = None
        l = pytorch_dinov3_block_loss(*pt_inputs, use_amp=True)
        l.backward()

    pt_step()
    torch.cuda.synchronize()
    pt_peak_work_mib = (torch.cuda.max_memory_allocated() - base_pt_mem) / (1024 * 1024)
    pt_ms = bench_cuda_ms(pt_step)

    speedup = pt_ms / strata_ms
    vram_ratio = pt_peak_work_mib / max(strata_work_mib, 0.01)
    print(
        f"  LIVE RACE (Fwd+Bwd): Strata `.str` = {strata_ms:.3f} ms (total_work={strata_work_mib:.1f} MiB "
        f"[arena={strata_arena_mib:.1f} + grads={out_bytes / (1024*1024):.1f}], phys_delta={strata_phys_mib:.1f} MiB) "
        f"vs PyTorch 2.6 FP16+SDPA = {pt_ms:.3f} ms (total_work={pt_peak_work_mib:.1f} MiB) "
        f"-> {speedup:.2f}x faster, {vram_ratio:.2f}x less VRAM!"
    )
    return {
        "block": "dinov3_vit_b16_native_str",
        "strata_ms": strata_ms,
        "pytorch_ms": pt_ms,
        "speedup": speedup,
        "strata_work_mib": strata_work_mib,
        "pytorch_work_mib": pt_peak_work_mib,
        "vram_ratio": vram_ratio,
        "loss_err": loss_err,
        "max_grad_err": max_grad_err,
        "stats": stats,
    }


def race_hybrid_moe_native_str() -> dict:
    print("\n=== [2] Pure `.str` Native Hybrid Sparse Ternary MoE + Recurrence Block (T=256, D=512, H=1024, E=8) ===")
    src = (REPO_ROOT / "examples" / "hybrid_moe_block_native.str").read_text(encoding="utf-8")
    torch.manual_seed(123)
    dev = torch.device("cuda")
    T, D, H, E = 256, 512, 1024, 8

    def mk(shape, scale=0.04, grad=True):
        t = (torch.randn(shape, device=dev, dtype=torch.float32) * scale).contiguous()
        t.requires_grad_(grad)
        return t

    x = mk((T, D), 0.3)
    norm1_w = torch.ones((1, D), device=dev, dtype=torch.float32, requires_grad=True)
    w_in = mk((D, D), 0.03)
    w_rec = mk((D, D), 0.03)
    b_rec = mk((1, D), 0.02)
    w_g = mk((D, D), 0.03)
    w_o = mk((D, D), 0.03)
    norm2_w = torch.ones((1, D), device=dev, dtype=torch.float32, requires_grad=True)
    w_router = mk((D, E), 0.05)
    # Keep ternary weights away from +/-0.5 boundary so PyTorch & Strata pick identical trits!
    raw_g = torch.randint(0, 3, (E, D, H), device=dev, dtype=torch.int32)
    moe_wg = torch.where(raw_g == 0, -0.85, torch.where(raw_g == 1, 0.05, 0.85)).float().requires_grad_(True)
    raw_u = torch.randint(0, 3, (E, D, H), device=dev, dtype=torch.int32)
    moe_wu = torch.where(raw_u == 0, -0.85, torch.where(raw_u == 1, 0.05, 0.85)).float().requires_grad_(True)
    # Unit-variance down projection so `loss ~ O(1)` (matching standard MoE initialization)
    moe_wd = mk((E, H, D), 0.002)

    all_inputs = [x, norm1_w, w_in, w_rec, b_rec, w_g, w_o, norm2_w, w_router, moe_wg, moe_wu, moe_wd]
    wrt_indices = list(range(len(all_inputs)))

    # Reference FP32 PyTorch exact loss & grads
    ref_inputs = [t.detach().clone().requires_grad_(True) for t in all_inputs]
    ref_loss = pytorch_hybrid_moe_block_loss(*ref_inputs, use_amp=False)
    ref_loss.backward()
    ref_grads = [t.grad.detach().clone() for t in ref_inputs]

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_before_strata = torch.cuda.mem_get_info()[0]

    compiled = strata_torch.compile_autograd(
        src,
        "hybrid_moe_block_loss",
        wrt_indices,
        vram_cap_bytes=8 * 1024 * 1024,
        tc=True,
        use_cuda_graph=True,
    )
    strata_inputs = [t.detach().clone() for t in all_inputs]
    out_tensors = [
        torch.empty((1, 1), dtype=torch.float32, device=dev),
        *[torch.empty_like(t) for t in strata_inputs],
    ]
    st_loss, st_grads = compiled.run_torch(strata_inputs, out_tensors=out_tensors)
    torch.cuda.synchronize()
    vram_after_strata = torch.cuda.mem_get_info()[0]
    stats = compiled.stats()

    loss_err = float((st_loss - ref_loss.detach()).abs().max().item())
    loss_rel = loss_err / max(float(ref_loss.detach().abs().item()), 1e-6)
    grad_errs = [float((sg - rg).abs().max().item()) for sg, rg in zip(st_grads, ref_grads)]
    max_grad_err = max(grad_errs)
    print(f"  Compiler stats: {stats}")
    print(
        f"  Parity vs PyTorch FP32: ref_loss={float(ref_loss.item()):.4f}, "
        f"loss_err={loss_err:.3e} (rel={loss_rel:.3e}), max_grad_err={max_grad_err:.3e}"
    )
    is_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    assert loss_err <= (1.5e-2 if is_bf16 else 2e-3), f"Hybrid MoE native .str loss parity failed: {loss_err}"
    assert max_grad_err <= (2.5e-2 if is_bf16 else 5e-3), f"Hybrid MoE native .str grad parity failed: {max_grad_err} ({grad_errs})"
    assert stats["tc_clusters"] >= 8, f"expected >= 8 synthesized TC clusters, got {stats}"

    strata_ms = bench_cuda_ms(lambda: compiled.run_torch(strata_inputs, out_tensors=out_tensors))
    out_bytes = sum(t.numel() * t.element_size() for t in out_tensors)
    strata_arena_mib = stats["arena_slab_bytes"] / (1024 * 1024)
    strata_work_mib = (stats["arena_slab_bytes"] + out_bytes) / (1024 * 1024)
    strata_phys_mib = max(0, vram_before_strata - vram_after_strata) / (1024 * 1024)

    compiled.close()
    del out_tensors, strata_inputs
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    pt_inputs = [t.detach().clone().requires_grad_(True) for t in all_inputs]
    base_pt_mem = torch.cuda.memory_allocated()

    def pt_step():
        for t in pt_inputs:
            t.grad = None
        l = pytorch_hybrid_moe_block_loss(*pt_inputs, use_amp=True)
        l.backward()

    pt_step()
    torch.cuda.synchronize()
    pt_peak_work_mib = (torch.cuda.max_memory_allocated() - base_pt_mem) / (1024 * 1024)
    pt_ms = bench_cuda_ms(pt_step)

    speedup = pt_ms / strata_ms
    vram_ratio = pt_peak_work_mib / max(strata_work_mib, 0.01)
    print(
        f"  LIVE RACE (Fwd+Bwd): Strata `.str` = {strata_ms:.3f} ms (total_work={strata_work_mib:.1f} MiB "
        f"[arena={strata_arena_mib:.1f} + grads={out_bytes / (1024*1024):.1f}], phys_delta={strata_phys_mib:.1f} MiB) "
        f"vs PyTorch 2.6 FP16 = {pt_ms:.3f} ms (total_work={pt_peak_work_mib:.1f} MiB) "
        f"-> {speedup:.2f}x faster, {vram_ratio:.2f}x less VRAM!"
    )
    return {
        "block": "hybrid_moe_block_native_str",
        "strata_ms": strata_ms,
        "pytorch_ms": pt_ms,
        "speedup": speedup,
        "strata_work_mib": strata_work_mib,
        "strata_arena_mib": strata_arena_mib,
        "strata_phys_mib": strata_phys_mib,
        "pytorch_work_mib": pt_peak_work_mib,
        "vram_ratio": vram_ratio,
        "loss_err": loss_err,
        "max_grad_err": max_grad_err,
        "stats": stats,
    }


def main() -> None:
    print(f"Device: {torch.cuda.get_device_name(0)} | strata_torch: {strata_torch.__file__}")
    r1 = race_dinov3_native_str()
    r2 = race_hybrid_moe_native_str()

    out_path = REPO_ROOT / "bench" / "results" / "m39_native_str_blocks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"dinov3": r1, "hybrid_moe": r2}, indent=2), encoding="utf-8")

    assert r1["speedup"] > 1.0, f"DINOv3 native .str must beat PyTorch 2.6! Got {r1['speedup']:.2f}x"
    assert r1["strata_work_mib"] < r1["pytorch_work_mib"], (
        f"DINOv3 native .str must use less VRAM than PyTorch! "
        f"{r1['strata_work_mib']:.1f} vs {r1['pytorch_work_mib']:.1f} MiB"
    )
    assert r2["speedup"] > 1.0, f"Hybrid MoE native .str must beat PyTorch 2.6! Got {r2['speedup']:.2f}x"
    assert r2["strata_work_mib"] < r2["pytorch_work_mib"], (
        f"Hybrid MoE native .str must use less VRAM than PyTorch! "
        f"{r2['strata_work_mib']:.1f} vs {r2['pytorch_work_mib']:.1f} MiB"
    )
    print("\nALL M39 PURE `.str` NATIVE ARCHITECTURE RACES PASSED!")


if __name__ == "__main__":
    main()
