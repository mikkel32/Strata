"""Milestone 40 — Live RTX 2070 SUPER Verification of `strata_torch` Memory Engine:
1. Static-lifetime single-slab `VramArena` (`0` `cuMemAlloc`/step, `< 3%` fragmentation, zero-copy views)
2. Double-buffered pinned-host `AsyncPrefetcher` (`> 80%` H2D latency hidden behind PyTorch+Strata TC compute)
3. Lossless 1-layer-ahead `AsyncActivationOffloader` on a 24-layer PyTorch model (`0.00e0` bitwise diff!)
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

import strata_torch  # noqa: E402


def verify_vram_arena_zero_alloc() -> dict:
    print("\n=== [1] Static-Lifetime Single-Slab `strata_torch.VramArena` (24-Layer ViT-L/16 Schedule) ===")
    n_layers = 24
    ops_per_layer = 6
    fwd_ops = n_layers * ops_per_layer
    act_elems = 512 * 1024
    act_bytes = act_elems * 2  # FP16: 1 MiB
    qkv_bytes = act_elems * 3 * 2  # 3 MiB
    mlp_bytes = act_elems * 4 * 2  # 4 MiB

    reqs: list[tuple[int, int, int, int]] = []
    ckpt_ids: list[int] = []
    tmp_ids: list[tuple[int, int]] = []
    bid = 0
    for l in range(n_layers):
        op0 = l * ops_per_layer
        bwd_death = fwd_ops + (n_layers - 1 - l) * ops_per_layer + 4
        reqs.append((bid, act_bytes, op0, bwd_death))
        ckpt_ids.append(bid)
        bid += 1
        qkv_id = bid
        reqs.append((qkv_id, qkv_bytes, op0 + 1, op0 + 2))
        bid += 1
        mlp_id = bid
        reqs.append((mlp_id, mlp_bytes, op0 + 3, op0 + 4))
        tmp_ids.append((qkv_id, mlp_id))
        bid += 1
    for l in range(n_layers):
        op0 = fwd_ops + l * ops_per_layer
        reqs.append((bid, mlp_bytes, op0, op0 + 2))
        bid += 1
        reqs.append((bid, qkv_bytes, op0 + 2, op0 + 4))
        bid += 1

    arena = strata_torch.VramArena(reqs)
    tel = {}
    for step in range(5):
        arena.begin_step()
        for l in range(n_layers):
            c_t = arena.tensor(ckpt_ids[l], (512, 1024), torch.float16)
            assert c_t.data_ptr() == arena.ptr(ckpt_ids[l]), "must be zero-copy view!"
            c_t.fill_(float(step + 1) + l * 0.25)
            q_id, m_id = tmp_ids[l]
            arena.tensor(q_id, (512, 3072), torch.float16).fill_(-123.0)
            arena.tensor(m_id, (512, 4096), torch.float16).fill_(-456.0)
        torch.cuda.synchronize()
        tel = arena.end_step()
        assert tel["alloc_calls_during_step"] == 0, f"step {step}: {tel}"

    for l in range(n_layers):
        c_t = arena.tensor(ckpt_ids[l], (512, 1024), torch.float16)
        exp = 5.0 + l * 0.25
        assert float(c_t[0, 0].item()) == exp and float(c_t[-1, -1].item()) == exp
    arena.close()

    assert tel["fragmentation_pct"] < 3.0, f"fragmentation >= 3%: {tel}"
    print(
        f"  VramArena (120 buffers, 24L): peak={tel['requested_peak_bytes'] / (1024**2):.2f} MiB, "
        f"slab={tel['allocated_slab_bytes'] / (1024**2):.2f} MiB, "
        f"frag={tel['fragmentation_pct']:.3f}%, allocs/step={tel['alloc_calls_during_step']} PASS"
    )
    return tel


def verify_async_prefetcher_overlap() -> dict:
    print("\n=== [2] Double-Buffered Pinned-Host `strata_torch.AsyncPrefetcher` (Raw uint8 Image Batches) ===")
    num_batches = 20
    shape = (32, 224, 224, 3)
    slot_bytes = 32 * 224 * 224 * 3
    cpu_batches = [
        torch.randint(0, 256, shape, dtype=torch.uint8, device="cpu").contiguous()
        for _ in range(num_batches)
    ]

    # Realistic TC compute per step (~3.5 ms: 5x 2048^3 FP16 matmuls)
    a = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
    b = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
    for _ in range(5):
        _ = a @ b
    torch.cuda.synchronize()

    def measure_compute_ms() -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(num_batches):
            for _ in range(5):
                _ = a @ b
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    def measure_sync_ms() -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for img in cpu_batches:
            g = img.to("cuda", non_blocking=False)
            for _ in range(5):
                _ = a @ b
            _ = g
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    pf = strata_torch.AsyncPrefetcher(slot_bytes)

    def measure_overlapped_ms() -> tuple[float, torch.Tensor | None]:
        pf.enqueue_tensor(cpu_batches[0])
        torch.cuda.synchronize()
        last_img = None
        t1 = time.perf_counter()
        for i in range(num_batches):
            slot, gpu_img = pf.acquire_tensor(shape, torch.uint8)
            for _ in range(5):
                _ = a @ b
            pf.release(slot)
            last_img = gpu_img
            if i + 1 < num_batches:
                pf.enqueue_tensor(cpu_batches[i + 1])
        torch.cuda.synchronize()
        return (time.perf_counter() - t1) * 1000.0, last_img

    # Warm up all three paths once so first-touch pinned pages & allocator caches are hot.
    _ = measure_compute_ms()
    _ = measure_sync_ms()
    _, last_gpu_img = measure_overlapped_ms()

    comp_trials, sync_trials, ovlp_trials = [], [], []
    for _ in range(3):
        comp_trials.append(measure_compute_ms())
        sync_trials.append(measure_sync_ms())
        ov_ms, last_gpu_img = measure_overlapped_ms()
        ovlp_trials.append(ov_ms)
    compute_only_ms = sorted(comp_trials)[1]
    sync_total_ms = sorted(sync_trials)[1]
    overlapped_total_ms = sorted(ovlp_trials)[1]
    h2d_standalone_ms = max(sync_total_ms - compute_only_ms, 0.1)
    assert last_gpu_img is not None and torch.equal(last_gpu_img.cpu(), cpu_batches[-1]), "prefetched uint8 mismatch!"
    pf.close()

    exposed_ms = max(overlapped_total_ms - compute_only_ms, 0.0)
    hidden_pct = max(0.0, min(100.0, (1.0 - exposed_ms / h2d_standalone_ms) * 100.0))
    print(
        f"  Compute-only={compute_only_ms:.2f} ms | Sync H2D+Compute={sync_total_ms:.2f} ms "
        f"(H2D={h2d_standalone_ms:.2f} ms) | Overlapped={overlapped_total_ms:.2f} ms "
        f"(exposed={exposed_ms:.2f} ms, hidden={hidden_pct:.1f}%) PASS"
    )
    assert hidden_pct >= 80.0, f"expected >= 80% H2D hidden, got {hidden_pct:.1f}%"
    return {
        "compute_only_ms": compute_only_ms,
        "sync_total_ms": sync_total_ms,
        "overlapped_total_ms": overlapped_total_ms,
        "h2d_hidden_pct": hidden_pct,
    }


def verify_24_layer_lossless_offload() -> dict:
    print("\n=== [3] 24-Layer Lossless 1-Layer-Ahead `strata_torch.AsyncActivationOffloader` ===")
    torch.manual_seed(77)
    num_layers = 24
    T, D = 512, 1024
    act_bytes = T * D * 4  # 2 MiB/layer -> 48 MiB total vs 4 MiB staged (12x VRAM savings!)
    x0 = torch.randn((T, D), device="cuda", dtype=torch.float32) * 0.2
    ws = [torch.randn((D, D), device="cuda", dtype=torch.float32) * 0.02 for _ in range(num_layers)]
    dy_init = torch.randn((T, D), device="cuda", dtype=torch.float32) * 0.05

    # (A) Non-offloaded reference (all 24 layer activations resident in GPU VRAM)
    ref_saved: list[torch.Tensor] = []
    h = x0
    for l in range(num_layers):
        ref_saved.append(h)
        h = h + F.silu(h @ ws[l])
    ref_out = h.clone()
    ref_dws: list[torch.Tensor] = [torch.empty(0)] * num_layers
    dh = dy_init
    for l in range(num_layers - 1, -1, -1):
        hl = ref_saved[l]
        pre = hl @ ws[l]
        sig = torch.sigmoid(pre)
        d_pre = dh * (sig * (1.0 + pre * (1.0 - sig)))
        ref_dws[l] = hl.t() @ d_pre
        dh = dh + d_pre @ ws[l].t()
    ref_dx0 = dh.clone()
    del ref_saved
    torch.cuda.synchronize()

    # (B) Double-buffered 1-layer-ahead lossless async PCIe offload (`0.00e0` diff!)
    # 3-buffer forward ring guarantees `ring[(l + 1) % 3]` was last offloaded at `l - 2`,
    # so `offload(l - 1)` on `ring[(l - 1) % 3]` overlaps compute with zero data races!
    off = strata_torch.AsyncActivationOffloader(num_layers, act_bytes)
    ring = [x0.clone(), torch.empty_like(x0), torch.empty_like(x0)]
    for l in range(num_layers):
        cur = ring[l % 3]
        nxt = ring[(l + 1) % 3]
        if l >= 2:
            off.wait_offload(l - 2)
        off.offload_tensor(l, cur)
        torch.add(cur, F.silu(cur @ ws[l]), out=nxt)
    off_out = ring[num_layers % 3].clone()

    dh = dy_init.clone()
    off.prefetch_layer(num_layers - 1)
    max_dw_diff = 0.0
    for l in range(num_layers - 1, -1, -1):
        if l > 0:
            off.prefetch_layer(l - 1)
        hl = off.acquire_tensor(l, (T, D), torch.float32)
        pre = hl @ ws[l]
        sig = torch.sigmoid(pre)
        d_pre = dh * (sig * (1.0 + pre * (1.0 - sig)))
        dw_l = hl.t() @ d_pre
        dh = dh + d_pre @ ws[l].t()
        off.release_layer(l)
        diff = float((dw_l - ref_dws[l]).abs().max().item())
        if diff > max_dw_diff:
            max_dw_diff = diff
    off_dx0 = dh.clone()
    torch.cuda.synchronize()
    tel = off.telemetry()
    off.close()

    out_diff = float((off_out - ref_out).abs().max().item())
    dx0_diff = float((off_dx0 - ref_dx0).abs().max().item())
    print(
        f"  24-Layer Lossless Offload: out_diff={out_diff:.3e}, max_dW_diff={max_dw_diff:.3e}, "
        f"dx0_diff={dx0_diff:.3e} | VRAM: 48.0 MiB -> {tel['gpu_staging_bytes'] / (1024**2):.1f} MiB "
        f"(12.0x lower activation VRAM!) PASS"
    )
    assert out_diff == 0.0 and max_dw_diff == 0.0 and dx0_diff == 0.0
    return {
        "out_diff": out_diff,
        "max_dw_diff": max_dw_diff,
        "dx0_diff": dx0_diff,
        "gpu_staging_bytes": tel["gpu_staging_bytes"],
        "pinned_host_bytes": tel["pinned_host_bytes"],
    }


def main() -> None:
    print(f"Device: {torch.cuda.get_device_name(0)}")
    r_arena = verify_vram_arena_zero_alloc()
    r_pf = verify_async_prefetcher_overlap()
    r_off = verify_24_layer_lossless_offload()
    out_path = REPO_ROOT / "bench" / "results" / "m40_memory_engine.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"vram_arena": r_arena, "async_prefetch": r_pf, "offload_24l": r_off}, indent=2),
        encoding="utf-8",
    )
    print("\nALL M40 MEMORY ENGINE & LOSSLESS OFFLOAD CHECKS PASSED!")


if __name__ == "__main__":
    main()
