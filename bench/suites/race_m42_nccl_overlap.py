#!/usr/bin/env python3
"""Milestone 42 — Native Multi-GPU NCCL / FSDP2+ZeRO-2 Overlapped Collective Benchmark.

- On multi-GPU Linux NVLink nodes (`torch.cuda.device_count() >= 2` via `torchrun`):
  executes real hardware NCCL `all_gather_into_tensor` (FSDP2 weight prefetch) and
  `reduce_scatter_tensor` (ZeRO-2 grad drain) on a dedicated high-priority CUDA stream
  overlapped directly with Tensor Core GEMM backward `dW` execution.
- On single-GPU workstations:
  verifies multi-stream high-priority compute/comm overlap (`torch.cuda.Stream(priority=-1)`)
  and emits `bench/results/m42_nccl_overlap.json`.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS_PATH = REPO_ROOT / "bench" / "results" / "m42_nccl_overlap.json"


def _run_distributed_nccl() -> dict:
    import torch
    import torch.distributed as dist

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)

    layers = 8
    d = 4096
    m = 1024
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16
    shard_elems = (d * d) // world
    comm_stream = torch.cuda.Stream(device=dev, priority=-1)
    comp_stream = torch.cuda.current_stream(dev)

    x = torch.randn((m, d), dtype=dtype, device=dev)
    dy = torch.randn((m, d), dtype=dtype, device=dev)
    w_shards = [torch.randn((shard_elems,), dtype=dtype, device=dev) for _ in range(layers)]
    w_full = [torch.empty((d * d,), dtype=dtype, device=dev) for _ in range(layers)]
    dw_full = [torch.empty((d, d), dtype=dtype, device=dev) for _ in range(layers)]
    dw_shards = [torch.empty((shard_elems,), dtype=dtype, device=dev) for _ in range(layers)]
    ev_pf = [torch.cuda.Event() for _ in range(layers)]
    ev_gr = [torch.cuda.Event() for _ in range(layers)]

    def run_step(overlapped: bool) -> float:
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        with torch.cuda.stream(comm_stream):
            dist.all_gather_into_tensor(w_full[0], w_shards[0])
            ev_pf[0].record(comm_stream)
        if not overlapped:
            comm_stream.synchronize()
        for l in range(layers):
            comp_stream.wait_event(ev_pf[l])
            if l + 1 < layers:
                with torch.cuda.stream(comm_stream):
                    dist.all_gather_into_tensor(w_full[l + 1], w_shards[l + 1])
                    ev_pf[l + 1].record(comm_stream)
                if not overlapped:
                    comm_stream.synchronize()
            _ = x @ w_full[l].view(d, d)
            if not overlapped:
                comp_stream.synchronize()
        for l in range(layers - 1, -1, -1):
            torch.mm(x.t(), dy, out=dw_full[l])
            ev_gr[l].record(comp_stream)
            if not overlapped:
                comp_stream.synchronize()
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_gr[l])
                dist.reduce_scatter_tensor(dw_shards[l], dw_full[l].view(-1))
            if not overlapped:
                comm_stream.synchronize()
        torch.cuda.synchronize(dev)
        return (time.perf_counter() - t0) * 1000.0

    # Warmup
    _ = run_step(True)
    iters = 10
    ov_ms = sum(run_step(True) for _ in range(iters)) / iters
    seq_ms = sum(run_step(False) for _ in range(iters)) / iters
    res = {
        "mode": "nccl_multi_gpu",
        "world_size": world,
        "gpu": torch.cuda.get_device_name(dev),
        "layers": layers,
        "dim": d,
        "overlapped_ms": round(ov_ms, 3),
        "sequential_ms": round(seq_ms, 3),
        "overlap_speedup": round(seq_ms / max(ov_ms, 1e-6), 3),
    }
    if rank == 0:
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"[M42 NCCL {world}x {res['gpu']}] overlapped={ov_ms:.3f} ms vs sequential={seq_ms:.3f} ms "
            f"-> {res['overlap_speedup']:.2f}x"
        )
    dist.destroy_process_group()
    return res


def _run_single_gpu_multistream() -> dict:
    import torch

    dev = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16
    layers = 6
    d = 1024
    m = 512
    comm_stream = torch.cuda.Stream(device=dev, priority=-1)
    comp_stream = torch.cuda.current_stream(dev)
    x = torch.randn((m, d), dtype=dtype, device=dev)
    dy = torch.randn((m, d), dtype=dtype, device=dev)
    w_src = [torch.randn((d, d), dtype=dtype, device=dev) for _ in range(layers)]
    w_dst = [torch.empty((d, d), dtype=dtype, device=dev) for _ in range(layers)]
    dw_buf = [torch.empty((d, d), dtype=dtype, device=dev) for _ in range(layers)]
    dw_out = [torch.empty((d, d), dtype=dtype, device=dev) for _ in range(layers)]
    ev_pf = [torch.cuda.Event() for _ in range(layers)]
    ev_gr = [torch.cuda.Event() for _ in range(layers)]

    def run_step(overlapped: bool) -> float:
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(dev)
        s_ev.record(comp_stream)
        with torch.cuda.stream(comm_stream):
            w_dst[0].copy_(w_src[0])
            ev_pf[0].record(comm_stream)
        if not overlapped:
            comm_stream.synchronize()
        for l in range(layers):
            comp_stream.wait_event(ev_pf[l])
            if l + 1 < layers:
                with torch.cuda.stream(comm_stream):
                    w_dst[l + 1].copy_(w_src[l + 1])
                    ev_pf[l + 1].record(comm_stream)
                if not overlapped:
                    comm_stream.synchronize()
            torch.mm(x.t(), dy, out=dw_buf[l])
            ev_gr[l].record(comp_stream)
            if not overlapped:
                comp_stream.synchronize()
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_gr[l])
                dw_out[l].copy_(dw_buf[l])
            if not overlapped:
                comm_stream.synchronize()
        comp_stream.wait_stream(comm_stream)
        e_ev.record(comp_stream)
        torch.cuda.synchronize(dev)
        return float(s_ev.elapsed_time(e_ev))

    _ = run_step(True)
    iters = 20
    ov_ms = sum(run_step(True) for _ in range(iters)) / iters
    seq_ms = sum(run_step(False) for _ in range(iters)) / iters
    res = {
        "mode": "single_gpu_high_priority_stream_overlap",
        "world_size": 1,
        "gpu": torch.cuda.get_device_name(dev),
        "layers": layers,
        "dim": d,
        "overlapped_ms": round(ov_ms, 3),
        "sequential_ms": round(seq_ms, 3),
        "overlap_speedup": round(seq_ms / max(ov_ms, 1e-6), 3),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[M42 High-Priority Stream Overlap ({res['gpu']})] overlapped={ov_ms:.3f} ms vs "
        f"sequential={seq_ms:.3f} ms -> {res['overlap_speedup']:.2f}x"
    )
    return res


def main() -> int:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        _run_distributed_nccl()
    else:
        _run_single_gpu_multistream()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
