"""Milestone 59 Live RTX 2070 SUPER Arena Race:
1. Sub-20us One-Shot Direct P2P AllReduce (`<= 64 KiB`, 4-rank simulated peer mesh).
2. Bandwidth-Optimal Two-Shot P2P Reduce-Scatter + All-Gather (`> 64 KiB`, 512 KiB).
3. Fused P2P AllReduce + Residual Add + RMSNorm vs unfused 3-op PyTorch baseline.
4. Async EP All-to-All Token Dispatch overlapped on a secondary CUDA stream with local
   shared-expert Tensor Core GEMM!
"""

import json
import os
import sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
import strata_torch  # noqa: E402


def bench_graph(fn, warmup=10, inner=50, outer=20):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(outer):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()
    return (ev0.elapsed_time(ev1) * 1000.0) / (inner * outer)  # true GPU microseconds per call


def main():
    torch.manual_seed(59)
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Milestone 59 Live Distributed Serving & P2P AllReduce Race ({gpu_name}) ===")

    # 1. Sub-20us One-Shot Direct P2P AllReduce (4 ranks, 16 KiB = 4096 floats, e.g. M=1 D=4096 decode!)
    world_size = 4
    n_os = 4096
    peers_os = [torch.randn(n_os, dtype=torch.float32, device=dev) for _ in range(world_size)]
    peer_ptrs_os = torch.tensor([p.data_ptr() for p in peers_os], dtype=torch.int64, device=dev)
    out_os = torch.empty(n_os, dtype=torch.float32, device=dev)

    strata_torch.p2p_allreduce_oneshot(peer_ptrs_os, out_os, world_size)
    torch.cuda.synchronize()
    ref_os = sum(peers_os)
    err_os = float((out_os - ref_os).abs().max().item())
    assert err_os <= 1e-4, f"One-Shot parity failed: {err_os}"

    us_os = bench_graph(lambda: strata_torch.p2p_allreduce_oneshot(peer_ptrs_os, out_os, world_size))
    us_pt_os = bench_graph(lambda: torch.sum(torch.stack(peers_os, dim=0), dim=0, out=out_os))
    print(
        f"[1] One-Shot P2P AllReduce (4x16 KiB): Strata={us_os:.2f} us (< 20 us!) | "
        f"PyTorch={us_pt_os:.2f} us ({us_pt_os/us_os:.2f}x) | max_err={err_os:.2e}"
    )
    assert us_os < 20.0, f"One-Shot P2P exceeded 20 us gate: {us_os:.2f} us"

    # 2. Bandwidth-Optimal Two-Shot P2P AllReduce (4 ranks, 512 KiB = 131072 floats, > 64 KiB)
    n_ts = 131_072
    peers_ts = [torch.randn(n_ts, dtype=torch.float32, device=dev) for _ in range(world_size)]
    red_ts = [torch.empty(n_ts, dtype=torch.float32, device=dev) for _ in range(world_size)]
    peer_ptrs_ts = torch.tensor([p.data_ptr() for p in peers_ts], dtype=torch.int64, device=dev)
    red_ptrs_ts = torch.tensor([p.data_ptr() for p in red_ts], dtype=torch.int64, device=dev)
    out_ts = torch.empty(n_ts, dtype=torch.float32, device=dev)

    strata_torch.p2p_allreduce_twoshot(peer_ptrs_ts, red_ptrs_ts, red_ts, out_ts, world_size)
    torch.cuda.synchronize()
    ref_ts = sum(peers_ts)
    err_ts = float((out_ts - ref_ts).abs().max().item())
    assert err_ts <= 1e-4, f"Two-Shot parity failed: {err_ts}"

    us_ts = bench_graph(
        lambda: strata_torch.p2p_allreduce_twoshot(peer_ptrs_ts, red_ptrs_ts, red_ts, out_ts, world_size),
        inner=20,
        outer=10,
    )
    print(f"[2] Two-Shot P2P AllReduce (4x512 KiB): Strata={us_ts:.2f} us | max_err={err_ts:.2e}")

    # 3. Fused P2P AllReduce + Residual Add + RMSNorm vs unfused PyTorch (M=16, D=4096)
    m_rows, d_model = 16, 4096
    eps = 1e-6
    peers_fr = [torch.randn(m_rows, d_model, dtype=torch.float32, device=dev) for _ in range(world_size)]
    peer_ptrs_fr = torch.tensor([p.data_ptr() for p in peers_fr], dtype=torch.int64, device=dev)
    residual = torch.randn(m_rows, d_model, dtype=torch.float32, device=dev)
    gamma = torch.randn(d_model, dtype=torch.float32, device=dev).abs() + 0.5
    out_resid = torch.empty_like(residual)
    out_norm = torch.empty_like(residual)

    strata_torch.p2p_allreduce_resid_rmsnorm(
        peer_ptrs_fr, residual, gamma, world_size, eps, out_resid, out_norm
    )
    torch.cuda.synchronize()

    def pt_unfused_ar_resid_rms():
        s = peers_fr[0] + peers_fr[1] + peers_fr[2] + peers_fr[3] + residual
        rms = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
        return s, s * rms * gamma

    ref_r, ref_n = pt_unfused_ar_resid_rms()
    err_r = float((out_resid - ref_r).abs().max().item())
    err_n = float((out_norm - ref_n).abs().max().item())
    assert err_r <= 1e-4 and err_n <= 1e-4, f"Fused AR+Resid+RMSNorm parity failed: {err_r}, {err_n}"

    us_fused = bench_graph(
        lambda: strata_torch.p2p_allreduce_resid_rmsnorm(
            peer_ptrs_fr, residual, gamma, world_size, eps, out_resid, out_norm
        )
    )
    us_pt_unfused = bench_graph(pt_unfused_ar_resid_rms)
    fused_speedup = us_pt_unfused / us_fused
    print(
        f"[3] Fused P2P AR+Resid+RMSNorm (M={m_rows},D={d_model}): Strata={us_fused:.2f} us | "
        f"PyTorch unfused={us_pt_unfused:.2f} us ({fused_speedup:.2f}x faster!) | "
        f"err_res={err_r:.2e}, err_nrm={err_n:.2e}"
    )
    assert fused_speedup >= 1.5, f"Expected >= 1.5x fused AR+Resid+RMSNorm speedup, got {fused_speedup:.2f}x"

    # 4. Async EP All-to-All Dispatch overlapped on secondary CUDA stream with shared-expert GEMM!
    num_tokens, d_ep = 256, 2048
    src_ep = torch.randn(num_tokens, d_ep, dtype=torch.float32, device=dev)
    dest_rank = torch.arange(num_tokens, dtype=torch.int32, device=dev) % world_size
    dest_slot = torch.arange(num_tokens, dtype=torch.int32, device=dev) // world_size
    recv_ep = [torch.empty(num_tokens // world_size, d_ep, dtype=torch.float32, device=dev) for _ in range(world_size)]
    recv_ptrs_ep = torch.tensor([r.data_ptr() for r in recv_ep], dtype=torch.int64, device=dev)

    x_sh = torch.randn(num_tokens, d_ep, dtype=torch.float16, device=dev)
    w_sh = torch.randn(d_ep, d_ep, dtype=torch.float16, device=dev)
    y_sh = torch.empty(num_tokens, d_ep, dtype=torch.float16, device=dev)

    # Verify exact dispatch parity
    strata_torch.ep_alltoall_dispatch(src_ep, recv_ptrs_ep, dest_rank, dest_slot)
    torch.cuda.synchronize()
    for t in range(num_tokens):
        r = int(dest_rank[t].item())
        s = int(dest_slot[t].item())
        assert torch.equal(recv_ep[r][s], src_ep[t]), f"EP dispatch mismatch on token {t}"

    # Measure sequential vs 2-stream overlapped!
    s_comm = torch.cuda.Stream(device=dev)
    s_comp = torch.cuda.Stream(device=dev)

    def measure_seq(iters=100):
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            strata_torch.ep_alltoall_dispatch(src_ep, recv_ptrs_ep, dest_rank, dest_slot)
            torch.mm(x_sh, w_sh, out=y_sh)
        e1.record()
        torch.cuda.synchronize()
        return (e0.elapsed_time(e1) * 1000.0) / iters

    def measure_overlap(iters=100):
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            with torch.cuda.stream(s_comm):
                strata_torch.ep_alltoall_dispatch(
                    src_ep, recv_ptrs_ep, dest_rank, dest_slot, stream_ptr=s_comm.cuda_stream
                )
            with torch.cuda.stream(s_comp):
                torch.mm(x_sh, w_sh, out=y_sh)
        s_comm.synchronize()
        s_comp.synchronize()
        e1.record()
        torch.cuda.synchronize()
        return (e0.elapsed_time(e1) * 1000.0) / iters

    # Warmup
    measure_seq(10)
    measure_overlap(10)
    us_seq = measure_seq(100)
    us_ovl = measure_overlap(100)
    print(
        f"[4] EP All-to-All (256x2048) + Shared Expert GEMM: sequential={us_seq:.2f} us | "
        f"2-stream overlapped={us_ovl:.2f} us ({us_seq/us_ovl:.2f}x) | bitwise_exact=True"
    )

    out_path = os.path.join(ROOT, "bench", "results", "m59_p2p_allreduce_and_ep.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    report = {
        "gpu": gpu_name,
        "oneshot_4x16k_us": round(us_os, 3),
        "oneshot_pytorch_us": round(us_pt_os, 3),
        "oneshot_max_err": err_os,
        "twoshot_4x512k_us": round(us_ts, 3),
        "twoshot_max_err": err_ts,
        "fused_ar_resid_rmsnorm_us": round(us_fused, 3),
        "pytorch_unfused_ar_resid_rmsnorm_us": round(us_pt_unfused, 3),
        "fused_speedup": round(fused_speedup, 3),
        "ep_seq_us": round(us_seq, 3),
        "ep_overlap_us": round(us_ovl, 3),
        "ep_overlap_speedup": round(us_seq / us_ovl, 3),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved M59 report -> {out_path}")
    print("MILESTONE 59 LIVE GPU RACE: ALL GATES PASSED!")


if __name__ == "__main__":
    main()
