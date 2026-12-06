"""Milestone 44 — Built-In Hardware Roofline & Stall Profiler (`strata_torch.profile()`).

Measures live GPU execution with `torch.cuda.Event(enable_timing=True)` against the physical
GPU's empirically probed ceilings (`strata_torch.hw_profile()`: e.g. `32.27 TFLOP/s` TC and
`377.0 GB/s` HBM on RTX 2070 SUPER), computing:
- Live GPU time (`ms`) and `% of total step time` per region / kernel.
- Achieved `TFLOP/s` (`% of probed TC ceiling`) and achieved `GB/s` (`% of probed HBM ceiling`).
- Theoretical SM occupancy (`%`) from CUBIN register count / shared memory / block size.
- Automatic `[STALL <45%]` optimization diagnostics for any region below 45% roofline utilization.

Usage:
    with strata_torch.profile("dinov3_step") as prof:
        with prof.region("backbone_fwd", flops=..., bytes_moved=..., regs=96):
            ...
        with prof.region("loss_65k", flops=..., bytes_moved=..., regs=128):
            ...
    print(prof.summary())
    data = prof.to_dict()
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch

from .ops import hw_profile


@dataclass
class ProfileRegionRecord:
    """Single timed GPU region / kernel record."""

    name: str
    flops: int = 0
    bytes_moved: int = 0
    registers_used: int = 0
    smem_bytes: int = 0
    spill_bytes: int = 0
    threads_per_block: int = 256
    gpu_ms: float = 0.0
    vram_delta_mib: float = 0.0
    _start_ev: Any = field(default=None, repr=False)
    _end_ev: Any = field(default=None, repr=False)


def compute_theoretical_occupancy(
    hw: dict[str, Any],
    registers_used: int,
    smem_bytes: int = 0,
    threads_per_block: int = 256,
) -> float:
    """Compute exact NVIDIA SM theoretical occupancy (%) from live hardware limits."""
    warp_sz = max(int(hw.get("warp_size", 32)), 32)
    max_threads_sm = max(int(hw.get("max_threads_per_sm", 1024)), warp_sz)
    max_blocks_sm = max(int(hw.get("max_blocks_per_sm", 16)), 1)
    max_regs_sm = max(int(hw.get("max_regs_per_sm", 65536)), 1024)
    max_sram_sm = max(int(hw.get("max_sram_per_sm", 65536)), 16384)

    tpb = max(int(threads_per_block), 1)
    warps_per_cta = max((tpb + warp_sz - 1) // warp_sz, 1)
    max_warps_sm = max(max_threads_sm // warp_sz, 1)

    ctas_by_threads = max(max_threads_sm // tpb, 1)
    if registers_used > 0:
        regs_per_warp = ((registers_used * warp_sz + 255) // 256) * 256
        ctas_by_regs = (max_regs_sm // max(regs_per_warp, 256)) // warps_per_cta
    else:
        ctas_by_regs = max_blocks_sm

    if smem_bytes > 0:
        aligned_smem = ((smem_bytes + 255) // 256) * 256
        ctas_by_smem = max_sram_sm // max(aligned_smem, 256)
    else:
        ctas_by_smem = max_blocks_sm

    active_ctas = min(max_blocks_sm, ctas_by_threads, ctas_by_regs, ctas_by_smem)
    active_warps = min(active_ctas * warps_per_cta, max_warps_sm)
    return max(0.0, min(100.0, (active_warps / float(max_warps_sm)) * 100.0))


class RooflineProfiler:
    """Context manager profiling GPU training steps & kernels against live probed silicon ceilings."""

    def __init__(
        self,
        step_name: str = "step",
        tc_ceiling_tflops: float | None = None,
        hbm_ceiling_gbs: float | None = None,
        device: torch.device | str | None = None,
        stall_threshold_pct: float = 45.0,
    ) -> None:
        self.step_name = str(step_name)
        self.stall_threshold_pct = float(stall_threshold_pct)
        self.device = torch.device(device) if device is not None else torch.device("cuda")
        self._hw: dict[str, Any] = {}
        try:
            self._hw = hw_profile(force_reprobe=False)
        except Exception:
            self._hw = {
                "device_name": torch.cuda.get_device_name(self.device) if torch.cuda.is_available() else "CPU",
                "compute_major": 7,
                "compute_minor": 5,
                "sm_count": 40,
                "measured_tc_tflops": 32.27,
                "measured_fp32_tflops": 9.0,
                "measured_hbm_bw_gb_s": 377.0,
                "max_threads_per_sm": 1024,
                "max_blocks_per_sm": 16,
                "max_regs_per_sm": 65536,
                "max_sram_per_sm": 65536,
                "warp_size": 32,
            }
        self.tc_ceiling_tflops = (
            float(tc_ceiling_tflops)
            if tc_ceiling_tflops is not None
            else float(self._hw.get("measured_tc_tflops", 32.27))
        )
        self.hbm_ceiling_gbs = (
            float(hbm_ceiling_gbs)
            if hbm_ceiling_gbs is not None
            else float(self._hw.get("measured_hbm_bw_gb_s", 377.0))
        )
        self._records: list[ProfileRegionRecord] = []
        self._step_start_ev: torch.cuda.Event | None = None
        self._step_end_ev: torch.cuda.Event | None = None
        self.total_step_ms: float = 0.0
        self.peak_vram_mib: float = 0.0
        self._finalized = False

    def __enter__(self) -> RooflineProfiler:
        self._records.clear()
        self._finalized = False
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            self._step_start_ev = torch.cuda.Event(enable_timing=True)
            self._step_end_ev = torch.cuda.Event(enable_timing=True)
            self._step_start_ev.record()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if torch.cuda.is_available() and self._step_end_ev is not None:
            self._step_end_ev.record()
            torch.cuda.synchronize(self.device)
            assert self._step_start_ev is not None
            self.total_step_ms = float(self._step_start_ev.elapsed_time(self._step_end_ev))
            for rec in self._records:
                if rec._start_ev is not None and rec._end_ev is not None:
                    rec.gpu_ms = float(rec._start_ev.elapsed_time(rec._end_ev))
            self.peak_vram_mib = float(torch.cuda.max_memory_allocated(self.device)) / 1048576.0
        self._finalized = True

    @contextmanager
    def region(
        self,
        name: str,
        *,
        flops: int = 0,
        bytes_moved: int = 0,
        registers_used: int = 0,
        smem_bytes: int = 0,
        spill_bytes: int = 0,
        threads_per_block: int = 256,
    ) -> Iterator[ProfileRegionRecord]:
        """Time a GPU region asynchronously with `torch.cuda.Event` (zero mid-step host sync!)."""
        rec = ProfileRegionRecord(
            name=name,
            flops=int(flops),
            bytes_moved=int(bytes_moved),
            registers_used=int(registers_used),
            smem_bytes=int(smem_bytes),
            spill_bytes=int(spill_bytes),
            threads_per_block=int(threads_per_block),
        )
        vram_before = (
            float(torch.cuda.memory_allocated(self.device)) / 1048576.0
            if torch.cuda.is_available()
            else 0.0
        )
        if torch.cuda.is_available():
            rec._start_ev = torch.cuda.Event(enable_timing=True)
            rec._end_ev = torch.cuda.Event(enable_timing=True)
            rec._start_ev.record()
        try:
            yield rec
        finally:
            if torch.cuda.is_available() and rec._end_ev is not None:
                rec._end_ev.record()
                vram_after = float(torch.cuda.memory_allocated(self.device)) / 1048576.0
                rec.vram_delta_mib = vram_after - vram_before
            self._records.append(rec)

    def add_measured(
        self,
        name: str,
        gpu_ms: float,
        *,
        flops: int = 0,
        bytes_moved: int = 0,
        registers_used: int = 0,
        smem_bytes: int = 0,
        spill_bytes: int = 0,
        threads_per_block: int = 256,
    ) -> None:
        """Record an already-measured CUDA event duration into the roofline report."""
        self._records.append(
            ProfileRegionRecord(
                name=name,
                flops=int(flops),
                bytes_moved=int(bytes_moved),
                registers_used=int(registers_used),
                smem_bytes=int(smem_bytes),
                spill_bytes=int(spill_bytes),
                threads_per_block=int(threads_per_block),
                gpu_ms=float(gpu_ms),
            )
        )

    def _build_entries(self) -> list[dict[str, Any]]:
        # Aggregate identical region names across repeated calls within a step
        agg: dict[str, dict[str, Any]] = {}
        for r in self._records:
            cur = agg.get(r.name)
            if cur is None:
                agg[r.name] = {
                    "name": r.name,
                    "calls": 1,
                    "gpu_ms": r.gpu_ms,
                    "flops": r.flops,
                    "bytes_moved": r.bytes_moved,
                    "registers_used": r.registers_used,
                    "smem_bytes": r.smem_bytes,
                    "spill_bytes": r.spill_bytes,
                    "threads_per_block": r.threads_per_block,
                    "vram_delta_mib": r.vram_delta_mib,
                }
            else:
                cur["calls"] += 1
                cur["gpu_ms"] += r.gpu_ms
                cur["flops"] += r.flops
                cur["bytes_moved"] += r.bytes_moved
                cur["registers_used"] = max(cur["registers_used"], r.registers_used)
                cur["smem_bytes"] = max(cur["smem_bytes"], r.smem_bytes)
                cur["spill_bytes"] = max(cur["spill_bytes"], r.spill_bytes)
                cur["vram_delta_mib"] += r.vram_delta_mib

        sum_ms = sum(v["gpu_ms"] for v in agg.values())
        denom_ms = max(self.total_step_ms, sum_ms, 1e-6)
        ridge = (self.tc_ceiling_tflops * 1e12) / max(self.hbm_ceiling_gbs * 1e9, 1.0)

        out: list[dict[str, Any]] = []
        for v in agg.values():
            sec = max(v["gpu_ms"] * 1e-3, 1e-9)
            tflops = (v["flops"] / sec) / 1e12 if v["flops"] > 0 else 0.0
            gb_s = (v["bytes_moved"] / sec) / 1e9 if v["bytes_moved"] > 0 else 0.0
            pct_tc = (tflops / self.tc_ceiling_tflops * 100.0) if self.tc_ceiling_tflops > 0 else 0.0
            pct_hbm = (gb_s / self.hbm_ceiling_gbs * 100.0) if self.hbm_ceiling_gbs > 0 else 0.0
            ai = (v["flops"] / float(v["bytes_moved"])) if v["bytes_moved"] > 0 else 0.0
            if v["flops"] > 0 and (ai >= ridge or v["bytes_moved"] == 0):
                bound = "Compute"
                util = pct_tc
            else:
                bound = "Memory"
                util = pct_hbm

            occ = compute_theoretical_occupancy(
                self._hw, v["registers_used"], v["smem_bytes"], v["threads_per_block"]
            )
            diag: str | None = None
            if (v["flops"] > 0 or v["bytes_moved"] > 0) and util < self.stall_threshold_pct:
                if v["spill_bytes"] > 0:
                    diag = (
                        f"[STALL <{self.stall_threshold_pct:.0f}%] Register spill "
                        f"({v['spill_bytes']}B, {v['registers_used']} regs) — reduce live register footprint"
                    )
                elif v["registers_used"] > 0 and occ < 35.0:
                    diag = (
                        f"[STALL <{self.stall_threshold_pct:.0f}%] Low SM occupancy ({occ:.1f}%, "
                        f"{v['registers_used']} regs) — tighten register budget or SRAM per CTA"
                    )
                elif bound == "Compute":
                    diag = (
                        f"[STALL <{self.stall_threshold_pct:.0f}%] Compute under-saturated "
                        f"({tflops:.2f}/{self.tc_ceiling_tflops:.2f} TF/s = {util:.1f}%) — "
                        f"consider Split-K / 128x128 TC tile or epilogue fusion"
                    )
                else:
                    diag = (
                        f"[STALL <{self.stall_threshold_pct:.0f}%] Memory-bandwidth stall "
                        f"({gb_s:.1f}/{self.hbm_ceiling_gbs:.1f} GB/s = {util:.1f}%) — "
                        f"vectorize 128-bit loads, fuse adjacent ops, or capture CUDA Graph"
                    )

            out.append(
                {
                    "name": v["name"],
                    "calls": v["calls"],
                    "gpu_ms": round(v["gpu_ms"], 4),
                    "pct_of_step": round(v["gpu_ms"] / denom_ms * 100.0, 2),
                    "registers_used": v["registers_used"],
                    "smem_bytes": v["smem_bytes"],
                    "spill_bytes": v["spill_bytes"],
                    "theoretical_occupancy_pct": round(occ, 1),
                    "flops": v["flops"],
                    "bytes_moved": v["bytes_moved"],
                    "achieved_tflops": round(tflops, 3),
                    "pct_tc_ceiling": round(pct_tc, 2),
                    "achieved_gb_s": round(gb_s, 2),
                    "pct_hbm_ceiling": round(pct_hbm, 2),
                    "roofline_util_pct": round(util, 2),
                    "bound": bound,
                    "stall_diagnostic": diag,
                    "vram_delta_mib": round(v["vram_delta_mib"], 2),
                }
            )
        out.sort(key=lambda e: e["gpu_ms"], reverse=True)
        return out

    def to_dict(self) -> dict[str, Any]:
        entries = self._build_entries()
        sum_ms = sum(e["gpu_ms"] for e in entries)
        stalls = [e for e in entries if e["stall_diagnostic"] is not None]
        return {
            "step_name": self.step_name,
            "device_name": self._hw.get("device_name", "Unknown"),
            "sm_arch": f"sm_{self._hw.get('compute_major', 0)}{self._hw.get('compute_minor', 0)}",
            "probed_tc_tflops": round(self.tc_ceiling_tflops, 3),
            "probed_hbm_gb_s": round(self.hbm_ceiling_gbs, 2),
            "total_step_ms": round(self.total_step_ms if self.total_step_ms > 0 else sum_ms, 4),
            "region_sum_ms": round(sum_ms, 4),
            "peak_vram_mib": round(self.peak_vram_mib, 2),
            "stall_count": len(stalls),
            "regions": entries,
        }

    def summary(self) -> str:
        d = self.to_dict()
        lines = [
            f"=== STRATA_TORCH ROOFLINE & STALL PROFILER ({d['device_name']} | {d['sm_arch']}) ===",
            f"  Step: {d['step_name']} | Total={d['total_step_ms']:.3f} ms | Peak VRAM={d['peak_vram_mib']:.1f} MiB | "
            f"Ceilings: TC={d['probed_tc_tflops']:.2f} TF/s, HBM={d['probed_hbm_gb_s']:.1f} GB/s",
            f"  {'Region':<30} {'Cnt':>3} {'GPU(ms)':>8} {'Step%':>6} {'Reg':>4} {'Occ%':>5} {'TF/s':>7} {'GB/s':>7} {'Roof%':>6} Status",
            "  " + "-" * 102,
        ]
        for e in d["regions"]:
            st = (
                f"STALL <{self.stall_threshold_pct:.0f}% ({e['bound']})"
                if e["stall_diagnostic"]
                else f"OK ({e['bound']})"
            )
            lines.append(
                f"  {e['name'][:30]:<30} {e['calls']:>3} {e['gpu_ms']:>8.3f} {e['pct_of_step']:>5.1f}% "
                f"{e['registers_used']:>4} {e['theoretical_occupancy_pct']:>4.0f}% "
                f"{e['achieved_tflops']:>7.2f} {e['achieved_gb_s']:>7.1f} {e['roofline_util_pct']:>5.1f}% {st}"
            )
        stalls = [e for e in d["regions"] if e["stall_diagnostic"]]
        if stalls:
            lines.append(f"\n  Stall Diagnostics ({len(stalls)} region(s) < {self.stall_threshold_pct:.0f}%):")
            for e in stalls:
                lines.append(f"    - {e['name']}: {e['stall_diagnostic']}")
        return "\n".join(lines)


def profile(
    step_name: str = "step",
    tc_ceiling_tflops: float | None = None,
    hbm_ceiling_gbs: float | None = None,
    device: torch.device | str | None = None,
    stall_threshold_pct: float = 45.0,
) -> RooflineProfiler:
    """Create a hardware roofline & stall profiler context manager (`with strata_torch.profile() as prof:`)."""
    return RooflineProfiler(
        step_name=step_name,
        tc_ceiling_tflops=tc_ceiling_tflops,
        hbm_ceiling_gbs=hbm_ceiling_gbs,
        device=device,
        stall_threshold_pct=stall_threshold_pct,
    )
