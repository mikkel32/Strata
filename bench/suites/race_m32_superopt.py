#!/usr/bin/env python3
"""M32 Live Silicon Introspection, Evolutionary Superoptimizer & VRAM Planner Python Smoke."""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))


def main() -> int:
    import strata_torch

    prof = strata_torch.hw_profile(force_reprobe=False)
    assert prof["sm_count"] >= 1
    assert prof["measured_hbm_bw_gb_s"] >= 100.0
    assert prof["measured_tc_tflops"] > prof["measured_fp32_tflops"]
    print(
        f"[M32 PY HW-PROBE] {prof['device_name']} (sm_{prof['compute_major']}{prof['compute_minor']}, "
        f"{prof['sm_count']} SMs, L2={prof['l2_cache_bytes']//(1024*1024)} MiB, "
        f"HBM={prof['measured_hbm_bw_gb_s']:.1f} GB/s, L2={prof['measured_l2_bw_gb_s']:.1f} GB/s, "
        f"TC={prof['measured_tc_tflops']:.2f} TF/s)"
    )

    plan = strata_torch.plan_vram_dinov3(target_global_batch=32, safety_fraction=0.90)
    assert plan["total_vram_mib"] <= plan["budget_vram_mib"]
    print(
        f"[M32 PY VRAM PLAN] DINOv3 ViT-B/16: micro_batch={plan['micro_batch_size']} "
        f"accum={plan['grad_accum_steps']} ckpt={plan['checkpoint_policy']} "
        f"peak={plan['total_vram_mib']:.1f}/{plan['budget_vram_mib']:.1f} MiB"
    )

    res = strata_torch.autotune_for_device(
        shapes=[(64, 4096, 1024), (2560, 768, 3072)], budget_ms=2500, force=False
    )
    assert len(res["schedules"]) == 2
    for s in res["schedules"]:
        assert s["measured_us"] > 0 and s["achieved_tflops"] > 1.0
        print(
            f"[M32 PY SUPEROPT {s['shape']}] winner={s['winner']} "
            f"{s['measured_us']:.1f} us ({s['achieved_tflops']:.2f} TF/s, "
            f"regs={s['registers_used']}, occ={s['ctas_per_sm']} CTA/SM, wave={s['wave_efficiency']:.2f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
