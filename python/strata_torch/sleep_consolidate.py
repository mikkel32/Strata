"""Offline Sleep Consolidation (`strata consolidate`) for `GENESIS-1` / `GENESIS-2`.

Distills accumulated `.stgp` (`STGP0001`) Living-Weight session brains permanently back into the
slow Procedural/LUT spine, meta-learned `(W1_init, W2_init)` priors, and optional Layer-2 0-VRAM
Host-RAM Engram using replay-regularized `StrataInventedOptimizer` (`genesis_opt_v1`, M78):

    L_sleep = L_CE(student_OFF, session)
            + kl_weight * KL(p_living_teacher || p_student_OFF)
            + replay_weight * L_CE(student_OFF, general_replay)
            + anchor_weight * ||theta - theta_anchor||_2^2

After sleep consolidation, a BRAND-NEW session with Plasticity OFF (zero `.stgp` loaded) permanently
retains the private session knowledge with near-zero catastrophic forgetting on held-out general data.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if (REPO_ROOT / "bench").is_dir() and str(REPO_ROOT / "bench") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "bench"))

try:
    from genesis_scaling_ladder import (  # noqa: E402
        GenesisScaleModel,
        MemmapBatcher,
        eval_val_ppl,
    )
except ImportError:
    GenesisScaleModel = None  # type: ignore[assignment,misc]
    MemmapBatcher = None  # type: ignore[assignment,misc]

    @torch.no_grad()
    def eval_val_ppl(model: Any, batcher: Any, batch_size: int, n_batches: int, device: torch.device) -> tuple[float, float]:
        model.eval()
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        loss_sum = 0.0
        for _ in range(n_batches):
            xb, yb = batcher.sample(batch_size, device)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss_sum += float(model.forward_loss(xb, yb).item())
            else:
                loss_sum += float(model.forward_loss(xb, yb).item())
        nll = loss_sum / max(1, n_batches)
        return nll, math.exp(min(nll, 20.0))
from strata_torch.genesis import StrataInventedOptimizer  # noqa: E402
from strata_torch.genesis2 import Genesis2HybridModel  # noqa: E402
from strata_torch.stpk_export import (  # noqa: E402
    export_genesis_model_to_stpk,
    read_stgp_plastic_state,
)


def _load_brain_from_pt(pt_path: Path, device: torch.device) -> tuple[Any, dict[str, Any]]:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    # Support `GENESIS-3-350M` checkpoints (`cfg` + `model` + optional `.engram` sidecar)
    if "cfg" in ckpt and "model" in ckpt:
        from strata_torch.genesis3_350m import Genesis3Config350M, Genesis3Model350M

        cfg_350m = Genesis3Config350M(**ckpt["cfg"])
        model = Genesis3Model350M(cfg_350m)
        sd = {k: v.float() if v.dtype == torch.bfloat16 else v for k, v in ckpt["model"].items()}
        model.load_state_dict(sd, strict=True)
        engram_path = pt_path.with_suffix(".engram")
        if model.engram is not None:
            if ckpt.get("engram_host_table") is not None:
                model.engram.host_table.copy_(ckpt["engram_host_table"].float().cpu())
            elif engram_path.is_file():
                with engram_path.open("rb") as f:
                    f.read(64)
                    raw = np.frombuffer(f.read(), dtype=np.float16).reshape(
                        model.engram.num_rows, model.engram.d_engram
                    )
                    model.engram.host_table.copy_(torch.from_numpy(raw.astype(np.float32)))
        return model.to(device), ckpt

    cfg = ckpt["config"]
    arch = str(ckpt.get("arch", cfg.get("arch", "genesis1")))
    engram_rows = int(ckpt.get("engram_rows", 0))
    engram_dim = int(ckpt.get("engram_dim", 64))
    if arch == "genesis2_hybrid":
        model = Genesis2HybridModel(
            d_emb=int(cfg["d_emb"]),
            n_layers=int(cfg["n_layers"]),
            d_model=int(cfg["d_model"]),
            d_ffn=int(cfg["d_ffn"]),
            living_every=int(cfg.get("living_every", 4)),
            proc_kron=int(cfg["proc_kron"]),
            proc_rank=int(cfg["proc_rank"]),
            proc_hbits=int(cfg["proc_hbits"]),
            b_ttt=int(cfg["b_ttt"]),
            engram_rows=engram_rows,
            engram_dim=engram_dim,
        ).to(device)
    else:
        model = GenesisScaleModel(
            d_emb=int(cfg["d_emb"]),
            n_layers=int(cfg["n_layers"]),
            d_model=int(cfg["d_model"]),
            d_ffn=int(cfg["d_ffn"]),
            proc_kron=int(cfg["proc_kron"]),
            proc_rank=int(cfg["proc_rank"]),
            proc_hbits=int(cfg["proc_hbits"]),
            lut_stages=int(cfg["lut_stages"]),
            b_ttt=int(cfg["b_ttt"]),
            engram_rows=engram_rows,
            engram_dim=engram_dim,
        ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    if model.engram is not None and ckpt.get("engram_host_table") is not None:
        model.engram.host_table.copy_(ckpt["engram_host_table"].float().cpu())
    return model, ckpt


def _tokenize_domain_files(corpus_path: Path, enc: tiktoken.Encoding) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split a directory/file into 80% sleep-replay tokens and 20% STRICT held-out eval files."""
    if corpus_path.is_dir():
        files = sorted(p for p in corpus_path.rglob("*.rs") if p.is_file())
        if not files:
            files = sorted(p for p in corpus_path.rglob("*") if p.is_file() and p.suffix in {".py", ".txt", ".md"})
    else:
        files = [corpus_path]

    sleep_ids: list[int] = []
    heldout_ids: list[int] = []
    eot = enc.eot_token
    for idx, fp in enumerate(files):
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        header = f"// FILE: {fp.name}\n"
        ids = enc.encode_ordinary(header + txt) + [eot]
        # Deterministic 5-fold split: every 5th file is STRICTLY held out from sleep training!
        if len(files) >= 5 and (idx % 5 == 4):
            heldout_ids.extend(ids)
        else:
            sleep_ids.extend(ids)

    if not heldout_ids:
        split = max(1, int(len(sleep_ids) * 0.8))
        heldout_ids = sleep_ids[split:]
        sleep_ids = sleep_ids[:split]

    return np.array(sleep_ids, dtype=np.uint16), np.array(heldout_ids, dtype=np.uint16)


class ArrayBatcher:
    def __init__(self, arr: np.ndarray, seq_len: int, seed: int) -> None:
        self.arr = arr
        self.seq_len = int(seq_len)
        self.max_start = max(1, len(arr) - seq_len - 2)
        self.rng = np.random.default_rng(seed)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self.rng.integers(0, self.max_start, size=batch_size)
        xs = np.stack([self.arr[s : s + self.seq_len] for s in starts], axis=0).astype(np.int64)
        ys = np.stack([self.arr[s + 1 : s + 1 + self.seq_len] for s in starts], axis=0).astype(np.int64)
        return (
            torch.from_numpy(xs).to(device, non_blocking=True),
            torch.from_numpy(ys).to(device, non_blocking=True),
        )


@torch.no_grad()
def _apply_stgp_to_model_init(model: Any, stgp: dict[str, Any], alpha: float) -> list[float]:
    """Blend learned `.stgp` `(W1, W2)` into living layers' `(w1_init, w2_init)` with ratio `alpha`."""
    drifts: list[float] = []
    for l_idx, blk in enumerate(model.layers):
        if not hasattr(blk, "w1_init") or l_idx >= len(stgp["ssm_layers"]):
            continue
        h = blk.n_heads
        raw_ssm = stgp["ssm_layers"][l_idx]
        if raw_ssm.size != h * 4 * 32 * 32:
            continue
        ssm = raw_ssm.reshape(h, 4, 32, 32)
        w1_l = torch.from_numpy(ssm[:, 0]).to(device=blk.w1_init.device, dtype=blk.w1_init.dtype)
        w2_l = torch.from_numpy(ssm[:, 1]).to(device=blk.w2_init.device, dtype=blk.w2_init.dtype)
        d_l = float(((w1_l - blk.w1_init).pow(2).mean() + (w2_l - blk.w2_init).pow(2).mean()).sqrt().item())
        drifts.append(d_l)
        if alpha > 0.0:
            blk.w1_init.mul_(1.0 - alpha).add_(w1_l, alpha=alpha)
            blk.w2_init.mul_(1.0 - alpha).add_(w2_l, alpha=alpha)
    return drifts


def run_sleep_consolidation(
    model_pt: Path,
    stgp_path: Path | None,
    session_corpus: Path,
    replay_bin: Path,
    out_stpk: Path,
    steps: int = 80,
    batch_size: int = 4,
    seq_len: int = 256,
    lr: float = 3.5e-4,
    kl_weight: float = 0.30,
    replay_weight: float = 1.25,
    anchor_weight: float = 25.0,
    prior_alpha: float = 0.35,
    seed: int = 2026,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = tiktoken.get_encoding("gpt2")

    student, ckpt = _load_brain_from_pt(model_pt, device)
    teacher, _ = _load_brain_from_pt(model_pt, device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    stgp_meta: dict[str, Any] = {"loaded": False, "layer_l2_drifts": []}
    if stgp_path is not None and stgp_path.is_file():
        stgp = read_stgp_plastic_state(stgp_path)
        # Teacher receives 100% of the learned `.stgp` living weights!
        drifts = _apply_stgp_to_model_init(teacher, stgp, alpha=1.0)
        stgp_meta = {
            "loaded": True,
            "path": str(stgp_path),
            "bytes": stgp["bytes"],
            "seq_len": stgp["seq_len"],
            "sha256": stgp["sha256"],
            "mean_layer_l2_drift": round(float(np.mean(drifts)) if drifts else 0.0, 6),
        }
        print(
            f"[Sleep] Loaded living brain `{stgp_path.name}` (seq_len={stgp['seq_len']:,}, "
            f"mean_L2_drift={stgp_meta['mean_layer_l2_drift']:.5f})",
            flush=True,
        )
    else:
        stgp = None

    # Build strict disjoint sleep-train vs held-out private codebase eval + STRICTLY DISJOINT general FineWeb-Edu replay vs held-out val!
    sleep_arr, heldout_code_arr = _tokenize_domain_files(session_corpus, enc)
    sleep_batcher = ArrayBatcher(sleep_arr, seq_len, seed=seed + 1)
    heldout_code_batcher = ArrayBatcher(heldout_code_arr, seq_len, seed=9901)
    gen_raw = np.memmap(str(replay_bin), dtype=np.uint16, mode="r")
    gen_split = len(gen_raw) // 2
    replay_batcher = ArrayBatcher(np.array(gen_raw[:gen_split], dtype=np.uint16), seq_len, seed=seed + 2)
    val_general_batcher = ArrayBatcher(np.array(gen_raw[gen_split:], dtype=np.uint16), seq_len, seed=9902)

    # BEFORE-SLEEP evaluation (Plasticity OFF = pure slow weights, zero `.stgp`!)
    student.set_plasticity(False)
    _, before_code_ppl = eval_val_ppl(student, heldout_code_batcher, batch_size, 12, device)
    _, before_gen_ppl = eval_val_ppl(student, val_general_batcher, batch_size, 12, device)
    before_code = {"ppl": before_code_ppl}
    before_gen = {"ppl": before_gen_ppl}
    print(
        f"[Sleep BEFORE (Plasticity OFF)] heldout_private_ppl={before_code['ppl']:.2f} "
        f"| general_fineweb_ppl={before_gen['ppl']:.2f}",
        flush=True,
    )

    # Snapshot anchor parameters BEFORE sleep consolidation (EWC-style L2 protection)
    anchor_params = {name: p.detach().clone() for name, p in student.named_parameters()}

    # Step 1: Soft synaptic prior pull of `(w1_init, w2_init)` toward `.stgp` learned brain
    if stgp is not None and prior_alpha > 0.0:
        _apply_stgp_to_model_init(student, stgp, alpha=prior_alpha)

    # Step 2: Replay-regularized `StrataInventedOptimizer` sleep distillation (Plasticity OFF!)
    opt = StrataInventedOptimizer(student.parameters(), lr=lr, weight_decay=0.01)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    t0 = time.perf_counter()

    student.train()
    student.set_plasticity(False)
    teacher.set_plasticity(False)

    for step in range(1, steps + 1):
        frac = step / max(1, steps)
        cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        xs, ys = sleep_batcher.sample(batch_size, device)
        xr, yr = replay_batcher.sample(batch_size, device)

        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_dom = student.forward_loss(xs, ys)
                loss_rep = student.forward_loss(xr, yr)
        else:
            loss_dom = student.forward_loss(xs, ys)
            loss_rep = student.forward_loss(xr, yr)

        # Living-Teacher KL distillation on a sub-slice of tokens (memory-light over V=50,257!)
        loss_kl = loss_dom.new_zeros(())
        if kl_weight > 0.0:
            xs_k = xs[: max(1, batch_size // 2), : min(128, seq_len)]
            with torch.no_grad():
                t_logits = teacher.forward_logits(xs_k).float()
                t_probs = F.softmax(t_logits, dim=-1)
            s_logits = student.forward_logits(xs_k).float()
            loss_kl = F.kl_div(
                F.log_softmax(s_logits, dim=-1), t_probs, reduction="sum"
            ) / float(max(1, xs_k.numel()))

        # Anchor L2 regularization preventing drift away from pre-sleep general knowledge
        loss_anc = loss_dom.new_zeros(())
        if anchor_weight > 0.0:
            anc_sum = loss_dom.new_zeros(())
            n_p = 0
            for name, p in student.named_parameters():
                anc_sum = anc_sum + (p - anchor_params[name]).pow(2).mean()
                n_p += 1
            loss_anc = anc_sum / max(1, n_p)

        loss = loss_dom + kl_weight * loss_kl + replay_weight * loss_rep + anchor_weight * loss_anc
        loss.backward()
        if student.engram is not None:
            student.engram.step_host_table_()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 20 == 0 or step == steps:
            print(
                f"  [Sleep step {step:3d}/{steps}] dom={float(loss_dom):.4f} "
                f"kl={float(loss_kl):.4f} replay={float(loss_rep):.4f} anc={float(loss_anc):.5f}",
                flush=True,
            )

    sleep_wall_s = time.perf_counter() - t0

    # AFTER-SLEEP evaluation (Plasticity OFF = fresh empty session, NO `.stgp` loaded!)
    student.set_plasticity(False)
    _, after_code_ppl = eval_val_ppl(student, heldout_code_batcher, batch_size, 12, device)
    _, after_gen_ppl = eval_val_ppl(student, val_general_batcher, batch_size, 12, device)
    after_code = {"ppl": after_code_ppl}
    after_gen = {"ppl": after_gen_ppl}
    student.set_plasticity(True)

    code_drop_pct = 100.0 * (before_code["ppl"] - after_code["ppl"]) / max(before_code["ppl"], 1e-6)
    gen_delta_pct = 100.0 * (after_gen["ppl"] - before_gen["ppl"]) / max(before_gen["ppl"], 1e-6)
    print(
        f"[Sleep AFTER  (Plasticity OFF)] heldout_private_ppl={after_code['ppl']:.2f} "
        f"({code_drop_pct:+.1f}% retention gain!) | general_fineweb_ppl={after_gen['ppl']:.2f} "
        f"({gen_delta_pct:+.2f}% forgetting delta) | wall={sleep_wall_s:.1f}s",
        flush=True,
    )

    # Save consolidated `.pt` + export production `.stpk` (+ `.engram`)
    out_stpk.parent.mkdir(parents=True, exist_ok=True)
    out_pt = out_stpk.with_suffix(".pt")
    torch.save(
        {
            **ckpt,
            "model_state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
            "engram_host_table": student.engram.host_table.detach().cpu().to(torch.float16)
            if student.engram is not None
            else None,
            "consolidated_from_stgp": str(stgp_path) if stgp_path is not None else None,
        },
        out_pt,
    )
    export_info = export_genesis_model_to_stpk(student, out_stpk, preset="lossless", use_f16_weights=True)

    report = {
        "model_pt": str(model_pt),
        "stgp": stgp_meta,
        "sleep_steps": steps,
        "sleep_wall_s": round(sleep_wall_s, 2),
        "sleep_tokens": int(len(sleep_arr)),
        "heldout_private_tokens": int(len(heldout_code_arr)),
        "before_sleep_plasticity_off": {
            "private_codebase_ppl": round(before_code["ppl"], 3),
            "general_fineweb_ppl": round(before_gen["ppl"], 3),
        },
        "after_sleep_plasticity_off": {
            "private_codebase_ppl": round(after_code["ppl"], 3),
            "general_fineweb_ppl": round(after_gen["ppl"], 3),
        },
        "private_ppl_improvement_pct": round(code_drop_pct, 2),
        "general_forgetting_delta_pct": round(gen_delta_pct, 2),
        "consolidated_pt": str(out_pt),
        "export": export_info,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Strata Offline Sleep Consolidation (`strata consolidate`)")
    parser.add_argument("--model", type=str, required=True, help="Input GENESIS `.pt` checkpoint")
    parser.add_argument("--plastic-state", type=str, default="", help="Input `.stgp` living session state")
    parser.add_argument("--corpus", type=str, required=True, help="Private session corpus dir/file (e.g. crates/)")
    parser.add_argument("--replay", type=str, required=True, help="General replay uint16 shard (val_fineweb.bin)")
    parser.add_argument("--out", type=str, required=True, help="Output consolidated `.stpk` path")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--kl-weight", type=float, default=0.30)
    parser.add_argument("--replay-weight", type=float, default=1.25)
    parser.add_argument("--anchor-weight", type=float, default=25.0)
    parser.add_argument("--prior-alpha", type=float, default=0.35)
    parser.add_argument("--report", type=str, default=str(REPO_ROOT / "bench" / "results" / "sleep_consolidation.json"))
    args = parser.parse_args()

    rep = run_sleep_consolidation(
        model_pt=Path(args.model),
        stgp_path=Path(args.plastic_state) if args.plastic_state else None,
        session_corpus=Path(args.corpus),
        replay_bin=Path(args.replay),
        out_stpk=Path(args.out),
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        kl_weight=args.kl_weight,
        replay_weight=args.replay_weight,
        anchor_weight=args.anchor_weight,
        prior_alpha=args.prior_alpha,
    )
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[Sleep] Report saved -> {rp}", flush=True)


if __name__ == "__main__":
    main()
