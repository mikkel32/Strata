"""Train a Real, Talkable `GENESIS-1` / `GENESIS-2` Living-Brain Model & Export `.stpk` + `.engram`.

Trains on real FineWeb-Edu + real GitHub Python/Rust code tokens (`tiktoken` GPT-2 BPE, `V=50,257`),
logs periodic held-out validation PPL and real English/Rust/Python generations, saves both a full
resumable `.pt` checkpoint (for `strata consolidate`) and a production `.stpk` (`STPK0001`) + optional
0-VRAM `.engram` (`STENGM01`) bundle directly servable by `strata-serve`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "bench"))

from genesis_scaling_ladder import (  # noqa: E402
    GenesisScaleModel,
    MemmapBatcher,
    VOCAB_SIZE,
    audit_zero_aliasing,
    eval_val_ppl,
    prepare_fineweb_code_shards,
)
from strata_torch.genesis import StrataInventedOptimizer  # noqa: E402
from strata_torch.genesis2 import Genesis2HybridModel  # noqa: E402
from strata_torch.stpk_export import export_genesis_model_to_stpk  # noqa: E402


BRAIN_PRESETS: dict[str, dict[str, Any]] = {
    "hybrid_talkable": {
        "arch": "genesis2_hybrid",
        "d_emb": 256,
        "n_layers": 12,
        "d_model": 768,
        "d_ffn": 2048,
        "living_every": 4,
        "proc_kron": 8,
        "proc_rank": 32,
        "proc_hbits": 11,
        "lut_stages": 1,
        "b_ttt": 16,
        "engram_rows": 524_288,
        "engram_dim": 64,
        "seq_len": 512,
        "batch_size": 16,
        "grad_accum": 2,
        "lr": 2.2e-3,
    },
    "micro_25m": {
        "d_emb": 128,
        "n_layers": 8,
        "d_model": 384,
        "d_ffn": 1536,
        "proc_kron": 8,
        "proc_rank": 16,
        "proc_hbits": 10,
        "lut_stages": 1,
        "b_ttt": 16,
        "engram_rows": 262_144,
        "engram_dim": 64,
        "seq_len": 512,
        "batch_size": 16,
        "grad_accum": 2,
        "lr": 2.4e-3,
    },
    "small_165m": {
        "d_emb": 256,
        "n_layers": 12,
        "d_model": 768,
        "d_ffn": 3072,
        "proc_kron": 12,
        "proc_rank": 32,
        "proc_hbits": 11,
        "lut_stages": 1,
        "b_ttt": 16,
        "engram_rows": 524_288,
        "engram_dim": 64,
        "seq_len": 512,
        "batch_size": 8,
        "grad_accum": 4,
        "lr": 1.6e-3,
    },
    "mid_550m": {
        "d_emb": 384,
        "n_layers": 16,
        "d_model": 1024,
        "d_ffn": 4096,
        "proc_kron": 16,
        "proc_rank": 48,
        "proc_hbits": 12,
        "lut_stages": 2,
        "b_ttt": 16,
        "engram_rows": 524_288,
        "engram_dim": 64,
        "seq_len": 512,
        "batch_size": 4,
        "grad_accum": 8,
        "lr": 1.2e-3,
    },
}


@torch.no_grad()
def generate_sample(
    model: GenesisScaleModel,
    enc: tiktoken.Encoding,
    prompt: str,
    max_new_tokens: int = 48,
    temperature: float = 0.7,
    top_k: int = 40,
    plasticity: bool = True,
    device: torch.device = torch.device("cuda"),
) -> str:
    model.eval()
    model.set_plasticity(plasticity)
    ids = enc.encode_ordinary(prompt)
    if not ids:
        ids = [enc.eot_token]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        # Keep sequence bounded to 1024 during quick sampling probes
        x_in = x[:, -1024:]
        logits = model.forward_logits(x_in)[:, -1, :].float()
        if temperature <= 1e-4:
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, nxt], dim=1)
        if int(nxt.item()) == enc.eot_token:
            break
    gen_ids = x[0, len(ids) :].tolist()
    model.set_plasticity(True)
    return enc.decode(gen_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a real talkable GENESIS-1/GENESIS-2 brain & export .stpk")
    parser.add_argument("--preset", type=str, default="hybrid_talkable", choices=list(BRAIN_PRESETS.keys()))
    parser.add_argument("--genesis2", action="store_true", help="Attach M49 0-VRAM Host-RAM Engram (GENESIS-2)")
    parser.add_argument("--data-dir", type=str, default=str(REPO_ROOT / ".strata-cache" / "scaling_shards"))
    parser.add_argument("--train-tokens", type=int, default=80_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--target-tokens", type=int, default=120_000_000, help="Total training tokens to process")
    parser.add_argument("--wall-s", type=float, default=900.0, help="Max wall-clock budget in seconds")
    parser.add_argument("--batch-size", type=int, default=0, help="Override micro-batch size")
    parser.add_argument("--grad-accum", type=int, default=0, help="Override gradient accumulation steps")
    parser.add_argument("--seq-len", type=int, default=0, help="Override sequence length")
    parser.add_argument("--lr", type=float, default=0.0, help="Override peak learning rate")
    parser.add_argument("--eval-every", type=int, default=150, help="Optimizer steps between val/sample logs")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--name", type=str, default="genesis_brain")
    parser.add_argument("--stpk-preset", type=str, default="lossless")
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = tiktoken.get_encoding("gpt2")

    cfg = dict(BRAIN_PRESETS[args.preset])
    if args.batch_size > 0:
        cfg["batch_size"] = args.batch_size
    if args.grad_accum > 0:
        cfg["grad_accum"] = args.grad_accum
    if args.seq_len > 0:
        cfg["seq_len"] = args.seq_len
    if args.lr > 0.0:
        cfg["lr"] = args.lr

    engram_rows = int(cfg["engram_rows"]) if args.genesis2 else 0
    engram_dim = int(cfg["engram_dim"]) if args.genesis2 else 64

    data_meta = prepare_fineweb_code_shards(Path(args.data_dir), train_tokens=args.train_tokens, val_tokens=args.val_tokens)
    seq_len = int(cfg["seq_len"])
    bsz = int(cfg["batch_size"])
    grad_accum = int(cfg["grad_accum"])
    toks_per_opt_step = bsz * grad_accum * seq_len

    train_batcher = MemmapBatcher(data_meta["train_path"], seq_len, seed=args.seed + 11)
    val_fw_batcher = MemmapBatcher(data_meta["val_fw_path"], seq_len, seed=9001)
    val_code_batcher = MemmapBatcher(data_meta["val_code_path"], seq_len, seed=9002)

    arch = str(cfg.get("arch", "genesis1"))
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

    audit = audit_zero_aliasing(model)
    assert audit["aliased_bytes"] == 0, f"Aliasing detected: {audit}"

    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if model.engram is not None and "engram_host_table" in ckpt and ckpt["engram_host_table"] is not None:
            model.engram.host_table.copy_(ckpt["engram_host_table"].cpu())
        print(f"[Brain] Resumed from {args.resume}", flush=True)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    peak_lr = float(cfg["lr"])
    opt = StrataInventedOptimizer(model.parameters(), lr=peak_lr, weight_decay=0.05)

    max_opt_steps = max(1, math.ceil(args.target_tokens / toks_per_opt_step))
    warmup_steps = max(10, min(120, max_opt_steps // 15))

    kind = "GENESIS-2 (+0-VRAM Engram)" if args.genesis2 else "GENESIS-1"
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"======================================================================\n"
        f"[Train Brain] {kind} ({args.preset}) on {gpu_name}\n"
        f"  Serialized GPU footprint: {model.serialized_bytes() / (1024**2):.2f} MiB "
        f"| Virtual equiv: {model.virtual_params() / 1e6:.1f}M params"
        + (f" | 0-VRAM Host Engram: {model.engram.host_engram_bytes() / (1024**2):.1f} MiB" if model.engram is not None else "")
        + f"\n  Batch={bsz} x accum={grad_accum} x T={seq_len} = {toks_per_opt_step:,} tok/step "
        f"| target={args.target_tokens:,} tok ({max_opt_steps} steps) | wall_cap={args.wall_s:.0f}s | bf16={use_bf16}\n"
        f"======================================================================",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    tokens_seen = 0
    opt_steps = 0
    history: list[dict[str, Any]] = []
    prompts = [
        "In computer science, a compiler translates",
        "def binary_search(arr, target):\n",
        "pub fn verify_module(module: &Module) -> Result<(),",
    ]

    model.train()
    while opt_steps < max_opt_steps:
        elapsed = time.perf_counter() - t0
        if opt_steps >= 5 and elapsed >= args.wall_s:
            break

        # Cosine schedule with linear warmup
        if opt_steps < warmup_steps:
            cur_lr = peak_lr * float(opt_steps + 1) / float(warmup_steps)
        else:
            frac = min(1.0, (opt_steps - warmup_steps) / max(1.0, float(max_opt_steps - warmup_steps)))
            cur_lr = peak_lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(grad_accum):
            xb, yb = train_batcher.sample(bsz, device)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model.forward_loss(xb, yb) / grad_accum
            else:
                loss = model.forward_loss(xb, yb) / grad_accum
            loss.backward()
            if model.engram is not None:
                model.engram.step_host_table_()
            loss_acc += float(loss.detach().item())
            tokens_seen += bsz * seq_len

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt_steps += 1

        if opt_steps == 1 or opt_steps % 25 == 0:
            el = time.perf_counter() - t0
            tps = tokens_seen / max(el, 1e-6)
            print(
                f"  step={opt_steps:5d}/{max_opt_steps} | tok={tokens_seen/1e6:6.2f}M "
                f"| loss={loss_acc:.4f} | lr={cur_lr:.2e} | {tps:,.0f} tok/s | {el:.1f}s",
                flush=True,
            )

        if opt_steps % args.eval_every == 0:
            fw_nll, fw_ppl = eval_val_ppl(model, val_fw_batcher, bsz, 12, device)
            c_nll, c_ppl = eval_val_ppl(model, val_code_batcher, bsz, 12, device)
            el = time.perf_counter() - t0
            rec = {
                "step": opt_steps,
                "tokens_seen": tokens_seen,
                "wall_s": round(el, 2),
                "train_loss": round(loss_acc, 4),
                "val_fw_ppl": round(fw_ppl, 3),
                "val_code_ppl": round(c_ppl, 3),
            }
            history.append(rec)
            print(
                f"  [EVAL step={opt_steps}] tok={tokens_seen/1e6:.2f}M | val_fw_ppl={fw_ppl:.2f} "
                f"| val_code_ppl={c_ppl:.2f} | wall={el:.1f}s",
                flush=True,
            )
            for p in prompts:
                out = generate_sample(model, enc, p, max_new_tokens=36, temperature=0.0, device=device)
                print(f"    PROMPT: {p!r} -> {out!r}", flush=True)
            model.train()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_wall = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0

    # Final held-out validation (Plasticity ON vs Plasticity OFF)
    model.set_plasticity(True)
    _, final_fw_on_ppl = eval_val_ppl(model, val_fw_batcher, bsz, 20, device)
    _, final_code_on_ppl = eval_val_ppl(model, val_code_batcher, bsz, 20, device)
    model.set_plasticity(False)
    _, final_fw_off_ppl = eval_val_ppl(model, val_fw_batcher, bsz, 20, device)
    _, final_code_off_ppl = eval_val_ppl(model, val_code_batcher, bsz, 20, device)
    model.set_plasticity(True)
    final_fw_on = {"ppl": final_fw_on_ppl}
    final_fw_off = {"ppl": final_fw_off_ppl}
    final_code_on = {"ppl": final_code_on_ppl}
    final_code_off = {"ppl": final_code_off_ppl}

    final_samples = {}
    for p in prompts:
        final_samples[p] = generate_sample(model, enc, p, max_new_tokens=64, temperature=0.0, device=device)
        print(f"[Final Sample] {p!r} -> {final_samples[p]!r}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / f"{args.name}.pt"
    stpk_path = out_dir / f"{args.name}.stpk"

    torch.save(
        {
            "preset": args.preset,
            "arch": arch,
            "genesis2": bool(args.genesis2),
            "config": cfg,
            "engram_rows": engram_rows,
            "engram_dim": engram_dim,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "engram_host_table": model.engram.host_table.detach().cpu().to(torch.float16) if model.engram is not None else None,
            "tokens_seen": tokens_seen,
            "opt_steps": opt_steps,
            "val_fw_ppl_on": final_fw_on["ppl"],
            "val_code_ppl_on": final_code_on["ppl"],
        },
        pt_path,
    )
    print(f"[Brain] Saved resumable PyTorch checkpoint -> {pt_path} ({pt_path.stat().st_size / (1024**2):.2f} MiB)", flush=True)

    export_info = export_genesis_model_to_stpk(
        model,
        stpk_path,
        preset=args.stpk_preset,
        use_f16_weights=True,
    )
    print(
        f"[Brain] Exported production `.stpk` -> {export_info['stpk_path']} "
        f"({export_info['stpk_bytes'] / (1024**2):.2f} MiB)"
        + (f" + `.engram` ({export_info['engram_bytes'] / (1024**2):.2f} MiB)" if export_info["engram_path"] else ""),
        flush=True,
    )

    summary = {
        "kind": kind,
        "preset": args.preset,
        "gpu": gpu_name,
        "config": cfg,
        "serialized_gpu_mib": round(model.serialized_bytes() / (1024**2), 2),
        "virtual_params": int(model.virtual_params()),
        "host_engram_mib": round(model.engram.host_engram_bytes() / (1024**2), 2) if model.engram is not None else 0.0,
        "aliased_bytes": audit["aliased_bytes"],
        "opt_steps": opt_steps,
        "tokens_seen": tokens_seen,
        "wall_s": round(total_wall, 2),
        "tok_s": round(tokens_seen / max(total_wall, 1e-6), 1),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "val_fw_ppl_on": round(final_fw_on["ppl"], 3),
        "val_fw_ppl_off": round(final_fw_off["ppl"], 3),
        "val_code_ppl_on": round(final_code_on["ppl"], 3),
        "val_code_ppl_off": round(final_code_off["ppl"], 3),
        "samples": final_samples,
        "history": history,
        "pt_path": str(pt_path),
        "export": export_info,
    }
    res_path = REPO_ROOT / "bench" / "results" / "genesis_brain_train.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Brain] Summary saved -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
