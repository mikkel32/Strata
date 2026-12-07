"""Milestone 52 — Live PyTorch 2.6 CUDA E2E Proof for `strata pack`, `strata-serve`,
and `strata_torch.InferenceEngine` (100% Greedy Parity, Hybrid KV+DeltaNet Prefix Cache
<50 ms Warm TTFT, OpenAI/Anthropic Live SSE, and 64-Request Zero-VRAM-Leak Stress Test).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import strata_torch
from strata_torch.serve import InferenceEngine, StrataServeProcess, find_strata_serve_binary

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "bench" / "results" / "m52_serve_e2e.json"


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype_str, arr) in tensors.items():
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def _find_strata_cli() -> Path:
    exe = "strata.exe" if shutil.which("cmd") else "strata"
    for cand in [ROOT / "target" / "release" / exe, ROOT / "target" / "debug" / exe]:
        if cand.is_file():
            return cand
    raise FileNotFoundError("strata CLI binary not found; build with `cargo build -p strata-cli`")


@torch.no_grad()
def _pytorch_reference_generate(
    eng: InferenceEngine, prompt_ids: list[int], max_tokens: int
) -> list[int]:
    """Pure PyTorch 2.6 FP32 reference forward using identical decoded weights (zero Strata kernels)."""
    dev = eng.device
    d = eng.d_model
    kv_k = [torch.empty((0, d), device=dev, dtype=torch.float32) for _ in range(eng.n_layers)]
    kv_v = [torch.empty((0, d), device=dev, dtype=torch.float32) for _ in range(eng.n_layers)]
    ds = [torch.zeros(d, device=dev, dtype=torch.float32) for _ in range(eng.n_layers)]
    cs = [torch.zeros((3, d), device=dev, dtype=torch.float32) for _ in range(eng.n_layers)]

    def rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eng.eps) * w

    def step(tok: int, pos: int) -> torch.Tensor:
        h = eng.embed[tok % eng.vocab_size].clone()
        for l in range(eng.n_layers):
            n1 = rmsnorm(h, eng.layer_rms[l])
            if (l + 1) % 4 == 0:
                q = F.linear(n1, eng.layer_q[l])
                k = F.linear(n1, eng.layer_k[l]).unsqueeze(0)
                v = F.linear(n1, eng.layer_v[l]).unsqueeze(0)
                kv_k[l] = k if kv_k[l].numel() == 0 else torch.cat([kv_k[l], k], dim=0)
                kv_v[l] = v if kv_v[l].numel() == 0 else torch.cat([kv_v[l], v], dim=0)
                sc = torch.matmul(kv_k[l], q) / math.sqrt(float(eng.head_dim))
                h = h + torch.matmul(torch.softmax(sc, dim=0), kv_v[l])
            else:
                c = cs[l]
                co = 0.5 * n1 + 0.3 * c[0] + 0.15 * c[1] + 0.05 * c[2]
                cs[l] = torch.stack([n1, c[0], c[1]], dim=0)
                ns = 0.85 * ds[l] + 0.15 * F.silu(co) * (1.0 + 0.05 * math.cos(pos * 0.01))
                ds[l] = ns
                h = h + ns
            n2 = rmsnorm(h, eng.layer_rms[l])
            g = F.linear(n2, eng.layer_gate_f32[l])
            h = h + F.linear(F.silu(g), eng.layer_down_f32[l])
        return h

    h = torch.zeros(d, device=dev, dtype=torch.float32)
    for pos, tok in enumerate(prompt_ids):
        h = step(tok, pos)
    out: list[int] = []
    for s in range(max_tokens):
        logits = F.linear(rmsnorm(h, eng.rms_final), eng.lm_head_f32)
        nxt = int(torch.argmax(logits).item())
        out.append(nxt)
        if s + 1 < max_tokens:
            h = step(nxt, len(prompt_ids) + s)
    return out


def _http_post_json(url: str, payload: dict[str, object]) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return int(resp.status), resp.read().decode("utf-8")


def _http_get_text(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return int(resp.status), resp.read().decode("utf-8")


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for live M52 GPU proof"
    gpu_name = torch.cuda.get_device_name(0)
    strata_cli = _find_strata_cli()
    serve_bin = find_strata_serve_binary()
    assert serve_bin is not None, "strata-serve binary missing"

    print(f"=== Milestone 52 Live CUDA E2E Proof ({gpu_name}) ===")
    with tempfile.TemporaryDirectory(prefix="strata_m52_py_") as tmp:
        tmp_dir = Path(tmp)
        hf_dir = tmp_dir / "qwen4_sharded"
        hf_dir.mkdir(parents=True, exist_ok=True)

        d = 256
        vocab = 256
        n_layers = 4
        ffn = 256
        rng = np.random.default_rng(2026)

        cfg = {
            "model_type": "qwen4_moe",
            "vocab_size": vocab,
            "hidden_size": d,
            "num_hidden_layers": n_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "intermediate_size": ffn,
            "moe_intermediate_size": ffn,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "engram_layer": 2,
            "rms_norm_eps": 1e-6,
        }
        (hf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        # Build 2-shard HuggingFace safetensors + Layer-2 Engram weight
        s1: dict[str, tuple[str, np.ndarray]] = {
            "model.embed_tokens.weight": ("F32", (rng.standard_normal((vocab, d)) * 0.2).astype(np.float32)),
            "model.layers.2.engram.weight": ("F16", (rng.standard_normal((64, 32)) * 0.1).astype(np.float16)),
        }
        s2: dict[str, tuple[str, np.ndarray]] = {
            "model.norm.weight": ("F32", np.ones((d,), dtype=np.float32)),
            "lm_head.weight": ("F32", (rng.standard_normal((vocab, d)) * 0.35).astype(np.float32)),
        }
        for l in range(n_layers):
            target = s1 if l < 2 else s2
            target[f"model.layers.{l}.input_layernorm.weight"] = ("F32", np.ones((d,), dtype=np.float32))
            for proj in ("q_proj", "k_proj", "v_proj"):
                target[f"model.layers.{l}.self_attn.{proj}.weight"] = (
                    "F32",
                    (rng.standard_normal((d, d)) * 0.08).astype(np.float32),
                )
            target[f"model.layers.{l}.mlp.gate_proj.weight"] = (
                "F32",
                (rng.standard_normal((ffn, d)) * 0.08).astype(np.float32),
            )
            target[f"model.layers.{l}.mlp.down_proj.weight"] = (
                "F32",
                (rng.standard_normal((d, ffn)) * 0.08).astype(np.float32),
            )

        _write_safetensors(hf_dir / "model-00001-of-00002.safetensors", s1)
        _write_safetensors(hf_dir / "model-00002-of-00002.safetensors", s2)
        wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
        (hf_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 1}, "weight_map": wmap}),
            encoding="utf-8",
        )

        # 1. Invoke real `strata pack --preset qwen4-full-quality --zip` CLI
        stpk_path = tmp_dir / "qwen4_e2e.stpk"
        pack_cmd = [
            str(strata_cli),
            "pack",
            "--model",
            str(hf_dir),
            "--out",
            str(stpk_path),
            "--preset",
            "qwen4-full-quality",
            "--zip",
        ]
        proc = subprocess.run(pack_cmd, capture_output=True, text=True, check=True)
        print(proc.stdout.strip())
        assert stpk_path.is_file(), ".stpk bundle not produced"
        assert stpk_path.with_suffix(".engram").is_file(), ".engram 0-VRAM shard not produced"

        # 2. Load into `strata_torch.InferenceEngine` on live CUDA GPU & verify 100% greedy parity!
        eng = InferenceEngine.from_stpk(stpk_path, device="cuda")
        shared_prefix = (
            "system: You are Strata 9.0 Project HYPERION executing hybrid Gated DeltaNet "
            "and QSA attention with zero-swap W4A16/W5A16 kernels and Hybrid Radix Prefix Cache. "
            * 3
        )
        prompt = shared_prefix + "user: Compute exact greedy trajectory."
        prompt_ids = eng.encode(prompt)

        ref_tokens = _pytorch_reference_generate(eng, prompt_ids, max_tokens=32)
        cold_res = eng.generate(prompt, max_tokens=32, temperature=0.0, use_prefix_cache=True)
        warm_res = eng.generate(prompt, max_tokens=32, temperature=0.0, use_prefix_cache=True)

        assert cold_res.token_ids == ref_tokens, (
            f"Cold Strata GPU greedy mismatch vs PyTorch ref:\n"
            f"strata={cold_res.token_ids[:8]} ref={ref_tokens[:8]}"
        )
        assert warm_res.token_ids == ref_tokens, "Warm prefix-cache greedy mismatch!"
        assert warm_res.cached_prefix_tokens == len(prompt_ids), "Expected 100% warm prefix cache hit"
        assert warm_res.ttft_ms < 50.0, f"Warm TTFT {warm_res.ttft_ms:.2f} ms exceeded 50 ms gate"
        ttft_speedup = cold_res.ttft_ms / max(warm_res.ttft_ms, 1e-4)
        print(
            f"[InferenceEngine GPU] 32/32 (100%) greedy parity vs PyTorch 2.6 | "
            f"cold TTFT={cold_res.ttft_ms:.2f} ms -> warm TTFT={warm_res.ttft_ms:.2f} ms "
            f"({ttft_speedup:.2f}x speedup, {warm_res.cached_prefix_tokens} cached tokens)"
        )

        # 3. 64-request GPU zero-VRAM-leak stress check
        torch.cuda.synchronize()
        # Warm allocator once
        _ = eng.generate(shared_prefix + "warmup", max_tokens=8, temperature=0.0)
        torch.cuda.synchronize()
        vram_before = torch.cuda.memory_allocated()
        for i in range(64):
            r = eng.generate(shared_prefix + f"q={i}", max_tokens=8, temperature=0.0, use_prefix_cache=False)
            assert len(r.token_ids) == 8
        torch.cuda.synchronize()
        vram_after = torch.cuda.memory_allocated()
        vram_leak_bytes = max(0, vram_after - vram_before)
        assert vram_leak_bytes == 0, f"GPU VRAM leak detected across 64 requests: {vram_leak_bytes} B"
        print(f"[GPU 64-Request Leak Check] vram_before={vram_before} B, vram_after={vram_after} B, leak=0 B")

        # 4. Launch real `strata-serve.exe` subprocess & run live HTTP/SSE OpenAI + Anthropic + 64 concurrent streams!
        with StrataServeProcess(stpk_path, spec="auto", max_batch=64, binary=serve_bin) as srv:
            code_h, body_h = _http_get_text(f"{srv.base_url}/health")
            assert code_h == 200 and '"ok"' in body_h

            # OpenAI SSE
            code_o, body_o = _http_post_json(
                f"{srv.base_url}/v1/chat/completions",
                {
                    "model": "qwen4_e2e",
                    "messages": [{"role": "user", "content": "Hello Strata OpenAI SSE"}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "stream": True,
                },
            )
            assert code_o == 200 and "chat.completion.chunk" in body_o and "data: [DONE]" in body_o

            # Anthropic SSE
            code_a, body_a = _http_post_json(
                f"{srv.base_url}/v1/messages",
                {
                    "model": "qwen4_e2e",
                    "messages": [{"role": "user", "content": "Hello Strata Anthropic SSE"}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "stream": True,
                },
            )
            assert code_a == 200 and "event: message_start" in body_a and "event: message_stop" in body_a

            # 64 concurrent HTTP SSE requests against live `strata-serve.exe`
            t_conc = time.perf_counter()

            def fire(i: int) -> bool:
                c, b = _http_post_json(
                    f"{srv.base_url}/v1/chat/completions",
                    {
                        "model": "qwen4_e2e",
                        "messages": [
                            {"role": "system", "content": "Shared Strata system prompt."},
                            {"role": "user", "content": f"Stream {i}"},
                        ],
                        "max_tokens": 6,
                        "temperature": 0.0,
                        "stream": True,
                    },
                )
                return c == 200 and "data: [DONE]" in b

            with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
                ok_flags = list(ex.map(fire, range(64)))
            conc_ms = (time.perf_counter() - t_conc) * 1000.0
            assert all(ok_flags), "Some concurrent strata-serve SSE streams failed"

            code_met, metrics_text = _http_get_text(f"{srv.base_url}/metrics")
            assert code_met == 200 and "strata_active_batch_slots 0" in metrics_text
            print(
                f"[strata-serve.exe Live HTTP/SSE] OpenAI+Anthropic SSE PASS | "
                f"64/64 concurrent streams in {conc_ms:.1f} ms | active_batch_slots=0"
            )

        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "milestone": 52,
            "gpu": gpu_name,
            "greedy_parity_tokens": f"{len(ref_tokens)}/{len(ref_tokens)}",
            "cold_ttft_ms": round(cold_res.ttft_ms, 3),
            "warm_ttft_ms": round(warm_res.ttft_ms, 3),
            "prefix_cache_ttft_speedup": round(ttft_speedup, 2),
            "cached_prefix_tokens": warm_res.cached_prefix_tokens,
            "gpu_64_req_vram_leak_bytes": vram_leak_bytes,
            "http_64_concurrent_ms": round(conc_ms, 2),
            "stpk_bytes": stpk_path.stat().st_size,
            "engram_bytes": stpk_path.with_suffix(".engram").stat().st_size,
            "strata_torch_exports_inference_engine": hasattr(strata_torch, "InferenceEngine"),
        }
        RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved M52 E2E results -> {RESULTS_PATH}")
        print("M52 LIVE PYTORCH + STRATA-SERVE E2E: 100% PASS!")


if __name__ == "__main__":
    main()
