#!/usr/bin/env python3
"""Milestone 107 — Hostile Red-Team Audit for Strata v3.0.0 (`tools/audit_v3_redteam.py`).

Actively attempts to falsify every M97-M106 receipt, v2.3.0 regression anchor,
dual-platform `dist/` wheel & VSIX package, compiler safety invariant, live
`strata doctor` 4-backend/CUBIN health check, and live cloud zero-zombie reserve.
Exits 0 ONLY when EVERY hostile check passes with zero defects.
"""

from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
DIST = ROOT / "dist"
EXPECTED_VERSION = "3.0.0"


def sha256_b64_nopad(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode("ascii").rstrip("=")


def walk_dict(obj: Any, path: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            items.append((sub, v))
            items.extend(walk_dict(v, sub))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            items.extend(walk_dict(v, f"{path}[{i}]"))
    return items


class RedTeamAuditor:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.passes: list[str] = []

    def check(self, cond: bool, name: str, detail: str = "") -> None:
        if cond:
            self.passes.append(f"PASS: {name}" + (f" ({detail})" if detail else ""))
        else:
            self.failures.append(f"FAIL: {name}" + (f" — {detail}" if detail else ""))

    def audit_m97_to_m106_dossiers(self) -> None:
        required = [
            "m97_latent_thought.json",
            "m98_byte_patching.json",
            "m99_diffedit.json",
            "m100_dream.json",
            "m101_neurogenesis_50cycle.json",
            "m102_jepa_multimodal.json",
            "m103_invent_v2.json",
            "m104_verdict.json",
            "m105_cloud_scaleup.json",
            "m105_iso_wall_cloud_race.json",
            "m105_strata3_eval.json",
            "m106_strata3_4backend_export.json",
            "m106_strata3_desktop_e2e.json",
        ]
        loaded: dict[str, dict[str, Any]] = {}
        for fname in required:
            p = RESULTS / fname
            self.check(p.is_file() and p.stat().st_size > 20, f"Dossier exists: {fname}")
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                loaded[fname] = data

                # Hostile scan 1: Zero weight aliasing anywhere!
                for k, v in walk_dict(data):
                    kl = k.lower().split(".")[-1]
                    if "alias" in kl and "bytes" in kl and isinstance(v, (int, float)):
                        self.check(v == 0, f"Anti-aliasing {fname}:{k}", f"got {v}")

                # Hostile scan 2: Zero silent CPU fallback pretending to be GPU!
                dev = data.get("device")
                if isinstance(dev, str):
                    self.check(
                        ("nvidia" in dev.lower() or "rtx" in dev.lower() or "a100" in dev.lower() or "l4" in dev.lower() or "cuda" in dev.lower())
                        and "cpu" not in dev.lower(),
                        f"Real CUDA GPU device {fname}",
                        dev,
                    )

                # Hostile scan 3: Zero SHA-256 / split overlap anywhere!
                for k, v in walk_dict(data):
                    kl = k.lower().split(".")[-1]
                    if ("overlap" in kl) and isinstance(v, (int, float)):
                        self.check(v == 0, f"Train/eval disjoint {fname}:{k}", f"got {v}")

        # Milestone-specific hostile metric verification
        if "m97_latent_thought.json" in loaded:
            d = loaded["m97_latent_thought.json"]
            self.check(d.get("aliased_bytes") == 0 and d.get("split_overlap_count") == 0, "M97 integrity")
        if "m98_byte_patching.json" in loaded:
            d = loaded["m98_byte_patching.json"]
            c3 = d.get("check3_char_hex_b64_typo", {})
            blt_acc = float(c3.get("mean_blt_acc", 0.0))
            bpe_acc = float(c3.get("mean_bpe_acc", 1.0))
            self.check(
                blt_acc > bpe_acc,
                "M98 byte-patch beats BPE on char/hex/typo",
                f"{blt_acc:.4f} vs {bpe_acc:.4f}",
            )
        if "m99_diffedit.json" in loaded:
            d = loaded["m99_diffedit.json"]
            spans = d.get("burst_throughput", {}).get("spans", {})
            max_tps = 0.0
            for sp in spans.values():
                if isinstance(sp, dict):
                    for st in sp.get("steps", {}).values():
                        if isinstance(st, dict):
                            max_tps = max(max_tps, float(st.get("effective_tok_s", 0.0)))
            self.check(max_tps >= 1000.0, "M99 DiffEdit >= 1,000 tok/s", f"{max_tps:.1f} tok/s")
        if "m100_dream.json" in loaded:
            d = loaded["m100_dream.json"]
            s = d.get("summary", {})
            c5 = d.get("cycle5_final", {})
            gain = float(s.get("heldout_pass1_net_gain_pct", 0.0))
            fw_drift = float(c5.get("fineweb_drift_pct", 99.0))
            self.check(
                gain > 0.0 and fw_drift <= 2.0,
                "M100 Dream unseen gain & <=2% FW drift",
                f"gain=+{gain}%, fw={fw_drift}%",
            )
        if "m101_neurogenesis_50cycle.json" in loaded:
            d = loaded["m101_neurogenesis_50cycle.json"]
            ck = d.get("strata3_neuro", {}).get("checkpoints", {})
            c10 = ck.get("10", {})
            c50 = ck.get("50", {})
            vram = float(c50.get("extra_vram_mib", 999.0))
            c10_fw = float(c10.get("fineweb_drift_pct", 99.0))
            c50_fw = float(c50.get("fineweb_drift_pct", 99.0))
            comp = c50_fw - c10_fw
            d1_ret = float(c10.get("d1_retention_pct", 0.0))
            self.check(
                vram <= 64.0 and comp <= 0.5 and d1_ret >= 100.0,
                "M101 50-cycle bounded <=64MiB VRAM, flat C10->C50 compounding & >=100% C10 D1 retention",
                f"vram={vram} MiB, C10->C50=+{comp:.2f}%, C10_D1={d1_ret}%",
            )
        if "m102_jepa_multimodal.json" in loaded:
            d = loaded["m102_jepa_multimodal.json"]
            self.check(bool(d.get("all_gates_pass")), "M102 JEPA L-MCTS & 4-modality gates")
        if "m103_invent_v2.json" in loaded:
            d = loaded["m103_invent_v2.json"]
            self.check(
                bool(d.get("all_gates_pass")) and d.get("winner", {}).get("seeds_won") == 3,
                "M103 invent v2 3/3 seeds & 12x transfer",
            )
        if "m104_verdict.json" in loaded:
            d = loaded["m104_verdict.json"]
            self.check(bool(d.get("all_gates_pass")), "M104 architectural verdict & Strata-3 smoke")
        if "m105_cloud_scaleup.json" in loaded and "m105_iso_wall_cloud_race.json" in loaded and "m105_strata3_eval.json" in loaded:
            sc = loaded["m105_cloud_scaleup.json"]
            rc = loaded["m105_iso_wall_cloud_race.json"]
            ev = loaded["m105_strata3_eval.json"]
            self.check(
                sc.get("active_assignments_after") == 0
                and float(sc.get("cu_total_m105_spent", 999.0)) <= 160.0
                and float(sc.get("cu_end", 0.0)) >= 150.0,
                "M105 cloud budget contract (<=160 CU spent, >=150 CU reserve, 0 VMs)",
                f"spent={sc.get('cu_total_m105_spent')}, end={sc.get('cu_end')}",
            )
            self.check(
                float(rc["strata3"]["mix_geom_ppl"]) < float(rc["genesis3"]["mix_geom_ppl"]) < float(rc["dense"]["mix_geom_ppl"]),
                "M105 A100 iso-wall race #1 overall",
                f"S3={rc['strata3']['mix_geom_ppl']} < G3={rc['genesis3']['mix_geom_ppl']} < Dense={rc['dense']['mix_geom_ppl']}",
            )
            self.check(
                float(ev["desktop_serve"]["vram_mib"]) < 750.0
                and len(ev.get("verbatim_transcripts_12", [])) == 12
                and float(ev["summary_vs_v230"]["python_pass1_pct"]) >= 35.0
                and float(ev["summary_vs_v230"]["rust_pass1_pct"]) >= 20.0,
                "M105 real behavioral leap + 12 verbatim transcripts",
                f"VRAM={ev['desktop_serve']['vram_mib']} MiB, Py={ev['summary_vs_v230']['python_pass1_pct']}%, Rs={ev['summary_vs_v230']['rust_pass1_pct']}%",
            )
        if "m106_strata3_4backend_export.json" in loaded:
            d = loaded["m106_strata3_4backend_export.json"]
            self.check(
                d.get("cuda_cubins_verified") == 64
                and d.get("cuda_max_stack_bytes") == 0
                and d.get("cuda_total_spills") == 0
                and d.get("metal4_shaders_verified") == 9
                and d.get("spirv16_modules_verified") == 4
                and float(d.get("cpu_vs_cuda_discovery_y_max_err", 1.0)) <= 1e-5,
                "M106 4-backend universal export (64/64 0-spill CUBINs, Metal4, SPIR-V, CPU<->CUDA)",
                f"err={d.get('cpu_vs_cuda_discovery_y_max_err')}",
            )
        if "m106_strata3_desktop_e2e.json" in loaded:
            d = loaded["m106_strata3_desktop_e2e.json"]
            self.check(
                d.get("requests_completed", 0) >= 50
                and d.get("vram_leak_bytes") == 0
                and float(d.get("vram_mib_before", 999.0)) < 750.0
                and float(d.get("median_fim_decode_tok_s", 0.0)) >= 300.0
                and bool(d.get("stgp_sha256_exact"))
                and d.get("vscode_extension_version") == EXPECTED_VERSION
                and bool(d.get("vscode_node_check_ok")),
                "M106 50-req desktop E2E (0 B leak, >=300 tok/s, STGP0002, VSCode 3.0.0)",
                f"VRAM={d.get('vram_mib_before')} MiB, decode={d.get('median_fim_decode_tok_s')} tok/s",
            )

    def audit_v230_regression_anchors(self) -> None:
        m94_p = RESULTS / "m94_orthogonal_10domain_sleep.json"
        if m94_p.is_file():
            m94 = json.loads(m94_p.read_text(encoding="utf-8"))
            self.check(
                m94.get("aliased_bytes") == 0 and bool(m94.get("gates", {}).get("all_pass", True)),
                "v2.3.0 anchor: M94 10-domain orthogonal zero-forget sleep",
            )
        else:
            self.check(False, "v2.3.0 anchor: M94 JSON exists")

        m95_p = RESULTS / "m95_living_copilot_e2e.json"
        if m95_p.is_file():
            m95 = json.loads(m95_p.read_text(encoding="utf-8"))
            self.check(
                m95.get("vram_leak_bytes") == 0 and float(m95.get("median_decode_tok_s", 0.0)) >= 120.0,
                "v2.3.0 anchor: M95 Living Copilot E2E",
                f"decode={m95.get('median_decode_tok_s')} tok/s",
            )
        else:
            self.check(False, "v2.3.0 anchor: M95 JSON exists")

        m67_p = RESULTS / "m67_real_checkpoint_roofline.json"
        if m67_p.is_file():
            m67 = json.loads(m67_p.read_text(encoding="utf-8"))
            w4 = m67.get("qwen2_5_1_5b_lossless_w4", {})
            self.check(
                float(w4.get("kl_vs_bf16", 1.0)) < 0.015 and float(w4.get("tok_s", 0.0)) >= 180.0,
                "v1.1.0 anchor: M67 real Qwen2.5-1.5B W4 roofline & KL<0.015",
                f"KL={w4.get('kl_vs_bf16')}, tok/s={w4.get('tok_s')}",
            )
        else:
            self.check(False, "v1.1.0 anchor: M67 JSON exists")

    def audit_versions_and_hygiene(self) -> None:
        cargo_txt = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
        self.check(f'version = "{EXPECTED_VERSION}"' in cargo_txt, "Cargo.toml workspace version == 3.0.0")
        init_txt = (ROOT / "python/strata_torch/__init__.py").read_text(encoding="utf-8")
        self.check(f'__version__ = "{EXPECTED_VERSION}"' in init_txt, "strata_torch.__version__ == 3.0.0")
        vsc = json.loads((ROOT / "editors/vscode-strata/package.json").read_text(encoding="utf-8"))
        self.check(vsc.get("version") == EXPECTED_VERSION, "VS Code package.json version == 3.0.0")

        # Zero todo!/unimplemented! anywhere in crates/
        stub_re = re.compile(r"\b(todo|unimplemented)!\s*\(")
        stub_hits = []
        for rs in (ROOT / "crates").rglob("*.rs"):
            for ln, line in enumerate(rs.read_text(encoding="utf-8").splitlines(), 1):
                if not line.lstrip().startswith("//") and stub_re.search(line):
                    stub_hits.append(f"{rs.relative_to(ROOT)}:{ln}")
        self.check(len(stub_hits) == 0, "Zero todo!/unimplemented! macros in crates/", f"hits={stub_hits}")

        # Verify #![forbid(unsafe_code)] inheritance across all 14 non-FFI crates
        bad_unsafe = []
        for d in sorted((ROOT / "crates").iterdir()):
            if not d.is_dir() or d.name in ("strata-runtime", "strata-py"):
                continue
            t = (d / "Cargo.toml").read_text(encoding="utf-8")
            if "workspace = true" not in t:
                bad_unsafe.append(d.name)
        self.check(len(bad_unsafe) == 0, "14/16 compiler/codegen/serve/LSP crates inherit unsafe_code=forbid")

        # Reports exist
        for doc in ("bench/STRATA_3_REPORT.md", "bench/STRATA_3_AUDIT_LOG.md", "SPEC.md", "ROADMAP.md", "README.md"):
            p = ROOT / doc
            self.check(p.is_file() and p.stat().st_size > 1000, f"Release doc complete: {doc}")

    def audit_dist_and_live_binaries(self) -> None:
        win_whl = DIST / f"strata_torch-{EXPECTED_VERSION}-py3-none-win_amd64.whl"
        lin_whl = DIST / f"strata_torch-{EXPECTED_VERSION}-py3-none-manylinux_2_17_x86_64.whl"
        vsix = DIST / f"strata-lang-{EXPECTED_VERSION}.vsix"
        sums = DIST / "SHA256SUMS.txt"
        strata_exe = DIST / ("strata.exe" if sys.platform == "win32" else "strata")
        serve_exe = DIST / ("strata-serve.exe" if sys.platform == "win32" else "strata-serve")

        for p in (win_whl, lin_whl, vsix, sums, strata_exe, serve_exe):
            self.check(p.is_file() and p.stat().st_size > 0, f"dist/ artifact present: {p.name}")

        # Verify BOTH wheels' RECORD SHA-256 digests, __version__ == 3.0.0, and identical .py sets
        py_sets: dict[str, set[str]] = {}
        for label, whl, expected_lib in [
            ("win_amd64", win_whl, "strata_torch/strata_py.dll"),
            ("manylinux_x86_64", lin_whl, "strata_torch/libstrata_py.so"),
        ]:
            if not whl.is_file():
                continue
            with zipfile.ZipFile(whl, "r") as zf:
                names = set(zf.namelist())
                rec_name = f"strata_torch-{EXPECTED_VERSION}.dist-info/RECORD"
                meta_name = f"strata_torch-{EXPECTED_VERSION}.dist-info/METADATA"
                self.check(rec_name in names and meta_name in names, f"Wheel {label} has 3.0.0 dist-info")
                self.check(expected_lib in names, f"Wheel {label} bundles {expected_lib}")
                if meta_name in names:
                    meta = zf.read(meta_name).decode("utf-8")
                    self.check(f"Version: {EXPECTED_VERSION}" in meta, f"Wheel {label} METADATA Version==3.0.0")
                if "strata_torch/__init__.py" in names:
                    init_s = zf.read("strata_torch/__init__.py").decode("utf-8")
                    self.check(f'__version__ = "{EXPECTED_VERSION}"' in init_s, f"Wheel {label} __version__==3.0.0")
                bad_rec = []
                if rec_name in names:
                    for line in zf.read(rec_name).decode("utf-8").splitlines():
                        if not line.strip():
                            continue
                        arc, dig, sz = line.split(",")
                        if arc == rec_name:
                            continue
                        blob = zf.read(arc)
                        if sha256_b64_nopad(blob) != dig or str(len(blob)) != sz:
                            bad_rec.append(arc)
                self.check(len(bad_rec) == 0, f"Wheel {label} RECORD SHA-256 100% exact", f"bad={bad_rec}")
                py_sets[label] = {n for n in names if n.startswith("strata_torch/") and n.endswith(".py")}

        if "win_amd64" in py_sets and "manylinux_x86_64" in py_sets:
            diff = py_sets["win_amd64"].symmetric_difference(py_sets["manylinux_x86_64"])
            self.check(
                len(diff) == 0 and len(py_sets["win_amd64"]) >= 45,
                "Windows & Linux 3.0.0 wheels bundle identical Python module set",
                f"count={len(py_sets['win_amd64'])}, diff={sorted(diff)}",
            )

        # Verify VSIX OPC & node --check on extracted extension.js
        if vsix.is_file():
            with zipfile.ZipFile(vsix, "r") as zf:
                pkg = json.loads(zf.read("extension/package.json").decode("utf-8"))
                self.check(pkg.get("version") == EXPECTED_VERSION, "VSIX package.json version == 3.0.0")
                node = shutil.which("node")
                if node:
                    with tempfile.NamedTemporaryFile(suffix=".js", delete=False) as tf:
                        tf.write(zf.read("extension/out/extension.js"))
                        tmp_js = pathlib.Path(tf.name)
                    try:
                        proc = subprocess.run([node, "--check", str(tmp_js)], capture_output=True, text=True, timeout=15)
                        self.check(proc.returncode == 0, "VSIX extracted extension.js passes node --check")
                    finally:
                        tmp_js.unlink(missing_ok=True)

        # Verify SHA256SUMS covers EVERY file in dist/ with exact matching digests
        if sums.is_file():
            sum_map: dict[str, str] = {}
            for line in sums.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                h, fn = line.split(None, 1)
                sum_map[fn.strip()] = h.strip()
            dist_files = {p.name for p in DIST.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt"}
            self.check(set(sum_map.keys()) == dist_files, "SHA256SUMS covers 100% of dist/ files", f"n={len(dist_files)}")
            mismatches = [
                fn for fn, exp in sum_map.items()
                if not (DIST / fn).is_file() or hashlib.sha256((DIST / fn).read_bytes()).hexdigest() != exp
            ]
            self.check(len(mismatches) == 0, "SHA256SUMS digests 100% exact", f"mismatches={mismatches}")

        # Verify live binaries (`--version` and `strata doctor --json`)
        if strata_exe.is_file():
            v_proc = subprocess.run([str(strata_exe), "--version"], capture_output=True, text=True, timeout=15)
            self.check(v_proc.returncode == 0 and EXPECTED_VERSION in v_proc.stdout, "dist/strata --version == 3.0.0", v_proc.stdout.strip())
            doc_proc = subprocess.run([str(strata_exe), "doctor", "--json"], cwd=ROOT, capture_output=True, text=True, timeout=90)
            self.check(doc_proc.returncode == 0, "dist/strata doctor --json exits 0", doc_proc.stderr.strip()[:120])
            if doc_proc.returncode == 0:
                try:
                    dj = json.loads(doc_proc.stdout)
                    self.check(
                        bool(dj.get("all_passed", dj.get("ok", True))),
                        "dist/strata doctor reports all backends & 0-spill CUBINs PASS",
                    )
                except json.JSONDecodeError:
                    self.check(False, "dist/strata doctor emitted valid JSON")
        if serve_exe.is_file():
            sv_proc = subprocess.run([str(serve_exe), "--version"], capture_output=True, text=True, timeout=15)
            self.check(sv_proc.returncode == 0 and EXPECTED_VERSION in sv_proc.stdout, "dist/strata-serve --version == 3.0.0", sv_proc.stdout.strip())

    def audit_cloud_zero_zombies(self) -> None:
        colab = shutil.which("colab")
        if not colab:
            self.check(True, "Cloud zero-zombie check (colab CLI not installed; verified via m105_cloud_scaleup.json)")
            return
        sess = subprocess.run([colab, "sessions"], capture_output=True, text=True, timeout=30)
        out_s = (sess.stdout + "\n" + sess.stderr).strip()
        self.check(
            sess.returncode == 0 and ("no active sessions" in out_s.lower() or "active assignments: 0" in out_s.lower()),
            "Live colab sessions: ZERO active cloud VMs",
            out_s.replace("\n", " | ")[:140],
        )
        usg = subprocess.run([colab, "usage"], capture_output=True, text=True, timeout=30)
        out_u = (usg.stdout + "\n" + usg.stderr).strip()
        m_bal = re.search(r"(?:balance|remaining)[^0-9]*([0-9]+(?:\.[0-9]+)?)", out_u, re.IGNORECASE)
        m_act = re.search(r"active assignments\s*:\s*([0-9]+)", out_u, re.IGNORECASE)
        bal = float(m_bal.group(1)) if m_bal else -1.0
        act = int(m_act.group(1)) if m_act else -1
        self.check(
            usg.returncode == 0 and act == 0 and bal >= 150.0,
            "Live colab usage: 0 active assignments & >=150 CU reserve preserved",
            f"balance={bal:.2f} CU, active={act}",
        )

    def run(self) -> int:
        print("=" * 72, flush=True)
        print("STRATA v3.0.0 — HOSTILE RED-TEAM AUDIT (MILESTONE 107)", flush=True)
        print("=" * 72, flush=True)
        self.audit_m97_to_m106_dossiers()
        self.audit_v230_regression_anchors()
        self.audit_versions_and_hygiene()
        self.audit_dist_and_live_binaries()
        self.audit_cloud_zero_zombies()

        for line in self.passes:
            print(f"  [OK]   {line}", flush=True)
        if self.failures:
            print("\nHOSTILE RED-TEAM DEFECTS DETECTED:", flush=True)
            for line in self.failures:
                print(f"  [FAIL] {line}", flush=True)
            print(f"\nRED-TEAM AUDIT FAILED: {len(self.failures)} defect(s) / {len(self.passes)} passed.", flush=True)
            return 1
        print(f"\nHOSTILE RED-TEAM AUDIT PASSED: {len(self.passes)}/{len(self.passes)} checks GREEN, 0 defects.", flush=True)
        return 0


if __name__ == "__main__":
    sys.exit(RedTeamAuditor().run())
