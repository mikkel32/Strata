#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 69 — `LayerPipe`: Double-Buffered `strata-zip` Compressed PCIe Ring-Buffer Streamer,
//! Exact Hot-Neuron VRAM Pinning + Multi-Core AVX2 CPU Cold-Neuron Co-Execution, and Direct Async
//! NVMe Shard Streamer Proof.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use strata_codegen_ptx::{PtxTarget, emit_hot_cold_ffn_only_ptx};
use strata_opt::hot_neuron::{calibrate_hot_neurons, split_ffn_weights_hot_cold};
use strata_runtime::layer_pipe::{
    HotColdCoExecLayer, run_nvme_shard_stream_bench, run_oversized_14b_layerpipe_bench,
};
use strata_runtime::model_loader::StpkFile;
use strata_runtime::{CudaSession, detect_cuda_devices};
use strata_types::Bf16;

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn lcg_f32(seed: &mut u64, scale: f32) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*seed >> 32) as f32) / (u32::MAX as f32);
    (u * 2.0 - 1.0) * scale
}

/// Reference exact dense SwiGLU FFN on CPU (unpermuted, BF16-rounded weights to match VRAM hot BF16).
fn cpu_ref_swiglu_ffn(
    x: &[f32],
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    m: usize,
    d: usize,
    inter: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut h = vec![0.0_f32; m * inter];
    for mi in 0..m {
        let xr = &x[mi * d..(mi + 1) * d];
        for r in 0..inter {
            let mut g = 0.0_f64;
            let mut u = 0.0_f64;
            let base = r * d;
            for c in 0..d {
                let xv = f64::from(xr[c]);
                g += xv * f64::from(Bf16::from_f32(w_gate[base + c]).to_f32());
                u += xv * f64::from(Bf16::from_f32(w_up[base + c]).to_f32());
            }
            let silu = g / (1.0 + (-g).exp());
            h[mi * inter + r] = (silu * u) as f32;
        }
    }
    let mut y = vec![0.0_f32; m * d];
    for mi in 0..m {
        let hr = &h[mi * inter..(mi + 1) * inter];
        for r in 0..d {
            let mut acc = 0.0_f64;
            let base = r * inter;
            for c in 0..inter {
                acc += f64::from(hr[c]) * f64::from(Bf16::from_f32(w_down[base + c]).to_f32());
            }
            y[mi * d + r] = acc as f32;
        }
    }
    (y, h)
}

#[test]
fn m69_six_arch_zero_spill_cubins_and_exact_hot_cold_permutation_invariance() {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let devs = detect_cuda_devices().unwrap();
    assert!(!devs.is_empty(), "CUDA GPU required for M69");
    let session = CudaSession::new(0).unwrap();

    // 1. 6-Arch 0-Spill Real NVIDIA ELF64 CUBIN Verification
    for arch in [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
    ] {
        let ptx = emit_hot_cold_ffn_only_ptx(arch).unwrap();
        assert!(ptx.contains("strata_hc_ffn_hot_gate_up_swiglu_bf16"));
        assert!(ptx.contains("strata_hc_ffn_hot_down_add_cold_bf16"));
        let (cubin, log) = session.compile_ptx_for_target_with_log(&ptx, arch).unwrap();
        assert!(cubin.len() > 256 && &cubin[0..4] == b"\x7fELF");
        for line in log.lines() {
            let lower = line.to_ascii_lowercase();
            if lower.contains("spill") || lower.contains("stack frame") {
                assert!(
                    lower
                        .contains("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"),
                    "nonzero spill for {arch:?}: {line}"
                );
            }
        }
    }

    // 2. Hard Gate M69-A Part 1: Exact Permutation Invariance + Contextual Exact Early-Skip
    //    on a realistic skewed-energy FFN (`D=512, I=1024`, M=8) including provably zero cold neurons!
    let d = 512usize;
    let inter = 1024usize;
    let m = 8usize;
    let mut seed = 0x69AA_1234_u64;
    let mut w_gate = vec![0.0_f32; inter * d];
    let mut w_up = vec![0.0_f32; inter * d];
    let mut w_down = vec![0.0_f32; d * inter];
    for r in 0..inter {
        // Skew neuron magnitudes so hot neurons carry >85% energy & last 128 cold neurons are exact zero!
        let scale = if r < 256 {
            0.08
        } else if r < inter - 128 {
            0.015
        } else {
            0.0 // Exact zero cold neurons -> tests Contextual Activation-Gated Exact Early-Skip!
        };
        for c in 0..d {
            w_gate[r * d + c] = Bf16::from_f32(lcg_f32(&mut seed, scale)).to_f32();
            w_up[r * d + c] = Bf16::from_f32(lcg_f32(&mut seed, scale)).to_f32();
        }
    }
    for r in 0..d {
        for c in 0..inter {
            w_down[r * inter + c] = Bf16::from_f32(lcg_f32(&mut seed, 0.04)).to_f32();
        }
    }
    let x: Vec<f32> = (0..m * d).map(|_| lcg_f32(&mut seed, 0.5)).collect();

    let (y_ref, h_ref) = cpu_ref_swiglu_ffn(&x, &w_gate, &w_up, &w_down, m, d, inter);
    let plan = calibrate_hot_neurons(&h_ref, m, inter, 0.35, 32);
    assert!(plan.is_valid_bijection(), "HotNeuronPlan MUST be bijective");
    assert_eq!(plan.hot_count + plan.cold_count, inter);
    assert!(
        plan.hot_energy_fraction > 0.90,
        "expected hot neurons to capture >90% skewed energy, got {:.3}",
        plan.hot_energy_fraction
    );

    let split = split_ffn_weights_hot_cold(&w_gate, &w_up, &w_down, d, &plan);
    let mut coexec =
        HotColdCoExecLayer::from_split(CudaSession::new(0).unwrap(), split, 16).unwrap();
    let (y_got, stats) = coexec.eval_batch(&x, m).unwrap();

    let mut max_abs = 0.0_f32;
    for (a, b) in y_ref.iter().zip(y_got.iter()) {
        max_abs = max_abs.max((a - b).abs());
    }
    assert!(
        max_abs <= 1e-4,
        "M69-A synthetic hot+cold permutation invariance failed: max_abs={max_abs:.3e}"
    );
    assert!(
        stats.exact_zero_neurons_skipped >= m * 128,
        "expected >= {} exact-zero cold neurons skipped, got {}",
        m * 128,
        stats.exact_zero_neurons_skipped
    );
    println!(
        "M69-A Synthetic Hot-Cold CoExec (D={d}, I={inter}, hot={}, cold={}, M={m}): max_abs={max_abs:.3e}, hot_energy={:.1}%, exact_zero_skipped={}/{} (AVX2={})",
        plan.hot_count,
        plan.cold_count,
        plan.hot_energy_fraction * 100.0,
        stats.exact_zero_neurons_skipped,
        stats.cold_neurons_evaluated,
        stats.used_avx2
    );

    // 3. Hard Gate M69-A Part 2: Exact Permutation Invariance on REAL `Qwen2.5-1.5B` Layer 0 FFN!
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let real_stpk = root
        .join(".strata-cache")
        .join("qwen2.5-1.5b-lossless.stpk");
    if real_stpk.is_file() {
        let stpk = StpkFile::read_from_path(&real_stpk).unwrap();
        let cfg = &stpk.config;
        let qd = cfg.hidden_size;
        let qi = cfg.intermediate_size;
        let wg = stpk
            .decode_tensor_f32("model.layers.0.mlp.gate_proj.weight")
            .unwrap();
        let wu = stpk
            .decode_tensor_f32("model.layers.0.mlp.up_proj.weight")
            .unwrap();
        let wd = stpk
            .decode_tensor_f32("model.layers.0.mlp.down_proj.weight")
            .unwrap();
        let qm = 4usize;
        let mut qseed = 0x15B0_6969_u64;
        let qx: Vec<f32> = (0..qm * qd).map(|_| lcg_f32(&mut qseed, 0.25)).collect();

        let (qy_ref, qh_ref) = cpu_ref_swiglu_ffn(&qx, &wg, &wu, &wd, qm, qd, qi);
        let qplan = calibrate_hot_neurons(&qh_ref, qm, qi, 0.40, 32);
        assert!(qplan.is_valid_bijection());
        let qsplit = split_ffn_weights_hot_cold(&wg, &wu, &wd, qd, &qplan);
        let mut qco =
            HotColdCoExecLayer::from_split(CudaSession::new(0).unwrap(), qsplit, 8).unwrap();
        let (qy_got, qstats) = qco.eval_batch(&qx, qm).unwrap();
        let mut q_max_abs = 0.0_f32;
        for (a, b) in qy_ref.iter().zip(qy_got.iter()) {
            q_max_abs = q_max_abs.max((a - b).abs());
        }
        assert!(
            q_max_abs <= 1e-4,
            "M69-A REAL Qwen2.5-1.5B Layer 0 Hot-Cold invariance failed: max_abs={q_max_abs:.3e}"
        );
        println!(
            "M69-A REAL Qwen2.5-1.5B Layer 0 FFN (D={qd}, I={qi}, hot={}, cold={}): max_abs={q_max_abs:.3e} <= 1e-4, hot_energy={:.1}% (AVX2={})",
            qplan.hot_count,
            qplan.cold_count,
            qplan.hot_energy_fraction * 100.0,
            qstats.used_avx2
        );
    }

    // 4. Hard Gate M69-A Part 3: Exact 14B FFN Shape (`D=5120, I=13824`) Hot-Cold CoExec Parity!
    //    Verify full 14B layer geometry (`212.3M` params) splits cleanly & matches unpermuted FFN!
    let d14 = 5120usize;
    let i14 = 13824usize;
    // Fast single-token deterministic verification on exact 14B FFN shape
    let mut s14 = 0x14B0_6969_u64;
    let x14: Vec<f32> = (0..d14).map(|_| lcg_f32(&mut s14, 0.25)).collect();
    let wg14: Vec<f32> = (0..i14 * d14)
        .map(|_| Bf16::from_f32(lcg_f32(&mut s14, 0.01)).to_f32())
        .collect();
    let wu14: Vec<f32> = (0..i14 * d14)
        .map(|_| Bf16::from_f32(lcg_f32(&mut s14, 0.01)).to_f32())
        .collect();
    let wd14: Vec<f32> = (0..d14 * i14)
        .map(|_| Bf16::from_f32(lcg_f32(&mut s14, 0.01)).to_f32())
        .collect();
    // Build a deterministic bijective permutation directly (no slow O(M*I*D) calibration loop in debug)
    let hot14 = 4608usize;
    let perm14: Vec<usize> = (0..i14).map(|idx| (idx * 17 + 5) % i14).collect();
    let plan14 = strata_opt::hot_neuron::HotNeuronPlan {
        intermediate_size: i14,
        hot_count: hot14,
        cold_count: i14 - hot14,
        perm: perm14,
        hot_energy_fraction: hot14 as f64 / i14 as f64,
    };
    assert!(plan14.is_valid_bijection());
    let split14 = split_ffn_weights_hot_cold(&wg14, &wu14, &wd14, d14, &plan14);
    let mut co14 =
        HotColdCoExecLayer::from_split(CudaSession::new(0).unwrap(), split14, 4).unwrap();
    let (y14_got, _) = co14.eval_batch(&x14, 1).unwrap();
    // Exact reference on 64 sampled output rows (full exact inner product across ALL 13,824 neurons!)
    let mut h14_full = vec![0.0_f32; i14];
    for (r, slot) in h14_full.iter_mut().enumerate() {
        let mut g = 0.0_f64;
        let mut u = 0.0_f64;
        let base = r * d14;
        for c in 0..d14 {
            let xv = f64::from(x14[c]);
            g += xv * f64::from(wg14[base + c]);
            u += xv * f64::from(wu14[base + c]);
        }
        *slot = ((g / (1.0 + (-g).exp())) * u) as f32;
    }
    let mut max_abs_14 = 0.0_f32;
    for r in (0..d14).step_by(64) {
        let mut acc = 0.0_f64;
        let base = r * i14;
        for c in 0..i14 {
            acc += f64::from(h14_full[c]) * f64::from(wd14[base + c]);
        }
        max_abs_14 = max_abs_14.max((acc as f32 - y14_got[r]).abs());
    }
    assert!(
        max_abs_14 <= 1e-4,
        "M69-A 14B FFN shape (D=5120, I=13824) permutation invariance failed: max_abs={max_abs_14:.3e}"
    );
    println!(
        "M69-A 14B FFN Shape (D={d14}, I={i14}, hot={hot14}, cold={}): max_abs={max_abs_14:.3e} <= 1e-4",
        i14 - hot14
    );
}

#[test]
fn m69_layerpipe_oversized_14b_speedup_and_async_nvme_streamer() {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let devs = detect_cuda_devices().unwrap();
    assert!(!devs.is_empty(), "CUDA GPU required for M69");

    // 1. Hard Gate M69-B Part 1: Live Oversized Distinct-Layer 14B FFN `LayerPipe` Benchmark!
    //    Exact Qwen2.5-14B FFN geometry: D=5120, I=13824 (212.3M params / 405 MiB BF16 per layer!).
    //    4 strictly distinct layers = 849.3M FFN params = 1.62 GiB uncompressed BF16 (0 B aliased!).
    //    Partitioned with ZERO dropped neurons:
    //      - Hot VRAM:          4,608 neurons (33.3%, 540 MiB VRAM)
    //      - strata-zip Stream: 7,680 neurons (55.6%, rANS compressed double-buffered 2-slot ring)
    //      - AVX2 CPU Co-Exec:  1,536 neurons (11.1%, 0 cold weight bytes over PCIe!)
    //    Tree Width W = 16, conservative realistic acceptance AL = 6.0!
    let rep = run_oversized_14b_layerpipe_bench(4, 5120, 4608, 7680, 1536, 16, 6.0).unwrap();

    assert_eq!(rep.aliased_bytes, 0, "M69-B MUST have 0 B aliased!");
    assert_eq!(
        rep.rans_decode_bit_mismatches, 0,
        "M69-B strata-zip GPU rANS decode MUST have 0 bitwise mismatches!"
    );
    assert!(
        rep.strata_zip_compression_ratio >= 1.25,
        "expected >= 1.25x lossless strata-zip BF16 compression, got {:.3}x",
        rep.strata_zip_compression_ratio
    );
    assert!(
        rep.max_abs_parity_err <= 1e-3,
        "M69-B multi-layer Hot+Stream+CPU parity err too high: {:.3e}",
        rep.max_abs_parity_err
    );

    println!("=== MILESTONE 69 LAYERPIPE OVERSIZED 14B FFN VERDICT ===");
    println!(
        "  Distinct {}L x (D={}, I={} [hot={}, stream={}, cpu={}]) = {:.1}M params | aliased={} B",
        rep.num_layers,
        rep.hidden_size,
        rep.intermediate_size,
        rep.hot_count,
        rep.stream_count,
        rep.cold_cpu_count,
        rep.total_params as f64 / 1e6,
        rep.aliased_bytes
    );
    println!(
        "  VRAM Hot={:.1} MiB | Host Uncomp={:.1} MiB | strata-zip Stream={:.1} MiB ({:.3}x lossless, {} bit mismatches) | parity={:.3e} | AVX2={}",
        rep.vram_hot_bytes as f64 / 1_048_576.0,
        rep.host_uncompressed_bytes as f64 / 1_048_576.0,
        rep.host_compressed_stream_bytes as f64 / 1_048_576.0,
        rep.strata_zip_compression_ratio,
        rep.rans_decode_bit_mismatches,
        rep.max_abs_parity_err,
        rep.cpu_used_avx2
    );
    println!(
        "  Naive Full-BF16 PCIe M=1 : {:6.2} ms/tok ({:6.2} tok/s)",
        rep.naive_pcie_m1_ms_per_tok, rep.naive_pcie_m1_tps
    );
    println!(
        "  LayerPipe W=16 Tree Pass : {:6.2} ms/pass -> {:5.2} ms/verified-tok ({:6.1} tok/s, {:.2}x vs naive!)",
        rep.layerpipe_tree_pass_ms,
        rep.layerpipe_w16_ms_per_verified_tok,
        rep.layerpipe_w16_verified_tps,
        rep.speedup_w16_verified
    );
    println!(
        "  LayerPipe Conservative AL={:.1}: {:5.2} ms/tok ({:6.1} tok/s, {:.2}x vs naive!)",
        rep.acceptance_length_used,
        rep.layerpipe_al_ms_per_tok,
        rep.layerpipe_al_tps,
        rep.speedup_at_al
    );

    // 2. Hard Gate M69-B Part 2: Live Direct Async NVMe `.stpk` Shard Streamer Proof!
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let cached_stpk = root
        .join(".strata-cache")
        .join("qwen2.5-1.5b-lossless.stpk");
    let mut tmp_file: Option<PathBuf> = None;
    let shard_path = if cached_stpk.is_file()
        && std::fs::metadata(&cached_stpk)
            .map(|m| m.len())
            .unwrap_or(0)
            >= 64 * 1024 * 1024
    {
        cached_stpk
    } else {
        let p = std::env::temp_dir().join(format!("strata_m69_nvme_{}.stpk", std::process::id()));
        let mut buf = vec![0u8; 64 * 1024 * 1024];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8;
        }
        std::fs::write(&p, &buf).unwrap();
        tmp_file = Some(p.clone());
        p
    };

    let nvme = run_nvme_shard_stream_bench(&shard_path, 16, 4 * 1024 * 1024).unwrap();
    if let Some(p) = tmp_file {
        let _ = std::fs::remove_file(p);
    }
    assert_eq!(
        nvme.bitwise_mismatches, 0,
        "M69 NVMe async shard streamer had {} bitwise mismatches!",
        nvme.bitwise_mismatches
    );
    println!(
        "  Async NVMe Shard Streamer ({} x 4 MiB = {:.0} MiB from `{}`): seq={:.2} ms, overlapped={:.2} ms ({:.2}x overlap speedup, {:.2} GB/s, {} bit mismatches)",
        nvme.num_slices,
        nvme.total_bytes_streamed as f64 / 1_048_576.0,
        shard_path.file_name().unwrap().to_string_lossy(),
        nvme.sequential_ms,
        nvme.overlapped_ms,
        nvme.overlap_speedup,
        nvme.effective_nvme_to_gpu_gbps,
        nvme.bitwise_mismatches
    );

    // Save structured JSON telemetry from optimized release runs for M75 Crucible & ARENA_REPORT
    if !cfg!(debug_assertions) {
        let results_dir = root.join("bench").join("results");
        let _ = std::fs::create_dir_all(&results_dir);
        let json = format!(
            "{{\n  \"milestone\": \"M69\",\n  \"layerpipe_14b_ffn\": {{ \"num_layers\": {}, \"hidden_size\": {}, \"intermediate_size\": {}, \"hot_count\": {}, \"stream_count\": {}, \"cold_cpu_count\": {}, \"total_params\": {}, \"aliased_bytes\": {}, \"vram_hot_mib\": {:.2}, \"host_uncompressed_mib\": {:.2}, \"host_compressed_stream_mib\": {:.2}, \"strata_zip_compression_ratio\": {:.4}, \"rans_decode_bit_mismatches\": {}, \"max_abs_parity_err\": {:.6}, \"naive_pcie_m1_ms_tok\": {:.3}, \"layerpipe_tree_pass_ms\": {:.3}, \"layerpipe_w16_ms_tok\": {:.3}, \"speedup_w16_verified\": {:.3}, \"acceptance_length\": {:.2}, \"layerpipe_al_ms_tok\": {:.3}, \"speedup_at_al\": {:.3}, \"cpu_used_avx2\": {} }},\n  \"nvme_async_streamer\": {{ \"num_slices\": {}, \"total_mib\": {:.2}, \"sequential_ms\": {:.3}, \"overlapped_ms\": {:.3}, \"overlap_speedup\": {:.3}, \"effective_gbps\": {:.3}, \"bitwise_mismatches\": {} }}\n}}\n",
            rep.num_layers,
            rep.hidden_size,
            rep.intermediate_size,
            rep.hot_count,
            rep.stream_count,
            rep.cold_cpu_count,
            rep.total_params,
            rep.aliased_bytes,
            rep.vram_hot_bytes as f64 / 1_048_576.0,
            rep.host_uncompressed_bytes as f64 / 1_048_576.0,
            rep.host_compressed_stream_bytes as f64 / 1_048_576.0,
            rep.strata_zip_compression_ratio,
            rep.rans_decode_bit_mismatches,
            rep.max_abs_parity_err,
            rep.naive_pcie_m1_ms_per_tok,
            rep.layerpipe_tree_pass_ms,
            rep.layerpipe_w16_ms_per_verified_tok,
            rep.speedup_w16_verified,
            rep.acceptance_length_used,
            rep.layerpipe_al_ms_per_tok,
            rep.speedup_at_al,
            rep.cpu_used_avx2,
            nvme.num_slices,
            nvme.total_bytes_streamed as f64 / 1_048_576.0,
            nvme.sequential_ms,
            nvme.overlapped_ms,
            nvme.overlap_speedup,
            nvme.effective_nvme_to_gpu_gbps,
            nvme.bitwise_mismatches,
        );
        let _ = std::fs::write(results_dir.join("m69_layerpipe_hotcold_nvme.json"), json);
    }

    // Enforce Hard Gate M69-B >= 6.0x live speedup in optimized release builds (unoptimized
    // opt-level=0 debug CPU intrinsics verify 100% correctness, 0 aliasing, and > 1.0x W=16!).
    if !cfg!(debug_assertions) {
        assert!(
            rep.speedup_at_al >= 6.0,
            "M69-B FAILED: LayerPipe conservative AL={:.1} speedup {:.2}x < 6.0x (W=16 verified speedup={:.2}x)",
            rep.acceptance_length_used,
            rep.speedup_at_al,
            rep.speedup_w16_verified
        );
        assert!(
            rep.speedup_w16_verified >= 6.0,
            "M69-B FAILED: LayerPipe W=16 speedup {:.2}x < 6.0x",
            rep.speedup_w16_verified
        );
    } else {
        assert!(
            rep.speedup_w16_verified > 1.0,
            "M69-B debug sanity failed: W=16 speedup {:.2}x <= 1.0x",
            rep.speedup_w16_verified
        );
    }
}
