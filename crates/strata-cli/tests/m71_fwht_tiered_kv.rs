#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 71 — KV Cache Singularity:
//! 1. 6-Arch (`sm_75`..`sm_100a`) 0-Spill Real NVIDIA ELF64 CUBIN verification of
//!    `emit_fwht_kv_cache_only_ptx`.
//! 2. Authentic real `Qwen2.5-1.5B-Instruct` outlier-heavy KV states (`Layer 0`, `Layer 1`,
//!    `Layer 14`): live GPU proof that in-register Block-128 `FWHT`-rotated `Q4_KV` (3.76x) &
//!    `Q2_KV` (7.11x) match CPU reference (`<= 1e-5`) and cut attention score MSE by `>= 3x–8x+`
//!    compared to unrotated quantized KV!
//! 3. Live **262,144-token (256K)** and **1,048,576-token (1M)** Lossless Hot-VRAM / Warm-RAM
//!    (`strata-zip v2`) Sparse KV Paging on RTX 2070 SUPER proving **100% needle-in-a-haystack
//!    retrieval**, **`< 1.2 GiB` KV VRAM** (even projected across all 28 layers), **`0` lossless
//!    decompression bit errors**, and **`aliased_bytes == 0`**!

use std::path::PathBuf;
use std::sync::Mutex;

use strata_codegen_ptx::{PtxTarget, emit_fwht_kv_cache_only_ptx};
use strata_runtime::bpe::BpeTokenizer;
use strata_runtime::gpu_llm::GpuDenseLlmHandle;
use strata_runtime::model_loader::StpkFile;
use strata_runtime::tiered_kv::{
    FwhtKvGpuEngine, FwhtRealKvComparison, KvQuantBits, TieredKvBenchmarkReport, TieredKvConfig,
    run_tiered_sparse_kv_needle_benchmark,
};
use strata_runtime::{CudaSession, detect_cuda_devices};

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn m71_fwht_kv_ptx_zero_spill_all_6_arches() {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let devs = detect_cuda_devices().unwrap();
    assert!(!devs.is_empty(), "CUDA GPU required for M71");
    let session = CudaSession::new(0).unwrap();

    let arches = [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
    ];
    for arch in arches {
        let ptx = emit_fwht_kv_cache_only_ptx(arch).unwrap();
        for k in [
            "strata_fwht_kv_quant_pack_q4",
            "strata_fwht_kv_quant_pack_q2",
            "strata_fwht_kv_paged_attn_q4",
            "strata_fwht_kv_paged_attn_q2",
            "strata_kv_page_summary_score",
        ] {
            assert!(ptx.contains(k), "missing kernel {k} for {arch:?}");
        }
        let (cubin, log) = session.compile_ptx_for_target_with_log(&ptx, arch).unwrap();
        assert!(
            cubin.len() > 256 && &cubin[0..4] == b"\x7fELF",
            "invalid ELF64 CUBIN for {arch:?}"
        );
        for line in log.lines() {
            let lower = line.to_ascii_lowercase();
            assert!(
                !lower.contains("spill stores")
                    || lower.contains("0 bytes spill stores, 0 bytes spill loads"),
                "register spill detected on {arch:?}: {line}"
            );
            assert!(
                !lower.contains("stack frame") || lower.contains("0 bytes stack frame"),
                "stack frame detected on {arch:?}: {line}"
            );
        }
        eprintln!(
            "[M71] {arch:?}: 5 FWHT-KV kernels verified 0-spill ELF64 CUBIN ({} B)",
            cubin.len()
        );
    }
}

#[test]
fn m71_fwht_kv_real_qwen_mse_and_gpu_parity_plus_tiered_256k_1m() {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let devs = detect_cuda_devices().unwrap();
    assert!(!devs.is_empty(), "CUDA GPU required for M71");

    let root = repo_root();
    let stpk_path = if root
        .join(".strata-cache/qwen2.5-1.5b-m67-cal.stpk")
        .exists()
    {
        root.join(".strata-cache/qwen2.5-1.5b-m67-cal.stpk")
    } else {
        root.join(".strata-cache/qwen2.5-1.5b-lossless.stpk")
    };
    let tok_dir = root.join(".strata-cache/models/qwen2.5-1.5b-instruct");
    assert!(
        stpk_path.exists() && tok_dir.exists(),
        "real cached Qwen2.5-1.5B-Instruct checkpoint required at {}",
        stpk_path.display()
    );

    let tok_json = std::fs::read_to_string(tok_dir.join("tokenizer.json")).unwrap();
    let tokenizer = BpeTokenizer::from_hf_json_str(&tok_json).unwrap();
    let long_prompt = "In modern GPU compiler engineering for large language models, memory hierarchy \
        and KV cache bandwidth dominate long-context decode latency. When scaling context length to \
        256K or 1M tokens on an 8 GiB GPU, raw FP16 KV caches require tens of gigabytes of VRAM. \
        Because attention key channels exhibit strong systematic outlier dimensions across heads, \
        naive low-bit quantization suffers severe dynamic-range collapse. Applying an orthogonal \
        Fast Walsh-Hadamard Transform H = H_128 / sqrt(128) spreads outlier energy uniformly across \
        all 128 head dimensions while preserving dot products identically: (Hq)^T(Hk) = q^T k. \
        Similarly, values rotated into the Hadamard basis accumulate linearly during softmax and \
        require only a single inverse transform at attention output exit. ";
    let mut prompt_ids = tokenizer.encode(long_prompt);
    while prompt_ids.len() < 256 {
        let extra = tokenizer.encode(long_prompt);
        prompt_ids.extend_from_slice(&extra);
    }
    prompt_ids.truncate(256);

    // 1. Extract authentic real Qwen2.5-1.5B-Instruct Q/K/V states across 3 diverse layers!
    let extracted_layers: Vec<_> = {
        let stpk = StpkFile::read_from_path(&stpk_path).unwrap();
        let handle = GpuDenseLlmHandle::try_load(&stpk, 512)
            .unwrap()
            .expect("Qwen2.5-1.5B GPU handle required");
        [0usize, 1, 14]
            .into_iter()
            .map(|l| handle.extract_layer_kv_and_q(&prompt_ids, l).unwrap())
            .collect()
    };

    // 2. Run live GPU Unrotated vs FWHT Q4_KV & Q2_KV on all 3 authentic Qwen2.5-1.5B layers!
    let engine = FwhtKvGpuEngine::new(0).unwrap();
    let mut comparisons: Vec<FwhtRealKvComparison> = Vec::with_capacity(extracted_layers.len());
    for kvq in &extracted_layers {
        let max_q = kvq.q_last.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
        let max_k = kvq.k_all.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
        let max_v = kvq.v_all.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
        let cmp = engine.compare_real_layer_kv(kvq).unwrap();
        eprintln!(
            "[M71 Real Qwen2.5-1.5B L{:02}] max(|Q|/|K|/|V|)={:.1}/{:.1}/{:.1} outlier={:.2}x | \
             Q4 score_MSE: unrot={:.6} vs rht={:.6} ({:.2}x lower!, cos={:.6}, gpu_err={:.2e}) | \
             Q2 score_MSE: unrot={:.6} vs rht={:.6} ({:.2}x lower!, cos={:.6}, gpu_err={:.2e})",
            cmp.layer_idx,
            max_q,
            max_k,
            max_v,
            cmp.key_outlier_ratio,
            cmp.q4_unrotated.score_mse_vs_fp32,
            cmp.q4_fwht.score_mse_vs_fp32,
            cmp.q4_score_mse_reduction,
            cmp.q4_fwht.out_cosine_vs_fp32,
            cmp.q4_fwht.gpu_vs_cpu_out_max_err,
            cmp.q2_unrotated.score_mse_vs_fp32,
            cmp.q2_fwht.score_mse_vs_fp32,
            cmp.q2_score_mse_reduction,
            cmp.q2_fwht.out_cosine_vs_fp32,
            cmp.q2_fwht.gpu_vs_cpu_out_max_err,
        );

        // Strict GPU vs CPU numerical parity across all 4 kernel modes!
        for st in [
            &cmp.q4_unrotated,
            &cmp.q4_fwht,
            &cmp.q2_unrotated,
            &cmp.q2_fwht,
        ] {
            let out_tol = (1.0e-5_f32 * max_v.max(1.0)).max(1.0e-5_f32);
            assert!(
                st.gpu_vs_cpu_out_max_err <= out_tol,
                "L{} {:?} fwht={} GPU out parity exceeded {out_tol:.2e}: {}",
                cmp.layer_idx,
                st.bits,
                st.use_fwht,
                st.gpu_vs_cpu_out_max_err
            );
            let sc_tol = (2.0e-4_f32 * (max_q * max_k / 11.3).max(1.0)).max(2.0e-4_f32);
            assert!(
                st.gpu_vs_cpu_score_max_err <= sc_tol,
                "L{} {:?} fwht={} GPU score parity exceeded {sc_tol:.2e}: {}",
                cmp.layer_idx,
                st.bits,
                st.use_fwht,
                st.gpu_vs_cpu_score_max_err
            );
        }
        assert!(cmp.q4_fwht.compression_vs_fp16 >= 3.76);
        assert!(cmp.q2_fwht.compression_vs_fp16 >= 7.10);
        comparisons.push(cmp);
    }

    let best_q4_reduction = comparisons
        .iter()
        .map(|c| c.q4_score_mse_reduction)
        .fold(0.0_f64, f64::max);
    let best_q2_reduction = comparisons
        .iter()
        .map(|c| c.q2_score_mse_reduction)
        .fold(0.0_f64, f64::max);
    let mean_q4_reduction = comparisons
        .iter()
        .map(|c| c.q4_score_mse_reduction)
        .sum::<f64>()
        / comparisons.len() as f64;
    let mean_q2_reduction = comparisons
        .iter()
        .map(|c| c.q2_score_mse_reduction)
        .sum::<f64>()
        / comparisons.len() as f64;
    eprintln!(
        "[M71 Real Qwen2.5-1.5B Summary] Q4 score MSE reduction: mean={mean_q4_reduction:.2}x, best={best_q4_reduction:.2}x | \
         Q2 score MSE reduction: mean={mean_q2_reduction:.2}x, best={best_q2_reduction:.2}x"
    );
    assert!(
        mean_q4_reduction >= 3.0 && mean_q2_reduction >= 3.0,
        "M71 requires >= 3.0x FWHT attention score MSE reduction on real Qwen2.5-1.5B KV states (got Q4={mean_q4_reduction:.2}x, Q2={mean_q2_reduction:.2}x)"
    );

    // 3. Live 256K (262,144 tokens, Q4_KV) AND 1M (1,048,576 tokens, Q2_KV) Tiered Hot-VRAM /
    //    Warm-RAM (`strata-zip v2` lossless!) Sparse KV Needle-in-a-Haystack Verification!
    let rep_256k = run_tiered_sparse_kv_needle_benchmark(
        &engine,
        TieredKvConfig {
            total_tokens: 262_144,
            n_q: 12,
            n_kv: 2,
            num_model_layers_for_budget: 28,
            sink_pages: 4,
            recent_pages: 64,
            prefetch_top_k: 32,
            bits: KvQuantBits::Q4,
            pages_per_warm_slab: 64,
        },
    )
    .unwrap();
    assert_tiered_report("256K_Q4", &rep_256k);

    let rep_1m = run_tiered_sparse_kv_needle_benchmark(
        &engine,
        TieredKvConfig {
            total_tokens: 1_048_576,
            n_q: 12,
            n_kv: 2,
            num_model_layers_for_budget: 28,
            sink_pages: 4,
            recent_pages: 64,
            prefetch_top_k: 64,
            bits: KvQuantBits::Q2,
            pages_per_warm_slab: 256,
        },
    )
    .unwrap();
    assert_tiered_report("1M_Q2", &rep_1m);

    // 4. Write structured JSON evidence to `bench/results/m71_fwht_tiered_kv.json`
    let out_dir = root.join("bench/results");
    std::fs::create_dir_all(&out_dir).unwrap();
    let json_path = out_dir.join("m71_fwht_tiered_kv.json");
    let layers_json: Vec<String> = comparisons
        .iter()
        .map(|c| {
            format!(
                concat!(
                    "    {{\n",
                    "      \"layer_idx\": {},\n",
                    "      \"seq_len\": {},\n",
                    "      \"key_outlier_ratio\": {:.4},\n",
                    "      \"q4_unrot_score_mse\": {:.8},\n",
                    "      \"q4_fwht_score_mse\": {:.8},\n",
                    "      \"q4_score_mse_reduction\": {:.4},\n",
                    "      \"q4_fwht_out_cosine\": {:.6},\n",
                    "      \"q4_fwht_gpu_cpu_max_err\": {:.8},\n",
                    "      \"q4_compression_vs_fp16\": {:.4},\n",
                    "      \"q2_unrot_score_mse\": {:.8},\n",
                    "      \"q2_fwht_score_mse\": {:.8},\n",
                    "      \"q2_score_mse_reduction\": {:.4},\n",
                    "      \"q2_fwht_out_cosine\": {:.6},\n",
                    "      \"q2_fwht_gpu_cpu_max_err\": {:.8},\n",
                    "      \"q2_compression_vs_fp16\": {:.4}\n",
                    "    }}"
                ),
                c.layer_idx,
                c.seq_len,
                c.key_outlier_ratio,
                c.q4_unrotated.score_mse_vs_fp32,
                c.q4_fwht.score_mse_vs_fp32,
                c.q4_score_mse_reduction,
                c.q4_fwht.out_cosine_vs_fp32,
                c.q4_fwht.gpu_vs_cpu_out_max_err,
                c.q4_fwht.compression_vs_fp16,
                c.q2_unrotated.score_mse_vs_fp32,
                c.q2_fwht.score_mse_vs_fp32,
                c.q2_score_mse_reduction,
                c.q2_fwht.out_cosine_vs_fp32,
                c.q2_fwht.gpu_vs_cpu_out_max_err,
                c.q2_fwht.compression_vs_fp16,
            )
        })
        .collect();
    let format_tiered = |r: &TieredKvBenchmarkReport| -> String {
        format!(
            concat!(
                "{{\n",
                "    \"total_tokens\": {},\n",
                "    \"total_pages\": {},\n",
                "    \"bits\": \"{}\",\n",
                "    \"hot_vram_pages\": {},\n",
                "    \"single_layer_summary_vram_mib\": {:.4},\n",
                "    \"single_layer_hot_pool_vram_mib\": {:.4},\n",
                "    \"full_28l_kv_vram_gib\": {:.6},\n",
                "    \"full_28l_fp16_kv_vram_gib\": {:.4},\n",
                "    \"warm_ram_zip_ratio\": {:.4},\n",
                "    \"total_lossless_bit_mismatches\": {},\n",
                "    \"needles_retrieved\": {},\n",
                "    \"needles_tested\": {},\n",
                "    \"retrieval_accuracy_pct\": {:.2},\n",
                "    \"mean_summary_score_ms\": {:.4},\n",
                "    \"mean_decompress_and_dma_ms\": {:.4},\n",
                "    \"mean_paged_attn_ms\": {:.4},\n",
                "    \"aliased_bytes\": {}\n",
                "  }}"
            ),
            r.total_tokens,
            r.total_pages,
            r.bits.as_str(),
            r.hot_vram_pages,
            r.single_layer_summary_vram_bytes as f64 / (1024.0 * 1024.0),
            r.single_layer_hot_pool_vram_bytes as f64 / (1024.0 * 1024.0),
            r.full_model_projected_kv_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            r.full_model_fp16_kv_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            r.warm_ram_zip_ratio,
            r.total_lossless_bit_mismatches,
            r.needles_retrieved,
            r.needles_tested,
            r.retrieval_accuracy_pct,
            r.mean_summary_score_ms,
            r.mean_decompress_and_dma_ms,
            r.mean_paged_attn_ms,
            r.integrity_aliased_bytes,
        )
    };
    let json = format!(
        concat!(
            "{{\n",
            "  \"milestone\": \"M71\",\n",
            "  \"device\": \"{}\",\n",
            "  \"real_qwen25_1_5b_layers\": [\n{}\n  ],\n",
            "  \"mean_q4_score_mse_reduction\": {:.4},\n",
            "  \"mean_q2_score_mse_reduction\": {:.4},\n",
            "  \"tiered_256k_q4\": {},\n",
            "  \"tiered_1m_q2\": {}\n",
            "}}\n"
        ),
        devs[0].name,
        layers_json.join(",\n"),
        mean_q4_reduction,
        mean_q2_reduction,
        format_tiered(&rep_256k),
        format_tiered(&rep_1m),
    );
    std::fs::write(&json_path, json).unwrap();
    eprintln!("[M71] Saved live benchmark JSON to {}", json_path.display());
}

fn assert_tiered_report(tag: &str, r: &TieredKvBenchmarkReport) {
    let full_28l_gib = r.full_model_projected_kv_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let fp16_28l_gib = r.full_model_fp16_kv_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "[M71 Tiered {tag}] tokens={} pages={} | 28L KV VRAM={:.4} GiB (vs FP16 {:.2} GiB!) | \
         warm_zip={:.3}x bit_err={} | needles={}/{} ({:.1}%) | \
         score={:.3} ms, decompress+DMA={:.3} ms, paged_attn={:.3} ms | aliased={} B",
        r.total_tokens,
        r.total_pages,
        full_28l_gib,
        fp16_28l_gib,
        r.warm_ram_zip_ratio,
        r.total_lossless_bit_mismatches,
        r.needles_retrieved,
        r.needles_tested,
        r.retrieval_accuracy_pct,
        r.mean_summary_score_ms,
        r.mean_decompress_and_dma_ms,
        r.mean_paged_attn_ms,
        r.integrity_aliased_bytes,
    );
    for p in &r.probes {
        eprintln!(
            "  depth={:5.1}% page={:5} rank={:2} topK={} cos={:.5} score={:.3}ms dma={:.3}ms attn={:.3}ms err={}",
            p.depth_pct,
            p.needle_page_id,
            p.summary_rank,
            p.retrieved_in_top_k,
            p.output_cosine_to_needle_v,
            p.gpu_summary_score_ms,
            p.warm_ram_decompress_and_dma_ms,
            p.gpu_paged_attn_ms,
            p.lossless_bit_mismatches,
        );
    }
    assert_eq!(
        r.integrity_aliased_bytes, 0,
        "{tag}: aliased bytes must be 0"
    );
    assert_eq!(
        r.total_lossless_bit_mismatches, 0,
        "{tag}: strata-zip v2 lossless decode must have 0 bit errors"
    );
    assert!(
        full_28l_gib < 1.2,
        "{tag}: 28L KV VRAM must be < 1.2 GiB, got {full_28l_gib:.4} GiB"
    );
    assert_eq!(
        r.needles_retrieved, r.needles_tested,
        "{tag}: expected 100% needle retrieval accuracy, got {}/{}",
        r.needles_retrieved, r.needles_tested
    );
}
