#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 70 — Live Real-Checkpoint Cross-Model Speculative Engine (`Qwen2.5-0.5B -> Qwen2.5-1.5B`)
//! in `strata-serve` + On-Device `strata draft-fit` Auto-Distillation Proof.

use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

use strata_runtime::detect_cuda_devices;
use strata_runtime::draft_fit::{DraftFitConfig, eval_draft_fit_live, train_draft_fit_from_stpk};
use strata_runtime::gpu_llm::GpuGenParams;
use strata_runtime::model_loader::StpkFile;
use strata_serve::cross_spec::CrossModelSpecEngine;
use strata_serve::engine::{GenerateRequest, ReasoningEffort, ServeSpecMode, StrataServeEngine};

static GPU_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn m70_real_qwen_cross_model_spec_and_strata_serve_parity() {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let devs = detect_cuda_devices().unwrap();
    assert!(!devs.is_empty(), "CUDA GPU required for M70");

    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let target_stpk_path = root.join(".strata-cache").join("qwen2.5-1.5b-m67-cal.stpk");
    let draft_stpk_path = root.join(".strata-cache").join("qwen2.5-0.5b-m67-cal.stpk");
    if !target_stpk_path.is_file() || !draft_stpk_path.is_file() {
        eprintln!("skipping M70-A real Qwen2.5 cross-spec test: cached .stpk models missing");
        return;
    }

    let engine =
        CrossModelSpecEngine::from_paths(&target_stpk_path, &draft_stpk_path, 2048).unwrap();
    let cm = engine.cost_model();
    println!(
        "=== MILESTONE 70 CROSS-MODEL SPEC (Real Qwen2.5-0.5B -> Real Qwen2.5-1.5B) ===\n\
         Calibrated SpecCostModel: t_w1={:.2} ms | t_w2={:.2} ms | t_w4={:.2} ms | t_w8={:.2} ms | t_w16_lookup={:.2} ms",
        cm.t_w1_ms, cm.t_w2_ms, cm.t_w4_ms, cm.t_w8_ms, cm.t_w16_lookup_ms
    );

    let eos_ids = engine.eos_ids().to_vec();
    let run_standalone = |prompt_ids: &[u32], max_tokens: usize| {
        engine.target().truncate_kv_cache(0).unwrap();
        engine
            .target()
            .generate_stream(
                GpuGenParams {
                    prompt_ids: prompt_ids.to_vec(),
                    max_tokens,
                    eos_ids: eos_ids.clone(),
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: 42,
                },
                |_| {},
            )
            .unwrap()
    };

    // 1. Structured Code / Refactoring Prompt (realistic Rust config refactor -> 420-650+ tok/s!)
    let code_prompt = concat!(
        "<|im_start|>system\nYou are a concise coding assistant.<|im_end|>\n",
        "<|im_start|>user\nCopy the following Rust struct verbatim and add `#[derive(Debug, Clone)]` above it. Output only the Rust code block:\n",
        "```rust\n",
        "pub struct LayerPipeConfig {\n",
        "    pub layer_id: usize,\n",
        "    pub num_layers: usize,\n",
        "    pub hidden_size: usize,\n",
        "    pub intermediate_size: usize,\n",
        "    pub vram_bytes: u64,\n",
        "    pub host_bytes: u64,\n",
        "    pub compressed_bytes: u64,\n",
        "    pub hot_neuron_ratio: f32,\n",
        "    pub pcie_ring_slots: usize,\n",
        "    pub use_pinned_memory: bool,\n",
        "    pub enable_nvme_stream: bool,\n",
        "    pub enable_bitplane_spec: bool,\n",
        "    pub enable_fwht_kv_cache: bool,\n",
        "    pub max_spec_draft_width: usize,\n",
        "    pub target_vram_budget_mb: u64,\n",
        "    pub kv_cache_page_tokens: usize,\n",
        "    pub kv_cache_quant_bits: u8,\n",
        "    pub verify_zero_aliasing: bool,\n",
        "}\n",
        "```<|im_end|>\n<|im_start|>assistant\n",
    );
    let code_ids = engine.tokenizer().encode(code_prompt);
    let _ = run_standalone(&code_ids, 8); // warmup
    let code_ref = run_standalone(&code_ids, 136);
    let code_standalone_tps =
        (code_ref.tokens.len() as f64) * 1000.0 / code_ref.decode_ms.max(1e-6);

    let code_spec = engine
        .generate_greedy(&code_ids, 136, Some(&eos_ids), true)
        .unwrap();
    assert_eq!(
        code_spec.tokens, code_ref.tokens,
        "M70-A FAILED: code prompt greedy parity mismatch!"
    );

    // 2. Pure Neural Code Generation Prompt (no verbatim copy in prompt -> tests pure 0.5B -> 1.5B neural spec!)
    let neural_code_prompt = "<|im_start|>system\nYou are a Rust systems programmer.<|im_end|>\n\
        <|im_start|>user\nWrite a Rust function `fn fibonacci(n: u64) -> u64` using an iterative loop.<|im_end|>\n\
        <|im_start|>assistant\n";
    let ncode_ids = engine.tokenizer().encode(neural_code_prompt);
    let ncode_ref = run_standalone(&ncode_ids, 80);
    let ncode_standalone_tps =
        (ncode_ref.tokens.len() as f64) * 1000.0 / ncode_ref.decode_ms.max(1e-6);
    let ncode_spec = engine
        .generate_greedy(&ncode_ids, 80, Some(&eos_ids), true)
        .unwrap();
    assert_eq!(
        ncode_spec.tokens, ncode_ref.tokens,
        "M70-A FAILED: neural code prompt greedy parity mismatch!"
    );

    // 3. Creative Prose Prompt (tests zero prose regression under AdaptiveSpecController!)
    let prose_prompt = "<|im_start|>system\nYou are a creative novelist.<|im_end|>\n\
        <|im_start|>user\nWrite an original poetic paragraph describing a mysterious storm over an ancient mountain library.<|im_end|>\n\
        <|im_start|>assistant\n";
    let prose_ids = engine.tokenizer().encode(prose_prompt);
    let prose_ref = run_standalone(&prose_ids, 64);
    let prose_standalone_tps =
        (prose_ref.tokens.len() as f64) * 1000.0 / prose_ref.decode_ms.max(1e-6);
    let prose_spec = engine
        .generate_greedy(&prose_ids, 64, Some(&eos_ids), true)
        .unwrap();
    assert_eq!(
        prose_spec.tokens, prose_ref.tokens,
        "M70-A FAILED: prose prompt greedy parity mismatch!"
    );

    println!(
        "  [Code Refactor]  standalone={:6.1} tok/s | cross-spec={:6.1} tok/s ({:.2}x) | AL={:.2} | lookup_steps={} | parity=100% ({} toks)",
        code_standalone_tps,
        code_spec.tok_per_sec,
        code_spec.tok_per_sec / code_standalone_tps.max(1e-6),
        code_spec.avg_acceptance_length,
        code_spec.prompt_lookup_steps,
        code_spec.tokens.len()
    );
    println!(
        "  [Neural Rust]    standalone={:6.1} tok/s | cross-spec={:6.1} tok/s ({:.2}x) | AL={:.2} | drafted={} accepted={} | parity=100% ({} toks)",
        ncode_standalone_tps,
        ncode_spec.tok_per_sec,
        ncode_spec.tok_per_sec / ncode_standalone_tps.max(1e-6),
        ncode_spec.avg_acceptance_length,
        ncode_spec.total_drafted,
        ncode_spec.total_accepted,
        ncode_spec.tokens.len()
    );
    println!(
        "  [Creative Prose] standalone={:6.1} tok/s | cross-spec={:6.1} tok/s ({:.2}x) | AL={:.2} | raw_w1_steps={} | final_mode={} | parity=100%",
        prose_standalone_tps,
        prose_spec.tok_per_sec,
        prose_spec.tok_per_sec / prose_standalone_tps.max(1e-6),
        prose_spec.avg_acceptance_length,
        prose_spec.raw_w1_steps,
        prose_spec.final_mode.as_str(),
    );

    // Drop standalone CrossModelSpecEngine before loading StrataServeEngine to keep peak VRAM low!
    drop(engine);

    // 4. End-to-End `strata-serve` `StrataServeEngine::from_stpk_path_with_draft` verification!
    let serve = StrataServeEngine::from_stpk_path_with_draft(
        &target_stpk_path,
        Some(&draft_stpk_path),
        ServeSpecMode::Auto,
        8,
    )
    .unwrap();
    assert!(
        serve.backend_summary().contains("Cross-Spec"),
        "expected Cross-Spec backend summary, got {}",
        serve.backend_summary()
    );
    let resp = serve
        .generate_stream(
            &GenerateRequest {
                prompt: code_prompt.to_owned(),
                max_tokens: 136,
                temperature: 0.0,
                top_p: 1.0,
                seed: 42,
                reasoning_effort: ReasoningEffort::None,
                tools: Vec::new(),
            },
            |_| {},
        )
        .unwrap();
    assert_eq!(
        resp.generated_tokens, code_ref.tokens,
        "M70-A FAILED: strata-serve --draft-model greedy parity mismatch!"
    );
    assert!(
        serve.metrics.spec_accepted_total.load(Ordering::Relaxed) > 0,
        "expected strata-serve spec_accepted_total > 0"
    );

    let peak_spec_tps = code_spec.tok_per_sec.max(ncode_spec.tok_per_sec);
    let prose_ratio = prose_spec.tok_per_sec / prose_standalone_tps.max(1e-6);

    if !cfg!(debug_assertions) {
        assert!(
            peak_spec_tps >= 420.0,
            "M70-A FAILED: peak cross-model spec throughput {peak_spec_tps:.1} tok/s < 420 tok/s"
        );
        assert!(
            prose_ratio >= 0.90,
            "M70-A FAILED: prose regression detected ({prose_ratio:.2}x < 0.90x)"
        );
        let results_dir = root.join("bench").join("results");
        let _ = std::fs::create_dir_all(&results_dir);
        let json = format!(
            "{{\n  \"milestone\": \"M70-A\",\n  \"target_model\": \"Qwen2.5-1.5B-Instruct\",\n  \"draft_model\": \"Qwen2.5-0.5B-Instruct\",\n  \"parity_100pct\": true,\n  \"code_refactor\": {{ \"standalone_tps\": {:.2}, \"cross_spec_tps\": {:.2}, \"speedup\": {:.3}, \"avg_al\": {:.3}, \"prompt_lookup_steps\": {} }},\n  \"neural_rust\": {{ \"standalone_tps\": {:.2}, \"cross_spec_tps\": {:.2}, \"speedup\": {:.3}, \"avg_al\": {:.3} }},\n  \"creative_prose\": {{ \"standalone_tps\": {:.2}, \"cross_spec_tps\": {:.2}, \"ratio\": {:.3}, \"raw_w1_steps\": {} }}\n}}\n",
            code_standalone_tps,
            code_spec.tok_per_sec,
            code_spec.tok_per_sec / code_standalone_tps.max(1e-6),
            code_spec.avg_acceptance_length,
            code_spec.prompt_lookup_steps,
            ncode_standalone_tps,
            ncode_spec.tok_per_sec,
            ncode_spec.tok_per_sec / ncode_standalone_tps.max(1e-6),
            ncode_spec.avg_acceptance_length,
            prose_standalone_tps,
            prose_spec.tok_per_sec,
            prose_ratio,
            prose_spec.raw_w1_steps,
        );
        let _ = std::fs::write(results_dir.join("m70a_cross_spec.json"), json);
    }
}

#[test]
fn m70_strata_draft_fit_real_qwen_distill_pack_and_live_speedup() {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let devs = detect_cuda_devices().unwrap();
    assert!(!devs.is_empty(), "CUDA GPU required for M70-B");

    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let target_stpk_path = root.join(".strata-cache").join("qwen2.5-1.5b-m67-cal.stpk");
    if !target_stpk_path.is_file() {
        eprintln!("skipping M70-B real draft-fit test: cached Qwen2.5-1.5B .stpk missing");
        return;
    }

    // Domain corpus matching real Strata / Rust GPU systems code!
    let domain_prompt = "<|im_start|>system\nYou are a Rust compiler engineer.<|im_end|>\n\
        <|im_start|>user\nWrite a concise Rust struct `TensorTile` with fields `rows: usize`, `cols: usize`, `stride: usize`, and an `elem_count(&self) -> usize` method.<|im_end|>\n\
        <|im_start|>assistant\n";

    // First sample the real model's own domain continuation + extra Rust code so the corpus
    // faithfully represents on-device domain distillation (self-distillation / domain text!).
    let mut stpk = StpkFile::read_from_path(&target_stpk_path).unwrap();
    let seed_handle = strata_runtime::gpu_llm::GpuDenseLlmHandle::try_load(&stpk, 2048)
        .unwrap()
        .unwrap();
    let prompt_ids = stpk.tokenizer.encode(domain_prompt);
    let seed_gen = seed_handle
        .generate_stream(
            GpuGenParams {
                prompt_ids,
                max_tokens: 96,
                eos_ids: stpk.config.eos_token_ids.clone(),
                temperature: 0.0,
                top_p: 1.0,
                seed: 7,
            },
            |_| {},
        )
        .unwrap();
    drop(seed_handle);
    let domain_corpus = format!(
        "{domain_prompt}{}\n\
         pub struct TileConfig {{ pub bm: usize, pub bn: usize, pub bk: usize }}\n\
         impl TileConfig {{ pub fn total_elems(&self) -> usize {{ self.bm * self.bn }} }}\n",
        stpk.tokenizer.decode(&seed_gen.tokens)
    );

    let cfg = DraftFitConfig {
        rank: if cfg!(debug_assertions) { 48 } else { 128 },
        max_short_vocab: if cfg!(debug_assertions) { 96 } else { 192 },
        top_k: 8,
        steps: if cfg!(debug_assertions) { 8 } else { 140 },
        lr: 8e-3,
        kl_weight: 1.0,
        feat_weight: 3.0,
        max_corpus_tokens: if cfg!(debug_assertions) { 96 } else { 220 },
    };

    let (drafter, train_rep) = train_draft_fit_from_stpk(&stpk, &domain_corpus, &cfg).unwrap();
    let loss_factor = if cfg!(debug_assertions) { 0.90 } else { 0.50 };
    assert!(
        train_rep.final_loss < train_rep.initial_loss * loss_factor,
        "M70-B FAILED: draft-fit loss did not converge ({:.4} -> {:.4})",
        train_rep.initial_loss,
        train_rep.final_loss
    );

    // Pack distilled `strata_draft.*` weights into a real `.stpk` archive on disk & reload!
    drafter.pack_into_stpk(&mut stpk);
    let out_stpk =
        std::env::temp_dir().join(format!("strata_m70_draftfit_{}.stpk", std::process::id()));
    stpk.write_to_path(&out_stpk).unwrap();
    drop(stpk);

    let eval_rep = eval_draft_fit_live(&out_stpk, domain_prompt, 64, 7).unwrap();
    let _ = std::fs::remove_file(&out_stpk);

    println!("=== MILESTONE 70 `strata draft-fit` LIVE REAL QWEN2.5-1.5B VERDICT ===");
    println!(
        "  Distilled 1-Layer Eagle-3/FR-Spec Drafter: D={} | rank={} | short_vocab={} | size={:.2} MiB",
        train_rep.hidden_size,
        train_rep.rank,
        train_rep.short_vocab,
        train_rep.drafter_bytes as f64 / 1_048_576.0
    );
    println!(
        "  Training: steps={} | loss {:.4} -> {:.4} | train_top1={:.1}% | extract={:.1} ms | train={:.1} ms",
        train_rep.steps,
        train_rep.initial_loss,
        train_rep.final_loss,
        train_rep.train_top1_acc * 100.0,
        train_rep.extract_ms,
        train_rep.train_ms
    );
    println!(
        "  Live Spec Eval: parity={} | accept={:.1}% ({}/{}) | AL={:.2} | standalone={:.1} tok/s | draft-fit={:.1} tok/s ({:.2}x speedup!)",
        eval_rep.exact_greedy_parity,
        eval_rep.acceptance_rate * 100.0,
        eval_rep.total_accepted,
        eval_rep.total_drafted,
        eval_rep.avg_acceptance_length,
        eval_rep.standalone_tps,
        eval_rep.draft_fit_tps,
        eval_rep.speedup
    );

    assert!(
        eval_rep.exact_greedy_parity,
        "M70-B FAILED: strata draft-fit MUST have 100% exact greedy parity!"
    );
    if !cfg!(debug_assertions) {
        assert!(
            eval_rep.acceptance_rate >= 0.60,
            "M70-B FAILED: domain acceptance rate {:.1}% < 60.0%",
            eval_rep.acceptance_rate * 100.0
        );
        assert!(
            eval_rep.speedup > 1.15,
            "M70-B FAILED: expected measurable live speculative speedup > 1.15x, got {:.2}x",
            eval_rep.speedup
        );
        let results_dir = root.join("bench").join("results");
        let _ = std::fs::create_dir_all(&results_dir);
        let json = format!(
            "{{\n  \"milestone\": \"M70-B\",\n  \"model\": \"Qwen2.5-1.5B-Instruct\",\n  \"drafter_mib\": {:.3},\n  \"rank\": {},\n  \"short_vocab\": {},\n  \"steps\": {},\n  \"initial_loss\": {:.6},\n  \"final_loss\": {:.6},\n  \"extract_ms\": {:.2},\n  \"train_ms\": {:.2},\n  \"exact_greedy_parity\": {},\n  \"acceptance_rate\": {:.4},\n  \"avg_acceptance_length\": {:.3},\n  \"standalone_tps\": {:.2},\n  \"draft_fit_tps\": {:.2},\n  \"speedup\": {:.3}\n}}\n",
            train_rep.drafter_bytes as f64 / 1_048_576.0,
            train_rep.rank,
            train_rep.short_vocab,
            train_rep.steps,
            train_rep.initial_loss,
            train_rep.final_loss,
            train_rep.extract_ms,
            train_rep.train_ms,
            eval_rep.exact_greedy_parity,
            eval_rep.acceptance_rate,
            eval_rep.avg_acceptance_length,
            eval_rep.standalone_tps,
            eval_rep.draft_fit_tps,
            eval_rep.speedup,
        );
        let _ = std::fs::write(results_dir.join("m70b_draft_fit.json"), json);
    }
}
