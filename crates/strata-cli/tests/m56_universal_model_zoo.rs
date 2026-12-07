#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 56 — Universal 5-Family Model Architecture Zoo Proof Suite:
//!
//! Verifies zero-glue auto-detection, weight-name normalization, `.stpk` packing, exact
//! speculative state rollback (`0.00e0` bitwise for Mamba-2 SSD & Qwen4 DeltaNet), and live
//! `strata-serve` execution across ALL FIVE frontier open-weight families:
//! 1. `DeepSeek-V3/V4 MLA` (compressed latent KV `c_KV` + decoupled RoPE `k_R` + sigmoid-bias MoE)
//! 2. `Llama-3/4 MoE` (GQA + RoPE + QK-Norm + SwiGLU MoE + shared expert)
//! 3. `Qwen2.5/3/4` (Hybrid DeltaNet + QSA + SwiGLU)
//! 4. `Gemma-3/4` (Alternating local sliding-window + global attn, soft-capping, RMSNorm `+1`, GeGLU)
//! 5. `Mamba-2 SSD` (Multi-head causal Conv1D + structured state-space scan + `0.00e0` rollback)

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use strata_runtime::gguf::{GgufFile, GgufTensor, GgufTensorType, GgufValue};
use strata_runtime::model_loader::{
    LoadedCheckpoint, ModelArchConfig, PackOptions, StpkFile, StpkPackPreset,
    normalize_tensor_name, pack_model_to_stpk,
};
use strata_runtime::safetensors::{SafeTensorEntry, write_safetensors};
use strata_serve::architectures::{LoadedFamilyModel, ModelFamily};
use strata_serve::engine::{GenerateRequest, ReasoningEffort, ServeSpecMode, StrataServeEngine};

fn temp_dir(tag: &str) -> PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("strata_m56_{tag}_{ts}"));
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn m56_auto_detect_normalize_and_gguf_all_five_families() {
    // 1. Auto-detect all 5 families from HF `config.json` & GGUF metadata.
    let cases = [
        ("deepseek_v3", ModelFamily::DeepSeekMla),
        ("deepseek_v4", ModelFamily::DeepSeekMla),
        ("llama", ModelFamily::Llama),
        ("llama4", ModelFamily::Llama),
        ("mistral", ModelFamily::Llama),
        ("qwen2", ModelFamily::QwenFamily),
        ("qwen3_moe", ModelFamily::QwenFamily),
        ("qwen4_moe", ModelFamily::QwenFamily),
        ("gemma3", ModelFamily::Gemma),
        ("gemma4", ModelFamily::Gemma),
        ("mamba2", ModelFamily::Mamba2),
        ("jamba", ModelFamily::Mamba2),
    ];
    for (mt, expected) in cases {
        let cfg = ModelArchConfig {
            model_type: mt.to_owned(),
            ..ModelArchConfig::default()
        };
        assert_eq!(ModelFamily::detect(&cfg), expected, "failed detect `{mt}`");
    }

    // 2. Universal weight name normalizer across GGUF & HF variants.
    assert_eq!(
        normalize_tensor_name("token_embd.weight"),
        "model.embed_tokens.weight"
    );
    assert_eq!(
        normalize_tensor_name("backbone.embeddings.weight"),
        "model.embed_tokens.weight"
    );
    assert_eq!(
        normalize_tensor_name("blk.3.attn_kv_a_mqa.weight"),
        "model.layers.3.self_attn.kv_a_proj_with_mqa.weight"
    );
    assert_eq!(
        normalize_tensor_name("blk.7.ssm_in.weight"),
        "model.layers.7.mixer.in_proj.weight"
    );
    assert_eq!(
        normalize_tensor_name("backbone.layers.2.mixer.A_log"),
        "model.layers.2.mixer.A_log"
    );

    // 3. GGUF v3 architecture metadata round-trip for DeepSeek-MLA & Mamba-2.
    let dir = temp_dir("gguf_zoo");
    for (arch, expected) in [
        ("deepseek2", ModelFamily::DeepSeekMla),
        ("gemma3", ModelFamily::Gemma),
        ("mamba2", ModelFamily::Mamba2),
    ] {
        let gguf_path = dir.join(format!("{arch}.gguf"));
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "general.architecture".to_owned(),
            GgufValue::String(arch.to_owned()),
        );
        metadata.insert(format!("{arch}.vocab_size"), GgufValue::U32(64));
        metadata.insert(format!("{arch}.embedding_length"), GgufValue::U32(32));
        metadata.insert(format!("{arch}.block_count"), GgufValue::U32(2));
        metadata.insert(format!("{arch}.attention.head_count"), GgufValue::U32(4));
        metadata.insert(format!("{arch}.attention.head_count_kv"), GgufValue::U32(2));
        if arch == "deepseek2" {
            metadata.insert(format!("{arch}.attention.kv_lora_rank"), GgufValue::U32(16));
        }
        if arch == "mamba2" {
            metadata.insert(format!("{arch}.ssm.state_size"), GgufValue::U32(8));
        }
        let mut tensors = BTreeMap::new();
        let emb_bytes: Vec<u8> = (0..64 * 32)
            .flat_map(|i| (((i % 13) as f32) * 0.01).to_le_bytes())
            .collect();
        tensors.insert(
            "token_embd.weight".to_owned(),
            GgufTensor {
                name: "token_embd.weight".to_owned(),
                shape: vec![64, 32],
                ggml_type: GgufTensorType::F32,
                raw_bytes: emb_bytes,
            },
        );
        GgufFile {
            version: 3,
            alignment: 32,
            metadata,
            tensors,
        }
        .write_to_path(&gguf_path)
        .unwrap();
        let ckpt = LoadedCheckpoint::load(&gguf_path).unwrap();
        assert_eq!(ModelFamily::detect(&ckpt.config), expected);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m56_pack_serve_and_exact_state_rollback_all_five_families() {
    let dir = temp_dir("pack_serve_5fam");
    let specs: &[(&str, &str, ModelFamily)] = &[
        (
            "deepseek_v4",
            r#"{"model_type":"deepseek_v4","vocab_size":64,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":8,"kv_lora_rank":16,"qk_rope_head_dim":4,"qk_nope_head_dim":4,"v_head_dim":8,"moe_intermediate_size":16,"num_experts":4,"num_experts_per_tok":2,"n_shared_experts":1,"rms_norm_eps":1e-6}"#,
            ModelFamily::DeepSeekMla,
        ),
        (
            "llama4",
            r#"{"model_type":"llama4","vocab_size":64,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"moe_intermediate_size":16,"num_experts":4,"num_experts_per_tok":2,"qk_norm":true,"rms_norm_eps":1e-6}"#,
            ModelFamily::Llama,
        ),
        (
            "qwen4_moe",
            r#"{"model_type":"qwen4_moe","vocab_size":64,"hidden_size":32,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"moe_intermediate_size":32,"rms_norm_eps":1e-6}"#,
            ModelFamily::QwenFamily,
        ),
        (
            "gemma3",
            r#"{"model_type":"gemma3","vocab_size":64,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"sliding_window":4,"attn_logit_softcapping":50.0,"final_logit_softcapping":30.0,"rms_norm_add_one":true,"rms_norm_eps":1e-6}"#,
            ModelFamily::Gemma,
        ),
        (
            "mamba2",
            r#"{"model_type":"mamba2","vocab_size":64,"hidden_size":32,"num_hidden_layers":2,"ssm_num_heads":4,"ssm_head_dim":8,"ssm_state_size":8,"ssm_conv_kernel":4,"rms_norm_eps":1e-6}"#,
            ModelFamily::Mamba2,
        ),
    ];

    for &(tag, cfg_json, expected_fam) in specs {
        let model_dir = dir.join(tag);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), cfg_json).unwrap();
        let mut st_tensors = BTreeMap::new();
        let emb: Vec<f32> = (0..64 * 32)
            .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.02)
            .collect();
        st_tensors.insert(
            "model.embed_tokens.weight".to_owned(),
            SafeTensorEntry::from_f32(vec![64, 32], &emb),
        );
        write_safetensors(
            &model_dir.join("model.safetensors"),
            &st_tensors,
            &BTreeMap::new(),
        )
        .unwrap();

        let stpk_path = dir.join(format!("{tag}.stpk"));
        pack_model_to_stpk(&PackOptions {
            model_path: model_dir,
            dflash2_path: None,
            out_path: stpk_path.clone(),
            preset: StpkPackPreset::Lossless,
            enable_zip: false,
            enable_fwht: false,
            enable_basis_moe: false,
            basis_moe_rank: 4,
        })
        .unwrap();

        let stpk = StpkFile::read_from_path(&stpk_path).unwrap();
        let model = LoadedFamilyModel::from_stpk(&stpk).unwrap();
        assert_eq!(model.family(), expected_fam);

        // Verify exact `0.00e0` bitwise state snapshot & speculative rollback on EVERY family!
        let mut st = model.new_state();
        for (pos, &tok) in [1u32, 7, 13, 21].iter().enumerate() {
            model.forward_token(tok, pos, &mut st);
        }
        let snapshot = st.clone();
        // Advance 3 speculative draft tokens, then roll back to snapshot and replay clean token!
        for (k, &draft) in [5u32, 9, 11].iter().enumerate() {
            model.forward_token(draft, 4 + k, &mut st);
        }
        let mut st_rolled = snapshot.clone();
        model.forward_token(42, 4, &mut st_rolled);

        let mut st_clean = model.new_state();
        for (pos, &tok) in [1u32, 7, 13, 21, 42].iter().enumerate() {
            model.forward_token(tok, pos, &mut st_clean);
        }
        for (a, b) in st_rolled.logits.iter().zip(&st_clean.logits) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{tag}: non-zero speculative rollback drift ({a} vs {b})"
            );
        }

        // Verify Gemma final logit soft-capping strictly enforces `|logit| < 30.0`.
        if expected_fam == ModelFamily::Gemma {
            for &z in &st_clean.logits {
                assert!(z.abs() <= 30.0 + 1e-5, "Gemma softcap violated: {z}");
            }
        }

        // Verify StrataServeEngine loads and serves all 5 families cleanly with 0 slot leaks!
        let engine = Arc::new(
            StrataServeEngine::from_stpk_path(&stpk_path, ServeSpecMode::Auto, 8).unwrap(),
        );
        assert_eq!(engine.model_family(), expected_fam);
        let resp = engine
            .generate_stream(
                &GenerateRequest {
                    prompt: "hello strata".to_owned(),
                    max_tokens: 6,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: 56,
                    reasoning_effort: ReasoningEffort::None,
                    tools: Vec::new(),
                },
                |_| {},
            )
            .unwrap();
        assert_eq!(resp.generated_tokens.len(), 6);
        assert_eq!(engine.active_slots(), 0);
    }

    let _ = fs::remove_dir_all(&dir);
}
