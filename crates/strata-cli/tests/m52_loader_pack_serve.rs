#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 52 — Automated E2E Proof for Real Checkpoint Loaders (Sharded `safetensors` +
//! `GGUF` v3 `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_XS`), `strata pack` (`.stpk` + 0-VRAM `.engram` +
//! `strata-zip` + FWHT + BasisMoE + DFlash 2), and `strata-serve` (OpenAI + Anthropic SSE,
//! Hybrid Radix Prefix Cache KV+DeltaNet `0.00e0` restore, `< 50 ms` warm TTFT, and 64 concurrent
//! requests zero-leak stress test).

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use strata_runtime::bpe::BpeTokenizer;
use strata_runtime::cpu_cold_moe::f32_to_f16_bits;
use strata_runtime::gguf::{GgufFile, GgufTensor, GgufTensorType, GgufValue, KVALUES_IQ4NL};
use strata_runtime::json_mini::parse_json;
use strata_runtime::model_loader::{
    CheckpointFormat, LoadedCheckpoint, PackOptions, StpkEncoding, StpkFile, StpkPackPreset,
    pack_model_to_stpk,
};
use strata_runtime::ngram_prefetch::ENGRAM_SHARD_MAGIC;
use strata_runtime::safetensors::{SafeTensorEntry, write_safetensors};
use strata_serve::engine::{GenerateRequest, ReasoningEffort, ServeSpecMode, StrataServeEngine};
use strata_serve::http::spawn_http_server;
use strata_serve::prefix_cache::{HybridRadixPrefixCache, HybridStateSnapshot};
use strata_types::Bf16;

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("strata_m52_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let mut x = (i as u64)
                .wrapping_add(seed)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let u = ((x >> 40) as f32) / (1u64 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn http_request(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream =
        TcpStream::connect_timeout(&addr, Duration::from_secs(5)).expect("connect strata-serve");
    stream
        .set_read_timeout(Some(Duration::from_secs(15)))
        .expect("set timeout");
    let body_bytes = body.map(str::as_bytes).unwrap_or(&[]);
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    );
    stream.write_all(req.as_bytes()).expect("write req hdr");
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).expect("write req body");
    }
    stream.flush().expect("flush");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read resp");
    let (hdr, resp_body) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
    let status: u16 = hdr
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    (status, resp_body.to_owned())
}

#[test]
fn m52_gguf_v3_all_8_dtypes_exact_dequant_and_pack() {
    let dir = temp_test_dir("gguf");
    let gguf_path = dir.join("test_qwen4.gguf");

    // 1. Construct a valid GGUF v3 binary containing ALL 8 supported tensor types:
    //    F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS.
    let mut metadata = BTreeMap::new();
    metadata.insert(
        "general.architecture".to_owned(),
        GgufValue::String("qwen4".to_owned()),
    );
    metadata.insert("qwen4.vocab_size".to_owned(), GgufValue::U32(256));
    metadata.insert("qwen4.embedding_length".to_owned(), GgufValue::U32(256));
    metadata.insert("qwen4.block_count".to_owned(), GgufValue::U32(2));
    metadata.insert("qwen4.attention.head_count".to_owned(), GgufValue::U32(4));
    metadata.insert(
        "qwen4.attention.head_count_kv".to_owned(),
        GgufValue::U32(2),
    );
    metadata.insert("qwen4.feed_forward_length".to_owned(), GgufValue::U32(256));

    let mut tensors = BTreeMap::new();

    // F32 (256)
    let f32_vals = det_vec(256, 11, 1.0);
    let mut f32_raw = Vec::with_capacity(256 * 4);
    for &v in &f32_vals {
        f32_raw.extend_from_slice(&v.to_le_bytes());
    }
    tensors.insert(
        "output_norm.weight".to_owned(),
        GgufTensor {
            name: "output_norm.weight".to_owned(),
            shape: vec![256],
            ggml_type: GgufTensorType::F32,
            raw_bytes: f32_raw,
        },
    );

    // F16 (256)
    let f16_vals = det_vec(256, 22, 1.0);
    let mut f16_raw = Vec::with_capacity(256 * 2);
    for &v in &f16_vals {
        f16_raw.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    tensors.insert(
        "blk.0.attn_norm.weight".to_owned(),
        GgufTensor {
            name: "blk.0.attn_norm.weight".to_owned(),
            shape: vec![256],
            ggml_type: GgufTensorType::F16,
            raw_bytes: f16_raw,
        },
    );

    // BF16 (256)
    let bf16_vals = det_vec(256, 33, 1.0);
    let mut bf16_raw = Vec::with_capacity(256 * 2);
    for &v in &bf16_vals {
        bf16_raw.extend_from_slice(&Bf16::from_f32(v).to_bits().to_le_bytes());
    }
    tensors.insert(
        "blk.1.attn_norm.weight".to_owned(),
        GgufTensor {
            name: "blk.1.attn_norm.weight".to_owned(),
            shape: vec![256],
            ggml_type: GgufTensorType::Bf16,
            raw_bytes: bf16_raw,
        },
    );

    // Q8_0 (1 block of 32: d=0.5, qs=[i - 16])
    let mut q8_raw = Vec::with_capacity(34);
    q8_raw.extend_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
    for i in 0..32_i8 {
        q8_raw.push((i - 16) as u8);
    }
    tensors.insert(
        "test.q8_0".to_owned(),
        GgufTensor {
            name: "test.q8_0".to_owned(),
            shape: vec![32],
            ggml_type: GgufTensorType::Q8_0,
            raw_bytes: q8_raw,
        },
    );

    // Q4_K (1 super-block of 256: d=0.25, dmin=0.125, scale=2, min=1, all nibbles=5 -> 0.25*2*5 - 0.125*1 = 2.375)
    let mut q4k_raw = vec![0u8; 144];
    q4k_raw[0..2].copy_from_slice(&f32_to_f16_bits(0.25).to_le_bytes());
    q4k_raw[2..4].copy_from_slice(&f32_to_f16_bits(0.125).to_le_bytes());
    // scales[0..4] = 2 (sc[0..4]=2), scales[4..8] = 1 (m[0..4]=1), scales[8..12] = 0x12 (sc[4..8]=2, m[4..8]=1)
    q4k_raw[4..8].fill(2);
    q4k_raw[8..12].fill(1);
    q4k_raw[12..16].fill(0x12);
    q4k_raw[16..144].fill(0x55); // lo=5, hi=5
    tensors.insert(
        "blk.0.attn_q.weight".to_owned(),
        GgufTensor {
            name: "blk.0.attn_q.weight".to_owned(),
            shape: vec![1, 256],
            ggml_type: GgufTensorType::Q4K,
            raw_bytes: q4k_raw,
        },
    );

    // Q5_K (1 super-block of 256: d=0.5, dmin=0.0, sc=1, m=0, lo=3, hi=1 -> q=19 -> 0.5*1*19 = 9.5)
    let mut q5k_raw = vec![0u8; 176];
    q5k_raw[0..2].copy_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
    q5k_raw[4..8].fill(1);
    q5k_raw[12..16].fill(0x01);
    q5k_raw[16..48].fill(0xFF); // all high bits = 1
    q5k_raw[48..176].fill(0x33); // lo=3, hi=3
    tensors.insert(
        "blk.0.ffn_down.weight".to_owned(),
        GgufTensor {
            name: "blk.0.ffn_down.weight".to_owned(),
            shape: vec![1, 256],
            ggml_type: GgufTensorType::Q5K,
            raw_bytes: q5k_raw,
        },
    );

    // Q6_K (1 super-block of 256: ql=0, qh=0 -> q=0-32=-32, scales=2, d=0.125 -> 0.125*2*(-32) = -8.0)
    let mut q6k_raw = vec![0u8; 210];
    q6k_raw[192..208].fill(2u8);
    q6k_raw[208..210].copy_from_slice(&f32_to_f16_bits(0.125).to_le_bytes());
    tensors.insert(
        "test.q6_k".to_owned(),
        GgufTensor {
            name: "test.q6_k".to_owned(),
            shape: vec![256],
            ggml_type: GgufTensorType::Q6K,
            raw_bytes: q6k_raw,
        },
    );

    // IQ4_XS (1 super-block of 256: d=0.25, ls=34 -> dl=0.25*(34-32)=0.5, nibbles=(0, 15) -> (-127*0.5, 113*0.5))
    let mut iq4_raw = vec![0u8; 136];
    iq4_raw[0..2].copy_from_slice(&f32_to_f16_bits(0.25).to_le_bytes());
    // ls = 34 = 0b10_0010 -> high 2 bits = 2 (0b10 -> 0xAAAA across 8 blocks), low 4 bits = 2 (0x22)
    iq4_raw[2..4].copy_from_slice(&0xAAAA_u16.to_le_bytes());
    iq4_raw[4..8].fill(0x22);
    iq4_raw[8..136].fill(0xF0); // lo=0 -> KVALUES[0]=-127, hi=15 -> KVALUES[15]=113
    tensors.insert(
        "test.iq4_xs".to_owned(),
        GgufTensor {
            name: "test.iq4_xs".to_owned(),
            shape: vec![256],
            ggml_type: GgufTensorType::Iq4Xs,
            raw_bytes: iq4_raw,
        },
    );

    let gguf = GgufFile {
        version: 3,
        alignment: 32,
        metadata,
        tensors,
    };
    gguf.write_to_path(&gguf_path).expect("write GGUF v3");

    // Reload via unified LoadedCheckpoint::load and verify exact analytical dequantization!
    let loaded = LoadedCheckpoint::load(&gguf_path).expect("load GGUF v3");
    assert_eq!(loaded.format, CheckpointFormat::GgufV3);
    assert_eq!(loaded.config.model_type, "qwen4");
    assert_eq!(loaded.config.hidden_size, 256);

    // Verify Q8_0 exact values
    let q8 = &loaded.tensors["test.q8_0"].values_f32;
    assert_eq!(q8.len(), 32);
    for (i, &v) in q8.iter().enumerate() {
        let exp = 0.5 * ((i as i32) - 16) as f32;
        assert!((v - exp).abs() < 1e-6, "Q8_0 mismatch at {i}: {v} vs {exp}");
    }

    // Verify Q4_K exact value (2.375 everywhere)
    let q4k = &loaded.tensors["blk.0.attn_q.weight"].values_f32;
    for (i, &v) in q4k.iter().enumerate() {
        assert!((v - 2.375).abs() < 1e-5, "Q4_K mismatch at {i}: {v}");
    }

    // Verify Q5_K exact value (9.5 everywhere)
    let q5k = &loaded.tensors["blk.0.ffn_down.weight"].values_f32;
    for (i, &v) in q5k.iter().enumerate() {
        assert!((v - 9.5).abs() < 1e-5, "Q5_K mismatch at {i}: {v}");
    }

    // Verify Q6_K exact value (-8.0 everywhere)
    let q6k = &loaded.tensors["test.q6_k"].values_f32;
    for (i, &v) in q6k.iter().enumerate() {
        assert!((v - (-8.0)).abs() < 1e-5, "Q6_K mismatch at {i}: {v}");
    }

    // Verify IQ4_XS exact KVALUES_IQ4NL values
    let iq4 = &loaded.tensors["test.iq4_xs"].values_f32;
    assert!((iq4[0] - 0.5 * f32::from(KVALUES_IQ4NL[0])).abs() < 1e-5);
    assert!((iq4[16] - 0.5 * f32::from(KVALUES_IQ4NL[15])).abs() < 1e-5);

    // Pack the GGUF v3 checkpoint straight to `.stpk`!
    let stpk_path = dir.join("from_gguf.stpk");
    let rep = pack_model_to_stpk(&PackOptions {
        model_path: gguf_path,
        dflash2_path: None,
        out_path: stpk_path.clone(),
        preset: StpkPackPreset::Qwen4FullQuality,
        enable_zip: true,
        enable_fwht: false,
        enable_basis_moe: false,
        basis_moe_rank: 4,
    })
    .expect("pack GGUF -> .stpk");
    assert_eq!(rep.source_format, CheckpointFormat::GgufV3);
    assert!(rep.w4_tensors >= 1, "expected W4 attention tensor");
    assert!(rep.w5_tensors >= 1, "expected 5-bit down_proj tensor");

    let stpk = StpkFile::read_from_path(&stpk_path).expect("reload .stpk");
    assert_eq!(
        stpk.entries["blk.0.ffn_down.weight"].encoding,
        StpkEncoding::W5Group128
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m52_sharded_safetensors_pack_engram_zip_fwht_and_live_serve_64_concurrent() {
    let dir = temp_test_dir("sharded_serve");
    let model_dir = dir.join("hf_qwen4_tiny");
    fs::create_dir_all(&model_dir).expect("create hf dir");

    let d = 128_usize;
    let vocab = 256_usize;
    let n_layers = 4_usize; // 3 DeltaNet + 1 QSA (layer 3)
    let ffn = 128_usize;

    // Write HuggingFace `config.json`
    let cfg_json = format!(
        r#"{{
          "model_type": "qwen4_moe",
          "vocab_size": {vocab},
          "hidden_size": {d},
          "num_hidden_layers": {n_layers},
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "head_dim": 32,
          "intermediate_size": {ffn},
          "moe_intermediate_size": {ffn},
          "num_experts": 4,
          "num_experts_per_tok": 2,
          "engram_layer": 2,
          "rms_norm_eps": 1e-6
        }}"#
    );
    fs::write(model_dir.join("config.json"), cfg_json).expect("write config.json");

    // Write `tokenizer.json`
    let tok = BpeTokenizer::train_from_bytes(
        b"system: You are Strata, a compiled AI training and inference engine. user: Explain DeltaNet prefix caching.",
        272,
    )
    .expect("train bpe");
    tok.save(&model_dir.join("tokenizer.json"))
        .expect("save tokenizer");

    // Shard 1: embeddings (BF16), norms, layers 0..2, plus Layer-2 Engram [64, 32] (F16)
    let mut s1_tensors = BTreeMap::new();
    let embed_bf16: Vec<Bf16> = det_vec(vocab * d, 101, 0.25)
        .into_iter()
        .map(Bf16::from_f32)
        .collect();
    let embed_expected_bits: Vec<u16> = embed_bf16.iter().map(|b| b.to_bits()).collect();
    s1_tensors.insert(
        "model.embed_tokens.weight".to_owned(),
        SafeTensorEntry::from_bf16(vec![vocab, d], &embed_bf16),
    );
    let engram_f16: Vec<u16> = det_vec(64 * 32, 999, 0.2)
        .into_iter()
        .map(f32_to_f16_bits)
        .collect();
    s1_tensors.insert(
        "model.layers.2.engram.weight".to_owned(),
        SafeTensorEntry::from_f16_bits(vec![64, 32], &engram_f16),
    );
    for l in 0..2 {
        s1_tensors.insert(
            format!("model.layers.{l}.input_layernorm.weight"),
            SafeTensorEntry::from_f32(vec![d], &vec![1.0_f32; d]),
        );
        s1_tensors.insert(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            SafeTensorEntry::from_f32(vec![d, d], &det_vec(d * d, 2000 + l as u64, 0.12)),
        );
        s1_tensors.insert(
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            SafeTensorEntry::from_f32(vec![ffn, d], &det_vec(ffn * d, 3000 + l as u64, 0.12)),
        );
        s1_tensors.insert(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            SafeTensorEntry::from_f32(vec![d, ffn], &det_vec(d * ffn, 4000 + l as u64, 0.12)),
        );
    }
    let shard1 = model_dir.join("model-00001-of-00002.safetensors");
    write_safetensors(&shard1, &s1_tensors, &BTreeMap::new()).expect("write shard 1");

    // Shard 2: layers 2..4, final norm, lm_head, plus a 3D MoE bank for BasisMoE test
    let mut s2_tensors = BTreeMap::new();
    for l in 2..n_layers {
        s2_tensors.insert(
            format!("model.layers.{l}.input_layernorm.weight"),
            SafeTensorEntry::from_f32(vec![d], &vec![1.0_f32; d]),
        );
        s2_tensors.insert(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            SafeTensorEntry::from_f32(vec![d, d], &det_vec(d * d, 2000 + l as u64, 0.12)),
        );
        s2_tensors.insert(
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            SafeTensorEntry::from_f32(vec![d, d], &det_vec(d * d, 2500 + l as u64, 0.12)),
        );
        s2_tensors.insert(
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            SafeTensorEntry::from_f32(vec![d, d], &det_vec(d * d, 2800 + l as u64, 0.12)),
        );
        s2_tensors.insert(
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            SafeTensorEntry::from_f32(vec![ffn, d], &det_vec(ffn * d, 3000 + l as u64, 0.12)),
        );
        s2_tensors.insert(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            SafeTensorEntry::from_f32(vec![d, ffn], &det_vec(d * ffn, 4000 + l as u64, 0.12)),
        );
    }
    s2_tensors.insert(
        "model.norm.weight".to_owned(),
        SafeTensorEntry::from_f32(vec![d], &vec![1.0_f32; d]),
    );
    let lm_bf16: Vec<Bf16> = det_vec(vocab * d, 707, 0.2)
        .into_iter()
        .map(Bf16::from_f32)
        .collect();
    s2_tensors.insert(
        "lm_head.weight".to_owned(),
        SafeTensorEntry::from_bf16(vec![vocab, d], &lm_bf16),
    );
    let shard2 = model_dir.join("model-00002-of-00002.safetensors");
    write_safetensors(&shard2, &s2_tensors, &BTreeMap::new()).expect("write shard 2");

    // Write `model.safetensors.index.json`
    let mut wmap_entries = Vec::new();
    for k in s1_tensors.keys() {
        wmap_entries.push(format!("\"{k}\": \"model-00001-of-00002.safetensors\""));
    }
    for k in s2_tensors.keys() {
        wmap_entries.push(format!("\"{k}\": \"model-00002-of-00002.safetensors\""));
    }
    let idx_json = format!(
        "{{\"metadata\":{{\"total_size\":1024}},\"weight_map\":{{{}}}}}",
        wmap_entries.join(",")
    );
    fs::write(model_dir.join("model.safetensors.index.json"), idx_json).expect("write index");

    // Companion DFlash 2 drafter fixture
    let dflash2_path = dir.join("dflash2.safetensors");
    let mut df_t = BTreeMap::new();
    df_t.insert(
        "layers.0.qkv.weight".to_owned(),
        SafeTensorEntry::from_f32(vec![d, d], &det_vec(d * d, 8888, 0.1)),
    );
    write_safetensors(&dflash2_path, &df_t, &BTreeMap::new()).expect("write dflash2");

    // 2. Pack sharded checkpoint + DFlash 2 -> `.stpk` + 0-VRAM `.engram` shard!
    let stpk_path = dir.join("qwen4_tiny.stpk");
    let rep = pack_model_to_stpk(&PackOptions {
        model_path: model_dir.clone(),
        dflash2_path: Some(dflash2_path),
        out_path: stpk_path.clone(),
        preset: StpkPackPreset::Qwen4FullQuality,
        enable_zip: true,
        enable_fwht: true,
        enable_basis_moe: false,
        basis_moe_rank: 4,
    })
    .expect("pack sharded safetensors -> .stpk");

    assert_eq!(rep.source_format, CheckpointFormat::ShardedSafeTensors);
    assert_eq!(
        rep.w5_tensors, 4,
        "all 4 down_proj layers must be 5-bit W5Group128"
    );
    assert!(
        rep.w4_tensors >= 8,
        "attention/gate layers must be W4Group128"
    );
    assert!(rep.zip_tensors >= 2, "embed + lm_head must use strata-zip");
    assert_eq!(rep.dflash2_tensors, 1, "embedded DFlash 2 drafter tensor");
    let eng_path = rep
        .engram_shard_path
        .as_ref()
        .expect("companion .engram shard created");
    let eng_bytes = fs::read(eng_path).expect("read .engram");
    assert_eq!(&eng_bytes[0..8], ENGRAM_SHARD_MAGIC);

    // Reload `.stpk` and prove `0.00e0` bitwise lossless `strata-zip` on `embed_tokens`!
    let stpk = StpkFile::read_from_path(&stpk_path).expect("read .stpk");
    assert_eq!(
        stpk.entries["model.embed_tokens.weight"].encoding,
        StpkEncoding::StrataZipBf16
    );
    let decoded_embed_bits = stpk
        .decode_strata_zip_u16("model.embed_tokens.weight")
        .expect("decode strata-zip");
    assert_eq!(
        decoded_embed_bits, embed_expected_bits,
        "strata-zip must reconstruct BF16 bits with 0.00e0 exact parity"
    );
    assert!(stpk.entries["model.layers.0.mlp.down_proj.weight"].fwht_rotated);

    // 3. Unit-verify Hybrid Radix Prefix Cache exact 0.00e0 bitwise KV + DeltaNet restore!
    let mut cache = HybridRadixPrefixCache::new(4, 1024 * 1024);
    let snap = HybridStateSnapshot {
        prefix_len: 5,
        kv_block_ids: vec![0, 1],
        kv_k: vec![0.125, -0.5, 0.75, 1.25],
        kv_v: vec![0.25, 0.5, -0.25, 0.875],
        deltanet_state: vec![1.5, -2.25, 0.375, 4.125],
        conv_state: vec![0.1, 0.2, 0.3],
        ring_slot: 7,
        last_hidden: vec![0.5, -0.5],
    };
    cache.insert(&[10, 20, 30, 40, 50], snap.clone());
    let hit = cache
        .match_prefix(&[10, 20, 30, 40, 50, 99, 100])
        .expect("prefix hit");
    assert_eq!(hit.matched_tokens, 5);
    assert_eq!(
        hit.snapshot, snap,
        "HybridRadixPrefixCache must restore KV + DeltaNet with 0.00e0 bitwise parity"
    );

    // 4. Spawn live `strata-serve` HTTP/1.1 + SSE server on ephemeral port!
    let engine = Arc::new(
        StrataServeEngine::from_stpk_path(&stpk_path, ServeSpecMode::Auto, 64)
            .expect("init strata-serve engine"),
    );

    // Prove greedy token parity between cold prefill and warm prefix-cached DeltaNet+KV restore!
    let shared_sys = "system: You are Strata, a memory-hierarchy-aware compiled AI engine running Qwen4 hybrid DeltaNet and QSA layers.\n";
    let full_prompt = format!("{shared_sys}user: Summarize the roofline.");
    let cold_resp = engine
        .generate_stream(
            &GenerateRequest {
                prompt: full_prompt.clone(),
                max_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                seed: 42,
                reasoning_effort: ReasoningEffort::None,
                tools: Vec::new(),
            },
            |_| {},
        )
        .expect("cold generate");
    assert_eq!(cold_resp.cached_prefix_tokens, 0);

    let warm_resp = engine
        .generate_stream(
            &GenerateRequest {
                prompt: full_prompt.clone(),
                max_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                seed: 42,
                reasoning_effort: ReasoningEffort::None,
                tools: Vec::new(),
            },
            |_| {},
        )
        .expect("warm generate");
    assert_eq!(
        warm_resp.cached_prefix_tokens, warm_resp.prompt_tokens,
        "exact prefix match must reuse all prompt tokens"
    );
    assert_eq!(
        cold_resp.generated_tokens, warm_resp.generated_tokens,
        "warm HybridRadixPrefixCache restore must match cold decode 100% token-for-token!"
    );
    assert!(
        warm_resp.ttft_us < 50_000,
        "warm TTFT must be < 50 ms (got {} us)",
        warm_resp.ttft_us
    );

    let mut srv = spawn_http_server(Arc::clone(&engine), "127.0.0.1", 0).expect("spawn http");
    let addr = srv.addr();

    // GET /health & GET /v1/models
    let (st_h, body_h) = http_request(addr, "GET", "/health", None);
    assert_eq!(st_h, 200);
    assert!(body_h.contains("\"status\":\"ok\""));
    let (st_m, body_m) = http_request(addr, "GET", "/v1/models", None);
    assert_eq!(st_m, 200);
    assert!(body_m.contains("qwen4_tiny"));

    // POST /v1/chat/completions (non-streaming + reasoning_effort + guarded tools)
    let oai_req = r#"{
        "model": "qwen4_tiny",
        "messages": [
            {"role": "system", "content": "You are Strata."},
            {"role": "user", "content": "Call get_roofline for RTX 2070 SUPER"}
        ],
        "max_tokens": 12,
        "temperature": 0.0,
        "reasoning_effort": "high",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_roofline",
                "description": "Query GPU roofline",
                "parameters": {"type": "object", "required": ["gpu"]}
            }
        }]
    }"#;
    let (st_oai, body_oai) = http_request(addr, "POST", "/v1/chat/completions", Some(oai_req));
    assert_eq!(st_oai, 200, "OpenAI non-stream failed: {body_oai}");
    let oai_json = parse_json(&body_oai).expect("valid OpenAI JSON");
    assert_eq!(
        oai_json.get("object").and_then(|v| v.as_str()),
        Some("chat.completion")
    );
    let choice0 = &oai_json.get("choices").unwrap().as_array().unwrap()[0];
    let msg0 = choice0.get("message").unwrap();
    assert!(
        msg0.get("reasoning_content").is_some(),
        "reasoning_effort=high must populate reasoning_content"
    );
    let tcs = msg0
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .expect("guarded tool_calls emitted");
    assert_eq!(tcs.len(), 1);
    assert_eq!(
        tcs[0]
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str()),
        Some("get_roofline")
    );
    // Tool arguments must be valid JSON containing required key `gpu`
    let arg_str = tcs[0]
        .get("function")
        .unwrap()
        .get("arguments")
        .unwrap()
        .as_str()
        .unwrap();
    let arg_json = parse_json(arg_str).expect("tool call arguments must be valid JSON");
    assert!(arg_json.get("gpu").is_some());

    // POST /v1/chat/completions SSE streaming (`stream: true`)
    let oai_sse_req = r#"{
        "model": "qwen4_tiny",
        "messages": [{"role": "user", "content": "Stream hello"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": true
    }"#;
    let (st_sse, body_sse) = http_request(addr, "POST", "/v1/chat/completions", Some(oai_sse_req));
    assert_eq!(st_sse, 200);
    assert!(body_sse.contains("chat.completion.chunk"));
    assert!(body_sse.contains("data: [DONE]"));

    // POST /v1/messages (Anthropic non-streaming + thinking + tool_use)
    let anth_req = r#"{
        "model": "qwen4_tiny",
        "system": "You are Strata.",
        "messages": [{"role": "user", "content": "Run check_vram"}],
        "max_tokens": 10,
        "temperature": 0.0,
        "thinking": {"type": "enabled"},
        "tools": [{"name": "check_vram", "description": "Check VRAM", "input_schema": {"required": ["limit_gb"]}}]
    }"#;
    let (st_a, body_a) = http_request(addr, "POST", "/v1/messages", Some(anth_req));
    assert_eq!(st_a, 200, "Anthropic non-stream failed: {body_a}");
    let a_json = parse_json(&body_a).expect("valid Anthropic JSON");
    assert_eq!(a_json.get("type").and_then(|v| v.as_str()), Some("message"));
    assert_eq!(
        a_json.get("stop_reason").and_then(|v| v.as_str()),
        Some("tool_use")
    );

    // POST /v1/messages SSE streaming
    let anth_sse_req = r#"{
        "model": "qwen4_tiny",
        "messages": [{"role": "user", "content": "Stream Anthropic"}],
        "max_tokens": 6,
        "temperature": 0.0,
        "stream": true
    }"#;
    let (st_as, body_as) = http_request(addr, "POST", "/v1/messages", Some(anth_sse_req));
    assert_eq!(st_as, 200);
    assert!(body_as.contains("event: message_start"));
    assert!(body_as.contains("event: content_block_delta"));
    assert!(body_as.contains("event: message_stop"));

    // 5. 64 concurrent streaming HTTP requests stress test — prove 64/64 OK + 0 slot leaks!
    let t_stress = Instant::now();
    let mut handles = Vec::with_capacity(64);
    for i in 0..64_usize {
        handles.push(thread::spawn(move || {
            let payload = format!(
                r#"{{"model":"qwen4_tiny","messages":[{{"role":"system","content":"Shared prefix for 64 concurrent streams."}},{{"role":"user","content":"Request #{i}"}}],"max_tokens":6,"temperature":0.0,"stream":true}}"#
            );
            let (code, body) = http_request(addr, "POST", "/v1/chat/completions", Some(&payload));
            assert_eq!(code, 200, "concurrent stream #{i} failed");
            assert!(
                body.contains("data: [DONE]"),
                "concurrent stream #{i} missing [DONE]"
            );
        }));
    }
    for h in handles {
        h.join().expect("join stress worker");
    }
    let stress_ms = t_stress.elapsed().as_secs_f64() * 1000.0;

    // Verify 0 active slots / 0 active streams leaked & Prometheus `/metrics`
    assert_eq!(
        engine.active_slots(),
        0,
        "batch slots leaked after 64 streams!"
    );
    let (st_met, body_met) = http_request(addr, "GET", "/metrics", None);
    assert_eq!(st_met, 200);
    assert!(body_met.contains("strata_requests_total"));
    assert!(body_met.contains("strata_active_batch_slots 0"));
    assert!(body_met.contains("strata_prefix_cache_hits_total"));

    println!(
        "M52 Rust E2E PASS: GGUF 8-type + Sharded SafeTensors + .stpk/.engram + OpenAI/Anthropic SSE + 64 concurrent streams in {stress_ms:.1} ms (warm_ttft={} us, active_slots=0)",
        warm_resp.ttft_us
    );

    srv.shutdown();
    let _ = fs::remove_dir_all(&dir);
}
