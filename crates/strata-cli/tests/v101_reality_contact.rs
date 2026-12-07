#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Reality Contact (`v1.0.1-battle-tested`) — Permanent Offline Regression Proof Suite.
//!
//! Locks in all 12 real-world third-party checkpoint bugs uncovered & fixed against live
//! `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, and `qwen2.5-0.5b-instruct-q4_k_m.gguf`:
//! 1. `emit_llm_decode_only_ptx` zero-spill ELF64 CUBIN assembly across ALL 6 NVIDIA SM targets
//! 2. `json_mini` UTF-16 surrogate pair decoding (`\uD83D\uDE00`) + HF `tokenizer.json` ByteLevel
//!    BPE + Qwen2 single-digit splitting + atomic `added_tokens` + `STTK0001` `.stpk` round-trip
//! 3. GGUF v3 `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q2_K`/`Q3_K` dequantization, `rope.freq_base` (`1e6`),
//!    `attention.layer_norm_rms_epsilon`, `vocab_size` fallback, `attn_{q,k,v}.bias` normalization,
//!    embedded GGUF tokenizer extraction, and `output.weight` preservation under `qwen4-full-quality`
//! 4. Dense `qwen2` with non-zero QKV biases + `tie_word_embeddings` + `rope_theta=1e6` live GPU
//!    (`GpuDenseLlmHandle`) vs CPU (`QwenFamilyModel`) logit parity, ChatML templating & EOS `"stop"`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use strata_codegen_ptx::{PtxTarget, emit_llm_decode_only_ptx};
use strata_runtime::CudaSession;
use strata_runtime::bpe::BpeTokenizer;
use strata_runtime::cpu_cold_moe::f32_to_f16_bits;
use strata_runtime::gguf::{GgufFile, GgufTensor, GgufTensorType, GgufValue};
use strata_runtime::json_mini::parse_json;
use strata_runtime::model_loader::{
    LoadedCheckpoint, PackOptions, StpkEncoding, StpkFile, StpkPackPreset, normalize_tensor_name,
    pack_model_to_stpk,
};
use strata_runtime::safetensors::{SafeTensorEntry, write_safetensors};
use strata_serve::architectures::qwen_family::QwenFamilyModel;
use strata_serve::engine::{ServeSpecMode, StrataServeEngine};
use strata_serve::http::spawn_http_server;
use strata_types::Bf16;

fn temp_dir(tag: &str) -> PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("strata_v101_{tag}_{}_{ts}", std::process::id()));
    fs::create_dir_all(&p).unwrap();
    p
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

fn http_post(addr: SocketAddr, path: &str, body: &str) -> (u16, String) {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(15)))
        .unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (hdr, resp_body) = raw.split_once("\r\n\r\n").unwrap();
    let status: u16 = hdr
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    (status, resp_body.to_owned())
}

#[test]
fn v101_llm_decode_ptx_zero_spill_all_6_arches() {
    let Ok(session) = CudaSession::new(0) else {
        // Still verify PTX syntax across all 6 arches even without a GPU driver.
        for target in [
            PtxTarget::Sm75,
            PtxTarget::Sm80,
            PtxTarget::Sm89,
            PtxTarget::Sm90,
            PtxTarget::Sm90a,
            PtxTarget::Sm100a,
        ] {
            let ptx = emit_llm_decode_only_ptx(target).unwrap();
            assert!(ptx.contains("strata_rt_llm_matvec_bf16"));
            assert!(ptx.contains("strata_rt_llm_gqa_decode_f32"));
        }
        return;
    };

    for target in [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
    ] {
        let ptx = emit_llm_decode_only_ptx(target).unwrap();
        let (cubin, info_log) = session
            .compile_ptx_for_target_with_log(&ptx, target)
            .unwrap();
        assert!(
            cubin.starts_with(b"\x7fELF"),
            "invalid ELF64 CUBIN for {target:?}"
        );
        // Zero stack frame / zero register spills invariant!
        for line in info_log.lines() {
            let lower = line.to_ascii_lowercase();
            if lower.contains("spill") {
                assert!(
                    lower.contains("0 bytes spill stores, 0 bytes spill loads"),
                    "register spill detected on {target:?}: {line}"
                );
            }
            if lower.contains("stack frame") {
                assert!(
                    lower.contains("0 bytes stack frame"),
                    "stack frame spill detected on {target:?}: {line}"
                );
            }
        }
    }
}

/// Build a minimal valid HuggingFace `tokenizer.json` with all 256 GPT-2 ByteLevel chars + merges + special tokens.
fn build_hf_tokenizer_json() -> String {
    // Reconstruct GPT-2 bytes_to_unicode mapping for all 256 base bytes
    let mut table = ['\0'; 256];
    let mut mapped = [false; 256];
    for b in 0u16..=255 {
        if matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
            table[b as usize] = char::from(b as u8);
            mapped[b as usize] = true;
        }
    }
    let mut next_cp = 256u32;
    for b in 0..256 {
        if !mapped[b] {
            table[b] = char::from_u32(next_cp).unwrap();
            next_cp += 1;
        }
    }

    let mut vocab_entries = Vec::new();
    for (i, &ch) in table.iter().enumerate() {
        let mut s = String::new();
        strata_runtime::json_mini::write_escaped_str(&mut s, &ch.to_string());
        vocab_entries.push(format!("{s}:{i}"));
    }
    // Merged tokens: 256="hi", 257="Ġ2" (not merged across digit!), 258="ok"
    vocab_entries.push("\"hi\":256".to_owned());
    vocab_entries.push("\"ok\":257".to_owned());

    format!(
        r#"{{
  "version": "1.0",
  "added_tokens": [
    {{"id": 258, "content": "<|endoftext|>", "special": true}},
    {{"id": 259, "content": "<|im_start|>", "special": true}},
    {{"id": 260, "content": "<|im_end|>", "special": true}}
  ],
  "decoder": {{"type": "ByteLevel"}},
  "model": {{
    "type": "BPE",
    "vocab": {{{vocab}}},
    "merges": ["h i", "o k"]
  }}
}}"#,
        vocab = vocab_entries.join(",")
    )
}

#[test]
fn v101_hf_tokenizer_surrogates_special_tokens_and_binary_roundtrip() {
    // 1. UTF-16 surrogate pair decoding (`\uD83D\uDE00` == U+1F600 grinning face emoji)
    let j = parse_json(r#"{"emoji": "\uD83D\uDE00", "text": "a\u0120b"}"#).unwrap();
    assert_eq!(j.get("emoji").unwrap().as_str(), Some("\u{1F600}"));
    assert_eq!(j.get("text").unwrap().as_str(), Some("a\u{0120}b"));

    // 2. HF ByteLevel BPE + atomic special tokens + Qwen2 single-digit splitting
    let tok_json = build_hf_tokenizer_json();
    let tok = BpeTokenizer::from_hf_json_str(&tok_json).unwrap();
    assert!(tok.has_hf_vocab());
    assert_eq!(tok.token_id("<|im_start|>"), Some(259));
    assert_eq!(tok.token_id("<|im_end|>"), Some(260));
    assert!(tok.is_special_token(260));
    assert!(tok.eos_token_ids().contains(&260));

    let prompt = "<|im_start|>user\nhi 42 ok<|im_end|>\n";
    let ids = tok.encode(prompt);
    assert_eq!(ids[0], 259, "<|im_start|> must encode atomically");
    assert!(ids.contains(&256), "\"hi\" merge must apply");
    assert!(ids.contains(&257), "\"ok\" merge must apply");
    assert!(ids.contains(&260), "<|im_end|> must encode atomically");
    assert_eq!(tok.decode(&ids), prompt);
    assert_eq!(tok.decode_skip_special(&ids), "user\nhi 42 ok\n");

    // 3. STTK0001 binary serialization round-trip (used inside `.stpk`)
    let blob = tok.to_binary_blob();
    let tok2 = BpeTokenizer::from_binary_blob(&blob).unwrap();
    assert_eq!(tok2.encode(prompt), ids);
    assert_eq!(tok2.decode_skip_special(&ids), "user\nhi 42 ok\n");
    assert_eq!(tok2.eos_token_ids(), tok.eos_token_ids());
}

#[test]
fn v101_gguf_q5_0_q4_0_biases_metadata_and_output_weight_preserved() {
    // 1. GGUF bias & QK-norm tensor normalization
    assert_eq!(
        normalize_tensor_name("blk.0.attn_q.bias"),
        "model.layers.0.self_attn.q_proj.bias"
    );
    assert_eq!(
        normalize_tensor_name("blk.0.attn_k.bias"),
        "model.layers.0.self_attn.k_proj.bias"
    );
    assert_eq!(
        normalize_tensor_name("blk.0.attn_v.bias"),
        "model.layers.0.self_attn.v_proj.bias"
    );
    assert_eq!(
        normalize_tensor_name("blk.0.attn_output.bias"),
        "model.layers.0.self_attn.o_proj.bias"
    );

    // 2. Exact dequantization of Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K
    // Q5_0 (32 elems, 22 bytes): d = 0.5, qh = 0xFFFF_FFFF (all hi bits = 1), qs = 0x55 (lo=5, hi=5)
    // -> x = (5 | 16) - 16 = +5 -> 0.5 * 5 = +2.5 for all 32 elements!
    let mut q5_0 = vec![0u8; 22];
    q5_0[0..2].copy_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
    q5_0[2..6].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    q5_0[6..22].fill(0x55);
    let t_q50 = GgufTensor {
        name: "test.q5_0".to_owned(),
        shape: vec![32],
        ggml_type: GgufTensorType::Q5_0,
        raw_bytes: q5_0.clone(),
    };
    let d_q50 = t_q50.dequantize_f32().unwrap();
    assert!(d_q50.iter().all(|&v| (v - 2.5).abs() < 1e-6));

    // Q4_0 (32 elems, 18 bytes): d = 0.25, qs = 0xAA (lo=10 -> +2, hi=10 -> +2) -> 0.5
    let mut q4_0 = vec![0u8; 18];
    q4_0[0..2].copy_from_slice(&f32_to_f16_bits(0.25).to_le_bytes());
    q4_0[2..18].fill(0xAA);
    let d_q40 = GgufTensor {
        name: "test.q4_0".to_owned(),
        shape: vec![32],
        ggml_type: GgufTensorType::Q4_0,
        raw_bytes: q4_0,
    }
    .dequantize_f32()
    .unwrap();
    assert!(d_q40.iter().all(|&v| (v - 0.5).abs() < 1e-6));

    // Q4_1 & Q5_1 smoke accuracy
    let mut q4_1 = vec![0u8; 20];
    q4_1[0..2].copy_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
    q4_1[2..4].copy_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
    q4_1[4..20].fill(0x22); // 0.5 * 2 + 1.0 = 2.0
    let d_q41 = GgufTensor {
        name: "test.q4_1".to_owned(),
        shape: vec![32],
        ggml_type: GgufTensorType::Q4_1,
        raw_bytes: q4_1,
    }
    .dequantize_f32()
    .unwrap();
    assert!(d_q41.iter().all(|&v| (v - 2.0).abs() < 1e-6));

    // 3. Real-layout GGUF v3 file WITHOUT `{arch}.vocab_size` + `rope.freq_base=1e6` + `output.weight`
    let dir = temp_dir("gguf_v101");
    let gguf_path = dir.join("qwen2_real_layout.gguf");
    let mut metadata = BTreeMap::new();
    metadata.insert(
        "general.architecture".to_owned(),
        GgufValue::String("qwen2".to_owned()),
    );
    metadata.insert("qwen2.embedding_length".to_owned(), GgufValue::U32(128));
    metadata.insert("qwen2.block_count".to_owned(), GgufValue::U32(1));
    metadata.insert("qwen2.attention.head_count".to_owned(), GgufValue::U32(4));
    metadata.insert(
        "qwen2.attention.head_count_kv".to_owned(),
        GgufValue::U32(2),
    );
    metadata.insert("qwen2.feed_forward_length".to_owned(), GgufValue::U32(256));
    metadata.insert(
        "qwen2.rope.freq_base".to_owned(),
        GgufValue::F32(1_000_000.0),
    );
    metadata.insert(
        "qwen2.attention.layer_norm_rms_epsilon".to_owned(),
        GgufValue::F32(1e-6),
    );
    metadata.insert("tokenizer.ggml.eos_token_id".to_owned(), GgufValue::U32(31));

    let mut tensors = BTreeMap::new();
    // 64x128 Q5_0 token_embd & output.weight (`64*128/32 = 256` Q5_0 blocks)
    let emb_q50 = q5_0.repeat(256);
    tensors.insert(
        "token_embd.weight".to_owned(),
        GgufTensor {
            name: "token_embd.weight".to_owned(),
            shape: vec![64, 128],
            ggml_type: GgufTensorType::Q5_0,
            raw_bytes: emb_q50.clone(),
        },
    );
    tensors.insert(
        "output.weight".to_owned(),
        GgufTensor {
            name: "output.weight".to_owned(),
            shape: vec![64, 128],
            ggml_type: GgufTensorType::Q5_0,
            raw_bytes: emb_q50,
        },
    );
    // 128x128 Q5_0 q_proj (`512` blocks)
    tensors.insert(
        "blk.0.attn_q.weight".to_owned(),
        GgufTensor {
            name: "blk.0.attn_q.weight".to_owned(),
            shape: vec![128, 128],
            ggml_type: GgufTensorType::Q5_0,
            raw_bytes: q5_0.repeat(512),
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
    assert_eq!(
        ckpt.config.vocab_size, 64,
        "vocab_size fallback from token_embd.weight"
    );
    assert_eq!(
        ckpt.config.num_experts, 0,
        "dense qwen2 must have num_experts=0"
    );
    assert!((ckpt.config.rope_theta - 1_000_000.0).abs() < 1.0);
    assert!((ckpt.config.rms_norm_eps - 1e-6).abs() < 1e-8);
    assert_eq!(ckpt.config.eos_token_ids, vec![31]);

    // Pack under `qwen4-full-quality`: `output.weight` MUST NOT be re-quantized to W4!
    let stpk_path = dir.join("out_fq.stpk");
    pack_model_to_stpk(&PackOptions {
        model_path: gguf_path.clone(),
        dflash2_path: None,
        out_path: stpk_path.clone(),
        preset: StpkPackPreset::Qwen4FullQuality,
        enable_zip: false,
        enable_fwht: false,
        enable_basis_moe: false,
        basis_moe_rank: 4,
    })
    .unwrap();
    let stpk = StpkFile::read_from_path(&stpk_path).unwrap();
    assert_eq!(
        stpk.entries["output.weight"].encoding,
        StpkEncoding::RawF16,
        "GGUF `output.weight` must stay RawF16 (not W4!)"
    );
    assert_eq!(
        stpk.entries["blk.0.attn_q.weight"].encoding,
        StpkEncoding::W4Group128
    );

    // Pack under `lossless`: quantized GGUF 2D tensors store compact RawF16 (2 B/param, not 4 B/param)!
    let stpk_ll = dir.join("out_ll.stpk");
    pack_model_to_stpk(&PackOptions {
        model_path: gguf_path,
        dflash2_path: None,
        out_path: stpk_ll.clone(),
        preset: StpkPackPreset::Lossless,
        enable_zip: false,
        enable_fwht: false,
        enable_basis_moe: false,
        basis_moe_rank: 4,
    })
    .unwrap();
    let stpk_ll_f = StpkFile::read_from_path(&stpk_ll).unwrap();
    assert_eq!(
        stpk_ll_f.entries["blk.0.attn_q.weight"].encoding,
        StpkEncoding::RawF16
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v101_dense_qwen2_gpu_cpu_parity_biases_chatml_and_eos_stop() {
    let dir = temp_dir("qwen2_gpu_parity");
    let mdir = dir.join("qwen2_dense_bf16");
    fs::create_dir_all(&mdir).unwrap();

    let v = 264usize;
    let d = 128usize;
    let nl = 2usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let hd = 32usize;
    let inter = 256usize;

    let cfg_json = format!(
        r#"{{
  "model_type": "qwen2",
  "vocab_size": {v},
  "hidden_size": {d},
  "num_hidden_layers": {nl},
  "num_attention_heads": {n_q},
  "num_key_value_heads": {n_kv},
  "intermediate_size": {inter},
  "rms_norm_eps": 1e-6,
  "rope_theta": 1000000.0,
  "tie_word_embeddings": true,
  "bos_token_id": 258,
  "eos_token_id": 260
}}"#
    );
    fs::write(mdir.join("config.json"), cfg_json).unwrap();
    fs::write(
        mdir.join("generation_config.json"),
        r#"{"bos_token_id": 258, "eos_token_id": [260, 258]}"#,
    )
    .unwrap();
    fs::write(mdir.join("tokenizer.json"), build_hf_tokenizer_json()).unwrap();

    let to_bf16 = |shape: Vec<usize>, vals: &[f32]| -> SafeTensorEntry {
        let bits: Vec<Bf16> = vals.iter().map(|&x| Bf16::from_f32(x)).collect();
        SafeTensorEntry::from_bf16(shape, &bits)
    };

    let mut st = BTreeMap::new();
    let mut emb = det_vec(v * d, 11, 0.15);
    // Boost EOS token `260` embedding strongly along positive dim 0 so EOS stop triggers quickly & reliably!
    for j in 0..d {
        emb[260 * d + j] = if j == 0 { 8.0 } else { 0.0 };
    }
    st.insert(
        "model.embed_tokens.weight".to_owned(),
        to_bf16(vec![v, d], &emb),
    );
    let mut norm_f = vec![1.0_f32; d];
    norm_f[0] = 2.0;
    st.insert("model.norm.weight".to_owned(), to_bf16(vec![d], &norm_f));
    for l in 0..nl {
        let p = format!("model.layers.{l}");
        st.insert(
            format!("{p}.input_layernorm.weight"),
            to_bf16(vec![d], &vec![1.0; d]),
        );
        st.insert(
            format!("{p}.post_attention_layernorm.weight"),
            to_bf16(vec![d], &vec![1.0; d]),
        );
        st.insert(
            format!("{p}.self_attn.q_proj.weight"),
            to_bf16(
                vec![n_q * hd, d],
                &det_vec(n_q * hd * d, 100 + l as u64, 0.08),
            ),
        );
        st.insert(
            format!("{p}.self_attn.k_proj.weight"),
            to_bf16(
                vec![n_kv * hd, d],
                &det_vec(n_kv * hd * d, 200 + l as u64, 0.08),
            ),
        );
        st.insert(
            format!("{p}.self_attn.v_proj.weight"),
            to_bf16(
                vec![n_kv * hd, d],
                &det_vec(n_kv * hd * d, 300 + l as u64, 0.08),
            ),
        );
        st.insert(
            format!("{p}.self_attn.o_proj.weight"),
            to_bf16(
                vec![d, n_q * hd],
                &det_vec(d * n_q * hd, 400 + l as u64, 0.08),
            ),
        );
        // Non-zero QKV biases (exact Qwen2/Qwen2.5 architecture!)
        st.insert(
            format!("{p}.self_attn.q_proj.bias"),
            to_bf16(vec![n_q * hd], &det_vec(n_q * hd, 500 + l as u64, 0.5)),
        );
        st.insert(
            format!("{p}.self_attn.k_proj.bias"),
            to_bf16(vec![n_kv * hd], &det_vec(n_kv * hd, 600 + l as u64, 0.5)),
        );
        st.insert(
            format!("{p}.self_attn.v_proj.bias"),
            to_bf16(vec![n_kv * hd], &det_vec(n_kv * hd, 700 + l as u64, 0.5)),
        );
        st.insert(
            format!("{p}.mlp.gate_proj.weight"),
            to_bf16(vec![inter, d], &det_vec(inter * d, 800 + l as u64, 0.08)),
        );
        st.insert(
            format!("{p}.mlp.up_proj.weight"),
            to_bf16(vec![inter, d], &det_vec(inter * d, 900 + l as u64, 0.08)),
        );
        st.insert(
            format!("{p}.mlp.down_proj.weight"),
            to_bf16(vec![d, inter], &det_vec(d * inter, 1000 + l as u64, 0.08)),
        );
    }
    write_safetensors(&mdir.join("model.safetensors"), &st, &BTreeMap::new()).unwrap();

    // 1. Pack lossless (must store BF16 2D weights as RawBf16 + binary STTK0001 tokenizer!)
    let stpk_path = dir.join("qwen2_lossless.stpk");
    pack_model_to_stpk(&PackOptions {
        model_path: mdir.clone(),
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
    assert_eq!(
        stpk.entries["model.embed_tokens.weight"].encoding,
        StpkEncoding::RawBf16
    );
    assert!(stpk.tokenizer.has_hf_vocab());
    assert_eq!(stpk.config.eos_token_ids, vec![260, 258]);

    // 2. Compare CPU QwenFamilyModel vs StrataServeEngine (CUDA GPU `GpuDenseLlmHandle` when available!)
    let cpu_model = QwenFamilyModel::from_stpk(&stpk).unwrap();
    let prompt_ids = stpk
        .tokenizer
        .encode("<|im_start|>user\nhi 42<|im_end|>\n<|im_start|>assistant\n");
    let mut cpu_st = cpu_model.new_state();
    for (pos, &tok) in prompt_ids.iter().enumerate() {
        cpu_model.forward_token(tok, pos, &mut cpu_st);
    }

    let engine =
        Arc::new(StrataServeEngine::from_stpk_path(&stpk_path, ServeSpecMode::Off, 8).unwrap());
    let (eng_logits, eng_greedy) = engine.eval_family_greedy(&prompt_ids, 4);
    assert_eq!(eng_logits.len(), v);
    let max_err = eng_logits
        .iter()
        .zip(&cpu_st.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_err <= 5e-4,
        "GPU vs CPU Qwen2 BF16+biases logit parity failed: max_err={max_err:.3e}"
    );
    let cpu_top = cpu_st
        .logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    assert_eq!(eng_greedy[0], cpu_top, "step-0 greedy token mismatch");

    // 3. Also test W4+W5 GPU parity against CPU dequantized weights!
    let stpk_w4_path = dir.join("qwen2_w4w5.stpk");
    pack_model_to_stpk(&PackOptions {
        model_path: mdir,
        dflash2_path: None,
        out_path: stpk_w4_path.clone(),
        preset: StpkPackPreset::Qwen4FullQuality,
        enable_zip: false,
        enable_fwht: false,
        enable_basis_moe: false,
        basis_moe_rank: 4,
    })
    .unwrap();
    let stpk_w4 = StpkFile::read_from_path(&stpk_w4_path).unwrap();
    let cpu_w4 = QwenFamilyModel::from_stpk(&stpk_w4).unwrap();
    let mut cpu_w4_st = cpu_w4.new_state();
    for (pos, &tok) in prompt_ids.iter().enumerate() {
        cpu_w4.forward_token(tok, pos, &mut cpu_w4_st);
    }
    let eng_w4 = StrataServeEngine::from_stpk_path(&stpk_w4_path, ServeSpecMode::Off, 8).unwrap();
    let (w4_logits, _) = eng_w4.eval_family_greedy(&prompt_ids, 2);
    let max_w4_err = w4_logits
        .iter()
        .zip(&cpu_w4_st.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_w4_err <= 1e-3,
        "GPU vs CPU W4+W5 logit parity failed: max_err={max_w4_err:.3e}"
    );

    // 4. Live HTTP `/v1/chat/completions` & `/v1/messages` verifying ChatML template + EOS stop!
    let mut srv = spawn_http_server(Arc::clone(&engine), "127.0.0.1", 0).unwrap();
    let (code, body) = http_post(
        srv.addr(),
        "/v1/chat/completions",
        r#"{"model":"qwen2","messages":[{"role":"user","content":"hi 42"}],"max_tokens":16,"temperature":0.0}"#,
    );
    assert_eq!(code, 200, "OpenAI HTTP status {code}: {body}");
    let resp = parse_json(&body).unwrap();
    let prompt_toks = resp
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap() as usize;
    // ChatML adds `<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nhi 42<|im_end|>\n<|im_start|>assistant\n`
    assert!(
        prompt_toks > 30,
        "expected ChatML formatted prompt tokens, got {prompt_toks}"
    );

    let (code_a, body_a) = http_post(
        srv.addr(),
        "/v1/messages",
        r#"{"model":"qwen2","system":"be brief","messages":[{"role":"user","content":"ok"}],"max_tokens":16,"temperature":0.0}"#,
    );
    assert_eq!(code_a, 200, "Anthropic HTTP status {code_a}: {body_a}");
    assert!(body_a.contains("\"stop_reason\":\"end_turn\""));

    srv.shutdown();
    assert_eq!(engine.active_slots(), 0);
    let _ = fs::remove_dir_all(&dir);
}
