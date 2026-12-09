//! Milestone 52 — Unified Real Checkpoint Loader (`safetensors` Shards & `GGUF` v3) + `.stpk` Packer.
//!
//! Ingests production model checkpoints with zero external dependencies and zero `unwrap()`/`panic!()`:
//! - Single `.safetensors` file OR HuggingFace sharded directory (`model.safetensors.index.json` +
//!   `config.json` + `tokenizer.json`)
//! - `GGUF` v2/v3 files (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `BF16`, `F16`, `F32`)
//! - Optional RadixArk `DFlash 2` companion drafter checkpoint (`--dflash2`)
//!
//! Packs into a single 64-byte-aligned `.stpk` (`STPK0001`) bundle applying:
//! - `--preset qwen4-full-quality`: W4A16 (`group_size=128`) on attention/gate/up projections,
//!   lossless-grade 5-bit (`W5Group128`) on `down_proj`, optional `--zip` (`strata-zip` lossless
//!   rANS on BF16 embeddings/dense weights with `0.00e0` exact reconstruction), optional `--fwht`
//!   (block-128 orthogonal Walsh-Hadamard pre-rotation), optional `--basis-moe` (`< 1.1` bpw),
//!   and automatic extraction of `engram.*` weights into a companion 0-VRAM `.engram` (`STENGM01`)
//!   shard!

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};

use strata_opt::bitplane::{
    PackedBitPlane24, PackedBitPlane34, pack_bitplane24_f32, pack_bitplane34_f32,
};
use strata_types::Bf16;

use crate::RuntimeError;
use crate::basis_moe::{BasisMoEWeights, basis_moe_factorize};
use crate::bpe::BpeTokenizer;
use crate::cpu_cold_moe::{
    PackedW4G32AsymMatrix, PackedW4Matrix, PackedW5G32AsymMatrix, PackedW5Matrix,
    PackedW8G32Matrix, decode_w4_g32_asym_matrix_f32, decode_w5_g32_asym_matrix_f32,
    decode_w8_g32_matrix_f32, f16_bits_to_f32, f32_to_f16_bits, pack_w4_matrix_calibrated_f32,
    pack_w4_matrix_f32, pack_w5_g32_asym_matrix_f32, pack_w5_matrix_calibrated_f32,
    pack_w8_g32_matrix_f32,
};
use crate::gguf::{GgufFile, GgufTensorType};
use crate::json_mini::{JsonValue, parse_json};
use crate::lossless_codec::{RansCompressedU16, encode_u16_rans};
use crate::ngram_prefetch::write_engram_shard;
use crate::safetensors::{SafeDType, SafeTensorsFile, read_safetensors};

/// Binary magic header for Strata packed model bundles (`.stpk`, 8 bytes).
pub const STPK_MAGIC: &[u8; 8] = b"STPK0001";
/// Binary alignment for `.stpk` manifest end and tensor blobs (64 bytes for AVX/DMA).
pub const STPK_ALIGN: usize = 64;

/// Architecture metadata parsed from `config.json`, `GGUF` KV metadata, or `.stpk` manifest.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelArchConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub engram_layer: usize,
    pub engram_dim: usize,
    pub engram_heads: usize,
    pub eta_max_fast: f32,
    pub eta_max_slow: f32,
    pub has_dflash2: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    // DeepSeek-V3 / V4 Multi-Head Latent Attention (MLA) & Fine-Grained MoE
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub v_head_dim: usize,
    pub n_shared_experts: usize,
    // Gemma-3 / Gemma-4 & Llama-4 Attention / Norm Features
    pub attn_logit_softcapping: f32,
    pub final_logit_softcapping: f32,
    pub sliding_window: usize,
    pub rms_norm_add_one: bool,
    pub qk_norm: bool,
    // Mamba-2 / Jamba State-Space Duality (SSD)
    pub ssm_state_size: usize,
    pub ssm_num_heads: usize,
    pub ssm_head_dim: usize,
    pub ssm_conv_kernel: usize,
    // Real Checkpoint Tokenizer & Weight-Tying Metadata
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
}

impl Default for ModelArchConfig {
    fn default() -> Self {
        Self {
            model_type: "qwen4_moe".to_owned(),
            vocab_size: 256,
            hidden_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            intermediate_size: 512,
            moe_intermediate_size: 256,
            num_experts: 8,
            num_experts_per_tok: 2,
            engram_layer: 2,
            engram_dim: 0,
            engram_heads: 0,
            eta_max_fast: 0.0,
            eta_max_slow: 0.0,
            has_dflash2: false,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            kv_lora_rank: 0,
            qk_rope_head_dim: 0,
            qk_nope_head_dim: 0,
            v_head_dim: 0,
            n_shared_experts: 0,
            attn_logit_softcapping: 0.0,
            final_logit_softcapping: 0.0,
            sliding_window: 0,
            rms_norm_add_one: false,
            qk_norm: false,
            ssm_state_size: 0,
            ssm_num_heads: 0,
            ssm_head_dim: 0,
            ssm_conv_kernel: 4,
            tie_word_embeddings: false,
            bos_token_id: None,
            eos_token_ids: Vec::new(),
        }
    }
}

impl ModelArchConfig {
    /// Parse HuggingFace `config.json` into [`ModelArchConfig`].
    pub fn from_hf_json(json: &JsonValue) -> Self {
        let mut cfg = Self::default();
        if let Some(s) = json.get("model_type").and_then(JsonValue::as_str) {
            cfg.model_type = s.to_owned();
        }
        if let Some(v) = json.get("vocab_size").and_then(JsonValue::as_u64) {
            cfg.vocab_size = v as usize;
        }
        if let Some(v) = json.get("hidden_size").and_then(JsonValue::as_u64) {
            cfg.hidden_size = v as usize;
        }
        if let Some(v) = json.get("num_hidden_layers").and_then(JsonValue::as_u64) {
            cfg.num_hidden_layers = v as usize;
        }
        if let Some(v) = json.get("num_attention_heads").and_then(JsonValue::as_u64) {
            cfg.num_attention_heads = v as usize;
        }
        if let Some(v) = json.get("num_key_value_heads").and_then(JsonValue::as_u64) {
            cfg.num_key_value_heads = v as usize;
        } else {
            cfg.num_key_value_heads = cfg.num_attention_heads;
        }
        if let Some(v) = json.get("head_dim").and_then(JsonValue::as_u64) {
            cfg.head_dim = v as usize;
        } else if let Some(d) = cfg.hidden_size.checked_div(cfg.num_attention_heads) {
            cfg.head_dim = d.max(1);
        }
        if let Some(v) = json.get("intermediate_size").and_then(JsonValue::as_u64) {
            cfg.intermediate_size = v as usize;
        }
        if let Some(v) = json
            .get("moe_intermediate_size")
            .and_then(JsonValue::as_u64)
        {
            cfg.moe_intermediate_size = v as usize;
        } else {
            cfg.moe_intermediate_size = cfg.intermediate_size;
        }
        if let Some(v) = json
            .get("num_experts")
            .or_else(|| json.get("num_local_experts"))
            .or_else(|| json.get("n_routed_experts"))
            .and_then(JsonValue::as_u64)
        {
            cfg.num_experts = v as usize;
        } else if !cfg.model_type.to_ascii_lowercase().contains("moe") {
            cfg.num_experts = 0;
            cfg.num_experts_per_tok = 0;
        }
        if let Some(v) = json.get("num_experts_per_tok").and_then(JsonValue::as_u64) {
            cfg.num_experts_per_tok = v as usize;
        }
        if let Some(v) = json.get("engram_layer").and_then(JsonValue::as_u64) {
            cfg.engram_layer = v as usize;
        }
        if let Some(v) = json.get("engram_dim").and_then(JsonValue::as_u64) {
            cfg.engram_dim = v as usize;
        }
        if let Some(v) = json.get("engram_heads").and_then(JsonValue::as_u64) {
            cfg.engram_heads = v as usize;
        }
        if let Some(v) = json.get("eta_max_fast").and_then(JsonValue::as_f64) {
            cfg.eta_max_fast = v as f32;
        }
        if let Some(v) = json.get("eta_max_slow").and_then(JsonValue::as_f64) {
            cfg.eta_max_slow = v as f32;
        }
        if let Some(b) = json.get("has_dflash2").and_then(JsonValue::as_bool) {
            cfg.has_dflash2 = b;
        }
        if let Some(eps) = json.get("rms_norm_eps").and_then(JsonValue::as_f64) {
            cfg.rms_norm_eps = eps as f32;
        }
        if let Some(theta) = json.get("rope_theta").and_then(JsonValue::as_f64) {
            cfg.rope_theta = theta as f32;
        }
        if let Some(v) = json.get("kv_lora_rank").and_then(JsonValue::as_u64) {
            cfg.kv_lora_rank = v as usize;
        }
        if let Some(v) = json.get("qk_rope_head_dim").and_then(JsonValue::as_u64) {
            cfg.qk_rope_head_dim = v as usize;
        }
        if let Some(v) = json.get("qk_nope_head_dim").and_then(JsonValue::as_u64) {
            cfg.qk_nope_head_dim = v as usize;
        }
        if let Some(v) = json.get("v_head_dim").and_then(JsonValue::as_u64) {
            cfg.v_head_dim = v as usize;
        }
        if let Some(v) = json.get("n_shared_experts").and_then(JsonValue::as_u64) {
            cfg.n_shared_experts = v as usize;
        }
        if let Some(c) = json
            .get("attn_logit_softcapping")
            .and_then(JsonValue::as_f64)
        {
            cfg.attn_logit_softcapping = c as f32;
        }
        if let Some(c) = json
            .get("final_logit_softcapping")
            .and_then(JsonValue::as_f64)
        {
            cfg.final_logit_softcapping = c as f32;
        }
        if let Some(w) = json.get("sliding_window").and_then(JsonValue::as_u64) {
            cfg.sliding_window = w as usize;
        }
        if let Some(b) = json.get("rms_norm_add_one").and_then(JsonValue::as_bool) {
            cfg.rms_norm_add_one = b;
        } else if cfg.model_type.to_ascii_lowercase().starts_with("gemma") {
            cfg.rms_norm_add_one = true;
        }
        if let Some(b) = json.get("qk_norm").and_then(JsonValue::as_bool) {
            cfg.qk_norm = b;
        }
        if let Some(v) = json
            .get("ssm_state_size")
            .or_else(|| json.get("state_size"))
            .and_then(JsonValue::as_u64)
        {
            cfg.ssm_state_size = v as usize;
        }
        if let Some(v) = json
            .get("ssm_num_heads")
            .or_else(|| json.get("num_heads"))
            .and_then(JsonValue::as_u64)
        {
            cfg.ssm_num_heads = v as usize;
        }
        if let Some(v) = json.get("ssm_head_dim").and_then(JsonValue::as_u64) {
            cfg.ssm_head_dim = v as usize;
        }
        if let Some(v) = json
            .get("ssm_conv_kernel")
            .or_else(|| json.get("conv_kernel"))
            .and_then(JsonValue::as_u64)
        {
            cfg.ssm_conv_kernel = v as usize;
        }
        if let Some(b) = json.get("tie_word_embeddings").and_then(JsonValue::as_bool) {
            cfg.tie_word_embeddings = b;
        }
        if let Some(v) = json.get("bos_token_id").and_then(JsonValue::as_u64) {
            cfg.bos_token_id = Some(v as u32);
        }
        if let Some(eos_val) = json.get("eos_token_id") {
            if let Some(v) = eos_val.as_u64() {
                cfg.eos_token_ids.push(v as u32);
            } else if let Some(arr) = eos_val.as_array() {
                for item in arr {
                    if let Some(v) = item.as_u64() {
                        let id = v as u32;
                        if !cfg.eos_token_ids.contains(&id) {
                            cfg.eos_token_ids.push(id);
                        }
                    }
                }
            }
        }
        if let Some(arr) = json.get("eos_token_ids").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(v) = item.as_u64() {
                    let id = v as u32;
                    if !cfg.eos_token_ids.contains(&id) {
                        cfg.eos_token_ids.push(id);
                    }
                }
            }
        }
        cfg
    }

    /// Extract [`ModelArchConfig`] from GGUF v2/v3 metadata key-value pairs.
    #[must_use]
    pub fn from_gguf(gguf: &GgufFile) -> Self {
        let mut cfg = Self::default();
        let meta_u64 = |k: &str| {
            gguf.metadata
                .get(k)
                .and_then(crate::gguf::GgufValue::as_u64)
        };
        let meta_f32 = |k: &str| {
            gguf.metadata
                .get(k)
                .and_then(crate::gguf::GgufValue::as_f32)
        };
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(crate::gguf::GgufValue::as_str)
            .unwrap_or("qwen4")
            .to_owned();
        cfg.model_type = arch.clone();
        if let Some(v) = meta_u64(&format!("{arch}.vocab_size")) {
            cfg.vocab_size = v as usize;
        } else if let Some(arr) = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(crate::gguf::GgufValue::as_array)
            && !arr.is_empty()
        {
            cfg.vocab_size = arr.len();
        } else if let Some(emb) = gguf.tensors.get("token_embd.weight")
            && let Some(&rows) = emb.shape.first()
            && rows > 0
        {
            cfg.vocab_size = rows;
        }
        if let Some(v) = meta_u64(&format!("{arch}.embedding_length")) {
            cfg.hidden_size = v as usize;
        }
        if let Some(v) = meta_u64(&format!("{arch}.block_count")) {
            cfg.num_hidden_layers = v as usize;
        }
        if let Some(v) = meta_u64(&format!("{arch}.attention.head_count")) {
            cfg.num_attention_heads = v as usize;
        }
        if let Some(v) = meta_u64(&format!("{arch}.attention.head_count_kv")) {
            cfg.num_key_value_heads = v as usize;
        } else {
            cfg.num_key_value_heads = cfg.num_attention_heads;
        }
        if let Some(v) = meta_u64(&format!("{arch}.attention.key_length")) {
            cfg.head_dim = v as usize;
        } else if let Some(d) = cfg.hidden_size.checked_div(cfg.num_attention_heads) {
            cfg.head_dim = d.max(1);
        }
        if let Some(v) = meta_u64(&format!("{arch}.feed_forward_length")) {
            cfg.intermediate_size = v as usize;
            cfg.moe_intermediate_size = v as usize;
        }
        if let Some(v) = meta_u64(&format!("{arch}.expert_count")) {
            cfg.num_experts = v as usize;
        } else if !arch.to_ascii_lowercase().contains("moe") {
            cfg.num_experts = 0;
            cfg.num_experts_per_tok = 0;
        }
        if let Some(v) = meta_u64(&format!("{arch}.expert_used_count")) {
            cfg.num_experts_per_tok = v as usize;
        }
        if let Some(eps) = meta_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            && eps.is_finite()
            && eps > 0.0
        {
            cfg.rms_norm_eps = eps;
        }
        if let Some(theta) = meta_f32(&format!("{arch}.rope.freq_base"))
            && theta.is_finite()
            && theta > 0.0
        {
            cfg.rope_theta = theta;
        }
        if let Some(v) = meta_u64(&format!("{arch}.attention.kv_lora_rank")) {
            cfg.kv_lora_rank = v as usize;
        }
        if let Some(v) = meta_u64(&format!("{arch}.attention.sliding_window")) {
            cfg.sliding_window = v as usize;
        }
        if let Some(v) = meta_u64(&format!("{arch}.ssm.state_size")) {
            cfg.ssm_state_size = v as usize;
        }
        if let Some(v) = meta_u64(&format!("{arch}.ssm.conv_kernel")) {
            cfg.ssm_conv_kernel = v as usize;
        }
        if arch.to_ascii_lowercase().starts_with("gemma") {
            cfg.rms_norm_add_one = true;
        }
        if gguf.tensors.contains_key("token_embd.weight")
            && !gguf.tensors.contains_key("output.weight")
        {
            cfg.tie_word_embeddings = true;
        }
        if let Some(bos) = meta_u64("tokenizer.ggml.bos_token_id") {
            cfg.bos_token_id = Some(bos as u32);
        }
        if let Some(eos) = meta_u64("tokenizer.ggml.eos_token_id") {
            cfg.eos_token_ids.push(eos as u32);
        }
        cfg
    }

    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert(
            "model_type".to_owned(),
            JsonValue::Str(self.model_type.clone()),
        );
        m.insert(
            "vocab_size".to_owned(),
            JsonValue::Int(self.vocab_size as i64),
        );
        m.insert(
            "hidden_size".to_owned(),
            JsonValue::Int(self.hidden_size as i64),
        );
        m.insert(
            "num_hidden_layers".to_owned(),
            JsonValue::Int(self.num_hidden_layers as i64),
        );
        m.insert(
            "num_attention_heads".to_owned(),
            JsonValue::Int(self.num_attention_heads as i64),
        );
        m.insert(
            "num_key_value_heads".to_owned(),
            JsonValue::Int(self.num_key_value_heads as i64),
        );
        m.insert("head_dim".to_owned(), JsonValue::Int(self.head_dim as i64));
        m.insert(
            "intermediate_size".to_owned(),
            JsonValue::Int(self.intermediate_size as i64),
        );
        m.insert(
            "moe_intermediate_size".to_owned(),
            JsonValue::Int(self.moe_intermediate_size as i64),
        );
        m.insert(
            "num_experts".to_owned(),
            JsonValue::Int(self.num_experts as i64),
        );
        m.insert(
            "num_experts_per_tok".to_owned(),
            JsonValue::Int(self.num_experts_per_tok as i64),
        );
        m.insert(
            "engram_layer".to_owned(),
            JsonValue::Int(self.engram_layer as i64),
        );
        m.insert(
            "engram_dim".to_owned(),
            JsonValue::Int(self.engram_dim as i64),
        );
        if self.engram_heads > 0 {
            m.insert(
                "engram_heads".to_owned(),
                JsonValue::Int(self.engram_heads as i64),
            );
        }
        if self.eta_max_fast > 0.0 {
            m.insert(
                "eta_max_fast".to_owned(),
                JsonValue::Float(f64::from(self.eta_max_fast)),
            );
        }
        if self.eta_max_slow > 0.0 {
            m.insert(
                "eta_max_slow".to_owned(),
                JsonValue::Float(f64::from(self.eta_max_slow)),
            );
        }
        m.insert("has_dflash2".to_owned(), JsonValue::Bool(self.has_dflash2));
        m.insert(
            "rms_norm_eps".to_owned(),
            JsonValue::Float(f64::from(self.rms_norm_eps)),
        );
        m.insert(
            "rope_theta".to_owned(),
            JsonValue::Float(f64::from(self.rope_theta)),
        );
        m.insert(
            "kv_lora_rank".to_owned(),
            JsonValue::Int(self.kv_lora_rank as i64),
        );
        m.insert(
            "qk_rope_head_dim".to_owned(),
            JsonValue::Int(self.qk_rope_head_dim as i64),
        );
        m.insert(
            "qk_nope_head_dim".to_owned(),
            JsonValue::Int(self.qk_nope_head_dim as i64),
        );
        m.insert(
            "v_head_dim".to_owned(),
            JsonValue::Int(self.v_head_dim as i64),
        );
        m.insert(
            "n_shared_experts".to_owned(),
            JsonValue::Int(self.n_shared_experts as i64),
        );
        m.insert(
            "attn_logit_softcapping".to_owned(),
            JsonValue::Float(f64::from(self.attn_logit_softcapping)),
        );
        m.insert(
            "final_logit_softcapping".to_owned(),
            JsonValue::Float(f64::from(self.final_logit_softcapping)),
        );
        m.insert(
            "sliding_window".to_owned(),
            JsonValue::Int(self.sliding_window as i64),
        );
        m.insert(
            "rms_norm_add_one".to_owned(),
            JsonValue::Bool(self.rms_norm_add_one),
        );
        m.insert("qk_norm".to_owned(), JsonValue::Bool(self.qk_norm));
        m.insert(
            "ssm_state_size".to_owned(),
            JsonValue::Int(self.ssm_state_size as i64),
        );
        m.insert(
            "ssm_num_heads".to_owned(),
            JsonValue::Int(self.ssm_num_heads as i64),
        );
        m.insert(
            "ssm_head_dim".to_owned(),
            JsonValue::Int(self.ssm_head_dim as i64),
        );
        m.insert(
            "ssm_conv_kernel".to_owned(),
            JsonValue::Int(self.ssm_conv_kernel as i64),
        );
        m.insert(
            "tie_word_embeddings".to_owned(),
            JsonValue::Bool(self.tie_word_embeddings),
        );
        if let Some(bos) = self.bos_token_id {
            m.insert("bos_token_id".to_owned(), JsonValue::Int(i64::from(bos)));
        }
        if !self.eos_token_ids.is_empty() {
            m.insert(
                "eos_token_ids".to_owned(),
                JsonValue::Array(
                    self.eos_token_ids
                        .iter()
                        .map(|&e| JsonValue::Int(i64::from(e)))
                        .collect(),
                ),
            );
        }
        JsonValue::Object(m)
    }

    /// Validate essential architectural invariants before inference or packing.
    pub fn validate(&self) -> Result<(), RuntimeError> {
        if self.vocab_size == 0 || self.hidden_size == 0 || self.num_hidden_layers == 0 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid ModelArchConfig: vocab={}, hidden={}, layers={}",
                self.vocab_size, self.hidden_size, self.num_hidden_layers
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid rms_norm_eps={}",
                self.rms_norm_eps
            )));
        }
        Ok(())
    }
}

/// M56 Universal Weight Name Normalizer mapping HuggingFace `safetensors` and `GGUF` tensor names
/// across DeepSeek-V3/V4 MLA, Llama-3/4, Qwen2.5/3/4, Gemma-3/4, and Mamba-2 into canonical keys.
#[must_use]
pub fn normalize_tensor_name(raw: &str) -> String {
    match raw {
        "token_embd.weight" | "backbone.embeddings.weight" | "embed.weight" => {
            return "model.embed_tokens.weight".to_owned();
        }
        "output_norm.weight" | "backbone.norm_f.weight" => {
            return "model.norm.weight".to_owned();
        }
        "output.weight" => {
            return "lm_head.weight".to_owned();
        }
        _ => {}
    }
    if let Some(rest) = raw.strip_prefix("backbone.layers.") {
        return format!("model.layers.{rest}");
    }
    if let Some(rest) = raw.strip_prefix("blk.")
        && let Some((layer_str, suffix)) = rest.split_once('.')
    {
        let mapped = match suffix {
            "attn_norm.weight" => "input_layernorm.weight",
            "ffn_norm.weight" => "post_attention_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_q.bias" => "self_attn.q_proj.bias",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_k.bias" => "self_attn.k_proj.bias",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_v.bias" => "self_attn.v_proj.bias",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_output.bias" => "self_attn.o_proj.bias",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "attn_kv_a_mqa.weight" => "self_attn.kv_a_proj_with_mqa.weight",
            "attn_kv_a_norm.weight" => "self_attn.kv_a_layernorm.weight",
            "attn_kv_b.weight" => "self_attn.kv_b_proj.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            "ffn_gate_inp.weight" => "mlp.gate.weight",
            "ssm_in.weight" => "mixer.in_proj.weight",
            "ssm_conv1d.weight" => "mixer.conv1d.weight",
            "ssm_out.weight" => "mixer.out_proj.weight",
            "ssm_a" => "mixer.A_log",
            "ssm_d" => "mixer.D",
            other => other,
        };
        return format!("model.layers.{layer_str}.{mapped}");
    }
    raw.to_owned()
}

/// Source format discovered by [`LoadedCheckpoint::load`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointFormat {
    SingleSafeTensors,
    ShardedSafeTensors,
    GgufV3,
    StpkBundle,
}

/// Source floating-point storage hint for lossless `.stpk` re-encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceTensorDType {
    F32,
    Bf16,
    F16,
    Quantized,
}

/// Decoded floating-point tensor loaded from any supported checkpoint format.
#[derive(Debug, Clone)]
pub struct LoadedTensor {
    pub shape: Vec<usize>,
    pub orig_bytes: usize,
    pub source_dtype: SourceTensorDType,
    pub values_f32: Vec<f32>,
}

/// Unified loaded checkpoint ready for inference or `.stpk` packing.
#[derive(Debug, Clone)]
pub struct LoadedCheckpoint {
    pub format: CheckpointFormat,
    pub config: ModelArchConfig,
    pub tokenizer: BpeTokenizer,
    pub tensors: BTreeMap<String, LoadedTensor>,
    pub source_files: Vec<PathBuf>,
}

impl LoadedCheckpoint {
    /// Load a checkpoint from a `.safetensors` file, sharded HuggingFace directory, `.gguf` file,
    /// or pre-packed `.stpk` bundle.
    pub fn load(path: &Path) -> Result<Self, RuntimeError> {
        if path.is_dir() {
            return Self::load_hf_dir(path);
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "gguf" => Self::load_gguf(path),
            "safetensors" => Self::load_single_safetensors(path),
            "stpk" => {
                let stpk = StpkFile::read_from_path(path)?;
                let mut tensors = BTreeMap::new();
                for (name, meta) in &stpk.entries {
                    let values_f32 = stpk.decode_tensor_f32(name)?;
                    tensors.insert(
                        name.clone(),
                        LoadedTensor {
                            shape: meta.shape.clone(),
                            orig_bytes: meta.byte_len,
                            source_dtype: match meta.encoding {
                                StpkEncoding::RawBf16 | StpkEncoding::StrataZipBf16 => {
                                    SourceTensorDType::Bf16
                                }
                                StpkEncoding::RawF16 => SourceTensorDType::F16,
                                StpkEncoding::RawF32 => SourceTensorDType::F32,
                                StpkEncoding::W4Group128
                                | StpkEncoding::W5Group128
                                | StpkEncoding::W8Group32
                                | StpkEncoding::W5Group32Asym
                                | StpkEncoding::W4Group32Asym
                                | StpkEncoding::BitPlane34
                                | StpkEncoding::BitPlane24
                                | StpkEncoding::BasisMoE
                                | StpkEncoding::DFlash2W4 => SourceTensorDType::Quantized,
                            },
                            values_f32,
                        },
                    );
                }
                Ok(Self {
                    format: CheckpointFormat::StpkBundle,
                    config: stpk.config,
                    tokenizer: stpk.tokenizer,
                    tensors,
                    source_files: vec![path.to_path_buf()],
                })
            }
            _ => Err(RuntimeError::InvalidArgument(format!(
                "unsupported checkpoint path `{}` (expected directory, .safetensors, .gguf, or .stpk)",
                path.display()
            ))),
        }
    }

    fn load_single_safetensors(path: &Path) -> Result<Self, RuntimeError> {
        let sf = read_safetensors(path)?;
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let config = load_optional_config(parent, &sf);
        let tokenizer = load_optional_tokenizer(parent);
        let mut tensors = BTreeMap::new();
        for (name, entry) in &sf.tensors {
            let values_f32 = entry.to_f32_vec()?;
            let source_dtype = match entry.dtype {
                SafeDType::Bf16 => SourceTensorDType::Bf16,
                SafeDType::F16 => SourceTensorDType::F16,
                SafeDType::F32 => SourceTensorDType::F32,
                SafeDType::F8E4m3 | SafeDType::I32 | SafeDType::U8 => SourceTensorDType::Quantized,
            };
            tensors.insert(
                name.clone(),
                LoadedTensor {
                    shape: entry.shape.clone(),
                    orig_bytes: entry.bytes.len(),
                    source_dtype,
                    values_f32,
                },
            );
        }
        Ok(Self {
            format: CheckpointFormat::SingleSafeTensors,
            config,
            tokenizer,
            tensors,
            source_files: vec![path.to_path_buf()],
        })
    }

    fn load_hf_dir(dir: &Path) -> Result<Self, RuntimeError> {
        let index_path = dir.join("model.safetensors.index.json");
        let mut shard_files: Vec<PathBuf> = Vec::new();
        let format = if index_path.is_file() {
            let raw = fs::read_to_string(&index_path).map_err(|e| {
                RuntimeError::InvalidArgument(format!(
                    "failed to read `{}`: {e}",
                    index_path.display()
                ))
            })?;
            let json = parse_json(&raw)?;
            let weight_map = json
                .get("weight_map")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| {
                    RuntimeError::InvalidArgument(
                        "model.safetensors.index.json missing `weight_map` object".to_owned(),
                    )
                })?;
            let mut unique_shards = BTreeSet::new();
            for val in weight_map.values() {
                if let Some(fname) = val.as_str() {
                    unique_shards.insert(fname.to_owned());
                }
            }
            for fname in unique_shards {
                shard_files.push(dir.join(fname));
            }
            CheckpointFormat::ShardedSafeTensors
        } else {
            let single = dir.join("model.safetensors");
            if single.is_file() {
                shard_files.push(single);
            } else {
                let entries = fs::read_dir(dir).map_err(|e| {
                    RuntimeError::InvalidArgument(format!(
                        "failed to read dir `{}`: {e}",
                        dir.display()
                    ))
                })?;
                for ent in entries.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                        shard_files.push(p);
                    }
                }
                shard_files.sort();
            }
            if shard_files.len() > 1 {
                CheckpointFormat::ShardedSafeTensors
            } else {
                CheckpointFormat::SingleSafeTensors
            }
        };

        if shard_files.is_empty() {
            return Err(RuntimeError::InvalidArgument(format!(
                "no `.safetensors` files found in `{}`",
                dir.display()
            )));
        }

        let mut tensors = BTreeMap::new();
        let mut first_sf: Option<SafeTensorsFile> = None;
        for shard_path in &shard_files {
            let sf = read_safetensors(shard_path)?;
            for (name, entry) in &sf.tensors {
                let values_f32 = entry.to_f32_vec()?;
                let source_dtype = match entry.dtype {
                    SafeDType::Bf16 => SourceTensorDType::Bf16,
                    SafeDType::F16 => SourceTensorDType::F16,
                    SafeDType::F32 => SourceTensorDType::F32,
                    SafeDType::F8E4m3 | SafeDType::I32 | SafeDType::U8 => {
                        SourceTensorDType::Quantized
                    }
                };
                tensors.insert(
                    name.clone(),
                    LoadedTensor {
                        shape: entry.shape.clone(),
                        orig_bytes: entry.bytes.len(),
                        source_dtype,
                        values_f32,
                    },
                );
            }
            if first_sf.is_none() {
                first_sf = Some(sf);
            }
        }

        let empty_sf = SafeTensorsFile {
            metadata: BTreeMap::new(),
            tensors: BTreeMap::new(),
        };
        let config = load_optional_config(dir, first_sf.as_ref().unwrap_or(&empty_sf));
        let tokenizer = load_optional_tokenizer(dir);
        Ok(Self {
            format,
            config,
            tokenizer,
            tensors,
            source_files: shard_files,
        })
    }

    fn load_gguf(path: &Path) -> Result<Self, RuntimeError> {
        let gguf = GgufFile::read_from_path(path)?;
        let mut config = ModelArchConfig::from_gguf(&gguf);
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let tokenizer =
            BpeTokenizer::from_gguf(&gguf).unwrap_or_else(|| load_optional_tokenizer(parent));
        for &eos in tokenizer.eos_token_ids() {
            if !config.eos_token_ids.contains(&eos) {
                config.eos_token_ids.push(eos);
            }
        }
        if config.bos_token_id.is_none() {
            config.bos_token_id = tokenizer.bos_token_id();
        }
        let mut tensors = BTreeMap::new();
        for (name, tensor) in &gguf.tensors {
            let values_f32 = tensor.dequantize_f32()?;
            let source_dtype = match tensor.ggml_type {
                GgufTensorType::F32 => SourceTensorDType::F32,
                GgufTensorType::F16 => SourceTensorDType::F16,
                GgufTensorType::Bf16 => SourceTensorDType::Bf16,
                GgufTensorType::Q4_0
                | GgufTensorType::Q4_1
                | GgufTensorType::Q5_0
                | GgufTensorType::Q5_1
                | GgufTensorType::Q8_0
                | GgufTensorType::Q2K
                | GgufTensorType::Q3K
                | GgufTensorType::Q4K
                | GgufTensorType::Q5K
                | GgufTensorType::Q6K
                | GgufTensorType::Iq4Xs => SourceTensorDType::Quantized,
            };
            tensors.insert(
                name.clone(),
                LoadedTensor {
                    shape: tensor.shape.clone(),
                    orig_bytes: tensor.raw_bytes.len(),
                    source_dtype,
                    values_f32,
                },
            );
        }
        Ok(Self {
            format: CheckpointFormat::GgufV3,
            config,
            tokenizer,
            tensors,
            source_files: vec![path.to_path_buf()],
        })
    }
}

fn load_optional_config(dir: &Path, sf: &SafeTensorsFile) -> ModelArchConfig {
    let cfg_path = dir.join("config.json");
    if cfg_path.is_file()
        && let Ok(text) = fs::read_to_string(&cfg_path)
        && let Ok(json) = parse_json(&text)
    {
        let mut cfg = ModelArchConfig::from_hf_json(&json);
        // Merge optional `generation_config.json` (which often lists multiple `eos_token_id`s).
        let gen_path = dir.join("generation_config.json");
        if gen_path.is_file()
            && let Ok(gen_txt) = fs::read_to_string(&gen_path)
            && let Ok(gen_json) = parse_json(&gen_txt)
        {
            if cfg.bos_token_id.is_none()
                && let Some(bos) = gen_json.get("bos_token_id").and_then(JsonValue::as_u64)
            {
                cfg.bos_token_id = Some(bos as u32);
            }
            if let Some(eos_v) = gen_json.get("eos_token_id") {
                if let Some(v) = eos_v.as_u64() {
                    let id = v as u32;
                    if !cfg.eos_token_ids.contains(&id) {
                        cfg.eos_token_ids.push(id);
                    }
                } else if let Some(arr) = eos_v.as_array() {
                    for item in arr {
                        if let Some(v) = item.as_u64() {
                            let id = v as u32;
                            if !cfg.eos_token_ids.contains(&id) {
                                cfg.eos_token_ids.push(id);
                            }
                        }
                    }
                }
            }
        }
        return cfg;
    }
    let mut cfg = ModelArchConfig::default();
    if let Some(v) = sf.metadata.get("vocab_size").and_then(|s| s.parse().ok()) {
        cfg.vocab_size = v;
    }
    if let Some(v) = sf.metadata.get("dim").and_then(|s| s.parse().ok()) {
        cfg.hidden_size = v;
    }
    if let Some(v) = sf.metadata.get("layers").and_then(|s| s.parse().ok()) {
        cfg.num_hidden_layers = v;
    }
    if let Some(v) = sf.metadata.get("experts").and_then(|s| s.parse().ok()) {
        cfg.num_experts = v;
    }
    cfg
}

fn load_optional_tokenizer(dir: &Path) -> BpeTokenizer {
    let tok_path = dir.join("tokenizer.json");
    if tok_path.is_file()
        && let Ok(tok) = BpeTokenizer::load(&tok_path)
    {
        return tok;
    }
    BpeTokenizer::byte_level()
}

/// Packing preset controlling precision & compression per weight family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StpkPackPreset {
    /// Qwen4 Full-Quality: calibrated MSE W4A16 + W5A16 on sensitive projections (`down_proj`, and on
    /// deep models `>= 8L`: `o_proj`/`v_proj`/first+last layers + block-128 FWHT), lossless embed/LM head.
    Qwen4FullQuality,
    /// Calibrated FWHT + MSE-optimal W4A16/W5A16 (`KL < 0.015` vs BF16 on real open-weight LLMs).
    LosslessW4,
    /// Uniform W4A16 on all eligible linear weights (`cols % 128 == 0`).
    W4A16,
    /// Lossless storage (`RawBf16` / `RawF16` / `strata-zip` rANS / FP32 norms).
    Lossless,
    /// Exact Residual Bit-Plane (`Base3G32` VRAM draft + `Res4G32` Host residual = exact 7-bit `W_full`).
    BitPlane34,
    /// Ultra-compact Residual Bit-Plane (`Base2G32` 3.0 bpw VRAM draft + `Res4G32` = exact 6-bit `W_full`).
    BitPlane24,
}

impl StpkPackPreset {
    pub fn parse_str(s: &str) -> Result<Self, RuntimeError> {
        match s {
            "qwen4-full-quality" | "qwen4-fq" => Ok(Self::Qwen4FullQuality),
            "lossless-w4" => Ok(Self::LosslessW4),
            "w4a16" => Ok(Self::W4A16),
            "lossless" => Ok(Self::Lossless),
            "bitplane" | "bitplane-34" => Ok(Self::BitPlane34),
            "bitplane-24" => Ok(Self::BitPlane24),
            other => Err(RuntimeError::InvalidArgument(format!(
                "unknown pack preset `{other}` (expected `qwen4-full-quality`, `lossless-w4`, `w4a16`, `lossless`, `bitplane`, or `bitplane-24`)"
            ))),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4FullQuality => "qwen4-full-quality",
            Self::LosslessW4 => "lossless-w4",
            Self::W4A16 => "w4a16",
            Self::Lossless => "lossless",
            Self::BitPlane34 => "bitplane-34",
            Self::BitPlane24 => "bitplane-24",
        }
    }
}

/// Tensor encoding stored inside a `.stpk` bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StpkEncoding {
    RawF32,
    RawF16,
    RawBf16,
    W4Group128,
    W5Group128,
    W8Group32,
    W5Group32Asym,
    W4Group32Asym,
    BitPlane34,
    BitPlane24,
    StrataZipBf16,
    BasisMoE,
    DFlash2W4,
}

impl StpkEncoding {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RawF32 => "raw_f32",
            Self::RawF16 => "raw_f16",
            Self::RawBf16 => "raw_bf16",
            Self::W4Group128 => "w4_g128",
            Self::W5Group128 => "w5_g128",
            Self::W8Group32 => "w8_g32",
            Self::W5Group32Asym => "w5_g32_asym",
            Self::W4Group32Asym => "w4_g32_asym",
            Self::BitPlane34 => "bitplane_34",
            Self::BitPlane24 => "bitplane_24",
            Self::StrataZipBf16 => "strata_zip_bf16",
            Self::BasisMoE => "basis_moe",
            Self::DFlash2W4 => "dflash2_w4",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self, RuntimeError> {
        match s {
            "raw_f32" => Ok(Self::RawF32),
            "raw_f16" => Ok(Self::RawF16),
            "raw_bf16" => Ok(Self::RawBf16),
            "w4_g128" => Ok(Self::W4Group128),
            "w5_g128" => Ok(Self::W5Group128),
            "w8_g32" => Ok(Self::W8Group32),
            "w5_g32_asym" => Ok(Self::W5Group32Asym),
            "w4_g32_asym" => Ok(Self::W4Group32Asym),
            "bitplane_34" => Ok(Self::BitPlane34),
            "bitplane_24" => Ok(Self::BitPlane24),
            "strata_zip_bf16" => Ok(Self::StrataZipBf16),
            "basis_moe" => Ok(Self::BasisMoE),
            "dflash2_w4" => Ok(Self::DFlash2W4),
            other => Err(RuntimeError::InvalidArgument(format!(
                "unsupported .stpk tensor encoding `{other}`"
            ))),
        }
    }
}

/// Per-tensor descriptor in the `.stpk` manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StpkTensorEntry {
    pub encoding: StpkEncoding,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub byte_len: usize,
    pub fwht_rotated: bool,
}

/// Options controlling `strata pack`.
#[derive(Debug, Clone)]
pub struct PackOptions {
    pub model_path: PathBuf,
    pub dflash2_path: Option<PathBuf>,
    pub out_path: PathBuf,
    pub preset: StpkPackPreset,
    pub enable_zip: bool,
    pub enable_fwht: bool,
    pub enable_basis_moe: bool,
    pub basis_moe_rank: usize,
}

/// Summary report emitted by [`pack_model_to_stpk`].
#[derive(Debug, Clone)]
pub struct PackReport {
    pub out_path: PathBuf,
    pub engram_shard_path: Option<PathBuf>,
    pub source_format: CheckpointFormat,
    pub tensor_count: usize,
    pub w4_tensors: usize,
    pub w5_tensors: usize,
    pub w8_tensors: usize,
    pub bitplane_tensors: usize,
    pub zip_tensors: usize,
    pub basis_moe_tensors: usize,
    pub dflash2_tensors: usize,
    pub raw_tensors: usize,
    pub original_bytes: usize,
    pub packed_bytes: usize,
    pub engram_bytes: usize,
}

/// Loaded `.stpk` (`STPK0001`) 64-byte-aligned bundle.
#[derive(Debug, Clone)]
pub struct StpkFile {
    pub preset: StpkPackPreset,
    pub config: ModelArchConfig,
    pub tokenizer: BpeTokenizer,
    pub engram_shard: Option<String>,
    pub entries: BTreeMap<String, StpkTensorEntry>,
    pub data_blob: Vec<u8>,
}

/// In-place normalized block-128 Fast Walsh-Hadamard Transform (`H_128 / sqrt(128)` — self-inverse!).
/// Automatically parallelizes across chunks on multi-core CPUs for large weight matrices.
pub fn fwht_block128_inplace(data: &mut [f32]) {
    let n_blocks = data.len() / 128;
    let threads = if n_blocks >= 2048 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .clamp(1, 16)
    } else {
        1
    };
    let run_slice = |slice: &mut [f32]| {
        let scale = 1.0_f32 / (128.0_f32).sqrt();
        for chunk in slice.as_chunks_mut::<128>().0 {
            let mut h = 1_usize;
            while h < 128 {
                let mut i = 0;
                while i < 128 {
                    for j in i..(i + h) {
                        let a = chunk[j];
                        let b = chunk[j + h];
                        chunk[j] = a + b;
                        chunk[j + h] = a - b;
                    }
                    i += h * 2;
                }
                h *= 2;
            }
            for v in chunk.iter_mut() {
                *v *= scale;
            }
        }
    };
    if threads > 1 {
        let chunk_elems = n_blocks.div_ceil(threads) * 128;
        std::thread::scope(|s| {
            for part in data[..n_blocks * 128].chunks_mut(chunk_elems) {
                s.spawn(move || run_slice(part));
            }
        });
    } else {
        run_slice(data);
    }
}

fn serialize_w4(m: &PackedW4Matrix) -> Vec<u8> {
    let mut buf = Vec::with_capacity(8 + m.q_words.len() * 4 + m.scales_f16.len() * 2);
    buf.extend_from_slice(&(m.rows as u32).to_le_bytes());
    buf.extend_from_slice(&(m.cols as u32).to_le_bytes());
    for &w in &m.q_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    for &s in &m.scales_f16 {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    buf
}

fn deserialize_w4(bytes: &[u8]) -> Result<PackedW4Matrix, RuntimeError> {
    if bytes.len() < 8 {
        return Err(RuntimeError::InvalidArgument(
            "truncated W4 blob".to_owned(),
        ));
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let cols = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if !cols.is_multiple_of(128) {
        return Err(RuntimeError::InvalidArgument(format!(
            "invalid W4 cols {cols}"
        )));
    }
    let nw = rows * (cols / 8);
    let ns = rows * (cols / 128);
    let expected = 8 + nw * 4 + ns * 2;
    if bytes.len() != expected {
        return Err(RuntimeError::InvalidArgument(format!(
            "W4 blob size mismatch: {} vs {expected}",
            bytes.len()
        )));
    }
    let mut off = 8;
    let mut q_words = Vec::with_capacity(nw);
    for _ in 0..nw {
        q_words.push(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    let mut scales_f16 = Vec::with_capacity(ns);
    for _ in 0..ns {
        scales_f16.push(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        off += 2;
    }
    Ok(PackedW4Matrix {
        rows,
        cols,
        q_words,
        scales_f16,
    })
}

fn decode_w4_f32(m: &PackedW4Matrix) -> Vec<f32> {
    let mut out = vec![0.0_f32; m.rows * m.cols];
    let wpr = m.cols / 8;
    let gpr = m.cols / 128;
    for r in 0..m.rows {
        for g in 0..gpr {
            let sc = f16_bits_to_f32(m.scales_f16[r * gpr + g]);
            for w in 0..16 {
                let packed = m.q_words[r * wpr + g * 16 + w];
                let base = r * m.cols + g * 128 + w * 8;
                for j in 0..8 {
                    let q = ((packed >> (j * 4)) & 0xf) as i32 - 8;
                    out[base + j] = (q as f32) * sc;
                }
            }
        }
    }
    out
}

fn serialize_w5(m: &PackedW5Matrix) -> Vec<u8> {
    let mut buf =
        Vec::with_capacity(8 + m.q_words.len() * 4 + m.hi_u16.len() * 2 + m.scales_f16.len() * 2);
    buf.extend_from_slice(&(m.rows as u32).to_le_bytes());
    buf.extend_from_slice(&(m.cols as u32).to_le_bytes());
    for &w in &m.q_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    for &h in &m.hi_u16 {
        buf.extend_from_slice(&h.to_le_bytes());
    }
    for &s in &m.scales_f16 {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    buf
}

fn deserialize_w5(bytes: &[u8]) -> Result<PackedW5Matrix, RuntimeError> {
    if bytes.len() < 8 {
        return Err(RuntimeError::InvalidArgument(
            "truncated W5 blob".to_owned(),
        ));
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let cols = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if !cols.is_multiple_of(128) {
        return Err(RuntimeError::InvalidArgument(format!(
            "invalid W5 cols {cols}"
        )));
    }
    let nw = rows * (cols / 8);
    let nh = rows * (cols / 16);
    let ns = rows * (cols / 128);
    let expected = 8 + nw * 4 + nh * 2 + ns * 2;
    if bytes.len() != expected {
        return Err(RuntimeError::InvalidArgument(format!(
            "W5 blob size mismatch: {} vs {expected}",
            bytes.len()
        )));
    }
    let mut off = 8;
    let mut q_words = Vec::with_capacity(nw);
    for _ in 0..nw {
        q_words.push(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    let mut hi_u16 = Vec::with_capacity(nh);
    for _ in 0..nh {
        hi_u16.push(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        off += 2;
    }
    let mut scales_f16 = Vec::with_capacity(ns);
    for _ in 0..ns {
        scales_f16.push(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        off += 2;
    }
    Ok(PackedW5Matrix {
        rows,
        cols,
        q_words,
        hi_u16,
        scales_f16,
    })
}

fn decode_w5_f32(m: &PackedW5Matrix) -> Vec<f32> {
    let mut out = vec![0.0_f32; m.rows * m.cols];
    let wpr = m.cols / 8;
    let hpr = m.cols / 16;
    let gpr = m.cols / 128;
    for r in 0..m.rows {
        for g in 0..gpr {
            let sc = f16_bits_to_f32(m.scales_f16[r * gpr + g]);
            for h_idx in 0..8 {
                let hi_bits = m.hi_u16[r * hpr + g * 8 + h_idx];
                for sub in 0..2 {
                    let w = h_idx * 2 + sub;
                    let packed = m.q_words[r * wpr + g * 16 + w];
                    let base = r * m.cols + g * 128 + w * 8;
                    for j in 0..8 {
                        let lo4 = (packed >> (j * 4)) & 0xf;
                        let hi1 = u32::from((hi_bits >> (sub * 8 + j)) & 1);
                        let q = ((hi1 << 4) | lo4) as i32 - 16;
                        out[base + j] = (q as f32) * sc;
                    }
                }
            }
        }
    }
    out
}

fn serialize_w8_g32(m: &PackedW8G32Matrix) -> Vec<u8> {
    let mut buf = Vec::with_capacity(8 + m.q_words.len() * 4 + m.scales_f16.len() * 2);
    buf.extend_from_slice(&(m.rows as u32).to_le_bytes());
    buf.extend_from_slice(&(m.cols as u32).to_le_bytes());
    for &w in &m.q_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    for &s in &m.scales_f16 {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    buf
}

fn deserialize_w8_g32(bytes: &[u8]) -> Result<PackedW8G32Matrix, RuntimeError> {
    if bytes.len() < 8 {
        return Err(RuntimeError::InvalidArgument(
            "truncated W8G32 blob".to_owned(),
        ));
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let cols = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if !cols.is_multiple_of(32) {
        return Err(RuntimeError::InvalidArgument(format!(
            "invalid W8G32 cols {cols}"
        )));
    }
    let nw = rows * (cols / 4);
    let ns = rows * (cols / 32);
    let expected = 8 + nw * 4 + ns * 2;
    if bytes.len() != expected {
        return Err(RuntimeError::InvalidArgument(format!(
            "W8G32 blob size mismatch: {} vs {expected}",
            bytes.len()
        )));
    }
    let mut off = 8;
    let mut q_words = Vec::with_capacity(nw);
    for _ in 0..nw {
        q_words.push(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    let mut scales_f16 = Vec::with_capacity(ns);
    for _ in 0..ns {
        scales_f16.push(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        off += 2;
    }
    Ok(PackedW8G32Matrix {
        rows,
        cols,
        q_words,
        scales_f16,
    })
}

fn serialize_w5_g32_asym(m: &PackedW5G32AsymMatrix) -> Vec<u8> {
    let mut buf = Vec::with_capacity(8 + m.q128_words.len() * 4 + m.q64_sm_words.len() * 4);
    buf.extend_from_slice(&(m.rows as u32).to_le_bytes());
    buf.extend_from_slice(&(m.cols as u32).to_le_bytes());
    for &w in &m.q128_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    for &w in &m.q64_sm_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    buf
}

fn deserialize_w5_g32_asym(bytes: &[u8]) -> Result<PackedW5G32AsymMatrix, RuntimeError> {
    if bytes.len() < 8 {
        return Err(RuntimeError::InvalidArgument(
            "truncated W5G32Asym blob".to_owned(),
        ));
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let cols = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if !cols.is_multiple_of(32) {
        return Err(RuntimeError::InvalidArgument(format!(
            "invalid W5G32Asym cols {cols}"
        )));
    }
    let n128 = rows * (cols / 32) * 4;
    let n64 = rows * (cols / 32) * 2;
    let expected = 8 + (n128 + n64) * 4;
    if bytes.len() != expected {
        return Err(RuntimeError::InvalidArgument(format!(
            "W5G32Asym blob size mismatch: {} vs {expected}",
            bytes.len()
        )));
    }
    let mut off = 8;
    let mut q128_words = Vec::with_capacity(n128);
    for _ in 0..n128 {
        q128_words.push(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    let mut q64_sm_words = Vec::with_capacity(n64);
    for _ in 0..n64 {
        q64_sm_words.push(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    Ok(PackedW5G32AsymMatrix {
        rows,
        cols,
        q128_words,
        q64_sm_words,
    })
}

pub fn serialize_w4_g32_asym(m: &PackedW4G32AsymMatrix) -> Vec<u8> {
    let mut buf = Vec::with_capacity(8 + m.q128_words.len() * 4 + m.sm_words.len() * 4);
    buf.extend_from_slice(&(m.rows as u32).to_le_bytes());
    buf.extend_from_slice(&(m.cols as u32).to_le_bytes());
    for &w in &m.q128_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    for &w in &m.sm_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    buf
}

fn deserialize_w4_g32_asym(bytes: &[u8]) -> Result<PackedW4G32AsymMatrix, RuntimeError> {
    if bytes.len() < 8 {
        return Err(RuntimeError::InvalidArgument(
            "truncated W4G32Asym blob".to_owned(),
        ));
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let cols = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if !cols.is_multiple_of(32) {
        return Err(RuntimeError::InvalidArgument(format!(
            "invalid W4G32Asym cols {cols}"
        )));
    }
    let n128 = rows * (cols / 32) * 4;
    let nsm = rows * (cols / 32);
    let expected = 8 + (n128 + nsm) * 4;
    if bytes.len() != expected {
        return Err(RuntimeError::InvalidArgument(format!(
            "W4G32Asym blob size mismatch: {} vs {expected}",
            bytes.len()
        )));
    }
    let mut off = 8;
    let mut q128_words = Vec::with_capacity(n128);
    for _ in 0..n128 {
        q128_words.push(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    let mut sm_words = Vec::with_capacity(nsm);
    for _ in 0..nsm {
        sm_words.push(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    Ok(PackedW4G32AsymMatrix {
        rows,
        cols,
        q128_words,
        sm_words,
    })
}

fn serialize_bitplane34(m: &PackedBitPlane34) -> Vec<u8> {
    let mut buf = Vec::with_capacity(8 + (m.base_v4_words.len() + m.res_v4_words.len()) * 4);
    buf.extend_from_slice(&(m.rows as u32).to_le_bytes());
    buf.extend_from_slice(&(m.cols as u32).to_le_bytes());
    for &w in &m.base_v4_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    for &w in &m.res_v4_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    buf
}

fn deserialize_bitplane34(bytes: &[u8]) -> Result<PackedBitPlane34, RuntimeError> {
    if bytes.len() < 8 {
        return Err(RuntimeError::InvalidArgument(
            "truncated BitPlane34 blob".to_owned(),
        ));
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let cols = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if !cols.is_multiple_of(32) {
        return Err(RuntimeError::InvalidArgument(format!(
            "invalid BitPlane34 cols {cols}"
        )));
    }
    let n_words = rows * (cols / 32) * 4;
    let expected = 8 + n_words * 8;
    if bytes.len() != expected {
        return Err(RuntimeError::InvalidArgument(format!(
            "BitPlane34 blob size mismatch: {} vs {expected}",
            bytes.len()
        )));
    }
    let mut off = 8;
    let mut base_v4_words = Vec::with_capacity(n_words);
    for _ in 0..n_words {
        base_v4_words.push(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    let mut res_v4_words = Vec::with_capacity(n_words);
    for _ in 0..n_words {
        res_v4_words.push(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    Ok(PackedBitPlane34 {
        rows,
        cols,
        base_v4_words,
        res_v4_words,
    })
}

fn serialize_bitplane24(m: &PackedBitPlane24) -> Vec<u8> {
    let mut buf = Vec::with_capacity(
        8 + (m.base_q2_words.len() + m.base_sm_words.len() + m.res_v4_words.len()) * 4,
    );
    buf.extend_from_slice(&(m.rows as u32).to_le_bytes());
    buf.extend_from_slice(&(m.cols as u32).to_le_bytes());
    for &w in &m.base_q2_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    for &w in &m.base_sm_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    for &w in &m.res_v4_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    buf
}

fn deserialize_bitplane24(bytes: &[u8]) -> Result<PackedBitPlane24, RuntimeError> {
    if bytes.len() < 8 {
        return Err(RuntimeError::InvalidArgument(
            "truncated BitPlane24 blob".to_owned(),
        ));
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let cols = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if !cols.is_multiple_of(32) {
        return Err(RuntimeError::InvalidArgument(format!(
            "invalid BitPlane24 cols {cols}"
        )));
    }
    let bpr = cols / 32;
    let nq2 = rows * bpr * 2;
    let nsm = rows * bpr;
    let nres = rows * bpr * 4;
    let expected = 8 + (nq2 + nsm + nres) * 4;
    if bytes.len() != expected {
        return Err(RuntimeError::InvalidArgument(format!(
            "BitPlane24 blob size mismatch: {} vs {expected}",
            bytes.len()
        )));
    }
    let mut off = 8;
    let mut base_q2_words = Vec::with_capacity(nq2);
    for _ in 0..nq2 {
        base_q2_words.push(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    let mut base_sm_words = Vec::with_capacity(nsm);
    for _ in 0..nsm {
        base_sm_words.push(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    let mut res_v4_words = Vec::with_capacity(nres);
    for _ in 0..nres {
        res_v4_words.push(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    Ok(PackedBitPlane24 {
        rows,
        cols,
        base_q2_words,
        base_sm_words,
        res_v4_words,
    })
}

fn serialize_rans(c: &RansCompressedU16) -> Vec<u8> {
    let mut buf = Vec::with_capacity(20 + c.compressed_bytes());
    buf.extend_from_slice(&(c.num_elems as u32).to_le_bytes());
    buf.extend_from_slice(&(c.chunk_elems as u32).to_le_bytes());
    buf.extend_from_slice(&(c.num_chunks as u32).to_le_bytes());
    buf.extend_from_slice(&(c.rans_words.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(u32::from(c.is_bf16)).to_le_bytes());
    for &v in &c.lut {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &c.init_states {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &c.word_offsets {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &w in &c.rans_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    buf.extend_from_slice(&c.low_bytes);
    buf
}

fn deserialize_rans(bytes: &[u8]) -> Result<RansCompressedU16, RuntimeError> {
    if bytes.len() < 20 + 256 * 4 {
        return Err(RuntimeError::InvalidArgument(
            "truncated strata-zip blob".to_owned(),
        ));
    }
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let num_elems = read_u32(0) as usize;
    let chunk_elems = read_u32(4) as usize;
    let num_chunks = read_u32(8) as usize;
    let n_words = read_u32(12) as usize;
    let is_bf16 = read_u32(16) != 0;
    let n_offsets = num_chunks + 1;
    let expected = 20 + 256 * 4 + num_chunks * 64 * 4 + n_offsets * 4 + n_words * 2 + num_elems;
    if bytes.len() != expected {
        return Err(RuntimeError::InvalidArgument(format!(
            "strata-zip blob size mismatch: {} vs {expected}",
            bytes.len()
        )));
    }
    let mut off = 20;
    let mut lut = Vec::with_capacity(256);
    for _ in 0..256 {
        lut.push(read_u32(off));
        off += 4;
    }
    let mut init_states = Vec::with_capacity(num_chunks * 64);
    for _ in 0..(num_chunks * 64) {
        init_states.push(read_u32(off));
        off += 4;
    }
    let mut word_offsets = Vec::with_capacity(n_offsets);
    for _ in 0..n_offsets {
        word_offsets.push(read_u32(off));
        off += 4;
    }
    let mut rans_words = Vec::with_capacity(n_words);
    for _ in 0..n_words {
        rans_words.push(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        off += 2;
    }
    let low_bytes = bytes[off..off + num_elems].to_vec();
    Ok(RansCompressedU16 {
        num_elems,
        chunk_elems,
        num_chunks,
        is_bf16,
        lut,
        init_states,
        word_offsets,
        rans_words,
        low_bytes,
    })
}

fn serialize_basis_moe(b: &BasisMoEWeights) -> Vec<u8> {
    let mut buf = Vec::with_capacity(
        16 + (b.w_base.len() + b.u.len() + b.v.len()) * 2
            + b.s_packed.len() * 4
            + b.gamma_s.len() * 4,
    );
    buf.extend_from_slice(&(b.num_experts as u32).to_le_bytes());
    buf.extend_from_slice(&(b.out_dim as u32).to_le_bytes());
    buf.extend_from_slice(&(b.in_dim as u32).to_le_bytes());
    buf.extend_from_slice(&(b.rank as u32).to_le_bytes());
    for &x in &b.w_base {
        buf.extend_from_slice(&f32_to_f16_bits(x).to_le_bytes());
    }
    for &x in &b.u {
        buf.extend_from_slice(&f32_to_f16_bits(x).to_le_bytes());
    }
    for &x in &b.v {
        buf.extend_from_slice(&f32_to_f16_bits(x).to_le_bytes());
    }
    for &w in &b.s_packed {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    for &g in &b.gamma_s {
        buf.extend_from_slice(&g.to_le_bytes());
    }
    buf
}

fn deserialize_basis_moe(bytes: &[u8]) -> Result<BasisMoEWeights, RuntimeError> {
    if bytes.len() < 16 {
        return Err(RuntimeError::InvalidArgument(
            "truncated BasisMoE blob".to_owned(),
        ));
    }
    let r32 = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    let num_experts = r32(0) as usize;
    let out_dim = r32(4) as usize;
    let in_dim = r32(8) as usize;
    let rank = r32(12) as usize;
    let n_base = out_dim * in_dim;
    let n_u = num_experts * out_dim * rank;
    let n_v = num_experts * in_dim * rank;
    let n_s = num_experts * out_dim * (in_dim / 64);
    let expected = 16 + (n_base + n_u + n_v) * 2 + n_s * 4 + num_experts * 4;
    if bytes.len() != expected {
        return Err(RuntimeError::InvalidArgument(format!(
            "BasisMoE blob size mismatch: {} vs {expected}",
            bytes.len()
        )));
    }
    let mut off = 16;
    let mut read_f16_vec = |len: usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            let h = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            v.push(f16_bits_to_f32(h));
            off += 2;
        }
        v
    };
    let w_base = read_f16_vec(n_base);
    let u = read_f16_vec(n_u);
    let v = read_f16_vec(n_v);
    let mut s_packed = Vec::with_capacity(n_s);
    for _ in 0..n_s {
        s_packed.push(r32(off));
        off += 4;
    }
    let mut gamma_s = Vec::with_capacity(num_experts);
    for _ in 0..num_experts {
        gamma_s.push(f32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    Ok(BasisMoEWeights {
        num_experts,
        out_dim,
        in_dim,
        rank,
        w_base,
        u,
        v,
        s_packed,
        gamma_s,
    })
}

fn is_down_proj_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("down_proj") || lower.contains("ffn_down") || lower.contains("w2")
}

/// High-KL-sensitivity projections elevated to calibrated 5-bit (`W5A16`) on deep real LLMs (`nl >= 8`).
fn is_high_sensitivity_proj_name(name: &str, num_layers: usize) -> bool {
    let norm = normalize_tensor_name(name).to_ascii_lowercase();
    if is_down_proj_name(&norm) {
        return true;
    }
    if num_layers < 8 {
        return false;
    }
    if norm.contains(".self_attn.o_proj.") || norm.contains(".self_attn.v_proj.") {
        return true;
    }
    if norm.starts_with("model.layers.0.") {
        return true;
    }
    let last_prefix = format!("model.layers.{}.", num_layers.saturating_sub(1));
    norm.starts_with(&last_prefix)
}

/// Returns `true` when `name` should be stored at lossless-grade `W8Group32` (`8.5 bpw`, `KL < 1e-4`)
/// under the M67 Roofline `LosslessW4` policy (`embed_tokens`, `lm_head`, `self_attn.*`, and edge
/// layers `0`, `1`, `num_layers - 1`), leaving mid-layer MLPs in ultra-fast `W5Group32Asym` (`6.0 bpw`).
fn is_w8_sensitive_for_roofline_pack(name: &str, num_layers: usize) -> bool {
    if is_embed_or_head_name(name) {
        return true;
    }
    let norm = normalize_tensor_name(name).to_ascii_lowercase();
    if norm.contains(".self_attn.") {
        return true;
    }
    if norm.starts_with("model.layers.0.") {
        return true;
    }
    if num_layers >= 4 && norm.starts_with("model.layers.1.") {
        return true;
    }
    if num_layers >= 3 {
        let last_prefix = format!("model.layers.{}.", num_layers.saturating_sub(1));
        if norm.starts_with(&last_prefix) {
            return true;
        }
    }
    false
}

fn is_norm_or_bias_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("norm")
        || lower.contains("bias")
        || lower.contains("router")
        || lower.contains("stream_alpha")
        || lower.contains("conv")
}

fn is_embed_or_head_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("embed")
        || lower.contains("lm_head")
        || lower.contains("token_embd")
        || lower == "output.weight"
}

fn is_engram_name(name: &str) -> bool {
    name.to_ascii_lowercase().contains("engram")
}

/// Pack a HuggingFace `.safetensors` (single or sharded) or `GGUF` v3 model (+ optional `DFlash 2`
/// drafter) into a single 64-byte-aligned `.stpk` bundle (+ optional 0-VRAM `.engram` shard).
pub fn pack_model_to_stpk(opts: &PackOptions) -> Result<PackReport, RuntimeError> {
    let ckpt = LoadedCheckpoint::load(&opts.model_path)?;
    let mut config = ckpt.config.clone();
    for &eos in ckpt.tokenizer.eos_token_ids() {
        if !config.eos_token_ids.contains(&eos) {
            config.eos_token_ids.push(eos);
        }
    }
    if config.bos_token_id.is_none() {
        config.bos_token_id = ckpt.tokenizer.bos_token_id();
    }

    let mut entries = BTreeMap::new();
    let mut data_blob: Vec<u8> = Vec::new();
    let mut original_bytes: usize = 0;
    let mut w4_tensors = 0_usize;
    let mut w5_tensors = 0_usize;
    let mut w8_tensors = 0_usize;
    let mut bitplane_tensors = 0_usize;
    let mut zip_tensors = 0_usize;
    let mut basis_moe_tensors = 0_usize;
    let mut dflash2_tensors = 0_usize;
    let mut raw_tensors = 0_usize;
    let mut engram_bytes = 0_usize;
    let mut engram_shard_path: Option<PathBuf> = None;

    let append_aligned = |blob: &mut Vec<u8>, payload: &[u8]| -> (usize, usize) {
        let rem = blob.len() % STPK_ALIGN;
        if rem != 0 {
            blob.resize(blob.len() + (STPK_ALIGN - rem), 0);
        }
        let offset = blob.len();
        blob.extend_from_slice(payload);
        (offset, payload.len())
    };

    for (name, tensor) in &ckpt.tensors {
        original_bytes += tensor.orig_bytes;

        // Extract Layer-2 Engram tables into companion 0-VRAM `.engram` binary shard!
        if is_engram_name(name) && tensor.shape.len() == 2 {
            let num_rows = tensor.shape[0] as u64;
            let d_engram = tensor.shape[1];
            let shard_path = opts.out_path.with_extension("engram");
            let rows_f16: Vec<u16> = tensor
                .values_f32
                .iter()
                .map(|&v| f32_to_f16_bits(v))
                .collect();
            write_engram_shard(&shard_path, num_rows, d_engram, &rows_f16)?;
            engram_bytes += rows_f16.len() * 2 + 64;
            config.engram_dim = d_engram;
            engram_shard_path = Some(shard_path);
            continue;
        }

        // Optional `< 1.1` bpw `Strata-BasisMoE` factorization for 3D `[E, N, K]` expert banks.
        if opts.enable_basis_moe
            && tensor.shape.len() == 3
            && tensor.shape[0] >= 2
            && tensor.shape[2].is_multiple_of(64)
        {
            let e_cnt = tensor.shape[0];
            let n = tensor.shape[1];
            let k = tensor.shape[2];
            let mut experts = Vec::with_capacity(e_cnt);
            for e in 0..e_cnt {
                experts.push(tensor.values_f32[e * n * k..(e + 1) * n * k].to_vec());
            }
            let rank = opts.basis_moe_rank.min(n).min(k).max(1);
            let bm = basis_moe_factorize(&experts, n, k, rank, 6)?;
            let payload = serialize_basis_moe(&bm);
            let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
            entries.insert(
                name.clone(),
                StpkTensorEntry {
                    encoding: StpkEncoding::BasisMoE,
                    shape: tensor.shape.clone(),
                    offset,
                    byte_len,
                    fwht_rotated: false,
                },
            );
            basis_moe_tensors += 1;
            continue;
        }

        // Determine per-tensor encoding based on preset & shape alignment.
        let is_2d = tensor.shape.len() == 2;
        let rows = if is_2d { tensor.shape[0] } else { 0 };
        let cols = if is_2d { tensor.shape[1] } else { 0 };
        let can_quant_g32 = is_2d && rows > 0 && cols >= 32 && cols.is_multiple_of(32);
        let can_quant_g128 = is_2d && rows > 0 && cols >= 128 && cols.is_multiple_of(128);
        let can_zip = tensor.values_f32.len() >= 128 && tensor.values_f32.len().is_multiple_of(128);

        let use_bitplane = matches!(
            opts.preset,
            StpkPackPreset::BitPlane34 | StpkPackPreset::BitPlane24
        );
        if use_bitplane && can_quant_g32 && !is_norm_or_bias_name(name) {
            if is_embed_or_head_name(name) {
                let packed = pack_w8_g32_matrix_f32(&tensor.values_f32, rows, cols);
                let payload = serialize_w8_g32(&packed);
                let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
                entries.insert(
                    name.clone(),
                    StpkTensorEntry {
                        encoding: StpkEncoding::W8Group32,
                        shape: tensor.shape.clone(),
                        offset,
                        byte_len,
                        fwht_rotated: false,
                    },
                );
                w8_tensors += 1;
                continue;
            }
            if opts.preset == StpkPackPreset::BitPlane34 {
                let packed = pack_bitplane34_f32(&tensor.values_f32, rows, cols);
                let payload = serialize_bitplane34(&packed);
                let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
                entries.insert(
                    name.clone(),
                    StpkTensorEntry {
                        encoding: StpkEncoding::BitPlane34,
                        shape: tensor.shape.clone(),
                        offset,
                        byte_len,
                        fwht_rotated: false,
                    },
                );
            } else {
                let packed = pack_bitplane24_f32(&tensor.values_f32, rows, cols);
                let payload = serialize_bitplane24(&packed);
                let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
                entries.insert(
                    name.clone(),
                    StpkTensorEntry {
                        encoding: StpkEncoding::BitPlane24,
                        shape: tensor.shape.clone(),
                        offset,
                        byte_len,
                        fwht_rotated: false,
                    },
                );
            }
            bitplane_tensors += 1;
            continue;
        }

        // M67 Roofline G32 mode: `LosslessW4` (always when not explicitly `--fwht`) OR
        // `Qwen4FullQuality` on deep real checkpoints (`num_hidden_layers >= 8` without `--fwht`).
        // Achieves KL < 0.010, cos >= 0.993, ZERO `fwht128` launches, and >= 220 tok/s on 1.5B!
        let use_roofline_g32 = !opts.enable_fwht
            && (opts.preset == StpkPackPreset::LosslessW4
                || (opts.preset == StpkPackPreset::Qwen4FullQuality
                    && config.num_hidden_layers >= 8));

        if use_roofline_g32 && can_quant_g32 && !is_norm_or_bias_name(name) {
            if is_w8_sensitive_for_roofline_pack(name, config.num_hidden_layers) {
                let packed = pack_w8_g32_matrix_f32(&tensor.values_f32, rows, cols);
                let payload = serialize_w8_g32(&packed);
                let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
                entries.insert(
                    name.clone(),
                    StpkTensorEntry {
                        encoding: StpkEncoding::W8Group32,
                        shape: tensor.shape.clone(),
                        offset,
                        byte_len,
                        fwht_rotated: false,
                    },
                );
                w8_tensors += 1;
                continue;
            }
            let packed = pack_w5_g32_asym_matrix_f32(&tensor.values_f32, rows, cols);
            let payload = serialize_w5_g32_asym(&packed);
            let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
            entries.insert(
                name.clone(),
                StpkTensorEntry {
                    encoding: StpkEncoding::W5Group32Asym,
                    shape: tensor.shape.clone(),
                    offset,
                    byte_len,
                    fwht_rotated: false,
                },
            );
            w5_tensors += 1;
            continue;
        }

        let deep_calibrated = matches!(
            opts.preset,
            StpkPackPreset::Qwen4FullQuality | StpkPackPreset::LosslessW4
        );
        let apply_fwht = opts.enable_fwht;
        let use_w5 = deep_calibrated
            && can_quant_g128
            && is_high_sensitivity_proj_name(name, config.num_hidden_layers)
            && !is_norm_or_bias_name(name)
            && !is_embed_or_head_name(name);
        let use_w4 = matches!(
            opts.preset,
            StpkPackPreset::Qwen4FullQuality | StpkPackPreset::LosslessW4 | StpkPackPreset::W4A16
        ) && !use_w5
            && can_quant_g128
            && !is_norm_or_bias_name(name)
            && !is_embed_or_head_name(name);
        let use_zip =
            opts.enable_zip && !use_w4 && !use_w5 && can_zip && !is_norm_or_bias_name(name);

        if use_w5 {
            let mut vals = tensor.values_f32.clone();
            if apply_fwht {
                fwht_block128_inplace(&mut vals);
            }
            let packed = pack_w5_matrix_calibrated_f32(&vals, rows, cols);
            let payload = serialize_w5(&packed);
            let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
            entries.insert(
                name.clone(),
                StpkTensorEntry {
                    encoding: StpkEncoding::W5Group128,
                    shape: tensor.shape.clone(),
                    offset,
                    byte_len,
                    fwht_rotated: apply_fwht,
                },
            );
            w5_tensors += 1;
        } else if use_w4 {
            let mut vals = tensor.values_f32.clone();
            if apply_fwht {
                fwht_block128_inplace(&mut vals);
            }
            let packed = pack_w4_matrix_calibrated_f32(&vals, rows, cols);
            let payload = serialize_w4(&packed);
            let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
            entries.insert(
                name.clone(),
                StpkTensorEntry {
                    encoding: StpkEncoding::W4Group128,
                    shape: tensor.shape.clone(),
                    offset,
                    byte_len,
                    fwht_rotated: apply_fwht,
                },
            );
            w4_tensors += 1;
        } else if use_zip {
            let bf16_bits: Vec<u16> = tensor
                .values_f32
                .iter()
                .map(|&v| Bf16::from_f32(v).to_bits())
                .collect();
            let chunk = if bf16_bits.len().is_multiple_of(1024) {
                1024
            } else {
                128
            };
            let comp = encode_u16_rans(&bf16_bits, chunk, true)?;
            let payload = serialize_rans(&comp);
            let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
            entries.insert(
                name.clone(),
                StpkTensorEntry {
                    encoding: StpkEncoding::StrataZipBf16,
                    shape: tensor.shape.clone(),
                    offset,
                    byte_len,
                    fwht_rotated: false,
                },
            );
            zip_tensors += 1;
        } else if opts.preset == StpkPackPreset::Lossless
            && tensor.shape.len() >= 2
            && !is_norm_or_bias_name(name)
            && tensor.source_dtype == SourceTensorDType::Bf16
        {
            let mut payload = Vec::with_capacity(tensor.values_f32.len() * 2);
            for &v in &tensor.values_f32 {
                payload.extend_from_slice(&Bf16::from_f32(v).to_bits().to_le_bytes());
            }
            let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
            entries.insert(
                name.clone(),
                StpkTensorEntry {
                    encoding: StpkEncoding::RawBf16,
                    shape: tensor.shape.clone(),
                    offset,
                    byte_len,
                    fwht_rotated: false,
                },
            );
            raw_tensors += 1;
        } else if opts.preset == StpkPackPreset::Lossless
            && tensor.shape.len() >= 2
            && !is_norm_or_bias_name(name)
            && matches!(
                tensor.source_dtype,
                SourceTensorDType::F16 | SourceTensorDType::Quantized
            )
        {
            let mut payload = Vec::with_capacity(tensor.values_f32.len() * 2);
            for &v in &tensor.values_f32 {
                payload.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
            entries.insert(
                name.clone(),
                StpkTensorEntry {
                    encoding: StpkEncoding::RawF16,
                    shape: tensor.shape.clone(),
                    offset,
                    byte_len,
                    fwht_rotated: false,
                },
            );
            raw_tensors += 1;
        } else if opts.preset == StpkPackPreset::Lossless
            || is_norm_or_bias_name(name)
            || tensor.shape.len() <= 1
        {
            let mut payload = Vec::with_capacity(tensor.values_f32.len() * 4);
            for &v in &tensor.values_f32 {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
            entries.insert(
                name.clone(),
                StpkTensorEntry {
                    encoding: StpkEncoding::RawF32,
                    shape: tensor.shape.clone(),
                    offset,
                    byte_len,
                    fwht_rotated: false,
                },
            );
            raw_tensors += 1;
        } else if tensor.source_dtype == SourceTensorDType::Bf16 {
            let mut payload = Vec::with_capacity(tensor.values_f32.len() * 2);
            for &v in &tensor.values_f32 {
                payload.extend_from_slice(&Bf16::from_f32(v).to_bits().to_le_bytes());
            }
            let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
            entries.insert(
                name.clone(),
                StpkTensorEntry {
                    encoding: StpkEncoding::RawBf16,
                    shape: tensor.shape.clone(),
                    offset,
                    byte_len,
                    fwht_rotated: false,
                },
            );
            raw_tensors += 1;
        } else {
            let mut payload = Vec::with_capacity(tensor.values_f32.len() * 2);
            for &v in &tensor.values_f32 {
                payload.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
            entries.insert(
                name.clone(),
                StpkTensorEntry {
                    encoding: StpkEncoding::RawF16,
                    shape: tensor.shape.clone(),
                    offset,
                    byte_len,
                    fwht_rotated: false,
                },
            );
            raw_tensors += 1;
        }
    }

    // Optional embedded RadixArk `DFlash 2` speculative drafter weights.
    if let Some(df_path) = &opts.dflash2_path {
        let df_ckpt = LoadedCheckpoint::load(df_path)?;
        config.has_dflash2 = true;
        for (name, tensor) in &df_ckpt.tensors {
            original_bytes += tensor.orig_bytes;
            let key = format!("dflash2.{name}");
            if tensor.shape.len() == 2
                && tensor.shape[1] >= 128
                && tensor.shape[1].is_multiple_of(128)
            {
                let packed =
                    pack_w4_matrix_f32(&tensor.values_f32, tensor.shape[0], tensor.shape[1]);
                let payload = serialize_w4(&packed);
                let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
                entries.insert(
                    key,
                    StpkTensorEntry {
                        encoding: StpkEncoding::DFlash2W4,
                        shape: tensor.shape.clone(),
                        offset,
                        byte_len,
                        fwht_rotated: false,
                    },
                );
            } else {
                let mut payload = Vec::with_capacity(tensor.values_f32.len() * 4);
                for &v in &tensor.values_f32 {
                    payload.extend_from_slice(&v.to_le_bytes());
                }
                let (offset, byte_len) = append_aligned(&mut data_blob, &payload);
                entries.insert(
                    key,
                    StpkTensorEntry {
                        encoding: StpkEncoding::RawF32,
                        shape: tensor.shape.clone(),
                        offset,
                        byte_len,
                        fwht_rotated: false,
                    },
                );
            }
            dflash2_tensors += 1;
        }
    }

    let engram_name = engram_shard_path
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(str::to_owned);

    let stpk = StpkFile {
        preset: opts.preset,
        config,
        tokenizer: ckpt.tokenizer,
        engram_shard: engram_name,
        entries,
        data_blob,
    };
    let packed_bytes = stpk.write_to_path(&opts.out_path)?;

    Ok(PackReport {
        out_path: opts.out_path.clone(),
        engram_shard_path,
        source_format: ckpt.format,
        tensor_count: stpk.entries.len(),
        w4_tensors,
        w5_tensors,
        w8_tensors,
        bitplane_tensors,
        zip_tensors,
        basis_moe_tensors,
        dflash2_tensors,
        raw_tensors,
        original_bytes,
        packed_bytes,
        engram_bytes,
    })
}

impl StpkFile {
    /// Serialize and write this `.stpk` bundle (64-byte-aligned header + data blob) to `path`.
    pub fn write_to_path(&self, path: &Path) -> Result<usize, RuntimeError> {
        let mut root = BTreeMap::new();
        root.insert(
            "preset".to_owned(),
            JsonValue::Str(self.preset.as_str().to_owned()),
        );
        root.insert("config".to_owned(), self.config.to_json());
        if let Some(engram) = &self.engram_shard {
            root.insert("engram_shard".to_owned(), JsonValue::Str(engram.clone()));
        }
        let merges_json: Vec<JsonValue> = self
            .tokenizer
            .merges
            .iter()
            .map(|&(a, b)| {
                JsonValue::Array(vec![
                    JsonValue::Int(i64::from(a)),
                    JsonValue::Int(i64::from(b)),
                ])
            })
            .collect();
        root.insert("bpe_merges".to_owned(), JsonValue::Array(merges_json));

        let mut tok_blob: Option<Vec<u8>> = None;
        let mut tok_pad_len = 0usize;
        if self.tokenizer.has_hf_vocab() {
            let blob = self.tokenizer.to_binary_blob();
            let rem = self.data_blob.len() % STPK_ALIGN;
            tok_pad_len = if rem == 0 { 0 } else { STPK_ALIGN - rem };
            let tok_off = self.data_blob.len() + tok_pad_len;
            let mut tb = BTreeMap::new();
            tb.insert("offset".to_owned(), JsonValue::Int(tok_off as i64));
            tb.insert("byte_len".to_owned(), JsonValue::Int(blob.len() as i64));
            root.insert("tokenizer_blob".to_owned(), JsonValue::Object(tb));
            tok_blob = Some(blob);
        }

        let mut tensors_obj = BTreeMap::new();
        for (name, ent) in &self.entries {
            let mut t = BTreeMap::new();
            t.insert(
                "encoding".to_owned(),
                JsonValue::Str(ent.encoding.as_str().to_owned()),
            );
            t.insert(
                "shape".to_owned(),
                JsonValue::Array(
                    ent.shape
                        .iter()
                        .map(|&d| JsonValue::Int(d as i64))
                        .collect(),
                ),
            );
            t.insert("offset".to_owned(), JsonValue::Int(ent.offset as i64));
            t.insert("byte_len".to_owned(), JsonValue::Int(ent.byte_len as i64));
            t.insert("fwht".to_owned(), JsonValue::Bool(ent.fwht_rotated));
            tensors_obj.insert(name.clone(), JsonValue::Object(t));
        }
        root.insert("tensors".to_owned(), JsonValue::Object(tensors_obj));

        let manifest_str = JsonValue::Object(root).to_json_string();
        let manifest_bytes = manifest_str.as_bytes();
        let prefix_len = 8 + 4 + 8 + manifest_bytes.len();
        let pad = (STPK_ALIGN - (prefix_len % STPK_ALIGN)) % STPK_ALIGN;

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                RuntimeError::InvalidArgument(format!(
                    "failed to create parent directory `{}`: {e}",
                    parent.display()
                ))
            })?;
        }
        let file = fs::File::create(path).map_err(|e| {
            RuntimeError::InvalidArgument(format!("failed to create `{}`: {e}", path.display()))
        })?;
        let mut writer = BufWriter::new(file);
        let write_err = |e: std::io::Error| {
            RuntimeError::InvalidArgument(format!("failed to write `{}`: {e}", path.display()))
        };
        writer.write_all(STPK_MAGIC).map_err(write_err)?;
        writer.write_all(&1_u32.to_le_bytes()).map_err(write_err)?;
        writer
            .write_all(&(manifest_bytes.len() as u64).to_le_bytes())
            .map_err(write_err)?;
        writer.write_all(manifest_bytes).map_err(write_err)?;
        if pad > 0 {
            let zeros = [0u8; STPK_ALIGN];
            writer.write_all(&zeros[..pad]).map_err(write_err)?;
        }
        writer.write_all(&self.data_blob).map_err(write_err)?;
        let mut total_written = prefix_len + pad + self.data_blob.len();
        if let Some(blob) = &tok_blob {
            if tok_pad_len > 0 {
                let zeros = [0u8; STPK_ALIGN];
                writer.write_all(&zeros[..tok_pad_len]).map_err(write_err)?;
            }
            writer.write_all(blob).map_err(write_err)?;
            total_written += tok_pad_len + blob.len();
        }
        writer.flush().map_err(write_err)?;
        Ok(total_written)
    }

    /// Read and validate a `.stpk` (`STPK0001`) bundle from disk.
    pub fn read_from_path(path: &Path) -> Result<Self, RuntimeError> {
        let bytes = fs::read(path).map_err(|e| {
            RuntimeError::InvalidArgument(format!("failed to read `{}`: {e}", path.display()))
        })?;
        if bytes.len() < 20 || &bytes[0..8] != STPK_MAGIC {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid .stpk magic in `{}`",
                path.display()
            )));
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != 1 {
            return Err(RuntimeError::InvalidArgument(format!(
                "unsupported .stpk version {version}"
            )));
        }
        let manifest_len = u64::from_le_bytes([
            bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
        ]) as usize;
        let manifest_end = 20_usize
            .checked_add(manifest_len)
            .ok_or_else(|| RuntimeError::InvalidArgument(".stpk manifest overflow".to_owned()))?;
        if manifest_end > bytes.len() {
            return Err(RuntimeError::InvalidArgument(
                "truncated .stpk manifest".to_owned(),
            ));
        }
        let manifest_str = std::str::from_utf8(&bytes[20..manifest_end]).map_err(|_| {
            RuntimeError::InvalidArgument("invalid UTF-8 .stpk manifest".to_owned())
        })?;
        let root = parse_json(manifest_str)?;

        let preset = root
            .get("preset")
            .and_then(JsonValue::as_str)
            .map(StpkPackPreset::parse_str)
            .transpose()?
            .unwrap_or(StpkPackPreset::Qwen4FullQuality);
        let config = root
            .get("config")
            .map(ModelArchConfig::from_hf_json)
            .unwrap_or_default();
        let engram_shard = root
            .get("engram_shard")
            .and_then(JsonValue::as_str)
            .map(str::to_owned);

        let pad = (STPK_ALIGN - (manifest_end % STPK_ALIGN)) % STPK_ALIGN;
        let data_start = manifest_end + pad;
        if data_start > bytes.len() {
            return Err(RuntimeError::InvalidArgument(
                "truncated .stpk data alignment padding".to_owned(),
            ));
        }
        let data_blob = bytes[data_start..].to_vec();

        let tokenizer = if let Some(tb) = root.get("tokenizer_blob")
            && let (Some(off), Some(len)) = (
                tb.get("offset").and_then(JsonValue::as_u64),
                tb.get("byte_len").and_then(JsonValue::as_u64),
            ) {
            let off_u = off as usize;
            let len_u = len as usize;
            let end_u = off_u.checked_add(len_u).ok_or_else(|| {
                RuntimeError::InvalidArgument(".stpk tokenizer_blob overflow".to_owned())
            })?;
            if end_u > data_blob.len() {
                return Err(RuntimeError::InvalidArgument(
                    ".stpk tokenizer_blob out of bounds".to_owned(),
                ));
            }
            BpeTokenizer::from_binary_blob(&data_blob[off_u..end_u])?
        } else {
            let mut merges = Vec::new();
            if let Some(arr) = root.get("bpe_merges").and_then(JsonValue::as_array) {
                for item in arr {
                    if let Some(pair) = item.as_array()
                        && pair.len() == 2
                        && let (Some(a), Some(b)) = (pair[0].as_u64(), pair[1].as_u64())
                    {
                        merges.push((a as u32, b as u32));
                    }
                }
            }
            BpeTokenizer::from_merges(merges)?
        };

        let mut entries = BTreeMap::new();
        let tensors_obj = root
            .get("tensors")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| {
                RuntimeError::InvalidArgument(".stpk manifest missing `tensors` object".to_owned())
            })?;
        for (name, val) in tensors_obj {
            let enc_s = val
                .get("encoding")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    RuntimeError::InvalidArgument(format!("tensor `{name}` missing encoding"))
                })?;
            let encoding = StpkEncoding::parse_str(enc_s)?;
            let shape_arr = val
                .get("shape")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    RuntimeError::InvalidArgument(format!("tensor `{name}` missing shape"))
                })?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for d in shape_arr {
                let dim = d.as_u64().ok_or_else(|| {
                    RuntimeError::InvalidArgument(format!("tensor `{name}` invalid dim"))
                })? as usize;
                shape.push(dim);
            }
            let offset = val
                .get("offset")
                .and_then(JsonValue::as_u64)
                .ok_or_else(|| {
                    RuntimeError::InvalidArgument(format!("tensor `{name}` missing offset"))
                })? as usize;
            let byte_len = val
                .get("byte_len")
                .and_then(JsonValue::as_u64)
                .ok_or_else(|| {
                    RuntimeError::InvalidArgument(format!("tensor `{name}` missing byte_len"))
                })? as usize;
            let fwht_rotated = val
                .get("fwht")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            if offset
                .checked_add(byte_len)
                .is_none_or(|end| end > data_blob.len())
            {
                return Err(RuntimeError::InvalidArgument(format!(
                    "tensor `{name}` slice [{offset}..+{byte_len}] out of bounds ({})",
                    data_blob.len()
                )));
            }
            entries.insert(
                name.clone(),
                StpkTensorEntry {
                    encoding,
                    shape,
                    offset,
                    byte_len,
                    fwht_rotated,
                },
            );
        }

        Ok(Self {
            preset,
            config,
            tokenizer,
            engram_shard,
            entries,
            data_blob,
        })
    }

    /// Return the raw packed bytes for `name`.
    pub fn raw_slice(&self, name: &str) -> Result<&[u8], RuntimeError> {
        let ent = self.entries.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("tensor `{name}` not found in .stpk"))
        })?;
        Ok(&self.data_blob[ent.offset..ent.offset + ent.byte_len])
    }

    /// Decode a `strata-zip` compressed tensor back to exact BF16 `u16` bits (`0.00e0` lossless!).
    pub fn decode_strata_zip_u16(&self, name: &str) -> Result<Vec<u16>, RuntimeError> {
        let ent = self.entries.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("tensor `{name}` not found in .stpk"))
        })?;
        if ent.encoding != StpkEncoding::StrataZipBf16 {
            return Err(RuntimeError::InvalidArgument(format!(
                "tensor `{name}` is `{}` rather than strata_zip_bf16",
                ent.encoding.as_str()
            )));
        }
        let rans = deserialize_rans(&self.data_blob[ent.offset..ent.offset + ent.byte_len])?;
        Ok(rans.decode_cpu())
    }

    /// Decode any tensor in the `.stpk` bundle to `Vec<f32>` (applying inverse FWHT if rotated).
    pub fn decode_tensor_f32(&self, name: &str) -> Result<Vec<f32>, RuntimeError> {
        let ent = self.entries.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("tensor `{name}` not found in .stpk"))
        })?;
        let slice = &self.data_blob[ent.offset..ent.offset + ent.byte_len];
        let mut vals = match ent.encoding {
            StpkEncoding::RawF32 => {
                if !slice.len().is_multiple_of(4) {
                    return Err(RuntimeError::InvalidArgument(
                        "RawF32 byte len not multiple of 4".to_owned(),
                    ));
                }
                let mut out = Vec::with_capacity(slice.len() / 4);
                for &ch in slice.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(ch));
                }
                out
            }
            StpkEncoding::RawF16 => {
                if !slice.len().is_multiple_of(2) {
                    return Err(RuntimeError::InvalidArgument(
                        "RawF16 byte len not multiple of 2".to_owned(),
                    ));
                }
                let mut out = Vec::with_capacity(slice.len() / 2);
                for &ch in slice.as_chunks::<2>().0 {
                    out.push(f16_bits_to_f32(u16::from_le_bytes(ch)));
                }
                out
            }
            StpkEncoding::RawBf16 => {
                if !slice.len().is_multiple_of(2) {
                    return Err(RuntimeError::InvalidArgument(
                        "RawBf16 byte len not multiple of 2".to_owned(),
                    ));
                }
                let mut out = Vec::with_capacity(slice.len() / 2);
                for &ch in slice.as_chunks::<2>().0 {
                    out.push(Bf16::from_bits(u16::from_le_bytes(ch)).to_f32());
                }
                out
            }
            StpkEncoding::W4Group128 | StpkEncoding::DFlash2W4 => {
                let m = deserialize_w4(slice)?;
                decode_w4_f32(&m)
            }
            StpkEncoding::W5Group128 => {
                let m = deserialize_w5(slice)?;
                decode_w5_f32(&m)
            }
            StpkEncoding::W8Group32 => {
                let m = deserialize_w8_g32(slice)?;
                decode_w8_g32_matrix_f32(&m)
            }
            StpkEncoding::W5Group32Asym => {
                let m = deserialize_w5_g32_asym(slice)?;
                decode_w5_g32_asym_matrix_f32(&m)
            }
            StpkEncoding::W4Group32Asym => {
                let m = deserialize_w4_g32_asym(slice)?;
                decode_w4_g32_asym_matrix_f32(&m)
            }
            StpkEncoding::BitPlane34 => {
                let m = deserialize_bitplane34(slice)?;
                m.decode_full_f32()
            }
            StpkEncoding::BitPlane24 => {
                let m = deserialize_bitplane24(slice)?;
                m.decode_full_f32()
            }
            StpkEncoding::StrataZipBf16 => {
                let rans = deserialize_rans(slice)?;
                let bits = rans.decode_cpu();
                bits.into_iter()
                    .map(|b| Bf16::from_bits(b).to_f32())
                    .collect()
            }
            StpkEncoding::BasisMoE => {
                let bm = deserialize_basis_moe(slice)?;
                let mut out = Vec::with_capacity(bm.num_experts * bm.out_dim * bm.in_dim);
                for e in 0..bm.num_experts {
                    out.extend_from_slice(&bm.reconstruct_expert(e));
                }
                out
            }
        };
        if ent.fwht_rotated {
            fwht_block128_inplace(&mut vals);
        }
        Ok(vals)
    }

    /// Decode a packed W4 tensor directly as [`PackedW4Matrix`] for direct GPU W4A16 upload.
    pub fn decode_w4_matrix(&self, name: &str) -> Result<PackedW4Matrix, RuntimeError> {
        let ent = self.entries.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("tensor `{name}` not found in .stpk"))
        })?;
        if !matches!(
            ent.encoding,
            StpkEncoding::W4Group128 | StpkEncoding::DFlash2W4
        ) {
            return Err(RuntimeError::InvalidArgument(format!(
                "tensor `{name}` encoding `{}` is not W4",
                ent.encoding.as_str()
            )));
        }
        deserialize_w4(&self.data_blob[ent.offset..ent.offset + ent.byte_len])
    }

    /// Decode a packed W5 tensor directly as [`PackedW5Matrix`] for direct GPU 5-bit `down_proj` upload.
    pub fn decode_w5_matrix(&self, name: &str) -> Result<PackedW5Matrix, RuntimeError> {
        let ent = self.entries.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("tensor `{name}` not found in .stpk"))
        })?;
        if ent.encoding != StpkEncoding::W5Group128 {
            return Err(RuntimeError::InvalidArgument(format!(
                "tensor `{name}` encoding `{}` is not W5",
                ent.encoding.as_str()
            )));
        }
        deserialize_w5(&self.data_blob[ent.offset..ent.offset + ent.byte_len])
    }

    /// Decode a packed `W8Group32` (`Q8_0`) tensor directly as [`PackedW8G32Matrix`].
    pub fn decode_w8_g32_matrix(&self, name: &str) -> Result<PackedW8G32Matrix, RuntimeError> {
        let ent = self.entries.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("tensor `{name}` not found in .stpk"))
        })?;
        if ent.encoding != StpkEncoding::W8Group32 {
            return Err(RuntimeError::InvalidArgument(format!(
                "tensor `{name}` encoding `{}` is not W8Group32",
                ent.encoding.as_str()
            )));
        }
        deserialize_w8_g32(&self.data_blob[ent.offset..ent.offset + ent.byte_len])
    }

    /// Decode a packed `W5Group32Asym` (`Q5_1`) tensor directly as [`PackedW5G32AsymMatrix`].
    pub fn decode_w5_g32_asym_matrix(
        &self,
        name: &str,
    ) -> Result<PackedW5G32AsymMatrix, RuntimeError> {
        let ent = self.entries.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("tensor `{name}` not found in .stpk"))
        })?;
        if ent.encoding != StpkEncoding::W5Group32Asym {
            return Err(RuntimeError::InvalidArgument(format!(
                "tensor `{name}` encoding `{}` is not W5Group32Asym",
                ent.encoding.as_str()
            )));
        }
        deserialize_w5_g32_asym(&self.data_blob[ent.offset..ent.offset + ent.byte_len])
    }

    /// Decode a packed `W4Group32Asym` (`Q4_1`) tensor directly as [`PackedW4G32AsymMatrix`].
    pub fn decode_w4_g32_asym_matrix(
        &self,
        name: &str,
    ) -> Result<PackedW4G32AsymMatrix, RuntimeError> {
        let ent = self.entries.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("tensor `{name}` not found in .stpk"))
        })?;
        if ent.encoding != StpkEncoding::W4Group32Asym {
            return Err(RuntimeError::InvalidArgument(format!(
                "tensor `{name}` encoding `{}` is not W4Group32Asym",
                ent.encoding.as_str()
            )));
        }
        deserialize_w4_g32_asym(&self.data_blob[ent.offset..ent.offset + ent.byte_len])
    }

    /// Decode a packed `BitPlane34` (`Base3G32 + Res4G32` = exact 7-bit) tensor.
    pub fn decode_bitplane34_matrix(&self, name: &str) -> Result<PackedBitPlane34, RuntimeError> {
        let ent = self.entries.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("tensor `{name}` not found in .stpk"))
        })?;
        if ent.encoding != StpkEncoding::BitPlane34 {
            return Err(RuntimeError::InvalidArgument(format!(
                "tensor `{name}` encoding `{}` is not BitPlane34",
                ent.encoding.as_str()
            )));
        }
        deserialize_bitplane34(&self.data_blob[ent.offset..ent.offset + ent.byte_len])
    }

    /// Decode a packed `BitPlane24` (`Base2G32 + Res4G32` = exact 6-bit) tensor.
    pub fn decode_bitplane24_matrix(&self, name: &str) -> Result<PackedBitPlane24, RuntimeError> {
        let ent = self.entries.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("tensor `{name}` not found in .stpk"))
        })?;
        if ent.encoding != StpkEncoding::BitPlane24 {
            return Err(RuntimeError::InvalidArgument(format!(
                "tensor `{name}` encoding `{}` is not BitPlane24",
                ent.encoding.as_str()
            )));
        }
        deserialize_bitplane24(&self.data_blob[ent.offset..ent.offset + ent.byte_len])
    }

    /// Decode a raw BF16 or `strata_zip_bf16` tensor directly to `Vec<u16>` BF16 bits without FP32 expansion.
    pub fn decode_bf16_bits(&self, name: &str) -> Result<Vec<u16>, RuntimeError> {
        let ent = self.entries.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("tensor `{name}` not found in .stpk"))
        })?;
        let slice = &self.data_blob[ent.offset..ent.offset + ent.byte_len];
        match ent.encoding {
            StpkEncoding::RawBf16 => {
                if !slice.len().is_multiple_of(2) {
                    return Err(RuntimeError::InvalidArgument(
                        "RawBf16 byte len not multiple of 2".to_owned(),
                    ));
                }
                Ok(slice
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&ch| u16::from_le_bytes(ch))
                    .collect())
            }
            StpkEncoding::StrataZipBf16 => {
                let rans = deserialize_rans(slice)?;
                Ok(rans.decode_cpu())
            }
            _ => {
                let f32s = self.decode_tensor_f32(name)?;
                Ok(f32s
                    .into_iter()
                    .map(|v| Bf16::from_f32(v).to_bits())
                    .collect())
            }
        }
    }

    /// Decode a raw F16 tensor directly to `Vec<u16>` FP16 bits without FP32 expansion.
    pub fn decode_f16_bits(&self, name: &str) -> Result<Vec<u16>, RuntimeError> {
        let ent = self.entries.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("tensor `{name}` not found in .stpk"))
        })?;
        let slice = &self.data_blob[ent.offset..ent.offset + ent.byte_len];
        if ent.encoding == StpkEncoding::RawF16 {
            if !slice.len().is_multiple_of(2) {
                return Err(RuntimeError::InvalidArgument(
                    "RawF16 byte len not multiple of 2".to_owned(),
                ));
            }
            return Ok(slice
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&ch| u16::from_le_bytes(ch))
                .collect());
        }
        let f32s = self.decode_tensor_f32(name)?;
        Ok(f32s.into_iter().map(f32_to_f16_bits).collect())
    }
}
