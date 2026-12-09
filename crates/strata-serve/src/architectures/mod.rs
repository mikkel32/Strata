//! Milestone 56 — Universal 5-Family Model Architecture Registry (`#![forbid(unsafe_code)]`).
//!
//! Auto-detects `model_type` from HuggingFace `config.json` or `GGUF` `general.architecture`
//! and dispatches cleanly with zero Python glue across all 5 frontier open-weight families:
//! 1. [`deepseek_mla`]: DeepSeek-V3 / V4 (Multi-Head Latent Attention `c_KV` + decoupled RoPE `k_R`,
//!    fine-grained MoE with sigmoid routing + bias load-balancing + shared experts).
//! 2. [`llama`]: Llama-3 / Llama-4 / Mistral (GQA, RoPE, optional QK-Norm, SwiGLU dense & MoE).
//! 3. [`qwen_family`]: Qwen2.5 / Qwen3 / Qwen4 (Dense GQA, Qwen3 MoE, Qwen4 Hybrid DeltaNet + QSA).
//! 4. [`gemma`]: Gemma-3 / Gemma-4 (Alternating local sliding-window + global attention, fused
//!    attention & final-logit soft-capping `cap * tanh(x / cap)`, RMSNorm `+1` offset, QK-Norm, GeGLU).
//! 5. [`mamba2`]: Mamba-2 / Jamba SSD (Multi-head State-Space Duality causal Conv1D + structured
//!    recurrence + exact `0.00e0` bitwise state snapshot & rollback!).

pub mod deepseek_mla;
pub mod gemma;
pub mod genesis;
pub mod llama;
pub mod mamba2;
pub mod qwen_family;

use std::collections::BTreeMap;

use strata_runtime::RuntimeError;
use strata_runtime::model_loader::{ModelArchConfig, StpkFile, normalize_tensor_name};

/// Exhaustive 6-family model architecture discriminant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelFamily {
    DeepSeekMla,
    Llama,
    QwenFamily,
    Gemma,
    Mamba2,
    Genesis1,
}

impl ModelFamily {
    /// Auto-detect [`ModelFamily`] from `config.model_type` (HuggingFace or GGUF `general.architecture`).
    #[must_use]
    pub fn detect(cfg: &ModelArchConfig) -> Self {
        let mt = cfg.model_type.to_ascii_lowercase();
        if mt.contains("genesis") {
            Self::Genesis1
        } else if mt.contains("deepseek") || cfg.kv_lora_rank > 0 {
            Self::DeepSeekMla
        } else if mt.contains("gemma") {
            Self::Gemma
        } else if mt.contains("mamba") || mt.contains("jamba") || cfg.ssm_state_size > 0 {
            Self::Mamba2
        } else if mt.contains("llama") || mt.contains("mistral") || mt.contains("mixtral") {
            Self::Llama
        } else {
            Self::QwenFamily
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeepSeekMla => "deepseek_mla",
            Self::Llama => "llama",
            Self::QwenFamily => "qwen_family",
            Self::Gemma => "gemma",
            Self::Mamba2 => "mamba2",
            Self::Genesis1 => "genesis1",
        }
    }
}

/// Architecture-agnostic per-request recurrent & KV execution state supporting exact `0.00e0`
/// bitwise snapshot & speculative rollback across ALL 5 model families!
#[derive(Debug, Clone)]
pub struct FamilyState {
    pub hidden: Vec<f32>,
    pub normed: Vec<f32>,
    pub logits: Vec<f32>,
    /// Per-layer KV caches (or MLA compressed latent `[seq, kv_lora_rank + qk_rope_head_dim]`!).
    pub kv_k: Vec<Vec<f32>>,
    pub kv_v: Vec<Vec<f32>>,
    /// Per-layer recurrent state (DeltaNet or Mamba-2 SSD state `[H, D_h, N_state]`).
    pub ssm_state: Vec<Vec<f32>>,
    /// Per-layer causal Conv1D ring state.
    pub conv_state: Vec<Vec<f32>>,
    pub seq_len: usize,
    /// `GENESIS-3` strictly causal 4-token context ring for 0-VRAM episodic recall.
    pub episodic_ctx: [u32; 4],
    /// `GENESIS-3` 0-VRAM Host-RAM zero-decay session episodic index (`STGP0002`).
    pub episodic_ngrams: BTreeMap<u64, Vec<(u32, u16)>>,
}

impl FamilyState {
    #[must_use]
    pub fn new(n_layers: usize, d_model: usize, vocab_size: usize) -> Self {
        Self {
            hidden: vec![0.0_f32; d_model],
            normed: vec![0.0_f32; d_model],
            logits: vec![0.0_f32; vocab_size],
            kv_k: (0..n_layers).map(|_| Vec::new()).collect(),
            kv_v: (0..n_layers).map(|_| Vec::new()).collect(),
            ssm_state: (0..n_layers).map(|_| Vec::new()).collect(),
            conv_state: (0..n_layers).map(|_| Vec::new()).collect(),
            seq_len: 0,
            episodic_ctx: [0; 4],
            episodic_ngrams: BTreeMap::new(),
        }
    }

    pub fn reset(&mut self) {
        self.hidden.fill(0.0);
        self.normed.fill(0.0);
        self.logits.fill(0.0);
        for v in &mut self.kv_k {
            v.clear();
        }
        for v in &mut self.kv_v {
            v.clear();
        }
        for v in &mut self.ssm_state {
            v.fill(0.0);
        }
        for v in &mut self.conv_state {
            v.fill(0.0);
        }
        self.seq_len = 0;
        self.episodic_ctx = [0; 4];
        self.episodic_ngrams.clear();
    }
}

/// Loaded executable model dispatched across all 6 frontier architecture families.
#[derive(Debug)]
pub enum LoadedFamilyModel {
    DeepSeekMla(deepseek_mla::DeepSeekMlaModel),
    Llama(llama::LlamaModel),
    QwenFamily(qwen_family::QwenFamilyModel),
    Gemma(gemma::GemmaModel),
    Mamba2(mamba2::Mamba2Model),
    Genesis1(genesis::Genesis1Model),
}

impl LoadedFamilyModel {
    /// Load and validate ANY of the 6 supported architecture families directly from `.stpk`.
    pub fn from_stpk(stpk: &StpkFile) -> Result<Self, RuntimeError> {
        stpk.config.validate()?;
        let family = ModelFamily::detect(&stpk.config);
        match family {
            ModelFamily::DeepSeekMla => Ok(Self::DeepSeekMla(
                deepseek_mla::DeepSeekMlaModel::from_stpk(stpk)?,
            )),
            ModelFamily::Llama => Ok(Self::Llama(llama::LlamaModel::from_stpk(stpk)?)),
            ModelFamily::QwenFamily => Ok(Self::QwenFamily(
                qwen_family::QwenFamilyModel::from_stpk(stpk)?,
            )),
            ModelFamily::Gemma => Ok(Self::Gemma(gemma::GemmaModel::from_stpk(stpk)?)),
            ModelFamily::Mamba2 => Ok(Self::Mamba2(mamba2::Mamba2Model::from_stpk(stpk)?)),
            ModelFamily::Genesis1 => Ok(Self::Genesis1(genesis::Genesis1Model::from_stpk(stpk)?)),
        }
    }

    #[must_use]
    pub const fn family(&self) -> ModelFamily {
        match self {
            Self::DeepSeekMla(_) => ModelFamily::DeepSeekMla,
            Self::Llama(_) => ModelFamily::Llama,
            Self::QwenFamily(_) => ModelFamily::QwenFamily,
            Self::Gemma(_) => ModelFamily::Gemma,
            Self::Mamba2(_) => ModelFamily::Mamba2,
            Self::Genesis1(_) => ModelFamily::Genesis1,
        }
    }

    /// Allocate a fresh zeroed per-request state matching this model's layer/head geometry.
    #[must_use]
    pub fn new_state(&self) -> FamilyState {
        match self {
            Self::DeepSeekMla(m) => m.new_state(),
            Self::Llama(m) => m.new_state(),
            Self::QwenFamily(m) => m.new_state(),
            Self::Gemma(m) => m.new_state(),
            Self::Mamba2(m) => m.new_state(),
            Self::Genesis1(m) => m.new_state(),
        }
    }

    /// Advance the model by 1 token at position `pos` and write exact vocabulary logits into `state.logits`.
    pub fn forward_token(&self, tok: u32, pos: usize, state: &mut FamilyState) {
        self.forward_token_with_plasticity(tok, pos, state, true);
    }

    /// Advance the model by 1 token with explicit living-weight plasticity control (`GENESIS-1/2`).
    pub fn forward_token_with_plasticity(
        &self,
        tok: u32,
        pos: usize,
        state: &mut FamilyState,
        plasticity: bool,
    ) {
        match self {
            Self::DeepSeekMla(m) => m.forward_token(tok, pos, state),
            Self::Llama(m) => m.forward_token(tok, pos, state),
            Self::QwenFamily(m) => m.forward_token(tok, pos, state),
            Self::Gemma(m) => m.forward_token(tok, pos, state),
            Self::Mamba2(m) => m.forward_token(tok, pos, state),
            Self::Genesis1(m) => m.forward_token_with_plasticity(tok, pos, state, plasticity),
        }
    }

    /// Attach a companion 0-VRAM `.engram` (`STENGM01`) shard to a `GENESIS-2` model, if present.
    pub fn attach_engram_shard(&mut self, path: &std::path::Path) -> Result<(), RuntimeError> {
        match self {
            Self::Genesis1(m) => m.attach_engram_shard(path),
            Self::DeepSeekMla(_)
            | Self::Llama(_)
            | Self::QwenFamily(_)
            | Self::Gemma(_)
            | Self::Mamba2(_) => Ok(()),
        }
    }

    /// Run a full prompt sequence `[t_0, ..., t_{n-1}]` and return the final step's exact logits.
    pub fn forward_prompt_logits(&self, prompt_tokens: &[u32]) -> (Vec<f32>, FamilyState) {
        let mut st = self.new_state();
        for (pos, &tok) in prompt_tokens.iter().enumerate() {
            self.forward_token(tok, pos, &mut st);
        }
        let logits = st.logits.clone();
        (logits, st)
    }
}

/// Decode a tensor from `.stpk` by trying canonical + normalized aliases, returning `None` if absent.
pub(crate) fn load_tensor_opt(
    stpk: &StpkFile,
    candidates: &[String],
    expected_len: usize,
) -> Option<Vec<f32>> {
    for name in candidates {
        if let Ok(v) = stpk.decode_tensor_f32(name)
            && v.len() == expected_len
        {
            return Some(v);
        }
    }
    // Check normalized keys across all entries in the archive for GGUF/HF alias flexibility.
    for raw_name in stpk.entries.keys() {
        let norm = normalize_tensor_name(raw_name);
        if candidates.iter().any(|c| c == &norm)
            && let Ok(v) = stpk.decode_tensor_f32(raw_name)
            && v.len() == expected_len
        {
            return Some(v);
        }
    }
    None
}

/// Decode a tensor from `.stpk` or synthesize deterministic orthogonal-scale fallback if omitted.
pub(crate) fn load_tensor_or_det(
    stpk: &StpkFile,
    candidates: &[String],
    expected_len: usize,
    scale_denom: usize,
    seed: u64,
) -> Vec<f32> {
    if let Some(v) = load_tensor_opt(stpk, candidates, expected_len) {
        return v;
    }
    let scale = (1.0_f32 / (scale_denom.max(1) as f32).sqrt()).min(0.15);
    (0..expected_len)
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

pub(crate) fn load_norm_or_ones(stpk: &StpkFile, candidates: &[String], len: usize) -> Vec<f32> {
    load_tensor_opt(stpk, candidates, len).unwrap_or_else(|| vec![1.0_f32; len])
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Exact tanh-approximate GeLU used by Gemma-3 / Gemma-4 GeGLU (`0.5 * x * (1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))`).
#[inline]
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    let k = 0.797_884_6_f32; // sqrt(2 / pi)
    0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh())
}

/// Exact soft-capping `cap * tanh(x / cap)` used by Gemma-3/4 attention & final logits (`cap <= 0` = no-op).
#[inline]
pub(crate) fn softcap(x: f32, cap: f32) -> f32 {
    if cap > 0.0 { cap * (x / cap).tanh() } else { x }
}

/// Exact FP32 RMSNorm (with optional Gemma `+1.0` weight offset).
pub(crate) fn rmsnorm(x: &[f32], w: &[f32], eps: f32, add_one: bool, out: &mut [f32]) {
    let mut ss = 0.0_f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0_f32 / (ss / (x.len().max(1) as f32) + eps).sqrt();
    let bias = if add_one { 1.0_f32 } else { 0.0_f32 };
    for i in 0..x.len() {
        out[i] = x[i] * inv * (w[i] + bias);
    }
}

/// Exact FP32 matrix-vector product `out[rows] = W[rows, cols] @ x[cols]` (multi-core for large mats).
pub(crate) fn matvec(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    // Only fork scoped OS threads when work per call is large enough (>= 1M MACs) to amortize
    // thread creation; small/medium matrices run much faster single-threaded (especially under
    // 64-stream concurrent HTTP serving where spawning per-matmul threads causes severe oversubscription).
    if rows * cols >= 1_048_576 && rows >= 256 {
        let threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .clamp(1, 16)
            .min(rows / 64);
        if threads > 1 {
            let chunk_rows = rows.div_ceil(threads);
            std::thread::scope(|s| {
                for (t_idx, out_chunk) in out[..rows].chunks_mut(chunk_rows).enumerate() {
                    let row_start = t_idx * chunk_rows;
                    let w_slice = &w[row_start * cols..(row_start + out_chunk.len()) * cols];
                    s.spawn(move || {
                        matvec_range(w_slice, x, out_chunk, cols);
                    });
                }
            });
            return;
        }
    }
    matvec_range(&w[..rows * cols], x, &mut out[..rows], cols);
}

#[inline]
fn matvec_range(w_slice: &[f32], x: &[f32], out_chunk: &mut [f32], cols: usize) {
    let n4 = cols & !3;
    for (local_r, dst) in out_chunk.iter_mut().enumerate() {
        let row = &w_slice[local_r * cols..(local_r + 1) * cols];
        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;
        let mut c = 0;
        while c < n4 {
            acc0 += row[c] * x[c];
            acc1 += row[c + 1] * x[c + 1];
            acc2 += row[c + 2] * x[c + 2];
            acc3 += row[c + 3] * x[c + 3];
            c += 4;
        }
        let mut acc = (acc0 + acc1) + (acc2 + acc3);
        while c < cols {
            acc += row[c] * x[c];
            c += 1;
        }
        *dst = acc;
    }
}

/// Add an optional bias vector in-place (`out[i] += bias[i]`).
pub(crate) fn add_bias_opt(out: &mut [f32], bias: Option<&[f32]>) {
    if let Some(b) = bias {
        for (dst, &bv) in out.iter_mut().zip(b.iter()) {
            *dst += bv;
        }
    }
}

/// Apply standard half-split Rotary Position Embedding (RoPE) in place on `vec[0..rot_dim]`.
pub(crate) fn apply_rope_half(vec: &mut [f32], rot_dim: usize, pos: usize, theta: f32) {
    let half = rot_dim / 2;
    let theta_f64 = f64::from(theta);
    for i in 0..half {
        let freq = (1.0_f64 / theta_f64.powf((2 * i) as f64 / (rot_dim as f64))) as f32;
        let angle = (pos as f32) * freq;
        let (s, c) = angle.sin_cos();
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}
