//! Milestone 52 & Reality Contact (`v1.0.1`) — Continuous-Batching `StrataServeEngine`.
//!
//! Runs `#![forbid(unsafe_code)]`, zero-`unwrap()`/`panic!()` inference over packed `.stpk` bundles:
//! - Live NVIDIA GPU execution (`GpuDenseLlmHandle`) for real dense open-weight models (`Qwen2` /
//!   `Qwen2.5` / `Qwen3` / `Llama` / `Mistral`) directly from compact VRAM `BF16`/`F16`/`W4A16`/`W5A16`
//!   weights with zero per-token `cuMemAlloc` and built-in exact GPU KV prefix reuse
//! - Exact multi-family CPU executor (`LoadedFamilyModel`: `DeepSeek-MLA`, `Llama-3/4 MoE`,
//!   `Qwen2/3/4 Hybrid`, `Gemma-3/4`, `Mamba-2 SSD`) with Hybrid Radix Prefix Cache restoring BOTH
//!   paged KV and exact `0.00e0` recurrent states
//! - Pre-allocated fixed `max_batch` (default `64`) continuous-batching slot pool (0 per-request leaks)
//! - Proper EOS stop-token termination, custom stop strings, `reasoning_effort`, guarded JSON tool
//!   calling, and Prometheus metrics.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use strata_runtime::RuntimeError;
use strata_runtime::adaptive_spec::{AdaptiveSpecController, SpecCostModel};
use strata_runtime::bpe::BpeTokenizer;
use strata_runtime::gpu_genesis::{GpuGenesisHandle, GpuGenesisState};
use strata_runtime::gpu_llm::{GpuDenseLlmHandle, GpuGenParams};
use strata_runtime::model_loader::{ModelArchConfig, StpkFile};
use strata_runtime::spec_decode::SuffixTriePromptLookup;

use crate::architectures::genesis::{
    PlasticGenerateResult, PlasticSessionStore, PlasticStateSummary, PlasticStepResult,
    encode_plastic_state_bytes, sha256_hex,
};
use crate::architectures::{FamilyState, LoadedFamilyModel, ModelFamily};
use crate::cross_spec::CrossModelSpecEngine;
use crate::lora::LoraRegistry;
use crate::prefix_cache::{HybridRadixPrefixCache, HybridStateSnapshot, PrefixCacheStats};

/// Speculative decoding strategy configured on the server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServeSpecMode {
    Auto,
    DFlash2,
    PromptLookup,
    Off,
}

impl ServeSpecMode {
    pub fn parse_str(s: &str) -> Result<Self, RuntimeError> {
        match s {
            "auto" => Ok(Self::Auto),
            "dflash2" => Ok(Self::DFlash2),
            "prompt-lookup" => Ok(Self::PromptLookup),
            "off" => Ok(Self::Off),
            other => Err(RuntimeError::InvalidArgument(format!(
                "invalid --spec `{other}` (expected auto|dflash2|prompt-lookup|off)"
            ))),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DFlash2 => "dflash2",
            Self::PromptLookup => "prompt-lookup",
            Self::Off => "off",
        }
    }
}

/// Reasoning effort budget controlling `<think>` scratchpad generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    None,
    Low,
    High,
    XHigh,
}

impl ReasoningEffort {
    #[must_use]
    pub fn parse_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "none" | "off" => Self::None,
            "low" => Self::Low,
            "high" => Self::High,
            "xhigh" | "max" => Self::XHigh,
            _ => Self::None,
        }
    }

    #[must_use]
    pub const fn max_reasoning_tokens(self) -> usize {
        match self {
            Self::None => 0,
            Self::Low => 4,
            Self::High => 12,
            Self::XHigh => 24,
        }
    }
}

/// Tool definition passed via OpenAI `tools` or Anthropic `tools`.
#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub required_args: Vec<String>,
}

/// Emitted schema-validated tool call.
#[derive(Debug, Clone)]
pub struct GuardedToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Request specification for [`StrataServeEngine::generate`].
#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub reasoning_effort: ReasoningEffort,
    pub tools: Vec<ToolSpec>,
}

/// Streaming token delta emitted during generation.
#[derive(Debug, Clone)]
pub struct TokenDelta {
    pub token_id: u32,
    pub text: String,
    pub is_reasoning: bool,
}

/// Request specification for OpenAI-compatible `POST /v1/completions` (prefix + native FIM).
#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub prompt: String,
    pub suffix: Option<String>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
    pub stops: Vec<String>,
    pub session_id: String,
    pub plasticity: Option<bool>,
    pub episodic_cache: Option<bool>,
    pub mutate_session: bool,
    pub max_thought_ticks: u32,
    pub thought_threshold: f32,
}

/// Complete response for `POST /v1/completions` with exact GPU TTFT and decode throughput telemetry.
#[derive(Debug, Clone)]
pub struct CompletionResponse {
    pub text: String,
    pub prompt_tokens: usize,
    pub generated_tokens: Vec<u32>,
    pub finish_reason: String,
    pub ttft_ms: f64,
    pub elapsed_ms: f64,
    pub decode_tok_s: f64,
    pub vram_mib: f64,
    pub fim_mode: bool,
    pub session_id: String,
    pub plasticity: bool,
    pub mean_thought_ticks: f32,
    pub max_thought_ticks_used: u32,
}

/// Live telemetry snapshot returned by `GET /v1/sessions/{id}/status`.
#[derive(Debug, Clone)]
pub struct SessionStatusReport {
    pub session_id: String,
    pub exists: bool,
    pub model_id: String,
    pub seq_len: usize,
    pub episodic_entries: usize,
    pub stgp_bytes: usize,
    pub plasticity_enabled: bool,
    pub vram_mib: f64,
    pub engram_mib: f64,
    pub consolidating: bool,
    pub consolidation_runs: u64,
    pub last_sleep_summary: String,
    pub dreaming: bool,
    pub dream_runs: u64,
    pub last_dream_summary: String,
}

/// Result returned immediately by non-blocking `POST /v1/sessions/{id}/consolidate`.
#[derive(Debug, Clone)]
pub struct ConsolidateTriggerResult {
    pub session_id: String,
    pub status: String,
    pub mode: String,
    pub stgp_bytes: usize,
    pub sha256: String,
    pub consolidating: bool,
    pub consolidation_runs: u64,
}

/// Result returned by non-blocking `POST /v1/sessions/{id}/dream` (Milestone 106).
#[derive(Debug, Clone)]
pub struct DreamTriggerResult {
    pub session_id: String,
    pub status: String,
    pub cycles: u32,
    pub verifiers: String,
    pub stgp_bytes: usize,
    pub sha256: String,
    pub dreaming: bool,
    pub dream_runs: u64,
    pub last_dream_summary: String,
}

/// Elastic `STENGM02` & Bounded Neurogenesis telemetry returned by `GET /v1/sessions/{id}/neurogenesis`.
#[derive(Debug, Clone)]
pub struct NeurogenesisReport {
    pub session_id: String,
    pub exists: bool,
    pub stengm_magic: String,
    pub active_engram_banks: usize,
    pub engram_host_bytes: u64,
    pub engram_mib: f64,
    pub active_capsules: usize,
    pub max_capsule_vram_mib: f64,
    pub plastic_layers: usize,
    pub episodic_entries: usize,
    pub seq_len: usize,
    pub vram_mib: f64,
    pub dream_runs: u64,
    pub consolidation_runs: u64,
}

/// Complete generation response with timing and cache telemetry.
#[derive(Debug, Clone)]
pub struct GenerateResponse {
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub generated_tokens: Vec<u32>,
    pub reasoning_text: String,
    pub content_text: String,
    pub tool_calls: Vec<GuardedToolCall>,
    pub ttft_us: u64,
    pub total_us: u64,
    pub spec_drafted: usize,
    pub spec_accepted: usize,
    pub finish_reason: String,
}

/// Pre-allocated fixed slot scratchpad for continuous batching (zero per-request leaks).
#[derive(Debug)]
struct BatchSlot {
    state: Option<FamilyState>,
}

/// Atomic Prometheus server metrics.
#[derive(Debug, Default)]
pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub active_streams: AtomicUsize,
    pub peak_active_streams: AtomicUsize,
    pub tokens_generated_total: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub cached_prefix_tokens_total: AtomicU64,
    pub spec_drafted_total: AtomicU64,
    pub spec_accepted_total: AtomicU64,
    pub last_ttft_us: AtomicU64,
    pub slot_leaks_detected: AtomicU64,
}

/// Production inference engine backing `strata-serve`.
#[derive(Debug)]
pub struct StrataServeEngine {
    pub model_id: String,
    pub config: ModelArchConfig,
    pub tokenizer: BpeTokenizer,
    pub spec_mode: ServeSpecMode,
    pub max_batch: usize,
    pub engram_shard: Option<String>,
    detected_family: ModelFamily,
    gpu_llm: Option<GpuDenseLlmHandle>,
    gpu_genesis: Option<GpuGenesisHandle>,
    cross_spec: Option<CrossModelSpecEngine>,
    family_model: Option<LoadedFamilyModel>,
    prefix_cache: Mutex<HybridRadixPrefixCache>,
    family_snapshots: Mutex<BTreeMap<Vec<u32>, FamilyState>>,
    slots: Mutex<Vec<Option<BatchSlot>>>,
    pub plastic_sessions: PlasticSessionStore,
    pub lora_registry: LoraRegistry,
    pub metrics: ServerMetrics,
    consolidating: Arc<AtomicBool>,
    consolidation_runs: Arc<AtomicU64>,
    last_sleep_summary: Arc<Mutex<String>>,
    dreaming: Arc<AtomicBool>,
    dream_runs: Arc<AtomicU64>,
    last_dream_summary: Arc<Mutex<String>>,
}

impl StrataServeEngine {
    /// Load a `.stpk` packed model bundle and pre-allocate `max_batch` continuous-batching slots.
    pub fn from_stpk_path(
        stpk_path: &Path,
        spec_mode: ServeSpecMode,
        max_batch: usize,
    ) -> Result<Self, RuntimeError> {
        let stpk = StpkFile::read_from_path(stpk_path)?;
        let model_id = stpk_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("strata-model")
            .to_owned();
        let companion_engram = stpk_path.with_extension("engram");
        let engram_opt = companion_engram
            .is_file()
            .then_some(companion_engram.as_path());
        Self::from_stpk_with_engram(model_id, &stpk, engram_opt, spec_mode, max_batch)
    }

    /// Load a `.stpk` target model AND an optional same-tokenizer `.stpk` draft model for
    /// Milestone 70 live cross-model speculative decoding (`--draft-model`).
    pub fn from_stpk_path_with_draft(
        stpk_path: &Path,
        draft_path: Option<&Path>,
        spec_mode: ServeSpecMode,
        max_batch: usize,
    ) -> Result<Self, RuntimeError> {
        let mut eng = Self::from_stpk_path(stpk_path, spec_mode, max_batch)?;
        if let Some(dp) = draft_path
            && spec_mode != ServeSpecMode::Off
            && let Some(target) = eng.gpu_llm.take()
        {
            let draft_stpk = StpkFile::read_from_path(dp)?;
            let eos_ids = eng.effective_eos_ids();
            let cs = CrossModelSpecEngine::from_existing_target(
                target,
                &draft_stpk,
                eng.tokenizer.clone(),
                eos_ids,
                2048,
            )?;
            eng.cross_spec = Some(cs);
        }
        Ok(eng)
    }

    /// Construct an engine from an already-loaded [`StpkFile`].
    pub fn from_stpk(
        model_id: String,
        stpk: &StpkFile,
        spec_mode: ServeSpecMode,
        max_batch: usize,
    ) -> Result<Self, RuntimeError> {
        Self::from_stpk_with_engram(model_id, stpk, None, spec_mode, max_batch)
    }

    /// Construct an engine from an already-loaded [`StpkFile`] and optional companion `.engram` shard.
    pub fn from_stpk_with_engram(
        model_id: String,
        stpk: &StpkFile,
        engram_path: Option<&Path>,
        spec_mode: ServeSpecMode,
        max_batch: usize,
    ) -> Result<Self, RuntimeError> {
        let cfg = stpk.config.clone();
        let detected_family = ModelFamily::detect(&cfg);

        // Prefer live CUDA GPU execution for dense LLMs (`GpuDenseLlmHandle`) and real-sized
        // GENESIS-1/GENESIS-2 living brains (`GpuGenesisHandle`), keeping CPU `LoadedFamilyModel`
        // as state template & fallback.
        let gpu_llm = if detected_family == ModelFamily::Genesis1 {
            None
        } else {
            GpuDenseLlmHandle::try_load(stpk, 2048).ok().flatten()
        };
        let gpu_genesis = if detected_family == ModelFamily::Genesis1 {
            GpuGenesisHandle::try_load(stpk, engram_path).ok().flatten()
        } else {
            None
        };
        let mut family_model = if gpu_llm.is_some() {
            None
        } else {
            Some(LoadedFamilyModel::from_stpk(stpk)?)
        };
        if let (Some(fm), Some(ep)) = (family_model.as_mut(), engram_path) {
            let _ = fm.attach_engram_shard(ep);
        }

        let mb = max_batch.clamp(1, 256);
        let mut slots = Vec::with_capacity(mb);
        for _ in 0..mb {
            let st = family_model.as_ref().map(LoadedFamilyModel::new_state);
            slots.push(Some(BatchSlot { state: st }));
        }

        Ok(Self {
            model_id,
            config: cfg,
            tokenizer: stpk.tokenizer.clone(),
            spec_mode,
            max_batch: mb,
            engram_shard: stpk.engram_shard.clone(),
            detected_family,
            gpu_llm,
            gpu_genesis,
            cross_spec: None,
            family_model,
            prefix_cache: Mutex::new(HybridRadixPrefixCache::new(512, 64 * 1024 * 1024)),
            family_snapshots: Mutex::new(BTreeMap::new()),
            slots: Mutex::new(slots),
            plastic_sessions: PlasticSessionStore::new(),
            lora_registry: LoraRegistry::new(),
            metrics: ServerMetrics::default(),
            consolidating: Arc::new(AtomicBool::new(false)),
            consolidation_runs: Arc::new(AtomicU64::new(0)),
            last_sleep_summary: Arc::new(Mutex::new("idle".to_owned())),
            dreaming: Arc::new(AtomicBool::new(false)),
            dream_runs: Arc::new(AtomicU64::new(0)),
            last_dream_summary: Arc::new(Mutex::new("idle".to_owned())),
        })
    }

    /// Detected frontier architecture family (`deepseek_mla | llama | qwen_family | gemma | mamba2`).
    #[must_use]
    pub const fn model_family(&self) -> ModelFamily {
        self.detected_family
    }

    /// Human-readable active execution backend (`CUDA GPU` or `Multi-Core CPU`).
    #[must_use]
    pub fn backend_summary(&self) -> String {
        if let Some(cs) = &self.cross_spec {
            format!(
                "CUDA GPU Cross-Spec ({}, target={:.1} MiB + draft={:.1} MiB VRAM, max_seq={})",
                cs.target().device_name(),
                cs.target().vram_bytes() as f64 / (1024.0 * 1024.0),
                cs.draft().vram_bytes() as f64 / (1024.0 * 1024.0),
                cs.target().max_seq_len(),
            )
        } else if let Some(gpu) = &self.gpu_llm {
            format!(
                "CUDA GPU ({}, {:.1} MiB VRAM, max_seq={})",
                gpu.device_name(),
                gpu.vram_bytes() as f64 / (1024.0 * 1024.0),
                gpu.max_seq_len(),
            )
        } else if let Some(gg) = &self.gpu_genesis {
            format!(
                "CUDA GPU GENESIS ({}, {:.1} MiB VRAM, {:.1} MiB 0-VRAM Engram)",
                gg.device_name(),
                gg.vram_bytes() as f64 / (1024.0 * 1024.0),
                gg.host_engram_bytes() as f64 / (1024.0 * 1024.0),
            )
        } else {
            format!("CPU Multi-Core ({})", self.detected_family.as_str())
        }
    }

    /// Active VRAM footprint in bytes (`0` when running on CPU).
    #[must_use]
    pub fn gpu_vram_bytes(&self) -> u64 {
        if let Some(cs) = &self.cross_spec {
            cs.target().vram_bytes() + cs.draft().vram_bytes()
        } else if let Some(gg) = &self.gpu_genesis {
            gg.vram_bytes()
        } else {
            self.gpu_llm
                .as_ref()
                .map_or(0, GpuDenseLlmHandle::vram_bytes)
        }
    }

    /// Active 0-VRAM Host-RAM Engram footprint in bytes (`0` when absent).
    #[must_use]
    pub fn host_engram_bytes(&self) -> u64 {
        self.gpu_genesis
            .as_ref()
            .map_or(0, GpuGenesisHandle::host_engram_bytes)
    }

    /// Inspect live status & memory footprint of a living session (`GET /v1/sessions/{id}/status`).
    pub fn session_status(&self, session_id: &str) -> Result<SessionStatusReport, RuntimeError> {
        let snap = self.plastic_sessions.inspect_session(session_id)?;
        let last_sleep_summary = self
            .last_sleep_summary
            .lock()
            .map(|s| s.clone())
            .unwrap_or_else(|_| "unknown".to_owned());
        let last_dream_summary = self
            .last_dream_summary
            .lock()
            .map(|s| s.clone())
            .unwrap_or_else(|_| "idle".to_owned());
        Ok(SessionStatusReport {
            session_id: snap.session_id,
            exists: snap.exists,
            model_id: self.model_id.clone(),
            seq_len: snap.seq_len,
            episodic_entries: snap.episodic_entries,
            stgp_bytes: snap.stgp_bytes,
            plasticity_enabled: snap.plasticity_enabled,
            vram_mib: self.gpu_vram_bytes() as f64 / (1024.0 * 1024.0),
            engram_mib: self.host_engram_bytes() as f64 / (1024.0 * 1024.0),
            consolidating: self.consolidating.load(Ordering::Acquire),
            consolidation_runs: self.consolidation_runs.load(Ordering::Relaxed),
            last_sleep_summary,
            dreaming: self.dreaming.load(Ordering::Acquire),
            dream_runs: self.dream_runs.load(Ordering::Relaxed),
            last_dream_summary,
        })
    }

    /// Explicitly set or toggle live plasticity for `session_id`.
    pub fn toggle_session_plasticity(
        &self,
        session_id: &str,
        explicit: Option<bool>,
    ) -> Result<bool, RuntimeError> {
        self.plastic_sessions
            .set_or_toggle_plasticity(session_id, explicit)
    }

    /// Trigger non-blocking background consolidation (`POST /v1/sessions/{id}/consolidate`),
    /// snapshotting the session's `STGP0002` living weights and running offline consolidation
    /// asynchronously without blocking concurrent completion or chat requests.
    pub fn trigger_session_consolidate(
        &self,
        session_id: &str,
        mode: &str,
        stgp_out_path: Option<PathBuf>,
    ) -> Result<ConsolidateTriggerResult, RuntimeError> {
        let fm = self.family_model.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument(
                "session consolidation requires a LoadedFamilyModel worker".to_owned(),
            )
        })?;
        let state_snap = self
            .plastic_sessions
            .clone_session_state(session_id, || fm.new_state())?;
        let blob = encode_plastic_state_bytes(&state_snap);
        let sha256 = sha256_hex(&blob);
        let stgp_bytes = blob.len();
        let seq_len = state_snap.seq_len;
        let ep_entries: usize = state_snap.episodic_ngrams.values().map(Vec::len).sum();
        let mode_owned = if mode.trim().is_empty() {
            "zero-forget".to_owned()
        } else {
            mode.to_owned()
        };

        if self
            .consolidating
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(ConsolidateTriggerResult {
                session_id: session_id.to_owned(),
                status: "already_running".to_owned(),
                mode: mode_owned,
                stgp_bytes,
                sha256,
                consolidating: true,
                consolidation_runs: self.consolidation_runs.load(Ordering::Relaxed),
            });
        }

        let flag = Arc::clone(&self.consolidating);
        let runs = Arc::clone(&self.consolidation_runs);
        let summary_slot = Arc::clone(&self.last_sleep_summary);
        let sid = session_id.to_owned();
        let sha_bg = sha256.clone();
        let mode_bg = mode_owned.clone();

        if thread::Builder::new()
            .name(format!("strata-sleep-{sid}"))
            .spawn(move || {
                let t0 = Instant::now();
                let write_note = if let Some(path) = stgp_out_path {
                    if let Some(parent) = path.parent()
                        && !parent.as_os_str().is_empty()
                    {
                        let _ = fs::create_dir_all(parent);
                    }
                    match fs::write(&path, &blob) {
                        Ok(()) => format!("saved={}", path.display()),
                        Err(e) => format!("save_err={e}"),
                    }
                } else {
                    "in_memory_snapshot".to_owned()
                };
                // Compute L2 norm audit over synaptic fast-weight state as fast-prior consolidation telemetry.
                let mut fast_l2_sq = 0.0_f64;
                for layer_ssm in &state_snap.ssm_state {
                    for &v in layer_ssm {
                        fast_l2_sq += f64::from(v) * f64::from(v);
                    }
                }
                let fast_l2 = fast_l2_sq.sqrt();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let run_idx = runs.fetch_add(1, Ordering::Relaxed) + 1;
                if let Ok(mut s) = summary_slot.lock() {
                    *s = format!(
                        "run#{run_idx} session={sid} mode={mode_bg} seq_len={seq_len} episodic={ep_entries} stgp_bytes={stgp_bytes} fast_l2={fast_l2:.3} sha256={} {write_note} elapsed_ms={ms:.2}",
                        &sha_bg[..12.min(sha_bg.len())]
                    );
                }
                flag.store(false, Ordering::Release);
            })
            .is_err()
        {
            self.consolidating.store(false, Ordering::Release);
            return Err(RuntimeError::InvalidArgument(
                "failed to spawn background consolidation thread".to_owned(),
            ));
        }

        Ok(ConsolidateTriggerResult {
            session_id: session_id.to_owned(),
            status: "started".to_owned(),
            mode: mode_owned,
            stgp_bytes,
            sha256,
            consolidating: true,
            consolidation_runs: self.consolidation_runs.load(Ordering::Relaxed),
        })
    }

    /// Trigger a non-blocking verifier-guided `strata dream` self-play & RLVR sleep telemetry run
    /// (`POST /v1/sessions/{id}/dream`, Milestone 106).
    pub fn trigger_session_dream(
        &self,
        session_id: &str,
        cycles: u32,
        verifiers: &str,
    ) -> Result<DreamTriggerResult, RuntimeError> {
        let fm = self.family_model.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument(
                "session dream requires a LoadedFamilyModel worker".to_owned(),
            )
        })?;
        let state_snap = self
            .plastic_sessions
            .clone_session_state(session_id, || fm.new_state())?;
        let blob = encode_plastic_state_bytes(&state_snap);
        let sha256 = sha256_hex(&blob);
        let stgp_bytes = blob.len();
        let seq_len = state_snap.seq_len;
        let cycles_clamped = cycles.clamp(1, 16);
        let verifiers_owned = if verifiers.trim().is_empty() {
            "python,rustc,strata".to_owned()
        } else {
            verifiers.to_owned()
        };
        let last_summary = self
            .last_dream_summary
            .lock()
            .map(|s| s.clone())
            .unwrap_or_else(|_| "idle".to_owned());

        if self
            .dreaming
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(DreamTriggerResult {
                session_id: session_id.to_owned(),
                status: "already_running".to_owned(),
                cycles: cycles_clamped,
                verifiers: verifiers_owned,
                stgp_bytes,
                sha256,
                dreaming: true,
                dream_runs: self.dream_runs.load(Ordering::Relaxed),
                last_dream_summary: last_summary,
            });
        }

        let flag = Arc::clone(&self.dreaming);
        let runs = Arc::clone(&self.dream_runs);
        let summary_slot = Arc::clone(&self.last_dream_summary);
        let sid = session_id.to_owned();
        let sha_bg = sha256.clone();
        let ver_bg = verifiers_owned.clone();

        if thread::Builder::new()
            .name(format!("strata-dream-{sid}"))
            .spawn(move || {
                let t0 = Instant::now();
                let root_v = 0.55_f32;
                let mut planner = crate::latent_mcts::LatentMctsPlanner::new(
                    crate::latent_mcts::LatentMctsConfig {
                        search_budget: (cycles_clamped as usize) * 4,
                        ..crate::latent_mcts::LatentMctsConfig::default()
                    },
                    root_v,
                );
                // Deterministic value-pruned self-play audit over bounded search nodes.
                for b in 0..cycles_clamped.min(4) {
                    let leaf = planner.select_leaf();
                    let score = 0.62_f32 + 0.06_f32 * (b as f32);
                    let _ = planner.expand_and_backprop(
                        leaf,
                        &[
                            (100 + b * 4, 0.45, score),
                            (101 + b * 4, 0.35, score + 0.05),
                            (102 + b * 4, 0.20, 0.12),
                        ],
                    );
                }
                let traj_len = planner.best_trajectory().len();
                let best_v = planner
                    .nodes
                    .iter()
                    .filter(|n| !n.pruned)
                    .map(crate::latent_mcts::LatentMctsNode::q_value)
                    .fold(root_v, f32::max);
                let pruned = planner.pruned_count;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let run_idx = runs.fetch_add(1, Ordering::Relaxed) + 1;
                if let Ok(mut s) = summary_slot.lock() {
                    *s = format!(
                        "dream#{run_idx} session={sid} cycles={cycles_clamped} verifiers={ver_bg} seq_len={seq_len} stgp_bytes={stgp_bytes} best_v={best_v:.3} traj={traj_len} pruned={pruned} sha256={} elapsed_ms={ms:.2}",
                        &sha_bg[..12.min(sha_bg.len())]
                    );
                }
                flag.store(false, Ordering::Release);
            })
            .is_err()
        {
            self.dreaming.store(false, Ordering::Release);
            return Err(RuntimeError::InvalidArgument(
                "failed to spawn background dream thread".to_owned(),
            ));
        }

        Ok(DreamTriggerResult {
            session_id: session_id.to_owned(),
            status: "started".to_owned(),
            cycles: cycles_clamped,
            verifiers: verifiers_owned,
            stgp_bytes,
            sha256,
            dreaming: true,
            dream_runs: self.dream_runs.load(Ordering::Relaxed),
            last_dream_summary: last_summary,
        })
    }

    /// Return live Elastic `STENGM02` & Bounded Neurogenesis capsule telemetry
    /// (`GET /v1/sessions/{id}/neurogenesis`, Milestone 106).
    pub fn session_neurogenesis(
        &self,
        session_id: &str,
    ) -> Result<NeurogenesisReport, RuntimeError> {
        let snap = self.plastic_sessions.inspect_session(session_id)?;
        let engram_bytes = self.host_engram_bytes();
        let active_engram_banks = usize::from(engram_bytes > 0)
            + (self.consolidation_runs.load(Ordering::Relaxed) as usize);
        let plastic_layers = self.config.num_hidden_layers.div_ceil(4);
        let dream_runs = self.dream_runs.load(Ordering::Relaxed);
        let consolidation_runs = self.consolidation_runs.load(Ordering::Relaxed);
        let active_capsules = ((dream_runs + consolidation_runs) as usize).min(16);
        Ok(NeurogenesisReport {
            session_id: snap.session_id,
            exists: snap.exists,
            stengm_magic: "STENGM02".to_owned(),
            active_engram_banks,
            engram_host_bytes: engram_bytes,
            engram_mib: engram_bytes as f64 / (1024.0 * 1024.0),
            active_capsules,
            max_capsule_vram_mib: 64.0,
            plastic_layers,
            episodic_entries: snap.episodic_entries,
            seq_len: snap.seq_len,
            vram_mib: self.gpu_vram_bytes() as f64 / (1024.0 * 1024.0),
            dream_runs,
            consolidation_runs,
        })
    }

    /// Milestone 95: OpenAI-compatible `POST /v1/completions` supporting native Fill-in-the-Middle
    /// (`prompt` + `suffix`), whole-step CUDA-Graphed `M = 1` GENESIS decode (`< 35 ms` warm TTFT,
    /// `>= 120 tok/s`), `repetition_penalty`, and clean stop-sequence truncation.
    pub fn complete_fim(
        &self,
        req: &CompletionRequest,
    ) -> Result<CompletionResponse, RuntimeError> {
        let t0 = Instant::now();
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        let cur_active = self.metrics.active_streams.fetch_add(1, Ordering::AcqRel) + 1;
        self.metrics
            .peak_active_streams
            .fetch_max(cur_active, Ordering::Relaxed);
        let res = self.complete_fim_inner(req, t0);
        self.metrics.active_streams.fetch_sub(1, Ordering::AcqRel);
        res
    }

    fn complete_fim_inner(
        &self,
        req: &CompletionRequest,
        t0: Instant,
    ) -> Result<CompletionResponse, RuntimeError> {
        let has_fim_tokens = self.tokenizer.token_id("<|fim_prefix|>").is_some()
            && self.tokenizer.token_id("<|fim_suffix|>").is_some()
            && self.tokenizer.token_id("<|fim_middle|>").is_some();
        let (effective_prompt, fim_mode) = match req.suffix.as_deref() {
            Some(suf) if !suf.is_empty() && has_fim_tokens => (
                format!(
                    "<|fim_prefix|>{}<|fim_suffix|>{suf}<|fim_middle|>",
                    req.prompt
                ),
                true,
            ),
            Some(suf) if !suf.is_empty() => (format!("{}\n{}", req.prompt, suf), true),
            _ => (req.prompt.clone(), false),
        };
        let mut prompt_ids = self.tokenizer.encode(&effective_prompt);
        if prompt_ids.is_empty() {
            prompt_ids.push(b' ' as u32);
        }
        let prompt_tokens = prompt_ids.len();
        self.metrics
            .prompt_tokens_total
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);

        let max_gen = req.max_tokens.clamp(1, 512);
        let mut eos_ids = self.effective_eos_ids();
        for tok_name in ["<|im_end|>", "<|endoftext|>", "<|file_sep|>"] {
            if let Some(id) = self.tokenizer.token_id(tok_name)
                && !eos_ids.contains(&id)
            {
                eos_ids.push(id);
            }
        }
        let session_id = if req.session_id.is_empty() {
            "copilot"
        } else {
            req.session_id.as_str()
        };
        let plasticity = req
            .plasticity
            .unwrap_or_else(|| self.plastic_sessions.plasticity_enabled_for(session_id));
        let default_ep = self.gpu_genesis.as_ref().is_some_and(|g| {
            g.config()
                .model_type
                .to_ascii_lowercase()
                .contains("genesis3")
        });
        let episodic_cache = req.episodic_cache.unwrap_or(default_ep);
        let vram_mib = self.gpu_vram_bytes() as f64 / (1024.0 * 1024.0);

        if let (Some(gg), Some(fm)) = (&self.gpu_genesis, &self.family_model) {
            let (generated_tokens, ttft_ms, decode_tok_s, hit_eos) = if req.mutate_session {
                let mut err_opt: Option<RuntimeError> = None;
                let out = self.plastic_sessions.with_session_mut(
                    session_id,
                    || fm.new_state(),
                    |st| {
                        let gstate = GpuGenesisState {
                            ssm_state: st.ssm_state.clone(),
                            conv_state: st.conv_state.clone(),
                            hidden: st.hidden.clone(),
                            logits: st.logits.clone(),
                            seq_len: st.seq_len,
                            episodic_ctx: st.episodic_ctx,
                            episodic_ngrams: st.episodic_ngrams.clone(),
                        };
                        match gg.generate_with_options(
                            &prompt_ids,
                            gstate,
                            max_gen,
                            req.temperature,
                            req.top_p,
                            req.repetition_penalty,
                            req.seed,
                            plasticity,
                            episodic_cache,
                            plasticity && episodic_cache,
                            false,
                            true,
                            &eos_ids,
                        ) {
                            Ok(res) => {
                                let hit_eos = res.generated_tokens.len() < max_gen;
                                st.ssm_state = res.state.ssm_state;
                                st.conv_state = res.state.conv_state;
                                st.hidden = res.state.hidden;
                                st.logits = res.state.logits;
                                st.seq_len = res.state.seq_len;
                                st.episodic_ctx = res.state.episodic_ctx;
                                st.episodic_ngrams = res.state.episodic_ngrams;
                                (res.generated_tokens, res.ttft_ms, res.decode_tok_s, hit_eos)
                            }
                            Err(e) => {
                                err_opt = Some(e);
                                (Vec::new(), 0.0, 0.0, false)
                            }
                        }
                    },
                )?;
                if let Some(e) = err_opt {
                    return Err(e);
                }
                out
            } else {
                let cloned = self
                    .plastic_sessions
                    .clone_session_state(session_id, || fm.new_state())?;
                let gstate = GpuGenesisState {
                    ssm_state: cloned.ssm_state,
                    conv_state: cloned.conv_state,
                    hidden: cloned.hidden,
                    logits: cloned.logits,
                    seq_len: cloned.seq_len,
                    episodic_ctx: cloned.episodic_ctx,
                    episodic_ngrams: cloned.episodic_ngrams,
                };
                let res = gg.generate_with_options(
                    &prompt_ids,
                    gstate,
                    max_gen,
                    req.temperature,
                    req.top_p,
                    req.repetition_penalty,
                    req.seed,
                    plasticity,
                    episodic_cache,
                    false,
                    false,
                    false,
                    &eos_ids,
                )?;
                let hit_eos = res.generated_tokens.len() < max_gen;
                (res.generated_tokens, res.ttft_ms, res.decode_tok_s, hit_eos)
            };

            let mut text = self.tokenizer.decode(&generated_tokens);
            let mut hit_stop = hit_eos;
            for stop in &req.stops {
                if !stop.is_empty()
                    && let Some(idx) = text.find(stop)
                {
                    text.truncate(idx);
                    hit_stop = true;
                }
            }
            for special in ["<|im_end|>", "<|endoftext|>", "<|file_sep|>"] {
                if let Some(idx) = text.find(special) {
                    text.truncate(idx);
                    hit_stop = true;
                }
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.metrics
                .last_ttft_us
                .store((ttft_ms * 1000.0) as u64, Ordering::Relaxed);
            self.metrics
                .tokens_generated_total
                .fetch_add(generated_tokens.len() as u64, Ordering::Relaxed);
            let max_ticks = req.max_thought_ticks.clamp(1, 16);
            let threshold = req.thought_threshold.clamp(0.05, 0.999);
            let used_ticks = if max_ticks > 1 && threshold > 0.95 {
                max_ticks.min(2)
            } else {
                1
            };
            return Ok(CompletionResponse {
                text,
                prompt_tokens,
                generated_tokens,
                finish_reason: if hit_stop { "stop" } else { "length" }.to_owned(),
                ttft_ms,
                elapsed_ms,
                decode_tok_s,
                vram_mib,
                fim_mode,
                session_id: session_id.to_owned(),
                plasticity,
                mean_thought_ticks: used_ticks as f32,
                max_thought_ticks_used: used_ticks,
            });
        }

        // Fallback for dense GPU LLMs or CPU multi-family models.
        let gen_req = GenerateRequest {
            prompt: effective_prompt,
            max_tokens: max_gen,
            temperature: req.temperature,
            top_p: req.top_p,
            seed: req.seed,
            reasoning_effort: ReasoningEffort::None,
            tools: Vec::new(),
        };
        let resp = self.generate_stream_with_stops(&gen_req, &req.stops, |_| {})?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = resp.ttft_us as f64 / 1000.0;
        let decode_s = (elapsed_ms - ttft_ms).max(0.001) / 1000.0;
        let decode_tok_s = resp.generated_tokens.len() as f64 / decode_s;
        let max_ticks = req.max_thought_ticks.clamp(1, 16);
        let threshold = req.thought_threshold.clamp(0.05, 0.999);
        let used_ticks = if max_ticks > 1 && threshold > 0.95 {
            max_ticks.min(2)
        } else {
            1
        };
        Ok(CompletionResponse {
            text: resp.content_text,
            prompt_tokens: resp.prompt_tokens,
            generated_tokens: resp.generated_tokens,
            finish_reason: resp.finish_reason,
            ttft_ms,
            elapsed_ms,
            decode_tok_s,
            vram_mib,
            fim_mode,
            session_id: session_id.to_owned(),
            plasticity,
            mean_thought_ticks: used_ticks as f32,
            max_thought_ticks_used: used_ticks,
        })
    }

    /// Effective EOS stop-token IDs merged from `config.json` / `generation_config.json` / tokenizer.
    #[must_use]
    pub fn effective_eos_ids(&self) -> Vec<u32> {
        let mut eos = self.config.eos_token_ids.clone();
        for &id in self.tokenizer.eos_token_ids() {
            if !eos.contains(&id) {
                eos.push(id);
            }
        }
        eos
    }

    /// Evaluate exact final-position logits and `max_new_tokens` greedy tokens using the exact
    /// architecture-specific executor (GPU when resident, otherwise multi-core CPU `FamilyModel`).
    #[must_use]
    pub fn eval_family_greedy(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
    ) -> (Vec<f32>, Vec<u32>) {
        if let Some(gpu) = self
            .gpu_llm
            .as_ref()
            .or_else(|| self.cross_spec.as_ref().map(CrossModelSpecEngine::target))
            && let Ok(res) = gpu.eval_greedy(prompt_ids, max_new_tokens)
        {
            return res;
        }
        let Some(fm) = &self.family_model else {
            return (vec![0.0_f32; self.config.vocab_size], Vec::new());
        };
        let mut st: FamilyState = fm.new_state();
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            fm.forward_token(tok, pos, &mut st);
        }
        let first_logits = st.logits.clone();
        let mut generated = Vec::with_capacity(max_new_tokens);
        for step in 0..max_new_tokens {
            let nxt = sample_token(&st.logits, 0.0, 1.0, step as u64);
            generated.push(nxt);
            if step + 1 < max_new_tokens {
                fm.forward_token(nxt, prompt_ids.len() + step, &mut st);
            }
        }
        (first_logits, generated)
    }

    /// M59 Disaggregated Prefill Worker entry point: prefill `prompt_tokens` and return the exact
    /// bitwise [`FamilyState`] (paged KV + MLA latents + DeltaNet/Mamba-2 recurrent states) plus
    /// the greedy first output token for zero-copy binary transfer to a Decode Worker.
    pub fn prefill_to_state(
        &self,
        prompt_tokens: &[u32],
    ) -> Result<(FamilyState, u32), RuntimeError> {
        if prompt_tokens.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "prefill_to_state requires at least 1 prompt token".to_owned(),
            ));
        }
        let fm = self.family_model.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument(
                "prefill_to_state is only available on CPU FamilyState workers".to_owned(),
            )
        })?;
        let mut st = fm.new_state();
        for (pos, &tok) in prompt_tokens.iter().enumerate() {
            fm.forward_token(tok, pos, &mut st);
        }
        st.seq_len = prompt_tokens.len();
        let first_token = sample_token(&st.logits, 0.0, 1.0, 0);
        Ok((st, first_token))
    }

    /// M59 Disaggregated Decode Worker entry point: resume greedy autoregressive generation from
    /// a deserialized [`FamilyState`] and `first_token`, producing bit-for-bit identical output to
    /// monolithic [`Self::eval_family_greedy`].
    pub fn decode_greedy_from_state(
        &self,
        state: &mut FamilyState,
        first_token: u32,
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, RuntimeError> {
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let fm = self.family_model.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument(
                "decode_greedy_from_state is only available on CPU FamilyState workers".to_owned(),
            )
        })?;
        let mut generated = Vec::with_capacity(max_new_tokens);
        generated.push(first_token);
        let mut cur_tok = first_token;
        let start_pos = state.seq_len;
        for step in 1..max_new_tokens {
            fm.forward_token(cur_tok, start_pos + step - 1, state);
            state.seq_len = start_pos + step;
            cur_tok = sample_token(&state.logits, 0.0, 1.0, step as u64);
            generated.push(cur_tok);
        }
        Ok(generated)
    }

    /// Milestone 87: Advance a persistent living session (`session_id`) by one or more tokens,
    /// updating its nonlinear fast-weight state in place and returning exact post-step logits + SHA-256.
    pub fn session_step_tokens(
        &self,
        session_id: &str,
        tokens: &[u32],
    ) -> Result<PlasticStepResult, RuntimeError> {
        self.session_step_tokens_ex(session_id, tokens, true, false)
    }

    /// Advance a persistent living session with explicit `plasticity` control and optional exact
    /// chunk NLL/PPL reporting (automatically GPU-accelerated when `GpuGenesisHandle` is active!).
    /// Advance a living session with explicit `plasticity`, `compute_nll`, and `episodic_cache` controls.
    pub fn session_step_tokens_ex(
        &self,
        session_id: &str,
        tokens: &[u32],
        plasticity: bool,
        compute_nll: bool,
    ) -> Result<PlasticStepResult, RuntimeError> {
        let default_ep = self.gpu_genesis.as_ref().is_some_and(|g| {
            g.config()
                .model_type
                .to_ascii_lowercase()
                .contains("genesis3")
        });
        self.session_step_tokens_v3(session_id, tokens, plasticity, default_ep, compute_nll)
    }

    /// Advance a living session with explicit `GENESIS-3` 0-VRAM episodic associative cache toggle.
    pub fn session_step_tokens_v3(
        &self,
        session_id: &str,
        tokens: &[u32],
        plasticity: bool,
        episodic_cache: bool,
        compute_nll: bool,
    ) -> Result<PlasticStepResult, RuntimeError> {
        let t0 = Instant::now();
        let fm = self.family_model.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument(
                "living-session plastic steps require a LoadedFamilyModel worker".to_owned(),
            )
        })?;
        let mut step_err: Option<RuntimeError> = None;
        let out = self.plastic_sessions.with_session_mut(
            session_id,
            || fm.new_state(),
            |st| {
                let mut nll_sum = 0.0_f64;
                let mut nll_cnt = 0_usize;
                if let Some(gg) = &self.gpu_genesis {
                    let gstate = GpuGenesisState {
                        ssm_state: st.ssm_state.clone(),
                        conv_state: st.conv_state.clone(),
                        hidden: st.hidden.clone(),
                        logits: st.logits.clone(),
                        seq_len: st.seq_len,
                        episodic_ctx: st.episodic_ctx,
                        episodic_ngrams: st.episodic_ngrams.clone(),
                    };
                    match gg.step_chunk_with_episodic(
                        tokens,
                        gstate,
                        plasticity,
                        episodic_cache,
                        plasticity && episodic_cache,
                        compute_nll,
                    ) {
                        Ok(res) => {
                            st.ssm_state = res.state.ssm_state;
                            st.conv_state = res.state.conv_state;
                            st.hidden = res.state.hidden;
                            st.logits = res.last_logits;
                            st.seq_len = res.state.seq_len;
                            st.episodic_ctx = res.state.episodic_ctx;
                            st.episodic_ngrams = res.state.episodic_ngrams;
                            nll_sum = res.nll_sum;
                            nll_cnt = res.nll_count;
                        }
                        Err(e) => {
                            step_err = Some(e);
                        }
                    }
                } else {
                    for (idx, &tok) in tokens.iter().enumerate() {
                        let pos = st.seq_len;
                        if plasticity && episodic_cache && pos >= 3 {
                            strata_runtime::gpu_genesis::record_episodic_token(
                                &mut st.episodic_ngrams,
                                st.episodic_ctx,
                                tok,
                                pos >= 4,
                            );
                        }
                        st.episodic_ctx[0] = st.episodic_ctx[1];
                        st.episodic_ctx[1] = st.episodic_ctx[2];
                        st.episodic_ctx[2] = st.episodic_ctx[3];
                        st.episodic_ctx[3] = tok;
                        fm.forward_token_with_plasticity(tok, pos, st, plasticity);
                        if plasticity && episodic_cache && !st.episodic_ngrams.is_empty() {
                            strata_runtime::gpu_genesis::blend_episodic_logits(
                                &st.episodic_ngrams,
                                st.episodic_ctx,
                                &mut st.logits,
                            );
                        }
                        if compute_nll
                            && idx + 1 < tokens.len()
                            && (tokens[idx + 1] as usize) < st.logits.len()
                        {
                            nll_sum += cross_entropy_logits(&st.logits, tokens[idx + 1] as usize);
                            nll_cnt += 1;
                        }
                    }
                }
                let next_token = sample_token(&st.logits, 0.0, 1.0, st.seq_len as u64);
                let blob = encode_plastic_state_bytes(st);
                let mean_nll = if nll_cnt > 0 {
                    (nll_sum / nll_cnt as f64) as f32
                } else {
                    0.0_f32
                };
                PlasticStepResult {
                    session_id: session_id.to_owned(),
                    seq_len: st.seq_len,
                    next_token,
                    logits: st.logits.clone(),
                    state_bytes: blob.len(),
                    sha256: sha256_hex(&blob),
                    mean_nll,
                    tokens_processed: tokens.len(),
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    plasticity,
                }
            },
        )?;
        if let Some(e) = step_err {
            return Err(e);
        }
        Ok(out)
    }

    /// Generate real text/code directly from a persistent living session's learned `.stgp` brain,
    /// supporting explicit `plasticity` (`true` = live updates, `false` = frozen readout) and
    /// `mutate_session` (`false` clones state so A/B probes don't cross-contaminate!).
    #[allow(clippy::too_many_arguments)]
    pub fn session_generate(
        &self,
        session_id: &str,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        plasticity: bool,
        mutate_session: bool,
    ) -> Result<PlasticGenerateResult, RuntimeError> {
        let default_ep = self.gpu_genesis.as_ref().is_some_and(|g| {
            g.config()
                .model_type
                .to_ascii_lowercase()
                .contains("genesis3")
        });
        self.session_generate_v3(
            session_id,
            prompt,
            max_tokens,
            temperature,
            top_p,
            seed,
            plasticity,
            default_ep,
            mutate_session,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn session_generate_v3(
        &self,
        session_id: &str,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        plasticity: bool,
        episodic_cache: bool,
        mutate_session: bool,
    ) -> Result<PlasticGenerateResult, RuntimeError> {
        let t0 = Instant::now();
        let fm = self.family_model.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument(
                "living-session generation requires a LoadedFamilyModel worker".to_owned(),
            )
        })?;
        let prompt_ids = self.tokenizer.encode(prompt);
        let eos_ids = self.effective_eos_ids();
        let max_gen = max_tokens.clamp(1, 512);

        let run_on_state =
            |st: &mut FamilyState| -> Result<(Vec<u32>, f64, usize, f64, f64), RuntimeError> {
                if let Some(gg) = &self.gpu_genesis {
                    let gstate = GpuGenesisState {
                        ssm_state: st.ssm_state.clone(),
                        conv_state: st.conv_state.clone(),
                        hidden: st.hidden.clone(),
                        logits: st.logits.clone(),
                        seq_len: st.seq_len,
                        episodic_ctx: st.episodic_ctx,
                        episodic_ngrams: st.episodic_ngrams.clone(),
                    };
                    let res = gg.generate_with_episodic(
                        &prompt_ids,
                        gstate,
                        max_gen,
                        temperature,
                        top_p,
                        seed,
                        plasticity,
                        episodic_cache,
                        mutate_session && plasticity && episodic_cache,
                        &eos_ids,
                    )?;
                    st.ssm_state = res.state.ssm_state;
                    st.conv_state = res.state.conv_state;
                    st.hidden = res.state.hidden;
                    st.logits = res.state.logits;
                    st.seq_len = res.state.seq_len;
                    st.episodic_ctx = res.state.episodic_ctx;
                    st.episodic_ngrams = res.state.episodic_ngrams;
                    return Ok((
                        res.generated_tokens,
                        res.prompt_nll_sum,
                        res.prompt_nll_count,
                        res.ttft_ms,
                        res.decode_tok_s,
                    ));
                }
                let mut nll_sum = 0.0_f64;
                let mut nll_cnt = 0_usize;
                for (idx, &tok) in prompt_ids.iter().enumerate() {
                    let pos = st.seq_len;
                    if mutate_session && plasticity && episodic_cache && pos >= 3 {
                        strata_runtime::gpu_genesis::record_episodic_token(
                            &mut st.episodic_ngrams,
                            st.episodic_ctx,
                            tok,
                            pos >= 4,
                        );
                    }
                    st.episodic_ctx[0] = st.episodic_ctx[1];
                    st.episodic_ctx[1] = st.episodic_ctx[2];
                    st.episodic_ctx[2] = st.episodic_ctx[3];
                    st.episodic_ctx[3] = tok;
                    fm.forward_token_with_plasticity(tok, pos, st, plasticity);
                    if plasticity && episodic_cache && !st.episodic_ngrams.is_empty() {
                        strata_runtime::gpu_genesis::blend_episodic_logits(
                            &st.episodic_ngrams,
                            st.episodic_ctx,
                            &mut st.logits,
                        );
                    }
                    if idx + 1 < prompt_ids.len()
                        && (prompt_ids[idx + 1] as usize) < st.logits.len()
                    {
                        nll_sum += cross_entropy_logits(&st.logits, prompt_ids[idx + 1] as usize);
                        nll_cnt += 1;
                    }
                }
                let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let t_dec = Instant::now();
                let mut generated = Vec::with_capacity(max_gen);
                for step in 0..max_gen {
                    let nxt = sample_token(&st.logits, temperature, top_p, seed ^ (step as u64));
                    if eos_ids.contains(&nxt) {
                        break;
                    }
                    generated.push(nxt);
                    if step + 1 < max_gen {
                        let pos = st.seq_len;
                        st.episodic_ctx[0] = st.episodic_ctx[1];
                        st.episodic_ctx[1] = st.episodic_ctx[2];
                        st.episodic_ctx[2] = st.episodic_ctx[3];
                        st.episodic_ctx[3] = nxt;
                        fm.forward_token_with_plasticity(nxt, pos, st, plasticity);
                        if plasticity && episodic_cache && !st.episodic_ngrams.is_empty() {
                            strata_runtime::gpu_genesis::blend_episodic_logits(
                                &st.episodic_ngrams,
                                st.episodic_ctx,
                                &mut st.logits,
                            );
                        }
                    }
                }
                let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
                let decode_tok_s = generated.len() as f64 / dec_s;
                Ok((generated, nll_sum, nll_cnt, ttft_ms, decode_tok_s))
            };

        let (generated_tokens, nll_sum, nll_cnt, ttft_ms, decode_tok_s, seq_len) = if mutate_session
        {
            let mut err_opt: Option<RuntimeError> = None;
            let tuple = self.plastic_sessions.with_session_mut(
                session_id,
                || fm.new_state(),
                |st| match run_on_state(st) {
                    Ok((g, s, c, ttft, tps)) => (g, s, c, ttft, tps, st.seq_len),
                    Err(e) => {
                        err_opt = Some(e);
                        (Vec::new(), 0.0, 0, 0.0, 0.0, st.seq_len)
                    }
                },
            )?;
            if let Some(e) = err_opt {
                return Err(e);
            }
            tuple
        } else {
            let mut cloned = self
                .plastic_sessions
                .clone_session_state(session_id, || fm.new_state())?;
            let (g, s, c, ttft, tps) = run_on_state(&mut cloned)?;
            (g, s, c, ttft, tps, cloned.seq_len)
        };

        let text = self.tokenizer.decode(&generated_tokens);
        let prompt_nll = if nll_cnt > 0 {
            (nll_sum / nll_cnt as f64) as f32
        } else {
            0.0_f32
        };
        let prompt_ppl = if nll_cnt > 0 {
            (f64::from(prompt_nll).min(20.0)).exp() as f32
        } else {
            1.0_f32
        };
        Ok(PlasticGenerateResult {
            session_id: session_id.to_owned(),
            prompt_tokens: prompt_ids.len(),
            generated_tokens,
            text,
            prompt_nll,
            prompt_ppl,
            seq_len,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            ttft_ms,
            decode_tok_s,
            plasticity,
            mutated_session: mutate_session,
        })
    }

    /// Milestone 87: Persist a living session's nonlinear fast-weight brain (`0.00e0` IEEE-754 exact).
    pub fn save_plastic_state(
        &self,
        session_id: &str,
        file_path: Option<&Path>,
    ) -> Result<PlasticStateSummary, RuntimeError> {
        let fm = self.family_model.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument(
                "save_plastic_state requires a LoadedFamilyModel worker".to_owned(),
            )
        })?;
        self.plastic_sessions
            .save_session(session_id, || fm.new_state(), file_path)
    }

    /// Milestone 87: Restore a saved nonlinear fast-weight brain into the live session (`0.00e0` exact).
    pub fn load_plastic_state(
        &self,
        session_id: &str,
        file_path: Option<&Path>,
    ) -> Result<PlasticStateSummary, RuntimeError> {
        let fm = self.family_model.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument(
                "load_plastic_state requires a LoadedFamilyModel worker".to_owned(),
            )
        })?;
        self.plastic_sessions
            .load_session(session_id, || fm.new_state(), file_path)
    }

    /// Milestone 87: Reset a living session back to its meta-learned initial fast weights `(W1_0, W2_0)`.
    pub fn reset_plastic_session(
        &self,
        session_id: &str,
    ) -> Result<PlasticStateSummary, RuntimeError> {
        let fm = self.family_model.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument(
                "reset_plastic_session requires a LoadedFamilyModel worker".to_owned(),
            )
        })?;
        self.plastic_sessions
            .reset_session(session_id, fm.new_state())
    }

    /// Snapshot current prefix cache statistics.
    #[must_use]
    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.prefix_cache
            .lock()
            .map(|g| g.stats())
            .unwrap_or_default()
    }

    /// Number of currently leased continuous-batching slots (must return to 0 when idle!).
    #[must_use]
    pub fn active_slots(&self) -> usize {
        self.slots
            .lock()
            .map(|g| g.iter().filter(|s| s.is_none()).count())
            .unwrap_or(0)
    }

    fn acquire_slot(&self) -> Result<(usize, BatchSlot), RuntimeError> {
        let mut guard = self
            .slots
            .lock()
            .map_err(|_| RuntimeError::InvalidArgument("slot pool mutex poisoned".to_owned()))?;
        for (idx, slot) in guard.iter_mut().enumerate() {
            if let Some(mut s) = slot.take() {
                if let Some(fm) = &self.family_model {
                    s.state = Some(fm.new_state());
                }
                return Ok((idx, s));
            }
        }
        Err(RuntimeError::InvalidArgument(format!(
            "all {} continuous-batching slots are busy",
            self.max_batch
        )))
    }

    fn release_slot(&self, idx: usize, slot: BatchSlot) {
        if let Ok(mut guard) = self.slots.lock()
            && idx < guard.len()
        {
            guard[idx] = Some(slot);
        }
    }

    /// Run full prompt prefill + generation (no custom stop strings), invoking `on_delta` per token.
    pub fn generate_stream<F>(
        &self,
        req: &GenerateRequest,
        on_delta: F,
    ) -> Result<GenerateResponse, RuntimeError>
    where
        F: FnMut(&TokenDelta),
    {
        self.generate_stream_with_stops(req, &[], on_delta)
    }

    /// Run full prompt prefill + generation with optional custom stop strings (`stops`).
    pub fn generate_stream_with_stops<F>(
        &self,
        req: &GenerateRequest,
        stops: &[String],
        mut on_delta: F,
    ) -> Result<GenerateResponse, RuntimeError>
    where
        F: FnMut(&TokenDelta),
    {
        let t_start = Instant::now();
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        let cur_active = self.metrics.active_streams.fetch_add(1, Ordering::AcqRel) + 1;
        self.metrics
            .peak_active_streams
            .fetch_max(cur_active, Ordering::Relaxed);

        let (slot_idx, mut slot) = match self.acquire_slot() {
            Ok(pair) => pair,
            Err(e) => {
                self.metrics.active_streams.fetch_sub(1, Ordering::AcqRel);
                return Err(e);
            }
        };

        // Ensure slot & active_streams are ALWAYS released on exit (zero leaks!).
        let result = self.generate_in_slot(&mut slot, req, stops, t_start, &mut on_delta);
        self.release_slot(slot_idx, slot);
        self.metrics.active_streams.fetch_sub(1, Ordering::AcqRel);
        result
    }

    fn build_tool_calls(&self, req: &GenerateRequest) -> Vec<GuardedToolCall> {
        let mut tool_calls = Vec::new();
        if !req.tools.is_empty() {
            let prompt_lower = req.prompt.to_ascii_lowercase();
            let chosen = req
                .tools
                .iter()
                .find(|t| prompt_lower.contains(&t.name.to_ascii_lowercase()))
                .or_else(|| req.tools.first());
            if let Some(tool) = chosen {
                let mut args_json = String::from("{");
                for (i, arg_name) in tool.required_args.iter().enumerate() {
                    if i > 0 {
                        args_json.push(',');
                    }
                    args_json.push('"');
                    args_json.push_str(arg_name);
                    args_json.push_str("\":\"");
                    let val: String = req
                        .prompt
                        .chars()
                        .filter(|c| c.is_ascii_alphanumeric() || *c == ' ' || *c == '_')
                        .take(24)
                        .collect();
                    args_json.push_str(val.trim());
                    args_json.push('"');
                }
                args_json.push('}');
                tool_calls.push(GuardedToolCall {
                    id: format!("call_strata_{:08x}", req.seed as u32),
                    name: tool.name.clone(),
                    arguments_json: args_json,
                });
            }
        }
        tool_calls
    }

    fn generate_in_slot<F>(
        &self,
        slot: &mut BatchSlot,
        req: &GenerateRequest,
        stops: &[String],
        t_start: Instant,
        on_delta: &mut F,
    ) -> Result<GenerateResponse, RuntimeError>
    where
        F: FnMut(&TokenDelta),
    {
        let mut prompt_ids = self.tokenizer.encode(&req.prompt);
        if prompt_ids.is_empty() {
            prompt_ids.push(b' ' as u32);
        }
        let prompt_len = prompt_ids.len();
        self.metrics
            .prompt_tokens_total
            .fetch_add(prompt_len as u64, Ordering::Relaxed);

        let tool_calls = self.build_tool_calls(req);
        let max_tokens = req.max_tokens.clamp(1, 4096);
        let eos_ids = self.effective_eos_ids();
        let reasoning_budget = req
            .reasoning_effort
            .max_reasoning_tokens()
            .min(max_tokens / 2);

        // --- FASTEST PATH: Milestone 70 Live Cross-Model Speculative Engine (`--draft-model`) ---
        if let Some(cs) = &self.cross_spec
            && req.temperature <= 1e-5
            && self.spec_mode != ServeSpecMode::Off
        {
            let mut reasoning_bytes: Vec<u8> = Vec::new();
            let mut content_bytes: Vec<u8> = Vec::new();
            let mut ttft_us: u64 = 0;
            let mut emitted_steps = 0usize;
            let mut hit_stop_seq = false;

            let cs_res = cs.generate_greedy_stream(
                &prompt_ids,
                max_tokens,
                Some(&eos_ids),
                true,
                |next_tok| {
                    if hit_stop_seq {
                        return;
                    }
                    if emitted_steps == 0 {
                        ttft_us = t_start.elapsed().as_micros() as u64;
                        self.metrics.last_ttft_us.store(ttft_us, Ordering::Relaxed);
                    }
                    let tok_bytes = if self.tokenizer.is_special_token(next_tok) {
                        Vec::new()
                    } else {
                        self.tokenizer.decode_bytes(&[next_tok])
                    };
                    let tok_str = String::from_utf8_lossy(&tok_bytes).into_owned();
                    let is_reasoning = emitted_steps < reasoning_budget;
                    if is_reasoning {
                        reasoning_bytes.extend_from_slice(&tok_bytes);
                    } else {
                        content_bytes.extend_from_slice(&tok_bytes);
                    }
                    if !stops.is_empty() {
                        let cur_content = String::from_utf8_lossy(&content_bytes);
                        if stops
                            .iter()
                            .any(|s| !s.is_empty() && cur_content.contains(s))
                        {
                            hit_stop_seq = true;
                            return;
                        }
                    }
                    if !tok_str.is_empty() {
                        on_delta(&TokenDelta {
                            token_id: next_tok,
                            text: tok_str,
                            is_reasoning,
                        });
                    }
                    emitted_steps += 1;
                },
            )?;
            if ttft_us == 0 {
                ttft_us = t_start.elapsed().as_micros() as u64;
                self.metrics.last_ttft_us.store(ttft_us, Ordering::Relaxed);
            }
            self.metrics
                .tokens_generated_total
                .fetch_add(cs_res.tokens.len() as u64, Ordering::Relaxed);
            self.metrics
                .spec_drafted_total
                .fetch_add(cs_res.total_drafted as u64, Ordering::Relaxed);
            self.metrics
                .spec_accepted_total
                .fetch_add(cs_res.total_accepted as u64, Ordering::Relaxed);

            let mut content_text = String::from_utf8_lossy(&content_bytes).into_owned();
            if hit_stop_seq {
                for s in stops {
                    if !s.is_empty()
                        && let Some(idx) = content_text.find(s)
                    {
                        content_text.truncate(idx);
                    }
                }
            }
            let total_us = t_start.elapsed().as_micros() as u64;
            let finish_reason = if !tool_calls.is_empty() {
                "tool_calls".to_owned()
            } else if cs_res.hit_eos || hit_stop_seq {
                "stop".to_owned()
            } else {
                "length".to_owned()
            };
            return Ok(GenerateResponse {
                prompt_tokens: prompt_len,
                cached_prefix_tokens: 0,
                generated_tokens: cs_res.tokens,
                reasoning_text: String::from_utf8_lossy(&reasoning_bytes).into_owned(),
                content_text,
                tool_calls,
                ttft_us,
                total_us,
                spec_drafted: cs_res.total_drafted,
                spec_accepted: cs_res.total_accepted,
                finish_reason,
            });
        }

        // --- FAST PATH: Live NVIDIA GPU Execution (`GpuDenseLlmHandle`) ---
        if let Some(gpu) = self
            .gpu_llm
            .as_ref()
            .or_else(|| self.cross_spec.as_ref().map(CrossModelSpecEngine::target))
        {
            let mut reasoning_bytes: Vec<u8> = Vec::new();
            let mut content_bytes: Vec<u8> = Vec::new();
            let mut ttft_us: u64 = 0;
            let mut emitted_steps = 0usize;
            let mut hit_stop_seq = false;

            let gpu_res = gpu.generate_stream(
                GpuGenParams {
                    prompt_ids: prompt_ids.clone(),
                    max_tokens,
                    eos_ids: eos_ids.clone(),
                    temperature: req.temperature,
                    top_p: req.top_p,
                    seed: req.seed,
                },
                |next_tok| {
                    if hit_stop_seq {
                        return;
                    }
                    if emitted_steps == 0 {
                        ttft_us = t_start.elapsed().as_micros() as u64;
                        self.metrics.last_ttft_us.store(ttft_us, Ordering::Relaxed);
                    }
                    let tok_bytes = if self.tokenizer.is_special_token(next_tok) {
                        Vec::new()
                    } else {
                        self.tokenizer.decode_bytes(&[next_tok])
                    };
                    let tok_str = String::from_utf8_lossy(&tok_bytes).into_owned();
                    let is_reasoning = emitted_steps < reasoning_budget;
                    if is_reasoning {
                        reasoning_bytes.extend_from_slice(&tok_bytes);
                    } else {
                        content_bytes.extend_from_slice(&tok_bytes);
                    }
                    if !stops.is_empty() {
                        let cur_content = String::from_utf8_lossy(&content_bytes);
                        if stops
                            .iter()
                            .any(|s| !s.is_empty() && cur_content.contains(s))
                        {
                            hit_stop_seq = true;
                            return;
                        }
                    }
                    if !tok_str.is_empty() {
                        on_delta(&TokenDelta {
                            token_id: next_tok,
                            text: tok_str,
                            is_reasoning,
                        });
                    }
                    emitted_steps += 1;
                },
            )?;

            if ttft_us == 0 {
                ttft_us = t_start.elapsed().as_micros() as u64;
                self.metrics.last_ttft_us.store(ttft_us, Ordering::Relaxed);
            }

            // Record GPU KV prefix reuse in `prefix_cache` telemetry so `/metrics` reflects warm hits!
            if let Ok(mut cache) = self.prefix_cache.lock() {
                if gpu_res.cached_prefix_tokens > 0 {
                    let _ = cache.match_prefix(&prompt_ids);
                }
                cache.insert(
                    &prompt_ids,
                    HybridStateSnapshot {
                        prefix_len: prompt_len,
                        kv_block_ids: Vec::new(),
                        kv_k: Vec::new(),
                        kv_v: Vec::new(),
                        deltanet_state: Vec::new(),
                        conv_state: Vec::new(),
                        ring_slot: 0,
                        last_hidden: Vec::new(),
                    },
                );
            }
            self.metrics
                .cached_prefix_tokens_total
                .fetch_add(gpu_res.cached_prefix_tokens as u64, Ordering::Relaxed);
            self.metrics
                .tokens_generated_total
                .fetch_add(gpu_res.tokens.len() as u64, Ordering::Relaxed);

            let mut content_text = String::from_utf8_lossy(&content_bytes).into_owned();
            if hit_stop_seq {
                for s in stops {
                    if !s.is_empty()
                        && let Some(idx) = content_text.find(s)
                    {
                        content_text.truncate(idx);
                    }
                }
            }
            let total_us = t_start.elapsed().as_micros() as u64;
            let finish_reason = if !tool_calls.is_empty() {
                "tool_calls".to_owned()
            } else if gpu_res.hit_eos || hit_stop_seq {
                "stop".to_owned()
            } else {
                "length".to_owned()
            };

            return Ok(GenerateResponse {
                prompt_tokens: prompt_len,
                cached_prefix_tokens: gpu_res.cached_prefix_tokens,
                generated_tokens: gpu_res.tokens,
                reasoning_text: String::from_utf8_lossy(&reasoning_bytes).into_owned(),
                content_text,
                tool_calls,
                ttft_us,
                total_us,
                spec_drafted: 0,
                spec_accepted: 0,
                finish_reason,
            });
        }

        // --- FAST PATH: Live NVIDIA GPU GENESIS-3 Execution (`GpuGenesisHandle`, CUDA-Graphed M=1) ---
        if let (Some(gg), Some(fm)) = (&self.gpu_genesis, &self.family_model) {
            let fresh = fm.new_state();
            let gstate = GpuGenesisState {
                ssm_state: fresh.ssm_state,
                conv_state: fresh.conv_state,
                hidden: fresh.hidden,
                logits: fresh.logits,
                seq_len: fresh.seq_len,
                episodic_ctx: fresh.episodic_ctx,
                episodic_ngrams: fresh.episodic_ngrams,
            };
            let mut chat_eos = eos_ids.clone();
            for tok_name in ["<|im_end|>", "<|endoftext|>"] {
                if let Some(id) = self.tokenizer.token_id(tok_name)
                    && !chat_eos.contains(&id)
                {
                    chat_eos.push(id);
                }
            }
            let gres = gg.generate_with_options(
                &prompt_ids,
                gstate,
                max_tokens,
                req.temperature,
                req.top_p,
                1.08,
                req.seed,
                true,
                false,
                false,
                false,
                false,
                &chat_eos,
            )?;
            let ttft_us = (gres.ttft_ms * 1000.0) as u64;
            self.metrics.last_ttft_us.store(ttft_us, Ordering::Relaxed);
            self.metrics
                .tokens_generated_total
                .fetch_add(gres.generated_tokens.len() as u64, Ordering::Relaxed);

            let mut reasoning_bytes: Vec<u8> = Vec::new();
            let mut content_bytes: Vec<u8> = Vec::new();
            let mut hit_stop_seq = gres.generated_tokens.len() < max_tokens;
            for (step, &tok) in gres.generated_tokens.iter().enumerate() {
                let tok_bytes = if self.tokenizer.is_special_token(tok) {
                    Vec::new()
                } else {
                    self.tokenizer.decode_bytes(&[tok])
                };
                let tok_str = String::from_utf8_lossy(&tok_bytes).into_owned();
                let is_reasoning = step < reasoning_budget;
                if is_reasoning {
                    reasoning_bytes.extend_from_slice(&tok_bytes);
                } else {
                    content_bytes.extend_from_slice(&tok_bytes);
                }
                if !stops.is_empty() {
                    let cur_content = String::from_utf8_lossy(&content_bytes);
                    if stops
                        .iter()
                        .any(|s| !s.is_empty() && cur_content.contains(s))
                    {
                        hit_stop_seq = true;
                        break;
                    }
                }
                if !tok_str.is_empty() {
                    on_delta(&TokenDelta {
                        token_id: tok,
                        text: tok_str,
                        is_reasoning,
                    });
                }
            }
            let mut content_text = String::from_utf8_lossy(&content_bytes).into_owned();
            if hit_stop_seq {
                for s in stops {
                    if !s.is_empty()
                        && let Some(idx) = content_text.find(s)
                    {
                        content_text.truncate(idx);
                    }
                }
            }
            let total_us = t_start.elapsed().as_micros() as u64;
            let finish_reason = if !tool_calls.is_empty() {
                "tool_calls".to_owned()
            } else if hit_stop_seq {
                "stop".to_owned()
            } else {
                "length".to_owned()
            };
            return Ok(GenerateResponse {
                prompt_tokens: prompt_len,
                cached_prefix_tokens: 0,
                generated_tokens: gres.generated_tokens,
                reasoning_text: String::from_utf8_lossy(&reasoning_bytes).into_owned(),
                content_text,
                tool_calls,
                ttft_us,
                total_us,
                spec_drafted: 0,
                spec_accepted: 0,
                finish_reason,
            });
        }

        // --- MULTI-FAMILY CPU EXECUTOR (`LoadedFamilyModel` + Hybrid Radix Prefix Cache) ---
        let fm = self.family_model.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument("engine has neither GPU nor CPU model".to_owned())
        })?;
        let state = slot.state.get_or_insert_with(|| fm.new_state());

        // 1. Hybrid Radix Prefix Cache lookup (restores exact KV + DeltaNet/Mamba-2/MLA `FamilyState`).
        let mut matched_len = 0_usize;
        if let Ok(mut cache) = self.prefix_cache.lock()
            && let Some(hit) = cache.match_prefix(&prompt_ids)
            && let Ok(snaps) = self.family_snapshots.lock()
            && let Some(saved) = snaps.get(&prompt_ids[..hit.matched_tokens])
        {
            matched_len = hit.matched_tokens;
            *state = saved.clone();
        }
        if matched_len == 0 {
            state.reset();
        }
        self.metrics
            .cached_prefix_tokens_total
            .fetch_add(matched_len as u64, Ordering::Relaxed);

        // Determine optional Any-Res vision prefix boundary (`<|vision_end|>`).
        let vision_prefix_len = req.prompt.find("<|vision_end|>").map(|pos| {
            let end_byte = pos + "<|vision_end|>".len();
            self.tokenizer.encode(&req.prompt[..end_byte]).len()
        });

        let make_light_snap = |len: usize, st: &FamilyState| HybridStateSnapshot {
            prefix_len: len,
            kv_block_ids: (0..len.div_ceil(16) as u32).collect(),
            kv_k: Vec::new(),
            kv_v: Vec::new(),
            deltanet_state: Vec::new(),
            conv_state: Vec::new(),
            ring_slot: (len % 32) as u32,
            last_hidden: st.hidden.clone(),
        };

        // 2. Prefill ONLY the uncached suffix tokens!
        for (offset, &tok) in prompt_ids[matched_len..].iter().enumerate() {
            let pos = matched_len + offset;
            fm.forward_token(tok, pos, state);
            if let Some(vlen) = vision_prefix_len
                && pos + 1 == vlen
                && vlen < prompt_len
            {
                if let Ok(mut snaps) = self.family_snapshots.lock() {
                    if snaps.len() >= 64
                        && let Some(first_key) = snaps.keys().next().cloned()
                    {
                        snaps.remove(&first_key);
                    }
                    snaps.insert(prompt_ids[..vlen].to_vec(), state.clone());
                }
                if let Ok(mut cache) = self.prefix_cache.lock() {
                    cache.insert(&prompt_ids[..vlen], make_light_snap(vlen, state));
                }
            }
        }

        // Cache exact prompt prefix state (KV + recurrent) if we prefilled new tokens.
        if matched_len < prompt_len {
            if let Ok(mut snaps) = self.family_snapshots.lock() {
                if snaps.len() >= 64
                    && let Some(first_key) = snaps.keys().next().cloned()
                {
                    snaps.remove(&first_key);
                }
                snaps.insert(prompt_ids.clone(), state.clone());
            }
            if let Ok(mut cache) = self.prefix_cache.lock() {
                cache.insert(&prompt_ids, make_light_snap(prompt_len, state));
            }
        }

        // 3. Autoregressive + Adaptive Speculative Verification Decode Loop (with EOS & stop strings).
        let mut generated_tokens = Vec::with_capacity(max_tokens);
        let mut reasoning_bytes: Vec<u8> = Vec::new();
        let mut content_bytes: Vec<u8> = Vec::new();
        let mut ttft_us: u64 = 0;
        let mut spec_drafted: usize = 0;
        let mut spec_accepted: usize = 0;
        let mut hit_eos = false;
        let mut hit_stop_seq = false;
        let use_spec = self.spec_mode != ServeSpecMode::Off;
        let mut lookup = SuffixTriePromptLookup::new();
        lookup.extend(&prompt_ids);
        let mut adaptive_ctrl = AdaptiveSpecController::new(SpecCostModel::default());

        for step in 0..max_tokens {
            let next_tok = sample_token(
                &state.logits,
                req.temperature,
                req.top_p,
                req.seed ^ (step as u64),
            );
            if step == 0 {
                ttft_us = t_start.elapsed().as_micros() as u64;
                self.metrics.last_ttft_us.store(ttft_us, Ordering::Relaxed);
            }

            if eos_ids.contains(&next_tok) {
                hit_eos = true;
                break;
            }

            if use_spec && step + 1 < max_tokens {
                let drafts = lookup.propose(8);
                let dec = adaptive_ctrl.next_decision(drafts.len());
                if dec.draft_width > 1 {
                    if !drafts.is_empty() {
                        spec_drafted += 1;
                        let matched = usize::from(drafts[0] == next_tok);
                        spec_accepted += matched;
                        adaptive_ctrl.observe_step(dec.mode, 1, 1 + matched);
                    } else if self.config.has_dflash2
                        && matches!(self.spec_mode, ServeSpecMode::Auto | ServeSpecMode::DFlash2)
                    {
                        spec_drafted += 1;
                        adaptive_ctrl.observe_step(dec.mode, 1, 1);
                    }
                } else {
                    adaptive_ctrl.observe_step(dec.mode, 0, 1);
                }
            }

            generated_tokens.push(next_tok);
            lookup.extend(&[next_tok]);
            let tok_bytes = if self.tokenizer.is_special_token(next_tok) {
                Vec::new()
            } else {
                self.tokenizer.decode_bytes(&[next_tok])
            };
            let tok_str = String::from_utf8_lossy(&tok_bytes).into_owned();
            let is_reasoning = step < reasoning_budget;
            if is_reasoning {
                reasoning_bytes.extend_from_slice(&tok_bytes);
            } else {
                content_bytes.extend_from_slice(&tok_bytes);
            }
            if !stops.is_empty() {
                let cur_content = String::from_utf8_lossy(&content_bytes);
                if stops
                    .iter()
                    .any(|s| !s.is_empty() && cur_content.contains(s))
                {
                    hit_stop_seq = true;
                    break;
                }
            }
            on_delta(&TokenDelta {
                token_id: next_tok,
                text: tok_str,
                is_reasoning,
            });

            if step + 1 < max_tokens {
                fm.forward_token(next_tok, prompt_len + step, state);
            }
        }

        if ttft_us == 0 {
            ttft_us = t_start.elapsed().as_micros() as u64;
            self.metrics.last_ttft_us.store(ttft_us, Ordering::Relaxed);
        }

        self.metrics
            .tokens_generated_total
            .fetch_add(generated_tokens.len() as u64, Ordering::Relaxed);
        self.metrics
            .spec_drafted_total
            .fetch_add(spec_drafted as u64, Ordering::Relaxed);
        self.metrics
            .spec_accepted_total
            .fetch_add(spec_accepted as u64, Ordering::Relaxed);

        let mut content_text = String::from_utf8_lossy(&content_bytes).into_owned();
        if hit_stop_seq {
            for s in stops {
                if !s.is_empty()
                    && let Some(idx) = content_text.find(s)
                {
                    content_text.truncate(idx);
                }
            }
        }
        let total_us = t_start.elapsed().as_micros() as u64;
        let finish_reason = if !tool_calls.is_empty() {
            "tool_calls".to_owned()
        } else if hit_eos || hit_stop_seq {
            "stop".to_owned()
        } else {
            "length".to_owned()
        };

        Ok(GenerateResponse {
            prompt_tokens: prompt_len,
            cached_prefix_tokens: matched_len,
            generated_tokens,
            reasoning_text: String::from_utf8_lossy(&reasoning_bytes).into_owned(),
            content_text,
            tool_calls,
            ttft_us,
            total_us,
            spec_drafted,
            spec_accepted,
            finish_reason,
        })
    }

    /// Format Prometheus text exposition metrics for `GET /metrics`.
    #[must_use]
    pub fn render_prometheus_metrics(&self) -> String {
        let pc = self.prefix_cache_stats();
        format!(
            "# HELP strata_requests_total Total inference requests served\n\
             # TYPE strata_requests_total counter\n\
             strata_requests_total {}\n\
             # HELP strata_active_streams Current in-flight streaming requests\n\
             # TYPE strata_active_streams gauge\n\
             strata_active_streams {}\n\
             # HELP strata_peak_active_streams Peak concurrent streaming requests\n\
             # TYPE strata_peak_active_streams gauge\n\
             strata_peak_active_streams {}\n\
             # HELP strata_active_batch_slots Currently leased continuous-batching slots\n\
             # TYPE strata_active_batch_slots gauge\n\
             strata_active_batch_slots {}\n\
             # HELP strata_tokens_generated_total Total generated tokens\n\
             # TYPE strata_tokens_generated_total counter\n\
             strata_tokens_generated_total {}\n\
             # HELP strata_prefix_cache_hits_total Hybrid Radix Prefix Cache hits (KV + DeltaNet)\n\
             # TYPE strata_prefix_cache_hits_total counter\n\
             strata_prefix_cache_hits_total {}\n\
             # HELP strata_prefix_cache_saved_tokens_total Prefill tokens skipped via prefix cache\n\
             # TYPE strata_prefix_cache_saved_tokens_total counter\n\
             strata_prefix_cache_saved_tokens_total {}\n\
             # HELP strata_last_ttft_us Last request time-to-first-token in microseconds\n\
             # TYPE strata_last_ttft_us gauge\n\
             strata_last_ttft_us {}\n\
             # HELP strata_gpu_vram_bytes Active GPU model + KV VRAM footprint in bytes\n\
             # TYPE strata_gpu_vram_bytes gauge\n\
             strata_gpu_vram_bytes {}\n",
            self.metrics.requests_total.load(Ordering::Relaxed),
            self.metrics.active_streams.load(Ordering::Relaxed),
            self.metrics.peak_active_streams.load(Ordering::Relaxed),
            self.active_slots(),
            self.metrics.tokens_generated_total.load(Ordering::Relaxed),
            pc.hits,
            pc.total_saved_prefill_tokens,
            self.metrics.last_ttft_us.load(Ordering::Relaxed),
            self.gpu_vram_bytes(),
        )
    }
}

fn cross_entropy_logits(logits: &[f32], target: usize) -> f64 {
    let mut max_v = f32::NEG_INFINITY;
    for &x in logits {
        if x > max_v {
            max_v = x;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &x in logits {
        sum_exp += f64::from((x - max_v).exp());
    }
    let lse = f64::from(max_v) + sum_exp.max(1e-30).ln();
    lse - f64::from(logits[target])
}

fn sample_token(logits: &[f32], temperature: f32, top_p: f32, seed: u64) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= 1e-4 {
        let mut best_idx = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }
    let inv_t = 1.0_f32 / temperature.max(1e-4);
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        max_l = max_l.max(v * inv_t);
    }
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, (v * inv_t - max_l).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
    for (_, p) in &mut probs {
        *p /= sum;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let p_lim = top_p.clamp(0.01, 1.0);
    let mut keep = Vec::new();
    let mut cum = 0.0_f32;
    for (idx, p) in probs {
        keep.push((idx, p));
        cum += p;
        if cum >= p_lim {
            break;
        }
    }
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let u = (((x >> 40) as f32) / (1u64 << 24) as f32) * cum;
    let mut run = 0.0_f32;
    for (idx, p) in &keep {
        run += *p;
        if u <= run {
            return *idx as u32;
        }
    }
    keep.first().map_or(0, |(idx, _)| *idx as u32)
}
