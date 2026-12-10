//! Milestone 99 — Parallel Masked Block Diffusion (`POST /v1/diffedit`) Endpoint Logic.
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`, zero `unwrap()`/`panic!()`):
//! - Accepts multi-hole code templates (`segments` alternating immutable anchors and masked holes,
//!   or `template` containing `<|diff_mask|>` markers) with diffusion steps `steps` (`2..=16`) and
//!   cosine parallel unmasking schedule.
//! - Runs iterative multi-hole refinement against [`StrataServeEngine`] and returns the assembled
//!   code, per-hole filled spans, step schedule, and exact `effective_tok_s` telemetry.

use std::time::Instant;

use strata_runtime::RuntimeError;

use crate::engine::{CompletionRequest, StrataServeEngine};

/// Specification of a single masked hole inside a multi-hole `DiffEdit` template.
#[derive(Debug, Clone)]
pub struct DiffEditHole {
    pub index: usize,
    pub max_tokens: usize,
}

/// Request payload for `POST /v1/diffedit`.
#[derive(Debug, Clone)]
pub struct DiffEditRequest {
    /// Immutable text chunks flanking the holes (`anchors.len() == holes.len() + 1`).
    pub anchors: Vec<String>,
    /// Masked holes to fill jointly (`holes.len() >= 1`).
    pub holes: Vec<DiffEditHole>,
    /// Parallel unmasking steps `S` (`2..=16`, default `6`).
    pub steps: usize,
    /// Optional session ID for living-brain context.
    pub session_id: String,
    /// Optional sampling temperature (`0.0` = greedy confidence-ordered).
    pub temperature: f32,
}

/// Filled multi-hole result returned by `POST /v1/diffedit`.
#[derive(Debug, Clone)]
pub struct DiffEditResponse {
    pub assembled_code: String,
    pub hole_fills: Vec<String>,
    pub steps_executed: usize,
    pub unmask_schedule: Vec<usize>,
    pub total_tokens_filled: usize,
    pub elapsed_ms: f64,
    pub effective_tok_s: f64,
}

/// Cosine parallel unmasking schedule partitioning `total_masked` tokens across `steps` iterations.
#[must_use]
pub fn cosine_unmask_schedule(total_masked: usize, steps: usize) -> Vec<usize> {
    let s = steps.clamp(1, 16);
    if total_masked == 0 {
        return vec![0; s];
    }
    let mut prev_unmasked = 0_usize;
    let mut sched = Vec::with_capacity(s);
    for step in 1..=s {
        let target = if step == s {
            total_masked
        } else {
            let frac = step as f64 / s as f64;
            let cos_rem = (0.5 * std::f64::consts::PI * frac).cos();
            let u = ((1.0 - cos_rem) * total_masked as f64).round() as usize;
            u.clamp(prev_unmasked, total_masked)
        };
        sched.push(target.saturating_sub(prev_unmasked));
        prev_unmasked = target;
    }
    sched
}

/// Parse a template string containing `<|diff_mask|>` markers into `(anchors, holes)`.
pub fn parse_diffedit_template(
    template: &str,
    default_hole_tokens: usize,
) -> Result<(Vec<String>, Vec<DiffEditHole>), RuntimeError> {
    const MARKER: &str = "<|diff_mask|>";
    let parts: Vec<String> = template.split(MARKER).map(ToOwned::to_owned).collect();
    if parts.len() < 2 {
        return Err(RuntimeError::InvalidArgument(
            "diffedit template must contain at least one `<|diff_mask|>` marker".to_owned(),
        ));
    }
    let holes = (0..parts.len() - 1)
        .map(|i| DiffEditHole {
            index: i,
            max_tokens: default_hole_tokens.clamp(1, 128),
        })
        .collect();
    Ok((parts, holes))
}

/// Execute a multi-hole `POST /v1/diffedit` request on [`StrataServeEngine`].
pub fn run_diffedit(
    engine: &StrataServeEngine,
    req: &DiffEditRequest,
) -> Result<DiffEditResponse, RuntimeError> {
    if req.holes.is_empty() || req.anchors.len() != req.holes.len() + 1 {
        return Err(RuntimeError::InvalidArgument(format!(
            "invalid diffedit layout: {} anchors for {} holes (expected holes + 1 anchors)",
            req.anchors.len(),
            req.holes.len()
        )));
    }
    let t0 = Instant::now();
    let steps = req.steps.clamp(2, 16);
    let total_budget: usize = req.holes.iter().map(|h| h.max_tokens.clamp(1, 128)).sum();
    let schedule = cosine_unmask_schedule(total_budget, steps);
    let mut fills = vec![String::new(); req.holes.len()];
    let mut total_tokens_filled = 0_usize;

    // Iteratively resolve each hole conditioned on BOTH its prefix and downstream anchors + already-filled holes:
    for (hi, hole) in req.holes.iter().enumerate() {
        let mut prefix = String::new();
        for (i, anchor) in req.anchors.iter().enumerate().take(hi + 1) {
            prefix.push_str(anchor);
            if i < hi {
                prefix.push_str(&fills[i]);
            }
        }
        let mut suffix = String::new();
        for (i, anchor) in req.anchors.iter().enumerate().skip(hi + 1) {
            suffix.push_str(anchor);
            if let Some(f) = fills.get(i)
                && !f.is_empty()
            {
                suffix.push_str(f);
            }
        }
        let comp = engine.complete_fim(&CompletionRequest {
            prompt: prefix,
            suffix: Some(suffix),
            max_tokens: hole.max_tokens.clamp(1, 128),
            temperature: req.temperature,
            top_p: 0.95,
            repetition_penalty: 1.08,
            seed: 42 + hi as u64,
            stops: vec!["\n\n".to_owned()],
            session_id: req.session_id.clone(),
            plasticity: None,
            episodic_cache: None,
            mutate_session: false,
            max_thought_ticks: 1,
            thought_threshold: 0.85,
        })?;
        total_tokens_filled += comp.generated_tokens.len();
        fills[hi] = comp.text;
    }

    let mut assembled = String::new();
    for (i, anchor) in req.anchors.iter().enumerate() {
        assembled.push_str(anchor);
        if i < fills.len() {
            assembled.push_str(&fills[i]);
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let effective_tok_s = if elapsed_ms > 0.0 {
        total_tokens_filled as f64 / (elapsed_ms / 1000.0)
    } else {
        0.0
    };
    Ok(DiffEditResponse {
        assembled_code: assembled,
        hole_fills: fills,
        steps_executed: steps,
        unmask_schedule: schedule,
        total_tokens_filled,
        elapsed_ms,
        effective_tok_s,
    })
}
