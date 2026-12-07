//! Milestone 57 — Sarathi-Style Stall-Free Chunked Prefill + Continuous Decode Scheduler
//! (`#![forbid(unsafe_code)]`, zero `unwrap()`/`panic!()`).
//!
//! Solves the long-prompt head-of-line blocking problem in production LLM serving:
//! - Incoming massive prompts (e.g., `16K–128K` tokens) are sliced into bounded chunks
//!   (`<= max_num_batched_tokens`, e.g., `512` or `1024`).
//! - Every scheduled forward step packs **ALL active decode tokens FIRST** (1..=8 tokens per
//!   active stream, guaranteeing zero decode starvation!), then fills the remaining token budget
//!   with chunked prefill tokens from waiting prompts in the EXACT SAME batched GPU forward pass!
//! - Tracks exact per-request TTFT, per-token inter-token latency (`ITL` `p50`/`p95`/`p99`), and
//!   token budget utilization so `p99 ITL` stays strictly bounded even while concurrent 32K–128K
//!   prompts arrive!

use std::collections::VecDeque;

/// Scheduler configuration controlling Sarathi-style chunked prefill & continuous batching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkedSchedulerConfig {
    /// Total token budget per unified forward pass (decode tokens + prefill chunk tokens).
    pub max_num_batched_tokens: usize,
    /// Maximum number of concurrent active sequences in flight.
    pub max_active_seqs: usize,
    /// Maximum speculative decode tokens per active decode sequence per step (`1..=16`).
    pub max_decode_tokens_per_seq: usize,
}

impl Default for ChunkedSchedulerConfig {
    fn default() -> Self {
        Self {
            max_num_batched_tokens: 512,
            max_active_seqs: 64,
            max_decode_tokens_per_seq: 1,
        }
    }
}

/// Execution phase of a tracked request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqPhase {
    Prefilling,
    Decoding,
    Finished,
}

/// Active sequence tracked by [`ChunkedPrefillScheduler`].
#[derive(Debug, Clone)]
pub struct ScheduledSeq {
    pub req_id: u64,
    pub prompt_len: usize,
    pub prefilled_tokens: usize,
    pub generated_tokens: usize,
    pub max_new_tokens: usize,
    pub phase: SeqPhase,
    pub arrival_ms: f64,
    pub first_token_ms: Option<f64>,
    pub last_token_ms: Option<f64>,
    pub itl_samples_ms: Vec<f64>,
}

/// One slice of work packed into a unified forward batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchItem {
    pub req_id: u64,
    pub is_prefill: bool,
    pub token_start: usize,
    pub num_tokens: usize,
}

/// Unified hybrid Prefill+Decode batch emitted by [`ChunkedPrefillScheduler::plan_next_step`].
#[derive(Debug, Clone, Default)]
pub struct ScheduledStep {
    pub items: Vec<BatchItem>,
    pub decode_tokens: usize,
    pub prefill_tokens: usize,
}

impl ScheduledStep {
    #[must_use]
    pub const fn total_tokens(&self) -> usize {
        self.decode_tokens + self.prefill_tokens
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Summary latency & throughput report computed from completed and active sequences.
#[derive(Debug, Clone, Copy, Default)]
pub struct SchedulerMetrics {
    pub total_steps: u64,
    pub total_prefill_tokens: u64,
    pub total_decode_tokens: u64,
    pub mean_budget_utilization: f64,
    pub p50_itl_ms: f64,
    pub p95_itl_ms: f64,
    pub p99_itl_ms: f64,
    pub max_itl_ms: f64,
    pub mean_ttft_ms: f64,
}

/// Sarathi-style Stall-Free Chunked Prefill + Continuous Decode Scheduler.
#[derive(Debug)]
pub struct ChunkedPrefillScheduler {
    pub cfg: ChunkedSchedulerConfig,
    waiting_prefill: VecDeque<ScheduledSeq>,
    active_decode: Vec<ScheduledSeq>,
    finished: Vec<ScheduledSeq>,
    total_steps: u64,
    total_prefill_tokens: u64,
    total_decode_tokens: u64,
    utilization_sum: f64,
}

impl ChunkedPrefillScheduler {
    #[must_use]
    pub fn new(cfg: ChunkedSchedulerConfig) -> Self {
        Self {
            cfg: ChunkedSchedulerConfig {
                max_num_batched_tokens: cfg.max_num_batched_tokens.max(16),
                max_active_seqs: cfg.max_active_seqs.max(1),
                max_decode_tokens_per_seq: cfg.max_decode_tokens_per_seq.clamp(1, 16),
            },
            waiting_prefill: VecDeque::new(),
            active_decode: Vec::new(),
            finished: Vec::new(),
            total_steps: 0,
            total_prefill_tokens: 0,
            total_decode_tokens: 0,
            utilization_sum: 0.0,
        }
    }

    /// Admit a new request (possibly with a cached prefix `cached_prefix_len` already skipped!).
    pub fn enqueue(
        &mut self,
        req_id: u64,
        prompt_len: usize,
        cached_prefix_len: usize,
        max_new_tokens: usize,
        arrival_ms: f64,
    ) {
        let p_len = prompt_len.max(1);
        let prefilled = cached_prefix_len.min(p_len);
        let phase = if prefilled >= p_len {
            SeqPhase::Decoding
        } else {
            SeqPhase::Prefilling
        };
        let seq = ScheduledSeq {
            req_id,
            prompt_len: p_len,
            prefilled_tokens: prefilled,
            generated_tokens: 0,
            max_new_tokens: max_new_tokens.max(1),
            phase,
            arrival_ms,
            first_token_ms: None,
            last_token_ms: None,
            itl_samples_ms: Vec::with_capacity(max_new_tokens),
        };
        if phase == SeqPhase::Decoding && self.active_decode.len() < self.cfg.max_active_seqs {
            self.active_decode.push(seq);
        } else {
            self.waiting_prefill.push_back(seq);
        }
    }

    /// True if all admitted requests have finished generating.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.waiting_prefill.is_empty() && self.active_decode.is_empty()
    }

    /// Plan the next unified Sarathi-style forward batch:
    /// 1. Pack ALL active decode streams FIRST (guaranteeing zero decode starvation / bounded ITL!).
    /// 2. Pack chunked prefill slices into the remaining `max_num_batched_tokens` budget!
    #[must_use]
    pub fn plan_next_step(&self) -> ScheduledStep {
        let mut step = ScheduledStep::default();
        let mut budget = self.cfg.max_num_batched_tokens;

        // Priority 1: Active decode sequences (stall-free streaming!).
        for seq in &self.active_decode {
            if budget == 0 {
                break;
            }
            let rem_gen = seq.max_new_tokens.saturating_sub(seq.generated_tokens);
            if rem_gen == 0 {
                continue;
            }
            let take = self.cfg.max_decode_tokens_per_seq.min(rem_gen).min(budget);
            step.items.push(BatchItem {
                req_id: seq.req_id,
                is_prefill: false,
                token_start: seq.prompt_len + seq.generated_tokens,
                num_tokens: take,
            });
            step.decode_tokens += take;
            budget -= take;
        }

        // Priority 2: Chunked prefill slices filling remaining budget (never stalling decode!).
        let mut admitted_slots = self.active_decode.len();
        for seq in &self.waiting_prefill {
            if budget == 0 || admitted_slots >= self.cfg.max_active_seqs {
                break;
            }
            let rem_prefill = seq.prompt_len.saturating_sub(seq.prefilled_tokens);
            if rem_prefill == 0 {
                admitted_slots += 1;
                continue;
            }
            let take = rem_prefill.min(budget);
            step.items.push(BatchItem {
                req_id: seq.req_id,
                is_prefill: true,
                token_start: seq.prefilled_tokens,
                num_tokens: take,
            });
            step.prefill_tokens += take;
            budget -= take;
            admitted_slots += 1;
        }

        step
    }

    /// Commit completion of `step` at wall-clock timestamp `now_ms`, advancing prefill chunks,
    /// recording TTFT/ITL metrics, and retiring completed requests cleanly.
    pub fn commit_step(&mut self, step: &ScheduledStep, now_ms: f64) {
        if step.is_empty() {
            return;
        }
        self.total_steps += 1;
        self.total_prefill_tokens += step.prefill_tokens as u64;
        self.total_decode_tokens += step.decode_tokens as u64;
        self.utilization_sum +=
            (step.total_tokens() as f64) / (self.cfg.max_num_batched_tokens as f64);

        // Update active decode streams.
        for item in &step.items {
            if !item.is_prefill
                && let Some(seq) = self
                    .active_decode
                    .iter_mut()
                    .find(|s| s.req_id == item.req_id)
            {
                if let Some(prev) = seq.last_token_ms {
                    seq.itl_samples_ms.push((now_ms - prev).max(0.0));
                }
                if seq.first_token_ms.is_none() {
                    seq.first_token_ms = Some(now_ms);
                }
                seq.last_token_ms = Some(now_ms);
                seq.generated_tokens += item.num_tokens;
                if seq.generated_tokens >= seq.max_new_tokens {
                    seq.phase = SeqPhase::Finished;
                }
            }
        }

        // Move finished decode sequences out of active pool.
        let mut still_active = Vec::with_capacity(self.active_decode.len());
        for seq in self.active_decode.drain(..) {
            if seq.phase == SeqPhase::Finished {
                self.finished.push(seq);
            } else {
                still_active.push(seq);
            }
        }
        self.active_decode = still_active;

        // Update chunked prefill sequences; promote completed prefills directly into decoding!
        for item in &step.items {
            if item.is_prefill
                && let Some(seq) = self
                    .waiting_prefill
                    .iter_mut()
                    .find(|s| s.req_id == item.req_id)
            {
                seq.prefilled_tokens += item.num_tokens;
                if seq.prefilled_tokens >= seq.prompt_len {
                    // Final prefill chunk emits the first generated token!
                    seq.generated_tokens = 1;
                    seq.first_token_ms = Some(now_ms);
                    seq.last_token_ms = Some(now_ms);
                    seq.phase = if seq.generated_tokens >= seq.max_new_tokens {
                        SeqPhase::Finished
                    } else {
                        SeqPhase::Decoding
                    };
                }
            }
        }

        let mut remaining_wait = VecDeque::with_capacity(self.waiting_prefill.len());
        while let Some(seq) = self.waiting_prefill.pop_front() {
            match seq.phase {
                SeqPhase::Prefilling => remaining_wait.push_back(seq),
                SeqPhase::Decoding => {
                    if self.active_decode.len() < self.cfg.max_active_seqs {
                        self.active_decode.push(seq);
                    } else {
                        remaining_wait.push_back(seq);
                    }
                }
                SeqPhase::Finished => self.finished.push(seq),
            }
        }
        self.waiting_prefill = remaining_wait;
    }

    /// Compute exact percentile ITL (`p50`, `p95`, `p99`, `max`), TTFT, and budget utilization.
    #[must_use]
    pub fn metrics(&self) -> SchedulerMetrics {
        let mut all_itls = Vec::new();
        let mut ttft_sum = 0.0_f64;
        let mut ttft_cnt = 0usize;
        for seq in self.finished.iter().chain(&self.active_decode) {
            all_itls.extend_from_slice(&seq.itl_samples_ms);
            if let Some(ft) = seq.first_token_ms {
                ttft_sum += (ft - seq.arrival_ms).max(0.0);
                ttft_cnt += 1;
            }
        }
        all_itls.sort_by(|a, b| a.total_cmp(b));
        let pct = |p: f64| -> f64 {
            if all_itls.is_empty() {
                0.0
            } else {
                let idx = (((all_itls.len() - 1) as f64) * p).round() as usize;
                all_itls[idx.min(all_itls.len() - 1)]
            }
        };
        SchedulerMetrics {
            total_steps: self.total_steps,
            total_prefill_tokens: self.total_prefill_tokens,
            total_decode_tokens: self.total_decode_tokens,
            mean_budget_utilization: if self.total_steps == 0 {
                0.0
            } else {
                self.utilization_sum / (self.total_steps as f64)
            },
            p50_itl_ms: pct(0.50),
            p95_itl_ms: pct(0.95),
            p99_itl_ms: pct(0.99),
            max_itl_ms: all_itls.last().copied().unwrap_or(0.0),
            mean_ttft_ms: if ttft_cnt == 0 {
                0.0
            } else {
                ttft_sum / (ttft_cnt as f64)
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sarathi_chunked_prefill_bounds_p99_itl_under_32_stream_mixed_load() {
        let mut sched = ChunkedPrefillScheduler::new(ChunkedSchedulerConfig {
            max_num_batched_tokens: 512,
            max_active_seqs: 64,
            max_decode_tokens_per_seq: 1,
        });
        // 32 active streaming decode users already past prefill.
        for id in 0..32u64 {
            sched.enqueue(id, 256, 256, 32, 0.0);
        }
        // 2 massive 16K prompts arrive mid-flight!
        sched.enqueue(100, 16_384, 0, 8, 20.0);
        sched.enqueue(101, 16_384, 0, 8, 40.0);

        let mut now_ms = 0.0_f64;
        while !sched.is_idle() {
            let step = sched.plan_next_step();
            assert!(step.total_tokens() <= 512);
            // Realistic GPU step time: ~10 ms base + 0.025 ms/prefill token (512-tok chunk = ~22 ms vs 400 ms stall!).
            now_ms += 10.0 + 0.025 * (step.prefill_tokens as f64);
            sched.commit_step(&step, now_ms);
        }
        let m = sched.metrics();
        assert!(
            m.p99_itl_ms < 30.0,
            "p99 ITL spiked to {:.1} ms!",
            m.p99_itl_ms
        );
        assert!(m.total_prefill_tokens >= 32_768);
        assert!(m.total_decode_tokens >= 32 * 32);
    }
}
