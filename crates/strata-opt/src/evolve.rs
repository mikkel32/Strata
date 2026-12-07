//! Milestone 63 — Self-Evolving Compiler Engine (`strata evolve`, `#![forbid(unsafe_code)]`).
//!
//! Thompson-Sampling + Elitist Evolutionary Mutation search over:
//! - Tensor Core tiling (`tile_m`, `tile_n`, `tile_k`)
//! - `Split-K` concurrency (`1, 2, 4, 8`)
//! - Epilogue fusion & PipeLink SRAM/REG chaining
//! - Dataflow PTX fence elision
//! - L2 persistence pinning & `maxrregcount` register-pressure capping
//!
//! Persists winning verified plans into `.strata-cache/evolved_plans.json` keyed by
//! `(workload_name, gpu_name, M, K, N)`.

use std::fs;
use std::path::Path;

/// Candidate compiler schedule / optimization gene evaluated by `strata evolve`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvolveGene {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub split_k: u32,
    pub use_tensor_core: bool,
    pub fuse_epilogue: bool,
    pub enable_pipelink: bool,
    pub elide_fences: bool,
    pub l2_pin_weight: bool,
    pub maxrregcount: u32,
}

impl EvolveGene {
    /// Deliberately conservative Gen-0 unoptimized cold baseline gene (scalar/unfused, no Split-K).
    #[must_use]
    pub const fn cold_baseline() -> Self {
        Self {
            tile_m: 32,
            tile_n: 32,
            tile_k: 16,
            split_k: 1,
            use_tensor_core: false,
            fuse_epilogue: false,
            enable_pipelink: false,
            elide_fences: false,
            l2_pin_weight: false,
            maxrregcount: 0,
        }
    }

    #[must_use]
    pub fn label(&self) -> String {
        format!(
            "{}_{}x{}x{}_sk{}{}{}{}{}_r{}",
            if self.use_tensor_core { "tc" } else { "fp32" },
            self.tile_m,
            self.tile_n,
            self.tile_k,
            self.split_k,
            if self.fuse_epilogue { "_fuse" } else { "" },
            if self.enable_pipelink { "_pl" } else { "" },
            if self.elide_fences { "_fe" } else { "" },
            if self.l2_pin_weight { "_l2" } else { "" },
            self.maxrregcount
        )
    }
}

/// Mutation operator arms governed by Thompson Sampling posteriors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutationArm {
    EnableTensorCoreAndTile,
    TuneSplitK,
    ToggleFusionAndPipeLink,
    ToggleFenceElisionAndL2,
    TuneRegCap,
}

impl MutationArm {
    pub const ALL: [Self; 5] = [
        Self::EnableTensorCoreAndTile,
        Self::TuneSplitK,
        Self::ToggleFusionAndPipeLink,
        Self::ToggleFenceElisionAndL2,
        Self::TuneRegCap,
    ];
}

/// Thompson-Sampling Beta/Gaussian bandit state per mutation operator.
#[derive(Debug, Clone, Copy)]
pub struct ArmPosterior {
    pub arm: MutationArm,
    pub pulls: u32,
    pub sum_reward: f64,
    pub sum_sq: f64,
}

impl ArmPosterior {
    #[must_use]
    pub const fn new(arm: MutationArm) -> Self {
        Self {
            arm,
            pulls: 0,
            sum_reward: 0.0,
            sum_sq: 0.0,
        }
    }

    pub fn update(&mut self, reward: f64) {
        self.pulls += 1;
        self.sum_reward += reward;
        self.sum_sq += reward * reward;
    }

    #[must_use]
    pub fn sample(&self, rng: &mut SplitMix64) -> f64 {
        if self.pulls == 0 {
            // Optimistic prior guarantees every mutation arm is explored in Generation 1!
            return 10.0 + rng.next_unit();
        }
        let mean = self.sum_reward / f64::from(self.pulls);
        let var = ((self.sum_sq / f64::from(self.pulls)) - mean * mean).max(0.05);
        let std = (var / f64::from(self.pulls)).sqrt();
        // Box-Muller normal sample from posterior
        let u1 = rng.next_unit().max(1e-9);
        let u2 = rng.next_unit();
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        mean + std * z
    }
}

/// Deterministic fast PRNG for reproducible evolutionary compiler searches.
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    pub fn pick<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
        let idx = (self.next_u64() as usize) % slice.len();
        &slice[idx]
    }
}

/// Measured evaluation record for one candidate gene.
#[derive(Debug, Clone)]
pub struct EvolveObservation {
    pub generation: usize,
    pub arm: MutationArm,
    pub gene: EvolveGene,
    pub ir_verified: bool,
    pub spills_bytes: u32,
    pub parity_max_err: f32,
    pub measured_us: f64,
    pub accepted: bool,
}

/// Thompson-Sampling Evolutionary Compiler Controller (`strata evolve`).
#[derive(Debug, Clone)]
pub struct SelfEvolvingCompiler {
    rng: SplitMix64,
    pub posteriors: Vec<ArmPosterior>,
    pub best_gene: EvolveGene,
    pub best_us: f64,
    pub baseline_us: f64,
    pub observations: Vec<EvolveObservation>,
}

impl SelfEvolvingCompiler {
    #[must_use]
    pub fn new(seed: u64, baseline_us: f64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
            posteriors: MutationArm::ALL
                .into_iter()
                .map(ArmPosterior::new)
                .collect(),
            best_gene: EvolveGene::cold_baseline(),
            best_us: baseline_us,
            baseline_us,
            observations: Vec::new(),
        }
    }

    /// Select next mutation arm via Thompson Sampling and produce a mutated candidate gene.
    pub fn propose(&mut self) -> (MutationArm, EvolveGene) {
        let mut chosen_idx = 0usize;
        let mut best_sample = f64::NEG_INFINITY;
        for (idx, p) in self.posteriors.iter().enumerate() {
            let s = p.sample(&mut self.rng);
            if s > best_sample {
                best_sample = s;
                chosen_idx = idx;
            }
        }
        let arm = self.posteriors[chosen_idx].arm;
        let mut g = self.best_gene.clone();
        match arm {
            MutationArm::EnableTensorCoreAndTile => {
                g.use_tensor_core = true;
                g.tile_m = *self.rng.pick(&[64, 128]);
                g.tile_n = *self.rng.pick(&[64, 128]);
                g.tile_k = 32;
            }
            MutationArm::TuneSplitK => {
                g.split_k = *self.rng.pick(&[1, 2, 4]);
            }
            MutationArm::ToggleFusionAndPipeLink => {
                g.fuse_epilogue = true;
                g.enable_pipelink = true;
            }
            MutationArm::ToggleFenceElisionAndL2 => {
                g.elide_fences = true;
                g.l2_pin_weight = *self.rng.pick(&[true, false]);
            }
            MutationArm::TuneRegCap => {
                g.maxrregcount = *self.rng.pick(&[0, 64, 96, 128]);
            }
        }
        (arm, g)
    }

    /// Record a live empirical observation and update Thompson posterior + incumbent elite.
    pub fn observe(&mut self, obs: EvolveObservation) {
        let reward = if obs.accepted && obs.measured_us > 0.0 {
            self.baseline_us / obs.measured_us
        } else {
            0.0
        };
        if let Some(p) = self.posteriors.iter_mut().find(|p| p.arm == obs.arm) {
            p.update(reward);
        }
        if obs.accepted && obs.measured_us < self.best_us {
            self.best_us = obs.measured_us;
            self.best_gene = obs.gene.clone();
        }
        self.observations.push(obs);
    }

    #[must_use]
    pub fn speedup(&self) -> f64 {
        if self.best_us > 0.0 {
            self.baseline_us / self.best_us
        } else {
            1.0
        }
    }
}

/// Persistent entry saved into `.strata-cache/evolved_plans.json`.
#[derive(Debug, Clone)]
pub struct EvolvedPlanRecord {
    pub workload: String,
    pub gpu_name: String,
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub baseline_us: f64,
    pub evolved_us: f64,
    pub speedup: f64,
    pub winning_gene: String,
    pub generations: usize,
    pub spills_bytes: u32,
    pub parity_max_err: f32,
}

/// Save a list of evolved plans cleanly as structured JSON in `.strata-cache/evolved_plans.json`.
pub fn save_evolved_plans_json(path: &Path, records: &[EvolvedPlanRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create cache dir: {e}"))?;
    }
    let mut json = String::from("{\n  \"version\": 1,\n  \"evolved_plans\": [\n");
    for (idx, r) in records.iter().enumerate() {
        let comma = if idx + 1 < records.len() { "," } else { "" };
        let esc_w = r.workload.replace('\\', "\\\\").replace('"', "\\\"");
        let esc_g = r.gpu_name.replace('\\', "\\\\").replace('"', "\\\"");
        json.push_str(&format!(
            "    {{\"workload\":\"{esc_w}\",\"gpu\":\"{esc_g}\",\"shape\":[{},{},{}],\"baseline_us\":{:.2},\"evolved_us\":{:.2},\"speedup\":{:.3},\"winning_gene\":\"{}\",\"generations\":{},\"spills_bytes\":{},\"parity_max_err\":{:.6e}}}{comma}\n",
            r.m,
            r.k,
            r.n,
            r.baseline_us,
            r.evolved_us,
            r.speedup,
            r.winning_gene,
            r.generations,
            r.spills_bytes,
            r.parity_max_err
        ));
    }
    json.push_str("  ]\n}\n");
    fs::write(path, json).map_err(|e| format!("failed to write `{}`: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thompson_sampling_evolver_converges_to_faster_gene() {
        let mut evo = SelfEvolvingCompiler::new(63, 1000.0);
        for gen_idx in 0..8 {
            let (arm, gene) = evo.propose();
            let us = if gene.use_tensor_core && gene.fuse_epilogue {
                250.0
            } else if gene.use_tensor_core {
                380.0
            } else {
                950.0
            };
            evo.observe(EvolveObservation {
                generation: gen_idx,
                arm,
                gene,
                ir_verified: true,
                spills_bytes: 0,
                parity_max_err: 1e-5,
                measured_us: us,
                accepted: true,
            });
        }
        assert!(evo.speedup() >= 2.5, "speedup={}", evo.speedup());
    }
}
