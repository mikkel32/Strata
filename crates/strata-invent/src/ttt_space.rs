//! Milestone 86 — Symbolic Living-Weight Plasticity Discovery Space (`strata invent --mode ttt-plasticity`).
//!
//! Pure-safe (`#![forbid(unsafe_code)]`) typed plasticity AST, 128-bit algebraic canonicalizer &
//! structural deduplicator, stability contract checker, deterministic candidate generator (`>= 80`
//! strictly unique rules), and verified `.str` exporter (`std/invented/genesis_plasticity_v1.str`).
//!
//! Explores four orthogonal differentiable plasticity axes executed inside `30 KiB` / `46.5 KiB` SRAM:
//!   1. **Nonlinear Error Shaping (`ErrorClipRule`):** raw MSE vs smooth Huber-tanh `(1/c)*tanh(c*e)`.
//!   2. **Surprise-Modulated LR (`SurpriseLrRule`):** static vs surprise-gated `1 + gamma*(tanh(beta*rms(e)) - 0.5)`.
//!   3. **Momentum-Coupled Spectral Preconditioning (`SpectralRule`):** SGD-Mom, pure Muon NS-2, or
//!      continuous spectral blend `U = (1 - rho)*M' + rho*NS_2(M')`.
//!   4. **Dual Fast/Slow Synaptic Consolidation (`SynapseAnchorRule`):** decay toward `0` vs elastic
//!      consolidation toward meta-learned slow prior `W_0`: `W' = lam*W + kappa*(1 - lam)*W_0 - eta_eff*U`.

use std::collections::HashSet;
use std::fmt::{self, Write};

use strata_ir::{Module, lower_program, verify as verify_ir};
use strata_syntax::parse;
use strata_types::check_program;

use crate::canonical::CanonicalHash;
use crate::emit_str::InventEmitError;
use crate::search::DeterministicRng;

/// Inner activation architecture of the SRAM-resident nonlinear fast-weight MLP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TttActRule {
    SiluMlp = 0,
    SwiGlu = 1,
}

impl TttActRule {
    pub const ALL: &'static [Self] = &[Self::SiluMlp, Self::SwiGlu];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SiluMlp => "ttt_mlp_silu",
            Self::SwiGlu => "ttt_swiglu",
        }
    }
}

/// Nonlinear inner reconstruction error shaping rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ErrorClipRule {
    /// Raw squared error gradient `d2 = e / B_c` (`c = 0`).
    RawMse = 0,
    /// Smooth Huber-tanh error clipping `d2 = tanh(c * e) / (c * B_c)` (`c > 0`).
    TanhClip = 1,
}

impl ErrorClipRule {
    pub const ALL: &'static [Self] = &[Self::RawMse, Self::TanhClip];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::RawMse => "raw_mse",
            Self::TanhClip => "tanh_clip",
        }
    }
}

/// Surprise-modulated fast-weight learning rate schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SurpriseLrRule {
    /// Constant chunk LR (`gamma = 0`).
    Static = 0,
    /// Surprise-modulated LR `eta * (1 + gamma * (tanh(beta * rms(e)) - 0.5))`.
    SurpriseModulated = 1,
}

impl SurpriseLrRule {
    pub const ALL: &'static [Self] = &[Self::Static, Self::SurpriseModulated];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Static => "static_lr",
            Self::SurpriseModulated => "surprise_lr",
        }
    }
}

/// Momentum-coupled spectral preconditioning mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SpectralRule {
    /// Pure SGD-Momentum (`rho = 0`).
    SgdMom = 0,
    /// Pure 2-step Newton-Schulz Muon (`rho = 1`).
    MuonNs2 = 1,
    /// Hybrid spectral blend `U = (1 - rho)*M' + rho*NS_2(M')` (`0 < rho < 1`).
    HybridSpectral = 2,
}

impl SpectralRule {
    pub const ALL: &'static [Self] = &[Self::SgdMom, Self::MuonNs2, Self::HybridSpectral];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SgdMom => "sgd_mom",
            Self::MuonNs2 => "muon_ns2",
            Self::HybridSpectral => "hybrid_spectral",
        }
    }
}

/// Dual fast/slow synaptic consolidation anchor mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SynapseAnchorRule {
    /// Standard zero-centered weight decay (`kappa = 0`).
    ZeroDecay = 0,
    /// Dual-synapse consolidation back toward slow meta-prior `W_0` (`kappa > 0`).
    SlowPriorAnchor = 1,
}

impl SynapseAnchorRule {
    pub const ALL: &'static [Self] = &[Self::ZeroDecay, Self::SlowPriorAnchor];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ZeroDecay => "zero_decay",
            Self::SlowPriorAnchor => "dual_synapse_anchor",
        }
    }
}

/// Complete typed, canonicalizable Living-Weight Plasticity Equation.
#[derive(Debug, Clone, PartialEq)]
pub struct TttPlasticityEquation {
    pub act_rule: TttActRule,
    pub err_rule: ErrorClipRule,
    pub surp_rule: SurpriseLrRule,
    pub spec_rule: SpectralRule,
    pub anchor_rule: SynapseAnchorRule,
    /// Momentum decay `mu in [0.0, 0.95]`.
    pub mu: f32,
    /// Smooth tanh error clipping gain `c in [0.0, 3.0]` (`0.0` iff `RawMse`).
    pub err_clip_c: f32,
    /// Surprise modulation depth `gamma in [0.0, 1.8]` (`0.0` iff `Static`).
    pub surp_gamma: f32,
    /// Surprise RMS sensitivity `beta in [0.5, 4.0]` (`1.0` canonicalized when `Static`).
    pub surp_beta: f32,
    /// Spectral orthogonalization blend `rho in [0.0, 1.0]`.
    pub spec_rho: f32,
    /// Dual fast/slow synaptic consolidation strength `kappa in [0.0, 1.0]`.
    pub anchor_kappa: f32,
}

impl TttPlasticityEquation {
    /// Standard `TTT-MLP + SGD-Mom` baseline.
    #[must_use]
    pub const fn baseline_ttt_sgd() -> Self {
        Self {
            act_rule: TttActRule::SiluMlp,
            err_rule: ErrorClipRule::RawMse,
            surp_rule: SurpriseLrRule::Static,
            spec_rule: SpectralRule::SgdMom,
            anchor_rule: SynapseAnchorRule::ZeroDecay,
            mu: 0.70,
            err_clip_c: 0.0,
            surp_gamma: 0.0,
            surp_beta: 1.0,
            spec_rho: 0.0,
            anchor_kappa: 0.0,
        }
    }

    /// Standard `TTT-SwiGLU + MuonNS2` baseline.
    #[must_use]
    pub const fn baseline_ttt_muon() -> Self {
        Self {
            act_rule: TttActRule::SwiGlu,
            err_rule: ErrorClipRule::RawMse,
            surp_rule: SurpriseLrRule::Static,
            spec_rule: SpectralRule::MuonNs2,
            anchor_rule: SynapseAnchorRule::ZeroDecay,
            mu: 0.70,
            err_clip_c: 0.0,
            surp_gamma: 0.0,
            surp_beta: 1.0,
            spec_rho: 1.0,
            anchor_kappa: 0.0,
        }
    }

    /// Construct from raw FFI/Python mode + float parameter arrays.
    #[must_use]
    pub fn from_raw(act_mode: u32, params: [f32; 6]) -> Self {
        let act_rule = if act_mode == 1 {
            TttActRule::SwiGlu
        } else {
            TttActRule::SiluMlp
        };
        let mu = params[0].clamp(0.0, 0.95);
        let err_clip_c = params[1].clamp(0.0, 3.0);
        let surp_gamma = params[2].clamp(0.0, 1.8);
        let surp_beta = params[3].clamp(0.5, 4.0);
        let spec_rho = params[4].clamp(0.0, 1.0);
        let anchor_kappa = params[5].clamp(0.0, 1.0);
        Self {
            act_rule,
            err_rule: if err_clip_c > 1e-3 {
                ErrorClipRule::TanhClip
            } else {
                ErrorClipRule::RawMse
            },
            surp_rule: if surp_gamma > 1e-3 {
                SurpriseLrRule::SurpriseModulated
            } else {
                SurpriseLrRule::Static
            },
            spec_rule: if spec_rho <= 1e-3 {
                SpectralRule::SgdMom
            } else if spec_rho >= 1.0 - 1e-3 {
                SpectralRule::MuonNs2
            } else {
                SpectralRule::HybridSpectral
            },
            anchor_rule: if anchor_kappa > 1e-3 {
                SynapseAnchorRule::SlowPriorAnchor
            } else {
                SynapseAnchorRule::ZeroDecay
            },
            mu,
            err_clip_c,
            surp_gamma,
            surp_beta,
            spec_rho,
            anchor_kappa,
        }
        .canonicalize()
    }

    /// Algebraic canonicalization: collapses dead/equivalent parameterizations so structurally
    /// identical plasticity laws always map to the exact same canonical representation & hash!
    #[must_use]
    pub fn canonicalize(&self) -> Self {
        let q = |v: f32| (v * 20.0).round() / 20.0; // 0.05 grid canonicalization
        let mu = q(self.mu.clamp(0.0, 0.95));
        let (err_rule, err_clip_c) = match self.err_rule {
            ErrorClipRule::RawMse => (ErrorClipRule::RawMse, 0.0),
            ErrorClipRule::TanhClip => {
                let c = q(self.err_clip_c.clamp(0.0, 3.0));
                if c < 0.05 {
                    (ErrorClipRule::RawMse, 0.0)
                } else {
                    (ErrorClipRule::TanhClip, c)
                }
            }
        };
        let (surp_rule, surp_gamma, surp_beta) = match self.surp_rule {
            SurpriseLrRule::Static => (SurpriseLrRule::Static, 0.0, 1.0),
            SurpriseLrRule::SurpriseModulated => {
                let g = q(self.surp_gamma.clamp(0.0, 1.8));
                if g < 0.05 {
                    (SurpriseLrRule::Static, 0.0, 1.0)
                } else {
                    (
                        SurpriseLrRule::SurpriseModulated,
                        g,
                        q(self.surp_beta.clamp(0.5, 4.0)),
                    )
                }
            }
        };
        let (spec_rule, spec_rho) = match self.spec_rule {
            SpectralRule::SgdMom => (SpectralRule::SgdMom, 0.0),
            SpectralRule::MuonNs2 => (SpectralRule::MuonNs2, 1.0),
            SpectralRule::HybridSpectral => {
                let r = q(self.spec_rho.clamp(0.0, 1.0));
                if r < 0.05 {
                    (SpectralRule::SgdMom, 0.0)
                } else if r > 0.95 {
                    (SpectralRule::MuonNs2, 1.0)
                } else {
                    (SpectralRule::HybridSpectral, r)
                }
            }
        };
        let (anchor_rule, anchor_kappa) = match self.anchor_rule {
            SynapseAnchorRule::ZeroDecay => (SynapseAnchorRule::ZeroDecay, 0.0),
            SynapseAnchorRule::SlowPriorAnchor => {
                let k = q(self.anchor_kappa.clamp(0.0, 1.0));
                if k < 0.05 {
                    (SynapseAnchorRule::ZeroDecay, 0.0)
                } else {
                    (SynapseAnchorRule::SlowPriorAnchor, k)
                }
            }
        };
        Self {
            act_rule: self.act_rule,
            err_rule,
            surp_rule,
            spec_rule,
            anchor_rule,
            mu,
            err_clip_c,
            surp_gamma,
            surp_beta,
            spec_rho,
            anchor_kappa,
        }
    }

    /// Enforce static numerical stability contract (strictly bounded surprise factor, non-exploding
    /// momentum, and valid convex consolidation weight).
    pub fn verify_stability(&self) -> Result<(), String> {
        if !(0.0..=0.95).contains(&self.mu) {
            return Err(format!("momentum mu={} outside [0, 0.95]", self.mu));
        }
        if !(0.0..=3.0).contains(&self.err_clip_c) {
            return Err(format!("err_clip_c={} outside [0, 3.0]", self.err_clip_c));
        }
        if !(0.0..=1.8).contains(&self.surp_gamma) {
            return Err(format!(
                "surp_gamma={} outside [0, 1.8] (must guarantee strictly positive LR factor!)",
                self.surp_gamma
            ));
        }
        if !(0.0..=1.0).contains(&self.spec_rho) {
            return Err(format!("spec_rho={} outside [0, 1]", self.spec_rho));
        }
        if !(0.0..=1.0).contains(&self.anchor_kappa) {
            return Err(format!("anchor_kappa={} outside [0, 1]", self.anchor_kappa));
        }
        Ok(())
    }

    /// 128-bit FNV-1a structural hash of the canonicalized plasticity equation.
    #[must_use]
    pub fn canonical_hash(&self) -> CanonicalHash {
        let c = self.canonicalize();
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
        let mix = |a: &mut u64, b: &mut u64, v: u64| {
            *a ^= v;
            *a = a.wrapping_mul(0x0000_0100_0000_01b3);
            *b ^= v.rotate_left(29) ^ 0x9e37_79b9_7f4a_7c15;
            *b = b.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(&mut h1, &mut h2, c.act_rule as u64);
        mix(&mut h1, &mut h2, c.err_rule as u64);
        mix(&mut h1, &mut h2, c.surp_rule as u64);
        mix(&mut h1, &mut h2, c.spec_rule as u64);
        mix(&mut h1, &mut h2, c.anchor_rule as u64);
        mix(&mut h1, &mut h2, u64::from(c.mu.to_bits()));
        mix(&mut h1, &mut h2, u64::from(c.err_clip_c.to_bits()));
        mix(&mut h1, &mut h2, u64::from(c.surp_gamma.to_bits()));
        mix(&mut h1, &mut h2, u64::from(c.surp_beta.to_bits()));
        mix(&mut h1, &mut h2, u64::from(c.spec_rho.to_bits()));
        mix(&mut h1, &mut h2, u64::from(c.anchor_kappa.to_bits()));
        CanonicalHash((u128::from(h1) << 64) | u128::from(h2))
    }

    /// Export raw `[mu, err_clip_c, surp_gamma, surp_beta, spec_rho, anchor_kappa]` array.
    #[must_use]
    pub const fn to_param_array(&self) -> [f32; 6] {
        [
            self.mu,
            self.err_clip_c,
            self.surp_gamma,
            self.surp_beta,
            self.spec_rho,
            self.anchor_kappa,
        ]
    }
}

impl fmt::Display for TttPlasticityEquation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} | {} + {} + {} + {} (mu={:.2}, c={:.2}, g={:.2}, b={:.2}, rho={:.2}, kap={:.2})",
            self.act_rule.label(),
            self.err_rule.label(),
            self.surp_rule.label(),
            self.spec_rule.label(),
            self.anchor_rule.label(),
            self.mu,
            self.err_clip_c,
            self.surp_gamma,
            self.surp_beta,
            self.spec_rho,
            self.anchor_kappa
        )
    }
}

/// Deterministic evolutionary generator yielding strictly unique canonicalized plasticity equations.
#[derive(Debug)]
pub struct TttPlasticityGenerator {
    rng: DeterministicRng,
    seen: HashSet<CanonicalHash>,
}

impl TttPlasticityGenerator {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            rng: DeterministicRng::new(seed),
            seen: HashSet::new(),
        }
    }

    /// Generate `count` strictly unique, stability-verified plasticity equations (always seeding
    /// with baselines + structured cross-paradigm hybrids first, then evolutionary mutations).
    pub fn generate_unique(&mut self, count: usize) -> Vec<TttPlasticityEquation> {
        let mut out = Vec::with_capacity(count);
        let seeds = [
            TttPlasticityEquation::baseline_ttt_sgd(),
            TttPlasticityEquation::baseline_ttt_muon(),
            // Hybrid spectral + surprise-modulated LR + smooth Huber-tanh clip + dual-synapse anchor
            TttPlasticityEquation::from_raw(0, [0.70, 1.25, 1.00, 1.50, 0.25, 0.50]),
            TttPlasticityEquation::from_raw(1, [0.70, 1.25, 1.20, 1.50, 0.50, 0.60]),
            TttPlasticityEquation::from_raw(0, [0.65, 0.80, 1.40, 2.00, 0.15, 0.80]),
            TttPlasticityEquation::from_raw(1, [0.65, 1.00, 1.40, 1.50, 0.35, 0.80]),
            TttPlasticityEquation::from_raw(0, [0.80, 1.50, 0.80, 1.00, 0.00, 1.00]),
            TttPlasticityEquation::from_raw(1, [0.75, 1.50, 1.60, 2.00, 1.00, 0.80]),
        ];
        for eq in seeds {
            if out.len() >= count {
                return out;
            }
            let c = eq.canonicalize();
            if c.verify_stability().is_ok() && self.seen.insert(c.canonical_hash()) {
                out.push(c);
            }
        }

        let mu_opts = [0.0_f32, 0.40, 0.55, 0.70, 0.80, 0.90];
        let clip_opts = [0.0_f32, 0.60, 1.00, 1.40, 2.00, 2.50];
        let gam_opts = [0.0_f32, 0.50, 0.90, 1.20, 1.50, 1.75];
        let beta_opts = [0.75_f32, 1.25, 1.75, 2.50, 3.50];
        let rho_opts = [0.0_f32, 0.15, 0.30, 0.50, 0.75, 1.00];
        let kap_opts = [0.0_f32, 0.25, 0.50, 0.75, 1.00];

        let mut tries = 0usize;
        while out.len() < count && tries < count * 32 {
            tries += 1;
            let act_mode = (self.rng.next_u64() % 2) as u32;
            let mu = mu_opts[(self.rng.next_u64() as usize) % mu_opts.len()];
            let clip = clip_opts[(self.rng.next_u64() as usize) % clip_opts.len()];
            let gam = gam_opts[(self.rng.next_u64() as usize) % gam_opts.len()];
            let beta = beta_opts[(self.rng.next_u64() as usize) % beta_opts.len()];
            let rho = rho_opts[(self.rng.next_u64() as usize) % rho_opts.len()];
            let kap = kap_opts[(self.rng.next_u64() as usize) % kap_opts.len()];
            let cand = TttPlasticityEquation::from_raw(act_mode, [mu, clip, gam, beta, rho, kap]);
            if cand.verify_stability().is_ok() && self.seen.insert(cand.canonical_hash()) {
                out.push(cand);
            }
        }
        out
    }
}

/// Emit a complete, self-contained, type-checked `.str` source file implementing one chunk step
/// of the invented Living-Weight plasticity rule (`std/invented/genesis_plasticity_v1.str`).
#[must_use]
pub fn emit_ttt_plasticity_str_source(eq: &TttPlasticityEquation) -> String {
    let c = eq.canonicalize();
    let hash = c.canonical_hash();
    let mut s = String::with_capacity(2048);
    let _ = writeln!(
        s,
        "// Auto-synthesized by `strata invent --mode ttt-plasticity` (Milestone 86)"
    );
    let _ = writeln!(s, "// Formula: {c}");
    let _ = writeln!(s, "// CanonicalHash: {hash}");
    let _ = writeln!(s, "fn genesis_plasticity_step(");
    let _ = writeln!(s, "    k_hbm: Tensor<f32, [1, 32], HBM>,");
    let _ = writeln!(s, "    v_hbm: Tensor<f32, [1, 32], HBM>,");
    let _ = writeln!(s, "    q_hbm: Tensor<f32, [1, 32], HBM>,");
    let _ = writeln!(s, "    w1_hbm: Tensor<f32, [32, 32], HBM>,");
    let _ = writeln!(s, "    w2_hbm: Tensor<f32, [32, 32], HBM>,");
    let _ = writeln!(s, "    m1_hbm: Tensor<f32, [32, 32], HBM>,");
    let _ = writeln!(s, "    m2_hbm: Tensor<f32, [32, 32], HBM>,");
    let _ = writeln!(s, "    w1_0_hbm: Tensor<f32, [32, 32], HBM>,");
    let _ = writeln!(s, "    w2_0_hbm: Tensor<f32, [32, 32], HBM>,");
    let _ = writeln!(s, "    eta_hbm: Tensor<f32, [1, 1], HBM>,");
    let _ = writeln!(s, "    lam_hbm: Tensor<f32, [1, 1], HBM>,");
    let _ = writeln!(
        s,
        ") -> (Tensor<f32, [1, 32], HBM>, Tensor<f32, [32, 32], HBM>, Tensor<f32, [32, 32], HBM>) {{"
    );
    let _ = writeln!(s, "    let k = load_reg(load_sram(k_hbm));");
    let _ = writeln!(s, "    let v = load_reg(load_sram(v_hbm));");
    let _ = writeln!(s, "    let q = load_reg(load_sram(q_hbm));");
    let _ = writeln!(s, "    let w1 = load_reg(load_sram(w1_hbm));");
    let _ = writeln!(s, "    let w2 = load_reg(load_sram(w2_hbm));");
    let _ = writeln!(s, "    let m1 = load_reg(load_sram(m1_hbm));");
    let _ = writeln!(s, "    let m2 = load_reg(load_sram(m2_hbm));");
    let _ = writeln!(s, "    let w1_0 = load_reg(load_sram(w1_0_hbm));");
    let _ = writeln!(s, "    let w2_0 = load_reg(load_sram(w2_0_hbm));");
    let _ = writeln!(s, "    let eta_raw = load_reg(load_sram(eta_hbm));");
    let _ = writeln!(s, "    let lam_raw = load_reg(load_sram(lam_hbm));");
    let _ = writeln!(s, "    let eps = fill<f32, [1, 1], REG>(0.000001);");
    let _ = writeln!(s, "    let one_s = fill<f32, [1, 1], REG>(1.000000);");
    let _ = writeln!(s, "    let one_m = fill<f32, [32, 32], REG>(1.000000);");

    // Inner residual MLP forward
    let _ = writeln!(s, "    let z1 = matmul(k, transpose(w1, 0, 1));");
    let _ = writeln!(s, "    let h = silu(z1);");
    let _ = writeln!(s, "    let pred = add(k, matmul(h, transpose(w2, 0, 1)));");
    let _ = writeln!(s, "    let err = sub(pred, v);");

    // 1. Nonlinear error shaping
    if c.err_clip_c > 0.0 {
        let inv_c = 1.0 / c.err_clip_c;
        let _ = writeln!(
            s,
            "    let clip_c = fill<f32, [1, 32], REG>({:.6});",
            c.err_clip_c
        );
        let _ = writeln!(s, "    let clip_inv = fill<f32, [1, 32], REG>({inv_c:.6});");
        let _ = writeln!(s, "    let d2 = mul(clip_inv, tanh(mul(clip_c, err)));");
    } else {
        let _ = writeln!(s, "    let d2 = err;");
    }

    // 2. Surprise-modulated LR
    if c.surp_gamma > 0.0 {
        let _ = writeln!(s, "    let e2_mean = reduce_mean(mul(err, err), 1);");
        let _ = writeln!(
            s,
            "    let rms_e = mul(add(e2_mean, eps), rsqrt(add(e2_mean, eps)));"
        );
        let _ = writeln!(
            s,
            "    let surp_b = fill<f32, [1, 1], REG>({:.6});",
            c.surp_beta
        );
        let _ = writeln!(
            s,
            "    let surp_g = fill<f32, [1, 1], REG>({:.6});",
            c.surp_gamma
        );
        let _ = writeln!(s, "    let half_s = fill<f32, [1, 1], REG>(0.500000);");
        let _ = writeln!(
            s,
            "    let surp_fac = add(one_s, mul(surp_g, sub(tanh(mul(surp_b, rms_e)), half_s)));"
        );
        let _ = writeln!(
            s,
            "    let eta_eff = broadcast<[32, 32]>(mul(eta_raw, surp_fac));"
        );
    } else {
        let _ = writeln!(s, "    let eta_eff = broadcast<[32, 32]>(eta_raw);");
    }

    // Inner gradients + momentum (exact sig(z) = 0.5 + 0.5*tanh(0.5*z) -> silu'(z) = sig*(1 + z*(1 - sig)))
    let _ = writeln!(s, "    let g2 = matmul(transpose(d2, 0, 1), h);");
    let _ = writeln!(s, "    let dh = matmul(d2, w2);");
    let _ = writeln!(s, "    let half_r = fill<f32, [1, 32], REG>(0.500000);");
    let _ = writeln!(s, "    let one_r = fill<f32, [1, 32], REG>(1.000000);");
    let _ = writeln!(
        s,
        "    let sig_z1 = add(half_r, mul(half_r, tanh(mul(half_r, z1))));"
    );
    let _ = writeln!(
        s,
        "    let silu_p = mul(sig_z1, add(one_r, mul(z1, sub(one_r, sig_z1))));"
    );
    let _ = writeln!(s, "    let d1 = mul(dh, silu_p);");
    let _ = writeln!(s, "    let g1 = matmul(transpose(d1, 0, 1), k);");
    let _ = writeln!(s, "    let mu_m = fill<f32, [32, 32], REG>({:.6});", c.mu);
    let _ = writeln!(s, "    let m1_new = add(mul(mu_m, m1), g1);");
    let _ = writeln!(s, "    let m2_new = add(mul(mu_m, m2), g2);");

    // 3. Spectral preconditioning (1-step symbolic sketch matching 2-step SRAM NS-2 PTX)
    if c.spec_rho > 0.0 {
        let _ = writeln!(
            s,
            "    let rho_m = fill<f32, [32, 32], REG>({:.6});",
            c.spec_rho
        );
        let _ = writeln!(
            s,
            "    let om_rho = fill<f32, [32, 32], REG>({:.6});",
            1.0 - c.spec_rho
        );
        let _ = writeln!(s, "    let ns_a = fill<f32, [32, 32], REG>(3.444500);");
        let _ = writeln!(s, "    let ns_b = fill<f32, [32, 32], REG>(-4.775000);");
        let _ = writeln!(s, "    let a1 = matmul(transpose(m1_new, 0, 1), m1_new);");
        let _ = writeln!(
            s,
            "    let ns1 = add(mul(ns_a, m1_new), matmul(m1_new, mul(ns_b, a1)));"
        );
        let _ = writeln!(s, "    let a2 = matmul(transpose(m2_new, 0, 1), m2_new);");
        let _ = writeln!(
            s,
            "    let ns2 = add(mul(ns_a, m2_new), matmul(m2_new, mul(ns_b, a2)));"
        );
        let _ = writeln!(
            s,
            "    let upd1 = add(mul(om_rho, m1_new), mul(rho_m, ns1));"
        );
        let _ = writeln!(
            s,
            "    let upd2 = add(mul(om_rho, m2_new), mul(rho_m, ns2));"
        );
    } else {
        let _ = writeln!(s, "    let upd1 = m1_new;");
        let _ = writeln!(s, "    let upd2 = m2_new;");
    }

    // 4. Dual fast/slow synaptic consolidation + update
    let _ = writeln!(s, "    let lam_m = broadcast<[32, 32]>(lam_raw);");
    if c.anchor_kappa > 0.0 {
        let _ = writeln!(
            s,
            "    let kap_m = fill<f32, [32, 32], REG>({:.6});",
            c.anchor_kappa
        );
        let _ = writeln!(s, "    let anc_w = mul(kap_m, sub(one_m, lam_m));");
        let _ = writeln!(
            s,
            "    let w1_new = sub(add(mul(lam_m, w1), mul(anc_w, w1_0)), mul(eta_eff, upd1));"
        );
        let _ = writeln!(
            s,
            "    let w2_new = sub(add(mul(lam_m, w2), mul(anc_w, w2_0)), mul(eta_eff, upd2));"
        );
    } else {
        let _ = writeln!(
            s,
            "    let w1_new = sub(mul(lam_m, w1), mul(eta_eff, upd1));"
        );
        let _ = writeln!(
            s,
            "    let w2_new = sub(mul(lam_m, w2), mul(eta_eff, upd2));"
        );
    }

    // Readout on updated fast weights
    let _ = writeln!(s, "    let zq = matmul(q, transpose(w1_new, 0, 1));");
    let _ = writeln!(
        s,
        "    let y_out = add(q, matmul(silu(zq), transpose(w2_new, 0, 1)));"
    );
    let _ = writeln!(
        s,
        "    return (store_hbm(store_sram(y_out)), store_hbm(store_sram(w1_new)), store_hbm(store_sram(w2_new)));"
    );
    let _ = writeln!(s, "}}");
    s
}

/// Emit, parse, type-check, lower, and verify a `TttPlasticityEquation` as real Strata `TensorIR`!
pub fn compile_ttt_plasticity_str(
    eq: &TttPlasticityEquation,
) -> Result<(String, Module), InventEmitError> {
    eq.verify_stability().map_err(InventEmitError::Stability)?;
    let source = emit_ttt_plasticity_str_source(eq);
    let ast = parse(&source).map_err(|errs| {
        InventEmitError::Parse(
            errs.iter()
                .map(|e| e.message.clone())
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;
    let typed = check_program(&ast).map_err(|errs| {
        InventEmitError::TypeCheck(
            errs.iter()
                .map(|e| e.message.clone())
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;
    let module =
        lower_program(&typed).map_err(|errs| InventEmitError::IrLower(format!("{errs:?}")))?;
    verify_ir(&module).map_err(|errs| InventEmitError::IrVerify(format!("{errs:?}")))?;
    Ok((source, module))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ttt_plasticity_canonicalizer_generator_and_str_compile_all_pass() {
        // Equivalent dead-branch encodings must collapse to identical canonical hash!
        let a = TttPlasticityEquation {
            act_rule: TttActRule::SwiGlu,
            err_rule: ErrorClipRule::TanhClip,
            surp_rule: SurpriseLrRule::SurpriseModulated,
            spec_rule: SpectralRule::HybridSpectral,
            anchor_rule: SynapseAnchorRule::SlowPriorAnchor,
            mu: 0.70,
            err_clip_c: 0.01,
            surp_gamma: 0.01,
            surp_beta: 3.5,
            spec_rho: 0.99,
            anchor_kappa: 0.01,
        };
        let b = TttPlasticityEquation::baseline_ttt_muon();
        assert_eq!(a.canonical_hash(), b.canonical_hash());

        let mut generator = TttPlasticityGenerator::new(86_2026);
        let cands = generator.generate_unique(80);
        assert_eq!(cands.len(), 80);
        // Compile & verify TensorIR for first 8 diverse candidates!
        for eq in cands.iter().take(8) {
            let (src, module) = compile_ttt_plasticity_str(eq).expect("valid .str TensorIR");
            assert!(src.contains("fn genesis_plasticity_step"));
            assert_eq!(module.functions.len(), 1);
        }
    }
}
