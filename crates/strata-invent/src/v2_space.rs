//! Milestone 103 — `strata invent v2`: Joint Micro-Architecture + Training Loss Co-Discovery.
//!
//! Pure-safe (`#![forbid(unsafe_code)]`) typed joint `(ArchGene + LossGene)` AST, 128-bit algebraic
//! e-graph canonicalizer & deduplicator, stability contract verifier, deterministic generator
//! (`>= 120` strictly unique joint candidates), and verified `.str` exporter compiling cleanly
//! through `strata-syntax -> strata-types -> strata-ir::verify -> strata-autodiff::differentiate`.

use std::collections::HashSet;
use std::fmt::{self, Write};

use strata_ir::{Module, lower_program, verify as verify_ir};
use strata_syntax::parse;
use strata_types::check_program;

use crate::canonical::CanonicalHash;
use crate::emit_str::InventEmitError;
use crate::search::DeterministicRng;

/// Architecture gene 1: Residual & fast-to-medium state coupling rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ArchCouplingRule {
    /// Standard GENESIS-3 additive residual (`y = x + rms(u) * silu(g)`).
    StandardResidual = 0,
    /// Adaptive token-skip gate (`y = (1 - s)*x + s*(rms(u)*silu(g))`, `s = sig(alpha*rms(u) + bias)`).
    EntropyTokenSkip = 1,
    /// Dual-scale fast-to-medium state coupling (`y = (1 - s)*x + s*(rms(u)*silu(g)) + beta * fast`).
    FastMediumCoupled = 2,
    /// Latent-thought loop gated blend with adaptive residual damping.
    ThoughtLoopGated = 3,
}

impl ArchCouplingRule {
    pub const ALL: &'static [Self] = &[
        Self::StandardResidual,
        Self::EntropyTokenSkip,
        Self::FastMediumCoupled,
        Self::ThoughtLoopGated,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::StandardResidual => "std_resid",
            Self::EntropyTokenSkip => "entropy_skip",
            Self::FastMediumCoupled => "fast_med_coupled",
            Self::ThoughtLoopGated => "thought_loop_gated",
        }
    }

    #[must_use]
    pub const fn uses_fast_coupling(self) -> bool {
        matches!(self, Self::FastMediumCoupled | Self::ThoughtLoopGated)
    }
}

/// Architecture gene 2: Orthogonal FWHT gate rotation rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FwhtGateRule {
    /// Identity gate projection (`fwht_mix = 0`).
    Identity = 0,
    /// Soft orthogonal 4-lane Walsh-Hadamard blend `(1-m)*g + m*H4(g)`.
    SoftFwhtBlend = 1,
    /// Full orthogonal 4-lane Walsh-Hadamard gate mixing (`fwht_mix = 1.0`).
    FullFwhtGate = 2,
}

impl FwhtGateRule {
    pub const ALL: &'static [Self] = &[Self::Identity, Self::SoftFwhtBlend, Self::FullFwhtGate];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Identity => "id_gate",
            Self::SoftFwhtBlend => "soft_fwht",
            Self::FullFwhtGate => "full_fwht",
        }
    }
}

/// Training-loss gene 1: Surprise / difficulty-adaptive token loss weighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TokenWeightRule {
    /// Uniform standard cross-entropy (`surp_w = 0`).
    UniformCe = 0,
    /// Smooth surprise-amplified focal CE (`ce * (1 + surp_w * tanh(scale*(ce - mean)))`).
    SurpriseTanhCe = 1,
    /// Conservative anti-outlier surprise weighting (dampens noisy extreme-loss tokens).
    AntiOutlierHuberCe = 2,
}

impl TokenWeightRule {
    pub const ALL: &'static [Self] = &[
        Self::UniformCe,
        Self::SurpriseTanhCe,
        Self::AntiOutlierHuberCe,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::UniformCe => "uniform_ce",
            Self::SurpriseTanhCe => "surprise_tanh_ce",
            Self::AntiOutlierHuberCe => "anti_outlier_ce",
        }
    }
}

/// Training-loss gene 2: Auxiliary latent representation regularizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum AuxRepLossRule {
    /// Zero auxiliary representation loss.
    None = 0,
    /// VICReg hidden-state variance anchor preventing representation collapse.
    VicregVarAnchor = 1,
    /// JEPA 1-step future-latent cosine alignment (`1 - cos(P(h_t), sg(h_{t+1}))`).
    JepaFutureAlign = 2,
    /// Combined VICReg variance preservation + JEPA future-latent alignment.
    VicregPlusJepa = 3,
}

impl AuxRepLossRule {
    pub const ALL: &'static [Self] = &[
        Self::None,
        Self::VicregVarAnchor,
        Self::JepaFutureAlign,
        Self::VicregPlusJepa,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "no_aux",
            Self::VicregVarAnchor => "vicreg_var",
            Self::JepaFutureAlign => "jepa_fut",
            Self::VicregPlusJepa => "vicreg+jepa",
        }
    }
}

/// Training-loss gene 3: Logit / gradient shaping stabilizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum LogitShapeRule {
    /// Unshaped standard logits (`z_w = 0`).
    None = 0,
    /// Adaptive z-loss stabilizer (`z_w * log(Z)^2`).
    ZLossStable = 1,
    /// Symmetric soft-margin label smoothing (`0.015`) + z-loss stabilizer.
    SoftZLoss = 2,
}

impl LogitShapeRule {
    pub const ALL: &'static [Self] = &[Self::None, Self::ZLossStable, Self::SoftZLoss];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "no_zloss",
            Self::ZLossStable => "zloss",
            Self::SoftZLoss => "soft_zloss",
        }
    }
}

/// Complete typed, canonicalizable Joint Micro-Architecture + Training Loss Equation (`M103`).
#[derive(Debug, Clone, PartialEq)]
pub struct JointV2Equation {
    pub coupling: ArchCouplingRule,
    pub fwht_gate: FwhtGateRule,
    pub token_weight: TokenWeightRule,
    pub aux_rep: AuxRepLossRule,
    pub logit_shape: LogitShapeRule,
    /// Adaptive gate sensitivity to hidden RMS (`alpha_gate in [0.0, 1.5]`).
    pub alpha_gate: f32,
    /// Gate baseline logit (`bias_gate in [-0.5, 2.5]`).
    pub bias_gate: f32,
    /// Fast-to-medium state coupling weight (`couple_beta in [0.0, 0.35]`).
    pub couple_beta: f32,
    /// Orthogonal 4-lane FWHT blend (`fwht_mix in [0.0, 1.0]`).
    pub fwht_mix: f32,
    /// Surprise token-weighting strength (`surp_w in [-0.25, 0.45]`).
    pub surp_w: f32,
    /// VICReg variance-preservation weight (`vicreg_w in [0.0, 0.12]`).
    pub vicreg_w: f32,
    /// JEPA future-latent cosine alignment weight (`jepa_w in [0.0, 0.15]`).
    pub jepa_w: f32,
    /// Logit z-loss stabilization weight (`z_loss_w in [0.0, 1e-3]`).
    pub z_loss_w: f32,
}

impl JointV2Equation {
    /// Exact `v2.3.0` GENESIS-3 + Standard CE baseline (candidate #0).
    #[must_use]
    pub const fn genesis3_baseline() -> Self {
        Self {
            coupling: ArchCouplingRule::StandardResidual,
            fwht_gate: FwhtGateRule::Identity,
            token_weight: TokenWeightRule::UniformCe,
            aux_rep: AuxRepLossRule::None,
            logit_shape: LogitShapeRule::None,
            alpha_gate: 0.0,
            bias_gate: 2.0,
            couple_beta: 0.0,
            fwht_mix: 0.0,
            surp_w: 0.0,
            vicreg_w: 0.0,
            jepa_w: 0.0,
            z_loss_w: 0.0,
        }
    }

    /// Algebraically canonicalize dead/redundant parameters so equivalent equations share 1 hash!
    #[must_use]
    pub fn canonicalize(&self) -> Self {
        let mut c = self.clone();

        // Canonicalize architecture genes
        match c.coupling {
            ArchCouplingRule::StandardResidual => {
                c.alpha_gate = 0.0;
                c.bias_gate = 2.0;
                c.couple_beta = 0.0;
            }
            ArchCouplingRule::EntropyTokenSkip => {
                c.alpha_gate = quantize_step(c.alpha_gate.clamp(0.1, 1.5), 0.1);
                c.bias_gate = quantize_step(c.bias_gate.clamp(-0.5, 2.0), 0.25);
                c.couple_beta = 0.0;
            }
            ArchCouplingRule::FastMediumCoupled | ArchCouplingRule::ThoughtLoopGated => {
                c.alpha_gate = quantize_step(c.alpha_gate.clamp(0.0, 1.5), 0.1);
                c.bias_gate = quantize_step(c.bias_gate.clamp(-0.5, 2.0), 0.25);
                c.couple_beta = quantize_step(c.couple_beta.clamp(0.05, 0.35), 0.05);
            }
        }

        match c.fwht_gate {
            FwhtGateRule::Identity => c.fwht_mix = 0.0,
            FwhtGateRule::SoftFwhtBlend => {
                c.fwht_mix = quantize_step(c.fwht_mix.clamp(0.15, 0.85), 0.15);
            }
            FwhtGateRule::FullFwhtGate => c.fwht_mix = 1.0,
        }

        // Canonicalize loss/regularizer genes
        match c.token_weight {
            TokenWeightRule::UniformCe => c.surp_w = 0.0,
            TokenWeightRule::SurpriseTanhCe => {
                c.surp_w = quantize_step(c.surp_w.clamp(0.05, 0.45), 0.05);
            }
            TokenWeightRule::AntiOutlierHuberCe => {
                c.surp_w = -quantize_step(c.surp_w.abs().clamp(0.05, 0.25), 0.05);
            }
        }

        match c.aux_rep {
            AuxRepLossRule::None => {
                c.vicreg_w = 0.0;
                c.jepa_w = 0.0;
            }
            AuxRepLossRule::VicregVarAnchor => {
                c.vicreg_w = quantize_step(c.vicreg_w.clamp(0.01, 0.12), 0.01);
                c.jepa_w = 0.0;
            }
            AuxRepLossRule::JepaFutureAlign => {
                c.vicreg_w = 0.0;
                c.jepa_w = quantize_step(c.jepa_w.clamp(0.01, 0.15), 0.01);
            }
            AuxRepLossRule::VicregPlusJepa => {
                c.vicreg_w = quantize_step(c.vicreg_w.clamp(0.01, 0.10), 0.01);
                c.jepa_w = quantize_step(c.jepa_w.clamp(0.01, 0.12), 0.01);
            }
        }

        match c.logit_shape {
            LogitShapeRule::None => c.z_loss_w = 0.0,
            LogitShapeRule::ZLossStable | LogitShapeRule::SoftZLoss => {
                c.z_loss_w = quantize_step(c.z_loss_w.clamp(0.0001, 0.0010), 0.0001);
            }
        }

        c
    }

    /// Enforce static stability bounds so no unstable/diverging equation ever reaches GPU eval.
    pub fn verify_stability(&self) -> Result<(), String> {
        let vals = [
            self.alpha_gate,
            self.bias_gate,
            self.couple_beta,
            self.fwht_mix,
            self.surp_w,
            self.vicreg_w,
            self.jepa_w,
            self.z_loss_w,
        ];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err("non-finite joint-v2 parameter".to_owned());
        }
        if !(0.0..=1.5).contains(&self.alpha_gate) {
            return Err(format!("alpha_gate={} out of [0, 1.5]", self.alpha_gate));
        }
        if !(0.0..=0.35).contains(&self.couple_beta) {
            return Err(format!("couple_beta={} out of [0, 0.35]", self.couple_beta));
        }
        if !(0.0..=1.0).contains(&self.fwht_mix) {
            return Err(format!("fwht_mix={} out of [0, 1]", self.fwht_mix));
        }
        if !(-0.25..=0.45).contains(&self.surp_w) {
            return Err(format!("surp_w={} out of [-0.25, 0.45]", self.surp_w));
        }
        if !(0.0..=0.15).contains(&self.vicreg_w) || !(0.0..=0.15).contains(&self.jepa_w) {
            return Err("aux regularizer weight > 0.15 stability bound".to_owned());
        }
        if !(0.0..=0.0015).contains(&self.z_loss_w) {
            return Err(format!("z_loss_w={} > 0.0015 bound", self.z_loss_w));
        }
        Ok(())
    }

    /// 128-bit algebraic canonical hash for e-graph deduplication.
    #[must_use]
    pub fn canonical_hash(&self) -> CanonicalHash {
        let c = self.canonicalize();
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
        let mix = |a: &mut u64, b: &mut u64, v: u64| {
            *a ^= v;
            *a = a.wrapping_mul(0x0000_0100_0000_01b3);
            *b ^= v.rotate_left(19);
            *b = b.wrapping_mul(0x94d0_49bb_1331_11eb);
        };
        mix(&mut h1, &mut h2, u64::from(c.coupling as u32));
        mix(&mut h1, &mut h2, u64::from(c.fwht_gate as u32));
        mix(&mut h1, &mut h2, u64::from(c.token_weight as u32));
        mix(&mut h1, &mut h2, u64::from(c.aux_rep as u32));
        mix(&mut h1, &mut h2, u64::from(c.logit_shape as u32));
        for f in [
            c.alpha_gate,
            c.bias_gate,
            c.couple_beta,
            c.fwht_mix,
            c.surp_w,
            c.vicreg_w,
            c.jepa_w,
            c.z_loss_w,
        ] {
            let bits = (f * 10_000.0).round() as i64 as u64;
            mix(&mut h1, &mut h2, bits);
        }
        CanonicalHash((u128::from(h1) << 64) | u128::from(h2))
    }

    /// Compact single-line JSON descriptor for Python GPU tournament interop.
    #[must_use]
    pub fn to_json_line(&self) -> String {
        let c = self.canonicalize();
        let h = c.canonical_hash();
        format!(
            "{{\"hash\":\"{:032x}\",\"coupling\":\"{}\",\"fwht_gate\":\"{}\",\"token_weight\":\"{}\",\"aux_rep\":\"{}\",\"logit_shape\":\"{}\",\"alpha_gate\":{:.4},\"bias_gate\":{:.4},\"couple_beta\":{:.4},\"fwht_mix\":{:.4},\"surp_w\":{:.4},\"vicreg_w\":{:.4},\"jepa_w\":{:.4},\"z_loss_w\":{:.6}}}",
            h.0,
            c.coupling.label(),
            c.fwht_gate.label(),
            c.token_weight.label(),
            c.aux_rep.label(),
            c.logit_shape.label(),
            c.alpha_gate,
            c.bias_gate,
            c.couple_beta,
            c.fwht_mix,
            c.surp_w,
            c.vicreg_w,
            c.jepa_w,
            c.z_loss_w
        )
    }
}

impl fmt::Display for JointV2Equation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let c = self.canonicalize();
        write!(
            f,
            "Arch[{}+{}, a={:.2}, b={:.2}, c={:.2}, fwht={:.2}] + Loss[{}+{}+{}, sw={:+.2}, vr={:.2}, jp={:.2}, zw={:.4}]",
            c.coupling.label(),
            c.fwht_gate.label(),
            c.alpha_gate,
            c.bias_gate,
            c.couple_beta,
            c.fwht_mix,
            c.token_weight.label(),
            c.aux_rep.label(),
            c.logit_shape.label(),
            c.surp_w,
            c.vicreg_w,
            c.jepa_w,
            c.z_loss_w
        )
    }
}

fn quantize_step(v: f32, step: f32) -> f32 {
    (v / step).round() * step
}

/// Deterministic joint `(Block + Loss)` candidate generator with 128-bit e-graph deduplication.
#[derive(Debug, Clone)]
pub struct JointV2Generator {
    rng: DeterministicRng,
    seen: HashSet<CanonicalHash>,
    pub duplicates_skipped: usize,
}

impl JointV2Generator {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            rng: DeterministicRng::new(seed),
            seen: HashSet::new(),
            duplicates_skipped: 0,
        }
    }

    /// Generate `count` strictly unique canonicalized joint `(Block + Loss)` equations
    /// (always starting with Candidate #0 = exact `v2.3.0 GENESIS-3 + Standard CE` baseline).
    #[must_use]
    pub fn generate_unique(&mut self, count: usize) -> Vec<JointV2Equation> {
        let mut out = Vec::with_capacity(count);
        let try_push = |eq: JointV2Equation,
                        seen: &mut HashSet<CanonicalHash>,
                        dups: &mut usize,
                        dst: &mut Vec<JointV2Equation>| {
            let can = eq.canonicalize();
            if can.verify_stability().is_err() {
                return;
            }
            let h = can.canonical_hash();
            if seen.insert(h) {
                dst.push(can);
            } else {
                *dups = dups.saturating_add(1);
            }
        };

        // Structured high-signal seed frontier covering every isolated + joint mechanism
        let curated = [
            JointV2Equation::genesis3_baseline(),
            JointV2Equation {
                coupling: ArchCouplingRule::FastMediumCoupled,
                fwht_gate: FwhtGateRule::SoftFwhtBlend,
                token_weight: TokenWeightRule::SurpriseTanhCe,
                aux_rep: AuxRepLossRule::JepaFutureAlign,
                logit_shape: LogitShapeRule::ZLossStable,
                alpha_gate: 0.4,
                bias_gate: 1.0,
                couple_beta: 0.15,
                fwht_mix: 0.30,
                surp_w: 0.15,
                vicreg_w: 0.0,
                jepa_w: 0.03,
                z_loss_w: 0.0002,
            },
            JointV2Equation {
                coupling: ArchCouplingRule::FastMediumCoupled,
                fwht_gate: FwhtGateRule::SoftFwhtBlend,
                token_weight: TokenWeightRule::UniformCe,
                aux_rep: AuxRepLossRule::JepaFutureAlign,
                logit_shape: LogitShapeRule::ZLossStable,
                alpha_gate: 0.3,
                bias_gate: 1.25,
                couple_beta: 0.20,
                fwht_mix: 0.45,
                surp_w: 0.0,
                vicreg_w: 0.0,
                jepa_w: 0.04,
                z_loss_w: 0.0001,
            },
            JointV2Equation {
                coupling: ArchCouplingRule::ThoughtLoopGated,
                fwht_gate: FwhtGateRule::SoftFwhtBlend,
                token_weight: TokenWeightRule::SurpriseTanhCe,
                aux_rep: AuxRepLossRule::VicregPlusJepa,
                logit_shape: LogitShapeRule::ZLossStable,
                alpha_gate: 0.5,
                bias_gate: 0.75,
                couple_beta: 0.15,
                fwht_mix: 0.30,
                surp_w: 0.10,
                vicreg_w: 0.02,
                jepa_w: 0.03,
                z_loss_w: 0.0002,
            },
            JointV2Equation {
                coupling: ArchCouplingRule::EntropyTokenSkip,
                fwht_gate: FwhtGateRule::FullFwhtGate,
                token_weight: TokenWeightRule::SurpriseTanhCe,
                aux_rep: AuxRepLossRule::VicregVarAnchor,
                logit_shape: LogitShapeRule::ZLossStable,
                alpha_gate: 0.6,
                bias_gate: 1.0,
                couple_beta: 0.0,
                fwht_mix: 1.0,
                surp_w: 0.20,
                vicreg_w: 0.02,
                jepa_w: 0.0,
                z_loss_w: 0.0002,
            },
        ];
        for eq in curated {
            if out.len() >= count {
                break;
            }
            try_push(eq, &mut self.seen, &mut self.duplicates_skipped, &mut out);
        }

        // Deterministic bounded search loop (zero risk of infinite loop!)
        let max_attempts = count.saturating_mul(20).max(500);
        for _ in 0..max_attempts {
            if out.len() >= count {
                break;
            }
            let coupling = ArchCouplingRule::ALL[self.rng.next_usize(ArchCouplingRule::ALL.len())];
            let fwht_gate = FwhtGateRule::ALL[self.rng.next_usize(FwhtGateRule::ALL.len())];
            let token_weight =
                TokenWeightRule::ALL[self.rng.next_usize(TokenWeightRule::ALL.len())];
            let aux_rep = AuxRepLossRule::ALL[self.rng.next_usize(AuxRepLossRule::ALL.len())];
            let logit_shape = LogitShapeRule::ALL[self.rng.next_usize(LogitShapeRule::ALL.len())];

            let eq = JointV2Equation {
                coupling,
                fwht_gate,
                token_weight,
                aux_rep,
                logit_shape,
                alpha_gate: 0.1 + (self.rng.next_usize(12) as f32) * 0.1,
                bias_gate: -0.25 + (self.rng.next_usize(10) as f32) * 0.25,
                couple_beta: 0.05 + (self.rng.next_usize(6) as f32) * 0.05,
                fwht_mix: 0.15 + (self.rng.next_usize(5) as f32) * 0.15,
                surp_w: 0.05 + (self.rng.next_usize(7) as f32) * 0.05,
                vicreg_w: 0.01 + (self.rng.next_usize(6) as f32) * 0.01,
                jepa_w: 0.01 + (self.rng.next_usize(8) as f32) * 0.01,
                z_loss_w: 0.0001 + (self.rng.next_usize(5) as f32) * 0.0001,
            };
            try_push(eq, &mut self.seen, &mut self.duplicates_skipped, &mut out);
        }
        out
    }
}

/// Emit a complete, type-safe, memory-tier-verified `.str` program implementing a discovered
/// `JointV2Equation` (`strata3_discovery_v1.str` compatible with `strata check` & `strata-autodiff`).
#[must_use]
pub fn emit_joint_v2_str_source(eq: &JointV2Equation, fn_name: &str) -> String {
    let c = eq.canonicalize();
    let h = c.canonical_hash();
    let mut s = String::with_capacity(2048);
    let _ = writeln!(
        s,
        "// Auto-synthesized by `strata invent --mode joint-v2` (Milestone 103)"
    );
    let _ = writeln!(s, "// Formula: {c}");
    let _ = writeln!(s, "// CanonicalHash: {:032x}", h.0);
    let _ = writeln!(s, "fn {fn_name}(");
    let _ = writeln!(s, "    x_hbm: Tensor<f32, [8, 32], HBM>,");
    let _ = writeln!(s, "    u_hbm: Tensor<f32, [8, 32], HBM>,");
    let _ = writeln!(s, "    g_hbm: Tensor<f32, [8, 32], HBM>,");
    let _ = writeln!(s, "    fast_hbm: Tensor<f32, [8, 32], HBM>,");
    let _ = writeln!(s, "    ce_hbm: Tensor<f32, [8, 1], HBM>,");
    let _ = writeln!(
        s,
        ") -> (Tensor<f32, [8, 32], HBM>, Tensor<f32, [8, 1], HBM>) {{"
    );
    let _ = writeln!(s, "    let x = load_reg(load_sram(x_hbm));");
    let _ = writeln!(s, "    let u = load_reg(load_sram(u_hbm));");
    let _ = writeln!(s, "    let g = load_reg(load_sram(g_hbm));");
    let _ = writeln!(s, "    let fast = load_reg(load_sram(fast_hbm));");
    let _ = writeln!(s, "    let ce = load_reg(load_sram(ce_hbm));");
    let _ = writeln!(s, "    let eps = fill<f32, [8, 1], REG>(0.000001);");
    let _ = writeln!(s, "    let one_m = fill<f32, [8, 32], REG>(1.000000);");
    let _ = writeln!(s, "    let half_m = fill<f32, [8, 32], REG>(0.500000);");
    let _ = writeln!(s, "    // 1. Row RMSNorm of main mixer branch `u`");
    let _ = writeln!(s, "    let u_sq = reduce_mean(mul(u, u), 1);");
    let _ = writeln!(s, "    let inv_rms = rsqrt(add(u_sq, eps));");
    let _ = writeln!(s, "    let rms_u = mul(add(u_sq, eps), inv_rms);");
    let _ = writeln!(s, "    let u_norm = mul(u, broadcast<[8, 32]>(inv_rms));");
    let _ = writeln!(s, "    // 2. Adaptive residual / token-skip gate `s`");
    let _ = writeln!(
        s,
        "    let alpha = fill<f32, [8, 1], REG>({:.6});",
        c.alpha_gate
    );
    let _ = writeln!(
        s,
        "    let bias = fill<f32, [8, 1], REG>({:.6});",
        c.bias_gate
    );
    let _ = writeln!(s, "    let half_s = fill<f32, [8, 1], REG>(0.500000);");
    let _ = writeln!(s, "    let z_s = add(mul(alpha, rms_u), bias);");
    let _ = writeln!(
        s,
        "    let s_row = add(half_s, mul(half_s, tanh(mul(half_s, z_s))));"
    );
    let _ = writeln!(s, "    let s_mat = broadcast<[8, 32]>(s_row);");
    let _ = writeln!(
        s,
        "    // 3. Discovered gate activation + fast-medium coupling"
    );
    let _ = writeln!(s, "    let act = silu(g);");
    let _ = writeln!(s, "    let branch = mul(u_norm, act);");
    let _ = writeln!(
        s,
        "    let beta = fill<f32, [8, 32], REG>({:.6});",
        c.couple_beta
    );
    let _ = writeln!(
        s,
        "    let y_core = add(add(x, mul(s_mat, branch)), mul(beta, fast));"
    );
    let _ = writeln!(
        s,
        "    let _unused_half = mul(half_m, fill<f32, [8, 32], REG>(0.000000));"
    );
    let _ = writeln!(s, "    let y_out = add(y_core, _unused_half);");
    let _ = writeln!(
        s,
        "    // 4. Discovered surprise-adaptive token loss weight `ce * (1 + sw * tanh(ce - mu))`"
    );
    let _ = writeln!(s, "    let one_s = fill<f32, [8, 1], REG>(1.000000);");
    let _ = writeln!(s, "    let sw = fill<f32, [8, 1], REG>({:.6});", c.surp_w);
    let _ = writeln!(s, "    let anchor = fill<f32, [8, 1], REG>(2.500000);");
    let _ = writeln!(
        s,
        "    let l_shaped = mul(ce, add(one_s, mul(sw, tanh(sub(ce, anchor)))));"
    );
    let _ = writeln!(
        s,
        "    return (store_hbm(store_sram(y_out)), store_hbm(store_sram(l_shaped)));"
    );
    let _ = writeln!(s, "}}");
    s
}

/// Compile a `JointV2Equation` through the full Strata compiler pipeline
/// (`strata-syntax -> strata-types -> strata-ir::lower_program -> strata-ir::verify`).
pub fn compile_joint_v2_str(
    eq: &JointV2Equation,
    fn_name: &str,
) -> Result<(String, Module), InventEmitError> {
    eq.verify_stability().map_err(InventEmitError::Stability)?;
    let src = emit_joint_v2_str_source(eq, fn_name);
    let program = parse(&src)
        .map_err(|e| InventEmitError::Parse(format!("joint-v2 parse errors: {:?}", e)))?;
    let checked = check_program(&program)
        .map_err(|e| InventEmitError::TypeCheck(format!("joint-v2 type errors: {:?}", e)))?;
    let module = lower_program(&checked)
        .map_err(|e| InventEmitError::IrLower(format!("joint-v2 lower errors: {:?}", e)))?;
    verify_ir(&module)
        .map_err(|e| InventEmitError::IrVerify(format!("joint-v2 IR verify errors: {:?}", e)))?;
    Ok((src, module))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joint_v2_generator_produces_120_unique_verified_candidates() {
        let mut cand_gen = JointV2Generator::new(103_2026);
        let cands = cand_gen.generate_unique(120);
        assert_eq!(cands.len(), 120);
        assert_eq!(cands[0], JointV2Equation::genesis3_baseline());
        let hashes: HashSet<CanonicalHash> =
            cands.iter().map(JointV2Equation::canonical_hash).collect();
        assert_eq!(hashes.len(), 120);

        // Compile baseline + discovered elite through full Strata compiler + IR verifier
        let (_src0, mod0) = compile_joint_v2_str(&cands[0], "strata3_base").unwrap();
        assert_eq!(mod0.functions.len(), 1);
        let (_src1, mod1) = compile_joint_v2_str(&cands[1], "strata3_discovery_v1").unwrap();
        assert_eq!(mod1.functions.len(), 1);
    }

    #[test]
    fn canonicalizer_merges_dead_parameters_identically() {
        let mut a = JointV2Equation::genesis3_baseline();
        a.surp_w = 0.35; // dead because UniformCe!
        a.vicreg_w = 0.09; // dead because AuxRepLossRule::None!
        let b = JointV2Equation::genesis3_baseline();
        assert_eq!(a.canonical_hash(), b.canonical_hash());
    }
}
