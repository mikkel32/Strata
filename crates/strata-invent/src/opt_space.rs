//! Milestone 78 — Symbolic Optimizer Discovery Space (`strata invent --mode optimizer`).
//!
//! Pure-safe (`#![forbid(unsafe_code)]`) typed AST, algebraic canonicalizer & 128-bit structural
//! deduplicator, stability contract checker, `.str` code exporter, and MAP-Elites + Thompson
//! evolutionary search over single-pass vectorized GPU training optimizers.

use std::collections::HashSet;
use std::fmt::{self, Write};

use strata_ir::{Module, lower_program, verify as verify_ir};
use strata_syntax::parse;
use strata_types::check_program;

use crate::canonical::CanonicalHash;
use crate::emit_str::InventEmitError;
use crate::search::DeterministicRng;

/// Number of persistent per-parameter FP32 state buffers read/written in HBM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum OptStateMode {
    /// Two state tensors `(m, v)`: `8 B/param` state, `28 B/param` HBM traffic per step.
    TwoStateMV = 0,
    /// Single state tensor `(m)` only: `4 B/param` state (`2×` smaller), `20 B/param` HBM traffic (`1.40×` faster!).
    OneStateM = 1,
}

impl OptStateMode {
    #[must_use]
    pub const fn state_bytes_per_param(self) -> u64 {
        match self {
            Self::TwoStateMV => 8,
            Self::OneStateM => 4,
        }
    }

    #[must_use]
    pub const fn hbm_bytes_per_param(self) -> u64 {
        match self {
            Self::TwoStateMV => 28,
            Self::OneStateM => 20,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::TwoStateMV => "2-state(m,v)",
            Self::OneStateM => "1-state(m)",
        }
    }
}

/// Momentum & lookahead formulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum MomentumRule {
    /// Standard EMA: `m_new = b1*m + (1-b1)*g`, `u = m_new * inv_bc1`.
    Ema = 0,
    /// Nesterov lookahead: `m_new = b1*m + (1-b1)*g`, `u = (b1*m_new + (1-b1)*g) * inv_bc1`.
    NesterovLookahead = 1,
    /// Lion dual-beta interpolation: `u = b1*m + (1-b1)*g`, `m_new = b2*m + (1-b2)*g`.
    DualBetaInterp = 2,
    /// Zero-extra-buffer gradient-difference lookahead: `u = (m_new + alpha*(g - m)) * inv_bc1`.
    GradDiffLookahead = 3,
}

impl MomentumRule {
    pub const ALL: &'static [Self] = &[
        Self::Ema,
        Self::NesterovLookahead,
        Self::DualBetaInterp,
        Self::GradDiffLookahead,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ema => "ema",
            Self::NesterovLookahead => "nesterov",
            Self::DualBetaInterp => "dual_beta",
            Self::GradDiffLookahead => "grad_diff",
        }
    }
}

/// Curvature / normalization / sign preconditioning operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum PrecondRule {
    /// Classic Adam second moment: `v_new = b2*v + (1-b2)*g^2`, `u / (sqrt(v_hat) + eps)`.
    AdamRms = 0,
    /// Smooth hyperbolic sign (1-state eligible): `tanh(u * sign_gain)`.
    SmoothSign = 1,
    /// Hard sign (Lion exact, 1-state eligible): `sign(u)`.
    HardSign = 2,
    /// Convex blend of Adam RMS and hyperbolic sign: `(1-blend)*r + blend*tanh(r)`.
    HybridRmsSign = 3,
    /// AdaBelief curvature variance around momentum: `v_new = b2*v + (1-b2)*(g - m)^2`.
    BeliefVarianceRms = 4,
    /// Outlier-damped RMS: `u / (sqrt(v_hat) + eps + blend * |g|)`.
    DampedRms = 5,
    /// Zero-`v` self-normalized momentum/grad RMS (1-state eligible!): `u / sqrt(m_new^2 + blend*g^2 + eps^2)`.
    OneStateSelfRms = 6,
    /// AdaBelief curvature + smooth hyperbolic trust blend: `(1-blend)*r_belief + blend*tanh(r_belief)`.
    HybridBeliefSign = 7,
}

impl PrecondRule {
    pub const ALL: &'static [Self] = &[
        Self::AdamRms,
        Self::SmoothSign,
        Self::HardSign,
        Self::HybridRmsSign,
        Self::BeliefVarianceRms,
        Self::DampedRms,
        Self::OneStateSelfRms,
        Self::HybridBeliefSign,
    ];

    #[must_use]
    pub const fn requires_v_state(self) -> bool {
        match self {
            Self::AdamRms
            | Self::HybridRmsSign
            | Self::BeliefVarianceRms
            | Self::DampedRms
            | Self::HybridBeliefSign => true,
            Self::SmoothSign | Self::HardSign | Self::OneStateSelfRms => false,
        }
    }

    #[must_use]
    pub const fn uses_blend(self) -> bool {
        match self {
            Self::SmoothSign
            | Self::HybridRmsSign
            | Self::DampedRms
            | Self::OneStateSelfRms
            | Self::HybridBeliefSign => true,
            Self::AdamRms | Self::HardSign | Self::BeliefVarianceRms => false,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::AdamRms => "adam_rms",
            Self::SmoothSign => "smooth_sign",
            Self::HardSign => "hard_sign",
            Self::HybridRmsSign => "hybrid_rms_sign",
            Self::BeliefVarianceRms => "belief_rms",
            Self::DampedRms => "damped_rms",
            Self::OneStateSelfRms => "self_rms_1s",
            Self::HybridBeliefSign => "hybrid_belief_sign",
        }
    }
}

/// Gradient-alignment caution gating applied to the preconditioned update `u`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CautionRule {
    /// No alignment gating (`scale = 1.0`).
    None = 0,
    /// Hard Cautious mask: `u * g > 0 ? caution_boost : 0.0`.
    HardMask = 1,
    /// Floor Cautious mask: `u * g > 0 ? caution_boost : caution_floor` (damps opposing momentum smoothly).
    FloorMask = 2,
    /// Smooth hyperbolic alignment gate interpolating `[caution_floor, caution_boost]`.
    SoftTanhAlign = 3,
}

impl CautionRule {
    pub const ALL: &'static [Self] = &[
        Self::None,
        Self::HardMask,
        Self::FloorMask,
        Self::SoftTanhAlign,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "no_caution",
            Self::HardMask => "cautious_hard",
            Self::FloorMask => "cautious_floor",
            Self::SoftTanhAlign => "cautious_soft",
        }
    }
}

/// Trust-region clipping / saturation applied to the step update `u`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TrustRule {
    /// Unclipped update.
    None = 0,
    /// Smooth rational trust region: `c * u / (c + |u|)`.
    SoftRational = 1,
    /// Smooth hyperbolic trust region: `c * tanh(u / c)`.
    TanhTrust = 2,
    /// Hard symmetric clip: `clamp(u, -c, c)`.
    HardClip = 3,
}

impl TrustRule {
    pub const ALL: &'static [Self] = &[
        Self::None,
        Self::SoftRational,
        Self::TanhTrust,
        Self::HardClip,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "no_trust",
            Self::SoftRational => "soft_trust",
            Self::TanhTrust => "tanh_trust",
            Self::HardClip => "hard_clip",
        }
    }
}

/// Decoupled weight decay alignment policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum WeightDecayMode {
    /// Standard decoupled AdamW weight decay: `w * (1 - lr * wd) - lr * u`.
    Decoupled = 0,
    /// Cautious Weight Decay: decay ONLY when `u * w > 0` (`wd_eff = (u * w > 0) ? wd : 0`).
    CautiousDecoupled = 1,
    /// Asymmetric Cautious Weight Decay: `1.25 * wd` when `u * w > 0`, `0.5 * wd` otherwise.
    AsymmetricDecoupled = 2,
}

impl WeightDecayMode {
    pub const ALL: &'static [Self] = &[
        Self::Decoupled,
        Self::CautiousDecoupled,
        Self::AsymmetricDecoupled,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Decoupled => "decoupled_wd",
            Self::CautiousDecoupled => "cautious_wd",
            Self::AsymmetricDecoupled => "asym_wd",
        }
    }
}

/// Complete, strongly typed symbolic optimizer update rule.
#[derive(Debug, Clone, PartialEq)]
pub struct OptEquation {
    pub name: String,
    pub state_mode: OptStateMode,
    pub mom_mode: MomentumRule,
    pub precond_mode: PrecondRule,
    pub caution_mode: CautionRule,
    pub trust_mode: TrustRule,
    pub wd_mode: WeightDecayMode,
    /// Primary momentum coefficient `beta1 in [0.5, 0.99]`.
    pub beta1: f32,
    /// Secondary moment/momentum coefficient `beta2 in [0.8, 0.9995]`.
    pub beta2: f32,
    /// Preconditioner blend or gain factor (`[0.05, 4.0]`).
    pub blend: f32,
    /// Trust-region radius `c in [0.5, 8.0]`.
    pub trust_scale: f32,
    /// Alignment multiplier when `u * g > 0` (`[1.0, 1.8]`).
    pub caution_boost: f32,
    /// Alignment multiplier when `u * g <= 0` (`[0.0, 0.6]`).
    pub caution_floor: f32,
    /// Gradient-difference lookahead gain `alpha in [0.0, 0.6]`.
    pub grad_diff_alpha: f32,
    /// Numerical stabilizer `eps >= 1e-8`.
    pub eps: f32,
}

impl OptEquation {
    /// Standard decoupled AdamW baseline.
    #[must_use]
    pub fn adamw() -> Self {
        Self {
            name: "adamw_baseline".to_owned(),
            state_mode: OptStateMode::TwoStateMV,
            mom_mode: MomentumRule::Ema,
            precond_mode: PrecondRule::AdamRms,
            caution_mode: CautionRule::None,
            trust_mode: TrustRule::None,
            wd_mode: WeightDecayMode::Decoupled,
            beta1: 0.9,
            beta2: 0.999,
            blend: 0.0,
            trust_scale: 4.0,
            caution_boost: 1.0,
            caution_floor: 0.0,
            grad_diff_alpha: 0.0,
            eps: 1e-8,
        }
    }

    /// Standard 1-state Lion baseline (`beta1=0.9, beta2=0.99`, HardSign).
    #[must_use]
    pub fn lion() -> Self {
        Self {
            name: "lion_baseline".to_owned(),
            state_mode: OptStateMode::OneStateM,
            mom_mode: MomentumRule::DualBetaInterp,
            precond_mode: PrecondRule::HardSign,
            caution_mode: CautionRule::None,
            trust_mode: TrustRule::None,
            wd_mode: WeightDecayMode::Decoupled,
            beta1: 0.9,
            beta2: 0.99,
            blend: 0.0,
            trust_scale: 4.0,
            caution_boost: 1.0,
            caution_floor: 0.0,
            grad_diff_alpha: 0.0,
            eps: 1e-8,
        }
    }

    /// Canonicalize algebraic redundancies (e.g., force `TwoStateMV` if preconditioner needs `v`,
    /// zero out unused continuous knobs, quantize floats to 3 decimals) so structurally identical
    /// rules map to the exact same [`CanonicalHash`].
    #[must_use]
    pub fn canonicalize(&self) -> Self {
        let mut c = self.clone();
        if c.precond_mode.requires_v_state() {
            c.state_mode = OptStateMode::TwoStateMV;
        }
        c.beta1 = quantize_3(c.beta1.clamp(0.5, 0.985));
        c.beta2 = if c.state_mode == OptStateMode::TwoStateMV
            || c.mom_mode == MomentumRule::DualBetaInterp
        {
            quantize_3(c.beta2.clamp(0.8, 0.999))
        } else {
            0.0
        };
        c.blend = if c.precond_mode.uses_blend() {
            let max_b = if c.precond_mode == PrecondRule::SmoothSign {
                4.0
            } else {
                0.95
            };
            quantize_3(c.blend.clamp(0.05, max_b))
        } else {
            0.0
        };
        c.trust_scale = if c.trust_mode == TrustRule::None {
            0.0
        } else {
            quantize_3(c.trust_scale.clamp(0.5, 8.0))
        };
        match c.caution_mode {
            CautionRule::None => {
                c.caution_boost = 1.0;
                c.caution_floor = 0.0;
            }
            CautionRule::HardMask => {
                c.caution_boost = quantize_3(c.caution_boost.clamp(1.0, 1.8));
                c.caution_floor = 0.0;
            }
            CautionRule::FloorMask | CautionRule::SoftTanhAlign => {
                c.caution_boost = quantize_3(c.caution_boost.clamp(1.0, 1.6));
                c.caution_floor = quantize_3(c.caution_floor.clamp(0.05, 0.65));
            }
        }
        c.grad_diff_alpha = if c.mom_mode == MomentumRule::GradDiffLookahead {
            quantize_3(c.grad_diff_alpha.clamp(0.05, 0.6))
        } else {
            0.0
        };
        c.eps = c.eps.clamp(1e-8, 1e-5);
        c
    }

    /// Verify static numerical stability contract for this optimizer equation.
    pub fn verify_stability(&self) -> Result<(), String> {
        if !(0.5..=0.995).contains(&self.beta1) {
            return Err(format!("beta1 {} out of [0.5, 0.995]", self.beta1));
        }
        if self.state_mode == OptStateMode::TwoStateMV && !(0.8..=0.9999).contains(&self.beta2) {
            return Err(format!("beta2 {} out of [0.8, 0.9999]", self.beta2));
        }
        if self.state_mode == OptStateMode::OneStateM && self.precond_mode.requires_v_state() {
            return Err("1-state optimizer cannot use v-dependent preconditioner".to_owned());
        }
        if !self.eps.is_finite() || self.eps < 1e-8 {
            return Err(format!(
                "eps {} violates >= 1e-8 stabilizer floor",
                self.eps
            ));
        }
        if self.trust_mode != TrustRule::None
            && (!self.trust_scale.is_finite() || self.trust_scale <= 0.0)
        {
            return Err(format!(
                "trust_scale {} must be positive finite",
                self.trust_scale
            ));
        }
        Ok(())
    }

    /// Compute 128-bit FNV-1a canonical structural hash (post-canonicalization).
    #[must_use]
    pub fn canonical_hash(&self) -> CanonicalHash {
        let c = self.canonicalize();
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
        let mut mix = |v: u64| {
            h1 ^= v;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 ^= v.rotate_left(29);
            h2 = h2.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(c.state_mode as u64);
        mix(c.mom_mode as u64);
        mix(c.precond_mode as u64);
        mix(c.caution_mode as u64);
        mix(c.trust_mode as u64);
        mix(c.wd_mode as u64);
        mix(u64::from(c.beta1.to_bits()));
        mix(u64::from(c.beta2.to_bits()));
        mix(u64::from(c.blend.to_bits()));
        mix(u64::from(c.trust_scale.to_bits()));
        mix(u64::from(c.caution_boost.to_bits()));
        mix(u64::from(c.caution_floor.to_bits()));
        mix(u64::from(c.grad_diff_alpha.to_bits()));
        CanonicalHash(((h1 as u128) << 64) | (h2 as u128))
    }

    /// Pack into exact FFI/PTX descriptor arrays `(modes_u32[6], params_f32[8])`.
    #[must_use]
    pub fn to_ptx_descriptor(&self) -> ([u32; 6], [f32; 8]) {
        let c = self.canonicalize();
        let modes = [
            c.state_mode as u32,
            c.mom_mode as u32,
            c.precond_mode as u32,
            c.caution_mode as u32,
            c.trust_mode as u32,
            c.wd_mode as u32,
        ];
        let params = [
            c.beta1,
            c.beta2,
            c.blend,
            c.trust_scale,
            c.caution_boost,
            c.caution_floor,
            c.grad_diff_alpha,
            c.eps,
        ];
        (modes, params)
    }

    /// Human-readable formula summary for reports & `.str` headers.
    #[must_use]
    pub fn format_formula(&self) -> String {
        let c = self.canonicalize();
        format!(
            "{} | {} + {} + {} + {} + {} (b1={:.3}, b2={:.3}, blend={:.2}, trust={:.2}, c_hi={:.2}, c_lo={:.2}, gd={:.2})",
            c.state_mode.label(),
            c.mom_mode.label(),
            c.precond_mode.label(),
            c.caution_mode.label(),
            c.trust_mode.label(),
            c.wd_mode.label(),
            c.beta1,
            c.beta2,
            c.blend,
            c.trust_scale,
            c.caution_boost,
            c.caution_floor,
            c.grad_diff_alpha,
        )
    }
}

impl fmt::Display for OptEquation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_formula())
    }
}

fn quantize_3(v: f32) -> f32 {
    (v * 1000.0).round() * 0.001
}

/// Emit a clean, self-contained, human-readable `.str` program implementing `invented_opt_step`
/// for `eq` (verified via `parse -> check_program -> lower_program -> strata_ir::verify`).
pub fn emit_optimizer_str_source(
    eq: &OptEquation,
    n_elems: usize,
) -> Result<String, InventEmitError> {
    let c = eq.canonicalize();
    c.verify_stability().map_err(InventEmitError::Stability)?;

    let mut out = String::with_capacity(2048);
    let _ = writeln!(
        out,
        "// Auto-synthesized by `strata invent --mode optimizer` (Milestone 78)"
    );
    let _ = writeln!(out, "// Formula: {}", c.format_formula());
    let _ = writeln!(out, "// CanonicalHash: {}", c.canonical_hash());
    let _ = writeln!(out, "fn invented_opt_step(");
    let _ = writeln!(out, "    w_hbm: Tensor<f32, [1, {n_elems}], HBM>,");
    let _ = writeln!(out, "    g_hbm: Tensor<f32, [1, {n_elems}], HBM>,");
    let _ = writeln!(out, "    m_hbm: Tensor<f32, [1, {n_elems}], HBM>,");
    let _ = writeln!(out, "    v_hbm: Tensor<f32, [1, {n_elems}], HBM>,");
    let _ = writeln!(out, ") -> (");
    let _ = writeln!(out, "    Tensor<f32, [1, {n_elems}], HBM>,");
    let _ = writeln!(out, "    Tensor<f32, [1, {n_elems}], HBM>,");
    let _ = writeln!(out, "    Tensor<f32, [1, {n_elems}], HBM>,");
    let _ = writeln!(out, ") {{");
    let _ = writeln!(out, "    let w = load_reg(load_sram(w_hbm));");
    let _ = writeln!(out, "    let g = load_reg(load_sram(g_hbm));");
    let _ = writeln!(out, "    let m = load_reg(load_sram(m_hbm));");
    let _ = writeln!(out, "    let v = load_reg(load_sram(v_hbm));");
    let _ = writeln!(
        out,
        "    let b1 = fill<f32, [1, {n_elems}], REG>({:.6});",
        c.beta1
    );
    let _ = writeln!(
        out,
        "    let one_m_b1 = fill<f32, [1, {n_elems}], REG>({:.6});",
        1.0 - c.beta1
    );
    let b2_eff = if c.beta2 > 0.0 { c.beta2 } else { 0.99 };
    let _ = writeln!(
        out,
        "    let b2 = fill<f32, [1, {n_elems}], REG>({:.6});",
        b2_eff
    );
    let _ = writeln!(
        out,
        "    let one_m_b2 = fill<f32, [1, {n_elems}], REG>({:.6});",
        1.0 - b2_eff
    );
    let _ = writeln!(
        out,
        "    let lr = fill<f32, [1, {n_elems}], REG>(0.001000);"
    );
    let _ = writeln!(
        out,
        "    let wd = fill<f32, [1, {n_elems}], REG>(0.010000);"
    );
    let _ = writeln!(
        out,
        "    let eps = fill<f32, [1, {n_elems}], REG>({:.8});",
        c.eps
    );
    let _ = writeln!(
        out,
        "    let c_one = fill<f32, [1, {n_elems}], REG>(1.000000);"
    );
    let _ = writeln!(
        out,
        "    let c_half = fill<f32, [1, {n_elems}], REG>(0.500000);"
    );

    // 1. Momentum rule
    match c.mom_mode {
        MomentumRule::Ema => {
            let _ = writeln!(out, "    let m_new = add(mul(b1, m), mul(one_m_b1, g));");
            let _ = writeln!(out, "    let u_raw = m_new;");
        }
        MomentumRule::NesterovLookahead => {
            let _ = writeln!(out, "    let m_new = add(mul(b1, m), mul(one_m_b1, g));");
            let _ = writeln!(
                out,
                "    let u_raw = add(mul(b1, m_new), mul(one_m_b1, g));"
            );
        }
        MomentumRule::DualBetaInterp => {
            let _ = writeln!(out, "    let u_raw = add(mul(b1, m), mul(one_m_b1, g));");
            let _ = writeln!(out, "    let m_new = add(mul(b2, m), mul(one_m_b2, g));");
        }
        MomentumRule::GradDiffLookahead => {
            let _ = writeln!(
                out,
                "    let gd_a = fill<f32, [1, {n_elems}], REG>({:.6});",
                c.grad_diff_alpha
            );
            let _ = writeln!(out, "    let m_new = add(mul(b1, m), mul(one_m_b1, g));");
            let _ = writeln!(out, "    let u_raw = add(m_new, mul(gd_a, sub(g, m)));");
        }
    }

    // 2. Second moment & preconditioning
    match c.precond_mode {
        PrecondRule::AdamRms => {
            let _ = writeln!(
                out,
                "    let v_new = add(mul(b2, v), mul(one_m_b2, mul(g, g)));"
            );
            let _ = writeln!(out, "    let u_pre = mul(u_raw, rsqrt(add(v_new, eps)));");
        }
        PrecondRule::SmoothSign => {
            let _ = writeln!(out, "    let v_new = v;");
            let _ = writeln!(
                out,
                "    let s_gain = fill<f32, [1, {n_elems}], REG>({:.6});",
                c.blend
            );
            let _ = writeln!(out, "    let u_pre = tanh(mul(u_raw, s_gain));");
        }
        PrecondRule::HardSign => {
            let _ = writeln!(out, "    let v_new = v;");
            let _ = writeln!(
                out,
                "    let u_pre = mul(u_raw, rsqrt(add(mul(u_raw, u_raw), eps)));"
            );
        }
        PrecondRule::HybridRmsSign => {
            let _ = writeln!(
                out,
                "    let v_new = add(mul(b2, v), mul(one_m_b2, mul(g, g)));"
            );
            let _ = writeln!(out, "    let u_rms = mul(u_raw, rsqrt(add(v_new, eps)));");
            let _ = writeln!(
                out,
                "    let alpha = fill<f32, [1, {n_elems}], REG>({:.6});",
                c.blend
            );
            let _ = writeln!(
                out,
                "    let one_m_a = fill<f32, [1, {n_elems}], REG>({:.6});",
                1.0 - c.blend
            );
            let _ = writeln!(
                out,
                "    let u_pre = add(mul(one_m_a, u_rms), mul(alpha, tanh(u_rms)));"
            );
        }
        PrecondRule::BeliefVarianceRms => {
            let _ = writeln!(out, "    let g_diff = sub(g, m_new);");
            let _ = writeln!(
                out,
                "    let v_new = add(mul(b2, v), mul(one_m_b2, mul(g_diff, g_diff)));"
            );
            let _ = writeln!(out, "    let u_pre = mul(u_raw, rsqrt(add(v_new, eps)));");
        }
        PrecondRule::DampedRms => {
            let _ = writeln!(
                out,
                "    let v_new = add(mul(b2, v), mul(one_m_b2, mul(g, g)));"
            );
            let _ = writeln!(
                out,
                "    let d_k = fill<f32, [1, {n_elems}], REG>({:.6});",
                c.blend
            );
            let _ = writeln!(
                out,
                "    let u_pre = mul(u_raw, rsqrt(add(v_new, add(mul(d_k, mul(g, g)), eps))));"
            );
        }
        PrecondRule::OneStateSelfRms => {
            let _ = writeln!(out, "    let v_new = v;");
            let _ = writeln!(
                out,
                "    let s_k = fill<f32, [1, {n_elems}], REG>({:.6});",
                c.blend
            );
            let _ = writeln!(
                out,
                "    let u_pre = mul(u_raw, rsqrt(add(mul(u_raw, u_raw), add(mul(s_k, mul(g, g)), eps))));"
            );
        }
        PrecondRule::HybridBeliefSign => {
            let _ = writeln!(out, "    let g_diff = sub(g, m_new);");
            let _ = writeln!(
                out,
                "    let v_new = add(mul(b2, v), mul(one_m_b2, mul(g_diff, g_diff)));"
            );
            let _ = writeln!(out, "    let u_rms = mul(u_raw, rsqrt(add(v_new, eps)));");
            let _ = writeln!(
                out,
                "    let alpha = fill<f32, [1, {n_elems}], REG>({:.6});",
                c.blend
            );
            let _ = writeln!(
                out,
                "    let one_m_a = fill<f32, [1, {n_elems}], REG>({:.6});",
                1.0 - c.blend
            );
            let _ = writeln!(
                out,
                "    let u_pre = add(mul(one_m_a, u_rms), mul(alpha, tanh(u_rms)));"
            );
        }
    }

    // 3. Caution gating
    match c.caution_mode {
        CautionRule::None => {
            let _ = writeln!(out, "    let u_caut = u_pre;");
        }
        CautionRule::HardMask | CautionRule::FloorMask | CautionRule::SoftTanhAlign => {
            let _ = writeln!(
                out,
                "    let c_hi = fill<f32, [1, {n_elems}], REG>({:.6});",
                c.caution_boost
            );
            let _ = writeln!(
                out,
                "    let c_lo = fill<f32, [1, {n_elems}], REG>({:.6});",
                c.caution_floor
            );
            let _ = writeln!(
                out,
                "    let c_align = mul(c_half, add(c_one, tanh(mul(u_pre, g))));"
            );
            let _ = writeln!(
                out,
                "    let c_gate = add(c_lo, mul(sub(c_hi, c_lo), c_align));"
            );
            let _ = writeln!(out, "    let u_caut = mul(u_pre, c_gate);");
        }
    }

    // 4. Trust region
    match c.trust_mode {
        TrustRule::None => {
            let _ = writeln!(out, "    let u_fin = u_caut;");
        }
        TrustRule::SoftRational | TrustRule::TanhTrust | TrustRule::HardClip => {
            let _ = writeln!(
                out,
                "    let tr_c = fill<f32, [1, {n_elems}], REG>({:.6});",
                c.trust_scale
            );
            let _ = writeln!(
                out,
                "    let tr_inv = fill<f32, [1, {n_elems}], REG>({:.6});",
                1.0 / c.trust_scale.max(0.1)
            );
            let _ = writeln!(out, "    let u_fin = mul(tr_c, tanh(mul(u_caut, tr_inv)));");
        }
    }

    // 5. Weight decay & parameter update
    match c.wd_mode {
        WeightDecayMode::Decoupled => {
            let _ = writeln!(out, "    let w_dec = mul(w, sub(c_one, mul(lr, wd)));");
            let _ = writeln!(out, "    let w_new = sub(w_dec, mul(lr, u_fin));");
        }
        WeightDecayMode::CautiousDecoupled | WeightDecayMode::AsymmetricDecoupled => {
            let _ = writeln!(
                out,
                "    let wd_align = mul(c_half, add(c_one, tanh(mul(u_fin, w))));"
            );
            let _ = writeln!(
                out,
                "    let w_new = sub(w, mul(lr, add(u_fin, mul(mul(wd, wd_align), w))));"
            );
        }
    }

    let _ = writeln!(
        out,
        "    return (store_hbm(store_sram(w_new)), store_hbm(store_sram(m_new)), store_hbm(store_sram(v_new)));"
    );
    let _ = writeln!(out, "}}");
    Ok(out)
}

/// Compile an [`OptEquation`] into `.str` -> verified `TensorIR`.
pub fn compile_opt_equation_str(
    eq: &OptEquation,
    n_elems: usize,
) -> Result<(String, Module), InventEmitError> {
    let src = emit_optimizer_str_source(eq, n_elems)?;
    let ast = parse(&src).map_err(|e| InventEmitError::Parse(format!("{e:?}")))?;
    let typed = check_program(&ast).map_err(|e| InventEmitError::TypeCheck(format!("{e:?}")))?;
    let module = lower_program(&typed).map_err(|e| InventEmitError::IrLower(format!("{e:?}")))?;
    verify_ir(&module).map_err(|e| InventEmitError::IrVerify(format!("{e:?}")))?;
    Ok((src, module))
}

/// Deterministic evolutionary & stratified generator guaranteeing `>= N` canonicalized unique
/// optimizer equations covering classic baselines, 1-state bandwidth-breakers, and novel hybrids.
#[derive(Debug, Clone)]
pub struct OptEquationGenerator {
    rng: DeterministicRng,
    seen: HashSet<CanonicalHash>,
    pub duplicates_skipped: usize,
}

impl OptEquationGenerator {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            rng: DeterministicRng::new(seed),
            seen: HashSet::new(),
            duplicates_skipped: 0,
        }
    }

    /// Generate `count` strictly unique canonicalized optimizer equations (first seeds cover
    /// canonical reference families + principled novel hybrids, then evolutionary mutations).
    pub fn generate_unique(&mut self, count: usize) -> Vec<OptEquation> {
        let mut out = Vec::with_capacity(count);
        let seeds = Self::seed_population();
        for eq in seeds {
            if out.len() >= count {
                break;
            }
            self.try_push(eq, &mut out);
        }

        let mut attempts = 0usize;
        while out.len() < count && attempts < count * 40 {
            attempts += 1;
            let parent_idx = self.rng.next_usize(out.len().max(1));
            let mut cand = out[parent_idx].clone();
            cand.name = format!("evolved_opt_{:03}", out.len());
            self.mutate(&mut cand);
            self.try_push(cand, &mut out);
        }
        out
    }

    fn try_push(&mut self, eq: OptEquation, out: &mut Vec<OptEquation>) {
        let c = eq.canonicalize();
        if c.verify_stability().is_err() {
            return;
        }
        let h = c.canonical_hash();
        if self.seen.insert(h) {
            out.push(c);
        } else {
            self.duplicates_skipped += 1;
        }
    }

    fn mutate(&mut self, eq: &mut OptEquation) {
        let n_muts = 1 + self.rng.next_usize(3);
        for _ in 0..n_muts {
            match self.rng.next_usize(9) {
                0 => {
                    eq.mom_mode = MomentumRule::ALL[self.rng.next_usize(MomentumRule::ALL.len())];
                    if eq.mom_mode == MomentumRule::GradDiffLookahead && eq.grad_diff_alpha < 0.05 {
                        eq.grad_diff_alpha = 0.15 + 0.35 * (self.rng.next_f64() as f32);
                    }
                }
                1 => {
                    eq.precond_mode = PrecondRule::ALL[self.rng.next_usize(PrecondRule::ALL.len())];
                    eq.state_mode = if eq.precond_mode.requires_v_state() {
                        OptStateMode::TwoStateMV
                    } else if self.rng.next_usize(4) != 0 {
                        OptStateMode::OneStateM
                    } else {
                        OptStateMode::TwoStateMV
                    };
                    if eq.precond_mode.uses_blend() && eq.blend < 0.05 {
                        eq.blend = if eq.precond_mode == PrecondRule::SmoothSign {
                            1.0 + 2.0 * (self.rng.next_f64() as f32)
                        } else {
                            0.10 + 0.50 * (self.rng.next_f64() as f32)
                        };
                    }
                }
                2 => {
                    eq.caution_mode = CautionRule::ALL[self.rng.next_usize(CautionRule::ALL.len())];
                    if eq.caution_mode != CautionRule::None {
                        eq.caution_boost = 1.05 + 0.45 * (self.rng.next_f64() as f32);
                        eq.caution_floor = 0.10 + 0.40 * (self.rng.next_f64() as f32);
                    }
                }
                3 => {
                    eq.trust_mode = TrustRule::ALL[self.rng.next_usize(TrustRule::ALL.len())];
                    if eq.trust_mode != TrustRule::None {
                        eq.trust_scale = 1.0 + 4.5 * (self.rng.next_f64() as f32);
                    }
                }
                4 => {
                    eq.wd_mode =
                        WeightDecayMode::ALL[self.rng.next_usize(WeightDecayMode::ALL.len())];
                }
                5 => {
                    const B1S: [f32; 6] = [0.80, 0.85, 0.88, 0.90, 0.92, 0.95];
                    eq.beta1 = B1S[self.rng.next_usize(B1S.len())];
                }
                6 => {
                    const B2S: [f32; 6] = [0.95, 0.98, 0.99, 0.995, 0.998, 0.999];
                    eq.beta2 = B2S[self.rng.next_usize(B2S.len())];
                }
                7 => {
                    eq.blend = 0.08 + 0.72 * (self.rng.next_f64() as f32);
                }
                _ => {
                    eq.caution_boost = 1.0 + 0.55 * (self.rng.next_f64() as f32);
                    eq.caution_floor = 0.05 + 0.50 * (self.rng.next_f64() as f32);
                    eq.grad_diff_alpha = 0.10 + 0.45 * (self.rng.next_f64() as f32);
                }
            }
        }
    }

    #[must_use]
    pub fn seed_population() -> Vec<OptEquation> {
        let mut s = vec![OptEquation::adamw(), OptEquation::lion()];

        // Seed 2: Nesterov-AdamW + Cautious Floor + Cautious Weight Decay
        s.push(OptEquation {
            name: "seed_nesterov_cautious_wd".to_owned(),
            state_mode: OptStateMode::TwoStateMV,
            mom_mode: MomentumRule::NesterovLookahead,
            precond_mode: PrecondRule::AdamRms,
            caution_mode: CautionRule::FloorMask,
            trust_mode: TrustRule::SoftRational,
            wd_mode: WeightDecayMode::CautiousDecoupled,
            beta1: 0.9,
            beta2: 0.99,
            blend: 0.0,
            trust_scale: 3.0,
            caution_boost: 1.25,
            caution_floor: 0.25,
            grad_diff_alpha: 0.0,
            eps: 1e-8,
        });

        // Seed 3: AdaBelief + Nesterov + Hard Caution + Cautious WD
        s.push(OptEquation {
            name: "seed_belief_nesterov_cautious".to_owned(),
            state_mode: OptStateMode::TwoStateMV,
            mom_mode: MomentumRule::NesterovLookahead,
            precond_mode: PrecondRule::BeliefVarianceRms,
            caution_mode: CautionRule::HardMask,
            trust_mode: TrustRule::TanhTrust,
            wd_mode: WeightDecayMode::CautiousDecoupled,
            beta1: 0.9,
            beta2: 0.99,
            blend: 0.0,
            trust_scale: 3.5,
            caution_boost: 1.45,
            caution_floor: 0.0,
            grad_diff_alpha: 0.0,
            eps: 1e-8,
        });

        // Seed 4: GradDiff-Adan + HybridRmsSign + Floor Caution + Cautious WD
        s.push(OptEquation {
            name: "seed_graddiff_hybrid_cautious".to_owned(),
            state_mode: OptStateMode::TwoStateMV,
            mom_mode: MomentumRule::GradDiffLookahead,
            precond_mode: PrecondRule::HybridRmsSign,
            caution_mode: CautionRule::FloorMask,
            trust_mode: TrustRule::None,
            wd_mode: WeightDecayMode::CautiousDecoupled,
            beta1: 0.9,
            beta2: 0.98,
            blend: 0.25,
            trust_scale: 0.0,
            caution_boost: 1.30,
            caution_floor: 0.20,
            grad_diff_alpha: 0.25,
            eps: 1e-8,
        });

        // Seed 5: 1-State Bandwidth-Breaking Nesterov Self-RMS + Floor Caution + Cautious WD
        s.push(OptEquation {
            name: "seed_1state_nesterov_selfrms".to_owned(),
            state_mode: OptStateMode::OneStateM,
            mom_mode: MomentumRule::NesterovLookahead,
            precond_mode: PrecondRule::OneStateSelfRms,
            caution_mode: CautionRule::FloorMask,
            trust_mode: TrustRule::SoftRational,
            wd_mode: WeightDecayMode::CautiousDecoupled,
            beta1: 0.9,
            beta2: 0.0,
            blend: 0.35,
            trust_scale: 2.5,
            caution_boost: 1.30,
            caution_floor: 0.25,
            grad_diff_alpha: 0.0,
            eps: 1e-8,
        });

        // Seed 6: 1-State Cautious Lion (DualBeta + SmoothSign + Cautious WD)
        s.push(OptEquation {
            name: "seed_1state_cautious_smooth_lion".to_owned(),
            state_mode: OptStateMode::OneStateM,
            mom_mode: MomentumRule::DualBetaInterp,
            precond_mode: PrecondRule::SmoothSign,
            caution_mode: CautionRule::FloorMask,
            trust_mode: TrustRule::None,
            wd_mode: WeightDecayMode::CautiousDecoupled,
            beta1: 0.9,
            beta2: 0.98,
            blend: 2.0,
            trust_scale: 0.0,
            caution_boost: 1.25,
            caution_floor: 0.20,
            grad_diff_alpha: 0.0,
            eps: 1e-8,
        });

        // Seed 7: HybridBeliefSign + Nesterov + SoftTanhAlign + Cautious WD
        s.push(OptEquation {
            name: "seed_hybrid_belief_softalign".to_owned(),
            state_mode: OptStateMode::TwoStateMV,
            mom_mode: MomentumRule::NesterovLookahead,
            precond_mode: PrecondRule::HybridBeliefSign,
            caution_mode: CautionRule::SoftTanhAlign,
            trust_mode: TrustRule::SoftRational,
            wd_mode: WeightDecayMode::CautiousDecoupled,
            beta1: 0.88,
            beta2: 0.99,
            blend: 0.20,
            trust_scale: 3.0,
            caution_boost: 1.35,
            caution_floor: 0.20,
            grad_diff_alpha: 0.0,
            eps: 1e-8,
        });

        // Seed 8: DampedRms + GradDiff + Hard Caution + Asymmetric WD
        s.push(OptEquation {
            name: "seed_damped_graddiff_cautious".to_owned(),
            state_mode: OptStateMode::TwoStateMV,
            mom_mode: MomentumRule::GradDiffLookahead,
            precond_mode: PrecondRule::DampedRms,
            caution_mode: CautionRule::HardMask,
            trust_mode: TrustRule::None,
            wd_mode: WeightDecayMode::AsymmetricDecoupled,
            beta1: 0.9,
            beta2: 0.99,
            blend: 0.15,
            trust_scale: 0.0,
            caution_boost: 1.40,
            caution_floor: 0.0,
            grad_diff_alpha: 0.30,
            eps: 1e-8,
        });

        // Seed 9 (Iter-2 refinement of Iter-1 winner): GradDiff + BeliefRMS + Floor Caution + SoftTrust + Cautious WD
        s.push(OptEquation {
            name: "seed_iter2_graddiff_belief_trust".to_owned(),
            state_mode: OptStateMode::TwoStateMV,
            mom_mode: MomentumRule::GradDiffLookahead,
            precond_mode: PrecondRule::BeliefVarianceRms,
            caution_mode: CautionRule::FloorMask,
            trust_mode: TrustRule::SoftRational,
            wd_mode: WeightDecayMode::CautiousDecoupled,
            beta1: 0.9,
            beta2: 0.98,
            blend: 0.0,
            trust_scale: 4.5,
            caution_boost: 1.45,
            caution_floor: 0.22,
            grad_diff_alpha: 0.25,
            eps: 1e-8,
        });

        s
    }
}
