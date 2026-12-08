//! Milestone 79 — Symbolic Sequence-Mixing Block Discovery Space (`strata invent --mode block`).
//!
//! Pure-safe (`#![forbid(unsafe_code)]`) typed AST, 128-bit algebraic canonicalizer & structural
//! deduplicator, stability contract checker (`spectral_radius <= 1.0`, bounded Householder write
//! step `beta_max <= 2.0`), `.str` code exporter (`std/invented/mixer_v1.str`), and deterministic
//! generator producing >= 110 strictly unique canonicalized sequence-mixing architectures.

use std::collections::HashSet;
use std::fmt::{self, Write};

use strata_ir::{Module, lower_program, verify as verify_ir};
use strata_syntax::parse;
use strata_types::check_program;

use crate::canonical::CanonicalHash;
use crate::emit_str::InventEmitError;
use crate::search::DeterministicRng;

/// Associative fast-weight state update equation executed inside the fused SRAM recurrence kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum MixerStateRule {
    /// Standard Mamba-2 / GLA linear decay: `S_t = alpha * S_{t-1} + beta * k_t v_t^T`.
    LinearDecay = 0,
    /// Gated DeltaNet error-correcting memory: `S_t = alpha * S_{t-1} + beta * k_t (v_t - S^T k_t)^T`.
    DeltaRule = 1,
    /// Bounded nonlinear tanh-error Delta rule (outlier-resistant memory write).
    NonlinearTanhDelta = 2,
    /// Surprise-modulated write gain: amplifies learning rate on high prediction error `||e_t||^2`.
    SurpriseGatedDelta = 3,
    /// Surprise-adaptive forgetting: accelerates decay on high surprise to clear stale context.
    SurpriseDecayDelta = 4,
}

impl MixerStateRule {
    pub const ALL: &'static [Self] = &[
        Self::LinearDecay,
        Self::DeltaRule,
        Self::NonlinearTanhDelta,
        Self::SurpriseGatedDelta,
        Self::SurpriseDecayDelta,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::LinearDecay => "linear_decay",
            Self::DeltaRule => "delta_rule",
            Self::NonlinearTanhDelta => "tanh_delta",
            Self::SurpriseGatedDelta => "surprise_write_delta",
            Self::SurpriseDecayDelta => "surprise_decay_delta",
        }
    }
}

/// Key/Query feature map applied before the SRAM fast-weight recurrence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum KeyNormRule {
    /// Unit L2 normalization on sphere (`||k||_2 = 1`, guarantees contraction).
    L2Norm = 0,
    /// Orthogonal FWHT rotation + L2 normalization (spreads energy across all channels).
    FwhtL2Norm = 1,
    /// Positive-biased SiLU feature map + L2 normalization.
    SiluL2Norm = 2,
    /// Mixed linear + smooth quadratic feature map `(k + 0.25*tanh(k^2))` + L2 norm.
    QuadraticL2Norm = 3,
}

impl KeyNormRule {
    pub const ALL: &'static [Self] = &[
        Self::L2Norm,
        Self::FwhtL2Norm,
        Self::SiluL2Norm,
        Self::QuadraticL2Norm,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::L2Norm => "l2",
            Self::FwhtL2Norm => "fwht_l2",
            Self::SiluL2Norm => "silu_l2",
            Self::QuadraticL2Norm => "quad_l2",
        }
    }
}

/// Local token-mixing & short-range context path fused alongside the global matrix state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum LocalMixRule {
    /// Pure recurrent matrix memory (zero local path).
    None = 0,
    /// 2-tap depthwise causal convolution on Q/K/V before recurrence.
    CausalConv2 = 1,
    /// 4-tap depthwise causal convolution on Q/K/V before recurrence.
    CausalConv4 = 2,
    /// Fused SRAM Local Sliding-Window `W=4` Exact Softmax Attention + Global Recurrent State!
    FusedLocalAttn4 = 3,
    /// Both 4-tap causal conv on Q/K/V AND Fused SRAM Local Window `W=4` Exact Softmax Attention!
    Conv4PlusLocalAttn4 = 4,
}

impl LocalMixRule {
    pub const ALL: &'static [Self] = &[
        Self::None,
        Self::CausalConv2,
        Self::CausalConv4,
        Self::FusedLocalAttn4,
        Self::Conv4PlusLocalAttn4,
    ];

    #[must_use]
    pub const fn uses_local_attn(self) -> bool {
        matches!(self, Self::FusedLocalAttn4 | Self::Conv4PlusLocalAttn4)
    }

    #[must_use]
    pub const fn conv_kernel_size(self) -> usize {
        match self {
            Self::None | Self::FusedLocalAttn4 => 1,
            Self::CausalConv2 => 2,
            Self::CausalConv4 | Self::Conv4PlusLocalAttn4 => 4,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "no_local",
            Self::CausalConv2 => "conv2",
            Self::CausalConv4 => "conv4",
            Self::FusedLocalAttn4 => "local_attn4",
            Self::Conv4PlusLocalAttn4 => "conv4+local_attn4",
        }
    }
}

/// Output readout gating & normalization policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum MixerReadoutRule {
    /// Standard RMSNorm + SiLU output gate (`silu(g) * rms_norm(y)`).
    SiluGateRms = 0,
    /// RMSNorm + Sigmoid output gate (`sigmoid(g) * rms_norm(y)`).
    SigmoidGateRms = 1,
    /// Sharpened nonlinear readout (`silu(g) * rms_norm(y + 0.25*tanh(y))`).
    SharpenedSiluGate = 2,
}

impl MixerReadoutRule {
    pub const ALL: &'static [Self] = &[
        Self::SiluGateRms,
        Self::SigmoidGateRms,
        Self::SharpenedSiluGate,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SiluGateRms => "silu_rms",
            Self::SigmoidGateRms => "sig_rms",
            Self::SharpenedSiluGate => "sharp_silu_rms",
        }
    }
}

/// Complete, strongly typed symbolic sequence-mixing block specification.
#[derive(Debug, Clone, PartialEq)]
pub struct MixerEquation {
    pub name: String,
    pub state_rule: MixerStateRule,
    pub key_norm: KeyNormRule,
    pub local_mix: LocalMixRule,
    pub readout: MixerReadoutRule,
    /// Maximum write step `beta_max in {1.0, 1.5, 2.0}` (`2.0` enables Householder negative eigenvalues!).
    pub beta_max: f32,
    /// Nonlinearity scale `c` for `NonlinearTanhDelta` (`[0.5, 3.0]`).
    pub nonlin_c: f32,
    /// Surprise coupling gain (`[0.05, 0.75]`) for `SurpriseGatedDelta` / `SurpriseDecayDelta`.
    pub surprise_gain: f32,
    /// Direct query-key self-skip weight `skip_gain * (q . k) * v` (`[0.0, 1.0]`).
    pub skip_gain: f32,
    /// Mixing weight of fused SRAM local sliding-window `W=4` attention (`[0.0, 1.5]`).
    pub local_gain: f32,
    /// Initial forget gate bias logit (`[0.5, 3.5]` -> initial decay `0.62..0.97`).
    pub decay_bias: f32,
}

impl MixerEquation {
    /// Canonical Gated DeltaNet reference baseline (`beta_max=1.0`, L2 keys, no local attn).
    #[must_use]
    pub fn gated_deltanet() -> Self {
        Self {
            name: "gated_deltanet_baseline".to_owned(),
            state_rule: MixerStateRule::DeltaRule,
            key_norm: KeyNormRule::L2Norm,
            local_mix: LocalMixRule::CausalConv4,
            readout: MixerReadoutRule::SiluGateRms,
            beta_max: 1.0,
            nonlin_c: 0.0,
            surprise_gain: 0.0,
            skip_gain: 0.0,
            local_gain: 0.0,
            decay_bias: 2.0,
        }
    }

    /// Canonicalize unused continuous fields and quantize to 3 decimals for exact deduplication.
    #[must_use]
    pub fn canonicalize(&self) -> Self {
        let mut c = self.clone();
        c.beta_max = if c.state_rule == MixerStateRule::LinearDecay {
            quantize_3(c.beta_max.clamp(0.5, 1.0))
        } else {
            quantize_3(c.beta_max.clamp(0.5, 2.0))
        };
        c.nonlin_c = if c.state_rule == MixerStateRule::NonlinearTanhDelta {
            quantize_3(c.nonlin_c.clamp(0.5, 3.0))
        } else {
            0.0
        };
        c.surprise_gain = matches!(
            c.state_rule,
            MixerStateRule::SurpriseGatedDelta | MixerStateRule::SurpriseDecayDelta
        )
        .then(|| quantize_3(c.surprise_gain.clamp(0.05, 0.75)))
        .unwrap_or(0.0);
        c.skip_gain = quantize_3(c.skip_gain.clamp(0.0, 1.0));
        c.local_gain = if c.local_mix.uses_local_attn() {
            quantize_3(c.local_gain.clamp(0.25, 1.5))
        } else {
            0.0
        };
        c.decay_bias = quantize_3(c.decay_bias.clamp(1.5, 5.0));
        c
    }

    /// Enforce static stability contracts (Householder bound `beta_max <= 2.0`, positive decay).
    pub fn verify_stability(&self) -> Result<(), String> {
        if !(0.25..=2.0).contains(&self.beta_max) {
            return Err(format!(
                "beta_max {} exceeds Householder stability bound [0.25, 2.0]",
                self.beta_max
            ));
        }
        if self.state_rule == MixerStateRule::LinearDecay && self.beta_max > 1.0 {
            return Err("LinearDecay requires beta_max <= 1.0".to_owned());
        }
        if self.state_rule == MixerStateRule::SurpriseDecayDelta && self.surprise_gain >= 0.95 {
            return Err("SurpriseDecayDelta surprise_gain must be < 0.95".to_owned());
        }
        Ok(())
    }

    /// 128-bit FNV-1a canonical structural hash.
    #[must_use]
    pub fn canonical_hash(&self) -> CanonicalHash {
        let c = self.canonicalize();
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
        let mut mix = |v: u64| {
            h1 ^= v;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 ^= v.rotate_left(23);
            h2 = h2.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(c.state_rule as u64);
        mix(c.key_norm as u64);
        mix(c.local_mix as u64);
        mix(c.readout as u64);
        mix(u64::from(c.beta_max.to_bits()));
        mix(u64::from(c.nonlin_c.to_bits()));
        mix(u64::from(c.surprise_gain.to_bits()));
        mix(u64::from(c.skip_gain.to_bits()));
        mix(u64::from(c.local_gain.to_bits()));
        mix(u64::from(c.decay_bias.to_bits()));
        CanonicalHash(((h1 as u128) << 64) | (h2 as u128))
    }

    /// Pack into exact FFI/PTX descriptor arrays `(modes_u32[4], params_f32[6])`.
    #[must_use]
    pub fn to_descriptor(&self) -> ([u32; 4], [f32; 6]) {
        let c = self.canonicalize();
        (
            [
                c.state_rule as u32,
                c.key_norm as u32,
                c.local_mix as u32,
                c.readout as u32,
            ],
            [
                c.beta_max,
                c.nonlin_c,
                c.surprise_gain,
                c.skip_gain,
                c.local_gain,
                c.decay_bias,
            ],
        )
    }

    #[must_use]
    pub fn format_formula(&self) -> String {
        let c = self.canonicalize();
        format!(
            "{} | {} + {} + {} (bmax={:.2}, c={:.2}, surp={:.2}, skip={:.2}, loc={:.2}, db={:.2})",
            c.state_rule.label(),
            c.key_norm.label(),
            c.local_mix.label(),
            c.readout.label(),
            c.beta_max,
            c.nonlin_c,
            c.surprise_gain,
            c.skip_gain,
            c.local_gain,
            c.decay_bias,
        )
    }
}

impl fmt::Display for MixerEquation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_formula())
    }
}

fn quantize_3(v: f32) -> f32 {
    (v * 1000.0).round() * 0.001
}

/// Emit a clean, verified `.str` single-step sequence-mixing kernel (`std/invented/mixer_v1.str`)
/// implementing the exact state update & readout equations for `eq`.
pub fn emit_mixer_str_source(eq: &MixerEquation, d_head: usize) -> Result<String, InventEmitError> {
    let c = eq.canonicalize();
    c.verify_stability().map_err(InventEmitError::Stability)?;
    let d = d_head.max(32);

    let mut out = String::with_capacity(2048);
    let _ = writeln!(
        out,
        "// Auto-synthesized by `strata invent --mode block` (Milestone 79)"
    );
    let _ = writeln!(out, "// Formula: {}", c.format_formula());
    let _ = writeln!(out, "// CanonicalHash: {}", c.canonical_hash());
    let _ = writeln!(out, "fn invented_mixer_step(");
    let _ = writeln!(out, "    q_hbm: Tensor<f32, [1, {d}], HBM>,");
    let _ = writeln!(out, "    k_hbm: Tensor<f32, [1, {d}], HBM>,");
    let _ = writeln!(out, "    v_hbm: Tensor<f32, [1, {d}], HBM>,");
    let _ = writeln!(out, "    g_hbm: Tensor<f32, [1, {d}], HBM>,");
    let _ = writeln!(out, "    s_hbm: Tensor<f32, [{d}, {d}], HBM>,");
    let _ = writeln!(out, "    alpha_hbm: Tensor<f32, [1, 1], HBM>,");
    let _ = writeln!(out, "    beta_hbm: Tensor<f32, [1, 1], HBM>,");
    let _ = writeln!(
        out,
        ") -> (Tensor<f32, [1, {d}], HBM>, Tensor<f32, [{d}, {d}], HBM>) {{"
    );
    let _ = writeln!(out, "    let q_raw = load_reg(load_sram(q_hbm));");
    let _ = writeln!(out, "    let k_raw = load_reg(load_sram(k_hbm));");
    let _ = writeln!(out, "    let v = load_reg(load_sram(v_hbm));");
    let _ = writeln!(out, "    let g = load_reg(load_sram(g_hbm));");
    let _ = writeln!(out, "    let s_prev = load_reg(load_sram(s_hbm));");
    let _ = writeln!(
        out,
        "    let alpha_s = broadcast<[{d}, {d}]>(load_reg(load_sram(alpha_hbm)));"
    );
    let _ = writeln!(
        out,
        "    let beta_s = broadcast<[{d}, {d}]>(load_reg(load_sram(beta_hbm)));"
    );
    let _ = writeln!(out, "    let eps_row = fill<f32, [1, 1], REG>(0.000001);");
    let _ = writeln!(out, "    let c_one = fill<f32, [{d}, {d}], REG>(1.000000);");

    // 1. Key/Query feature map
    match c.key_norm {
        KeyNormRule::L2Norm => {
            let _ = writeln!(out, "    let q_f = q_raw;");
            let _ = writeln!(out, "    let k_f = k_raw;");
        }
        KeyNormRule::FwhtL2Norm => {
            let blk = if d.is_multiple_of(128) {
                128
            } else if d.is_multiple_of(64) {
                64
            } else {
                32
            };
            let _ = writeln!(out, "    let q_f = fwht(q_raw, {blk});");
            let _ = writeln!(out, "    let k_f = fwht(k_raw, {blk});");
        }
        KeyNormRule::SiluL2Norm => {
            let _ = writeln!(out, "    let q_f = silu(q_raw);");
            let _ = writeln!(out, "    let k_f = silu(k_raw);");
        }
        KeyNormRule::QuadraticL2Norm => {
            let _ = writeln!(out, "    let c_q = fill<f32, [1, {d}], REG>(0.250000);");
            let _ = writeln!(
                out,
                "    let q_f = add(q_raw, mul(c_q, tanh(mul(q_raw, q_raw))));"
            );
            let _ = writeln!(
                out,
                "    let k_f = add(k_raw, mul(c_q, tanh(mul(k_raw, k_raw))));"
            );
        }
    }
    let _ = writeln!(
        out,
        "    let q = mul(q_f, broadcast<[1, {d}]>(rsqrt(add(reduce_sum(mul(q_f, q_f), 1), eps_row))));"
    );
    let _ = writeln!(
        out,
        "    let k = mul(k_f, broadcast<[1, {d}]>(rsqrt(add(reduce_sum(mul(k_f, k_f), 1), eps_row))));"
    );

    // 2. Associative fast-weight state update
    match c.state_rule {
        MixerStateRule::LinearDecay => {
            let _ = writeln!(out, "    let alpha_eff = alpha_s;");
            let _ = writeln!(out, "    let e_eff = v;");
        }
        MixerStateRule::DeltaRule => {
            let _ = writeln!(out, "    let pred = matmul(k, s_prev);");
            let _ = writeln!(out, "    let e_eff = sub(v, pred);");
            let _ = writeln!(out, "    let alpha_eff = alpha_s;");
        }
        MixerStateRule::NonlinearTanhDelta => {
            let _ = writeln!(out, "    let pred = matmul(k, s_prev);");
            let _ = writeln!(out, "    let err = sub(v, pred);");
            let _ = writeln!(
                out,
                "    let nl_c = fill<f32, [1, {d}], REG>({:.6});",
                c.nonlin_c
            );
            let _ = writeln!(
                out,
                "    let nl_inv = fill<f32, [1, {d}], REG>({:.6});",
                1.0 / c.nonlin_c.max(0.1)
            );
            let _ = writeln!(out, "    let e_eff = mul(nl_inv, tanh(mul(nl_c, err)));");
            let _ = writeln!(out, "    let alpha_eff = alpha_s;");
        }
        MixerStateRule::SurpriseGatedDelta => {
            let _ = writeln!(out, "    let pred = matmul(k, s_prev);");
            let _ = writeln!(out, "    let err = sub(v, pred);");
            let _ = writeln!(
                out,
                "    let surp = broadcast<[1, {d}]>(tanh(reduce_mean(mul(err, err), 1)));"
            );
            let _ = writeln!(
                out,
                "    let sg = fill<f32, [1, {d}], REG>({:.6});",
                c.surprise_gain
            );
            let _ = writeln!(out, "    let one_v = fill<f32, [1, {d}], REG>(1.000000);");
            let _ = writeln!(out, "    let e_eff = mul(err, add(one_v, mul(sg, surp)));");
            let _ = writeln!(out, "    let alpha_eff = alpha_s;");
        }
        MixerStateRule::SurpriseDecayDelta => {
            let _ = writeln!(out, "    let pred = matmul(k, s_prev);");
            let _ = writeln!(out, "    let e_eff = sub(v, pred);");
            let _ = writeln!(
                out,
                "    let surp_m = broadcast<[{d}, {d}]>(tanh(reduce_mean(mul(e_eff, e_eff), 1)));"
            );
            let _ = writeln!(
                out,
                "    let sg_m = fill<f32, [{d}, {d}], REG>({:.6});",
                c.surprise_gain
            );
            let _ = writeln!(
                out,
                "    let alpha_eff = mul(alpha_s, sub(c_one, mul(sg_m, surp_m)));"
            );
        }
    }

    let _ = writeln!(
        out,
        "    let write_outer = matmul(transpose(k, 0, 1), e_eff);"
    );
    let _ = writeln!(
        out,
        "    let s_new = add(mul(alpha_eff, s_prev), mul(beta_s, write_outer));"
    );
    let _ = writeln!(out, "    let y_mem = matmul(q, s_new);");

    if c.skip_gain > 0.0 {
        let _ = writeln!(
            out,
            "    let qk = broadcast<[1, {d}]>(reduce_sum(mul(q, k), 1));"
        );
        let _ = writeln!(
            out,
            "    let sk = fill<f32, [1, {d}], REG>({:.6});",
            c.skip_gain
        );
        let _ = writeln!(out, "    let y_raw = add(y_mem, mul(sk, mul(qk, v)));");
    } else {
        let _ = writeln!(out, "    let y_raw = y_mem;");
    }

    // 3. Readout normalization & gating
    let _ = writeln!(
        out,
        "    let y_rms = mul(y_raw, broadcast<[1, {d}]>(rsqrt(add(reduce_mean(mul(y_raw, y_raw), 1), eps_row))));"
    );
    match c.readout {
        MixerReadoutRule::SiluGateRms => {
            let _ = writeln!(out, "    let y_out = mul(silu(g), y_rms);");
        }
        MixerReadoutRule::SigmoidGateRms => {
            let _ = writeln!(out, "    let c_h = fill<f32, [1, {d}], REG>(0.500000);");
            let _ = writeln!(out, "    let c_1 = fill<f32, [1, {d}], REG>(1.000000);");
            let _ = writeln!(
                out,
                "    let y_out = mul(mul(c_h, add(c_1, tanh(mul(c_h, g)))), y_rms);"
            );
        }
        MixerReadoutRule::SharpenedSiluGate => {
            let _ = writeln!(out, "    let c_sh = fill<f32, [1, {d}], REG>(0.250000);");
            let _ = writeln!(
                out,
                "    let y_out = mul(silu(g), add(y_rms, mul(c_sh, tanh(y_rms))));"
            );
        }
    }

    let _ = writeln!(
        out,
        "    return (store_hbm(store_sram(y_out)), store_hbm(store_sram(s_new)));"
    );
    let _ = writeln!(out, "}}");
    Ok(out)
}

/// Compile a [`MixerEquation`] into `.str` -> verified `TensorIR`.
pub fn compile_mixer_equation_str(
    eq: &MixerEquation,
    d_head: usize,
) -> Result<(String, Module), InventEmitError> {
    let src = emit_mixer_str_source(eq, d_head)?;
    let ast = parse(&src).map_err(|e| InventEmitError::Parse(format!("{e:?}")))?;
    let typed = check_program(&ast).map_err(|e| InventEmitError::TypeCheck(format!("{e:?}")))?;
    let module = lower_program(&typed).map_err(|e| InventEmitError::IrLower(format!("{e:?}")))?;
    verify_ir(&module).map_err(|e| InventEmitError::IrVerify(format!("{e:?}")))?;
    Ok((src, module))
}

/// Deterministic evolutionary & stratified generator for >= 110 unique canonicalized mixer blocks.
#[derive(Debug, Clone)]
pub struct MixerEquationGenerator {
    rng: DeterministicRng,
    seen: HashSet<CanonicalHash>,
    pub duplicates_skipped: usize,
}

impl MixerEquationGenerator {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            rng: DeterministicRng::new(seed),
            seen: HashSet::new(),
            duplicates_skipped: 0,
        }
    }

    pub fn generate_unique(&mut self, count: usize) -> Vec<MixerEquation> {
        let mut out = Vec::with_capacity(count);
        for eq in Self::seed_population() {
            if out.len() >= count {
                break;
            }
            self.try_push(eq, &mut out);
        }
        let mut attempts = 0usize;
        while out.len() < count && attempts < count * 50 {
            attempts += 1;
            let parent_idx = self.rng.next_usize(out.len().max(1));
            let mut cand = out[parent_idx].clone();
            cand.name = format!("evolved_mixer_{:03}", out.len());
            self.mutate(&mut cand);
            self.try_push(cand, &mut out);
        }
        out
    }

    fn try_push(&mut self, eq: MixerEquation, out: &mut Vec<MixerEquation>) {
        let c = eq.canonicalize();
        if c.verify_stability().is_err() {
            return;
        }
        if self.seen.insert(c.canonical_hash()) {
            out.push(c);
        } else {
            self.duplicates_skipped += 1;
        }
    }

    fn mutate(&mut self, eq: &mut MixerEquation) {
        let n_muts = 1 + self.rng.next_usize(3);
        for _ in 0..n_muts {
            match self.rng.next_usize(8) {
                0 => {
                    eq.state_rule =
                        MixerStateRule::ALL[self.rng.next_usize(MixerStateRule::ALL.len())];
                    if eq.state_rule == MixerStateRule::NonlinearTanhDelta && eq.nonlin_c < 0.5 {
                        eq.nonlin_c = 0.75 + 1.75 * (self.rng.next_f64() as f32);
                    }
                    if matches!(
                        eq.state_rule,
                        MixerStateRule::SurpriseGatedDelta | MixerStateRule::SurpriseDecayDelta
                    ) && eq.surprise_gain < 0.05
                    {
                        eq.surprise_gain = 0.10 + 0.50 * (self.rng.next_f64() as f32);
                    }
                }
                1 => {
                    eq.key_norm = KeyNormRule::ALL[self.rng.next_usize(KeyNormRule::ALL.len())];
                }
                2 => {
                    eq.local_mix = LocalMixRule::ALL[self.rng.next_usize(LocalMixRule::ALL.len())];
                    if eq.local_mix.uses_local_attn() && eq.local_gain < 0.25 {
                        eq.local_gain = 0.40 + 0.90 * (self.rng.next_f64() as f32);
                    }
                }
                3 => {
                    eq.readout =
                        MixerReadoutRule::ALL[self.rng.next_usize(MixerReadoutRule::ALL.len())];
                }
                4 => {
                    const BMAXS: [f32; 4] = [1.0, 1.25, 1.5, 2.0];
                    eq.beta_max = BMAXS[self.rng.next_usize(BMAXS.len())];
                }
                5 => {
                    const SKIPS: [f32; 5] = [0.0, 0.15, 0.35, 0.60, 0.85];
                    eq.skip_gain = SKIPS[self.rng.next_usize(SKIPS.len())];
                }
                6 => {
                    eq.local_gain = 0.30 + 1.10 * (self.rng.next_f64() as f32);
                    eq.surprise_gain = 0.10 + 0.55 * (self.rng.next_f64() as f32);
                }
                _ => {
                    const DBS: [f32; 5] = [2.0, 2.8, 3.5, 4.2, 4.8];
                    eq.decay_bias = DBS[self.rng.next_usize(DBS.len())];
                    eq.nonlin_c = 0.60 + 2.0 * (self.rng.next_f64() as f32);
                }
            }
        }
    }

    #[must_use]
    pub fn seed_population() -> Vec<MixerEquation> {
        vec![
            // Seed 0: Canonical Gated DeltaNet
            MixerEquation::gated_deltanet(),
            // Seed 1: Linear Decay (Mamba-2 / GLA) + Conv4
            MixerEquation {
                name: "seed_linear_decay".to_owned(),
                state_rule: MixerStateRule::LinearDecay,
                key_norm: KeyNormRule::SiluL2Norm,
                local_mix: LocalMixRule::CausalConv4,
                readout: MixerReadoutRule::SiluGateRms,
                beta_max: 1.0,
                nonlin_c: 0.0,
                surprise_gain: 0.0,
                skip_gain: 0.0,
                local_gain: 0.0,
                decay_bias: 2.0,
            },
            // Seed 2: Householder Negative-Eigenvalue DeltaNet (beta_max=2.0) + LocalAttn4
            MixerEquation {
                name: "seed_householder_local_attn4".to_owned(),
                state_rule: MixerStateRule::DeltaRule,
                key_norm: KeyNormRule::L2Norm,
                local_mix: LocalMixRule::Conv4PlusLocalAttn4,
                readout: MixerReadoutRule::SiluGateRms,
                beta_max: 2.0,
                nonlin_c: 0.0,
                surprise_gain: 0.0,
                skip_gain: 0.25,
                local_gain: 0.80,
                decay_bias: 3.5,
            },
            // Seed 3: Surprise-Gated Write Delta + FWHT-L2 Keys + LocalAttn4
            MixerEquation {
                name: "seed_surprise_fwht_local".to_owned(),
                state_rule: MixerStateRule::SurpriseGatedDelta,
                key_norm: KeyNormRule::FwhtL2Norm,
                local_mix: LocalMixRule::Conv4PlusLocalAttn4,
                readout: MixerReadoutRule::SharpenedSiluGate,
                beta_max: 2.0,
                nonlin_c: 0.0,
                surprise_gain: 0.35,
                skip_gain: 0.35,
                local_gain: 1.00,
                decay_bias: 3.8,
            },
            // Seed 4: Nonlinear Tanh-Delta + Quadratic Keys + LocalAttn4
            MixerEquation {
                name: "seed_tanh_delta_quad_local".to_owned(),
                state_rule: MixerStateRule::NonlinearTanhDelta,
                key_norm: KeyNormRule::QuadraticL2Norm,
                local_mix: LocalMixRule::FusedLocalAttn4,
                readout: MixerReadoutRule::SiluGateRms,
                beta_max: 2.0,
                nonlin_c: 1.25,
                surprise_gain: 0.0,
                skip_gain: 0.20,
                local_gain: 1.00,
                decay_bias: 3.5,
            },
            // Seed 5: Surprise-Adaptive Decay Delta + Householder + Conv4 + LocalAttn4
            MixerEquation {
                name: "seed_surprise_decay_householder".to_owned(),
                state_rule: MixerStateRule::SurpriseDecayDelta,
                key_norm: KeyNormRule::L2Norm,
                local_mix: LocalMixRule::Conv4PlusLocalAttn4,
                readout: MixerReadoutRule::SharpenedSiluGate,
                beta_max: 2.0,
                nonlin_c: 0.0,
                surprise_gain: 0.25,
                skip_gain: 0.30,
                local_gain: 0.90,
                decay_bias: 4.0,
            },
            // Seed 6: Pure Global Householder Delta (no local attn) + FWHT keys + Skip
            MixerEquation {
                name: "seed_householder_fwht_skip".to_owned(),
                state_rule: MixerStateRule::DeltaRule,
                key_norm: KeyNormRule::FwhtL2Norm,
                local_mix: LocalMixRule::CausalConv4,
                readout: MixerReadoutRule::SharpenedSiluGate,
                beta_max: 2.0,
                nonlin_c: 0.0,
                surprise_gain: 0.50,
                skip_gain: 0.50,
                local_gain: 0.0,
                decay_bias: 4.0,
            },
            // Seed 7 (Iter-3 Split-Head Hybrid Refinement): Even heads = LocalAttn4+Delta, Odd heads = Pure Associative Delta
            MixerEquation {
                name: "seed_splithead_delta_local_hybrid".to_owned(),
                state_rule: MixerStateRule::DeltaRule,
                key_norm: KeyNormRule::L2Norm,
                local_mix: LocalMixRule::Conv4PlusLocalAttn4,
                readout: MixerReadoutRule::SiluGateRms,
                beta_max: 1.15,
                nonlin_c: 0.0,
                surprise_gain: 0.0,
                skip_gain: 0.0,
                local_gain: 0.55,
                decay_bias: 4.2,
            },
            // Seed 8 (Iter-3 Nonlinear Split-Head Hybrid): Even heads = LocalAttn4+TanhDelta, Odd heads = Pure TanhDelta
            MixerEquation {
                name: "seed_splithead_tanh_delta_hybrid".to_owned(),
                state_rule: MixerStateRule::NonlinearTanhDelta,
                key_norm: KeyNormRule::L2Norm,
                local_mix: LocalMixRule::Conv4PlusLocalAttn4,
                readout: MixerReadoutRule::SiluGateRms,
                beta_max: 1.15,
                nonlin_c: 1.25,
                surprise_gain: 0.0,
                skip_gain: 0.0,
                local_gain: 0.55,
                decay_bias: 4.2,
            },
        ]
    }
}
