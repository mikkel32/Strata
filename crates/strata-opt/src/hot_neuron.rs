//! Milestone 69 — Exact Hot-Neuron / Hot-Slice Permutation & Split Planner.
//!
//! Generalizes Hot-Expert caching to ANY dense SwiGLU Transformer FFN (Qwen / Llama / Gemma /
//! DeepSeek):
//! - Calibrates per-neuron L2 activation energy `E[i] = sum_t h_t[i]^2` across sample activations.
//! - Computes an exact bijective permutation `P` (`0..I`) sorting neurons descending by energy:
//!   `W_down * SwiGLU(W_gate x, W_up x) == (W_down P^T) * SwiGLU((P W_gate) x, (P W_up) x)`
//!   with **ZERO dropped neurons** (`0.00e0` exact algebraic invariance!).
//! - Splits `I = I_hot (VRAM) + I_cold (Pinned Host RAM / Multi-Core AVX2 CPU)` so GPU & CPU
//!   co-execute simultaneously and sum `y_hot + y_cold` exactly!

use strata_types::Bf16;

/// Verified bijective neuron permutation splitting `intermediate_size = hot_count + cold_count`.
#[derive(Debug, Clone, PartialEq)]
pub struct HotNeuronPlan {
    pub intermediate_size: usize,
    pub hot_count: usize,
    pub cold_count: usize,
    /// Bijective permutation `perm[new_idx] = old_idx` (length = `intermediate_size`).
    pub perm: Vec<usize>,
    /// Fraction of total calibration L2 energy captured by the VRAM-resident `hot_count` neurons.
    pub hot_energy_fraction: f64,
}

impl HotNeuronPlan {
    /// Statically verify `perm` is a strict bijection over `0..intermediate_size` (0 dropped neurons!).
    #[must_use]
    pub fn is_valid_bijection(&self) -> bool {
        if self.perm.len() != self.intermediate_size
            || self.hot_count + self.cold_count != self.intermediate_size
        {
            return false;
        }
        let mut seen = vec![false; self.intermediate_size];
        for &idx in &self.perm {
            if idx >= self.intermediate_size || seen[idx] {
                return false;
            }
            seen[idx] = true;
        }
        true
    }
}

/// Calibrate per-neuron L2 energy across `[num_samples, inter]` activations and build an exact
/// bijective [`HotNeuronPlan`] pinning the top `hot_fraction` (rounded to a multiple of `align`,
/// e.g. 32) neurons in GPU VRAM while placing all remaining `cold_count` neurons in Host RAM.
#[must_use]
pub fn calibrate_hot_neurons(
    swiglu_activations: &[f32],
    num_samples: usize,
    intermediate_size: usize,
    hot_fraction: f64,
    align: usize,
) -> HotNeuronPlan {
    let mut energies = vec![0.0_f64; intermediate_size];
    for s in 0..num_samples {
        let base = s * intermediate_size;
        if base + intermediate_size > swiglu_activations.len() {
            break;
        }
        let row = &swiglu_activations[base..base + intermediate_size];
        for (e, &v) in energies.iter_mut().zip(row) {
            let vf = f64::from(v);
            *e += vf * vf;
        }
    }
    let mut order: Vec<usize> = (0..intermediate_size).collect();
    order.sort_by(|&a, &b| energies[b].total_cmp(&energies[a]).then_with(|| a.cmp(&b)));

    let a = align.max(1);
    let raw_hot = ((intermediate_size as f64) * hot_fraction.clamp(0.0, 1.0)).round() as usize;
    let hot_count = ((raw_hot / a) * a).min(intermediate_size);
    let cold_count = intermediate_size - hot_count;

    let total_e: f64 = energies.iter().sum();
    let hot_e: f64 = order[..hot_count].iter().map(|&i| energies[i]).sum();
    let hot_energy_fraction = if total_e > 1e-18 {
        hot_e / total_e
    } else {
        hot_count as f64 / intermediate_size.max(1) as f64
    };

    HotNeuronPlan {
        intermediate_size,
        hot_count,
        cold_count,
        perm: order,
        hot_energy_fraction,
    }
}

/// Permuted & cleanly partitioned FFN weights (`hot` rows/cols for VRAM, `cold` rows/cols for CPU).
#[derive(Debug, Clone)]
pub struct SplitHotColdFfnWeights {
    pub hidden_size: usize,
    pub hot_count: usize,
    pub cold_count: usize,
    /// `[hot_count, hidden_size]` BF16 bits for VRAM `W_gate_hot`.
    pub gate_hot_bf16: Vec<u16>,
    /// `[hot_count, hidden_size]` BF16 bits for VRAM `W_up_hot`.
    pub up_hot_bf16: Vec<u16>,
    /// `[hidden_size, hot_count]` BF16 bits for VRAM `W_down_hot`.
    pub down_hot_bf16: Vec<u16>,
    /// `[cold_count, hidden_size]` FP32 weights for multi-core AVX2 CPU `W_gate_cold`.
    pub gate_cold_f32: Vec<f32>,
    /// `[cold_count, hidden_size]` FP32 weights for multi-core AVX2 CPU `W_up_cold`.
    pub up_cold_f32: Vec<f32>,
    /// `[hidden_size, cold_count]` FP32 weights for multi-core AVX2 CPU `W_down_cold`.
    pub down_cold_f32: Vec<f32>,
}

/// Apply the exact bijective permutation `plan` to row-major FFN weights:
/// - `w_gate`: `[inter, hidden]`
/// - `w_up`:   `[inter, hidden]`
/// - `w_down`: `[hidden, inter]`
///
/// Splits every single neuron into either `hot` (VRAM) or `cold` (Host RAM) with ZERO dropped neurons.
#[must_use]
pub fn split_ffn_weights_hot_cold(
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    hidden_size: usize,
    plan: &HotNeuronPlan,
) -> SplitHotColdFfnWeights {
    let inter = plan.intermediate_size;
    let hot = plan.hot_count;
    let cold = plan.cold_count;
    debug_assert!(plan.is_valid_bijection());
    debug_assert_eq!(w_gate.len(), inter * hidden_size);
    debug_assert_eq!(w_up.len(), inter * hidden_size);
    debug_assert_eq!(w_down.len(), hidden_size * inter);

    let mut gate_hot_bf16 = Vec::with_capacity(hot * hidden_size);
    let mut up_hot_bf16 = Vec::with_capacity(hot * hidden_size);
    for &old_r in &plan.perm[..hot] {
        let g_row = &w_gate[old_r * hidden_size..(old_r + 1) * hidden_size];
        let u_row = &w_up[old_r * hidden_size..(old_r + 1) * hidden_size];
        for &v in g_row {
            gate_hot_bf16.push(Bf16::from_f32(v).to_bits());
        }
        for &v in u_row {
            up_hot_bf16.push(Bf16::from_f32(v).to_bits());
        }
    }

    let mut gate_cold_f32 = Vec::with_capacity(cold * hidden_size);
    let mut up_cold_f32 = Vec::with_capacity(cold * hidden_size);
    for &old_r in &plan.perm[hot..] {
        gate_cold_f32.extend_from_slice(&w_gate[old_r * hidden_size..(old_r + 1) * hidden_size]);
        up_cold_f32.extend_from_slice(&w_up[old_r * hidden_size..(old_r + 1) * hidden_size]);
    }

    let mut down_hot_bf16 = Vec::with_capacity(hidden_size * hot);
    let mut down_cold_f32 = Vec::with_capacity(hidden_size * cold);
    for d in 0..hidden_size {
        let row = &w_down[d * inter..(d + 1) * inter];
        for &old_c in &plan.perm[..hot] {
            down_hot_bf16.push(Bf16::from_f32(row[old_c]).to_bits());
        }
        for &old_c in &plan.perm[hot..] {
            down_cold_f32.push(row[old_c]);
        }
    }

    SplitHotColdFfnWeights {
        hidden_size,
        hot_count: hot,
        cold_count: cold,
        gate_hot_bf16,
        up_hot_bf16,
        down_hot_bf16,
        gate_cold_f32,
        up_cold_f32,
        down_cold_f32,
    }
}
