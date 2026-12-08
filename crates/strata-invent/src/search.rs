//! 2D MAP-Elites Quality-Diversity Archive + Thompson-Guided AST Evolution.
//!
//! Bins surviving candidates across `(compute_latency_us, memory_footprint_bytes)` so autonomous
//! mathematical discovery simultaneously maintains ultra-fast, ultra-compact, and highest-accuracy
//! elites while deduplicating every mutated AST via its 128-bit [`CanonicalHash`].

use std::collections::{BTreeMap, HashSet};

use crate::ast::{
    BinaryMathOp, ExprRank, InputSpec, InventDomain, InventGraph, MathExpr, NodeId, ParamDomain,
    StateMathOp, UnaryMathOp,
};
use crate::canonical::{CanonicalHash, StabilityLimits, canonicalize, verify_stability_contract};

/// Mutation operator arms tracked by Thompson Sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MutationKind {
    /// Replace a unary/binary op or subtree with a fresh primitive.
    SubtreeReplace,
    /// Algebraically wrap an existing node in `rms_norm`, `fwht_rotate`, `tanh`, `silu`, etc.
    AlgebraicWrap,
    /// Insert a gated dual-branch residual `a + gate * f(b)` or `ema_update`.
    DualBranchResidual,
    /// Splice a high-performing parent's subtree into another elite parent.
    Crossover,
    /// Perturb learnable parameter domains / initializations or scalar constants.
    ParamTune,
}

impl MutationKind {
    pub const ALL: [Self; 5] = [
        Self::SubtreeReplace,
        Self::AlgebraicWrap,
        Self::DualBranchResidual,
        Self::Crossover,
        Self::ParamTune,
    ];

    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::SubtreeReplace => 0,
            Self::AlgebraicWrap => 1,
            Self::DualBranchResidual => 2,
            Self::Crossover => 3,
            Self::ParamTune => 4,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SubtreeReplace => "subtree_replace",
            Self::AlgebraicWrap => "algebraic_wrap",
            Self::DualBranchResidual => "dual_branch_residual",
            Self::Crossover => "crossover",
            Self::ParamTune => "param_tune",
        }
    }
}

/// Evaluation metrics returned by the live GPU JIT evaluator for a single candidate.
#[derive(Debug, Clone)]
pub struct CandidateEval {
    pub hash: CanonicalHash,
    pub graph: InventGraph,
    pub mutation: MutationKind,
    pub baseline_val_loss: f64,
    pub val_loss: f64,
    pub wall_clock_secs: f64,
    pub step_us: f64,
    pub memory_bytes: u64,
    pub max_regs: u32,
    pub spills_bytes: u32,
    pub intelligence_per_joule: f64,
    pub finite_grad_healthy: bool,
}

impl CandidateEval {
    /// Compute canonical score: `(baseline_val_loss - candidate_val_loss) / wall_clock_seconds`.
    #[must_use]
    pub fn compute_ipj(baseline_val_loss: f64, val_loss: f64, wall_clock_secs: f64) -> f64 {
        (baseline_val_loss - val_loss) / wall_clock_secs.max(1e-6)
    }
}

/// 2D behavioral niche coordinates in the MAP-Elites archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MapElitesBin {
    pub latency_bin: usize,
    pub memory_bin: usize,
}

/// Configuration for the 2D MAP-Elites grid boundaries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapElitesConfig {
    pub latency_edges_us: [f64; 4],
    pub memory_edges_bytes: [u64; 4],
}

impl Default for MapElitesConfig {
    fn default() -> Self {
        Self {
            latency_edges_us: [120.0, 250.0, 500.0, 1200.0],
            memory_edges_bytes: [24_576, 49_152, 98_304, 196_608],
        }
    }
}

impl MapElitesConfig {
    #[must_use]
    pub fn bin_for(&self, step_us: f64, memory_bytes: u64) -> MapElitesBin {
        let l_bin = self
            .latency_edges_us
            .iter()
            .position(|&edge| step_us < edge)
            .unwrap_or(self.latency_edges_us.len());
        let m_bin = self
            .memory_edges_bytes
            .iter()
            .position(|&edge| memory_bytes < edge)
            .unwrap_or(self.memory_edges_bytes.len());
        MapElitesBin {
            latency_bin: l_bin,
            memory_bin: m_bin,
        }
    }
}

/// Deterministic XorShift64* PRNG for reproducible scientific AST evolution.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard normal sample via Box-Muller for Thompson Beta/Gaussian posterior sampling.
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// 2D MAP-Elites archive + Thompson-Sampling AST discovery controller.
#[derive(Debug, Clone)]
pub struct MapElitesSearch {
    pub domain: InventDomain,
    pub config: MapElitesConfig,
    pub limits: StabilityLimits,
    rng: DeterministicRng,
    seen_hashes: HashSet<CanonicalHash>,
    archive: BTreeMap<MapElitesBin, CandidateEval>,
    arm_alpha: [f64; 5],
    arm_beta: [f64; 5],
    pub duplicates_skipped: usize,
    pub stability_rejected: usize,
    pub total_observed: usize,
    counter: usize,
}

impl MapElitesSearch {
    #[must_use]
    pub fn new(domain: InventDomain, seed: u64) -> Self {
        Self {
            domain,
            config: MapElitesConfig::default(),
            limits: StabilityLimits::default(),
            rng: DeterministicRng::new(seed),
            seen_hashes: HashSet::new(),
            archive: BTreeMap::new(),
            arm_alpha: [1.5; 5],
            arm_beta: [1.5; 5],
            duplicates_skipped: 0,
            stability_rejected: 0,
            total_observed: 0,
            counter: 0,
        }
    }

    /// Build a diverse set of mathematically valid seed graphs spanning standard & novel families.
    #[must_use]
    pub fn seed_population(&self) -> Vec<InventGraph> {
        let inputs = vec![
            InputSpec {
                name: "u_proj".to_owned(),
                rank: ExprRank::Matrix,
            },
            InputSpec {
                name: "m_proj".to_owned(),
                rank: ExprRank::Matrix,
            },
            InputSpec {
                name: "x".to_owned(),
                rank: ExprRank::Matrix,
            },
        ];

        let mut seeds = Vec::with_capacity(6);

        // Seed 0: Gated SwiGLU baseline (`silu(u_proj) * m_proj`)
        {
            let mut g = InventGraph::new("seed_swiglu", self.domain, inputs.clone());
            let u = g.push_node(MathExpr::Input(0));
            let m = g.push_node(MathExpr::Input(1));
            let su = g.push_node(MathExpr::Unary {
                op: UnaryMathOp::Silu,
                arg: u,
            });
            let out = g.push_node(MathExpr::Binary {
                op: BinaryMathOp::Mul,
                lhs: su,
                rhs: m,
            });
            g.output = out;
            seeds.push(g);
        }

        // Seed 1: Delta-rule error-correcting gated state update (`ema(m_proj, tanh(u_proj - m_proj), p0)`)
        {
            let mut g = InventGraph::new("seed_delta_ema", self.domain, inputs.clone());
            let p0 = g.push_param("decay", ParamDomain::DecayLogit, 1.0);
            let u = g.push_node(MathExpr::Input(0));
            let m = g.push_node(MathExpr::Input(1));
            let pn = g.push_node(MathExpr::Param(p0));
            let err = g.push_node(MathExpr::Binary {
                op: BinaryMathOp::DeltaError,
                lhs: u,
                rhs: m,
            });
            let te = g.push_node(MathExpr::Unary {
                op: UnaryMathOp::Tanh,
                arg: err,
            });
            let out = g.push_node(MathExpr::State {
                op: StateMathOp::EmaUpdate,
                a: m,
                b: te,
                c: pn,
            });
            g.output = out;
            seeds.push(g);
        }

        // Seed 2: FWHT-rotated RMSNorm gated mixer
        {
            let mut g = InventGraph::new("seed_fwht_rms", self.domain, inputs.clone());
            let u = g.push_node(MathExpr::Input(0));
            let m = g.push_node(MathExpr::Input(1));
            let fu = g.push_node(MathExpr::Unary {
                op: UnaryMathOp::FwhtRotate,
                arg: u,
            });
            let nu = g.push_node(MathExpr::Unary {
                op: UnaryMathOp::RmsNorm,
                arg: fu,
            });
            let gm = g.push_node(MathExpr::Unary {
                op: UnaryMathOp::Gelu,
                arg: m,
            });
            let out = g.push_node(MathExpr::Binary {
                op: BinaryMathOp::Add,
                lhs: nu,
                rhs: gm,
            });
            g.output = out;
            seeds.push(g);
        }

        // Seed 3: Cosine-gated residual coupling
        {
            let mut g = InventGraph::new("seed_cosine_gate", self.domain, inputs.clone());
            let u = g.push_node(MathExpr::Input(0));
            let m = g.push_node(MathExpr::Input(1));
            let cg = g.push_node(MathExpr::Binary {
                op: BinaryMathOp::CosineGate,
                lhs: u,
                rhs: m,
            });
            let out = g.push_node(MathExpr::Unary {
                op: UnaryMathOp::Silu,
                arg: cg,
            });
            g.output = out;
            seeds.push(g);
        }

        // Seed 4: Orthogonalized Newton-Schulz mixing step
        {
            let mut g = InventGraph::new("seed_ns_mixer", self.domain, inputs.clone());
            let u = g.push_node(MathExpr::Input(0));
            let m = g.push_node(MathExpr::Input(1));
            let ns = g.push_node(MathExpr::State {
                op: StateMathOp::NewtonSchulzStep,
                a: u,
                b: m,
                c: u,
            });
            let out = g.push_node(MathExpr::Binary {
                op: BinaryMathOp::Add,
                lhs: ns,
                rhs: m,
            });
            g.output = out;
            seeds.push(g);
        }

        // Seed 5: Prefix-decay scan with learnable gate
        {
            let mut g = InventGraph::new("seed_prefix_scan", self.domain, inputs);
            let p0 = g.push_param("gate", ParamDomain::GateInit, 0.25);
            let u = g.push_node(MathExpr::Input(0));
            let m = g.push_node(MathExpr::Input(1));
            let pn = g.push_node(MathExpr::Param(p0));
            let out = g.push_node(MathExpr::State {
                op: StateMathOp::PrefixDecayScan,
                a: m,
                b: u,
                c: pn,
            });
            g.output = out;
            seeds.push(g);
        }

        seeds
    }

    /// Select next mutation arm via Thompson Sampling over Beta posteriors.
    pub fn sample_mutation_arm(&mut self) -> MutationKind {
        let mut best_arm = MutationKind::SubtreeReplace;
        let mut best_sample = f64::NEG_INFINITY;
        for arm in MutationKind::ALL {
            let idx = arm.index();
            let a = self.arm_alpha[idx];
            let b = self.arm_beta[idx];
            // Gaussian approximation to Beta(a, b) mean/variance for fast zero-dep Thompson sampling.
            let mean = a / (a + b);
            let var = (a * b) / ((a + b) * (a + b) * (a + b + 1.0));
            let sample = mean + var.sqrt() * self.rng.next_normal();
            if sample > best_sample {
                best_sample = sample;
                best_arm = arm;
            }
        }
        best_arm
    }

    /// Propose the next **unique, canonicalized, stability-verified** mutated AST.
    ///
    /// Automatically skips algebraically duplicate hashes and statically unstable graphs.
    pub fn propose_next(
        &mut self,
        seeds: &[InventGraph],
    ) -> Option<(InventGraph, CanonicalHash, MutationKind)> {
        // First yield unseen seed graphs directly.
        for s in seeds {
            let canon = canonicalize(s);
            if !self.seen_hashes.contains(&canon.hash)
                && verify_stability_contract(&canon.graph, self.limits).is_ok()
            {
                self.seen_hashes.insert(canon.hash);
                return Some((canon.graph, canon.hash, MutationKind::SubtreeReplace));
            }
        }

        let elites: Vec<InventGraph> = if self.archive.is_empty() {
            seeds.to_vec()
        } else {
            self.archive.values().map(|e| e.graph.clone()).collect()
        };
        if elites.is_empty() {
            return None;
        }

        for _attempt in 0..96 {
            let arm = self.sample_mutation_arm();
            let p1 = &elites[self.rng.next_usize(elites.len())];
            let p2 = &elites[self.rng.next_usize(elites.len())];
            self.counter += 1;
            let mut mutated = self.apply_mutation(p1, p2, arm, self.counter);
            mutated.name = format!("invent_{}_{}", self.domain.label(), self.counter);
            let canon = canonicalize(&mutated);
            if self.seen_hashes.contains(&canon.hash) {
                self.duplicates_skipped += 1;
                continue;
            }
            if verify_stability_contract(&canon.graph, self.limits).is_err() {
                self.stability_rejected += 1;
                continue;
            }
            self.seen_hashes.insert(canon.hash);
            return Some((canon.graph, canon.hash, arm));
        }
        None
    }

    fn apply_mutation(
        &mut self,
        parent: &InventGraph,
        mate: &InventGraph,
        kind: MutationKind,
        id_tag: usize,
    ) -> InventGraph {
        let mut g = parent.clone();
        if g.nodes.is_empty() {
            return g;
        }
        match kind {
            MutationKind::SubtreeReplace => {
                let target = self.rng.next_usize(g.nodes.len());
                let cur = g.nodes[target].clone();
                match cur {
                    MathExpr::Unary { arg, .. } => {
                        let ops = UnaryMathOp::SAFE_MUTATION_OPS;
                        let new_op = ops[self.rng.next_usize(ops.len())];
                        g.nodes[target] = MathExpr::Unary { op: new_op, arg };
                    }
                    MathExpr::Binary { lhs, rhs, .. } => {
                        let ops = BinaryMathOp::SAFE_ELEMENTWISE_OPS;
                        let new_op = ops[self.rng.next_usize(ops.len())];
                        g.nodes[target] = MathExpr::Binary {
                            op: new_op,
                            lhs,
                            rhs,
                        };
                    }
                    MathExpr::State { a, b, c, .. } => {
                        let choices = [
                            StateMathOp::Fma,
                            StateMathOp::Lerp,
                            StateMathOp::EmaUpdate,
                            StateMathOp::PrefixDecayScan,
                            StateMathOp::NewtonSchulzStep,
                        ];
                        let new_op = choices[self.rng.next_usize(choices.len())];
                        g.nodes[target] = MathExpr::State {
                            op: new_op,
                            a,
                            b,
                            c,
                        };
                    }
                    MathExpr::Input(_) | MathExpr::Const(_) | MathExpr::Param(_) => {
                        let ops = UnaryMathOp::SAFE_MUTATION_OPS;
                        let op = ops[self.rng.next_usize(ops.len())];
                        let wrapped = g.push_node(MathExpr::Unary { op, arg: g.output });
                        g.output = wrapped;
                    }
                }
            }
            MutationKind::AlgebraicWrap => {
                let ops = UnaryMathOp::SAFE_MUTATION_OPS;
                let op = ops[self.rng.next_usize(ops.len())];
                let base_idx = self.rng.next_usize(g.nodes.len());
                let wrapped = g.push_node(MathExpr::Unary {
                    op,
                    arg: NodeId(base_idx as u32),
                });
                let combine_ops = [
                    BinaryMathOp::Add,
                    BinaryMathOp::Mul,
                    BinaryMathOp::CosineGate,
                ];
                let cop = combine_ops[self.rng.next_usize(combine_ops.len())];
                let out = g.push_node(MathExpr::Binary {
                    op: cop,
                    lhs: g.output,
                    rhs: wrapped,
                });
                g.output = out;
            }
            MutationKind::DualBranchResidual => {
                let a = g.output;
                let in_idx = self.rng.next_usize(g.inputs.len().max(1)) as u32;
                let b_in = g.push_node(MathExpr::Input(in_idx));
                let ops = UnaryMathOp::SAFE_MUTATION_OPS;
                let op = ops[self.rng.next_usize(ops.len())];
                let branch = g.push_node(MathExpr::Unary { op, arg: b_in });
                let p_id = if g.params.len() < 3 {
                    let dom = if id_tag.is_multiple_of(2) {
                        ParamDomain::GateInit
                    } else {
                        ParamDomain::DecayLogit
                    };
                    g.push_param(format!("g{id_tag}"), dom, 0.2)
                } else {
                    crate::ast::ParamId(self.rng.next_usize(g.params.len()) as u32)
                };
                let gate = g.push_node(MathExpr::Param(p_id));
                let state_op = match self.rng.next_usize(3) {
                    0 => StateMathOp::Lerp,
                    1 => StateMathOp::EmaUpdate,
                    _ => StateMathOp::PrefixDecayScan,
                };
                let out = g.push_node(MathExpr::State {
                    op: state_op,
                    a,
                    b: branch,
                    c: gate,
                });
                g.output = out;
            }
            MutationKind::Crossover => {
                // Graft a leaf/unary/binary slice from `mate` onto `g` with safe remapped inputs.
                let offset = g.nodes.len() as u32;
                let mate_take = mate.nodes.len().min(6);
                for expr in mate.nodes.iter().take(mate_take) {
                    let remapped = match expr {
                        MathExpr::Input(i) => {
                            MathExpr::Input((*i as usize % g.inputs.len().max(1)) as u32)
                        }
                        MathExpr::Const(v) => MathExpr::Const(*v),
                        MathExpr::Param(_) => {
                            let c = ((self.rng.next_usize(9) as f32) - 4.0) * 0.15;
                            MathExpr::Const(c)
                        }
                        MathExpr::Unary { op, arg } => {
                            let new_arg = if (arg.0 as usize) < mate_take {
                                NodeId(offset + arg.0)
                            } else {
                                g.output
                            };
                            MathExpr::Unary {
                                op: *op,
                                arg: new_arg,
                            }
                        }
                        MathExpr::Binary { op, lhs, rhs } => {
                            let nl = if (lhs.0 as usize) < mate_take {
                                NodeId(offset + lhs.0)
                            } else {
                                g.output
                            };
                            let nr = if (rhs.0 as usize) < mate_take {
                                NodeId(offset + rhs.0)
                            } else {
                                g.output
                            };
                            MathExpr::Binary {
                                op: *op,
                                lhs: nl,
                                rhs: nr,
                            }
                        }
                        MathExpr::State { op, a, b, c } => {
                            let na = if (a.0 as usize) < mate_take {
                                NodeId(offset + a.0)
                            } else {
                                g.output
                            };
                            let nb = if (b.0 as usize) < mate_take {
                                NodeId(offset + b.0)
                            } else {
                                g.output
                            };
                            let nc = if (c.0 as usize) < mate_take {
                                NodeId(offset + c.0)
                            } else {
                                g.output
                            };
                            MathExpr::State {
                                op: *op,
                                a: na,
                                b: nb,
                                c: nc,
                            }
                        }
                    };
                    g.push_node(remapped);
                }
                let mate_tip = NodeId((g.nodes.len().saturating_sub(1)) as u32);
                let out = g.push_node(MathExpr::Binary {
                    op: if id_tag.is_multiple_of(2) {
                        BinaryMathOp::Add
                    } else {
                        BinaryMathOp::DeltaError
                    },
                    lhs: g.output,
                    rhs: mate_tip,
                });
                g.output = out;
            }
            MutationKind::ParamTune => {
                if !g.params.is_empty() {
                    let pi = self.rng.next_usize(g.params.len());
                    let delta = (self.rng.next_f64() as f32 - 0.5) * 0.8;
                    let (lo, hi) = g.params[pi].domain.clamp_range();
                    g.params[pi].init_value = (g.params[pi].init_value + delta).clamp(lo, hi);
                } else {
                    let scale = 0.2 + (self.rng.next_f64() as f32) * 0.7;
                    let c = g.push_node(MathExpr::Const(scale));
                    let out = g.push_node(MathExpr::Binary {
                        op: BinaryMathOp::Mul,
                        lhs: g.output,
                        rhs: c,
                    });
                    g.output = out;
                }
            }
        }
        g
    }

    /// Record a live GPU evaluation, updating the 2D MAP-Elites grid and Thompson posteriors.
    /// Returns `true` if `eval` entered or improved its MAP-Elites niche.
    pub fn observe(&mut self, eval: CandidateEval) -> bool {
        self.total_observed += 1;
        let arm_idx = eval.mutation.index();
        if !eval.finite_grad_healthy || eval.spills_bytes > 0 || !eval.val_loss.is_finite() {
            self.arm_beta[arm_idx] += 1.0;
            return false;
        }
        let bin = self.config.bin_for(eval.step_us, eval.memory_bytes);
        let improved = match self.archive.get(&bin) {
            None => true,
            Some(existing) => eval.intelligence_per_joule > existing.intelligence_per_joule,
        };
        if improved {
            self.arm_alpha[arm_idx] += 1.0;
            self.archive.insert(bin, eval);
        } else {
            self.arm_beta[arm_idx] += 0.5;
        }
        improved
    }

    /// Number of occupied niches in the 2D MAP-Elites archive.
    #[must_use]
    pub fn occupied_bins(&self) -> usize {
        self.archive.len()
    }

    /// Number of unique canonical hashes seen so far.
    #[must_use]
    pub fn unique_hashes(&self) -> usize {
        self.seen_hashes.len()
    }

    /// Return all surviving elites sorted by descending `intelligence_per_joule`.
    #[must_use]
    pub fn top_elites(&self, k: usize) -> Vec<&CandidateEval> {
        let mut all: Vec<&CandidateEval> = self.archive.values().collect();
        all.sort_by(|a, b| {
            b.intelligence_per_joule
                .total_cmp(&a.intelligence_per_joule)
        });
        all.truncate(k);
        all
    }
}
