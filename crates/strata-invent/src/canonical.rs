//! Algebraic canonicalizer, 128-bit structural hasher, and static stability verifier.
//!
//! Guarantees that `strata invent`:
//! 1. Deduplicates algebraically equivalent mutations (`a + b == b + a`, `x * 1 == x`,
//!    `x + 0 == x`, `neg(neg(x)) == x`, `x - x == 0`, dead nodes) before spending GPU cycles.
//! 2. Rejects statically unstable equations (unbounded `exp(+x)`, unguarded division,
//!    recurrent spectral radius > 1.0, non-finite constants, or excessive register depth).

use std::collections::HashMap;
use std::fmt;

use crate::ast::{BinaryMathOp, InventGraph, MathExpr, NodeId, StateMathOp, UnaryMathOp};

/// 128-bit canonical structural hash uniquely identifying an algebraically simplified equation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CanonicalHash(pub u128);

impl fmt::Display for CanonicalHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

/// Violation reported by [`verify_stability_contract`] before any GPU compilation runs.
#[derive(Debug, Clone, PartialEq)]
pub enum StabilityError {
    EmptyGraph,
    InvalidNodeRef {
        node: NodeId,
        ref_id: NodeId,
    },
    InvalidInputRef {
        node: NodeId,
        input_idx: u32,
    },
    InvalidParamRef {
        node: NodeId,
        param_idx: u32,
    },
    NonFiniteConstant {
        node: NodeId,
        value: f32,
    },
    UnboundedExponential {
        node: NodeId,
    },
    UnguardedDivision {
        node: NodeId,
    },
    ExplodingSpectralRadius {
        radius: f32,
        max_allowed: f32,
    },
    ExcessiveDepth {
        depth: usize,
        max_depth: usize,
    },
    ExcessiveOpCount {
        ops: usize,
        max_ops: usize,
    },
    ParamOutOfSafeDomain {
        name: String,
        value: f32,
        lo: f32,
        hi: f32,
    },
}

impl fmt::Display for StabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => f.write_str("empty InventGraph"),
            Self::InvalidNodeRef { node, ref_id } => {
                write!(
                    f,
                    "node {} references invalid/future node {}",
                    node.0, ref_id.0
                )
            }
            Self::InvalidInputRef { node, input_idx } => {
                write!(
                    f,
                    "node {} references out-of-range input {}",
                    node.0, input_idx
                )
            }
            Self::InvalidParamRef { node, param_idx } => {
                write!(
                    f,
                    "node {} references out-of-range param {}",
                    node.0, param_idx
                )
            }
            Self::NonFiniteConstant { node, value } => {
                write!(f, "node {} carries non-finite constant {value}", node.0)
            }
            Self::UnboundedExponential { node } => {
                write!(
                    f,
                    "node {} uses unbounded `unsafe_exp(+x)`; use `exp_neg` or `sigmoid`",
                    node.0
                )
            }
            Self::UnguardedDivision { node } => {
                write!(
                    f,
                    "node {} uses unguarded division; use `safe_div` (+ 1e-4 epsilon)",
                    node.0
                )
            }
            Self::ExplodingSpectralRadius {
                radius,
                max_allowed,
            } => write!(
                f,
                "recurrent spectral radius {radius:.4} exceeds safe ceiling {max_allowed:.4}"
            ),
            Self::ExcessiveDepth { depth, max_depth } => {
                write!(
                    f,
                    "AST depth {depth} exceeds register-safe limit {max_depth}"
                )
            }
            Self::ExcessiveOpCount { ops, max_ops } => {
                write!(f, "AST op count {ops} exceeds kernel limit {max_ops}")
            }
            Self::ParamOutOfSafeDomain {
                name,
                value,
                lo,
                hi,
            } => write!(
                f,
                "parameter `{name}` init {value} outside safe domain [{lo}, {hi}]"
            ),
        }
    }
}

impl std::error::Error for StabilityError {}

/// Static safety bounds enforced before JIT compilation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StabilityLimits {
    pub max_depth: usize,
    pub max_ops: usize,
    pub max_spectral_radius: f32,
}

impl Default for StabilityLimits {
    fn default() -> Self {
        Self {
            max_depth: 12,
            max_ops: 64,
            max_spectral_radius: 1.0,
        }
    }
}

/// Quantize a finite float to `1e-4` precision for canonical deduplication & hashing.
#[inline]
fn quantize_const(v: f32) -> f32 {
    if !v.is_finite() {
        return v;
    }
    let q = (v * 10_000.0).round() / 10_000.0;
    if q == 0.0 { 0.0 } else { q }
}

/// Hash-key representation of a canonicalized node for e-graph-style CSE deduplication.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum NodeKey {
    Input(u32),
    Const(u32),
    Param(u32),
    Unary(UnaryMathOp, NodeId),
    Binary(BinaryMathOp, NodeId, NodeId),
    State(StateMathOp, NodeId, NodeId, NodeId),
}

/// Result of canonicalizing an [`InventGraph`].
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalGraph {
    pub graph: InventGraph,
    pub hash: CanonicalHash,
    pub rewrites_applied: usize,
    pub dead_nodes_pruned: usize,
}

/// Algebraically canonicalize `graph`, prune dead sub-expressions, and compute a 128-bit hash.
#[must_use]
pub fn canonicalize(graph: &InventGraph) -> CanonicalGraph {
    let mut new_nodes: Vec<MathExpr> = Vec::with_capacity(graph.nodes.len());
    let mut intern: HashMap<NodeKey, NodeId> = HashMap::with_capacity(graph.nodes.len());
    let mut remap: Vec<NodeId> = vec![NodeId(0); graph.nodes.len()];
    let mut rewrites = 0usize;

    let intern_node =
        |expr: MathExpr, nodes: &mut Vec<MathExpr>, map: &mut HashMap<NodeKey, NodeId>| -> NodeId {
            let key = match &expr {
                MathExpr::Input(i) => NodeKey::Input(*i),
                MathExpr::Const(v) => NodeKey::Const(quantize_const(*v).to_bits()),
                MathExpr::Param(p) => NodeKey::Param(p.0),
                MathExpr::Unary { op, arg } => NodeKey::Unary(*op, *arg),
                MathExpr::Binary { op, lhs, rhs } => NodeKey::Binary(*op, *lhs, *rhs),
                MathExpr::State { op, a, b, c } => NodeKey::State(*op, *a, *b, *c),
            };
            if let Some(&existing) = map.get(&key) {
                existing
            } else {
                let id = NodeId(nodes.len() as u32);
                let stored = match expr {
                    MathExpr::Const(v) => MathExpr::Const(quantize_const(v)),
                    other => other,
                };
                nodes.push(stored);
                map.insert(key, id);
                id
            }
        };

    for (idx, expr) in graph.nodes.iter().enumerate() {
        let mapped = match expr {
            MathExpr::Input(i) => intern_node(MathExpr::Input(*i), &mut new_nodes, &mut intern),
            MathExpr::Const(v) => intern_node(MathExpr::Const(*v), &mut new_nodes, &mut intern),
            MathExpr::Param(p) => intern_node(MathExpr::Param(*p), &mut new_nodes, &mut intern),
            MathExpr::Unary { op, arg } => {
                let a = remap.get(arg.index()).copied().unwrap_or(*arg);
                // Algebraic rewrites: neg(neg(x)) == x, idempotent norms/clamp, const folding.
                let simplified = match (*op, new_nodes.get(a.index()).cloned()) {
                    (
                        UnaryMathOp::Neg,
                        Some(MathExpr::Unary {
                            op: UnaryMathOp::Neg,
                            arg: inner,
                        }),
                    ) => {
                        rewrites += 1;
                        Some(inner)
                    }
                    (
                        UnaryMathOp::RmsNorm,
                        Some(MathExpr::Unary {
                            op: UnaryMathOp::RmsNorm,
                            ..
                        }),
                    )
                    | (
                        UnaryMathOp::L2Norm,
                        Some(MathExpr::Unary {
                            op: UnaryMathOp::L2Norm,
                            ..
                        }),
                    )
                    | (
                        UnaryMathOp::ClampSafe,
                        Some(MathExpr::Unary {
                            op: UnaryMathOp::ClampSafe,
                            ..
                        }),
                    )
                    | (
                        UnaryMathOp::Abs,
                        Some(MathExpr::Unary {
                            op: UnaryMathOp::Abs,
                            ..
                        }),
                    ) => {
                        rewrites += 1;
                        Some(a)
                    }
                    // FWHT is an involution: FWHT(FWHT(x)) == x!
                    (
                        UnaryMathOp::FwhtRotate,
                        Some(MathExpr::Unary {
                            op: UnaryMathOp::FwhtRotate,
                            arg: inner,
                        }),
                    ) => {
                        rewrites += 1;
                        Some(inner)
                    }
                    (UnaryMathOp::Neg, Some(MathExpr::Const(c))) => {
                        rewrites += 1;
                        Some(intern_node(
                            MathExpr::Const(-c),
                            &mut new_nodes,
                            &mut intern,
                        ))
                    }
                    (UnaryMathOp::Abs, Some(MathExpr::Const(c))) => {
                        rewrites += 1;
                        Some(intern_node(
                            MathExpr::Const(c.abs()),
                            &mut new_nodes,
                            &mut intern,
                        ))
                    }
                    _ => None,
                };
                if let Some(id) = simplified {
                    id
                } else {
                    intern_node(
                        MathExpr::Unary { op: *op, arg: a },
                        &mut new_nodes,
                        &mut intern,
                    )
                }
            }
            MathExpr::Binary { op, lhs, rhs } => {
                let mut l = remap.get(lhs.index()).copied().unwrap_or(*lhs);
                let mut r = remap.get(rhs.index()).copied().unwrap_or(*rhs);
                if op.is_commutative() && l > r {
                    std::mem::swap(&mut l, &mut r);
                    rewrites += 1;
                }
                let lv = new_nodes.get(l.index()).cloned();
                let rv = new_nodes.get(r.index()).cloned();
                let simplified = match (*op, lv, rv) {
                    // Constant folding for Add/Sub/Mul
                    (BinaryMathOp::Add, Some(MathExpr::Const(a)), Some(MathExpr::Const(b))) => {
                        rewrites += 1;
                        Some(intern_node(
                            MathExpr::Const(a + b),
                            &mut new_nodes,
                            &mut intern,
                        ))
                    }
                    (BinaryMathOp::Sub, Some(MathExpr::Const(a)), Some(MathExpr::Const(b))) => {
                        rewrites += 1;
                        Some(intern_node(
                            MathExpr::Const(a - b),
                            &mut new_nodes,
                            &mut intern,
                        ))
                    }
                    (BinaryMathOp::Mul, Some(MathExpr::Const(a)), Some(MathExpr::Const(b))) => {
                        rewrites += 1;
                        Some(intern_node(
                            MathExpr::Const(a * b),
                            &mut new_nodes,
                            &mut intern,
                        ))
                    }
                    // Additive identity: x + 0 == x, 0 + x == x, x - 0 == x, x - x == 0
                    (BinaryMathOp::Add, Some(MathExpr::Const(0.0)), _) => {
                        rewrites += 1;
                        Some(r)
                    }
                    (BinaryMathOp::Add, _, Some(MathExpr::Const(0.0))) => {
                        rewrites += 1;
                        Some(l)
                    }
                    (BinaryMathOp::Sub, _, Some(MathExpr::Const(0.0))) => {
                        rewrites += 1;
                        Some(l)
                    }
                    (BinaryMathOp::Sub, _, _) if l == r => {
                        rewrites += 1;
                        Some(intern_node(
                            MathExpr::Const(0.0),
                            &mut new_nodes,
                            &mut intern,
                        ))
                    }
                    // Multiplicative identity & zero annihilation: x * 1 == x, x * 0 == 0
                    (BinaryMathOp::Mul, Some(MathExpr::Const(1.0)), _) => {
                        rewrites += 1;
                        Some(r)
                    }
                    (BinaryMathOp::Mul, _, Some(MathExpr::Const(1.0))) => {
                        rewrites += 1;
                        Some(l)
                    }
                    (BinaryMathOp::Mul, Some(MathExpr::Const(0.0)), _) => {
                        rewrites += 1;
                        Some(intern_node(
                            MathExpr::Const(0.0),
                            &mut new_nodes,
                            &mut intern,
                        ))
                    }
                    (BinaryMathOp::Mul, _, Some(MathExpr::Const(0.0))) => {
                        rewrites += 1;
                        Some(intern_node(
                            MathExpr::Const(0.0),
                            &mut new_nodes,
                            &mut intern,
                        ))
                    }
                    _ => None,
                };
                if let Some(id) = simplified {
                    id
                } else {
                    intern_node(
                        MathExpr::Binary {
                            op: *op,
                            lhs: l,
                            rhs: r,
                        },
                        &mut new_nodes,
                        &mut intern,
                    )
                }
            }
            MathExpr::State { op, a, b, c } => {
                let mut ma = remap.get(a.index()).copied().unwrap_or(*a);
                let mut mb = remap.get(b.index()).copied().unwrap_or(*b);
                let mc = remap.get(c.index()).copied().unwrap_or(*c);
                if matches!(op, StateMathOp::Fma) && ma > mb {
                    std::mem::swap(&mut ma, &mut mb);
                    rewrites += 1;
                }
                let simplified = match (
                    *op,
                    new_nodes.get(ma.index()),
                    new_nodes.get(mb.index()),
                    new_nodes.get(mc.index()),
                ) {
                    (StateMathOp::Fma, Some(MathExpr::Const(z)), _, _) if *z == 0.0 => {
                        rewrites += 1;
                        Some(mc)
                    }
                    (StateMathOp::Fma, _, Some(MathExpr::Const(z)), _) if *z == 0.0 => {
                        rewrites += 1;
                        Some(mc)
                    }
                    (StateMathOp::Lerp, _, _, Some(MathExpr::Const(t))) if *t == 0.0 => {
                        rewrites += 1;
                        Some(ma)
                    }
                    (StateMathOp::Lerp, _, _, Some(MathExpr::Const(t))) if *t == 1.0 => {
                        rewrites += 1;
                        Some(mb)
                    }
                    (StateMathOp::Lerp, _, _, _) if ma == mb => {
                        rewrites += 1;
                        Some(ma)
                    }
                    _ => None,
                };
                if let Some(id) = simplified {
                    id
                } else {
                    intern_node(
                        MathExpr::State {
                            op: *op,
                            a: ma,
                            b: mb,
                            c: mc,
                        },
                        &mut new_nodes,
                        &mut intern,
                    )
                }
            }
        };
        remap[idx] = mapped;
    }

    let root = remap
        .get(graph.output.index())
        .copied()
        .unwrap_or(NodeId(0));

    // Dead-node compaction: walk reachable nodes from `root` in deterministic topological order.
    let mut live_nodes: Vec<MathExpr> = Vec::new();
    let mut compact_map: HashMap<NodeId, NodeId> = HashMap::new();
    let live_root = compact_walk(root, &new_nodes, &mut live_nodes, &mut compact_map);
    let dead_nodes_pruned = graph.nodes.len().saturating_sub(live_nodes.len());

    let compact_graph = InventGraph {
        name: graph.name.clone(),
        domain: graph.domain,
        inputs: graph.inputs.clone(),
        params: graph.params.clone(),
        nodes: live_nodes,
        output: live_root,
        declared_spectral_radius: graph.declared_spectral_radius,
    };

    let hash = structural_hash_128(&compact_graph);
    CanonicalGraph {
        graph: compact_graph,
        hash,
        rewrites_applied: rewrites,
        dead_nodes_pruned,
    }
}

fn compact_walk(
    id: NodeId,
    src: &[MathExpr],
    dst: &mut Vec<MathExpr>,
    map: &mut HashMap<NodeId, NodeId>,
) -> NodeId {
    if let Some(&mapped) = map.get(&id) {
        return mapped;
    }
    let Some(expr) = src.get(id.index()) else {
        return NodeId(0);
    };
    let rewritten = match expr {
        MathExpr::Input(i) => MathExpr::Input(*i),
        MathExpr::Const(v) => MathExpr::Const(*v),
        MathExpr::Param(p) => MathExpr::Param(*p),
        MathExpr::Unary { op, arg } => MathExpr::Unary {
            op: *op,
            arg: compact_walk(*arg, src, dst, map),
        },
        MathExpr::Binary { op, lhs, rhs } => MathExpr::Binary {
            op: *op,
            lhs: compact_walk(*lhs, src, dst, map),
            rhs: compact_walk(*rhs, src, dst, map),
        },
        MathExpr::State { op, a, b, c } => MathExpr::State {
            op: *op,
            a: compact_walk(*a, src, dst, map),
            b: compact_walk(*b, src, dst, map),
            c: compact_walk(*c, src, dst, map),
        },
    };
    let new_id = NodeId(dst.len() as u32);
    dst.push(rewritten);
    map.insert(id, new_id);
    new_id
}

/// Verify static numerical & structural stability before spending any GPU compile or eval cycles.
pub fn verify_stability_contract(
    graph: &InventGraph,
    limits: StabilityLimits,
) -> Result<(), StabilityError> {
    if graph.nodes.is_empty() || graph.output.index() >= graph.nodes.len() {
        return Err(StabilityError::EmptyGraph);
    }
    if !graph.declared_spectral_radius.is_finite()
        || graph.declared_spectral_radius > limits.max_spectral_radius
        || graph.declared_spectral_radius < 0.0
    {
        return Err(StabilityError::ExplodingSpectralRadius {
            radius: graph.declared_spectral_radius,
            max_allowed: limits.max_spectral_radius,
        });
    }
    for p in &graph.params {
        let (lo, hi) = p.domain.clamp_range();
        if !p.init_value.is_finite() || p.init_value < lo || p.init_value > hi {
            return Err(StabilityError::ParamOutOfSafeDomain {
                name: p.name.clone(),
                value: p.init_value,
                lo,
                hi,
            });
        }
    }
    if graph.nodes.len() > limits.max_ops {
        return Err(StabilityError::ExcessiveOpCount {
            ops: graph.nodes.len(),
            max_ops: limits.max_ops,
        });
    }
    let depth = graph.depth_of(graph.output);
    if depth > limits.max_depth {
        return Err(StabilityError::ExcessiveDepth {
            depth,
            max_depth: limits.max_depth,
        });
    }

    for (idx, expr) in graph.nodes.iter().enumerate() {
        let nid = NodeId(idx as u32);
        match expr {
            MathExpr::Input(i) => {
                if (*i as usize) >= graph.inputs.len() {
                    return Err(StabilityError::InvalidInputRef {
                        node: nid,
                        input_idx: *i,
                    });
                }
            }
            MathExpr::Const(v) => {
                if !v.is_finite() {
                    return Err(StabilityError::NonFiniteConstant {
                        node: nid,
                        value: *v,
                    });
                }
            }
            MathExpr::Param(pid) => {
                if (pid.0 as usize) >= graph.params.len() {
                    return Err(StabilityError::InvalidParamRef {
                        node: nid,
                        param_idx: pid.0,
                    });
                }
            }
            MathExpr::Unary { op, arg } => {
                if arg.index() >= idx {
                    return Err(StabilityError::InvalidNodeRef {
                        node: nid,
                        ref_id: *arg,
                    });
                }
                if matches!(op, UnaryMathOp::UnsafeExp) {
                    return Err(StabilityError::UnboundedExponential { node: nid });
                }
            }
            MathExpr::Binary { op, lhs, rhs } => {
                if lhs.index() >= idx {
                    return Err(StabilityError::InvalidNodeRef {
                        node: nid,
                        ref_id: *lhs,
                    });
                }
                if rhs.index() >= idx {
                    return Err(StabilityError::InvalidNodeRef {
                        node: nid,
                        ref_id: *rhs,
                    });
                }
                if matches!(op, BinaryMathOp::UnsafeDiv) {
                    return Err(StabilityError::UnguardedDivision { node: nid });
                }
            }
            MathExpr::State { op: _, a, b, c } => {
                for &child in &[a, b, c] {
                    if child.index() >= idx {
                        return Err(StabilityError::InvalidNodeRef {
                            node: nid,
                            ref_id: *child,
                        });
                    }
                }
            }
        }
    }

    Ok(())
}

/// Deterministic 128-bit FNV-1a structural hash of a canonicalized graph.
#[must_use]
pub fn structural_hash_128(graph: &InventGraph) -> CanonicalHash {
    const OFFSET_BASIS: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
    let mut h = OFFSET_BASIS;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u128::from(b);
            h = h.wrapping_mul(PRIME);
        }
    };

    mix(graph.domain.label().as_bytes());
    mix(&(graph.nodes.len() as u32).to_le_bytes());
    mix(&graph.output.0.to_le_bytes());
    for expr in &graph.nodes {
        match expr {
            MathExpr::Input(i) => {
                mix(&[1]);
                mix(&i.to_le_bytes());
            }
            MathExpr::Const(v) => {
                mix(&[2]);
                mix(&quantize_const(*v).to_bits().to_le_bytes());
            }
            MathExpr::Param(pid) => {
                mix(&[3]);
                mix(&pid.0.to_le_bytes());
                if let Some(p) = graph.params.get(pid.0 as usize) {
                    mix(p.domain.label().as_bytes());
                    mix(&quantize_const(p.init_value).to_bits().to_le_bytes());
                }
            }
            MathExpr::Unary { op, arg } => {
                mix(&[4]);
                mix(op.mnemonic().as_bytes());
                mix(&arg.0.to_le_bytes());
            }
            MathExpr::Binary { op, lhs, rhs } => {
                mix(&[5]);
                mix(op.mnemonic().as_bytes());
                mix(&lhs.0.to_le_bytes());
                mix(&rhs.0.to_le_bytes());
            }
            MathExpr::State { op, a, b, c } => {
                mix(&[6]);
                mix(op.mnemonic().as_bytes());
                mix(&a.0.to_le_bytes());
                mix(&b.0.to_le_bytes());
                mix(&c.0.to_le_bytes());
            }
        }
    }
    CanonicalHash(h)
}
