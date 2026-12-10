//! Typed mathematical AST (`MathExpr` / `InventGraph`) for autonomous equation discovery.
//!
//! Every expression node is strongly typed with a static [`ExprRank`] and indexed via the
//! newtype [`NodeId`] so malformed or dangling DAG references are unrepresentable.

use std::fmt;

/// Typed arena index into [`InventGraph::nodes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

impl NodeId {
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Typed index into [`InventGraph::params`] for learnable scalars/vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ParamId(pub u32);

/// Search domain guiding valid inputs, state updates, and `.str` lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InventDomain {
    /// General differentiable tensor / sequence-mixing micro-architecture.
    SequenceMixer,
    /// Elementwise / tensor-normalized optimizer parameter update rule.
    Optimizer,
    /// Living-Weight SRAM test-time plasticity update rule.
    TttPlasticity,
    /// Milestone 103: Joint Micro-Architecture + Training Loss Co-Discovery (`--mode joint-v2`).
    JointBlockLoss,
}

impl InventDomain {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SequenceMixer => "block",
            Self::Optimizer => "optimizer",
            Self::TttPlasticity => "ttt-plasticity",
            Self::JointBlockLoss => "joint-v2",
        }
    }
}

/// Static rank classification enforced during AST mutation and canonicalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExprRank {
    /// Broadcastable scalar constant or scalar reduction.
    Scalar,
    /// Row-wise feature tensor `[B, D]` (activations, gradients, states, or weights).
    Matrix,
}

/// Safe initialization domain for learnable parameters inside mutated equations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParamDomain {
    /// Gate initialization logit (sigmoid-mapped into `(0.05, 0.95)`).
    GateInit,
    /// Recurrent decay logit (mapped strictly into `(0.05, 0.995)` so spectral radius < 1).
    DecayLogit,
    /// Bounded step-size scale (clamped into `(0.01, 1.0)`).
    StepScale,
}

impl ParamDomain {
    #[must_use]
    pub const fn clamp_range(self) -> (f32, f32) {
        match self {
            Self::GateInit => (-2.0, 2.0),
            Self::DecayLogit => (-2.5, 4.5),
            Self::StepScale => (0.01, 1.0),
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::GateInit => "gate_init",
            Self::DecayLogit => "decay_logit",
            Self::StepScale => "step_scale",
        }
    }
}

/// Learnable scalar or vector parameter specification with bounded initialization domain.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamSpec {
    pub name: String,
    pub domain: ParamDomain,
    pub init_value: f32,
}

/// Exhaustive unary/pointwise mathematical primitives in the `strata-invent` grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UnaryMathOp {
    Neg,
    Tanh,
    Sigmoid,
    Silu,
    Gelu,
    Softplus,
    Rsqrt,
    Abs,
    SignSmooth,
    ExpNeg,
    Sin,
    Cos,
    RmsNorm,
    L2Norm,
    ClampSafe,
    FwhtRotate,
    /// Raw unbounded `exp(x)` — allowed in AST representation solely so the static stability
    /// contract can explicitly detect and reject unstable exponentials!
    UnsafeExp,
}

impl UnaryMathOp {
    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::Tanh => "tanh",
            Self::Sigmoid => "sigmoid",
            Self::Silu => "silu",
            Self::Gelu => "gelu",
            Self::Softplus => "softplus",
            Self::Rsqrt => "rsqrt",
            Self::Abs => "abs",
            Self::SignSmooth => "sign_smooth",
            Self::ExpNeg => "exp_neg",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::RmsNorm => "rms_norm",
            Self::L2Norm => "l2_norm",
            Self::ClampSafe => "clamp_safe",
            Self::FwhtRotate => "fwht_rotate",
            Self::UnsafeExp => "unsafe_exp",
        }
    }

    /// Safe unary operations eligible for random AST mutation.
    pub const SAFE_MUTATION_OPS: &'static [Self] = &[
        Self::Tanh,
        Self::Sigmoid,
        Self::Silu,
        Self::Gelu,
        Self::Softplus,
        Self::SignSmooth,
        Self::ExpNeg,
        Self::Sin,
        Self::Cos,
        Self::RmsNorm,
        Self::L2Norm,
        Self::ClampSafe,
        Self::FwhtRotate,
    ];
}

/// Exhaustive binary mathematical primitives in the `strata-invent` grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BinaryMathOp {
    Add,
    Sub,
    Mul,
    /// Guarded division `lhs / (abs(rhs) + 1e-4)` (numerically safe by construction).
    SafeDiv,
    /// Raw unguarded division — retained so static stability checks catch & reject it explicitly.
    UnsafeDiv,
    /// Matrix-vector / matrix-matrix product (`matmul`).
    MatVec,
    /// Chunked matrix product (`matmul` over block tiles).
    ChunkMma,
    /// Outer product coupling `lhs^T @ rhs` normalized by dimension.
    OuterProduct,
    /// Cosine similarity gate `cos(lhs, rhs) * lhs`.
    CosineGate,
    /// Delta-rule error-correcting residual `rhs - lhs`.
    DeltaError,
}

impl BinaryMathOp {
    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::SafeDiv => "safe_div",
            Self::UnsafeDiv => "unsafe_div",
            Self::MatVec => "matvec",
            Self::ChunkMma => "chunk_mma",
            Self::OuterProduct => "outer_product",
            Self::CosineGate => "cosine_gate",
            Self::DeltaError => "delta_error",
        }
    }

    #[must_use]
    pub const fn is_commutative(self) -> bool {
        matches!(self, Self::Add | Self::Mul)
    }

    pub const SAFE_ELEMENTWISE_OPS: &'static [Self] = &[
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::CosineGate,
        Self::DeltaError,
    ];
}

/// Exhaustive ternary / stateful primitives in the `strata-invent` grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StateMathOp {
    /// Fused multiply-add `a * b + c`.
    Fma,
    /// Convex linear interpolation `(1 - clamp(t, 0, 1)) * a + clamp(t, 0, 1) * b`.
    Lerp,
    /// Exponential moving average update `decay * prev + (1 - decay) * cur` with `decay in (0, 1)`.
    EmaUpdate,
    /// Bounded prefix-decay scan step `sigmoid(decay) * state + gate * input`.
    PrefixDecayScan,
    /// 1-step Newton-Schulz orthogonalization `1.5 * X - 0.5 * X * (X^T X)`.
    NewtonSchulzStep,
}

impl StateMathOp {
    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Fma => "fma",
            Self::Lerp => "lerp",
            Self::EmaUpdate => "ema_update",
            Self::PrefixDecayScan => "prefix_decay_scan",
            Self::NewtonSchulzStep => "newton_schulz_step",
        }
    }
}

/// Named symbolic input slot inside an [`InventGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct InputSpec {
    pub name: String,
    pub rank: ExprRank,
}

/// Strongly typed mathematical AST expression node.
#[derive(Debug, Clone, PartialEq)]
pub enum MathExpr {
    /// Input tensor reference by index into [`InventGraph::inputs`].
    Input(u32),
    /// Broadcastable finite scalar constant (quantized to 4 decimal places for hashing).
    Const(f32),
    /// Learnable scalar parameter by index into [`InventGraph::params`].
    Param(ParamId),
    /// Unary pointwise or normalization operator.
    Unary { op: UnaryMathOp, arg: NodeId },
    /// Binary arithmetic, matrix, or gating operator.
    Binary {
        op: BinaryMathOp,
        lhs: NodeId,
        rhs: NodeId,
    },
    /// Ternary / stateful update operator (`c` is ignored only for unary-like `NewtonSchulzStep`
    /// where `b`/`c` carry damping & step scale).
    State {
        op: StateMathOp,
        a: NodeId,
        b: NodeId,
        c: NodeId,
    },
}

/// Complete typed symbolic equation graph evolved by `strata invent`.
#[derive(Debug, Clone, PartialEq)]
pub struct InventGraph {
    pub name: String,
    pub domain: InventDomain,
    pub inputs: Vec<InputSpec>,
    pub params: Vec<ParamSpec>,
    pub nodes: Vec<MathExpr>,
    pub output: NodeId,
    /// Optional explicit recurrent spectral gain bound (`<= 1.0` required for stability).
    pub declared_spectral_radius: f32,
}

impl InventGraph {
    /// Construct a new empty graph in `domain` with named inputs.
    #[must_use]
    pub fn new(name: impl Into<String>, domain: InventDomain, inputs: Vec<InputSpec>) -> Self {
        Self {
            name: name.into(),
            domain,
            inputs,
            params: Vec::new(),
            nodes: Vec::new(),
            output: NodeId(0),
            declared_spectral_radius: 0.95,
        }
    }

    /// Push a learnable parameter and return its [`ParamId`].
    pub fn push_param(
        &mut self,
        name: impl Into<String>,
        domain: ParamDomain,
        init: f32,
    ) -> ParamId {
        let (lo, hi) = domain.clamp_range();
        let clamped = init.clamp(lo, hi);
        let id = ParamId(self.params.len() as u32);
        self.params.push(ParamSpec {
            name: name.into(),
            domain,
            init_value: clamped,
        });
        id
    }

    /// Push an expression node and return its [`NodeId`].
    pub fn push_node(&mut self, expr: MathExpr) -> NodeId {
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(expr);
        id
    }

    /// Compute static AST depth starting from `root`.
    #[must_use]
    pub fn depth_of(&self, root: NodeId) -> usize {
        let Some(expr) = self.nodes.get(root.index()) else {
            return 0;
        };
        match expr {
            MathExpr::Input(_) | MathExpr::Const(_) | MathExpr::Param(_) => 1,
            MathExpr::Unary { arg, .. } => 1 + self.depth_of(*arg),
            MathExpr::Binary { lhs, rhs, .. } => 1 + self.depth_of(*lhs).max(self.depth_of(*rhs)),
            MathExpr::State { a, b, c, .. } => {
                1 + self
                    .depth_of(*a)
                    .max(self.depth_of(*b))
                    .max(self.depth_of(*c))
            }
        }
    }

    /// Format a concise human-readable algebraic equation for logging & reports.
    #[must_use]
    pub fn format_formula(&self) -> String {
        self.fmt_node(self.output, 0)
    }

    fn fmt_node(&self, id: NodeId, depth: usize) -> String {
        if depth > 32 {
            return "...".to_owned();
        }
        let Some(expr) = self.nodes.get(id.index()) else {
            return "<invalid>".to_owned();
        };
        match expr {
            MathExpr::Input(idx) => self
                .inputs
                .get(*idx as usize)
                .map_or_else(|| format!("in{idx}"), |s| s.name.clone()),
            MathExpr::Const(v) => format!("{v:.4}"),
            MathExpr::Param(pid) => self
                .params
                .get(pid.0 as usize)
                .map_or_else(|| format!("p{}", pid.0), |p| p.name.clone()),
            MathExpr::Unary { op, arg } => {
                format!("{}({})", op.mnemonic(), self.fmt_node(*arg, depth + 1))
            }
            MathExpr::Binary { op, lhs, rhs } => {
                let l = self.fmt_node(*lhs, depth + 1);
                let r = self.fmt_node(*rhs, depth + 1);
                match op {
                    BinaryMathOp::Add => format!("({l} + {r})"),
                    BinaryMathOp::Sub => format!("({l} - {r})"),
                    BinaryMathOp::Mul => format!("({l} * {r})"),
                    BinaryMathOp::SafeDiv
                    | BinaryMathOp::UnsafeDiv
                    | BinaryMathOp::MatVec
                    | BinaryMathOp::ChunkMma
                    | BinaryMathOp::OuterProduct
                    | BinaryMathOp::CosineGate
                    | BinaryMathOp::DeltaError => format!("{}({l}, {r})", op.mnemonic()),
                }
            }
            MathExpr::State { op, a, b, c } => {
                format!(
                    "{}({}, {}, {})",
                    op.mnemonic(),
                    self.fmt_node(*a, depth + 1),
                    self.fmt_node(*b, depth + 1),
                    self.fmt_node(*c, depth + 1)
                )
            }
        }
    }
}

impl fmt::Display for InventGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} = {}", self.name, self.format_formula())
    }
}
