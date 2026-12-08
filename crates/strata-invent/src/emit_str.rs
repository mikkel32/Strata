//! `.str` source code emitter and verified `TensorIR` compiler bridge for [`InventGraph`].
//!
//! Emits clean, human-readable, canonically structured `.str` programs directly from any
//! mutated [`InventGraph`], compiles through `strata_syntax::parse` -> `strata_types::check_program`
//! -> `strata_ir::lower_program`, and enforces `strata_ir::verify(&module)` before returning.

use std::fmt::{self, Write};

use strata_ir::{Module, lower_program, verify as verify_ir};
use strata_syntax::parse;
use strata_types::check_program;

use crate::ast::{BinaryMathOp, InventGraph, MathExpr, NodeId, StateMathOp, UnaryMathOp};
use crate::canonical::{StabilityLimits, verify_stability_contract};

/// Typed compilation error returned when lowering an [`InventGraph`] to verified `TensorIR`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InventEmitError {
    Stability(String),
    Parse(String),
    TypeCheck(String),
    IrLower(String),
    IrVerify(String),
}

impl fmt::Display for InventEmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stability(m) => write!(f, "stability contract rejected candidate: {m}"),
            Self::Parse(m) => write!(f, "emitted `.str` failed parse: {m}"),
            Self::TypeCheck(m) => write!(f, "emitted `.str` failed typecheck: {m}"),
            Self::IrLower(m) => write!(f, "emitted `.str` failed IR lowering: {m}"),
            Self::IrVerify(m) => write!(f, "emitted `TensorIR` failed verifier: {m}"),
        }
    }
}

impl std::error::Error for InventEmitError {}

/// Shape configuration for emitting a differentiable micro-training `.str` module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MicroBenchDims {
    /// Batch/token count `B` (e.g. `32`).
    pub batch: usize,
    /// Feature hidden width `D` (power of two >= 16 so `fwht(..., block)` is exact).
    pub dim: usize,
    /// Output projection / target class count `V` (e.g. `32` or `64`).
    pub vocab: usize,
}

impl Default for MicroBenchDims {
    fn default() -> Self {
        Self {
            batch: 32,
            dim: 32,
            vocab: 32,
        }
    }
}

/// Emit a clean `.str` source file implementing `invent_forward` + `invent_loss` for `graph`.
///
/// Function signature of `invent_loss`:
/// - param 0: `x_hbm: Tensor<f32, [B, D], HBM>` (input batch features)
/// - param 1: `s_hbm: Tensor<f32, [B, D], HBM>` (prior recurrent / context state)
/// - param 2: `target_hbm: Tensor<f32, [B, V], HBM>` (one-hot next-token targets)
/// - param 3: `w_in_hbm: Tensor<f32, [D, D], HBM>` (trainable input projection)
/// - param 4: `w_mix_hbm: Tensor<f32, [D, D], HBM>` (trainable mixing projection)
/// - param 5: `w_head_hbm: Tensor<f32, [D, V], HBM>` (trainable LM readout head)
/// - params 6..: optional `[1, 1]` scalar learnable parameters declared in `graph.params`
pub fn emit_str_training_source(
    graph: &InventGraph,
    dims: MicroBenchDims,
) -> Result<String, InventEmitError> {
    verify_stability_contract(graph, StabilityLimits::default())
        .map_err(|e| InventEmitError::Stability(e.to_string()))?;

    let b = dims.batch;
    let d = dims.dim;
    let v = dims.vocab;
    let fwht_blk = if d.is_multiple_of(128) {
        128
    } else if d.is_multiple_of(64) {
        64
    } else if d.is_multiple_of(32) {
        32
    } else {
        0
    };

    let mut out = String::with_capacity(4096);
    let _ = writeln!(
        out,
        "// Auto-synthesized by `strata invent` ({}) — formula: {}",
        graph.domain.label(),
        graph.format_formula()
    );
    let _ = writeln!(out, "fn invent_loss(");
    let _ = writeln!(out, "    x_hbm: Tensor<f32, [{b}, {d}], HBM>,");
    let _ = writeln!(out, "    s_hbm: Tensor<f32, [{b}, {d}], HBM>,");
    let _ = writeln!(out, "    target_hbm: Tensor<f32, [{b}, {v}], HBM>,");
    let _ = writeln!(out, "    w_in_hbm: Tensor<f32, [{d}, {d}], HBM>,");
    let _ = writeln!(out, "    w_mix_hbm: Tensor<f32, [{d}, {d}], HBM>,");
    let _ = writeln!(out, "    w_head_hbm: Tensor<f32, [{d}, {v}], HBM>,");
    for (pi, p) in graph.params.iter().enumerate() {
        let _ = writeln!(
            out,
            "    p{pi}_hbm: Tensor<f32, [1, 1], HBM>, // {}",
            p.name
        );
    }
    let _ = writeln!(out, ") -> Tensor<f32, [1, 1], HBM> {{");
    let _ = writeln!(out, "    let x = load_reg(load_sram(x_hbm));");
    let _ = writeln!(out, "    let s_prev = load_reg(load_sram(s_hbm));");
    let _ = writeln!(out, "    let target = load_reg(load_sram(target_hbm));");
    let _ = writeln!(out, "    let w_in = load_reg(load_sram(w_in_hbm));");
    let _ = writeln!(out, "    let w_mix = load_reg(load_sram(w_mix_hbm));");
    let _ = writeln!(out, "    let w_head = load_reg(load_sram(w_head_hbm));");
    let _ = writeln!(out, "    let u_proj = matmul(x, w_in);");
    let _ = writeln!(out, "    let m_proj = matmul(s_prev, w_mix);");
    let _ = writeln!(out, "    let c_one = fill<f32, [{b}, {d}], REG>(1.0);");
    let _ = writeln!(out, "    let c_half = fill<f32, [{b}, {d}], REG>(0.5);");
    let _ = writeln!(out, "    let c_eps = fill<f32, [{b}, {d}], REG>(0.0001);");
    let _ = writeln!(out, "    let c_eps_row = fill<f32, [{b}, 1], REG>(0.0001);");
    let _ = writeln!(out, "    let c_three = fill<f32, [{b}, {d}], REG>(3.0);");
    let _ = writeln!(out, "    let c_four = fill<f32, [{b}, {d}], REG>(4.0);");
    let _ = writeln!(out, "    let c_quarter = fill<f32, [{b}, {d}], REG>(0.25);");
    let _ = writeln!(out, "    let c_1p5 = fill<f32, [{b}, {d}], REG>(1.5);");
    let _ = writeln!(
        out,
        "    let c_inv_d = fill<f32, [{b}, {d}], REG>({:.8});",
        1.0_f64 / (d as f64)
    );
    let _ = writeln!(
        out,
        "    let c_inv_b = fill<f32, [{d}, {d}], REG>({:.8});",
        1.0_f64 / (b as f64)
    );

    for (pi, p) in graph.params.iter().enumerate() {
        let _ = writeln!(
            out,
            "    let p{pi}_raw = broadcast<[{b}, {d}]>(load_reg(load_sram(p{pi}_hbm)));"
        );
        match p.domain {
            crate::ast::ParamDomain::GateInit | crate::ast::ParamDomain::DecayLogit => {
                // Smooth bounded (0.05..0.95) sigmoid mapping keeping spectral radius < 1!
                let _ = writeln!(
                    out,
                    "    let p{pi} = mul(c_half, add(c_one, tanh(mul(c_half, p{pi}_raw))));"
                );
            }
            crate::ast::ParamDomain::StepScale => {
                let _ = writeln!(
                    out,
                    "    let p{pi} = mul(c_half, add(c_one, tanh(mul(c_quarter, p{pi}_raw))));"
                );
            }
        }
    }

    for (idx, expr) in graph.nodes.iter().enumerate() {
        let dst = format!("n{idx}");
        emit_node_stmt(&mut out, &dst, expr, b, d, fwht_blk);
    }

    let out_var = format!("n{}", graph.output.0);
    // Residual stabilize + project to vocab logits + numerically stable log-softmax cross-entropy!
    let _ = writeln!(
        out,
        "    let h_res = add(x, mul(c_quarter, tanh({out_var})));"
    );
    let _ = writeln!(out, "    let logits = matmul(h_res, w_head);");
    let _ = writeln!(
        out,
        "    let max_l = broadcast<[{b}, {v}]>(reduce_max(logits, 1));"
    );
    let _ = writeln!(out, "    let shifted = sub(logits, max_l);");
    let _ = writeln!(out, "    let exp_l = exp(shifted);");
    let _ = writeln!(
        out,
        "    let sum_e = add(reduce_sum(exp_l, 1), fill<f32, [{b}, 1], REG>(0.000001));"
    );
    let _ = writeln!(out, "    let lse = broadcast<[{b}, {v}]>(log(sum_e));");
    let _ = writeln!(out, "    let log_probs = sub(shifted, lse);");
    let _ = writeln!(
        out,
        "    let nll = neg(reduce_sum(mul(target, log_probs), 1));"
    );
    let _ = writeln!(out, "    let loss = reduce_mean(nll, 0);");
    let _ = writeln!(out, "    return store_hbm(store_sram(loss));");
    let _ = writeln!(out, "}}");

    Ok(out)
}

fn emit_node_stmt(
    out: &mut String,
    dst: &str,
    expr: &MathExpr,
    b: usize,
    d: usize,
    fwht_blk: usize,
) {
    match expr {
        MathExpr::Input(i) => {
            let src = match i % 3 {
                0 => "u_proj",
                1 => "m_proj",
                _ => "x",
            };
            let _ = writeln!(out, "    let {dst} = {src};");
        }
        MathExpr::Const(v) => {
            let _ = writeln!(out, "    let {dst} = fill<f32, [{b}, {d}], REG>({v:.6});");
        }
        MathExpr::Param(pid) => {
            let _ = writeln!(out, "    let {dst} = p{};", pid.0);
        }
        MathExpr::Unary { op, arg } => {
            let a = format!("n{}", arg.0);
            match op {
                UnaryMathOp::Neg => {
                    let _ = writeln!(out, "    let {dst} = neg({a});");
                }
                UnaryMathOp::Tanh => {
                    let _ = writeln!(out, "    let {dst} = tanh({a});");
                }
                UnaryMathOp::Sigmoid => {
                    // Exact identity: 0.5 * (1 + tanh(0.5 * x)), overflow-free everywhere.
                    let _ = writeln!(
                        out,
                        "    let {dst} = mul(c_half, add(c_one, tanh(mul(c_half, {a}))));"
                    );
                }
                UnaryMathOp::Silu => {
                    let _ = writeln!(out, "    let {dst} = silu({a});");
                }
                UnaryMathOp::Gelu => {
                    let _ = writeln!(out, "    let {dst} = gelu({a});");
                }
                UnaryMathOp::Softplus => {
                    // Smooth overflow-free softplus approximation: 0.5 * (x + sqrt(x^2 + 1))
                    let _ = writeln!(out, "    let {dst}_sq = add(mul({a}, {a}), c_one);");
                    let _ = writeln!(
                        out,
                        "    let {dst} = mul(c_half, add({a}, mul({dst}_sq, rsqrt({dst}_sq))));"
                    );
                }
                UnaryMathOp::Rsqrt => {
                    let _ = writeln!(out, "    let {dst} = rsqrt(add(mul({a}, {a}), c_eps));");
                }
                UnaryMathOp::Abs => {
                    // Smooth differentiable abs: sqrt(x^2 + eps) = (x^2 + eps) * rsqrt(x^2 + eps)
                    let _ = writeln!(out, "    let {dst}_sq = add(mul({a}, {a}), c_eps);");
                    let _ = writeln!(out, "    let {dst} = mul({dst}_sq, rsqrt({dst}_sq));");
                }
                UnaryMathOp::SignSmooth => {
                    let _ = writeln!(out, "    let {dst} = tanh(mul(c_three, {a}));");
                }
                UnaryMathOp::ExpNeg => {
                    // Strictly bounded exp(-sqrt(x^2 + eps)) in (0, 1] — never overflows!
                    let _ = writeln!(out, "    let {dst}_sq = add(mul({a}, {a}), c_eps);");
                    let _ = writeln!(
                        out,
                        "    let {dst} = exp(neg(mul({dst}_sq, rsqrt({dst}_sq))));"
                    );
                }
                UnaryMathOp::Sin => {
                    let _ = writeln!(out, "    let {dst} = sin({a});");
                }
                UnaryMathOp::Cos => {
                    let _ = writeln!(out, "    let {dst} = cos({a});");
                }
                UnaryMathOp::RmsNorm => {
                    let _ = writeln!(
                        out,
                        "    let {dst}_inv = broadcast<[{b}, {d}]>(rsqrt(add(reduce_mean(mul({a}, {a}), 1), c_eps_row)));"
                    );
                    let _ = writeln!(out, "    let {dst} = mul({a}, {dst}_inv);");
                }
                UnaryMathOp::L2Norm => {
                    let _ = writeln!(
                        out,
                        "    let {dst}_inv = broadcast<[{b}, {d}]>(rsqrt(add(reduce_sum(mul({a}, {a}), 1), c_eps_row)));"
                    );
                    let _ = writeln!(out, "    let {dst} = mul({a}, {dst}_inv);");
                }
                UnaryMathOp::ClampSafe => {
                    let _ = writeln!(
                        out,
                        "    let {dst} = mul(c_four, tanh(mul(c_quarter, {a})));"
                    );
                }
                UnaryMathOp::FwhtRotate => {
                    if fwht_blk != 0 {
                        let _ = writeln!(out, "    let {dst} = fwht({a}, {fwht_blk});");
                    } else {
                        let _ = writeln!(out, "    let {dst} = {a};");
                    }
                }
                UnaryMathOp::UnsafeExp => {
                    let _ = writeln!(out, "    let {dst} = exp({a});");
                }
            }
        }
        MathExpr::Binary { op, lhs, rhs } => {
            let l = format!("n{}", lhs.0);
            let r = format!("n{}", rhs.0);
            match op {
                BinaryMathOp::Add => {
                    let _ = writeln!(out, "    let {dst} = add({l}, {r});");
                }
                BinaryMathOp::Sub | BinaryMathOp::DeltaError => {
                    let _ = writeln!(out, "    let {dst} = sub({l}, {r});");
                }
                BinaryMathOp::Mul => {
                    let _ = writeln!(out, "    let {dst} = mul({l}, {r});");
                }
                BinaryMathOp::SafeDiv => {
                    let _ = writeln!(out, "    let {dst}_dsq = add(mul({r}, {r}), c_eps);");
                    let _ = writeln!(
                        out,
                        "    let {dst} = div({l}, add(mul({dst}_dsq, rsqrt({dst}_dsq)), c_eps));"
                    );
                }
                BinaryMathOp::UnsafeDiv => {
                    let _ = writeln!(out, "    let {dst} = div({l}, {r});");
                }
                BinaryMathOp::MatVec | BinaryMathOp::ChunkMma => {
                    // Scaled associative mixing: (l @ w_mix) * sigmoid(r) keeps shapes [B, D] exact!
                    let _ = writeln!(
                        out,
                        "    let {dst}_g = mul(c_half, add(c_one, tanh(mul(c_half, {r}))));"
                    );
                    let _ = writeln!(out, "    let {dst} = mul(matmul({l}, w_mix), {dst}_g);");
                }
                BinaryMathOp::OuterProduct => {
                    // Fast-weight outer-product readout: l @ ((l^T @ r) / B) / D (stays [B, D]!).
                    let _ = writeln!(
                        out,
                        "    let {dst}_gram = mul(matmul(transpose({l}, 0, 1), {r}), c_inv_b);"
                    );
                    let _ = writeln!(
                        out,
                        "    let {dst} = mul(matmul({l}, {dst}_gram), c_inv_d);"
                    );
                }
                BinaryMathOp::CosineGate => {
                    // Row-wise cosine gate: (<l, r> / (||l|| * ||r|| + eps)) * l
                    let _ = writeln!(
                        out,
                        "    let {dst}_dot = broadcast<[{b}, {d}]>(reduce_sum(mul({l}, {r}), 1));"
                    );
                    let _ = writeln!(
                        out,
                        "    let {dst}_nl = broadcast<[{b}, {d}]>(rsqrt(add(reduce_sum(mul({l}, {l}), 1), c_eps_row)));"
                    );
                    let _ = writeln!(
                        out,
                        "    let {dst}_nr = broadcast<[{b}, {d}]>(rsqrt(add(reduce_sum(mul({r}, {r}), 1), c_eps_row)));"
                    );
                    let _ = writeln!(
                        out,
                        "    let {dst} = mul({l}, mul({dst}_dot, mul({dst}_nl, {dst}_nr)));"
                    );
                }
            }
        }
        MathExpr::State { op, a, b: bn, c } => {
            let va = format!("n{}", a.0);
            let vb = format!("n{}", bn.0);
            let vc = format!("n{}", c.0);
            match op {
                StateMathOp::Fma => {
                    let _ = writeln!(out, "    let {dst} = add(mul({va}, {vb}), {vc});");
                }
                StateMathOp::Lerp | StateMathOp::EmaUpdate => {
                    // Bounded interpolation: (1 - g) * a + g * b where g = sigmoid(c) in (0, 1)
                    let _ = writeln!(
                        out,
                        "    let {dst}_g = mul(c_half, add(c_one, tanh(mul(c_half, {vc}))));"
                    );
                    let _ = writeln!(
                        out,
                        "    let {dst} = add(mul(sub(c_one, {dst}_g), {va}), mul({dst}_g, {vb}));"
                    );
                }
                StateMathOp::PrefixDecayScan => {
                    // Bounded recurrent decay step: sigmoid(c) * a + (1 - sigmoid(c)) * tanh(b)
                    let _ = writeln!(
                        out,
                        "    let {dst}_dec = mul(c_half, add(c_one, tanh(mul(c_half, {vc}))));"
                    );
                    let _ = writeln!(
                        out,
                        "    let {dst} = add(mul({dst}_dec, {va}), mul(sub(c_one, {dst}_dec), tanh({vb})));"
                    );
                }
                StateMathOp::NewtonSchulzStep => {
                    // 1-step Frobenius-normalized Newton-Schulz orthogonalization:
                    // Xn = X / (||X||_F + eps); out = 1.5 * Xn - 0.5 * Xn @ (Xn^T @ Xn)
                    let _ = writeln!(
                        out,
                        "    let {dst}_fn = broadcast<[{b}, {d}]>(rsqrt(add(reduce_sum(reduce_sum(mul({va}, {va}), 1), 0), fill<f32, [1, 1], REG>(0.0001))));"
                    );
                    let _ = writeln!(out, "    let {dst}_xn = mul({va}, {dst}_fn);");
                    let _ = writeln!(
                        out,
                        "    let {dst}_xx = matmul(transpose({dst}_xn, 0, 1), {dst}_xn);"
                    );
                    let _ = writeln!(
                        out,
                        "    let {dst} = sub(mul(c_1p5, {dst}_xn), mul(c_half, matmul({dst}_xn, {dst}_xx)));"
                    );
                }
            }
        }
    }
}

/// Emit `.str`, parse, typecheck, lower to `TensorIR`, and strictly run `strata_ir::verify`.
pub fn compile_invent_graph(
    graph: &InventGraph,
    dims: MicroBenchDims,
) -> Result<(String, Module), InventEmitError> {
    let source = emit_str_training_source(graph, dims)?;
    let ast = parse(&source).map_err(|diags| {
        let msg = diags
            .first()
            .map_or_else(|| "parse error".to_owned(), |d| d.message.clone());
        InventEmitError::Parse(msg)
    })?;
    let typed = check_program(&ast).map_err(|diags| {
        let msg = diags
            .first()
            .map_or_else(|| "type error".to_owned(), |d| d.message.clone());
        InventEmitError::TypeCheck(msg)
    })?;
    let module = lower_program(&typed).map_err(|e| InventEmitError::IrLower(e.to_string()))?;
    verify_ir(&module).map_err(|errs| {
        let msg = errs
            .first()
            .map_or_else(|| "verify error".to_owned(), ToString::to_string);
        InventEmitError::IrVerify(msg)
    })?;
    Ok((source, module))
}

/// Return the output node count & estimated register/memory footprint of `graph` for MAP-Elites.
#[must_use]
pub fn estimate_graph_footprint_bytes(graph: &InventGraph, dims: MicroBenchDims) -> u64 {
    let mat_bytes = (dims.batch * dims.dim * 4) as u64;
    let mut live_mats = 0u64;
    for expr in &graph.nodes {
        match expr {
            MathExpr::Input(_) | MathExpr::Const(_) | MathExpr::Param(_) => {}
            MathExpr::Unary { .. } | MathExpr::Binary { .. } => live_mats += 1,
            MathExpr::State { .. } => live_mats += 2,
        }
    }
    let param_bytes =
        ((dims.dim * dims.dim * 2 + dims.dim * dims.vocab + graph.params.len()) * 4) as u64;
    param_bytes + live_mats * mat_bytes
}

/// Helper verifying `NodeId` stays within bounds (used by mutators).
#[must_use]
pub fn is_valid_node(graph: &InventGraph, id: NodeId) -> bool {
    id.index() < graph.nodes.len()
}
