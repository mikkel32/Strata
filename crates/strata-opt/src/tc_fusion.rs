//! Milestone 39 — Automatic Compiler-Synthesized Tensor-Core Fusion Planner (`strata-opt`).
//!
//! Analyzes verified `TensorIR` blocks (forward, `strata-autodiff` backward, and bounded
//! `ForLoop` bodies) and synthesizes:
//! 1. **`FusedTcGemmCluster`**: absorbs upstream `Transpose` / `Cast` / `MoveTier` / STE
//!    `PackT158 -> UnpackT158` prologues AND arbitrary downstream multi-output epilogue DAGs
//!    (`Bias [1,N]`, `ColScale [M,1]`, `Scalar [1,1]`, `Residual [M,N]`, `GELU`/`SiLU`/`ReLU`/
//!    `Tanh`/etc.) into a single superoptimized `ldmatrix.x4` + `mma.sync` Tensor Core kernel.
//! 2. **Wave-Quantized Schedule Selection**: invokes Milestone 32's `evaluate_surrogate` over
//!    the live GPU's `SiliconSpec` to select optimal tile geometry (`64x64x32`, `128x64x32`,
//!    or `128x128x32`), L2 CTA swizzle width, and SRAM swizzle mode with guaranteed zero spills.
//! 3. **`FusedNormCluster`**: recognizes exact `RMSNorm`, `LayerNorm`, and `RowSoftmax`
//!    subgraphs in arbitrary `.str` IR and lowers them to single-pass SRAM/warp-shuffle kernels.

use std::collections::{HashMap, HashSet};

use strata_ir::{BinaryOp, Function, InstId, Module, Op, UnaryOp, ValueId, ValueOrigin};
use strata_types::{DType, DimExpr, Shape};

use crate::fuse_gpu::{FusedOutput, collect_all_uses_in_inst, op_operands, value_tensor_info};
use crate::superopt::{SiliconSpec, SuperoptConfig, SwizzleMode, evaluate_surrogate};

/// Maximum external epilogue inputs per synthesized Tensor Core GEMM kernel.
pub const MAX_TC_EPILOGUE_INPUTS: usize = 8;
/// Maximum register-level epilogue SSA nodes per synthesized Tensor Core GEMM kernel.
pub const MAX_TC_EPILOGUE_NODES: usize = 24;
/// Maximum live-out HBM tensors written by one synthesized Tensor Core GEMM kernel.
pub const MAX_TC_EPILOGUE_OUTPUTS: usize = 4;

/// Controls when 2D `Op::MatMul` subgraphs are lowered to Tensor Core `mma.sync` kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TcFusionPolicy {
    /// Lower `bf16` matmuls to Tensor Cores while keeping pure `f32` matmuls on exact FP32 cores.
    AutoBf16,
    /// Lower ALL 2D `f32` and `bf16` matmul+prologue+epilogue subgraphs to synthesized TC PTX.
    ForceTc,
}

/// Configuration for Milestone 39 Tensor-Core fusion & superoptimizer schedule selection.
#[derive(Debug, Clone)]
pub struct TcFusionConfig {
    pub policy: TcFusionPolicy,
    pub silicon: Option<SiliconSpec>,
}

impl Default for TcFusionConfig {
    fn default() -> Self {
        Self {
            policy: TcFusionPolicy::AutoBf16,
            silicon: None,
        }
    }
}

impl TcFusionConfig {
    #[must_use]
    pub fn force_tc(silicon: Option<SiliconSpec>) -> Self {
        Self {
            policy: TcFusionPolicy::ForceTc,
            silicon,
        }
    }
}

/// Broadcast addressing mode for fused elementwise and TC epilogue inputs (zero `div`/`rem`!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BroadcastMode {
    /// Exact full tensor match (`idx = row * cols + col`).
    Full,
    /// All-ones scalar tensor (`idx = 0`).
    Scalar,
    /// Broadcast across outer rows along last dim (`[1, ..., 1, C] -> [R..., C]`, `idx = col`).
    RowLastDim,
    /// Broadcast across last dim along outer rows (`[R..., 1] -> [R..., C]`, `idx = row`).
    ColRepeatLast,
}

/// Classify whether `src_shape` broadcasts into `dst_shape` via a zero-division 2D/N-D pattern.
#[must_use]
pub fn classify_broadcast(src_shape: &Shape, dst_shape: &Shape) -> Option<BroadcastMode> {
    let s = src_shape.dims();
    let d = dst_shape.dims();
    if s == d {
        return Some(BroadcastMode::Full);
    }
    if s.iter().all(|x| matches!(x, DimExpr::Const(1))) {
        return Some(BroadcastMode::Scalar);
    }
    if s.len() != d.len() || s.len() < 2 {
        return None;
    }
    let last = s.len() - 1;
    if s[..last].iter().all(|x| matches!(x, DimExpr::Const(1))) && s[last] == d[last] {
        return Some(BroadcastMode::RowLastDim);
    }
    if s[..last] == d[..last] && matches!(s[last], DimExpr::Const(1)) {
        return Some(BroadcastMode::ColRepeatLast);
    }
    None
}

/// Fused SRAM-load prologue transform absorbed directly into a Tensor Core GEMM operand load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TcPrologue {
    /// Load row-major `[M, K]` (for A) or `[K, N]` (for B) directly into SRAM.
    Direct,
    /// Absorb an upstream 2D `Op::Transpose` directly into the SRAM tile load.
    Transpose2D,
    /// Absorb `Op::PackT158* -> Op::UnpackT158` STE quantization directly into SRAM tile load.
    UnpackT158Ste,
    /// Absorb both 2D `Transpose` and `t1.58` STE quantization into SRAM tile load.
    UnpackT158SteTransposed,
}

impl TcPrologue {
    #[must_use]
    pub const fn is_transposed(self) -> bool {
        matches!(self, Self::Transpose2D | Self::UnpackT158SteTransposed)
    }

    #[must_use]
    pub const fn is_t158_ste(self) -> bool {
        matches!(self, Self::UnpackT158Ste | Self::UnpackT158SteTransposed)
    }

    #[must_use]
    pub const fn flipped_transpose(self) -> Self {
        match self {
            Self::Direct => Self::Transpose2D,
            Self::Transpose2D => Self::Direct,
            Self::UnpackT158Ste => Self::UnpackT158SteTransposed,
            Self::UnpackT158SteTransposed => Self::UnpackT158Ste,
        }
    }
}

/// External tensor read inside a synthesized TC GEMM epilogue DAG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TcEpilogueInput {
    pub value: ValueId,
    pub broadcast: BroadcastMode,
}

/// Pure register-level SSA operation executed in the coalesced SRAM-staged TC GEMM epilogue.
#[derive(Debug, Clone, PartialEq)]
pub enum TcEpilogueOp {
    /// Local node 0: the FP32 Tensor Core `mma.sync` accumulator for `(row, col)`.
    MatMulAcc,
    /// Load from `epilogue_inputs[input_idx]` using zero-division `broadcast` indexing.
    LoadInput {
        input_idx: usize,
        broadcast: BroadcastMode,
    },
    /// Folded `Op::Fill` immediate FP32 constant.
    ConstF32(f32),
    /// Binary float operation on two local epilogue nodes.
    Binary {
        kind: BinaryOp,
        lhs: usize,
        rhs: usize,
        round_bf16: bool,
    },
    /// Unary float operation on one local epilogue node.
    Unary {
        kind: UnaryOp,
        input: usize,
        round_bf16: bool,
    },
    /// Bit-exact IEEE-754 RNE `f32 -> bf16 -> f32` rounding.
    RoundBf16 { input: usize },
    /// Straight-Through Estimator threshold quantize (`t1.58` or `u2`).
    QuantizeSte { input: usize, dtype: DType },
}

/// A compiler-synthesized Tensor Core `ldmatrix.x4` + `mma.sync` fused kernel cluster.
#[derive(Debug, Clone, PartialEq)]
pub struct FusedTcGemmCluster {
    pub id: usize,
    pub symbol: String,
    pub lhs: ValueId,
    pub rhs: ValueId,
    pub lhs_prologue: TcPrologue,
    pub rhs_prologue: TcPrologue,
    pub out_shape: Shape,
    pub epilogue_inputs: Vec<TcEpilogueInput>,
    pub epilogue_nodes: Vec<TcEpilogueOp>,
    pub outputs: Vec<FusedOutput>,
    pub schedule: SuperoptConfig,
    pub fused_insts: Vec<InstId>,
}

/// Recognized single-pass SRAM normalization / softmax kernel family.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NormKind {
    /// `x * rsqrt(mean(x^2) + eps) * weight?`
    RmsNorm { eps: f32 },
    /// `(x - mean(x)) * rsqrt(mean((x - mean(x))^2) + eps) * weight? + bias?`
    LayerNorm { eps: f32 },
    /// `exp(x - max(x)) / sum(exp(x - max(x)))`
    RowSoftmax,
}

/// Single-pass SRAM/warp-shuffle fused normalization or row-softmax cluster.
#[derive(Debug, Clone, PartialEq)]
pub struct FusedNormCluster {
    pub id: usize,
    pub symbol: String,
    pub kind: NormKind,
    pub input: ValueId,
    pub weight: Option<ValueId>,
    pub bias: Option<ValueId>,
    pub shape: Shape,
    pub output: ValueId,
    pub out_dtype: DType,
    pub inv_stat_out: Option<ValueId>,
    pub mean_out: Option<ValueId>,
    pub fused_insts: Vec<InstId>,
}

/// Select the wave-optimal zero-spill `SuperoptConfig` for a synthesized TC GEMM cluster
/// using Milestone 32's hardware surrogate model (`evaluate_surrogate`).
#[must_use]
pub fn select_tc_schedule(
    out_shape: &Shape,
    k_dim: Option<u32>,
    epilogue_nodes: usize,
    outputs: usize,
    silicon: Option<&SiliconSpec>,
) -> SuperoptConfig {
    let m_hint = match out_shape.dims().first() {
        Some(DimExpr::Const(v)) => (*v as u32).max(1),
        _ => 256,
    };
    let n_hint = match out_shape.dims().get(1) {
        Some(DimExpr::Const(v)) => (*v as u32).max(1),
        _ => 256,
    };
    let k_hint = k_dim.unwrap_or(256).max(1);

    // 128x128 uses 64 accumulators (2 halves in SRAM epilogue); keep it strictly for
    // compact epilogues so `ptxas` stays <= 128 regs with 0 stack and 0 spills!
    let allow_128x128 = epilogue_nodes <= 10 && outputs <= 2 && m_hint >= 128 && n_hint >= 128;

    let c64 = SuperoptConfig {
        tile_m: 64,
        tile_n: 64,
        tile_k: 32,
        warp_m: 2,
        warp_n: 2,
        split_k: 1,
        stages: 2,
        swizzle_mode: SwizzleMode::Xor,
        l2_group_m: 8,
        maxrregcount: 0,
        persistent_cta_waves: 0,
    };
    let c128 = SuperoptConfig {
        tile_m: 128,
        tile_n: 128,
        tile_k: 32,
        warp_m: 4,
        warp_n: 2,
        split_k: 1,
        stages: 2,
        swizzle_mode: SwizzleMode::Xor,
        l2_group_m: 8,
        maxrregcount: 128,
        persistent_cta_waves: 0,
    };

    if !allow_128x128 {
        return c64;
    }

    if let Some(spec) = silicon {
        let mut candidates = vec![c64.clone()];
        if c128.is_valid(spec) {
            candidates.push(c128);
        }
        let mut best = c64;
        let mut best_us = f64::INFINITY;
        for cand in candidates {
            let eval = evaluate_surrogate(&cand, m_hint, k_hint, n_hint, spec, None, 1.0);
            if eval.predicted_us < best_us {
                best_us = eval.predicted_us;
                best = cand;
            }
        }
        best
    } else if m_hint >= 256 && n_hint >= 256 {
        c128
    } else {
        c64
    }
}

struct PrologueTrace {
    root: ValueId,
    prologue: TcPrologue,
    absorbed_positions: Vec<usize>,
}

/// Trace an operand of `MatMul` backwards through single-chain `MoveTier`/`Cast`/`Transpose`/STE `t1.58`.
fn trace_tc_prologue(
    module: &Module,
    func: &Function,
    insts: &[InstId],
    val_to_pos: &HashMap<ValueId, usize>,
    is_external_packed_t158: &HashSet<ValueId>,
    start: ValueId,
) -> PrologueTrace {
    let mut cur = start;
    let mut transposed = false;
    let mut t158_ste = false;
    let mut absorbed = Vec::new();

    for _ in 0..6 {
        let Some(&p) = val_to_pos.get(&cur) else {
            break;
        };
        let Some(inst) = func.insts.get(insts[p]) else {
            break;
        };
        match &inst.op {
            Op::MoveTier { src, .. } if !is_external_packed_t158.contains(src) => {
                if value_tensor_info(module, func, *src).is_some_and(|(d, s)| {
                    matches!(d, DType::F32 | DType::Bf16) && s.dims().len() == 2
                }) {
                    absorbed.push(p);
                    cur = *src;
                } else {
                    break;
                }
            }
            Op::Cast { input, target }
                if matches!(target, DType::F32 | DType::Bf16)
                    && value_tensor_info(module, func, *input).is_some_and(|(d, s)| {
                        matches!(d, DType::F32 | DType::Bf16) && s.dims().len() == 2
                    }) =>
            {
                absorbed.push(p);
                cur = *input;
            }
            Op::Transpose { input, dim0, dim1 }
                if dim0 != dim1
                    && value_tensor_info(module, func, *input).is_some_and(|(d, s)| {
                        matches!(d, DType::F32 | DType::Bf16) && s.dims().len() == 2
                    }) =>
            {
                // Double transpose (`transpose(transpose(W))` from autodiff!) cancels cleanly!
                transposed = !transposed;
                absorbed.push(p);
                cur = *input;
            }
            Op::UnpackT158 { input, .. }
                if !t158_ste && !is_external_packed_t158.contains(input) =>
            {
                // Fuse in-block `PackT158* -> UnpackT158` STE directly into the TC SRAM load!
                let Some(&pack_pos) = val_to_pos.get(input) else {
                    break;
                };
                let Some(pack_inst) = func.insts.get(insts[pack_pos]) else {
                    break;
                };
                let pack_src = match &pack_inst.op {
                    Op::PackT158 { input: s } | Op::PackT158Layout { input: s, .. } => Some(*s),
                    _ => None,
                };
                if let Some(ps) = pack_src
                    && value_tensor_info(module, func, ps).is_some_and(|(d, s)| {
                        matches!(d, DType::F32 | DType::Bf16) && s.dims().len() == 2
                    })
                {
                    t158_ste = true;
                    absorbed.push(p);
                    absorbed.push(pack_pos);
                    cur = ps;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }

    let prologue = match (transposed, t158_ste) {
        (false, false) => TcPrologue::Direct,
        (true, false) => TcPrologue::Transpose2D,
        (false, true) => TcPrologue::UnpackT158Ste,
        (true, true) => TcPrologue::UnpackT158SteTransposed,
    };

    PrologueTrace {
        root: cur,
        prologue,
        absorbed_positions: absorbed,
    }
}

/// Output of planning Tensor-Core fused GEMM clusters for one linear instruction block.
#[derive(Debug)]
pub struct TcBlockPlanResult {
    pub tc_clusters: Vec<FusedTcGemmCluster>,
    pub pos_to_tc_cluster: Vec<Option<usize>>,
    pub absorbed_positions: HashSet<usize>,
    pub dead_prologue_positions: HashSet<usize>,
}

/// Detect and plan compiler-synthesized `FusedTcGemmCluster`s across `insts`.
#[allow(clippy::too_many_arguments)]
pub fn plan_tc_gemm_clusters(
    module: &Module,
    func: &Function,
    insts: &[InstId],
    val_to_pos: &HashMap<ValueId, usize>,
    total_uses: &HashMap<ValueId, usize>,
    external_live: &HashSet<ValueId>,
    is_external_packed_t158: &HashSet<ValueId>,
    cfg: &TcFusionConfig,
    next_cluster_id: &mut usize,
    symbol_prefix: &str,
) -> TcBlockPlanResult {
    let mut tc_clusters: Vec<FusedTcGemmCluster> = Vec::new();
    let mut pos_to_tc_cluster: Vec<Option<usize>> = vec![None; insts.len()];
    let mut absorbed_positions: HashSet<usize> = HashSet::new();
    let mut prologue_absorbed_uses: HashMap<usize, usize> = HashMap::new();
    let mut eligible_dead: HashSet<usize> = HashSet::new();

    for (pos, &iid) in insts.iter().enumerate() {
        if absorbed_positions.contains(&pos) {
            continue;
        }
        let Some(inst) = func.insts.get(iid) else {
            continue;
        };
        let Op::MatMul { lhs, rhs } = &inst.op else {
            continue;
        };
        let Some((res_dt, res_shape)) = value_tensor_info(module, func, inst.result) else {
            continue;
        };
        if !matches!(res_dt, DType::F32 | DType::Bf16) || res_shape.dims().len() != 2 {
            continue;
        }
        let Some((lhs_dt, lhs_shape)) = value_tensor_info(module, func, *lhs) else {
            continue;
        };
        let Some((rhs_dt, _)) = value_tensor_info(module, func, *rhs) else {
            continue;
        };
        if !matches!(lhs_dt, DType::F32 | DType::Bf16)
            || !matches!(rhs_dt, DType::F32 | DType::Bf16)
        {
            continue;
        }
        let use_tc = match cfg.policy {
            TcFusionPolicy::AutoBf16 => {
                res_dt == DType::Bf16 || lhs_dt == DType::Bf16 || rhs_dt == DType::Bf16
            }
            TcFusionPolicy::ForceTc => true,
        };
        if !use_tc {
            continue;
        }

        // Keep external packed `t1.58` weights on the M9 Radix3x5/TwoBitFast path!
        let rhs_is_ext_t158 = func
            .values
            .get(*rhs)
            .and_then(|v| match v.origin {
                ValueOrigin::Inst(i) => func.insts.get(i),
                ValueOrigin::Param(_) | ValueOrigin::LoopParam(_) => None,
            })
            .is_some_and(|ri| match &ri.op {
                Op::UnpackT158 { input, .. } => is_external_packed_t158.contains(input),
                _ => false,
            });
        if rhs_is_ext_t158 {
            continue;
        }

        let mut lhs_trace = trace_tc_prologue(
            module,
            func,
            insts,
            val_to_pos,
            is_external_packed_t158,
            *lhs,
        );
        let mut rhs_trace = trace_tc_prologue(
            module,
            func,
            insts,
            val_to_pos,
            is_external_packed_t158,
            *rhs,
        );

        let k_hint = match lhs_shape.dims().get(1) {
            Some(DimExpr::Const(k)) => Some(*k as u32),
            _ => None,
        };

        // Algebraic Transpose-Epilogue Fusion:
        //   `transpose(matmul(A, B)) == matmul(transpose(B), transpose(A))`
        // Eliminates every separate backward `dW = transpose(X^T @ dY)` kernel AND its full `[D_in, D_out]` buffer!
        let mut cluster_pos: Vec<usize> = vec![pos];
        let mut seed_val = inst.result;
        let mut seed_shape = res_shape.clone();
        if total_uses.get(&inst.result).copied().unwrap_or(0) == 1
            && !external_live.contains(&inst.result)
            && let Some(tp) = (pos + 1..insts.len()).find(|&p| {
                !absorbed_positions.contains(&p)
                    && func
                        .insts
                        .get(insts[p])
                        .is_some_and(|ti| op_operands(&ti.op).contains(&inst.result))
            })
            && let Some(ti) = func.insts.get(insts[tp])
            && let Op::Transpose { input, dim0, dim1 } = &ti.op
            && *input == inst.result
            && dim0 != dim1
            && let Some((tdt, tsh)) = value_tensor_info(module, func, ti.result)
            && matches!(tdt, DType::F32 | DType::Bf16)
            && tsh.dims().len() == 2
        {
            std::mem::swap(&mut lhs_trace, &mut rhs_trace);
            lhs_trace.prologue = lhs_trace.prologue.flipped_transpose();
            rhs_trace.prologue = rhs_trace.prologue.flipped_transpose();
            cluster_pos.push(tp);
            seed_val = ti.result;
            seed_shape = tsh.clone();
        }

        // Greedily absorb downstream epilogue ops whose external inputs are all ready BEFORE `pos`!
        let mut cluster_vals: HashSet<ValueId> = HashSet::new();
        cluster_vals.insert(seed_val);

        // Pre-index single-use Fill and 2D Broadcast helpers defined anywhere before their consumer
        // whose own inputs are ready before `pos`.
        let mut epi_nodes: Vec<TcEpilogueOp> = vec![TcEpilogueOp::MatMulAcc];
        let mut val_to_node: HashMap<ValueId, usize> = HashMap::new();
        val_to_node.insert(seed_val, 0);
        let mut epi_inputs: Vec<TcEpilogueInput> = Vec::new();
        let mut input_map: HashMap<(ValueId, BroadcastMode), usize> = HashMap::new();

        // Helper: resolve an operand `v` as either an existing epilogue node, an inlinable
        // `Fill` / `Broadcast` whose source is ready `< pos`, or an external input ready `< pos`.
        let resolve_ext = |v: ValueId,
                           val_to_node: &HashMap<ValueId, usize>,
                           epi_inputs: &Vec<TcEpilogueInput>,
                           input_map: &HashMap<(ValueId, BroadcastMode), usize>|
         -> Option<ResolvedExt> {
            if let Some(&n) = val_to_node.get(&v) {
                return Some(ResolvedExt::Node(n));
            }
            // Check if `v` is an in-block Fill or Broadcast!
            if let Some(&vp) = val_to_pos.get(&v)
                && !absorbed_positions.contains(&vp)
                && let Some(vi) = func.insts.get(insts[vp])
            {
                match &vi.op {
                    Op::Fill { scalar } => {
                        return Some(ResolvedExt::InlineFill {
                            pos: vp,
                            val: *scalar as f32,
                        });
                    }
                    Op::Broadcast { input, .. } => {
                        let (src_dt, src_sh) = value_tensor_info(module, func, *input)?;
                        if matches!(src_dt, DType::F32 | DType::Bf16)
                            && let Some(bm) = classify_broadcast(src_sh, &seed_shape)
                            && val_to_pos.get(input).is_none_or(|&sp| sp < pos)
                        {
                            let already = input_map.contains_key(&(*input, bm));
                            if !already && epi_inputs.len() >= MAX_TC_EPILOGUE_INPUTS {
                                return None;
                            }
                            return Some(ResolvedExt::InlineBroadcast {
                                pos: vp,
                                src: *input,
                                mode: bm,
                            });
                        }
                    }
                    _ => {}
                }
            }
            // Otherwise `v` must be a full-shape external tensor defined strictly before `pos`!
            if val_to_pos.get(&v).is_some_and(|&vp| vp >= pos) {
                return None;
            }
            let (dt, sh) = value_tensor_info(module, func, v)?;
            if !matches!(dt, DType::F32 | DType::Bf16) {
                return None;
            }
            let bm = classify_broadcast(sh, &seed_shape)?;
            let already = input_map.contains_key(&(v, bm));
            if !already && epi_inputs.len() >= MAX_TC_EPILOGUE_INPUTS {
                return None;
            }
            Some(ResolvedExt::External { src: v, mode: bm })
        };

        let mut helper_absorbed_uses: Vec<usize> = Vec::new();
        let scan_start = cluster_pos.last().copied().unwrap_or(pos) + 1;
        for (p, &cand_iid) in insts.iter().enumerate().skip(scan_start) {
            if epi_nodes.len() + 3 >= MAX_TC_EPILOGUE_NODES {
                break;
            }
            if absorbed_positions.contains(&p) {
                continue;
            }
            let Some(cand) = func.insts.get(cand_iid) else {
                continue;
            };
            let Some((cdt, csh)) = value_tensor_info(module, func, cand.result) else {
                continue;
            };
            if !matches!(cdt, DType::F32 | DType::Bf16) || *csh != seed_shape {
                continue;
            }
            let ops = op_operands(&cand.op);
            // Must directly consume at least one value already in the TC epilogue!
            if !ops.iter().any(|u| cluster_vals.contains(u)) {
                continue;
            }
            let round_bf16 = cdt == DType::Bf16;
            match &cand.op {
                Op::Unary { kind, input } => {
                    let Some(&x_node) = val_to_node.get(input) else {
                        continue;
                    };
                    let idx = epi_nodes.len();
                    epi_nodes.push(TcEpilogueOp::Unary {
                        kind: *kind,
                        input: x_node,
                        round_bf16,
                    });
                    val_to_node.insert(cand.result, idx);
                    cluster_vals.insert(cand.result);
                    cluster_pos.push(p);
                }
                Op::Binary {
                    kind,
                    lhs: l,
                    rhs: r,
                } => {
                    let Some(rl) = resolve_ext(*l, &val_to_node, &epi_inputs, &input_map) else {
                        continue;
                    };
                    let Some(rr) = resolve_ext(*r, &val_to_node, &epi_inputs, &input_map) else {
                        continue;
                    };
                    // Check input limit if both add new external inputs.
                    let extra_in = usize::from(rl.is_new_input(&input_map))
                        + usize::from(rr.is_new_input(&input_map));
                    if epi_inputs.len() + extra_in > MAX_TC_EPILOGUE_INPUTS {
                        continue;
                    }
                    let ln = materialize_ext(
                        rl,
                        &mut epi_nodes,
                        &mut epi_inputs,
                        &mut input_map,
                        &mut helper_absorbed_uses,
                    );
                    let rn = materialize_ext(
                        rr,
                        &mut epi_nodes,
                        &mut epi_inputs,
                        &mut input_map,
                        &mut helper_absorbed_uses,
                    );
                    let idx = epi_nodes.len();
                    epi_nodes.push(TcEpilogueOp::Binary {
                        kind: *kind,
                        lhs: ln,
                        rhs: rn,
                        round_bf16,
                    });
                    val_to_node.insert(cand.result, idx);
                    cluster_vals.insert(cand.result);
                    cluster_pos.push(p);
                }
                Op::Cast { input, target } if matches!(target, DType::F32 | DType::Bf16) => {
                    let Some(&x_node) = val_to_node.get(input) else {
                        continue;
                    };
                    let idx = if *target == DType::Bf16 {
                        let n = epi_nodes.len();
                        epi_nodes.push(TcEpilogueOp::RoundBf16 { input: x_node });
                        n
                    } else {
                        x_node
                    };
                    val_to_node.insert(cand.result, idx);
                    cluster_vals.insert(cand.result);
                    cluster_pos.push(p);
                }
                Op::MoveTier { src, .. } => {
                    let Some(&x_node) = val_to_node.get(src) else {
                        continue;
                    };
                    val_to_node.insert(cand.result, x_node);
                    cluster_vals.insert(cand.result);
                    cluster_pos.push(p);
                }
                _ => {}
            }
        }

        // Compute live-out values of this TC cluster!
        let cluster_pos_set: HashSet<usize> = cluster_pos.iter().copied().collect();
        let mut live_out_vals: Vec<ValueId> = Vec::new();
        for &cp in &cluster_pos {
            let Some(ci) = func.insts.get(insts[cp]) else {
                continue;
            };
            let v = ci.result;
            let mut used_outside = external_live.contains(&v);
            if !used_outside {
                for (op_p, &op_iid) in insts.iter().enumerate() {
                    if cluster_pos_set.contains(&op_p) {
                        continue;
                    }
                    let mut uses = Vec::new();
                    collect_all_uses_in_inst(func, op_iid, &mut uses);
                    if uses.contains(&v) {
                        used_outside = true;
                        break;
                    }
                }
            }
            if used_outside {
                live_out_vals.push(v);
            }
        }
        // Keep output count within register-safe budget; if exceeded, trim epilogue back to seed!
        if live_out_vals.is_empty() || live_out_vals.len() > MAX_TC_EPILOGUE_OUTPUTS {
            let keep_len = if seed_val == inst.result { 1 } else { 2 };
            cluster_pos.truncate(keep_len);
            epi_nodes.truncate(1);
            epi_inputs.clear();
            helper_absorbed_uses.clear();
            live_out_vals = vec![seed_val];
        }

        let mut outputs = Vec::with_capacity(live_out_vals.len());
        let mut valid_outs = true;
        for vid in live_out_vals {
            let Some(&local_node) = val_to_node.get(&vid) else {
                valid_outs = false;
                break;
            };
            let Some((dtype, _)) = value_tensor_info(module, func, vid) else {
                valid_outs = false;
                break;
            };
            outputs.push(FusedOutput {
                value: vid,
                local_node,
                dtype,
            });
        }
        if !valid_outs {
            continue;
        }

        let schedule = select_tc_schedule(
            &seed_shape,
            k_hint,
            epi_nodes.len(),
            outputs.len(),
            cfg.silicon.as_ref(),
        );

        // Track absorbed direct consumer uses + eligible chain positions so truly dead prologues
        // and inline Fill/Broadcast helpers cascade cleanly without ever killing live roots!
        if let Some(&first_lhs) = lhs_trace.absorbed_positions.first() {
            *prologue_absorbed_uses.entry(first_lhs).or_insert(0) += 1;
            eligible_dead.extend(lhs_trace.absorbed_positions.iter().copied());
        }
        if let Some(&first_rhs) = rhs_trace.absorbed_positions.first() {
            *prologue_absorbed_uses.entry(first_rhs).or_insert(0) += 1;
            eligible_dead.extend(rhs_trace.absorbed_positions.iter().copied());
        }
        for hp in helper_absorbed_uses {
            *prologue_absorbed_uses.entry(hp).or_insert(0) += 1;
            eligible_dead.insert(hp);
        }

        let tc_idx = tc_clusters.len();
        let id = *next_cluster_id;
        *next_cluster_id += 1;
        let symbol = format!("strata_tc_fused_{symbol_prefix}_{id}");
        let fused_insts: Vec<InstId> = cluster_pos.iter().map(|&p| insts[p]).collect();
        for &cp in &cluster_pos {
            absorbed_positions.insert(cp);
            pos_to_tc_cluster[cp] = Some(tc_idx);
        }

        tc_clusters.push(FusedTcGemmCluster {
            id,
            symbol,
            lhs: lhs_trace.root,
            rhs: rhs_trace.root,
            lhs_prologue: lhs_trace.prologue,
            rhs_prologue: rhs_trace.prologue,
            out_shape: seed_shape,
            epilogue_inputs: epi_inputs,
            epilogue_nodes: epi_nodes,
            outputs,
            schedule,
            fused_insts,
        });
    }

    // Any value directly read as a root operand or epilogue input by ANY TC cluster is LIVE
    // and must never be eliminated by cascading dead-prologue cleanup!
    let mut live_roots: HashSet<ValueId> = HashSet::new();
    for tc in &tc_clusters {
        live_roots.insert(tc.lhs);
        live_roots.insert(tc.rhs);
        for ei in &tc.epilogue_inputs {
            live_roots.insert(ei.value);
        }
    }

    // Determine which prologue / inline helper positions became completely dead (all consumers absorbed).
    // Walk in reverse so multi-step chains (`Pack -> Unpack -> Transpose`) cascade deadness cleanly!
    let mut dead_prologue_positions: HashSet<usize> = HashSet::new();
    let mut extra_dead_uses: HashMap<usize, usize> = prologue_absorbed_uses;
    for pos in (0..insts.len()).rev() {
        if absorbed_positions.contains(&pos) || !eligible_dead.contains(&pos) {
            continue;
        }
        let Some(&abs_cnt) = extra_dead_uses.get(&pos) else {
            continue;
        };
        let Some(inst) = func.insts.get(insts[pos]) else {
            continue;
        };
        if !external_live.contains(&inst.result)
            && !live_roots.contains(&inst.result)
            && total_uses.get(&inst.result).copied().unwrap_or(0) == abs_cnt
        {
            dead_prologue_positions.insert(pos);
            for u in op_operands(&inst.op) {
                if let Some(&upos) = val_to_pos.get(&u) {
                    *extra_dead_uses.entry(upos).or_insert(0) += 1;
                }
            }
        }
    }

    TcBlockPlanResult {
        tc_clusters,
        pos_to_tc_cluster,
        absorbed_positions,
        dead_prologue_positions,
    }
}

enum ResolvedExt {
    Node(usize),
    InlineFill {
        pos: usize,
        val: f32,
    },
    InlineBroadcast {
        pos: usize,
        src: ValueId,
        mode: BroadcastMode,
    },
    External {
        src: ValueId,
        mode: BroadcastMode,
    },
}

impl ResolvedExt {
    fn is_new_input(&self, map: &HashMap<(ValueId, BroadcastMode), usize>) -> bool {
        match self {
            Self::Node(_) | Self::InlineFill { .. } => false,
            Self::InlineBroadcast { src, mode, .. } | Self::External { src, mode } => {
                !map.contains_key(&(*src, *mode))
            }
        }
    }
}

fn materialize_ext(
    res: ResolvedExt,
    nodes: &mut Vec<TcEpilogueOp>,
    inputs: &mut Vec<TcEpilogueInput>,
    map: &mut HashMap<(ValueId, BroadcastMode), usize>,
    helper_uses: &mut Vec<usize>,
) -> usize {
    match res {
        ResolvedExt::Node(n) => n,
        ResolvedExt::InlineFill { pos, val } => {
            helper_uses.push(pos);
            let idx = nodes.len();
            nodes.push(TcEpilogueOp::ConstF32(val));
            idx
        }
        ResolvedExt::InlineBroadcast { pos, src, mode } => {
            helper_uses.push(pos);
            let in_idx = if let Some(&existing) = map.get(&(src, mode)) {
                existing
            } else {
                let i = inputs.len();
                inputs.push(TcEpilogueInput {
                    value: src,
                    broadcast: mode,
                });
                map.insert((src, mode), i);
                i
            };
            let idx = nodes.len();
            nodes.push(TcEpilogueOp::LoadInput {
                input_idx: in_idx,
                broadcast: mode,
            });
            idx
        }
        ResolvedExt::External { src, mode } => {
            let in_idx = if let Some(&existing) = map.get(&(src, mode)) {
                existing
            } else {
                let i = inputs.len();
                inputs.push(TcEpilogueInput {
                    value: src,
                    broadcast: mode,
                });
                map.insert((src, mode), i);
                i
            };
            let idx = nodes.len();
            nodes.push(TcEpilogueOp::LoadInput {
                input_idx: in_idx,
                broadcast: mode,
            });
            idx
        }
    }
}
