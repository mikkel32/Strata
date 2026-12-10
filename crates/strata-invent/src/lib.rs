//! `strata-invent` — Hardware-Co-Designed Autonomous Mathematical Discovery Engine (Project GENESIS).
//!
//! Pure-safe (`#![forbid(unsafe_code)]`) symbolic search crate that mutates differentiable `.str`
//! mathematical ASTs, canonicalizes & deduplicates them via 128-bit e-graph-style structural
//! hashing, enforces static numerical stability contracts, lowers them to verified `TensorIR`,
//! and maintains a 2D MAP-Elites archive `(compute_latency_us, memory_footprint_bytes)` driven by
//! Thompson Sampling.

pub mod ast;
pub mod block_space;
pub mod canonical;
pub mod emit_str;
pub mod opt_space;
pub mod search;
pub mod ttt_space;
pub mod v2_space;

pub use ast::{
    BinaryMathOp, ExprRank, InputSpec, InventDomain, InventGraph, MathExpr, NodeId, ParamDomain,
    ParamId, ParamSpec, StateMathOp, UnaryMathOp,
};
pub use block_space::{
    KeyNormRule, LocalMixRule, MixerEquation, MixerEquationGenerator, MixerReadoutRule,
    MixerStateRule, compile_mixer_equation_str, emit_mixer_str_source,
};
pub use canonical::{
    CanonicalGraph, CanonicalHash, StabilityError, StabilityLimits, canonicalize,
    structural_hash_128, verify_stability_contract,
};
pub use emit_str::{
    InventEmitError, MicroBenchDims, compile_invent_graph, emit_str_training_source,
    estimate_graph_footprint_bytes,
};
pub use opt_space::{
    CautionRule, MomentumRule, OptEquation, OptEquationGenerator, OptStateMode, PrecondRule,
    TrustRule, WeightDecayMode, compile_opt_equation_str, emit_optimizer_str_source,
};
pub use search::{
    CandidateEval, DeterministicRng, MapElitesBin, MapElitesConfig, MapElitesSearch, MutationKind,
};
pub use ttt_space::{
    ErrorClipRule, SpectralRule, SurpriseLrRule, SynapseAnchorRule, TttActRule,
    TttPlasticityEquation, TttPlasticityGenerator, compile_ttt_plasticity_str,
    emit_ttt_plasticity_str_source,
};
pub use v2_space::{
    ArchCouplingRule, AuxRepLossRule, FwhtGateRule, JointV2Equation, JointV2Generator,
    LogitShapeRule, TokenWeightRule, compile_joint_v2_str, emit_joint_v2_str_source,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_inputs() -> Vec<InputSpec> {
        vec![
            InputSpec {
                name: "u".to_owned(),
                rank: ExprRank::Matrix,
            },
            InputSpec {
                name: "m".to_owned(),
                rank: ExprRank::Matrix,
            },
        ]
    }

    #[test]
    fn canonicalizer_deduplicates_commutativity_identities_and_dead_nodes() {
        // Graph A: ((u + 0) * 1) + neg(neg(m)) + unused dead branch
        let mut a = InventGraph::new("a", InventDomain::SequenceMixer, sample_inputs());
        let u = a.push_node(MathExpr::Input(0));
        let m = a.push_node(MathExpr::Input(1));
        let z = a.push_node(MathExpr::Const(0.0));
        let one = a.push_node(MathExpr::Const(1.0));
        let u_plus_0 = a.push_node(MathExpr::Binary {
            op: BinaryMathOp::Add,
            lhs: u,
            rhs: z,
        });
        let u_mul_1 = a.push_node(MathExpr::Binary {
            op: BinaryMathOp::Mul,
            lhs: u_plus_0,
            rhs: one,
        });
        let nm = a.push_node(MathExpr::Unary {
            op: UnaryMathOp::Neg,
            arg: m,
        });
        let nnm = a.push_node(MathExpr::Unary {
            op: UnaryMathOp::Neg,
            arg: nm,
        });
        let _dead = a.push_node(MathExpr::Unary {
            op: UnaryMathOp::Tanh,
            arg: u,
        });
        let out_a = a.push_node(MathExpr::Binary {
            op: BinaryMathOp::Add,
            lhs: u_mul_1,
            rhs: nnm,
        });
        a.output = out_a;

        // Graph B: m + u (commuted minimal form)
        let mut b = InventGraph::new("b", InventDomain::SequenceMixer, sample_inputs());
        let bu = b.push_node(MathExpr::Input(0));
        let bm = b.push_node(MathExpr::Input(1));
        let out_b = b.push_node(MathExpr::Binary {
            op: BinaryMathOp::Add,
            lhs: bm,
            rhs: bu,
        });
        b.output = out_b;

        let ca = canonicalize(&a);
        let cb = canonicalize(&b);
        assert_eq!(
            ca.hash, cb.hash,
            "algebraically identical ASTs must share canonical hash"
        );
        assert!(ca.rewrites_applied >= 3);
        assert!(ca.dead_nodes_pruned >= 1);
        assert_eq!(ca.graph.nodes.len(), 3);
    }

    #[test]
    fn stability_contract_rejects_unsafe_exp_unguarded_div_and_exploding_radius() {
        // 1. Unbounded exp(+x)
        let mut g1 = InventGraph::new("bad_exp", InventDomain::SequenceMixer, sample_inputs());
        let u = g1.push_node(MathExpr::Input(0));
        let e = g1.push_node(MathExpr::Unary {
            op: UnaryMathOp::UnsafeExp,
            arg: u,
        });
        g1.output = e;
        assert!(matches!(
            verify_stability_contract(&g1, StabilityLimits::default()),
            Err(StabilityError::UnboundedExponential { .. })
        ));

        // 2. Unguarded division
        let mut g2 = InventGraph::new("bad_div", InventDomain::SequenceMixer, sample_inputs());
        let u2 = g2.push_node(MathExpr::Input(0));
        let m2 = g2.push_node(MathExpr::Input(1));
        let d2 = g2.push_node(MathExpr::Binary {
            op: BinaryMathOp::UnsafeDiv,
            lhs: u2,
            rhs: m2,
        });
        g2.output = d2;
        assert!(matches!(
            verify_stability_contract(&g2, StabilityLimits::default()),
            Err(StabilityError::UnguardedDivision { .. })
        ));

        // 3. Exploding spectral radius > 1.0
        let mut g3 = InventGraph::new("bad_rad", InventDomain::SequenceMixer, sample_inputs());
        let u3 = g3.push_node(MathExpr::Input(0));
        g3.output = u3;
        g3.declared_spectral_radius = 1.25;
        assert!(matches!(
            verify_stability_contract(&g3, StabilityLimits::default()),
            Err(StabilityError::ExplodingSpectralRadius { .. })
        ));
    }

    #[test]
    fn emits_and_verifies_tensor_ir_for_all_seed_families_and_mutations() {
        let mut search = MapElitesSearch::new(InventDomain::SequenceMixer, 7701);
        let seeds = search.seed_population();
        let dims = MicroBenchDims::default();
        let mut compiled = 0usize;
        for _ in 0..32 {
            if let Some((graph, _hash, _arm)) = search.propose_next(&seeds) {
                let (src, module) =
                    compile_invent_graph(&graph, dims).expect("must emit verified IR");
                assert!(src.contains("fn invent_loss"));
                assert!(module.find_function("invent_loss").is_some());
                compiled += 1;
            }
        }
        assert_eq!(
            compiled, 32,
            "all 32 distinct mutated ASTs must compile to verified TensorIR"
        );
    }
}
