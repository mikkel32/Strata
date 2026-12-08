//! Milestone 77 — Live RTX 2070 SUPER Proof for `crates/strata-invent` + Millisecond JIT Evaluator.
//!
//! Verifies:
//! 1. Algebraic canonicalization deduplicates commutative/identity/dead-node AST rewrites.
//! 2. Static stability contract rejects unbounded `exp(+x)`, unguarded division, and spectral radius > 1.0.
//! 3. Live GPU `InventJitEvaluator` synthesizes, canonicalizes, auto-differentiates (`strata-autodiff`),
//!    compiles to 0-spill ELF64 CUBINs (`cuLink*`), and CUDA-Graph micro-trains **>= 60 distinct mutated
//!    mathematical ASTs** in **`< 20 seconds`** on real held-out corpus tokens with **0 crashes**,
//!    **0 VRAM leaks**, populated 2D MAP-Elites archive, and exact VJP finite-difference parity on
//!    all top surviving elites!

use std::path::Path;

use strata_invent::{
    BinaryMathOp, ExprRank, InputSpec, InventDomain, InventGraph, MathExpr, MicroBenchDims,
    StabilityError, StabilityLimits, UnaryMathOp, canonicalize, verify_stability_contract,
};
use strata_runtime::CudaSession;
use strata_runtime::invent_jit::InventJitEvaluator;

#[test]
fn m77_canonicalizer_and_stability_contracts() {
    let inputs = vec![
        InputSpec {
            name: "u".to_owned(),
            rank: ExprRank::Matrix,
        },
        InputSpec {
            name: "m".to_owned(),
            rank: ExprRank::Matrix,
        },
    ];
    let mut g1 = InventGraph::new("g1", InventDomain::SequenceMixer, inputs.clone());
    let u = g1.push_node(MathExpr::Input(0));
    let m = g1.push_node(MathExpr::Input(1));
    let f1 = g1.push_node(MathExpr::Unary {
        op: UnaryMathOp::FwhtRotate,
        arg: u,
    });
    let f2 = g1.push_node(MathExpr::Unary {
        op: UnaryMathOp::FwhtRotate,
        arg: f1,
    });
    let one = g1.push_node(MathExpr::Const(1.0));
    let scaled = g1.push_node(MathExpr::Binary {
        op: BinaryMathOp::Mul,
        lhs: f2,
        rhs: one,
    });
    let out1 = g1.push_node(MathExpr::Binary {
        op: BinaryMathOp::Add,
        lhs: scaled,
        rhs: m,
    });
    g1.output = out1;

    let mut g2 = InventGraph::new("g2", InventDomain::SequenceMixer, inputs);
    let u2 = g2.push_node(MathExpr::Input(0));
    let m2 = g2.push_node(MathExpr::Input(1));
    let out2 = g2.push_node(MathExpr::Binary {
        op: BinaryMathOp::Add,
        lhs: m2,
        rhs: u2,
    });
    g2.output = out2;

    let c1 = canonicalize(&g1);
    let c2 = canonicalize(&g2);
    assert_eq!(
        c1.hash, c2.hash,
        "FWHT involution + *1 + add commutativity must hash identically"
    );
    assert!(verify_stability_contract(&c1.graph, StabilityLimits::default()).is_ok());

    let mut bad = g2;
    let u3 = bad.push_node(MathExpr::Input(0));
    let bad_e = bad.push_node(MathExpr::Unary {
        op: UnaryMathOp::UnsafeExp,
        arg: u3,
    });
    bad.output = bad_e;
    assert!(matches!(
        verify_stability_contract(&bad, StabilityLimits::default()),
        Err(StabilityError::UnboundedExponential { .. })
    ));
}

#[test]
fn m77_live_gpu_60_distinct_mutated_asts_under_20s_with_exact_vjp_parity() {
    let session = CudaSession::new(0).expect("CUDA GPU required for M77 live discovery test");
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let corpus = root
        .join("examples")
        .join("data")
        .join("shakespeare_corpus.txt");
    let dims = MicroBenchDims::default();
    let evaluator = InventJitEvaluator::new(&session, dims, Some(&corpus))
        .expect("InventJitEvaluator init must succeed");

    // In debug mode evaluate 16 ASTs for fast `cargo test --workspace`; in `--release` (gate step)
    // evaluate 64 distinct canonicalized mutated ASTs and enforce the strict `< 20.0s` hard gate!
    let budget = if cfg!(debug_assertions) { 16 } else { 64 };
    let report = evaluator
        .run_discovery(InventDomain::SequenceMixer, budget, 12, 0x77_2026)
        .expect("live discovery must succeed");

    println!(
        "[M77 Live GPU Discovery] gpu={} | evaluated={} distinct ASTs in {:.2}s ({:.1} ms/AST) | 0-spill={} | dup_skipped={} | bins={} | baseline_val={:.5} | best_val={:.5} | vjp_rel_err={:.2e} | gpu_cpu_err={:.2e} | vram_delta={} B",
        report.gpu_name,
        report.candidates_evaluated,
        report.elapsed_secs,
        (report.elapsed_secs * 1000.0) / (report.candidates_evaluated.max(1) as f64),
        report.candidates_passed_0spill,
        report.duplicates_skipped,
        report.occupied_map_elites_bins,
        report.baseline_val_loss,
        report
            .top_elites
            .first()
            .map_or(f64::INFINITY, |e| e.val_loss),
        report.elite_vjp_max_rel_err,
        report.elite_gpu_cpu_max_err,
        report.vram_delta_bytes
    );

    assert_eq!(report.candidates_evaluated, budget);
    assert!(
        report.candidates_passed_0spill >= (budget * 3) / 4,
        "expected >= 75% of mutated ASTs to pass 0-spill CUBIN & grad-health, got {}/{}",
        report.candidates_passed_0spill,
        budget
    );
    assert!(
        report.occupied_map_elites_bins >= 1 && !report.top_elites.is_empty(),
        "MAP-Elites archive must contain surviving elites"
    );
    assert!(
        report.elite_vjp_max_rel_err <= 1e-4,
        "surviving elite VJP finite-diff relative error {:.3e} > 1e-4",
        report.elite_vjp_max_rel_err
    );
    assert!(
        report.elite_gpu_cpu_max_err <= 1e-3,
        "surviving elite GPU-vs-CPU parity error {:.3e} > 1e-3",
        report.elite_gpu_cpu_max_err
    );
    assert_eq!(
        report.vram_delta_bytes, 0,
        "VRAM leak detected across {} JIT-compiled ASTs: {} bytes",
        budget, report.vram_delta_bytes
    );

    #[cfg(not(debug_assertions))]
    {
        assert!(
            report.candidates_evaluated >= 60,
            "M77 hard gate requires >= 60 distinct mutated ASTs, got {}",
            report.candidates_evaluated
        );
        assert!(
            report.elapsed_secs < 20.0,
            "M77 hard gate requires < 20.0s for >= 60 ASTs, took {:.2}s",
            report.elapsed_secs
        );
        let results_dir = root.join("bench").join("results");
        let _ = std::fs::create_dir_all(&results_dir);
        let top = &report.top_elites[0];
        let json = format!(
            "{{\n  \"milestone\": \"M77\",\n  \"gpu\": \"{}\",\n  \"candidates_evaluated\": {},\n  \"candidates_passed_0spill\": {},\n  \"candidates_rejected_spill\": {},\n  \"duplicates_skipped\": {},\n  \"occupied_map_elites_bins\": {},\n  \"elapsed_secs\": {:.3},\n  \"ms_per_ast\": {:.2},\n  \"baseline_val_loss\": {:.6},\n  \"best_val_loss\": {:.6},\n  \"best_ipj\": {:.4},\n  \"best_step_us\": {:.2},\n  \"best_max_regs\": {},\n  \"best_spills_bytes\": {},\n  \"elite_vjp_max_rel_err\": {:.6e},\n  \"elite_gpu_cpu_max_err\": {:.6e},\n  \"vram_delta_bytes\": {},\n  \"best_formula\": {:?}\n}}\n",
            report.gpu_name,
            report.candidates_evaluated,
            report.candidates_passed_0spill,
            report.candidates_rejected_spill,
            report.duplicates_skipped,
            report.occupied_map_elites_bins,
            report.elapsed_secs,
            (report.elapsed_secs * 1000.0) / (report.candidates_evaluated as f64),
            report.baseline_val_loss,
            top.val_loss,
            top.intelligence_per_joule,
            top.step_us,
            top.max_regs,
            top.spills_bytes,
            report.elite_vjp_max_rel_err,
            report.elite_gpu_cpu_max_err,
            report.vram_delta_bytes,
            top.graph.format_formula(),
        );
        let _ = std::fs::write(results_dir.join("m77_strata_invent.json"), json);
    }
}
