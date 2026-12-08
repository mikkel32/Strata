//! Milestone 74 — Hard Gate M74-A: Compiler-Level Automatic VRAM Virtualization (`@vram_budget`).
//!
//! Proves end-to-end on real NVIDIA silicon (RTX 2070 SUPER):
//! 1. `@vram_budget(768 KiB)` parses, formats round-trip, typechecks, and lowers cleanly into
//!    `strata_ir::Function::vram_cap_bytes`.
//! 2. `strata_opt::virtualize_vram` automatically detects that `examples/oversized_virtualized.str`
//!    (`8` residual MLP layers at `M=64, D=256`, raw footprint `> 2.5 MiB`) exceeds its `768 KiB`
//!    budget, engages `BitReversibleO1` activation bounding + 2-slot double-buffered
//!    `HostPinned <-> HBM` `AsyncCopy` prefetch/evict edges + `strata-zip` hooks + async CPU
//!    optimizer offload nodes, and passes `strata_ir::verify`.
//! 3. `strata_runtime::vram_virtual_exec::run_virtualized_schedule_gpu` executes the compiled
//!    schedule LIVE on GPU using distinct Pinned Host RAM allocations (`aliased_bytes == 0`),
//!    achieving `live_peak_vram_bytes <= budget_bytes < raw_peak_vram_bytes` AND exact numerical
//!    parity (`<= 1e-4`) against BOTH FP32 and FP64 CPU golden oracles!
//! 4. Rejects impossible budgets (`< 1` layer slab) with a typed `VramVirtualizeError::BudgetTooSmall`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use strata_codegen_cpu::{TensorData, TensorValue, run_function, run_function_f64};
use strata_ir::{lower_program, verify as verify_ir};
use strata_opt::{
    ActivationVirtualStrategy, AsyncCopyDirection, ResidencyTier, VramVirtualizeError,
    VramVirtualizeOptions, virtualize_vram,
};
use strata_runtime::CudaSession;
use strata_runtime::vram_virtual_exec::run_virtualized_schedule_gpu;
use strata_syntax::{format_program, parse};
use strata_types::{MemoryTier, check_program};

fn deterministic_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> TensorValue {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut data = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 33) as f32) / (u32::MAX as f32);
        data.push((u * 2.0 - 1.0) * scale);
    }
    TensorValue {
        shape: vec![rows, cols],
        tier: MemoryTier::Hbm,
        data: TensorData::F32(data),
    }
}

#[test]
fn m74_a_automatic_vram_virtualization_end_to_end_gpu_and_cpu_parity() {
    let example_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("examples")
        .join("oversized_virtualized.str");
    let src =
        std::fs::read_to_string(&example_path).expect("read examples/oversized_virtualized.str");

    // 1. Parse, format round-trip, typecheck, and lower!
    let ast = parse(&src).expect("oversized_virtualized.str must parse");
    let formatted = format_program(&ast);
    assert!(
        formatted.contains("@vram_budget(768 KiB)"),
        "formatter must round-trip `@vram_budget(768 KiB)`, got:\n{formatted}"
    );
    let ast_rt = parse(&formatted).expect("formatted output must re-parse cleanly");
    let typed = check_program(&ast_rt).expect("typecheck");
    let module = lower_program(&typed).expect("lower");
    assert!(verify_ir(&module).is_ok());

    let func = module
        .functions
        .iter()
        .find(|(_, f)| f.name == "deep_virtualized_mlp")
        .map(|(_, f)| f)
        .expect("deep_virtualized_mlp function");
    assert_eq!(func.vram_cap_bytes, Some(768 * 1024));

    // 2. Run `strata-opt::virtualize_vram` at `M=64, D=256` (raw > 2.5 MiB vs 768 KiB budget)!
    let mut dims = BTreeMap::new();
    dims.insert("M".to_owned(), 64);
    dims.insert("D".to_owned(), 256);

    let sched = virtualize_vram(
        &module,
        "deep_virtualized_mlp",
        &dims,
        VramVirtualizeOptions {
            is_training: true,
            ..VramVirtualizeOptions::default()
        },
    )
    .expect("virtualize_vram must succeed within 768 KiB budget");

    assert!(verify_ir(&sched.module).is_ok());
    assert!(
        sched.virtualization_engaged,
        "raw {} B > budget {} B must engage virtualization",
        sched.raw_peak_vram_bytes, sched.budget_bytes
    );
    assert_eq!(sched.budget_bytes, 768 * 1024);
    assert!(
        sched.raw_peak_vram_bytes > 2 * 1024 * 1024,
        "raw footprint must exceed 2 MiB, got {} B",
        sched.raw_peak_vram_bytes
    );
    assert!(
        sched.virtualized_peak_vram_bytes <= sched.budget_bytes,
        "compiler peak {} B must be <= budget {} B",
        sched.virtualized_peak_vram_bytes,
        sched.budget_bytes
    );
    assert_ne!(
        sched.activation_strategy,
        ActivationVirtualStrategy::Resident,
        "oversized model must engage O(1) activation bounding"
    );

    let streamed_count = sched
        .decisions
        .iter()
        .filter(|d| d.tier == ResidencyTier::HostPinnedStreamed)
        .count();
    let pinned_count = sched
        .decisions
        .iter()
        .filter(|d| d.tier == ResidencyTier::HbmPinned)
        .count();
    assert_eq!(streamed_count, 8, "all 8 weight matrices must stream");
    assert_eq!(
        pinned_count, 1,
        "input activation x_hbm must stay HBM-pinned"
    );

    let prefetch_edges = sched
        .async_copy_edges
        .iter()
        .filter(|e| e.direction == AsyncCopyDirection::HostPinnedToHbmPrefetch)
        .count();
    let evict_edges = sched
        .async_copy_edges
        .iter()
        .filter(|e| e.direction == AsyncCopyDirection::HbmToHostPinnedEvict)
        .count();
    assert_eq!(prefetch_edges, 8);
    assert_eq!(evict_edges, 8);
    assert_eq!(
        sched.cpu_optim_offload_nodes.len(),
        8,
        "training mode must schedule async CPU optimizer offload for all 8 streamed weights"
    );
    assert!(
        sched.strata_zip_enabled_edges > 0,
        "PCIe-bound M=64 GEMMs (AI=32 FLOP/B < 64) must auto-enable strata-zip hooks"
    );

    // 3. Negative diagnostic check: an impossibly tiny 128 KiB budget (< 1 weight matrix!) MUST fail cleanly!
    let err = virtualize_vram(
        &module,
        "deep_virtualized_mlp",
        &dims,
        VramVirtualizeOptions {
            explicit_budget_bytes: Some(128 * 1024),
            ..VramVirtualizeOptions::default()
        },
    )
    .expect_err("128 KiB budget cannot fit even 1 256 KiB weight matrix");
    assert!(
        matches!(err, VramVirtualizeError::BudgetTooSmall { .. }),
        "expected BudgetTooSmall, got {err:?}"
    );

    // 4. Construct deterministic inputs (`x` + `w0..w7`) and compute CPU FP32 + FP64 golden oracles!
    let mut args = Vec::with_capacity(9);
    args.push(deterministic_matrix(64, 256, 100, 0.5));
    for l in 0..8_u64 {
        args.push(deterministic_matrix(256, 256, 200 + l, 0.05));
    }
    let cpu_f32 = run_function(&module, "deep_virtualized_mlp", &args)
        .expect("CPU FP32 oracle")
        .to_f32_vec()
        .expect("cpu f32 vec");
    let cpu_f64 =
        run_function_f64(&module, "deep_virtualized_mlp", &args).expect("CPU FP64 oracle");
    assert_eq!(cpu_f32.len(), 64 * 256);
    assert_eq!(cpu_f64.len(), 64 * 256);

    // 5. Execute the compiler-virtualized schedule LIVE on RTX 2070 SUPER!
    let session =
        CudaSession::new(0).expect("CUDA device 0 must be available for M74-A live proof");
    let report = run_virtualized_schedule_gpu(&session, &sched, &args)
        .expect("live virtualized GPU execution must succeed");

    let gpu_f32 = report.result.to_f32_vec().expect("gpu f32 vec");
    assert_eq!(gpu_f32.len(), cpu_f32.len());

    let mut max_err_f32 = 0.0_f32;
    let mut max_err_f64 = 0.0_f64;
    for i in 0..gpu_f32.len() {
        let e32 = (gpu_f32[i] - cpu_f32[i]).abs();
        let e64 = (f64::from(gpu_f32[i]) - cpu_f64[i]).abs();
        if e32 > max_err_f32 {
            max_err_f32 = e32;
        }
        if e64 > max_err_f64 {
            max_err_f64 = e64;
        }
    }

    println!(
        "[M74-A LIVE GPU] device={} raw_vram={:.1} KiB budget={:.1} KiB compiler_pred={:.1} KiB live_gpu_peak={:.1} KiB pinned_host={:.1} KiB slab={}x{:.1} KiB prefetches={} launches={} aliased={} B max_err_f32={:.2e} max_err_f64={:.2e}",
        report.device_name,
        report.raw_peak_vram_bytes as f64 / 1024.0,
        report.budget_bytes as f64 / 1024.0,
        report.compiler_predicted_peak_vram_bytes as f64 / 1024.0,
        report.live_peak_vram_bytes as f64 / 1024.0,
        report.pinned_host_bytes as f64 / 1024.0,
        report.slab_slots,
        report.slab_slot_bytes as f64 / 1024.0,
        report.dma_prefetch_count,
        report.gpu_kernel_launches,
        report.integrity.aliased_bytes,
        max_err_f32,
        max_err_f64,
    );

    assert_eq!(
        report.integrity.aliased_bytes, 0,
        "zero aliased bytes required"
    );
    assert_eq!(
        report.slab_slots, 2,
        "must execute with 2-slot double-buffered slab"
    );
    assert_eq!(
        report.dma_prefetch_count, 8,
        "all 8 cold weights must DMA from pinned host"
    );
    assert!(
        report.live_peak_vram_bytes <= report.budget_bytes,
        "LIVE GPU peak VRAM {} B exceeded budget {} B!",
        report.live_peak_vram_bytes,
        report.budget_bytes
    );
    assert!(
        report.live_peak_vram_bytes * 3 < report.raw_peak_vram_bytes,
        "live virtualized peak {} B must be >3x smaller than raw {} B",
        report.live_peak_vram_bytes,
        report.raw_peak_vram_bytes
    );
    assert!(
        max_err_f32 <= 1e-4,
        "GPU vs CPU FP32 oracle error {max_err_f32:.3e} > 1e-4"
    );
    assert!(
        max_err_f64 <= 1e-4,
        "GPU vs CPU FP64 oracle error {max_err_f64:.3e} > 1e-4"
    );
}
