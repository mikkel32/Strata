#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 44 — Live Hardware Roofline & Stall Profiler (`strata profile`) Integration Tests.
//!
//! Verifies:
//! 1. Exact per-kernel `ptxas` / `cuLink*` CUBIN log parsing (`registers_used`, `smem`, `lmem`,
//!    `spill_stores`, `spill_loads`) and theoretical SM occupancy math.
//! 2. End-to-end `strata profile` CLI execution on `examples/matmul.str` (`512^3`) and
//!    `examples/dinov3_block_native.str` (`dinov3_vit_b16_loss`), confirming:
//!    - Live GPU `cuEventElapsedTime > 0`
//!    - Real `cuLink*` CUBIN `registers_used > 0` and `spill_bytes == 0`
//!    - Theoretical occupancy in `(0, 100]`
//!    - `% of total step` summing to ~100%
//!    - Automatic `< 45%` roofline stall diagnostic emission on low-utilization kernels!

use std::collections::BTreeMap;
use std::fs;
use std::process::Command;

use strata_cli::compile_source;
use strata_runtime::hw_probe::probe_live_hardware;
use strata_runtime::profiler::{
    compute_theoretical_occupancy, parse_ptxas_kernel_stats, profile_function_gpu,
};
use strata_runtime::{CudaSession, detect_cuda_devices};

#[test]
fn m44_ptxas_per_kernel_parser_and_occupancy_math() {
    let sample_log = "\
info    : Function properties for 'strata_tc_fused_0':
info    : used 88 registers, used 0 barriers, 0 stack, 24576 bytes smem, 396 bytes cmem[0], 0 bytes lmem
info    : Function properties for 'strata_elem_fused_1':
info    : used 24 registers, used 0 barriers, 0 stack, 0 bytes smem, 368 bytes cmem[0], 0 bytes lmem
";
    let parsed = parse_ptxas_kernel_stats(sample_log);
    assert_eq!(parsed.len(), 2);
    let k0 = parsed.get("strata_tc_fused_0").expect("k0");
    assert_eq!(k0.registers_used, 88);
    assert_eq!(k0.smem_bytes, 24576);
    assert_eq!(k0.lmem_bytes, 0);
    assert_eq!(k0.total_spill_bytes(), 0);

    let k1 = parsed.get("strata_elem_fused_1").expect("k1");
    assert_eq!(k1.registers_used, 24);
    assert_eq!(k1.smem_bytes, 0);

    // Verify real live occupancy calculation on the active GPU
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");
    let hw = probe_live_hardware(
        &session,
        std::path::Path::new(".strata-cache/hw_profile.json"),
        false,
    )
    .expect("live hw probe");
    let occ_tc = compute_theoretical_occupancy(&hw, 88, 24576, 128);
    let occ_elem = compute_theoretical_occupancy(&hw, 24, 0, 256);
    assert!(
        occ_tc > 0.0 && occ_tc <= 100.0,
        "TC occupancy out of range: {occ_tc}"
    );
    assert!(
        (50.0..=100.0).contains(&occ_elem),
        "elem occupancy too low: {occ_elem}"
    );
}

#[test]
fn live_gpu_m44_strata_profile_cli_and_stall_diagnostics() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");

    // 1. Direct Rust API profile on `examples/matmul.str` (512^3 -> triggers TC fusion + live timings!)
    let matmul_src = fs::read_to_string("../../examples/matmul.str").expect("read matmul.str");
    let matmul_mod =
        compile_source("examples/matmul.str", &matmul_src, false).expect("compile matmul.str");
    let mut dims = BTreeMap::new();
    dims.insert("M".to_owned(), 512);
    dims.insert("K".to_owned(), 512);
    dims.insert("N".to_owned(), 512);
    let rep = profile_function_gpu(&session, &matmul_mod, "matmul_relu_f32", &dims, 5)
        .expect("profile matmul_relu_f32");
    assert!(rep.probed_tc_tflops > 1.0, "probed TC ceiling missing");
    assert!(rep.probed_hbm_gb_s > 50.0, "probed HBM ceiling missing");
    assert!(rep.median_step_ms > 0.0, "step ms must be positive");
    assert!(!rep.kernels.is_empty(), "expected >= 1 profiled kernel");
    let pct_sum: f64 = rep.kernels.iter().map(|k| k.pct_of_step).sum();
    assert!(
        (pct_sum - 100.0).abs() <= 1.0,
        "pct_of_step sum should be ~100%, got {pct_sum:.2}%"
    );
    let has_reg_info = rep.kernels.iter().any(|k| k.registers_used > 0);
    assert!(has_reg_info, "expected real cuLink* register counts > 0");
    for k in &rep.kernels {
        assert_eq!(
            k.spill_bytes, 0,
            "kernel `{}` spilled {}B!",
            k.name, k.spill_bytes
        );
        assert!(
            k.theoretical_occupancy_pct > 0.0 && k.theoretical_occupancy_pct <= 100.0,
            "invalid occupancy for `{}`: {}",
            k.name,
            k.theoretical_occupancy_pct
        );
        if k.roofline_util_pct < 45.0 {
            assert!(
                k.stall_diagnostic.is_some(),
                "kernel `{}` at {:.1}% util (< 45%) MUST emit stall diagnostic!",
                k.name,
                k.roofline_util_pct
            );
        }
    }
    let json_text = rep.to_json();
    assert!(json_text.contains("\"probed_tc_tflops\""));
    assert!(json_text.contains("\"registers_used\""));
    assert!(json_text.contains("\"roofline_util_pct\""));

    // 2. Profile pure `.str` 8-layer ViT-B/16 DINOv3 (`examples/dinov3_block_native.str`) via CLI!
    let strata_exe = env!("CARGO_BIN_EXE_strata");
    let out = Command::new(strata_exe)
        .current_dir("../..")
        .args([
            "profile",
            "examples/dinov3_block_native.str",
            "--fn",
            "dinov3_vit_b16_loss",
            "--iters",
            "3",
            "--json",
        ])
        .output()
        .expect("run strata profile");
    assert!(
        out.status.success(),
        "strata profile failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("\"fn_name\": \"dinov3_vit_b16_loss\""),
        "missing fn_name in CLI JSON:\n{stdout}"
    );
    assert!(
        stdout.contains("\"fused_tc_clusters\":"),
        "missing fused_tc_clusters in CLI JSON:\n{stdout}"
    );
    assert!(
        stdout.contains("[STALL <45%]"),
        "expected automatic <45% stall diagnostic on small-op kernels in ViT block:\n{stdout}"
    );

    // Also verify human-readable table output works cleanly
    let out_tbl = Command::new(strata_exe)
        .current_dir("../..")
        .args([
            "profile",
            "examples/matmul.str",
            "--fn",
            "matmul_relu_f32",
            "--dims",
            "M=512,K=512,N=512",
            "--iters",
            "3",
        ])
        .output()
        .expect("run strata profile table");
    assert!(
        out_tbl.status.success(),
        "strata profile table failed: {}",
        String::from_utf8_lossy(&out_tbl.stderr)
    );
    let tbl = String::from_utf8_lossy(&out_tbl.stdout);
    assert!(tbl.contains("STRATA HARDWARE ROOFLINE & STALL PROFILER"));
    assert!(tbl.contains("Probed Ceilings"));
    eprintln!("\n{tbl}");
}
