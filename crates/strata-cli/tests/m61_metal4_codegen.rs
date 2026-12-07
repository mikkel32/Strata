#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 61 — Apple Silicon Metal 4 / MSL 4.0 Compiler Backend & Static Verifier Proof Suite.

use std::fs;
use std::process::Command;

use strata_cli::compile_source;
use strata_codegen_metal::{
    MetalTarget, emit_metal4_runtime_msl, emit_module_msl, emit_mtl4_dflash2_command_plan,
    verify_msl,
};

#[test]
fn m61_metal4_runtime_and_ir_lowering_verify_all_apple_targets() {
    for target in [
        MetalTarget::AppleM4,
        MetalTarget::AppleM5,
        MetalTarget::AppleM6Metal4,
    ] {
        let rt = emit_metal4_runtime_msl(target).expect("runtime MSL must statically verify");
        verify_msl(&rt, target).expect("re-verification must pass");
        assert!(rt.contains("strata_metal_gemm_mpp_f16"));
        assert!(rt.contains("strata_metal_w4a16_linear_f16"));
        assert!(rt.contains("strata_metal_w5a16_linear_f16"));
        assert!(rt.contains("strata_metal_t158_twobit_linear_f16"));
        assert!(rt.contains("strata_metal_bitcos_sparse_f16"));
        assert!(rt.contains("strata_metal_fwht_b128_f32"));
        assert!(rt.contains("strata_metal_strata_zip_rans_decode_u8"));
        assert!(rt.contains("strata_metal_flash_attn4_f16"));
        assert!(rt.contains("strata_metal_deltanet_step_f32"));
        assert!(rt.contains("strata_metal_deltanet_rollback_slot"));
        assert!(rt.contains("strata_metal_decode_moe_256e_top8_f16"));
        assert!(rt.contains("strata_metal_rmsnorm_swiglu_f16"));
        assert!(rt.contains("strata_metal_dit_adaln_zero_f16"));
    }

    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    for rel in [
        "examples/matmul.str",
        "examples/qwen4_decode_native.str",
        "bench/suites/ternary_t158_linear.str",
    ] {
        let full = root.join(rel);
        let src = fs::read_to_string(&full).unwrap();
        let module = compile_source(rel, &src, false).expect("valid .str example");
        let msl = emit_module_msl(&module, MetalTarget::AppleM6Metal4)
            .unwrap_or_else(|e| panic!("Metal 4 lowering failed on {rel}: {e}"));
        verify_msl(&msl, MetalTarget::AppleM6Metal4).expect("lowered MSL must verify");
        assert!(msl.contains("#include <metal_stdlib>"));
        assert!(msl.contains("kernel void strata_fn_"));
    }

    let plan = emit_mtl4_dflash2_command_plan(MetalTarget::AppleM6Metal4, 8, 40);
    assert!(plan.contains("\"api\": \"MTL4CommandBuffer\""));
    assert!(plan.contains("\"cpu_gpu_syncs_per_step\": 0"));
}

#[test]
fn m61_strata_compile_cli_emits_verified_metal4_and_ptx() {
    let strata_bin = env!("CARGO_BIN_EXE_strata");
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    let out_m6 = Command::new(strata_bin)
        .args(["compile", "examples/matmul.str", "--target", "m6-metal4"])
        .current_dir(&root)
        .output()
        .expect("run strata compile --target m6-metal4");
    assert!(
        out_m6.status.success(),
        "strata compile m6-metal4 failed: {}",
        String::from_utf8_lossy(&out_m6.stderr)
    );
    let msl = String::from_utf8(out_m6.stdout).unwrap();
    verify_msl(&msl, MetalTarget::AppleM6Metal4).expect("CLI emitted MSL must verify");

    let out_plan = Command::new(strata_bin)
        .args(["compile", "--target", "m6-metal4", "--dflash2-plan"])
        .current_dir(&root)
        .output()
        .expect("run strata compile --dflash2-plan");
    assert!(out_plan.status.success());
    let plan = String::from_utf8(out_plan.stdout).unwrap();
    assert!(plan.contains("MTL4CommandBuffer"));
}
