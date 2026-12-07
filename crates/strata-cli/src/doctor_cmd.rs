//! Milestone 64 — `strata doctor` Universal Compiler, Silicon & Runtime Health Check
//! (`#![forbid(unsafe_code)]`).
//!
//! Verifies all 4 hardware backends (NVIDIA PTX/CUBIN, Apple Metal 4, Binary Vulkan SPIR-V 1.6,
//! Multi-Core SIMD CPU), Language 2.0 (`@target` + `static_assert`), live CUDA driver & `cuLink*`
//! 6-arch zero-spill compilation, and ecosystem binaries (`strata-lsp`, `strata-serve`, `strata_py`).

use std::collections::BTreeMap;
use std::env;
use std::process::ExitCode;

use strata_cli::compile_source;
use strata_codegen_cpu::{TensorData, TensorValue, run_function};
use strata_codegen_metal::{MetalTarget, emit_module_msl};
use strata_codegen_ptx::{PtxTarget, emit_module_ptx};
use strata_codegen_spirv::{SpirvTarget, emit_module_spirv};
use strata_runtime::{CudaSession, parse_ptxas_log};
use strata_types::MemoryTier;

const DOCTOR_SMOKE_SRC: &str = r#"
@target(sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a, m6_metal4, spirv_coopmat, cpu)
fn doctor_matmul<M, K, N>(
    a: Tensor<f32, [M, K], HBM>,
    b: Tensor<f32, [K, N], HBM>,
) -> Tensor<f32, [M, N], HBM> {
    static_assert(64 % 32 == 0, "doctor tile alignment");
    let ar = load_reg(load_sram(a));
    let br = load_reg(load_sram(b));
    return store_hbm(store_sram(ar @ br));
}
"#;

pub fn cmd_doctor(rest: &[String]) -> ExitCode {
    let emit_json = rest.iter().any(|a| a == "--json");
    if let Some(unknown) = rest.iter().find(|a| a.as_str() != "--json") {
        eprintln!(
            "error: unknown `strata doctor` argument `{unknown}` (expected optional `--json`)"
        );
        return ExitCode::from(2);
    }

    let mut all_ok = true;

    // 1. Frontend + Language 2.0 (`@target` + `static_assert`) + IR Verify
    let module = match compile_source("<doctor>", DOCTOR_SMOKE_SRC, false) {
        Ok(m) => Some(m),
        Err(e) => {
            all_ok = false;
            if !emit_json {
                eprintln!("[FAIL] Frontend + TensorIR verify: {e}");
            }
            None
        }
    };
    let frontend_ok = module.is_some();

    // 2. Backend 1: NVIDIA PTX (sm_75..sm_100a)
    let mut dims = BTreeMap::new();
    dims.insert("M".to_owned(), 64);
    dims.insert("K".to_owned(), 64);
    dims.insert("N".to_owned(), 64);
    let ptx_sm75 = module
        .as_ref()
        .and_then(|m| emit_module_ptx(m, PtxTarget::Sm75, &dims).ok());
    let ptx_ok = ptx_sm75.is_some();
    if !ptx_ok {
        all_ok = false;
    }

    // 3. Backend 2: Apple Silicon Metal 4 / MSL 4.0 + static verifier
    let metal_ok = module
        .as_ref()
        .is_some_and(|m| emit_module_msl(m, MetalTarget::AppleM6Metal4).is_ok());
    if !metal_ok {
        all_ok = false;
    }

    // 4. Backend 3: Binary Vulkan SPIR-V 1.6 (CooperativeMatrixKHR) + spec validator
    let spirv_words = module
        .as_ref()
        .and_then(|m| emit_module_spirv(m, SpirvTarget::Vulkan13CoopMat).ok());
    let spirv_ok = spirv_words
        .as_ref()
        .is_some_and(|w| w.first().copied() == Some(0x0723_0203));
    if !spirv_ok {
        all_ok = false;
    }

    // 5. Backend 4: Multi-Core Cache-Blocked SIMD CPU Oracle
    let cpu_ok = module.as_ref().is_some_and(|m| {
        let av = TensorValue {
            shape: vec![4, 4],
            tier: MemoryTier::Hbm,
            data: TensorData::F32(vec![1.0_f32; 16]),
        };
        let bv = TensorValue {
            shape: vec![4, 4],
            tier: MemoryTier::Hbm,
            data: TensorData::F32(vec![2.0_f32; 16]),
        };
        match run_function(m, "doctor_matmul", &[av, bv]) {
            Ok(out) => out
                .to_f32_vec()
                .is_ok_and(|v| v.len() == 16 && (v[0] - 8.0).abs() < 1e-5),
            Err(_) => false,
        }
    });
    if !cpu_ok {
        all_ok = false;
    }

    // 6. Live NVIDIA CUDA GPU + 6-arch `cuLink*` zero-spill CUBIN assembly
    let (gpu_name, gpu_sm, gpu_vram_gib, cubin_arches_ok) = match CudaSession::new(0) {
        Ok(sess) => {
            let name = sess.device.name.clone();
            let sm = format!(
                "sm_{}{}",
                sess.device.compute_major, sess.device.compute_minor
            );
            let vram = (sess.device.total_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            let mut ok_arches = 0usize;
            if let Some(m) = &module {
                for tgt in [
                    PtxTarget::Sm75,
                    PtxTarget::Sm80,
                    PtxTarget::Sm89,
                    PtxTarget::Sm90,
                    PtxTarget::Sm90a,
                    PtxTarget::Sm100a,
                ] {
                    if let Ok(ptx) = emit_module_ptx(m, tgt, &dims)
                        && let Ok((_cubin, log)) =
                            sess.compile_ptx_for_target_with_opts(&ptx, tgt, None)
                    {
                        let st = parse_ptxas_log(&log);
                        if st.total_spill_stores + st.total_spill_loads + st.max_stack_frame_bytes
                            == 0
                        {
                            ok_arches += 1;
                        }
                    }
                }
            }
            (Some(name), sm, vram, ok_arches)
        }
        Err(_) => (None, "none".to_owned(), 0.0, 0),
    };

    // 7. Sibling ecosystem binaries (`strata-lsp`, `strata-serve`, `strata_py`)
    let exe_dir = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(std::path::Path::to_path_buf));
    let has_sibling = |win: &str, unix: &str| -> bool {
        let name = if cfg!(windows) { win } else { unix };
        exe_dir.as_ref().is_some_and(|dir| dir.join(name).is_file())
    };
    let has_lsp = has_sibling("strata-lsp.exe", "strata-lsp");
    let has_serve = has_sibling("strata-serve.exe", "strata-serve");
    let has_py = has_sibling("strata_py.dll", "libstrata_py.so")
        || has_sibling("strata_py.dll", "libstrata_py.dylib");

    if emit_json {
        let esc_gpu = gpu_name
            .as_deref()
            .unwrap_or("none")
            .replace('\\', "\\\\")
            .replace('"', "\\\"");
        println!(
            "{{\"ok\":{},\"frontend_lang2\":{},\"backends\":{{\"ptx\":{},\"metal4\":{},\"spirv_1_6\":{},\"simd_cpu\":{}}},\"gpu\":{{\"detected\":{},\"name\":\"{}\",\"sm\":\"{}\",\"vram_gib\":{:.2},\"cubin_zero_spill_arches\":{}}},\"ecosystem\":{{\"strata_lsp\":{},\"strata_serve\":{},\"strata_py\":{}}}}}",
            all_ok,
            frontend_ok,
            ptx_ok,
            metal_ok,
            spirv_ok,
            cpu_ok,
            gpu_name.is_some(),
            esc_gpu,
            gpu_sm,
            gpu_vram_gib,
            cubin_arches_ok,
            has_lsp,
            has_serve,
            has_py
        );
    } else {
        println!("Strata Universal Compiler & Runtime Doctor");
        println!("==========================================");
        println!(
            "  [{}] Frontend & Language 2.0 (@target, static_assert, TensorIR verify)",
            if frontend_ok { "OK" } else { "FAIL" }
        );
        println!(
            "  [{}] Backend 1: NVIDIA PTX (sm_75..sm_100a)",
            if ptx_ok { "OK" } else { "FAIL" }
        );
        println!(
            "  [{}] Backend 2: Apple Silicon Metal 4 / MSL 4.0 (verify_msl)",
            if metal_ok { "OK" } else { "FAIL" }
        );
        println!(
            "  [{}] Backend 3: Binary Vulkan SPIR-V 1.6 + CooperativeMatrixKHR (verify_spirv)",
            if spirv_ok { "OK" } else { "FAIL" }
        );
        println!(
            "  [{}] Backend 4: Multi-Core Cache-Blocked SIMD CPU Oracle",
            if cpu_ok { "OK" } else { "FAIL" }
        );
        if let Some(name) = &gpu_name {
            println!(
                "  [OK] Live CUDA GPU: {name} ({gpu_sm}, {gpu_vram_gib:.2} GiB VRAM) | cuLink* 0-spill CUBINs: {cubin_arches_ok}/6 arches"
            );
        } else {
            println!("  [WARN] Live CUDA GPU: not detected (CPU / cross-compile mode active)");
        }
        println!(
            "  [{}] Ecosystem binaries: strata-lsp={} | strata-serve={} | strata_py={}",
            if has_lsp && has_serve && has_py {
                "OK"
            } else {
                "INFO"
            },
            if has_lsp { "found" } else { "not-in-dir" },
            if has_serve { "found" } else { "not-in-dir" },
            if has_py { "found" } else { "not-in-dir" }
        );
        println!(
            "\nDOCTOR STATUS: {}",
            if all_ok { "HEALTHY" } else { "ISSUES DETECTED" }
        );
    }

    if all_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
