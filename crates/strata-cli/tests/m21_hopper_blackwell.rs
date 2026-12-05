#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 21 Verification:
//! 1. Hopper (`sm_90a`, PTX 8.5) `wgmma.mma_async` + TMA `cp.async.bulk.tensor.2d` + `mbarrier`
//!    code generation, strict structural verification, and real NVIDIA `ptxas` (`cuLink*`) ELF64 CUBIN proof.
//! 2. Blackwell (`sm_100a`, PTX 8.7) 5th-gen `tcgen05` + `TMEM` + block-scaled `mxf4`/`nvf4`
//!    code generation, strict structural verification (including TMEM leak detection), and real
//!    NVIDIA `ptxas` (`cuLink*`) ELF64 CUBIN proof.
//! 3. First-class `TMEM` memory tier end-to-end (lexer -> parser -> formatter -> typechecker ->
//!    TensorIR -> CPU oracle -> B200 roofline -> A100/H100 rejection -> PTX target gating).

use std::collections::BTreeMap;

use strata_codegen_cpu::{TensorData, TensorValue, run_function};
use strata_codegen_ptx::{
    PtxTarget, emit_blackwell_sm100a_ptx, emit_hopper_sm90a_ptx, emit_module_ptx, verify_ptx,
};
use strata_ir::lower_program;
use strata_roofline::{GpuTarget, RooflineError, analyze_function};
use strata_runtime::{CudaSession, detect_cuda_devices, parse_ptxas_log};
use strata_syntax::{format_source, parse};
use strata_types::{DType, MemoryTier, check_program};

fn compile_str(src: &str) -> strata_ir::Module {
    let ast = parse(src).expect("parse");
    let typed = check_program(&ast).expect("typecheck");
    lower_program(&typed).expect("lower")
}

#[test]
fn m21_hopper_sm90a_and_blackwell_sm100a_verifier_invariants() {
    let sm90a_ptx = emit_hopper_sm90a_ptx(PtxTarget::Sm90a).expect("emit sm_90a PTX");
    verify_ptx(&sm90a_ptx, PtxTarget::Sm90a).expect("sm_90a PTX verifies");
    assert!(sm90a_ptx.contains(".version 8.5"));
    assert!(sm90a_ptx.contains(".target sm_90a"));
    assert!(sm90a_ptx.contains("cp.async.bulk.tensor.2d"));
    assert!(sm90a_ptx.contains("mbarrier.arrive.expect_tx"));
    assert!(sm90a_ptx.contains("wgmma.fence.sync.aligned;"));
    assert!(sm90a_ptx.contains("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16"));
    assert!(sm90a_ptx.contains("wgmma.commit_group.sync.aligned;"));
    assert!(sm90a_ptx.contains("wgmma.wait_group.sync.aligned 0;"));
    assert!(sm90a_ptx.contains("lop3.b32"));
    // Zero slow integer div/rem in Hopper t1.58 wgmma path.
    for (idx, line) in sm90a_ptx.lines().enumerate() {
        let code = line.split("//").next().unwrap_or("").trim();
        assert!(
            !code.starts_with("div.") && !code.starts_with("rem."),
            "sm_90a line {}: unexpected div/rem `{code}`",
            idx + 1
        );
    }

    let sm100a_ptx = emit_blackwell_sm100a_ptx(PtxTarget::Sm100a).expect("emit sm_100a PTX");
    verify_ptx(&sm100a_ptx, PtxTarget::Sm100a).expect("sm_100a PTX verifies");
    assert!(sm100a_ptx.contains(".version 8.7"));
    assert!(sm100a_ptx.contains(".target sm_100a"));
    assert!(sm100a_ptx.contains("tcgen05.alloc.cta_group::1"));
    assert!(sm100a_ptx.contains("tcgen05.mma.cta_group::1.kind::f16"));
    assert!(sm100a_ptx.contains("tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale"));
    assert!(sm100a_ptx.contains("tcgen05.ld.sync.aligned"));
    assert!(sm100a_ptx.contains("tcgen05.wait::ld.sync.aligned"));
    assert!(sm100a_ptx.contains("tcgen05.dealloc.cta_group::1"));

    // Negative verifier tests:
    // 1. wgmma illegal on sm_80 and non-accelerated sm_90
    let bad_wgmma_target = r#"
.version 8.3
.target sm_90
.address_size 64
.visible .entry bad_wgmma() {
    .reg .u64 %rd<2>;
    .reg .f32 %fd<4>;
    mov.u64 %rd0, 0;
    mov.u64 %rd1, 0;
    mov.f32 %fd0, 0f00000000;
    mov.f32 %fd1, 0f00000000;
    mov.f32 %fd2, 0f00000000;
    mov.f32 %fd3, 0f00000000;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fd0, %fd1, %fd2, %fd3}, %rd0, %rd1, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
    ret;
}
"#;
    let errs = verify_ptx(bad_wgmma_target, PtxTarget::Sm90).expect_err("wgmma must fail on sm_90");
    let joined = errs
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("sm_90a"), "got: {joined}");

    // 2. Missing wgmma.fence + predicated wgmma.mma_async rejected on sm_90a
    let bad_wgmma_fence = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bad_wgmma_fence() {
    .reg .pred %p<2>;
    .reg .u32 %r<2>;
    .reg .u64 %rd<2>;
    .reg .f32 %fd<4>;
    mov.u32 %r0, 1;
    setp.eq.u32 %p0, %r0, 1;
    mov.u64 %rd0, 0;
    mov.u64 %rd1, 0;
    mov.f32 %fd0, 0f00000000;
    mov.f32 %fd1, 0f00000000;
    mov.f32 %fd2, 0f00000000;
    mov.f32 %fd3, 0f00000000;
    @%p0 wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fd0, %fd1, %fd2, %fd3}, %rd0, %rd1, 1, 1, 1, 0, 0;
    ret;
}
"#;
    let errs = verify_ptx(bad_wgmma_fence, PtxTarget::Sm90a).expect_err("must reject");
    let joined = errs
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("predicated `wgmma"), "got: {joined}");
    assert!(joined.contains("wgmma.fence"), "got: {joined}");
    assert!(
        joined.contains("uncommitted or unawaited `wgmma.mma_async`"),
        "got: {joined}"
    );

    // 3. Blackwell tcgen05 rejected on sm_90a, and leaked TMEM (missing tcgen05.dealloc) rejected on sm_100a
    let bad_tmem_leak = r#"
.version 8.7
.target sm_100a
.address_size 64
.visible .entry leak_tmem() {
    .reg .u32 %r<4>;
    .shared .align 4 .u32 smem_t[1];
    mov.u32 %r0, 0;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], 64;
    ret;
}
"#;
    let errs = verify_ptx(bad_tmem_leak, PtxTarget::Sm100a).expect_err("TMEM leak must fail");
    let joined = errs
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("tcgen05.dealloc"), "got: {joined}");

    let bad_tcgen05_on_hopper = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bad_tc() {
    .reg .u32 %r<2>;
    mov.u32 %r0, 0;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], 64;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r0, 64;
    ret;
}
"#;
    let errs =
        verify_ptx(bad_tcgen05_on_hopper, PtxTarget::Sm90a).expect_err("tcgen05 must fail sm_90a");
    let joined = errs
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("sm_100a"), "got: {joined}");
}

#[test]
fn m21_real_nvidia_ptxas_cubin_compilation_sm90a_and_sm100a() {
    let devs = detect_cuda_devices().expect("CUDA driver must be present");
    let dev = devs.first().expect("at least one CUDA GPU");
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

    // 1. Hopper sm_90a: TMA cp.async.bulk.tensor.2d + mbarrier + wgmma.mma_async (bf16 & t1.58)
    let sm90a_ptx = emit_hopper_sm90a_ptx(PtxTarget::Sm90a).expect("emit sm_90a PTX");
    let (cubin_90a, log_90a) = session
        .compile_ptx_for_target_with_log(&sm90a_ptx, PtxTarget::Sm90a)
        .expect("NVIDIA ptxas MUST compile Hopper sm_90a wgmma+TMA PTX to ELF64 CUBIN");
    assert!(
        cubin_90a.starts_with(b"\x7fELF"),
        "sm_90a output must be genuine ELF64 CUBIN"
    );
    let stats_90a = parse_ptxas_log(&log_90a);
    eprintln!(
        "[M21 REAL PTXAS sm_90a] CUBIN={} B | kernels={} | max_regs={} | spill_st={} spill_ld={}\n{}",
        cubin_90a.len(),
        stats_90a.kernels_compiled,
        stats_90a.max_registers,
        stats_90a.total_spill_stores,
        stats_90a.total_spill_loads,
        log_90a.trim()
    );
    assert!(
        stats_90a.kernels_compiled >= 2 && stats_90a.max_registers > 0,
        "expected >=2 compiled sm_90a kernels with nonzero registers, got {stats_90a:?}"
    );
    assert_eq!(
        stats_90a.total_spill_stores + stats_90a.total_spill_loads,
        0,
        "Hopper sm_90a kernels must have 0 bytes register spill!"
    );

    // 2. Blackwell sm_100a: tcgen05.alloc + tcgen05.mma (f16 & mxf4nvf4 block_scale) + TMEM + tcgen05.dealloc
    let sm100a_ptx = emit_blackwell_sm100a_ptx(PtxTarget::Sm100a).expect("emit sm_100a PTX");
    let (cubin_100a, log_100a) = session
        .compile_ptx_for_target_with_log(&sm100a_ptx, PtxTarget::Sm100a)
        .expect("NVIDIA ptxas MUST compile Blackwell sm_100a tcgen05+TMEM+mxf4 PTX to ELF64 CUBIN");
    assert!(
        cubin_100a.starts_with(b"\x7fELF"),
        "sm_100a output must be genuine ELF64 CUBIN"
    );
    let stats_100a = parse_ptxas_log(&log_100a);
    eprintln!(
        "[M21 REAL PTXAS sm_100a] CUBIN={} B | kernels={} | max_regs={} | spill_st={} spill_ld={}\n{}",
        cubin_100a.len(),
        stats_100a.kernels_compiled,
        stats_100a.max_registers,
        stats_100a.total_spill_stores,
        stats_100a.total_spill_loads,
        log_100a.trim()
    );
    assert!(
        stats_100a.kernels_compiled >= 2 && stats_100a.max_registers > 0,
        "expected >=2 compiled sm_100a kernels with nonzero registers, got {stats_100a:?}"
    );
    assert_eq!(
        stats_100a.total_spill_stores + stats_100a.total_spill_loads,
        0,
        "Blackwell sm_100a kernels must have 0 bytes register spill!"
    );

    // 3. End-to-end `emit_module_ptx` on a real `.str` program targeting sm_90a and sm_100a -> real CUBINs!
    let src = r#"
        fn blackwell_tmem_gemm(
            a: Tensor<bf16, [64, 64], HBM>,
            b: Tensor<bf16, [64, 64], HBM>,
        ) -> Tensor<bf16, [64, 64], HBM> {
            let a_t = load_tmem(load_sram(a));
            let b_t = load_tmem(load_sram(b));
            let c_reg = matmul(load_reg(a_t), load_reg(b_t));
            let c_tmem = store_tmem(c_reg);
            return store_hbm(store_sram(c_tmem));
        }
    "#;
    let module = compile_str(src);
    // Must reject TMEM module on sm_80 and sm_90a!
    let err_80 = emit_module_ptx(&module, PtxTarget::Sm80, &BTreeMap::new())
        .expect_err("TMEM module must fail on sm_80");
    assert!(err_80.to_string().contains("sm_100a"), "got: {err_80}");
    let err_90a = emit_module_ptx(&module, PtxTarget::Sm90a, &BTreeMap::new())
        .expect_err("TMEM module must fail on sm_90a");
    assert!(err_90a.to_string().contains("sm_100a"), "got: {err_90a}");

    // Must compile cleanly to sm_100a PTX & real ELF64 CUBIN!
    let ptx_mod_100a =
        emit_module_ptx(&module, PtxTarget::Sm100a, &BTreeMap::new()).expect("emit sm_100a module");
    let (cubin_mod, _) = session
        .compile_ptx_for_target_with_log(&ptx_mod_100a, PtxTarget::Sm100a)
        .expect("real ptxas compile of TMEM module on sm_100a");
    assert!(cubin_mod.starts_with(b"\x7fELF"));
}

#[test]
fn m21_tmem_language_cpu_oracle_and_b200_roofline_analysis() {
    let src = r#"
        fn tmem_linear(
            x: Tensor<f32, [4, 4], HBM>,
            w: Tensor<f32, [4, 4], HBM>,
        ) -> Tensor<f32, [4, 4], HBM> {
            let xt: Tensor<f32, [4, 4], TMEM> = load_tmem(load_sram(x));
            let wt: Tensor<f32, [4, 4], TMEM> = load_tmem(load_sram(w));
            let acc_t: Tensor<f32, [4, 4], TMEM> = store_tmem(relu(matmul(load_reg(xt), load_reg(wt))));
            return store_hbm(store_sram(acc_t));
        }

        fn fp4_blackwell_gemm<M, K, N>(
            a: Tensor<fp4, [M, K], HBM>,
            w: Tensor<fp4, [K, N], HBM>,
        ) -> Tensor<f32, [M, N], HBM> {
            let ar = unpack<f32>(load_reg(load_sram(a)));
            let wr = unpack<f32>(load_reg(load_sram(w)));
            return store_hbm(store_sram(matmul(ar, wr)));
        }

        fn tmem_overflow_kernel(
            a: Tensor<f32, [512, 256], HBM>,
        ) -> Tensor<f32, [512, 256], HBM> {
            let at = load_tmem(load_sram(a));
            return store_hbm(store_sram(at));
        }
    "#;

    // 1. Canonical formatting round-trip preserves `TMEM` tier cleanly.
    let fmt1 = format_source(src).expect("format TMEM source");
    let fmt2 = format_source(&fmt1).expect("format idempotent");
    assert_eq!(fmt1, fmt2);
    assert!(fmt1.contains("Tensor<f32, [4, 4], TMEM>"));

    // 2. Parse -> Typecheck -> Lower -> CPU Oracle exact execution.
    let module = compile_str(&fmt1);
    let x_data: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 1.5).collect();
    let w_data: Vec<f32> = (0..16).map(|i| ((i % 5) as f32 - 2.0) * 0.5).collect();
    let out = run_function(
        &module,
        "tmem_linear",
        &[
            TensorValue {
                shape: vec![4, 4],
                tier: MemoryTier::Hbm,
                data: TensorData::F32(x_data.clone()),
            },
            TensorValue {
                shape: vec![4, 4],
                tier: MemoryTier::Hbm,
                data: TensorData::F32(w_data.clone()),
            },
        ],
    )
    .expect("CPU oracle executes TMEM ops");
    let got = out.to_f32_vec().expect("f32 output");
    for i in 0..4 {
        for j in 0..4 {
            let mut sum = 0.0_f32;
            for k in 0..4 {
                sum += x_data[i * 4 + k] * w_data[k * 4 + j];
            }
            let expected = sum.max(0.0);
            assert!(
                (got[i * 4 + j] - expected).abs() <= 1e-6,
                "mismatch at ({i},{j}): got {} expected {expected}",
                got[i * 4 + j]
            );
        }
    }

    // 3. Illegal memory hop HBM -> TMEM directly must be rejected by typechecker!
    let bad_hop = r#"
        fn bad_tmem_hop(x: Tensor<f32, [4, 4], HBM>) -> Tensor<f32, [4, 4], HBM> {
            let t = load_tmem(x);
            return store_hbm(store_sram(t));
        }
    "#;
    let ast_bad = parse(bad_hop).expect("parse bad hop");
    let err_bad = check_program(&ast_bad).expect_err("HBM -> TMEM direct hop must be rejected");
    let err_txt = err_bad
        .iter()
        .map(|d| d.message.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        err_txt.contains("SRAM") && err_txt.contains("HBM"),
        "expected crisp tier error, got: {err_txt}"
    );

    // 4. Roofline: TMEM rejected on A100 & H100 (E0401), accepted on B200 with TMEM working set!
    let err_a100 = analyze_function(&module, "tmem_linear", GpuTarget::A100, &BTreeMap::new())
        .expect_err("TMEM must be rejected on A100");
    assert!(matches!(
        err_a100,
        RooflineError::UnsupportedMemoryTier {
            tier: MemoryTier::Tmem,
            target: GpuTarget::A100,
            ..
        }
    ));
    assert!(err_a100.to_string().contains("E0401"));

    let err_h100 = analyze_function(&module, "tmem_linear", GpuTarget::H100, &BTreeMap::new())
        .expect_err("TMEM must be rejected on H100");
    assert!(matches!(
        err_h100,
        RooflineError::UnsupportedMemoryTier {
            tier: MemoryTier::Tmem,
            target: GpuTarget::H100,
            ..
        }
    ));

    let rep_b200 = analyze_function(&module, "tmem_linear", GpuTarget::B200, &BTreeMap::new())
        .expect("TMEM accepted on B200");
    assert_eq!(rep_b200.tmem_working_set_bytes, 16 * 4);
    assert!(rep_b200.warnings.iter().all(|w| w.code != "W0305"));

    // 5. Roofline W0305 warning when TMEM working set (512*256*4 = 512 KiB) > B200 256 KiB/SM!
    let rep_ovf = analyze_function(
        &module,
        "tmem_overflow_kernel",
        GpuTarget::B200,
        &BTreeMap::new(),
    )
    .expect("B200 roofline analyzes overflow");
    assert_eq!(rep_ovf.tmem_working_set_bytes, 512 * 256 * 4);
    assert!(
        rep_ovf.warnings.iter().any(|w| w.code == "W0305"),
        "expected W0305 TMEM overflow warning, got: {:?}",
        rep_ovf.warnings
    );

    // 6. B200 FP4 Tensor Core peak (9000 TFLOP/s = 4x BF16 2250 TFLOP/s) roofline verification.
    let b200 = GpuTarget::B200.profile();
    assert!((b200.peak_tflops_for_dtype(DType::Fp4) - 9000.0).abs() < 1e-6);
    assert!((b200.peak_tflops_for_dtype(DType::Bf16) - 2250.0).abs() < 1e-6);
    assert_eq!(b200.tmem_per_sm_bytes, 256 * 1024);

    let dims = BTreeMap::from([
        ("M".to_owned(), 4096),
        ("K".to_owned(), 4096),
        ("N".to_owned(), 4096),
    ]);
    let rep_fp4 = analyze_function(&module, "fp4_blackwell_gemm", GpuTarget::B200, &dims)
        .expect("B200 FP4 roofline");
    assert_eq!(rep_fp4.compute_dtype, DType::Fp4);
    assert!((rep_fp4.peak_tflops - 9000.0).abs() < 1e-6);
    eprintln!(
        "[M21 B200 ROOFLINE] FP4 4096^3: peak={:.1} TFLOP/s | AI={:.1} FLOP/B | ridge={:.1} FLOP/B | attainable={:.1} TFLOP/s | {}",
        rep_fp4.peak_tflops,
        rep_fp4.arithmetic_intensity,
        rep_fp4.ridge_point,
        rep_fp4.attainable_tflops,
        rep_fp4.bottleneck
    );
}
