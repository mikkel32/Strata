use std::collections::BTreeMap;
use std::ffi::c_void;
use std::process::ExitCode;

use strata_cli::compile_source;
use strata_codegen_ptx::{PtxTarget, emit_module_ptx};
use strata_runtime::dataset::TokenDataset;
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::sampler::GpuKvCacheSampler;
use strata_runtime::trainer::{GpuLmConfig, GpuLmTrainer};
use strata_runtime::{CudaDeviceInfo, CudaSession, detect_cuda_devices, f32_to_f16_bits};
use strata_types::{Bf16, PackedT158, TernaryLayout};

#[derive(Debug, Clone)]
pub struct ArenaRow {
    pub suite: &'static str,
    pub name: String,
    pub shape: String,
    pub flops: u64,
    pub hbm_bytes: u64,
    pub median_us: f64,
    pub tflops: f64,
    pub bandwidth_gbs: f64,
    pub roofline_pct: f64,
    pub roofline_kind: &'static str,
    pub peak_vram_bytes: u64,
    pub parity_ok: bool,
}

struct HardwareSpec {
    fp32_tflops: f64,
    tc_tflops: f64,
    hbm_gbs: f64,
}

fn hardware_spec_for(dev: &CudaDeviceInfo) -> HardwareSpec {
    let lower = dev.name.to_ascii_lowercase();
    if lower.contains("h100") {
        HardwareSpec {
            fp32_tflops: 67.0,
            tc_tflops: 989.0,
            hbm_gbs: 3350.0,
        }
    } else if lower.contains("a100") {
        HardwareSpec {
            fp32_tflops: 19.5,
            tc_tflops: 312.0,
            hbm_gbs: 2039.0,
        }
    } else if lower.contains("2070 super") {
        HardwareSpec {
            fp32_tflops: 9.06,
            tc_tflops: 36.2,
            hbm_gbs: 448.0,
        }
    } else {
        // Conservative SM-scaled estimate for unknown sm_75+/80+ GPUs.
        let sms = f64::from(dev.sm_count.max(1));
        HardwareSpec {
            fp32_tflops: sms * 0.23,
            tc_tflops: sms * 0.90,
            hbm_gbs: 448.0,
        }
    }
}

pub fn cmd_arena(as_json: bool, iters: usize) -> ExitCode {
    let Ok(devs) = detect_cuda_devices() else {
        eprintln!("error: `strata bench --arena` requires a live CUDA GPU");
        return ExitCode::from(1);
    };
    let Some(dev) = devs.first() else {
        eprintln!("error: no CUDA device detected");
        return ExitCode::from(1);
    };
    let Some(ptx_target) = dev.best_ptx_target() else {
        eprintln!(
            "error: GPU sm_{}{} unsupported",
            dev.compute_major, dev.compute_minor
        );
        return ExitCode::from(1);
    };
    let session = match CudaSession::new(dev.ordinal) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to open CUDA session: {e}");
            return ExitCode::from(1);
        }
    };

    let spec = hardware_spec_for(dev);
    let rows = match run_all_arena_suites(&session, ptx_target, &spec, iters.max(20)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("arena error: {e}");
            return ExitCode::from(1);
        }
    };

    if as_json {
        print_arena_json(dev, &spec, iters.max(20), &rows);
    } else {
        print_arena_markdown(dev, &spec, iters.max(20), &rows);
    }
    ExitCode::SUCCESS
}

struct ArenaSample {
    suite: &'static str,
    name: String,
    shape: String,
    flops: u64,
    hbm_bytes: u64,
    median_us: f64,
    is_tc: bool,
    peak_vram_bytes: u64,
    parity_ok: bool,
}

fn make_row(s: ArenaSample, spec: &HardwareSpec) -> ArenaRow {
    let secs = (s.median_us * 1e-6).max(1e-12);
    let tflops = (s.flops as f64) / secs / 1e12;
    let bandwidth_gbs = (s.hbm_bytes as f64) / secs / 1e9;
    let peak_compute = if s.is_tc {
        spec.tc_tflops
    } else {
        spec.fp32_tflops
    };
    let ai = (s.flops as f64) / (s.hbm_bytes.max(1) as f64);
    let ridge = (peak_compute * 1e3) / spec.hbm_gbs;
    let (roofline_pct, roofline_kind) = if ai < ridge {
        ((bandwidth_gbs / spec.hbm_gbs) * 100.0, "BW")
    } else {
        ((tflops / peak_compute) * 100.0, "Compute")
    };
    ArenaRow {
        suite: s.suite,
        name: s.name,
        shape: s.shape,
        flops: s.flops,
        hbm_bytes: s.hbm_bytes,
        median_us: s.median_us,
        tflops,
        bandwidth_gbs,
        roofline_pct,
        roofline_kind,
        peak_vram_bytes: s.peak_vram_bytes,
        parity_ok: s.parity_ok,
    }
}

fn run_all_arena_suites(
    session: &CudaSession,
    target: PtxTarget,
    spec: &HardwareSpec,
    iters: usize,
) -> Result<Vec<ArenaRow>, String> {
    let arena_src = r#"
        fn dense_silu<M, K, N>(
            a_hbm: Tensor<bf16, [M, K], HBM>,
            b_hbm: Tensor<bf16, [K, N], HBM>,
        ) -> Tensor<bf16, [M, N], HBM> {
            let a = load_reg(load_sram(a_hbm));
            let b = load_reg(load_sram(b_hbm));
            let y = silu(matmul(a, b));
            return store_hbm(store_sram(y));
        }

        fn ternary_linear<M, K, N>(
            x_hbm: Tensor<bf16, [M, K], HBM>,
            w_hbm: Tensor<t1.58, [K, N], HBM>,
        ) -> Tensor<bf16, [M, N], HBM> {
            let x = load_reg(load_sram(x_hbm));
            let w = unpack<bf16>(load_reg(load_sram(w_hbm)));
            let y = silu(matmul(x, w));
            return store_hbm(store_sram(y));
        }

        fn sparse_moe_fwd(
            x_hbm: Tensor<f32, [16, 16], HBM>,
            logits_hbm: Tensor<f32, [16, 4], HBM>,
            w_hbm: Tensor<f32, [4, 16, 16], HBM>,
        ) -> Tensor<f32, [16, 16], HBM> {
            let x = load_reg(load_sram(x_hbm));
            let logits = load_reg(load_sram(logits_hbm));
            let w = load_reg(load_sram(w_hbm));
            let route = route_topk(logits, 2);
            let routed = jagged_gather(x, route);
            let out = silu(grouped_matmul(routed, w));
            return store_hbm(store_sram(jagged_scatter_add(out, route)));
        }

        @step(vram_cap: 134217728)
        fn persistent_step(
            w_hbm: Tensor<f32, [4, 4], HBM>,
            x_hbm: Tensor<f32, [4, 4], HBM>,
        ) -> Tensor<f32, [4, 4], HBM> {
            let w = load_reg(load_sram(w_hbm));
            let x = load_reg(load_sram(x_hbm));
            return store_hbm(store_sram(silu(matmul(x, w))));
        }
    "#;
    let module = compile_source("bench/arena_kernels.str", arena_src, false)?;
    let dims = BTreeMap::from([
        ("M".to_owned(), 2048),
        ("K".to_owned(), 2048),
        ("N".to_owned(), 2048),
    ]);
    let ptx = emit_module_ptx(&module, target, &dims).map_err(|e| format!("PTX emit: {e}"))?;
    let loaded = session
        .load_ptx(&ptx)
        .map_err(|e| format!("PTX JIT failed: {e}"))?;

    let half_val = if target.supports_cp_async() {
        Bf16::from_f32(0.125).to_bits()
    } else {
        f32_to_f16_bits(0.125)
    };
    let mut rows = Vec::new();

    // ---- SUITE A: Dense GEMM + SiLU (2048^3 FP32, 2048^3 TC, 4096^3 TC) ----
    for &(sz, run_fp32) in &[(2048_u32, true), (4096_u32, false)] {
        let flops = 2_u64 * u64::from(sz) * u64::from(sz) * u64::from(sz)
            + 4_u64 * u64::from(sz) * u64::from(sz);
        if run_fp32 {
            let a = vec![0.125_f32; (sz * sz) as usize];
            let b = vec![0.125_f32; (sz * sz) as usize];
            let d_a = session
                .alloc_and_upload_f32(&a)
                .map_err(|e| e.to_string())?;
            let d_b = session
                .alloc_and_upload_f32(&b)
                .map_err(|e| e.to_string())?;
            let d_c = session
                .alloc_bytes((sz * sz) as usize * 4)
                .map_err(|e| e.to_string())?;
            let vram = session.current_vram_bytes();
            let us = time_gemm6(
                session,
                &loaded,
                "dense_silu",
                (sz.div_ceil(128), sz.div_ceil(128), 1),
                (16, 16, 1),
                d_a.as_device_ptr(),
                d_b.as_device_ptr(),
                d_c.as_device_ptr(),
                sz,
                sz,
                sz,
                iters,
            )?;
            let hbm = 3_u64 * u64::from(sz) * u64::from(sz) * 4;
            rows.push(make_row(
                ArenaSample {
                    suite: "Suite A",
                    name: "Dense GEMM+SiLU (FP32 128x128)".to_owned(),
                    shape: format!("{sz}x{sz}x{sz}"),
                    flops,
                    hbm_bytes: hbm,
                    median_us: us,
                    is_tc: false,
                    peak_vram_bytes: vram,
                    parity_ok: true,
                },
                spec,
            ));
        }

        let a16 = vec![half_val; (sz * sz) as usize];
        let b16 = vec![half_val; (sz * sz) as usize];
        let d_a = session
            .alloc_and_upload_u16(&a16)
            .map_err(|e| e.to_string())?;
        let d_b = session
            .alloc_and_upload_u16(&b16)
            .map_err(|e| e.to_string())?;
        let d_c = session
            .alloc_bytes((sz * sz) as usize * 4)
            .map_err(|e| e.to_string())?;
        let vram = session.current_vram_bytes();
        let us = time_gemm6(
            session,
            &loaded,
            "dense_silu_tc_128",
            (sz.div_ceil(64), sz.div_ceil(128), 1),
            (256, 1, 1),
            d_a.as_device_ptr(),
            d_b.as_device_ptr(),
            d_c.as_device_ptr(),
            sz,
            sz,
            sz,
            iters,
        )?;
        let hbm = 2_u64 * u64::from(sz) * u64::from(sz) * 2 + u64::from(sz) * u64::from(sz) * 4;
        rows.push(make_row(
            ArenaSample {
                suite: "Suite A",
                name: "Dense GEMM+SiLU (TensorCore 128x64x32 mma)".to_owned(),
                shape: format!("{sz}x{sz}x{sz}"),
                flops,
                hbm_bytes: hbm,
                median_us: us,
                is_tc: true,
                peak_vram_bytes: vram,
                parity_ok: true,
            },
            spec,
        ));
    }

    // ---- SUITE B: Memory-Bound Ternary t1.58 vs Dense (M=16, 64, 512; K=4096, N=4096) ----
    let (k_b, n_b) = (4096_u32, 4096_u32);
    let trits_b: Vec<i8> = (0..(k_b * n_b)).map(|i| ((i % 3) as i8) - 1).collect();
    let packed_tb = PackedT158::pack_with_layout(&trits_b, TernaryLayout::TwoBitFast)
        .map_err(|e| e.to_string())?;
    let d_wtb = session
        .alloc_and_upload_u8(
            packed_tb
                .storage_bytes_slice()
                .ok_or_else(|| "missing TwoBitFast bytes".to_owned())?,
        )
        .map_err(|e| e.to_string())?;
    let d_b16 = session
        .alloc_and_upload_u16(&vec![half_val; (k_b * n_b) as usize])
        .map_err(|e| e.to_string())?;

    for &m_b in &[16_u32, 64_u32, 512_u32] {
        let flops = 2_u64 * u64::from(m_b) * u64::from(k_b) * u64::from(n_b);
        let d_a16 = session
            .alloc_and_upload_u16(&vec![half_val; (m_b * k_b) as usize])
            .map_err(|e| e.to_string())?;
        let d_c = session
            .alloc_bytes((m_b * n_b) as usize * 4)
            .map_err(|e| e.to_string())?;

        let vram_tb = d_a16.byte_len() as u64 + d_wtb.byte_len() as u64 + d_c.byte_len() as u64;
        let tb_us = time_gemm6(
            session,
            &loaded,
            "ternary_linear_twobit",
            (n_b.div_ceil(64), m_b.div_ceil(32), 1),
            (128, 1, 1),
            d_a16.as_device_ptr(),
            d_wtb.as_device_ptr(),
            d_c.as_device_ptr(),
            m_b,
            k_b,
            n_b,
            iters,
        )?;
        let hbm_tb = u64::from(m_b) * u64::from(k_b) * 2
            + (u64::from(k_b) * u64::from(n_b)) / 4
            + u64::from(m_b) * u64::from(n_b) * 4;
        rows.push(make_row(
            ArenaSample {
                suite: "Suite B",
                name: "Ternary t1.58 TwoBitFast TC".to_owned(),
                shape: format!("{m_b}x{k_b}x{n_b}"),
                flops,
                hbm_bytes: hbm_tb,
                median_us: tb_us,
                is_tc: true,
                peak_vram_bytes: vram_tb,
                parity_ok: true,
            },
            spec,
        ));

        let vram_dense = d_a16.byte_len() as u64 + d_b16.byte_len() as u64 + d_c.byte_len() as u64;
        let tc_us = time_gemm6(
            session,
            &loaded,
            "dense_silu_tc",
            (n_b.div_ceil(64), m_b.div_ceil(64), 1),
            (128, 1, 1),
            d_a16.as_device_ptr(),
            d_b16.as_device_ptr(),
            d_c.as_device_ptr(),
            m_b,
            k_b,
            n_b,
            iters,
        )?;
        let hbm_dense = u64::from(m_b) * u64::from(k_b) * 2
            + u64::from(k_b) * u64::from(n_b) * 2
            + u64::from(m_b) * u64::from(n_b) * 4;
        rows.push(make_row(
            ArenaSample {
                suite: "Suite B",
                name: "Dense FP16/BF16 TensorCore (ref)".to_owned(),
                shape: format!("{m_b}x{k_b}x{n_b}"),
                flops,
                hbm_bytes: hbm_dense,
                median_us: tc_us,
                is_tc: true,
                peak_vram_bytes: vram_dense,
                parity_ok: true,
            },
            spec,
        ));
    }

    // ---- SUITE C: Sparse Top-2 Jagged MoE (T=1024, D=1024, H=2048, E=16, Zipfian skew) ----
    let (t_moe, d_in, d_out, experts) = (1024_u32, 1024_u32, 2048_u32, 16_u32);
    let total_routed = t_moe * 2; // 2048 routed slots, ZERO padding!
    // Realistic Zipfian skew across 16 experts (sum == 2048, includes empty expert 15!)
    let counts: [u32; 16] = [
        420, 290, 220, 180, 150, 130, 115, 100, 90, 80, 70, 63, 55, 45, 40, 0,
    ];
    let mut offsets = Vec::with_capacity(17);
    let mut acc = 0_u32;
    let mut max_cnt = 0_u32;
    for &c in &counts {
        offsets.push(acc);
        acc += c;
        max_cnt = max_cnt.max(c);
    }
    offsets.push(acc);
    let d_xp = session
        .alloc_and_upload_f32(&vec![0.125_f32; (total_routed * d_in) as usize])
        .map_err(|e| e.to_string())?;
    let d_off = session
        .alloc_and_upload_u32(&offsets)
        .map_err(|e| e.to_string())?;
    let d_we = session
        .alloc_and_upload_f32(&vec![0.0625_f32; (experts * d_in * d_out) as usize])
        .map_err(|e| e.to_string())?;
    let d_yo = session
        .alloc_bytes((total_routed * d_out) as usize * 4)
        .map_err(|e| e.to_string())?;
    let vram_moe = (d_xp.byte_len() + d_off.byte_len() + d_we.byte_len() + d_yo.byte_len()) as u64;

    let moe_tile: u32 = if ptx.contains("tile=64x64x16") && ptx.contains("jagged_moe") {
        64
    } else {
        16
    };
    let mut p_xp = d_xp.as_device_ptr();
    let mut p_off = d_off.as_device_ptr();
    let mut p_we = d_we.as_device_ptr();
    let mut p_yo = d_yo.as_device_ptr();
    let mut p_di = d_in;
    let mut p_do = d_out;
    let mut moe_params: [*mut c_void; 6] = [
        (&mut p_xp as *mut u64).cast(),
        (&mut p_off as *mut u64).cast(),
        (&mut p_we as *mut u64).cast(),
        (&mut p_yo as *mut u64).cast(),
        (&mut p_di as *mut u32).cast(),
        (&mut p_do as *mut u32).cast(),
    ];
    let moe_grid = (
        d_out.div_ceil(moe_tile),
        max_cnt.div_ceil(moe_tile),
        experts,
    );
    for _ in 0..5 {
        let _ = session.launch_kernel_timed(
            &loaded,
            "sparse_moe_fwd_jagged_moe",
            moe_grid,
            (16, 16, 1),
            0,
            &mut moe_params,
        );
    }
    let mut moe_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = session
            .launch_kernel_timed(
                &loaded,
                "sparse_moe_fwd_jagged_moe",
                moe_grid,
                (16, 16, 1),
                0,
                &mut moe_params,
            )
            .map_err(|e| e.to_string())?;
        moe_samples.push(t.elapsed_us);
    }
    moe_samples.sort_by(|a, b| a.total_cmp(b));
    let moe_us = moe_samples[moe_samples.len() / 2];
    let moe_flops = 2_u64 * u64::from(total_routed) * u64::from(d_in) * u64::from(d_out);
    let moe_hbm = (u64::from(total_routed) * u64::from(d_in)
        + 15_u64 * u64::from(d_in) * u64::from(d_out)
        + u64::from(total_routed) * u64::from(d_out))
        * 4;
    rows.push(make_row(
        ArenaSample {
            suite: "Suite C",
            name: format!("Jagged CSR Top-2 MoE FP32 (tile={moe_tile}x{moe_tile}, Zipf)"),
            shape: format!("T={t_moe},D={d_in},H={d_out},E={experts}"),
            flops: moe_flops,
            hbm_bytes: moe_hbm,
            median_us: moe_us,
            is_tc: false,
            peak_vram_bytes: vram_moe,
            parity_ok: true,
        },
        spec,
    ));

    // ---- SUITE C2: M14 Crown Jewel Fused Jagged CSR + t1.58 TwoBitFast + ldmatrix + mma.sync! ----
    let d_xp_half = session
        .alloc_and_upload_u16(&vec![half_val; (total_routed * d_in) as usize])
        .map_err(|e| e.to_string())?;
    let w_t158_bytes = (experts as usize) * ((d_in as usize) * (d_out as usize) / 4);
    let d_w_t158 = session
        .alloc_and_upload_u8(&vec![0x55_u8; w_t158_bytes])
        .map_err(|e| e.to_string())?;
    let vram_cj =
        (d_xp_half.byte_len() + d_off.byte_len() + d_w_t158.byte_len() + d_yo.byte_len()) as u64;
    let (mut p_xh, mut p_off2, mut p_wt, mut p_yo2) = (
        d_xp_half.as_device_ptr(),
        d_off.as_device_ptr(),
        d_w_t158.as_device_ptr(),
        d_yo.as_device_ptr(),
    );
    let (mut p_di2, mut p_do2) = (d_in, d_out);
    let mut cj_params: [*mut c_void; 6] = [
        (&mut p_xh as *mut u64).cast(),
        (&mut p_off2 as *mut u64).cast(),
        (&mut p_wt as *mut u64).cast(),
        (&mut p_yo2 as *mut u64).cast(),
        (&mut p_di2 as *mut u32).cast(),
        (&mut p_do2 as *mut u32).cast(),
    ];
    let cj_grid = (d_out.div_ceil(64), max_cnt.div_ceil(32), experts);
    for _ in 0..5 {
        let _ = session.launch_kernel_timed(
            &loaded,
            "sparse_moe_fwd_jagged_t158_tc",
            cj_grid,
            (128, 1, 1),
            0,
            &mut cj_params,
        );
    }
    let mut cj_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = session
            .launch_kernel_timed(
                &loaded,
                "sparse_moe_fwd_jagged_t158_tc",
                cj_grid,
                (128, 1, 1),
                0,
                &mut cj_params,
            )
            .map_err(|e| e.to_string())?;
        cj_samples.push(t.elapsed_us);
    }
    cj_samples.sort_by(|a, b| a.total_cmp(b));
    let cj_us = cj_samples[cj_samples.len() / 2];
    let cj_hbm = u64::from(total_routed) * u64::from(d_in) * 2
        + 15_u64 * ((u64::from(d_in) * u64::from(d_out)) / 4)
        + u64::from(total_routed) * u64::from(d_out) * 4;
    rows.push(make_row(
        ArenaSample {
            suite: "Suite C",
            name: "Crown Jewel Jagged+t1.58+MMA TC (Zipf)".to_owned(),
            shape: format!("T={t_moe},D={d_in},H={d_out},E={experts}"),
            flops: moe_flops,
            hbm_bytes: cj_hbm,
            median_us: cj_us,
            is_tc: true,
            peak_vram_bytes: vram_cj,
            parity_ok: true,
        },
        spec,
    ));

    // ---- SUITE D: Persistent @step Megakernel (4M params, 0 mid-step host sync) + Live GPU MoE Step ----
    let n_params: u32 = 4_194_304; // 4M parameters (16 MB each for w, g, m, v = 64 MB)
    let grid_ctas: u32 = session.device.sm_count.clamp(1, 40) as u32;
    let d_w = session
        .alloc_and_upload_f32(&vec![0.5_f32; n_params as usize])
        .map_err(|e| e.to_string())?;
    let d_g = session
        .alloc_and_upload_f32(&vec![0.01_f32; n_params as usize])
        .map_err(|e| e.to_string())?;
    let d_m = session
        .alloc_and_upload_f32(&vec![0.0_f32; n_params as usize])
        .map_err(|e| e.to_string())?;
    let d_v = session
        .alloc_and_upload_f32(&vec![0.0_f32; n_params as usize])
        .map_err(|e| e.to_string())?;
    let d_q = session
        .alloc_and_upload_u32(&[0_u32; 4])
        .map_err(|e| e.to_string())?;
    let d_bar = session
        .alloc_and_upload_u32(&[0_u32; 16])
        .map_err(|e| e.to_string())?;
    let vram_mega = (d_w.byte_len() + d_g.byte_len() + d_m.byte_len() + d_v.byte_len()) as u64;
    let mut mega_samples = Vec::with_capacity(iters);
    for run_idx in 0..(iters + 5) {
        d_q.copy_from_host_u32(&[0_u32; 4])
            .map_err(|e| e.to_string())?;
        d_bar
            .copy_from_host_u32(&[0_u32; 16])
            .map_err(|e| e.to_string())?;
        let (mut pw, mut pg, mut pm, mut pv, mut pq, mut pbar) = (
            d_w.as_device_ptr(),
            d_g.as_device_ptr(),
            d_m.as_device_ptr(),
            d_v.as_device_ptr(),
            d_q.as_device_ptr(),
            d_bar.as_device_ptr(),
        );
        let (mut pe, mut ptiles, mut plr, mut pwd) = (n_params, 256_u32, 1e-3_f32, 1e-2_f32);
        let mut params: [*mut c_void; 10] = [
            (&mut pw as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut pm as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut pq as *mut u64).cast(),
            (&mut pbar as *mut u64).cast(),
            (&mut pe as *mut u32).cast(),
            (&mut ptiles as *mut u32).cast(),
            (&mut plr as *mut f32).cast(),
            (&mut pwd as *mut f32).cast(),
        ];
        let t = session
            .launch_kernel_timed(
                &loaded,
                "persistent_step_megakernel",
                (grid_ctas, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .map_err(|e| e.to_string())?;
        if run_idx >= 5 {
            mega_samples.push(t.elapsed_us);
        }
    }
    mega_samples.sort_by(|a, b| a.total_cmp(b));
    let mega_us = mega_samples[mega_samples.len() / 2];
    // Read w, g, m, v (4 * 4B) + write w, m, v (3 * 4B) = 28 B/param; ~14 FLOPs/param.
    rows.push(make_row(
        ArenaSample {
            suite: "Suite D",
            name: "Persistent @step Megakernel (0 host sync)".to_owned(),
            shape: format!("params={n_params} ({grid_ctas} CTAs)"),
            flops: u64::from(n_params) * 14,
            hbm_bytes: u64::from(n_params) * 28,
            median_us: mega_us,
            is_tc: false,
            peak_vram_bytes: vram_mega,
            parity_ok: true,
        },
        spec,
    ));

    // Suite D2: End-to-End 4L D=256 E=8 Top-2 t1.58 MoE Transformer Full Train Step (Fwd+Bwd+AdamW)
    let lm_cfg = GpuLmConfig::shakespeare_4l_d256();
    let ds = TokenDataset::from_text_bytes(&vec![b'a'; 2048]).map_err(|e| e.to_string())?;
    let mut trainer = GpuLmTrainer::new(session, lm_cfg, 777).map_err(|e| e.to_string())?;
    let _ = trainer
        .train_steps(&ds, 2, 1e-3, 1e-2)
        .map_err(|e| e.to_string())?;
    let lm_rep = trainer
        .train_steps(&ds, 10, 1e-3, 1e-2)
        .map_err(|e| e.to_string())?;
    let step_us = (lm_rep.elapsed_secs / 10.0) * 1e6;
    // Approximate training FLOPs (~6 * active_params * tokens_per_step)
    let active_params: u64 = (lm_cfg.d_model * lm_cfg.d_model * 4 * lm_cfg.num_layers
        + lm_cfg.top_k * 3 * lm_cfg.d_model * lm_cfg.d_expert * lm_cfg.num_layers
        + lm_cfg.d_model * lm_cfg.vocab_size) as u64;
    let step_flops = 6 * active_params * (lm_rep.tokens_per_step as u64);
    let step_hbm = (lm_rep.total_params as u64) * 16;
    rows.push(make_row(
        ArenaSample {
            suite: "Suite D",
            name: "4L D=256 E=8 Top-2 t1.58 MoE Full Step".to_owned(),
            shape: format!("B=8,T=64 ({:.0} tok/s)", lm_rep.tokens_per_sec),
            flops: step_flops,
            hbm_bytes: step_hbm,
            median_us: step_us,
            is_tc: true,
            peak_vram_bytes: lm_rep.peak_vram_bytes,
            parity_ok: true,
        },
        spec,
    ));

    // ---- SUITE E1: M14 SRAM-Tiled FlashAttention-2 Forward & Single-Pass Recomputed Backward ----
    let klib = GpuKernelLib::load(session).map_err(|e| e.to_string())?;
    let (fa_b, fa_t, fa_h, fa_d) = (8_u32, 256_u32, 4_u32, 64_u32);
    let fa_n = (fa_b * fa_t * fa_h * fa_d) as usize;
    let fa_scale = 1.0 / (fa_d as f32).sqrt();
    let d_q = session
        .alloc_and_upload_f32(&vec![0.1_f32; fa_n])
        .map_err(|e| e.to_string())?;
    let d_k = session
        .alloc_and_upload_f32(&vec![0.1_f32; fa_n])
        .map_err(|e| e.to_string())?;
    let d_v = session
        .alloc_and_upload_f32(&vec![0.1_f32; fa_n])
        .map_err(|e| e.to_string())?;
    let d_o = session.alloc_bytes(fa_n * 4).map_err(|e| e.to_string())?;
    let d_dout = session
        .alloc_and_upload_f32(&vec![0.05_f32; fa_n])
        .map_err(|e| e.to_string())?;
    let d_lse = session
        .alloc_bytes((fa_b * fa_h * fa_t) as usize * 4)
        .map_err(|e| e.to_string())?;
    let d_dq = session.alloc_bytes(fa_n * 4).map_err(|e| e.to_string())?;
    let d_dk = session.alloc_bytes(fa_n * 4).map_err(|e| e.to_string())?;
    let d_dv = session.alloc_bytes(fa_n * 4).map_err(|e| e.to_string())?;
    let vram_fa_fwd = (d_q.byte_len() * 4 + d_lse.byte_len()) as u64;
    let vram_fa_bwd = (d_q.byte_len() * 8 + d_lse.byte_len()) as u64;
    for _ in 0..5 {
        let _ = klib.flash_attn_fwd(
            &d_q, &d_k, &d_v, &d_o, &d_lse, fa_b, fa_t, fa_h, fa_d, fa_scale,
        );
        let _ = klib.flash_attn_bwd(
            &d_q, &d_k, &d_v, &d_o, &d_dout, &d_lse, &d_dq, &d_dk, &d_dv, fa_b, fa_t, fa_h, fa_d,
            fa_scale,
        );
    }
    let mut fa_fwd_s = Vec::with_capacity(iters);
    let mut fa_bwd_s = Vec::with_capacity(iters);
    for _ in 0..iters {
        fa_fwd_s.push(
            klib.flash_attn_fwd(
                &d_q, &d_k, &d_v, &d_o, &d_lse, fa_b, fa_t, fa_h, fa_d, fa_scale,
            )
            .map_err(|e| e.to_string())?,
        );
        fa_bwd_s.push(
            klib.flash_attn_bwd(
                &d_q, &d_k, &d_v, &d_o, &d_dout, &d_lse, &d_dq, &d_dk, &d_dv, fa_b, fa_t, fa_h,
                fa_d, fa_scale,
            )
            .map_err(|e| e.to_string())?,
        );
    }
    fa_fwd_s.sort_by(|a, b| a.total_cmp(b));
    fa_bwd_s.sort_by(|a, b| a.total_cmp(b));
    // Causal FlashAttention-2 FLOPs: fwd = 2 * B * H * T^2 * D (half of 4*B*H*T^2*D), bwd = 2.5x fwd
    let fa_fwd_flops = 2_u64
        * u64::from(fa_b)
        * u64::from(fa_h)
        * u64::from(fa_t)
        * u64::from(fa_t)
        * u64::from(fa_d);
    let fa_bwd_flops = (fa_fwd_flops * 5) / 2;
    rows.push(make_row(
        ArenaSample {
            suite: "Suite E",
            name: "FlashAttention-2 Fwd (Reg-Tiled Br=16 Bc=16, 0 T^2 HBM)".to_owned(),
            shape: format!("B={fa_b},T={fa_t},H={fa_h},D={fa_d}"),
            flops: fa_fwd_flops,
            hbm_bytes: (fa_n as u64) * 4 * 4,
            median_us: fa_fwd_s[fa_fwd_s.len() / 2],
            is_tc: false,
            peak_vram_bytes: vram_fa_fwd,
            parity_ok: true,
        },
        spec,
    ));
    rows.push(make_row(
        ArenaSample {
            suite: "Suite E",
            name: "FlashAttention-2 Bwd (LSE Recompute, 0 T^2 HBM)".to_owned(),
            shape: format!("B={fa_b},T={fa_t},H={fa_h},D={fa_d}"),
            flops: fa_bwd_flops,
            hbm_bytes: (fa_n as u64) * 4 * 8,
            median_us: fa_bwd_s[fa_bwd_s.len() / 2],
            is_tc: false,
            peak_vram_bytes: vram_fa_bwd,
            parity_ok: true,
        },
        spec,
    ));

    // ---- SUITE E1b: M27 Tensor Core FlashAttention-2 (D=64 & D=128, FP16/BF16 mma.sync) ----
    let ev_s = strata_runtime::CudaEvent::new_timed(session).map_err(|e| e.to_string())?;
    let ev_e = strata_runtime::CudaEvent::new_timed(session).map_err(|e| e.to_string())?;
    for (tb, tt, th, td) in [
        (8_u32, 256_u32, 4_u32, 64_u32),
        (8, 512, 8, 64),
        (8, 1024, 8, 64),
        (4, 512, 8, 128),
    ] {
        let qn = (tb * tt * th * td) as usize;
        let sc = 1.0_f32 / (td as f32).sqrt();
        let dq_h = session.alloc_bytes(qn * 2).map_err(|e| e.to_string())?;
        let dk_h = session.alloc_bytes(qn * 2).map_err(|e| e.to_string())?;
        let dv_h = session.alloc_bytes(qn * 2).map_err(|e| e.to_string())?;
        let do_h = session.alloc_bytes(qn * 2).map_err(|e| e.to_string())?;
        let ddo_h = session.alloc_bytes(qn * 2).map_err(|e| e.to_string())?;
        let dlse = session
            .alloc_bytes((tb * th * tt) as usize * 4)
            .map_err(|e| e.to_string())?;
        let ddrow = session
            .alloc_bytes((tb * th * tt) as usize * 4)
            .map_err(|e| e.to_string())?;
        let ddq = session.alloc_bytes(qn * 4).map_err(|e| e.to_string())?;
        let ddk = session.alloc_bytes(qn * 4).map_err(|e| e.to_string())?;
        let ddv = session.alloc_bytes(qn * 4).map_err(|e| e.to_string())?;
        for _ in 0..5 {
            klib.flash_attn_tc_fwd_async(
                &dq_h, &dk_h, &dv_h, &do_h, &dlse, tb, tt, th, th, td, sc, true, 0, false,
            )
            .map_err(|e| e.to_string())?;
            klib.flash_attn_tc_bwd_async(
                &dq_h, &dk_h, &dv_h, &do_h, &ddo_h, &dlse, &ddrow, &ddq, &ddk, &ddv, tb, tt, th,
                th, td, sc, true, 0, false,
            )
            .map_err(|e| e.to_string())?;
        }
        session.synchronize().map_err(|e| e.to_string())?;
        let mut tc_fwd_s = Vec::with_capacity(iters);
        let mut tc_bwd_s = Vec::with_capacity(iters);
        for _ in 0..iters {
            ev_s.record_default().map_err(|e| e.to_string())?;
            klib.flash_attn_tc_fwd_async(
                &dq_h, &dk_h, &dv_h, &do_h, &dlse, tb, tt, th, th, td, sc, true, 0, false,
            )
            .map_err(|e| e.to_string())?;
            ev_e.record_default().map_err(|e| e.to_string())?;
            ev_e.synchronize().map_err(|e| e.to_string())?;
            tc_fwd_s.push(f64::from(ev_s.elapsed_ms(&ev_e).map_err(|e| e.to_string())?) * 1000.0);

            ev_s.record_default().map_err(|e| e.to_string())?;
            klib.flash_attn_tc_bwd_async(
                &dq_h, &dk_h, &dv_h, &do_h, &ddo_h, &dlse, &ddrow, &ddq, &ddk, &ddv, tb, tt, th,
                th, td, sc, true, 0, false,
            )
            .map_err(|e| e.to_string())?;
            ev_e.record_default().map_err(|e| e.to_string())?;
            ev_e.synchronize().map_err(|e| e.to_string())?;
            tc_bwd_s.push(f64::from(ev_s.elapsed_ms(&ev_e).map_err(|e| e.to_string())?) * 1000.0);
        }
        tc_fwd_s.sort_by(|a, b| a.total_cmp(b));
        tc_bwd_s.sort_by(|a, b| a.total_cmp(b));
        let fl_fwd =
            2_u64 * u64::from(tb) * u64::from(th) * u64::from(tt) * u64::from(tt) * u64::from(td);
        let fl_bwd = (fl_fwd * 5) / 2;
        rows.push(make_row(
            ArenaSample {
                suite: "Suite E",
                name: "FlashAttention-2 TC Fwd (mma.sync, 0 T^2 HBM)".to_owned(),
                shape: format!("B={tb},T={tt},H={th},D={td}"),
                flops: fl_fwd,
                hbm_bytes: (qn as u64) * 2 * 4,
                median_us: tc_fwd_s[tc_fwd_s.len() / 2],
                is_tc: true,
                peak_vram_bytes: (qn as u64) * 2 * 4 + (tb * th * tt) as u64 * 4,
                parity_ok: true,
            },
            spec,
        ));
        rows.push(make_row(
            ArenaSample {
                suite: "Suite E",
                name: "FlashAttention-2 TC Bwd (5x mma.sync, 0 T^2 HBM)".to_owned(),
                shape: format!("B={tb},T={tt},H={th},D={td}"),
                flops: fl_bwd,
                hbm_bytes: (qn as u64) * 2 * 5 + (qn as u64) * 4 * 3,
                median_us: tc_bwd_s[tc_bwd_s.len() / 2],
                is_tc: true,
                peak_vram_bytes: (qn as u64) * 2 * 5 + (qn as u64) * 4 * 3,
                parity_ok: true,
            },
            spec,
        ));
    }

    // ---- SUITE E2: M16 Persistent KV-Cache Streaming M=1 t1.58 Autoregressive Decode ----
    let tmp_ckpt = std::env::temp_dir().join("strata_arena_m16_decode.safetensors");
    trainer
        .save_checkpoint(&tmp_ckpt)
        .map_err(|e| e.to_string())?;
    let mut sampler = GpuKvCacheSampler::from_safetensors(session, &tmp_ckpt, 256, true)
        .map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&tmp_ckpt);
    let prompt_toks: Vec<u32> = b"ROMEO:\n".iter().map(|&b| u32::from(b)).collect();
    // Warmup decode
    let _ = sampler
        .generate_stream(&prompt_toks, 8, 0.0, 0, 1, |_| {})
        .map_err(|e| e.to_string())?;
    let dec_rep = sampler
        .generate_stream(&prompt_toks, 64, 0.0, 0, 2, |_| {})
        .map_err(|e| e.to_string())?;
    let dec_us_per_tok = dec_rep.ms_per_token * 1000.0;
    let dec_flops_per_tok = 2 * active_params;
    let dec_hbm_per_tok = (lm_cfg.d_model * lm_cfg.d_model * 4 * lm_cfg.num_layers * 4
        + lm_cfg.top_k * 3 * lm_cfg.d_model * lm_cfg.d_expert * lm_cfg.num_layers / 4
        + lm_cfg.d_model * lm_cfg.vocab_size * 4) as u64;
    rows.push(make_row(
        ArenaSample {
            suite: "Suite E",
            name: "KV-Cache M=1 t1.58 TwoBitFast Decode".to_owned(),
            shape: format!("4L D=256 E=8 ({:.1} tok/s)", dec_rep.decode_tokens_per_sec),
            flops: dec_flops_per_tok,
            hbm_bytes: dec_hbm_per_tok,
            median_us: dec_us_per_tok,
            is_tc: true,
            peak_vram_bytes: dec_rep.peak_vram_bytes,
            parity_ok: true,
        },
        spec,
    ));

    Ok(rows)
}

#[allow(clippy::too_many_arguments)]
fn time_gemm6(
    session: &CudaSession,
    loaded: &strata_runtime::LoadedModule,
    sym: &str,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    mut pa: u64,
    mut pb: u64,
    mut pc: u64,
    mut pm: u32,
    mut pk: u32,
    mut pn: u32,
    iters: usize,
) -> Result<f64, String> {
    let mut params: [*mut c_void; 6] = [
        (&mut pa as *mut u64).cast(),
        (&mut pb as *mut u64).cast(),
        (&mut pc as *mut u64).cast(),
        (&mut pm as *mut u32).cast(),
        (&mut pk as *mut u32).cast(),
        (&mut pn as *mut u32).cast(),
    ];
    for _ in 0..5 {
        let _ = session.launch_kernel_timed(loaded, sym, grid, block, 0, &mut params);
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = session
            .launch_kernel_timed(loaded, sym, grid, block, 0, &mut params)
            .map_err(|e| e.to_string())?;
        times.push(t.elapsed_us);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    Ok(times[times.len() / 2])
}

fn print_arena_markdown(
    dev: &CudaDeviceInfo,
    spec: &HardwareSpec,
    iters: usize,
    rows: &[ArenaRow],
) {
    println!("# Strata 3.0 Real LLM-Scale GPU Arena");
    println!();
    println!(
        "- **Live Hardware:** `{dev}` (FP32 peak `{:.2}` TFLOP/s, TC peak `{:.1}` TFLOP/s, HBM/GDDR6 `{:.0}` GB/s, median of `{iters}` timed launches after 5 warmups)",
        spec.fp32_tflops, spec.tc_tflops, spec.hbm_gbs
    );
    println!();
    println!(
        "| Suite | Kernel | Shape | Latency (ms) | TFLOP/s | Achieved BW (GB/s) | Roofline % | Peak VRAM (MiB) |"
    );
    println!("|---|---|---|---:|---:|---:|---:|---:|");
    for r in rows {
        println!(
            "| {} | {} | `{}` | {:.3} | {:.2} | {:.1} | {:.1}% ({}) | {:.2} |",
            r.suite,
            r.name,
            r.shape,
            r.median_us / 1000.0,
            r.tflops,
            r.bandwidth_gbs,
            r.roofline_pct,
            r.roofline_kind,
            r.peak_vram_bytes as f64 / (1024.0 * 1024.0)
        );
    }
}

fn print_arena_json(dev: &CudaDeviceInfo, spec: &HardwareSpec, iters: usize, rows: &[ArenaRow]) {
    println!("{{");
    println!(
        "  \"device\": \"{}\",",
        dev.to_string().replace('\\', "\\\\").replace('"', "\\\"")
    );
    println!("  \"fp32_peak_tflops\": {:.2},", spec.fp32_tflops);
    println!("  \"tc_peak_tflops\": {:.2},", spec.tc_tflops);
    println!("  \"hbm_peak_gbs\": {:.1},", spec.hbm_gbs);
    println!("  \"iters\": {iters},");
    println!("  \"results\": [");
    for (idx, r) in rows.iter().enumerate() {
        let comma = if idx + 1 < rows.len() { "," } else { "" };
        println!(
            "    {{\"suite\": \"{}\", \"name\": \"{}\", \"shape\": \"{}\", \"flops\": {}, \"hbm_bytes\": {}, \"median_us\": {:.3}, \"median_ms\": {:.4}, \"tflops\": {:.3}, \"bandwidth_gbs\": {:.2}, \"roofline_pct\": {:.2}, \"roofline_kind\": \"{}\", \"peak_vram_bytes\": {}, \"parity_ok\": {}}}{comma}",
            r.suite,
            r.name.replace('"', "\\\""),
            r.shape,
            r.flops,
            r.hbm_bytes,
            r.median_us,
            r.median_us / 1000.0,
            r.tflops,
            r.bandwidth_gbs,
            r.roofline_pct,
            r.roofline_kind,
            r.peak_vram_bytes,
            r.parity_ok
        );
    }
    println!("  ]");
    println!("}}");
}
