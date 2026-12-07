use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use strata_cli::compile_source;
use strata_codegen_cpu::run_function_value;
use strata_codegen_ptx::{PtxTarget, emit_module_ptx};
use strata_opt::optimize_module;
use strata_roofline::{GpuTarget, analyze_function};
use strata_runtime::{CudaDeviceInfo, CudaSession, detect_cuda_devices, f32_to_f16_bits};
use strata_types::{Bf16, PackedT158};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Markdown,
    Json,
}

#[derive(Debug, Clone)]
struct BenchRow {
    name: String,
    kernel_fn: String,
    roofline_target: String,
    static_flops: u64,
    static_hbm_bytes: u64,
    arithmetic_intensity: f64,
    bottleneck: String,
    ptx_target: String,
    ptx_bytes: usize,
    cpu_oracle_median_us: f64,
    cuda_median_us: Option<f64>,
    cuda_peak_vram_bytes: Option<u64>,
    cuda_status: String,
}

pub fn cmd_bench(rest: &[String], color: bool) -> ExitCode {
    let mut suite_path: Option<String> = None;
    let mut format = OutputFormat::Markdown;
    let mut target = GpuTarget::A100;
    let mut iters: usize = 5;
    let mut arena_mode = false;
    let mut idx = 0;

    while idx < rest.len() {
        match rest[idx].as_str() {
            "--arena" => {
                arena_mode = true;
                idx += 1;
            }
            "--format" => {
                let Some(fmt_str) = rest.get(idx + 1) else {
                    eprintln!("error: `--format` requires `markdown` or `json`");
                    return ExitCode::from(2);
                };
                format = match fmt_str.as_str() {
                    "markdown" | "md" => OutputFormat::Markdown,
                    "json" => OutputFormat::Json,
                    other => {
                        eprintln!(
                            "error: unknown `--format` `{other}` (expected `markdown` or `json`)"
                        );
                        return ExitCode::from(2);
                    }
                };
                idx += 2;
            }
            "--target" => {
                let Some(t) = rest.get(idx + 1) else {
                    eprintln!("error: `--target` requires `a100`, `h100`, or `b200`");
                    return ExitCode::from(2);
                };
                match GpuTarget::parse_name(t) {
                    Some(parsed) => target = parsed,
                    None => {
                        eprintln!(
                            "error: unknown GPU target `{t}` (expected `a100`, `h100`, or `b200`)"
                        );
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--iters" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--iters` requires a positive integer");
                    return ExitCode::from(2);
                };
                match raw.parse::<usize>() {
                    Ok(n) if n > 0 => iters = n,
                    _ => {
                        eprintln!("error: invalid `--iters` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option `{arg}` for `strata bench`");
                return ExitCode::from(2);
            }
            path => {
                suite_path = Some(path.to_owned());
                idx += 1;
            }
        }
    }

    if arena_mode {
        return crate::arena::cmd_arena(format == OutputFormat::Json, iters);
    }

    let root = PathBuf::from(suite_path.unwrap_or_else(|| "bench/suites".to_owned()));
    let files = match collect_bench_files(&root) {
        Ok(f) if !f.is_empty() => f,
        Ok(_) => {
            eprintln!(
                "error: no `.str` benchmark files found in `{}`",
                root.display()
            );
            return ExitCode::from(1);
        }
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };

    let cuda_dev: Option<CudaDeviceInfo> = detect_cuda_devices()
        .ok()
        .and_then(|devs| devs.into_iter().next());
    let cuda_session = cuda_dev
        .as_ref()
        .and_then(|d| CudaSession::new(d.ordinal).ok());

    let ptx_static_target = match target {
        GpuTarget::A100 | GpuTarget::AppleM6Metal4 => PtxTarget::Sm80,
        GpuTarget::H100 | GpuTarget::B200 => PtxTarget::Sm90,
    };

    let default_dims = BTreeMap::from([
        ("M".to_owned(), 2048_u64),
        ("K".to_owned(), 2048_u64),
        ("N".to_owned(), 2048_u64),
        ("T".to_owned(), 1024_u64),
        ("D".to_owned(), 512_u64),
        ("B".to_owned(), 4_u64),
    ]);

    let mut rows = Vec::with_capacity(files.len());
    for file in &files {
        match run_single_benchmark(
            file,
            target,
            ptx_static_target,
            &default_dims,
            iters,
            cuda_session.as_ref(),
            color,
        ) {
            Ok(row) => rows.push(row),
            Err(err) => {
                eprintln!("bench error in `{}`: {err}", file.display());
                return ExitCode::from(1);
            }
        }
    }

    match format {
        OutputFormat::Markdown => print_markdown(&rows, target, cuda_dev.as_ref(), iters),
        OutputFormat::Json => print_json(&rows, target, cuda_dev.as_ref(), iters),
    }

    ExitCode::SUCCESS
}

fn collect_bench_files(path: &Path) -> Result<Vec<PathBuf>, String> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let entries = fs::read_dir(path).map_err(|e| {
        format!(
            "failed to read benchmark directory `{}`: {e}",
            path.display()
        )
    })?;
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("failed to read directory entry: {e}"))?;
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("str") {
            files.push(p);
        }
    }
    files.sort();
    Ok(files)
}

fn run_single_benchmark(
    file: &Path,
    roofline_target: GpuTarget,
    ptx_static_target: PtxTarget,
    default_dims: &BTreeMap<String, u64>,
    iters: usize,
    cuda_session: Option<&CudaSession>,
    color: bool,
) -> Result<BenchRow, String> {
    let path_str = file.to_string_lossy().into_owned();
    let stem = file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("bench")
        .to_owned();
    let source = fs::read_to_string(file).map_err(|e| format!("read failed: {e}"))?;
    let module = compile_source(&path_str, &source, color)?;
    let (opt_mod, _) = optimize_module(&module).map_err(|e| format!("opt failed: {e}"))?;

    // Select primary kernel function matching file stem (or first non-main function).
    let kernel_fn = opt_mod
        .functions
        .iter()
        .find(|(_, f)| f.name == stem)
        .or_else(|| opt_mod.functions.iter().find(|(_, f)| f.name != "main"))
        .or_else(|| opt_mod.functions.iter().next())
        .map(|(_, f)| f.name.clone())
        .ok_or_else(|| "module contains no functions".to_owned())?;

    let report = analyze_function(&opt_mod, &kernel_fn, roofline_target, default_dims)
        .map_err(|e| format!("roofline failed: {e}"))?;

    let ptx_static = emit_module_ptx(&opt_mod, ptx_static_target, default_dims)
        .map_err(|e| format!("PTX emit failed: {e}"))?;

    // Measure REAL CPU reference oracle timing on `main()`.
    let _ =
        run_function_value(&module, "main", &[]).map_err(|e| format!("CPU warmup failed: {e}"))?;
    let mut cpu_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ =
            run_function_value(&module, "main", &[]).map_err(|e| format!("CPU run failed: {e}"))?;
        cpu_samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let cpu_oracle_median_us = median(&mut cpu_samples);

    // Measure REAL CUDA hardware event timings & peak VRAM when a live GPU is present.
    let (cuda_median_us, cuda_peak_vram_bytes, cuda_status) = match cuda_session {
        Some(session) => match session.device.best_ptx_target() {
            Some(gpu_ptx_target) => {
                let gpu_ptx = emit_module_ptx(&opt_mod, gpu_ptx_target, default_dims)
                    .map_err(|e| format!("GPU PTX emit failed: {e}"))?;
                match run_live_cuda_bench(session, &gpu_ptx, &kernel_fn, iters) {
                    Ok((us, vram, kind_label)) => {
                        (Some(us), Some(vram), format!("measured ({kind_label})"))
                    }
                    Err(e) => (None, None, format!("skipped ({e})")),
                }
            }
            None => (
                None,
                None,
                format!(
                    "skipped (sm_{}{} unsupported)",
                    session.device.compute_major, session.device.compute_minor
                ),
            ),
        },
        None => (None, None, "skipped (no CUDA device)".to_owned()),
    };

    Ok(BenchRow {
        name: stem,
        kernel_fn,
        roofline_target: roofline_target.as_str().to_owned(),
        static_flops: report.total_flops,
        static_hbm_bytes: report.hbm_bytes_total,
        arithmetic_intensity: report.arithmetic_intensity,
        bottleneck: format!("{:?}", report.bottleneck),
        ptx_target: ptx_static_target.sm_str().to_owned(),
        ptx_bytes: ptx_static.len(),
        cpu_oracle_median_us,
        cuda_median_us,
        cuda_peak_vram_bytes,
        cuda_status,
    })
}

fn run_live_cuda_bench(
    session: &CudaSession,
    ptx: &str,
    kernel_fn: &str,
    iters: usize,
) -> Result<(f64, u64, &'static str), String> {
    let loaded = session
        .load_ptx(ptx)
        .map_err(|e| format!("PTX JIT failed: {e}"))?;

    let mega_sym = format!("{kernel_fn}_megakernel");
    let moe_sym = format!("{kernel_fn}_jagged_moe");

    if ptx.contains(&format!(".entry {mega_sym}(")) {
        // Persistent @step megakernel live GPU benchmark (65,536 parameters, 0 mid-step host sync).
        let n_elems: u32 = 65_536;
        let grid_ctas: u32 = (session.device.sm_count.clamp(1, 4)) as u32;
        let w = vec![0.5_f32; n_elems as usize];
        let g = vec![0.01_f32; n_elems as usize];
        let z = vec![0.0_f32; n_elems as usize];
        let d_w = session
            .alloc_and_upload_f32(&w)
            .map_err(|e| e.to_string())?;
        let d_g = session
            .alloc_and_upload_f32(&g)
            .map_err(|e| e.to_string())?;
        let d_m = session
            .alloc_and_upload_f32(&z)
            .map_err(|e| e.to_string())?;
        let d_v = session
            .alloc_and_upload_f32(&z)
            .map_err(|e| e.to_string())?;
        let d_q = session
            .alloc_and_upload_u32(&[0_u32; 4])
            .map_err(|e| e.to_string())?;
        let d_bar = session
            .alloc_and_upload_u32(&[0_u32; 16])
            .map_err(|e| e.to_string())?;

        let bench_vram = session.current_vram_bytes();
        let mut samples = Vec::with_capacity(iters);
        for run_idx in 0..=iters {
            d_q.copy_from_host_u32(&[0_u32; 4])
                .map_err(|e| e.to_string())?;
            d_bar
                .copy_from_host_u32(&[0_u32; 16])
                .map_err(|e| e.to_string())?;
            let mut pw = d_w.as_device_ptr();
            let mut pg = d_g.as_device_ptr();
            let mut pm = d_m.as_device_ptr();
            let mut pv = d_v.as_device_ptr();
            let mut pq = d_q.as_device_ptr();
            let mut pbar = d_bar.as_device_ptr();
            let mut pe = n_elems;
            let mut ptiles: u32 = 256;
            let mut plr: f32 = 1e-3;
            let mut pwd: f32 = 1e-2;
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
            let timing = session
                .launch_kernel_timed(
                    &loaded,
                    &mega_sym,
                    (grid_ctas, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
                .map_err(|e| e.to_string())?;
            if run_idx > 0 {
                samples.push(timing.elapsed_us);
            }
        }
        return Ok((median(&mut samples), bench_vram, "persistent megakernel"));
    }

    if ptx.contains(&format!(".entry {moe_sym}(")) {
        // Zero-padding CSR Jagged MoE live GPU benchmark (256 tokens, 8 experts, D=128, top_k=2).
        let experts: u32 = 8;
        let total_routed: u32 = 512; // 256 tokens * top_k=2, zero padding
        let d_in: u32 = 128;
        let d_out: u32 = 128;
        let offsets: Vec<u32> = (0..=experts)
            .map(|e| e * (total_routed / experts))
            .collect();
        let x_packed = vec![0.25_f32; (total_routed * d_in) as usize];
        let w_exp = vec![0.125_f32; (experts * d_in * d_out) as usize];
        let d_xp = session
            .alloc_and_upload_f32(&x_packed)
            .map_err(|e| e.to_string())?;
        let d_off = session
            .alloc_and_upload_u32(&offsets)
            .map_err(|e| e.to_string())?;
        let d_we = session
            .alloc_and_upload_f32(&w_exp)
            .map_err(|e| e.to_string())?;
        let d_yo = session
            .alloc_bytes((total_routed * d_out) as usize * 4)
            .map_err(|e| e.to_string())?;

        let mut p_xp = d_xp.as_device_ptr();
        let mut p_off = d_off.as_device_ptr();
        let mut p_we = d_we.as_device_ptr();
        let mut p_yo = d_yo.as_device_ptr();
        let mut p_di = d_in;
        let mut p_do = d_out;
        let mut params: [*mut c_void; 6] = [
            (&mut p_xp as *mut u64).cast(),
            (&mut p_off as *mut u64).cast(),
            (&mut p_we as *mut u64).cast(),
            (&mut p_yo as *mut u64).cast(),
            (&mut p_di as *mut u32).cast(),
            (&mut p_do as *mut u32).cast(),
        ];

        let bench_vram = session.current_vram_bytes();
        let mut samples = Vec::with_capacity(iters);
        for run_idx in 0..=iters {
            let timing = session
                .launch_kernel_timed(
                    &loaded,
                    &moe_sym,
                    (
                        d_out.div_ceil(64),
                        (total_routed / experts).div_ceil(64),
                        experts,
                    ),
                    (16, 16, 1),
                    0,
                    &mut params,
                )
                .map_err(|e| e.to_string())?;
            if run_idx > 0 {
                samples.push(timing.elapsed_us);
            }
        }
        return Ok((median(&mut samples), bench_vram, "jagged CSR MoE"));
    }

    let tc_sym = format!("{kernel_fn}_tc");
    if ptx.contains(&format!(".entry {tc_sym}(")) {
        // High-throughput warp-level Tensor Core (`ldmatrix.x4` + `mma.sync`) live GPU benchmark (512^3).
        let (m, k, n) = (512_u32, 512_u32, 512_u32);
        let use_bf16 = session
            .device
            .best_ptx_target()
            .is_some_and(PtxTarget::supports_cp_async);
        let a_val = if use_bf16 {
            Bf16::from_f32(0.25).to_bits()
        } else {
            f32_to_f16_bits(0.25)
        };
        let b_val = if use_bf16 {
            Bf16::from_f32(0.5).to_bits()
        } else {
            f32_to_f16_bits(0.5)
        };
        let a_host = vec![a_val; (m * k) as usize];
        let b_host = vec![b_val; (k * n) as usize];
        let d_a = session
            .alloc_and_upload_u16(&a_host)
            .map_err(|e| e.to_string())?;
        let d_b = session
            .alloc_and_upload_u16(&b_host)
            .map_err(|e| e.to_string())?;
        let d_c = session
            .alloc_bytes((m * n) as usize * 4)
            .map_err(|e| e.to_string())?;

        let bench_vram = session.current_vram_bytes();
        let mut pa = d_a.as_device_ptr();
        let mut pb = d_b.as_device_ptr();
        let mut pc = d_c.as_device_ptr();
        let mut pm = m;
        let mut pk = k;
        let mut pn = n;
        let mut params: [*mut c_void; 6] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
        ];

        let mut samples = Vec::with_capacity(iters);
        for run_idx in 0..=iters {
            let timing = session
                .launch_kernel_timed(
                    &loaded,
                    &tc_sym,
                    (n.div_ceil(64), m.div_ceil(64), 1),
                    (128, 1, 1),
                    0,
                    &mut params,
                )
                .map_err(|e| e.to_string())?;
            if run_idx > 0 {
                samples.push(timing.elapsed_us);
            }
        }
        return Ok((
            median(&mut samples),
            bench_vram,
            "TensorCore ldmatrix+mma 512^3",
        ));
    }

    let twobit_sym = format!("{kernel_fn}_twobit");
    if ptx.contains(&format!(".entry {twobit_sym}(")) {
        // Warp-speed TwoBitFast bit-parallel unpack + Tensor Core (`ldmatrix.x4` + `mma.sync`) benchmark (512^3).
        let (m, k, n) = (512_u32, 512_u32, 512_u32);
        let use_bf16 = session
            .device
            .best_ptx_target()
            .is_some_and(PtxTarget::supports_cp_async);
        let a_val = if use_bf16 {
            Bf16::from_f32(0.25).to_bits()
        } else {
            f32_to_f16_bits(0.25)
        };
        let a_host = vec![a_val; (m * k) as usize];
        let trits: Vec<i8> = (0..(k * n)).map(|i| ((i % 3) as i8) - 1).collect();
        let packed = PackedT158::pack_with_layout(&trits, strata_types::TernaryLayout::TwoBitFast)
            .map_err(|e| e.to_string())?;
        let bytes = packed
            .storage_bytes_slice()
            .ok_or_else(|| "expected contiguous TwoBitFast packed bytes".to_owned())?;
        let d_a = session
            .alloc_and_upload_u16(&a_host)
            .map_err(|e| e.to_string())?;
        let d_b = session
            .alloc_and_upload_u8(bytes)
            .map_err(|e| e.to_string())?;
        let d_c = session
            .alloc_bytes((m * n) as usize * 4)
            .map_err(|e| e.to_string())?;

        let bench_vram = session.current_vram_bytes();
        let mut pa = d_a.as_device_ptr();
        let mut pb = d_b.as_device_ptr();
        let mut pc = d_c.as_device_ptr();
        let mut pm = m;
        let mut pk = k;
        let mut pn = n;
        let mut params: [*mut c_void; 6] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
        ];

        let mut samples = Vec::with_capacity(iters);
        for run_idx in 0..=iters {
            let timing = session
                .launch_kernel_timed(
                    &loaded,
                    &twobit_sym,
                    (n.div_ceil(64), m.div_ceil(32), 1),
                    (128, 1, 1),
                    0,
                    &mut params,
                )
                .map_err(|e| e.to_string())?;
            if run_idx > 0 {
                samples.push(timing.elapsed_us);
            }
        }
        return Ok((
            median(&mut samples),
            bench_vram,
            "t1.58 TwoBitFast TensorCore 512^3",
        ));
    }

    if ptx.contains(&format!(".entry {kernel_fn}(")) {
        // Dense (128x128x8 8x8 reg-tiled) or packed t1.58 Radix3x5 LUT (64x64x16) tiled GEMM (512^3).
        let (m, k, n) = (512_u32, 512_u32, 512_u32);
        let a_host = vec![0.25_f32; (m * k) as usize];
        let d_a = session
            .alloc_and_upload_f32(&a_host)
            .map_err(|e| e.to_string())?;
        let d_c = session
            .alloc_bytes((m * n) as usize * 4)
            .map_err(|e| e.to_string())?;

        let is_t158 = ptx.contains("t1.58_reg_unpack=true");
        let (d_b, tile_sz, label) = if is_t158 {
            let trits: Vec<i8> = (0..(k * n)).map(|i| ((i % 3) as i8) - 1).collect();
            let packed = PackedT158::pack(&trits).map_err(|e| e.to_string())?;
            let bytes = packed
                .storage_bytes_slice()
                .ok_or_else(|| "expected contiguous Radix3x5 packed bytes".to_owned())?;
            (
                session
                    .alloc_and_upload_u8(bytes)
                    .map_err(|e| e.to_string())?,
                64_u32,
                "t1.58 Radix3x5 LUT 64x64 512^3",
            )
        } else {
            let b_host = vec![0.5_f32; (k * n) as usize];
            (
                session
                    .alloc_and_upload_f32(&b_host)
                    .map_err(|e| e.to_string())?,
                128_u32,
                "FP32 128x128 8x8 reg-tiled 512^3",
            )
        };

        let bench_vram = session.current_vram_bytes();
        let mut pa = d_a.as_device_ptr();
        let mut pb = d_b.as_device_ptr();
        let mut pc = d_c.as_device_ptr();
        let mut pm = m;
        let mut pk = k;
        let mut pn = n;
        let mut params: [*mut c_void; 6] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
        ];

        let mut samples = Vec::with_capacity(iters);
        for run_idx in 0..=iters {
            let timing = session
                .launch_kernel_timed(
                    &loaded,
                    kernel_fn,
                    (n.div_ceil(tile_sz), m.div_ceil(tile_sz), 1),
                    (16, 16, 1),
                    0,
                    &mut params,
                )
                .map_err(|e| e.to_string())?;
            if run_idx > 0 {
                samples.push(timing.elapsed_us);
            }
        }
        return Ok((median(&mut samples), bench_vram, label));
    }

    Err(format!("no launchable PTX entry found for `{kernel_fn}`"))
}

fn median(samples: &mut [f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn print_markdown(
    rows: &[BenchRow],
    target: GpuTarget,
    cuda_dev: Option<&CudaDeviceInfo>,
    iters: usize,
) {
    println!("# Strata Benchmark Report");
    println!();
    println!("- **Static Roofline Target:** `{}`", target.as_str());
    match cuda_dev {
        Some(d) => println!(
            "- **Live CUDA Hardware:** `{d}` (`iters={iters}`, measured via `cuEventElapsedTime`)"
        ),
        None => println!(
            "- **Live CUDA Hardware:** `none detected (CPU oracle + static roofline + PTX verifier)`"
        ),
    }
    println!();
    println!(
        "| Benchmark | Kernel | Static FLOPs | Static HBM (B) | AI (F/B) | Bottleneck | PTX ({}) | CPU Oracle (us) | Live CUDA (us) | Peak VRAM (B) | GPU Status |",
        rows.first().map_or("sm_80", |r| r.ptx_target.as_str())
    );
    println!("|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|");
    for r in rows {
        let gpu_us = r
            .cuda_median_us
            .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}"));
        let vram = r
            .cuda_peak_vram_bytes
            .map_or_else(|| "-".to_owned(), |v| v.to_string());
        println!(
            "| `{}` | `{}` | {} | {} | {:.2} | {} | {} B | {:.2} | {} | {} | {} |",
            r.name,
            r.kernel_fn,
            r.static_flops,
            r.static_hbm_bytes,
            r.arithmetic_intensity,
            r.bottleneck,
            r.ptx_bytes,
            r.cpu_oracle_median_us,
            gpu_us,
            vram,
            r.cuda_status
        );
    }
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn print_json(
    rows: &[BenchRow],
    target: GpuTarget,
    cuda_dev: Option<&CudaDeviceInfo>,
    iters: usize,
) {
    println!("{{");
    println!(
        "  \"roofline_target\": \"{}\",",
        json_escape(target.as_str())
    );
    match cuda_dev {
        Some(d) => println!("  \"cuda_device\": \"{}\",", json_escape(&d.to_string())),
        None => println!("  \"cuda_device\": null,"),
    }
    println!("  \"iters\": {iters},");
    println!("  \"benchmarks\": [");
    for (idx, r) in rows.iter().enumerate() {
        let comma = if idx + 1 < rows.len() { "," } else { "" };
        let gpu_us = r
            .cuda_median_us
            .map_or_else(|| "null".to_owned(), |v| format!("{v:.3}"));
        let vram = r
            .cuda_peak_vram_bytes
            .map_or_else(|| "null".to_owned(), |v| v.to_string());
        println!(
            "    {{\"name\": \"{}\", \"kernel\": \"{}\", \"roofline_target\": \"{}\", \"static_flops\": {}, \"static_hbm_bytes\": {}, \"arithmetic_intensity\": {:.4}, \"bottleneck\": \"{}\", \"ptx_target\": \"{}\", \"ptx_bytes\": {}, \"cpu_oracle_median_us\": {:.3}, \"cuda_median_us\": {}, \"cuda_peak_vram_bytes\": {}, \"cuda_status\": \"{}\"}}{comma}",
            json_escape(&r.name),
            json_escape(&r.kernel_fn),
            json_escape(&r.roofline_target),
            r.static_flops,
            r.static_hbm_bytes,
            r.arithmetic_intensity,
            json_escape(&r.bottleneck),
            json_escape(&r.ptx_target),
            r.ptx_bytes,
            r.cpu_oracle_median_us,
            gpu_us,
            vram,
            json_escape(&r.cuda_status),
        );
    }
    println!("  ]");
    println!("}}");
}
