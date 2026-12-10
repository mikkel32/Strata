//! Milestone 32 — Live Physical GPU Silicon Introspection (`strata-hw-probe`).
//!
//! Queries real device hardware attributes directly via NVIDIA Driver API (`cuDeviceGetAttribute`,
//! `cuDeviceGetUuid`, `cuMemGetInfo_v2`) and executes a `< 50 ms` micro-probe suite measuring
//! actual sustained HBM bandwidth, L2 resident bandwidth, FP32 FMA peak, and Tensor Core peak,
//! cached per physical device UUID in `.strata-cache/hw_profile.json`.

#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{c_int, c_void};
use std::fmt;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;

use strata_codegen_ptx::emit_hw_probe_only_ptx;
use strata_opt::SiliconSpec;
use strata_roofline::{GpuTarget, HardwareProfile};

use crate::ffi::{
    CU_DEVICE_ATTRIBUTE_CLOCK_RATE, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, CU_DEVICE_ATTRIBUTE_WARP_SIZE, CuDevice,
};
use crate::{CudaEvent, CudaSession, RuntimeError, check_cu};

/// Complete physical + empirically measured hardware profile of the live CUDA GPU.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveHardwareProfile {
    pub ordinal: i32,
    pub device_uuid: String,
    pub device_name: String,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub sm_count: u32,
    pub cuda_cores_per_sm: u32,
    pub total_cuda_cores: u32,
    pub warp_size: u32,
    pub max_threads_per_block: u32,
    pub max_threads_per_sm: u32,
    pub max_blocks_per_sm: u32,
    pub max_regs_per_block: u32,
    pub max_regs_per_sm: u32,
    pub max_sram_per_block: u64,
    pub max_sram_per_block_optin: u64,
    pub max_sram_per_sm: u64,
    pub l2_cache_bytes: u64,
    pub max_persisting_l2_bytes: u64,
    pub max_access_policy_window_bytes: u64,
    pub mem_bus_width_bits: u32,
    pub mem_clock_khz: u32,
    pub sm_clock_khz: u32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub measured_hbm_bw_gb_s: f64,
    pub measured_l2_bw_gb_s: f64,
    pub measured_fp32_tflops: f64,
    pub measured_tc_tflops: f64,
    pub supports_fp8_mma: bool,
    pub measured_fp8_tflops_est: f64,
    pub probe_wall_ms: f64,
    pub from_cache: bool,
}

impl LiveHardwareProfile {
    /// Convert into `strata_opt::SiliconSpec` for the wave-quantized evolutionary superoptimizer.
    #[must_use]
    pub fn to_silicon_spec(&self) -> SiliconSpec {
        SiliconSpec {
            device_name: self.device_name.clone(),
            device_uuid: self.device_uuid.clone(),
            compute_major: self.compute_major,
            compute_minor: self.compute_minor,
            sm_count: self.sm_count,
            max_threads_per_sm: self.max_threads_per_sm,
            max_blocks_per_sm: self.max_blocks_per_sm,
            max_regs_per_sm: self.max_regs_per_sm,
            max_regs_per_block: self.max_regs_per_block,
            max_sram_per_block: self.max_sram_per_block,
            max_sram_per_block_optin: self.max_sram_per_block_optin,
            max_sram_per_sm: self.max_sram_per_sm,
            l2_cache_bytes: self.l2_cache_bytes,
            measured_hbm_bw_gb_s: self.measured_hbm_bw_gb_s,
            measured_l2_bw_gb_s: self.measured_l2_bw_gb_s,
            measured_fp32_tflops: self.measured_fp32_tflops,
            measured_tc_tflops: self.measured_tc_tflops,
            measured_fp8_tflops: self.measured_fp8_tflops_est,
            supports_fp8_mma: self.supports_fp8_mma,
            max_persisting_l2_bytes: self.max_persisting_l2_bytes,
            total_vram_bytes: self.total_vram_bytes,
            free_vram_bytes: self.free_vram_bytes,
        }
    }

    /// Convert directly into a `strata_roofline::HardwareProfile` carrying live measured ceilings.
    #[must_use]
    pub fn to_roofline_profile(&self) -> HardwareProfile {
        let base = if self.compute_major >= 10 {
            GpuTarget::B200
        } else if self.compute_major >= 9 {
            GpuTarget::H100
        } else {
            GpuTarget::A100
        };
        HardwareProfile::from_measured(
            base,
            self.sm_count,
            self.measured_fp32_tflops,
            self.measured_tc_tflops,
            self.measured_hbm_bw_gb_s,
            self.l2_cache_bytes,
            self.measured_l2_bw_gb_s,
            self.max_sram_per_sm,
            self.max_regs_per_sm,
        )
    }

    /// Render compact JSON for CLI, cache, and Python `strata_torch.hw_profile()`.
    #[must_use]
    pub fn to_json(&self) -> String {
        let esc_name = self.device_name.replace('\\', "\\\\").replace('"', "\\\"");
        let esc_uuid = self.device_uuid.replace('\\', "\\\\").replace('"', "\\\"");
        format!(
            concat!(
                "{{\n",
                "  \"ordinal\": {},\n",
                "  \"device_uuid\": \"{}\",\n",
                "  \"device_name\": \"{}\",\n",
                "  \"compute_major\": {},\n",
                "  \"compute_minor\": {},\n",
                "  \"sm_count\": {},\n",
                "  \"cuda_cores_per_sm\": {},\n",
                "  \"total_cuda_cores\": {},\n",
                "  \"warp_size\": {},\n",
                "  \"max_threads_per_block\": {},\n",
                "  \"max_threads_per_sm\": {},\n",
                "  \"max_blocks_per_sm\": {},\n",
                "  \"max_regs_per_block\": {},\n",
                "  \"max_regs_per_sm\": {},\n",
                "  \"max_sram_per_block\": {},\n",
                "  \"max_sram_per_block_optin\": {},\n",
                "  \"max_sram_per_sm\": {},\n",
                "  \"l2_cache_bytes\": {},\n",
                "  \"max_persisting_l2_bytes\": {},\n",
                "  \"max_access_policy_window_bytes\": {},\n",
                "  \"mem_bus_width_bits\": {},\n",
                "  \"mem_clock_khz\": {},\n",
                "  \"sm_clock_khz\": {},\n",
                "  \"total_vram_bytes\": {},\n",
                "  \"free_vram_bytes\": {},\n",
                "  \"measured_hbm_bw_gb_s\": {:.2},\n",
                "  \"measured_l2_bw_gb_s\": {:.2},\n",
                "  \"measured_fp32_tflops\": {:.3},\n",
                "  \"measured_tc_tflops\": {:.3},\n",
                "  \"supports_fp8_mma\": {},\n",
                "  \"measured_fp8_tflops_est\": {:.3},\n",
                "  \"probe_wall_ms\": {:.2},\n",
                "  \"from_cache\": {}\n",
                "}}\n"
            ),
            self.ordinal,
            esc_uuid,
            esc_name,
            self.compute_major,
            self.compute_minor,
            self.sm_count,
            self.cuda_cores_per_sm,
            self.total_cuda_cores,
            self.warp_size,
            self.max_threads_per_block,
            self.max_threads_per_sm,
            self.max_blocks_per_sm,
            self.max_regs_per_block,
            self.max_regs_per_sm,
            self.max_sram_per_block,
            self.max_sram_per_block_optin,
            self.max_sram_per_sm,
            self.l2_cache_bytes,
            self.max_persisting_l2_bytes,
            self.max_access_policy_window_bytes,
            self.mem_bus_width_bits,
            self.mem_clock_khz,
            self.sm_clock_khz,
            self.total_vram_bytes,
            self.free_vram_bytes,
            self.measured_hbm_bw_gb_s,
            self.measured_l2_bw_gb_s,
            self.measured_fp32_tflops,
            self.measured_tc_tflops,
            self.supports_fp8_mma,
            self.measured_fp8_tflops_est,
            self.probe_wall_ms,
            self.from_cache
        )
    }
}

impl fmt::Display for LiveHardwareProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Live Silicon Profile: {} (sm_{}{}, UUID {})",
            self.device_name, self.compute_major, self.compute_minor, self.device_uuid
        )?;
        writeln!(
            f,
            "  Compute Units : {} SMs x {} cores/SM = {} CUDA cores @ {:.0} MHz",
            self.sm_count,
            self.cuda_cores_per_sm,
            self.total_cuda_cores,
            f64::from(self.sm_clock_khz) / 1000.0
        )?;
        writeln!(
            f,
            "  SM Resources  : max {} threads/SM, {} blocks/SM, {} regs/SM, {:.0} KiB opt-in SRAM ({:.0} KiB/SM)",
            self.max_threads_per_sm,
            self.max_blocks_per_sm,
            self.max_regs_per_sm,
            self.max_sram_per_block_optin as f64 / 1024.0,
            self.max_sram_per_sm as f64 / 1024.0
        )?;
        writeln!(
            f,
            "  Memory System : {:.2} / {:.2} GiB free/total VRAM | {:.2} MiB L2 | {}-bit bus @ {:.0} MHz",
            self.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.l2_cache_bytes as f64 / (1024.0 * 1024.0),
            self.mem_bus_width_bits,
            f64::from(self.mem_clock_khz) / 1000.0
        )?;
        write!(
            f,
            "  Live Ceilings : HBM {:.1} GB/s | L2 {:.1} GB/s | FP32 {:.2} TFLOP/s | TC {:.2} TFLOP/s (probe {:.1} ms{})",
            self.measured_hbm_bw_gb_s,
            self.measured_l2_bw_gb_s,
            self.measured_fp32_tflops,
            self.measured_tc_tflops,
            self.probe_wall_ms,
            if self.from_cache { ", cached" } else { "" }
        )
    }
}

const fn cuda_cores_per_sm_for_cc(major: u32, minor: u32) -> u32 {
    match (major, minor) {
        (7, 5) => 64,             // Turing
        (8, 0) => 64,             // Ampere GA100
        (8, 6 | 9) => 128,        // Ampere GA10x / Ada
        (9, 0) => 128,            // Hopper
        (10, _) | (12, _) => 128, // Blackwell
        _ => 64,
    }
}

/// Query live free and total GPU VRAM directly via `cuMemGetInfo_v2`.
pub fn query_live_vram_bytes(session: &CudaSession) -> Result<(u64, u64), RuntimeError> {
    let mut free: usize = 0;
    let mut total: usize = 0;
    // SAFETY: `session` holds an active CUDA context and valid pointers.
    check_cu("cuMemGetInfo_v2", unsafe {
        (session.inner.api.cu_mem_get_info)(&mut free, &mut total)
    })?;
    Ok((free as u64, total as u64))
}

fn get_dev_attr(session: &CudaSession, dev: CuDevice, attr: c_int, fallback: i32) -> i32 {
    let mut val: c_int = 0;
    // SAFETY: Valid device handle and attribute code.
    let rc = unsafe { (session.inner.api.cu_device_get_attribute)(&mut val, attr, dev) };
    if rc == 0 && val > 0 { val } else { fallback }
}

fn query_device_uuid(session: &CudaSession, dev: CuDevice) -> String {
    if let Some(f) = session.inner.api.cu_device_get_uuid {
        let mut bytes = [0_u8; 16];
        // SAFETY: Valid 16-byte UUID buffer and device handle.
        if unsafe { f(&mut bytes, dev) } == 0 {
            let mut s = String::from("GPU-");
            for (i, b) in bytes.iter().enumerate() {
                if matches!(i, 4 | 6 | 8 | 10) {
                    s.push('-');
                }
                let _ = write!(s, "{b:02x}");
            }
            return s;
        }
    }
    format!(
        "GPU-ord{}-sm{}{}-{}",
        session.device.ordinal,
        session.device.compute_major,
        session.device.compute_minor,
        session.device.sm_count
    )
}

/// Probe the live GPU's physical attributes and empirically measure HBM/L2/FP32/TC ceilings.
///
/// Results are cached per physical device UUID in `cache_path` (e.g. `.strata-cache/hw_profile.json`),
/// while `free_vram_bytes` is ALWAYS refreshed live via `cuMemGetInfo_v2`!
pub fn probe_live_hardware(
    session: &CudaSession,
    cache_path: &Path,
    force_reprobe: bool,
) -> Result<LiveHardwareProfile, RuntimeError> {
    let mut dev: CuDevice = 0;
    check_cu("cuDeviceGet", unsafe {
        (session.inner.api.cu_device_get)(&mut dev, session.device.ordinal)
    })?;
    let uuid = query_device_uuid(session, dev);
    let (free_vram, total_vram) = query_live_vram_bytes(session)?;

    let major = session.device.compute_major.max(0) as u32;
    let minor = session.device.compute_minor.max(0) as u32;
    let sm_count = session.device.sm_count.max(1) as u32;
    let cores_per_sm = cuda_cores_per_sm_for_cc(major, minor);

    let warp_size = get_dev_attr(session, dev, CU_DEVICE_ATTRIBUTE_WARP_SIZE, 32) as u32;
    let max_threads_per_block = get_dev_attr(
        session,
        dev,
        CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
        1024,
    ) as u32;
    let max_threads_per_sm = get_dev_attr(
        session,
        dev,
        CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
        1024,
    ) as u32;
    let max_blocks_per_sm = get_dev_attr(
        session,
        dev,
        CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR,
        16,
    ) as u32;
    let max_regs_per_block = get_dev_attr(
        session,
        dev,
        CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK,
        65536,
    ) as u32;
    let max_regs_per_sm = get_dev_attr(
        session,
        dev,
        CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
        65536,
    ) as u32;
    let max_sram_per_block = get_dev_attr(
        session,
        dev,
        CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
        49152,
    ) as u64;
    let max_sram_per_block_optin = get_dev_attr(
        session,
        dev,
        CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        max_sram_per_block as i32,
    ) as u64;
    let max_sram_per_sm = get_dev_attr(
        session,
        dev,
        CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
        65536,
    ) as u64;
    let l2_cache_bytes = get_dev_attr(
        session,
        dev,
        CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
        4 * 1024 * 1024,
    ) as u64;
    let max_persisting_l2_bytes = get_dev_attr(
        session,
        dev,
        CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
        0,
    ) as u64;
    let max_access_policy_window_bytes = get_dev_attr(
        session,
        dev,
        CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
        0,
    ) as u64;
    let supports_fp8_mma = (major == 8 && minor >= 9) || major >= 9;
    let mem_bus_width_bits = get_dev_attr(
        session,
        dev,
        CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
        256,
    ) as u32;
    let mem_clock_khz = get_dev_attr(
        session,
        dev,
        CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
        7_000_000,
    ) as u32;
    let sm_clock_khz = get_dev_attr(session, dev, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, 1_770_000) as u32;

    if !force_reprobe
        && cache_path.is_file()
        && let Ok(text) = fs::read_to_string(cache_path)
        && let Some((hbm, l2, fp32, tc)) = parse_cached_ceilings(&text, &uuid)
    {
        return Ok(LiveHardwareProfile {
            ordinal: session.device.ordinal,
            device_uuid: uuid,
            device_name: session.device.name.clone(),
            compute_major: major,
            compute_minor: minor,
            sm_count,
            cuda_cores_per_sm: cores_per_sm,
            total_cuda_cores: sm_count * cores_per_sm,
            warp_size,
            max_threads_per_block,
            max_threads_per_sm,
            max_blocks_per_sm,
            max_regs_per_block,
            max_regs_per_sm,
            max_sram_per_block,
            max_sram_per_block_optin,
            max_sram_per_sm,
            l2_cache_bytes,
            max_persisting_l2_bytes,
            max_access_policy_window_bytes,
            mem_bus_width_bits,
            mem_clock_khz,
            sm_clock_khz,
            total_vram_bytes: total_vram,
            free_vram_bytes: free_vram,
            measured_hbm_bw_gb_s: hbm,
            measured_l2_bw_gb_s: l2,
            measured_fp32_tflops: fp32,
            measured_tc_tflops: tc,
            supports_fp8_mma,
            measured_fp8_tflops_est: if supports_fp8_mma { tc * 2.0 } else { 0.0 },
            probe_wall_ms: 0.0,
            from_cache: true,
        });
    }

    // Load micro-probe kernels via forward-compatible driver PTX JIT (with automatic sm_120 -> sm_90
    // fallback if an older driver rejects PTX 8.7). Never load a mismatched-arch SASS CUBIN via
    // `load_cubin`, which throws `CUresult=209` (`CUDA_ERROR_NO_BINARY_FOR_GPU`) on consumer Blackwell
    // (`sm_120`) when compiled for `sm_90`.
    let (_loaded_target, module) =
        session.load_emitted_ptx_with_fallback(emit_hw_probe_only_ptx)?;

    let f_hbm = session.get_function(&module, "strata_probe_hbm_bw")?;
    let f_l2 = session.get_function(&module, "strata_probe_l2_bw")?;
    let f_fma = session.get_function(&module, "strata_probe_fp32_fma")?;
    let f_tc = session.get_function(&module, "strata_probe_tc_mma")?;

    // Time ONLY the micro-probe execution suite (target: < 50 ms!)
    let t_start = Instant::now();
    let ev_s = CudaEvent::new_timed(session)?;
    let ev_e = CudaEvent::new_timed(session)?;

    // 1. Sustained HBM Copy Bandwidth (32 MiB src -> 32 MiB dst = 64 MiB transferred per launch)
    let hbm_bytes: usize = 32 * 1024 * 1024;
    let d_src = session.alloc_bytes(hbm_bytes)?;
    let d_dst = session.alloc_bytes(hbm_bytes)?;
    let mut p_src = d_src.as_device_ptr();
    let mut p_dst = d_dst.as_device_ptr();
    let mut n_vec4 = (hbm_bytes / 16) as u32;
    let mut hbm_params: [*mut c_void; 3] = [
        (&mut p_src as *mut u64).cast(),
        (&mut p_dst as *mut u64).cast(),
        (&mut n_vec4 as *mut u32).cast(),
    ];
    let hbm_grid = ((sm_count * 8).min(n_vec4.div_ceil(256)), 1, 1);
    let _ = session.launch_kernel_timed(
        &module,
        "strata_probe_hbm_bw",
        hbm_grid,
        (256, 1, 1),
        0,
        &mut hbm_params,
    )?;
    let hbm_ms = time_median_ms(session, &ev_s, &ev_e, 5, || unsafe {
        session.launch_function_on_stream(
            f_hbm,
            hbm_grid,
            (256, 1, 1),
            0,
            std::ptr::null_mut(),
            &mut hbm_params,
        )
    })?;
    let measured_hbm_bw_gb_s = ((2 * hbm_bytes) as f64 / 1e9) / (hbm_ms / 1e3);

    // 2. Sustained L2 Resident Bandwidth (working set = largest pow2 <= min(L2/2, 1 MiB))
    let l2_ws_bytes: usize =
        ((l2_cache_bytes / 2).clamp(256 * 1024, 1024 * 1024) as usize).next_power_of_two() >> 1;
    let l2_ws_bytes = l2_ws_bytes.max(256 * 1024);
    let mut l2_mask_vec4 = ((l2_ws_bytes / 16) - 1) as u32;
    let mut l2_iters: u32 = 128;
    let l2_blocks = sm_count * 4;
    let d_sink = session.alloc_bytes((l2_blocks as usize) * 4)?;
    let mut p_sink = d_sink.as_device_ptr();
    let mut l2_params: [*mut c_void; 4] = [
        (&mut p_src as *mut u64).cast(),
        (&mut p_sink as *mut u64).cast(),
        (&mut l2_mask_vec4 as *mut u32).cast(),
        (&mut l2_iters as *mut u32).cast(),
    ];
    let _ = session.launch_kernel_timed(
        &module,
        "strata_probe_l2_bw",
        (l2_blocks, 1, 1),
        (256, 1, 1),
        0,
        &mut l2_params,
    )?;
    let l2_ms = time_median_ms(session, &ev_s, &ev_e, 5, || unsafe {
        session.launch_function_on_stream(
            f_l2,
            (l2_blocks, 1, 1),
            (256, 1, 1),
            0,
            std::ptr::null_mut(),
            &mut l2_params,
        )
    })?;
    // Each thread reads 64 bytes/iter across l2_blocks * 256 threads
    let l2_total_bytes = f64::from(l2_blocks) * 256.0 * f64::from(l2_iters) * 64.0;
    let measured_l2_bw_gb_s = (l2_total_bytes / 1e9) / (l2_ms / 1e3);

    // 3. Sustained FP32 FMA Peak TFLOP/s (128 FLOPs/thread/iter)
    let mut fma_iters: u32 = 512;
    let fma_blocks = sm_count * 4;
    let mut fma_params: [*mut c_void; 2] = [
        (&mut p_sink as *mut u64).cast(),
        (&mut fma_iters as *mut u32).cast(),
    ];
    let _ = session.launch_kernel_timed(
        &module,
        "strata_probe_fp32_fma",
        (fma_blocks, 1, 1),
        (256, 1, 1),
        0,
        &mut fma_params,
    )?;
    let fma_ms = time_median_ms(session, &ev_s, &ev_e, 5, || unsafe {
        session.launch_function_on_stream(
            f_fma,
            (fma_blocks, 1, 1),
            (256, 1, 1),
            0,
            std::ptr::null_mut(),
            &mut fma_params,
        )
    })?;
    let fma_flops = f64::from(fma_blocks) * 256.0 * f64::from(fma_iters) * 128.0;
    let measured_fp32_tflops = (fma_flops / 1e12) / (fma_ms / 1e3);

    // 4. Sustained Tensor Core `mma.sync` Peak TFLOP/s (65,536 FLOPs/warp/iter, 8 warps/CTA)
    let mut tc_iters: u32 = 512;
    let tc_blocks = sm_count * 2;
    let mut tc_params: [*mut c_void; 2] = [
        (&mut p_sink as *mut u64).cast(),
        (&mut tc_iters as *mut u32).cast(),
    ];
    let _ = session.launch_kernel_timed(
        &module,
        "strata_probe_tc_mma",
        (tc_blocks, 1, 1),
        (256, 1, 1),
        0,
        &mut tc_params,
    )?;
    let tc_ms = time_median_ms(session, &ev_s, &ev_e, 5, || unsafe {
        session.launch_function_on_stream(
            f_tc,
            (tc_blocks, 1, 1),
            (256, 1, 1),
            0,
            std::ptr::null_mut(),
            &mut tc_params,
        )
    })?;
    let tc_flops = f64::from(tc_blocks) * 8.0 * f64::from(tc_iters) * 65_536.0;
    let measured_tc_tflops = (tc_flops / 1e12) / (tc_ms / 1e3);

    let probe_wall_ms = t_start.elapsed().as_secs_f64() * 1e3;

    let profile = LiveHardwareProfile {
        ordinal: session.device.ordinal,
        device_uuid: uuid,
        device_name: session.device.name.clone(),
        compute_major: major,
        compute_minor: minor,
        sm_count,
        cuda_cores_per_sm: cores_per_sm,
        total_cuda_cores: sm_count * cores_per_sm,
        warp_size,
        max_threads_per_block,
        max_threads_per_sm,
        max_blocks_per_sm,
        max_regs_per_block,
        max_regs_per_sm,
        max_sram_per_block,
        max_sram_per_block_optin,
        max_sram_per_sm,
        l2_cache_bytes,
        max_persisting_l2_bytes,
        max_access_policy_window_bytes,
        mem_bus_width_bits,
        mem_clock_khz,
        sm_clock_khz,
        total_vram_bytes: total_vram,
        free_vram_bytes: free_vram,
        measured_hbm_bw_gb_s,
        measured_l2_bw_gb_s,
        measured_fp32_tflops,
        measured_tc_tflops,
        supports_fp8_mma,
        measured_fp8_tflops_est: if supports_fp8_mma {
            measured_tc_tflops * 2.0
        } else {
            0.0
        },
        probe_wall_ms,
        from_cache: false,
    };

    if let Some(parent) = cache_path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(cache_path, profile.to_json());
    Ok(profile)
}

fn time_median_ms<F>(
    _session: &CudaSession,
    ev_s: &CudaEvent,
    ev_e: &CudaEvent,
    iters: usize,
    mut launch: F,
) -> Result<f64, RuntimeError>
where
    F: FnMut() -> Result<(), RuntimeError>,
{
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        ev_s.record_default()?;
        launch()?;
        ev_e.record_default()?;
        ev_e.synchronize()?;
        times.push(f64::from(ev_s.elapsed_ms(ev_e)?));
    }
    times.sort_by(|a, b| a.total_cmp(b));
    Ok(times[times.len() / 2].max(1e-4))
}

fn extract_f64(text: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\":");
    let pos = text.find(&needle)?;
    let rest = text[pos + needle.len()..].trim_start();
    let end = rest.find([',', '\n', '}']).unwrap_or(rest.len());
    rest[..end].trim().parse::<f64>().ok()
}

fn parse_cached_ceilings(text: &str, expected_uuid: &str) -> Option<(f64, f64, f64, f64)> {
    let needle = format!("\"device_uuid\": \"{expected_uuid}\"");
    if !text.contains(&needle) {
        return None;
    }
    Some((
        extract_f64(text, "measured_hbm_bw_gb_s")?,
        extract_f64(text, "measured_l2_bw_gb_s")?,
        extract_f64(text, "measured_fp32_tflops")?,
        extract_f64(text, "measured_tc_tflops")?,
    ))
}
