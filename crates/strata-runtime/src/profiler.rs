//! Milestone 44 — Live Hardware Roofline & Stall Profiler (`strata profile`).
//!
//! Profiles any compiled Strata `.str` program directly on physical CUDA silicon:
//! 1. Queries live GPU ceilings via Milestone 32's `probe_live_hardware` (probed TC TFLOP/s,
//!    FP32 TFLOP/s, and HBM GB/s bandwidth).
//! 2. Compiles fused M39 Tensor-Core PTX + runtime PTX via NVIDIA's real in-driver `cuLink*`
//!    (`ptxas`) to extract exact per-kernel register count, static shared memory, local memory,
//!    stack bytes, spill bytes, and exact theoretical SM occupancy.
//! 3. Times EVERY launched kernel via asynchronous hardware `cuEventElapsedTime` across multiple
//!    iterations (median after warmup) with zero mid-step host stalls.
//! 4. Computes `% of total step time`, achieved TFLOP/s vs probed TC ceiling, achieved GB/s vs
//!    probed HBM ceiling, roofline utilization `%`, and automatically flags every kernel under
//!    `45%` roofline utilization with concrete optimization diagnostics.

#![deny(unsafe_op_in_unsafe_fn)]

use std::collections::BTreeMap;
use std::fmt;
use std::fmt::Write as _;
use std::path::Path;

use strata_codegen_cpu::{TensorData, TensorValue};
use strata_codegen_ptx::emit_runtime_ops_ptx;
use strata_ir::{Module, verify as verify_ir};
use strata_opt::TcFusionConfig;
use strata_types::{
    DType, DimExpr, DimVarId, Fp8E4m3, Fp8E5m2, MemoryTier, PackedFp4, PackedT158, PackedU2,
    TernaryLayout, ValueType,
};

use crate::cuda_graph::CudaEvent;
use crate::executor::eval_function_gpu_vals_ex;
use crate::executor_fused::CompiledFusedModule;
use crate::executor_ops::{GpuVal, upload_tensor};
use crate::gpu_ops::GpuKernelLib;
use crate::hw_probe::{LiveHardwareProfile, probe_live_hardware};
use crate::{CudaSession, RuntimeError};

/// Raw GPU launch trace captured asynchronously inside `CudaSession::launch_function_on_stream`.
#[derive(Debug)]
pub(crate) struct RawLaunchTrace {
    pub(crate) name: String,
    pub(crate) grid: (u32, u32, u32),
    pub(crate) block: (u32, u32, u32),
    pub(crate) shared_mem_bytes: u32,
    pub(crate) flops: u64,
    pub(crate) bytes: u64,
    pub(crate) start_ev: CudaEvent,
    pub(crate) end_ev: CudaEvent,
}

/// Real per-kernel NVIDIA `ptxas` / `cuLink*` CUBIN hardware resource properties.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KernelCubinStats {
    pub name: String,
    pub registers_used: u32,
    pub smem_bytes: u32,
    pub lmem_bytes: u32,
    pub stack_bytes: u32,
    pub spill_stores: u32,
    pub spill_loads: u32,
}

impl KernelCubinStats {
    #[must_use]
    pub const fn total_spill_bytes(&self) -> u32 {
        self.spill_stores.saturating_add(self.spill_loads)
    }
}

/// Parse real NVIDIA `cuLink*` / standalone `ptxas` verbose info logs into per-kernel stats.
#[must_use]
pub fn parse_ptxas_kernel_stats(info_log: &str) -> BTreeMap<String, KernelCubinStats> {
    let mut map: BTreeMap<String, KernelCubinStats> = BTreeMap::new();
    let mut current_name: Option<String> = None;

    for raw_line in info_log.lines() {
        let trimmed = raw_line.trim();
        let body = if let Some(rest) = trimmed.strip_prefix("ptxas info") {
            rest.trim_start_matches([' ', ':'])
        } else if let Some(rest) = trimmed.strip_prefix("info") {
            rest.trim_start_matches([' ', ':'])
        } else {
            trimmed
        };

        // Entry header: `Function properties for 'sym':` or `Compiling entry function 'sym' for ...`
        if let Some(sym) = extract_quoted_symbol(body, "Function properties for")
            .or_else(|| extract_quoted_symbol(body, "Compiling entry function"))
        {
            current_name = Some(sym.clone());
            map.entry(sym.clone()).or_insert_with(|| KernelCubinStats {
                name: sym,
                ..KernelCubinStats::default()
            });
            continue;
        }

        let Some(ref cur) = current_name else {
            continue;
        };
        let entry = map.entry(cur.clone()).or_insert_with(|| KernelCubinStats {
            name: cur.clone(),
            ..KernelCubinStats::default()
        });

        for needle in ["Used ", "used "] {
            if let Some(pos) = body.find(needle) {
                let after = &body[pos + needle.len()..];
                let mut toks = after.split_whitespace();
                if let (Some(num_str), Some(unit)) = (toks.next(), toks.next())
                    && unit.starts_with("register")
                    && let Ok(n) = num_str.parse::<u32>()
                {
                    entry.registers_used = entry.registers_used.max(n);
                }
            }
        }
        if let Some(n) = extract_u32_before(body, "bytes smem") {
            entry.smem_bytes = entry.smem_bytes.max(n);
        }
        if let Some(n) = extract_u32_before(body, "bytes lmem") {
            entry.lmem_bytes = entry.lmem_bytes.max(n);
        }
        if let Some(n) = extract_u32_before(body, "bytes stack frame")
            .or_else(|| extract_u32_before(body, " stack"))
        {
            entry.stack_bytes = entry.stack_bytes.max(n);
        }
        if let Some(n) = extract_u32_before(body, "bytes spill stores") {
            entry.spill_stores = entry.spill_stores.saturating_add(n);
        }
        if let Some(n) = extract_u32_before(body, "bytes spill loads") {
            entry.spill_loads = entry.spill_loads.saturating_add(n);
        }
    }

    map
}

fn extract_quoted_symbol(body: &str, prefix: &str) -> Option<String> {
    let pos = body.find(prefix)?;
    let rest = &body[pos + prefix.len()..];
    let q0 = rest.find('\'')?;
    let after = &rest[q0 + 1..];
    let q1 = after.find('\'')?;
    let sym = &after[..q1];
    if sym.is_empty() {
        None
    } else {
        Some(sym.to_owned())
    }
}

fn extract_u32_before(body: &str, needle: &str) -> Option<u32> {
    let pos = body.find(needle)?;
    let before = body[..pos].trim_end();
    before.split_whitespace().last()?.parse::<u32>().ok()
}

/// Exact NVIDIA SM theoretical occupancy (%) from live hardware limits + CUBIN register/smem usage.
#[must_use]
pub fn compute_theoretical_occupancy(
    hw: &LiveHardwareProfile,
    regs_per_thread: u32,
    smem_bytes: u32,
    threads_per_block: u32,
) -> f64 {
    let warp_sz = hw.warp_size.max(32);
    let tpb = threads_per_block.max(1);
    let warps_per_cta = tpb.div_ceil(warp_sz).max(1);
    let max_warps_per_sm = (hw.max_threads_per_sm / warp_sz).max(1);

    let ctas_by_threads = (hw.max_threads_per_sm / tpb).max(1);
    let ctas_by_blocks = hw.max_blocks_per_sm.max(1);

    // NVIDIA Turing/Ampere/Hopper allocate registers per warp in 256-register granules.
    let ctas_by_regs = if regs_per_thread == 0 {
        ctas_by_blocks
    } else {
        let regs_per_warp = regs_per_thread.saturating_mul(warp_sz).div_ceil(256) * 256;
        let max_warps_reg = hw.max_regs_per_sm / regs_per_warp.max(256);
        max_warps_reg / warps_per_cta
    };

    let ctas_by_smem = if smem_bytes == 0 {
        ctas_by_blocks
    } else {
        // Align shared memory allocation to 256-byte hardware granularity.
        let aligned_smem = u64::from(smem_bytes.div_ceil(256) * 256);
        (hw.max_sram_per_sm / aligned_smem.max(256)) as u32
    };

    let active_ctas = ctas_by_blocks
        .min(ctas_by_threads)
        .min(ctas_by_regs)
        .min(ctas_by_smem);
    let active_warps = active_ctas
        .saturating_mul(warps_per_cta)
        .min(max_warps_per_sm);
    (f64::from(active_warps) / f64::from(max_warps_per_sm) * 100.0).clamp(0.0, 100.0)
}

/// Hardware roofline bottleneck classification for a profiled GPU kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RooflineBound {
    Compute,
    Memory,
}

impl RooflineBound {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "Compute",
            Self::Memory => "Memory",
        }
    }
}

/// Live profiled metrics and stall diagnostic for a single kernel symbol in a `.str` step.
#[derive(Debug, Clone)]
pub struct KernelProfileEntry {
    pub name: String,
    pub launches_per_step: usize,
    pub median_call_ms: f64,
    pub total_step_ms: f64,
    pub pct_of_step: f64,
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub registers_used: u32,
    pub smem_bytes: u32,
    pub lmem_bytes: u32,
    pub spill_bytes: u32,
    pub theoretical_occupancy_pct: f64,
    pub total_flops: u64,
    pub total_bytes: u64,
    pub achieved_tflops: f64,
    pub pct_tc_ceiling: f64,
    pub achieved_gb_s: f64,
    pub pct_hbm_ceiling: f64,
    pub roofline_util_pct: f64,
    pub bound: RooflineBound,
    pub stall_diagnostic: Option<String>,
}

/// Complete live hardware roofline & stall profile report for a compiled `.str` function.
#[derive(Debug, Clone)]
pub struct GpuProfileReport {
    pub device_name: String,
    pub sm_arch: String,
    pub sm_count: u32,
    pub probed_tc_tflops: f64,
    pub probed_fp32_tflops: f64,
    pub probed_hbm_gb_s: f64,
    pub fn_name: String,
    pub fused_tc_clusters: usize,
    pub fused_total_clusters: usize,
    pub iters: usize,
    pub median_step_ms: f64,
    pub kernel_sum_ms: f64,
    pub peak_vram_bytes: u64,
    pub total_launches: usize,
    pub kernels: Vec<KernelProfileEntry>,
    pub stall_count: usize,
}

impl GpuProfileReport {
    /// Render structured JSON for automated tooling, benchmarks, and integration tests.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(2048);
        let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
        let _ = writeln!(out, "{{");
        let _ = writeln!(out, "  \"device_name\": \"{}\",", esc(&self.device_name));
        let _ = writeln!(out, "  \"sm_arch\": \"{}\",", esc(&self.sm_arch));
        let _ = writeln!(out, "  \"sm_count\": {},", self.sm_count);
        let _ = writeln!(out, "  \"probed_tc_tflops\": {:.3},", self.probed_tc_tflops);
        let _ = writeln!(
            out,
            "  \"probed_fp32_tflops\": {:.3},",
            self.probed_fp32_tflops
        );
        let _ = writeln!(out, "  \"probed_hbm_gb_s\": {:.2},", self.probed_hbm_gb_s);
        let _ = writeln!(out, "  \"fn_name\": \"{}\",", esc(&self.fn_name));
        let _ = writeln!(out, "  \"fused_tc_clusters\": {},", self.fused_tc_clusters);
        let _ = writeln!(
            out,
            "  \"fused_total_clusters\": {},",
            self.fused_total_clusters
        );
        let _ = writeln!(out, "  \"iters\": {},", self.iters);
        let _ = writeln!(out, "  \"median_step_ms\": {:.4},", self.median_step_ms);
        let _ = writeln!(out, "  \"kernel_sum_ms\": {:.4},", self.kernel_sum_ms);
        let _ = writeln!(out, "  \"peak_vram_bytes\": {},", self.peak_vram_bytes);
        let _ = writeln!(out, "  \"total_launches\": {},", self.total_launches);
        let _ = writeln!(out, "  \"stall_count\": {},", self.stall_count);
        let _ = writeln!(out, "  \"kernels\": [");
        for (i, k) in self.kernels.iter().enumerate() {
            let comma = if i + 1 < self.kernels.len() { "," } else { "" };
            let diag_json = match &k.stall_diagnostic {
                Some(d) => format!("\"{}\"", esc(d)),
                None => "null".to_owned(),
            };
            let _ = writeln!(
                out,
                "    {{\"name\": \"{}\", \"launches\": {}, \"median_call_ms\": {:.4}, \"total_step_ms\": {:.4}, \"pct_of_step\": {:.2}, \"grid\": [{}, {}, {}], \"block\": [{}, {}, {}], \"registers_used\": {}, \"smem_bytes\": {}, \"lmem_bytes\": {}, \"spill_bytes\": {}, \"theoretical_occupancy_pct\": {:.1}, \"flops\": {}, \"bytes\": {}, \"achieved_tflops\": {:.3}, \"pct_tc_ceiling\": {:.2}, \"achieved_gb_s\": {:.2}, \"pct_hbm_ceiling\": {:.2}, \"roofline_util_pct\": {:.2}, \"bound\": \"{}\", \"stall_diagnostic\": {}}}{}",
                esc(&k.name),
                k.launches_per_step,
                k.median_call_ms,
                k.total_step_ms,
                k.pct_of_step,
                k.grid.0,
                k.grid.1,
                k.grid.2,
                k.block.0,
                k.block.1,
                k.block.2,
                k.registers_used,
                k.smem_bytes,
                k.lmem_bytes,
                k.spill_bytes,
                k.theoretical_occupancy_pct,
                k.total_flops,
                k.total_bytes,
                k.achieved_tflops,
                k.pct_tc_ceiling,
                k.achieved_gb_s,
                k.pct_hbm_ceiling,
                k.roofline_util_pct,
                k.bound.as_str(),
                diag_json,
                comma
            );
        }
        let _ = writeln!(out, "  ]");
        let _ = writeln!(out, "}}");
        out
    }
}

impl fmt::Display for GpuProfileReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "=== STRATA HARDWARE ROOFLINE & STALL PROFILER ({} | {}, {} SMs) ===",
            self.device_name, self.sm_arch, self.sm_count
        )?;
        writeln!(
            f,
            "  Probed Ceilings : TC = {:.2} TFLOP/s | FP32 = {:.2} TFLOP/s | HBM = {:.1} GB/s",
            self.probed_tc_tflops, self.probed_fp32_tflops, self.probed_hbm_gb_s
        )?;
        writeln!(
            f,
            "  Target Function : @{} (TC clusters={}, total fused={}, iters={})",
            self.fn_name, self.fused_tc_clusters, self.fused_total_clusters, self.iters
        )?;
        writeln!(
            f,
            "  Live Step Time  : {:.3} ms (kernel sum {:.3} ms across {} launches) | Peak VRAM: {:.2} MiB",
            self.median_step_ms,
            self.kernel_sum_ms,
            self.total_launches,
            self.peak_vram_bytes as f64 / (1024.0 * 1024.0)
        )?;
        writeln!(f)?;
        writeln!(
            f,
            "  {:<36} {:>4} {:>8} {:>6} {:>4} {:>5} {:>5} {:>7} {:>7} {:>6} Status",
            "Kernel", "Cnt", "Step(ms)", "Step%", "Reg", "Spill", "Occ%", "TF/s", "GB/s", "Roof%"
        )?;
        writeln!(f, "  {}", "-".repeat(112))?;
        for k in &self.kernels {
            let status = if k.stall_diagnostic.is_some() {
                format!("STALL <45% ({})", k.bound.as_str())
            } else {
                format!("OK ({})", k.bound.as_str())
            };
            let short_name = if k.name.len() > 36 {
                format!("{}...", &k.name[..33])
            } else {
                k.name.clone()
            };
            writeln!(
                f,
                "  {:<36} {:>4} {:>8.3} {:>5.1}% {:>4} {:>4}B {:>4.0}% {:>7.2} {:>7.1} {:>5.1}% {}",
                short_name,
                k.launches_per_step,
                k.total_step_ms,
                k.pct_of_step,
                k.registers_used,
                k.spill_bytes,
                k.theoretical_occupancy_pct,
                k.achieved_tflops,
                k.achieved_gb_s,
                k.roofline_util_pct,
                status
            )?;
        }
        if self.stall_count > 0 {
            writeln!(
                f,
                "\n  Roofline Diagnostics ({} kernel(s) < 45% hardware utilization):",
                self.stall_count
            )?;
            for k in &self.kernels {
                if let Some(ref diag) = k.stall_diagnostic {
                    writeln!(f, "    - {}: {diag}", k.name)?;
                }
            }
        } else {
            writeln!(
                f,
                "\n  Roofline Diagnostics: All kernels >= 45% hardware roofline utilization."
            )?;
        }
        Ok(())
    }
}

/// Evaluate a symbolic `DimExpr` using user-provided `--dims` bindings (defaulting unbound symbols).
fn resolve_profile_dim(
    expr: &DimExpr,
    env: &BTreeMap<DimVarId, u64>,
) -> Result<usize, RuntimeError> {
    match expr {
        DimExpr::Const(v) => Ok(*v as usize),
        DimExpr::Var(id) => Ok(env.get(id).copied().unwrap_or(512) as usize),
        DimExpr::Add(terms) => {
            let mut acc = 0_usize;
            for t in terms {
                acc = acc.saturating_add(resolve_profile_dim(t, env)?);
            }
            Ok(acc)
        }
        DimExpr::Sub(a, b) => {
            Ok(resolve_profile_dim(a, env)?.saturating_sub(resolve_profile_dim(b, env)?))
        }
        DimExpr::Mul(factors) => {
            let mut acc = 1_usize;
            for f in factors {
                acc = acc.saturating_mul(resolve_profile_dim(f, env)?);
            }
            Ok(acc)
        }
        DimExpr::Div(a, b) => {
            let denom = resolve_profile_dim(b, env)?;
            if denom == 0 {
                return Err(RuntimeError::InvalidArgument(
                    "division by zero while resolving profile dimension".to_owned(),
                ));
            }
            Ok(resolve_profile_dim(a, env)? / denom)
        }
    }
}

fn synthesize_profile_args(
    module: &Module,
    fn_name: &str,
    dims_by_name: &BTreeMap<String, u64>,
) -> Result<(Vec<TensorValue>, BTreeMap<DimVarId, DimExpr>), RuntimeError> {
    let (_, func) = module.find_function(fn_name).ok_or_else(|| {
        RuntimeError::InvalidArgument(format!("function `{fn_name}` not found in module"))
    })?;

    let mut id_u64: BTreeMap<DimVarId, u64> = BTreeMap::new();
    let mut explicit_env: BTreeMap<DimVarId, DimExpr> = BTreeMap::new();
    for dparam in &func.dim_params {
        let val =
            dims_by_name
                .get(dparam.name.as_str())
                .copied()
                .unwrap_or(match dparam.name.as_str() {
                    "H" => 12,
                    "Dh" => 64,
                    "E" => 8,
                    "K_top" | "TopK" => 2,
                    _ => 512,
                });
        id_u64.insert(dparam.id, val);
        explicit_env.insert(dparam.id, DimExpr::Const(val));
    }

    let mut args = Vec::with_capacity(func.params.len());
    for (p_idx, param) in func.params.iter().enumerate() {
        let ir_ty = module.types.get(param.ty).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("missing type for parameter `{}`", param.name))
        })?;
        match ir_ty {
            ValueType::Tensor(t) => {
                let mut shape = Vec::with_capacity(t.shape.dims().len());
                for d in t.shape.dims() {
                    shape.push(resolve_profile_dim(d, &id_u64)?.max(1));
                }
                let n: usize = shape.iter().product();
                let vals: Vec<f32> = (0..n)
                    .map(|i| {
                        (((i.wrapping_mul(17).wrapping_add(p_idx * 13 + 3)) % 29) as f32 - 14.0)
                            * 0.03
                    })
                    .collect();
                let data = match t.dtype {
                    DType::F32 | DType::BitPlane { .. } | DType::ProceduralWeight { .. } => {
                        TensorData::F32(vals)
                    }
                    DType::Bf16 => TensorData::Bf16(
                        vals.iter()
                            .map(|&v| strata_types::Bf16::from_f32(v))
                            .collect(),
                    ),
                    DType::I32 => TensorData::I32((0..n).map(|i| (i % 8) as i32).collect()),
                    DType::T1_58 => {
                        let trits: Vec<i8> = (0..n).map(|i| ((i % 3) as i8) - 1).collect();
                        let packed = PackedT158::pack(&trits)
                            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;
                        TensorData::T1_58(packed)
                    }
                    DType::U2 => {
                        let u2s: Vec<u8> = (0..n).map(|i| (i % 4) as u8).collect();
                        let packed = PackedU2::pack(&u2s)
                            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;
                        TensorData::U2(packed)
                    }
                    DType::Fp4 => {
                        let packed = PackedFp4::quantize_f32(&vals)
                            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;
                        TensorData::Fp4(packed)
                    }
                    DType::Fp8E4m3 => {
                        TensorData::Fp8E4m3(vals.iter().map(|&v| Fp8E4m3::from_f32(v)).collect())
                    }
                    DType::Fp8E5m2 => {
                        TensorData::Fp8E5m2(vals.iter().map(|&v| Fp8E5m2::from_f32(v)).collect())
                    }
                };
                args.push(TensorValue {
                    shape,
                    tier: t.tier,
                    data,
                });
            }
            ValueType::Jagged(_) | ValueType::Tuple(_) => {
                return Err(RuntimeError::InvalidArgument(format!(
                    "parameter `{}` has non-dense type; profile concrete dense entrypoints or wrap with a concrete caller",
                    param.name
                )));
            }
        }
    }
    let _ = MemoryTier::Hbm;
    let _ = TernaryLayout::Radix3x5;
    Ok((args, explicit_env))
}

struct StallCheckInput {
    bound: RooflineBound,
    util_pct: f64,
    regs: u32,
    spill_bytes: u32,
    lmem_bytes: u32,
    occ_pct: f64,
    grid: (u32, u32, u32),
    median_call_ms: f64,
    achieved_tflops: f64,
    achieved_gb_s: f64,
}

fn build_stall_diagnostic(hw: &LiveHardwareProfile, inp: &StallCheckInput) -> Option<String> {
    if inp.util_pct >= 45.0 {
        return None;
    }
    let total_ctas = u64::from(inp.grid.0)
        .saturating_mul(u64::from(inp.grid.1))
        .saturating_mul(u64::from(inp.grid.2));
    if inp.spill_bytes > 0 || inp.lmem_bytes > 0 {
        return Some(format!(
            "[STALL <45%] Register spill ({}B spill, {}B lmem, {} regs) — shrink tile/accumulator footprint",
            inp.spill_bytes, inp.lmem_bytes, inp.regs
        ));
    }
    if total_ctas < u64::from(hw.sm_count) {
        return Some(format!(
            "[STALL <45%] Wave starvation ({total_ctas} CTAs < {} SMs, {:.1}% util) — enable Split-K/Stream-K or larger batch/tile grid",
            hw.sm_count, inp.util_pct
        ));
    }
    if inp.occ_pct < 35.0 {
        return Some(format!(
            "[STALL <45%] Low SM occupancy ({:.1}%, {} regs/thread, {:.1}% util) — cap registers or reduce static SRAM",
            inp.occ_pct, inp.regs, inp.util_pct
        ));
    }
    if inp.median_call_ms < 0.025 {
        return Some(format!(
            "[STALL <45%] Launch/tail-latency bound ({:.1} us/call, {:.1}% util) — fuse with adjacent ops or capture into CUDA Graph",
            inp.median_call_ms * 1000.0,
            inp.util_pct
        ));
    }
    match inp.bound {
        RooflineBound::Compute => Some(format!(
            "[STALL <45%] Compute under-saturated ({:.2}/{:.2} TFLOP/s = {:.1}%) — increase MMA tile size (128x128) or pipeline K-loop",
            inp.achieved_tflops, hw.measured_tc_tflops, inp.util_pct
        )),
        RooflineBound::Memory => Some(format!(
            "[STALL <45%] Memory-bandwidth bound ({:.1}/{:.1} GB/s = {:.1}%) — vectorize 128-bit loads or fuse producer-consumer epilogue",
            inp.achieved_gb_s, hw.measured_hbm_bw_gb_s, inp.util_pct
        )),
    }
}

struct IterSymAccum {
    tot_ms: f64,
    cnt: usize,
    flops: u64,
    bytes: u64,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    dyn_smem: u32,
}

/// Profile any verified Strata `TensorIR` function live on physical CUDA silicon with real
/// `cuEventElapsedTime` per-kernel timing, real `cuLink*` CUBIN register/spill stats, live
/// probed hardware ceilings, occupancy, and automatic `< 45%` roofline stall diagnostics.
pub fn profile_function_gpu(
    session: &CudaSession,
    module: &Module,
    fn_name: &str,
    dims: &BTreeMap<String, u64>,
    iters: usize,
) -> Result<GpuProfileReport, RuntimeError> {
    verify_ir(module).map_err(|errs| {
        RuntimeError::InvalidArgument(format!(
            "invalid TensorIR passed to profiler: {}",
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        ))
    })?;

    let hw = probe_live_hardware(session, Path::new(".strata-cache/hw_profile.json"), false)?;
    let kernels = GpuKernelLib::load(session)?;
    let target = kernels.target;

    let fused = CompiledFusedModule::compile_with_config(
        session,
        module,
        target,
        &TcFusionConfig::force_tc(Some(hw.to_silicon_spec())),
    )?;

    // Gather REAL NVIDIA `cuLink*` CUBIN register, smem, lmem, and spill stats!
    let mut cubin_stats: BTreeMap<String, KernelCubinStats> = BTreeMap::new();
    if let Some(fused_ptx) = fused.ptx_source()
        && let Ok((_cubin, log)) = session.compile_ptx_for_target_with_log(fused_ptx, target)
    {
        cubin_stats.extend(parse_ptxas_kernel_stats(&log));
    }
    if let Ok(rt_ptx) = emit_runtime_ops_ptx(target)
        && let Ok((_cubin, log)) = session.compile_ptx_for_target_with_log(&rt_ptx, target)
    {
        for (k, v) in parse_ptxas_kernel_stats(&log) {
            cubin_stats.entry(k).or_insert(v);
        }
    }

    let (host_args, explicit_env) = synthesize_profile_args(module, fn_name, dims)?;
    let mut gpu_args: Vec<GpuVal> = Vec::with_capacity(host_args.len());
    for tv in &host_args {
        gpu_args.push(upload_tensor(session, tv)?);
    }

    // 3 untimed warmup runs to settle GPU boost clocks & driver caches
    let mut dummy_launches = 0_u64;
    for _ in 0..3 {
        let _out = eval_function_gpu_vals_ex(
            &kernels,
            Some(&fused),
            None,
            module,
            fn_name,
            &gpu_args,
            Some(&explicit_env),
            &mut dummy_launches,
        )?;
    }
    session.synchronize()?;

    let n_iters = iters.max(3);
    let mut step_ms_samples: Vec<f64> = Vec::with_capacity(n_iters);

    #[derive(Default)]
    struct KernelAgg {
        iter_totals_ms: Vec<f64>,
        call_samples_ms: Vec<f64>,
        launches_per_step: usize,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        dyn_smem: u32,
        total_flops: u64,
        total_bytes: u64,
    }
    let mut agg_map: BTreeMap<String, KernelAgg> = BTreeMap::new();
    let mut total_launches_last = 0_usize;

    for _ in 0..n_iters {
        session.profiler_traces.borrow_mut().clear();
        *session.profiler_pending.borrow_mut() = None;
        session.profiler_active.set(true);

        let step_start = CudaEvent::new_timed(session)?;
        let step_end = CudaEvent::new_timed(session)?;
        step_start.record_default()?;
        let res = eval_function_gpu_vals_ex(
            &kernels,
            Some(&fused),
            None,
            module,
            fn_name,
            &gpu_args,
            Some(&explicit_env),
            &mut dummy_launches,
        );
        step_end.record_default()?;
        session.profiler_active.set(false);
        let _out = res?;
        step_end.synchronize()?;

        step_ms_samples.push(f64::from(step_start.elapsed_ms(&step_end)?));
        let traces: Vec<RawLaunchTrace> = session.profiler_traces.borrow_mut().drain(..).collect();
        total_launches_last = traces.len();

        let mut iter_by_sym: BTreeMap<String, IterSymAccum> = BTreeMap::new();
        for tr in &traces {
            let ms = f64::from(tr.start_ev.elapsed_ms(&tr.end_ev)?).max(1e-5);
            let e = iter_by_sym
                .entry(tr.name.clone())
                .or_insert_with(|| IterSymAccum {
                    tot_ms: 0.0,
                    cnt: 0,
                    flops: 0,
                    bytes: 0,
                    grid: tr.grid,
                    block: tr.block,
                    dyn_smem: tr.shared_mem_bytes,
                });
            e.tot_ms += ms;
            e.cnt += 1;
            e.flops = e.flops.saturating_add(tr.flops);
            e.bytes = e.bytes.saturating_add(tr.bytes);
            agg_map
                .entry(tr.name.clone())
                .or_default()
                .call_samples_ms
                .push(ms);
        }
        for (sym, acc) in iter_by_sym {
            let agg = agg_map.entry(sym).or_default();
            agg.iter_totals_ms.push(acc.tot_ms);
            agg.launches_per_step = acc.cnt;
            agg.grid = acc.grid;
            agg.block = acc.block;
            agg.dyn_smem = acc.dyn_smem;
            agg.total_flops = acc.flops;
            agg.total_bytes = acc.bytes;
        }
    }

    step_ms_samples.sort_by(|a, b| a.total_cmp(b));
    let median_step_ms = step_ms_samples
        .get(step_ms_samples.len() / 2)
        .copied()
        .unwrap_or(0.0);

    let mut entries: Vec<KernelProfileEntry> = Vec::with_capacity(agg_map.len());
    let mut kernel_sum_ms = 0.0_f64;
    for (name, mut agg) in agg_map {
        agg.iter_totals_ms.sort_by(|a, b| a.total_cmp(b));
        agg.call_samples_ms.sort_by(|a, b| a.total_cmp(b));
        let total_step_ms = agg
            .iter_totals_ms
            .get(agg.iter_totals_ms.len() / 2)
            .copied()
            .unwrap_or(0.0);
        let median_call_ms = agg
            .call_samples_ms
            .get(agg.call_samples_ms.len() / 2)
            .copied()
            .unwrap_or(0.0);
        kernel_sum_ms += total_step_ms;

        let cs = cubin_stats.get(&name).cloned().unwrap_or_default();
        let tpb = agg
            .block
            .0
            .saturating_mul(agg.block.1)
            .saturating_mul(agg.block.2);
        let total_smem = cs.smem_bytes.saturating_add(agg.dyn_smem);
        let occ = compute_theoretical_occupancy(&hw, cs.registers_used, total_smem, tpb);

        let sec = (total_step_ms * 1e-3).max(1e-9);
        let achieved_tflops = (agg.total_flops as f64) / sec / 1e12;
        let achieved_gb_s = (agg.total_bytes as f64) / sec / 1e9;
        let pct_tc = if hw.measured_tc_tflops > 0.0 {
            achieved_tflops / hw.measured_tc_tflops * 100.0
        } else {
            0.0
        };
        let pct_hbm = if hw.measured_hbm_bw_gb_s > 0.0 {
            achieved_gb_s / hw.measured_hbm_bw_gb_s * 100.0
        } else {
            0.0
        };

        let ridge = (hw.measured_tc_tflops * 1e12) / (hw.measured_hbm_bw_gb_s.max(1.0) * 1e9);
        let ai = if agg.total_bytes > 0 {
            (agg.total_flops as f64) / (agg.total_bytes as f64)
        } else {
            0.0
        };
        let (bound, roofline_util_pct) = if ai >= ridge && agg.total_flops > 0 {
            (RooflineBound::Compute, pct_tc)
        } else {
            (RooflineBound::Memory, pct_hbm)
        };
        let spill_bytes = cs.total_spill_bytes();
        let stall_diagnostic = build_stall_diagnostic(
            &hw,
            &StallCheckInput {
                bound,
                util_pct: roofline_util_pct,
                regs: cs.registers_used,
                spill_bytes,
                lmem_bytes: cs.lmem_bytes,
                occ_pct: occ,
                grid: agg.grid,
                median_call_ms,
                achieved_tflops,
                achieved_gb_s,
            },
        );

        entries.push(KernelProfileEntry {
            name,
            launches_per_step: agg.launches_per_step,
            median_call_ms,
            total_step_ms,
            pct_of_step: 0.0,
            grid: agg.grid,
            block: agg.block,
            registers_used: cs.registers_used,
            smem_bytes: total_smem,
            lmem_bytes: cs.lmem_bytes,
            spill_bytes,
            theoretical_occupancy_pct: occ,
            total_flops: agg.total_flops,
            total_bytes: agg.total_bytes,
            achieved_tflops,
            pct_tc_ceiling: pct_tc,
            achieved_gb_s,
            pct_hbm_ceiling: pct_hbm,
            roofline_util_pct,
            bound,
            stall_diagnostic,
        });
    }

    let denom_ms = kernel_sum_ms.max(1e-9);
    for e in &mut entries {
        e.pct_of_step = e.total_step_ms / denom_ms * 100.0;
    }
    entries.sort_by(|a, b| b.total_step_ms.total_cmp(&a.total_step_ms));
    let stall_count = entries
        .iter()
        .filter(|k| k.stall_diagnostic.is_some())
        .count();

    Ok(GpuProfileReport {
        device_name: hw.device_name,
        sm_arch: format!("sm_{}{}", hw.compute_major, hw.compute_minor),
        sm_count: hw.sm_count,
        probed_tc_tflops: hw.measured_tc_tflops,
        probed_fp32_tflops: hw.measured_fp32_tflops,
        probed_hbm_gb_s: hw.measured_hbm_bw_gb_s,
        fn_name: fn_name.to_owned(),
        fused_tc_clusters: fused.total_tc_clusters(),
        fused_total_clusters: fused.total_clusters(),
        iters: n_iters,
        median_step_ms,
        kernel_sum_ms,
        peak_vram_bytes: session.peak_vram_bytes(),
        total_launches: total_launches_last,
        kernels: entries,
        stall_count,
    })
}
