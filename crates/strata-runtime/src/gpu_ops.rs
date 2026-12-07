//! Typed Rust launcher wrapper over Strata's pure-Rust JIT-compiled PTX runtime kernel suite.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;

use strata_codegen_ptx::{
    PtxTarget, emit_qwen4_runtime_ptx, emit_runtime_ops_ptx, emit_vision_runtime_ptx,
};

use crate::{CuFunction, CuStream, CudaSession, DeviceBuffer, LoadedModule, RuntimeError};

/// Loaded GPU runtime PTX module bound to an active `CudaSession`.
///
/// Caches resolved `CUfunction` handles and dispatches asynchronously onto `active_stream`
/// (zero per-op `cuEventCreate` / `cuEventSynchronize` overhead, 100% CUDA-Graph capture-safe).
#[derive(Debug)]
pub struct GpuKernelLib<'a> {
    pub session: &'a CudaSession,
    pub target: PtxTarget,
    module: LoadedModule,
    vision_module: RefCell<Option<LoadedModule>>,
    qwen4_module: RefCell<Option<LoadedModule>>,
    func_cache: RefCell<HashMap<String, CuFunction>>,
    active_stream: Cell<CuStream>,
}

impl<'a> GpuKernelLib<'a> {
    /// Emit, verify, and JIT-compile Strata's full runtime PTX kernel suite onto the active GPU.
    pub fn load(session: &'a CudaSession) -> Result<Self, RuntimeError> {
        let target = session.device.best_ptx_target().ok_or_else(|| {
            RuntimeError::InvalidArgument(format!(
                "GPU sm_{}{} is below minimum supported sm_75",
                session.device.compute_major, session.device.compute_minor
            ))
        })?;
        let ptx = emit_runtime_ops_ptx(target)
            .map_err(|e| RuntimeError::InvalidArgument(format!("runtime PTX emit failed: {e}")))?;
        let module = session.load_ptx(&ptx)?;
        Ok(Self {
            session,
            target,
            module,
            vision_module: RefCell::new(None),
            qwen4_module: RefCell::new(None),
            func_cache: RefCell::new(HashMap::new()),
            active_stream: Cell::new(ptr::null_mut()),
        })
    }

    /// Bind the active `CUstream` used by subsequent asynchronous kernel launches (including
    /// CUDA Graph stream capture). Pass `std::ptr::null_mut()` for the default stream.
    pub fn set_active_stream(&self, stream: CuStream) {
        self.active_stream.set(stream);
    }

    /// Return the currently active `CUstream` handle.
    #[must_use]
    pub fn active_stream(&self) -> CuStream {
        self.active_stream.get()
    }

    pub(crate) fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<(), RuntimeError> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let func = {
            let cache = self.func_cache.borrow();
            cache.get(name).copied()
        };
        let func = match func {
            Some(f) => f,
            None => {
                let f = self.session.get_function(&self.module, name)?;
                if matches!(
                    name,
                    "strata_rt_flash_attn_tc_fwd_d80"
                        | "strata_rt_flash_attn_tc_fwd_d96"
                        | "strata_rt_flash_attn_tc_fwd_d128"
                        | "strata_rt_flash_attn_tc_bwd_d64"
                        | "strata_rt_flash_attn_tc_bwd_d80"
                        | "strata_rt_flash_attn_tc_bwd_d96"
                        | "strata_rt_flash_attn_tc_bwd_d128"
                        | "strata_rt_flash_attn_fa4_bwd_dkv_d64"
                        | "strata_rt_flash_attn_fa4_bwd_dkv_d80"
                        | "strata_rt_flash_attn_fa4_bwd_dkv_d96"
                        | "strata_rt_flash_attn_fa4_bwd_dkv_d128"
                        | "strata_rt_flash_attn_fa4_bwd_dq_d64"
                        | "strata_rt_flash_attn_fa4_bwd_dq_d80"
                        | "strata_rt_flash_attn_fa4_bwd_dq_d96"
                        | "strata_rt_flash_attn_fa4_bwd_dq_d128"
                        | "strata_rt_gemm_tc_128x128"
                ) {
                    // SAFETY: `f` was just resolved from `self.module` which outlives `self`.
                    let _ = unsafe { self.session.set_func_shared_carveout_max(f) };
                }
                self.func_cache.borrow_mut().insert(name.to_owned(), f);
                f
            }
        };
        let total_threads = u64::from(grid.0)
            * u64::from(grid.1)
            * u64::from(grid.2)
            * u64::from(block.0)
            * u64::from(block.1)
            * u64::from(block.2);
        self.session
            .tag_next_launch(name, 0, total_threads.saturating_mul(12));
        // SAFETY: `func` belongs to `self.module` on `self.session` and `params` matches the kernel ABI.
        unsafe {
            self.session.launch_function_on_stream(
                func,
                grid,
                block,
                0,
                self.active_stream.get(),
                params,
            )
        }
    }

    /// Lazily compile Strata 7.0's Vision/DINOv3 PTX module on first use and launch `name`
    /// asynchronously onto `active_stream` (100% CUDA Graph capture-safe).
    pub(crate) fn launch_vision(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<(), RuntimeError> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let cached = { self.func_cache.borrow().get(name).copied() };
        let func = match cached {
            Some(f) => f,
            None => {
                if self.vision_module.borrow().is_none() {
                    let ptx = emit_vision_runtime_ptx(self.target).map_err(|e| {
                        RuntimeError::InvalidArgument(format!("vision PTX emit failed: {e}"))
                    })?;
                    let loaded = self.session.load_ptx(&ptx)?;
                    *self.vision_module.borrow_mut() = Some(loaded);
                }
                let f = {
                    let borrow = self.vision_module.borrow();
                    let vmod = borrow.as_ref().ok_or_else(|| {
                        RuntimeError::InvalidArgument("vision module not loaded".to_owned())
                    })?;
                    self.session.get_function(vmod, name)?
                };
                if matches!(
                    name,
                    "strata_rt_gram_anchoring_tc_fwd_bwd"
                        | "strata_rt_gram_anchoring_tc_128_fwd_bwd"
                        | "strata_rt_dinov3_zt_sinkhorn0_tc"
                        | "strata_rt_dinov3_proto_lse_add_tc"
                        | "strata_rt_dinov3_proto_lse_tc"
                        | "strata_rt_dinov3_proto_fwd_tc"
                        | "strata_rt_dinov3_proto_bwd_dz_dot_tc_1to1"
                        | "strata_rt_dinov3_proto_bwd_dz_tc"
                        | "strata_rt_varlen_vit_attn_tc_fwd_d80"
                        | "strata_rt_varlen_vit_attn_tc_fwd_d96"
                        | "strata_rt_varlen_vit_attn_tc_fwd_d128"
                        | "strata_rt_varlen_vit_attn_tc_bwd_d64"
                        | "strata_rt_varlen_vit_attn_tc_bwd_d80"
                        | "strata_rt_varlen_vit_attn_tc_bwd_d96"
                        | "strata_rt_varlen_vit_attn_tc_bwd_d128"
                        | "strata_rt_vit_fc1_gelu_tc_fwd"
                        | "strata_rt_convnext_dwconv7_ln_fwd_h2"
                        | "strata_rt_convnext_dwconv7_ln_bwd_prep_h2"
                        | "strata_rt_convnext_dwconv7_bwd_dx_h2"
                ) {
                    // SAFETY: `f` was just resolved from `self.vision_module` which outlives `self`.
                    let _ = unsafe { self.session.set_func_shared_carveout_max(f) };
                }
                self.func_cache.borrow_mut().insert(name.to_owned(), f);
                f
            }
        };
        let total_threads = u64::from(grid.0)
            * u64::from(grid.1)
            * u64::from(grid.2)
            * u64::from(block.0)
            * u64::from(block.1)
            * u64::from(block.2);
        self.session
            .tag_next_launch(name, 0, total_threads.saturating_mul(12));
        // SAFETY: `func` belongs to `self.vision_module` on `self.session` and matches the kernel ABI.
        unsafe {
            self.session.launch_function_on_stream(
                func,
                grid,
                block,
                0,
                self.active_stream.get(),
                params,
            )
        }
    }

    /// Lazily compile Strata 9.0's Qwen4-35B-A3B decode/verify PTX module on first use and
    /// launch `name` asynchronously onto `active_stream` (100% CUDA Graph capture-safe).
    pub(crate) fn launch_qwen4(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<(), RuntimeError> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let cached = { self.func_cache.borrow().get(name).copied() };
        let func = match cached {
            Some(f) => f,
            None => {
                if self.qwen4_module.borrow().is_none() {
                    let ptx = emit_qwen4_runtime_ptx(self.target).map_err(|e| {
                        RuntimeError::InvalidArgument(format!("qwen4 PTX emit failed: {e}"))
                    })?;
                    let loaded = self.session.load_ptx(&ptx)?;
                    *self.qwen4_module.borrow_mut() = Some(loaded);
                }
                let f = {
                    let borrow = self.qwen4_module.borrow();
                    let qmod = borrow.as_ref().ok_or_else(|| {
                        RuntimeError::InvalidArgument("qwen4 module not loaded".to_owned())
                    })?;
                    self.session.get_function(qmod, name)?
                };
                self.func_cache.borrow_mut().insert(name.to_owned(), f);
                f
            }
        };
        let total_threads = u64::from(grid.0)
            * u64::from(grid.1)
            * u64::from(grid.2)
            * u64::from(block.0)
            * u64::from(block.1)
            * u64::from(block.2);
        self.session
            .tag_next_launch(name, 0, total_threads.saturating_mul(12));
        // SAFETY: `func` belongs to `self.qwen4_module` on `self.session` and matches the kernel ABI.
        unsafe {
            self.session.launch_function_on_stream(
                func,
                grid,
                block,
                0,
                self.active_stream.get(),
                params,
            )
        }
    }

    /// M8 `128x128x8` (`8x8` register micro-tile, 128-bit vectorized I/O) FP32 GEMM: `C = A @ B`.
    pub fn gemm_f32(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        c: &DeviceBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pa, mut pb, mut pc) = (a.as_device_ptr(), b.as_device_ptr(), c.as_device_ptr());
        let (mut pm, mut pk, mut pn) = (m, k, n);
        let mut params: [*mut c_void; 6] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        let (m64, k64, n64) = (u64::from(m), u64::from(k), u64::from(n));
        self.session.tag_next_launch(
            "strata_rt_gemm",
            2_u64
                .saturating_mul(m64)
                .saturating_mul(k64)
                .saturating_mul(n64),
            m64.saturating_mul(k64)
                .saturating_add(k64.saturating_mul(n64))
                .saturating_add(m64.saturating_mul(n64))
                .saturating_mul(4),
        );
        self.launch(
            "strata_rt_gemm",
            (n.div_ceil(128), m.div_ceil(128), 1),
            (16, 16, 1),
            &mut params,
        )
    }

    /// M9 `64x64x16` Zero-Div Barrett+LUT `Radix3x5` FP32 `t1.58` GEMM: `C = A @ unpack(B)`.
    pub fn t158_radix_f32(
        &self,
        a: &DeviceBuffer,
        b_packed: &DeviceBuffer,
        c: &DeviceBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pa, mut pb, mut pc) = (
            a.as_device_ptr(),
            b_packed.as_device_ptr(),
            c.as_device_ptr(),
        );
        let (mut pm, mut pk, mut pn) = (m, k, n);
        let mut params: [*mut c_void; 6] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        let (m64, k64, n64) = (u64::from(m), u64::from(k), u64::from(n));
        self.session.tag_next_launch(
            "strata_rt_t158",
            2_u64
                .saturating_mul(m64)
                .saturating_mul(k64)
                .saturating_mul(n64),
            m64.saturating_mul(k64)
                .saturating_mul(4)
                .saturating_add(k64.saturating_mul(n64) / 4)
                .saturating_add(m64.saturating_mul(n64).saturating_mul(4)),
        );
        self.launch(
            "strata_rt_t158",
            (n.div_ceil(64), m.div_ceil(64), 1),
            (16, 16, 1),
            &mut params,
        )
    }

    /// M9 `32x64x32` Warp-Speed `TwoBitFast` (`lop3.b32` + `ldmatrix.x4` + `mma.sync`) `t1.58` GEMM.
    pub fn t158_twobit_tc(
        &self,
        a_half: &DeviceBuffer,
        b_twobit: &DeviceBuffer,
        c_f32: &DeviceBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pa, mut pb, mut pc) = (
            a_half.as_device_ptr(),
            b_twobit.as_device_ptr(),
            c_f32.as_device_ptr(),
        );
        let (mut pm, mut pk, mut pn) = (m, k, n);
        let mut params: [*mut c_void; 6] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_t158_twobit",
            (n.div_ceil(64), m.div_ceil(32), 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M14 Crown Jewel: Fused Zero-Padding CSR `Jagged` MoE + `t1.58 TwoBitFast` (`lop3.b32`,
    /// zero `div`/`rem`) + `ldmatrix.x4` + `mma.sync` Tensor Core kernel.
    /// Returns GPU kernel execution time in microseconds.
    #[allow(clippy::too_many_arguments)]
    pub fn jagged_t158_tc(
        &self,
        x_half: &DeviceBuffer,
        offsets: &DeviceBuffer,
        w_twobit: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        d_in: u32,
        d_out: u32,
        max_expert_tokens: u32,
        num_experts: u32,
    ) -> Result<f64, RuntimeError> {
        if max_expert_tokens == 0 || num_experts == 0 || d_out == 0 {
            return Ok(0.0);
        }
        let (mut px, mut poff, mut pw, mut po) = (
            x_half.as_device_ptr(),
            offsets.as_device_ptr(),
            w_twobit.as_device_ptr(),
            out_f32.as_device_ptr(),
        );
        let (mut pdin, mut pdout) = (d_in, d_out);
        let mut params: [*mut c_void; 6] = [
            (&mut px as *mut u64).cast(),
            (&mut poff as *mut u64).cast(),
            (&mut pw as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pdin as *mut u32).cast(),
            (&mut pdout as *mut u32).cast(),
        ];
        let timing = self.session.launch_kernel_timed(
            &self.module,
            "strata_rt_jagged_t158_tc",
            (
                d_out.div_ceil(64),
                max_expert_tokens.div_ceil(32),
                num_experts,
            ),
            (128, 1, 1),
            0,
            &mut params,
        )?;
        Ok(timing.elapsed_us)
    }

    /// M14 SRAM-Tiled FlashAttention-2 Forward (`Br=4, Bc=16`, `0 O(T^2)` HBM, saves `O(T)` `lse`).
    /// Returns GPU kernel execution time in microseconds.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_fwd(
        &self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        out: &DeviceBuffer,
        lse: &DeviceBuffer,
        batch: u32,
        seq: u32,
        heads: u32,
        hdim: u32,
        scale: f32,
    ) -> Result<f64, RuntimeError> {
        if batch == 0 || seq == 0 || heads == 0 {
            return Ok(0.0);
        }
        let (mut pq, mut pk, mut pv, mut po, mut plse) = (
            q.as_device_ptr(),
            k.as_device_ptr(),
            v.as_device_ptr(),
            out.as_device_ptr(),
            lse.as_device_ptr(),
        );
        let (mut pb, mut ps, mut ph, mut phd, mut psc) = (batch, seq, heads, hdim, scale);
        let mut params: [*mut c_void; 10] = [
            (&mut pq as *mut u64).cast(),
            (&mut pk as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut plse as *mut u64).cast(),
            (&mut pb as *mut u32).cast(),
            (&mut ps as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut phd as *mut u32).cast(),
            (&mut psc as *mut f32).cast(),
        ];
        let timing = self.session.launch_kernel_timed(
            &self.module,
            "strata_rt_flash_attn_fwd",
            (seq.div_ceil(16), batch * heads, 1),
            (32, 4, 1),
            0,
            &mut params,
        )?;
        Ok(timing.elapsed_us)
    }

    /// M14 SRAM-Tiled FlashAttention-2 Single-Pass LSE-Recomputed Backward (`Br=4, Bc=16`, `0 O(T^2)` HBM).
    /// Returns GPU kernel execution time in microseconds.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_bwd(
        &self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        out: &DeviceBuffer,
        dout: &DeviceBuffer,
        lse: &DeviceBuffer,
        dq: &DeviceBuffer,
        dk: &DeviceBuffer,
        dv: &DeviceBuffer,
        batch: u32,
        seq: u32,
        heads: u32,
        hdim: u32,
        scale: f32,
    ) -> Result<f64, RuntimeError> {
        if batch == 0 || seq == 0 || heads == 0 {
            return Ok(0.0);
        }
        let (mut pq, mut pk, mut pv, mut po, mut pdo, mut plse, mut pdq, mut pdk, mut pdv) = (
            q.as_device_ptr(),
            k.as_device_ptr(),
            v.as_device_ptr(),
            out.as_device_ptr(),
            dout.as_device_ptr(),
            lse.as_device_ptr(),
            dq.as_device_ptr(),
            dk.as_device_ptr(),
            dv.as_device_ptr(),
        );
        let (mut pb, mut ps, mut ph, mut phd, mut psc) = (batch, seq, heads, hdim, scale);
        let mut params: [*mut c_void; 14] = [
            (&mut pq as *mut u64).cast(),
            (&mut pk as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pdo as *mut u64).cast(),
            (&mut plse as *mut u64).cast(),
            (&mut pdq as *mut u64).cast(),
            (&mut pdk as *mut u64).cast(),
            (&mut pdv as *mut u64).cast(),
            (&mut pb as *mut u32).cast(),
            (&mut ps as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut phd as *mut u32).cast(),
            (&mut psc as *mut f32).cast(),
        ];
        let timing = self.session.launch_kernel_timed(
            &self.module,
            "strata_rt_flash_attn_bwd",
            (seq.div_ceil(8), batch * heads, 1),
            (32, 8, 1),
            0,
            &mut params,
        )?;
        Ok(timing.elapsed_us)
    }

    /// M16 Single-token (`M=1`) persistent KV-cache append + online-softmax attention decode.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_attn_decode(
        &self,
        q: &DeviceBuffer,
        k_cur: &DeviceBuffer,
        v_cur: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        out: &DeviceBuffer,
        pos: u32,
        heads: u32,
        hdim: u32,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        let (mut pq, mut pkc, mut pvc, mut pk, mut pv, mut po) = (
            q.as_device_ptr(),
            k_cur.as_device_ptr(),
            v_cur.as_device_ptr(),
            k_cache.as_device_ptr(),
            v_cache.as_device_ptr(),
            out.as_device_ptr(),
        );
        let (mut ppos, mut ph, mut phd, mut psc) = (pos, heads, hdim, scale);
        let mut params: [*mut c_void; 10] = [
            (&mut pq as *mut u64).cast(),
            (&mut pkc as *mut u64).cast(),
            (&mut pvc as *mut u64).cast(),
            (&mut pk as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut ppos as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut phd as *mut u32).cast(),
            (&mut psc as *mut f32).cast(),
        ];
        self.launch(
            "strata_rt_kv_attn_decode",
            (heads, 1, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    pub fn transpose_f32(
        &self,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pd) = (src.as_device_ptr(), dst.as_device_ptr());
        let (mut pr, mut pc) = (rows, cols);
        let mut params: [*mut c_void; 4] = [
            (&mut ps as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut pr as *mut u32).cast(),
            (&mut pc as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_transpose_f32",
            (cols.div_ceil(16), rows.div_ceil(16), 1),
            (16, 16, 1),
            &mut params,
        )
    }

    pub fn f32_to_half(
        &self,
        src: &DeviceBuffer,
        dst_u16: &DeviceBuffer,
        n: u32,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pd) = (src.as_device_ptr(), dst_u16.as_device_ptr());
        let mut pn = n;
        let mut params: [*mut c_void; 3] = [
            (&mut ps as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_f32_to_half",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Quantize FP32 master weights on GPU into packed `TwoBitFast` bytes + FP32 STE trits.
    pub fn quantize_t158_twobit(
        &self,
        w_f32: &DeviceBuffer,
        out_u8: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        n: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pw, mut pu, mut pf) = (
            w_f32.as_device_ptr(),
            out_u8.as_device_ptr(),
            out_f32.as_device_ptr(),
        );
        let mut pn = n;
        let mut params: [*mut c_void; 4] = [
            (&mut pw as *mut u64).cast(),
            (&mut pu as *mut u64).cast(),
            (&mut pf as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        let n_bytes = n.div_ceil(4);
        self.launch(
            "strata_rt_quantize_t158_twobit",
            (n_bytes.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Quantize FP32 master weights on GPU into packed `TwoBitFast` bytes only (skipping FP32 STE buffer).
    pub fn quantize_t158_twobit_packed_only(
        &self,
        w_f32: &DeviceBuffer,
        out_u8: &DeviceBuffer,
        n: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pw, mut pu, mut pf) = (w_f32.as_device_ptr(), out_u8.as_device_ptr(), 0_u64);
        let mut pn = n;
        let mut params: [*mut c_void; 4] = [
            (&mut pw as *mut u64).cast(),
            (&mut pu as *mut u64).cast(),
            (&mut pf as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        let n_bytes = n.div_ceil(4);
        self.launch(
            "strata_rt_quantize_t158_twobit",
            (n_bytes.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Fused 3D `[E, D0, D1]` f32 -> transposed `[E, D1, D0]` half/bf16.
    pub fn f32_to_half_t3d(
        &self,
        in_f32: &DeviceBuffer,
        out_half: &DeviceBuffer,
        e: u32,
        d0: u32,
        d1: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pi, mut po) = (in_f32.as_device_ptr(), out_half.as_device_ptr());
        let (mut pe, mut pd0, mut pd1) = (e, d0, d1);
        let mut params: [*mut c_void; 5] = [
            (&mut pi as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pe as *mut u32).cast(),
            (&mut pd0 as *mut u32).cast(),
            (&mut pd1 as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_f32_to_half_t3d",
            (d0.div_ceil(16), d1.div_ceil(16), e.max(1)),
            (16, 16, 1),
            &mut params,
        )
    }

    /// Fused 3D packed 2-bit `t1.58` `[E, D0, D1]` -> transposed `[E, D1, D0]` half/bf16.
    pub fn unpack_t158_twobit_to_half_t3d(
        &self,
        in_u8: &DeviceBuffer,
        out_half: &DeviceBuffer,
        e: u32,
        d0: u32,
        d1: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pi, mut po) = (in_u8.as_device_ptr(), out_half.as_device_ptr());
        let (mut pe, mut pd0, mut pd1) = (e, d0, d1);
        let mut params: [*mut c_void; 5] = [
            (&mut pi as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pe as *mut u32).cast(),
            (&mut pd0 as *mut u32).cast(),
            (&mut pd1 as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_unpack_t158_twobit_to_half_t3d",
            (d0.div_ceil(16), d1.div_ceil(16), e.max(1)),
            (16, 16, 1),
            &mut params,
        )
    }

    /// Unpack packed 2-bit `t1.58` bytes back to FP32 `{-1.0, 0.0, +1.0}` on GPU.
    pub fn unpack_t158_twobit_to_f32(
        &self,
        in_u8: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        n: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pi, mut po) = (in_u8.as_device_ptr(), out_f32.as_device_ptr());
        let mut pn = n;
        let mut params: [*mut c_void; 3] = [
            (&mut pi as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_unpack_t158_twobit_to_f32",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn elem_binary(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        out: &DeviceBuffer,
        n: u32,
        op: u32,
        b_mode: u32,
        inner: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pa, mut pb, mut po) = (a.as_device_ptr(), b.as_device_ptr(), out.as_device_ptr());
        let (mut pn, mut pop, mut pbm, mut pin) = (n, op, b_mode, inner.max(1));
        let mut params: [*mut c_void; 7] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pop as *mut u32).cast(),
            (&mut pbm as *mut u32).cast(),
            (&mut pin as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_elem_binary",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    pub fn elem_unary(
        &self,
        x: &DeviceBuffer,
        out: &DeviceBuffer,
        n: u32,
        op: u32,
    ) -> Result<(), RuntimeError> {
        let (mut px, mut po) = (x.as_device_ptr(), out.as_device_ptr());
        let (mut pn, mut pop) = (n, op);
        let mut params: [*mut c_void; 4] = [
            (&mut px as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pop as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_elem_unary",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    pub fn fill_f32(&self, out: &DeviceBuffer, val: f32, n: u32) -> Result<(), RuntimeError> {
        let mut po = out.as_device_ptr();
        let (mut pv, mut pn) = (val, n);
        let mut params: [*mut c_void; 3] = [
            (&mut po as *mut u64).cast(),
            (&mut pv as *mut f32).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_fill_f32",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    pub fn add_inplace_f32(
        &self,
        dst: &DeviceBuffer,
        src: &DeviceBuffer,
        n: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pd, mut ps) = (dst.as_device_ptr(), src.as_device_ptr());
        let mut pn = n;
        let mut params: [*mut c_void; 3] = [
            (&mut pd as *mut u64).cast(),
            (&mut ps as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_add_inplace_f32",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    pub fn embed_gather(
        &self,
        emb: &DeviceBuffer,
        ids: &DeviceBuffer,
        out: &DeviceBuffer,
        t: u32,
        d: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pe, mut pi, mut po) = (
            emb.as_device_ptr(),
            ids.as_device_ptr(),
            out.as_device_ptr(),
        );
        let (mut pt, mut pd) = (t, d);
        let mut params: [*mut c_void; 5] = [
            (&mut pe as *mut u64).cast(),
            (&mut pi as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_embed_gather",
            ((t * d).div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    pub fn embed_scatter_add(
        &self,
        dout: &DeviceBuffer,
        ids: &DeviceBuffer,
        demb: &DeviceBuffer,
        t: u32,
        d: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pdo, mut pi, mut pde) = (
            dout.as_device_ptr(),
            ids.as_device_ptr(),
            demb.as_device_ptr(),
        );
        let (mut pt, mut pd) = (t, d);
        let mut params: [*mut c_void; 5] = [
            (&mut pdo as *mut u64).cast(),
            (&mut pi as *mut u64).cast(),
            (&mut pde as *mut u64).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_embed_scatter_add",
            ((t * d).div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fwd(
        &self,
        x: &DeviceBuffer,
        gamma: &DeviceBuffer,
        y: &DeviceBuffer,
        rrms: &DeviceBuffer,
        rows: u32,
        dim: u32,
        eps: f32,
    ) -> Result<(), RuntimeError> {
        let (mut px, mut pg, mut py, mut pr) = (
            x.as_device_ptr(),
            gamma.as_device_ptr(),
            y.as_device_ptr(),
            rrms.as_device_ptr(),
        );
        let (mut prows, mut pdim, mut peps) = (rows, dim, eps);
        let mut params: [*mut c_void; 7] = [
            (&mut px as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut py as *mut u64).cast(),
            (&mut pr as *mut u64).cast(),
            (&mut prows as *mut u32).cast(),
            (&mut pdim as *mut u32).cast(),
            (&mut peps as *mut f32).cast(),
        ];
        self.launch(
            "strata_rt_rmsnorm_fwd",
            (rows, 1, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd(
        &self,
        x: &DeviceBuffer,
        gamma: &DeviceBuffer,
        dy: &DeviceBuffer,
        rrms: &DeviceBuffer,
        dx: &DeviceBuffer,
        dgamma: &DeviceBuffer,
        rows: u32,
        dim: u32,
    ) -> Result<(), RuntimeError> {
        let (mut px, mut pg, mut pdy, mut pr, mut pdx, mut pdg) = (
            x.as_device_ptr(),
            gamma.as_device_ptr(),
            dy.as_device_ptr(),
            rrms.as_device_ptr(),
            dx.as_device_ptr(),
            dgamma.as_device_ptr(),
        );
        let (mut prows, mut pdim) = (rows, dim);
        let mut params: [*mut c_void; 8] = [
            (&mut px as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut pdy as *mut u64).cast(),
            (&mut pr as *mut u64).cast(),
            (&mut pdx as *mut u64).cast(),
            (&mut pdg as *mut u64).cast(),
            (&mut prows as *mut u32).cast(),
            (&mut pdim as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_rmsnorm_bwd",
            (rows, 1, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn causal_attn_fwd(
        &self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        out: &DeviceBuffer,
        batch: u32,
        seq: u32,
        heads: u32,
        hdim: u32,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        let (mut pq, mut pk, mut pv, mut po) = (
            q.as_device_ptr(),
            k.as_device_ptr(),
            v.as_device_ptr(),
            out.as_device_ptr(),
        );
        let (mut pb, mut ps, mut ph, mut phd, mut psc) = (batch, seq, heads, hdim, scale);
        let mut params: [*mut c_void; 9] = [
            (&mut pq as *mut u64).cast(),
            (&mut pk as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pb as *mut u32).cast(),
            (&mut ps as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut phd as *mut u32).cast(),
            (&mut psc as *mut f32).cast(),
        ];
        self.launch(
            "strata_rt_causal_attn_fwd",
            (seq, batch * heads, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn causal_attn_bwd(
        &self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        out: &DeviceBuffer,
        dout: &DeviceBuffer,
        dq: &DeviceBuffer,
        dk: &DeviceBuffer,
        dv: &DeviceBuffer,
        batch: u32,
        seq: u32,
        heads: u32,
        hdim: u32,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        let (mut pq, mut pk, mut pv, mut po, mut pdo, mut pdq, mut pdk, mut pdv) = (
            q.as_device_ptr(),
            k.as_device_ptr(),
            v.as_device_ptr(),
            out.as_device_ptr(),
            dout.as_device_ptr(),
            dq.as_device_ptr(),
            dk.as_device_ptr(),
            dv.as_device_ptr(),
        );
        let (mut pb, mut ps, mut ph, mut phd, mut psc) = (batch, seq, heads, hdim, scale);
        let mut params: [*mut c_void; 13] = [
            (&mut pq as *mut u64).cast(),
            (&mut pk as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pdo as *mut u64).cast(),
            (&mut pdq as *mut u64).cast(),
            (&mut pdk as *mut u64).cast(),
            (&mut pdv as *mut u64).cast(),
            (&mut pb as *mut u32).cast(),
            (&mut ps as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut phd as *mut u32).cast(),
            (&mut psc as *mut f32).cast(),
        ];
        self.launch(
            "strata_rt_causal_attn_bwd",
            (seq, batch * heads, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    pub fn swiglu_fwd(
        &self,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        out: &DeviceBuffer,
        n: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pg, mut pu, mut po) = (
            gate.as_device_ptr(),
            up.as_device_ptr(),
            out.as_device_ptr(),
        );
        let mut pn = n;
        let mut params: [*mut c_void; 4] = [
            (&mut pg as *mut u64).cast(),
            (&mut pu as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_swiglu_fwd",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    pub fn swiglu_bwd(
        &self,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        dout: &DeviceBuffer,
        dgate: &DeviceBuffer,
        dup: &DeviceBuffer,
        n: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pg, mut pu, mut pdo, mut pdg, mut pdu) = (
            gate.as_device_ptr(),
            up.as_device_ptr(),
            dout.as_device_ptr(),
            dgate.as_device_ptr(),
            dup.as_device_ptr(),
        );
        let mut pn = n;
        let mut params: [*mut c_void; 6] = [
            (&mut pg as *mut u64).cast(),
            (&mut pu as *mut u64).cast(),
            (&mut pdo as *mut u64).cast(),
            (&mut pdg as *mut u64).cast(),
            (&mut pdu as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_swiglu_bwd",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    pub fn cross_entropy_fwd_bwd(
        &self,
        logits: &DeviceBuffer,
        targets: &DeviceBuffer,
        loss: &DeviceBuffer,
        dlogits: &DeviceBuffer,
        rows: u32,
        vocab: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pl, mut pt, mut plo, mut pdl) = (
            logits.as_device_ptr(),
            targets.as_device_ptr(),
            loss.as_device_ptr(),
            dlogits.as_device_ptr(),
        );
        let (mut pr, mut pv) = (rows, vocab);
        let mut params: [*mut c_void; 6] = [
            (&mut pl as *mut u64).cast(),
            (&mut pt as *mut u64).cast(),
            (&mut plo as *mut u64).cast(),
            (&mut pdl as *mut u64).cast(),
            (&mut pr as *mut u32).cast(),
            (&mut pv as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_cross_entropy_fwd_bwd",
            (rows, 1, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    pub fn moe_route_top2(
        &self,
        logits: &DeviceBuffer,
        top_exp: &DeviceBuffer,
        top_gate: &DeviceBuffer,
        rows: u32,
        experts: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pl, mut pe, mut pg) = (
            logits.as_device_ptr(),
            top_exp.as_device_ptr(),
            top_gate.as_device_ptr(),
        );
        let (mut pr, mut pex) = (rows, experts);
        let mut params: [*mut c_void; 5] = [
            (&mut pl as *mut u64).cast(),
            (&mut pe as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut pr as *mut u32).cast(),
            (&mut pex as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_moe_route_top2",
            (rows.div_ceil(128), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    pub fn moe_gather_expert(
        &self,
        x: &DeviceBuffer,
        tok_ids: &DeviceBuffer,
        out: &DeviceBuffer,
        count: u32,
        dim: u32,
    ) -> Result<(), RuntimeError> {
        let (mut px, mut pt, mut po) = (
            x.as_device_ptr(),
            tok_ids.as_device_ptr(),
            out.as_device_ptr(),
        );
        let (mut pc, mut pd) = (count, dim);
        let mut params: [*mut c_void; 5] = [
            (&mut px as *mut u64).cast(),
            (&mut pt as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pc as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_moe_gather_expert",
            ((count * dim).div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    pub fn moe_scatter_add_expert(
        &self,
        y_exp: &DeviceBuffer,
        tok_ids: &DeviceBuffer,
        gates: &DeviceBuffer,
        out_acc: &DeviceBuffer,
        count: u32,
        dim: u32,
    ) -> Result<(), RuntimeError> {
        let (mut py, mut pt, mut pg, mut po) = (
            y_exp.as_device_ptr(),
            tok_ids.as_device_ptr(),
            gates.as_device_ptr(),
            out_acc.as_device_ptr(),
        );
        let (mut pc, mut pd) = (count, dim);
        let mut params: [*mut c_void; 6] = [
            (&mut py as *mut u64).cast(),
            (&mut pt as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pc as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_moe_scatter_add_expert",
            ((count * dim).div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_bwd_expert_gather(
        &self,
        dy: &DeviceBuffer,
        y_exp: &DeviceBuffer,
        tok_ids: &DeviceBuffer,
        gates: &DeviceBuffer,
        route_slots: &DeviceBuffer,
        dy_exp: &DeviceBuffer,
        dgate_all: &DeviceBuffer,
        count: u32,
        dim: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pdy, mut py, mut pt, mut pg, mut prs, mut pdye, mut pdga) = (
            dy.as_device_ptr(),
            y_exp.as_device_ptr(),
            tok_ids.as_device_ptr(),
            gates.as_device_ptr(),
            route_slots.as_device_ptr(),
            dy_exp.as_device_ptr(),
            dgate_all.as_device_ptr(),
        );
        let (mut pc, mut pd) = (count, dim);
        let mut params: [*mut c_void; 9] = [
            (&mut pdy as *mut u64).cast(),
            (&mut py as *mut u64).cast(),
            (&mut pt as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut prs as *mut u64).cast(),
            (&mut pdye as *mut u64).cast(),
            (&mut pdga as *mut u64).cast(),
            (&mut pc as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_moe_bwd_expert_gather",
            (count, 1, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    pub fn moe_route_bwd(
        &self,
        top_exp: &DeviceBuffer,
        top_gate: &DeviceBuffer,
        dgate: &DeviceBuffer,
        dlogits: &DeviceBuffer,
        rows: u32,
        experts: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pe, mut pg, mut pdg, mut pdl) = (
            top_exp.as_device_ptr(),
            top_gate.as_device_ptr(),
            dgate.as_device_ptr(),
            dlogits.as_device_ptr(),
        );
        let (mut pr, mut pex) = (rows, experts);
        let mut params: [*mut c_void; 6] = [
            (&mut pe as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut pdg as *mut u64).cast(),
            (&mut pdl as *mut u64).cast(),
            (&mut pr as *mut u32).cast(),
            (&mut pex as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_moe_route_bwd",
            (rows.div_ceil(128), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    pub fn reduce_row(
        &self,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        rows: u32,
        cols: u32,
        kind: u32,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pd) = (src.as_device_ptr(), dst.as_device_ptr());
        let (mut pr, mut pc, mut pk) = (rows, cols, kind);
        let mut params: [*mut c_void; 5] = [
            (&mut ps as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut pr as *mut u32).cast(),
            (&mut pc as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_reduce_row",
            (rows, 1, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step(
        &self,
        w: &DeviceBuffer,
        g: &DeviceBuffer,
        m: &DeviceBuffer,
        v: &DeviceBuffer,
        n: u32,
        lr: f32,
        wd: f32,
        step: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pw, mut pg, mut pm, mut pv) = (
            w.as_device_ptr(),
            g.as_device_ptr(),
            m.as_device_ptr(),
            v.as_device_ptr(),
        );
        let mut pn = n;
        let mut plr = lr;
        let mut pwd = wd;
        let mut b1: f32 = 0.9;
        let mut b2: f32 = 0.999;
        let t = step.max(1) as i32;
        let mut bc1_inv = 1.0 / (1.0 - b1.powi(t));
        let mut bc2_inv = 1.0 / (1.0 - b2.powi(t));
        let mut eps: f32 = 1e-8;
        let mut params: [*mut c_void; 12] = [
            (&mut pw as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut pm as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut plr as *mut f32).cast(),
            (&mut pwd as *mut f32).cast(),
            (&mut b1 as *mut f32).cast(),
            (&mut b2 as *mut f32).cast(),
            (&mut bc1_inv as *mut f32).cast(),
            (&mut bc2_inv as *mut f32).cast(),
            (&mut eps as *mut f32).cast(),
        ];
        self.launch(
            "strata_rt_adamw_step",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Advance GPU-resident AdamW bias-correction state `[b1_pow, b2_pow, bc1_inv, bc2_inv]`
    /// by one step inside a captured CUDA Graph (zero host scalar updates).
    pub fn adamw_tick(&self, state: &DeviceBuffer) -> Result<(), RuntimeError> {
        let mut pstate = state.as_device_ptr();
        let mut b1: f32 = 0.9;
        let mut b2: f32 = 0.999;
        let mut params: [*mut c_void; 3] = [
            (&mut pstate as *mut u64).cast(),
            (&mut b1 as *mut f32).cast(),
            (&mut b2 as *mut f32).cast(),
        ];
        self.launch("strata_rt_adamw_tick", (1, 1, 1), (1, 1, 1), &mut params)
    }

    /// CUDA-Graph-replayable AdamW update reading `bc1_inv`/`bc2_inv` from GPU `state`.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step_graph(
        &self,
        w: &DeviceBuffer,
        g: &DeviceBuffer,
        m: &DeviceBuffer,
        v: &DeviceBuffer,
        state: &DeviceBuffer,
        n: u32,
        lr: f32,
        wd: f32,
    ) -> Result<(), RuntimeError> {
        let (mut pw, mut pg, mut pm, mut pv, mut pstate) = (
            w.as_device_ptr(),
            g.as_device_ptr(),
            m.as_device_ptr(),
            v.as_device_ptr(),
            state.as_device_ptr(),
        );
        let mut pn = n;
        let mut plr = lr;
        let mut pwd = wd;
        let mut b1: f32 = 0.9;
        let mut b2: f32 = 0.999;
        let mut eps: f32 = 1e-8;
        let mut params: [*mut c_void; 11] = [
            (&mut pw as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut pm as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut pstate as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut plr as *mut f32).cast(),
            (&mut pwd as *mut f32).cast(),
            (&mut b1 as *mut f32).cast(),
            (&mut b2 as *mut f32).cast(),
            (&mut eps as *mut f32).cast(),
        ];
        self.launch(
            "strata_rt_adamw_step_graph",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M18 Fused 2D Transposed-Input + Accumulate-Epilogue GEMM (`flags`: 1=transA, 2=transB, 4=acc, 8=bf16).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_ext_f32(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        c: &DeviceBuffer,
        acc_ptr: u64,
        m: u32,
        k: u32,
        n: u32,
        flags: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pa, mut pb, mut pc, mut pacc) = (
            a.as_device_ptr(),
            b.as_device_ptr(),
            c.as_device_ptr(),
            acc_ptr,
        );
        let (mut pm, mut pk, mut pn, mut pf) = (m, k, n, flags);
        let mut params: [*mut c_void; 8] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut pacc as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pf as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_gemm_ext",
            (n.div_ceil(64), m.div_ceil(64), 1),
            (16, 16, 1),
            &mut params,
        )
    }

    /// Stream-asynchronous Crown Jewel `Jagged + t1.58 TwoBitFast + mma.sync` MoE forward (zero host sync).
    #[allow(clippy::too_many_arguments)]
    pub fn jagged_t158_tc_async(
        &self,
        x_half: &DeviceBuffer,
        offsets: &DeviceBuffer,
        w_twobit: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        d_in: u32,
        d_out: u32,
        max_expert_tokens: u32,
        num_experts: u32,
    ) -> Result<(), RuntimeError> {
        if max_expert_tokens == 0 || num_experts == 0 || d_out == 0 {
            return Ok(());
        }
        let (mut px, mut poff, mut pw, mut po) = (
            x_half.as_device_ptr(),
            offsets.as_device_ptr(),
            w_twobit.as_device_ptr(),
            out_f32.as_device_ptr(),
        );
        let (mut pdin, mut pdout) = (d_in, d_out);
        let mut params: [*mut c_void; 6] = [
            (&mut px as *mut u64).cast(),
            (&mut poff as *mut u64).cast(),
            (&mut pw as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pdin as *mut u32).cast(),
            (&mut pdout as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_jagged_t158_tc",
            (
                d_out.div_ceil(64),
                max_expert_tokens.div_ceil(32),
                num_experts,
            ),
            (128, 1, 1),
            &mut params,
        )
    }

    /// Stream-asynchronous SRAM-tiled FlashAttention-2 Forward (zero host sync).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_fwd_async(
        &self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        out: &DeviceBuffer,
        lse: &DeviceBuffer,
        batch: u32,
        seq: u32,
        heads: u32,
        hdim: u32,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        if batch == 0 || seq == 0 || heads == 0 {
            return Ok(());
        }
        let (mut pq, mut pk, mut pv, mut po, mut plse) = (
            q.as_device_ptr(),
            k.as_device_ptr(),
            v.as_device_ptr(),
            out.as_device_ptr(),
            lse.as_device_ptr(),
        );
        let (mut pb, mut ps, mut ph, mut phd, mut psc) = (batch, seq, heads, hdim, scale);
        let mut params: [*mut c_void; 10] = [
            (&mut pq as *mut u64).cast(),
            (&mut pk as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut plse as *mut u64).cast(),
            (&mut pb as *mut u32).cast(),
            (&mut ps as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut phd as *mut u32).cast(),
            (&mut psc as *mut f32).cast(),
        ];
        self.launch(
            "strata_rt_flash_attn_fwd",
            (seq.div_ceil(16), batch * heads, 1),
            (32, 4, 1),
            &mut params,
        )
    }

    /// Stream-asynchronous SRAM-tiled FlashAttention-2 LSE-recomputed Backward (zero host sync).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_bwd_async(
        &self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        out: &DeviceBuffer,
        dout: &DeviceBuffer,
        lse: &DeviceBuffer,
        dq: &DeviceBuffer,
        dk: &DeviceBuffer,
        dv: &DeviceBuffer,
        batch: u32,
        seq: u32,
        heads: u32,
        hdim: u32,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        if batch == 0 || seq == 0 || heads == 0 {
            return Ok(());
        }
        let (mut pq, mut pk, mut pv, mut po, mut pdo, mut plse, mut pdq, mut pdk, mut pdv) = (
            q.as_device_ptr(),
            k.as_device_ptr(),
            v.as_device_ptr(),
            out.as_device_ptr(),
            dout.as_device_ptr(),
            lse.as_device_ptr(),
            dq.as_device_ptr(),
            dk.as_device_ptr(),
            dv.as_device_ptr(),
        );
        let (mut pb, mut ps, mut ph, mut phd, mut psc) = (batch, seq, heads, hdim, scale);
        let mut params: [*mut c_void; 14] = [
            (&mut pq as *mut u64).cast(),
            (&mut pk as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pdo as *mut u64).cast(),
            (&mut plse as *mut u64).cast(),
            (&mut pdq as *mut u64).cast(),
            (&mut pdk as *mut u64).cast(),
            (&mut pdv as *mut u64).cast(),
            (&mut pb as *mut u32).cast(),
            (&mut ps as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut phd as *mut u32).cast(),
            (&mut psc as *mut f32).cast(),
        ];
        self.launch(
            "strata_rt_flash_attn_bwd",
            (seq.div_ceil(8), batch * heads, 1),
            (32, 8, 1),
            &mut params,
        )
    }

    /// M27 Tensor Core FlashAttention-2 Forward (`D=64` or `D=128`, FP16 on `sm_75`, BF16 on `sm_80+`).
    /// Supports GQA (`heads_q != heads_kv`), causal block skipping, sliding-window attention,
    /// arbitrary unaligned `seq`, and both `[B, H, T, D]` (`layout_bthd=false`) and `[B, T, H, D]`
    /// (`layout_bthd=true`) zero-copy layouts. Zero `O(T^2)` HBM allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_tc_fwd_async(
        &self,
        q_half: &DeviceBuffer,
        k_half: &DeviceBuffer,
        v_half: &DeviceBuffer,
        out_half: &DeviceBuffer,
        lse_f32: &DeviceBuffer,
        batch: u32,
        seq: u32,
        heads_q: u32,
        heads_kv: u32,
        hdim: u32,
        scale: f32,
        causal: bool,
        window: u32,
        layout_bthd: bool,
    ) -> Result<(), RuntimeError> {
        if batch == 0 || seq == 0 || heads_q == 0 || heads_kv == 0 {
            return Ok(());
        }
        if !heads_q.is_multiple_of(heads_kv) {
            return Err(RuntimeError::InvalidArgument(format!(
                "flash_attn_tc_fwd requires heads_q ({heads_q}) divisible by heads_kv ({heads_kv})"
            )));
        }
        let kernel_name = match hdim {
            64 => "strata_rt_flash_attn_tc_fwd_d64",
            80 => "strata_rt_flash_attn_tc_fwd_d80",
            96 => "strata_rt_flash_attn_tc_fwd_d96",
            128 => "strata_rt_flash_attn_tc_fwd_d128",
            other => {
                return Err(RuntimeError::InvalidArgument(format!(
                    "flash_attn_tc_fwd requires hdim in {{64, 80, 96, 128}}, got {other}"
                )));
            }
        };
        let (mut pq, mut pk, mut pv, mut po, mut plse) = (
            q_half.as_device_ptr(),
            k_half.as_device_ptr(),
            v_half.as_device_ptr(),
            out_half.as_device_ptr(),
            lse_f32.as_device_ptr(),
        );
        let (mut pb, mut ps, mut phq, mut phkv, mut psc) = (batch, seq, heads_q, heads_kv, scale);
        let mut pcausal = u32::from(causal);
        let mut pwin = window;
        let mut play = u32::from(layout_bthd);
        let mut params: [*mut c_void; 13] = [
            (&mut pq as *mut u64).cast(),
            (&mut pk as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut plse as *mut u64).cast(),
            (&mut pb as *mut u32).cast(),
            (&mut ps as *mut u32).cast(),
            (&mut phq as *mut u32).cast(),
            (&mut phkv as *mut u32).cast(),
            (&mut psc as *mut f32).cast(),
            (&mut pcausal as *mut u32).cast(),
            (&mut pwin as *mut u32).cast(),
            (&mut play as *mut u32).cast(),
        ];
        self.launch(
            kernel_name,
            (seq.div_ceil(64), batch * heads_q, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M27 Tensor Core FlashAttention-2 Backward (`D=64` or `D=128`, 5x Tensor Core MMAs).
    /// Runs `bwd_prep`, zeroes atomic accumulation buffers (`dq_f32`, plus `dk_f32`/`dv_f32` for GQA),
    /// and computes exact FP32 gradients (`dq_f32`, `dk_f32`, `dv_f32`) with zero `O(T^2)` HBM.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_tc_bwd_async(
        &self,
        q_half: &DeviceBuffer,
        k_half: &DeviceBuffer,
        v_half: &DeviceBuffer,
        out_half: &DeviceBuffer,
        dout_half: &DeviceBuffer,
        lse_f32: &DeviceBuffer,
        drow_f32: &DeviceBuffer,
        dq_f32: &DeviceBuffer,
        dk_f32: &DeviceBuffer,
        dv_f32: &DeviceBuffer,
        batch: u32,
        seq: u32,
        heads_q: u32,
        heads_kv: u32,
        hdim: u32,
        scale: f32,
        causal: bool,
        window: u32,
        layout_bthd: bool,
    ) -> Result<(), RuntimeError> {
        if batch == 0 || seq == 0 || heads_q == 0 || heads_kv == 0 {
            return Ok(());
        }
        if !heads_q.is_multiple_of(heads_kv) {
            return Err(RuntimeError::InvalidArgument(format!(
                "flash_attn_tc_bwd requires heads_q ({heads_q}) divisible by heads_kv ({heads_kv})"
            )));
        }
        let (kernel_name, bc) = match hdim {
            64 => ("strata_rt_flash_attn_tc_bwd_d64", 64_u32),
            80 => ("strata_rt_flash_attn_tc_bwd_d80", 32_u32),
            96 => ("strata_rt_flash_attn_tc_bwd_d96", 32_u32),
            128 => ("strata_rt_flash_attn_tc_bwd_d128", 32_u32),
            other => {
                return Err(RuntimeError::InvalidArgument(format!(
                    "flash_attn_tc_bwd requires hdim in {{64, 80, 96, 128}}, got {other}"
                )));
            }
        };
        // 1. Pre-pass: D_row[bh_q, t] = dot(dO, O) in FP32.
        {
            let (mut po, mut pdo, mut pdrow) = (
                out_half.as_device_ptr(),
                dout_half.as_device_ptr(),
                drow_f32.as_device_ptr(),
            );
            let (mut ps, mut phq, mut phd, mut play) = (seq, heads_q, hdim, u32::from(layout_bthd));
            let mut prep_params: [*mut c_void; 7] = [
                (&mut po as *mut u64).cast(),
                (&mut pdo as *mut u64).cast(),
                (&mut pdrow as *mut u64).cast(),
                (&mut ps as *mut u32).cast(),
                (&mut phq as *mut u32).cast(),
                (&mut phd as *mut u32).cast(),
                (&mut play as *mut u32).cast(),
            ];
            self.launch(
                "strata_rt_flash_attn_tc_bwd_prep",
                (seq, batch * heads_q, 1),
                (32, 1, 1),
                &mut prep_params,
            )?;
        }
        // 2. Dispatch: for `seq >= 256` use M46 Atomic-Free Split-Loop FA4 (`bwd_dkv` + `bwd_dq`:
        //    ZERO `dQ` global atomics, ZERO `dQ` memset, overlapped `cp.async` on `sm_80+`!).
        //    For tiny `seq < 256`, single-launch fused `tc_bwd` avoids extra launch latency.
        let use_split_atomic_free = seq >= 256;
        if !use_split_atomic_free {
            let q_elems = batch * seq * heads_q * hdim;
            self.fill_f32(dq_f32, 0.0, q_elems)?;
        }
        if heads_q > heads_kv {
            let kv_elems = batch * seq * heads_kv * hdim;
            self.fill_f32(dk_f32, 0.0, kv_elems)?;
            self.fill_f32(dv_f32, 0.0, kv_elems)?;
        }
        // 3. Launch Tensor Core FlashAttention backward kernel(s).
        let (mut pq, mut pk, mut pv, mut pdo, mut plse, mut pdrow, mut pdq, mut pdk, mut pdv) = (
            q_half.as_device_ptr(),
            k_half.as_device_ptr(),
            v_half.as_device_ptr(),
            dout_half.as_device_ptr(),
            lse_f32.as_device_ptr(),
            drow_f32.as_device_ptr(),
            dq_f32.as_device_ptr(),
            dk_f32.as_device_ptr(),
            dv_f32.as_device_ptr(),
        );
        let (mut pb, mut ps, mut phq, mut phkv, mut psc) = (batch, seq, heads_q, heads_kv, scale);
        let mut pcausal = u32::from(causal);
        let mut pwin = window;
        let mut play = u32::from(layout_bthd);
        if use_split_atomic_free {
            let (dkv_sym, dq_sym, dq_br) = match hdim {
                64 => (
                    "strata_rt_flash_attn_fa4_bwd_dkv_d64",
                    "strata_rt_flash_attn_fa4_bwd_dq_d64",
                    64_u32,
                ),
                80 => (
                    "strata_rt_flash_attn_fa4_bwd_dkv_d80",
                    "strata_rt_flash_attn_fa4_bwd_dq_d80",
                    32_u32,
                ),
                96 => (
                    "strata_rt_flash_attn_fa4_bwd_dkv_d96",
                    "strata_rt_flash_attn_fa4_bwd_dq_d96",
                    32_u32,
                ),
                128 => (
                    "strata_rt_flash_attn_fa4_bwd_dkv_d128",
                    "strata_rt_flash_attn_fa4_bwd_dq_d128",
                    32_u32,
                ),
                _ => {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "unsupported FA4 split bwd head_dim {hdim}"
                    )));
                }
            };
            let mut dkv_params: [*mut c_void; 17] = [
                (&mut pq as *mut u64).cast(),
                (&mut pk as *mut u64).cast(),
                (&mut pv as *mut u64).cast(),
                (&mut pdo as *mut u64).cast(),
                (&mut plse as *mut u64).cast(),
                (&mut pdrow as *mut u64).cast(),
                (&mut pdq as *mut u64).cast(),
                (&mut pdk as *mut u64).cast(),
                (&mut pdv as *mut u64).cast(),
                (&mut pb as *mut u32).cast(),
                (&mut ps as *mut u32).cast(),
                (&mut phq as *mut u32).cast(),
                (&mut phkv as *mut u32).cast(),
                (&mut psc as *mut f32).cast(),
                (&mut pcausal as *mut u32).cast(),
                (&mut pwin as *mut u32).cast(),
                (&mut play as *mut u32).cast(),
            ];
            self.launch(
                dkv_sym,
                (seq.div_ceil(bc), batch * heads_q, 1),
                (128, 1, 1),
                &mut dkv_params,
            )?;
            let mut dq_params: [*mut c_void; 15] = [
                (&mut pq as *mut u64).cast(),
                (&mut pk as *mut u64).cast(),
                (&mut pv as *mut u64).cast(),
                (&mut pdo as *mut u64).cast(),
                (&mut plse as *mut u64).cast(),
                (&mut pdrow as *mut u64).cast(),
                (&mut pdq as *mut u64).cast(),
                (&mut pb as *mut u32).cast(),
                (&mut ps as *mut u32).cast(),
                (&mut phq as *mut u32).cast(),
                (&mut phkv as *mut u32).cast(),
                (&mut psc as *mut f32).cast(),
                (&mut pcausal as *mut u32).cast(),
                (&mut pwin as *mut u32).cast(),
                (&mut play as *mut u32).cast(),
            ];
            return self.launch(
                dq_sym,
                (seq.div_ceil(dq_br), batch * heads_q, 1),
                (128, 1, 1),
                &mut dq_params,
            );
        }
        let mut params: [*mut c_void; 17] = [
            (&mut pq as *mut u64).cast(),
            (&mut pk as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut pdo as *mut u64).cast(),
            (&mut plse as *mut u64).cast(),
            (&mut pdrow as *mut u64).cast(),
            (&mut pdq as *mut u64).cast(),
            (&mut pdk as *mut u64).cast(),
            (&mut pdv as *mut u64).cast(),
            (&mut pb as *mut u32).cast(),
            (&mut ps as *mut u32).cast(),
            (&mut phq as *mut u32).cast(),
            (&mut phkv as *mut u32).cast(),
            (&mut psc as *mut f32).cast(),
            (&mut pcausal as *mut u32).cast(),
            (&mut pwin as *mut u32).cast(),
            (&mut play as *mut u32).cast(),
        ];
        self.launch(
            kernel_name,
            (seq.div_ceil(bc), batch * heads_q, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M28 Sub-1.58-Bit `BitcosSparse` + `Jagged` CSR + `mma.sync` MoE Forward (zero `div`/`rem`).
    #[allow(clippy::too_many_arguments)]
    pub fn jagged_bitcos_tc_async(
        &self,
        x_half: &DeviceBuffer,
        offsets: &DeviceBuffer,
        nz_masks: &DeviceBuffer,
        tile_offsets: &DeviceBuffer,
        sign_words: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        d_in: u32,
        d_out: u32,
        max_expert_tokens: u32,
        num_experts: u32,
    ) -> Result<(), RuntimeError> {
        if max_expert_tokens == 0 || num_experts == 0 || d_out == 0 {
            return Ok(());
        }
        if !d_in.is_multiple_of(32) || !d_out.is_multiple_of(64) {
            return Err(RuntimeError::InvalidArgument(format!(
                "jagged_bitcos_tc requires d_in ({d_in}) % 32 == 0 and d_out ({d_out}) % 64 == 0"
            )));
        }
        let (mut px, mut poff, mut pnz, mut pto, mut psgn, mut po) = (
            x_half.as_device_ptr(),
            offsets.as_device_ptr(),
            nz_masks.as_device_ptr(),
            tile_offsets.as_device_ptr(),
            sign_words.as_device_ptr(),
            out_f32.as_device_ptr(),
        );
        let (mut pdin, mut pdout) = (d_in, d_out);
        let mut params: [*mut c_void; 8] = [
            (&mut px as *mut u64).cast(),
            (&mut poff as *mut u64).cast(),
            (&mut pnz as *mut u64).cast(),
            (&mut pto as *mut u64).cast(),
            (&mut psgn as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pdin as *mut u32).cast(),
            (&mut pdout as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_jagged_bitcos_tc",
            (d_out / 64, max_expert_tokens.div_ceil(32), num_experts),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M28 Sub-1.58-Bit `BitcosSparse` Jagged MoE STE Backward `dX = dY @ W^T` (zero dense HBM).
    #[allow(clippy::too_many_arguments)]
    pub fn jagged_bitcos_bwd_dx_async(
        &self,
        dy_half: &DeviceBuffer,
        offsets: &DeviceBuffer,
        nz_masks: &DeviceBuffer,
        tile_offsets: &DeviceBuffer,
        sign_words: &DeviceBuffer,
        dx_f32: &DeviceBuffer,
        d_in: u32,
        d_out: u32,
        max_expert_tokens: u32,
        num_experts: u32,
    ) -> Result<(), RuntimeError> {
        if max_expert_tokens == 0 || num_experts == 0 || d_in == 0 {
            return Ok(());
        }
        if !d_in.is_multiple_of(32) || !d_out.is_multiple_of(64) {
            return Err(RuntimeError::InvalidArgument(format!(
                "jagged_bitcos_bwd_dx requires d_in ({d_in}) % 32 == 0 and d_out ({d_out}) % 64 == 0"
            )));
        }
        let (mut pdy, mut poff, mut pnz, mut pto, mut psgn, mut pdx) = (
            dy_half.as_device_ptr(),
            offsets.as_device_ptr(),
            nz_masks.as_device_ptr(),
            tile_offsets.as_device_ptr(),
            sign_words.as_device_ptr(),
            dx_f32.as_device_ptr(),
        );
        let (mut pdin, mut pdout) = (d_in, d_out);
        let mut params: [*mut c_void; 8] = [
            (&mut pdy as *mut u64).cast(),
            (&mut poff as *mut u64).cast(),
            (&mut pnz as *mut u64).cast(),
            (&mut pto as *mut u64).cast(),
            (&mut psgn as *mut u64).cast(),
            (&mut pdx as *mut u64).cast(),
            (&mut pdin as *mut u32).cast(),
            (&mut pdout as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_jagged_bitcos_bwd_dx",
            (d_in / 32, max_expert_tokens.div_ceil(32), num_experts),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M28 Fused SRAM Chunked Gated Linear Recurrence Forward (`C=32, D=64`).
    /// When `use_tc == true`, uses 4x Tensor Core `mma.sync` per chunk; when `false`, uses exact FP32 SRAM tiling.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_recurrence_fwd_async(
        &self,
        q_f32: &DeviceBuffer,
        k_f32: &DeviceBuffer,
        v_f32: &DeviceBuffer,
        g_f32: &DeviceBuffer,
        h0_ptr: u64,
        y_f32: &DeviceBuffer,
        h_chunks_ptr: u64,
        h_final_ptr: u64,
        batch: u32,
        heads: u32,
        seq: u32,
        hdim: u32,
        use_tc: bool,
    ) -> Result<(), RuntimeError> {
        if batch == 0 || heads == 0 || seq == 0 {
            return Ok(());
        }
        if hdim != 64 {
            return Err(RuntimeError::InvalidArgument(format!(
                "gated_recurrence requires hdim == 64, got {hdim}"
            )));
        }
        let (mut pq, mut pk, mut pv, mut pg, mut ph0, mut py, mut phc, mut phf) = (
            q_f32.as_device_ptr(),
            k_f32.as_device_ptr(),
            v_f32.as_device_ptr(),
            g_f32.as_device_ptr(),
            h0_ptr,
            y_f32.as_device_ptr(),
            h_chunks_ptr,
            h_final_ptr,
        );
        let mut pseq = seq;
        let mut params: [*mut c_void; 9] = [
            (&mut pq as *mut u64).cast(),
            (&mut pk as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut ph0 as *mut u64).cast(),
            (&mut py as *mut u64).cast(),
            (&mut phc as *mut u64).cast(),
            (&mut phf as *mut u64).cast(),
            (&mut pseq as *mut u32).cast(),
        ];
        let sym = if use_tc {
            "strata_rt_gated_recurrence_tc_fwd"
        } else {
            "strata_rt_gated_recurrence_f32_fwd"
        };
        self.launch(sym, (batch * heads, 1, 1), (128, 1, 1), &mut params)
    }

    /// M28+ Fused SRAM Chunked Gated Linear Recurrence Recomputed Backward (`C=32, D=64`).
    ///
    /// When `use_tc` is true, launches the 9-MMA Tensor Core `strata_rt_gated_recurrence_tc_bwd`
    /// kernel (~20x faster than scalar FP32 while keeping 0 O(T) HBM state materialization).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_recurrence_bwd_async(
        &self,
        q_f32: &DeviceBuffer,
        k_f32: &DeviceBuffer,
        v_f32: &DeviceBuffer,
        g_f32: &DeviceBuffer,
        h_chunks_f32: &DeviceBuffer,
        dy_f32: &DeviceBuffer,
        dh_final_ptr: u64,
        dq_f32: &DeviceBuffer,
        dk_f32: &DeviceBuffer,
        dv_f32: &DeviceBuffer,
        dg_f32: &DeviceBuffer,
        dh0_ptr: u64,
        batch: u32,
        heads: u32,
        seq: u32,
        hdim: u32,
        use_tc: bool,
    ) -> Result<(), RuntimeError> {
        if batch == 0 || heads == 0 || seq == 0 {
            return Ok(());
        }
        if hdim != 64 {
            return Err(RuntimeError::InvalidArgument(format!(
                "gated_recurrence_bwd requires hdim == 64, got {hdim}"
            )));
        }
        let (
            mut pq,
            mut pk,
            mut pv,
            mut pg,
            mut phc,
            mut pdy,
            mut pdhf,
            mut pdq,
            mut pdk,
            mut pdv,
            mut pdg,
            mut pdh0,
        ) = (
            q_f32.as_device_ptr(),
            k_f32.as_device_ptr(),
            v_f32.as_device_ptr(),
            g_f32.as_device_ptr(),
            h_chunks_f32.as_device_ptr(),
            dy_f32.as_device_ptr(),
            dh_final_ptr,
            dq_f32.as_device_ptr(),
            dk_f32.as_device_ptr(),
            dv_f32.as_device_ptr(),
            dg_f32.as_device_ptr(),
            dh0_ptr,
        );
        let mut pseq = seq;
        let mut params: [*mut c_void; 13] = [
            (&mut pq as *mut u64).cast(),
            (&mut pk as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut phc as *mut u64).cast(),
            (&mut pdy as *mut u64).cast(),
            (&mut pdhf as *mut u64).cast(),
            (&mut pdq as *mut u64).cast(),
            (&mut pdk as *mut u64).cast(),
            (&mut pdv as *mut u64).cast(),
            (&mut pdg as *mut u64).cast(),
            (&mut pdh0 as *mut u64).cast(),
            (&mut pseq as *mut u32).cast(),
        ];
        let sym = if use_tc {
            "strata_rt_gated_recurrence_tc_bwd"
        } else {
            "strata_rt_gated_recurrence_f32_bwd"
        };
        self.launch(sym, (batch * heads, 1, 1), (128, 1, 1), &mut params)
    }

    /// M29 Split-K + 3-Stage Pipelined `64x64x32` Tensor Core GEMM + Fused Register Epilogue.
    ///
    /// `epilogue_mode`: `0=raw`, `1=bias+silu`, `2=residual`, `3=bias+silu+residual`.
    /// When `split_k > 1`, `partial_scratch` must hold `split_k * m * n * 4` bytes and this method
    /// chains `strata_rt_splitk_reduce_epilogue` deterministically on the active stream.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tc_splitk_async(
        &self,
        a_half: &DeviceBuffer,
        b_half: &DeviceBuffer,
        bias_ptr: u64,
        res_ptr: u64,
        partial_scratch: Option<&DeviceBuffer>,
        out_f32: &DeviceBuffer,
        m: u32,
        k: u32,
        n: u32,
        split_k: u32,
        epilogue_mode: u32,
    ) -> Result<(), RuntimeError> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let sk = split_k.max(1);
        let dst_ptr = if sk > 1 {
            partial_scratch
                .ok_or_else(|| {
                    RuntimeError::InvalidArgument(
                        "gemm_tc_splitk requires partial_scratch buffer when split_k > 1"
                            .to_owned(),
                    )
                })?
                .as_device_ptr()
        } else {
            out_f32.as_device_ptr()
        };
        let (mut pa, mut pb, mut pbias, mut pres, mut pdst) = (
            a_half.as_device_ptr(),
            b_half.as_device_ptr(),
            bias_ptr,
            res_ptr,
            dst_ptr,
        );
        let (mut pm, mut pk, mut pn, mut psk, mut pepi) = (m, k, n, sk, epilogue_mode);
        let mut params: [*mut c_void; 10] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pbias as *mut u64).cast(),
            (&mut pres as *mut u64).cast(),
            (&mut pdst as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut psk as *mut u32).cast(),
            (&mut pepi as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_gemm_tc_splitk",
            (n.div_ceil(64), m.div_ceil(64), sk),
            (128, 1, 1),
            &mut params,
        )?;
        if sk > 1 {
            let mut ppart = dst_ptr;
            let mut pb2 = bias_ptr;
            let mut pr2 = res_ptr;
            let mut pout = out_f32.as_device_ptr();
            let total = m * n;
            let (mut ptot, mut pn2, mut psk2, mut pepi2) = (total, n, sk, epilogue_mode);
            let mut rparams: [*mut c_void; 8] = [
                (&mut ppart as *mut u64).cast(),
                (&mut pb2 as *mut u64).cast(),
                (&mut pr2 as *mut u64).cast(),
                (&mut pout as *mut u64).cast(),
                (&mut ptot as *mut u32).cast(),
                (&mut pn2 as *mut u32).cast(),
                (&mut psk2 as *mut u32).cast(),
                (&mut pepi2 as *mut u32).cast(),
            ];
            self.launch(
                "strata_rt_splitk_reduce_epilogue",
                (total.div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut rparams,
            )?;
        }
        Ok(())
    }

    /// Execute a single 3D-grid (`grid.z = batches`) Batched Tensor Core `mma.sync` GEMM:
    /// `[batches, M, K] half @ [batches, K, N] half -> [batches, M, N] f32` in ONE GPU launch!
    #[allow(clippy::too_many_arguments)]
    pub fn batched_gemm_tc_async(
        &self,
        a_half: &DeviceBuffer,
        b_half: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        batches: u32,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<(), RuntimeError> {
        if batches == 0 || m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let (mut pa, mut pb, mut pbias, mut pres, mut pdst) = (
            a_half.as_device_ptr(),
            b_half.as_device_ptr(),
            0_u64,
            0_u64,
            out_f32.as_device_ptr(),
        );
        // `p_split_k == 0` selects 3D-grid batched TC mode (`batch = %ctaid.z`)!
        let (mut pm, mut pk, mut pn, mut psk, mut pepi) = (m, k, n, 0_u32, 0_u32);
        let mut params: [*mut c_void; 10] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pbias as *mut u64).cast(),
            (&mut pres as *mut u64).cast(),
            (&mut pdst as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut psk as *mut u32).cast(),
            (&mut pepi as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_gemm_tc_splitk",
            (n.div_ceil(64), m.div_ceil(64), batches),
            (128, 1, 1),
            &mut params,
        )
    }

    /// Execute a single 3D-grid (`grid.z = num_experts`) Zero-Padding Jagged CSR Dense Tensor Core
    /// GroupedMatMul (`X_half [T_tot, d_in] @ W_half [E, d_in, d_out] -> Out_f32 [T_tot, d_out]`)!
    #[allow(clippy::too_many_arguments)]
    pub fn jagged_dense_tc_async(
        &self,
        x_half: &DeviceBuffer,
        offsets_u32: &DeviceBuffer,
        w_half: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        d_in: u32,
        d_out: u32,
        max_expert_tokens: u32,
        num_experts: u32,
    ) -> Result<(), RuntimeError> {
        if max_expert_tokens == 0 || num_experts == 0 || d_in == 0 || d_out == 0 {
            return Ok(());
        }
        let (mut pa, mut pb, mut poff, mut pres, mut pdst) = (
            x_half.as_device_ptr(),
            w_half.as_device_ptr(),
            offsets_u32.as_device_ptr(),
            0_u64,
            out_f32.as_device_ptr(),
        );
        // `p_split_k == u32::MAX` selects Jagged CSR Dense TC mode (`p_bias = offsets_u32`)!
        let (mut pm, mut pk, mut pn, mut psk, mut pepi) =
            (max_expert_tokens, d_in, d_out, u32::MAX, 0_u32);
        let mut params: [*mut c_void; 10] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut poff as *mut u64).cast(),
            (&mut pres as *mut u64).cast(),
            (&mut pdst as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut psk as *mut u32).cast(),
            (&mut pepi as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_gemm_tc_splitk",
            (
                d_out.div_ceil(64),
                max_expert_tokens.div_ceil(64),
                num_experts,
            ),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M29 Dual-Projection Fused `SwiGLU` Tensor Core GEMM (`silu(X @ W_gate) * (X @ W_up)`, zero HBM intermediates).
    #[allow(clippy::too_many_arguments)]
    pub fn fused_swiglu_tc_async(
        &self,
        x_half: &DeviceBuffer,
        w_gate_half: &DeviceBuffer,
        w_up_half: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        m: u32,
        k: u32,
        h: u32,
    ) -> Result<(), RuntimeError> {
        if m == 0 || k == 0 || h == 0 {
            return Ok(());
        }
        let (mut px, mut pwg, mut pwu, mut po) = (
            x_half.as_device_ptr(),
            w_gate_half.as_device_ptr(),
            w_up_half.as_device_ptr(),
            out_f32.as_device_ptr(),
        );
        let (mut pm, mut pk, mut ph) = (m, k, h);
        let mut params: [*mut c_void; 7] = [
            (&mut px as *mut u64).cast(),
            (&mut pwg as *mut u64).cast(),
            (&mut pwu as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_fused_swiglu_tc",
            (h.div_ceil(32), m.div_ceil(64), 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M29 High-Arithmetic-Intensity `128x128x32` Tensor Core GEMM (8 warps, `32 KiB` XOR SRAM).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tc_128x128_async(
        &self,
        a_half: &DeviceBuffer,
        b_half: &DeviceBuffer,
        out_f32: &DeviceBuffer,
        m: u32,
        k: u32,
        n: u32,
        apply_silu: bool,
    ) -> Result<(), RuntimeError> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let (mut pa, mut pb, mut po) = (
            a_half.as_device_ptr(),
            b_half.as_device_ptr(),
            out_f32.as_device_ptr(),
        );
        let (mut pm, mut pk, mut pn, mut psilu) = (m, k, n, u32::from(apply_silu));
        let mut params: [*mut c_void; 7] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut psilu as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_gemm_tc_128x128",
            (n.div_ceil(128), m.div_ceil(128), 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M29 Tensor Core `mma.sync` Grouped MoE Weight Gradient (`dW[e] = X_e^T @ dY_e`).
    ///
    /// Replaces scalar FP32 `grouped_mm_grad_w` with coalesced 128-bit XOR-swizzled Tensor Core
    /// `ldmatrix.x4.trans + mma.sync` (~25x faster MoE backward!).
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_mm_grad_w_tc_async(
        &self,
        x_half: &DeviceBuffer,
        dy_half: &DeviceBuffer,
        offsets_u32: &DeviceBuffer,
        dw_f32: &DeviceBuffer,
        d_in: u32,
        d_out: u32,
        num_experts: u32,
    ) -> Result<(), RuntimeError> {
        if d_in == 0 || d_out == 0 || num_experts == 0 {
            return Ok(());
        }
        let (mut px, mut pdy, mut poff, mut pdw) = (
            x_half.as_device_ptr(),
            dy_half.as_device_ptr(),
            offsets_u32.as_device_ptr(),
            dw_f32.as_device_ptr(),
        );
        let (mut pdi, mut pdo) = (d_in, d_out);
        let mut params: [*mut c_void; 6] = [
            (&mut px as *mut u64).cast(),
            (&mut pdy as *mut u64).cast(),
            (&mut poff as *mut u64).cast(),
            (&mut pdw as *mut u64).cast(),
            (&mut pdi as *mut u32).cast(),
            (&mut pdo as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_grouped_mm_grad_w_tc",
            (d_out.div_ceil(64), d_in.div_ceil(64), num_experts),
            (128, 1, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_ext_ptrs(
        &self,
        a_ptr: u64,
        b_ptr: u64,
        c_ptr: u64,
        acc_ptr: u64,
        m: u32,
        k: u32,
        n: u32,
        flags: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pa, mut pb, mut pc, mut pacc) = (a_ptr, b_ptr, c_ptr, acc_ptr);
        let (mut pm, mut pk, mut pn, mut pf) = (m, k, n, flags);
        let mut params: [*mut c_void; 8] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut pacc as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pf as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_gemm_ext",
            (n.div_ceil(64), m.div_ceil(64), 1),
            (16, 16, 1),
            &mut params,
        )
    }

    /// Milestone 20 Fused Chunked Linear Cross-Entropy Forward + Backward (`0 [N, V]` HBM!).
    ///
    /// Computes exact scalar mean cross-entropy loss plus exact `dH [N, D]` and `dW [V, D]`
    /// by streaming vocab slices of size `chunk_v` through a single fixed `O(N * chunk_v)` scratch
    /// buffer (`Z_chunk`), never materializing the `[N, V]` logits matrix in HBM.
    /// Returns `(loss, scratch_bytes_allocated)`.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_linear_ce_fwd_bwd(
        &self,
        h_nd: &DeviceBuffer,
        w_vd: &DeviceBuffer,
        targets_u32: &DeviceBuffer,
        dh_nd: &DeviceBuffer,
        dw_vd: &DeviceBuffer,
        n_tok: u32,
        d_model: u32,
        vocab: u32,
        chunk_v: u32,
    ) -> Result<(f32, u64), RuntimeError> {
        let s = self.session;
        let cv = chunk_v.max(1).min(vocab);
        let z_bytes = (n_tok as usize) * (cv as usize) * 4;
        let row_bytes = (n_tok as usize) * 4;
        let z_chunk = s.alloc_bytes(z_bytes)?;
        let row_max = s.alloc_bytes(row_bytes)?;
        let row_sum = s.alloc_bytes(row_bytes)?;
        let tgt_logit = s.alloc_bytes(row_bytes)?;
        let lse = s.alloc_bytes(row_bytes)?;
        let tok_loss = s.alloc_bytes(row_bytes)?;
        let scratch_bytes = (z_bytes + 5 * row_bytes) as u64;

        self.fill_f32(&row_max, -1e30_f32, n_tok)?;
        self.fill_f32(&row_sum, 0.0, n_tok)?;
        self.fill_f32(&tgt_logit, 0.0, n_tok)?;

        let h_ptr = h_nd.as_device_ptr();
        let w_base = w_vd.as_device_ptr();
        let dw_base = dw_vd.as_device_ptr();
        let z_ptr = z_chunk.as_device_ptr();
        let dh_ptr = dh_nd.as_device_ptr();

        // Pass 1: streaming online-LSE forward over vocab chunks `[v0, v0 + cur_c)`
        let mut v0 = 0_u32;
        while v0 < vocab {
            let cur_c = cv.min(vocab - v0);
            let w_chunk_ptr = w_base + (v0 as u64) * (d_model as u64) * 4;
            // Z_chunk [N, cur_c] = H [N, D] @ W_chunk^T [D, cur_c] (flags=2 -> trans_b)
            self.gemm_ext_ptrs(h_ptr, w_chunk_ptr, z_ptr, 0, n_tok, d_model, cur_c, 2)?;
            let (mut pz, mut ptgt, mut pmax, mut psum, mut ptlog) = (
                z_ptr,
                targets_u32.as_device_ptr(),
                row_max.as_device_ptr(),
                row_sum.as_device_ptr(),
                tgt_logit.as_device_ptr(),
            );
            let (mut pn, mut pc, mut pv0) = (n_tok, cur_c, v0);
            let mut params: [*mut c_void; 8] = [
                (&mut pz as *mut u64).cast(),
                (&mut ptgt as *mut u64).cast(),
                (&mut pmax as *mut u64).cast(),
                (&mut psum as *mut u64).cast(),
                (&mut ptlog as *mut u64).cast(),
                (&mut pn as *mut u32).cast(),
                (&mut pc as *mut u32).cast(),
                (&mut pv0 as *mut u32).cast(),
            ];
            self.launch(
                "strata_rt_chunked_ce_lse_update",
                (n_tok, 1, 1),
                (32, 1, 1),
                &mut params,
            )?;
            v0 += cur_c;
        }

        // Finalize `lse` & per-token NLL
        {
            let (mut pmax, mut psum, mut ptlog, mut plse, mut ptloss) = (
                row_max.as_device_ptr(),
                row_sum.as_device_ptr(),
                tgt_logit.as_device_ptr(),
                lse.as_device_ptr(),
                tok_loss.as_device_ptr(),
            );
            let mut pn = n_tok;
            let mut params: [*mut c_void; 6] = [
                (&mut pmax as *mut u64).cast(),
                (&mut psum as *mut u64).cast(),
                (&mut ptlog as *mut u64).cast(),
                (&mut plse as *mut u64).cast(),
                (&mut ptloss as *mut u64).cast(),
                (&mut pn as *mut u32).cast(),
            ];
            self.launch(
                "strata_rt_chunked_ce_finalize",
                (n_tok.div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut params,
            )?;
        }

        // Pass 2: streaming gradient accumulation backward (reusing `z_chunk` IN-PLACE!)
        self.fill_f32(dh_nd, 0.0, n_tok * d_model)?;
        let inv_n = 1.0_f32 / (n_tok.max(1) as f32);
        let mut v0 = 0_u32;
        while v0 < vocab {
            let cur_c = cv.min(vocab - v0);
            let w_chunk_ptr = w_base + (v0 as u64) * (d_model as u64) * 4;
            let dw_chunk_ptr = dw_base + (v0 as u64) * (d_model as u64) * 4;
            // Recompute Z_chunk [N, cur_c] = H @ W_chunk^T
            self.gemm_ext_ptrs(h_ptr, w_chunk_ptr, z_ptr, 0, n_tok, d_model, cur_c, 2)?;
            // In-place dZ_chunk = (exp(Z - lse) - one_hot) / N
            {
                let (mut pz, mut plse, mut ptgt) =
                    (z_ptr, lse.as_device_ptr(), targets_u32.as_device_ptr());
                let (mut pn, mut pc, mut pv0, mut pinv) = (n_tok, cur_c, v0, inv_n);
                let mut params: [*mut c_void; 7] = [
                    (&mut pz as *mut u64).cast(),
                    (&mut plse as *mut u64).cast(),
                    (&mut ptgt as *mut u64).cast(),
                    (&mut pn as *mut u32).cast(),
                    (&mut pc as *mut u32).cast(),
                    (&mut pv0 as *mut u32).cast(),
                    (&mut pinv as *mut f32).cast(),
                ];
                let total = n_tok.saturating_mul(cur_c);
                self.launch(
                    "strata_rt_chunked_ce_grad_inplace",
                    (total.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )?;
            }
            // Accumulate dH [N, D] += dZ_chunk [N, cur_c] @ W_chunk [cur_c, D] (flags=4 -> has_acc)
            self.gemm_ext_ptrs(z_ptr, w_chunk_ptr, dh_ptr, dh_ptr, n_tok, cur_c, d_model, 4)?;
            // Write dW_chunk [cur_c, D] = dZ_chunk^T [cur_c, N] @ H [N, D] (flags=1 -> trans_a)
            self.gemm_ext_ptrs(z_ptr, h_ptr, dw_chunk_ptr, 0, cur_c, n_tok, d_model, 1)?;
            v0 += cur_c;
        }

        let loss_vec = tok_loss.copy_to_host_f32(n_tok as usize)?;
        let mean_loss = loss_vec.iter().sum::<f32>() / (n_tok.max(1) as f32);
        Ok((mean_loss, scratch_bytes))
    }

    /// M24 In-place GPU scaling (`buf[i] *= scale`) for gradient accumulation & L2 clipping.
    pub fn scale_inplace_f32(
        &self,
        buf: &DeviceBuffer,
        n: u32,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        if n == 0 {
            return Ok(());
        }
        let mut pbuf = buf.as_device_ptr();
        let mut pn = n;
        let mut ps = scale;
        let mut params: [*mut c_void; 3] = [
            (&mut pbuf as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut ps as *mut f32).cast(),
        ];
        self.launch(
            "strata_rt_scale_inplace_f32",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M24 GPU warp-shuffle L2 sum-of-squares accumulation (`out_acc[0] += sum(buf[i]^2)`).
    pub fn l2_sum_sq_f32(
        &self,
        buf: &DeviceBuffer,
        out_acc: &DeviceBuffer,
        n: u32,
    ) -> Result<(), RuntimeError> {
        if n == 0 {
            return Ok(());
        }
        let mut pbuf = buf.as_device_ptr();
        let mut pout = out_acc.as_device_ptr();
        let mut pn = n;
        let mut params: [*mut c_void; 3] = [
            (&mut pbuf as *mut u64).cast(),
            (&mut pout as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        let blocks = n.div_ceil(256).clamp(1, 1024);
        self.launch(
            "strata_rt_l2_sum_sq_f32",
            (blocks, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M41 Zero-Sync Chunked CE Online-LSE Update on active stream (1 warp/token).
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_ce_lse_update_async(
        &self,
        z_chunk_f32: &DeviceBuffer,
        targets_u32: &DeviceBuffer,
        row_max: &DeviceBuffer,
        row_sum: &DeviceBuffer,
        tgt_logit: &DeviceBuffer,
        n_tok: u32,
        chunk_v: u32,
        v0: u32,
    ) -> Result<(), RuntimeError> {
        if n_tok == 0 || chunk_v == 0 {
            return Ok(());
        }
        let (mut pz, mut ptgt, mut pmax, mut psum, mut ptlog) = (
            z_chunk_f32.as_device_ptr(),
            targets_u32.as_device_ptr(),
            row_max.as_device_ptr(),
            row_sum.as_device_ptr(),
            tgt_logit.as_device_ptr(),
        );
        let (mut pn, mut pc, mut pv0) = (n_tok, chunk_v, v0);
        let mut params: [*mut c_void; 8] = [
            (&mut pz as *mut u64).cast(),
            (&mut ptgt as *mut u64).cast(),
            (&mut pmax as *mut u64).cast(),
            (&mut psum as *mut u64).cast(),
            (&mut ptlog as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pc as *mut u32).cast(),
            (&mut pv0 as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_chunked_ce_lse_update",
            (n_tok, 1, 1),
            (32, 1, 1),
            &mut params,
        )
    }

    /// M41 Zero-Sync Chunked CE Finalize LSE + Mean Loss into GPU scalar `loss_out[0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_ce_finalize_mean_async(
        &self,
        row_max: &DeviceBuffer,
        row_sum: &DeviceBuffer,
        tgt_logit: &DeviceBuffer,
        lse_out: &DeviceBuffer,
        loss_out: &DeviceBuffer,
        n_tok: u32,
    ) -> Result<(), RuntimeError> {
        if n_tok == 0 {
            return Ok(());
        }
        let (mut pmax, mut psum, mut ptlog, mut plse, mut ploss) = (
            row_max.as_device_ptr(),
            row_sum.as_device_ptr(),
            tgt_logit.as_device_ptr(),
            lse_out.as_device_ptr(),
            loss_out.as_device_ptr(),
        );
        let mut pn = n_tok;
        let mut params: [*mut c_void; 6] = [
            (&mut pmax as *mut u64).cast(),
            (&mut psum as *mut u64).cast(),
            (&mut ptlog as *mut u64).cast(),
            (&mut plse as *mut u64).cast(),
            (&mut ploss as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_chunked_ce_finalize_mean",
            (1, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M41 Zero-Div Zero-Sync 2D-Grid Chunked CE Backward -> FP16/BF16 `dZ_half` for Tensor Core `dH`/`dW`.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_ce_grad_half_2d_async(
        &self,
        z_chunk_f32: &DeviceBuffer,
        lse: &DeviceBuffer,
        targets_u32: &DeviceBuffer,
        grad_loss_ptr: &DeviceBuffer,
        dz_half_out: &DeviceBuffer,
        n_tok: u32,
        chunk_v: u32,
        v0: u32,
    ) -> Result<(), RuntimeError> {
        if n_tok == 0 || chunk_v == 0 {
            return Ok(());
        }
        let (mut pz, mut plse, mut ptgt, mut pgl, mut pdz) = (
            z_chunk_f32.as_device_ptr(),
            lse.as_device_ptr(),
            targets_u32.as_device_ptr(),
            grad_loss_ptr.as_device_ptr(),
            dz_half_out.as_device_ptr(),
        );
        let (mut pn, mut pc, mut pv0) = (n_tok, chunk_v, v0);
        let mut params: [*mut c_void; 8] = [
            (&mut pz as *mut u64).cast(),
            (&mut plse as *mut u64).cast(),
            (&mut ptgt as *mut u64).cast(),
            (&mut pgl as *mut u64).cast(),
            (&mut pdz as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pc as *mut u32).cast(),
            (&mut pv0 as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_chunked_ce_grad_half_2d",
            (chunk_v.div_ceil(32), n_tok.div_ceil(8), 1),
            (32, 8, 1),
            &mut params,
        )
    }
}
