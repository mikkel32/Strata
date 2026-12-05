//! Typed Rust launcher wrapper over Strata's pure-Rust JIT-compiled PTX runtime kernel suite.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;

use strata_codegen_ptx::{PtxTarget, emit_runtime_ops_ptx};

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
                self.func_cache.borrow_mut().insert(name.to_owned(), f);
                f
            }
        };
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
            (seq.div_ceil(4), batch * heads, 1),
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
            (seq.div_ceil(4), batch * heads, 1),
            (32, 4, 1),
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
            (n.div_ceil(16), m.div_ceil(16), 1),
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
            (seq.div_ceil(4), batch * heads, 1),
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
            (seq.div_ceil(4), batch * heads, 1),
            (32, 4, 1),
            &mut params,
        )
    }
}
