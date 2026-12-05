//! Typed Rust launchers for Milestone 15's general N-D tensor & Jagged MoE GPU PTX kernels.

use std::ffi::c_void;

use crate::gpu_ops::GpuKernelLib;
use crate::{DeviceBuffer, RuntimeError};

impl GpuKernelLib<'_> {
    /// Batched 3D/N-D FP32 GEMM (`[batch, M, K] @ [batch, K, N] -> [batch, M, N]`).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_gemm_f32(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        c: &DeviceBuffer,
        batch: u32,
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
            "strata_rt_batched_gemm_f32",
            (n.div_ceil(16), m.div_ceil(16), batch),
            (16, 16, 1),
            &mut params,
        )
    }

    /// General N-D reduction `[outer, axis_len, inner] -> [outer, 1, inner]` (`kind`: 0=sum, 1=max, 2=mean).
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_nd(
        &self,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        outer: u32,
        axis_len: u32,
        inner: u32,
        kind: u32,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pd) = (src.as_device_ptr(), dst.as_device_ptr());
        let (mut po, mut pa, mut pi, mut pk) = (outer, axis_len, inner, kind);
        let mut params: [*mut c_void; 6] = [
            (&mut ps as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut po as *mut u32).cast(),
            (&mut pa as *mut u32).cast(),
            (&mut pi as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
        ];
        let total = outer.saturating_mul(inner);
        self.launch(
            "strata_rt_reduce_nd",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// General N-D `(dim0, dim1)` swap via 5-factor decomposition on `.b32`.
    #[allow(clippy::too_many_arguments)]
    pub fn transpose_nd(
        &self,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        outer: u32,
        d0: u32,
        mid: u32,
        d1: u32,
        inner: u32,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pd) = (src.as_device_ptr(), dst.as_device_ptr());
        let (mut po, mut pd0, mut pm, mut pd1, mut pi) = (outer, d0, mid, d1, inner);
        let mut params: [*mut c_void; 7] = [
            (&mut ps as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut po as *mut u32).cast(),
            (&mut pd0 as *mut u32).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pd1 as *mut u32).cast(),
            (&mut pi as *mut u32).cast(),
        ];
        let total = outer
            .saturating_mul(d0)
            .saturating_mul(mid)
            .saturating_mul(d1)
            .saturating_mul(inner);
        self.launch(
            "strata_rt_transpose_nd",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// General N-D broadcast using packed `[out_shape.., in_strides..]` GPU metadata.
    pub fn broadcast_nd(
        &self,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        meta: &DeviceBuffer,
        total: u32,
        rank: u32,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pd, mut pm) = (
            src.as_device_ptr(),
            dst.as_device_ptr(),
            meta.as_device_ptr(),
        );
        let (mut pt, mut pr) = (total, rank);
        let mut params: [*mut c_void; 5] = [
            (&mut ps as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut pm as *mut u64).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut pr as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_broadcast_nd",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// General N-D slice along any axis on `.b32`.
    #[allow(clippy::too_many_arguments)]
    pub fn slice_nd(
        &self,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        outer: u32,
        in_ax: u32,
        out_ax: u32,
        inner: u32,
        start: u32,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pd) = (src.as_device_ptr(), dst.as_device_ptr());
        let (mut po, mut pia, mut poa, mut pi, mut pst) = (outer, in_ax, out_ax, inner, start);
        let mut params: [*mut c_void; 7] = [
            (&mut ps as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut po as *mut u32).cast(),
            (&mut pia as *mut u32).cast(),
            (&mut poa as *mut u32).cast(),
            (&mut pi as *mut u32).cast(),
            (&mut pst as *mut u32).cast(),
        ];
        let total = outer.saturating_mul(out_ax).saturating_mul(inner);
        self.launch(
            "strata_rt_slice_nd",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// General N-D concat along any axis on `.b32`.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_nd(
        &self,
        lhs: &DeviceBuffer,
        rhs: &DeviceBuffer,
        dst: &DeviceBuffer,
        outer: u32,
        lhs_ax: u32,
        rhs_ax: u32,
        inner: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pl, mut pr, mut pd) = (
            lhs.as_device_ptr(),
            rhs.as_device_ptr(),
            dst.as_device_ptr(),
        );
        let (mut po, mut pla, mut pra, mut pi) = (outer, lhs_ax, rhs_ax, inner);
        let mut params: [*mut c_void; 7] = [
            (&mut pl as *mut u64).cast(),
            (&mut pr as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut po as *mut u32).cast(),
            (&mut pla as *mut u32).cast(),
            (&mut pra as *mut u32).cast(),
            (&mut pi as *mut u32).cast(),
        ];
        let total = outer
            .saturating_mul(lhs_ax.saturating_add(rhs_ax))
            .saturating_mul(inner);
        self.launch(
            "strata_rt_concat_nd",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// General N-D gather along any axis on `.b32`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_nd(
        &self,
        src: &DeviceBuffer,
        indices: &DeviceBuffer,
        dst: &DeviceBuffer,
        outer: u32,
        src_ax: u32,
        idx_len: u32,
        inner: u32,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pix, mut pd) = (
            src.as_device_ptr(),
            indices.as_device_ptr(),
            dst.as_device_ptr(),
        );
        let (mut po, mut psa, mut pil, mut pi) = (outer, src_ax, idx_len, inner);
        let mut params: [*mut c_void; 7] = [
            (&mut ps as *mut u64).cast(),
            (&mut pix as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut po as *mut u32).cast(),
            (&mut psa as *mut u32).cast(),
            (&mut pil as *mut u32).cast(),
            (&mut pi as *mut u32).cast(),
        ];
        let total = outer.saturating_mul(idx_len).saturating_mul(inner);
        self.launch(
            "strata_rt_gather_nd",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// General N-D atomic scatter-add along any axis on `.f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_add_nd(
        &self,
        src: &DeviceBuffer,
        indices: &DeviceBuffer,
        dst: &DeviceBuffer,
        outer: u32,
        dst_ax: u32,
        idx_len: u32,
        inner: u32,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pix, mut pd) = (
            src.as_device_ptr(),
            indices.as_device_ptr(),
            dst.as_device_ptr(),
        );
        let (mut po, mut pda, mut pil, mut pi) = (outer, dst_ax, idx_len, inner);
        let mut params: [*mut c_void; 7] = [
            (&mut ps as *mut u64).cast(),
            (&mut pix as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut po as *mut u32).cast(),
            (&mut pda as *mut u32).cast(),
            (&mut pil as *mut u32).cast(),
            (&mut pi as *mut u32).cast(),
        ];
        let total = outer.saturating_mul(idx_len).saturating_mul(inner);
        self.launch(
            "strata_rt_scatter_add_nd",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// GPU STE quantize+dequantize in `f32` (`mode`: `0 = t1.58`, `1 = u2`).
    pub fn quantize_subbyte_f32(
        &self,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        n: u32,
        mode: u32,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pd) = (src.as_device_ptr(), dst.as_device_ptr());
        let (mut pn, mut pm) = (n, mode);
        let mut params: [*mut c_void; 4] = [
            (&mut ps as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
            (&mut pm as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_quantize_subbyte_f32",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// GPU MXFP4 (E2M1, 16-elem block scale) quantize+dequantize in `f32`.
    pub fn quantize_mxfp4_f32(
        &self,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        n: u32,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pd) = (src.as_device_ptr(), dst.as_device_ptr());
        let mut pn = n;
        let mut params: [*mut c_void; 3] = [
            (&mut ps as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        let blocks = n.div_ceil(16);
        self.launch(
            "strata_rt_quantize_mxfp4_f32",
            (blocks.div_ceil(128), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// Bit-exact IEEE-754 RNE `f32 -> bf16 -> f32` rounding on GPU (sm_75/80/90).
    pub fn round_bf16_f32(
        &self,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        n: u32,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pd) = (src.as_device_ptr(), dst.as_device_ptr());
        let mut pn = n;
        let mut params: [*mut c_void; 3] = [
            (&mut ps as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut pn as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_round_bf16_f32",
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M11 `64x64x16` vectorized CSR `Jagged` FP32 GroupedMatMul.
    #[allow(clippy::too_many_arguments)]
    pub fn jagged_moe_f32(
        &self,
        x: &DeviceBuffer,
        offsets: &DeviceBuffer,
        w: &DeviceBuffer,
        out: &DeviceBuffer,
        d_in: u32,
        d_out: u32,
        max_tokens: u32,
        num_experts: u32,
    ) -> Result<(), RuntimeError> {
        let (mut px, mut poff, mut pw, mut po) = (
            x.as_device_ptr(),
            offsets.as_device_ptr(),
            w.as_device_ptr(),
            out.as_device_ptr(),
        );
        let (mut pdi, mut pdo) = (d_in, d_out);
        let mut params: [*mut c_void; 6] = [
            (&mut px as *mut u64).cast(),
            (&mut poff as *mut u64).cast(),
            (&mut pw as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pdi as *mut u32).cast(),
            (&mut pdo as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_jagged_moe_f32",
            (d_out.div_ceil(64), max_tokens.div_ceil(64), num_experts),
            (16, 16, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route_topk_select(
        &self,
        logits: &DeviceBuffer,
        top_exp: &DeviceBuffer,
        top_gate: &DeviceBuffer,
        num_tokens: u32,
        num_experts: u32,
        top_k: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pl, mut pe, mut pg) = (
            logits.as_device_ptr(),
            top_exp.as_device_ptr(),
            top_gate.as_device_ptr(),
        );
        let (mut pt, mut pex, mut pk) = (num_tokens, num_experts, top_k);
        let mut params: [*mut c_void; 6] = [
            (&mut pl as *mut u64).cast(),
            (&mut pe as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut pex as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_route_topk_select",
            (num_tokens.div_ceil(128), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route_csr_pack(
        &self,
        top_exp: &DeviceBuffer,
        top_gate: &DeviceBuffer,
        offsets: &DeviceBuffer,
        tok_ids: &DeviceBuffer,
        exp_ids: &DeviceBuffer,
        gates: &DeviceBuffer,
        num_tokens: u32,
        num_experts: u32,
        top_k: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pte, mut ptg, mut poff, mut ptid, mut peid, mut pg) = (
            top_exp.as_device_ptr(),
            top_gate.as_device_ptr(),
            offsets.as_device_ptr(),
            tok_ids.as_device_ptr(),
            exp_ids.as_device_ptr(),
            gates.as_device_ptr(),
        );
        let (mut pt, mut pex, mut pk) = (num_tokens, num_experts, top_k);
        let mut params: [*mut c_void; 9] = [
            (&mut pte as *mut u64).cast(),
            (&mut ptg as *mut u64).cast(),
            (&mut poff as *mut u64).cast(),
            (&mut ptid as *mut u64).cast(),
            (&mut peid as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut pt as *mut u32).cast(),
            (&mut pex as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_route_csr_pack",
            (1, 1, 1),
            (1, 1, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn jagged_gather_gen(
        &self,
        src: &DeviceBuffer,
        tok_ids: &DeviceBuffer,
        gates: &DeviceBuffer,
        dst: &DeviceBuffer,
        total_slots: u32,
        dim: u32,
        weighted: bool,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pt, mut pg, mut pd) = (
            src.as_device_ptr(),
            tok_ids.as_device_ptr(),
            gates.as_device_ptr(),
            dst.as_device_ptr(),
        );
        let (mut psl, mut pdim, mut pw) = (total_slots, dim, u32::from(weighted));
        let mut params: [*mut c_void; 7] = [
            (&mut ps as *mut u64).cast(),
            (&mut pt as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut psl as *mut u32).cast(),
            (&mut pdim as *mut u32).cast(),
            (&mut pw as *mut u32).cast(),
        ];
        let total = total_slots.saturating_mul(dim);
        self.launch(
            "strata_rt_jagged_gather_gen",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn jagged_scatter_add_gen(
        &self,
        src: &DeviceBuffer,
        tok_ids: &DeviceBuffer,
        gates: &DeviceBuffer,
        dst: &DeviceBuffer,
        total_slots: u32,
        dim: u32,
        weighted: bool,
    ) -> Result<(), RuntimeError> {
        let (mut ps, mut pt, mut pg, mut pd) = (
            src.as_device_ptr(),
            tok_ids.as_device_ptr(),
            gates.as_device_ptr(),
            dst.as_device_ptr(),
        );
        let (mut psl, mut pdim, mut pw) = (total_slots, dim, u32::from(weighted));
        let mut params: [*mut c_void; 7] = [
            (&mut ps as *mut u64).cast(),
            (&mut pt as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut pd as *mut u64).cast(),
            (&mut psl as *mut u32).cast(),
            (&mut pdim as *mut u32).cast(),
            (&mut pw as *mut u32).cast(),
        ];
        let total = total_slots.saturating_mul(dim);
        self.launch(
            "strata_rt_jagged_scatter_add_gen",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn grouped_mm_grad_w(
        &self,
        lhs: &DeviceBuffer,
        grad_out: &DeviceBuffer,
        offsets: &DeviceBuffer,
        dw: &DeviceBuffer,
        d_in: u32,
        d_out: u32,
        num_experts: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pl, mut pg, mut poff, mut pdw) = (
            lhs.as_device_ptr(),
            grad_out.as_device_ptr(),
            offsets.as_device_ptr(),
            dw.as_device_ptr(),
        );
        let (mut pdi, mut pdo) = (d_in, d_out);
        let mut params: [*mut c_void; 6] = [
            (&mut pl as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut poff as *mut u64).cast(),
            (&mut pdw as *mut u64).cast(),
            (&mut pdi as *mut u32).cast(),
            (&mut pdo as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_grouped_mm_grad_w",
            (d_out.div_ceil(16), d_in.div_ceil(16), num_experts),
            (16, 16, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route_grad_dot(
        &self,
        routed: &DeviceBuffer,
        grad_y: &DeviceBuffer,
        tok_ids: &DeviceBuffer,
        gates: &DeviceBuffer,
        slot_dg: &DeviceBuffer,
        tok_wsum: &DeviceBuffer,
        total_slots: u32,
        dim: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pr, mut pgy, mut pt, mut pg, mut psdg, mut ptw) = (
            routed.as_device_ptr(),
            grad_y.as_device_ptr(),
            tok_ids.as_device_ptr(),
            gates.as_device_ptr(),
            slot_dg.as_device_ptr(),
            tok_wsum.as_device_ptr(),
        );
        let (mut psl, mut pdim) = (total_slots, dim);
        let mut params: [*mut c_void; 8] = [
            (&mut pr as *mut u64).cast(),
            (&mut pgy as *mut u64).cast(),
            (&mut pt as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut psdg as *mut u64).cast(),
            (&mut ptw as *mut u64).cast(),
            (&mut psl as *mut u32).cast(),
            (&mut pdim as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_route_grad_dot",
            (total_slots.div_ceil(128), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route_grad_finish(
        &self,
        tok_ids: &DeviceBuffer,
        exp_ids: &DeviceBuffer,
        gates: &DeviceBuffer,
        slot_dg: &DeviceBuffer,
        tok_wsum: &DeviceBuffer,
        d_logits: &DeviceBuffer,
        total_slots: u32,
        num_experts: u32,
    ) -> Result<(), RuntimeError> {
        let (mut pt, mut pe, mut pg, mut psdg, mut ptw, mut pdl) = (
            tok_ids.as_device_ptr(),
            exp_ids.as_device_ptr(),
            gates.as_device_ptr(),
            slot_dg.as_device_ptr(),
            tok_wsum.as_device_ptr(),
            d_logits.as_device_ptr(),
        );
        let (mut psl, mut pex) = (total_slots, num_experts);
        let mut params: [*mut c_void; 8] = [
            (&mut pt as *mut u64).cast(),
            (&mut pe as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut psdg as *mut u64).cast(),
            (&mut ptw as *mut u64).cast(),
            (&mut pdl as *mut u64).cast(),
            (&mut psl as *mut u32).cast(),
            (&mut pex as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_route_grad_finish",
            (total_slots.div_ceil(128), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }
}
