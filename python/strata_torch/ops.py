"""Zero-copy CUDA kernels & PyTorch `torch.library.custom_op` bridge for Strata.

Works in two modes:
1. Standalone Python + NumPy (`ctypes` zero-copy `CUdeviceptr` helpers via `CudaBuffer`).
2. Drop-in PyTorch (`torch.library.custom_op` with `@register_fake` for `torch.compile`
   and `@register_autograd` for exact backward passes) whenever `torch` is importable.
"""

import ctypes
import math
from typing import Sequence

import numpy as np

from ._ffi import StrataLib, StrataRuntimeError, get_lib


class CudaBuffer:
    """RAII raw CUDA `CUdeviceptr` wrapper for standalone Python/NumPy zero-copy invocation."""

    def __init__(self, nbytes: int, lib: StrataLib | None = None) -> None:
        self._lib = lib or get_lib()
        ptr = ctypes.c_uint64(0)
        self._lib.check(self._lib.cdll.strata_py_alloc(max(nbytes, 1), ctypes.byref(ptr)), "alloc")
        self.ptr = int(ptr.value)
        self.nbytes = nbytes

    @classmethod
    def from_numpy(cls, arr: np.ndarray, lib: StrataLib | None = None) -> "CudaBuffer":
        contig = np.ascontiguousarray(arr)
        buf = cls(contig.nbytes, lib=lib)
        buf._lib.check(
            buf._lib.cdll.strata_py_htod_bytes(buf.ptr, contig.ctypes.data, contig.nbytes),
            "htod",
        )
        return buf

    def to_numpy(self, shape: Sequence[int], dtype: np.dtype) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        self._lib.check(
            self._lib.cdll.strata_py_dtoh_bytes(out.ctypes.data, self.ptr, out.nbytes),
            "dtoh",
        )
        return out

    def free(self) -> None:
        if self.ptr != 0:
            self._lib.cdll.strata_py_free(self.ptr)
            self.ptr = 0

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


class CompiledStrataModule:
    """Compiled & M18/M39-fused Strata `.str` module callable zero-copy on raw CUDA pointers."""

    def __init__(self, source: str, tc: bool = False, lib: StrataLib | None = None) -> None:
        self._lib = lib or get_lib()
        raw = source.encode("utf-8")
        handle = ctypes.c_uint64(0)
        if tc:
            self._lib.check(
                self._lib.cdll.strata_py_compile_str_tc(raw, len(raw), 1, ctypes.byref(handle)),
                "strata_py_compile_str_tc",
            )
        else:
            self._lib.check(
                self._lib.cdll.strata_py_compile_str(raw, len(raw), ctypes.byref(handle)),
                "strata_py_compile_str",
            )
        self.handle = int(handle.value)

    def run_f32_ptrs(
        self,
        fn_name: str,
        inputs: Sequence[tuple[int, Sequence[int]]],
        out_ptr: int,
        out_len: int,
        stream: int = 0,
    ) -> None:
        n_in = len(inputs)
        ptrs = (ctypes.c_uint64 * max(n_in, 1))(*([p for p, _ in inputs] or [0]))
        ranks = (ctypes.c_size_t * max(n_in, 1))(*([len(sh) for _, sh in inputs] or [0]))
        flat_dims: list[int] = []
        for _, sh in inputs:
            flat_dims.extend(int(d) for d in sh)
        flat_arr = (ctypes.c_size_t * max(len(flat_dims), 1))(*(flat_dims or [0]))
        self._lib.check(
            self._lib.cdll.strata_py_run_compiled_f32(
                self.handle,
                fn_name.encode("utf-8"),
                n_in,
                ptrs,
                ranks,
                flat_arr,
                out_ptr,
                out_len,
                stream,
            ),
            f"strata_py_run_compiled_f32({fn_name})",
        )

    def close(self) -> None:
        if self.handle != 0:
            self._lib.cdll.strata_py_free_module(self.handle)
            self.handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class CompiledStrataAutograd:
    """Compiled M39 `.str` symbolic autodiff (`strata-autodiff` + TC fusion + CUDA Graph) handle."""

    def __init__(
        self,
        source: str,
        fn_name: str,
        wrt_indices: Sequence[int],
        vram_cap_bytes: int = 0,
        tc: bool = True,
        use_cuda_graph: bool = True,
        lib: StrataLib | None = None,
    ) -> None:
        self._lib = lib or get_lib()
        self.fn_name = fn_name
        self.wrt_indices = [int(i) for i in wrt_indices]
        self.use_cuda_graph = bool(use_cuda_graph)
        raw = source.encode("utf-8")
        wrt_arr = (ctypes.c_size_t * max(len(self.wrt_indices), 1))(*(self.wrt_indices or [0]))
        handle = ctypes.c_uint64(0)
        self._lib.check(
            self._lib.cdll.strata_py_compile_autograd_str(
                raw,
                len(raw),
                fn_name.encode("utf-8"),
                wrt_arr,
                len(self.wrt_indices),
                int(vram_cap_bytes),
                1 if tc else 0,
                ctypes.byref(handle),
            ),
            f"strata_py_compile_autograd_str({fn_name})",
        )
        self.handle = int(handle.value)

    def run_ptrs(
        self,
        inputs: Sequence[tuple[int, Sequence[int]]],
        outputs: Sequence[tuple[int, int]],
        stream: int = 0,
        use_cuda_graph: bool | None = None,
    ) -> None:
        n_in = len(inputs)
        in_ptrs = (ctypes.c_uint64 * max(n_in, 1))(*([p for p, _ in inputs] or [0]))
        in_ranks = (ctypes.c_size_t * max(n_in, 1))(*([len(sh) for _, sh in inputs] or [0]))
        flat_dims: list[int] = []
        for _, sh in inputs:
            flat_dims.extend(int(d) for d in sh)
        flat_arr = (ctypes.c_size_t * max(len(flat_dims), 1))(*(flat_dims or [0]))
        n_out = len(outputs)
        out_ptrs = (ctypes.c_uint64 * max(n_out, 1))(*([p for p, _ in outputs] or [0]))
        out_lens = (ctypes.c_size_t * max(n_out, 1))(*([l for _, l in outputs] or [0]))
        graph_flag = 1 if (self.use_cuda_graph if use_cuda_graph is None else use_cuda_graph) else 0
        self._lib.check(
            self._lib.cdll.strata_py_run_compiled_autograd(
                self.handle,
                n_in,
                in_ptrs,
                in_ranks,
                flat_arr,
                n_out,
                out_ptrs,
                out_lens,
                graph_flag,
                stream,
            ),
            f"strata_py_run_compiled_autograd({self.fn_name})",
        )

    def run_torch(
        self,
        inputs: Sequence["torch.Tensor"],
        out_tensors: Sequence["torch.Tensor"] | None = None,
        use_cuda_graph: bool | None = None,
    ) -> tuple["torch.Tensor", list["torch.Tensor"]]:
        import torch

        contigs = [t.contiguous() if not t.is_contiguous() else t for t in inputs]
        if out_tensors is None:
            dev = contigs[0].device
            loss_out = torch.empty((1, 1), dtype=torch.float32, device=dev)
            grad_outs = [torch.empty_like(contigs[i], dtype=torch.float32) for i in self.wrt_indices]
            outs = [loss_out, *grad_outs]
        else:
            outs = list(out_tensors)
            loss_out = outs[0]
            grad_outs = outs[1:]
        in_spec = [(t.data_ptr(), tuple(t.shape)) for t in contigs]
        out_spec = [(t.data_ptr(), t.numel()) for t in outs]
        stream = int(torch.cuda.current_stream().cuda_stream)
        self.run_ptrs(in_spec, out_spec, stream=stream, use_cuda_graph=use_cuda_graph)
        return loss_out, grad_outs

    def stats(self) -> dict:
        import json

        buf = ctypes.create_string_buffer(2048)
        self._lib.check(
            self._lib.cdll.strata_py_compiled_autograd_stats_json(self.handle, buf, len(buf)),
            "strata_py_compiled_autograd_stats_json",
        )
        return json.loads(buf.value.decode("utf-8"))

    def close(self) -> None:
        if self.handle != 0:
            self._lib.cdll.strata_py_free_autograd_module(self.handle)
            self.handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def compile(source: str, tc: bool = False) -> CompiledStrataModule:
    """Compile a Strata `.str` source string into a fused GPU-executable module."""
    return CompiledStrataModule(source, tc=tc)


def compile_autograd(
    source: str,
    fn_name: str,
    wrt_indices: Sequence[int],
    vram_cap_bytes: int = 0,
    tc: bool = True,
    use_cuda_graph: bool = True,
) -> CompiledStrataAutograd:
    """Compile a `.str` loss function through `strata-autodiff` + M39 TC fusion + CUDA Graph."""
    return CompiledStrataAutograd(
        source,
        fn_name,
        wrt_indices,
        vram_cap_bytes=vram_cap_bytes,
        tc=tc,
        use_cuda_graph=use_cuda_graph,
    )


def pack_t158_ptrs(
    src_f32: int, dst_twobit_u8: int, dst_ste_f32: int, num_elems: int, stream: int = 0
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_pack_t158_twobit(src_f32, dst_twobit_u8, dst_ste_f32, num_elems, stream),
        "strata_py_pack_t158_twobit",
    )


def f32_to_half_ptrs(src_f32: int, dst_half: int, num_elems: int, stream: int = 0) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_f32_to_half(src_f32, dst_half, num_elems, stream),
        "strata_py_f32_to_half",
    )


def t158_linear_fwd_ptrs(
    x_half: int, w_twobit: int, out_f32: int, m: int, k: int, n: int, stream: int = 0
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_t158_linear_fwd(x_half, w_twobit, out_f32, m, k, n, stream),
        "strata_py_t158_linear_fwd",
    )


def t158_linear_bwd_ptrs(
    dout_f32: int,
    x_f32: int,
    wq_f32: int,
    dx_f32: int,
    dw_f32: int,
    m: int,
    k: int,
    n: int,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_t158_linear_bwd(
            dout_f32, x_f32, wq_f32, dx_f32, dw_f32, m, k, n, stream
        ),
        "strata_py_t158_linear_bwd",
    )


def jagged_t158_moe_fwd_ptrs(
    x_half: int,
    offsets_u32: int,
    w_twobit: int,
    out_f32: int,
    total_routed: int,
    d_in: int,
    d_out: int,
    max_expert_tokens: int,
    num_experts: int,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_jagged_t158_moe_fwd(
            x_half,
            offsets_u32,
            w_twobit,
            out_f32,
            total_routed,
            d_in,
            d_out,
            max_expert_tokens,
            num_experts,
            stream,
        ),
        "strata_py_jagged_t158_moe_fwd",
    )


def flash_attn_fwd_ptrs(
    q: int,
    k: int,
    v: int,
    out: int,
    lse: int,
    batch: int,
    seq: int,
    heads: int,
    hdim: int,
    scale: float,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_flash_attn_fwd(
            q, k, v, out, lse, batch, seq, heads, hdim, float(scale), stream
        ),
        "strata_py_flash_attn_fwd",
    )


def flash_attn_bwd_ptrs(
    q: int,
    k: int,
    v: int,
    out: int,
    dout: int,
    lse: int,
    dq: int,
    dk: int,
    dv: int,
    batch: int,
    seq: int,
    heads: int,
    hdim: int,
    scale: float,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_flash_attn_bwd(
            q, k, v, out, dout, lse, dq, dk, dv, batch, seq, heads, hdim, float(scale), stream
        ),
        "strata_py_flash_attn_bwd",
    )


def flash_attn_tc_fwd_ptrs(
    q_half: int,
    k_half: int,
    v_half: int,
    out_half: int,
    lse_f32: int,
    batch: int,
    seq: int,
    heads_q: int,
    heads_kv: int,
    hdim: int,
    scale: float,
    causal: bool = True,
    window: int = 0,
    layout_bthd: bool = False,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_flash_attn_tc_fwd(
            q_half,
            k_half,
            v_half,
            out_half,
            lse_f32,
            batch,
            seq,
            heads_q,
            heads_kv,
            hdim,
            float(scale),
            1 if causal else 0,
            int(window),
            1 if layout_bthd else 0,
            stream,
        ),
        "strata_py_flash_attn_tc_fwd",
    )


def flash_attn_tc_bwd_ptrs(
    q_half: int,
    k_half: int,
    v_half: int,
    out_half: int,
    dout_half: int,
    lse_f32: int,
    drow_f32: int,
    dq_f32: int,
    dk_f32: int,
    dv_f32: int,
    batch: int,
    seq: int,
    heads_q: int,
    heads_kv: int,
    hdim: int,
    scale: float,
    causal: bool = True,
    window: int = 0,
    layout_bthd: bool = False,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_flash_attn_tc_bwd(
            q_half,
            k_half,
            v_half,
            out_half,
            dout_half,
            lse_f32,
            drow_f32,
            dq_f32,
            dk_f32,
            dv_f32,
            batch,
            seq,
            heads_q,
            heads_kv,
            hdim,
            float(scale),
            1 if causal else 0,
            int(window),
            1 if layout_bthd else 0,
            stream,
        ),
        "strata_py_flash_attn_tc_bwd",
    )


def pack_bitcos_blocked_np(
    trits_i8: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Pack `[E, D_in, D_out]` int8 trits (`-1,0,+1`) into `<1.58 bpw` Tile-Blocked BitcosSparse."""
    arr = np.ascontiguousarray(trits_i8, dtype=np.int8)
    assert arr.ndim == 3, f"expected 3D [E, D_in, D_out], got {arr.shape}"
    e, d_in, d_out = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    num_tiles = e * (d_in // 32) * (d_out // 64)
    nz_masks = np.empty((num_tiles * 64,), dtype=np.uint32)
    tile_offsets = np.empty((num_tiles + 1,), dtype=np.uint32)
    max_signs = (e * d_in * d_out + 31) // 32 + 2
    sign_buf = np.empty((max_signs,), dtype=np.uint32)
    written = ctypes.c_size_t(0)
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_pack_bitcos_blocked(
            arr.ctypes.data,
            e,
            d_in,
            d_out,
            nz_masks.ctypes.data,
            tile_offsets.ctypes.data,
            sign_buf.ctypes.data,
            max_signs,
            ctypes.byref(written),
        ),
        "strata_py_pack_bitcos_blocked",
    )
    sign_words = np.ascontiguousarray(sign_buf[: int(written.value)])
    bpw = ((nz_masks.nbytes + tile_offsets.nbytes + sign_words.nbytes) * 8.0) / float(arr.size)
    return nz_masks, tile_offsets, sign_words, bpw


def jagged_bitcos_moe_fwd_ptrs(
    x_half: int,
    offsets_u32: int,
    nz_masks_u32: int,
    tile_offsets_u32: int,
    sign_words_u32: int,
    out_f32: int,
    total_routed: int,
    d_in: int,
    d_out: int,
    max_expert_tokens: int,
    num_experts: int,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_jagged_bitcos_moe_fwd(
            x_half,
            offsets_u32,
            nz_masks_u32,
            tile_offsets_u32,
            sign_words_u32,
            out_f32,
            total_routed,
            d_in,
            d_out,
            max_expert_tokens,
            num_experts,
            stream,
        ),
        "strata_py_jagged_bitcos_moe_fwd",
    )


def jagged_bitcos_moe_bwd_ptrs(
    x_f32: int,
    dy_f32: int,
    dy_half: int,
    offsets_u32: int,
    nz_masks_u32: int,
    tile_offsets_u32: int,
    sign_words_u32: int,
    dx_f32: int,
    dw_f32: int,
    total_routed: int,
    d_in: int,
    d_out: int,
    max_expert_tokens: int,
    num_experts: int,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_jagged_bitcos_moe_bwd(
            x_f32,
            dy_f32,
            dy_half,
            offsets_u32,
            nz_masks_u32,
            tile_offsets_u32,
            sign_words_u32,
            dx_f32,
            dw_f32,
            total_routed,
            d_in,
            d_out,
            max_expert_tokens,
            num_experts,
            stream,
        ),
        "strata_py_jagged_bitcos_moe_bwd",
    )


def gated_recurrence_fwd_ptrs(
    q_f32: int,
    k_f32: int,
    v_f32: int,
    g_f32: int,
    h0_f32: int,
    y_f32: int,
    h_chunks_f32: int,
    h_final_f32: int,
    batch: int,
    heads: int,
    seq: int,
    hdim: int,
    use_tc: bool = True,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_gated_recurrence_fwd(
            q_f32,
            k_f32,
            v_f32,
            g_f32,
            h0_f32,
            y_f32,
            h_chunks_f32,
            h_final_f32,
            batch,
            heads,
            seq,
            hdim,
            1 if use_tc else 0,
            stream,
        ),
        "strata_py_gated_recurrence_fwd",
    )


def gated_recurrence_bwd_ptrs(
    q_f32: int,
    k_f32: int,
    v_f32: int,
    g_f32: int,
    h_chunks_f32: int,
    dy_f32: int,
    dh_final_f32: int,
    dq_f32: int,
    dk_f32: int,
    dv_f32: int,
    dg_f32: int,
    dh0_f32: int,
    batch: int,
    heads: int,
    seq: int,
    hdim: int,
    use_tc: bool = True,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_gated_recurrence_bwd(
            q_f32,
            k_f32,
            v_f32,
            g_f32,
            h_chunks_f32,
            dy_f32,
            dh_final_f32,
            dq_f32,
            dk_f32,
            dv_f32,
            dg_f32,
            dh0_f32,
            batch,
            heads,
            seq,
            hdim,
            1 if use_tc else 0,
            stream,
        ),
        "strata_py_gated_recurrence_bwd",
    )


def jagged_t158_moe_bwd_dx_ptrs(
    dy_half: int,
    offsets_u32: int,
    w_twobit_u8: int,
    w_t_half_scratch: int,
    dx_f32: int,
    d_in: int,
    d_out: int,
    max_expert_tokens: int,
    num_experts: int,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_jagged_t158_moe_bwd_dx(
            dy_half,
            offsets_u32,
            w_twobit_u8,
            w_t_half_scratch,
            dx_f32,
            d_in,
            d_out,
            max_expert_tokens,
            num_experts,
            stream,
        ),
        "strata_py_jagged_t158_moe_bwd_dx",
    )


def chunked_ce_lse_update_ptrs(
    z_f32: int,
    targets_u32: int,
    row_max: int,
    row_sum: int,
    tgt_logit: int,
    n_tok: int,
    chunk_v: int,
    v0: int,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_chunked_ce_lse_update(
            z_f32, targets_u32, row_max, row_sum, tgt_logit, n_tok, chunk_v, v0, stream
        ),
        "strata_py_chunked_ce_lse_update",
    )


def chunked_ce_finalize_mean_ptrs(
    row_max: int,
    row_sum: int,
    tgt_logit: int,
    lse_out: int,
    loss_out: int,
    n_tok: int,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_chunked_ce_finalize_mean(
            row_max, row_sum, tgt_logit, lse_out, loss_out, n_tok, stream
        ),
        "strata_py_chunked_ce_finalize_mean",
    )


def chunked_ce_grad_half_2d_ptrs(
    z_f32: int,
    lse: int,
    targets_u32: int,
    grad_loss_ptr: int,
    dz_half_out: int,
    n_tok: int,
    chunk_v: int,
    v0: int,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_chunked_ce_grad_half_2d(
            z_f32, lse, targets_u32, grad_loss_ptr, dz_half_out, n_tok, chunk_v, v0, stream
        ),
        "strata_py_chunked_ce_grad_half_2d",
    )


def rmsnorm_fwd_ptrs(
    x: int, gamma: int, y: int, rrms: int, rows: int, dim: int, eps: float, stream: int = 0
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_rmsnorm_fwd(x, gamma, y, rrms, rows, dim, float(eps), stream),
        "strata_py_rmsnorm_fwd",
    )


def rmsnorm_bwd_ptrs(
    x: int,
    gamma: int,
    dy: int,
    rrms: int,
    dx: int,
    dgamma: int,
    rows: int,
    dim: int,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_rmsnorm_bwd(x, gamma, dy, rrms, dx, dgamma, rows, dim, stream),
        "strata_py_rmsnorm_bwd",
    )


def finalize_ternary_gammas_ptrs(param_desc: int, n_tensors: int, stream: int = 0) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_finalize_ternary_gammas(param_desc, n_tensors, stream),
        "strata_py_finalize_ternary_gammas",
    )


def gemm_tc_splitk_ptrs(
    a_half: int,
    b_half: int,
    bias_f32: int,
    res_f32: int,
    partial_f32: int,
    out_f32: int,
    m: int,
    k: int,
    n: int,
    split_k: int = 1,
    epilogue_mode: int = 0,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_gemm_tc_splitk(
            a_half,
            b_half,
            bias_f32,
            res_f32,
            partial_f32,
            out_f32,
            m,
            k,
            n,
            split_k,
            epilogue_mode,
            stream,
        ),
        "strata_py_gemm_tc_splitk",
    )


def fused_swiglu_tc_ptrs(
    x_half: int,
    w_gate_half: int,
    w_up_half: int,
    out_f32: int,
    m: int,
    k: int,
    h: int,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_fused_swiglu_tc(
            x_half, w_gate_half, w_up_half, out_f32, m, k, h, stream
        ),
        "strata_py_fused_swiglu_tc",
    )


def gemm_tc_128x128_ptrs(
    a_half: int,
    b_half: int,
    out_f32: int,
    m: int,
    k: int,
    n: int,
    apply_silu: bool = False,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_gemm_tc_128x128(
            a_half, b_half, out_f32, m, k, n, 1 if apply_silu else 0, stream
        ),
        "strata_py_gemm_tc_128x128",
    )


def grouped_mm_grad_w_tc_ptrs(
    x_half: int,
    dy_half: int,
    offsets_u32: int,
    dw_f32: int,
    total_routed: int,
    d_in: int,
    d_out: int,
    num_experts: int,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_grouped_mm_grad_w_tc(
            x_half, dy_half, offsets_u32, dw_f32, total_routed, d_in, d_out, num_experts, stream
        ),
        "strata_py_grouped_mm_grad_w_tc",
    )


def adamw_step_ptrs(
    w_f32: int,
    g_f32: int,
    m_f32: int,
    v_f32: int,
    num_elems: int,
    lr: float,
    wd: float,
    step: int,
    stream: int = 0,
) -> None:
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_adamw_step(
            w_f32, g_f32, m_f32, v_f32, num_elems, float(lr), float(wd), int(step), stream
        ),
        "strata_py_adamw_step",
    )


def hw_profile(force_reprobe: bool = False) -> dict:
    """Query live physical GPU attributes & measured HBM/L2/FP32/TC ceilings (cached per UUID)."""
    import ctypes
    import json

    lib = get_lib()
    buf = ctypes.create_string_buffer(4096)
    lib.check(
        lib.cdll.strata_py_hw_probe_json(1 if force_reprobe else 0, buf, len(buf)),
        "strata_py_hw_probe_json",
    )
    return json.loads(buf.value.decode("utf-8"))


def autotune_for_device(
    shapes: list[tuple[int, int, int]] | None = None,
    budget_ms: int = 2500,
    force: bool = False,
) -> dict:
    """Run live silicon introspection + evolutionary wave-quantized superoptimization & cache winners."""
    import ctypes
    import json

    prof = hw_profile(force_reprobe=force)
    target_shapes = shapes or [(64, 4096, 1024), (2048, 2048, 2048), (2560, 768, 3072)]
    lib = get_lib()
    results = []
    for m, k, n in target_shapes:
        buf = ctypes.create_string_buffer(4096)
        lib.check(
            lib.cdll.strata_py_superopt_tc_gemm_json(
                int(m), int(k), int(n), int(budget_ms), 1 if force else 0, buf, len(buf)
            ),
            "strata_py_superopt_tc_gemm_json",
        )
        results.append(json.loads(buf.value.decode("utf-8")))
    return {"hardware": prof, "schedules": results}


def plan_vram_dinov3(target_global_batch: int = 32, safety_fraction: float = 0.90) -> dict:
    """Auto-plan micro-batch, checkpointing, and teacher precision for DINOv3 ViT-B/16 using live VRAM."""
    import ctypes
    import json

    lib = get_lib()
    buf = ctypes.create_string_buffer(4096)
    lib.check(
        lib.cdll.strata_py_plan_vram_dinov3_json(
            int(target_global_batch), float(safety_fraction), buf, len(buf)
        ),
        "strata_py_plan_vram_dinov3_json",
    )
    return json.loads(buf.value.decode("utf-8"))


# ---------------------------------------------------------------------------
# Optional Drop-In PyTorch `torch.library.custom_op` + `@register_fake` + `@register_autograd`
# ---------------------------------------------------------------------------
TORCH_OPS_REGISTERED = False

try:
    import torch  # type: ignore[import-not-found]
except ImportError:
    torch = None  # type: ignore[assignment]


def _cur_stream(tensor: "torch.Tensor") -> int:
    return int(torch.cuda.current_stream(tensor.device).cuda_stream)


if torch is not None and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("strata::t158_linear", mutates_args=())
    def _torch_t158_linear(x: torch.Tensor, w_master: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda or not w_master.is_cuda:
            raise StrataRuntimeError("strata::t158_linear requires CUDA tensors")
        x_f32 = x.contiguous().float()
        w_f32 = w_master.contiguous().float()
        m, k = int(x_f32.shape[0]), int(x_f32.shape[1])
        n = int(w_f32.shape[1])
        stream = _cur_stream(x_f32)
        x_half = torch.empty((m, k), dtype=torch.int16, device=x_f32.device)
        w_u8 = torch.empty(((k * n + 3) // 4,), dtype=torch.uint8, device=w_f32.device)
        w_ste = torch.empty((k, n), dtype=torch.float32, device=w_f32.device)
        out = torch.empty((m, n), dtype=torch.float32, device=x_f32.device)
        f32_to_half_ptrs(x_f32.data_ptr(), x_half.data_ptr(), m * k, stream)
        pack_t158_ptrs(w_f32.data_ptr(), w_u8.data_ptr(), w_ste.data_ptr(), k * n, stream)
        t158_linear_fwd_ptrs(x_half.data_ptr(), w_u8.data_ptr(), out.data_ptr(), m, k, n, stream)
        return out

    @_torch_t158_linear.register_fake
    def _(x: torch.Tensor, w_master: torch.Tensor) -> torch.Tensor:
        return x.new_empty((x.shape[0], w_master.shape[1]), dtype=torch.float32)

    @torch.library.custom_op("strata::t158_linear_bwd", mutates_args=())
    def _torch_t158_linear_bwd(
        dout: torch.Tensor, x: torch.Tensor, w_master: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dout_c = dout.contiguous().float()
        x_c = x.contiguous().float()
        w_c = w_master.contiguous().float()
        m, k = int(x_c.shape[0]), int(x_c.shape[1])
        n = int(w_c.shape[1])
        stream = _cur_stream(x_c)
        w_u8 = torch.empty(((k * n + 3) // 4,), dtype=torch.uint8, device=w_c.device)
        w_ste = torch.empty((k, n), dtype=torch.float32, device=w_c.device)
        dx = torch.empty((m, k), dtype=torch.float32, device=x_c.device)
        dw = torch.empty((k, n), dtype=torch.float32, device=w_c.device)
        pack_t158_ptrs(w_c.data_ptr(), w_u8.data_ptr(), w_ste.data_ptr(), k * n, stream)
        t158_linear_bwd_ptrs(
            dout_c.data_ptr(),
            x_c.data_ptr(),
            w_ste.data_ptr(),
            dx.data_ptr(),
            dw.data_ptr(),
            m,
            k,
            n,
            stream,
        )
        return dx, dw

    @_torch_t158_linear_bwd.register_fake
    def _(
        dout: torch.Tensor, x: torch.Tensor, w_master: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(x, dtype=torch.float32), torch.empty_like(
            w_master, dtype=torch.float32
        )

    def _t158_setup_ctx(ctx: object, inputs: tuple, output: torch.Tensor) -> None:
        x, w_master = inputs
        ctx.save_for_backward(x, w_master)  # type: ignore[attr-defined]

    def _t158_backward(ctx: object, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, w_master = ctx.saved_tensors  # type: ignore[attr-defined]
        return torch.ops.strata.t158_linear_bwd(grad_out, x, w_master)

    _torch_t158_linear.register_autograd(_t158_backward, setup_context=_t158_setup_ctx)

    @torch.library.custom_op("strata::jagged_t158_moe", mutates_args=())
    def _torch_jagged_t158_moe(
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        w_twobit_u8: torch.Tensor,
        d_out: int,
        max_expert_tokens: int,
    ) -> torch.Tensor:
        if not x_routed.is_cuda:
            raise StrataRuntimeError("strata::jagged_t158_moe requires CUDA tensors")
        x_f32 = x_routed.contiguous().float()
        off_c = offsets_i32.contiguous().to(torch.int32)
        w_c = w_twobit_u8.contiguous().to(torch.uint8)
        total_routed, d_in = int(x_f32.shape[0]), int(x_f32.shape[1])
        num_experts = int(off_c.shape[0]) - 1
        stream = _cur_stream(x_f32)
        x_half = torch.empty((total_routed, d_in), dtype=torch.int16, device=x_f32.device)
        out = torch.empty((total_routed, d_out), dtype=torch.float32, device=x_f32.device)
        f32_to_half_ptrs(x_f32.data_ptr(), x_half.data_ptr(), total_routed * d_in, stream)
        jagged_t158_moe_fwd_ptrs(
            x_half.data_ptr(),
            off_c.data_ptr(),
            w_c.data_ptr(),
            out.data_ptr(),
            total_routed,
            d_in,
            d_out,
            max_expert_tokens,
            num_experts,
            stream,
        )
        return out

    @_torch_jagged_t158_moe.register_fake
    def _(
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        w_twobit_u8: torch.Tensor,
        d_out: int,
        max_expert_tokens: int,
    ) -> torch.Tensor:
        return x_routed.new_empty((x_routed.shape[0], d_out), dtype=torch.float32)

    @torch.library.custom_op("strata::flash_attention_fwd", mutates_args=())
    def _torch_flash_attn_fwd(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Expects FlashAttention-2 native layout [B, T, H, D].
        qc, kc, vc = q.contiguous().float(), k.contiguous().float(), v.contiguous().float()
        b, t, h, d = (int(qc.shape[0]), int(qc.shape[1]), int(qc.shape[2]), int(qc.shape[3]))
        out = torch.empty_like(qc)
        lse = torch.empty((b, h, t), dtype=torch.float32, device=qc.device)
        flash_attn_fwd_ptrs(
            qc.data_ptr(),
            kc.data_ptr(),
            vc.data_ptr(),
            out.data_ptr(),
            lse.data_ptr(),
            b,
            t,
            h,
            d,
            scale,
            _cur_stream(qc),
        )
        return out, lse

    @_torch_flash_attn_fwd.register_fake
    def _(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(q, dtype=torch.float32), q.new_empty(
            (q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32
        )

    @torch.library.custom_op("strata::flash_attention_bwd", mutates_args=())
    def _torch_flash_attn_bwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        dout: torch.Tensor,
        lse: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qc, kc, vc = q.contiguous().float(), k.contiguous().float(), v.contiguous().float()
        oc, doc, lc = out.contiguous().float(), dout.contiguous().float(), lse.contiguous().float()
        b, t, h, d = (int(qc.shape[0]), int(qc.shape[1]), int(qc.shape[2]), int(qc.shape[3]))
        dq = torch.empty_like(qc)
        dk = torch.empty_like(kc)
        dv = torch.empty_like(vc)
        flash_attn_bwd_ptrs(
            qc.data_ptr(),
            kc.data_ptr(),
            vc.data_ptr(),
            oc.data_ptr(),
            doc.data_ptr(),
            lc.data_ptr(),
            dq.data_ptr(),
            dk.data_ptr(),
            dv.data_ptr(),
            b,
            t,
            h,
            d,
            scale,
            _cur_stream(qc),
        )
        return dq, dk, dv

    @_torch_flash_attn_bwd.register_fake
    def _(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        dout: torch.Tensor,
        lse: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(q, dtype=torch.float32),
            torch.empty_like(k, dtype=torch.float32),
            torch.empty_like(v, dtype=torch.float32),
        )

    def _fa_fwd_setup_ctx(
        ctx: object, inputs: tuple, output: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        q, k, v, scale = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, out, lse)  # type: ignore[attr-defined]
        ctx.scale = scale  # type: ignore[attr-defined]

    def _fa_fwd_backward(
        ctx: object, grad_out: torch.Tensor, _grad_lse: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        q, k, v, out, lse = ctx.saved_tensors  # type: ignore[attr-defined]
        dq, dk, dv = torch.ops.strata.flash_attention_bwd(q, k, v, out, grad_out, lse, ctx.scale)  # type: ignore[attr-defined]
        return dq, dk, dv, None

    _torch_flash_attn_fwd.register_autograd(_fa_fwd_backward, setup_context=_fa_fwd_setup_ctx)

    @torch.library.custom_op("strata::flash_attention", mutates_args=())
    def _torch_flash_attn(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float = 0.0
    ) -> torch.Tensor:
        sc = scale if scale > 0.0 else 1.0 / math.sqrt(int(q.shape[-1]))
        out, _ = torch.ops.strata.flash_attention_fwd(q, k, v, sc)
        return out

    @_torch_flash_attn.register_fake
    def _(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float = 0.0
    ) -> torch.Tensor:
        return torch.empty_like(q, dtype=torch.float32)

    def _fa_setup_ctx(ctx: object, inputs: tuple, output: torch.Tensor) -> None:
        q, k, v, scale = inputs
        sc = scale if scale > 0.0 else 1.0 / math.sqrt(int(q.shape[-1]))
        _, lse = torch.ops.strata.flash_attention_fwd(q, k, v, sc)
        ctx.save_for_backward(q, k, v, output, lse)  # type: ignore[attr-defined]
        ctx.scale = sc  # type: ignore[attr-defined]

    def _fa_backward(
        ctx: object, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        q, k, v, out, lse = ctx.saved_tensors  # type: ignore[attr-defined]
        dq, dk, dv = torch.ops.strata.flash_attention_bwd(q, k, v, out, grad_out, lse, ctx.scale)  # type: ignore[attr-defined]
        return dq, dk, dv, None

    _torch_flash_attn.register_autograd(_fa_backward, setup_context=_fa_setup_ctx)

    def t158_linear(x: torch.Tensor, w_master: torch.Tensor) -> torch.Tensor:
        return torch.ops.strata.t158_linear(x, w_master)

    def jagged_t158_moe(
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        w_twobit_u8: torch.Tensor,
        d_out: int,
        max_expert_tokens: int,
    ) -> torch.Tensor:
        return torch.ops.strata.jagged_t158_moe(
            x_routed, offsets_i32, w_twobit_u8, d_out, max_expert_tokens
        )

    def flash_attention(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float = 0.0
    ) -> torch.Tensor:
        sc = scale if scale > 0.0 else 1.0 / math.sqrt(int(q.shape[-1]))
        out, _ = torch.ops.strata.flash_attention_fwd(q, k, v, sc)
        return out

    _TC_DTYPE_CACHE: dict[int, "torch.dtype"] = {}

    def _tc_half_dtype(device: "torch.device") -> "torch.dtype":
        idx = device.index or 0
        cached = _TC_DTYPE_CACHE.get(idx)
        if cached is not None:
            return cached
        major, _ = torch.cuda.get_device_capability(device)
        dt = torch.bfloat16 if major >= 8 else torch.float16
        _TC_DTYPE_CACHE[idx] = dt
        return dt

    def _ensure_tc_half(t: "torch.Tensor", hdtype: "torch.dtype") -> "torch.Tensor":
        if t.dtype == hdtype and t.is_contiguous():
            return t
        return t.contiguous().to(hdtype)

    @torch.library.custom_op("strata::flash_attention_tc_fwd", mutates_args=())
    def _torch_flash_attn_tc_fwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        causal: bool,
        window: int,
        layout_bthd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not q.is_cuda:
            raise StrataRuntimeError("strata::flash_attention_tc requires CUDA tensors")
        hdtype = _tc_half_dtype(q.device)
        qc = _ensure_tc_half(q, hdtype)
        kc = _ensure_tc_half(k, hdtype)
        vc = _ensure_tc_half(v, hdtype)
        if layout_bthd:
            b, t, hq, d = (int(qc.shape[0]), int(qc.shape[1]), int(qc.shape[2]), int(qc.shape[3]))
            hkv = int(kc.shape[2])
        else:
            b, hq, t, d = (int(qc.shape[0]), int(qc.shape[1]), int(qc.shape[2]), int(qc.shape[3]))
            hkv = int(kc.shape[1])
        out = torch.empty_like(qc)
        lse = torch.empty((b, hq, t), dtype=torch.float32, device=qc.device)
        flash_attn_tc_fwd_ptrs(
            qc.data_ptr(),
            kc.data_ptr(),
            vc.data_ptr(),
            out.data_ptr(),
            lse.data_ptr(),
            b,
            t,
            hq,
            hkv,
            d,
            scale,
            causal,
            window,
            layout_bthd,
            _cur_stream(qc),
        )
        return out, lse

    @_torch_flash_attn_tc_fwd.register_fake
    def _(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        causal: bool,
        window: int,
        layout_bthd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layout_bthd:
            b, t, hq = q.shape[0], q.shape[1], q.shape[2]
        else:
            b, hq, t = q.shape[0], q.shape[1], q.shape[2]
        return torch.empty_like(q), q.new_empty((b, hq, t), dtype=torch.float32)

    @torch.library.custom_op("strata::flash_attention_tc_bwd", mutates_args=())
    def _torch_flash_attn_tc_bwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        dout: torch.Tensor,
        lse: torch.Tensor,
        scale: float,
        causal: bool,
        window: int,
        layout_bthd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hdtype = _tc_half_dtype(q.device)
        qc = q.contiguous().to(hdtype)
        kc = k.contiguous().to(hdtype)
        vc = v.contiguous().to(hdtype)
        oc = out.contiguous().to(hdtype)
        doc = dout.contiguous().to(hdtype)
        lc = lse.contiguous().float()
        if layout_bthd:
            b, t, hq, d = (int(qc.shape[0]), int(qc.shape[1]), int(qc.shape[2]), int(qc.shape[3]))
            hkv = int(kc.shape[2])
        else:
            b, hq, t, d = (int(qc.shape[0]), int(qc.shape[1]), int(qc.shape[2]), int(qc.shape[3]))
            hkv = int(kc.shape[1])
        drow = torch.empty((b, hq, t), dtype=torch.float32, device=qc.device)
        dq = torch.empty(qc.shape, dtype=torch.float32, device=qc.device)
        dk = torch.empty(kc.shape, dtype=torch.float32, device=kc.device)
        dv = torch.empty(vc.shape, dtype=torch.float32, device=vc.device)
        flash_attn_tc_bwd_ptrs(
            qc.data_ptr(),
            kc.data_ptr(),
            vc.data_ptr(),
            oc.data_ptr(),
            doc.data_ptr(),
            lc.data_ptr(),
            drow.data_ptr(),
            dq.data_ptr(),
            dk.data_ptr(),
            dv.data_ptr(),
            b,
            t,
            hq,
            hkv,
            d,
            scale,
            causal,
            window,
            layout_bthd,
            _cur_stream(qc),
        )
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)

    @_torch_flash_attn_tc_bwd.register_fake
    def _(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        dout: torch.Tensor,
        lse: torch.Tensor,
        scale: float,
        causal: bool,
        window: int,
        layout_bthd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    def _fa_tc_setup_ctx(
        ctx: object, inputs: tuple, output: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        q, k, v, scale, causal, window, layout_bthd = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, out, lse)  # type: ignore[attr-defined]
        ctx.meta = (scale, causal, window, layout_bthd)  # type: ignore[attr-defined]

    def _fa_tc_backward(
        ctx: object, grad_out: torch.Tensor, _grad_lse: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None, None]:
        q, k, v, out, lse = ctx.saved_tensors  # type: ignore[attr-defined]
        scale, causal, window, layout_bthd = ctx.meta  # type: ignore[attr-defined]
        dq, dk, dv = torch.ops.strata.flash_attention_tc_bwd(
            q, k, v, out, grad_out, lse, scale, causal, window, layout_bthd
        )
        return dq, dk, dv, None, None, None, None

    _torch_flash_attn_tc_fwd.register_autograd(_fa_tc_backward, setup_context=_fa_tc_setup_ctx)

    class _FlashAttnBiasFn(torch.autograd.Function):
        """2D Box-Biased & Rectangular Cross-Attention FlashAttention-2 (`O(Q*M)`-free HBM, exact `dBias`)."""

        @staticmethod
        def forward(  # type: ignore[override]
            ctx,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            bias: torch.Tensor | None,
            scale: float,
            causal: bool,
            window: int,
            layout_bthd: bool,
        ) -> torch.Tensor:
            if not q.is_cuda:
                raise StrataRuntimeError("flash_attention_tc (biased) requires CUDA tensors")
            q_orig_dtype = q.dtype
            if layout_bthd:
                q_bhtd = q.transpose(1, 2).contiguous().float()
                k_bhtd = k.transpose(1, 2).contiguous().float()
                v_bhtd = v.transpose(1, 2).contiguous().float()
            else:
                q_bhtd = q.contiguous().float()
                k_bhtd = k.contiguous().float()
                v_bhtd = v.contiguous().float()
            bsz, hq, qlen, hdim = (
                int(q_bhtd.shape[0]),
                int(q_bhtd.shape[1]),
                int(q_bhtd.shape[2]),
                int(q_bhtd.shape[3]),
            )
            hkv, kvlen = int(k_bhtd.shape[1]), int(k_bhtd.shape[2])
            if hdim > 128:
                raise StrataRuntimeError(f"flash_attention_tc (biased) supports hdim <= 128, got {hdim}")

            bias_c: torch.Tensor | None = None
            bias_orig_shape: tuple[int, ...] | None = None
            bias_orig_dtype = q.dtype
            bias_sb = 0
            bias_sh = 0
            dbias_atomic = False
            if bias is not None:
                bias_orig_shape = tuple(int(d) for d in bias.shape)
                bias_orig_dtype = bias.dtype
                if bias.dtype == torch.bool:
                    bf = torch.where(bias, 0.0, -1.0e9).to(device=q.device, dtype=torch.float32)
                else:
                    bf = bias.to(device=q.device, dtype=torch.float32)
                if bf.ndim == 2:
                    bf = bf.view(1, 1, int(bf.shape[0]), int(bf.shape[1]))
                elif bf.ndim == 3:
                    bf = bf.unsqueeze(1)
                elif bf.ndim != 4:
                    raise StrataRuntimeError(
                        f"attn_bias/attn_mask must have 2, 3, or 4 dims, got {bias.shape}"
                    )
                bb, bh, bq, bkv = (int(bf.shape[0]), int(bf.shape[1]), int(bf.shape[2]), int(bf.shape[3]))
                if bq != qlen or bkv != kvlen or bb not in (1, bsz) or bh not in (1, hq):
                    raise StrataRuntimeError(
                        f"attn_bias shape {tuple(bias.shape)} incompatible with Q={q_bhtd.shape}, K={k_bhtd.shape}"
                    )
                bias_c = bf.contiguous()
                bias_sh = (qlen * kvlen) if bh == hq else 0
                bias_sb = (bh * qlen * kvlen) if bb == bsz else 0
                dbias_atomic = (bb == 1 and bsz > 1) or (bh == 1 and hq > 1)

            out = torch.empty_like(q_bhtd)
            lse = torch.empty((bsz, hq, qlen), dtype=torch.float32, device=q_bhtd.device)
            lib = get_lib()
            lib.check(
                lib.cdll.strata_py_flash_attn_bias_fwd(
                    q_bhtd.data_ptr(),
                    k_bhtd.data_ptr(),
                    v_bhtd.data_ptr(),
                    bias_c.data_ptr() if bias_c is not None else 0,
                    out.data_ptr(),
                    lse.data_ptr(),
                    bsz,
                    hq,
                    hkv,
                    qlen,
                    kvlen,
                    hdim,
                    float(scale),
                    1 if causal else 0,
                    int(window),
                    int(bias_sb),
                    int(bias_sh),
                    _cur_stream(q_bhtd),
                ),
                "strata_py_flash_attn_bias_fwd",
            )
            saved = [q_bhtd, k_bhtd, v_bhtd, out, lse]
            if bias_c is not None:
                saved.append(bias_c)
            ctx.save_for_backward(*saved)
            ctx.has_bias = bias_c is not None
            ctx.meta = (
                scale,
                causal,
                window,
                layout_bthd,
                q_orig_dtype,
                k.dtype,
                v.dtype,
                bias_orig_shape,
                bias_orig_dtype,
                bias_sb,
                bias_sh,
                dbias_atomic,
            )
            res = out.transpose(1, 2).contiguous() if layout_bthd else out
            return res if res.dtype == q_orig_dtype else res.to(q_orig_dtype)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
            saved = ctx.saved_tensors
            q_bhtd, k_bhtd, v_bhtd, out, lse = saved[:5]
            bias_c = saved[5] if ctx.has_bias else None
            (
                scale,
                causal,
                window,
                layout_bthd,
                q_dt,
                k_dt,
                v_dt,
                bias_orig_shape,
                bias_orig_dtype,
                bias_sb,
                bias_sh,
                dbias_atomic,
            ) = ctx.meta
            dout = (
                grad_out.transpose(1, 2).contiguous().float()
                if layout_bthd
                else grad_out.contiguous().float()
            )
            bsz, hq, qlen, hdim = (
                int(q_bhtd.shape[0]),
                int(q_bhtd.shape[1]),
                int(q_bhtd.shape[2]),
                int(q_bhtd.shape[3]),
            )
            hkv, kvlen = int(k_bhtd.shape[1]), int(k_bhtd.shape[2])
            dq = torch.empty_like(q_bhtd)
            dk = torch.empty_like(k_bhtd)
            dv = torch.empty_like(v_bhtd)
            need_dbias = bias_c is not None and ctx.needs_input_grad[3]
            dbias = torch.zeros_like(bias_c) if need_dbias else None
            lib = get_lib()
            lib.check(
                lib.cdll.strata_py_flash_attn_bias_bwd(
                    q_bhtd.data_ptr(),
                    k_bhtd.data_ptr(),
                    v_bhtd.data_ptr(),
                    bias_c.data_ptr() if bias_c is not None else 0,
                    out.data_ptr(),
                    dout.data_ptr(),
                    lse.data_ptr(),
                    dq.data_ptr(),
                    dk.data_ptr(),
                    dv.data_ptr(),
                    dbias.data_ptr() if dbias is not None else 0,
                    bsz,
                    hq,
                    hkv,
                    qlen,
                    kvlen,
                    hdim,
                    float(scale),
                    1 if causal else 0,
                    int(window),
                    int(bias_sb),
                    int(bias_sh),
                    1 if dbias_atomic else 0,
                    _cur_stream(q_bhtd),
                ),
                "strata_py_flash_attn_bias_bwd",
            )
            if layout_bthd:
                dq = dq.transpose(1, 2).contiguous()
                dk = dk.transpose(1, 2).contiguous()
                dv = dv.transpose(1, 2).contiguous()
            db_ret = None
            if dbias is not None and bias_orig_shape is not None:
                db_ret = dbias.view(bias_orig_shape).to(bias_orig_dtype)
            return (
                dq.to(q_dt),
                dk.to(k_dt),
                dv.to(v_dt),
                db_ret,
                None,
                None,
                None,
                None,
            )

    def flash_attention_tc(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float = 0.0,
        causal: bool = True,
        window: int = 0,
        layout_bthd: bool = False,
        attn_bias: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """FlashAttention-2/4 with optional 2D broadcastable float bias / mask & rectangular `Q != M`.

        Supports vision/DETR 2D spatial biases (`attn_mask = -gamma * dist2` of shape `[B, H, Q, M]`,
        `[B, 1, Q, M]`, `[1, H, Q, M]`, `[1, 1, Q, M]`, or `[Q, M]`) with exact `dQ`/`dK`/`dV`/`dBias`.
        """
        sc = scale if scale > 0.0 else 1.0 / math.sqrt(int(q.shape[-1]))
        eff_bias = attn_bias if attn_bias is not None else attn_mask
        qlen = int(q.shape[1] if layout_bthd else q.shape[2])
        kvlen = int(k.shape[1] if layout_bthd else k.shape[2])
        hdim = int(q.shape[-1])
        if eff_bias is not None or qlen != kvlen or hdim not in (64, 80, 96, 128):
            return _FlashAttnBiasFn.apply(
                q, k, v, eff_bias, sc, bool(causal), int(window), bool(layout_bthd)
            )
        out, _ = torch.ops.strata.flash_attention_tc_fwd(
            q, k, v, sc, causal, window, layout_bthd
        )
        return out

    # ---- M28: Sub-1.58-Bit BitcosSparse Jagged TC MoE ----
    @torch.library.custom_op("strata::jagged_bitcos_moe", mutates_args=())
    def _torch_jagged_bitcos_moe(
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        nz_masks_i32: torch.Tensor,
        tile_offsets_i32: torch.Tensor,
        sign_words_i32: torch.Tensor,
        d_out: int,
        max_expert_tokens: int,
    ) -> torch.Tensor:
        if not x_routed.is_cuda:
            raise StrataRuntimeError("strata::jagged_bitcos_moe requires CUDA tensors")
        hdtype = _tc_half_dtype(x_routed.device)
        xh = _ensure_tc_half(x_routed, hdtype)
        off_c = offsets_i32.contiguous()
        nz_c = nz_masks_i32.contiguous()
        to_c = tile_offsets_i32.contiguous()
        sg_c = sign_words_i32.contiguous()
        total_routed, d_in = int(xh.shape[0]), int(xh.shape[1])
        num_experts = int(off_c.shape[0]) - 1
        out = torch.empty((total_routed, d_out), dtype=torch.float32, device=xh.device)
        jagged_bitcos_moe_fwd_ptrs(
            xh.data_ptr(),
            off_c.data_ptr(),
            nz_c.data_ptr(),
            to_c.data_ptr(),
            sg_c.data_ptr(),
            out.data_ptr(),
            total_routed,
            d_in,
            d_out,
            max_expert_tokens,
            num_experts,
            _cur_stream(xh),
        )
        return out

    @_torch_jagged_bitcos_moe.register_fake
    def _(
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        nz_masks_i32: torch.Tensor,
        tile_offsets_i32: torch.Tensor,
        sign_words_i32: torch.Tensor,
        d_out: int,
        max_expert_tokens: int,
    ) -> torch.Tensor:
        return x_routed.new_empty((x_routed.shape[0], d_out), dtype=torch.float32)

    @torch.library.custom_op("strata::jagged_bitcos_moe_bwd", mutates_args=())
    def _torch_jagged_bitcos_moe_bwd(
        dy: torch.Tensor,
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        nz_masks_i32: torch.Tensor,
        tile_offsets_i32: torch.Tensor,
        sign_words_i32: torch.Tensor,
        max_expert_tokens: int,
        compute_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hdtype = _tc_half_dtype(dy.device)
        dy_h = _ensure_tc_half(dy, hdtype)
        x_h = _ensure_tc_half(x_routed, hdtype)
        off_c = offsets_i32.contiguous()
        nz_c = nz_masks_i32.contiguous()
        to_c = tile_offsets_i32.contiguous()
        sg_c = sign_words_i32.contiguous()
        total_routed, d_in = int(x_h.shape[0]), int(x_h.shape[1])
        d_out = int(dy_h.shape[1])
        num_experts = int(off_c.shape[0]) - 1
        stream = _cur_stream(dy_h)
        dx = torch.empty((total_routed, d_in), dtype=torch.float32, device=dy.device)
        jagged_bitcos_moe_bwd_ptrs(
            0,
            0,
            dy_h.data_ptr(),
            off_c.data_ptr(),
            nz_c.data_ptr(),
            to_c.data_ptr(),
            sg_c.data_ptr(),
            dx.data_ptr(),
            0,
            total_routed,
            d_in,
            d_out,
            max_expert_tokens,
            num_experts,
            stream,
        )
        if compute_dw:
            dw = torch.empty((num_experts, d_in, d_out), dtype=torch.float32, device=dy.device)
            grouped_mm_grad_w_tc_ptrs(
                x_h.data_ptr(),
                dy_h.data_ptr(),
                off_c.data_ptr(),
                dw.data_ptr(),
                total_routed,
                d_in,
                d_out,
                num_experts,
                stream,
            )
        else:
            dw = torch.empty((0,), dtype=torch.float32, device=dy.device)
        return dx.to(x_routed.dtype), dw

    @_torch_jagged_bitcos_moe_bwd.register_fake
    def _(
        dy: torch.Tensor,
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        nz_masks_i32: torch.Tensor,
        tile_offsets_i32: torch.Tensor,
        sign_words_i32: torch.Tensor,
        max_expert_tokens: int,
        compute_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_experts = offsets_i32.shape[0] - 1
        dw = (
            dy.new_empty((num_experts, x_routed.shape[1], dy.shape[1]), dtype=torch.float32)
            if compute_dw
            else dy.new_empty((0,), dtype=torch.float32)
        )
        return torch.empty_like(x_routed), dw

    def _bitcos_setup_ctx(ctx: object, inputs: tuple, output: torch.Tensor) -> None:
        _ = output
        x_routed, off, nz, to, sg, _d_out, max_tok = inputs
        ctx.save_for_backward(x_routed, off, nz, to, sg)  # type: ignore[attr-defined]
        ctx.max_tok = max_tok  # type: ignore[attr-defined]

    def _bitcos_backward(
        ctx: object, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None, None, None]:
        x_routed, off, nz, to, sg = ctx.saved_tensors  # type: ignore[attr-defined]
        dx, _ = torch.ops.strata.jagged_bitcos_moe_bwd(
            grad_out, x_routed, off, nz, to, sg, ctx.max_tok, False  # type: ignore[attr-defined]
        )
        return dx, None, None, None, None, None, None

    _torch_jagged_bitcos_moe.register_autograd(_bitcos_backward, setup_context=_bitcos_setup_ctx)

    def jagged_bitcos_moe(
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        nz_masks_i32: torch.Tensor,
        tile_offsets_i32: torch.Tensor,
        sign_words_i32: torch.Tensor,
        d_out: int,
        max_expert_tokens: int,
    ) -> torch.Tensor:
        return torch.ops.strata.jagged_bitcos_moe(
            x_routed, offsets_i32, nz_masks_i32, tile_offsets_i32, sign_words_i32, d_out, max_expert_tokens
        )

    @torch.library.custom_op("strata::jagged_bitcos_moe_ste", mutates_args=())
    def _torch_jagged_bitcos_moe_ste(
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        nz_masks_i32: torch.Tensor,
        tile_offsets_i32: torch.Tensor,
        sign_words_i32: torch.Tensor,
        w_master: torch.Tensor,
        max_expert_tokens: int,
    ) -> torch.Tensor:
        return torch.ops.strata.jagged_bitcos_moe(
            x_routed,
            offsets_i32,
            nz_masks_i32,
            tile_offsets_i32,
            sign_words_i32,
            int(w_master.shape[2]),
            max_expert_tokens,
        )

    @_torch_jagged_bitcos_moe_ste.register_fake
    def _(
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        nz_masks_i32: torch.Tensor,
        tile_offsets_i32: torch.Tensor,
        sign_words_i32: torch.Tensor,
        w_master: torch.Tensor,
        max_expert_tokens: int,
    ) -> torch.Tensor:
        return x_routed.new_empty((x_routed.shape[0], w_master.shape[2]), dtype=torch.float32)

    def _bitcos_ste_setup_ctx(ctx: object, inputs: tuple, output: torch.Tensor) -> None:
        _ = output
        x_routed, off, nz, to, sg, w_master, max_tok = inputs
        ctx.save_for_backward(x_routed, off, nz, to, sg)  # type: ignore[attr-defined]
        ctx.max_tok = max_tok  # type: ignore[attr-defined]
        ctx.need_dw = bool(w_master.requires_grad)  # type: ignore[attr-defined]
        ctx.w_dtype = w_master.dtype  # type: ignore[attr-defined]

    def _bitcos_ste_backward(
        ctx: object, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None, torch.Tensor | None, None]:
        x_routed, off, nz, to, sg = ctx.saved_tensors  # type: ignore[attr-defined]
        dx, dw = torch.ops.strata.jagged_bitcos_moe_bwd(
            grad_out, x_routed, off, nz, to, sg, ctx.max_tok, ctx.need_dw  # type: ignore[attr-defined]
        )
        dw_ret = dw.to(ctx.w_dtype) if ctx.need_dw else None  # type: ignore[attr-defined]
        return dx, None, None, None, None, dw_ret, None

    _torch_jagged_bitcos_moe_ste.register_autograd(
        _bitcos_ste_backward, setup_context=_bitcos_ste_setup_ctx
    )

    def jagged_bitcos_moe_ste(
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        nz_masks_i32: torch.Tensor,
        tile_offsets_i32: torch.Tensor,
        sign_words_i32: torch.Tensor,
        w_master: torch.Tensor,
        max_expert_tokens: int,
    ) -> torch.Tensor:
        return torch.ops.strata.jagged_bitcos_moe_ste(
            x_routed,
            offsets_i32,
            nz_masks_i32,
            tile_offsets_i32,
            sign_words_i32,
            w_master,
            max_expert_tokens,
        )

    # ---- M28: Fused SRAM Chunked Gated Linear Recurrence ----
    @torch.library.custom_op("strata::gated_recurrence_fwd", mutates_args=())
    def _torch_gated_rec_fwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        h0: torch.Tensor,
        use_tc: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not q.is_cuda:
            raise StrataRuntimeError("strata::gated_recurrence requires CUDA tensors")
        qc = q.contiguous().float()
        kc = k.contiguous().float()
        vc = v.contiguous().float()
        gc = g.contiguous().float()
        h0c = h0.contiguous().float()
        b, h, t, d = int(qc.shape[0]), int(qc.shape[1]), int(qc.shape[2]), int(qc.shape[3])
        chunks = (t + 31) // 32
        y = torch.empty((b, h, t, d), dtype=torch.float32, device=qc.device)
        h_chunks = torch.empty((b, h, chunks, d, d), dtype=torch.float32, device=qc.device)
        h_final = torch.empty((b, h, d, d), dtype=torch.float32, device=qc.device)
        gated_recurrence_fwd_ptrs(
            qc.data_ptr(),
            kc.data_ptr(),
            vc.data_ptr(),
            gc.data_ptr(),
            h0c.data_ptr() if h0c.numel() > 0 else 0,
            y.data_ptr(),
            h_chunks.data_ptr(),
            h_final.data_ptr(),
            b,
            h,
            t,
            d,
            use_tc,
            _cur_stream(qc),
        )
        return y, h_chunks, h_final

    @_torch_gated_rec_fwd.register_fake
    def _(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        h0: torch.Tensor,
        use_tc: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, h, t, d = q.shape[0], q.shape[1], q.shape[2], q.shape[3]
        chunks = (t + 31) // 32
        return (
            q.new_empty((b, h, t, d), dtype=torch.float32),
            q.new_empty((b, h, chunks, d, d), dtype=torch.float32),
            q.new_empty((b, h, d, d), dtype=torch.float32),
        )

    @torch.library.custom_op("strata::gated_recurrence_bwd", mutates_args=())
    def _torch_gated_rec_bwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        h_chunks: torch.Tensor,
        dy: torch.Tensor,
        dh_final: torch.Tensor,
        use_tc: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        qc = q.contiguous().float()
        kc = k.contiguous().float()
        vc = v.contiguous().float()
        gc = g.contiguous().float()
        hc = h_chunks.contiguous().float()
        dyc = dy.contiguous().float()
        dhfc = dh_final.contiguous().float()
        b, h, t, d = int(qc.shape[0]), int(qc.shape[1]), int(qc.shape[2]), int(qc.shape[3])
        dq = torch.empty((b, h, t, d), dtype=torch.float32, device=qc.device)
        dk = torch.empty((b, h, t, d), dtype=torch.float32, device=qc.device)
        dv = torch.empty((b, h, t, d), dtype=torch.float32, device=qc.device)
        dg = torch.empty((b, h, t), dtype=torch.float32, device=qc.device)
        dh0 = torch.empty((b, h, d, d), dtype=torch.float32, device=qc.device)
        gated_recurrence_bwd_ptrs(
            qc.data_ptr(),
            kc.data_ptr(),
            vc.data_ptr(),
            gc.data_ptr(),
            hc.data_ptr(),
            dyc.data_ptr(),
            dhfc.data_ptr() if dhfc.numel() > 0 else 0,
            dq.data_ptr(),
            dk.data_ptr(),
            dv.data_ptr(),
            dg.data_ptr(),
            dh0.data_ptr(),
            b,
            h,
            t,
            d,
            bool(use_tc),
            _cur_stream(qc),
        )
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dg.to(g.dtype), dh0.to(q.dtype)

    @_torch_gated_rec_bwd.register_fake
    def _(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        h_chunks: torch.Tensor,
        dy: torch.Tensor,
        dh_final: torch.Tensor,
        use_tc: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, h, _t, d = q.shape[0], q.shape[1], q.shape[2], q.shape[3]
        return (
            torch.empty_like(q),
            torch.empty_like(k),
            torch.empty_like(v),
            torch.empty_like(g),
            q.new_empty((b, h, d, d)),
        )

    def _gr_setup_ctx(
        ctx: object, inputs: tuple, output: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> None:
        q, k, v, g, h0, use_tc = inputs
        _y, h_chunks, _h_final = output
        ctx.save_for_backward(q, k, v, g, h_chunks)  # type: ignore[attr-defined]
        ctx.has_h0 = h0.numel() > 0  # type: ignore[attr-defined]
        ctx.use_tc = bool(use_tc)  # type: ignore[attr-defined]

    def _gr_backward(
        ctx: object,
        grad_y: torch.Tensor,
        _grad_h_chunks: torch.Tensor | None,
        grad_h_final: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, None]:
        q, k, v, g, h_chunks = ctx.saved_tensors  # type: ignore[attr-defined]
        dhf = (
            grad_h_final
            if grad_h_final is not None
            else torch.empty((0,), dtype=torch.float32, device=q.device)
        )
        dq, dk, dv, dg, dh0 = torch.ops.strata.gated_recurrence_bwd(
            q, k, v, g, h_chunks, grad_y, dhf, ctx.use_tc  # type: ignore[attr-defined]
        )
        return dq, dk, dv, dg, (dh0 if ctx.has_h0 else None), None  # type: ignore[attr-defined]

    _torch_gated_rec_fwd.register_autograd(_gr_backward, setup_context=_gr_setup_ctx)

    def gated_recurrence(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        h0: torch.Tensor | None = None,
        use_tc: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h0_t = h0 if h0 is not None else torch.empty((0,), dtype=q.dtype, device=q.device)
        y, _hc, h_final = torch.ops.strata.gated_recurrence_fwd(q, k, v, g, h0_t, use_tc)
        return y.to(q.dtype), h_final.to(q.dtype)

    @torch.library.custom_op("strata::fused_swiglu", mutates_args=())
    def _torch_fused_swiglu(
        x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor
    ) -> torch.Tensor:
        if not x.is_cuda:
            raise StrataRuntimeError("strata::fused_swiglu requires CUDA tensors")
        hdtype = _tc_half_dtype(x.device)
        xh = _ensure_tc_half(x, hdtype)
        wgh = _ensure_tc_half(w_gate, hdtype)
        wuh = _ensure_tc_half(w_up, hdtype)
        m, k = int(xh.shape[0]), int(xh.shape[1])
        h = int(wgh.shape[1])
        out = torch.empty((m, h), dtype=torch.float32, device=xh.device)
        fused_swiglu_tc_ptrs(
            xh.data_ptr(), wgh.data_ptr(), wuh.data_ptr(), out.data_ptr(), m, k, h, _cur_stream(xh)
        )
        return out.to(x.dtype)

    @_torch_fused_swiglu.register_fake
    def _(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
        return x.new_empty((x.shape[0], w_gate.shape[1]))

    def _swiglu_setup_ctx(ctx: object, inputs: tuple, output: torch.Tensor) -> None:
        _ = output
        x, w_gate, w_up = inputs
        ctx.save_for_backward(x, w_gate, w_up)  # type: ignore[attr-defined]

    def _swiglu_backward(
        ctx: object, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, w_gate, w_up = ctx.saved_tensors  # type: ignore[attr-defined]
        xf, wgf, wuf, dy = x.float(), w_gate.float(), w_up.float(), grad_out.float()
        g = xf @ wgf
        u = xf @ wuf
        sig = torch.sigmoid(g)
        silu_g = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))
        du = dy * silu_g
        dg = dy * u * dsilu
        dx = dg @ wgf.t() + du @ wuf.t()
        dwg = xf.t() @ dg
        dwu = xf.t() @ du
        return dx.to(x.dtype), dwg.to(w_gate.dtype), dwu.to(w_up.dtype)

    _torch_fused_swiglu.register_autograd(_swiglu_backward, setup_context=_swiglu_setup_ctx)

    def fused_swiglu(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
        return torch.ops.strata.fused_swiglu(x, w_gate, w_up)

    # ---- M30: Cached-Weight Ternary Linear & TwoBitFast Jagged MoE STE ----
    @torch.library.custom_op("strata::t158_linear_cached", mutates_args=())
    def _torch_t158_linear_cached(
        x: torch.Tensor,
        w_master: torch.Tensor,
        w_twobit_u8: torch.Tensor,
        w_ste_half: torch.Tensor,
    ) -> torch.Tensor:
        if not x.is_cuda:
            raise StrataRuntimeError("strata::t158_linear_cached requires CUDA tensors")
        hdtype = _tc_half_dtype(x.device)
        xh = _ensure_tc_half(x, hdtype)
        m, k = int(xh.shape[0]), int(xh.shape[1])
        n = int(w_master.shape[1])
        out = torch.empty((m, n), dtype=torch.float32, device=xh.device)
        t158_linear_fwd_ptrs(
            xh.data_ptr(), w_twobit_u8.data_ptr(), out.data_ptr(), m, k, n, _cur_stream(xh)
        )
        return out.to(x.dtype)

    @_torch_t158_linear_cached.register_fake
    def _(
        x: torch.Tensor,
        w_master: torch.Tensor,
        w_twobit_u8: torch.Tensor,
        w_ste_half: torch.Tensor,
    ) -> torch.Tensor:
        return x.new_empty((x.shape[0], w_master.shape[1]))

    def _t158_cached_setup_ctx(ctx: object, inputs: tuple, output: torch.Tensor) -> None:
        _ = output
        x, w_master, _w_u8, w_ste_half = inputs
        ctx.save_for_backward(x, w_ste_half)  # type: ignore[attr-defined]
        ctx.need_dw = bool(w_master.requires_grad)  # type: ignore[attr-defined]
        ctx.w_dtype = w_master.dtype  # type: ignore[attr-defined]

    def _t158_cached_backward(
        ctx: object, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, None, None]:
        x, w_ste_half = ctx.saved_tensors  # type: ignore[attr-defined]
        hdtype = _tc_half_dtype(grad_out.device)
        dy_h = _ensure_tc_half(grad_out, hdtype)
        # Tensor Core STE backward: dX = dY @ W_ste^T, dW_master = X^T @ dY
        dx = torch.matmul(dy_h, w_ste_half.t()).to(x.dtype)
        dw = None
        if ctx.need_dw:  # type: ignore[attr-defined]
            x_h = _ensure_tc_half(x, hdtype)
            dw = torch.matmul(x_h.t(), dy_h).to(ctx.w_dtype)  # type: ignore[attr-defined]
        return dx, dw, None, None

    _torch_t158_linear_cached.register_autograd(
        _t158_cached_backward, setup_context=_t158_cached_setup_ctx
    )

    def t158_linear_cached(
        x: torch.Tensor,
        w_master: torch.Tensor,
        w_twobit_u8: torch.Tensor,
        w_ste_half: torch.Tensor,
    ) -> torch.Tensor:
        return torch.ops.strata.t158_linear_cached(x, w_master, w_twobit_u8, w_ste_half)

    @torch.library.custom_op("strata::jagged_t158_moe_ste", mutates_args=())
    def _torch_jagged_t158_moe_ste(
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        w_twobit_u8: torch.Tensor,
        w_master: torch.Tensor,
        w_ste_half: torch.Tensor,
        max_expert_tokens: int,
    ) -> torch.Tensor:
        if not x_routed.is_cuda:
            raise StrataRuntimeError("strata::jagged_t158_moe_ste requires CUDA tensors")
        hdtype = _tc_half_dtype(x_routed.device)
        xh = _ensure_tc_half(x_routed, hdtype)
        off_c = offsets_i32.contiguous()
        w_c = w_twobit_u8.contiguous()
        total_routed, d_in = int(xh.shape[0]), int(xh.shape[1])
        d_out = int(w_master.shape[2])
        num_experts = int(off_c.shape[0]) - 1
        out = torch.empty((total_routed, d_out), dtype=torch.float32, device=xh.device)
        jagged_t158_moe_fwd_ptrs(
            xh.data_ptr(),
            off_c.data_ptr(),
            w_c.data_ptr(),
            out.data_ptr(),
            total_routed,
            d_in,
            d_out,
            max_expert_tokens,
            num_experts,
            _cur_stream(xh),
        )
        return out

    @_torch_jagged_t158_moe_ste.register_fake
    def _(
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        w_twobit_u8: torch.Tensor,
        w_master: torch.Tensor,
        w_ste_half: torch.Tensor,
        max_expert_tokens: int,
    ) -> torch.Tensor:
        return x_routed.new_empty((x_routed.shape[0], w_master.shape[2]), dtype=torch.float32)

    _MOE_WT_SCRATCH: dict[tuple[int, int, int, int], "torch.Tensor"] = {}

    def _jt158_ste_setup_ctx(ctx: object, inputs: tuple, output: torch.Tensor) -> None:
        _ = output
        x_routed, off, w_u8, w_master, w_ste_half, max_tok = inputs
        ctx.save_for_backward(x_routed, off, w_u8, w_ste_half)  # type: ignore[attr-defined]
        ctx.max_tok = max_tok  # type: ignore[attr-defined]
        ctx.need_dw = bool(w_master.requires_grad)  # type: ignore[attr-defined]
        ctx.w_dtype = w_master.dtype  # type: ignore[attr-defined]

    def _jt158_ste_backward(
        ctx: object, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, torch.Tensor | None, None, None]:
        x_routed, off, w_u8, w_ste_half = ctx.saved_tensors  # type: ignore[attr-defined]
        hdtype = _tc_half_dtype(grad_out.device)
        # Exact power-of-2 loss-scale shift on FP16 (`sm_75`) keeps small `grad_out * gamma`
        # (often `~1e-6`) safely inside full-precision FP16 normal range with ZERO host sync!
        g_boost = 16.0 if hdtype == torch.float16 else 1.0
        inv_boost = 1.0 / g_boost
        dy_h = (
            (grad_out.contiguous().float() * g_boost).to(hdtype)
            if g_boost != 1.0
            else _ensure_tc_half(grad_out, hdtype)
        )
        x_h = _ensure_tc_half(x_routed, hdtype)
        off_c = off.contiguous()
        total_routed, d_in = int(x_h.shape[0]), int(x_h.shape[1])
        d_out = int(dy_h.shape[1])
        num_experts = int(off_c.shape[0]) - 1
        stream = _cur_stream(dy_h)
        # dW via Strata's 0-spill Tensor Core grouped_mm_grad_w_tc kernel (single launch, 0 sync!)
        dw_ret = None
        if ctx.need_dw:  # type: ignore[attr-defined]
            dw = torch.empty((num_experts, d_in, d_out), dtype=torch.float32, device=dy_h.device)
            grouped_mm_grad_w_tc_ptrs(
                x_h.data_ptr(),
                dy_h.data_ptr(),
                off_c.data_ptr(),
                dw.data_ptr(),
                total_routed,
                d_in,
                d_out,
                num_experts,
                stream,
            )
            if g_boost != 1.0:
                dw.mul_(inv_boost)
            dw_ret = dw.to(ctx.w_dtype)  # type: ignore[attr-defined]
        # M41 Zero-Sync 3D-Grid Tensor Core dX: unpacks 2-bit w_u8 into shared scratch + 1 launch!
        if (d_in % 32 == 0) and (d_out % 32 == 0) and w_u8.numel() > 0:
            key = (dy_h.device.index or 0, num_experts, d_out, d_in)
            wt_scratch = _MOE_WT_SCRATCH.get(key)
            if wt_scratch is None or wt_scratch.dtype != hdtype:
                wt_scratch = torch.empty(
                    (num_experts, d_out, d_in), dtype=hdtype, device=dy_h.device
                )
                _MOE_WT_SCRATCH[key] = wt_scratch
            dx_f32 = torch.empty((total_routed, d_in), dtype=torch.float32, device=dy_h.device)
            jagged_t158_moe_bwd_dx_ptrs(
                dy_h.data_ptr(),
                off_c.data_ptr(),
                w_u8.contiguous().data_ptr(),
                wt_scratch.data_ptr(),
                dx_f32.data_ptr(),
                d_in,
                d_out,
                int(ctx.max_tok),  # type: ignore[attr-defined]
                num_experts,
                stream,
            )
            if g_boost != 1.0:
                dx_f32.mul_(inv_boost)
            return dx_f32.to(x_routed.dtype), None, None, dw_ret, None, None
        # Fallback for unaligned small shapes
        dx = torch.empty((total_routed, d_in), dtype=hdtype, device=dy_h.device)
        off_cpu = off_c.cpu().tolist()
        for e in range(num_experts):
            s, end = int(off_cpu[e]), int(off_cpu[e + 1])
            if end > s:
                torch.matmul(dy_h[s:end], w_ste_half[e].t(), out=dx[s:end])
        dx_out = dx.float().mul_(inv_boost) if g_boost != 1.0 else dx
        return dx_out.to(x_routed.dtype), None, None, dw_ret, None, None

    _torch_jagged_t158_moe_ste.register_autograd(
        _jt158_ste_backward, setup_context=_jt158_ste_setup_ctx
    )

    def jagged_t158_moe_ste(
        x_routed: torch.Tensor,
        offsets_i32: torch.Tensor,
        w_twobit_u8: torch.Tensor,
        w_master: torch.Tensor,
        w_ste_half: torch.Tensor,
        max_expert_tokens: int,
    ) -> torch.Tensor:
        return torch.ops.strata.jagged_t158_moe_ste(
            x_routed, offsets_i32, w_twobit_u8, w_master, w_ste_half, max_expert_tokens
        )

    # ---- M30: Chunked Linear Cross-Entropy (NEVER materializes [N, V] logits!) ----
    @torch.library.custom_op("strata::chunked_cross_entropy_fwd", mutates_args=())
    def _torch_chunked_ce_fwd(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_2d = hidden.reshape(-1, hidden.shape[-1])
        t_1d = targets.reshape(-1).long()
        n_tok = int(h_2d.shape[0])
        vocab = int(weight.shape[0])
        c = max(1, int(chunk_size))
        row_max = torch.full((n_tok,), -1e30, dtype=torch.float32, device=h_2d.device)
        row_sum = torch.zeros((n_tok,), dtype=torch.float32, device=h_2d.device)
        tgt_logit = torch.zeros((n_tok,), dtype=torch.float32, device=h_2d.device)
        for v0 in range(0, vocab, c):
            v1 = min(vocab, v0 + c)
            z = torch.nn.functional.linear(h_2d, weight[v0:v1]).float()
            cm = z.max(dim=-1).values
            new_max = torch.maximum(row_max, cm)
            row_sum = row_sum * torch.exp(row_max - new_max) + torch.exp(z - new_max.unsqueeze(-1)).sum(dim=-1)
            row_max = new_max
            mask = (t_1d >= v0) & (t_1d < v1)
            if mask.any():
                idx = (t_1d[mask] - v0).unsqueeze(-1)
                tgt_logit[mask] = z[mask].gather(-1, idx).squeeze(-1)
        lse = row_max + torch.log(row_sum)
        loss = (lse - tgt_logit).mean()
        return loss, lse

    @_torch_chunked_ce_fwd.register_fake
    def _(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tok = hidden.numel() // hidden.shape[-1]
        return hidden.new_empty((), dtype=torch.float32), hidden.new_empty((n_tok,), dtype=torch.float32)

    @torch.library.custom_op("strata::chunked_cross_entropy_bwd", mutates_args=())
    def _torch_chunked_ce_bwd(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        lse: torch.Tensor,
        grad_loss: torch.Tensor,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = hidden.shape
        h_2d = hidden.reshape(-1, hidden.shape[-1])
        t_1d = targets.reshape(-1).long()
        n_tok, d_model = int(h_2d.shape[0]), int(h_2d.shape[1])
        vocab = int(weight.shape[0])
        c = max(1, int(chunk_size))
        scale = grad_loss.float() / float(max(n_tok, 1))
        dh = torch.zeros((n_tok, d_model), dtype=torch.float32, device=h_2d.device)
        dw = torch.empty((vocab, d_model), dtype=weight.dtype, device=weight.device)
        row_arange = torch.arange(n_tok, device=h_2d.device)
        for v0 in range(0, vocab, c):
            v1 = min(vocab, v0 + c)
            w_c = weight[v0:v1]
            z = torch.nn.functional.linear(h_2d, w_c).float()
            dz = torch.exp(z - lse.unsqueeze(-1))
            mask = (t_1d >= v0) & (t_1d < v1)
            if mask.any():
                dz[row_arange[mask], t_1d[mask] - v0] -= 1.0
            dz.mul_(scale)
            dz_cast = dz.to(h_2d.dtype)
            dh.add_(torch.matmul(dz_cast, w_c).float())
            dw[v0:v1] = torch.matmul(dz_cast.t(), h_2d).to(weight.dtype)
        return dh.to(hidden.dtype).reshape(orig_shape), dw

    @_torch_chunked_ce_bwd.register_fake
    def _(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        lse: torch.Tensor,
        grad_loss: torch.Tensor,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(hidden), torch.empty_like(weight)

    def _cce_setup_ctx(
        ctx: object, inputs: tuple, output: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        hidden, weight, targets, chunk_size = inputs
        _loss, lse = output
        ctx.save_for_backward(hidden, weight, targets, lse)  # type: ignore[attr-defined]
        ctx.chunk_size = chunk_size  # type: ignore[attr-defined]

    def _cce_backward(
        ctx: object, grad_loss: torch.Tensor, _grad_lse: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        hidden, weight, targets, lse = ctx.saved_tensors  # type: ignore[attr-defined]
        dh, dw = torch.ops.strata.chunked_cross_entropy_bwd(
            hidden, weight, targets, lse, grad_loss, ctx.chunk_size  # type: ignore[attr-defined]
        )
        return dh, dw, None, None

    _torch_chunked_ce_fwd.register_autograd(_cce_backward, setup_context=_cce_setup_ctx)

    def chunked_cross_entropy(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int = 1024,
    ) -> torch.Tensor:
        loss, _ = torch.ops.strata.chunked_cross_entropy_fwd(hidden, weight, targets, chunk_size)
        return loss

    # ---- M41: Zero-Sync Tensor Core Chunked Linear Cross-Entropy & Native PTX RMSNorm ----
    class _ChunkedCeTcFn(torch.autograd.Function):
        @staticmethod
        def forward(  # type: ignore[override]
            ctx,
            hidden: torch.Tensor,
            weight: torch.Tensor,
            targets: torch.Tensor,
            w_half: torch.Tensor | None,
            chunk_size: int,
        ) -> torch.Tensor:
            dev = hidden.device
            hdtype = _tc_half_dtype(dev)
            orig_shape = hidden.shape
            h_2d = hidden.reshape(-1, hidden.shape[-1])
            h_h = _ensure_tc_half(h_2d, hdtype)
            w_h = (
                w_half
                if (w_half is not None and w_half.dtype == hdtype and w_half.is_contiguous())
                else _ensure_tc_half(weight, hdtype)
            )
            t_u32 = targets.reshape(-1).to(torch.int32).contiguous()
            n_tok, _d_model = int(h_h.shape[0]), int(h_h.shape[1])
            vocab = int(w_h.shape[0])
            c = max(256, min(int(chunk_size), vocab))
            stream = _cur_stream(h_h)

            row_max = torch.full((n_tok,), -1e30, dtype=torch.float32, device=dev)
            row_sum = torch.zeros((n_tok,), dtype=torch.float32, device=dev)
            tgt_logit = torch.zeros((n_tok,), dtype=torch.float32, device=dev)
            lse = torch.empty((n_tok,), dtype=torch.float32, device=dev)
            loss_out = torch.empty((1,), dtype=torch.float32, device=dev)
            z_h = torch.empty((n_tok, c), dtype=hdtype, device=dev)
            z_f32 = torch.empty((n_tok, c), dtype=torch.float32, device=dev)

            for v0 in range(0, vocab, c):
                clen = min(c, vocab - v0)
                zh_v = z_h[:, :clen] if clen == c else z_h.view(-1)[: n_tok * clen].view(n_tok, clen)
                zf_v = z_f32[:, :clen] if clen == c else z_f32.view(-1)[: n_tok * clen].view(n_tok, clen)
                torch.mm(h_h, w_h[v0 : v0 + clen].t(), out=zh_v)
                zf_v.copy_(zh_v)
                chunked_ce_lse_update_ptrs(
                    zf_v.data_ptr(),
                    t_u32.data_ptr(),
                    row_max.data_ptr(),
                    row_sum.data_ptr(),
                    tgt_logit.data_ptr(),
                    n_tok,
                    clen,
                    v0,
                    stream,
                )
            chunked_ce_finalize_mean_ptrs(
                row_max.data_ptr(),
                row_sum.data_ptr(),
                tgt_logit.data_ptr(),
                lse.data_ptr(),
                loss_out.data_ptr(),
                n_tok,
                stream,
            )
            ctx.save_for_backward(h_h, w_h, t_u32, lse)
            ctx.orig_shape = orig_shape
            ctx.h_dtype = hidden.dtype
            ctx.w_dtype = weight.dtype
            ctx.chunk_size = c
            ctx.hdtype = hdtype
            return loss_out.squeeze(0)

        @staticmethod
        def backward(ctx, grad_loss: torch.Tensor):  # type: ignore[override]
            h_h, w_h, t_u32, lse = ctx.saved_tensors
            dev = h_h.device
            hdtype = ctx.hdtype
            n_tok, d_model = int(h_h.shape[0]), int(h_h.shape[1])
            vocab = int(w_h.shape[0])
            c = int(ctx.chunk_size)
            stream = _cur_stream(h_h)

            # Loss-scale boost keeps `dZ` in FP16 normal range while preventing `dW` saturation on frequent tokens!
            boost = min(float(max(n_tok, 1)) * 2.0, 4096.0) if hdtype == torch.float16 else 1.0
            inv_boost = 1.0 / boost
            gl_boosted = grad_loss.contiguous().float() * boost

            dh_f32 = torch.zeros((n_tok, d_model), dtype=torch.float32, device=dev)
            dw_out = torch.empty((vocab, d_model), dtype=ctx.w_dtype, device=dev)
            z_h = torch.empty((n_tok, c), dtype=hdtype, device=dev)
            z_f32 = torch.empty((n_tok, c), dtype=torch.float32, device=dev)
            tmp_dh = torch.empty((n_tok, d_model), dtype=hdtype, device=dev)
            tmp_dw = torch.empty((c, d_model), dtype=hdtype, device=dev)

            for v0 in range(0, vocab, c):
                clen = min(c, vocab - v0)
                zh_v = z_h[:, :clen] if clen == c else z_h.view(-1)[: n_tok * clen].view(n_tok, clen)
                zf_v = z_f32[:, :clen] if clen == c else z_f32.view(-1)[: n_tok * clen].view(n_tok, clen)
                w_c = w_h[v0 : v0 + clen]
                torch.mm(h_h, w_c.t(), out=zh_v)
                zf_v.copy_(zh_v)
                # Writes FP16/BF16 dZ_boosted directly into zh_v in-place (zero host sync!)
                chunked_ce_grad_half_2d_ptrs(
                    zf_v.data_ptr(),
                    lse.data_ptr(),
                    t_u32.data_ptr(),
                    gl_boosted.data_ptr(),
                    zh_v.data_ptr(),
                    n_tok,
                    clen,
                    v0,
                    stream,
                )
                torch.mm(zh_v, w_c, out=tmp_dh)
                dh_f32.add_(tmp_dh, alpha=inv_boost)
                dw_v = tmp_dw[:clen]
                torch.mm(zh_v.t(), h_h, out=dw_v)
                dw_out[v0 : v0 + clen].copy_(dw_v).mul_(inv_boost)

            return dh_f32.to(ctx.h_dtype).reshape(ctx.orig_shape), dw_out, None, None, None

    def chunked_cross_entropy_tc(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int = 4096,
        w_half: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _ChunkedCeTcFn.apply(hidden, weight, targets, w_half, int(chunk_size))

    class _RmsNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:  # type: ignore[override]
            orig_shape = x.shape
            xf = x.contiguous().float()
            wf = weight.contiguous().float()
            dim = int(xf.shape[-1])
            rows = int(xf.numel() // dim)
            y = torch.empty((rows, dim), dtype=torch.float32, device=xf.device)
            rrms = torch.empty((rows,), dtype=torch.float32, device=xf.device)
            rmsnorm_fwd_ptrs(
                xf.data_ptr(), wf.data_ptr(), y.data_ptr(), rrms.data_ptr(), rows, dim, eps, _cur_stream(xf)
            )
            ctx.save_for_backward(xf, wf, rrms)
            ctx.orig_shape = orig_shape
            ctx.x_dtype = x.dtype
            ctx.w_dtype = weight.dtype
            return y.view(orig_shape).to(x.dtype)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
            xf, wf, rrms = ctx.saved_tensors
            dim = int(xf.shape[-1])
            rows = int(xf.numel() // dim)
            dy = grad_out.contiguous().float()
            dx = torch.empty((rows, dim), dtype=torch.float32, device=xf.device)
            dw = torch.empty((dim,), dtype=torch.float32, device=xf.device)
            rmsnorm_bwd_ptrs(
                xf.data_ptr(),
                wf.data_ptr(),
                dy.data_ptr(),
                rrms.data_ptr(),
                dx.data_ptr(),
                dw.data_ptr(),
                rows,
                dim,
                _cur_stream(xf),
            )
            return dx.view(ctx.orig_shape).to(ctx.x_dtype), dw.to(ctx.w_dtype), None

    def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        if x.is_cuda:
            return _RmsNormFn.apply(x, weight, float(eps))
        inv = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x.float() * inv).to(x.dtype) * weight.to(x.dtype)

    TORCH_OPS_REGISTERED = True
