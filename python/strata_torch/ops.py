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
    """Compiled & M18-fused Strata `.str` module callable zero-copy on raw CUDA pointers."""

    def __init__(self, source: str, lib: StrataLib | None = None) -> None:
        self._lib = lib or get_lib()
        raw = source.encode("utf-8")
        handle = ctypes.c_uint64(0)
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


def compile(source: str) -> CompiledStrataModule:
    """Compile a Strata `.str` source string into a fused GPU-executable module."""
    return CompiledStrataModule(source)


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

    def flash_attention_tc(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float = 0.0,
        causal: bool = True,
        window: int = 0,
        layout_bthd: bool = False,
    ) -> torch.Tensor:
        sc = scale if scale > 0.0 else 1.0 / math.sqrt(int(q.shape[-1]))
        out, _ = torch.ops.strata.flash_attention_tc_fwd(
            q, k, v, sc, causal, window, layout_bthd
        )
        return out

    TORCH_OPS_REGISTERED = True
