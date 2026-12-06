"""Milestone 40 — Zero-Alloc Static `VramArena`, Double-Buffered `AsyncPrefetcher`, and
Lossless 1-Layer-Ahead `AsyncActivationOffloader` Python/PyTorch zero-copy bindings."""

from __future__ import annotations

import ctypes
import json
from typing import Iterable, Sequence, Tuple

from ._ffi import _C_SIZE, _C_U64, get_lib

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


_DTYPE_TYPESTR = {}
if torch is not None:
    _DTYPE_TYPESTR = {
        torch.uint8: "|u1",
        torch.int8: "|i1",
        torch.int16: "<i2",
        torch.int32: "<i4",
        torch.int64: "<i8",
        torch.float16: "<f2",
        torch.float32: "<f4",
        torch.float64: "<f8",
    }


class _CudaArrayView:
    """Zero-copy `__cuda_array_interface__` adapter exposing a Strata GPU `CUdeviceptr` to PyTorch."""

    def __init__(self, ptr: int, shape: Tuple[int, ...], typestr: str) -> None:
        self.__cuda_array_interface__ = {
            "shape": tuple(int(d) for d in shape),
            "typestr": typestr,
            "data": (int(ptr), False),
            "version": 3,
        }


def cuda_view_tensor(ptr: int, shape: Sequence[int], dtype: "torch.dtype") -> "torch.Tensor":
    """Create a zero-copy `torch.Tensor` view directly over a Strata-owned GPU `CUdeviceptr`."""
    if torch is None:
        raise RuntimeError("PyTorch is required for cuda_view_tensor")
    if dtype == torch.bfloat16:
        raw = torch.as_tensor(_CudaArrayView(ptr, tuple(shape), "|u2"), device="cuda")
        return raw.view(torch.bfloat16)
    ts = _DTYPE_TYPESTR.get(dtype)
    if ts is None:
        raise ValueError(f"unsupported dtype for cuda_view_tensor: {dtype}")
    return torch.as_tensor(_CudaArrayView(ptr, tuple(shape), ts), device="cuda")


def _active_cuda_stream() -> int:
    if torch is None or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.current_stream().cuda_stream)


class VramArena:
    """Static-lifetime zero-fragmentation single-slab GPU memory arena (0 `cuMemAlloc`/step)."""

    def __init__(self, requests: Iterable[Tuple[int, int, int, int]]) -> None:
        """`requests`: iterable of `(buf_id, byte_len, birth_op, death_op)` tuples."""
        reqs = list(requests)
        n = len(reqs)
        self._lib = get_lib()
        self._handle = 0
        if n > 0:
            ids = (_C_SIZE * n)(*(int(r[0]) for r in reqs))
            byt = (_C_U64 * n)(*(int(r[1]) for r in reqs))
            births = (_C_SIZE * n)(*(int(r[2]) for r in reqs))
            deaths = (_C_SIZE * n)(*(int(r[3]) for r in reqs))
        else:
            ids = byt = births = deaths = None  # type: ignore[assignment]
        out_h = _C_U64(0)
        self._lib.check(
            self._lib.cdll.strata_py_vram_arena_create(
                ids, byt, births, deaths, _C_SIZE(n), ctypes.byref(out_h),
            ),
            "strata_py_vram_arena_create",
        )
        self._handle = int(out_h.value)

    def ptr(self, buf_id: int) -> int:
        out_p = _C_U64(0)
        self._lib.check(
            self._lib.cdll.strata_py_vram_arena_ptr(
                _C_U64(self._handle), _C_SIZE(buf_id), ctypes.byref(out_p),
            ),
            "strata_py_vram_arena_ptr",
        )
        return int(out_p.value)

    def tensor(self, buf_id: int, shape: Sequence[int], dtype: "torch.dtype") -> "torch.Tensor":
        """Return a zero-copy, zero-alloc `torch.Tensor` view inside the pre-allocated single GPU slab."""
        return cuda_view_tensor(self.ptr(buf_id), shape, dtype)

    def begin_step(self) -> None:
        self._lib.check(
            self._lib.cdll.strata_py_vram_arena_begin_step(_C_U64(self._handle)),
            "strata_py_vram_arena_begin_step",
        )

    def end_step(self) -> dict:
        buf = ctypes.create_string_buffer(512)
        self._lib.check(
            self._lib.cdll.strata_py_vram_arena_end_step_json(
                _C_U64(self._handle), buf, _C_SIZE(len(buf)),
            ),
            "strata_py_vram_arena_end_step_json",
        )
        return json.loads(buf.value.decode("utf-8"))

    def close(self) -> None:
        if self._handle:
            self._lib.cdll.strata_py_vram_arena_free(_C_U64(self._handle))
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class AsyncPrefetcher:
    """Double-buffered pinned-host async PCIe DMA prefetcher overlapped via hardware `CUevent`."""

    def __init__(self, slot_bytes: int) -> None:
        self._lib = get_lib()
        self._handle = 0
        self.slot_bytes = int(slot_bytes)
        out_h = _C_U64(0)
        self._lib.check(
            self._lib.cdll.strata_py_prefetcher_create(_C_SIZE(slot_bytes), ctypes.byref(out_h)),
            "strata_py_prefetcher_create",
        )
        self._handle = int(out_h.value)

    def enqueue_tensor(self, cpu_tensor: "torch.Tensor") -> int:
        """Stage a contiguous CPU tensor (`uint8` images or `int32`/`uint32` tokens) onto the DMA stream."""
        t = cpu_tensor.contiguous()
        nbytes = int(t.numel() * t.element_size())
        out_slot = _C_SIZE(0)
        self._lib.check(
            self._lib.cdll.strata_py_prefetcher_enqueue(
                _C_U64(self._handle), _C_U64(int(t.data_ptr())), _C_SIZE(nbytes), ctypes.byref(out_slot),
            ),
            "strata_py_prefetcher_enqueue",
        )
        return int(out_slot.value)

    def acquire_tensor(
        self, shape: Sequence[int], dtype: "torch.dtype", stream: int | None = None,
    ) -> Tuple[int, "torch.Tensor"]:
        """Hardware-wait on `stream` (0 host sync) and return `(slot, zero_copy_cuda_tensor)`."""
        st = _active_cuda_stream() if stream is None else int(stream)
        out_slot = _C_SIZE(0)
        out_ptr = _C_U64(0)
        out_len = _C_SIZE(0)
        self._lib.check(
            self._lib.cdll.strata_py_prefetcher_acquire(
                _C_U64(self._handle),
                _C_U64(st),
                ctypes.byref(out_slot),
                ctypes.byref(out_ptr),
                ctypes.byref(out_len),
            ),
            "strata_py_prefetcher_acquire",
        )
        return int(out_slot.value), cuda_view_tensor(int(out_ptr.value), shape, dtype)

    def release(self, slot: int, stream: int | None = None) -> None:
        st = _active_cuda_stream() if stream is None else int(stream)
        self._lib.check(
            self._lib.cdll.strata_py_prefetcher_release(
                _C_U64(self._handle), _C_SIZE(slot), _C_U64(st),
            ),
            "strata_py_prefetcher_release",
        )

    def close(self) -> None:
        if self._handle:
            self._lib.cdll.strata_py_prefetcher_free(_C_U64(self._handle))
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class AsyncActivationOffloader:
    """Double-buffered 1-layer-ahead lossless async PCIe CPU-RAM activation/checkpoint offloader."""

    def __init__(self, num_layers: int, max_layer_bytes: int) -> None:
        self._lib = get_lib()
        self._handle = 0
        self.num_layers = int(num_layers)
        self.max_layer_bytes = int(max_layer_bytes)
        out_h = _C_U64(0)
        self._lib.check(
            self._lib.cdll.strata_py_offloader_create(
                _C_SIZE(num_layers), _C_SIZE(max_layer_bytes), ctypes.byref(out_h),
            ),
            "strata_py_offloader_create",
        )
        self._handle = int(out_h.value)

    def offload_tensor(self, layer: int, gpu_tensor: "torch.Tensor", stream: int | None = None) -> None:
        t = gpu_tensor.contiguous()
        st = _active_cuda_stream() if stream is None else int(stream)
        nbytes = int(t.numel() * t.element_size())
        self._lib.check(
            self._lib.cdll.strata_py_offloader_offload(
                _C_U64(self._handle), _C_SIZE(layer), _C_U64(int(t.data_ptr())), _C_SIZE(nbytes), _C_U64(st),
            ),
            "strata_py_offloader_offload",
        )

    def wait_offload(self, layer: int, stream: int | None = None) -> None:
        st = _active_cuda_stream() if stream is None else int(stream)
        self._lib.check(
            self._lib.cdll.strata_py_offloader_wait_offload(
                _C_U64(self._handle), _C_SIZE(layer), _C_U64(st),
            ),
            "strata_py_offloader_wait_offload",
        )

    def prefetch_layer(self, layer: int) -> int:
        out_slot = _C_SIZE(0)
        self._lib.check(
            self._lib.cdll.strata_py_offloader_prefetch(
                _C_U64(self._handle), _C_SIZE(layer), ctypes.byref(out_slot),
            ),
            "strata_py_offloader_prefetch",
        )
        return int(out_slot.value)

    def acquire_tensor(
        self, layer: int, shape: Sequence[int], dtype: "torch.dtype", stream: int | None = None,
    ) -> "torch.Tensor":
        st = _active_cuda_stream() if stream is None else int(stream)
        out_ptr = _C_U64(0)
        out_bytes = _C_SIZE(0)
        self._lib.check(
            self._lib.cdll.strata_py_offloader_acquire(
                _C_U64(self._handle),
                _C_SIZE(layer),
                _C_U64(st),
                ctypes.byref(out_ptr),
                ctypes.byref(out_bytes),
            ),
            "strata_py_offloader_acquire",
        )
        return cuda_view_tensor(int(out_ptr.value), shape, dtype)

    def release_layer(self, layer: int, stream: int | None = None) -> None:
        st = _active_cuda_stream() if stream is None else int(stream)
        self._lib.check(
            self._lib.cdll.strata_py_offloader_release(
                _C_U64(self._handle), _C_SIZE(layer), _C_U64(st),
            ),
            "strata_py_offloader_release",
        )

    def telemetry(self) -> dict:
        buf = ctypes.create_string_buffer(512)
        self._lib.check(
            self._lib.cdll.strata_py_offloader_telemetry_json(
                _C_U64(self._handle), buf, _C_SIZE(len(buf)),
            ),
            "strata_py_offloader_telemetry_json",
        )
        return json.loads(buf.value.decode("utf-8"))

    def close(self) -> None:
        if self._handle:
            self._lib.cdll.strata_py_offloader_free(_C_U64(self._handle))
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
