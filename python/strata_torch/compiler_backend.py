"""Milestone 64 — One-Line `torch.compile(model, backend="strata")` FX Compiler Backend.

Registers the `"strata"` Dynamo compiler backend automatically when `strata_torch` is imported:

    import torch
    import strata_torch

    compiled_model = torch.compile(model, backend="strata")

Captures unmodified PyTorch `nn.Module` graphs via TorchDynamo (`torch.fx.GraphModule`),
pattern-matches and rewrites standard PyTorch ops into Strata's zero-spill fused CUDA/PTX
autograd kernels (preserving full `loss.backward()` gradient flow and exact parameter `.grad`):
  1. `F.scaled_dot_product_attention` -> Strata Tensor Core `flash_attention_tc` (Fwd + Bwd)
  2. `down(silu(gate(x)) * up(x))` -> Strata zero-`h`-storage `vit_swiglu_ffn` (Fwd + Bwd)
  3. `silu(a) * b` -> Strata fused `vit_swiglu` (Fwd + Bwd)
  4. `fc2(gelu(fc1(x)))` -> Strata zero-`m1`-storage `vit_fused_mlp` (Fwd + Bwd)
  5. `ln(x) * (1 + scale) + shift` -> Strata fused DiT `dit_adaln_mod` (Fwd + Bwd)
  6. `nn.Conv2d(7x7, groups=C) -> permute -> LayerNorm` -> Strata SRAM `convnext_dwconv7_ln`
  7. `nn.LayerNorm` / `F.layer_norm` -> Strata warp-shuffle `vit_layernorm`
  8. `nn.RMSNorm` / `F.rms_norm` -> Strata fused `ops.rmsnorm`
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from . import diffusion, ops, ops_vision


@dataclass
class StrataCompileReport:
    """Summary telemetry of FX pattern fusions applied by `backend='strata'`."""

    subgraphs_compiled: int = 0
    nodes_before: int = 0
    nodes_after: int = 0
    fusions_applied: dict[str, int] = field(default_factory=dict)

    def record(self, kind: str, count: int = 1) -> None:
        self.fusions_applied[kind] = self.fusions_applied.get(kind, 0) + count

    @property
    def total_fusions(self) -> int:
        return sum(self.fusions_applied.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "subgraphs_compiled": self.subgraphs_compiled,
            "nodes_before": self.nodes_before,
            "nodes_after": self.nodes_after,
            "total_fusions": self.total_fusions,
            "fusions_applied": dict(self.fusions_applied),
        }


_LAST_REPORT = StrataCompileReport()


def reset_compile_report() -> None:
    """Reset the cumulative Strata FX compilation report before compiling a new model."""
    global _LAST_REPORT
    _LAST_REPORT = StrataCompileReport()


def get_last_compile_report() -> StrataCompileReport:
    """Return the cumulative `StrataCompileReport` for the most recent `backend='strata'` compile."""
    return _LAST_REPORT


# ---------------------------------------------------------------------------
# Runtime-safe Strata Dispatch Helpers (preserve full autograd & fallback cleanly)
# ---------------------------------------------------------------------------
def _strata_sdpa_bthd_dispatch(
    q_bthd: torch.Tensor,
    k_bthd: torch.Tensor,
    v_bthd: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    if (
        ops.TORCH_OPS_REGISTERED
        and q_bthd.is_cuda
        and attn_mask is None
        and float(dropout_p) == 0.0
        and q_bthd.dim() == 4
        and k_bthd.dim() == 4
        and v_bthd.dim() == 4
        and int(q_bthd.shape[-1]) in (64, 128)
        and int(q_bthd.shape[1]) == int(k_bthd.shape[1])
        and int(q_bthd.shape[1]) >= 16
        and int(q_bthd.shape[2]) >= int(k_bthd.shape[2])
        and int(q_bthd.shape[2]) % int(k_bthd.shape[2]) == 0
    ):
        sc = float(scale) if scale is not None else 0.0
        out = ops.flash_attention_tc(
            q_bthd.contiguous(),
            k_bthd.contiguous(),
            v_bthd.contiguous(),
            scale=sc,
            causal=bool(is_causal),
            window=0,
            layout_bthd=True,
        )
        return out if out.dtype == q_bthd.dtype else out.to(q_bthd.dtype)
    q_bhtd = q_bthd.transpose(1, 2).contiguous()
    k_bhtd = k_bthd.transpose(1, 2).contiguous()
    v_bhtd = v_bthd.transpose(1, 2).contiguous()
    out_bhtd = _strata_sdpa_dispatch(
        q_bhtd, k_bhtd, v_bhtd, attn_mask, dropout_p, is_causal, scale, enable_gqa
    )
    return out_bhtd.transpose(1, 2).contiguous()


def _strata_sdpa_dispatch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    if (
        ops.TORCH_OPS_REGISTERED
        and q.is_cuda
        and attn_mask is None
        and float(dropout_p) == 0.0
        and q.dim() == 4
        and k.dim() == 4
        and v.dim() == 4
        and int(q.shape[-1]) in (64, 128)
        and int(q.shape[2]) == int(k.shape[2])
        and int(q.shape[2]) >= 16
        and int(q.shape[1]) >= int(k.shape[1])
        and int(q.shape[1]) % int(k.shape[1]) == 0
    ):
        sc = float(scale) if scale is not None else 0.0
        out = ops.flash_attention_tc(
            q, k, v, scale=sc, causal=bool(is_causal), window=0, layout_bthd=False
        )
        return out if out.dtype == q.dtype else out.to(q.dtype)
    kw: dict[str, Any] = {
        "attn_mask": attn_mask,
        "dropout_p": dropout_p,
        "is_causal": is_causal,
    }
    if scale is not None:
        kw["scale"] = scale
    if enable_gqa:
        kw["enable_gqa"] = enable_gqa
    return F.scaled_dot_product_attention(q, k, v, **kw)


def _strata_swiglu_ffn_dispatch(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    b_down: torch.Tensor | None = None,
) -> torch.Tensor:
    if ops.TORCH_OPS_REGISTERED and x.is_cuda:
        orig_shape = x.shape
        x2d = x.reshape(-1, int(orig_shape[-1]))
        out = ops_vision.vit_swiglu_ffn(x2d, w_gate, w_up, w_down)
        out = out.reshape(*orig_shape[:-1], int(w_down.shape[0]))
        if b_down is not None:
            out = out + b_down.to(out.dtype)
        return out
    h = F.silu(F.linear(x, w_gate)) * F.linear(x, w_up)
    return F.linear(h, w_down, b_down)


def _strata_swiglu_dispatch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if ops.TORCH_OPS_REGISTERED and gate.is_cuda:
        return ops_vision.vit_swiglu(gate, up)
    return F.silu(gate) * up


def _strata_gelu_mlp_dispatch(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor,
    b2: torch.Tensor | None,
) -> torch.Tensor:
    if ops.TORCH_OPS_REGISTERED and x.is_cuda:
        orig_shape = x.shape
        x2d = x.reshape(-1, int(orig_shape[-1]))
        out = ops_vision.vit_fused_mlp(x2d, w1, b1, w2)
        out = out.reshape(*orig_shape[:-1], int(w2.shape[0]))
        if b2 is not None:
            out = out + b2.to(out.dtype)
        return out
    return F.linear(F.gelu(F.linear(x, w1, b1), approximate="tanh"), w2, b2)


def _strata_layernorm_dispatch(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float = 1e-5,
) -> torch.Tensor:
    if ops.TORCH_OPS_REGISTERED and x.is_cuda and weight is not None and bias is not None:
        orig_shape = x.shape
        out = ops_vision.vit_layernorm(x.reshape(-1, int(orig_shape[-1])), weight, bias, float(eps))
        return out.reshape(orig_shape)
    return F.layer_norm(x, (int(x.shape[-1]),), weight, bias, float(eps))


def _strata_rmsnorm_dispatch(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
) -> torch.Tensor:
    if ops.TORCH_OPS_REGISTERED and x.is_cuda and weight is not None:
        return ops.rmsnorm(x, weight, float(eps))
    inv = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + float(eps))
    y = (x.float() * inv).to(x.dtype)
    return y if weight is None else y * weight.to(x.dtype)


class _DitAdaLnModF16Fn(torch.autograd.Function):
    """Native FP16-storage AdaLN-Zero: zero FP32 `x` copies in BOTH forward and backward!

    Exploits the exact algebraic equivalence per batch item `b`:
        AdaLN(x[b], shift[b], scale[b]) == LayerNorm(x[b], gamma = 1 + scale[b], beta = shift[b])
    using Strata's warp-shuffle FP16 `vit_layernorm_{fwd,bwd}` kernels when training, and M60's
    single-pass 128-bit `dit_adaln_mod_f16` kernel during inference (`no_grad`).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float
    ) -> torch.Tensor:
        xc = x.contiguous()
        b, n, d = int(xc.shape[0]), int(xc.shape[1]), int(xc.shape[2])
        stream = int(torch.cuda.current_stream(xc.device).cuda_stream)
        lib = ops.get_lib()
        out = torch.empty_like(xc)
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        if not need_grad:
            sh = shift.contiguous().to(xc.dtype)
            sc = scale.contiguous().to(xc.dtype)
            lib.check(
                lib.cdll.strata_py_dit_adaln_mod_f16(
                    xc.data_ptr(),
                    sh.data_ptr(),
                    sc.data_ptr(),
                    out.data_ptr(),
                    b,
                    n,
                    d,
                    float(eps),
                    stream,
                ),
                "strata_py_dit_adaln_mod_f16",
            )
            return out

        gamma = (1.0 + scale.contiguous().float()).contiguous()
        beta = shift.contiguous().float()
        mean = torch.empty((b, n), dtype=torch.float32, device=xc.device)
        rstd = torch.empty((b, n), dtype=torch.float32, device=xc.device)
        elem_bytes = xc.element_size()
        row_stride_x = n * d * elem_bytes
        row_stride_stat = n * 4
        row_stride_gb = d * 4
        px, py = xc.data_ptr(), out.data_ptr()
        pg, pb = gamma.data_ptr(), beta.data_ptr()
        pm, pr = mean.data_ptr(), rstd.data_ptr()
        for bi in range(b):
            lib.check(
                lib.cdll.strata_py_vit_layernorm_fwd(
                    px + bi * row_stride_x,
                    pg + bi * row_stride_gb,
                    pb + bi * row_stride_gb,
                    py + bi * row_stride_x,
                    pm + bi * row_stride_stat,
                    pr + bi * row_stride_stat,
                    n,
                    d,
                    float(eps),
                    1,
                    stream,
                ),
                "strata_py_vit_layernorm_fwd",
            )
        ctx.save_for_backward(xc, gamma, mean, rstd)
        ctx.shift_dtype = shift.dtype
        ctx.scale_dtype = scale.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        xc, gamma, mean, rstd = ctx.saved_tensors
        dy = grad_out if (grad_out.dtype == xc.dtype and grad_out.is_contiguous()) else grad_out.contiguous().to(xc.dtype)
        b, n, d = int(xc.shape[0]), int(xc.shape[1]), int(xc.shape[2])
        stream = int(torch.cuda.current_stream(xc.device).cuda_stream)
        lib = ops.get_lib()
        dx = torch.empty_like(xc)
        dscale = torch.empty((b, d), dtype=torch.float32, device=xc.device)
        dshift = torch.empty((b, d), dtype=torch.float32, device=xc.device)
        elem_bytes = xc.element_size()
        row_stride_x = n * d * elem_bytes
        row_stride_stat = n * 4
        row_stride_gb = d * 4
        px, pdy, pdx = xc.data_ptr(), dy.data_ptr(), dx.data_ptr()
        pg, pm, pr = gamma.data_ptr(), mean.data_ptr(), rstd.data_ptr()
        pdsc, pdsh = dscale.data_ptr(), dshift.data_ptr()
        for bi in range(b):
            lib.check(
                lib.cdll.strata_py_vit_layernorm_bwd(
                    pdy + bi * row_stride_x,
                    px + bi * row_stride_x,
                    pg + bi * row_stride_gb,
                    pm + bi * row_stride_stat,
                    pr + bi * row_stride_stat,
                    pdx + bi * row_stride_x,
                    pdsc + bi * row_stride_gb,
                    pdsh + bi * row_stride_gb,
                    n,
                    d,
                    1,
                    stream,
                ),
                "strata_py_vit_layernorm_bwd",
            )
        return dx, dshift.to(ctx.shift_dtype), dscale.to(ctx.scale_dtype), None


def _strata_adaln_dispatch(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if ops.TORCH_OPS_REGISTERED and x.is_cuda and x.dim() == 3:
        sh = shift.squeeze(1) if shift.dim() == 3 else shift
        sc = scale.squeeze(1) if scale.dim() == 3 else scale
        if x.dtype == torch.float16:
            return _DitAdaLnModF16Fn.apply(x, sh, sc, float(eps))
        out = diffusion.dit_adaln_mod(x, sh, sc, float(eps))
        return out if out.dtype == x.dtype else out.to(x.dtype)
    y = F.layer_norm(x, (int(x.shape[-1]),), None, None, float(eps))
    sc3 = scale.unsqueeze(1) if scale.dim() == 2 else scale
    sh3 = shift.unsqueeze(1) if shift.dim() == 2 else shift
    return y * (1.0 + sc3) + sh3


def _strata_convnext_dwconv7_ln_dispatch(
    x_nchw: torch.Tensor,
    dw_weight: torch.Tensor,
    dw_bias: torch.Tensor | None,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if (
        ops.TORCH_OPS_REGISTERED
        and x_nchw.is_cuda
        and x_nchw.dim() == 4
        and dw_weight.dim() == 4
        and tuple(dw_weight.shape[1:]) == (1, 7, 7)
    ):
        x_nhwc = x_nchw.permute(0, 2, 3, 1).contiguous()
        w_ckk = dw_weight.squeeze(1).contiguous()
        return ops_vision.convnext_dwconv7_ln(
            x_nhwc, w_ckk, ln_weight, ln_bias, dw_bias, float(eps)
        )
    c = int(x_nchw.shape[1])
    y = F.conv2d(x_nchw, dw_weight, dw_bias, stride=1, padding=3, groups=c)
    y = y.permute(0, 2, 3, 1)
    return F.layer_norm(y, (c,), ln_weight, ln_bias, float(eps))


# ---------------------------------------------------------------------------
# FX Graph Helpers
# ---------------------------------------------------------------------------
def _get_module(gm: fx.GraphModule, node: fx.Node) -> nn.Module | None:
    if node.op != "call_module" or not isinstance(node.target, str):
        return None
    try:
        return gm.get_submodule(node.target)
    except AttributeError:
        return None


def _is_linear_node(gm: fx.GraphModule, node: fx.Node) -> bool:
    if node.op == "call_function" and node.target is F.linear:
        return True
    mod = _get_module(gm, node)
    return isinstance(mod, nn.Linear)


def _extract_linear_io(
    gm: fx.GraphModule, graph: fx.Graph, node: fx.Node
) -> tuple[fx.Node, fx.Node, fx.Node | None] | None:
    """Return `(x_node, w_node, b_node_or_None)` inserting `get_attr` nodes when needed."""
    if node.op == "call_function" and node.target is F.linear:
        x_node = node.args[0]
        w_node = node.args[1]
        b_node = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias", None)
        if isinstance(x_node, fx.Node) and isinstance(w_node, fx.Node):
            return x_node, w_node, (b_node if isinstance(b_node, fx.Node) else None)
        return None
    mod = _get_module(gm, node)
    if isinstance(mod, nn.Linear) and isinstance(node.target, str):
        x_node = node.args[0]
        if not isinstance(x_node, fx.Node):
            return None
        with graph.inserting_before(node):
            w_node = graph.get_attr(f"{node.target}.weight")
            b_node = graph.get_attr(f"{node.target}.bias") if mod.bias is not None else None
        return x_node, w_node, b_node
    return None


def _is_silu_node(gm: fx.GraphModule, node: fx.Node) -> bool:
    if node.op == "call_function" and node.target is F.silu:
        return True
    return isinstance(_get_module(gm, node), nn.SiLU)


def _is_gelu_node(gm: fx.GraphModule, node: fx.Node) -> bool:
    if node.op == "call_function" and node.target is F.gelu:
        return True
    return isinstance(_get_module(gm, node), nn.GELU)


def _is_mul_node(node: fx.Node) -> bool:
    return node.op == "call_function" and node.target in (operator.mul, torch.mul)


def _is_add_node(node: fx.Node) -> bool:
    return node.op == "call_function" and node.target in (operator.add, torch.add)


def _is_layernorm_node(gm: fx.GraphModule, node: fx.Node) -> bool:
    if node.op == "call_function" and node.target is F.layer_norm:
        return True
    return isinstance(_get_module(gm, node), nn.LayerNorm)


def _is_rmsnorm_node(gm: fx.GraphModule, node: fx.Node) -> bool:
    if node.op == "call_function":
        if hasattr(F, "rms_norm") and node.target is F.rms_norm:
            return True
        if hasattr(torch, "rms_norm") and node.target is torch.rms_norm:
            return True
        if getattr(node.target, "__name__", "") == "rms_norm":
            return True
    if hasattr(nn, "RMSNorm") and isinstance(_get_module(gm, node), nn.RMSNorm):
        return True
    return False


def _extract_unaffine_ln(gm: fx.GraphModule, node: fx.Node) -> tuple[fx.Node, float] | None:
    """Match a weightless/biasless `LayerNorm(x)` used inside DiT AdaLN-Zero."""
    if node.op == "call_function" and node.target is F.layer_norm:
        w = node.args[2] if len(node.args) > 2 else node.kwargs.get("weight", None)
        b = node.args[3] if len(node.args) > 3 else node.kwargs.get("bias", None)
        eps = node.args[4] if len(node.args) > 4 else node.kwargs.get("eps", 1e-5)
        if w is None and b is None and isinstance(node.args[0], fx.Node):
            return node.args[0], float(eps)
        return None
    mod = _get_module(gm, node)
    if isinstance(mod, nn.LayerNorm) and not mod.elementwise_affine:
        if isinstance(node.args[0], fx.Node):
            return node.args[0], float(mod.eps)
    return None


def _extract_one_plus_scale(node: fx.Node) -> fx.Node | None:
    """Match `1 + scale` or `scale + 1`."""
    if not _is_add_node(node) or len(node.args) != 2:
        return None
    a, b = node.args
    if isinstance(a, (int, float)) and float(a) == 1.0 and isinstance(b, fx.Node):
        return b
    if isinstance(b, (int, float)) and float(b) == 1.0 and isinstance(a, fx.Node):
        return a
    return None


# ---------------------------------------------------------------------------
# FX Graph Fusion Passes
# ---------------------------------------------------------------------------
def _pass_fuse_adaln(gm: fx.GraphModule, report: StrataCompileReport) -> None:
    """Rewrite `ln(x) * (1 + scale) + shift` -> `_strata_adaln_dispatch`."""
    graph = gm.graph
    for node in list(graph.nodes):
        if not _is_add_node(node) or len(node.args) != 2:
            continue
        lhs, rhs = node.args
        candidates = [(lhs, rhs), (rhs, lhs)]
        for prod_cand, shift_cand in candidates:
            if not (isinstance(prod_cand, fx.Node) and isinstance(shift_cand, fx.Node)):
                continue
            if not _is_mul_node(prod_cand) or len(prod_cand.args) != 2:
                continue
            m0, m1 = prod_cand.args
            if not (isinstance(m0, fx.Node) and isinstance(m1, fx.Node)):
                continue
            ln_info = _extract_unaffine_ln(gm, m0)
            sc_node = _extract_one_plus_scale(m1)
            if ln_info is None or sc_node is None:
                ln_info = _extract_unaffine_ln(gm, m1)
                sc_node = _extract_one_plus_scale(m0)
            if ln_info is None or sc_node is None:
                continue
            x_node, eps = ln_info
            with graph.inserting_before(node):
                fused = graph.call_function(
                    _strata_adaln_dispatch,
                    args=(x_node, shift_cand, sc_node, eps),
                )
            node.replace_all_uses_with(fused)
            report.record("dit_adaln_mod")
            break
    graph.eliminate_dead_code()


def _pass_fuse_convnext_dwconv7_ln(gm: fx.GraphModule, report: StrataCompileReport) -> None:
    """Rewrite `LayerNorm(permute(DWConv7x7(x), (0,2,3,1)))` -> `_strata_convnext_dwconv7_ln_dispatch`."""
    graph = gm.graph
    for node in list(graph.nodes):
        if not _is_layernorm_node(gm, node):
            continue
        perm_node = node.args[0] if node.args else None
        if not isinstance(perm_node, fx.Node) or len(perm_node.users) != 1:
            continue
        is_nhwc_perm = False
        if perm_node.op == "call_method" and perm_node.target == "permute":
            dims = perm_node.args[1:]
            if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
                dims = tuple(dims[0])
            is_nhwc_perm = tuple(dims) == (0, 2, 3, 1)
        elif perm_node.op == "call_function" and perm_node.target is torch.permute:
            dims = perm_node.args[1] if len(perm_node.args) > 1 else ()
            is_nhwc_perm = tuple(dims) == (0, 2, 3, 1)
        if not is_nhwc_perm:
            continue
        conv_node = perm_node.args[0]
        if not isinstance(conv_node, fx.Node) or len(conv_node.users) != 1:
            continue

        # Extract DWConv7x7 input, weight, bias (either `call_module(nn.Conv2d)` or `call_function(conv2d)`!)
        conv_x = None
        dw_w = None
        dw_b = None
        conv_mod = _get_module(gm, conv_node)
        if (
            isinstance(conv_mod, nn.Conv2d)
            and conv_mod.kernel_size == (7, 7)
            and conv_mod.padding == (3, 3)
            and conv_mod.stride == (1, 1)
            and conv_mod.groups == conv_mod.in_channels
            and conv_mod.out_channels == conv_mod.in_channels
            and isinstance(conv_node.target, str)
        ):
            conv_x = conv_node.args[0]
            with graph.inserting_before(node):
                dw_w = graph.get_attr(f"{conv_node.target}.weight")
                dw_b = (
                    graph.get_attr(f"{conv_node.target}.bias")
                    if conv_mod.bias is not None
                    else None
                )
        elif conv_node.op == "call_function" and (
            conv_node.target in (F.conv2d, torch.conv2d)
            or getattr(conv_node.target, "__name__", "") == "conv2d"
        ):
            # args: (input, weight, bias, stride, padding, dilation, groups)
            stride = conv_node.args[3] if len(conv_node.args) > 3 else conv_node.kwargs.get("stride", (1, 1))
            padding = conv_node.args[4] if len(conv_node.args) > 4 else conv_node.kwargs.get("padding", (0, 0))
            groups = conv_node.args[6] if len(conv_node.args) > 6 else conv_node.kwargs.get("groups", 1)
            st = (stride, stride) if isinstance(stride, int) else tuple(stride)
            pd = (padding, padding) if isinstance(padding, int) else tuple(padding)
            if st == (1, 1) and pd == (3, 3) and isinstance(groups, int) and groups > 1:
                conv_x = conv_node.args[0]
                dw_w = conv_node.args[1]
                dw_b = conv_node.args[2] if len(conv_node.args) > 2 else None
        if conv_x is None or dw_w is None:
            continue

        # Extract LayerNorm weight, bias, eps (either `call_module(nn.LayerNorm)` or `call_function(F.layer_norm)`)
        ln_w = None
        ln_b = None
        ln_eps = 1e-6
        ln_mod = _get_module(gm, node)
        if isinstance(ln_mod, nn.LayerNorm) and ln_mod.elementwise_affine and isinstance(node.target, str):
            with graph.inserting_before(node):
                ln_w = graph.get_attr(f"{node.target}.weight")
                ln_b = graph.get_attr(f"{node.target}.bias")
            ln_eps = float(ln_mod.eps)
        elif node.op == "call_function" and node.target is F.layer_norm:
            ln_w = node.args[2] if len(node.args) > 2 else node.kwargs.get("weight", None)
            ln_b = node.args[3] if len(node.args) > 3 else node.kwargs.get("bias", None)
            eps_v = node.args[4] if len(node.args) > 4 else node.kwargs.get("eps", 1e-5)
            ln_eps = float(eps_v)
        if ln_w is None or ln_b is None:
            continue

        with graph.inserting_before(node):
            fused = graph.call_function(
                _strata_convnext_dwconv7_ln_dispatch,
                args=(conv_x, dw_w, dw_b, ln_w, ln_b, ln_eps),
            )
        node.replace_all_uses_with(fused)
        report.record("convnext_dwconv7_ln")
    graph.eliminate_dead_code()


def _unwrap_transpose_12(node: Any) -> fx.Node | None:
    """Match `x.transpose(1, 2)` or `x.transpose(1, 2).contiguous()`, returning `x`."""
    if not isinstance(node, fx.Node):
        return None
    cur = node
    if cur.op == "call_method" and cur.target == "contiguous" and cur.args:
        if not isinstance(cur.args[0], fx.Node):
            return None
        cur = cur.args[0]
    if cur.op == "call_method" and cur.target == "transpose" and len(cur.args) == 3:
        if (cur.args[1], cur.args[2]) in ((1, 2), (2, 1)) and isinstance(cur.args[0], fx.Node):
            return cur.args[0]
    return None


def _pass_fuse_bthd_sdpa(gm: fx.GraphModule, report: StrataCompileReport) -> None:
    """Eliminate 4 `[B,H,T,D]` transpose+contiguous HBM passes around SDPA using `layout_bthd=True`."""
    graph = gm.graph
    for node in list(graph.nodes):
        # Match `sdpa(q.T12, k.T12, v.T12).transpose(1, 2)[.contiguous()]`
        if node.op == "call_method" and node.target == "contiguous" and node.args:
            tr_out = node.args[0]
            out_anchor = node
        elif node.op == "call_method" and node.target == "transpose":
            tr_out = node
            out_anchor = node
        else:
            continue
        if not (
            isinstance(tr_out, fx.Node)
            and tr_out.op == "call_method"
            and tr_out.target == "transpose"
            and len(tr_out.args) == 3
            and (tr_out.args[1], tr_out.args[2]) in ((1, 2), (2, 1))
        ):
            continue
        sdpa_node = tr_out.args[0]
        if not (
            isinstance(sdpa_node, fx.Node)
            and sdpa_node.op == "call_function"
            and sdpa_node.target is F.scaled_dot_product_attention
            and len(sdpa_node.args) >= 3
            and len(sdpa_node.users) == 1
        ):
            continue
        q_bthd = _unwrap_transpose_12(sdpa_node.args[0])
        k_bthd = _unwrap_transpose_12(sdpa_node.args[1])
        v_bthd = _unwrap_transpose_12(sdpa_node.args[2])
        if q_bthd is None or k_bthd is None or v_bthd is None:
            continue
        rest_args = sdpa_node.args[3:]
        with graph.inserting_before(out_anchor):
            fused = graph.call_function(
                _strata_sdpa_bthd_dispatch,
                args=(q_bthd, k_bthd, v_bthd, *rest_args),
                kwargs=dict(sdpa_node.kwargs),
            )
        out_anchor.replace_all_uses_with(fused)
        report.record("flash_attention_tc_bthd")
    graph.eliminate_dead_code()


def _pass_fuse_swiglu_ffn(gm: fx.GraphModule, report: StrataCompileReport) -> None:
    """Rewrite `down(silu(gate(x)) * up(x))` -> `_strata_swiglu_ffn_dispatch`."""
    graph = gm.graph
    for down_node in list(graph.nodes):
        if not _is_linear_node(gm, down_node):
            continue
        mul_node = down_node.args[0] if down_node.args else None
        if not isinstance(mul_node, fx.Node) or not _is_mul_node(mul_node) or len(mul_node.users) != 1:
            continue
        if len(mul_node.args) != 2:
            continue
        a, b = mul_node.args
        if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)):
            continue
        if _is_silu_node(gm, a) and _is_linear_node(gm, b):
            silu_node, up_node = a, b
        elif _is_silu_node(gm, b) and _is_linear_node(gm, a):
            silu_node, up_node = b, a
        else:
            continue
        if len(silu_node.users) != 1 or len(up_node.users) != 1:
            continue
        gate_node = silu_node.args[0] if silu_node.args else None
        if not isinstance(gate_node, fx.Node) or not _is_linear_node(gm, gate_node) or len(gate_node.users) != 1:
            continue
        g_io = _extract_linear_io(gm, graph, gate_node)
        u_io = _extract_linear_io(gm, graph, up_node)
        d_io = _extract_linear_io(gm, graph, down_node)
        if g_io is None or u_io is None or d_io is None:
            continue
        gx, gw, gb = g_io
        ux, uw, ub = u_io
        _dx, dw, db = d_io
        # Both gate and up projections must consume the exact same input `x` and be bias-free
        if gx is not ux or gb is not None or ub is not None:
            continue
        with graph.inserting_before(down_node):
            fused = graph.call_function(
                _strata_swiglu_ffn_dispatch,
                args=(gx, gw, uw, dw, db),
            )
        down_node.replace_all_uses_with(fused)
        report.record("vit_swiglu_ffn")
    graph.eliminate_dead_code()


def _pass_fuse_standalone_swiglu(gm: fx.GraphModule, report: StrataCompileReport) -> None:
    """Rewrite remaining `silu(gate) * up` -> `_strata_swiglu_dispatch`."""
    graph = gm.graph
    for mul_node in list(graph.nodes):
        if not _is_mul_node(mul_node) or len(mul_node.args) != 2:
            continue
        a, b = mul_node.args
        if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)):
            continue
        if _is_silu_node(gm, a) and len(a.users) == 1 and isinstance(a.args[0], fx.Node):
            gate_in, up_in = a.args[0], b
        elif _is_silu_node(gm, b) and len(b.users) == 1 and isinstance(b.args[0], fx.Node):
            gate_in, up_in = b.args[0], a
        else:
            continue
        with graph.inserting_before(mul_node):
            fused = graph.call_function(_strata_swiglu_dispatch, args=(gate_in, up_in))
        mul_node.replace_all_uses_with(fused)
        report.record("vit_swiglu")
    graph.eliminate_dead_code()


def _pass_fuse_gelu_mlp(gm: fx.GraphModule, report: StrataCompileReport) -> None:
    """Rewrite `fc2(gelu(fc1(x)))` -> `_strata_gelu_mlp_dispatch`."""
    graph = gm.graph
    for fc2_node in list(graph.nodes):
        if not _is_linear_node(gm, fc2_node):
            continue
        gelu_node = fc2_node.args[0] if fc2_node.args else None
        if not isinstance(gelu_node, fx.Node) or not _is_gelu_node(gm, gelu_node) or len(gelu_node.users) != 1:
            continue
        fc1_node = gelu_node.args[0] if gelu_node.args else None
        if not isinstance(fc1_node, fx.Node) or not _is_linear_node(gm, fc1_node) or len(fc1_node.users) != 1:
            continue
        io1 = _extract_linear_io(gm, graph, fc1_node)
        io2 = _extract_linear_io(gm, graph, fc2_node)
        if io1 is None or io2 is None:
            continue
        x_in, w1, b1 = io1
        _mid, w2, b2 = io2
        with graph.inserting_before(fc2_node):
            fused = graph.call_function(
                _strata_gelu_mlp_dispatch,
                args=(x_in, w1, b1, w2, b2),
            )
        fc2_node.replace_all_uses_with(fused)
        report.record("vit_fused_mlp")
    graph.eliminate_dead_code()


def _pass_rewrite_sdpa_and_norms(gm: fx.GraphModule, report: StrataCompileReport) -> None:
    """Rewrite `F.scaled_dot_product_attention`, `LayerNorm`, and `RMSNorm` to Strata CUDA kernels."""
    graph = gm.graph
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target is F.scaled_dot_product_attention:
            with graph.inserting_before(node):
                fused = graph.call_function(
                    _strata_sdpa_dispatch,
                    args=node.args,
                    kwargs=dict(node.kwargs),
                )
            node.replace_all_uses_with(fused)
            report.record("flash_attention_tc")
            continue

        if _is_rmsnorm_node(gm, node):
            if node.op == "call_function":
                x_in = node.args[0]
                w_in = node.args[2] if len(node.args) > 2 else node.kwargs.get("weight", None)
                eps = node.args[3] if len(node.args) > 3 else node.kwargs.get("eps", 1e-6)
                with graph.inserting_before(node):
                    fused = graph.call_function(
                        _strata_rmsnorm_dispatch,
                        args=(x_in, w_in, float(eps if eps is not None else 1e-6)),
                    )
                node.replace_all_uses_with(fused)
                report.record("rmsnorm")
            else:
                mod = _get_module(gm, node)
                if mod is not None and isinstance(node.target, str):
                    eps = getattr(mod, "eps", 1e-6)
                    with graph.inserting_before(node):
                        w_in = (
                            graph.get_attr(f"{node.target}.weight")
                            if getattr(mod, "weight", None) is not None
                            else None
                        )
                        fused = graph.call_function(
                            _strata_rmsnorm_dispatch,
                            args=(node.args[0], w_in, float(eps if eps is not None else 1e-6)),
                        )
                    node.replace_all_uses_with(fused)
                    report.record("rmsnorm")
            continue

        if _is_layernorm_node(gm, node):
            if node.op == "call_function":
                w_in = node.args[2] if len(node.args) > 2 else node.kwargs.get("weight", None)
                b_in = node.args[3] if len(node.args) > 3 else node.kwargs.get("bias", None)
                eps = node.args[4] if len(node.args) > 4 else node.kwargs.get("eps", 1e-5)
                if w_in is not None and b_in is not None:
                    with graph.inserting_before(node):
                        fused = graph.call_function(
                            _strata_layernorm_dispatch,
                            args=(node.args[0], w_in, b_in, float(eps)),
                        )
                    node.replace_all_uses_with(fused)
                    report.record("vit_layernorm")
            else:
                mod = _get_module(gm, node)
                if isinstance(mod, nn.LayerNorm) and mod.elementwise_affine and isinstance(node.target, str):
                    with graph.inserting_before(node):
                        w_in = graph.get_attr(f"{node.target}.weight")
                        b_in = graph.get_attr(f"{node.target}.bias")
                        fused = graph.call_function(
                            _strata_layernorm_dispatch,
                            args=(node.args[0], w_in, b_in, float(mod.eps)),
                        )
                    node.replace_all_uses_with(fused)
                    report.record("vit_layernorm")
    graph.eliminate_dead_code()


# ---------------------------------------------------------------------------
# Public `backend="strata"` Entrypoint & Registration
# ---------------------------------------------------------------------------
def strata_fx_backend(gm: fx.GraphModule, example_inputs: list[Any]) -> fx.GraphModule:
    """TorchDynamo compiler backend (`torch.compile(model, backend='strata')`)."""
    del example_inputs
    nodes_before = len(list(gm.graph.nodes))
    _LAST_REPORT.subgraphs_compiled += 1
    _LAST_REPORT.nodes_before += nodes_before

    # Ordered fusion pipeline: multi-op super-fusions first, then single-op kernel lowering.
    _pass_fuse_adaln(gm, _LAST_REPORT)
    _pass_fuse_convnext_dwconv7_ln(gm, _LAST_REPORT)
    _pass_fuse_bthd_sdpa(gm, _LAST_REPORT)
    _pass_fuse_swiglu_ffn(gm, _LAST_REPORT)
    _pass_fuse_standalone_swiglu(gm, _LAST_REPORT)
    _pass_fuse_gelu_mlp(gm, _LAST_REPORT)
    _pass_rewrite_sdpa_and_norms(gm, _LAST_REPORT)

    gm.graph.lint()
    gm.recompile()
    _LAST_REPORT.nodes_after += len(list(gm.graph.nodes))
    return gm


def register_strata_backend() -> bool:
    """Register `'strata'` with `torch._dynamo` so `torch.compile(m, backend='strata')` works."""
    try:
        import torch._dynamo as dynamo  # type: ignore[import-not-found]

        if "strata" not in dynamo.list_backends(exclude_tags=()):
            dynamo.register_backend(name="strata", compiler_fn=strata_fx_backend)
        return True
    except Exception:
        return False


def compile_model(model: nn.Module, **kwargs: Any) -> Any:
    """Convenience one-line wrapper: `torch.compile(model, backend='strata', **kwargs)`."""
    register_strata_backend()
    return torch.compile(model, backend="strata", **kwargs)
