"""Strata zero-copy CUDA & PyTorch (`torch.library.custom_op`) extension package."""

from ._ffi import StrataLib, StrataRuntimeError, find_library_path, get_lib
from .ops import (
    TORCH_OPS_REGISTERED,
    CompiledStrataModule,
    CudaBuffer,
    compile,
    f32_to_half_ptrs,
    flash_attn_bwd_ptrs,
    flash_attn_fwd_ptrs,
    flash_attn_tc_bwd_ptrs,
    flash_attn_tc_fwd_ptrs,
    fused_swiglu_tc_ptrs,
    gated_recurrence_bwd_ptrs,
    gated_recurrence_fwd_ptrs,
    gemm_tc_128x128_ptrs,
    gemm_tc_splitk_ptrs,
    jagged_bitcos_moe_bwd_ptrs,
    jagged_bitcos_moe_fwd_ptrs,
    jagged_t158_moe_fwd_ptrs,
    pack_bitcos_blocked_np,
    pack_t158_ptrs,
    t158_linear_bwd_ptrs,
    t158_linear_fwd_ptrs,
)

__all__ = [
    "CompiledStrataModule",
    "CudaBuffer",
    "StrataLib",
    "StrataRuntimeError",
    "TORCH_OPS_REGISTERED",
    "compile",
    "f32_to_half_ptrs",
    "find_library_path",
    "flash_attn_bwd_ptrs",
    "flash_attn_fwd_ptrs",
    "flash_attn_tc_bwd_ptrs",
    "flash_attn_tc_fwd_ptrs",
    "fused_swiglu_tc_ptrs",
    "gated_recurrence_bwd_ptrs",
    "gated_recurrence_fwd_ptrs",
    "gemm_tc_128x128_ptrs",
    "gemm_tc_splitk_ptrs",
    "get_lib",
    "jagged_bitcos_moe_bwd_ptrs",
    "jagged_bitcos_moe_fwd_ptrs",
    "jagged_t158_moe_fwd_ptrs",
    "pack_bitcos_blocked_np",
    "pack_t158_ptrs",
    "t158_linear_bwd_ptrs",
    "t158_linear_fwd_ptrs",
]

if TORCH_OPS_REGISTERED:
    from .ops import (
        flash_attention,
        flash_attention_tc,
        fused_swiglu,
        gated_recurrence,
        jagged_bitcos_moe,
    jagged_bitcos_moe_ste,
        jagged_t158_moe,
        t158_linear,
    )

    __all__ += [
        "flash_attention",
        "flash_attention_tc",
        "fused_swiglu",
        "gated_recurrence",
        "jagged_bitcos_moe",
    "jagged_bitcos_moe_ste",
        "jagged_t158_moe",
        "t158_linear",
    ]
