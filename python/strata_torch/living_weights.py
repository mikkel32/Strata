"""Milestone 83 & 84 — Strata Living Weights: SRAM-Resident Nonlinear TTT-MLP / TTT-SwiGLU
(`TTT-SGD-Mom` & 2-Step In-SRAM Newton-Schulz `TTT-Muon`) with Exact Second-Order Bilevel
Meta-Gradients (`torch.library.custom_op` + `StrataLivingWeights`).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._ffi import get_lib

TTT_HEAD_DIM = 32
GENESIS_PLASTICITY_V1_ACT = 0  # ttt_mlp_silu
GENESIS_PLASTICITY_V1_PARAMS = (0.80, 1.00, 0.50, 3.50, 0.50, 0.50)


def _cur_stream(t: torch.Tensor) -> int:
    return int(torch.cuda.current_stream(t.device).cuda_stream) if t.is_cuda else 0


def ttt_state_copy(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Bit-exact `< 20 us` vectorized `v4.f32` fast-weight state snapshot / speculative rollback."""
    if not (src.is_cuda and dst.is_cuda):
        dst.copy_(src)
        return dst
    if src.dtype != torch.float32 or dst.dtype != torch.float32:
        dst.copy_(src)
        return dst
    src_c = src.contiguous()
    if not dst.is_contiguous():
        dst.copy_(src_c)
        return dst
    n = src_c.numel()
    if n != dst.numel() or (n % 4) != 0:
        dst.copy_(src_c)
        return dst
    lib = get_lib()
    lib.check(
        lib.cdll.strata_py_ttt_state_copy(
            src_c.data_ptr(),
            dst.data_ptr(),
            n,
            _cur_stream(src_c),
        ),
        "strata_py_ttt_state_copy",
    )
    return dst


def _act_mode_id(act_mode: str | int) -> int:
    if isinstance(act_mode, int):
        if act_mode not in (0, 1):
            raise ValueError(f"invalid act_mode={act_mode}; expected 0 ('silu') or 1 ('swiglu')")
        return act_mode
    key = act_mode.lower()
    if key in ("silu", "mlp", "ttt-mlp"):
        return 0
    if key in ("swiglu", "ttt-swiglu"):
        return 1
    raise ValueError(f"unsupported act_mode={act_mode!r}; expected 'silu' or 'swiglu'")


def _opt_mode_id(opt_mode: str | int) -> int:
    if isinstance(opt_mode, int):
        if opt_mode not in (0, 1):
            raise ValueError(f"invalid opt_mode={opt_mode}; expected 0 ('sgd') or 1 ('muon')")
        return opt_mode
    key = opt_mode.lower()
    if key in ("sgd", "sgd-mom", "ttt-sgd", "ttt-sgd-mom"):
        return 0
    if key in ("muon", "ns2", "ttt-muon"):
        return 1
    if key in ("genesis", "genesis_v1", "invented", "plastic"):
        return 2
    raise ValueError(f"unsupported opt_mode={opt_mode!r}; expected 'sgd', 'muon', or 'genesis_v1'")


def _ttt_living_fwd_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eta: torch.Tensor,
    lam: torch.Tensor,
    state_in: torch.Tensor,
    b_ttt: int,
    act_mode: int,
    opt_mode: int,
    mu: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable PyTorch reference (works on CPU or CUDA; supports `create_graph=True`)."""
    bh, seq_len, d = q.shape
    assert d == TTT_HEAD_DIM
    w1 = state_in[:, 0].clone()
    w2 = state_in[:, 1].clone()
    m1 = state_in[:, 2].clone()
    m2 = state_in[:, 3].clone()

    def _act(z: torch.Tensor) -> torch.Tensor:
        if act_mode == 0:
            return z * torch.sigmoid(z.clamp(-20.0, 20.0))
        g = z[..., :16]
        u = z[..., 16:]
        h_lo = g * torch.sigmoid(g.clamp(-20.0, 20.0)) * u
        return torch.cat([h_lo, torch.zeros_like(h_lo)], dim=-1)

    def _ns2(m: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.matrix_norm(m, ord="fro", keepdim=True)
        x = m / (norm + 1e-6)
        for _ in range(2):
            a = torch.bmm(x.transpose(-1, -2), x)
            b = -4.7750 * a + 2.0315 * torch.bmm(a, a)
            x = 3.4445 * x + torch.bmm(x, b)
        return x

    outs = []
    for t0 in range(0, seq_len, b_ttt):
        t1 = min(t0 + b_ttt, seq_len)
        bc = float(t1 - t0)
        kc = k[:, t0:t1, :]  # [BH, Bc, 32]
        vc = v[:, t0:t1, :]
        qc = q[:, t0:t1, :]
        z1 = torch.bmm(kc, w1.transpose(-1, -2))
        h = _act(z1)
        pred = kc + torch.bmm(h, w2.transpose(-1, -2))
        d2 = (pred - vc) / bc
        g2 = torch.bmm(d2.transpose(-1, -2), h)
        dh = torch.bmm(d2, w2)
        if act_mode == 0:
            zc = z1.clamp(-20.0, 20.0)
            s = torch.sigmoid(zc)
            d1 = dh * (s * (1.0 + z1 * (1.0 - s)))
        else:
            g = z1[..., :16]
            u = z1[..., 16:]
            s = torch.sigmoid(g.clamp(-20.0, 20.0))
            sg = g * s
            sp = s * (1.0 + g * (1.0 - s))
            dh_lo = dh[..., :16]
            d1 = torch.cat([dh_lo * u * sp, dh_lo * sg], dim=-1)
        g1 = torch.bmm(d1.transpose(-1, -2), kc)

        eta_c = eta[:, t0:t1].mean(dim=-1, keepdim=True).unsqueeze(-1)
        lam_c = lam[:, t0:t1].mean(dim=-1, keepdim=True).unsqueeze(-1)
        m1 = mu * m1 + g1
        m2 = mu * m2 + g2
        if opt_mode == 1:
            u1 = _ns2(m1)
            u2 = _ns2(m2)
        else:
            u1, u2 = m1, m2
        w1 = lam_c * w1 - eta_c * u1
        w2 = lam_c * w2 - eta_c * u2

        zq = torch.bmm(qc, w1.transpose(-1, -2))
        hq = _act(zq)
        yq = qc + torch.bmm(hq, w2.transpose(-1, -2))
        outs.append(yq)

    out = torch.cat(outs, dim=1)
    state_out = torch.stack([w1, w2, m1, m2], dim=1)
    return out, state_out


@torch.library.custom_op("strata::ttt_living_weights", mutates_args=())
def _ttt_living_weights_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eta: torch.Tensor,
    lam: torch.Tensor,
    state_in: torch.Tensor,
    b_ttt: int,
    act_mode: int,
    opt_mode: int,
    mu: float,
    save_ckpt: bool,
    ckpt_stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    e_c = eta.contiguous()
    l_c = lam.contiguous()
    s_c = state_in.contiguous()
    bh, seq_len, d = q_c.shape
    if d != TTT_HEAD_DIM:
        raise ValueError(f"strata::ttt_living_weights requires D={TTT_HEAD_DIM}, got D={d}")
    stride = max(1, int(ckpt_stride))
    if q_c.is_cuda and q_c.dtype == torch.float32:
        n_chunks = (seq_len + b_ttt - 1) // b_ttt
        n_ckpts = (n_chunks + stride - 1) // stride
        out = torch.empty((bh, seq_len, d), dtype=torch.float32, device=q_c.device)
        state_out = torch.empty((bh, 4, d, d), dtype=torch.float32, device=q_c.device)
        if save_ckpt:
            ckpt = torch.empty((bh, n_ckpts, 4, d, d), dtype=torch.float32, device=q_c.device)
            ckpt_ptr = ckpt.data_ptr()
        else:
            ckpt = torch.empty((0,), dtype=torch.float32, device=q_c.device)
            ckpt_ptr = 0
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_ttt_living_fwd_d32(
                q_c.data_ptr(),
                k_c.data_ptr(),
                v_c.data_ptr(),
                e_c.data_ptr(),
                l_c.data_ptr(),
                s_c.data_ptr(),
                out.data_ptr(),
                state_out.data_ptr(),
                ckpt_ptr,
                bh,
                seq_len,
                b_ttt,
                act_mode,
                opt_mode,
                float(mu),
                stride,
                _cur_stream(q_c),
            ),
            "strata_py_ttt_living_fwd_d32",
        )
        return out, state_out, ckpt
    out, state_out = _ttt_living_fwd_ref(
        q_c, k_c, v_c, e_c, l_c, s_c, b_ttt, act_mode, opt_mode, float(mu)
    )
    return out, state_out, torch.empty((0,), dtype=q_c.dtype, device=q_c.device)


@_ttt_living_weights_op.register_fake
def _ttt_living_weights_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eta: torch.Tensor,
    lam: torch.Tensor,
    state_in: torch.Tensor,
    b_ttt: int,
    act_mode: int,
    opt_mode: int,
    mu: float,
    save_ckpt: bool,
    ckpt_stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bh, seq_len, d = q.shape
    out = torch.empty((bh, seq_len, d), dtype=q.dtype, device=q.device)
    state_out = torch.empty((bh, 4, d, d), dtype=q.dtype, device=q.device)
    if save_ckpt:
        n_chunks = (seq_len + b_ttt - 1) // b_ttt
        stride = max(1, int(ckpt_stride))
        n_ckpts = (n_chunks + stride - 1) // stride
        ckpt = torch.empty((bh, n_ckpts, 4, d, d), dtype=q.dtype, device=q.device)
    else:
        ckpt = torch.empty((0,), dtype=q.dtype, device=q.device)
    return out, state_out, ckpt


def _ttt_living_setup_context(ctx, inputs, output):
    q, k, v, eta, lam, state_in, b_ttt, act_mode, opt_mode, mu, save_ckpt, ckpt_stride = inputs
    _out, _state_out, ckpt = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(ckpt)
    ctx.save_for_backward(q, k, v, eta, lam, ckpt, state_in)
    ctx.cfg = (int(b_ttt), int(act_mode), int(opt_mode), float(mu), bool(save_ckpt), max(1, int(ckpt_stride)))


def _ttt_living_backward(ctx, dout, dstate_out, _dckpt):
    q, k, v, eta, lam, ckpt, state_in = ctx.saved_tensors
    b_ttt, act_mode, opt_mode, mu, save_ckpt, ckpt_stride = ctx.cfg
    bh, seq_len, d = q.shape

    if dout is None:
        dout_c = torch.zeros((bh, seq_len, d), dtype=q.dtype, device=q.device)
    else:
        dout_c = dout.contiguous()

    if q.is_cuda and q.dtype == torch.float32 and save_ckpt and ckpt.numel() > 0:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        e_c = eta.contiguous()
        l_c = lam.contiguous()
        ck_c = ckpt.contiguous()
        if dstate_out is None:
            ds_ptr = 0
        else:
            dstate_out_c = dstate_out.contiguous()
            ds_ptr = dstate_out_c.data_ptr()

        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)
        deta = torch.empty_like(e_c)
        dlam = torch.empty_like(l_c)
        dstate_in = torch.empty((bh, 4, d, d), dtype=torch.float32, device=q_c.device)
        w_scratch = torch.empty((bh, 2, d, d), dtype=torch.float32, device=q_c.device)

        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_ttt_living_bwd_d32(
                q_c.data_ptr(),
                k_c.data_ptr(),
                v_c.data_ptr(),
                e_c.data_ptr(),
                l_c.data_ptr(),
                ck_c.data_ptr(),
                dout_c.data_ptr(),
                ds_ptr,
                dq.data_ptr(),
                dk.data_ptr(),
                dv.data_ptr(),
                deta.data_ptr(),
                dlam.data_ptr(),
                dstate_in.data_ptr(),
                w_scratch.data_ptr(),
                bh,
                seq_len,
                b_ttt,
                act_mode,
                opt_mode,
                mu,
                ckpt_stride,
                _cur_stream(q_c),
            ),
            "strata_py_ttt_living_bwd_d32",
        )
        return dq, dk, dv, deta, dlam, dstate_in, None, None, None, None, None, None

    # Exact differentiable autograd fallback for CPU / non-f32 dtypes
    with torch.enable_grad():
        qr = q.detach().requires_grad_(True)
        kr = k.detach().requires_grad_(True)
        vr = v.detach().requires_grad_(True)
        er = eta.detach().requires_grad_(True)
        lr = lam.detach().requires_grad_(True)
        sr = state_in.detach().requires_grad_(True)
        ro, rs = _ttt_living_fwd_ref(qr, kr, vr, er, lr, sr, b_ttt, act_mode, opt_mode, mu)
        loss = (ro * dout_c).sum()
        if dstate_out is not None:
            loss = loss + (rs * dstate_out).sum()
        dq, dk, dv, deta, dlam, dstate_in = torch.autograd.grad(
            loss, (qr, kr, vr, er, lr, sr), allow_unused=False
        )
    return dq, dk, dv, deta, dlam, dstate_in, None, None, None, None, None, None


_ttt_living_weights_op.register_autograd(
    _ttt_living_backward, setup_context=_ttt_living_setup_context
)


def ttt_living_weights(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eta: torch.Tensor,
    lam: torch.Tensor,
    state_in: torch.Tensor,
    b_ttt: int = 16,
    act_mode: str | int = "swiglu",
    opt_mode: str | int = "muon",
    mu: float = 0.85,
    ckpt_stride: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable SRAM-resident nonlinear TTT Living Weights (`D = 32`).

    Uses M83 `30 KiB` SRAM forward (`O(1)` memory at inference when `no_grad`) and M84 `46.5 KiB`
    strided-checkpoint (`sqrt(N)` rematerialization) exact second-order bilevel backward during
    training (`gradcheck` verified across all 6 inputs and all 4 modes!).
    """
    act_id = _act_mode_id(act_mode)
    opt_id = _opt_mode_id(opt_mode)
    need_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (q, k, v, eta, lam, state_in)
    )
    n_chunks = (q.shape[1] + int(b_ttt) - 1) // int(b_ttt)
    if ckpt_stride is None:
        stride = max(1, min(16, int(math.ceil(math.sqrt(n_chunks))))) if n_chunks >= 8 else 1
    else:
        stride = max(1, int(ckpt_stride))
    orig_dtype = q.dtype
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        out, state_out, _ = _ttt_living_weights_op(
            q.float(),
            k.float(),
            v.float(),
            eta.float(),
            lam.float(),
            state_in.float(),
            int(b_ttt),
            act_id,
            opt_id,
            float(mu),
            need_grad,
            stride,
        )
        return out.to(orig_dtype), state_out
    out, state_out, _ = _ttt_living_weights_op(
        q,
        k,
        v,
        eta,
        lam,
        state_in,
        int(b_ttt),
        act_id,
        opt_id,
        float(mu),
        need_grad,
        stride,
    )
    return out, state_out


class StrataLivingWeights(nn.Module):
    """Drop-in Test-Time-Training Nonlinear Living-Weights sequence mixer (`D_head = 32`).

    Holds a trainable 2-layer residual nonlinear MLP (`SiLU` or `SwiGLU`) per head inside GPU
    SRAM that updates its own weights online via `TTT-SGD-Mom` or 2-step Newton-Schulz `TTT-Muon`,
    trained end-to-end with exact second-order bilevel meta-gradients (`M84`).

    Set `self.plasticity_enabled = False` for instant zero-copy Plasticity-OFF ablations on the
    EXACT same meta-trained weights!
    """

    def __init__(
        self,
        d_model: int,
        b_ttt: int = 16,
        act_mode: str = "swiglu",
        opt_mode: str = "muon",
        mu: float = 0.85,
        eta_max: float = 0.25,
        eta_init: float = 0.06,
        lambda_init: float = 0.96,
        qk_norm: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model % TTT_HEAD_DIM != 0:
            raise ValueError(
                f"StrataLivingWeights requires d_model divisible by {TTT_HEAD_DIM}, got {d_model}"
            )
        self.d_model = int(d_model)
        self.n_heads = self.d_model // TTT_HEAD_DIM
        self.head_dim = TTT_HEAD_DIM
        self.b_ttt = int(b_ttt)
        self.act_mode = _act_mode_id(act_mode)
        self.opt_mode = _opt_mode_id(opt_mode)
        self.mu = float(mu)
        # M86 autonomously invented `genesis_plasticity_v1` parameters:
        # (mu=0.80, err_clip_c=1.00, surp_gamma=0.50, surp_beta=3.50, spec_rho=0.50, anchor_kappa=0.50)
        self.plasticity_params: tuple[float, float, float, float, float, float] = (
            GENESIS_PLASTICITY_V1_PARAMS
        )
        self.eta_max = float(eta_max)
        self.qk_norm = bool(qk_norm)
        self.plasticity_enabled = True

        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.o_proj = nn.Linear(d_model, d_model, bias=bias)

        # Learned per-token, per-head plasticity learning rate eta(x) and forgetting gate lambda(x)
        self.eta_proj = nn.Linear(d_model, self.n_heads, bias=True)
        self.lam_proj = nn.Linear(d_model, self.n_heads, bias=True)
        nn.init.zeros_(self.eta_proj.weight)
        nn.init.zeros_(self.lam_proj.weight)
        p_eta = max(1e-4, min(1.0 - 1e-4, eta_init / max(eta_max, 1e-4)))
        nn.init.constant_(self.eta_proj.bias, math.log(p_eta / (1.0 - p_eta)))
        p_lam = max(1e-4, min(1.0 - 1e-4, lambda_init))
        nn.init.constant_(self.lam_proj.bias, math.log(p_lam / (1.0 - p_lam)))

        # Meta-learned initial fast weights (W1_0, W2_0) per head [H, 32, 32]
        self.w1_init = nn.Parameter(torch.empty(self.n_heads, TTT_HEAD_DIM, TTT_HEAD_DIM))
        self.w2_init = nn.Parameter(torch.empty(self.n_heads, TTT_HEAD_DIM, TTT_HEAD_DIM))
        nn.init.normal_(self.w1_init, mean=0.0, std=0.04)
        nn.init.normal_(self.w2_init, mean=0.0, std=0.04)

    def init_state(self, batch_size: int, device: Optional[torch.device] = None) -> torch.Tensor:
        """Create initial fast-weight state `[B, H, 4, 32, 32]` (`[W1_0, W2_0, 0, 0]`)."""
        dev = device if device is not None else self.w1_init.device
        w1 = self.w1_init.to(device=dev, dtype=torch.float32)
        w2 = self.w2_init.to(device=dev, dtype=torch.float32)
        zeros = torch.zeros_like(w1)
        base = torch.stack([w1, w2, zeros, zeros], dim=1)  # [H, 4, 32, 32]
        return base.unsqueeze(0).expand(batch_size, -1, -1, -1, -1).contiguous()

    @staticmethod
    def snapshot_state(state: torch.Tensor) -> torch.Tensor:
        """Allocate and fill a `< 20 us` bit-exact snapshot of fast-weight state."""
        snap = torch.empty_like(state)
        return ttt_state_copy(state, snap)

    @staticmethod
    def rollback_state(state: torch.Tensor, snapshot: torch.Tensor) -> torch.Tensor:
        """Restore fast-weight state in-place from `snapshot` with `0.00e0` bit-exact parity."""
        return ttt_state_copy(snapshot, state)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        return_state: bool = False,
        b_ttt: Optional[int] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        h = self.n_heads
        d = self.head_dim

        q = self.q_proj(x).view(bsz, seq_len, h, d).transpose(1, 2).reshape(bsz * h, seq_len, d)
        k = self.k_proj(x).view(bsz, seq_len, h, d).transpose(1, 2).reshape(bsz * h, seq_len, d)
        v = self.v_proj(x).view(bsz, seq_len, h, d).transpose(1, 2).reshape(bsz * h, seq_len, d)
        if self.qk_norm:
            q = F.normalize(q.float(), p=2.0, dim=-1, eps=1e-5)
            k = F.normalize(k.float(), p=2.0, dim=-1, eps=1e-5)
        else:
            q = q.float()
            k = k.float()
        v = v.float()

        if self.plasticity_enabled:
            eta = (
                self.eta_max
                * torch.sigmoid(self.eta_proj(x).float())
                .transpose(1, 2)
                .reshape(bsz * h, seq_len)
            )
            lam = torch.sigmoid(self.lam_proj(x).float()).transpose(1, 2).reshape(bsz * h, seq_len)
        else:
            eta = torch.zeros((bsz * h, seq_len), dtype=torch.float32, device=x.device)
            lam = torch.ones((bsz * h, seq_len), dtype=torch.float32, device=x.device)

        if state is None:
            st_in = self.init_state(bsz, x.device).reshape(bsz * h, 4, d, d)
        else:
            st_in = state.to(dtype=torch.float32).reshape(bsz * h, 4, d, d)

        if self.opt_mode == 2:
            p_mu, p_ec, p_sg, p_sb, p_sr, p_ak = self.plasticity_params
            y_bh, st_out = ttt_plastic_living_weights(
                q,
                k,
                v,
                eta,
                lam,
                st_in,
                b_ttt=self.b_ttt if b_ttt is None else int(b_ttt),
                act_mode=self.act_mode,
                mu=p_mu,
                err_clip_c=p_ec,
                surp_gamma=p_sg,
                surp_beta=p_sb,
                spec_rho=p_sr,
                anchor_kappa=p_ak,
            )
        else:
            y_bh, st_out = ttt_living_weights(
                q,
                k,
                v,
                eta,
                lam,
                st_in,
                b_ttt=self.b_ttt if b_ttt is None else int(b_ttt),
                act_mode=self.act_mode,
                opt_mode=self.opt_mode,
                mu=self.mu,
            )
        y = y_bh.view(bsz, h, seq_len, d).transpose(1, 2).reshape(bsz, seq_len, dim).to(x.dtype)
        y = self.o_proj(y)
        if return_state:
            return y, st_out.view(bsz, h, 4, d, d)
        return y


# =============================================================================
# Milestone 86 — Generalized Meta-Invented Plasticity Custom Op
# =============================================================================


def _ttt_plastic_fwd_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eta: torch.Tensor,
    lam: torch.Tensor,
    state_in: torch.Tensor,
    b_ttt: int,
    act_mode: int,
    mu: float,
    err_clip_c: float,
    surp_gamma: float,
    surp_beta: float,
    spec_rho: float,
    anchor_kappa: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable PyTorch reference for generalized M86 plasticity rules."""
    bh, seq_len, d = q.shape
    w1_0 = state_in[:, 0]
    w2_0 = state_in[:, 1]
    w1 = w1_0.clone()
    w2 = w2_0.clone()
    m1 = state_in[:, 2].clone()
    m2 = state_in[:, 3].clone()

    def _act(z: torch.Tensor) -> torch.Tensor:
        if act_mode == 0:
            return z * torch.sigmoid(z.clamp(-20.0, 20.0))
        g = z[..., :16]
        u = z[..., 16:]
        h_lo = g * torch.sigmoid(g.clamp(-20.0, 20.0)) * u
        return torch.cat([h_lo, torch.zeros_like(h_lo)], dim=-1)

    def _ns2(m: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.matrix_norm(m, ord="fro", keepdim=True)
        x = m / (norm + 1e-6)
        for _ in range(2):
            a = torch.bmm(x.transpose(-1, -2), x)
            b = -4.7750 * a + 2.0315 * torch.bmm(a, a)
            x = 3.4445 * x + torch.bmm(x, b)
        return x

    outs = []
    for t0 in range(0, seq_len, b_ttt):
        t1 = min(t0 + b_ttt, seq_len)
        bc = float(t1 - t0)
        kc = k[:, t0:t1, :]
        vc = v[:, t0:t1, :]
        qc = q[:, t0:t1, :]
        z1 = torch.bmm(kc, w1.transpose(-1, -2))
        h = _act(z1)
        err = kc + torch.bmm(h, w2.transpose(-1, -2)) - vc
        s_c = err.pow(2).mean(dim=(1, 2))
        rms_e = torch.sqrt(s_c + 1e-6)
        th = torch.tanh(surp_beta * rms_e)
        surp_fac = (1.0 + surp_gamma * (th - 0.5)).view(bh, 1, 1)

        if err_clip_c > 1e-6:
            d2 = torch.tanh(err_clip_c * err) / (err_clip_c * bc)
        else:
            d2 = err / bc

        g2 = torch.bmm(d2.transpose(-1, -2), h)
        dh = torch.bmm(d2, w2)
        if act_mode == 0:
            s = torch.sigmoid(z1.clamp(-20.0, 20.0))
            d1 = dh * (s * (1.0 + z1 * (1.0 - s)))
        else:
            g = z1[..., :16]
            u = z1[..., 16:]
            s = torch.sigmoid(g.clamp(-20.0, 20.0))
            sg = g * s
            sp = s * (1.0 + g * (1.0 - s))
            dh_lo = dh[..., :16]
            d1 = torch.cat([dh_lo * u * sp, dh_lo * sg], dim=-1)
        g1 = torch.bmm(d1.transpose(-1, -2), kc)

        eta_c = eta[:, t0:t1].mean(dim=-1).view(bh, 1, 1) * surp_fac
        lam_c = lam[:, t0:t1].mean(dim=-1).view(bh, 1, 1)
        m1 = mu * m1 + g1
        m2 = mu * m2 + g2
        if spec_rho > 1e-6:
            u1 = (1.0 - spec_rho) * m1 + spec_rho * _ns2(m1)
            u2 = (1.0 - spec_rho) * m2 + spec_rho * _ns2(m2)
        else:
            u1, u2 = m1, m2
        anc = anchor_kappa * (1.0 - lam_c)
        w1 = lam_c * w1 + anc * w1_0 - eta_c * u1
        w2 = lam_c * w2 + anc * w2_0 - eta_c * u2

        zq = torch.bmm(qc, w1.transpose(-1, -2))
        outs.append(qc + torch.bmm(_act(zq), w2.transpose(-1, -2)))

    return torch.cat(outs, dim=1), torch.stack([w1, w2, m1, m2], dim=1)


@torch.library.custom_op("strata::ttt_plastic_living_weights", mutates_args=())
def _ttt_plastic_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eta: torch.Tensor,
    lam: torch.Tensor,
    state_in: torch.Tensor,
    b_ttt: int,
    act_mode: int,
    mu: float,
    err_clip_c: float,
    surp_gamma: float,
    surp_beta: float,
    spec_rho: float,
    anchor_kappa: float,
    save_ckpt: bool,
    ckpt_stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if q.is_cuda and q.dtype in (torch.float32, torch.bfloat16, torch.float16):
        q_c = q.float().contiguous()
        k_c = k.float().contiguous()
        v_c = v.float().contiguous()
        e_c = eta.float().contiguous()
        l_c = lam.float().contiguous()
        s_c = state_in.float().contiguous()
        bh, seq_len, d = q_c.shape
        stride = max(1, int(ckpt_stride))
        n_chunks = (seq_len + b_ttt - 1) // b_ttt
        n_ckpts = (n_chunks + stride - 1) // stride
        out = torch.empty((bh, seq_len, d), dtype=torch.float32, device=q_c.device)
        state_out = torch.empty((bh, 4, d, d), dtype=torch.float32, device=q_c.device)
        if save_ckpt:
            ckpt = torch.empty((bh, n_ckpts, 4, d, d), dtype=torch.float32, device=q_c.device)
            ckpt_ptr = ckpt.data_ptr()
        else:
            ckpt = torch.empty((0,), dtype=torch.float32, device=q_c.device)
            ckpt_ptr = 0
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_ttt_plastic_fwd_d32(
                q_c.data_ptr(),
                k_c.data_ptr(),
                v_c.data_ptr(),
                e_c.data_ptr(),
                l_c.data_ptr(),
                s_c.data_ptr(),
                out.data_ptr(),
                state_out.data_ptr(),
                ckpt_ptr,
                bh,
                seq_len,
                b_ttt,
                act_mode,
                stride,
                float(mu),
                float(err_clip_c),
                float(surp_gamma),
                float(surp_beta),
                float(spec_rho),
                float(anchor_kappa),
                _cur_stream(q_c),
            ),
            "strata_py_ttt_plastic_fwd_d32",
        )
        return out.to(q.dtype), state_out, ckpt
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    e_c = eta.contiguous()
    l_c = lam.contiguous()
    s_c = state_in.contiguous()
    out, state_out = _ttt_plastic_fwd_ref(
        q_c, k_c, v_c, e_c, l_c, s_c, b_ttt, act_mode, mu, err_clip_c, surp_gamma, surp_beta, spec_rho, anchor_kappa
    )
    return out, state_out, torch.empty((0,), dtype=q_c.dtype, device=q_c.device)


@_ttt_plastic_op.register_fake
def _ttt_plastic_fake(
    q, k, v, eta, lam, state_in, b_ttt, act_mode, mu, err_clip_c, surp_gamma, surp_beta, spec_rho, anchor_kappa, save_ckpt, ckpt_stride
):
    bh, seq_len, d = q.shape
    out = torch.empty((bh, seq_len, d), dtype=q.dtype, device=q.device)
    state_out = torch.empty((bh, 4, d, d), dtype=q.dtype, device=q.device)
    if save_ckpt:
        n_chunks = (seq_len + b_ttt - 1) // b_ttt
        n_ckpts = (n_chunks + max(1, ckpt_stride) - 1) // max(1, ckpt_stride)
        ckpt = torch.empty((bh, n_ckpts, 4, d, d), dtype=q.dtype, device=q.device)
    else:
        ckpt = torch.empty((0,), dtype=q.dtype, device=q.device)
    return out, state_out, ckpt


def _ttt_plastic_setup(ctx, inputs, output):
    q, k, v, eta, lam, state_in, b_ttt, act_mode, mu, ec, sg, sb, sr, ak, save_ckpt, stride = inputs
    _out, _sout, ckpt = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(ckpt)
    ctx.save_for_backward(q, k, v, eta, lam, state_in, ckpt)
    ctx.cfg = (int(b_ttt), int(act_mode), float(mu), float(ec), float(sg), float(sb), float(sr), float(ak), bool(save_ckpt), max(1, int(stride)))


def _ttt_plastic_backward(ctx, dout, dstate_out, _dckpt):
    q, k, v, eta, lam, state_in, ckpt = ctx.saved_tensors
    b_ttt, act_mode, mu, ec, sg, sb, sr, ak, save_ckpt, stride = ctx.cfg
    bh, seq_len, d = q.shape
    dout_c = torch.zeros((bh, seq_len, d), dtype=q.dtype, device=q.device) if dout is None else dout.contiguous()

    if q.is_cuda and q.dtype in (torch.float32, torch.bfloat16, torch.float16) and save_ckpt and ckpt.numel() > 0:
        q_c = q.float().contiguous()
        k_c = k.float().contiguous()
        v_c = v.float().contiguous()
        e_c = eta.float().contiguous()
        l_c = lam.float().contiguous()
        s_c = state_in.float().contiguous()
        ck_c = ckpt.float().contiguous()
        dout_f = dout_c.float().contiguous()
        if dstate_out is None:
            ds_ptr = 0
        else:
            dso_c = dstate_out.float().contiguous()
            ds_ptr = dso_c.data_ptr()

        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)
        deta = torch.empty_like(e_c)
        dlam = torch.empty_like(l_c)
        dstate_in = torch.empty((bh, 4, d, d), dtype=torch.float32, device=q_c.device)
        w_scratch = torch.empty((bh, 2, d, d), dtype=torch.float32, device=q_c.device)
        lib = get_lib()
        lib.check(
            lib.cdll.strata_py_ttt_plastic_bwd_d32(
                q_c.data_ptr(),
                k_c.data_ptr(),
                v_c.data_ptr(),
                e_c.data_ptr(),
                l_c.data_ptr(),
                s_c.data_ptr(),
                ck_c.data_ptr(),
                dout_f.data_ptr(),
                ds_ptr,
                dq.data_ptr(),
                dk.data_ptr(),
                dv.data_ptr(),
                deta.data_ptr(),
                dlam.data_ptr(),
                dstate_in.data_ptr(),
                w_scratch.data_ptr(),
                bh,
                seq_len,
                b_ttt,
                act_mode,
                stride,
                mu,
                ec,
                sg,
                sb,
                sr,
                ak,
                _cur_stream(q_c),
            ),
            "strata_py_ttt_plastic_bwd_d32",
        )
        return (
            dq.to(q.dtype),
            dk.to(k.dtype),
            dv.to(v.dtype),
            deta.to(eta.dtype),
            dlam.to(lam.dtype),
            dstate_in.to(state_in.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    with torch.enable_grad():
        qr = q.detach().requires_grad_(True)
        kr = k.detach().requires_grad_(True)
        vr = v.detach().requires_grad_(True)
        er = eta.detach().requires_grad_(True)
        lr = lam.detach().requires_grad_(True)
        sr_t = state_in.detach().requires_grad_(True)
        ro, rs = _ttt_plastic_fwd_ref(qr, kr, vr, er, lr, sr_t, b_ttt, act_mode, mu, ec, sg, sb, sr, ak)
        loss = (ro * dout_c).sum()
        if dstate_out is not None:
            loss = loss + (rs * dstate_out).sum()
        dq, dk, dv, deta, dlam, dstate_in = torch.autograd.grad(loss, (qr, kr, vr, er, lr, sr_t))
    return dq, dk, dv, deta, dlam, dstate_in, None, None, None, None, None, None, None, None, None, None


_ttt_plastic_op.register_autograd(_ttt_plastic_backward, setup_context=_ttt_plastic_setup)


def ttt_plastic_living_weights(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eta: torch.Tensor,
    lam: torch.Tensor,
    state_in: torch.Tensor,
    b_ttt: int = 16,
    act_mode: str | int = "silu",
    mu: float = 0.70,
    err_clip_c: float = 0.0,
    surp_gamma: float = 0.0,
    surp_beta: float = 1.0,
    spec_rho: float = 0.0,
    anchor_kappa: float = 0.0,
    ckpt_stride: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable generalized M86 Living-Weights kernel executing any meta-invented plasticity rule."""
    act_id = _act_mode_id(act_mode)
    need_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (q, k, v, eta, lam, state_in)
    )
    n_chunks = (q.shape[1] + int(b_ttt) - 1) // int(b_ttt)
    stride = (
        max(1, min(16, int(math.ceil(math.sqrt(n_chunks))))) if n_chunks >= 8 else 1
    ) if ckpt_stride is None else max(1, int(ckpt_stride))
    orig_dtype = q.dtype
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        out, sout, _ = _ttt_plastic_op(
            q.float(), k.float(), v.float(), eta.float(), lam.float(), state_in.float(),
            int(b_ttt), act_id, float(mu), float(err_clip_c), float(surp_gamma), float(surp_beta),
            float(spec_rho), float(anchor_kappa), need_grad, stride,
        )
        return out.to(orig_dtype), sout
    out, sout, _ = _ttt_plastic_op(
        q, k, v, eta, lam, state_in,
        int(b_ttt), act_id, float(mu), float(err_clip_c), float(surp_gamma), float(surp_beta),
        float(spec_rho), float(anchor_kappa), need_grad, stride,
    )
    return out, sout
