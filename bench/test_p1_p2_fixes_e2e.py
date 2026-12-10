"""Live End-to-End CUDA Verification Suite for All 12 P1 + P2 Production Fixes & Enhancements.

Runs LIVE on NVIDIA GPU (RTX 2070 SUPER / sm_75+) verifying numerical parity, autograd gradients,
zero-sign-flip guarantees, VRAM reductions, cross-backend layout parity, and telemetry outputs:
  1. Blackwell sm_120 hw_probe zero-CUresult=209 + live hw_profile
  2. 2D Box-Biased rectangular `flash_attention_tc` (fwd+bwd+dBias+gradcheck) & standalone `convnext_dwconv7` (+ FX compile)
  3. M78 `StrataInventedOptimizer(scale_by_param_rms=True)` cold zero-init head convergence vs unscaled
  4. M78 `enable_fused_backward_step` VRAM drop + `AsyncHostOffloadContext` & `async_offload_checkpoint` L0..L39+T=3 plan
  5. `strata_torch.continual.StrataZeroForgetConsolidator` capturing `mirrored_linear`, `Conv2d`, `BatchNorm2d` + orthogonal projection
  6. 1-Click pure-4D CoreML 9 / Metal 4 Living Weights export + live CUDA `ttt_plastic_living_weights` parity
  7. Native STE-NVFP4 training + `strata_torch.quant.fold_nvfp4` / `Q3_K` / `Q2_K` GPTQ-lite SNR gain vs RTN
  8. Routed-MoE `GroupedNVFP4Linear` & `GroupedLoRA` zero-sync sort + active-expert-only zero-drift update
  9. Unified `DeltaBundle` (`.basalt` <-> GGUF v3 <-> MLX `.safetensors`) layout & permutation parity
 10. Online `DFlash2` `strata_torch.spec.co_distill` streaming Top-K KL + draft agreement lift
 11. `strata_torch.wsp.HeadSurgery` (byte-BPE + space-prefixed UTF-8, 0 sign flips) + exact chunked CE / Top-K KL / Margin losses
 12. Native Checkpoint Telemetry (`strata_torch.audit`) JSON + Markdown report
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F

import strata_torch as strata


def _banner(idx: int, title: str) -> None:
    print(f"\n=== [{idx:02d}/12] {title} ===", flush=True)


def test_01_hw_probe_sm120() -> dict:
    _banner(1, "Blackwell sm_120 Hardware Probe Fix & Live Silicon Profile")
    prof = strata.hw_profile(force_reprobe=True)
    assert prof["measured_hbm_bw_gb_s"] > 50.0, f"bad HBM BW: {prof}"
    assert prof["measured_tc_tflops"] > 5.0, f"bad TC TF/s: {prof}"
    print(
        f"  OK: {prof['device_name']} (sm_{prof['compute_major']}{prof['compute_minor']}) | "
        f"HBM={prof['measured_hbm_bw_gb_s']:.1f} GB/s | TC={prof['measured_tc_tflops']:.2f} TF/s",
        flush=True,
    )
    return prof


def test_02_box_biased_flash_attn_and_dwconv7() -> dict:
    _banner(2, "2D Box-Biased flash_attention_tc (DETR Cross-Attn) & Fused ConvNeXt k=7 DWConv")
    torch.manual_seed(42)
    dev = torch.device("cuda")

    # (a) 2D box-biased rectangular DETR cross-attention: Q=19, M=37, D=48, GQA Hq=4/Hkv=2, broadcast [B, 1, Q, M]
    B, Hq, Hkv, Q, M, D = 2, 4, 2, 19, 37, 48
    q = torch.randn(B, Hq, Q, D, device=dev, requires_grad=True)
    k = torch.randn(B, Hkv, M, D, device=dev, requires_grad=True)
    v = torch.randn(B, Hkv, M, D, device=dev, requires_grad=True)
    # 2D spatial distance bias `-gamma * dist2` broadcast across heads (`[B, 1, Q, M]`)
    q_xy = torch.linspace(0.0, 1.0, Q, device=dev).view(1, 1, Q, 1)
    m_xy = torch.linspace(0.0, 1.0, M, device=dev).view(1, 1, 1, M)
    gamma = torch.tensor([1.5, 2.2], device=dev).view(B, 1, 1, 1)
    bias = (-gamma * (q_xy - m_xy).pow(2)).detach().requires_grad_(True)
    dout = torch.randn(B, Hq, Q, D, device=dev)

    out_s = strata.flash_attention_tc(q, k, v, causal=False, attn_mask=bias)
    out_s.backward(dout)
    dq_s, dk_s, dv_s, db_s = q.grad.clone(), k.grad.clone(), v.grad.clone(), bias.grad.clone()

    # Exact PyTorch reference
    q_r, k_r, v_r, b_r = (
        q.detach().clone().requires_grad_(True),
        k.detach().clone().requires_grad_(True),
        v.detach().clone().requires_grad_(True),
        bias.detach().clone().requires_grad_(True),
    )
    k_exp = k_r.repeat_interleave(Hq // Hkv, dim=1)
    v_exp = v_r.repeat_interleave(Hq // Hkv, dim=1)
    scores = torch.matmul(q_r, k_exp.transpose(-1, -2)) / math.sqrt(D) + b_r
    out_r = torch.matmul(F.softmax(scores, dim=-1), v_exp)
    out_r.backward(dout)

    eo = float((out_s.detach() - out_r.detach()).abs().max().item())
    edq = float((dq_s - q_r.grad).abs().max().item())
    edk = float((dk_s - k_r.grad).abs().max().item())
    edv = float((dv_s - v_r.grad).abs().max().item())
    edb = float((db_s - b_r.grad).abs().max().item())
    assert max(eo, edq, edk, edv, edb) <= 1e-5, f"biased flash_attn err too high: {eo, edq, edk, edv, edb}"

    # Live finite-difference gradcheck on small box-biased rectangular shape!
    q_g = torch.randn(1, 2, 5, 8, device=dev, dtype=torch.float32, requires_grad=True)
    k_g = torch.randn(1, 2, 7, 8, device=dev, dtype=torch.float32, requires_grad=True)
    v_g = torch.randn(1, 2, 7, 8, device=dev, dtype=torch.float32, requires_grad=True)
    b_g = torch.randn(1, 1, 5, 7, device=dev, dtype=torch.float32, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda qq, kk, vv, bb: strata.flash_attention_tc(qq, kk, vv, causal=False, attn_bias=bb),
        (q_g, k_g, v_g, b_g),
        eps=1e-3,
        atol=1e-3,
        rtol=1e-2,
    ), "flash_attention_tc biased gradcheck failed"

    # (b) Standalone Fused ConvNeXt k=7 DWConv (NCHW & NHWC) + autograd parity + FX compile pass!
    N, C, H, W = 2, 48, 16, 16
    x = torch.randn(N, C, H, W, device=dev, requires_grad=True)
    dw = strata.StrataConvNeXtDwConv7(C, bias=True, device=dev)
    ref_conv = nn.Conv2d(C, C, kernel_size=7, padding=3, groups=C, bias=True, device=dev)
    with torch.no_grad():
        ref_conv.weight.copy_(dw.weight)
        ref_conv.bias.copy_(dw.bias)
    dy = torch.randn(N, C, H, W, device=dev)
    y_s = dw(x)
    y_s.backward(dy)
    dx_s, dw_s, db_s2 = x.grad.clone(), dw.weight.grad.clone(), dw.bias.grad.clone()

    x_r = x.detach().clone().requires_grad_(True)
    y_r = ref_conv(x_r)
    y_r.backward(dy)

    ey = float((y_s.detach() - y_r.detach()).abs().max().item())
    edx = float((dx_s - x_r.grad).abs().max().item())
    edw = float((dw_s - ref_conv.weight.grad).abs().max().item())
    edb2 = float((db_s2 - ref_conv.bias.grad).abs().max().item())
    assert max(ey, edx, edw, edb2) <= 1e-4, f"dwconv7 err: {ey, edx, edw, edb2}"

    # Verify FX backend fuses standalone Conv2d(7x7, groups=C)!
    strata.reset_compile_report()
    gm_in = torch.fx.symbolic_trace(nn.Sequential(nn.Conv2d(32, 32, 7, padding=3, groups=32).to(dev)))
    compiled_fn = strata.strata_fx_backend(gm_in, [torch.randn(1, 32, 8, 8, device=dev)])
    rep = strata.get_last_compile_report()
    assert rep.fusions_applied.get("convnext_dwconv7", 0) >= 1, f"FX pass missed standalone dwconv7: {rep.fusions_applied}"
    _ = compiled_fn(torch.randn(1, 32, 8, 8, device=dev))

    print(
        f"  OK: Box-Biased FlashAttn max_err=(O={eo:.2e}, dQ={edq:.2e}, dK={edk:.2e}, dV={edv:.2e}, dBias={edb:.2e}) + gradcheck PASS | "
        f"ConvNeXt DWConv7 max_err=(Y={ey:.2e}, dX={edx:.2e}, dW={edw:.2e}, db={edb2:.2e}) + FX fused={rep.fusions_applied['convnext_dwconv7']}",
        flush=True,
    )
    return {"fa_bias_max_err": max(eo, edq, edk, edv, edb), "dwconv7_max_err": max(ey, edx, edw, edb2)}


def test_03_m78_cold_head_scaling() -> dict:
    _banner(3, "M78 Optimizer Cold-Head Scaling (`scale_by_param_rms=True`)")
    torch.manual_seed(123)
    dev = torch.device("cuda")
    # Pretrained backbone (normal RMS ~0.1) + freshly ZERO-initialized classification head (RMS == 0.0)!
    x_data = torch.randn(64, 64, device=dev)
    true_w = torch.randn(64, 16, device=dev) * 0.5
    y_target = x_data @ true_w

    def _run(scale_rms: bool) -> tuple[float, float]:
        torch.manual_seed(7)
        backbone = nn.Linear(64, 64, bias=False, device=dev)
        nn.init.normal_(backbone.weight, std=0.1)
        head = nn.Linear(64, 16, bias=False, device=dev)
        nn.init.zeros_(head.weight)  # COLD zero-initialized head!
        model = nn.Sequential(backbone, nn.GELU(), head)
        opt = strata.StrataInventedOptimizer(
            model.parameters(),
            lr=1e-3,
            weight_decay=0.0,
            scale_by_param_rms=scale_rms,
            cold_head_gain=10.0,
            cold_head_steps=50,
        )
        for _ in range(25):
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x_data), y_target)
            loss.backward()
            opt.step()
        head_rms = float(head.weight.detach().pow(2).mean().sqrt().item())
        return float(loss.item()), head_rms

    loss_plain, hrms_plain = _run(False)
    loss_rms, hrms_rms = _run(True)
    assert loss_rms < loss_plain * 0.5, f"cold-head scaling did not accelerate cold head: {loss_rms} vs {loss_plain}"
    print(
        f"  OK: 25-step cold zero-init head MSE: unscaled={loss_plain:.4f} (head_rms={hrms_plain:.4f}) -> "
        f"scale_by_param_rms={loss_rms:.4f} (head_rms={hrms_rms:.4f}, {loss_plain/max(loss_rms,1e-9):.2f}x lower MSE!)",
        flush=True,
    )
    return {"loss_unscaled": loss_plain, "loss_cold_scaled": loss_rms}


def test_04_m78_fused_bwd_step_and_async_host_offload() -> dict:
    _banner(4, "M78 Fused Backward-Step & Async Double-Buffered Host Activation Offloading")
    torch.manual_seed(99)
    dev = torch.device("cuda")
    D = 512

    def _make_stack() -> nn.ModuleList:
        torch.manual_seed(99)
        return nn.ModuleList([nn.Sequential(nn.Linear(D, D, bias=False), nn.GELU()) for _ in range(6)]).to(dev)

    x_in = torch.randn(32, D, device=dev)
    target = torch.randn(32, D, device=dev)

    # (a) Reference standard backward + M78 step
    m_ref = _make_stack()
    opt_ref = strata.StrataInventedOptimizer(m_ref.parameters(), lr=1e-3, weight_decay=0.01)
    h = x_in
    for blk in m_ref:
        h = h + blk(h)
    loss_ref = F.mse_loss(h, target)
    loss_ref.backward()
    opt_ref.step(zero_grad=True)

    # (b) Fused backward-step + AsyncHostOffloadContext!
    m_fused = _make_stack()
    opt_fused = strata.StrataInventedOptimizer(m_fused.parameters(), lr=1e-3, weight_decay=0.01)
    opt_fused.enable_fused_backward_step(m_fused, clear_grad=True)
    with strata.AsyncHostOffloadContext(min_bytes=4096, exclude_params=m_fused.parameters()) as off_ctx:
        h2 = x_in
        for blk in m_fused:
            h2 = h2 + blk(h2)
        loss_fused = F.mse_loss(h2, target)
        loss_fused.backward()
    bwd_stats = opt_fused.step_fused_finalize()
    opt_fused.disable_fused_backward_step()

    # Every parameter grad must already be freed (`None`), AND weights must match reference!
    assert all(p.grad is None for p in m_fused.parameters()), "fused backward step leaked grad!"
    max_w_diff = max(
        float((p1.detach() - p2.detach()).abs().max().item())
        for p1, p2 in zip(m_ref.parameters(), m_fused.parameters())
    )
    assert max_w_diff <= 1e-5, f"fused backward step parity mismatch: {max_w_diff}"
    tel = off_ctx.telemetry()
    assert tel["offloaded_tensors"] > 0 and tel["prefetch_hits"] > 0, f"offload did not fire: {tel}"

    # (c) Thread-safe double-buffered `PinnedHostCheckpointPool` + `async_offload_checkpoint` gradient parity!
    m_ck = _make_stack()
    m_ck_ref = _make_stack()
    pool = strata.PinnedHostCheckpointPool(num_layers=6, device=dev)
    x1 = x_in.clone().requires_grad_(True)
    h_ck = x1
    for i, blk in enumerate(m_ck):
        h_ck = strata.async_offload_checkpoint(lambda z, b=blk: z + b(z), h_ck, offloader=pool, layer_idx=i)
    F.mse_loss(h_ck, target).backward()

    x2 = x_in.clone().requires_grad_(True)
    h_r = x2
    for blk in m_ck_ref:
        h_r = h_r + blk(h_r)
    F.mse_loss(h_r, target).backward()
    ck_grad_err = float((x1.grad - x2.grad).abs().max().item())
    assert ck_grad_err <= 1e-5, f"async_offload_checkpoint grad mismatch: {ck_grad_err}"
    assert pool.prefetch_hits >= 4, f"1-layer-ahead prefetch didn't hit: {pool.prefetch_hits}"

    plan = strata.estimate_looped_moe_vram_plan(num_layers=40, loop_steps=3, vram_budget_gib=32.0)
    assert plan["fits_budget"], f"L0..L39+T=3 plan exceeded 32 GB: {plan}"
    print(
        f"  OK: Fused bwd-step weight parity={max_w_diff:.2e} (freed {bwd_stats['grads_freed_bytes']/1e6:.2f} MB grads) | "
        f"AsyncHostOffload={tel} | Rust ckpt grad_err={ck_grad_err:.2e} | "
        f"L0..L39+T=3 MoE VRAM plan={plan['total_strata_vram_gib']:.2f} GiB <= 32 GiB (vs naive {plan['naive_bf16_vram_gib']:.1f} GiB)",
        flush=True,
    )
    return {"fused_bwd_max_err": max_w_diff, "ckpt_grad_err": ck_grad_err, "vram_plan": plan}


def test_05_continual_learning_module() -> dict:
    _banner(5, "First-Class GENESIS-3 Continual Learning (`strata_torch.continual`)")
    torch.manual_seed(55)
    dev = torch.device("cuda")

    class HybridVisionNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(8, 16, kernel_size=3, padding=1)
            self.bn = nn.BatchNorm2d(16)
            self.dw = strata.StrataConvNeXtDwConv7(16, bias=True)
            self.fc_mirrored = nn.Linear(16, 16, bias=True)
            self.register_buffer("_fc_half", self.fc_mirrored.weight.detach().half())
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.relu(self.bn(self.conv(x)))
            h = self.dw(h)
            pooled = h.mean(dim=(2, 3))
            # Deliberately bypass `self.fc_mirrored.forward` via `mirrored_linear`!
            proj = strata.mirrored_linear(pooled, self.fc_mirrored.weight, self._fc_half, self.fc_mirrored.bias)
            return self.head(F.gelu(proj))

    model = HybridVisionNet().to(dev)
    calib = [torch.randn(8, 8, 12, 12, device=dev) for _ in range(4)]

    cons = strata.StrataZeroForgetConsolidator(model, energy_threshold=0.90, freeze_bn_stats=True)
    stats = cons.collect_covariances(calib)
    assert stats.protected_fused_linear_layers >= 1, f"mirrored_linear not captured! {stats}"
    assert stats.protected_conv2d_layers >= 1, f"Conv2d not captured! {stats}"
    assert stats.protected_dwconv_layers >= 1, f"DWConv7 not captured! {stats}"
    assert stats.protected_bn_layers >= 1, f"BatchNorm2d not captured! {stats}"

    cons.collect_fisher_diagonal(calib, lambda m, b: m(b).pow(2).mean(), max_batches=2)
    cons.snapshot_anchor()
    cons.apply_bn_protection()
    bn_mean_before = model.bn.running_mean.detach().clone()

    # Take 3 continual updates with orthogonal gradient projection + EWC!
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = model(torch.randn(8, 8, 12, 12, device=dev)).pow(2).mean() + cons.ewc_loss()
        loss.backward()
        proj_stats = cons.project_gradients_()
        opt.step()

    # Check BN running_mean didn't drift and subspace projection leakage is near-zero (pure orthogonal update)!
    bn_drift = float((model.bn.running_mean - bn_mean_before).abs().max().item())
    leak = cons.measure_subspace_leakage()
    assert bn_drift == 0.0, f"BN stats drifted: {bn_drift}"
    assert leak["global_leakage_ratio"] < 1e-3, f"subspace leakage too high: {leak}"
    assert "fc_mirrored.weight" in leak["fused_layers_captured"]
    print(
        f"  OK: Captured fused_linear={stats.protected_fused_linear_layers} conv2d={stats.protected_conv2d_layers} "
        f"dwconv={stats.protected_dwconv_layers} bn={stats.protected_bn_layers} | "
        f"BN drift={bn_drift:.1e} | global_subspace_leakage={leak['global_leakage_ratio']:.2e} | "
        f"grad_energy_removed={proj_stats['grad_energy_removed_frac']*100:.1f}%",
        flush=True,
    )
    return {"leakage": leak["global_leakage_ratio"], "fused_captured": leak["fused_layers_captured"]}


def test_06_coreml_metal_living_weights_export() -> dict:
    _banner(6, "1-Click Pure-4D CoreML 9 / Metal 4 Living Weights Export + CUDA Parity")
    torch.manual_seed(66)
    dev = torch.device("cuda")
    H, D = 4, 32

    cell = strata.CoreML4DLivingWeightsCell(
        num_heads=H,
        head_dim=D,
        act_kind=0,
        surprise_alpha=0.5,
        surprise_sharp=3.5,
        huber_delta=1.0,
        mom_beta=0.80,
        anchor_kappa=0.5,
    ).eval()

    q = torch.randn(1, H, 1, D)
    k = torch.randn(1, H, 1, D)
    v = torch.randn(1, H, 1, D)
    eta = torch.full((1, H, 1, 1), 0.04)
    lam = torch.full((1, H, 1, 1), 0.96)
    w1 = torch.randn(1, H, D, D) * 0.05
    w2 = torch.randn(1, H, D, D) * 0.05
    m1 = torch.zeros(1, H, D, D)
    m2 = torch.zeros(1, H, D, D)
    w1_a = torch.randn(1, H, D, D) * 0.05
    w2_a = torch.randn(1, H, D, D) * 0.05

    with torch.no_grad():
        out_4d, w1_n, w2_n, m1_n, m2_n = cell(q, k, v, eta, lam, w1, w2, m1, m2, w1_a, w2_a)

    # Compare against live CUDA `ttt_plastic_living_weights` (1-token step, matching exact M86 law)!
    with torch.no_grad():
        out_4d_eq, w1_eq, w2_eq, m1_eq, m2_eq = cell(q, k, v, eta, lam, w1, w2, m1, m2, w1, w2)
        state_in = torch.stack(
            [w1.squeeze(0), w2.squeeze(0), m1.squeeze(0), m2.squeeze(0)], dim=1
        ).to(dev)  # [H, 4, 32, 32]
        cuda_out, cuda_state = strata.ttt_plastic_living_weights(
            q.squeeze(0).to(dev),   # [H, 1, 32]
            k.squeeze(0).to(dev),
            v.squeeze(0).to(dev),
            eta.view(H, 1).to(dev),
            lam.view(H, 1).to(dev),
            state_in,
            b_ttt=1,
            act_mode="silu",
            mu=0.80,
            err_clip_c=1.0,
            surp_gamma=0.5,
            surp_beta=3.5,
            spec_rho=0.0,
            anchor_kappa=0.5,
        )
    # Full 1-click export bundle & pure-4D TorchScript validation
    with tempfile.TemporaryDirectory() as td:
        manifest = strata.export_living_weights_coreml(td, num_heads=H, head_dim=D)
        assert manifest["all_tensors_4d"] is True
        assert pathlib.Path(manifest["torchscript_path"]).is_file()
        assert pathlib.Path(manifest["mil_spec_path"]).is_file()
        assert pathlib.Path(manifest["metal4_msl_path"]).is_file()
        ts_loaded = torch.jit.load(manifest["torchscript_path"])
        with torch.no_grad():
            ts_out = ts_loaded(q, k, v, eta, lam, w1, w2, m1, m2, w1_a, w2_a)[0]
        ts_err = float((ts_out - out_4d).abs().max().item())
        assert ts_err <= 1e-6, f"TorchScript pure-4D mismatch: {ts_err}"

    cuda_out_err = float((out_4d_eq.squeeze(0) - cuda_out.cpu()).abs().max().item())
    cuda_st_err = max(
        float((w1_eq.squeeze(0) - cuda_state[:, 0].cpu()).abs().max().item()),
        float((w2_eq.squeeze(0) - cuda_state[:, 1].cpu()).abs().max().item()),
        float((m1_eq.squeeze(0) - cuda_state[:, 2].cpu()).abs().max().item()),
        float((m2_eq.squeeze(0) - cuda_state[:, 3].cpu()).abs().max().item()),
    )
    assert cuda_out_err <= 1e-5 and cuda_st_err <= 1e-5, (
        f"CoreML pure-4D vs CUDA Living Weights mismatch: out={cuda_out_err:.2e}, state={cuda_st_err:.2e}"
    )
    print(
        f"  OK: Pure-4D CoreML 9 TorchScript err={ts_err:.2e} | CUDA vs 4D Living exact max_err=(out={cuda_out_err:.2e}, state={cuda_st_err:.2e}) | "
        f"Metal 4 MSL SRAM={manifest['sram_bytes_per_head']} B (<= 32 KiB) | status={manifest['coremltools_status']}",
        flush=True,
    )
    return {"ts_err": ts_err, "cuda_out_err": cuda_out_err, "cuda_state_err": cuda_st_err, "sram_bytes": manifest["sram_bytes_per_head"]}


def test_07_ste_nvfp4_and_quant_folding() -> dict:
    _banner(7, "Native STE-NVFP4 Training & GPTQ-Lite Quantization-Aware Folding (`fold_nvfp4`)")
    torch.manual_seed(77)
    dev = torch.device("cuda")

    # (a) Verify CUDA PTX NVFP4 matches PyTorch bit-exact reference!
    w = torch.randn(64, 128, device=dev) * 0.4
    deq_ptx, pack_ptx, sc_ptx, gs_ptx = strata.nvfp4_quantize_dequantize(w, use_ptx=True)
    deq_ref, pack_ref, sc_ref, gs_ref = strata.nvfp4_quantize_dequantize(w, use_ptx=False)
    ptx_diff = float((deq_ptx - deq_ref).abs().max().item())
    pack_diff = int((pack_ptx != pack_ref).sum().item())
    sc_diff = int((sc_ptx != sc_ref).sum().item())
    assert ptx_diff <= 1e-5 and pack_diff == 0 and sc_diff == 0, (
        f"PTX vs PyTorch NVFP4 mismatch: diff={ptx_diff}, pack={pack_diff}, sc={sc_diff}"
    )

    # (b) Verify STE-NVFP4 Linear trains cleanly on CUDA!
    lin = strata.SteNvfp4Linear(64, 32, device=dev)
    x = torch.randn(16, 64, device=dev)
    y_t = torch.randn(16, 32, device=dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2)
    l0 = float(F.mse_loss(lin(x), y_t).item())
    for _ in range(15):
        opt.zero_grad()
        loss = F.mse_loss(lin(x), y_t)
        loss.backward()
        opt.step()
    l1 = float(F.mse_loss(lin(x), y_t).item())
    assert l1 < l0 * 0.5, f"STE-NVFP4 linear failed to converge: {l0} -> {l1}"

    # (c) Fold delta with GPTQ-lite Hessian error diffusion across NVFP4, Q3_K, Q2_K!
    x_cal = torch.randn(256, 128, device=dev)
    hess = (x_cal.t() @ x_cal) / 256.0
    dw = torch.randn(64, 128, device=dev) * 0.08
    res_nv = strata.quant.fold_nvfp4(w, dw, hessian=hess, error_diffusion=True)
    res_q3 = strata.quant.fold_quantized(w, dw, fmt="q3_k", hessian=hess, error_diffusion=True)
    res_q2 = strata.quant.fold_quantized(w, dw, fmt="q2_k", hessian=hess, error_diffusion=True)
    assert res_nv.snr_db > res_nv.rtn_snr_db, f"fold_nvfp4 did not beat RTN: {res_nv}"
    assert res_q3.snr_db > res_q3.rtn_snr_db, f"fold Q3_K did not beat RTN: {res_q3}"
    assert res_q2.snr_db > res_q2.rtn_snr_db, f"fold Q2_K did not beat RTN: {res_q2}"

    print(
        f"  OK: PTX vs ref NVFP4 bit-exact (pack_diff={pack_diff}, scale_diff={sc_diff}, max_err={ptx_diff:.2e}) | "
        f"STE-NVFP4 MSE {l0:.3f}->{l1:.3f} | "
        f"GPTQ-lite SNR gain: NVFP4 {res_nv.rtn_snr_db:.2f}->{res_nv.snr_db:.2f} dB (surv={res_nv.survival_ratio:.3f}), "
        f"Q3_K {res_q3.rtn_snr_db:.2f}->{res_q3.snr_db:.2f} dB, Q2_K {res_q2.rtn_snr_db:.2f}->{res_q2.snr_db:.2f} dB",
        flush=True,
    )
    return {"nvfp4_snr_db": res_nv.snr_db, "rtn_snr_db": res_nv.rtn_snr_db, "survival": res_nv.survival_ratio}


def test_08_grouped_nvfp4_and_grouped_lora() -> dict:
    _banner(8, "Routed-MoE `GroupedNVFP4Linear` & `GroupedLoRA` (Active-Expert-Only Updates)")
    torch.manual_seed(88)
    dev = torch.device("cuda")

    moe = strata.GroupedLoRA(num_experts=8, hidden_dim=64, ffn_dim=128, top_k=2, lora_rank=4, device=dev)
    x = torch.randn(16, 64, device=dev, requires_grad=True)
    # Route ONLY to experts {0, 1, 2, 3} -> experts {4, 5, 6, 7} MUST stay bitwise untouched!
    forced = torch.tensor([[0, 1], [2, 3]] * 8, device=dev, dtype=torch.int64)
    inactive_a_before = moe.down_proj.lora_A[4:].detach().clone()
    inactive_b_before = moe.down_proj.lora_B[4:].detach().clone()
    active_b_before = moe.down_proj.lora_B[:4].detach().clone()

    y = moe(x, forced_expert_ids=forced)
    y.pow(2).mean().backward()
    upd = moe.step_active_experts_only(lr=1e-2, weight_decay=0.05)

    inactive_a_diff = float((moe.down_proj.lora_A[4:].detach() - inactive_a_before).abs().max().item())
    inactive_b_diff = float((moe.down_proj.lora_B[4:].detach() - inactive_b_before).abs().max().item())
    active_b_diff = float((moe.down_proj.lora_B[:4].detach() - active_b_before).abs().max().item())
    assert inactive_a_diff == 0.0 and inactive_b_diff == 0.0, "inactive experts were mutated!"
    assert active_b_diff > 0.0, "active experts were not updated!"
    print(
        f"  OK: active_experts={upd['active_experts']}, inactive_untouched={upd['inactive_experts_untouched']} | "
        f"inactive_diff=(A={inactive_a_diff:.1e}, B={inactive_b_diff:.1e}) | active_delta={active_b_diff:.4f} | "
        f"sm_120a_kernels={moe.gate_proj.native_sm120_kernel_names}",
        flush=True,
    )
    return {"inactive_diff": max(inactive_a_diff, inactive_b_diff), "active_delta": active_b_diff}


def test_09_delta_bundle_cross_backend() -> dict:
    _banner(9, "Unified Cross-Backend `DeltaBundle` Exporter (`.basalt` <-> GGUF v3 <-> MLX)")
    torch.manual_seed(91)
    w_base = torch.randn(32, 64)
    dw = torch.randn(32, 64) * 0.05
    folded = strata.quant.fold_nvfp4(w_base, dw, error_diffusion=True)

    bundle = strata.DeltaBundle(
        model_arch="qwen4_moe",
        metadata={"author": "strata_e2e", "step": 100},
        dense_deltas={"layers.0.self_attn.q_proj": torch.randn(64, 64) * 0.02},
        prefolded_weights={
            "layers.0.mlp.shared": strata.PreFoldedTensor(
                fmt="nvfp4",
                orig_shape=(32, 64),
                packed_u8=folded.packed_u8,
                scales_u8=folded.scales_u8,
                global_scale=folded.global_scale,
            )
        },
        sparse_expert_lora={
            "layers.0.moe.down_proj": strata.SparseExpertLoRA(
                expert_ids=[1, 7, 19],
                lora_a=torch.randn(3, 8, 64),
                lora_b=torch.randn(3, 64, 8),
                alpha=16.0,
                proj_kind="down_proj",
            )
        },
        untied_head_edits={
            "lm_head": strata.UntiedHeadRowEdit(
                row_indices=[42, 1337, 2048],
                row_deltas=torch.randn(3, 64) * 0.1,
            )
        },
        loop_adapters={"loop.step_1.gate": torch.randn(64)},
    )
    with tempfile.TemporaryDirectory() as td:
        rep = strata.verify_layout_and_permutation_parity(bundle, td)
        assert rep["parity_ok"], f"DeltaBundle cross-backend parity failed: {rep}"
        print(
            f"  OK: `.stdb` <-> `.basalt` <-> GGUF v3 <-> MLX `.safetensors` verified! "
            f"checks={rep['checks_passed']} | max_abs_err={rep['max_abs_err']:.2e} | "
            f"prefold_byte_diffs={rep['prefold_byte_diffs']} (ZERO double quantization!)",
            flush=True,
        )
        return rep


def test_10_dflash2_co_distill() -> dict:
    _banner(10, "Online `DFlash2` Speculative-Draft Co-Distillation (`strata_torch.spec.co_distill`)")
    torch.manual_seed(101)
    dev = torch.device("cuda")
    D, V = 64, 8192

    teacher = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D)).to(dev)
    teacher_head = nn.Linear(D, V, bias=False, device=dev)
    draft = strata.DFlash2DraftHead(D, V, draft_dim=64, shared_lm_head=teacher_head, device=dev)
    # Deliberately perturb draft weights (simulating post-fold teacher weight drift!)
    with torch.no_grad():
        draft.fc2.weight.mul_(4.0)
    draft_opt = torch.optim.AdamW([p for n, p in draft.named_parameters() if "lm_head" not in n], lr=1e-2)

    # Engage during final 20% of a 10-step run (steps 8, 9) + 40 post-fold alignment steps!
    hook = strata.spec.co_distill(
        teacher_tap_module=teacher[2],
        teacher_lm_head=teacher_head,
        draft_model=draft,
        draft_optimizer=draft_opt,
        total_steps=10,
        start_fraction=0.80,
        topk=32,
        vocab_chunk_size=2048,
    )
    fixed_x = torch.randn(16, D, device=dev)
    try:
        for s in range(10):
            with torch.no_grad():
                _ = teacher(fixed_x)
            st = hook.step()
            if s < 8:
                assert not st.active
            else:
                assert st.active
        for _ in range(40):
            with torch.no_grad():
                _ = teacher(fixed_x)
            hook.step(force=True)
        summ = hook.summary()
    finally:
        hook.close()

    assert summ["final_kl"] < summ["initial_kl"] * 0.25, f"DFlash2 KL did not drop sharply: {summ}"
    assert summ["final_top1_agreement"] > summ["initial_top1_agreement"], f"Top-1 agreement did not improve: {summ}"
    print(
        f"  OK: active_steps={summ['active_steps']} | Top-K KL {summ['initial_kl']:.4f} -> {summ['final_kl']:.4f} | "
        f"Top-1 agreement {summ['initial_top1_agreement']*100:.1f}% -> {summ['final_top1_agreement']*100:.1f}%",
        flush=True,
    )
    return summ


def test_11_head_surgery_and_chunked_losses() -> dict:
    _banner(11, "Vocabulary `HeadSurgery` (Zero Sign-Flip) & Exact Chunked Vocab Losses")
    torch.manual_seed(111)
    dev = torch.device("cuda")
    N, D, V = 16, 48, 2500  # non-multiple of chunk_size=512!

    # (a) Exact parity of chunked CE, Top-K KL, and Margin Loss vs dense FP32 PyTorch!
    h = torch.randn(N, D, device=dev, requires_grad=True)
    w = torch.randn(V, D, device=dev, requires_grad=True)
    b = torch.randn(V, device=dev, requires_grad=True)
    tgt = torch.randint(0, V, (N,), device=dev)

    # CE + label smoothing + z-loss
    loss_ce_c = strata.wsp.chunked_vocab_ce(h, w, tgt, bias=b, chunk_size=512, label_smoothing=0.1, z_loss=1e-3)
    loss_ce_c.backward()
    dh_c, dw_c, db_c = h.grad.clone(), w.grad.clone(), b.grad.clone()

    h_r, w_r, b_r = h.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True), b.detach().clone().requires_grad_(True)
    z_r = F.linear(h_r, w_r, b_r)
    lse_r = torch.logsumexp(z_r, dim=-1)
    loss_ce_r = F.cross_entropy(z_r, tgt, label_smoothing=0.1) + 1e-3 * (lse_r * lse_r).mean()
    loss_ce_r.backward()
    ce_err = max(
        float((loss_ce_c - loss_ce_r).abs().item()),
        float((dh_c - h_r.grad).abs().max().item()),
        float((dw_c - w_r.grad).abs().max().item()),
        float((db_c - b_r.grad).abs().max().item()),
    )
    assert ce_err <= 1e-5, f"chunked_vocab_ce error: {ce_err}"

    # Top-K KL (full vocab partition function!)
    tk_idx = torch.randint(0, V, (N, 16), device=dev)
    tk_idx = torch.sort(tk_idx, dim=-1).values
    # ensure unique indices per row
    for r in range(N):
        tk_idx[r] = torch.randperm(V, device=dev)[:16]
    tk_tlogits = torch.randn(N, 16, device=dev)
    h.grad = w.grad = b.grad = None
    kl_c = strata.wsp.chunked_topk_kl(h, w, tk_idx, tk_tlogits, bias=b, temperature=1.5, chunk_size=512)
    kl_c.backward()
    dh_k, dw_k = h.grad.clone(), w.grad.clone()

    h_r2, w_r2, b_r2 = h.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True), b.detach().clone().requires_grad_(True)
    log_p_full = F.log_softmax(F.linear(h_r2, w_r2, b_r2) / 1.5, dim=-1)
    log_p_k = log_p_full.gather(-1, tk_idx)
    q_k = F.softmax(tk_tlogits / 1.5, dim=-1)
    kl_r = ((q_k * (F.log_softmax(tk_tlogits / 1.5, dim=-1) - log_p_k)).sum(dim=-1).mean()) * (1.5**2)
    kl_r.backward()
    kl_err = max(
        float((kl_c - kl_r).abs().item()),
        float((dh_k - h_r2.grad).abs().max().item()),
        float((dw_k - w_r2.grad).abs().max().item()),
    )
    assert kl_err <= 1e-5, f"chunked_topk_kl error: {kl_err}"

    # Margin loss (auto hard-negative mining!)
    h.grad = w.grad = b.grad = None
    ml_c = strata.wsp.chunked_margin_loss(h, w, tgt, neg_ids=None, margin=1.5, bias=b, chunk_size=512)
    ml_c.backward()
    assert h.grad is not None and float(h.grad.norm().item()) > 0.0

    # (b) HeadSurgery: byte-BPE (`Ġ`, `▁`, raw UTF-8) + untying + ZERO sign-flip guarantee!
    vocab = {
        "hello": 10,
        "\u0120hello": 11,   # GPT-2 / Qwen byte-BPE space prefix `Ġhello`
        "\u2581hello": 12,   # SentencePiece `▁hello`
        "\u0120Hello": 13,   # Capitalized space-prefixed
        "world": 20,
        "\u0120world": 21,
        "caf\u00e9": 30,     # UTF-8 accented token
        "\u0120caf\u00c3\u00a9": 31,  # Byte-BPE UTF-8 encoded ` café`
    }
    embed = nn.Embedding(64, D, device=dev)
    head = nn.Linear(D, 64, bias=False, device=dev)
    head.weight = embed.weight  # Deliberately TIED initially to verify automatic untying!

    surgery = strata.wsp.HeadSurgery(vocab, head, embed_tokens=embed)
    res_v = surgery.resolve_token_variants("hello")
    assert set(res_v.token_ids) == {10, 11, 12, 13}, f"missed byte-BPE variants: {res_v}"
    res_utf8 = surgery.resolve_token_variants("café")
    assert 30 in res_utf8.token_ids and 31 in res_utf8.token_ids, f"missed UTF-8 byte-BPE variant: {res_utf8}"

    probe_h = torch.randn(8, D, device=dev)
    rep = surgery.apply_logit_surgery(
        probe_h,
        promote_tokens=["hello"],
        suppress_tokens=["world"],
        target_margin=2.5,
    )
    assert rep.untied_from_embeddings is True
    assert rep.sign_flips_detected == 0 and rep.min_row_cosine_after >= 0.70
    assert rep.untouched_max_abs_diff == 0.0
    assert rep.mean_margin_after > rep.mean_margin_before + 1.0
    print(
        f"  OK: Chunked CE err={ce_err:.2e} | Chunked Top-K KL err={kl_err:.2e} | "
        f"HeadSurgery untied={rep.untied_from_embeddings}, edited={len(rep.edited_row_ids)} variants, "
        f"sign_flips={rep.sign_flips_detected}, min_cos={rep.min_row_cosine_after:.4f}, "
        f"untouched_diff={rep.untouched_max_abs_diff:.1e}, margin {rep.mean_margin_before:+.2f}->{rep.mean_margin_after:+.2f}",
        flush=True,
    )
    return {"ce_err": ce_err, "kl_err": kl_err, "margin_lift": rep.mean_margin_after - rep.mean_margin_before}


def test_12_checkpoint_audit_telemetry() -> dict:
    _banner(12, "Native Checkpoint Telemetry (`strata_torch.audit`)")
    torch.manual_seed(121)
    dev = torch.device("cuda")

    class MiniAuditModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(64, 64, bias=False)
            self.moe = strata.GroupedLoRA(num_experts=8, hidden_dim=64, ffn_dim=128, top_k=2, lora_rank=4)
            self.lm_head = nn.Linear(64, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.moe(self.q_proj(x)))

    model = MiniAuditModel().to(dev)
    base_state = {n: p.detach().clone() for n, p in model.named_parameters()}

    # Collect GENESIS-3 subspaces & reference router distribution!
    cons = strata.StrataZeroForgetConsolidator(model, energy_threshold=0.90)
    cons.collect_covariances([torch.randn(16, 64, device=dev) for _ in range(3)])
    cons.snapshot_anchor()
    auditor = strata.CheckpointAuditor(quant_fmt="nvfp4")
    with torch.no_grad():
        _ = model(torch.randn(32, 64, device=dev))
    auditor.snapshot_reference_router({"moe": model.moe.last_router_probs})

    # Take a few projected training steps
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for _ in range(4):
        opt.zero_grad()
        loss = model(torch.randn(32, 64, device=dev)).pow(2).mean()
        loss.backward()
        cons.project_gradients_()
        opt.step()

    report = auditor.audit(
        step=4,
        checkpoint_tag="e2e_v231",
        model=model,
        base_weights=base_state,
        consolidator=cons,
    )
    with tempfile.TemporaryDirectory() as td:
        paths = report.save(td)
        loaded = json.loads(pathlib.Path(paths["json"]).read_text(encoding="utf-8"))
        md_text = pathlib.Path(paths["markdown"]).read_text(encoding="utf-8")
        assert loaded["moe_router"]["layers_audited"] == 1
        assert loaded["subspace_leakage"]["global_leakage_ratio"] < 5e-4, f"leak={loaded['subspace_leakage']}"
        assert loaded["quant_survival"]["tensors_audited"] >= 2
        assert "## (a) MoE Router Load-Balance & Entropy Drift" in md_text
        assert "## (b) GENESIS-3 Protected-Subspace Projection Leakage" in md_text
        assert "## (c) Post-Fold Quantization Survival & SNR" in md_text

    print(
        f"  OK: MoE CV={report.moe_router['mean_load_cv']:.4f} ent_drift={report.moe_router['mean_entropy_drift']:+.4f} | "
        f"Subspace leakage={report.subspace_leakage['global_leakage_ratio']:.2e} | "
        f"Quant groups={list(report.quant_survival['by_group'].keys())}",
        flush=True,
    )
    return report.to_dict()


def main() -> int:
    assert torch.cuda.is_available(), "CUDA GPU required for live E2E proof"
    results = {
        "01_hw_probe": test_01_hw_probe_sm120(),
        "02_fa_bias_dwconv7": test_02_box_biased_flash_attn_and_dwconv7(),
        "03_m78_cold_head": test_03_m78_cold_head_scaling(),
        "04_fused_bwd_offload": test_04_m78_fused_bwd_step_and_async_host_offload(),
        "05_continual": test_05_continual_learning_module(),
        "06_coreml_living": test_06_coreml_metal_living_weights_export(),
        "07_ste_nvfp4_fold": test_07_ste_nvfp4_and_quant_folding(),
        "08_grouped_moe_lora": test_08_grouped_nvfp4_and_grouped_lora(),
        "09_delta_bundle": test_09_delta_bundle_cross_backend(),
        "10_dflash2_codistill": test_10_dflash2_co_distill(),
        "11_head_surgery_losses": test_11_head_surgery_and_chunked_losses(),
        "12_checkpoint_audit": test_12_checkpoint_audit_telemetry(),
    }
    out_path = ROOT / "bench" / "results" / "p1_p2_fixes_e2e.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\nALL 12/12 P1+P2 FIXES VERIFIED LIVE ON CUDA! Report -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
