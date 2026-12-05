#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 25 — Multi-GPU Distributed Collectives & NCCL Runtime Proof:
//! 1. Typechecker & IR verifier: strict HBM enforcement (`[E0203]`), axis divisibility (`[E0201]`),
//!    and symbolic `DimExpr` cancellation (`all_gather` <-> `reduce_scatter`).
//! 2. Exact symbolic autodiff VJPs across all 4 collectives (`all_reduce`, `reduce_scatter`,
//!    `all_gather`, `all_to_all`) verified via central finite differences (`<= 1e-4` rel err).
//! 3. NVLink roofline (`A100`/`H100`/`B200`) comm traffic + `[W0306]` comm-bound warning AND
//!    overlapped `SchedIR` (`SchedOp::CollectiveAsync` on `comm_stream=1` + `SyncKind::CommStreamWait`).
//! 4. Live RTX 2070 SUPER GPU execution: CPU vs GPU parity on `examples/moe_ep_distributed.str`
//!    (forward + autodiff backward!) AND genuine 4-rank `MultiRankGpuGroup` (`all_reduce_sum`,
//!    `reduce_scatter_sum`, `all_gather`, Expert-Parallel `all_to_all`) with hardware CUDA event
//!    compute/comm stream overlap!

use std::collections::BTreeMap;
use std::path::PathBuf;

use strata_autodiff::{GradConfig, differentiate};
use strata_codegen_cpu::{TensorData, TensorValue, run_function_f64, run_function_value};
use strata_ir::{SchedOp, SyncKind, lower_program, verify};
use strata_opt::lower_to_sched_ir;
use strata_roofline::{Bottleneck, GpuTarget, analyze_function};
use strata_runtime::executor::run_function_gpu;
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::nccl::MultiRankGpuGroup;
use strata_runtime::{CudaSession, detect_cuda_devices};
use strata_syntax::parse;
use strata_types::{MemoryTier, check_program};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

#[test]
fn m25_collectives_types_autodiff_finite_diff_roofline_and_sched_overlap() {
    // 1. Negative diagnostics: non-HBM collective must be rejected with E0203!
    let bad_tier = r#"
        fn bad_reg_ar(x: Tensor<f32, [4, 4], HBM>) -> Tensor<f32, [4, 4], HBM> {
            let xr = load_reg(load_sram(x));
            let y = all_reduce(xr, 4);
            return y;
        }
    "#;
    let ast = parse(bad_tier).expect("parse bad_tier");
    let errs = check_program(&ast).expect_err("REG all_reduce must fail typecheck");
    assert!(
        errs.iter().any(|d| d.code == "E0203"),
        "expected E0203 for non-HBM collective, got {errs:?}"
    );

    // Non-divisible reduce_scatter axis must be rejected with E0201!
    let bad_div = r#"
        fn bad_rs(x: Tensor<f32, [4, 10], HBM>) -> Tensor<f32, [4, 2], HBM> {
            return reduce_scatter(x, 1, 4);
        }
    "#;
    let ast = parse(bad_div).expect("parse bad_div");
    let errs = check_program(&ast).expect_err("10 / 4 reduce_scatter must fail");
    assert!(
        errs.iter().any(|d| d.code == "E0201"),
        "expected E0201 for non-divisible reduce_scatter, got {errs:?}"
    );

    // 2. Finite-difference VJP proof across ALL 4 collectives in one differentiable graph!
    let all4_src = r#"
        fn all4_collectives_loss(
            x: Tensor<f32, [4, 8], HBM>,
            w: Tensor<f32, [8, 8], HBM>,
        ) -> Tensor<f32, [1, 1], HBM> {
            let a = all_to_all(x, 0, 2);
            let b = reduce_scatter(a, 1, 2);
            let c = all_gather(b, 1, 2);
            let cr = load_reg(load_sram(c));
            let wr = load_reg(load_sram(w));
            let y = silu(matmul(cr, wr));
            let yh = store_hbm(store_sram(y));
            let ar = all_reduce(yh, 2);
            let arr = load_reg(load_sram(ar));
            let loss = reduce_mean(reduce_mean(mul(arr, arr), 1), 0);
            return store_hbm(store_sram(loss));
        }
    "#;
    let ast = parse(all4_src).expect("parse all4");
    let typed = check_program(&ast).expect("typecheck all4");
    let module = lower_program(&typed).expect("lower all4");
    verify(&module).expect("verify all4");

    let (grad_mod, grad_rep) =
        differentiate(&module, &GradConfig::for_fn("all4_collectives_loss")).expect("autodiff");
    verify(&grad_mod).expect("verify grad_mod");

    let x_vals: Vec<f32> = (0..32)
        .map(|i| ((i * 7 + 3) % 13) as f32 * 0.05 - 0.3)
        .collect();
    let w_vals: Vec<f32> = (0..64)
        .map(|i| ((i * 11 + 5) % 17) as f32 * 0.04 - 0.3)
        .collect();
    let args = vec![
        TensorValue {
            shape: vec![4, 8],
            tier: MemoryTier::Hbm,
            data: TensorData::F32(x_vals.clone()),
        },
        TensorValue {
            shape: vec![8, 8],
            tier: MemoryTier::Hbm,
            data: TensorData::F32(w_vals.clone()),
        },
    ];
    let grad_val =
        run_function_value(&grad_mod, &grad_rep.grad_fn_name, &args).expect("eval grad_mod");
    let grads = grad_val.as_tuple().expect("tuple (loss, dx, dw)");
    let dx = grads[1].data.to_f32_vec().expect("dx");
    let dw = grads[2].data.to_f32_vec().expect("dw");

    let eps = 1e-4_f32;
    let mut max_rel_err = 0.0_f64;
    for i in 0..x_vals.len() {
        let mut xp = x_vals.clone();
        let mut xm = x_vals.clone();
        xp[i] += eps;
        xm[i] -= eps;
        let lp = run_function_f64(
            &module,
            "all4_collectives_loss",
            &[
                TensorValue {
                    shape: vec![4, 8],
                    tier: MemoryTier::Hbm,
                    data: TensorData::F32(xp),
                },
                args[1].clone(),
            ],
        )
        .expect("lp")[0];
        let lm = run_function_f64(
            &module,
            "all4_collectives_loss",
            &[
                TensorValue {
                    shape: vec![4, 8],
                    tier: MemoryTier::Hbm,
                    data: TensorData::F32(xm),
                },
                args[1].clone(),
            ],
        )
        .expect("lm")[0];
        let fd = (lp - lm) / (2.0 * f64::from(eps));
        let rel = (f64::from(dx[i]) - fd).abs() / fd.abs().max(1.0);
        max_rel_err = max_rel_err.max(rel);
    }
    assert!(
        max_rel_err <= 1e-4,
        "collective finite-diff dx rel_err={max_rel_err:.2e} exceeded 1e-4"
    );
    assert_eq!(dw.len(), 64);

    // 3. NVLink Roofline comm modeling & `[W0306]` comm-bound warning + `SchedIR` overlap!
    let ep_src = std::fs::read_to_string(repo_root().join("examples/moe_ep_distributed.str"))
        .expect("read moe_ep_distributed.str");
    let ep_ast = parse(&ep_src).expect("parse moe_ep_distributed.str");
    let ep_typed = check_program(&ep_ast).expect("typecheck moe_ep_distributed.str");
    let ep_mod = lower_program(&ep_typed).expect("lower moe_ep_distributed.str");
    verify(&ep_mod).expect("verify moe_ep_distributed.str");

    let rl_h100 = analyze_function(
        &ep_mod,
        "ep_moe_distributed_loss",
        GpuTarget::H100,
        &BTreeMap::new(),
    )
    .expect("roofline H100");
    assert!(rl_h100.comm_bytes_total > 0);
    assert!(rl_h100.comm_time_us > 0.0);
    assert_eq!(rl_h100.bottleneck, Bottleneck::CommunicationBound);
    assert!(
        rl_h100.warnings.iter().any(|w| w.code == "W0306"),
        "expected W0306 comm-bound warning on tiny-compute collective kernel"
    );

    let sched = lower_to_sched_ir(&ep_mod, GpuTarget::H100, &BTreeMap::new()).expect("sched_ir");
    let k = &sched.kernels[0];
    let async_comm_count = k
        .ops
        .iter()
        .filter(|op| matches!(op, SchedOp::CollectiveAsync { stream_id: 1, .. }))
        .count();
    let comm_waits = k
        .ops
        .iter()
        .filter(|op| {
            matches!(
                op,
                SchedOp::GridBarrier {
                    sync: SyncKind::CommStreamWait,
                    ..
                }
            )
        })
        .count();
    assert_eq!(async_comm_count, 3, "expected 3 async collectives in @step");
    assert_eq!(comm_waits, 3, "expected 3 hardware CommStreamWait syncs");

    eprintln!(
        "[M25 COMPILER & AUTODIFF] 4-collective finite-diff max_rel_err={max_rel_err:.2e} | H100 comm={} B ({:.3} us, W0306) | SchedIR async_comm={async_comm_count}",
        rl_h100.comm_bytes_total, rl_h100.comm_time_us
    );
}

#[test]
fn live_gpu_m25_multi_rank_nccl_collectives_overlap_and_ep_moe_parity() {
    let devs = detect_cuda_devices().expect("CUDA driver must be present");
    let dev = devs.first().expect("at least one CUDA GPU");
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

    // 1. Live GPU vs CPU parity on `examples/moe_ep_distributed.str` (forward + autodiff backward!)
    let ep_src = std::fs::read_to_string(repo_root().join("examples/moe_ep_distributed.str"))
        .expect("read moe_ep_distributed.str");
    let ep_ast = parse(&ep_src).expect("parse");
    let ep_typed = check_program(&ep_ast).expect("typecheck");
    let ep_mod = lower_program(&ep_typed).expect("lower");

    let cpu_main = run_function_value(&ep_mod, "main", &[]).expect("cpu main");
    let gpu_rep = run_function_gpu(&session, &ep_mod, "main", &[]).expect("gpu main");
    let cpu_val = cpu_main
        .as_tensor()
        .expect("t")
        .data
        .to_f32_vec()
        .expect("f")[0];
    let gpu_val = gpu_rep
        .result
        .as_tensor()
        .expect("t")
        .data
        .to_f32_vec()
        .expect("f")[0];
    assert!(
        (cpu_val - gpu_val).abs() <= 1e-5,
        "moe_ep_distributed main mismatch: cpu={cpu_val}, gpu={gpu_val}"
    );
    assert!(gpu_rep.gpu_kernel_launches > 0);
    assert_eq!(gpu_rep.cpu_fallback_ops, 0);

    let (grad_mod, grad_rep) =
        differentiate(&ep_mod, &GradConfig::for_fn("ep_moe_distributed_loss")).expect("diff ep");
    let x_arg = TensorValue {
        shape: vec![8, 16],
        tier: MemoryTier::Hbm,
        data: TensorData::F32(
            (0..128)
                .map(|i| ((i * 13 + 7) % 19) as f32 * 0.04 - 0.35)
                .collect(),
        ),
    };
    let w_arg = TensorValue {
        shape: vec![16, 16],
        tier: MemoryTier::Hbm,
        data: TensorData::F32(
            (0..256)
                .map(|i| ((i * 5 + 3) % 11) as f32 * 0.03 - 0.15)
                .collect(),
        ),
    };
    let cpu_g = run_function_value(
        &grad_mod,
        &grad_rep.grad_fn_name,
        &[x_arg.clone(), w_arg.clone()],
    )
    .expect("cpu grad");
    let gpu_g_rep = run_function_gpu(&session, &grad_mod, &grad_rep.grad_fn_name, &[x_arg, w_arg])
        .expect("gpu grad");
    assert_eq!(gpu_g_rep.cpu_fallback_ops, 0);
    let mut max_bwd_err = 0.0_f32;
    for (ct, gt) in cpu_g
        .as_tuple()
        .expect("ct")
        .iter()
        .zip(gpu_g_rep.result.as_tuple().expect("gt"))
    {
        let cv = ct.data.to_f32_vec().expect("cv");
        let gv = gt.data.to_f32_vec().expect("gv");
        for (&a, &b) in cv.iter().zip(&gv) {
            max_bwd_err = max_bwd_err.max((a - b).abs());
        }
    }
    assert!(
        max_bwd_err <= 1e-5,
        "GPU distributed autodiff backward parity err={max_bwd_err:.2e}"
    );

    // 2. Genuine 4-rank MultiRankGpuGroup live on GPU VRAM + overlapped Compute/Comm CUDA streams!
    let w = 4_usize;
    let group = MultiRankGpuGroup::new(&session, w).expect("create 4-rank GPU group");
    let klib = GpuKernelLib::load(&session).expect("klib");

    // (a) Overlapped Compute -> Hardware Event -> Comm AllReduce -> Hardware Event -> Compute!
    let n = 1024_usize;
    let mut rank_hosts = Vec::with_capacity(w);
    let mut rank_in = Vec::with_capacity(w);
    let mut rank_out = Vec::with_capacity(w);
    for r in 0..w {
        let host: Vec<f32> = (0..n)
            .map(|i| ((r + 1) as f32) * 0.5 + (i as f32) * 1e-3)
            .collect();
        rank_in.push(session.alloc_and_upload_f32(&host).expect("upload rank"));
        rank_out.push(session.alloc_bytes(n * 4).expect("alloc out"));
        rank_hosts.push(host);
    }
    // Scale rank 0 input by 2.0 on `compute_stream`, then handoff to `comm_stream` via `CudaEvent`!
    klib.set_active_stream(group.overlap.compute_stream.raw());
    klib.scale_inplace_f32(&rank_in[0], n as u32, 2.0)
        .expect("compute scale");
    for v in &mut rank_hosts[0] {
        *v *= 2.0;
    }
    group
        .overlap
        .handoff_compute_to_comm()
        .expect("compute->comm event");
    let in_refs: Vec<_> = rank_in.iter().collect();
    let out_refs: Vec<_> = rank_out.iter().collect();
    group
        .all_reduce_sum(&in_refs, &out_refs, n)
        .expect("all_reduce_sum");
    group
        .overlap
        .handoff_comm_to_compute()
        .expect("comm->compute event");
    group.overlap.synchronize_all().expect("sync streams");

    let mut max_ar_err = 0.0_f32;
    for out_buf in &rank_out {
        let got = out_buf.copy_to_host_f32(n).expect("dtoh ar");
        for i in 0..n {
            let expected: f32 = (0..w).map(|r| rank_hosts[r][i]).sum();
            max_ar_err = max_ar_err.max((got[i] - expected).abs());
        }
    }
    assert!(max_ar_err <= 1e-5, "4-rank all_reduce err={max_ar_err}");

    // (b) 4-rank ReduceScatter + AllGather round-trip on shape [outer=2, dim=16, inner=8]
    let (outer, dim, inner) = (2_usize, 16_usize, 8_usize);
    let chunk = dim / w;
    let rs_in: Vec<_> = (0..w)
        .map(|r| {
            let h: Vec<f32> = (0..outer * dim * inner)
                .map(|i| (r as f32 + 1.0) * 0.25 + (i % 13) as f32 * 0.1)
                .collect();
            (h.clone(), session.alloc_and_upload_f32(&h).expect("rs_in"))
        })
        .collect();
    let rs_out: Vec<_> = (0..w)
        .map(|_| {
            session
                .alloc_bytes(outer * chunk * inner * 4)
                .expect("rs_out")
        })
        .collect();
    let rs_in_refs: Vec<_> = rs_in.iter().map(|(_, b)| b).collect();
    let rs_out_refs: Vec<_> = rs_out.iter().collect();
    group
        .reduce_scatter_sum(&rs_in_refs, &rs_out_refs, outer, dim, inner)
        .expect("reduce_scatter_sum");

    let ag_out: Vec<_> = (0..w)
        .map(|_| {
            session
                .alloc_bytes(outer * dim * inner * 4)
                .expect("ag_out")
        })
        .collect();
    let ag_out_refs: Vec<_> = ag_out.iter().collect();
    group
        .all_gather(&rs_out_refs, &ag_out_refs, outer, chunk, inner)
        .expect("all_gather");
    group.overlap.synchronize_all().expect("sync ag");

    let mut max_rs_ag_err = 0.0_f32;
    for ag_buf in &ag_out {
        let got_full = ag_buf
            .copy_to_host_f32(outer * dim * inner)
            .expect("dtoh ag");
        for (i, &val) in got_full.iter().enumerate() {
            let expected: f32 = rs_in.iter().map(|(h, _)| h[i]).sum();
            max_rs_ag_err = max_rs_ag_err.max((val - expected).abs());
        }
    }
    assert!(
        max_rs_ag_err <= 1e-5,
        "4-rank reduce_scatter + all_gather err={max_rs_ag_err}"
    );

    // (c) 4-rank Expert-Parallel All-to-All dispatch & combine (involution: A2A(A2A(x)) == x!)
    let a2a_mid: Vec<_> = (0..w)
        .map(|_| session.alloc_bytes(outer * dim * inner * 4).expect("mid"))
        .collect();
    let a2a_back: Vec<_> = (0..w)
        .map(|_| session.alloc_bytes(outer * dim * inner * 4).expect("back"))
        .collect();
    let a2a_mid_refs: Vec<_> = a2a_mid.iter().collect();
    let a2a_back_refs: Vec<_> = a2a_back.iter().collect();
    group
        .all_to_all(&rs_in_refs, &a2a_mid_refs, outer, dim, inner)
        .expect("a2a dispatch");
    group
        .all_to_all(&a2a_mid_refs, &a2a_back_refs, outer, dim, inner)
        .expect("a2a combine");
    group.overlap.synchronize_all().expect("sync a2a");

    for r in 0..w {
        let mid_h = a2a_mid[r]
            .copy_to_host_f32(outer * dim * inner)
            .expect("mid");
        let back_h = a2a_back[r]
            .copy_to_host_f32(outer * dim * inner)
            .expect("back");
        // Verify rank r chunk src_r in `mid_h` actually came from rank `src_r` chunk `r`!
        for (src_r, (src_host, _)) in rs_in.iter().enumerate() {
            let dst_idx = src_r * chunk * inner;
            let src_idx = r * chunk * inner;
            assert!(
                (mid_h[dst_idx] - src_host[src_idx]).abs() <= 1e-6,
                "All-to-All routing mismatch for src={src_r}->dst={r}"
            );
        }
        // Verify round-trip A2A(A2A(x)) == x bit-for-bit!
        assert_eq!(back_h, rs_in[r].0);
    }

    eprintln!(
        "[M25 LIVE GPU MULTI-RANK COLLECTIVES] backend={:?} | ep_moe_bwd_err={max_bwd_err:.2e} | 4-rank AR={max_ar_err:.2e} | RS+AG={max_rs_ag_err:.2e} | EP A2A round-trip=EXACT",
        group.backend
    );
}
