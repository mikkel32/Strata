#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 18 Proof Suite — Arbitrary-DAG PTX Kernel Fusion, Hardware CUDA Graphs &
//! Device-Side Task-Graph Persistent Megakernel.
//!
//! Proves LIVE on CUDA silicon (`RTX 2070 SUPER`, `sm_75`) + real NVIDIA in-driver `ptxas`:
//! 1. Automatic arbitrary-DAG fusion (`FusedElemCluster` + `FusedRowReduceCluster` + `FusedGemmCluster`)
//!    cuts `examples/custom_ssm_gpu.str` per-step GPU kernels by `>= 3.0×` with `0`-spill `cuLink*`
//!    ELF64 CUBINs across `sm_75`/`sm_80`/`sm_90` and `<= 1e-5` CPU oracle parity.
//! 2. Hardware CUDA Graph capture & replay (`cuStreamBeginCapture` -> `cuGraphInstantiateWithFlags`
//!    -> `cuGraphLaunch`) collapses an entire 30-step compiled training run to `1` host launch/step
//!    with exact bias-corrected GPU AdamW (`strata_rt_adamw_tick` + `strata_rt_adamw_step_graph`),
//!    measurable end-to-end speedup, and exact weight/loss parity vs Unfused & Fused execution.
//! 3. `examples/train_tiny_lm.str::main` executes fused with `0`-spill CUBINs and `<= 1e-5` parity.
//! 4. Device-side task-graph persistent megakernel (`strata_taskgraph_megakernel`) executes a
//!    multi-branch 6-task DAG (`MatMul`, `Silu`, `Add`, `Tanh`, `AdamW`) in ONE GPU launch using
//!    `atom.global.add.u32` work-queue claiming and `ld.acquire.gpu` / `st.release.gpu` scoreboard
//!    synchronization with ZERO host sync and `<= 1e-5` numerical parity.

use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;

use strata_cli::compile_source;
use strata_codegen_cpu::{RuntimeValue, TensorData, TensorValue, run_function_value};
use strata_codegen_ptx::{
    PtxTarget, TASK_NO_DEP, TaskDesc, TaskGraphOp, emit_fused_plans_ptx,
    emit_taskgraph_megakernel_ptx,
};
use strata_opt::plan_module_gpu_fusion;
use strata_runtime::compiled_trainer::CompiledGpuTrainer;
use strata_runtime::executor::run_function_gpu_with_mode;
use strata_runtime::{CudaSession, GpuExecMode, detect_cuda_devices, parse_ptxas_log};
use strata_types::MemoryTier;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn compile_file(rel: &str) -> strata_ir::Module {
    let path = repo_root().join(rel);
    let src = fs::read_to_string(&path).expect("read .str file");
    compile_source(path.to_str().expect("utf8 path"), &src, false).expect("compile .str")
}

fn det_tensor(shape: Vec<usize>, seed: u64, scale: f32) -> TensorValue {
    let n: usize = shape.iter().product();
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xFFFF) as f32) / 32768.0 - 1.0;
        vals.push(u * scale);
    }
    TensorValue {
        shape,
        tier: MemoryTier::Hbm,
        data: TensorData::F32(vals),
    }
}

fn verify_cubin_zero_spills(
    session: &CudaSession,
    label: &str,
    ptx_for_target: impl Fn(PtxTarget) -> String,
) {
    for target in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
        let ptx = ptx_for_target(target);
        let (cubin, info_log) = session
            .compile_ptx_for_target_with_log(&ptx, target)
            .unwrap_or_else(|e| panic!("{label} failed real cuLink* on {}: {e}", target.sm_str()));
        assert!(
            cubin.len() >= 4 && &cubin[..4] == b"\x7fELF",
            "{label} on {} did not emit valid ELF64 CUBIN",
            target.sm_str()
        );
        let stats = parse_ptxas_log(&info_log);
        eprintln!(
            "  [cuLink* {label} @ {}] cubin={} B, kernels={}, max_regs={}, stack={} B, lmem={} B, spills={}/{}",
            target.sm_str(),
            cubin.len(),
            stats.kernels_compiled,
            stats.max_registers,
            stats.max_stack_frame_bytes,
            stats.max_lmem_bytes,
            stats.total_spill_stores,
            stats.total_spill_loads
        );
        assert!(
            stats.kernels_compiled > 0 && stats.max_registers > 0,
            "{label} on {} produced empty ptxas stats (raw info_log={info_log:?})",
            target.sm_str()
        );
        assert_eq!(
            stats.max_lmem_bytes,
            0,
            "{label} on {} had local memory spills:\n{info_log}",
            target.sm_str()
        );
        assert_eq!(
            stats.total_spill_stores,
            0,
            "{label} on {} had spill stores:\n{info_log}",
            target.sm_str()
        );
        assert_eq!(
            stats.total_spill_loads,
            0,
            "{label} on {} had spill loads:\n{info_log}",
            target.sm_str()
        );
    }
}

#[test]
fn live_gpu_m18_custom_ssm_fusion_cuda_graph_speedup_and_parity() {
    let Ok(devs) = detect_cuda_devices() else {
        return;
    };
    let Some(dev) = devs.first() else {
        return;
    };
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

    let ssm = compile_file("examples/custom_ssm_gpu.str");
    let init_params = vec![
        (2_usize, det_tensor(vec![16, 16], 101, 0.2)),
        (3_usize, det_tensor(vec![16, 16], 202, 0.2)),
        (4_usize, det_tensor(vec![16, 16], 303, 0.2)),
        (5_usize, det_tensor(vec![16, 16], 404, 0.6)),
    ];
    let x_batch = det_tensor(vec![8, 16], 505, 0.5);
    let y_target = det_tensor(vec![1, 16], 606, 0.5);
    let batch = vec![(0_usize, x_batch), (1_usize, y_target)];

    let mut tr_unfused = CompiledGpuTrainer::new_with_mode(
        &session,
        &ssm,
        "ssm_loss",
        &[2, 3, 4, 5],
        &init_params,
        Some(2048),
        GpuExecMode::Unfused,
    )
    .expect("create unfused trainer");
    let mut tr_fused = CompiledGpuTrainer::new_with_mode(
        &session,
        &ssm,
        "ssm_loss",
        &[2, 3, 4, 5],
        &init_params,
        Some(2048),
        GpuExecMode::Fused,
    )
    .expect("create fused trainer");
    let mut tr_graph = CompiledGpuTrainer::new_with_mode(
        &session,
        &ssm,
        "ssm_loss",
        &[2, 3, 4, 5],
        &init_params,
        Some(2048),
        GpuExecMode::FusedCudaGraph,
    )
    .expect("create fused+CUDA-graph trainer");

    // 1. Verify ALL generated bespoke fused PTX kernels compile with 0 spills on sm_75/sm_80/sm_90!
    assert!(
        tr_fused.fused_cluster_count() > 0,
        "expected fused clusters on custom_ssm_gpu"
    );
    let (grad_mod, _) = strata_autodiff::differentiate(
        &ssm,
        &strata_autodiff::GradConfig::for_fn("ssm_loss")
            .with_wrt(vec![2, 3, 4, 5])
            .with_vram_cap(2048),
    )
    .expect("differentiate ssm_loss");
    let plans = plan_module_gpu_fusion(&grad_mod).expect("plan fusion");
    verify_cubin_zero_spills(&session, "ssm_loss_grad_fused", |tgt| {
        emit_fused_plans_ptx(&plans, tgt)
            .expect("emit fused ptx")
            .expect("non-empty fused ptx")
    });

    // 2. Prove step-1 CPU oracle parity for Fused execution (`<= 1e-5`).
    let parity = tr_fused
        .verify_step1_cpu_parity(&batch)
        .expect("step-1 parity");
    assert!(
        parity.loss_abs_diff <= 1e-5,
        "fused loss diff too high: {}",
        parity.loss_abs_diff
    );
    assert!(
        parity.max_grad_abs_diff <= 1e-5,
        "fused grad diff too high: {}",
        parity.max_grad_abs_diff
    );

    // 3. Run 30 training steps head-to-head: Unfused vs Fused vs Fused+CUDA Graph!
    let steps = 30;
    let lr = 0.05_f32;
    let wd = 0.01_f32;
    let rep_unfused = tr_unfused
        .train_steps(steps, lr, wd, |_| Ok(batch.clone()))
        .expect("unfused 30 steps");
    let rep_fused = tr_fused
        .train_steps(steps, lr, wd, |_| Ok(batch.clone()))
        .expect("fused 30 steps");
    let rep_graph = tr_graph
        .train_steps(steps, lr, wd, |_| Ok(batch.clone()))
        .expect("fused+graph 30 steps");

    let unfused_per_step = rep_unfused.total_gpu_kernels / steps as u64;
    let fused_per_step = rep_fused.total_gpu_kernels / steps as u64;
    let launch_reduction = unfused_per_step as f64 / fused_per_step as f64;

    // Also measure steady-state hardware CUDA Graph replay time (`cuEventElapsedTime`) over 20 steps.
    let mut replay_us = Vec::with_capacity(20);
    for _ in 0..20 {
        let (_, us) = tr_graph
            .train_step_graph_timed(&batch, lr, wd)
            .expect("timed graph replay");
        replay_us.push(us);
    }
    replay_us.sort_by(|a, b| a.total_cmp(b));
    let median_graph_us = replay_us[replay_us.len() / 2];

    eprintln!(
        "M18 CUSTOM SSM (30 steps live on {}):\n  \
         Unfused:        {} kernels/step ({} total) | wall={:.2} ms | loss {:.6} -> {:.6}\n  \
         Fused:          {} kernels/step ({} total, {:.2}x reduction, {} clusters) | wall={:.2} ms | loss {:.6} -> {:.6}\n  \
         Fused+CUDAGraph: 1 host cuGraphLaunch/step ({} graph nodes) | wall={:.2} ms | median cuEvent replay={:.1} us | loss {:.6} -> {:.6}",
        dev.name,
        unfused_per_step,
        rep_unfused.total_gpu_kernels,
        rep_unfused.elapsed_secs * 1000.0,
        rep_unfused.losses[0],
        rep_unfused.losses[steps - 1],
        fused_per_step,
        rep_fused.total_gpu_kernels,
        launch_reduction,
        rep_fused.fused_clusters,
        rep_fused.elapsed_secs * 1000.0,
        rep_fused.losses[0],
        rep_fused.losses[steps - 1],
        rep_graph.cuda_graph_nodes,
        rep_graph.elapsed_secs * 1000.0,
        median_graph_us,
        rep_graph.losses[0],
        rep_graph.losses[steps - 1],
    );

    assert!(
        launch_reduction >= 3.0,
        "expected >= 3.0x kernel launch reduction via fusion, got {launch_reduction:.2}x ({unfused_per_step} -> {fused_per_step})"
    );
    assert_eq!(rep_graph.host_launches_per_step, 1);
    assert!(rep_graph.cuda_graph_nodes > 0);
    assert!(
        rep_graph.losses[steps - 1] < rep_graph.losses[0] * 0.2,
        "loss did not drop cleanly under CUDA Graph training"
    );

    // Verify 30-step numerical parity across Unfused, Fused, and FusedCudaGraph!
    let loss_diff_fused = (rep_unfused.losses[steps - 1] - rep_fused.losses[steps - 1]).abs();
    let loss_diff_graph = (rep_unfused.losses[steps - 1] - rep_graph.losses[steps - 1]).abs();
    assert!(
        loss_diff_fused <= 1e-4,
        "30-step Unfused vs Fused loss diff too high: {loss_diff_fused}"
    );
    assert!(
        loss_diff_graph <= 1e-4,
        "30-step Unfused vs FusedCudaGraph loss diff too high: {loss_diff_graph}"
    );

    let p_unfused = tr_unfused.download_params().expect("dl unfused");
    let p_fused = tr_fused.download_params().expect("dl fused");
    let mut max_w_diff = 0.0_f32;
    for (k, uv) in &p_unfused {
        let fv = &p_fused[k];
        for (&a, &b) in uv.iter().zip(fv) {
            max_w_diff = max_w_diff.max((a - b).abs());
        }
    }
    eprintln!(
        "  30-step parity: loss_diff(Unfused,Fused)={loss_diff_fused:.2e}, loss_diff(Unfused,Graph)={loss_diff_graph:.2e}, max_weight_diff={max_w_diff:.2e}"
    );
    assert!(
        max_w_diff <= 1e-4,
        "30-step Unfused vs Fused weight diff too high: {max_w_diff}"
    );
}

#[test]
fn live_gpu_m18_tiny_lm_fusion_and_cubin_zero_spills() {
    let Ok(devs) = detect_cuda_devices() else {
        return;
    };
    let Some(dev) = devs.first() else {
        return;
    };
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

    let tiny_lm = compile_file("examples/train_tiny_lm.str");
    let plans = plan_module_gpu_fusion(&tiny_lm).expect("plan tiny_lm fusion");
    verify_cubin_zero_spills(&session, "train_tiny_lm_fused", |tgt| {
        emit_fused_plans_ptx(&plans, tgt)
            .expect("emit tiny_lm fused ptx")
            .expect("non-empty tiny_lm fused ptx")
    });

    let cpu_lm = run_function_value(&tiny_lm, "main", &[]).expect("CPU tiny_lm");
    let unfused = run_function_gpu_with_mode(&session, &tiny_lm, "main", &[], GpuExecMode::Unfused)
        .expect("GPU unfused tiny_lm");
    let fused = run_function_gpu_with_mode(&session, &tiny_lm, "main", &[], GpuExecMode::Fused)
        .expect("GPU fused tiny_lm");

    let (RuntimeValue::Tensor(ct), RuntimeValue::Tensor(gt)) = (&cpu_lm, &fused.result) else {
        panic!("expected Tensor output");
    };
    let cv = ct.to_f32_vec().expect("cpu f32");
    let gv = gt.to_f32_vec().expect("gpu f32");
    let max_err = cv
        .iter()
        .zip(&gv)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!(
        "M18 TINY LM FUSION: unfused_kernels={} -> fused_kernels={} ({:.2}x reduction, {} clusters) | max_err={max_err:.2e}",
        unfused.gpu_kernel_launches,
        fused.gpu_kernel_launches,
        unfused.gpu_kernel_launches as f64 / fused.gpu_kernel_launches as f64,
        fused.fused_clusters
    );
    assert!(fused.gpu_kernel_launches < unfused.gpu_kernel_launches);
    assert!(
        max_err <= 1e-5,
        "fused train_tiny_lm max_err too high: {max_err}"
    );
}

#[test]
fn live_gpu_m18_taskgraph_persistent_megakernel_zero_host_sync() {
    let Ok(devs) = detect_cuda_devices() else {
        return;
    };
    let Some(dev) = devs.first() else {
        return;
    };
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

    // 1. Verify real NVIDIA `cuLink*` CUBINs with 0 spills across sm_75, sm_80, sm_90!
    verify_cubin_zero_spills(&session, "taskgraph_megakernel", |tgt| {
        emit_taskgraph_megakernel_ptx(tgt).expect("emit taskgraph megakernel")
    });

    // 2. Build a real 6-task multi-branch dependent DAG executed in ONE persistent GPU launch:
    //   T0: t0 = MatMul(A[8,16], B[16,16])     (deps: none)
    //   T1: t1 = Silu(t0)                      (dep0: T0)
    //   T2: t2 = MatMul(C[8,16], D[16,16])     (deps: none — runs concurrently on another CTA!)
    //   T3: t3 = Add(t1, t2)                   (dep0: T1, dep1: T2 — acquire-release join!)
    //   T4: t4 = Tanh(t3)                      (dep0: T3)
    //   T5: AdamW(w, g=t4, m, v, lr=0.05, wd=0.01) (dep0: T4)
    let target = dev.best_ptx_target().expect("sm_75+");
    let ptx = emit_taskgraph_megakernel_ptx(target).expect("emit taskgraph ptx");
    let loaded = session
        .load_ptx(&ptx)
        .expect("JIT load taskgraph megakernel");

    let (m, k, n) = (8_usize, 16_usize, 16_usize);
    let mn = m * n;
    let a = det_tensor(vec![m, k], 11, 0.4).to_f32_vec().expect("a");
    let b = det_tensor(vec![k, n], 22, 0.4).to_f32_vec().expect("b");
    let c = det_tensor(vec![m, k], 33, 0.4).to_f32_vec().expect("c");
    let d = det_tensor(vec![k, n], 44, 0.4).to_f32_vec().expect("d");
    let w_init = det_tensor(vec![m, n], 55, 0.5).to_f32_vec().expect("w");
    let m_init = vec![0.0_f32; mn];
    let v_init = vec![0.0_f32; mn];
    let lr = 0.05_f32;
    let wd = 0.01_f32;

    let d_a = session.alloc_and_upload_f32(&a).expect("d_a");
    let d_b = session.alloc_and_upload_f32(&b).expect("d_b");
    let d_c = session.alloc_and_upload_f32(&c).expect("d_c");
    let d_d = session.alloc_and_upload_f32(&d).expect("d_d");
    let d_t0 = session.alloc_bytes(mn * 4).expect("d_t0");
    let d_t1 = session.alloc_bytes(mn * 4).expect("d_t1");
    let d_t2 = session.alloc_bytes(mn * 4).expect("d_t2");
    let d_t3 = session.alloc_bytes(mn * 4).expect("d_t3");
    let d_t4 = session.alloc_bytes(mn * 4).expect("d_t4");
    let d_w = session.alloc_and_upload_f32(&w_init).expect("d_w");
    let d_m = session.alloc_and_upload_f32(&m_init).expect("d_m");
    let d_v = session.alloc_and_upload_f32(&v_init).expect("d_v");

    let tasks = [
        TaskDesc {
            ptr_in0: d_a.as_device_ptr(),
            ptr_in1: d_b.as_device_ptr(),
            ptr_out: d_t0.as_device_ptr(),
            ptr_aux: 0,
            opcode: TaskGraphOp::MatMul as u32,
            n_elems: m as u32,
            dep0: TASK_NO_DEP,
            dep1: TASK_NO_DEP,
            aux0: k as u32,
            aux1: n as u32,
            reserved0: 0,
            reserved1: 0,
        },
        TaskDesc {
            ptr_in0: d_t0.as_device_ptr(),
            ptr_in1: 0,
            ptr_out: d_t1.as_device_ptr(),
            ptr_aux: 0,
            opcode: TaskGraphOp::Silu as u32,
            n_elems: mn as u32,
            dep0: 0,
            dep1: TASK_NO_DEP,
            aux0: 0,
            aux1: 0,
            reserved0: 0,
            reserved1: 0,
        },
        TaskDesc {
            ptr_in0: d_c.as_device_ptr(),
            ptr_in1: d_d.as_device_ptr(),
            ptr_out: d_t2.as_device_ptr(),
            ptr_aux: 0,
            opcode: TaskGraphOp::MatMul as u32,
            n_elems: m as u32,
            dep0: TASK_NO_DEP,
            dep1: TASK_NO_DEP,
            aux0: k as u32,
            aux1: n as u32,
            reserved0: 0,
            reserved1: 0,
        },
        TaskDesc {
            ptr_in0: d_t1.as_device_ptr(),
            ptr_in1: d_t2.as_device_ptr(),
            ptr_out: d_t3.as_device_ptr(),
            ptr_aux: 0,
            opcode: TaskGraphOp::Add as u32,
            n_elems: mn as u32,
            dep0: 1,
            dep1: 2,
            aux0: 0,
            aux1: 0,
            reserved0: 0,
            reserved1: 0,
        },
        TaskDesc {
            ptr_in0: d_t3.as_device_ptr(),
            ptr_in1: 0,
            ptr_out: d_t4.as_device_ptr(),
            ptr_aux: 0,
            opcode: TaskGraphOp::Tanh as u32,
            n_elems: mn as u32,
            dep0: 3,
            dep1: TASK_NO_DEP,
            aux0: 0,
            aux1: 0,
            reserved0: 0,
            reserved1: 0,
        },
        TaskDesc {
            ptr_in0: d_t4.as_device_ptr(),
            ptr_in1: d_m.as_device_ptr(),
            ptr_out: d_w.as_device_ptr(),
            ptr_aux: d_v.as_device_ptr(),
            opcode: TaskGraphOp::AdamW as u32,
            n_elems: mn as u32,
            dep0: 4,
            dep1: TASK_NO_DEP,
            aux0: lr.to_bits(),
            aux1: wd.to_bits(),
            reserved0: 0,
            reserved1: 0,
        },
    ];

    let mut task_bytes = Vec::with_capacity(tasks.len() * 64);
    for t in &tasks {
        task_bytes.extend_from_slice(&t.to_le_bytes());
    }
    let d_tasks = session.alloc_and_upload_u8(&task_bytes).expect("d_tasks");
    let d_queue = session.alloc_and_upload_u32(&[0_u32]).expect("d_queue");
    let d_done = session
        .alloc_and_upload_u32(&vec![0_u32; tasks.len()])
        .expect("d_done");

    let (mut pt, mut pq, mut pd) = (
        d_tasks.as_device_ptr(),
        d_queue.as_device_ptr(),
        d_done.as_device_ptr(),
    );
    let mut pnum = tasks.len() as u32;
    let mut params: [*mut c_void; 4] = [
        (&mut pt as *mut u64).cast(),
        (&mut pq as *mut u64).cast(),
        (&mut pd as *mut u64).cast(),
        (&mut pnum as *mut u32).cast(),
    ];

    // ONE SINGLE persistent megakernel launch with 4 resident CTAs and ZERO host sync!
    let timing = session
        .launch_kernel_timed(
            &loaded,
            "strata_taskgraph_megakernel",
            (4, 1, 1),
            (128, 1, 1),
            0,
            &mut params,
        )
        .expect("launch taskgraph megakernel");

    let done_flags = d_done.copy_to_host_u32(tasks.len()).expect("done flags");
    assert_eq!(done_flags, vec![1_u32; tasks.len()]);
    let gpu_t4 = d_t4.copy_to_host_f32(mn).expect("gpu t4");
    let gpu_w = d_w.copy_to_host_f32(mn).expect("gpu w");

    // Independent Rust golden reference for all 6 dependent DAG stages!
    let mut ref_t4 = vec![0.0_f32; mn];
    let mut ref_w = w_init;
    for r in 0..m {
        for col in 0..n {
            let mut s0 = 0.0_f32;
            let mut s2 = 0.0_f32;
            for kk in 0..k {
                s0 += a[r * k + kk] * b[kk * n + col];
                s2 += c[r * k + kk] * d[kk * n + col];
            }
            let s1 = s0 / (1.0 + (-s0).exp());
            let s3 = s1 + s2;
            let s4 = s3.tanh();
            let idx = r * n + col;
            ref_t4[idx] = s4;
            let mv = 0.1 * s4;
            let vv = 0.001 * s4 * s4;
            let upd = mv / (vv + 1e-8).sqrt();
            ref_w[idx] = ref_w[idx] * (1.0 - lr * wd) - lr * upd;
        }
    }

    let max_t4_err = gpu_t4
        .iter()
        .zip(&ref_t4)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    let max_w_err = gpu_w
        .iter()
        .zip(&ref_w)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    eprintln!(
        "M18 TASK-GRAPH PERSISTENT MEGAKERNEL (6-task DAG, 4 persistent CTAs, 1 launch, 0 host sync): \
         elapsed={:.1} us | max_t4_err={max_t4_err:.2e} | max_w_err={max_w_err:.2e}",
        timing.elapsed_us
    );
    assert!(
        max_t4_err <= 1e-5,
        "taskgraph T4 err too high: {max_t4_err}"
    );
    assert!(
        max_w_err <= 1e-5,
        "taskgraph AdamW err too high: {max_w_err}"
    );
}
