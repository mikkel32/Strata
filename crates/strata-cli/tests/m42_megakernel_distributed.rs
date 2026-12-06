//! Milestone 42 — L2-Pinned Persistent Megakernel v2 & Overlapped ZeRO-2 / FSDP2
//! Distributed Collective Engine: Real CUBIN (0-Spill), Live RTX 2070 SUPER Parity,
//! Wall-Clock Speedup, 4-Rank Multi-Stream Hardware Overlap, and NVLink Roofline Proof.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::process::Command;

use strata_codegen_ptx::{
    PtxTarget, TASK_NO_DEP, TaskDesc, TaskGraphOp, emit_l2_pinned_megakernel_v2_ptx,
};
use strata_ir::{
    SchedKernel, SchedModule, SchedOp, StageKind, SyncKind, WorkQueueTile, lower_program,
    print_sched_module, verify_sched_module,
};
use strata_roofline::{GpuTarget, analyze_distributed_overlap, analyze_function};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaEvent, CudaSession, Fsdp2Zero2Engine};
use strata_syntax::parse;
use strata_types::check_program;

fn assert_zero_spills_cubin(session: &CudaSession, label: &str, ptx: &str, target: PtxTarget) {
    let res = session.compile_ptx_for_target_with_opts(ptx, target, None);
    assert!(
        res.is_ok(),
        "{label} ({}) cuLink failed: {:?}",
        target.sm_str(),
        res.err()
    );
    let Ok((cubin, log)) = res else {
        return;
    };
    assert!(
        cubin.len() >= 4 && &cubin[..4] == b"\x7fELF",
        "{label} ({}) did not produce ELF64 CUBIN",
        target.sm_str()
    );
    for line in log.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.contains("spill stores") {
            assert!(
                lower.contains("0 bytes spill stores") && lower.contains("0 bytes spill loads"),
                "{label} ({}) spilled registers!\n{log}",
                target.sm_str()
            );
        }
        if lower.contains("stack frame") {
            assert!(
                lower.contains("0 bytes stack frame"),
                "{label} ({}) allocated stack frame!\n{log}",
                target.sm_str()
            );
        }
    }
}

#[test]
fn m42_sched_ir_l2_affinity_and_zero_spill_cubins() {
    // 1. Valid SM-pinned L2-affinity SchedModule passes strict verifier & deterministic printer.
    let valid_mod = SchedModule {
        kernels: vec![SchedKernel {
            name: "l2_pinned_step".to_owned(),
            target_sms: 40,
            persistent_ctas: 40,
            vram_cap_bytes: Some(1_048_576),
            peak_saved_hbm_bytes: 262_144,
            peak_sram_bytes: 16_384,
            rematerialized_ops: 0,
            zero_host_sync: true,
            stages: vec![
                StageKind::Forward,
                StageKind::Backward,
                StageKind::OptimizerUpdate,
            ],
            work_queue: vec![
                WorkQueueTile {
                    stage: StageKind::Forward,
                    task_id: 0,
                    op_label: "res_silu_l0".to_owned(),
                    tile_m: 64,
                    tile_n: 64,
                    sram_bytes: 8192,
                    hbm_bytes: 16384,
                    affinity_sm: 3,
                    l2_group_id: 3,
                    layer_idx: 0,
                    deps: vec![],
                },
                WorkQueueTile {
                    stage: StageKind::Backward,
                    task_id: 1,
                    op_label: "res_silu_bwd_l0".to_owned(),
                    tile_m: 64,
                    tile_n: 64,
                    sram_bytes: 8192,
                    hbm_bytes: 16384,
                    affinity_sm: 3,
                    l2_group_id: 3,
                    layer_idx: 0,
                    deps: vec![0],
                },
                WorkQueueTile {
                    stage: StageKind::OptimizerUpdate,
                    task_id: 2,
                    op_label: "adamw_l0".to_owned(),
                    tile_m: 64,
                    tile_n: 64,
                    sram_bytes: 4096,
                    hbm_bytes: 16384,
                    affinity_sm: 3,
                    l2_group_id: 3,
                    layer_idx: 0,
                    deps: vec![1],
                },
            ],
            ops: vec![
                SchedOp::ZeroHostSyncMarker,
                SchedOp::ClaimAffinityQueue {
                    sm_id: 3,
                    l2_group_id: 3,
                    stage: StageKind::Forward,
                },
                SchedOp::ExecuteStage {
                    stage: StageKind::Forward,
                    op_count: 1,
                    sram_bytes: 8192,
                    flops: 65536,
                },
                SchedOp::ScoreboardSignal { task_id: 0 },
                SchedOp::GridBarrier {
                    barrier_id: 1,
                    sync: SyncKind::GridAtomicBarrier,
                },
                SchedOp::ScoreboardWait { dep_task_id: 0 },
                SchedOp::ExecuteStage {
                    stage: StageKind::Backward,
                    op_count: 1,
                    sram_bytes: 8192,
                    flops: 131072,
                },
                SchedOp::ScoreboardSignal { task_id: 1 },
                SchedOp::GridBarrier {
                    barrier_id: 2,
                    sync: SyncKind::GridAtomicBarrier,
                },
                SchedOp::ScoreboardWait { dep_task_id: 1 },
                SchedOp::ExecuteStage {
                    stage: StageKind::OptimizerUpdate,
                    op_count: 1,
                    sram_bytes: 4096,
                    flops: 32768,
                },
                SchedOp::ScoreboardSignal { task_id: 2 },
            ],
        }],
    };
    assert!(verify_sched_module(&valid_mod, Some(48 * 1024)).is_ok());
    let printed = print_sched_module(&valid_mod);
    assert!(printed.contains("sm=3 l2_grp=3"));
    assert!(printed.contains("scoreboard.acquire_wait task#0"));
    assert!(printed.contains("scoreboard.release_signal task#2"));

    // 2. Illegal SM affinity & cyclic/forward dependency MUST be rejected by SchedIR verifier!
    let mut bad_mod = valid_mod.clone();
    bad_mod.kernels[0].work_queue[0].affinity_sm = 99;
    bad_mod.kernels[0].work_queue[0].deps = vec![2]; // forward cyclic dep!
    let errs = verify_sched_module(&bad_mod, Some(48 * 1024)).expect_err("must reject invalid DAG");
    assert!(
        errs.iter().any(|e| e.message.contains("affinity_sm"))
            && errs.iter().any(|e| e.message.contains("non-acyclic")),
        "expected both affinity_sm and non-acyclic errors, got: {errs:?}"
    );

    // 3. Real NVIDIA cuLink* ELF64 CUBIN zero-spill verification across sm_75..sm_100a!
    let session = CudaSession::new(0).expect("CUDA GPU required for M42 CUBIN test");
    for target in [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm100a,
    ] {
        let ptx = emit_l2_pinned_megakernel_v2_ptx(target).expect("emit L2 megakernel v2 PTX");
        assert!(ptx.contains("strata_l2_pinned_megakernel_v2"));
        assert!(ptx.contains("ld.acquire.gpu.global.u32"));
        assert!(ptx.contains("st.release.gpu.global.u32"));
        assert_zero_spills_cubin(&session, "l2_megakernel_v2", &ptx, target);
    }
}

#[test]
fn live_gpu_m42_l2_pinned_megakernel_v2_parity_and_speedup() {
    let session = CudaSession::new(0).expect("CUDA GPU required");
    let target = PtxTarget::parse_name(&format!(
        "sm_{}{}",
        session.device.compute_major, session.device.compute_minor
    ))
    .unwrap_or(PtxTarget::Sm75);
    let ptx = emit_l2_pinned_megakernel_v2_ptx(target).expect("emit L2 megakernel v2");
    let module = session.load_ptx(&ptx).expect("load L2 megakernel v2");
    let mega_name = "strata_l2_pinned_megakernel_v2";

    // 16-layer dependent ResidualSiLU Fwd + Backward VJP + Bias-Corrected AdamW DAG
    // partitioned across `num_sms` SM-pinned L2-affinity queues!
    // Each SM owns a 1,024-float (4 KiB) slice across all 16 layers -> total active working set
    // across 40 SMs = 40 * 4 KiB * 17 layers = 2.72 MiB (< 4 MiB L2 cache on RTX 2070 SUPER!).
    let num_sms = (session.device.sm_count as usize).clamp(16, 40);
    let tile_elems: usize = 1024;
    let total_elems = num_sms * tile_elems;
    let num_layers: usize = 16;
    let alpha: f32 = 0.25;
    let g_scale: f32 = 0.5;
    let lr: f32 = 1e-2;
    let wd: f32 = 1e-2;
    let inv_bc1: f32 = 1.0 / (1.0 - 0.9_f32);
    let inv_bc2: f32 = 1.0 / (1.0 - 0.999_f32);

    // Deterministic inputs & initial weights
    let h0_host: Vec<f32> = (0..total_elems)
        .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02)
        .collect();
    let dy_top_host: Vec<f32> = (0..total_elems)
        .map(|i| (((i * 19 + 7) % 53) as f32 - 26.0) * 0.01)
        .collect();
    let w_init_host: Vec<Vec<f32>> = (0..num_layers)
        .map(|l| {
            (0..total_elems)
                .map(|i| (((i * 13 + l * 41 + 5) % 89) as f32 - 44.0) * 0.01)
                .collect()
        })
        .collect();

    // ---- 1. Exact CPU FP64 Reference ----
    let mut h_cpu = vec![vec![0.0_f64; total_elems]; num_layers + 1];
    for i in 0..total_elems {
        h_cpu[0][i] = f64::from(h0_host[i]);
    }
    for l in 0..num_layers {
        let (prev, next) = h_cpu.split_at_mut(l + 1);
        for (&x, dst) in prev[l].iter().zip(&mut next[0]) {
            let sig = 1.0 / (1.0 + (-x).exp());
            *dst = (x * sig) * f64::from(alpha) + x;
        }
    }
    let mut dy_cpu: Vec<f64> = dy_top_host.iter().map(|&v| f64::from(v)).collect();
    let mut w_cpu: Vec<Vec<f64>> = w_init_host
        .iter()
        .map(|wl| wl.iter().map(|&v| f64::from(v)).collect())
        .collect();
    for l in (0..num_layers).rev() {
        let mut dx_next = vec![0.0_f64; total_elems];
        for i in 0..total_elems {
            let x = h_cpu[l][i];
            let dy = dy_cpu[i];
            let sig = 1.0 / (1.0 + (-x).exp());
            let silu = x * sig;
            let silu_p = sig * (1.0 + x * (1.0 - sig));
            dx_next[i] = dy * (1.0 + f64::from(alpha) * silu_p);
            let g = dy * silu * f64::from(g_scale);
            let m = 0.1 * g;
            let v = 0.001 * g * g;
            let m_hat = m * f64::from(inv_bc1);
            let v_hat = v * f64::from(inv_bc2);
            let step = m_hat / (v_hat.sqrt() + 1e-8);
            w_cpu[l][i] =
                w_cpu[l][i] * (1.0 - f64::from(lr) * f64::from(wd)) - f64::from(lr) * step;
        }
        dy_cpu = dx_next;
    }

    // ---- 2. Allocate GPU buffers for L2-Pinned Persistent Megakernel v2 ----
    let mut d_h = Vec::with_capacity(num_layers + 1);
    d_h.push(session.alloc_and_upload_f32(&h0_host).expect("h0"));
    for _ in 0..num_layers {
        d_h.push(session.alloc_bytes(total_elems * 4).expect("h_l"));
    }
    let d_dy_a = session.alloc_and_upload_f32(&dy_top_host).expect("dy_a");
    let d_dy_b = session.alloc_bytes(total_elems * 4).expect("dy_b");
    let mut d_g = Vec::with_capacity(num_layers);
    let mut d_w = Vec::with_capacity(num_layers);
    let mut d_m = Vec::with_capacity(num_layers);
    let mut d_v = Vec::with_capacity(num_layers);
    for wl in &w_init_host {
        d_g.push(session.alloc_bytes(total_elems * 4).expect("g"));
        d_w.push(session.alloc_and_upload_f32(wl).expect("w"));
        d_m.push(
            session
                .alloc_and_upload_f32(&vec![0.0_f32; total_elems])
                .expect("m"),
        );
        d_v.push(
            session
                .alloc_and_upload_f32(&vec![0.0_f32; total_elems])
                .expect("v"),
        );
    }

    // Build SM-pinned L2-affinity DAG: per SM, 16 Fwd -> 16 Bwd -> 16 AdamW = 48 chained tasks!
    let tasks_per_sm = num_layers * 3;
    let total_tasks = num_sms * tasks_per_sm;
    let mut tasks = Vec::with_capacity(total_tasks);
    let mut sm_offsets = Vec::with_capacity(num_sms + 1);
    let mut sm_queue = Vec::with_capacity(total_tasks);
    sm_offsets.push(0_u32);

    for sm in 0..num_sms {
        let byte_off = (sm * tile_elems * 4) as u64;
        let base_tid = tasks.len() as u32;
        // 16 Fwd ResidualSiLU tasks pinned to `sm`
        for l in 0..num_layers {
            let tid = base_tid + l as u32;
            let dep0 = if l == 0 { TASK_NO_DEP } else { tid - 1 };
            tasks.push(TaskDesc {
                ptr_in0: d_h[l].as_device_ptr() + byte_off,
                ptr_in1: d_h[l].as_device_ptr() + byte_off,
                ptr_out: d_h[l + 1].as_device_ptr() + byte_off,
                ptr_aux: 0,
                opcode: TaskGraphOp::ResidualSilu as u32,
                n_elems: tile_elems as u32,
                dep0,
                dep1: TASK_NO_DEP,
                aux0: alpha.to_bits(),
                aux1: 0,
                reserved0: 0,
                reserved1: 0,
            });
            sm_queue.push(tid);
        }
        // 16 Backward ResidualSiLU_Bwd tasks (ping-pong d_dy_a / d_dy_b) pinned to SAME `sm`!
        for rev in 0..num_layers {
            let l = num_layers - 1 - rev;
            let tid = base_tid + (num_layers + rev) as u32;
            let dep0 = tid - 1;
            let (dy_in, dy_out) = if rev % 2 == 0 {
                (d_dy_a.as_device_ptr(), d_dy_b.as_device_ptr())
            } else {
                (d_dy_b.as_device_ptr(), d_dy_a.as_device_ptr())
            };
            tasks.push(TaskDesc {
                ptr_in0: d_h[l].as_device_ptr() + byte_off,
                ptr_in1: dy_in + byte_off,
                ptr_out: dy_out + byte_off,
                ptr_aux: d_g[l].as_device_ptr() + byte_off,
                opcode: TaskGraphOp::ResidualSiluBwd as u32,
                n_elems: tile_elems as u32,
                dep0,
                dep1: TASK_NO_DEP,
                aux0: alpha.to_bits(),
                aux1: g_scale.to_bits(),
                reserved0: 0,
                reserved1: 0,
            });
            sm_queue.push(tid);
        }
        // 16 AdamW optimizer update tasks pinned to SAME `sm`!
        for l in 0..num_layers {
            let tid = base_tid + (2 * num_layers + l) as u32;
            let bwd_rev = num_layers - 1 - l;
            let bwd_dep = base_tid + (num_layers + bwd_rev) as u32;
            tasks.push(TaskDesc {
                ptr_in0: d_g[l].as_device_ptr() + byte_off,
                ptr_in1: d_m[l].as_device_ptr() + byte_off,
                ptr_out: d_w[l].as_device_ptr() + byte_off,
                ptr_aux: d_v[l].as_device_ptr() + byte_off,
                opcode: TaskGraphOp::AdamW as u32,
                n_elems: tile_elems as u32,
                dep0: bwd_dep,
                dep1: TASK_NO_DEP,
                aux0: lr.to_bits(),
                aux1: wd.to_bits(),
                reserved0: inv_bc1.to_bits(),
                reserved1: inv_bc2.to_bits(),
            });
            sm_queue.push(tid);
        }
        sm_offsets.push(sm_queue.len() as u32);
    }

    let mut task_bytes = Vec::with_capacity(tasks.len() * 64);
    for t in &tasks {
        task_bytes.extend_from_slice(&t.to_le_bytes());
    }
    let d_tasks = session.alloc_and_upload_u8(&task_bytes).expect("tasks");
    let d_sm_off = session.alloc_and_upload_u32(&sm_offsets).expect("sm_off");
    let d_sm_q = session.alloc_and_upload_u32(&sm_queue).expect("sm_q");
    let d_sb = session
        .alloc_and_upload_u32(&vec![0_u32; total_tasks])
        .expect("sb");

    // Launch ONE single persistent megakernel for the entire 16-layer Fwd+Bwd+AdamW step!
    let mut p0 = d_tasks.as_device_ptr();
    let mut p1 = d_sm_off.as_device_ptr();
    let mut p2 = d_sm_q.as_device_ptr();
    let mut p3 = d_sb.as_device_ptr();
    let mut p4 = num_sms as u32;
    let mut params: [*mut c_void; 5] = [
        (&mut p0 as *mut u64).cast(),
        (&mut p1 as *mut u64).cast(),
        (&mut p2 as *mut u64).cast(),
        (&mut p3 as *mut u64).cast(),
        (&mut p4 as *mut u32).cast(),
    ];
    session
        .launch_kernel_async(
            &module,
            mega_name,
            (num_sms as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut params,
        )
        .expect("launch L2 megakernel v2");
    session.synchronize().expect("sync");

    // Verify exact <= 1e-5 parity across final activation, input gradient, AND updated AdamW weights!
    let h_top_gpu = d_h[num_layers]
        .copy_to_host_f32(total_elems)
        .expect("h_top");
    let dx0_buf = if num_layers.is_multiple_of(2) {
        &d_dy_a
    } else {
        &d_dy_b
    };
    let dx0_gpu = dx0_buf.copy_to_host_f32(total_elems).expect("dx0");
    let w0_gpu = d_w[0].copy_to_host_f32(total_elems).expect("w0");
    let wlast_gpu = d_w[num_layers - 1]
        .copy_to_host_f32(total_elems)
        .expect("wlast");

    let err_h = h_top_gpu
        .iter()
        .zip(&h_cpu[num_layers])
        .map(|(&g, &c)| (f64::from(g) - c).abs())
        .fold(0.0_f64, f64::max);
    let err_dx = dx0_gpu
        .iter()
        .zip(&dy_cpu)
        .map(|(&g, &c)| (f64::from(g) - c).abs())
        .fold(0.0_f64, f64::max);
    let err_w0 = w0_gpu
        .iter()
        .zip(&w_cpu[0])
        .map(|(&g, &c)| (f64::from(g) - c).abs())
        .fold(0.0_f64, f64::max);
    let err_wl = wlast_gpu
        .iter()
        .zip(&w_cpu[num_layers - 1])
        .map(|(&g, &c)| (f64::from(g) - c).abs())
        .fold(0.0_f64, f64::max);

    assert!(err_h <= 1e-5, "L2 megakernel fwd h_16 err {err_h:.3e}");
    assert!(err_dx <= 1e-5, "L2 megakernel bwd dx_0 err {err_dx:.3e}");
    assert!(err_w0 <= 1e-5, "L2 megakernel AdamW w_0 err {err_w0:.3e}");
    assert!(err_wl <= 1e-5, "L2 megakernel AdamW w_15 err {err_wl:.3e}");

    // ---- 3. Measure Real Hardware Speedup vs Sequential 48-Kernel Host Dispatch ----
    // Sequential baseline: launch the exact same 48 layer stages as 48 separate 1-task-per-SM
    // host kernel dispatches (flushing/re-dispatching across layers just like eager kernels).
    let mut stage_offs = Vec::with_capacity(tasks_per_sm);
    let mut stage_qs = Vec::with_capacity(tasks_per_sm);
    for st in 0..tasks_per_sm {
        let mut offs = Vec::with_capacity(num_sms + 1);
        let mut q = Vec::with_capacity(num_sms);
        offs.push(0_u32);
        for sm in 0..num_sms {
            q.push((sm * tasks_per_sm + st) as u32);
            offs.push(q.len() as u32);
        }
        stage_offs.push(session.alloc_and_upload_u32(&offs).expect("so"));
        stage_qs.push(session.alloc_and_upload_u32(&q).expect("sq"));
    }

    let iters = 25;
    let ev_s = CudaEvent::new_timed(&session).expect("ev_s");
    let ev_e = CudaEvent::new_timed(&session).expect("ev_e");
    let zero_sb = vec![0_u32; total_tasks];

    // Warmup both paths
    d_sb.copy_from_host_u32(&zero_sb).expect("z");
    session
        .launch_kernel_async(
            &module,
            mega_name,
            (num_sms as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut params,
        )
        .expect("warmup");
    session.synchronize().expect("sync");

    // Time 1-launch L2-Pinned Persistent Megakernel v2 (zero mid-step host sync!)
    let mut mega_total_ms = 0.0_f64;
    for _ in 0..iters {
        d_sb.copy_from_host_u32(&zero_sb).expect("z");
        session.synchronize().expect("sync");
        ev_s.record_default().expect("rec_s");
        session
            .launch_kernel_async(
                &module,
                mega_name,
                (num_sms as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
            .expect("mega");
        ev_e.record_default().expect("rec_e");
        ev_e.synchronize().expect("ev_sync");
        mega_total_ms += f64::from(ev_s.elapsed_ms(&ev_e).expect("ms"));
    }
    let mega_ms = mega_total_ms / f64::from(iters);

    // Time 48-launch sequential host dispatch
    let mut seq_total_ms = 0.0_f64;
    for _ in 0..iters {
        d_sb.copy_from_host_u32(&zero_sb).expect("z");
        session.synchronize().expect("sync");
        ev_s.record_default().expect("rec_s");
        for st in 0..tasks_per_sm {
            let mut sp0 = d_tasks.as_device_ptr();
            let mut sp1 = stage_offs[st].as_device_ptr();
            let mut sp2 = stage_qs[st].as_device_ptr();
            let mut sp3 = d_sb.as_device_ptr();
            let mut sp4 = num_sms as u32;
            let mut sparams: [*mut c_void; 5] = [
                (&mut sp0 as *mut u64).cast(),
                (&mut sp1 as *mut u64).cast(),
                (&mut sp2 as *mut u64).cast(),
                (&mut sp3 as *mut u64).cast(),
                (&mut sp4 as *mut u32).cast(),
            ];
            session
                .launch_kernel_async(
                    &module,
                    mega_name,
                    (num_sms as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut sparams,
                )
                .expect("seq stage");
        }
        ev_e.record_default().expect("rec_e");
        ev_e.synchronize().expect("ev_sync");
        seq_total_ms += f64::from(ev_s.elapsed_ms(&ev_e).expect("ms"));
    }
    let seq_ms = seq_total_ms / f64::from(iters);
    let speedup = seq_ms / mega_ms.max(1e-6);

    eprintln!(
        "[M42A L2-Pinned Megakernel v2] 16L Fwd+Bwd+AdamW ({total_tasks} tasks, 1 launch vs 48): mega={mega_ms:.3} ms vs seq={seq_ms:.3} ms -> {speedup:.2}x FASTER | max_err=({err_h:.2e}, {err_dx:.2e}, {err_w0:.2e}, {err_wl:.2e})"
    );
    assert!(
        speedup > 1.25,
        "L2-pinned persistent megakernel v2 must beat 48-launch sequential dispatch: mega={mega_ms:.3} ms vs seq={seq_ms:.3} ms ({speedup:.2}x)"
    );
}

#[test]
fn live_gpu_m42_zero2_fsdp2_4rank_overlap_and_zero_drift() {
    let session = CudaSession::new(0).expect("CUDA GPU required");
    let kernels = GpuKernelLib::load(&session).expect("load GpuKernelLib");
    let world_size: usize = 4;
    let num_layers: usize = 6;
    let d: usize = 256; // 256x256 weights = 65,536 floats/layer (256 KiB), 4 shards x 16,384 floats
    let w_elems = d * d;
    let shard_elems = w_elems / world_size;
    let m_rank: usize = 128; // tokens/rank -> 512 global batch across 4 ranks!
    let lr: f32 = 1e-2;
    let wd: f32 = 1e-2;

    let engine = Fsdp2Zero2Engine::new(&session, world_size, 2, w_elems).expect("Fsdp2Zero2Engine");

    // Deterministic per-layer weights & per-rank inputs/upstream grads
    let w_init: Vec<Vec<f32>> = (0..num_layers)
        .map(|l| {
            (0..w_elems)
                .map(|i| (((i * 17 + l * 31 + 3) % 79) as f32 - 39.0) * 0.005)
                .collect()
        })
        .collect();
    let x_ranks: Vec<Vec<f32>> = (0..world_size)
        .map(|r| {
            (0..m_rank * d)
                .map(|i| (((i * 23 + r * 43 + 11) % 67) as f32 - 33.0) * 0.01)
                .collect()
        })
        .collect();
    let dy_ranks: Vec<Vec<f32>> = (0..world_size)
        .map(|r| {
            (0..m_rank * d)
                .map(|i| (((i * 29 + r * 59 + 7) % 61) as f32 - 30.0) * 0.01)
                .collect()
        })
        .collect();

    // ---- 1. Unsharded Single-Rank Reference (Global Batch = sum over all 4 ranks!) ----
    // Forward y_l = X_l @ W_l; Backward dW_l = sum_r (X_r^T @ dY_r)
    let mut ref_dw: Vec<Vec<f32>> = Vec::with_capacity(num_layers);
    let mut ref_w_after: Vec<Vec<f32>> = Vec::with_capacity(num_layers);
    let mut d_ref_x_ranks = Vec::with_capacity(world_size);
    let mut d_ref_dy_ranks = Vec::with_capacity(world_size);
    for r in 0..world_size {
        d_ref_x_ranks.push(session.alloc_and_upload_f32(&x_ranks[r]).expect("xr"));
        d_ref_dy_ranks.push(session.alloc_and_upload_f32(&dy_ranks[r]).expect("dyr"));
    }
    let d_ref_dw_part = session.alloc_bytes(w_elems * 4).expect("dwp");
    let d_ref_xt = session.alloc_bytes(m_rank * d * 4).expect("xt");
    let d_ref_dw_acc = session.alloc_bytes(w_elems * 4).expect("dwa");
    let d_ref_m = session.alloc_bytes(w_elems * 4).expect("rm");
    let d_ref_v = session.alloc_bytes(w_elems * 4).expect("rv");

    for (l, wl) in w_init.iter().enumerate() {
        let d_wl = session.alloc_and_upload_f32(wl).expect("wl");
        kernels
            .fill_f32(&d_ref_dw_acc, 0.0, w_elems as u32)
            .expect("z");
        for r in 0..world_size {
            // Distinct per-layer gradient input via deterministic per-layer scale = 1 + 0.1*l
            kernels
                .transpose_f32(&d_ref_x_ranks[r], &d_ref_xt, m_rank as u32, d as u32)
                .expect("xt");
            kernels
                .gemm_f32(
                    &d_ref_xt,
                    &d_ref_dy_ranks[r],
                    &d_ref_dw_part,
                    d as u32,
                    m_rank as u32,
                    d as u32,
                )
                .expect("dw_mm");
            if l > 0 {
                kernels
                    .scale_inplace_f32(&d_ref_dw_part, w_elems as u32, 1.0 + 0.1 * (l as f32))
                    .expect("sc");
            }
            kernels
                .add_inplace_f32(&d_ref_dw_acc, &d_ref_dw_part, w_elems as u32)
                .expect("acc");
        }
        kernels.fill_f32(&d_ref_m, 0.0, w_elems as u32).expect("zm");
        kernels.fill_f32(&d_ref_v, 0.0, w_elems as u32).expect("zv");
        kernels
            .adamw_step(
                &d_wl,
                &d_ref_dw_acc,
                &d_ref_m,
                &d_ref_v,
                w_elems as u32,
                lr,
                wd,
                1,
            )
            .expect("ref adamw");
        session.synchronize().expect("sync");
        ref_dw.push(d_ref_dw_acc.copy_to_host_f32(w_elems).expect("dw"));
        ref_w_after.push(d_wl.copy_to_host_f32(w_elems).expect("w_after"));
    }

    // ---- 2. 4-Rank Sharded FSDP2 + ZeRO-2 Overlapped Multi-Stream Execution ----
    // Each rank owns ONLY 1/4 of W_l, m_l, v_l, and grad_shard_l!
    let mut w_shards = Vec::with_capacity(num_layers);
    let mut m_shards = Vec::with_capacity(num_layers);
    let mut v_shards = Vec::with_capacity(num_layers);
    let mut g_shards = Vec::with_capacity(num_layers);
    let mut w_gathered = Vec::with_capacity(num_layers);
    let mut dw_full_ranks = Vec::with_capacity(num_layers);
    for wl in &w_init {
        let mut ws = Vec::with_capacity(world_size);
        let mut ms = Vec::with_capacity(world_size);
        let mut vs = Vec::with_capacity(world_size);
        let mut gs = Vec::with_capacity(world_size);
        let mut wg = Vec::with_capacity(world_size);
        let mut df = Vec::with_capacity(world_size);
        for r in 0..world_size {
            let slice = &wl[r * shard_elems..(r + 1) * shard_elems];
            ws.push(session.alloc_and_upload_f32(slice).expect("ws"));
            ms.push(
                session
                    .alloc_and_upload_f32(&vec![0.0_f32; shard_elems])
                    .expect("ms"),
            );
            vs.push(
                session
                    .alloc_and_upload_f32(&vec![0.0_f32; shard_elems])
                    .expect("vs"),
            );
            gs.push(session.alloc_bytes(shard_elems * 4).expect("gs"));
            wg.push(session.alloc_bytes(w_elems * 4).expect("wg"));
            df.push(session.alloc_bytes(w_elems * 4).expect("df"));
        }
        w_shards.push(ws);
        m_shards.push(ms);
        v_shards.push(vs);
        g_shards.push(gs);
        w_gathered.push(wg);
        dw_full_ranks.push(df);
    }
    let d_y_tmp = session.alloc_bytes(m_rank * d * 4).expect("yt");
    let d_xt_tmp = session.alloc_bytes(m_rank * d * 4).expect("xtt");

    let run_step = |overlapped: bool, update_weights: bool| -> f32 {
        let ev_s = CudaEvent::new_timed(&session).expect("es");
        let ev_e = CudaEvent::new_timed(&session).expect("ee");
        let comp_s = engine.group.overlap.compute_stream.raw();
        let prev = kernels.active_stream();
        kernels.set_active_stream(comp_s);
        session.synchronize().expect("pre_sync");
        ev_s.record(&engine.group.overlap.compute_stream)
            .expect("rs");

        // Forward with FSDP2 all_gather prefetching layer l+1 on high-priority comm_stream!
        let ws0: Vec<_> = w_shards[0].iter().collect();
        let wg0: Vec<_> = w_gathered[0].iter().collect();
        engine
            .prefetch_layer_all_gather(0, &ws0, &wg0, shard_elems)
            .expect("pf0");
        if !overlapped {
            engine.group.overlap.comm_stream.synchronize().expect("cs");
        }
        for l in 0..num_layers {
            engine.wait_layer_weights_on_compute(l).expect("wl");
            if l + 1 < num_layers {
                let ws_n: Vec<_> = w_shards[l + 1].iter().collect();
                let wg_n: Vec<_> = w_gathered[l + 1].iter().collect();
                engine
                    .prefetch_layer_all_gather(l + 1, &ws_n, &wg_n, shard_elems)
                    .expect("pf_n");
                if !overlapped {
                    engine.group.overlap.comm_stream.synchronize().expect("cs");
                }
            }
            for r in 0..world_size {
                kernels
                    .gemm_f32(
                        &d_ref_x_ranks[r],
                        &w_gathered[l][r],
                        &d_y_tmp,
                        m_rank as u32,
                        d as u32,
                        d as u32,
                    )
                    .expect("fwd_mm");
            }
            if !overlapped {
                engine
                    .group
                    .overlap
                    .compute_stream
                    .synchronize()
                    .expect("cms");
            }
        }

        // Backward with ZeRO-2 reduce_scatter draining layer l grads on high-priority comm_stream
        // overlapped directly with backward dW GEMMs of layer l-1 on compute_stream!
        for l in (0..num_layers).rev() {
            for r in 0..world_size {
                kernels
                    .transpose_f32(&d_ref_x_ranks[r], &d_xt_tmp, m_rank as u32, d as u32)
                    .expect("xt");
                kernels
                    .gemm_f32(
                        &d_xt_tmp,
                        &d_ref_dy_ranks[r],
                        &dw_full_ranks[l][r],
                        d as u32,
                        m_rank as u32,
                        d as u32,
                    )
                    .expect("bwd_dw");
                if l > 0 {
                    kernels
                        .scale_inplace_f32(
                            &dw_full_ranks[l][r],
                            w_elems as u32,
                            1.0 + 0.1 * (l as f32),
                        )
                        .expect("sc");
                }
            }
            if !overlapped {
                engine
                    .group
                    .overlap
                    .compute_stream
                    .synchronize()
                    .expect("cms");
            }
            let df_refs: Vec<_> = dw_full_ranks[l].iter().collect();
            let gs_refs: Vec<_> = g_shards[l].iter().collect();
            engine
                .drain_layer_reduce_scatter(l, &df_refs, &gs_refs, w_elems)
                .expect("rs_l");
            if !overlapped {
                engine.group.overlap.comm_stream.synchronize().expect("cs");
            }
        }

        for l in 0..num_layers {
            engine.wait_layer_scatter_on_compute(l).expect("wsc");
            if update_weights {
                for r in 0..world_size {
                    kernels
                        .adamw_step(
                            &w_shards[l][r],
                            &g_shards[l][r],
                            &m_shards[l][r],
                            &v_shards[l][r],
                            shard_elems as u32,
                            lr,
                            wd,
                            1,
                        )
                        .expect("sharded adamw");
                }
            }
        }
        ev_e.record(&engine.group.overlap.compute_stream)
            .expect("re");
        engine.synchronize_all().expect("sync_all");
        kernels.set_active_stream(prev);
        ev_s.elapsed_ms(&ev_e).expect("elapsed")
    };

    // Correctness pass (updates sharded weights once and checks ZERO drift vs unsharded reference!)
    let _ = run_step(true, true);

    // Gather updated sharded weights via FSDP2 all_gather & compare against unsharded reference!
    let mut max_grad_drift = 0.0_f32;
    let mut max_weight_drift = 0.0_f32;
    for l in 0..num_layers {
        let ws_refs: Vec<_> = w_shards[l].iter().collect();
        let wg_refs: Vec<_> = w_gathered[l].iter().collect();
        engine
            .prefetch_layer_all_gather(l, &ws_refs, &wg_refs, shard_elems)
            .expect("gather_final");
        engine.synchronize_all().expect("sync");

        for r in 0..world_size {
            let g_host = g_shards[l][r].copy_to_host_f32(shard_elems).expect("gh");
            let ref_g_slice = &ref_dw[l][r * shard_elems..(r + 1) * shard_elems];
            for (&a, &b) in g_host.iter().zip(ref_g_slice) {
                max_grad_drift = max_grad_drift.max((a - b).abs());
            }
        }
        let w_full_host = w_gathered[l][0].copy_to_host_f32(w_elems).expect("wfull");
        for (&a, &b) in w_full_host.iter().zip(&ref_w_after[l]) {
            max_weight_drift = max_weight_drift.max((a - b).abs());
        }
    }

    assert!(
        max_grad_drift <= 1e-5,
        "ZeRO-2 reduce_scatter grad drift {max_grad_drift:.3e} > 1e-5"
    );
    assert!(
        max_weight_drift <= 1e-5,
        "FSDP2/ZeRO-2 updated weight drift {max_weight_drift:.3e} > 1e-5"
    );

    // Timing pass (10 iterations overlapped vs sequential) proving real hardware stream overlap!
    let iters = 10;
    let mut ov_ms = 0.0_f32;
    let mut seq_ms = 0.0_f32;
    for _ in 0..iters {
        ov_ms += run_step(true, false);
        seq_ms += run_step(false, false);
    }
    ov_ms /= iters as f32;
    seq_ms /= iters as f32;
    eprintln!(
        "[M42B 4-Rank FSDP2+ZeRO-2 Overlap] overlapped={ov_ms:.3} ms vs sequential={seq_ms:.3} ms (gain={:.2}x) | grad_drift={max_grad_drift:.2e} weight_drift={max_weight_drift:.2e}",
        seq_ms / ov_ms.max(1e-6)
    );
    assert!(
        ov_ms < seq_ms,
        "Overlapped high-priority comm_stream ({ov_ms:.3} ms) must beat serialized comm/compute ({seq_ms:.3} ms)"
    );
}

#[test]
fn m42_roofline_distributed_nvlink_cli() {
    let src = r#"
        fn linear_block<M, K, N>(
            x: Tensor<bf16, [M, K], HBM>,
            w: Tensor<bf16, [K, N], HBM>,
        ) -> Tensor<bf16, [M, N], HBM> {
            let xr = load_reg(load_sram(x));
            let wr = load_reg(load_sram(w));
            return store_hbm(store_sram(matmul(xr, wr)));
        }
    "#;
    let ast = parse(src).expect("parse");
    let typed = check_program(&ast).expect("typecheck");
    let module = lower_program(&typed).expect("lower");
    let dims = BTreeMap::from([
        ("M".to_owned(), 4096),
        ("K".to_owned(), 4096),
        ("N".to_owned(), 4096),
    ]);

    for target in [GpuTarget::A100, GpuTarget::H100, GpuTarget::B200] {
        let rep = analyze_function(&module, "linear_block", target, &dims).expect("roofline");
        let nvl = analyze_distributed_overlap(&rep, target.profile(), 8, true);
        let pcie = analyze_distributed_overlap(&rep, target.profile(), 8, false);
        assert_eq!(nvl.world_size, 8);
        assert!(nvl.use_nvlink);
        assert!(
            nvl.comm_hidden_pct >= pcie.comm_hidden_pct,
            "{target}: NVLink hidden {:.1}% < PCIe {:.1}%",
            nvl.comm_hidden_pct,
            pcie.comm_hidden_pct
        );
        assert!(
            nvl.scaling_efficiency_pct > 75.0,
            "{target} 8x NVLink scaling efficiency {:.1}% too low",
            nvl.scaling_efficiency_pct
        );
    }

    // CLI smoke test for `strata roofline --world-size 8 --nvlink`
    let bin = env!("CARGO_BIN_EXE_strata");
    let out = Command::new(bin)
        .args([
            "roofline",
            "examples/matmul.str",
            "--target",
            "h100",
            "--dims",
            "M=4096,K=4096,N=4096",
            "--world-size",
            "8",
            "--nvlink",
        ])
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .output()
        .expect("run strata roofline");
    assert!(
        out.status.success(),
        "strata roofline failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Distributed FSDP2/ZeRO-2 Overlap Analysis"));
    assert!(stdout.contains("8x H100-SXM5 (NVLink 900 GB/s)"));
    assert!(stdout.contains("Effective Scaling"));
}
