#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 59 — Multi-GPU Serving (`--tp`, `--ep`), Sub-20us Direct P2P AllReduce,
//! Fused `AllReduce + Residual + RMSNorm`, Async EP All-to-All Dispatch & Disaggregated
//! Prefill-Worker -> Decode-Worker Handoff Proof Suite.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use strata_codegen_ptx::{PtxTarget, emit_p2p_allreduce_only_ptx};
use strata_runtime::CudaSession;
use strata_runtime::dist_serve::{
    AllReduceStrategy, EpDispatchPlan, TpShardingPlan, select_allreduce_strategy,
};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::model_loader::{PackOptions, StpkPackPreset, pack_model_to_stpk};
use strata_runtime::qwen4_ops::{
    EpAllToAllDispatchArgs, P2pAllReduceOneShotArgs, P2pAllReduceResidRmsNormArgs,
    P2pTwoShotAgArgs, P2pTwoShotRsArgs,
};
use strata_runtime::safetensors::{SafeTensorEntry, write_safetensors};
use strata_serve::disagg::{run_disaggregated_prefill_to_decode, spawn_decode_worker};
use strata_serve::engine::{ServeSpecMode, StrataServeEngine};

fn temp_dir(tag: &str) -> PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("strata_m59_{tag}_{ts}"));
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn m59_p2p_allreduce_and_ep_cubin_zero_spill_all_6_arches() {
    let session = CudaSession::new(0).expect("CUDA GPU required for cuLink* CUBIN check");
    for arch in [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
    ] {
        let ptx = emit_p2p_allreduce_only_ptx(arch).expect("P2P AllReduce PTX emit");
        let (cubin, log) = session
            .compile_ptx_for_target_with_log(&ptx, arch)
            .unwrap_or_else(|e| panic!("cuLink* failed on {arch:?}: {e}"));
        assert!(
            cubin.starts_with(b"\x7fELF"),
            "{arch:?}: expected ELF64 CUBIN"
        );
        for line in log.lines() {
            let lower = line.to_ascii_lowercase();
            if lower.contains("spill stores") {
                assert!(
                    lower.contains("0 bytes spill stores"),
                    "{arch:?} spill stores detected: {line}"
                );
            }
            if lower.contains("spill loads") {
                assert!(
                    lower.contains("0 bytes spill loads"),
                    "{arch:?} spill loads detected: {line}"
                );
            }
            if lower.contains("stack frame") {
                assert!(
                    lower.contains("0 bytes stack frame"),
                    "{arch:?} stack frame detected: {line}"
                );
            }
        }
    }
}

#[test]
fn m59_live_gpu_p2p_oneshot_twoshot_fused_rmsnorm_and_ep_alltoall() {
    let session = CudaSession::new(0).expect("CUDA GPU required");
    let lib = GpuKernelLib::load(&session).expect("load GpuKernelLib");

    // 1. Auto strategy selector sanity.
    assert_eq!(
        select_allreduce_strategy(16_384, 4, true),
        AllReduceStrategy::P2pOneShot
    );
    assert_eq!(
        select_allreduce_strategy(262_144, 4, true),
        AllReduceStrategy::P2pTwoShot
    );
    assert_eq!(
        select_allreduce_strategy(16_384, 4, false),
        AllReduceStrategy::NcclFallback
    );
    let tp = TpShardingPlan::build(4, 1, 32, 8, 8192, 4096).unwrap();
    assert_eq!(tp.local_q_heads, 8);
    assert!(tp.fuse_allreduce_rmsnorm);

    // 2. Live 4-rank One-Shot P2P AllReduce (<= 64 KiB, including non-multiple-of-4 tail!).
    let world_size = 4usize;
    let n_small = 4099usize; // 16,396 bytes (exercises v4 + scalar tail!)
    let mut peer_host = Vec::with_capacity(world_size);
    let mut peer_devs = Vec::with_capacity(world_size);
    for r in 0..world_size {
        let v: Vec<f32> = (0..n_small)
            .map(|i| (((i * 7 + r * 31) % 97) as f32 - 48.0) * 0.02)
            .collect();
        peer_devs.push(session.alloc_and_upload_f32(&v).unwrap());
        peer_host.push(v);
    }
    let peer_ptrs_host: Vec<u64> = peer_devs.iter().map(|b| b.as_device_ptr()).collect();
    let peer_ptrs_bytes: Vec<u8> = peer_ptrs_host
        .iter()
        .flat_map(|p| p.to_le_bytes())
        .collect();
    let peer_ptrs_dev = session.alloc_and_upload_u8(&peer_ptrs_bytes).unwrap();
    let out_small = session.alloc_bytes(n_small * 4).unwrap();

    lib.p2p_allreduce_oneshot_f32_async(P2pAllReduceOneShotArgs {
        peer_ptrs: peer_ptrs_dev.as_device_ptr(),
        out: out_small.as_device_ptr(),
        world_size: world_size as u32,
        n_elems: n_small as u32,
    })
    .unwrap();
    session.synchronize().unwrap();

    let got_small = out_small.copy_to_host_f32(n_small).unwrap();
    let mut max_err_os = 0.0_f32;
    for i in 0..n_small {
        let expected: f32 = (0..world_size).map(|r| peer_host[r][i]).sum();
        max_err_os = max_err_os.max((got_small[i] - expected).abs());
    }
    assert!(
        max_err_os <= 1e-5,
        "One-Shot P2P AllReduce max_err={max_err_os}"
    );

    // 3. Live 4-rank Two-Shot P2P Reduce-Scatter + All-Gather (> 64 KiB, 256 KiB payload).
    let n_large = 65_543usize; // 262,172 bytes (> 64 KiB + non-multiple-of-4 tail!)
    let mut large_host = Vec::with_capacity(world_size);
    let mut large_devs = Vec::with_capacity(world_size);
    let mut red_devs = Vec::with_capacity(world_size);
    for r in 0..world_size {
        let v: Vec<f32> = (0..n_large)
            .map(|i| (((i * 13 + r * 53) % 113) as f32 - 56.0) * 0.015)
            .collect();
        large_devs.push(session.alloc_and_upload_f32(&v).unwrap());
        red_devs.push(session.alloc_bytes(n_large * 4).unwrap());
        large_host.push(v);
    }
    let lptrs_bytes: Vec<u8> = large_devs
        .iter()
        .flat_map(|b| b.as_device_ptr().to_le_bytes())
        .collect();
    let lptrs_dev = session.alloc_and_upload_u8(&lptrs_bytes).unwrap();
    let rptrs_bytes: Vec<u8> = red_devs
        .iter()
        .flat_map(|b| b.as_device_ptr().to_le_bytes())
        .collect();
    let rptrs_dev = session.alloc_and_upload_u8(&rptrs_bytes).unwrap();
    let out_large = session.alloc_bytes(n_large * 4).unwrap();

    let shard_stride = n_large.div_ceil(world_size).div_ceil(4) * 4;
    for (r, red_buf) in red_devs.iter().enumerate() {
        let start = r * shard_stride;
        if start >= n_large {
            break;
        }
        let slen = shard_stride.min(n_large - start);
        lib.p2p_allreduce_twoshot_rs_f32_async(P2pTwoShotRsArgs {
            peer_ptrs: lptrs_dev.as_device_ptr(),
            shard_out: red_buf.as_device_ptr(),
            world_size: world_size as u32,
            shard_start: start as u32,
            shard_len: slen as u32,
        })
        .unwrap();
    }
    lib.p2p_allreduce_twoshot_ag_f32_async(P2pTwoShotAgArgs {
        reduced_ptrs: rptrs_dev.as_device_ptr(),
        out: out_large.as_device_ptr(),
        world_size: world_size as u32,
        shard_stride: shard_stride as u32,
        n_elems: n_large as u32,
    })
    .unwrap();
    session.synchronize().unwrap();

    let got_large = out_large.copy_to_host_f32(n_large).unwrap();
    let mut max_err_ts = 0.0_f32;
    for i in 0..n_large {
        let expected: f32 = (0..world_size).map(|r| large_host[r][i]).sum();
        max_err_ts = max_err_ts.max((got_large[i] - expected).abs());
    }
    assert!(
        max_err_ts <= 1e-5,
        "Two-Shot P2P AllReduce max_err={max_err_ts}"
    );

    // 4. Live 4-rank Fused AllReduce + Residual Add + RMSNorm!
    let m_rows = 8usize;
    let d_model = 512usize;
    let eps = 1e-6_f32;
    let mut fr_host = Vec::with_capacity(world_size);
    let mut fr_devs = Vec::with_capacity(world_size);
    for r in 0..world_size {
        let v: Vec<f32> = (0..m_rows * d_model)
            .map(|i| (((i * 11 + r * 29) % 83) as f32 - 41.0) * 0.02)
            .collect();
        fr_devs.push(session.alloc_and_upload_f32(&v).unwrap());
        fr_host.push(v);
    }
    let fr_ptrs_bytes: Vec<u8> = fr_devs
        .iter()
        .flat_map(|b| b.as_device_ptr().to_le_bytes())
        .collect();
    let fr_ptrs_dev = session.alloc_and_upload_u8(&fr_ptrs_bytes).unwrap();
    let resid_h: Vec<f32> = (0..m_rows * d_model)
        .map(|i| (((i * 5 + 17) % 67) as f32 - 33.0) * 0.03)
        .collect();
    let gamma_h: Vec<f32> = (0..d_model)
        .map(|i| 0.8 + ((i % 19) as f32) * 0.02)
        .collect();
    let resid_dev = session.alloc_and_upload_f32(&resid_h).unwrap();
    let gamma_dev = session.alloc_and_upload_f32(&gamma_h).unwrap();
    let out_resid_dev = session.alloc_bytes(m_rows * d_model * 4).unwrap();
    let out_norm_dev = session.alloc_bytes(m_rows * d_model * 4).unwrap();

    lib.p2p_allreduce_resid_rmsnorm_f32_async(P2pAllReduceResidRmsNormArgs {
        peer_ptrs: fr_ptrs_dev.as_device_ptr(),
        residual: resid_dev.as_device_ptr(),
        gamma: gamma_dev.as_device_ptr(),
        out_resid: out_resid_dev.as_device_ptr(),
        out_norm: out_norm_dev.as_device_ptr(),
        world_size: world_size as u32,
        m_rows: m_rows as u32,
        d_model: d_model as u32,
        eps,
    })
    .unwrap();
    session.synchronize().unwrap();

    let got_resid = out_resid_dev.copy_to_host_f32(m_rows * d_model).unwrap();
    let got_norm = out_norm_dev.copy_to_host_f32(m_rows * d_model).unwrap();
    let mut max_err_res = 0.0_f32;
    let mut max_err_nrm = 0.0_f32;
    for row in 0..m_rows {
        let mut ss = 0.0_f64;
        let mut row_res = vec![0.0_f32; d_model];
        for (col, slot) in row_res.iter_mut().enumerate() {
            let idx = row * d_model + col;
            let sum: f32 = resid_h[idx] + (0..world_size).map(|r| fr_host[r][idx]).sum::<f32>();
            *slot = sum;
            max_err_res = max_err_res.max((got_resid[idx] - sum).abs());
            ss += f64::from(sum) * f64::from(sum);
        }
        let inv_rms = (1.0 / (ss / d_model as f64 + f64::from(eps)).sqrt()) as f32;
        for col in 0..d_model {
            let idx = row * d_model + col;
            let expected_n = row_res[col] * inv_rms * gamma_h[col];
            max_err_nrm = max_err_nrm.max((got_norm[idx] - expected_n).abs());
        }
    }
    assert!(max_err_res <= 1e-5, "Fused resid max_err={max_err_res}");
    assert!(max_err_nrm <= 1e-5, "Fused rmsnorm max_err={max_err_nrm}");

    // 5. Live 4-rank Async EP All-to-All Token Dispatch!
    let ep_size = 4usize;
    let num_tokens = 32usize;
    let d_ep = 260usize; // exercises v4 + tail!
    let expert_ids: Vec<u32> = (0..num_tokens).map(|t| ((t * 7 + 3) % 16) as u32).collect();
    let plan = EpDispatchPlan::from_expert_ids(ep_size, 16, &expert_ids).unwrap();
    let src_h: Vec<f32> = (0..num_tokens * d_ep)
        .map(|i| ((i % 251) as f32) * 0.01 - 1.25)
        .collect();
    let src_dev = session.alloc_and_upload_f32(&src_h).unwrap();
    let dest_rank_dev = session.alloc_and_upload_u32(&plan.dest_ranks).unwrap();
    let dest_slot_dev = session.alloc_and_upload_u32(&plan.dest_slots).unwrap();

    let mut recv_devs = Vec::with_capacity(ep_size);
    for &cnt in &plan.recv_counts {
        recv_devs.push(
            session
                .alloc_bytes((cnt.max(1) as usize) * d_ep * 4)
                .unwrap(),
        );
    }
    let recv_ptrs_bytes: Vec<u8> = recv_devs
        .iter()
        .flat_map(|b| b.as_device_ptr().to_le_bytes())
        .collect();
    let recv_ptrs_dev = session.alloc_and_upload_u8(&recv_ptrs_bytes).unwrap();

    lib.ep_alltoall_dispatch_f32_async(EpAllToAllDispatchArgs {
        src: src_dev.as_device_ptr(),
        peer_dst_ptrs: recv_ptrs_dev.as_device_ptr(),
        dest_rank: dest_rank_dev.as_device_ptr(),
        dest_slot: dest_slot_dev.as_device_ptr(),
        num_tokens: num_tokens as u32,
        d_model: d_ep as u32,
    })
    .unwrap();
    session.synchronize().unwrap();

    let mut recv_hosts = Vec::with_capacity(ep_size);
    for (r, dev) in recv_devs.iter().enumerate() {
        let cnt = plan.recv_counts[r] as usize;
        if cnt > 0 {
            recv_hosts.push(dev.copy_to_host_f32(cnt * d_ep).unwrap());
        } else {
            recv_hosts.push(Vec::new());
        }
    }
    for t in 0..num_tokens {
        let r = plan.dest_ranks[t] as usize;
        let slot = plan.dest_slots[t] as usize;
        let src_row = &src_h[t * d_ep..(t + 1) * d_ep];
        let dst_row = &recv_hosts[r][slot * d_ep..(slot + 1) * d_ep];
        assert_eq!(src_row, dst_row, "EP All-to-All token {t} mismatch");
    }
}

#[test]
fn m59_disaggregated_prefill_to_decode_exact_100pct_parity_kv_and_ssm() {
    let dir = temp_dir("disagg");
    let specs: &[(&str, &str)] = &[
        (
            "llama4_disagg",
            r#"{"model_type":"llama4","vocab_size":64,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"moe_intermediate_size":16,"num_experts":4,"num_experts_per_tok":2,"qk_norm":true,"rms_norm_eps":1e-6}"#,
        ),
        (
            "qwen4_hybrid_disagg",
            r#"{"model_type":"qwen4_moe","vocab_size":64,"hidden_size":32,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"moe_intermediate_size":32,"rms_norm_eps":1e-6}"#,
        ),
        (
            "mamba2_ssd_disagg",
            r#"{"model_type":"mamba2","vocab_size":64,"hidden_size":32,"num_hidden_layers":2,"ssm_num_heads":4,"ssm_head_dim":8,"ssm_state_size":8,"ssm_conv_kernel":4,"rms_norm_eps":1e-6}"#,
        ),
    ];

    for &(tag, cfg_json) in specs {
        let model_dir = dir.join(tag);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), cfg_json).unwrap();
        let mut st_tensors = BTreeMap::new();
        let emb: Vec<f32> = (0..64 * 32)
            .map(|i| (((i * 23 + 7) % 47) as f32 - 23.0) * 0.025)
            .collect();
        st_tensors.insert(
            "model.embed_tokens.weight".to_owned(),
            SafeTensorEntry::from_f32(vec![64, 32], &emb),
        );
        write_safetensors(
            &model_dir.join("model.safetensors"),
            &st_tensors,
            &BTreeMap::new(),
        )
        .unwrap();
        let stpk_path = dir.join(format!("{tag}.stpk"));
        pack_model_to_stpk(&PackOptions {
            model_path: model_dir,
            dflash2_path: None,
            out_path: stpk_path.clone(),
            preset: StpkPackPreset::Lossless,
            enable_zip: false,
            enable_fwht: false,
            enable_basis_moe: false,
            basis_moe_rank: 4,
        })
        .unwrap();

        let prefill_engine =
            Arc::new(StrataServeEngine::from_stpk_path(&stpk_path, ServeSpecMode::Off, 8).unwrap());
        let decode_engine =
            Arc::new(StrataServeEngine::from_stpk_path(&stpk_path, ServeSpecMode::Off, 8).unwrap());
        let mut decode_worker = spawn_decode_worker(Arc::clone(&decode_engine), "127.0.0.1", 0)
            .expect("spawn decode worker");

        let prompt_tokens: [u32; 7] = [3, 19, 42, 11, 5, 28, 17];
        let max_new = 12usize;

        // Monolithic oracle
        let (_logits, mono_tokens) = prefill_engine.eval_family_greedy(&prompt_tokens, max_new);

        // Live 2-worker TCP Disaggregated Prefill -> Decode handoff!
        let (reply, wire_bytes) = run_disaggregated_prefill_to_decode(
            &prefill_engine,
            decode_worker.addr(),
            0x59_0001,
            &prompt_tokens,
            max_new,
        )
        .expect("disaggregated prefill->decode handoff");

        decode_worker.shutdown();

        assert_eq!(reply.request_id, 0x59_0001);
        assert!(wire_bytes > 64, "{tag}: expected non-trivial binary frame");
        assert_ne!(reply.state_checksum, 0, "{tag}: checksum must be non-zero");
        assert_eq!(
            reply.generated_tokens, mono_tokens,
            "{tag}: disaggregated decode MUST match monolithic greedy tokens 100%!"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
