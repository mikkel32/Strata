#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 60 — Universal Multimodal VLM (`strata-serve` Any-Res `image_url` + Image-Prefix
//! Radix Cache) & Hyper-Fused Video-DiT / Flux 6-Arch 0-Spill CUBIN + Live GPU Proof Suite.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use strata_codegen_ptx::{PtxTarget, emit_dit_only_ptx};
use strata_runtime::CudaSession;
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::model_loader::{PackOptions, StpkPackPreset, pack_model_to_stpk};
use strata_runtime::qwen4_ops::{
    DitAdaLnModArgs, DitFlowCfgEulerArgs, DitGatedResArgs, DitRope3dArgs,
};
use strata_runtime::safetensors::{SafeTensorEntry, write_safetensors};
use strata_serve::engine::{ServeSpecMode, StrataServeEngine};
use strata_serve::http::spawn_http_server;
use strata_serve::multimodal::{
    AnyResImage, encode_base64, ingest_openai_image_url, select_tile_grid,
};

fn temp_dir(tag: &str) -> PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("strata_m60_{tag}_{ts}"));
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn m60_dit_kernels_zero_spill_cubin_all_6_arches() {
    let session = CudaSession::new(0).expect("CUDA GPU required for cuLink* check");
    for arch in [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
    ] {
        let ptx = emit_dit_only_ptx(arch).expect("DiT PTX emit");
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
                    "{arch:?} spill stores: {line}"
                );
            }
            if lower.contains("spill loads") {
                assert!(
                    lower.contains("0 bytes spill loads"),
                    "{arch:?} spill loads: {line}"
                );
            }
            if lower.contains("stack frame") {
                assert!(
                    lower.contains("0 bytes stack frame"),
                    "{arch:?} stack frame: {line}"
                );
            }
        }
    }
}

#[test]
fn m60_live_gpu_dit_adaln_gated_res_rope3d_and_flow_euler_parity() {
    let session = CudaSession::new(0).expect("CUDA GPU required");
    let lib = GpuKernelLib::load(&session).expect("load GpuKernelLib");

    let (b, n, d) = (2usize, 16usize, 128usize);
    let eps = 1e-6_f32;
    let x_h: Vec<f32> = (0..b * n * d)
        .map(|i| (((i * 13 + 7) % 89) as f32 - 44.0) * 0.03)
        .collect();
    let shift_h: Vec<f32> = (0..b * d)
        .map(|i| (((i * 5 + 3) % 41) as f32 - 20.0) * 0.02)
        .collect();
    let scale_h: Vec<f32> = (0..b * d)
        .map(|i| (((i * 7 + 11) % 37) as f32 - 18.0) * 0.02)
        .collect();
    let gate_h: Vec<f32> = (0..b * d)
        .map(|i| 0.5 + (((i * 3) % 19) as f32) * 0.02)
        .collect();

    let x_d = session.alloc_and_upload_f32(&x_h).unwrap();
    let shift_d = session.alloc_and_upload_f32(&shift_h).unwrap();
    let scale_d = session.alloc_and_upload_f32(&scale_h).unwrap();
    let gate_d = session.alloc_and_upload_f32(&gate_h).unwrap();
    let y_d = session.alloc_bytes(b * n * d * 4).unwrap();
    let mn_d = session.alloc_bytes(b * n * 4).unwrap();
    let rs_d = session.alloc_bytes(b * n * 4).unwrap();
    let res_d = session.alloc_bytes(b * n * d * 4).unwrap();

    lib.dit_adaln_mod_f32_async(DitAdaLnModArgs {
        x: x_d.as_device_ptr(),
        shift: shift_d.as_device_ptr(),
        scale: scale_d.as_device_ptr(),
        y: y_d.as_device_ptr(),
        mean: mn_d.as_device_ptr(),
        rstd: rs_d.as_device_ptr(),
        b: b as u32,
        n: n as u32,
        d: d as u32,
        eps,
    })
    .unwrap();
    lib.dit_gated_res_f32_async(DitGatedResArgs {
        x_or_dout: x_d.as_device_ptr(),
        y: y_d.as_device_ptr(),
        gate: gate_d.as_device_ptr(),
        out_or_dx: res_d.as_device_ptr(),
        dy: 0,
        dgate: 0,
        b: b as u32,
        n: n as u32,
        d: d as u32,
    })
    .unwrap();
    session.synchronize().unwrap();

    let y_got = y_d.copy_to_host_f32(b * n * d).unwrap();
    let res_got = res_d.copy_to_host_f32(b * n * d).unwrap();
    let mut max_err = 0.0_f32;
    for bi in 0..b {
        for ni in 0..n {
            let row = (bi * n + ni) * d;
            let mean = x_h[row..row + d].iter().sum::<f32>() / (d as f32);
            let var = x_h[row..row + d]
                .iter()
                .map(|v| (v - mean) * (v - mean))
                .sum::<f32>()
                / (d as f32);
            let rstd = 1.0_f32 / (var + eps).sqrt();
            for di in 0..d {
                let ref_y = ((x_h[row + di] - mean) * rstd) * (1.0 + scale_h[bi * d + di])
                    + shift_h[bi * d + di];
                let ref_r = x_h[row + di] + gate_h[bi * d + di] * ref_y;
                max_err = max_err.max((y_got[row + di] - ref_y).abs());
                max_err = max_err.max((res_got[row + di] - ref_r).abs());
            }
        }
    }
    assert!(max_err <= 1e-5, "DiT AdaLN/GatedRes max_err={max_err}");

    // 3D RoPE exact orthogonality check (fwd +sin then inv -sin == identity!)
    let (bh, n_r, dh) = (4usize, 16usize, 64usize);
    let q_orig: Vec<f32> = (0..bh * n_r * dh)
        .map(|i| (((i * 11 + 5) % 53) as f32 - 26.0) * 0.04)
        .collect();
    let cos_h: Vec<f32> = (0..n_r * (dh / 2))
        .map(|i| ((i as f32) * 0.17).cos())
        .collect();
    let sin_h: Vec<f32> = (0..n_r * (dh / 2))
        .map(|i| ((i as f32) * 0.17).sin())
        .collect();
    let nsin_h: Vec<f32> = sin_h.iter().map(|v| -*v).collect();
    let q_d = session.alloc_and_upload_f32(&q_orig).unwrap();
    let cos_d = session.alloc_and_upload_f32(&cos_h).unwrap();
    let sin_d = session.alloc_and_upload_f32(&sin_h).unwrap();
    let nsin_d = session.alloc_and_upload_f32(&nsin_h).unwrap();

    lib.dit_rope3d_async(
        DitRope3dArgs {
            q: q_d.as_device_ptr(),
            k: 0,
            cos3d: cos_d.as_device_ptr(),
            sin3d: sin_d.as_device_ptr(),
            bh: bh as u32,
            n: n_r as u32,
            dh: dh as u32,
        },
        false,
    )
    .unwrap();
    lib.dit_rope3d_async(
        DitRope3dArgs {
            q: q_d.as_device_ptr(),
            k: 0,
            cos3d: cos_d.as_device_ptr(),
            sin3d: nsin_d.as_device_ptr(),
            bh: bh as u32,
            n: n_r as u32,
            dh: dh as u32,
        },
        false,
    )
    .unwrap();
    session.synchronize().unwrap();
    let q_back = q_d.copy_to_host_f32(q_orig.len()).unwrap();
    let rope_err = q_orig
        .iter()
        .zip(&q_back)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(rope_err <= 1e-5, "3D RoPE roundtrip err={rope_err}");

    // Flow-Matching CFG + Euler exact parity
    let x_out_d = session.alloc_bytes(x_h.len() * 4).unwrap();
    lib.dit_flow_cfg_euler_async(
        DitFlowCfgEulerArgs {
            x: x_d.as_device_ptr(),
            v_uncond: y_d.as_device_ptr(),
            v_cond: res_d.as_device_ptr(),
            x_out: x_out_d.as_device_ptr(),
            n_elems: x_h.len() as u32,
            cfg: 7.5,
            dt: 0.05,
        },
        false,
    )
    .unwrap();
    session.synchronize().unwrap();
    let xo_got = x_out_d.copy_to_host_f32(x_h.len()).unwrap();
    let flow_err = x_h
        .iter()
        .enumerate()
        .map(|(i, &xv)| {
            let expected = xv + 0.05 * (y_got[i] + 7.5 * (res_got[i] - y_got[i]));
            (xo_got[i] - expected).abs()
        })
        .fold(0.0_f32, f32::max);
    assert!(flow_err <= 1e-5, "Flow CFG+Euler err={flow_err}");
}

#[test]
fn m60_vlm_anyres_http_sse_serving_and_image_prefix_radix_cache_hit() {
    let dir = temp_dir("vlm_http");
    let model_dir = dir.join("qwen4_vlm");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{"model_type":"qwen4_moe","vocab_size":256,"hidden_size":32,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"moe_intermediate_size":32,"rms_norm_eps":1e-6}"#,
    )
    .unwrap();
    let mut st_tensors = BTreeMap::new();
    let emb: Vec<f32> = (0..256 * 32)
        .map(|i| (((i * 17 + 5) % 43) as f32 - 21.0) * 0.02)
        .collect();
    st_tensors.insert(
        "model.embed_tokens.weight".to_owned(),
        SafeTensorEntry::from_f32(vec![256, 32], &emb),
    );
    write_safetensors(
        &model_dir.join("model.safetensors"),
        &st_tensors,
        &BTreeMap::new(),
    )
    .unwrap();
    let stpk_path = dir.join("qwen4_vlm.stpk");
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

    // Build an Any-Res wide RGB image (96x32 PPM -> base64 data URI)
    let rgb: Vec<u8> = (0..96 * 32 * 3)
        .map(|i| ((i * 29 + 11) % 256) as u8)
        .collect();
    let img = AnyResImage::new(96, 32, rgb).unwrap();
    let grid = select_tile_grid(1280, 448, 224, 6);
    assert!(grid.grid_cols > grid.grid_rows);
    let b64 = encode_base64(&img.to_ppm_bytes());
    let data_url = format!("data:image/x-portable-pixmap;base64,{b64}");
    let enc = ingest_openai_image_url(&data_url, 224, 6, 32).unwrap();
    assert!(enc.cache_key_marker.contains("<|vision_start|>"));

    // Boot live HTTP server and send 2 OpenAI multimodal SSE requests sharing the SAME image!
    let engine =
        Arc::new(StrataServeEngine::from_stpk_path(&stpk_path, ServeSpecMode::Off, 8).unwrap());
    let mut srv = spawn_http_server(Arc::clone(&engine), "127.0.0.1", 0).unwrap();

    let send_vlm_req = |question: &str| -> String {
        let body = format!(
            r#"{{"model":"qwen4_vlm","stream":true,"max_tokens":6,"temperature":0.0,"messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{data_url}"}}}},{{"type":"text","text":"{question}"}}]}}]}}"#
        );
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let mut s = TcpStream::connect(srv.addr()).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };

    let r1 = send_vlm_req("Describe the wide banner colors.");
    assert!(r1.contains("200 OK") && r1.contains("text/event-stream") && r1.contains("[DONE]"));
    let stats1 = engine.prefix_cache_stats();

    // Second turn on the EXACT SAME image prefix MUST hit HybridRadixPrefixCache!
    let r2 = send_vlm_req("Now summarize the left half.");
    assert!(r2.contains("200 OK") && r2.contains("text/event-stream") && r2.contains("[DONE]"));
    let stats2 = engine.prefix_cache_stats();
    assert!(
        stats2.hits > stats1.hits && stats2.total_saved_prefill_tokens > 0,
        "Expected image-prefix Radix Cache hit on second turn! stats1={stats1:?} stats2={stats2:?}"
    );
    assert_eq!(engine.active_slots(), 0, "zero slot leaks");

    srv.shutdown();
    let _ = fs::remove_dir_all(&dir);
}
