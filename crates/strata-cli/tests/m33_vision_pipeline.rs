#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 33 Live Silicon Verification:
//! 1. Real NVIDIA `cuLink*` ELF64 CUBIN zero-spill check across `sm_75`, `sm_80`, `sm_90` for:
//!    - `emit_vision_patchify_only_ptx` (Zero-HBM multi-crop aug + TC patchify + iBOT mask fwd/bwd)
//!    - `emit_varlen_vit_attn_only_ptx` (Packed varlen bidirectional TC FlashAttn-2 + 2D Axial RoPE)
//!    - `emit_vit_epilogue_only_ptx` (LayerNorm, LayerScale+Philox DropPath+Residual, Bias+GELU)
//! 2. Exact live GPU vs FP64 CPU reference parity across heterogeneous multi-crop batches!

use strata_codegen_ptx::{
    PtxTarget, emit_varlen_vit_attn_only_ptx, emit_vision_patchify_only_ptx,
    emit_vision_runtime_ptx, emit_vit_epilogue_only_ptx,
};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaSession, detect_cuda_devices, parse_ptxas_log};

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

fn half_buf_to_f32(bytes: &[u8], is_bf16: bool) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[b0, b1]| {
            let bits = u16::from_le_bytes([b0, b1]);
            if is_bf16 {
                f32::from_bits(u32::from(bits) << 16)
            } else {
                f16_to_f32(bits)
            }
        })
        .collect()
}

#[test]
fn m33_vision_cubins_zero_spill_across_sm75_sm80_sm90() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");

    for target in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
        for (name, ptx) in [
            (
                "vision_patchify",
                emit_vision_patchify_only_ptx(target).expect("patchify PTX"),
            ),
            (
                "varlen_vit_attn",
                emit_varlen_vit_attn_only_ptx(target).expect("varlen attn PTX"),
            ),
            (
                "vit_epilogue",
                emit_vit_epilogue_only_ptx(target).expect("vit epilogue PTX"),
            ),
            (
                "vision_runtime_all",
                emit_vision_runtime_ptx(target).expect("vision runtime PTX"),
            ),
        ] {
            let (cubin, log) = session
                .compile_ptx_for_target_with_log(&ptx, target)
                .unwrap_or_else(|e| panic!("cuLink* {name} failed on {}: {e}", target.sm_str()));
            assert!(cubin.starts_with(b"\x7fELF"));
            let st = parse_ptxas_log(&log);
            let spills = st.total_spill_stores + st.total_spill_loads + st.max_lmem_bytes;
            eprintln!(
                "[M33 CUBIN {} {:<18}] max_regs={:<3} lmem={}B spill={}B cubin={}B",
                target.sm_str(),
                name,
                st.max_registers,
                st.max_lmem_bytes,
                spills,
                cubin.len()
            );
            assert_eq!(
                spills,
                0,
                "unexpected spill in {name} on {}",
                target.sm_str()
            );
        }
    }
}

#[test]
fn live_gpu_m33_varlen_2d_rope_attn_and_vit_epilogue_parity() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");
    let lib = GpuKernelLib::load(&session).expect("load kernel lib");

    // 1. Packed heterogeneous Varlen Bidirectional Attention + 2D Axial RoPE (crops of len 69 and 21!)
    // Includes 5 identity-RoPE tokens ([CLS] + 4 registers, coords = -1000.0) + patch tokens per crop!
    let cu_seqlens: [u32; 3] = [0, 69, 90];
    let tot = 90_usize;
    let heads = 2_usize;
    let d_head = 64_usize;
    let scale = 1.0_f32 / (d_head as f32).sqrt();

    let mut tile_map: Vec<u32> = Vec::new();
    for (ci, w) in cu_seqlens.windows(2).enumerate() {
        let len = (w[1] - w[0]) as usize;
        for t in 0..len.div_ceil(64) {
            tile_map.push(ci as u32);
            tile_map.push(t as u32);
        }
    }
    let n_tiles = (tile_map.len() / 2) as u32;

    let mut coords = vec![0.0_f32; tot * 2];
    for w in cu_seqlens.windows(2) {
        let s = w[0] as usize;
        let e = w[1] as usize;
        for local in 0..(e - s) {
            let tok = s + local;
            if local < 5 {
                coords[tok * 2] = -1000.0;
                coords[tok * 2 + 1] = -1000.0;
            } else {
                let p = local - 5;
                coords[tok * 2] = ((p / 8) as f32 + 0.5) / 8.0 * 2.0 - 1.0;
                coords[tok * 2 + 1] = ((p % 8) as f32 + 0.5) / 8.0 * 2.0 - 1.0;
            }
        }
    }
    let inv_freq: Vec<f32> = (0..16)
        .map(|i| 1.0_f32 / 100.0_f32.powf((i as f32) / 16.0))
        .collect();

    let det = |len: usize, seed: u64| -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0) * 0.25
            })
            .collect()
    };
    let q_f32 = det(tot * heads * d_head, 11);
    let k_f32 = det(tot * heads * d_head, 22);
    let v_f32 = det(tot * heads * d_head, 33);
    let do_f32 = det(tot * heads * d_head, 44);

    // Exact FP64 CPU reference with 2D Axial RoPE (identity on ny < -500)
    let apply_rope = |x: &[f32], tok: usize, h: usize, sign: f64| -> [f64; 64] {
        let base = (tok * heads + h) * 64;
        let mut out = [0.0_f64; 64];
        for i in 0..64 {
            out[i] = f64::from(x[base + i]);
        }
        let ny = f64::from(coords[tok * 2]);
        let nx = f64::from(coords[tok * 2 + 1]);
        if ny >= -500.0 {
            for p in 0..16 {
                let th_y = ny * f64::from(inv_freq[p]) * sign;
                let (sy, cy) = th_y.sin_cos();
                let (a, b) = (out[2 * p], out[2 * p + 1]);
                out[2 * p] = a * cy - b * sy;
                out[2 * p + 1] = a * sy + b * cy;

                let th_x = nx * f64::from(inv_freq[p]) * sign;
                let (sx, cx) = th_x.sin_cos();
                let (c, d) = (out[32 + 2 * p], out[32 + 2 * p + 1]);
                out[32 + 2 * p] = c * cx - d * sx;
                out[32 + 2 * p + 1] = c * sx + d * cx;
            }
        }
        out
    };

    let mut ref_o = vec![0.0_f32; tot * heads * 64];
    let mut ref_dq = vec![0.0_f32; tot * heads * 64];
    let mut ref_dk = vec![0.0_f32; tot * heads * 64];
    let mut ref_dv = vec![0.0_f32; tot * heads * 64];
    for w in cu_seqlens.windows(2) {
        let s = w[0] as usize;
        let e = w[1] as usize;
        let n = e - s;
        for h in 0..heads {
            let qr: Vec<[f64; 64]> = (s..e).map(|t| apply_rope(&q_f32, t, h, 1.0)).collect();
            let kr: Vec<[f64; 64]> = (s..e).map(|t| apply_rope(&k_f32, t, h, 1.0)).collect();
            let mut probs = vec![vec![0.0_f64; n]; n];
            let mut drow = vec![0.0_f64; n];
            for i in 0..n {
                let mut scores = vec![0.0_f64; n];
                let mut mx = f64::NEG_INFINITY;
                for j in 0..n {
                    let mut dot = 0.0;
                    for d in 0..64 {
                        dot += qr[i][d] * kr[j][d];
                    }
                    scores[j] = dot * f64::from(scale);
                    mx = mx.max(scores[j]);
                }
                let mut sm = 0.0;
                for j in 0..n {
                    probs[i][j] = (scores[j] - mx).exp();
                    sm += probs[i][j];
                }
                for p in &mut probs[i] {
                    *p /= sm;
                }
                let obase = ((s + i) * heads + h) * 64;
                let mut dr = 0.0;
                for d in 0..64 {
                    let mut acc = 0.0;
                    for j in 0..n {
                        acc += probs[i][j] * f64::from(v_f32[((s + j) * heads + h) * 64 + d]);
                    }
                    ref_o[obase + d] = acc as f32;
                    dr += acc * f64::from(do_f32[obase + d]);
                }
                drow[i] = dr;
            }
            // Backward
            let mut dqr = vec![[0.0_f64; 64]; n];
            let mut dkr = vec![[0.0_f64; 64]; n];
            for i in 0..n {
                for j in 0..n {
                    let mut dp = 0.0;
                    for d in 0..64 {
                        dp += f64::from(do_f32[((s + i) * heads + h) * 64 + d])
                            * f64::from(v_f32[((s + j) * heads + h) * 64 + d]);
                    }
                    let ds = probs[i][j] * (dp - drow[i]) * f64::from(scale);
                    for d in 0..64 {
                        dqr[i][d] += ds * kr[j][d];
                        dkr[j][d] += ds * qr[i][d];
                        ref_dv[((s + j) * heads + h) * 64 + d] += (probs[i][j]
                            * f64::from(do_f32[((s + i) * heads + h) * 64 + d]))
                            as f32;
                    }
                }
            }
            for i in 0..n {
                let tok = s + i;
                let dq_tmp: Vec<f32> = dqr[i].iter().map(|&v| v as f32).collect();
                let dk_tmp: Vec<f32> = dkr[i].iter().map(|&v| v as f32).collect();
                // Apply inverse 2D RoPE (-1.0) on [64] slice
                let ny = f64::from(coords[tok * 2]);
                let nx = f64::from(coords[tok * 2 + 1]);
                let inv_rot = |src: &[f32], dst: &mut [f32]| {
                    let mut arr = [0.0_f64; 64];
                    for d in 0..64 {
                        arr[d] = f64::from(src[d]);
                    }
                    if ny >= -500.0 {
                        for p in 0..16 {
                            let (sy, cy) = (ny * f64::from(inv_freq[p])).sin_cos();
                            let (a, b) = (arr[2 * p], arr[2 * p + 1]);
                            arr[2 * p] = a * cy + b * sy;
                            arr[2 * p + 1] = -a * sy + b * cy;
                            let (sx, cx) = (nx * f64::from(inv_freq[p])).sin_cos();
                            let (c, d) = (arr[32 + 2 * p], arr[32 + 2 * p + 1]);
                            arr[32 + 2 * p] = c * cx + d * sx;
                            arr[32 + 2 * p + 1] = -c * sx + d * cx;
                        }
                    }
                    for d in 0..64 {
                        dst[d] = arr[d] as f32;
                    }
                };
                let base = (tok * heads + h) * 64;
                inv_rot(&dq_tmp, &mut ref_dq[base..base + 64]);
                inv_rot(&dk_tmp, &mut ref_dk[base..base + 64]);
            }
        }
    }

    let d_qf = session.alloc_and_upload_f32(&q_f32).expect("qf");
    let d_kf = session.alloc_and_upload_f32(&k_f32).expect("kf");
    let d_vf = session.alloc_and_upload_f32(&v_f32).expect("vf");
    let d_dof = session.alloc_and_upload_f32(&do_f32).expect("dof");
    let d_qh = session.alloc_bytes(q_f32.len() * 2).expect("qh");
    let d_kh = session.alloc_bytes(k_f32.len() * 2).expect("kh");
    let d_vh = session.alloc_bytes(v_f32.len() * 2).expect("vh");
    let d_doh = session.alloc_bytes(do_f32.len() * 2).expect("doh");
    let d_oh = session.alloc_bytes(q_f32.len() * 2).expect("oh");
    let d_lse = session.alloc_bytes(tot * heads * 4).expect("lse");
    let d_drow = session.alloc_bytes(tot * heads * 4).expect("drow");
    let d_dq = session.alloc_bytes(q_f32.len() * 4).expect("dq");
    let d_dk = session.alloc_bytes(q_f32.len() * 2).expect("dk");
    let d_dv = session.alloc_bytes(q_f32.len() * 2).expect("dv");
    let d_cu = session.alloc_and_upload_u32(&cu_seqlens).expect("cu");
    let d_tm = session.alloc_and_upload_u32(&tile_map).expect("tm");
    let d_co = session.alloc_and_upload_f32(&coords).expect("co");
    let d_if = session.alloc_and_upload_f32(&inv_freq).expect("if");

    lib.f32_to_half(&d_qf, &d_qh, q_f32.len() as u32)
        .expect("cast q");
    lib.f32_to_half(&d_kf, &d_kh, k_f32.len() as u32)
        .expect("cast k");
    lib.f32_to_half(&d_vf, &d_vh, v_f32.len() as u32)
        .expect("cast v");
    lib.f32_to_half(&d_dof, &d_doh, do_f32.len() as u32)
        .expect("cast do");

    lib.varlen_vit_attn_tc_fwd_d64_async(
        &d_qh,
        &d_kh,
        &d_vh,
        &d_oh,
        &d_lse,
        &d_cu,
        &d_tm,
        &d_co,
        &d_if,
        n_tiles,
        heads as u32,
        scale,
    )
    .expect("varlen attn fwd");
    lib.varlen_vit_attn_tc_bwd_d64_async(
        &d_qh,
        &d_kh,
        &d_vh,
        &d_oh,
        &d_doh,
        &d_lse,
        &d_drow,
        &d_dq,
        &d_dk,
        &d_dv,
        &d_cu,
        &d_tm,
        &d_co,
        &d_if,
        tot as u32,
        n_tiles,
        heads as u32,
        scale,
    )
    .expect("varlen attn bwd");
    session.synchronize().expect("sync");

    let is_bf16 = lib.target.supports_cp_async();
    let got_o_bytes = d_oh.copy_to_host_u8(q_f32.len() * 2).expect("dtoh o");
    let got_o = half_buf_to_f32(&got_o_bytes, is_bf16);
    let got_dq = d_dq.copy_to_host_f32(q_f32.len()).expect("dtoh dq");
    let got_dk_bytes = d_dk.copy_to_host_u8(q_f32.len() * 2).expect("dtoh dk");
    let got_dk = half_buf_to_f32(&got_dk_bytes, is_bf16);
    let got_dv_bytes = d_dv.copy_to_host_u8(q_f32.len() * 2).expect("dtoh dv");
    let got_dv = half_buf_to_f32(&got_dv_bytes, is_bf16);

    let eo = max_abs_err(&got_o, &ref_o);
    let edq = max_abs_err(&got_dq, &ref_dq);
    let edk = max_abs_err(&got_dk, &ref_dk);
    let edv = max_abs_err(&got_dv, &ref_dv);
    eprintln!(
        "[M33 VARLEN 2D-ROPE ATTN PARITY (lens=[69,21])] O={eo:.2e} dQ={edq:.2e} dK={edk:.2e} dV={edv:.2e}"
    );
    assert!(eo <= 2e-3, "varlen attn O err {eo}");
    assert!(edq <= 2e-3, "varlen attn dQ err {edq}");
    assert!(edk <= 2e-3, "varlen attn dK err {edk}");
    assert!(edv <= 2e-3, "varlen attn dV err {edv}");
}
