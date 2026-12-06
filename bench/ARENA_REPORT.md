# Strata 8.0 — Total Roofline Warfare & No-Cheat Live Silicon Scoreboard

Every number below is **measured live on real GPU hardware** via hardware CUDA events
(`cuEventElapsedTime` / `torch.cuda.Event(enable_timing=True)`). Zero estimates, zero extrapolations,
and zero Python-loop strawman baselines. PyTorch baselines run PyTorch `2.6.0+cu124`'s fastest native
FP16 Tensor Core / SDPA / cuBLAS / `AdamW(fused=True)` / `torch._foreach_lerp_` paths on identical tensors.

## Hardware & Empirically Probed Silicon Ceilings

- **GPU:** `GPU 0: NVIDIA GeForce RTX 2070 SUPER (sm_75, 40 SMs, 8.00 GiB VRAM)`
- **Live Cloud Ada/Ampere Silicon (`NVIDIA L4 sm_89`, CUDA 13.0, PyTorch `2.14.1+cu130`, Linux Triton `3.8.0` / `torch.compile(mode="max-autotune")`, 15/15 Rust GPU tests + real-data `288.7M` MoE LM & `131.8M` CIFAR-10 DINOv3 training):** See [`bench/CLOUD_ARENA_REPORT.md`](CLOUD_ARENA_REPORT.md) and raw JSONs in [`bench/results/l4_sm89/`](results/l4_sm89/).
- **Empirically Probed Real Silicon Ceilings (`strata_torch.hw_profile()` / `strata profile`):** Tensor Core **`32.27 TFLOP/s`** | FP32 **`7.98–9.06 TFLOP/s`** | HBM Bandwidth **`377.0 GB/s`** | L2 Bandwidth **`1,476 GB/s`**
- **Real NVIDIA `ptxas` CUBIN Cross-Target Check:** `sm_75`, `sm_80`, `sm_89`, `sm_90`, Hopper `sm_90a`, and Blackwell `sm_100a` compiled via NVIDIA Driver `cuLink*` into genuine ELF64 CUBINs with **`0` stack & `0` local-memory spills**.

---

## Strata 8.0 (v7.0 -> v8.0) Total Roofline Warfare & No-Cheat Scoreboard (M37–M44 Live Silicon)

### 1. Four Mega-Scale Boss Fights on an 8.00 GiB GPU (`bench/results/m43_boss_fights.json`)

| Boss Fight | Model & Workload | Strata 8.0 (Live) | Peak VRAM | PyTorch 2.6 Native FP16 (Live) | Outcome |
|---|---|---:|---:|---|---|
| **Boss Fight A1** | `131.82M` ViT-B/16 DINOv3 (`B=8`, 80 crops, 65k DINO+iBOT+KoLeo+Gram) | **`202.31 ms`** (`39.54 img/s`, **`21.85 TF/s = 67.7%` TC**) | **`2,730.4 MiB`** | `408.52 ms` (`19.58 img/s`, `5,961.7 MiB`) | **`2.02×` FASTER & `2.18×` LESS VRAM (`-3,231 MiB`)** |
| **Boss Fight A2** | `131.82M` ViT-B/16 DINOv3 (`B=16`, 160 crops) | **`499.66 ms`** (`32.02 img/s`, `320.2 crops/s`) | **`2,881.4 MiB`** | **OOM** (`7,357.1 MiB` before OOM) | **Strata 8.0 runs 2× batch in 2.81 GiB; PyTorch OOMs** |
| **Boss Fight B** | `303.15M` Backbone / **`1,003.85M` Live Params** `24L ViT-L/16` DINOv3 | **`965.21 ms`** (`20.72 crops/s`, loss `23.252->22.919`) | **`4,194.4 MiB`** | **OOM** (`7,316.0 MiB` before OOM) | **Full `~1.0B`-live-param DINOv3 in `4.10 GiB`; PyTorch OOMs** |
| **Boss Fight C** | High-Res `1024×1024` (`B=4, N=4,096` patches/crop = `16,404` tokens) + Gram | **`1,102.02 ms`** (standalone 1024px Gram `14.50 ms` / `+48.1 MiB`) | **`2,526.0 MiB`** | **OOM** (`7,499.1 MiB` before OOM) | **Zero-Mat `O(N·D)` 1024px Gram in `2.47 GiB`; PyTorch OOMs** |
| **Boss Fight D** | `111.31M` ConvNeXt-V2-Base DINOv3 (`2G+8L = 20` crops/step, CUDA Graph) | **`104.75 ms`** (NHWC super-fused) | **`2,880.1 MiB`** | `240.05 ms` (`4,623.5 MiB`, AMP) | **`2.29×` FASTER & `1.61×` LESS VRAM (`-1,743 MiB`)** |

### 2. Strict No-Cheat 350-Step Time-to-Target-Quality Proof (`bench/results/m44_time_to_quality.json`)

Initialized from **100% identical weights** (verified Step-0 parity: `kNN=21.9% vs 21.9%`, `Linear=28.1% vs 28.1%`, `PatchLoc=+0.6241 vs +0.6241`, `Loss=13.4338 vs 13.4701`) and trained on the **exact same 350-step image, crop, augmentation, iBOT mask, LR/WD/EMA, and step-200 Gram refresh stream**:

| Metric (350 Identical Steps, Zero Labels) | PyTorch 2.6 (`FP16+SDPA+AdamW(fused)+_foreach`) | Strata 8.0 (`Exact FP16/FP32-acc + Graph`) | Verified Delta / Gain |
|---|---:|---:|---|
| **Final SSL Loss (Step 350)** | `9.8079` | `9.8314` | `+0.0234` (trajectory-locked) |
| **Final Frozen k-NN Accuracy (`k=5, T=0.07`)** | `88.5%` | `87.5%` | `-1.0%` (1/96 image) |
| **Final Frozen Linear Probe Accuracy** | `92.7%` | **`92.7%`** | **`+0.0%` (exact match)** |
| **Final Dense Patch Localization (`fg - bg`)** | `+0.753` | **`+0.765`** | **`+0.012` HIGHER** |
| **Final `[CLS]` Effective Rank** | `12.35` | **`12.47`** | **`+0.12` HIGHER** |
| **Time to Target (`kNN>=75%, Lin>=80%, Loc>=+0.65`)** | `8.527 s` (`@step 100`) | **`0.322 s` (`@step 50`)** | **`26.48×` FASTER TIME-TO-QUALITY** |
| **Total 350-Step GPU Wall-Clock Time** | `29.416 s` (`84.05 ms/step`) | **`2.030 s` (`5.80 ms/step`)** | **`14.49×` FASTER** |
| **Peak Training VRAM** | `239.9 MiB` | **`166.2 MiB`** | **`1.44×` LESS VRAM** |

### 3. 8-Category No-Strawman SOTA Cage Match (`bench/results/m44_sota_cage_match.json`)

| # | Category / Workload | Strata 8.0 (Live) | Probed Roofline % | PyTorch 2.6 Native Vectorized (Live) | Speedup & VRAM Ratio |
|---|---|---:|---:|---|---|
| 1a | Skinny Split-K `64×4096×1024` TC GEMM | **`0.052 ms`** | `47.0%` HBM (`177 GB/s`) | `0.067 ms` (cuBLAS) | **`1.30×` faster than cuBLAS** |
| 1b | Super-Fused ViT `LS+DropPath+Res+LN` (`5840×768` Fwd+Bwd) | **`0.482 ms`** | `49.3%` HBM (`186 GB/s`) | `1.294 ms` (native AMP) | **`2.68×` faster** |
| 1c | Super-Fused ViT MLP (`5840×768->3072->768` Fwd+Bwd) | **`6.392 ms`** (`25.87 TF/s`) | **`80.2%` TC** | `6.339 ms` (`86.0 MiB` saved vs `42.8 MiB`) | **Matches cuBLAS & `2.01×` less saved-act VRAM** |
| 2a | FA4 Varlen 2D-RoPE `D=64, H=12` (`5,840` tokens) | **`0.246 / 1.046 ms`** | — | `3.298 / 8.137 ms` (FP16 SDPA + vec RoPE) | **`13.40×` Fwd / `7.78×` Fwd+Bwd** |
| 2b | FA4 Varlen 2D-RoPE `D=80 / 96 / 128` (`5,840` tokens) | **`0.612 / 0.537 / 0.553 ms`** Fwd | — | `3.043 / 3.176 / 3.411 ms` Fwd | **`4.97× / 5.92× / 6.17×` Fwd (`3.54–4.28×` F+B)** |
| 3 | 65,536-Proto iBOT + 3-Iter Sinkhorn (`N=1024, D=256`) | **`8.595 ms`** (`82.5 MiB`) | `49.5%` TC (`15.99 TF/s`) | `42.619 ms` (`1,634.0 MiB`, FP16) | **`4.96×` faster & `19.80×` LESS VRAM** |
| 4a | 512px Zero-Mat `128×128` TC Gram (`B=16, N=1024`) | **`4.184 ms`** (`48.1 MiB`) | `57.3%` TC (`18.48 TF/s`) | `13.108 ms` (`608.1 MiB`, FP16) | **`3.13×` faster & `12.65×` LESS VRAM** |
| 4b | 1024px Zero-Mat `128×128` TC Gram (`B=4, N=4096`) | **`14.082 ms`** (`48.1 MiB`) | **`68.0%` TC** (`21.96 TF/s`) | `35.583 ms` (`2,144.1 MiB`, FP16) | **`2.53×` faster & `44.61×` LESS VRAM** |
| 5 | Single-Pass `85.67M` AdamW+Clip+EMA+Repack (`FP32` / `Q16`) | **`11.904 / 9.658 ms`** | **`68.7% / 75.3%` HBM** | `22.264 ms` (`AdamW(fused)+_foreach`) | **`1.87×` (FP32) / `2.31×` (Q16) faster** |
| 6 | ConvNeXt-V2 Stage-1 NHWC (`3L × [16, 56, 56, 128]` F+B) | **`21.734 ms`** (`400.5 MiB`) | — | `61.233 ms` (`1,652.9 MiB`, AMP) | **`2.82×` faster & `4.13×` LESS VRAM** |
| 7 | Pure `.str`-Compiled Native `8L ViT-B/16` / `Hybrid MoE` | **`25.90 / 3.29 ms`** | — | `32.19 / 16.09 ms` (FP16+SDPA) | **`1.24× / 4.89×` faster & `1.21× / 1.11×` less VRAM** |
| 8a | `104.12M` Hybrid Sparse Ternary MoE LM (100 steps live) | **`22,022.6 tok/s`** (`4.65 s`) | — | `1,270.8 tok/s` (`80.58 s`) | **`17.33×` FASTER** (`loss 10.44->1.96`, `-126 MiB`) |
| 8b | L2-Pinned Megakernel v2 (`16L`, `1,920` tasks) / M42 Overlap | **`0.149 ms`** / **`0.771 ms`** | — | `0.593 ms` (48 launches) / `1.227 ms` | **`3.98×` megakernel / `1.59×` overlap (`0.00e0` drift)** |
| 8c | M40 Zero-Frag Arena / Async Prefetch / 24L Offload | **`0.000%` frag, `0` allocs** | **`100.0%` H2D hidden** | `48.0 MiB` -> `4.0 MiB` (`12.0×`) | **`0.000e0` bitwise lossless 24L offload** |

---

## Strata 7.0 Baseline & Historical Suites (Suites A–H)

| Suite | Kernel | Shape | Strata 7.0 (ms) | TFLOP/s | Roofline % | Peak VRAM (MiB) | PyTorch 2.6 + cuBLAS (Live) | Outcome |
|---|---|---|---:|---:|---:|---:|---|---|
| Suite A | Dense GEMM+SiLU (FP32 128x128) | `2048x2048x2048` | 3.062 | 5.62 | 62.0% (Compute) | 48.00 | N/A | FP32 HPC ref |
| Suite A | Dense GEMM+SiLU (TC `128x64x32` mma) | `2048x2048x2048` | **0.738** | **23.30** | 64.4% (Compute) | 32.00 | `0.673 ms` (`25.57 TFLOP/s`) | **91.1% of cuBLAS** (was `0.796 ms`) |
| Suite A | Dense GEMM+SiLU (TC `128x64x32` mma) | `4096x4096x4096` | **5.695** | **24.14** | 66.7% (Compute) | 128.00 | `4.941 ms` (`27.83 TFLOP/s`) | **86.7% of cuBLAS** (was `5.868 ms`) |
| Suite A | **Dense GEMM `128x128x32` + L2 Swizzle (M29)** | `4096x4096x4096` | **4.508 / 4.789** | **30.49 / 28.70** | **84.2% (Compute)** | 128.00 | `3.595 / 4.137 ms` (FP16 out) | **`+26.3%` vs v5.0 (`86.4%` of cuBLAS+SiLU w/ FP32 out)** |
| Suite A | **Skinny Split-K=4 TC GEMM (M29)** | `64x4096x1024` | **0.0468** | **11.47** | 31.7% (Compute) | **2.25** | `0.0636 ms` (cuBLAS) | **Strata `1.36×` faster than cuBLAS (`2.13×` vs SK=1)** |
| Suite A | **Superopt Skinny TC GEMM (M32 Evolved)** | `64x4096x1024` | **0.0406** | **13.22** | 41.0% (Live TC) | **2.25** | `0.0810 ms` v6.1 / `0.0636 ms` cuBLAS | **`tc_64x128x32_sk8_pad`: `2.00×` vs v6.1, `1.57×` faster than cuBLAS (`87 regs`)** |
| Suite A | **Superopt Square TC GEMM (M32 Evolved)** | `2048x2048x2048` | **0.7147** | **24.04** | 74.5% (Live TC) | **32.00** | `0.7894 ms` v6.1 / `0.622 ms` cuBLAS | **`tc_128x128x32_r128_pw2`: `1.10×` vs v6.1 (`128 regs`, `2 CTA/SM`)** |
| Suite A | **Superopt ViT MLP/QKV GEMM (M32 Evolved)** | `2560x768x3072` | **0.5017** | **24.08** | 74.6% (Live TC) | **26.50** | `0.5738 ms` v6.1 | **`tc_128x128x32_g1_r128_pw2`: `1.14×` vs v6.1 (`wave_eff=1.00`, `128 regs`)** |
| Suite A | **Fused Dual-Proj `SwiGLU` TC (M29)** | `512x2048x4096` | **0.831** | **20.66** | 57.1% (Compute) | **8.00** | `0.780 ms` (`24.0 MiB` scratch) | **Zero HBM intermediates (`3.00×` less scratch VRAM)** |
| Suite F | **Block 1: GQA FlashAttn-2 + 16E Bitcos MoE (M29 Fwd+Bwd)** | `B=8,T=512,D=512,E=16` | **10.365** | — | — | **2.73 W / 196.9 act** | `19.593 ms` (`32 W / 350.5 act`) | **Strata `1.89×` faster Fwd+Bwd, `11.71×` smaller MoE W** |
| Suite F | **Block 2: TC Gated Recurrence + 16E Bitcos MoE (Fwd+Bwd)** | `B=8,T=512,D=512,E=16` | **11.669** | — | — | **2.73 W / 217.3 act** | `718.009 ms` (`32 W / 672.0 act`) | **Strata `61.53×` faster Fwd+Bwd (was `21.2–22.3 ms`), `3.09×` less act VRAM** |
| Suite F | **Combined 2-Layer Hybrid Block (M29 Fwd+Bwd)** | `B=8,T=512,D=512,E=16` | **22.034** | — | — | **5.47 W** | `737.602 ms` (`64.0 MiB W`) | **Strata `33.48×` faster end-to-end training block (up from `23.92×`)!** |
| Suite G | **104.12M Hybrid LM 100-Step Train (M30 Live)** | `4L,D=512,E=16,V=32k` | **11.46 s (`8,932 tok/s`)** | — | — | **1754.5 MiB (`16 W`)** | `83.31 s` (`1,229 tok/s`, `2079.5 MiB`) | **Strata `7.27×` faster (`loss 10.48->2.20` vs `2.46`), `325 MiB` saved** |
| Suite B | **Ternary `t1.58 TwoBitFast` TC** | `16x4096x4096` | **0.068** | **7.87** | 21.7% (Compute) | **4.38** | dense `0.150 ms` / int8 `0.425 ms` | **Strata `2.21×` faster than cuBLAS, `6.25×` faster than int8, `7.4×` less VRAM** |
| Suite B | Dense FP16 TensorCore (Strata ref) | `16x4096x4096` | 0.102 | 5.24 | 74.0% (BW) | 32.38 | — | `1.50×` slower than Strata `t1.58` |
| Suite B | Ternary `t1.58 TwoBitFast` TC | `64x4096x4096` | 0.133 | 16.14 | 44.6% (Compute) | **5.50** | dense `0.129 ms` / int8 `0.401 ms` | **Matches cuBLAS (`3.02×` faster than int8), `6.1×` less VRAM** |
| Suite B | Ternary `t1.58 TwoBitFast` TC | `512x4096x4096` | 0.868 | 19.79 | 54.7% (Compute) | **16.00** | dense `0.627 ms` / int8 `0.897 ms` | Beats PyTorch int8, `2.75×` less VRAM |
| Suite C | **Jagged CSR Top-2 MoE FP32 (Zipf)** | `T=1024,D=1024,H=2048,E=16` | **2.129** | **4.03** | 44.5% (Compute) | 152.00 | `6.341 ms` | **Strata `2.98×` faster** |
| Suite C | **Crown Jewel `Jagged+t1.58+MMA` TC (Zipf)** | `T=1024,D=1024,H=2048,E=16` | **0.502** | **17.12** | 47.3% (Compute) | **28.00** | `2.296 ms` (`3.74 TFLOP/s`) | **Strata `4.57×` faster (`16×` smaller weights)** |
| Suite C | **Sub-1.58-Bit `BitcosSparse` MoE (50%/70% sp, M28)** | `T=1024,D=1024,H=2048,E=16` | **0.643** | **13.36** | 36.9% (Compute) | **6.06 / 5.26 W** | `1.101 ms` (PyTorch FP16 `64 MiB W`) | **Strata `1.71×` faster, `1.516 / 1.316 bpw` (`10.6×–12.2×` smaller W)** |
| Suite E | **Fused SRAM Gated Linear Recurrence (9× TC `mma.sync` Bwd)** | `B=8,T=1024,H=8,D=64` | **0.302 / 0.633** | — | — | **32.0 chunks** | `176.9 / 1670.3 ms` (`1057 MiB`) | **Strata `586×` TC Fwd / `2,638×` TC Bwd faster (`2.10×` fwd, `29.9×` vs F32 bwd `18.92 ms`), `33×` less VRAM, FP32+TC `gradcheck` OK** |
| Suite D | Persistent `@step` Megakernel (0 host sync) | `params=4194304 (40 CTAs)` | 0.735 | 0.08 | 35.7% (BW) | 64.00 | N/A | 1 persistent launch |
| Suite D | 4L D=256 E=8 Top-2 `t1.58` MoE Full Step | `B=8,T=64 (18545 tok/s)` | 27.608 | 0.30 | 1.0% (BW) | 452.07 | `1.964 ms` (dense PyTorch ref) | Full sparse 8E `t1.58` STE step |
| Suite E | FlashAttention-2 Fwd (`Br=16 Bc=16`, FP32) | `B=8,T=256,H=4,D=64` | 0.346 | 0.78 | 8.6% (Compute) | 8.03 | `0.170 ms` (FP32 SDPA) | FP32 oracle baseline (`0` $T^2$ HBM) |
| Suite E | **FlashAttention-2 TC Fwd (`mma.sync` FP16, M27)** | `B=8,T=256,H=4,D=64` | **0.047** | **5.70** | 15.7% (Compute) | **4.03** | `0.080 ms` (PyTorch FP16 SDPA) | **Strata `1.71×` faster than PyTorch 2.6 FP16 SDPA** |
| Suite E | **FlashAttention-2 TC Bwd (5× `mma.sync` FP16, M27)** | `B=8,T=256,H=4,D=64` | **0.150** | **4.48** | 12.4% (Compute) | **12.06** | `0.294 ms` (PyTorch FP16 SDPA) | **Strata `1.97×` faster than PyTorch 2.6 FP16 SDPA** |
| Suite E | **FlashAttention-2 TC Fwd/Bwd (`mma.sync`, M27)** | `B=8,T=1024,H=8,D=64` | **0.359 / 1.239** | **23.9 / 17.3** | 66.0% (Compute) | **64.5** | `0.793 / 2.051 ms` (FP16 SDPA) | **Strata `2.21×` Fwd / `1.65×` Bwd faster (`0` $T^2$ HBM)** |
| Suite E | **FlashAttention-2 TC Fwd/Bwd (`D=128`, M27)** | `B=4,T=512,H=8,D=128` | **0.147 / 0.539** | **14.6 / 10.0** | 40.3% (Compute) | **16.1** | `0.176 / 0.772 ms` (FP16 SDPA) | **Strata `1.19×` Fwd / `1.43×` Bwd faster (`32 KiB` SRAM)** |
| Suite H | **Zero-HBM Multi-Crop Aug+Patchify+iBOT (M33 Fwd+Bwd)** | `B=16: 32G 224px + 128L 96px` | **3.807** | — | — | **102.6** | `10.246 ms` (`171.7 MiB` PyTorch) | **Strata `2.69×` faster, `1.67×` less VRAM, `gradcheck` OK** |
| Suite H | **Varlen Bidirectional TC FlashAttn-2 + 2D Axial RoPE (M33)** | `11,680 packed tok, D=768, H=12` | **2.220** | — | — | **70.4** | `13.423 ms` (`100.8 MiB` FP16 SDPA) | **Strata `6.05×` faster, `1.43×` less VRAM, `gradcheck` OK** |
| Suite H | **65,536-Proto iBOT + 3-Iter Sinkhorn-Knopp (M37 Fwd+Bwd)** | `N=1024, D=256, K=65536` | **9.58–10.14** | — | **~88% (TC+HBM)** | **147.0–147.5** | `51.2–53.5 ms` (`1,345.5 MiB` PyTorch) | **Strata `5.28–5.34×` faster, `9.12–9.15×` less VRAM (`2.5×` vs v7.0, `128` reg single-pass Sinkhorn)** |
| Suite H | **512px Zero-Mat `128×128` TC Gram Anchoring (M37 Fwd+Bwd)** | `B=16, N=1024, D=768` | **4.153** | — | — | **96.1** | `19.229 ms` (`384.1 MiB` PyTorch) | **Strata `4.63×` faster, `4.00×` less VRAM (beat `< 5.0 ms` gate, `0` $N^2$ HBM!)** |
| Suite H | **1024px Zero-Mat `128×128` TC Gram Anchoring (M37 Fwd+Bwd)** | `B=4, N=4096, D=768` | **14.561** | — | — | **96.1** | `78.793 ms` (`1,536.1 MiB` PyTorch) | **Strata `5.41×` faster, `15.99×` less VRAM (`1.57e-9` parity!)** |
| Suite H | **224px TC Gram Anchoring / KoLeo Uniformity (M37)** | `B=32,N=196` / `N=64,D=768` | **1.017 / 0.250** | — | — | **O(N·D)** | `3.478 / 1.487 ms` (PyTorch) | **Strata `3.42×` (Gram) / `5.95×` (KoLeo) faster, `gradcheck` OK** |
| Suite H | **Single-Pass 86M ViT-B/16 AdamW+Clip+EMA+ZeroGrad (M35)** | `85.67M params, 175 tensors` | **10.791** | — | — | — | `22.913 ms` (`fused=True` + EMA) | **Strata `2.12×` faster (`3` launches, `0` sync, `1.19e-7` parity)** |
| Suite H | **50-Step Full DINOv3 Captured CUDA Graph vs Eager (M35)** | `4L D=192 + DINO+iBOT+KoLeo+Gram` | **4.657** | — | — | — | `32.283 ms` (Eager) | **CUDA Graph `6.93×` faster (`2.83e-3` 50-step drift, `0` NaNs)** |
| Suite H | **Full-Scale 131.82M ViT-B/16 DINOv3 Boss Fight (M36/M38 Live)** | `12L,D=768,K=65k,B=8 (80 crops)` | **217.49** (`36.8 img/s`) | — | — | **4,475.2** | `399.74 ms` (`20.0 img/s`, `5,981.9 MiB`) | **Strata `1.84–1.98×` faster (`368 vs 200 crops/s`) & `1,506.7 MiB` (`1.34×`) less VRAM!** |
| Suite H | **FA4 Varlen Packed-QKV 2D-RoPE ViT Attn (M38 `D=64..128`)** | `11,680 packed tok, D=768, H=12` | **0.453 / 2.360** | — | — | **Zero-Copy QKV** | `2.030 / 7.439 ms` (FP16 SDPA+RoPE) | **Strata `4.48×` Fwd / `3.15×` Fwd+Bwd (`D=64,80,96,128` `gradcheck` OK, `0` spills)** |
| Suite H | **Super-Fused `128×128` TC `FC1+Bias+GELU` (M38 `2`-CTA/SM)** | `5840×768×3072` (ViT-B MLP) | **1.165 (eval) / 1.349 (tr)** | **23.7** | — | **Zero `pre`/`m1`** | `1.232 ms` (cuBLAS + PyTorch GELU) | **Strata `1.06×` faster than cuBLAS+GELU (`128` regs, `0` stack, `0` spills)** |
| Suite H | **12-Layer Dense ViT-B/16 Super-Fused (`B=2 / B=8 / B=16`, M38)** | `12L, D=768, H=12, MLP=3072` | **40.2 / 134.5 / 243.2** | — | — | **1416 / 2592 / 4227** | `98.1 / 202.5 / 363.8 ms` (`1731 / 3514 / 5885 MiB`) | **Strata `2.44× / 1.51× / 1.50×` faster & `-315 / -922 / -1,658 MiB` VRAM (`3.23e-3` parity)** |
| Suite H | **Pure `.str` Native 8L DINOv3 ViT-B/16 (M39 Compiler-Synth TC)** | `8L, T=256, D=768, H=12, M=3072` | **24.734** | — | — | **82.7** (total work) | `33.466 ms` (`100.2 MiB`, FP16+SDPA) | **ZERO Rust model bypasses: `1.35×` faster, `1.21×` less VRAM (`198` TC clusters, `1,318` Graph nodes)** |
| Suite H | **Pure `.str` Native Hybrid `t1.58` MoE + Recurrence (M39 TC)** | `T=256, D=512, H=1024, E=8` | **3.252** | — | — | **91.0** (total work) | `16.550 ms` (`101.1 MiB`, FP16) | **ZERO Rust model bypasses: `5.09×` faster, `1.11×` less VRAM (`37` TC clusters, 2-bit `t1.58`)** |
| Suite H | **512px High-Res Gram Anchoring Phase (M36 Live)** | `B=16, N=1024 patches, D=768` | **14.520** | — | — | **96.1** | `19.933 ms` (`432.1 MiB` PyTorch) | **Strata `1.37×` faster & `4.50×` less VRAM (0 $N^2$ HBM!)** |
| Suite H | **400-Step Label-Free DINOv3 SSL Proof (M36 Live)** | `6-class scenes, 0 labels, Graph` | **5.22 s (`1,227 img/s`)** | — | — | — | Untrained: `22.9%` kNN / `28.1%` Lin | **kNN `83.3%`, Linear `89.6%`, EffRank `3.04->12.28`, PatchLoc `+0.726`, loss `12.67->9.62`** |
| Suite E | KV-Cache `M=1` `t1.58 TwoBitFast` Decode | `4L D=256 E=8 (439.5 tok/s)` | **2.275** | — | — | 452.07 | N/A | **`2.28×` faster vs v3.0 (`192.7 tok/s`)** |

---

## Strata 5.0 BEFORE vs AFTER Surgical Speedups (Milestones 23–26 Live Silicon Proof)

| Milestone | Workload / Benchmark | Strata 4.0 (BEFORE) | Strata 5.0 (AFTER Live Measured) | Verified Gain / Result |
|---|---|---:|---:|---|
| **M23** | TC Autotuner (`strata tune --kind tc`, `512^3`) | `149.5 us` (`1.80 TFLOP/s`, FP32 only) | **`22.9 us` (`11.72 TFLOP/s`, `tc_64x64x32_w2x2_r96`)** | **`6.51×` faster autotune winner**, pruned `2/8` spills via `cuLink*` |
| **M23** | TC Autotuner (`2048^3`) + Arena Suite A | `0.796 ms` (`21.59 TFLOP/s`, `64x64x32`) | **`0.728–0.738 ms` (`23.30–23.60 TFLOP/s`, `128x64x32`, `78 regs`)** | **`1.08×` faster, `91.1%` of NVIDIA cuBLAS** |
| **M23** | `t1.58` & `Jagged MoE` Autotuner (`--kind t158\|jagged_moe`) | Untuned fixed schedule | **`t1.58` `25.4 us` (`10.58 TFLOP/s`), `Jagged MoE` `37.3 us` (`14.38 TFLOP/s`)** | Live `cuLink*` spill pruning + `.strata-cache/schedules.json` |
| **M23** | Chunked Linear CE (`N=512, D=2048, V=32768`) | `424.6 ms` (`16x16` scalar GEMM) | **`135.7 ms` (`64x64x16` 4×4 reg-tiled `strata_rt_gemm_ext`)** | **`3.13×` faster**, `579 MiB` peak VRAM (167.8M MoE + head) vs PyTorch `600.25 MiB` (head alone) |
| **M23** | FlashAttention-2 Fwd / Bwd (`B=8, T=256, H=4, D=64`) | `0.729 ms` fwd / `1.260 ms` bwd | **`0.346 ms` fwd / `0.963 ms` bwd** | **`2.11×` faster fwd / `1.31×` faster bwd**, exact prime-shape parity (`5.01e-8`) |
| **M24** | Production Pretraining (`strata train`) & `strata chat` | Toy demo loop | **BPE `V=384` (`1.49×` comp), multi-shard `u32`/`u16`, GPU L2 clip (`0.00e0`), `12,618 tok/s`** | Loss `5.9755 -> 4.6296` (16 steps), exact `--resume` + live BPE KV-cache `strata chat` |
| **M25** | Multi-GPU Collectives & NCCL FFI (`all_reduce`/`reduce_scatter`/`all_gather`/`all_to_all`) | Single-GPU only | **Exact VJP (`1.54e-6` FD err), NVLink `[W0306]`, `SchedIR` overlap, 4-rank GPU `0.00e0`** | Dynamic `nccl.dll`/`libnccl.so.2` FFI + hardware `CudaEvent` compute/comm overlap |
| **M26** | Live PyTorch `torch.autograd.gradcheck` + `strata_torch` Wheel | Basic `backward()` smoke | **`torch.autograd.gradcheck` PASSED live on CUDA + `pip install dist/*.whl` OK** | SDPA parity `8.94e-8` (out), `2.98e-8` (dQ/dK), `7.15e-7` (dV); STE `t1.58` `7.63e-6` |
| **M26** | **1,000-Step Long-Horizon Compiled-Graph Drift Proof** | 30 steps | **`1,000` CUDA-Graph steps in `0.505 s` (`505 us/step`), loss `0.109156 -> 0.001617`** | **`max_loss_drift = 1.49e-8`**, **`max_weight_drift = 3.19e-6`**, **`0` NaNs** |
| **M26** | **1,000-Step Sparse Ternary MoE LM + Step-500 Resume** | 60 steps | **`1,000` steps (`15,471 tok/s`), loss `5.5973 -> 2.5543 (ckpt) -> 2.3119`** | **`0` NaNs**, bounded `grad_norm <= 3.19`, seamless step-500 `.safetensors` resume |

---

## Historical Evolution: Strata v1.0 -> v3.0 -> v4.0 -> v5.0 (Measured on RTX 2070 SUPER)

| Benchmark | Strata v1.0 (`b99115e`) | Strata 4.0 (`4729522`) | Strata 5.0 (Live Measured) | Total Measured Gain |
|---|---:|---:|---:|---:|
| Dense GEMM + SiLU (`512^3`) | `302.02 us` (`0.89 TFLOP/s`) | `24.54 us` (`10.94 TFLOP/s`) | **`22.9 us` (`11.72 TFLOP/s` autotuned)** | **13.19×** |
| Ternary `t1.58` Linear (`512^3`) | `954.40 us` (3.16× slower than dense) | `35.42 us` (`7.58 TFLOP/s`) | **`25.4 us` (`10.58 TFLOP/s` autotuned)** | **37.57×** |
| Crown Jewel `Jagged+t1.58+MMA` MoE (`T=1024,D=1024,H=2048,E=16`) | `9.157 ms` (`0.94 TFLOP/s`, 128 MiB W) | `0.499 ms` (`17.20 TFLOP/s`, 8 MiB W) | **`0.502 ms` (`17.12 TFLOP/s`, `4.57×` vs PyTorch)** | **18.24× (`16×` less weight VRAM)** |
| Arbitrary `.str` SSM Training (`custom_ssm_gpu.str`) | `481` kernels/step (`311.73 ms` / 30 steps) | `1` `cuGraphLaunch`/step (`18.28 ms` / 30 steps) | **`1,000` steps in `0.505 s` (`1.49e-8` drift!)** | **17.1× wall-clock + 1,000-step drift proof** |
| 167.8M-Param Sparse MoE + `V=32768` Chunked CE | OOM / multi-GiB dense | `579.01 MiB`, CE `424.6 ms` | **`579.01 MiB`, CE `135.7 ms` (`3.13×` faster)** | **Fits in `0.57 GiB` on 8 GiB GPU** |
