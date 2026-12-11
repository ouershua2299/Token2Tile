# Token2Tile Native SM120 Low-Precision Kernels (RTX PRO 6000 Blackwell)

This report documents the two native **NVIDIA Blackwell SM120 (`sm_120a`)** low-precision Token2Tile sparse attention kernels added on this branch, together with full **21-case operator performance**, **FlashAttention-4 & FlashInfer BSA kernel comparisons**, **8-GPU PCIe Ulysses end-to-end (`Quantize-Before-All2All`) benchmarks**, **hardware profiling (`xtrace sm120` / `ncu` / `cuobjdump`)**, and **real 10-second 768p video generation fidelity**.

- **Target GPU**: 8× NVIDIA RTX PRO 6000 Blackwell Server Edition (`SM120 / sm_120a`, 188 SMs, 97.9 GiB GDDR7, 128 MiB L2, PCIe Gen5)
- **CUDA / PyTorch**: CUDA 13.0, PyTorch 2.13+cu130
- **Operator Entry Point**: `token2tile/operator/deploy_step.py` (`MaskedStepDeploy(..., precision="bf16" | "fp8" | "nvfp4")`)

---

## 1. Kernel Architecture Overview

Both kernels strictly preserve Token2Tile's exact **29-token fine-cluster routing** (`CK = 2048`, exact `select_union` bitmask, exact per-query centroid residual `tail_mma`, optional FP32 learned `sinks`, and unified `pin_tail` context keys) with **0 B stack / 0 B local register spills** and **100% bit-exact determinism**.

| Kernel Track | Precision Mode | Core Files | Algorithmic & Hardware Design |
|---|---|---|---|
| **8-bit `Arm 4e` FP8 V4** *(Production Near-Lossless)* | `precision="fp8"` | `tile_attn/src/arm4e_fp8_kernels.cuh`<br>`kmeans_maintain/src/quant_arm4e.cuh` | `K-Smooth` (`K - μ_K`) + in-register `FWHT-128` + `1×64` FP8 `QK` (`mma.sync.m16n8k32.e4m3`) + **0-SFU `ExpCast-FP8`** (`FFMA + PRMT`) + 2-MMA Tensor Core `sum(P_q)` + **Per-Head `V-Smooth`** + unified `pin_tail` (`0 µs` separate launch) + `192T` Warp-Specialized 2-CTA/SM (`mbarrier` async double-buffer, 168 regs, `0B` spill) + `tail_mma_fp8` V2 (3-CTA `.ca`, 163 regs). |
| **4-bit `NVFP4 V16` Zero-Pad** *(Maximum Speed)* | `precision="nvfp4"` | `tile_attn/src/nvfp4_zp_kernels.cuh`<br>`kmeans_maintain/src/quant_nvfp4_zp.cuh` | **0% 16-token block padding** across all cluster sizes + `K-Smooth` + K-only SmoothQuant + deterministic **`RHT-128`** (`diag(±1) @ H128`) -> compact 1×16 NVFP4 `K` (`72 B/tok`, `-44%` K bandwidth vs FP8; 47-op `16× OMMA.SF.16864.e2m1` QK at `1,742 TFLOPS` peak) + compact Per-Head `V-Smooth` FP8 `V` (`0` transpose, `0` bank conflicts) + unified `pin_tail` + **3-Stage Warp-Specialized 2-CTA/SM** (`40.1 KiB` SMEM, 168 regs, `0B` spill; `128T 3-CTA` for `N < 35K`) + `256T` high-MLP `kv_stats` + `tail_mma_fp8` V2 (3-CTA `.ca`). |

*(Pure `4/4` zero-padding NVFP4 variants — pre-quantized per-channel `V` `128T 3-CTA` [`T2T_NV4ZP_48=0`] and producer-side online `1×16` V-quantization [`T2T_NV4ZP_44_ONLINE=1`] — are also retained in `nvfp4_zp_kernels.cuh` for research ablation.)*

---

## 2. Single-GPU 21-Case MAGI-2 Performance & Accuracy Report (`SM120`)

Full multi-resolution / multi-frame / multi-budget / multi-parallelism suite (`14.8K → 116.7K` tokens, `R = 1, 4`, BF16 I/O + FP32 learned sinks), benchmarked against **Dense FA4 SM120** (primary baseline) and **Original `T2T-BF16`** on RTX PRO 6000 Blackwell:

| MAGI-2 Case (`H, N, CQ, s_frac, R`) | **Dense FA4 BF16** | **Orig `T2T-BF16`** | **`8-bit FP8 V4`** *(vs FA4 / T2T)* | **`4-bit NVFP4 V16`** *(vs FA4 / T2T / FP8)* | **FP8 SNR / Cos** | **NVFP4 SNR / Cos** |
|---|---:|---:|---|---|---:|---:|
| `272p_125f` (`H3, 14.8K, s025, R4`) | `1,237.1 µs` | `380.4 µs` | `376.1 µs` (`3.29×` / `1.01×`) | **`350.2 µs`** (`3.53×` / `1.09×` / `1.07×`) | `35.24 dB` / `0.99985` | `23.35 dB` / `0.99769` |
| `540p_61f` (`H3, 30.2K, s025, R4`) | `4,447.3 µs` | `925.8 µs` | `832.8 µs` (`5.34×` / `1.11×`) | **`756.7 µs`** (`5.88×` / `1.22×` / `1.10×`) | `34.12 dB` / `0.99981` | `23.28 dB` / `0.99766` |
| `540p_125f s005` (`0.5%`) | `15,607.9 µs` | `1,421.2 µs` | `1,317.2 µs` (`11.85×` / `1.08×`) | **`1,227.5 µs`** (`12.72×` / `1.16×` / `1.07×`) | `34.48 dB` / `0.99982` | `23.56 dB` / `0.99780` |
| `540p_125f s015` (`1.5%`) | `15,607.9 µs` | `1,962.9 µs` | `1,661.2 µs` (`9.40×` / `1.18×`) | **`1,452.5 µs`** (`10.75×` / `1.35×` / `1.14×`) | `34.41 dB` / `0.99982` | `23.72 dB` / `0.99788` |
| **`540p_125f s025` (UP8 Anchor)** | **`15,607.9 µs`** | **`2,348.8 µs`** | **`1,959.0 µs`** (`7.97×` / `1.20×`) | **`1,718.6 µs`** (**`9.08×`** / **`1.37×`** / `1.14×`) | **`33.87 dB`** / `0.99980` | **`23.56 dB`** / `0.99780` |
| `540p_125f s050` (`5.0%`) | `15,607.9 µs` | `3,264.9 µs` | `2,610.7 µs` (`5.98×` / `1.25×`) | **`2,230.0 µs`** (`7.00×` / `1.46×` / `1.17×`) | `34.11 dB` / `0.99981` | `23.49 dB` / `0.99776` |
| `540p_125f s100` (`10.0%`) | `15,607.9 µs` | `4,939.5 µs` | `3,624.6 µs` (`4.31×` / `1.36×`) | **`3,055.6 µs`** (`5.11×` / **`1.62×`** / `1.19×`) | `33.96 dB` / `0.99980` | `23.57 dB` / `0.99781` |
| `540p_125f R=1` (every-step) | `15,607.9 µs` | `3,043.5 µs` | `2,552.4 µs` (`6.11×` / `1.19×`) | **`2,292.1 µs`** (`6.81×` / `1.33×` / `1.11×`) | `34.27 dB` / `0.99981` | `23.84 dB` / `0.99794` |
| `540p CQ=232` | `15,607.9 µs` | `2,334.3 µs` | `1,937.6 µs` (`8.06×` / `1.21×`) | **`1,656.6 µs`** (`9.42×` / `1.41×` / `1.17×`) | `37.33 dB` / `0.99991` | `27.22 dB` / `0.99905` |
| `540p CQ=920` | `15,607.9 µs` | `2,516.6 µs` | `2,049.6 µs` (`7.62×` / `1.23×`) | **`1,762.0 µs`** (`8.86×` / `1.43×` / `1.16×`) | `32.85 dB` / `0.99974` | `22.44 dB` / `0.99716` |
| `540p nopin/nosink` | `15,898.9 µs` | `1,968.8 µs` | `1,649.4 µs` (`9.64×` / `1.19×`) | **`1,465.8 µs`** (`10.85×` / `1.34×` / `1.13×`) | `34.93 dB` / `0.99984` | `24.15 dB` / `0.99808` |
| `540p unaligned` (`58,317`) | `16,052.7 µs` | `2,193.8 µs` | `1,819.2 µs` (`8.82×` / `1.21×`) | **`1,654.9 µs`** (`9.70×` / `1.33×` / `1.10×`) | `34.54 dB` / `0.99982` | `24.03 dB` / `0.99802` |
| `540p skewed` | `15,607.9 µs` | `2,308.9 µs` | `1,892.5 µs` (`8.25×` / `1.22×`) | **`1,629.7 µs`** (`9.58×` / `1.42×` / `1.16×`) | `35.27 dB` / `0.99985` | `24.60 dB` / `0.99827` |
| `540p TI2V` (`60.9K`) | `17,465.9 µs` | `2,470.8 µs` | `2,087.8 µs` (`8.37×` / `1.18×`) | **`1,814.5 µs`** (`9.63×` / `1.36×` / `1.15×`) | `34.53 dB` / `0.99982` | `23.86 dB` / `0.99795` |
| `540p Long-Text` (`65.5K, pin 7250`) | `20,349.9 µs` | `4,674.0 µs` | `3,519.4 µs` (`5.78×` / `1.33×`) | **`2,885.2 µs`** (`7.05×` / **`1.62×`** / `1.22×`) | `34.30 dB` / `0.99981` | `23.65 dB` / `0.99785` |
| `540p_189f` (`87.6K`, 7.5s) | `35,846.4 µs` | `4,337.8 µs` | `3,424.7 µs` (`10.47×` / `1.27×`) | **`2,899.3 µs`** (`12.36×` / `1.50×` / `1.18×`) | `34.20 dB` / `0.99981` | `23.51 dB` / `0.99777` |
| `540p_245f` (`112.6K`, 10s) | `60,182.6 µs` | `6,691.5 µs` | `5,199.8 µs` (`11.57×` / `1.29×`) | **`4,181.8 µs`** (**`14.39×`** / **`1.60×`** / `1.24×`) | `34.62 dB` / `0.99983` | `23.91 dB` / `0.99797` |
| **`720p_125f` (`116.7K`, 5s)** | **`64,301.9 µs`** | **`7,071.8 µs`** | **`5,455.7 µs`** (`11.79×` / `1.30×`) | **`4,387.8 µs`** (**`14.65×`** / **`1.61×`** / `1.24×`) | **`34.30 dB`** / `0.99982` | **`23.49 dB`** / `0.99777` |
| `UP4` (`H=6, 58.9K`) | `32,698.2 µs` | `4,723.1 µs` | `3,827.5 µs` (`8.54×` / `1.23×`) | **`3,347.9 µs`** (`9.77×` / `1.41×` / `1.14×`) | `34.42 dB` / `0.99982` | `23.97 dB` / `0.99800` |
| `UP2` (`H=12, 58.9K`) | `64,894.7 µs` | `9,300.2 µs` | `7,409.6 µs` (`8.76×` / `1.26×`) | **`6,314.7 µs`** (`10.28×` / `1.47×` / `1.17×`) | `34.32 dB` / `0.99982` | `23.95 dB` / `0.99799` |
| `UP1` (`H=24, 58.9K`) | `129,943.4 µs` | `18,780.9 µs` | `14,851.3 µs` (`8.75×` / `1.27×`) | **`13,083.7 µs`** (`9.93×` / `1.44×` / `1.14×`) | `34.28 dB` / `0.99981` | `23.72 dB` / `0.99788` |
| **21-Case Geomean** | **`1.00×`** | **`6.39×`** | **`7.75×` FA4 / `1.21×` T2T** *(21/21 beat T2T)* | **`8.93×` FA4 / `1.40×` T2T / `1.15×` FP8** *(21/21 beat all)* | **`32.85–37.33 dB`** | **`22.44–27.22 dB`** |

- **Gate-A (`mask_exact=True` + quant-bypass `>= 50 dB`)**: **21/21 PASS** on both kernels.
- **Gate-B (refresh & reuse fidelity)**: **21/21 PASS** on both kernels; **`H3-L25` heavy-tail outlier stress test**: **`36.87 dB`** (FP8 V4) / **`25.16 dB`** (`cos = 0.99848`, NVFP4 V16).
- **Determinism & Spill**: **21/21 bit-exact deterministic**; **0 B stack / 0 B local spill** across all compiled kernels (`cuobjdump -res-usage` verified).

---

## 3. Pure Attention Kernel & Full-Operator Comparison vs Dense FA4 SM120 and FlashInfer BSA

On RTX PRO 6000 (`SM120`, `540p_125f, H=3, N=58,880, R=4`), comparing against **Dense FA4 SM120** (`328 TFLOPS`) and **FlashInfer 0.6.17 BSA** (`BlockSparseAttentionWrapper`, BF16 `B64/B128`, static pre-given BSR mask without online selection, residual, or sink):

| Budget (`s_frac`, `rho`) | **Dense FA4 SM120** | **FlashInfer BSA** *(static core only)* | **`T2T-BF16`** *(core / full)* | **`8-bit FP8 V4`** *(core / full)* | **`4-bit NVFP4 V16`** *(core / full)* | **Core vs BSA** *(FP8 / NVFP4)* | **Full vs BSA** *(FP8 / NVFP4)* |
|---|---:|---:|---:|---:|---:|---|---|
| `s005` (`rho=3.8%`) | `15,608 µs` | `631 µs` | `735 / 1,421 µs` | `546 / 1,317 µs` | **`475 / 1,228 µs`** | `1.15×` / `1.33×` | `0.48×` / `0.51×` |
| `s015` (`rho=7.1%`) | `15,608 µs` | `1,248 µs` | `1,209 / 1,963 µs` | `894 / 1,661 µs` | **`804 / 1,453 µs`** | `1.40×` / `1.55×` | `0.75×` / `0.86×` |
| **`s025` (`rho=9.6%`)** | **`15,608 µs`** | **`1,611 µs`** | `1,606 / 2,349 µs` | **`1,130 / 1,959 µs`** | **`979 / 1,719 µs`** | **`1.43×` / `1.65×`** | **`0.82×` / `0.94×`** |
| `s050` (`rho=15.1%`) | `15,608 µs` | `2,372 µs` | `2,491 / 3,265 µs` | `1,701 / 2,611 µs` | **`1,482 / 2,230 µs`** | `1.39×` / `1.60×` | `0.91×` / **`1.06×`** |
| `s100` (`rho=24.3%`) | `15,608 µs` | `3,816 µs` | `4,010 / 4,940 µs` | `2,687 / 3,625 µs` | **`2,348 / 3,056 µs`** | `1.42×` / `1.63×` | **`1.05×` / `1.25×`** |
| `720p s025` (`116.7K`) | `64,302 µs` | — | `5,355 / 7,072 µs` | `3,579 / 5,456 µs` | **`2,934 / 4,388 µs`** | (`18.0×` / `21.9×` vs FA4) | (`11.8×` / `14.7×` vs FA4) |

- **Iso-Quality vs FlashInfer BSA**: Because BSA lacks token clustering and drops unselected keys, matching Token2Tile `s025` quality requires `rho ≈ 24%` (`3,816 µs` static BSA kernel alone). At iso-quality, the **full** Token2Tile operator is **`1.95×` faster (FP8 V4)** and **`2.22×` faster (NVFP4 V16)** than static BSA.
- **Intra-Kernel Profiling (`xtrace sm120` on 188/188 SMs, 1,020,554 tile samples)**: `Arm 4e` FP8 V4 achieves **`85.8%` productive compute** (**`72.5%` pure FP8 Tensor Core MMA**: `QK 38.4% + PV 34.1%`, `Softmax/ExpCast 13.3%`) and only `14.2%` exposed memory waits; `ncu` on `NVFP4 V16` confirms `0` local memory sectors and `>96%` L2 hit rate.

---

## 4. Real 8× RTX PRO 6000 PCIe UP8 Ulysses E2E (`Quantize-Before-All2All`)

On 8× RTX PRO 6000 PCIe Gen5 (`H = 24 → 3 heads/rank, s = 0.025, R = 4, pin_tail = 1536`), pairing the low-precision operators with **QBA wire compression** (`benchmarks/sm120_lp/qba_{fp8,nvfp4}_ext.cu`) cuts PCIe All-to-All latency by **`1.69×–1.76×`**:

| 8-GPU UP8 Layer (`H=24→3/rank`) | **8× Dense FA4 BF16** | **8× Orig `T2T-BF16`** | **8× `FP8 V4` + QBA** *(FP8-O / BF16-O)* | **8× `NVFP4 V16` + QBA** *(FP8-O / BF16-O)* | **Best Speedup vs Dense / T2T** | **8/8 Ranks Min SNR & Det** |
|---|---:|---:|---:|---:|---|---|
| **`540p_125f`** (`58.9K`) | `27.88 ms` | `14.60 ms` | `9.09 ms` / `10.47 ms` | **`8.89 ms`** / `10.49 ms` | **`3.14×` / `1.64×`** | FP8: `29.88 / 33.45 dB`, V16: `22.33 / 22.85 dB` (`8/8` det) |
| **`540p_245f`** (`112.6K`) | `79.83 ms` | `28.10 ms` | `17.97 ms` / `20.71 ms` | **`17.17 ms`** / `19.98 ms` | **`4.65×` / `1.64×`** | FP8: `29.82 / 33.34 dB`, V16: `22.29 / 22.81 dB` (`8/8` det) |
| **`720p_125f`** (`116.7K`) | `84.52 ms` | `28.50 ms` | `18.64 ms` / `21.40 ms` | **`17.81 ms`** / `20.69 ms` | **`4.75×` / `1.60×`** | FP8: `29.79 / 33.27 dB`, V16: `22.31 / 22.83 dB` (`8/8` det) |

---

## 5. End-to-End Real Video Generation Verification (8× RTX PRO 6000)

Verified live on **MiniMax-H3 10s** (`1344×768`, 243 frames, 50 steps, audio+video joint DiT, `N = 73,425`, `s = 1.5%`, `R = 4`, `dense_prefix = 12`, `TAPS` keeping Layer 0 and final 4 steps in FP16; 3 prompts: `lion_s0`, `ocean_s1`, `city_s2`, SGLang-Diffusion UP8 without QBA A2A enabled):

| Arm (Native SM120 Kernels) | Mean E2E Time | **E2E Speedup vs Dense** | Sparse Step (`12..44`) | **Sparse-Step Speedup** | **PSNR vs Dense** | **SSIM vs Dense** | **LPIPS ↓ vs Dense** | **PSNR vs `T2T-FP16`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Dense FA4 BF16`** | `263.55 s` | `1.000×` | `5,340.2 ms/step` | `1.000×` | — | — | — | — |
| **`T2T-FP16`** | `187.42 s` | `1.406×` | `3,477.7 ms/step` | `1.536×` | `27.79 dB` | `0.8515` | `0.1045` | — |
| **`8-bit FP8 V4` (TAPS)** | `183.52 s` | **`1.436×`** | `3,356.6 ms/step` | **`1.591×`** | **`26.58 dB`** | **`0.8418`** | **`0.1111`** | **`27.94 dB`** |
| **`4-bit NVFP4 V16` (TAPS)** | **`182.37 s`** | **`1.445×`** | **`3,317.8 ms/step`** | **`1.610×`** | `24.04 dB` | `0.7716` | `0.1709` | `24.35 dB` |

- **16-Video MiniMax-H3 10s VBench Paper Suite (`Arm 4e` FP8)**: `27.35 dB` vs Dense (`-0.23 dB` median vs BF16 T2T `27.91 dB`), ΔLPIPS `+0.0037`, direct vs BF16 T2T **`29.41 dB` / SSIM `0.8956`**.
- **Recommendation**: Use **`precision="fp8"` (`Arm 4e` V4)** as the default production low-precision mode on SM120 (near-lossless real video quality + `7.75×` FA4 / `1.43×` BSA core speedup), and **`precision="nvfp4"` (`NVFP4 V16` Zero-Pad)** when maximum single-operator throughput (`8.93×` FA4 / `14.65×` at `720p`) is prioritized.

---

## 6. Quick Usage

```python
import sys, token2tile
sys.path.insert(0, token2tile.operator_dir())
from deploy_step import MaskedStepDeploy

# precision: "bf16" | "fp8" (8-bit Arm 4e V4) | "nvfp4" (4-bit Zero-Pad V16)
op = MaskedStepDeploy(
    H, N, CQ=N // 128, s_frac=0.025, mask_refresh=4,
    cfg_reuse=True, pin_tail=1536, precision="fp8",
)
state = op.init_state(q, k)
op.set_cfg_call(parity=0, key=layer, step=t)
out = op.step(q, k, v, state, sinks=sinks)
```

Run the self-contained SM120 Dual-Gate verification & benchmark:

```bash
python benchmarks/sm120_lp/bench_sm120_lp.py --cases 272p,540p,540p_s100,540p_cq920,720p
```
