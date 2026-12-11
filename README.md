<h1 align="center">Token2Tile</h1>

<p align="center">
  <b>Token-Wise Sparse Attention with Tile Execution<br>through a Low-Rank Space for Video DiTs</b>
</p>

<p align="center">
  Xuecheng Wu<sup>1,2</sup>&nbsp;&nbsp; Aichen Feng<sup>2</sup>&nbsp;&nbsp; Jinyan Chen<sup>2</sup>&nbsp;&nbsp; Qingjie Zhao<sup>1</sup>&nbsp;&nbsp; Julien Lai<sup>2</sup><br>
  <sup>1</sup>Beijing Institute of Technology&nbsp;&nbsp;&nbsp; <sup>2</sup>NVIDIA
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.17930"><b>Paper (arXiv:2611.17930)</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="docs/configuration.md"><b>Configuration</b></a> &nbsp;·&nbsp;
  <a href="docs/sm120_low_precision.md"><b>SM120 FP8 & NVFP4 Report</b></a> &nbsp;·&nbsp;
  <a href="token2tile/operator/README.md"><b>Operator</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>Citation</b></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" alt="Token2Tile: higher fidelity at comparable end-to-end speed" width="100%">
</p>

Token2Tile is a **training-free sparse attention operator** for video diffusion transformers. It gives a
**1.48-1.54x end-to-end speedup** over dense FlashAttention-3 on MiniMax-H3 and Wan2.1-14B. At comparable speed on
H3 it stays **5.5-6.8 dB closer to the dense video** than block-sparse attention (SOL, SubBlock); on Wan it is
4.6-4.8 dB closer than SOL while running faster. No training, no model change.

## Why it works

Sparse attention is most accurate when every query chooses its own keys, but GPU kernels are fast on tiles.
Token2Tile keeps both:

- **Per-query scoring.** Queries and keys are projected into one online rank-32 space fitted to preserve the
  attention logits. Keys are clustered there; every query scores the key clusters with its own vector and keeps the
  best ones up to a token budget.
- **Per-query residual.** Key clusters outside the union executed by a query's cluster still contribute through
  their centroid and value sum, weighted by the query's own score and merged with the exact part under one softmax.
- **Tile execution.** Queries that score alike are clustered; a query cluster executes the union of its members'
  selections as exact attention packed into GPU tiles.

## What is in this repository

The attention operator, its CUDA kernels, and the SGLang-Diffusion integration for Wan2.1 and MiniMax-H3, with the
generation configs of the main results.

## Requirements

- NVIDIA Hopper (H100 / H200 / H20, `SM90a`) or Blackwell Workstation/Server GPUs (RTX PRO 6000 Blackwell, `SM120a` — native BF16/FP16, 8-bit FP8 `Arm 4e` V4, and 4-bit Zero-Pad NVFP4 V16 kernels).
- CUDA 13 toolkit with `nvcc`, PyTorch with Triton.
- SGLang at the commit in `integrations/sglang/SGLANG_BASE_COMMIT`, with its diffusion extras.
- For the metrics: `imageio-ffmpeg`, `scikit-image`, `lpips`.

## SM120 Low-Precision Kernels (RTX PRO 6000 Blackwell)

This branch adds two native **`sm_120a`** low-precision sparse attention kernels (`0B` register spill, `100%` bit-exact deterministic, `21/21` Gate-A exact 29-token routing equivalence):

| Kernel (`MaskedStepDeploy(..., precision=...)`) | 21-Case Geomean vs Dense FA4 | `540p_125f` (`58.9K`) | `720p_125f` (`116.7K`) | Pure Core vs FlashInfer BSA (`540p s025`) | 8× PRO 6000 PCIe UP8 + QBA (`720p`) | 21-Case SNR | MiniMax-H3 10s E2E PSNR |
|---|---|---|---|---|---|---|---|
| **`precision="fp8"` (`8-bit Arm 4e V4`)** *(Default)* | **`7.75×`** (`1.21×` T2T) | `1.96 ms` (`7.97×`) | `5.46 ms` (`11.79×`) | **`1.43×`** (`1.95×` iso-quality full) | `18.64 ms` (**`4.53×`** FA4) | **`32.85–37.33 dB`** | **`26.58 dB`** (`1.44×` E2E) |
| **`precision="nvfp4"` (`4-bit Zero-Pad V16`)** *(Max Speed)* | **`8.93×`** (`1.40×` T2T) | **`1.72 ms`** (`9.08×`) | **`4.39 ms`** (`14.65×`) | **`1.65×`** (`2.22×` iso-quality full) | **`17.81 ms`** (**`4.75×`** FA4) | **`22.44–27.22 dB`** | `24.04 dB` (`1.45×` E2E) |

See the full performance, BSA comparison, 8-GPU QBA, `xtrace sm120`, and real video accuracy report in [`docs/sm120_low_precision.md`](docs/sm120_low_precision.md).

The kernels are fixed to head dimension 128 and 2048 key clusters. They are compiled on first use (a few minutes
once; cached by PyTorch afterwards).

## Install

```bash
git clone https://github.com/ouershua2299/Token2Tile token2tile && cd token2tile
pip install -e .                                   # the token2tile package: operator + kernel sources

git clone https://github.com/sgl-project/sglang ../sglang
git -C ../sglang checkout $(cat integrations/sglang/SGLANG_BASE_COMMIT)
integrations/sglang/apply.sh ../sglang             # registers the t2t_attn attention backend
pip install -e "../sglang/python[diffusion]"
```

`apply.sh` applies a small patch (backend registration, per-step metadata) and copies
`integrations/sglang/backend/t2t_attn.py` into the checkout. The backend finds the operator through the installed
`token2tile` package; set `T2T_OPERATOR_DIR=<path>/token2tile/operator` to use a source tree without installing it.

## Quick start

Generation runs through a small session harness that loads the model once and generates a list of requests. Run
from the repository root:

```bash
# MiniMax-H3 text-to-video, 1.5% budget
python evaluation/session.py examples/h3_t2v.json

# dense FlashAttention-3 reference with the same prompt and seed
python evaluation/session.py examples/h3_t2v_dense.json

# fidelity of the Token2Tile video against the dense one
python evaluation/metrics.py pair \
    runs/h3_t2v_dense/lion_s0/video.mp4 runs/h3_t2v_t2t_1p5/lion_s0/video.mp4 metrics.json
```

Each request writes `video.mp4`, `perf.json` (the framework's timing; `total_duration_ms` is the request time), the
effective `config.json`, `cell.json`, `time.txt` and a `DONE` marker into its output directory. The harness prints one `CELL_DONE <name> <warm-up s>
<wall s> <request s>` line per request.

Other examples: `examples/wan_t2v.json`, `examples/wan_i2v.json`, `examples/h3_i2v.json` (set the image path first).

### Plan format

```json
{
 "arm": "h3_t2v_t2t_1p5",
 "config": "configs/h3/t2t_t2v_1p5.json",
 "cells": [
  {"name": "lion_s0", "prompt": "a lion is roaring in the wild", "seed": 0, "output": "runs/h3_t2v_t2t_1p5/lion_s0"}
 ]
}
```

| Field | Meaning |
|---|---|
| `arm` | Label of the run, recorded in `cell.json`. |
| `config` | A generation config from `configs/`. |
| `cells[].name`, `prompt`, `seed`, `output` | One request and its output directory. A finished cell (`DONE` file) is skipped on rerun. |
| `cells[].request_overrides` | Per-request fields. Wan image-to-video: `{"image_path": ...}`. H3 image-to-video: `{"task": "fl2va", "conditions": [{"type": "image", "uri": ..., "role": "keyframe", "frame_index": 0}]}`. |
| `warmup` | Before each timed request the harness runs a short untimed copy of it (`warmup_steps` denoising steps) so that kernel compilation and buffer allocation fall outside the timing. `"none"` disables this except for cells marked `"burnin": true`. |

For timing, compare a Token2Tile run with a dense run of the same prompts on the same node.

## Configs

| Config | Model | Setting |
|---|---|---|
| `configs/h3/dense.json` | MiniMax-H3 | dense FlashAttention-3 |
| `configs/h3/t2t_t2v_1p5.json` | MiniMax-H3 text-to-video | 1.5% budget |
| `configs/h3/t2t_i2v_1p25.json` | MiniMax-H3 image-to-video | 1.25% budget |
| `configs/h3/t2t_5.json` | MiniMax-H3, both tasks | 5% budget |
| `configs/wan/{t2v,i2v}_dense.json` | Wan2.1-14B | dense FlashAttention-3 |
| `configs/wan/{t2v,i2v}_t2t_2p5.json` | Wan2.1-14B | 2.5% budget |
| `configs/wan/{t2v,i2v}_t2t_5.json` | Wan2.1-14B | 5% budget |

All use 50 sampling steps (MiniMax-H3 evaluates the denoiser 49 times for its 50-point schedule) and 8 GPUs with
Ulysses sequence parallelism; the first 12 steps run dense attention and
the structure is rebuilt every 4 steps. H3 generates 10-second 1344x768 video with audio, Wan 81 frames at 1280x720.
The budget is the fraction of key tokens each query selects; after unions the executed share of query-key pairs is
larger. [`docs/configuration.md`](docs/configuration.md) describes every option, how to change the budget, and where the shipped
settings come from.

## Using the operator directly

```python
import sys, token2tile
sys.path.insert(0, token2tile.operator_dir())
from deploy_step import MaskedStepDeploy

# q, k, v: [H, N, 128] fp16 contiguous CUDA tensors of one attention layer (H heads, N tokens)
op = MaskedStepDeploy(H, N, CQ=N // 128, s_frac=0.025, mask_refresh=4)
state = op.init_state(q, k)                   # projections and initial centroids, once per request and layer

op.set_cfg_call(parity=0, key=layer, step=t)  # CFG branch, layer and denoising step of the next call
out = op.step(q, k, v, state)                 # [H, N, 128] fp16, softmax(q k^T / sqrt(128)) v approximated
```

`set_cfg_call` drives structure reuse: a call rebuilds clusters and selections when `mask_refresh` steps have passed
for its layer and reuses them otherwise. Call `op.reset_cfg_reuse()` between requests. The output buffer is reused
by the next call. See [`token2tile/operator/README.md`](token2tile/operator/README.md) for the stages and kernels.

## Repository layout

| Path | Content |
|---|---|
| `token2tile/operator/` | The operator (`deploy_step.py`), Triton helpers, and the CUDA kernels in `kernels/`: `kmeans_maintain` (clustering), `select_union` (per-query selection and union), `tile_attn` (tile attention, residual, merge). |
| `integrations/sglang/` | The `t2t_attn` attention backend for SGLang-Diffusion and the patch that registers it. See [`integrations/sglang/README.md`](integrations/sglang/README.md). |
| `configs/` | Generation configs for MiniMax-H3 and Wan2.1-14B, dense and Token2Tile. |
| `evaluation/` | `session.py` (generation with per-request timing) and `metrics.py` (PSNR / SSIM / LPIPS against the dense video). |
| `examples/` | Example plans for `evaluation/session.py`. |
| `benchmarks/sm120_lp/` | Self-contained SM120 low-precision Dual-Gate benchmark (`bench_sm120_lp.py`) and 8-GPU PCIe `Quantize-Before-All2All` CUDA kernels (`qba_fp8_ext.cu`, `qba_nvfp4_ext.cu`). |
| `docs/` | Configuration reference and SM120 FP8 / NVFP4 performance & accuracy report (`docs/sm120_low_precision.md`). |

## Limitations

- Hopper (`SM90a`) and Blackwell (`SM120a`) GPUs; head dimension 128; non-causal attention; batch size 1 per rank.
- The cluster-score buffer grows with N x 2048 per head, so memory per rank is higher than dense attention.

## Citation

```bibtex
@article{wu2026token2tile,
  title  = {Token2Tile: Token-Wise Sparse Attention with Tile Execution through a Low-Rank Space for Video DiTs},
  author = {Wu, Xuecheng and Feng, Aichen and Chen, Jinyan and Zhao, Qingjie and Lai, Julien},
  journal = {arXiv preprint arXiv:2611.17930},
  year   = {2026}
}
```
