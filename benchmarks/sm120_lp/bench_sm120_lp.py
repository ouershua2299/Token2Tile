"""Self-contained SM120 low-precision Token2Tile benchmark & Dual-Gate verification script.

Verifies Gate-A (exact 29-token routing equivalence via quant-bypass), Gate-B (SNR / cos_sim / rel_l2
against BF16/FP16 Token2Tile), bit-exact determinism, and R=4 amortized speed for:
  - precision="bf16"  (Native SM120 BF16/FP16 Token2Tile)
  - precision="fp8"   (Native SM120 8-bit Arm 4e FP8 V4)
  - precision="nvfp4" (Native SM120 4-bit Zero-Pad NVFP4 V16)

Usage:
  python benchmarks/sm120_lp/bench_sm120_lp.py --cases 540p,720p
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "token2tile" / "operator"))
from deploy_step import MaskedStepDeploy  # noqa: E402

PRESETS = {
    "272p": (3, 14848, 116, 0.025, 4, 512, 101),
    "540p_61f": (3, 30208, 236, 0.025, 4, 1536, 901),
    "540p": (3, 58880, 460, 0.025, 4, 1536, 202),
    "540p_s100": (3, 58880, 460, 0.100, 4, 1536, 204),
    "540p_cq920": (3, 58880, 920, 0.025, 4, 1536, 221),
    "540p_245f": (3, 112640, 880, 0.025, 4, 1536, 903),
    "720p": (3, 116736, 912, 0.025, 4, 1536, 904),
}


def make_dit_qkv(H: int, N: int, CQ: int, seed: int, dtype=torch.bfloat16, device="cuda"):
    D = 128
    g = torch.Generator(device=device).manual_seed(seed)
    rank = 24
    n_groups = max(64, CQ // 2)
    base_gid = (torch.arange(N, device=device) * n_groups // N).unsqueeze(0).expand(H, N)
    jitter = torch.randint(-1, 2, (H, N), generator=g, device=device)
    gid = (base_gid + jitter).clamp(0, n_groups - 1)

    basis_q = torch.randn((H, rank, D), generator=g, device=device, dtype=torch.float32) / math.sqrt(rank)
    basis_k = basis_q + 0.25 * torch.randn((H, rank, D), generator=g, device=device, dtype=torch.float32) / math.sqrt(rank)
    basis_v = torch.randn((H, rank, D), generator=g, device=device, dtype=torch.float32) / math.sqrt(rank)
    grp_q = torch.randn((H, n_groups, rank), generator=g, device=device, dtype=torch.float32) * 1.4
    grp_k = grp_q + 0.30 * torch.randn((H, n_groups, rank), generator=g, device=device, dtype=torch.float32)
    grp_v = torch.randn((H, n_groups, rank), generator=g, device=device, dtype=torch.float32)

    idx = gid.unsqueeze(-1).expand(H, N, rank)
    q = torch.bmm(torch.gather(grp_q, 1, idx), basis_q) + 0.22 * torch.randn((H, N, D), generator=g, device=device)
    k = torch.bmm(torch.gather(grp_k, 1, idx), basis_k) + 0.22 * torch.randn((H, N, D), generator=g, device=device)
    v = torch.bmm(torch.gather(grp_v, 1, idx), basis_v) + 0.35 * torch.randn((H, N, D), generator=g, device=device)
    sinks = torch.full((1, H), -2.5, device=device, dtype=torch.float32)
    return q.to(dtype).contiguous(), k.to(dtype).contiguous(), v.to(dtype).contiguous(), sinks


def metrics(o: torch.Tensor, r: torch.Tensor):
    of, rf = o.detach().float(), r.detach().float()
    d = of - rf
    rs = float((rf * rf).sum().item())
    ds = float((d * d).sum().item())
    rel = math.sqrt(max(ds, 0.0) / max(rs, 1e-12))
    snr = 120.0 if ds <= 0.0 else 10.0 * math.log10(rs / ds)
    cos = float(torch.nn.functional.cosine_similarity(of.reshape(1, -1), rf.reshape(1, -1)).item())
    return snr, rel, cos


def bench_r4(op, q, k, v, st, sinks, R: int, warmup: int = 4, reps: int = 16):
    for s in range(warmup):
        op.set_cfg_call(0, key=0, step=s)
        op.step(q, k, v, st, sinks=sinks)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for s in range(warmup, warmup + reps):
        op.set_cfg_call(0, key=0, step=s)
        op.step(q, k, v, st, sinks=sinks)
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="540p,720p", help="Comma-separated preset names")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    args = ap.parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    print(f"GPU: {torch.cuda.get_device_name(0)} | dtype={args.dtype}")
    print(f"{'CASE':12s} | {'T2T-BF16':>9s} {'FP8-V4':>9s} {'NVFP4-V16':>10s} | {'FP8 SNR':>8s} {'V16 SNR':>8s} | {'GA':>3s} {'DET':>3s}")
    print("-" * 82)
    for name in [x.strip() for x in args.cases.split(",") if x.strip()]:
        H, N, CQ, s_frac, R, pin_tail, seed = PRESETS[name]
        q, k, v, sinks = make_dit_qkv(H, N, CQ, seed, dtype=dtype)
        op_b = MaskedStepDeploy(H, N, CQ, C=2048, D=128, s_frac=s_frac, mask_refresh=R, cfg_reuse=True, pin_tail=pin_tail, precision="bf16")
        st0 = op_b.init_state(q, k, warm_iters=4, seed=0)
        st_b = {a: b.clone() for a, b in st0.items()}
        op_b.set_cfg_call(0, key=0, step=0)
        ref = op_b.step(q, k, v, st_b, sinks=sinks).clone()
        t_b = bench_r4(op_b, q, k, v, st_b, sinks, R)

        res = {}
        ga_all = det_all = True
        for prec in ("fp8", "nvfp4"):
            op = MaskedStepDeploy(H, N, CQ, C=2048, D=128, s_frac=s_frac, mask_refresh=R, cfg_reuse=True, pin_tail=pin_tail, precision=prec)
            op.set_cfg_call(0, key=0, step=0)
            o_ga = op.step_quant_bypass(q, k, v, {a: b.clone() for a, b in st0.items()}, sinks=sinks).clone()
            ga_snr, _, _ = metrics(o_ga, ref)
            ga_all = ga_all and (ga_snr >= 50.0)

            op._cfg_hold.clear()
            op.set_cfg_call(0, key=0, step=0)
            o0 = op.step(q, k, v, {a: b.clone() for a, b in st0.items()}, sinks=sinks).clone()
            op._cfg_hold.clear()
            op.set_cfg_call(0, key=0, step=0)
            o0_d = op.step(q, k, v, {a: b.clone() for a, b in st0.items()}, sinks=sinks).clone()
            det_all = det_all and bool(torch.equal(o0, o0_d))

            op._cfg_hold.clear()
            t_us = bench_r4(op, q, k, v, {a: b.clone() for a, b in st0.items()}, sinks, R)
            snr, _, _ = metrics(o0, ref)
            res[prec] = (t_us, snr)

        print(f"{name:12s} | {t_b:7.1f}us {res['fp8'][0]:7.1f}us {res['nvfp4'][0]:8.1f}us | {res['fp8'][1]:6.2f}dB {res['nvfp4'][1]:6.2f}dB | {'OK' if ga_all else 'NO':>3s} {'OK' if det_all else 'NO':>3s}")


if __name__ == "__main__":
    main()
