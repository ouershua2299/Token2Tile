"""Token2Tile attention operator: one sparse attention call of one layer.

`MaskedStepDeploy.step(q, k, v, state)` runs, for q, k, v of shape [H, N, 128] (fp16):

  1. projection        Q -> Q Uq, K -> K Uk into the rank-r space              cuBLAS bmm
  2. clustering        one warm-started k-means update of the key clusters
                       (C_K = 2048) and two of the query clusters (C_Q),
                       with the per-cluster value sums                         kernels/kmeans_maintain
  3. scoring           every query against every key centroid                  cuBLAS bmm
  4. selection         per query, the shortest prefix of whole key clusters
                       that meets the token budget; the selections of one
                       query cluster are united into a packed bitmap           kernels/select_union
  5. attention         exact attention of every query cluster over its union,
                       the per-query centroid residual for the other
                       clusters, and the merge under one softmax               kernels/tile_attn

The output is in the original row order. Steps 2-4 produce the *structure* of a
call (labels, permutations, cluster sizes, centroids, union). With
`mask_refresh=R` the structure is rebuilt every R annotated steps and reused in
between; a reuse call still projects its own queries, recomputes the value sums
from its own values and runs step 5 on its own Q, K, V. `set_cfg_call` annotates
the next call with (branch, layer, step); the unconditional branch of a step
reuses the structure of the conditional one.

Two CUDA streams are used: the selection bitmap is finalised on a side stream
while keys are gathered on the main stream. The caller's stream is ordered after
both before `step` returns; there is no host synchronisation.

Fixed by the kernels: head dimension 128, C_K = 2048, non-causal attention, SM90.
"""
import hashlib
import math
import os
import sys

import torch

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
from fast_assign import fast_assign                       # noqa: E402
from fast_permute import fast_gather                      # noqa: E402
from fused_update_vstats import fused_update_vstats       # noqa: E402

_KERNELS = os.path.join(CODE, "kernels")
_TAG = hashlib.sha256(CODE.encode()).hexdigest()[:8]


def _arch_gencode():
    if torch.cuda.is_available():
        maj, min_ = torch.cuda.get_device_capability()
        if maj == 12:
            return f"-gencode=arch=compute_{maj}{min_}a,code=sm_{maj}{min_}a"
        if maj == 10:
            return f"-gencode=arch=compute_{maj}{min_}a,code=sm_{maj}{min_}a"
        if maj == 9:
            return "-gencode=arch=compute_90a,code=sm_90a"
        return f"-gencode=arch=compute_{maj}{min_},code=sm_{maj}{min_}"
    return "-gencode=arch=compute_120a,code=sm_120a"


_CUDA_FLAGS = ["-O3", "--use_fast_math", "-std=c++17", "-lineinfo",
               "--expt-relaxed-constexpr", _arch_gencode()]


def _load(name, sources, extra_flags=(), verbose=False):
    from torch.utils.cpp_extension import load
    src = os.path.join(_KERNELS, name, "src")
    return load(name=f"t2t_{_TAG}_{name}",
                sources=[os.path.join(src, s) for s in sources],
                extra_cuda_cflags=_CUDA_FLAGS + list(extra_flags),
                extra_ldflags=["-lcuda"], verbose=verbose)


def load_select_union_ext(verbose=False):
    """Per-query selection and query-cluster union.

    run_packed(gl, counts, qperm, tile_sizes, ns, partial, unip, rowcnt, off)
    writes the union as LSB-first packed words unip [H, CQ, C/32] and the
    number of selected keys per query rowcnt [H, N]. run_split_packed first
    splits large query clusters into sub-tiles of at most split_cap rows and
    ORs their unions back, which gives the same bitmap."""
    return _load("select_union", ["main.cpp", "kernel.cu"], verbose=verbose)


def load_tile_attn_ext(verbose=False):
    """Exact attention over the unions, per-query residual, merge.

    run(q, kp, vp, q_cluster_size i32 [H,CQ], k_cluster_size i32 [H,C],
    union_bits u8 [H,CQ,C/8], QU f16 [H,N,32], cks f16 [H,C,32] (scale
    folded in), sumv f16 [H,C,128] (divided by lam_s), lam_s f32 [H],
    qlab i32 [H,N], qperm i32 [H,N] (sorted position -> original row),
    tailw 0-dim f32, out f16 [H,N,128]). q is in the original order, kp/vp
    are grouped by key cluster, out is in the original order. run_planned
    additionally takes a task workspace owned by the structure snapshot and
    a rebuild flag, so reuse calls skip task planning."""
    return _load("tile_attn", ["main.cpp", "kernel.cu"], verbose=verbose)


def load_kmm_ext(verbose=False):
    """Warm-started k-means maintenance for queries and keys in one call.

    run(QU, KU, V, cq0, ck0 -> qlab, cq2, klab, ck2, qcounts, qperm, kcounts,
    kperm, V_sorted, sumv, lam_s; pin_tail). Queries take two assignment
    passes, keys one; empty clusters keep their centroid; ties go to the
    lowest cluster index. sumv holds the value sum of every key cluster
    divided by the per-head lam_s = max(1, max|sum| / 32768) so that it fits
    fp16. pin_tail reserves the last key cluster for that many trailing keys.
    run_vstats_gather(V, kperm, counts -> V_sorted, sumv, lam_s) recomputes
    only the value statistics for a reuse call. Deterministic."""
    return _load("kmeans_maintain", ["main.cpp", "kernels.cu"],
                 extra_flags=["-DANGR=4", "-DAMINB=3", "-DAW_NTILE=256"],
                 verbose=verbose)


# ---------------------------------------------------------------------------
# low-rank space
# ---------------------------------------------------------------------------

def _eigh_robust(M):
    """cuSOLVER occasionally fails to converge on these small fp64 matrices;
    fall back to LAPACK on the CPU."""
    try:
        return torch.linalg.eigh(M)
    except torch._C._LinAlgError:
        e, V = torch.linalg.eigh(M.cpu())
        return e.to(M.device), V.to(M.device)


def _svd_robust(M):
    try:
        return torch.linalg.svd(M)
    except torch._C._LinAlgError:
        U, S, Vh = torch.linalg.svd(M.cpu())
        return U.to(M.device), S.to(M.device), Vh.to(M.device)


def online_u(qf, kf, r=32):
    """Matched rank-r projections Uq, Uk [H, D, r] (fp32) that minimise
    ||Q K^T - (Q Uq)(K Uk)^T||_F: with the second moments Mq, Mk and the SVD
    Mq^(1/2) Mk^(1/2) = U S V^T, Uq = Mq^(-1/2) U_r S_r^(1/2) and
    Uk = Mk^(-1/2) V_r S_r^(1/2)."""
    for name, t in (("q", qf), ("k", kf)):
        bad = ~torch.isfinite(t)
        if bool(bad.any()):
            raise RuntimeError(
                f"online_u: non-finite {name} input; per-head counts "
                f"{bad.sum(dim=(1, 2)).tolist()}, shape {tuple(t.shape)}")
    Uqs, Uks = [], []
    for h in range(qf.shape[0]):
        q, k = qf[h].double(), kf[h].double()
        Mq = (q.T @ q) / q.shape[0]
        Mk = (k.T @ k) / k.shape[0]
        eq, Vq = _eigh_robust(Mq)
        ek, Vk = _eigh_robust(Mk)
        eq = eq.clamp_min(1e-8); ek = ek.clamp_min(1e-8)
        Rq = Vq @ torch.diag(eq.sqrt()) @ Vq.T
        Rk = Vk @ torch.diag(ek.sqrt()) @ Vk.T
        Rqi = Vq @ torch.diag(eq.rsqrt()) @ Vq.T
        Rki = Vk @ torch.diag(ek.rsqrt()) @ Vk.T
        U, S, Vh = _svd_robust(Rq.T @ Rk)
        sr = S[:r].sqrt()
        Uqs.append((Rqi.T @ U[:, :r] * sr).float())
        Uks.append((Rki @ Vh[:r].T * sr).float())
    return torch.stack(Uqs), torch.stack(Uks)


class MaskedStepDeploy:
    """Persistent buffers and kernels for one (H, N, C_Q) attention shape.

    s_frac: per-query token budget as a fraction of N (`ns_t` holds the token
        count and may be overwritten between calls).
    mask_refresh: rebuild the structure every this many annotated steps.
    cfg_reuse: enable structure reuse across CFG branches even when
        mask_refresh is 1.
    pin_tail: the last pin_tail keys form one reserved key cluster that every
        query executes exactly (H3 text and audio tokens).
    split_cap: bound on the rows one selection block processes; "auto" splits
        query clusters at the mean cluster size when the grid is shallow."""

    def __init__(self, H, N, CQ, *, C=2048, D=128, r=32, s_frac=0.05,
                 tailw=1.0, device="cuda", mask_refresh=1, cfg_reuse=False,
                 pin_tail=0, split_cap="auto", precision="bf16"):
        if C != 2048 or D != 128:
            raise ValueError("the kernels require C=2048 and D=128")
        self.H, self.N, self.CQ, self.C, self.D, self.r = H, N, CQ, C, D, r
        self.precision = str(precision).lower()
        if self.precision in ("nvfp4", "nvfp4_zp") and torch.cuda.is_available():
            if torch.cuda.get_device_capability(device)[0] < 10:
                raise RuntimeError("precision='nvfp4' requires Blackwell (SM100+/SM120a) GPU")
        self._mode_file = os.environ.get("T2T_QUANT_MODE_FILE", "").strip()
        self._mode_cache = (0.0, "")
        alloc_all = bool(self._mode_file)
        self.use_fp8 = (self.precision == "fp8") or alloc_all
        self.use_nvfp4 = (self.precision in ("nvfp4", "nvfp4_zp")) or alloc_all
        self.ns = max(1, int(s_frac * N))
        self.tailw = tailw
        self.dev = dev = torch.device(device)
        self.scale = 1.0 / math.sqrt(D)
        self.pin_tail = int(pin_tail)
        self.ext = load_select_union_ext()
        self.tile_attn_ext = load_tile_attn_ext()
        self.kmm_ext = load_kmm_ext()
        if split_cap == "auto":
            # Splitting pays only when the selection grid is shallow (few
            # waves of blocks), where the largest query cluster dominates.
            sms = torch.cuda.get_device_properties(device).multi_processor_count
            waves = (H * CQ) / (8.0 * sms)
            split_cap = min(80, (N + CQ - 1) // CQ) if waves < 6 else 0
        self.split_cap = int(split_cap) if split_cap else 0

        f16, f32, i32 = torch.float16, torch.float32, torch.int32
        # persistent buffers, allocated once
        self.QU = torch.empty(H, N, r, device=dev, dtype=f16)
        self.KU = torch.empty(H, N, r, device=dev, dtype=f16)
        self._QU_bf16 = torch.empty(H, N, r, device=dev, dtype=torch.bfloat16)
        self._KU_bf16 = torch.empty(H, N, r, device=dev, dtype=torch.bfloat16)
        self.fused_select = (os.environ.get("T2T_FUSED_SELECT", "1") != "0")
        self.gl = None if self.fused_select else torch.empty(H, N, C, device=dev, dtype=f16)
        self.klab = torch.empty(H, N, device=dev, dtype=i32)
        self.qlab = torch.empty(H, N, device=dev, dtype=i32)
        self.rowcnt = torch.empty(H, N, device=dev, dtype=i32)
        self.kp = torch.empty(H, N, D, device=dev, dtype=f16)
        self.vp = torch.empty(H, N, D, device=dev, dtype=f16)
        self.kp_fp8 = torch.empty(H, N, D, device=dev, dtype=torch.uint8) if self.use_fp8 else None
        self.vp_fp8 = torch.empty(H, N, D, device=dev, dtype=torch.uint8) if self.use_fp8 else None
        self.k_scale = torch.empty(H, N, 2, device=dev, dtype=f32) if self.use_fp8 else None
        self.mu_k = torch.empty(H, D, device=dev, dtype=f32) if (self.use_fp8 or self.use_nvfp4) else None
        self.v_res_scale_ch = torch.empty(H, D, device=dev, dtype=f32) if self.use_fp8 else None
        self.v_mean_scaled = torch.empty(H, C, D, device=dev, dtype=torch.bfloat16) if self.use_fp8 else None
        self.v_amax_ch = torch.empty(H, D, device=dev, dtype=f32) if self.use_fp8 else None
        self.sumv_fp8 = torch.empty(H, C, D, device=dev, dtype=torch.uint8) if (self.use_fp8 or self.use_nvfp4) else None
        self.sumv_scale_ch = torch.empty(H, D, device=dev, dtype=f32) if (self.use_fp8 or self.use_nvfp4) else None
        # Zero-Padding Full 4/4 NVFP4 buffers (compact 0% pad: 64B K + 8B SFK + 64B V + 4B sv_rel!)
        self.mu_v = torch.empty(H, D, device=dev, dtype=f32) if self.use_nvfp4 else None
        self.v_cv = torch.empty(H, D, device=dev, dtype=f32) if self.use_nvfp4 else None
        self.gs_k = torch.empty(H, device=dev, dtype=f32) if self.use_nvfp4 else None
        self.kp_nv4 = torch.empty(H, N, D // 2, device=dev, dtype=torch.uint8) if self.use_nvfp4 else None
        self.sf_k = torch.empty(H, N, D // 16, device=dev, dtype=torch.uint8) if self.use_nvfp4 else None
        self.vp_nv4 = torch.empty(H, N, D, device=dev, dtype=torch.uint8) if self.use_nvfp4 else None
        self.sv_rel = torch.empty(H, D, device=dev, dtype=f32) if self.use_nvfp4 else None
        self.tile_attn_out = torch.empty(H, N, D, device=dev, dtype=f16)
        self._attn_out_buf = torch.empty(H, N, D, device=dev, dtype=f16)
        self._attn_lse_buf = torch.empty(H, N, device=dev, dtype=f32)
        qt = 64
        split_mult = 4 if (H * N <= 65536) else 1
        max_tasks = split_mult * H * (CQ + (N + qt - 1) // qt + 1)
        task_offset = (H * (C + 1) + 4 + 3) & ~3
        self._tile_attn_plan_ints = task_offset + 8 * max_tasks + H * CQ
        self._tile_attn_plan_ws = torch.empty(self._tile_attn_plan_ints, device=dev, dtype=i32)
        self.tailw_t = torch.tensor(float(tailw), device=dev, dtype=f32)
        self._kmm_cq2 = torch.empty(H, CQ, r, device=dev, dtype=f16)
        self._kmm_ck2 = torch.empty(H, C, r, device=dev, dtype=f32)
        self._kmm_kcounts = torch.empty(H, C, device=dev, dtype=i32)
        self._kmm_sumv = torch.empty(H, C, D, device=dev, dtype=f16)
        self._kmm_sumv_bf16 = torch.empty(H, C, D, device=dev, dtype=torch.bfloat16)
        self._kmm_lam = torch.empty(H, device=dev, dtype=f32)
        self.ns_t = torch.tensor(self.ns, device=dev, dtype=i32)

        # Structure reuse. A full call (branch 0 and snapshot age >=
        # mask_refresh) rebuilds the structure and stores it per key (layer);
        # every other annotated call reuses the stored snapshot. Calls that
        # are not annotated through set_cfg_call are always full.
        self.cfg_reuse = bool(cfg_reuse)
        self.mask_refresh = max(1, int(mask_refresh))
        self._cfg_on = self.cfg_reuse or self.mask_refresh > 1
        self._cfg_hold = {}          # key (layer) -> structure snapshot
        self._cfg_parity = None      # annotation of the next call
        self._cfg_key = 0
        self._cfg_step = 0
        self._cfg_snap_q = None      # query half of the snapshot in flight

        selector_tiles = CQ
        if self.split_cap:
            cap = self.split_cap
            # worst case: every cluster has one partial sub-tile plus full ones
            selector_tiles = CQ + (N + cap - 1) // cap
            self._tsv = torch.empty(H, selector_tiles, device=dev, dtype=i32)
            self._qoff_v = torch.empty(H, selector_tiles, device=dev, dtype=i32)
            self.vbase32 = torch.empty(H, CQ, device=dev, dtype=i32)
            self.nsplit32 = torch.empty(H, CQ, device=dev, dtype=i32)
        self._selector_partial = torch.empty(
            H, selector_tiles, 6 * 128, device=dev, dtype=torch.int16)
        self._selector_off = torch.empty(H, CQ, device=dev, dtype=i32)

        self.s_main = torch.cuda.Stream(device=dev)
        self.s_side = torch.cuda.Stream(device=dev)
        self.evt_qu = torch.cuda.Event()
        self.evt_qlab = torch.cuda.Event()
        self.evt_uni = torch.cuda.Event()
        self.evt_unip = torch.cuda.Event()
        self.evt_kmm = torch.cuda.Event()
        self.evt_gather = torch.cuda.Event()
        self.evt_tail_ready = torch.cuda.Event()

    # -- state init ---------------------------------------------------------
    def init_state(self, q, k, *, warm_iters=4, seed=0):
        """Projections and initial centroids of one layer. The projections are
        kept for the whole request; the centroids warm-start every rebuild."""
        N, r = self.N, self.r
        q16 = q.to(torch.float16).contiguous() if q.dtype != torch.float16 else q
        k16 = k.to(torch.float16).contiguous() if k.dtype != torch.float16 else k
        Uq, Uk = online_u(q16.float(), k16.float(), r)
        Uq = Uq.to(torch.float16).contiguous()
        Uk = Uk.to(torch.float16).contiguous()
        KU = torch.bmm(k16, Uk).contiguous()
        QU = torch.bmm(q16, Uq).contiguous()
        g = torch.Generator(device="cpu").manual_seed(seed)
        ck = KU[:, torch.randperm(N, generator=g)[: self.C].sort().values,
                :].contiguous()
        cq = QU[:, torch.randperm(N, generator=g)[: self.CQ].sort().values,
                :].contiguous()
        for _ in range(warm_iters):
            lab = fast_assign(KU, ck)
            ck, _, _ = fused_update_vstats(KU, lab, ck, None)
            lab = fast_assign(QU, cq)
            cq, _, _ = fused_update_vstats(QU, lab, cq, None)
        torch.cuda.synchronize()
        return {"Uq": Uq, "Uk": Uk,
                "Uq_bf16": Uq.to(torch.bfloat16).contiguous(),
                "UqT_bf16": Uq.transpose(1, 2).to(torch.bfloat16).contiguous(),
                "Uk_bf16": Uk.to(torch.bfloat16).contiguous(),
                "ck": ck.contiguous(),
                "cq": cq.contiguous()}

    def set_cfg_call(self, parity, key=0, step=0):
        """Annotate the next step() call (drives reuse across steps and CFG branches).

        parity: CFG branch within the denoising step (0 = the branch allowed
        to rebuild). key: snapshot slot, one per layer. step: denoising step.
        A branch-0 call rebuilds when step - snapshot_step >= mask_refresh,
        so the first sparse call of a layer is always full."""
        self._cfg_parity = int(parity)
        self._cfg_key = key
        self._cfg_step = int(step)

    def reset_cfg_reuse(self):
        """Drop all snapshots and any pending annotation (between requests)."""
        self._cfg_hold.clear()
        self._cfg_parity = None
        self._cfg_snap_q = None

    def step_quant_bypass(self, q, k, v, state, sinks=None):
        """Live Gate-A verification: run identical routing with quantization bypassed."""
        prev_prec = self.precision
        prev_fp8 = self.use_fp8
        prev_nv4 = self.use_nvfp4
        self.precision = "bf16"
        self.use_fp8 = False
        self.use_nvfp4 = False
        try:
            return self.step(q, k, v, state, sinks=sinks)
        finally:
            self.precision = prev_prec
            self.use_fp8 = prev_fp8
            self.use_nvfp4 = prev_nv4

    # -- the attention call --------------------------------------------------
    def step(self, q, k, v, state, sinks=None):
        """q, k, v: [H,N,128] f16 or bf16 contiguous, original row order.
        state: dict(Uq, Uk, ck, cq) f16; ck/cq are replaced by the centroids
        that warm-start the next call. sinks: optional [1,H] or [H] fp32.
        Returns out [H,N,128] in q.dtype (zero BF16<->FP16 copy on q/k/v/out)."""
        is_bf16 = (q.dtype == torch.bfloat16)
        vp_fp16 = (os.environ.get("T2T_ATTN_MODE") == "ws3cta" or os.environ.get("T2T_VP_FP16") == "1")
        want_vp_dtype = torch.float16 if vp_fp16 else q.dtype
        if self.kp.dtype != q.dtype:
            self.kp = torch.empty_like(q)
            self.tile_attn_out = torch.empty_like(q)
            self._attn_out_buf = torch.empty_like(q)
        if self.vp.dtype != want_vp_dtype:
            self.vp = torch.empty(q.shape, device=q.device, dtype=want_vp_dtype)
        sinks_f32 = None
        if sinks is not None:
            sinks_f32 = sinks if (sinks.dtype == torch.float32 and sinks.is_contiguous()) else sinks.to(torch.float32).contiguous()
        # Inputs and state may still be produced on the caller's stream.
        caller_stream = torch.cuda.current_stream(q.device)
        if caller_stream != self.s_main:
            self.s_main.wait_stream(caller_stream)
        if caller_stream != self.s_side:
            self.s_side.wait_stream(caller_stream)
        H, N, C, CQ = self.H, self.N, self.C, self.CQ
        s0, s1 = self.s_main, self.s_side
        # snap != None -> reuse call
        snap = None
        held = None
        cfg_parity = self._cfg_parity
        self._cfg_parity = None      # an unannotated call never consumes a stale annotation
        if self._cfg_on and cfg_parity is not None:
            held = self._cfg_hold.get(self._cfg_key)
            age = None if held is None else self._cfg_step - held["step"]
            # age < 0: the step counter was reset (new request) -> full call
            refresh_due = (age is None or age < 0
                           or age >= self.mask_refresh)
            if held is not None and age >= 0 \
                    and not (cfg_parity == 0 and refresh_due):
                snap = held
        # A rebuild overwrites the tensors owned by the snapshot it replaces;
        # the first rebuild of a key allocates them.
        recycle_snapshot = held is not None and snap is None
        qlab_work = held["qlab"] if recycle_snapshot else self.qlab
        klab_work = held["klab"] if recycle_snapshot else self.klab
        tile_attn_plan = snap["tile_attn_plan"] if snap is not None else None
        selector_unip = None

        # Resolve live precision mode (supports dynamic T2T_QUANT_MODE_FILE + TAPS!)
        live_mode = self.precision
        if self._mode_file:
            try:
                st_m = os.stat(self._mode_file).st_mtime
                if st_m != self._mode_cache[0]:
                    self._mode_cache = (st_m, open(self._mode_file).read().strip().lower())
                if self._mode_cache[1]:
                    live_mode = self._mode_cache[1]
            except OSError:
                pass
        use_taps = live_mode.endswith("_taps")
        base_mode = live_mode[:-5] if use_taps else live_mode
        if use_taps:
            lyr = self._cfg_key[0] if isinstance(self._cfg_key, tuple) else -1
            stp = self._cfg_step
            if lyr == 0 or stp >= 45:
                base_mode = "bf16"

        use_fp8_active = (base_mode == "fp8") and (os.environ.get("T2T_ARM4E_BYPASS_QUANT", "0") != "1")
        use_nv4_active = (base_mode in ("nvfp4", "nvfp4_zp")) and (os.environ.get("T2T_NV4ZP_BYPASS_QUANT", "0") != "1")
        if snap is not None and snap.get("_plan_mode") != base_mode:
            # Mode switched (e.g. TAPS step >= 45 or new arm); rebuild plan safely once!
            snap = None
        if snap is not None:
            # FAST REUSE PATH (ZERO prefix_kernel, FULL stream overlap!):
            #   s0: gather_v_permute_chunked -> evt_gather -> attn_kernel -> wait(evt_tail_ready) -> tail_mma
            #   s1: QU bmm+copy -> wait(evt_gather) -> gather_finalize + vred + vscale -> evt_tail_ready
            counts = snap["counts"]
            cbase = snap["cbase"]
            tile_sizes = snap["tile_sizes"]
            qperm = snap["qperm"]
            cks = snap["cks"]
            cks_tail = snap["cks_bf16"] if is_bf16 else cks
            qlab_cur = snap["qlab"]
            unip = snap["unip"]
            union_bits = unip.view(torch.uint8).reshape(H, CQ, C // 8)
            sumv = self._kmm_sumv_bf16 if is_bf16 else self._kmm_sumv
            lam_s = self._kmm_lam

            if use_nv4_active:
                _ft_env = os.environ.get("T2T_NV4ZP_FP8_TAIL")
                _ft_default = (not is_bf16) or not (self.N < 20000 or self.H >= 24)
                use_fp8_tail = ((_ft_env != "0") if _ft_env is not None else _ft_default) and (self.sumv_fp8 is not None)
                uqt_key = "UqT_bf16" if is_bf16 else "UqT_fp16"
                uqt_mat = snap.get(uqt_key)
                if uqt_mat is None:
                    uqt_mat = state.get(uqt_key)
                    if uqt_mat is None:
                        uqt_mat = state["Uq"].transpose(1, 2).to(q.dtype).contiguous()
                        state[uqt_key] = uqt_mat
                    snap[uqt_key] = uqt_mat
                with torch.cuda.stream(s0):
                    self.kmm_ext.run_quant_nvfp4_zp_sm120(
                        v, k, snap["kperm"], counts, cbase,
                        self.mu_k, self.mu_v, self.v_cv, self.gs_k,
                        self.kp_nv4, self.sf_k, self.vp_nv4, self.sv_rel,
                        self._kmm_sumv_bf16, lam_s, self.pin_tail,
                        self.sumv_fp8 if use_fp8_tail else None,
                        self.sumv_scale_ch if use_fp8_tail else None)
                    self.tile_attn_ext.run_planned_attn_nvfp4_zp(
                        q, self.mu_k, self.mu_v, self.v_cv, self.gs_k,
                        self.kp_nv4, self.sf_k, self.vp_nv4, self.sv_rel,
                        tile_sizes, counts, union_bits, qperm,
                        self._attn_out_buf, self._attn_lse_buf,
                        tile_attn_plan, False)
                    if use_fp8_tail:
                        self.tile_attn_ext.run_tail_merge_fp8(
                            self._attn_out_buf, self._attn_lse_buf,
                            self.QU, cks, self.sumv_fp8, self.sumv_scale_ch,
                            counts, union_bits, qlab_cur, qperm, self.tailw_t,
                            self.tile_attn_out, CQ, sinks_f32, q, uqt_mat)
                    elif is_bf16:
                        self.tile_attn_ext.run_tail_merge(
                            self._attn_out_buf, self._attn_lse_buf,
                            self._QU_bf16, cks_tail, self._kmm_sumv_bf16,
                            counts, union_bits, qlab_cur, qperm, lam_s, self.tailw_t,
                            self.tile_attn_out, CQ, sinks_f32, q, uqt_mat)
                    else:
                        torch.bmm(q, state["Uq"], out=self.QU)
                        self.tile_attn_ext.run_tail_merge(
                            self._attn_out_buf, self._attn_lse_buf,
                            self.QU, cks, self._kmm_sumv_bf16.to(torch.float16),
                            counts, union_bits, qlab_cur, qperm, lam_s, self.tailw_t,
                            self.tile_attn_out, CQ, sinks_f32)
                    out = self.tile_attn_out
            elif use_fp8_active:
                _ft_env = os.environ.get("T2T_ARM4E_FP8_TAIL")
                _ft_default = (not is_bf16) or not (self.N < 20000 or self.H >= 24)
                use_fp8_tail = ((_ft_env != "0") if _ft_env is not None else _ft_default) and (self.sumv_fp8 is not None)
                if use_fp8_tail:
                    # Single-Stream Zero-BMM Reuse: fuse QU = Q @ UqT into FP8 tail prologue!
                    uqt_key = "UqT_bf16" if is_bf16 else "UqT_fp16"
                    uqt_mat = snap.get(uqt_key)
                    if uqt_mat is None:
                        uqt_mat = state.get(uqt_key)
                        if uqt_mat is None:
                            uqt_mat = state["Uq"].transpose(1, 2).to(q.dtype).contiguous()
                            state[uqt_key] = uqt_mat
                        snap[uqt_key] = uqt_mat
                    with torch.cuda.stream(s0):
                        self.kmm_ext.run_quant_arm4e_sm120(
                            v, k, snap["kperm"], counts, cbase,
                            self.mu_k, self.kp_fp8, self.k_scale,
                            self.vp, self.vp_fp8, self.v_res_scale_ch,
                            self.v_mean_scaled, self._kmm_sumv_bf16, lam_s,
                            self.pin_tail,
                            self.kp if self.pin_tail > 0 else None,
                            self.sumv_fp8, self.sumv_scale_ch)
                        self.tile_attn_ext.run_planned_attn_arm4e(
                            q, self.mu_k, self.kp_fp8, self.k_scale,
                            self.vp_fp8, self.v_res_scale_ch, self.v_mean_scaled,
                            self.kp if self.pin_tail > 0 else None,
                            self.vp if self.pin_tail > 0 else None,
                            tile_sizes, counts, union_bits, qperm,
                            self._attn_out_buf, self._attn_lse_buf,
                            tile_attn_plan, False, self.pin_tail)
                        self.tile_attn_ext.run_tail_merge_fp8(
                            self._attn_out_buf, self._attn_lse_buf,
                            self.QU, cks, self.sumv_fp8, self.sumv_scale_ch,
                            counts, union_bits, qlab_cur, qperm, self.tailw_t,
                            self.tile_attn_out, CQ, sinks_f32,
                            q, uqt_mat)
                        out = self.tile_attn_out
                else:
                    # Single-Stream Zero-BMM Reuse: fuse QU = Q @ UqT into BF16 tail prologue!
                    uqt_mat = snap.get("UqT_bf16")
                    if uqt_mat is None:
                        uqt_mat = state.get("UqT_bf16")
                        if uqt_mat is None:
                            uqt_mat = state["Uq"].transpose(1, 2).to(torch.bfloat16).contiguous()
                            state["UqT_bf16"] = uqt_mat
                        snap["UqT_bf16"] = uqt_mat
                    with torch.cuda.stream(s0):
                        self.kmm_ext.run_quant_arm4e_sm120(
                            v, k, snap["kperm"], counts, cbase,
                            self.mu_k, self.kp_fp8, self.k_scale,
                            self.vp, self.vp_fp8, self.v_res_scale_ch,
                            self.v_mean_scaled, self._kmm_sumv_bf16, lam_s,
                            self.pin_tail,
                            self.kp if self.pin_tail > 0 else None,
                            None, None)
                        self.tile_attn_ext.run_planned_attn_arm4e(
                            q, self.mu_k, self.kp_fp8, self.k_scale,
                            self.vp_fp8, self.v_res_scale_ch, self.v_mean_scaled,
                            self.kp if self.pin_tail > 0 else None,
                            self.vp if self.pin_tail > 0 else None,
                            tile_sizes, counts, union_bits, qperm,
                            self._attn_out_buf, self._attn_lse_buf,
                            tile_attn_plan, False, self.pin_tail)
                        if is_bf16:
                            self.tile_attn_ext.run_tail_merge(
                                self._attn_out_buf, self._attn_lse_buf,
                                self._QU_bf16, cks_tail, self._kmm_sumv_bf16,
                                counts, union_bits, qlab_cur, qperm, lam_s, self.tailw_t,
                                self.tile_attn_out, CQ, sinks_f32, q, uqt_mat)
                        else:
                            torch.bmm(q, state["Uq"], out=self.QU)
                            self.tile_attn_ext.run_tail_merge(
                                self._attn_out_buf, self._attn_lse_buf,
                                self.QU, cks, self._kmm_sumv_bf16.to(torch.float16),
                                counts, union_bits, qlab_cur, qperm, lam_s, self.tailw_t,
                                self.tile_attn_out, CQ, sinks_f32)
                        out = self.tile_attn_out
            elif not use_fp8_active and not use_nv4_active:
                if is_bf16:
                    # Wave-4 Single-Stream Zero-BMM Reuse: fuse QU = (Q @ UqT^T)*LOG2E into tail_mma prologue!
                    # Deletes torch.bmm(q, Uq) (44 us) + cross-stream gap (16 us) + 22.6 MB QU HBM traffic!
                    uqt_mat = snap.get("UqT_bf16")
                    if uqt_mat is None:
                        uqt_mat = state.get("UqT_bf16")
                        if uqt_mat is None:
                            uqt_mat = state["Uq"].transpose(1, 2).to(torch.bfloat16).contiguous()
                            state["UqT_bf16"] = uqt_mat
                        snap["UqT_bf16"] = uqt_mat
                    with torch.cuda.stream(s0):
                        self.kmm_ext.run_vstats_gather_phase1(
                            v, snap["kperm"], counts, cbase, self.vp, k, self.kp, sumv)
                        self.kmm_ext.run_vstats_gather_phase2(counts, cbase, sumv, lam_s, N)
                        self.tile_attn_ext.run_planned_attn(
                            q, self.kp, self.vp, tile_sizes, counts, union_bits, qperm,
                            self._attn_out_buf, self._attn_lse_buf, tile_attn_plan, False)
                        self.tile_attn_ext.run_tail_merge(
                            self._attn_out_buf, self._attn_lse_buf,
                            self._QU_bf16, cks_tail, sumv,
                            counts, union_bits, qlab_cur, qperm, lam_s, self.tailw_t,
                            self.tile_attn_out, CQ, sinks_f32, q, uqt_mat)
                        out = self.tile_attn_out
                else:
                    with torch.cuda.stream(s1):
                        torch.bmm(q, snap["Uq"], out=self.QU)
                        self.evt_tail_ready.record(s1)
                    with torch.cuda.stream(s0):
                        self.kmm_ext.run_vstats_gather_phase1(
                            v, snap["kperm"], counts, cbase, self.vp, k, self.kp, None)
                        self.kmm_ext.run_vstats_gather_phase2(counts, cbase, sumv, lam_s, N)
                        s0.wait_event(self.evt_tail_ready)
                        self.tile_attn_ext.run_planned_attn(
                            q, self.kp, self.vp, tile_sizes, counts, union_bits, qperm,
                            self._attn_out_buf, self._attn_lse_buf, tile_attn_plan, False)
                        self.tile_attn_ext.run_tail_merge(
                            self._attn_out_buf, self._attn_lse_buf,
                            self.QU, cks_tail, sumv,
                            counts, union_bits, qlab_cur, qperm, lam_s, self.tailw_t,
                            self.tile_attn_out, CQ, sinks_f32)
                        out = self.tile_attn_out
            else:
                # Shallow-grid / FP8 path (272p uses IS_SPLIT -> no PDL across splitkv_merge):
                # keep full QU + gather_phase2 overlap on s1 concurrently with attn_kernel!
                with torch.cuda.stream(s0):
                    if self.use_fp8:
                        self.kmm_ext.run_vstats_gather_fp8(
                            v, k, snap["kperm"], counts,
                            self.vp_fp8, self.v_amax_ch, self.kp_fp8, self.k_scale,
                            self._kmm_sumv, self._kmm_lam,
                            self.sumv_fp8, self.sumv_scale_ch)
                    else:
                        self.kmm_ext.run_vstats_gather_phase1(
                            v, snap["kperm"], counts, cbase, self.vp, k, self.kp,
                            sumv if is_bf16 else None)
                        self.evt_gather.record(s0)
                        self.tile_attn_ext.run_planned_attn(
                            q, self.kp, self.vp, tile_sizes, counts, union_bits, qperm,
                            self._attn_out_buf, self._attn_lse_buf, tile_attn_plan, False)

                with torch.cuda.stream(s1):
                    if is_bf16:
                        uq_mat = snap["Uq_bf16"]
                        if uq_mat is None:
                            uq_mat = state["Uq"].to(torch.bfloat16).contiguous()
                            state["Uq_bf16"] = uq_mat
                            snap["Uq_bf16"] = uq_mat
                        torch.bmm(q, uq_mat, out=self._QU_bf16)
                        if self.use_fp8:
                            self.QU.copy_(self._QU_bf16)
                    else:
                        torch.bmm(q, snap["Uq"], out=self.QU)
                    if not self.use_fp8:
                        s1.wait_event(self.evt_gather)
                        self.kmm_ext.run_vstats_gather_phase2(counts, cbase, sumv, lam_s, N)
                    self.evt_tail_ready.record(s1)

                with torch.cuda.stream(s0):
                    s0.wait_event(self.evt_tail_ready)
                    if self.use_fp8:
                        self.tile_attn_ext.run_planned_fp8(
                            q, self.kp_fp8, self.k_scale, self.vp_fp8, self.v_amax_ch,
                            tile_sizes, counts, union_bits,
                            self.QU, cks, self.sumv_fp8, self.sumv_scale_ch, qlab_cur, qperm,
                            self.tailw_t, self.tile_attn_out, tile_attn_plan,
                            False, sinks_f32, self._attn_out_buf, self._attn_lse_buf)
                    else:
                        self.tile_attn_ext.run_tail_merge(
                            self._attn_out_buf, self._attn_lse_buf,
                            self._QU_bf16 if is_bf16 else self.QU, cks_tail, sumv,
                            counts, union_bits, qlab_cur, qperm, lam_s, self.tailw_t,
                            self.tile_attn_out, CQ, sinks_f32)
                    out = self.tile_attn_out

            cur = torch.cuda.current_stream()
            cur.wait_stream(s0)
            return out

        use_fp8_proj = (os.environ.get("T2T_FP8_PROJ", "1") != "0")
        if use_fp8_proj:
            with torch.cuda.stream(s0):
                # Fused SM120 FP8 E4M3 single-launch Q@Uq (+QU_bf16) and K@Uk projection
                self.kmm_ext.run_proj_qk_fp8(
                    q, state["Uq"], self.QU,
                    self._QU_bf16 if is_bf16 else None,
                    k, state["Uk"], self.KU)
        else:
            with torch.cuda.stream(s0):
                # 1. projections. Native BF16 bmm on [H,N,128]x[H,128,32], then cast tiny [H,N,32] -> FP16.
                if is_bf16:
                    uq_mat = state.get("Uq_bf16")
                    if uq_mat is None:
                        uq_mat = state["Uq"].to(torch.bfloat16).contiguous()
                        state["Uq_bf16"] = uq_mat
                    uk_mat = state.get("Uk_bf16")
                    if uk_mat is None:
                        uk_mat = state["Uk"].to(torch.bfloat16).contiguous()
                        state["Uk_bf16"] = uk_mat
                    torch.bmm(q, uq_mat, out=self._QU_bf16)
                    self.QU.copy_(self._QU_bf16)
                else:
                    torch.bmm(q, state["Uq"], out=self.QU)
                self.evt_qu.record(s0)

            with torch.cuda.stream(s1):
                if is_bf16:
                    torch.bmm(k, uk_mat, out=self._KU_bf16)
                    self.KU.copy_(self._KU_bf16)
                else:
                    torch.bmm(k, state["Uk"], out=self.KU)
                self.evt_uni.record(s1)

            with torch.cuda.stream(s0):
                s0.wait_event(self.evt_uni)

        with torch.cuda.stream(s0):
            if snap is None:
                # 2. clustering + fused K/V gather + V stats (native BF16 or FP16!)
                if recycle_snapshot:
                    kmm_qcounts = held["tile_sizes"]
                    kmm_qperm = held["qperm"]
                    kmm_kperm = held["kperm"]
                    kmm_kcounts = held["counts"]
                else:
                    kmm_qcounts = torch.empty(
                        H, CQ, device=self.dev, dtype=torch.int32)
                    kmm_qperm = torch.empty(
                        H, N, device=self.dev, dtype=torch.int32)
                    kmm_kperm = torch.empty(
                        H, N, device=self.dev, dtype=torch.int32)
                    kmm_kcounts = self._kmm_kcounts
                # Wave-4 Refresh Overlap (100% identical Gate-A clustering for BOTH BF16 and Arm 4e FP8!):
                #   s0: run_cluster_only -> evt_gather -> k_main_fused_fp8_512 -> wait(evt_tail_ready) -> attn -> tail
                #   s1: wait(evt_gather) -> gather/quant_arm4e -> evt_tail_ready (100% hidden behind select_union!)
                cbase_buf = (held["cbase"]
                             if (recycle_snapshot and "cbase" in held) else torch.empty(
                                 H, C, device=self.dev, dtype=torch.int32))
                cks = (held["cks"] if recycle_snapshot else torch.empty(
                    H, C, 32, device=self.dev, dtype=torch.float16))
                cks_bf16 = ((held["cks_bf16"] if (recycle_snapshot and held.get("cks_bf16") is not None)
                             else torch.empty(H, C, 32, device=self.dev, dtype=torch.bfloat16))
                            if is_bf16 else None)
                ck_out_f16 = state["ck"]
                self.kmm_ext.run_cluster_only(
                    self.QU, self.KU, state["cq"], state["ck"],
                    qlab_work, self._kmm_cq2, klab_work,
                    ck_out_f16, cks, cks_bf16,
                    kmm_qcounts, kmm_qperm, kmm_kcounts, kmm_kperm,
                    cbase_buf, float(self.scale), self.pin_tail)
                self.evt_gather.record(s0)
                tile_sizes = kmm_qcounts
                qperm = kmm_qperm
                if self._cfg_on:
                    self._cfg_snap_q = {
                        "qlab": (qlab_work if recycle_snapshot
                                 else qlab_work.clone()),
                        "qperm": qperm,
                        "tile_sizes": tile_sizes,
                    }

        with torch.cuda.stream(s0):
            counts = kmm_kcounts
            kperm = kmm_kperm
            state["cq"].copy_(self._kmm_cq2)
            # 3+4. scoring & selection/union: submit FIRST on s0 so k_main_fused_512 (1 CTA/SM, 256 thr)
            # claims SMEM first, allowing s1 gather_v_permute (0 SMEM, 128 thr) to co-reside in remaining 1280 thr/SM!
            selector_unip = (held["unip"] if recycle_snapshot else
                             torch.empty(H, CQ, C // 32, device=self.dev,
                                         dtype=torch.int32))
            if self.fused_select:
                if self.split_cap:
                    self.ext.run_fused_split_packed(
                        self.QU, cks, counts, qperm, tile_sizes,
                        self.split_cap, self.ns_t,
                        self._selector_partial, selector_unip,
                        self.rowcnt, self._tsv, self._qoff_v,
                        self.vbase32, self.nsplit32, bool(self.pin_tail))
                else:
                    self.ext.run_fused_packed(
                        self.QU, cks, counts, qperm, tile_sizes, self.ns_t,
                        self._selector_partial, selector_unip,
                        self.rowcnt, self._selector_off, bool(self.pin_tail))
            else:
                torch.bmm(self.QU, cks.transpose(1, 2), out=self.gl)
                if self.split_cap:
                    self.ext.run_split_packed(
                        self.gl, counts, qperm, tile_sizes,
                        self.split_cap, self.ns_t,
                        self._selector_partial, selector_unip,
                        self.rowcnt, self._tsv, self._qoff_v,
                        self.vbase32, self.nsplit32)
                else:
                    self.ext.run_packed(
                        self.gl, counts, qperm, tile_sizes, self.ns_t,
                        self._selector_partial, selector_unip,
                        self.rowcnt, self._selector_off)

        if use_nv4_active:
            _ft_env_r = os.environ.get("T2T_NV4ZP_FP8_TAIL")
            _ft_def_r = (not is_bf16) or not (self.N < 20000 or self.H >= 24)
            use_fp8_tail_r = ((_ft_env_r != "0") if _ft_env_r is not None else _ft_def_r) and (self.sumv_fp8 is not None)
            with torch.cuda.stream(s1):
                s1.wait_event(self.evt_gather)
                self.kmm_ext.run_quant_nvfp4_zp_sm120(
                    v, k, kmm_kperm, kmm_kcounts, cbase_buf,
                    self.mu_k, self.mu_v, self.v_cv, self.gs_k,
                    self.kp_nv4, self.sf_k, self.vp_nv4, self.sv_rel,
                    self._kmm_sumv_bf16, self._kmm_lam, self.pin_tail,
                    self.sumv_fp8 if use_fp8_tail_r else None,
                    self.sumv_scale_ch if use_fp8_tail_r else None)
                self.evt_tail_ready.record(s1)
        elif use_fp8_active:
            _ft_env_r = os.environ.get("T2T_ARM4E_FP8_TAIL")
            _ft_def_r = (not is_bf16) or not (self.N < 20000 or self.H >= 24)
            use_fp8_tail_r = ((_ft_env_r != "0") if _ft_env_r is not None else _ft_def_r) and (self.sumv_fp8 is not None)
            with torch.cuda.stream(s1):
                s1.wait_event(self.evt_gather)
                self.kmm_ext.run_quant_arm4e_sm120(
                    v, k, kmm_kperm, kmm_kcounts, cbase_buf,
                    self.mu_k, self.kp_fp8, self.k_scale,
                    self.vp, self.vp_fp8, self.v_res_scale_ch,
                    self.v_mean_scaled, self._kmm_sumv_bf16, self._kmm_lam,
                    self.pin_tail,
                    self.kp if self.pin_tail > 0 else None,
                    self.sumv_fp8 if use_fp8_tail_r else None,
                    self.sumv_scale_ch if use_fp8_tail_r else None)
                self.evt_tail_ready.record(s1)
        else:
            sumv_ref = self._kmm_sumv_bf16 if is_bf16 else self._kmm_sumv
            with torch.cuda.stream(s1):
                s1.wait_event(self.evt_gather)
                self.kmm_ext.run_vstats_gather_phase1(
                    v, kmm_kperm, kmm_kcounts, cbase_buf, self.vp, k, self.kp,
                    sumv_ref if is_bf16 else None)
                self.kmm_ext.run_vstats_gather_phase2(
                    kmm_kcounts, cbase_buf, sumv_ref, self._kmm_lam, N)
                self.evt_tail_ready.record(s1)

        with torch.cuda.stream(s0):
            if self._cfg_on:
                tile_attn_plan = (held["tile_attn_plan"]
                                  if recycle_snapshot else torch.empty(
                                      self._tile_attn_plan_ints,
                                      device=self.dev, dtype=torch.int32))
                self._cfg_hold[self._cfg_key] = {
                    **self._cfg_snap_q,
                    "klab": (klab_work if recycle_snapshot
                             else klab_work.clone()),
                    "kperm": kperm,
                    "counts": (counts if recycle_snapshot
                               else counts.clone()),
                    "cbase": cbase_buf,
                    "cks": cks,
                    "cks_bf16": cks_bf16,
                    "Uq": state["Uq"],
                    "Uq_bf16": state.get("Uq_bf16"),
                    "unip": None,
                    "tile_attn_plan": tile_attn_plan,
                    "step": self._cfg_step,
                    "_plan_mode": base_mode,
                }
            sumv = self._kmm_sumv_bf16 if is_bf16 else self._kmm_sumv
            qu_tail = self._QU_bf16 if is_bf16 else self.QU
            cks_tail = cks_bf16 if is_bf16 else cks
            lam_s = self._kmm_lam
            qlab_cur = qlab_work
            unip = selector_unip
            if self.pin_tail and not self.fused_select:
                unip.view(torch.uint8).reshape(
                    unip.shape[0], unip.shape[1], -1
                )[:, :, (self.C - 1) >> 3] |= 1 << ((self.C - 1) & 7)
            if self._cfg_on:
                self._cfg_hold[self._cfg_key]["unip"] = unip
            union_bits = unip.view(torch.uint8).reshape(H, CQ, C // 8)
            s0.wait_event(self.evt_tail_ready)
            if use_nv4_active:
                plan_ws = tile_attn_plan if self._cfg_on else self._tile_attn_plan_ws
                self.tile_attn_ext.run_planned_attn_nvfp4_zp(
                    q, self.mu_k, self.mu_v, self.v_cv, self.gs_k,
                    self.kp_nv4, self.sf_k, self.vp_nv4, self.sv_rel,
                    tile_sizes, counts, union_bits, qperm,
                    self._attn_out_buf, self._attn_lse_buf,
                    plan_ws, True)
                if use_fp8_tail_r:
                    self.tile_attn_ext.run_tail_merge_fp8(
                        self._attn_out_buf, self._attn_lse_buf,
                        self.QU, cks, self.sumv_fp8, self.sumv_scale_ch,
                        counts, union_bits, qlab_cur, qperm, self.tailw_t,
                        self.tile_attn_out, CQ, sinks_f32)
                else:
                    sumv_t = self._kmm_sumv_bf16 if is_bf16 else self._kmm_sumv_bf16.to(torch.float16)
                    self.tile_attn_ext.run_tail_merge(
                        self._attn_out_buf, self._attn_lse_buf,
                        qu_tail, cks_tail, sumv_t,
                        counts, union_bits, qlab_cur, qperm, lam_s, self.tailw_t,
                        self.tile_attn_out, CQ, sinks_f32)
            elif use_fp8_active:
                plan_ws = tile_attn_plan if self._cfg_on else self._tile_attn_plan_ws
                self.tile_attn_ext.run_planned_attn_arm4e(
                    q, self.mu_k, self.kp_fp8, self.k_scale,
                    self.vp_fp8, self.v_res_scale_ch, self.v_mean_scaled,
                    self.kp if self.pin_tail > 0 else None,
                    self.vp if self.pin_tail > 0 else None,
                    tile_sizes, counts, union_bits, qperm,
                    self._attn_out_buf, self._attn_lse_buf,
                    plan_ws, True, self.pin_tail)
                if use_fp8_tail_r:
                    self.tile_attn_ext.run_tail_merge_fp8(
                        self._attn_out_buf, self._attn_lse_buf,
                        self.QU, cks, self.sumv_fp8, self.sumv_scale_ch,
                        counts, union_bits, qlab_cur, qperm, self.tailw_t,
                        self.tile_attn_out, CQ, sinks_f32)
                else:
                    sumv_t = self._kmm_sumv_bf16 if is_bf16 else self._kmm_sumv_bf16.to(torch.float16)
                    self.tile_attn_ext.run_tail_merge(
                        self._attn_out_buf, self._attn_lse_buf,
                        qu_tail, cks_tail, sumv_t,
                        counts, union_bits, qlab_cur, qperm, lam_s, self.tailw_t,
                        self.tile_attn_out, CQ, sinks_f32)
            elif self._cfg_on:
                self.tile_attn_ext.run_planned(
                    q, self.kp, self.vp, tile_sizes, counts, union_bits,
                    qu_tail, cks_tail, sumv, lam_s, qlab_cur, qperm,
                    self.tailw_t, self.tile_attn_out, tile_attn_plan,
                    True, sinks_f32, self._attn_out_buf, self._attn_lse_buf)
            else:
                self.tile_attn_ext.run(
                    q, self.kp, self.vp, tile_sizes, counts, union_bits,
                    qu_tail, cks_tail, sumv, lam_s, qlab_cur, qperm,
                    self.tailw_t, self.tile_attn_out, sinks_f32,
                    self._attn_out_buf, self._attn_lse_buf)
            out = self.tile_attn_out

        # order the caller's stream after ours instead of a host sync
        cur = torch.cuda.current_stream()
        cur.wait_stream(s0)
        cur.wait_stream(s1)
        return out
