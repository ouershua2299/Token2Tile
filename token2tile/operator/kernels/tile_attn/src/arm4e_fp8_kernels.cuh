#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
// =========================================================================
// SM120 Native Full 8/8 FP8 (Arm 4e) V3 Extreme-Performance Kernels
// V3 Breakthroughs over V2.1 (1,665 us -> target < 850 us; pin_tail 630 us -> ~500 us):
//   1. 128T 3-CTA/SM (12 active compute warps/SM = +50% Tensor Core issue slots vs 6-warp WS!)
//      SMEM = 27.3 KiB <= 32,768 B -> guaranteed 3 CTAs/SM on SM120!
//   2. Zero-bubble 1-buf sK (8 KiB) + 1-buf sV (8 KiB) ping-pong with all 128 threads loading
//      (only 4 cp16/thread per K or V tile! V[lt] overlaps QK[lt]; K[lt+1] overlaps Softmax+PV[lt]!).
//   3. ZERO register spill (0B spill stores, 0B spill loads):
//      - 2-deep kb[2][4] in QK (-24 regs vs V2.1!)
//      - HADD2 half2 softmax + V-Smooth accumulation runs BEFORE PV (dies before PV starts!)
//      - Uniform buf_cnt/last_cid in registers + full [16,128] sVm flush (2 barriers vs 4!)
//   4. ZERO MUFU.RCP divisions in hot loop (k_scale pre-divided in quant_arm4e V3!).
//   5. Ported Phase-1 attn_pin_tail_merge_dense_q64_3cta (128T, 3 CTAs/SM, 32,768 B SMEM exact,
//      0B spill, contiguous kp/vp at [pin_start_k..N) -> ZERO pin_cap truncation, fixes H3-L25!).
//   6. Clean Build (0 clock64, 0 printf, 0B spill, 100% bit-exact deterministic!)
// =========================================================================

#define ARM4E_QT 64
#define ARM4E_BN 64
#define ARM4E_V3_THREADS 128
#define ARM4E_STG (ARM4E_BN * 128)   // 8,192 B per FP8 K or V stage
#define ARM4E_PBIAS 8.0f
#define ARM4E_MMARGIN 3.0f

struct alignas(128) Arm4eV3Smem {
  uint8_t  sK[ARM4E_STG];            //  8,192 B (aliased w/ Q_bf16[0..31] in prologue)
  uint8_t  sV[ARM4E_STG];            //  8,192 B (aliased w/ Q_bf16[32..63] in prologue)
  float    sW_f32[64 * 16];          //  4,096 B (V-Smooth cluster weights [64, 16]; aliased w/ sQ_fp8[0..31] in prologue)
  uint16_t sVm[16 * 128];            //  4,096 B (V-Smooth V_mean_scaled FULL [16, 128]; aliased w/ sQ_fp8[32..63] in prologue)
  float2   sKSc[2 * ARM4E_BN];       //  1,024 B (double-buffered pre-divided float2(ks0/ks1, ks1))
  float    sQSc0[ARM4E_QT];          //    256 B
  float    sQSc1[ARM4E_QT];          //    256 B
  float    sDelta[ARM4E_QT];         //    256 B
  uint32_t sUb[64];                  //    256 B
  int      sCluSt[32];               //    128 B
  int      sCluEnd[32];              //    128 B
  int      sCluCid[32];              //    128 B
  int      sGidx[2 * 64];            //    512 B (double-buffered gidx for K[lt+1] & V[lt+1])
  int16_t  sTileCid[64];             //    128 B (scratch for warp 0 compress_tile_segs)
  int16_t  sSegCid[2 * 64];          //    256 B
  uint8_t  sSegEnd[2 * 64];          //    128 B
  uint8_t  sColSeg[2 * 64];          //    128 B
  int      sNSeg[2];                 //      8 B
  int16_t  sW_cid[16];               //     32 B
  int      sMisc[16];                //     64 B
};
static_assert(sizeof(Arm4eV3Smem) <= 32768, "Arm4eV3Smem must fit 32 KiB for 3 CTAs/SM on SM120");

// IEEE-754 FFMA + PRMT ExpCast-FP8 (0 SFU, 0 F2I!): packs 4 E4M3 bytes = 2^(x + 8)
__device__ __forceinline__ uint32_t expcast_e4m3x4(float x0, float x1, float x2, float x3) {
  constexpr float MAGIC = 12582912.0f + 119.653f;
  float f0 = fmaf(fmaxf(x0, -14.95f), 8.0f, MAGIC);
  float f1 = fmaf(fmaxf(x1, -14.95f), 8.0f, MAGIC);
  float f2 = fmaf(fmaxf(x2, -14.95f), 8.0f, MAGIC);
  float f3 = fmaf(fmaxf(x3, -14.95f), 8.0f, MAGIC);
  uint32_t lo = __byte_perm(__float_as_uint(f0), __float_as_uint(f1), 0x0040);
  uint32_t hi = __byte_perm(__float_as_uint(f2), __float_as_uint(f3), 0x0040);
  return __byte_perm(lo, hi, 0x5410);
}

// Fused scale ExpCast-FP8: packs 4 E4M3 bytes = 2^((s - m)*qsc + 8) with FULL 24-bit (s - m) precision & 0 extra FMUL!
__device__ __forceinline__ uint32_t expcast_scaled_e4m3x4(
    float s0, float s1, float s2, float s3, float m, float neg_cut, float sc8) {
  constexpr float MAGIC = 12582912.0f + 119.653f;
  float f0 = fmaf(fmaxf(s0 - m, neg_cut), sc8, MAGIC);
  float f1 = fmaf(fmaxf(s1 - m, neg_cut), sc8, MAGIC);
  float f2 = fmaf(fmaxf(s2 - m, neg_cut), sc8, MAGIC);
  float f3 = fmaf(fmaxf(s3 - m, neg_cut), sc8, MAGIC);
  uint32_t lo = __byte_perm(__float_as_uint(f0), __float_as_uint(f1), 0x0040);
  uint32_t hi = __byte_perm(__float_as_uint(f2), __float_as_uint(f3), 0x0040);
  return __byte_perm(lo, hi, 0x5410);
}

__device__ __forceinline__ void unpack_e4m3x4_h2(uint32_t p4, __half2 &lo, __half2 &hi) {
  uint32_t r0, r1;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r0) : "h"((uint16_t)(p4 & 0xFFFFu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r1) : "h"((uint16_t)(p4 >> 16)));
  lo = *reinterpret_cast<__half2 *>(&r0);
  hi = *reinterpret_cast<__half2 *>(&r1);
}

__device__ __forceinline__ void refill_clu32_warp_arm4e(
    int lane, const uint32_t *sUb, const int *koh,
    int *sCluSt, int *sCluEnd, int *sCluCid,
    int &c_cur, int &cum_end, int C_vid) {
  const int w_max = (C_vid + 31) >> 5;
  int c = c_cur, cum = cum_end, n_filled = 0, w = c >> 5;
  while (n_filled < 32 && w < w_max) {
    uint32_t bw = (w + lane < w_max) ? sUb[w + lane] : 0u;
    if (w + lane == w_max - 1 && (C_vid & 31) != 0) {
      bw &= ((1u << (C_vid & 31)) - 1u);
    }
    if (lane == 0) bw &= (~0u << (c & 31));
    int cnt = __popc(bw), ex = cnt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int y = __shfl_up_sync(FULLM, ex, d);
      if (lane >= d) ex += y;
    }
    int tot = __shfl_sync(FULLM, ex, 31);
    int idx = n_filled + (ex - cnt);
    uint32_t tmp = bw;
    while (tmp && idx < 32) {
      int bit = __ffs(tmp) - 1;
      sCluCid[idx] = ((w + lane) << 5) + bit;
      idx++;
      tmp &= tmp - 1;
    }
    __syncwarp();
    if (n_filled + tot >= 32) {
      c = sCluCid[31] + 1;
      n_filled = 32;
      break;
    } else {
      n_filled += tot;
      w += 32;
      c = w << 5;
    }
  }
  int st = 0, sz = 0, cc = -1;
  if (lane < n_filled) {
    cc = sCluCid[lane];
    st = __ldg(koh + cc);
    sz = __ldg(koh + cc + 1) - st;
  }
  int ex = sz;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int y = __shfl_up_sync(FULLM, ex, d);
    if (lane >= d) ex += y;
  }
  if (lane < n_filled) {
    sCluSt[lane] = st - (cum + ex - sz);
    sCluEnd[lane] = cum + ex;
    sCluCid[lane] = cc;
  } else {
    sCluSt[lane] = 0;
    sCluEnd[lane] = 0x3fffffff;
    sCluCid[lane] = -1;
  }
  c_cur = __shfl_sync(FULLM, c, 0);
  cum_end = cum + __shfl_sync(FULLM, ex, 31);
  __syncwarp();
}

__device__ __forceinline__ void compress_tile_segs_v3_warp(
    int lane, const int16_t *sTileCid,
    int16_t *sSegCid, uint8_t *sSegEnd, uint8_t *sColSeg, int *sNSeg) {
  int c0 = (int)sTileCid[lane];
  int prev0 = __shfl_up_sync(FULLM, c0, 1);
  bool st0 = (c0 >= 0) && (lane == 0 || c0 != prev0);
  uint32_t m0 = __ballot_sync(FULLM, st0);
  uint32_t mask = 0xffffffffu >> (31 - lane);
  int id0 = __popc(m0 & mask) - 1;
  if (st0) {
    sSegCid[id0] = (int16_t)c0;
    if (id0 > 0) sSegEnd[id0 - 1] = (uint8_t)lane;
  }
  sColSeg[lane] = (c0 >= 0) ? (uint8_t)id0 : (uint8_t)255;

  int n0 = __popc(m0);
  int last_c0 = __shfl_sync(FULLM, c0, 31);
  int c1 = (int)sTileCid[32 + lane];
  int sh1 = __shfl_up_sync(FULLM, c1, 1);
  int prev1 = (lane == 0) ? last_c0 : sh1;
  bool st1 = (c1 >= 0) && (c1 != prev1);
  uint32_t m1 = __ballot_sync(FULLM, st1);
  int id1 = n0 + __popc(m1 & mask) - 1;
  if (st1) {
    sSegCid[id1] = (int16_t)c1;
    if (id1 > 0) sSegEnd[id1 - 1] = (uint8_t)(32 + lane);
  }
  sColSeg[32 + lane] = (c1 >= 0) ? (uint8_t)id1 : (uint8_t)255;
  int ntot = n0 + __popc(m1);
  if (lane == 0) {
    if (ntot > 0) sSegEnd[ntot - 1] = 64u;
    *sNSeg = ntot;
  }
}

// Fast 128T V-Smooth flush: loads full [16, 128] sVm in ONE pass -> ONLY 2 __syncthreads()!
__device__ __forceinline__ void flush_vsmooth_128(
    int tid, int warp, int lane,
    float (*O)[4],
    Arm4eV3Smem *sm,
    const uint16_t *v_mean_h,
    int buf_cnt, bool warp_active) {
  const int k_row = tid >> 3;  // 0..15
  const int c8    = tid & 7;   // 0..7
  uint4 v8_0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 v8_1 = make_uint4(0u, 0u, 0u, 0u);
  if (k_row < buf_cnt) {
    const int cid = (int)sm->sW_cid[k_row];
    const uint16_t *vp = v_mean_h + (size_t)cid * 128 + c8 * 8;
    v8_0 = *reinterpret_cast<const uint4 *>(vp);
    v8_1 = *reinterpret_cast<const uint4 *>(vp + 64);
  }
  *reinterpret_cast<uint4 *>(sm->sVm + swz64_V(k_row, c8))           = v8_0;
  *reinterpret_cast<uint4 *>(sm->sVm + 16 * 64 + swz64_V(k_row, c8)) = v8_1;
  __syncthreads();

  if (warp_active) {
    const int g_id = lane >> 2;
    const int q4 = lane & 3;
    const int rA = warp * 16 + g_id;
    const int rB = rA + 8;
    const int k_lo = 2 * q4;
    const int k_hi = 8 + 2 * q4;
    uint32_t wf0 = pack2_t<true>(sm->sW_f32[rA * 16 + k_lo], sm->sW_f32[rA * 16 + k_lo + 1]);
    uint32_t wf1 = pack2_t<true>(sm->sW_f32[rB * 16 + k_lo], sm->sW_f32[rB * 16 + k_lo + 1]);
    uint32_t wf2 = pack2_t<true>(sm->sW_f32[rA * 16 + k_hi], sm->sW_f32[rA * 16 + k_hi + 1]);
    uint32_t wf3 = pack2_t<true>(sm->sW_f32[rB * 16 + k_hi], sm->sW_f32[rB * 16 + k_hi + 1]);

    const int mat = lane >> 3, r8 = lane & 7;
    const int v_r0 = ((mat & 1) << 3) + r8;
    const int v_c0 = mat >> 1;
#pragma unroll
    for (int hd = 0; hd < 2; ++hd) {
      const uint16_t *sVm_h = sm->sVm + hd * (16 * 64);
#pragma unroll
      for (int cblk = 0; cblk < 4; ++cblk) {
        uint32_t addr = (uint32_t)__cvta_generic_to_shared(sVm_h + swz64_V(v_r0, cblk * 2 + v_c0));
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_trans(b0, b1, b2, b3, addr);
        const int o_idx = hd * 8 + cblk * 2;
        mma_m16n8k16_f32_t<true>(O[o_idx][0], O[o_idx][1], O[o_idx][2], O[o_idx][3],
                                 wf0, wf1, wf2, wf3, b0, b1);
        mma_m16n8k16_f32_t<true>(O[o_idx + 1][0], O[o_idx + 1][1], O[o_idx + 1][2], O[o_idx + 1][3],
                                 wf0, wf1, wf2, wf3, b2, b3);
      }
    }
  }
  __syncthreads();
  float4 *sw4 = reinterpret_cast<float4 *>(sm->sW_f32);
  sw4[tid]       = make_float4(0.f, 0.f, 0.f, 0.f);
  sw4[tid + 128] = make_float4(0.f, 0.f, 0.f, 0.f);
  __syncthreads();
}

struct Arm4eArgs {
  const uint16_t *q;
  const float    *mu_k;
  const uint8_t  *kp_fp8;
  const float2   *k_scale;
  const uint8_t  *vp_fp8;
  const float    *v_res_scale_ch;
  const uint16_t *v_mean_scaled;
  const uint16_t *kp_pin;       // full [H, N, 128] kp buffer (pin cluster lives at [k_off[CKC-1]..k_off[CKC]))
  const uint16_t *vp_pin;       // full [H, N, 128] vp buffer (contiguous, NO d_perm!)
  const uint8_t  *ub;
  const int      *qperm;
  const int      *k_off;
  uint16_t       *out;
  float          *lse;
  const int4     *tasks;
  int            *counters;
  const int      *kv_lens;
  float          *split_out;
  float          *split_lse;
  int H, N, CQ, pin_tail, split_kv, use_fwht;
};

__device__ __forceinline__ void fwht128_warp_attn(float &x0, float &x1, float &x2, float &x3, int lane) {
  float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
  x0 = a0 + a2; x1 = a1 + a3; x2 = a0 - a2; x3 = a1 - a3;
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    float s0 = __shfl_xor_sync(FULLM, x0, m);
    float s1 = __shfl_xor_sync(FULLM, x1, m);
    float s2 = __shfl_xor_sync(FULLM, x2, m);
    float s3 = __shfl_xor_sync(FULLM, x3, m);
    const bool hi = (lane & m) != 0;
    x0 = hi ? (s0 - x0) : (x0 + s0);
    x1 = hi ? (s1 - x1) : (x1 + s1);
    x2 = hi ? (s2 - x2) : (x2 + s2);
    x3 = hi ? (s3 - x3) : (x3 + s3);
  }
}

// ============================================================================
// KERNEL 1 (V3): 128T 3-CTA/SM Zero-Bubble Ping-Pong Full 8/8 FP8 (Arm 4e)
// SMEM = 27.3 KiB <= 32 KiB -> 3 CTAs/SM (12 active compute warps/SM, 0B spill!)
// ============================================================================
template <bool IS_BF16, bool USE_CA, bool SPLIT_KV, bool QK_1X64>
__global__ __launch_bounds__(ARM4E_V3_THREADS, 3)
void attn_kernel_sm120_fp8_arm4e_v3(const Arm4eArgs A) {
  extern __shared__ __align__(128) uint8_t smem_arm4e[];
  Arm4eV3Smem *sm = reinterpret_cast<Arm4eV3Smem *>(smem_arm4e);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;
  const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;
  const bool has_pin_cfg = (A.pin_tail > 0 && A.kp_pin != nullptr && A.vp_pin != nullptr);
  const int C_vid = has_pin_cfg ? (CKC - 1) : CKC;

  const int ld_cc16 = tid & 15, ld_r0_16 = tid >> 4;   // 8 rows/step for 16B BF16 Q load
  const int ld_cc8 = tid & 7, ld_r0_8 = tid >> 3;      // 16 rows/step for 16B FP8 K/V load (only 4 cp16/thread!)
  const int krow_lo = ((mat >> 1) << 3) + r8;
  const int cc_off = mat & 1;
  const int vrow0 = mat * 8 + r8;
  const int vrow1 = 32 + vrow0;
  const uint32_t sK_u32 = (uint32_t)__cvta_generic_to_shared(sm->sK);
  const uint32_t sV_u32 = (uint32_t)__cvta_generic_to_shared(sm->sV);

  while (true) {
    __syncthreads();
    if (tid == 0) {
      int ti = atomicAdd(&A.counters[1], 1);
      sm->sMisc[0] = ti;
      if (ti < A.counters[0]) {
        int4 tk = A.tasks[ti];
        const int h_id = SPLIT_KV ? (tk.x & 0xffff) : tk.x;
        const int sp_id = SPLIT_KV ? (tk.x >> 16) : 0;
        const int qc = tk.y;
        const int kl_tot = A.kv_lens[(size_t)h_id * A.CQ + qc];
        int pin_len = 0;
        if (has_pin_cfg && kl_tot > 0) {
          const uint8_t *ubr = A.ub + ((size_t)h_id * A.CQ + qc) * (CKC / 8);
          if ((ubr[(CKC - 1) >> 3] >> ((CKC - 1) & 7)) & 1u) {
            const int *koh = A.k_off + (size_t)h_id * (CKC + 1);
            pin_len = koh[CKC] - koh[CKC - 1];
            if (pin_len > kl_tot) pin_len = kl_tot;
          }
        }
        const int kl_vid = kl_tot - pin_len;
        const int nt_vid = (kl_vid + ARM4E_BN - 1) / ARM4E_BN;
        const int v_beg = SPLIT_KV ? ((nt_vid * sp_id) / A.split_kv) : 0;
        const int v_end = SPLIT_KV ? ((nt_vid * (sp_id + 1)) / A.split_kv) : nt_vid;

        sm->sMisc[1] = h_id;
        sm->sMisc[2] = tk.z;
        sm->sMisc[3] = tk.w;
        sm->sMisc[4] = kl_vid;
        sm->sMisc[5] = pin_len;
        sm->sMisc[6] = qc;
        sm->sMisc[7] = sp_id;
        sm->sMisc[8] = v_beg;
        sm->sMisc[9] = v_end - v_beg;
      }
#if __CUDA_ARCH__ >= 900
      if (ti == 0) asm volatile("griddepcontrol.launch_dependents;");
#endif
    }
    __syncthreads();
    if (sm->sMisc[0] >= A.counters[0]) break;

    const int h0 = sm->sMisc[1];
    const int qs = sm->sMisc[2];
    const int qrows0 = sm->sMisc[3];
    const int kl_vid = sm->sMisc[4];
    const int qc = sm->sMisc[6];
    const int v_beg = sm->sMisc[8];
    const int nt_vid_loc = sm->sMisc[9];
    const size_t rowbase = (size_t)h0 * A.N + qs;

    if (nt_vid_loc <= 0) {
      if constexpr (SPLIT_KV) {
        const size_t sp_rowbase = ((size_t)sm->sMisc[7] * A.H + h0) * A.N + qs;
        for (int i = tid; i < qrows0 * DIM; i += ARM4E_V3_THREADS)
          A.split_out[(sp_rowbase + (i >> 7)) * DIM + (i & 127)] = 0.f;
        for (int r = tid; r < qrows0; r += ARM4E_V3_THREADS)
          A.split_lse[sp_rowbase + r] = -INFINITY;
      } else {
        for (int i = tid; i < qrows0 * 64; i += ARM4E_V3_THREADS)
          ((uint32_t *)(A.out + (rowbase + (i >> 6)) * DIM))[i & 63] = 0u;
        for (int r = tid; r < qrows0; r += ARM4E_V3_THREADS)
          A.lse[rowbase + r] = -INFINITY;
      }
      continue;
    }

    // 1. Load Q [64, 128] BF16/FP16 into sm->sK..sV (16 KiB contiguous) + sUb[64]
    uint16_t *sQ_bf16 = reinterpret_cast<uint16_t *>(sm->sK);
    const uint16_t *qh_col = A.q + (size_t)h0 * A.N * DIM + ld_cc16 * 8;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      int r = u * 8 + ld_r0_16;
      int rr = (r < qrows0) ? r : 0;
      int orig = A.qperm[rowbase + rr];
      uint32_t dst = sK_u32 + (uint32_t)((r * DIM + ld_cc16 * 8) * 2);
      cp16(dst, qh_col + (size_t)orig * DIM, (r < qrows0) ? 16 : 0);
    }
    cp_commit();
    if (tid < 64) {
      sm->sUb[tid] = ((const uint32_t *)A.ub)[((size_t)h0 * A.CQ + qc) * 64 + tid];
    }
    cp_wait<0>();
    __syncthreads();

    // 2. Quantize Q -> FP8 into sQ_fp8 (aliased w/ sW_f32+sVm = 8 KiB) + load Qf[4][4] into REGS!
    uint32_t Qf[4][4];
    {
      const float4 mu4 = *reinterpret_cast<const float4 *>(A.mu_k + (size_t)h0 * DIM + lane * 4);
      uint8_t *sQ_fp8 = reinterpret_cast<uint8_t *>(sm->sW_f32);
      const int q_cc = lane >> 2;
      const int q_bo = (lane & 3) << 2;
      for (int rl = 0; rl < 16; ++rl) {
        const int r = warp * 16 + rl;
        uint32_t q4b = 0u;
        if (r < qrows0) {
          uint2 v = *reinterpret_cast<const uint2 *>(sQ_bf16 + r * DIM + lane * 4);
          float2 f0 = unpack2_t<IS_BF16>(v.x);
          float2 f1 = unpack2_t<IS_BF16>(v.y);
          float dot = f0.x * mu4.x + f0.y * mu4.y + f1.x * mu4.z + f1.y * mu4.w;
#pragma unroll
          for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(FULLM, dot, m);
          float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
          if constexpr (!QK_1X64) {
            am = fmaxf(am, __shfl_xor_sync(FULLM, am, 16));
          }
          am = fmaxf(am, __shfl_xor_sync(FULLM, am, 8));
          am = fmaxf(am, __shfl_xor_sync(FULLM, am, 4));
          am = fmaxf(am, __shfl_xor_sync(FULLM, am, 2));
          am = fmaxf(am, __shfl_xor_sync(FULLM, am, 1));
          float qs_r = fmaxf(am * (1.0f / 448.0f), 1e-6f);
          float inv = 1.0f / qs_r;
          q4b = cvt_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
          if constexpr (QK_1X64) {
            float qs_hi = __shfl_sync(FULLM, qs_r, 16);
            if (lane == 0) {
              sm->sQSc0[r] = qs_r / qs_hi;   // pre-divided qrat for 0-reg LDS in QK!
              sm->sQSc1[r] = qs_hi * qk_scale;
              sm->sDelta[r] = dot * qk_scale;
            }
          } else {
            if (lane == 0) {
              sm->sQSc1[r] = qs_r * qk_scale;
              sm->sDelta[r] = dot * qk_scale;
            }
          }
        } else if (lane == 0) {
          sm->sQSc0[r] = 1.0f;
          sm->sQSc1[r] = qk_scale;
          sm->sDelta[r] = 0.0f;
        }
        *reinterpret_cast<uint32_t *>(sQ_fp8 + swz128b(r, q_cc) + q_bo) = q4b;
      }
      __syncwarp();
      const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
      const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
      for (int k32 = 0; k32 < 4; ++k32) {
        ldmatrix_x4(Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3],
                    (uint32_t)__cvta_generic_to_shared(sQ_fp8 + swz128b(qrow_w, k32 * 2 + qcol_off)));
      }
    }
    __syncthreads();

    // Zero sW_f32 (2 float4 stores/thread!)
    {
      float4 *sw4 = reinterpret_cast<float4 *>(sm->sW_f32);
      sw4[tid]       = make_float4(0.f, 0.f, 0.f, 0.f);
      sw4[tid + 128] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    // Warp 0 cluster walker state (lives purely in warp 0 registers -> 0 prod barriers!)
    int c_cur = 0, cum_end = 0;

    auto prep_tile_w0 = [&](int tile_idx, int stg) {
      const int *koh = A.k_off + (size_t)h0 * (CKC + 1);
      const float2 *ksc_h = A.k_scale + (size_t)h0 * A.N;
      const int tile_base = (v_beg + tile_idx) * ARM4E_BN;
      int tile_end = tile_base + ARM4E_BN;
      if (tile_end > kl_vid) tile_end = kl_vid;
      const int t0 = tile_base + lane;
      const int t1 = tile_base + 32 + lane;
      int g0 = -1, cid0 = -1, g1 = -1, cid1 = -1;

      if (tile_end <= cum_end) {
        if (t0 < kl_vid) { int b = bsearch_clu32_ws(sm->sCluEnd, t0); g0 = sm->sCluSt[b] + t0; cid0 = sm->sCluCid[b]; }
        if (t1 < kl_vid) { int b = bsearch_clu32_ws(sm->sCluEnd, t1); g1 = sm->sCluSt[b] + t1; cid1 = sm->sCluCid[b]; }
      } else {
        if (t0 < cum_end && t0 < kl_vid) { int b = bsearch_clu32_ws(sm->sCluEnd, t0); g0 = sm->sCluSt[b] + t0; cid0 = sm->sCluCid[b]; }
        if (t1 < cum_end && t1 < kl_vid) { int b = bsearch_clu32_ws(sm->sCluEnd, t1); g1 = sm->sCluSt[b] + t1; cid1 = sm->sCluCid[b]; }
        while (cum_end < tile_end) {
          int prev_end = cum_end;
          refill_clu32_warp_arm4e(lane, sm->sUb, koh, sm->sCluSt, sm->sCluEnd, sm->sCluCid, c_cur, cum_end, C_vid);
          if (t0 >= prev_end && t0 < cum_end && t0 < kl_vid) { int b = bsearch_clu32_ws(sm->sCluEnd, t0); g0 = sm->sCluSt[b] + t0; cid0 = sm->sCluCid[b]; }
          if (t1 >= prev_end && t1 < cum_end && t1 < kl_vid) { int b = bsearch_clu32_ws(sm->sCluEnd, t1); g1 = sm->sCluSt[b] + t1; cid1 = sm->sCluCid[b]; }
        }
      }
      sm->sGidx[stg * 64 + lane]      = g0;
      sm->sGidx[stg * 64 + 32 + lane] = g1;
      sm->sTileCid[lane]              = (int16_t)cid0;
      sm->sTileCid[32 + lane]         = (int16_t)cid1;
      sm->sKSc[stg * 64 + lane]       = (g0 >= 0) ? __ldg(ksc_h + g0) : make_float2(0.f, 1.f);
      sm->sKSc[stg * 64 + 32 + lane]  = (g1 >= 0) ? __ldg(ksc_h + g1) : make_float2(0.f, 1.f);
      __syncwarp();
      compress_tile_segs_v3_warp(lane, sm->sTileCid, sm->sSegCid + stg * 64,
                                 sm->sSegEnd + stg * 64, sm->sColSeg + stg * 64, &sm->sNSeg[stg]);
    };

    if (warp == 0) {
      if constexpr (SPLIT_KV) {
        const int *koh = A.k_off + (size_t)h0 * (CKC + 1);
        const int skip_to = v_beg * ARM4E_BN;
        while (cum_end <= skip_to && cum_end < kl_vid) {
          refill_clu32_warp_arm4e(lane, sm->sUb, koh, sm->sCluSt, sm->sCluEnd, sm->sCluCid, c_cur, cum_end, C_vid);
        }
      }
      prep_tile_w0(0, 0);
    }
    __syncthreads();

    auto issue_k = [&](int stg) {
      const int *gi = sm->sGidx + stg * 64;
      const uint8_t *kbase8 = A.kp_fp8 + (size_t)h0 * A.N * DIM + ld_cc8 * 16;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int r = u * 16 + ld_r0_8;
        const int gidx = gi[r];
        cp16_t<USE_CA>(sK_u32 + (uint32_t)swz128b(r, ld_cc8),
                       kbase8 + (gidx >= 0 ? (size_t)gidx * DIM : 0), gidx >= 0 ? 16 : 0);
      }
      cp_commit();
    };
    auto issue_v = [&](int stg) {
      const int *gi = sm->sGidx + stg * 64;
      const uint8_t *vbase8 = A.vp_fp8 + (size_t)h0 * A.N * DIM + ld_cc8 * 16;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int r = u * 16 + ld_r0_8;
        const int gidx = gi[r];
        cp16_t<USE_CA>(sV_u32 + (uint32_t)swz128b(r, ld_cc8),
                       vbase8 + (gidx >= 0 ? (size_t)gidx * DIM : 0), gidx >= 0 ? 16 : 0);
      }
      cp_commit();
    };

    // Prime K[0] and V[0] -> 2 cp.async groups in flight!
    issue_k(0);
    issue_v(0);

    const int rA_g = warp * 16 + g_id;
    const float qscA1 = sm->sQSc1[rA_g];
    const float qscB1 = sm->sQSc1[rA_g + 8];
    const bool warp_active = ((warp << 4) < qrows0);

    float O[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
    }
    float mA = -1e30f, mB = -1e30f;
    float lA = 0.f, lB = 0.f;
    int buf_cnt = 0, last_cid = -1;

#pragma unroll 1
    for (int lt = 0; lt < nt_vid_loc; ++lt) {
      const int s = lt & 1;
      const int ns = s ^ 1;
      cp_wait<1>();   // K[lt] ready; V[lt] overlaps QK[lt]!
      __syncthreads();

      const float2 *sKscs = sm->sKSc + s * ARM4E_BN;
      const int nSeg = sm->sNSeg[s];

      // 3a. QK^T: 2-deep kb[2][4] pipelined LDSM + FP8 MMA (-24 regs vs V2.1!)
      float S[8][4];
      if (warp_active) {
#pragma unroll
        for (int n = 0; n < 8; ++n) { S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f; }
        uint32_t kb[2][4];
        ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3],
                    sK_u32 + (uint32_t)swz128b(krow_lo, cc_off));

        // lo half (k32 = 0, 1) -> 8 idx steps
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
          const int cur = idx & 1, nxt = cur ^ 1;
          const int k32 = idx >> 2, n16 = idx & 3;
          if (idx + 1 < 8) {
            const int nk32 = (idx + 1) >> 2, nn16 = (idx + 1) & 3;
            ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                        sK_u32 + (uint32_t)swz128b(nn16 * 16 + krow_lo, nk32 * 2 + cc_off));
          } else {
            // Prefetch first tile of hi half (k32=2, n16=0)!
            ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                        sK_u32 + (uint32_t)swz128b(krow_lo, 4 + cc_off));
          }
          mma_m16n8k32_f32_e4m3(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][0], kb[cur][1]);
          mma_m16n8k32_f32_e4m3(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][2], kb[cur][3]);
        }

        if constexpr (QK_1X64) {
          const float qratA = sm->sQSc0[rA_g];
          const float qratB = sm->sQSc0[rA_g + 8];
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            const int c = n * 8 + 2 * q4;
            const float kr0 = sKscs[c].x, kr1 = sKscs[c + 1].x;
            S[n][0] *= (qratA * kr0); S[n][2] *= (qratB * kr0);
            S[n][1] *= (qratA * kr1); S[n][3] *= (qratB * kr1);
          }
        }

        // hi half (k32 = 2, 3) -> 8 idx steps (note kb[0] holds k32=2, n16=0!)
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
          const int cur = idx & 1, nxt = cur ^ 1;
          const int k32 = 2 + (idx >> 2), n16 = idx & 3;
          if (idx + 1 < 8) {
            const int nk32 = 2 + ((idx + 1) >> 2), nn16 = (idx + 1) & 3;
            ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                        sK_u32 + (uint32_t)swz128b(nn16 * 16 + krow_lo, nk32 * 2 + cc_off));
          }
          mma_m16n8k32_f32_e4m3(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][0], kb[cur][1]);
          mma_m16n8k32_f32_e4m3(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][2], kb[cur][3]);
        }
      }

      // Warp 0 prepares tile lt+1 metadata while other warps finish QK!
      if (lt + 1 < nt_vid_loc && warp == 0) {
        prep_tile_w0(lt + 1, ns);
      }
      __syncthreads();
      // K[lt] is now DONE -> immediately launch K[lt+1] cp.async to overlap Softmax + V-Smooth + PV[lt]!
      if (lt + 1 < nt_vid_loc) {
        issue_k(ns);
      }

      // 3b. Softmax + ExpCast-FP8 + Zero-Array On-the-Fly HADD2 V-Smooth Accum (0B SPILL!)
      uint32_t pf[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      {
        float sa = 0.f, sb = 0.f;
        if (warp_active) {
          const int valid = kl_vid - (v_beg + lt) * ARM4E_BN;
          float ra = -1e30f, rb = -1e30f;
          if (valid >= ARM4E_BN) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              const int c = n * 8 + 2 * q4;
              const float ky0 = sKscs[c].y, ky1 = sKscs[c + 1].y;
              S[n][0] *= (qscA1 * ky0); S[n][2] *= (qscB1 * ky0);
              S[n][1] *= (qscA1 * ky1); S[n][3] *= (qscB1 * ky1);
              ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
              rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
            }
          } else {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              const int c = n * 8 + 2 * q4;
              const float ky0 = sKscs[c].y, ky1 = sKscs[c + 1].y;
              S[n][0] = (c < valid)     ? (S[n][0] * (qscA1 * ky0)) : -1e30f;
              S[n][2] = (c < valid)     ? (S[n][2] * (qscB1 * ky0)) : -1e30f;
              S[n][1] = (c + 1 < valid) ? (S[n][1] * (qscA1 * ky1)) : -1e30f;
              S[n][3] = (c + 1 < valid) ? (S[n][3] * (qscB1 * ky1)) : -1e30f;
              ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
              rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
            }
          }

          if (lt == 0 || __any_sync(FULLM, (ra > mA) | (rb > mB))) {
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));
            const float nmA = (ra > mA) ? (ra + ARM4E_MMARGIN) : mA;
            const float nmB = (rb > mB) ? (rb + ARM4E_MMARGIN) : mB;
            if (lt > 0) {
              const float cA = (mA == nmA) ? 1.0f : ((mA > -1e29f) ? ex2_approx(mA - nmA) : 0.0f);
              const float cB = (mB == nmB) ? 1.0f : ((mB > -1e29f) ? ex2_approx(mB - nmB) : 0.0f);
#pragma unroll
              for (int d = 0; d < 16; ++d) {
                O[d][0] *= cA; O[d][1] *= cA;
                O[d][2] *= cB; O[d][3] *= cB;
              }
              lA *= cA; lB *= cB;
              for (int k = q4; k < buf_cnt; k += 4) {
                sm->sW_f32[rA_g * 16 + k] *= cA;
                sm->sW_f32[(rA_g + 8) * 16 + k] *= cB;
              }
              __syncwarp();
            }
            mA = nmA; mB = nmB;
          }

          // Pack ExpCast-FP8 and sum sa/sb immediately (0 hA/hB array regs!)
          __half2 sA2 = __float2half2_rn(0.f), sB2 = __float2half2_rn(0.f);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const uint32_t pa = expcast_e4m3x4(S[2 * p][0] - mA, S[2 * p][1] - mA,
                                               S[2 * p + 1][0] - mA, S[2 * p + 1][1] - mA);
            const uint32_t pb = expcast_e4m3x4(S[2 * p][2] - mB, S[2 * p][3] - mB,
                                               S[2 * p + 1][2] - mB, S[2 * p + 1][3] - mB);
            pf[2 * p] = pa;
            pf[2 * p + 1] = pb;
            __half2 lo, hi;
            unpack_e4m3x4_h2(pa, lo, hi);
            sA2 = __hadd2(sA2, __hadd2(lo, hi));
            unpack_e4m3x4_h2(pb, lo, hi);
            sB2 = __hadd2(sB2, __hadd2(lo, hi));
          }
          sa = __half2float(__low2half(sA2)) + __half2float(__high2half(sA2));
          sb = __half2float(__low2half(sB2)) + __half2float(__high2half(sB2));
          sa += __shfl_xor_sync(FULLM, sa, 1); sa += __shfl_xor_sync(FULLM, sa, 2);
          sb += __shfl_xor_sync(FULLM, sb, 1); sb += __shfl_xor_sync(FULLM, sb, 2);
          lA += sa; lB += sb;
        }

        // Fast boundary-based V-Smooth weight accum (ZERO hA/hB arrays, ZERO flush inside nSeg<=3!)
        auto push_slot_noflush = [&](int16_t cid, float wA, float wB) {
          int slot;
          if (buf_cnt > 0 && last_cid == (int)cid) {
            slot = buf_cnt - 1;
          } else {
            slot = buf_cnt++;
            last_cid = (int)cid;
            if (tid == 0) sm->sW_cid[slot] = cid;
          }
          if (warp_active && q4 == 0) {
            sm->sW_f32[rA_g * 16 + slot] += wA;
            sm->sW_f32[(rA_g + 8) * 16 + slot] += wB;
          }
        };

        if (nSeg == 1) {
          push_slot_noflush(sm->sSegCid[s * 64 + 0], sa, sb);
        } else if (nSeg == 2) {
          float wA0 = 0.f, wB0 = 0.f;
          if (warp_active) {
            const int b0 = (int)sm->sSegEnd[s * 64 + 0];
            __half2 accA = __float2half2_rn(0.f), accB = __float2half2_rn(0.f);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              __half2 hA0, hA1, hB0, hB1;
              unpack_e4m3x4_h2(pf[2 * p], hA0, hA1);
              unpack_e4m3x4_h2(pf[2 * p + 1], hB0, hB1);
              const int c0 = (2 * p) * 8 + 2 * q4;
              if (c0 + 1 < b0) { accA = __hadd2(accA, hA0); accB = __hadd2(accB, hB0); }
              else if (c0 < b0) { wA0 += __half2float(__low2half(hA0)); wB0 += __half2float(__low2half(hB0)); }
              const int c1 = c0 + 8;
              if (c1 + 1 < b0) { accA = __hadd2(accA, hA1); accB = __hadd2(accB, hB1); }
              else if (c1 < b0) { wA0 += __half2float(__low2half(hA1)); wB0 += __half2float(__low2half(hB1)); }
            }
            wA0 += __half2float(__low2half(accA)) + __half2float(__high2half(accA));
            wB0 += __half2float(__low2half(accB)) + __half2float(__high2half(accB));
            wA0 += __shfl_xor_sync(FULLM, wA0, 1); wA0 += __shfl_xor_sync(FULLM, wA0, 2);
            wB0 += __shfl_xor_sync(FULLM, wB0, 1); wB0 += __shfl_xor_sync(FULLM, wB0, 2);
          }
          push_slot_noflush(sm->sSegCid[s * 64 + 0], wA0, wB0);
          push_slot_noflush(sm->sSegCid[s * 64 + 1], sa - wA0, sb - wB0);
        } else if (nSeg == 3) {
          float wA0 = 0.f, wB0 = 0.f, wA1 = 0.f, wB1 = 0.f;
          if (warp_active) {
            const int b0 = (int)sm->sSegEnd[s * 64 + 0];
            const int b1 = (int)sm->sSegEnd[s * 64 + 1];
            __half2 aA0 = __float2half2_rn(0.f), aB0 = __float2half2_rn(0.f);
            __half2 aA1 = __float2half2_rn(0.f), aB1 = __float2half2_rn(0.f);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              __half2 hA0, hA1, hB0, hB1;
              unpack_e4m3x4_h2(pf[2 * p], hA0, hA1);
              unpack_e4m3x4_h2(pf[2 * p + 1], hB0, hB1);
              const int c0 = (2 * p) * 8 + 2 * q4;
              if (c0 + 1 < b0) { aA0 = __hadd2(aA0, hA0); aB0 = __hadd2(aB0, hB0); }
              else if (c0 >= b0 && c0 + 1 < b1) { aA1 = __hadd2(aA1, hA0); aB1 = __hadd2(aB1, hB0); }
              else if (c0 < b1) {
                float x0 = __half2float(__low2half(hA0)), x1 = __half2float(__high2half(hA0));
                float y0 = __half2float(__low2half(hB0)), y1 = __half2float(__high2half(hB0));
                if (c0 < b0) { wA0 += x0; wB0 += y0; } else { wA1 += x0; wB1 += y0; }
                if (c0 + 1 < b0) { wA0 += x1; wB0 += y1; } else if (c0 + 1 < b1) { wA1 += x1; wB1 += y1; }
              }
              const int c1 = c0 + 8;
              if (c1 + 1 < b0) { aA0 = __hadd2(aA0, hA1); aB0 = __hadd2(aB0, hB1); }
              else if (c1 >= b0 && c1 + 1 < b1) { aA1 = __hadd2(aA1, hA1); aB1 = __hadd2(aB1, hB1); }
              else if (c1 < b1) {
                float x0 = __half2float(__low2half(hA1)), x1 = __half2float(__high2half(hA1));
                float y0 = __half2float(__low2half(hB1)), y1 = __half2float(__high2half(hB1));
                if (c1 < b0) { wA0 += x0; wB0 += y0; } else { wA1 += x0; wB1 += y0; }
                if (c1 + 1 < b0) { wA0 += x1; wB0 += y1; } else if (c1 + 1 < b1) { wA1 += x1; wB1 += y1; }
              }
            }
            wA0 += __half2float(__low2half(aA0)) + __half2float(__high2half(aA0));
            wB0 += __half2float(__low2half(aB0)) + __half2float(__high2half(aB0));
            wA1 += __half2float(__low2half(aA1)) + __half2float(__high2half(aA1));
            wB1 += __half2float(__low2half(aB1)) + __half2float(__high2half(aB1));
            wA0 += __shfl_xor_sync(FULLM, wA0, 1); wA0 += __shfl_xor_sync(FULLM, wA0, 2);
            wB0 += __shfl_xor_sync(FULLM, wB0, 1); wB0 += __shfl_xor_sync(FULLM, wB0, 2);
            wA1 += __shfl_xor_sync(FULLM, wA1, 1); wA1 += __shfl_xor_sync(FULLM, wA1, 2);
            wB1 += __shfl_xor_sync(FULLM, wB1, 1); wB1 += __shfl_xor_sync(FULLM, wB1, 2);
          }
          push_slot_noflush(sm->sSegCid[s * 64 + 0], wA0, wB0);
          push_slot_noflush(sm->sSegCid[s * 64 + 1], wA1, wB1);
          push_slot_noflush(sm->sSegCid[s * 64 + 2], sa - wA0 - wA1, sb - wB0 - wB1);
        } else {
          const uint8_t *colSeg = sm->sColSeg + s * 64;
          for (int seg = 0; seg < nSeg; ++seg) {
            float wA = 0.f, wB = 0.f;
            if (warp_active) {
              const uint8_t sg = (uint8_t)seg;
#pragma unroll
              for (int p = 0; p < 4; ++p) {
                __half2 hA0, hA1, hB0, hB1;
                unpack_e4m3x4_h2(pf[2 * p], hA0, hA1);
                unpack_e4m3x4_h2(pf[2 * p + 1], hB0, hB1);
                const int c0 = (2 * p) * 8 + 2 * q4;
                if (colSeg[c0]     == sg) { wA += __half2float(__low2half(hA0));  wB += __half2float(__low2half(hB0)); }
                if (colSeg[c0 + 1] == sg) { wA += __half2float(__high2half(hA0)); wB += __half2float(__high2half(hB0)); }
                const int c1 = c0 + 8;
                if (colSeg[c1]     == sg) { wA += __half2float(__low2half(hA1));  wB += __half2float(__low2half(hB1)); }
                if (colSeg[c1 + 1] == sg) { wA += __half2float(__high2half(hA1)); wB += __half2float(__high2half(hB1)); }
              }
              wA += __shfl_xor_sync(FULLM, wA, 1); wA += __shfl_xor_sync(FULLM, wA, 2);
              wB += __shfl_xor_sync(FULLM, wB, 1); wB += __shfl_xor_sync(FULLM, wB, 2);
            }
            const int16_t cid = sm->sSegCid[s * 64 + seg];
            if (!(buf_cnt > 0 && last_cid == (int)cid) && buf_cnt == 16) {
              flush_vsmooth_128(tid, warp, lane, O, sm, A.v_mean_scaled + (size_t)h0 * CKC * DIM, 16, warp_active);
              buf_cnt = 0;
              last_cid = -1;
            }
            push_slot_noflush(cid, wA, wB);
          }
        }
      }

      // Wait for V[lt] ready (K[lt+1] keeps transferring in background during PV!)
      if (lt + 1 < nt_vid_loc) cp_wait<1>(); else cp_wait<0>();
      __syncthreads();

      // 3c. Ping-Pong 8-Reg LDSM-Pipelined FP8 P @ V_res (32 mma.sync.m16n8k32, -8 regs!)
      if (warp_active) {
        uint32_t vr0, vr1, vr2, vr3, wr0, wr1, wr2, wr3;
        ldmatrix_x4_trans(vr0, vr1, vr2, vr3, sV_u32 + (uint32_t)swz128b(vrow0, 0));
        ldmatrix_x4_trans(wr0, wr1, wr2, wr3, sV_u32 + (uint32_t)swz128b(vrow1, 0));
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          uint32_t ve0 = __byte_perm(vr0, vr1, 0x6420), vo0 = __byte_perm(vr0, vr1, 0x7531);
          uint32_t ve1 = __byte_perm(vr2, vr3, 0x6420), vo1 = __byte_perm(vr2, vr3, 0x7531);
          mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                pf[0], pf[1], pf[2], pf[3], ve0, ve1);
          mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                pf[0], pf[1], pf[2], pf[3], vo0, vo1);
          if (d16 + 1 < 8) {
            ldmatrix_x4_trans(vr0, vr1, vr2, vr3, sV_u32 + (uint32_t)swz128b(vrow0, d16 + 1));
          }
          ve0 = __byte_perm(wr0, wr1, 0x6420); vo0 = __byte_perm(wr0, wr1, 0x7531);
          ve1 = __byte_perm(wr2, wr3, 0x6420); vo1 = __byte_perm(wr2, wr3, 0x7531);
          mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                pf[4], pf[5], pf[6], pf[7], ve0, ve1);
          mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                pf[4], pf[5], pf[6], pf[7], vo0, vo1);
          if (d16 + 1 < 8) {
            ldmatrix_x4_trans(wr0, wr1, wr2, wr3, sV_u32 + (uint32_t)swz128b(vrow1, d16 + 1));
          }
        }
      }
      __syncthreads();
      if (lt + 1 < nt_vid_loc) {
        issue_v(ns);  // V[lt+1] loads hidden behind flush_vsmooth_128 + QK[lt+1]!
      }
      // Single post-PV V-Smooth flush when S/pf/hA/hB/vr are ALL DEAD -> 0B spill & overlapped w/ V[lt+1]!
      if (buf_cnt > 0 && (lt + 1 == nt_vid_loc || buf_cnt + sm->sNSeg[ns] > 16)) {
        flush_vsmooth_128(tid, warp, lane, O, sm, A.v_mean_scaled + (size_t)h0 * CKC * DIM, buf_cnt, warp_active);
        buf_cnt = 0;
        last_cid = -1;
      }
    }

    // Epilogue: apply v_res_scale_ch & write contiguous out + lse!
    if (warp_active) {
      const int r0 = warp * 16 + g_id;
      const int r1 = r0 + 8;
      const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
      const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
      const float lseA = (lA > 0.f) ? (mA + __log2f(lA) - ARM4E_PBIAS + sm->sDelta[r0]) : -INFINITY;
      const float lseB = (lB > 0.f) ? (mB + __log2f(lB) - ARM4E_PBIAS + sm->sDelta[r1]) : -INFINITY;
      const float *vsc_h = A.v_res_scale_ch + (size_t)h0 * DIM;

      if constexpr (SPLIT_KV) {
        const size_t sp_rowbase = ((size_t)sm->sMisc[7] * A.H + h0) * A.N + qs;
        float *o0 = A.split_out + (sp_rowbase + r0) * DIM;
        float *o1 = A.split_out + (sp_rowbase + r1) * DIM;
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          const int col = d16 * 16 + 4 * q4;
          float4 sc = *reinterpret_cast<const float4 *>(vsc_h + col);
          if (r0 < qrows0) {
            o0[col + 0] = O[2 * d16][0] * sc.x * invA;
            o0[col + 1] = O[2 * d16 + 1][0] * sc.y * invA;
            o0[col + 2] = O[2 * d16][1] * sc.z * invA;
            o0[col + 3] = O[2 * d16 + 1][1] * sc.w * invA;
          }
          if (r1 < qrows0) {
            o1[col + 0] = O[2 * d16][2] * sc.x * invB;
            o1[col + 1] = O[2 * d16 + 1][2] * sc.y * invB;
            o1[col + 2] = O[2 * d16][3] * sc.z * invB;
            o1[col + 3] = O[2 * d16 + 1][3] * sc.w * invB;
          }
        }
        if (q4 == 0) {
          if (r0 < qrows0) A.split_lse[sp_rowbase + r0] = lseA;
          if (r1 < qrows0) A.split_lse[sp_rowbase + r1] = lseB;
        }
      } else {
        uint16_t *o0 = A.out + (rowbase + r0) * DIM;
        uint16_t *o1 = A.out + (rowbase + r1) * DIM;
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          const int col = d16 * 16 + 4 * q4;
          float4 sc = *reinterpret_cast<const float4 *>(vsc_h + col);
          if (r0 < qrows0) {
            *(uint32_t *)(o0 + col + 0) = pack2_t<IS_BF16>(O[2 * d16][0] * sc.x * invA, O[2 * d16 + 1][0] * sc.y * invA);
            *(uint32_t *)(o0 + col + 2) = pack2_t<IS_BF16>(O[2 * d16][1] * sc.z * invA, O[2 * d16 + 1][1] * sc.w * invA);
          }
          if (r1 < qrows0) {
            *(uint32_t *)(o1 + col + 0) = pack2_t<IS_BF16>(O[2 * d16][2] * sc.x * invB, O[2 * d16 + 1][2] * sc.y * invB);
            *(uint32_t *)(o1 + col + 2) = pack2_t<IS_BF16>(O[2 * d16][3] * sc.z * invB, O[2 * d16 + 1][3] * sc.w * invB);
          }
        }
        if (q4 == 0) {
          if (r0 < qrows0) A.lse[rowbase + r0] = lseA;
          if (r1 < qrows0) A.lse[rowbase + r1] = lseB;
        }
      }
    }
  }
}

// ============================================================================
// KERNEL 2 (Ported from Phase 1): Dense QT=64 BN=64 4-Warp (128T) 3-CTA/SM Exact BF16/FP16 pin_tail Merge!
// SMEM = 16,384 B (sK) + 16,384 B (sV) = 32,768 B EXACT -> 3 CTAs/SM (12 active compute warps/SM, 0B spill!)
// Uses full [H, N, 128] kp/vp at [k_off[CKC-1]..k_off[CKC]) -> ZERO pin_cap truncation (fixes H3-L25)!
// ============================================================================
template <bool IS_BF16, bool USE_EXPCAST>
__global__ __launch_bounds__(128, 3)
void attn_pin_tail_merge_dense_q64_3cta_arm4e(
    const uint16_t *__restrict__ q,
    const uint16_t *__restrict__ kp_pin,
    const uint16_t *__restrict__ vp_pin,
    const int *__restrict__ qperm,
    const int *__restrict__ k_off,
    uint16_t *__restrict__ out,
    float *__restrict__ lse,
    int H, int N) {

  constexpr int BNP = 64;
  constexpr int PKBLK = BNP * 64;   // 4,096 uint16 = 8,192 B
  constexpr int PKSTG = BNP * 128;  // 8,192 uint16 = 16,384 B

  const int h = blockIdx.y;
  const int qstart = blockIdx.x * 64;
  const int qrows = (qstart + 64 <= N) ? 64 : (N - qstart);
  if (qrows <= 0) return;

  const int *koh = k_off + (size_t)h * (CKC + 1);
  const int pin_start_k = koh[CKC - 1];
  const int pin_len = koh[CKC] - pin_start_k;
  if (pin_len <= 0) return;
  const int n_tiles = (pin_len + BNP - 1) / BNP;
  const size_t rowbase = (size_t)h * N + qstart;

  extern __shared__ __align__(128) uint8_t smem_pin_3cta[];
  uint16_t *sK = reinterpret_cast<uint16_t *>(smem_pin_3cta);  // 16,384 B
  uint16_t *sV = sK + PKSTG;                                   // 16,384 B (total 32,768 B exact!)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;

  const int ld_r0 = tid >> 4;  // 0..7
  const int ld_cc = tid & 15;  // 0..15
  const int ld_db = ld_cc >> 3;
  const int ld_c8 = ld_cc & 7;
  const uint32_t sK_ld_u32 = (uint32_t)__cvta_generic_to_shared(sK + ld_db * PKBLK);
  const uint32_t sV_ld_u32 = (uint32_t)__cvta_generic_to_shared(sV + ld_db * PKBLK);
  uint16_t *sK_ld_ptr = sK + ld_db * PKBLK;
  uint16_t *sV_ld_ptr = sV + ld_db * PKBLK;

  // 1. Load 64 Q rows into sK via all 128 threads (8 iters/thread!)
  const uint16_t *qh_col = q + (size_t)h * N * DIM + ld_cc * 8;
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int r = u * 8 + ld_r0;
    const uint32_t dst = sK_ld_u32 + (uint32_t)swz64(r, ld_c8) * 2u;
    if (r < qrows) {
      const int orig = qperm[rowbase + r];
      cp16_full_t<true>(dst, qh_col + (size_t)orig * DIM);
    } else {
      *reinterpret_cast<uint4 *>(sK_ld_ptr + swz64(r, ld_c8)) = make_uint4(0, 0, 0, 0);
    }
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;
  const bool warp_active = (warp * 16 < qrows);
  uint32_t Qf[8][4];
  if (warp_active) {
    const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
    const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
    for (int k8 = 0; k8 < 8; ++k8) {
      ldmatrix_x4(Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3],
                  (uint32_t)__cvta_generic_to_shared(
                      sK + (k8 >> 2) * PKBLK + swz64(qrow_w, (k8 & 3) * 2 + qcol_off)));
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float2 f = unpack2_t<IS_BF16>(Qf[k8][r]);
        Qf[k8][r] = pack2_t<IS_BF16>(f.x * qk_scale, f.y * qk_scale);
      }
    }
  }
  __syncthreads();

  const uint16_t *kph = kp_pin + ((size_t)h * N + pin_start_k) * DIM + ld_cc * 8;
  const uint16_t *vph = vp_pin + ((size_t)h * N + pin_start_k) * DIM + ld_cc * 8;

  auto issue_k = [&](int t) {
    const int k0 = t * BNP;
    if (k0 + BNP <= pin_len) {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int r = u * 8 + ld_r0;
        cp16_full_t<true>(sK_ld_u32 + (uint32_t)swz64(r, ld_c8) * 2u,
                          kph + (size_t)(k0 + r) * DIM);
      }
    } else {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int r = u * 8 + ld_r0;
        if (k0 + r < pin_len) {
          cp16_full_t<true>(sK_ld_u32 + (uint32_t)swz64(r, ld_c8) * 2u,
                            kph + (size_t)(k0 + r) * DIM);
        } else {
          *reinterpret_cast<uint4 *>(sK_ld_ptr + swz64(r, ld_c8)) = make_uint4(0, 0, 0, 0);
        }
      }
    }
    cp_commit();
  };

  auto issue_v = [&](int t) {
    const int k0 = t * BNP;
    if (k0 + BNP <= pin_len) {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int r = u * 8 + ld_r0;
        cp16_full_t<true>(sV_ld_u32 + (uint32_t)swz64_V(r, ld_c8) * 2u,
                          vph + (size_t)(k0 + r) * DIM);
      }
    } else {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int r = u * 8 + ld_r0;
        if (k0 + r < pin_len) {
          cp16_full_t<true>(sV_ld_u32 + (uint32_t)swz64_V(r, ld_c8) * 2u,
                            vph + (size_t)(k0 + r) * DIM);
        } else {
          *reinterpret_cast<uint4 *>(sV_ld_ptr + swz64_V(r, ld_c8)) = make_uint4(0, 0, 0, 0);
        }
      }
    }
    cp_commit();
  };

  float O[16][4];
#pragma unroll
  for (int d = 0; d < 16; ++d) {
    O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
  }
  float mA = -1e30f, mB = -1e30f;
  float lA = 0.f, lB = 0.f;

  const int k_r0 = ((mat >> 1) << 3) + r8;
  const int k_c0 = mat & 1;
  const int v_r0 = ((mat & 1) << 3) + r8;
  const int v_c0 = (mat >> 1);
  const uint32_t sK_u32 = (uint32_t)__cvta_generic_to_shared(sK);
  const uint32_t ka0 = sK_u32 + (uint32_t)swz64(k_r0, 0 + k_c0) * 2u;
  const uint32_t ka1 = sK_u32 + (uint32_t)swz64(k_r0, 2 + k_c0) * 2u;
  const uint32_t ka2 = sK_u32 + (uint32_t)swz64(k_r0, 4 + k_c0) * 2u;
  const uint32_t ka3 = sK_u32 + (uint32_t)swz64(k_r0, 6 + k_c0) * 2u;
  const uint32_t sV_u32 = (uint32_t)__cvta_generic_to_shared(sV);
  const uint32_t va0 = sV_u32 + (uint32_t)swz64_V(v_r0, 0 + v_c0) * 2u;
  const uint32_t va1 = sV_u32 + (uint32_t)swz64_V(v_r0, 2 + v_c0) * 2u;
  const uint32_t va2 = sV_u32 + (uint32_t)swz64_V(v_r0, 4 + v_c0) * 2u;
  const uint32_t va3 = sV_u32 + (uint32_t)swz64_V(v_r0, 6 + v_c0) * 2u;

  issue_k(0);
  issue_v(0);

#pragma unroll 1
  for (int lt = 0; lt < n_tiles; ++lt) {
    cp_wait<1>();
    __syncthreads();

    float S[8][4];
    if (warp_active) {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f;
      }
      uint32_t kc[2][4];
      ldmatrix_x4(kc[0][0], kc[0][1], kc[0][2], kc[0][3], ka0);
#pragma unroll
      for (int idx = 0; idx < 32; ++idx) {
        const int cur = idx & 1, nxt = cur ^ 1;
        const int k8 = idx >> 2, n16 = idx & 3;
        if (idx + 1 < 32) {
          const int nk8 = (idx + 1) >> 2, nn16 = (idx + 1) & 3;
          const uint32_t kb = ((nk8 & 3) == 0) ? ka0 : (((nk8 & 3) == 1) ? ka1 : (((nk8 & 3) == 2) ? ka2 : ka3));
          const uint32_t kimm = (uint32_t)((nk8 >> 2) * (PKBLK * 2) + nn16 * (16 * 64 * 2));
          ldmatrix_x4(kc[nxt][0], kc[nxt][1], kc[nxt][2], kc[nxt][3], kb + kimm);
        }
        mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                    Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kc[cur][0], kc[cur][1]);
        mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                    Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kc[cur][2], kc[cur][3]);
      }
    }
    __syncthreads();
    if (lt + 1 < n_tiles) issue_k(lt + 1);

    uint32_t Pf[4][4];
    if (warp_active) {
      const int k0 = lt * BNP;
      float tmaxA = -1e30f, tmaxB = -1e30f;
      if (k0 + BNP <= pin_len) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          tmaxA = fmaxf(tmaxA, fmaxf(S[n][0], S[n][1]));
          tmaxB = fmaxf(tmaxB, fmaxf(S[n][2], S[n][3]));
        }
      } else {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          int c0 = k0 + n * 8 + 2 * q4;
          if (c0 >= pin_len) { S[n][0] = -1e30f; S[n][2] = -1e30f; }
          if (c0 + 1 >= pin_len) { S[n][1] = -1e30f; S[n][3] = -1e30f; }
          tmaxA = fmaxf(tmaxA, fmaxf(S[n][0], S[n][1]));
          tmaxB = fmaxf(tmaxB, fmaxf(S[n][2], S[n][3]));
        }
      }
      tmaxA = fmaxf(tmaxA, __shfl_xor_sync(FULLM, tmaxA, 1));
      tmaxA = fmaxf(tmaxA, __shfl_xor_sync(FULLM, tmaxA, 2));
      tmaxB = fmaxf(tmaxB, __shfl_xor_sync(FULLM, tmaxB, 1));
      tmaxB = fmaxf(tmaxB, __shfl_xor_sync(FULLM, tmaxB, 2));

      if (__any_sync(FULLM, (tmaxA > mA) | (tmaxB > mB))) {
        if (tmaxA > mA) {
          const float nmA = tmaxA + ARM4E_MMARGIN;
          const float alphaA = (mA > -1e29f) ? ex2_approx(mA - nmA) : 0.0f;
          lA *= alphaA;
#pragma unroll
          for (int d = 0; d < 16; ++d) { O[d][0] *= alphaA; O[d][1] *= alphaA; }
          mA = nmA;
        }
        if (tmaxB > mB) {
          const float nmB = tmaxB + ARM4E_MMARGIN;
          const float alphaB = (mB > -1e29f) ? ex2_approx(mB - nmB) : 0.0f;
          lB *= alphaB;
#pragma unroll
          for (int d = 0; d < 16; ++d) { O[d][2] *= alphaB; O[d][3] *= alphaB; }
          mB = nmB;
        }
      }

      float sA = 0.0f, sB = 0.0f;
      const float ecBiasA = 12599162.41f - 128.0f * mA;
      const float ecBiasB = 12599162.41f - 128.0f * mB;
      auto pin_expA = [&](float x) -> float {
        if constexpr (USE_EXPCAST) return tail_expcast_f32(x, ecBiasA);
        else return ex2_approx(x - mA);
      };
      auto pin_expB = [&](float x) -> float {
        if constexpr (USE_EXPCAST) return tail_expcast_f32(x, ecBiasB);
        else return ex2_approx(x - mB);
      };
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float p00 = pin_expA(S[2 * k][0]);
        float p01 = pin_expA(S[2 * k][1]);
        float p02 = pin_expB(S[2 * k][2]);
        float p03 = pin_expB(S[2 * k][3]);
        float p10 = pin_expA(S[2 * k + 1][0]);
        float p11 = pin_expA(S[2 * k + 1][1]);
        float p12 = pin_expB(S[2 * k + 1][2]);
        float p13 = pin_expB(S[2 * k + 1][3]);
        sA += (p00 + p01) + (p10 + p11);
        sB += (p02 + p03) + (p12 + p13);
        Pf[k][0] = pack2_t<IS_BF16>(p00, p01);
        Pf[k][1] = pack2_t<IS_BF16>(p02, p03);
        Pf[k][2] = pack2_t<IS_BF16>(p10, p11);
        Pf[k][3] = pack2_t<IS_BF16>(p12, p13);
      }
      sA += __shfl_xor_sync(FULLM, sA, 1); sA += __shfl_xor_sync(FULLM, sA, 2);
      sB += __shfl_xor_sync(FULLM, sB, 1); sB += __shfl_xor_sync(FULLM, sB, 2);
      lA += sA; lB += sB;
    }

    if (lt + 1 < n_tiles) cp_wait<1>(); else cp_wait<0>();
    __syncthreads();

    if (warp_active) {
      uint32_t vc[2][4];
      ldmatrix_x4_trans(vc[0][0], vc[0][1], vc[0][2], vc[0][3], va0);
#pragma unroll
      for (int idx = 0; idx < 32; ++idx) {
        const int cur = idx & 1, nxt = cur ^ 1;
        const int k16 = idx >> 3, d8 = idx & 7;
        if (idx + 1 < 32) {
          const int nk16 = (idx + 1) >> 3, nd8 = (idx + 1) & 7;
          const uint32_t vb = ((nd8 & 3) == 0) ? va0 : (((nd8 & 3) == 1) ? va1 : (((nd8 & 3) == 2) ? va2 : va3));
          const uint32_t vimm = (uint32_t)((nd8 >> 2) * (PKBLK * 2) + nk16 * (16 * 64 * 2));
          ldmatrix_x4_trans(vc[nxt][0], vc[nxt][1], vc[nxt][2], vc[nxt][3], vb + vimm);
        }
        mma_m16n8k16_f32_t<IS_BF16>(O[2 * d8][0], O[2 * d8][1], O[2 * d8][2], O[2 * d8][3],
                                    Pf[k16][0], Pf[k16][1], Pf[k16][2], Pf[k16][3], vc[cur][0], vc[cur][1]);
        mma_m16n8k16_f32_t<IS_BF16>(O[2 * d8 + 1][0], O[2 * d8 + 1][1], O[2 * d8 + 1][2], O[2 * d8 + 1][3],
                                    Pf[k16][0], Pf[k16][1], Pf[k16][2], Pf[k16][3], vc[cur][2], vc[cur][3]);
      }
    }
    __syncthreads();
    if (lt + 1 < n_tiles) issue_v(lt + 1);
  }

  // Exact log-sum-exp merge with video out/lse!
  if (warp_active) {
    const int r0 = warp * 16 + gid;
    const int r1 = r0 + 8;
    const float lse_vA = (r0 < qrows) ? lse[rowbase + r0] : -INFINITY;
    const float lse_vB = (r1 < qrows) ? lse[rowbase + r1] : -INFINITY;

    const float mxA = fmaxf(lse_vA, mA);
    const float wvA = (lse_vA > -1e29f) ? ex2_approx(lse_vA - mxA) : 0.0f;
    const float epA = (mA > -1e29f) ? ex2_approx(mA - mxA) : 0.0f;
    const float wpA = lA * epA;
    const float invA = (wvA + wpA > 0.0f) ? (1.0f / (wvA + wpA)) : 0.0f;

    const float mxB = fmaxf(lse_vB, mB);
    const float wvB = (lse_vB > -1e29f) ? ex2_approx(lse_vB - mxB) : 0.0f;
    const float epB = (mB > -1e29f) ? ex2_approx(mB - mxB) : 0.0f;
    const float wpB = lB * epB;
    const float invB = (wvB + wpB > 0.0f) ? (1.0f / (wvB + wpB)) : 0.0f;

    uint16_t *o0 = out + (rowbase + r0) * DIM;
    uint16_t *o1 = out + (rowbase + r1) * DIM;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const int col = d * 8 + 2 * q4;
      if (r0 < qrows) {
        float2 ov = unpack2_t<IS_BF16>(*(const uint32_t *)(o0 + col));
        float n0 = (ov.x * wvA + O[d][0] * epA) * invA;
        float n1 = (ov.y * wvA + O[d][1] * epA) * invA;
        *(uint32_t *)(o0 + col) = pack2_t<IS_BF16>(n0, n1);
      }
      if (r1 < qrows) {
        float2 ov = unpack2_t<IS_BF16>(*(const uint32_t *)(o1 + col));
        float n0 = (ov.x * wvB + O[d][2] * epB) * invB;
        float n1 = (ov.y * wvB + O[d][3] * epB) * invB;
        *(uint32_t *)(o1 + col) = pack2_t<IS_BF16>(n0, n1);
      }
    }
    if (q4 == 0) {
      if (r0 < qrows) lse[rowbase + r0] = (wvA + wpA > 0.0f) ? (mxA + __log2f(wvA + wpA)) : -INFINITY;
      if (r1 < qrows) lse[rowbase + r1] = (wvB + wpB > 0.0f) ? (mxB + __log2f(wvB + wpB)) : -INFINITY;
    }
  }
}

__device__ __forceinline__ void refill_clu32_warp_idx(
    int lane, const uint32_t *sUb, const int *koh,
    int *sCluSt, int *sCluEnd, int &c_cur, int &cum_end) {
  int c = c_cur, cum = cum_end, n_filled = 0, w = c >> 5;
  while (n_filled < 32 && w < 64) {
    uint32_t bw = (w + lane < 64) ? sUb[w + lane] : 0u;
    if (lane == 0) bw &= (~0u << (c & 31));
    int cnt = __popc(bw), ex = cnt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int y = __shfl_up_sync(FULLM, ex, d);
      if (lane >= d) ex += y;
    }
    int tot = __shfl_sync(FULLM, ex, 31);
    int idx = n_filled + (ex - cnt);
    uint32_t tmp = bw;
    while (tmp && idx < 32) {
      int bit = __ffs(tmp) - 1;
      sCluSt[idx] = ((w + lane) << 5) + bit;
      idx++;
      tmp &= tmp - 1;
    }
    __syncwarp();
    if (n_filled + tot >= 32) {
      c = sCluSt[31] + 1;
      n_filled = 32;
      break;
    } else {
      n_filled += tot;
      w += 32;
      c = w << 5;
    }
  }
  int st = 0, sz = 0;
  if (lane < n_filled) {
    int cc = sCluSt[lane];
    st = __ldg(koh + cc);
    sz = __ldg(koh + cc + 1) - st;
  }
  int ex = sz;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int y = __shfl_up_sync(FULLM, ex, d);
    if (lane >= d) ex += y;
  }
  if (lane < n_filled) {
    sCluSt[lane] = st - (cum + ex - sz);
    sCluEnd[lane] = cum + ex;
  } else {
    sCluSt[lane] = 0;
    sCluEnd[lane] = 0x3fffffff;
  }
  c_cur = __shfl_sync(FULLM, c, 0);
  cum_end = cum + __shfl_sync(FULLM, ex, 31);
  __syncwarp();
}

// ============================================================================
// KERNEL 2A (V4-WS): 192T (4 Compute + 2 Producer) 2-CTA/SM Double-Buffered K+V
// Per-Head V-Smooth (+mu_v[h] in epilogue -> ZERO inner-loop V-Smooth overhead!)
// SMEM = 35.3 KiB <= 49,152 B -> 2 CTAs/SM, 0B spill, ZERO __syncthreads() in loop!
// ============================================================================
#define ARM4E_V4_WS_THREADS 192

struct alignas(128) Arm4eV4WsSmem {
  uint8_t  sK[2 * ARM4E_STG];        // 16,384 B (double-buffered K; aliased w/ Q_bf16[64,128] in prologue)
  uint8_t  sV[2 * ARM4E_STG];        // 16,384 B (double-buffered V; sV[0] aliased w/ sQ_fp8[64,128] in prologue)
  float2   sKSc[2 * ARM4E_BN];       //  1,024 B (double-buffered pre-divided float2(ks0/ks1, ks1))
  float    sQSc0[ARM4E_QT];          //    256 B
  float    sQSc1[ARM4E_QT];          //    256 B
  float    sDelta[ARM4E_QT];         //    256 B
  uint32_t sUb[64];                  //    256 B
  int      sCluSt[32];               //    128 B
  int      sCluEnd[32];              //    128 B
  uint64_t mbar[10];                 //     80 B (0,1=kf; 2,3=ke; 4,5=vf; 6,7=ve; 8=qf; 9=qd)
  int      sMisc[16];                //     64 B
};
static_assert(sizeof(Arm4eV4WsSmem) <= 49152, "Arm4eV4WsSmem must fit 48 KiB for 2 CTAs/SM on SM120");

template <bool IS_BF16, bool USE_CA, bool SPLIT_KV, bool QK_1X64>
__global__ __launch_bounds__(ARM4E_V4_WS_THREADS, 2)
void attn_kernel_sm120_fp8_arm4e_v4_ws(const Arm4eArgs A) {
  extern __shared__ __align__(128) uint8_t smem_arm4e[];
  Arm4eV4WsSmem *sm = reinterpret_cast<Arm4eV4WsSmem *>(smem_arm4e);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool has_pin_cfg = (A.pin_tail > 0 && A.kp_pin != nullptr && A.vp_pin != nullptr);
  const int C_vid = has_pin_cfg ? (CKC - 1) : CKC;

  if (tid == 0) {
    mbar_init(&sm->mbar[0], 64);   // k_full[0]
    mbar_init(&sm->mbar[1], 64);   // k_full[1]
    mbar_init(&sm->mbar[2], 128);  // k_empty[0]
    mbar_init(&sm->mbar[3], 128);  // k_empty[1]
    mbar_init(&sm->mbar[4], 64);   // v_full[0]
    mbar_init(&sm->mbar[5], 64);   // v_full[1]
    mbar_init(&sm->mbar[6], 128);  // v_empty[0]
    mbar_init(&sm->mbar[7], 128);  // v_empty[1]
    mbar_init(&sm->mbar[8], 64);   // q_full
    mbar_init(&sm->mbar[9], 128);  // q_done
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
  }
  __syncthreads();

  uint32_t ph = 0u;

  while (true) {
    __syncthreads();
    if (tid == 0) {
      int ti = atomicAdd(&A.counters[1], 1);
      sm->sMisc[0] = ti;
      if (ti < A.counters[0]) {
        int4 tk = A.tasks[ti];
        const int h_id = SPLIT_KV ? (tk.x & 0xffff) : tk.x;
        const int sp_id = SPLIT_KV ? (tk.x >> 16) : 0;
        const int qc = tk.y;
        const int kl_tot = A.kv_lens[(size_t)h_id * A.CQ + qc];
        int pin_len = 0;
        if (has_pin_cfg && kl_tot > 0) {
          const uint8_t *ubr = A.ub + ((size_t)h_id * A.CQ + qc) * (CKC / 8);
          if ((ubr[(CKC - 1) >> 3] >> ((CKC - 1) & 7)) & 1u) {
            const int *koh = A.k_off + (size_t)h_id * (CKC + 1);
            pin_len = koh[CKC] - koh[CKC - 1];
            if (pin_len > kl_tot) pin_len = kl_tot;
          }
        }
        const int kl_vid = kl_tot - pin_len;
        const int nt_vid = (kl_vid + ARM4E_BN - 1) / ARM4E_BN;
        const int v_beg = SPLIT_KV ? ((nt_vid * sp_id) / A.split_kv) : 0;
        const int v_end = SPLIT_KV ? ((nt_vid * (sp_id + 1)) / A.split_kv) : nt_vid;
        sm->sMisc[1] = h_id;
        sm->sMisc[2] = tk.z;
        sm->sMisc[3] = tk.w;
        sm->sMisc[4] = kl_vid;
        sm->sMisc[5] = qc;
        sm->sMisc[6] = sp_id;
        sm->sMisc[7] = v_beg;
        sm->sMisc[8] = v_end - v_beg;
      }
    }
    __syncthreads();
    if (sm->sMisc[0] >= A.counters[0]) break;

    const int h0 = sm->sMisc[1];
    const int qs = sm->sMisc[2];
    const int qrows0 = sm->sMisc[3];
    const int kl_vid = sm->sMisc[4];
    const int qc = sm->sMisc[5];
    const int v_beg = sm->sMisc[7];
    const int nt_vid_loc = sm->sMisc[8];
    const size_t rowbase = (size_t)h0 * A.N + qs;

    if (nt_vid_loc <= 0) {
      if (warp < 4) {
        if constexpr (SPLIT_KV) {
          const size_t sp_rowbase = ((size_t)sm->sMisc[6] * A.H + h0) * A.N + qs;
          for (int i = tid; i < qrows0 * DIM; i += 128)
            A.split_out[(sp_rowbase + (i >> 7)) * DIM + (i & 127)] = 0.f;
          for (int r = tid; r < qrows0; r += 128)
            A.split_lse[sp_rowbase + r] = -INFINITY;
        } else {
          for (int i = tid; i < qrows0 * 64; i += 128)
            ((uint32_t *)(A.out + (rowbase + (i >> 6)) * DIM))[i & 63] = 0u;
          for (int r = tid; r < qrows0; r += 128)
            A.lse[rowbase + r] = -INFINITY;
        }
      }
      continue;
    }

    if (warp >= 4) {
      // ================== PRODUCER WARPS (4 & 5, 64T) ==================
      const int pw = warp - 4;          // 0 -> rows 0..31, 1 -> rows 32..63
      const int row_base_w = pw * 32;
      const int ld_cc16 = lane & 15, ld_r0_16 = lane >> 4;
      const int ld_cc8 = lane & 7, ld_r0_8 = lane >> 3;  // 4 rows/step -> 8 steps = 32 rows!
      const uint32_t sK_base = (uint32_t)__cvta_generic_to_shared(sm->sK);
      const uint32_t sV_base = (uint32_t)__cvta_generic_to_shared(sm->sV);

      // 1. Load Q [64, 128] BF16/FP16 into sm->sK (16 KiB)
      {
        const uint16_t *qh_col = A.q + (size_t)h0 * A.N * DIM + ld_cc16 * 8;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          const int r = row_base_w + u * 2 + ld_r0_16;
          const int rr = (r < qrows0) ? r : 0;
          const int orig = A.qperm[rowbase + rr];
          cp16(sK_base + (uint32_t)((r * DIM + ld_cc16 * 8) * 2),
               qh_col + (size_t)orig * DIM, (r < qrows0) ? 16 : 0);
        }
        cp_mbar_arrive(&sm->mbar[8]);
      }

      // 2. Load sUb[64] in parallel + mask off pin bit if BF16 pin_tail is active
      {
        uint32_t ubw = ((const uint32_t *)A.ub)[((size_t)h0 * A.CQ + qc) * 64 + row_base_w + lane];
        if (has_pin_cfg && (row_base_w + lane == (CKC - 1) >> 5)) {
          ubw &= ~(1u << ((CKC - 1) & 31));
        }
        sm->sUb[row_base_w + lane] = ubw;
      }
      bar_sync_prod64();

      const int *koh = A.k_off + (size_t)h0 * (CKC + 1);
      const float2 *ksc_h = A.k_scale + (size_t)h0 * A.N;
      const uint8_t *kp_h = A.kp_fp8 + (size_t)h0 * A.N * DIM + ld_cc8 * 16;
      const uint8_t *vp_h = A.vp_fp8 + (size_t)h0 * A.N * DIM + ld_cc8 * 16;

      int c_cur = 0, cum_end = 0, c_idx = 0;
      auto refill_both = [&]() {
        bar_sync_prod64();
        if (pw == 0) {
          refill_clu32_warp_idx(lane, sm->sUb, koh, sm->sCluSt, sm->sCluEnd, c_cur, cum_end);
          if (lane == 0) { sm->sMisc[9] = c_cur; sm->sMisc[10] = cum_end; }
        }
        bar_sync_prod64();
        c_cur = sm->sMisc[9];
        cum_end = sm->sMisc[10];
        c_idx = 0;
      };

      if constexpr (SPLIT_KV) {
        const int skip_to = v_beg * ARM4E_BN;
        while (cum_end <= skip_to && cum_end < kl_vid) {
          refill_both();
        }
      }

      // Wait for consumers to finish quantizing Q out of sK/sV[0]
      mbar_wait(&sm->mbar[9], (ph >> 9) & 1u); ph ^= (1u << 9);

      // Compute 32-row gidx for this producer warp (with contiguous-cluster fast path!)
      auto compute_gidx = [&](int tile_base, int &g_out, int &contig_g0) {
        int tile_end = tile_base + ARM4E_BN;
        if (tile_end > kl_vid) tile_end = kl_vid;
        const int t_lane = tile_base + row_base_w + lane;
        contig_g0 = -1;
        if (tile_end <= cum_end) {
          while (c_idx < 31 && sm->sCluEnd[c_idx] <= tile_base) ++c_idx;
          int hc = c_idx;
          const int half_lo = tile_base + row_base_w;
          int half_hi = half_lo + 32;
          if (half_hi > kl_vid) half_hi = kl_vid;
          while (hc < 31 && sm->sCluEnd[hc] <= half_lo) ++hc;
          if (half_hi <= sm->sCluEnd[hc] && half_lo < kl_vid) {
            const int st = sm->sCluSt[hc];
            contig_g0 = st + half_lo;
            g_out = (t_lane < kl_vid) ? (st + t_lane) : -1;
          } else {
            g_out = (t_lane < kl_vid) ? (sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane) : -1;
          }
        } else {
          g_out = -1;
          if (t_lane < cum_end && t_lane < kl_vid) {
            g_out = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane;
          }
          while (cum_end < tile_end) {
            const int prev_end = cum_end;
            refill_both();
            if (t_lane >= prev_end && t_lane < cum_end && t_lane < kl_vid) {
              g_out = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane;
            }
          }
        }
      };

#pragma unroll 1
      for (int lt = 0; lt < nt_vid_loc; ++lt) {
        const int s = lt & 1;
        const int tile_base = (v_beg + lt) * ARM4E_BN;
        int g_lane, contig_g0;
        compute_gidx(tile_base, g_lane, contig_g0);

        // Wait for sK[s] & sKSc[s] to be free before writing!
        if (lt >= 2) {
          mbar_wait(&sm->mbar[2 + s], (ph >> (2 + s)) & 1u); ph ^= (1u << (2 + s));
        }
        if constexpr (QK_1X64) {
          sm->sKSc[s * ARM4E_BN + row_base_w + lane] =
              (g_lane >= 0) ? __ldg(ksc_h + g_lane) : make_float2(0.f, 1.f);
        } else {
          const float *ksc_f = reinterpret_cast<const float *>(A.k_scale) + (size_t)h0 * A.N;
          reinterpret_cast<float *>(sm->sKSc)[s * ARM4E_BN + row_base_w + lane] =
              (g_lane >= 0) ? __ldg(ksc_f + g_lane) : 1.f;
        }

        const uint32_t sk_dst = sK_base + (uint32_t)(s * ARM4E_STG);
        if (contig_g0 >= 0 && tile_base + row_base_w + 32 <= kl_vid) {
          const uint8_t *src0 = kp_h + (size_t)(contig_g0 + ld_r0_8) * DIM;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r = row_base_w + u * 4 + ld_r0_8;
            cp16_full_t<USE_CA>(sk_dst + (uint32_t)swz128b(r, ld_cc8), src0 + (size_t)(u * 4) * DIM);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r_loc = u * 4 + ld_r0_8;
            const int g = __shfl_sync(FULLM, g_lane, r_loc);
            cp16_t<USE_CA>(sk_dst + (uint32_t)swz128b(row_base_w + r_loc, ld_cc8),
                           kp_h + (g >= 0 ? (size_t)g * DIM : 0), g >= 0 ? 16 : 0);
          }
        }
        cp_mbar_arrive(&sm->mbar[s]);

        // Wait for sV[s] to be free before writing!
        if (lt >= 2) {
          mbar_wait(&sm->mbar[6 + s], (ph >> (6 + s)) & 1u); ph ^= (1u << (6 + s));
        }
        const uint32_t sv_dst = sV_base + (uint32_t)(s * ARM4E_STG);
        if (contig_g0 >= 0 && tile_base + row_base_w + 32 <= kl_vid) {
          const uint8_t *src0 = vp_h + (size_t)(contig_g0 + ld_r0_8) * DIM;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r = row_base_w + u * 4 + ld_r0_8;
            cp16_full_t<USE_CA>(sv_dst + (uint32_t)swz128b(r, ld_cc8), src0 + (size_t)(u * 4) * DIM);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r_loc = u * 4 + ld_r0_8;
            const int g = __shfl_sync(FULLM, g_lane, r_loc);
            cp16_t<USE_CA>(sv_dst + (uint32_t)swz128b(row_base_w + r_loc, ld_cc8),
                           vp_h + (g >= 0 ? (size_t)g * DIM : 0), g >= 0 ? 16 : 0);
          }
        }
        cp_mbar_arrive(&sm->mbar[4 + s]);
      }

      // Drain remaining empty signals so mbarrier phases stay 100% synced across persistent tasks!
      const int drain = (nt_vid_loc < 2) ? nt_vid_loc : 2;
      for (int d = 0; d < drain; ++d) {
        const int s = (nt_vid_loc - drain + d) & 1;
        mbar_wait(&sm->mbar[2 + s], (ph >> (2 + s)) & 1u); ph ^= (1u << (2 + s));
        mbar_wait(&sm->mbar[6 + s], (ph >> (6 + s)) & 1u); ph ^= (1u << (6 + s));
      }
    } else {
      // ================== CONSUMER WARPS (0..3, 128T) ==================
      const int g_id = lane >> 2;
      const int q4 = lane & 3;
      const int mat = lane >> 3;
      const int r8 = lane & 7;
      const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;
      const int krow_lo = ((mat >> 1) << 3) + r8;
      const int cc_off = mat & 1;
      const int vrow0 = mat * 8 + r8;
      const int vrow1 = 32 + vrow0;
      const uint32_t sK_u32 = (uint32_t)__cvta_generic_to_shared(sm->sK);
      const uint32_t sV_u32 = (uint32_t)__cvta_generic_to_shared(sm->sV);

      mbar_wait(&sm->mbar[8], (ph >> 8) & 1u); ph ^= (1u << 8);

      // Quantize Q from sK -> sV[0] -> load Qf[4][4] into regs
      uint32_t Qf[4][4];
      {
        const float4 mu4 = *reinterpret_cast<const float4 *>(A.mu_k + (size_t)h0 * DIM + lane * 4);
        const uint16_t *sQ_bf16 = reinterpret_cast<const uint16_t *>(sm->sK);
        uint8_t *sQ_fp8 = sm->sV;
        const int q_cc = lane >> 2;
        const int q_bo = (lane & 3) << 2;
        for (int rl = 0; rl < 16; ++rl) {
          const int r = warp * 16 + rl;
          uint32_t q4b = 0u;
          if (r < qrows0) {
            uint2 v = *reinterpret_cast<const uint2 *>(sQ_bf16 + r * DIM + lane * 4);
            float2 f0 = unpack2_t<IS_BF16>(v.x);
            float2 f1 = unpack2_t<IS_BF16>(v.y);
            float dot = f0.x * mu4.x + f0.y * mu4.y + f1.x * mu4.z + f1.y * mu4.w;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(FULLM, dot, m);
            if (A.use_fwht) {
              fwht128_warp_attn(f0.x, f0.y, f1.x, f1.y, lane);
            }
            const float qk_sc_eff = A.use_fwht ? (qk_scale * (1.0f / 128.0f)) : qk_scale;
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            if constexpr (!QK_1X64) {
              am = fmaxf(am, __shfl_xor_sync(FULLM, am, 16));
            }
            am = fmaxf(am, __shfl_xor_sync(FULLM, am, 8));
            am = fmaxf(am, __shfl_xor_sync(FULLM, am, 4));
            am = fmaxf(am, __shfl_xor_sync(FULLM, am, 2));
            am = fmaxf(am, __shfl_xor_sync(FULLM, am, 1));
            float qs_r = fmaxf(am * (1.0f / 448.0f), 1e-6f);
            float inv = 1.0f / qs_r;
            q4b = cvt_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
            if constexpr (QK_1X64) {
              float qs_hi = __shfl_sync(FULLM, qs_r, 16);
              if (lane == 0) {
                sm->sQSc0[r] = qs_r / qs_hi;
                sm->sQSc1[r] = qs_hi * qk_sc_eff;
                sm->sDelta[r] = dot * qk_scale;
              }
            } else {
              if (lane == 0) {
                sm->sQSc1[r] = qs_r * qk_sc_eff;
                sm->sDelta[r] = dot * qk_scale;
              }
            }
          } else if (lane == 0) {
            sm->sQSc0[r] = 1.0f;
            sm->sQSc1[r] = qk_scale;
            sm->sDelta[r] = 0.0f;
          }
          *reinterpret_cast<uint32_t *>(sQ_fp8 + swz128b(r, q_cc) + q_bo) = q4b;
        }
        __syncwarp();
        const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
        const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          ldmatrix_x4(Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3],
                      (uint32_t)__cvta_generic_to_shared(sQ_fp8 + swz128b(qrow_w, k32 * 2 + qcol_off)));
        }
      }
      mbar_arrive(&sm->mbar[9]);  // Release sK/sV to Producers!

      const int rA_g = warp * 16 + g_id;
      const float qscA1 = sm->sQSc1[rA_g];
      const float qscB1 = sm->sQSc1[rA_g + 8];
      const float inv_qscA1 = 1.0f / qscA1, inv_qscB1 = 1.0f / qscB1;
      const float qscA1_x8 = qscA1 * 8.0f, qscB1_x8 = qscB1 * 8.0f;
      const float marginA = ARM4E_MMARGIN * inv_qscA1, marginB = ARM4E_MMARGIN * inv_qscB1;
      const float cut_offA = 14.95f * inv_qscA1, cut_offB = 14.95f * inv_qscB1;
      const bool warp_active = ((warp << 4) < qrows0);

      float O[16][4];
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
      }
      float mA = -1e30f, mB = -1e30f;
      float lA = 0.f, lB = 0.f;

#pragma unroll 1
      for (int lt = 0; lt < nt_vid_loc; ++lt) {
        const int s = lt & 1;
        mbar_wait(&sm->mbar[s], (ph >> s) & 1u); ph ^= (1u << s);

        const uint32_t sKs = sK_u32 + (uint32_t)(s * ARM4E_STG);
        const float2 *sKscs = sm->sKSc + s * ARM4E_BN;
        float S[8][4];
        uint32_t pf[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

        if (warp_active) {
#pragma unroll
          for (int n = 0; n < 8; ++n) { S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f; }
          uint32_t kb[2][4];
          ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3], sKs + (uint32_t)swz128b(krow_lo, cc_off));

#pragma unroll
          for (int idx = 0; idx < 8; ++idx) {
            const int cur = idx & 1, nxt = cur ^ 1;
            const int k32 = idx >> 2, n16 = idx & 3;
            if (idx + 1 < 8) {
              const int nk32 = (idx + 1) >> 2, nn16 = (idx + 1) & 3;
              ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                          sKs + (uint32_t)swz128b(nn16 * 16 + krow_lo, nk32 * 2 + cc_off));
            } else {
              ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                          sKs + (uint32_t)swz128b(krow_lo, 4 + cc_off));
            }
            mma_m16n8k32_f32_e4m3(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                  Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][0], kb[cur][1]);
            mma_m16n8k32_f32_e4m3(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                  Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][2], kb[cur][3]);
          }

          if constexpr (QK_1X64) {
            const float qratA = sm->sQSc0[rA_g];
            const float qratB = sm->sQSc0[rA_g + 8];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              const int c = n * 8 + 2 * q4;
              const float kr0 = sKscs[c].x, kr1 = sKscs[c + 1].x;
              S[n][0] *= (qratA * kr0); S[n][2] *= (qratB * kr0);
              S[n][1] *= (qratA * kr1); S[n][3] *= (qratB * kr1);
            }
          }

#pragma unroll
          for (int idx = 0; idx < 8; ++idx) {
            const int cur = idx & 1, nxt = cur ^ 1;
            const int k32 = 2 + (idx >> 2), n16 = idx & 3;
            if (idx + 1 < 8) {
              const int nk32 = 2 + ((idx + 1) >> 2), nn16 = (idx + 1) & 3;
              ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                          sKs + (uint32_t)swz128b(nn16 * 16 + krow_lo, nk32 * 2 + cc_off));
            }
            mma_m16n8k32_f32_e4m3(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                  Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][0], kb[cur][1]);
            mma_m16n8k32_f32_e4m3(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                  Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][2], kb[cur][3]);
          }

          const int valid = kl_vid - (v_beg + lt) * ARM4E_BN;
          float ra = -1e30f, rb = -1e30f;
          if constexpr (QK_1X64) {
            if (valid >= ARM4E_BN) {
#pragma unroll
              for (int n = 0; n < 8; ++n) {
                const int c = n * 8 + 2 * q4;
                const float ky0 = sKscs[c].y, ky1 = sKscs[c + 1].y;
                S[n][0] *= (qscA1 * ky0); S[n][2] *= (qscB1 * ky0);
                S[n][1] *= (qscA1 * ky1); S[n][3] *= (qscB1 * ky1);
                ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
                rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
              }
            } else {
#pragma unroll
              for (int n = 0; n < 8; ++n) {
                const int c = n * 8 + 2 * q4;
                const float ky0 = sKscs[c].y, ky1 = sKscs[c + 1].y;
                S[n][0] = (c < valid)     ? (S[n][0] * (qscA1 * ky0)) : -1e30f;
                S[n][2] = (c < valid)     ? (S[n][2] * (qscB1 * ky0)) : -1e30f;
                S[n][1] = (c + 1 < valid) ? (S[n][1] * (qscA1 * ky1)) : -1e30f;
                S[n][3] = (c + 1 < valid) ? (S[n][3] * (qscB1 * ky1)) : -1e30f;
                ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
                rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
              }
            }
          } else {
            const float *sKsc_f = reinterpret_cast<const float *>(sm->sKSc) + s * ARM4E_BN;
            if (valid >= ARM4E_BN) {
#pragma unroll
              for (int n = 0; n < 8; ++n) {
                const int c = n * 8 + 2 * q4;
                const float2 ky = *reinterpret_cast<const float2 *>(sKsc_f + c);
                S[n][0] *= ky.x; S[n][2] *= ky.x;
                S[n][1] *= ky.y; S[n][3] *= ky.y;
                ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
                rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
              }
            } else {
#pragma unroll
              for (int n = 0; n < 8; ++n) {
                const int c = n * 8 + 2 * q4;
                const float2 ky = *reinterpret_cast<const float2 *>(sKsc_f + c);
                S[n][0] = (c < valid)     ? (S[n][0] * ky.x) : -1e30f;
                S[n][2] = (c < valid)     ? (S[n][2] * ky.x) : -1e30f;
                S[n][1] = (c + 1 < valid) ? (S[n][1] * ky.y) : -1e30f;
                S[n][3] = (c + 1 < valid) ? (S[n][3] * ky.y) : -1e30f;
                ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
                rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
              }
            }
          }

          // Release sK[s] & sKSc[s] immediately after last sKSc read!
          mbar_arrive(&sm->mbar[2 + s]);

          if (lt == 0 || __any_sync(FULLM, (ra > mA) | (rb > mB))) {
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));
            const float nmA = (ra > mA) ? (ra + (QK_1X64 ? ARM4E_MMARGIN : marginA)) : mA;
            const float nmB = (rb > mB) ? (rb + (QK_1X64 ? ARM4E_MMARGIN : marginB)) : mB;
            if (lt > 0) {
              const float dA = QK_1X64 ? (mA - nmA) : ((mA - nmA) * qscA1);
              const float dB = QK_1X64 ? (mB - nmB) : ((mB - nmB) * qscB1);
              const float cA = (mA == nmA) ? 1.0f : ((mA > -1e29f) ? ex2_approx(dA) : 0.0f);
              const float cB = (mB == nmB) ? 1.0f : ((mB > -1e29f) ? ex2_approx(dB) : 0.0f);
#pragma unroll
              for (int d = 0; d < 16; ++d) {
                O[d][0] *= cA; O[d][1] *= cA;
                O[d][2] *= cB; O[d][3] *= cB;
              }
              lA *= cA; lB *= cB;
            }
            mA = nmA; mB = nmB;
          }

          if constexpr (QK_1X64) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              pf[2 * p]     = expcast_e4m3x4(S[2 * p][0] - mA, S[2 * p][1] - mA,
                                             S[2 * p + 1][0] - mA, S[2 * p + 1][1] - mA);
              pf[2 * p + 1] = expcast_e4m3x4(S[2 * p][2] - mB, S[2 * p][3] - mB,
                                             S[2 * p + 1][2] - mB, S[2 * p + 1][3] - mB);
            }
          } else {
            const float ncutA = -cut_offA, ncutB = -cut_offB;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              pf[2 * p]     = expcast_scaled_e4m3x4(S[2 * p][0], S[2 * p][1],
                                                    S[2 * p + 1][0], S[2 * p + 1][1], mA, ncutA, qscA1_x8);
              pf[2 * p + 1] = expcast_scaled_e4m3x4(S[2 * p][2], S[2 * p][3],
                                                    S[2 * p + 1][2], S[2 * p + 1][3], mB, ncutB, qscB1_x8);
            }
          }
          // Tensor-Core FP32 row-sum of P_q (2 MMAs = 8 cycles; deletes 60+ unpack/HADD2/shfl instructions!)
          {
            float dmy1 = 0.f, dmy3 = 0.f;
            constexpr uint32_t ONES_E4M3 = 0x38383838u;  // 4 x 1.0f in E4M3FN
            mma_m16n8k32_f32_e4m3(lA, dmy1, lB, dmy3, pf[0], pf[1], pf[2], pf[3], ONES_E4M3, ONES_E4M3);
            mma_m16n8k32_f32_e4m3(lA, dmy1, lB, dmy3, pf[4], pf[5], pf[6], pf[7], ONES_E4M3, ONES_E4M3);
          }
        } else {
          mbar_arrive(&sm->mbar[2 + s]);
        }

        // Wait for sV[s] ready!
        mbar_wait(&sm->mbar[4 + s], (ph >> (4 + s)) & 1u); ph ^= (1u << (4 + s));

        if (warp_active) {
          const uint32_t sVs = sV_u32 + (uint32_t)(s * ARM4E_STG);
          uint32_t vr0, vr1, vr2, vr3, wr0, wr1, wr2, wr3;
          ldmatrix_x4_trans(vr0, vr1, vr2, vr3, sVs + (uint32_t)swz128b(vrow0, 0));
          ldmatrix_x4_trans(wr0, wr1, wr2, wr3, sVs + (uint32_t)swz128b(vrow1, 0));
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            uint32_t ve0 = __byte_perm(vr0, vr1, 0x6420), vo0 = __byte_perm(vr0, vr1, 0x7531);
            uint32_t ve1 = __byte_perm(vr2, vr3, 0x6420), vo1 = __byte_perm(vr2, vr3, 0x7531);
            mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                  pf[0], pf[1], pf[2], pf[3], ve0, ve1);
            mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                  pf[0], pf[1], pf[2], pf[3], vo0, vo1);
            if (d16 + 1 < 8) {
              ldmatrix_x4_trans(vr0, vr1, vr2, vr3, sVs + (uint32_t)swz128b(vrow0, d16 + 1));
            }
            ve0 = __byte_perm(wr0, wr1, 0x6420); vo0 = __byte_perm(wr0, wr1, 0x7531);
            ve1 = __byte_perm(wr2, wr3, 0x6420); vo1 = __byte_perm(wr2, wr3, 0x7531);
            mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                  pf[4], pf[5], pf[6], pf[7], ve0, ve1);
            mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                  pf[4], pf[5], pf[6], pf[7], vo0, vo1);
            if (d16 + 1 < 8) {
              ldmatrix_x4_trans(wr0, wr1, wr2, wr3, sVs + (uint32_t)swz128b(vrow1, d16 + 1));
            }
          }
        }
        mbar_arrive(&sm->mbar[6 + s]);
      }

      // Epilogue: O * v_res_scale_ch * inv + mu_v[h] (ZERO inner-loop V-Smooth!)
      if (warp_active) {
        const int r0 = warp * 16 + g_id;
        const int r1 = r0 + 8;
        const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
        const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
        const float mA_s = QK_1X64 ? mA : (mA * qscA1);
        const float mB_s = QK_1X64 ? mB : (mB * qscB1);
        const float lseA = (lA > 0.f) ? (mA_s + __log2f(lA) - ARM4E_PBIAS + sm->sDelta[r0]) : -INFINITY;
        const float lseB = (lB > 0.f) ? (mB_s + __log2f(lB) - ARM4E_PBIAS + sm->sDelta[r1]) : -INFINITY;
        const float *vsc_h = A.v_res_scale_ch + (size_t)h0 * DIM;
        const float *muv_h = reinterpret_cast<const float *>(A.v_mean_scaled) + (size_t)h0 * DIM;

        if constexpr (SPLIT_KV) {
          const size_t sp_rowbase = ((size_t)sm->sMisc[6] * A.H + h0) * A.N + qs;
          float *o0 = A.split_out + (sp_rowbase + r0) * DIM;
          float *o1 = A.split_out + (sp_rowbase + r1) * DIM;
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            const int col = d16 * 16 + 4 * q4;
            float4 sc = *reinterpret_cast<const float4 *>(vsc_h + col);
            float4 mv = *reinterpret_cast<const float4 *>(muv_h + col);
            if (r0 < qrows0) {
              o0[col + 0] = fmaf(O[2 * d16][0] * sc.x, invA, mv.x);
              o0[col + 1] = fmaf(O[2 * d16 + 1][0] * sc.y, invA, mv.y);
              o0[col + 2] = fmaf(O[2 * d16][1] * sc.z, invA, mv.z);
              o0[col + 3] = fmaf(O[2 * d16 + 1][1] * sc.w, invA, mv.w);
            }
            if (r1 < qrows0) {
              o1[col + 0] = fmaf(O[2 * d16][2] * sc.x, invB, mv.x);
              o1[col + 1] = fmaf(O[2 * d16 + 1][2] * sc.y, invB, mv.y);
              o1[col + 2] = fmaf(O[2 * d16][3] * sc.z, invB, mv.z);
              o1[col + 3] = fmaf(O[2 * d16 + 1][3] * sc.w, invB, mv.w);
            }
          }
          if (q4 == 0) {
            if (r0 < qrows0) A.split_lse[sp_rowbase + r0] = lseA;
            if (r1 < qrows0) A.split_lse[sp_rowbase + r1] = lseB;
          }
        } else {
          uint16_t *o0 = A.out + (rowbase + r0) * DIM;
          uint16_t *o1 = A.out + (rowbase + r1) * DIM;
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            const int col = d16 * 16 + 4 * q4;
            float4 sc = *reinterpret_cast<const float4 *>(vsc_h + col);
            float4 mv = *reinterpret_cast<const float4 *>(muv_h + col);
            if (r0 < qrows0) {
              uint2 pk;
              pk.x = pack2_t<IS_BF16>(fmaf(O[2 * d16][0] * sc.x, invA, mv.x),
                                      fmaf(O[2 * d16 + 1][0] * sc.y, invA, mv.y));
              pk.y = pack2_t<IS_BF16>(fmaf(O[2 * d16][1] * sc.z, invA, mv.z),
                                      fmaf(O[2 * d16 + 1][1] * sc.w, invA, mv.w));
              *reinterpret_cast<uint2 *>(o0 + col) = pk;
            }
            if (r1 < qrows0) {
              uint2 pk;
              pk.x = pack2_t<IS_BF16>(fmaf(O[2 * d16][2] * sc.x, invB, mv.x),
                                      fmaf(O[2 * d16 + 1][2] * sc.y, invB, mv.y));
              pk.y = pack2_t<IS_BF16>(fmaf(O[2 * d16][3] * sc.z, invB, mv.z),
                                      fmaf(O[2 * d16 + 1][3] * sc.w, invB, mv.w));
              *reinterpret_cast<uint2 *>(o1 + col) = pk;
            }
          }
          if (q4 == 0) {
            if (r0 < qrows0) A.lse[rowbase + r0] = lseA;
            if (r1 < qrows0) A.lse[rowbase + r1] = lseB;
          }
        }
      }
    }
  }
}

// ============================================================================
// KERNEL 2B (V4-3CTA): 128T 3-CTA/SM (12 Compute Warps/SM!) Double-Buffered sK[2]+sV[1]
// Per-Head V-Smooth + Parallel bsearch/sKSc (ZERO Warp-0 stall on 95% of tiles!)
// SMEM = 26.8 KiB <= 32,768 B -> 3 CTAs/SM, 0B spill!
// ============================================================================
struct alignas(128) Arm4eV4Smem3Cta {
  uint8_t  sK[2 * ARM4E_STG];        // 16,384 B (double-buffered K; aliased w/ Q_bf16[64,128] in prologue)
  uint8_t  sV[ARM4E_STG];            //  8,192 B (single-buffered V; aliased w/ sQ_fp8[64,128] in prologue)
  float2   sKSc[2 * ARM4E_BN];       //  1,024 B
  float    sQSc0[ARM4E_QT];          //    256 B
  float    sQSc1[ARM4E_QT];          //    256 B
  float    sDelta[ARM4E_QT];         //    256 B
  uint32_t sUb[64];                  //    256 B
  int      sCluSt[32];               //    128 B
  int      sCluEnd[32];              //    128 B
  int      sGidx[2 * 64];            //    512 B
  int      sMisc[16];                //     64 B
};
static_assert(sizeof(Arm4eV4Smem3Cta) <= 32768, "Arm4eV4Smem3Cta must fit 32 KiB for 3 CTAs/SM on SM120");

template <bool IS_BF16, bool USE_CA, bool SPLIT_KV, bool QK_1X64>
__global__ __launch_bounds__(ARM4E_V3_THREADS, 3)
void attn_kernel_sm120_fp8_arm4e_v4_3cta(const Arm4eArgs A) {
  extern __shared__ __align__(128) uint8_t smem_arm4e[];
  Arm4eV4Smem3Cta *sm = reinterpret_cast<Arm4eV4Smem3Cta *>(smem_arm4e);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;
  const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;
  const bool has_pin_cfg = (A.pin_tail > 0 && A.kp_pin != nullptr && A.vp_pin != nullptr);

  const int ld_cc16 = tid & 15, ld_r0_16 = tid >> 4;
  const int ld_cc8 = tid & 7, ld_r0_8 = tid >> 3;
  const int krow_lo = ((mat >> 1) << 3) + r8;
  const int cc_off = mat & 1;
  const int vrow0 = mat * 8 + r8;
  const int vrow1 = 32 + vrow0;
  const uint32_t sK_u32 = (uint32_t)__cvta_generic_to_shared(sm->sK);
  const uint32_t sV_u32 = (uint32_t)__cvta_generic_to_shared(sm->sV);

  while (true) {
    __syncthreads();
    if (tid == 0) {
      int ti = atomicAdd(&A.counters[1], 1);
      sm->sMisc[0] = ti;
      if (ti < A.counters[0]) {
        int4 tk = A.tasks[ti];
        const int h_id = SPLIT_KV ? (tk.x & 0xffff) : tk.x;
        const int sp_id = SPLIT_KV ? (tk.x >> 16) : 0;
        const int qc = tk.y;
        const int kl_tot = A.kv_lens[(size_t)h_id * A.CQ + qc];
        int pin_len = 0;
        if (has_pin_cfg && kl_tot > 0) {
          const uint8_t *ubr = A.ub + ((size_t)h_id * A.CQ + qc) * (CKC / 8);
          if ((ubr[(CKC - 1) >> 3] >> ((CKC - 1) & 7)) & 1u) {
            const int *koh = A.k_off + (size_t)h_id * (CKC + 1);
            pin_len = koh[CKC] - koh[CKC - 1];
            if (pin_len > kl_tot) pin_len = kl_tot;
          }
        }
        const int kl_vid = kl_tot - pin_len;
        const int nt_vid = (kl_vid + ARM4E_BN - 1) / ARM4E_BN;
        const int v_beg = SPLIT_KV ? ((nt_vid * sp_id) / A.split_kv) : 0;
        const int v_end = SPLIT_KV ? ((nt_vid * (sp_id + 1)) / A.split_kv) : nt_vid;
        sm->sMisc[1] = h_id;
        sm->sMisc[2] = tk.z;
        sm->sMisc[3] = tk.w;
        sm->sMisc[4] = kl_vid;
        sm->sMisc[5] = qc;
        sm->sMisc[6] = sp_id;
        sm->sMisc[7] = v_beg;
        sm->sMisc[8] = v_end - v_beg;
        sm->sMisc[9] = 0;   // c_cur
        sm->sMisc[10] = 0;  // cum_end
      }
#if __CUDA_ARCH__ >= 900
      if (ti == 0) asm volatile("griddepcontrol.launch_dependents;");
#endif
    }
    __syncthreads();
    if (sm->sMisc[0] >= A.counters[0]) break;

    const int h0 = sm->sMisc[1];
    const int qs = sm->sMisc[2];
    const int qrows0 = sm->sMisc[3];
    const int kl_vid = sm->sMisc[4];
    const int qc = sm->sMisc[5];
    const int v_beg = sm->sMisc[7];
    const int nt_vid_loc = sm->sMisc[8];
    const size_t rowbase = (size_t)h0 * A.N + qs;

    if (nt_vid_loc <= 0) {
      if constexpr (SPLIT_KV) {
        const size_t sp_rowbase = ((size_t)sm->sMisc[6] * A.H + h0) * A.N + qs;
        for (int i = tid; i < qrows0 * DIM; i += ARM4E_V3_THREADS)
          A.split_out[(sp_rowbase + (i >> 7)) * DIM + (i & 127)] = 0.f;
        for (int r = tid; r < qrows0; r += ARM4E_V3_THREADS)
          A.split_lse[sp_rowbase + r] = -INFINITY;
      } else {
        for (int i = tid; i < qrows0 * 64; i += ARM4E_V3_THREADS)
          ((uint32_t *)(A.out + (rowbase + (i >> 6)) * DIM))[i & 63] = 0u;
        for (int r = tid; r < qrows0; r += ARM4E_V3_THREADS)
          A.lse[rowbase + r] = -INFINITY;
      }
      continue;
    }

    // 1. Load Q [64, 128] into sm->sK (16 KiB) + sUb[64]
    const uint16_t *qh_col = A.q + (size_t)h0 * A.N * DIM + ld_cc16 * 8;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int r = u * 8 + ld_r0_16;
      const int rr = (r < qrows0) ? r : 0;
      const int orig = A.qperm[rowbase + rr];
      cp16(sK_u32 + (uint32_t)((r * DIM + ld_cc16 * 8) * 2),
           qh_col + (size_t)orig * DIM, (r < qrows0) ? 16 : 0);
    }
    cp_commit();
    if (tid < 64) {
      uint32_t ubw = ((const uint32_t *)A.ub)[((size_t)h0 * A.CQ + qc) * 64 + tid];
      if (has_pin_cfg && (tid == ((CKC - 1) >> 5))) ubw &= ~(1u << ((CKC - 1) & 31));
      sm->sUb[tid] = ubw;
    }
    cp_wait<0>();
    __syncthreads();

    // 2. Quantize Q -> sV -> Qf[4][4]
    uint32_t Qf[4][4];
    {
      const float4 mu4 = *reinterpret_cast<const float4 *>(A.mu_k + (size_t)h0 * DIM + lane * 4);
      const uint16_t *sQ_bf16 = reinterpret_cast<const uint16_t *>(sm->sK);
      uint8_t *sQ_fp8 = sm->sV;
      const int q_cc = lane >> 2;
      const int q_bo = (lane & 3) << 2;
      for (int rl = 0; rl < 16; ++rl) {
        const int r = warp * 16 + rl;
        uint32_t q4b = 0u;
        if (r < qrows0) {
          uint2 v = *reinterpret_cast<const uint2 *>(sQ_bf16 + r * DIM + lane * 4);
          float2 f0 = unpack2_t<IS_BF16>(v.x);
          float2 f1 = unpack2_t<IS_BF16>(v.y);
          float dot = f0.x * mu4.x + f0.y * mu4.y + f1.x * mu4.z + f1.y * mu4.w;
#pragma unroll
          for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(FULLM, dot, m);
          if (A.use_fwht) {
            fwht128_warp_attn(f0.x, f0.y, f1.x, f1.y, lane);
          }
          const float qk_sc_eff = A.use_fwht ? (qk_scale * (1.0f / 128.0f)) : qk_scale;
          float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
          if constexpr (!QK_1X64) {
            am = fmaxf(am, __shfl_xor_sync(FULLM, am, 16));
          }
          am = fmaxf(am, __shfl_xor_sync(FULLM, am, 8));
          am = fmaxf(am, __shfl_xor_sync(FULLM, am, 4));
          am = fmaxf(am, __shfl_xor_sync(FULLM, am, 2));
          am = fmaxf(am, __shfl_xor_sync(FULLM, am, 1));
          float qs_r = fmaxf(am * (1.0f / 448.0f), 1e-6f);
          float inv = 1.0f / qs_r;
          q4b = cvt_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
          if constexpr (QK_1X64) {
            float qs_hi = __shfl_sync(FULLM, qs_r, 16);
            if (lane == 0) {
              sm->sQSc0[r] = qs_r / qs_hi;
              sm->sQSc1[r] = qs_hi * qk_sc_eff;
              sm->sDelta[r] = dot * qk_scale;
            }
          } else {
            if (lane == 0) {
              sm->sQSc1[r] = qs_r * qk_sc_eff;
              sm->sDelta[r] = dot * qk_scale;
            }
          }
        } else if (lane == 0) {
          sm->sQSc0[r] = 1.0f;
          sm->sQSc1[r] = qk_scale;
          sm->sDelta[r] = 0.0f;
        }
        *reinterpret_cast<uint32_t *>(sQ_fp8 + swz128b(r, q_cc) + q_bo) = q4b;
      }
      __syncwarp();
      const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
      const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
      for (int k32 = 0; k32 < 4; ++k32) {
        ldmatrix_x4(Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3],
                    (uint32_t)__cvta_generic_to_shared(sQ_fp8 + swz128b(qrow_w, k32 * 2 + qcol_off)));
      }
    }
    __syncthreads();

    // Parallel 64-thread prep_tile (0 Warp-0 stall on 95% of tiles!)
    auto prep_tile_par = [&](int tile_idx, int stg) {
      const int tile_base = (v_beg + tile_idx) * ARM4E_BN;
      int tile_end = tile_base + ARM4E_BN;
      if (tile_end > kl_vid) tile_end = kl_vid;
      const float2 *ksc_h = A.k_scale + (size_t)h0 * A.N;

      if (tile_end <= sm->sMisc[10]) {
        if (tid < 64) {
          const int t = tile_base + tid;
          int g = -1;
          if (t < kl_vid) {
            int b = bsearch_clu32_ws(sm->sCluEnd, t);
            g = sm->sCluSt[b] + t;
          }
          sm->sGidx[stg * 64 + tid] = g;
          if constexpr (QK_1X64) {
            sm->sKSc[stg * 64 + tid] = (g >= 0) ? __ldg(ksc_h + g) : make_float2(0.f, 1.f);
          } else {
            const float *ksc_f = reinterpret_cast<const float *>(A.k_scale) + (size_t)h0 * A.N;
            sm->sKSc[stg * 64 + tid] = make_float2(1.f, (g >= 0) ? __ldg(ksc_f + g) : 1.f);
          }
        }
      } else {
        if (warp == 0) {
          const int *koh = A.k_off + (size_t)h0 * (CKC + 1);
          int c_cur = sm->sMisc[9];
          int cum_end = sm->sMisc[10];
          const int t0 = tile_base + lane;
          const int t1 = tile_base + 32 + lane;
          int g0 = -1, g1 = -1;
          if (t0 < cum_end && t0 < kl_vid) g0 = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t0)] + t0;
          if (t1 < cum_end && t1 < kl_vid) g1 = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t1)] + t1;
          while (cum_end < tile_end) {
            const int prev_end = cum_end;
            refill_clu32_warp_idx(lane, sm->sUb, koh, sm->sCluSt, sm->sCluEnd, c_cur, cum_end);
            if (t0 >= prev_end && t0 < cum_end && t0 < kl_vid) g0 = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t0)] + t0;
            if (t1 >= prev_end && t1 < cum_end && t1 < kl_vid) g1 = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t1)] + t1;
          }
          sm->sGidx[stg * 64 + lane] = g0;
          sm->sGidx[stg * 64 + 32 + lane] = g1;
          if constexpr (QK_1X64) {
            sm->sKSc[stg * 64 + lane] = (g0 >= 0) ? __ldg(ksc_h + g0) : make_float2(0.f, 1.f);
            sm->sKSc[stg * 64 + 32 + lane] = (g1 >= 0) ? __ldg(ksc_h + g1) : make_float2(0.f, 1.f);
          } else {
            const float *ksc_f = reinterpret_cast<const float *>(A.k_scale) + (size_t)h0 * A.N;
            sm->sKSc[stg * 64 + lane] = make_float2(1.f, (g0 >= 0) ? __ldg(ksc_f + g0) : 1.f);
            sm->sKSc[stg * 64 + 32 + lane] = make_float2(1.f, (g1 >= 0) ? __ldg(ksc_f + g1) : 1.f);
          }
          if (lane == 0) { sm->sMisc[9] = c_cur; sm->sMisc[10] = cum_end; }
        }
      }
      __syncthreads();
    };

    if constexpr (SPLIT_KV) {
      if (warp == 0) {
        const int *koh = A.k_off + (size_t)h0 * (CKC + 1);
        int c_cur = 0, cum_end = 0;
        const int skip_to = v_beg * ARM4E_BN;
        while (cum_end <= skip_to && cum_end < kl_vid) {
          refill_clu32_warp_idx(lane, sm->sUb, koh, sm->sCluSt, sm->sCluEnd, c_cur, cum_end);
        }
        if (lane == 0) { sm->sMisc[9] = c_cur; sm->sMisc[10] = cum_end; }
      }
      __syncthreads();
    }

    auto issue_k = [&](int stg) {
      const int *gi = sm->sGidx + stg * 64;
      const uint8_t *kbase8 = A.kp_fp8 + (size_t)h0 * A.N * DIM + ld_cc8 * 16;
      const uint32_t dst_b = sK_u32 + (uint32_t)(stg * ARM4E_STG);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int r = u * 16 + ld_r0_8;
        const int gidx = gi[r];
        cp16_t<USE_CA>(dst_b + (uint32_t)swz128b(r, ld_cc8),
                       kbase8 + (gidx >= 0 ? (size_t)gidx * DIM : 0), gidx >= 0 ? 16 : 0);
      }
      cp_commit();
    };
    auto issue_v = [&](int stg) {
      const int *gi = sm->sGidx + stg * 64;
      const uint8_t *vbase8 = A.vp_fp8 + (size_t)h0 * A.N * DIM + ld_cc8 * 16;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int r = u * 16 + ld_r0_8;
        const int gidx = gi[r];
        cp16_t<USE_CA>(sV_u32 + (uint32_t)swz128b(r, ld_cc8),
                       vbase8 + (gidx >= 0 ? (size_t)gidx * DIM : 0), gidx >= 0 ? 16 : 0);
      }
      cp_commit();
    };

    prep_tile_par(0, 0);
    issue_k(0);
    issue_v(0);

    const int rA_g = warp * 16 + g_id;
    const float qscA1 = sm->sQSc1[rA_g];
    const float qscB1 = sm->sQSc1[rA_g + 8];
    const bool warp_active = ((warp << 4) < qrows0);

    float O[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
    }
    float mA = -1e30f, mB = -1e30f;
    float lA = 0.f, lB = 0.f;

#pragma unroll 1
    for (int lt = 0; lt < nt_vid_loc; ++lt) {
      const int s = lt & 1;
      const int ns = s ^ 1;
      cp_wait<1>();   // K[lt] ready; V[lt] overlaps QK[lt]!
      __syncthreads();

      // Immediately prep & launch K[lt+1] into DISJOINT sK[ns] -> overlaps QK + Softmax + PV[lt]!
      if (lt + 1 < nt_vid_loc) {
        prep_tile_par(lt + 1, ns);
        issue_k(ns);
      }

      const uint32_t sKs = sK_u32 + (uint32_t)(s * ARM4E_STG);
      const float2 *sKscs = sm->sKSc + s * ARM4E_BN;
      float S[8][4];
      uint32_t pf[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

      if (warp_active) {
#pragma unroll
        for (int n = 0; n < 8; ++n) { S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f; }
        uint32_t kb[2][4];
        ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3], sKs + (uint32_t)swz128b(krow_lo, cc_off));

#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
          const int cur = idx & 1, nxt = cur ^ 1;
          const int k32 = idx >> 2, n16 = idx & 3;
          if (idx + 1 < 8) {
            const int nk32 = (idx + 1) >> 2, nn16 = (idx + 1) & 3;
            ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                        sKs + (uint32_t)swz128b(nn16 * 16 + krow_lo, nk32 * 2 + cc_off));
          } else {
            ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                        sKs + (uint32_t)swz128b(krow_lo, 4 + cc_off));
          }
          mma_m16n8k32_f32_e4m3(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][0], kb[cur][1]);
          mma_m16n8k32_f32_e4m3(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][2], kb[cur][3]);
        }

        if constexpr (QK_1X64) {
          const float qratA = sm->sQSc0[rA_g];
          const float qratB = sm->sQSc0[rA_g + 8];
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            const int c = n * 8 + 2 * q4;
            const float kr0 = sKscs[c].x, kr1 = sKscs[c + 1].x;
            S[n][0] *= (qratA * kr0); S[n][2] *= (qratB * kr0);
            S[n][1] *= (qratA * kr1); S[n][3] *= (qratB * kr1);
          }
        }

#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
          const int cur = idx & 1, nxt = cur ^ 1;
          const int k32 = 2 + (idx >> 2), n16 = idx & 3;
          if (idx + 1 < 8) {
            const int nk32 = 2 + ((idx + 1) >> 2), nn16 = (idx + 1) & 3;
            ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                        sKs + (uint32_t)swz128b(nn16 * 16 + krow_lo, nk32 * 2 + cc_off));
          }
          mma_m16n8k32_f32_e4m3(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][0], kb[cur][1]);
          mma_m16n8k32_f32_e4m3(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][2], kb[cur][3]);
        }

        const int valid = kl_vid - (v_beg + lt) * ARM4E_BN;
        float ra = -1e30f, rb = -1e30f;
        if (valid >= ARM4E_BN) {
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            const int c = n * 8 + 2 * q4;
            const float ky0 = sKscs[c].y, ky1 = sKscs[c + 1].y;
            S[n][0] *= (qscA1 * ky0); S[n][2] *= (qscB1 * ky0);
            S[n][1] *= (qscA1 * ky1); S[n][3] *= (qscB1 * ky1);
            ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
            rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
          }
        } else {
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            const int c = n * 8 + 2 * q4;
            const float ky0 = sKscs[c].y, ky1 = sKscs[c + 1].y;
            S[n][0] = (c < valid)     ? (S[n][0] * (qscA1 * ky0)) : -1e30f;
            S[n][2] = (c < valid)     ? (S[n][2] * (qscB1 * ky0)) : -1e30f;
            S[n][1] = (c + 1 < valid) ? (S[n][1] * (qscA1 * ky1)) : -1e30f;
            S[n][3] = (c + 1 < valid) ? (S[n][3] * (qscB1 * ky1)) : -1e30f;
            ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
            rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
          }
        }

        if (lt == 0 || __any_sync(FULLM, (ra > mA) | (rb > mB))) {
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));
          const float nmA = (ra > mA) ? (ra + ARM4E_MMARGIN) : mA;
          const float nmB = (rb > mB) ? (rb + ARM4E_MMARGIN) : mB;
          if (lt > 0) {
            const float cA = (mA == nmA) ? 1.0f : ((mA > -1e29f) ? ex2_approx(mA - nmA) : 0.0f);
            const float cB = (mB == nmB) ? 1.0f : ((mB > -1e29f) ? ex2_approx(mB - nmB) : 0.0f);
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              O[d][0] *= cA; O[d][1] *= cA;
              O[d][2] *= cB; O[d][3] *= cB;
            }
            lA *= cA; lB *= cB;
          }
          mA = nmA; mB = nmB;
        }

#pragma unroll
        for (int p = 0; p < 4; ++p) {
          pf[2 * p]     = expcast_e4m3x4(S[2 * p][0] - mA, S[2 * p][1] - mA,
                                         S[2 * p + 1][0] - mA, S[2 * p + 1][1] - mA);
          pf[2 * p + 1] = expcast_e4m3x4(S[2 * p][2] - mB, S[2 * p][3] - mB,
                                         S[2 * p + 1][2] - mB, S[2 * p + 1][3] - mB);
        }
        {
          float dmy1 = 0.f, dmy3 = 0.f;
          constexpr uint32_t ONES_E4M3 = 0x38383838u;
          mma_m16n8k32_f32_e4m3(lA, dmy1, lB, dmy3, pf[0], pf[1], pf[2], pf[3], ONES_E4M3, ONES_E4M3);
          mma_m16n8k32_f32_e4m3(lA, dmy1, lB, dmy3, pf[4], pf[5], pf[6], pf[7], ONES_E4M3, ONES_E4M3);
        }
      }

      if (lt + 1 < nt_vid_loc) cp_wait<1>(); else cp_wait<0>();
      __syncthreads();

      if (warp_active) {
        uint32_t vr0, vr1, vr2, vr3, wr0, wr1, wr2, wr3;
        ldmatrix_x4_trans(vr0, vr1, vr2, vr3, sV_u32 + (uint32_t)swz128b(vrow0, 0));
        ldmatrix_x4_trans(wr0, wr1, wr2, wr3, sV_u32 + (uint32_t)swz128b(vrow1, 0));
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          uint32_t ve0 = __byte_perm(vr0, vr1, 0x6420), vo0 = __byte_perm(vr0, vr1, 0x7531);
          uint32_t ve1 = __byte_perm(vr2, vr3, 0x6420), vo1 = __byte_perm(vr2, vr3, 0x7531);
          mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                pf[0], pf[1], pf[2], pf[3], ve0, ve1);
          mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                pf[0], pf[1], pf[2], pf[3], vo0, vo1);
          if (d16 + 1 < 8) {
            ldmatrix_x4_trans(vr0, vr1, vr2, vr3, sV_u32 + (uint32_t)swz128b(vrow0, d16 + 1));
          }
          ve0 = __byte_perm(wr0, wr1, 0x6420); vo0 = __byte_perm(wr0, wr1, 0x7531);
          ve1 = __byte_perm(wr2, wr3, 0x6420); vo1 = __byte_perm(wr2, wr3, 0x7531);
          mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                pf[4], pf[5], pf[6], pf[7], ve0, ve1);
          mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                pf[4], pf[5], pf[6], pf[7], vo0, vo1);
          if (d16 + 1 < 8) {
            ldmatrix_x4_trans(wr0, wr1, wr2, wr3, sV_u32 + (uint32_t)swz128b(vrow1, d16 + 1));
          }
        }
      }
      __syncthreads();
      if (lt + 1 < nt_vid_loc) {
        issue_v(ns);
      }
    }

    if (warp_active) {
      const int r0 = warp * 16 + g_id;
      const int r1 = r0 + 8;
      const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
      const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
      const float lseA = (lA > 0.f) ? (mA + __log2f(lA) - ARM4E_PBIAS + sm->sDelta[r0]) : -INFINITY;
      const float lseB = (lB > 0.f) ? (mB + __log2f(lB) - ARM4E_PBIAS + sm->sDelta[r1]) : -INFINITY;
      const float *vsc_h = A.v_res_scale_ch + (size_t)h0 * DIM;
      const float *muv_h = reinterpret_cast<const float *>(A.v_mean_scaled) + (size_t)h0 * DIM;

      if constexpr (SPLIT_KV) {
        const size_t sp_rowbase = ((size_t)sm->sMisc[6] * A.H + h0) * A.N + qs;
        float *o0 = A.split_out + (sp_rowbase + r0) * DIM;
        float *o1 = A.split_out + (sp_rowbase + r1) * DIM;
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          const int col = d16 * 16 + 4 * q4;
          float4 sc = *reinterpret_cast<const float4 *>(vsc_h + col);
          float4 mv = *reinterpret_cast<const float4 *>(muv_h + col);
          if (r0 < qrows0) {
            o0[col + 0] = fmaf(O[2 * d16][0] * sc.x, invA, mv.x);
            o0[col + 1] = fmaf(O[2 * d16 + 1][0] * sc.y, invA, mv.y);
            o0[col + 2] = fmaf(O[2 * d16][1] * sc.z, invA, mv.z);
            o0[col + 3] = fmaf(O[2 * d16 + 1][1] * sc.w, invA, mv.w);
          }
          if (r1 < qrows0) {
            o1[col + 0] = fmaf(O[2 * d16][2] * sc.x, invB, mv.x);
            o1[col + 1] = fmaf(O[2 * d16 + 1][2] * sc.y, invB, mv.y);
            o1[col + 2] = fmaf(O[2 * d16][3] * sc.z, invB, mv.z);
            o1[col + 3] = fmaf(O[2 * d16 + 1][3] * sc.w, invB, mv.w);
          }
        }
        if (q4 == 0) {
          if (r0 < qrows0) A.split_lse[sp_rowbase + r0] = lseA;
          if (r1 < qrows0) A.split_lse[sp_rowbase + r1] = lseB;
        }
      } else {
        uint16_t *o0 = A.out + (rowbase + r0) * DIM;
        uint16_t *o1 = A.out + (rowbase + r1) * DIM;
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          const int col = d16 * 16 + 4 * q4;
          float4 sc = *reinterpret_cast<const float4 *>(vsc_h + col);
          float4 mv = *reinterpret_cast<const float4 *>(muv_h + col);
          if (r0 < qrows0) {
            uint2 pk;
            pk.x = pack2_t<IS_BF16>(fmaf(O[2 * d16][0] * sc.x, invA, mv.x),
                                    fmaf(O[2 * d16 + 1][0] * sc.y, invA, mv.y));
            pk.y = pack2_t<IS_BF16>(fmaf(O[2 * d16][1] * sc.z, invA, mv.z),
                                    fmaf(O[2 * d16 + 1][1] * sc.w, invA, mv.w));
            *reinterpret_cast<uint2 *>(o0 + col) = pk;
          }
          if (r1 < qrows0) {
            uint2 pk;
            pk.x = pack2_t<IS_BF16>(fmaf(O[2 * d16][2] * sc.x, invB, mv.x),
                                    fmaf(O[2 * d16 + 1][2] * sc.y, invB, mv.y));
            pk.y = pack2_t<IS_BF16>(fmaf(O[2 * d16][3] * sc.z, invB, mv.z),
                                    fmaf(O[2 * d16 + 1][3] * sc.w, invB, mv.w));
            *reinterpret_cast<uint2 *>(o1 + col) = pk;
          }
        }
        if (q4 == 0) {
          if (r0 < qrows0) A.lse[rowbase + r0] = lseA;
          if (r1 < qrows0) A.lse[rowbase + r1] = lseB;
        }
      }
    }
  }
}

static bool g_arm4e_v3_attr[96] = {false};

// ============================================================================
// KERNEL 3B (V4-Q128-WS): 320T (8 Compute + 2 Producer Warps), 1 CTA/SM, QT=128!
//   - Matches MAGI-2 average query cluster size (N/CQ = 128 across ALL cases!)
//   - 2.0x K/V reuse -> CUTS K+V L2/GDDR7 traffic & producer work IN HALF!
//   - 3-STAGE sK[3] + sV[3] ring buffer (52.9 KiB SMEM <= 99 KiB, 192 regs -> 0B spill!)
//   - In-register FWHT-128 QK equalization (+8 dB on H3-L25!) + ZERO inner-loop V-Smooth!
// ============================================================================
constexpr int ARM4E_V4_Q128_THREADS = 320;
constexpr int ARM4E_V4_Q128_QT = 128;

struct __align__(128) Arm4eV4Q128Smem {
  uint8_t  sK[3 * ARM4E_STG];      // 24,576 B (3 stages x 64x128 FP8)
  uint8_t  sV[3 * ARM4E_STG];      // 24,576 B (3 stages x 64x128 FP8); sK[0..2]+sV[0]=32KiB Q_bf16!
  float2   sKSc[3 * ARM4E_BN];     //  1,536 B
  float    sQSc0[128];             //    512 B
  float    sQSc1[128];             //    512 B
  float    sDelta[128];            //    512 B
  uint32_t sUb[64];                //    256 B
  int      sCluSt[32];             //    128 B
  int      sCluEnd[32];            //    128 B
  int      sMisc[12];              //     48 B
  uint64_t mbar[14];               //    112 B
};

template <bool IS_BF16, bool USE_CA, bool SPLIT_KV, bool QK_1X64>
__global__ __launch_bounds__(ARM4E_V4_Q128_THREADS, 1)
void attn_kernel_sm120_fp8_arm4e_v4_q128_ws(const Arm4eArgs A) {
  extern __shared__ __align__(128) uint8_t smem_v4_q128[];
  Arm4eV4Q128Smem *sm = reinterpret_cast<Arm4eV4Q128Smem *>(smem_v4_q128);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..7 consumers, 8..9 producers
  const int lane = tid & 31;
  const bool has_pin_cfg = (A.pin_tail > 0 && A.kp_pin != nullptr && A.vp_pin != nullptr);
  const int C_vid = has_pin_cfg ? (CKC - 1) : CKC;

  if (tid == 0) {
    mbar_init(&sm->mbar[0], 64);    // k_full[0]
    mbar_init(&sm->mbar[1], 64);    // k_full[1]
    mbar_init(&sm->mbar[2], 64);    // k_full[2]
    mbar_init(&sm->mbar[3], 256);   // k_empty[0]
    mbar_init(&sm->mbar[4], 256);   // k_empty[1]
    mbar_init(&sm->mbar[5], 256);   // k_empty[2]
    mbar_init(&sm->mbar[6], 64);    // v_full[0]
    mbar_init(&sm->mbar[7], 64);    // v_full[1]
    mbar_init(&sm->mbar[8], 64);    // v_full[2]
    mbar_init(&sm->mbar[9], 256);   // v_empty[0]
    mbar_init(&sm->mbar[10], 256);  // v_empty[1]
    mbar_init(&sm->mbar[11], 256);  // v_empty[2]
    mbar_init(&sm->mbar[12], 64);   // q_full
    mbar_init(&sm->mbar[13], 256);  // q_done
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
  }
  __syncthreads();

  uint32_t ph = 0u;

  while (true) {
    __syncthreads();
    if (tid == 0) {
      int ti = atomicAdd(&A.counters[1], 1);
      sm->sMisc[0] = ti;
      if (ti < A.counters[0]) {
        int4 tk = A.tasks[ti];
        const int h_id = SPLIT_KV ? (tk.x & 0xffff) : tk.x;
        const int sp_id = SPLIT_KV ? (tk.x >> 16) : 0;
        const int qc = tk.y;
        const int kl_tot = A.kv_lens[(size_t)h_id * A.CQ + qc];
        int pin_len = 0;
        if (has_pin_cfg && kl_tot > 0) {
          const uint8_t *ubr = A.ub + ((size_t)h_id * A.CQ + qc) * (CKC / 8);
          if ((ubr[(CKC - 1) >> 3] >> ((CKC - 1) & 7)) & 1u) {
            const int *koh = A.k_off + (size_t)h_id * (CKC + 1);
            pin_len = koh[CKC] - koh[CKC - 1];
            if (pin_len > kl_tot) pin_len = kl_tot;
          }
        }
        const int kl_vid = kl_tot - pin_len;
        const int nt_vid = (kl_vid + ARM4E_BN - 1) / ARM4E_BN;
        const int v_beg = SPLIT_KV ? ((nt_vid * sp_id) / A.split_kv) : 0;
        const int v_end = SPLIT_KV ? ((nt_vid * (sp_id + 1)) / A.split_kv) : nt_vid;
        sm->sMisc[1] = h_id;
        sm->sMisc[2] = tk.z;
        sm->sMisc[3] = tk.w;
        sm->sMisc[4] = kl_vid;
        sm->sMisc[5] = qc;
        sm->sMisc[6] = sp_id;
        sm->sMisc[7] = v_beg;
        sm->sMisc[8] = v_end - v_beg;
      }
    }
    __syncthreads();
    if (sm->sMisc[0] >= A.counters[0]) break;

    const int h0 = sm->sMisc[1];
    const int qs = sm->sMisc[2];
    const int qrows0 = sm->sMisc[3];
    const int kl_vid = sm->sMisc[4];
    const int qc = sm->sMisc[5];
    const int v_beg = sm->sMisc[7];
    const int nt_vid_loc = sm->sMisc[8];
    const size_t rowbase = (size_t)h0 * A.N + qs;

    if (nt_vid_loc <= 0) {
      if (warp < 8) {
        if constexpr (SPLIT_KV) {
          const size_t sp_rowbase = ((size_t)sm->sMisc[6] * A.H + h0) * A.N + qs;
          for (int i = tid; i < qrows0 * DIM; i += 256)
            A.split_out[(sp_rowbase + (i >> 7)) * DIM + (i & 127)] = 0.f;
          for (int r = tid; r < qrows0; r += 256)
            A.split_lse[sp_rowbase + r] = -INFINITY;
        } else {
          for (int i = tid; i < qrows0 * 64; i += 256)
            ((uint32_t *)(A.out + (rowbase + (i >> 6)) * DIM))[i & 63] = 0u;
          for (int r = tid; r < qrows0; r += 256)
            A.lse[rowbase + r] = -INFINITY;
        }
      }
      continue;
    }

    if (warp >= 8) {
      // ================== PRODUCER WARPS (8 & 9, 64T) ==================
      const int pw = warp - 8;          // 0 -> KV rows 0..31, 1 -> KV rows 32..63
      const int row_base_w = pw * 32;
      const int ld_cc16 = lane & 15, ld_r0_16 = lane >> 4;  // 0..1
      const int ld_cc8  = lane & 7,  ld_r0_8  = lane >> 3;  // 0..3
      const uint32_t sK_base = (uint32_t)__cvta_generic_to_shared(sm->sK);
      const uint32_t sV_base = (uint32_t)__cvta_generic_to_shared(sm->sV);

      // 1. Load 128 Q-rows BF16/FP16 directly into sK[0..2]+sV[0] (32 KiB contiguous!)
      const uint16_t *qh_col = A.q + (size_t)h0 * A.N * DIM + ld_cc16 * 8;
#pragma unroll
      for (int u = 0; u < 32; ++u) {
        const int r = pw * 64 + u * 2 + ld_r0_16;
        const int rr = (r < qrows0) ? r : 0;
        const int orig = A.qperm[rowbase + rr];
        cp16_t<USE_CA>(sK_base + (uint32_t)((r * DIM + ld_cc16 * 8) * 2),
                       qh_col + (size_t)orig * DIM, (r < qrows0) ? 16 : 0);
      }
      cp_mbar_arrive(&sm->mbar[12]);

      // 2. Load sUb[64] in parallel + mask off pin bit if BF16 pin_tail is active
      {
        const int ub_idx = pw * 32 + lane;
        uint32_t ubw = ((const uint32_t *)A.ub)[((size_t)h0 * A.CQ + qc) * 64 + ub_idx];
        if (has_pin_cfg && (ub_idx == ((CKC - 1) >> 5))) ubw &= ~(1u << ((CKC - 1) & 31));
        sm->sUb[ub_idx] = ubw;
      }
      asm volatile("bar.sync 1, 64;");

      const int *koh = A.k_off + (size_t)h0 * (CKC + 1);
      const uint8_t *kp_h = A.kp_fp8 + (size_t)h0 * A.N * DIM + ld_cc8 * 16;
      const uint8_t *vp_h = A.vp_fp8 + (size_t)h0 * A.N * DIM + ld_cc8 * 16;
      const float2 *ksc_h = A.k_scale + (size_t)h0 * A.N;

      int c_cur = 0, cum_end = 0, c_idx = 0;
      auto refill_both = [&]() {
        bar_sync_prod64();
        if (pw == 0) {
          refill_clu32_warp_idx(lane, sm->sUb, koh, sm->sCluSt, sm->sCluEnd, c_cur, cum_end);
          if (lane == 0) { sm->sMisc[9] = c_cur; sm->sMisc[10] = cum_end; }
        }
        bar_sync_prod64();
        c_cur = sm->sMisc[9];
        cum_end = sm->sMisc[10];
        c_idx = 0;
      };
      refill_both();
      if constexpr (SPLIT_KV) {
        const int start_tok = v_beg * ARM4E_BN;
        while (cum_end <= start_tok && c_cur < C_vid) {
          refill_both();
        }
      }

      // Wait for all 8 consumer warps to finish quantizing Q out of sK/sV
      mbar_wait(&sm->mbar[13], (ph >> 13) & 1u); ph ^= (1u << 13);

      auto compute_gidx = [&](int tile_base, int &g_out, int &contig_g0) {
        int tile_end = tile_base + ARM4E_BN;
        if (tile_end > kl_vid) tile_end = kl_vid;
        const int t_lane = tile_base + row_base_w + lane;
        contig_g0 = -1;
        if (tile_end <= cum_end) {
          while (c_idx < 31 && sm->sCluEnd[c_idx] <= tile_base) ++c_idx;
          int hc = c_idx;
          const int half_lo = tile_base + row_base_w;
          int half_hi = half_lo + 32;
          if (half_hi > kl_vid) half_hi = kl_vid;
          while (hc < 31 && sm->sCluEnd[hc] <= half_lo) ++hc;
          if (half_hi <= sm->sCluEnd[hc] && half_lo < kl_vid) {
            const int st = sm->sCluSt[hc];
            contig_g0 = st + half_lo;
            g_out = (t_lane < kl_vid) ? (st + t_lane) : -1;
          } else {
            g_out = (t_lane < kl_vid) ? (sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane) : -1;
          }
        } else {
          g_out = -1;
          if (t_lane < cum_end && t_lane < kl_vid) {
            g_out = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane;
          }
          while (cum_end < tile_end) {
            const int prev_end = cum_end;
            refill_both();
            if (t_lane >= prev_end && t_lane < cum_end && t_lane < kl_vid) {
              g_out = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane;
            }
          }
        }
      };

      int s = 0;
#pragma unroll 1
      for (int lt = 0; lt < nt_vid_loc; ++lt) {
        const int tile_base = (v_beg + lt) * ARM4E_BN;
        int g_lane, contig_g0;
        compute_gidx(tile_base, g_lane, contig_g0);

        if (lt >= 3) {
          mbar_wait(&sm->mbar[3 + s], (ph >> (3 + s)) & 1u); ph ^= (1u << (3 + s));
        }
        if constexpr (QK_1X64) {
          sm->sKSc[s * ARM4E_BN + row_base_w + lane] =
              (g_lane >= 0) ? __ldg(ksc_h + g_lane) : make_float2(0.f, 1.f);
        } else {
          const float *ksc_f = reinterpret_cast<const float *>(A.k_scale) + (size_t)h0 * A.N;
          reinterpret_cast<float *>(sm->sKSc)[s * ARM4E_BN + row_base_w + lane] =
              (g_lane >= 0) ? __ldg(ksc_f + g_lane) : 1.f;
        }

        const uint32_t sk_dst = sK_base + (uint32_t)(s * ARM4E_STG);
        if (contig_g0 >= 0 && tile_base + row_base_w + 32 <= kl_vid) {
          const uint8_t *src0 = kp_h + (size_t)(contig_g0 + ld_r0_8) * DIM;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r = row_base_w + u * 4 + ld_r0_8;
            cp16_full_t<USE_CA>(sk_dst + (uint32_t)swz128b(r, ld_cc8), src0 + (size_t)(u * 4) * DIM);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r_loc = u * 4 + ld_r0_8;
            const int g = __shfl_sync(FULLM, g_lane, r_loc);
            cp16_t<USE_CA>(sk_dst + (uint32_t)swz128b(row_base_w + r_loc, ld_cc8),
                           kp_h + (g >= 0 ? (size_t)g * DIM : 0), g >= 0 ? 16 : 0);
          }
        }
        cp_mbar_arrive(&sm->mbar[s]);

        if (lt >= 3) {
          mbar_wait(&sm->mbar[9 + s], (ph >> (9 + s)) & 1u); ph ^= (1u << (9 + s));
        }
        const uint32_t sv_dst = sV_base + (uint32_t)(s * ARM4E_STG);
        if (contig_g0 >= 0 && tile_base + row_base_w + 32 <= kl_vid) {
          const uint8_t *src0 = vp_h + (size_t)(contig_g0 + ld_r0_8) * DIM;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r = row_base_w + u * 4 + ld_r0_8;
            cp16_full_t<USE_CA>(sv_dst + (uint32_t)swz128b(r, ld_cc8), src0 + (size_t)(u * 4) * DIM);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r_loc = u * 4 + ld_r0_8;
            const int g = __shfl_sync(FULLM, g_lane, r_loc);
            cp16_t<USE_CA>(sv_dst + (uint32_t)swz128b(row_base_w + r_loc, ld_cc8),
                           vp_h + (g >= 0 ? (size_t)g * DIM : 0), g >= 0 ? 16 : 0);
          }
        }
        cp_mbar_arrive(&sm->mbar[6 + s]);

        if (++s == 3) s = 0;
      }

      // Drain remaining empty signals so mbarrier phases stay 100% synced across persistent tasks!
      const int drain = (nt_vid_loc < 3) ? nt_vid_loc : 3;
      for (int d = 0; d < drain; ++d) {
        const int sd = (nt_vid_loc - drain + d) % 3;
        mbar_wait(&sm->mbar[3 + sd], (ph >> (3 + sd)) & 1u); ph ^= (1u << (3 + sd));
        mbar_wait(&sm->mbar[9 + sd], (ph >> (9 + sd)) & 1u); ph ^= (1u << (9 + sd));
      }
    } else {
      // ================== CONSUMER WARPS (0..7, 256T) ==================
      const int g_id = lane >> 2;
      const int q4 = lane & 3;
      const int mat = lane >> 3;
      const int r8 = lane & 7;
      const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;
      const float qk_sc_eff = A.use_fwht ? (qk_scale * (1.0f / 128.0f)) : qk_scale;
      const int krow_lo = ((mat >> 1) << 3) + r8;
      const int cc_off = mat & 1;
      const int vrow0 = mat * 8 + r8;
      const int vrow1 = 32 + vrow0;
      const uint32_t sK_u32 = (uint32_t)__cvta_generic_to_shared(sm->sK);
      const uint32_t sV_u32 = (uint32_t)__cvta_generic_to_shared(sm->sV);

      mbar_wait(&sm->mbar[12], (ph >> 12) & 1u); ph ^= (1u << 12);

      // Quantize 128 Q rows from sK[0..2]+sV[0] -> sV[1..2] -> load Qf[4][4] into regs
      uint32_t Qf[4][4];
      {
        const float4 mu4 = *reinterpret_cast<const float4 *>(A.mu_k + (size_t)h0 * DIM + lane * 4);
        const uint16_t *sQ_bf16 = reinterpret_cast<const uint16_t *>(sm->sK);
        uint8_t *sQ_fp8 = sm->sV + ARM4E_STG;  // sV[1..2] = 16 KiB (disjoint from sK[0..2]+sV[0]!)
        const int q_cc = lane >> 2;
        const int q_bo = (lane & 3) << 2;
        for (int rl = 0; rl < 16; ++rl) {
          const int r = warp * 16 + rl;
          uint32_t q4b = 0u;
          if (r < qrows0) {
            uint2 v = *reinterpret_cast<const uint2 *>(sQ_bf16 + r * DIM + lane * 4);
            float2 f0 = unpack2_t<IS_BF16>(v.x);
            float2 f1 = unpack2_t<IS_BF16>(v.y);
            float dot = f0.x * mu4.x + f0.y * mu4.y + f1.x * mu4.z + f1.y * mu4.w;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(FULLM, dot, m);
            if (A.use_fwht) {
              fwht128_warp_attn(f0.x, f0.y, f1.x, f1.y, lane);
            }
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            if constexpr (!QK_1X64) {
              am = fmaxf(am, __shfl_xor_sync(FULLM, am, 16));
            }
            am = fmaxf(am, __shfl_xor_sync(FULLM, am, 8));
            am = fmaxf(am, __shfl_xor_sync(FULLM, am, 4));
            am = fmaxf(am, __shfl_xor_sync(FULLM, am, 2));
            am = fmaxf(am, __shfl_xor_sync(FULLM, am, 1));
            float qs_r = fmaxf(am * (1.0f / 448.0f), 1e-6f);
            float inv = 1.0f / qs_r;
            q4b = cvt_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
            if constexpr (QK_1X64) {
              float qs_hi = __shfl_sync(FULLM, qs_r, 16);
              if (lane == 0) {
                sm->sQSc0[r] = qs_r / qs_hi;
                sm->sQSc1[r] = qs_hi * qk_sc_eff;
                sm->sDelta[r] = dot * qk_scale;
              }
            } else {
              if (lane == 0) {
                sm->sQSc1[r] = qs_r * qk_sc_eff;
                sm->sDelta[r] = dot * qk_scale;
              }
            }
          } else if (lane == 0) {
            sm->sQSc0[r] = 1.0f;
            sm->sQSc1[r] = qk_sc_eff;
            sm->sDelta[r] = 0.0f;
          }
          *reinterpret_cast<uint32_t *>(sQ_fp8 + swz128b(r, q_cc) + q_bo) = q4b;
        }
        __syncwarp();
        const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
        const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          ldmatrix_x4(Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3],
                      (uint32_t)__cvta_generic_to_shared(sQ_fp8 + swz128b(qrow_w, k32 * 2 + qcol_off)));
        }
      }
      mbar_arrive(&sm->mbar[13]);

      const int rA_g = warp * 16 + g_id;
      const float qscA1 = sm->sQSc1[rA_g];
      const float qscB1 = sm->sQSc1[rA_g + 8];
      const float inv_qscA1 = 1.0f / qscA1, inv_qscB1 = 1.0f / qscB1;
      const float qscA1_x8 = qscA1 * 8.0f, qscB1_x8 = qscB1 * 8.0f;
      const float marginA = ARM4E_MMARGIN * inv_qscA1, marginB = ARM4E_MMARGIN * inv_qscB1;
      const float cut_offA = 14.95f * inv_qscA1, cut_offB = 14.95f * inv_qscB1;
      const bool warp_active = ((warp << 4) < qrows0);

      float O[16][4];
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
      }
      float mA = -1e30f, mB = -1e30f;
      float lA = 0.f, lB = 0.f;

      int s = 0;
#pragma unroll 1
      for (int lt = 0; lt < nt_vid_loc; ++lt) {
        mbar_wait(&sm->mbar[s], (ph >> s) & 1u); ph ^= (1u << s);

        const uint32_t sKs = sK_u32 + (uint32_t)(s * ARM4E_STG);
        const float2 *sKscs = sm->sKSc + s * ARM4E_BN;
        float S[8][4];
        uint32_t pf[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

        if (warp_active) {
#pragma unroll
          for (int n = 0; n < 8; ++n) { S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f; }
          uint32_t kb[2][4];
          ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3], sKs + (uint32_t)swz128b(krow_lo, cc_off));

#pragma unroll
          for (int idx = 0; idx < 8; ++idx) {
            const int cur = idx & 1, nxt = cur ^ 1;
            const int k32 = idx >> 2, n16 = idx & 3;
            if (idx + 1 < 8) {
              const int nk32 = (idx + 1) >> 2, nn16 = (idx + 1) & 3;
              ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                          sKs + (uint32_t)swz128b(nn16 * 16 + krow_lo, nk32 * 2 + cc_off));
            } else {
              ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                          sKs + (uint32_t)swz128b(krow_lo, 4 + cc_off));
            }
            mma_m16n8k32_f32_e4m3(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                  Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][0], kb[cur][1]);
            mma_m16n8k32_f32_e4m3(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                  Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][2], kb[cur][3]);
          }

          if constexpr (QK_1X64) {
            const float qratA = sm->sQSc0[rA_g];
            const float qratB = sm->sQSc0[rA_g + 8];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              const int c = n * 8 + 2 * q4;
              const float kr0 = sKscs[c].x, kr1 = sKscs[c + 1].x;
              S[n][0] *= (qratA * kr0); S[n][2] *= (qratB * kr0);
              S[n][1] *= (qratA * kr1); S[n][3] *= (qratB * kr1);
            }
          }

#pragma unroll
          for (int idx = 0; idx < 8; ++idx) {
            const int cur = idx & 1, nxt = cur ^ 1;
            const int k32 = 2 + (idx >> 2), n16 = idx & 3;
            if (idx + 1 < 8) {
              const int nk32 = 2 + ((idx + 1) >> 2), nn16 = (idx + 1) & 3;
              ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                          sKs + (uint32_t)swz128b(nn16 * 16 + krow_lo, nk32 * 2 + cc_off));
            }
            mma_m16n8k32_f32_e4m3(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                  Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][0], kb[cur][1]);
            mma_m16n8k32_f32_e4m3(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                  Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[cur][2], kb[cur][3]);
          }

          const int valid = kl_vid - (v_beg + lt) * ARM4E_BN;
          float ra = -1e30f, rb = -1e30f;
          if constexpr (QK_1X64) {
            if (valid >= ARM4E_BN) {
#pragma unroll
              for (int n = 0; n < 8; ++n) {
                const int c = n * 8 + 2 * q4;
                const float ky0 = sKscs[c].y, ky1 = sKscs[c + 1].y;
                S[n][0] *= (qscA1 * ky0); S[n][2] *= (qscB1 * ky0);
                S[n][1] *= (qscA1 * ky1); S[n][3] *= (qscB1 * ky1);
                ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
                rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
              }
            } else {
#pragma unroll
              for (int n = 0; n < 8; ++n) {
                const int c = n * 8 + 2 * q4;
                const float ky0 = sKscs[c].y, ky1 = sKscs[c + 1].y;
                S[n][0] = (c < valid)     ? (S[n][0] * (qscA1 * ky0)) : -1e30f;
                S[n][2] = (c < valid)     ? (S[n][2] * (qscB1 * ky0)) : -1e30f;
                S[n][1] = (c + 1 < valid) ? (S[n][1] * (qscA1 * ky1)) : -1e30f;
                S[n][3] = (c + 1 < valid) ? (S[n][3] * (qscB1 * ky1)) : -1e30f;
                ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
                rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
              }
            }
          } else {
            const float *sKsc_f = reinterpret_cast<const float *>(sm->sKSc) + s * ARM4E_BN;
            if (valid >= ARM4E_BN) {
#pragma unroll
              for (int n = 0; n < 8; ++n) {
                const int c = n * 8 + 2 * q4;
                const float2 ky = *reinterpret_cast<const float2 *>(sKsc_f + c);
                S[n][0] *= ky.x; S[n][2] *= ky.x;
                S[n][1] *= ky.y; S[n][3] *= ky.y;
                ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
                rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
              }
            } else {
#pragma unroll
              for (int n = 0; n < 8; ++n) {
                const int c = n * 8 + 2 * q4;
                const float2 ky = *reinterpret_cast<const float2 *>(sKsc_f + c);
                S[n][0] = (c < valid)     ? (S[n][0] * ky.x) : -1e30f;
                S[n][2] = (c < valid)     ? (S[n][2] * ky.x) : -1e30f;
                S[n][1] = (c + 1 < valid) ? (S[n][1] * ky.y) : -1e30f;
                S[n][3] = (c + 1 < valid) ? (S[n][3] * ky.y) : -1e30f;
                ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
                rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
              }
            }
          }

          mbar_arrive(&sm->mbar[3 + s]);

          if (lt == 0 || __any_sync(FULLM, (ra > mA) | (rb > mB))) {
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));
            const float nmA = (ra > mA) ? (ra + (QK_1X64 ? ARM4E_MMARGIN : marginA)) : mA;
            const float nmB = (rb > mB) ? (rb + (QK_1X64 ? ARM4E_MMARGIN : marginB)) : mB;
            if (lt > 0) {
              const float dA = QK_1X64 ? (mA - nmA) : ((mA - nmA) * qscA1);
              const float dB = QK_1X64 ? (mB - nmB) : ((mB - nmB) * qscB1);
              const float cA = (mA == nmA) ? 1.0f : ((mA > -1e29f) ? ex2_approx(dA) : 0.0f);
              const float cB = (mB == nmB) ? 1.0f : ((mB > -1e29f) ? ex2_approx(dB) : 0.0f);
#pragma unroll
              for (int d = 0; d < 16; ++d) {
                O[d][0] *= cA; O[d][1] *= cA;
                O[d][2] *= cB; O[d][3] *= cB;
              }
              lA *= cA; lB *= cB;
            }
            mA = nmA; mB = nmB;
          }

          if constexpr (QK_1X64) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              pf[2 * p]     = expcast_e4m3x4(S[2 * p][0] - mA, S[2 * p][1] - mA,
                                             S[2 * p + 1][0] - mA, S[2 * p + 1][1] - mA);
              pf[2 * p + 1] = expcast_e4m3x4(S[2 * p][2] - mB, S[2 * p][3] - mB,
                                             S[2 * p + 1][2] - mB, S[2 * p + 1][3] - mB);
            }
          } else {
            const float ncutA = -cut_offA, ncutB = -cut_offB;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              pf[2 * p]     = expcast_scaled_e4m3x4(S[2 * p][0], S[2 * p][1],
                                                    S[2 * p + 1][0], S[2 * p + 1][1], mA, ncutA, qscA1_x8);
              pf[2 * p + 1] = expcast_scaled_e4m3x4(S[2 * p][2], S[2 * p][3],
                                                    S[2 * p + 1][2], S[2 * p + 1][3], mB, ncutB, qscB1_x8);
            }
          }
          // Tensor-Core FP32 row-sum of P_q (2 MMAs = 8 cycles; deletes 60+ unpack/HADD2/shfl instructions!)
          {
            float dmy1 = 0.f, dmy3 = 0.f;
            constexpr uint32_t ONES_E4M3 = 0x38383838u;  // 4 x 1.0f in E4M3FN
            mma_m16n8k32_f32_e4m3(lA, dmy1, lB, dmy3, pf[0], pf[1], pf[2], pf[3], ONES_E4M3, ONES_E4M3);
            mma_m16n8k32_f32_e4m3(lA, dmy1, lB, dmy3, pf[4], pf[5], pf[6], pf[7], ONES_E4M3, ONES_E4M3);
          }
        } else {
          mbar_arrive(&sm->mbar[3 + s]);
        }

        mbar_wait(&sm->mbar[6 + s], (ph >> (6 + s)) & 1u); ph ^= (1u << (6 + s));

        if (warp_active) {
          const uint32_t sVs = sV_u32 + (uint32_t)(s * ARM4E_STG);
          uint32_t vr0, vr1, vr2, vr3, wr0, wr1, wr2, wr3;
          ldmatrix_x4_trans(vr0, vr1, vr2, vr3, sVs + (uint32_t)swz128b(vrow0, 0));
          ldmatrix_x4_trans(wr0, wr1, wr2, wr3, sVs + (uint32_t)swz128b(vrow1, 0));
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            uint32_t ve0 = __byte_perm(vr0, vr1, 0x6420), vo0 = __byte_perm(vr0, vr1, 0x7531);
            uint32_t ve1 = __byte_perm(vr2, vr3, 0x6420), vo1 = __byte_perm(vr2, vr3, 0x7531);
            mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                  pf[0], pf[1], pf[2], pf[3], ve0, ve1);
            mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                  pf[0], pf[1], pf[2], pf[3], vo0, vo1);
            if (d16 + 1 < 8) {
              ldmatrix_x4_trans(vr0, vr1, vr2, vr3, sVs + (uint32_t)swz128b(vrow0, d16 + 1));
            }
            ve0 = __byte_perm(wr0, wr1, 0x6420); vo0 = __byte_perm(wr0, wr1, 0x7531);
            ve1 = __byte_perm(wr2, wr3, 0x6420); vo1 = __byte_perm(wr2, wr3, 0x7531);
            mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                  pf[4], pf[5], pf[6], pf[7], ve0, ve1);
            mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                  pf[4], pf[5], pf[6], pf[7], vo0, vo1);
            if (d16 + 1 < 8) {
              ldmatrix_x4_trans(wr0, wr1, wr2, wr3, sVs + (uint32_t)swz128b(vrow1, d16 + 1));
            }
          }
        }
        mbar_arrive(&sm->mbar[9 + s]);

        if (++s == 3) s = 0;
      }

      if (warp_active) {
        const int r0 = warp * 16 + g_id;
        const int r1 = r0 + 8;
        const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
        const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
        const float mA_s = QK_1X64 ? mA : (mA * qscA1);
        const float mB_s = QK_1X64 ? mB : (mB * qscB1);
        const float lseA = (lA > 0.f) ? (mA_s + __log2f(lA) - ARM4E_PBIAS + sm->sDelta[r0]) : -INFINITY;
        const float lseB = (lB > 0.f) ? (mB_s + __log2f(lB) - ARM4E_PBIAS + sm->sDelta[r1]) : -INFINITY;
        const float *vsc_h = A.v_res_scale_ch + (size_t)h0 * DIM;
        const float *muv_h = reinterpret_cast<const float *>(A.v_mean_scaled) + (size_t)h0 * DIM;

        if constexpr (SPLIT_KV) {
          const size_t sp_rowbase = ((size_t)sm->sMisc[6] * A.H + h0) * A.N + qs;
          float *o0 = A.split_out + (sp_rowbase + r0) * DIM;
          float *o1 = A.split_out + (sp_rowbase + r1) * DIM;
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            const int col = d16 * 16 + 4 * q4;
            float4 sc = *reinterpret_cast<const float4 *>(vsc_h + col);
            float4 mv = *reinterpret_cast<const float4 *>(muv_h + col);
            if (r0 < qrows0) {
              o0[col + 0] = fmaf(O[2 * d16][0] * sc.x, invA, mv.x);
              o0[col + 1] = fmaf(O[2 * d16 + 1][0] * sc.y, invA, mv.y);
              o0[col + 2] = fmaf(O[2 * d16][1] * sc.z, invA, mv.z);
              o0[col + 3] = fmaf(O[2 * d16 + 1][1] * sc.w, invA, mv.w);
            }
            if (r1 < qrows0) {
              o1[col + 0] = fmaf(O[2 * d16][2] * sc.x, invB, mv.x);
              o1[col + 1] = fmaf(O[2 * d16 + 1][2] * sc.y, invB, mv.y);
              o1[col + 2] = fmaf(O[2 * d16][3] * sc.z, invB, mv.z);
              o1[col + 3] = fmaf(O[2 * d16 + 1][3] * sc.w, invB, mv.w);
            }
          }
          if (q4 == 0) {
            if (r0 < qrows0) A.split_lse[sp_rowbase + r0] = lseA;
            if (r1 < qrows0) A.split_lse[sp_rowbase + r1] = lseB;
          }
        } else {
          uint16_t *o0 = A.out + (rowbase + r0) * DIM;
          uint16_t *o1 = A.out + (rowbase + r1) * DIM;
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            const int col = d16 * 16 + 4 * q4;
            float4 sc = *reinterpret_cast<const float4 *>(vsc_h + col);
            float4 mv = *reinterpret_cast<const float4 *>(muv_h + col);
            if (r0 < qrows0) {
              uint2 pk;
              pk.x = pack2_t<IS_BF16>(fmaf(O[2 * d16][0] * sc.x, invA, mv.x),
                                      fmaf(O[2 * d16 + 1][0] * sc.y, invA, mv.y));
              pk.y = pack2_t<IS_BF16>(fmaf(O[2 * d16][1] * sc.z, invA, mv.z),
                                      fmaf(O[2 * d16 + 1][1] * sc.w, invA, mv.w));
              *reinterpret_cast<uint2 *>(o0 + col) = pk;
            }
            if (r1 < qrows0) {
              uint2 pk;
              pk.x = pack2_t<IS_BF16>(fmaf(O[2 * d16][2] * sc.x, invB, mv.x),
                                      fmaf(O[2 * d16 + 1][2] * sc.y, invB, mv.y));
              pk.y = pack2_t<IS_BF16>(fmaf(O[2 * d16][3] * sc.z, invB, mv.z),
                                      fmaf(O[2 * d16 + 1][3] * sc.w, invB, mv.w));
              *reinterpret_cast<uint2 *>(o1 + col) = pk;
            }
          }
          if (q4 == 0) {
            if (r0 < qrows0) A.lse[rowbase + r0] = lseA;
            if (r1 < qrows0) A.lse[rowbase + r1] = lseB;
          }
        }
      }
    }
  }
}

void launch_cluster_attn_fp8_arm4e(
    const void *q, const void *mu_k,
    const void *kp_fp8, const void *k_scale,
    const void *vp_fp8, const void *v_res_scale_ch,
    const void *v_mean_scaled,
    const void *kp_pin, const void *vp_pin,
    const void *ub, const void *qperm,
    void *out, void *lse,
    const void *qsz, const void *ksz,
    int H, int N, int CQ, int pin_tail, int /*pin_cap*/,
    int *ws, bool rebuild_plan, bool is_bf16, cudaStream_t stream) {
  if (g_nsm == 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, dev);
  }
  const int split_kv = ((long)H * N < 12000L) ? 4 : 1;
  int *k_off = ws;
  int *counters = ws + (size_t)H * (CKC + 1);
  long toff = ((long)H * (CKC + 1) + 4 + 3) & ~3L;
  const long split_mult = ((long)H * N < 12000L) ? 4L : 1L;
  const long max_tasks = split_mult * (long)H * (CQ + (N + 63) / 64 + 1);
  int4 *tasks = (int4 *)(ws + toff);
  int4 *tasks_tmp = (int4 *)(ws + toff + 4 * max_tasks);
  int *kv_lens = ws + toff + 8 * max_tasks;

  const char *v4_env = getenv("T2T_ARM4E_V4");
  const bool use_v4 = !(v4_env && strcmp(v4_env, "0") == 0);
  const char *ws_env = getenv("T2T_ARM4E_WS");
  // WS (2 CTAs/SM, 192T) beats 3CTA everywhere once split_kv=1 (even 272p: 362 us vs 390 us!)
  const bool use_ws = !(ws_env && strcmp(ws_env, "0") == 0);
  const char *q128_env = getenv("T2T_ARM4E_QT128");
  const bool use_q128 = use_v4 && use_ws && (q128_env && strcmp(q128_env, "1") == 0);
  const char *bf16_pin_env = getenv("T2T_ARM4E_BF16_PIN");
  const bool use_bf16_pin = !use_v4 || (bf16_pin_env && strcmp(bf16_pin_env, "1") == 0);
  const char *fwht_env = getenv("T2T_ARM4E_FWHT");
  const bool use_fwht = use_v4 && !(fwht_env && strcmp(fwht_env, "0") == 0);

  const bool use_global_lpt = ((long)H * N <= 250000L);
  if (rebuild_plan) {
    cudaMemsetAsync(counters, 0, 3 * sizeof(int), stream);
    selected_kv_lengths_kernel<<<dim3((CQ + 7) / 8, H), 256, 0, stream>>>(
        (const int *)qsz, (const int *)ksz, (const uint32_t *)ub, kv_lens, CQ);
    int4 *plan_dst = use_global_lpt ? tasks_tmp : tasks;
    if (use_q128) {
      plan_kernel<ARM4E_V4_Q128_QT><<<H, 256, 0, stream>>>(
          (const int *)qsz, (const int *)ksz, H, N, CQ, k_off, plan_dst, counters, kv_lens, split_kv);
    } else {
      plan_kernel<Q64_QT><<<H, 256, 0, stream>>>(
          (const int *)qsz, (const int *)ksz, H, N, CQ, k_off, plan_dst, counters, kv_lens, split_kv);
    }
    if (use_global_lpt) {
      if (!g_attr_sort) {
        cudaFuncSetAttribute(global_lpt_sort_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             GLOBAL_SORT_MAXT * (int)sizeof(uint32_t));
        g_attr_sort = true;
      }
      global_lpt_sort_kernel<<<1, 512, GLOBAL_SORT_MAXT * sizeof(uint32_t), stream>>>(
          tasks_tmp, tasks, counters, kv_lens, CQ);
    }
  } else {
    cudaMemsetAsync(counters + 1, 0, 2 * sizeof(int), stream);
  }

  const size_t smem_v3 = sizeof(Arm4eV3Smem);
  const size_t smem_v4_ws = sizeof(Arm4eV4WsSmem);
  const size_t smem_v4_3c = sizeof(Arm4eV4Smem3Cta);
  const size_t smem_v4_q128 = sizeof(Arm4eV4Q128Smem);
  const size_t smem_pin = 32768;
  const int grid_3cta = g_nsm * 3;
  const int grid_2cta = g_nsm * 2;
  const int grid_1cta = g_nsm;
  const char *ca_env = getenv("T2T_ARM4E_CA");
  // When kp_fp8+vp_fp8 <= 50 MB (e.g. 540p_125f), .ca caches hot clusters in L1+L2 (-41 us); for larger N, .cg avoids thrash
  const bool use_ca = ca_env ? (strcmp(ca_env, "1") == 0) : ((long)H * N <= 220000L);
  const char *qk128_env = getenv("T2T_ARM4E_QK_1X128");
  const bool qk_1x64 = (qk128_env && strcmp(qk128_env, "0") == 0);
  const char *pec_env = getenv("T2T_ARM4E_PIN_EXPCAST");
  const bool pin_ec = (pec_env && strcmp(pec_env, "1") == 0);

  static float *s_sp_out = nullptr;
  static float *s_sp_lse = nullptr;
  static size_t s_sp_cap = 0;
  if (split_kv > 1) {
    size_t need = (size_t)split_kv * H * N;
    if (need > s_sp_cap) {
      if (s_sp_out) cudaFree(s_sp_out);
      if (s_sp_lse) cudaFree(s_sp_lse);
      cudaMalloc(&s_sp_out, need * DIM * sizeof(float));
      cudaMalloc(&s_sp_lse, need * sizeof(float));
      s_sp_cap = need;
    }
  }

  Arm4eArgs args;
  args.q = (const uint16_t *)q;
  args.mu_k = (const float *)mu_k;
  args.kp_fp8 = (const uint8_t *)kp_fp8;
  args.k_scale = (const float2 *)k_scale;
  args.vp_fp8 = (const uint8_t *)vp_fp8;
  args.v_res_scale_ch = (const float *)v_res_scale_ch;
  args.v_mean_scaled = (const uint16_t *)v_mean_scaled;
  args.kp_pin = use_bf16_pin ? (const uint16_t *)kp_pin : nullptr;
  args.vp_pin = use_bf16_pin ? (const uint16_t *)vp_pin : nullptr;
  args.ub = (const uint8_t *)ub;
  args.qperm = (const int *)qperm;
  args.k_off = k_off;
  args.out = (uint16_t *)out;
  args.lse = (float *)lse;
  args.tasks = tasks;
  args.counters = counters;
  args.kv_lens = kv_lens;
  args.split_out = s_sp_out;
  args.split_lse = s_sp_lse;
  args.H = H; args.N = N; args.CQ = CQ;
  args.pin_tail = use_bf16_pin ? pin_tail : 0;
  args.split_kv = split_kv;
  args.use_fwht = use_fwht ? 1 : 0;

  auto launch_vid = [&](auto kern, int idx, int g, int nth, size_t sm_sz) {
    if (!g_arm4e_v3_attr[idx]) {
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_sz);
      g_arm4e_v3_attr[idx] = true;
    }
    kern<<<g, nth, sm_sz, stream>>>(args);
  };
  auto launch_pin = [&](auto kern, int idx) {
    if (!g_arm4e_v3_attr[idx]) {
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_pin);
      g_arm4e_v3_attr[idx] = true;
    }
    dim3 gpin((N + 63) / 64, H);
    kern<<<gpin, 128, smem_pin, stream>>>(
        (const uint16_t *)q, (const uint16_t *)kp_pin, (const uint16_t *)vp_pin,
        (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, H, N);
  };

#define DISPATCH_ARM4E(KFN, BASE, G, NTH, SM) do { \
  if (split_kv > 1) { \
    if (is_bf16) { \
      if (qk_1x64) { \
        if (use_ca) launch_vid(KFN<true, true, true, true>, (BASE)+0, (G), (NTH), (SM)); \
        else        launch_vid(KFN<true, false, true, true>, (BASE)+1, (G), (NTH), (SM)); \
      } else { \
        if (use_ca) launch_vid(KFN<true, true, true, false>, (BASE)+2, (G), (NTH), (SM)); \
        else        launch_vid(KFN<true, false, true, false>, (BASE)+3, (G), (NTH), (SM)); \
      } \
      splitkv_merge_kernel<true><<<dim3((N + 3) / 4, H), 128, 0, stream>>>( \
          s_sp_out, s_sp_lse, (uint16_t *)out, (float *)lse, H, N, split_kv); \
    } else { \
      if (qk_1x64) { \
        if (use_ca) launch_vid(KFN<false, true, true, true>, (BASE)+4, (G), (NTH), (SM)); \
        else        launch_vid(KFN<false, false, true, true>, (BASE)+5, (G), (NTH), (SM)); \
      } else { \
        if (use_ca) launch_vid(KFN<false, true, true, false>, (BASE)+6, (G), (NTH), (SM)); \
        else        launch_vid(KFN<false, false, true, false>, (BASE)+7, (G), (NTH), (SM)); \
      } \
      splitkv_merge_kernel<false><<<dim3((N + 3) / 4, H), 128, 0, stream>>>( \
          s_sp_out, s_sp_lse, (uint16_t *)out, (float *)lse, H, N, split_kv); \
    } \
  } else { \
    if (is_bf16) { \
      if (qk_1x64) { \
        if (use_ca) launch_vid(KFN<true, true, false, true>, (BASE)+8, (G), (NTH), (SM)); \
        else        launch_vid(KFN<true, false, false, true>, (BASE)+9, (G), (NTH), (SM)); \
      } else { \
        if (use_ca) launch_vid(KFN<true, true, false, false>, (BASE)+10, (G), (NTH), (SM)); \
        else        launch_vid(KFN<true, false, false, false>, (BASE)+11, (G), (NTH), (SM)); \
      } \
    } else { \
      if (qk_1x64) { \
        if (use_ca) launch_vid(KFN<false, true, false, true>, (BASE)+12, (G), (NTH), (SM)); \
        else        launch_vid(KFN<false, false, false, true>, (BASE)+13, (G), (NTH), (SM)); \
      } else { \
        if (use_ca) launch_vid(KFN<false, true, false, false>, (BASE)+14, (G), (NTH), (SM)); \
        else        launch_vid(KFN<false, false, false, false>, (BASE)+15, (G), (NTH), (SM)); \
      } \
    } \
  } \
} while (0)

  if (use_v4) {
    if (use_q128) {
      DISPATCH_ARM4E(attn_kernel_sm120_fp8_arm4e_v4_q128_ws, 64, grid_1cta, ARM4E_V4_Q128_THREADS, smem_v4_q128);
    } else if (use_ws) {
      DISPATCH_ARM4E(attn_kernel_sm120_fp8_arm4e_v4_ws, 0, grid_2cta, ARM4E_V4_WS_THREADS, smem_v4_ws);
    } else {
      DISPATCH_ARM4E(attn_kernel_sm120_fp8_arm4e_v4_3cta, 16, grid_3cta, ARM4E_V3_THREADS, smem_v4_3c);
    }
  } else {
    DISPATCH_ARM4E(attn_kernel_sm120_fp8_arm4e_v3, 32, grid_3cta, ARM4E_V3_THREADS, smem_v3);
  }
#undef DISPATCH_ARM4E

  if (use_bf16_pin && pin_tail > 0 && kp_pin && vp_pin) {
    if (is_bf16) {
      if (pin_ec) launch_pin(attn_pin_tail_merge_dense_q64_3cta_arm4e<true, true>, 48);
      else        launch_pin(attn_pin_tail_merge_dense_q64_3cta_arm4e<true, false>, 49);
    } else {
      if (pin_ec) launch_pin(attn_pin_tail_merge_dense_q64_3cta_arm4e<false, true>, 50);
      else        launch_pin(attn_pin_tail_merge_dense_q64_3cta_arm4e<false, false>, 51);
    }
  }
}
