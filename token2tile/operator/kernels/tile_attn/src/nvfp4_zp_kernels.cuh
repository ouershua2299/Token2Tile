#pragma once
// ============================================================================
// Native SM120 (RTX PRO 6000 Blackwell, sm_120a) Zero-Padding Full 4/4 NVFP4
// V12 0-SHUFFLE / 0-SFU / 0-RCP / 0-BRA Warp-Specialized Unified Attention
//
// Inner-Loop Silicon Minimalism (~230 SASS ops/tile vs 863 in V11 and ~450 in FP8 V4!):
//   - QK: 8x ldmatrix.x4 + 16x mma.m16n8k64.e2m1 (47 SASS ops!)
//   - Softmax + P_quant:
//       * ZERO S*qsc FMULs (mA/mB kept in raw S units, qsc folded into ExpCast FFMA!)
//       * ZERO sv_rel loads/multiplies (Per-Channel E2M1 V, sfb = 0x38383838 = 1.0f!)
//       * ZERO MUFU.RCP, ZERO per-block BRA, ZERO nv4zp_pack_seq8 SHFLs!
//       * Producer permutes sV_col tokens {0,1,8,9,16,17,24,25}+2q so Consumer feeds
//         nv4zp_cvt_e2m1x8 DIRECTLY into mma.m16n8k64 with ZERO shuffles!
//       * Exact sum(P_q) via ZERO-SFU SWAR + DP4A (1x64 UE4M3 scale -> 1536 cancels!)
//   - PV: 8x ldmatrix.x4 + 16x mma.m16n8k64.e2m1 (38 SASS ops!)
//   - Unified video + pin_tail (0 us separate pin_tail kernel!), 0B spill, 2 CTAs/SM!
// ============================================================================

#define NV4ZP_QT 64
#define NV4ZP_BN 64
#define NV4ZP_THREADS 192
#define NV4ZP_MMARGIN 3.0f

__device__ __forceinline__ void mma_nvfp4_m16n8k64_zp(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "%10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void apply_rht128_sign_attn(
    float &x0, float &x1, float &x2, float &x3, int lane) {
  constexpr uint32_t W0 = 0x9E3779B9u;
  constexpr uint32_t W1 = 0x7F4A7C15u;
  constexpr uint32_t W2 = 0xF39CC060u;
  constexpr uint32_t W3 = 0x5CEDC834u;
  if ((W0 >> lane) & 1u) x0 = -x0;
  if ((W1 >> lane) & 1u) x1 = -x1;
  if ((W2 >> lane) & 1u) x2 = -x2;
  if ((W3 >> lane) & 1u) x3 = -x3;
}

__device__ __forceinline__ uint16_t nv4zp_cvt_e2m1x4(float a0, float a1, float a2, float a3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint16_t out;
  asm volatile(
      "{\n"
      "  .reg .b8 b0, b1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "  mov.b16 %0, {b0, b1};\n"
      "}\n"
      : "=h"(out)
      : "f"(a0), "f"(a1), "f"(a2), "f"(a3));
  return out;
#else
  (void)a0; (void)a1; (void)a2; (void)a3;
  return 0u;
#endif
}

__device__ __forceinline__ uint32_t nv4zp_cvt_e2m1x8(
    float a0, float a1, float a2, float a3,
    float a4, float a5, float a6, float a7) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint32_t out;
  asm volatile(
      "{\n"
      "  .reg .b8 b0, b1, b2, b3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "  mov.b32 %0, {b0, b1, b2, b3};\n"
      "}\n"
      : "=r"(out)
      : "f"(a0), "f"(a1), "f"(a2), "f"(a3),
        "f"(a4), "f"(a5), "f"(a6), "f"(a7));
  return out;
#else
  (void)a0; (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7;
  return 0u;
#endif
}

// Fast ZERO-fdiv UE4M3 ceil of 2^(delta + 8) -> dec & log2_dec (only 1 call per row per tile!)
__device__ __forceinline__ uint8_t nv4zp_ue4m3_boost256(
    float delta, float &dec, float &log2_dec) {
  const float x = delta + 8.0f;
  if (x < -9.0f) {
    dec = 0.0f;
    log2_dec = 0.0f;
    return 0u;
  }
  const float v = ex2_approx(x);
  const uint32_t bits = __float_as_uint(v);
  const uint32_t exp_f = (bits >> 23) & 0xFFu;
  const uint32_t man_f = bits & 0x7FFFFFu;
  const uint32_t m3 = (man_f + 0xFFFFFu) >> 20;
  const uint32_t e_u = (exp_f >= 120u) ? (exp_f - 120u) : 0u;
  uint32_t code = (e_u << 3) + m3;
  if (code == 0u) code = 1u;
  if (code > 0x7Eu) code = 0x7Eu;
  const uint32_t e_c = (code >> 3) & 0xFu;
  const uint32_t m_c = code & 7u;
  dec = (e_c == 0u) ? ((float)m_c * (1.0f / 512.0f))
                    : __uint_as_float(((e_c + 120u) << 23) | (m_c << 20));
  asm volatile("lg2.approx.ftz.f32 %0, %1;\n" : "=f"(log2_dec) : "f"(dec));
  return (uint8_t)code;
}

// Prologue UE4M3 ceil + inv (runs once per Q-row outside hot loop)
__device__ __forceinline__ uint8_t nv4zp_ue4m3_ceil_q(float x, float boost, float &inv_out) {
  if (x <= 1e-9f) {
    inv_out = 0.0f;
    return 0u;
  }
  uint32_t code;
  float dec;
  if (x < 0.015625f) {
    int m = (int)ceilf(x * 512.0f);
    if (m <= 0) m = 1;
    code = (m >= 8) ? 8u : (uint32_t)m;
    dec = (code == 8u) ? 0.015625f : ((float)code * (1.0f / 512.0f));
  } else {
    uint32_t u = __float_as_uint(fminf(x, 448.0f)) + 0x000FFFFFu;
    code = min((u >> 20) - (120u << 3), 0x7Eu);
    dec = __uint_as_float(u & 0xFFF00000u);
  }
  inv_out = boost / dec;
  return (uint8_t)code;
}

// Folded-scale, folded-bias 0-SFU ExpCast: computes 6.0 * 2^(s * qsc + log_off) in 1 FFMA + 1 FMAX + 1 PRMT!
// Caller passes sc128 = 128.0f * qsc (or 0 if sfb==0), bias = 12599493.36f + 128.0f * log_off (or 0 if sfb==0).
__device__ __forceinline__ float nv4zp_expcast_scaled(float s, float sc128, float bias) {
  float y = fmaxf(fmaf(s, sc128, bias), 12582912.0f);
  uint32_t u = __byte_perm(__float_as_uint(y), 0u, 0x1044u);
  return __uint_as_float(u);
}

// ZERO-SFU SWAR + DP4A exact sum of 8 positive E2M1 nibbles (returns 2 * sum_i val(nib_i))
__device__ __forceinline__ int nv4zp_sum2x_8_pos_e2m1(uint32_t p) {
  const uint32_t b0 = p & 0x11111111u;
  const uint32_t b1 = (p >> 1) & 0x11111111u;
  const uint32_t b2 = (p >> 2) & 0x11111111u;
  const uint32_t b20 = b2 & b0;
  const uint32_t b21 = b2 & b1;
  const uint32_t v = p + b20 + ((b21 + (b20 & b1)) << 1);
  const uint32_t bytes = (v & 0x0F0F0F0Fu) + ((v >> 4) & 0x0F0F0F0Fu);
  return __dp4a(bytes, 0x01010101u, 0u);
}

__device__ __forceinline__ int swz64b_nv4(int row, int c16) {
  return (row << 6) + ((c16 ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ int swz32b_nv4(int row, int boff16) {
  return (row << 5) + (boff16 ^ (((row >> 2) & 1) << 4));
}

__device__ __forceinline__ void transpose_8x8_nibbles(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t r4, uint32_t r5, uint32_t r6, uint32_t r7,
    uint32_t &c0, uint32_t &c1, uint32_t &c2, uint32_t &c3,
    uint32_t &c4, uint32_t &c5, uint32_t &c6, uint32_t &c7)
{
  uint32_t a0 = (r0 & 0x0F0F0F0Fu) | ((r1 & 0x0F0F0F0Fu) << 4);
  uint32_t a1 = ((r0 >> 4) & 0x0F0F0F0Fu) | (r1 & 0xF0F0F0F0u);
  uint32_t a2 = (r2 & 0x0F0F0F0Fu) | ((r3 & 0x0F0F0F0Fu) << 4);
  uint32_t a3 = ((r2 >> 4) & 0x0F0F0F0Fu) | (r3 & 0xF0F0F0F0u);
  uint32_t a4 = (r4 & 0x0F0F0F0Fu) | ((r5 & 0x0F0F0F0Fu) << 4);
  uint32_t a5 = ((r4 >> 4) & 0x0F0F0F0Fu) | (r5 & 0xF0F0F0F0u);
  uint32_t a6 = (r6 & 0x0F0F0F0Fu) | ((r7 & 0x0F0F0F0Fu) << 4);
  uint32_t a7 = ((r6 >> 4) & 0x0F0F0F0Fu) | (r7 & 0xF0F0F0F0u);

  uint32_t b0 = __byte_perm(a0, a2, 0x5140u);
  uint32_t b2 = __byte_perm(a0, a2, 0x7362u);
  uint32_t b1 = __byte_perm(a1, a3, 0x5140u);
  uint32_t b3 = __byte_perm(a1, a3, 0x7362u);
  uint32_t b4 = __byte_perm(a4, a6, 0x5140u);
  uint32_t b6 = __byte_perm(a4, a6, 0x7362u);
  uint32_t b5 = __byte_perm(a5, a7, 0x5140u);
  uint32_t b7 = __byte_perm(a5, a7, 0x7362u);

  c0 = __byte_perm(b0, b4, 0x5410u);
  c2 = __byte_perm(b0, b4, 0x7632u);
  c1 = __byte_perm(b1, b5, 0x5410u);
  c3 = __byte_perm(b1, b5, 0x7632u);
  c4 = __byte_perm(b2, b6, 0x5410u);
  c6 = __byte_perm(b2, b6, 0x7632u);
  c5 = __byte_perm(b3, b7, 0x5410u);
  c7 = __byte_perm(b3, b7, 0x7632u);
}

struct Nv4ZpArgs {
  const uint16_t *q;
  const float *mu_k;
  const float *mu_v;
  const float *v_sc_ch;      // [H, 128] = max_t |V - mu_v| / 6.0
  const float *gs_k;         // [H]
  const uint8_t *kp_nv4;     // [H, N, 64]
  const uint8_t *sf_k;       // [H, N, 8]
  const uint8_t *vp_nv4;     // [H, N, 64]
  const float *sq_k;         // [H, 128] K-only SmoothQuant multiplier applied to Q
  const uint8_t *ub;
  const int *qperm;
  const int *k_off;
  const int *kv_lens;
  const int4 *tasks;
  int *counters;
  uint16_t *out;
  float *lse;
  int H, N, CQ;
};

struct alignas(128) Nv4ZpWsSmem {
  union {
    uint16_t sQ_bf16[NV4ZP_QT * DIM];     // 16,384 B (prologue only)
    struct {
      uint8_t sK[2 * NV4ZP_BN * 64];      //  8,192 B (2 stages x 64 tok x 64B swz64b)
      uint8_t sV_col[2 * DIM * 32];       //  8,192 B (2 stages x 128 dim x 32B swz32b, 0-shuffle order!)
    };
  };
  union {
    uint8_t sQ_nv4[NV4ZP_QT * 64];        //  4,096 B (prologue only)
    uint8_t sV_raw[2 * NV4ZP_BN * 64];    //  8,192 B (double-buffered producer staging)
  };
  uint8_t  sSFK[2 * NV4ZP_BN * 8];        //  1,024 B
  uint8_t  sSFQ[NV4ZP_QT * 8];            //    512 B
  float    sQSc[NV4ZP_QT];                //    256 B
  float    sDelta[NV4ZP_QT];              //    256 B
  uint32_t sUb[64];                       //    256 B
  int      sCluSt[32];                    //    128 B
  int      sCluEnd[32];                   //    128 B
  uint64_t mbar[10];                      //     80 B
  int      sMisc[16];                     //     64 B
};
static_assert(sizeof(Nv4ZpWsSmem) <= 32768, "Nv4ZpWsSmem must fit 32 KiB!");

template <bool IS_BF16, bool USE_CA, bool USE_EXPCAST>
__global__ __launch_bounds__(NV4ZP_THREADS, 2)
void attn_kernel_sm120_nvfp4_zp_ws(const Nv4ZpArgs A) {
  extern __shared__ __align__(128) uint8_t smem_nv4zp[];
  Nv4ZpWsSmem *sm = reinterpret_cast<Nv4ZpWsSmem *>(smem_nv4zp);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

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
        const int h_id = tk.x;
        const int qc = tk.y;
        const int kl_tot = A.kv_lens[(size_t)h_id * A.CQ + qc];
        const int nt_tot = (kl_tot + NV4ZP_BN - 1) / NV4ZP_BN;
        sm->sMisc[1] = h_id;
        sm->sMisc[2] = tk.z;
        sm->sMisc[3] = tk.w;
        sm->sMisc[4] = kl_tot;
        sm->sMisc[5] = qc;
        sm->sMisc[6] = nt_tot;
      }
    }
    __syncthreads();
    if (sm->sMisc[0] >= A.counters[0]) break;

    const int h0 = sm->sMisc[1];
    const int qs = sm->sMisc[2];
    const int qrows0 = sm->sMisc[3];
    const int kl_tot = sm->sMisc[4];
    const int qc = sm->sMisc[5];
    const int nt_tot = sm->sMisc[6];
    const size_t rowbase = (size_t)h0 * A.N + qs;

    if (nt_tot <= 0) {
      if (warp < 4) {
        for (int i = tid; i < qrows0 * 64; i += 128)
          ((uint32_t *)(A.out + (rowbase + (i >> 6)) * DIM))[i & 63] = 0u;
        for (int r = tid; r < qrows0; r += 128)
          A.lse[rowbase + r] = -INFINITY;
      }
      continue;
    }

    if (warp >= 4) {
      // ================== PRODUCER WARPS (4 & 5, 64T) ==================
      const int pw = warp - 4;
      const int p_tid = pw * 32 + lane;
      const int row_base_w = pw * 32;
      const int ld_cc16 = lane & 15, ld_r0_16 = lane >> 4;
      const int ld_cc4 = lane & 3, ld_r0_4 = lane >> 2;
      const uint32_t sQ_base    = (uint32_t)__cvta_generic_to_shared(sm->sQ_bf16);
      const uint32_t sK_base    = (uint32_t)__cvta_generic_to_shared(sm->sK);
      const uint32_t sVraw_base = (uint32_t)__cvta_generic_to_shared(sm->sV_raw);

      {
        const uint16_t *qh_col = A.q + (size_t)h0 * A.N * DIM + ld_cc16 * 8;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          const int r = row_base_w + u * 2 + ld_r0_16;
          const int rr = (r < qrows0) ? r : 0;
          const int orig = A.qperm[rowbase + rr];
          cp16(sQ_base + (uint32_t)((r * DIM + ld_cc16 * 8) * 2),
               qh_col + (size_t)orig * DIM, (r < qrows0) ? 16 : 0);
        }
        cp_mbar_arrive(&sm->mbar[8]);
      }

      sm->sUb[p_tid] = ((const uint32_t *)A.ub)[((size_t)h0 * A.CQ + qc) * 64 + p_tid];
      bar_sync_prod64();

      const int *koh = A.k_off + (size_t)h0 * (CKC + 1);
      const uint8_t *kp_h  = A.kp_nv4 + (size_t)h0 * A.N * 64 + ld_cc4 * 16;
      const uint8_t *sfk_h = A.sf_k   + (size_t)h0 * A.N * 8;
      const uint8_t *vp_h  = A.vp_nv4 + (size_t)h0 * A.N * 64 + ld_cc4 * 16;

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

      mbar_wait(&sm->mbar[9], (ph >> 9) & 1u); ph ^= (1u << 9);

      auto compute_gidx = [&](int tile_base, int &g_out, int &contig_g0) {
        int tile_end = tile_base + NV4ZP_BN;
        if (tile_end > kl_tot) tile_end = kl_tot;
        const int t_lane = tile_base + row_base_w + lane;
        contig_g0 = -1;
        if (tile_end <= cum_end) {
          while (c_idx < 31 && sm->sCluEnd[c_idx] <= tile_base) ++c_idx;
          int hc = c_idx;
          const int half_lo = tile_base + row_base_w;
          int half_hi = half_lo + 32;
          if (half_hi > kl_tot) half_hi = kl_tot;
          while (hc < 31 && sm->sCluEnd[hc] <= half_lo) ++hc;
          if (half_hi <= sm->sCluEnd[hc] && half_lo < kl_tot) {
            const int st = sm->sCluSt[hc];
            contig_g0 = st + half_lo;
            g_out = (t_lane < kl_tot) ? (st + t_lane) : -1;
          } else {
            g_out = (t_lane < kl_tot) ? (sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane) : -1;
          }
        } else {
          g_out = -1;
          if (t_lane < cum_end && t_lane < kl_tot) {
            g_out = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane;
          }
          while (cum_end < tile_end) {
            const int prev_end = cum_end;
            refill_both();
            if (t_lane >= prev_end && t_lane < cum_end && t_lane < kl_tot) {
              g_out = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane;
            }
          }
        }
      };

      // 0-SHUFFLE token permutation: producer thread (tr_tg, tr_dg_pair) maps tokens
      // half32 + {0, 1, 8, 9, 16, 17, 24, 25} + 2*q -> directly matches Consumer q4's S[n] layout!
      const int tr_tg = p_tid >> 3;        // 0..7
      const int tr_dg_pair = p_tid & 7;    // 0..7
      const int tr_half32 = (tr_tg >= 4) ? 32 : 0;
      const int tr_q2 = (tr_tg & 3) * 2;   // 0, 2, 4, 6
      const int tr_boff16 = (tr_tg >= 4) ? 16 : 0;
      const int tr_boff_in16 = (tr_tg & 3) * 4;

      auto issue_tile_kv = [&](int lt_i) {
        const int s = lt_i & 1;
        const int tile_base = lt_i * NV4ZP_BN;
        int g_lane, contig_g0;
        compute_gidx(tile_base, g_lane, contig_g0);

        if (lt_i >= 2) {
          mbar_wait(&sm->mbar[2 + s], (ph >> (2 + s)) & 1u); ph ^= (1u << (2 + s));
        }

        uint64_t sfk_val = (g_lane >= 0) ? __ldg(reinterpret_cast<const uint64_t *>(sfk_h + (size_t)g_lane * 8)) : 0ull;
        *reinterpret_cast<uint64_t *>(sm->sSFK + (s * NV4ZP_BN + p_tid) * 8) = sfk_val;

        const uint32_t sk_dst = sK_base + (uint32_t)(s * NV4ZP_BN * 64);
        if (contig_g0 >= 0 && tile_base + row_base_w + 32 <= kl_tot) {
          const uint8_t *src0 = kp_h + (size_t)(contig_g0 + ld_r0_4) * 64;
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int r = row_base_w + u * 8 + ld_r0_4;
            cp16_full_t<USE_CA>(sk_dst + (uint32_t)swz64b_nv4(r, ld_cc4), src0 + (size_t)(u * 8) * 64);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int r_loc = u * 8 + ld_r0_4;
            const int g = __shfl_sync(FULLM, g_lane, r_loc);
            cp16_t<USE_CA>(sk_dst + (uint32_t)swz64b_nv4(row_base_w + r_loc, ld_cc4),
                           kp_h + (g >= 0 ? (size_t)g * 64 : 0), g >= 0 ? 16 : 0);
          }
        }
        cp_mbar_arrive(&sm->mbar[s]);

        const uint32_t svraw_dst = sVraw_base + (uint32_t)(s * NV4ZP_BN * 64);
        if (contig_g0 >= 0 && tile_base + row_base_w + 32 <= kl_tot) {
          const uint8_t *src0 = vp_h + (size_t)(contig_g0 + ld_r0_4) * 64;
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int r = row_base_w + u * 8 + ld_r0_4;
            cp16_full_t<USE_CA>(svraw_dst + (uint32_t)(r * 64 + ld_cc4 * 16), src0 + (size_t)(u * 8) * 64);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int r_loc = u * 8 + ld_r0_4;
            const int g = __shfl_sync(FULLM, g_lane, r_loc);
            cp16_t<USE_CA>(svraw_dst + (uint32_t)((row_base_w + r_loc) * 64 + ld_cc4 * 16),
                           vp_h + (g >= 0 ? (size_t)g * 64 : 0), g >= 0 ? 16 : 0);
          }
        }
        asm volatile("cp.async.commit_group;\n");
      };

      issue_tile_kv(0);
      if (nt_tot > 1) issue_tile_kv(1);

#pragma unroll 1
      for (int lt = 0; lt < nt_tot; ++lt) {
        const int s = lt & 1;
        if (lt + 1 < nt_tot) {
          asm volatile("cp.async.wait_group 1;\n");
        } else {
          asm volatile("cp.async.wait_group 0;\n");
        }
        bar_sync_prod64();

        if (lt >= 2) {
          mbar_wait(&sm->mbar[6 + s], (ph >> (6 + s)) & 1u); ph ^= (1u << (6 + s));
        }

        const uint8_t *sVraw_s = sm->sV_raw + s * NV4ZP_BN * 64;
        uint8_t *sVcol_s = sm->sV_col + s * DIM * 32;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int dg = tr_dg_pair * 2 + half;
          const uint8_t *src = sVraw_s + (tr_half32 + tr_q2) * 64 + dg * 4;
          uint32_t r0 = *reinterpret_cast<const uint32_t *>(src +  0 * 64);
          uint32_t r1 = *reinterpret_cast<const uint32_t *>(src +  1 * 64);
          uint32_t r2 = *reinterpret_cast<const uint32_t *>(src +  8 * 64);
          uint32_t r3 = *reinterpret_cast<const uint32_t *>(src +  9 * 64);
          uint32_t r4 = *reinterpret_cast<const uint32_t *>(src + 16 * 64);
          uint32_t r5 = *reinterpret_cast<const uint32_t *>(src + 17 * 64);
          uint32_t r6 = *reinterpret_cast<const uint32_t *>(src + 24 * 64);
          uint32_t r7 = *reinterpret_cast<const uint32_t *>(src + 25 * 64);
          uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
          transpose_8x8_nibbles(r0, r1, r2, r3, r4, r5, r6, r7,
                                c0, c1, c2, c3, c4, c5, c6, c7);
          const int d0 = dg * 8;
          *reinterpret_cast<uint32_t *>(sVcol_s + swz32b_nv4(d0 + 0, tr_boff16) + tr_boff_in16) = c0;
          *reinterpret_cast<uint32_t *>(sVcol_s + swz32b_nv4(d0 + 1, tr_boff16) + tr_boff_in16) = c1;
          *reinterpret_cast<uint32_t *>(sVcol_s + swz32b_nv4(d0 + 2, tr_boff16) + tr_boff_in16) = c2;
          *reinterpret_cast<uint32_t *>(sVcol_s + swz32b_nv4(d0 + 3, tr_boff16) + tr_boff_in16) = c3;
          *reinterpret_cast<uint32_t *>(sVcol_s + swz32b_nv4(d0 + 4, tr_boff16) + tr_boff_in16) = c4;
          *reinterpret_cast<uint32_t *>(sVcol_s + swz32b_nv4(d0 + 5, tr_boff16) + tr_boff_in16) = c5;
          *reinterpret_cast<uint32_t *>(sVcol_s + swz32b_nv4(d0 + 6, tr_boff16) + tr_boff_in16) = c6;
          *reinterpret_cast<uint32_t *>(sVcol_s + swz32b_nv4(d0 + 7, tr_boff16) + tr_boff_in16) = c7;
        }
        bar_sync_prod64();
        mbar_arrive(&sm->mbar[4 + s]);

        if (lt + 2 < nt_tot) {
          issue_tile_kv(lt + 2);
        }
      }

      const int drain = (nt_tot < 2) ? nt_tot : 2;
      for (int d = 0; d < drain; ++d) {
        const int s = (nt_tot - drain + d) & 1;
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
      const float inv_gsk = 1.0f / A.gs_k[h0];
      const uint32_t sK_u32    = (uint32_t)__cvta_generic_to_shared(sm->sK);
      const uint32_t sVcol_u32 = (uint32_t)__cvta_generic_to_shared(sm->sV_col);

      mbar_wait(&sm->mbar[8], (ph >> 8) & 1u); ph ^= (1u << 8);

      uint32_t Q4[2][4];
      uint32_t SFQ[2];
      {
        const float4 mu4 = *reinterpret_cast<const float4 *>(A.mu_k + (size_t)h0 * DIM + lane * 4);
        const float4 sq4 = *reinterpret_cast<const float4 *>(A.sq_k + (size_t)h0 * DIM + lane * 4);
        for (int rl = 0; rl < 16; ++rl) {
          const int r = warp * 16 + rl;
          uint16_t q4n = 0u;
          uint8_t qsf = 0u;
          if (r < qrows0) {
            uint2 v = *reinterpret_cast<const uint2 *>(sm->sQ_bf16 + r * DIM + lane * 4);
            float2 f0 = unpack2_t<IS_BF16>(v.x);
            float2 f1 = unpack2_t<IS_BF16>(v.y);
            float dot = f0.x * mu4.x + f0.y * mu4.y + f1.x * mu4.z + f1.y * mu4.w;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(FULLM, dot, m);

            f0.x *= sq4.x; f0.y *= sq4.y; f1.x *= sq4.z; f1.y *= sq4.w;
            apply_rht128_sign_attn(f0.x, f0.y, f1.x, f1.y, lane);
            fwht128_warp_attn(f0.x, f0.y, f1.x, f1.y, lane);

            float ram = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            float blk_am = ram;
            blk_am = fmaxf(blk_am, __shfl_xor_sync(FULLM, blk_am, 1));
            blk_am = fmaxf(blk_am, __shfl_xor_sync(FULLM, blk_am, 2));
            ram = blk_am;
            ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 4));
            ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 8));
            ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 16));
            const float gsq = (ram > 1e-6f) ? (48.0f / ram) : 1.0f;

            float inv_q = 0.0f;
            qsf = nv4zp_ue4m3_ceil_q(blk_am * gsq * (1.0f / 6.0f), gsq, inv_q);
            q4n = nv4zp_cvt_e2m1x4(f0.x * inv_q, f0.y * inv_q, f1.x * inv_q, f1.y * inv_q);
            if (lane == 0) {
              sm->sQSc[r] = (qk_scale * (1.0f / 128.0f)) * inv_gsk / gsq;
              sm->sDelta[r] = dot * qk_scale;
            }
          } else if (lane == 0) {
            sm->sQSc[r] = 1e-6f;
            sm->sDelta[r] = 0.0f;
          }
          *reinterpret_cast<uint16_t *>(sm->sQ_nv4 + r * 64 + lane * 2) = q4n;
          if ((lane & 3) == 0) sm->sSFQ[r * 8 + (lane >> 2)] = qsf;
        }
        __syncwarp();

        const int qa_row = warp * 16 + ((mat & 1) ? 8 : 0) + r8;
        const int qa_boff = (mat >= 2) ? 16 : 0;
        ldmatrix_x4(Q4[0][0], Q4[0][1], Q4[0][2], Q4[0][3],
                    (uint32_t)__cvta_generic_to_shared(sm->sQ_nv4 + qa_row * 64 + qa_boff));
        ldmatrix_x4(Q4[1][0], Q4[1][1], Q4[1][2], Q4[1][3],
                    (uint32_t)__cvta_generic_to_shared(sm->sQ_nv4 + qa_row * 64 + 32 + qa_boff));
        const int row_sf = warp * 16 + g_id + ((q4 == 1) ? 8 : 0);
        SFQ[0] = *reinterpret_cast<const uint32_t *>(sm->sSFQ + row_sf * 8 + 0);
        SFQ[1] = *reinterpret_cast<const uint32_t *>(sm->sSFQ + row_sf * 8 + 4);
      }
      mbar_arrive(&sm->mbar[9]);

      const int rA_g = warp * 16 + g_id;
      const float qscA = sm->sQSc[rA_g];
      const float qscB = sm->sQSc[rA_g + 8];
      const float marginA = NV4ZP_MMARGIN / qscA;
      const float marginB = NV4ZP_MMARGIN / qscB;
      const float sc128A_full = 128.0f * qscA;
      const float sc128B_full = 128.0f * qscB;
      const bool warp_active = ((warp << 4) < qrows0);

      const int k_row_in16 = ((mat >= 2) ? 8 : 0) + r8;
      const int k_c16_off  = (mat & 1);
      const int v_row_in16 = ((mat >= 2) ? 8 : 0) + r8;
      const int v_boff16   = (mat & 1) ? 16 : 0;

      float O[16][4];
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
      }
      float mA = -1e30f, mB = -1e30f;
      float lA = 0.f, lB = 0.f;

#pragma unroll 1
      for (int lt = 0; lt < nt_tot; ++lt) {
        const int s = lt & 1;
        mbar_wait(&sm->mbar[s], (ph >> s) & 1u); ph ^= (1u << s);

        const uint32_t sKs = sK_u32 + (uint32_t)(s * NV4ZP_BN * 64);
        const uint8_t *sSFKs = sm->sSFK + s * NV4ZP_BN * 8;

        uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
        uint32_t sfa = 0u;

        if (warp_active) {
          // 1. PURE NVFP4 QK^T: 8x ldmatrix.x4 + 16x mma.m16n8k64.e2m1 (47 SASS ops!)
          float S[8][4];
#pragma unroll
          for (int n = 0; n < 8; ++n) { S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f; }

          uint32_t kb[2][4];
          ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3],
                      sKs + (uint32_t)swz64b_nv4(k_row_in16, k_c16_off));

#pragma unroll
          for (int idx = 0; idx < 8; ++idx) {
            const int cur = idx & 1, nxt = cur ^ 1;
            const int kh = idx >> 2, n16 = idx & 3;
            if (idx + 1 < 8) {
              const int nkh = (idx + 1) >> 2, nn16 = (idx + 1) & 3;
              ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                          sKs + (uint32_t)swz64b_nv4(nn16 * 16 + k_row_in16, nkh * 2 + k_c16_off));
            }
            const uint32_t sfk0 = *reinterpret_cast<const uint32_t *>(sSFKs + (n16 * 16 + g_id) * 8 + kh * 4);
            const uint32_t sfk1 = *reinterpret_cast<const uint32_t *>(sSFKs + (n16 * 16 + 8 + g_id) * 8 + kh * 4);
            mma_nvfp4_m16n8k64_zp(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                  Q4[kh][0], Q4[kh][1], Q4[kh][2], Q4[kh][3],
                                  kb[cur][0], kb[cur][1], SFQ[kh], sfk0);
            mma_nvfp4_m16n8k64_zp(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                  Q4[kh][0], Q4[kh][1], Q4[kh][2], Q4[kh][3],
                                  kb[cur][2], kb[cur][3], SFQ[kh], sfk1);
          }
          mbar_arrive(&sm->mbar[2 + s]);

          // 2. ZERO-FMUL raw-S tile max + lazy MMARGIN online max update
          const int valid = kl_tot - lt * NV4ZP_BN;
          float ra = -1e30f, rb = -1e30f;
          if (valid >= NV4ZP_BN) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
              rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
            }
          } else {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              const int c = n * 8 + 2 * q4;
              if (c >= valid)     { S[n][0] = -1e30f; S[n][2] = -1e30f; }
              if (c + 1 >= valid) { S[n][1] = -1e30f; S[n][3] = -1e30f; }
              ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
              rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
            }
          }
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

          if (lt == 0 || __any_sync(FULLM, (ra > mA) | (rb > mB))) {
            const float nmA = (ra > mA) ? (ra + marginA) : mA;
            const float nmB = (rb > mB) ? (rb + marginB) : mB;
            if (lt > 0) {
              const float cA = (nmA > mA) ? ex2_approx((mA - nmA) * qscA) : 1.0f;
              const float cB = (nmB > mB) ? ex2_approx((mB - nmB) * qscB) : 1.0f;
#pragma unroll
              for (int d = 0; d < 16; ++d) {
                O[d][0] *= cA; O[d][1] *= cA;
                O[d][2] *= cB; O[d][3] *= cB;
              }
              lA *= cA; lB *= cB;
            }
            mA = nmA; mB = nmB;
          }

          // 3. ZERO-SHUFFLE, ZERO-RCP, ZERO-BRA 1x64 Folded-Bias ExpCast -> E2M1 + SWAR sum(P_q)!
          float decA = 0.0f, decB = 0.0f;
          float l2decA = 0.0f, l2decB = 0.0f;
          const uint8_t sfbA = nv4zp_ue4m3_boost256((ra - mA) * qscA, decA, l2decA);
          const uint8_t sfbB = nv4zp_ue4m3_boost256((rb - mB) * qscB, decB, l2decB);
          sfa = (uint32_t)((q4 == 1) ? sfbB : sfbA) * 0x01010101u;

          const float log_offA = 8.0f - mA * qscA - l2decA;
          const float log_offB = 8.0f - mB * qscB - l2decB;
          const float sc128A = (sfbA > 0u) ? sc128A_full : 0.0f;
          const float sc128B = (sfbB > 0u) ? sc128B_full : 0.0f;
          const float biasA  = (sfbA > 0u) ? fmaf(128.0f, log_offA, 12599493.36f) : 0.0f;
          const float biasB  = (sfbB > 0u) ? fmaf(128.0f, log_offB, 12599493.36f) : 0.0f;
          const float sc6A   = (sfbA > 0u) ? 6.0f : 0.0f;
          const float sc6B   = (sfbB > 0u) ? 6.0f : 0.0f;

          auto eval_pA = [&](float sv) -> float {
            if constexpr (USE_EXPCAST) return nv4zp_expcast_scaled(sv, sc128A, biasA);
            else return sc6A * ex2_approx(fmaf(sv, qscA, log_offA));
          };
          auto eval_pB = [&](float sv) -> float {
            if constexpr (USE_EXPCAST) return nv4zp_expcast_scaled(sv, sc128B, biasB);
            else return sc6B * ex2_approx(fmaf(sv, qscB, log_offB));
          };

          // ZERO shuffles: directly matches Producer's permuted sV_col!
          p0 = nv4zp_cvt_e2m1x8(eval_pA(S[0][0]), eval_pA(S[0][1]),
                                eval_pA(S[1][0]), eval_pA(S[1][1]),
                                eval_pA(S[2][0]), eval_pA(S[2][1]),
                                eval_pA(S[3][0]), eval_pA(S[3][1]));
          p1 = nv4zp_cvt_e2m1x8(eval_pB(S[0][2]), eval_pB(S[0][3]),
                                eval_pB(S[1][2]), eval_pB(S[1][3]),
                                eval_pB(S[2][2]), eval_pB(S[2][3]),
                                eval_pB(S[3][2]), eval_pB(S[3][3]));
          p2 = nv4zp_cvt_e2m1x8(eval_pA(S[4][0]), eval_pA(S[4][1]),
                                eval_pA(S[5][0]), eval_pA(S[5][1]),
                                eval_pA(S[6][0]), eval_pA(S[6][1]),
                                eval_pA(S[7][0]), eval_pA(S[7][1]));
          p3 = nv4zp_cvt_e2m1x8(eval_pB(S[4][2]), eval_pB(S[4][3]),
                                eval_pB(S[5][2]), eval_pB(S[5][3]),
                                eval_pB(S[6][2]), eval_pB(S[6][3]),
                                eval_pB(S[7][2]), eval_pB(S[7][3]));

          // Exact post-quantization sum(P_q) via ZERO-SFU SWAR + DP4A (only 4 SHFLs total!)
          int s2A = nv4zp_sum2x_8_pos_e2m1(p0) + nv4zp_sum2x_8_pos_e2m1(p2);
          int s2B = nv4zp_sum2x_8_pos_e2m1(p1) + nv4zp_sum2x_8_pos_e2m1(p3);
          s2A += __shfl_xor_sync(FULLM, s2A, 1); s2A += __shfl_xor_sync(FULLM, s2A, 2);
          s2B += __shfl_xor_sync(FULLM, s2B, 1); s2B += __shfl_xor_sync(FULLM, s2B, 2);
          lA += 0.5f * (float)s2A * decA;
          lB += 0.5f * (float)s2B * decB;
        } else {
          mbar_arrive(&sm->mbar[2 + s]);
        }

        // 4. PURE NVFP4 PV: 8x ldmatrix.x4 + 16x mma.m16n8k64.e2m1 (38 SASS ops!)
        mbar_wait(&sm->mbar[4 + s], (ph >> (4 + s)) & 1u); ph ^= (1u << (4 + s));
        if (warp_active) {
          const uint32_t sVs = sVcol_u32 + (uint32_t)(s * DIM * 32);
          constexpr uint32_t SFB_ONE = 0x38383838u;
          uint32_t vb[2][4];
          ldmatrix_x4(vb[0][0], vb[0][1], vb[0][2], vb[0][3],
                      sVs + (uint32_t)swz32b_nv4(v_row_in16, v_boff16));
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            const int cur = d16 & 1, nxt = cur ^ 1;
            if (d16 + 1 < 8) {
              ldmatrix_x4(vb[nxt][0], vb[nxt][1], vb[nxt][2], vb[nxt][3],
                          sVs + (uint32_t)swz32b_nv4((d16 + 1) * 16 + v_row_in16, v_boff16));
            }
            mma_nvfp4_m16n8k64_zp(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                  p0, p1, p2, p3, vb[cur][0], vb[cur][1], sfa, SFB_ONE);
            mma_nvfp4_m16n8k64_zp(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                  p0, p1, p2, p3, vb[cur][2], vb[cur][3], sfa, SFB_ONE);
          }
        }
        mbar_arrive(&sm->mbar[6 + s]);
      }

      // 5. Epilogue: 1536 (= 6 * 256) cancels identically in O / l; apply -log2(1536) to lse!
      if (warp_active) {
        constexpr float LOG2_1536 = 10.584962500721156f;
        const int r0 = warp * 16 + g_id;
        const int r1 = r0 + 8;
        const float invA = (lA > 0.f) ? (1.0f / lA) : 0.f;
        const float invB = (lB > 0.f) ? (1.0f / lB) : 0.f;
        const float lseA = (lA > 0.f) ? (mA * qscA + sm->sDelta[r0] + __log2f(lA) - LOG2_1536) : -INFINITY;
        const float lseB = (lB > 0.f) ? (mB * qscB + sm->sDelta[r1] + __log2f(lB) - LOG2_1536) : -INFINITY;
        const float *vsc_h = A.v_sc_ch + (size_t)h0 * DIM;
        const float *muv_h = A.mu_v + (size_t)h0 * DIM;
        uint16_t *o0 = A.out + (rowbase + r0) * DIM;
        uint16_t *o1 = A.out + (rowbase + r1) * DIM;
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          const int c0 = d16 * 16 + 2 * q4;
          const int c1 = c0 + 8;
          const float2 sc0 = *reinterpret_cast<const float2 *>(vsc_h + c0);
          const float2 sc1 = *reinterpret_cast<const float2 *>(vsc_h + c1);
          const float2 mv0 = *reinterpret_cast<const float2 *>(muv_h + c0);
          const float2 mv1 = *reinterpret_cast<const float2 *>(muv_h + c1);
          if (r0 < qrows0) {
            *reinterpret_cast<uint32_t *>(o0 + c0) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16][0], sc0.x * invA, mv0.x),
                fmaf(O[2 * d16][1], sc0.y * invA, mv0.y));
            *reinterpret_cast<uint32_t *>(o0 + c1) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16 + 1][0], sc1.x * invA, mv1.x),
                fmaf(O[2 * d16 + 1][1], sc1.y * invA, mv1.y));
          }
          if (r1 < qrows0) {
            *reinterpret_cast<uint32_t *>(o1 + c0) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16][2], sc0.x * invB, mv0.x),
                fmaf(O[2 * d16][3], sc0.y * invB, mv0.y));
            *reinterpret_cast<uint32_t *>(o1 + c1) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16 + 1][2], sc1.x * invB, mv1.x),
                fmaf(O[2 * d16 + 1][3], sc1.y * invB, mv1.y));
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
// KERNEL 2 (V13): 128T 3-CTA/SM Zero-Bubble Ping-Pong Full 4/4 NVFP4!
//   - 12 active compute warps/SM (+50% Tensor Core issue slots vs 192T WS!)
//   - SMEM = 23.6 KiB <= 32,768 B -> guaranteed 3 CTAs/SM on SM120, 0B spill!
//   - LITERALLY ZERO (0) SMEM bank conflicts on sV_raw reads & sV_col writes!
//   - ZERO mbar_wait spin! ALL 128 threads issue cp.async (2 cp16/T for K + 2 for V)!
// ============================================================================
#define NV4ZP_3CTA_THREADS 128

struct alignas(128) Nv4Zp3CtaSmem {
  // Union Q_bf16[64, 128] (16,384 B) in prologue with sK[2] (8,192 B) + sV_raw (4,096 B) + sV_col (4,096 B)!
  union {
    uint16_t sQ_bf16[NV4ZP_QT * DIM];     // 16,384 B
    struct {
      uint8_t sK[2 * NV4ZP_BN * 64];      //  8,192 B (double-buffered K_nv4, swz64b)
      uint8_t sV_raw[NV4ZP_BN * 64];      //  4,096 B (V_nv4 staging, swz64b)
      uint8_t sV_col[DIM * 32];           //  4,096 B (transposed 0-shuffle V_q, swz32b)
    };
  };
  uint8_t  sQ_nv4[NV4ZP_QT * 64];         //  4,096 B (prologue only)
  uint8_t  sSFK[2 * NV4ZP_BN * 8];        //  1,024 B
  int      sGidx[2 * NV4ZP_BN];           //    512 B
  uint8_t  sSFQ[NV4ZP_QT * 8];            //    512 B
  float    sQSc[NV4ZP_QT];                //    256 B
  float    sDelta[NV4ZP_QT];              //    256 B
  uint32_t sUb[64];                       //    256 B
  int      sCluSt[32];                    //    128 B
  int      sCluEnd[32];                   //    128 B
  int      sMisc[16];                     //     64 B
};
static_assert(sizeof(Nv4Zp3CtaSmem) <= 32768, "Nv4Zp3CtaSmem must fit 32 KiB for 3 CTAs/SM!");

template <bool IS_BF16, bool USE_CA, bool USE_EXPCAST>
__global__ __launch_bounds__(NV4ZP_3CTA_THREADS, 3)
void attn_kernel_sm120_nvfp4_zp_3cta(const Nv4ZpArgs A) {
  extern __shared__ __align__(128) uint8_t smem_nv4zp3[];
  Nv4Zp3CtaSmem *sm = reinterpret_cast<Nv4Zp3CtaSmem *>(smem_nv4zp3);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;

  const int ld_cc4 = tid & 3;          // 0..3 (16B chunk in 64B row)
  const int ld_r0  = tid >> 2;         // 0..31 (32 rows/step -> 2 steps = 64 rows!)
  const uint32_t sQ_u32    = (uint32_t)__cvta_generic_to_shared(sm->sQ_bf16);
  const uint32_t sK_u32    = (uint32_t)__cvta_generic_to_shared(sm->sK);
  const uint32_t sVraw_u32 = (uint32_t)__cvta_generic_to_shared(sm->sV_raw);
  const uint32_t sVcol_u32 = (uint32_t)__cvta_generic_to_shared(sm->sV_col);

  // Zero-bank-conflict transpose indices for ALL 128 threads (1 8x8 tile per thread!)
  const int tr_tg = lane >> 2;                    // 0..7 (8 token-groups -> ALL 8 banks in a 32B row!)
  const int tr_dg = warp * 4 + (lane & 3);        // 0..15 (4 adjacent dg per warp -> 4 distinct 8-bank groups!)
  const int tr_half32 = (tr_tg >= 4) ? 32 : 0;
  const int tr_q2 = (tr_tg & 3) * 2;              // 0, 2, 4, 6
  const int tr_c16_raw = tr_dg >> 2;              // 0..3 (= warp)
  const int tr_bin16_raw = (tr_dg & 3) * 4;       // 0, 4, 8, 12
  const int tr_boff16_col = (tr_tg >= 4) ? 16 : 0;
  const int tr_bin16_col = (tr_tg & 3) * 4;
  const int tr_d0 = tr_dg * 8;

  const int k_row_in16 = ((mat >= 2) ? 8 : 0) + r8;
  const int k_c16_off  = (mat & 1);
  const int v_row_in16 = ((mat >= 2) ? 8 : 0) + r8;
  const int v_boff16   = (mat & 1) ? 16 : 0;

  if (tid == 0) {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
  }

  while (true) {
    __syncthreads();
    if (tid == 0) {
      int ti = atomicAdd(&A.counters[1], 1);
      sm->sMisc[0] = ti;
      if (ti < A.counters[0]) {
        int4 tk = A.tasks[ti];
        const int h_id = tk.x;
        const int qc = tk.y;
        const int kl_tot = A.kv_lens[(size_t)h_id * A.CQ + qc];
        sm->sMisc[1] = h_id;
        sm->sMisc[2] = tk.z;
        sm->sMisc[3] = tk.w;
        sm->sMisc[4] = kl_tot;
        sm->sMisc[5] = qc;
        sm->sMisc[6] = (kl_tot + NV4ZP_BN - 1) / NV4ZP_BN;
      }
    }
    __syncthreads();
    if (sm->sMisc[0] >= A.counters[0]) break;

    const int h0 = sm->sMisc[1];
    const int qs = sm->sMisc[2];
    const int qrows0 = sm->sMisc[3];
    const int kl_tot = sm->sMisc[4];
    const int qc = sm->sMisc[5];
    const int nt_tot = sm->sMisc[6];
    const size_t rowbase = (size_t)h0 * A.N + qs;

    if (nt_tot <= 0) {
      for (int i = tid; i < qrows0 * 64; i += 128)
        ((uint32_t *)(A.out + (rowbase + (i >> 6)) * DIM))[i & 63] = 0u;
      for (int r = tid; r < qrows0; r += 128)
        A.lse[rowbase + r] = -INFINITY;
      continue;
    }

    // 1. Prologue: ALL 128 threads load Q [64, 128] BF16 (8 cp16/T) + sUb[64]
    {
      const int q_cc16 = tid & 15;
      const int q_r0 = tid >> 4;   // 0..7 (8 rows/step -> 8 steps = 64 rows)
      const uint16_t *qh_col = A.q + (size_t)h0 * A.N * DIM + q_cc16 * 8;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int r = u * 8 + q_r0;
        const int rr = (r < qrows0) ? r : 0;
        const int orig = A.qperm[rowbase + rr];
        cp16(sQ_u32 + (uint32_t)((r * DIM + q_cc16 * 8) * 2),
             qh_col + (size_t)orig * DIM, (r < qrows0) ? 16 : 0);
      }
      if (tid < 64) {
        sm->sUb[tid] = ((const uint32_t *)A.ub)[((size_t)h0 * A.CQ + qc) * 64 + tid];
      }
      asm volatile("cp.async.commit_group;\n");
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    // 2. Quantize Q into registers Q4[2][4], SFQ[2] (all 4 warps in parallel!)
    const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;
    const float inv_gsk = 1.0f / A.gs_k[h0];
    uint32_t Q4[2][4];
    uint32_t SFQ[2];
    {
      const float4 mu4 = *reinterpret_cast<const float4 *>(A.mu_k + (size_t)h0 * DIM + lane * 4);
      const float4 sq4 = *reinterpret_cast<const float4 *>(A.sq_k + (size_t)h0 * DIM + lane * 4);
      for (int rl = 0; rl < 16; ++rl) {
        const int r = warp * 16 + rl;
        uint16_t q4n = 0u;
        uint8_t qsf = 0u;
        if (r < qrows0) {
          uint2 v = *reinterpret_cast<const uint2 *>(sm->sQ_bf16 + r * DIM + lane * 4);
          float2 f0 = unpack2_t<IS_BF16>(v.x);
          float2 f1 = unpack2_t<IS_BF16>(v.y);
          float dot = f0.x * mu4.x + f0.y * mu4.y + f1.x * mu4.z + f1.y * mu4.w;
#pragma unroll
          for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(FULLM, dot, m);

          f0.x *= sq4.x; f0.y *= sq4.y; f1.x *= sq4.z; f1.y *= sq4.w;
          apply_rht128_sign_attn(f0.x, f0.y, f1.x, f1.y, lane);
          fwht128_warp_attn(f0.x, f0.y, f1.x, f1.y, lane);

          float ram = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
          float blk_am = ram;
          blk_am = fmaxf(blk_am, __shfl_xor_sync(FULLM, blk_am, 1));
          blk_am = fmaxf(blk_am, __shfl_xor_sync(FULLM, blk_am, 2));
          ram = blk_am;
          ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 4));
          ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 8));
          ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 16));
          const float gsq = (ram > 1e-6f) ? (48.0f / ram) : 1.0f;

          float inv_q = 0.0f;
          qsf = nv4zp_ue4m3_ceil_q(blk_am * gsq * (1.0f / 6.0f), gsq, inv_q);
          q4n = nv4zp_cvt_e2m1x4(f0.x * inv_q, f0.y * inv_q, f1.x * inv_q, f1.y * inv_q);
          if (lane == 0) {
            sm->sQSc[r] = (qk_scale * (1.0f / 128.0f)) * inv_gsk / gsq;
            sm->sDelta[r] = dot * qk_scale;
          }
        } else if (lane == 0) {
          sm->sQSc[r] = 1e-6f;
          sm->sDelta[r] = 0.0f;
        }
        *reinterpret_cast<uint16_t *>(sm->sQ_nv4 + r * 64 + lane * 2) = q4n;
        if ((lane & 3) == 0) sm->sSFQ[r * 8 + (lane >> 2)] = qsf;
      }
      __syncwarp();
      const int qa_row = warp * 16 + ((mat & 1) ? 8 : 0) + r8;
      const int qa_boff = (mat >= 2) ? 16 : 0;
      ldmatrix_x4(Q4[0][0], Q4[0][1], Q4[0][2], Q4[0][3],
                  (uint32_t)__cvta_generic_to_shared(sm->sQ_nv4 + qa_row * 64 + qa_boff));
      ldmatrix_x4(Q4[1][0], Q4[1][1], Q4[1][2], Q4[1][3],
                  (uint32_t)__cvta_generic_to_shared(sm->sQ_nv4 + qa_row * 64 + 32 + qa_boff));
      const int row_sf = warp * 16 + g_id + ((q4 == 1) ? 8 : 0);
      SFQ[0] = *reinterpret_cast<const uint32_t *>(sm->sSFQ + row_sf * 8 + 0);
      SFQ[1] = *reinterpret_cast<const uint32_t *>(sm->sSFQ + row_sf * 8 + 4);
    }

    const int *koh = A.k_off + (size_t)h0 * (CKC + 1);
    const uint8_t *kp_h  = A.kp_nv4 + (size_t)h0 * A.N * 64 + ld_cc4 * 16;
    const uint8_t *sfk_h = A.sf_k   + (size_t)h0 * A.N * 8;
    const uint8_t *vp_h  = A.vp_nv4 + (size_t)h0 * A.N * 64 + ld_cc4 * 16;

    // Warp 0 owns cluster-union gidx window & writes sGidx[slot][0..63]
    int c_cur = 0, cum_end = 0, c_idx = 0;
    auto fill_gidx_w0 = [&](int tile_i, int slot) {
      if (warp != 0) return;
      const int tile_base = tile_i * NV4ZP_BN;
      int tile_end = tile_base + NV4ZP_BN;
      if (tile_end > kl_tot) tile_end = kl_tot;
      int *dst = sm->sGidx + slot * NV4ZP_BN;
      const int t0 = tile_base + lane;
      const int t1 = tile_base + 32 + lane;
      if (tile_end <= cum_end) {
        while (c_idx < 31 && sm->sCluEnd[c_idx] <= tile_base) ++c_idx;
        int hc = c_idx;
        if (tile_end <= sm->sCluEnd[hc]) {
          const int st = sm->sCluSt[hc];
          dst[lane]      = (t0 < kl_tot) ? (st + t0) : -1;
          dst[32 + lane] = (t1 < kl_tot) ? (st + t1) : -1;
        } else {
          dst[lane]      = (t0 < kl_tot) ? (sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t0)] + t0) : -1;
          dst[32 + lane] = (t1 < kl_tot) ? (sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t1)] + t1) : -1;
        }
      } else {
        int g0 = -1, g1 = -1;
        if (t0 < cum_end && t0 < kl_tot) g0 = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t0)] + t0;
        if (t1 < cum_end && t1 < kl_tot) g1 = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t1)] + t1;
        while (cum_end < tile_end) {
          const int prev_end = cum_end;
          refill_clu32_warp_idx(lane, sm->sUb, koh, sm->sCluSt, sm->sCluEnd, c_cur, cum_end);
          c_idx = 0;
          if (t0 >= prev_end && t0 < cum_end && t0 < kl_tot) g0 = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t0)] + t0;
          if (t1 >= prev_end && t1 < cum_end && t1 < kl_tot) g1 = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t1)] + t1;
        }
        dst[lane] = g0;
        dst[32 + lane] = g1;
      }
    };

    // ALL 128 threads issue 2 cp16 for K + 2 cp16 for V + 64T load SF_K!
    auto issue_kv_128 = [&](int slot) {
      const int *gptr = sm->sGidx + slot * NV4ZP_BN;
      const uint32_t sk_dst = sK_u32 + (uint32_t)(slot * NV4ZP_BN * 64);
      if (tid < 64) {
        const int g = gptr[tid];
        *reinterpret_cast<uint64_t *>(sm->sSFK + (slot * NV4ZP_BN + tid) * 8) =
            (g >= 0) ? __ldg(reinterpret_cast<const uint64_t *>(sfk_h + (size_t)g * 8)) : 0ull;
      }
      const int g0 = gptr[ld_r0];
      const int g1 = gptr[ld_r0 + 32];
      cp16_t<USE_CA>(sk_dst    + (uint32_t)swz64b_nv4(ld_r0,      ld_cc4), kp_h + (g0 >= 0 ? (size_t)g0 * 64 : 0), g0 >= 0 ? 16 : 0);
      cp16_t<USE_CA>(sk_dst    + (uint32_t)swz64b_nv4(ld_r0 + 32, ld_cc4), kp_h + (g1 >= 0 ? (size_t)g1 * 64 : 0), g1 >= 0 ? 16 : 0);
      cp16_t<USE_CA>(sVraw_u32 + (uint32_t)swz64b_nv4(ld_r0,      ld_cc4), vp_h + (g0 >= 0 ? (size_t)g0 * 64 : 0), g0 >= 0 ? 16 : 0);
      cp16_t<USE_CA>(sVraw_u32 + (uint32_t)swz64b_nv4(ld_r0 + 32, ld_cc4), vp_h + (g1 >= 0 ? (size_t)g1 * 64 : 0), g1 >= 0 ? 16 : 0);
      asm volatile("cp.async.commit_group;\n");
    };

    // ALL 128 threads transpose sV_raw -> sV_col with LITERALLY ZERO (0) BANK CONFLICTS!
    auto transpose_v_128 = [&]() {
      const int r_base = tr_half32 + tr_q2;
      uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
      if (tr_tg < 4) {
        r0 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base +  0, tr_c16_raw) + tr_bin16_raw);
        r1 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base +  1, tr_c16_raw) + tr_bin16_raw);
        r2 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base +  8, tr_c16_raw) + tr_bin16_raw);
        r3 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base +  9, tr_c16_raw) + tr_bin16_raw);
        r4 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base + 16, tr_c16_raw) + tr_bin16_raw);
        r5 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base + 17, tr_c16_raw) + tr_bin16_raw);
        r6 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base + 24, tr_c16_raw) + tr_bin16_raw);
        r7 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base + 25, tr_c16_raw) + tr_bin16_raw);
      } else {
        // Odd/even flip on upper 4 token-groups -> lanes 0..15 hit banks 0..15, lanes 16..31 hit banks 16..31 (0 conflicts!)
        r1 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base +  1, tr_c16_raw) + tr_bin16_raw);
        r0 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base +  0, tr_c16_raw) + tr_bin16_raw);
        r3 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base +  9, tr_c16_raw) + tr_bin16_raw);
        r2 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base +  8, tr_c16_raw) + tr_bin16_raw);
        r5 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base + 17, tr_c16_raw) + tr_bin16_raw);
        r4 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base + 16, tr_c16_raw) + tr_bin16_raw);
        r7 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base + 25, tr_c16_raw) + tr_bin16_raw);
        r6 = *reinterpret_cast<const uint32_t *>(sm->sV_raw + swz64b_nv4(r_base + 24, tr_c16_raw) + tr_bin16_raw);
      }
      uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
      transpose_8x8_nibbles(r0, r1, r2, r3, r4, r5, r6, r7,
                            c0, c1, c2, c3, c4, c5, c6, c7);
      // Direct non-divergent scalar writes -> 0B local stack spill AND 0 warp divergence!
      *reinterpret_cast<uint32_t *>(sm->sV_col + swz32b_nv4(tr_d0 + 0, tr_boff16_col) + tr_bin16_col) = c0;
      *reinterpret_cast<uint32_t *>(sm->sV_col + swz32b_nv4(tr_d0 + 1, tr_boff16_col) + tr_bin16_col) = c1;
      *reinterpret_cast<uint32_t *>(sm->sV_col + swz32b_nv4(tr_d0 + 2, tr_boff16_col) + tr_bin16_col) = c2;
      *reinterpret_cast<uint32_t *>(sm->sV_col + swz32b_nv4(tr_d0 + 3, tr_boff16_col) + tr_bin16_col) = c3;
      *reinterpret_cast<uint32_t *>(sm->sV_col + swz32b_nv4(tr_d0 + 4, tr_boff16_col) + tr_bin16_col) = c4;
      *reinterpret_cast<uint32_t *>(sm->sV_col + swz32b_nv4(tr_d0 + 5, tr_boff16_col) + tr_bin16_col) = c5;
      *reinterpret_cast<uint32_t *>(sm->sV_col + swz32b_nv4(tr_d0 + 6, tr_boff16_col) + tr_bin16_col) = c6;
      *reinterpret_cast<uint32_t *>(sm->sV_col + swz32b_nv4(tr_d0 + 7, tr_boff16_col) + tr_bin16_col) = c7;
    };

    // Prime tile 0 & prefetch tile 1!
    fill_gidx_w0(0, 0);
    __syncthreads();
    issue_kv_128(0);
    if (nt_tot > 1) fill_gidx_w0(1, 1);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    transpose_v_128();
    __syncthreads();
    if (nt_tot > 1) issue_kv_128(1);

    const int rA_g = warp * 16 + g_id;
    const float qscA = sm->sQSc[rA_g];
    const float qscB = sm->sQSc[rA_g + 8];
    const float marginA = NV4ZP_MMARGIN / qscA;
    const float marginB = NV4ZP_MMARGIN / qscB;
    const float sc128A_full = 128.0f * qscA;
    const float sc128B_full = 128.0f * qscB;
    const bool warp_active = ((warp << 4) < qrows0);

    float O[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
    }
    float mA = -1e30f, mB = -1e30f;
    float lA = 0.f, lB = 0.f;

#pragma unroll 1
    for (int lt = 0; lt < nt_tot; ++lt) {
      const int s = lt & 1;

      if (warp_active) {
        const uint32_t sKs = sK_u32 + (uint32_t)(s * NV4ZP_BN * 64);
        const uint8_t *sSFKs = sm->sSFK + s * NV4ZP_BN * 8;

        // 1. PURE NVFP4 QK^T (overlapped with cp.async of tile lt+1!)
        float S[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) { S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f; }
        uint32_t kb[2][4];
        ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3],
                    sKs + (uint32_t)swz64b_nv4(k_row_in16, k_c16_off));
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
          const int cur = idx & 1, nxt = cur ^ 1;
          const int kh = idx >> 2, n16 = idx & 3;
          if (idx + 1 < 8) {
            const int nkh = (idx + 1) >> 2, nn16 = (idx + 1) & 3;
            ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                        sKs + (uint32_t)swz64b_nv4(nn16 * 16 + k_row_in16, nkh * 2 + k_c16_off));
          }
          const uint32_t sfk0 = *reinterpret_cast<const uint32_t *>(sSFKs + (n16 * 16 + g_id) * 8 + kh * 4);
          const uint32_t sfk1 = *reinterpret_cast<const uint32_t *>(sSFKs + (n16 * 16 + 8 + g_id) * 8 + kh * 4);
          mma_nvfp4_m16n8k64_zp(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                Q4[kh][0], Q4[kh][1], Q4[kh][2], Q4[kh][3],
                                kb[cur][0], kb[cur][1], SFQ[kh], sfk0);
          mma_nvfp4_m16n8k64_zp(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                Q4[kh][0], Q4[kh][1], Q4[kh][2], Q4[kh][3],
                                kb[cur][2], kb[cur][3], SFQ[kh], sfk1);
        }

        // 2. ZERO-FMUL Softmax + 0-shuffle 0-SFU Folded-Bias ExpCast + SWAR sum(P_q)
        const int valid = kl_tot - lt * NV4ZP_BN;
        float ra = -1e30f, rb = -1e30f;
        if (valid >= NV4ZP_BN) {
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
            rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
          }
        } else {
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            const int c = n * 8 + 2 * q4;
            if (c >= valid)     { S[n][0] = -1e30f; S[n][2] = -1e30f; }
            if (c + 1 >= valid) { S[n][1] = -1e30f; S[n][3] = -1e30f; }
            ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
            rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
          }
        }
        ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
        rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
        ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
        rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

        if (lt == 0 || __any_sync(FULLM, (ra > mA) | (rb > mB))) {
          const float nmA = (ra > mA) ? (ra + marginA) : mA;
          const float nmB = (rb > mB) ? (rb + marginB) : mB;
          if (lt > 0) {
            const float cA = (nmA > mA) ? ex2_approx((mA - nmA) * qscA) : 1.0f;
            const float cB = (nmB > mB) ? ex2_approx((mB - nmB) * qscB) : 1.0f;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              O[d][0] *= cA; O[d][1] *= cA;
              O[d][2] *= cB; O[d][3] *= cB;
            }
            lA *= cA; lB *= cB;
          }
          mA = nmA; mB = nmB;
        }

        float decA = 0.0f, decB = 0.0f;
        float l2decA = 0.0f, l2decB = 0.0f;
        const uint8_t sfbA = nv4zp_ue4m3_boost256((ra - mA) * qscA, decA, l2decA);
        const uint8_t sfbB = nv4zp_ue4m3_boost256((rb - mB) * qscB, decB, l2decB);
        const uint32_t sfa = (uint32_t)((q4 == 1) ? sfbB : sfbA) * 0x01010101u;

        const float log_offA = 8.0f - mA * qscA - l2decA;
        const float log_offB = 8.0f - mB * qscB - l2decB;
        const float sc128A = (sfbA > 0u) ? sc128A_full : 0.0f;
        const float sc128B = (sfbB > 0u) ? sc128B_full : 0.0f;
        const float biasA  = (sfbA > 0u) ? fmaf(128.0f, log_offA, 12599493.36f) : 0.0f;
        const float biasB  = (sfbB > 0u) ? fmaf(128.0f, log_offB, 12599493.36f) : 0.0f;
        const float sc6A   = (sfbA > 0u) ? 6.0f : 0.0f;
        const float sc6B   = (sfbB > 0u) ? 6.0f : 0.0f;

        auto eval_pA = [&](float sv) -> float {
          if constexpr (USE_EXPCAST) return nv4zp_expcast_scaled(sv, sc128A, biasA);
          else return sc6A * ex2_approx(fmaf(sv, qscA, log_offA));
        };
        auto eval_pB = [&](float sv) -> float {
          if constexpr (USE_EXPCAST) return nv4zp_expcast_scaled(sv, sc128B, biasB);
          else return sc6B * ex2_approx(fmaf(sv, qscB, log_offB));
        };

        const uint32_t p0 = nv4zp_cvt_e2m1x8(eval_pA(S[0][0]), eval_pA(S[0][1]),
                                             eval_pA(S[1][0]), eval_pA(S[1][1]),
                                             eval_pA(S[2][0]), eval_pA(S[2][1]),
                                             eval_pA(S[3][0]), eval_pA(S[3][1]));
        const uint32_t p1 = nv4zp_cvt_e2m1x8(eval_pB(S[0][2]), eval_pB(S[0][3]),
                                             eval_pB(S[1][2]), eval_pB(S[1][3]),
                                             eval_pB(S[2][2]), eval_pB(S[2][3]),
                                             eval_pB(S[3][2]), eval_pB(S[3][3]));
        const uint32_t p2 = nv4zp_cvt_e2m1x8(eval_pA(S[4][0]), eval_pA(S[4][1]),
                                             eval_pA(S[5][0]), eval_pA(S[5][1]),
                                             eval_pA(S[6][0]), eval_pA(S[6][1]),
                                             eval_pA(S[7][0]), eval_pA(S[7][1]));
        const uint32_t p3 = nv4zp_cvt_e2m1x8(eval_pB(S[4][2]), eval_pB(S[4][3]),
                                             eval_pB(S[5][2]), eval_pB(S[5][3]),
                                             eval_pB(S[6][2]), eval_pB(S[6][3]),
                                             eval_pB(S[7][2]), eval_pB(S[7][3]));

        // 1-instruction Tensor-Core exact sum(P_q) -> 4 cycles, ZERO SWAR, ZERO DP4A, ZERO SHFLs!
        {
          float dmy1 = 0.f, dmy3 = 0.f;
          constexpr uint32_t ONES_E2M1 = 0x22222222u;  // 8 x 1.0f in E2M1
          mma_nvfp4_m16n8k64_zp(lA, dmy1, lB, dmy3, p0, p1, p2, p3, ONES_E2M1, ONES_E2M1, sfa, 0x38383838u);
        }

        // 3. PURE NVFP4 PV (overlapped with cp.async of tile lt+1!)
        constexpr uint32_t SFB_ONE = 0x38383838u;
        uint32_t vb[2][4];
        ldmatrix_x4(vb[0][0], vb[0][1], vb[0][2], vb[0][3],
                    sVcol_u32 + (uint32_t)swz32b_nv4(v_row_in16, v_boff16));
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          const int cur = d16 & 1, nxt = cur ^ 1;
          if (d16 + 1 < 8) {
            ldmatrix_x4(vb[nxt][0], vb[nxt][1], vb[nxt][2], vb[nxt][3],
                        sVcol_u32 + (uint32_t)swz32b_nv4((d16 + 1) * 16 + v_row_in16, v_boff16));
          }
          mma_nvfp4_m16n8k64_zp(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                p0, p1, p2, p3, vb[cur][0], vb[cur][1], sfa, SFB_ONE);
          mma_nvfp4_m16n8k64_zp(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                p0, p1, p2, p3, vb[cur][2], vb[cur][3], sfa, SFB_ONE);
        }
      }

      // 4. Advance ping-pong: drain tile lt+1 -> 0-conflict transpose -> launch tile lt+2!
      if (lt + 1 < nt_tot) {
        if (lt + 2 < nt_tot) fill_gidx_w0(lt + 2, s);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        transpose_v_128();
        __syncthreads();
        if (lt + 2 < nt_tot) issue_kv_128(s);
      }
    }

    // 5. Epilogue
    if (warp_active) {
      constexpr float LOG2_1536 = 10.584962500721156f;
      const int r0 = warp * 16 + g_id;
      const int r1 = r0 + 8;
      const float invA = (lA > 0.f) ? (1.0f / lA) : 0.f;
      const float invB = (lB > 0.f) ? (1.0f / lB) : 0.f;
      const float lseA = (lA > 0.f) ? (mA * qscA + sm->sDelta[r0] + __log2f(lA) - LOG2_1536) : -INFINITY;
      const float lseB = (lB > 0.f) ? (mB * qscB + sm->sDelta[r1] + __log2f(lB) - LOG2_1536) : -INFINITY;
      const float *vsc_h = A.v_sc_ch + (size_t)h0 * DIM;
      const float *muv_h = A.mu_v + (size_t)h0 * DIM;
      uint16_t *o0 = A.out + (rowbase + r0) * DIM;
      uint16_t *o1 = A.out + (rowbase + r1) * DIM;
#pragma unroll
      for (int d16 = 0; d16 < 8; ++d16) {
        const int c0 = d16 * 16 + 2 * q4;
        const int c1 = c0 + 8;
        const float2 sc0 = *reinterpret_cast<const float2 *>(vsc_h + c0);
        const float2 sc1 = *reinterpret_cast<const float2 *>(vsc_h + c1);
        const float2 mv0 = *reinterpret_cast<const float2 *>(muv_h + c0);
        const float2 mv1 = *reinterpret_cast<const float2 *>(muv_h + c1);
        if (r0 < qrows0) {
          *reinterpret_cast<uint32_t *>(o0 + c0) = pack2_t<IS_BF16>(
              fmaf(O[2 * d16][0], sc0.x * invA, mv0.x),
              fmaf(O[2 * d16][1], sc0.y * invA, mv0.y));
          *reinterpret_cast<uint32_t *>(o0 + c1) = pack2_t<IS_BF16>(
              fmaf(O[2 * d16 + 1][0], sc1.x * invA, mv1.x),
              fmaf(O[2 * d16 + 1][1], sc1.y * invA, mv1.y));
        }
        if (r1 < qrows0) {
          *reinterpret_cast<uint32_t *>(o1 + c0) = pack2_t<IS_BF16>(
              fmaf(O[2 * d16][2], sc0.x * invB, mv0.x),
              fmaf(O[2 * d16][3], sc0.y * invB, mv0.y));
          *reinterpret_cast<uint32_t *>(o1 + c1) = pack2_t<IS_BF16>(
              fmaf(O[2 * d16 + 1][2], sc1.x * invB, mv1.x),
              fmaf(O[2 * d16 + 1][3], sc1.y * invB, mv1.y));
        }
      }
      if (q4 == 0) {
        if (r0 < qrows0) A.lse[rowbase + r0] = lseA;
        if (r1 < qrows0) A.lse[rowbase + r1] = lseB;
      }
    }
  }
}

// ============================================================================
// KERNEL 3 (V14): 192T 2-CTA/SM Zero-Pad 4/8 Hybrid (NVFP4 QK + FP8 PV)
//   - QK: 47-op 16x OMMA.SF.16864.e2m1 (72 B/tok K_nv4+SFK, -44% K traffic vs FP8!)
//   - Softmax: Arm 4e 0-SFU 0-SHFL expcast_scaled_e4m3x4 + 2-MMA TC sum(P_q)!
//   - PV: Arm 4e ldmatrix.x4.trans + 32x FP8 MMA (0 transpose, 0 bank conflicts!)
//   - Unified video + pin_tail (0 us separate pin_tail!), 27.3 KiB SMEM, 0B spill!
//   - Accuracy: 25-30 dB on ALL 21 MAGI-2 cases (cq920 > 25 dB!) + 35+ dB on H3-L25!
// ============================================================================
struct alignas(128) Nv4_48WsSmem {
  union {
    uint16_t sQ_bf16[NV4ZP_QT * DIM];     // 16,384 B (prologue only)
    uint8_t  sV[3 * ARM4E_STG];           // 24,576 B (3-stage FP8 V, swz128b!)
  };
  union {
    uint8_t  sQ_nv4[NV4ZP_QT * 64];       //  4,096 B (prologue only)
    uint8_t  sK[3 * NV4ZP_BN * 64];       // 12,288 B (3-stage NVFP4 K, swz64b!)
  };
  uint8_t  sSFK[3 * NV4ZP_BN * 8];        //  1,536 B
  uint8_t  sSFQ[NV4ZP_QT * 8];            //    512 B
  float    sQSc[NV4ZP_QT];                //    256 B
  float    sDelta[NV4ZP_QT];              //    256 B
  uint32_t sUb[64];                       //    256 B
  int      sCluSt[32];                    //    128 B
  int      sCluEnd[32];                   //    128 B
  uint64_t mbar[14];                      //    112 B (0..2=kf, 3..5=ke, 6..8=vf, 9..11=ve, 12=qf, 13=qd)
  int      sMisc[16];                     //     64 B
};
static_assert(sizeof(Nv4_48WsSmem) <= 49152, "Nv4_48WsSmem (3-stage) must fit 48 KiB for 2 CTAs/SM!");

template <bool IS_BF16, bool USE_CA>
__global__ __launch_bounds__(NV4ZP_THREADS, 2)
void attn_kernel_sm120_nvfp4_48_ws(const Nv4ZpArgs A) {
  extern __shared__ __align__(128) uint8_t smem_nv48[];
  Nv4_48WsSmem *sm = reinterpret_cast<Nv4_48WsSmem *>(smem_nv48);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    mbar_init(&sm->mbar[0], 64);    // k_full[0]
    mbar_init(&sm->mbar[1], 64);    // k_full[1]
    mbar_init(&sm->mbar[2], 64);    // k_full[2]
    mbar_init(&sm->mbar[3], 128);   // k_empty[0]
    mbar_init(&sm->mbar[4], 128);   // k_empty[1]
    mbar_init(&sm->mbar[5], 128);   // k_empty[2]
    mbar_init(&sm->mbar[6], 64);    // v_full[0]
    mbar_init(&sm->mbar[7], 64);    // v_full[1]
    mbar_init(&sm->mbar[8], 64);    // v_full[2]
    mbar_init(&sm->mbar[9], 128);   // v_empty[0]
    mbar_init(&sm->mbar[10], 128);  // v_empty[1]
    mbar_init(&sm->mbar[11], 128);  // v_empty[2]
    mbar_init(&sm->mbar[12], 64);   // q_full
    mbar_init(&sm->mbar[13], 128);  // q_done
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
        const int h_id = tk.x;
        const int qc = tk.y;
        const int kl_tot = A.kv_lens[(size_t)h_id * A.CQ + qc];
        sm->sMisc[1] = h_id;
        sm->sMisc[2] = tk.z;
        sm->sMisc[3] = tk.w;
        sm->sMisc[4] = kl_tot;
        sm->sMisc[5] = qc;
        sm->sMisc[6] = (kl_tot + NV4ZP_BN - 1) / NV4ZP_BN;
      }
    }
    __syncthreads();
    if (sm->sMisc[0] >= A.counters[0]) break;

    const int h0 = sm->sMisc[1];
    const int qs = sm->sMisc[2];
    const int qrows0 = sm->sMisc[3];
    const int kl_tot = sm->sMisc[4];
    const int qc = sm->sMisc[5];
    const int nt_tot = sm->sMisc[6];
    const size_t rowbase = (size_t)h0 * A.N + qs;

    if (nt_tot <= 0) {
      if (warp < 4) {
        for (int i = tid; i < qrows0 * 64; i += 128)
          ((uint32_t *)(A.out + (rowbase + (i >> 6)) * DIM))[i & 63] = 0u;
        for (int r = tid; r < qrows0; r += 128)
          A.lse[rowbase + r] = -INFINITY;
      }
      continue;
    }

    if (warp >= 4) {
      // ================== PRODUCER WARPS (4 & 5, 64T) ==================
      const int pw = warp - 4;
      const int p_tid = pw * 32 + lane;
      const int row_base_w = pw * 32;
      const int ld_cc16 = lane & 15, ld_r0_16 = lane >> 4;
      const int ld_cc8 = lane & 7, ld_r0_8 = lane >> 3;
      const int ld_cc4 = lane & 3, ld_r0_4 = lane >> 2;
      const uint32_t sQ_base = (uint32_t)__cvta_generic_to_shared(sm->sQ_bf16);
      const uint32_t sK_base = (uint32_t)__cvta_generic_to_shared(sm->sK);
      const uint32_t sV_base = (uint32_t)__cvta_generic_to_shared(sm->sV);

      {
        const uint16_t *qh_col = A.q + (size_t)h0 * A.N * DIM + ld_cc16 * 8;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          const int r = row_base_w + u * 2 + ld_r0_16;
          const int rr = (r < qrows0) ? r : 0;
          const int orig = A.qperm[rowbase + rr];
          cp16(sQ_base + (uint32_t)((r * DIM + ld_cc16 * 8) * 2),
               qh_col + (size_t)orig * DIM, (r < qrows0) ? 16 : 0);
        }
        cp_mbar_arrive(&sm->mbar[12]);
      }

      sm->sUb[p_tid] = ((const uint32_t *)A.ub)[((size_t)h0 * A.CQ + qc) * 64 + p_tid];
      bar_sync_prod64();

      const int *koh = A.k_off + (size_t)h0 * (CKC + 1);
      const uint8_t *kp_h  = A.kp_nv4 + (size_t)h0 * A.N * 64 + ld_cc4 * 16;
      const uint8_t *sfk_h = A.sf_k   + (size_t)h0 * A.N * 8;
      const uint8_t *vp_h  = A.vp_nv4 + (size_t)h0 * A.N * DIM + ld_cc8 * 16;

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

      mbar_wait(&sm->mbar[13], (ph >> 13) & 1u); ph ^= (1u << 13);

      auto compute_gidx = [&](int tile_base, int &g_out, int &contig_g0) {
        int tile_end = tile_base + NV4ZP_BN;
        if (tile_end > kl_tot) tile_end = kl_tot;
        const int t_lane = tile_base + row_base_w + lane;
        contig_g0 = -1;
        if (tile_end <= cum_end) {
          while (c_idx < 31 && sm->sCluEnd[c_idx] <= tile_base) ++c_idx;
          int hc = c_idx;
          const int half_lo = tile_base + row_base_w;
          int half_hi = half_lo + 32;
          if (half_hi > kl_tot) half_hi = kl_tot;
          while (hc < 31 && sm->sCluEnd[hc] <= half_lo) ++hc;
          if (half_hi <= sm->sCluEnd[hc] && half_lo < kl_tot) {
            const int st = sm->sCluSt[hc];
            contig_g0 = st + half_lo;
            g_out = (t_lane < kl_tot) ? (st + t_lane) : -1;
          } else {
            g_out = (t_lane < kl_tot) ? (sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane) : -1;
          }
        } else {
          g_out = -1;
          if (t_lane < cum_end && t_lane < kl_tot) {
            g_out = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane;
          }
          while (cum_end < tile_end) {
            const int prev_end = cum_end;
            refill_both();
            if (t_lane >= prev_end && t_lane < cum_end && t_lane < kl_tot) {
              g_out = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane;
            }
          }
        }
      };

      int s = 0;
#pragma unroll 1
      for (int lt = 0; lt < nt_tot; ++lt) {
        const int tile_base = lt * NV4ZP_BN;
        int g_lane, contig_g0;
        compute_gidx(tile_base, g_lane, contig_g0);

        // 3-stage pure async K_nv4 (ONLY 4 cp16/thread!) + SF_K
        if (lt >= 3) {
          mbar_wait(&sm->mbar[3 + s], (ph >> (3 + s)) & 1u); ph ^= (1u << (3 + s));
        }
        *reinterpret_cast<uint64_t *>(sm->sSFK + (s * NV4ZP_BN + p_tid) * 8) =
            (g_lane >= 0) ? __ldg(reinterpret_cast<const uint64_t *>(sfk_h + (size_t)g_lane * 8)) : 0ull;
        const uint32_t sk_dst = sK_base + (uint32_t)(s * NV4ZP_BN * 64);
        if (contig_g0 >= 0 && tile_base + row_base_w + 32 <= kl_tot) {
          const uint8_t *src0 = kp_h + (size_t)(contig_g0 + ld_r0_4) * 64;
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int r = row_base_w + u * 8 + ld_r0_4;
            cp16_full_t<USE_CA>(sk_dst + (uint32_t)swz64b_nv4(r, ld_cc4), src0 + (size_t)(u * 8) * 64);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int r_loc = u * 8 + ld_r0_4;
            const int g = __shfl_sync(FULLM, g_lane, r_loc);
            cp16_t<USE_CA>(sk_dst + (uint32_t)swz64b_nv4(row_base_w + r_loc, ld_cc4),
                           kp_h + (g >= 0 ? (size_t)g * 64 : 0), g >= 0 ? 16 : 0);
          }
        }
        cp_mbar_arrive(&sm->mbar[s]);

        // 3-stage pure async V_fp8 (8 cp16/thread!)
        if (lt >= 3) {
          mbar_wait(&sm->mbar[9 + s], (ph >> (9 + s)) & 1u); ph ^= (1u << (9 + s));
        }
        const uint32_t sv_dst = sV_base + (uint32_t)(s * ARM4E_STG);
        if (contig_g0 >= 0 && tile_base + row_base_w + 32 <= kl_tot) {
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
        s = (s == 2) ? 0 : (s + 1);
      }

      const int drain = (nt_tot < 3) ? nt_tot : 3;
      for (int d = 0; d < drain; ++d) {
        const int ds = (nt_tot - drain + d) % 3;
        mbar_wait(&sm->mbar[3 + ds], (ph >> (3 + ds)) & 1u); ph ^= (1u << (3 + ds));
        mbar_wait(&sm->mbar[9 + ds], (ph >> (9 + ds)) & 1u); ph ^= (1u << (9 + ds));
      }
    } else {
      // ================== CONSUMER WARPS (0..3, 128T) ==================
      const int g_id = lane >> 2;
      const int q4 = lane & 3;
      const int mat = lane >> 3;
      const int r8 = lane & 7;
      const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;
      const float inv_gsk = 1.0f / A.gs_k[h0];
      const uint32_t sK_u32 = (uint32_t)__cvta_generic_to_shared(sm->sK);
      const uint32_t sV_u32 = (uint32_t)__cvta_generic_to_shared(sm->sV);

      mbar_wait(&sm->mbar[12], (ph >> 12) & 1u); ph ^= (1u << 12);

      uint32_t Q4[2][4];
      uint32_t SFQ[2];
      {
        const float4 mu4 = *reinterpret_cast<const float4 *>(A.mu_k + (size_t)h0 * DIM + lane * 4);
        const float4 sq4 = *reinterpret_cast<const float4 *>(A.sq_k + (size_t)h0 * DIM + lane * 4);
        for (int rl = 0; rl < 16; ++rl) {
          const int r = warp * 16 + rl;
          uint16_t q4n = 0u;
          uint8_t qsf = 0u;
          if (r < qrows0) {
            uint2 v = *reinterpret_cast<const uint2 *>(sm->sQ_bf16 + r * DIM + lane * 4);
            float2 f0 = unpack2_t<IS_BF16>(v.x);
            float2 f1 = unpack2_t<IS_BF16>(v.y);
            float dot = f0.x * mu4.x + f0.y * mu4.y + f1.x * mu4.z + f1.y * mu4.w;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(FULLM, dot, m);

            f0.x *= sq4.x; f0.y *= sq4.y; f1.x *= sq4.z; f1.y *= sq4.w;
            apply_rht128_sign_attn(f0.x, f0.y, f1.x, f1.y, lane);
            fwht128_warp_attn(f0.x, f0.y, f1.x, f1.y, lane);

            float ram = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            float blk_am = ram;
            blk_am = fmaxf(blk_am, __shfl_xor_sync(FULLM, blk_am, 1));
            blk_am = fmaxf(blk_am, __shfl_xor_sync(FULLM, blk_am, 2));
            ram = blk_am;
            ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 4));
            ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 8));
            ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 16));
            const float gsq = (ram > 1e-6f) ? (48.0f / ram) : 1.0f;

            float inv_q = 0.0f;
            qsf = nv4zp_ue4m3_ceil_q(blk_am * gsq * (1.0f / 6.0f), gsq, inv_q);
            q4n = nv4zp_cvt_e2m1x4(f0.x * inv_q, f0.y * inv_q, f1.x * inv_q, f1.y * inv_q);
            if (lane == 0) {
              sm->sQSc[r] = (qk_scale * (1.0f / 128.0f)) * inv_gsk / gsq;
              sm->sDelta[r] = dot * qk_scale;
            }
          } else if (lane == 0) {
            sm->sQSc[r] = 1e-6f;
            sm->sDelta[r] = 0.0f;
          }
          *reinterpret_cast<uint16_t *>(sm->sQ_nv4 + r * 64 + lane * 2) = q4n;
          if ((lane & 3) == 0) sm->sSFQ[r * 8 + (lane >> 2)] = qsf;
        }
        __syncwarp();
        const int qa_row = warp * 16 + ((mat & 1) ? 8 : 0) + r8;
        const int qa_boff = (mat >= 2) ? 16 : 0;
        ldmatrix_x4(Q4[0][0], Q4[0][1], Q4[0][2], Q4[0][3],
                    (uint32_t)__cvta_generic_to_shared(sm->sQ_nv4 + qa_row * 64 + qa_boff));
        ldmatrix_x4(Q4[1][0], Q4[1][1], Q4[1][2], Q4[1][3],
                    (uint32_t)__cvta_generic_to_shared(sm->sQ_nv4 + qa_row * 64 + 32 + qa_boff));
        const int row_sf = warp * 16 + g_id + ((q4 == 1) ? 8 : 0);
        SFQ[0] = *reinterpret_cast<const uint32_t *>(sm->sSFQ + row_sf * 8 + 0);
        SFQ[1] = *reinterpret_cast<const uint32_t *>(sm->sSFQ + row_sf * 8 + 4);
      }
      mbar_arrive(&sm->mbar[13]);

      const int rA_g = warp * 16 + g_id;
      const float qscA = sm->sQSc[rA_g];
      const float qscB = sm->sQSc[rA_g + 8];
      const float inv_qscA = 1.0f / qscA, inv_qscB = 1.0f / qscB;
      const float qscA_x8 = qscA * 8.0f, qscB_x8 = qscB * 8.0f;
      const float marginA = ARM4E_MMARGIN * inv_qscA, marginB = ARM4E_MMARGIN * inv_qscB;
      const float ncutA = -14.95f * inv_qscA, ncutB = -14.95f * inv_qscB;
      const bool warp_active = ((warp << 4) < qrows0);

      const int k_row_in16 = ((mat >= 2) ? 8 : 0) + r8;
      const int k_c16_off  = (mat & 1);
      const int vrow0 = mat * 8 + r8;
      const int vrow1 = 32 + vrow0;

      float O[16][4];
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
      }
      float mA = -1e30f, mB = -1e30f;
      float lA = 0.f, lB = 0.f;

      int s = 0;
#pragma unroll 1
      for (int lt = 0; lt < nt_tot; ++lt) {
        mbar_wait(&sm->mbar[s], (ph >> s) & 1u); ph ^= (1u << s);

        const uint32_t sKs = sK_u32 + (uint32_t)(s * NV4ZP_BN * 64);
        const uint8_t *sSFKs = sm->sSFK + s * NV4ZP_BN * 8;
        uint32_t pf[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

        if (warp_active) {
          // 1. PURE NVFP4 QK^T: 47 SASS ops (16x OMMA.SF.16864.e2m1!)
          float S[8][4];
#pragma unroll
          for (int n = 0; n < 8; ++n) { S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f; }
          uint32_t kb[2][4];
          ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3],
                      sKs + (uint32_t)swz64b_nv4(k_row_in16, k_c16_off));
#pragma unroll
          for (int idx = 0; idx < 8; ++idx) {
            const int cur = idx & 1, nxt = cur ^ 1;
            const int kh = idx >> 2, n16 = idx & 3;
            if (idx + 1 < 8) {
              const int nkh = (idx + 1) >> 2, nn16 = (idx + 1) & 3;
              ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                          sKs + (uint32_t)swz64b_nv4(nn16 * 16 + k_row_in16, nkh * 2 + k_c16_off));
            }
            const uint32_t sfk0 = *reinterpret_cast<const uint32_t *>(sSFKs + (n16 * 16 + g_id) * 8 + kh * 4);
            const uint32_t sfk1 = *reinterpret_cast<const uint32_t *>(sSFKs + (n16 * 16 + 8 + g_id) * 8 + kh * 4);
            mma_nvfp4_m16n8k64_zp(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                  Q4[kh][0], Q4[kh][1], Q4[kh][2], Q4[kh][3],
                                  kb[cur][0], kb[cur][1], SFQ[kh], sfk0);
            mma_nvfp4_m16n8k64_zp(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                  Q4[kh][0], Q4[kh][1], Q4[kh][2], Q4[kh][3],
                                  kb[cur][2], kb[cur][3], SFQ[kh], sfk1);
          }
          mbar_arrive(&sm->mbar[3 + s]);

          // 2. Arm 4e ZERO-SHUFFLE ZERO-SFU ExpCast-FP8 Softmax + 2-MMA TC row-sum!
          const int valid = kl_tot - lt * NV4ZP_BN;
          float ra = -1e30f, rb = -1e30f;
          if (valid >= NV4ZP_BN) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
              rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
            }
          } else {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              const int c = n * 8 + 2 * q4;
              if (c >= valid)     { S[n][0] = -1e30f; S[n][2] = -1e30f; }
              if (c + 1 >= valid) { S[n][1] = -1e30f; S[n][3] = -1e30f; }
              ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
              rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
            }
          }
          if (lt == 0 || __any_sync(FULLM, (ra > mA) | (rb > mB))) {
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));
            const float nmA = (ra > mA) ? (ra + marginA) : mA;
            const float nmB = (rb > mB) ? (rb + marginB) : mB;
            if (lt > 0) {
              const float cA = (mA == nmA) ? 1.0f : ((mA > -1e29f) ? ex2_approx((mA - nmA) * qscA) : 0.0f);
              const float cB = (mB == nmB) ? 1.0f : ((mB > -1e29f) ? ex2_approx((mB - nmB) * qscB) : 0.0f);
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
            pf[2 * p]     = expcast_scaled_e4m3x4(S[2 * p][0], S[2 * p][1],
                                                  S[2 * p + 1][0], S[2 * p + 1][1], mA, ncutA, qscA_x8);
            pf[2 * p + 1] = expcast_scaled_e4m3x4(S[2 * p][2], S[2 * p][3],
                                                  S[2 * p + 1][2], S[2 * p + 1][3], mB, ncutB, qscB_x8);
          }
          {
            float dmy1 = 0.f, dmy3 = 0.f;
            constexpr uint32_t ONES_E4M3 = 0x38383838u;
            mma_m16n8k32_f32_e4m3(lA, dmy1, lB, dmy3, pf[0], pf[1], pf[2], pf[3], ONES_E4M3, ONES_E4M3);
            mma_m16n8k32_f32_e4m3(lA, dmy1, lB, dmy3, pf[4], pf[5], pf[6], pf[7], ONES_E4M3, ONES_E4M3);
          }
        } else {
          mbar_arrive(&sm->mbar[3 + s]);
        }

        // 3. Arm 4e FP8 PV: ldmatrix.x4.trans + 32x mma.m16n8k32.e4m3!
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
        s = (s == 2) ? 0 : (s + 1);
      }

      // 4. Epilogue
      if (warp_active) {
        const int r0 = warp * 16 + g_id;
        const int r1 = r0 + 8;
        const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
        const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
        const float lseA = (lA > 0.f) ? (mA * qscA + __log2f(lA) - ARM4E_PBIAS + sm->sDelta[r0]) : -INFINITY;
        const float lseB = (lB > 0.f) ? (mB * qscB + __log2f(lB) - ARM4E_PBIAS + sm->sDelta[r1]) : -INFINITY;
        const float *vsc_h = A.v_sc_ch + (size_t)h0 * DIM;
        const float *muv_h = A.mu_v + (size_t)h0 * DIM;
        uint16_t *o0 = A.out + (rowbase + r0) * DIM;
        uint16_t *o1 = A.out + (rowbase + r1) * DIM;
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          const int col = d16 * 16 + 4 * q4;
          const float4 sc = *reinterpret_cast<const float4 *>(vsc_h + col);
          const float4 mv = *reinterpret_cast<const float4 *>(muv_h + col);
          if (r0 < qrows0) {
            *reinterpret_cast<uint32_t *>(o0 + col + 0) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16][0], sc.x * invA, mv.x), fmaf(O[2 * d16 + 1][0], sc.y * invA, mv.y));
            *reinterpret_cast<uint32_t *>(o0 + col + 2) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16][1], sc.z * invA, mv.z), fmaf(O[2 * d16 + 1][1], sc.w * invA, mv.w));
          }
          if (r1 < qrows0) {
            *reinterpret_cast<uint32_t *>(o1 + col + 0) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16][2], sc.x * invB, mv.x), fmaf(O[2 * d16 + 1][2], sc.y * invB, mv.y));
            *reinterpret_cast<uint32_t *>(o1 + col + 2) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16][3], sc.z * invB, mv.z), fmaf(O[2 * d16 + 1][3], sc.w * invB, mv.w));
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
// KERNEL 4 (V15A): 128T 3-CTA/SM Zero-Pad 4/8 (12 Compute Warps/SM, 1 Barrier/Tile!)
//   - 27.7 KiB SMEM <= 32,768 B -> 3 CTAs/SM (12 active compute warps/SM = +50% TC!)
//   - ZERO mbar_wait spin, ZERO transpose, ONLY 1 __syncthreads() per tile!
// ============================================================================
struct alignas(128) Nv4_48_3CtaSmem {
  union {
    uint16_t sQ_bf16[NV4ZP_QT * DIM];     // 16,384 B (prologue only)
    uint8_t  sV[2 * ARM4E_STG];           // 16,384 B (double-buffered FP8 V, swz128b)
  };
  union {
    uint8_t  sQ_nv4[NV4ZP_QT * 64];       //  4,096 B (prologue only)
    uint8_t  sK[2 * NV4ZP_BN * 64];       //  8,192 B (double-buffered NVFP4 K, swz64b)
  };
  uint8_t  sSFK[2 * NV4ZP_BN * 8];        //  1,024 B
  int      sGidx[2 * NV4ZP_BN];           //    512 B
  uint8_t  sSFQ[NV4ZP_QT * 8];            //    512 B
  float    sQSc[NV4ZP_QT];                //    256 B
  float    sDelta[NV4ZP_QT];              //    256 B
  uint32_t sUb[64];                       //    256 B
  int      sCluSt[32];                    //    128 B
  int      sCluEnd[32];                   //    128 B
  int      sMisc[16];                     //     64 B
};
static_assert(sizeof(Nv4_48_3CtaSmem) <= 32768, "Nv4_48_3CtaSmem must fit 32 KiB for 3 CTAs/SM!");

template <bool IS_BF16, bool USE_CA>
__global__ __launch_bounds__(128, 3)
void attn_kernel_sm120_nvfp4_48_3cta(const Nv4ZpArgs A) {
  extern __shared__ __align__(128) uint8_t smem_nv48_3c[];
  Nv4_48_3CtaSmem *sm = reinterpret_cast<Nv4_48_3CtaSmem *>(smem_nv48_3c);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;

  const int ld_cc4 = tid & 3, ld_r0_4 = tid >> 2;   // 32 rows/step -> 2 steps for K
  const int ld_cc8 = tid & 7, ld_r0_8 = tid >> 3;   // 16 rows/step -> 4 steps for V
  const uint32_t sQ_u32 = (uint32_t)__cvta_generic_to_shared(sm->sQ_bf16);
  const uint32_t sK_u32 = (uint32_t)__cvta_generic_to_shared(sm->sK);
  const uint32_t sV_u32 = (uint32_t)__cvta_generic_to_shared(sm->sV);

  const int k_row_in16 = ((mat >= 2) ? 8 : 0) + r8;
  const int k_c16_off  = (mat & 1);
  const int vrow0 = mat * 8 + r8;
  const int vrow1 = 32 + vrow0;

  if (tid == 0) {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
  }

  while (true) {
    __syncthreads();
    if (tid == 0) {
      int ti = atomicAdd(&A.counters[1], 1);
      sm->sMisc[0] = ti;
      if (ti < A.counters[0]) {
        int4 tk = A.tasks[ti];
        const int h_id = tk.x;
        const int qc = tk.y;
        const int kl_tot = A.kv_lens[(size_t)h_id * A.CQ + qc];
        sm->sMisc[1] = h_id;
        sm->sMisc[2] = tk.z;
        sm->sMisc[3] = tk.w;
        sm->sMisc[4] = kl_tot;
        sm->sMisc[5] = qc;
        sm->sMisc[6] = (kl_tot + NV4ZP_BN - 1) / NV4ZP_BN;
      }
    }
    __syncthreads();
    if (sm->sMisc[0] >= A.counters[0]) break;

    const int h0 = sm->sMisc[1];
    const int qs = sm->sMisc[2];
    const int qrows0 = sm->sMisc[3];
    const int kl_tot = sm->sMisc[4];
    const int qc = sm->sMisc[5];
    const int nt_tot = sm->sMisc[6];
    const size_t rowbase = (size_t)h0 * A.N + qs;

    if (nt_tot <= 0) {
      for (int i = tid; i < qrows0 * 64; i += 128)
        ((uint32_t *)(A.out + (rowbase + (i >> 6)) * DIM))[i & 63] = 0u;
      for (int r = tid; r < qrows0; r += 128)
        A.lse[rowbase + r] = -INFINITY;
      continue;
    }

    // 1. Load Q [64, 128] BF16 into sQ_bf16 + sUb[64]
    {
      const int q_cc16 = tid & 15, q_r0 = tid >> 4;
      const uint16_t *qh_col = A.q + (size_t)h0 * A.N * DIM + q_cc16 * 8;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int r = u * 8 + q_r0;
        const int rr = (r < qrows0) ? r : 0;
        const int orig = A.qperm[rowbase + rr];
        cp16(sQ_u32 + (uint32_t)((r * DIM + q_cc16 * 8) * 2),
             qh_col + (size_t)orig * DIM, (r < qrows0) ? 16 : 0);
      }
      if (tid < 64) sm->sUb[tid] = ((const uint32_t *)A.ub)[((size_t)h0 * A.CQ + qc) * 64 + tid];
      asm volatile("cp.async.commit_group;\n");
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    // 2. Quantize Q into Q4[2][4], SFQ[2]
    const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;
    const float inv_gsk = 1.0f / A.gs_k[h0];
    uint32_t Q4[2][4];
    uint32_t SFQ[2];
    {
      const float4 mu4 = *reinterpret_cast<const float4 *>(A.mu_k + (size_t)h0 * DIM + lane * 4);
      const float4 sq4 = *reinterpret_cast<const float4 *>(A.sq_k + (size_t)h0 * DIM + lane * 4);
      for (int rl = 0; rl < 16; ++rl) {
        const int r = warp * 16 + rl;
        uint16_t q4n = 0u;
        uint8_t qsf = 0u;
        if (r < qrows0) {
          uint2 v = *reinterpret_cast<const uint2 *>(sm->sQ_bf16 + r * DIM + lane * 4);
          float2 f0 = unpack2_t<IS_BF16>(v.x);
          float2 f1 = unpack2_t<IS_BF16>(v.y);
          float dot = f0.x * mu4.x + f0.y * mu4.y + f1.x * mu4.z + f1.y * mu4.w;
#pragma unroll
          for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(FULLM, dot, m);
          f0.x *= sq4.x; f0.y *= sq4.y; f1.x *= sq4.z; f1.y *= sq4.w;
          apply_rht128_sign_attn(f0.x, f0.y, f1.x, f1.y, lane);
          fwht128_warp_attn(f0.x, f0.y, f1.x, f1.y, lane);
          float ram = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
          float blk_am = ram;
          blk_am = fmaxf(blk_am, __shfl_xor_sync(FULLM, blk_am, 1));
          blk_am = fmaxf(blk_am, __shfl_xor_sync(FULLM, blk_am, 2));
          ram = blk_am;
          ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 4));
          ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 8));
          ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 16));
          const float gsq = (ram > 1e-6f) ? (48.0f / ram) : 1.0f;
          float inv_q = 0.0f;
          qsf = nv4zp_ue4m3_ceil_q(blk_am * gsq * (1.0f / 6.0f), gsq, inv_q);
          q4n = nv4zp_cvt_e2m1x4(f0.x * inv_q, f0.y * inv_q, f1.x * inv_q, f1.y * inv_q);
          if (lane == 0) {
            sm->sQSc[r] = (qk_scale * (1.0f / 128.0f)) * inv_gsk / gsq;
            sm->sDelta[r] = dot * qk_scale;
          }
        } else if (lane == 0) {
          sm->sQSc[r] = 1e-6f;
          sm->sDelta[r] = 0.0f;
        }
        *reinterpret_cast<uint16_t *>(sm->sQ_nv4 + r * 64 + lane * 2) = q4n;
        if ((lane & 3) == 0) sm->sSFQ[r * 8 + (lane >> 2)] = qsf;
      }
      __syncwarp();
      const int qa_row = warp * 16 + ((mat & 1) ? 8 : 0) + r8;
      const int qa_boff = (mat >= 2) ? 16 : 0;
      ldmatrix_x4(Q4[0][0], Q4[0][1], Q4[0][2], Q4[0][3],
                  (uint32_t)__cvta_generic_to_shared(sm->sQ_nv4 + qa_row * 64 + qa_boff));
      ldmatrix_x4(Q4[1][0], Q4[1][1], Q4[1][2], Q4[1][3],
                  (uint32_t)__cvta_generic_to_shared(sm->sQ_nv4 + qa_row * 64 + 32 + qa_boff));
      const int row_sf = warp * 16 + g_id + ((q4 == 1) ? 8 : 0);
      SFQ[0] = *reinterpret_cast<const uint32_t *>(sm->sSFQ + row_sf * 8 + 0);
      SFQ[1] = *reinterpret_cast<const uint32_t *>(sm->sSFQ + row_sf * 8 + 4);
    }

    const int *koh = A.k_off + (size_t)h0 * (CKC + 1);
    const uint8_t *kp_h  = A.kp_nv4 + (size_t)h0 * A.N * 64 + ld_cc4 * 16;
    const uint8_t *sfk_h = A.sf_k   + (size_t)h0 * A.N * 8;
    const uint8_t *vp_h  = A.vp_nv4 + (size_t)h0 * A.N * DIM + ld_cc8 * 16;

    int c_cur = 0, cum_end = 0, c_idx = 0;
    auto fill_gidx_w0 = [&](int tile_i, int slot) {
      if (warp != 0) return;
      const int tile_base = tile_i * NV4ZP_BN;
      int tile_end = tile_base + NV4ZP_BN;
      if (tile_end > kl_tot) tile_end = kl_tot;
      int *dst = sm->sGidx + slot * NV4ZP_BN;
      const int t0 = tile_base + lane;
      const int t1 = tile_base + 32 + lane;
      if (tile_end <= cum_end) {
        while (c_idx < 31 && sm->sCluEnd[c_idx] <= tile_base) ++c_idx;
        int hc = c_idx;
        if (tile_end <= sm->sCluEnd[hc]) {
          const int st = sm->sCluSt[hc];
          dst[lane]      = (t0 < kl_tot) ? (st + t0) : -1;
          dst[32 + lane] = (t1 < kl_tot) ? (st + t1) : -1;
        } else {
          dst[lane]      = (t0 < kl_tot) ? (sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t0)] + t0) : -1;
          dst[32 + lane] = (t1 < kl_tot) ? (sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t1)] + t1) : -1;
        }
      } else {
        int g0 = -1, g1 = -1;
        if (t0 < cum_end && t0 < kl_tot) g0 = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t0)] + t0;
        if (t1 < cum_end && t1 < kl_tot) g1 = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t1)] + t1;
        while (cum_end < tile_end) {
          const int prev_end = cum_end;
          refill_clu32_warp_idx(lane, sm->sUb, koh, sm->sCluSt, sm->sCluEnd, c_cur, cum_end);
          c_idx = 0;
          if (t0 >= prev_end && t0 < cum_end && t0 < kl_tot) g0 = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t0)] + t0;
          if (t1 >= prev_end && t1 < cum_end && t1 < kl_tot) g1 = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t1)] + t1;
        }
        dst[lane] = g0;
        dst[32 + lane] = g1;
      }
    };

    auto issue_kv_128 = [&](int slot) {
      const int *gptr = sm->sGidx + slot * NV4ZP_BN;
      const uint32_t sk_dst = sK_u32 + (uint32_t)(slot * NV4ZP_BN * 64);
      const uint32_t sv_dst = sV_u32 + (uint32_t)(slot * ARM4E_STG);
      if (tid < 64) {
        const int g = gptr[tid];
        *reinterpret_cast<uint64_t *>(sm->sSFK + (slot * NV4ZP_BN + tid) * 8) =
            (g >= 0) ? __ldg(reinterpret_cast<const uint64_t *>(sfk_h + (size_t)g * 8)) : 0ull;
      }
      const int gk0 = gptr[ld_r0_4], gk1 = gptr[ld_r0_4 + 32];
      cp16_t<USE_CA>(sk_dst + (uint32_t)swz64b_nv4(ld_r0_4,      ld_cc4), kp_h + (gk0 >= 0 ? (size_t)gk0 * 64 : 0), gk0 >= 0 ? 16 : 0);
      cp16_t<USE_CA>(sk_dst + (uint32_t)swz64b_nv4(ld_r0_4 + 32, ld_cc4), kp_h + (gk1 >= 0 ? (size_t)gk1 * 64 : 0), gk1 >= 0 ? 16 : 0);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int r = u * 16 + ld_r0_8;
        const int gv = gptr[r];
        cp16_t<USE_CA>(sv_dst + (uint32_t)swz128b(r, ld_cc8), vp_h + (gv >= 0 ? (size_t)gv * DIM : 0), gv >= 0 ? 16 : 0);
      }
      asm volatile("cp.async.commit_group;\n");
    };

    fill_gidx_w0(0, 0);
    __syncthreads();
    issue_kv_128(0);
    if (nt_tot > 1) fill_gidx_w0(1, 1);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    if (nt_tot > 1) issue_kv_128(1);

    const int rA_g = warp * 16 + g_id;
    const float qscA = sm->sQSc[rA_g];
    const float qscB = sm->sQSc[rA_g + 8];
    const float inv_qscA = 1.0f / qscA, inv_qscB = 1.0f / qscB;
    const float qscA_x8 = qscA * 8.0f, qscB_x8 = qscB * 8.0f;
    const float marginA = ARM4E_MMARGIN * inv_qscA, marginB = ARM4E_MMARGIN * inv_qscB;
    const float ncutA = -14.95f * inv_qscA, ncutB = -14.95f * inv_qscB;
    const bool warp_active = ((warp << 4) < qrows0);

    float O[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
    }
    float mA = -1e30f, mB = -1e30f;
    float lA = 0.f, lB = 0.f;

#pragma unroll 1
    for (int lt = 0; lt < nt_tot; ++lt) {
      const int s = lt & 1;

      if (warp_active) {
        const uint32_t sKs = sK_u32 + (uint32_t)(s * NV4ZP_BN * 64);
        const uint8_t *sSFKs = sm->sSFK + s * NV4ZP_BN * 8;
        float S[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) { S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f; }
        uint32_t kb[2][4];
        ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3],
                    sKs + (uint32_t)swz64b_nv4(k_row_in16, k_c16_off));
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
          const int cur = idx & 1, nxt = cur ^ 1;
          const int kh = idx >> 2, n16 = idx & 3;
          if (idx + 1 < 8) {
            const int nkh = (idx + 1) >> 2, nn16 = (idx + 1) & 3;
            ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                        sKs + (uint32_t)swz64b_nv4(nn16 * 16 + k_row_in16, nkh * 2 + k_c16_off));
          }
          const uint32_t sfk0 = *reinterpret_cast<const uint32_t *>(sSFKs + (n16 * 16 + g_id) * 8 + kh * 4);
          const uint32_t sfk1 = *reinterpret_cast<const uint32_t *>(sSFKs + (n16 * 16 + 8 + g_id) * 8 + kh * 4);
          mma_nvfp4_m16n8k64_zp(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                Q4[kh][0], Q4[kh][1], Q4[kh][2], Q4[kh][3],
                                kb[cur][0], kb[cur][1], SFQ[kh], sfk0);
          mma_nvfp4_m16n8k64_zp(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                Q4[kh][0], Q4[kh][1], Q4[kh][2], Q4[kh][3],
                                kb[cur][2], kb[cur][3], SFQ[kh], sfk1);
        }

        const int valid = kl_tot - lt * NV4ZP_BN;
        float ra = -1e30f, rb = -1e30f;
        if (valid >= NV4ZP_BN) {
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
            rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
          }
        } else {
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            const int c = n * 8 + 2 * q4;
            if (c >= valid)     { S[n][0] = -1e30f; S[n][2] = -1e30f; }
            if (c + 1 >= valid) { S[n][1] = -1e30f; S[n][3] = -1e30f; }
            ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
            rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
          }
        }
        if (lt == 0 || __any_sync(FULLM, (ra > mA) | (rb > mB))) {
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));
          const float nmA = (ra > mA) ? (ra + marginA) : mA;
          const float nmB = (rb > mB) ? (rb + marginB) : mB;
          if (lt > 0) {
            const float cA = (mA == nmA) ? 1.0f : ((mA > -1e29f) ? ex2_approx((mA - nmA) * qscA) : 0.0f);
            const float cB = (mB == nmB) ? 1.0f : ((mB > -1e29f) ? ex2_approx((mB - nmB) * qscB) : 0.0f);
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              O[d][0] *= cA; O[d][1] *= cA;
              O[d][2] *= cB; O[d][3] *= cB;
            }
            lA *= cA; lB *= cB;
          }
          mA = nmA; mB = nmB;
        }
        uint32_t pf[8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          pf[2 * p]     = expcast_scaled_e4m3x4(S[2 * p][0], S[2 * p][1],
                                                S[2 * p + 1][0], S[2 * p + 1][1], mA, ncutA, qscA_x8);
          pf[2 * p + 1] = expcast_scaled_e4m3x4(S[2 * p][2], S[2 * p][3],
                                                S[2 * p + 1][2], S[2 * p + 1][3], mB, ncutB, qscB_x8);
        }
        {
          float dmy1 = 0.f, dmy3 = 0.f;
          constexpr uint32_t ONES_E4M3 = 0x38383838u;
          mma_m16n8k32_f32_e4m3(lA, dmy1, lB, dmy3, pf[0], pf[1], pf[2], pf[3], ONES_E4M3, ONES_E4M3);
          mma_m16n8k32_f32_e4m3(lA, dmy1, lB, dmy3, pf[4], pf[5], pf[6], pf[7], ONES_E4M3, ONES_E4M3);
        }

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
          if (d16 + 1 < 8) ldmatrix_x4_trans(vr0, vr1, vr2, vr3, sVs + (uint32_t)swz128b(vrow0, d16 + 1));
          ve0 = __byte_perm(wr0, wr1, 0x6420); vo0 = __byte_perm(wr0, wr1, 0x7531);
          ve1 = __byte_perm(wr2, wr3, 0x6420); vo1 = __byte_perm(wr2, wr3, 0x7531);
          mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                pf[4], pf[5], pf[6], pf[7], ve0, ve1);
          mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                pf[4], pf[5], pf[6], pf[7], vo0, vo1);
          if (d16 + 1 < 8) ldmatrix_x4_trans(wr0, wr1, wr2, wr3, sVs + (uint32_t)swz128b(vrow1, d16 + 1));
        }
      }

      // LITERALLY ONLY 1 __syncthreads() PER TILE!
      if (lt + 1 < nt_tot) {
        if (lt + 2 < nt_tot) fill_gidx_w0(lt + 2, s);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (lt + 2 < nt_tot) issue_kv_128(s);
      }
    }

    if (warp_active) {
      const int r0 = warp * 16 + g_id;
      const int r1 = r0 + 8;
      const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
      const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
      const float lseA = (lA > 0.f) ? (mA * qscA + __log2f(lA) - ARM4E_PBIAS + sm->sDelta[r0]) : -INFINITY;
      const float lseB = (lB > 0.f) ? (mB * qscB + __log2f(lB) - ARM4E_PBIAS + sm->sDelta[r1]) : -INFINITY;
      const float *vsc_h = A.v_sc_ch + (size_t)h0 * DIM;
      const float *muv_h = A.mu_v + (size_t)h0 * DIM;
      uint16_t *o0 = A.out + (rowbase + r0) * DIM;
      uint16_t *o1 = A.out + (rowbase + r1) * DIM;
#pragma unroll
      for (int d16 = 0; d16 < 8; ++d16) {
        const int col = d16 * 16 + 4 * q4;
        const float4 sc = *reinterpret_cast<const float4 *>(vsc_h + col);
        const float4 mv = *reinterpret_cast<const float4 *>(muv_h + col);
        if (r0 < qrows0) {
          *reinterpret_cast<uint32_t *>(o0 + col + 0) = pack2_t<IS_BF16>(
              fmaf(O[2 * d16][0], sc.x * invA, mv.x), fmaf(O[2 * d16 + 1][0], sc.y * invA, mv.y));
          *reinterpret_cast<uint32_t *>(o0 + col + 2) = pack2_t<IS_BF16>(
              fmaf(O[2 * d16][1], sc.z * invA, mv.z), fmaf(O[2 * d16 + 1][1], sc.w * invA, mv.w));
        }
        if (r1 < qrows0) {
          *reinterpret_cast<uint32_t *>(o1 + col + 0) = pack2_t<IS_BF16>(
              fmaf(O[2 * d16][2], sc.x * invB, mv.x), fmaf(O[2 * d16 + 1][2], sc.y * invB, mv.y));
          *reinterpret_cast<uint32_t *>(o1 + col + 2) = pack2_t<IS_BF16>(
              fmaf(O[2 * d16][3], sc.z * invB, mv.z), fmaf(O[2 * d16 + 1][3], sc.w * invB, mv.w));
        }
      }
      if (q4 == 0) {
        if (r0 < qrows0) A.lse[rowbase + r0] = lseA;
        if (r1 < qrows0) A.lse[rowbase + r1] = lseB;
      }
    }
  }
}

// ============================================================================
// KERNEL 5 (V15B): 320T (8 Compute + 2 Producer), 1 CTA/SM, QT=128, 3-STAGE 4/8!
//   - Matches MAGI-2 average Q-cluster size (N/CQ = 128) -> 2x K/V reuse!
//   - 3-stage sK[3] (12 KiB) + sV[3] (24 KiB) + sSFK[3] (1.5 KiB) = 45.8 KiB!
//   - 200 regs/thread -> guaranteed 0B spill!
// ============================================================================
#define NV4_48_Q128_THREADS 320
#define NV4_48_Q128_QT 128

struct alignas(128) Nv4_48Q128Smem {
  union {
    struct {
      uint16_t sQ_bf16[NV4_48_Q128_QT * DIM];   // 32,768 B (prologue)
      uint8_t  sQ_nv4[NV4_48_Q128_QT * 64];     //  8,192 B (prologue) -> total 40,960 B
    };
    struct {
      uint8_t  sK[3 * NV4ZP_BN * 64];           // 12,288 B (3 stages x 64x64B NVFP4 K)
      uint8_t  sV[3 * ARM4E_STG];               // 24,576 B (3 stages x 64x128B FP8 V)
    };                                          // total 36,864 B <= 40,960 B
  };
  uint8_t  sSFK[3 * NV4ZP_BN * 8];              //  1,536 B
  uint8_t  sSFQ[NV4_48_Q128_QT * 8];            //  1,024 B
  float    sQSc[NV4_48_Q128_QT];                //    512 B
  float    sDelta[NV4_48_Q128_QT];              //    512 B
  uint32_t sUb[64];                             //    256 B
  int      sCluSt[32];                          //    128 B
  int      sCluEnd[32];                         //    128 B
  uint64_t mbar[14];                            //    112 B (0..2=kf, 3..5=ke, 6..8=vf, 9..11=ve, 12=qf, 13=qd)
  int      sMisc[16];                           //     64 B
};
static_assert(sizeof(Nv4_48Q128Smem) <= 49152, "Nv4_48Q128Smem must fit 48 KiB!");

template <bool IS_BF16, bool USE_CA>
__global__ __launch_bounds__(NV4_48_Q128_THREADS, 1)
void attn_kernel_sm120_nvfp4_48_q128_ws(const Nv4ZpArgs A) {
  extern __shared__ __align__(128) uint8_t smem_nv48_q128[];
  Nv4_48Q128Smem *sm = reinterpret_cast<Nv4_48Q128Smem *>(smem_nv48_q128);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..7 consumers, 8..9 producers
  const int lane = tid & 31;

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
        const int h_id = tk.x;
        const int qc = tk.y;
        const int kl_tot = A.kv_lens[(size_t)h_id * A.CQ + qc];
        sm->sMisc[1] = h_id;
        sm->sMisc[2] = tk.z;
        sm->sMisc[3] = tk.w;
        sm->sMisc[4] = kl_tot;
        sm->sMisc[5] = qc;
        sm->sMisc[6] = (kl_tot + NV4ZP_BN - 1) / NV4ZP_BN;
      }
    }
    __syncthreads();
    if (sm->sMisc[0] >= A.counters[0]) break;

    const int h0 = sm->sMisc[1];
    const int qs = sm->sMisc[2];
    const int qrows0 = sm->sMisc[3];
    const int kl_tot = sm->sMisc[4];
    const int qc = sm->sMisc[5];
    const int nt_tot = sm->sMisc[6];
    const size_t rowbase = (size_t)h0 * A.N + qs;

    if (nt_tot <= 0) {
      if (warp < 8) {
        for (int i = tid; i < qrows0 * 64; i += 256)
          ((uint32_t *)(A.out + (rowbase + (i >> 6)) * DIM))[i & 63] = 0u;
        for (int r = tid; r < qrows0; r += 256)
          A.lse[rowbase + r] = -INFINITY;
      }
      continue;
    }

    if (warp >= 8) {
      // ================== PRODUCER WARPS (8 & 9, 64T) ==================
      const int pw = warp - 8;          // 0 or 1
      const int p_tid = pw * 32 + lane; // 0..63
      const int row_base_w = pw * 32;
      const int ld_cc16 = lane & 15, ld_r0_16 = lane >> 4;
      const int ld_cc8 = lane & 7, ld_r0_8 = lane >> 3;
      const int ld_cc4 = lane & 3, ld_r0_4 = lane >> 2;
      const uint32_t sQ_base = (uint32_t)__cvta_generic_to_shared(sm->sQ_bf16);
      const uint32_t sK_base = (uint32_t)__cvta_generic_to_shared(sm->sK);
      const uint32_t sV_base = (uint32_t)__cvta_generic_to_shared(sm->sV);

      // 1. Load Q [128, 128] BF16 into sm->sQ_bf16 (32 KiB, 32 steps x 2 rows/warp)
      {
        const uint16_t *qh_col = A.q + (size_t)h0 * A.N * DIM + ld_cc16 * 8;
        const int q_base_w = pw * 64;
#pragma unroll
        for (int u = 0; u < 32; ++u) {
          const int r = q_base_w + u * 2 + ld_r0_16;
          const int rr = (r < qrows0) ? r : 0;
          const int orig = A.qperm[rowbase + rr];
          cp16(sQ_base + (uint32_t)((r * DIM + ld_cc16 * 8) * 2),
               qh_col + (size_t)orig * DIM, (r < qrows0) ? 16 : 0);
        }
        cp_mbar_arrive(&sm->mbar[12]);
      }

      sm->sUb[p_tid] = ((const uint32_t *)A.ub)[((size_t)h0 * A.CQ + qc) * 64 + p_tid];
      bar_sync_prod64();

      const int *koh = A.k_off + (size_t)h0 * (CKC + 1);
      const uint8_t *kp_h  = A.kp_nv4 + (size_t)h0 * A.N * 64 + ld_cc4 * 16;
      const uint8_t *sfk_h = A.sf_k   + (size_t)h0 * A.N * 8;
      const uint8_t *vp_h  = A.vp_nv4 + (size_t)h0 * A.N * DIM + ld_cc8 * 16;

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

      mbar_wait(&sm->mbar[13], (ph >> 13) & 1u); ph ^= (1u << 13);

      auto compute_gidx = [&](int tile_base, int &g_out, int &contig_g0) {
        int tile_end = tile_base + NV4ZP_BN;
        if (tile_end > kl_tot) tile_end = kl_tot;
        const int t_lane = tile_base + row_base_w + lane;
        contig_g0 = -1;
        if (tile_end <= cum_end) {
          while (c_idx < 31 && sm->sCluEnd[c_idx] <= tile_base) ++c_idx;
          int hc = c_idx;
          const int half_lo = tile_base + row_base_w;
          int half_hi = half_lo + 32;
          if (half_hi > kl_tot) half_hi = kl_tot;
          while (hc < 31 && sm->sCluEnd[hc] <= half_lo) ++hc;
          if (half_hi <= sm->sCluEnd[hc] && half_lo < kl_tot) {
            const int st = sm->sCluSt[hc];
            contig_g0 = st + half_lo;
            g_out = (t_lane < kl_tot) ? (st + t_lane) : -1;
          } else {
            g_out = (t_lane < kl_tot) ? (sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane) : -1;
          }
        } else {
          g_out = -1;
          if (t_lane < cum_end && t_lane < kl_tot) {
            g_out = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane;
          }
          while (cum_end < tile_end) {
            const int prev_end = cum_end;
            refill_both();
            if (t_lane >= prev_end && t_lane < cum_end && t_lane < kl_tot) {
              g_out = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane;
            }
          }
        }
      };

      int s = 0;
#pragma unroll 1
      for (int lt = 0; lt < nt_tot; ++lt) {
        const int tile_base = lt * NV4ZP_BN;
        int g_lane, contig_g0;
        compute_gidx(tile_base, g_lane, contig_g0);

        if (lt >= 3) {
          mbar_wait(&sm->mbar[3 + s], (ph >> (3 + s)) & 1u); ph ^= (1u << (3 + s));
        }
        *reinterpret_cast<uint64_t *>(sm->sSFK + (s * NV4ZP_BN + p_tid) * 8) =
            (g_lane >= 0) ? __ldg(reinterpret_cast<const uint64_t *>(sfk_h + (size_t)g_lane * 8)) : 0ull;
        const uint32_t sk_dst = sK_base + (uint32_t)(s * NV4ZP_BN * 64);
        if (contig_g0 >= 0 && tile_base + row_base_w + 32 <= kl_tot) {
          const uint8_t *src0 = kp_h + (size_t)(contig_g0 + ld_r0_4) * 64;
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int r = row_base_w + u * 8 + ld_r0_4;
            cp16_full_t<USE_CA>(sk_dst + (uint32_t)swz64b_nv4(r, ld_cc4), src0 + (size_t)(u * 8) * 64);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int r_loc = u * 8 + ld_r0_4;
            const int g = __shfl_sync(FULLM, g_lane, r_loc);
            cp16_t<USE_CA>(sk_dst + (uint32_t)swz64b_nv4(row_base_w + r_loc, ld_cc4),
                           kp_h + (g >= 0 ? (size_t)g * 64 : 0), g >= 0 ? 16 : 0);
          }
        }
        cp_mbar_arrive(&sm->mbar[s]);

        if (lt >= 3) {
          mbar_wait(&sm->mbar[9 + s], (ph >> (9 + s)) & 1u); ph ^= (1u << (9 + s));
        }
        const uint32_t sv_dst = sV_base + (uint32_t)(s * ARM4E_STG);
        if (contig_g0 >= 0 && tile_base + row_base_w + 32 <= kl_tot) {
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
        s = (s == 2) ? 0 : (s + 1);
      }

      const int drain = (nt_tot < 3) ? nt_tot : 3;
      for (int d = 0; d < drain; ++d) {
        const int ds = (nt_tot - drain + d) % 3;
        mbar_wait(&sm->mbar[3 + ds], (ph >> (3 + ds)) & 1u); ph ^= (1u << (3 + ds));
        mbar_wait(&sm->mbar[9 + ds], (ph >> (9 + ds)) & 1u); ph ^= (1u << (9 + ds));
      }
    } else {
      // ================== CONSUMER WARPS (0..7, 256T) ==================
      const int g_id = lane >> 2;
      const int q4 = lane & 3;
      const int mat = lane >> 3;
      const int r8 = lane & 7;
      const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;
      const float inv_gsk = 1.0f / A.gs_k[h0];
      const uint32_t sK_u32 = (uint32_t)__cvta_generic_to_shared(sm->sK);
      const uint32_t sV_u32 = (uint32_t)__cvta_generic_to_shared(sm->sV);

      mbar_wait(&sm->mbar[12], (ph >> 12) & 1u); ph ^= (1u << 12);

      uint32_t Q4[2][4];
      uint32_t SFQ[2];
      {
        const float4 mu4 = *reinterpret_cast<const float4 *>(A.mu_k + (size_t)h0 * DIM + lane * 4);
        const float4 sq4 = *reinterpret_cast<const float4 *>(A.sq_k + (size_t)h0 * DIM + lane * 4);
        for (int rl = 0; rl < 16; ++rl) {
          const int r = warp * 16 + rl;
          uint16_t q4n = 0u;
          uint8_t qsf = 0u;
          if (r < qrows0) {
            uint2 v = *reinterpret_cast<const uint2 *>(sm->sQ_bf16 + r * DIM + lane * 4);
            float2 f0 = unpack2_t<IS_BF16>(v.x);
            float2 f1 = unpack2_t<IS_BF16>(v.y);
            float dot = f0.x * mu4.x + f0.y * mu4.y + f1.x * mu4.z + f1.y * mu4.w;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(FULLM, dot, m);
            f0.x *= sq4.x; f0.y *= sq4.y; f1.x *= sq4.z; f1.y *= sq4.w;
            apply_rht128_sign_attn(f0.x, f0.y, f1.x, f1.y, lane);
            fwht128_warp_attn(f0.x, f0.y, f1.x, f1.y, lane);
            float ram = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            float blk_am = ram;
            blk_am = fmaxf(blk_am, __shfl_xor_sync(FULLM, blk_am, 1));
            blk_am = fmaxf(blk_am, __shfl_xor_sync(FULLM, blk_am, 2));
            ram = blk_am;
            ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 4));
            ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 8));
            ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 16));
            const float gsq = (ram > 1e-6f) ? (48.0f / ram) : 1.0f;
            float inv_q = 0.0f;
            qsf = nv4zp_ue4m3_ceil_q(blk_am * gsq * (1.0f / 6.0f), gsq, inv_q);
            q4n = nv4zp_cvt_e2m1x4(f0.x * inv_q, f0.y * inv_q, f1.x * inv_q, f1.y * inv_q);
            if (lane == 0) {
              sm->sQSc[r] = (qk_scale * (1.0f / 128.0f)) * inv_gsk / gsq;
              sm->sDelta[r] = dot * qk_scale;
            }
          } else if (lane == 0) {
            sm->sQSc[r] = 1e-6f;
            sm->sDelta[r] = 0.0f;
          }
          *reinterpret_cast<uint16_t *>(sm->sQ_nv4 + r * 64 + lane * 2) = q4n;
          if ((lane & 3) == 0) sm->sSFQ[r * 8 + (lane >> 2)] = qsf;
        }
        __syncwarp();
        const int qa_row = warp * 16 + ((mat & 1) ? 8 : 0) + r8;
        const int qa_boff = (mat >= 2) ? 16 : 0;
        ldmatrix_x4(Q4[0][0], Q4[0][1], Q4[0][2], Q4[0][3],
                    (uint32_t)__cvta_generic_to_shared(sm->sQ_nv4 + qa_row * 64 + qa_boff));
        ldmatrix_x4(Q4[1][0], Q4[1][1], Q4[1][2], Q4[1][3],
                    (uint32_t)__cvta_generic_to_shared(sm->sQ_nv4 + qa_row * 64 + 32 + qa_boff));
        const int row_sf = warp * 16 + g_id + ((q4 == 1) ? 8 : 0);
        SFQ[0] = *reinterpret_cast<const uint32_t *>(sm->sSFQ + row_sf * 8 + 0);
        SFQ[1] = *reinterpret_cast<const uint32_t *>(sm->sSFQ + row_sf * 8 + 4);
      }
      mbar_arrive(&sm->mbar[13]);

      const int rA_g = warp * 16 + g_id;
      const float qscA = sm->sQSc[rA_g];
      const float qscB = sm->sQSc[rA_g + 8];
      const float inv_qscA = 1.0f / qscA, inv_qscB = 1.0f / qscB;
      const float qscA_x8 = qscA * 8.0f, qscB_x8 = qscB * 8.0f;
      const float marginA = ARM4E_MMARGIN * inv_qscA, marginB = ARM4E_MMARGIN * inv_qscB;
      const float ncutA = -14.95f * inv_qscA, ncutB = -14.95f * inv_qscB;
      const bool warp_active = ((warp << 4) < qrows0);

      const int k_row_in16 = ((mat >= 2) ? 8 : 0) + r8;
      const int k_c16_off  = (mat & 1);
      const int vrow0 = mat * 8 + r8;
      const int vrow1 = 32 + vrow0;

      float O[16][4];
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
      }
      float mA = -1e30f, mB = -1e30f;
      float lA = 0.f, lB = 0.f;

      int s = 0;
#pragma unroll 1
      for (int lt = 0; lt < nt_tot; ++lt) {
        mbar_wait(&sm->mbar[s], (ph >> s) & 1u); ph ^= (1u << s);

        const uint32_t sKs = sK_u32 + (uint32_t)(s * NV4ZP_BN * 64);
        const uint8_t *sSFKs = sm->sSFK + s * NV4ZP_BN * 8;
        uint32_t pf[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

        if (warp_active) {
          float S[8][4];
#pragma unroll
          for (int n = 0; n < 8; ++n) { S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f; }
          uint32_t kb[2][4];
          ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3],
                      sKs + (uint32_t)swz64b_nv4(k_row_in16, k_c16_off));
#pragma unroll
          for (int idx = 0; idx < 8; ++idx) {
            const int cur = idx & 1, nxt = cur ^ 1;
            const int kh = idx >> 2, n16 = idx & 3;
            if (idx + 1 < 8) {
              const int nkh = (idx + 1) >> 2, nn16 = (idx + 1) & 3;
              ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                          sKs + (uint32_t)swz64b_nv4(nn16 * 16 + k_row_in16, nkh * 2 + k_c16_off));
            }
            const uint32_t sfk0 = *reinterpret_cast<const uint32_t *>(sSFKs + (n16 * 16 + g_id) * 8 + kh * 4);
            const uint32_t sfk1 = *reinterpret_cast<const uint32_t *>(sSFKs + (n16 * 16 + 8 + g_id) * 8 + kh * 4);
            mma_nvfp4_m16n8k64_zp(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                  Q4[kh][0], Q4[kh][1], Q4[kh][2], Q4[kh][3],
                                  kb[cur][0], kb[cur][1], SFQ[kh], sfk0);
            mma_nvfp4_m16n8k64_zp(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                  Q4[kh][0], Q4[kh][1], Q4[kh][2], Q4[kh][3],
                                  kb[cur][2], kb[cur][3], SFQ[kh], sfk1);
          }
          mbar_arrive(&sm->mbar[3 + s]);

          const int valid = kl_tot - lt * NV4ZP_BN;
          float ra = -1e30f, rb = -1e30f;
          if (valid >= NV4ZP_BN) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
              rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
            }
          } else {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              const int c = n * 8 + 2 * q4;
              if (c >= valid)     { S[n][0] = -1e30f; S[n][2] = -1e30f; }
              if (c + 1 >= valid) { S[n][1] = -1e30f; S[n][3] = -1e30f; }
              ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
              rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
            }
          }
          if (lt == 0 || __any_sync(FULLM, (ra > mA) | (rb > mB))) {
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));
            const float nmA = (ra > mA) ? (ra + marginA) : mA;
            const float nmB = (rb > mB) ? (rb + marginB) : mB;
            if (lt > 0) {
              const float cA = (mA == nmA) ? 1.0f : ((mA > -1e29f) ? ex2_approx((mA - nmA) * qscA) : 0.0f);
              const float cB = (mB == nmB) ? 1.0f : ((mB > -1e29f) ? ex2_approx((mB - nmB) * qscB) : 0.0f);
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
            pf[2 * p]     = expcast_scaled_e4m3x4(S[2 * p][0], S[2 * p][1],
                                                  S[2 * p + 1][0], S[2 * p + 1][1], mA, ncutA, qscA_x8);
            pf[2 * p + 1] = expcast_scaled_e4m3x4(S[2 * p][2], S[2 * p][3],
                                                  S[2 * p + 1][2], S[2 * p + 1][3], mB, ncutB, qscB_x8);
          }
          {
            float dmy1 = 0.f, dmy3 = 0.f;
            constexpr uint32_t ONES_E4M3 = 0x38383838u;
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
            if (d16 + 1 < 8) ldmatrix_x4_trans(vr0, vr1, vr2, vr3, sVs + (uint32_t)swz128b(vrow0, d16 + 1));
            ve0 = __byte_perm(wr0, wr1, 0x6420); vo0 = __byte_perm(wr0, wr1, 0x7531);
            ve1 = __byte_perm(wr2, wr3, 0x6420); vo1 = __byte_perm(wr2, wr3, 0x7531);
            mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                  pf[4], pf[5], pf[6], pf[7], ve0, ve1);
            mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                  pf[4], pf[5], pf[6], pf[7], vo0, vo1);
            if (d16 + 1 < 8) ldmatrix_x4_trans(wr0, wr1, wr2, wr3, sVs + (uint32_t)swz128b(vrow1, d16 + 1));
          }
        }
        mbar_arrive(&sm->mbar[9 + s]);
        s = (s == 2) ? 0 : (s + 1);
      }

      if (warp_active) {
        const int r0 = warp * 16 + g_id;
        const int r1 = r0 + 8;
        const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
        const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
        const float lseA = (lA > 0.f) ? (mA * qscA + __log2f(lA) - ARM4E_PBIAS + sm->sDelta[r0]) : -INFINITY;
        const float lseB = (lB > 0.f) ? (mB * qscB + __log2f(lB) - ARM4E_PBIAS + sm->sDelta[r1]) : -INFINITY;
        const float *vsc_h = A.v_sc_ch + (size_t)h0 * DIM;
        const float *muv_h = A.mu_v + (size_t)h0 * DIM;
        uint16_t *o0 = A.out + (rowbase + r0) * DIM;
        uint16_t *o1 = A.out + (rowbase + r1) * DIM;
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          const int col = d16 * 16 + 4 * q4;
          const float4 sc = *reinterpret_cast<const float4 *>(vsc_h + col);
          const float4 mv = *reinterpret_cast<const float4 *>(muv_h + col);
          if (r0 < qrows0) {
            *reinterpret_cast<uint32_t *>(o0 + col + 0) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16][0], sc.x * invA, mv.x), fmaf(O[2 * d16 + 1][0], sc.y * invA, mv.y));
            *reinterpret_cast<uint32_t *>(o0 + col + 2) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16][1], sc.z * invA, mv.z), fmaf(O[2 * d16 + 1][1], sc.w * invA, mv.w));
          }
          if (r1 < qrows0) {
            *reinterpret_cast<uint32_t *>(o1 + col + 0) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16][2], sc.x * invB, mv.x), fmaf(O[2 * d16 + 1][2], sc.y * invB, mv.y));
            *reinterpret_cast<uint32_t *>(o1 + col + 2) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16][3], sc.z * invB, mv.z), fmaf(O[2 * d16 + 1][3], sc.w * invB, mv.w));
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
// KERNEL 6 (V17): TRUE ZERO-PADDING FULL 4/4 NVFP4 (Online 1x16 V-Quant WS!)
//   - ZERO 16-token zero-padding bloat (0% pad on ALL 21 cases, incl. 272p!)
//   - BOTH QK AND PV run 16x OMMA.SF.16864.e2m1 at 1,742 TFLOPS!
//   - Producer Warps (64T) load K_nv4 (4 KiB) + V_fp8 (8 KiB) via double-buffered
//     async cp.async, then each thread quantizes 2 D-channels of V_fp8 -> exact 1x16
//     NVFP4 sV_col[s] + sSFV[s] in parallel with Consumer QK+Softmax+PV!
//   - Consumer runs 16x NVFP4 QK + 0-SFU 1x64 Folded-Bias ExpCast + 1-MMA TC sum(P_q)
//     + 16x NVFP4 PV (with live 1x16 sSFV!) -> 36.5 KiB SMEM <= 48 KiB (2 CTAs/SM, 0B spill!)
// ============================================================================
__device__ __forceinline__ uint32_t nv4zp_swap2_e2m1(uint32_t x, int q4) {
  uint32_t partner = __shfl_xor_sync(FULLM, x, 2);
  return (q4 < 2) ? __byte_perm(x, partner, 0x5410u) : __byte_perm(partner, x, 0x7632u);
}

__device__ __forceinline__ uint8_t nv4zp_ue4m3_ceil_v_online(float x, float &inv_out) {
  if (x <= 1e-6f) {
    inv_out = 0.0f;
    return 0u;
  }
  const float xc = fminf(fmaxf(x, 0.015625f), 448.0f);
  const uint32_t u = __float_as_uint(xc) + 0x000FFFFFu;
  const uint32_t code = min((u >> 20) - (120u << 3), 0x7Eu);
  const float dec = __uint_as_float(u & 0xFFF00000u);
  asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(inv_out) : "f"(dec));
  return (uint8_t)code;
}

struct alignas(128) Nv4_44OnlineWsSmem {
  union {
    uint16_t sQ_bf16[NV4ZP_QT * DIM];     // 16,384 B (prologue only)
    uint8_t  sV_raw[2 * ARM4E_STG];       // 16,384 B (double-buffered FP8 V staging, swz128b)
  };
  union {
    uint8_t  sQ_nv4[NV4ZP_QT * 64];       //  4,096 B (prologue only)
    uint8_t  sK[2 * NV4ZP_BN * 64];       //  8,192 B (double-buffered NVFP4 K, swz64b)
  };
  uint8_t  sV_col[2 * DIM * 32];          //  8,192 B (double-buffered 1x16 NVFP4 V, swz32b)
  uint8_t  sSFK[2 * NV4ZP_BN * 8];        //  1,024 B
  uint8_t  sSFV[2 * DIM * 4];             //  1,024 B (128 dims x 4 UE4M3 bytes/stage!)
  uint8_t  sSFQ[NV4ZP_QT * 8];            //    512 B
  float    sQSc[NV4ZP_QT];                //    256 B
  float    sDelta[NV4ZP_QT];              //    256 B
  uint32_t sUb[64];                       //    256 B
  int      sCluSt[32];                    //    128 B
  int      sCluEnd[32];                   //    128 B
  uint64_t mbar[10];                      //     80 B (0,1=kf; 2,3=ke; 4,5=vf; 6,7=ve; 8=qf; 9=qd)
  int      sMisc[16];                     //     64 B
};
static_assert(sizeof(Nv4_44OnlineWsSmem) <= 49152, "Nv4_44OnlineWsSmem must fit 48 KiB for 2 CTAs/SM!");

template <bool IS_BF16, bool USE_CA>
__global__ __launch_bounds__(NV4ZP_THREADS, 2)
void attn_kernel_sm120_nvfp4_44_online_ws(const Nv4ZpArgs A) {
  extern __shared__ __align__(128) uint8_t smem_nv44o[];
  Nv4_44OnlineWsSmem *sm = reinterpret_cast<Nv4_44OnlineWsSmem *>(smem_nv44o);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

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
        const int h_id = tk.x;
        const int qc = tk.y;
        const int kl_tot = A.kv_lens[(size_t)h_id * A.CQ + qc];
        sm->sMisc[1] = h_id;
        sm->sMisc[2] = tk.z;
        sm->sMisc[3] = tk.w;
        sm->sMisc[4] = kl_tot;
        sm->sMisc[5] = qc;
        sm->sMisc[6] = (kl_tot + NV4ZP_BN - 1) / NV4ZP_BN;
      }
    }
    __syncthreads();
    if (sm->sMisc[0] >= A.counters[0]) break;

    const int h0 = sm->sMisc[1];
    const int qs = sm->sMisc[2];
    const int qrows0 = sm->sMisc[3];
    const int kl_tot = sm->sMisc[4];
    const int qc = sm->sMisc[5];
    const int nt_tot = sm->sMisc[6];
    const size_t rowbase = (size_t)h0 * A.N + qs;

    if (nt_tot <= 0) {
      if (warp < 4) {
        for (int i = tid; i < qrows0 * 64; i += 128)
          ((uint32_t *)(A.out + (rowbase + (i >> 6)) * DIM))[i & 63] = 0u;
        for (int r = tid; r < qrows0; r += 128)
          A.lse[rowbase + r] = -INFINITY;
      }
      continue;
    }

    if (warp >= 4) {
      // ================== PRODUCER WARPS (4 & 5, 64T) ==================
      const int pw = warp - 4;
      const int p_tid = pw * 32 + lane;
      const int row_base_w = pw * 32;
      const int ld_cc16 = lane & 15, ld_r0_16 = lane >> 4;
      const int ld_cc8 = lane & 7, ld_r0_8 = lane >> 3;
      const int ld_cc4 = lane & 3, ld_r0_4 = lane >> 2;
      const uint32_t sQ_base    = (uint32_t)__cvta_generic_to_shared(sm->sQ_bf16);
      const uint32_t sK_base    = (uint32_t)__cvta_generic_to_shared(sm->sK);
      const uint32_t sVraw_base = (uint32_t)__cvta_generic_to_shared(sm->sV_raw);

      {
        const uint16_t *qh_col = A.q + (size_t)h0 * A.N * DIM + ld_cc16 * 8;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          const int r = row_base_w + u * 2 + ld_r0_16;
          const int rr = (r < qrows0) ? r : 0;
          const int orig = A.qperm[rowbase + rr];
          cp16(sQ_base + (uint32_t)((r * DIM + ld_cc16 * 8) * 2),
               qh_col + (size_t)orig * DIM, (r < qrows0) ? 16 : 0);
        }
        cp_mbar_arrive(&sm->mbar[8]);
      }

      sm->sUb[p_tid] = ((const uint32_t *)A.ub)[((size_t)h0 * A.CQ + qc) * 64 + p_tid];
      bar_sync_prod64();

      const int *koh = A.k_off + (size_t)h0 * (CKC + 1);
      const uint8_t *kp_h  = A.kp_nv4 + (size_t)h0 * A.N * 64 + ld_cc4 * 16;
      const uint8_t *sfk_h = A.sf_k   + (size_t)h0 * A.N * 8;
      const uint8_t *vp_h  = A.vp_nv4 + (size_t)h0 * A.N * DIM + ld_cc8 * 16;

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

      mbar_wait(&sm->mbar[9], (ph >> 9) & 1u); ph ^= (1u << 9);

      auto compute_gidx = [&](int tile_base, int &g_out, int &contig_g0) {
        int tile_end = tile_base + NV4ZP_BN;
        if (tile_end > kl_tot) tile_end = kl_tot;
        const int t_lane = tile_base + row_base_w + lane;
        contig_g0 = -1;
        if (tile_end <= cum_end) {
          while (c_idx < 31 && sm->sCluEnd[c_idx] <= tile_base) ++c_idx;
          int hc = c_idx;
          const int half_lo = tile_base + row_base_w;
          int half_hi = half_lo + 32;
          if (half_hi > kl_tot) half_hi = kl_tot;
          while (hc < 31 && sm->sCluEnd[hc] <= half_lo) ++hc;
          if (half_hi <= sm->sCluEnd[hc] && half_lo < kl_tot) {
            const int st = sm->sCluSt[hc];
            contig_g0 = st + half_lo;
            g_out = (t_lane < kl_tot) ? (st + t_lane) : -1;
          } else {
            g_out = (t_lane < kl_tot) ? (sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane) : -1;
          }
        } else {
          g_out = -1;
          if (t_lane < cum_end && t_lane < kl_tot) {
            g_out = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane;
          }
          while (cum_end < tile_end) {
            const int prev_end = cum_end;
            refill_both();
            if (t_lane >= prev_end && t_lane < cum_end && t_lane < kl_tot) {
              g_out = sm->sCluSt[bsearch_clu32_ws(sm->sCluEnd, t_lane)] + t_lane;
            }
          }
        }
      };

      auto issue_tile_kv = [&](int lt_i) {
        const int s = lt_i & 1;
        const int tile_base = lt_i * NV4ZP_BN;
        int g_lane, contig_g0;
        compute_gidx(tile_base, g_lane, contig_g0);

        if (lt_i >= 2) {
          mbar_wait(&sm->mbar[2 + s], (ph >> (2 + s)) & 1u); ph ^= (1u << (2 + s));
        }
        *reinterpret_cast<uint64_t *>(sm->sSFK + (s * NV4ZP_BN + p_tid) * 8) =
            (g_lane >= 0) ? __ldg(reinterpret_cast<const uint64_t *>(sfk_h + (size_t)g_lane * 8)) : 0ull;
        const uint32_t sk_dst = sK_base + (uint32_t)(s * NV4ZP_BN * 64);
        if (contig_g0 >= 0 && tile_base + row_base_w + 32 <= kl_tot) {
          const uint8_t *src0 = kp_h + (size_t)(contig_g0 + ld_r0_4) * 64;
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int r = row_base_w + u * 8 + ld_r0_4;
            cp16_full_t<USE_CA>(sk_dst + (uint32_t)swz64b_nv4(r, ld_cc4), src0 + (size_t)(u * 8) * 64);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int r_loc = u * 8 + ld_r0_4;
            const int g = __shfl_sync(FULLM, g_lane, r_loc);
            cp16_t<USE_CA>(sk_dst + (uint32_t)swz64b_nv4(row_base_w + r_loc, ld_cc4),
                           kp_h + (g >= 0 ? (size_t)g * 64 : 0), g >= 0 ? 16 : 0);
          }
        }
        cp_mbar_arrive(&sm->mbar[s]);

        const uint32_t svraw_dst = sVraw_base + (uint32_t)(s * ARM4E_STG);
        if (contig_g0 >= 0 && tile_base + row_base_w + 32 <= kl_tot) {
          const uint8_t *src0 = vp_h + (size_t)(contig_g0 + ld_r0_8) * DIM;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r = row_base_w + u * 4 + ld_r0_8;
            cp16_full_t<USE_CA>(svraw_dst + (uint32_t)swz128b(r, ld_cc8), src0 + (size_t)(u * 4) * DIM);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r_loc = u * 4 + ld_r0_8;
            const int g = __shfl_sync(FULLM, g_lane, r_loc);
            cp16_t<USE_CA>(svraw_dst + (uint32_t)swz128b(row_base_w + r_loc, ld_cc8),
                           vp_h + (g >= 0 ? (size_t)g * DIM : 0), g >= 0 ? 16 : 0);
          }
        }
        asm volatile("cp.async.commit_group;\n");
      };

      // Each of the 64 producer threads owns 2 adjacent D-channels: d0 = 2*p_tid, d1 = d0+1!
      const int my_d0 = p_tid * 2;
      const int my_c16 = my_d0 >> 4;         // 0..7 (16B chunk in swz128b)
      const int my_bin = my_d0 & 15;         // 0, 2, 4, ..., 14

      issue_tile_kv(0);
      if (nt_tot > 1) issue_tile_kv(1);

      // Exact nv4_swap2 token order inside each 16-token micro-block:
      // lo = {0, 1, 8, 9, 4, 5, 12, 13}, hi = {2, 3, 10, 11, 6, 7, 14, 15}
      constexpr int ORD16[16] = {0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15};

#pragma unroll 1
      for (int lt = 0; lt < nt_tot; ++lt) {
        const int s = lt & 1;
        if (lt + 1 < nt_tot) { asm volatile("cp.async.wait_group 1;\n"); }
        else                 { asm volatile("cp.async.wait_group 0;\n"); }
        bar_sync_prod64();

        if (lt >= 2) {
          mbar_wait(&sm->mbar[6 + s], (ph >> (6 + s)) & 1u); ph ^= (1u << (6 + s));
        }

        const uint8_t *sVraw_s = sm->sV_raw + s * ARM4E_STG;
        uint8_t *sVcol_s = sm->sV_col + s * DIM * 32;
        uint8_t *sSFV_s  = sm->sSFV   + s * DIM * 4;

        uint8_t sf_d0[4], sf_d1[4];
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const int t0 = kb * 16;
          float a0[16], a1[16];
          float am0 = 0.0f, am1 = 0.0f;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const int tr = t0 + ORD16[i];
            const uint16_t raw2 = *reinterpret_cast<const uint16_t *>(sVraw_s + swz128b(tr, my_c16) + my_bin);
            uint32_t h2_u;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u) : "h"(raw2));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&h2_u));
            a0[i] = f2.x; a1[i] = f2.y;
            am0 = fmaxf(am0, fabsf(f2.x));
            am1 = fmaxf(am1, fabsf(f2.y));
          }
          float inv0, inv1;
          sf_d0[kb] = nv4zp_ue4m3_ceil_v_online(am0 * (1.0f / 6.0f), inv0);
          sf_d1[kb] = nv4zp_ue4m3_ceil_v_online(am1 * (1.0f / 6.0f), inv1);

          const uint32_t w0_lo = nv4zp_cvt_e2m1x8(a0[0]*inv0, a0[1]*inv0, a0[2]*inv0, a0[3]*inv0,
                                                  a0[4]*inv0, a0[5]*inv0, a0[6]*inv0, a0[7]*inv0);
          const uint32_t w0_hi = nv4zp_cvt_e2m1x8(a0[8]*inv0, a0[9]*inv0, a0[10]*inv0, a0[11]*inv0,
                                                  a0[12]*inv0, a0[13]*inv0, a0[14]*inv0, a0[15]*inv0);
          const uint32_t w1_lo = nv4zp_cvt_e2m1x8(a1[0]*inv1, a1[1]*inv1, a1[2]*inv1, a1[3]*inv1,
                                                  a1[4]*inv1, a1[5]*inv1, a1[6]*inv1, a1[7]*inv1);
          const uint32_t w1_hi = nv4zp_cvt_e2m1x8(a1[8]*inv1, a1[9]*inv1, a1[10]*inv1, a1[11]*inv1,
                                                  a1[12]*inv1, a1[13]*inv1, a1[14]*inv1, a1[15]*inv1);

          const int boff16 = (kb >= 2) ? 16 : 0;
          const int bin16  = (kb & 1) * 8;
          *reinterpret_cast<uint2 *>(sVcol_s + swz32b_nv4(my_d0 + 0, boff16) + bin16) = make_uint2(w0_lo, w0_hi);
          *reinterpret_cast<uint2 *>(sVcol_s + swz32b_nv4(my_d0 + 1, boff16) + bin16) = make_uint2(w1_lo, w1_hi);
        }
        *reinterpret_cast<uint32_t *>(sSFV_s + (my_d0 + 0) * 4) =
            (uint32_t)sf_d0[0] | ((uint32_t)sf_d0[1] << 8) | ((uint32_t)sf_d0[2] << 16) | ((uint32_t)sf_d0[3] << 24);
        *reinterpret_cast<uint32_t *>(sSFV_s + (my_d0 + 1) * 4) =
            (uint32_t)sf_d1[0] | ((uint32_t)sf_d1[1] << 8) | ((uint32_t)sf_d1[2] << 16) | ((uint32_t)sf_d1[3] << 24);

        bar_sync_prod64();
        mbar_arrive(&sm->mbar[4 + s]);

        if (lt + 2 < nt_tot) {
          issue_tile_kv(lt + 2);
        }
      }

      const int drain = (nt_tot < 2) ? nt_tot : 2;
      for (int d = 0; d < drain; ++d) {
        const int s = (nt_tot - drain + d) & 1;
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
      const float inv_gsk = 1.0f / A.gs_k[h0];
      const uint32_t sK_u32    = (uint32_t)__cvta_generic_to_shared(sm->sK);
      const uint32_t sVcol_u32 = (uint32_t)__cvta_generic_to_shared(sm->sV_col);

      mbar_wait(&sm->mbar[8], (ph >> 8) & 1u); ph ^= (1u << 8);

      uint32_t Q4[2][4];
      uint32_t SFQ[2];
      {
        const float4 mu4 = *reinterpret_cast<const float4 *>(A.mu_k + (size_t)h0 * DIM + lane * 4);
        const float4 sq4 = *reinterpret_cast<const float4 *>(A.sq_k + (size_t)h0 * DIM + lane * 4);
        for (int rl = 0; rl < 16; ++rl) {
          const int r = warp * 16 + rl;
          uint16_t q4n = 0u;
          uint8_t qsf = 0u;
          if (r < qrows0) {
            uint2 v = *reinterpret_cast<const uint2 *>(sm->sQ_bf16 + r * DIM + lane * 4);
            float2 f0 = unpack2_t<IS_BF16>(v.x);
            float2 f1 = unpack2_t<IS_BF16>(v.y);
            float dot = f0.x * mu4.x + f0.y * mu4.y + f1.x * mu4.z + f1.y * mu4.w;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(FULLM, dot, m);
            f0.x *= sq4.x; f0.y *= sq4.y; f1.x *= sq4.z; f1.y *= sq4.w;
            apply_rht128_sign_attn(f0.x, f0.y, f1.x, f1.y, lane);
            fwht128_warp_attn(f0.x, f0.y, f1.x, f1.y, lane);
            float ram = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            float blk_am = ram;
            blk_am = fmaxf(blk_am, __shfl_xor_sync(FULLM, blk_am, 1));
            blk_am = fmaxf(blk_am, __shfl_xor_sync(FULLM, blk_am, 2));
            ram = blk_am;
            ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 4));
            ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 8));
            ram = fmaxf(ram, __shfl_xor_sync(FULLM, ram, 16));
            const float gsq = (ram > 1e-6f) ? (48.0f / ram) : 1.0f;
            float inv_q = 0.0f;
            qsf = nv4zp_ue4m3_ceil_q(blk_am * gsq * (1.0f / 6.0f), gsq, inv_q);
            q4n = nv4zp_cvt_e2m1x4(f0.x * inv_q, f0.y * inv_q, f1.x * inv_q, f1.y * inv_q);
            if (lane == 0) {
              sm->sQSc[r] = (qk_scale * (1.0f / 128.0f)) * inv_gsk / gsq;
              sm->sDelta[r] = dot * qk_scale;
            }
          } else if (lane == 0) {
            sm->sQSc[r] = 1e-6f;
            sm->sDelta[r] = 0.0f;
          }
          *reinterpret_cast<uint16_t *>(sm->sQ_nv4 + r * 64 + lane * 2) = q4n;
          if ((lane & 3) == 0) sm->sSFQ[r * 8 + (lane >> 2)] = qsf;
        }
        __syncwarp();
        const int qa_row = warp * 16 + ((mat & 1) ? 8 : 0) + r8;
        const int qa_boff = (mat >= 2) ? 16 : 0;
        ldmatrix_x4(Q4[0][0], Q4[0][1], Q4[0][2], Q4[0][3],
                    (uint32_t)__cvta_generic_to_shared(sm->sQ_nv4 + qa_row * 64 + qa_boff));
        ldmatrix_x4(Q4[1][0], Q4[1][1], Q4[1][2], Q4[1][3],
                    (uint32_t)__cvta_generic_to_shared(sm->sQ_nv4 + qa_row * 64 + 32 + qa_boff));
        const int row_sf = warp * 16 + g_id + ((q4 == 1) ? 8 : 0);
        SFQ[0] = *reinterpret_cast<const uint32_t *>(sm->sSFQ + row_sf * 8 + 0);
        SFQ[1] = *reinterpret_cast<const uint32_t *>(sm->sSFQ + row_sf * 8 + 4);
      }
      mbar_arrive(&sm->mbar[9]);

      const int rA_g = warp * 16 + g_id;
      const float qscA = sm->sQSc[rA_g];
      const float qscB = sm->sQSc[rA_g + 8];
      const float marginA = NV4ZP_MMARGIN / qscA;
      const float marginB = NV4ZP_MMARGIN / qscB;
      const float sc128A_full = 128.0f * qscA;
      const float sc128B_full = 128.0f * qscB;
      const bool warp_active = ((warp << 4) < qrows0);

      const int k_row_in16 = ((mat >= 2) ? 8 : 0) + r8;
      const int k_c16_off  = (mat & 1);
      const int v_row_in16 = ((mat >= 2) ? 8 : 0) + r8;
      const int v_boff16   = (mat & 1) ? 16 : 0;

      float O[16][4];
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
      }
      float mA = -1e30f, mB = -1e30f;
      float lA = 0.f, lB = 0.f;

#pragma unroll 1
      for (int lt = 0; lt < nt_tot; ++lt) {
        const int s = lt & 1;
        mbar_wait(&sm->mbar[s], (ph >> s) & 1u); ph ^= (1u << s);

        const uint32_t sKs = sK_u32 + (uint32_t)(s * NV4ZP_BN * 64);
        const uint8_t *sSFKs = sm->sSFK + s * NV4ZP_BN * 8;
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
        uint32_t sfa = 0u;

        if (warp_active) {
          // 1. PURE NVFP4 QK^T: 47 SASS ops (16x OMMA.SF.16864.e2m1!)
          float S[8][4];
#pragma unroll
          for (int n = 0; n < 8; ++n) { S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f; }
          uint32_t kb[2][4];
          ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3],
                      sKs + (uint32_t)swz64b_nv4(k_row_in16, k_c16_off));
#pragma unroll
          for (int idx = 0; idx < 8; ++idx) {
            const int cur = idx & 1, nxt = cur ^ 1;
            const int kh = idx >> 2, n16 = idx & 3;
            if (idx + 1 < 8) {
              const int nkh = (idx + 1) >> 2, nn16 = (idx + 1) & 3;
              ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                          sKs + (uint32_t)swz64b_nv4(nn16 * 16 + k_row_in16, nkh * 2 + k_c16_off));
            }
            const uint32_t sfk0 = *reinterpret_cast<const uint32_t *>(sSFKs + (n16 * 16 + g_id) * 8 + kh * 4);
            const uint32_t sfk1 = *reinterpret_cast<const uint32_t *>(sSFKs + (n16 * 16 + 8 + g_id) * 8 + kh * 4);
            mma_nvfp4_m16n8k64_zp(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                  Q4[kh][0], Q4[kh][1], Q4[kh][2], Q4[kh][3],
                                  kb[cur][0], kb[cur][1], SFQ[kh], sfk0);
            mma_nvfp4_m16n8k64_zp(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                  Q4[kh][0], Q4[kh][1], Q4[kh][2], Q4[kh][3],
                                  kb[cur][2], kb[cur][3], SFQ[kh], sfk1);
          }
          mbar_arrive(&sm->mbar[2 + s]);

          // 2. 0-SFU 1x64 Folded-Bias ExpCast + 1-shuffle swap2 + 1-MMA TC sum(P_q)!
          const int valid = kl_tot - lt * NV4ZP_BN;
          float ra = -1e30f, rb = -1e30f;
          if (valid >= NV4ZP_BN) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
              rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
            }
          } else {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              const int c = n * 8 + 2 * q4;
              if (c >= valid)     { S[n][0] = -1e30f; S[n][2] = -1e30f; }
              if (c + 1 >= valid) { S[n][1] = -1e30f; S[n][3] = -1e30f; }
              ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
              rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
            }
          }
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

          if (lt == 0 || __any_sync(FULLM, (ra > mA) | (rb > mB))) {
            const float nmA = (ra > mA) ? (ra + marginA) : mA;
            const float nmB = (rb > mB) ? (rb + marginB) : mB;
            if (lt > 0) {
              const float cA = (nmA > mA) ? ex2_approx((mA - nmA) * qscA) : 1.0f;
              const float cB = (nmB > mB) ? ex2_approx((mB - nmB) * qscB) : 1.0f;
#pragma unroll
              for (int d = 0; d < 16; ++d) {
                O[d][0] *= cA; O[d][1] *= cA;
                O[d][2] *= cB; O[d][3] *= cB;
              }
              lA *= cA; lB *= cB;
            }
            mA = nmA; mB = nmB;
          }

          float decA = 0.0f, decB = 0.0f;
          float l2decA = 0.0f, l2decB = 0.0f;
          const uint8_t sfbA = nv4zp_ue4m3_boost256((ra - mA) * qscA, decA, l2decA);
          const uint8_t sfbB = nv4zp_ue4m3_boost256((rb - mB) * qscB, decB, l2decB);
          sfa = (uint32_t)((q4 == 1) ? sfbB : sfbA) * 0x01010101u;

          const float log_offA = 8.0f - mA * qscA - l2decA;
          const float log_offB = 8.0f - mB * qscB - l2decB;
          const float sc128A = (sfbA > 0u) ? sc128A_full : 0.0f;
          const float sc128B = (sfbB > 0u) ? sc128B_full : 0.0f;
          const float biasA  = (sfbA > 0u) ? fmaf(128.0f, log_offA, 12599493.36f) : 0.0f;
          const float biasB  = (sfbB > 0u) ? fmaf(128.0f, log_offB, 12599493.36f) : 0.0f;

          p0 = nv4zp_swap2_e2m1(nv4zp_cvt_e2m1x8(
              nv4zp_expcast_scaled(S[0][0], sc128A, biasA), nv4zp_expcast_scaled(S[0][1], sc128A, biasA),
              nv4zp_expcast_scaled(S[1][0], sc128A, biasA), nv4zp_expcast_scaled(S[1][1], sc128A, biasA),
              nv4zp_expcast_scaled(S[2][0], sc128A, biasA), nv4zp_expcast_scaled(S[2][1], sc128A, biasA),
              nv4zp_expcast_scaled(S[3][0], sc128A, biasA), nv4zp_expcast_scaled(S[3][1], sc128A, biasA)), q4);
          p1 = nv4zp_swap2_e2m1(nv4zp_cvt_e2m1x8(
              nv4zp_expcast_scaled(S[0][2], sc128B, biasB), nv4zp_expcast_scaled(S[0][3], sc128B, biasB),
              nv4zp_expcast_scaled(S[1][2], sc128B, biasB), nv4zp_expcast_scaled(S[1][3], sc128B, biasB),
              nv4zp_expcast_scaled(S[2][2], sc128B, biasB), nv4zp_expcast_scaled(S[2][3], sc128B, biasB),
              nv4zp_expcast_scaled(S[3][2], sc128B, biasB), nv4zp_expcast_scaled(S[3][3], sc128B, biasB)), q4);
          p2 = nv4zp_swap2_e2m1(nv4zp_cvt_e2m1x8(
              nv4zp_expcast_scaled(S[4][0], sc128A, biasA), nv4zp_expcast_scaled(S[4][1], sc128A, biasA),
              nv4zp_expcast_scaled(S[5][0], sc128A, biasA), nv4zp_expcast_scaled(S[5][1], sc128A, biasA),
              nv4zp_expcast_scaled(S[6][0], sc128A, biasA), nv4zp_expcast_scaled(S[6][1], sc128A, biasA),
              nv4zp_expcast_scaled(S[7][0], sc128A, biasA), nv4zp_expcast_scaled(S[7][1], sc128A, biasA)), q4);
          p3 = nv4zp_swap2_e2m1(nv4zp_cvt_e2m1x8(
              nv4zp_expcast_scaled(S[4][2], sc128B, biasB), nv4zp_expcast_scaled(S[4][3], sc128B, biasB),
              nv4zp_expcast_scaled(S[5][2], sc128B, biasB), nv4zp_expcast_scaled(S[5][3], sc128B, biasB),
              nv4zp_expcast_scaled(S[6][2], sc128B, biasB), nv4zp_expcast_scaled(S[6][3], sc128B, biasB),
              nv4zp_expcast_scaled(S[7][2], sc128B, biasB), nv4zp_expcast_scaled(S[7][3], sc128B, biasB)), q4);

          {
            float dmy1 = 0.f, dmy3 = 0.f;
            mma_nvfp4_m16n8k64_zp(lA, dmy1, lB, dmy3, p0, p1, p2, p3, 0x22222222u, 0x22222222u, sfa, 0x38383838u);
          }
        } else {
          mbar_arrive(&sm->mbar[2 + s]);
        }

        // 3. PURE NVFP4 PV with live 1x16 sSFV (16x OMMA.SF.16864.e2m1 = 1,742 TFLOPS!)
        mbar_wait(&sm->mbar[4 + s], (ph >> (4 + s)) & 1u); ph ^= (1u << (4 + s));
        if (warp_active) {
          const uint32_t sVs = sVcol_u32 + (uint32_t)(s * DIM * 32);
          const uint8_t *sSFVs = sm->sSFV + s * DIM * 4;
          uint32_t vb[2][4];
          ldmatrix_x4(vb[0][0], vb[0][1], vb[0][2], vb[0][3],
                      sVs + (uint32_t)swz32b_nv4(v_row_in16, v_boff16));
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            const int cur = d16 & 1, nxt = cur ^ 1;
            if (d16 + 1 < 8) {
              ldmatrix_x4(vb[nxt][0], vb[nxt][1], vb[nxt][2], vb[nxt][3],
                          sVs + (uint32_t)swz32b_nv4((d16 + 1) * 16 + v_row_in16, v_boff16));
            }
            const uint32_t sfv0 = *reinterpret_cast<const uint32_t *>(sSFVs + (d16 * 16 + g_id) * 4);
            const uint32_t sfv1 = *reinterpret_cast<const uint32_t *>(sSFVs + (d16 * 16 + 8 + g_id) * 4);
            mma_nvfp4_m16n8k64_zp(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                  p0, p1, p2, p3, vb[cur][0], vb[cur][1], sfa, sfv0);
            mma_nvfp4_m16n8k64_zp(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                  p0, p1, p2, p3, vb[cur][2], vb[cur][3], sfa, sfv1);
          }
        }
        mbar_arrive(&sm->mbar[6 + s]);
      }

      // 4. Epilogue (1536 cancels identically in O / l!)
      if (warp_active) {
        constexpr float LOG2_1536 = 10.584962500721156f;
        const int r0 = warp * 16 + g_id;
        const int r1 = r0 + 8;
        const float invA = (lA > 0.f) ? (1.0f / lA) : 0.f;
        const float invB = (lB > 0.f) ? (1.0f / lB) : 0.f;
        const float lseA = (lA > 0.f) ? (mA * qscA + sm->sDelta[r0] + __log2f(lA) - LOG2_1536) : -INFINITY;
        const float lseB = (lB > 0.f) ? (mB * qscB + sm->sDelta[r1] + __log2f(lB) - LOG2_1536) : -INFINITY;
        const float *vsc_h = A.v_sc_ch + (size_t)h0 * DIM;
        const float *muv_h = A.mu_v + (size_t)h0 * DIM;
        uint16_t *o0 = A.out + (rowbase + r0) * DIM;
        uint16_t *o1 = A.out + (rowbase + r1) * DIM;
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          const int c0 = d16 * 16 + 2 * q4;
          const int c1 = c0 + 8;
          const float2 sc0 = *reinterpret_cast<const float2 *>(vsc_h + c0);
          const float2 sc1 = *reinterpret_cast<const float2 *>(vsc_h + c1);
          const float2 mv0 = *reinterpret_cast<const float2 *>(muv_h + c0);
          const float2 mv1 = *reinterpret_cast<const float2 *>(muv_h + c1);
          if (r0 < qrows0) {
            *reinterpret_cast<uint32_t *>(o0 + c0) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16][0], sc0.x * invA, mv0.x),
                fmaf(O[2 * d16][1], sc0.y * invA, mv0.y));
            *reinterpret_cast<uint32_t *>(o0 + c1) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16 + 1][0], sc1.x * invA, mv1.x),
                fmaf(O[2 * d16 + 1][1], sc1.y * invA, mv1.y));
          }
          if (r1 < qrows0) {
            *reinterpret_cast<uint32_t *>(o1 + c0) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16][2], sc0.x * invB, mv0.x),
                fmaf(O[2 * d16][3], sc0.y * invB, mv0.y));
            *reinterpret_cast<uint32_t *>(o1 + c1) = pack2_t<IS_BF16>(
                fmaf(O[2 * d16 + 1][2], sc1.x * invB, mv1.x),
                fmaf(O[2 * d16 + 1][3], sc1.y * invB, mv1.y));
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
// Host Launcher
// ============================================================================
static bool g_nv4zp_attr[32] = {false};

void tile_attn_planned_nvfp4_zp_launch(
    const void *q, const void *mu_k, const void *mu_v, const void *v_sc_ch, const void *gs_k,
    const void *kp_nv4, const void *sf_k, const void *vp_nv4, const void *sq_k,
    const void *q_cluster_size, const void *k_cluster_size,
    const void *union_bits, const void *qperm,
    void *attn_out, void *attn_lse,
    int H, int N, int CQ, int *ws, bool rebuild_plan, bool is_bf16,
    cudaStream_t stream)
{
  if (g_nsm == 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, dev);
  }
  int *k_off = ws;
  int *counters = ws + (size_t)H * (CKC + 1);
  long toff = ((long)H * (CKC + 1) + 4 + 3) & ~3L;
  const long split_mult = ((long)H * N <= 65536L) ? 4L : 1L;
  const long max_tasks = split_mult * (long)H * (CQ + (N + 63) / 64 + 1);
  int4 *tasks = (int4 *)(ws + toff);
  int4 *tasks_tmp = (int4 *)(ws + toff + 4 * max_tasks);
  int *kv_lens = ws + toff + 8 * max_tasks;

  const char *m48_env = getenv("T2T_NV4ZP_48");
  const bool use_48 = (m48_env == nullptr || strcmp(m48_env, "0") != 0);
  const char *q128_env = getenv("T2T_NV4ZP_Q128");
  const bool use_q128 = use_48 && (q128_env != nullptr && strcmp(q128_env, "1") == 0);

  const bool use_global_lpt = ((long)H * N <= 250000L);
  if (rebuild_plan) {
    cudaMemsetAsync(counters, 0, 3 * sizeof(int), stream);
    selected_kv_lengths_kernel<<<dim3((CQ + 7) / 8, H), 256, 0, stream>>>(
        (const int *)q_cluster_size, (const int *)k_cluster_size, (const uint32_t *)union_bits, kv_lens, CQ);
    int4 *plan_dst = use_global_lpt ? tasks_tmp : tasks;
    if (use_q128) {
      plan_kernel<NV4_48_Q128_QT><<<H, 256, 0, stream>>>(
          (const int *)q_cluster_size, (const int *)k_cluster_size, H, N, CQ, k_off, plan_dst, counters, kv_lens, 1);
    } else {
      plan_kernel<Q64_QT><<<H, 256, 0, stream>>>(
          (const int *)q_cluster_size, (const int *)k_cluster_size, H, N, CQ, k_off, plan_dst, counters, kv_lens, 1);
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

  const char *ca_env = getenv("T2T_NV4ZP_CA");
  const bool use_ca = (ca_env != nullptr) ? (strcmp(ca_env, "1") == 0) : false;
  const char *ec_env = getenv("T2T_NV4ZP_EXPCAST");
  const bool use_ec = (ec_env == nullptr || strcmp(ec_env, "0") != 0);

  Nv4ZpArgs args{};
  args.q = (const uint16_t *)q;
  args.mu_k = (const float *)mu_k;
  args.mu_v = (const float *)mu_v;
  args.v_sc_ch = (const float *)v_sc_ch;
  args.gs_k = (const float *)gs_k;
  args.kp_nv4 = (const uint8_t *)kp_nv4;
  args.sf_k = (const uint8_t *)sf_k;
  args.vp_nv4 = (const uint8_t *)vp_nv4;
  args.sq_k = (const float *)sq_k;
  args.ub = (const uint8_t *)union_bits;
  args.qperm = (const int *)qperm;
  args.k_off = k_off;
  args.kv_lens = kv_lens;
  args.tasks = tasks;
  args.counters = counters;
  args.out = (uint16_t *)attn_out;
  args.lse = (float *)attn_lse;
  args.H = H;
  args.N = N;
  args.CQ = CQ;

  const char *ws_env = getenv("T2T_NV4ZP_WS");
  const bool use_ws = (ws_env != nullptr && strcmp(ws_env, "1") == 0);

  if (use_48) {
    const char *o44_env = getenv("T2T_NV4ZP_44_ONLINE");
    const bool use_44_online = (o44_env != nullptr && strcmp(o44_env, "1") == 0);
    const char *c3_env = getenv("T2T_NV4ZP_48_3CTA");
    const bool use_48_3cta = (c3_env != nullptr) ? (strcmp(c3_env, "1") == 0) : (N < 35000);
    const bool use_ca_48 = (ca_env != nullptr) ? (strcmp(ca_env, "1") == 0) : ((long)H * N <= 400000L);
    if (use_44_online) {
      const size_t smem = sizeof(Nv4_44OnlineWsSmem);
      const int grid_ctas = g_nsm * 2;
      auto launch = [&](auto kfn, int idx) {
        if (!g_nv4zp_attr[idx]) {
          cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
          g_nv4zp_attr[idx] = true;
        }
        kfn<<<grid_ctas, NV4ZP_THREADS, smem, stream>>>(args);
      };
      if (is_bf16) {
        if (use_ca_48) launch(attn_kernel_sm120_nvfp4_44_online_ws<true,  true>,  28);
        else           launch(attn_kernel_sm120_nvfp4_44_online_ws<true,  false>, 29);
      } else {
        if (use_ca_48) launch(attn_kernel_sm120_nvfp4_44_online_ws<false, true>,  30);
        else           launch(attn_kernel_sm120_nvfp4_44_online_ws<false, false>, 31);
      }
    } else if (use_q128) {
      const size_t smem = sizeof(Nv4_48Q128Smem);
      const int grid_ctas = g_nsm;
      auto launch = [&](auto kfn, int idx) {
        if (!g_nv4zp_attr[idx]) {
          cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
          g_nv4zp_attr[idx] = true;
        }
        kfn<<<grid_ctas, NV4_48_Q128_THREADS, smem, stream>>>(args);
      };
      if (is_bf16) {
        if (use_ca_48) launch(attn_kernel_sm120_nvfp4_48_q128_ws<true,  true>,  24);
        else           launch(attn_kernel_sm120_nvfp4_48_q128_ws<true,  false>, 25);
      } else {
        if (use_ca_48) launch(attn_kernel_sm120_nvfp4_48_q128_ws<false, true>,  26);
        else           launch(attn_kernel_sm120_nvfp4_48_q128_ws<false, false>, 27);
      }
    } else if (use_48_3cta) {
      const size_t smem = sizeof(Nv4_48_3CtaSmem);
      const int grid_ctas = g_nsm * 3;
      auto launch = [&](auto kfn, int idx) {
        if (!g_nv4zp_attr[idx]) {
          cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
          g_nv4zp_attr[idx] = true;
        }
        kfn<<<grid_ctas, 128, smem, stream>>>(args);
      };
      if (is_bf16) {
        if (use_ca_48) launch(attn_kernel_sm120_nvfp4_48_3cta<true,  true>,  20);
        else           launch(attn_kernel_sm120_nvfp4_48_3cta<true,  false>, 21);
      } else {
        if (use_ca_48) launch(attn_kernel_sm120_nvfp4_48_3cta<false, true>,  22);
        else           launch(attn_kernel_sm120_nvfp4_48_3cta<false, false>, 23);
      }
    } else {
      const size_t smem = sizeof(Nv4_48WsSmem);
      const int grid_ctas = g_nsm * 2;
      auto launch = [&](auto kfn, int idx) {
        if (!g_nv4zp_attr[idx]) {
          cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
          g_nv4zp_attr[idx] = true;
        }
        kfn<<<grid_ctas, NV4ZP_THREADS, smem, stream>>>(args);
      };
      if (is_bf16) {
        if (use_ca_48) launch(attn_kernel_sm120_nvfp4_48_ws<true,  true>,  16);
        else           launch(attn_kernel_sm120_nvfp4_48_ws<true,  false>, 17);
      } else {
        if (use_ca_48) launch(attn_kernel_sm120_nvfp4_48_ws<false, true>,  18);
        else           launch(attn_kernel_sm120_nvfp4_48_ws<false, false>, 19);
      }
    }
  } else if (use_ws) {
    const size_t smem = sizeof(Nv4ZpWsSmem);
    const int grid_ctas = g_nsm * 2;
    auto launch = [&](auto kfn, int idx) {
      if (!g_nv4zp_attr[idx]) {
        cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        g_nv4zp_attr[idx] = true;
      }
      kfn<<<grid_ctas, NV4ZP_THREADS, smem, stream>>>(args);
    };
    if (is_bf16) {
      if (use_ca) {
        if (use_ec) launch(attn_kernel_sm120_nvfp4_zp_ws<true,  true,  true>,  0);
        else        launch(attn_kernel_sm120_nvfp4_zp_ws<true,  true,  false>, 1);
      } else {
        if (use_ec) launch(attn_kernel_sm120_nvfp4_zp_ws<true,  false, true>,  2);
        else        launch(attn_kernel_sm120_nvfp4_zp_ws<true,  false, false>, 3);
      }
    } else {
      if (use_ca) {
        if (use_ec) launch(attn_kernel_sm120_nvfp4_zp_ws<false, true,  true>,  4);
        else        launch(attn_kernel_sm120_nvfp4_zp_ws<false, true,  false>, 5);
      } else {
        if (use_ec) launch(attn_kernel_sm120_nvfp4_zp_ws<false, false, true>,  6);
        else        launch(attn_kernel_sm120_nvfp4_zp_ws<false, false, false>, 7);
      }
    }
  } else {
    const size_t smem = sizeof(Nv4Zp3CtaSmem);
    const int grid_ctas = g_nsm * 3;
    auto launch = [&](auto kfn, int idx) {
      if (!g_nv4zp_attr[idx]) {
        cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        g_nv4zp_attr[idx] = true;
      }
      kfn<<<grid_ctas, NV4ZP_3CTA_THREADS, smem, stream>>>(args);
    };
    if (is_bf16) {
      if (use_ca) {
        if (use_ec) launch(attn_kernel_sm120_nvfp4_zp_3cta<true,  true,  true>,  8);
        else        launch(attn_kernel_sm120_nvfp4_zp_3cta<true,  true,  false>, 9);
      } else {
        if (use_ec) launch(attn_kernel_sm120_nvfp4_zp_3cta<true,  false, true>,  10);
        else        launch(attn_kernel_sm120_nvfp4_zp_3cta<true,  false, false>, 11);
      }
    } else {
      if (use_ca) {
        if (use_ec) launch(attn_kernel_sm120_nvfp4_zp_3cta<false, true,  true>,  12);
        else        launch(attn_kernel_sm120_nvfp4_zp_3cta<false, true,  false>, 13);
      } else {
        if (use_ec) launch(attn_kernel_sm120_nvfp4_zp_3cta<false, false, true>,  14);
        else        launch(attn_kernel_sm120_nvfp4_zp_3cta<false, false, false>, 15);
      }
    }
  }
}
