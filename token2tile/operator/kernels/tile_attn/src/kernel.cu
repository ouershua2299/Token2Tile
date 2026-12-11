// Token2Tile SM120 v1: 9-warp (1 async producer + 4+4 warp ping-pong consumers)
// native BF16 & FP16 cluster-union attention + 2-CTA/SM tail-merge+sink.
// Target: NVIDIA Blackwell SM120 (GB202, 100 KiB SMEM/SM, warp mma.sync.m16n8k16).
//   - attn_kernel_sm120<IS_BF16>: 288 threads (8 consumer warps = 4+4 ping-pong via named barriers 1/2
//     + 1 dedicated cp.async producer warp), QTILE=128, BN=64, NSTAGE=2 split K/V mbarrier ring,
//     Q held in consumer registers (zero permanent sQ SMEM), ~72.6 KiB dynamic SMEM.
//   - tail_mma_sm120_kernel<IS_BF16>: 128 threads (4 warps x 16 rows = 64), 2-stage 41.5 KiB SMEM
//     (2 CTAs/SM), native BF16/FP16 output + fused MAGI-2 learned FP32 attention sink.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define DIM 128
#define CKC 2048
#define QTILE 128
#define BN 64
#define NSTAGE 2
#define NCONS 256
#define NTHREADS 256
#define KBLK (BN * 64)
#define KSTG (BN * 128)
#define FULLM 0xffffffffu
#define MMARGIN (3.0f * 1.4426950408889634f)

// ---- PTX helpers ---------------------------------------------------------
template <bool IS_BF16>
__device__ __forceinline__ uint32_t pack2_t(float lo, float hi);

template <>
__device__ __forceinline__ uint32_t pack2_t<false>(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

template <>
__device__ __forceinline__ uint32_t pack2_t<true>(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

template <bool IS_BF16>
__device__ __forceinline__ float2 unpack2_t(uint32_t v);

template <>
__device__ __forceinline__ float2 unpack2_t<false>(uint32_t v) {
  return __half22float2(*(const half2 *)&v);
}

template <>
__device__ __forceinline__ float2 unpack2_t<true>(uint32_t v) {
  return __bfloat1622float2(*(const __nv_bfloat162 *)&v);
}

template <bool IS_BF16>
__device__ __forceinline__ void mma_m16n8k16_f32_t(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1);

template <>
__device__ __forceinline__ void mma_m16n8k16_f32_t<false>(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <>
__device__ __forceinline__ void mma_m16n8k16_f32_t<true>(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    uint32_t &d0, uint32_t &d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ex2_approx(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void cp16(uint32_t dst, const void *src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(bytes));
}
template <bool USE_CA>
__device__ __forceinline__ void cp16_t(uint32_t dst, const void *src, int bytes);
template <>
__device__ __forceinline__ void cp16_t<false>(uint32_t dst, const void *src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(bytes));
}
template <>
__device__ __forceinline__ void cp16_t<true>(uint32_t dst, const void *src, int bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(bytes));
}
template <bool USE_CA>
__device__ __forceinline__ void cp16_full_t(uint32_t dst, const void *src);
template <>
__device__ __forceinline__ void cp16_full_t<false>(uint32_t dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
template <>
__device__ __forceinline__ void cp16_full_t<true>(uint32_t dst, const void *src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1,
                                            uint32_t &r2, uint32_t &r3,
                                            uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t &r0, uint32_t &r1,
                                                  uint32_t &r2, uint32_t &r3,
                                                  uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

// ---- mbarrier & named barrier helpers ------------------------------------
__device__ __forceinline__ void mbar_inval(uint64_t *b) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(b);
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_init(uint64_t *b, int cnt) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(b);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(cnt));
}
__device__ __forceinline__ void mbar_wait(uint64_t *b, int ph) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(b);
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_W%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_W%=;\n"
      "}\n" :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t *b) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(b);
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void cp_mbar_arrive(uint64_t *b) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(b);
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory");
}

__device__ __forceinline__ void pp_sync(int id) {
  if (id == 1) asm volatile("bar.sync 1, 256;" ::: "memory");
  else asm volatile("bar.sync 2, 256;" ::: "memory");
}
__device__ __forceinline__ void pp_arrive(int id) {
  if (id == 1) asm volatile("bar.arrive 1, 256;" ::: "memory");
  else asm volatile("bar.arrive 2, 256;" ::: "memory");
}
__device__ __forceinline__ void cons_bar() {
  asm volatile("bar.sync 3, 256;" ::: "memory");
}

// 128B swizzle inside a 64-elem-wide block (16-bit elements)
__device__ __forceinline__ int swz64(int r, int cc) {
  return r * 64 + ((cc ^ (r & 7)) << 3);
}
// Bank-conflict-free 128B swizzle for ldmatrix.x4.trans (mat=0: r=0..7, mat=1: r=8..15)
__device__ __forceinline__ int swz64_V(int r, int cc) {
  return r * 64 + ((cc ^ (r & 7) ^ ((r >> 3) & 1)) << 3);
}
// 64B swizzle inside a 32-elem-wide block (16-bit elements)
__device__ __forceinline__ int swz32(int r, int cc) {
  return r * 32 + ((cc ^ ((r >> 1) & 3)) << 3);
}
__device__ __forceinline__ void cp16_ca_full(uint32_t dst, const void *src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void st_global_cs_v4(uint4 *p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// ---- planning kernels (bit-exact LPT, QTILE=128) -------------------------
__device__ __forceinline__ int blk_scan256(int v, int *ws, int &total) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int y = __shfl_up_sync(FULLM, x, d);
    if (lane >= d) x += y;
  }
  cons_bar();
  if (lane == 31) ws[warp] = x;
  cons_bar();
  if (threadIdx.x == 0) {
    int acc = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { int t = ws[i]; ws[i] = acc; acc += t; }
    ws[8] = acc;
  }
  cons_bar();
  total = ws[8];
  return x - v + ws[warp];
}

__device__ __forceinline__ int plan_scan(int v, int *ws, int &total) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int y = __shfl_up_sync(FULLM, x, d);
    if (lane >= d) x += y;
  }
  __syncthreads();
  if (lane == 31) ws[warp] = x;
  __syncthreads();
  if (threadIdx.x == 0) {
    int acc = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { int t = ws[i]; ws[i] = acc; acc += t; }
    ws[8] = acc;
  }
  __syncthreads();
  total = ws[8];
  return x - v + ws[warp];
}

__global__ void selected_kv_lengths_kernel(const int *__restrict__ qsz,
                                           const int *__restrict__ ksz,
                                           const uint32_t *__restrict__ ub,
                                           int *__restrict__ lengths, int CQ) {
  int h = blockIdx.y, c = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (c >= CQ) return;
  int total = 0;
  if (qsz[(size_t)h * CQ + c] > 0) {
    const uint32_t *words = ub + ((size_t)h * CQ + c) * (CKC / 32);
    for (int w = lane; w < CKC / 32; w += 32) {
      uint32_t bits = words[w];
      while (bits) {
        int bit = __ffs(bits) - 1;
        total += ksz[(size_t)h * CKC + w * 32 + bit];
        bits &= bits - 1;
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    total += __shfl_down_sync(FULLM, total, off);
  if (lane == 0) lengths[(size_t)h * CQ + c] = total;
}

#define PLAN_MAXT 2048
#define GLOBAL_SORT_MAXT 16384

// Per-head adaptive coarse-LPT + sibling-QC stable bucket sort directly inside plan_kernel:
//   - Keeps each head's ~30 MB (kp+vp) 100% L2-resident (no cross-head L2 thrashing).
//   - Buckets by -(kvlen >> shift) (~16-32 coarse LPT buckets) to eliminate tail stragglers.
//   - Preserves exact (qc, -qrows) sibling ordering within every bucket so sibling tasks
//     hit 100% L2-warm K/V simultaneously and eliminates global_lpt_sort_kernel launch!
template <int QT>
__global__ __launch_bounds__(256) void plan_kernel(const int *__restrict__ qsz,
                                                   const int *__restrict__ ksz,
                                                   int H, int N, int CQ,
                                                   int *__restrict__ k_off,
                                                   int4 *__restrict__ tasks,
                                                   int *__restrict__ counters,
                                                   const int *__restrict__ kv_lens,
                                                   int split_kv = 1) {
  __shared__ int ws[16];
  __shared__ int sbase;
  __shared__ int sMaxKv[256];
  __shared__ int sHist[32];
  __shared__ int sBOff[32];
  __shared__ uint8_t sBkt[256];
  __shared__ int sNt[256];
  __shared__ int sOutOff[256];
  int h = blockIdx.x;
  int tid = threadIdx.x;

  // 1. Exclusive scan of ksz -> k_off[h, 0..CKC]
  int running = 0;
  for (int base = 0; base < CKC; base += 256) {
    int c = base + tid;
    int v = ksz[(size_t)h * CKC + c];
    int tot;
    int ex = plan_scan(v, ws, tot);
    k_off[(size_t)h * (CKC + 1) + c] = running + ex;
    running += tot;
  }
  if (tid == 0) k_off[(size_t)h * (CKC + 1) + CKC] = running;

  // 2. Find max_kv for head h -> adaptive coarse-LPT bucket shift (1 <= nb <= 32)
  int mymax = 0;
  for (int c = tid; c < CQ; c += 256) {
    if (qsz[(size_t)h * CQ + c] > 0) {
      int kv = kv_lens[(size_t)h * CQ + c];
      if (kv > mymax) mymax = kv;
    }
  }
  sMaxKv[tid] = mymax;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s && sMaxKv[tid + s] > sMaxKv[tid]) sMaxKv[tid] = sMaxKv[tid + s];
    __syncthreads();
  }
  const int max_kv = sMaxKv[0];
  int shift = 8;
  if (max_kv > 0) {
    int msb = 31 - __clz(max_kv);
    if (msb > 12) shift = msb - 4;
  }
  const int nb = (max_kv >> shift) + 1;  // guaranteed 1 <= nb <= 32

  // 3. Histogram total tasks per coarse-LPT bucket (descending kvlen: bucket 0 = longest)
  if (tid < 32) sHist[tid] = 0;
  __syncthreads();
  int ntask = 0;
  for (int base = 0; base < CQ; base += 256) {
    int c = base + tid;
    int v = (c < CQ) ? qsz[(size_t)h * CQ + c] : 0;
    int nt = ((v + QT - 1) / QT) * split_kv;
    if (nt > 0) {
      int kv = kv_lens[(size_t)h * CQ + c];
      int b = (nb - 1) - (kv >> shift);
      if (b < 0) b = 0;
      if (b >= nb) b = nb - 1;
      atomicAdd(&sHist[b], nt);
    }
    int tot;
    plan_scan(nt, ws, tot);
    ntask += tot;
  }
  if (ntask == 0) return;
  if (tid == 0) sbase = atomicAdd(&counters[0], ntask);
  __syncthreads();
  const int gbase = sbase;

  // Prefix-sum sHist[0..nb-1] -> sBOff[0..nb-1] (single warp)
  if (tid < 32) {
    int cnt = (tid < nb) ? sHist[tid] : 0;
    int x = cnt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int y = __shfl_up_sync(FULLM, x, d);
      if (tid >= d) x += y;
    }
    sBOff[tid] = gbase + (x - cnt);
  }
  __syncthreads();

  // 4. Emit tasks directly into tasks[gbase..gbase+ntask) in deterministic
  //    (bucket = -(kvlen >> shift), qc, -qrows, sp) order!
  int qrun = 0;
  for (int base = 0; base < CQ; base += 256) {
    int c = base + tid;
    int v = (c < CQ) ? qsz[(size_t)h * CQ + c] : 0;
    int totq;
    int exq = plan_scan(v, ws, totq);
    int nq = (v + QT - 1) / QT;
    int nt = nq * split_kv;
    int qstart = qrun + exq;
    uint8_t b = 32;
    if (nt > 0) {
      int kv = kv_lens[(size_t)h * CQ + c];
      int bi = (nb - 1) - (kv >> shift);
      if (bi < 0) bi = 0;
      if (bi >= nb) bi = nb - 1;
      b = (uint8_t)bi;
    }
    sBkt[tid] = b;
    sNt[tid] = nt;
    __syncthreads();

    if (tid < nb) {
      int pos = sBOff[tid];
      int lim = (CQ - base < 256) ? (CQ - base) : 256;
      for (int j = 0; j < lim; ++j) {
        if (sBkt[j] == (uint8_t)tid) {
          sOutOff[j] = pos;
          pos += sNt[j];
        }
      }
      sBOff[tid] = pos;
    }
    __syncthreads();

    if (nt > 0) {
      int toff = sOutOff[tid];
      for (int i = 0; i < nq; ++i) {
        int s = qstart + i * QT;
        int rows = v - i * QT;
        if (rows > QT) rows = QT;
        for (int sp = 0; sp < split_kv; ++sp) {
          tasks[toff + i * split_kv + sp] = make_int4((sp << 16) | h, c, s, rows);
        }
      }
    }
    qrun += totq;
    __syncthreads();
  }
}

// Global cross-head LPT task sort (sorts up to 16,384 tasks across ALL heads in 64 KiB SMEM!)
// Uses warp-shuffle bitonic sort for k<=32 and all j<=16 sub-passes (cuts __syncthreads() 78 -> 28).
__global__ __launch_bounds__(512, 1) void global_lpt_sort_kernel(
    const int4 *__restrict__ tasks_in,
    int4 *__restrict__ tasks_out,
    const int *__restrict__ counters,
    const int *__restrict__ kv_lens,
    int CQ) {
  extern __shared__ uint32_t skey[];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int ntask = counters[0];
  if (ntask <= 0) return;
  if (ntask == 1) {
    if (tid == 0) tasks_out[0] = tasks_in[0];
    return;
  }
  if (ntask > GLOBAL_SORT_MAXT) {
    for (int i = tid; i < ntask; i += 512) tasks_out[i] = tasks_in[i];
    return;
  }
  const int P2 = 1 << (32 - __clz(ntask - 1));
  const int warp = tid >> 5;
  // Load & run warp-local k=2,4,8,16,32 bitonic sort in registers (ZERO __syncthreads!)
  for (int base = warp * 32; base < P2; base += 512) {
    const int idx = base + lane;
    uint32_t v = 0u;
    if (idx < ntask) {
      int4 tk = tasks_in[idx];
      const int h_tk = tk.x & 0xFFFF;
      const uint32_t kv = (uint32_t)kv_lens[(size_t)h_tk * CQ + tk.y];
      const uint32_t warps_act = (uint32_t)((tk.w + 15) >> 4);
      uint32_t work = (kv * warps_act + 3u) >> 2;
      if (work > 0x3FFFFu) work = 0x3FFFFu;
      v = (work << 14) | (uint32_t)(16383 - idx);
    }
    const bool dir32 = ((base & 32) == 0);  // descending if (idx & 64)==0 else ascending for k=64 merge
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
      const bool asc = (k == 32) ? !dir32 : ((lane & k) != 0);
#pragma unroll
      for (int j = k >> 1; j > 0; j >>= 1) {
        uint32_t o = __shfl_xor_sync(FULLM, v, j);
        bool keep_max = ((lane & j) == 0) ? !asc : asc;
        v = keep_max ? max(v, o) : min(v, o);
      }
    }
    skey[idx] = v;
  }
  __syncthreads();

  const int halfP2 = P2 >> 1;
  for (int k = 64; k <= P2; k <<= 1) {
    for (int j = k >> 1; j >= 32; j >>= 1) {
      const int jmask = j - 1;
      for (int p = tid; p < halfP2; p += 512) {
        const int i = ((p & ~jmask) << 1) | (p & jmask);
        const int ixj = i | j;
        uint32_t a = skey[i], b = skey[ixj];
        const bool desc = ((i & k) == 0);
        if (desc ? (a < b) : (a > b)) { skey[i] = b; skey[ixj] = a; }
      }
      __syncthreads();
    }
    // Final j = 16, 8, 4, 2, 1 passes inside warp registers (ZERO __syncthreads between them!)
    for (int base = warp * 32; base < P2; base += 512) {
      const int idx = base + lane;
      uint32_t v = skey[idx];
      const bool desc = ((idx & k) == 0);
#pragma unroll
      for (int j = 16; j > 0; j >>= 1) {
        uint32_t o = __shfl_xor_sync(FULLM, v, j);
        bool keep_max = ((lane & j) == 0) ? desc : !desc;
        v = keep_max ? max(v, o) : min(v, o);
      }
      skey[idx] = v;
    }
    __syncthreads();
  }
  for (int i = tid; i < ntask; i += 512) {
    int src = 16383 - (int)(skey[i] & 0x3FFFu);
    tasks_out[i] = tasks_in[src];
  }
}

// ---- SM120 BF16/FP16 QTILE=64, BN=64, 2-CTA/SM (41 KiB SMEM, 0 spills!) ----
// Alternating K/V cp.async double-buffering (16 KiB sK + 16 KiB sV + 9 KiB meta = 41 KiB <= 49 KiB):
//   - 2 independent CTAs/SM (376 persistent CTAs on 188 SMs!) provide automatic inter-CTA
//     TC/SFU/cp.async overlap with ZERO inter-CTA sync!
//   - Dead-warp early-skip (warp*16 >= qrows) eliminates padded Q-row waste!
//   - V[t] loads behind QK^T[t] + Softmax[t]; K[t+1] loads behind Softmax[t] + PV[t]!
#define Q64_QT 64
#define Q64_BN 64
#define Q64_THREADS 128
#define Q64_KBLK (Q64_BN * 64)
#define Q64_KSTG (Q64_BN * 128)

__device__ __forceinline__ int blk_scan128_bf16(int v, int *ws, int &total) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int y = __shfl_up_sync(FULLM, x, d);
    if (lane >= d) x += y;
  }
  __syncthreads();
  if (lane == 31) ws[warp] = x;
  __syncthreads();
  if (threadIdx.x == 0) {
    int acc = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { int t = ws[i]; ws[i] = acc; acc += t; }
    ws[4] = acc;
  }
  __syncthreads();
  total = ws[4];
  return x - v + ws[warp];
}

template <bool IS_BF16, bool USE_CA, bool IS_SPLIT = false>
__global__ __launch_bounds__(Q64_THREADS, 2) void attn_kernel_sm120_q64_2cta(
    const uint16_t *__restrict__ q,
    const uint16_t *__restrict__ kp,
    const uint16_t *__restrict__ vp,
    const uint8_t *__restrict__ ub,
    const int *__restrict__ qperm,
    const int *__restrict__ k_off,
    uint16_t *__restrict__ out,
    float *__restrict__ lse,
    const int4 *__restrict__ tasks,
    int *__restrict__ counters,
    int H, int N, int CQ,
    const int *__restrict__ kv_lens,
    int split_kv = 1,
    float *__restrict__ split_out = nullptr,
    float *__restrict__ split_lse = nullptr) {
  extern __shared__ __align__(1024) char smem_raw[];
  uint16_t *sK = (uint16_t *)smem_raw;                // 16 KiB (aliased as sQ in prologue)
  uint16_t *sV = sK + Q64_KSTG;                       // 16 KiB
  int *sInt = (int *)(sV + Q64_KSTG);
  int *sGidx = sInt;                                  // 2 x 64 ints
  int *sWs = sGidx + 128;                             // 16 ints
  int *sMisc = sWs + 16;                              // 8 ints
  int *sSelStart = sMisc + 8;                         // 1024 ints
  int *sSelCum = sSelStart + 1024;                    // 1025 ints

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;
  const int numTasks = counters[0];
  const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;

  // 128 threads x 8 rows = 64 rows x 16 chunks (16 KiB)
  const int ld_cc = tid & 15;
  const int ld_db = ld_cc >> 3;
  const int ld_c8 = ld_cc & 7;
  const int ld_r0 = tid >> 4;  // 0..7

  // Precompute constant SMEM base addresses (swz64(ld_r0 + u*8, ld_c8) == swz64(ld_r0, ld_c8) + u*512!)
  const uint32_t sK_u32 = (uint32_t)__cvta_generic_to_shared(sK);
  const uint32_t sV_u32 = (uint32_t)__cvta_generic_to_shared(sV);
  const uint32_t dk_base = (uint32_t)__cvta_generic_to_shared(sK + ld_db * Q64_KBLK + swz64(ld_r0, ld_c8));
  const uint32_t dv_base = (uint32_t)__cvta_generic_to_shared(sV + ld_db * Q64_KBLK + swz64(ld_r0, ld_c8));

  // Precompute constant QK^T & PV ldmatrix lane row/col components
  const int k_mat_r = ((mat >> 1) << 3) + r8;
  const int v_mat_r = ((mat & 1) << 3) + r8;
  const int k_cc0 = (mat & 1);
  const int v_cc0 = (mat >> 1);

#if __CUDA_ARCH__ >= 900
  if constexpr (!IS_SPLIT) {
    if (tid == 0) asm volatile("griddepcontrol.launch_dependents;");
  }
#endif

  while (true) {
    __syncthreads();
    if (tid == 0) sMisc[0] = atomicAdd(&counters[1], 1);
    __syncthreads();
    const int ti = sMisc[0];
    if (ti >= numTasks) break;

    const int4 tk = tasks[ti];
    const int sp = IS_SPLIT ? (tk.x >> 16) : 0;
    const int h = IS_SPLIT ? (tk.x & 0xFFFF) : tk.x;
    const int qc = tk.y, qs = tk.z, qrows = tk.w;
    const int kvlen = kv_lens[(size_t)h * CQ + qc];
    const size_t rowbase = (size_t)h * N + qs;
    // Intra-CTA Split-KV for partial Q-clusters (<=32 rows): keeps all 4 warps 100% active!
    const int kv_split = (qrows <= 16) ? 4 : ((qrows <= 32) ? 2 : 1);
    const int q_warp = (kv_split == 1) ? warp : ((kv_split == 2) ? (warp & 1) : 0);
    const int kv_part = (kv_split == 1) ? 0 : ((kv_split == 2) ? (warp >> 1) : warp);
    const bool warp_active = (q_warp * 16 < qrows);

    const int ntiles_all = (kvlen + Q64_BN - 1) / Q64_BN;
    const int t_beg = IS_SPLIT ? ((ntiles_all * sp) / split_kv) : 0;
    const int t_end = IS_SPLIT ? ((ntiles_all * (sp + 1)) / split_kv) : ntiles_all;
    const int ntiles = t_end - t_beg;

    if (kvlen == 0 || ntiles <= 0) {
      if constexpr (IS_SPLIT) {
        const size_t sp_rowbase = (size_t)sp * H * N + rowbase;
        for (int r = tid; r < qrows; r += Q64_THREADS)
          split_lse[sp_rowbase + r] = -INFINITY;
      } else {
        for (int i = tid; i < qrows * 64; i += Q64_THREADS) {
          int r = i >> 6, cidx = i & 63;
          ((uint32_t *)(out + (rowbase + r) * DIM))[cidx] = 0u;
        }
        for (int r = tid; r < qrows; r += Q64_THREADS)
          lse[rowbase + r] = -INFINITY;
      }
      continue;
    }

    // 1. Build merged selected-key runs (128 threads x 16 clusters = 2048)
    {
      const int *koh = k_off + (size_t)h * (CKC + 1);
      const uint8_t *ubr = ub + ((size_t)h * CQ + qc) * (CKC / 8);
      const int c0 = tid * 16;
      const uint16_t bw = *(const uint16_t *)(ubr + tid * 2);
      const int base0 = koh[c0];
      bool pne0 = false;
      if (c0 > 0) {
        int pm1 = koh[c0 - 1];
        pne0 = (((ubr[(c0 - 1) >> 3] >> ((c0 - 1) & 7)) & 1u) != 0u) && (base0 > pm1);
      }
      int cnt = 0, sz = 0;
      {
        int prev = base0;
        bool pne = pne0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          int nx = koh[c0 + j + 1];
          bool cne = (((bw >> j) & 1u) != 0u) && (nx > prev);
          if (cne) {
            if (!pne) cnt++;
            sz += nx - prev;
          }
          pne = cne;
          prev = nx;
        }
      }
      int totc, tots;
      int k = blk_scan128_bf16(cnt, sWs, totc);
      int p = blk_scan128_bf16(sz, sWs, tots);
      {
        int prev = base0;
        bool pne = pne0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          int nx = koh[c0 + j + 1];
          bool cne = (((bw >> j) & 1u) != 0u) && (nx > prev);
          if (cne) {
            if (!pne) {
              sSelStart[k] = prev;
              sSelCum[k] = p;
              k++;
            }
            p += nx - prev;
          }
          pne = cne;
          prev = nx;
        }
      }
      if (tid == 0) {
        sSelCum[totc] = tots;
        sMisc[2] = totc;
      }
    }

    // 2. Stage Q (64 rows = 16 KiB) into sK via cp.async, load into Qf[8][4]
    uint32_t Qf[8][4];
    {
      const int QBLK64 = Q64_QT * 64;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        int r = ld_r0 + u * 8;
        int rr = (r < qrows) ? r : 0;
        int orig = qperm[rowbase + rr];
        const uint16_t *src = q + ((size_t)h * N + orig) * DIM + ld_cc * 8;
        cp16_t<USE_CA>(dk_base + u * 1024u, src, (r < qrows) ? 16 : 0);
      }
      cp_commit();
      cp_wait<0>();
      __syncthreads();

      if (warp_active) {
        const int qrow_w = q_warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
        const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
          const int db = k8 >> 2;
          const int cc = (k8 & 3) * 2 + qcol_off;
          uint32_t addr = sK_u32 + (uint32_t)(db * QBLK64 + swz64(qrow_w, cc)) * 2u;
          ldmatrix_x4(Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], addr);
        }
      }
    }

    const int nsel = sMisc[2];
    int cur = 0;
    if (tid < Q64_BN) {
      const int pn0 = t_beg * Q64_BN + tid;
      while (cur + 2 < nsel && sSelCum[cur + 2] <= pn0) cur += 2;
      if (cur + 1 < nsel && sSelCum[cur + 1] <= pn0) cur++;
      sGidx[tid] = (pn0 < kvlen) ? (sSelStart[cur] + pn0 - sSelCum[cur]) * DIM : -1;
      if (1 < ntiles) {
        int pn = (t_beg + 1) * Q64_BN + tid;
        while (cur + 2 < nsel && sSelCum[cur + 2] <= pn) cur += 2;
        if (cur + 1 < nsel && sSelCum[cur + 1] <= pn) cur++;
        sGidx[Q64_BN + tid] = (pn < kvlen) ? (sSelStart[cur] + pn - sSelCum[cur]) * DIM : -1;
      }
    }
    __syncthreads();  // all warps done reading sQ = sK, and sGidx[0..1] ready!

    // 3. Prologue: issue K[0] (group 0), then V[0] (group 1), wait ONLY for K[0]!
    const uint16_t *kbase = kp + (size_t)h * N * DIM + ld_cc * 8;
    const uint16_t *vbase = vp + (size_t)h * N * DIM + ld_cc * 8;
    if (t_beg + 1 < ntiles_all) {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        int gidx = sGidx[ld_r0 + u * 8];
        cp16_full_t<USE_CA>(dk_base + u * 1024u, kbase + (size_t)gidx);
      }
      cp_commit();
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        int gidx = sGidx[ld_r0 + u * 8];
        cp16_full_t<USE_CA>(dv_base + u * 1024u, vbase + (size_t)gidx);
      }
      cp_commit();
    } else {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        int gidx = sGidx[ld_r0 + u * 8];
        cp16_t<USE_CA>(dk_base + u * 1024u, kbase + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
      }
      cp_commit();
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        int gidx = sGidx[ld_r0 + u * 8];
        cp16_t<USE_CA>(dv_base + u * 1024u, vbase + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
      }
      cp_commit();
    }
    cp_wait<1>();
    __syncthreads();

    float O[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
    }
    float mA = -INFINITY, mB = -INFINITY;
    float lA = 0.f, lB = 0.f;

    // 4. Main KV loop: alternating K/V overlap + 2-step QK/PV prefetch + intra-CTA Split-KV for partial Q-clusters!
#pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      const int s = t & 1;
      const int ns = s ^ 1;

      // 4a. QK^T on sK (overlaps with V[t] cp.async!)
      float S[8][4];
      if (warp_active) {
        if (kv_split == 1) {
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f;
          }
          // Seamless 2-step ldmatrix_x4 prefetch across ALL 32 (k8, n16) steps (saves 20 regs + eliminates k8 bubbles!)
          uint32_t kb0[4], kb1[4];
          ldmatrix_x4(kb0[0], kb0[1], kb0[2], kb0[3],
                      sK_u32 + (uint32_t)swz64(k_mat_r, k_cc0) * 2u);
          ldmatrix_x4(kb1[0], kb1[1], kb1[2], kb1[3],
                      sK_u32 + (uint32_t)swz64(16 + k_mat_r, k_cc0) * 2u);
#pragma unroll
          for (int step = 0; step < 32; ++step) {
            const int k8 = step >> 2;
            const int n16 = step & 3;
            uint32_t kb2[4];
            if (step + 2 < 32) {
              const int sn = step + 2;
              const int kn = sn >> 2;
              const int nn = sn & 3;
              const uint32_t sKdb = sK_u32 + (uint32_t)((kn >> 2) * Q64_KBLK) * 2u;
              const int cc = (kn & 3) * 2 + k_cc0;
              ldmatrix_x4(kb2[0], kb2[1], kb2[2], kb2[3],
                          sKdb + (uint32_t)swz64(nn * 16 + k_mat_r, cc) * 2u);
            }
            mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[0], kb0[1]);
            mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[2], kb0[3]);
            kb0[0] = kb1[0]; kb0[1] = kb1[1]; kb0[2] = kb1[2]; kb0[3] = kb1[3];
            if (step + 2 < 32) {
              kb1[0] = kb2[0]; kb1[1] = kb2[1]; kb1[2] = kb2[2]; kb1[3] = kb2[3];
            }
          }
        } else if (kv_split == 2) {
          // 2-way KV split: 32 cols per warp (n16 = n16_base + 0..1 -> 32 MMAs, HALF compute!)
          const int n16_base = kv_part * 2;
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f;
          }
          uint32_t kb0[4], kb1[4];
          ldmatrix_x4(kb0[0], kb0[1], kb0[2], kb0[3],
                      sK_u32 + (uint32_t)swz64(n16_base * 16 + k_mat_r, k_cc0) * 2u);
          ldmatrix_x4(kb1[0], kb1[1], kb1[2], kb1[3],
                      sK_u32 + (uint32_t)swz64((n16_base + 1) * 16 + k_mat_r, k_cc0) * 2u);
#pragma unroll
          for (int step = 0; step < 16; ++step) {
            const int k8 = step >> 1;
            const int nl = step & 1;
            uint32_t kb2[4];
            if (step + 2 < 16) {
              const int sn = step + 2;
              const int kn = sn >> 1;
              const int nn = n16_base + (sn & 1);
              const uint32_t sKdb = sK_u32 + (uint32_t)((kn >> 2) * Q64_KBLK) * 2u;
              const int cc = (kn & 3) * 2 + k_cc0;
              ldmatrix_x4(kb2[0], kb2[1], kb2[2], kb2[3],
                          sKdb + (uint32_t)swz64(nn * 16 + k_mat_r, cc) * 2u);
            }
            mma_m16n8k16_f32_t<IS_BF16>(S[2 * nl][0], S[2 * nl][1], S[2 * nl][2], S[2 * nl][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[0], kb0[1]);
            mma_m16n8k16_f32_t<IS_BF16>(S[2 * nl + 1][0], S[2 * nl + 1][1], S[2 * nl + 1][2], S[2 * nl + 1][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[2], kb0[3]);
            kb0[0] = kb1[0]; kb0[1] = kb1[1]; kb0[2] = kb1[2]; kb0[3] = kb1[3];
            if (step + 2 < 16) {
              kb1[0] = kb2[0]; kb1[1] = kb2[1]; kb1[2] = kb2[2]; kb1[3] = kb2[3];
            }
          }
        } else {
          // 4-way KV split: 16 cols per warp (n16 = kv_part -> 16 MMAs, 1/4 compute!)
          const int krow = kv_part * 16 + k_mat_r;
          S[0][0] = 0.f; S[0][1] = 0.f; S[0][2] = 0.f; S[0][3] = 0.f;
          S[1][0] = 0.f; S[1][1] = 0.f; S[1][2] = 0.f; S[1][3] = 0.f;
          uint32_t kb0[4], kb1[4];
          ldmatrix_x4(kb0[0], kb0[1], kb0[2], kb0[3],
                      sK_u32 + (uint32_t)swz64(krow, k_cc0) * 2u);
          ldmatrix_x4(kb1[0], kb1[1], kb1[2], kb1[3],
                      sK_u32 + (uint32_t)swz64(krow, 2 + k_cc0) * 2u);
#pragma unroll
          for (int k8 = 0; k8 < 8; ++k8) {
            uint32_t kb2[4];
            if (k8 + 2 < 8) {
              const int kn = k8 + 2;
              const uint32_t sKdb = sK_u32 + (uint32_t)((kn >> 2) * Q64_KBLK) * 2u;
              const int cc = (kn & 3) * 2 + k_cc0;
              ldmatrix_x4(kb2[0], kb2[1], kb2[2], kb2[3],
                          sKdb + (uint32_t)swz64(krow, cc) * 2u);
            }
            mma_m16n8k16_f32_t<IS_BF16>(S[0][0], S[0][1], S[0][2], S[0][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[0], kb0[1]);
            mma_m16n8k16_f32_t<IS_BF16>(S[1][0], S[1][1], S[1][2], S[1][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[2], kb0[3]);
            kb0[0] = kb1[0]; kb0[1] = kb1[1]; kb0[2] = kb1[2]; kb0[3] = kb1[3];
            if (k8 + 2 < 8) {
              kb1[0] = kb2[0]; kb1[1] = kb2[1]; kb1[2] = kb2[2]; kb1[3] = kb2[3];
            }
          }
        }
      }

      // Done reading sK -> immediately start K[t+1] cp.async BEFORE Softmax!
      __syncthreads();
      if (t + 1 < ntiles) {
        const int *gptr = sGidx + ns * Q64_BN + ld_r0;
        if (t_beg + t + 2 < ntiles_all) {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            cp16_full_t<USE_CA>(dk_base + u * 1024u, kbase + (size_t)gptr[u * 8]);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            int gidx = gptr[u * 8];
            cp16_t<USE_CA>(dk_base + u * 1024u, kbase + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
          }
        }
        cp_commit();
      }

      // 4b. Online Softmax (pure registers -> overlaps with V[t] AND K[t+1]!)
      uint32_t Pf[4][4];
      if (warp_active) {
        const int valid_tile = kvlen - (t_beg + t) * Q64_BN;
        if (kv_split == 1) {
          if (valid_tile < Q64_BN) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              int col0 = n * 8 + 2 * q4;
              if (col0 >= valid_tile) { S[n][0] = -INFINITY; S[n][2] = -INFINITY; }
              if (col0 + 1 >= valid_tile) { S[n][1] = -INFINITY; S[n][3] = -INFINITY; }
            }
          }
          float ra = -INFINITY, rb = -INFINITY;
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
            rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
          }
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

          const float tmA = ra * qk_scale;
          const float tmB = rb * qk_scale;
          const float nmA = (tmA > mA) ? (tmA + MMARGIN) : mA;
          const float nmB = (tmB > mB) ? (tmB + MMARGIN) : mB;
          const float cA = (mA == nmA) ? 1.0f : ex2_approx(mA - nmA);
          const float cB = (mB == nmB) ? 1.0f : ex2_approx(mB - nmB);
          if (__any_sync(FULLM, (cA != 1.0f) | (cB != 1.0f))) {
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              O[d][0] *= cA; O[d][1] *= cA;
              O[d][2] *= cB; O[d][3] *= cB;
            }
            lA *= cA;
            lB *= cB;
          }
          mA = nmA;
          mB = nmB;

          float sa = 0.f, sb = 0.f;
#pragma unroll
          for (int k16 = 0; k16 < 4; ++k16) {
            float e0 = ex2_approx(fmaf(S[2 * k16][0], qk_scale, -nmA));
            float e1 = ex2_approx(fmaf(S[2 * k16][1], qk_scale, -nmA));
            float e2 = ex2_approx(fmaf(S[2 * k16][2], qk_scale, -nmB));
            float e3 = ex2_approx(fmaf(S[2 * k16][3], qk_scale, -nmB));
            float e4 = ex2_approx(fmaf(S[2 * k16 + 1][0], qk_scale, -nmA));
            float e5 = ex2_approx(fmaf(S[2 * k16 + 1][1], qk_scale, -nmA));
            float e6 = ex2_approx(fmaf(S[2 * k16 + 1][2], qk_scale, -nmB));
            float e7 = ex2_approx(fmaf(S[2 * k16 + 1][3], qk_scale, -nmB));
            sa += (e0 + e1) + (e4 + e5);
            sb += (e2 + e3) + (e6 + e7);
            Pf[k16][0] = pack2_t<IS_BF16>(e0, e1);
            Pf[k16][1] = pack2_t<IS_BF16>(e2, e3);
            Pf[k16][2] = pack2_t<IS_BF16>(e4, e5);
            Pf[k16][3] = pack2_t<IS_BF16>(e6, e7);
          }
          sa += __shfl_xor_sync(FULLM, sa, 1);
          sb += __shfl_xor_sync(FULLM, sb, 1);
          sa += __shfl_xor_sync(FULLM, sa, 2);
          sb += __shfl_xor_sync(FULLM, sb, 2);
          lA += sa;
          lB += sb;
        } else if (kv_split == 2) {
          const int valid_p = valid_tile - kv_part * 32;
          if (valid_p < 32) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
              int col0 = n * 8 + 2 * q4;
              if (col0 >= valid_p) { S[n][0] = -INFINITY; S[n][2] = -INFINITY; }
              if (col0 + 1 >= valid_p) { S[n][1] = -INFINITY; S[n][3] = -INFINITY; }
            }
          }
          float ra = -INFINITY, rb = -INFINITY;
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
            rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
          }
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

          const float tmA = ra * qk_scale;
          const float tmB = rb * qk_scale;
          const float nmA = (tmA > mA) ? (tmA + MMARGIN) : mA;
          const float nmB = (tmB > mB) ? (tmB + MMARGIN) : mB;
          const float cA = (mA == nmA) ? 1.0f : ex2_approx(mA - nmA);
          const float cB = (mB == nmB) ? 1.0f : ex2_approx(mB - nmB);
          if (__any_sync(FULLM, (cA != 1.0f) | (cB != 1.0f))) {
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              O[d][0] *= cA; O[d][1] *= cA;
              O[d][2] *= cB; O[d][3] *= cB;
            }
            lA *= cA;
            lB *= cB;
          }
          mA = nmA;
          mB = nmB;

          float sa = 0.f, sb = 0.f;
          const bool has_valid = (valid_p > 0);
#pragma unroll
          for (int k16 = 0; k16 < 2; ++k16) {
            float e0 = has_valid ? ex2_approx(fmaf(S[2 * k16][0], qk_scale, -nmA)) : 0.f;
            float e1 = has_valid ? ex2_approx(fmaf(S[2 * k16][1], qk_scale, -nmA)) : 0.f;
            float e2 = has_valid ? ex2_approx(fmaf(S[2 * k16][2], qk_scale, -nmB)) : 0.f;
            float e3 = has_valid ? ex2_approx(fmaf(S[2 * k16][3], qk_scale, -nmB)) : 0.f;
            float e4 = has_valid ? ex2_approx(fmaf(S[2 * k16 + 1][0], qk_scale, -nmA)) : 0.f;
            float e5 = has_valid ? ex2_approx(fmaf(S[2 * k16 + 1][1], qk_scale, -nmA)) : 0.f;
            float e6 = has_valid ? ex2_approx(fmaf(S[2 * k16 + 1][2], qk_scale, -nmB)) : 0.f;
            float e7 = has_valid ? ex2_approx(fmaf(S[2 * k16 + 1][3], qk_scale, -nmB)) : 0.f;
            sa += (e0 + e1) + (e4 + e5);
            sb += (e2 + e3) + (e6 + e7);
            Pf[k16][0] = pack2_t<IS_BF16>(e0, e1);
            Pf[k16][1] = pack2_t<IS_BF16>(e2, e3);
            Pf[k16][2] = pack2_t<IS_BF16>(e4, e5);
            Pf[k16][3] = pack2_t<IS_BF16>(e6, e7);
          }
          sa += __shfl_xor_sync(FULLM, sa, 1);
          sb += __shfl_xor_sync(FULLM, sb, 1);
          sa += __shfl_xor_sync(FULLM, sa, 2);
          sb += __shfl_xor_sync(FULLM, sb, 2);
          lA += sa;
          lB += sb;
        } else {
          const int valid_p = valid_tile - kv_part * 16;
          if (valid_p < 16) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
              int col0 = n * 8 + 2 * q4;
              if (col0 >= valid_p) { S[n][0] = -INFINITY; S[n][2] = -INFINITY; }
              if (col0 + 1 >= valid_p) { S[n][1] = -INFINITY; S[n][3] = -INFINITY; }
            }
          }
          float ra = fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1]));
          float rb = fmaxf(fmaxf(S[0][2], S[0][3]), fmaxf(S[1][2], S[1][3]));
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

          const float tmA = ra * qk_scale;
          const float tmB = rb * qk_scale;
          const float nmA = (tmA > mA) ? (tmA + MMARGIN) : mA;
          const float nmB = (tmB > mB) ? (tmB + MMARGIN) : mB;
          const float cA = (mA == nmA) ? 1.0f : ex2_approx(mA - nmA);
          const float cB = (mB == nmB) ? 1.0f : ex2_approx(mB - nmB);
          if (__any_sync(FULLM, (cA != 1.0f) | (cB != 1.0f))) {
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              O[d][0] *= cA; O[d][1] *= cA;
              O[d][2] *= cB; O[d][3] *= cB;
            }
            lA *= cA;
            lB *= cB;
          }
          mA = nmA;
          mB = nmB;

          const bool has_valid = (valid_p > 0);
          float e0 = has_valid ? ex2_approx(fmaf(S[0][0], qk_scale, -nmA)) : 0.f;
          float e1 = has_valid ? ex2_approx(fmaf(S[0][1], qk_scale, -nmA)) : 0.f;
          float e2 = has_valid ? ex2_approx(fmaf(S[0][2], qk_scale, -nmB)) : 0.f;
          float e3 = has_valid ? ex2_approx(fmaf(S[0][3], qk_scale, -nmB)) : 0.f;
          float e4 = has_valid ? ex2_approx(fmaf(S[1][0], qk_scale, -nmA)) : 0.f;
          float e5 = has_valid ? ex2_approx(fmaf(S[1][1], qk_scale, -nmA)) : 0.f;
          float e6 = has_valid ? ex2_approx(fmaf(S[1][2], qk_scale, -nmB)) : 0.f;
          float e7 = has_valid ? ex2_approx(fmaf(S[1][3], qk_scale, -nmB)) : 0.f;
          float sa = (e0 + e1) + (e4 + e5);
          float sb = (e2 + e3) + (e6 + e7);
          Pf[0][0] = pack2_t<IS_BF16>(e0, e1);
          Pf[0][1] = pack2_t<IS_BF16>(e2, e3);
          Pf[0][2] = pack2_t<IS_BF16>(e4, e5);
          Pf[0][3] = pack2_t<IS_BF16>(e6, e7);
          sa += __shfl_xor_sync(FULLM, sa, 1);
          sb += __shfl_xor_sync(FULLM, sb, 1);
          sa += __shfl_xor_sync(FULLM, sa, 2);
          sb += __shfl_xor_sync(FULLM, sb, 2);
          lA += sa;
          lB += sb;
        }
      }

      // Wait for V[t] (leaving K[t+1] in flight if t+1 < ntiles)
      if (t + 1 < ntiles) {
        cp_wait<1>();
      } else {
        cp_wait<0>();
      }
      __syncthreads();

      // 4c. PV on sV — seamless 2-step ldmatrix prefetch!
      if (warp_active) {
        if (kv_split == 1) {
          uint32_t v0[4], v1[4];
          ldmatrix_x4_trans(v0[0], v0[1], v0[2], v0[3],
                            sV_u32 + (uint32_t)swz64(v_mat_r, v_cc0) * 2u);
          ldmatrix_x4_trans(v1[0], v1[1], v1[2], v1[3],
                            sV_u32 + (uint32_t)swz64(v_mat_r, 2 + v_cc0) * 2u);
#pragma unroll
          for (int step = 0; step < 32; ++step) {
            const int k16 = step >> 3;
            const int d16 = step & 7;
            uint32_t v2[4];
            if (step + 2 < 32) {
              const int sn = step + 2;
              const int kn = sn >> 3;
              const int dn = sn & 7;
              const uint32_t sVdb = sV_u32 + (uint32_t)((dn >> 2) * Q64_KBLK) * 2u;
              const int cc = (dn & 3) * 2 + v_cc0;
              ldmatrix_x4_trans(v2[0], v2[1], v2[2], v2[3],
                                sVdb + (uint32_t)swz64(kn * 16 + v_mat_r, cc) * 2u);
            }
            mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                        Pf[k16][0], Pf[k16][1], Pf[k16][2], Pf[k16][3], v0[0], v0[1]);
            mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                        Pf[k16][0], Pf[k16][1], Pf[k16][2], Pf[k16][3], v0[2], v0[3]);
            v0[0] = v1[0]; v0[1] = v1[1]; v0[2] = v1[2]; v0[3] = v1[3];
            if (step + 2 < 32) {
              v1[0] = v2[0]; v1[1] = v2[1]; v1[2] = v2[2]; v1[3] = v2[3];
            }
          }
        } else if (kv_split == 2) {
          const int k16_base = kv_part * 2;
          uint32_t v0[4], v1[4];
          ldmatrix_x4_trans(v0[0], v0[1], v0[2], v0[3],
                            sV_u32 + (uint32_t)swz64(k16_base * 16 + v_mat_r, v_cc0) * 2u);
          ldmatrix_x4_trans(v1[0], v1[1], v1[2], v1[3],
                            sV_u32 + (uint32_t)swz64(k16_base * 16 + v_mat_r, 2 + v_cc0) * 2u);
#pragma unroll
          for (int step = 0; step < 16; ++step) {
            const int kl = step >> 3;
            const int d16 = step & 7;
            uint32_t v2[4];
            if (step + 2 < 16) {
              const int sn = step + 2;
              const int kn = k16_base + (sn >> 3);
              const int dn = sn & 7;
              const uint32_t sVdb = sV_u32 + (uint32_t)((dn >> 2) * Q64_KBLK) * 2u;
              const int cc = (dn & 3) * 2 + v_cc0;
              ldmatrix_x4_trans(v2[0], v2[1], v2[2], v2[3],
                                sVdb + (uint32_t)swz64(kn * 16 + v_mat_r, cc) * 2u);
            }
            mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                        Pf[kl][0], Pf[kl][1], Pf[kl][2], Pf[kl][3], v0[0], v0[1]);
            mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                        Pf[kl][0], Pf[kl][1], Pf[kl][2], Pf[kl][3], v0[2], v0[3]);
            v0[0] = v1[0]; v0[1] = v1[1]; v0[2] = v1[2]; v0[3] = v1[3];
            if (step + 2 < 16) {
              v1[0] = v2[0]; v1[1] = v2[1]; v1[2] = v2[2]; v1[3] = v2[3];
            }
          }
        } else {
          const int vrow = kv_part * 16 + v_mat_r;
          uint32_t v0[4], v1[4];
          ldmatrix_x4_trans(v0[0], v0[1], v0[2], v0[3],
                            sV_u32 + (uint32_t)swz64(vrow, v_cc0) * 2u);
          ldmatrix_x4_trans(v1[0], v1[1], v1[2], v1[3],
                            sV_u32 + (uint32_t)swz64(vrow, 2 + v_cc0) * 2u);
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            uint32_t v2[4];
            if (d16 + 2 < 8) {
              const int dn = d16 + 2;
              const uint32_t sVdb = sV_u32 + (uint32_t)((dn >> 2) * Q64_KBLK) * 2u;
              const int cc = (dn & 3) * 2 + v_cc0;
              ldmatrix_x4_trans(v2[0], v2[1], v2[2], v2[3],
                                sVdb + (uint32_t)swz64(vrow, cc) * 2u);
            }
            mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                        Pf[0][0], Pf[0][1], Pf[0][2], Pf[0][3], v0[0], v0[1]);
            mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                        Pf[0][0], Pf[0][1], Pf[0][2], Pf[0][3], v0[2], v0[3]);
            v0[0] = v1[0]; v0[1] = v1[1]; v0[2] = v1[2]; v0[3] = v1[3];
            if (d16 + 2 < 8) {
              v1[0] = v2[0]; v1[1] = v2[1]; v1[2] = v2[2]; v1[3] = v2[3];
            }
          }
        }
      }

      // Precompute sGidx[s] for t + 2 BEFORE end-of-tile sync
      if (t + 2 < ntiles && tid < Q64_BN) {
        int pn = (t_beg + t + 2) * Q64_BN + tid;
        while (cur + 2 < nsel && sSelCum[cur + 2] <= pn) cur += 2;
        if (cur + 1 < nsel && sSelCum[cur + 1] <= pn) cur++;
        sGidx[s * Q64_BN + tid] = (pn < kvlen) ? (sSelStart[cur] + pn - sSelCum[cur]) * DIM : -1;
      }
      __syncthreads();

      // Done reading sV -> issue V[t+1] BEFORE waiting on K[t+1] (maximizes HBM latency hiding!)
      if (t + 1 < ntiles) {
        const int *gptr = sGidx + ns * Q64_BN + ld_r0;
        if (t_beg + t + 2 < ntiles_all) {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            cp16_full_t<USE_CA>(dv_base + u * 1024u, vbase + (size_t)gptr[u * 8]);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            int gidx = gptr[u * 8];
            cp16_t<USE_CA>(dv_base + u * 1024u, vbase + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
          }
        }
        cp_commit();
        cp_wait<1>();
        __syncthreads();
      }
    }

    // 4d. Exact FP32 Intra-CTA Split-KV Merge in SMEM (sK + sV = 32 KiB = 8192 floats, ZERO extra SMEM!)
    if (kv_split > 1) {
      float *sO_red = (float *)sK;              // up to 3 * 16 * 128 = 6144 floats (24 KiB)
      float *sML_red = sO_red + 6144;           // up to 3 * 16 * 2   = 96 floats (0.375 KiB)
      if (kv_part > 0 && warp_active) {
        const int slot = (kv_split == 2) ? q_warp : (kv_part - 1);
        float *o_dst = sO_red + slot * (16 * DIM);
        float *ml_dst = sML_red + slot * 32;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          int col = d * 8 + 2 * q4;
          o_dst[g_id * DIM + col] = O[d][0];
          o_dst[g_id * DIM + col + 1] = O[d][1];
          o_dst[(g_id + 8) * DIM + col] = O[d][2];
          o_dst[(g_id + 8) * DIM + col + 1] = O[d][3];
        }
        if (q4 == 0) {
          ml_dst[g_id * 2] = mA;
          ml_dst[g_id * 2 + 1] = lA;
          ml_dst[(g_id + 8) * 2] = mB;
          ml_dst[(g_id + 8) * 2 + 1] = lB;
        }
      }
      __syncthreads();
      if (kv_part == 0 && warp_active) {
        if (kv_split == 2) {
          const float *o_src = sO_red + q_warp * (16 * DIM);
          const float *ml_src = sML_red + q_warp * 32;
          const float mA1 = ml_src[g_id * 2], lA1 = ml_src[g_id * 2 + 1];
          const float mB1 = ml_src[(g_id + 8) * 2], lB1 = ml_src[(g_id + 8) * 2 + 1];
          const float nmA = fmaxf(mA, mA1);
          const float nmB = fmaxf(mB, mB1);
          const float sA0 = (lA > 0.f) ? ex2_approx(mA - nmA) : 0.f;
          const float sA1 = (lA1 > 0.f) ? ex2_approx(mA1 - nmA) : 0.f;
          const float sB0 = (lB > 0.f) ? ex2_approx(mB - nmB) : 0.f;
          const float sB1 = (lB1 > 0.f) ? ex2_approx(mB1 - nmB) : 0.f;
          lA = lA * sA0 + lA1 * sA1;
          lB = lB * sB0 + lB1 * sB1;
          mA = nmA;
          mB = nmB;
#pragma unroll
          for (int d = 0; d < 16; ++d) {
            int col = d * 8 + 2 * q4;
            O[d][0] = O[d][0] * sA0 + o_src[g_id * DIM + col] * sA1;
            O[d][1] = O[d][1] * sA0 + o_src[g_id * DIM + col + 1] * sA1;
            O[d][2] = O[d][2] * sB0 + o_src[(g_id + 8) * DIM + col] * sB1;
            O[d][3] = O[d][3] * sB0 + o_src[(g_id + 8) * DIM + col + 1] * sB1;
          }
        } else {
          float mAs[3], lAs[3], mBs[3], lBs[3];
          float nmA = mA, nmB = mB;
#pragma unroll
          for (int p = 0; p < 3; ++p) {
            const float *ml_src = sML_red + p * 32;
            mAs[p] = ml_src[g_id * 2]; lAs[p] = ml_src[g_id * 2 + 1];
            mBs[p] = ml_src[(g_id + 8) * 2]; lBs[p] = ml_src[(g_id + 8) * 2 + 1];
            nmA = fmaxf(nmA, mAs[p]);
            nmB = fmaxf(nmB, mBs[p]);
          }
          const float sA0 = (lA > 0.f) ? ex2_approx(mA - nmA) : 0.f;
          const float sB0 = (lB > 0.f) ? ex2_approx(mB - nmB) : 0.f;
          float sAp[3], sBp[3];
          lA *= sA0;
          lB *= sB0;
#pragma unroll
          for (int p = 0; p < 3; ++p) {
            sAp[p] = (lAs[p] > 0.f) ? ex2_approx(mAs[p] - nmA) : 0.f;
            sBp[p] = (lBs[p] > 0.f) ? ex2_approx(mBs[p] - nmB) : 0.f;
            lA += lAs[p] * sAp[p];
            lB += lBs[p] * sBp[p];
          }
          mA = nmA;
          mB = nmB;
#pragma unroll
          for (int d = 0; d < 16; ++d) {
            int col = d * 8 + 2 * q4;
            float v0 = O[d][0] * sA0, v1 = O[d][1] * sA0;
            float v2 = O[d][2] * sB0, v3 = O[d][3] * sB0;
#pragma unroll
            for (int p = 0; p < 3; ++p) {
              const float *o_src = sO_red + p * (16 * DIM);
              v0 += o_src[g_id * DIM + col] * sAp[p];
              v1 += o_src[g_id * DIM + col + 1] * sAp[p];
              v2 += o_src[(g_id + 8) * DIM + col] * sBp[p];
              v3 += o_src[(g_id + 8) * DIM + col + 1] * sBp[p];
            }
            O[d][0] = v0; O[d][1] = v1; O[d][2] = v2; O[d][3] = v3;
          }
        }
      }
    }

    // 5. Store normalized output & log2-domain LSE
    if (warp_active && kv_part == 0) {
      const int r0 = q_warp * 16 + g_id;
      const int r1 = r0 + 8;
      const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
      const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
      const float lseA = (lA > 0.f) ? (mA + __log2f(lA)) : -INFINITY;
      const float lseB = (lB > 0.f) ? (mB + __log2f(lB)) : -INFINITY;
      if constexpr (IS_SPLIT) {
        const size_t sp_rowbase = (size_t)sp * H * N + rowbase;
        float *o0 = split_out + (sp_rowbase + r0) * DIM;
        float *o1 = split_out + (sp_rowbase + r1) * DIM;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          int col = d * 8 + 2 * q4;
          if (r0 < qrows) {
            float2 v0 = make_float2(O[d][0] * invA, O[d][1] * invA);
            *(float2 *)(o0 + col) = v0;
          }
          if (r1 < qrows) {
            float2 v1 = make_float2(O[d][2] * invB, O[d][3] * invB);
            *(float2 *)(o1 + col) = v1;
          }
        }
        if (q4 == 0) {
          if (r0 < qrows) split_lse[sp_rowbase + r0] = lseA;
          if (r1 < qrows) split_lse[sp_rowbase + r1] = lseB;
        }
      } else {
        uint16_t *o0 = out + (rowbase + r0) * DIM;
        uint16_t *o1 = out + (rowbase + r1) * DIM;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          int col = d * 8 + 2 * q4;
          if (r0 < qrows) *(uint32_t *)(o0 + col) = pack2_t<IS_BF16>(O[d][0] * invA, O[d][1] * invA);
          if (r1 < qrows) *(uint32_t *)(o1 + col) = pack2_t<IS_BF16>(O[d][2] * invB, O[d][3] * invB);
        }
        if (q4 == 0) {
          if (r0 < qrows) lse[rowbase + r0] = lseA;
          if (r1 < qrows) lse[rowbase + r1] = lseB;
        }
      }
    }
  }
}

// Deterministic FP32 LSE merge across Split-KV partials (1 warp/row, 4 dims/lane -> 128 dims!)
template <bool IS_BF16>
__global__ __launch_bounds__(128, 4) void splitkv_merge_kernel(
    const float *__restrict__ split_out,
    const float *__restrict__ split_lse,
    uint16_t *__restrict__ out,
    float *__restrict__ lse,
    int H, int N, int split_kv) {
  const int h = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= N) return;
  const size_t base = (size_t)h * N + row;
  const size_t stride = (size_t)H * N;

  float ls[4];
  float mx = -INFINITY;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    if (s < split_kv) {
      ls[s] = split_lse[(size_t)s * stride + base];
      mx = fmaxf(mx, ls[s]);
    } else {
      ls[s] = -INFINITY;
    }
  }
  float w[4];
  float sumw = 0.f;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    w[s] = (s < split_kv && ls[s] > -1e30f) ? exp2f(ls[s] - mx) : 0.f;
    sumw += w[s];
  }
  const float invw = (sumw > 0.f) ? (1.f / sumw) : 0.f;
  if (lane == 0) {
    lse[base] = (sumw > 0.f) ? (mx + __log2f(sumw)) : -INFINITY;
  }
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    if (s < split_kv && w[s] > 0.f) {
      const float ws = w[s] * invw;
      const float4 v = *(const float4 *)(split_out + ((size_t)s * stride + base) * DIM + lane * 4);
      a0 = fmaf(ws, v.x, a0);
      a1 = fmaf(ws, v.y, a1);
      a2 = fmaf(ws, v.z, a2);
      a3 = fmaf(ws, v.w, a3);
    }
  }
  uint2 pk;
  pk.x = pack2_t<IS_BF16>(a0, a1);
  pk.y = pack2_t<IS_BF16>(a2, a3);
  *(uint2 *)(out + base * DIM + lane * 4) = pk;
}

// ---- SM120 BF16/FP16 QTILE=128, BN=64, 8-warp 1-CTA/SM, DOUBLE-BUFFERED sK[2]+sV[2] ----
// - Cuts K+V L2->SM traffic by -42% (9.57 GB -> 5.55 GB on 540p!)
// - Cuts CTA barriers from 4/tile -> 1/tile (6.9x fewer barriers per SM!)
// - Full double-buffered sK[2]+sV[2] (72.6 KiB SMEM <= 100 KiB): K[t+1]+V[t+1] overlap ALL of QK+Softmax+PV!
// - Intra-CTA Split-KV for qrows<=64 (2-way for 33..64, 4-way for 1..32 -> 0 dead warps for 17..64!)
// - Seamless 2-step ldmatrix_x4 (QK) + ldmatrix_x4_trans (PV) + ex2_approx + Blackwell PDL!
template <bool IS_BF16, bool USE_CA>
__global__ __launch_bounds__(NTHREADS, 1) void attn_kernel_sm120_q128_8w_db(
    const uint16_t *__restrict__ q,
    const uint16_t *__restrict__ kp,
    const uint16_t *__restrict__ vp,
    const uint8_t *__restrict__ ub,
    const int *__restrict__ qperm,
    const int *__restrict__ k_off,
    uint16_t *__restrict__ out,
    float *__restrict__ lse,
    const int4 *__restrict__ tasks,
    int *__restrict__ counters,
    int H, int N, int CQ,
    const int *__restrict__ kv_lens) {
  extern __shared__ __align__(1024) char smem_raw[];
  uint16_t *sK = (uint16_t *)smem_raw;               // 2 x 16 KiB = 32 KiB (aliased as sQ in prologue)
  uint16_t *sV = sK + 2 * Q64_KSTG;                  // 2 x 16 KiB = 32 KiB
  int *sInt = (int *)(sV + 2 * Q64_KSTG);
  int *sGidx = sInt;                                 // 2 x 64 ints
  int *sWs = sGidx + 128;                            // 16 ints
  int *sMisc = sWs + 16;                             // 8 ints
  int *sSelStart = sMisc + 8;                        // 1024 ints
  int *sSelCum = sSelStart + 1024;                   // 1025 ints

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;
  const int numTasks = counters[0];
  const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;

  const int ld_cc = tid & 15;
  const int ld_db = ld_cc >> 3;
  const int ld_c8 = ld_cc & 7;
  const int ld_r0 = tid >> 4;  // 0..15

  const uint32_t sK0_u32 = (uint32_t)__cvta_generic_to_shared(sK);
  const uint32_t sK1_u32 = (uint32_t)__cvta_generic_to_shared(sK + Q64_KSTG);
  const uint32_t sV0_u32 = (uint32_t)__cvta_generic_to_shared(sV);
  const uint32_t sV1_u32 = (uint32_t)__cvta_generic_to_shared(sV + Q64_KSTG);
  const uint32_t sQ_base_u32 =
      (uint32_t)__cvta_generic_to_shared(sK + ld_db * (QTILE * 64) + swz64(ld_r0, ld_c8));
  const uint32_t kv_ld_off =
      (uint32_t)(ld_db * Q64_KBLK + swz64(ld_r0, ld_c8)) * 2u;

  const int k_mat_r = ((mat >> 1) << 3) + r8;
  const int v_mat_r = ((mat & 1) << 3) + r8;
  const int k_cc0 = (mat & 1);
  const int v_cc0 = (mat >> 1);

#if __CUDA_ARCH__ >= 900
  if (tid == 0) asm volatile("griddepcontrol.launch_dependents;");
#endif

  while (true) {
    __syncthreads();
    if (tid == 0) sMisc[0] = atomicAdd(&counters[1], 1);
    __syncthreads();
    const int ti = sMisc[0];
    if (ti >= numTasks) break;

    const int4 tk = tasks[ti];
    const int h = tk.x, qc = tk.y, qs = tk.z, qrows = tk.w;
    const int kvlen = kv_lens[(size_t)h * CQ + qc];
    const size_t rowbase = (size_t)h * N + qs;
    // Intra-CTA Split-KV for partial Q-clusters (<=64 rows): keeps all 8 warps active!
    const int kv_split = (qrows <= 32) ? 4 : ((qrows <= 64) ? 2 : 1);
    const int q_warp = (kv_split == 1) ? warp : ((kv_split == 2) ? (warp & 3) : (warp & 1));
    const int kv_part = (kv_split == 1) ? 0 : ((kv_split == 2) ? (warp >> 2) : (warp >> 1));
    const bool warp_active = (q_warp * 16 < qrows);

    if (kvlen == 0) {
      for (int i = tid; i < qrows * 16; i += NTHREADS) {
        int r = i >> 4, c = i & 15;
        ((uint4 *)(out + (rowbase + r) * DIM))[c] = make_uint4(0u, 0u, 0u, 0u);
      }
      if (tid < qrows) lse[rowbase + tid] = -INFINITY;
      continue;
    }

    // 1. Build merged selected-key runs (256 threads x 8 clusters = 2048)
    {
      const int *koh = k_off + (size_t)h * (CKC + 1);
      const uint8_t *ubr = ub + ((size_t)h * CQ + qc) * (CKC / 8);
      const int c0 = tid * 8;
      const uint8_t bw = ubr[tid];
      const int base0 = koh[c0];
      bool pne0 = false;
      if (c0 > 0) {
        int pm1 = koh[c0 - 1];
        pne0 = (((ubr[(c0 - 1) >> 3] >> ((c0 - 1) & 7)) & 1u) != 0u) && (base0 > pm1);
      }
      int cnt = 0, sz = 0;
      {
        int prev = base0;
        bool pne = pne0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int nx = koh[c0 + j + 1];
          bool cne = (((bw >> j) & 1u) != 0u) && (nx > prev);
          if (cne) {
            if (!pne) cnt++;
            sz += nx - prev;
          }
          pne = cne;
          prev = nx;
        }
      }
      int totc, tots;
      int k = blk_scan256(cnt, sWs, totc);
      int p = blk_scan256(sz, sWs, tots);
      {
        int prev = base0;
        bool pne = pne0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int nx = koh[c0 + j + 1];
          bool cne = (((bw >> j) & 1u) != 0u) && (nx > prev);
          if (cne) {
            if (!pne) {
              sSelStart[k] = prev;
              sSelCum[k] = p;
              k++;
            }
            p += nx - prev;
          }
          pne = cne;
          prev = nx;
        }
      }
      if (tid == 0) {
        sSelCum[totc] = tots;
        sMisc[2] = totc;
      }
    }

    // 2. Stage Q (128 rows = 32 KiB) into sK[0..1] via cp.async, load into Qf[8][4]
    uint32_t Qf[8][4];
    {
      const int QBLK128 = QTILE * 64;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        int r = ld_r0 + u * 16;
        int rr = (r < qrows) ? r : 0;
        int orig = qperm[rowbase + rr];
        const uint16_t *src = q + ((size_t)h * N + orig) * DIM + ld_cc * 8;
        cp16_t<USE_CA>(sQ_base_u32 + u * 2048u, src, (r < qrows) ? 16 : 0);
      }
      cp_commit();
      cp_wait<0>();
      __syncthreads();

      if (warp_active) {
        const int qrow_w = q_warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
        const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
          const int db = k8 >> 2;
          const int cc = (k8 & 3) * 2 + qcol_off;
          uint32_t addr = sK0_u32 + (uint32_t)(db * QBLK128 + swz64(qrow_w, cc)) * 2u;
          ldmatrix_x4(Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], addr);
        }
      }
    }

    const int ntiles = (kvlen + Q64_BN - 1) / Q64_BN;
    const int nsel = sMisc[2];
    int cur = 0;
    if (tid < Q64_BN) {
      const int pn0 = tid;
      while (cur + 2 < nsel && sSelCum[cur + 2] <= pn0) cur += 2;
      if (cur + 1 < nsel && sSelCum[cur + 1] <= pn0) cur++;
      sGidx[tid] = (pn0 < kvlen) ? (sSelStart[cur] + pn0 - sSelCum[cur]) * DIM : -1;
      if (1 < ntiles) {
        int pn = Q64_BN + tid;
        while (cur + 2 < nsel && sSelCum[cur + 2] <= pn) cur += 2;
        if (cur + 1 < nsel && sSelCum[cur + 1] <= pn) cur++;
        sGidx[Q64_BN + tid] = (pn < kvlen) ? (sSelStart[cur] + pn - sSelCum[cur]) * DIM : -1;
      }
    }
    __syncthreads();  // all warps done reading sQ = sK[0..1], and sGidx[0..1] ready!

    // 3. Prologue: issue K[0] + V[0] into stage 0 (8 cp.async/thread total!)
    const uint16_t *kbase = kp + (size_t)h * N * DIM + ld_cc * 8;
    const uint16_t *vbase = vp + (size_t)h * N * DIM + ld_cc * 8;
    {
      const uint32_t dk0 = sK0_u32 + kv_ld_off;
      const uint32_t dv0 = sV0_u32 + kv_ld_off;
      if (1 < ntiles) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int gidx = sGidx[ld_r0 + u * 16];
          cp16_full_t<USE_CA>(dk0 + u * 2048u, kbase + (size_t)gidx);
          cp16_full_t<USE_CA>(dv0 + u * 2048u, vbase + (size_t)gidx);
        }
      } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int gidx = sGidx[ld_r0 + u * 16];
          cp16_t<USE_CA>(dk0 + u * 2048u, kbase + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
          cp16_t<USE_CA>(dv0 + u * 2048u, vbase + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
        }
      }
      cp_commit();
      cp_wait<0>();
      __syncthreads();
    }

    float O[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
    }
    float mA = -INFINITY, mB = -INFINITY;
    float lA = 0.f, lB = 0.f;

    // 4. Main KV loop: ONLY 1 __syncthreads() per tile! K[t+1]+V[t+1] overlap ALL of QK+Softmax+PV!
#pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      const int s = t & 1;
      const int ns = s ^ 1;
      const uint32_t sKs_u32 = s ? sK1_u32 : sK0_u32;
      const uint32_t sVs_u32 = s ? sV1_u32 : sV0_u32;

      // Issue K[t+1] AND V[t+1] into opposite stage BEFORE QK^T + Softmax + PV!
      if (t + 1 < ntiles) {
        const uint32_t dkn = (ns ? sK1_u32 : sK0_u32) + kv_ld_off;
        const uint32_t dvn = (ns ? sV1_u32 : sV0_u32) + kv_ld_off;
        const int *gptr = sGidx + ns * Q64_BN + ld_r0;
        if (t + 2 < ntiles) {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int gidx = gptr[u * 16];
            cp16_full_t<USE_CA>(dkn + u * 2048u, kbase + (size_t)gidx);
            cp16_full_t<USE_CA>(dvn + u * 2048u, vbase + (size_t)gidx);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int gidx = gptr[u * 16];
            cp16_t<USE_CA>(dkn + u * 2048u, kbase + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
            cp16_t<USE_CA>(dvn + u * 2048u, vbase + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
          }
        }
        cp_commit();
      }

      // 4a. QK^T on sK[s] with 2-step ldmatrix_x4 prefetch
      float S[8][4];
      if (warp_active) {
        if (kv_split == 1) {
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f;
          }
          uint32_t kb0[4], kb1[4];
          ldmatrix_x4(kb0[0], kb0[1], kb0[2], kb0[3],
                      sKs_u32 + (uint32_t)swz64(k_mat_r, k_cc0) * 2u);
          ldmatrix_x4(kb1[0], kb1[1], kb1[2], kb1[3],
                      sKs_u32 + (uint32_t)swz64(16 + k_mat_r, k_cc0) * 2u);
#pragma unroll
          for (int step = 0; step < 32; ++step) {
            const int k8 = step >> 2;
            const int n16 = step & 3;
            uint32_t kb2[4];
            if (step + 2 < 32) {
              const int sn = step + 2;
              const int kn = sn >> 2;
              const int nn = sn & 3;
              const uint32_t sKdb = sKs_u32 + (uint32_t)((kn >> 2) * Q64_KBLK) * 2u;
              const int cc = (kn & 3) * 2 + k_cc0;
              ldmatrix_x4(kb2[0], kb2[1], kb2[2], kb2[3],
                          sKdb + (uint32_t)swz64(nn * 16 + k_mat_r, cc) * 2u);
            }
            mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[0], kb0[1]);
            mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[2], kb0[3]);
            kb0[0] = kb1[0]; kb0[1] = kb1[1]; kb0[2] = kb1[2]; kb0[3] = kb1[3];
            if (step + 2 < 32) {
              kb1[0] = kb2[0]; kb1[1] = kb2[1]; kb1[2] = kb2[2]; kb1[3] = kb2[3];
            }
          }
        } else if (kv_split == 2) {
          const int n16_base = kv_part * 2;
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f;
          }
          uint32_t kb0[4], kb1[4];
          ldmatrix_x4(kb0[0], kb0[1], kb0[2], kb0[3],
                      sKs_u32 + (uint32_t)swz64(n16_base * 16 + k_mat_r, k_cc0) * 2u);
          ldmatrix_x4(kb1[0], kb1[1], kb1[2], kb1[3],
                      sKs_u32 + (uint32_t)swz64((n16_base + 1) * 16 + k_mat_r, k_cc0) * 2u);
#pragma unroll
          for (int step = 0; step < 16; ++step) {
            const int k8 = step >> 1;
            const int nl = step & 1;
            uint32_t kb2[4];
            if (step + 2 < 16) {
              const int sn = step + 2;
              const int kn = sn >> 1;
              const int nn = n16_base + (sn & 1);
              const uint32_t sKdb = sKs_u32 + (uint32_t)((kn >> 2) * Q64_KBLK) * 2u;
              const int cc = (kn & 3) * 2 + k_cc0;
              ldmatrix_x4(kb2[0], kb2[1], kb2[2], kb2[3],
                          sKdb + (uint32_t)swz64(nn * 16 + k_mat_r, cc) * 2u);
            }
            mma_m16n8k16_f32_t<IS_BF16>(S[2 * nl][0], S[2 * nl][1], S[2 * nl][2], S[2 * nl][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[0], kb0[1]);
            mma_m16n8k16_f32_t<IS_BF16>(S[2 * nl + 1][0], S[2 * nl + 1][1], S[2 * nl + 1][2], S[2 * nl + 1][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[2], kb0[3]);
            kb0[0] = kb1[0]; kb0[1] = kb1[1]; kb0[2] = kb1[2]; kb0[3] = kb1[3];
            if (step + 2 < 16) {
              kb1[0] = kb2[0]; kb1[1] = kb2[1]; kb1[2] = kb2[2]; kb1[3] = kb2[3];
            }
          }
        } else {
          const int krow = kv_part * 16 + k_mat_r;
          S[0][0] = 0.f; S[0][1] = 0.f; S[0][2] = 0.f; S[0][3] = 0.f;
          S[1][0] = 0.f; S[1][1] = 0.f; S[1][2] = 0.f; S[1][3] = 0.f;
          uint32_t kb0[4], kb1[4];
          ldmatrix_x4(kb0[0], kb0[1], kb0[2], kb0[3],
                      sKs_u32 + (uint32_t)swz64(krow, k_cc0) * 2u);
          ldmatrix_x4(kb1[0], kb1[1], kb1[2], kb1[3],
                      sKs_u32 + (uint32_t)swz64(krow, 2 + k_cc0) * 2u);
#pragma unroll
          for (int k8 = 0; k8 < 8; ++k8) {
            uint32_t kb2[4];
            if (k8 + 2 < 8) {
              const int kn = k8 + 2;
              const uint32_t sKdb = sKs_u32 + (uint32_t)((kn >> 2) * Q64_KBLK) * 2u;
              const int cc = (kn & 3) * 2 + k_cc0;
              ldmatrix_x4(kb2[0], kb2[1], kb2[2], kb2[3],
                          sKdb + (uint32_t)swz64(krow, cc) * 2u);
            }
            mma_m16n8k16_f32_t<IS_BF16>(S[0][0], S[0][1], S[0][2], S[0][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[0], kb0[1]);
            mma_m16n8k16_f32_t<IS_BF16>(S[1][0], S[1][1], S[1][2], S[1][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[2], kb0[3]);
            kb0[0] = kb1[0]; kb0[1] = kb1[1]; kb0[2] = kb1[2]; kb0[3] = kb1[3];
            if (k8 + 2 < 8) {
              kb1[0] = kb2[0]; kb1[1] = kb2[1]; kb1[2] = kb2[2]; kb1[3] = kb2[3];
            }
          }
        }
      }

      // 4b. Online Softmax
      uint32_t Pf[4][4];
      if (warp_active) {
        const int valid_tile = kvlen - t * Q64_BN;
        if (kv_split == 1) {
          if (valid_tile < Q64_BN) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              int col0 = n * 8 + 2 * q4;
              if (col0 >= valid_tile) { S[n][0] = -INFINITY; S[n][2] = -INFINITY; }
              if (col0 + 1 >= valid_tile) { S[n][1] = -INFINITY; S[n][3] = -INFINITY; }
            }
          }
          float ra = -INFINITY, rb = -INFINITY;
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
            rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
          }
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

          const float tmA = ra * qk_scale;
          const float tmB = rb * qk_scale;
          const float nmA = (tmA > mA) ? (tmA + MMARGIN) : mA;
          const float nmB = (tmB > mB) ? (tmB + MMARGIN) : mB;
          const float cA = (mA == nmA) ? 1.0f : ex2_approx(mA - nmA);
          const float cB = (mB == nmB) ? 1.0f : ex2_approx(mB - nmB);
          if (__any_sync(FULLM, (cA != 1.0f) | (cB != 1.0f))) {
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              O[d][0] *= cA; O[d][1] *= cA;
              O[d][2] *= cB; O[d][3] *= cB;
            }
            lA *= cA;
            lB *= cB;
          }
          mA = nmA;
          mB = nmB;

          float sa = 0.f, sb = 0.f;
#pragma unroll
          for (int k16 = 0; k16 < 4; ++k16) {
            const int n0 = 2 * k16, n1 = 2 * k16 + 1;
            float e0 = ex2_approx(fmaf(S[n0][0], qk_scale, -nmA));
            float e1 = ex2_approx(fmaf(S[n0][1], qk_scale, -nmA));
            float e2 = ex2_approx(fmaf(S[n0][2], qk_scale, -nmB));
            float e3 = ex2_approx(fmaf(S[n0][3], qk_scale, -nmB));
            float e4 = ex2_approx(fmaf(S[n1][0], qk_scale, -nmA));
            float e5 = ex2_approx(fmaf(S[n1][1], qk_scale, -nmA));
            float e6 = ex2_approx(fmaf(S[n1][2], qk_scale, -nmB));
            float e7 = ex2_approx(fmaf(S[n1][3], qk_scale, -nmB));
            sa += (e0 + e1) + (e4 + e5);
            sb += (e2 + e3) + (e6 + e7);
            Pf[k16][0] = pack2_t<IS_BF16>(e0, e1);
            Pf[k16][1] = pack2_t<IS_BF16>(e2, e3);
            Pf[k16][2] = pack2_t<IS_BF16>(e4, e5);
            Pf[k16][3] = pack2_t<IS_BF16>(e6, e7);
          }
          sa += __shfl_xor_sync(FULLM, sa, 1);
          sb += __shfl_xor_sync(FULLM, sb, 1);
          sa += __shfl_xor_sync(FULLM, sa, 2);
          sb += __shfl_xor_sync(FULLM, sb, 2);
          lA += sa;
          lB += sb;
        } else if (kv_split == 2) {
          const int col_base = kv_part * 32;
          const int valid_p = valid_tile - col_base;
          if (valid_p < 32) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
              int col0 = n * 8 + 2 * q4;
              if (col0 >= valid_p) { S[n][0] = -INFINITY; S[n][2] = -INFINITY; }
              if (col0 + 1 >= valid_p) { S[n][1] = -INFINITY; S[n][3] = -INFINITY; }
            }
          }
          float ra = -INFINITY, rb = -INFINITY;
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
            rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
          }
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

          const float tmA = ra * qk_scale;
          const float tmB = rb * qk_scale;
          const float nmA = (tmA > mA) ? (tmA + MMARGIN) : mA;
          const float nmB = (tmB > mB) ? (tmB + MMARGIN) : mB;
          const float cA = (mA == nmA) ? 1.0f : ex2_approx(mA - nmA);
          const float cB = (mB == nmB) ? 1.0f : ex2_approx(mB - nmB);
          if (__any_sync(FULLM, (cA != 1.0f) | (cB != 1.0f))) {
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              O[d][0] *= cA; O[d][1] *= cA;
              O[d][2] *= cB; O[d][3] *= cB;
            }
            lA *= cA;
            lB *= cB;
          }
          mA = nmA;
          mB = nmB;

          const bool has_valid = (valid_p > 0);
          float sa = 0.f, sb = 0.f;
#pragma unroll
          for (int k16 = 0; k16 < 2; ++k16) {
            const int n0 = 2 * k16, n1 = 2 * k16 + 1;
            float e0 = has_valid ? ex2_approx(fmaf(S[n0][0], qk_scale, -nmA)) : 0.f;
            float e1 = has_valid ? ex2_approx(fmaf(S[n0][1], qk_scale, -nmA)) : 0.f;
            float e2 = has_valid ? ex2_approx(fmaf(S[n0][2], qk_scale, -nmB)) : 0.f;
            float e3 = has_valid ? ex2_approx(fmaf(S[n0][3], qk_scale, -nmB)) : 0.f;
            float e4 = has_valid ? ex2_approx(fmaf(S[n1][0], qk_scale, -nmA)) : 0.f;
            float e5 = has_valid ? ex2_approx(fmaf(S[n1][1], qk_scale, -nmA)) : 0.f;
            float e6 = has_valid ? ex2_approx(fmaf(S[n1][2], qk_scale, -nmB)) : 0.f;
            float e7 = has_valid ? ex2_approx(fmaf(S[n1][3], qk_scale, -nmB)) : 0.f;
            sa += (e0 + e1) + (e4 + e5);
            sb += (e2 + e3) + (e6 + e7);
            Pf[k16][0] = pack2_t<IS_BF16>(e0, e1);
            Pf[k16][1] = pack2_t<IS_BF16>(e2, e3);
            Pf[k16][2] = pack2_t<IS_BF16>(e4, e5);
            Pf[k16][3] = pack2_t<IS_BF16>(e6, e7);
          }
          sa += __shfl_xor_sync(FULLM, sa, 1);
          sb += __shfl_xor_sync(FULLM, sb, 1);
          sa += __shfl_xor_sync(FULLM, sa, 2);
          sb += __shfl_xor_sync(FULLM, sb, 2);
          lA += sa;
          lB += sb;
        } else {
          const int col_base = kv_part * 16;
          const int valid_p = valid_tile - col_base;
          if (valid_p < 16) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
              int col0 = n * 8 + 2 * q4;
              if (col0 >= valid_p) { S[n][0] = -INFINITY; S[n][2] = -INFINITY; }
              if (col0 + 1 >= valid_p) { S[n][1] = -INFINITY; S[n][3] = -INFINITY; }
            }
          }
          float ra = fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1]));
          float rb = fmaxf(fmaxf(S[0][2], S[0][3]), fmaxf(S[1][2], S[1][3]));
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
          ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
          rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

          const float tmA = ra * qk_scale;
          const float tmB = rb * qk_scale;
          const float nmA = (tmA > mA) ? (tmA + MMARGIN) : mA;
          const float nmB = (tmB > mB) ? (tmB + MMARGIN) : mB;
          const float cA = (mA == nmA) ? 1.0f : ex2_approx(mA - nmA);
          const float cB = (mB == nmB) ? 1.0f : ex2_approx(mB - nmB);
          if (__any_sync(FULLM, (cA != 1.0f) | (cB != 1.0f))) {
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              O[d][0] *= cA; O[d][1] *= cA;
              O[d][2] *= cB; O[d][3] *= cB;
            }
            lA *= cA;
            lB *= cB;
          }
          mA = nmA;
          mB = nmB;

          const bool has_valid = (valid_p > 0);
          float e0 = has_valid ? ex2_approx(fmaf(S[0][0], qk_scale, -nmA)) : 0.f;
          float e1 = has_valid ? ex2_approx(fmaf(S[0][1], qk_scale, -nmA)) : 0.f;
          float e2 = has_valid ? ex2_approx(fmaf(S[0][2], qk_scale, -nmB)) : 0.f;
          float e3 = has_valid ? ex2_approx(fmaf(S[0][3], qk_scale, -nmB)) : 0.f;
          float e4 = has_valid ? ex2_approx(fmaf(S[1][0], qk_scale, -nmA)) : 0.f;
          float e5 = has_valid ? ex2_approx(fmaf(S[1][1], qk_scale, -nmA)) : 0.f;
          float e6 = has_valid ? ex2_approx(fmaf(S[1][2], qk_scale, -nmB)) : 0.f;
          float e7 = has_valid ? ex2_approx(fmaf(S[1][3], qk_scale, -nmB)) : 0.f;
          float sa = (e0 + e1) + (e4 + e5);
          float sb = (e2 + e3) + (e6 + e7);
          Pf[0][0] = pack2_t<IS_BF16>(e0, e1);
          Pf[0][1] = pack2_t<IS_BF16>(e2, e3);
          Pf[0][2] = pack2_t<IS_BF16>(e4, e5);
          Pf[0][3] = pack2_t<IS_BF16>(e6, e7);
          sa += __shfl_xor_sync(FULLM, sa, 1);
          sb += __shfl_xor_sync(FULLM, sb, 1);
          sa += __shfl_xor_sync(FULLM, sa, 2);
          sb += __shfl_xor_sync(FULLM, sb, 2);
          lA += sa;
          lB += sb;
        }
      }

      // 4c. PV on sV[s] with 2-step ldmatrix_x4_trans prefetch
      if (warp_active) {
        if (kv_split == 1) {
          uint32_t v0[4], v1[4];
          ldmatrix_x4_trans(v0[0], v0[1], v0[2], v0[3],
                            sVs_u32 + (uint32_t)swz64(v_mat_r, v_cc0) * 2u);
          ldmatrix_x4_trans(v1[0], v1[1], v1[2], v1[3],
                            sVs_u32 + (uint32_t)swz64(v_mat_r, 2 + v_cc0) * 2u);
#pragma unroll
          for (int step = 0; step < 32; ++step) {
            const int k16 = step >> 3;
            const int d16 = step & 7;
            uint32_t v2[4];
            if (step + 2 < 32) {
              const int sn = step + 2;
              const int kn = sn >> 3;
              const int dn = sn & 7;
              const uint32_t sVdb = sVs_u32 + (uint32_t)((dn >> 2) * Q64_KBLK) * 2u;
              const int cc = (dn & 3) * 2 + v_cc0;
              ldmatrix_x4_trans(v2[0], v2[1], v2[2], v2[3],
                                sVdb + (uint32_t)swz64(kn * 16 + v_mat_r, cc) * 2u);
            }
            mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                        Pf[k16][0], Pf[k16][1], Pf[k16][2], Pf[k16][3], v0[0], v0[1]);
            mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                        Pf[k16][0], Pf[k16][1], Pf[k16][2], Pf[k16][3], v0[2], v0[3]);
            v0[0] = v1[0]; v0[1] = v1[1]; v0[2] = v1[2]; v0[3] = v1[3];
            if (step + 2 < 32) {
              v1[0] = v2[0]; v1[1] = v2[1]; v1[2] = v2[2]; v1[3] = v2[3];
            }
          }
        } else if (kv_split == 2) {
          const int k16_base = kv_part * 2;
          uint32_t v0[4], v1[4];
          ldmatrix_x4_trans(v0[0], v0[1], v0[2], v0[3],
                            sVs_u32 + (uint32_t)swz64(k16_base * 16 + v_mat_r, v_cc0) * 2u);
          ldmatrix_x4_trans(v1[0], v1[1], v1[2], v1[3],
                            sVs_u32 + (uint32_t)swz64(k16_base * 16 + v_mat_r, 2 + v_cc0) * 2u);
#pragma unroll
          for (int step = 0; step < 16; ++step) {
            const int kl = step >> 3;
            const int d16 = step & 7;
            uint32_t v2[4];
            if (step + 2 < 16) {
              const int sn = step + 2;
              const int kn = k16_base + (sn >> 3);
              const int dn = sn & 7;
              const uint32_t sVdb = sVs_u32 + (uint32_t)((dn >> 2) * Q64_KBLK) * 2u;
              const int cc = (dn & 3) * 2 + v_cc0;
              ldmatrix_x4_trans(v2[0], v2[1], v2[2], v2[3],
                                sVdb + (uint32_t)swz64(kn * 16 + v_mat_r, cc) * 2u);
            }
            mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                        Pf[kl][0], Pf[kl][1], Pf[kl][2], Pf[kl][3], v0[0], v0[1]);
            mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                        Pf[kl][0], Pf[kl][1], Pf[kl][2], Pf[kl][3], v0[2], v0[3]);
            v0[0] = v1[0]; v0[1] = v1[1]; v0[2] = v1[2]; v0[3] = v1[3];
            if (step + 2 < 16) {
              v1[0] = v2[0]; v1[1] = v2[1]; v1[2] = v2[2]; v1[3] = v2[3];
            }
          }
        } else {
          const int vrow = kv_part * 16 + v_mat_r;
          uint32_t v0[4], v1[4];
          ldmatrix_x4_trans(v0[0], v0[1], v0[2], v0[3],
                            sVs_u32 + (uint32_t)swz64(vrow, v_cc0) * 2u);
          ldmatrix_x4_trans(v1[0], v1[1], v1[2], v1[3],
                            sVs_u32 + (uint32_t)swz64(vrow, 2 + v_cc0) * 2u);
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            uint32_t v2[4];
            if (d16 + 2 < 8) {
              const int dn = d16 + 2;
              const uint32_t sVdb = sVs_u32 + (uint32_t)((dn >> 2) * Q64_KBLK) * 2u;
              const int cc = (dn & 3) * 2 + v_cc0;
              ldmatrix_x4_trans(v2[0], v2[1], v2[2], v2[3],
                                sVdb + (uint32_t)swz64(vrow, cc) * 2u);
            }
            mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                        Pf[0][0], Pf[0][1], Pf[0][2], Pf[0][3], v0[0], v0[1]);
            mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                        Pf[0][0], Pf[0][1], Pf[0][2], Pf[0][3], v0[2], v0[3]);
            v0[0] = v1[0]; v0[1] = v1[1]; v0[2] = v1[2]; v0[3] = v1[3];
            if (d16 + 2 < 8) {
              v1[0] = v2[0]; v1[1] = v2[1]; v1[2] = v2[2]; v1[3] = v2[3];
            }
          }
        }
      }

      // Precompute sGidx[s] for t + 2, then wait ONLY ONCE for K[t+1]+V[t+1]
      if (t + 2 < ntiles && tid < Q64_BN) {
        int pn = (t + 2) * Q64_BN + tid;
        while (cur + 2 < nsel && sSelCum[cur + 2] <= pn) cur += 2;
        if (cur + 1 < nsel && sSelCum[cur + 1] <= pn) cur++;
        sGidx[s * Q64_BN + tid] = (pn < kvlen) ? (sSelStart[cur] + pn - sSelCum[cur]) * DIM : -1;
      }
      if (t + 1 < ntiles) {
        cp_wait<0>();
        __syncthreads();
      }
    }

    // 5. Epilogue: exact FP32 SMEM merge for kv_split > 1 (reuses 64 KiB sK+sV, zero extra SMEM!)
    const int rowA = q_warp * 16 + g_id;
    const int rowB = rowA + 8;
    if (kv_split > 1) {
      __syncthreads();
      const int rows_cap = (kv_split == 2) ? 64 : 32;
      const int n_partners = kv_split - 1;
      float *sMergeO = (float *)smem_raw;                       // up to 3*32*128*4 = 48 KiB <= 64 KiB
      float *sMergeM = sMergeO + n_partners * rows_cap * DIM;   // up to 96 floats
      float *sMergeL = sMergeM + n_partners * rows_cap;         // up to 96 floats
      if (warp_active && kv_part > 0) {
        const int p = kv_part - 1;
        float *oA = sMergeO + ((size_t)p * rows_cap + rowA) * DIM + 2 * q4;
        float *oB = sMergeO + ((size_t)p * rows_cap + rowB) * DIM + 2 * q4;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          oA[8 * d] = O[d][0]; oA[8 * d + 1] = O[d][1];
          oB[8 * d] = O[d][2]; oB[8 * d + 1] = O[d][3];
        }
        if (q4 == 0) {
          sMergeM[p * rows_cap + rowA] = mA; sMergeL[p * rows_cap + rowA] = lA;
          sMergeM[p * rows_cap + rowB] = mB; sMergeL[p * rows_cap + rowB] = lB;
        }
      }
      __syncthreads();
      if (warp_active && kv_part == 0) {
        for (int p = 0; p < n_partners; ++p) {
          const float mA2 = sMergeM[p * rows_cap + rowA], lA2 = sMergeL[p * rows_cap + rowA];
          const float mB2 = sMergeM[p * rows_cap + rowB], lB2 = sMergeL[p * rows_cap + rowB];
          const float nmA = fmaxf(mA, mA2);
          const float nmB = fmaxf(mB, mB2);
          const float sA1 = (lA > 0.f) ? exp2f(mA - nmA) : 0.f;
          const float sA2 = (lA2 > 0.f) ? exp2f(mA2 - nmA) : 0.f;
          const float sB1 = (lB > 0.f) ? exp2f(mB - nmB) : 0.f;
          const float sB2 = (lB2 > 0.f) ? exp2f(mB2 - nmB) : 0.f;
          const float *oA2 = sMergeO + ((size_t)p * rows_cap + rowA) * DIM + 2 * q4;
          const float *oB2 = sMergeO + ((size_t)p * rows_cap + rowB) * DIM + 2 * q4;
#pragma unroll
          for (int d = 0; d < 16; ++d) {
            O[d][0] = O[d][0] * sA1 + oA2[8 * d] * sA2;
            O[d][1] = O[d][1] * sA1 + oA2[8 * d + 1] * sA2;
            O[d][2] = O[d][2] * sB1 + oB2[8 * d] * sB2;
            O[d][3] = O[d][3] * sB1 + oB2[8 * d + 1] * sB2;
          }
          lA = lA * sA1 + lA2 * sA2;
          lB = lB * sB1 + lB2 * sB2;
          mA = nmA;
          mB = nmB;
        }
      }
      __syncthreads();
    } else {
      __syncthreads();
    }

    // Coalesced BF16/FP16 global output store via sOut (128 x 136 x 2 = 34.8 KiB <= 64 KiB sK+sV!)
    uint16_t *sOut = (uint16_t *)smem_raw;
    const int OUT_PITCH = 136;
    if (warp_active && kv_part == 0) {
      if (rowA < qrows) {
        const float invA = (lA > 0.f) ? (1.0f / lA) : 0.f;
        uint32_t *dstA = (uint32_t *)(sOut + rowA * OUT_PITCH) + q4;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          dstA[4 * d] = pack2_t<IS_BF16>(O[d][0] * invA, O[d][1] * invA);
        }
        if (q4 == 0) lse[rowbase + rowA] = (lA > 0.f) ? (mA + log2f(lA)) : -INFINITY;
      }
      if (rowB < qrows) {
        const float invB = (lB > 0.f) ? (1.0f / lB) : 0.f;
        uint32_t *dstB = (uint32_t *)(sOut + rowB * OUT_PITCH) + q4;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          dstB[4 * d] = pack2_t<IS_BF16>(O[d][2] * invB, O[d][3] * invB);
        }
        if (q4 == 0) lse[rowbase + rowB] = (lB > 0.f) ? (mB + log2f(lB)) : -INFINITY;
      }
    }
    __syncthreads();
    for (int i = tid; i < qrows * 16; i += NTHREADS) {
      const int r = i >> 4, c = i & 15;
      ((uint4 *)(out + (rowbase + r) * DIM))[c] = ((const uint4 *)(sOut + r * OUT_PITCH))[c];
    }
  }
}

// ---- SM120 8-warp 4+4 ping-pong + split K/V + dead-warp skip (QTILE=128) ----
template <bool IS_BF16>
__global__ __launch_bounds__(NTHREADS, 1) void attn_kernel_sm120_pp(
    const uint16_t *__restrict__ q,
    const uint16_t *__restrict__ kp,
    const uint16_t *__restrict__ vp,
    const uint8_t *__restrict__ ub,
    const int *__restrict__ qperm,
    const int *__restrict__ k_off,
    uint16_t *__restrict__ out,
    float *__restrict__ lse,
    const int4 *__restrict__ tasks,
    int *__restrict__ counters,
    int H, int N, int CQ,
    const int *__restrict__ kv_lens) {
  extern __shared__ __align__(1024) char smem_raw[];
  uint16_t *sK = (uint16_t *)smem_raw;               // 2 x 16 KiB = 32 KiB (aliased as sQ in prologue)
  uint16_t *sV = sK + NSTAGE * KSTG;                 // 2 x 16 KiB = 32 KiB
  int *sInt = (int *)(sV + NSTAGE * KSTG);
  int *sGidx = sInt;                                 // 2 x 64 ints
  int *sWs = sGidx + 128;                            // 16 ints
  int *sMisc = sWs + 16;                             // 8 ints
  int *sSelStart = sMisc + 8;                        // 1024 ints
  int *sSelCum = sSelStart + 1024;                   // 1025 ints

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int wg = warp >> 2;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;
  const int numTasks = counters[0];
  const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;

  const int ld_cc = tid & 15;
  const int ld_db = ld_cc >> 3;
  const int ld_c8 = ld_cc & 7;
  const int ld_r0 = tid >> 4;

  while (true) {
    __syncthreads();
    if (tid == 0) sMisc[0] = atomicAdd(&counters[1], 1);
    __syncthreads();
    const int ti = sMisc[0];
    if (ti >= numTasks) break;

    const int4 tk = tasks[ti];
    const int h = tk.x, qc = tk.y, qs = tk.z, qrows = tk.w;
    const int kvlen = kv_lens[(size_t)h * CQ + qc];
    const size_t rowbase = (size_t)h * N + qs;
    const bool warp_active = (warp * 16 < qrows);

    if (kvlen == 0) {
      for (int i = tid; i < qrows * 64; i += NTHREADS) {
        int r = i >> 6, cidx = i & 63;
        ((uint32_t *)(out + (rowbase + r) * DIM))[cidx] = 0u;
      }
      for (int r = tid; r < qrows; r += NTHREADS)
        lse[rowbase + r] = -INFINITY;
      continue;
    }

    // 1. Build merged selected-key runs (256 threads x 8 clusters = 2048)
    {
      const int *koh = k_off + (size_t)h * (CKC + 1);
      const uint8_t *ubr = ub + ((size_t)h * CQ + qc) * (CKC / 8);
      const int c0 = tid * 8;
      const uint8_t bw = ubr[tid];
      const int base0 = koh[c0];
      bool pne0 = false;
      if (c0 > 0) {
        int pm1 = koh[c0 - 1];
        pne0 = (((ubr[(c0 - 1) >> 3] >> ((c0 - 1) & 7)) & 1u) != 0u) && (base0 > pm1);
      }
      int cnt = 0, sz = 0;
      {
        int prev = base0;
        bool pne = pne0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int nx = koh[c0 + j + 1];
          bool cne = (((bw >> j) & 1u) != 0u) && (nx > prev);
          if (cne) {
            if (!pne) cnt++;
            sz += nx - prev;
          }
          pne = cne;
          prev = nx;
        }
      }
      int totc, tots;
      int k = blk_scan256(cnt, sWs, totc);
      int p = blk_scan256(sz, sWs, tots);
      {
        int prev = base0;
        bool pne = pne0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int nx = koh[c0 + j + 1];
          bool cne = (((bw >> j) & 1u) != 0u) && (nx > prev);
          if (cne) {
            if (!pne) {
              sSelStart[k] = prev;
              sSelCum[k] = p;
              k++;
            }
            p += nx - prev;
          }
          pne = cne;
          prev = nx;
        }
      }
      if (tid == 0) {
        sSelCum[totc] = tots;
        sMisc[2] = totc;
      }
    }

    // 2. Stage Q into sK (32 KiB) via cp.async, load into Qf[8][4]
    uint32_t Qf[8][4];
    {
      uint16_t *sQ = sK;
      const int QBLK = QTILE * 64;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        int r = ld_r0 + u * 16;
        int rr = (r < qrows) ? r : 0;
        int orig = qperm[rowbase + rr];
        const uint16_t *src = q + ((size_t)h * N + orig) * DIM + ld_cc * 8;
        uint32_t dst = (uint32_t)__cvta_generic_to_shared(sQ + ld_db * QBLK + swz64(r, ld_c8));
        cp16(dst, src, (r < qrows) ? 16 : 0);
      }
      cp_commit();
      cp_wait<0>();
      __syncthreads();

      if (warp_active) {
        const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
        const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
          const int db = k8 >> 2;
          const int cc = (k8 & 3) * 2 + qcol_off;
          uint32_t addr = (uint32_t)__cvta_generic_to_shared(sQ + db * QBLK + swz64(qrow_w, cc));
          ldmatrix_x4(Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], addr);
        }
      }
    }
    const int nsel = sMisc[2];
    const int ntiles = (kvlen + BN - 1) / BN;
    int cur = 0;
    if (tid < BN) {
      while (cur + 2 < nsel && sSelCum[cur + 2] <= tid) cur += 2;
      if (cur + 1 < nsel && sSelCum[cur + 1] <= tid) cur++;
      sGidx[tid] = (tid < kvlen) ? (sSelStart[cur] + tid - sSelCum[cur]) * DIM : -1;
      if (1 < ntiles) {
        int pn = BN + tid;
        while (cur + 2 < nsel && sSelCum[cur + 2] <= pn) cur += 2;
        if (cur + 1 < nsel && sSelCum[cur + 1] <= pn) cur++;
        sGidx[BN + tid] = (pn < kvlen) ? (sSelStart[cur] + pn - sSelCum[cur]) * DIM : -1;
      }
    }
    __syncthreads();

    // 3. Prologue: issue K[0] then V[0] in separate groups; wait ONLY for K[0]!
    const uint16_t *kbase = kp + (size_t)h * N * DIM + ld_cc * 8;
    const uint16_t *vbase = vp + (size_t)h * N * DIM + ld_cc * 8;
    {
      uint16_t *sK0 = sK + ld_db * KBLK;
      uint16_t *sV0 = sV + ld_db * KBLK;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        int r = ld_r0 + u * 16;
        int gidx = sGidx[r];
        uint32_t dk = (uint32_t)__cvta_generic_to_shared(sK0 + swz64(r, ld_c8));
        cp16(dk, kbase + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
      }
      cp_commit();
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        int r = ld_r0 + u * 16;
        int gidx = sGidx[r];
        uint32_t dv = (uint32_t)__cvta_generic_to_shared(sV0 + swz64(r, ld_c8));
        cp16(dv, vbase + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
      }
      cp_commit();
      cp_wait<1>();
      __syncthreads();
    }

    float O[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
    }
    float mA = -INFINITY, mB = -INFINITY;
    float lA = 0.f, lB = 0.f;

    auto do_qk = [&](const uint16_t *sKs, float (&S)[8][4]) {
      if (!warp_active) return;
#pragma unroll
      for (int n = 0; n < 8; ++n) { S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f; }
      uint32_t kb[4][4];
      {
        const int cc0 = (mat & 1);
#pragma unroll
        for (int n16 = 0; n16 < 4; ++n16) {
          const int krow = n16 * 16 + ((mat >> 1) << 3) + r8;
          ldmatrix_x4(kb[n16][0], kb[n16][1], kb[n16][2], kb[n16][3],
                      (uint32_t)__cvta_generic_to_shared(sKs + swz64(krow, cc0)));
        }
      }
#pragma unroll
      for (int k8 = 0; k8 < 8; ++k8) {
        uint32_t kb_n[4][4];
        if (k8 + 1 < 8) {
          const int kn = k8 + 1;
          const uint16_t *sKdb = sKs + (kn >> 2) * KBLK;
          const int cc = (kn & 3) * 2 + (mat & 1);
#pragma unroll
          for (int n16 = 0; n16 < 4; ++n16) {
            const int krow = n16 * 16 + ((mat >> 1) << 3) + r8;
            ldmatrix_x4(kb_n[n16][0], kb_n[n16][1], kb_n[n16][2], kb_n[n16][3],
                        (uint32_t)__cvta_generic_to_shared(sKdb + swz64(krow, cc)));
          }
        }
#pragma unroll
        for (int n16 = 0; n16 < 4; ++n16) {
          mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                      Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb[n16][0], kb[n16][1]);
          mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                      Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb[n16][2], kb[n16][3]);
        }
        if (k8 + 1 < 8) {
#pragma unroll
          for (int n16 = 0; n16 < 4; ++n16) {
            kb[n16][0] = kb_n[n16][0]; kb[n16][1] = kb_n[n16][1];
            kb[n16][2] = kb_n[n16][2]; kb[n16][3] = kb_n[n16][3];
          }
        }
      }
    };

    auto do_softmax = [&](float (&S)[8][4], int valid, uint32_t (&Pf)[4][4]) {
      if (!warp_active) return;
      if (valid < BN) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          int col0 = n * 8 + 2 * q4;
          if (col0 >= valid) { S[n][0] = -INFINITY; S[n][2] = -INFINITY; }
          if (col0 + 1 >= valid) { S[n][1] = -INFINITY; S[n][3] = -INFINITY; }
        }
      }
      float ra = -INFINITY, rb = -INFINITY;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
        rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
      }
      ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
      rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
      ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
      rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

      const float tmA = ra * qk_scale;
      const float tmB = rb * qk_scale;
      const float nmA = (tmA > mA) ? (tmA + MMARGIN) : mA;
      const float nmB = (tmB > mB) ? (tmB + MMARGIN) : mB;
      const float cA = exp2f(mA - nmA);
      const float cB = exp2f(mB - nmB);
      if (__any_sync(FULLM, (cA != 1.0f) | (cB != 1.0f))) {
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          O[d][0] *= cA; O[d][1] *= cA;
          O[d][2] *= cB; O[d][3] *= cB;
        }
        lA *= cA;
        lB *= cB;
      }
      mA = nmA;
      mB = nmB;

      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16) {
        float e0 = exp2f(fmaf(S[2 * k16][0], qk_scale, -nmA));
        float e1 = exp2f(fmaf(S[2 * k16][1], qk_scale, -nmA));
        float e2 = exp2f(fmaf(S[2 * k16][2], qk_scale, -nmB));
        float e3 = exp2f(fmaf(S[2 * k16][3], qk_scale, -nmB));
        float e4 = exp2f(fmaf(S[2 * k16 + 1][0], qk_scale, -nmA));
        float e5 = exp2f(fmaf(S[2 * k16 + 1][1], qk_scale, -nmA));
        float e6 = exp2f(fmaf(S[2 * k16 + 1][2], qk_scale, -nmB));
        float e7 = exp2f(fmaf(S[2 * k16 + 1][3], qk_scale, -nmB));
        sa += (e0 + e1) + (e4 + e5);
        sb += (e2 + e3) + (e6 + e7);
        Pf[k16][0] = pack2_t<IS_BF16>(e0, e1);
        Pf[k16][1] = pack2_t<IS_BF16>(e2, e3);
        Pf[k16][2] = pack2_t<IS_BF16>(e4, e5);
        Pf[k16][3] = pack2_t<IS_BF16>(e6, e7);
      }
      sa += __shfl_xor_sync(FULLM, sa, 1);
      sb += __shfl_xor_sync(FULLM, sb, 1);
      sa += __shfl_xor_sync(FULLM, sa, 2);
      sb += __shfl_xor_sync(FULLM, sb, 2);
      lA += sa;
      lB += sb;
    };

    auto do_pv = [&](const uint16_t *sVs, const uint32_t (&Pf)[4][4]) {
      if (!warp_active) return;
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16) {
        const int vrow = k16 * 16 + ((mat & 1) << 3) + r8;
        uint32_t vc[4];
        {
          uint32_t addr0 = (uint32_t)__cvta_generic_to_shared(sVs + swz64(vrow, mat >> 1));
          ldmatrix_x4_trans(vc[0], vc[1], vc[2], vc[3], addr0);
        }
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          uint32_t vn[4];
          if (d16 + 1 < 8) {
            const int dn = d16 + 1;
            const uint16_t *sVdb = sVs + (dn >> 2) * KBLK;
            const int cc = (dn & 3) * 2 + (mat >> 1);
            ldmatrix_x4_trans(vn[0], vn[1], vn[2], vn[3],
                              (uint32_t)__cvta_generic_to_shared(sVdb + swz64(vrow, cc)));
          }
          mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                      Pf[k16][0], Pf[k16][1], Pf[k16][2], Pf[k16][3], vc[0], vc[1]);
          mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                      Pf[k16][0], Pf[k16][1], Pf[k16][2], Pf[k16][3], vc[2], vc[3]);
          if (d16 + 1 < 8) {
            vc[0] = vn[0]; vc[1] = vn[1]; vc[2] = vn[2]; vc[3] = vn[3];
          }
        }
      }
    };

    // 4. Main KV loop: 4+4 warp ping-pong (bar 1/2) + split K/V cp.async!
#pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      const int s = t & 1;
      const int ns = s ^ 1;
      const bool has_next = (t + 1 < ntiles);

      // Immediately issue K[t+1] into sK[ns] while sK[s] is used for QK^T[t]!
      if (has_next) {
        uint16_t *sKn = sK + ns * KSTG + ld_db * KBLK;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          int r = ld_r0 + u * 16;
          int gidx = sGidx[ns * BN + r];
          uint32_t dk = (uint32_t)__cvta_generic_to_shared(sKn + swz64(r, ld_c8));
          cp16(dk, kbase + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
        }
        cp_commit();
      }

      const uint16_t *sKs = sK + s * KSTG;
      const uint16_t *sVs = sV + s * KSTG;
      const int valid = kvlen - t * BN;

      float S[8][4];
      uint32_t Pf[4][4];
      if (wg == 0) {
        do_qk(sKs, S);
        pp_arrive(2);
        do_softmax(S, valid, Pf);
        if (has_next) cp_wait<1>(); else cp_wait<0>();
        pp_sync(1);
        do_pv(sVs, Pf);
        pp_arrive(2);
      } else {
        pp_sync(2);
        do_qk(sKs, S);
        if (has_next) cp_wait<1>(); else cp_wait<0>();
        pp_arrive(1);
        do_softmax(S, valid, Pf);
        pp_sync(2);
        do_pv(sVs, Pf);
      }

      if (t + 2 < ntiles && tid < BN) {
        int pn = (t + 2) * BN + tid;
        while (cur + 2 < nsel && sSelCum[cur + 2] <= pn) cur += 2;
        if (cur + 1 < nsel && sSelCum[cur + 1] <= pn) cur++;
        sGidx[s * BN + tid] = (pn < kvlen) ? (sSelStart[cur] + pn - sSelCum[cur]) * DIM : -1;
      }
      __syncthreads();

      if (has_next) {
        uint16_t *sVn = sV + ns * KSTG + ld_db * KBLK;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          int r = ld_r0 + u * 16;
          int gidx = sGidx[ns * BN + r];
          uint32_t dv = (uint32_t)__cvta_generic_to_shared(sVn + swz64(r, ld_c8));
          cp16(dv, vbase + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
        }
        cp_commit();
        cp_wait<1>();
        __syncthreads();
      }
    }

    // 5. Store normalized output & log2-domain LSE
    if (warp_active) {
      const int r0 = warp * 16 + g_id;
      const int r1 = r0 + 8;
      const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
      const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
      const float lseA = mA + __log2f(lA);
      const float lseB = mB + __log2f(lB);
      uint16_t *o0 = out + (rowbase + r0) * DIM;
      uint16_t *o1 = out + (rowbase + r1) * DIM;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        int col = d * 8 + 2 * q4;
        if (r0 < qrows) *(uint32_t *)(o0 + col) = pack2_t<IS_BF16>(O[d][0] * invA, O[d][1] * invA);
        if (r1 < qrows) *(uint32_t *)(o1 + col) = pack2_t<IS_BF16>(O[d][2] * invB, O[d][3] * invB);
      }
      if (q4 == 0) {
        if (r0 < qrows) lse[rowbase + r0] = lseA;
        if (r1 < qrows) lse[rowbase + r1] = lseB;
      }
    }
  }
}

static int g_nsm = 0;
static bool g_attr_f16 = false;
// =========================================================================
// SM120 2-CTA/SM Warp-Specialized 5-Warp Attention (QTILE=64, BN=64, 160T):
//   - 4 MMA consumer warps (0..3) + 1 dedicated async producer warp (4)
//   - sK[2] (32 KiB) + sV[1] (16 KiB) + compact 32-cluster streaming cache = 49,760 B (2 CTAs/SM!)
//   - Zero __syncthreads(), zero sGidx SMEM, zero consumer cp.async stalls in KV mainloop!
//   - Bank-conflict-free swz64_V for ldmatrix.x4.trans, ex2_approx, contiguous-cluster fast path,
//     early mbarrier release before final MMA step, Blackwell PDL, and SPLIT_KV support!
// =========================================================================
#define WS_NCONS 128
#define WS_THREADS 192

__device__ __forceinline__ void bar_sync_prod64() {
  asm volatile("bar.sync 1, 64;" ::: "memory");
}

__device__ __forceinline__ int bsearch_clu32_ws(const int *sCluEnd, int target) {
  int lo = 0;
  if (sCluEnd[lo + 15] <= target) lo += 16;
  if (sCluEnd[lo + 7]  <= target) lo += 8;
  if (sCluEnd[lo + 3]  <= target) lo += 4;
  if (sCluEnd[lo + 1]  <= target) lo += 2;
  if (sCluEnd[lo]      <= target) lo += 1;
  return lo;
}

__device__ __forceinline__ void refill_clu32_warp_ws(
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
    sCluSt[lane] = (st - (cum + ex - sz)) * DIM;
    sCluEnd[lane] = cum + ex;
  } else {
    sCluSt[lane] = 0;
    sCluEnd[lane] = 0x3fffffff;
  }
  c_cur = __shfl_sync(FULLM, c, 0);
  cum_end = cum + __shfl_sync(FULLM, ex, 31);
  __syncwarp();
}

struct SwK4 { uint32_t v[4]; };
struct SwV8 { uint32_t v[8]; };

template <bool USE_CA>
__device__ __forceinline__ void issue_k_16_ws(
    uint32_t dst_base_u32, SwK4 sw, int ld_c8, const uint16_t *base,
    int ld_r0, int g_reg, int contig_g0, bool full, uint64_t *mb) {
  if (contig_g0 >= 0 && full) {
    const uint16_t *ptr = base + (size_t)contig_g0;
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      const uint32_t dst = dst_base_u32 + sw.v[u & 3] + (uint32_t)((u >> 2) * (8 * 64 * 2));
      cp16_full_t<USE_CA>(dst, ptr + (size_t)(u * 2 * DIM));
    }
  } else if (full) {
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      const int gidx = __shfl_sync(FULLM, g_reg, u * 2 + ld_r0);
      const uint32_t dst = dst_base_u32 + sw.v[u & 3] + (uint32_t)((u >> 2) * (8 * 64 * 2));
      cp16_full_t<USE_CA>(dst, base + (size_t)gidx);
    }
  } else {
#pragma unroll 4
    for (int u = 0; u < 16; ++u) {
      const int r = u * 2 + ld_r0;
      const int gidx = __shfl_sync(FULLM, g_reg, r);
      const uint32_t dst = dst_base_u32 + (uint32_t)swz64(r, ld_c8) * 2u;
      cp16_t<USE_CA>(dst, base + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
    }
  }
  cp_mbar_arrive(mb);
}

template <bool USE_CA>
__device__ __forceinline__ void issue_v_16_ws(
    uint32_t dst_base_u32, SwV8 sw, int ld_c8, const uint16_t *base,
    int ld_r0, int g_reg, int contig_g0, bool full, uint64_t *mb) {
  if (contig_g0 >= 0 && full) {
    const uint16_t *ptr = base + (size_t)contig_g0;
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      const uint32_t dst = dst_base_u32 + sw.v[u & 7] + (uint32_t)((u >> 3) * (16 * 64 * 2));
      cp16_full_t<USE_CA>(dst, ptr + (size_t)(u * 2 * DIM));
    }
  } else if (full) {
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      const int gidx = __shfl_sync(FULLM, g_reg, u * 2 + ld_r0);
      const uint32_t dst = dst_base_u32 + sw.v[u & 7] + (uint32_t)((u >> 3) * (16 * 64 * 2));
      cp16_full_t<USE_CA>(dst, base + (size_t)gidx);
    }
  } else {
#pragma unroll 4
    for (int u = 0; u < 16; ++u) {
      const int r = u * 2 + ld_r0;
      const int gidx = __shfl_sync(FULLM, g_reg, r);
      const uint32_t dst = dst_base_u32 + (uint32_t)swz64_V(r, ld_c8) * 2u;
      cp16_t<USE_CA>(dst, base + (gidx >= 0 ? (size_t)gidx : 0), gidx >= 0 ? 16 : 0);
    }
  }
  cp_mbar_arrive(mb);
}

template <bool IS_BF16, bool USE_CA = false, bool SPLIT_KV = false>
__global__ __launch_bounds__(WS_THREADS, 2) void attn_kernel_sm120_q64_ws(
    const uint16_t *__restrict__ q,
    const uint16_t *__restrict__ kp,
    const uint16_t *__restrict__ vp,
    const uint8_t *__restrict__ ub,
    const int *__restrict__ qperm,
    const int *__restrict__ k_off,
    uint16_t *__restrict__ out,
    float *__restrict__ lse,
    const int4 *__restrict__ tasks,
    int *__restrict__ counters,
    int H, int N, int CQ,
    const int *__restrict__ kv_lens,
    int split_kv = 1,
    float *__restrict__ split_out = nullptr,
    float *__restrict__ split_lse = nullptr) {
  extern __shared__ __align__(1024) char smem_raw[];
  uint16_t *sK = (uint16_t *)smem_raw;              // 2 x 8192 = 32 KiB (sK[0] aliased as sQ in prologue)
  uint16_t *sV = sK + 2 * KSTG;                     // 1 x 8192 = 16 KiB
  uint32_t *sUb = (uint32_t *)(sV + KSTG);          // 64 uint32_t = 256 B
  int *sCluSt = (int *)(sUb + 64);                  // 32 ints = 128 B
  int *sCluEnd = sCluSt + 32;                       // 32 ints = 128 B
  uint64_t *mbar = (uint64_t *)(sCluEnd + 32);      // 8 mbarriers = 64 B
  int *sMisc = (int *)(mbar + 8);                   // 8 ints = 32 B -> total 49,760 B <= 50,688 B (2 CTAs/SM!)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    mbar_init(&mbar[0], 64);   // k_full[0] (2 producer warps = 64T)
    mbar_init(&mbar[1], 64);   // k_full[1]
    mbar_init(&mbar[2], 128);  // k_empty[0] (4 consumer warps = 128T)
    mbar_init(&mbar[3], 128);  // k_empty[1]
    mbar_init(&mbar[4], 64);   // v_full (2 producer warps = 64T)
    mbar_init(&mbar[5], 128);  // v_empty (4 consumer warps = 128T)
    mbar_init(&mbar[6], 64);   // q_full (2 producer warps = 64T)
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
  }
  __syncthreads();

  uint32_t ph = 0u;  // bits: 0=kf0, 1=kf1, 2=ke0, 3=ke1, 4=vf, 5=ve, 6=qf

  while (true) {
    __syncthreads();
    if (tid == 0) {
      int ti = atomicAdd(&counters[1], 1);
      sMisc[0] = ti;
      if (ti < counters[0]) {
        int4 tk = tasks[ti];
        const int h_id = SPLIT_KV ? (tk.x & 0xffff) : tk.x;
        const int sp_id = SPLIT_KV ? (tk.x >> 16) : 0;
        sMisc[1] = h_id;
        sMisc[2] = tk.z;
        sMisc[3] = tk.w;
        int kl = kv_lens[(size_t)h_id * CQ + tk.y];
        int ntiles = (kl + BN - 1) / BN;
        int t_beg = SPLIT_KV ? ((ntiles * sp_id) / split_kv) : 0;
        int t_end = SPLIT_KV ? ((ntiles * (sp_id + 1)) / split_kv) : ntiles;
        sMisc[4] = kl;
        sMisc[5] = t_beg;
        sMisc[6] = tk.y;
        sMisc[7] = (sp_id << 16) | (t_end - t_beg);
      }
    }
    __syncthreads();
    if (sMisc[0] >= counters[0]) break;

    if (sMisc[4] == 0 || (sMisc[7] & 0xffff) <= 0) {
      if (warp < 4) {
        const int h_id = sMisc[1];
        const int qrows = sMisc[3];
        if constexpr (SPLIT_KV) {
          const int sp_id = sMisc[7] >> 16;
          const size_t sp_rowbase = ((size_t)sp_id * H + h_id) * N + sMisc[2];
          for (int i = tid; i < qrows * DIM; i += WS_NCONS) {
            int r = i >> 7, cidx = i & 127;
            split_out[(sp_rowbase + r) * DIM + cidx] = 0.f;
          }
          for (int r = tid; r < qrows; r += WS_NCONS)
            split_lse[sp_rowbase + r] = -INFINITY;
        } else {
          const size_t rowbase = (size_t)h_id * N + sMisc[2];
          for (int i = tid; i < qrows * 64; i += WS_NCONS) {
            int r = i >> 6, cidx = i & 63;
            ((uint32_t *)(out + (rowbase + r) * DIM))[cidx] = 0u;
          }
          for (int r = tid; r < qrows; r += WS_NCONS)
            lse[rowbase + r] = -INFINITY;
        }
      }
      continue;
    }

    if (warp >= 4) {
      const int pw = warp - 4;  // 0 -> rows 0..31, 1 -> rows 32..63
      const int row_base_w = pw * 32;
      const int h = sMisc[1], qc = sMisc[6], qrows = sMisc[3];
      const int kvlen = sMisc[4], t_beg = sMisc[5], nt_loc = sMisc[7] & 0xffff;
      const size_t rowbase = (size_t)h * N + sMisc[2];
      const int ld_cc = lane & 15, ld_db = ld_cc >> 3, ld_c8 = ld_cc & 7, ld_r0 = lane >> 4;

      // Precompute swizzle byte offsets ONCE per task (value structs -> 100% registers, 0 stack frame!)
      SwK4 swK;
      SwV8 swV;
#pragma unroll
      for (int u = 0; u < 4; ++u)
        swK.v[u] = (uint32_t)swz64(u * 2 + ld_r0, ld_c8) * 2u;
#pragma unroll
      for (int u = 0; u < 8; ++u)
        swV.v[u] = (uint32_t)swz64_V(u * 2 + ld_r0, ld_c8) * 2u;

      const uint32_t sK0_p = (uint32_t)__cvta_generic_to_shared(sK + ld_db * KBLK) + (uint32_t)(row_base_w * 64 * 2);
      const uint32_t sK1_p = sK0_p + (uint32_t)(KSTG * 2);
      const uint32_t sV_p  = (uint32_t)__cvta_generic_to_shared(sV + ld_db * KBLK) + (uint32_t)(row_base_w * 64 * 2);

      // 1. Both producer warps load Q in parallel (16 cp16/thread instead of 32!)
      {
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          int r = row_base_w + u * 2 + ld_r0;
          int rr = (r < qrows) ? r : 0;
          int orig = qperm[rowbase + rr];
          const uint16_t *src = q + ((size_t)h * N + orig) * DIM + ld_cc * 8;
          const uint32_t dst = sK0_p + swK.v[u & 3] + (uint32_t)((u >> 2) * (8 * 64 * 2));
          cp16(dst, src, (r < qrows) ? 16 : 0);
        }
        cp_mbar_arrive(&mbar[6]);
      }

      // 2. Both producer warps load sUb in parallel (32 uint32 each)
      sUb[row_base_w + lane] = ((const uint32_t *)ub)[((size_t)h * CQ + qc) * 64 + row_base_w + lane];
      bar_sync_prod64();

      const int *koh = k_off + (size_t)h * (CKC + 1);
      int c_cur = 0, cum_end = 0, c_idx = 0;

      auto refill_both = [&]() {
        bar_sync_prod64();
        if (pw == 0) {
          refill_clu32_warp_ws(lane, sUb, koh, sCluSt, sCluEnd, c_cur, cum_end);
          if (lane == 0) { sMisc[8] = c_cur; sMisc[9] = cum_end; }
        }
        bar_sync_prod64();
        c_cur = sMisc[8];
        cum_end = sMisc[9];
        c_idx = 0;
      };

      if constexpr (SPLIT_KV) {
        const int skip_to = t_beg * BN;
        while (cum_end <= skip_to && cum_end < kvlen) {
          refill_both();
        }
      }

      // Compute 32-row gidx for this producer warp + contiguous-cluster fast-path base (contig_g0 >= 0)
      auto compute_gidx_16 = [&](int tile_base, int &g_out, int &contig_g0) {
        int tile_end = tile_base + BN;
        if (tile_end > kvlen) tile_end = kvlen;
        const int t_lane = tile_base + row_base_w + lane;
        contig_g0 = -1;
        if (tile_end <= cum_end) {
          while (c_idx < 31 && sCluEnd[c_idx] <= tile_base) ++c_idx;
          // Check if THIS warp's 32-row half-tile [half_lo, half_hi) lies in ONE single cluster!
          int hc = c_idx;
          const int half_lo = tile_base + row_base_w;
          int half_hi = half_lo + 32;
          if (half_hi > kvlen) half_hi = kvlen;
          while (hc < 31 && sCluEnd[hc] <= half_lo) ++hc;
          if (half_hi <= sCluEnd[hc] && half_lo < kvlen) {
            const int st = sCluSt[hc];
            contig_g0 = st + (half_lo + ld_r0) * DIM;
            g_out = (t_lane < kvlen) ? (st + t_lane * DIM) : -1;
          } else {
            g_out = (t_lane < kvlen) ? (sCluSt[bsearch_clu32_ws(sCluEnd, t_lane)] + t_lane * DIM) : -1;
          }
        } else {
          int cur_end = cum_end;
          g_out = (t_lane < cur_end) ? (sCluSt[bsearch_clu32_ws(sCluEnd, t_lane)] + t_lane * DIM) : -1;
          while (cum_end < tile_end) {
            int prev_end = cum_end;
            refill_both();
            if (t_lane >= prev_end && t_lane < cum_end && t_lane < kvlen)
              g_out = sCluSt[bsearch_clu32_ws(sCluEnd, t_lane)] + t_lane * DIM;
          }
        }
      };

      const uint16_t *kbase = kp + (size_t)h * N * DIM + ld_cc * 8;
      const uint16_t *vbase = vp + (size_t)h * N * DIM + ld_cc * 8;

      int g_cur, cg_cur, g_nxt = -1, cg_nxt = -1;
      compute_gidx_16(t_beg * BN, g_cur, cg_cur);
      mbar_wait(&mbar[2], (ph >> 2) & 1); ph ^= (1u << 2);
      {
        const bool f0 = ((t_beg + 1) * BN <= kvlen);
        issue_k_16_ws<USE_CA>(sK0_p, swK, ld_c8, kbase, ld_r0, g_cur, cg_cur, f0, &mbar[0]);
        issue_v_16_ws<USE_CA>(sV_p,  swV, ld_c8, vbase, ld_r0, g_cur, cg_cur, f0, &mbar[4]);
      }

      if (nt_loc >= 2) {
        compute_gidx_16((t_beg + 1) * BN, g_cur, cg_cur);
        issue_k_16_ws<USE_CA>(sK1_p, swK, ld_c8, kbase, ld_r0, g_cur, cg_cur,
                              (t_beg + 2) * BN <= kvlen, &mbar[1]);
        if (nt_loc >= 3) compute_gidx_16((t_beg + 2) * BN, g_nxt, cg_nxt);
      }

#pragma unroll 1
      for (int lt = 1; lt < nt_loc; ++lt) {
        // 1. Issue K[lt+1] FIRST while consumers are in Softmax[lt-1]+PV[lt-1] (~2200 cyc window!)
        if (lt + 1 < nt_loc) {
          const int ns = (lt + 1) & 1;
          mbar_wait(&mbar[2 + ns], (ph >> (2 + ns)) & 1); ph ^= (1u << (2 + ns));
          issue_k_16_ws<USE_CA>(ns ? sK1_p : sK0_p, swK, ld_c8, kbase, ld_r0, g_nxt, cg_nxt,
                                (t_beg + lt + 2) * BN <= kvlen, &mbar[ns]);
        }

        // 2. Wait for V[lt-1] consumed (at PV idx==30), then immediately fire V[lt] (0 L2 contention!)
        mbar_wait(&mbar[5], (ph >> 5) & 1); ph ^= (1u << 5);
        issue_v_16_ws<USE_CA>(sV_p, swV, ld_c8, vbase, ld_r0, g_cur, cg_cur,
                              (t_beg + lt + 1) * BN <= kvlen, &mbar[4]);

        // 3. Advance indices & precompute gidx[lt+2] while consumers run QK[lt]+Softmax[lt]
        if (lt + 1 < nt_loc) {
          g_cur = g_nxt; cg_cur = cg_nxt;
          if (lt + 2 < nt_loc) compute_gidx_16((t_beg + lt + 2) * BN, g_nxt, cg_nxt);
        }
      }

      mbar_wait(&mbar[5], (ph >> 5) & 1); ph ^= (1u << 5);
      {
        const int last_s = (nt_loc - 1) & 1;
        mbar_wait(&mbar[2 + last_s], (ph >> (2 + last_s)) & 1); ph ^= (1u << (2 + last_s));
        if (nt_loc >= 2) {
          const int prev_s = (nt_loc - 2) & 1;
          mbar_wait(&mbar[2 + prev_s], (ph >> (2 + prev_s)) & 1); ph ^= (1u << (2 + prev_s));
        }
      }
    } else {
      const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;
      const bool warp_active = (((sMisc[3] <= 16) ? 0 : ((sMisc[3] <= 32) ? (warp & 1) : warp)) * 16 < sMisc[3]);

      mbar_wait(&mbar[6], (ph >> 6) & 1); ph ^= (1u << 6);

      uint32_t Qf[8][4];
      if (warp_active) {
        const int mat = lane >> 3, r8 = lane & 7;
        const int qw_ld = (sMisc[3] <= 16) ? 0 : ((sMisc[3] <= 32) ? (warp & 1) : warp);
        const int qrow_w = qw_ld * 16 + ((mat & 1) ? (r8 + 8) : r8);
        const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
          ldmatrix_x4(Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3],
                      (uint32_t)__cvta_generic_to_shared(
                          sK + (k8 >> 2) * KBLK + swz64(qrow_w, (k8 & 3) * 2 + qcol_off)));
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            float2 f = unpack2_t<IS_BF16>(Qf[k8][r]);
            Qf[k8][r] = pack2_t<IS_BF16>(f.x * qk_scale, f.y * qk_scale);
          }
        }
      }
      mbar_arrive(&mbar[2]);

      float O[16][4];
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
      }
      float mA = -INFINITY, mB = -INFINITY;
      float lA = 0.f, lB = 0.f;

      if (sMisc[3] > 32) {
#pragma unroll 1
        for (int lt = 0; lt < (sMisc[7] & 0xffff); ++lt) {
          const int s = lt & 1;
          mbar_wait(&mbar[s], (ph >> s) & 1); ph ^= (1u << s);

          float S[8][4];

          if (warp_active) {
            const int mat = lane >> 3, r8 = lane & 7;
            const int k_r0 = ((mat >> 1) << 3) + r8;
            const int k_c0 = mat & 1;
            const uint32_t sKs_u32 = (uint32_t)__cvta_generic_to_shared(sK + s * KSTG);
            const uint32_t ka0 = sKs_u32 + (uint32_t)swz64(k_r0, 0 + k_c0) * 2u;
            const uint32_t ka1 = sKs_u32 + (uint32_t)swz64(k_r0, 2 + k_c0) * 2u;
            const uint32_t ka2 = sKs_u32 + (uint32_t)swz64(k_r0, 4 + k_c0) * 2u;
            const uint32_t ka3 = sKs_u32 + (uint32_t)swz64(k_r0, 6 + k_c0) * 2u;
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
                const uint32_t kbase_n = ((nk8 & 3) == 0) ? ka0 : (((nk8 & 3) == 1) ? ka1 : (((nk8 & 3) == 2) ? ka2 : ka3));
                const uint32_t kimm_n = (uint32_t)((nk8 >> 2) * (KBLK * 2) + nn16 * (16 * 64 * 2));
                ldmatrix_x4(kc[nxt][0], kc[nxt][1], kc[nxt][2], kc[nxt][3], kbase_n + kimm_n);
              }
              mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                          Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kc[cur][0], kc[cur][1]);
              mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                          Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kc[cur][2], kc[cur][3]);
              if (idx == 30) mbar_arrive(&mbar[2 + s]);
            }
          } else {
            mbar_arrive(&mbar[2 + s]);
          }

          if (warp_active) {
            if (lt + 1 == (sMisc[7] & 0xffff)) {
              const int valid = sMisc[4] - (sMisc[5] + lt) * BN;
              if (valid < BN) {
                const int q4 = lane & 3;
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                  int col0 = n * 8 + 2 * q4;
                  if (col0 >= valid) { S[n][0] = -INFINITY; S[n][2] = -INFINITY; }
                  if (col0 + 1 >= valid) { S[n][1] = -INFINITY; S[n][3] = -INFINITY; }
                }
              }
            }
            float ra = -INFINITY, rb = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
              rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
            }
            if (lt == 0 || __any_sync(FULLM, (ra > mA) | (rb > mB))) {
              ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
              rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
              ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
              rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

              const float nmA = (ra > mA) ? (ra + MMARGIN) : mA;
              const float nmB = (rb > mB) ? (rb + MMARGIN) : mB;
              if (lt > 0) {
                const float cA = (mA == nmA) ? 1.0f : ex2_approx(mA - nmA);
                const float cB = (mB == nmB) ? 1.0f : ex2_approx(mB - nmB);
#pragma unroll
                for (int d = 0; d < 16; ++d) {
                  O[d][0] *= cA; O[d][1] *= cA;
                  O[d][2] *= cB; O[d][3] *= cB;
                }
                lA *= cA;
                lB *= cB;
              }
              mA = nmA;
              mB = nmB;
            }

            float sa = 0.f, sb = 0.f;
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
              float e0 = ex2_approx(S[2 * k16][0] - mA);
              float e1 = ex2_approx(S[2 * k16][1] - mA);
              float e2 = ex2_approx(S[2 * k16][2] - mB);
              float e3 = ex2_approx(S[2 * k16][3] - mB);
              float e4 = ex2_approx(S[2 * k16 + 1][0] - mA);
              float e5 = ex2_approx(S[2 * k16 + 1][1] - mA);
              float e6 = ex2_approx(S[2 * k16 + 1][2] - mB);
              float e7 = ex2_approx(S[2 * k16 + 1][3] - mB);
              sa += (e0 + e1) + (e4 + e5);
              sb += (e2 + e3) + (e6 + e7);
              S[k16][0] = __uint_as_float(pack2_t<IS_BF16>(e0, e1));
              S[k16][1] = __uint_as_float(pack2_t<IS_BF16>(e2, e3));
              S[k16][2] = __uint_as_float(pack2_t<IS_BF16>(e4, e5));
              S[k16][3] = __uint_as_float(pack2_t<IS_BF16>(e6, e7));
            }
            lA += sa;
            lB += sb;
          }

          mbar_wait(&mbar[4], (ph >> 4) & 1); ph ^= (1u << 4);

          if (warp_active) {
            const int mat = lane >> 3, r8 = lane & 7;
            const int v_r0 = ((mat & 1) << 3) + r8;
            const int v_c0 = mat >> 1;
            const uint32_t sV_u32 = (uint32_t)__cvta_generic_to_shared(sV);
            const uint32_t v_addr0 = sV_u32 + (uint32_t)swz64_V(v_r0, 0 + v_c0) * 2u;
            const uint32_t v_addr1 = sV_u32 + (uint32_t)swz64_V(v_r0, 2 + v_c0) * 2u;
            const uint32_t v_addr2 = sV_u32 + (uint32_t)swz64_V(v_r0, 4 + v_c0) * 2u;
            const uint32_t v_addr3 = sV_u32 + (uint32_t)swz64_V(v_r0, 6 + v_c0) * 2u;
            uint32_t vc[2][4];
            ldmatrix_x4_trans(vc[0][0], vc[0][1], vc[0][2], vc[0][3], v_addr0);
#pragma unroll
            for (int idx = 0; idx < 32; ++idx) {
              const int cur = idx & 1, nxt = cur ^ 1;
              const int k16 = idx >> 3, d16 = idx & 7;
              if (idx + 1 < 32) {
                const int nk16 = (idx + 1) >> 3, nd16 = (idx + 1) & 7;
                const uint32_t vbase_n = ((nd16 & 3) == 0) ? v_addr0 : (((nd16 & 3) == 1) ? v_addr1 : (((nd16 & 3) == 2) ? v_addr2 : v_addr3));
                const uint32_t vimm_n = (uint32_t)((nd16 >> 2) * (KBLK * 2) + nk16 * (16 * 64 * 2));
                ldmatrix_x4_trans(vc[nxt][0], vc[nxt][1], vc[nxt][2], vc[nxt][3], vbase_n + vimm_n);
              }
              const uint32_t p0 = __float_as_uint(S[k16][0]), p1 = __float_as_uint(S[k16][1]);
              const uint32_t p2 = __float_as_uint(S[k16][2]), p3 = __float_as_uint(S[k16][3]);
              mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                          p0, p1, p2, p3, vc[cur][0], vc[cur][1]);
              mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                          p0, p1, p2, p3, vc[cur][2], vc[cur][3]);
              if (idx == 30) mbar_arrive(&mbar[5]);
            }
          } else {
            mbar_arrive(&mbar[5]);
          }
        }
      } else if (sMisc[3] > 16) {
        const int nt_loc = sMisc[7] & 0xffff;
        // Intra-CTA 2-way KV split for 17 <= qrows <= 32: all 4 consumer warps active (2x faster!)
        const int kv_part = warp >> 1;
        const uint32_t k_part_off = (uint32_t)(kv_part * 32 * 64 * 2);
#pragma unroll 1
        for (int lt = 0; lt < nt_loc; ++lt) {
          const int s = lt & 1;
          mbar_wait(&mbar[s], (ph >> s) & 1); ph ^= (1u << s);
          const int valid = (lt + 1 == nt_loc) ? (sMisc[4] - (sMisc[5] + lt) * BN) : BN;
          const int loc_valid = valid - kv_part * 32;
          if (loc_valid <= 0) {
            mbar_arrive(&mbar[2 + s]);
            mbar_wait(&mbar[4], (ph >> 4) & 1); ph ^= (1u << 4);
            mbar_arrive(&mbar[5]);
            continue;
          }
          float S[4][4];
          {
            const int mat = lane >> 3, r8 = lane & 7;
            const int k_r0 = ((mat >> 1) << 3) + r8;
            const int k_c0 = mat & 1;
            const uint32_t sKs_u32 = (uint32_t)__cvta_generic_to_shared(sK + s * KSTG) + k_part_off;
            const uint32_t ka0 = sKs_u32 + (uint32_t)swz64(k_r0, 0 + k_c0) * 2u;
            const uint32_t ka1 = sKs_u32 + (uint32_t)swz64(k_r0, 2 + k_c0) * 2u;
            const uint32_t ka2 = sKs_u32 + (uint32_t)swz64(k_r0, 4 + k_c0) * 2u;
            const uint32_t ka3 = sKs_u32 + (uint32_t)swz64(k_r0, 6 + k_c0) * 2u;
#pragma unroll
            for (int n = 0; n < 4; ++n) { S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f; }
            uint32_t kc[2][4];
            ldmatrix_x4(kc[0][0], kc[0][1], kc[0][2], kc[0][3], ka0);
#pragma unroll
            for (int idx = 0; idx < 16; ++idx) {
              const int cur = idx & 1, nxt = cur ^ 1;
              const int k8 = idx >> 1, n16 = idx & 1;
              if (idx + 1 < 16) {
                const int nk8 = (idx + 1) >> 1, nn16 = (idx + 1) & 1;
                const uint32_t kbase_n = ((nk8 & 3) == 0) ? ka0 : (((nk8 & 3) == 1) ? ka1 : (((nk8 & 3) == 2) ? ka2 : ka3));
                const uint32_t kimm_n = (uint32_t)((nk8 >> 2) * (KBLK * 2) + nn16 * (16 * 64 * 2));
                ldmatrix_x4(kc[nxt][0], kc[nxt][1], kc[nxt][2], kc[nxt][3], kbase_n + kimm_n);
              }
              mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                          Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kc[cur][0], kc[cur][1]);
              mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                          Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kc[cur][2], kc[cur][3]);
              if (idx == 14) mbar_arrive(&mbar[2 + s]);
            }
          }
          if (loc_valid < 32) {
            const int q4 = lane & 3;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
              int col0 = n * 8 + 2 * q4;
              if (col0 >= loc_valid) { S[n][0] = -INFINITY; S[n][2] = -INFINITY; }
              if (col0 + 1 >= loc_valid) { S[n][1] = -INFINITY; S[n][3] = -INFINITY; }
            }
          }
          float ra = -INFINITY, rb = -INFINITY;
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
            rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
          }
          if (mA == -INFINITY || __any_sync(FULLM, (ra > mA) | (rb > mB))) {
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));
            const float nmA = (ra > mA) ? (ra + MMARGIN) : mA;
            const float nmB = (rb > mB) ? (rb + MMARGIN) : mB;
            if (mA != -INFINITY) {
              const float cA = (mA == nmA) ? 1.0f : ex2_approx(mA - nmA);
              const float cB = (mB == nmB) ? 1.0f : ex2_approx(mB - nmB);
#pragma unroll
              for (int d = 0; d < 16; ++d) {
                O[d][0] *= cA; O[d][1] *= cA; O[d][2] *= cB; O[d][3] *= cB;
              }
              lA *= cA; lB *= cB;
            }
            mA = nmA; mB = nmB;
          }
          float sa = 0.f, sb = 0.f;
#pragma unroll
          for (int k16 = 0; k16 < 2; ++k16) {
            float e0 = ex2_approx(S[2 * k16][0] - mA);
            float e1 = ex2_approx(S[2 * k16][1] - mA);
            float e2 = ex2_approx(S[2 * k16][2] - mB);
            float e3 = ex2_approx(S[2 * k16][3] - mB);
            float e4 = ex2_approx(S[2 * k16 + 1][0] - mA);
            float e5 = ex2_approx(S[2 * k16 + 1][1] - mA);
            float e6 = ex2_approx(S[2 * k16 + 1][2] - mB);
            float e7 = ex2_approx(S[2 * k16 + 1][3] - mB);
            sa += (e0 + e1) + (e4 + e5);
            sb += (e2 + e3) + (e6 + e7);
            S[k16][0] = __uint_as_float(pack2_t<IS_BF16>(e0, e1));
            S[k16][1] = __uint_as_float(pack2_t<IS_BF16>(e2, e3));
            S[k16][2] = __uint_as_float(pack2_t<IS_BF16>(e4, e5));
            S[k16][3] = __uint_as_float(pack2_t<IS_BF16>(e6, e7));
          }
          lA += sa; lB += sb;

          mbar_wait(&mbar[4], (ph >> 4) & 1); ph ^= (1u << 4);
          {
            const int mat = lane >> 3, r8 = lane & 7;
            const int v_r0 = ((mat & 1) << 3) + r8;
            const int v_c0 = mat >> 1;
            const uint32_t sV_u32 = (uint32_t)__cvta_generic_to_shared(sV) + k_part_off;
            const uint32_t v_addr0 = sV_u32 + (uint32_t)swz64_V(v_r0, 0 + v_c0) * 2u;
            const uint32_t v_addr1 = sV_u32 + (uint32_t)swz64_V(v_r0, 2 + v_c0) * 2u;
            const uint32_t v_addr2 = sV_u32 + (uint32_t)swz64_V(v_r0, 4 + v_c0) * 2u;
            const uint32_t v_addr3 = sV_u32 + (uint32_t)swz64_V(v_r0, 6 + v_c0) * 2u;
            uint32_t vc[2][4];
            ldmatrix_x4_trans(vc[0][0], vc[0][1], vc[0][2], vc[0][3], v_addr0);
#pragma unroll
            for (int idx = 0; idx < 16; ++idx) {
              const int cur = idx & 1, nxt = cur ^ 1;
              const int k16 = idx >> 3, d16 = idx & 7;
              if (idx + 1 < 16) {
                const int nk16 = (idx + 1) >> 3, nd16 = (idx + 1) & 7;
                const uint32_t vbase_n = ((nd16 & 3) == 0) ? v_addr0 : (((nd16 & 3) == 1) ? v_addr1 : (((nd16 & 3) == 2) ? v_addr2 : v_addr3));
                const uint32_t vimm_n = (uint32_t)((nd16 >> 2) * (KBLK * 2) + nk16 * (16 * 64 * 2));
                ldmatrix_x4_trans(vc[nxt][0], vc[nxt][1], vc[nxt][2], vc[nxt][3], vbase_n + vimm_n);
              }
              const uint32_t p0 = __float_as_uint(S[k16][0]), p1 = __float_as_uint(S[k16][1]);
              const uint32_t p2 = __float_as_uint(S[k16][2]), p3 = __float_as_uint(S[k16][3]);
              mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                          p0, p1, p2, p3, vc[cur][0], vc[cur][1]);
              mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                          p0, p1, p2, p3, vc[cur][2], vc[cur][3]);
              if (idx == 14) mbar_arrive(&mbar[5]);
            }
          }
        }
      } else {
        // Intra-CTA 4-way KV split for qrows <= 16: all 4 consumer warps active (4x faster!)
        const int nt_loc = sMisc[7] & 0xffff;
        const int kv_part = warp;
        const uint32_t k_part_off = (uint32_t)(kv_part * 16 * 64 * 2);
#pragma unroll 1
        for (int lt = 0; lt < nt_loc; ++lt) {
          const int s = lt & 1;
          mbar_wait(&mbar[s], (ph >> s) & 1); ph ^= (1u << s);
          const int valid = (lt + 1 == nt_loc) ? (sMisc[4] - (sMisc[5] + lt) * BN) : BN;
          const int loc_valid = valid - kv_part * 16;
          if (loc_valid <= 0) {
            mbar_arrive(&mbar[2 + s]);
            mbar_wait(&mbar[4], (ph >> 4) & 1); ph ^= (1u << 4);
            mbar_arrive(&mbar[5]);
            continue;
          }
          float S[2][4];
          {
            const int mat = lane >> 3, r8 = lane & 7;
            const int k_r0 = ((mat >> 1) << 3) + r8;
            const int k_c0 = mat & 1;
            const uint32_t sKs_u32 = (uint32_t)__cvta_generic_to_shared(sK + s * KSTG) + k_part_off;
            const uint32_t ka0 = sKs_u32 + (uint32_t)swz64(k_r0, 0 + k_c0) * 2u;
            const uint32_t ka1 = sKs_u32 + (uint32_t)swz64(k_r0, 2 + k_c0) * 2u;
            const uint32_t ka2 = sKs_u32 + (uint32_t)swz64(k_r0, 4 + k_c0) * 2u;
            const uint32_t ka3 = sKs_u32 + (uint32_t)swz64(k_r0, 6 + k_c0) * 2u;
            S[0][0] = 0.f; S[0][1] = 0.f; S[0][2] = 0.f; S[0][3] = 0.f;
            S[1][0] = 0.f; S[1][1] = 0.f; S[1][2] = 0.f; S[1][3] = 0.f;
            uint32_t kc[2][4];
            ldmatrix_x4(kc[0][0], kc[0][1], kc[0][2], kc[0][3], ka0);
#pragma unroll
            for (int k8 = 0; k8 < 8; ++k8) {
              const int cur = k8 & 1, nxt = cur ^ 1;
              if (k8 + 1 < 8) {
                const int nk8 = k8 + 1;
                const uint32_t kbase_n = ((nk8 & 3) == 0) ? ka0 : (((nk8 & 3) == 1) ? ka1 : (((nk8 & 3) == 2) ? ka2 : ka3));
                const uint32_t kimm_n = (uint32_t)((nk8 >> 2) * (KBLK * 2));
                ldmatrix_x4(kc[nxt][0], kc[nxt][1], kc[nxt][2], kc[nxt][3], kbase_n + kimm_n);
              }
              mma_m16n8k16_f32_t<IS_BF16>(S[0][0], S[0][1], S[0][2], S[0][3],
                                          Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kc[cur][0], kc[cur][1]);
              mma_m16n8k16_f32_t<IS_BF16>(S[1][0], S[1][1], S[1][2], S[1][3],
                                          Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kc[cur][2], kc[cur][3]);
              if (k8 == 6) mbar_arrive(&mbar[2 + s]);
            }
          }
          if (loc_valid < 16) {
            const int q4 = lane & 3;
            int col0 = 2 * q4;
            if (col0 >= loc_valid) { S[0][0] = -INFINITY; S[0][2] = -INFINITY; }
            if (col0 + 1 >= loc_valid) { S[0][1] = -INFINITY; S[0][3] = -INFINITY; }
            col0 = 8 + 2 * q4;
            if (col0 >= loc_valid) { S[1][0] = -INFINITY; S[1][2] = -INFINITY; }
            if (col0 + 1 >= loc_valid) { S[1][1] = -INFINITY; S[1][3] = -INFINITY; }
          }
          float ra = fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1]));
          float rb = fmaxf(fmaxf(S[0][2], S[0][3]), fmaxf(S[1][2], S[1][3]));
          if (mA == -INFINITY || __any_sync(FULLM, (ra > mA) | (rb > mB))) {
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
            ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
            rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));
            const float nmA = (ra > mA) ? (ra + MMARGIN) : mA;
            const float nmB = (rb > mB) ? (rb + MMARGIN) : mB;
            if (mA != -INFINITY) {
              const float cA = (mA == nmA) ? 1.0f : ex2_approx(mA - nmA);
              const float cB = (mB == nmB) ? 1.0f : ex2_approx(mB - nmB);
#pragma unroll
              for (int d = 0; d < 16; ++d) {
                O[d][0] *= cA; O[d][1] *= cA; O[d][2] *= cB; O[d][3] *= cB;
              }
              lA *= cA; lB *= cB;
            }
            mA = nmA; mB = nmB;
          }
          float e0 = ex2_approx(S[0][0] - mA);
          float e1 = ex2_approx(S[0][1] - mA);
          float e2 = ex2_approx(S[0][2] - mB);
          float e3 = ex2_approx(S[0][3] - mB);
          float e4 = ex2_approx(S[1][0] - mA);
          float e5 = ex2_approx(S[1][1] - mA);
          float e6 = ex2_approx(S[1][2] - mB);
          float e7 = ex2_approx(S[1][3] - mB);
          lA += (e0 + e1) + (e4 + e5);
          lB += (e2 + e3) + (e6 + e7);
          const uint32_t p0 = pack2_t<IS_BF16>(e0, e1);
          const uint32_t p1 = pack2_t<IS_BF16>(e2, e3);
          const uint32_t p2 = pack2_t<IS_BF16>(e4, e5);
          const uint32_t p3 = pack2_t<IS_BF16>(e6, e7);

          mbar_wait(&mbar[4], (ph >> 4) & 1); ph ^= (1u << 4);
          {
            const int mat = lane >> 3, r8 = lane & 7;
            const int v_r0 = ((mat & 1) << 3) + r8;
            const int v_c0 = mat >> 1;
            const uint32_t sV_u32 = (uint32_t)__cvta_generic_to_shared(sV) + k_part_off;
            const uint32_t v_addr0 = sV_u32 + (uint32_t)swz64_V(v_r0, 0 + v_c0) * 2u;
            const uint32_t v_addr1 = sV_u32 + (uint32_t)swz64_V(v_r0, 2 + v_c0) * 2u;
            const uint32_t v_addr2 = sV_u32 + (uint32_t)swz64_V(v_r0, 4 + v_c0) * 2u;
            const uint32_t v_addr3 = sV_u32 + (uint32_t)swz64_V(v_r0, 6 + v_c0) * 2u;
            uint32_t vc[2][4];
            ldmatrix_x4_trans(vc[0][0], vc[0][1], vc[0][2], vc[0][3], v_addr0);
#pragma unroll
            for (int d16 = 0; d16 < 8; ++d16) {
              const int cur = d16 & 1, nxt = cur ^ 1;
              if (d16 + 1 < 8) {
                const int nd16 = d16 + 1;
                const uint32_t vbase_n = ((nd16 & 3) == 0) ? v_addr0 : (((nd16 & 3) == 1) ? v_addr1 : (((nd16 & 3) == 2) ? v_addr2 : v_addr3));
                const uint32_t vimm_n = (uint32_t)((nd16 >> 2) * (KBLK * 2));
                ldmatrix_x4_trans(vc[nxt][0], vc[nxt][1], vc[nxt][2], vc[nxt][3], vbase_n + vimm_n);
              }
              mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                          p0, p1, p2, p3, vc[cur][0], vc[cur][1]);
              mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                          p0, p1, p2, p3, vc[cur][2], vc[cur][3]);
              if (d16 == 6) mbar_arrive(&mbar[5]);
            }
          }
        }
      }

      if (warp_active) {
        lA += __shfl_xor_sync(FULLM, lA, 1);
        lB += __shfl_xor_sync(FULLM, lB, 1);
        lA += __shfl_xor_sync(FULLM, lA, 2);
        lB += __shfl_xor_sync(FULLM, lB, 2);
      }

      const int qrows = sMisc[3];
      if (qrows > 32) {
        if (warp_active) {
          const int h_id = sMisc[1];
          const int g_id = lane >> 2, q4 = lane & 3;
          const int r0 = warp * 16 + g_id, r1 = r0 + 8;
          const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
          const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
          const float lseA = (lA > 0.f) ? (mA + __log2f(lA)) : -INFINITY;
          const float lseB = (lB > 0.f) ? (mB + __log2f(lB)) : -INFINITY;
          if constexpr (SPLIT_KV) {
            const int sp_id = sMisc[7] >> 16;
            const size_t sp_rowbase = ((size_t)sp_id * H + h_id) * N + sMisc[2];
            float *o0 = split_out + (sp_rowbase + r0) * DIM;
            float *o1 = split_out + (sp_rowbase + r1) * DIM;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              int col = d * 8 + 2 * q4;
              if (r0 < qrows) { o0[col] = O[d][0] * invA; o0[col + 1] = O[d][1] * invA; }
              if (r1 < qrows) { o1[col] = O[d][2] * invB; o1[col + 1] = O[d][3] * invB; }
            }
            if (q4 == 0) {
              if (r0 < qrows) split_lse[sp_rowbase + r0] = lseA;
              if (r1 < qrows) split_lse[sp_rowbase + r1] = lseB;
            }
          } else {
            const size_t rowbase = (size_t)h_id * N + sMisc[2];
            uint16_t *o0 = out + (rowbase + r0) * DIM;
            uint16_t *o1 = out + (rowbase + r1) * DIM;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              int col = d * 8 + 2 * q4;
              if (r0 < qrows) *(uint32_t *)(o0 + col) = pack2_t<IS_BF16>(O[d][0] * invA, O[d][1] * invA);
              if (r1 < qrows) *(uint32_t *)(o1 + col) = pack2_t<IS_BF16>(O[d][2] * invB, O[d][3] * invB);
            }
            if (q4 == 0) {
              if (r0 < qrows) lse[rowbase + r0] = lseA;
              if (r1 < qrows) lse[rowbase + r1] = lseB;
            }
          }
        }
        continue;
      }

      bool do_write = true;
      const int my_q_warp = (qrows <= 16) ? 0 : (warp & 1);
      {
        asm volatile("bar.sync 3, 128;" ::: "memory");  // wait until ALL 4 consumer warps finish reading sK!
        float *sRedO = (float *)sK;              // 3 * 64 * 32 = 6144 floats = 24,576 B (free after KV loop!)
        float *sRedML = sRedO + 3 * 64 * 32;     // 3 * 4 * 32 = 384 floats = 1,536 B
        if (qrows > 16) {
          if (warp >= 2) {
            const int slot = warp - 2;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              sRedO[(slot * 64 + d * 4 + 0) * 32 + lane] = O[d][0];
              sRedO[(slot * 64 + d * 4 + 1) * 32 + lane] = O[d][1];
              sRedO[(slot * 64 + d * 4 + 2) * 32 + lane] = O[d][2];
              sRedO[(slot * 64 + d * 4 + 3) * 32 + lane] = O[d][3];
            }
            sRedML[(slot * 4 + 0) * 32 + lane] = mA;
            sRedML[(slot * 4 + 1) * 32 + lane] = mB;
            sRedML[(slot * 4 + 2) * 32 + lane] = lA;
            sRedML[(slot * 4 + 3) * 32 + lane] = lB;
            do_write = false;
          }
          asm volatile("bar.sync 3, 128;" ::: "memory");
          if (warp < 2) {
            const int slot = warp;
            const float mA2 = sRedML[(slot * 4 + 0) * 32 + lane];
            const float mB2 = sRedML[(slot * 4 + 1) * 32 + lane];
            const float lA2 = sRedML[(slot * 4 + 2) * 32 + lane];
            const float lB2 = sRedML[(slot * 4 + 3) * 32 + lane];
            const float mxA = fmaxf(mA, mA2), mxB = fmaxf(mB, mB2);
            const float wA1 = (lA > 0.f) ? ex2_approx(mA - mxA) : 0.f;
            const float wA2 = (lA2 > 0.f) ? ex2_approx(mA2 - mxA) : 0.f;
            const float wB1 = (lB > 0.f) ? ex2_approx(mB - mxB) : 0.f;
            const float wB2 = (lB2 > 0.f) ? ex2_approx(mB2 - mxB) : 0.f;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              O[d][0] = O[d][0] * wA1 + sRedO[(slot * 64 + d * 4 + 0) * 32 + lane] * wA2;
              O[d][1] = O[d][1] * wA1 + sRedO[(slot * 64 + d * 4 + 1) * 32 + lane] * wA2;
              O[d][2] = O[d][2] * wB1 + sRedO[(slot * 64 + d * 4 + 2) * 32 + lane] * wB2;
              O[d][3] = O[d][3] * wB1 + sRedO[(slot * 64 + d * 4 + 3) * 32 + lane] * wB2;
            }
            lA = lA * wA1 + lA2 * wA2;
            lB = lB * wB1 + lB2 * wB2;
            mA = mxA; mB = mxB;
          }
        } else {
          if (warp >= 1) {
            const int slot = warp - 1;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              sRedO[(slot * 64 + d * 4 + 0) * 32 + lane] = O[d][0];
              sRedO[(slot * 64 + d * 4 + 1) * 32 + lane] = O[d][1];
              sRedO[(slot * 64 + d * 4 + 2) * 32 + lane] = O[d][2];
              sRedO[(slot * 64 + d * 4 + 3) * 32 + lane] = O[d][3];
            }
            sRedML[(slot * 4 + 0) * 32 + lane] = mA;
            sRedML[(slot * 4 + 1) * 32 + lane] = mB;
            sRedML[(slot * 4 + 2) * 32 + lane] = lA;
            sRedML[(slot * 4 + 3) * 32 + lane] = lB;
            do_write = false;
          }
          asm volatile("bar.sync 3, 128;" ::: "memory");
          if (warp == 0) {
            float mxA = mA, mxB = mB;
            for (int s = 0; s < 3; ++s) {
              mxA = fmaxf(mxA, sRedML[(s * 4 + 0) * 32 + lane]);
              mxB = fmaxf(mxB, sRedML[(s * 4 + 1) * 32 + lane]);
            }
            const float wA0 = (lA > 0.f) ? ex2_approx(mA - mxA) : 0.f;
            const float wB0 = (lB > 0.f) ? ex2_approx(mB - mxB) : 0.f;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              O[d][0] *= wA0; O[d][1] *= wA0;
              O[d][2] *= wB0; O[d][3] *= wB0;
            }
            lA *= wA0; lB *= wB0;
#pragma unroll 1
            for (int s = 0; s < 3; ++s) {
              const float lAk = sRedML[(s * 4 + 2) * 32 + lane];
              const float lBk = sRedML[(s * 4 + 3) * 32 + lane];
              const float wAk = (lAk > 0.f) ? ex2_approx(sRedML[(s * 4 + 0) * 32 + lane] - mxA) : 0.f;
              const float wBk = (lBk > 0.f) ? ex2_approx(sRedML[(s * 4 + 1) * 32 + lane] - mxB) : 0.f;
#pragma unroll
              for (int d = 0; d < 16; ++d) {
                O[d][0] = fmaf(sRedO[(s * 64 + d * 4 + 0) * 32 + lane], wAk, O[d][0]);
                O[d][1] = fmaf(sRedO[(s * 64 + d * 4 + 1) * 32 + lane], wAk, O[d][1]);
                O[d][2] = fmaf(sRedO[(s * 64 + d * 4 + 2) * 32 + lane], wBk, O[d][2]);
                O[d][3] = fmaf(sRedO[(s * 64 + d * 4 + 3) * 32 + lane], wBk, O[d][3]);
              }
              lA = fmaf(lAk, wAk, lA);
              lB = fmaf(lBk, wBk, lB);
            }
            mA = mxA; mB = mxB;
          }
        }
      }

      if (do_write) {
        const int h_id = sMisc[1];
        const int g_id = lane >> 2, q4 = lane & 3;
        const int r0 = my_q_warp * 16 + g_id, r1 = r0 + 8;
        const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
        const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
        const float lseA = (lA > 0.f) ? (mA + __log2f(lA)) : -INFINITY;
        const float lseB = (lB > 0.f) ? (mB + __log2f(lB)) : -INFINITY;
        if constexpr (SPLIT_KV) {
          const int sp_id = sMisc[7] >> 16;
          const size_t sp_rowbase = ((size_t)sp_id * H + h_id) * N + sMisc[2];
          float *o0 = split_out + (sp_rowbase + r0) * DIM;
          float *o1 = split_out + (sp_rowbase + r1) * DIM;
#pragma unroll
          for (int d = 0; d < 16; ++d) {
            int col = d * 8 + 2 * q4;
            if (r0 < qrows) { o0[col] = O[d][0] * invA; o0[col + 1] = O[d][1] * invA; }
            if (r1 < qrows) { o1[col] = O[d][2] * invB; o1[col + 1] = O[d][3] * invB; }
          }
          if (q4 == 0) {
            if (r0 < qrows) split_lse[sp_rowbase + r0] = lseA;
            if (r1 < qrows) split_lse[sp_rowbase + r1] = lseB;
          }
        } else {
          const size_t rowbase = (size_t)h_id * N + sMisc[2];
          uint16_t *o0 = out + (rowbase + r0) * DIM;
          uint16_t *o1 = out + (rowbase + r1) * DIM;
#pragma unroll
          for (int d = 0; d < 16; ++d) {
            int col = d * 8 + 2 * q4;
            if (r0 < qrows) *(uint32_t *)(o0 + col) = pack2_t<IS_BF16>(O[d][0] * invA, O[d][1] * invA);
            if (r1 < qrows) *(uint32_t *)(o1 + col) = pack2_t<IS_BF16>(O[d][2] * invB, O[d][3] * invB);
          }
          if (q4 == 0) {
            if (r0 < qrows) lse[rowbase + r0] = lseA;
            if (r1 < qrows) lse[rowbase + r1] = lseB;
          }
        }
      }
    }
  }
}

static bool g_attr_ws_f16_cg = false;
static bool g_attr_ws_bf16_cg = false;
static bool g_attr_ws_f16_ca = false;
static bool g_attr_ws_bf16_ca = false;
static bool g_attr_ws_sp_f16 = false;
static bool g_attr_ws_sp_bf16 = false;


// =========================================================================
// SM120 2-CTA/SM Balanced 4-Warp Double-Buffered K (QTILE=64, BN=64, 128T):
//   - 4 balanced warps (2 warps/SMSP at 2 CTAs/SM), up to 255 regs/thread, 0 spills!
//   - sK[2] (32 KiB) + sV[1] (16 KiB) + compact 32-clu cache + sGidx[64] = 49,984 B <= 50,176 B!
//   - All 4 warps issue cp.async in parallel (4x higher issue rate than 1 producer warp!)
//   - K[t+1] issued BEFORE QK[t] (hidden behind full QK+Softmax+PV ~4500 cyc -> 0 exposed wait!)
//   - Precomputed k_off[0..3] & v_addr[0..3] + ping-pong kc[2][4]/vc[2][4] + swz64_V + ex2_approx + PDL!
// =========================================================================
template <bool IS_BF16, bool USE_CA = false, bool SPLIT_KV = false>
__global__ __launch_bounds__(128, 2) void attn_kernel_sm120_q64_db(
    const uint16_t *__restrict__ q,
    const uint16_t *__restrict__ kp,
    const uint16_t *__restrict__ vp,
    const uint8_t *__restrict__ ub,
    const int *__restrict__ qperm,
    const int *__restrict__ k_off,
    uint16_t *__restrict__ out,
    float *__restrict__ lse,
    const int4 *__restrict__ tasks,
    int *__restrict__ counters,
    int H, int N, int CQ,
    const int *__restrict__ kv_lens,
    int split_kv = 1,
    float *__restrict__ split_out = nullptr,
    float *__restrict__ split_lse = nullptr) {
  extern __shared__ __align__(1024) char smem_raw[];
  uint16_t *sK = (uint16_t *)smem_raw;              // 2 x 8192 = 32,768 B (sK[0] aliased as sQ)
  uint16_t *sV = sK + 2 * KSTG;                     // 1 x 8192 = 16,384 B
  uint32_t *sUb = (uint32_t *)(sV + KSTG);          // 64 uint32_t = 256 B
  int *sCluSt = (int *)(sUb + 64);                  // 32 ints = 128 B
  int *sCluEnd = sCluSt + 32;                       // 32 ints = 128 B
  int *sGidx = sCluEnd + 32;                        // 64 ints = 256 B
  int *sMisc = sGidx + 64;                          // 16 ints = 64 B -> total 49,984 B <= 50,176 B!

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int mat = lane >> 3, r8 = lane & 7;

  if (tid == 0) {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
  }

  // Precompute constant SMEM base addresses ONCE per CTA (0 ALU inside KV mainloop!)
  const uint32_t sK0_u32 = (uint32_t)__cvta_generic_to_shared(sK);
  const uint32_t sV_u32  = (uint32_t)__cvta_generic_to_shared(sV);
  const int k_r0 = ((mat >> 1) << 3) + r8;
  const int k_c0 = mat & 1;
  const uint32_t k_off0 = (uint32_t)swz64(k_r0, 0 + k_c0) * 2u;
  const uint32_t k_off1 = (uint32_t)swz64(k_r0, 2 + k_c0) * 2u;
  const uint32_t k_off2 = (uint32_t)swz64(k_r0, 4 + k_c0) * 2u;
  const uint32_t k_off3 = (uint32_t)swz64(k_r0, 6 + k_c0) * 2u;
  const int v_r0 = ((mat & 1) << 3) + r8;
  const int v_c0 = mat >> 1;
  const uint32_t v_addr0 = sV_u32 + (uint32_t)swz64_V(v_r0, 0 + v_c0) * 2u;
  const uint32_t v_addr1 = sV_u32 + (uint32_t)swz64_V(v_r0, 2 + v_c0) * 2u;
  const uint32_t v_addr2 = sV_u32 + (uint32_t)swz64_V(v_r0, 4 + v_c0) * 2u;
  const uint32_t v_addr3 = sV_u32 + (uint32_t)swz64_V(v_r0, 6 + v_c0) * 2u;

  // Precompute cp.async swizzled destination offsets for this thread's 8 rows (u=0..7)
  const int ld_cc = tid & 15, ld_db = ld_cc >> 3, ld_c8 = ld_cc & 7, ld_r0 = tid >> 4;
  const uint32_t cpK_base = (uint32_t)(ld_db * KBLK + swz64(ld_r0, ld_c8)) * 2u;
  const uint32_t cpV_base0 = sV_u32 + (uint32_t)(ld_db * KBLK + swz64_V(ld_r0, ld_c8)) * 2u;
  const uint32_t cpV_base1 = sV_u32 + (uint32_t)(ld_db * KBLK + swz64_V(ld_r0 + 8, ld_c8)) * 2u;

  while (true) {
    __syncthreads();
    if (tid == 0) {
      int ti = atomicAdd(&counters[1], 1);
      sMisc[0] = ti;
      if (ti < counters[0]) {
        int4 tk = tasks[ti];
        const int h_id = SPLIT_KV ? (tk.x & 0xffff) : tk.x;
        const int sp_id = SPLIT_KV ? (tk.x >> 16) : 0;
        sMisc[1] = h_id;
        sMisc[2] = tk.z;
        sMisc[3] = tk.w;
        int kl = kv_lens[(size_t)h_id * CQ + tk.y];
        int ntiles = (kl + BN - 1) / BN;
        int t_beg = SPLIT_KV ? ((ntiles * sp_id) / split_kv) : 0;
        int t_end = SPLIT_KV ? ((ntiles * (sp_id + 1)) / split_kv) : ntiles;
        sMisc[4] = kl;
        sMisc[5] = t_beg;
        sMisc[6] = tk.y;
        sMisc[7] = (sp_id << 16) | (t_end - t_beg);
      }
    }
    __syncthreads();
    if (sMisc[0] >= counters[0]) break;

    const int h = sMisc[1];
    const int qstart = sMisc[2];
    const int qrows = sMisc[3];
    const int kvlen = sMisc[4];
    const int t_beg = sMisc[5];
    const int qc = sMisc[6];
    const int nt_loc = sMisc[7] & 0xffff;

    if (kvlen == 0 || nt_loc <= 0) {
      if constexpr (SPLIT_KV) {
        const int sp_id = sMisc[7] >> 16;
        const size_t sp_rowbase = ((size_t)sp_id * H + h) * N + qstart;
        for (int i = tid; i < qrows * DIM; i += 128) {
          int r = i >> 7, cidx = i & 127;
          split_out[(sp_rowbase + r) * DIM + cidx] = 0.f;
        }
        for (int r = tid; r < qrows; r += 128)
          split_lse[sp_rowbase + r] = -INFINITY;
      } else {
        const size_t rowbase = (size_t)h * N + qstart;
        for (int i = tid; i < qrows * 64; i += 128) {
          int r = i >> 6, cidx = i & 63;
          ((uint32_t *)(out + (rowbase + r) * DIM))[cidx] = 0u;
        }
        for (int r = tid; r < qrows; r += 128)
          lse[rowbase + r] = -INFINITY;
      }
      continue;
    }

    // 1. Load Q into sK[0] (4 warps in parallel = 8 cp16/thread) + load sUb[0..63]
    {
      const size_t rowbase = (size_t)h * N + qstart;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        int r = u * 8 + ld_r0;
        int rr = (r < qrows) ? r : 0;
        int orig = qperm[rowbase + rr];
        const uint16_t *src = q + ((size_t)h * N + orig) * DIM + ld_cc * 8;
        cp16(sK0_u32 + cpK_base + (uint32_t)(u * 8 * 64 * 2), src, (r < qrows) ? 16 : 0);
      }
      cp_commit();
      if (tid < 64) {
        sUb[tid] = ((const uint32_t *)ub)[((size_t)h * CQ + qc) * 64 + tid];
      }
      cp_wait<0>();
      __syncthreads();
    }

    const bool warp_active = (warp * 16 < qrows);
    uint32_t Qf[8][4];
    if (warp_active) {
      const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
      const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
      for (int k8 = 0; k8 < 8; ++k8) {
        ldmatrix_x4(Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3],
                    (uint32_t)__cvta_generic_to_shared(
                        sK + (k8 >> 2) * KBLK + swz64(qrow_w, (k8 & 3) * 2 + qcol_off)));
      }
    }

    // Warp 0 state for 32-cluster streaming cache (lives in warp 0 registers across tiles!)
    const int *koh = k_off + (size_t)h * (CKC + 1);
    int c_cur = 0, cum_end = 0, c_idx = 0;
    auto fill_gidx_w0 = [&](int tile_base) {
      if (warp != 0) return;
      int tile_end = tile_base + BN;
      if (tile_end > kvlen) tile_end = kvlen;
      int t0 = tile_base + lane, t1 = tile_base + lane + 32;
      int g0, g1;
      if (tile_end <= cum_end) {
        while (c_idx < 31 && sCluEnd[c_idx] <= tile_base) ++c_idx;
        if (tile_end <= sCluEnd[c_idx]) {
          const int st = sCluSt[c_idx];
          g0 = (t0 < kvlen) ? (st + t0 * DIM) : -1;
          g1 = (t1 < kvlen) ? (st + t1 * DIM) : -1;
        } else {
          g0 = (t0 < kvlen) ? (sCluSt[bsearch_clu32_ws(sCluEnd, t0)] + t0 * DIM) : -1;
          g1 = (t1 < kvlen) ? (sCluSt[bsearch_clu32_ws(sCluEnd, t1)] + t1 * DIM) : -1;
        }
      } else {
        int cur_end = cum_end;
        g0 = (t0 < cur_end) ? (sCluSt[bsearch_clu32_ws(sCluEnd, t0)] + t0 * DIM) : -1;
        g1 = (t1 < cur_end) ? (sCluSt[bsearch_clu32_ws(sCluEnd, t1)] + t1 * DIM) : -1;
        while (cum_end < tile_end) {
          int prev_end = cum_end;
          refill_clu32_warp_ws(lane, sUb, koh, sCluSt, sCluEnd, c_cur, cum_end);
          c_idx = 0;
          if (t0 >= prev_end && t0 < cum_end && t0 < kvlen)
            g0 = sCluSt[bsearch_clu32_ws(sCluEnd, t0)] + t0 * DIM;
          if (t1 >= prev_end && t1 < cum_end && t1 < kvlen)
            g1 = sCluSt[bsearch_clu32_ws(sCluEnd, t1)] + t1 * DIM;
        }
      }
      sGidx[lane] = g0;
      sGidx[lane + 32] = g1;
    };

    if constexpr (SPLIT_KV) {
      if (warp == 0) {
        const int skip_to = t_beg * BN;
        while (cum_end <= skip_to && cum_end < kvlen) {
          refill_clu32_warp_ws(lane, sUb, koh, sCluSt, sCluEnd, c_cur, cum_end);
          c_idx = 0;
        }
      }
    }

    // Compute sGidx for tile 0 while warps 1..3 finish Qf ldmatrix!
    fill_gidx_w0(t_beg * BN);
    __syncthreads();  // sK[0] free from Qf, sGidx[0] ready!

    const uint16_t *kbase = kp + (size_t)h * N * DIM + ld_cc * 8;
    const uint16_t *vbase = vp + (size_t)h * N * DIM + ld_cc * 8;

    // Issue K[0] into sK[0] and V[0] into sV
    {
      int g0[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) g0[u] = sGidx[u * 8 + ld_r0];
      const bool full0 = ((t_beg + 1) * BN <= kvlen);
      if (full0) {
#pragma unroll
        for (int u = 0; u < 8; ++u)
          cp16_full_t<USE_CA>(sK0_u32 + cpK_base + (uint32_t)(u * 8 * 64 * 2), kbase + (size_t)g0[u]);
        cp_commit();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const uint32_t dst = ((u & 1) ? cpV_base1 : cpV_base0) + (uint32_t)((u >> 1) * 16 * 64 * 2);
          cp16_full_t<USE_CA>(dst, vbase + (size_t)g0[u]);
        }
        cp_commit();
      } else {
#pragma unroll
        for (int u = 0; u < 8; ++u)
          cp16_t<USE_CA>(sK0_u32 + cpK_base + (uint32_t)(u * 8 * 64 * 2),
                         kbase + (g0[u] >= 0 ? (size_t)g0[u] : 0), g0[u] >= 0 ? 16 : 0);
        cp_commit();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const uint32_t dst = ((u & 1) ? cpV_base1 : cpV_base0) + (uint32_t)((u >> 1) * 16 * 64 * 2);
          cp16_t<USE_CA>(dst, vbase + (g0[u] >= 0 ? (size_t)g0[u] : 0), g0[u] >= 0 ? 16 : 0);
        }
        cp_commit();
      }
      cp_wait<1>();  // Wait ONLY for K[0]; V[0] keeps flying!
      __syncthreads();
      if (nt_loc >= 2) {
        fill_gidx_w0((t_beg + 1) * BN);
        __syncthreads();
      }
    }

    const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;
    float O[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
    }
    float mA = -INFINITY, mB = -INFINITY;
    float lA = 0.f, lB = 0.f;

#pragma unroll 1
    for (int lt = 0; lt < nt_loc; ++lt) {
      const int s = lt & 1;
      const int ns = s ^ 1;
      int gn[8];

      // 1. Issue K[lt+1] into sK[ns] BEFORE QK[lt] -> hides behind ALL of QK + Softmax + PV (~4500 cyc!)
      if (lt + 1 < nt_loc) {
        const uint32_t dstK = sK0_u32 + (uint32_t)(ns * KSTG * 2) + cpK_base;
#pragma unroll
        for (int u = 0; u < 8; ++u) gn[u] = sGidx[u * 8 + ld_r0];
        if ((t_beg + lt + 2) * BN <= kvlen) {
#pragma unroll
          for (int u = 0; u < 8; ++u)
            cp16_full_t<USE_CA>(dstK + (uint32_t)(u * 8 * 64 * 2), kbase + (size_t)gn[u]);
        } else {
#pragma unroll
          for (int u = 0; u < 8; ++u)
            cp16_t<USE_CA>(dstK + (uint32_t)(u * 8 * 64 * 2),
                           kbase + (gn[u] >= 0 ? (size_t)gn[u] : 0), gn[u] >= 0 ? 16 : 0);
        }
        cp_commit();
      }

      // 2. QK[lt] on sK[s] (precomputed addresses, ping-pong kc[2][4], ZERO swizzle ALU!)
      float S[8][4];
      if (warp_active) {
        const uint32_t sKs_u32 = sK0_u32 + (uint32_t)(s * KSTG * 2);
        const uint32_t ka0 = sKs_u32 + k_off0;
        const uint32_t ka1 = sKs_u32 + k_off1;
        const uint32_t ka2 = sKs_u32 + k_off2;
        const uint32_t ka3 = sKs_u32 + k_off3;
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
            const uint32_t kbase_n = ((nk8 & 3) == 0) ? ka0 : (((nk8 & 3) == 1) ? ka1 : (((nk8 & 3) == 2) ? ka2 : ka3));
            const uint32_t kimm_n = (uint32_t)((nk8 >> 2) * (KBLK * 2) + nn16 * (16 * 64 * 2));
            ldmatrix_x4(kc[nxt][0], kc[nxt][1], kc[nxt][2], kc[nxt][3], kbase_n + kimm_n);
          }
          mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                      Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kc[cur][0], kc[cur][1]);
          mma_m16n8k16_f32_t<IS_BF16>(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                      Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kc[cur][2], kc[cur][3]);
        }

        // 3. Online Softmax (ex2_approx, in-place Pf over S[0..3])
        const int valid = kvlen - (t_beg + lt) * BN;
        if (valid < BN) {
          const int q4 = lane & 3;
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            int col0 = n * 8 + 2 * q4;
            if (col0 >= valid) { S[n][0] = -INFINITY; S[n][2] = -INFINITY; }
            if (col0 + 1 >= valid) { S[n][1] = -INFINITY; S[n][3] = -INFINITY; }
          }
        }
        float ra = -INFINITY, rb = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
          rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
        }
        ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
        rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
        ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
        rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

        const float tmA = ra * qk_scale, tmB = rb * qk_scale;
        const float nmA = (tmA > mA) ? (tmA + MMARGIN) : mA;
        const float nmB = (tmB > mB) ? (tmB + MMARGIN) : mB;
        if (lt > 0) {
          const float cA = (mA == nmA) ? 1.0f : ex2_approx(mA - nmA);
          const float cB = (mB == nmB) ? 1.0f : ex2_approx(mB - nmB);
          if (__any_sync(FULLM, (cA != 1.0f) | (cB != 1.0f))) {
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              O[d][0] *= cA; O[d][1] *= cA;
              O[d][2] *= cB; O[d][3] *= cB;
            }
            lA *= cA;
            lB *= cB;
          }
        }
        mA = nmA;
        mB = nmB;

        float sa = 0.f, sb = 0.f;
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
          float e0 = ex2_approx(fmaf(S[2 * k16][0], qk_scale, -nmA));
          float e1 = ex2_approx(fmaf(S[2 * k16][1], qk_scale, -nmA));
          float e2 = ex2_approx(fmaf(S[2 * k16][2], qk_scale, -nmB));
          float e3 = ex2_approx(fmaf(S[2 * k16][3], qk_scale, -nmB));
          float e4 = ex2_approx(fmaf(S[2 * k16 + 1][0], qk_scale, -nmA));
          float e5 = ex2_approx(fmaf(S[2 * k16 + 1][1], qk_scale, -nmA));
          float e6 = ex2_approx(fmaf(S[2 * k16 + 1][2], qk_scale, -nmB));
          float e7 = ex2_approx(fmaf(S[2 * k16 + 1][3], qk_scale, -nmB));
          sa += (e0 + e1) + (e4 + e5);
          sb += (e2 + e3) + (e6 + e7);
          S[k16][0] = __uint_as_float(pack2_t<IS_BF16>(e0, e1));
          S[k16][1] = __uint_as_float(pack2_t<IS_BF16>(e2, e3));
          S[k16][2] = __uint_as_float(pack2_t<IS_BF16>(e4, e5));
          S[k16][3] = __uint_as_float(pack2_t<IS_BF16>(e6, e7));
        }
        sa += __shfl_xor_sync(FULLM, sa, 1);
        sb += __shfl_xor_sync(FULLM, sb, 1);
        sa += __shfl_xor_sync(FULLM, sa, 2);
        sb += __shfl_xor_sync(FULLM, sb, 2);
        lA += sa;
        lB += sb;
      }

      // 4. Wait ONLY for V[lt] (K[lt+1] keeps flying!)
      if (lt + 1 < nt_loc) cp_wait<1>();
      else cp_wait<0>();
      __syncthreads();  // BAR #1

      // 5. PV[lt] on sV (swz64_V 0-bank-conflict, precomputed v_addr0..3, ping-pong vc[2][4])
      if (warp_active) {
        uint32_t vc[2][4];
        ldmatrix_x4_trans(vc[0][0], vc[0][1], vc[0][2], vc[0][3], v_addr0);
#pragma unroll
        for (int idx = 0; idx < 32; ++idx) {
          const int cur = idx & 1, nxt = cur ^ 1;
          const int k16 = idx >> 3, d16 = idx & 7;
          if (idx + 1 < 32) {
            const int nk16 = (idx + 1) >> 3, nd16 = (idx + 1) & 7;
            const uint32_t vbase_n = ((nd16 & 3) == 0) ? v_addr0 : (((nd16 & 3) == 1) ? v_addr1 : (((nd16 & 3) == 2) ? v_addr2 : v_addr3));
            const uint32_t vimm_n = (uint32_t)((nd16 >> 2) * (KBLK * 2) + nk16 * (16 * 64 * 2));
            ldmatrix_x4_trans(vc[nxt][0], vc[nxt][1], vc[nxt][2], vc[nxt][3], vbase_n + vimm_n);
          }
          const uint32_t p0 = __float_as_uint(S[k16][0]), p1 = __float_as_uint(S[k16][1]);
          const uint32_t p2 = __float_as_uint(S[k16][2]), p3 = __float_as_uint(S[k16][3]);
          mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                      p0, p1, p2, p3, vc[cur][0], vc[cur][1]);
          mma_m16n8k16_f32_t<IS_BF16>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                      p0, p1, p2, p3, vc[cur][2], vc[cur][3]);
        }
      }

      // 6. Issue V[lt+1] from register gn[0..7], compute sGidx[lt+2] in warp 0, wait K[lt+1] (already landed!)
      if (lt + 1 < nt_loc) {
        __syncthreads();  // BAR #2: sV & sK[s] free
        if ((t_beg + lt + 2) * BN <= kvlen) {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const uint32_t dst = ((u & 1) ? cpV_base1 : cpV_base0) + (uint32_t)((u >> 1) * 16 * 64 * 2);
            cp16_full_t<USE_CA>(dst, vbase + (size_t)gn[u]);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const uint32_t dst = ((u & 1) ? cpV_base1 : cpV_base0) + (uint32_t)((u >> 1) * 16 * 64 * 2);
            cp16_t<USE_CA>(dst, vbase + (gn[u] >= 0 ? (size_t)gn[u] : 0), gn[u] >= 0 ? 16 : 0);
          }
        }
        cp_commit();
        if (lt + 2 < nt_loc) fill_gidx_w0((t_beg + lt + 2) * BN);
        cp_wait<1>();  // K[lt+1] landed ~4000 cyc ago!
        __syncthreads();  // BAR #3: K[lt+1] & sGidx[lt+2] visible
      }
    }

    if (warp_active) {
      const int g_id = lane >> 2, q4 = lane & 3;
      const int r0 = warp * 16 + g_id, r1 = r0 + 8;
      const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
      const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
      const float lseA = (lA > 0.f) ? (mA + __log2f(lA)) : -INFINITY;
      const float lseB = (lB > 0.f) ? (mB + __log2f(lB)) : -INFINITY;
      if constexpr (SPLIT_KV) {
        const int sp_id = sMisc[7] >> 16;
        const size_t sp_rowbase = ((size_t)sp_id * H + h) * N + qstart;
        float *o0 = split_out + (sp_rowbase + r0) * DIM;
        float *o1 = split_out + (sp_rowbase + r1) * DIM;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          int col = d * 8 + 2 * q4;
          if (r0 < qrows) { o0[col] = O[d][0] * invA; o0[col + 1] = O[d][1] * invA; }
          if (r1 < qrows) { o1[col] = O[d][2] * invB; o1[col + 1] = O[d][3] * invB; }
        }
        if (q4 == 0) {
          if (r0 < qrows) split_lse[sp_rowbase + r0] = lseA;
          if (r1 < qrows) split_lse[sp_rowbase + r1] = lseB;
        }
      } else {
        const size_t rowbase = (size_t)h * N + qstart;
        uint16_t *o0 = out + (rowbase + r0) * DIM;
        uint16_t *o1 = out + (rowbase + r1) * DIM;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          int col = d * 8 + 2 * q4;
          if (r0 < qrows) *(uint32_t *)(o0 + col) = pack2_t<IS_BF16>(O[d][0] * invA, O[d][1] * invA);
          if (r1 < qrows) *(uint32_t *)(o1 + col) = pack2_t<IS_BF16>(O[d][2] * invB, O[d][3] * invB);
        }
        if (q4 == 0) {
          if (r0 < qrows) lse[rowbase + r0] = lseA;
          if (r1 < qrows) lse[rowbase + r1] = lseB;
        }
      }
    }
  }
}

static bool g_attr_db_f16_cg = false;
static bool g_attr_db_bf16_cg = false;
static bool g_attr_db_f16_ca = false;
static bool g_attr_db_bf16_ca = false;
static bool g_attr_db_sp_f16 = false;
static bool g_attr_db_sp_bf16 = false;

static bool g_attr_bf16 = false;
static bool g_attr_q64_f16_cg = false;
static bool g_attr_q64_bf16_cg = false;
static bool g_attr_q64_f16_ca = false;
static bool g_attr_q64_bf16_ca = false;
static bool g_attr_sort = false;

void launch_cluster_attn(const void *q, const void *kp, const void *vp, const void *ub,
                         const void *qperm, void *out, void *lse, const void *qsz,
                         const void *ksz, int H, int N, int CQ, int *ws,
                         bool rebuild_plan, bool is_bf16, cudaStream_t stream) {
  if (g_nsm == 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, dev);
  }
  const char *mode_env = getenv("T2T_ATTN_MODE");
  const bool use_q128_pp = (mode_env && strcmp(mode_env, "q128_pp") == 0);
  const bool use_q128_db = (mode_env && strcmp(mode_env, "q128_db") == 0);
  const bool use_q64_sync = (mode_env && strcmp(mode_env, "q64_sync") == 0);
  const bool use_q64_db = (mode_env && strcmp(mode_env, "q64_db") == 0);
  const bool use_q64_ws = !use_q128_db && !use_q128_pp && !use_q64_sync && !use_q64_db;
  const bool use_q64 = use_q64_db || use_q64_ws || use_q64_sync;
  const char *ca_env = getenv("T2T_CP_CA");
  const bool use_ca = (ca_env && strcmp(ca_env, "1") == 0);

  int split_kv = 1;
  if (use_q64 && (long)H * N <= 65536L) {
    const char *sk_env = getenv("T2T_SPLIT_KV");
    split_kv = sk_env ? atoi(sk_env) : 1;
    if (split_kv < 1) split_kv = 1;
    if (split_kv > 4) split_kv = 4;
  }

  int *k_off = ws;
  int *counters = ws + (size_t)H * (CKC + 1);
  long toff = ((long)H * (CKC + 1) + 4 + 3) & ~3L;
  const long split_mult = ((long)H * N <= 65536L) ? 4L : 1L;
  const long max_tasks = split_mult * (long)H * (CQ + (N + 63) / 64 + 1);
  int4 *tasks = (int4 *)(ws + toff);
  int4 *tasks_tmp = (int4 *)(ws + toff + 4 * max_tasks);
  int *kv_lens = ws + toff + 8 * max_tasks;

  const char *glpt_env = getenv("T2T_GLOBAL_LPT");
  const bool use_global_lpt = glpt_env ? (strcmp(glpt_env, "1") == 0) : ((long)H * N <= 250000L);
  if (rebuild_plan) {
    cudaMemsetAsync(counters, 0, 3 * sizeof(int), stream);
    selected_kv_lengths_kernel<<<dim3((CQ + 7) / 8, H), 256, 0, stream>>>(
        (const int *)qsz, (const int *)ksz, (const uint32_t *)ub, kv_lens, CQ);
    int4 *plan_dst = use_global_lpt ? tasks_tmp : tasks;
    if (use_q64) {
      plan_kernel<Q64_QT><<<H, 256, 0, stream>>>(
          (const int *)qsz, (const int *)ksz, H, N, CQ, k_off, plan_dst, counters, kv_lens, split_kv);
    } else {
      plan_kernel<QTILE><<<H, 256, 0, stream>>>(
          (const int *)qsz, (const int *)ksz, H, N, CQ, k_off, plan_dst, counters, kv_lens, 1);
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

  if (use_q64 && split_kv > 1) {
    static float *g_split_out = nullptr;
    static float *g_split_lse = nullptr;
    static size_t g_split_rows = 0;
    static bool g_attr_sp_bf16 = false;
    static bool g_attr_sp_f16 = false;
    const size_t need_rows = (size_t)split_kv * H * N;
    if (need_rows > g_split_rows) {
      if (g_split_out) cudaFree(g_split_out);
      if (g_split_lse) cudaFree(g_split_lse);
      cudaMalloc(&g_split_out, need_rows * DIM * sizeof(float));
      cudaMalloc(&g_split_lse, need_rows * sizeof(float));
      g_split_rows = need_rows;
    }
    if (use_q64_db) {
      const int smem_db = (3 * KSTG) * (int)sizeof(uint16_t) +
                          (64 + 32 + 32 + 64 + 16) * (int)sizeof(int);
      if (is_bf16) {
        if (!g_attr_db_sp_bf16) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_db<true, false, true>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, smem_db);
          g_attr_db_sp_bf16 = true;
        }
        attn_kernel_sm120_q64_db<true, false, true><<<g_nsm * 2, 128, smem_db, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens,
            split_kv, g_split_out, g_split_lse);
        splitkv_merge_kernel<true><<<dim3((N + 3) / 4, H), 128, 0, stream>>>(
            g_split_out, g_split_lse, (uint16_t *)out, (float *)lse, H, N, split_kv);
      } else {
        if (!g_attr_db_sp_f16) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_db<false, false, true>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, smem_db);
          g_attr_db_sp_f16 = true;
        }
        attn_kernel_sm120_q64_db<false, false, true><<<g_nsm * 2, 128, smem_db, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens,
            split_kv, g_split_out, g_split_lse);
        splitkv_merge_kernel<false><<<dim3((N + 3) / 4, H), 128, 0, stream>>>(
            g_split_out, g_split_lse, (uint16_t *)out, (float *)lse, H, N, split_kv);
      }
    } else if (use_q64_ws) {
      const int smem_ws = (3 * KSTG) * (int)sizeof(uint16_t) +
                          (64 + 32 + 32) * (int)sizeof(int) +
                          8 * (int)sizeof(uint64_t) + 12 * (int)sizeof(int);
      if (is_bf16) {
        if (!g_attr_ws_sp_bf16) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_ws<true, false, true>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, smem_ws);
          g_attr_ws_sp_bf16 = true;
        }
        attn_kernel_sm120_q64_ws<true, false, true><<<g_nsm * 2, WS_THREADS, smem_ws, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens,
            split_kv, g_split_out, g_split_lse);
        splitkv_merge_kernel<true><<<dim3((N + 3) / 4, H), 128, 0, stream>>>(
            g_split_out, g_split_lse, (uint16_t *)out, (float *)lse, H, N, split_kv);
      } else {
        if (!g_attr_ws_sp_f16) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_ws<false, false, true>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, smem_ws);
          g_attr_ws_sp_f16 = true;
        }
        attn_kernel_sm120_q64_ws<false, false, true><<<g_nsm * 2, WS_THREADS, smem_ws, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens,
            split_kv, g_split_out, g_split_lse);
        splitkv_merge_kernel<false><<<dim3((N + 3) / 4, H), 128, 0, stream>>>(
            g_split_out, g_split_lse, (uint16_t *)out, (float *)lse, H, N, split_kv);
      }
    } else {
      const int smem64 = (2 * Q64_KSTG) * (int)sizeof(uint16_t) +
                         (128 + 16 + 8 + 1024 + 1025) * (int)sizeof(int);
      if (is_bf16) {
        if (!g_attr_sp_bf16) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_2cta<true, false, true>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, smem64);
          g_attr_sp_bf16 = true;
        }
        attn_kernel_sm120_q64_2cta<true, false, true><<<g_nsm * 2, Q64_THREADS, smem64, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens,
            split_kv, g_split_out, g_split_lse);
        splitkv_merge_kernel<true><<<dim3((N + 3) / 4, H), 128, 0, stream>>>(
            g_split_out, g_split_lse, (uint16_t *)out, (float *)lse, H, N, split_kv);
      } else {
        if (!g_attr_sp_f16) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_2cta<false, false, true>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, smem64);
          g_attr_sp_f16 = true;
        }
        attn_kernel_sm120_q64_2cta<false, false, true><<<g_nsm * 2, Q64_THREADS, smem64, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens,
            split_kv, g_split_out, g_split_lse);
        splitkv_merge_kernel<false><<<dim3((N + 3) / 4, H), 128, 0, stream>>>(
            g_split_out, g_split_lse, (uint16_t *)out, (float *)lse, H, N, split_kv);
      }
    }
  } else if (use_q64_db) {
    const int smem_db = (3 * KSTG) * (int)sizeof(uint16_t) +
                        (64 + 32 + 32 + 64 + 16) * (int)sizeof(int);
    if (is_bf16) {
      if (use_ca) {
        if (!g_attr_db_bf16_ca) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_db<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_db);
          g_attr_db_bf16_ca = true;
        }
        attn_kernel_sm120_q64_db<true, true><<<g_nsm * 2, 128, smem_db, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      } else {
        if (!g_attr_db_bf16_cg) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_db<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_db);
          g_attr_db_bf16_cg = true;
        }
        attn_kernel_sm120_q64_db<true, false><<<g_nsm * 2, 128, smem_db, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      }
    } else {
      if (use_ca) {
        if (!g_attr_db_f16_ca) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_db<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_db);
          g_attr_db_f16_ca = true;
        }
        attn_kernel_sm120_q64_db<false, true><<<g_nsm * 2, 128, smem_db, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      } else {
        if (!g_attr_db_f16_cg) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_db<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_db);
          g_attr_db_f16_cg = true;
        }
        attn_kernel_sm120_q64_db<false, false><<<g_nsm * 2, 128, smem_db, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      }
    }
  } else if (use_q64_ws) {
    const int smem_ws = (3 * KSTG) * (int)sizeof(uint16_t) +
                        (64 + 32 + 32) * (int)sizeof(int) +
                        8 * (int)sizeof(uint64_t) + 12 * (int)sizeof(int);
    if (is_bf16) {
      if (use_ca) {
        if (!g_attr_ws_bf16_ca) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_ws<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_ws);
          g_attr_ws_bf16_ca = true;
        }
        attn_kernel_sm120_q64_ws<true, true><<<g_nsm * 2, WS_THREADS, smem_ws, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      } else {
        if (!g_attr_ws_bf16_cg) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_ws<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_ws);
          g_attr_ws_bf16_cg = true;
        }
        attn_kernel_sm120_q64_ws<true, false><<<g_nsm * 2, WS_THREADS, smem_ws, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      }
    } else {
      if (use_ca) {
        if (!g_attr_ws_f16_ca) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_ws<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_ws);
          g_attr_ws_f16_ca = true;
        }
        attn_kernel_sm120_q64_ws<false, true><<<g_nsm * 2, WS_THREADS, smem_ws, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      } else {
        if (!g_attr_ws_f16_cg) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_ws<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_ws);
          g_attr_ws_f16_cg = true;
        }
        attn_kernel_sm120_q64_ws<false, false><<<g_nsm * 2, WS_THREADS, smem_ws, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      }
    }
  } else if (use_q64) {
    const int smem64 = (2 * Q64_KSTG) * (int)sizeof(uint16_t) +
                       (128 + 16 + 8 + 1024 + 1025) * (int)sizeof(int);
    if (is_bf16) {
      if (use_ca) {
        if (!g_attr_q64_bf16_ca) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_2cta<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem64);
          g_attr_q64_bf16_ca = true;
        }
        attn_kernel_sm120_q64_2cta<true, true><<<g_nsm * 2, Q64_THREADS, smem64, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      } else {
        if (!g_attr_q64_bf16_cg) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_2cta<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem64);
          g_attr_q64_bf16_cg = true;
        }
        attn_kernel_sm120_q64_2cta<true, false><<<g_nsm * 2, Q64_THREADS, smem64, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      }
    } else {
      if (use_ca) {
        if (!g_attr_q64_f16_ca) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_2cta<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem64);
          g_attr_q64_f16_ca = true;
        }
        attn_kernel_sm120_q64_2cta<false, true><<<g_nsm * 2, Q64_THREADS, smem64, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      } else {
        if (!g_attr_q64_f16_cg) {
          cudaFuncSetAttribute(attn_kernel_sm120_q64_2cta<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem64);
          g_attr_q64_f16_cg = true;
        }
        attn_kernel_sm120_q64_2cta<false, false><<<g_nsm * 2, Q64_THREADS, smem64, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      }
    }
  } else if (use_q128_db) {
    static bool g_attr_q128db_bf16_cg = false;
    static bool g_attr_q128db_bf16_ca = false;
    static bool g_attr_q128db_f16_cg = false;
    static bool g_attr_q128db_f16_ca = false;
    const int smem128 = (4 * Q64_KSTG) * (int)sizeof(uint16_t) +
                        (128 + 16 + 8 + 1024 + 1025) * (int)sizeof(int);
    if (is_bf16) {
      if (use_ca) {
        if (!g_attr_q128db_bf16_ca) {
          cudaFuncSetAttribute(attn_kernel_sm120_q128_8w_db<true, true>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, smem128);
          g_attr_q128db_bf16_ca = true;
        }
        attn_kernel_sm120_q128_8w_db<true, true><<<g_nsm, NTHREADS, smem128, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      } else {
        if (!g_attr_q128db_bf16_cg) {
          cudaFuncSetAttribute(attn_kernel_sm120_q128_8w_db<true, false>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, smem128);
          g_attr_q128db_bf16_cg = true;
        }
        attn_kernel_sm120_q128_8w_db<true, false><<<g_nsm, NTHREADS, smem128, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      }
    } else {
      if (use_ca) {
        if (!g_attr_q128db_f16_ca) {
          cudaFuncSetAttribute(attn_kernel_sm120_q128_8w_db<false, true>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, smem128);
          g_attr_q128db_f16_ca = true;
        }
        attn_kernel_sm120_q128_8w_db<false, true><<<g_nsm, NTHREADS, smem128, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      } else {
        if (!g_attr_q128db_f16_cg) {
          cudaFuncSetAttribute(attn_kernel_sm120_q128_8w_db<false, false>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, smem128);
          g_attr_q128db_f16_cg = true;
        }
        attn_kernel_sm120_q128_8w_db<false, false><<<g_nsm, NTHREADS, smem128, stream>>>(
            (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
            (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
      }
    }
  } else {
    const int smem = (2 * NSTAGE * KSTG) * (int)sizeof(uint16_t) +
                     (128 + 16 + 8 + 1024 + 1025) * (int)sizeof(int);
    if (is_bf16 && !g_attr_bf16) {
      cudaFuncSetAttribute(attn_kernel_sm120_pp<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      g_attr_bf16 = true;
    } else if (!is_bf16 && !g_attr_f16) {
      cudaFuncSetAttribute(attn_kernel_sm120_pp<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      g_attr_f16 = true;
    }
    if (is_bf16) {
      attn_kernel_sm120_pp<true><<<g_nsm, NTHREADS, smem, stream>>>(
          (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
          (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
    } else {
      attn_kernel_sm120_pp<false><<<g_nsm, NTHREADS, smem, stream>>>(
          (const uint16_t *)q, (const uint16_t *)kp, (const uint16_t *)vp, (const uint8_t *)ub,
          (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
    }
  }
}

// ---- SM120 tail residual + exact merge + MAGI-2 sink (BF16/FP16) ---------
// Note: QU, cks, sumv remain FP16 (exact low-rank & vsum precision), while attn_out & out are T (BF16 or FP16)!
#define TAIL_Q 64
#define TAIL_C 64
#define TAIL_T 128
#define TAIL_MARGIN 3.0f
#define TAIL_PITCH 136
// Alternating sC[2] (8 KiB) + sV[1] (16 KiB) + sMask[2] (1 KiB) + sCnt[2] (0.5 KiB) = 25.5 KiB -> 3 CTAs/SM!
#define TAIL_CENTROID_SMEM \
  (2 * TAIL_C * 32 * (int)sizeof(half) + TAIL_C * 128 * (int)sizeof(half) + \
   2 * TAIL_Q * (int)sizeof(unsigned long long) + 2 * TAIL_C * (int)sizeof(float))
#define TAIL_MERGE_SMEM (TAIL_Q * TAIL_PITCH * (int)sizeof(uint16_t))
#define TAIL_STAGE_SMEM \
  (TAIL_CENTROID_SMEM > TAIL_MERGE_SMEM ? TAIL_CENTROID_SMEM : TAIL_MERGE_SMEM)

#define TAIL128_Q 128
#define TAIL128_T 256
#define TAIL128_CENTROID_SMEM \
  (2 * TAIL_C * 32 * (int)sizeof(half) + 2 * TAIL_C * 128 * (int)sizeof(half) + \
   2 * TAIL128_Q * (int)sizeof(unsigned long long) + 2 * TAIL_C * (int)sizeof(float))
#define TAIL128_MERGE_SMEM (TAIL128_Q * TAIL_PITCH * (int)sizeof(uint16_t))
#define TAIL128_STAGE_SMEM \
  (TAIL128_CENTROID_SMEM > TAIL128_MERGE_SMEM ? TAIL128_CENTROID_SMEM : TAIL128_MERGE_SMEM)

// 3-CTA/SM (12 warps/SM, 26.5 KiB SMEM, <=168 regs, 0 spill) split sC/sV cp.async tail_mma!
template <bool IS_BF16, bool USE_CA>
__global__ __launch_bounds__(TAIL_T, 3) void tail_mma_sm120_kernel(
    const uint16_t *__restrict__ attn_out,
    const float *__restrict__ attn_lse,
    const half *__restrict__ QU,
    const half *__restrict__ cks,
    const half *__restrict__ sumv,
    const int *__restrict__ ksz,
    const uint8_t *__restrict__ ub,
    const int *__restrict__ qlab,
    const int *__restrict__ qperm,
    const float *__restrict__ lam_s,
    const float *__restrict__ tailw_ptr,
    const float *__restrict__ sinks,
    uint16_t *__restrict__ out,
    int N, int CQ) {
  __shared__ int sOrig[TAIL_Q];
  __shared__ int sLabel[TAIL_Q];
  extern __shared__ __align__(1024) char tail_stage_raw[];
  half *sC = (half *)tail_stage_raw;                                      // 8 KiB (2 x 64 x 32)
  half *sV = sC + 2 * TAIL_C * 32;                                        // 16 KiB (1 x 64 x 128)
  unsigned long long *sMask = (unsigned long long *)(sV + TAIL_C * 128);  // 1 KiB (2 x 64)
  float *sCnt = (float *)(sMask + 2 * TAIL_Q);                            // 0.5 KiB (2 x 64)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;
  const int h = blockIdx.y;
  const int qs = blockIdx.x * TAIL_Q;
  const float LOG2E = 1.4426950408889634f;
  const float MARGIN_LOG2 = 3.0f * LOG2E;

  if (tid < TAIL_Q) {
    const int j = qs + tid;
    const int orig = (j < N) ? qperm[(size_t)h * N + j] : 0;
    sOrig[tid] = orig;
    sLabel[tid] = qlab[(size_t)h * N + orig];
  }
  __syncthreads();

  const uint32_t sC0_u32 = (uint32_t)__cvta_generic_to_shared(sC);
  const uint32_t sC1_u32 = (uint32_t)__cvta_generic_to_shared(sC + TAIL_C * 32);
  const uint32_t sV_u32 = (uint32_t)__cvta_generic_to_shared(sV);

  // Prologue: load QU (64 x 32 = 4 KiB) into sC[0] -> Qf registers
  {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      int slot = tid + u * TAIL_T;
      int r = slot >> 2;
      int cc = slot & 3;
      const half *src = QU + ((size_t)h * N + sOrig[r]) * 32 + cc * 8;
      cp16_t<false>(sC0_u32 + (uint32_t)swz32(r, cc) * 2u, src, (qs + r < N) ? 16 : 0);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }

  uint32_t Qf[2][4];
  {
    const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
    const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
    for (int k8 = 0; k8 < 2; ++k8) {
      int cc = k8 * 2 + qcol_off;
      ldmatrix_x4(Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3],
                  sC0_u32 + (uint32_t)swz32(qrow_w, cc) * 2u);
    }
  }
  __syncthreads();

  const half *cks_h = cks + (size_t)h * CKC * 32;
  const half *sumv_h = sumv + (size_t)h * CKC * 128;

  const int sc_r0 = tid >> 2, sc_cc = tid & 3;
  const uint32_t sc_off0 = (uint32_t)swz32(sc_r0, sc_cc) * 2u;
  const uint32_t sc_off1 = (uint32_t)swz32(sc_r0 + 32, sc_cc) * 2u;
  const int sv_r0 = tid >> 4, sv_cc = tid & 15;
  const int sv_db = sv_cc >> 3, sv_c8 = sv_cc & 7;
  const uint32_t sv_off0 = sV_u32 + (uint32_t)(sv_db * (TAIL_C * 64) + swz64(sv_r0, sv_c8)) * 2u;
  const half *cks_ld0 = cks_h + (size_t)sc_r0 * 32 + sc_cc * 8;
  const half *sumv_ld0 = sumv_h + (size_t)sv_r0 * 128 + sv_cc * 8;

  const int c_mat_r = ((mat >> 1) << 3) + r8;
  const int c_cc0 = (mat & 1);
  const int v_mat_r = ((mat & 1) << 3) + r8;
  const int v_cc0 = (mat >> 1);
  const int rowA = warp * 16 + g_id;
  const int rowB = rowA + 8;

  const uint8_t *ub_row_tid = (tid < TAIL_Q)
      ? (ub + ((size_t)h * CQ + sLabel[tid]) * (CKC / 8))
      : nullptr;
  const int *ksz_h = ksz + (size_t)h * CKC;

  auto issue_c = [&](int stage, int tile) {
    const int c0 = tile * TAIL_C;
    const uint32_t sCs_u32 = stage ? sC1_u32 : sC0_u32;
    const half *cptr = cks_ld0 + (size_t)c0 * 32;
    cp16_full_t<USE_CA>(sCs_u32 + sc_off0, cptr);
    cp16_full_t<USE_CA>(sCs_u32 + sc_off1, cptr + 32 * 32);
    cp_commit();
    if (tid < TAIL_C) sCnt[stage * TAIL_C + tid] = (float)ksz_h[c0 + tid];
    if (tid < TAIL_Q) sMask[stage * TAIL_Q + tid] = *(const unsigned long long *)(ub_row_tid + tile * 8);
  };
  auto issue_v = [&](int tile) {
    const half *vptr = sumv_ld0 + (size_t)(tile * TAIL_C) * 128;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      cp16_full_t<USE_CA>(sv_off0 + u * 1024u, vptr + (size_t)(u * 8) * 128);
    }
    cp_commit();
  };

  // Stage C[0] -> wait -> issue V[0] in background during QK^T[0] + Softmax[0]!
  issue_c(0, 0);
  cp_wait<0>();
  __syncthreads();
  issue_v(0);

  float O[16][4];
#pragma unroll
  for (int d = 0; d < 16; ++d) {
    O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
  }
  float mA = -INFINITY, mB = -INFINITY;
  float phiA = 0.f, phiB = 0.f;

#pragma unroll 1
  for (int tile = 0; tile < CKC / TAIL_C; ++tile) {
    const int s = tile & 1;
    const int ns = s ^ 1;
    const uint32_t sCs_u32 = s ? sC1_u32 : sC0_u32;
    const float *cnts = sCnt + s * TAIL_C;
    const unsigned long long mwA = sMask[s * TAIL_Q + rowA] >> (2 * q4);
    const unsigned long long mwB = sMask[s * TAIL_Q + rowB] >> (2 * q4);

    // 1. QK^T on sC[s] with 2-deep streamed ldmatrix_x4 (saves 24 regs -> 3 CTAs/SM!)
    float S[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f;
    }
    {
      uint32_t kb0[4], kb1[4];
      ldmatrix_x4(kb0[0], kb0[1], kb0[2], kb0[3], sCs_u32 + (uint32_t)swz32(c_mat_r, c_cc0) * 2u);
      ldmatrix_x4(kb1[0], kb1[1], kb1[2], kb1[3], sCs_u32 + (uint32_t)swz32(16 + c_mat_r, c_cc0) * 2u);
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int k8 = st >> 2;
        const int n16 = st & 3;
        uint32_t kb2[4];
        if (st + 2 < 8) {
          const int sn = st + 2;
          const int kn = sn >> 2;
          const int nn = sn & 3;
          ldmatrix_x4(kb2[0], kb2[1], kb2[2], kb2[3],
                      sCs_u32 + (uint32_t)swz32(nn * 16 + c_mat_r, kn * 2 + c_cc0) * 2u);
        }
        mma_m16n8k16_f32_t<false>(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                  Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[0], kb0[1]);
        mma_m16n8k16_f32_t<false>(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                  Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb0[2], kb0[3]);
        kb0[0] = kb1[0]; kb0[1] = kb1[1]; kb0[2] = kb1[2]; kb0[3] = kb1[3];
        if (st + 2 < 8) {
          kb1[0] = kb2[0]; kb1[1] = kb2[1]; kb1[2] = kb2[2]; kb1[3] = kb2[3];
        }
      }
    }

    // 2. Online Softmax in log2 domain (pure FP32, overlaps with V[tile] cp.async!)
    float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      mxA = fmaxf(mxA, fmaxf(S[n][0], S[n][1]));
      mxB = fmaxf(mxB, fmaxf(S[n][2], S[n][3]));
    }
    mxA = fmaxf(mxA, __shfl_xor_sync(FULLM, mxA, 1));
    mxB = fmaxf(mxB, __shfl_xor_sync(FULLM, mxB, 1));
    mxA = fmaxf(mxA, __shfl_xor_sync(FULLM, mxA, 2));
    mxB = fmaxf(mxB, __shfl_xor_sync(FULLM, mxB, 2));

    const float tmA = mxA * LOG2E;
    const float tmB = mxB * LOG2E;
    const float nmA = (tmA > mA) ? (tmA + MARGIN_LOG2) : mA;
    const float nmB = (tmB > mB) ? (tmB + MARGIN_LOG2) : mB;
    const float alphaA = (mA == nmA) ? 1.0f : ex2_approx(mA - nmA);
    const float alphaB = (mB == nmB) ? 1.0f : ex2_approx(mB - nmB);
    mA = nmA;
    mB = nmB;

    if (__any_sync(FULLM, (alphaA != 1.0f) | (alphaB != 1.0f))) {
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        O[d][0] *= alphaA; O[d][1] *= alphaA;
        O[d][2] *= alphaB; O[d][3] *= alphaB;
      }
    }

    float psA = 0.f, psB = 0.f;
    uint32_t Pf[4][4];
    const uint32_t mwA_lo = (uint32_t)mwA, mwA_hi = (uint32_t)(mwA >> 32);
    const uint32_t mwB_lo = (uint32_t)mwB, mwB_hi = (uint32_t)(mwB >> 32);
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const int n0 = 2 * k16, n1 = 2 * k16 + 1;
      const int col0 = (n0 << 3) + 2 * q4, col1 = (n1 << 3) + 2 * q4;
      const uint32_t mA32 = (k16 < 2) ? mwA_lo : mwA_hi;
      const uint32_t mB32 = (k16 < 2) ? mwB_lo : mwB_hi;
      const int sh0 = (k16 & 1) * 16;
      const int sh1 = sh0 + 8;
      const float c0 = cnts[col0], c1 = cnts[col0 + 1];
      const float c4 = cnts[col1], c5 = cnts[col1 + 1];
      const float p0 = ((mA32 >> sh0) & 1u) ? 0.f : ex2_approx(fmaf(S[n0][0], LOG2E, -nmA));
      const float p1 = ((mA32 >> (sh0 + 1)) & 1u) ? 0.f : ex2_approx(fmaf(S[n0][1], LOG2E, -nmA));
      const float p2 = ((mB32 >> sh0) & 1u) ? 0.f : ex2_approx(fmaf(S[n0][2], LOG2E, -nmB));
      const float p3 = ((mB32 >> (sh0 + 1)) & 1u) ? 0.f : ex2_approx(fmaf(S[n0][3], LOG2E, -nmB));
      const float p4 = ((mA32 >> sh1) & 1u) ? 0.f : ex2_approx(fmaf(S[n1][0], LOG2E, -nmA));
      const float p5 = ((mA32 >> (sh1 + 1)) & 1u) ? 0.f : ex2_approx(fmaf(S[n1][1], LOG2E, -nmA));
      const float p6 = ((mB32 >> sh1) & 1u) ? 0.f : ex2_approx(fmaf(S[n1][2], LOG2E, -nmB));
      const float p7 = ((mB32 >> (sh1 + 1)) & 1u) ? 0.f : ex2_approx(fmaf(S[n1][3], LOG2E, -nmB));
      psA = fmaf(p0, c0, fmaf(p1, c1, fmaf(p4, c4, fmaf(p5, c5, psA))));
      psB = fmaf(p2, c0, fmaf(p3, c1, fmaf(p6, c4, fmaf(p7, c5, psB))));
      Pf[k16][0] = pack2_t<false>(p0, p1);
      Pf[k16][1] = pack2_t<false>(p2, p3);
      Pf[k16][2] = pack2_t<false>(p4, p5);
      Pf[k16][3] = pack2_t<false>(p6, p7);
    }
    psA += __shfl_xor_sync(FULLM, psA, 1);
    psB += __shfl_xor_sync(FULLM, psB, 1);
    psA += __shfl_xor_sync(FULLM, psA, 2);
    psB += __shfl_xor_sync(FULLM, psB, 2);
    phiA = phiA * alphaA + psA;
    phiB = phiB * alphaB + psB;

    // Issue C[tile+1] BEFORE waiting on V[tile] (so C[tile+1] overlaps with PV!)
    if (tile + 1 < CKC / TAIL_C) {
      issue_c(ns, tile + 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    // 3. PV on sV with seamless 2-step ldmatrix_x4_trans prefetch across ALL 32 steps
    uint32_t v0[4], v1[4];
    ldmatrix_x4_trans(v0[0], v0[1], v0[2], v0[3],
                      sV_u32 + (uint32_t)swz64(v_mat_r, v_cc0) * 2u);
    ldmatrix_x4_trans(v1[0], v1[1], v1[2], v1[3],
                      sV_u32 + (uint32_t)swz64(v_mat_r, 2 + v_cc0) * 2u);
#pragma unroll
    for (int step = 0; step < 32; ++step) {
      const int k16 = step >> 3;
      const int d16 = step & 7;
      uint32_t v2[4];
      if (step + 2 < 32) {
        const int sn = step + 2;
        const int kn = sn >> 3;
        const int dn = sn & 7;
        const uint32_t sVdb = sV_u32 + (uint32_t)((dn >> 2) * (TAIL_C * 64)) * 2u;
        const int cc = (dn & 3) * 2 + v_cc0;
        ldmatrix_x4_trans(v2[0], v2[1], v2[2], v2[3],
                          sVdb + (uint32_t)swz64(kn * 16 + v_mat_r, cc) * 2u);
      }
      mma_m16n8k16_f32_t<false>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                Pf[k16][0], Pf[k16][1], Pf[k16][2], Pf[k16][3], v0[0], v0[1]);
      mma_m16n8k16_f32_t<false>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                Pf[k16][0], Pf[k16][1], Pf[k16][2], Pf[k16][3], v0[2], v0[3]);
      v0[0] = v1[0]; v0[1] = v1[1]; v0[2] = v1[2]; v0[3] = v1[3];
      if (step + 2 < 32) {
        v1[0] = v2[0]; v1[1] = v2[1]; v1[2] = v2[2]; v1[3] = v2[3];
      }
    }

    __syncthreads();

    // Done reading sV -> issue V[tile+1] BEFORE waiting on C[tile+1]!
    if (tile + 1 < CKC / TAIL_C) {
      issue_v(tile + 1);
      cp_wait<1>();
      __syncthreads();
    }
  }

  phiA += __shfl_xor_sync(FULLM, phiA, 1);
  phiB += __shfl_xor_sync(FULLM, phiB, 1);
  phiA += __shfl_xor_sync(FULLM, phiA, 2);
  phiB += __shfl_xor_sync(FULLM, phiB, 2);
  const float lam = lam_s[h];
  const float tw = *tailw_ptr;
  const bool has_sink = (sinks != nullptr);
  const float sk_val = has_sink ? (sinks[h] * LOG2E) : -INFINITY;

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif

  const int jA = qs + rowA;
  const int jB = qs + rowB;
  const bool activeA = jA < N;
  const bool activeB = jB < N;
  const float leA = activeA ? attn_lse[(size_t)h * N + jA] : -INFINITY;
  const float leB = activeB ? attn_lse[(size_t)h * N + jB] : -INFINITY;

  const float maxA = fmaxf(fmaxf(leA, mA), sk_val);
  const float maxB = fmaxf(fmaxf(leB, mB), sk_val);
  const float exA = exp2f(leA - maxA), stA = exp2f(mA - maxA);
  const float exB = exp2f(leB - maxB), stB = exp2f(mB - maxB);
  const float skA = has_sink ? exp2f(sk_val - maxA) : 0.f;
  const float skB = has_sink ? exp2f(sk_val - maxB) : 0.f;

  const float phA = stA * phiA, phB = stB * phiB;
  const bool badA = phA <= 1.0e-6f * exA;
  const bool badB = phB <= 1.0e-6f * exB;

  const float denA = fmaxf(exA + (badA ? 0.f : phA * tw) + skA, 1.0e-12f);
  const float denB = fmaxf(exB + (badB ? 0.f : phB * tw) + skB, 1.0e-12f);
  const float exactWeightA = exA / denA;
  const float exactWeightB = exB / denB;
  const float tailWeightA = badA ? 0.f : (stA * tw * lam / denA);
  const float tailWeightB = badB ? 0.f : (stB * tw * lam / denB);

  uint16_t *sMerge = (uint16_t *)tail_stage_raw;
  __syncthreads();
  for (int i = tid; i < TAIL_Q * 16; i += TAIL_T) {
    const int r = i >> 4, c = i & 15;
    const int j = qs + r;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (j < N) v = ((const uint4 *)(attn_out + ((size_t)h * N + j) * DIM))[c];
    ((uint4 *)(sMerge + r * TAIL_PITCH))[c] = v;
  }
  __syncthreads();

  if (activeA && (!badA || has_sink)) {
    uint32_t *pA = (uint32_t *)(sMerge + rowA * TAIL_PITCH) + q4;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const float2 ef = unpack2_t<IS_BF16>(pA[4 * d]);
      const float x0 = fmaf(tailWeightA, O[d][0], exactWeightA * ef.x);
      const float x1 = fmaf(tailWeightA, O[d][1], exactWeightA * ef.y);
      pA[4 * d] = pack2_t<IS_BF16>(x0, x1);
    }
  }
  if (activeB && (!badB || has_sink)) {
    uint32_t *pB = (uint32_t *)(sMerge + rowB * TAIL_PITCH) + q4;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const float2 ef = unpack2_t<IS_BF16>(pB[4 * d]);
      const float x0 = fmaf(tailWeightB, O[d][2], exactWeightB * ef.x);
      const float x1 = fmaf(tailWeightB, O[d][3], exactWeightB * ef.y);
      pB[4 * d] = pack2_t<IS_BF16>(x0, x1);
    }
  }
  __syncthreads();
  for (int i = tid; i < TAIL_Q * 16; i += TAIL_T) {
    const int r = i >> 4, c = i & 15;
    if (qs + r < N) {
      ((uint4 *)(out + ((size_t)h * N + sOrig[r]) * DIM))[c] =
          ((const uint4 *)(sMerge + r * TAIL_PITCH))[c];
    }
  }
}

// TAIL_Q=128 (256T = 8 warps, 2 CTAs/SM = 16 warps/SM!, 43.5 KiB SMEM, <=128 regs, 0 spill):
// TAIL_C=64 processed in two 32-centroid sub-steps (S[4][4] + in-place Pf -> saves 32 regs!),
// swz64_V bank-conflict-free ldmatrix.x4.trans, sUniform fast path, cp.async.ca, st.global.cs.v4,
// ex2_approx, and full Blackwell PDL co-scheduling!
template <bool IS_BF16, bool TAIL_BF16, bool FUSED_QU = false>
__global__ __launch_bounds__(TAIL128_T, 2) void tail_mma_sm120_q128_kernel(
    const uint16_t *__restrict__ attn_out,
    const float *__restrict__ attn_lse,
    const half *__restrict__ QU,
    const half *__restrict__ cks,
    const half *__restrict__ sumv,
    const int *__restrict__ ksz,
    const uint8_t *__restrict__ ub,
    const int *__restrict__ qlab,
    const int *__restrict__ qperm,
    const float *__restrict__ lam_s,
    const float *__restrict__ tailw_ptr,
    const float *__restrict__ sinks,
    uint16_t *__restrict__ out,
    int N, int CQ,
    const half *__restrict__ UqT_in = nullptr) {
  __shared__ int sOrig[TAIL128_Q];
  __shared__ int sLabel[TAIL128_Q];
  __shared__ int sUniform;
  extern __shared__ __align__(1024) char tail_stage_raw[];
  half *sC = (half *)tail_stage_raw;                  // 2 * 64 * 32 * 2 = 8192 B
  half *sV = sC + 2 * TAIL_C * 32;                    // 2 * 64 * 128 * 2 = 32768 B
  float *sCnt = (float *)(sV + 2 * TAIL_C * 128);     // 2 * 64 * 4 = 512 B
  uint32_t *sMask = (uint32_t *)(sCnt + 2 * TAIL_C);  // 2 * 2 * 128 * 4 = 2048 B -> 43520 B (2 CTA/SM!)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;
  const int h = blockIdx.y;
  const int qs = blockIdx.x * TAIL128_Q;
#define T128_LOG2E 1.4426950408889634f
#define T128_LN2 0.6931471805599453f
#define T128_MARGIN_L2 (TAIL_MARGIN * T128_LOG2E)

  if (tid < TAIL128_Q) {
    const int j = qs + tid;
    const int orig = (j < N) ? qperm[(size_t)h * N + j] : 0;
    sOrig[tid] = orig;
    sLabel[tid] = qlab[(size_t)h * N + orig];
  }
  __syncthreads();

  if (tid == 0) {
    sUniform = ((qs + TAIL128_Q <= N) && (sLabel[0] == sLabel[TAIL128_Q - 1])) ? sLabel[0] : -1;
  }
  __syncthreads();

  const half *cks_h = cks + (size_t)h * CKC * 32;
  const half *sumv_h = sumv + (size_t)h * CKC * 128;

  auto stage_tile = [&](int stage, int tile) {
    const int c0 = tile * TAIL_C;
    half *sCs = sC + stage * TAIL_C * 32;
    half *sVs = sV + stage * TAIL_C * 128;
    {
      int r = tid >> 2, cc = tid & 3;
      uint32_t dst = (uint32_t)__cvta_generic_to_shared(sCs + swz32(r, cc));
      cp16_ca_full(dst, cks_h + (size_t)(c0 + r) * 32 + cc * 8);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      int slot = tid + u * TAIL128_T;
      int r = slot >> 4, cc = slot & 15;
      int db = cc >> 3, c8 = cc & 7;
      uint32_t dst = (uint32_t)__cvta_generic_to_shared(sVs + db * (TAIL_C * 64) + swz64_V(r, c8));
      cp16_ca_full(dst, sumv_h + (size_t)(c0 + r) * 128 + cc * 8);
    }
    cp_commit();
    if (tid < TAIL_C) sCnt[stage * TAIL_C + tid] = (float)ksz[(size_t)h * CKC + c0 + tid];
    const int uclu = sUniform;
    if (uclu >= 0) {
      if (tid == 0) {
        const uint2 m2 = *(const uint2 *)(ub + ((size_t)h * CQ + uclu) * (CKC / 8) + tile * 8);
        sMask[(stage * 2 + 0) * TAIL128_Q] = m2.x;
        sMask[(stage * 2 + 1) * TAIL128_Q] = m2.y;
      }
    } else if (tid < TAIL128_Q) {
      const uint2 m2 = *(const uint2 *)(ub + ((size_t)h * CQ + sLabel[tid]) * (CKC / 8) + tile * 8);
      sMask[(stage * 2 + 0) * TAIL128_Q + tid] = m2.x;
      sMask[(stage * 2 + 1) * TAIL128_Q + tid] = m2.y;
    }
  };

  uint32_t Qf[2][4];
  if constexpr (FUSED_QU) {
    // Reuse fused QU = (Q[128,128] @ UqT[32,128]^T) * LOG2E directly in sV(32 KiB) + sC(8 KiB)!
    // Completely deletes torch.bmm(q, Uq) (44 us) + stream sync gap (16 us) + 22.6 MB QU HBM traffic!
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      int slot = tid + u * TAIL128_T;
      int r = slot >> 4, cc = slot & 15;
      int db = cc >> 3, c8 = cc & 7;
      uint32_t dst = (uint32_t)__cvta_generic_to_shared(sC + db * (32 * 64) + swz64(r, c8));
      cp16_ca_full(dst, UqT_in + ((size_t)h * 32 + r) * 128 + cc * 8);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      int slot = tid + u * TAIL128_T;
      int r = slot >> 4, cc = slot & 15;
      int db = cc >> 3, c8 = cc & 7;
      uint32_t dst = (uint32_t)__cvta_generic_to_shared(sV + db * (TAIL128_Q * 64) + swz64(r, c8));
      cp16(dst, QU + ((size_t)h * N + sOrig[r]) * 128 + cc * 8, (qs + r < N) ? 16 : 0);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    float qacc[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      qacc[n][0] = 0.f; qacc[n][1] = 0.f; qacc[n][2] = 0.f; qacc[n][3] = 0.f;
    }
    const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
    const int qcol_off = (mat >= 2) ? 1 : 0;
    const int u_r0 = ((mat >> 1) << 3) + r8;
    const int u_c0 = mat & 1;
#pragma unroll
    for (int k8 = 0; k8 < 8; ++k8) {
      const int db = k8 >> 2;
      const int kc = (k8 & 3) * 2;
      uint32_t qa0, qa1, qa2, qa3;
      ldmatrix_x4(qa0, qa1, qa2, qa3,
                  (uint32_t)__cvta_generic_to_shared(sV + db * (TAIL128_Q * 64) + swz64(qrow_w, kc + qcol_off)));
      uint32_t ub0, ub1, ub2, ub3;
      ldmatrix_x4(ub0, ub1, ub2, ub3,
                  (uint32_t)__cvta_generic_to_shared(sC + db * (32 * 64) + swz64(u_r0, kc + u_c0)));
      mma_m16n8k16_f32_t<TAIL_BF16>(qacc[0][0], qacc[0][1], qacc[0][2], qacc[0][3], qa0, qa1, qa2, qa3, ub0, ub1);
      mma_m16n8k16_f32_t<TAIL_BF16>(qacc[1][0], qacc[1][1], qacc[1][2], qacc[1][3], qa0, qa1, qa2, qa3, ub2, ub3);
      ldmatrix_x4(ub0, ub1, ub2, ub3,
                  (uint32_t)__cvta_generic_to_shared(sC + db * (32 * 64) + swz64(16 + u_r0, kc + u_c0)));
      mma_m16n8k16_f32_t<TAIL_BF16>(qacc[2][0], qacc[2][1], qacc[2][2], qacc[2][3], qa0, qa1, qa2, qa3, ub0, ub1);
      mma_m16n8k16_f32_t<TAIL_BF16>(qacc[3][0], qacc[3][1], qacc[3][2], qacc[3][3], qa0, qa1, qa2, qa3, ub2, ub3);
    }
    Qf[0][0] = pack2_t<TAIL_BF16>(qacc[0][0] * T128_LOG2E, qacc[0][1] * T128_LOG2E);
    Qf[0][1] = pack2_t<TAIL_BF16>(qacc[0][2] * T128_LOG2E, qacc[0][3] * T128_LOG2E);
    Qf[0][2] = pack2_t<TAIL_BF16>(qacc[1][0] * T128_LOG2E, qacc[1][1] * T128_LOG2E);
    Qf[0][3] = pack2_t<TAIL_BF16>(qacc[1][2] * T128_LOG2E, qacc[1][3] * T128_LOG2E);
    Qf[1][0] = pack2_t<TAIL_BF16>(qacc[2][0] * T128_LOG2E, qacc[2][1] * T128_LOG2E);
    Qf[1][1] = pack2_t<TAIL_BF16>(qacc[2][2] * T128_LOG2E, qacc[2][3] * T128_LOG2E);
    Qf[1][2] = pack2_t<TAIL_BF16>(qacc[3][0] * T128_LOG2E, qacc[3][1] * T128_LOG2E);
    Qf[1][3] = pack2_t<TAIL_BF16>(qacc[3][2] * T128_LOG2E, qacc[3][3] * T128_LOG2E);
    __syncthreads();
    stage_tile(0, 0);
    cp_wait<0>();
    __syncthreads();
  } else {
    // Prologue: load QU (128x32 = 8 KiB) into sV[1] (16 KiB) while simultaneously staging tile 0 into sC[0]+sV[0]!
    {
      half *sQ = sV + TAIL_C * 128;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        int slot = tid + u * TAIL128_T;
        int r = slot >> 2;
        int cc = slot & 3;
        const half *src = QU + ((size_t)h * N + sOrig[r]) * 32 + cc * 8;
        uint32_t dst = (uint32_t)__cvta_generic_to_shared(sQ + swz32(r, cc));
        cp16(dst, src, (qs + r < N) ? 16 : 0);
      }
      cp_commit();
    }
    stage_tile(0, 0);
    cp_wait<1>();
    __syncthreads();

    {
      const half *sQ = sV + TAIL_C * 128;
      const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
      const int qcol_off = (mat >= 2) ? 1 : 0;
      ldmatrix_x4(Qf[0][0], Qf[0][1], Qf[0][2], Qf[0][3],
                  (uint32_t)__cvta_generic_to_shared(sQ + swz32(qrow_w, qcol_off)));
      ldmatrix_x4(Qf[1][0], Qf[1][1], Qf[1][2], Qf[1][3],
                  (uint32_t)__cvta_generic_to_shared(sQ + swz32(qrow_w, 2 + qcol_off)));
      // Pre-scale QU by log2(e) once per CTA -> eliminates 2048 FFMA per thread!
#pragma unroll
      for (int k8 = 0; k8 < 2; ++k8) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const float2 q2 = unpack2_t<TAIL_BF16>(Qf[k8][r]);
          Qf[k8][r] = pack2_t<TAIL_BF16>(q2.x * T128_LOG2E, q2.y * T128_LOG2E);
        }
      }
    }
    cp_wait<0>();
    __syncthreads();
  }

  // Hoist swizzled SMEM base addresses for sC and sV outside the 32-tile loop!
  const uint32_t sC0_u32 = (uint32_t)__cvta_generic_to_shared(sC);
  const int c_r0 = ((mat >> 1) << 3) + r8;
  const int c_c0 = mat & 1;
  const uint32_t ca0_b = sC0_u32 + (uint32_t)swz32(c_r0, c_c0) * 2u;
  const uint32_t ca1_b = sC0_u32 + (uint32_t)swz32(c_r0, 2 + c_c0) * 2u;
  const uint32_t sV0_u32 = (uint32_t)__cvta_generic_to_shared(sV);
  const int v_r0 = ((mat & 1) << 3) + r8;
  const int v_c0 = mat >> 1;
  const uint32_t va0_b = sV0_u32 + (uint32_t)swz64_V(v_r0, 0 + v_c0) * 2u;
  const uint32_t va1_b = sV0_u32 + (uint32_t)swz64_V(v_r0, 2 + v_c0) * 2u;
  const uint32_t va2_b = sV0_u32 + (uint32_t)swz64_V(v_r0, 4 + v_c0) * 2u;
  const uint32_t va3_b = sV0_u32 + (uint32_t)swz64_V(v_r0, 6 + v_c0) * 2u;

  float O[16][4];
#pragma unroll
  for (int d = 0; d < 16; ++d) {
    O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
  }
  float mA = -INFINITY, mB = -INFINITY;  // log2-space
  float phiA = 0.f, phiB = 0.f;
  bool has_o = false;

  const int rowA = warp * 16 + g_id;
  const int rowB = rowA + 8;
  const bool uflag = (sUniform >= 0);

#pragma unroll 1
  for (int tile = 0; tile < CKC / TAIL_C; ++tile) {
    const int s = tile & 1;
    const int ns = s ^ 1;
    if (tile + 1 < CKC / TAIL_C) {
      stage_tile(ns, tile + 1);
    }

    const uint32_t c_stg = (uint32_t)(s * (TAIL_C * 32 * 2));
    const uint32_t v_stg = (uint32_t)(s * (TAIL_C * 128 * 2));
    const float *cnts_base = sCnt + s * TAIL_C;

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t mwA_raw = sMask[(s * 2 + sub) * TAIL128_Q + (uflag ? 0 : rowA)];
      if (uflag && mwA_raw == 0xFFFFFFFFu) continue;  // all 32 centroids already exact!
      const uint32_t mwB_raw = uflag ? mwA_raw : sMask[(s * 2 + sub) * TAIL128_Q + rowB];
      const uint32_t c_sub = c_stg + (uint32_t)(sub * (32 * 32 * 2));
      const uint32_t v_sub = v_stg + (uint32_t)(sub * (32 * 64 * 2));
      const float *cnts = cnts_base + sub * 32;

      float S[4][4];
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f;
      }
      {
        uint32_t cb[2][4];
        ldmatrix_x4(cb[0][0], cb[0][1], cb[0][2], cb[0][3], ca0_b + c_sub);
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const int cur = st & 1, nxt = cur ^ 1;
          const int k8 = st >> 1;
          const int n16 = st & 1;
          if (st + 1 < 4) {
            const int nk8 = (st + 1) >> 1;
            const int nn16 = (st + 1) & 1;
            const uint32_t cbase = (nk8 == 0) ? ca0_b : ca1_b;
            ldmatrix_x4(cb[nxt][0], cb[nxt][1], cb[nxt][2], cb[nxt][3],
                        cbase + c_sub + (uint32_t)(nn16 * (16 * 32 * 2)));
          }
          mma_m16n8k16_f32_t<TAIL_BF16>(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], cb[cur][0], cb[cur][1]);
          mma_m16n8k16_f32_t<TAIL_BF16>(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                        Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], cb[cur][2], cb[cur][3]);
        }
      }

      float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        mxA = fmaxf(mxA, fmaxf(S[n][0], S[n][1]));
        mxB = fmaxf(mxB, fmaxf(S[n][2], S[n][3]));
      }
      // Hoisted lazy-max BEFORE shfl_xor: skips 4 SHFL + 2 ex2 + 64 O FMAs on >95% of sub-tiles!
      if (!has_o || __any_sync(FULLM, (mxA > mA) | (mxB > mB))) {
        mxA = fmaxf(mxA, __shfl_xor_sync(FULLM, mxA, 1));
        mxB = fmaxf(mxB, __shfl_xor_sync(FULLM, mxB, 1));
        mxA = fmaxf(mxA, __shfl_xor_sync(FULLM, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(FULLM, mxB, 2));

        const float nmA = (mxA > mA) ? (mxA + T128_MARGIN_L2) : mA;
        const float nmB = (mxB > mB) ? (mxB + T128_MARGIN_L2) : mB;
        if (has_o) {
          const float alphaA = (mA == nmA) ? 1.0f : ex2_approx(mA - nmA);
          const float alphaB = (mB == nmB) ? 1.0f : ex2_approx(mB - nmB);
#pragma unroll
          for (int d = 0; d < 16; ++d) {
            O[d][0] *= alphaA; O[d][1] *= alphaA;
            O[d][2] *= alphaB; O[d][3] *= alphaB;
          }
          phiA *= alphaA;
          phiB *= alphaB;
        }
        mA = nmA;
        mB = nmB;
        has_o = true;
      }

      float psA = 0.f, psB = 0.f;
      if (uflag && mwA_raw == 0u) {
        // Fast unmasked path (95%+ of sub-tiles at s_frac<=0.025!): zero mask shifts/FSELs!
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
          const int n0 = 2 * k16, n1 = n0 + 1;
          const int col0 = (n0 << 3) + 2 * q4, col1 = (n1 << 3) + 2 * q4;
          {
            float p0 = ex2_approx(S[n0][0] - mA);
            float p1 = ex2_approx(S[n0][1] - mA);
            float p2 = ex2_approx(S[n0][2] - mB);
            float p3 = ex2_approx(S[n0][3] - mB);
            psA = fmaf(p0, cnts[col0], fmaf(p1, cnts[col0 + 1], psA));
            psB = fmaf(p2, cnts[col0], fmaf(p3, cnts[col0 + 1], psB));
            S[k16][0] = __uint_as_float(pack2_t<TAIL_BF16>(p0, p1));
            S[k16][1] = __uint_as_float(pack2_t<TAIL_BF16>(p2, p3));
          }
          {
            float p4 = ex2_approx(S[n1][0] - mA);
            float p5 = ex2_approx(S[n1][1] - mA);
            float p6 = ex2_approx(S[n1][2] - mB);
            float p7 = ex2_approx(S[n1][3] - mB);
            psA = fmaf(p4, cnts[col1], fmaf(p5, cnts[col1 + 1], psA));
            psB = fmaf(p6, cnts[col1], fmaf(p7, cnts[col1 + 1], psB));
            S[k16][2] = __uint_as_float(pack2_t<TAIL_BF16>(p4, p5));
            S[k16][3] = __uint_as_float(pack2_t<TAIL_BF16>(p6, p7));
          }
        }
      } else {
        const uint32_t mwA = mwA_raw >> (2 * q4);
        const uint32_t mwB = mwB_raw >> (2 * q4);
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
          const int n0 = 2 * k16, n1 = n0 + 1;
          const int col0 = (n0 << 3) + 2 * q4, col1 = (n1 << 3) + 2 * q4;
          const int b0 = n0 << 3, b1 = n1 << 3;
          {
            float p0 = ((mwA >> b0) & 1u) ? 0.f : ex2_approx(S[n0][0] - mA);
            float p1 = ((mwA >> (b0 + 1)) & 1u) ? 0.f : ex2_approx(S[n0][1] - mA);
            float p2 = ((mwB >> b0) & 1u) ? 0.f : ex2_approx(S[n0][2] - mB);
            float p3 = ((mwB >> (b0 + 1)) & 1u) ? 0.f : ex2_approx(S[n0][3] - mB);
            psA = fmaf(p0, cnts[col0], fmaf(p1, cnts[col0 + 1], psA));
            psB = fmaf(p2, cnts[col0], fmaf(p3, cnts[col0 + 1], psB));
            S[k16][0] = __uint_as_float(pack2_t<TAIL_BF16>(p0, p1));
            S[k16][1] = __uint_as_float(pack2_t<TAIL_BF16>(p2, p3));
          }
          {
            float p4 = ((mwA >> b1) & 1u) ? 0.f : ex2_approx(S[n1][0] - mA);
            float p5 = ((mwA >> (b1 + 1)) & 1u) ? 0.f : ex2_approx(S[n1][1] - mA);
            float p6 = ((mwB >> b1) & 1u) ? 0.f : ex2_approx(S[n1][2] - mB);
            float p7 = ((mwB >> (b1 + 1)) & 1u) ? 0.f : ex2_approx(S[n1][3] - mB);
            psA = fmaf(p4, cnts[col1], fmaf(p5, cnts[col1 + 1], psA));
            psB = fmaf(p6, cnts[col1], fmaf(p7, cnts[col1 + 1], psB));
            S[k16][2] = __uint_as_float(pack2_t<TAIL_BF16>(p4, p5));
            S[k16][3] = __uint_as_float(pack2_t<TAIL_BF16>(p6, p7));
          }
        }
      }
      // Defer 4 SHFL sum reductions to epilogue (linear in quad-shared alphaA/alphaB -> 0 SHFL in loop!)
      phiA += psA;
      phiB += psB;

      uint32_t vc[2][4];
      ldmatrix_x4_trans(vc[0][0], vc[0][1], vc[0][2], vc[0][3], va0_b + v_sub);
#pragma unroll
      for (int idx = 0; idx < 16; ++idx) {
        const int cur = idx & 1, nxt = cur ^ 1;
        const int k16 = idx >> 3;
        const int d16 = idx & 7;
        if (idx + 1 < 16) {
          const int nk16 = (idx + 1) >> 3;
          const int nd16 = (idx + 1) & 7;
          const uint32_t vbase = ((nd16 & 3) == 0) ? va0_b : (((nd16 & 3) == 1) ? va1_b : (((nd16 & 3) == 2) ? va2_b : va3_b));
          const uint32_t vimm = (uint32_t)((nd16 >> 2) * (TAIL_C * 64 * 2) + nk16 * (16 * 64 * 2));
          ldmatrix_x4_trans(vc[nxt][0], vc[nxt][1], vc[nxt][2], vc[nxt][3], vbase + v_sub + vimm);
        }
        const uint32_t p0 = __float_as_uint(S[k16][0]), p1 = __float_as_uint(S[k16][1]);
        const uint32_t p2 = __float_as_uint(S[k16][2]), p3 = __float_as_uint(S[k16][3]);
        mma_m16n8k16_f32_t<TAIL_BF16>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                      p0, p1, p2, p3, vc[cur][0], vc[cur][1]);
        mma_m16n8k16_f32_t<TAIL_BF16>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                      p0, p1, p2, p3, vc[cur][2], vc[cur][3]);
      }
    }
    if (tile + 1 < CKC / TAIL_C) {
      cp_wait<0>();
      __syncthreads();
    }
  }

  // Epilogue quad reduction of phiA / phiB (4 SHFLs ONCE instead of 256!)
  phiA += __shfl_xor_sync(FULLM, phiA, 1);
  phiB += __shfl_xor_sync(FULLM, phiB, 1);
  phiA += __shfl_xor_sync(FULLM, phiA, 2);
  phiB += __shfl_xor_sync(FULLM, phiB, 2);

  // Blackwell PDL: synchronize on primary attn_kernel ONLY here before reading attn_out & attn_lse!
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif
  // Ensure all warps finish reading sV/sC from tail_stage_raw on the final tile before reusing as sMerge!
  __syncthreads();

  uint16_t *sMerge = (uint16_t *)tail_stage_raw;
#pragma unroll
  for (int u = 0; u < (TAIL128_Q * 16) / TAIL128_T; ++u) {
    const int i = tid + u * TAIL128_T;
    const int r = i >> 4, c = i & 15;
    const int j = qs + r;
    cp16((uint32_t)__cvta_generic_to_shared(sMerge + r * TAIL_PITCH + c * 8),
         attn_out + ((size_t)h * N + (j < N ? j : 0)) * DIM + c * 8, (j < N) ? 16 : 0);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const float lam = lam_s[h];
  const float tw = *tailw_ptr;
  const bool has_sink = (sinks != nullptr);
  const float sk_val = has_sink ? sinks[h] : -INFINITY;

  if (qs + rowA < N) {
    const float m_ln = mA * T128_LN2;
    const float le = attn_lse[(size_t)h * N + qs + rowA] * T128_LN2;
    const float mx = fmaxf(fmaxf(le, m_ln), sk_val);
    const float ex = expf(le - mx), st_e = expf(m_ln - mx);
    const float sk = has_sink ? expf(sk_val - mx) : 0.f;
    const float ph = st_e * phiA;
    const bool bad = ph <= 1.0e-6f * ex;
    if (!bad || has_sink) {
      const float inv_den = 1.0f / fmaxf(ex + (bad ? 0.f : ph * tw) + sk, 1.0e-12f);
      const float ew = ex * inv_den;
      const float tw_f = bad ? 0.f : (st_e * tw * lam * inv_den);
      uint32_t *pA = (uint32_t *)(sMerge + rowA * TAIL_PITCH) + q4;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        const float2 ef = unpack2_t<IS_BF16>(pA[4 * d]);
        pA[4 * d] = pack2_t<IS_BF16>(fmaf(tw_f, O[d][0], ew * ef.x),
                                     fmaf(tw_f, O[d][1], ew * ef.y));
      }
    }
  }
  if (qs + rowB < N) {
    const float m_ln = mB * T128_LN2;
    const float le = attn_lse[(size_t)h * N + qs + rowB] * T128_LN2;
    const float mx = fmaxf(fmaxf(le, m_ln), sk_val);
    const float ex = expf(le - mx), st_e = expf(m_ln - mx);
    const float sk = has_sink ? expf(sk_val - mx) : 0.f;
    const float ph = st_e * phiB;
    const bool bad = ph <= 1.0e-6f * ex;
    if (!bad || has_sink) {
      const float inv_den = 1.0f / fmaxf(ex + (bad ? 0.f : ph * tw) + sk, 1.0e-12f);
      const float ew = ex * inv_den;
      const float tw_f = bad ? 0.f : (st_e * tw * lam * inv_den);
      uint32_t *pB = (uint32_t *)(sMerge + rowB * TAIL_PITCH) + q4;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        const float2 ef = unpack2_t<IS_BF16>(pB[4 * d]);
        pB[4 * d] = pack2_t<IS_BF16>(fmaf(tw_f, O[d][2], ew * ef.x),
                                     fmaf(tw_f, O[d][3], ew * ef.y));
      }
    }
  }
#undef T128_LOG2E
#undef T128_LN2
#undef T128_MARGIN_L2
  __syncthreads();

#pragma unroll
  for (int u = 0; u < (TAIL128_Q * 16) / TAIL128_T; ++u) {
    const int i = tid + u * TAIL128_T;
    const int r = i >> 4, c = i & 15;
    if (qs + r < N) {
      uint4 v = ((const uint4 *)(sMerge + r * TAIL_PITCH))[c];
      st_global_cs_v4(((uint4 *)(out + ((size_t)h * N + sOrig[r]) * DIM)) + c, v);
    }
  }
}

#define TAIL192_Q 192
#define TAIL192_T 384
#define TAIL192_CENTROID_SMEM \
  (2 * TAIL_C * 32 * (int)sizeof(half) + 2 * TAIL_C * 128 * (int)sizeof(half) + \
   2 * TAIL192_Q * (int)sizeof(unsigned long long) + 2 * TAIL_C * (int)sizeof(float))
#define TAIL192_MERGE_SMEM (TAIL192_Q * TAIL_PITCH * (int)sizeof(uint16_t))
#define TAIL192_STAGE_SMEM \
  (TAIL192_CENTROID_SMEM > TAIL192_MERGE_SMEM ? TAIL192_CENTROID_SMEM : TAIL192_MERGE_SMEM)

// 1-CTA/SM (12 warps/SM = 384T, 53.7 KiB SMEM, <=168 regs, 0 spill):
// 3x less L2->SM traffic + double-buffered sC[2] & sV[2] + 1 barrier/tile + swz64_V + 2-step vc[3][4] + PDL-ready!
template <bool IS_BF16, bool USE_CA, bool TAIL_BF16 = false>
__global__ __launch_bounds__(TAIL192_T, 1) void tail_mma_sm120_q192_kernel(
    const uint16_t *__restrict__ attn_out,
    const float *__restrict__ attn_lse,
    const half *__restrict__ QU,
    const half *__restrict__ cks,
    const half *__restrict__ sumv,
    const int *__restrict__ ksz,
    const uint8_t *__restrict__ ub,
    const int *__restrict__ qlab,
    const int *__restrict__ qperm,
    const float *__restrict__ lam_s,
    const float *__restrict__ tailw_ptr,
    const float *__restrict__ sinks,
    uint16_t *__restrict__ out,
    int N, int CQ) {
  __shared__ int sOrig[TAIL192_Q];
  __shared__ int sLabel[TAIL192_Q];
  extern __shared__ __align__(1024) char tail_stage_raw[];
  half *sC = (half *)tail_stage_raw;                                        // 8 KiB (2 x 64 x 32)
  half *sV = sC + 2 * TAIL_C * 32;                                          // 32 KiB (2 x 64 x 128)
  unsigned long long *sMask = (unsigned long long *)(sV + 2 * TAIL_C * 128);// 3 KiB (2 x 192)
  float *sCnt = (float *)(sMask + 2 * TAIL192_Q);                           // 0.5 KiB (2 x 64)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..11
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;
  const int h = blockIdx.y;
  const int qs = blockIdx.x * TAIL192_Q;
  const float LOG2E = 1.4426950408889634f;
  const float MARGIN_LOG2 = TAIL_MARGIN * LOG2E;

  if (tid < TAIL192_Q) {
    const int j = qs + tid;
    const int orig = (j < N) ? qperm[(size_t)h * N + j] : 0;
    sOrig[tid] = orig;
    sLabel[tid] = qlab[(size_t)h * N + orig];
  }
  __syncthreads();

  const uint32_t sC0_u32 = (uint32_t)__cvta_generic_to_shared(sC);
  const uint32_t sC1_u32 = (uint32_t)__cvta_generic_to_shared(sC + TAIL_C * 32);
  const uint32_t sV0_u32 = (uint32_t)__cvta_generic_to_shared(sV);
  const uint32_t sV1_u32 = (uint32_t)__cvta_generic_to_shared(sV + TAIL_C * 128);

  const half *cks_h = cks + (size_t)h * CKC * 32;
  const half *sumv_h = sumv + (size_t)h * CKC * 128;
  const int *ksz_h = ksz + (size_t)h * CKC;
  const uint8_t *ub_row_tid = (tid < TAIL192_Q)
      ? (ub + ((size_t)h * CQ + sLabel[tid]) * (CKC / 8))
      : nullptr;

  const int sc_r = tid >> 2, sc_cc = tid & 3;
  const uint32_t sc_off = (uint32_t)swz32(sc_r, sc_cc) * 2u;
  const int sv_r0 = tid >> 4, sv_cc = tid & 15;   // sv_r0 in 0..23
  const int sv_db = sv_cc >> 3, sv_c8 = sv_cc & 7;
  // Bank-conflict-free swz64_V layout for ldmatrix_x4_trans in PV!
  const uint32_t sv_off0 = (uint32_t)(sv_db * (TAIL_C * 64) + swz64_V(sv_r0, sv_c8)) * 2u;
  const uint32_t sv_off1 = (uint32_t)(sv_db * (TAIL_C * 64) + swz64_V(sv_r0 + 24, sv_c8)) * 2u;
  const uint32_t sv_off2 = (uint32_t)(sv_db * (TAIL_C * 64) + swz64_V(sv_r0 + 48, sv_c8)) * 2u;
  const half *cks_ld0 = cks_h + (size_t)sc_r * 32 + sc_cc * 8;
  const half *sumv_ld0 = sumv_h + (size_t)sv_r0 * 128 + sv_cc * 8;

  auto stage_tile = [&](int stage, int tile) {
    const int c0 = tile * TAIL_C;
    const uint32_t sCs_u32 = stage ? sC1_u32 : sC0_u32;
    const uint32_t sVs_u32 = stage ? sV1_u32 : sV0_u32;
    if (tid < 256) {
      cp16_full_t<USE_CA>(sCs_u32 + sc_off, cks_ld0 + (size_t)c0 * 32);
    }
    const half *vptr = sumv_ld0 + (size_t)c0 * 128;
    cp16_full_t<USE_CA>(sVs_u32 + sv_off0, vptr);
    cp16_full_t<USE_CA>(sVs_u32 + sv_off1, vptr + (size_t)24 * 128);
    if (tid < 256) {
      cp16_full_t<USE_CA>(sVs_u32 + sv_off2, vptr + (size_t)48 * 128);
    }
    cp_commit();
    if (tid < TAIL_C) sCnt[stage * TAIL_C + tid] = (float)ksz_h[c0 + tid];
    if (tid < TAIL192_Q) {
      sMask[stage * TAIL192_Q + tid] = *(const unsigned long long *)(ub_row_tid + tile * 8);
    }
  };

  // Prologue: load QU (192x32 = 12 KiB) pre-scaled by LOG2E into sV[1] while staging tile 0 into sC[0]+sV[0]!
  stage_tile(0, 0);
  {
    half *sQ_tmp = sV + TAIL_C * 128;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int slot = tid + u * TAIL192_T;
      const int r = slot >> 2;
      const int cc = slot & 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (qs + r < N) {
        v = *(const uint4 *)(QU + ((size_t)h * N + sOrig[r]) * 32 + cc * 8);
        float2 f0 = unpack2_t<TAIL_BF16>(v.x); v.x = pack2_t<TAIL_BF16>(f0.x * LOG2E, f0.y * LOG2E);
        float2 f1 = unpack2_t<TAIL_BF16>(v.y); v.y = pack2_t<TAIL_BF16>(f1.x * LOG2E, f1.y * LOG2E);
        float2 f2 = unpack2_t<TAIL_BF16>(v.z); v.z = pack2_t<TAIL_BF16>(f2.x * LOG2E, f2.y * LOG2E);
        float2 f3 = unpack2_t<TAIL_BF16>(v.w); v.w = pack2_t<TAIL_BF16>(f3.x * LOG2E, f3.y * LOG2E);
      }
      *(uint4 *)(sQ_tmp + swz32(r, cc)) = v;
    }
  }
  __syncthreads();

  uint32_t Qf[2][4];
  {
    const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
    const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
    for (int k8 = 0; k8 < 2; ++k8) {
      const int cc = k8 * 2 + qcol_off;
      ldmatrix_x4(Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3],
                  sV1_u32 + (uint32_t)swz32(qrow_w, cc) * 2u);
    }
  }
  cp_wait<0>();
  __syncthreads();

  const int c_mat_r = ((mat >> 1) << 3) + r8;
  const int c_cc0 = (mat & 1);
  const int v_mat_r = ((mat & 1) << 3) + r8;
  const int v_cc0 = (mat >> 1);
  const int rowA = warp * 16 + g_id;
  const int rowB = rowA + 8;

  float O[16][4];
#pragma unroll
  for (int d = 0; d < 16; ++d) {
    O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
  }
  float mA = -INFINITY, mB = -INFINITY;
  float phiA = 0.f, phiB = 0.f;

#pragma unroll 1
  for (int tile = 0; tile < CKC / TAIL_C; ++tile) {
    const int s = tile & 1;
    const int ns = s ^ 1;

    // Issue tile+1 into opposite double buffer BEFORE QK^T + Softmax + PV -> fully hidden!
    if (tile + 1 < CKC / TAIL_C) {
      stage_tile(ns, tile + 1);
    }

    const uint32_t sCs_u32 = s ? sC1_u32 : sC0_u32;
    const uint32_t sVs_u32 = s ? sV1_u32 : sV0_u32;
    const float *cnts = sCnt + s * TAIL_C;
    const unsigned long long mwA = sMask[s * TAIL192_Q + rowA] >> (2 * q4);
    const unsigned long long mwB = sMask[s * TAIL192_Q + rowB] >> (2 * q4);

    // 1. QK^T with 2-step lookahead 3-slot ring kb[3][4] (0 MOV + 4-HMMA latency hiding)
    float S[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f;
    }
    {
      const uint32_t ca0 = sCs_u32 + (uint32_t)swz32(c_mat_r, c_cc0) * 2u;
      const uint32_t ca1 = sCs_u32 + (uint32_t)swz32(c_mat_r, 2 + c_cc0) * 2u;
      uint32_t kb[2][4];
      ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3], ca0);
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int cur = st & 1, nxt = cur ^ 1;
        const int k8 = st >> 2, n16 = st & 3;
        if (st + 1 < 8) {
          const int sn = st + 1;
          const int kn = sn >> 2, nn = sn & 3;
          ldmatrix_x4(kb[nxt][0], kb[nxt][1], kb[nxt][2], kb[nxt][3],
                      (kn ? ca1 : ca0) + (uint32_t)(nn * 16 * 32 * 2));
        }
        mma_m16n8k16_f32_t<TAIL_BF16>(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                      Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb[cur][0], kb[cur][1]);
        mma_m16n8k16_f32_t<TAIL_BF16>(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                      Qf[k8][0], Qf[k8][1], Qf[k8][2], Qf[k8][3], kb[cur][2], kb[cur][3]);
      }
    }

    // 2. Online Softmax in log2 domain (Qf pre-scaled by LOG2E, hoisted MMARGIN=3.0 lazy-max!)
    float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      mxA = fmaxf(mxA, fmaxf(S[n][0], S[n][1]));
      mxB = fmaxf(mxB, fmaxf(S[n][2], S[n][3]));
    }
    if (mA == -INFINITY || __any_sync(FULLM, (mxA > mA) | (mxB > mB))) {
      mxA = fmaxf(mxA, __shfl_xor_sync(FULLM, mxA, 1));
      mxB = fmaxf(mxB, __shfl_xor_sync(FULLM, mxB, 1));
      mxA = fmaxf(mxA, __shfl_xor_sync(FULLM, mxA, 2));
      mxB = fmaxf(mxB, __shfl_xor_sync(FULLM, mxB, 2));
      const float nmA = (mxA > mA) ? (mxA + MARGIN_LOG2) : mA;
      const float nmB = (mxB > mB) ? (mxB + MARGIN_LOG2) : mB;
      if (mA != -INFINITY) {
        const float alphaA = (mA == nmA) ? 1.0f : ex2_approx(mA - nmA);
        const float alphaB = (mB == nmB) ? 1.0f : ex2_approx(mB - nmB);
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          O[d][0] *= alphaA; O[d][1] *= alphaA;
          O[d][2] *= alphaB; O[d][3] *= alphaB;
        }
        phiA *= alphaA;
        phiB *= alphaB;
      }
      mA = nmA;
      mB = nmB;
    }

    float psA = 0.f, psB = 0.f;
    uint32_t Pf[4][4];
    const uint32_t mwA_lo = (uint32_t)mwA, mwA_hi = (uint32_t)(mwA >> 32);
    const uint32_t mwB_lo = (uint32_t)mwB, mwB_hi = (uint32_t)(mwB >> 32);
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const int n0 = 2 * k16, n1 = 2 * k16 + 1;
      const int col0 = (n0 << 3) + 2 * q4, col1 = (n1 << 3) + 2 * q4;
      const uint32_t mA32 = (k16 < 2) ? mwA_lo : mwA_hi;
      const uint32_t mB32 = (k16 < 2) ? mwB_lo : mwB_hi;
      const int sh0 = (k16 & 1) * 16;
      const int sh1 = sh0 + 8;
      const float c0 = cnts[col0], c1 = cnts[col0 + 1];
      const float c4 = cnts[col1], c5 = cnts[col1 + 1];
      const float p0 = ((mA32 >> sh0) & 1u) ? 0.f : ex2_approx(S[n0][0] - mA);
      const float p1 = ((mA32 >> (sh0 + 1)) & 1u) ? 0.f : ex2_approx(S[n0][1] - mA);
      const float p2 = ((mB32 >> sh0) & 1u) ? 0.f : ex2_approx(S[n0][2] - mB);
      const float p3 = ((mB32 >> (sh0 + 1)) & 1u) ? 0.f : ex2_approx(S[n0][3] - mB);
      const float p4 = ((mA32 >> sh1) & 1u) ? 0.f : ex2_approx(S[n1][0] - mA);
      const float p5 = ((mA32 >> (sh1 + 1)) & 1u) ? 0.f : ex2_approx(S[n1][1] - mA);
      const float p6 = ((mB32 >> sh1) & 1u) ? 0.f : ex2_approx(S[n1][2] - mB);
      const float p7 = ((mB32 >> (sh1 + 1)) & 1u) ? 0.f : ex2_approx(S[n1][3] - mB);
      psA = fmaf(p0, c0, fmaf(p1, c1, fmaf(p4, c4, fmaf(p5, c5, psA))));
      psB = fmaf(p2, c0, fmaf(p3, c1, fmaf(p6, c4, fmaf(p7, c5, psB))));
      Pf[k16][0] = pack2_t<TAIL_BF16>(p0, p1);
      Pf[k16][1] = pack2_t<TAIL_BF16>(p2, p3);
      Pf[k16][2] = pack2_t<TAIL_BF16>(p4, p5);
      Pf[k16][3] = pack2_t<TAIL_BF16>(p6, p7);
    }
    phiA += psA;
    phiB += psB;

    // 3. PV on sV[s] with bank-conflict-free swz64_V, precomputed va0..3, & 2-step 3-slot ring vc[3][4]
    {
      const uint32_t va0 = sVs_u32 + (uint32_t)swz64_V(v_mat_r, 0 + v_cc0) * 2u;
      const uint32_t va1 = sVs_u32 + (uint32_t)swz64_V(v_mat_r, 2 + v_cc0) * 2u;
      const uint32_t va2 = sVs_u32 + (uint32_t)swz64_V(v_mat_r, 4 + v_cc0) * 2u;
      const uint32_t va3 = sVs_u32 + (uint32_t)swz64_V(v_mat_r, 6 + v_cc0) * 2u;
      uint32_t vc[2][4];
      ldmatrix_x4_trans(vc[0][0], vc[0][1], vc[0][2], vc[0][3], va0);
#pragma unroll
      for (int step = 0; step < 32; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int k16 = step >> 3, d16 = step & 7;
        if (step + 1 < 32) {
          const int sn = step + 1;
          const int kn = sn >> 3, dn = sn & 7;
          const uint32_t vbase = ((dn & 3) == 0) ? va0 : (((dn & 3) == 1) ? va1 : (((dn & 3) == 2) ? va2 : va3));
          const uint32_t vimm = (uint32_t)((dn >> 2) * (TAIL_C * 64 * 2) + kn * (16 * 64 * 2));
          ldmatrix_x4_trans(vc[nxt][0], vc[nxt][1], vc[nxt][2], vc[nxt][3], vbase + vimm);
        }
        mma_m16n8k16_f32_t<TAIL_BF16>(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                                      Pf[k16][0], Pf[k16][1], Pf[k16][2], Pf[k16][3], vc[cur][0], vc[cur][1]);
        mma_m16n8k16_f32_t<TAIL_BF16>(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                                      Pf[k16][0], Pf[k16][1], Pf[k16][2], Pf[k16][3], vc[cur][2], vc[cur][3]);
      }
    }

    if (tile + 1 < CKC / TAIL_C) {
      cp_wait<0>();
      __syncthreads();
    }
  }

  const float lam = lam_s[h];
  const float tw = *tailw_ptr;
  const bool has_sink = (sinks != nullptr);
  const float sk_val = has_sink ? (sinks[h] * LOG2E) : -INFINITY;

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif

  const int jA = qs + rowA;
  const int jB = qs + rowB;
  const bool activeA = jA < N;
  const bool activeB = jB < N;
  const float leA = activeA ? attn_lse[(size_t)h * N + jA] : -INFINITY;
  const float leB = activeB ? attn_lse[(size_t)h * N + jB] : -INFINITY;

  const float maxA = fmaxf(fmaxf(leA, mA), sk_val);
  const float maxB = fmaxf(fmaxf(leB, mB), sk_val);
  const float exA = exp2f(leA - maxA), stA = exp2f(mA - maxA);
  const float exB = exp2f(leB - maxB), stB = exp2f(mB - maxB);
  const float skA = has_sink ? exp2f(sk_val - maxA) : 0.f;
  const float skB = has_sink ? exp2f(sk_val - maxB) : 0.f;

  const float phA = stA * phiA, phB = stB * phiB;
  const bool badA = phA <= 1.0e-6f * exA;
  const bool badB = phB <= 1.0e-6f * exB;

  const float denA = fmaxf(exA + (badA ? 0.f : phA * tw) + skA, 1.0e-12f);
  const float denB = fmaxf(exB + (badB ? 0.f : phB * tw) + skB, 1.0e-12f);
  const float exactWeightA = exA / denA;
  const float exactWeightB = exB / denB;
  const float tailWeightA = badA ? 0.f : (stA * tw * lam / denA);
  const float tailWeightB = badB ? 0.f : (stB * tw * lam / denB);

  uint16_t *sMerge = (uint16_t *)tail_stage_raw;
  __syncthreads();
  for (int i = tid; i < TAIL192_Q * 16; i += TAIL192_T) {
    const int r = i >> 4, c = i & 15;
    const int j = qs + r;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (j < N) v = __ldcs(&((const uint4 *)(attn_out + ((size_t)h * N + j) * DIM))[c]);
    ((uint4 *)(sMerge + r * TAIL_PITCH))[c] = v;
  }
  __syncthreads();

  if (activeA && (!badA || has_sink)) {
    uint32_t *pA = (uint32_t *)(sMerge + rowA * TAIL_PITCH) + q4;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const float2 ef = unpack2_t<IS_BF16>(pA[4 * d]);
      const float x0 = fmaf(tailWeightA, O[d][0], exactWeightA * ef.x);
      const float x1 = fmaf(tailWeightA, O[d][1], exactWeightA * ef.y);
      pA[4 * d] = pack2_t<IS_BF16>(x0, x1);
    }
  }
  if (activeB && (!badB || has_sink)) {
    uint32_t *pB = (uint32_t *)(sMerge + rowB * TAIL_PITCH) + q4;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const float2 ef = unpack2_t<IS_BF16>(pB[4 * d]);
      const float x0 = fmaf(tailWeightB, O[d][2], exactWeightB * ef.x);
      const float x1 = fmaf(tailWeightB, O[d][3], exactWeightB * ef.y);
      pB[4 * d] = pack2_t<IS_BF16>(x0, x1);
    }
  }
  __syncthreads();
  for (int i = tid; i < TAIL192_Q * 16; i += TAIL192_T) {
    const int r = i >> 4, c = i & 15;
    if (qs + r < N) {
      ((uint4 *)(out + ((size_t)h * N + sOrig[r]) * DIM))[c] =
          ((const uint4 *)(sMerge + r * TAIL_PITCH))[c];
    }
  }
}

static bool g_tail_attr_f16_cg = false;
static bool g_tail_attr_bf16_cg = false;
static bool g_tail_attr_f16_ca = false;
static bool g_tail_attr_bf16_ca = false;



static bool g_tail128_attr_f16 = false;
static bool g_tail128_attr_bf16 = false;
static bool g_tail128_attr_bf16_tbf16 = false;
static bool g_tail128_attr_bf16_tbf16_fq = false;
static bool g_tail192_attr_f16_cg = false;
static bool g_tail192_attr_bf16_cg = false;
static bool g_tail192_attr_f16_ca = false;
static bool g_tail192_attr_bf16_ca = false;
static bool g_tail192_attr_bf16_tbf16_ca = false;

template <typename Fn>
static inline void launch_tail_ex(Fn fn, dim3 grid, dim3 block, int smem,
                                  cudaStream_t stream, bool use_pdl,
                                  const uint16_t *attn_out, const float *attn_lse, const half *QU,
                                  const half *cks, const half *sumv, const int *ksz,
                                  const uint8_t *union_bits, const int *qlab, const int *qperm,
                                  const float *lam_s, const float *tailw, const float *sinks,
                                  uint16_t *out, int N, int CQ) {
  if (use_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, fn, attn_out, attn_lse, QU, cks, sumv, ksz,
                       union_bits, qlab, qperm, lam_s, tailw, sinks, out, N, CQ);
  } else {
    fn<<<grid, block, smem, stream>>>(attn_out, attn_lse, QU, cks, sumv, ksz,
                                      union_bits, qlab, qperm, lam_s, tailw, sinks, out, N, CQ);
  }
}

template <typename KernelFn>
static inline void launch_tail_fused_ex(KernelFn fn, dim3 grid, dim3 block, int smem, cudaStream_t stream,
                                        bool use_pdl,
                                        const uint16_t *attn_out, const float *attn_lse, const half *Q_in,
                                        const half *cks, const half *sumv, const int *ksz,
                                        const uint8_t *union_bits, const int *qlab, const int *qperm,
                                        const float *lam_s, const float *tailw, const float *sinks,
                                        uint16_t *out, int N, int CQ, const half *UqT_in) {
  if (use_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, fn, attn_out, attn_lse, Q_in, cks, sumv, ksz,
                       union_bits, qlab, qperm, lam_s, tailw, sinks, out, N, CQ, UqT_in);
  } else {
    fn<<<grid, block, smem, stream>>>(attn_out, attn_lse, Q_in, cks, sumv, ksz,
                                      union_bits, qlab, qperm, lam_s, tailw, sinks, out, N, CQ, UqT_in);
  }
}

void launch_tail_merge(const void *attn_out, const void *attn_lse, const void *QU,
                       const void *cks, const void *sumv, const void *ksz,
                       const void *union_bits, const void *qlab, const void *qperm,
                       const void *lam_s, const void *tailw, const void *sinks,
                       void *out, int H, int N, int CQ, bool is_bf16, bool tail_is_bf16,
                       cudaStream_t stream, const void *Q_in = nullptr, const void *UqT_in = nullptr) {
  if (g_nsm == 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, dev);
  }
  const char *tmode = getenv("T2T_TAIL_MODE");
  const char *pdl_env = getenv("T2T_TAIL_PDL");
  const bool use_pdl = !(pdl_env && strcmp(pdl_env, "0") == 0);
  const bool force_q64 = (tmode && (strcmp(tmode, "q64_cg") == 0 || strcmp(tmode, "q64_ca") == 0));
  const bool force_q192 = (tmode && (strcmp(tmode, "q192") == 0 || strcmp(tmode, "q192_cg") == 0 || strcmp(tmode, "q192_ca") == 0));
  const bool use_q192 = force_q192;
  const bool use_q128 = !force_q64 && !use_q192;
  const bool use_ca = tmode ? (strcmp(tmode, "q64_ca") == 0 || strcmp(tmode, "q192_ca") == 0) : false;
  if (use_q192) {
    dim3 grid((N + TAIL192_Q - 1) / TAIL192_Q, H);
    if (is_bf16 && tail_is_bf16) {
      if (!g_tail192_attr_bf16_tbf16_ca) {
        cudaFuncSetAttribute(tail_mma_sm120_q192_kernel<true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)TAIL192_STAGE_SMEM);
        g_tail192_attr_bf16_tbf16_ca = true;
      }
      launch_tail_ex(tail_mma_sm120_q192_kernel<true, true, true>, grid, dim3(TAIL192_T), TAIL192_STAGE_SMEM,
                     stream, use_pdl, (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)QU,
                     (const half *)cks, (const half *)sumv, (const int *)ksz,
                     (const uint8_t *)union_bits, (const int *)qlab, (const int *)qperm,
                     (const float *)lam_s, (const float *)tailw, (const float *)sinks,
                     (uint16_t *)out, N, CQ);
    } else if (is_bf16) {
      if (use_ca) {
        if (!g_tail192_attr_bf16_ca) {
          cudaFuncSetAttribute(tail_mma_sm120_q192_kernel<true, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)TAIL192_STAGE_SMEM);
          g_tail192_attr_bf16_ca = true;
        }
        launch_tail_ex(tail_mma_sm120_q192_kernel<true, true, false>, grid, dim3(TAIL192_T), TAIL192_STAGE_SMEM,
                       stream, use_pdl, (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)QU,
                       (const half *)cks, (const half *)sumv, (const int *)ksz,
                       (const uint8_t *)union_bits, (const int *)qlab, (const int *)qperm,
                       (const float *)lam_s, (const float *)tailw, (const float *)sinks,
                       (uint16_t *)out, N, CQ);
      } else {
        if (!g_tail192_attr_bf16_cg) {
          cudaFuncSetAttribute(tail_mma_sm120_q192_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)TAIL192_STAGE_SMEM);
          g_tail192_attr_bf16_cg = true;
        }
        launch_tail_ex(tail_mma_sm120_q192_kernel<true, false>, grid, dim3(TAIL192_T), TAIL192_STAGE_SMEM,
                       stream, use_pdl, (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)QU,
                       (const half *)cks, (const half *)sumv, (const int *)ksz,
                       (const uint8_t *)union_bits, (const int *)qlab, (const int *)qperm,
                       (const float *)lam_s, (const float *)tailw, (const float *)sinks,
                       (uint16_t *)out, N, CQ);
      }
    } else {
      if (use_ca) {
        if (!g_tail192_attr_f16_ca) {
          cudaFuncSetAttribute(tail_mma_sm120_q192_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)TAIL192_STAGE_SMEM);
          g_tail192_attr_f16_ca = true;
        }
        launch_tail_ex(tail_mma_sm120_q192_kernel<false, true>, grid, dim3(TAIL192_T), TAIL192_STAGE_SMEM,
                       stream, use_pdl, (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)QU,
                       (const half *)cks, (const half *)sumv, (const int *)ksz,
                       (const uint8_t *)union_bits, (const int *)qlab, (const int *)qperm,
                       (const float *)lam_s, (const float *)tailw, (const float *)sinks,
                       (uint16_t *)out, N, CQ);
      } else {
        if (!g_tail192_attr_f16_cg) {
          cudaFuncSetAttribute(tail_mma_sm120_q192_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)TAIL192_STAGE_SMEM);
          g_tail192_attr_f16_cg = true;
        }
        launch_tail_ex(tail_mma_sm120_q192_kernel<false, false>, grid, dim3(TAIL192_T), TAIL192_STAGE_SMEM,
                       stream, use_pdl, (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)QU,
                       (const half *)cks, (const half *)sumv, (const int *)ksz,
                       (const uint8_t *)union_bits, (const int *)qlab, (const int *)qperm,
                       (const float *)lam_s, (const float *)tailw, (const float *)sinks,
                       (uint16_t *)out, N, CQ);
      }
    }
  } else if (use_q128) {
    dim3 grid((N + TAIL128_Q - 1) / TAIL128_Q, H);
    if (is_bf16 && tail_is_bf16 && Q_in != nullptr && UqT_in != nullptr) {
      if (!g_tail128_attr_bf16_tbf16_fq) {
        cudaFuncSetAttribute(tail_mma_sm120_q128_kernel<true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)TAIL128_STAGE_SMEM);
        g_tail128_attr_bf16_tbf16_fq = true;
      }
      launch_tail_fused_ex(tail_mma_sm120_q128_kernel<true, true, true>, grid, dim3(TAIL128_T), TAIL128_STAGE_SMEM,
                           stream, use_pdl, (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)Q_in,
                           (const half *)cks, (const half *)sumv, (const int *)ksz,
                           (const uint8_t *)union_bits, (const int *)qlab, (const int *)qperm,
                           (const float *)lam_s, (const float *)tailw, (const float *)sinks,
                           (uint16_t *)out, N, CQ, (const half *)UqT_in);
    } else if (is_bf16 && tail_is_bf16) {
      if (!g_tail128_attr_bf16_tbf16) {
        cudaFuncSetAttribute(tail_mma_sm120_q128_kernel<true, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)TAIL128_STAGE_SMEM);
        g_tail128_attr_bf16_tbf16 = true;
      }
      launch_tail_fused_ex(tail_mma_sm120_q128_kernel<true, true, false>, grid, dim3(TAIL128_T), TAIL128_STAGE_SMEM,
                           stream, use_pdl, (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)QU,
                           (const half *)cks, (const half *)sumv, (const int *)ksz,
                           (const uint8_t *)union_bits, (const int *)qlab, (const int *)qperm,
                           (const float *)lam_s, (const float *)tailw, (const float *)sinks,
                           (uint16_t *)out, N, CQ, nullptr);
    } else if (is_bf16) {
      if (!g_tail128_attr_bf16) {
        cudaFuncSetAttribute(tail_mma_sm120_q128_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)TAIL128_STAGE_SMEM);
        g_tail128_attr_bf16 = true;
      }
      launch_tail_fused_ex(tail_mma_sm120_q128_kernel<true, false, false>, grid, dim3(TAIL128_T), TAIL128_STAGE_SMEM,
                           stream, use_pdl, (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)QU,
                           (const half *)cks, (const half *)sumv, (const int *)ksz,
                           (const uint8_t *)union_bits, (const int *)qlab, (const int *)qperm,
                           (const float *)lam_s, (const float *)tailw, (const float *)sinks,
                           (uint16_t *)out, N, CQ, nullptr);
    } else {
      if (!g_tail128_attr_f16) {
        cudaFuncSetAttribute(tail_mma_sm120_q128_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)TAIL128_STAGE_SMEM);
        g_tail128_attr_f16 = true;
      }
      launch_tail_fused_ex(tail_mma_sm120_q128_kernel<false, false, false>, grid, dim3(TAIL128_T), TAIL128_STAGE_SMEM,
                           stream, use_pdl, (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)QU,
                           (const half *)cks, (const half *)sumv, (const int *)ksz,
                           (const uint8_t *)union_bits, (const int *)qlab, (const int *)qperm,
                           (const float *)lam_s, (const float *)tailw, (const float *)sinks,
                           (uint16_t *)out, N, CQ, nullptr);
    }
  } else {
    dim3 grid((N + TAIL_Q - 1) / TAIL_Q, H);
    if (is_bf16) {
      if (use_ca) {
        if (!g_tail_attr_bf16_ca) {
          cudaFuncSetAttribute(tail_mma_sm120_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)TAIL_STAGE_SMEM);
          g_tail_attr_bf16_ca = true;
        }
        launch_tail_ex(tail_mma_sm120_kernel<true, true>, grid, dim3(TAIL_T), TAIL_STAGE_SMEM,
                       stream, use_pdl, (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)QU,
                       (const half *)cks, (const half *)sumv, (const int *)ksz,
                       (const uint8_t *)union_bits, (const int *)qlab, (const int *)qperm,
                       (const float *)lam_s, (const float *)tailw, (const float *)sinks,
                       (uint16_t *)out, N, CQ);
      } else {
        if (!g_tail_attr_bf16_cg) {
          cudaFuncSetAttribute(tail_mma_sm120_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)TAIL_STAGE_SMEM);
          g_tail_attr_bf16_cg = true;
        }
        launch_tail_ex(tail_mma_sm120_kernel<true, false>, grid, dim3(TAIL_T), TAIL_STAGE_SMEM,
                       stream, use_pdl, (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)QU,
                       (const half *)cks, (const half *)sumv, (const int *)ksz,
                       (const uint8_t *)union_bits, (const int *)qlab, (const int *)qperm,
                       (const float *)lam_s, (const float *)tailw, (const float *)sinks,
                       (uint16_t *)out, N, CQ);
      }
    } else {
      if (use_ca) {
        if (!g_tail_attr_f16_ca) {
          cudaFuncSetAttribute(tail_mma_sm120_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)TAIL_STAGE_SMEM);
          g_tail_attr_f16_ca = true;
        }
        launch_tail_ex(tail_mma_sm120_kernel<false, true>, grid, dim3(TAIL_T), TAIL_STAGE_SMEM,
                       stream, use_pdl, (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)QU,
                       (const half *)cks, (const half *)sumv, (const int *)ksz,
                       (const uint8_t *)union_bits, (const int *)qlab, (const int *)qperm,
                       (const float *)lam_s, (const float *)tailw, (const float *)sinks,
                       (uint16_t *)out, N, CQ);
      } else {
        if (!g_tail_attr_f16_cg) {
          cudaFuncSetAttribute(tail_mma_sm120_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)TAIL_STAGE_SMEM);
          g_tail_attr_f16_cg = true;
        }
        launch_tail_ex(tail_mma_sm120_kernel<false, false>, grid, dim3(TAIL_T), TAIL_STAGE_SMEM,
                       stream, use_pdl, (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)QU,
                       (const half *)cks, (const half *)sumv, (const int *)ksz,
                       (const uint8_t *)union_bits, (const int *)qlab, (const int *)qperm,
                       (const float *)lam_s, (const float *)tailw, (const float *)sinks,
                       (uint16_t *)out, N, CQ);
      }
    }
  }
}

// =========================================================================
// SM120 Native FP8 E4M3 (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32)
// QTILE=64 (4 warps = 128 threads/CTA), BN=64, NSTAGE=2, 42.8 KiB SMEM
// => 2 CTAs/SM (376 persistent CTAs on 188 SMs!), 935.6 TFLOPS Tensor Core peak!
// Zero extra quantize kernel: per-row Q E4M3 quant in prologue, per-token K/V
// scales fused in gather, full-range per-tile-row P E4M3 quant with d16-outer
// k32-inner PV (only 8 temp O_tile regs => ~160 regs/thread, ZERO spills!).
// =========================================================================
#define FP8_QT 64
#define FP8_BN 64
#define FP8_THREADS 128
#define FP8_STG (FP8_BN * 128)  // 8192 bytes per K or V stage (8 KiB)
#define FP8_PBIAS 8.0f
#define FP8_MMARGIN 1.0f

__device__ __forceinline__ int swz128b(int r, int cc) {
  return r * 128 + ((cc ^ (r & 7)) << 4);
}

__device__ __forceinline__ int swz32b(int r, int cc) {
  // 32 bytes/row = 2 chunks of 16B: XOR chunk bit with (r >> 2) & 1 so 4 rows x 32B fill 32 banks!
  return r * 32 + ((cc ^ ((r >> 2) & 1)) << 4);
}

__device__ __forceinline__ uint32_t cvt_e4m3x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ void mma_m16n8k32_f32_e4m3(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int blk_scan128(int v, int *ws, int &total) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int y = __shfl_up_sync(FULLM, x, d);
    if (lane >= d) x += y;
  }
  __syncthreads();
  if (lane == 31) ws[warp] = x;
  __syncthreads();
  if (threadIdx.x == 0) {
    int acc = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { int t = ws[i]; ws[i] = acc; acc += t; }
    ws[4] = acc;
  }
  __syncthreads();
  total = ws[4];
  return x - v + ws[warp];
}

template <bool IS_BF16>
__global__ __launch_bounds__(FP8_THREADS, 2) void attn_kernel_sm120_fp8(
    const uint16_t *__restrict__ q,
    const uint8_t *__restrict__ kp_fp8,
    const float *__restrict__ k_scale,
    const uint8_t *__restrict__ vp_fp8,
    const float *__restrict__ v_amax_ch,
    const uint8_t *__restrict__ ub,
    const int *__restrict__ qperm,
    const int *__restrict__ k_off,
    uint16_t *__restrict__ out,
    float *__restrict__ lse,
    const int4 *__restrict__ tasks,
    int *__restrict__ counters,
    int H, int N, int CQ,
    const int *__restrict__ kv_lens) {
  extern __shared__ __align__(1024) char smem_raw[];
  uint8_t *sK = (uint8_t *)smem_raw;                   // 2 x 8 KiB = 16 KiB (aliased as sQ_fp8 in prologue)
  uint8_t *sV = sK + NSTAGE * FP8_STG;                 // 2 x 8 KiB = 16 KiB
  float *sKSc = (float *)(sV + NSTAGE * FP8_STG);      // 2 x 64 floats = 512 B
  float *sQSc = sKSc + NSTAGE * FP8_BN;                // 64 floats = 256 B
  int *sInt = (int *)(sQSc + FP8_QT);
  int *sGidx = sInt;                                   // 2 x 64 ints = 512 B
  int *sWs = sGidx + 128;                              // 16 ints
  int *sMisc = sWs + 16;                               // 8 ints
  int *sSelStart = sMisc + 8;                          // 1024 ints
  int *sSelCum = sSelStart + 1024;                     // 1025 ints

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;
  const int numTasks = counters[0];
  const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;

  const int ld_cc = tid & 7;
  const int ld_r0 = tid >> 3;

  while (true) {
    __syncthreads();
    if (tid == 0) sMisc[0] = atomicAdd(&counters[1], 1);
    __syncthreads();
    const int ti = sMisc[0];
    if (ti >= numTasks) break;

    const int4 tk = tasks[ti];
    const int h = tk.x, qc = tk.y, qs = tk.z, qrows = tk.w;
    const int kvlen = kv_lens[(size_t)h * CQ + qc];
    const size_t rowbase = (size_t)h * N + qs;

    if (kvlen == 0) {
      for (int i = tid; i < qrows * 64; i += FP8_THREADS) {
        int r = i >> 6, cidx = i & 63;
        ((uint32_t *)(out + (rowbase + r) * DIM))[cidx] = 0u;
      }
      for (int r = tid; r < qrows; r += FP8_THREADS)
        lse[rowbase + r] = -INFINITY;
      continue;
    }

    // 1. Build merged selected-key runs (128 threads x 16 clusters = 2048)
    {
      const int *koh = k_off + (size_t)h * (CKC + 1);
      const uint8_t *ubr = ub + ((size_t)h * CQ + qc) * (CKC / 8);
      const int c0 = tid * 16;
      const uint16_t bw = *(const uint16_t *)(ubr + tid * 2);
      const int base0 = koh[c0];
      bool pne0 = false;
      if (c0 > 0) {
        int pm1 = koh[c0 - 1];
        pne0 = (((ubr[(c0 - 1) >> 3] >> ((c0 - 1) & 7)) & 1u) != 0u) && (base0 > pm1);
      }
      int cnt = 0, sz = 0;
      {
        int prev = base0;
        bool pne = pne0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          int nx = koh[c0 + j + 1];
          bool cne = (((bw >> j) & 1u) != 0u) && (nx > prev);
          if (cne) {
            if (!pne) cnt++;
            sz += nx - prev;
          }
          pne = cne;
          prev = nx;
        }
      }
      int totc, tots;
      int k = blk_scan128(cnt, sWs, totc);
      int p = blk_scan128(sz, sWs, tots);
      {
        int prev = base0;
        bool pne = pne0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          int nx = koh[c0 + j + 1];
          bool cne = (((bw >> j) & 1u) != 0u) && (nx > prev);
          if (cne) {
            if (!pne) {
              sSelStart[k] = prev;
              sSelCum[k] = p;
              k++;
            }
            p += nx - prev;
          }
          pne = cne;
          prev = nx;
        }
      }
      if (tid == 0) {
        sSelCum[totc] = tots;
        sMisc[2] = totc;
      }
    }

    // 2. Per-row Q -> FP8 E4M3 quantization in registers -> sQ_fp8 -> Qf[4][4]
    uint32_t Qf[4][4];
    {
      uint8_t *sQ = sK;
      const int q_cc = lane >> 2;
      const int q_bo = (lane & 3) << 2;
      for (int rl = 0; rl < 16; ++rl) {
        int r = warp * 16 + rl;
        uint32_t q4b = 0u;
        if (r < qrows) {
          int orig = qperm[rowbase + r];
          uint2 v = *reinterpret_cast<const uint2 *>(q + ((size_t)h * N + orig) * DIM + lane * 4);
          float2 f0 = unpack2_t<IS_BF16>(v.x);
          float2 f1 = unpack2_t<IS_BF16>(v.y);
          float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
          for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(FULLM, am, m));
          float qs_r = fmaxf(am * (1.0f / 448.0f), 1e-6f);
          float inv = 1.0f / qs_r;
          q4b = cvt_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
          if (lane == 0) sQSc[r] = qs_r * qk_scale;
        } else if (lane == 0) {
          sQSc[r] = qk_scale;
        }
        *reinterpret_cast<uint32_t *>(sQ + swz128b(r, q_cc) + q_bo) = q4b;
      }
      __syncwarp();
      const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
      const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
      for (int k32 = 0; k32 < 4; ++k32) {
        const int cc = k32 * 2 + qcol_off;
        uint32_t addr = (uint32_t)__cvta_generic_to_shared(sQ + swz128b(qrow_w, cc));
        ldmatrix_x4(Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], addr);
      }
    }

    const int nsel = sMisc[2];
    const int ntiles = (kvlen + FP8_BN - 1) / FP8_BN;
    int cur = 0;
    if (tid < FP8_BN) {
      while (cur + 2 < nsel && sSelCum[cur + 2] <= tid) cur += 2;
      if (cur + 1 < nsel && sSelCum[cur + 1] <= tid) cur++;
      sGidx[tid] = (tid < kvlen) ? (sSelStart[cur] + tid - sSelCum[cur]) : -1;
      if (1 < ntiles) {
        int pn = FP8_BN + tid;
        while (cur + 2 < nsel && sSelCum[cur + 2] <= pn) cur += 2;
        if (cur + 1 < nsel && sSelCum[cur + 1] <= pn) cur++;
        sGidx[FP8_BN + tid] = (pn < kvlen) ? (sSelStart[cur] + pn - sSelCum[cur]) : -1;
      }
    }
    __syncthreads();

    // 3. Prologue: issue tile 0 K_fp8 + V_fp8 + k_scale into stage 0
    const uint8_t *kbase = kp_fp8 + (size_t)h * N * DIM + ld_cc * 16;
    const uint8_t *vbase = vp_fp8 + (size_t)h * N * DIM + ld_cc * 16;
    const float *ksc_h = k_scale + (size_t)h * N;
    {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        int r = ld_r0 + u * 16;
        int gidx = sGidx[r];
        uint32_t dk = (uint32_t)__cvta_generic_to_shared(sK + swz128b(r, ld_cc));
        uint32_t dv = (uint32_t)__cvta_generic_to_shared(sV + swz128b(r, ld_cc));
        cp16(dk, kbase + (gidx >= 0 ? (size_t)gidx * DIM : 0), gidx >= 0 ? 16 : 0);
        cp16(dv, vbase + (gidx >= 0 ? (size_t)gidx * DIM : 0), gidx >= 0 ? 16 : 0);
      }
      cp_commit();
      if (tid < FP8_BN) {
        int gidx = sGidx[tid];
        sKSc[tid] = (gidx >= 0) ? ksc_h[gidx] : 0.f;
      }
    }

    const float qscA = sQSc[warp * 16 + g_id];
    const float qscB = sQSc[warp * 16 + g_id + 8];

    float O[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
    }
    float mA = -INFINITY, mB = -INFINITY;
    float lA = 0.f, lB = 0.f;

    // 4. Main FP8 KV loop: direct-accumulate O, P_BIAS=8.0, ZERO O_tile / ZERO pmA / ZERO fmaf!
#pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      const int s = t & 1;
      const int ns = s ^ 1;

      if (t + 1 < ntiles) {
        uint8_t *sKn = sK + ns * FP8_STG;
        uint8_t *sVn = sV + ns * FP8_STG;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          int r = ld_r0 + u * 16;
          int gidx = sGidx[ns * FP8_BN + r];
          uint32_t dk = (uint32_t)__cvta_generic_to_shared(sKn + swz128b(r, ld_cc));
          uint32_t dv = (uint32_t)__cvta_generic_to_shared(sVn + swz128b(r, ld_cc));
          cp16(dk, kbase + (gidx >= 0 ? (size_t)gidx * DIM : 0), gidx >= 0 ? 16 : 0);
          cp16(dv, vbase + (gidx >= 0 ? (size_t)gidx * DIM : 0), gidx >= 0 ? 16 : 0);
        }
        cp_commit();
        if (tid < FP8_BN) {
          int gidx = sGidx[ns * FP8_BN + tid];
          sKSc[ns * FP8_BN + tid] = (gidx >= 0) ? ksc_h[gidx] : 0.f;
        }
        cp_wait<1>();
      } else {
        cp_wait<0>();
      }
      __syncthreads();

      const uint8_t *sKs = sK + s * FP8_STG;
      const uint8_t *sVs = sV + s * FP8_STG;
      const float *kscs = sKSc + s * FP8_BN;

      // 4a. FP8 QK^T: 32 mma.sync.m16n8k32 with register-pipelined LDSM
      float S[8][4];
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f;
      }
      uint32_t kb[4][4];
      {
        const int cc0 = (mat & 1);
#pragma unroll
        for (int n16 = 0; n16 < 4; ++n16) {
          const int krow = n16 * 16 + ((mat >> 1) << 3) + r8;
          uint32_t addr = (uint32_t)__cvta_generic_to_shared(sKs + swz128b(krow, cc0));
          ldmatrix_x4(kb[n16][0], kb[n16][1], kb[n16][2], kb[n16][3], addr);
        }
      }
#pragma unroll
      for (int k32 = 0; k32 < 4; ++k32) {
        uint32_t kb_n[4][4];
        if (k32 + 1 < 4) {
          const int cc = (k32 + 1) * 2 + (mat & 1);
#pragma unroll
          for (int n16 = 0; n16 < 4; ++n16) {
            const int krow = n16 * 16 + ((mat >> 1) << 3) + r8;
            uint32_t addr = (uint32_t)__cvta_generic_to_shared(sKs + swz128b(krow, cc));
            ldmatrix_x4(kb_n[n16][0], kb_n[n16][1], kb_n[n16][2], kb_n[n16][3], addr);
          }
        }
#pragma unroll
        for (int n16 = 0; n16 < 4; ++n16) {
          mma_m16n8k32_f32_e4m3(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[n16][0], kb[n16][1]);
          mma_m16n8k32_f32_e4m3(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[n16][2], kb[n16][3]);
        }
        if (k32 + 1 < 4) {
#pragma unroll
          for (int n16 = 0; n16 < 4; ++n16) {
            kb[n16][0] = kb_n[n16][0]; kb[n16][1] = kb_n[n16][1];
            kb[n16][2] = kb_n[n16][2]; kb[n16][3] = kb_n[n16][3];
          }
        }
      }

      // 4b. Online softmax with P_BIAS=8.0f -> P lands directly in E4M3 [0, 256] (ZERO pmA/invPA/wA!)
      const int valid = kvlen - t * FP8_BN;
      float ra = -INFINITY, rb = -INFINITY;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        int col0 = n * 8 + 2 * q4;
        float ks0 = kscs[col0], ks1 = kscs[col0 + 1];
        S[n][0] = (col0 < valid) ? (S[n][0] * ks0 * qscA) : -INFINITY;
        S[n][1] = (col0 + 1 < valid) ? (S[n][1] * ks1 * qscA) : -INFINITY;
        S[n][2] = (col0 < valid) ? (S[n][2] * ks0 * qscB) : -INFINITY;
        S[n][3] = (col0 + 1 < valid) ? (S[n][3] * ks1 * qscB) : -INFINITY;
        ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
        rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
      }
      ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
      rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
      ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
      rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

      const float nmA = (ra > mA) ? (ra + FP8_MMARGIN) : mA;
      const float nmB = (rb > mB) ? (rb + FP8_MMARGIN) : mB;
      const float cA = exp2f(mA - nmA);
      const float cB = exp2f(mB - nmB);
      if (__any_sync(FULLM, (cA != 1.0f) | (cB != 1.0f))) {
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          O[d][0] *= cA; O[d][1] *= cA;
          O[d][2] *= cB; O[d][3] *= cB;
        }
        lA *= cA;
        lB *= cB;
      }
      mA = nmA;
      mB = nmB;

      const float bA = FP8_PBIAS - nmA;
      const float bB = FP8_PBIAS - nmB;
      float sa = 0.f, sb = 0.f;
      uint32_t Pf[2][4];
#pragma unroll
      for (int k32 = 0; k32 < 2; ++k32) {
        int b = 4 * k32;
        float e00 = exp2f(S[b][0] + bA),     e01 = exp2f(S[b][1] + bA);
        float e02 = exp2f(S[b][2] + bB),     e03 = exp2f(S[b][3] + bB);
        float e10 = exp2f(S[b + 1][0] + bA), e11 = exp2f(S[b + 1][1] + bA);
        float e12 = exp2f(S[b + 1][2] + bB), e13 = exp2f(S[b + 1][3] + bB);
        float e20 = exp2f(S[b + 2][0] + bA), e21 = exp2f(S[b + 2][1] + bA);
        float e22 = exp2f(S[b + 2][2] + bB), e23 = exp2f(S[b + 2][3] + bB);
        float e30 = exp2f(S[b + 3][0] + bA), e31 = exp2f(S[b + 3][1] + bA);
        float e32 = exp2f(S[b + 3][2] + bB), e33 = exp2f(S[b + 3][3] + bB);
        sa += (e00 + e01) + (e10 + e11) + (e20 + e21) + (e30 + e31);
        sb += (e02 + e03) + (e12 + e13) + (e22 + e23) + (e32 + e33);
        Pf[k32][0] = cvt_e4m3x4(e00, e01, e10, e11);
        Pf[k32][1] = cvt_e4m3x4(e02, e03, e12, e13);
        Pf[k32][2] = cvt_e4m3x4(e20, e21, e30, e31);
        Pf[k32][3] = cvt_e4m3x4(e22, e23, e32, e33);
      }
      sa += __shfl_xor_sync(FULLM, sa, 1);
      sb += __shfl_xor_sync(FULLM, sb, 1);
      sa += __shfl_xor_sync(FULLM, sa, 2);
      sb += __shfl_xor_sync(FULLM, sb, 2);
      lA += sa;
      lB += sb;

      // 4c. FP8 PV: direct accumulation into O[16][4] with pipelined ldmatrix.x4.trans!
      const int vrow0 = mat * 8 + r8;
      const int vrow1 = 32 + vrow0;
      uint32_t vr0, vr1, vr2, vr3, wr0, wr1, wr2, wr3;
      ldmatrix_x4_trans(vr0, vr1, vr2, vr3, (uint32_t)__cvta_generic_to_shared(sVs + swz128b(vrow0, 0)));
      ldmatrix_x4_trans(wr0, wr1, wr2, wr3, (uint32_t)__cvta_generic_to_shared(sVs + swz128b(vrow1, 0)));
#pragma unroll
      for (int d16 = 0; d16 < 8; ++d16) {
        uint32_t nvr0, nvr1, nvr2, nvr3, nwr0, nwr1, nwr2, nwr3;
        if (d16 + 1 < 8) {
          ldmatrix_x4_trans(nvr0, nvr1, nvr2, nvr3, (uint32_t)__cvta_generic_to_shared(sVs + swz128b(vrow0, d16 + 1)));
          ldmatrix_x4_trans(nwr0, nwr1, nwr2, nwr3, (uint32_t)__cvta_generic_to_shared(sVs + swz128b(vrow1, d16 + 1)));
        }
        uint32_t ve0 = __byte_perm(vr0, vr1, 0x6420);
        uint32_t vo0 = __byte_perm(vr0, vr1, 0x7531);
        uint32_t ve1 = __byte_perm(vr2, vr3, 0x6420);
        uint32_t vo1 = __byte_perm(vr2, vr3, 0x7531);
        mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                              Pf[0][0], Pf[0][1], Pf[0][2], Pf[0][3], ve0, ve1);
        mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                              Pf[0][0], Pf[0][1], Pf[0][2], Pf[0][3], vo0, vo1);

        uint32_t we0 = __byte_perm(wr0, wr1, 0x6420);
        uint32_t wo0 = __byte_perm(wr0, wr1, 0x7531);
        uint32_t we1 = __byte_perm(wr2, wr3, 0x6420);
        uint32_t wo1 = __byte_perm(wr2, wr3, 0x7531);
        mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                              Pf[1][0], Pf[1][1], Pf[1][2], Pf[1][3], we0, we1);
        mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                              Pf[1][0], Pf[1][1], Pf[1][2], Pf[1][3], wo0, wo1);

        if (d16 + 1 < 8) {
          vr0 = nvr0; vr1 = nvr1; vr2 = nvr2; vr3 = nvr3;
          wr0 = nwr0; wr1 = nwr1; wr2 = nwr2; wr3 = nwr3;
        }
      }

      if (t + 2 < ntiles && tid < FP8_BN) {
        int pn = (t + 2) * FP8_BN + tid;
        while (cur + 2 < nsel && sSelCum[cur + 2] <= pn) cur += 2;
        if (cur + 1 < nsel && sSelCum[cur + 1] <= pn) cur++;
        sGidx[s * FP8_BN + tid] = (pn < kvlen) ? (sSelStart[cur] + pn - sSelCum[cur]) : -1;
      }
      __syncthreads();
    }

    // 5. Epilogue: apply per-channel v_scale_ch ONCE and store BF16/FP16 + log2 LSE!
    const int r0 = warp * 16 + g_id;
    const int r1 = r0 + 8;
    const float invA = (lA > 0.f) ? (1.f / (lA * 448.0f)) : 0.f;
    const float invB = (lB > 0.f) ? (1.f / (lB * 448.0f)) : 0.f;
    const float lseA = mA + __log2f(lA) - FP8_PBIAS;
    const float lseB = mB + __log2f(lB) - FP8_PBIAS;
    const float *vam_h = v_amax_ch + (size_t)h * DIM;
    uint16_t *o0 = out + (rowbase + r0) * DIM;
    uint16_t *o1 = out + (rowbase + r1) * DIM;
#pragma unroll
    for (int d16 = 0; d16 < 8; ++d16) {
      int col = d16 * 16 + 4 * q4;
      float4 am = *reinterpret_cast<const float4 *>(vam_h + col);
      float s0 = fmaxf(am.x, 448.0f * 1e-6f);
      float s1 = fmaxf(am.y, 448.0f * 1e-6f);
      float s2 = fmaxf(am.z, 448.0f * 1e-6f);
      float s3 = fmaxf(am.w, 448.0f * 1e-6f);
      if (r0 < qrows) {
        *(uint32_t *)(o0 + col + 0) = pack2_t<IS_BF16>(O[2 * d16][0] * s0 * invA, O[2 * d16 + 1][0] * s1 * invA);
        *(uint32_t *)(o0 + col + 2) = pack2_t<IS_BF16>(O[2 * d16][1] * s2 * invA, O[2 * d16 + 1][1] * s3 * invA);
      }
      if (r1 < qrows) {
        *(uint32_t *)(o1 + col + 0) = pack2_t<IS_BF16>(O[2 * d16][2] * s0 * invB, O[2 * d16 + 1][2] * s1 * invB);
        *(uint32_t *)(o1 + col + 2) = pack2_t<IS_BF16>(O[2 * d16][3] * s2 * invB, O[2 * d16 + 1][3] * s3 * invB);
      }
    }
    if (q4 == 0) {
      if (r0 < qrows) lse[rowbase + r0] = lseA;
      if (r1 < qrows) lse[rowbase + r1] = lseB;
    }
  }
}

// =========================================================================
// SM120 Native FP8 QTILE=128, BN=128 (8 warps = 256 threads, 74.6 KiB SMEM)
// Halves L2 K+V traffic vs QTILE=64 AND halves cp.async/sync frequency via BN=128,
// with deadlock-free intra-tile 4+4 warp ping-pong (bar 1/2) overlapping TC and SFU!
// =========================================================================
#define FP8_128_QT 128
#define FP8_128_BN 128
#define FP8_128_STG (FP8_128_BN * 128)  // 16 KiB per K or V stage

template <bool IS_BF16>
__global__ __launch_bounds__(256, 1) void attn_kernel_sm120_fp8_128(
    const uint16_t *__restrict__ q,
    const uint8_t *__restrict__ kp_fp8,
    const float *__restrict__ k_scale,
    const uint8_t *__restrict__ vp_fp8,
    const float *__restrict__ v_amax_ch,
    const uint8_t *__restrict__ ub,
    const int *__restrict__ qperm,
    const int *__restrict__ k_off,
    uint16_t *__restrict__ out,
    float *__restrict__ lse,
    const int4 *__restrict__ tasks,
    int *__restrict__ counters,
    int H, int N, int CQ,
    const int *__restrict__ kv_lens) {
  extern __shared__ __align__(1024) char smem_raw[];
  uint8_t *sK = (uint8_t *)smem_raw;                        // 2 x 16 KiB = 32 KiB (sQ_fp8 aliases first 16 KiB)
  uint8_t *sV = sK + NSTAGE * FP8_128_STG;                  // 2 x 16 KiB = 32 KiB
  float *sKSc = (float *)(sV + NSTAGE * FP8_128_STG);       // 2 x 128 floats = 1 KiB
  float *sQSc = sKSc + NSTAGE * FP8_128_BN;                 // 128 floats = 512 B
  int *sInt = (int *)(sQSc + FP8_128_QT);
  int *sGidx = sInt;                                        // 2 x 128 ints = 1 KiB
  int *sWs = sGidx + 256;                                   // 16 ints
  int *sMisc = sWs + 16;                                    // 8 ints
  int *sSelStart = sMisc + 8;                               // 1024 ints
  int *sSelCum = sSelStart + 1024;                          // 1025 ints

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wg = warp >> 2;
  const int g_id = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;
  const int numTasks = counters[0];
  const float qk_scale = 0.08838834764831845f * 1.4426950408889634f;

  // 256 threads loading 128 rows x 128 bytes (1024 chunks of 16B => 4 chunks/thread for K + 4 for V!)
  const int ld_cc = tid & 7;
  const int ld_r0 = tid >> 3;  // 0..31

  while (true) {
    __syncthreads();
    if (tid == 0) sMisc[0] = atomicAdd(&counters[1], 1);
    __syncthreads();
    const int ti = sMisc[0];
    if (ti >= numTasks) break;

    const int4 tk = tasks[ti];
    const int h = tk.x, qc = tk.y, qs = tk.z, qrows = tk.w;
    const int kvlen = kv_lens[(size_t)h * CQ + qc];
    const size_t rowbase = (size_t)h * N + qs;

    if (kvlen == 0) {
      for (int i = tid; i < qrows * 64; i += 256) {
        int r = i >> 6, cidx = i & 63;
        ((uint32_t *)(out + (rowbase + r) * DIM))[cidx] = 0u;
      }
      for (int r = tid; r < qrows; r += 256)
        lse[rowbase + r] = -INFINITY;
      continue;
    }

    // 1. Build merged selected-key runs (256 threads x 8 clusters = 2048)
    {
      const int *koh = k_off + (size_t)h * (CKC + 1);
      const uint8_t *ubr = ub + ((size_t)h * CQ + qc) * (CKC / 8);
      const int c0 = tid * 8;
      const uint8_t bw = ubr[tid];
      const int base0 = koh[c0];
      bool pne0 = false;
      if (c0 > 0) {
        int pm1 = koh[c0 - 1];
        pne0 = (((ubr[(c0 - 1) >> 3] >> ((c0 - 1) & 7)) & 1u) != 0u) && (base0 > pm1);
      }
      int cnt = 0, sz = 0;
      {
        int prev = base0;
        bool pne = pne0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int nx = koh[c0 + j + 1];
          bool cne = (((bw >> j) & 1u) != 0u) && (nx > prev);
          if (cne) {
            if (!pne) cnt++;
            sz += nx - prev;
          }
          pne = cne;
          prev = nx;
        }
      }
      int totc, tots;
      int k = blk_scan256(cnt, sWs, totc);
      int p = blk_scan256(sz, sWs, tots);
      {
        int prev = base0;
        bool pne = pne0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int nx = koh[c0 + j + 1];
          bool cne = (((bw >> j) & 1u) != 0u) && (nx > prev);
          if (cne) {
            if (!pne) {
              sSelStart[k] = prev;
              sSelCum[k] = p;
              k++;
            }
            p += nx - prev;
          }
          pne = cne;
          prev = nx;
        }
      }
      if (tid == 0) {
        sSelCum[totc] = tots;
        sMisc[2] = totc;
      }
    }

    // 2. Per-row Q -> FP8 E4M3 quantization in registers -> sQ_fp8 -> Qf[4][4]
    uint32_t Qf[4][4];
    {
      uint8_t *sQ = sK;
      const int q_cc = lane >> 2;
      const int q_bo = (lane & 3) << 2;
      for (int rl = 0; rl < 16; ++rl) {
        int r = warp * 16 + rl;
        uint32_t q4b = 0u;
        if (r < qrows) {
          int orig = qperm[rowbase + r];
          uint2 v = *reinterpret_cast<const uint2 *>(q + ((size_t)h * N + orig) * DIM + lane * 4);
          float2 f0 = unpack2_t<IS_BF16>(v.x);
          float2 f1 = unpack2_t<IS_BF16>(v.y);
          float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
          for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(FULLM, am, m));
          float qs_r = fmaxf(am * (1.0f / 448.0f), 1e-6f);
          float inv = 1.0f / qs_r;
          q4b = cvt_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
          if (lane == 0) sQSc[r] = qs_r * qk_scale;
        } else if (lane == 0) {
          sQSc[r] = qk_scale;
        }
        *reinterpret_cast<uint32_t *>(sQ + swz128b(r, q_cc) + q_bo) = q4b;
      }
      __syncwarp();
      const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
      const int qcol_off = (mat >= 2) ? 1 : 0;
#pragma unroll
      for (int k32 = 0; k32 < 4; ++k32) {
        const int cc = k32 * 2 + qcol_off;
        uint32_t addr = (uint32_t)__cvta_generic_to_shared(sQ + swz128b(qrow_w, cc));
        ldmatrix_x4(Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], addr);
      }
    }

    const int nsel = sMisc[2];
    const int ntiles = (kvlen + FP8_128_BN - 1) / FP8_128_BN;
    int cur = 0;
    if (tid < FP8_128_BN) {
      while (cur + 2 < nsel && sSelCum[cur + 2] <= tid) cur += 2;
      if (cur + 1 < nsel && sSelCum[cur + 1] <= tid) cur++;
      sGidx[tid] = (tid < kvlen) ? (sSelStart[cur] + tid - sSelCum[cur]) : -1;
      if (1 < ntiles) {
        int pn = FP8_128_BN + tid;
        while (cur + 2 < nsel && sSelCum[cur + 2] <= pn) cur += 2;
        if (cur + 1 < nsel && sSelCum[cur + 1] <= pn) cur++;
        sGidx[FP8_128_BN + tid] = (pn < kvlen) ? (sSelStart[cur] + pn - sSelCum[cur]) : -1;
      }
    }
    __syncthreads();

    // 3. Prologue: issue tile 0 (128 keys) K_fp8 + V_fp8 + k_scale into stage 0
    const uint8_t *kbase = kp_fp8 + (size_t)h * N * DIM + ld_cc * 16;
    const uint8_t *vbase = vp_fp8 + (size_t)h * N * DIM + ld_cc * 16;
    const float *ksc_h = k_scale + (size_t)h * N;
    {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        int r = ld_r0 + u * 32;
        int gidx = sGidx[r];
        uint32_t dk = (uint32_t)__cvta_generic_to_shared(sK + swz128b(r, ld_cc));
        uint32_t dv = (uint32_t)__cvta_generic_to_shared(sV + swz128b(r, ld_cc));
        cp16(dk, kbase + (gidx >= 0 ? (size_t)gidx * DIM : 0), gidx >= 0 ? 16 : 0);
        cp16(dv, vbase + (gidx >= 0 ? (size_t)gidx * DIM : 0), gidx >= 0 ? 16 : 0);
      }
      cp_commit();
      if (tid < FP8_128_BN) {
        int gidx = sGidx[tid];
        sKSc[tid] = (gidx >= 0) ? ksc_h[gidx] : 0.f;
      }
    }

    const float qscA = sQSc[warp * 16 + g_id];
    const float qscB = sQSc[warp * 16 + g_id + 8];

    float O[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
    }
    float mA = -INFINITY, mB = -INFINITY;
    float lA = 0.f, lB = 0.f;

    auto do_qk64 = [&](const uint8_t *sK64, float (&S)[8][4]) {
#pragma unroll
      for (int n = 0; n < 8; ++n) { S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f; }
      uint32_t kb[4][4];
      {
        const int cc0 = (mat & 1);
#pragma unroll
        for (int n16 = 0; n16 < 4; ++n16) {
          const int krow = n16 * 16 + ((mat >> 1) << 3) + r8;
          ldmatrix_x4(kb[n16][0], kb[n16][1], kb[n16][2], kb[n16][3],
                      (uint32_t)__cvta_generic_to_shared(sK64 + swz128b(krow, cc0)));
        }
      }
#pragma unroll
      for (int k32 = 0; k32 < 4; ++k32) {
        uint32_t kb_n[4][4];
        if (k32 + 1 < 4) {
          const int cc = (k32 + 1) * 2 + (mat & 1);
#pragma unroll
          for (int n16 = 0; n16 < 4; ++n16) {
            const int krow = n16 * 16 + ((mat >> 1) << 3) + r8;
            ldmatrix_x4(kb_n[n16][0], kb_n[n16][1], kb_n[n16][2], kb_n[n16][3],
                        (uint32_t)__cvta_generic_to_shared(sK64 + swz128b(krow, cc)));
          }
        }
#pragma unroll
        for (int n16 = 0; n16 < 4; ++n16) {
          mma_m16n8k32_f32_e4m3(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                                Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[n16][0], kb[n16][1]);
          mma_m16n8k32_f32_e4m3(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                                Qf[k32][0], Qf[k32][1], Qf[k32][2], Qf[k32][3], kb[n16][2], kb[n16][3]);
        }
        if (k32 + 1 < 4) {
#pragma unroll
          for (int n16 = 0; n16 < 4; ++n16) {
            kb[n16][0] = kb_n[n16][0]; kb[n16][1] = kb_n[n16][1];
            kb[n16][2] = kb_n[n16][2]; kb[n16][3] = kb_n[n16][3];
          }
        }
      }
    };

    auto do_softmax64 = [&](float (&S)[8][4], const float *kscs, int valid64, uint32_t (&Pf)[2][4]) {
      float ra = -INFINITY, rb = -INFINITY;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        int col0 = n * 8 + 2 * q4;
        float ks0 = kscs[col0], ks1 = kscs[col0 + 1];
        S[n][0] = (col0 < valid64) ? (S[n][0] * ks0 * qscA) : -INFINITY;
        S[n][1] = (col0 + 1 < valid64) ? (S[n][1] * ks1 * qscA) : -INFINITY;
        S[n][2] = (col0 < valid64) ? (S[n][2] * ks0 * qscB) : -INFINITY;
        S[n][3] = (col0 + 1 < valid64) ? (S[n][3] * ks1 * qscB) : -INFINITY;
        ra = fmaxf(ra, fmaxf(S[n][0], S[n][1]));
        rb = fmaxf(rb, fmaxf(S[n][2], S[n][3]));
      }
      ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 1));
      rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 1));
      ra = fmaxf(ra, __shfl_xor_sync(FULLM, ra, 2));
      rb = fmaxf(rb, __shfl_xor_sync(FULLM, rb, 2));

      const float nmA = (ra > mA) ? (ra + FP8_MMARGIN) : mA;
      const float nmB = (rb > mB) ? (rb + FP8_MMARGIN) : mB;
      const float cA = exp2f(mA - nmA);
      const float cB = exp2f(mB - nmB);
      if (__any_sync(FULLM, (cA != 1.0f) | (cB != 1.0f))) {
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          O[d][0] *= cA; O[d][1] *= cA;
          O[d][2] *= cB; O[d][3] *= cB;
        }
        lA *= cA; lB *= cB;
      }
      mA = nmA; mB = nmB;

      const float bA = FP8_PBIAS - nmA;
      const float bB = FP8_PBIAS - nmB;
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int k32 = 0; k32 < 2; ++k32) {
        int b = 4 * k32;
        float e00 = exp2f(S[b][0] + bA),     e01 = exp2f(S[b][1] + bA);
        float e02 = exp2f(S[b][2] + bB),     e03 = exp2f(S[b][3] + bB);
        float e10 = exp2f(S[b + 1][0] + bA), e11 = exp2f(S[b + 1][1] + bA);
        float e12 = exp2f(S[b + 1][2] + bB), e13 = exp2f(S[b + 1][3] + bB);
        float e20 = exp2f(S[b + 2][0] + bA), e21 = exp2f(S[b + 2][1] + bA);
        float e22 = exp2f(S[b + 2][2] + bB), e23 = exp2f(S[b + 2][3] + bB);
        float e30 = exp2f(S[b + 3][0] + bA), e31 = exp2f(S[b + 3][1] + bA);
        float e32 = exp2f(S[b + 3][2] + bB), e33 = exp2f(S[b + 3][3] + bB);
        sa += (e00 + e01) + (e10 + e11) + (e20 + e21) + (e30 + e31);
        sb += (e02 + e03) + (e12 + e13) + (e22 + e23) + (e32 + e33);
        Pf[k32][0] = cvt_e4m3x4(e00, e01, e10, e11);
        Pf[k32][1] = cvt_e4m3x4(e02, e03, e12, e13);
        Pf[k32][2] = cvt_e4m3x4(e20, e21, e30, e31);
        Pf[k32][3] = cvt_e4m3x4(e22, e23, e32, e33);
      }
      sa += __shfl_xor_sync(FULLM, sa, 1);
      sb += __shfl_xor_sync(FULLM, sb, 1);
      sa += __shfl_xor_sync(FULLM, sa, 2);
      sb += __shfl_xor_sync(FULLM, sb, 2);
      lA += sa; lB += sb;
    };

    auto do_pv64 = [&](const uint8_t *sV64, const uint32_t (&Pf)[2][4]) {
      const int vrow0 = mat * 8 + r8;
      const int vrow1 = 32 + vrow0;
      uint32_t vr0, vr1, vr2, vr3, wr0, wr1, wr2, wr3;
      ldmatrix_x4_trans(vr0, vr1, vr2, vr3, (uint32_t)__cvta_generic_to_shared(sV64 + swz128b(vrow0, 0)));
      ldmatrix_x4_trans(wr0, wr1, wr2, wr3, (uint32_t)__cvta_generic_to_shared(sV64 + swz128b(vrow1, 0)));
#pragma unroll
      for (int d16 = 0; d16 < 8; ++d16) {
        uint32_t nvr0, nvr1, nvr2, nvr3, nwr0, nwr1, nwr2, nwr3;
        if (d16 + 1 < 8) {
          ldmatrix_x4_trans(nvr0, nvr1, nvr2, nvr3, (uint32_t)__cvta_generic_to_shared(sV64 + swz128b(vrow0, d16 + 1)));
          ldmatrix_x4_trans(nwr0, nwr1, nwr2, nwr3, (uint32_t)__cvta_generic_to_shared(sV64 + swz128b(vrow1, d16 + 1)));
        }
        uint32_t ve0 = __byte_perm(vr0, vr1, 0x6420);
        uint32_t vo0 = __byte_perm(vr0, vr1, 0x7531);
        uint32_t ve1 = __byte_perm(vr2, vr3, 0x6420);
        uint32_t vo1 = __byte_perm(vr2, vr3, 0x7531);
        mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                              Pf[0][0], Pf[0][1], Pf[0][2], Pf[0][3], ve0, ve1);
        mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                              Pf[0][0], Pf[0][1], Pf[0][2], Pf[0][3], vo0, vo1);
        uint32_t we0 = __byte_perm(wr0, wr1, 0x6420);
        uint32_t wo0 = __byte_perm(wr0, wr1, 0x7531);
        uint32_t we1 = __byte_perm(wr2, wr3, 0x6420);
        uint32_t wo1 = __byte_perm(wr2, wr3, 0x7531);
        mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                              Pf[1][0], Pf[1][1], Pf[1][2], Pf[1][3], we0, we1);
        mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                              Pf[1][0], Pf[1][1], Pf[1][2], Pf[1][3], wo0, wo1);
        if (d16 + 1 < 8) {
          vr0 = nvr0; vr1 = nvr1; vr2 = nvr2; vr3 = nvr3;
          wr0 = nwr0; wr1 = nwr1; wr2 = nwr2; wr3 = nwr3;
        }
      }
    };

    // 4. Main 128-key loop with intra-tile 4+4 warp ping-pong (bar 1/2 always reset to 0!)
#pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      const int s = t & 1;
      const int ns = s ^ 1;

      if (t + 1 < ntiles) {
        uint8_t *sKn = sK + ns * FP8_128_STG;
        uint8_t *sVn = sV + ns * FP8_128_STG;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          int r = ld_r0 + u * 32;
          int gidx = sGidx[ns * FP8_128_BN + r];
          uint32_t dk = (uint32_t)__cvta_generic_to_shared(sKn + swz128b(r, ld_cc));
          uint32_t dv = (uint32_t)__cvta_generic_to_shared(sVn + swz128b(r, ld_cc));
          cp16(dk, kbase + (gidx >= 0 ? (size_t)gidx * DIM : 0), gidx >= 0 ? 16 : 0);
          cp16(dv, vbase + (gidx >= 0 ? (size_t)gidx * DIM : 0), gidx >= 0 ? 16 : 0);
        }
        cp_commit();
        if (tid < FP8_128_BN) {
          int gidx = sGidx[ns * FP8_128_BN + tid];
          sKSc[ns * FP8_128_BN + tid] = (gidx >= 0) ? ksc_h[gidx] : 0.f;
        }
        cp_wait<1>();
      } else {
        cp_wait<0>();
      }
      __syncthreads();

      const uint8_t *sKs = sK + s * FP8_128_STG;
      const uint8_t *sVs = sV + s * FP8_128_STG;
      const float *kscs = sKSc + s * FP8_128_BN;
      const int valid = kvlen - t * FP8_128_BN;
      const bool has_ht1 = (valid > 64);

      float S[8][4];
      uint32_t Pf[2][4];

      if (wg == 0) {
        do_qk64(sKs, S);
        pp_arrive(2);
        do_softmax64(S, kscs, valid, Pf);
        pp_sync(1);
        do_pv64(sVs, Pf);
        if (has_ht1) {
          do_qk64(sKs + 64 * 128, S);
          pp_arrive(2);
          do_softmax64(S, kscs + 64, valid - 64, Pf);
          pp_sync(1);
          do_pv64(sVs + 64 * 128, Pf);
        }
        pp_arrive(2);
      } else {
        pp_sync(2);
        do_qk64(sKs, S);
        pp_arrive(1);
        do_softmax64(S, kscs, valid, Pf);
        pp_sync(2);
        do_pv64(sVs, Pf);
        if (has_ht1) {
          do_qk64(sKs + 64 * 128, S);
          pp_arrive(1);
          do_softmax64(S, kscs + 64, valid - 64, Pf);
          pp_sync(2);
          do_pv64(sVs + 64 * 128, Pf);
        }
      }

      if (t + 2 < ntiles && tid < FP8_128_BN) {
        int pn = (t + 2) * FP8_128_BN + tid;
        while (cur + 2 < nsel && sSelCum[cur + 2] <= pn) cur += 2;
        if (cur + 1 < nsel && sSelCum[cur + 1] <= pn) cur++;
        sGidx[s * FP8_128_BN + tid] = (pn < kvlen) ? (sSelStart[cur] + pn - sSelCum[cur]) : -1;
      }
      __syncthreads();
    }

    // 5. Epilogue: apply per-channel v_amax_ch ONCE and store BF16/FP16 + log2 LSE!
    const int r0 = warp * 16 + g_id;
    const int r1 = r0 + 8;
    const float invA = (lA > 0.f) ? (1.f / (lA * 448.0f)) : 0.f;
    const float invB = (lB > 0.f) ? (1.f / (lB * 448.0f)) : 0.f;
    const float lseA = mA + __log2f(lA) - FP8_PBIAS;
    const float lseB = mB + __log2f(lB) - FP8_PBIAS;
    const float *vam_h = v_amax_ch + (size_t)h * DIM;
    uint16_t *o0 = out + (rowbase + r0) * DIM;
    uint16_t *o1 = out + (rowbase + r1) * DIM;
#pragma unroll
    for (int d16 = 0; d16 < 8; ++d16) {
      int col = d16 * 16 + 4 * q4;
      float4 am = *reinterpret_cast<const float4 *>(vam_h + col);
      float s0 = fmaxf(am.x, 448.0f * 1e-6f);
      float s1 = fmaxf(am.y, 448.0f * 1e-6f);
      float s2 = fmaxf(am.z, 448.0f * 1e-6f);
      float s3 = fmaxf(am.w, 448.0f * 1e-6f);
      if (r0 < qrows) {
        *(uint32_t *)(o0 + col + 0) = pack2_t<IS_BF16>(O[2 * d16][0] * s0 * invA, O[2 * d16 + 1][0] * s1 * invA);
        *(uint32_t *)(o0 + col + 2) = pack2_t<IS_BF16>(O[2 * d16][1] * s2 * invA, O[2 * d16 + 1][1] * s3 * invA);
      }
      if (r1 < qrows) {
        *(uint32_t *)(o1 + col + 0) = pack2_t<IS_BF16>(O[2 * d16][2] * s0 * invB, O[2 * d16 + 1][2] * s1 * invB);
        *(uint32_t *)(o1 + col + 2) = pack2_t<IS_BF16>(O[2 * d16][3] * s2 * invB, O[2 * d16 + 1][3] * s3 * invB);
      }
    }
    if (q4 == 0) {
      if (r0 < qrows) lse[rowbase + r0] = lseA;
      if (r1 < qrows) lse[rowbase + r1] = lseB;
    }
  }
}

static bool g_fp8_attr_f16 = false;
static bool g_fp8_attr_bf16 = false;
static bool g_fp8_128_attr_f16 = false;
static bool g_fp8_128_attr_bf16 = false;

void launch_cluster_attn_fp8(const void *q, const void *kp_fp8, const void *k_scale,
                             const void *vp_fp8, const void *v_amax_ch, const void *ub,
                             const void *qperm, void *out, void *lse, const void *qsz,
                             const void *ksz, int H, int N, int CQ, int *ws,
                             bool rebuild_plan, bool is_bf16, cudaStream_t stream) {
  if (g_nsm == 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, dev);
  }
  // Regime-adaptive dispatch: use QTILE=128, BN=128 (halves L2 traffic + 4+4 ping-pong)
  // when mean query cluster size >= 80 AND enough tasks to saturate SMs; else QTILE=64 (2 CTAs/SM)!
  const bool use_128 = ((N / (CQ > 0 ? CQ : 1)) >= 80) && ((H * CQ) >= g_nsm * 2);

  int *k_off = ws;
  int *counters = ws + (size_t)H * (CKC + 1);
  long toff = ((long)H * (CKC + 1) + 4 + 3) & ~3L;
  int4 *tasks = (int4 *)(ws + toff);
  const long max_tasks = (long)H * (CQ + (N + 63) / 64 + 1);
  int *kv_lens = ws + toff + 4 * max_tasks;

  if (rebuild_plan) {
    cudaMemsetAsync(counters, 0, 3 * sizeof(int), stream);
    selected_kv_lengths_kernel<<<dim3((CQ + 7) / 8, H), 256, 0, stream>>>(
        (const int *)qsz, (const int *)ksz, (const uint32_t *)ub, kv_lens, CQ);
    if (use_128) {
      plan_kernel<FP8_128_QT><<<H, 256, 0, stream>>>(
          (const int *)qsz, (const int *)ksz, H, N, CQ, k_off, tasks, counters, kv_lens);
    } else {
      plan_kernel<FP8_QT><<<H, 256, 0, stream>>>(
          (const int *)qsz, (const int *)ksz, H, N, CQ, k_off, tasks, counters, kv_lens);
    }
  } else {
    cudaMemsetAsync(counters + 1, 0, 2 * sizeof(int), stream);
  }

  if (use_128) {
    const int smem128 = (2 * NSTAGE * FP8_128_STG) +
                        (NSTAGE * FP8_128_BN + FP8_128_QT) * (int)sizeof(float) +
                        (256 + 16 + 8 + 1024 + 1025) * (int)sizeof(int);
    if (is_bf16 && !g_fp8_128_attr_bf16) {
      cudaFuncSetAttribute(attn_kernel_sm120_fp8_128<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem128);
      g_fp8_128_attr_bf16 = true;
    } else if (!is_bf16 && !g_fp8_128_attr_f16) {
      cudaFuncSetAttribute(attn_kernel_sm120_fp8_128<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem128);
      g_fp8_128_attr_f16 = true;
    }
    if (is_bf16) {
      attn_kernel_sm120_fp8_128<true><<<g_nsm, 256, smem128, stream>>>(
          (const uint16_t *)q, (const uint8_t *)kp_fp8, (const float *)k_scale,
          (const uint8_t *)vp_fp8, (const float *)v_amax_ch, (const uint8_t *)ub,
          (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
    } else {
      attn_kernel_sm120_fp8_128<false><<<g_nsm, 256, smem128, stream>>>(
          (const uint16_t *)q, (const uint8_t *)kp_fp8, (const float *)k_scale,
          (const uint8_t *)vp_fp8, (const float *)v_amax_ch, (const uint8_t *)ub,
          (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
    }
  } else {
    const int smem64 = (2 * NSTAGE * FP8_STG) +
                       (NSTAGE * FP8_BN + FP8_QT) * (int)sizeof(float) +
                       (128 + 16 + 8 + 1024 + 1025) * (int)sizeof(int);
    if (is_bf16 && !g_fp8_attr_bf16) {
      cudaFuncSetAttribute(attn_kernel_sm120_fp8<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem64);
      g_fp8_attr_bf16 = true;
    } else if (!is_bf16 && !g_fp8_attr_f16) {
      cudaFuncSetAttribute(attn_kernel_sm120_fp8<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem64);
      g_fp8_attr_f16 = true;
    }
    if (is_bf16) {
      attn_kernel_sm120_fp8<true><<<g_nsm * 2, FP8_THREADS, smem64, stream>>>(
          (const uint16_t *)q, (const uint8_t *)kp_fp8, (const float *)k_scale,
          (const uint8_t *)vp_fp8, (const float *)v_amax_ch, (const uint8_t *)ub,
          (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
    } else {
      attn_kernel_sm120_fp8<false><<<g_nsm * 2, FP8_THREADS, smem64, stream>>>(
          (const uint16_t *)q, (const uint8_t *)kp_fp8, (const float *)k_scale,
          (const uint8_t *)vp_fp8, (const float *)v_amax_ch, (const uint8_t *)ub,
          (const int *)qperm, k_off, (uint16_t *)out, (float *)lse, tasks, counters, H, N, CQ, kv_lens);
    }
  }
}

// =========================================================================
// SM120 Native FP8 Tail Residual + Exact Merge + MAGI-2 Sink (V2: 3-CTA/SM + L1-cached .ca!)
// TAIL_Q=64 (4 warps=128 threads), TAIL_C=64 (32 tiles across 2048),
// 2 stages => sC(4 KiB) + sV(16 KiB) + sMask(1 KiB) + sCnt/sCSc(1 KiB) = 24 KiB <= 32 KiB => 3 CTAs/SM!
// =========================================================================
#define TF8_Q 64
#define TF8_C 64
#define TF8_T 128
#define TF8_CENTROID_SMEM \
  (2 * TF8_C * 32 + 2 * TF8_C * 128 + 2 * TF8_Q * 8 + 2 * TF8_C * 4 + 2 * TF8_C * 4 + TF8_Q * 4)
#define TF8_FUSEQU_SMEM (TF8_Q * 128 * 2 + 32 * 128 * 2)
#define TF8_MERGE_SMEM (TF8_Q * TAIL_PITCH * (int)sizeof(uint16_t))
#define TF8_TMP_SMEM (TF8_CENTROID_SMEM > TF8_MERGE_SMEM ? TF8_CENTROID_SMEM : TF8_MERGE_SMEM)
#define TF8_STAGE_SMEM (TF8_TMP_SMEM > TF8_FUSEQU_SMEM ? TF8_TMP_SMEM : TF8_FUSEQU_SMEM)

__global__ void quant_cks_fp8_kernel(
    const half *__restrict__ cks,
    uint8_t *__restrict__ cks_fp8,
    float *__restrict__ cks_sc,
    int H) {
  const int h = blockIdx.y;
  const int c = blockIdx.x * 32 + (threadIdx.x >> 2);
  if (c >= CKC) return;
  const int lg = threadIdx.x & 3;
  const size_t row_off = ((size_t)h * CKC + c) * 32;
  uint4 h8 = *reinterpret_cast<const uint4 *>(cks + row_off + lg * 8);
  float2 a0 = __half22float2(*(const half2 *)&h8.x);
  float2 a1 = __half22float2(*(const half2 *)&h8.y);
  float2 a2 = __half22float2(*(const half2 *)&h8.z);
  float2 a3 = __half22float2(*(const half2 *)&h8.w);
  float am = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))),
                   fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
  am = fmaxf(am, __shfl_xor_sync(FULLM, am, 1));
  am = fmaxf(am, __shfl_xor_sync(FULLM, am, 2));
  float sc = fmaxf(am * (1.0f / 448.0f), 1e-6f);
  float inv = 1.0f / sc;
  uint32_t p0 = cvt_e4m3x4(a0.x * inv, a0.y * inv, a1.x * inv, a1.y * inv);
  uint32_t p1 = cvt_e4m3x4(a2.x * inv, a2.y * inv, a3.x * inv, a3.y * inv);
  *reinterpret_cast<uint2 *>(cks_fp8 + row_off + lg * 8) = make_uint2(p0, p1);
  if (lg == 0) cks_sc[(size_t)h * CKC + c] = sc;
}

__device__ __forceinline__ float tail_expcast_f32(float s, float bias) {
  // Fast 0-SFU Schraudolph ExpCast: 2^(s + off) where bias = 12599162.41f + 128.0f * off
  float x = fmaf(128.0f, s, bias);
  uint32_t u = __float_as_uint(x);
  uint32_t e = (u & 0x007FFFFFu) << 16;
  return (x > 12582912.0f) ? __uint_as_float(e) : 0.0f;
}

template <bool IS_BF16, bool USE_EXPCAST, bool FUSE_QU, int TQ = 64>
__global__ __launch_bounds__(TQ * 2, (TQ == 64) ? 3 : 1) void tail_mma_sm120_fp8_kernel(
    const uint16_t *__restrict__ attn_out,
    const float *__restrict__ attn_lse,
    const half *__restrict__ QU,
    const uint8_t *__restrict__ cks_fp8,
    const float *__restrict__ cks_sc,
    const uint8_t *__restrict__ sumv_fp8,
    const float *__restrict__ sumv_scale_ch,
    const int *__restrict__ ksz,
    const uint8_t *__restrict__ ub,
    const int *__restrict__ qlab,
    const int *__restrict__ qperm,
    const float *__restrict__ tailw_ptr,
    const float *__restrict__ sinks,
    uint16_t *__restrict__ out,
    int N, int CQ,
    const uint16_t *__restrict__ Q_in = nullptr,
    const uint16_t *__restrict__ UqT_in = nullptr) {
  constexpr int TT = TQ * 2;
  __shared__ int sOrig[TQ];
  __shared__ int sLabel[TQ];
  extern __shared__ __align__(1024) char tail_raw[];
  uint8_t *sC = (uint8_t *)tail_raw;                              // 2 x 64 x 32 = 4 KiB
  uint8_t *sV = sC + 2 * TF8_C * 32;                              // 2 x 64 x 128 = 16 KiB
  uint64_t *sMask = (uint64_t *)(sV + 2 * TF8_C * 128);           // 2 x TQ u64 = 1 KiB
  float *sCnt = (float *)(sMask + 2 * TQ);                        // 2 x 64 floats = 512 B
  float *sCSc = sCnt + 2 * TF8_C;                                 // 2 x 64 floats = 512 B
  float *sQSc = sCSc + 2 * TF8_C;                                 // TQ floats = 256 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int q4 = lane & 3;
  const int mat = lane >> 3;
  const int r8 = lane & 7;
  const int h = blockIdx.y;
  const int qs = blockIdx.x * TQ;

  if (tid < TQ) {
    const int j = qs + tid;
    const int orig = (j < N) ? qperm[(size_t)h * N + j] : 0;
    sOrig[tid] = orig;
    sLabel[tid] = qlab[(size_t)h * N + orig];
  }
  __syncthreads();

  // Per-row QU [TQ, 32] -> FP8 E4M3 into sC (2 or 4 KiB) -> Qf[4] (ONLY 4 regs/thread!)
  uint32_t Qf[4];
  if constexpr (FUSE_QU) {
    // Single-Stream Zero-BMM Reuse: compute QU[TQ, 32] = Q[TQ, 128] @ UqT[32, 128]^T
    // Use tail_raw[0..24KiB] cleanly (sQ[0..16KiB], sU[16..24KiB]) -> __syncthreads() before writing sC!
    uint16_t *sQ = reinterpret_cast<uint16_t *>(tail_raw);
    uint16_t *sU = sQ + TQ * 128;
    constexpr int Q_DB = TQ * 64;
    constexpr int LD_ROWS = TT >> 4;                              // 8 for 128T, 16 for 256T
    const int ld_cc = tid & 15, ld_db = ld_cc >> 3, ld_c8 = ld_cc & 7, ld_r0 = tid >> 4;
    const uint16_t *qh_c = Q_in + (size_t)h * N * DIM + ld_cc * 8;
    const uint16_t *uh_c = UqT_in + (size_t)h * 32 * DIM + ld_cc * 8;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int r = u * LD_ROWS + ld_r0;
      const int orig = sOrig[r];
      cp16((uint32_t)__cvta_generic_to_shared(sQ + ld_db * Q_DB + swz64(r, ld_c8)),
           qh_c + (size_t)orig * DIM, (qs + r < N) ? 16 : 0);
    }
#pragma unroll
    for (int u = 0; u < (32 / LD_ROWS); ++u) {
      const int r = u * LD_ROWS + ld_r0;
      cp16_ca_full((uint32_t)__cvta_generic_to_shared(sU + ld_db * 2048 + swz64(r, ld_c8)),
                   uh_c + (size_t)r * DIM);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    float Qacc[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) { Qacc[n][0] = 0.f; Qacc[n][1] = 0.f; Qacc[n][2] = 0.f; Qacc[n][3] = 0.f; }
    const int a_row = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
    const int a_co = (mat >= 2) ? 1 : 0;
    const int b_row = ((mat >> 1) << 3) + r8;
    const int b_co = mat & 1;
#pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
      const int db = k16 >> 2;
      const int kc = (k16 & 3) * 2;
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3,
                  (uint32_t)__cvta_generic_to_shared(sQ + db * Q_DB + swz64(a_row, kc + a_co)));
#pragma unroll
      for (int n16 = 0; n16 < 2; ++n16) {
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4(b0, b1, b2, b3,
                    (uint32_t)__cvta_generic_to_shared(sU + db * 2048 + swz64(n16 * 16 + b_row, kc + b_co)));
        mma_m16n8k16_f32_t<IS_BF16>(Qacc[2 * n16][0], Qacc[2 * n16][1], Qacc[2 * n16][2], Qacc[2 * n16][3],
                                    a0, a1, a2, a3, b0, b1);
        mma_m16n8k16_f32_t<IS_BF16>(Qacc[2 * n16 + 1][0], Qacc[2 * n16 + 1][1], Qacc[2 * n16 + 1][2], Qacc[2 * n16 + 1][3],
                                    a0, a1, a2, a3, b2, b3);
      }
    }
    __syncthreads();  // sQ/sU alias tail_raw; wait before writing FP8 QU into sC!
    float amA = 0.f, amB = 0.f;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      amA = fmaxf(amA, fmaxf(fabsf(Qacc[n][0]), fabsf(Qacc[n][1])));
      amB = fmaxf(amB, fmaxf(fabsf(Qacc[n][2]), fabsf(Qacc[n][3])));
    }
    amA = fmaxf(amA, __shfl_xor_sync(FULLM, amA, 1)); amA = fmaxf(amA, __shfl_xor_sync(FULLM, amA, 2));
    amB = fmaxf(amB, __shfl_xor_sync(FULLM, amB, 1)); amB = fmaxf(amB, __shfl_xor_sync(FULLM, amB, 2));
    const float scA = fmaxf(amA * (1.0f / 448.0f), 1e-6f);
    const float scB = fmaxf(amB * (1.0f / 448.0f), 1e-6f);
    const float invA = 1.0f / scA, invB = 1.0f / scB;
    const int rA_q = warp * 16 + g_id;
    const int rB_q = rA_q + 8;
    if (q4 == 0) { sQSc[rA_q] = scA; sQSc[rB_q] = scB; }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int col = n * 8 + 2 * q4;
      const int cc = col >> 4;
      const int bo = col & 15;
      uint16_t pA, pB;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pA) : "f"(Qacc[n][0] * invA), "f"(Qacc[n][1] * invA));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pB) : "f"(Qacc[n][2] * invB), "f"(Qacc[n][3] * invB));
      *reinterpret_cast<uint16_t *>(sC + swz32b(rA_q, cc) + bo) = pA;
      *reinterpret_cast<uint16_t *>(sC + swz32b(rB_q, cc) + bo) = pB;
    }
    __syncwarp();
    const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
    const int qcc = (mat >= 2) ? 1 : 0;
    ldmatrix_x4(Qf[0], Qf[1], Qf[2], Qf[3], (uint32_t)__cvta_generic_to_shared(sC + swz32b(qrow_w, qcc)));
  } else {
    const int lane_g = lane & 3;      // 4 threads per row x 8 halfs = 32 halfs
    const int row_g = lane >> 2;      // 0..7 -> 2 iterations cover warp's 16 rows
    for (int it = 0; it < 2; ++it) {
      int r = warp * 16 + it * 8 + row_g;
      uint4 h8 = make_uint4(0u, 0u, 0u, 0u);
      if (qs + r < N) {
        h8 = *reinterpret_cast<const uint4 *>(QU + ((size_t)h * N + sOrig[r]) * 32 + lane_g * 8);
      }
      float2 a0 = __half22float2(*(const half2 *)&h8.x);
      float2 a1 = __half22float2(*(const half2 *)&h8.y);
      float2 a2 = __half22float2(*(const half2 *)&h8.z);
      float2 a3 = __half22float2(*(const half2 *)&h8.w);
      float am = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))),
                       fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
      am = fmaxf(am, __shfl_xor_sync(FULLM, am, 1));
      am = fmaxf(am, __shfl_xor_sync(FULLM, am, 2));
      float sc = fmaxf(am * (1.0f / 448.0f), 1e-6f);
      float inv = 1.0f / sc;
      uint32_t p0 = cvt_e4m3x4(a0.x * inv, a0.y * inv, a1.x * inv, a1.y * inv);
      uint32_t p1 = cvt_e4m3x4(a2.x * inv, a2.y * inv, a3.x * inv, a3.y * inv);
      int cc = lane_g >> 1;
      int bo = (lane_g & 1) << 3;
      *reinterpret_cast<uint2 *>(sC + swz32b(r, cc) + bo) = make_uint2(p0, p1);
      if (lane_g == 0) sQSc[r] = sc;
    }
    __syncwarp();
    const int qrow_w = warp * 16 + ((mat & 1) ? (r8 + 8) : r8);
    const int qcc = (mat >= 2) ? 1 : 0;
    ldmatrix_x4(Qf[0], Qf[1], Qf[2], Qf[3], (uint32_t)__cvta_generic_to_shared(sC + swz32b(qrow_w, qcc)));
  }
  __syncthreads();

  const uint8_t *cks_h = cks_fp8 + (size_t)h * CKC * 32;
  const float *cks_sc_h = cks_sc + (size_t)h * CKC;
  const uint8_t *sumv_h = sumv_fp8 + (size_t)h * CKC * 128;

  // Stage centroid tile (128 centroids): BOTH sV and pre-quantized sC via cp.async!
  auto stage_tile = [&](int stage, int tile) {
    const int c0 = tile * TF8_C;
    uint8_t *sCs = sC + stage * TF8_C * 32;
    uint8_t *sVs = sV + stage * TF8_C * 128;
    float *c_sc = sCSc + stage * TF8_C;
    // sV: 64 rows x 8 chunks of 16B = 512 chunks -> 4 (128T) or 2 (256T) per thread (L1-cached .ca!)
    constexpr int V_ROWS = TT >> 3;
    constexpr int V_IT = TF8_C / V_ROWS;
    const int v_cc = tid & 7;
    const int v_r0 = tid >> 3;
#pragma unroll
    for (int u = 0; u < V_IT; ++u) {
      int r = v_r0 + u * V_ROWS;
      uint32_t dst = (uint32_t)__cvta_generic_to_shared(sVs + swz128b(r, v_cc));
      cp16_ca_full(dst, sumv_h + (size_t)(c0 + r) * 128 + v_cc * 16);
    }
    // sC: 64 rows x 2 chunks of 16B = 128 chunks -> 1 per thread (128T) (L1-cached .ca!)
    if (tid < TF8_C * 2) {
      const int c_cc = tid & 1;
      const int r = tid >> 1;
      uint32_t dst = (uint32_t)__cvta_generic_to_shared(sCs + swz32b(r, c_cc));
      cp16_ca_full(dst, cks_h + (size_t)(c0 + r) * 32 + c_cc * 16);
    }
    cp_commit();
    if (tid < TF8_C) {
      c_sc[tid] = __ldg(cks_sc_h + c0 + tid);
      sCnt[stage * TF8_C + tid] = (float)__ldg(ksz + (size_t)h * CKC + c0 + tid);
    }
    if (tid < TQ) {
      const uint64_t *bits = (const uint64_t *)(ub + ((size_t)h * CQ + sLabel[tid]) * (CKC / 8) + tile * 8);
      sMask[stage * TQ + tid] = __ldg(bits);
    }
  };

  stage_tile(0, 0);

  const int rowA = warp * 16 + g_id;
  const int rowB = rowA + 8;
  // Pre-multiply by log2(e) so S and mA/mB stay in log2 domain (deletes 32 FMULs/sub-tile!)
  const float qscA = sQSc[rowA] * 1.4426950408889634f;
  const float qscB = sQSc[rowB] * 1.4426950408889634f;

  float O[16][4];
#pragma unroll
  for (int d = 0; d < 16; ++d) {
    O[d][0] = 0.f; O[d][1] = 0.f; O[d][2] = 0.f; O[d][3] = 0.f;
  }
  float mA = -INFINITY, mB = -INFINITY;
  float phiA = 0.f, phiB = 0.f;

  // 32 centroid tiles of 64 centroids (24 KiB SMEM -> 3 CTAs/SM!)
#pragma unroll 1
  for (int tile = 0; tile < CKC / TF8_C; ++tile) {
    const int s = tile & 1;
    const int ns = s ^ 1;
    if (tile + 1 < CKC / TF8_C) {
      stage_tile(ns, tile + 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    const uint8_t *sCs = sC + s * TF8_C * 32;
    const uint8_t *sVs = sV + s * TF8_C * 128;
    const float *cnts = sCnt + s * TF8_C;
    const float *cscs = sCSc + s * TF8_C;
    const uint64_t mwA = sMask[s * TQ + rowA] >> (2 * q4);
    const uint64_t mwB = sMask[s * TQ + rowB] >> (2 * q4);
    {

      // 1. S = QU_fp8 @ cks_fp8^T (ONLY 1 K32-step x 8 N-tiles = 8 MMAs!)
      float S[8][4];
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        S[n][0] = 0.f; S[n][1] = 0.f; S[n][2] = 0.f; S[n][3] = 0.f;
      }
      const int cc_k = (mat & 1);
#pragma unroll
      for (int n16 = 0; n16 < 4; ++n16) {
        const int crow = n16 * 16 + ((mat >> 1) << 3) + r8;
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4(b0, b1, b2, b3, (uint32_t)__cvta_generic_to_shared(sCs + swz32b(crow, cc_k)));
        mma_m16n8k32_f32_e4m3(S[2 * n16][0], S[2 * n16][1], S[2 * n16][2], S[2 * n16][3],
                              Qf[0], Qf[1], Qf[2], Qf[3], b0, b1);
        mma_m16n8k32_f32_e4m3(S[2 * n16 + 1][0], S[2 * n16 + 1][1], S[2 * n16 + 1][2], S[2 * n16 + 1][3],
                              Qf[0], Qf[1], Qf[2], Qf[3], b2, b3);
      }

      // 2. Apply scales (natural-log domain -> scale by log2(e) for exp2), online max
      float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        int col = (n << 3) + 2 * q4;
        float cs0 = cscs[col], cs1 = cscs[col + 1];
        S[n][0] *= cs0 * qscA;
        S[n][1] *= cs1 * qscA;
        S[n][2] *= cs0 * qscB;
        S[n][3] *= cs1 * qscB;
        mxA = fmaxf(mxA, fmaxf(S[n][0], S[n][1]));
        mxB = fmaxf(mxB, fmaxf(S[n][2], S[n][3]));
      }
      mxA = fmaxf(mxA, __shfl_xor_sync(FULLM, mxA, 1));
      mxB = fmaxf(mxB, __shfl_xor_sync(FULLM, mxB, 1));
      mxA = fmaxf(mxA, __shfl_xor_sync(FULLM, mxA, 2));
      mxB = fmaxf(mxB, __shfl_xor_sync(FULLM, mxB, 2));

      const float nmA = (mxA > mA) ? (mxA + 1.4426950408889634f) : mA;
      const float nmB = (mxB > mB) ? (mxB + 1.4426950408889634f) : mB;
      const float alphaA = (mA == nmA) ? 1.0f : ((mA > -1e29f) ? ex2_approx(mA - nmA) : 0.0f);
      const float alphaB = (mB == nmB) ? 1.0f : ((mB > -1e29f) ? ex2_approx(mB - nmB) : 0.0f);
      mA = nmA;
      mB = nmB;

      if (__any_sync(FULLM, (alphaA != 1.0f) | (alphaB != 1.0f))) {
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          O[d][0] *= alphaA; O[d][1] *= alphaA;
          O[d][2] *= alphaB; O[d][3] *= alphaB;
        }
      }

      // 3. P_tail = mask ? 0 : exp2(S_log2 - nm_log2 + 8.0) -> E4M3 [0, 256]
      const float eaA = FP8_PBIAS - nmA;
      const float eaB = FP8_PBIAS - nmB;
      const float ecBiasA = 12599162.41f + 128.0f * eaA;
      const float ecBiasB = 12599162.41f + 128.0f * eaB;
      float psA = 0.f, psB = 0.f;
      uint32_t Pf[2][4];
#pragma unroll
      for (int k32 = 0; k32 < 2; ++k32) {
        int b0 = 4 * k32;
        float pv[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int n = b0 + j;
          int col = (n << 3) + 2 * q4;
          float c0 = cnts[col], c1 = cnts[col + 1];
          int bit = n << 3;
          float p0, p1, p2, p3;
          if constexpr (USE_EXPCAST) {
            p0 = ((mwA >> bit) & 1ull) ? 0.f : tail_expcast_f32(S[n][0], ecBiasA);
            p1 = ((mwA >> (bit + 1)) & 1ull) ? 0.f : tail_expcast_f32(S[n][1], ecBiasA);
            p2 = ((mwB >> bit) & 1ull) ? 0.f : tail_expcast_f32(S[n][2], ecBiasB);
            p3 = ((mwB >> (bit + 1)) & 1ull) ? 0.f : tail_expcast_f32(S[n][3], ecBiasB);
          } else {
            p0 = ((mwA >> bit) & 1ull) ? 0.f : ex2_approx(S[n][0] + eaA);
            p1 = ((mwA >> (bit + 1)) & 1ull) ? 0.f : ex2_approx(S[n][1] + eaA);
            p2 = ((mwB >> bit) & 1ull) ? 0.f : ex2_approx(S[n][2] + eaB);
            p3 = ((mwB >> (bit + 1)) & 1ull) ? 0.f : ex2_approx(S[n][3] + eaB);
          }
          pv[j][0] = p0; pv[j][1] = p1; pv[j][2] = p2; pv[j][3] = p3;
          psA = fmaf(p0, c0, fmaf(p1, c1, psA));
          psB = fmaf(p2, c0, fmaf(p3, c1, psB));
        }
        Pf[k32][0] = cvt_e4m3x4(pv[0][0], pv[0][1], pv[1][0], pv[1][1]);
        Pf[k32][1] = cvt_e4m3x4(pv[0][2], pv[0][3], pv[1][2], pv[1][3]);
        Pf[k32][2] = cvt_e4m3x4(pv[2][0], pv[2][1], pv[3][0], pv[3][1]);
        Pf[k32][3] = cvt_e4m3x4(pv[2][2], pv[2][3], pv[3][2], pv[3][3]);
      }
      psA += __shfl_xor_sync(FULLM, psA, 1);
      psB += __shfl_xor_sync(FULLM, psB, 1);
      psA += __shfl_xor_sync(FULLM, psA, 2);
      psB += __shfl_xor_sync(FULLM, psB, 2);
      phiA = phiA * alphaA + psA;
      phiB = phiB * alphaB + psB;

      // 4. O += P_tail_fp8 @ sumv_fp8 (direct accumulate, staggered ldmatrix.trans -> -8 regs!)
      const int vrow0 = mat * 8 + r8;
      const int vrow1 = 32 + vrow0;
      uint32_t vr0, vr1, vr2, vr3, wr0, wr1, wr2, wr3;
      ldmatrix_x4_trans(vr0, vr1, vr2, vr3, (uint32_t)__cvta_generic_to_shared(sVs + swz128b(vrow0, 0)));
      ldmatrix_x4_trans(wr0, wr1, wr2, wr3, (uint32_t)__cvta_generic_to_shared(sVs + swz128b(vrow1, 0)));
#pragma unroll
      for (int d16 = 0; d16 < 8; ++d16) {
        uint32_t ve0 = __byte_perm(vr0, vr1, 0x6420);
        uint32_t vo0 = __byte_perm(vr0, vr1, 0x7531);
        uint32_t ve1 = __byte_perm(vr2, vr3, 0x6420);
        uint32_t vo1 = __byte_perm(vr2, vr3, 0x7531);
        mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                              Pf[0][0], Pf[0][1], Pf[0][2], Pf[0][3], ve0, ve1);
        mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                              Pf[0][0], Pf[0][1], Pf[0][2], Pf[0][3], vo0, vo1);
        if (d16 + 1 < 8) {
          ldmatrix_x4_trans(vr0, vr1, vr2, vr3, (uint32_t)__cvta_generic_to_shared(sVs + swz128b(vrow0, d16 + 1)));
        }
        uint32_t we0 = __byte_perm(wr0, wr1, 0x6420);
        uint32_t wo0 = __byte_perm(wr0, wr1, 0x7531);
        uint32_t we1 = __byte_perm(wr2, wr3, 0x6420);
        uint32_t wo1 = __byte_perm(wr2, wr3, 0x7531);
        mma_m16n8k32_f32_e4m3(O[2 * d16][0], O[2 * d16][1], O[2 * d16][2], O[2 * d16][3],
                              Pf[1][0], Pf[1][1], Pf[1][2], Pf[1][3], we0, we1);
        mma_m16n8k32_f32_e4m3(O[2 * d16 + 1][0], O[2 * d16 + 1][1], O[2 * d16 + 1][2], O[2 * d16 + 1][3],
                              Pf[1][0], Pf[1][1], Pf[1][2], Pf[1][3], wo0, wo1);
        if (d16 + 1 < 8) {
          ldmatrix_x4_trans(wr0, wr1, wr2, wr3, (uint32_t)__cvta_generic_to_shared(sVs + swz128b(vrow1, d16 + 1)));
        }
      }
    }
    __syncthreads();
  }

  // Merge exact + FP8 tail (undoing 2^8=256 P_BIAS!) + optional MAGI-2 sink (all in log2 domain!)
  const float inv256 = 1.0f / 256.0f;
  phiA *= inv256;
  phiB *= inv256;
  const float tw = *tailw_ptr;
  const bool has_sink = (sinks != nullptr);
  const float sk_val = has_sink ? (sinks[h] * 1.4426950408889634f) : -INFINITY;

  const int jA = qs + rowA;
  const int jB = qs + rowB;
  const bool activeA = jA < N;
  const bool activeB = jB < N;
  const float leA = activeA ? attn_lse[(size_t)h * N + jA] : -INFINITY;
  const float leB = activeB ? attn_lse[(size_t)h * N + jB] : -INFINITY;

  const float maxA = fmaxf(fmaxf(leA, mA), sk_val);
  const float maxB = fmaxf(fmaxf(leB, mB), sk_val);
  const float exA = exp2f(leA - maxA), stA = exp2f(mA - maxA);
  const float exB = exp2f(leB - maxB), stB = exp2f(mB - maxB);
  const float skA = has_sink ? exp2f(sk_val - maxA) : 0.f;
  const float skB = has_sink ? exp2f(sk_val - maxB) : 0.f;

  const float phA = stA * phiA, phB = stB * phiB;
  const bool badA = phA <= 1.0e-6f * exA;
  const bool badB = phB <= 1.0e-6f * exB;

  const float denA = fmaxf(exA + (badA ? 0.f : phA * tw) + skA, 1.0e-12f);
  const float denB = fmaxf(exB + (badB ? 0.f : phB * tw) + skB, 1.0e-12f);
  const float exactWeightA = exA / denA;
  const float exactWeightB = exB / denB;
  const float tailWeightA = badA ? 0.f : (stA * tw * inv256 / denA);
  const float tailWeightB = badB ? 0.f : (stB * tw * inv256 / denB);

  uint16_t *sMerge = (uint16_t *)tail_raw;
  __syncthreads();
  for (int i = tid; i < TQ * 16; i += TT) {
    const int r = i >> 4, c = i & 15;
    const int j = qs + r;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (j < N) v = ((const uint4 *)(attn_out + ((size_t)h * N + j) * DIM))[c];
    ((uint4 *)(sMerge + r * TAIL_PITCH))[c] = v;
  }
  __syncthreads();

  const float *svs_h = sumv_scale_ch + (size_t)h * DIM;
  if (activeA && (!badA || has_sink)) {
    uint32_t *pA = (uint32_t *)(sMerge + rowA * TAIL_PITCH) + 2 * q4;
#pragma unroll
    for (int d16 = 0; d16 < 8; ++d16) {
      int col = d16 * 16 + 4 * q4;
      float4 sc = *reinterpret_cast<const float4 *>(svs_h + col);
      const float2 ef0 = unpack2_t<IS_BF16>(pA[8 * d16 + 0]);
      const float2 ef1 = unpack2_t<IS_BF16>(pA[8 * d16 + 1]);
      pA[8 * d16 + 0] = pack2_t<IS_BF16>(
          fmaf(tailWeightA * sc.x, O[2 * d16][0], exactWeightA * ef0.x),
          fmaf(tailWeightA * sc.y, O[2 * d16 + 1][0], exactWeightA * ef0.y));
      pA[8 * d16 + 1] = pack2_t<IS_BF16>(
          fmaf(tailWeightA * sc.z, O[2 * d16][1], exactWeightA * ef1.x),
          fmaf(tailWeightA * sc.w, O[2 * d16 + 1][1], exactWeightA * ef1.y));
    }
  }
  if (activeB && (!badB || has_sink)) {
    uint32_t *pB = (uint32_t *)(sMerge + rowB * TAIL_PITCH) + 2 * q4;
#pragma unroll
    for (int d16 = 0; d16 < 8; ++d16) {
      int col = d16 * 16 + 4 * q4;
      float4 sc = *reinterpret_cast<const float4 *>(svs_h + col);
      const float2 ef0 = unpack2_t<IS_BF16>(pB[8 * d16 + 0]);
      const float2 ef1 = unpack2_t<IS_BF16>(pB[8 * d16 + 1]);
      pB[8 * d16 + 0] = pack2_t<IS_BF16>(
          fmaf(tailWeightB * sc.x, O[2 * d16][2], exactWeightB * ef0.x),
          fmaf(tailWeightB * sc.y, O[2 * d16 + 1][2], exactWeightB * ef0.y));
      pB[8 * d16 + 1] = pack2_t<IS_BF16>(
          fmaf(tailWeightB * sc.z, O[2 * d16][3], exactWeightB * ef1.x),
          fmaf(tailWeightB * sc.w, O[2 * d16 + 1][3], exactWeightB * ef1.y));
    }
  }
  __syncthreads();
  for (int i = tid; i < TQ * 16; i += TT) {
    const int r = i >> 4, c = i & 15;
    if (qs + r < N) {
      ((uint4 *)(out + ((size_t)h * N + sOrig[r]) * DIM))[c] =
          ((const uint4 *)(sMerge + r * TAIL_PITCH))[c];
    }
  }
}

static bool g_tf8_attr[16] = {false};

void launch_tail_merge_fp8(const void *attn_out, const void *attn_lse, const void *QU,
                           const void *cks, const void *sumv_fp8, const void *sumv_scale_ch,
                           const void *ksz, const void *union_bits, const void *qlab,
                           const void *qperm, const void *tailw, const void *sinks,
                           void *out, int H, int N, int CQ, bool is_bf16, cudaStream_t stream,
                           const void *Q_in = nullptr, const void *UqT_in = nullptr) {
  static uint8_t *g_cks_fp8 = nullptr;
  static float *g_cks_sc = nullptr;
  static size_t g_cks_cap = 0;
  const size_t need = (size_t)H * CKC;
  if (need > g_cks_cap) {
    if (g_cks_fp8) cudaFree(g_cks_fp8);
    if (g_cks_sc) cudaFree(g_cks_sc);
    cudaMalloc(&g_cks_fp8, need * 32);
    cudaMalloc(&g_cks_sc, need * sizeof(float));
    g_cks_cap = need;
  }
  quant_cks_fp8_kernel<<<dim3((CKC + 31) / 32, H), 128, 0, stream>>>(
      (const half *)cks, g_cks_fp8, g_cks_sc, H);

  const char *te_env = getenv("T2T_FP8_TAIL_EXPCAST");
  const bool use_ec = (te_env && strcmp(te_env, "1") == 0);
  const bool fuse_qu = (Q_in != nullptr && UqT_in != nullptr);
  const char *tq_env = getenv("T2T_FP8_TAIL_Q128");
  const bool use_q128 = (tq_env && strcmp(tq_env, "1") == 0) && !use_ec;

  auto run_tf8 = [&](auto kfn, int idx, int tq, size_t smem) {
    if (!g_tf8_attr[idx]) {
      cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      g_tf8_attr[idx] = true;
    }
    dim3 grid((N + tq - 1) / tq, H);
    kfn<<<grid, tq * 2, smem, stream>>>(
        (const uint16_t *)attn_out, (const float *)attn_lse, (const half *)QU,
        g_cks_fp8, g_cks_sc, (const uint8_t *)sumv_fp8, (const float *)sumv_scale_ch,
        (const int *)ksz, (const uint8_t *)union_bits, (const int *)qlab,
        (const int *)qperm, (const float *)tailw, (const float *)sinks,
        (uint16_t *)out, N, CQ, (const uint16_t *)Q_in, (const uint16_t *)UqT_in);
  };
  constexpr size_t SMEM_128 = 48 * 1024;
  if (use_q128) {
    if (fuse_qu) {
      if (is_bf16) run_tf8(tail_mma_sm120_fp8_kernel<true,  false, true,  128>, 8,  128, SMEM_128);
      else         run_tf8(tail_mma_sm120_fp8_kernel<false, false, true,  128>, 9,  128, SMEM_128);
    } else {
      if (is_bf16) run_tf8(tail_mma_sm120_fp8_kernel<true,  false, false, 128>, 10, 128, SMEM_128);
      else         run_tf8(tail_mma_sm120_fp8_kernel<false, false, false, 128>, 11, 128, SMEM_128);
    }
    return;
  }
  if (fuse_qu) {
    if (is_bf16) {
      if (use_ec) run_tf8(tail_mma_sm120_fp8_kernel<true,  true,  true,  64>, 4, 64, TF8_STAGE_SMEM);
      else        run_tf8(tail_mma_sm120_fp8_kernel<true,  false, true,  64>, 5, 64, TF8_STAGE_SMEM);
    } else {
      if (use_ec) run_tf8(tail_mma_sm120_fp8_kernel<false, true,  true,  64>, 6, 64, TF8_STAGE_SMEM);
      else        run_tf8(tail_mma_sm120_fp8_kernel<false, false, true,  64>, 7, 64, TF8_STAGE_SMEM);
    }
  } else {
    if (is_bf16) {
      if (use_ec) run_tf8(tail_mma_sm120_fp8_kernel<true,  true,  false, 64>, 0, 64, TF8_STAGE_SMEM);
      else        run_tf8(tail_mma_sm120_fp8_kernel<true,  false, false, 64>, 1, 64, TF8_STAGE_SMEM);
    } else {
      if (use_ec) run_tf8(tail_mma_sm120_fp8_kernel<false, true,  false, 64>, 2, 64, TF8_STAGE_SMEM);
      else        run_tf8(tail_mma_sm120_fp8_kernel<false, false, false, 64>, 3, 64, TF8_STAGE_SMEM);
    }
  }
}

#include "arm4e_fp8_kernels.cuh"
#include "nvfp4_zp_kernels.cuh"
