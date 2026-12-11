#include "kernel.h"
#include <cuda_fp16.h>
#include <stdint.h>

#define TPB 128
#define EPT 16
#define NC 2048
#define MARGIN 128
#define SHF 12
#define PARTS 6
#define ROWS_PER_PART 128

__device__ __forceinline__ int warpInclScanP(int v) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        asm volatile("{ .reg .s32 t; .reg .pred p;\n\t"
                     " shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff;\n\t"
                     " @p add.s32 %0, t, %0;\n\t"
                     "}" : "+r"(v) : "r"(d));
    }
    return v;
}

__device__ __forceinline__ int addWarpPrefix4(int inc, const int* sred, int w) {
    const int4 A = *(const int4*)(sred);
    int add = 0;
    if (w > 0) add += A.x;
    if (w > 1) add += A.y;
    if (w > 2) add += A.z;
    return inc + add;
}

__device__ __forceinline__ int addWarpPrefix8(int inc, const int* sred, int w) {
    const int4 A = *(const int4*)(sred);
    const int4 B = *(const int4*)(sred + 4);
    int add = 0;
    if (w > 0) add += A.x;
    if (w > 1) add += A.y;
    if (w > 2) add += A.z;
    if (w > 3) add += A.w;
    if (w > 4) add += B.x;
    if (w > 5) add += B.y;
    if (w > 6) add += B.z;
    return inc + add;
}

__device__ __forceinline__ float sampledScore(unsigned bits) {
    union Bits {
        unsigned u;
        __half2 h;
    } x;
    x.u = bits;
    const float2 f = __half22float2(x.h);
    return f.x + f.y;
}

__device__ __forceinline__ float scoreFromKey(int key) {
    union Bits {
        unsigned short u;
        __half h;
    } x;
    x.u = (unsigned short)key;
    x.u ^= ((x.u >> 15) & 1u) * 0x7FFFu;
    return __half2float(x.h);
}

__device__ __forceinline__ int keyFromScore(float score) {
    union Bits {
        unsigned short u;
        __half h;
    } x;
    x.h = __float2half_rn(score);
    x.u ^= ((x.u >> 15) & 1u) * 0x7FFFu;
    return (int)(short)x.u;
}

__global__ void k_offsets(const int* __restrict__ tile_sizes,
                          int* __restrict__ off, int CQ) {
    const int h = blockIdx.x;
    __shared__ __align__(16) int sred[8];
    __shared__ int carry;
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int c0 = 0; c0 < CQ; c0 += 256) {
        int c = c0 + threadIdx.x;
        int v = (c < CQ) ? tile_sizes[(size_t)h * CQ + c] : 0;
        int inc = warpInclScanP(v);
        if (lane == 31) sred[w] = inc;
        __syncthreads();
        inc = addWarpPrefix8(inc, sred, w);
        int excl = inc - v + carry;
        if (c < CQ) off[(size_t)h * CQ + c] = excl;
        __syncthreads();
        if (threadIdx.x == 255) carry += inc;
        __syncthreads();
    }
}

// A parent tile of n rows becomes ceil(n/cap) consecutive virtual tiles in
// the already cluster-grouped rowlist.  Derive the complete virtual layout
// directly from the parent counts: no per-row virtual labels, rank tensor,
// scatter, or bincount are necessary.  The two scans run in the same fixed
// head-local order as k_offsets and only manipulate exact integers.
__global__ void k_virtual_layout(const int* __restrict__ tile_sizes,
                                 int* __restrict__ virtual_sizes,
                                 int* __restrict__ off,
                                 int* __restrict__ vbase,
                                 int* __restrict__ nsplit,
                                 int CQ, int CQV, int cap) {
    const int h = blockIdx.x;
    __shared__ __align__(16) int sred_n[8];
    __shared__ __align__(16) int sred_v[8];
    __shared__ int carry_n, carry_v;
    if (threadIdx.x == 0) {
        carry_n = 0;
        carry_v = 0;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int c0 = 0; c0 < CQ; c0 += 256) {
        const int c = c0 + threadIdx.x;
        const int n = (c < CQ) ? tile_sizes[(size_t)h * CQ + c] : 0;
        const int nv = (n + cap - 1) / cap;
        int inc_n = warpInclScanP(n);
        int inc_v = warpInclScanP(nv);
        if (lane == 31) {
            sred_n[w] = inc_n;
            sred_v[w] = inc_v;
        }
        __syncthreads();
        inc_n = addWarpPrefix8(inc_n, sred_n, w);
        inc_v = addWarpPrefix8(inc_v, sred_v, w);
        const int q0 = inc_n - n + carry_n;
        const int v0 = inc_v - nv + carry_v;
        if (c < CQ) {
            vbase[(size_t)h * CQ + c] = v0;
            nsplit[(size_t)h * CQ + c] = nv;
            for (int s = 0; s < nv; ++s) {
                const int rem = n - s * cap;
                const int vs = rem < cap ? rem : cap;
                virtual_sizes[(size_t)h * CQV + v0 + s] = vs;
                off[(size_t)h * CQV + v0 + s] = q0 + s * cap;
            }
        }
        __syncthreads();
        if (threadIdx.x == 255) {
            carry_n += inc_n;
            carry_v += inc_v;
        }
        __syncthreads();
    }
    for (int v = carry_v + threadIdx.x; v < CQV; v += blockDim.x) {
        virtual_sizes[(size_t)h * CQV + v] = 0;
        off[(size_t)h * CQV + v] = 0;
    }
}

#define KLO(w) ((int)(short)(w))
#define KHI(w) ((int)(short)((w) >> 16))
#define XFORM(w) ((w) ^= (((w) >> 15) & 0x00010001u) * 0x7FFFu)

#define HBIN1(kk, j) { int _d = vp - (kk); _d = _d < 0 ? 0 : _d; \
                       _d = _d > tmax ? tmax : _d; atomicAdd(&hist[_d], szp[j]); }
#define HBIN(w, j)  { HBIN1(KLO(w), j) HBIN1(KHI(w), (j) + 1) }

#define HHI1(kk, j) atomicAdd(&hist[127 - ((kk) >> 8)], szp[j]);
#define HHI(w, j)   { HHI1(KLO(w), j) HHI1(KHI(w), (j) + 1) }

#define HLO1(kk, j) { int _i = (((kk) >> 8) == bh) ? (511 - ((kk) & 255)) : (512 + lane); \
                      atomicAdd(&hist[_i], szp[j]); }
#define HLO(w, j)   { HLO1(KLO(w), j) HLO1(KHI(w), (j) + 1) }

#define GE1(kk, j)  if ((kk) >= vstar) gmask |= (1u << (j));
#define GE(w, j)    { GE1(KLO(w), j) GE1(KHI(w), (j) + 1) }

#define GT1(kk, j)  { if ((kk) > vstar) gmask |= (1u << (j)); \
                      if ((kk) == vstar) tmask |= (1u << (j)); }
#define TIEFIX(j0, j1, p_init) { int _p = (p_init); \
    _Pragma("unroll") \
    for (int j = (j0); j < (j1); ++j) if (tmask & (1u << j)) { \
        const int sj = szp[j] >> SHF; \
        if (_p < R) { gmask |= (1u << j); \
                      if (_p + sj >= R) rcb[idx_c] = sgt + _p + sj; } \
        _p += sj; } }
#define GT(w, j)    { GT1(KLO(w), j) GT1(KHI(w), (j) + 1) }

#define FOR8(M) { M(rA.x, 0) M(rA.y, 2) M(rA.z, 4) M(rA.w, 6) \
                  M(rB.x, 8) M(rB.y, 10) M(rB.z, 12) M(rB.w, 14) }

__global__ void __launch_bounds__(TPB, 5) k_main(
    const __half* __restrict__ gl,
    const int* __restrict__ sizes,
    const int* __restrict__ rowlist,
    const int* __restrict__ off,
    const int* __restrict__ tile_sizes,
    const int* __restrict__ nsp,
    unsigned char* __restrict__ uni,
    int* __restrict__ rowcnt,
    int N, int CQ, int partial_stride) {
    const int linear = blockIdx.x;
    const int t = linear % CQ;
    const int part = linear / CQ;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ __align__(16) int hist[544];
    __shared__ __align__(16) int sredA[8];
    __shared__ __align__(16) float smean[4];
    __shared__ int s_b, s_pre, s_hv;

    const int nrows = tile_sizes[(size_t)h * CQ + t];
    int nparts = (nrows + ROWS_PER_PART - 1) / ROWS_PER_PART;
    nparts = nparts > PARTS ? PARTS : nparts;
    unsigned short* __restrict__ partial =
        (unsigned short*)uni + ((size_t)h * CQ + t) * partial_stride
        + part * TPB;
    if (part >= nparts) {
        partial[tid] = 0;
        return;
    }

    const int ns = *nsp;
    const int nsP = ns << SHF;

    int szp[EPT];
    {
        const int4* sp = (const int4*)(sizes + (size_t)h * NC + 8 * tid);
        int4 a = sp[0], b = sp[1];
        szp[0] = (a.x << SHF) + 1; szp[1] = (a.y << SHF) + 1;
        szp[2] = (a.z << SHF) + 1; szp[3] = (a.w << SHF) + 1;
        szp[4] = (b.x << SHF) + 1; szp[5] = (b.y << SHF) + 1;
        szp[6] = (b.z << SHF) + 1; szp[7] = (b.w << SHF) + 1;
        const int4* sq = (const int4*)(sizes + (size_t)h * NC + 1024 + 8 * tid);
        a = sq[0]; b = sq[1];
        szp[8] = (a.x << SHF) + 1; szp[9] = (a.y << SHF) + 1;
        szp[10] = (a.z << SHF) + 1; szp[11] = (a.w << SHF) + 1;
        szp[12] = (b.x << SHF) + 1; szp[13] = (b.y << SHF) + 1;
        szp[14] = (b.z << SHF) + 1; szp[15] = (b.w << SHF) + 1;
    }

    const int rbase = off[(size_t)h * CQ + t];
    const int* __restrict__ rl = rowlist + (size_t)h * N + rbase;
    const __half* __restrict__ glh = gl + (size_t)h * N * NC + 8 * tid;
    int* __restrict__ rcb = rowcnt + (size_t)h * N;

    const int lane = tid & 31, warp = tid >> 5;
    const int tmax = 256 + lane;
    unsigned myacc0 = 0u, myacc1 = 0u;

    int idx_c = 0;
    uint4 rA = make_uint4(0, 0, 0, 0), rB = make_uint4(0, 0, 0, 0);
    {
        idx_c = rl[part];
        const __half* g = glh + (size_t)idx_c * NC;
        rA = *(const uint4*)(g);
        rB = *(const uint4*)(g + 1024);
    }

    float sample = sampledScore(rA.x);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        sample += __shfl_down_sync(0xffffffffu, sample, d);
    if (lane == 0) smean[warp] = sample;
    __syncthreads();
    float sampleMean = (smean[0] + smean[1] + smean[2] + smean[3]) *
                       (1.0f / 256.0f);
    float residual = 0.0f;
    const int budget100 = ns * 100;
    const float initialResidual =
        (budget100 <= N) ? 2.461f :
        (budget100 <= 2 * N) ? 2.186f :
        (budget100 <= 5 * N) ? 1.743f : 1.358f;

    int iter = 0;
    for (int rp = part; rp < nrows; rp += nparts, ++iter) {
        int idx_n = 0;
        uint4 nA = make_uint4(0, 0, 0, 0), nB = make_uint4(0, 0, 0, 0);
        if (rp + nparts < nrows) {
            idx_n = rl[rp + nparts];
            const __half* g = glh + (size_t)idx_n * NC;
            nA = *(const uint4*)(g);
            nB = *(const uint4*)(g + 1024);
        }

        XFORM(rA.x); XFORM(rA.y); XFORM(rA.z); XFORM(rA.w);
        XFORM(rB.x); XFORM(rB.y); XFORM(rB.z); XFORM(rB.w);

        const int predicted = keyFromScore(sampleMean +
                                           ((iter == 0) ? initialResidual : residual));
        const int vp = predicted + (MARGIN - 1);
        hist[tid] = 0;
        hist[128 + tid] = 0;
        if (tid == 0) s_b = 256;
        __syncthreads();
        FOR8(HBIN)
        __syncthreads();
        {
            const int2 hh = *(const int2*)(hist + 2 * tid);
            int inc = warpInclScanP(hh.x + hh.y);
            if (lane == 31) sredA[warp] = inc;
            __syncthreads();
            inc = addWarpPrefix4(inc, sredA, warp);
            const int base = inc - hh.x - hh.y;
            const int p0 = base + hh.x;
            if (p0 >= nsP && base < nsP) { s_b = 2 * tid;     s_pre = base; s_hv = hh.x; }
            if (inc >= nsP && p0 < nsP) { s_b = 2 * tid + 1; s_pre = p0;   s_hv = hh.y; }
        }
        __syncthreads();

        int vstar = vp - s_b;
        int packedPre = s_pre;
        int hvb = s_hv;

        if ((unsigned)(s_b - 1) > 253u) {
            hist[tid] = 0; hist[128 + tid] = 0;
            hist[256 + tid] = 0; hist[384 + tid] = 0;
            __syncthreads();
            FOR8(HHI)
            __syncthreads();
            {
                const int2 hh = *(const int2*)(hist + 2 * tid);
                int inc = warpInclScanP(hh.x + hh.y);
                if (lane == 31) sredA[warp] = inc;
                __syncthreads();
                inc = addWarpPrefix4(inc, sredA, warp);
                const int base = inc - hh.x - hh.y;
                const int p0 = base + hh.x;
                if (p0 >= nsP && base < nsP) { s_b = 2 * tid;     s_pre = base; }
                if (inc >= nsP && p0 < nsP) { s_b = 2 * tid + 1; s_pre = p0; }
            }
            __syncthreads();
            const int bh = 127 - s_b;
            const int pre = s_pre;
            FOR8(HLO)
            __syncthreads();
            {
                const int2 hh = *(const int2*)(hist + 256 + 2 * tid);
                int inc = warpInclScanP(hh.x + hh.y);
                if (lane == 31) sredA[warp] = inc;
                __syncthreads();
                inc = addWarpPrefix4(inc, sredA, warp) + pre;
                const int base = inc - hh.x - hh.y;
                const int p0 = base + hh.x;
                if (p0 >= nsP && base < nsP) { s_b = 2 * tid;     s_pre = base; s_hv = hh.x; }
                if (inc >= nsP && p0 < nsP) { s_b = 2 * tid + 1; s_pre = p0;   s_hv = hh.y; }
            }
            __syncthreads();
            vstar = (bh << 8) | (255 - s_b);
            packedPre = s_pre;
            hvb = s_hv;
        }

        const float observedResidual = scoreFromKey(vstar) - sampleMean;
        residual = (iter == 0) ? observedResidual
                               : fmaf(0.125f, observedResidual - residual, residual);

        const int sgt = packedPre >> SHF;
        unsigned gmask = 0u;

        if ((hvb & 0xFFF) == 1) {
            FOR8(GE)
            if (tid == 0) rcb[idx_c] = sgt + (hvb >> SHF);
        } else {
            const int R = ns - sgt;
            unsigned tmask = 0u;
            FOR8(GT)
            int loc0 = 0, loc1 = 0;
            if (tmask) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (tmask & (1u << j)) loc0 += (szp[j] >> SHF);
#pragma unroll
                for (int j = 8; j < EPT; ++j)
                    if (tmask & (1u << j)) loc1 += (szp[j] >> SHF);
            }
            int i0 = warpInclScanP(loc0);
            int i1 = warpInclScanP(loc1);
            if (lane == 31) { sredA[warp] = i0; sredA[4 + warp] = i1; }
            __syncthreads();
            const int4 WA = *(const int4*)(sredA);
            const int4 WB = *(const int4*)(sredA + 4);
            int a0 = 0, a1 = 0;
            if (warp > 0) { a0 += WA.x; a1 += WB.x; }
            if (warp > 1) { a0 += WA.y; a1 += WB.y; }
            if (warp > 2) { a0 += WA.z; a1 += WB.z; }
            const int totLow = WA.x + WA.y + WA.z + WA.w;
            const int p0 = i0 + a0 - loc0;
            const int p1 = totLow + i1 + a1 - loc1;
            if (tmask) {
                TIEFIX(0, 8, p0)
                TIEFIX(8, EPT, p1)
            }
        }

        myacc0 |= (gmask & 0xFFu);
        myacc1 |= (gmask >> 8);

        float nextSample = sampledScore(nA.x);
#pragma unroll
        for (int d = 16; d > 0; d >>= 1)
            nextSample += __shfl_down_sync(0xffffffffu, nextSample, d);
        if (lane == 0) smean[warp] = nextSample;

        rA = nA; rB = nB;
        idx_c = idx_n;
        __syncthreads();
        sampleMean = (smean[0] + smean[1] + smean[2] + smean[3]) *
                     (1.0f / 256.0f);
    }

    partial[tid] = (unsigned short)((myacc0 & 0xFFu) | ((myacc1 & 0xFFu) << 8));
}

__global__ void __launch_bounds__(TPB, 8) k_expand(unsigned char* __restrict__ uni) {
    const int tile = blockIdx.x;
    const int tid = threadIdx.x;
    unsigned short* __restrict__ partial =
        (unsigned short*)(uni + (size_t)tile * NC);
    unsigned bits = 0;
#pragma unroll
    for (int p = 0; p < PARTS; ++p)
        bits |= partial[p * TPB + tid];
    __syncthreads();

    unsigned char* out = uni + (size_t)tile * NC + 8 * tid;
    {
        const unsigned bm = bits & 0xFFu;
        uint2 o;
        o.x = (bm & 1u) | ((bm & 2u) << 7) | ((bm & 4u) << 14) | ((bm & 8u) << 21);
        o.y = ((bm >> 4) & 1u) | ((bm & 32u) << 3) | ((bm & 64u) << 10) | ((bm & 128u) << 17);
        *(uint2*)(out) = o;
    }
    {
        const unsigned bm = bits >> 8;
        uint2 o;
        o.x = (bm & 1u) | ((bm & 2u) << 7) | ((bm & 4u) << 14) | ((bm & 8u) << 21);
        o.y = ((bm >> 4) & 1u) | ((bm & 32u) << 3) | ((bm & 64u) << 10) | ((bm & 128u) << 17);
        *(uint2*)(out + 1024) = o;
    }
}

// k_main already accumulates the selected-cluster state as two 8-bit masks
// per thread.  Publish those masks as the final LSB-first int32 bitmap rather
// than expanding them to 2048 byte flags and packing those again into the
// same 64 words.  In split mode the virtual-tile masks are OR-folded here,
// directly from the partials, so no expanded virtual or parent union exists.
template <bool SPLIT>
__global__ void __launch_bounds__(TPB) k_pack_partials(
    const unsigned short* __restrict__ partial,
    const int* __restrict__ vbase,
    const int* __restrict__ nsplit,
    int* __restrict__ packed,
    int CQ, int CQV, bool pin_last = false) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int vb = SPLIT ? vbase[(size_t)h * CQ + t] : t;
    const int nv = SPLIT ? nsplit[(size_t)h * CQ + t] : 1;

    unsigned bits = 0;
    for (int s = 0; s < nv; ++s) {
        const unsigned short* tile = partial
            + ((size_t)h * CQV + vb + s) * (PARTS * TPB);
#pragma unroll
        for (int p = 0; p < PARTS; ++p)
            bits |= tile[p * TPB + tid];
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int src = lane & ~3;
    const unsigned mask = 0xffffffffu;
    const unsigned b0 = __shfl_sync(mask, bits, src);
    const unsigned b1 = __shfl_sync(mask, bits, src + 1);
    const unsigned b2 = __shfl_sync(mask, bits, src + 2);
    const unsigned b3 = __shfl_sync(mask, bits, src + 3);
    if ((lane & 3) == 0) {
        unsigned lo = (b0 & 0xffu) | ((b1 & 0xffu) << 8)
                    | ((b2 & 0xffu) << 16) | ((b3 & 0xffu) << 24);
        unsigned hi = ((b0 >> 8) & 0xffu) | (((b1 >> 8) & 0xffu) << 8)
                    | (((b2 >> 8) & 0xffu) << 16)
                    | (((b3 >> 8) & 0xffu) << 24);
        const int w = warp * 8 + (lane >> 2);
        if (pin_last && w == 31) hi |= 0x80000000u;
        int* out = packed + ((size_t)h * CQ + t) * (NC / 32);
        out[w] = (int)lo;
        out[32 + w] = (int)hi;
    }
}

void fscu_launch(const void* gl, const void* sizes, const void* rowlist,
                 const void* tile_sizes, const void* ns,
                 void* uni, void* rowcnt,
                 void* off,
                 int H, int N, int CQ, cudaStream_t stream) {
    k_offsets<<<H, 256, 0, stream>>>((const int*)tile_sizes, (int*)off, CQ);
    dim3 g3(CQ * PARTS, H);
    k_main<<<g3, TPB, 0, stream>>>((const __half*)gl, (const int*)sizes,
                                   (const int*)rowlist, (const int*)off,
                                   (const int*)tile_sizes, (const int*)ns,
                                   (unsigned char*)uni, (int*)rowcnt, N, CQ,
                                   NC / 2);
    k_expand<<<H * CQ, TPB, 0, stream>>>((unsigned char*)uni);
}

void fscu_split_launch(const void* gl, const void* sizes, const void* rowlist,
                       const void* tile_sizes, int cap, const void* ns,
                       void* uni, void* rowcnt,
                       void* virtual_sizes, void* off,
                       void* vbase, void* nsplit,
                       int H, int N, int CQ, int CQV,
                       cudaStream_t stream) {
    k_virtual_layout<<<H, 256, 0, stream>>>(
        (const int*)tile_sizes, (int*)virtual_sizes, (int*)off,
        (int*)vbase, (int*)nsplit, CQ, CQV, cap);
    dim3 g3(CQV * PARTS, H);
    k_main<<<g3, TPB, 0, stream>>>(
        (const __half*)gl, (const int*)sizes, (const int*)rowlist,
        (const int*)off, (const int*)virtual_sizes, (const int*)ns,
        (unsigned char*)uni, (int*)rowcnt, N, CQV, NC / 2);
    k_expand<<<H * CQV, TPB, 0, stream>>>((unsigned char*)uni);
}

void fscu_packed_launch(const void* gl, const void* sizes,
                        const void* rowlist, const void* tile_sizes,
                        const void* ns, void* partial, void* packed,
                        void* rowcnt, void* off,
                        int H, int N, int CQ, cudaStream_t stream) {
    k_offsets<<<H, 256, 0, stream>>>((const int*)tile_sizes, (int*)off, CQ);
    dim3 g3(CQ * PARTS, H);
    k_main<<<g3, TPB, 0, stream>>>(
        (const __half*)gl, (const int*)sizes, (const int*)rowlist,
        (const int*)off, (const int*)tile_sizes, (const int*)ns,
        (unsigned char*)partial, (int*)rowcnt, N, CQ, PARTS * TPB);
    k_pack_partials<false><<<dim3(CQ, H), TPB, 0, stream>>>(
        (const unsigned short*)partial, nullptr, nullptr, (int*)packed,
        CQ, CQ);
}

void fscu_split_packed_launch(
    const void* gl, const void* sizes, const void* rowlist,
    const void* tile_sizes, int cap, const void* ns,
    void* partial, void* packed, void* rowcnt,
    void* virtual_sizes, void* off, void* vbase, void* nsplit,
    int H, int N, int CQ, int CQV, cudaStream_t stream) {
    k_virtual_layout<<<H, 256, 0, stream>>>(
        (const int*)tile_sizes, (int*)virtual_sizes, (int*)off,
        (int*)vbase, (int*)nsplit, CQ, CQV, cap);
    dim3 g3(CQV * PARTS, H);
    k_main<<<g3, TPB, 0, stream>>>(
        (const __half*)gl, (const int*)sizes, (const int*)rowlist,
        (const int*)off, (const int*)virtual_sizes, (const int*)ns,
        (unsigned char*)partial, (int*)rowcnt, N, CQV, PARTS * TPB);
    k_pack_partials<true><<<dim3(CQ, H), TPB, 0, stream>>>(
        (const unsigned short*)partial, (const int*)vbase,
        (const int*)nsplit, (int*)packed, CQ, CQV);
}

// ============================================================================
// Fused FP16-MMA QU @ cks^T + exact per-query selection + union (ZERO gl HBM!)
// Eliminates 724 MB gl write + 724 MB gl read = 1.45 GB HBM traffic on refresh!
// Strict precision compliance: FP16 mma.sync.m16n8k16 with FP32 accumulation
// and RN-to-FP16 conversion (identical arithmetic to cuBLAS/CUTLASS score_bmm).
// ============================================================================
#define FUSED_TPB 512
#define FUSED_BQ 16
#define FUSED_RPP 128
#define FUSED_CK_STG 256

__device__ __forceinline__ int su_swz32(int r, int c8) {
    return r * 32 + ((c8 ^ ((r >> 1) & 3)) << 3);
}
__device__ __forceinline__ void su_cp16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void su_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int NG>
__device__ __forceinline__ void su_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(NG) : "memory");
}
__device__ __forceinline__ void su_ldm2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void su_ldm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void su_mma_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t su_pack_f16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void su_grp_bar(int grp) {
    asm volatile("bar.sync %0, 128;" :: "r"(grp + 1) : "memory");
}

// =========================================================================
// Fused QU @ cks^T (FP16 Tensor Core MMA m16n8k16, FP32 acc) + Exact 512-Bin
// Histogram Selection + Union Bitmap: eliminates 2.9 GB gl HBM roundtrip!
// 512 threads/CTA (16 warps, 1 CTA/SM, 99,584 B overlaid SMEM, 0 bytes spill):
//   Phase 1: all 16 warps compute 16 x 2048 FP16 scores into sGl[16][2056]
//            in 8 double-buffered BN=256 steps on L2-resident cks (128 KiB/head).
//   Phase 2: 4 concurrent 128-thread warp-groups (bar.sync 1..4) run exact
//            512-bin (MARGIN=256) selection on rows [0..3], [4..7], [8..11], [12..15].
// =========================================================================
#define SGL_STRIDE 2056
#define F512_TPB 512
#define F512_MARGIN 256

__device__ __forceinline__ int f_swz32(int r, int cc) {
    return r * 32 + ((cc ^ ((r >> 1) & 3)) << 3);
}
__device__ __forceinline__ void f_cp16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void f_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N_WAIT> __device__ __forceinline__ void f_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}
__device__ __forceinline__ void f_ldm_x4(uint32_t& r0, uint32_t& r1,
                                         uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void f_mma_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t f_pack_f16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void wg4_bar(int wg) {
    if (wg == 0)      asm volatile("bar.sync 1, 128;" ::: "memory");
    else if (wg == 1) asm volatile("bar.sync 2, 128;" ::: "memory");
    else if (wg == 2) asm volatile("bar.sync 3, 128;" ::: "memory");
    else              asm volatile("bar.sync 4, 128;" ::: "memory");
}

#define F512_HBIN1(kk, j) { int _d = vp - (kk); _d = _d < 0 ? 0 : _d; \
                            _d = _d > tmax512 ? tmax512 : _d; atomicAdd(&hist[_d], szp[j]); }
#define F512_HBIN(w, j)   { F512_HBIN1(KLO(w), j) F512_HBIN1(KHI(w), (j) + 1) }

template <bool SPLIT_P1>
__global__ void __launch_bounds__(F512_TPB, 1) k_main_fused_512(
    const __half* __restrict__ QU,
    const __half* __restrict__ cks,
    const int* __restrict__ sizes,
    const int* __restrict__ rowlist,
    const int* __restrict__ off,
    const int* __restrict__ tile_sizes,
    const int* __restrict__ nsp,
    unsigned short* __restrict__ uni_partial,
    int* __restrict__ rowcnt,
    int N, int CQ, int partial_stride) {
    const int linear = blockIdx.x;
    const int t = SPLIT_P1 ? linear : (linear % CQ);
    const int part = SPLIT_P1 ? 0 : (linear / CQ);
    const int h = blockIdx.y;
    const int tid = threadIdx.x;

    const int nrows = tile_sizes[(size_t)h * CQ + t];
    int nparts = 1;
    if (!SPLIT_P1) {
        nparts = (nrows + ROWS_PER_PART - 1) / ROWS_PER_PART;
        nparts = nparts > PARTS ? PARTS : nparts;
    }
    unsigned short* __restrict__ partial =
        uni_partial + ((size_t)h * CQ + t) * partial_stride + part * TPB;
    if (nrows <= 0 || (!SPLIT_P1 && part >= nparts)) {
        if (tid < TPB) partial[tid] = 0;
        return;
    }

    extern __shared__ __align__(128) char smem_raw[];
    uint16_t* sGl = (uint16_t*)smem_raw;                       // 16 * 2056 = 65,792 B
    char* sOvl = smem_raw + 16 * SGL_STRIDE * sizeof(uint16_t);
    // Phase 1 overlay (33,792 B)
    uint16_t* sCK = (uint16_t*)sOvl;                           // 2 * 256 * 32 = 32,768 B
    uint16_t* sQU = sCK + 2 * 256 * 32;                        // 16 * 32 = 1,024 B
    // Phase 2 overlay (9,984 B)
    int* sHistBase = (int*)sOvl;                               // 4 * 544 = 8,704 B
    int* sRedBase  = sHistBase + 4 * 544;                      // 4 * 8 = 128 B
    float* sMeanBase = (float*)(sRedBase + 32);                // 4 * 4 = 64 B
    int* sScalarBase = (int*)(sMeanBase + 16);                 // 4 * 4 = 64 B
    unsigned short* sAcc = (unsigned short*)(sScalarBase + 16);// 4 * 128 = 1,024 B

    const int wg = tid >> 7;
    const int ltid = tid & 127;
    const int warp = tid >> 5;
    const int lwarp = ltid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int q4 = lane & 3;
    const int mat = lane >> 3;
    const int r8 = lane & 7;

    int* hist = sHistBase + wg * 544;
    int* sredA = sRedBase + wg * 8;
    float* smean = sMeanBase + wg * 4;
    int* s_sc = sScalarBase + wg * 4;

    const int ns = *nsp;
    const int nsP = ns << SHF;

    int szp[EPT];
    {
        const int4* sp = (const int4*)(sizes + (size_t)h * NC + 8 * ltid);
        int4 a = sp[0], b = sp[1];
        szp[0] = (a.x << SHF) + 1; szp[1] = (a.y << SHF) + 1;
        szp[2] = (a.z << SHF) + 1; szp[3] = (a.w << SHF) + 1;
        szp[4] = (b.x << SHF) + 1; szp[5] = (b.y << SHF) + 1;
        szp[6] = (b.z << SHF) + 1; szp[7] = (b.w << SHF) + 1;
        const int4* sq = (const int4*)(sizes + (size_t)h * NC + 1024 + 8 * ltid);
        a = sq[0]; b = sq[1];
        szp[8] = (a.x << SHF) + 1; szp[9] = (a.y << SHF) + 1;
        szp[10] = (a.z << SHF) + 1; szp[11] = (a.w << SHF) + 1;
        szp[12] = (b.x << SHF) + 1; szp[13] = (b.y << SHF) + 1;
        szp[14] = (b.z << SHF) + 1; szp[15] = (b.w << SHF) + 1;
    }

    const int rbase = off[(size_t)h * CQ + t];
    const int* __restrict__ rl = rowlist + (size_t)h * N + rbase;
    const uint16_t* __restrict__ QUh = (const uint16_t*)QU + (size_t)h * N * 32;
    const uint16_t* __restrict__ cksh = (const uint16_t*)cks + (size_t)h * NC * 32;
    int* __restrict__ rcb = rowcnt + (size_t)h * N;

    const int tmax512 = 512 + lane;
    unsigned myacc0 = 0u, myacc1 = 0u;
    const int budget100 = ns * 100;
    const float initialResidual =
        (budget100 <= N) ? 2.461f :
        (budget100 <= 2 * N) ? 2.186f :
        (budget100 <= 5 * N) ? 1.743f : 1.358f;
    float residual = 0.0f;
    int wg_iter = 0;

    const int start_r = SPLIT_P1 ? 0 : ((nrows * part) / nparts);
    const int end_r = SPLIT_P1 ? nrows : ((nrows * (part + 1)) / nparts);

    const int ck_cc = tid & 3;
    const int ck_r0 = tid >> 2;
    const int qrow_ld = ((mat & 1) ? (r8 + 8) : r8);
    const int qcol_off = (mat >= 2) ? 1 : 0;
    const int krow_ld = warp * 16 + ((mat >> 1) << 3) + r8;
    const int kcol_off = mat & 1;

    for (int rb = start_r; rb < end_r; rb += 16) {
        const int rem = (end_r - rb < 16) ? (end_r - rb) : 16;

        // ---- Phase 1: 16 warps compute 16 x 2048 FP16 scores in 8 steps (BN=256) ----
        if (tid < 64) {
            const int qr = tid >> 2;
            const int qc = tid & 3;
            const int orig = rl[rb + ((qr < rem) ? qr : 0)];
            f_cp16((uint32_t)__cvta_generic_to_shared(sQU + f_swz32(qr, qc)),
                   QUh + (size_t)orig * 32 + qc * 8);
        }
        {
            uint16_t* dst0 = sCK;
            f_cp16((uint32_t)__cvta_generic_to_shared(dst0 + f_swz32(ck_r0, ck_cc)),
                   cksh + (size_t)ck_r0 * 32 + ck_cc * 8);
            f_cp16((uint32_t)__cvta_generic_to_shared(dst0 + f_swz32(ck_r0 + 128, ck_cc)),
                   cksh + (size_t)(ck_r0 + 128) * 32 + ck_cc * 8);
        }
        f_cp_commit();
        f_cp_wait<0>();
        __syncthreads();

        uint32_t Qa[2][4];
        f_ldm_x4(Qa[0][0], Qa[0][1], Qa[0][2], Qa[0][3],
                 (uint32_t)__cvta_generic_to_shared(sQU + f_swz32(qrow_ld, qcol_off)));
        f_ldm_x4(Qa[1][0], Qa[1][1], Qa[1][2], Qa[1][3],
                 (uint32_t)__cvta_generic_to_shared(sQU + f_swz32(qrow_ld, 2 + qcol_off)));

#pragma unroll 1
        for (int step = 0; step < 8; ++step) {
            const int stg = step & 1;
            const int nstg = stg ^ 1;
            if (step + 1 < 8) {
                uint16_t* dst = sCK + nstg * 256 * 32;
                const size_t base_row = (size_t)(step + 1) * 256;
                f_cp16((uint32_t)__cvta_generic_to_shared(dst + f_swz32(ck_r0, ck_cc)),
                       cksh + (base_row + ck_r0) * 32 + ck_cc * 8);
                f_cp16((uint32_t)__cvta_generic_to_shared(dst + f_swz32(ck_r0 + 128, ck_cc)),
                       cksh + (base_row + ck_r0 + 128) * 32 + ck_cc * 8);
                f_cp_commit();
            }

            const uint16_t* sCur = sCK + stg * 256 * 32;
            uint32_t b0[4], b1[4];
            f_ldm_x4(b0[0], b0[1], b0[2], b0[3],
                     (uint32_t)__cvta_generic_to_shared(sCur + f_swz32(krow_ld, kcol_off)));
            f_ldm_x4(b1[0], b1[1], b1[2], b1[3],
                     (uint32_t)__cvta_generic_to_shared(sCur + f_swz32(krow_ld, 2 + kcol_off)));

            float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
            float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;
            f_mma_f16(d00, d01, d02, d03, Qa[0][0], Qa[0][1], Qa[0][2], Qa[0][3], b0[0], b0[1]);
            f_mma_f16(d10, d11, d12, d13, Qa[0][0], Qa[0][1], Qa[0][2], Qa[0][3], b0[2], b0[3]);
            f_mma_f16(d00, d01, d02, d03, Qa[1][0], Qa[1][1], Qa[1][2], Qa[1][3], b1[0], b1[1]);
            f_mma_f16(d10, d11, d12, d13, Qa[1][0], Qa[1][1], Qa[1][2], Qa[1][3], b1[2], b1[3]);

            const int col0 = step * 256 + warp * 16 + 2 * q4;
            *(uint32_t*)(sGl + g_id * SGL_STRIDE + col0) = f_pack_f16x2(d00, d01);
            *(uint32_t*)(sGl + (g_id + 8) * SGL_STRIDE + col0) = f_pack_f16x2(d02, d03);
            *(uint32_t*)(sGl + g_id * SGL_STRIDE + col0 + 8) = f_pack_f16x2(d10, d11);
            *(uint32_t*)(sGl + (g_id + 8) * SGL_STRIDE + col0 + 8) = f_pack_f16x2(d12, d13);

            if (step + 1 < 8) {
                f_cp_wait<0>();
                __syncthreads();
            }
        }
        __syncthreads();

        // ---- Phase 2: 4-WG Concurrent 512-Bin Exact Histogram Selection ----
        const int r_lo = wg * 4;
        const int r_hi = (r_lo + 4 < rem) ? (r_lo + 4) : rem;
        for (int r = r_lo; r < r_hi; ++r, ++wg_iter) {
            const int idx_c = rl[rb + r];
            const uint16_t* rowp = sGl + r * SGL_STRIDE + 8 * ltid;
            uint4 rA = *(const uint4*)(rowp);
            uint4 rB = *(const uint4*)(rowp + 1024);

            float sample = sampledScore(rA.x);
#pragma unroll
            for (int d = 16; d > 0; d >>= 1)
                sample += __shfl_down_sync(0xffffffffu, sample, d);
            if (lane == 0) smean[lwarp] = sample;

            XFORM(rA.x); XFORM(rA.y); XFORM(rA.z); XFORM(rA.w);
            XFORM(rB.x); XFORM(rB.y); XFORM(rB.z); XFORM(rB.w);

            *(int4*)(hist + 4 * ltid) = make_int4(0, 0, 0, 0);
            if (ltid == 0) s_sc[0] = 512;
            wg4_bar(wg);

            const float sampleMean = (smean[0] + smean[1] + smean[2] + smean[3]) * (1.0f / 256.0f);
            const int predicted = keyFromScore(sampleMean + ((wg_iter == 0) ? initialResidual : residual));
            const int vp = predicted + (F512_MARGIN - 1);
            FOR8(F512_HBIN)
            wg4_bar(wg);
            {
                const int4 hh = *(const int4*)(hist + 4 * ltid);
                const int s4 = hh.x + hh.y + hh.z + hh.w;
                int inc = warpInclScanP(s4);
                if (lane == 31) sredA[lwarp] = inc;
                wg4_bar(wg);
                inc = addWarpPrefix4(inc, sredA, lwarp);
                const int base = inc - s4;
                const int p0 = base + hh.x;
                const int p1 = p0 + hh.y;
                const int p2 = p1 + hh.z;
                if (p0 >= nsP && base < nsP) { s_sc[0] = 4 * ltid;     s_sc[1] = base; s_sc[2] = hh.x; }
                if (p1 >= nsP && p0   < nsP) { s_sc[0] = 4 * ltid + 1; s_sc[1] = p0;   s_sc[2] = hh.y; }
                if (p2 >= nsP && p1   < nsP) { s_sc[0] = 4 * ltid + 2; s_sc[1] = p1;   s_sc[2] = hh.z; }
                if (inc >= nsP && p2  < nsP) { s_sc[0] = 4 * ltid + 3; s_sc[1] = p2;   s_sc[2] = hh.w; }
            }
            wg4_bar(wg);

            int vstar = vp - s_sc[0];
            int packedPre = s_sc[1];
            int hvb = s_sc[2];

            if ((unsigned)(s_sc[0] - 1) > 509u) {
                *(int4*)(hist + 4 * ltid) = make_int4(0, 0, 0, 0);
                wg4_bar(wg);
                FOR8(HHI)
                wg4_bar(wg);
                {
                    const int2 hh = *(const int2*)(hist + 2 * ltid);
                    int inc = warpInclScanP(hh.x + hh.y);
                    if (lane == 31) sredA[lwarp] = inc;
                    wg4_bar(wg);
                    inc = addWarpPrefix4(inc, sredA, lwarp);
                    const int base = inc - hh.x - hh.y;
                    const int p0 = base + hh.x;
                    if (p0 >= nsP && base < nsP) { s_sc[0] = 2 * ltid;     s_sc[1] = base; }
                    if (inc >= nsP && p0 < nsP)  { s_sc[0] = 2 * ltid + 1; s_sc[1] = p0;   }
                }
                wg4_bar(wg);
                const int bh = 127 - s_sc[0];
                const int pre = s_sc[1];
                FOR8(HLO)
                wg4_bar(wg);
                {
                    const int2 hh = *(const int2*)(hist + 256 + 2 * ltid);
                    int inc = warpInclScanP(hh.x + hh.y);
                    if (lane == 31) sredA[lwarp] = inc;
                    wg4_bar(wg);
                    inc = addWarpPrefix4(inc, sredA, lwarp) + pre;
                    const int base = inc - hh.x - hh.y;
                    const int p0 = base + hh.x;
                    if (p0 >= nsP && base < nsP) { s_sc[0] = 2 * ltid;     s_sc[1] = base; s_sc[2] = hh.x; }
                    if (inc >= nsP && p0 < nsP)  { s_sc[0] = 2 * ltid + 1; s_sc[1] = p0;   s_sc[2] = hh.y; }
                }
                wg4_bar(wg);
                vstar = (bh << 8) | (255 - s_sc[0]);
                packedPre = s_sc[1];
                hvb = s_sc[2];
            }

            const float observedResidual = scoreFromKey(vstar) - sampleMean;
            residual = (wg_iter == 0) ? observedResidual
                                      : fmaf(0.25f, observedResidual - residual, residual);

            const int sgt = packedPre >> SHF;
            unsigned gmask = 0u;

            if ((hvb & 0xFFF) == 1) {
                FOR8(GE)
                if (ltid == 0) rcb[idx_c] = sgt + (hvb >> SHF);
            } else {
                const int R = ns - sgt;
                unsigned tmask = 0u;
                FOR8(GT)
                int loc0 = 0, loc1 = 0;
                if (tmask) {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        if (tmask & (1u << j)) loc0 += (szp[j] >> SHF);
#pragma unroll
                    for (int j = 8; j < EPT; ++j)
                        if (tmask & (1u << j)) loc1 += (szp[j] >> SHF);
                }
                int i0 = warpInclScanP(loc0);
                int i1 = warpInclScanP(loc1);
                if (lane == 31) { sredA[lwarp] = i0; sredA[4 + lwarp] = i1; }
                wg4_bar(wg);
                const int4 WA = *(const int4*)(sredA);
                const int4 WB = *(const int4*)(sredA + 4);
                int a0 = 0, a1 = 0;
                if (lwarp > 0) { a0 += WA.x; a1 += WB.x; }
                if (lwarp > 1) { a0 += WA.y; a1 += WB.y; }
                if (lwarp > 2) { a0 += WA.z; a1 += WB.z; }
                const int totLow = WA.x + WA.y + WA.z + WA.w;
                const int p0 = i0 + a0 - loc0;
                const int p1 = totLow + i1 + a1 - loc1;
                if (tmask) {
                    TIEFIX(0, 8, p0)
                    TIEFIX(8, EPT, p1)
                }
            }

            myacc0 |= (gmask & 0xFFu);
            myacc1 |= (gmask >> 8);
            wg4_bar(wg);
        }
        __syncthreads();
    }

    const unsigned short mybits = (unsigned short)((myacc0 & 0xFFu) | ((myacc1 & 0xFFu) << 8));
    sAcc[wg * TPB + ltid] = mybits;
    __syncthreads();
    if (tid < TPB) {
        partial[tid] = sAcc[tid] | sAcc[TPB + tid] | sAcc[2 * TPB + tid] | sAcc[3 * TPB + tid];
    }
}

template <bool SPLIT, int NPARTS>
__global__ void __launch_bounds__(TPB) k_pack_partials_n(
    const unsigned short* __restrict__ partial,
    const int* __restrict__ vbase,
    const int* __restrict__ nsplit,
    int* __restrict__ packed,
    int CQ, int CQV, bool pin_last = false) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int vb = SPLIT ? vbase[(size_t)h * CQ + t] : t;
    const int nv = SPLIT ? nsplit[(size_t)h * CQ + t] : 1;

    unsigned bits = 0;
    for (int s = 0; s < nv; ++s) {
        const unsigned short* tile = partial
            + ((size_t)h * CQV + vb + s) * (NPARTS * TPB);
#pragma unroll
        for (int p = 0; p < NPARTS; ++p)
            bits |= tile[p * TPB + tid];
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int src = lane & ~3;
    const unsigned mask = 0xffffffffu;
    const unsigned b0 = __shfl_sync(mask, bits, src);
    const unsigned b1 = __shfl_sync(mask, bits, src + 1);
    const unsigned b2 = __shfl_sync(mask, bits, src + 2);
    const unsigned b3 = __shfl_sync(mask, bits, src + 3);
    if ((lane & 3) == 0) {
        unsigned lo = (b0 & 0xffu) | ((b1 & 0xffu) << 8)
                    | ((b2 & 0xffu) << 16) | ((b3 & 0xffu) << 24);
        unsigned hi = ((b0 >> 8) & 0xffu) | (((b1 >> 8) & 0xffu) << 8)
                    | (((b2 >> 8) & 0xffu) << 16)
                    | (((b3 >> 8) & 0xffu) << 24);
        const int w = warp * 8 + (lane >> 2);
        if (pin_last && w == 31) hi |= 0x80000000u;
        int* out = packed + ((size_t)h * CQ + t) * (NC / 32);
        out[w] = (int)lo;
        out[32 + w] = (int)hi;
    }
}

// =========================================================================
// SM120 FP8 E4M3 (m16n8k32) + Atomic-Free Warp-Independent Selection
// Replaces FP16 m16n8k16 (2x K-steps) + 2048 shared-memory atomics/row with:
//   Phase 1: FP8 E4M3 m16n8k32 (1 K-step covers all r=32 dims, 2x smaller sCK,
//            768 TFLOPS TC peak, exact per-row Q & per-centroid CKS scaling).
//   Phase 2: 16 independent warps (1 row/warp, ZERO atomics, ZERO bar.sync),
//            single-pass bracket + sparse active-mask binary search + exact
//            ascending cluster-index tie-breaking.
// =========================================================================
__device__ __forceinline__ int su_swz32b(int r, int cc) {
    return r * 32 + ((cc ^ ((r >> 2) & 1)) << 4);
}
__device__ __forceinline__ uint32_t su_cvt_e4m3x4(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void su_mma_fp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int su_xform16(uint16_t u) {
    u ^= ((u >> 15) & 1u) * 0x7FFFu;
    return (int)(short)u;
}
__device__ __forceinline__ int su_warp_sum(int v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
__device__ __forceinline__ int su_warp_min(int v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1)
        v = min(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}
__device__ __forceinline__ int su_warp_max(int v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1)
        v = max(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__global__ void __launch_bounds__(128, 4) k_quant_cks_e4m3(
    const __half* __restrict__ cks,
    uint8_t* __restrict__ cks_fp8,
    float* __restrict__ cks_scale) {
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int lg = tid & 3;
    const int c = blockIdx.x * 32 + (tid >> 2);
    if (c >= NC) return;
    const size_t row = (size_t)h * NC + c;
    const uint4 h8 = *reinterpret_cast<const uint4*>(cks + row * 32 + lg * 8);
    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&h8.x));
    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&h8.y));
    const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&h8.z));
    const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&h8.w));
    float am = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))),
                     fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const float sc = fmaxf(am * (1.0f / 448.0f), 1e-6f);
    const float inv = 1.0f / sc;
    const uint32_t p0 = su_cvt_e4m3x4(a0.x * inv, a0.y * inv, a1.x * inv, a1.y * inv);
    const uint32_t p1 = su_cvt_e4m3x4(a2.x * inv, a2.y * inv, a3.x * inv, a3.y * inv);
    *reinterpret_cast<uint2*>(cks_fp8 + row * 32 + lg * 8) = make_uint2(p0, p1);
    if (lg == 0) cks_scale[row] = sc;
}

template <bool SPLIT_P1>
__global__ void __launch_bounds__(F512_TPB, 1) k_main_fused_fp8_512(
    const __half* __restrict__ QU,
    const uint8_t* __restrict__ cks_fp8,
    const float* __restrict__ cks_scale,
    const int* __restrict__ sizes,
    const int* __restrict__ rowlist,
    const int* __restrict__ off,
    const int* __restrict__ tile_sizes,
    const int* __restrict__ nsp,
    unsigned short* __restrict__ uni_partial,
    int* __restrict__ rowcnt,
    int N, int CQ, int partial_stride) {
    const int linear = blockIdx.x;
    const int t = SPLIT_P1 ? linear : (linear % CQ);
    const int part = SPLIT_P1 ? 0 : (linear / CQ);
    const int h = blockIdx.y;
    const int tid = threadIdx.x;

    const int nrows = tile_sizes[(size_t)h * CQ + t];
    int nparts = 1;
    if (!SPLIT_P1) {
        nparts = (nrows + ROWS_PER_PART - 1) / ROWS_PER_PART;
        nparts = nparts > PARTS ? PARTS : nparts;
    }
    unsigned short* __restrict__ partial =
        uni_partial + ((size_t)h * CQ + t) * partial_stride + part * TPB;
    if (nrows <= 0 || (!SPLIT_P1 && part >= nparts)) {
        if (tid < TPB) partial[tid] = 0;
        return;
    }

    extern __shared__ __align__(128) char smem_raw[];
    uint16_t* sGl = (uint16_t*)smem_raw;                       // 16 * 2056 * 2 = 65,792 B
    char* sOvl = smem_raw + 16 * SGL_STRIDE * sizeof(uint16_t);
    // Phase 1 overlay (33,344 B -> total 99,136 B <= 101,376 B!):
    // Double-buffered BN=512 FP8 cks (ONLY 4 steps for all 2048 centroids!)
    uint8_t* sCK = (uint8_t*)sOvl;                             // 2 * 512 * 32 = 32,768 B
    uint8_t* sQU = sCK + 2 * 512 * 32;                         // 16 * 32      = 512 B
    float* sQSc = (float*)(sQU + 16 * 32);                     // 16 * 4       = 64 B
    // Phase 2 overlay (10,048 B):
    int* sHistBase = (int*)sOvl;                               // 4 * 544 = 8,704 B
    int* sRedBase  = sHistBase + 4 * 544;                      // 4 * 8 = 128 B
    float* sMeanBase = (float*)(sRedBase + 32);                // 4 * 8 = 128 B (sum + sqsum)
    int* sScalarBase = (int*)(sMeanBase + 32);                 // 4 * 4 = 64 B
    unsigned short* sAcc = (unsigned short*)(sScalarBase + 16);// 4 * 128 = 1,024 B

    const int wg = tid >> 7;
    const int ltid = tid & 127;
    const int warp = tid >> 5;
    const int lwarp = ltid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int q4 = lane & 3;
    const int mat = lane >> 3;
    const int r8 = lane & 7;

    int* hist = sHistBase + wg * 544;
    int* sredA = sRedBase + wg * 8;
    float* smean = sMeanBase + wg * 8;
    int* s_sc = sScalarBase + wg * 4;

    const int ns = *nsp;
    const int nsP = ns << SHF;

    int szp[EPT];
    {
        const int4* sp = (const int4*)(sizes + (size_t)h * NC + 8 * ltid);
        int4 a = sp[0], b = sp[1];
        szp[0] = (a.x << SHF) + 1; szp[1] = (a.y << SHF) + 1;
        szp[2] = (a.z << SHF) + 1; szp[3] = (a.w << SHF) + 1;
        szp[4] = (b.x << SHF) + 1; szp[5] = (b.y << SHF) + 1;
        szp[6] = (b.z << SHF) + 1; szp[7] = (b.w << SHF) + 1;
        const int4* sq = (const int4*)(sizes + (size_t)h * NC + 1024 + 8 * ltid);
        a = sq[0]; b = sq[1];
        szp[8] = (a.x << SHF) + 1; szp[9] = (a.y << SHF) + 1;
        szp[10] = (a.z << SHF) + 1; szp[11] = (a.w << SHF) + 1;
        szp[12] = (b.x << SHF) + 1; szp[13] = (b.y << SHF) + 1;
        szp[14] = (b.z << SHF) + 1; szp[15] = (b.w << SHF) + 1;
    }

    const int rbase = off[(size_t)h * CQ + t];
    const int* __restrict__ rl = rowlist + (size_t)h * N + rbase;
    const __half* __restrict__ QUh = QU + (size_t)h * N * 32;
    const uint8_t* __restrict__ ckfh = cks_fp8 + (size_t)h * NC * 32;
    const float* __restrict__ cksch = cks_scale + (size_t)h * NC;
    int* __restrict__ rcb = rowcnt + (size_t)h * N;

    const int tmax512 = 512 + lane;
    unsigned myacc0 = 0u, myacc1 = 0u;
    const int budget100 = ns * 100;
    const float initialZ =
        (budget100 <= N) ? 2.461f :
        (budget100 <= 2 * N) ? 2.186f :
        (budget100 <= 5 * N) ? 1.850f : 1.358f;
    float residual = 0.0f;
    int wg_iter = 0;

    const int start_r = SPLIT_P1 ? 0 : ((nrows * part) / nparts);
    const int end_r = SPLIT_P1 ? nrows : ((nrows * (part + 1)) / nparts);

    const int ck_cc = tid & 1;     // 0..1 (16B chunk)
    const int ck_r0 = tid >> 1;    // 0..255
    const int qrow_ld = (mat & 1) ? (r8 + 8) : r8;
    const int qcc_ld = (mat >= 2) ? 1 : 0;
    const int krow_ld0 = warp * 32 + ((mat >> 1) << 3) + r8;
    const int krow_ld1 = krow_ld0 + 16;
    const int kcc_ld = mat & 1;

    for (int rb = start_r; rb < end_r; rb += 16) {
        const int rem = (end_r - rb < 16) ? (end_r - rb) : 16;

        // ---- Phase 1: 16 warps compute 16 x 2048 scores in 4 steps (BN=512, FP8 m16n8k32) ----
        if (tid < 64) {
            const int qr = tid >> 2;
            const int lg = tid & 3;
            const int orig = rl[rb + ((qr < rem) ? qr : 0)];
            const uint4 h8 = *reinterpret_cast<const uint4*>(QUh + (size_t)orig * 32 + lg * 8);
            const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&h8.x));
            const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&h8.y));
            const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&h8.z));
            const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&h8.w));
            float am = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))),
                             fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float sc = fmaxf(am * (1.0f / 448.0f), 1e-6f);
            const float inv = 1.0f / sc;
            const uint32_t p0 = su_cvt_e4m3x4(a0.x * inv, a0.y * inv, a1.x * inv, a1.y * inv);
            const uint32_t p1 = su_cvt_e4m3x4(a2.x * inv, a2.y * inv, a3.x * inv, a3.y * inv);
            *reinterpret_cast<uint2*>(sQU + su_swz32b(qr, lg >> 1) + ((lg & 1) << 3)) = make_uint2(p0, p1);
            if (lg == 0) sQSc[qr] = sc;
        }
        // Stage 0: 512 centroids x 32B = 16 KB (2 cp16 per thread)
        f_cp16((uint32_t)__cvta_generic_to_shared(sCK + su_swz32b(ck_r0, ck_cc)),
               ckfh + (size_t)ck_r0 * 32 + ck_cc * 16);
        f_cp16((uint32_t)__cvta_generic_to_shared(sCK + su_swz32b(ck_r0 + 256, ck_cc)),
               ckfh + (size_t)(ck_r0 + 256) * 32 + ck_cc * 16);
        f_cp_commit();
        f_cp_wait<0>();
        __syncthreads();

        uint32_t Qa[4];
        f_ldm_x4(Qa[0], Qa[1], Qa[2], Qa[3],
                 (uint32_t)__cvta_generic_to_shared(sQU + su_swz32b(qrow_ld, qcc_ld)));
        const float qscA = sQSc[g_id];
        const float qscB = sQSc[g_id + 8];

#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int stg = step & 1;
            const int nstg = stg ^ 1;
            if (step + 1 < 4) {
                uint8_t* dst = sCK + nstg * 512 * 32;
                const size_t base_row = (size_t)(step + 1) * 512;
                f_cp16((uint32_t)__cvta_generic_to_shared(dst + su_swz32b(ck_r0, ck_cc)),
                       ckfh + (base_row + ck_r0) * 32 + ck_cc * 16);
                f_cp16((uint32_t)__cvta_generic_to_shared(dst + su_swz32b(ck_r0 + 256, ck_cc)),
                       ckfh + (base_row + ck_r0 + 256) * 32 + ck_cc * 16);
                f_cp_commit();
            }

            const uint8_t* sCur = sCK + stg * 512 * 32;
            uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
            f_ldm_x4(b0, b1, b2, b3,
                     (uint32_t)__cvta_generic_to_shared(sCur + su_swz32b(krow_ld0, kcc_ld)));
            f_ldm_x4(b4, b5, b6, b7,
                     (uint32_t)__cvta_generic_to_shared(sCur + su_swz32b(krow_ld1, kcc_ld)));

            float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
            float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;
            float d20 = 0.f, d21 = 0.f, d22 = 0.f, d23 = 0.f;
            float d30 = 0.f, d31 = 0.f, d32 = 0.f, d33 = 0.f;
            su_mma_fp8(d00, d01, d02, d03, Qa[0], Qa[1], Qa[2], Qa[3], b0, b1);
            su_mma_fp8(d10, d11, d12, d13, Qa[0], Qa[1], Qa[2], Qa[3], b2, b3);
            su_mma_fp8(d20, d21, d22, d23, Qa[0], Qa[1], Qa[2], Qa[3], b4, b5);
            su_mma_fp8(d30, d31, d32, d33, Qa[0], Qa[1], Qa[2], Qa[3], b6, b7);

            const int col0 = step * 512 + warp * 32 + 2 * q4;
            const float2 cs0 = __ldg(reinterpret_cast<const float2*>(cksch + col0));
            const float2 cs1 = __ldg(reinterpret_cast<const float2*>(cksch + col0 + 8));
            const float2 cs2 = __ldg(reinterpret_cast<const float2*>(cksch + col0 + 16));
            const float2 cs3 = __ldg(reinterpret_cast<const float2*>(cksch + col0 + 24));
            d00 *= qscA * cs0.x; d01 *= qscA * cs0.y;
            d02 *= qscB * cs0.x; d03 *= qscB * cs0.y;
            d10 *= qscA * cs1.x; d11 *= qscA * cs1.y;
            d12 *= qscB * cs1.x; d13 *= qscB * cs1.y;
            d20 *= qscA * cs2.x; d21 *= qscA * cs2.y;
            d22 *= qscB * cs2.x; d23 *= qscB * cs2.y;
            d30 *= qscA * cs3.x; d31 *= qscA * cs3.y;
            d32 *= qscB * cs3.x; d33 *= qscB * cs3.y;

            *(uint32_t*)(sGl + g_id * SGL_STRIDE + col0) = f_pack_f16x2(d00, d01);
            *(uint32_t*)(sGl + (g_id + 8) * SGL_STRIDE + col0) = f_pack_f16x2(d02, d03);
            *(uint32_t*)(sGl + g_id * SGL_STRIDE + col0 + 8) = f_pack_f16x2(d10, d11);
            *(uint32_t*)(sGl + (g_id + 8) * SGL_STRIDE + col0 + 8) = f_pack_f16x2(d12, d13);
            *(uint32_t*)(sGl + g_id * SGL_STRIDE + col0 + 16) = f_pack_f16x2(d20, d21);
            *(uint32_t*)(sGl + (g_id + 8) * SGL_STRIDE + col0 + 16) = f_pack_f16x2(d22, d23);
            *(uint32_t*)(sGl + g_id * SGL_STRIDE + col0 + 24) = f_pack_f16x2(d30, d31);
            *(uint32_t*)(sGl + (g_id + 8) * SGL_STRIDE + col0 + 24) = f_pack_f16x2(d32, d33);

            if (step + 1 < 4) {
                f_cp_wait<0>();
                __syncthreads();
            }
        }
        __syncthreads();

        // ---- Phase 2: 4-WG Concurrent 512-Bin Exact Histogram Selection ----
        // Uses sampleStd-scaled predictor (eliminates wg_iter==0 fallback!)
        // and branchless 1-ULP bins (preserves (hvb&0xFFF)==1 fast path!).
        const int r_lo = wg * 4;
        const int r_hi = (r_lo + 4 < rem) ? (r_lo + 4) : rem;
        for (int r = r_lo; r < r_hi; ++r, ++wg_iter) {
            const int idx_c = rl[rb + r];
            if (ns >= N) {
                myacc0 = 0xFFu;
                myacc1 = 0xFFu;
                if (ltid == 0) rcb[idx_c] = N;
                wg4_bar(wg);
                continue;
            }
            const uint16_t* rowp = sGl + r * SGL_STRIDE + 8 * ltid;
            uint4 rA = *(const uint4*)(rowp);
            uint4 rB = *(const uint4*)(rowp + 1024);

            const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(&rA.x));
            float sample = sf.x + sf.y;
            float sample2 = sf.x * sf.x + sf.y * sf.y;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                sample += __shfl_down_sync(0xffffffffu, sample, d);
                sample2 += __shfl_down_sync(0xffffffffu, sample2, d);
            }
            if (lane == 0) { smean[lwarp] = sample; smean[4 + lwarp] = sample2; }

            XFORM(rA.x); XFORM(rA.y); XFORM(rA.z); XFORM(rA.w);
            XFORM(rB.x); XFORM(rB.y); XFORM(rB.z); XFORM(rB.w);

            *(int4*)(hist + 4 * ltid) = make_int4(0, 0, 0, 0);
            if (ltid == 0) s_sc[0] = 512;
            wg4_bar(wg);

            const float sampleMean = (smean[0] + smean[1] + smean[2] + smean[3]) * (1.0f / 256.0f);
            float pred_res = residual;
            if (wg_iter == 0) {
                const float ex2 = (smean[4] + smean[5] + smean[6] + smean[7]) * (1.0f / 256.0f);
                const float sstd = sqrtf(fmaxf(ex2 - sampleMean * sampleMean, 0.25f));
                pred_res = initialZ * sstd;
            }
            const int predicted = keyFromScore(sampleMean + pred_res);
            const int vp = predicted + (F512_MARGIN - 1);
            FOR8(F512_HBIN)
            wg4_bar(wg);
            {
                const int4 hh = *(const int4*)(hist + 4 * ltid);
                const int s4 = hh.x + hh.y + hh.z + hh.w;
                int inc = warpInclScanP(s4);
                if (lane == 31) sredA[lwarp] = inc;
                wg4_bar(wg);
                inc = addWarpPrefix4(inc, sredA, lwarp);
                const int base = inc - s4;
                const int p0 = base + hh.x;
                const int p1 = p0 + hh.y;
                const int p2 = p1 + hh.z;
                if (p0 >= nsP && base < nsP) { s_sc[0] = 4 * ltid;     s_sc[1] = base; s_sc[2] = hh.x; }
                if (p1 >= nsP && p0   < nsP) { s_sc[0] = 4 * ltid + 1; s_sc[1] = p0;   s_sc[2] = hh.y; }
                if (p2 >= nsP && p1   < nsP) { s_sc[0] = 4 * ltid + 2; s_sc[1] = p1;   s_sc[2] = hh.z; }
                if (inc >= nsP && p2  < nsP) { s_sc[0] = 4 * ltid + 3; s_sc[1] = p2;   s_sc[2] = hh.w; }
            }
            wg4_bar(wg);

            int vstar = vp - s_sc[0];
            int packedPre = s_sc[1];
            int hvb = s_sc[2];

            if ((unsigned)(s_sc[0] - 1) > 509u) {
                *(int4*)(hist + 4 * ltid) = make_int4(0, 0, 0, 0);
                wg4_bar(wg);
                FOR8(HHI)
                wg4_bar(wg);
                {
                    const int2 hh = *(const int2*)(hist + 2 * ltid);
                    int inc = warpInclScanP(hh.x + hh.y);
                    if (lane == 31) sredA[lwarp] = inc;
                    wg4_bar(wg);
                    inc = addWarpPrefix4(inc, sredA, lwarp);
                    const int base = inc - hh.x - hh.y;
                    const int p0 = base + hh.x;
                    if (p0 >= nsP && base < nsP) { s_sc[0] = 2 * ltid;     s_sc[1] = base; }
                    if (inc >= nsP && p0 < nsP)  { s_sc[0] = 2 * ltid + 1; s_sc[1] = p0;   }
                }
                wg4_bar(wg);
                const int bh = 127 - s_sc[0];
                const int pre = s_sc[1];
                FOR8(HLO)
                wg4_bar(wg);
                {
                    const int2 hh = *(const int2*)(hist + 256 + 2 * ltid);
                    int inc = warpInclScanP(hh.x + hh.y);
                    if (lane == 31) sredA[lwarp] = inc;
                    wg4_bar(wg);
                    inc = addWarpPrefix4(inc, sredA, lwarp) + pre;
                    const int base = inc - hh.x - hh.y;
                    const int p0 = base + hh.x;
                    if (p0 >= nsP && base < nsP) { s_sc[0] = 2 * ltid;     s_sc[1] = base; s_sc[2] = hh.x; }
                    if (inc >= nsP && p0 < nsP)  { s_sc[0] = 2 * ltid + 1; s_sc[1] = p0;   s_sc[2] = hh.y; }
                }
                wg4_bar(wg);
                vstar = (bh << 8) | (255 - s_sc[0]);
                packedPre = s_sc[1];
                hvb = s_sc[2];
            }

            const float observedResidual = scoreFromKey(vstar) - sampleMean;
            residual = (wg_iter == 0) ? observedResidual
                                      : fmaf(0.25f, observedResidual - residual, residual);

            const int sgt = packedPre >> SHF;
            unsigned gmask = 0u;

            if ((hvb & 0xFFF) == 1) {
                FOR8(GE)
                if (ltid == 0) rcb[idx_c] = sgt + (hvb >> SHF);
            } else {
                const int R = ns - sgt;
                unsigned tmask = 0u;
                FOR8(GT)
                int loc0 = 0, loc1 = 0;
                if (tmask) {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        if (tmask & (1u << j)) loc0 += (szp[j] >> SHF);
#pragma unroll
                    for (int j = 8; j < EPT; ++j)
                        if (tmask & (1u << j)) loc1 += (szp[j] >> SHF);
                }
                int i0 = warpInclScanP(loc0);
                int i1 = warpInclScanP(loc1);
                if (lane == 31) { sredA[lwarp] = i0; sredA[4 + lwarp] = i1; }
                wg4_bar(wg);
                const int4 WA = *(const int4*)(sredA);
                const int4 WB = *(const int4*)(sredA + 4);
                int a0 = 0, a1 = 0;
                if (lwarp > 0) { a0 += WA.x; a1 += WB.x; }
                if (lwarp > 1) { a0 += WA.y; a1 += WB.y; }
                if (lwarp > 2) { a0 += WA.z; a1 += WB.z; }
                const int totLow = WA.x + WA.y + WA.z + WA.w;
                const int p0 = i0 + a0 - loc0;
                const int p1 = totLow + i1 + a1 - loc1;
                if (tmask) {
                    TIEFIX(0, 8, p0)
                    TIEFIX(8, EPT, p1)
                }
            }

            myacc0 |= (gmask & 0xFFu);
            myacc1 |= (gmask >> 8);
            wg4_bar(wg);
        }
        __syncthreads();
    }

    const unsigned short mybits = (unsigned short)((myacc0 & 0xFFu) | ((myacc1 & 0xFFu) << 8));
    sAcc[wg * TPB + ltid] = mybits;
    __syncthreads();
    if (tid < TPB) {
        partial[tid] = sAcc[tid] | sAcc[TPB + tid] | sAcc[2 * TPB + tid] | sAcc[3 * TPB + tid];
    }
}

static uint8_t* g_cks_fp8_buf = nullptr;
static float* g_cks_sc_buf = nullptr;
static int g_cks_fp8_cap_h = 0;
static bool g_fp8_smem_set_1 = false;
static bool g_fp8_smem_set_6 = false;

static inline int fused_fp8_smem_bytes() {
    return 16 * SGL_STRIDE * (int)sizeof(uint16_t)
         + 2 * 512 * 32 + 16 * 32 + 16 * (int)sizeof(float);
}
static inline void ensure_cks_fp8_ws(int H) {
    if (H > g_cks_fp8_cap_h) {
        if (g_cks_fp8_buf) cudaFree(g_cks_fp8_buf);
        if (g_cks_sc_buf) cudaFree(g_cks_sc_buf);
        cudaMalloc(&g_cks_fp8_buf, (size_t)H * NC * 32);
        cudaMalloc(&g_cks_sc_buf, (size_t)H * NC * sizeof(float));
        g_cks_fp8_cap_h = H;
    }
}
static inline void ensure_fp8_smem_1() {
    if (!g_fp8_smem_set_1) {
        cudaFuncSetAttribute(k_main_fused_fp8_512<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             fused_fp8_smem_bytes());
        g_fp8_smem_set_1 = true;
    }
}
static inline void ensure_fp8_smem_6() {
    if (!g_fp8_smem_set_6) {
        cudaFuncSetAttribute(k_main_fused_fp8_512<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             fused_fp8_smem_bytes());
        g_fp8_smem_set_6 = true;
    }
}
static inline int fp8_select_mode() {
    // 0 = original FP16, 1 = SM120 FP8 E4M3 (default)
    static int mode = -1;
    if (mode < 0) {
        const char* env = getenv("T2T_FP8_SELECT");
        mode = (env && env[0] == '0') ? 0 : 1;
    }
    return mode;
}

static bool g_fused_smem_set_1 = false;
static bool g_fused_smem_set_6 = false;
static inline int fused_smem_bytes() {
    return 16 * SGL_STRIDE * (int)sizeof(uint16_t)
         + (2 * 256 * 32 + 16 * 32) * (int)sizeof(uint16_t);
}
static inline void ensure_fused_smem_1() {
    if (!g_fused_smem_set_1) {
        cudaFuncSetAttribute(k_main_fused_512<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             fused_smem_bytes());
        g_fused_smem_set_1 = true;
    }
}
static inline void ensure_fused_smem_6() {
    if (!g_fused_smem_set_6) {
        cudaFuncSetAttribute(k_main_fused_512<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             fused_smem_bytes());
        g_fused_smem_set_6 = true;
    }
}

void fscu_fused_packed_launch(
    const void* QU, const void* cks, const void* sizes,
    const void* rowlist, const void* tile_sizes,
    const void* ns, void* partial, void* packed,
    void* rowcnt, void* off,
    int H, int N, int CQ, cudaStream_t stream, bool pin_last) {
    k_offsets<<<H, 256, 0, stream>>>((const int*)tile_sizes, (int*)off, CQ);
    dim3 g3(CQ * PARTS, H);
    const int mode = fp8_select_mode();
    if (mode == 1) {
        ensure_cks_fp8_ws(H);
        ensure_fp8_smem_6();
        k_quant_cks_e4m3<<<dim3(NC / 32, H), 128, 0, stream>>>(
            (const __half*)cks, g_cks_fp8_buf, g_cks_sc_buf);
        k_main_fused_fp8_512<false><<<g3, F512_TPB, fused_fp8_smem_bytes(), stream>>>(
            (const __half*)QU, g_cks_fp8_buf, g_cks_sc_buf, (const int*)sizes,
            (const int*)rowlist, (const int*)off, (const int*)tile_sizes,
            (const int*)ns, (unsigned short*)partial, (int*)rowcnt,
            N, CQ, PARTS * TPB);
    } else {
        ensure_fused_smem_6();
        k_main_fused_512<false><<<g3, F512_TPB, fused_smem_bytes(), stream>>>(
            (const __half*)QU, (const __half*)cks, (const int*)sizes,
            (const int*)rowlist, (const int*)off, (const int*)tile_sizes,
            (const int*)ns, (unsigned short*)partial, (int*)rowcnt,
            N, CQ, PARTS * TPB);
    }
    k_pack_partials<false><<<dim3(CQ, H), TPB, 0, stream>>>(
        (const unsigned short*)partial, nullptr, nullptr, (int*)packed,
        CQ, CQ, pin_last);
}

void fscu_fused_split_packed_launch(
    const void* QU, const void* cks, const void* sizes,
    const void* rowlist, const void* tile_sizes, int cap,
    const void* ns, void* partial, void* packed, void* rowcnt,
    void* virtual_sizes, void* off, void* vbase, void* nsplit,
    int H, int N, int CQ, int CQV, cudaStream_t stream, bool pin_last) {
    k_virtual_layout<<<H, 256, 0, stream>>>(
        (const int*)tile_sizes, (int*)virtual_sizes, (int*)off,
        (int*)vbase, (int*)nsplit, CQ, CQV, cap);
    const int mode = fp8_select_mode();
    if (mode == 1) {
        ensure_cks_fp8_ws(H);
        k_quant_cks_e4m3<<<dim3(NC / 32, H), 128, 0, stream>>>(
            (const __half*)cks, g_cks_fp8_buf, g_cks_sc_buf);
        if (cap <= FUSED_RPP) {
            ensure_fp8_smem_1();
            dim3 g3(CQV, H);
            k_main_fused_fp8_512<true><<<g3, F512_TPB, fused_fp8_smem_bytes(), stream>>>(
                (const __half*)QU, g_cks_fp8_buf, g_cks_sc_buf, (const int*)sizes,
                (const int*)rowlist, (const int*)off, (const int*)virtual_sizes,
                (const int*)ns, (unsigned short*)partial, (int*)rowcnt,
                N, CQV, TPB);
            k_pack_partials_n<true, 1><<<dim3(CQ, H), TPB, 0, stream>>>(
                (const unsigned short*)partial, (const int*)vbase,
                (const int*)nsplit, (int*)packed, CQ, CQV, pin_last);
        } else {
            ensure_fp8_smem_6();
            dim3 g3(CQV * PARTS, H);
            k_main_fused_fp8_512<false><<<g3, F512_TPB, fused_fp8_smem_bytes(), stream>>>(
                (const __half*)QU, g_cks_fp8_buf, g_cks_sc_buf, (const int*)sizes,
                (const int*)rowlist, (const int*)off, (const int*)virtual_sizes,
                (const int*)ns, (unsigned short*)partial, (int*)rowcnt,
                N, CQV, PARTS * TPB);
            k_pack_partials<true><<<dim3(CQ, H), TPB, 0, stream>>>(
                (const unsigned short*)partial, (const int*)vbase,
                (const int*)nsplit, (int*)packed, CQ, CQV, pin_last);
        }
        return;
    }
    if (cap <= FUSED_RPP) {
        ensure_fused_smem_1();
        dim3 g3(CQV, H);
        k_main_fused_512<true><<<g3, F512_TPB, fused_smem_bytes(), stream>>>(
            (const __half*)QU, (const __half*)cks, (const int*)sizes,
            (const int*)rowlist, (const int*)off, (const int*)virtual_sizes,
            (const int*)ns, (unsigned short*)partial, (int*)rowcnt,
            N, CQV, TPB);
        k_pack_partials_n<true, 1><<<dim3(CQ, H), TPB, 0, stream>>>(
            (const unsigned short*)partial, (const int*)vbase,
            (const int*)nsplit, (int*)packed, CQ, CQV, pin_last);
    } else {
        ensure_fused_smem_6();
        dim3 g3(CQV * PARTS, H);
        k_main_fused_512<false><<<g3, F512_TPB, fused_smem_bytes(), stream>>>(
            (const __half*)QU, (const __half*)cks, (const int*)sizes,
            (const int*)rowlist, (const int*)off, (const int*)virtual_sizes,
            (const int*)ns, (unsigned short*)partial, (int*)rowcnt,
            N, CQV, PARTS * TPB);
        k_pack_partials<true><<<dim3(CQ, H), TPB, 0, stream>>>(
            (const unsigned short*)partial, (const int*)vbase,
            (const int*)nsplit, (int*)packed, CQ, CQV, pin_last);
    }
}
