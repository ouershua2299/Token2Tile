#include "kernels.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define R32 32
#define D128 128

// ---------------------------------------------------------------------------
// configuration
// ---------------------------------------------------------------------------
#define AW_NW   8            // warps per assign CTA
#define AW_RPW  64           // rows per warp
#define AW_RPC  (AW_NW*AW_RPW)
#define AW_NGR  (AW_RPW/16)
#ifndef AW_NTILE
#define AW_NTILE 64          // clusters staged per iteration
#endif
#ifndef AUNROLL
#define AUNROLL 1
#endif
#ifndef ADIAG
#define ADIAG 0
#endif
#ifndef APREF
#define APREF 0
#endif
#ifndef QUNR
#define QUNR 8
#endif
#ifndef GUNR
#define GUNR 8
#endif
#ifndef CHTARGET
#define CHTARGET 900
#endif
#define PRAGMA_(x) _Pragma(#x)
#define PRAGMA(x) PRAGMA_(x)
#define UNROLLN(n) PRAGMA(unroll n)
#ifndef ANGR
#define ANGR 2
#endif
#ifndef AMINB
#define AMINB 4
#endif
#define ASTRIDE 40           // smem row stride (halves) for A tile

#define CS_NW   8
#define CBW_Q   16
#define CBW_K   8
#define LCH     512

#define VEPB    8192         // elements per block in vred

static inline int rup(int a, int b) { return ((a + b - 1) / b) * b; }
static inline int cdiv(int a, int b) { return (a + b - 1) / b; }

// ---------------------------------------------------------------------------
// centroid preparation:  cenB in mma-B fragment order (holding -2*c), cnorm fp32
// ---------------------------------------------------------------------------
__global__ void prep_cen_kernel(const __half* __restrict__ cen,
                                __half* __restrict__ cenB,
                                float* __restrict__ cnorm, int C, int Cp)
{
    int h = blockIdx.y;
    int g = blockIdx.x;
    int t = threadIdx.x;
    const __half* cenh = cen + (size_t)h * C * 32;
    __half* cbh = cenB + (size_t)h * Cp * 32;
    float* cnh = cnorm + (size_t)h * Cp;

    int q = t & 3, n = t >> 2;
    int c = g * 8 + n;
    const int kb[8] = {0, 1, 8, 9, 16, 17, 24, 25};
    __half vals[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = kb[j] + q * 2;
        vals[j] = (c < C) ? __hmul(__float2half(-2.0f), cenh[(size_t)c * 32 + k])
                          : __ushort_as_half((unsigned short)0);
    }
    *reinterpret_cast<uint4*>(cbh + (size_t)g * 256 + t * 8) =
        *reinterpret_cast<uint4*>(vals);

    if (t < 8) {
        int cc = g * 8 + t;
        if (cc < C) {
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                float v = __half2float(cenh[(size_t)cc * 32 + k]);
                s += v * v;
            }
            cnh[cc] = s;
        } else {
            cnh[cc] = INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// assign: label(i) = argmin_c ( ||c||^2 - 2 x_i . c ), ties -> lowest index
// ---------------------------------------------------------------------------
template <int NGR, int MINB, bool PIN_TAIL = false>
__global__ __launch_bounds__(AW_NW * 32, MINB)
void assign_kernel(const __half* __restrict__ X, const __half* __restrict__ cenB,
                   const float* __restrict__ cnorm, int* __restrict__ labels,
                   int N, int Cp, int pin_begin = 0, int pin_label = 0)
{
    __shared__ __half As[AW_NW * 16 * ASTRIDE];
    __shared__ __half Bs[AW_NTILE * 32];
    __shared__ float  Cs[AW_NTILE];

    int h = blockIdx.y;
    const __half* Xh  = X + (size_t)h * N * 32;
    const __half* cbh = cenB + (size_t)h * Cp * 32;
    const float*  cnh = cnorm + (size_t)h * Cp;
    int* labh = labels + (size_t)h * N;

    int tid = threadIdx.x;
    int w = tid >> 5, lane = tid & 31;
    int q = lane & 3;
    int rowBase  = blockIdx.x * (AW_NW * NGR * 16);
    int wRowBase = rowBase + w * (NGR * 16);

    if constexpr (PIN_TAIL) {
        if (rowBase >= pin_begin) {
            int g_id = lane >> 2;
#pragma unroll
            for (int rg = 0; rg < NGR; ++rg) {
                int r0 = wRowBase + rg * 16 + g_id;
                int r1 = r0 + 8;
                if (q == 0 && r0 < N) labh[r0] = pin_label;
                if (q == 0 && r1 < N) labh[r1] = pin_label;
            }
            return;
        }
    }

    __half* Aw = As + (size_t)w * 16 * ASTRIDE;

    uint32_t Af[NGR][2][4];
    {
        int m = lane >> 3, r8 = lane & 7;
        int rowOff = (m & 1) ? r8 + 8 : r8;
        int colOff = (m >= 2) ? 8 : 0;
        int ldr = lane >> 2;
        int ldc = (lane & 3) * 8;
#pragma unroll
        for (int rg = 0; rg < NGR; ++rg) {
            // stage 16 rows of A for this row-group into the small per-warp buffer
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int r = i * 8 + ldr;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                int gr = wRowBase + rg * 16 + r;
                if (gr < N) v = *reinterpret_cast<const uint4*>(Xh + (size_t)gr * 32 + ldc);
                *reinterpret_cast<uint4*>(Aw + r * ASTRIDE + ldc) = v;
            }
            __syncwarp();
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const __half* p = Aw + rowOff * ASTRIDE + ks * 16 + colOff;
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(Af[rg][ks][0]), "=r"(Af[rg][ks][1]),
                               "=r"(Af[rg][ks][2]), "=r"(Af[rg][ks][3])
                             : "r"(addr));
            }
            __syncwarp();
        }
    }

    float best[NGR][2];
    int   bidx[NGR][2];
#pragma unroll
    for (int rg = 0; rg < NGR; ++rg) {
        best[rg][0] = INFINITY; best[rg][1] = INFINITY;
        bidx[rg][0] = 0;        bidx[rg][1] = 0;
    }

    for (int cbase = 0; cbase < Cp; cbase += AW_NTILE) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < AW_NTILE / 64; ++u)
            reinterpret_cast<uint4*>(Bs)[u * 256 + tid] =
                reinterpret_cast<const uint4*>(cbh + (size_t)cbase * 32)[u * 256 + tid];
        for (int u = tid; u < AW_NTILE; u += AW_NW * 32) Cs[u] = cnh[cbase + u];
        __syncthreads();

UNROLLN(AUNROLL)
        for (int g = 0; g < AW_NTILE / 8; ++g) {
            uint4 b = *reinterpret_cast<const uint4*>(Bs + g * 256 + lane * 8);
            float2 cn = *reinterpret_cast<const float2*>(Cs + g * 8 + q * 2);
            // build the mma C-operand quad once per centroid group; without this
            // ptxas re-materialises the consecutive-register quad inside every
            // row-group iteration (4 extra MOVs per mma).
            float cc0, cc1, cc2, cc3;
            asm volatile("mov.f32 %0, %4;\n\tmov.f32 %1, %5;\n\t"
                         "mov.f32 %2, %4;\n\tmov.f32 %3, %5;\n"
                         : "=f"(cc0), "=f"(cc1), "=f"(cc2), "=f"(cc3)
                         : "f"(cn.x), "f"(cn.y));
            int col0 = cbase + g * 8 + q * 2;
            int col1 = col0 + 1;
#pragma unroll
            for (int rg = 0; rg < NGR; ++rg) {
                float d0, d1, d2, d3;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
                             : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                             : "r"(Af[rg][0][0]), "r"(Af[rg][0][1]),
                               "r"(Af[rg][0][2]), "r"(Af[rg][0][3]),
                               "r"(b.x), "r"(b.y),
                               "f"(cc0), "f"(cc1), "f"(cc2), "f"(cc3));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                             : "r"(Af[rg][1][0]), "r"(Af[rg][1][1]),
                               "r"(Af[rg][1][2]), "r"(Af[rg][1][3]),
                               "r"(b.z), "r"(b.w));

#if ADIAG
                best[rg][0] = fminf(best[rg][0], fminf(d0, d1));
                best[rg][1] = fminf(best[rg][1], fminf(d2, d3));
                bidx[rg][0] = col0; bidx[rg][1] = col1;
#else
                float m0 = fminf(d0, d1);
                int   i0 = (d0 <= d1) ? col0 : col1;
                bool  p0 = m0 < best[rg][0];
                bidx[rg][0] = p0 ? i0 : bidx[rg][0];
                best[rg][0] = fminf(best[rg][0], m0);

                float m1 = fminf(d2, d3);
                int   i1 = (d2 <= d3) ? col0 : col1;
                bool  p1 = m1 < best[rg][1];
                bidx[rg][1] = p1 ? i1 : bidx[rg][1];
                best[rg][1] = fminf(best[rg][1], m1);
#endif
            }
        }
    }

#pragma unroll
    for (int rg = 0; rg < NGR; ++rg) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            float bv = best[rg][s];
            int   bi = bidx[rg][s];
#pragma unroll
            for (int mask = 1; mask < 4; mask <<= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
                int   oi = __shfl_xor_sync(0xffffffffu, bi, mask);
                if (ov < bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (q == 0) {
                int row = wRowBase + rg * 16 + (lane >> 2) + s * 8;
                if (row < N) {
                    // Pinned trailing keys (context tokens) are forced into
                    // the reserved last key cluster before the histogram and
                    // grouping consume klab.  Launches without pinned keys
                    // instantiate PIN_TAIL=false and do not carry this
                    // branch.
                    //
                    if constexpr (PIN_TAIL)
                        bi = (row >= pin_begin) ? pin_label : bi;
                    labh[row] = bi;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SM120 FP8 E4M3 (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32)
// centroid prep + assign: single MMA covers all r=32 dims, 0B As smem,
// 2x smaller Bs smem, exact per-row X scale + exact per-centroid C scale.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t km_cvt_e4m3x4(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__global__ void prep_cen_fp8_kernel(const __half* __restrict__ cen,
                                    uint8_t* __restrict__ cenB_fp8,
                                    float2* __restrict__ cnsc,
                                    int C, int Cp)
{
    int h = blockIdx.y;
    int g = blockIdx.x;
    int t = threadIdx.x;
    const __half* cenh = cen + (size_t)h * C * 32;
    uint8_t* cbh = cenB_fp8 + (size_t)h * Cp * 32;
    float2* cnsc_h = cnsc + (size_t)h * Cp;

    int q = t & 3, n = t >> 2;
    int c = g * 8 + n;
    const bool valid = (c < C);
    float2 a0 = make_float2(0.f, 0.f), a1 = make_float2(0.f, 0.f);
    float2 b0 = make_float2(0.f, 0.f), b1 = make_float2(0.f, 0.f);
    if (valid) {
        const uint2 u0 = *reinterpret_cast<const uint2*>(cenh + (size_t)c * 32 + q * 4);
        const uint2 u1 = *reinterpret_cast<const uint2*>(cenh + (size_t)c * 32 + 16 + q * 4);
        a0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
        a1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
        b0 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
        b1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
    }
    float am = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))),
                     fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b1.x), fabsf(b1.y))));
    float ss = (a0.x * a0.x + a0.y * a0.y) + (a1.x * a1.x + a1.y * a1.y)
             + (b0.x * b0.x + b0.y * b0.y) + (b1.x * b1.x + b1.y * b1.y);
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    if (valid) {
        const float sc = fmaxf(am * (1.0f / 448.0f), 1e-6f);
        const float neg_inv = -1.0f / sc;
        const uint32_t p0 = km_cvt_e4m3x4(a0.x * neg_inv, a0.y * neg_inv, a1.x * neg_inv, a1.y * neg_inv);
        const uint32_t p1 = km_cvt_e4m3x4(b0.x * neg_inv, b0.y * neg_inv, b1.x * neg_inv, b1.y * neg_inv);
        *reinterpret_cast<uint2*>(cbh + (size_t)g * 256 + t * 8) = make_uint2(p0, p1);
        if (q == 0) cnsc_h[c] = make_float2(ss, 2.0f * sc);
    } else {
        *reinterpret_cast<uint2*>(cbh + (size_t)g * 256 + t * 8) = make_uint2(0u, 0u);
        if (q == 0) cnsc_h[c] = make_float2(INFINITY, 0.0f);
    }
}

template <int NGR, int MINB, bool PIN_TAIL = false>
__global__ __launch_bounds__(AW_NW * 32, MINB)
void assign_fp8_kernel(const __half* __restrict__ X,
                       const uint8_t* __restrict__ cenB_fp8,
                       const float2* __restrict__ cnsc,
                       int* __restrict__ labels,
                       int N, int Cp, int pin_begin = 0, int pin_label = 0)
{
    __shared__ __align__(16) uint8_t Bs[AW_NTILE * 32];
    __shared__ __align__(16) float2  Cs[AW_NTILE];

    int h = blockIdx.y;
    int tid = threadIdx.x;
    int w = tid >> 5, lane = tid & 31;
    int g_id = lane >> 2;
    int q = lane & 3;
    int rowBase  = blockIdx.x * (AW_NW * NGR * 16);
    int wRowBase = rowBase + w * (NGR * 16);

    int* labh = labels + (size_t)h * N;
    if constexpr (PIN_TAIL) {
        if (rowBase >= pin_begin) {
#pragma unroll
            for (int rg = 0; rg < NGR; ++rg) {
                int r0 = wRowBase + rg * 16 + g_id;
                int r1 = r0 + 8;
                if (q == 0 && r0 < N) labh[r0] = pin_label;
                if (q == 0 && r1 < N) labh[r1] = pin_label;
            }
            return;
        }
    }

    const __half*  Xh     = X        + (size_t)h * N * 32;
    const uint8_t* cbh    = cenB_fp8 + (size_t)h * Cp * 32;
    const float2*  cnsc_h = cnsc     + (size_t)h * Cp;

    uint32_t Af[NGR][4];
    float xsc0[NGR], xsc1[NGR];

    auto quant_row = [&](int gr, uint32_t& out0, uint32_t& out2, float& out_sc) {
        const bool valid = (gr < N);
        float2 a0 = make_float2(0.f, 0.f), a1 = make_float2(0.f, 0.f);
        float2 b0 = make_float2(0.f, 0.f), b1 = make_float2(0.f, 0.f);
        if (valid) {
            const uint2 u0 = *reinterpret_cast<const uint2*>(Xh + (size_t)gr * 32 + q * 4);
            const uint2 u1 = *reinterpret_cast<const uint2*>(Xh + (size_t)gr * 32 + 16 + q * 4);
            a0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
            a1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
            b0 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
            b1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
        }
        float am = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))),
                         fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b1.x), fabsf(b1.y))));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        if (valid) {
            const float sc = fmaxf(am * (1.0f / 448.0f), 1e-6f);
            const float inv = 1.0f / sc;
            out0 = km_cvt_e4m3x4(a0.x * inv, a0.y * inv, a1.x * inv, a1.y * inv);
            out2 = km_cvt_e4m3x4(b0.x * inv, b0.y * inv, b1.x * inv, b1.y * inv);
            out_sc = sc;
        } else {
            out0 = 0u; out2 = 0u; out_sc = 0.0f;
        }
    };

#pragma unroll
    for (int rg = 0; rg < NGR; ++rg) {
        int r0 = wRowBase + rg * 16 + g_id;
        quant_row(r0,     Af[rg][0], Af[rg][2], xsc0[rg]);
        quant_row(r0 + 8, Af[rg][1], Af[rg][3], xsc1[rg]);
    }

    float best[NGR][2];
    int   bidx[NGR][2];
#pragma unroll
    for (int rg = 0; rg < NGR; ++rg) {
        best[rg][0] = INFINITY; best[rg][1] = INFINITY;
        bidx[rg][0] = 0;        bidx[rg][1] = 0;
    }

    for (int cbase = 0; cbase < Cp; cbase += AW_NTILE) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < AW_NTILE / 128; ++u)
            reinterpret_cast<uint4*>(Bs)[u * 256 + tid] =
                reinterpret_cast<const uint4*>(cbh + (size_t)cbase * 32)[u * 256 + tid];
        for (int u = tid; u < AW_NTILE; u += AW_NW * 32)
            Cs[u] = cnsc_h[cbase + u];
        __syncthreads();

UNROLLN(AUNROLL)
        for (int g = 0; g < AW_NTILE / 8; ++g) {
            const uint2  b  = *reinterpret_cast<const uint2*>(Bs + g * 256 + lane * 8);
            const float4 cs = *reinterpret_cast<const float4*>(Cs + g * 8 + q * 2);
            const int col0 = cbase + g * 8 + q * 2;
            const int col1 = col0 + 1;
#pragma unroll
            for (int rg = 0; rg < NGR; ++rg) {
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(Af[rg][0]), "r"(Af[rg][1]), "r"(Af[rg][2]), "r"(Af[rg][3]),
                      "r"(b.x), "r"(b.y));
                const float s0 = xsc0[rg];
                const float s1 = xsc1[rg];
                d0 = fmaf(d0 * cs.y, s0, cs.x);
                d1 = fmaf(d1 * cs.w, s0, cs.z);
                d2 = fmaf(d2 * cs.y, s1, cs.x);
                d3 = fmaf(d3 * cs.w, s1, cs.z);

                float m0 = fminf(d0, d1);
                int   i0 = (d0 <= d1) ? col0 : col1;
                bool  p0 = m0 < best[rg][0];
                bidx[rg][0] = p0 ? i0 : bidx[rg][0];
                best[rg][0] = fminf(best[rg][0], m0);

                float m1 = fminf(d2, d3);
                int   i1 = (d2 <= d3) ? col0 : col1;
                bool  p1 = m1 < best[rg][1];
                bidx[rg][1] = p1 ? i1 : bidx[rg][1];
                best[rg][1] = fminf(best[rg][1], m1);
            }
        }
    }

#pragma unroll
    for (int rg = 0; rg < NGR; ++rg) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            float bv = best[rg][s];
            int   bi = bidx[rg][s];
#pragma unroll
            for (int mask = 1; mask < 4; mask <<= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
                int   oi = __shfl_xor_sync(0xffffffffu, bi, mask);
                if (ov < bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (q == 0) {
                int row = wRowBase + rg * 16 + g_id + s * 8;
                if (row < N) {
                    if constexpr (PIN_TAIL)
                        bi = (row >= pin_begin) ? pin_label : bi;
                    labh[row] = bi;
                }
            }
        }
    }
}

static inline int fp8_assign_mode() {
    // 0 = pure FP16, 1 = Q+K FP8, 2 = K-only FP8
    static int v = -1;
    if (v < 0) {
        const char* env = getenv("T2T_FP8_ASSIGN");
        if (!env || env[0] == '0') v = 0;
        else if (env[0] == '2') v = 2;
        else v = 1;
    }
    return v;
}

// ---------------------------------------------------------------------------
// deterministic per-cluster sums (owner warps, row order)
// ---------------------------------------------------------------------------

#define SW     4      // warps per CTA in hist/scatter kernels

// per-warp-chunk histogram (deterministic: integer counts)
__global__ __launch_bounds__(SW * 32, 1)
void hist_kernel(const int* __restrict__ lab, int* __restrict__ chist,
                 int N, int C, int nChunk, int chunkR)
{
    extern __shared__ int sh[];
    int h = blockIdx.y;
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int chunk = blockIdx.x * SW + w;
    int* hh = sh + w * C;
    for (int i = lane; i < C; i += 32) hh[i] = 0;
    __syncwarp();
    if (chunk < nChunk) {
        const int* labh = lab + (size_t)h * N;
        int r0 = chunk * chunkR;
        int r1 = r0 + chunkR; if (r1 > N) r1 = N;
        for (int r = r0; r < r1; r += 32) {
            int row = r + lane;
            int c = (row < r1) ? labh[row] : -1;
            unsigned peers = __match_any_sync(0xffffffffu, c);
            int leader = __ffs(peers) - 1;
            if (lane == leader && c >= 0) hh[c] += __popc(peers);
        }
        __syncwarp();
        int* out = chist + ((size_t)h * nChunk + chunk) * C;
        for (int i = lane; i < C; i += 32) out[i] = hh[i];
    }
}

__global__ __launch_bounds__(256, 1)
void col_total_kernel(const int* __restrict__ chist, int* __restrict__ counts,
                      int C, int nChunk)
{
    int h = blockIdx.y;
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int* ch = chist + (size_t)h * nChunk * C + c;
    int s = 0;
    for (int k = 0; k < nChunk; ++k) s += ch[(size_t)k * C];
    counts[(size_t)h * C + c] = s;
}

__global__ __launch_bounds__(256, 1)
void prefix_kernel(const int* __restrict__ counts, int* __restrict__ cbase, int C)
{
    extern __shared__ int sm[];
    int h = blockIdx.x, tid = threadIdx.x;
    for (int c = tid; c < C; c += 256) sm[c] = counts[(size_t)h * C + c];
    __syncthreads();
    int* a = sm;
    int* b = sm + C;
    for (int off = 1; off < C; off <<= 1) {
        for (int c = tid; c < C; c += 256) b[c] = (c >= off) ? (a[c] + a[c - off]) : a[c];
        __syncthreads();
        int* t = a; a = b; b = t;
        __syncthreads();
    }
    for (int c = tid; c < C; c += 256)
        cbase[(size_t)h * C + c] = a[c] - counts[(size_t)h * C + c];
}

__global__ __launch_bounds__(32, 4)
void col_offset_kernel(int* __restrict__ chist, const int* __restrict__ cbase,
                       int C, int nChunk)
{
    int h = blockIdx.y;
    int c = blockIdx.x * 32 + threadIdx.x;
    if (c >= C) return;
    int* ch = chist + (size_t)h * nChunk * C + c;
    int r = cbase[(size_t)h * C + c];
    int k = 0;
    for (; k + 3 < nChunk; k += 4) {
        int t0 = ch[(size_t)(k + 0) * C];
        int t1 = ch[(size_t)(k + 1) * C];
        int t2 = ch[(size_t)(k + 2) * C];
        int t3 = ch[(size_t)(k + 3) * C];
        ch[(size_t)(k + 0) * C] = r; r += t0;
        ch[(size_t)(k + 1) * C] = r; r += t1;
        ch[(size_t)(k + 2) * C] = r; r += t2;
        ch[(size_t)(k + 3) * C] = r; r += t3;
    }
    for (; k < nChunk; ++k) {
        int t = ch[(size_t)k * C];
        ch[(size_t)k * C] = r;
        r += t;
    }
}

// deterministic stable scatter (row order within each cluster)
__global__ __launch_bounds__(SW * 32, 1)
void scatter_kernel(const int* __restrict__ lab, const int* __restrict__ choff,
                    int* __restrict__ sorted, int N, int C, int nChunk, int chunkR)
{
    extern __shared__ int sh2[];
    int h = blockIdx.y;
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int chunk = blockIdx.x * SW + w;
    if (chunk >= nChunk) return;
    int* cc = sh2 + w * C;
    const int* off = choff + ((size_t)h * nChunk + chunk) * C;
    for (int i = lane; i < C; i += 32) cc[i] = off[i];
    __syncwarp();
    const int* labh = lab + (size_t)h * N;
    int* sh_out = sorted + (size_t)h * N;
    int r0 = chunk * chunkR;
    int r1 = r0 + chunkR; if (r1 > N) r1 = N;
    for (int r = r0; r < r1; r += 32) {
        int row = r + lane;
        int c = (row < r1) ? labh[row] : -1;
        unsigned peers = __match_any_sync(0xffffffffu, c);
        int leader = __ffs(peers) - 1;
        int rank = __popc(peers & ((1u << lane) - 1u));
        int base = 0;
        if (lane == leader && c >= 0) { base = cc[c]; cc[c] = base + __popc(peers); }
        base = __shfl_sync(0xffffffffu, base, leader);
        if (c >= 0) sh_out[base + rank] = row;
    }
}

template <bool IS_BF16>
__device__ __forceinline__ float2 unpack2_kv(uint32_t u);
template <>
__device__ __forceinline__ float2 unpack2_kv<false>(uint32_t u) {
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
}
template <>
__device__ __forceinline__ float2 unpack2_kv<true>(uint32_t u) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

// per-cluster sums over the sorted row list (registers, fixed order) + optional fused K gather
template <bool DOV, int WPB, bool IS_BF16, bool DOK>
__global__ __launch_bounds__(WPB * 32, 1)
void gather_kernel(const __half* __restrict__ X, const uint16_t* __restrict__ V,
                   const uint16_t* __restrict__ K,
                   const int* __restrict__ sorted, const int* __restrict__ counts,
                   const int* __restrict__ cbase,
                   uint16_t* __restrict__ V_sorted,
                   uint16_t* __restrict__ K_sorted,
                   float* __restrict__ xsum, float* __restrict__ vsum,
                   int N, int C)
{
    int h = blockIdx.y;
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int c = blockIdx.x * WPB + w;
    if (c >= C) return;
    int cnt = counts[(size_t)h * C + c];
    int bs = cbase[(size_t)h * C + c];
    const int* srt = sorted + (size_t)h * N + bs;
    const __half* Xh = X + (size_t)h * N * 32;
    const uint16_t* Vh = DOV ? (V + (size_t)h * N * 128) : (const uint16_t*)nullptr;
    uint16_t* Vsh = DOV ? (V_sorted + (size_t)h * N * 128) : (uint16_t*)nullptr;
    const uint16_t* Kh = DOK ? (K + (size_t)h * N * 128) : (const uint16_t*)nullptr;
    uint16_t* Ksh = DOK ? (K_sorted + (size_t)h * N * 128) : (uint16_t*)nullptr;

    float ax = 0.f;
    float av0 = 0.f, av1 = 0.f, av2 = 0.f, av3 = 0.f;
#pragma unroll 1
    for (int i = 0; i < cnt; i += GUNR) {
        int rw[GUNR]; float xv[GUNR]; uint2 vr[GUNR]; uint2 kr[GUNR];
#pragma unroll
        for (int u = 0; u < GUNR; ++u) rw[u] = (i + u < cnt) ? srt[i + u] : -1;
#pragma unroll
        for (int u = 0; u < GUNR; ++u) {
            int r = (rw[u] >= 0) ? rw[u] : 0;
            xv[u] = (rw[u] >= 0) ? __half2float(Xh[(size_t)r * 32 + lane]) : 0.f;
            uint2 z; z.x = 0u; z.y = 0u;
            if (DOV) {
                vr[u] = (rw[u] >= 0)
                    ? __ldcs(reinterpret_cast<const uint2*>(Vh + (size_t)r * 128 + lane * 4)) : z;
            }
            if (DOK) {
                kr[u] = (rw[u] >= 0)
                    ? __ldcs(reinterpret_cast<const uint2*>(Kh + (size_t)r * 128 + lane * 4)) : z;
            }
        }
#pragma unroll
        for (int u = 0; u < GUNR; ++u) {
            ax += xv[u];
            if (DOV) {
                if (rw[u] >= 0)
                    *reinterpret_cast<uint2*>(
                        Vsh + (size_t)(bs + i + u) * 128 + lane * 4) = vr[u];
                float2 f0 = unpack2_kv<IS_BF16>(vr[u].x);
                float2 f1 = unpack2_kv<IS_BF16>(vr[u].y);
                av0 += f0.x; av1 += f0.y; av2 += f1.x; av3 += f1.y;
            }
            if (DOK && rw[u] >= 0) {
                *reinterpret_cast<uint2*>(
                    Ksh + (size_t)(bs + i + u) * 128 + lane * 4) = kr[u];
            }
        }
    }
    xsum[((size_t)h * C + c) * 32 + lane] = ax;
    if (DOV) {
        float4 o; o.x = av0; o.y = av1; o.z = av2; o.w = av3;
        *reinterpret_cast<float4*>(vsum + ((size_t)h * C + c) * 128 + lane * 4) = o;
    }
}

// Reuse calls already build cluster-sorted V for exact attention and retain
// the matching counts.  Sum that contiguous layout directly instead of
// rereading original-order V through the permutation, rebuilding a sorted
// row list, or invoking the generic centroid-update path.  One warp owns each
// cluster, so every component is accumulated in a fixed row order.
template <int WPB>
__global__ __launch_bounds__(WPB * 32, 1)
void gather_v_kernel(const __half* __restrict__ V_sorted,
                     const int* __restrict__ counts,
                     const int* __restrict__ cbase,
                     float* __restrict__ vsum,
                     int N, int C)
{
    int h = blockIdx.y;
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int c = blockIdx.x * WPB + w;
    if (c >= C) return;
    int cnt = counts[(size_t)h * C + c];
    int bs = cbase[(size_t)h * C + c];
    const __half* Vh = V_sorted + (size_t)h * N * 128;

    float av0 = 0.f, av1 = 0.f, av2 = 0.f, av3 = 0.f;
#pragma unroll 1
    for (int i = 0; i < cnt; i += GUNR) {
        uint2 vr[GUNR];
#pragma unroll
        for (int u = 0; u < GUNR; ++u) {
            uint2 z; z.x = 0u; z.y = 0u;
            vr[u] = (i + u < cnt)
                ? __ldcs(reinterpret_cast<const uint2*>(
                    Vh + (size_t)(bs + i + u) * 128 + lane * 4)) : z;
        }
#pragma unroll
        for (int u = 0; u < GUNR; ++u) {
            float2 f0 = __half22float2(
                *reinterpret_cast<const __half2*>(&vr[u].x));
            float2 f1 = __half22float2(
                *reinterpret_cast<const __half2*>(&vr[u].y));
            av0 += f0.x; av1 += f0.y; av2 += f1.x; av3 += f1.y;
        }
    }
    float4 o; o.x = av0; o.y = av1; o.z = av2; o.w = av3;
    *reinterpret_cast<float4*>(
        vsum + ((size_t)h * C + c) * 128 + lane * 4) = o;
}

// Destination-passing reuse variant.  Each owner warp follows the retained
// stable kperm, writes the exact cluster-major V layout needed by attention,
// and accumulates the same fp32 values in the same sorted-row order as
// gather_v_kernel.  This removes the immediate second read of materialized V.
template <int WPB, bool IS_BF16, bool DOK>
__global__ __launch_bounds__(WPB * 32, 1)
void gather_v_permute_kernel(const uint16_t* __restrict__ V,
                             const uint16_t* __restrict__ K,
                             const int* __restrict__ sorted,
                             const int* __restrict__ counts,
                             const int* __restrict__ cbase,
                             uint16_t* __restrict__ V_sorted,
                             uint16_t* __restrict__ K_sorted,
                             float* __restrict__ vsum,
                             int N, int C)
{
    int h = blockIdx.y;
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int c = blockIdx.x * WPB + w;
    if (c >= C) return;
    int cnt = counts[(size_t)h * C + c];
    int bs = cbase[(size_t)h * C + c];
    const int* srt = sorted + (size_t)h * N + bs;
    const uint16_t* Vh = V + (size_t)h * N * 128;
    uint16_t* Vsh = V_sorted + (size_t)h * N * 128;
    const uint16_t* Kh = DOK ? (K + (size_t)h * N * 128) : (const uint16_t*)nullptr;
    uint16_t* Ksh = DOK ? (K_sorted + (size_t)h * N * 128) : (uint16_t*)nullptr;

    float av0 = 0.f, av1 = 0.f, av2 = 0.f, av3 = 0.f;
#pragma unroll 1
    for (int i = 0; i < cnt; i += GUNR) {
        int rw[GUNR];
        uint2 vr[GUNR];
        uint2 kr[GUNR];
#pragma unroll
        for (int u = 0; u < GUNR; ++u)
            rw[u] = (i + u < cnt) ? srt[i + u] : -1;
#pragma unroll
        for (int u = 0; u < GUNR; ++u) {
            uint2 z; z.x = 0u; z.y = 0u;
            vr[u] = (rw[u] >= 0)
                ? __ldcs(reinterpret_cast<const uint2*>(
                    Vh + (size_t)rw[u] * 128 + lane * 4)) : z;
            if (DOK) {
                kr[u] = (rw[u] >= 0)
                    ? __ldcs(reinterpret_cast<const uint2*>(
                        Kh + (size_t)rw[u] * 128 + lane * 4)) : z;
            }
        }
#pragma unroll
        for (int u = 0; u < GUNR; ++u) {
            if (rw[u] >= 0) {
                *reinterpret_cast<uint2*>(
                    Vsh + (size_t)(bs + i + u) * 128 + lane * 4) = vr[u];
                if (DOK) {
                    *reinterpret_cast<uint2*>(
                        Ksh + (size_t)(bs + i + u) * 128 + lane * 4) = kr[u];
                }
            }
            float2 f0 = unpack2_kv<IS_BF16>(vr[u].x);
            float2 f1 = unpack2_kv<IS_BF16>(vr[u].y);
            av0 += f0.x; av1 += f0.y; av2 += f1.x; av3 += f1.y;
        }
    }
    float4 o; o.x = av0; o.y = av1; o.z = av2; o.w = av3;
    *reinterpret_cast<float4*>(
        vsum + ((size_t)h * C + c) * 128 + lane * 4) = o;
}


#define GCHUNK 64
#define GCHUNK_SHIFT 6
#define GWPB 4

__device__ __forceinline__ uint32_t pack_bf16x2_kmm(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ uint32_t pack_f16x2_kmm(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// Chunk-balanced deterministic gather (refresh): every warp processes exactly
// GCHUNK=64 consecutive sorted rows regardless of cluster skew or pin_tail!
template <bool DOV, int WPB_, bool IS_BF16, bool DOK, bool SUMV_BF16 = false, bool VOUT_FP16 = false>
__global__ __launch_bounds__(WPB_ * 32, 4)
void gather_chunked_kernel(const __half* __restrict__ X, const uint16_t* __restrict__ V,
                           const uint16_t* __restrict__ K,
                           const int* __restrict__ sorted, const int* __restrict__ counts,
                           const int* __restrict__ cbase,
                           uint16_t* __restrict__ V_sorted,
                           uint16_t* __restrict__ K_sorted,
                           float* __restrict__ xsum, float* __restrict__ vsum,
                           uint16_t* __restrict__ sumv_bf16,
                           float* __restrict__ part_x_head, float* __restrict__ part_x_tail,
                           float* __restrict__ part_v_head, float* __restrict__ part_v_tail,
                           int N, int C, int nG)
{
    const int h = blockIdx.y;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int b = blockIdx.x * WPB_ + w;
    if (b >= nG) return;

    const int pos0 = b << GCHUNK_SHIFT;
    const int pos_end = (pos0 + GCHUNK < N) ? (pos0 + GCHUNK) : N;
    const int* counts_h = counts + (size_t)h * C;
    const int* cbase_h = cbase + (size_t)h * C;
    const int* srt_h = sorted + (size_t)h * N;
    const __half* Xh = X + (size_t)h * N * 32;
    const uint16_t* Vh = DOV ? (V + (size_t)h * N * 128) : (const uint16_t*)nullptr;
    uint16_t* Vsh = DOV ? (V_sorted + (size_t)h * N * 128) : (uint16_t*)nullptr;
    const uint16_t* Kh = DOK ? (K + (size_t)h * N * 128) : (const uint16_t*)nullptr;
    uint16_t* Ksh = DOK ? (K_sorted + (size_t)h * N * 128) : (uint16_t*)nullptr;

    // 11-step binary search on monotonic cbase[c]+counts[c] to locate cluster covering pos0
    int lo = 0, hi = C - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cbase_h[mid] + counts_h[mid] <= pos0) lo = mid + 1;
        else hi = mid;
    }
    int c = lo;
    int cur_pos = pos0;

    while (cur_pos < pos_end) {
        while (c < C && counts_h[c] == 0) ++c;
        if (c >= C) break;
        const int c_start = cbase_h[c];
        const int c_end = c_start + counts_h[c];
        const int seg_end = (c_end < pos_end) ? c_end : pos_end;

        float ax = 0.f;
        float av0 = 0.f, av1 = 0.f, av2 = 0.f, av3 = 0.f;
#pragma unroll 1
        for (int p = cur_pos; p < seg_end; p += 4) {
            int rw[4]; float xv[4]; uint2 vr[4]; uint2 kr[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) rw[u] = (p + u < seg_end) ? srt_h[p + u] : -1;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint2 z; z.x = 0u; z.y = 0u;
                xv[u] = (rw[u] >= 0) ? __half2float(Xh[(size_t)rw[u] * 32 + lane]) : 0.f;
                if (DOV) {
                    vr[u] = (rw[u] >= 0)
                        ? __ldcs(reinterpret_cast<const uint2*>(Vh + (size_t)rw[u] * 128 + lane * 4)) : z;
                }
                if (DOK) {
                    kr[u] = (rw[u] >= 0)
                        ? __ldcs(reinterpret_cast<const uint2*>(Kh + (size_t)rw[u] * 128 + lane * 4)) : z;
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                ax += xv[u];
                if (rw[u] >= 0) {
                    if (DOV) {
                        float2 f0 = unpack2_kv<IS_BF16>(vr[u].x);
                        float2 f1 = unpack2_kv<IS_BF16>(vr[u].y);
                        if constexpr (IS_BF16 && VOUT_FP16) {
                            *reinterpret_cast<uint2*>(Vsh + (size_t)(p + u) * 128 + lane * 4) =
                                make_uint2(pack_f16x2_kmm(f0.x, f0.y), pack_f16x2_kmm(f1.x, f1.y));
                        } else {
                            *reinterpret_cast<uint2*>(Vsh + (size_t)(p + u) * 128 + lane * 4) = vr[u];
                        }
                        av0 += f0.x; av1 += f0.y; av2 += f1.x; av3 += f1.y;
                    }
                    if (DOK) {
                        *reinterpret_cast<uint2*>(Ksh + (size_t)(p + u) * 128 + lane * 4) = kr[u];
                    }
                }
            }
        }
        const bool starts_in = (c_start >= pos0);
        const bool ends_in = (c_end <= pos_end);
        float4 vo; vo.x = av0; vo.y = av1; vo.z = av2; vo.w = av3;
        if (starts_in && ends_in) {
            xsum[((size_t)h * C + c) * 32 + lane] = ax;
            if (DOV) {
                if constexpr (SUMV_BF16) {
                    *reinterpret_cast<uint2*>(sumv_bf16 + ((size_t)h * C + c) * 128 + lane * 4) =
                        make_uint2(pack_bf16x2_kmm(av0, av1), pack_bf16x2_kmm(av2, av3));
                } else {
                    *reinterpret_cast<float4*>(vsum + ((size_t)h * C + c) * 128 + lane * 4) = vo;
                }
            }
        } else if (!starts_in) {
            part_x_head[((size_t)h * nG + b) * 32 + lane] = ax;
            if (DOV)
                *reinterpret_cast<float4*>(part_v_head + ((size_t)h * nG + b) * 128 + lane * 4) = vo;
        } else {
            part_x_tail[((size_t)h * nG + b) * 32 + lane] = ax;
            if (DOV)
                *reinterpret_cast<float4*>(part_v_tail + ((size_t)h * nG + b) * 128 + lane * 4) = vo;
        }
        cur_pos = seg_end;
        if (seg_end == c_end) ++c;
    }
}

// Chunk-balanced deterministic gather+permute (reuse): eliminates 1-warp-per-cluster straggler!
template <int WPB_, bool IS_BF16, bool DOK, bool SUMV_BF16 = false, bool VOUT_FP16 = false>
__global__ __launch_bounds__(WPB_ * 32, 4)
void gather_v_permute_chunked_kernel(const uint16_t* __restrict__ V,
                                     const uint16_t* __restrict__ K,
                                     const int* __restrict__ sorted,
                                     const int* __restrict__ counts,
                                     const int* __restrict__ cbase,
                                     uint16_t* __restrict__ V_sorted,
                                     uint16_t* __restrict__ K_sorted,
                                     float* __restrict__ vsum,
                                     uint16_t* __restrict__ sumv_bf16,
                                     float* __restrict__ part_v_head,
                                     float* __restrict__ part_v_tail,
                                     int N, int C, int nG)
{
    const int h = blockIdx.y;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int b = blockIdx.x * WPB_ + w;
    if (b >= nG) return;

    const int pos0 = b << GCHUNK_SHIFT;
    const int pos_end = (pos0 + GCHUNK < N) ? (pos0 + GCHUNK) : N;
    const int* counts_h = counts + (size_t)h * C;
    const int* cbase_h = cbase + (size_t)h * C;
    const int* srt_h = sorted + (size_t)h * N;
    const uint16_t* Vh = V + (size_t)h * N * 128;
    uint16_t* Vsh = V_sorted + (size_t)h * N * 128;
    const uint16_t* Kh = DOK ? (K + (size_t)h * N * 128) : (const uint16_t*)nullptr;
    uint16_t* Ksh = DOK ? (K_sorted + (size_t)h * N * 128) : (uint16_t*)nullptr;

    int lo = 0, hi = C - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cbase_h[mid] + counts_h[mid] <= pos0) lo = mid + 1;
        else hi = mid;
    }
    int c = lo;
    int cur_pos = pos0;

    while (cur_pos < pos_end) {
        while (c < C && counts_h[c] == 0) ++c;
        if (c >= C) break;
        const int c_start = cbase_h[c];
        const int c_end = c_start + counts_h[c];
        const int seg_end = (c_end < pos_end) ? c_end : pos_end;

        float av0 = 0.f, av1 = 0.f, av2 = 0.f, av3 = 0.f;
#pragma unroll 1
        for (int p = cur_pos; p < seg_end; p += 4) {
            int rw[4]; uint2 vr[4]; uint2 kr[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) rw[u] = (p + u < seg_end) ? srt_h[p + u] : -1;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint2 z; z.x = 0u; z.y = 0u;
                vr[u] = (rw[u] >= 0)
                    ? __ldcs(reinterpret_cast<const uint2*>(Vh + (size_t)rw[u] * 128 + lane * 4)) : z;
                if (DOK) {
                    kr[u] = (rw[u] >= 0)
                        ? __ldcs(reinterpret_cast<const uint2*>(Kh + (size_t)rw[u] * 128 + lane * 4)) : z;
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (rw[u] >= 0) {
                    float2 f0 = unpack2_kv<IS_BF16>(vr[u].x);
                    float2 f1 = unpack2_kv<IS_BF16>(vr[u].y);
                    if constexpr (IS_BF16 && VOUT_FP16) {
                        *reinterpret_cast<uint2*>(Vsh + (size_t)(p + u) * 128 + lane * 4) =
                            make_uint2(pack_f16x2_kmm(f0.x, f0.y), pack_f16x2_kmm(f1.x, f1.y));
                    } else {
                        *reinterpret_cast<uint2*>(Vsh + (size_t)(p + u) * 128 + lane * 4) = vr[u];
                    }
                    if (DOK) {
                        *reinterpret_cast<uint2*>(Ksh + (size_t)(p + u) * 128 + lane * 4) = kr[u];
                    }
                    av0 += f0.x; av1 += f0.y; av2 += f1.x; av3 += f1.y;
                }
            }
        }
        const bool starts_in = (c_start >= pos0);
        const bool ends_in = (c_end <= pos_end);
        float4 vo; vo.x = av0; vo.y = av1; vo.z = av2; vo.w = av3;
        if (starts_in && ends_in) {
            if constexpr (SUMV_BF16) {
                *reinterpret_cast<uint2*>(sumv_bf16 + ((size_t)h * C + c) * 128 + lane * 4) =
                    make_uint2(pack_bf16x2_kmm(av0, av1), pack_bf16x2_kmm(av2, av3));
            } else {
                *reinterpret_cast<float4*>(vsum + ((size_t)h * C + c) * 128 + lane * 4) = vo;
            }
        } else if (!starts_in) {
            *reinterpret_cast<float4*>(part_v_head + ((size_t)h * nG + b) * 128 + lane * 4) = vo;
        } else {
            *reinterpret_cast<float4*>(part_v_tail + ((size_t)h * nG + b) * 128 + lane * 4) = vo;
        }
        cur_pos = seg_end;
        if (seg_end == c_end) ++c;
    }
}

// Deterministic left-to-right chunk finalize for boundary-crossing & empty clusters (~2-5 us)
template <bool DOX, bool DOV, bool SUMV_BF16 = false>
__global__ __launch_bounds__(128, 4)
void gather_finalize_chunked_kernel(const int* __restrict__ counts,
                                    const int* __restrict__ cbase,
                                    const float* __restrict__ part_x_head,
                                    const float* __restrict__ part_x_tail,
                                    const float* __restrict__ part_v_head,
                                    const float* __restrict__ part_v_tail,
                                    float* __restrict__ xsum,
                                    float* __restrict__ vsum,
                                    uint16_t* __restrict__ sumv_bf16,
                                    float* __restrict__ lam_s,
                                    int C, int nG)
{
    const int h = blockIdx.y;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if constexpr (SUMV_BF16) {
        if (blockIdx.x == 0 && tid == 0) lam_s[h] = 1.0f;
    }
    const int c = blockIdx.x * 4 + w;
    if (c >= C) return;

    const int cnt = counts[(size_t)h * C + c];
    if (cnt == 0) {
        if (DOX) xsum[((size_t)h * C + c) * 32 + lane] = 0.f;
        if (DOV) {
            if constexpr (SUMV_BF16) {
                *reinterpret_cast<uint2*>(sumv_bf16 + ((size_t)h * C + c) * 128 + lane * 4) = make_uint2(0u, 0u);
            } else {
                float4 z; z.x = 0.f; z.y = 0.f; z.z = 0.f; z.w = 0.f;
                *reinterpret_cast<float4*>(vsum + ((size_t)h * C + c) * 128 + lane * 4) = z;
            }
        }
        return;
    }
    const int bs = cbase[(size_t)h * C + c];
    const int b0 = bs >> GCHUNK_SHIFT;
    const int b1 = (bs + cnt - 1) >> GCHUNK_SHIFT;
    if (b0 == b1) return;  // already written directly by chunk b0!

    if (DOX) {
        float ax = part_x_tail[((size_t)h * nG + b0) * 32 + lane];
        for (int b = b0 + 1; b <= b1; ++b)
            ax += part_x_head[((size_t)h * nG + b) * 32 + lane];
        xsum[((size_t)h * C + c) * 32 + lane] = ax;
    }
    if (DOV) {
        float4 acc = *reinterpret_cast<const float4*>(part_v_tail + ((size_t)h * nG + b0) * 128 + lane * 4);
        for (int b = b0 + 1; b <= b1; ++b) {
            float4 p = *reinterpret_cast<const float4*>(part_v_head + ((size_t)h * nG + b) * 128 + lane * 4);
            acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
        }
        if constexpr (SUMV_BF16) {
            *reinterpret_cast<uint2*>(sumv_bf16 + ((size_t)h * C + c) * 128 + lane * 4) =
                make_uint2(pack_bf16x2_kmm(acc.x, acc.y), pack_bf16x2_kmm(acc.z, acc.w));
        } else {
            *reinterpret_cast<float4*>(vsum + ((size_t)h * C + c) * 128 + lane * 4) = acc;
        }
    }
}

__device__ __forceinline__ uint32_t cvt_e4m3x4_kmm(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

// Fast coalesced per-(head, channel) absmax over V [H, N, 128] (deterministic IEEE-754 atomicMax)
template <bool IS_BF16>
__global__ void v_channel_amax_kernel(const uint16_t* __restrict__ V,
                                      unsigned int* __restrict__ v_amax_u32,
                                      int N)
{
    int h = blockIdx.y;
    int tid = threadIdx.x;  // 0..31 -> 4 channels per thread (total 128 channels per 32-thread warp!)
    // Actually 128 threads/block = 4 warps, each warp handles 1/4 of the chunk's rows across all 128 channels
    int w = tid >> 5, lane = tid & 31;
    int chunk = blockIdx.x;
    int r0 = (chunk * 4 + w) * 512;
    int r1 = r0 + 512;
    if (r1 > N) r1 = N;
    const uint16_t* Vh = V + (size_t)h * N * 128;
    float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
    for (int r = r0; r < r1; ++r) {
        uint2 vr = __ldcs(reinterpret_cast<const uint2*>(Vh + (size_t)r * 128 + lane * 4));
        float2 f0 = unpack2_kv<IS_BF16>(vr.x);
        float2 f1 = unpack2_kv<IS_BF16>(vr.y);
        m0 = fmaxf(m0, fabsf(f0.x));
        m1 = fmaxf(m1, fabsf(f0.y));
        m2 = fmaxf(m2, fabsf(f1.x));
        m3 = fmaxf(m3, fabsf(f1.y));
    }
    __shared__ float sm[4][128];
    sm[w][lane * 4 + 0] = m0;
    sm[w][lane * 4 + 1] = m1;
    sm[w][lane * 4 + 2] = m2;
    sm[w][lane * 4 + 3] = m3;
    __syncthreads();
    float mx = fmaxf(fmaxf(sm[0][tid], sm[1][tid]), fmaxf(sm[2][tid], sm[3][tid]));
    atomicMax(v_amax_u32 + (size_t)h * 128 + tid, __float_as_uint(mx));
}

// Multi-block parallel per-channel absmax + FP8 quant of vsum [H, CK, 128]
// Grid: (16, H), Block: 128 threads -> 96 CTAs across 188 SMs (~10 us instead of 83 us!)
__global__ void vsum_amax_ch_kernel(const float* __restrict__ vsum,
                                    unsigned int* __restrict__ sumv_amax_u32,
                                    int CK)
{
    int h = blockIdx.y;
    int blk = blockIdx.x;
    int d = threadIdx.x;
    int c0 = blk * 128;
    int c1 = c0 + 128;
    if (c1 > CK) c1 = CK;
    const float* vh = vsum + (size_t)h * CK * 128;
    float mx = 0.f;
    for (int c = c0; c < c1; ++c)
        mx = fmaxf(mx, fabsf(vh[(size_t)c * 128 + d]));
    atomicMax(sumv_amax_u32 + (size_t)h * 128 + d, __float_as_uint(mx));
}

__global__ void vsum_quant_fp8_kernel(const float* __restrict__ vsum,
                                      uint8_t* __restrict__ sumv_fp8,
                                      float* __restrict__ sumv_scale_ch,
                                      int CK)
{
    int h = blockIdx.y;
    int blk = blockIdx.x;
    int d = threadIdx.x;
    float am = sumv_scale_ch[(size_t)h * 128 + d];
    float sc = fmaxf(am * (1.0f / 448.0f), 1e-6f);
    float inv = 1.0f / sc;
    int c0 = blk * 128;
    int c1 = c0 + 128;
    if (c1 > CK) c1 = CK;
    const float* vh = vsum + (size_t)h * CK * 128;
    uint8_t* oh = sumv_fp8 + (size_t)h * CK * 128;
    for (int c = c0; c < c1; ++c) {
        float v = vh[(size_t)c * 128 + d] * inv;
        uint16_t packed;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(0.f), "f"(v));
        oh[(size_t)c * 128 + d] = (uint8_t)(packed & 0xffu);
    }
    if (blk == 0) sumv_scale_ch[(size_t)h * 128 + d] = sc;
}

// Refresh fused gather: per-channel V FP8 (zero warp shuffles on V!) + per-token K FP8 + exact FP32 xsum & vsum
template <int WPB, bool IS_BF16>
__global__ __launch_bounds__(WPB * 32, 1)
void gather_fp8_kernel(const __half* __restrict__ X,
                       const uint16_t* __restrict__ V,
                       const uint16_t* __restrict__ K,
                       const int* __restrict__ sorted,
                       const int* __restrict__ counts,
                       const int* __restrict__ cbase,
                       uint8_t* __restrict__ V_fp8,
                       const float* __restrict__ v_amax_ch,
                       uint8_t* __restrict__ K_fp8,
                       float* __restrict__ k_scale,
                       float* __restrict__ xsum,
                       float* __restrict__ vsum,
                       int N, int C)
{
    int h = blockIdx.y;
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int c = blockIdx.x * WPB + w;
    if (c >= C) return;
    int cnt = counts[(size_t)h * C + c];
    int bs = cbase[(size_t)h * C + c];
    const int* srt = sorted + (size_t)h * N + bs;
    const __half* Xh = X + (size_t)h * N * 32;
    const uint16_t* Vh = V + (size_t)h * N * 128;
    const uint16_t* Kh = K + (size_t)h * N * 128;
    uint8_t* Vsh = V_fp8 + (size_t)h * N * 128;
    uint8_t* Ksh = K_fp8 + (size_t)h * N * 128;
    float* ksc = k_scale + (size_t)h * N;

    // Load 4 per-channel inverse scales for V ONCE into registers (zero shuffles per row!)
    const float4 vam4 = *reinterpret_cast<const float4*>(v_amax_ch + (size_t)h * 128 + lane * 4);
    const float iv0 = 448.0f / fmaxf(vam4.x, 448.0f * 1e-6f);
    const float iv1 = 448.0f / fmaxf(vam4.y, 448.0f * 1e-6f);
    const float iv2 = 448.0f / fmaxf(vam4.z, 448.0f * 1e-6f);
    const float iv3 = 448.0f / fmaxf(vam4.w, 448.0f * 1e-6f);

    float ax = 0.f;
    float av0 = 0.f, av1 = 0.f, av2 = 0.f, av3 = 0.f;
#pragma unroll 1
    for (int i = 0; i < cnt; i += 4) {
        int rw[4]; float xv[4]; uint2 vr[4]; uint2 kr[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) rw[u] = (i + u < cnt) ? srt[i + u] : -1;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r = rw[u];
            uint2 z = make_uint2(0u, 0u);
            xv[u] = (r >= 0) ? __half2float(Xh[(size_t)r * 32 + lane]) : 0.f;
            vr[u] = (r >= 0) ? __ldcs(reinterpret_cast<const uint2*>(Vh + (size_t)r * 128 + lane * 4)) : z;
            kr[u] = (r >= 0) ? __ldcs(reinterpret_cast<const uint2*>(Kh + (size_t)r * 128 + lane * 4)) : z;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            ax += xv[u];
            if (rw[u] >= 0) {
                float2 vf0 = unpack2_kv<IS_BF16>(vr[u].x);
                float2 vf1 = unpack2_kv<IS_BF16>(vr[u].y);
                av0 += vf0.x; av1 += vf0.y; av2 += vf1.x; av3 += vf1.y;
                uint32_t vp4 = cvt_e4m3x4_kmm(vf0.x * iv0, vf0.y * iv1, vf1.x * iv2, vf1.y * iv3);
                *reinterpret_cast<uint32_t*>(Vsh + (size_t)(bs + i + u) * 128 + lane * 4) = vp4;

                float2 kf0 = unpack2_kv<IS_BF16>(kr[u].x);
                float2 kf1 = unpack2_kv<IS_BF16>(kr[u].y);
                float kam = fmaxf(fmaxf(fabsf(kf0.x), fabsf(kf0.y)), fmaxf(fabsf(kf1.x), fabsf(kf1.y)));
                kam = warp_max_f32(kam);
                float ks = fmaxf(kam * (1.0f / 448.0f), 1e-6f);
                float inv_ks = 1.0f / ks;
                uint32_t kp4 = cvt_e4m3x4_kmm(kf0.x * inv_ks, kf0.y * inv_ks, kf1.x * inv_ks, kf1.y * inv_ks);
                *reinterpret_cast<uint32_t*>(Ksh + (size_t)(bs + i + u) * 128 + lane * 4) = kp4;
                if (lane == 0) ksc[bs + i + u] = ks;
            }
        }
    }
    xsum[((size_t)h * C + c) * 32 + lane] = ax;
    float4 o; o.x = av0; o.y = av1; o.z = av2; o.w = av3;
    *reinterpret_cast<float4*>(vsum + ((size_t)h * C + c) * 128 + lane * 4) = o;
}

// Reuse fused gather: per-channel V FP8 (zero shuffles!) + per-token K FP8 + exact FP32 vsum
template <int WPB, bool IS_BF16>
__global__ __launch_bounds__(WPB * 32, 1)
void gather_kv_permute_fp8_kernel(const uint16_t* __restrict__ V,
                                  const uint16_t* __restrict__ K,
                                  const int* __restrict__ sorted,
                                  const int* __restrict__ counts,
                                  const int* __restrict__ cbase,
                                  uint8_t* __restrict__ V_fp8,
                                  const float* __restrict__ v_amax_ch,
                                  uint8_t* __restrict__ K_fp8,
                                  float* __restrict__ k_scale,
                                  float* __restrict__ vsum,
                                  int N, int C)
{
    int h = blockIdx.y;
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int c = blockIdx.x * WPB + w;
    if (c >= C) return;
    int cnt = counts[(size_t)h * C + c];
    int bs = cbase[(size_t)h * C + c];
    const int* srt = sorted + (size_t)h * N + bs;
    const uint16_t* Vh = V + (size_t)h * N * 128;
    const uint16_t* Kh = K + (size_t)h * N * 128;
    uint8_t* Vsh = V_fp8 + (size_t)h * N * 128;
    uint8_t* Ksh = K_fp8 + (size_t)h * N * 128;
    float* ksc = k_scale + (size_t)h * N;

    const float4 vam4 = *reinterpret_cast<const float4*>(v_amax_ch + (size_t)h * 128 + lane * 4);
    const float iv0 = 448.0f / fmaxf(vam4.x, 448.0f * 1e-6f);
    const float iv1 = 448.0f / fmaxf(vam4.y, 448.0f * 1e-6f);
    const float iv2 = 448.0f / fmaxf(vam4.z, 448.0f * 1e-6f);
    const float iv3 = 448.0f / fmaxf(vam4.w, 448.0f * 1e-6f);

    float av0 = 0.f, av1 = 0.f, av2 = 0.f, av3 = 0.f;
#pragma unroll 1
    for (int i = 0; i < cnt; i += 4) {
        int rw[4]; uint2 vr[4]; uint2 kr[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) rw[u] = (i + u < cnt) ? srt[i + u] : -1;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r = rw[u];
            uint2 z = make_uint2(0u, 0u);
            vr[u] = (r >= 0) ? __ldcs(reinterpret_cast<const uint2*>(Vh + (size_t)r * 128 + lane * 4)) : z;
            kr[u] = (r >= 0) ? __ldcs(reinterpret_cast<const uint2*>(Kh + (size_t)r * 128 + lane * 4)) : z;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (rw[u] >= 0) {
                float2 vf0 = unpack2_kv<IS_BF16>(vr[u].x);
                float2 vf1 = unpack2_kv<IS_BF16>(vr[u].y);
                av0 += vf0.x; av1 += vf0.y; av2 += vf1.x; av3 += vf1.y;
                uint32_t vp4 = cvt_e4m3x4_kmm(vf0.x * iv0, vf0.y * iv1, vf1.x * iv2, vf1.y * iv3);
                *reinterpret_cast<uint32_t*>(Vsh + (size_t)(bs + i + u) * 128 + lane * 4) = vp4;

                float2 kf0 = unpack2_kv<IS_BF16>(kr[u].x);
                float2 kf1 = unpack2_kv<IS_BF16>(kr[u].y);
                float kam = fmaxf(fmaxf(fabsf(kf0.x), fabsf(kf0.y)), fmaxf(fabsf(kf1.x), fabsf(kf1.y)));
                kam = warp_max_f32(kam);
                float ks = fmaxf(kam * (1.0f / 448.0f), 1e-6f);
                float inv_ks = 1.0f / ks;
                uint32_t kp4 = cvt_e4m3x4_kmm(kf0.x * inv_ks, kf0.y * inv_ks, kf1.x * inv_ks, kf1.y * inv_ks);
                *reinterpret_cast<uint32_t*>(Ksh + (size_t)(bs + i + u) * 128 + lane * 4) = kp4;
                if (lane == 0) ksc[bs + i + u] = ks;
            }
        }
    }
    float4 o; o.x = av0; o.y = av1; o.z = av2; o.w = av3;
    *reinterpret_cast<float4*>(vsum + ((size_t)h * C + c) * 128 + lane * 4) = o;
}

// ---------------------------------------------------------------------------
// Q-side cluster sums: deterministic shared-memory integer fixed-point
// (integer atomics are order independent -> bitwise reproducible)
// ---------------------------------------------------------------------------
#define QSCALE 32768.0f

__global__ __launch_bounds__(256, 1)
void qsum_kernel(const __half* __restrict__ X, const int* __restrict__ lab,
                 int* __restrict__ part, int* __restrict__ cpart,
                 int N, int C, int rpt, int c_start, int c_len)
{
    extern __shared__ int acc[];          // c_len * 33 ints (stride 33 to spread banks)
    int* cnt = acc + (size_t)c_len * 33;
    int h = blockIdx.y, t = blockIdx.x;
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    for (int i = tid; i < c_len * 33; i += 256) acc[i] = 0;
    for (int i = tid; i < c_len; i += 256) cnt[i] = 0;
    __syncthreads();

    const __half* Xh = X + (size_t)h * N * 32;
    const int* labh = lab + (size_t)h * N;
    int r0 = t * rpt;
    int r1 = r0 + rpt; if (r1 > N) r1 = N;

    int sub = lane >> 2;          // row within the 8-row group
    int dc  = (lane & 3) * 8;     // first of 8 dims

    // each warp consumes 32 rows per outer step (4 vector loads of 8 rows)
    for (int base = r0 + w * 32; base < r1; base += 8 * 32) {
        int lb = (base + lane < r1) ? labh[base + lane] : -1;
        uint4 xv[4];
        int cc[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int row = base + u * 8 + sub;
            cc[u] = __shfl_sync(0xffffffffu, lb, u * 8 + sub);
            uint4 z; z.x = z.y = z.z = z.w = 0u;
            xv[u] = (row < r1) ? *reinterpret_cast<const uint4*>(Xh + (size_t)row * 32 + dc) : z;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int c = cc[u] - c_start;
            if (c >= 0 && c < c_len) {
                const __half* hp = reinterpret_cast<const __half*>(&xv[u]);
                int* ap = acc + c * 33 + dc;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    atomicAdd(ap + j, __float2int_rn(__half2float(hp[j]) * QSCALE));
                if ((lane & 3) == 0) atomicAdd(&cnt[c], 1);
            }
        }
    }
    __syncthreads();
    size_t bo = ((size_t)h * gridDim.x + t) * (size_t)C + (size_t)c_start;
    for (int i = tid; i < c_len * 32; i += 256)
        part[bo * 32 + i] = acc[(i >> 5) * 33 + (i & 31)];
    for (int i = tid; i < c_len; i += 256) cpart[bo + i] = cnt[i];
}

__global__ __launch_bounds__(256, 1)
void qreduce_kernel(const int* __restrict__ part, const int* __restrict__ cpart,
                    const __half* __restrict__ oldc, __half* __restrict__ out,
                    int* __restrict__ counts, int C, int nTile, int H)
{
    int h = blockIdx.y;
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= C * 32) return;
    int c = idx >> 5;
    long long s = 0;
    int n = 0;
    for (int t = 0; t < nTile; ++t) {
        size_t bo = ((size_t)h * nTile + t) * (size_t)C;
        s += (long long)part[bo * 32 + idx];
        n += cpart[bo + c];
    }
    if (counts && (idx & 31) == 0)
        counts[(size_t)h * C + c] = n;
    size_t o = (size_t)h * C * 32 + idx;
    out[o] = n ? __float2half((float)s / (QSCALE * (float)n)) : oldc[o];
}

// ---------------------------------------------------------------------------
// finalize means
// ---------------------------------------------------------------------------
__global__ void fin_mean_h_kernel(const float* __restrict__ part,
                                  const int* __restrict__ cntp,
                                  const __half* __restrict__ oldc,
                                  __half* __restrict__ out, int C)
{
    int h = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * 32) return;
    int c = idx >> 5;
    size_t o = (size_t)h * C * 32 + idx;
    int n = cntp[(size_t)h * C + c];
    out[o] = n ? __float2half(part[o] / (float)n) : oldc[o];
}

__global__ void fin_mean_f_kernel(const float* __restrict__ part,
                                  const int* __restrict__ cntp,
                                  const __half* __restrict__ oldc,
                                  float* __restrict__ out, int C)
{
    int h = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * 32) return;
    int c = idx >> 5;
    size_t o = (size_t)h * C * 32 + idx;
    int n = cntp[(size_t)h * C + c];
    out[o] = n ? (part[o] / (float)n) : __half2float(oldc[o]);
}

__global__ void vred_kernel(const float* __restrict__ vsum,
                            float* __restrict__ bmax, int C)
{
    __shared__ float red[8];
    const int h = blockIdx.y;
    const size_t CE4 = (size_t)C * 32;  // C * 128 / 4
    const size_t start4 = (size_t)blockIdx.x * (VEPB / 4);
    size_t stop4 = start4 + (VEPB / 4);
    if (stop4 > CE4) stop4 = CE4;
    const float4* __restrict__ vp = reinterpret_cast<const float4*>(vsum + (size_t)h * CE4 * 4);
    float mx = 0.f;
    for (size_t i = start4 + threadIdx.x; i < stop4; i += 256) {
        const float4 v = vp[i];
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    mx = warp_max_f32(mx);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 8) {
        float w = red[threadIdx.x];
        w = fmaxf(w, __shfl_xor_sync(0xffu, w, 4));
        w = fmaxf(w, __shfl_xor_sync(0xffu, w, 2));
        w = fmaxf(w, __shfl_xor_sync(0xffu, w, 1));
        if (threadIdx.x == 0) bmax[(size_t)h * gridDim.x + blockIdx.x] = w;
    }
}

__global__ void vscale_kernel(const float* __restrict__ vsum,
                              const float* __restrict__ bmax,
                              __half* __restrict__ sumv,
                              float* __restrict__ lam_s,
                              int C, int nb)
{
    __shared__ float red[8];
    const int h = blockIdx.y;
    float mx = 0.f;
    for (int i = threadIdx.x; i < nb; i += 256) mx = fmaxf(mx, bmax[(size_t)h * nb + i]);
    mx = warp_max_f32(mx);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 8) {
        float w = red[threadIdx.x];
        w = fmaxf(w, __shfl_xor_sync(0xffu, w, 4));
        w = fmaxf(w, __shfl_xor_sync(0xffu, w, 2));
        w = fmaxf(w, __shfl_xor_sync(0xffu, w, 1));
        if (threadIdx.x == 0) red[0] = w;
    }
    __syncthreads();
    const float lam = fmaxf(1.0f, red[0] / 32768.0f);
    if (blockIdx.x == 0 && threadIdx.x == 0) lam_s[h] = lam;
    const size_t CE4 = (size_t)C * 32;
    const float inv = 1.0f / lam;
    const float4* __restrict__ vp = reinterpret_cast<const float4*>(vsum + (size_t)h * CE4 * 4);
    uint2* __restrict__ sp = reinterpret_cast<uint2*>(sumv + (size_t)h * CE4 * 4);
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < CE4;
         i += (size_t)gridDim.x * 256) {
        const float4 v = vp[i];
        uint32_t h01, h23;
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h01) : "f"(v.y * inv), "f"(v.x * inv));
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h23) : "f"(v.w * inv), "f"(v.z * inv));
        sp[i] = make_uint2(h01, h23);
    }
}

// ---------------------------------------------------------------------------
// workspace layout
// ---------------------------------------------------------------------------
struct WS {
    __half* cenBq; float* cnormq;
    __half* cenBk; float* cnormk;
    int* qlab1;  __half* cq1;
    int* qpart; int* qcpart;
    float* ksum; int* kcbase; int* kchist;
    float* vsumb; float* bmax;
    float* part_x_head; float* part_x_tail;
    float* part_v_head; float* part_v_tail;
    size_t total;
    int CQp, CKp, nbv, nChunk, chunkR, rpt, nTile, nG;
};

static WS ws_layout(int H, int N, int CQ, int CK, char* base) {
    WS w;
    w.CQp = rup(CQ, AW_NTILE);
    w.CKp = rup(CK, AW_NTILE);
    w.nbv = cdiv(CK * 128, VEPB);
    w.nG  = cdiv(N, GCHUNK);
    {
        long long target = CHTARGET / (H > 0 ? H : 1); if (target < 1) target = 1;
        int cr = (int)((N + target - 1) / target);
        cr = (cr + 31) & ~31;
        if (cr < 128) cr = 128;
        if (cr > 2048) cr = 2048;
        w.chunkR = cr;
    }
    w.nChunk = cdiv(N, w.chunkR);
    {
        int per = 400 / (H > 0 ? H : 1); if (per < 1) per = 1;
        int r = cdiv(N, per);
        if (r > 4096) r = 4096;
        if (r < 256) r = 256;
        w.rpt = r;
        w.nTile = cdiv(N, r);
    }
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> char* {
        char* p = base ? (base + off) : nullptr;
        off += (bytes + 255) & ~(size_t)255;
        return p;
    };
    w.cenBq  = (__half*)alloc((size_t)H * w.CQp * 32 * 2);
    w.cnormq = (float*) alloc((size_t)H * w.CQp * 4);
    w.cenBk  = (__half*)alloc((size_t)H * w.CKp * 32 * 2);
    w.cnormk = (float*) alloc((size_t)H * w.CKp * 4);
    w.qlab1  = (int*)   alloc((size_t)H * N * 4);
    w.cq1    = (__half*)alloc((size_t)H * CQ * 32 * 2);
    w.qpart  = (int*)   alloc((size_t)w.nTile * H * CQ * 32 * 4);
    w.qcpart = (int*)   alloc((size_t)w.nTile * H * CQ * 4);
    w.ksum   = (float*) alloc((size_t)H * CK * 32 * 4);
    w.kcbase = (int*)   alloc((size_t)H * CK * 4);
    w.kchist = (int*)   alloc((size_t)H * w.nChunk * CK * 4);
    w.vsumb  = (float*) alloc((size_t)H * CK * 128 * 4);
    w.bmax   = (float*) alloc((size_t)H * w.nbv * 4);
    w.part_x_head = (float*)alloc((size_t)H * w.nG * 32 * 4);
    w.part_x_tail = (float*)alloc((size_t)H * w.nG * 32 * 4);
    w.part_v_head = (float*)alloc((size_t)H * w.nG * 128 * 4);
    w.part_v_tail = (float*)alloc((size_t)H * w.nG * 128 * 4);
    w.total = off;
    return w;
}

size_t kmeans_maintain_ws_bytes(int H, int N, int CQ, int CK) {
    return ws_layout(H, N, CQ, CK, nullptr).total;
}

struct VWS {
    int* cbase;
    float* vsumb;
    float* bmax;
    float* part_v_head;
    float* part_v_tail;
    size_t total;
    int nbv, nG;
};

static VWS vws_layout(int H, int N, int CK, char* base) {
    VWS w;
    w.nbv = cdiv(CK * 128, VEPB);
    w.nG  = cdiv(N, GCHUNK);
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> char* {
        char* p = base ? (base + off) : nullptr;
        off += (bytes + 255) & ~(size_t)255;
        return p;
    };
    w.cbase = (int*)alloc((size_t)H * CK * 4);
    w.vsumb = (float*)alloc((size_t)H * CK * 128 * 4);
    w.bmax = (float*)alloc((size_t)H * w.nbv * 4);
    w.part_v_head = (float*)alloc((size_t)H * w.nG * 128 * 4);
    w.part_v_tail = (float*)alloc((size_t)H * w.nG * 128 * 4);
    w.total = off;
    return w;
}

size_t reuse_vstats_ws_bytes(int H, int N, int CK) {
    return vws_layout(H, N, CK, nullptr).total;
}

#define WPB 4

void kmeans_maintain_launch(
    const void* QU_, const void* KU_, const void* V_,
    const void* cq0_, const void* ck0_,
    void* qlab_, void* cq2_, void* klab_, void* ck2_,
    void* qcounts_, void* qperm_, void* kcounts_, void* kperm_,
    void* V_sorted_, void* sumv_, void* lam_s_,
    int H, int N, int CQ, int CK, int pin_tail,
    bool v_is_bf16, bool sumv_is_bf16, bool vout_is_fp16, const void* K_, void* K_sorted_,
    void* wsp, cudaStream_t st)
{
    const __half* QU = (const __half*)QU_;
    const __half* KU = (const __half*)KU_;
    const uint16_t* V  = (const uint16_t*)V_;
    const uint16_t* K  = (const uint16_t*)K_;
    const __half* cq0 = (const __half*)cq0_;
    const __half* ck0 = (const __half*)ck0_;
    int* qlab = (int*)qlab_;
    __half* cq2 = (__half*)cq2_;
    int* klab = (int*)klab_;
    float* ck2 = (float*)ck2_;
    int* qcounts = (int*)qcounts_;
    int* qperm = (int*)qperm_;
    int* kcounts = (int*)kcounts_;
    int* kperm = (int*)kperm_;
    uint16_t* V_sorted = (uint16_t*)V_sorted_;
    uint16_t* K_sorted = (uint16_t*)K_sorted_;
    __half* sumv = (__half*)sumv_;
    float* lam_s = (float*)lam_s_;

    WS w = ws_layout(H, N, CQ, CK, (char*)wsp);
    int rowTiles = cdiv(N, AW_NW * ANGR * 16);
    int nCh = w.nChunk;
    int hgK = cdiv(nCh, SW);
    int hgQ = cdiv(w.nTile, SW);
    size_t shK = (size_t)SW * CK * 4;
    static int s_max_smem = 0;
    if (s_max_smem == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&s_max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        int req = s_max_smem > 128 * 1024 ? 128 * 1024 : s_max_smem;
        cudaFuncSetAttribute(qsum_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, req);
    }
    int max_c_chunk = (s_max_smem > 0 ? s_max_smem : 49152) / (34 * 4);
    if (max_c_chunk < 64) max_c_chunk = 64;
    if (max_c_chunk > CQ) max_c_chunk = CQ;
    auto launch_qsum = [&](const int* lab_ptr) {
        for (int cs = 0; cs < CQ; cs += max_c_chunk) {
            int cl = CQ - cs;
            if (cl > max_c_chunk) cl = max_c_chunk;
            size_t sh = (size_t)cl * 34 * 4;
            qsum_kernel<<<dim3(w.nTile, H), 256, sh, st>>>(QU, lab_ptr, w.qpart, w.qcpart, N, CQ, w.rpt, cs, cl);
        }
    };

    const int fp8_mode = fp8_assign_mode();
    const bool fp8_q = (fp8_mode == 1);
    const bool fp8_k = (fp8_mode == 1 || fp8_mode == 2);
    uint8_t* cenBq_fp8 = (uint8_t*)w.cenBq;
    float2*  cnsc_q    = (float2*)(cenBq_fp8 + (size_t)H * w.CQp * 32);
    uint8_t* cenBk_fp8 = (uint8_t*)w.cenBk;
    float2*  cnsc_k    = (float2*)(cenBk_fp8 + (size_t)H * w.CKp * 32);

    if (fp8_q) prep_cen_fp8_kernel<<<dim3(w.CQp / 8, H), 32, 0, st>>>(cq0, cenBq_fp8, cnsc_q, CQ, w.CQp);
    else       prep_cen_kernel<<<dim3(w.CQp / 8, H), 32, 0, st>>>(cq0, w.cenBq, w.cnormq, CQ, w.CQp);
    if (fp8_k) prep_cen_fp8_kernel<<<dim3(w.CKp / 8, H), 32, 0, st>>>(ck0, cenBk_fp8, cnsc_k, CK, w.CKp);
    else       prep_cen_kernel<<<dim3(w.CKp / 8, H), 32, 0, st>>>(ck0, w.cenBk, w.cnormk, CK, w.CKp);

    // ---- Q pass 1 ----
    if (fp8_q) {
        assign_fp8_kernel<ANGR, AMINB><<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(QU, cenBq_fp8, cnsc_q, w.qlab1, N, w.CQp);
    } else {
        assign_kernel<ANGR, AMINB><<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(QU, w.cenBq, w.cnormq, w.qlab1, N, w.CQp);
    }
    launch_qsum(w.qlab1);
    qreduce_kernel<<<dim3(cdiv(CQ * 32, 256), H), 256, 0, st>>>(
        w.qpart, w.qcpart, cq0, w.cq1, nullptr, CQ, w.nTile, H);

    // ---- Q pass 2 ----
    if (fp8_q) {
        prep_cen_fp8_kernel<<<dim3(w.CQp / 8, H), 32, 0, st>>>(w.cq1, cenBq_fp8, cnsc_q, CQ, w.CQp);
        assign_fp8_kernel<ANGR, AMINB><<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(QU, cenBq_fp8, cnsc_q, qlab, N, w.CQp);
    } else {
        prep_cen_kernel<<<dim3(w.CQp / 8, H), 32, 0, st>>>(w.cq1, w.cenBq, w.cnormq, CQ, w.CQp);
        assign_kernel<ANGR, AMINB><<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(QU, w.cenBq, w.cnormq, qlab, N, w.CQp);
    }
    launch_qsum(qlab);
    qreduce_kernel<<<dim3(cdiv(CQ * 32, 256), H), 256, 0, st>>>(
        w.qpart, w.qcpart, w.cq1, cq2, qcounts, CQ, w.nTile, H);

    // The final Q-pass partial histograms are still live.  Turn them into a
    // deterministic, stable cluster grouping and publish both facts to the
    // selector instead of rebuilding them with torch.bincount/argsort.
    // qpart is dead after qreduce; its first H*CQ entries are ample cbase
    // scratch and avoid extending the shared workspace.
    int* qcbase = w.qpart;
    prefix_kernel<<<H, 256, (size_t)2 * CQ * 4, st>>>(qcounts, qcbase, CQ);
    col_offset_kernel<<<dim3(cdiv(CQ, 32), H), 32, 0, st>>>(
        w.qcpart, qcbase, CQ, w.nTile);
    scatter_kernel<<<dim3(hgQ, H), SW * 32, (size_t)SW * CQ * 4, st>>>(
        qlab, w.qcpart, qperm, N, CQ, w.nTile, w.rpt);

    // ---- K side ----
    if (fp8_k) {
        if (pin_tail > 0) {
            assign_fp8_kernel<ANGR, AMINB, true>
                <<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(
                    KU, cenBk_fp8, cnsc_k, klab, N, w.CKp,
                    N - pin_tail, CK - 1);
        } else {
            assign_fp8_kernel<ANGR, AMINB>
                <<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(
                    KU, cenBk_fp8, cnsc_k, klab, N, w.CKp);
        }
    } else if (pin_tail > 0) {
        assign_kernel<ANGR, AMINB, true>
            <<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(
                KU, w.cenBk, w.cnormk, klab, N, w.CKp,
                N - pin_tail, CK - 1);
    } else {
        assign_kernel<ANGR, AMINB>
            <<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(
                KU, w.cenBk, w.cnormk, klab, N, w.CKp);
    }
    hist_kernel<<<dim3(hgK, H), SW * 32, shK, st>>>(klab, w.kchist, N, CK, nCh, w.chunkR);
    col_total_kernel<<<dim3(cdiv(CK,256), H), 256, 0, st>>>(w.kchist, kcounts, CK, nCh);
    prefix_kernel<<<H, 256, (size_t)2 * CK * 4, st>>>(kcounts, w.kcbase, CK);
    col_offset_kernel<<<dim3(cdiv(CK, 32), H), 32, 0, st>>>(w.kchist, w.kcbase, CK, nCh);
    scatter_kernel<<<dim3(hgK, H), SW * 32, shK, st>>>(klab, w.kchist, kperm, N, CK, nCh, w.chunkR);
    const bool do_k = (K != nullptr && K_sorted != nullptr);
    const dim3 ggrid(cdiv(w.nG, GWPB), H);
    uint16_t* sumv_bf16 = sumv_is_bf16 ? (uint16_t*)sumv_ : (uint16_t*)nullptr;
    if (v_is_bf16 && sumv_is_bf16) {
        if (vout_is_fp16) {
            if (do_k)
                gather_chunked_kernel<true, GWPB, true, true, true, true><<<ggrid, GWPB * 32, 0, st>>>(
                    KU, V, K, kperm, kcounts, w.kcbase, V_sorted, K_sorted, w.ksum, w.vsumb, sumv_bf16,
                    w.part_x_head, w.part_x_tail, w.part_v_head, w.part_v_tail, N, CK, w.nG);
            else
                gather_chunked_kernel<true, GWPB, true, false, true, true><<<ggrid, GWPB * 32, 0, st>>>(
                    KU, V, nullptr, kperm, kcounts, w.kcbase, V_sorted, nullptr, w.ksum, w.vsumb, sumv_bf16,
                    w.part_x_head, w.part_x_tail, w.part_v_head, w.part_v_tail, N, CK, w.nG);
        } else {
            if (do_k)
                gather_chunked_kernel<true, GWPB, true, true, true, false><<<ggrid, GWPB * 32, 0, st>>>(
                    KU, V, K, kperm, kcounts, w.kcbase, V_sorted, K_sorted, w.ksum, w.vsumb, sumv_bf16,
                    w.part_x_head, w.part_x_tail, w.part_v_head, w.part_v_tail, N, CK, w.nG);
            else
                gather_chunked_kernel<true, GWPB, true, false, true, false><<<ggrid, GWPB * 32, 0, st>>>(
                    KU, V, nullptr, kperm, kcounts, w.kcbase, V_sorted, nullptr, w.ksum, w.vsumb, sumv_bf16,
                    w.part_x_head, w.part_x_tail, w.part_v_head, w.part_v_tail, N, CK, w.nG);
        }
        gather_finalize_chunked_kernel<true, true, true><<<dim3(cdiv(CK, 4), H), 128, 0, st>>>(
            kcounts, w.kcbase, w.part_x_head, w.part_x_tail, w.part_v_head, w.part_v_tail,
            w.ksum, w.vsumb, sumv_bf16, lam_s, CK, w.nG);
        fin_mean_f_kernel<<<dim3(cdiv(CK * 32, 256), H), 256, 0, st>>>(w.ksum, kcounts, ck0, ck2, CK);
    } else {
        if (v_is_bf16) {
            if (do_k)
                gather_chunked_kernel<true, GWPB, true, true, false><<<ggrid, GWPB * 32, 0, st>>>(
                    KU, V, K, kperm, kcounts, w.kcbase, V_sorted, K_sorted, w.ksum, w.vsumb, nullptr,
                    w.part_x_head, w.part_x_tail, w.part_v_head, w.part_v_tail, N, CK, w.nG);
            else
                gather_chunked_kernel<true, GWPB, true, false, false><<<ggrid, GWPB * 32, 0, st>>>(
                    KU, V, nullptr, kperm, kcounts, w.kcbase, V_sorted, nullptr, w.ksum, w.vsumb, nullptr,
                    w.part_x_head, w.part_x_tail, w.part_v_head, w.part_v_tail, N, CK, w.nG);
        } else {
            if (do_k)
                gather_chunked_kernel<true, GWPB, false, true, false><<<ggrid, GWPB * 32, 0, st>>>(
                    KU, V, K, kperm, kcounts, w.kcbase, V_sorted, K_sorted, w.ksum, w.vsumb, nullptr,
                    w.part_x_head, w.part_x_tail, w.part_v_head, w.part_v_tail, N, CK, w.nG);
            else
                gather_chunked_kernel<true, GWPB, false, false, false><<<ggrid, GWPB * 32, 0, st>>>(
                    KU, V, nullptr, kperm, kcounts, w.kcbase, V_sorted, nullptr, w.ksum, w.vsumb, nullptr,
                    w.part_x_head, w.part_x_tail, w.part_v_head, w.part_v_tail, N, CK, w.nG);
        }
        gather_finalize_chunked_kernel<true, true, false><<<dim3(cdiv(CK, 4), H), 128, 0, st>>>(
            kcounts, w.kcbase, w.part_x_head, w.part_x_tail, w.part_v_head, w.part_v_tail,
            w.ksum, w.vsumb, nullptr, nullptr, CK, w.nG);
        fin_mean_f_kernel<<<dim3(cdiv(CK * 32, 256), H), 256, 0, st>>>(w.ksum, kcounts, ck0, ck2, CK);
        vred_kernel<<<dim3(w.nbv, H), 256, 0, st>>>(w.vsumb, w.bmax, CK);
        vscale_kernel<<<dim3(w.nbv, H), 256, 0, st>>>(w.vsumb, w.bmax, sumv, lam_s, CK, w.nbv);
    }
}

void reuse_vstats_launch(
    const void* V_sorted_, const void* kcounts_,
    void* sumv_, void* lam_s_,
    int H, int N, int CK,
    void* wsp, cudaStream_t st)
{
    const __half* V_sorted = (const __half*)V_sorted_;
    const int* kcounts = (const int*)kcounts_;
    __half* sumv = (__half*)sumv_;
    float* lam_s = (float*)lam_s_;
    VWS w = vws_layout(H, N, CK, (char*)wsp);

    prefix_kernel<<<H, 256, (size_t)2 * CK * 4, st>>>(
        kcounts, w.cbase, CK);
    gather_v_kernel<WPB><<<dim3(cdiv(CK, WPB), H), WPB * 32, 0, st>>>(
        V_sorted, kcounts, w.cbase, w.vsumb, N, CK);
    vred_kernel<<<dim3(w.nbv, H), 256, 0, st>>>(
        w.vsumb, w.bmax, CK);
    vscale_kernel<<<dim3(w.nbv, H), 256, 0, st>>>(
        w.vsumb, w.bmax, sumv, lam_s, CK, w.nbv);
}

void reuse_vstats_gather_launch(
    const void* V_, const void* kperm_, const void* kcounts_,
    void* V_sorted_, void* sumv_, void* lam_s_,
    int H, int N, int CK, bool v_is_bf16, bool sumv_is_bf16,
    const void* K_, void* K_sorted_,
    void* wsp, cudaStream_t st)
{
    const uint16_t* V = (const uint16_t*)V_;
    const uint16_t* K = (const uint16_t*)K_;
    const int* kperm = (const int*)kperm_;
    const int* kcounts = (const int*)kcounts_;
    uint16_t* V_sorted = (uint16_t*)V_sorted_;
    uint16_t* K_sorted = (uint16_t*)K_sorted_;
    __half* sumv = (__half*)sumv_;
    uint16_t* sumv_bf16 = sumv_is_bf16 ? (uint16_t*)sumv_ : (uint16_t*)nullptr;
    float* lam_s = (float*)lam_s_;
    VWS w = vws_layout(H, N, CK, (char*)wsp);
    const bool do_k = (K != nullptr && K_sorted != nullptr);

    prefix_kernel<<<H, 256, (size_t)2 * CK * 4, st>>>(
        kcounts, w.cbase, CK);
    const dim3 ggrid(cdiv(w.nG, GWPB), H);
    if (v_is_bf16 && sumv_is_bf16) {
        if (do_k)
            gather_v_permute_chunked_kernel<GWPB, true, true, true><<<ggrid, GWPB * 32, 0, st>>>(
                V, K, kperm, kcounts, w.cbase, V_sorted, K_sorted, w.vsumb, sumv_bf16,
                w.part_v_head, w.part_v_tail, N, CK, w.nG);
        else
            gather_v_permute_chunked_kernel<GWPB, true, false, true><<<ggrid, GWPB * 32, 0, st>>>(
                V, nullptr, kperm, kcounts, w.cbase, V_sorted, nullptr, w.vsumb, sumv_bf16,
                w.part_v_head, w.part_v_tail, N, CK, w.nG);
        gather_finalize_chunked_kernel<false, true, true><<<dim3(cdiv(CK, 4), H), 128, 0, st>>>(
            kcounts, w.cbase, nullptr, nullptr, w.part_v_head, w.part_v_tail,
            nullptr, w.vsumb, sumv_bf16, lam_s, CK, w.nG);
    } else {
        if (v_is_bf16) {
            if (do_k)
                gather_v_permute_chunked_kernel<GWPB, true, true, false><<<ggrid, GWPB * 32, 0, st>>>(
                    V, K, kperm, kcounts, w.cbase, V_sorted, K_sorted, w.vsumb, nullptr,
                    w.part_v_head, w.part_v_tail, N, CK, w.nG);
            else
                gather_v_permute_chunked_kernel<GWPB, true, false, false><<<ggrid, GWPB * 32, 0, st>>>(
                    V, nullptr, kperm, kcounts, w.cbase, V_sorted, nullptr, w.vsumb, nullptr,
                    w.part_v_head, w.part_v_tail, N, CK, w.nG);
        } else {
            if (do_k)
                gather_v_permute_chunked_kernel<GWPB, false, true, false><<<ggrid, GWPB * 32, 0, st>>>(
                    V, K, kperm, kcounts, w.cbase, V_sorted, K_sorted, w.vsumb, nullptr,
                    w.part_v_head, w.part_v_tail, N, CK, w.nG);
            else
                gather_v_permute_chunked_kernel<GWPB, false, false, false><<<ggrid, GWPB * 32, 0, st>>>(
                    V, nullptr, kperm, kcounts, w.cbase, V_sorted, nullptr, w.vsumb, nullptr,
                    w.part_v_head, w.part_v_tail, N, CK, w.nG);
        }
        gather_finalize_chunked_kernel<false, true, false><<<dim3(cdiv(CK, 4), H), 128, 0, st>>>(
            kcounts, w.cbase, nullptr, nullptr, w.part_v_head, w.part_v_tail,
            nullptr, w.vsumb, nullptr, nullptr, CK, w.nG);
        vred_kernel<<<dim3(w.nbv, H), 256, 0, st>>>(
            w.vsumb, w.bmax, CK);
        vscale_kernel<<<dim3(w.nbv, H), 256, 0, st>>>(
            w.vsumb, w.bmax, sumv, lam_s, CK, w.nbv);
    }
}

void compute_cbase_launch(
    const void* kcounts_, void* cbase_,
    int H, int CK, cudaStream_t st)
{
    prefix_kernel<<<H, 256, (size_t)2 * CK * 4, st>>>(
        (const int*)kcounts_, (int*)cbase_, CK);
}

void reuse_vstats_gather_phase1_launch(
    const void* V_, const void* kperm_, const void* kcounts_, const void* cbase_,
    void* V_sorted_, int H, int N, int CK, bool v_is_bf16, bool vout_is_fp16,
    const void* K_, void* K_sorted_, void* sumv_bf16_,
    void* wsp, cudaStream_t st)
{
    const uint16_t* V = (const uint16_t*)V_;
    const uint16_t* K = (const uint16_t*)K_;
    const int* kperm = (const int*)kperm_;
    const int* kcounts = (const int*)kcounts_;
    const int* cbase = (const int*)cbase_;
    uint16_t* V_sorted = (uint16_t*)V_sorted_;
    uint16_t* K_sorted = (uint16_t*)K_sorted_;
    uint16_t* sumv_bf16 = (uint16_t*)sumv_bf16_;
    VWS w = vws_layout(H, N, CK, (char*)wsp);
    const bool do_k = (K != nullptr && K_sorted != nullptr);
    const dim3 ggrid(cdiv(w.nG, GWPB), H);
    if (v_is_bf16 && sumv_bf16 != nullptr) {
        if (vout_is_fp16) {
            if (do_k)
                gather_v_permute_chunked_kernel<GWPB, true, true, true, true><<<ggrid, GWPB * 32, 0, st>>>(
                    V, K, kperm, kcounts, cbase, V_sorted, K_sorted, w.vsumb, sumv_bf16,
                    w.part_v_head, w.part_v_tail, N, CK, w.nG);
            else
                gather_v_permute_chunked_kernel<GWPB, true, false, true, true><<<ggrid, GWPB * 32, 0, st>>>(
                    V, nullptr, kperm, kcounts, cbase, V_sorted, nullptr, w.vsumb, sumv_bf16,
                    w.part_v_head, w.part_v_tail, N, CK, w.nG);
        } else {
            if (do_k)
                gather_v_permute_chunked_kernel<GWPB, true, true, true, false><<<ggrid, GWPB * 32, 0, st>>>(
                    V, K, kperm, kcounts, cbase, V_sorted, K_sorted, w.vsumb, sumv_bf16,
                    w.part_v_head, w.part_v_tail, N, CK, w.nG);
            else
                gather_v_permute_chunked_kernel<GWPB, true, false, true, false><<<ggrid, GWPB * 32, 0, st>>>(
                    V, nullptr, kperm, kcounts, cbase, V_sorted, nullptr, w.vsumb, sumv_bf16,
                    w.part_v_head, w.part_v_tail, N, CK, w.nG);
        }
    } else if (v_is_bf16) {
        if (do_k)
            gather_v_permute_chunked_kernel<GWPB, true, true, false><<<ggrid, GWPB * 32, 0, st>>>(
                V, K, kperm, kcounts, cbase, V_sorted, K_sorted, w.vsumb, nullptr,
                w.part_v_head, w.part_v_tail, N, CK, w.nG);
        else
            gather_v_permute_chunked_kernel<GWPB, true, false, false><<<ggrid, GWPB * 32, 0, st>>>(
                V, nullptr, kperm, kcounts, cbase, V_sorted, nullptr, w.vsumb, nullptr,
                w.part_v_head, w.part_v_tail, N, CK, w.nG);
    } else {
        if (do_k)
            gather_v_permute_chunked_kernel<GWPB, false, true, false><<<ggrid, GWPB * 32, 0, st>>>(
                V, K, kperm, kcounts, cbase, V_sorted, K_sorted, w.vsumb, nullptr,
                w.part_v_head, w.part_v_tail, N, CK, w.nG);
        else
            gather_v_permute_chunked_kernel<GWPB, false, false, false><<<ggrid, GWPB * 32, 0, st>>>(
                V, nullptr, kperm, kcounts, cbase, V_sorted, nullptr, w.vsumb, nullptr,
                w.part_v_head, w.part_v_tail, N, CK, w.nG);
    }
}

void reuse_vstats_gather_phase2_launch(
    const void* kcounts_, const void* cbase_,
    void* sumv_, void* lam_s_,
    int H, int N, int CK, bool sumv_is_bf16,
    void* wsp, cudaStream_t st)
{
    const int* kcounts = (const int*)kcounts_;
    const int* cbase = (const int*)cbase_;
    __half* sumv = (__half*)sumv_;
    float* lam_s = (float*)lam_s_;
    VWS w = vws_layout(H, N, CK, (char*)wsp);
    if (sumv_is_bf16) {
        gather_finalize_chunked_kernel<false, true, true><<<dim3(cdiv(CK, 4), H), 128, 0, st>>>(
            kcounts, cbase, nullptr, nullptr, w.part_v_head, w.part_v_tail,
            nullptr, w.vsumb, (uint16_t*)sumv_, lam_s, CK, w.nG);
    } else {
        gather_finalize_chunked_kernel<false, true, false><<<dim3(cdiv(CK, 4), H), 128, 0, st>>>(
            kcounts, cbase, nullptr, nullptr, w.part_v_head, w.part_v_tail,
            nullptr, w.vsumb, nullptr, nullptr, CK, w.nG);
        vred_kernel<<<dim3(w.nbv, H), 256, 0, st>>>(
            w.vsumb, w.bmax, CK);
        vscale_kernel<<<dim3(w.nbv, H), 256, 0, st>>>(
            w.vsumb, w.bmax, sumv, lam_s, CK, w.nbv);
    }
}

void kmeans_maintain_fp8_launch(
    const void* QU_, const void* KU_, const void* V_, const void* K_,
    const void* cq0_, const void* ck0_,
    void* qlab_, void* cq2_, void* klab_, void* ck2_,
    void* qcounts_, void* qperm_, void* kcounts_, void* kperm_,
    void* V_sorted_fp8_, void* v_amax_ch_,
    void* K_sorted_fp8_, void* k_scale_,
    void* sumv_, void* lam_s_,
    void* sumv_fp8_, void* sumv_scale_ch_,
    int H, int N, int CQ, int CK, int pin_tail,
    bool kv_is_bf16, void* wsp, cudaStream_t st)
{
    const __half* QU = (const __half*)QU_;
    const __half* KU = (const __half*)KU_;
    const uint16_t* V = (const uint16_t*)V_;
    const uint16_t* K = (const uint16_t*)K_;
    const __half* cq0 = (const __half*)cq0_;
    const __half* ck0 = (const __half*)ck0_;
    int* qlab = (int*)qlab_;
    __half* cq2 = (__half*)cq2_;
    int* klab = (int*)klab_;
    float* ck2 = (float*)ck2_;
    int* qcounts = (int*)qcounts_;
    int* qperm = (int*)qperm_;
    int* kcounts = (int*)kcounts_;
    int* kperm = (int*)kperm_;
    uint8_t* V_fp8 = (uint8_t*)V_sorted_fp8_;
    float* v_amax_ch = (float*)v_amax_ch_;
    uint8_t* K_fp8 = (uint8_t*)K_sorted_fp8_;
    float* k_scale = (float*)k_scale_;
    __half* sumv = (__half*)sumv_;
    float* lam_s = (float*)lam_s_;
    uint8_t* sumv_fp8 = (uint8_t*)sumv_fp8_;
    float* sumv_scale_ch = (float*)sumv_scale_ch_;

    WS w = ws_layout(H, N, CQ, CK, (char*)wsp);
    int rowTiles = cdiv(N, AW_NW * ANGR * 16);
    int nCh = w.nChunk;
    int hgK = cdiv(nCh, SW);
    int hgQ = cdiv(w.nTile, SW);
    size_t shK = (size_t)SW * CK * 4;
    static int s_max_smem2 = 0;
    if (s_max_smem2 == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&s_max_smem2, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        int req = s_max_smem2 > 128 * 1024 ? 128 * 1024 : s_max_smem2;
        cudaFuncSetAttribute(qsum_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, req);
    }
    int max_c_chunk = (s_max_smem2 > 0 ? s_max_smem2 : 49152) / (34 * 4);
    if (max_c_chunk < 64) max_c_chunk = 64;
    if (max_c_chunk > CQ) max_c_chunk = CQ;
    auto launch_qsum = [&](const int* lab_ptr) {
        for (int cs = 0; cs < CQ; cs += max_c_chunk) {
            int cl = CQ - cs;
            if (cl > max_c_chunk) cl = max_c_chunk;
            qsum_kernel<<<dim3(w.nTile, H), 256, (size_t)cl * 34 * 4, st>>>(QU, lab_ptr, w.qpart, w.qcpart, N, CQ, w.rpt, cs, cl);
        }
    };

    prep_cen_kernel<<<dim3(w.CQp / 8, H), 32, 0, st>>>(cq0, w.cenBq, w.cnormq, CQ, w.CQp);
    prep_cen_kernel<<<dim3(w.CKp / 8, H), 32, 0, st>>>(ck0, w.cenBk, w.cnormk, CK, w.CKp);

    assign_kernel<ANGR, AMINB><<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(QU, w.cenBq, w.cnormq, w.qlab1, N, w.CQp);
    launch_qsum(w.qlab1);
    qreduce_kernel<<<dim3(cdiv(CQ * 32, 256), H), 256, 0, st>>>(w.qpart, w.qcpart, cq0, w.cq1, nullptr, CQ, w.nTile, H);

    prep_cen_kernel<<<dim3(w.CQp / 8, H), 32, 0, st>>>(w.cq1, w.cenBq, w.cnormq, CQ, w.CQp);
    assign_kernel<ANGR, AMINB><<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(QU, w.cenBq, w.cnormq, qlab, N, w.CQp);
    launch_qsum(qlab);
    qreduce_kernel<<<dim3(cdiv(CQ * 32, 256), H), 256, 0, st>>>(w.qpart, w.qcpart, w.cq1, cq2, qcounts, CQ, w.nTile, H);

    int* qcbase = w.qpart;
    prefix_kernel<<<H, 256, (size_t)2 * CQ * 4, st>>>(qcounts, qcbase, CQ);
    col_offset_kernel<<<dim3(cdiv(CQ, 32), H), 32, 0, st>>>(w.qcpart, qcbase, CQ, w.nTile);
    scatter_kernel<<<dim3(hgQ, H), SW * 32, (size_t)SW * CQ * 4, st>>>(qlab, w.qcpart, qperm, N, CQ, w.nTile, w.rpt);

    if (pin_tail > 0) {
        assign_kernel<ANGR, AMINB, true><<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(
            KU, w.cenBk, w.cnormk, klab, N, w.CKp, N - pin_tail, CK - 1);
    } else {
        assign_kernel<ANGR, AMINB><<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(
            KU, w.cenBk, w.cnormk, klab, N, w.CKp);
    }
    hist_kernel<<<dim3(hgK, H), SW * 32, shK, st>>>(klab, w.kchist, N, CK, nCh, w.chunkR);
    col_total_kernel<<<dim3(cdiv(CK, 256), H), 256, 0, st>>>(w.kchist, kcounts, CK, nCh);
    prefix_kernel<<<H, 256, (size_t)2 * CK * 4, st>>>(kcounts, w.kcbase, CK);
    col_offset_kernel<<<dim3(cdiv(CK, 32), H), 32, 0, st>>>(w.kchist, w.kcbase, CK, nCh);
    scatter_kernel<<<dim3(hgK, H), SW * 32, shK, st>>>(klab, w.kchist, kperm, N, CK, nCh, w.chunkR);

    cudaMemsetAsync(v_amax_ch, 0, (size_t)H * 128 * sizeof(float), st);
    int v_chunks = cdiv(N, 2048);
    if (kv_is_bf16) {
        v_channel_amax_kernel<true><<<dim3(v_chunks, H), 128, 0, st>>>(V, (unsigned int*)v_amax_ch, N);
        gather_fp8_kernel<WPB, true><<<dim3(cdiv(CK, WPB), H), WPB * 32, 0, st>>>(
            KU, V, K, kperm, kcounts, w.kcbase, V_fp8, v_amax_ch, K_fp8, k_scale, w.ksum, w.vsumb, N, CK);
    } else {
        v_channel_amax_kernel<false><<<dim3(v_chunks, H), 128, 0, st>>>(V, (unsigned int*)v_amax_ch, N);
        gather_fp8_kernel<WPB, false><<<dim3(cdiv(CK, WPB), H), WPB * 32, 0, st>>>(
            KU, V, K, kperm, kcounts, w.kcbase, V_fp8, v_amax_ch, K_fp8, k_scale, w.ksum, w.vsumb, N, CK);
    }
    fin_mean_f_kernel<<<dim3(cdiv(CK * 32, 256), H), 256, 0, st>>>(w.ksum, kcounts, ck0, ck2, CK);
    cudaMemsetAsync(sumv_scale_ch, 0, (size_t)H * 128 * sizeof(float), st);
    vsum_amax_ch_kernel<<<dim3(cdiv(CK, 128), H), 128, 0, st>>>(w.vsumb, (unsigned int*)sumv_scale_ch, CK);
    vsum_quant_fp8_kernel<<<dim3(cdiv(CK, 128), H), 128, 0, st>>>(w.vsumb, sumv_fp8, sumv_scale_ch, CK);
}

void reuse_vstats_gather_fp8_launch(
    const void* V_, const void* K_, const void* kperm_, const void* kcounts_,
    void* V_sorted_fp8_, void* v_amax_ch_,
    void* K_sorted_fp8_, void* k_scale_,
    void* sumv_, void* lam_s_,
    void* sumv_fp8_, void* sumv_scale_ch_,
    int H, int N, int CK, bool kv_is_bf16,
    void* wsp, cudaStream_t st)
{
    const uint16_t* V = (const uint16_t*)V_;
    const uint16_t* K = (const uint16_t*)K_;
    const int* kperm = (const int*)kperm_;
    const int* kcounts = (const int*)kcounts_;
    uint8_t* V_fp8 = (uint8_t*)V_sorted_fp8_;
    float* v_amax_ch = (float*)v_amax_ch_;
    uint8_t* K_fp8 = (uint8_t*)K_sorted_fp8_;
    float* k_scale = (float*)k_scale_;
    uint8_t* sumv_fp8 = (uint8_t*)sumv_fp8_;
    float* sumv_scale_ch = (float*)sumv_scale_ch_;
    VWS w = vws_layout(H, N, CK, (char*)wsp);

    prefix_kernel<<<H, 256, (size_t)2 * CK * 4, st>>>(kcounts, w.cbase, CK);
    cudaMemsetAsync(v_amax_ch, 0, (size_t)H * 128 * sizeof(float), st);
    int v_chunks = cdiv(N, 2048);
    if (kv_is_bf16) {
        v_channel_amax_kernel<true><<<dim3(v_chunks, H), 128, 0, st>>>(V, (unsigned int*)v_amax_ch, N);
        gather_kv_permute_fp8_kernel<WPB, true><<<dim3(cdiv(CK, WPB), H), WPB * 32, 0, st>>>(
            V, K, kperm, kcounts, w.cbase, V_fp8, v_amax_ch, K_fp8, k_scale, w.vsumb, N, CK);
    } else {
        v_channel_amax_kernel<false><<<dim3(v_chunks, H), 128, 0, st>>>(V, (unsigned int*)v_amax_ch, N);
        gather_kv_permute_fp8_kernel<WPB, false><<<dim3(cdiv(CK, WPB), H), WPB * 32, 0, st>>>(
            V, K, kperm, kcounts, w.cbase, V_fp8, v_amax_ch, K_fp8, k_scale, w.vsumb, N, CK);
    }
    cudaMemsetAsync(sumv_scale_ch, 0, (size_t)H * 128 * sizeof(float), st);
    vsum_amax_ch_kernel<<<dim3(cdiv(CK, 128), H), 128, 0, st>>>(w.vsumb, (unsigned int*)sumv_scale_ch, CK);
    vsum_quant_fp8_kernel<<<dim3(cdiv(CK, 128), H), 128, 0, st>>>(w.vsumb, sumv_fp8, sumv_scale_ch, CK);
}

__global__ void fin_mean_fused_kernel(const float* __restrict__ part,
                                      const int* __restrict__ cntp,
                                      const __half* __restrict__ oldc,
                                      __half* __restrict__ ck_f16,
                                      __half* __restrict__ cks_f16,
                                      uint16_t* __restrict__ cks_bf16,
                                      float scale, int C)
{
    int h = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * 32) return;
    int c = idx >> 5;
    size_t o = (size_t)h * C * 32 + idx;
    int n = cntp[(size_t)h * C + c];
    float v = n ? (part[o] / (float)n) : __half2float(oldc[o]);
    float vs = v * scale;
    ck_f16[o] = __float2half_rn(v);
    cks_f16[o] = __float2half_rn(vs);
    if (cks_bf16) {
        __nv_bfloat16 b = __float2bfloat16_rn(vs);
        cks_bf16[o] = *reinterpret_cast<uint16_t*>(&b);
    }
}

void kmeans_cluster_only_launch(
    const void* QU_, const void* KU_,
    const void* cq0_, const void* ck0_,
    void* qlab_, void* cq2_, void* klab_,
    void* ck_f16_, void* cks_f16_, void* cks_bf16_,
    void* qcounts_, void* qperm_, void* kcounts_, void* kperm_,
    void* cbase_out_, float scale,
    int H, int N, int CQ, int CK, int pin_tail,
    void* wsp, cudaStream_t st)
{
    const __half* QU = (const __half*)QU_;
    const __half* KU = (const __half*)KU_;
    const __half* cq0 = (const __half*)cq0_;
    const __half* ck0 = (const __half*)ck0_;
    int* qlab = (int*)qlab_;
    __half* cq2 = (__half*)cq2_;
    int* klab = (int*)klab_;
    __half* ck_f16 = (__half*)ck_f16_;
    __half* cks_f16 = (__half*)cks_f16_;
    uint16_t* cks_bf16 = (uint16_t*)cks_bf16_;
    int* qcounts = (int*)qcounts_;
    int* qperm = (int*)qperm_;
    int* kcounts = (int*)kcounts_;
    int* kperm = (int*)kperm_;
    int* cbase_out = (int*)cbase_out_;

    WS w = ws_layout(H, N, CQ, CK, (char*)wsp);
    int rowTiles = cdiv(N, AW_NW * ANGR * 16);
    int nCh = w.nChunk;
    int hgK = cdiv(nCh, SW);
    int hgQ = cdiv(w.nTile, SW);
    size_t shK = (size_t)SW * CK * 4;
    static int s_max_smem_co = 0;
    if (s_max_smem_co == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&s_max_smem_co, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        int req = s_max_smem_co > 128 * 1024 ? 128 * 1024 : s_max_smem_co;
        cudaFuncSetAttribute(qsum_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, req);
    }
    int max_c_chunk = (s_max_smem_co > 0 ? s_max_smem_co : 49152) / (34 * 4);
    if (max_c_chunk < 64) max_c_chunk = 64;
    if (max_c_chunk > CQ) max_c_chunk = CQ;
    auto launch_qsum = [&](const int* lab_ptr) {
        for (int cs = 0; cs < CQ; cs += max_c_chunk) {
            int cl = CQ - cs;
            if (cl > max_c_chunk) cl = max_c_chunk;
            size_t sh = (size_t)cl * 34 * 4;
            qsum_kernel<<<dim3(w.nTile, H), 256, sh, st>>>(QU, lab_ptr, w.qpart, w.qcpart, N, CQ, w.rpt, cs, cl);
        }
    };

    const int fp8_mode = fp8_assign_mode();
    const bool fp8_q = (fp8_mode == 1);
    const bool fp8_k = (fp8_mode == 1 || fp8_mode == 2);
    uint8_t* cenBq_fp8 = (uint8_t*)w.cenBq;
    float2*  cnsc_q    = (float2*)(cenBq_fp8 + (size_t)H * w.CQp * 32);
    uint8_t* cenBk_fp8 = (uint8_t*)w.cenBk;
    float2*  cnsc_k    = (float2*)(cenBk_fp8 + (size_t)H * w.CKp * 32);

    if (fp8_q) prep_cen_fp8_kernel<<<dim3(w.CQp / 8, H), 32, 0, st>>>(cq0, cenBq_fp8, cnsc_q, CQ, w.CQp);
    else       prep_cen_kernel<<<dim3(w.CQp / 8, H), 32, 0, st>>>(cq0, w.cenBq, w.cnormq, CQ, w.CQp);
    if (fp8_k) prep_cen_fp8_kernel<<<dim3(w.CKp / 8, H), 32, 0, st>>>(ck0, cenBk_fp8, cnsc_k, CK, w.CKp);
    else       prep_cen_kernel<<<dim3(w.CKp / 8, H), 32, 0, st>>>(ck0, w.cenBk, w.cnormk, CK, w.CKp);

    // ---- Q pass 1 ----
    if (fp8_q) {
        assign_fp8_kernel<ANGR, AMINB><<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(QU, cenBq_fp8, cnsc_q, w.qlab1, N, w.CQp);
    } else {
        assign_kernel<ANGR, AMINB><<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(QU, w.cenBq, w.cnormq, w.qlab1, N, w.CQp);
    }
    launch_qsum(w.qlab1);
    qreduce_kernel<<<dim3(cdiv(CQ * 32, 256), H), 256, 0, st>>>(
        w.qpart, w.qcpart, cq0, w.cq1, nullptr, CQ, w.nTile, H);

    // ---- Q pass 2 ----
    if (fp8_q) {
        prep_cen_fp8_kernel<<<dim3(w.CQp / 8, H), 32, 0, st>>>(w.cq1, cenBq_fp8, cnsc_q, CQ, w.CQp);
        assign_fp8_kernel<ANGR, AMINB><<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(QU, cenBq_fp8, cnsc_q, qlab, N, w.CQp);
    } else {
        prep_cen_kernel<<<dim3(w.CQp / 8, H), 32, 0, st>>>(w.cq1, w.cenBq, w.cnormq, CQ, w.CQp);
        assign_kernel<ANGR, AMINB><<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(QU, w.cenBq, w.cnormq, qlab, N, w.CQp);
    }
    launch_qsum(qlab);
    qreduce_kernel<<<dim3(cdiv(CQ * 32, 256), H), 256, 0, st>>>(
        w.qpart, w.qcpart, w.cq1, cq2, qcounts, CQ, w.nTile, H);

    int* qcbase = w.qpart;
    prefix_kernel<<<H, 256, (size_t)2 * CQ * 4, st>>>(qcounts, qcbase, CQ);
    col_offset_kernel<<<dim3(cdiv(CQ, 32), H), 32, 0, st>>>(
        w.qcpart, qcbase, CQ, w.nTile);
    scatter_kernel<<<dim3(hgQ, H), SW * 32, (size_t)SW * CQ * 4, st>>>(
        qlab, w.qcpart, qperm, N, CQ, w.nTile, w.rpt);

    // ---- K side (clustering + KU-only centroid sum -> ck_f16, cks_f16, cks_bf16; K/V gather runs on s1!) ----
    if (fp8_k) {
        if (pin_tail > 0) {
            assign_fp8_kernel<ANGR, AMINB, true>
                <<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(
                    KU, cenBk_fp8, cnsc_k, klab, N, w.CKp,
                    N - pin_tail, CK - 1);
        } else {
            assign_fp8_kernel<ANGR, AMINB>
                <<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(
                    KU, cenBk_fp8, cnsc_k, klab, N, w.CKp);
        }
    } else if (pin_tail > 0) {
        assign_kernel<ANGR, AMINB, true>
            <<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(
                KU, w.cenBk, w.cnormk, klab, N, w.CKp,
                N - pin_tail, CK - 1);
    } else {
        assign_kernel<ANGR, AMINB>
            <<<dim3(rowTiles, H), AW_NW * 32, 0, st>>>(
                KU, w.cenBk, w.cnormk, klab, N, w.CKp);
    }
    hist_kernel<<<dim3(hgK, H), SW * 32, shK, st>>>(klab, w.kchist, N, CK, nCh, w.chunkR);
    col_total_kernel<<<dim3(cdiv(CK,256), H), 256, 0, st>>>(w.kchist, kcounts, CK, nCh);
    prefix_kernel<<<H, 256, (size_t)2 * CK * 4, st>>>(kcounts, cbase_out, CK);
    col_offset_kernel<<<dim3(cdiv(CK, 32), H), 32, 0, st>>>(w.kchist, cbase_out, CK, nCh);
    scatter_kernel<<<dim3(hgK, H), SW * 32, shK, st>>>(klab, w.kchist, kperm, N, CK, nCh, w.chunkR);

    // Lightweight KU-only centroid accumulation (~10 us vs 103 us full K+V gather!)
    const dim3 ggrid(cdiv(w.nG, GWPB), H);
    gather_chunked_kernel<false, GWPB, false, false, false, false><<<ggrid, GWPB * 32, 0, st>>>(
        KU, nullptr, nullptr, kperm, kcounts, cbase_out, nullptr, nullptr, w.ksum, nullptr, nullptr,
        w.part_x_head, w.part_x_tail, nullptr, nullptr, N, CK, w.nG);
    gather_finalize_chunked_kernel<true, false, false><<<dim3(cdiv(CK, 4), H), 128, 0, st>>>(
        kcounts, cbase_out, w.part_x_head, w.part_x_tail, nullptr, nullptr,
        w.ksum, nullptr, nullptr, nullptr, CK, w.nG);
    fin_mean_fused_kernel<<<dim3(cdiv(CK * 32, 256), H), 256, 0, st>>>(
        w.ksum, kcounts, ck0, ck_f16, cks_f16, cks_bf16, scale, CK);
}

// ---------------------------------------------------------------------------
// Fused SM120 FP8 E4M3 (m16n8k32) Q@Uq + K@Uk projection kernel
// Single launch computes BOTH Q@Uq (-> QU_f16 + optional QU_bf16) and
// K@Uk (-> KU_f16), eliminating 2x cuBLAS bmm + 2x BF16->FP16 direct_copy +
// cross-stream sync, with ZERO rho bloat and ZERO SNR drop!
// ---------------------------------------------------------------------------
#define PROJ_WARPS 8
#define PROJ_IT    2
#define PROJ_BM    (PROJ_WARPS * PROJ_IT * 16)

template <bool IS_BF16>
__global__ __launch_bounds__(PROJ_WARPS * 32, 2)
void proj_qk_fp8_kernel(
    const uint16_t* __restrict__ Q, const __half* __restrict__ Uq,
    __half* __restrict__ QU_f16, uint16_t* __restrict__ QU_bf16,
    const uint16_t* __restrict__ K, const __half* __restrict__ Uk,
    __half* __restrict__ KU_f16,
    int H, int N)
{
    __shared__ float sUam[PROJ_WARPS][32];
    __shared__ float sUSc[32];
    __shared__ __align__(16) uint8_t sU[32][132];

    const int by = blockIdx.y;
    const bool is_k = (by >= H);
    const int h = is_k ? (by - H) : by;
    const uint16_t* Xh = (is_k ? K : Q) + (size_t)h * N * 128;
    const __half*   Uh = (is_k ? Uk : Uq) + (size_t)h * 128 * 32;
    __half*   out_f16  = (is_k ? KU_f16 : QU_f16) + (size_t)h * N * 32;
    uint16_t* out_bf16 = (!is_k && QU_bf16 != nullptr) ? (QU_bf16 + (size_t)h * N * 32) : nullptr;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int q = lane & 3;

    // 1. Load & per-column quantize U [128, 32] FP16 -> sU[col][k] FP8 E4M3 (amortized over 256 rows)
    float uval[16];
    float uam = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = __half2float(Uh[(w * 16 + i) * 32 + lane]);
        uval[i] = v;
        uam = fmaxf(uam, fabsf(v));
    }
    sUam[w][lane] = uam;
    __syncthreads();
    if (w == 0) {
        float m = sUam[0][lane];
#pragma unroll
        for (int j = 1; j < PROJ_WARPS; ++j) m = fmaxf(m, sUam[j][lane]);
        sUSc[lane] = fmaxf(m * (1.0f / 448.0f), 1e-6f);
    }
    __syncthreads();
    {
        const float inv = 1.0f / sUSc[lane];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t pk = km_cvt_e4m3x4(
                uval[i * 4 + 0] * inv, uval[i * 4 + 1] * inv,
                uval[i * 4 + 2] * inv, uval[i * 4 + 3] * inv);
            *reinterpret_cast<uint32_t*>(&sU[lane][w * 16 + i * 4]) = pk;
        }
    }
    __syncthreads();

    // 2. Load entire 128x32 B matrix into warp registers (16 x uint2 = 32 regs)
    uint2 Bf[4][4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            const int col = ng * 8 + g_id;
            Bf[kb][ng].x = *reinterpret_cast<const uint32_t*>(&sU[col][kb * 32 + 4 * q]);
            Bf[kb][ng].y = *reinterpret_cast<const uint32_t*>(&sU[col][kb * 32 + 16 + 4 * q]);
        }
    }
    float usc0[4], usc1[4];
#pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        usc0[ng] = sUSc[ng * 8 + 2 * q];
        usc1[ng] = sUSc[ng * 8 + 2 * q + 1];
    }

    auto quant_row128 = [&](int r, uint32_t out_lo[4], uint32_t out_hi[4], float& out_sc) {
        const bool valid = (r < N);
        uint2 rlo[4], rhi[4];
        float am = 0.f;
        if (valid) {
            const uint16_t* rowp = Xh + (size_t)r * 128;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                rlo[kb] = *reinterpret_cast<const uint2*>(rowp + kb * 32 + 4 * q);
                rhi[kb] = *reinterpret_cast<const uint2*>(rowp + kb * 32 + 16 + 4 * q);
                float2 a0 = unpack2_kv<IS_BF16>(rlo[kb].x);
                float2 a1 = unpack2_kv<IS_BF16>(rlo[kb].y);
                float2 b0 = unpack2_kv<IS_BF16>(rhi[kb].x);
                float2 b1 = unpack2_kv<IS_BF16>(rhi[kb].y);
                am = fmaxf(am, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))));
                am = fmaxf(am, fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b1.x), fabsf(b1.y))));
            }
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        if (valid) {
            const float sc = fmaxf(am * (1.0f / 448.0f), 1e-6f);
            const float inv = 1.0f / sc;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                float2 a0 = unpack2_kv<IS_BF16>(rlo[kb].x);
                float2 a1 = unpack2_kv<IS_BF16>(rlo[kb].y);
                float2 b0 = unpack2_kv<IS_BF16>(rhi[kb].x);
                float2 b1 = unpack2_kv<IS_BF16>(rhi[kb].y);
                out_lo[kb] = km_cvt_e4m3x4(a0.x * inv, a0.y * inv, a1.x * inv, a1.y * inv);
                out_hi[kb] = km_cvt_e4m3x4(b0.x * inv, b0.y * inv, b1.x * inv, b1.y * inv);
            }
            out_sc = sc;
        } else {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) { out_lo[kb] = 0u; out_hi[kb] = 0u; }
            out_sc = 0.f;
        }
    };

    // 3. Process PROJ_IT tiles of 16 rows per warp
#pragma unroll
    for (int it = 0; it < PROJ_IT; ++it) {
        const int rbase = blockIdx.x * PROJ_BM + w * (PROJ_IT * 16) + it * 16;
        if (rbase >= N) break;
        const int r0 = rbase + g_id;
        const int r1 = r0 + 8;

        uint32_t A0[4], A1[4], A2[4], A3[4];
        float qsc0, qsc1;
        quant_row128(r0, A0, A2, qsc0);
        quant_row128(r1, A1, A3, qsc1);

        float d0[4] = {0.f, 0.f, 0.f, 0.f};
        float d1[4] = {0.f, 0.f, 0.f, 0.f};
        float d2[4] = {0.f, 0.f, 0.f, 0.f};
        float d3[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(d0[ng]), "+f"(d1[ng]), "+f"(d2[ng]), "+f"(d3[ng])
                    : "r"(A0[kb]), "r"(A1[kb]), "r"(A2[kb]), "r"(A3[kb]),
                      "r"(Bf[kb][ng].x), "r"(Bf[kb][ng].y));
            }
        }

        if (r0 < N) {
#pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                const int col = ng * 8 + 2 * q;
                const float v0 = d0[ng] * (qsc0 * usc0[ng]);
                const float v1 = d1[ng] * (qsc0 * usc1[ng]);
                *reinterpret_cast<__half2*>(out_f16 + (size_t)r0 * 32 + col) =
                    __floats2half2_rn(v0, v1);
                if (out_bf16) {
                    __nv_bfloat162 bv = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out_bf16 + (size_t)r0 * 32 + col) =
                        *reinterpret_cast<uint32_t*>(&bv);
                }
            }
        }
        if (r1 < N) {
#pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                const int col = ng * 8 + 2 * q;
                const float v0 = d2[ng] * (qsc1 * usc0[ng]);
                const float v1 = d3[ng] * (qsc1 * usc1[ng]);
                *reinterpret_cast<__half2*>(out_f16 + (size_t)r1 * 32 + col) =
                    __floats2half2_rn(v0, v1);
                if (out_bf16) {
                    __nv_bfloat162 bv = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out_bf16 + (size_t)r1 * 32 + col) =
                        *reinterpret_cast<uint32_t*>(&bv);
                }
            }
        }
    }
}

void proj_qk_fp8_launch(
    const void* Q, const void* Uq, void* QU_f16, void* QU_bf16,
    const void* K, const void* Uk, void* KU_f16,
    int H, int N, bool is_bf16, cudaStream_t stream)
{
    dim3 grid(cdiv(N, PROJ_BM), 2 * H);
    if (is_bf16) {
        proj_qk_fp8_kernel<true><<<grid, PROJ_WARPS * 32, 0, stream>>>(
            (const uint16_t*)Q, (const __half*)Uq, (__half*)QU_f16, (uint16_t*)QU_bf16,
            (const uint16_t*)K, (const __half*)Uk, (__half*)KU_f16, H, N);
    } else {
        proj_qk_fp8_kernel<false><<<grid, PROJ_WARPS * 32, 0, stream>>>(
            (const uint16_t*)Q, (const __half*)Uq, (__half*)QU_f16, (uint16_t*)QU_bf16,
            (const uint16_t*)K, (const __half*)Uk, (__half*)KU_f16, H, N);
    }
}

#include "quant_arm4e.cuh"
#include "quant_nvfp4_zp.cuh"
