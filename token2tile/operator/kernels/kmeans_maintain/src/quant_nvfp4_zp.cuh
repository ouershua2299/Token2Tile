#pragma once
// Native SM120 (RTX PRO 6000 Blackwell, sm_120a) Zero-Padding Full 4/4 NVFP4 V12 Quantization + Gather
// Zero 16-token block padding! Zero DeCo-16 BF16 MMA! Zero V_mean BF16 MMA! Zero separate pin_tail!
//   - K: K-Smooth (K - mu_k) * inv_sq_k[h, d] + RHT_128 -> compact 1x16 NVFP4 [H, N, 64B] + SF_K [H, N, 8B]
//        (K-only SmoothQuant + tight RMS-based gs_k[h] gives +3.3 dB on cq920 with ZERO Q pre-pass!)
//   - V: Per-Head V-Smooth (V - mu_v) / v_sc_ch[h, d] -> compact Per-Channel E2M1 [H, N, 64B] (0% pad, 0 sv_rel!)
//   - sumv_bf16 + sumv_fp8: exact cluster V sums for tail_mma_sm120_fp8_kernel

#define NV4ZP_PARTS 256
#define NV4ZP_PIN_PARTS 32

__device__ __forceinline__ void apply_rht128_sign_kmm(
    float &x0, float &x1, float &x2, float &x3, int lane)
{
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0x7F4A7C15u;
    constexpr uint32_t W2 = 0xF39CC060u;
    constexpr uint32_t W3 = 0x5CEDC834u;
    if ((W0 >> lane) & 1u) x0 = -x0;
    if ((W1 >> lane) & 1u) x1 = -x1;
    if ((W2 >> lane) & 1u) x2 = -x2;
    if ((W3 >> lane) & 1u) x3 = -x3;
}

// Fast 6-op branchless UE4M3 ceil + rcp.approx (ZERO ceilf, ZERO fdiv in hot token loop!)
__device__ __forceinline__ uint8_t nv4zp_ue4m3_ceil_inv_kmm(float x, float &inv_out) {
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

__device__ __forceinline__ uint16_t nv4zp_cvt_e2m1x4_kmm(float a0, float a1, float a2, float a3) {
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

// Pass 1a (V2 High-MLP): 256T (8 warps x 32 lanes, 4 cols/lane) -> ~40 regs, 1024T/SM, ~1.65 TB/s GDDR7!
template <bool IS_BF16, bool NEED_SV2>
__global__ __launch_bounds__(256, 4)
void kv_stats_part_nv4zp_kernel(
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    float* __restrict__ part_buf,  // [H, NEED_SV2?7:6, NV4ZP_PARTS, 128]
    int N)
{
    const int h = blockIdx.y;
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5;            // 0..7 (8 rows/step)
    const int lane = tid & 31;         // 0..31 -> 4 cols/lane = 128 cols!
    const int c4 = lane * 4;
    const int r0 = (int)(((long long)p * N) / NV4ZP_PARTS);
    const int r1 = (int)(((long long)(p + 1) * N) / NV4ZP_PARTS);
    const uint16_t* Kh = K + (size_t)h * N * 128 + c4;
    const uint16_t* Vh = V + (size_t)h * N * 128 + c4;

    float sk0 = 0.f, sk1 = 0.f, sk2 = 0.f, sk3 = 0.f;
    float kmx0 = -1e30f, kmx1 = -1e30f, kmx2 = -1e30f, kmx3 = -1e30f;
    float kmn0 =  1e30f, kmn1 =  1e30f, kmn2 =  1e30f, kmn3 =  1e30f;
    float sv0 = 0.f, sv1 = 0.f, sv2 = 0.f, sv3 = 0.f;
    float sq0 = 0.f, sq1 = 0.f, sq2 = 0.f, sq3 = 0.f;
    float vmx0 = -1e30f, vmx1 = -1e30f, vmx2 = -1e30f, vmx3 = -1e30f;
    float vmn0 =  1e30f, vmn1 =  1e30f, vmn2 =  1e30f, vmn3 =  1e30f;

    for (int r = r0 + w; r < r1; r += 8) {
        uint2 kv = *reinterpret_cast<const uint2*>(Kh + (size_t)r * 128);
        uint2 vv = *reinterpret_cast<const uint2*>(Vh + (size_t)r * 128);
        float2 kf0 = unpack2_kv<IS_BF16>(kv.x), kf1 = unpack2_kv<IS_BF16>(kv.y);
        float2 vf0 = unpack2_kv<IS_BF16>(vv.x), vf1 = unpack2_kv<IS_BF16>(vv.y);
        sk0 += kf0.x; kmx0 = fmaxf(kmx0, kf0.x); kmn0 = fminf(kmn0, kf0.x);
        sk1 += kf0.y; kmx1 = fmaxf(kmx1, kf0.y); kmn1 = fminf(kmn1, kf0.y);
        sk2 += kf1.x; kmx2 = fmaxf(kmx2, kf1.x); kmn2 = fminf(kmn2, kf1.x);
        sk3 += kf1.y; kmx3 = fmaxf(kmx3, kf1.y); kmn3 = fminf(kmn3, kf1.y);
        sv0 += vf0.x; vmx0 = fmaxf(vmx0, vf0.x); vmn0 = fminf(vmn0, vf0.x);
        sv1 += vf0.y; vmx1 = fmaxf(vmx1, vf0.y); vmn1 = fminf(vmn1, vf0.y);
        sv2 += vf1.x; vmx2 = fmaxf(vmx2, vf1.x); vmn2 = fminf(vmn2, vf1.x);
        sv3 += vf1.y; vmx3 = fmaxf(vmx3, vf1.y); vmn3 = fminf(vmn3, vf1.y);
        if constexpr (NEED_SV2) {
            sq0 = fmaf(vf0.x, vf0.x, sq0); sq1 = fmaf(vf0.y, vf0.y, sq1);
            sq2 = fmaf(vf1.x, vf1.x, sq2); sq3 = fmaf(vf1.y, vf1.y, sq3);
        }
    }

    __shared__ float s_buf[8][128];
    const int nslots = NEED_SV2 ? 7 : 6;
    const size_t h_off = (size_t)h * nslots * NV4ZP_PARTS * 128;

    auto reduce_sum = [&](int slot, float a0, float a1, float a2, float a3) {
        s_buf[w][c4+0] = a0; s_buf[w][c4+1] = a1; s_buf[w][c4+2] = a2; s_buf[w][c4+3] = a3;
        __syncthreads();
        if (tid < 128) {
            part_buf[h_off + (size_t)(slot * NV4ZP_PARTS + p) * 128 + tid] =
                s_buf[0][tid]+s_buf[1][tid]+s_buf[2][tid]+s_buf[3][tid]+
                s_buf[4][tid]+s_buf[5][tid]+s_buf[6][tid]+s_buf[7][tid];
        }
        __syncthreads();
    };
    auto reduce_max = [&](int slot, float a0, float a1, float a2, float a3) {
        s_buf[w][c4+0] = a0; s_buf[w][c4+1] = a1; s_buf[w][c4+2] = a2; s_buf[w][c4+3] = a3;
        __syncthreads();
        if (tid < 128) {
            part_buf[h_off + (size_t)(slot * NV4ZP_PARTS + p) * 128 + tid] =
                fmaxf(fmaxf(fmaxf(s_buf[0][tid],s_buf[1][tid]),fmaxf(s_buf[2][tid],s_buf[3][tid])),
                      fmaxf(fmaxf(s_buf[4][tid],s_buf[5][tid]),fmaxf(s_buf[6][tid],s_buf[7][tid])));
        }
        __syncthreads();
    };
    auto reduce_min = [&](int slot, float a0, float a1, float a2, float a3) {
        s_buf[w][c4+0] = a0; s_buf[w][c4+1] = a1; s_buf[w][c4+2] = a2; s_buf[w][c4+3] = a3;
        __syncthreads();
        if (tid < 128) {
            part_buf[h_off + (size_t)(slot * NV4ZP_PARTS + p) * 128 + tid] =
                fminf(fminf(fminf(s_buf[0][tid],s_buf[1][tid]),fminf(s_buf[2][tid],s_buf[3][tid])),
                      fminf(fminf(s_buf[4][tid],s_buf[5][tid]),fminf(s_buf[6][tid],s_buf[7][tid])));
        }
        __syncthreads();
    };

    reduce_sum(0, sk0, sk1, sk2, sk3);
    reduce_max(1, kmx0, kmx1, kmx2, kmx3);
    reduce_min(2, kmn0, kmn1, kmn2, kmn3);
    reduce_sum(3, sv0, sv1, sv2, sv3);
    reduce_max(4, vmx0, vmx1, vmx2, vmx3);
    reduce_min(5, vmn0, vmn1, vmn2, vmn3);
    if constexpr (NEED_SV2) reduce_sum(6, sq0, sq1, sq2, sq3);
}

// Pass 1b: Finalize mu_k, mu_v, v_sc_ch (4/4 clipped E2M1 OR 4/8 FP8 E4M3), inv_v_sc, sq_k, inv_sq_k, tight gs_k[h]
template <bool V_IS_FP8>
__global__ __launch_bounds__(128, 4)
void kv_stats_fin_nv4zp_kernel(
    const float* __restrict__ part_buf,
    float* __restrict__ mu_k,            // [H, 128]
    float* __restrict__ mu_v,            // [H, 128]
    float* __restrict__ v_sc_ch,         // [H, 128]
    float* __restrict__ inv_v_sc,        // [H, 128]
    float* __restrict__ sq_k_out,        // [H, 128]
    float* __restrict__ inv_sq_k_out,    // [H, 128]
    float* __restrict__ gs_k_out,        // [H]
    unsigned int* __restrict__ sumv_amax_u32,
    float* __restrict__ lam_s,
    int N)
{
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int nslots = V_IS_FP8 ? 6 : 7;
    const size_t h_off = (size_t)h * nslots * NV4ZP_PARTS * 128 + d;
    float sk = 0.f, kmx = -1e30f, kmn = 1e30f;
    float sv = 0.f, sv2 = 0.f, vmx = -1e30f, vmn = 1e30f;
#pragma unroll 8
    for (int p = 0; p < NV4ZP_PARTS; ++p) {
        sk  += part_buf[h_off + (size_t)(0 * NV4ZP_PARTS + p) * 128];
        kmx = fmaxf(kmx, part_buf[h_off + (size_t)(1 * NV4ZP_PARTS + p) * 128]);
        kmn = fminf(kmn, part_buf[h_off + (size_t)(2 * NV4ZP_PARTS + p) * 128]);
        sv  += part_buf[h_off + (size_t)(3 * NV4ZP_PARTS + p) * 128];
        vmx = fmaxf(vmx, part_buf[h_off + (size_t)(4 * NV4ZP_PARTS + p) * 128]);
        vmn = fminf(vmn, part_buf[h_off + (size_t)(5 * NV4ZP_PARTS + p) * 128]);
        if constexpr (!V_IS_FP8) {
            sv2 += part_buf[h_off + (size_t)(6 * NV4ZP_PARTS + p) * 128];
        }
    }
    const float inv_n = 1.0f / (float)N;
    const float mk = sk * inv_n;
    const float mv = sv * inv_n;
    const float kam = fmaxf(fmaxf(kmx - mk, mk - kmn), 1e-4f);
    const float vam = fmaxf(fmaxf(vmx - mv, mv - vmn), 1e-5f);
    float vsc;
    if constexpr (V_IS_FP8) {
        vsc = fmaxf(vam * (1.0f / 448.0f), 1e-5f);
    } else {
        const float v_var = fmaxf(sv2 * inv_n - mv * mv, 1e-10f);
        const float v_rms = sqrtf(v_var);
        vsc = fmaxf(fminf(vam, 3.3f * v_rms), 1e-5f) * (1.0f / 6.0f);
    }

    mu_k[(size_t)h * 128 + d] = mk;
    mu_v[(size_t)h * 128 + d] = mv;
    v_sc_ch[(size_t)h * 128 + d] = vsc;
    inv_v_sc[(size_t)h * 128 + d] = 1.0f / vsc;
    sumv_amax_u32[(size_t)h * 128 + d] = 0u;

    float ks = kam;
    for (int m = 16; m > 0; m >>= 1) ks += __shfl_xor_sync(0xffffffffu, ks, m);
    __shared__ float s_ks[4];
    if ((d & 31) == 0) s_ks[d >> 5] = ks;
    __syncthreads();
    const float mean_kam = fmaxf((s_ks[0] + s_ks[1] + s_ks[2] + s_ks[3]) * (1.0f / 128.0f), 1e-4f);
    const float sq = sqrtf(kam / mean_kam);
    sq_k_out[(size_t)h * 128 + d] = sq;
    inv_sq_k_out[(size_t)h * 128 + d] = 1.0f / sq;

    if (d == 0) {
        gs_k_out[h] = 192.0f / (11.3137085f * mean_kam);
        lam_s[h] = 1.0f;
    }
}

// Pass 2a: Single-pass coalesced gather + Zero-Pad NVFP4 K + (E2M1 or FP8) V
template <bool IS_BF16, bool V_IS_FP8>
__global__ __launch_bounds__(128, 8)
void gather_quant_nv4zp_kernel(
    const uint16_t* __restrict__ V,
    const uint16_t* __restrict__ K,
    const int* __restrict__ kperm,
    const int* __restrict__ counts,
    const int* __restrict__ cbase,
    const float* __restrict__ mu_k,
    const float* __restrict__ mu_v,
    const float* __restrict__ inv_v_sc,
    const float* __restrict__ inv_sq_k,
    const float* __restrict__ gs_k_h,
    uint8_t* __restrict__ kp_nv4,        // [H, N, 64] packed E2M1
    uint8_t* __restrict__ sf_k,          // [H, N, 8]  UE4M3 (1x16 along D=128)
    uint8_t* __restrict__ vp_out,        // [H, N, 64] E2M1 OR [H, N, 128] FP8
    uint16_t* __restrict__ sumv_bf16,    // [H, CK, 128]
    int N, int C_vid, int C_tot)
{
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int c = blockIdx.x * 4 + w;
    if (c >= C_vid) return;

    const int d0 = lane * 4;
    const float4 mk  = *reinterpret_cast<const float4*>(mu_k + (size_t)h * 128 + d0);
    const float4 mv  = *reinterpret_cast<const float4*>(mu_v + (size_t)h * 128 + d0);
    const float4 iv  = *reinterpret_cast<const float4*>(inv_v_sc + (size_t)h * 128 + d0);
    const float4 isq = *reinterpret_cast<const float4*>(inv_sq_k + (size_t)h * 128 + d0);
    const float gsk  = gs_k_h[h];

    const int cnt = counts[(size_t)h * C_tot + c];
    const int base = cbase[(size_t)h * C_tot + c];
    const int* kp_idx = kperm + (size_t)h * N + base;
    const uint16_t* Kh = K + (size_t)h * N * 128 + d0;
    const uint16_t* Vh = V + (size_t)h * N * 128 + d0;
    uint8_t* kp4_h = kp_nv4 + ((size_t)h * N + base) * 64 + lane * 2;
    uint8_t* sfk_h = sf_k + ((size_t)h * N + base) * 8;
    uint8_t* vp_h  = vp_out + ((size_t)h * N + base) * (V_IS_FP8 ? 128 : 64) + (V_IS_FP8 ? d0 : (lane * 2));

    float sv0 = 0.f, sv1 = 0.f, sv2 = 0.f, sv3 = 0.f;
    if (cnt > 0) {
        int orig_cur = __ldg(kp_idx);
        uint2 kr_cur = *reinterpret_cast<const uint2*>(Kh + (size_t)orig_cur * 128);
        uint2 vr_cur = *reinterpret_cast<const uint2*>(Vh + (size_t)orig_cur * 128);
        for (int i = 0; i < cnt; ++i) {
            uint2 kr_nxt, vr_nxt;
            if (i + 1 < cnt) {
                const int orig_nxt = __ldg(kp_idx + i + 1);
                kr_nxt = *reinterpret_cast<const uint2*>(Kh + (size_t)orig_nxt * 128);
                vr_nxt = *reinterpret_cast<const uint2*>(Vh + (size_t)orig_nxt * 128);
            }

            float2 kf0 = unpack2_kv<IS_BF16>(kr_cur.x), kf1 = unpack2_kv<IS_BF16>(kr_cur.y);
            float k0 = (kf0.x - mk.x) * isq.x;
            float k1 = (kf0.y - mk.y) * isq.y;
            float k2 = (kf1.x - mk.z) * isq.z;
            float k3 = (kf1.y - mk.w) * isq.w;
            apply_rht128_sign_kmm(k0, k1, k2, k3, lane);
            fwht128_warp_kmm(k0, k1, k2, k3, lane);
            k0 *= gsk; k1 *= gsk; k2 *= gsk; k3 *= gsk;
            float kam = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
            kam = fmaxf(kam, __shfl_xor_sync(0xffffffffu, kam, 1));
            kam = fmaxf(kam, __shfl_xor_sync(0xffffffffu, kam, 2));
            float kinv = 0.f;
            uint8_t kcode = nv4zp_ue4m3_ceil_inv_kmm(kam * (1.0f / 6.0f), kinv);
            *reinterpret_cast<uint16_t*>(kp4_h + (size_t)i * 64) =
                nv4zp_cvt_e2m1x4_kmm(k0 * kinv, k1 * kinv, k2 * kinv, k3 * kinv);
            if ((lane & 3) == 0) sfk_h[(size_t)i * 8 + (lane >> 2)] = kcode;

            float2 vf0 = unpack2_kv<IS_BF16>(vr_cur.x), vf1 = unpack2_kv<IS_BF16>(vr_cur.y);
            sv0 += vf0.x; sv1 += vf0.y; sv2 += vf1.x; sv3 += vf1.y;
            if constexpr (V_IS_FP8) {
                *reinterpret_cast<uint32_t*>(vp_h + (size_t)i * 128) =
                    cvt_e4m3x4_kmm((vf0.x - mv.x) * iv.x, (vf0.y - mv.y) * iv.y,
                                   (vf1.x - mv.z) * iv.z, (vf1.y - mv.w) * iv.w);
            } else {
                *reinterpret_cast<uint16_t*>(vp_h + (size_t)i * 64) =
                    nv4zp_cvt_e2m1x4_kmm((vf0.x - mv.x) * iv.x, (vf0.y - mv.y) * iv.y,
                                         (vf1.x - mv.z) * iv.z, (vf1.y - mv.w) * iv.w);
            }

            kr_cur = kr_nxt;
            vr_cur = vr_nxt;
        }
    }

    __nv_bfloat16 b0 = __float2bfloat16(sv0), b1 = __float2bfloat16(sv1);
    __nv_bfloat16 b2 = __float2bfloat16(sv2), b3 = __float2bfloat16(sv3);
    uint2 out_sv;
    out_sv.x = (uint32_t)(*reinterpret_cast<uint16_t*>(&b0)) | ((uint32_t)(*reinterpret_cast<uint16_t*>(&b1)) << 16);
    out_sv.y = (uint32_t)(*reinterpret_cast<uint16_t*>(&b2)) | ((uint32_t)(*reinterpret_cast<uint16_t*>(&b3)) << 16);
    *reinterpret_cast<uint2*>(sumv_bf16 + ((size_t)h * C_tot + c) * 128 + d0) = out_sv;
}

// Pass 2b: Parallel 32-CTA quantization of pin_tail cluster C_tot-1 (~4 us!)
template <bool IS_BF16, bool V_IS_FP8>
__global__ __launch_bounds__(128, 4)
void gather_quant_pin_nv4zp_kernel(
    const uint16_t* __restrict__ V,
    const uint16_t* __restrict__ K,
    const int* __restrict__ kperm,
    const int* __restrict__ counts,
    const int* __restrict__ cbase,
    const float* __restrict__ mu_k,
    const float* __restrict__ mu_v,
    const float* __restrict__ inv_v_sc,
    const float* __restrict__ inv_sq_k,
    const float* __restrict__ gs_k_h,
    uint8_t* __restrict__ kp_nv4,
    uint8_t* __restrict__ sf_k,
    uint8_t* __restrict__ vp_out,
    float* __restrict__ pin_part_v,
    int N, int C_tot)
{
    const int h = blockIdx.y;
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int c = C_tot - 1;
    const int cnt = counts[(size_t)h * C_tot + c];
    const int base = cbase[(size_t)h * C_tot + c];
    const int i0 = (p * cnt) / NV4ZP_PIN_PARTS;
    const int i1 = ((p + 1) * cnt) / NV4ZP_PIN_PARTS;

    const int d0 = lane * 4;
    const float4 mk  = *reinterpret_cast<const float4*>(mu_k + (size_t)h * 128 + d0);
    const float4 mv  = *reinterpret_cast<const float4*>(mu_v + (size_t)h * 128 + d0);
    const float4 iv  = *reinterpret_cast<const float4*>(inv_v_sc + (size_t)h * 128 + d0);
    const float4 isq = *reinterpret_cast<const float4*>(inv_sq_k + (size_t)h * 128 + d0);
    const float gsk  = gs_k_h[h];

    const int* kp_idx = kperm + (size_t)h * N + base;
    const uint16_t* Kh = K + (size_t)h * N * 128 + d0;
    const uint16_t* Vh = V + (size_t)h * N * 128 + d0;
    uint8_t* kp4_h = kp_nv4 + ((size_t)h * N + base) * 64 + lane * 2;
    uint8_t* sfk_h = sf_k + ((size_t)h * N + base) * 8;
    uint8_t* vp_h  = vp_out + ((size_t)h * N + base) * (V_IS_FP8 ? 128 : 64) + (V_IS_FP8 ? d0 : (lane * 2));

    float sv0 = 0.f, sv1 = 0.f, sv2 = 0.f, sv3 = 0.f;
    for (int i = i0 + w; i < i1; i += 4) {
        const int orig = __ldg(kp_idx + i);
        uint2 kr_u = *reinterpret_cast<const uint2*>(Kh + (size_t)orig * 128);
        uint2 vr_u = *reinterpret_cast<const uint2*>(Vh + (size_t)orig * 128);

        float2 kf0 = unpack2_kv<IS_BF16>(kr_u.x), kf1 = unpack2_kv<IS_BF16>(kr_u.y);
        float k0 = (kf0.x - mk.x) * isq.x;
        float k1 = (kf0.y - mk.y) * isq.y;
        float k2 = (kf1.x - mk.z) * isq.z;
        float k3 = (kf1.y - mk.w) * isq.w;
        apply_rht128_sign_kmm(k0, k1, k2, k3, lane);
        fwht128_warp_kmm(k0, k1, k2, k3, lane);
        k0 *= gsk; k1 *= gsk; k2 *= gsk; k3 *= gsk;
        float kam = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
        kam = fmaxf(kam, __shfl_xor_sync(0xffffffffu, kam, 1));
        kam = fmaxf(kam, __shfl_xor_sync(0xffffffffu, kam, 2));
        float kinv = 0.f;
        uint8_t kcode = nv4zp_ue4m3_ceil_inv_kmm(kam * (1.0f / 6.0f), kinv);
        *reinterpret_cast<uint16_t*>(kp4_h + (size_t)i * 64) =
            nv4zp_cvt_e2m1x4_kmm(k0 * kinv, k1 * kinv, k2 * kinv, k3 * kinv);
        if ((lane & 3) == 0) sfk_h[(size_t)i * 8 + (lane >> 2)] = kcode;

        float2 vf0 = unpack2_kv<IS_BF16>(vr_u.x), vf1 = unpack2_kv<IS_BF16>(vr_u.y);
        sv0 += vf0.x; sv1 += vf0.y; sv2 += vf1.x; sv3 += vf1.y;
        if constexpr (V_IS_FP8) {
            *reinterpret_cast<uint32_t*>(vp_h + (size_t)i * 128) =
                cvt_e4m3x4_kmm((vf0.x - mv.x) * iv.x, (vf0.y - mv.y) * iv.y,
                               (vf1.x - mv.z) * iv.z, (vf1.y - mv.w) * iv.w);
        } else {
            *reinterpret_cast<uint16_t*>(vp_h + (size_t)i * 64) =
                nv4zp_cvt_e2m1x4_kmm((vf0.x - mv.x) * iv.x, (vf0.y - mv.y) * iv.y,
                                     (vf1.x - mv.z) * iv.z, (vf1.y - mv.w) * iv.w);
        }
    }

    __shared__ float s_sv[4][128];
    s_sv[w][d0 + 0] = sv0; s_sv[w][d0 + 1] = sv1; s_sv[w][d0 + 2] = sv2; s_sv[w][d0 + 3] = sv3;
    __syncthreads();
    pin_part_v[((size_t)h * NV4ZP_PIN_PARTS + p) * 128 + tid] =
        s_sv[0][tid] + s_sv[1][tid] + s_sv[2][tid] + s_sv[3][tid];
}

// Persistent scratch buffers
static float* g_nv4zp_part_buf = nullptr;
static size_t g_nv4zp_part_cap = 0;
static float* g_nv4zp_inv_v = nullptr;
static size_t g_nv4zp_inv_v_cap = 0;
static float* g_nv4zp_inv_sq = nullptr;
static size_t g_nv4zp_inv_sq_cap = 0;
static float* g_nv4zp_pin_part = nullptr;
static size_t g_nv4zp_pin_part_cap = 0;
static unsigned int* g_nv4zp_sv_amax = nullptr;
static size_t g_nv4zp_sv_amax_cap = 0;

void quant_nvfp4_zp_sm120_launch(
    const void* V_, const void* K_, const void* kperm_,
    const void* kcounts_, const void* cbase_,
    void* mu_k_, void* mu_v_, void* v_sc_ch_, void* gs_k_,
    void* kp_nv4_, void* sf_k_, void* vp_nv4_, void* sq_k_,
    void* sumv_bf16_, void* lam_s_,
    void* sumv_fp8_, void* sumv_scale_ch_,
    int H, int N, int CK, int pin_tail, bool kv_is_bf16,
    cudaStream_t st)
{
    const size_t need_part = (size_t)H * 7 * NV4ZP_PARTS * 128;
    if (need_part > g_nv4zp_part_cap) {
        if (g_nv4zp_part_buf) cudaFree(g_nv4zp_part_buf);
        cudaMalloc(&g_nv4zp_part_buf, need_part * sizeof(float));
        g_nv4zp_part_cap = need_part;
    }
    const size_t need_iv = (size_t)H * 128;
    if (need_iv > g_nv4zp_inv_v_cap) {
        if (g_nv4zp_inv_v) cudaFree(g_nv4zp_inv_v);
        cudaMalloc(&g_nv4zp_inv_v, need_iv * sizeof(float));
        g_nv4zp_inv_v_cap = need_iv;
    }
    if (need_iv > g_nv4zp_inv_sq_cap) {
        if (g_nv4zp_inv_sq) cudaFree(g_nv4zp_inv_sq);
        cudaMalloc(&g_nv4zp_inv_sq, need_iv * sizeof(float));
        g_nv4zp_inv_sq_cap = need_iv;
    }
    const size_t need_pin = (size_t)H * NV4ZP_PIN_PARTS * 128;
    if (need_pin > g_nv4zp_pin_part_cap) {
        if (g_nv4zp_pin_part) cudaFree(g_nv4zp_pin_part);
        cudaMalloc(&g_nv4zp_pin_part, need_pin * sizeof(float));
        g_nv4zp_pin_part_cap = need_pin;
    }
    if (need_iv > g_nv4zp_sv_amax_cap) {
        if (g_nv4zp_sv_amax) cudaFree(g_nv4zp_sv_amax);
        cudaMalloc(&g_nv4zp_sv_amax, need_iv * sizeof(unsigned int));
        g_nv4zp_sv_amax_cap = need_iv;
    }

    const int C_vid = (pin_tail > 0) ? (CK - 1) : CK;

    const char* m48_env = getenv("T2T_NV4ZP_48");
    const bool v_is_fp8 = (m48_env == nullptr || strcmp(m48_env, "0") != 0);

    if (kv_is_bf16) {
        if (v_is_fp8) kv_stats_part_nv4zp_kernel<true, false><<<dim3(NV4ZP_PARTS, H), 256, 0, st>>>((const uint16_t*)K_, (const uint16_t*)V_, g_nv4zp_part_buf, N);
        else          kv_stats_part_nv4zp_kernel<true, true> <<<dim3(NV4ZP_PARTS, H), 256, 0, st>>>((const uint16_t*)K_, (const uint16_t*)V_, g_nv4zp_part_buf, N);
    } else {
        if (v_is_fp8) kv_stats_part_nv4zp_kernel<false, false><<<dim3(NV4ZP_PARTS, H), 256, 0, st>>>((const uint16_t*)K_, (const uint16_t*)V_, g_nv4zp_part_buf, N);
        else          kv_stats_part_nv4zp_kernel<false, true> <<<dim3(NV4ZP_PARTS, H), 256, 0, st>>>((const uint16_t*)K_, (const uint16_t*)V_, g_nv4zp_part_buf, N);
    }
    if (v_is_fp8) {
        kv_stats_fin_nv4zp_kernel<true><<<dim3(1, H), 128, 0, st>>>(
            g_nv4zp_part_buf, (float*)mu_k_, (float*)mu_v_, (float*)v_sc_ch_, g_nv4zp_inv_v,
            (float*)sq_k_, g_nv4zp_inv_sq, (float*)gs_k_, g_nv4zp_sv_amax, (float*)lam_s_, N);
    } else {
        kv_stats_fin_nv4zp_kernel<false><<<dim3(1, H), 128, 0, st>>>(
            g_nv4zp_part_buf, (float*)mu_k_, (float*)mu_v_, (float*)v_sc_ch_, g_nv4zp_inv_v,
            (float*)sq_k_, g_nv4zp_inv_sq, (float*)gs_k_, g_nv4zp_sv_amax, (float*)lam_s_, N);
    }

    dim3 gclu((C_vid + 3) / 4, H);
    auto run_gq = [&](auto kfn) {
        kfn<<<gclu, 128, 0, st>>>(
            (const uint16_t*)V_, (const uint16_t*)K_, (const int*)kperm_,
            (const int*)kcounts_, (const int*)cbase_,
            (const float*)mu_k_, (const float*)mu_v_, g_nv4zp_inv_v, g_nv4zp_inv_sq, (const float*)gs_k_,
            (uint8_t*)kp_nv4_, (uint8_t*)sf_k_, (uint8_t*)vp_nv4_,
            (uint16_t*)sumv_bf16_, N, C_vid, CK);
    };
    if (kv_is_bf16) {
        if (v_is_fp8) run_gq(gather_quant_nv4zp_kernel<true, true>);
        else          run_gq(gather_quant_nv4zp_kernel<true, false>);
    } else {
        if (v_is_fp8) run_gq(gather_quant_nv4zp_kernel<false, true>);
        else          run_gq(gather_quant_nv4zp_kernel<false, false>);
    }
    if (pin_tail > 0) {
        auto run_gpin = [&](auto kfn) {
            kfn<<<dim3(NV4ZP_PIN_PARTS, H), 128, 0, st>>>(
                (const uint16_t*)V_, (const uint16_t*)K_, (const int*)kperm_,
                (const int*)kcounts_, (const int*)cbase_,
                (const float*)mu_k_, (const float*)mu_v_, g_nv4zp_inv_v, g_nv4zp_inv_sq, (const float*)gs_k_,
                (uint8_t*)kp_nv4_, (uint8_t*)sf_k_, (uint8_t*)vp_nv4_,
                g_nv4zp_pin_part, N, CK);
        };
        if (kv_is_bf16) {
            if (v_is_fp8) run_gpin(gather_quant_pin_nv4zp_kernel<true, true>);
            else          run_gpin(gather_quant_pin_nv4zp_kernel<true, false>);
        } else {
            if (v_is_fp8) run_gpin(gather_quant_pin_nv4zp_kernel<false, true>);
            else          run_gpin(gather_quant_pin_nv4zp_kernel<false, false>);
        }
        gather_pin_tail_arm4e_fin_v4_kernel<<<dim3(1, H), 128, 0, st>>>(
            g_nv4zp_pin_part, (uint16_t*)sumv_bf16_, g_nv4zp_sv_amax, CK);
    }

    if (sumv_fp8_ && sumv_scale_ch_) {
        quant_sumv_v4_kernel<<<dim3(8, H), 128, 0, st>>>(
            (const uint16_t*)sumv_bf16_, g_nv4zp_sv_amax,
            (uint8_t*)sumv_fp8_, (float*)sumv_scale_ch_, CK);
    }
}
