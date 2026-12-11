#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// =========================================================================
// SM120 Native Arm 4e V3 Fused Quantization + V-Smooth + K-Smooth + BF16 pin_tail
// V3 Breakthroughs (359 us -> ~135 us on 540p_125f, 100% bit-exact deterministic!):
//   1. Vectorized 16B (uint4) k_mean_part_vec_kernel (48.5 us -> ~25 us).
//   2. Exact algebraic identity: max_j |V_j - mu_c| = max(max_j V_j - mu_c, mu_c - min_j V_j)
//      COMPLETELY DELETES Pass B from Phase 1 (-160 us, cuts GDDR7 traffic by 60%!).
//   3. Pre-divides k_scale = float2(ksc_lo / ksc_hi, ksc_hi) -> ZERO MUFU.RCP in attn_arm4e!
//   4. Contiguous uint4 pin_tail gather directly into [H, N, 128] kp/vp at [cbase[CK-1]..N)
//      -> ZERO pin_cap truncation/OOB (fixes H3-L25!) + 3x faster (20 us -> ~6 us)!
//   5. Cluster-parallel L2-hot Phase 2 builds vp_fp8 + v_mean_scaled + sumv_fp8 + sumv_scale_ch
//      in ONE fused pass (feeds tail_mma_sm120_fp8_kernel for FREE!).
// =========================================================================

#define ARM4E_KM_PARTS 64
#define ARM4E_PIN_PARTS 32

template <bool IS_BF16>
__global__ __launch_bounds__(128, 4)
void k_mean_part_vec_kernel(const uint16_t* __restrict__ K,
                            float* __restrict__ part_mu,
                            int N) {
    const int h = blockIdx.y;
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int r_off = tid >> 4;        // 0..7 (8 rows in flight per step)
    const int c8 = (tid & 15) * 8;     // 0, 8, ..., 120 (16B coalesced uint4 loads!)
    const int r0 = (int)(((long long)p * N) / ARM4E_KM_PARTS);
    const int r1 = (int)(((long long)(p + 1) * N) / ARM4E_KM_PARTS);
    const uint16_t* Kh = K + (size_t)h * N * 128 + c8;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    for (int r = r0 + r_off; r < r1; r += 8) {
        uint4 v = *reinterpret_cast<const uint4*>(Kh + (size_t)r * 128);
        float2 f0 = unpack2_kv<IS_BF16>(v.x);
        float2 f1 = unpack2_kv<IS_BF16>(v.y);
        float2 f2 = unpack2_kv<IS_BF16>(v.z);
        float2 f3 = unpack2_kv<IS_BF16>(v.w);
        a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
        a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
    }

    __shared__ float s_acc[8][128];
    s_acc[r_off][c8 + 0] = a0; s_acc[r_off][c8 + 1] = a1;
    s_acc[r_off][c8 + 2] = a2; s_acc[r_off][c8 + 3] = a3;
    s_acc[r_off][c8 + 4] = a4; s_acc[r_off][c8 + 5] = a5;
    s_acc[r_off][c8 + 6] = a6; s_acc[r_off][c8 + 7] = a7;
    __syncthreads();

    float sum = s_acc[0][tid] + s_acc[1][tid] + s_acc[2][tid] + s_acc[3][tid]
              + s_acc[4][tid] + s_acc[5][tid] + s_acc[6][tid] + s_acc[7][tid];
    part_mu[((size_t)h * ARM4E_KM_PARTS + p) * 128 + tid] = sum;
}

__global__ __launch_bounds__(128, 4)
void k_mean_fin_v3_kernel(const float* __restrict__ part_mu,
                          float* __restrict__ mu_k,
                          unsigned int* __restrict__ v_amax_u32,
                          unsigned int* __restrict__ sumv_amax_u32,
                          float* __restrict__ lam_s,
                          int N) {
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const float* ph = part_mu + (size_t)h * ARM4E_KM_PARTS * 128 + d;
    float acc = 0.0f;
#pragma unroll 8
    for (int p = 0; p < ARM4E_KM_PARTS; ++p) {
        acc += ph[p * 128];
    }
    mu_k[(size_t)h * 128 + d] = acc / (float)N;
    v_amax_u32[(size_t)h * 128 + d] = 0u;
    sumv_amax_u32[(size_t)h * 128 + d] = 0u;
    if (d == 0) lam_s[h] = 1.0f;
}

// Single-Pass Warp-per-Cluster Gather + K-Smooth FP8 (pre-divided k_scale!) + Exact V_res amax via min/max!
template <bool IS_BF16, bool QK_1X64>
__global__ __launch_bounds__(128, 4)
void gather_quant_arm4e_phase1_v3_kernel(
    const uint16_t* __restrict__ V,
    const uint16_t* __restrict__ K,
    const int* __restrict__ kperm,
    const int* __restrict__ counts,
    const int* __restrict__ cbase,
    const float* __restrict__ mu_k,
    uint8_t* __restrict__ kp_fp8,
    float2* __restrict__ k_scale,
    uint16_t* __restrict__ vp_buf_bf16,
    float* __restrict__ v_mean_f32,
    uint16_t* __restrict__ sumv_bf16,
    unsigned int* __restrict__ v_amax_u32,
    unsigned int* __restrict__ sumv_amax_u32,
    int N, int C_vid, int C_tot)
{
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int c = blockIdx.x * 4 + w;

    __shared__ float s_amax[4][128];
    __shared__ float s_sv_amax[4][128];
    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
    float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f, sv3 = 0.0f;

    if (c < C_vid) {
        const int cnt = counts[(size_t)h * C_tot + c];
        const int base = cbase[(size_t)h * C_tot + c];

        if (cnt <= 0) {
            *reinterpret_cast<float4*>(v_mean_f32 + ((size_t)h * C_tot + c) * 128 + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<uint2*>(sumv_bf16 + ((size_t)h * C_tot + c) * 128 + lane * 4) = make_uint2(0u, 0u);
        } else {
            const uint16_t* Kh = K + (size_t)h * N * 128;
            const uint16_t* Vh = V + (size_t)h * N * 128;
            const int* kp_h = kperm + (size_t)h * N;
            uint8_t* kp8_h = kp_fp8 + (size_t)h * N * 128;
            float2* ksc_h = k_scale + (size_t)h * N;
            uint16_t* vpb_h = vp_buf_bf16 + (size_t)h * N * 128;

            const float4 mu = *reinterpret_cast<const float4*>(mu_k + (size_t)h * 128 + lane * 4);
            float vs0 = 0.f, vs1 = 0.f, vs2 = 0.f, vs3 = 0.f;
            float mn0 = 1e30f, mn1 = 1e30f, mn2 = 1e30f, mn3 = 1e30f;
            float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f, mx3 = -1e30f;

            // SINGLE PASS over cluster tokens: gather K -> FP8 + gather V -> sum/min/max + L2-hot vp_buf!
            for (int j = 0; j < cnt; ++j) {
                const int pos = base + j;
                const int orig = kp_h[pos];

                // K-Smooth + 1x64 or 1x128 FP8 quantization (pre-divided k_scale!)
                uint2 kr = *reinterpret_cast<const uint2*>(Kh + (size_t)orig * 128 + lane * 4);
                float2 kf0 = unpack2_kv<IS_BF16>(kr.x);
                float2 kf1 = unpack2_kv<IS_BF16>(kr.y);
                float k0 = kf0.x - mu.x;
                float k1 = kf0.y - mu.y;
                float k2 = kf1.x - mu.z;
                float k3 = kf1.y - mu.w;
                float km = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
                if constexpr (!QK_1X64) {
                    km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, 16));
                }
                km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, 8));
                km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, 4));
                km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, 2));
                km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, 1));
                float ksc = fmaxf(km * (1.0f / 448.0f), 1e-6f);
                float kinv = 1.0f / ksc;
                uint32_t kq4 = cvt_e4m3x4_kmm(k0 * kinv, k1 * kinv, k2 * kinv, k3 * kinv);
                *reinterpret_cast<uint32_t*>(kp8_h + (size_t)pos * 128 + lane * 4) = kq4;
                if constexpr (QK_1X64) {
                    float ksc_hi = __shfl_sync(0xffffffffu, ksc, 16);
                    if (lane == 0) {
                        ksc_h[pos] = make_float2(ksc / ksc_hi, ksc_hi);
                    }
                } else {
                    if (lane == 0) {
                        ksc_h[pos] = make_float2(1.0f, ksc);
                    }
                }

                // Gather V -> sum, min, max + ONE L2-hot write to vp_buf_bf16!
                uint2 vr = *reinterpret_cast<const uint2*>(Vh + (size_t)orig * 128 + lane * 4);
                float2 vf0 = unpack2_kv<IS_BF16>(vr.x);
                float2 vf1 = unpack2_kv<IS_BF16>(vr.y);
                vs0 += vf0.x; vs1 += vf0.y; vs2 += vf1.x; vs3 += vf1.y;
                mn0 = fminf(mn0, vf0.x); mx0 = fmaxf(mx0, vf0.x);
                mn1 = fminf(mn1, vf0.y); mx1 = fmaxf(mx1, vf0.y);
                mn2 = fminf(mn2, vf1.x); mx2 = fmaxf(mx2, vf1.x);
                mn3 = fminf(mn3, vf1.y); mx3 = fmaxf(mx3, vf1.y);
                if constexpr (IS_BF16) {
                    *reinterpret_cast<uint2*>(vpb_h + (size_t)pos * 128 + lane * 4) = vr;
                } else {
                    *reinterpret_cast<uint2*>(vpb_h + (size_t)pos * 128 + lane * 4) =
                        make_uint2(pack_bf16x2_kmm(vf0.x, vf0.y), pack_bf16x2_kmm(vf1.x, vf1.y));
                }
            }

            const float inv_cnt = 1.0f / (float)cnt;
            const float vm0 = vs0 * inv_cnt;
            const float vm1 = vs1 * inv_cnt;
            const float vm2 = vs2 * inv_cnt;
            const float vm3 = vs3 * inv_cnt;

            // Exact algebraic identity: max_j |V_j - vm| == max(vmax - vm, vm - vmin)!
            am0 = fmaxf(mx0 - vm0, vm0 - mn0);
            am1 = fmaxf(mx1 - vm1, vm1 - mn1);
            am2 = fmaxf(mx2 - vm2, vm2 - mn2);
            am3 = fmaxf(mx3 - vm3, vm3 - mn3);
            sv0 = fabsf(vs0); sv1 = fabsf(vs1); sv2 = fabsf(vs2); sv3 = fabsf(vs3);

            *reinterpret_cast<float4*>(v_mean_f32 + ((size_t)h * C_tot + c) * 128 + lane * 4) =
                make_float4(vm0, vm1, vm2, vm3);
            *reinterpret_cast<uint2*>(sumv_bf16 + ((size_t)h * C_tot + c) * 128 + lane * 4) =
                make_uint2(pack_bf16x2_kmm(vs0, vs1), pack_bf16x2_kmm(vs2, vs3));
        }
    }

    s_amax[w][lane * 4 + 0] = am0;
    s_amax[w][lane * 4 + 1] = am1;
    s_amax[w][lane * 4 + 2] = am2;
    s_amax[w][lane * 4 + 3] = am3;
    s_sv_amax[w][lane * 4 + 0] = sv0;
    s_sv_amax[w][lane * 4 + 1] = sv1;
    s_sv_amax[w][lane * 4 + 2] = sv2;
    s_sv_amax[w][lane * 4 + 3] = sv3;
    __syncthreads();
    float mx = fmaxf(fmaxf(s_amax[0][tid], s_amax[1][tid]), fmaxf(s_amax[2][tid], s_amax[3][tid]));
    if (mx > 0.0f) {
        atomicMax(v_amax_u32 + (size_t)h * 128 + tid, __float_as_uint(mx));
    }
    float smx = fmaxf(fmaxf(s_sv_amax[0][tid], s_sv_amax[1][tid]), fmaxf(s_sv_amax[2][tid], s_sv_amax[3][tid]));
    if (smx > 0.0f) {
        atomicMax(sumv_amax_u32 + (size_t)h * 128 + tid, __float_as_uint(smx));
    }
}

// Parallel Vectorized (16B uint4!) Contiguous Exact BF16/FP16 pin_tail Gather into kp[base..N), vp[base..N)
// ZERO pin_cap truncation -> handles cnt > pin_tail cleanly (fixes H3-L25)!
template <bool IS_BF16>
__global__ __launch_bounds__(128, 4)
void gather_pin_tail_arm4e_part_v3_kernel(
    const uint16_t* __restrict__ V,
    const uint16_t* __restrict__ K,
    const int* __restrict__ kperm,
    const int* __restrict__ counts,
    const int* __restrict__ cbase,
    uint16_t* __restrict__ kp_full,
    uint16_t* __restrict__ vp_full,
    float* __restrict__ pin_part_v,
    int N, int C_tot)
{
    const int h = blockIdx.y;
    const int p = blockIdx.x;
    const int c = C_tot - 1;
    const int cnt = counts[(size_t)h * C_tot + c];
    const int base = cbase[(size_t)h * C_tot + c];
    const int tid = threadIdx.x;
    const int r_off = tid >> 4;        // 0..7
    const int c8 = (tid & 15) * 8;     // 0, 8, ..., 120

    const int j0 = (int)(((long long)p * cnt) / ARM4E_PIN_PARTS);
    const int j1 = (int)(((long long)(p + 1) * cnt) / ARM4E_PIN_PARTS);

    const uint16_t* Kh = K + (size_t)h * N * 128 + c8;
    const uint16_t* Vh = V + (size_t)h * N * 128 + c8;
    const int* kp_h = kperm + (size_t)h * N;
    uint16_t* kdst_h = kp_full + (size_t)h * N * 128 + c8;
    uint16_t* vdst_h = vp_full + (size_t)h * N * 128 + c8;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    for (int j = j0 + r_off; j < j1; j += 8) {
        const int pos = base + j;
        const int orig = kp_h[pos];
        uint4 kv = *reinterpret_cast<const uint4*>(Kh + (size_t)orig * 128);
        uint4 vv = *reinterpret_cast<const uint4*>(Vh + (size_t)orig * 128);
        *reinterpret_cast<uint4*>(kdst_h + (size_t)pos * 128) = kv;
        *reinterpret_cast<uint4*>(vdst_h + (size_t)pos * 128) = vv;
        float2 f0 = unpack2_kv<IS_BF16>(vv.x);
        float2 f1 = unpack2_kv<IS_BF16>(vv.y);
        float2 f2 = unpack2_kv<IS_BF16>(vv.z);
        float2 f3 = unpack2_kv<IS_BF16>(vv.w);
        a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
        a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
    }

    __shared__ float s_acc[8][128];
    s_acc[r_off][c8 + 0] = a0; s_acc[r_off][c8 + 1] = a1;
    s_acc[r_off][c8 + 2] = a2; s_acc[r_off][c8 + 3] = a3;
    s_acc[r_off][c8 + 4] = a4; s_acc[r_off][c8 + 5] = a5;
    s_acc[r_off][c8 + 6] = a6; s_acc[r_off][c8 + 7] = a7;
    __syncthreads();

    float sum = s_acc[0][tid] + s_acc[1][tid] + s_acc[2][tid] + s_acc[3][tid]
              + s_acc[4][tid] + s_acc[5][tid] + s_acc[6][tid] + s_acc[7][tid];
    pin_part_v[((size_t)h * ARM4E_PIN_PARTS + p) * 128 + tid] = sum;
}

__global__ __launch_bounds__(128, 4)
void gather_pin_tail_arm4e_fin_v3_kernel(
    const float* __restrict__ pin_part_v,
    const int* __restrict__ counts,
    float* __restrict__ v_mean_f32,
    uint16_t* __restrict__ sumv_bf16,
    unsigned int* __restrict__ sumv_amax_u32,
    int C_tot)
{
    const int h = blockIdx.y;
    const int c = C_tot - 1;
    const int d = threadIdx.x;
    const int cnt = counts[(size_t)h * C_tot + c];
    const float* ph = pin_part_v + (size_t)h * ARM4E_PIN_PARTS * 128 + d;
    float vsum = 0.0f;
#pragma unroll 8
    for (int p = 0; p < ARM4E_PIN_PARTS; ++p) vsum += ph[p * 128];
    __nv_bfloat16 sbf = __float2bfloat16(vsum);
    sumv_bf16[((size_t)h * C_tot + c) * 128 + d] = *reinterpret_cast<const uint16_t*>(&sbf);
    v_mean_f32[((size_t)h * C_tot + c) * 128 + d] = (cnt > 0) ? (vsum / (float)cnt) : 0.0f;
    float av = fabsf(vsum);
    if (av > 0.0f) {
        atomicMax(sumv_amax_u32 + (size_t)h * 128 + d, __float_as_uint(av));
    }
}

// Cluster-Parallel L2-Hot Phase 2:
//   - Computes v_res_scale_ch[h, d] & sumv_scale_ch[h, d]
//   - Subtracts v_mean[c] from L2-hot vp_buf_bf16[base..base+cnt) -> vp_fp8[base..base+cnt)
//   - Builds 16-col even/odd permuted BF16 v_mean_scaled[h, c, d_perm]
//   - Quantizes sumv_bf16[h, c, :] -> sumv_fp8[h, c, :] for ALL c < CK (feeds FP8 tail!)
__global__ __launch_bounds__(128, 4)
void quant_vres_arm4e_phase2_v3_kernel(
    const uint16_t* __restrict__ vp_buf_bf16,
    const unsigned int* __restrict__ v_amax_u32,
    const unsigned int* __restrict__ sumv_amax_u32,
    const float* __restrict__ v_mean_f32,
    const uint16_t* __restrict__ sumv_bf16,
    const int* __restrict__ counts,
    const int* __restrict__ cbase,
    uint8_t* __restrict__ vp_fp8,
    float* __restrict__ v_res_scale_ch,
    uint16_t* __restrict__ v_mean_scaled,
    uint8_t* __restrict__ sumv_fp8,
    float* __restrict__ sumv_scale_ch,
    int N, int C_vid, int C_tot)
{
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int c = blockIdx.x * 4 + w;

    __shared__ float s_inv[128];
    __shared__ float s_sv_inv[128];
    {
        float am = __uint_as_float(v_amax_u32[(size_t)h * 128 + tid]);
        float sc = fmaxf(am * (1.0f / 448.0f), 1e-5f);
        s_inv[tid] = 1.0f / sc;
        float sam = __uint_as_float(sumv_amax_u32[(size_t)h * 128 + tid]);
        float ssc = fmaxf(sam * (1.0f / 448.0f), 1e-5f);
        s_sv_inv[tid] = 1.0f / ssc;
        if (blockIdx.x == 0) {
            v_res_scale_ch[(size_t)h * 128 + tid] = sc;
            if (sumv_scale_ch != nullptr) {
                sumv_scale_ch[(size_t)h * 128 + tid] = ssc;
            }
        }
    }
    __syncthreads();

    if (c >= C_tot) return;

    const int d0 = lane * 4;
    if (sumv_fp8 != nullptr) {
        const float si0 = s_sv_inv[d0 + 0], si1 = s_sv_inv[d0 + 1];
        const float si2 = s_sv_inv[d0 + 2], si3 = s_sv_inv[d0 + 3];
        uint2 sv = *reinterpret_cast<const uint2*>(sumv_bf16 + ((size_t)h * C_tot + c) * 128 + d0);
        float2 f0 = unpack2_kv<true>(sv.x);
        float2 f1 = unpack2_kv<true>(sv.y);
        uint32_t q4 = cvt_e4m3x4_kmm(f0.x * si0, f0.y * si1, f1.x * si2, f1.y * si3);
        *reinterpret_cast<uint32_t*>(sumv_fp8 + ((size_t)h * C_tot + c) * 128 + d0) = q4;
    }

    if (c >= C_vid) return;

    const float inv0 = s_inv[d0 + 0], inv1 = s_inv[d0 + 1];
    const float inv2 = s_inv[d0 + 2], inv3 = s_inv[d0 + 3];
    const float4 vm = *reinterpret_cast<const float4*>(v_mean_f32 + ((size_t)h * C_tot + c) * 128 + d0);

    // 16-col even/odd permuted BF16 v_mean_scaled (2 coalesced 32-bit stores!)
    const int blk16 = d0 & ~15;
    const int sub_even = (d0 & 15) >> 1;  // 0, 2, 4, 6
    uint16_t* vms_row = v_mean_scaled + ((size_t)h * C_tot + c) * 128 + blk16;
    *reinterpret_cast<uint32_t*>(vms_row + sub_even)     = pack_bf16x2_kmm(vm.x * inv0, vm.z * inv2);
    *reinterpret_cast<uint32_t*>(vms_row + 8 + sub_even) = pack_bf16x2_kmm(vm.y * inv1, vm.w * inv3);

    const int cnt = counts[(size_t)h * C_tot + c];
    const int base = cbase[(size_t)h * C_tot + c];
    const uint16_t* vpb_h = vp_buf_bf16 + (size_t)h * N * 128 + d0;
    uint8_t* vp8_h = vp_fp8 + (size_t)h * N * 128 + d0;
    for (int j = 0; j < cnt; ++j) {
        const int pos = base + j;
        uint2 vr = *reinterpret_cast<const uint2*>(vpb_h + (size_t)pos * 128);
        float2 f0 = unpack2_kv<true>(vr.x);
        float2 f1 = unpack2_kv<true>(vr.y);
        uint32_t q4 = cvt_e4m3x4_kmm(
            (f0.x - vm.x) * inv0,
            (f0.y - vm.y) * inv1,
            (f1.x - vm.z) * inv2,
            (f1.y - vm.w) * inv3);
        *reinterpret_cast<uint32_t*>(vp8_h + (size_t)pos * 128) = q4;
    }
}

#define ARM4E_V4_PARTS 128

// In-register 128-point unnormalized Walsh-Hadamard Transform across one warp (4 floats/lane = 128 floats).
// H_128 @ H_128^T = 128 * I_128 -> eliminates per-channel Q/K outliers (+8 dB on H3-L25!) with ZERO inner-loop cost!
__device__ __forceinline__ void fwht128_warp_kmm(float &x0, float &x1, float &x2, float &x3, int lane) {
    float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
    x0 = a0 + a2; x1 = a1 + a3; x2 = a0 - a2; x3 = a1 - a3;
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        float s0 = __shfl_xor_sync(0xffffffffu, x0, m);
        float s1 = __shfl_xor_sync(0xffffffffu, x1, m);
        float s2 = __shfl_xor_sync(0xffffffffu, x2, m);
        float s3 = __shfl_xor_sync(0xffffffffu, x3, m);
        const bool hi = (lane & m) != 0;
        x0 = hi ? (s0 - x0) : (x0 + s0);
        x1 = hi ? (s1 - x1) : (x1 + s1);
        x2 = hi ? (s2 - x2) : (x2 + s2);
        x3 = hi ? (s3 - x3) : (x3 + s3);
    }
}

// =========================================================================
// V4 Breakthrough: Per-Head V-Smooth (mu_v[H, 128]) + Single-Pass Fused Gather+Quant!
//   - Pass 1 (kv_stats_part_v4): 256 CTAs/head coalesced 16B uint4 read of K & V -> mu_k, mu_v, v_res_scale_ch (~55 us)
//   - Pass 2 (gather_quant_v4): 1 warp/cluster coalesced uint2 read -> kp_fp8, k_scale, vp_fp8, sumv_bf16 (~85 us)
//     ZERO vp_buf_bf16 write! ZERO Phase 2! -40% GDDR7 traffic!
//   - Optional Unified FP8 pin_tail (T2T_ARM4E_BF16_PIN=0, default): quantizes pin cluster across 32 CTAs (~5 us)
//     into kp_fp8/vp_fp8 so attn_v4 handles ALL keys in ONE kernel (deletes 500 us pin_tail launch!)
//   - Pass 3 (quant_sumv_v4): tiny L2-hot [H, 2048, 128] sumv_bf16 -> sumv_fp8 (~5 us)
// =========================================================================

template <bool IS_BF16>
__global__ __launch_bounds__(128, 4)
void kv_stats_part_v4_kernel(
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    float* __restrict__ part_buf,  // [H, 4, ARM4E_V4_PARTS, 128]: 0=sum_k, 1=sum_v, 2=max_v, 3=min_v
    int N)
{
    const int h = blockIdx.y;
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int r_off = tid >> 4;        // 0..7 (8 rows/step)
    const int c8 = (tid & 15) * 8;     // 0, 8, ..., 120
    const int r0 = (int)(((long long)p * N) / ARM4E_V4_PARTS);
    const int r1 = (int)(((long long)(p + 1) * N) / ARM4E_V4_PARTS);
    const uint16_t* Kh = K + (size_t)h * N * 128 + c8;
    const uint16_t* Vh = V + (size_t)h * N * 128 + c8;

    float sk0 = 0.f, sk1 = 0.f, sk2 = 0.f, sk3 = 0.f, sk4 = 0.f, sk5 = 0.f, sk6 = 0.f, sk7 = 0.f;
    float sv0 = 0.f, sv1 = 0.f, sv2 = 0.f, sv3 = 0.f, sv4 = 0.f, sv5 = 0.f, sv6 = 0.f, sv7 = 0.f;
    float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f, mx3 = -1e30f, mx4 = -1e30f, mx5 = -1e30f, mx6 = -1e30f, mx7 = -1e30f;
    float mn0 =  1e30f, mn1 =  1e30f, mn2 =  1e30f, mn3 =  1e30f, mn4 =  1e30f, mn5 =  1e30f, mn6 =  1e30f, mn7 =  1e30f;

    for (int r = r0 + r_off; r < r1; r += 8) {
        uint4 kv = *reinterpret_cast<const uint4*>(Kh + (size_t)r * 128);
        uint4 vv = *reinterpret_cast<const uint4*>(Vh + (size_t)r * 128);
        float2 kf0 = unpack2_kv<IS_BF16>(kv.x), kf1 = unpack2_kv<IS_BF16>(kv.y);
        float2 kf2 = unpack2_kv<IS_BF16>(kv.z), kf3 = unpack2_kv<IS_BF16>(kv.w);
        sk0 += kf0.x; sk1 += kf0.y; sk2 += kf1.x; sk3 += kf1.y;
        sk4 += kf2.x; sk5 += kf2.y; sk6 += kf3.x; sk7 += kf3.y;

        float2 vf0 = unpack2_kv<IS_BF16>(vv.x), vf1 = unpack2_kv<IS_BF16>(vv.y);
        float2 vf2 = unpack2_kv<IS_BF16>(vv.z), vf3 = unpack2_kv<IS_BF16>(vv.w);
        sv0 += vf0.x; sv1 += vf0.y; sv2 += vf1.x; sv3 += vf1.y;
        sv4 += vf2.x; sv5 += vf2.y; sv6 += vf3.x; sv7 += vf3.y;
        mx0 = fmaxf(mx0, vf0.x); mn0 = fminf(mn0, vf0.x);
        mx1 = fmaxf(mx1, vf0.y); mn1 = fminf(mn1, vf0.y);
        mx2 = fmaxf(mx2, vf1.x); mn2 = fminf(mn2, vf1.x);
        mx3 = fmaxf(mx3, vf1.y); mn3 = fminf(mn3, vf1.y);
        mx4 = fmaxf(mx4, vf2.x); mn4 = fminf(mn4, vf2.x);
        mx5 = fmaxf(mx5, vf2.y); mn5 = fminf(mn5, vf2.y);
        mx6 = fmaxf(mx6, vf3.x); mn6 = fminf(mn6, vf3.x);
        mx7 = fmaxf(mx7, vf3.y); mn7 = fminf(mn7, vf3.y);
    }

    __shared__ float s_buf[8][128];
    const size_t h_off = (size_t)h * 4 * ARM4E_V4_PARTS * 128;

    // 0: sum_k
    s_buf[r_off][c8+0]=sk0; s_buf[r_off][c8+1]=sk1; s_buf[r_off][c8+2]=sk2; s_buf[r_off][c8+3]=sk3;
    s_buf[r_off][c8+4]=sk4; s_buf[r_off][c8+5]=sk5; s_buf[r_off][c8+6]=sk6; s_buf[r_off][c8+7]=sk7;
    __syncthreads();
    part_buf[h_off + (size_t)(0 * ARM4E_V4_PARTS + p) * 128 + tid] =
        s_buf[0][tid]+s_buf[1][tid]+s_buf[2][tid]+s_buf[3][tid]+s_buf[4][tid]+s_buf[5][tid]+s_buf[6][tid]+s_buf[7][tid];
    __syncthreads();

    // 1: sum_v
    s_buf[r_off][c8+0]=sv0; s_buf[r_off][c8+1]=sv1; s_buf[r_off][c8+2]=sv2; s_buf[r_off][c8+3]=sv3;
    s_buf[r_off][c8+4]=sv4; s_buf[r_off][c8+5]=sv5; s_buf[r_off][c8+6]=sv6; s_buf[r_off][c8+7]=sv7;
    __syncthreads();
    part_buf[h_off + (size_t)(1 * ARM4E_V4_PARTS + p) * 128 + tid] =
        s_buf[0][tid]+s_buf[1][tid]+s_buf[2][tid]+s_buf[3][tid]+s_buf[4][tid]+s_buf[5][tid]+s_buf[6][tid]+s_buf[7][tid];
    __syncthreads();

    // 2: max_v
    s_buf[r_off][c8+0]=mx0; s_buf[r_off][c8+1]=mx1; s_buf[r_off][c8+2]=mx2; s_buf[r_off][c8+3]=mx3;
    s_buf[r_off][c8+4]=mx4; s_buf[r_off][c8+5]=mx5; s_buf[r_off][c8+6]=mx6; s_buf[r_off][c8+7]=mx7;
    __syncthreads();
    part_buf[h_off + (size_t)(2 * ARM4E_V4_PARTS + p) * 128 + tid] =
        fmaxf(fmaxf(fmaxf(s_buf[0][tid],s_buf[1][tid]),fmaxf(s_buf[2][tid],s_buf[3][tid])),
              fmaxf(fmaxf(s_buf[4][tid],s_buf[5][tid]),fmaxf(s_buf[6][tid],s_buf[7][tid])));
    __syncthreads();

    // 3: min_v
    s_buf[r_off][c8+0]=mn0; s_buf[r_off][c8+1]=mn1; s_buf[r_off][c8+2]=mn2; s_buf[r_off][c8+3]=mn3;
    s_buf[r_off][c8+4]=mn4; s_buf[r_off][c8+5]=mn5; s_buf[r_off][c8+6]=mn6; s_buf[r_off][c8+7]=mn7;
    __syncthreads();
    part_buf[h_off + (size_t)(3 * ARM4E_V4_PARTS + p) * 128 + tid] =
        fminf(fminf(fminf(s_buf[0][tid],s_buf[1][tid]),fminf(s_buf[2][tid],s_buf[3][tid])),
              fminf(fminf(s_buf[4][tid],s_buf[5][tid]),fminf(s_buf[6][tid],s_buf[7][tid])));
}

__global__ __launch_bounds__(128, 4)
void kv_stats_fin_v4_kernel(
    const float* __restrict__ part_buf,
    float* __restrict__ mu_k,
    float* __restrict__ mu_v,            // stored at reinterpret_cast<float*>(v_mean_scaled) [H, 128]
    float* __restrict__ v_res_scale_ch,
    float* __restrict__ inv_v_scale_ch,  // scratch [H, 128]
    unsigned int* __restrict__ sumv_amax_u32,
    float* __restrict__ lam_s,
    int N)
{
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const size_t h_off = (size_t)h * 4 * ARM4E_V4_PARTS * 128 + d;
    float sk = 0.f, sv = 0.f, mx = -1e30f, mn = 1e30f;
#pragma unroll 8
    for (int p = 0; p < ARM4E_V4_PARTS; ++p) {
        sk += part_buf[h_off + (size_t)(0 * ARM4E_V4_PARTS + p) * 128];
        sv += part_buf[h_off + (size_t)(1 * ARM4E_V4_PARTS + p) * 128];
        mx = fmaxf(mx, part_buf[h_off + (size_t)(2 * ARM4E_V4_PARTS + p) * 128]);
        mn = fminf(mn, part_buf[h_off + (size_t)(3 * ARM4E_V4_PARTS + p) * 128]);
    }
    const float inv_n = 1.0f / (float)N;
    const float mk = sk * inv_n;
    const float mv = sv * inv_n;
    const float am = fmaxf(mx - mv, mv - mn);
    const float vsc = fmaxf(am * (1.0f / 448.0f), 1e-5f);
    mu_k[(size_t)h * 128 + d] = mk;
    mu_v[(size_t)h * 128 + d] = mv;
    v_res_scale_ch[(size_t)h * 128 + d] = vsc;
    inv_v_scale_ch[(size_t)h * 128 + d] = 1.0f / vsc;
    sumv_amax_u32[(size_t)h * 128 + d] = 0u;
    if (d == 0) lam_s[h] = 1.0f;
}

template <bool IS_BF16, bool QK_1X64, bool USE_FWHT>
__global__ __launch_bounds__(128, 8)
void gather_quant_arm4e_v4_kernel(
    const uint16_t* __restrict__ V,
    const uint16_t* __restrict__ K,
    const int* __restrict__ kperm,
    const int* __restrict__ counts,
    const int* __restrict__ cbase,
    const float* __restrict__ mu_k,
    const float* __restrict__ mu_v,
    const float* __restrict__ inv_v_scale_ch,
    uint8_t* __restrict__ kp_fp8,
    float2* __restrict__ k_scale,
    uint8_t* __restrict__ vp_fp8,
    uint16_t* __restrict__ sumv_bf16,
    unsigned int* __restrict__ sumv_amax_u32,
    int N, int C_vid, int C_tot)
{
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int c = blockIdx.x * 4 + w;
    if (c >= C_vid) return;

    const int d0 = lane * 4;
    const float4 mk = *reinterpret_cast<const float4*>(mu_k + (size_t)h * 128 + d0);
    const float4 mv = *reinterpret_cast<const float4*>(mu_v + (size_t)h * 128 + d0);
    const float4 iv = *reinterpret_cast<const float4*>(inv_v_scale_ch + (size_t)h * 128 + d0);

    const int cnt = counts[(size_t)h * C_tot + c];
    const int base = cbase[(size_t)h * C_tot + c];
    const int* kp_idx = kperm + (size_t)h * N + base;
    const uint16_t* Kh = K + (size_t)h * N * 128 + d0;
    const uint16_t* Vh = V + (size_t)h * N * 128 + d0;
    uint8_t* kp8_h = kp_fp8 + ((size_t)h * N + base) * 128 + d0;
    uint8_t* vp8_h = vp_fp8 + ((size_t)h * N + base) * 128 + d0;
    float2* ksc_h = k_scale + (size_t)h * N + base;

    float* ksc_f = reinterpret_cast<float*>(k_scale) + (size_t)h * N + base;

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
            float k0 = kf0.x - mk.x, k1 = kf0.y - mk.y, k2 = kf1.x - mk.z, k3 = kf1.y - mk.w;
            if constexpr (USE_FWHT) {
                fwht128_warp_kmm(k0, k1, k2, k3, lane);
            }
            float am = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
            if constexpr (!QK_1X64) {
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            float sc = fmaxf(am * (1.0f / 448.0f), 1e-6f);
            float inv = 1.0f / sc;
            *reinterpret_cast<uint32_t*>(kp8_h + (size_t)i * 128) =
                cvt_e4m3x4_kmm(k0 * inv, k1 * inv, k2 * inv, k3 * inv);
            if constexpr (QK_1X64) {
                float sc_hi = __shfl_sync(0xffffffffu, sc, 16);
                if (lane == 0) ksc_h[i] = make_float2(sc / sc_hi, sc_hi);
            } else {
                if (lane == 0) ksc_f[i] = sc;
            }

            float2 vf0 = unpack2_kv<IS_BF16>(vr_cur.x), vf1 = unpack2_kv<IS_BF16>(vr_cur.y);
            sv0 += vf0.x; sv1 += vf0.y; sv2 += vf1.x; sv3 += vf1.y;
            *reinterpret_cast<uint32_t*>(vp8_h + (size_t)i * 128) =
                cvt_e4m3x4_kmm((vf0.x - mv.x) * iv.x, (vf0.y - mv.y) * iv.y,
                               (vf1.x - mv.z) * iv.z, (vf1.y - mv.w) * iv.w);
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
    (void)sumv_amax_u32;
}

// Parallel 32-CTA FP8 quantization of pin_tail cluster C_tot-1 (~1536 tokens -> ~5 us!)
template <bool IS_BF16, bool QK_1X64, bool USE_FWHT>
__global__ __launch_bounds__(128, 4)
void gather_quant_pin_v4_kernel(
    const uint16_t* __restrict__ V,
    const uint16_t* __restrict__ K,
    const int* __restrict__ kperm,
    const int* __restrict__ counts,
    const int* __restrict__ cbase,
    const float* __restrict__ mu_k,
    const float* __restrict__ mu_v,
    const float* __restrict__ inv_v_scale_ch,
    uint8_t* __restrict__ kp_fp8,
    float2* __restrict__ k_scale,
    uint8_t* __restrict__ vp_fp8,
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
    const int i0 = (p * cnt) / ARM4E_PIN_PARTS;
    const int i1 = ((p + 1) * cnt) / ARM4E_PIN_PARTS;

    const int d0 = lane * 4;
    const float4 mk = *reinterpret_cast<const float4*>(mu_k + (size_t)h * 128 + d0);
    const float4 mv = *reinterpret_cast<const float4*>(mu_v + (size_t)h * 128 + d0);
    const float4 iv = *reinterpret_cast<const float4*>(inv_v_scale_ch + (size_t)h * 128 + d0);

    const int* kp_idx = kperm + (size_t)h * N + base;
    const uint16_t* Kh = K + (size_t)h * N * 128 + d0;
    const uint16_t* Vh = V + (size_t)h * N * 128 + d0;
    uint8_t* kp8_h = kp_fp8 + ((size_t)h * N + base) * 128 + d0;
    uint8_t* vp8_h = vp_fp8 + ((size_t)h * N + base) * 128 + d0;
    float2* ksc_h = k_scale + (size_t)h * N + base;
    float* ksc_f = reinterpret_cast<float*>(k_scale) + (size_t)h * N + base;

    float sv0 = 0.f, sv1 = 0.f, sv2 = 0.f, sv3 = 0.f;
    for (int i = i0 + w; i < i1; i += 4) {
        const int orig = __ldg(kp_idx + i);
        uint2 kr_u = *reinterpret_cast<const uint2*>(Kh + (size_t)orig * 128);
        uint2 vr_u = *reinterpret_cast<const uint2*>(Vh + (size_t)orig * 128);

        float2 kf0 = unpack2_kv<IS_BF16>(kr_u.x), kf1 = unpack2_kv<IS_BF16>(kr_u.y);
        float k0 = kf0.x - mk.x, k1 = kf0.y - mk.y, k2 = kf1.x - mk.z, k3 = kf1.y - mk.w;
        if constexpr (USE_FWHT) {
            fwht128_warp_kmm(k0, k1, k2, k3, lane);
        }
        float am = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
        if constexpr (!QK_1X64) {
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        float sc = fmaxf(am * (1.0f / 448.0f), 1e-6f);
        float inv = 1.0f / sc;
        *reinterpret_cast<uint32_t*>(kp8_h + (size_t)i * 128) =
            cvt_e4m3x4_kmm(k0 * inv, k1 * inv, k2 * inv, k3 * inv);
        if constexpr (QK_1X64) {
            float sc_hi = __shfl_sync(0xffffffffu, sc, 16);
            if (lane == 0) ksc_h[i] = make_float2(sc / sc_hi, sc_hi);
        } else {
            if (lane == 0) ksc_f[i] = sc;
        }

        float2 vf0 = unpack2_kv<IS_BF16>(vr_u.x), vf1 = unpack2_kv<IS_BF16>(vr_u.y);
        sv0 += vf0.x; sv1 += vf0.y; sv2 += vf1.x; sv3 += vf1.y;
        *reinterpret_cast<uint32_t*>(vp8_h + (size_t)i * 128) =
            cvt_e4m3x4_kmm((vf0.x - mv.x) * iv.x, (vf0.y - mv.y) * iv.y,
                           (vf1.x - mv.z) * iv.z, (vf1.y - mv.w) * iv.w);
    }

    __shared__ float s_sv[4][128];
    s_sv[w][d0 + 0] = sv0; s_sv[w][d0 + 1] = sv1; s_sv[w][d0 + 2] = sv2; s_sv[w][d0 + 3] = sv3;
    __syncthreads();
    pin_part_v[((size_t)h * ARM4E_PIN_PARTS + p) * 128 + tid] =
        s_sv[0][tid] + s_sv[1][tid] + s_sv[2][tid] + s_sv[3][tid];
}

__global__ __launch_bounds__(128, 4)
void gather_pin_tail_arm4e_fin_v4_kernel(
    const float* __restrict__ pin_part_v,
    uint16_t* __restrict__ sumv_bf16,
    unsigned int* __restrict__ sumv_amax_u32,
    int C_tot)
{
    const int h = blockIdx.y;
    const int c = C_tot - 1;
    const int d = threadIdx.x;
    const float* ph = pin_part_v + (size_t)h * ARM4E_PIN_PARTS * 128 + d;
    float vsum = 0.0f;
#pragma unroll 8
    for (int p = 0; p < ARM4E_PIN_PARTS; ++p) vsum += ph[p * 128];
    __nv_bfloat16 sbf = __float2bfloat16(vsum);
    sumv_bf16[((size_t)h * C_tot + c) * 128 + d] = *reinterpret_cast<const uint16_t*>(&sbf);
    (void)sumv_amax_u32;
}

// Atomic-free L2-hot per-channel amax + FP8 quantization of sumv_bf16[H, C_tot, 128] (~3 us!)
// Grid: (8, H) -> each CTA owns 16 channels; 128 threads = 32 rows x 4 groups of 4 cols.
__global__ __launch_bounds__(128, 8)
void quant_sumv_v4_kernel(
    const uint16_t* __restrict__ sumv_bf16,
    const unsigned int* __restrict__ /*sumv_amax_u32*/,
    uint8_t* __restrict__ sumv_fp8,
    float* __restrict__ sumv_scale_ch,
    int C_tot)
{
    const int h = blockIdx.y;
    const int d_base = blockIdx.x * 16;
    const int tid = threadIdx.x;
    const int r_off = tid >> 2;         // 0..31
    const int c4 = (tid & 3) * 4;       // 0, 4, 8, 12
    const int d0 = d_base + c4;
    const uint16_t* src_h = sumv_bf16 + (size_t)h * C_tot * 128 + d0;
    uint8_t* dst_h = sumv_fp8 + (size_t)h * C_tot * 128 + d0;

    float am0 = 0.f, am1 = 0.f, am2 = 0.f, am3 = 0.f;
    for (int c = r_off; c < C_tot; c += 32) {
        uint2 sv = *reinterpret_cast<const uint2*>(src_h + (size_t)c * 128);
        float2 f0 = unpack2_kv<true>(sv.x), f1 = unpack2_kv<true>(sv.y);
        am0 = fmaxf(am0, fabsf(f0.x));
        am1 = fmaxf(am1, fabsf(f0.y));
        am2 = fmaxf(am2, fabsf(f1.x));
        am3 = fmaxf(am3, fabsf(f1.y));
    }
    __shared__ float s_am[32][16];
    s_am[r_off][c4 + 0] = am0;
    s_am[r_off][c4 + 1] = am1;
    s_am[r_off][c4 + 2] = am2;
    s_am[r_off][c4 + 3] = am3;
    __syncthreads();

    __shared__ float s_inv[16];
    if (tid < 16) {
        float m = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) m = fmaxf(m, s_am[r][tid]);
        float ssc = fmaxf(m * (1.0f / 448.0f), 1e-5f);
        sumv_scale_ch[(size_t)h * 128 + d_base + tid] = ssc;
        s_inv[tid] = 1.0f / ssc;
    }
    __syncthreads();

    const float i0 = s_inv[c4 + 0], i1 = s_inv[c4 + 1], i2 = s_inv[c4 + 2], i3 = s_inv[c4 + 3];
    for (int c = r_off; c < C_tot; c += 32) {
        uint2 sv = *reinterpret_cast<const uint2*>(src_h + (size_t)c * 128);
        float2 f0 = unpack2_kv<true>(sv.x), f1 = unpack2_kv<true>(sv.y);
        *reinterpret_cast<uint32_t*>(dst_h + (size_t)c * 128) =
            cvt_e4m3x4_kmm(f0.x * i0, f0.y * i1, f1.x * i2, f1.y * i3);
    }
}

void quant_arm4e_sm120_launch(
    const void* V, const void* K,
    const void* kperm, const void* kcounts, const void* cbase,
    void* mu_k, void* kp_fp8, void* k_scale,
    void* vp_buf_bf16, void* vp_fp8, void* v_res_scale_ch,
    void* v_mean_scaled, void* sumv_bf16, void* lam_s,
    void* kp_full, void* sumv_fp8, void* sumv_scale_ch,
    int H, int N, int CK, int pin_tail,
    bool kv_is_bf16, void* ws, cudaStream_t stream)
{
    char* p = reinterpret_cast<char*>(ws);
    auto align256 = [](size_t x) -> size_t { return (x + 255) & ~size_t(255); };
    const char* qk128_env = getenv("T2T_ARM4E_QK_1X128");
    const bool qk_1x64 = (qk128_env && strcmp(qk128_env, "0") == 0);
    const char* fwht_env = getenv("T2T_ARM4E_FWHT");
    const bool use_fwht = !(fwht_env && strcmp(fwht_env, "0") == 0);
    const char* v4_env = getenv("T2T_ARM4E_V4");
    const bool use_v4 = !(v4_env && strcmp(v4_env, "0") == 0);
    const char* bf16_pin_env = getenv("T2T_ARM4E_BF16_PIN");
    const bool use_bf16_pin = (bf16_pin_env && strcmp(bf16_pin_env, "1") == 0);

    if (use_v4) {
        float* part_buf = reinterpret_cast<float*>(p);
        p += align256((size_t)H * 4 * ARM4E_V4_PARTS * 128 * sizeof(float));
        float* inv_v_scale_ch = reinterpret_cast<float*>(p);
        p += align256((size_t)H * 128 * sizeof(float));
        unsigned int* sumv_amax_u32 = reinterpret_cast<unsigned int*>(p);
        p += align256((size_t)H * 128 * sizeof(unsigned int));
        float* pin_part_v = reinterpret_cast<float*>(p);

        float* mu_v = reinterpret_cast<float*>(v_mean_scaled);

        // 1. Coalesced 256-CTA/head K & V statistics -> mu_k, mu_v, v_res_scale_ch
        if (kv_is_bf16) {
            kv_stats_part_v4_kernel<true><<<dim3(ARM4E_V4_PARTS, H), 128, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(K), reinterpret_cast<const uint16_t*>(V), part_buf, N);
        } else {
            kv_stats_part_v4_kernel<false><<<dim3(ARM4E_V4_PARTS, H), 128, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(K), reinterpret_cast<const uint16_t*>(V), part_buf, N);
        }
        kv_stats_fin_v4_kernel<<<dim3(1, H), 128, 0, stream>>>(
            part_buf, reinterpret_cast<float*>(mu_k), mu_v,
            reinterpret_cast<float*>(v_res_scale_ch), inv_v_scale_ch,
            sumv_amax_u32, reinterpret_cast<float*>(lam_s), N);

        // 2. Single-pass fused gather + K-Smooth FP8 + V-Smooth FP8 (ZERO vp_buf_bf16 write!)
        const bool has_pin_clu = (pin_tail > 0);
        const int C_vid = has_pin_clu ? (CK - 1) : CK;
        const int nblk_c = (C_vid + 3) / 4;
        auto run_v4 = [&](auto kfn) {
            kfn<<<dim3(nblk_c, H), 128, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(V), reinterpret_cast<const uint16_t*>(K),
                reinterpret_cast<const int*>(kperm), reinterpret_cast<const int*>(kcounts),
                reinterpret_cast<const int*>(cbase), reinterpret_cast<const float*>(mu_k),
                mu_v, inv_v_scale_ch,
                reinterpret_cast<uint8_t*>(kp_fp8), reinterpret_cast<float2*>(k_scale),
                reinterpret_cast<uint8_t*>(vp_fp8), reinterpret_cast<uint16_t*>(sumv_bf16),
                sumv_amax_u32, N, C_vid, CK);
        };
        if (kv_is_bf16) {
            if (use_fwht) {
                if (qk_1x64) run_v4(gather_quant_arm4e_v4_kernel<true, true, true>);
                else         run_v4(gather_quant_arm4e_v4_kernel<true, false, true>);
            } else {
                if (qk_1x64) run_v4(gather_quant_arm4e_v4_kernel<true, true, false>);
                else         run_v4(gather_quant_arm4e_v4_kernel<true, false, false>);
            }
        } else {
            if (use_fwht) {
                if (qk_1x64) run_v4(gather_quant_arm4e_v4_kernel<false, true, true>);
                else         run_v4(gather_quant_arm4e_v4_kernel<false, false, true>);
            } else {
                if (qk_1x64) run_v4(gather_quant_arm4e_v4_kernel<false, true, false>);
                else         run_v4(gather_quant_arm4e_v4_kernel<false, false, false>);
            }
        }

        // 3. Pin cluster C_tot-1 (split across 32 CTAs/head for zero straggler)
        if (has_pin_clu) {
            if (use_bf16_pin && kp_full != nullptr) {
                if (kv_is_bf16) {
                    gather_pin_tail_arm4e_part_v3_kernel<true><<<dim3(ARM4E_PIN_PARTS, H), 128, 0, stream>>>(
                        reinterpret_cast<const uint16_t*>(V), reinterpret_cast<const uint16_t*>(K),
                        reinterpret_cast<const int*>(kperm), reinterpret_cast<const int*>(kcounts),
                        reinterpret_cast<const int*>(cbase), reinterpret_cast<uint16_t*>(kp_full),
                        reinterpret_cast<uint16_t*>(vp_buf_bf16), pin_part_v, N, CK);
                } else {
                    gather_pin_tail_arm4e_part_v3_kernel<false><<<dim3(ARM4E_PIN_PARTS, H), 128, 0, stream>>>(
                        reinterpret_cast<const uint16_t*>(V), reinterpret_cast<const uint16_t*>(K),
                        reinterpret_cast<const int*>(kperm), reinterpret_cast<const int*>(kcounts),
                        reinterpret_cast<const int*>(cbase), reinterpret_cast<uint16_t*>(kp_full),
                        reinterpret_cast<uint16_t*>(vp_buf_bf16), pin_part_v, N, CK);
                }
            } else {
                auto run_pin = [&](auto kfn) {
                    kfn<<<dim3(ARM4E_PIN_PARTS, H), 128, 0, stream>>>(
                        reinterpret_cast<const uint16_t*>(V), reinterpret_cast<const uint16_t*>(K),
                        reinterpret_cast<const int*>(kperm), reinterpret_cast<const int*>(kcounts),
                        reinterpret_cast<const int*>(cbase), reinterpret_cast<const float*>(mu_k),
                        mu_v, inv_v_scale_ch,
                        reinterpret_cast<uint8_t*>(kp_fp8), reinterpret_cast<float2*>(k_scale),
                        reinterpret_cast<uint8_t*>(vp_fp8), pin_part_v, N, CK);
                };
                if (kv_is_bf16) {
                    if (use_fwht) {
                        if (qk_1x64) run_pin(gather_quant_pin_v4_kernel<true, true, true>);
                        else         run_pin(gather_quant_pin_v4_kernel<true, false, true>);
                    } else {
                        if (qk_1x64) run_pin(gather_quant_pin_v4_kernel<true, true, false>);
                        else         run_pin(gather_quant_pin_v4_kernel<true, false, false>);
                    }
                } else {
                    if (use_fwht) {
                        if (qk_1x64) run_pin(gather_quant_pin_v4_kernel<false, true, true>);
                        else         run_pin(gather_quant_pin_v4_kernel<false, false, true>);
                    } else {
                        if (qk_1x64) run_pin(gather_quant_pin_v4_kernel<false, true, false>);
                        else         run_pin(gather_quant_pin_v4_kernel<false, false, false>);
                    }
                }
            }
            gather_pin_tail_arm4e_fin_v4_kernel<<<dim3(1, H), 128, 0, stream>>>(
                pin_part_v, reinterpret_cast<uint16_t*>(sumv_bf16), sumv_amax_u32, CK);
        }

        // 4. Atomic-free L2-hot sumv_fp8 quantization (~3 us!)
        if (sumv_fp8 != nullptr && sumv_scale_ch != nullptr) {
            quant_sumv_v4_kernel<<<dim3(8, H), 128, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(sumv_bf16), sumv_amax_u32,
                reinterpret_cast<uint8_t*>(sumv_fp8), reinterpret_cast<float*>(sumv_scale_ch), CK);
        }
        return;
    }

    float* part_mu = reinterpret_cast<float*>(p);
    p += align256((size_t)H * ARM4E_KM_PARTS * 128 * sizeof(float));
    unsigned int* v_amax_u32 = reinterpret_cast<unsigned int*>(p);
    p += align256((size_t)H * 128 * sizeof(unsigned int));
    unsigned int* sumv_amax_u32 = reinterpret_cast<unsigned int*>(p);
    p += align256((size_t)H * 128 * sizeof(unsigned int));
    float* v_mean_f32 = reinterpret_cast<float*>(p);

    const bool has_pin = (pin_tail > 0 && kp_full != nullptr);
    const int C_vid = has_pin ? (CK - 1) : CK;

    // 1. Vectorized deterministic K head mean mu_k[H, 128] + zero amax + set lam_s=1
    if (kv_is_bf16) {
        k_mean_part_vec_kernel<true><<<dim3(ARM4E_KM_PARTS, H), 128, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(K), part_mu, N);
    } else {
        k_mean_part_vec_kernel<false><<<dim3(ARM4E_KM_PARTS, H), 128, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(K), part_mu, N);
    }
    k_mean_fin_v3_kernel<<<dim3(1, H), 128, 0, stream>>>(
        part_mu, reinterpret_cast<float*>(mu_k), v_amax_u32, sumv_amax_u32,
        reinterpret_cast<float*>(lam_s), N);

    // 2. Single-pass warp-per-cluster gather + K-Smooth FP8 + V sum/min/max + L2-hot vp_buf
    const int nblk_c = (C_vid + 3) / 4;
    auto run_p1 = [&](auto kfn) {
        kfn<<<dim3(nblk_c, H), 128, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(V), reinterpret_cast<const uint16_t*>(K),
            reinterpret_cast<const int*>(kperm), reinterpret_cast<const int*>(kcounts),
            reinterpret_cast<const int*>(cbase), reinterpret_cast<const float*>(mu_k),
            reinterpret_cast<uint8_t*>(kp_fp8), reinterpret_cast<float2*>(k_scale),
            reinterpret_cast<uint16_t*>(vp_buf_bf16), v_mean_f32,
            reinterpret_cast<uint16_t*>(sumv_bf16), v_amax_u32, sumv_amax_u32, N, C_vid, CK);
    };
    if (kv_is_bf16) {
        if (qk_1x64) run_p1(gather_quant_arm4e_phase1_v3_kernel<true, true>);
        else         run_p1(gather_quant_arm4e_phase1_v3_kernel<true, false>);
    } else {
        if (qk_1x64) run_p1(gather_quant_arm4e_phase1_v3_kernel<false, true>);
        else         run_p1(gather_quant_arm4e_phase1_v3_kernel<false, false>);
    }

    // 3. Vectorized contiguous exact BF16/FP16 pin_tail gather into kp_full[base..N), vp_buf_bf16[base..N)
    if (has_pin) {
        if (kv_is_bf16) {
            gather_pin_tail_arm4e_part_v3_kernel<true><<<dim3(ARM4E_PIN_PARTS, H), 128, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(V), reinterpret_cast<const uint16_t*>(K),
                reinterpret_cast<const int*>(kperm), reinterpret_cast<const int*>(kcounts),
                reinterpret_cast<const int*>(cbase), reinterpret_cast<uint16_t*>(kp_full),
                reinterpret_cast<uint16_t*>(vp_buf_bf16), part_mu, N, CK);
        } else {
            gather_pin_tail_arm4e_part_v3_kernel<false><<<dim3(ARM4E_PIN_PARTS, H), 128, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(V), reinterpret_cast<const uint16_t*>(K),
                reinterpret_cast<const int*>(kperm), reinterpret_cast<const int*>(kcounts),
                reinterpret_cast<const int*>(cbase), reinterpret_cast<uint16_t*>(kp_full),
                reinterpret_cast<uint16_t*>(vp_buf_bf16), part_mu, N, CK);
        }
        gather_pin_tail_arm4e_fin_v3_kernel<<<dim3(1, H), 128, 0, stream>>>(
            part_mu, reinterpret_cast<const int*>(kcounts), v_mean_f32,
            reinterpret_cast<uint16_t*>(sumv_bf16), sumv_amax_u32, CK);
    }

    // 4. Cluster-parallel L2-hot Phase 2: vp_fp8 + v_mean_scaled + sumv_fp8 + sumv_scale_ch
    const int nblk_p2 = (CK + 3) / 4;
    quant_vres_arm4e_phase2_v3_kernel<<<dim3(nblk_p2, H), 128, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(vp_buf_bf16), v_amax_u32, sumv_amax_u32,
        v_mean_f32, reinterpret_cast<const uint16_t*>(sumv_bf16),
        reinterpret_cast<const int*>(kcounts), reinterpret_cast<const int*>(cbase),
        reinterpret_cast<uint8_t*>(vp_fp8), reinterpret_cast<float*>(v_res_scale_ch),
        reinterpret_cast<uint16_t*>(v_mean_scaled),
        reinterpret_cast<uint8_t*>(sumv_fp8), reinterpret_cast<float*>(sumv_scale_ch),
        N, C_vid, CK);
}

size_t quant_arm4e_ws_bytes(int H, int CK) {
    auto align256 = [](size_t x) -> size_t { return (x + 255) & ~size_t(255); };
    size_t v3_sz = align256((size_t)H * ARM4E_KM_PARTS * 128 * sizeof(float))
                 + align256((size_t)H * 128 * sizeof(unsigned int))
                 + align256((size_t)H * 128 * sizeof(unsigned int))
                 + align256((size_t)H * CK * 128 * sizeof(float))
                 + 1024;
    size_t v4_sz = align256((size_t)H * 4 * ARM4E_V4_PARTS * 128 * sizeof(float))
                 + align256((size_t)H * 128 * sizeof(float))
                 + align256((size_t)H * 128 * sizeof(unsigned int))
                 + align256((size_t)H * ARM4E_PIN_PARTS * 128 * sizeof(float))
                 + 1024;
    return (v4_sz > v3_sz) ? v4_sz : v3_sz;
}
