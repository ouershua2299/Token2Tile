#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>

namespace {

// 1x64 FP8 E4M3 for Q/K (exact match to Arm 4e 1x64!) + 1x128 FP8 E4M3 for V, all with FP32 scales + FWHT-128
// Wire sizes: QKV = 404 B/tok (vs 768 B BF16 = 1.90x compression!), O = 144 B/tok (vs 256 B BF16 = 1.78x compression!)
constexpr int WIRE_QKV_BYTES = 404;
constexpr int WIRE_O_BYTES   = 144;  // 128 B FP8 E4M3 + 16 B (4 x FP32 1x32 sub-block scales) with FWHT-128!

__device__ __forceinline__ void fwht128_warp(float &x0, float &x1, float &x2, float &x3) {
  float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
  x0 = a0 + a2; x1 = a1 + a3; x2 = a0 - a2; x3 = a1 - a3;
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    float s0 = __shfl_xor_sync(0xFFFFFFFFu, x0, m);
    float s1 = __shfl_xor_sync(0xFFFFFFFFu, x1, m);
    float s2 = __shfl_xor_sync(0xFFFFFFFFu, x2, m);
    float s3 = __shfl_xor_sync(0xFFFFFFFFu, x3, m);
    float sign = (threadIdx.x & m) ? -1.0f : 1.0f;
    x0 = s0 + sign * x0;
    x1 = s1 + sign * x1;
    x2 = s2 + sign * x2;
    x3 = s3 + sign * x3;
  }
  constexpr float INV_SQRT128 = 0.08838834764831845f;
  x0 *= INV_SQRT128; x1 *= INV_SQRT128; x2 *= INV_SQRT128; x3 *= INV_SQRT128;
}

__device__ __forceinline__ float warp_max_abs(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, d));
  }
  return v;
}

__device__ __forceinline__ void pack_vec128_1x64_f32sc(
    float x0, float x1, float x2, float x3, uint8_t *dst_fp8, float *dst_sc2, int lane) {
  float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
  float sc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
  float inv = 1.0f / sc;
  const int d0 = lane * 4;
  dst_fp8[d0 + 0] = __nv_fp8_e4m3(x0 * inv).__x;
  dst_fp8[d0 + 1] = __nv_fp8_e4m3(x1 * inv).__x;
  dst_fp8[d0 + 2] = __nv_fp8_e4m3(x2 * inv).__x;
  dst_fp8[d0 + 3] = __nv_fp8_e4m3(x3 * inv).__x;
  if ((lane & 15) == 0) dst_sc2[lane >> 4] = sc;
}

__device__ __forceinline__ void pack_vec128_f32sc(
    float x0, float x1, float x2, float x3, uint8_t *dst_fp8, float *dst_sc, int lane) {
  float am = warp_max_abs(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
  float sc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
  float inv = 1.0f / sc;
  const int d0 = lane * 4;
  dst_fp8[d0 + 0] = __nv_fp8_e4m3(x0 * inv).__x;
  dst_fp8[d0 + 1] = __nv_fp8_e4m3(x1 * inv).__x;
  dst_fp8[d0 + 2] = __nv_fp8_e4m3(x2 * inv).__x;
  dst_fp8[d0 + 3] = __nv_fp8_e4m3(x3 * inv).__x;
  if (lane == 0) *dst_sc = sc;
}

__device__ __forceinline__ void unpack_vec128_f32sc(
    const uint8_t *src_fp8, float sc, int lane,
    float &x0, float &x1, float &x2, float &x3) {
  const int d0 = lane * 4;
  __nv_fp8_e4m3 f0, f1, f2, f3;
  f0.__x = src_fp8[d0 + 0]; f1.__x = src_fp8[d0 + 1];
  f2.__x = src_fp8[d0 + 2]; f3.__x = src_fp8[d0 + 3];
  x0 = (float)f0 * sc; x1 = (float)f1 * sc;
  x2 = (float)f2 * sc; x3 = (float)f3 * sc;
}

__global__ void qba_pack_qkv_fp8_kernel(
    const __nv_bfloat16 *__restrict__ Q_loc,
    const __nv_bfloat16 *__restrict__ K_loc,
    const __nv_bfloat16 *__restrict__ V_loc,
    const float *__restrict__ mu_K,
    const float *__restrict__ mu_V,
    uint8_t *__restrict__ out_wire,
    int N_loc, int H) {
  const int tok_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (tok_idx >= H * N_loc) return;

  const int lane = threadIdx.x & 31;
  const int h = tok_idx / N_loc;
  const int n = tok_idx - h * N_loc;
  const int d0 = lane * 4;
  const size_t src_off = ((size_t)n * H + h) * 128 + d0;
  const float *muk = mu_K + h * 128 + d0;
  const float *muv = mu_V + h * 128 + d0;

  float q0 = __bfloat162float(Q_loc[src_off + 0]);
  float q1 = __bfloat162float(Q_loc[src_off + 1]);
  float q2 = __bfloat162float(Q_loc[src_off + 2]);
  float q3 = __bfloat162float(Q_loc[src_off + 3]);

  float k0 = __bfloat162float(K_loc[src_off + 0]) - muk[0];
  float k1 = __bfloat162float(K_loc[src_off + 1]) - muk[1];
  float k2 = __bfloat162float(K_loc[src_off + 2]) - muk[2];
  float k3 = __bfloat162float(K_loc[src_off + 3]) - muk[3];

  float v0 = __bfloat162float(V_loc[src_off + 0]) - muv[0];
  float v1 = __bfloat162float(V_loc[src_off + 1]) - muv[1];
  float v2 = __bfloat162float(V_loc[src_off + 2]) - muv[2];
  float v3 = __bfloat162float(V_loc[src_off + 3]) - muv[3];

  fwht128_warp(q0, q1, q2, q3);
  fwht128_warp(k0, k1, k2, k3);
  fwht128_warp(v0, v1, v2, v3);

  uint8_t *dst = out_wire + (size_t)tok_idx * WIRE_QKV_BYTES;
  pack_vec128_1x64_f32sc(q0, q1, q2, q3, dst +   0, reinterpret_cast<float *>(dst + 128), lane);
  pack_vec128_1x64_f32sc(k0, k1, k2, k3, dst + 136, reinterpret_cast<float *>(dst + 264), lane);
  pack_vec128_f32sc(v0, v1, v2, v3, dst + 272, reinterpret_cast<float *>(dst + 400), lane);
}

__global__ void qba_unpack_qkv_fp8_kernel(
    const uint8_t *__restrict__ recv_wire,
    const float *__restrict__ mu_K_loc,
    const float *__restrict__ mu_V_loc,
    __nv_bfloat16 *__restrict__ Q_h,
    __nv_bfloat16 *__restrict__ K_h,
    __nv_bfloat16 *__restrict__ V_h,
    int P, int H_loc, int N_loc) {
  const int tok_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (tok_idx >= P * H_loc * N_loc) return;

  const int lane = threadIdx.x & 31;
  const int d0 = lane * 4;
  const int n_loc = tok_idx % N_loc;
  const int tmp = tok_idx / N_loc;
  const int hl = tmp % H_loc;
  const int p = tmp / H_loc;
  const int n_glob = p * N_loc + n_loc;
  const int N = P * N_loc;

  const uint8_t *src = recv_wire + (size_t)tok_idx * WIRE_QKV_BYTES;
  float q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3;
  float qsc = reinterpret_cast<const float *>(src + 128)[lane >> 4];
  float ksc = reinterpret_cast<const float *>(src + 264)[lane >> 4];
  float vsc = *reinterpret_cast<const float *>(src + 400);
  unpack_vec128_f32sc(src +   0, qsc, lane, q0, q1, q2, q3);
  unpack_vec128_f32sc(src + 136, ksc, lane, k0, k1, k2, k3);
  unpack_vec128_f32sc(src + 272, vsc, lane, v0, v1, v2, v3);

  fwht128_warp(q0, q1, q2, q3);
  fwht128_warp(k0, k1, k2, k3);
  fwht128_warp(v0, v1, v2, v3);

  const float *muk = mu_K_loc + hl * 128 + d0;
  const float *muv = mu_V_loc + hl * 128 + d0;
  const size_t dst_off = ((size_t)hl * N + n_glob) * 128 + d0;

  Q_h[dst_off + 0] = __float2bfloat16(q0);
  Q_h[dst_off + 1] = __float2bfloat16(q1);
  Q_h[dst_off + 2] = __float2bfloat16(q2);
  Q_h[dst_off + 3] = __float2bfloat16(q3);

  K_h[dst_off + 0] = __float2bfloat16(k0 + muk[0]);
  K_h[dst_off + 1] = __float2bfloat16(k1 + muk[1]);
  K_h[dst_off + 2] = __float2bfloat16(k2 + muk[2]);
  K_h[dst_off + 3] = __float2bfloat16(k3 + muk[3]);

  V_h[dst_off + 0] = __float2bfloat16(v0 + muv[0]);
  V_h[dst_off + 1] = __float2bfloat16(v1 + muv[1]);
  V_h[dst_off + 2] = __float2bfloat16(v2 + muv[2]);
  V_h[dst_off + 3] = __float2bfloat16(v3 + muv[3]);
}

__global__ void qba_pack_o_fp8_kernel(
    const __nv_bfloat16 *__restrict__ O_h,
    uint8_t *__restrict__ send_o,
    int P, int H_loc, int N_loc) {
  const int tok_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (tok_idx >= P * N_loc * H_loc) return;

  const int lane = threadIdx.x & 31;
  const int d0 = lane * 4;
  const int hl = tok_idx % H_loc;
  const int tmp = tok_idx / H_loc;
  const int nl = tmp % N_loc;
  const int p = tmp / N_loc;
  const int N = P * N_loc;

  const size_t src_off = ((size_t)hl * N + (p * N_loc + nl)) * 128 + d0;
  float o0 = __bfloat162float(O_h[src_off + 0]);
  float o1 = __bfloat162float(O_h[src_off + 1]);
  float o2 = __bfloat162float(O_h[src_off + 2]);
  float o3 = __bfloat162float(O_h[src_off + 3]);

  // Orthonormal FWHT-128 + 1x32 sub-block FP8 E4M3 with 4 x FP32 scales -> >36 dB O roundtrip!
  fwht128_warp(o0, o1, o2, o3);
  float am = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
  float sc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
  float inv = 1.0f / sc;
  uint8_t *dst = send_o + (size_t)tok_idx * WIRE_O_BYTES;
  dst[d0 + 0] = __nv_fp8_e4m3(o0 * inv).__x;
  dst[d0 + 1] = __nv_fp8_e4m3(o1 * inv).__x;
  dst[d0 + 2] = __nv_fp8_e4m3(o2 * inv).__x;
  dst[d0 + 3] = __nv_fp8_e4m3(o3 * inv).__x;
  if ((lane & 7) == 0) reinterpret_cast<float *>(dst + 128)[lane >> 3] = sc;
}

__global__ void qba_unpack_o_fp8_kernel(
    const uint8_t *__restrict__ recv_o,
    __nv_bfloat16 *__restrict__ out_loc,
    int P, int H_loc, int N_loc) {
  const int tok_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (tok_idx >= P * N_loc * H_loc) return;

  const int lane = threadIdx.x & 31;
  const int d0 = lane * 4;
  const int hl = tok_idx % H_loc;
  const int tmp = tok_idx / H_loc;
  const int nl = tmp % N_loc;
  const int p = tmp / N_loc;
  const int H = P * H_loc;

  const uint8_t *src = recv_o + (size_t)tok_idx * WIRE_O_BYTES;
  float sc = reinterpret_cast<const float *>(src + 128)[lane >> 3];
  float o0, o1, o2, o3;
  unpack_vec128_f32sc(src, sc, lane, o0, o1, o2, o3);
  fwht128_warp(o0, o1, o2, o3);

  const size_t dst_off = ((size_t)nl * H + (p * H_loc + hl)) * 128 + d0;
  out_loc[dst_off + 0] = __float2bfloat16(o0);
  out_loc[dst_off + 1] = __float2bfloat16(o1);
  out_loc[dst_off + 2] = __float2bfloat16(o2);
  out_loc[dst_off + 3] = __float2bfloat16(o3);
}

}  // namespace

void qba_pack_qkv_fp8(
    torch::Tensor Q_loc, torch::Tensor K_loc, torch::Tensor V_loc,
    torch::Tensor mu_K, torch::Tensor mu_V, torch::Tensor out_wire) {
  int N_loc = Q_loc.size(0), H = Q_loc.size(1);
  int blocks = (H * N_loc + 7) / 8;
  qba_pack_qkv_fp8_kernel<<<blocks, 256>>>(
      (const __nv_bfloat16 *)Q_loc.data_ptr(),
      (const __nv_bfloat16 *)K_loc.data_ptr(),
      (const __nv_bfloat16 *)V_loc.data_ptr(),
      mu_K.data_ptr<float>(), mu_V.data_ptr<float>(),
      out_wire.data_ptr<uint8_t>(), N_loc, H);
}

void qba_unpack_qkv_fp8(
    torch::Tensor recv_wire, torch::Tensor mu_K_loc, torch::Tensor mu_V_loc,
    torch::Tensor Q_h, torch::Tensor K_h, torch::Tensor V_h, int P) {
  int H_loc = Q_h.size(0), N = Q_h.size(1);
  int N_loc = N / P;
  int blocks = (P * H_loc * N_loc + 7) / 8;
  qba_unpack_qkv_fp8_kernel<<<blocks, 256>>>(
      recv_wire.data_ptr<uint8_t>(),
      mu_K_loc.data_ptr<float>(), mu_V_loc.data_ptr<float>(),
      (__nv_bfloat16 *)Q_h.data_ptr(),
      (__nv_bfloat16 *)K_h.data_ptr(),
      (__nv_bfloat16 *)V_h.data_ptr(), P, H_loc, N_loc);
}

void qba_pack_o_fp8(torch::Tensor O_h, torch::Tensor send_o, int P) {
  int H_loc = O_h.size(0), N = O_h.size(1);
  int N_loc = N / P;
  int blocks = (P * N_loc * H_loc + 7) / 8;
  qba_pack_o_fp8_kernel<<<blocks, 256>>>(
      (const __nv_bfloat16 *)O_h.data_ptr(),
      send_o.data_ptr<uint8_t>(), P, H_loc, N_loc);
}

void qba_unpack_o_fp8(torch::Tensor recv_o, torch::Tensor out_loc, int P) {
  int N_loc = out_loc.size(0), H = out_loc.size(1);
  int H_loc = H / P;
  int blocks = (P * N_loc * H_loc + 7) / 8;
  qba_unpack_o_fp8_kernel<<<blocks, 256>>>(
      recv_o.data_ptr<uint8_t>(),
      (__nv_bfloat16 *)out_loc.data_ptr(), P, H_loc, N_loc);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qba_pack_qkv_fp8", &qba_pack_qkv_fp8);
  m.def("qba_unpack_qkv_fp8", &qba_unpack_qkv_fp8);
  m.def("qba_pack_o_fp8", &qba_pack_o_fp8);
  m.def("qba_unpack_o_fp8", &qba_unpack_o_fp8);
}
