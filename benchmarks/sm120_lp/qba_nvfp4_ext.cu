#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>

namespace {

// Exact SM120 PTX E2M1x2 quantize (matches Arm 6f hardware encoding!)
__device__ __forceinline__ uint8_t cvt_e2m1x2_f32(float a0, float a1) {
  uint16_t out16;
  asm volatile(
      "{\n"
      "  .reg .b8 b;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
      "  mov.b16 %0, {b, 0};\n"
      "}\n"
      : "=h"(out16)
      : "f"(a0), "f"(a1));
  return (uint8_t)(out16 & 0xFFu);
}

// Fast E2M1 nibble -> float decode LUT
__device__ __forceinline__ float decode_e2m1(uint32_t nib) {
  const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  float v = mag[nib & 7u];
  return (nib & 8u) ? -v : v;
}

// UE4M3 (unsigned E4M3FN byte) encode/decode for block scale (scale = amax / 6.0f)
__device__ __forceinline__ uint8_t encode_ue4m3(float s) {
  if (s <= 0.0f) return 0u;
  __nv_fp8_e4m3 fp8(s);
  uint8_t b = fp8.__x & 0x7Fu;
  return (b == 0u && s > 0.0f) ? 1u : b;
}

__device__ __forceinline__ float decode_ue4m3(uint8_t b) {
  __nv_fp8_e4m3 fp8;
  fp8.__x = b & 0x7Fu;
  return (float)fp8;
}

// Wire layout per token (340 bytes, D=128 — 2.26x QKV compression vs 768 B BF16, EXACT Arm 6f DeCo-16 SVD + FP8 V!):
//   [  0.. 63]: Q_lo_nvfp4 (64 B, Q - Q_hi @ U^T)
//   [ 64.. 71]: Q_sf       ( 8 B, UE4M3)
//   [ 72..103]: Q_hi       (32 B, 16 x BF16 DeCo-16 SVD coords)
//   [104..167]: K_lo_nvfp4 (64 B, (K - mu_K) - K_hi @ U^T)
//   [168..175]: K_sf       ( 8 B, UE4M3)
//   [176..207]: K_hi       (32 B, 16 x BF16 DeCo-16 SVD coords)
//   [208..335]: V_fp8      (128 B, FP8 E4M3 V - mu_V; 0 orthogonal-axis D->N double-quant!)
//   [336..339]: V_sc       ( 4 B, FP32 row scale)
constexpr int WIRE_QKV_BYTES = 340;
constexpr int WIRE_O_BYTES = 132;  // 128 B FP8 E4M3 + 4 B FP32 row scale

// Pack Q_lo [H, N_loc, 128], Q_hi [H, N_loc, 16], K_lo [H, N_loc, 128], K_hi [H, N_loc, 16],
// V_loc [N_loc, H, 128] -> out_wire [H, N_loc, 340] (which IS [P, H_loc, N_loc, 340]!)
__global__ void qba_pack_qkv_deco16_kernel(
    const __nv_bfloat16 *__restrict__ Q_lo,  // [H, N_loc, 128]
    const __nv_bfloat16 *__restrict__ Q_hi,  // [H, N_loc, 16]
    const __nv_bfloat16 *__restrict__ K_lo,  // [H, N_loc, 128]
    const __nv_bfloat16 *__restrict__ K_hi,  // [H, N_loc, 16]
    const __nv_bfloat16 *__restrict__ V_loc, // [N_loc, H, 128]
    const float *__restrict__ mu_V,          // [H, 128]
    uint8_t *__restrict__ out_wire,          // [H, N_loc, 340]
    int N_loc, int H) {
  const int tok_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int total_toks = H * N_loc;
  if (tok_idx >= total_toks) return;

  const int lane = threadIdx.x & 31;
  const int h = tok_idx / N_loc;
  const int n = tok_idx - h * N_loc;

  const size_t hn_off128 = (size_t)tok_idx * 128;
  const size_t hn_off16 = (size_t)tok_idx * 16;
  const size_t v_off = ((size_t)n * H + h) * 128;
  uint8_t *dst = out_wire + (size_t)tok_idx * WIRE_QKV_BYTES;

  const int blk = lane >> 2;  // 0..7
  const int sub = lane & 3;   // 0..3
  const int d0 = blk * 16 + sub * 4;

  float qv[4], kv[4], vv[4];
  const float *muv_h = mu_V + h * 128 + d0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    qv[i] = __bfloat162float(Q_lo[hn_off128 + d0 + i]);
    kv[i] = __bfloat162float(K_lo[hn_off128 + d0 + i]);
    vv[i] = __bfloat162float(V_loc[v_off + d0 + i]) - muv_h[i];
  }

  auto quant_blk16 = [&](const float vals[4], uint8_t *dst_nib, uint8_t *dst_sf) {
    float am = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    uint8_t sfb = encode_ue4m3(am * (1.0f / 6.0f));
    float sc = decode_ue4m3(sfb);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    dst_nib[blk * 8 + sub * 2 + 0] = cvt_e2m1x2_f32(vals[0] * inv, vals[1] * inv);
    dst_nib[blk * 8 + sub * 2 + 1] = cvt_e2m1x2_f32(vals[2] * inv, vals[3] * inv);
    if (sub == 0) dst_sf[blk] = sfb;
  };

  quant_blk16(qv, dst + 0, dst + 64);
  quant_blk16(kv, dst + 104, dst + 168);

  // V as FP8 E4M3 (128 B + 4 B FP32 row scale)
  float vam = fmaxf(fmaxf(fabsf(vv[0]), fabsf(vv[1])), fmaxf(fabsf(vv[2]), fabsf(vv[3])));
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) vam = fmaxf(vam, __shfl_xor_sync(0xFFFFFFFFu, vam, d));
  float vsc = fmaxf(vam * (1.0f / 448.0f), 1e-12f);
  float vinv = 1.0f / vsc;
  dst[208 + d0 + 0] = __nv_fp8_e4m3(vv[0] * vinv).__x;
  dst[208 + d0 + 1] = __nv_fp8_e4m3(vv[1] * vinv).__x;
  dst[208 + d0 + 2] = __nv_fp8_e4m3(vv[2] * vinv).__x;
  dst[208 + d0 + 3] = __nv_fp8_e4m3(vv[3] * vinv).__x;
  if (lane == 0) *reinterpret_cast<float *>(dst + 336) = vsc;

  // Copy 16 DeCo-16 Q_hi & K_hi BF16 coords directly
  if (lane < 16) {
    reinterpret_cast<__nv_bfloat16 *>(dst + 72)[lane] = Q_hi[hn_off16 + lane];
    reinterpret_cast<__nv_bfloat16 *>(dst + 176)[lane] = K_hi[hn_off16 + lane];
  }
}

// Unpack [P, H_loc, N_loc, 340] -> Q_lo [H_loc, N, 128], Q_hi [H_loc, N, 16],
// K_lo (+ mu_K) [H_loc, N, 128], K_hi [H_loc, N, 16], V (+ mu_V) [H_loc, N, 128]
__global__ void qba_unpack_qkv_deco16_kernel(
    const uint8_t *__restrict__ in_wire,  // [P, H_loc, N_loc, 340]
    const float *__restrict__ mu_K_loc,   // [H_loc, 128]
    const float *__restrict__ mu_V_loc,   // [H_loc, 128]
    __nv_bfloat16 *__restrict__ Q_lo_out, // [H_loc, N, 128]
    __nv_bfloat16 *__restrict__ Q_hi_out, // [H_loc, N, 16]
    __nv_bfloat16 *__restrict__ K_lo_out, // [H_loc, N, 128]
    __nv_bfloat16 *__restrict__ K_hi_out, // [H_loc, N, 16]
    __nv_bfloat16 *__restrict__ V_out,    // [H_loc, N, 128]
    int P, int H_loc, int N_loc) {
  const int tok_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int N = P * N_loc;
  const int total_toks = H_loc * N;
  if (tok_idx >= total_toks) return;

  const int lane = threadIdx.x & 31;
  const int hl = tok_idx / N;
  const int n = tok_idx - hl * N;
  const int p = n / N_loc;
  const int nl = n - p * N_loc;

  const size_t wire_tok = ((size_t)p * H_loc + hl) * N_loc + nl;
  const uint8_t *src = in_wire + wire_tok * WIRE_QKV_BYTES;
  const size_t out_off128 = (size_t)tok_idx * 128;
  const size_t out_off16 = (size_t)tok_idx * 16;

  const int blk = lane >> 2;
  const int sub = lane & 3;
  const int d0 = blk * 16 + sub * 4;

  float sq = decode_ue4m3(src[64 + blk]);
  float sk = decode_ue4m3(src[168 + blk]);
  float sv = *reinterpret_cast<const float *>(src + 336);

  uint8_t qb0 = src[0 + blk * 8 + sub * 2 + 0], qb1 = src[0 + blk * 8 + sub * 2 + 1];
  uint8_t kb0 = src[104 + blk * 8 + sub * 2 + 0], kb1 = src[104 + blk * 8 + sub * 2 + 1];

  const float *muk_h = mu_K_loc + hl * 128 + d0;
  const float *muv_h = mu_V_loc + hl * 128 + d0;

  Q_lo_out[out_off128 + d0 + 0] = __float2bfloat16(decode_e2m1(qb0 & 0xFu) * sq);
  Q_lo_out[out_off128 + d0 + 1] = __float2bfloat16(decode_e2m1(qb0 >> 4) * sq);
  Q_lo_out[out_off128 + d0 + 2] = __float2bfloat16(decode_e2m1(qb1 & 0xFu) * sq);
  Q_lo_out[out_off128 + d0 + 3] = __float2bfloat16(decode_e2m1(qb1 >> 4) * sq);

  K_lo_out[out_off128 + d0 + 0] = __float2bfloat16(decode_e2m1(kb0 & 0xFu) * sk + muk_h[0]);
  K_lo_out[out_off128 + d0 + 1] = __float2bfloat16(decode_e2m1(kb0 >> 4) * sk + muk_h[1]);
  K_lo_out[out_off128 + d0 + 2] = __float2bfloat16(decode_e2m1(kb1 & 0xFu) * sk + muk_h[2]);
  K_lo_out[out_off128 + d0 + 3] = __float2bfloat16(decode_e2m1(kb1 >> 4) * sk + muk_h[3]);

  __nv_fp8_e4m3 vf0, vf1, vf2, vf3;
  vf0.__x = src[208 + d0 + 0];
  vf1.__x = src[208 + d0 + 1];
  vf2.__x = src[208 + d0 + 2];
  vf3.__x = src[208 + d0 + 3];
  V_out[out_off128 + d0 + 0] = __float2bfloat16((float)vf0 * sv + muv_h[0]);
  V_out[out_off128 + d0 + 1] = __float2bfloat16((float)vf1 * sv + muv_h[1]);
  V_out[out_off128 + d0 + 2] = __float2bfloat16((float)vf2 * sv + muv_h[2]);
  V_out[out_off128 + d0 + 3] = __float2bfloat16((float)vf3 * sv + muv_h[3]);

  if (lane < 16) {
    Q_hi_out[out_off16 + lane] = reinterpret_cast<const __nv_bfloat16 *>(src + 72)[lane];
    K_hi_out[out_off16 + lane] = reinterpret_cast<const __nv_bfloat16 *>(src + 176)[lane];
  }
}

// Pack O [H_loc, N, 128] BF16 -> [P, N_loc, H_loc, 132] uint8 (FP8 E4M3 + FP32 row scale!)
__global__ void qba_pack_o_fp8_kernel(
    const __nv_bfloat16 *__restrict__ O_in, // [H_loc, N, 128]
    uint8_t *__restrict__ out_wire,         // [P, N_loc, H_loc, 132]
    int P, int H_loc, int N_loc) {
  const int tok_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int N = P * N_loc;
  const int total_toks = H_loc * N;
  if (tok_idx >= total_toks) return;

  const int lane = threadIdx.x & 31;
  const int hl = tok_idx / N;
  const int n = tok_idx - hl * N;
  const int p = n / N_loc;
  const int nl = n - p * N_loc;

  const size_t in_off = ((size_t)hl * N + n) * 128 + lane * 4;
  float v0 = __bfloat162float(O_in[in_off + 0]);
  float v1 = __bfloat162float(O_in[in_off + 1]);
  float v2 = __bfloat162float(O_in[in_off + 2]);
  float v3 = __bfloat162float(O_in[in_off + 3]);

  float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
  float sc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
  float inv = 1.0f / sc;

  const size_t dst_tok = ((size_t)p * N_loc + nl) * H_loc + hl;
  uint8_t *dst = out_wire + dst_tok * WIRE_O_BYTES;
  dst[lane * 4 + 0] = __nv_fp8_e4m3(v0 * inv).__x;
  dst[lane * 4 + 1] = __nv_fp8_e4m3(v1 * inv).__x;
  dst[lane * 4 + 2] = __nv_fp8_e4m3(v2 * inv).__x;
  dst[lane * 4 + 3] = __nv_fp8_e4m3(v3 * inv).__x;
  if (lane == 0) *reinterpret_cast<float *>(dst + 128) = sc;
}

// Unpack O [P, N_loc, H_loc, 132] uint8 -> [N_loc, P*H_loc, 128] BF16
__global__ void qba_unpack_o_fp8_kernel(
    const uint8_t *__restrict__ in_wire, // [P, N_loc, H_loc, 132]
    __nv_bfloat16 *__restrict__ O_out,   // [N_loc, H, 128]
    int P, int H_loc, int N_loc) {
  const int tok_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int H = P * H_loc;
  const int total_toks = N_loc * H;
  if (tok_idx >= total_toks) return;

  const int lane = threadIdx.x & 31;
  const int nl = tok_idx / H;
  const int h = tok_idx - nl * H;
  const int p = h / H_loc;
  const int hl = h - p * H_loc;

  const size_t src_tok = ((size_t)p * N_loc + nl) * H_loc + hl;
  const uint8_t *src = in_wire + src_tok * WIRE_O_BYTES;
  float sc = *reinterpret_cast<const float *>(src + 128);
  const size_t out_off = ((size_t)nl * H + h) * 128 + lane * 4;

  __nv_fp8_e4m3 f0, f1, f2, f3;
  f0.__x = src[lane * 4 + 0];
  f1.__x = src[lane * 4 + 1];
  f2.__x = src[lane * 4 + 2];
  f3.__x = src[lane * 4 + 3];
  O_out[out_off + 0] = __float2bfloat16((float)f0 * sc);
  O_out[out_off + 1] = __float2bfloat16((float)f1 * sc);
  O_out[out_off + 2] = __float2bfloat16((float)f2 * sc);
  O_out[out_off + 3] = __float2bfloat16((float)f3 * sc);
}

}  // namespace

void qba_pack_qkv_deco16(torch::Tensor Q_lo, torch::Tensor Q_hi,
                         torch::Tensor K_lo, torch::Tensor K_hi,
                         torch::Tensor V_loc, torch::Tensor mu_V,
                         torch::Tensor out_wire) {
  int H = (int)Q_lo.size(0);
  int N_loc = (int)Q_lo.size(1);
  int total_toks = H * N_loc;
  int threads = 256;
  int warps_per_blk = threads / 32;
  int blocks = (total_toks + warps_per_blk - 1) / warps_per_blk;
  qba_pack_qkv_deco16_kernel<<<blocks, threads>>>(
      (const __nv_bfloat16 *)Q_lo.data_ptr(),
      (const __nv_bfloat16 *)Q_hi.data_ptr(),
      (const __nv_bfloat16 *)K_lo.data_ptr(),
      (const __nv_bfloat16 *)K_hi.data_ptr(),
      (const __nv_bfloat16 *)V_loc.data_ptr(),
      mu_V.data_ptr<float>(),
      out_wire.data_ptr<uint8_t>(),
      N_loc, H);
}

void qba_unpack_qkv_deco16(torch::Tensor in_wire, torch::Tensor mu_K_loc, torch::Tensor mu_V_loc,
                           torch::Tensor Q_lo_out, torch::Tensor Q_hi_out,
                           torch::Tensor K_lo_out, torch::Tensor K_hi_out,
                           torch::Tensor V_out, int P, int H_loc, int N_loc) {
  int total_toks = H_loc * P * N_loc;
  int threads = 256;
  int warps_per_blk = threads / 32;
  int blocks = (total_toks + warps_per_blk - 1) / warps_per_blk;
  qba_unpack_qkv_deco16_kernel<<<blocks, threads>>>(
      in_wire.data_ptr<uint8_t>(),
      mu_K_loc.data_ptr<float>(),
      mu_V_loc.data_ptr<float>(),
      (__nv_bfloat16 *)Q_lo_out.data_ptr(),
      (__nv_bfloat16 *)Q_hi_out.data_ptr(),
      (__nv_bfloat16 *)K_lo_out.data_ptr(),
      (__nv_bfloat16 *)K_hi_out.data_ptr(),
      (__nv_bfloat16 *)V_out.data_ptr(),
      P, H_loc, N_loc);
}

void qba_pack_o_fp8(torch::Tensor O_in, torch::Tensor out_wire, int P, int H_loc, int N_loc) {
  int total_toks = H_loc * P * N_loc;
  int threads = 256;
  int warps_per_blk = threads / 32;
  int blocks = (total_toks + warps_per_blk - 1) / warps_per_blk;
  qba_pack_o_fp8_kernel<<<blocks, threads>>>(
      (const __nv_bfloat16 *)O_in.data_ptr(),
      out_wire.data_ptr<uint8_t>(),
      P, H_loc, N_loc);
}

void qba_unpack_o_fp8(torch::Tensor in_wire, torch::Tensor O_out, int P, int H_loc, int N_loc) {
  int total_toks = N_loc * P * H_loc;
  int threads = 256;
  int warps_per_blk = threads / 32;
  int blocks = (total_toks + warps_per_blk - 1) / warps_per_blk;
  qba_unpack_o_fp8_kernel<<<blocks, threads>>>(
      in_wire.data_ptr<uint8_t>(),
      (__nv_bfloat16 *)O_out.data_ptr(),
      P, H_loc, N_loc);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qba_pack_qkv_deco16", &qba_pack_qkv_deco16);
  m.def("qba_unpack_qkv_deco16", &qba_unpack_qkv_deco16);
  m.def("qba_pack_o_fp8", &qba_pack_o_fp8);
  m.def("qba_unpack_o_fp8", &qba_unpack_o_fp8);
}
