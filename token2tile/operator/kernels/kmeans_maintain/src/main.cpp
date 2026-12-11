#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <optional>
#include "kernels.h"

namespace py = pybind11;

static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;

static void* ensure_ws(size_t bytes) {
    if (bytes > g_ws_bytes) {
        if (g_ws) cudaFree(g_ws);
        cudaMalloc(&g_ws, bytes);
        g_ws_bytes = bytes;
    }
    return g_ws;
}

void run(at::Tensor QU, at::Tensor KU, at::Tensor V, at::Tensor cq0, at::Tensor ck0,
         at::Tensor qlab, at::Tensor cq2, at::Tensor klab, at::Tensor ck2,
         at::Tensor qcounts, at::Tensor qperm,
         at::Tensor kcounts, at::Tensor kperm,
         at::Tensor V_sorted, at::Tensor sumv, at::Tensor lam_s,
         int pin_tail,
         c10::optional<at::Tensor> K = c10::nullopt,
         c10::optional<at::Tensor> K_sorted = c10::nullopt) {
    int H = (int)QU.size(0);
    int N = (int)QU.size(1);
    int CQ = (int)cq0.size(1);
    int CK = (int)ck0.size(1);
    TORCH_CHECK(pin_tail >= 0 && pin_tail <= N, "pin_tail must be in [0, N]");
    TORCH_CHECK(pin_tail == 0 || CK > 0, "pinned K maintenance requires a reserved cluster");

    size_t need = kmeans_maintain_ws_bytes(H, N, CQ, CK);
    void* ws = ensure_ws(need);
    const bool v_is_bf16 = (V.scalar_type() == torch::kBFloat16);
    const bool sumv_is_bf16 = (sumv.scalar_type() == torch::kBFloat16);
    const bool vout_is_fp16 = (V_sorted.scalar_type() == torch::kFloat16);
    const void* K_ptr = (K.has_value() && K.value().defined()) ? K.value().data_ptr() : nullptr;
    void* Ks_ptr = (K_sorted.has_value() && K_sorted.value().defined()) ? K_sorted.value().data_ptr() : nullptr;

    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    kmeans_maintain_launch(QU.data_ptr(), KU.data_ptr(), V.data_ptr(),
                           cq0.data_ptr(), ck0.data_ptr(),
                           qlab.data_ptr(), cq2.data_ptr(), klab.data_ptr(),
                           ck2.data_ptr(), qcounts.data_ptr(), qperm.data_ptr(),
                           kcounts.data_ptr(), kperm.data_ptr(),
                           V_sorted.data_ptr(), sumv.data_ptr(), lam_s.data_ptr(),
                           H, N, CQ, CK, pin_tail, v_is_bf16, sumv_is_bf16, vout_is_fp16, K_ptr, Ks_ptr, ws, st);
}

void run_fp8(at::Tensor QU, at::Tensor KU, at::Tensor V, at::Tensor K,
             at::Tensor cq0, at::Tensor ck0,
             at::Tensor qlab, at::Tensor cq2, at::Tensor klab, at::Tensor ck2,
             at::Tensor qcounts, at::Tensor qperm,
             at::Tensor kcounts, at::Tensor kperm,
             at::Tensor V_sorted_fp8, at::Tensor v_amax_ch,
             at::Tensor K_sorted_fp8, at::Tensor k_scale,
             at::Tensor sumv, at::Tensor lam_s,
             at::Tensor sumv_fp8, at::Tensor sumv_scale_ch,
             int pin_tail) {
    int H = (int)QU.size(0);
    int N = (int)QU.size(1);
    int CQ = (int)cq0.size(1);
    int CK = (int)ck0.size(1);
    size_t need = kmeans_maintain_ws_bytes(H, N, CQ, CK);
    void* ws = ensure_ws(need);
    const bool kv_is_bf16 = (V.scalar_type() == torch::kBFloat16);
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    kmeans_maintain_fp8_launch(
        QU.data_ptr(), KU.data_ptr(), V.data_ptr(), K.data_ptr(),
        cq0.data_ptr(), ck0.data_ptr(),
        qlab.data_ptr(), cq2.data_ptr(), klab.data_ptr(), ck2.data_ptr(),
        qcounts.data_ptr(), qperm.data_ptr(), kcounts.data_ptr(), kperm.data_ptr(),
        V_sorted_fp8.data_ptr(), v_amax_ch.data_ptr(),
        K_sorted_fp8.data_ptr(), k_scale.data_ptr(),
        sumv.data_ptr(), lam_s.data_ptr(),
        sumv_fp8.data_ptr(), sumv_scale_ch.data_ptr(),
        H, N, CQ, CK, pin_tail, kv_is_bf16, ws, st);
}

void run_vstats(at::Tensor V_sorted, at::Tensor kcounts,
                at::Tensor sumv, at::Tensor lam_s) {
    int H = (int)V_sorted.size(0);
    int N = (int)V_sorted.size(1);
    int CK = (int)kcounts.size(1);

    size_t need = reuse_vstats_ws_bytes(H, N, CK);
    void* ws = ensure_ws(need);

    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    reuse_vstats_launch(V_sorted.data_ptr(), kcounts.data_ptr(),
                        sumv.data_ptr(), lam_s.data_ptr(),
                        H, N, CK, ws, st);
}

void run_vstats_gather(at::Tensor V, at::Tensor kperm,
                       at::Tensor kcounts, at::Tensor V_sorted,
                       at::Tensor sumv, at::Tensor lam_s,
                       c10::optional<at::Tensor> K = c10::nullopt,
                       c10::optional<at::Tensor> K_sorted = c10::nullopt) {
    int H = (int)V.size(0);
    int N = (int)V.size(1);
    int CK = (int)kcounts.size(1);

    size_t need = reuse_vstats_ws_bytes(H, N, CK);
    void* ws = ensure_ws(need);
    const bool v_is_bf16 = (V.scalar_type() == torch::kBFloat16);
    const bool sumv_is_bf16 = (sumv.scalar_type() == torch::kBFloat16);
    const void* K_ptr = (K.has_value() && K.value().defined()) ? K.value().data_ptr() : nullptr;
    void* Ks_ptr = (K_sorted.has_value() && K_sorted.value().defined()) ? K_sorted.value().data_ptr() : nullptr;

    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    reuse_vstats_gather_launch(
        V.data_ptr(), kperm.data_ptr(), kcounts.data_ptr(),
        V_sorted.data_ptr(), sumv.data_ptr(), lam_s.data_ptr(),
        H, N, CK, v_is_bf16, sumv_is_bf16, K_ptr, Ks_ptr, ws, st);
}

void compute_cbase(at::Tensor kcounts, at::Tensor cbase) {
    int H = (int)kcounts.size(0);
    int CK = (int)kcounts.size(1);
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    compute_cbase_launch(kcounts.data_ptr(), cbase.data_ptr(), H, CK, st);
}

void run_vstats_gather_phase1(at::Tensor V, at::Tensor kperm,
                              at::Tensor kcounts, at::Tensor cbase,
                              at::Tensor V_sorted,
                              c10::optional<at::Tensor> K = c10::nullopt,
                              c10::optional<at::Tensor> K_sorted = c10::nullopt,
                              c10::optional<at::Tensor> sumv_bf16 = c10::nullopt) {
    int H = (int)V.size(0);
    int N = (int)V.size(1);
    int CK = (int)kcounts.size(1);
    size_t need = reuse_vstats_ws_bytes(H, N, CK);
    void* ws = ensure_ws(need);
    const bool v_is_bf16 = (V.scalar_type() == torch::kBFloat16);
    const bool vout_is_fp16 = (V_sorted.scalar_type() == torch::kFloat16);
    const void* K_ptr = (K.has_value() && K.value().defined()) ? K.value().data_ptr() : nullptr;
    void* Ks_ptr = (K_sorted.has_value() && K_sorted.value().defined()) ? K_sorted.value().data_ptr() : nullptr;
    void* sumv_bf16_ptr = (sumv_bf16.has_value() && sumv_bf16.value().defined() &&
                           sumv_bf16.value().scalar_type() == torch::kBFloat16)
                          ? sumv_bf16.value().data_ptr() : nullptr;
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    reuse_vstats_gather_phase1_launch(
        V.data_ptr(), kperm.data_ptr(), kcounts.data_ptr(), cbase.data_ptr(),
        V_sorted.data_ptr(), H, N, CK, v_is_bf16, vout_is_fp16, K_ptr, Ks_ptr, sumv_bf16_ptr, ws, st);
}

void run_vstats_gather_phase2(at::Tensor kcounts, at::Tensor cbase,
                              at::Tensor sumv, at::Tensor lam_s, int N) {
    int H = (int)kcounts.size(0);
    int CK = (int)kcounts.size(1);
    size_t need = reuse_vstats_ws_bytes(H, N, CK);
    void* ws = ensure_ws(need);
    const bool sumv_is_bf16 = (sumv.scalar_type() == torch::kBFloat16);
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    reuse_vstats_gather_phase2_launch(
        kcounts.data_ptr(), cbase.data_ptr(), sumv.data_ptr(), lam_s.data_ptr(),
        H, N, CK, sumv_is_bf16, ws, st);
}

void run_vstats_gather_fp8(at::Tensor V, at::Tensor K, at::Tensor kperm,
                           at::Tensor kcounts,
                           at::Tensor V_sorted_fp8, at::Tensor v_amax_ch,
                           at::Tensor K_sorted_fp8, at::Tensor k_scale,
                           at::Tensor sumv, at::Tensor lam_s,
                           at::Tensor sumv_fp8, at::Tensor sumv_scale_ch) {
    int H = (int)V.size(0);
    int N = (int)V.size(1);
    int CK = (int)kcounts.size(1);
    size_t need = reuse_vstats_ws_bytes(H, N, CK);
    void* ws = ensure_ws(need);
    const bool kv_is_bf16 = (V.scalar_type() == torch::kBFloat16);
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    reuse_vstats_gather_fp8_launch(
        V.data_ptr(), K.data_ptr(), kperm.data_ptr(), kcounts.data_ptr(),
        V_sorted_fp8.data_ptr(), v_amax_ch.data_ptr(),
        K_sorted_fp8.data_ptr(), k_scale.data_ptr(),
        sumv.data_ptr(), lam_s.data_ptr(),
        sumv_fp8.data_ptr(), sumv_scale_ch.data_ptr(),
        H, N, CK, kv_is_bf16, ws, st);
}


void run_cluster_only(at::Tensor QU, at::Tensor KU, at::Tensor cq0, at::Tensor ck0,
                      at::Tensor qlab, at::Tensor cq2, at::Tensor klab,
                      at::Tensor ck_f16, at::Tensor cks_f16,
                      c10::optional<at::Tensor> cks_bf16,
                      at::Tensor qcounts, at::Tensor qperm,
                      at::Tensor kcounts, at::Tensor kperm,
                      at::Tensor cbase_out, float scale, int pin_tail) {
    int H = (int)QU.size(0);
    int N = (int)QU.size(1);
    int CQ = (int)cq0.size(1);
    int CK = (int)ck0.size(1);
    size_t need = kmeans_maintain_ws_bytes(H, N, CQ, CK);
    void* ws = ensure_ws(need);
    void* cks_bf16_ptr = (cks_bf16.has_value() && cks_bf16.value().defined())
                         ? cks_bf16.value().data_ptr() : nullptr;
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    kmeans_cluster_only_launch(
        QU.data_ptr(), KU.data_ptr(), cq0.data_ptr(), ck0.data_ptr(),
        qlab.data_ptr(), cq2.data_ptr(), klab.data_ptr(),
        ck_f16.data_ptr(), cks_f16.data_ptr(), cks_bf16_ptr,
        qcounts.data_ptr(), qperm.data_ptr(), kcounts.data_ptr(), kperm.data_ptr(),
        cbase_out.data_ptr(), scale, H, N, CQ, CK, pin_tail, ws, st);
}

void run_proj_qk_fp8(at::Tensor Q, at::Tensor Uq, at::Tensor QU_f16,
                     c10::optional<at::Tensor> QU_bf16,
                     at::Tensor K, at::Tensor Uk, at::Tensor KU_f16) {
    int H = (int)Q.size(0);
    int N = (int)Q.size(1);
    bool is_bf16 = (Q.scalar_type() == torch::kBFloat16);
    void* qu_bf16_ptr = (QU_bf16.has_value() && QU_bf16.value().defined())
                        ? QU_bf16.value().data_ptr() : nullptr;
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    proj_qk_fp8_launch(
        Q.data_ptr(), Uq.data_ptr(), QU_f16.data_ptr(), qu_bf16_ptr,
        K.data_ptr(), Uk.data_ptr(), KU_f16.data_ptr(),
        H, N, is_bf16, st);
}

void run_quant_arm4e_sm120(
    at::Tensor V, at::Tensor K,
    at::Tensor kperm, at::Tensor kcounts, at::Tensor cbase,
    at::Tensor mu_k, at::Tensor kp_fp8, at::Tensor k_scale,
    at::Tensor vp_buf_bf16, at::Tensor vp_fp8, at::Tensor v_res_scale_ch,
    at::Tensor v_mean_scaled, at::Tensor sumv_bf16, at::Tensor lam_s,
    int pin_tail,
    c10::optional<at::Tensor> kp_full = c10::nullopt,
    c10::optional<at::Tensor> sumv_fp8 = c10::nullopt,
    c10::optional<at::Tensor> sumv_scale_ch = c10::nullopt)
{
    int H = (int)V.size(0);
    int N = (int)V.size(1);
    int CK = (int)kcounts.size(1);
    size_t need = quant_arm4e_ws_bytes(H, CK);
    void* ws = ensure_ws(need);
    const bool kv_is_bf16 = (V.scalar_type() == torch::kBFloat16);
    void* kfull_ptr = (kp_full.has_value() && kp_full.value().defined() && kp_full.value().numel() > 0)
                      ? kp_full.value().data_ptr() : nullptr;
    void* sv8_ptr = (sumv_fp8.has_value() && sumv_fp8.value().defined() && sumv_fp8.value().numel() > 0)
                    ? sumv_fp8.value().data_ptr() : nullptr;
    void* svs_ptr = (sumv_scale_ch.has_value() && sumv_scale_ch.value().defined() && sumv_scale_ch.value().numel() > 0)
                    ? sumv_scale_ch.value().data_ptr() : nullptr;
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    quant_arm4e_sm120_launch(
        V.data_ptr(), K.data_ptr(), kperm.data_ptr(), kcounts.data_ptr(), cbase.data_ptr(),
        mu_k.data_ptr(), kp_fp8.data_ptr(), k_scale.data_ptr(),
        vp_buf_bf16.data_ptr(), vp_fp8.data_ptr(), v_res_scale_ch.data_ptr(),
        v_mean_scaled.data_ptr(), sumv_bf16.data_ptr(), lam_s.data_ptr(),
        kfull_ptr, sv8_ptr, svs_ptr, H, N, CK, pin_tail, kv_is_bf16, ws, st);
}

void run_quant_nvfp4_zp_sm120(
    torch::Tensor V, torch::Tensor K,
    torch::Tensor kperm, torch::Tensor kcounts, torch::Tensor cbase,
    torch::Tensor mu_k, torch::Tensor mu_v, torch::Tensor v_cv, torch::Tensor gs_k,
    torch::Tensor kp_nv4, torch::Tensor sf_k, torch::Tensor vp_nv4, torch::Tensor sv_rel,
    torch::Tensor sumv_bf16, torch::Tensor lam_s,
    int pin_tail,
    c10::optional<torch::Tensor> sumv_fp8,
    c10::optional<torch::Tensor> sumv_scale_ch)
{
    int H = (int)V.size(0);
    int N = (int)V.size(1);
    int CK = (int)kcounts.size(1);
    bool kv_is_bf16 = (V.scalar_type() == torch::kBFloat16);
    void* sv8_ptr = (sumv_fp8.has_value() && sumv_fp8.value().defined() && sumv_fp8.value().numel() > 0)
                    ? sumv_fp8.value().data_ptr() : nullptr;
    void* svs_ptr = (sumv_scale_ch.has_value() && sumv_scale_ch.value().defined() && sumv_scale_ch.value().numel() > 0)
                    ? sumv_scale_ch.value().data_ptr() : nullptr;
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    quant_nvfp4_zp_sm120_launch(
        V.data_ptr(), K.data_ptr(), kperm.data_ptr(), kcounts.data_ptr(), cbase.data_ptr(),
        mu_k.data_ptr(), mu_v.data_ptr(), v_cv.data_ptr(), gs_k.data_ptr(),
        kp_nv4.data_ptr(), sf_k.data_ptr(), vp_nv4.data_ptr(), sv_rel.data_ptr(),
        sumv_bf16.data_ptr(), lam_s.data_ptr(), sv8_ptr, svs_ptr,
        H, N, CK, pin_tail, kv_is_bf16, st);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_quant_nvfp4_zp_sm120", &run_quant_nvfp4_zp_sm120,
          "SM120 Native Zero-Padding Full 4/4 NVFP4 quant-gather (K-Smooth+RHT128 + Per-Token V)",
          py::arg("V"), py::arg("K"), py::arg("kperm"), py::arg("kcounts"), py::arg("cbase"),
          py::arg("mu_k"), py::arg("mu_v"), py::arg("v_cv"), py::arg("gs_k"),
          py::arg("kp_nv4"), py::arg("sf_k"), py::arg("vp_nv4"), py::arg("sv_rel"),
          py::arg("sumv_bf16"), py::arg("lam_s"),
          py::arg("pin_tail") = 0,
          py::arg("sumv_fp8") = c10::nullopt, py::arg("sumv_scale_ch") = c10::nullopt);
    m.def("run_quant_arm4e_sm120", &run_quant_arm4e_sm120,
          "SM120 Native Arm 4e V3 single-pass K-Smooth + V-Smooth FP8 + sumv_fp8 + contiguous pin_tail quant-gather",
          py::arg("V"), py::arg("K"), py::arg("kperm"), py::arg("kcounts"), py::arg("cbase"),
          py::arg("mu_k"), py::arg("kp_fp8"), py::arg("k_scale"),
          py::arg("vp_buf_bf16"), py::arg("vp_fp8"), py::arg("v_res_scale_ch"),
          py::arg("v_mean_scaled"), py::arg("sumv_bf16"), py::arg("lam_s"),
          py::arg("pin_tail") = 0,
          py::arg("kp_full") = c10::nullopt,
          py::arg("sumv_fp8") = c10::nullopt, py::arg("sumv_scale_ch") = c10::nullopt);
    m.def("run_proj_qk_fp8", &run_proj_qk_fp8,
          "fused SM120 FP8 E4M3 Q@Uq + K@Uk projection (writes QU_f16, optional QU_bf16, KU_f16)");
    m.def("run", &run, "fused kmeans maintenance (FP16/BF16 + optional fused K gather)",
          py::arg("QU"), py::arg("KU"), py::arg("V"),
          py::arg("cq0"), py::arg("ck0"), py::arg("qlab"),
          py::arg("cq2"), py::arg("klab"), py::arg("ck2"),
          py::arg("qcounts"), py::arg("qperm"), py::arg("kcounts"),
          py::arg("kperm"), py::arg("V_sorted"), py::arg("sumv"),
          py::arg("lam_s"), py::arg("pin_tail") = 0,
          py::arg("K") = c10::nullopt, py::arg("K_sorted") = c10::nullopt);
    m.def("run_cluster_only", &run_cluster_only, "clustering + KU centroid sum + fused ck/cks/cks_bf16 (K/V gather overlaps with select_union on s1)");
    m.def("run_fp8", &run_fp8, "fused kmeans maintenance + per-channel V & per-token K FP8 quant-gather",
          py::arg("QU"), py::arg("KU"), py::arg("V"), py::arg("K"),
          py::arg("cq0"), py::arg("ck0"), py::arg("qlab"),
          py::arg("cq2"), py::arg("klab"), py::arg("ck2"),
          py::arg("qcounts"), py::arg("qperm"), py::arg("kcounts"),
          py::arg("kperm"), py::arg("V_sorted_fp8"), py::arg("v_amax_ch"),
          py::arg("K_sorted_fp8"), py::arg("k_scale"),
          py::arg("sumv"), py::arg("lam_s"),
          py::arg("sumv_fp8"), py::arg("sumv_scale_ch"),
          py::arg("pin_tail") = 0);
    m.def("run_vstats", &run_vstats,
          "reuse V sums from cluster-sorted V");
    m.def("run_vstats_gather", &run_vstats_gather,
          "gather cluster-sorted V (+ optional K) and compute reuse V sums (FP16/BF16)",
          py::arg("V"), py::arg("kperm"), py::arg("kcounts"),
          py::arg("V_sorted"), py::arg("sumv"), py::arg("lam_s"),
          py::arg("K") = c10::nullopt, py::arg("K_sorted") = c10::nullopt);
    m.def("compute_cbase", &compute_cbase, "prefix sum of kcounts -> cbase");
    m.def("run_vstats_gather_phase1", &run_vstats_gather_phase1,
          "phase 1: gather_v_permute_chunked_kernel using cached cbase",
          py::arg("V"), py::arg("kperm"), py::arg("kcounts"), py::arg("cbase"),
          py::arg("V_sorted"), py::arg("K") = c10::nullopt, py::arg("K_sorted") = c10::nullopt,
          py::arg("sumv_bf16") = c10::nullopt);
    m.def("run_vstats_gather_phase2", &run_vstats_gather_phase2,
          "phase 2: finalize + vred + vscale (overlaps with attn_kernel on side stream)");
    m.def("run_vstats_gather_fp8", &run_vstats_gather_fp8,
          "reuse fused per-channel V & per-token K FP8 quant-gather + FP8 sumv",
          py::arg("V"), py::arg("K"), py::arg("kperm"), py::arg("kcounts"),
          py::arg("V_sorted_fp8"), py::arg("v_amax_ch"),
          py::arg("K_sorted_fp8"), py::arg("k_scale"),
          py::arg("sumv"), py::arg("lam_s"),
          py::arg("sumv_fp8"), py::arg("sumv_scale_ch"));
}
