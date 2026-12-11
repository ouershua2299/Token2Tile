#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

void kmeans_maintain_launch(
    const void* QU, const void* KU, const void* V,
    const void* cq0, const void* ck0,
    void* qlab, void* cq2, void* klab, void* ck2,
    void* qcounts, void* qperm, void* kcounts, void* kperm,
    void* V_sorted, void* sumv, void* lam_s,
    int H, int N, int CQ, int CK, int pin_tail,
    bool v_is_bf16, bool sumv_is_bf16, bool vout_is_fp16, const void* K, void* K_sorted,
    void* ws, cudaStream_t stream);

void kmeans_maintain_fp8_launch(
    const void* QU, const void* KU, const void* V, const void* K,
    const void* cq0, const void* ck0,
    void* qlab, void* cq2, void* klab, void* ck2,
    void* qcounts, void* qperm, void* kcounts, void* kperm,
    void* V_sorted_fp8, void* v_amax_ch,
    void* K_sorted_fp8, void* k_scale,
    void* sumv, void* lam_s,
    void* sumv_fp8, void* sumv_scale_ch,
    int H, int N, int CQ, int CK, int pin_tail,
    bool kv_is_bf16, void* ws, cudaStream_t stream);

size_t kmeans_maintain_ws_bytes(int H, int N, int CQ, int CK);

void reuse_vstats_launch(
    const void* V_sorted, const void* kcounts,
    void* sumv, void* lam_s,
    int H, int N, int CK,
    void* ws, cudaStream_t stream);

void reuse_vstats_gather_launch(
    const void* V, const void* kperm, const void* kcounts,
    void* V_sorted, void* sumv, void* lam_s,
    int H, int N, int CK, bool v_is_bf16, bool sumv_is_bf16,
    const void* K, void* K_sorted,
    void* ws, cudaStream_t stream);

void compute_cbase_launch(
    const void* kcounts, void* cbase,
    int H, int CK, cudaStream_t stream);

void reuse_vstats_gather_phase1_launch(
    const void* V, const void* kperm, const void* kcounts, const void* cbase,
    void* V_sorted, int H, int N, int CK, bool v_is_bf16, bool vout_is_fp16,
    const void* K, void* K_sorted, void* sumv_bf16,
    void* ws, cudaStream_t stream);

void reuse_vstats_gather_phase2_launch(
    const void* kcounts, const void* cbase,
    void* sumv, void* lam_s,
    int H, int N, int CK, bool sumv_is_bf16,
    void* ws, cudaStream_t stream);

void reuse_vstats_gather_fp8_launch(
    const void* V, const void* K, const void* kperm, const void* kcounts,
    void* V_sorted_fp8, void* v_amax_ch,
    void* K_sorted_fp8, void* k_scale,
    void* sumv, void* lam_s,
    void* sumv_fp8, void* sumv_scale_ch,
    int H, int N, int CK, bool kv_is_bf16,
    void* ws, cudaStream_t stream);

size_t reuse_vstats_ws_bytes(int H, int N, int CK);

void kmeans_cluster_only_launch(
    const void* QU, const void* KU,
    const void* cq0, const void* ck0,
    void* qlab, void* cq2, void* klab,
    void* ck_f16, void* cks_f16, void* cks_bf16,
    void* qcounts, void* qperm, void* kcounts, void* kperm,
    void* cbase_out, float scale,
    int H, int N, int CQ, int CK, int pin_tail,
    void* ws, cudaStream_t stream);

void proj_qk_fp8_launch(
    const void* Q, const void* Uq, void* QU_f16, void* QU_bf16,
    const void* K, const void* Uk, void* KU_f16,
    int H, int N, bool is_bf16, cudaStream_t stream);

void quant_arm4e_sm120_launch(
    const void* V, const void* K,
    const void* kperm, const void* kcounts, const void* cbase,
    void* mu_k, void* kp_fp8, void* k_scale,
    void* vp_buf_bf16, void* vp_fp8, void* v_res_scale_ch,
    void* v_mean_scaled, void* sumv_bf16, void* lam_s,
    void* kp_full, void* sumv_fp8, void* sumv_scale_ch,
    int H, int N, int CK, int pin_tail,
    bool kv_is_bf16, void* ws, cudaStream_t stream);

size_t quant_arm4e_ws_bytes(int H, int CK);

void quant_nvfp4_zp_sm120_launch(
    const void* V, const void* K, const void* kperm,
    const void* kcounts, const void* cbase,
    void* mu_k, void* mu_v, void* v_cv, void* gs_k,
    void* kp_nv4, void* sf_k, void* vp_nv4, void* sv_rel,
    void* sumv_bf16, void* lam_s,
    void* sumv_fp8, void* sumv_scale_ch,
    int H, int N, int CK, int pin_tail, bool kv_is_bf16,
    cudaStream_t st);
