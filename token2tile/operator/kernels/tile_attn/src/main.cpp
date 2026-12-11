#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <optional>

void launch_cluster_attn(const void *q, const void *kp, const void *vp, const void *ub,
                         const void *qperm, void *out, void *lse, const void *qsz,
                         const void *ksz, int H, int N, int CQ, int *ws,
                         bool rebuild_plan, bool is_bf16, cudaStream_t stream);

void launch_cluster_attn_fp8(const void *q, const void *kp_fp8, const void *k_scale,
                             const void *vp_fp8, const void *v_amax_ch, const void *ub,
                             const void *qperm, void *out, void *lse, const void *qsz,
                             const void *ksz, int H, int N, int CQ, int *ws,
                             bool rebuild_plan, bool is_bf16, cudaStream_t stream);

void launch_tail_merge(const void *attn_out, const void *attn_lse, const void *QU,
                       const void *cks, const void *sumv, const void *ksz,
                       const void *union_bits, const void *qlab, const void *qperm,
                       const void *lam_s, const void *tailw, const void *sinks,
                       void *out, int H, int N, int CQ, bool is_bf16, bool tail_is_bf16,
                       cudaStream_t stream, const void *Q_in = nullptr, const void *UqT_in = nullptr);

void launch_tail_merge_fp8(const void *attn_out, const void *attn_lse, const void *QU,
                           const void *cks, const void *sumv_fp8, const void *sumv_scale_ch,
                           const void *ksz, const void *union_bits, const void *qlab,
                           const void *qperm, const void *tailw, const void *sinks,
                           void *out, int H, int N, int CQ, bool is_bf16, cudaStream_t stream,
                           const void *Q_in = nullptr, const void *UqT_in = nullptr);

void launch_cluster_attn_fp8_arm4e(
    const void *q, const void *mu_k,
    const void *kp_fp8, const void *k_scale,
    const void *vp_fp8, const void *v_res_scale_ch,
    const void *v_mean_scaled,
    const void *kp_pin, const void *vp_pin,
    const void *ub, const void *qperm,
    void *out, void *lse,
    const void *qsz, const void *ksz,
    int H, int N, int CQ, int pin_tail, int pin_cap,
    int *ws, bool rebuild_plan, bool is_bf16, cudaStream_t stream);

void tile_attn_planned_nvfp4_zp_launch(
    const void *q, const void *mu_k, const void *mu_v, const void *v_cv, const void *gs_k,
    const void *kp_nv4, const void *sf_k, const void *vp_nv4, const void *sv_rel,
    const void *q_cluster_size, const void *k_cluster_size,
    const void *union_bits, const void *qperm,
    void *attn_out, void *attn_lse,
    int H, int N, int CQ, int *ws, bool rebuild_plan, bool is_bf16,
    cudaStream_t stream);

static long plan_workspace_ints(int H, int N, int CQ, int qtile = 64) {
  const long split_mult = ((long)H * N <= 65536L) ? 4L : 1L;
  const long max_tasks =
      split_mult * static_cast<long>(H) * (CQ + (N + qtile - 1) / qtile + 1);
  const long task_offset = (static_cast<long>(H) * 2049 + 4 + 3) & ~3L;
  return task_offset + 8 * max_tasks + static_cast<long>(H) * CQ;
}

static void run_impl(torch::Tensor q, torch::Tensor kp, torch::Tensor vp,
                     torch::Tensor q_cluster_size,
                     torch::Tensor k_cluster_size,
                     torch::Tensor union_bits, torch::Tensor QU,
                     torch::Tensor cks, torch::Tensor sumv,
                     torch::Tensor lam_s, torch::Tensor qlab,
                     torch::Tensor qperm, torch::Tensor tailw,
                     torch::Tensor out, torch::Tensor plan_workspace,
                     bool rebuild_plan,
                     c10::optional<torch::Tensor> sinks,
                     c10::optional<torch::Tensor> attn_out_buf,
                     c10::optional<torch::Tensor> attn_lse_buf) {
  const int H = static_cast<int>(q.size(0));
  const int N = static_cast<int>(q.size(1));
  const int CQ = static_cast<int>(q_cluster_size.size(1));
  const bool is_bf16 = (q.scalar_type() == torch::kBFloat16);
  auto stream = at::cuda::getCurrentCUDAStream();

  torch::Tensor attn_out = (attn_out_buf.has_value() && attn_out_buf.value().defined())
                               ? attn_out_buf.value()
                               : torch::empty_like(out);
  torch::Tensor attn_lse = (attn_lse_buf.has_value() && attn_lse_buf.value().defined())
                               ? attn_lse_buf.value()
                               : torch::empty({H, N}, torch::TensorOptions().dtype(torch::kFloat32).device(q.device()));
  const void *sinks_ptr =
      (sinks.has_value() && sinks.value().defined() && sinks.value().numel() > 0)
          ? sinks.value().data_ptr()
          : nullptr;

  launch_cluster_attn(q.data_ptr(), kp.data_ptr(), vp.data_ptr(), union_bits.data_ptr(),
                      qperm.data_ptr(), attn_out.data_ptr(), attn_lse.data_ptr(),
                      q_cluster_size.data_ptr(), k_cluster_size.data_ptr(), H, N, CQ,
                      plan_workspace.data_ptr<int>(), rebuild_plan, is_bf16, stream.stream());
  const bool tail_is_bf16 = (QU.scalar_type() == torch::kBFloat16);
  launch_tail_merge(attn_out.data_ptr(), attn_lse.data_ptr(), QU.data_ptr(), cks.data_ptr(),
                    sumv.data_ptr(), k_cluster_size.data_ptr(), union_bits.data_ptr(),
                    qlab.data_ptr(), qperm.data_ptr(), lam_s.data_ptr(), tailw.data_ptr(),
                    sinks_ptr, out.data_ptr(), H, N, CQ, is_bf16, tail_is_bf16, stream.stream());
}

static void run_fp8_impl(torch::Tensor q, torch::Tensor kp_fp8, torch::Tensor k_scale,
                         torch::Tensor vp_fp8, torch::Tensor v_amax_ch,
                         torch::Tensor q_cluster_size,
                         torch::Tensor k_cluster_size,
                         torch::Tensor union_bits, torch::Tensor QU,
                         torch::Tensor cks, torch::Tensor sumv_fp8,
                         torch::Tensor sumv_scale_ch, torch::Tensor qlab,
                         torch::Tensor qperm, torch::Tensor tailw,
                         torch::Tensor out, torch::Tensor plan_workspace,
                         bool rebuild_plan,
                         c10::optional<torch::Tensor> sinks,
                         c10::optional<torch::Tensor> attn_out_buf,
                         c10::optional<torch::Tensor> attn_lse_buf) {
  const int H = static_cast<int>(q.size(0));
  const int N = static_cast<int>(q.size(1));
  const int CQ = static_cast<int>(q_cluster_size.size(1));
  const bool is_bf16 = (q.scalar_type() == torch::kBFloat16);
  auto stream = at::cuda::getCurrentCUDAStream();

  torch::Tensor attn_out = (attn_out_buf.has_value() && attn_out_buf.value().defined())
                               ? attn_out_buf.value()
                               : torch::empty_like(out);
  torch::Tensor attn_lse = (attn_lse_buf.has_value() && attn_lse_buf.value().defined())
                               ? attn_lse_buf.value()
                               : torch::empty({H, N}, torch::TensorOptions().dtype(torch::kFloat32).device(q.device()));
  const void *sinks_ptr =
      (sinks.has_value() && sinks.value().defined() && sinks.value().numel() > 0)
          ? sinks.value().data_ptr()
          : nullptr;

  launch_cluster_attn_fp8(q.data_ptr(), kp_fp8.data_ptr(), k_scale.data_ptr(),
                          vp_fp8.data_ptr(), v_amax_ch.data_ptr(), union_bits.data_ptr(),
                          qperm.data_ptr(), attn_out.data_ptr(), attn_lse.data_ptr(),
                          q_cluster_size.data_ptr(), k_cluster_size.data_ptr(), H, N, CQ,
                          plan_workspace.data_ptr<int>(), rebuild_plan, is_bf16, stream.stream());
  launch_tail_merge_fp8(attn_out.data_ptr(), attn_lse.data_ptr(), QU.data_ptr(), cks.data_ptr(),
                        sumv_fp8.data_ptr(), sumv_scale_ch.data_ptr(), k_cluster_size.data_ptr(),
                        union_bits.data_ptr(), qlab.data_ptr(), qperm.data_ptr(),
                        tailw.data_ptr(), sinks_ptr, out.data_ptr(), H, N, CQ, is_bf16, stream.stream());
}

void run(torch::Tensor q, torch::Tensor kp, torch::Tensor vp,
         torch::Tensor q_cluster_size, torch::Tensor k_cluster_size,
         torch::Tensor union_bits, torch::Tensor QU, torch::Tensor cks,
         torch::Tensor sumv, torch::Tensor lam_s, torch::Tensor qlab,
         torch::Tensor qperm, torch::Tensor tailw, torch::Tensor out,
         c10::optional<torch::Tensor> sinks = c10::nullopt,
         c10::optional<torch::Tensor> attn_out_buf = c10::nullopt,
         c10::optional<torch::Tensor> attn_lse_buf = c10::nullopt) {
  const int H = static_cast<int>(q.size(0));
  const int N = static_cast<int>(q.size(1));
  const int CQ = static_cast<int>(q_cluster_size.size(1));
  auto workspace = torch::empty(
      {plan_workspace_ints(H, N, CQ, 64)},
      torch::TensorOptions().dtype(torch::kInt32).device(q.device()));
  run_impl(q, kp, vp, q_cluster_size, k_cluster_size, union_bits, QU, cks,
           sumv, lam_s, qlab, qperm, tailw, out, workspace, true, sinks,
           attn_out_buf, attn_lse_buf);
}

void run_planned(torch::Tensor q, torch::Tensor kp, torch::Tensor vp,
                 torch::Tensor q_cluster_size,
                 torch::Tensor k_cluster_size,
                 torch::Tensor union_bits, torch::Tensor QU,
                 torch::Tensor cks, torch::Tensor sumv,
                 torch::Tensor lam_s, torch::Tensor qlab,
                 torch::Tensor qperm, torch::Tensor tailw,
                 torch::Tensor out, torch::Tensor plan_workspace,
                 bool rebuild_plan,
                 c10::optional<torch::Tensor> sinks = c10::nullopt,
                 c10::optional<torch::Tensor> attn_out_buf = c10::nullopt,
                 c10::optional<torch::Tensor> attn_lse_buf = c10::nullopt) {
  run_impl(q, kp, vp, q_cluster_size, k_cluster_size, union_bits, QU, cks,
           sumv, lam_s, qlab, qperm, tailw, out, plan_workspace,
           rebuild_plan, sinks, attn_out_buf, attn_lse_buf);
}

void run_fp8(torch::Tensor q, torch::Tensor kp_fp8, torch::Tensor k_scale,
             torch::Tensor vp_fp8, torch::Tensor v_scale,
             torch::Tensor q_cluster_size, torch::Tensor k_cluster_size,
             torch::Tensor union_bits, torch::Tensor QU, torch::Tensor cks,
             torch::Tensor sumv, torch::Tensor lam_s, torch::Tensor qlab,
             torch::Tensor qperm, torch::Tensor tailw, torch::Tensor out,
             c10::optional<torch::Tensor> sinks = c10::nullopt,
             c10::optional<torch::Tensor> attn_out_buf = c10::nullopt,
             c10::optional<torch::Tensor> attn_lse_buf = c10::nullopt) {
  const int H = static_cast<int>(q.size(0));
  const int N = static_cast<int>(q.size(1));
  const int CQ = static_cast<int>(q_cluster_size.size(1));
  auto workspace = torch::empty(
      {plan_workspace_ints(H, N, CQ, 64)},
      torch::TensorOptions().dtype(torch::kInt32).device(q.device()));
  run_fp8_impl(q, kp_fp8, k_scale, vp_fp8, v_scale, q_cluster_size, k_cluster_size,
               union_bits, QU, cks, sumv, lam_s, qlab, qperm, tailw, out, workspace,
               true, sinks, attn_out_buf, attn_lse_buf);
}

void run_planned_fp8(torch::Tensor q, torch::Tensor kp_fp8, torch::Tensor k_scale,
                     torch::Tensor vp_fp8, torch::Tensor v_scale,
                     torch::Tensor q_cluster_size, torch::Tensor k_cluster_size,
                     torch::Tensor union_bits, torch::Tensor QU, torch::Tensor cks,
                     torch::Tensor sumv, torch::Tensor lam_s, torch::Tensor qlab,
                     torch::Tensor qperm, torch::Tensor tailw, torch::Tensor out,
                     torch::Tensor plan_workspace, bool rebuild_plan,
                     c10::optional<torch::Tensor> sinks = c10::nullopt,
                     c10::optional<torch::Tensor> attn_out_buf = c10::nullopt,
                     c10::optional<torch::Tensor> attn_lse_buf = c10::nullopt) {
  run_fp8_impl(q, kp_fp8, k_scale, vp_fp8, v_scale, q_cluster_size, k_cluster_size,
               union_bits, QU, cks, sumv, lam_s, qlab, qperm, tailw, out, plan_workspace,
               rebuild_plan, sinks, attn_out_buf, attn_lse_buf);
}

void run_planned_attn(torch::Tensor q, torch::Tensor kp, torch::Tensor vp,
                      torch::Tensor q_cluster_size,
                      torch::Tensor k_cluster_size,
                      torch::Tensor union_bits, torch::Tensor qperm,
                      torch::Tensor attn_out, torch::Tensor attn_lse,
                      torch::Tensor plan_workspace, bool rebuild_plan) {
  const int H = static_cast<int>(q.size(0));
  const int N = static_cast<int>(q.size(1));
  const int CQ = static_cast<int>(q_cluster_size.size(1));
  const bool is_bf16 = (q.scalar_type() == torch::kBFloat16);
  auto stream = at::cuda::getCurrentCUDAStream();
  launch_cluster_attn(q.data_ptr(), kp.data_ptr(), vp.data_ptr(), union_bits.data_ptr(),
                      qperm.data_ptr(), attn_out.data_ptr(), attn_lse.data_ptr(),
                      q_cluster_size.data_ptr(), k_cluster_size.data_ptr(), H, N, CQ,
                      plan_workspace.data_ptr<int>(), rebuild_plan, is_bf16, stream.stream());
}

void run_planned_attn_arm4e(
    torch::Tensor q, torch::Tensor mu_k,
    torch::Tensor kp_fp8, torch::Tensor k_scale,
    torch::Tensor vp_fp8, torch::Tensor v_res_scale_ch,
    torch::Tensor v_mean_scaled,
    c10::optional<torch::Tensor> kp_pin, c10::optional<torch::Tensor> vp_pin,
    torch::Tensor q_cluster_size, torch::Tensor k_cluster_size,
    torch::Tensor union_bits, torch::Tensor qperm,
    torch::Tensor attn_out, torch::Tensor attn_lse,
    torch::Tensor plan_workspace, bool rebuild_plan, int pin_tail) {
  const int H = static_cast<int>(q.size(0));
  const int N = static_cast<int>(q.size(1));
  const int CQ = static_cast<int>(q_cluster_size.size(1));
  const bool is_bf16 = (q.scalar_type() == torch::kBFloat16);
  const void *kpin_ptr = (kp_pin.has_value() && kp_pin.value().defined() && kp_pin.value().numel() > 0)
                             ? kp_pin.value().data_ptr() : nullptr;
  const void *vpin_ptr = (vp_pin.has_value() && vp_pin.value().defined() && vp_pin.value().numel() > 0)
                             ? vp_pin.value().data_ptr() : nullptr;
  const int pin_cap = (kpin_ptr != nullptr) ? static_cast<int>(kp_pin.value().size(1)) : 0;
  auto stream = at::cuda::getCurrentCUDAStream();
  launch_cluster_attn_fp8_arm4e(
      q.data_ptr(), mu_k.data_ptr(),
      kp_fp8.data_ptr(), k_scale.data_ptr(),
      vp_fp8.data_ptr(), v_res_scale_ch.data_ptr(),
      v_mean_scaled.data_ptr(), kpin_ptr, vpin_ptr,
      union_bits.data_ptr(), qperm.data_ptr(),
      attn_out.data_ptr(), attn_lse.data_ptr(),
      q_cluster_size.data_ptr(), k_cluster_size.data_ptr(),
      H, N, CQ, pin_tail, pin_cap,
      plan_workspace.data_ptr<int>(), rebuild_plan, is_bf16, stream.stream());
}

void run_planned_attn_nvfp4_zp(
    torch::Tensor q, torch::Tensor mu_k, torch::Tensor mu_v,
    torch::Tensor v_cv, torch::Tensor gs_k,
    torch::Tensor kp_nv4, torch::Tensor sf_k,
    torch::Tensor vp_nv4, torch::Tensor sv_rel,
    torch::Tensor q_cluster_size, torch::Tensor k_cluster_size,
    torch::Tensor union_bits, torch::Tensor qperm,
    torch::Tensor attn_out, torch::Tensor attn_lse,
    torch::Tensor plan_workspace, bool rebuild_plan) {
  const int H = static_cast<int>(q.size(0));
  const int N = static_cast<int>(q.size(1));
  const int CQ = static_cast<int>(q_cluster_size.size(1));
  const bool is_bf16 = (q.scalar_type() == torch::kBFloat16);
  auto stream = at::cuda::getCurrentCUDAStream();
  tile_attn_planned_nvfp4_zp_launch(
      q.data_ptr(), mu_k.data_ptr(), mu_v.data_ptr(), v_cv.data_ptr(), gs_k.data_ptr(),
      kp_nv4.data_ptr(), sf_k.data_ptr(), vp_nv4.data_ptr(), sv_rel.data_ptr(),
      q_cluster_size.data_ptr(), k_cluster_size.data_ptr(),
      union_bits.data_ptr(), qperm.data_ptr(),
      attn_out.data_ptr(), attn_lse.data_ptr(),
      H, N, CQ, plan_workspace.data_ptr<int>(), rebuild_plan, is_bf16, stream.stream());
}

void run_tail_merge(torch::Tensor attn_out, torch::Tensor attn_lse,
                    torch::Tensor QU, torch::Tensor cks, torch::Tensor sumv,
                    torch::Tensor k_cluster_size, torch::Tensor union_bits,
                    torch::Tensor qlab, torch::Tensor qperm,
                    torch::Tensor lam_s, torch::Tensor tailw,
                    torch::Tensor out, int CQ,
                    c10::optional<torch::Tensor> sinks = c10::nullopt,
                    c10::optional<torch::Tensor> Q_in = c10::nullopt,
                    c10::optional<torch::Tensor> UqT_in = c10::nullopt) {
  const int H = static_cast<int>(attn_out.size(0));
  const int N = static_cast<int>(attn_out.size(1));
  const bool is_bf16 = (attn_out.scalar_type() == torch::kBFloat16);
  auto stream = at::cuda::getCurrentCUDAStream();
  const void *sinks_ptr =
      (sinks.has_value() && sinks.value().defined() && sinks.value().numel() > 0)
          ? sinks.value().data_ptr()
          : nullptr;
  const void *q_ptr =
      (Q_in.has_value() && Q_in.value().defined() && Q_in.value().numel() > 0)
          ? Q_in.value().data_ptr()
          : nullptr;
  const void *uqt_ptr =
      (UqT_in.has_value() && UqT_in.value().defined() && UqT_in.value().numel() > 0)
          ? UqT_in.value().data_ptr()
          : nullptr;
  const bool tail_is_bf16 = (QU.scalar_type() == torch::kBFloat16) || (q_ptr != nullptr && is_bf16);
  launch_tail_merge(attn_out.data_ptr(), attn_lse.data_ptr(), QU.data_ptr(), cks.data_ptr(),
                    sumv.data_ptr(), k_cluster_size.data_ptr(), union_bits.data_ptr(),
                    qlab.data_ptr(), qperm.data_ptr(), lam_s.data_ptr(), tailw.data_ptr(),
                    sinks_ptr, out.data_ptr(), H, N, CQ, is_bf16, tail_is_bf16, stream.stream(),
                    q_ptr, uqt_ptr);
}

void run_tail_merge_fp8(torch::Tensor attn_out, torch::Tensor attn_lse,
                        torch::Tensor QU, torch::Tensor cks,
                        torch::Tensor sumv_fp8, torch::Tensor sumv_scale_ch,
                        torch::Tensor k_cluster_size, torch::Tensor union_bits,
                        torch::Tensor qlab, torch::Tensor qperm,
                        torch::Tensor tailw, torch::Tensor out, int CQ,
                        c10::optional<torch::Tensor> sinks = c10::nullopt,
                        c10::optional<torch::Tensor> Q_in = c10::nullopt,
                        c10::optional<torch::Tensor> UqT_in = c10::nullopt) {
  const int H = static_cast<int>(attn_out.size(0));
  const int N = static_cast<int>(attn_out.size(1));
  const bool is_bf16 = (attn_out.scalar_type() == torch::kBFloat16);
  auto stream = at::cuda::getCurrentCUDAStream();
  const void *sinks_ptr =
      (sinks.has_value() && sinks.value().defined() && sinks.value().numel() > 0)
          ? sinks.value().data_ptr()
          : nullptr;
  const void *q_ptr =
      (Q_in.has_value() && Q_in.value().defined() && Q_in.value().numel() > 0)
          ? Q_in.value().data_ptr()
          : nullptr;
  const void *uqt_ptr =
      (UqT_in.has_value() && UqT_in.value().defined() && UqT_in.value().numel() > 0)
          ? UqT_in.value().data_ptr()
          : nullptr;
  launch_tail_merge_fp8(attn_out.data_ptr(), attn_lse.data_ptr(), QU.data_ptr(), cks.data_ptr(),
                        sumv_fp8.data_ptr(), sumv_scale_ch.data_ptr(), k_cluster_size.data_ptr(),
                        union_bits.data_ptr(), qlab.data_ptr(), qperm.data_ptr(),
                        tailw.data_ptr(), sinks_ptr, out.data_ptr(), H, N, CQ, is_bf16, stream.stream(),
                        q_ptr, uqt_ptr);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run, "Fused cluster-union attention + tail merge + sink (SM120 BF16/FP16)",
        py::arg("q"), py::arg("kp"), py::arg("vp"),
        py::arg("q_cluster_size"), py::arg("k_cluster_size"),
        py::arg("union_bits"), py::arg("QU"), py::arg("cks"),
        py::arg("sumv"), py::arg("lam_s"), py::arg("qlab"),
        py::arg("qperm"), py::arg("tailw"), py::arg("out"),
        py::arg("sinks") = c10::nullopt,
        py::arg("attn_out_buf") = c10::nullopt,
        py::arg("attn_lse_buf") = c10::nullopt);
  m.def("run_planned", &run_planned,
        "Fused attention using a snapshot-owned task plan (SM120 BF16/FP16)",
        py::arg("q"), py::arg("kp"), py::arg("vp"),
        py::arg("q_cluster_size"), py::arg("k_cluster_size"),
        py::arg("union_bits"), py::arg("QU"), py::arg("cks"),
        py::arg("sumv"), py::arg("lam_s"), py::arg("qlab"),
        py::arg("qperm"), py::arg("tailw"), py::arg("out"),
        py::arg("plan_workspace"), py::arg("rebuild_plan"),
        py::arg("sinks") = c10::nullopt,
        py::arg("attn_out_buf") = c10::nullopt,
        py::arg("attn_lse_buf") = c10::nullopt);
  m.def("run_planned_attn", &run_planned_attn,
        "Exact sparse attention stage only (enables overlapping vstats/QU with attn_kernel)");
  m.def("run_planned_attn_arm4e", &run_planned_attn_arm4e,
        "Native SM120 Arm 4e Full 8/8 FP8 attention stage (K-Smooth 1x64 + ExpCast-FP8 + V-Smooth + BF16 pin_tail + PDL)");
  m.def("run_planned_attn_nvfp4_zp", &run_planned_attn_nvfp4_zp,
        "Native SM120 Zero-Padding Full 4/4 NVFP4 Warp-Specialized Unified attention stage");
  m.def("run_tail_merge", &run_tail_merge,
        "Tail MMA + exact merge + sink stage only",
        py::arg("attn_out"), py::arg("attn_lse"), py::arg("QU"), py::arg("cks"),
        py::arg("sumv"), py::arg("k_cluster_size"), py::arg("union_bits"),
        py::arg("qlab"), py::arg("qperm"), py::arg("lam_s"), py::arg("tailw"),
        py::arg("out"), py::arg("CQ"), py::arg("sinks") = c10::nullopt,
        py::arg("Q_in") = c10::nullopt, py::arg("UqT_in") = c10::nullopt);
  m.def("run_tail_merge_fp8", &run_tail_merge_fp8,
        "Native SM120 FP8 Tail MMA + exact merge + sink stage only",
        py::arg("attn_out"), py::arg("attn_lse"), py::arg("QU"), py::arg("cks"),
        py::arg("sumv_fp8"), py::arg("sumv_scale_ch"),
        py::arg("k_cluster_size"), py::arg("union_bits"),
        py::arg("qlab"), py::arg("qperm"), py::arg("tailw"),
        py::arg("out"), py::arg("CQ"), py::arg("sinks") = c10::nullopt,
        py::arg("Q_in") = c10::nullopt, py::arg("UqT_in") = c10::nullopt);
  m.def("run_fp8", &run_fp8,
        "SM120 Native FP8 mma.sync.m16n8k32 QTILE=64 2-CTA/SM attention + tail merge + sink",
        py::arg("q"), py::arg("kp_fp8"), py::arg("k_scale"),
        py::arg("vp_fp8"), py::arg("v_scale"),
        py::arg("q_cluster_size"), py::arg("k_cluster_size"),
        py::arg("union_bits"), py::arg("QU"), py::arg("cks"),
        py::arg("sumv"), py::arg("lam_s"), py::arg("qlab"),
        py::arg("qperm"), py::arg("tailw"), py::arg("out"),
        py::arg("sinks") = c10::nullopt,
        py::arg("attn_out_buf") = c10::nullopt,
        py::arg("attn_lse_buf") = c10::nullopt);
  m.def("run_planned_fp8", &run_planned_fp8,
        "SM120 Native FP8 mma.sync.m16n8k32 QTILE=64 2-CTA/SM planned attention + tail merge + sink",
        py::arg("q"), py::arg("kp_fp8"), py::arg("k_scale"),
        py::arg("vp_fp8"), py::arg("v_scale"),
        py::arg("q_cluster_size"), py::arg("k_cluster_size"),
        py::arg("union_bits"), py::arg("QU"), py::arg("cks"),
        py::arg("sumv"), py::arg("lam_s"), py::arg("qlab"),
        py::arg("qperm"), py::arg("tailw"), py::arg("out"),
        py::arg("plan_workspace"), py::arg("rebuild_plan"),
        py::arg("sinks") = c10::nullopt,
        py::arg("attn_out_buf") = c10::nullopt,
        py::arg("attn_lse_buf") = c10::nullopt);
}
