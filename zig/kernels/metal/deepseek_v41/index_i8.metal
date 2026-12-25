// DeepSeek-V4.1 Metal 4 INT8 prompt indexer: exact integer group dots, then the scalar kernel's stated order.
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && (TF_CTL == 0)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Twice each E2M1 code's value, an exact int8 in [-12, 12]; -0.0 maps to 0, as a +0-seeded fp32 sum never ends -0.
constant constexpr int8_t tf_ix_i8lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// The query scales tf_ix_tile sums elementwise (tf_ix_ext_group): they can underflow, overflow or be NaN.
static inline uint tf_ix_i8_ext(const uint qsb) {
  return (qsb < 3u || qsb > 243u) ? 1u : 0u;
}

// A group's term before its key scale, as tf_ix_tile forms it: D/4 is the fp16 MMA's exact fp32 group sum.
static inline float tf_ix_i8_part(const int d, const uint ext, const float qs, const device uchar* qp,
                                  const device uchar* kp) {
  return ext != 0u ? tf_ix_ext_group(qp, kp, qs) : (float(d) * 0.25f) * qs;
}

// 32 rows x 64 keys a threadgroup: four INT8 NAX dots a head (one per 32-value group), INT32 sums, 13.8 KiB TGSM.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_ix_scores_i8(
    const device uchar* Q [[buffer(0)]], const device uchar* QS [[buffer(1)]], const device bfloat* W [[buffer(2)]],
    const device uchar* IK [[buffer(3)]], device float* S [[buffer(4)]], const device uchar* CM [[buffer(5)]],
    constant TfDsv41IxArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BM = 32u, BN = 64u, BK = 32u, NT = 128u, CAP = BM * BN / NT;
  const uint k0 = tg.x * BN, r0 = tg.y * BM;
  if (r0 >= a.rows || k0 >= a.keys) return;
  const uint r_lim = min(BM, a.rows - r0);
  const uint k_lim = min(BN, a.keys - k0);
  const uint vmax = (a.start + r0 + r_lim - 1u) / a.ratio;
  if (k0 >= vmax) {
    for (uint idx = tid; idx < r_lim * k_lim; idx += NT) {
      S[size_t(r0 + idx / k_lim) * a.out_stride + k0 + (idx % k_lim)] = -INFINITY;
    }
    return;
  }
  threadgroup uint tg_any[4];
  if (a.mask_stride != 0u) {
    const uint b0 = k0 / CBS;
    const uint nb = (k0 + k_lim - 1u) / CBS - b0 + 1u;
    bool hit = false;
    for (uint idx = tid; idx < r_lim * nb; idx += NT) {
      const uint rl = idx / nb, bl = idx % nb;
      const uint vis = (a.start + r0 + rl) / a.ratio;
      if ((b0 + bl) * CBS < vis && CM[size_t(r0 + rl) * a.mask_stride + b0 + bl] != 0u) hit = true;
    }
    const bool sg_hit = simd_any(hit);
    if (lane == 0u) tg_any[sg] = sg_hit ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tg_any[0] | tg_any[1] | tg_any[2] | tg_any[3]) == 0u) {
      for (uint idx = tid; idx < r_lim * k_lim; idx += NT) {
        S[size_t(r0 + idx / k_lim) * a.out_stride + k0 + (idx % k_lim)] = -INFINITY;
      }
      return;
    }
  }

  alignas(16) threadgroup int8_t Ktg[4 * BN * BK]; // [group][key][32]: the keys once for all 32 heads
  threadgroup float Ksc[4 * BN];
  alignas(16) threadgroup int8_t Qtg[4 * BM * BK]; // [group][row][32]: one head's queries
  threadgroup float Qsc[BM * 4];
  threadgroup uint Qext[BM];
  threadgroup float Qw[BM];
  for (uint i = tid; i < BN * 64u; i += NT) {
    const uint kl = i >> 6, by = i & 63u;
    const uchar b = IK[size_t(min(k0 + kl, a.keys - 1u)) * a.ik_stride + by];
    const uint at = ((by >> 4) * BN + kl) * BK + ((by & 15u) << 1);
    Ktg[at] = tf_ix_i8lut[b & 0xFu];
    Ktg[at + 1u] = tf_ix_i8lut[b >> 4];
  }
  for (uint i = tid; i < BN * 4u; i += NT) {
    const uint kl = i >> 2, g = i & 3u;
    Ksc[g * BN + kl] = tf_ix_e8m0(IK[size_t(min(k0 + kl, a.keys - 1u)) * a.ik_stride + ID / 2u + g]);
  }

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      int(BM), int(BN), int(BK), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
  using QE = metal::extents<int, int(BK), int(BM)>;
  using KE = metal::extents<int, int(BK), int(BN)>;
  auto tq0 = metal::tensor<threadgroup int8_t, QE, metal::tensor_inline>(Qtg, QE{});
  auto tq1 = metal::tensor<threadgroup int8_t, QE, metal::tensor_inline>(Qtg + BM * BK, QE{});
  auto tq2 = metal::tensor<threadgroup int8_t, QE, metal::tensor_inline>(Qtg + 2u * BM * BK, QE{});
  auto tq3 = metal::tensor<threadgroup int8_t, QE, metal::tensor_inline>(Qtg + 3u * BM * BK, QE{});
  auto tk0 = metal::tensor<threadgroup int8_t, KE, metal::tensor_inline>(Ktg, KE{});
  auto tk1 = metal::tensor<threadgroup int8_t, KE, metal::tensor_inline>(Ktg + BN * BK, KE{});
  auto tk2 = metal::tensor<threadgroup int8_t, KE, metal::tensor_inline>(Ktg + 2u * BN * BK, KE{});
  auto tk3 = metal::tensor<threadgroup int8_t, KE, metal::tensor_inline>(Ktg + 3u * BN * BK, KE{});
  auto d0 = op.template get_destination_cooperative_tensor<decltype(tq0), decltype(tk0), int32_t>();
  auto d1 = op.template get_destination_cooperative_tensor<decltype(tq0), decltype(tk0), int32_t>();
  auto d2 = op.template get_destination_cooperative_tensor<decltype(tq0), decltype(tk0), int32_t>();
  auto d3 = op.template get_destination_cooperative_tensor<decltype(tq0), decltype(tk0), int32_t>();
  float sacc[CAP];
  UNR for (uint i = 0u; i < CAP; ++i) sacc[i] = 0.0f;

  for (uint h = 0u; h < IH; ++h) {
    for (uint i = tid; i < BM * 64u; i += NT) {
      const uint rl = i >> 6, by = i & 63u;
      const uchar b = Q[size_t(min(r0 + rl, a.rows - 1u)) * QROW + h * (ID / 2u) + by];
      const uint at = ((by >> 4) * BM + rl) * BK + ((by & 15u) << 1);
      Qtg[at] = tf_ix_i8lut[b & 0xFu];
      Qtg[at + 1u] = tf_ix_i8lut[b >> 4];
    }
    if (tid < BM) {
      const uint r_idx = min(r0 + tid, a.rows - 1u);
      uint ext = 0u;
      UNR for (uint g = 0u; g < 4u; ++g) {
        const uint qsb = QS[size_t(r_idx) * QSROW + h * 4u + g];
        Qsc[tid * 4u + g] = tf_ix_e8m0(qsb);
        ext |= tf_ix_i8_ext(qsb) << g;
      }
      Qext[tid] = ext;
      // the row's weight times the softmax scale once, in fp32, before any head meets a score
      Qw[tid] = float(W[size_t(r_idx) * a.w_stride + h]) * a.w_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tq0, tk0, d0);
    op.run(tq1, tk1, d1);
    op.run(tq2, tk2, d2);
    op.run(tq3, tk3, d3);
    UNR for (ushort i = 0; i < CAP; ++i) {
      if (!d0.is_valid_element(i)) continue;
      auto idx = d0.get_multidimensional_index(i);
      const uint kl = uint(idx[0]), rl = uint(idx[1]);
      const uint ext = Qext[rl];
      const device uchar* qh = Q + size_t(min(r0 + rl, a.rows - 1u)) * QROW + h * (ID / 2u);
      const device uchar* kh = IK + size_t(min(k0 + kl, a.keys - 1u)) * a.ik_stride;
      const float p0 = tf_ix_i8_part(d0[i], ext & 1u, Qsc[rl * 4u], qh, kh);
      const float p1 = tf_ix_i8_part(d1[i], ext & 2u, Qsc[rl * 4u + 1u], qh + 16u, kh + 16u);
      const float p2 = tf_ix_i8_part(d2[i], ext & 4u, Qsc[rl * 4u + 2u], qh + 32u, kh + 32u);
      const float p3 = tf_ix_i8_part(d3[i], ext & 8u, Qsc[rl * 4u + 3u], qh + 48u, kh + 48u);
      const float k01 = (p0 * Ksc[kl]) + (p1 * Ksc[BN + kl]);
      const float prod = k01 + ((p2 * Ksc[2u * BN + kl]) + (p3 * Ksc[3u * BN + kl]));
      sacc[i] += tf_ix_relu(prod) * Qw[rl];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  UNR for (ushort i = 0; i < CAP; ++i) {
    if (!d0.is_valid_element(i)) continue;
    auto idx = d0.get_multidimensional_index(i);
    const uint kl = uint(idx[0]), rl = uint(idx[1]);
    if (rl >= r_lim || kl >= k_lim) continue;
    const uint row = r0 + rl, key = k0 + kl;
    const uint visible = (a.start + row) / a.ratio;
    const bool live = key < visible && (a.mask_stride == 0u || CM[size_t(row) * a.mask_stride + key / CBS] != 0u);
    S[size_t(row) * a.out_stride + key] = live ? sacc[i] : -INFINITY;
  }
}
#endif
