// DeepSeek-V4.1 Metal 4 NAX 64x64x32 prefill indexer (0-ULP bit-exact companion appended to index source).
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && (TF_CTL == 0)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
// Metal 4 NAX 64x64x32 prefill indexer: loads K once for all 32 heads, skips causal/masked tiles, 0-ULP bit-exact.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_ix_scores_nax(
    const device uchar* Q [[buffer(0)]], const device uchar* QS [[buffer(1)]], const device bfloat* W [[buffer(2)]],
    const device uchar* IK [[buffer(3)]], device float* S [[buffer(4)]], const device uchar* CM [[buffer(5)]],
    constant TfDsv41IxArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BM = 64u, BN = 64u, BK = 32u;
  const uint k0 = tg.x * BN, r0 = tg.y * BM;
  if (r0 >= a.rows || k0 >= a.keys) return;
  const uint r_lim = min(BM, a.rows - r0);
  const uint k_lim = min(BN, a.keys - k0);
  const uint vmax = (a.start + r0 + r_lim - 1u) / a.ratio;

  if (k0 >= vmax) {
    for (uint idx = tid; idx < r_lim * k_lim; idx += 128u) {
      S[size_t(r0 + idx / k_lim) * a.out_stride + k0 + (idx % k_lim)] = -INFINITY;
    }
    return;
  }

  threadgroup uint tg_any[4];
  if (a.mask_stride != 0u) {
    const uint b0 = k0 / CBS;
    const uint nb = (k0 + k_lim - 1u) / CBS - b0 + 1u;
    bool hit = false;
    for (uint idx = tid; idx < r_lim * nb; idx += 128u) {
      const uint rl = idx / nb, bl = idx % nb;
      const uint vis = (a.start + r0 + rl) / a.ratio;
      if ((b0 + bl) * CBS < vis && CM[size_t(r0 + rl) * a.mask_stride + b0 + bl] != 0u) hit = true;
    }
    const bool sg_hit = simd_any(hit);
    if (lane == 0u) tg_any[sg] = sg_hit ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tg_any[0] | tg_any[1] | tg_any[2] | tg_any[3]) == 0u) {
      for (uint idx = tid; idx < r_lim * k_lim; idx += 128u) {
        S[size_t(r0 + idx / k_lim) * a.out_stride + k0 + (idx % k_lim)] = -INFINITY;
      }
      return;
    }
  }

  // Load 64 keys x 128 dims once across all 32 heads, grouped as [4][64][32] half (16 KiB) + Ksc[64][4] (1 KiB).
  threadgroup half Ktg[4 * BN * BK];
  threadgroup float Ksc[BN * 4];
  threadgroup half Qtg[BM * BK];
  threadgroup float Qsc[BM * 4];
  threadgroup float Qw[BM];

  for (uint i = tid; i < BN * 64u; i += 128u) {
    const uint kl = i >> 6, by = i & 63u;
    const uint k_idx = min(k0 + kl, a.keys - 1u);
    const uchar b = IK[size_t(k_idx) * a.ik_stride + by];
    const uint g = by >> 4, d = (by & 15u) << 1;
    Ktg[(g * BN + kl) * BK + d] = half(tf_ix_flut[b & 0xFu]);
    Ktg[(g * BN + kl) * BK + d + 1u] = half(tf_ix_flut[b >> 4]);
  }
  for (uint i = tid; i < BN * 4u; i += 128u) {
    const uint kl = i >> 2, g = i & 3u;
    const uint k_idx = min(k0 + kl, a.keys - 1u);
    Ksc[i] = tf_ix_e8m0(IK[size_t(k_idx) * a.ik_stride + ID / 2u + g]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      int(BM), int(BN), int(BK), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
  auto tA = metal::tensor<threadgroup half, metal::extents<int, int(BK), int(BM)>, metal::tensor_inline>(
      Qtg, metal::extents<int, int(BK), int(BM)>{});
  auto tB0 = metal::tensor<threadgroup half, metal::extents<int, int(BK), int(BN)>, metal::tensor_inline>(
      Ktg, metal::extents<int, int(BK), int(BN)>{});
  auto sacc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
  auto p01 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
  auto p23 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
  UNR for (ushort i = 0; i < sacc.get_capacity(); ++i) sacc[i] = 0.0f;

  for (uint h = 0u; h < IH; ++h) {
    if (tid < BM) {
      const uint r_idx = min(r0 + tid, a.rows - 1u);
      Qw[tid] = float(W[size_t(r_idx) * a.w_stride + h]) * a.w_scale;
    }
    for (uint i = tid; i < BM * 4u; i += 128u) {
      const uint rl = i >> 2, g = i & 3u;
      const uint r_idx = min(r0 + rl, a.rows - 1u);
      Qsc[i] = tf_ix_e8m0(QS[size_t(r_idx) * QSROW + h * 4u + g]);
    }
    UNR for (uint g = 0u; g < 4u; ++g) {
      for (uint i = tid; i < BM * 16u; i += 128u) {
        const uint rl = i >> 4, by = i & 15u;
        const uint r_idx = min(r0 + rl, a.rows - 1u);
        const uchar b = Q[size_t(r_idx) * QROW + h * (ID / 2u) + g * 16u + by];
        Qtg[rl * BK + by * 2u] = half(tf_ix_flut[b & 0xFu]);
        Qtg[rl * BK + by * 2u + 1u] = half(tf_ix_flut[b >> 4]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto tB = metal::tensor<threadgroup half, metal::extents<int, int(BK), int(BN)>, metal::tensor_inline>(
          Ktg + g * BN * BK, metal::extents<int, int(BK), int(BN)>{});
      op.run(tA, tB, acc);
      UNR for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint kl = uint(idx[0]), rl = uint(idx[1]);
        const float term = (acc[i] * Qsc[rl * 4u + g]) * Ksc[kl * 4u + g];
        if (g == 0u) p01[i] = term;
        else if (g == 1u) p01[i] = p01[i] + term;
        else if (g == 2u) p23[i] = term;
        else sacc[i] += tf_ix_relu(p01[i] + (p23[i] + term)) * Qw[rl];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  UNR for (ushort i = 0; i < sacc.get_capacity(); ++i) {
    if (!sacc.is_valid_element(i)) continue;
    auto idx = sacc.get_multidimensional_index(i);
    const uint kl = uint(idx[0]), rl = uint(idx[1]);
    if (rl >= r_lim || kl >= k_lim) continue;
    const uint row = r0 + rl, key = k0 + kl;
    const uint visible = (a.start + row) / a.ratio;
    const bool live = key < visible && (a.mask_stride == 0u || CM[size_t(row) * a.mask_stride + key / CBS] != 0u);
    S[size_t(row) * a.out_stride + key] = live ? sacc[i] : -INFINITY;
  }
}
#endif
