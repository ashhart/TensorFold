// DeepSeek-V4.1 Metal 4 NAX 64x64x32 and vectorized 32x64x32 INT8 prefill indexer (0-ULP bit-exact companion).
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

struct TfDsv41IxDirectArgs {
  uint rows, keys, start, ratio, total_rows, row_off, out_stride, w_stride, ik_stride, mask_stride;
  float w_scale;
};

// Exact 2*E2M1 integer LUT: every FP4 nibble * 2 is an exact signed int8 in [-12, +12].
constant constexpr int8_t tf_ix_i8lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

inline char4 tf_ix_i8_quad(uint pair2) {
  return char4(tf_ix_i8lut[pair2 & 0xFu], tf_ix_i8lut[(pair2 >> 4u) & 0xFu],
               tf_ix_i8lut[(pair2 >> 8u) & 0xFu], tf_ix_i8lut[(pair2 >> 12u) & 0xFu]);
}

// Pre-unpacks FP4 Q/QS/W into 32-row contiguous tiles [rows/32][32][4][32][32] int8 for L2/TLB locality.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_ix_unpack_q_i8(
    const device uchar* Q [[buffer(0)]], const device uchar* QS [[buffer(1)]],
    const device bfloat* W [[buffer(2)]], device int8_t* Q_i8 [[buffer(3)]],
    device float* Qsc_f [[buffer(4)]], device float* W_t [[buffer(5)]],
    constant TfDsv41IxDirectArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint h = tg.y;
  const uint rl = tid >> 2u;
  const uint r = tg.x * 32u + rl;
  const uint g = tid & 3u;
  if (r >= a.rows) return;
  const device uint* qu = (const device uint*)(Q + size_t(r) * QROW + h * 64u + g * 16u);
  const uint4 raw = uint4(qu[0], qu[1], qu[2], qu[3]);
  const size_t q_row = (size_t(tg.x) * (IH * 4u) + h * 4u + g) * 32u + rl;
  device char4* dst4 = (device char4*)(Q_i8 + q_row * 32u);
  UNR for (uint w = 0u; w < 4u; ++w) {
    const uint v = raw[w];
    dst4[2u * w] = tf_ix_i8_quad(v & 0xFFFFu);
    dst4[2u * w + 1u] = tf_ix_i8_quad(v >> 16u);
  }
  const uchar sc = QS[size_t(r) * QSROW + h * 4u + g];
  Qsc_f[q_row] = tf_ix_e8m0(sc) * 0.25f;
  if (g == 0u) W_t[(size_t(tg.x) * IH + h) * 32u + rl] = float(W[size_t(r) * a.w_stride + h]) * a.w_scale;
}

// Exact INT8xINT8->INT32 Metal 4 NAX 32x64x32 (4-SG, 1 MMA/group, float4 Ksc, 2-row Qsc/W, 9 KiB TGSM, 1 barrier).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_ix_scores_nax_i8_32x32(
    device const int8_t* Q_i8 [[buffer(0)]],
    device const float* Qsc_f [[buffer(1)]],
    device const float* W_t [[buffer(2)]],
    device const uchar* IK [[buffer(3)]],
    device float* S [[buffer(4)]],
    device const uchar* CM [[buffer(5)]],
    constant TfDsv41IxDirectArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BM = 32u, BN = 64u, BK = 32u, NSG = 4u, NT = 128u;
  const uint k0 = tg.x * BN;
  const uint r0 = tg.y * BM;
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

  alignas(16) threadgroup int8_t Ktg[4 * BN * BK];
  threadgroup float Ksc[4 * BN];

  if (a.mask_stride != 0u) {
    threadgroup uint* tg_any = (threadgroup uint*)Ktg;
    const uint b0 = k0 / CBS, nb = (k0 + k_lim - 1u) / CBS - b0 + 1u;
    bool hit = false;
    for (uint idx = tid; idx < r_lim * nb; idx += NT) {
      const uint rl = idx / nb, bl = idx % nb;
      const uint vis = (a.start + r0 + rl) / a.ratio;
      if ((b0 + bl) * CBS < vis && CM[size_t(r0 + rl) * a.mask_stride + b0 + bl] != 0u) hit = true;
    }
    const bool sg_hit = simd_any(hit);
    if (lane == 0u) tg_any[sg] = sg_hit ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint any_hit = 0u;
    UNR for (uint s = 0u; s < NSG; ++s) any_hit |= tg_any[s];
    if (any_hit == 0u) {
      for (uint idx = tid; idx < r_lim * k_lim; idx += NT) {
        S[size_t(r0 + idx / k_lim) * a.out_stride + k0 + (idx % k_lim)] = -INFINITY;
      }
      return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Unpack 64 keys x 4 groups once across all 32 heads (9 KiB TGSM total).
  UNR for (uint tk = 0u; tk < 2u; ++tk) {
    const uint kl = tk * 32u + (tid >> 2u), g = tid & 3u;
    const uint k_idx = min(k0 + kl, a.keys - 1u);
    const device uchar* kp = IK + size_t(k_idx) * a.ik_stride;
    const device uint* ku = (const device uint*)(kp + g * 16u);
    const uint4 raw = uint4(ku[0], ku[1], ku[2], ku[3]);
    threadgroup char4* dst4 = (threadgroup char4*)(Ktg + (g * BN + kl) * BK);
    UNR for (uint w = 0u; w < 4u; ++w) {
      const uint v = raw[w];
      dst4[2u * w] = tf_ix_i8_quad(v & 0xFFFFu);
      dst4[2u * w + 1u] = tf_ix_i8_quad(v >> 16u);
    }
    Ksc[g * BN + kl] = tf_ix_e8m0(kp[ID / 2u + g]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_mul = mpp::tensor_ops::matmul2d_descriptor(
      int(BM), int(BN), int(BK), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<d_mul, metal::execution_simdgroups<int(NSG)>> op_mul;
  auto tK_ref = metal::tensor<threadgroup int8_t, metal::extents<int, int(BK), int(BN)>, metal::tensor_inline>(
      Ktg, metal::extents<int, int(BK), int(BN)>{});
  auto tQ_ref = metal::tensor<device int8_t, metal::extents<int, int(BK), int(BM)>, metal::tensor_inline>(
      (device int8_t*)Q_i8, metal::extents<int, int(BK), int(BM)>{});
  auto acc = op_mul.template get_destination_cooperative_tensor<decltype(tQ_ref), decltype(tK_ref), int32_t>();
  constexpr ushort CAP = 16u;

  if (r_lim == BM) {
    const uint r0_l = uint(acc.get_multidimensional_index(ushort(0))[1]);
    const uint r1_l = uint(acc.get_multidimensional_index(ushort(4))[1]);
    const uint c0_l = uint(acc.get_multidimensional_index(ushort(0))[0]);
    const uint c1_l = uint(acc.get_multidimensional_index(ushort(8))[0]);
    const size_t tr = size_t((a.row_off + r0) >> 5u);
    const device int8_t* q_tile = Q_i8 + tr * (IH * 4u * BM * BK);
    const device float* qsc_tile = Qsc_f + tr * (IH * 4u * BM);
    const device float* w_tile = W_t + tr * (IH * BM);
    float4 sa00 = float4(0.0f), sa10 = float4(0.0f), sa01 = float4(0.0f), sa11 = float4(0.0f);
    for (uint h = 0u; h < IH; ++h) {
      const float w0 = w_tile[h * BM + r0_l], w1 = w_tile[h * BM + r1_l];
      float4 p00, p10, p01, p11;
      UNR for (uint g = 0u; g < 4u; ++g) {
        const uint hg = h * 4u + g;
        auto tQ = metal::tensor<device int8_t, metal::extents<int, int(BK), int(BM)>, metal::tensor_inline>(
            (device int8_t*)(q_tile + hg * (BM * BK)), metal::extents<int, int(BK), int(BM)>{});
        const float q0 = qsc_tile[hg * BM + r0_l], q1 = qsc_tile[hg * BM + r1_l];
        auto tK = metal::tensor<threadgroup int8_t, metal::extents<int, int(BK), int(BN)>, metal::tensor_inline>(
            Ktg + g * (BN * BK), metal::extents<int, int(BK), int(BN)>{});
        op_mul.run(tQ, tK, acc);
        const float4 k0 = *(const threadgroup float4*)(Ksc + g * BN + c0_l);
        const float4 k1 = *(const threadgroup float4*)(Ksc + g * BN + c1_l);
        const float4 s00 = q0 * k0, s10 = q1 * k0, s01 = q0 * k1, s11 = q1 * k1;
        const float4 a00 = float4(float(acc[0]), float(acc[1]), float(acc[2]), float(acc[3]));
        const float4 a10 = float4(float(acc[4]), float(acc[5]), float(acc[6]), float(acc[7]));
        const float4 a01 = float4(float(acc[8]), float(acc[9]), float(acc[10]), float(acc[11]));
        const float4 a11 = float4(float(acc[12]), float(acc[13]), float(acc[14]), float(acc[15]));
        if (g == 0u) {
          p00 = a00 * s00;
          p10 = a10 * s10;
          p01 = a01 * s01;
          p11 = a11 * s11;
        } else if (g < 3u) {
          p00 = fma(a00, s00, p00);
          p10 = fma(a10, s10, p10);
          p01 = fma(a01, s01, p01);
          p11 = fma(a11, s11, p11);
        } else {
          const float4 pr00 = fma(a00, s00, p00), pr10 = fma(a10, s10, p10);
          const float4 pr01 = fma(a01, s01, p01), pr11 = fma(a11, s11, p11);
          sa00 = fma(select(float4(0.0f), pr00, !(pr00 <= 0.0f)), w0, sa00);
          sa10 = fma(select(float4(0.0f), pr10, !(pr10 <= 0.0f)), w1, sa10);
          sa01 = fma(select(float4(0.0f), pr01, !(pr01 <= 0.0f)), w0, sa01);
          sa11 = fma(select(float4(0.0f), pr11, !(pr11 <= 0.0f)), w1, sa11);
        }
      }
    }
    const uint row0 = r0 + r0_l, row1 = r0 + r1_l;
    const uint vis0 = (a.start + row0) / a.ratio, vis1 = (a.start + row1) / a.ratio;
    UNR for (uint j = 0u; j < 4u; ++j) {
      if (c0_l + j < k_lim) {
        const uint key = k0 + c0_l + j;
        const bool l0 = key < vis0 && (a.mask_stride == 0u || CM[size_t(row0) * a.mask_stride + key / CBS] != 0u);
        const bool l1 = key < vis1 && (a.mask_stride == 0u || CM[size_t(row1) * a.mask_stride + key / CBS] != 0u);
        S[size_t(row0) * a.out_stride + key] = l0 ? sa00[j] : -INFINITY;
        S[size_t(row1) * a.out_stride + key] = l1 ? sa10[j] : -INFINITY;
      }
      if (c1_l + j < k_lim) {
        const uint key = k0 + c1_l + j;
        const bool l0 = key < vis0 && (a.mask_stride == 0u || CM[size_t(row0) * a.mask_stride + key / CBS] != 0u);
        const bool l1 = key < vis1 && (a.mask_stride == 0u || CM[size_t(row1) * a.mask_stride + key / CBS] != 0u);
        S[size_t(row0) * a.out_stride + key] = l0 ? sa01[j] : -INFINITY;
        S[size_t(row1) * a.out_stride + key] = l1 ? sa11[j] : -INFINITY;
      }
    }
  } else {
    const size_t tr = size_t((a.row_off + r0) >> 5u);
    const device int8_t* q_tile = Q_i8 + tr * (IH * 4u * BM * BK);
    const device float* qsc_tile = Qsc_f + tr * (IH * 4u * BM);
    const device float* w_tile = W_t + tr * (IH * BM);
    float sacc[CAP];
    UNR for (ushort i = 0u; i < CAP; ++i) sacc[i] = 0.0f;
    for (uint h = 0u; h < IH; ++h) {
      const device float* wh = w_tile + h * BM;
      float p0[CAP];
      UNR for (uint g = 0u; g < 4u; ++g) {
        const uint hg = h * 4u + g;
        auto tQ = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            (device int8_t*)(q_tile + hg * (BM * BK)), metal::dextents<int32_t, 2>(int(BK), int(r_lim)));
        const device float* qsh = qsc_tile + hg * BM;
        auto tK = metal::tensor<threadgroup int8_t, metal::extents<int, int(BK), int(BN)>, metal::tensor_inline>(
            Ktg + g * (BN * BK), metal::extents<int, int(BK), int(BN)>{});
        op_mul.run(tQ, tK, acc);
        UNR for (ushort i = 0u; i < CAP; ++i) {
          if (!acc.is_valid_element(i)) continue;
          auto idx = acc.get_multidimensional_index(i);
          const uint kl = uint(idx[0]), rl = uint(idx[1]);
          if (rl >= r_lim) continue;
          const float sc = qsh[rl] * Ksc[g * BN + kl];
          if (g == 0u) p0[i] = float(acc[i]) * sc;
          else if (g < 3u) p0[i] = fma(float(acc[i]), sc, p0[i]);
          else {
            const float pr = fma(float(acc[i]), sc, p0[i]);
            sacc[i] = fma(select(0.0f, pr, !(pr <= 0.0f)), wh[rl], sacc[i]);
          }
        }
      }
    }
    UNR for (ushort i = 0u; i < CAP; ++i) {
      if (!acc.is_valid_element(i)) continue;
      auto idx = acc.get_multidimensional_index(i);
      const uint kl = uint(idx[0]), rl = uint(idx[1]);
      if (rl >= r_lim || kl >= k_lim) continue;
      const uint row = r0 + rl, key = k0 + kl;
      const uint visible = (a.start + row) / a.ratio;
      const bool live = key < visible && (a.mask_stride == 0u || CM[size_t(row) * a.mask_stride + key / CBS] != 0u);
      S[size_t(row) * a.out_stride + key] = live ? sacc[i] : -INFINITY;
    }
  }
}
#endif
