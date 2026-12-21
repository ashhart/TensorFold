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
struct TfDsv41IxDirectArgs {
  uint rows, keys, start, ratio, total_rows, row_off, out_stride, w_stride, ik_stride, mask_stride;
  float w_scale;
};

inline float2 tf_ix_fp4_pair(uint b) {
  const uint mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
  const uint signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
  return float2(as_type<half2>(mags | signs));
}

template <typename DstPtr>
inline void tf_ix_nax_stage32_any(DstPtr dst, uint4 raw, uchar scode) {
  if (scode > 240u) {
    if (scode == 255u) {
      UNR for (uint j = 0u; j < 32u; ++j) dst[j] = bfloat(NAN);
      return;
    }
    const int d = int(scode) - 127, d1 = d / 2;
    const float f1 = 16384.0f * as_type<float>(uint(d1 + 127) << 23);
    const float f2 = as_type<float>(uint(d - d1 + 127) << 23);
    UNR for (uint w = 0u; w < 4u; ++w) {
      const uint v = raw[w];
      UNR for (uint b = 0u; b < 4u; ++b) {
        const float2 p = (tf_ix_fp4_pair((v >> (8u * b)) & 0xFFu) * f1) * f2;
        dst[8u * w + 2u * b] = bfloat(p.x);
        dst[8u * w + 2u * b + 1u] = bfloat(p.y);
      }
    }
    return;
  }
  const float sc = as_type<float>((uint(scode) + 14u) << 23);
  UNR for (uint w = 0u; w < 4u; ++w) {
    const uint v = raw[w];
    const float2 p0 = tf_ix_fp4_pair(v & 0xFFu) * sc;
    const float2 p1 = tf_ix_fp4_pair((v >> 8u) & 0xFFu) * sc;
    const float2 p2 = tf_ix_fp4_pair((v >> 16u) & 0xFFu) * sc;
    const float2 p3 = tf_ix_fp4_pair((v >> 24u) & 0xFFu) * sc;
    dst[8u * w + 0u] = bfloat(p0.x); dst[8u * w + 1u] = bfloat(p0.y);
    dst[8u * w + 2u] = bfloat(p1.x); dst[8u * w + 3u] = bfloat(p1.y);
    dst[8u * w + 4u] = bfloat(p2.x); dst[8u * w + 5u] = bfloat(p2.y);
    dst[8u * w + 6u] = bfloat(p3.x); dst[8u * w + 7u] = bfloat(p3.y);
  }
}

// 0-ULP bit-exact pre-unpack of FP4 Q -> head-major Q_bf [32][rows][128] bf16 and W_t [32][rows] f32.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_ix_unpack_q_bf16(
    const device uchar* Q [[buffer(0)]], const device uchar* QS [[buffer(1)]],
    const device bfloat* W [[buffer(2)]], device bfloat* Q_bf [[buffer(3)]],
    device float* W_t [[buffer(4)]], constant TfDsv41IxDirectArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint h = tg.y;
  const uint r = tg.x * 32u + (tid >> 2u);
  const uint g = tid & 3u;
  if (r >= a.rows) return;
  const device uint* qu = (const device uint*)(Q + size_t(r) * QROW + h * 64u + g * 16u);
  const uint4 raw = uint4(qu[0], qu[1], qu[2], qu[3]);
  const uchar sc = QS[size_t(r) * QSROW + h * 4u + g];
  device bfloat* dst = Q_bf + (size_t(h) * a.rows + r) * 128u + g * 32u;
  if (sc > 240u) {
    tf_ix_nax_stage32_any(dst, raw, sc);
  } else {
    const float fsc = as_type<float>((uint(sc) + 14u) << 23);
    UNR for (uint w = 0u; w < 4u; ++w) {
      const uint v = raw[w];
      const float2 p0 = tf_ix_fp4_pair(v & 0xFFu) * fsc;
      const float2 p1 = tf_ix_fp4_pair((v >> 8u) & 0xFFu) * fsc;
      const float2 p2 = tf_ix_fp4_pair((v >> 16u) & 0xFFu) * fsc;
      const float2 p3 = tf_ix_fp4_pair((v >> 24u) & 0xFFu) * fsc;
      *(device bfloat4*)(dst + 8u * w) = bfloat4(float4(p0.x, p0.y, p1.x, p1.y));
      *(device bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p2.x, p2.y, p3.x, p3.y));
    }
  }
  if (g == 0u) W_t[size_t(h) * a.rows + r] = float(W[size_t(r) * a.w_stride + h]) * a.w_scale;
}

// Direct-device Q_bf16 Metal 4 NAX indexer (BM x 64 x 128): exactly 16 KiB TGSM (2 TGs/core), 1 barrier total!
template <uint BM, uint NSG>
inline void tf_dsv41_ix_scores_nax_direct_body(
    const device bfloat* Q_bf, const device float* W_t, const device uchar* IK,
    device float* S, const device uchar* CM, constant TfDsv41IxDirectArgs& a,
    threadgroup bfloat (&Ktg)[64 * 128], uint2 tg, uint tid, uint sg, uint lane) {
  constexpr uint BN = 64u, BK = 128u, NT = NSG * 32u;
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

  if (a.mask_stride != 0u) {
    threadgroup uint* tg_any = (threadgroup uint*)Ktg;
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

  // Load and pre-scale 64 keys x 128 dims ONCE across all 32 heads (16.0 KiB exact -> 2 TGs/core).
  for (uint i = tid; i < BN * 4u; i += NT) {
    const uint kl = i >> 2u, g = i & 3u;
    const uint k_idx = min(k0 + kl, a.keys - 1u);
    const device uchar* kp = IK + size_t(k_idx) * a.ik_stride;
    const device uint* ku = (const device uint*)(kp + g * 16u);
    const uint4 raw = uint4(ku[0], ku[1], ku[2], ku[3]);
    const uchar sc = kp[ID / 2u + g];
    threadgroup bfloat* dst = Ktg + kl * BK + g * 32u;
    if (sc > 240u) {
      tf_ix_nax_stage32_any(dst, raw, sc);
    } else {
      const float fsc = as_type<float>((uint(sc) + 14u) << 23);
      UNR for (uint w = 0u; w < 4u; ++w) {
        const uint v = raw[w];
        const float2 p0 = tf_ix_fp4_pair(v & 0xFFu) * fsc;
        const float2 p1 = tf_ix_fp4_pair((v >> 8u) & 0xFFu) * fsc;
        const float2 p2 = tf_ix_fp4_pair((v >> 16u) & 0xFFu) * fsc;
        const float2 p3 = tf_ix_fp4_pair((v >> 24u) & 0xFFu) * fsc;
        *(threadgroup bfloat4*)(dst + 8u * w) = bfloat4(float4(p0.x, p0.y, p1.x, p1.y));
        *(threadgroup bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p2.x, p2.y, p3.x, p3.y));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_mul = mpp::tensor_ops::matmul2d_descriptor(
      int(BM), int(BN), int(BK), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<d_mul, metal::execution_simdgroups<int(NSG)>> op_mul;
  auto tK = metal::tensor<threadgroup bfloat, metal::extents<int, int(BK), int(BN)>, metal::tensor_inline>(
      Ktg, metal::extents<int, int(BK), int(BN)>{});
  auto tQ_ref = metal::tensor<device bfloat, metal::extents<int, int(BK), int(BM)>, metal::tensor_inline>(
      (device bfloat*)Q_bf, metal::extents<int, int(BK), int(BM)>{});
  auto sacc = op_mul.template get_destination_cooperative_tensor<decltype(tQ_ref), decltype(tK), float>();
  auto acc = op_mul.template get_destination_cooperative_tensor<decltype(tQ_ref), decltype(tK), float>();
  UNR for (ushort i = 0; i < sacc.get_capacity(); ++i) sacc[i] = 0.0f;

  // ZERO barriers inside the 32-head loop! Full BK=128 NAX matmul per head.
  if (r_lim == BM) {
    for (uint h = 0u; h < IH; ++h) {
      const size_t rbase = size_t(h) * a.total_rows + a.row_off + r0;
      auto tQ = metal::tensor<device bfloat, metal::extents<int, int(BK), int(BM)>, metal::tensor_inline>(
          (device bfloat*)(Q_bf + rbase * BK), metal::extents<int, int(BK), int(BM)>{});
      op_mul.run(tQ, tK, acc);
      const device float* wh = W_t + rbase;
      UNR for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        sacc[i] += tf_ix_relu(acc[i]) * wh[uint(idx[1])];
      }
    }
  } else {
    for (uint h = 0u; h < IH; ++h) {
      const size_t rbase = size_t(h) * a.total_rows + a.row_off + r0;
      auto tQ = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
          (device bfloat*)(Q_bf + rbase * BK), metal::dextents<int32_t, 2>(int(BK), int(r_lim)));
      op_mul.run(tQ, tK, acc);
      const device float* wh = W_t + rbase;
      UNR for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint rl = uint(idx[1]);
        if (rl < r_lim) sacc[i] += tf_ix_relu(acc[i]) * wh[rl];
      }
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

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_ix_scores_nax_direct_64(
    const device bfloat* Q_bf [[buffer(0)]], const device float* W_t [[buffer(1)]],
    const device uchar* IK [[buffer(2)]], device float* S [[buffer(3)]],
    const device uchar* CM [[buffer(4)]], constant TfDsv41IxDirectArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat Ktg[64 * 128];
  tf_dsv41_ix_scores_nax_direct_body<64u, 4u>(Q_bf, W_t, IK, S, CM, a, Ktg, tg, tid, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_ix_scores_nax_direct_128(
    const device bfloat* Q_bf [[buffer(0)]], const device float* W_t [[buffer(1)]],
    const device uchar* IK [[buffer(2)]], device float* S [[buffer(3)]],
    const device uchar* CM [[buffer(4)]], constant TfDsv41IxDirectArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat Ktg[64 * 128];
  tf_dsv41_ix_scores_nax_direct_body<128u, 8u>(Q_bf, W_t, IK, S, CM, a, Ktg, tg, tid, sg, lane);
}
#endif
