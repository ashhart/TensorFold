// Metal 4 dense EXL3 prefill: 1-pass 128x128 Hadamard dequant to BF16 + native dynamic-K matmul2d(64, 128).
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

struct TfExl3DeqArgs {
  uint k, n, su_signs, sv_signs;
  ulong tile_k_stride, tile_n_stride;
};
static_assert(sizeof(TfExl3DeqArgs) == 32, "TfExl3DeqArgs ABI mismatch");

struct TfExl3DeqBatchItem {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  ulong dst_off;
  ulong tile_k_stride;
  ulong tile_n_stride;
  uint su_signs, sv_signs;
};
struct TfExl3DeqBatchArgs {
  uint k, n, groups, pad0;
  TfExl3DeqBatchItem g[16];
};
static_assert(sizeof(TfExl3DeqBatchItem) == 56 && sizeof(TfExl3DeqBatchArgs) == 912, "TfExl3DeqBatchArgs ABI mismatch");

struct TfExl3BfGemmArgs {
  uint rows, k, n, x_stride;
  uint y_stride, has_bias, output_f32, pad0;
};
static_assert(sizeof(TfExl3BfGemmArgs) == 32, "TfExl3BfGemmArgs ABI mismatch");

struct TfExl3BfRopeArgs {
  uint rows, k, n, head_dim;
  uint positions, has_bias, pad0, pad1;
};
static_assert(sizeof(TfExl3BfRopeArgs) == 32, "TfExl3BfRopeArgs ABI mismatch");

struct TfExl3BfWoaArgs {
  uint rows, kg, ol, groups;
  uint bias_mask, pad0, pad1, pad2;
  ulong bias[16];
};
static_assert(sizeof(TfExl3BfWoaArgs) == 160, "TfExl3BfWoaArgs ABI mismatch");

struct TfExl3BfSwigluArgs {
  uint rows, n;
  float limit;
  uint pad0;
};
static_assert(sizeof(TfExl3BfSwigluArgs) == 16, "TfExl3BfSwigluArgs ABI mismatch");

inline float tf_exl3_deq_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void tf_exl3_deq_hadamard128(thread float (&v)[4], uint lane) {
  #pragma clang loop unroll(full)
  for (uint d = 1u; d < 32u; d *= 2u) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

template <uint B>
inline uint tf_exl3_deq_ext16(uint w0, uint w1, uint w2, uint w3, uint w4) {
  constexpr uint wi = B >> 5, bo = B & 31u;
  const uint hi = (wi == 0u) ? w0 : (wi == 1u ? w1 : (wi == 2u ? w2 : (wi == 3u ? w3 : w4)));
  const uint lo = (wi == 0u) ? w1 : (wi == 1u ? w2 : (wi == 2u ? w3 : w4));
  if constexpr (bo <= 16u) return uint(ushort(hi >> (16u - bo)));
  else return uint(ushort(uint(as_type<ulong>(uint2(lo, hi)) >> (48u - bo))));
}

template <bool ALIGNED4>
inline uint tf_exl3_deq_u32(const device uchar* p, uint idx) {
  if constexpr (ALIGNED4) return reinterpret_cast<const device uint*>(p)[idx];
  const device ushort* h = reinterpret_cast<const device ushort*>(p);
  return uint(h[2u * idx]) | (uint(h[2u * idx + 1u]) << 16u);
}

// One 128x128 Hadamard block: unpack 8x8 trellis tiles -> H_128 along N -> H_128 along K * sv * su -> W_eff[N, K] bf16.
template <uint HALVES, bool IS_MCG>
inline void tf_exl3_deq_hadamard_impl(
    const device uchar* trellis, const device ushort* su, const device ushort* sv,
    device bfloat* w_eff, uint k, uint n, ulong ks, ulong ns, uint su_signs, uint sv_signs,
    uint2 blk, uint sg, uint lane, threadgroup half* tile) {
  constexpr uint W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1, O1 = (HALVES + 1u) >> 1;
  constexpr float INV_SQRT128 = 0.08838834764831845f;
  const uint k_blk = blk.x, n_blk = blk.y;
  const uint k0 = k_blk * 128u, n0 = n_blk * 128u;
  if (k0 >= k || n0 >= n) return;
  const uint kt = k_blk * 8u + sg;
  const uint sub = lane & 7u, hi_k = (lane >> 3u) & 1u, nt_pair = lane >> 4u;
  const uint p_base = sub * 32u + hi_k * 16u;
  const uint start0 = ((p_base >> 1u) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5u, rs = 32u - (start0 & 31u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u);
  const uint s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u);
  const uint s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);
  const uint s4 = (s3 + 1u == W32) ? 0u : (s3 + 1u);
  const uint s5 = (s4 + 1u == W32) ? 0u : (s4 + 1u);
  const device uchar* row_ptr = trellis + ulong(kt) * ks + ulong(n_blk * 8u) * ns;
  const bool aligned4 = ((ulong(row_ptr) | ns) & 3ul) == 0ul;
  auto pair = [&](uint sa, uint sb) -> half2 {
    if constexpr (IS_MCG) return tf_exl3_nax_mcg_h2(sa, sb);
    else return tf_exl3_nax_mul1_h2(sa, sb);
  };
  auto load_tile = [&](const device uchar* tp, thread uint& w0, thread uint& w1, thread uint& w2,
                       thread uint& w3, thread uint& w4) {
    uint a0, a1, a2, a3 = 0u, a4 = 0u, a5 = 0u;
    if (aligned4) {
      a0 = tf_exl3_deq_u32<true>(tp, s0); a1 = tf_exl3_deq_u32<true>(tp, s1); a2 = tf_exl3_deq_u32<true>(tp, s2);
      if constexpr (HALVES >= 7u) a3 = tf_exl3_deq_u32<true>(tp, s3);
      if constexpr (HALVES >= 12u) a4 = tf_exl3_deq_u32<true>(tp, s4);
      if constexpr (HALVES >= 16u) a5 = tf_exl3_deq_u32<true>(tp, s5);
    } else {
      a0 = tf_exl3_deq_u32<false>(tp, s0); a1 = tf_exl3_deq_u32<false>(tp, s1); a2 = tf_exl3_deq_u32<false>(tp, s2);
      if constexpr (HALVES >= 7u) a3 = tf_exl3_deq_u32<false>(tp, s3);
      if constexpr (HALVES >= 12u) a4 = tf_exl3_deq_u32<false>(tp, s4);
      if constexpr (HALVES >= 16u) a5 = tf_exl3_deq_u32<false>(tp, s5);
    }
    w0 = uint(as_type<ulong>(uint2(a1, a0)) >> rs);
    w1 = uint(as_type<ulong>(uint2(a2, a1)) >> rs);
    w2 = (HALVES >= 7u) ? uint(as_type<ulong>(uint2(a3, a2)) >> rs) : 0u;
    w3 = (HALVES >= 12u) ? uint(as_type<ulong>(uint2(a4, a3)) >> rs) : 0u;
    w4 = (HALVES >= 16u) ? uint(as_type<ulong>(uint2(a5, a4)) >> rs) : 0u;
  };
  for (uint np = 0u; np < 4u; ++np) {
    const uint nt_loc = np * 2u + nt_pair;
    uint w0, w1, w2, w3, w4;
    load_tile(row_ptr + ulong(nt_loc) * ns, w0, w1, w2, w3, w4);
    const half2 p0 = pair(tf_exl3_deq_ext16<0u>(w0,w1,w2,w3,w4), tf_exl3_deq_ext16<O1>(w0,w1,w2,w3,w4));
    const half2 p1 = pair(tf_exl3_deq_ext16<HALVES>(w0,w1,w2,w3,w4), tf_exl3_deq_ext16<HALVES+O1>(w0,w1,w2,w3,w4));
    const half2 p2 = pair(tf_exl3_deq_ext16<2u*HALVES>(w0,w1,w2,w3,w4), tf_exl3_deq_ext16<2u*HALVES+O1>(w0,w1,w2,w3,w4));
    const half2 p3 = pair(tf_exl3_deq_ext16<3u*HALVES>(w0,w1,w2,w3,w4), tf_exl3_deq_ext16<3u*HALVES+O1>(w0,w1,w2,w3,w4));
    const half2 p4 = pair(tf_exl3_deq_ext16<4u*HALVES>(w0,w1,w2,w3,w4), tf_exl3_deq_ext16<4u*HALVES+O1>(w0,w1,w2,w3,w4));
    const half2 p5 = pair(tf_exl3_deq_ext16<5u*HALVES>(w0,w1,w2,w3,w4), tf_exl3_deq_ext16<5u*HALVES+O1>(w0,w1,w2,w3,w4));
    const half2 p6 = pair(tf_exl3_deq_ext16<6u*HALVES>(w0,w1,w2,w3,w4), tf_exl3_deq_ext16<6u*HALVES+O1>(w0,w1,w2,w3,w4));
    const half2 p7 = pair(tf_exl3_deq_ext16<7u*HALVES>(w0,w1,w2,w3,w4), tf_exl3_deq_ext16<7u*HALVES+O1>(w0,w1,w2,w3,w4));
    const uint kbase = sg * 16u + hi_k * 4u, nc0 = nt_loc * 16u + sub, nc8 = nc0 + 8u;
    tile[(kbase + 0u) * 128u + nc0] = p0.x; tile[(kbase + 1u) * 128u + nc0] = p0.y;
    tile[(kbase + 2u) * 128u + nc0] = p4.x; tile[(kbase + 3u) * 128u + nc0] = p4.y;
    tile[(kbase + 8u) * 128u + nc0] = p1.x; tile[(kbase + 9u) * 128u + nc0] = p1.y;
    tile[(kbase + 10u) * 128u + nc0] = p5.x; tile[(kbase + 11u) * 128u + nc0] = p5.y;
    tile[(kbase + 0u) * 128u + nc8] = p2.x; tile[(kbase + 1u) * 128u + nc8] = p2.y;
    tile[(kbase + 2u) * 128u + nc8] = p6.x; tile[(kbase + 3u) * 128u + nc8] = p6.y;
    tile[(kbase + 8u) * 128u + nc8] = p3.x; tile[(kbase + 9u) * 128u + nc8] = p3.y;
    tile[(kbase + 10u) * 128u + nc8] = p7.x; tile[(kbase + 11u) * 128u + nc8] = p7.y;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  // Pass 1: normalized H_128 along N (pure O(1) Gaussian before sv scaling prevents FP16 underflow).
  for (uint kr = 0u; kr < 16u; ++kr) {
    const uint kloc = sg * 16u + kr;
    float v[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) v[j] = float(tile[kloc * 128u + lane + 32u * j]);
    tf_exl3_deq_hadamard128(v, lane);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) tile[kloc * 128u + lane + 32u * j] = half(v[j] * INV_SQRT128);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Pass 2: normalized H_128 along K, then apply both sv[n] and su[k] in FP32 before BF16 store.
  float su_r[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) su_r[j] = INV_SQRT128 * tf_exl3_deq_scale(su, k0 + lane + 32u * j, su_signs);
  for (uint nr = 0u; nr < 16u; ++nr) {
    const uint nloc = sg * 16u + nr;
    const float sv_s = tf_exl3_deq_scale(sv, n0 + nloc, sv_signs);
    float v[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) v[j] = float(tile[(lane + 32u * j) * 128u + nloc]);
    tf_exl3_deq_hadamard128(v, lane);
    device bfloat* dst = w_eff + ulong(n0 + nloc) * k + k0 + lane;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) dst[32u * j] = bfloat((v[j] * sv_s) * su_r[j]);
  }
}

#define TF_EXL3_DEQ_PAIR(NAME, H, MCG) \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_deq_##NAME( \
      const device uchar* trellis [[buffer(0)]], const device ushort* su [[buffer(1)]], \
      const device ushort* sv [[buffer(2)]], device bfloat* w_eff [[buffer(3)]], \
      constant TfExl3DeqArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
      uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) { \
    threadgroup half tile[128u * 128u]; \
    tf_exl3_deq_hadamard_impl<(H),(MCG)>(trellis, su, sv, w_eff, a.k, a.n, a.tile_k_stride, a.tile_n_stride, \
                                         a.su_signs, a.sv_signs, tg.xy, sg, ln, tile); \
  } \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_deq_##NAME##_b( \
      device uchar* scratch [[buffer(0)]], constant TfExl3DeqBatchArgs& a [[buffer(1)]], \
      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
      uint ln [[thread_index_in_simdgroup]]) { \
    if (tg.z >= a.groups) return; \
    threadgroup half tile[128u * 128u]; \
    const TfExl3DeqBatchItem it = a.g[tg.z]; \
    tf_exl3_deq_hadamard_impl<(H),(MCG)>(it.trellis, it.su, it.sv, \
                                         reinterpret_cast<device bfloat*>(scratch + it.dst_off), \
                                         a.k, a.n, it.tile_k_stride, it.tile_n_stride, \
                                         it.su_signs, it.sv_signs, tg.xy, sg, ln, tile); \
  }

TF_EXL3_DEQ_PAIR(mul1_6,  6u,  false)
TF_EXL3_DEQ_PAIR(mcg_6,   6u,  true)
TF_EXL3_DEQ_PAIR(mul1_7,  7u,  false)
TF_EXL3_DEQ_PAIR(mul1_8,  8u,  false)
TF_EXL3_DEQ_PAIR(mcg_8,   8u,  true)
TF_EXL3_DEQ_PAIR(mul1_10, 10u, false)
TF_EXL3_DEQ_PAIR(mcg_10,  10u, true)
TF_EXL3_DEQ_PAIR(mul1_12, 12u, false)
TF_EXL3_DEQ_PAIR(mcg_12,  12u, true)
TF_EXL3_DEQ_PAIR(mul1_16, 16u, false)
TF_EXL3_DEQ_PAIR(mcg_16,  16u, true)
#undef TF_EXL3_DEQ_PAIR

inline float tf_exl3_bf_actq_val(float vq) {
  const float amax = simd_max(isfinite(vq) ? fabs(vq) : 0.0f);
  const float bad = simd_max(isfinite(vq) ? 0.0f : 1.0f);
  const uint eb = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  const int e = int((eb >> 23u) & 0xFFu) - 127 + ((eb & 0x7FFFFFu) != 0u ? 1 : 0);
  const float p2neg = as_type<float>(uint(-e + 127) << 23u);
  const float p2pos = as_type<float>(uint(e + 127) << 23u);
  const float aa = min(fabs(vq) * p2neg, 448.0f);
  uint b = as_type<uint>(aa);
  b += 0x7FFFFu + ((b >> 20u) & 1u);
  uint c = aa < 0.015625f ? uint(rint(aa * 512.0f)) : (((b >> 23u) - 120u) << 3u) | ((b >> 20u) & 7u);
  if (signbit(vq)) c |= 0x80u;
  const float q = float(as_type<half>(ushort(((c & 0x7Fu) << 7u) | ((c & 0x80u) << 8u)))) * 256.0f * p2pos;
  return bad != 0.0f ? NAN : float(bfloat(q));
}

// Native Metal 4 dynamic-K matmul2d(64, 128) on BF16 X x BF16 W_eff^T -> BF16 or FP32 with optional bias.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_exl3_bf_gemm(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    const device half* bias [[buffer(2)]], device uchar* Y [[buffer(3)]],
    constant TfExl3BfGemmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr int BM = 64, BN = 128;
  const uint m0 = tg.y * uint(BM), n0 = tg.x * uint(BN);
  if (m0 >= a.rows || n0 >= a.n) return;
  using namespace mpp::tensor_ops;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
      const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.k), int(a.rows)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
      const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(a.k), int(a.n)));
  constexpr auto desc = matmul2d_descriptor(
      BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto sA = tA.slice(0, int(m0));
  auto sB = tB.slice(0, int(n0));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
  op.run(sA, sB, acc);
  if (a.output_f32 != 0u) {
    device float* out = reinterpret_cast<device float*>(Y);
    if (a.has_bias == 0u && m0 + uint(BM) <= a.rows && n0 + uint(BN) <= a.n) {
      tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
          out + ulong(m0) * a.y_stride + n0, dextents<int32_t, 2>(int(a.y_stride), BM));
      acc.store(tC.slice<BN, BM>(0, 0));
      return;
    }
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = m0 + uint(idx[1]), c = n0 + uint(idx[0]);
        if (r < a.rows && c < a.n) {
          float v = acc[i];
          if (a.has_bias != 0u) v += float(bias[c]);
          out[ulong(r) * a.y_stride + c] = v;
        }
      }
    }
  } else {
    device bfloat* out = reinterpret_cast<device bfloat*>(Y);
    if (a.has_bias == 0u && m0 + uint(BM) <= a.rows && n0 + uint(BN) <= a.n) {
      auto out_bf = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), bfloat>();
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < acc.get_capacity(); ++i) out_bf[i] = bfloat(acc[i]);
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(
          out + ulong(m0) * a.y_stride + n0, dextents<int32_t, 2>(int(a.y_stride), BM));
      out_bf.store(tC.slice<BN, BM>(0, 0));
      return;
    }
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = m0 + uint(idx[1]), c = n0 + uint(idx[0]);
        if (r < a.rows && c < a.n) {
          float v = acc[i];
          if (a.has_bias != 0u) v += float(bias[c]);
          out[ulong(r) * a.y_stride + c] = bfloat(v);
        }
      }
    }
  }
}

// Native Metal 4 dynamic-K matmul2d(64, 128) + fused head-tail 64-dim RoPE for wq_b and ix_wq_b.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_exl3_bf_gemm_rope(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    const device half* bias [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    const device int* pos_buf [[buffer(4)]], const device float* cs [[buffer(5)]],
    constant TfExl3BfRopeArgs& a [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int BM = 64, BN = 128;
  const uint m0 = tg.y * uint(BM), n0 = tg.x * uint(BN);
  if (m0 >= a.rows || n0 >= a.n) return;
  using namespace mpp::tensor_ops;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
      const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.k), int(a.rows)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
      const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(a.k), int(a.n)));
  constexpr auto desc = matmul2d_descriptor(
      BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto sA = tA.slice(0, int(m0));
  auto sB = tB.slice(0, int(n0));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
  op.run(sA, sB, acc);
  const bool tail_blk = ((n0 % a.head_dim) + 128u) == a.head_dim;
  if (!tail_blk) {
    if (a.has_bias == 0u && m0 + uint(BM) <= a.rows && n0 + uint(BN) <= a.n) {
      auto out_bf = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), bfloat>();
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < acc.get_capacity(); ++i) out_bf[i] = bfloat(acc[i]);
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(
          Y + ulong(m0) * a.n + n0, dextents<int32_t, 2>(int(a.n), BM));
      out_bf.store(tC.slice<BN, BM>(0, 0));
      return;
    }
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = m0 + uint(idx[1]), c = n0 + uint(idx[0]);
        if (r < a.rows && c < a.n) {
          float v = acc[i];
          if (a.has_bias != 0u) v += float(bias[c]);
          Y[ulong(r) * a.n + c] = bfloat(v);
        }
      }
    }
    return;
  }
  threadgroup bfloat tg_r[64u * 64u];
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      const uint r = m0 + lr, c = n0 + lc;
      if (r < a.rows && c < a.n) {
        float v = acc[i];
        if (a.has_bias != 0u) v += float(bias[c]);
        const bfloat bv = bfloat(v);
        if (lc < 64u) Y[ulong(r) * a.n + c] = bv;
        else tg_r[lr * 64u + (lc - 64u)] = bv;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint lr = sg; lr < 64u; lr += 4u) {
    const uint r = m0 + lr;
    if (r >= a.rows) break;
    const int pos = pos_buf[r];
    if (pos < 0 || uint(pos) >= a.positions) continue;
    const ulong cs_base = ulong(pos) * 64u;
    const float x0 = float(tg_r[lr * 64u + 2u * lane]);
    const float x1 = float(tg_r[lr * 64u + 2u * lane + 1u]);
    const float cv = cs[cs_base + lane];
    const float sv = cs[cs_base + 32u + lane];
    device bfloat* dst = Y + ulong(r) * a.n + n0 + 64u;
    dst[2u * lane] = bfloat(x0 * cv - x1 * sv);
    dst[2u * lane + 1u] = bfloat(x0 * sv + x1 * cv);
  }
}

// Batched G-group wo_a native dynamic-K matmul2d(64, 128) + fused 32-value act_quant -> ob[rows, G*ol] bf16.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_exl3_bf_gemm_woa_actq(
    const device bfloat* X [[buffer(0)]], const device bfloat* W_all [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant TfExl3BfWoaArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int BM = 64, BN = 128;
  const uint m0 = tg.y * uint(BM), n0 = tg.x * uint(BN), gi = tg.z;
  if (m0 >= a.rows || n0 >= a.ol || gi >= a.groups) return;
  using namespace mpp::tensor_ops;
  const device bfloat* xg = X + ulong(gi) * a.rows * a.kg;
  const device bfloat* wg = W_all + ulong(gi) * a.ol * a.kg;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
      const_cast<device bfloat*>(xg), dextents<int32_t, 2>(int(a.kg), int(a.rows)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
      const_cast<device bfloat*>(wg), dextents<int32_t, 2>(int(a.kg), int(a.ol)));
  constexpr auto desc = matmul2d_descriptor(
      BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto sA = tA.slice(0, int(m0));
  auto sB = tB.slice(0, int(n0));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
  op.run(sA, sB, acc);
  const bool has_bias = ((a.bias_mask >> gi) & 1u) != 0u;
  const device half* bp = has_bias ? reinterpret_cast<const device half*>(a.bias[gi]) : nullptr;
  threadgroup bfloat tg_o[64u * 128u];
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (m0 + lr < a.rows && n0 + lc < a.ol) {
        float v = acc[i];
        if (has_bias) v += float(bp[n0 + lc]);
        tg_o[lr * 128u + lc] = bfloat(v);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint lc = sg * 32u + lane;
  const ulong row_stride = ulong(a.groups) * a.ol;
  const uint dst_col = gi * a.ol + n0 + lc;
  const uint n_valid = min(64u, a.rows - m0);
  for (uint lr = 0u; lr < n_valid; ++lr) {
    const float q = tf_exl3_bf_actq_val(float(tg_o[lr * 128u + lc]));
    out[ulong(m0 + lr) * row_stride + dst_col] = bfloat(q);
  }
}

// In-place clamped SwiGLU + 32-value act_quant on BF16 shared gate (y) and up (yq) buffers.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_exl3_bf_swiglu_actq(
    device bfloat* y [[buffer(0)]], device bfloat* yq [[buffer(1)]],
    constant TfExl3BfSwigluArgs& a [[buffer(2)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y;
  const uint col = tg.x * 128u + sg * 32u + lane;
  if (row >= a.rows || col >= a.n) return;
  const ulong at = ulong(row) * a.n + col;
  const float g = float(y[at]), u = float(yq[at]);
  const float gc = g != g ? g : clamp(g, -INFINITY, a.limit);
  const float uc = u != u ? u : clamp(u, -a.limit, a.limit);
  const bfloat v = bfloat((gc / (1.0f + precise::exp(-gc))) * uc);
  const float q = tf_exl3_bf_actq_val(float(v));
  y[at] = v;
  yq[at] = bfloat(q);
}

#endif
