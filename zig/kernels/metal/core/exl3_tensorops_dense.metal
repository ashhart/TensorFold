// Dense EXL3 prefill on Metal 4 tensor units: the stored trellis read in place, one rotated prepass.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// mul1's multiplier: a planted control changes its last hex digit, so every mul1 weight moves.
#define TF_EXL3_TO_MUL1 0x83DCD12Du

struct TfExl3ToRotArgs {
  uint k, rows, rows_padded, su_signs;
  ulong x_stride, rot_stride;
};

struct TfExl3ToDenseArgs {
  uint rows, rows_padded, k, n, halves, codebook, sv_signs, has_bias, output_f32, aligned4;
  ulong y_stride, tile_k_stride, tile_n_stride;
};

static_assert(sizeof(TfExl3ToRotArgs) == 32, "TfExl3ToRotArgs must be 32 bytes");
static_assert(sizeof(TfExl3ToDenseArgs) == 64, "TfExl3ToDenseArgs must be 64 bytes");

inline float tf_exl3_to_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i / 16u] >> (i % 16u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

// Lane l holds indices l, l+32, l+64, l+96: tf_exl3_hadamard's seven butterfly stages in their fixed fp32 order.
inline void tf_exl3_to_hadamard(thread float (&v)[4], uint lane) {
  for (uint d = 1; d < 32; d *= 2) {
    for (uint j = 0; j < 4; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

// tf_fast_mul1's register-only decode: the byte sum as one fp16, then a single rounding to fp16.
inline half tf_exl3_to_mul1(ushort state) {
  const uint x = uint(state) * TF_EXL3_TO_MUL1;
  const uint bs = (x & 0x00FF00FFu) + ((x >> 8u) & 0x00FF00FFu);
  const half hs = as_type<half>(ushort((bs * 0x00010001u + 0x64000000u) >> 16u));
  return fma(hs, as_type<half>(ushort(0x1EEEu)), as_type<half>(ushort(0xC931u)));
}

// mcg and the 3-instruction default exactly as tf_exl3_value decodes them.
inline half tf_exl3_to_value(ushort state, uint codebook) {
  if (codebook == 2u) return tf_exl3_to_mul1(state);
  uint x = uint(state) * (codebook == 1u ? 0xCBAC1FEDu : 89226354u);
  if (codebook == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16))));
}

// Four rows a threadgroup: bf16 x to fp32, scaled by su, rotated, scaled by 1/sqrt(128), stored as fp16 [row][k].
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_exl3_to_rot_in(const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],
                       device half* x_rot [[buffer(2)]], constant TfExl3ToRotArgs& a [[buffer(3)]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y * 4u + sg, base = tg.x * 128u;
  device half* dst = x_rot + ulong(row) * a.rot_stride + base;
  if (row >= a.rows) {
    for (uint q = 0u; q < 4u; ++q) dst[lane + 32u * q] = half(0.0f);
    return;
  }
  float v[4];
  for (uint q = 0u; q < 4u; ++q) {
    const uint at = base + lane + 32u * q;
    v[q] = as_type<float>(uint(x[ulong(row) * a.x_stride + at]) << 16) * tf_exl3_to_scale(su, at, a.su_signs);
  }
  tf_exl3_to_hadamard(v, lane);
  for (uint q = 0u; q < 4u; ++q) dst[lane + 32u * q] = half(v[q] * 0.08838834764831845f);
}

// One lane's ring of a 16x16 tile: sub-lane `lane & 7` holds B word pairs, ws[0] the previous lane's last word.
template <uint B, bool Aligned4>
inline void tf_exl3_to_words(const device uchar* tile, uint lane, thread uint (&ws)[B + 1u]) {
  const uint s = (lane & 7u) * B;
  if (Aligned4) {
    const device uint* q = reinterpret_cast<const device uint*>(tile);
    for (uint j = 0u; j < B; ++j) ws[1u + j] = q[s + j];
  } else {
    const device ushort* q = reinterpret_cast<const device ushort*>(tile);
    for (uint j = 0u; j < B; ++j) ws[1u + j] = uint(q[2u * (s + j)]) | (uint(q[2u * (s + j) + 1u]) << 16u);
  }
  const uint prev = (lane & ~7u) | ((lane - 1u) & 7u);
  ws[0] = simd_shuffle(ws[B], ushort(prev));
}

// Stream position m of that ring (the tile's positions sub_lane * 32 + m): tf_exl3_state's 16-bit window.
template <uint B, uint M>
inline ushort tf_exl3_to_state(const thread uint (&ws)[B + 1u]) {
  constexpr uint bit = 16u + (M + 1u) * B;
  constexpr uint wi = bit >> 5, off = bit & 31u;
  constexpr uint next = (off <= 16u) ? wi : (wi + 1u);
  constexpr uint left = (off <= 16u) ? 0u : (off - 16u);
  constexpr uint right = (off <= 16u) ? (16u - off) : (48u - off);
  return (off <= 16u) ? ushort(ws[wi] >> right) : ushort((ws[wi] << left) | (ws[next] >> right));
}

inline void tf_exl3_to_put4(threadgroup half* p, half a, half b, half c, half d) {
  *reinterpret_cast<threadgroup half4*>(p) = half4(a, b, c, d);
}

// A lane's 32 positions into its n-tile's 64-column half, each at wt[c * 16 + r] as exl3_format's placement has it.
template <uint B, bool Fast>
inline void tf_exl3_to_unpack(const device uchar* tile, uint lane, uint aligned4, uint codebook,
                              threadgroup half* r0, threadgroup half* r8) {
  uint ws[B + 1u];
  if (Fast) tf_exl3_to_words<B, true>(tile, lane, ws);
  else if (aligned4 != 0u) tf_exl3_to_words<B, true>(tile, lane, ws);
  else tf_exl3_to_words<B, false>(tile, lane, ws);
#define TF_EXL3_TO_W(M) (Fast ? tf_exl3_to_mul1(tf_exl3_to_state<B, M>(ws)) : tf_exl3_to_value(tf_exl3_to_state<B, M>(ws), codebook))
#define TF_EXL3_TO_PUT(P, M0, M1, M2, M3) tf_exl3_to_put4(P, TF_EXL3_TO_W(M0), TF_EXL3_TO_W(M1), TF_EXL3_TO_W(M2), TF_EXL3_TO_W(M3))
  TF_EXL3_TO_PUT(r0 + 0u, 0u, 1u, 8u, 9u);
  TF_EXL3_TO_PUT(r0 + 8u, 2u, 3u, 10u, 11u);
  TF_EXL3_TO_PUT(r8 + 0u, 4u, 5u, 12u, 13u);
  TF_EXL3_TO_PUT(r8 + 8u, 6u, 7u, 14u, 15u);
  TF_EXL3_TO_PUT(r0 + 4u, 16u, 17u, 24u, 25u);
  TF_EXL3_TO_PUT(r0 + 12u, 18u, 19u, 26u, 27u);
  TF_EXL3_TO_PUT(r8 + 4u, 20u, 21u, 28u, 29u);
  TF_EXL3_TO_PUT(r8 + 12u, 22u, 23u, 30u, 31u);
#undef TF_EXL3_TO_PUT
#undef TF_EXL3_TO_W
}

// The two k halves summed in threadgroup memory, the output Hadamard, sv, the bias, then bf16 or fp32 at y[row][n].
template <int BM, typename CoopTensor>
inline void tf_exl3_to_epilogue(thread CoopTensor& cT, threadgroup float* red, const device ushort* sv, uint sv_signs,
                                const device half* bias, uint has_bias, device void* y, ulong y_stride, uint n_base,
                                uint m0, uint rows, uint output_f32, uint sg, uint lane) {
  using namespace mpp::tensor_ops;
  constexpr uint half_elems = uint(BM) * 64u, rows_per_sg = uint(BM) / 4u;
  const uint n_half = sg >> 1, k_half = sg & 1u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_half == 0u) {
    tensor<threadgroup float, extents<int32_t, 64, BM>, tensor_inline> tOut((threadgroup float*)(red + n_half * half_elems), extents<int32_t, 64, BM>());
    cT.store(tOut);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc[rows_per_sg][4];
  for (uint ri = 0u; ri < rows_per_sg; ++ri) {
    const uint r = sg + ri * 4u;
    acc[ri][0] = red[r * 64u + lane];
    acc[ri][1] = red[r * 64u + lane + 32u];
    acc[ri][2] = red[half_elems + r * 64u + lane];
    acc[ri][3] = red[half_elems + r * 64u + lane + 32u];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_half == 1u) {
    tensor<threadgroup float, extents<int32_t, 64, BM>, tensor_inline> tOut((threadgroup float*)(red + n_half * half_elems), extents<int32_t, 64, BM>());
    cT.store(tOut);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint ri = 0u; ri < rows_per_sg; ++ri) {
    const uint r = sg + ri * 4u, row = m0 + r;
    if (row >= rows) continue;
    float out_v[4];
    out_v[0] = acc[ri][0] + red[r * 64u + lane];
    out_v[1] = acc[ri][1] + red[r * 64u + lane + 32u];
    out_v[2] = acc[ri][2] + red[half_elems + r * 64u + lane];
    out_v[3] = acc[ri][3] + red[half_elems + r * 64u + lane + 32u];
    tf_exl3_to_hadamard(out_v, lane);
    for (uint q = 0u; q < 4u; ++q) {
      const uint n = n_base + lane + 32u * q;
      float out = (out_v[q] * 0.08838834764831845f) * tf_exl3_to_scale(sv, n, sv_signs);
      if (has_bias != 0u) out += float(bias[n]);
      const ulong at = ulong(row) * y_stride + n;
      if (output_f32 != 0u) reinterpret_cast<device float*>(y)[at] = out;
      else reinterpret_cast<device bfloat*>(y)[at] = bfloat(out);
    }
  }
}

// wt is dead once the last op.run returns, so the epilogue's red shares the same threadgroup bytes.
template <int BM>
union TfExl3ToDenseSmem {
  half wt[4096];
  float red[2 * BM * 64];
};

// A concrete 16xBM slice per tile height: the lint resolves slice only with literal extents.
template <int BM>
struct TfExl3ToDenseSlice;

template <>
struct TfExl3ToDenseSlice<16> {
  static inline auto run(tensor<device half, dextents<int32_t, 2>, tensor_inline> tA, int k_off, int m0) {
    return tA.slice<16, 16>(k_off, m0);
  }
};

template <>
struct TfExl3ToDenseSlice<32> {
  static inline auto run(tensor<device half, dextents<int32_t, 2>, tensor_inline> tA, int k_off, int m0) {
    return tA.slice<16, 32>(k_off, m0);
  }
};

// The K-loop alone is duplicated for Fast and the general decode; the tensor setup and epilogue compile once.
template <uint B, int BM, bool Fast, typename Op, typename CT>
inline void tf_exl3_to_dense_kloop(const device uchar* trellis, constant TfExl3ToDenseArgs& a,
                                   threadgroup half* r0, threadgroup half* r8,
                                   uint bn, uint n_half, uint k_half, int m0, uint lane,
                                   tensor<device half, dextents<int32_t, 2>, tensor_inline> tA,
                                   tensor<threadgroup half, extents<int32_t, 16, 64>, tensor_inline> tB,
                                   thread Op& op, thread CT& cT) {
  const uint tile_n = bn * 8u + n_half * 4u + (lane >> 3);
  const device uchar* tile = trellis + ulong(k_half * 4u) * a.tile_k_stride + ulong(tile_n) * a.tile_n_stride;
  int k_off = int(k_half * 64u);
  for (uint bk = 0u; bk < a.k / 128u; ++bk) {
    for (uint kt = 0u; kt < 4u; ++kt) {
      tf_exl3_to_unpack<B, Fast>(tile, lane, a.aligned4, a.codebook, r0, r8);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto sA = TfExl3ToDenseSlice<BM>::run(tA, k_off, m0);
      op.run(sA, tB, cT);
      tile += a.tile_k_stride;
      k_off += 16;
    }
    tile += 4ul * a.tile_k_stride;
    k_off += 64;
  }
}

// Four simdgroups a 128-column block: each decodes its 16x64 fp16 weight tile per 16 K and runs BM x 64 x 16 products.
template <uint H, int BM>
inline void tf_exl3_to_dense_impl(const device uchar* trellis, device half* x_rot, const device ushort* sv,
                                  const device half* bias, device void* y, constant TfExl3ToDenseArgs& a,
                                  threadgroup half* wt, threadgroup float* red, uint sg, uint lane, uint2 tg) {
  using namespace mpp::tensor_ops;
  constexpr uint B = H / 2u;
  const uint bn = tg.x, m0 = tg.y * uint(BM), n_half = sg >> 1, k_half = sg & 1u;
  threadgroup half* wt_sg = wt + sg * 1024u;
  threadgroup half* r0 = wt_sg + ((lane >> 3) * 16u + (lane & 7u)) * 16u;
  threadgroup half* r8 = r0 + 128u;
  constexpr auto desc = matmul2d_descriptor(BM, 64, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(x_rot, dextents<int32_t, 2>(int(a.k), int(a.rows_padded)));
  tensor<threadgroup half, extents<int32_t, 16, 64>, tensor_inline> tB((threadgroup half*)wt_sg, extents<int32_t, 16, 64>());
  auto sA0 = tA.slice<16, BM>(0, int(m0));
  auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB), float>();
  // Each lane holds BM * 64 / 32 elements of the BM x 64 tile: every one is set before the first product.
  for (ushort e = 0; e < 2u * uint(BM); ++e) cT[e] = 0.0f;
  if (a.aligned4 != 0u && a.codebook == 2u)
    tf_exl3_to_dense_kloop<B, BM, true>(trellis, a, r0, r8, bn, n_half, k_half, int(m0), lane, tA, tB, op, cT);
  else
    tf_exl3_to_dense_kloop<B, BM, false>(trellis, a, r0, r8, bn, n_half, k_half, int(m0), lane, tA, tB, op, cT);
  tf_exl3_to_epilogue<BM>(cT, red, sv, a.sv_signs, bias, a.has_bias, y, a.y_stride, bn * 128u, m0, a.rows, a.output_f32, sg, lane);
}

#define TF_EXL3_TO_DENSE(NAME, H, BM)                                                                              \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                   \
      const device uchar* trellis [[buffer(0)]], device half* x_rot [[buffer(1)]],                                \
      const device ushort* sv [[buffer(2)]], const device half* bias [[buffer(3)]],                               \
      device void* y [[buffer(4)]], constant TfExl3ToDenseArgs& a [[buffer(5)]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                        \
      uint2 tg [[threadgroup_position_in_grid]]) {                                                                 \
    threadgroup TfExl3ToDenseSmem<BM> smem;                                                                        \
    tf_exl3_to_dense_impl<H, BM>(trellis, x_rot, sv, bias, y, a, smem.wt, smem.red, sg, lane, tg);                \
  }

TF_EXL3_TO_DENSE(tf_exl3_to_dense_h4_bm16, 4u, 16)
TF_EXL3_TO_DENSE(tf_exl3_to_dense_h4_bm32, 4u, 32)
TF_EXL3_TO_DENSE(tf_exl3_to_dense_h6_bm16, 6u, 16)
TF_EXL3_TO_DENSE(tf_exl3_to_dense_h6_bm32, 6u, 32)
TF_EXL3_TO_DENSE(tf_exl3_to_dense_h8_bm16, 8u, 16)
TF_EXL3_TO_DENSE(tf_exl3_to_dense_h8_bm32, 8u, 32)
TF_EXL3_TO_DENSE(tf_exl3_to_dense_h10_bm16, 10u, 16)
TF_EXL3_TO_DENSE(tf_exl3_to_dense_h10_bm32, 10u, 32)
TF_EXL3_TO_DENSE(tf_exl3_to_dense_h12_bm16, 12u, 16)
TF_EXL3_TO_DENSE(tf_exl3_to_dense_h12_bm32, 12u, 32)

#undef TF_EXL3_TO_DENSE

// TwoSum helpers for the m_half dense path: fresh zeroed tileC per op.run, then Knuth TwoSum into high/low.
template <int N, typename CT>
inline void tf_exl3_to_zero_twosum(thread CT& cT) {
#pragma clang loop unroll(full)
  for (ushort e = 0u; e < ushort(N); ++e) cT[e] = 0.0f;
}

template <int N, typename CT>
inline void tf_exl3_to_fold_twosum(thread float (&high)[N], thread float (&low)[N], thread CT& cT) {
#pragma clang loop unroll(full)
  for (ushort e = 0u; e < ushort(N); ++e) {
    const float v = cT[e], next = high[e] + v, borrowed = next - high[e];
    low[e] += (high[e] - (next - borrowed)) + (v - borrowed);
    high[e] = next;
  }
}

// m_half: two K-tiles per barrier, shared across the two 32-row groups; no K reduction in the epilogue.
template <int BM, uint GROUPS, uint MGROUPS, uint WORK, typename CoopTensor>
inline void tf_exl3_to_dense_epilogue_groups(thread CoopTensor& cT, threadgroup float* red, const device ushort* sv,
                                             uint sv_signs, const device half* bias, uint has_bias, device void* y,
                                             ulong y_stride, uint n_base, uint m0_base, uint m_group, uint n_half,
                                             uint rows, uint output_f32, uint sg, uint lane) {
  using namespace mpp::tensor_ops;
  constexpr uint half_elems = uint(BM) * 64u;
  constexpr uint rows_per_sg = uint(BM) / WORK;
  for (uint mg = 0u; mg < MGROUPS; ++mg) {
    if (m_group == mg) {
      tensor<threadgroup float, extents<int32_t, 64, BM>, tensor_inline> tOut(
          (threadgroup float*)(red + n_half * half_elems), extents<int32_t, 64, BM>());
      cT.store(tOut);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < WORK) {
      for (uint ri = 0u; ri < rows_per_sg; ++ri) {
        const uint r = sg + ri * WORK;
        const uint row = m0_base + mg * uint(BM) + r;
        if (row >= rows) continue;
        float out_v[4];
        out_v[0] = red[r * 64u + lane];
        out_v[1] = red[r * 64u + lane + 32u];
        out_v[2] = red[half_elems + r * 64u + lane];
        out_v[3] = red[half_elems + r * 64u + lane + 32u];
        tf_exl3_to_hadamard(out_v, lane);
        for (uint q = 0u; q < 4u; ++q) {
          const uint n = n_base + lane + 32u * q;
          float out = (out_v[q] * 0.08838834764831845f) * tf_exl3_to_scale(sv, n, sv_signs);
          if (has_bias != 0u) out += float(bias[n]);
          const ulong at = ulong(row) * y_stride + n;
          if (output_f32 != 0u) reinterpret_cast<device float*>(y)[at] = out;
          else reinterpret_cast<device bfloat*>(y)[at] = bfloat(out);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// The plain m_half K-loop: two K-tiles per barrier, both row groups consume both, no fold.
template <uint B, int BM, bool Fast, typename Op, typename CT>
inline void tf_exl3_to_dense_mhalf_kloop(const device uchar* trellis, constant TfExl3ToDenseArgs& a,
                                        threadgroup half* r0, threadgroup half* r8,
                                        uint bn, uint n_half, uint m_half, int m0, uint lane,
                                        tensor<device half, dextents<int32_t, 2>, tensor_inline> tA,
                                        tensor<threadgroup half, extents<int32_t, 16, 64>, tensor_inline> tB0,
                                        tensor<threadgroup half, extents<int32_t, 16, 64>, tensor_inline> tB1,
                                        thread Op& op, thread CT& cT) {
  const uint tile_n = bn * 8u + n_half * 4u + (lane >> 3);
  for (uint ks = 0u; ks < a.k / 32u; ++ks) {
    const uint k_tile = ks * 2u + m_half;
    const device uchar* tile = trellis + ulong(k_tile) * a.tile_k_stride + ulong(tile_n) * a.tile_n_stride;
    tf_exl3_to_unpack<B, Fast>(tile, lane, a.aligned4, a.codebook, r0, r8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sA0k = TfExl3ToDenseSlice<BM>::run(tA, int(ks * 32u), int(m0));
    auto sA1k = TfExl3ToDenseSlice<BM>::run(tA, int(ks * 32u + 16u), int(m0));
    op.run(sA0k, tB0, cT);
    op.run(sA1k, tB1, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// The TwoSum m_half K-loop: every op.run starts from a fresh zeroed tileC and folds into high/low.
template <uint B, int BM, bool Fast, typename Op, typename CT>
inline void tf_exl3_to_dense_mhalf_twosum_kloop(const device uchar* trellis, constant TfExl3ToDenseArgs& a,
                                               threadgroup half* r0, threadgroup half* r8,
                                               uint bn, uint n_half, uint m_half, int m0, uint lane,
                                               tensor<device half, dextents<int32_t, 2>, tensor_inline> tA,
                                               tensor<threadgroup half, extents<int32_t, 16, 64>, tensor_inline> tB0,
                                               tensor<threadgroup half, extents<int32_t, 16, 64>, tensor_inline> tB1,
                                               thread Op& op, thread CT& cT,
                                               thread float (&high)[2 * BM], thread float (&low)[2 * BM]) {
  constexpr int N = 2 * BM;
  const uint tile_n = bn * 8u + n_half * 4u + (lane >> 3);
  for (uint ks = 0u; ks < a.k / 32u; ++ks) {
    const uint k_tile = ks * 2u + m_half;
    const device uchar* tile = trellis + ulong(k_tile) * a.tile_k_stride + ulong(tile_n) * a.tile_n_stride;
    tf_exl3_to_unpack<B, Fast>(tile, lane, a.aligned4, a.codebook, r0, r8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sA0k = TfExl3ToDenseSlice<BM>::run(tA, int(ks * 32u), int(m0));
    auto sA1k = TfExl3ToDenseSlice<BM>::run(tA, int(ks * 32u + 16u), int(m0));
    tf_exl3_to_zero_twosum<N>(cT);
    op.run(sA0k, tB0, cT);
    tf_exl3_to_fold_twosum<N>(high, low, cT);
    tf_exl3_to_zero_twosum<N>(cT);
    op.run(sA1k, tB1, cT);
    tf_exl3_to_fold_twosum<N>(high, low, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// One m_half implementation for both modes: BM=32/TwoSum=false is Lane 3 bm64; BM=16/TwoSum=true is Lane 2 bm32t.
template <uint H, int BM, bool TwoSum>
inline void tf_exl3_to_dense_impl_mhalf(const device uchar* trellis, device half* x_rot, const device ushort* sv,
                                       const device half* bias, device void* y, constant TfExl3ToDenseArgs& a,
                                       threadgroup half* wt, threadgroup float* red, uint sg, uint lane, uint2 tg) {
  using namespace mpp::tensor_ops;
  constexpr uint B = H / 2u;
  constexpr int N = 2 * BM;
  const uint bn = tg.x, m0_base = tg.y * (uint(BM) * 2u);
  const uint n_half = sg >> 1, m_half = sg & 1u;
  const uint m0 = m0_base + m_half * uint(BM);
  threadgroup half* wt_sg = wt + n_half * 2048u + m_half * 1024u;
  threadgroup half* r0 = wt_sg + ((lane >> 3) * 16u + (lane & 7u)) * 16u;
  threadgroup half* r8 = r0 + 128u;
  constexpr auto desc = matmul2d_descriptor(BM, 64, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(x_rot, dextents<int32_t, 2>(int(a.k), int(a.rows_padded)));
  tensor<threadgroup half, extents<int32_t, 16, 64>, tensor_inline> tB0(
      (threadgroup half*)(wt + n_half * 2048u), extents<int32_t, 16, 64>());
  tensor<threadgroup half, extents<int32_t, 16, 64>, tensor_inline> tB1(
      (threadgroup half*)(wt + n_half * 2048u + 1024u), extents<int32_t, 16, 64>());
  auto sA0 = tA.slice<16, BM>(0, int(m0));
  auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
  const bool fast = a.aligned4 != 0u && a.codebook == 2u;
  if constexpr (TwoSum) {
    float high[N], low[N];
#pragma clang loop unroll(full)
    for (ushort e = 0u; e < ushort(N); ++e) { high[e] = 0.0f; low[e] = 0.0f; }
    if (fast) tf_exl3_to_dense_mhalf_twosum_kloop<B, BM, true>(trellis, a, r0, r8, bn, n_half, m_half, int(m0), lane, tA, tB0, tB1, op, cT, high, low);
    else tf_exl3_to_dense_mhalf_twosum_kloop<B, BM, false>(trellis, a, r0, r8, bn, n_half, m_half, int(m0), lane, tA, tB0, tB1, op, cT, high, low);
#pragma clang loop unroll(full)
    for (ushort e = 0u; e < ushort(N); ++e) cT[e] = high[e] + low[e];
  } else {
    for (ushort e = 0; e < 2u * uint(BM); ++e) cT[e] = 0.0f;
    if (fast) tf_exl3_to_dense_mhalf_kloop<B, BM, true>(trellis, a, r0, r8, bn, n_half, m_half, int(m0), lane, tA, tB0, tB1, op, cT);
    else tf_exl3_to_dense_mhalf_kloop<B, BM, false>(trellis, a, r0, r8, bn, n_half, m_half, int(m0), lane, tA, tB0, tB1, op, cT);
  }
  tf_exl3_to_dense_epilogue_groups<BM, 4, 2, 4>(cT, red, sv, a.sv_signs, bias, a.has_bias, y, a.y_stride, bn * 128u,
                                            m0_base, m_half, n_half, a.rows, a.output_f32, sg, lane);
}

#define TF_EXL3_TO_DENSE_MHALF(NAME, H, BM, TwoSum)                                                               \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                     \
      const device uchar* trellis [[buffer(0)]], device half* x_rot [[buffer(1)]],                                   \
      const device ushort* sv [[buffer(2)]], const device half* bias [[buffer(3)]],                                  \
      device void* y [[buffer(4)]], constant TfExl3ToDenseArgs& a [[buffer(5)]],                                     \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                           \
      uint2 tg [[threadgroup_position_in_grid]]) {                                                                   \
    threadgroup TfExl3ToDenseSmem<BM> smem;                                                                          \
    tf_exl3_to_dense_impl_mhalf<H, BM, TwoSum>(trellis, x_rot, sv, bias, y, a, smem.wt, smem.red, sg, lane, tg);     \
  }

TF_EXL3_TO_DENSE_MHALF(tf_exl3_to_dense_h4_bm64, 4u, 32, false)
TF_EXL3_TO_DENSE_MHALF(tf_exl3_to_dense_h6_bm64, 6u, 32, false)
TF_EXL3_TO_DENSE_MHALF(tf_exl3_to_dense_h8_bm64, 8u, 32, false)
TF_EXL3_TO_DENSE_MHALF(tf_exl3_to_dense_h10_bm64, 10u, 32, false)
TF_EXL3_TO_DENSE_MHALF(tf_exl3_to_dense_h12_bm64, 12u, 32, false)
TF_EXL3_TO_DENSE_MHALF(tf_exl3_to_dense_h4_bm32t, 4u, 16, true)
TF_EXL3_TO_DENSE_MHALF(tf_exl3_to_dense_h6_bm32t, 6u, 16, true)
TF_EXL3_TO_DENSE_MHALF(tf_exl3_to_dense_h8_bm32t, 8u, 16, true)
TF_EXL3_TO_DENSE_MHALF(tf_exl3_to_dense_h10_bm32t, 10u, 16, true)
TF_EXL3_TO_DENSE_MHALF(tf_exl3_to_dense_h12_bm32t, 12u, 16, true)

#undef TF_EXL3_TO_DENSE_MHALF

#endif
