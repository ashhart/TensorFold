// Ozaki-II dense prefill: int8 GEMM and constant-grid LUT unpack/encode (no MoE dependency).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct TfOnGemmArgs {
  uint m, n, k, s;
};

// Direct-device operand int8 GEMM: LA x LB -> int32. TR selects B as [N,K] (true) or [K,N] (false).
template <uint BM, uint BN, uint BK, uint SG, bool TR, typename LA, typename LB>
inline void tf_on_mm_dev_impl(const device LA* A, const device LB* B, device uchar* C,
                              constant TfOnGemmArgs& a, uint2 tg) {
  using namespace mpp::tensor_ops;
  constexpr auto desc = matmul2d_descriptor(int(BM), int(BN), int(BK), false, TR, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<SG>> op;
  const uint m0 = tg.y * BM, n0 = tg.x * BN;
  tensor<device LA, dextents<int32_t, 2>, tensor_inline> tA((device LA*)A, dextents<int32_t, 2>(int(a.k), int(a.m)));
  auto sA = tA.template slice<BK, BM>(0, int(m0));
  if constexpr (TR) {
    tensor<device LB, dextents<int32_t, 2>, tensor_inline> tB((device LB*)B, dextents<int32_t, 2>(int(a.k), int(a.n)));
    auto sB = tB.template slice<BK, BN>(0, int(n0));
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
#pragma clang loop unroll(full)
    for (ushort e = 0; e < ushort(BM * BN / (SG * 32u)); ++e) cT[e] = 0;
    for (uint k0 = 0; k0 < a.k; k0 += BK) {
      auto a0 = tA.template slice<BK, BM>(int(k0), int(m0));
      auto b0 = tB.template slice<BK, BN>(int(k0), int(n0));
      op.run(a0, b0, cT);
    }
#pragma clang loop unroll(full)
    for (ushort e = 0; e < ushort(BM * BN / (SG * 32u)); ++e) {
      const auto idx = cT.get_multidimensional_index(e);
      const uint col = uint(idx[0]), row = uint(idx[1]);
      const uint r = uint(tf_ozaki_mod_pos(cT[e], TF_OZAKI_MODS[a.s], TF_OZAKI_INVM[a.s]));
      C[ulong(m0 + row) * a.n + n0 + col] = uchar(r);
    }
  } else {
    tensor<device LB, dextents<int32_t, 2>, tensor_inline> tB((device LB*)B, dextents<int32_t, 2>(int(a.n), int(a.k)));
    auto sB = tB.template slice<BN, BK>(int(n0), 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
#pragma clang loop unroll(full)
    for (ushort e = 0; e < ushort(BM * BN / (SG * 32u)); ++e) cT[e] = 0;
    for (uint k0 = 0; k0 < a.k; k0 += BK) {
      auto a0 = tA.template slice<BK, BM>(int(k0), int(m0));
      auto b0 = tB.template slice<BN, BK>(int(n0), int(k0));
      op.run(a0, b0, cT);
    }
#pragma clang loop unroll(full)
    for (ushort e = 0; e < ushort(BM * BN / (SG * 32u)); ++e) {
      const auto idx = cT.get_multidimensional_index(e);
      const uint col = uint(idx[0]), row = uint(idx[1]);
      const uint r = uint(tf_ozaki_mod_pos(cT[e], TF_OZAKI_MODS[a.s], TF_OZAKI_INVM[a.s]));
      C[ulong(m0 + row) * a.n + n0 + col] = uchar(r);
    }
  }
}

#define TF_ON_MM(NAME, BM, BN, BK, SG, TR, LA, LB)                                                                 \
  [[kernel, max_total_threads_per_threadgroup(SG * 32)]] void NAME(                                                \
      const device LA* A [[buffer(0)]], const device LB* B [[buffer(1)]],                                          \
      device uchar* C [[buffer(2)]], constant TfOnGemmArgs& a [[buffer(3)]],                                       \
      uint2 tg [[threadgroup_position_in_grid]]) {                                                                 \
    tf_on_mm_dev_impl<BM, BN, BK, SG, TR, LA, LB>(A, B, C, a, tg);                                                 \
  }

TF_ON_MM(tf_on_mm_64x128x128_4_n, 64u, 128u, 128u, 4u, false, int8_t, int8_t)
TF_ON_MM(tf_on_mm_128x64x128_4_n, 128u, 64u, 128u, 4u, false, int8_t, int8_t)
#undef TF_ON_MM

inline void tf_on_put4(threadgroup ushort* p, ushort a, ushort b, ushort c, ushort d) {
  *reinterpret_cast<threadgroup ushort4*>(p) = ushort4(a, b, c, d);
}

// Dense tile placement with ushort grid sums (same placement as tf_exl3_to_unpack, unaligned-capable).
template <uint H>
inline void tf_on_unpack_idx(const device uchar* tile, uint lane, bool unaligned,
                             threadgroup ushort* r0, threadgroup ushort* r8) {
  uint ws[(H / 2u) + 1u];
  tf_ozaki_words<H / 2u>(tile, lane, unaligned, ws);
#define TF_ON_LUT_W(M) tf_ozaki_mul1_sum(tf_ozaki_state<H, M>(ws))
#define TF_ON_LUT_PUT(P, M0, M1, M2, M3) tf_on_put4(P, TF_ON_LUT_W(M0), TF_ON_LUT_W(M1), TF_ON_LUT_W(M2), TF_ON_LUT_W(M3))
  TF_ON_LUT_PUT(r0 + 0u, 0u, 1u, 8u, 9u);
  TF_ON_LUT_PUT(r0 + 8u, 2u, 3u, 10u, 11u);
  TF_ON_LUT_PUT(r8 + 0u, 4u, 5u, 12u, 13u);
  TF_ON_LUT_PUT(r8 + 8u, 6u, 7u, 14u, 15u);
  TF_ON_LUT_PUT(r0 + 4u, 16u, 17u, 24u, 25u);
  TF_ON_LUT_PUT(r0 + 12u, 18u, 19u, 26u, 27u);
  TF_ON_LUT_PUT(r8 + 4u, 20u, 21u, 28u, 29u);
  TF_ON_LUT_PUT(r8 + 12u, 22u, 23u, 30u, 31u);
#undef TF_ON_LUT_PUT
#undef TF_ON_LUT_W
}

template <uint H>
inline void tf_on_unpack_encode_n_impl(const device uchar* trellis, const device ulong* mul1_lut,
                                       device int8_t* B, device uint* strip_lossy,
                                       constant TfExl3ToDenseArgs& d, constant TfOzakiEncodeArgs& a,
                                       uint lane, uint sg, uint2 tg, threadgroup ushort* idx_tg) {
  if (tg.x == 0u && tg.y == 0u) strip_lossy[sg * 32u + lane] = 0u;
  const uint hpart = sg >> 1u, ksub = sg & 1u;
  threadgroup ushort* isg = idx_tg + sg * 1024u;
  threadgroup ushort* r0 = isg + ((lane >> 3u) * 16u + (lane & 7u)) * 16u;
  threadgroup ushort* r8 = r0 + 128u;
  const uint tile_n_base = tg.x * 8u + hpart * 4u + (lane >> 3u);
  const ulong plane = ulong(a.n) * ulong(a.k);
  const uint k_chunk_start = tg.y * 80u + ksub * 40u;
  const bool unaligned = (d.aligned4 == 0u) || ((reinterpret_cast<ulong>(trellis) & 3ul) != 0ul) ||
                         ((d.tile_k_stride & 3ul) != 0ul) || ((d.tile_n_stride & 3ul) != 0ul);
  for (uint i = 0u; i < 40u; ++i) {
    const uint k_tile = k_chunk_start + i;
    if (k_tile * 16u < d.k) {
      const device uchar* tile = trellis + ulong(k_tile) * d.tile_k_stride + ulong(tile_n_base) * d.tile_n_stride;
      tf_on_unpack_idx<H>(tile, lane, unaligned, r0, r8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_tile * 16u < d.k) {
      for (uint nl = lane; nl < 64u; nl += 32u) {
        const uint ncol = tg.x * 128u + hpart * 64u + nl;
        for (uint kl = 0u; kl < 16u; ++kl) {
          const ulong pack = mul1_lut[isg[nl * 16u + kl]];
          const ulong at = ulong(k_tile * 16u + kl) * ulong(a.n) + ulong(ncol);
#pragma clang loop unroll(full)
          for (uint s = 0u; s < 8u; ++s)
            B[ulong(s) * plane + at] = int8_t(uchar(pack >> (8u * s)));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define TF_ON_UNPACK_ENCODE_N(NAME, H)                                                                             \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device uchar* trellis [[buffer(0)]], const device ulong* mul1_lut [[buffer(1)]],                       \
      device int8_t* B [[buffer(2)]], device uint* strip_lossy [[buffer(5)]],                                      \
      constant TfExl3ToDenseArgs& d [[buffer(3)]], constant TfOzakiEncodeArgs& a [[buffer(4)]],                    \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                         \
      uint2 tg [[threadgroup_position_in_grid]]) {                                                                 \
    threadgroup union { ushort u[4 * 1024]; ushort4 v[1024]; } idx_tg;                                             \
    tf_on_unpack_encode_n_impl<H>(trellis, mul1_lut, B, strip_lossy, d, a, lane, sg, tg, idx_tg.u);                  \
  }

TF_ON_UNPACK_ENCODE_N(tf_on_unpack_encode_h10_n_s8, 10u)
TF_ON_UNPACK_ENCODE_N(tf_on_unpack_encode_h12_n_s8, 12u)
#undef TF_ON_UNPACK_ENCODE_N

#endif
