// Ozaki-II dense prefill: int8 GEMM, LUT unpack/encode, indirect slice dispatch, exact col norms.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct TfOnGemmArgs {
  uint m, n, k, s;
};

struct TfOnDenseDisp {
  uint max_need;
  uint pad[3];
  uint ind_mm[8][4];
};
static_assert(sizeof(TfOnDenseDisp) == 144, "TfOnDenseDisp ABI mismatch");

struct TfOzakiTileNeedArgs {
  uint rows, bm, gx, gy;
};

// Direct-device operand int8 GEMM: LA x LB -> int32. TR selects B as [N,K] (true) or [K,N] (false).
template <uint BM, uint BN, uint BK, uint SG, bool TR, typename LA, typename LB>
inline void tf_on_mm_dev_impl(const device LA* A, const device LB* B, device uchar* C,
                              const device uchar* tneed, TfOnGemmArgs a, uint2 tg) {
  if (a.s >= uint(tneed[tg.y])) return;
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

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ozaki_tile_need(
    const device uchar* need [[buffer(0)]], device uchar* tile_need [[buffer(1)]],
    device TfOnDenseDisp* disp [[buffer(2)]], constant TfOzakiTileNeedArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint red[8];
  const uint ntiles = a.rows / a.bm;
  uint local_max = 0u;
  for (uint ti = tid; ti < ntiles; ti += 256u) {
    const uint r0 = ti * a.bm;
    uint nv = 0u;
    for (uint r = r0; r < r0 + a.bm; ++r) nv = max(nv, uint(need[r]));
    tile_need[ti] = uchar(nv);
    local_max = max(local_max, nv);
  }
  local_max = simd_max(local_max);
  if (lane == 0u) red[sg] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint mx = 6u;
    for (uint w = 0u; w < 8u; ++w) mx = max(mx, red[w]);
    disp->max_need = mx;
    for (uint s = 0u; s < 8u; ++s) {
      const bool on = s < mx;
      disp->ind_mm[s][0] = on ? a.gx : 0u;
      disp->ind_mm[s][1] = on ? a.gy : 0u;
      disp->ind_mm[s][2] = on ? 1u : 0u;
      disp->ind_mm[s][3] = 0u;
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ozaki_tile_need_b(
    const device uchar* need [[buffer(0)]], device uchar* tile_need [[buffer(1)]],
    device TfOnDenseDisp* disp [[buffer(2)]], constant TfOzakiTileNeedArgs& a [[buffer(3)]],
    constant TfOzakiBatchArgs& b [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint red[8];
  const uint ntiles = a.rows / a.bm;
  uint all_max = 6u;
  for (uint g = 0u; g < b.groups; ++g) {
    const device uchar* ng = need + ulong(g) * ulong(a.rows);
    device uchar* tg_out = tile_need + ulong(g) * ulong(b.tn_stride);
    uint local_max = 0u;
    for (uint ti = tid; ti < ntiles; ti += 256u) {
      const uint r0 = ti * a.bm;
      uint nv = 0u;
      for (uint r = r0; r < r0 + a.bm; ++r) nv = max(nv, uint(ng[r]));
      tg_out[ti] = uchar(nv);
      local_max = max(local_max, nv);
    }
    local_max = simd_max(local_max);
    if (lane == 0u) red[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint mx = 6u;
      for (uint w = 0u; w < 8u; ++w) mx = max(mx, red[w]);
      disp[g].max_need = mx;
      all_max = max(all_max, mx);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    for (uint s = 0u; s < 8u; ++s) {
      const bool on = s < all_max;
      disp[0].ind_mm[s][0] = on ? a.gx : 0u;
      disp[0].ind_mm[s][1] = on ? a.gy : 0u;
      disp[0].ind_mm[s][2] = on ? b.groups : 0u;
      disp[0].ind_mm[s][3] = 0u;
    }
  }
}

#define TF_ON_MM(NAME, BM, BN, BK, SG, TR, LA, LB)                                                                 \
  [[kernel, max_total_threads_per_threadgroup((SG) * 32)]] void NAME(                                              \
      const device LA* A [[buffer(0)]], const device LB* B [[buffer(1)]],                                          \
      device uchar* C [[buffer(2)]], constant TfOnGemmArgs& a [[buffer(3)]],                                       \
      const device uchar* tneed [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]]) {                        \
    tf_on_mm_dev_impl<BM, BN, BK, SG, TR, LA, LB>(A, B, C, tneed, a, tg);                                          \
  }
TF_ON_MM(tf_on_mm_128x64x128_4_n, 128u, 64u, 128u, 4u, false, int8_t, int8_t)
TF_ON_MM(tf_on_mm_64x128x128_4_n, 64u, 128u, 128u, 4u, false, int8_t, int8_t)
#undef TF_ON_MM

struct TfOnGemmBatchArgs {
  uint m, n, k, s;
  uint groups, tn_stride, pad0, pad1;
  ulong a_stride, b_stride, c_stride;
};

template <uint BM, uint BN, uint BK, uint SG, bool TR, typename LA, typename LB>
inline void tf_on_mm_batch_impl(const device LA* A, const device LB* B, device uchar* C,
                                const device uchar* tneed, constant TfOnGemmBatchArgs& b, uint3 tg) {
  const uint g = tg.z;
  if (g >= b.groups) return;
  const ulong a_plane = ulong(b.m) * ulong(b.k);
  const ulong b_plane = ulong(b.k) * ulong(b.n);
  const ulong c_plane = ulong(b.m) * ulong(b.n);
  const device LA* Ag = A + ulong(g) * b.a_stride + ulong(b.s) * a_plane;
  const device LB* Bg = B + ulong(g) * b.b_stride + ulong(b.s) * b_plane;
  device uchar* Cg = C + ulong(g) * b.c_stride + ulong(b.s) * c_plane;
  const device uchar* tng = tneed + ulong(g) * ulong(b.tn_stride);
  TfOnGemmArgs a;
  a.m = b.m; a.n = b.n; a.k = b.k; a.s = b.s;
  tf_on_mm_dev_impl<BM, BN, BK, SG, TR, LA, LB>(Ag, Bg, Cg, tng, a, uint2(tg.x, tg.y));
}

#define TF_ON_MM_B(NAME, BM, BN, BK, SG, TR, LA, LB)                                                               \
  [[kernel, max_total_threads_per_threadgroup((SG) * 32)]] void NAME(                                              \
      const device LA* A [[buffer(0)]], const device LB* B [[buffer(1)]],                                          \
      device uchar* C [[buffer(2)]], constant TfOnGemmBatchArgs& b [[buffer(3)]],                                  \
      const device uchar* tneed [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]]) {                        \
    tf_on_mm_batch_impl<BM, BN, BK, SG, TR, LA, LB>(A, B, C, tneed, b, tg);                                        \
  }
TF_ON_MM_B(tf_on_mm_128x64x128_4_n_b, 128u, 64u, 128u, 4u, false, int8_t, int8_t)
TF_ON_MM_B(tf_on_mm_64x128x128_4_n_b, 64u, 128u, 128u, 4u, false, int8_t, int8_t)
#undef TF_ON_MM_B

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
#define TF_ON_LUT_PUT(P, M0, M1, M2, M3) \
  tf_on_put4(P, TF_ON_LUT_W(M0), TF_ON_LUT_W(M1), TF_ON_LUT_W(M2), TF_ON_LUT_W(M3))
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
                                       device int8_t* B, constant TfExl3ToDenseArgs& d,
                                       constant TfOzakiEncodeArgs& a, const device TfOnDenseDisp* disp,
                                       uint use_max_need, uint lane, uint sg, uint2 tg,
                                       threadgroup ushort* idx_tg) {
  const uint hpart = sg >> 1u, ksub = sg & 1u;
  threadgroup ushort* isg = idx_tg + sg * 1024u;
  threadgroup ushort* r0 = isg + ((lane >> 3u) * 16u + (lane & 7u)) * 16u;
  threadgroup ushort* r8 = r0 + 128u;
  const uint tile_n_base = tg.x * 8u + hpart * 4u + (lane >> 3u);
  const ulong plane = ulong(a.n) * ulong(a.k);
  const uint per_sg = max(a.tiles, 2u) >> 1u;
  const uint k_chunk_start = tg.y * (per_sg * 2u) + ksub * per_sg;
  const bool unaligned = (d.aligned4 == 0u) || ((reinterpret_cast<ulong>(trellis) & 3ul) != 0ul) ||
                         ((d.tile_k_stride & 3ul) != 0ul) || ((d.tile_n_stride & 3ul) != 0ul);
  const uint slim = (use_max_need != 0u) ? min(max(disp->max_need, 6u), 8u) : 8u;
  for (uint i = 0u; i < per_sg; ++i) {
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
          if (slim == 6u) {
#pragma clang loop unroll(full)
            for (uint s = 0u; s < 6u; ++s) B[ulong(s) * plane + at] = int8_t(uchar(pack >> (8u * s)));
          } else if (slim == 7u) {
#pragma clang loop unroll(full)
            for (uint s = 0u; s < 7u; ++s) B[ulong(s) * plane + at] = int8_t(uchar(pack >> (8u * s)));
          } else {
#pragma clang loop unroll(full)
            for (uint s = 0u; s < 8u; ++s) B[ulong(s) * plane + at] = int8_t(uchar(pack >> (8u * s)));
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define TF_ON_UNPACK_ENCODE_N(NAME, H)                                                                             \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device uchar* trellis [[buffer(0)]], const device ulong* mul1_lut [[buffer(1)]],                       \
      device int8_t* B [[buffer(2)]], constant TfExl3ToDenseArgs& d [[buffer(3)]],                                 \
      constant TfOzakiEncodeArgs& a [[buffer(4)]], const device TfOnDenseDisp* disp [[buffer(5)]],                 \
      constant uint& use_max_need [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],                          \
      uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {                     \
    threadgroup union { ushort u[4 * 1024]; ushort4 v[1024]; } idx_tg;                                             \
    tf_on_unpack_encode_n_impl<H>(trellis, mul1_lut, B, d, a, disp, use_max_need, lane, sg, tg, idx_tg.u);         \
  }
TF_ON_UNPACK_ENCODE_N(tf_on_unpack_encode_h10_n_s8, 10u)
TF_ON_UNPACK_ENCODE_N(tf_on_unpack_encode_h12_n_s8, 12u)
#undef TF_ON_UNPACK_ENCODE_N

#define TF_ON_UNPACK_ENCODE_NB(NAME, H)                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device uchar* trellis [[buffer(0)]], const device ulong* mul1_lut [[buffer(1)]],                       \
      device int8_t* B [[buffer(2)]], constant TfExl3ToDenseArgs& d [[buffer(3)]],                                 \
      constant TfOzakiEncodeArgs& a [[buffer(4)]], const device TfOnDenseDisp* disp [[buffer(5)]],                 \
      constant uint& use_max_need [[buffer(6)]], constant TfOzakiBatchArgs& b [[buffer(7)]],                       \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                         \
      uint3 tg [[threadgroup_position_in_grid]]) {                                                                 \
    (void)trellis;                                                                                                 \
    threadgroup union { ushort u[4 * 1024]; ushort4 v[1024]; } idx_tg;                                             \
    const uint g = tg.z;                                                                                           \
    if (g >= b.groups) return;                                                                                     \
    const device uchar* tr = reinterpret_cast<const device uchar*>(b.trellis[g]);                                  \
    device int8_t* Bg = B + ulong(g) * b.b_stride;                                                                 \
    tf_on_unpack_encode_n_impl<H>(tr, mul1_lut, Bg, d, a, disp + g, use_max_need, lane, sg,                        \
                                  uint2(tg.x, tg.y), idx_tg.u);                                                    \
  }
TF_ON_UNPACK_ENCODE_NB(tf_on_unpack_encode_h10_n_s8_b, 10u)
TF_ON_UNPACK_ENCODE_NB(tf_on_unpack_encode_h12_n_s8_b, 12u)
#undef TF_ON_UNPACK_ENCODE_NB

template <uint H>
inline void tf_on_col_norm_impl(const device uchar* trellis, const device ulong* w_sq_lut,
                                device atomic_uint* norm_out, constant TfExl3ToDenseArgs& d,
                                constant uint& slot, uint tid, uint lane, uint sg, uint2 tg,
                                threadgroup ushort* idx_tg, threadgroup ulong* col_sq,
                                threadgroup float* red) {
  const uint hpart = sg >> 1u, ksub = sg & 1u;
  threadgroup ushort* isg = idx_tg + sg * 1024u;
  threadgroup ushort* r0 = isg + ((lane >> 3u) * 16u + (lane & 7u)) * 16u;
  threadgroup ushort* r8 = r0 + 128u;
  const uint tile_n_base = tg.x * 8u + hpart * 4u + (lane >> 3u);
  const bool unaligned = (d.aligned4 == 0u) || ((reinterpret_cast<ulong>(trellis) & 3ul) != 0ul) ||
                         ((d.tile_k_stride & 3ul) != 0ul) || ((d.tile_n_stride & 3ul) != 0ul);
  const uint k_tiles = d.k / 16u;
  const uint niters = (k_tiles + 1u) / 2u;
  ulong csq0 = 0ul, csq1 = 0ul;
  for (uint i = 0u; i < niters; ++i) {
    const uint k_tile = i * 2u + ksub;
    if (k_tile < k_tiles) {
      const device uchar* tile = trellis + ulong(k_tile) * d.tile_k_stride + ulong(tile_n_base) * d.tile_n_stride;
      tf_on_unpack_idx<H>(tile, lane, unaligned, r0, r8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_tile < k_tiles) {
      for (uint kl = 0u; kl < 16u; ++kl) {
        csq0 += w_sq_lut[isg[lane * 16u + kl]];
        csq1 += w_sq_lut[isg[(lane + 32u) * 16u + kl]];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  col_sq[sg * 64u + lane] = csq0;
  col_sq[sg * 64u + lane + 32u] = csq1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (ksub == 0u) {
    const ulong s0 = col_sq[(hpart * 2u) * 64u + lane] + col_sq[(hpart * 2u + 1u) * 64u + lane];
    const ulong s1 = col_sq[(hpart * 2u) * 64u + lane + 32u] + col_sq[(hpart * 2u + 1u) * 64u + lane + 32u];
    const float w0 = sqrt(float(s0)) * 1.001f;
    const float w1 = sqrt(float(s1)) * 1.001f;
    const float mx = simd_max(max(w0, w1));
    if (lane == 0u) red[hpart] = mx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const float tg_max = max(red[0], red[1]);
    atomic_fetch_max_explicit(&norm_out[slot], as_type<uint>(tg_max), memory_order_relaxed);
  }
}

#define TF_ON_COL_NORM(NAME, H)                                                                                    \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device uchar* trellis [[buffer(0)]], const device ulong* w_sq_lut [[buffer(1)]],                       \
      device atomic_uint* norm_out [[buffer(2)]], constant TfExl3ToDenseArgs& d [[buffer(3)]],                     \
      constant uint& slot [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                         \
      uint2 tg [[threadgroup_position_in_grid]]) {                                                                 \
    threadgroup union { ushort u[4 * 1024]; ushort4 v[1024]; } idx_tg;                                             \
    threadgroup ulong col_sq[256];                                                                                 \
    threadgroup float red[2];                                                                                      \
    tf_on_col_norm_impl<H>(trellis, w_sq_lut, norm_out, d, slot, tid, lane, sg, tg, idx_tg.u, col_sq, red);        \
  }
TF_ON_COL_NORM(tf_on_col_norm_h10, 10u)
TF_ON_COL_NORM(tf_on_col_norm_h12, 12u)
#undef TF_ON_COL_NORM

#endif
