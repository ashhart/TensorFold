// Ozaki-II Track B2: radix-2048 exact mul1 decomposition on FP16->FP32 NAX.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

template <uint CAP, uint MUL, uint SHIFT, typename T>
inline void tf_ozaki_moe_b2_acc(thread long (&acc)[CAP], thread T& cT) {
#pragma clang loop unroll(full)
  for (ushort e = 0u; e < CAP; ++e) {
    acc[e] += (long(MUL) * long(int(cT[e]))) << SHIFT;
    cT[e] = 0.0f;
  }
}

inline void tf_ozaki_moe_lut_put4_h2(threadgroup half* ps, threadgroup half* pe,
                                     constant half* b2_s, constant half* b2_e,
                                     ushort g0, ushort g1, ushort g2, ushort g3) {
  *reinterpret_cast<threadgroup half4*>(ps) = half4(b2_s[g0], b2_s[g1], b2_s[g2], b2_s[g3]);
  *reinterpret_cast<threadgroup half4*>(pe) = half4(b2_e[g0], b2_e[g1], b2_e[g2], b2_e[g3]);
}

template <uint H, uint KS>
inline void tf_ozaki_moe_lut_unpack_h2_stride(const device uchar* tile, uint lane, bool unaligned,
                                              constant half* b2_s, constant half* b2_e,
                                              threadgroup half* bs, threadgroup half* be) {
  uint ws[(H == 5u ? 3u : (H / 2u)) + 1u];
  if constexpr (H == 5u) tf_ozaki_moe_words5(tile, lane, unaligned, ws);
  else tf_ozaki_moe_words<H / 2u>(tile, lane, unaligned, ws);
  constexpr uint R8 = 8u * KS;
#define TF_OZAKI_MOE_H_W(M) tf_ozaki_mul1_sum(tf_ozaki_moe_state<H, M>(ws))
#define TF_OZAKI_MOE_H_PUT(PS, PE, M0, M1, M2, M3) \
  tf_ozaki_moe_lut_put4_h2(PS, PE, b2_s, b2_e, TF_OZAKI_MOE_H_W(M0), TF_OZAKI_MOE_H_W(M1), \
                           TF_OZAKI_MOE_H_W(M2), TF_OZAKI_MOE_H_W(M3))
  TF_OZAKI_MOE_H_PUT(bs + 0u, be + 0u, 0u, 1u, 8u, 9u);
  TF_OZAKI_MOE_H_PUT(bs + 4u, be + 4u, 16u, 17u, 24u, 25u);
  TF_OZAKI_MOE_H_PUT(bs + 8u, be + 8u, 2u, 3u, 10u, 11u);
  TF_OZAKI_MOE_H_PUT(bs + 12u, be + 12u, 18u, 19u, 26u, 27u);
  TF_OZAKI_MOE_H_PUT(bs + R8 + 0u, be + R8 + 0u, 4u, 5u, 12u, 13u);
  TF_OZAKI_MOE_H_PUT(bs + R8 + 4u, be + R8 + 4u, 20u, 21u, 28u, 29u);
  TF_OZAKI_MOE_H_PUT(bs + R8 + 8u, be + R8 + 8u, 6u, 7u, 14u, 15u);
  TF_OZAKI_MOE_H_PUT(bs + R8 + 12u, be + R8 + 12u, 22u, 23u, 30u, 31u);
#undef TF_OZAKI_MOE_H_PUT
#undef TF_OZAKI_MOE_H_W
}

template <uint H, uint BM, bool HIGH>
inline void tf_ozaki_moe_gemm_b2_bk32_impl(const device TfExl3Expert* desc, const device TfOzakiMoePlan* plan,
                                           const device half* A_b2, const device int* ex, device float* sums,
                                           constant half* b2_s, constant half* b2_e,
                                           const device long* row_sum, const device TfOzakiMoeDispatch* disp,
                                           constant TfOzakiMoeGemmArgs& a, uint tid, uint sg, uint lane, uint2 tg,
                                           threadgroup half* bh) {
  (void)tid;
  using namespace mpp::tensor_ops;
  constexpr uint cls = (BM == 64u) ? 0u : (BM == 32u ? 1u : 2u);
  const uint gx = a.n / 64u;
  const uint fc = HIGH ? disp->ind_high[cls][1] : disp->ind_fast[cls][1];
  constexpr uint G = 16u;
  const uint lin = tg.y * gx + tg.x;
  const uint grp = lin / (G * gx);
  const uint rem = lin - grp * (G * gx);
  const uint r = (fc - grp * G < G) ? (fc - grp * G) : G;
  const uint nb = rem / r;
  const uint tile_pos = grp * G + (rem - nb * r);
  const uint tile_idx = HIGH ? disp->high_list[cls * TF_OZAKI_MOE_TILES + tile_pos]
                             : disp->fast_list[cls * TF_OZAKI_MOE_TILES + tile_pos];
  const TfOzakiMoeTile tile = plan->flat[tile_idx];
  const TfExl3Expert d = desc[tile.expert_id];
  const bool unaligned = ((reinterpret_cast<ulong>(d.trellis) & 3ul) != 0ul) ||
                         ((d.tile_k_stride & 3ul) != 0ul) || ((d.tile_n_stride & 3ul) != 0ul);
  if (d.halves != H || d.codebook != 2u) return;
  constexpr auto mmdesc = matmul2d_descriptor(BM, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<mmdesc, execution_simdgroups<4>> op;
  const uint n0 = nb * 64u, m0 = tile.x_rot_tile_idx;
  const ulong plane = ulong(a.xrot_rows) * ulong(a.k);
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
      (device half*)A_b2, dextents<int32_t, 2>(int(a.k), int(a.xrot_rows)));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA1(
      (device half*)(A_b2 + plane), dextents<int32_t, 2>(int(a.k), int(a.xrot_rows)));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA2(
      (device half*)(A_b2 + (HIGH ? 2ul : 0ul) * plane), dextents<int32_t, 2>(int(a.k), int(a.xrot_rows)));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tBs0(
      (threadgroup half*)bh, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tBe0(
      (threadgroup half*)bh + 2048u, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tBs1(
      (threadgroup half*)bh + 4096u, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tBe1(
      (threadgroup half*)bh + 6144u, dextents<int32_t, 2>(32, 64));
  auto sA = tA0.template slice<32, BM>(0, int(m0));
  auto cT0 = op.template get_destination_cooperative_tensor<decltype(sA), decltype(tBs0), float>();
  constexpr ushort CAP = ushort(BM * 64u / 128u);
  long acc[CAP];
#pragma clang loop unroll(full)
  for (ushort e = 0u; e < CAP; ++e) { acc[e] = 0; cT0[e] = 0.0f; }
  const uint niter = a.k / 32u;
  const uint nl0 = (lane >> 3u) * 16u + (lane & 7u);
  if (sg < 2u) {
    const uint tile_n = n0 / 16u + (lane >> 3u);
    const device uchar* tb = d.trellis + ulong(sg) * d.tile_k_stride + ulong(tile_n) * d.tile_n_stride;
    threadgroup half* b0 = bh + nl0 * 32u + sg * 16u;
    tf_ozaki_moe_lut_unpack_h2_stride<H, 32u>(tb, lane, unaligned, b2_s, b2_e, b0, b0 + 2048u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#define TF_OZAKI_MOE_B2_MMA_CUR(BS, BE) \
    op.run(a0, BS, cT0); \
    tf_ozaki_moe_b2_acc<CAP, 887u, 0u>(acc, cT0); \
    op.run(a1, BS, cT0); \
    tf_ozaki_moe_b2_acc<CAP, 887u, 11u>(acc, cT0); \
    op.run(a0, BE, cT0); \
    tf_ozaki_moe_b2_acc<CAP, 1u, 0u>(acc, cT0); \
    op.run(a1, BE, cT0); \
    tf_ozaki_moe_b2_acc<CAP, 1u, 11u>(acc, cT0); \
    if constexpr (HIGH) { \
      auto a2 = tA2.template slice<32, BM>(int(iter * 32u), int(m0)); \
      op.run(a2, BS, cT0); \
      tf_ozaki_moe_b2_acc<CAP, 887u, 22u>(acc, cT0); \
      op.run(a2, BE, cT0); \
      tf_ozaki_moe_b2_acc<CAP, 1u, 22u>(acc, cT0); \
    }
#define TF_OZAKI_MOE_B2_UNPACK(NEXT, BUF) \
    if (sg < 2u) { \
      const uint kb = (NEXT) * 2u + sg; \
      const uint tile_n = n0 / 16u + (lane >> 3u); \
      const device uchar* tb = d.trellis + ulong(kb) * d.tile_k_stride + ulong(tile_n) * d.tile_n_stride; \
      threadgroup half* b0 = (BUF) + nl0 * 32u + sg * 16u; \
      tf_ozaki_moe_lut_unpack_h2_stride<H, 32u>(tb, lane, unaligned, b2_s, b2_e, b0, b0 + 2048u); \
    }
  for (uint iter = 0u; iter < niter; ++iter) {
    const uint cur = iter & 1u;
    auto a0 = tA0.template slice<32, BM>(int(iter * 32u), int(m0));
    auto a1 = tA1.template slice<32, BM>(int(iter * 32u), int(m0));
    if (iter + 1u < niter) TF_OZAKI_MOE_B2_UNPACK(iter + 1u, bh + (cur ^ 1u) * 4096u)
    if (cur == 0u) { TF_OZAKI_MOE_B2_MMA_CUR(tBs0, tBe0) }
    else { TF_OZAKI_MOE_B2_MMA_CUR(tBs1, tBe1) }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#undef TF_OZAKI_MOE_B2_UNPACK
#undef TF_OZAKI_MOE_B2_MMA_CUR
#pragma clang loop unroll(full)
  for (ushort e = 0u; e < CAP; ++e) {
    const auto idx = cT0.get_multidimensional_index(e);
    const uint col = uint(idx[0]), row = uint(idx[1]);
    if (row >= tile.tile_rows) continue;
    const int exv = ex[m0 + row];
    if (exv == 0x7fffffff) continue;
    const uint slot = plan->order[tile.slot_start + row];
    const long dot = acc[e] - long(238) * row_sum[m0 + row];
    sums[ulong(a.row_offset + slot) * ulong(a.n) + ulong(n0 + col)] = ldexp(float(dot), exv - 47);
  }
}

#define TF_OZAKI_MOE_GEMM_B2_SM(NAME, H, B, HI)                                                                    \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device TfExl3Expert* desc [[buffer(0)]], const device TfOzakiMoePlan* plan [[buffer(1)]],              \
      const device half* A_b2 [[buffer(2)]], const device int* ex [[buffer(3)]],                                   \
      device float* sums [[buffer(4)]], constant TfOzakiMoeGemmArgs& a [[buffer(5)]],                              \
      constant half* b2_s [[buffer(6)]], constant half* b2_e [[buffer(7)]],                                        \
      const device uchar* tile_need [[buffer(8)]], const device long* row_sum [[buffer(9)]],                       \
      const device TfOzakiMoeDispatch* disp [[buffer(10)]],                                                        \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {                        \
    (void)tile_need;                                                                                               \
    threadgroup union { half u[8192]; half4 v[2048]; } bh;                                                         \
    tf_ozaki_moe_gemm_b2_bk32_impl<H, B, HI>(desc, plan, A_b2, ex, sums, b2_s, b2_e, row_sum, disp, a, tid, sg,    \
                                             lane, tg, bh.u);                                                      \
  }
TF_OZAKI_MOE_GEMM_B2_SM(tf_ozaki_moe_gemm_h5_bm32_b2, 5u, 32u, false)
TF_OZAKI_MOE_GEMM_B2_SM(tf_ozaki_moe_gemm_h5_bm16_b2, 5u, 16u, false)
TF_OZAKI_MOE_GEMM_B2_SM(tf_ozaki_moe_gemm_h6_bm32_b2, 6u, 32u, false)
TF_OZAKI_MOE_GEMM_B2_SM(tf_ozaki_moe_gemm_h6_bm16_b2, 6u, 16u, false)
TF_OZAKI_MOE_GEMM_B2_SM(tf_ozaki_moe_gemm_h5_bm32_b2_high, 5u, 32u, true)
TF_OZAKI_MOE_GEMM_B2_SM(tf_ozaki_moe_gemm_h5_bm16_b2_high, 5u, 16u, true)
TF_OZAKI_MOE_GEMM_B2_SM(tf_ozaki_moe_gemm_h6_bm32_b2_high, 6u, 32u, true)
TF_OZAKI_MOE_GEMM_B2_SM(tf_ozaki_moe_gemm_h6_bm16_b2_high, 6u, 16u, true)
#undef TF_OZAKI_MOE_GEMM_B2_SM

#endif
