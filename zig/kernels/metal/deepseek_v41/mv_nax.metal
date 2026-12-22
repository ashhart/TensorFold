// DeepSeek V4.1 BF16 prompt projections on M5+ Metal 4 NAX (direct device tensors, zero TGSM, zero barriers).
#include <metal_stdlib>
using namespace metal;

#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct MvNaxArgs {
  uint k, n, rows;
};

inline uint2 mvnax_swizzle(uint2 tg, uint2 grid) {
  const uint sw = 8u;
  const uint id = tg.y * grid.x + tg.x;
  const uint band = id / (grid.x * sw);
  const uint rem = id % (grid.x * sw);
  const uint rows_in_band = min(sw, grid.y - band * sw);
  return uint2(rem / rows_in_band, band * sw + rem % rows_in_band);
}

template <int BN, typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_mv_nax(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device T* Y [[buffer(2)]], constant MvNaxArgs& a [[buffer(3)]],
    uint2 tg_raw [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]]) {
  using namespace mpp::tensor_ops;
  const uint2 tg = mvnax_swizzle(tg_raw, grid);
  const uint r0 = tg.y * 64u, n0 = tg.x * uint(BN);
  if (r0 >= a.rows || n0 >= a.n) return;
  const uint nr = min(64u, a.rows - r0);
  const uint nc = min(uint(BN), a.n - n0);

  constexpr auto desc = matmul2d_descriptor(64, BN, static_cast<int>(dynamic_extent), false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tX((device bfloat*)(X + ulong(r0) * a.k),
                                                                dextents<int32_t, 2>(int(a.k), int(nr)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW((device bfloat*)(W + ulong(n0) * a.k),
                                                                dextents<int32_t, 2>(int(a.k), int(nc)));
  auto acc = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
  op.run(tX, tW, acc);

  if (nr == 64u && nc == uint(BN)) {
    tensor<device T, dextents<int32_t, 2>, tensor_inline> tY(Y + ulong(r0) * a.n + n0,
                                                             dextents<int32_t, 2>(int(a.n), 64));
    if constexpr (is_same_v<T, float>) {
      acc.store(tY);
    } else {
      auto out_bf = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), bfloat>();
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) out_bf[i] = bfloat(acc[i]);
      out_bf.store(tY);
    }
  } else {
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      auto idx = acc.get_multidimensional_index(i);
      const uint cc = uint(idx[0]), rr = uint(idx[1]);
      if (rr < nr && cc < nc) Y[ulong(r0 + rr) * a.n + n0 + cc] = T(acc[i]);
    }
  }
}

template [[host_name("tf_dsv41_mv_nax_64_f32")]] [[kernel]] decltype(tf_dsv41_mv_nax<64, float>) tf_dsv41_mv_nax<64, float>;
template [[host_name("tf_dsv41_mv_nax_64_bf16")]] [[kernel]] decltype(tf_dsv41_mv_nax<64, bfloat>) tf_dsv41_mv_nax<64, bfloat>;
template [[host_name("tf_dsv41_mv_nax_32_f32")]] [[kernel]] decltype(tf_dsv41_mv_nax<32, float>) tf_dsv41_mv_nax<32, float>;
template [[host_name("tf_dsv41_mv_nax_32_bf16")]] [[kernel]] decltype(tf_dsv41_mv_nax<32, bfloat>) tf_dsv41_mv_nax<32, bfloat>;
#endif
