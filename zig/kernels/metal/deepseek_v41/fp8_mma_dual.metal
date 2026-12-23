// DeepSeek V4.1 M5+ fused dual-output FP8 NAX 128x64x64 (4-SG, 128T): shares X strips across two same-K weights.
#if TF_DSV41_NAX

struct TfDsv41Fp8MmaDualArgs {
  uint K, N0, N1, R, gx0;
};

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_fp8_mma_nax128_dual_bf16(
    const device ushort* X [[buffer(0)]],
    const device uchar* W0 [[buffer(1)]], const device uchar* S0 [[buffer(2)]], device bfloat* Y0 [[buffer(3)]],
    const device uchar* W1 [[buffer(4)]], const device uchar* S1 [[buffer(5)]], device bfloat* Y1 [[buffer(6)]],
    constant TfDsv41Fp8MmaDualArgs& a [[buffer(7)]],
    uint2 tg_raw [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  threadgroup bfloat wt[2][64 * 64];
  const uint2 tg = tf_dsv41_nax_swizzle(tg_raw, grid);
  const bool second = tg.x >= a.gx0;
  const uint tx = second ? (tg.x - a.gx0) : tg.x;
  const uint N = second ? a.N1 : a.N0;
  const uint n0 = tx * 64u, r0 = tg.y * 128u;
  if (r0 >= a.R || n0 >= N) return;
  const uint nr = min(128u, a.R - r0);
  const uint rbase = (r0 + 128u <= a.R) ? r0 : (a.R - 128u);
  const uint roff = r0 - rbase;
  const uint groups = a.K / 32u, steps = a.K / 64u;

  const device uchar* Wg = second ? W1 : W0;
  const device uchar* Sg = second ? S1 : S0;
  device bfloat* Yg = second ? Y1 : Y0;

  const uint wrow = tid >> 1u;
  const uint wg = tid & 1u;
  const uint wcol = wg * 32u;
  const uint dst_off = wrow * 64u + wcol;
  const bool wlive = n0 + wrow < N;
  const device uchar* Wt = Wg + ulong(min(n0 + wrow, N - 1u)) * a.K + wcol;
  const device uchar* Sn = Sg + ulong(min(tx * 2u + (wrow >> 5u), N / 32u - 1u)) * groups;

  if (wlive) {
    tf_dsv41_nax_stage32_fast(wt[0] + dst_off, *(const device uint4*)(Wt), *(const device uint4*)(Wt + 16u), Sn[wg]);
  } else {
    tf_dsv41_nax_zero16(wt[0] + dst_off);
    tf_dsv41_nax_zero16(wt[0] + dst_off + 16u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_mul = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac =
      matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
  matmul2d<d_mac, execution_simdgroups<4>> op_mac;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xt((device bfloat*)(X + ulong(rbase) * a.K),
                                                                dextents<int32_t, 2>(int(a.K), 128));
  tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tb0(wt[0], extents<int, 64, 64>{});
  tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tb1(wt[1], extents<int, 64, 64>{});
  auto tot = op_mac.template get_destination_cooperative_tensor<decltype(xt), decltype(tb0), float>();

  for (uint s = 0u; s < steps; s += 2u) {
    auto xg0 = xt.slice<64, 128>(int(s * 64u), 0);
    if (s == 0u) op_mul.run(xg0, tb0, tot);
    else op_mac.run(xg0, tb0, tot);
    if (s + 1u < steps) {
      if (wlive) {
        const device uchar* Wn1 = Wt + (s + 1u) * 64u;
        tf_dsv41_nax_stage32_fast(wt[1] + dst_off, *(const device uint4*)(Wn1), *(const device uint4*)(Wn1 + 16u), Sn[(s + 1u) * 2u + wg]);
      } else {
        tf_dsv41_nax_zero16(wt[1] + dst_off);
        tf_dsv41_nax_zero16(wt[1] + dst_off + 16u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto xg1 = xt.slice<64, 128>(int((s + 1u) * 64u), 0);
      op_mac.run(xg1, tb1, tot);
      if (s + 2u < steps) {
        if (wlive) {
          const device uchar* Wn2 = Wt + (s + 2u) * 64u;
          tf_dsv41_nax_stage32_fast(wt[0] + dst_off, *(const device uint4*)(Wn2), *(const device uint4*)(Wn2 + 16u), Sn[(s + 2u) * 2u + wg]);
        } else {
          tf_dsv41_nax_zero16(wt[0] + dst_off);
          tf_dsv41_nax_zero16(wt[0] + dst_off + 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  if (nr == 128u && roff == 0u && n0 + 64u <= N) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> yt(Yg + ulong(r0) * N + n0,
                                                                  dextents<int32_t, 2>(int(N), 128));
    auto out_bf = op_mac.template get_destination_cooperative_tensor<decltype(xt), decltype(tb0), bfloat>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) out_bf[i] = bfloat(tot[i]);
    out_bf.store(yt);
  } else {
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
      if (!tot.is_valid_element(i)) continue;
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr >= roff && rr < roff + nr && cc < N) Yg[ulong(r0 + rr - roff) * N + cc] = bfloat(tot[i]);
    }
  }
}

#endif
