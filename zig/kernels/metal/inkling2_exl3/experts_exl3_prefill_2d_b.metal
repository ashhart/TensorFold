#if TF_INK_EXL3_PREFILL_2D
// 16KB-TG 512-thr 16-SG double-buffered split-overlap M=128xN=64 (gate/up): 32 float accs/lane, Split-K<=16, 0-ULP.
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_exl3_prefill_2d_m128_n64(
    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]],
    const device TfExl3Expert* descriptors [[buffer(2)]],
    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]],
    device const uint* work [[buffer(5)]], device float* sums [[buffer(6)]],
    constant Exl3UnitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half4 wt[2048];
  const uint experts_n = a.experts & 0xffffu, x_div = a.experts >> 16;
  const bool x_sorted = (x_div & 0x8000u) != 0u;
  const uint entry = work[tg.y], expert = entry & 0xffu, g0 = (entry >> 8) * 128u;
  if (expert >= experts_n) return;
  const uint w0 = 64u * tg.x, count = counts[expert];
  if (g0 >= count || w0 >= a.n) return;
  const uint exp_off = exl3_2d_exp_off(work, expert), rem = min(128u, count - g0);
  const uint K = a.k, steps = K / 128u, nblk = 8u * steps;
  device const TfExl3Expert* d = descriptors + expert;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride, mbase = ulong(expert) * a.cap;
#ifdef TF_INK_UNITS_CODEBOOK
  const uint cb = 0u;
#else
  const uint cb = d->codebook << 16;
#endif
  const uint tn0 = w0 / 16u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  Exl32dDec dec;
  exl3_2d_dec_init(dec, d->halves, hy, lane);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  const half4 z = half4(half(0.0));
  const uint sg_n = sg & 1u;

  if (rem <= 16u) {
    const uint m0 = g0 + hy, m1 = m0 + 8u;
    const bool live0 = m0 < count, live1 = m1 < count;
    const uint sg_k = sg >> 1, k_sg = sg_k * steps;
    const ulong xr0 = live0 ? ulong(exl3_2d_x_row(members, mbase, m0, exp_off, x_div, x_sorted)) * K : 0ul;
    const ulong xr1 = live1 ? ulong(exl3_2d_x_row(members, mbase, m1, exp_off, x_div, x_sorted)) * K : 0ul;
    device const half* x0 = X + xr0 + hx + 16u * k_sg;
    device const half* x1 = X + xr1 + hx + 16u * k_sg;
    device const uchar* r0 = d->trellis + ulong(k_sg) * ks + ulong(tn0 + 2u * sg_n) * ns;
    for (uint step = 0u; step < steps; ++step) {
      half w[16];
      exl3_2d_decode(dec, cb, lut, reinterpret_cast<const device uint*>(r0),
                     reinterpret_cast<const device uint*>(r0 + ns), w);
      r0 += ks;
      exl3_2d_load_left(left, live0 ? *(device const half4*)x0 : z, live1 ? *(device const half4*)x1 : z);
      x0 += 16u; x1 += 16u;
      exl3_2d_load_right_arr(right, w);
      op.run(left, right, acc);
    }
    threadgroup float* part = reinterpret_cast<threadgroup float*>(wt) + sg_n * 2048u;
    if (live0) {
      const uint base = (sg_k * 8u + hy) * 32u + hx;
      TF_UNROLL for (short e = 0; e < 4; ++e) { part[base + uint(e)] = acc[e]; part[base + 16u + uint(e)] = acc[8 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    exl3_2d_splitk_reduce8(part, exp_off, g0, min(8u, rem), w0 + 32u * sg_n, sg_k, lane, sums, a.n);
    if (rem > 8u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live1) {
        const uint base = (sg_k * 8u + hy) * 32u + hx;
        TF_UNROLL for (short e = 0; e < 4; ++e) {
          part[base + uint(e)] = acc[4 + e];
          part[base + 16u + uint(e)] = acc[12 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      exl3_2d_splitk_reduce8(part, exp_off, g0 + 8u, rem - 8u, w0 + 32u * sg_n, sg_k, lane, sums, a.n);
    }
    return;
  }

  auto tot = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL for (short e = 0; e < 16; ++e) tot[e] = 0.0f;

  const uint sg_m = sg >> 1, m_base = g0 + sg_m * 16u;
  const bool mine = m_base < count;
  const uint m0 = m_base + hy, m1 = m0 + 8u;
  const bool live0 = m0 < count, live1 = m1 < count;
  const ulong xr0 = live0 ? ulong(exl3_2d_x_row(members, mbase, m0, exp_off, x_div, x_sorted)) * K : 0ul;
  const ulong xr1 = live1 ? ulong(exl3_2d_x_row(members, mbase, m1, exp_off, x_div, x_sorted)) * K : 0ul;
  device const half* px0 = X + xr0 + hx;
  device const half* px1 = X + xr1 + hx;

  const uint dec_k = sg >> 2, dec_n32 = (sg >> 1) & 1u, dec_h16 = sg & 1u;
  const uint wb_dec = (2u * dec_k + dec_n32) * 128u + dec_h16 * 64u + lane;
  const ulong step4 = 4ul * ks;
  device const uchar* r0 = d->trellis + ulong(dec_k) * ks + ulong(tn0 + (sg & 3u)) * ns;
  bool first_slice = true;
  uint slice_end = steps;
  {
    Exl32dRaw1 raw;
    half w[8];
    exl3_2d_pref1(dec, reinterpret_cast<const device uint*>(r0), raw);
    r0 += step4;
    exl3_2d_unp1(dec, cb, lut, raw, w);
    exl3_2d_store_wt1(wt, wb_dec, w);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint c0 = 0u; c0 < nblk; c0 += 4u) {
    const uint cur = (c0 >> 2) & 1u, nxt = cur ^ 1u;
    const bool has_next = (c0 + 4u < nblk);
    Exl32dRaw1 raw_n;
    if (has_next) {
      exl3_2d_pref1(dec, reinterpret_cast<const device uint*>(r0), raw_n);
      r0 += step4;
    }
    threadgroup const half4* wtc = wt + cur * 1024u;
    if (slice_end > c0 + 4u) {
      if (mine) {
        TF_UNROLL for (uint i = 0u; i < 2u; ++i) {
          exl3_2d_load_left(left, live0 ? *(device const half4*)px0 : z, live1 ? *(device const half4*)px1 : z);
          px0 += 16u; px1 += 16u;
          exl3_2d_load_right(right, wtc, (2u * i + sg_n) * 128u + lane);
          op.run(left, right, acc);
        }
      }
      if (has_next) {
        half wn[8];
        exl3_2d_unp1(dec, cb, lut, raw_n, wn);
        exl3_2d_store_wt1(wt + nxt * 1024u, wb_dec, wn);
      }
      if (mine) {
        TF_UNROLL for (uint i = 2u; i < 4u; ++i) {
          exl3_2d_load_left(left, live0 ? *(device const half4*)px0 : z, live1 ? *(device const half4*)px1 : z);
          px0 += 16u; px1 += 16u;
          exl3_2d_load_right(right, wtc, (2u * i + sg_n) * 128u + lane);
          op.run(left, right, acc);
        }
      }
    } else {
      if (mine) {
        TF_UNROLL for (uint i = 0u; i < 2u; ++i) {
          exl3_2d_load_left(left, live0 ? *(device const half4*)px0 : z, live1 ? *(device const half4*)px1 : z);
          px0 += 16u; px1 += 16u;
          exl3_2d_load_right(right, wtc, (2u * i + sg_n) * 128u + lane);
          op.run(left, right, acc);
          if (c0 + i + 1u == slice_end) { exl3_2d_fold_slice32(tot, acc, first_slice); slice_end += steps; }
        }
      }
      if (has_next) {
        half wn[8];
        exl3_2d_unp1(dec, cb, lut, raw_n, wn);
        exl3_2d_store_wt1(wt + nxt * 1024u, wb_dec, wn);
      }
      if (mine) {
        TF_UNROLL for (uint i = 2u; i < 4u; ++i) {
          exl3_2d_load_left(left, live0 ? *(device const half4*)px0 : z, live1 ? *(device const half4*)px1 : z);
          px0 += 16u; px1 += 16u;
          exl3_2d_load_right(right, wtc, (2u * i + sg_n) * 128u + lane);
          op.run(left, right, acc);
          if (c0 + i + 1u == slice_end) { exl3_2d_fold_slice32(tot, acc, first_slice); slice_end += steps; }
        }
      }
    }
    if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint col_base = w0 + 32u * sg_n + hx;
  if (live0) {
    device float* p = sums + ulong(exl3_2d_dst_row(m0, exp_off)) * a.n + col_base;
    *(device float4*)p = float4(tot[0], tot[1], tot[2], tot[3]);
    *(device float4*)(p + 16u) = float4(tot[8], tot[9], tot[10], tot[11]);
  }
  if (live1) {
    device float* p = sums + ulong(exl3_2d_dst_row(m1, exp_off)) * a.n + col_base;
    *(device float4*)p = float4(tot[4], tot[5], tot[6], tot[7]);
    *(device float4*)(p + 16u) = float4(tot[12], tot[13], tot[14], tot[15]);
  }
}

#undef EXL3_2D_FAST
#endif
