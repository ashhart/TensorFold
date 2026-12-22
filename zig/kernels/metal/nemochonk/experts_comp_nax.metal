// NemoChonk experimental c4x2 compacted MXFP4 prefill kernels (tiny-tile GEMV + Metal 4 NAX W1 & W2).
#include "experts_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w1_gemv4_comp(
    device const bfloat* X_sorted [[buffer(0)]],
    device const uchar* comp_slab [[buffer(1)]],
    device const CompMeta* metas [[buffer(2)]],
    device const uint4* tiles [[buffer(3)]],
    device bfloat* act [[buffer(4)]],
    constant XpArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = (tg.x * 4u + sg) * 4u + (lane >> 3);
  if (n >= a.N) return;
  const uint c = lane & 7u;
  const uint4 tile = tiles[tg.y];
  const uint e = tile.x, first = tile.y, rn = tile.z;
  const CompMeta cm = metas[e];
  const uint pad_I = min(a.N, (cm.live_I + 63u) & ~63u);
  if (n >= pad_I) return;
  if (n >= cm.live_I) {
    if (c == 0u) for (uint r = 0u; r < rn; ++r) act[ulong(first + r) * a.N + n] = bfloat(0.0f);
    return;
  }
  const uint groups = a.K >> 5, rowb = a.K >> 1;
  device const uchar* wp = comp_slab + cm.w1p_off + ulong(n) * rowb;
  device const uchar* ws = comp_slab + cm.w1s_off + ulong(n) * groups;
  if (rn == 1u) {
    device const bfloat* xp[1] = { X_sorted + ulong(first) * a.K };
    nc_w1_comp_1r_run<1>(xp, wp, ws, act, groups, a.N, first, n, c, a.clamp_scale);
  } else if (rn == 2u) {
    device const bfloat* xp[2] = { X_sorted + ulong(first) * a.K, X_sorted + ulong(first + 1u) * a.K };
    nc_w1_comp_1r_run<2>(xp, wp, ws, act, groups, a.N, first, n, c, a.clamp_scale);
  } else if (rn == 3u) {
    device const bfloat* xp[3] = { X_sorted + ulong(first) * a.K, X_sorted + ulong(first + 1u) * a.K, X_sorted + ulong(first + 2u) * a.K };
    nc_w1_comp_1r_run<3>(xp, wp, ws, act, groups, a.N, first, n, c, a.clamp_scale);
  } else {
    device const bfloat* xp[4] = { X_sorted + ulong(first) * a.K, X_sorted + ulong(first + 1u) * a.K, X_sorted + ulong(first + 2u) * a.K, X_sorted + ulong(first + 3u) * a.K };
    nc_w1_comp_1r_run<4>(xp, wp, ws, act, groups, a.N, first, n, c, a.clamp_scale);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w2_gemv2_comp(
    device const bfloat* act [[buffer(0)]],
    device const uchar* comp_slab [[buffer(1)]],
    device const CompMeta* metas [[buffer(2)]],
    device const uchar* g_lut_all [[buffer(3)]],
    device const uint4* tiles [[buffer(4)]],
    device bfloat* xout [[buffer(5)]],
    constant XpArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg;
  if (n >= a.N) return;
  const uint4 tile = tiles[tg.y];
  const uint e = tile.x, first = tile.y, rn = tile.z;
  const CompMeta cm = metas[e];
  const uint n_pairs = cm.n_ch4 >> 1, groups = a.K >> 5;
  device const uint* wp_u = reinterpret_cast<device const uint*>(comp_slab + cm.w2p_off + ulong(n) * cm.w2_row_bytes);
  device const uchar* ws = comp_slab + cm.w2s_off + ulong(n) * groups;
  device const uchar* glut = g_lut_all + cm.g_lut_off;
  device const bfloat* x0 = act + ulong(first) * a.K;
  if (rn == 1u) {
    float acc = 0.0f;
    for (uint p = lane; p < n_pairs; p += 32u) {
      float4 wa, wb; nc_xp_fp4_unpack8(wp_u[p], wa, wb);
      const uint4 xv = *reinterpret_cast<device const uint4*>(x0 + (p << 3));
      acc = fma(dot(nc_bf16x4(xv.xy), wa), nc_e8m0_fp4(ws[glut[p * 2u]]), acc);
      acc = fma(dot(nc_bf16x4(xv.zw), wb), nc_e8m0_fp4(ws[glut[p * 2u + 1u]]), acc);
    }
    const float v = simd_sum(acc);
    if (lane == 0u) xout[ulong(first) * a.N + n] = bfloat(v);
  } else {
    device const bfloat* x1 = x0 + a.K;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint p = lane; p < n_pairs; p += 32u) {
      float4 wa, wb; nc_xp_fp4_unpack8(wp_u[p], wa, wb);
      const float fa = nc_e8m0_fp4(ws[glut[p * 2u]]), fb = nc_e8m0_fp4(ws[glut[p * 2u + 1u]]);
      const uint4 xv0 = *reinterpret_cast<device const uint4*>(x0 + (p << 3));
      const uint4 xv1 = *reinterpret_cast<device const uint4*>(x1 + (p << 3));
      a0 = fma(dot(nc_bf16x4(xv0.xy), wa), fa, a0); a0 = fma(dot(nc_bf16x4(xv0.zw), wb), fb, a0);
      a1 = fma(dot(nc_bf16x4(xv1.xy), wa), fa, a1); a1 = fma(dot(nc_bf16x4(xv1.zw), wb), fb, a1);
    }
    const float v0 = simd_sum(a0), v1 = simd_sum(a1);
    if (lane == 0u) { xout[ulong(first) * a.N + n] = bfloat(v0); xout[ulong(first + 1u) * a.N + n] = bfloat(v1); }
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

template <int TM>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w1_nax_comp_impl(
    device const bfloat* X [[buffer(0)]],
    device const uchar* comp_slab [[buffer(1)]],
    device const CompMeta* metas [[buffer(2)]],
    device const uint4* tiles [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant XpArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u;
  if (n0 >= a.N) return;
  const uint4 tile = tiles[tg.y];
  const uint e = tile.x, first = tile.y, rn = tile.z;
  const CompMeta cm = metas[e];
  if (n0 >= cm.live_I) return;

  constexpr uint W_LD = 72u;
  constexpr uint BUF_ELEMS = 64u * W_LD;
  threadgroup bfloat sm_w[2u * BUF_ELEMS];
  constexpr auto desc = matmul2d_descriptor(TM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(first) * a.K), dextents<int32_t, 2>(int(a.K), int(rn)));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(sm_w, dextents<int32_t, 2>(int(W_LD), 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw1(sm_w + BUF_ELEMS, dextents<int32_t, 2>(int(W_LD), 64));
  auto a0 = tx.slice(0, 0); auto b0 = tw0.slice(0, 0); auto b1 = tw1.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint k_groups = a.K >> 5, rowb = a.K >> 1;
  const uint rw = tid >> 1, col32 = (tid & 1u) << 5;
  const bool live = (n0 + rw) < cm.live_I;
  device const uchar* wp_row = comp_slab + cm.w1p_off + ulong(live ? (n0 + rw) : 0u) * rowb;
  device const uchar* ws_row = comp_slab + cm.w1s_off + ulong(live ? (n0 + rw) : 0u) * k_groups;

  auto fetch_k = [&](uint k_off, thread uint4& q_out, thread uchar& e_out) {
    if (live) {
      e_out = ws_row[(k_off + col32) >> 5];
      q_out = *reinterpret_cast<device const uint4*>(wp_row + ((k_off + col32) >> 1));
    }
  };
  auto store_k = [&](uint4 q_in, uchar e_in, uint buf_idx) {
    threadgroup bfloat* dst = sm_w + buf_idx * BUF_ELEMS + rw * W_LD + col32;
    if (live) nc_xp_fp4_dequant32_bf_fast(q_in, e_in, dst);
    else {
      threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst);
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) d4[j] = uint4(0u);
    }
  };

  uint4 q_cur = uint4(0u), q_nxt = uint4(0u);
  uchar e_cur = 0u, e_nxt = 0u;
  fetch_k(0u, q_cur, e_cur);
  store_k(q_cur, e_cur, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k0 = 0u; k0 < a.K; k0 += 128u) {
    const bool has1 = (k0 + 64u) < a.K;
    if (has1) fetch_k(k0 + 64u, q_nxt, e_nxt);
    auto ak0 = tx.slice(int(k0), 0); op.run(ak0, b0, tot);
    if (has1) { store_k(q_nxt, e_nxt, 1u); threadgroup_barrier(mem_flags::mem_threadgroup); } else break;
    const bool has2 = (k0 + 128u) < a.K;
    if (has2) fetch_k(k0 + 128u, q_cur, e_cur);
    auto ak1 = tx.slice(int(k0 + 64u), 0); op.run(ak1, b1, tot);
    if (has2) { store_k(q_cur, e_cur, 0u); threadgroup_barrier(mem_flags::mem_threadgroup); }
  }

  const uint cols_rem = min(64u, a.N - n0);
  if (rn == uint(TM) && cols_rem == 64u) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(
        Y + ulong(first) * a.N + n0, dextents<int32_t, 2>(int(a.N), TM));
    auto tot_bf = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, bfloat>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) tot_bf[i] = bfloat(nc_clamped_relu2(tot[i], a.clamp_scale));
    tot_bf.store(ty);
  } else if (uint(TM) <= 128u && cols_rem == 64u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tot_bf = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, bfloat>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) tot_bf[i] = bfloat(nc_clamped_relu2(tot[i], a.clamp_scale));
    tensor<threadgroup bfloat, extents<int32_t, 64, TM>, tensor_inline> t_sm(sm_w, extents<int32_t, 64, TM>());
    tot_bf.store(t_sm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r_init = tid >> 3, c_u4 = tid & 7u;
    device uint4* y4 = reinterpret_cast<device uint4*>(Y + ulong(first) * a.N + n0);
    threadgroup const uint4* s4 = reinterpret_cast<threadgroup const uint4*>(sm_w);
    const ulong y_st4 = ulong(a.N >> 3);
    for (uint r = r_init; r < rn; r += 16u) y4[ulong(r) * y_st4 + c_u4] = s4[r * 8u + c_u4];
  } else {
    device bfloat* Yo = Y + ulong(first) * a.N + n0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < rn && c < cols_rem) Yo[ulong(r) * a.N + c] = bfloat(nc_clamped_relu2(tot[i], a.clamp_scale));
    }
  }
}

template <int TM>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w2_nax_comp_impl(
    device const bfloat* act [[buffer(0)]],
    device const uchar* comp_slab [[buffer(1)]],
    device const CompMeta* metas [[buffer(2)]],
    device const uchar* g_lut_all [[buffer(3)]],
    device const uint4* tiles [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant XpArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u;
  if (n0 >= a.N) return;
  const uint4 tile = tiles[tg.y];
  const uint e = tile.x, first = tile.y, rn = tile.z;
  const CompMeta cm = metas[e];
  const uint live_K = cm.n_ch4 * 4u;

  constexpr uint W_LD = 72u;
  threadgroup bfloat sm_w[64u * W_LD];
  constexpr auto desc = matmul2d_descriptor(TM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(act + ulong(first) * a.K), dextents<int32_t, 2>(int(a.K), int(rn)));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(sm_w, dextents<int32_t, 2>(int(W_LD), 64));
  auto a0 = tx.slice(0, 0); auto b0 = tw0.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint k_groups = a.K >> 5;
  const uint rw = tid >> 1, col32 = (tid & 1u) << 5;
  const bool live = (n0 + rw) < a.N;
  device const uchar* wp_row = comp_slab + cm.w2p_off + ulong(live ? (n0 + rw) : 0u) * cm.w2_row_bytes;
  device const uchar* ws_row = comp_slab + cm.w2s_off + ulong(live ? (n0 + rw) : 0u) * k_groups;
  device const uchar* glut = g_lut_all + cm.g_lut_off;

  for (uint k0 = 0u; k0 < live_K; k0 += 64u) {
    if (live) {
      threadgroup bfloat4* d = reinterpret_cast<threadgroup bfloat4*>(sm_w + rw * W_LD + col32);
      const uint k_start = k0 + col32;
      if (k_start >= live_K) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) d[j] = bfloat4(0.0bf);
      } else {
        const uint ch0 = k_start >> 2;
        const uint4 q = *reinterpret_cast<device const uint4*>(wp_row + (k_start >> 1));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          const uint c_a = ch0 + j * 2u, c_b = c_a + 1u;
          const uint w = q[j];
          const half2 h04 = as_type<half2>(((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12));
          const half2 h15 = as_type<half2>(((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8));
          const uint w8 = w >> 8;
          const half2 h26 = as_type<half2>(((w8 & 0x00070007u) << 9) | ((w8 & 0x00080008u) << 12));
          const half2 h37 = as_type<half2>(((w8 & 0x00700070u) << 5) | ((w8 & 0x00800080u) << 8));
          const float sa = (c_a < cm.n_ch4) ? nc_e8m0_fp4(ws_row[glut[c_a]]) : 0.0f;
          const float sb = (c_b < cm.n_ch4) ? nc_e8m0_fp4(ws_row[glut[c_b]]) : 0.0f;
          d[j * 2u + 0u] = bfloat4(bfloat(float(h04.x) * sa), bfloat(float(h15.x) * sa),
                                   bfloat(float(h26.x) * sa), bfloat(float(h37.x) * sa));
          d[j * 2u + 1u] = bfloat4(bfloat(float(h04.y) * sb), bfloat(float(h15.y) * sb),
                                   bfloat(float(h26.y) * sb), bfloat(float(h37.y) * sb));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto ak0 = tx.slice(int(k0), 0); op.run(ak0, b0, tot);
    if (k0 + 64u < live_K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint cols_rem = min(64u, a.N - n0);
  if (rn == uint(TM) && cols_rem == 64u) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(
        Y + ulong(first) * a.N + n0, dextents<int32_t, 2>(int(a.N), TM));
    auto tot_bf = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, bfloat>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) tot_bf[i] = bfloat(tot[i]);
    tot_bf.store(ty);
  } else if (uint(TM) <= 64u && cols_rem == 64u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tot_bf = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, bfloat>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) tot_bf[i] = bfloat(tot[i]);
    tensor<threadgroup bfloat, extents<int32_t, 64, TM>, tensor_inline> t_sm(sm_w, extents<int32_t, 64, TM>());
    tot_bf.store(t_sm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r_init = tid >> 3, c_u4 = tid & 7u;
    device uint4* y4 = reinterpret_cast<device uint4*>(Y + ulong(first) * a.N + n0);
    threadgroup const uint4* s4 = reinterpret_cast<threadgroup const uint4*>(sm_w);
    const ulong y_st4 = ulong(a.N >> 3);
    for (uint r = r_init; r < rn; r += 16u) y4[ulong(r) * y_st4 + c_u4] = s4[r * 8u + c_u4];
  } else {
    device bfloat* Yo = Y + ulong(first) * a.N + n0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < rn && c < cols_rem) Yo[ulong(r) * a.N + c] = bfloat(tot[i]);
    }
  }
}

#define NC_XP_W1_NAX_COMP(TM) \
  template [[host_name("nc_xp_w1_nax" #TM "_comp")]] kernel void nc_xp_w1_nax_comp_impl<TM>( \
      device const bfloat*, device const uchar*, device const CompMeta*, device const uint4*, device bfloat*, constant XpArgs&, uint2, uint);
#define NC_XP_W2_NAX_COMP(TM) \
  template [[host_name("nc_xp_w2_nax" #TM "_comp")]] kernel void nc_xp_w2_nax_comp_impl<TM>( \
      device const bfloat*, device const uchar*, device const CompMeta*, device const uchar*, device const uint4*, device bfloat*, constant XpArgs&, uint2, uint);

NC_XP_W1_NAX_COMP(8) NC_XP_W1_NAX_COMP(16) NC_XP_W1_NAX_COMP(32) NC_XP_W1_NAX_COMP(48) NC_XP_W1_NAX_COMP(64) NC_XP_W1_NAX_COMP(96) NC_XP_W1_NAX_COMP(128)
NC_XP_W2_NAX_COMP(8) NC_XP_W2_NAX_COMP(16) NC_XP_W2_NAX_COMP(32) NC_XP_W2_NAX_COMP(48) NC_XP_W2_NAX_COMP(64) NC_XP_W2_NAX_COMP(96) NC_XP_W2_NAX_COMP(128)
#endif
