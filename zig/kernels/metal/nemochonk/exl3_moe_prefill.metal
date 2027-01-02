// NemoChonk Metal 4 NAX 8-SG M=128xN=128 double-buffered grouped MoE EXL3 prefill kernels (W1 & W2).
#pragma METAL fp contract(off)
#include "exl3_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// 8-SG (2x4 SG) double-buffered M=128xN=128 grouped MoE EXL3 W1 prefill with fused act_rot_in epilogue.
template <uint K2>
inline void nc_xp_exl3_w1_p128_act_impl(
    const device half* X,
    const device NcExl3Expert* desc,
    const device NcExl3Bucket* buckets,
    const device uint* bucket_count,
    device half* act_rot,
    constant NcExl3MoeArgs& a,
    uint2 tg,
    ushort sg,
    ushort lane,
    uint tid,
    threadgroup half* Xs,
    threadgroup half4* wt) {
  constexpr ulong TILE_B = ulong(K2) * 16ul;
  constexpr ulong PAIR_B = ulong(K2) * 32ul;
  constexpr uint XLD = 16u;

  if (tg.y >= bucket_count[0]) return;
  const NcExl3Bucket b = buckets[tg.y];
  const device NcExl3Expert* d = desc + b.expert;
  const uint n_limit = d->padded_i;
  const uint base128 = tg.x * 128u;
  if (base128 >= n_limit) return;

  const uint sg_m = uint(sg) >> 2;
  const uint sg_n = uint(sg) & 3u;
  const uint pair_n = tg.x * 4u + sg_n;
  const uint w0 = pair_n * 32u;
  const bool active_n = (w0 < n_limit);

  const uint b_off = b.offset, count = b.count;
  const uint nblk = a.latent >> 4;
  const device uchar* base_tr = d->w1_trellis;
  const ulong n_stride = d->w1_n_stride;

  const short2 home = tfp::frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u;
  uint s1 = (s0 + 1u) & 31u;
  uint s2 = 0u, rs = 0u;
  const uint sl = uint(lane) & 8u;
  if constexpr (K2 == 5u) nc_exl3_k2p5_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 6u) nc_exl3_k3_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 7u) nc_exl3_k3p5_idx(hx, hy, s0, s1, s2, rs);

  const uint load_r = tid >> 1;
  const uint load_c = (tid & 1u) << 3;
  const bool load_ok = load_r < count;
  const device half* x_src = X + ulong(b_off + (load_ok ? load_r : 0u)) * a.latent + load_c;

  const device uchar* r0 = active_n
      ? (base_tr + ulong(pair_n) * n_stride + ulong(sg_m) * TILE_B)
      : base_tr;
  const uint wb_dec = sg_n * 128u + sg_m * 64u + uint(lane);
  const uint wb_rd = sg_n * 128u + uint(lane);

  const uint m_base = sg_m * 64u;
  const uint rem_rows = (m_base < count) ? (count - m_base) : 0u;
  const bool has_m0 = rem_rows > 0u;
  const bool has_m1 = rem_rows > 16u;
  const bool has_m2 = rem_rows > 32u;
  const bool has_m3 = rem_rows > 48u;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc2 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc3 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  float tot0[16], tot1[16], tot2[16], tot3[16];
  TF_UNROLL
  for (short e = 0; e < 16; ++e) {
    acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f;
    tot0[e] = 0.0f; tot1[e] = 0.0f; tot2[e] = 0.0f; tot3[e] = 0.0f;
  }
  const uint half_blk = nblk >> 1;
  const half4 z = half4(half(0.0));

  auto load_x = [&](threadgroup half* Xb, uint step) {
    const uint k0 = step << 4;
    *(threadgroup half4*)(Xb + load_r * XLD + load_c) = load_ok ? *(const device half4*)(x_src + k0) : z;
    *(threadgroup half4*)(Xb + load_r * XLD + load_c + 4u) = load_ok ? *(const device half4*)(x_src + k0 + 4u) : z;
  };
  auto run_m = [&](threadgroup const half* Xb, uint mb, thread metal::remove_addrspace_t<decltype(acc0)>& cc) {
    const half4 lx0 = *(const threadgroup half4*)(Xb + (mb + hy) * XLD + hx);
    const half4 lx1 = *(const threadgroup half4*)(Xb + (mb + hy + 8u) * XLD + hx);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    op.run(left, right, cc);
  };

  if (nblk > 0u) {
    load_x(Xs, 0u);
    if (active_n) {
      half w[8];
      if constexpr (K2 != 8u) {
        NcExl3Raw1K3 raw;
        nc_exl3_pref1_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, raw);
        r0 += PAIR_B;
        if constexpr (K2 == 5u) nc_exl3_unpack1_k2p5(raw, rs, w);
        else if constexpr (K2 == 6u) nc_exl3_unpack1_k3(raw, rs, w);
        else nc_exl3_unpack1_k3p5(raw, rs, w);
      } else {
        NcExl3Raw1 raw;
        nc_exl3_pref1(reinterpret_cast<const device uint*>(r0), s0, s1, raw);
        r0 += PAIR_B;
        nc_exl3_unpack1(raw, sl, w);
      }
      wt[wb_dec] = half4(w[0], w[1], w[2], w[3]);
      wt[wb_dec + 32u] = half4(w[4], w[5], w[6], w[7]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < nblk; ++step) {
    const uint cur = step & 1u, nxt = cur ^ 1u;
    const bool has_next = (step + 1u) < nblk;
    NcExl3Raw1 raw_n;
    NcExl3Raw1K3 raw_n3;
    if (has_next) {
      load_x(Xs + nxt * (128u * XLD), step + 1u);
      if (active_n) {
        if constexpr (K2 != 8u) nc_exl3_pref1_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, raw_n3);
        else nc_exl3_pref1(reinterpret_cast<const device uint*>(r0), s0, s1, raw_n);
        r0 += PAIR_B;
      }
    }
    threadgroup const half* Xcur = Xs + cur * (128u * XLD);
    threadgroup const half4* wtc = wt + cur * 512u;
    if (active_n && has_m0) {
      const half4 v0 = wtc[wb_rd], v1 = wtc[wb_rd + 32u], v2 = wtc[wb_rd + 64u], v3 = wtc[wb_rd + 96u];
      right[0] = v0[0]; right[1] = v0[1]; right[2] = v0[2]; right[3] = v0[3];
      right[4] = v1[0]; right[5] = v1[1]; right[6] = v1[2]; right[7] = v1[3];
      right[8] = v2[0]; right[9] = v2[1]; right[10] = v2[2]; right[11] = v2[3];
      right[12] = v3[0]; right[13] = v3[1]; right[14] = v3[2]; right[15] = v3[3];
      run_m(Xcur, m_base + 0u, acc0);
      if (has_m1) run_m(Xcur, m_base + 16u, acc1);
    }
    if (has_next && active_n) {
      half wn[8];
      if constexpr (K2 == 5u) nc_exl3_unpack1_k2p5(raw_n3, rs, wn);
      else if constexpr (K2 == 6u) nc_exl3_unpack1_k3(raw_n3, rs, wn);
      else if constexpr (K2 == 7u) nc_exl3_unpack1_k3p5(raw_n3, rs, wn);
      else nc_exl3_unpack1(raw_n, sl, wn);
      wt[nxt * 512u + wb_dec] = half4(wn[0], wn[1], wn[2], wn[3]);
      wt[nxt * 512u + wb_dec + 32u] = half4(wn[4], wn[5], wn[6], wn[7]);
    }
    if (active_n) {
      if (has_m2) run_m(Xcur, m_base + 32u, acc2);
      if (has_m3) run_m(Xcur, m_base + 48u, acc3);
      if (step + 1u == half_blk) {
        TF_UNROLL
        for (short e = 0; e < 16; ++e) {
          tot0[e] = acc0[e]; tot1[e] = acc1[e]; tot2[e] = acc2[e]; tot3[e] = acc3[e];
          acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f;
        }
      }
    }
    if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (active_n) {
    if (half_blk > 0u) {
      TF_UNROLL
      for (short e = 0; e < 16; ++e) {
        tot0[e] += acc0[e]; tot1[e] += acc1[e]; tot2[e] += acc2[e]; tot3[e] += acc3[e];
      }
    } else {
      TF_UNROLL
      for (short e = 0; e < 16; ++e) {
        tot0[e] = acc0[e]; tot1[e] = acc1[e]; tot2[e] = acc2[e]; tot3[e] = acc3[e];
      }
    }
  }

  // Fused W1 rot_out -> mask(active_i) -> clamped_relu2 -> W2 rot_in -> act_rot (reuses Xs 8KB as 16x128 float).
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* stage = reinterpret_cast<threadgroup float*>(Xs);
  const uint active_i = d->active_i;
  const device half* w1_svh = d->w1_svh;
  const device half* w2_suh = d->w2_suh;
  auto epilogue_16 = [&](uint r_off, const thread float (&cc)[16], short lo_base, short hi_base) {
    if (active_n && (m_base + r_off + hy) < count) {
      threadgroup float* sp = stage + (sg_m * 8u + hy) * 128u + sg_n * 32u + hx;
      *(threadgroup float4*)sp = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);
      *(threadgroup float4*)(sp + 16u) = float4(cc[hi_base], cc[hi_base + 1], cc[hi_base + 2], cc[hi_base + 3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
      const uint row_in_b = half_i * 64u + r_off + uint(sg);
      if (row_in_b < count) {
        const uint s_idx = half_i * 8u + uint(sg);
        float v[4];
        threadgroup const float* rp = stage + s_idx * 128u + uint(lane);
        v[0] = rp[0]; v[1] = rp[32]; v[2] = rp[64]; v[3] = rp[96];
        nc_exl3_fwht128(v, uint(lane));
        for (uint j = 0u; j < 4u; ++j) {
          const uint col = base128 + uint(lane) + 32u * j;
          float act = 0.0f;
          if (col < active_i) {
            const float xv = float(bfloat((v[j] * 0.08838834764831845f) * float(w1_svh[col])));
            act = float(bfloat(nc_exl3_clamped_relu2(xv, a.clamp_scale)));
          }
          v[j] = act * float(w2_suh[col]);
        }
        nc_exl3_fwht128(v, uint(lane));
        device half* ap = act_rot + ulong(b_off + row_in_b) * a.max_inter + base128 + uint(lane);
        for (uint j = 0u; j < 4u; ++j) ap[32u * j] = half(v[j] * 0.08838834764831845f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };

  epilogue_16(0u, tot0, 0, 8);
  if (count > 8u) epilogue_16(8u, tot0, 4, 12);
  if (count > 16u) epilogue_16(16u, tot1, 0, 8);
  if (count > 24u) epilogue_16(24u, tot1, 4, 12);
  if (count > 32u) epilogue_16(32u, tot2, 0, 8);
  if (count > 40u) epilogue_16(40u, tot2, 4, 12);
  if (count > 48u) epilogue_16(48u, tot3, 0, 8);
  if (count > 56u) epilogue_16(56u, tot3, 4, 12);
}

#define NC_XP_EXL3_W1_P128_ACT(NAME, K2)                                                     \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device NcExl3Expert* desc [[buffer(1)]],                                         \
      const device NcExl3Bucket* buckets [[buffer(2)]],                                      \
      const device uint* bucket_count [[buffer(3)]],                                         \
      device half* act_rot [[buffer(4)]],                                                    \
      constant NcExl3MoeArgs& a [[buffer(5)]],                                               \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      ushort sg [[simdgroup_index_in_threadgroup]],                                          \
      ushort lane [[thread_index_in_simdgroup]],                                             \
      uint tid [[thread_index_in_threadgroup]]) {                                            \
    threadgroup half Xs[2u * 128u * 16u];                                                    \
    threadgroup half4 wt[2u * 4u * 128u];                                                    \
    nc_xp_exl3_w1_p128_act_impl<K2>(X, desc, buckets, bucket_count, act_rot, a, tg, sg,      \
                                    lane, tid, Xs, wt);                                      \
  }

NC_XP_EXL3_W1_P128_ACT(nc_xp_exl3_w1_p128_act, 8u)
NC_XP_EXL3_W1_P128_ACT(nc_xp_exl3_k3p5_w1_p128_act, 7u)
NC_XP_EXL3_W1_P128_ACT(nc_xp_exl3_k3_w1_p128_act, 6u)
NC_XP_EXL3_W1_P128_ACT(nc_xp_exl3_k2p5_w1_p128_act, 5u)

// 8-SG (2x4 SG) double-buffered M=128xN=128 grouped MoE EXL3 W2 prefill with fused FWHT128 * w2_svh -> bfloat.
template <uint K2>
inline void nc_xp_exl3_w2_p128_out_impl(
    const device half* X,
    const device NcExl3Expert* desc,
    const device NcExl3Bucket* buckets,
    const device uint* bucket_count,
    device bfloat* xp_out,
    constant NcExl3MoeArgs& a,
    uint2 tg,
    ushort sg,
    ushort lane,
    uint tid,
    threadgroup half* Xs,
    threadgroup half4* wt) {
  constexpr ulong TILE_B = ulong(K2) * 16ul;
  constexpr ulong PAIR_B = ulong(K2) * 32ul;
  constexpr uint XLD = 16u;

  if (tg.y >= bucket_count[0]) return;
  const NcExl3Bucket b = buckets[tg.y];
  const device NcExl3Expert* d = desc + b.expert;
  const uint base128 = tg.x * 128u;
  if (base128 >= a.latent) return;

  const uint sg_m = uint(sg) >> 2;
  const uint sg_n = uint(sg) & 3u;
  const uint pair_n = tg.x * 4u + sg_n;
  const uint w0 = pair_n * 32u;
  const bool active_n = (w0 < a.latent);

  const uint b_off = b.offset, count = b.count;
  const uint nblk = d->padded_i >> 4;
  const device uchar* base_tr = d->w2_trellis;
  const ulong n_stride = d->w2_n_stride;
  const device half* w2_svh = d->w2_svh;

  const short2 home = tfp::frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u;
  uint s1 = (s0 + 1u) & 31u;
  uint s2 = 0u, rs = 0u;
  const uint sl = uint(lane) & 8u;
  if constexpr (K2 == 5u) nc_exl3_k2p5_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 6u) nc_exl3_k3_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 7u) nc_exl3_k3p5_idx(hx, hy, s0, s1, s2, rs);

  const uint load_r = tid >> 1;
  const uint load_c = (tid & 1u) << 3;
  const bool load_ok = load_r < count;
  const device half* x_src = X + ulong(b_off + (load_ok ? load_r : 0u)) * a.max_inter + load_c;

  const device uchar* r0 = active_n
      ? (base_tr + ulong(pair_n) * n_stride + ulong(sg_m) * TILE_B)
      : base_tr;
  const uint wb_dec = sg_n * 128u + sg_m * 64u + uint(lane);
  const uint wb_rd = sg_n * 128u + uint(lane);

  const uint m_base = sg_m * 64u;
  const uint rem_rows = (m_base < count) ? (count - m_base) : 0u;
  const bool has_m0 = rem_rows > 0u;
  const bool has_m1 = rem_rows > 16u;
  const bool has_m2 = rem_rows > 32u;
  const bool has_m3 = rem_rows > 48u;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc2 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc3 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  float tot0[16], tot1[16], tot2[16], tot3[16];
  TF_UNROLL
  for (short e = 0; e < 16; ++e) {
    acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f;
    tot0[e] = 0.0f; tot1[e] = 0.0f; tot2[e] = 0.0f; tot3[e] = 0.0f;
  }
  uint split_idx = 0u;
  uint next_cut = nblk >> 3;
  const half4 z = half4(half(0.0));

  auto load_x = [&](threadgroup half* Xb, uint step) {
    const uint k0 = step << 4;
    *(threadgroup half4*)(Xb + load_r * XLD + load_c) = load_ok ? *(const device half4*)(x_src + k0) : z;
    *(threadgroup half4*)(Xb + load_r * XLD + load_c + 4u) = load_ok ? *(const device half4*)(x_src + k0 + 4u) : z;
  };
  auto run_m = [&](threadgroup const half* Xb, uint mb, thread metal::remove_addrspace_t<decltype(acc0)>& cc) {
    const half4 lx0 = *(const threadgroup half4*)(Xb + (mb + hy) * XLD + hx);
    const half4 lx1 = *(const threadgroup half4*)(Xb + (mb + hy + 8u) * XLD + hx);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    op.run(left, right, cc);
  };

  if (nblk > 0u) {
    load_x(Xs, 0u);
    if (active_n) {
      half w[8];
      if constexpr (K2 != 8u) {
        NcExl3Raw1K3 raw;
        nc_exl3_pref1_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, raw);
        r0 += PAIR_B;
        if constexpr (K2 == 5u) nc_exl3_unpack1_k2p5(raw, rs, w);
        else if constexpr (K2 == 6u) nc_exl3_unpack1_k3(raw, rs, w);
        else nc_exl3_unpack1_k3p5(raw, rs, w);
      } else {
        NcExl3Raw1 raw;
        nc_exl3_pref1(reinterpret_cast<const device uint*>(r0), s0, s1, raw);
        r0 += PAIR_B;
        nc_exl3_unpack1(raw, sl, w);
      }
      wt[wb_dec] = half4(w[0], w[1], w[2], w[3]);
      wt[wb_dec + 32u] = half4(w[4], w[5], w[6], w[7]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < nblk; ++step) {
    const uint cur = step & 1u, nxt = cur ^ 1u;
    const bool has_next = (step + 1u) < nblk;
    NcExl3Raw1 raw_n;
    NcExl3Raw1K3 raw_n3;
    if (has_next) {
      load_x(Xs + nxt * (128u * XLD), step + 1u);
      if (active_n) {
        if constexpr (K2 != 8u) nc_exl3_pref1_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, raw_n3);
        else nc_exl3_pref1(reinterpret_cast<const device uint*>(r0), s0, s1, raw_n);
        r0 += PAIR_B;
      }
    }
    threadgroup const half* Xcur = Xs + cur * (128u * XLD);
    threadgroup const half4* wtc = wt + cur * 512u;
    if (active_n && has_m0) {
      const half4 v0 = wtc[wb_rd], v1 = wtc[wb_rd + 32u], v2 = wtc[wb_rd + 64u], v3 = wtc[wb_rd + 96u];
      right[0] = v0[0]; right[1] = v0[1]; right[2] = v0[2]; right[3] = v0[3];
      right[4] = v1[0]; right[5] = v1[1]; right[6] = v1[2]; right[7] = v1[3];
      right[8] = v2[0]; right[9] = v2[1]; right[10] = v2[2]; right[11] = v2[3];
      right[12] = v3[0]; right[13] = v3[1]; right[14] = v3[2]; right[15] = v3[3];
      run_m(Xcur, m_base + 0u, acc0);
      if (has_m1) run_m(Xcur, m_base + 16u, acc1);
    }
    if (has_next && active_n) {
      half wn[8];
      if constexpr (K2 == 5u) nc_exl3_unpack1_k2p5(raw_n3, rs, wn);
      else if constexpr (K2 == 6u) nc_exl3_unpack1_k3(raw_n3, rs, wn);
      else if constexpr (K2 == 7u) nc_exl3_unpack1_k3p5(raw_n3, rs, wn);
      else nc_exl3_unpack1(raw_n, sl, wn);
      wt[nxt * 512u + wb_dec] = half4(wn[0], wn[1], wn[2], wn[3]);
      wt[nxt * 512u + wb_dec + 32u] = half4(wn[4], wn[5], wn[6], wn[7]);
    }
    if (active_n) {
      if (has_m2) run_m(Xcur, m_base + 32u, acc2);
      if (has_m3) run_m(Xcur, m_base + 48u, acc3);
      if (step + 1u == next_cut) {
        if (split_idx == 0u) {
          TF_UNROLL
          for (short e = 0; e < 16; ++e) {
            tot0[e] = acc0[e]; tot1[e] = acc1[e]; tot2[e] = acc2[e]; tot3[e] = acc3[e];
          }
        } else {
          TF_UNROLL
          for (short e = 0; e < 16; ++e) {
            tot0[e] += acc0[e]; tot1[e] += acc1[e]; tot2[e] += acc2[e]; tot3[e] += acc3[e];
          }
        }
        TF_UNROLL
        for (short e = 0; e < 16; ++e) {
          acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f;
        }
        ++split_idx;
        next_cut = (nblk * (split_idx + 1u)) >> 3;
      }
    }
    if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Fused FWHT128 * w2_svh -> bfloat xp_out reusing Xs (8192B == 16 rows x 128 floats).
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* stage = reinterpret_cast<threadgroup float*>(Xs);
  auto epilogue_16 = [&](uint r_off, const thread float (&cc)[16], short lo_base, short hi_base) {
    if (active_n && (m_base + r_off + hy) < count) {
      threadgroup float* sp = stage + (sg_m * 8u + hy) * 128u + sg_n * 32u + hx;
      *(threadgroup float4*)sp = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);
      *(threadgroup float4*)(sp + 16u) = float4(cc[hi_base], cc[hi_base + 1], cc[hi_base + 2], cc[hi_base + 3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
      const uint row_in_b = half_i * 64u + r_off + uint(sg);
      if (row_in_b < count) {
        const uint s_idx = half_i * 8u + uint(sg);
        float v[4];
        threadgroup const float* rp = stage + s_idx * 128u + uint(lane);
        v[0] = rp[0]; v[1] = rp[32]; v[2] = rp[64]; v[3] = rp[96];
        nc_exl3_fwht128(v, uint(lane));
        device bfloat* op_out = xp_out + ulong(b_off + row_in_b) * a.latent + base128 + uint(lane);
        for (uint j = 0u; j < 4u; ++j) {
          const uint col = base128 + uint(lane) + 32u * j;
          op_out[32u * j] = bfloat((v[j] * 0.08838834764831845f) * float(w2_svh[col]));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };

  epilogue_16(0u, tot0, 0, 8);
  if (count > 8u) epilogue_16(8u, tot0, 4, 12);
  if (count > 16u) epilogue_16(16u, tot1, 0, 8);
  if (count > 24u) epilogue_16(24u, tot1, 4, 12);
  if (count > 32u) epilogue_16(32u, tot2, 0, 8);
  if (count > 40u) epilogue_16(40u, tot2, 4, 12);
  if (count > 48u) epilogue_16(48u, tot3, 0, 8);
  if (count > 56u) epilogue_16(56u, tot3, 4, 12);
}

#define NC_XP_EXL3_W2_P128_OUT(NAME, K2)                                                     \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device NcExl3Expert* desc [[buffer(1)]],                                         \
      const device NcExl3Bucket* buckets [[buffer(2)]],                                      \
      const device uint* bucket_count [[buffer(3)]],                                         \
      device bfloat* xp_out [[buffer(4)]],                                                   \
      constant NcExl3MoeArgs& a [[buffer(5)]],                                               \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      ushort sg [[simdgroup_index_in_threadgroup]],                                          \
      ushort lane [[thread_index_in_simdgroup]],                                             \
      uint tid [[thread_index_in_threadgroup]]) {                                            \
    threadgroup half Xs[2u * 128u * 16u];                                                    \
    threadgroup half4 wt[2u * 4u * 128u];                                                    \
    nc_xp_exl3_w2_p128_out_impl<K2>(X, desc, buckets, bucket_count, xp_out, a, tg, sg,       \
                                    lane, tid, Xs, wt);                                      \
  }

NC_XP_EXL3_W2_P128_OUT(nc_xp_exl3_w2_p128_out, 8u)
NC_XP_EXL3_W2_P128_OUT(nc_xp_exl3_k3p5_w2_p128_out, 7u)
NC_XP_EXL3_W2_P128_OUT(nc_xp_exl3_k3_w2_p128_out, 6u)
NC_XP_EXL3_W2_P128_OUT(nc_xp_exl3_k2p5_w2_p128_out, 5u)

#endif
