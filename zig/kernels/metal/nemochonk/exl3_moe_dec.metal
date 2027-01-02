// NemoChonk Metal 4 NAX dead-neuron-pruned EXL3 (4/3 mcg, 3.5/2.5 mul1) MoE decode & verify kernels.
#pragma METAL fp contract(off)
#include "exl3_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// Decode / verify MoE EXL3 W2 NAX matmul (SK=8) with identical K-split across m1..m32.
template <uint K2, uint SK, uint MAX_M>
inline void nc_xp_exl3_w2_dec_impl(
    const device half* X,
    const device NcExl3Expert* desc,
    const device uint* tids,
    const device NcExl3Bucket* buckets,
    const device uint* bucket_count,
    device float* sums,
    uint x_stride,
    uint out_stride,
    uint latent,
    uint num_experts,
    uint tg_x,
    uint tg_y,
    ushort sg,
    ushort lane,
    threadgroup float* part) {
  constexpr ulong PAIR_B = ulong(K2) * 32ul;
  constexpr bool BUCKETED = (MAX_M > 1u);
  uint expert = 0u, b_off = 0u, count = 1u;
  if constexpr (BUCKETED) {
    if (tg_y >= bucket_count[0]) return;
    const NcExl3Bucket b = buckets[tg_y];
    expert = b.expert; b_off = b.offset; count = b.count;
  } else {
    expert = tids[tg_y];
    if (expert >= num_experts) return;
    b_off = tg_y;
  }
  const device NcExl3Expert* d = desc + expert;
  const uint w0 = 32u * tg_x;
  const uint n_limit = latent;
  if (w0 >= n_limit) return;

  const uint k_tiles = d->padded_i >> 4;
  const uint kt0 = (k_tiles * uint(sg)) / SK;
  const uint kt1 = (k_tiles * (uint(sg) + 1u)) / SK;
  const uint steps = kt1 - kt0;
  const short2 home = tfp::frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u;
  uint s1 = (s0 + 1u) & 31u;
  uint s2 = 0u, rs = 0u;
  const uint sl = uint(lane) & 8u;
  if constexpr (K2 == 5u) nc_exl3_k2p5_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 6u) nc_exl3_k3_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 7u) nc_exl3_k3p5_idx(hx, hy, s0, s1, s2, rs);

  const device uchar* base_tr = d->w2_trellis;
  const ulong n_stride = d->w2_n_stride;
  const device uchar* r0 = base_tr + ulong(tg_x) * n_stride + ulong(kt0) * PAIR_B;

  constexpr bool HAS_HI = (MAX_M > 8u);
  constexpr bool HAS_32 = (MAX_M > 16u);
  const bool live0 = BUCKETED ? (hy < count) : (hy == 0u);
  const bool live1 = HAS_HI && ((hy + 8u) < count);
  const bool live2 = HAS_32 && ((hy + 16u) < count);
  const bool live3 = HAS_32 && ((hy + 24u) < count);
  const uint xr0 = b_off + (live0 ? hy : 0u);
  const uint xr1 = b_off + (live1 ? (hy + 8u) : 0u);
  const uint xr2 = b_off + (live2 ? (hy + 16u) : 0u);
  const uint xr3 = b_off + (live3 ? (hy + 24u) : 0u);
  const device half* x0 = X + ulong(xr0) * x_stride + hx + 16u * kt0;
  const device half* x1 = X + ulong(xr1) * x_stride + hx + 16u * kt0;
  const device half* x2 = X + ulong(xr2) * x_stride + hx + 16u * kt0;
  const device half* x3 = X + ulong(xr3) * x_stride + hx + 16u * kt0;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) { acc[e] = 0.0f; if constexpr (HAS_32) acc1[e] = 0.0f; }
  if constexpr (!HAS_HI) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }

  NcExl3Raw2 cur_raw;
  NcExl3Raw2K3 cur_raw3;
  if (steps > 0u) {
    if constexpr (K2 == 5u) nc_exl3_pref2_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else if constexpr (K2 == 6u) nc_exl3_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else if constexpr (K2 == 7u) nc_exl3_pref2_k3p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, cur_raw);
    r0 += PAIR_B;
  }
  for (uint step = 0u; step < steps; ++step) {
    NcExl3Raw2 nxt_raw;
    NcExl3Raw2K3 nxt_raw3;
    if (step + 1u < steps) {
      if constexpr (K2 == 5u) nc_exl3_pref2_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else if constexpr (K2 == 6u) nc_exl3_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else if constexpr (K2 == 7u) nc_exl3_pref2_k3p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, nxt_raw);
      r0 += PAIR_B;
    }
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    x0 += 16u;
    if constexpr (HAS_HI) {
      const half4 lx1 = live1 ? *(const device half4*)x1 : half4(half(0.0));
      x1 += 16u;
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    }
    if constexpr (K2 == 5u) nc_exl3_unpack2_k2p5(cur_raw3, rs, right);
    else if constexpr (K2 == 6u) nc_exl3_unpack2_k3(cur_raw3, rs, right);
    else if constexpr (K2 == 7u) nc_exl3_unpack2_k3p5(cur_raw3, rs, right);
    else nc_exl3_unpack2(cur_raw, sl, right);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    op.run(left, right, acc);
    if constexpr (HAS_32) {
      if (count > 16u) {
        const half4 lx2 = live2 ? *(const device half4*)x2 : half4(half(0.0));
        const half4 lx3 = live3 ? *(const device half4*)x3 : half4(half(0.0));
        x2 += 16u; x3 += 16u;
        left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
        left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
        op.run(left, right, acc1);
      }
    }
    if constexpr (K2 == 8u) cur_raw = nxt_raw;
    else cur_raw3 = nxt_raw3;
  }

  constexpr uint PM = HAS_32 ? 16u : MAX_M;
  if (live0) {
    const uint b = (uint(sg) * PM + hy) * 32u + hx;
    for (short e = 0; e < 4; ++e) {
      part[b + uint(e)] = acc[e];
      part[b + 16u + uint(e)] = acc[8 + e];
    }
  }
  if constexpr (HAS_HI) if (live1) {
    const uint b1 = (uint(sg) * PM + hy + 8u) * 32u + hx;
    for (short e = 0; e < 4; ++e) {
      part[b1 + uint(e)] = acc[4 + e];
      part[b1 + 16u + uint(e)] = acc[12 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if constexpr (BUCKETED) {
    const uint c_lo = min(count, 16u);
    for (uint r = uint(sg); r < c_lo; r += SK) {
      float v = part[r * 32u + lane];
      #pragma unroll
      for (uint o = 1u; o < SK; ++o) v += part[(o * PM + r) * 32u + lane];
      sums[ulong(b_off + r) * out_stride + w0 + lane] = v;
    }
    if constexpr (HAS_32) {
      if (count > 16u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live2) {
          const uint b2 = (uint(sg) * 16u + hy) * 32u + hx;
          for (short e = 0; e < 4; ++e) {
            part[b2 + uint(e)] = acc1[e];
            part[b2 + 16u + uint(e)] = acc1[8 + e];
          }
        }
        if (live3) {
          const uint b3 = (uint(sg) * 16u + hy + 8u) * 32u + hx;
          for (short e = 0; e < 4; ++e) {
            part[b3 + uint(e)] = acc1[4 + e];
            part[b3 + 16u + uint(e)] = acc1[12 + e];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c_hi = count - 16u;
        for (uint r = uint(sg); r < c_hi; r += SK) {
          float v = part[r * 32u + lane];
          #pragma unroll
          for (uint o = 1u; o < SK; ++o) v += part[(o * 16u + r) * 32u + lane];
          sums[ulong(b_off + 16u + r) * out_stride + w0 + lane] = v;
        }
      }
    }
  } else if (sg == 0u) {
    float v = part[lane];
    #pragma unroll
    for (uint o = 1u; o < SK; ++o) v += part[o * 32u + lane];
    sums[ulong(tg_y) * out_stride + w0 + lane] = v;
  }
}

// Fused 128-col MoE EXL3 W1 decode/verify (4 N-SGs x 2 K-splits) -> act_rot directly.
template <uint K2, uint MAX_M>
inline void nc_xp_exl3_w1_act_dec_impl(
    const device half* X,
    const device NcExl3Expert* desc,
    const device uint* tids,
    const device NcExl3Bucket* buckets,
    const device uint* bucket_count,
    device half* act_rot,
    constant NcExl3MoeArgs& a,
    uint tg_x,
    uint tg_y,
    ushort sg,
    ushort lane,
    threadgroup float* stage) {
  constexpr ulong PAIR_B = ulong(K2) * 32ul;
  constexpr bool BUCKETED = (MAX_M > 1u);
  uint expert = 0u, b_off = 0u, count = 1u;
  if constexpr (BUCKETED) {
    if (tg_y >= bucket_count[0]) return;
    const NcExl3Bucket b = buckets[tg_y];
    expert = b.expert; b_off = b.offset; count = b.count;
  } else {
    expert = tids[tg_y];
    if (expert >= a.experts) return;
    b_off = tg_y;
  }
  const device NcExl3Expert* d = desc + expert;
  const uint base128 = tg_x * 128u;
  if (base128 >= d->padded_i) return;

  const uint sg_k = uint(sg) >> 2;
  const uint sg_n = uint(sg) & 3u;
  const uint pair_n = tg_x * 4u + sg_n;
  const uint w0 = pair_n * 32u;
  const bool active_n = (w0 < d->padded_i);

  const uint k_tiles = a.latent >> 4;
  const uint kt0 = (k_tiles * sg_k) >> 1;
  const uint kt1 = (k_tiles * (sg_k + 1u)) >> 1;
  const uint steps = kt1 - kt0;
  const short2 home = tfp::frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u;
  uint s1 = (s0 + 1u) & 31u;
  uint s2 = 0u, rs = 0u;
  const uint sl = uint(lane) & 8u;
  if constexpr (K2 == 5u) nc_exl3_k2p5_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 6u) nc_exl3_k3_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 7u) nc_exl3_k3p5_idx(hx, hy, s0, s1, s2, rs);

  const device uchar* r0 = active_n
      ? (d->w1_trellis + ulong(pair_n) * d->w1_n_stride + ulong(kt0) * PAIR_B)
      : d->w1_trellis;

  constexpr bool HAS_HI = (MAX_M > 8u);
  constexpr bool HAS_32 = (MAX_M > 16u);
  const bool live0 = BUCKETED ? (hy < count) : (hy == 0u);
  const bool live1 = HAS_HI && ((hy + 8u) < count);
  const bool live2 = HAS_32 && ((hy + 16u) < count);
  const bool live3 = HAS_32 && ((hy + 24u) < count);
  const uint xr0 = (!BUCKETED) ? 0u : (b_off + (live0 ? hy : 0u));
  const uint xr1 = b_off + (live1 ? (hy + 8u) : 0u);
  const uint xr2 = b_off + (live2 ? (hy + 16u) : 0u);
  const uint xr3 = b_off + (live3 ? (hy + 24u) : 0u);
  const device half* x0 = X + ulong(xr0) * a.latent + hx + 16u * kt0;
  const device half* x1 = X + ulong(xr1) * a.latent + hx + 16u * kt0;
  const device half* x2 = X + ulong(xr2) * a.latent + hx + 16u * kt0;
  const device half* x3 = X + ulong(xr3) * a.latent + hx + 16u * kt0;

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
  TF_UNROLL
  for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; if constexpr (HAS_32) acc1[e] = 0.0f; }
  if constexpr (!HAS_HI) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }

  NcExl3Raw2 cur_raw;
  NcExl3Raw2K3 cur_raw3;
  if (steps > 0u && active_n) {
    if constexpr (K2 == 5u) nc_exl3_pref2_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else if constexpr (K2 == 6u) nc_exl3_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else if constexpr (K2 == 7u) nc_exl3_pref2_k3p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, cur_raw);
    r0 += PAIR_B;
  }
  for (uint step = 0u; step < steps; ++step) {
    NcExl3Raw2 nxt_raw;
    NcExl3Raw2K3 nxt_raw3;
    if (step + 1u < steps && active_n) {
      if constexpr (K2 == 5u) nc_exl3_pref2_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else if constexpr (K2 == 6u) nc_exl3_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else if constexpr (K2 == 7u) nc_exl3_pref2_k3p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, nxt_raw);
      r0 += PAIR_B;
    }
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    x0 += 16u;
    if constexpr (HAS_HI) {
      const half4 lx1 = live1 ? *(const device half4*)x1 : half4(half(0.0));
      x1 += 16u;
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    }
    if (active_n) {
      if constexpr (K2 == 5u) nc_exl3_unpack2_k2p5(cur_raw3, rs, right);
      else if constexpr (K2 == 6u) nc_exl3_unpack2_k3(cur_raw3, rs, right);
      else if constexpr (K2 == 7u) nc_exl3_unpack2_k3p5(cur_raw3, rs, right);
      else nc_exl3_unpack2(cur_raw, sl, right);
    }
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    if (active_n) op.run(left, right, acc0);
    if constexpr (HAS_32) {
      if (count > 16u) {
        const half4 lx2 = live2 ? *(const device half4*)x2 : half4(half(0.0));
        const half4 lx3 = live3 ? *(const device half4*)x3 : half4(half(0.0));
        x2 += 16u; x3 += 16u;
        left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
        left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
        if (active_n) op.run(left, right, acc1);
      }
    }
    if constexpr (K2 == 8u) cur_raw = nxt_raw;
    else cur_raw3 = nxt_raw3;
  }

  const uint active_i = d->active_i;
  const device half* w1_svh = d->w1_svh;
  const device half* w2_suh = d->w2_suh;

  if constexpr (!BUCKETED) {
    if (active_n && hy == 0u) {
      threadgroup float* sp = stage + sg_k * 128u + sg_n * 32u + hx;
      *(threadgroup float4*)sp = float4(acc0[0], acc0[1], acc0[2], acc0[3]);
      *(threadgroup float4*)(sp + 16u) = float4(acc0[8], acc0[9], acc0[10], acc0[11]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float v[4];
      for (uint j = 0u; j < 4u; ++j) {
        const uint c = uint(lane) + 32u * j;
        v[j] = stage[c] + stage[128u + c];
      }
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
      device half* ap = act_rot + ulong(b_off) * a.max_inter + base128 + uint(lane);
      for (uint j = 0u; j < 4u; ++j) ap[32u * j] = half(v[j] * 0.08838834764831845f);
    }
  } else {
    auto epilogue_8 = [&](uint r_off, const thread metal::remove_addrspace_t<decltype(acc0)>& cc, short lo_base, short hi_base) {
      if (active_n && (r_off + hy) < count) {
        threadgroup float* sp = stage + (sg_k * 8u + hy) * 128u + sg_n * 32u + hx;
        *(threadgroup float4*)sp = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);
        *(threadgroup float4*)(sp + 16u) = float4(cc[hi_base], cc[hi_base + 1], cc[hi_base + 2], cc[hi_base + 3]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint row_in_b = r_off + uint(sg);
      if (row_in_b < count) {
        float v[4];
        threadgroup const float* rp0 = stage + uint(sg) * 128u + uint(lane);
        threadgroup const float* rp1 = rp0 + 8u * 128u;
        v[0] = rp0[0] + rp1[0]; v[1] = rp0[32] + rp1[32];
        v[2] = rp0[64] + rp1[64]; v[3] = rp0[96] + rp1[96];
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
      threadgroup_barrier(mem_flags::mem_threadgroup);
    };
    epilogue_8(0u, acc0, 0, 8);
    if constexpr (HAS_HI) {
      if (count > 8u) epilogue_8(8u, acc0, 4, 12);
    }
    if constexpr (HAS_32) {
      if (count > 16u) epilogue_8(16u, acc1, 0, 8);
      if (count > 24u) epilogue_8(24u, acc1, 4, 12);
    }
  }
}

#define NC_XP_EXL3_W1_ACT_DEC(NAME, K2, MAX_M, NP)                                           \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device NcExl3Expert* desc [[buffer(1)]],                                         \
      const device uint* tids [[buffer(2)]],                                                 \
      const device NcExl3Bucket* buckets [[buffer(3)]],                                      \
      const device uint* bucket_count [[buffer(4)]],                                         \
      device half* act_rot [[buffer(5)]],                                                    \
      constant NcExl3MoeArgs& a [[buffer(6)]],                                               \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      ushort sg [[simdgroup_index_in_threadgroup]],                                          \
      ushort lane [[thread_index_in_simdgroup]]) {                                           \
    threadgroup float stage[NP];                                                             \
    nc_xp_exl3_w1_act_dec_impl<K2, MAX_M>(X, desc, tids, buckets, bucket_count, act_rot,     \
        a, tg.x, tg.y, sg, lane, stage);                                                     \
  }

NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_w1_act_m1, 8u, 1u, 256u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_w1_act_m8, 8u, 8u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_w1_act_m16, 8u, 16u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_w1_act_m32, 8u, 32u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3p5_w1_act_m1, 7u, 1u, 256u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3p5_w1_act_m8, 7u, 8u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3p5_w1_act_m16, 7u, 16u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3p5_w1_act_m32, 7u, 32u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3_w1_act_m1, 6u, 1u, 256u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3_w1_act_m8, 6u, 8u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3_w1_act_m16, 6u, 16u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3_w1_act_m32, 6u, 32u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k2p5_w1_act_m1, 5u, 1u, 256u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k2p5_w1_act_m8, 5u, 8u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k2p5_w1_act_m16, 5u, 16u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k2p5_w1_act_m32, 5u, 32u, 2048u)

#define NC_XP_EXL3_W2_DEC(NAME, K2, MAX_M, NP)                                               \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device NcExl3Expert* desc [[buffer(1)]],                                         \
      const device uint* tids [[buffer(2)]],                                                 \
      const device NcExl3Bucket* buckets [[buffer(3)]],                                      \
      const device uint* bucket_count [[buffer(4)]],                                         \
      device float* sums [[buffer(5)]],                                                      \
      constant NcExl3MoeArgs& a [[buffer(6)]],                                               \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      ushort sg [[simdgroup_index_in_threadgroup]],                                          \
      ushort lane [[thread_index_in_simdgroup]]) {                                           \
    threadgroup float part[NP];                                                              \
    nc_xp_exl3_w2_dec_impl<K2, 8u, MAX_M>(X, desc, tids, buckets, bucket_count, sums,        \
        a.max_inter, a.latent, a.latent, a.experts, tg.x, tg.y, sg, lane, part);             \
  }

NC_XP_EXL3_W2_DEC(nc_xp_exl3_w2_m1, 8u, 1u, 256u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_w2_m8, 8u, 8u, 2048u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_w2_m16, 8u, 16u, 4096u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_w2_m32, 8u, 32u, 4096u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3p5_w2_m1, 7u, 1u, 256u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3p5_w2_m8, 7u, 8u, 2048u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3p5_w2_m16, 7u, 16u, 4096u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3p5_w2_m32, 7u, 32u, 4096u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3_w2_m1, 6u, 1u, 256u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3_w2_m8, 6u, 8u, 2048u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3_w2_m16, 6u, 16u, 4096u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3_w2_m32, 6u, 32u, 4096u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k2p5_w2_m1, 5u, 1u, 256u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k2p5_w2_m8, 5u, 8u, 2048u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k2p5_w2_m16, 5u, 16u, 4096u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k2p5_w2_m32, 5u, 32u, 4096u)

#endif
