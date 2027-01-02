// NemoChonk Metal 4 NAX 6.0/4.0/3.0 bpw EXL3 dense rotations, decode/verify matmuls, and FP16 dequantizer.
#pragma METAL fp contract(off)
#include "exl3_common.h"

// 4-SG (128 thr) Rotate BF16 input [rows, k] with FP16 suh into FP16 rotated [rows, k].
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_rot_in(
    const device ushort* x [[buffer(0)]],
    const device half* suh [[buffer(1)]],
    device half* rotated [[buffer(2)]],
    constant NcExl3RotInArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.k) return;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = as_type<float>(uint(x[ulong(row) * a.x_stride + k]) << 16) * float(suh[k]);
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    rotated[ulong(row) * a.k + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

// 4-SG (128 thr) Output FWHT128 + svh scaling -> BF16 with arbitrary y_stride (supports 1-split or 4-split).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_rot_out(
    const device float* sums [[buffer(0)]],
    const device half* svh [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant NcExl3RotOutArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.n) return;
  const ulong stride = ulong(a.rows) * a.n;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const ulong off = ulong(row) * a.n + base + lane + 32u * j;
    float s = sums[off];
    if (a.splits == 4u) {
      s = s + sums[off + stride] + sums[off + 2u * stride] + sums[off + 3u * stride];
    }
    v[j] = s;
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    y[ulong(row) * a.y_stride + col] = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
  }
}

// 4-SG (128 thr) Fused W1 rot_out -> nc_clamped_relu2 -> W2 rot_in for Dense FFN & Shared Experts.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_rot_out_relu2_rot_in(
    const device float* sums [[buffer(0)]],
    const device half* svh_w1 [[buffer(1)]],
    const device half* suh_w2 [[buffer(2)]],
    device half* act_rot [[buffer(3)]],
    constant NcExl3Relu2RotArgs& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.n) return;
  const ulong stride = ulong(a.rows) * a.n;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const ulong off = ulong(row) * a.n + base + lane + 32u * j;
    float s = sums[off];
    if (a.splits == 4u) {
      s = s + sums[off + stride] + sums[off + 2u * stride] + sums[off + 3u * stride];
    }
    v[j] = s;
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const float x = float(bfloat((v[j] * 0.08838834764831845f) * float(svh_w1[col])));
    const float act = float(bfloat(nc_exl3_clamped_relu2(x, a.clamp_scale)));
    v[j] = act * float(suh_w2[col]);
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    act_rot[ulong(row) * a.n + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// Decode / verify EXL3 dense matmul on pair-repacked [N/32, K/16, PAIR_B] trellises with 1-step software prefetch.
template <uint K2, uint MAX_M, bool SK4>
inline void nc_exl3_small_impl(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    uint rows,
    uint n,
    uint K,
    ulong ns,
    uint tg_x,
    uint split_id,
    uint sg,
    uint lane,
    threadgroup float* part) {
  constexpr ulong PAIR_B = ulong(K2) * 32ul;
  const uint w0 = 32u * tg_x;
  if (w0 >= n) return;
  const uint k_tiles = K >> 4;
  const uint n_parts = SK4 ? 32u : 8u;
  const uint my_p = SK4 ? (split_id * 8u + sg) : sg;
  const uint kt0 = (k_tiles * my_p) / n_parts;
  const uint kt1 = (k_tiles * (my_p + 1u)) / n_parts;
  const uint steps = kt1 - kt0;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  uint s0 = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  uint s1 = (s0 + 1u) & 31u;
  uint s2 = 0u, s3 = 0u, rs = 0u;
  const uint sl = lane & 8u;
  if constexpr (K2 == 6u) nc_exl3_k3_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 12u) nc_exl3_k6_idx(hx, hy, s0, s1, s2, s3, rs);
  const device uchar* r0 = trellis + ulong(tg_x) * ns + ulong(kt0) * PAIR_B;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                             metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) {
    acc[e] = 0.0f;
    if constexpr (MAX_M > 16u) acc1[e] = 0.0f;
  }

  constexpr bool HAS_HI = (MAX_M > 8u);
  constexpr bool HAS_32 = (MAX_M > 16u);
  const bool live0 = hy < rows;
  const bool live1 = HAS_HI && ((hy + 8u) < rows);
  const bool live2 = HAS_32 && ((hy + 16u) < rows);
  const bool live3 = HAS_32 && ((hy + 24u) < rows);
  const ulong k8 = ulong(8u) * K;
  const device half* x0 = X + ulong(hy) * K + hx + 16u * kt0;
  if constexpr (!HAS_HI) {
    left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0);
  }

  NcExl3Raw2 cur_raw;
  NcExl3Raw2K3 cur_raw3;
  NcExl3Raw2K6 cur_raw6;
  if (steps > 0u) {
    if constexpr (K2 == 6u) nc_exl3_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else if constexpr (K2 == 12u) nc_exl3_pref2_k6(reinterpret_cast<const device uint*>(r0), s0, s1, s2, s3, cur_raw6);
    else nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, cur_raw);
    r0 += PAIR_B;
  }
  for (uint step = 0u; step < steps; ++step) {
    NcExl3Raw2 nxt_raw;
    NcExl3Raw2K3 nxt_raw3;
    NcExl3Raw2K6 nxt_raw6;
    if (step + 1u < steps) {
      if constexpr (K2 == 6u) nc_exl3_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else if constexpr (K2 == 12u) nc_exl3_pref2_k6(reinterpret_cast<const device uint*>(r0), s0, s1, s2, s3, nxt_raw6);
      else nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, nxt_raw);
      r0 += PAIR_B;
    }
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    if constexpr (HAS_HI) {
      const half4 lx1 = live1 ? *(const device half4*)(x0 + k8) : half4(half(0.0));
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    }
    if constexpr (K2 == 6u) nc_exl3_unpack2_k3(cur_raw3, rs, right);
    else if constexpr (K2 == 12u) nc_exl3_unpack2_k6(cur_raw6, rs, right);
    else nc_exl3_unpack2(cur_raw, sl, right);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    op.run(left, right, acc);
    if constexpr (HAS_32) {
      if (rows > 16u) {
        const half4 lx2 = live2 ? *(const device half4*)(x0 + 2ul * k8) : half4(half(0.0));
        const half4 lx3 = live3 ? *(const device half4*)(x0 + 3ul * k8) : half4(half(0.0));
        left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
        left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
        op.run(left, right, acc1);
      }
    }
    x0 += 16u;
    if constexpr (K2 == 6u) cur_raw3 = nxt_raw3;
    else if constexpr (K2 == 12u) cur_raw6 = nxt_raw6;
    else cur_raw = nxt_raw;
  }

  constexpr uint PM = HAS_HI ? 8u : MAX_M;
  if (live0) {
    const uint base = (sg * PM + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base + uint(e)] = acc[e];
      part[base + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rows) {
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * PM + sg) * 32u + lane];
    const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg) : ulong(sg);
    sums[dst_row * n + w0 + lane] = v;
  }
  if constexpr (HAS_HI) {
    if (rows > 8u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live1) {
        const uint base1 = (sg * 8u + hy) * 32u + hx;
        TF_UNROLL
        for (short e = 0; e < 4; ++e) {
          part[base1 + uint(e)] = acc[4 + e];
          part[base1 + 16u + uint(e)] = acc[12 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg + 8u < rows) {
        float v = part[sg * 32u + lane];
        TF_UNROLL
        for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
        const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg + 8u) : ulong(sg + 8u);
        sums[dst_row * n + w0 + lane] = v;
      }
    }
  }
  if constexpr (HAS_32) {
    if (rows > 16u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live2) {
        const uint base2 = (sg * 8u + hy) * 32u + hx;
        TF_UNROLL
        for (short e = 0; e < 4; ++e) {
          part[base2 + uint(e)] = acc1[e];
          part[base2 + 16u + uint(e)] = acc1[8 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg + 16u < rows) {
        float v = part[sg * 32u + lane];
        TF_UNROLL
        for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
        const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg + 16u) : ulong(sg + 16u);
        sums[dst_row * n + w0 + lane] = v;
      }
    }
    if (rows > 24u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live3) {
        const uint base3 = (sg * 8u + hy) * 32u + hx;
        TF_UNROLL
        for (short e = 0; e < 4; ++e) {
          part[base3 + uint(e)] = acc1[4 + e];
          part[base3 + 16u + uint(e)] = acc1[12 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg + 24u < rows) {
        float v = part[sg * 32u + lane];
        TF_UNROLL
        for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
        const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg + 24u) : ulong(sg + 24u);
        sums[dst_row * n + w0 + lane] = v;
      }
    }
  }
}

#define NC_EXL3_KERNEL(NAME, K2, MAX_M, NP)                                               \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                           \
      const device half* X [[buffer(0)]],                                                 \
      const device uchar* trellis [[buffer(1)]],                                          \
      device float* sums [[buffer(2)]],                                                   \
      constant NcExl3DenseArgs& a [[buffer(3)]],                                          \
      uint2 tg [[threadgroup_position_in_grid]],                                          \
      uint sg [[simdgroup_index_in_threadgroup]],                                         \
      uint lane [[thread_index_in_simdgroup]]) {                                          \
    threadgroup float part[NP];                                                           \
    nc_exl3_small_impl<K2, MAX_M, false>(X, trellis, sums, a.rows, a.n, a.k, a.ns,        \
                                         tg.x, 0u, sg, lane, part);                       \
  }

#define NC_EXL3_SK4_KERNEL(NAME, K2, MAX_M, NP)                                           \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                           \
      const device half* X [[buffer(0)]],                                                 \
      const device uchar* trellis [[buffer(1)]],                                          \
      device float* sums [[buffer(2)]],                                                   \
      constant NcExl3DenseArgs& a [[buffer(3)]],                                          \
      uint3 tg [[threadgroup_position_in_grid]],                                          \
      uint sg [[simdgroup_index_in_threadgroup]],                                         \
      uint lane [[thread_index_in_simdgroup]]) {                                          \
    threadgroup float part[NP];                                                           \
    nc_exl3_small_impl<K2, MAX_M, true>(X, trellis, sums, a.rows, a.n, a.k, a.ns,         \
                                        tg.x, tg.z, sg, lane, part);                      \
  }

NC_EXL3_KERNEL(nc_exl3_k6_m1, 12u, 1u, 256)
NC_EXL3_KERNEL(nc_exl3_k6_m2, 12u, 2u, 512)
NC_EXL3_KERNEL(nc_exl3_k6_m4, 12u, 4u, 1024)
NC_EXL3_KERNEL(nc_exl3_k6_m8, 12u, 8u, 2048)
NC_EXL3_KERNEL(nc_exl3_k6_m16, 12u, 16u, 2048)
NC_EXL3_KERNEL(nc_exl3_k6_m32, 12u, 32u, 2048)

NC_EXL3_SK4_KERNEL(nc_exl3_k6_sk4_m1, 12u, 1u, 256)
NC_EXL3_SK4_KERNEL(nc_exl3_k6_sk4_m2, 12u, 2u, 512)
NC_EXL3_SK4_KERNEL(nc_exl3_k6_sk4_m4, 12u, 4u, 1024)
NC_EXL3_SK4_KERNEL(nc_exl3_k6_sk4_m8, 12u, 8u, 2048)
NC_EXL3_SK4_KERNEL(nc_exl3_k6_sk4_m16, 12u, 16u, 2048)
NC_EXL3_SK4_KERNEL(nc_exl3_k6_sk4_m32, 12u, 32u, 2048)

NC_EXL3_KERNEL(nc_exl3_k4_m1, 8u, 1u, 256)
NC_EXL3_KERNEL(nc_exl3_k4_m2, 8u, 2u, 512)
NC_EXL3_KERNEL(nc_exl3_k4_m4, 8u, 4u, 1024)
NC_EXL3_KERNEL(nc_exl3_k4_m8, 8u, 8u, 2048)
NC_EXL3_KERNEL(nc_exl3_k4_m16, 8u, 16u, 2048)
NC_EXL3_KERNEL(nc_exl3_k4_m32, 8u, 32u, 2048)

NC_EXL3_SK4_KERNEL(nc_exl3_k4_sk4_m1, 8u, 1u, 256)
NC_EXL3_SK4_KERNEL(nc_exl3_k4_sk4_m2, 8u, 2u, 512)
NC_EXL3_SK4_KERNEL(nc_exl3_k4_sk4_m4, 8u, 4u, 1024)
NC_EXL3_SK4_KERNEL(nc_exl3_k4_sk4_m8, 8u, 8u, 2048)
NC_EXL3_SK4_KERNEL(nc_exl3_k4_sk4_m16, 8u, 16u, 2048)
NC_EXL3_SK4_KERNEL(nc_exl3_k4_sk4_m32, 8u, 32u, 2048)

NC_EXL3_KERNEL(nc_exl3_k3_m1, 6u, 1u, 256)
NC_EXL3_KERNEL(nc_exl3_k3_m2, 6u, 2u, 512)
NC_EXL3_KERNEL(nc_exl3_k3_m4, 6u, 4u, 1024)
NC_EXL3_KERNEL(nc_exl3_k3_m8, 6u, 8u, 2048)
NC_EXL3_KERNEL(nc_exl3_k3_m16, 6u, 16u, 2048)
NC_EXL3_KERNEL(nc_exl3_k3_m32, 6u, 32u, 2048)

NC_EXL3_SK4_KERNEL(nc_exl3_k3_sk4_m1, 6u, 1u, 256)
NC_EXL3_SK4_KERNEL(nc_exl3_k3_sk4_m2, 6u, 2u, 512)
NC_EXL3_SK4_KERNEL(nc_exl3_k3_sk4_m4, 6u, 4u, 1024)
NC_EXL3_SK4_KERNEL(nc_exl3_k3_sk4_m8, 6u, 8u, 2048)
NC_EXL3_SK4_KERNEL(nc_exl3_k3_sk4_m16, 6u, 16u, 2048)
NC_EXL3_SK4_KERNEL(nc_exl3_k3_sk4_m32, 6u, 32u, 2048)

// Dequantize pair-repacked 6.0/4.0/3.0 bpw mcg trellis [N/32, K/16, PAIR_B] -> FP16 W [N, K].
template <uint K2>
inline void nc_exl3_deq_f16_impl(
    const device uchar* trellis,
    device half* W,
    constant NcExl3DenseArgs& a,
    uint2 tg,
    uint sg,
    uint lane) {
  constexpr ulong PAIR_B = ulong(K2) * 32ul;
  const uint pair_n = tg.x;
  const uint w0 = 32u * pair_n;
  const uint kt = 4u * tg.y + sg;
  if (w0 >= a.n || kt * 16u >= a.k) return;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const device uchar* r0 = trellis + ulong(pair_n) * a.ns + ulong(kt) * PAIR_B;
  half w[16];
  if constexpr (K2 == 12u) {
    uint s0, s1, s2, s3, rs;
    nc_exl3_k6_idx(hx, hy, s0, s1, s2, s3, rs);
    NcExl3Raw2K6 raw;
    nc_exl3_pref2_k6(reinterpret_cast<const device uint*>(r0), s0, s1, s2, s3, raw);
    nc_exl3_unpack2_k6(raw, rs, w);
  } else if constexpr (K2 == 6u) {
    uint s0, s1, s2, rs;
    nc_exl3_k3_idx(hx, hy, s0, s1, s2, rs);
    NcExl3Raw2K3 raw;
    nc_exl3_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, raw);
    nc_exl3_unpack2_k3(raw, rs, w);
  } else {
    const uint s0 = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
    const uint s1 = (s0 + 1u) & 31u;
    const uint sl = lane & 8u;
    NcExl3Raw2 raw;
    nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, raw);
    nc_exl3_unpack2(raw, sl, w);
  }
  const uint k0 = kt * 16u + hx;
  *reinterpret_cast<device half4*>(W + ulong(w0 + hy) * a.k + k0) = half4(w[0], w[1], w[2], w[3]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 8u + hy) * a.k + k0) = half4(w[4], w[5], w[6], w[7]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 16u + hy) * a.k + k0) = half4(w[8], w[9], w[10], w[11]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 24u + hy) * a.k + k0) = half4(w[12], w[13], w[14], w[15]);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_k6_deq_f16(
    const device uchar* trellis [[buffer(0)]],
    device half* W [[buffer(1)]],
    constant NcExl3DenseArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nc_exl3_deq_f16_impl<12u>(trellis, W, a, tg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_k4_deq_f16(
    const device uchar* trellis [[buffer(0)]],
    device half* W [[buffer(1)]],
    constant NcExl3DenseArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nc_exl3_deq_f16_impl<8u>(trellis, W, a, tg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_k3_deq_f16(
    const device uchar* trellis [[buffer(0)]],
    device half* W [[buffer(1)]],
    constant NcExl3DenseArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nc_exl3_deq_f16_impl<6u>(trellis, W, a, tg, sg, lane);
}

#endif
