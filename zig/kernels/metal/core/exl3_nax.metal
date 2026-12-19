// Dense Metal 4 NAX K-contiguous EXL3 projection kernels (2.0..8.0 bpw, mul1 & mcg) + one-shot GPU K-repack.
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct TfExl3RepackArgs {
  uint k_tiles, n_pairs, tile_u16;
  uint pad0;
  ulong tile_k_stride, tile_n_stride;
};

// Repacks disk N-major trellis [K/16, N/16, tile_bytes] into K-contiguous pair layout [N/32, K/16, 2, tile_bytes].
[[kernel, max_total_threads_per_threadgroup(32)]]
void tf_exl3_repack_k(const device uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]],
                      constant TfExl3RepackArgs& a [[buffer(2)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint kt = tg.x, np = tg.y;
  if (kt >= a.k_tiles || np >= a.n_pairs) return;
  const ulong tile_b = ulong(a.tile_u16) * 2ul;
  const device ushort* s0 = reinterpret_cast<const device ushort*>(
      src + ulong(kt) * a.tile_k_stride + ulong(2u * np) * a.tile_n_stride);
  const device ushort* s1 = reinterpret_cast<const device ushort*>(
      src + ulong(kt) * a.tile_k_stride + ulong(2u * np + 1u) * a.tile_n_stride);
  const ulong dst_off = (ulong(np) * ulong(a.k_tiles) + ulong(kt)) * (2ul * tile_b);
  device ushort* d0 = reinterpret_cast<device ushort*>(dst + dst_off);
  device ushort* d1 = reinterpret_cast<device ushort*>(dst + dst_off + tile_b);
  for (uint i = lane; i < a.tile_u16; i += 32u) {
    d0[i] = s0[i];
    d1[i] = s1[i];
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
struct TfExl3NaxArgs { uint rows, k, n, pad0; };

inline short2 tf_exl3_nax_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline half tf_exl3_nax_mcg_half(ushort s) {
  const uint x = ((uint(s) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
}

// 0-ULP exact paired mul1 codebook via ushort2 byte-sum and packed FP16 exponent bit-OR (0x64006400).
inline half2 tf_exl3_nax_mul1_h2(ushort s0, ushort s1) {
  const uint x0 = uint(s0) * 0x83DCD12Du, x1 = uint(s1) * 0x83DCD12Du;
  const ushort2 t0 = as_type<ushort2>((x0 & 0x00FF00FFu) + ((x0 >> 8u) & 0x00FF00FFu));
  const ushort2 t1 = as_type<ushort2>((x1 & 0x00FF00FFu) + ((x1 >> 8u) & 0x00FF00FFu));
  const uint h = as_type<uint>(ushort2(t0.x + t0.y, t1.x + t1.y)) | 0x64006400u;
  return fma(as_type<half2>(h), half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
}

template <uint B>
inline ushort tf_exl3_nax_ext16(uint w0, uint w1, uint w2, uint w3) {
  constexpr uint wi = B >> 5, bo = B & 31u;
  const uint hi = (wi == 0u) ? w0 : (wi == 1u ? w1 : (wi == 2u ? w2 : w3));
  const uint lo = (wi == 0u) ? w1 : (wi == 1u ? w2 : w3);
  if constexpr (bo <= 16u) return ushort(hi >> (16u - bo));
  else return ushort(uint(as_type<ulong>(uint2(lo, hi)) >> (48u - bo)));
}

template <uint HALVES, bool IS_MCG, typename R>
inline void tf_exl3_nax_decode(const threadgroup uint* st, uint w32, uint s0, uint s1, uint s2, uint s3, uint s4,
                               uint rs, thread R& right) {
  const uint a0 = st[s0], a1 = st[s1], a2 = st[s2];
  const uint b0 = st[w32 + s0], b1 = st[w32 + s1], b2 = st[w32 + s2];
  const uint w0a = uint(as_type<ulong>(uint2(a1, a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(a2, a1)) >> rs);
  const uint w0b = uint(as_type<ulong>(uint2(b1, b0)) >> rs);
  const uint w1b = uint(as_type<ulong>(uint2(b2, b1)) >> rs);
  uint w2a = 0u, w2b = 0u, w3a = 0u, w3b = 0u;
  if constexpr (HALVES >= 8u) {
    const uint a3 = st[s3], b3 = st[w32 + s3];
    w2a = uint(as_type<ulong>(uint2(a3, a2)) >> rs);
    w2b = uint(as_type<ulong>(uint2(b3, b2)) >> rs);
    if constexpr (HALVES > 12u) {
      const uint a4 = st[s4], b4 = st[w32 + s4];
      w3a = uint(as_type<ulong>(uint2(a4, a3)) >> rs);
      w3b = uint(as_type<ulong>(uint2(b4, b3)) >> rs);
    }
  }
  constexpr uint H = HALVES, O1 = (H + 1u) >> 1;
  auto pair = [&](ushort sa, ushort sb) -> half2 {
    if constexpr (IS_MCG) return half2(tf_exl3_nax_mcg_half(sa), tf_exl3_nax_mcg_half(sb));
    else return tf_exl3_nax_mul1_h2(sa, sb);
  };
  half2 p;
  p = pair(tf_exl3_nax_ext16<0u>(w0a, w1a, w2a, w3a), tf_exl3_nax_ext16<O1>(w0a, w1a, w2a, w3a));
  right[0] = p.x; right[1] = p.y;
  p = pair(tf_exl3_nax_ext16<4u*H>(w0a, w1a, w2a, w3a), tf_exl3_nax_ext16<4u*H+O1>(w0a, w1a, w2a, w3a));
  right[2] = p.x; right[3] = p.y;
  p = pair(tf_exl3_nax_ext16<2u*H>(w0a, w1a, w2a, w3a), tf_exl3_nax_ext16<2u*H+O1>(w0a, w1a, w2a, w3a));
  right[4] = p.x; right[5] = p.y;
  p = pair(tf_exl3_nax_ext16<6u*H>(w0a, w1a, w2a, w3a), tf_exl3_nax_ext16<6u*H+O1>(w0a, w1a, w2a, w3a));
  right[6] = p.x; right[7] = p.y;
  p = pair(tf_exl3_nax_ext16<0u>(w0b, w1b, w2b, w3b), tf_exl3_nax_ext16<O1>(w0b, w1b, w2b, w3b));
  right[8] = p.x; right[9] = p.y;
  p = pair(tf_exl3_nax_ext16<4u*H>(w0b, w1b, w2b, w3b), tf_exl3_nax_ext16<4u*H+O1>(w0b, w1b, w2b, w3b));
  right[10] = p.x; right[11] = p.y;
  p = pair(tf_exl3_nax_ext16<2u*H>(w0b, w1b, w2b, w3b), tf_exl3_nax_ext16<2u*H+O1>(w0b, w1b, w2b, w3b));
  right[12] = p.x; right[13] = p.y;
  p = pair(tf_exl3_nax_ext16<6u*H>(w0b, w1b, w2b, w3b), tf_exl3_nax_ext16<6u*H+O1>(w0b, w1b, w2b, w3b));
  right[14] = p.x; right[15] = p.y;
}

// Double-buffered uint4 TG-SRAM Metal 4 NAX dense decode for rows <= MAX_M (8 or 16): SK=8, 2x K-unroll + odd tail.
template <uint HALVES, bool IS_MCG, uint MAX_M>
inline void tf_exl3_nax_small_impl(const device half* X, const device uchar* trellis_k, device float* sums,
                                   constant TfExl3NaxArgs& a, uint tg_x, ushort sg, ushort lane,
                                   threadgroup float* part, threadgroup uint* smem) {
  constexpr uint SK = 8u, W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1;
  constexpr uint TILE_B = 32u * HALVES, U4P = 4u * HALVES, U4S = 2u * HALVES;
  const uint count = a.rows, w0 = 32u * tg_x, K = a.k, k_tiles = K >> 4;
  const uint steps = k_tiles / SK, k_sg = uint(sg) * steps;
  const short2 home = tf_exl3_nax_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, rs = 32u - (start0 & 31u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u);
  const uint s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u);
  const uint s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);
  const uint s4 = (s3 + 1u == W32) ? 0u : (s3 + 1u);
  const ulong n_stride = ulong(k_tiles) * ulong(TILE_B);
  const device uchar* r0 = trellis_k + ulong(tg_x) * n_stride + ulong(k_sg) * ulong(TILE_B);
  const bool live0 = hy < count, live1 = (MAX_M > 8u) && ((hy + 8u) < count);
  const device half* x0 = X + ulong(live0 ? hy : 0u) * K + hx + 16u * k_sg;
  const device half* x1 = X + ulong(live1 ? (hy + 8u) : 0u) * K + hx + 16u * k_sg;
  threadgroup uint* st = smem + uint(sg) * (4u * W32);
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  if (MAX_M <= 8u) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }
  const uint pairs = steps & ~1u;
  if (pairs > 0u) {
    const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
    uint4 reg0 = (U4P >= 32u || lane < U4P) ? rp[lane] : uint4(0u);
    uint4 reg1 = (U4P > 32u && lane < (U4P - 32u)) ? rp[32u + lane] : uint4(0u);
    r0 += 2u * TILE_B;
    for (uint step = 0u; step < pairs; step += 2u) {
      threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
      if (U4P >= 32u || lane < U4P) sp[lane] = reg0;
      if (U4P > 32u && lane < (U4P - 32u)) sp[32u + lane] = reg1;
      if (step + 2u < pairs) {
        const device uint4* nrp = reinterpret_cast<const device uint4*>(r0);
        if (U4P >= 32u || lane < U4P) reg0 = nrp[lane];
        if (U4P > 32u && lane < (U4P - 32u)) reg1 = nrp[32u + lane];
        r0 += 2u * TILE_B;
      }
      const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
      const half4 lx1 = live0 ? *(const device half4*)(x0 + 16u) : half4(half(0.0));
      x0 += 32u;
      half4 lx2 = half4(half(0.0)), lx3 = half4(half(0.0));
      if (MAX_M > 8u && live1) { lx2 = *(const device half4*)x1; lx3 = *(const device half4*)(x1 + 16u); x1 += 32u; }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tf_exl3_nax_decode<HALVES, IS_MCG>(st, W32, s0, s1, s2, s3, s4, rs, right);
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      if (MAX_M > 8u) { left[4] = lx2[0]; left[5] = lx2[1]; left[6] = lx2[2]; left[7] = lx2[3]; }
      op.run(left, right, acc);
      tf_exl3_nax_decode<HALVES, IS_MCG>(st + 2u * W32, W32, s0, s1, s2, s3, s4, rs, right);
      left[0] = lx1[0]; left[1] = lx1[1]; left[2] = lx1[2]; left[3] = lx1[3];
      if (MAX_M > 8u) { left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3]; }
      op.run(left, right, acc);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if ((steps & 1u) != 0u) {
    const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
    threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
    if (U4S >= 32u || lane < U4S) sp[lane] = rp[lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    tf_exl3_nax_decode<HALVES, IS_MCG>(st, W32, s0, s1, s2, s3, s4, rs, right);
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    if (MAX_M > 8u) {
      const half4 lx2 = live1 ? *(const device half4*)x1 : half4(half(0.0));
      left[4] = lx2[0]; left[5] = lx2[1]; left[6] = lx2[2]; left[7] = lx2[3];
    }
    op.run(left, right, acc);
  }
  auto flush8 = [&](bool live, uint row_off, uint n_rows, short base_e) {
    if (live) {
      const uint b = (uint(sg) * 8u + hy) * 32u + hx;
      for (short e = 0; e < 4; ++e) {
        part[b + uint(e)] = acc[base_e + e];
        part[b + 16u + uint(e)] = acc[base_e + 8 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < n_rows; r += SK) {
      float v = part[r * 32u + lane];
      for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
      sums[ulong(row_off + r) * a.n + w0 + lane] = v;
    }
  };
  threadgroup_barrier(mem_flags::mem_threadgroup);
  flush8(live0, 0u, min(8u, count), 0);
  if (MAX_M > 8u && count > 8u) { threadgroup_barrier(mem_flags::mem_threadgroup); flush8(live1, 8u, count - 8u, 4); }
}

// 1x-weight-read SK=8 dense EXL3 NAX for 17..32 (M_BANKS=2) and 33..64 (M_BANKS=4) rows, 0-ULP exact to m16.
template <uint HALVES, bool IS_MCG, uint M_BANKS>
inline void tf_exl3_nax_wide_impl(const device half* X, const device uchar* trellis_k, device float* sums,
                                  constant TfExl3NaxArgs& a, uint tg_x, ushort sg, ushort lane,
                                  threadgroup float* part, threadgroup uint* smem) {
  constexpr uint SK = 8u, W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1;
  constexpr uint TILE_B = 32u * HALVES, U4P = 4u * HALVES, U4S = 2u * HALVES;
  const uint count = a.rows, w0 = 32u * tg_x, K = a.k, k_tiles = K >> 4;
  const uint steps = k_tiles / SK, k_sg = uint(sg) * steps;
  const short2 home = tf_exl3_nax_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, rs = 32u - (start0 & 31u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u);
  const uint s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u);
  const uint s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);
  const uint s4 = (s3 + 1u == W32) ? 0u : (s3 + 1u);
  const ulong n_stride = ulong(k_tiles) * ulong(TILE_B);
  const device uchar* r0 = trellis_k + ulong(tg_x) * n_stride + ulong(k_sg) * ulong(TILE_B);
  threadgroup uint* st = smem + uint(sg) * (4u * W32);
  const bool l0 = hy < count, l1 = (8u + hy) < count, l2 = (16u + hy) < count, l3 = (24u + hy) < count;
  const bool l4 = (M_BANKS > 2u) && ((32u + hy) < count), l5 = (M_BANKS > 2u) && ((40u + hy) < count);
  const bool l6 = (M_BANKS > 2u) && ((48u + hy) < count), l7 = (M_BANKS > 2u) && ((56u + hy) < count);
  const device half* xbase = X + hx + 16u * k_sg;
  const device half* x0 = xbase + ulong(l0 ? hy : 0u) * K;
  const device half* x1 = xbase + ulong(l1 ? (8u + hy) : 0u) * K;
  const device half* x2 = xbase + ulong(l2 ? (16u + hy) : 0u) * K;
  const device half* x3 = xbase + ulong(l3 ? (24u + hy) : 0u) * K;
  const device half* x4 = xbase + ulong(l4 ? (32u + hy) : 0u) * K;
  const device half* x5 = xbase + ulong(l5 ? (40u + hy) : 0u) * K;
  const device half* x6 = xbase + ulong(l6 ? (48u + hy) : 0u) * K;
  const device half* x7 = xbase + ulong(l7 ? (56u + hy) : 0u) * K;
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc3 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) {
    acc0[e] = 0.0f; acc1[e] = 0.0f;
    if constexpr (M_BANKS > 2u) { acc2[e] = 0.0f; acc3[e] = 0.0f; }
  }
  auto run_pair = [&](bool la, const device half* pa, bool lb, const device half* pb, uint ko, thread decltype(acc0)& ac) {
    const half4 a0 = la ? *(const device half4*)(pa + ko) : half4(half(0.0));
    const half4 a1 = lb ? *(const device half4*)(pb + ko) : half4(half(0.0));
    left[0] = a0[0]; left[1] = a0[1]; left[2] = a0[2]; left[3] = a0[3];
    left[4] = a1[0]; left[5] = a1[1]; left[6] = a1[2]; left[7] = a1[3];
    op.run(left, right, ac);
  };
  auto mma_all = [&](uint ko) {
    run_pair(l0, x0, l1, x1, ko, acc0);
    run_pair(l2, x2, l3, x3, ko, acc1);
    if constexpr (M_BANKS > 2u) {
      run_pair(l4, x4, l5, x5, ko, acc2);
      run_pair(l6, x6, l7, x7, ko, acc3);
    }
  };
  const uint pairs = steps & ~1u;
  if (pairs > 0u) {
    const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
    uint4 reg0 = (U4P >= 32u || lane < U4P) ? rp[lane] : uint4(0u);
    uint4 reg1 = (U4P > 32u && lane < (U4P - 32u)) ? rp[32u + lane] : uint4(0u);
    r0 += 2u * TILE_B;
    for (uint step = 0u; step < pairs; step += 2u) {
      threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
      if (U4P >= 32u || lane < U4P) sp[lane] = reg0;
      if (U4P > 32u && lane < (U4P - 32u)) sp[32u + lane] = reg1;
      if (step + 2u < pairs) {
        const device uint4* nrp = reinterpret_cast<const device uint4*>(r0);
        if (U4P >= 32u || lane < U4P) reg0 = nrp[lane];
        if (U4P > 32u && lane < (U4P - 32u)) reg1 = nrp[32u + lane];
        r0 += 2u * TILE_B;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tf_exl3_nax_decode<HALVES, IS_MCG>(st, W32, s0, s1, s2, s3, s4, rs, right);
      mma_all(0u);
      tf_exl3_nax_decode<HALVES, IS_MCG>(st + 2u * W32, W32, s0, s1, s2, s3, s4, rs, right);
      mma_all(16u);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      x0 += 32u; x1 += 32u; x2 += 32u; x3 += 32u;
      if constexpr (M_BANKS > 2u) { x4 += 32u; x5 += 32u; x6 += 32u; x7 += 32u; }
    }
  }
  if ((steps & 1u) != 0u) {
    const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
    threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
    if (U4S >= 32u || lane < U4S) sp[lane] = rp[lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    tf_exl3_nax_decode<HALVES, IS_MCG>(st, W32, s0, s1, s2, s3, s4, rs, right);
    mma_all(0u);
  }
  auto flush8 = [&](bool live, uint row_off, uint n_rows, uint bank, short base_e, bool pre_bar) {
    if (pre_bar) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live) {
      const uint b = (uint(sg) * 8u + hy) * 32u + hx;
      for (short e = 0; e < 4; ++e) {
        float v0 = 0.0f, v1 = 0.0f;
        if (bank == 0u) { v0 = acc0[base_e + e]; v1 = acc0[base_e + 8 + e]; }
        else if (bank == 1u) { v0 = acc1[base_e + e]; v1 = acc1[base_e + 8 + e]; }
        else if (M_BANKS > 2u && bank == 2u) { v0 = acc2[base_e + e]; v1 = acc2[base_e + 8 + e]; }
        else if (M_BANKS > 2u) { v0 = acc3[base_e + e]; v1 = acc3[base_e + 8 + e]; }
        part[b + uint(e)] = v0;
        part[b + 16u + uint(e)] = v1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < n_rows; r += SK) {
      float v = part[r * 32u + lane];
      for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
      sums[ulong(row_off + r) * a.n + w0 + lane] = v;
    }
  };
  flush8(l0, 0u, min(8u, count), 0u, 0, true);
  if (count > 8u) flush8(l1, 8u, min(8u, count - 8u), 0u, 4, true);
  if (count > 16u) flush8(l2, 16u, min(8u, count - 16u), 1u, 0, true);
  if (count > 24u) flush8(l3, 24u, min(8u, count - 24u), 1u, 4, true);
  if constexpr (M_BANKS > 2u) {
    if (count > 32u) flush8(l4, 32u, min(8u, count - 32u), 2u, 0, true);
    if (count > 40u) flush8(l5, 40u, min(8u, count - 40u), 2u, 4, true);
    if (count > 48u) flush8(l6, 48u, min(8u, count - 48u), 3u, 0, true);
    if (count > 56u) flush8(l7, 56u, count - 56u, 3u, 4, true);
  }
}

// Dense M_TILE=32 SK=4 double-buffered uint4 TG-SRAM EXL3 prefill (grid=(N/32, ceil(rows/32)), bit-exact with main).
template <uint HALVES, bool IS_MCG>
inline void tf_exl3_nax_prefill_impl(const device half* X, const device uchar* trellis_k, device float* sums,
                                     constant TfExl3NaxArgs& a, uint2 tg, ushort sg, ushort lane,
                                     threadgroup float* part, threadgroup uint* smem) {
  constexpr uint SK = 4u, W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1;
  constexpr uint TILE_B = 32u * HALVES, U4P = 4u * HALVES;
  const uint n_idx = tg.x, m0 = tg.y * 32u, w0 = 32u * n_idx, K = a.k, k_tiles = K >> 4;
  if (m0 >= a.rows) return;
  const uint chunk = min(32u, a.rows - m0), steps = k_tiles / SK, k_sg = uint(sg) * steps;
  const short2 home = tf_exl3_nax_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, rs = 32u - (start0 & 31u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u);
  const uint s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u);
  const uint s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);
  const uint s4 = (s3 + 1u == W32) ? 0u : (s3 + 1u);
  const ulong n_stride = ulong(k_tiles) * ulong(TILE_B);
  const device uchar* r0 = trellis_k + ulong(n_idx) * n_stride + ulong(k_sg) * ulong(TILE_B);
  threadgroup uint* st = smem + uint(sg) * (4u * W32);
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  const bool has_hi = chunk > 16u, live0 = hy < chunk, live1 = (hy + 8u) < chunk;
  const bool live2 = (hy + 16u) < chunk, live3 = (hy + 24u) < chunk;
  const device half* x0 = X + ulong(live0 ? (m0 + hy) : 0u) * K + hx + 16u * k_sg;
  const device half* x1 = X + ulong(live1 ? (m0 + hy + 8u) : 0u) * K + hx + 16u * k_sg;
  const device half* x2 = X + ulong(live2 ? (m0 + hy + 16u) : 0u) * K + hx + 16u * k_sg;
  const device half* x3 = X + ulong(live3 ? (m0 + hy + 24u) : 0u) * K + hx + 16u * k_sg;
  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }
  const device uint4* rp0 = reinterpret_cast<const device uint4*>(r0);
  uint4 reg0 = (U4P >= 32u || lane < U4P) ? rp0[lane] : uint4(0u);
  uint4 reg1 = (U4P > 32u && lane < (U4P - 32u)) ? rp0[32u + lane] : uint4(0u);
  r0 += 2u * TILE_B;
  auto mma2 = [&](uint k_off) {
    const half4 lx0 = live0 ? *(const device half4*)(x0 + k_off) : half4(half(0.0));
    const half4 lx1 = live1 ? *(const device half4*)(x1 + k_off) : half4(half(0.0));
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    op.run(left, right, acc0);
    if (has_hi) {
      const half4 lx2 = live2 ? *(const device half4*)(x2 + k_off) : half4(half(0.0));
      const half4 lx3 = live3 ? *(const device half4*)(x3 + k_off) : half4(half(0.0));
      left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
      left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
      op.run(left, right, acc1);
    }
  };
  for (uint step = 0u; step < steps; step += 2u) {
    threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
    if (U4P >= 32u || lane < U4P) sp[lane] = reg0;
    if (U4P > 32u && lane < (U4P - 32u)) sp[32u + lane] = reg1;
    if (step + 2u < steps) {
      const device uint4* nrp = reinterpret_cast<const device uint4*>(r0);
      if (U4P >= 32u || lane < U4P) reg0 = nrp[lane];
      if (U4P > 32u && lane < (U4P - 32u)) reg1 = nrp[32u + lane];
      r0 += 2u * TILE_B;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    tf_exl3_nax_decode<HALVES, IS_MCG>(st, W32, s0, s1, s2, s3, s4, rs, right);
    mma2(0u);
    tf_exl3_nax_decode<HALVES, IS_MCG>(st + 2u * W32, W32, s0, s1, s2, s3, s4, rs, right);
    mma2(16u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    x0 += 32u; x1 += 32u; x2 += 32u; x3 += 32u;
  }
  auto flush8 = [&](bool live, uint row_off, uint n_rows, bool hi, short base_e) {
    if (live) {
      const uint b = (uint(sg) * 8u + hy) * 32u + hx;
      for (short e = 0; e < 4; ++e) {
        part[b + uint(e)] = hi ? acc1[base_e + e] : acc0[base_e + e];
        part[b + 16u + uint(e)] = hi ? acc1[base_e + 8 + e] : acc0[base_e + 8 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < n_rows; r += SK) {
      float v = part[r * 32u + lane];
      for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
      sums[ulong(m0 + row_off + r) * a.n + w0 + lane] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };
  threadgroup_barrier(mem_flags::mem_threadgroup);
  flush8(live0, 0u, min(8u, chunk), false, 0);
  if (chunk > 8u) flush8(live1, 8u, min(8u, chunk - 8u), false, 4);
  if (chunk > 16u) flush8(live2, 16u, min(8u, chunk - 16u), true, 0);
  if (chunk > 24u) flush8(live3, 24u, chunk - 24u, true, 4);
}

// Cooperative consecutive-stream EXL3 tile decode into wt[col * 64 + k_off + rk] for BM=128 BN=64 BK=64 prefill.
template <uint HALVES, bool IS_MCG>
inline void tf_exl3_nax_pf_decode(const device uchar* tile_pair, threadgroup uint* st,
                                  threadgroup half* wt_col_base, uint k_off, ushort lane, uint meta) {
  constexpr uint H = HALVES, W32 = 4u * H, O1 = (H + 1u) >> 1, U4S = 2u * H;
  const device uint4* rp = reinterpret_cast<const device uint4*>(tile_pair);
  threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
  if (U4S >= 32u || lane < U4S) sp[lane] = rp[lane];
  simdgroup_barrier(mem_flags::mem_threadgroup);
  uint s0, s1, s2, s3, rs;
  if constexpr (H == 8u) {
    s0 = (uint(lane) + 31u) & 31u; s1 = uint(lane); s2 = (uint(lane) + 1u) & 31u; s3 = 0u; rs = 12u;
  } else if constexpr (H == 16u) {
    s0 = (2u * uint(lane) + 63u) & 63u; s1 = (2u * uint(lane)) & 63u;
    s2 = (2u * uint(lane) + 1u) & 63u; s3 = (2u * uint(lane) + 2u) & 63u; rs = 8u;
  } else if constexpr (H == 4u) {
    const uint bit = (16u * uint(lane) + 498u) & 511u;
    s0 = bit >> 5; s1 = (s0 + 1u) & 15u; s2 = 0u; s3 = 0u; rs = 32u - (bit & 31u);
  } else {
    s0 = meta & 63u; s1 = (meta >> 6) & 63u; s2 = (meta >> 12) & 63u; s3 = (meta >> 18) & 63u;
    rs = (meta >> 24) + 1u;
  }
  const uint col_lo = uint(lane) >> 2, col_hi = col_lo + 8u, rk = (uint(lane) & 3u) * 2u;
  auto dec = [&](const threadgroup uint* t, uint col_shift) {
    const uint a0 = t[s0], a1 = t[s1];
    const uint w0 = uint(as_type<ulong>(uint2(a1, a0)) >> rs);
    uint w1 = 0u, w2 = 0u;
    if constexpr (H > 4u) {
      const uint a2 = t[s2];
      w1 = uint(as_type<ulong>(uint2(a2, a1)) >> rs);
      if constexpr (HALVES > 12u) {
        const uint a3 = t[s3];
        w2 = uint(as_type<ulong>(uint2(a3, a2)) >> rs);
      }
    }
    auto pair = [&](ushort sa, ushort sb) -> half2 {
      if constexpr (IS_MCG) return half2(tf_exl3_nax_mcg_half(sa), tf_exl3_nax_mcg_half(sb));
      else return tf_exl3_nax_mul1_h2(sa, sb);
    };
    *reinterpret_cast<threadgroup half2*>(wt_col_base + (col_shift + col_lo) * 64u + k_off + rk) =
        pair(tf_exl3_nax_ext16<0u>(w0, w1, w2, 0u), tf_exl3_nax_ext16<O1>(w0, w1, w2, 0u));
    *reinterpret_cast<threadgroup half2*>(wt_col_base + (col_shift + col_lo) * 64u + k_off + rk + 8u) =
        pair(tf_exl3_nax_ext16<H>(w0, w1, w2, 0u), tf_exl3_nax_ext16<H + O1>(w0, w1, w2, 0u));
    *reinterpret_cast<threadgroup half2*>(wt_col_base + (col_shift + col_hi) * 64u + k_off + rk) =
        pair(tf_exl3_nax_ext16<2u * H>(w0, w1, w2, 0u), tf_exl3_nax_ext16<2u * H + O1>(w0, w1, w2, 0u));
    *reinterpret_cast<threadgroup half2*>(wt_col_base + (col_shift + col_hi) * 64u + k_off + rk + 8u) =
        pair(tf_exl3_nax_ext16<3u * H>(w0, w1, w2, 0u), tf_exl3_nax_ext16<3u * H + O1>(w0, w1, w2, 0u));
  };
  dec(st, 0u);
  dec(st + W32, 16u);
}

// Opt-in sequential BM=128 BN=64 BK=64 NSG=8 double-buffered cooperative-decode prefill (grid=(N/64, ceil(rows/128))).
template <uint HALVES, bool IS_MCG>
inline void tf_exl3_nax_prefill_seq_impl(const device half* X, const device uchar* trellis_k, device float* sums,
                                         constant TfExl3NaxArgs& a, uint2 tg, ushort sg, ushort lane,
                                         threadgroup uint* smem, threadgroup half (&wt)[2u][64u * 64u]) {
  constexpr uint H = HALVES, W32 = 4u * H, RING = 128u * H, TILE_B = 32u * H;
  const uint n0 = tg.x * 64u, m0 = tg.y * 128u, K = a.k, k_tiles = K >> 4;
  if (m0 >= a.rows) return;
  const uint rows_rem = min(128u, a.rows - m0);
  const ulong n_stride = ulong(k_tiles) * ulong(TILE_B);
  const uint kt_sg = uint(sg) & 3u, np_bit = uint(sg) >> 2;
  const device uchar* r0 = trellis_k + ulong(tg.x * 2u + np_bit) * n_stride + ulong(kt_sg) * ulong(TILE_B);
  threadgroup uint* st = smem + uint(sg) * (2u * W32);
  uint meta = 0u;
  if constexpr (H != 4u && H != 8u && H != 16u) {
    const uint start0 = (4u * H * uint(lane) + (H >> 1) + RING - 16u) % RING;
    const uint s0 = start0 >> 5, rs = 32u - (start0 & 31u);
    const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u);
    const uint s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u);
    const uint s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);
    meta = s0 | (s1 << 6) | (s2 << 12) | (s3 << 18) | ((rs - 1u) << 24);
  }
  using namespace mpp::tensor_ops;
  constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(
      const_cast<device half*>(X + ulong(m0) * K), dextents<int32_t, 2>(int(K), int(rows_rem)));
  tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tB0(wt[0], extents<int32_t, 64, 64>());
  tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tB1(wt[1], extents<int32_t, 64, 64>());
  auto a0 = tA.slice<64, 128>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tB0), float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  tf_exl3_nax_pf_decode<H, IS_MCG>(r0, st, wt[0] + (np_bit * 32u) * 64u, kt_sg * 16u, lane, meta);
  r0 += 4u * TILE_B;
  uint buf = 0u;
  for (uint k0 = 0u; k0 < K; k0 += 64u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + 64u < K) {
      tf_exl3_nax_pf_decode<H, IS_MCG>(r0, st, wt[1u - buf] + (np_bit * 32u) * 64u, kt_sg * 16u, lane, meta);
      r0 += 4u * TILE_B;
    }
    auto ak = tA.slice<64, 128>(int(k0), 0);
    if (buf == 0u) op.run(ak, tB0, acc); else op.run(ak, tB1, acc);
    buf = 1u - buf;
  }
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(
      sums + ulong(m0) * a.n + n0, dextents<int32_t, 2>(int(a.n), int(rows_rem)));
  acc.store(tY);
}

#define TF_EXL3_NAX_SET(NAME, H, MCG) \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_nax_##NAME##_m8(const device half* X [[buffer(0)]], const device uchar* w [[buffer(1)]], device float* s [[buffer(2)]], constant TfExl3NaxArgs& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup union { uint sm[8u*16u*(H)]; float pt[8u*8u*32u]; } u; tf_exl3_nax_small_impl<(H),(MCG),8u>(X,w,s,a,tg,sg,ln,u.pt,u.sm); } \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_nax_##NAME##_m16(const device half* X [[buffer(0)]], const device uchar* w [[buffer(1)]], device float* s [[buffer(2)]], constant TfExl3NaxArgs& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup union { uint sm[8u*16u*(H)]; float pt[8u*8u*32u]; } u; tf_exl3_nax_small_impl<(H),(MCG),16u>(X,w,s,a,tg,sg,ln,u.pt,u.sm); } \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_nax_##NAME##_m32(const device half* X [[buffer(0)]], const device uchar* w [[buffer(1)]], device float* s [[buffer(2)]], constant TfExl3NaxArgs& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup union { uint sm[8u*16u*(H)]; float pt[8u*8u*32u]; } u; tf_exl3_nax_wide_impl<(H),(MCG),2u>(X,w,s,a,tg,sg,ln,u.pt,u.sm); } \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_nax_##NAME##_m64(const device half* X [[buffer(0)]], const device uchar* w [[buffer(1)]], device float* s [[buffer(2)]], constant TfExl3NaxArgs& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup union { uint sm[8u*16u*(H)]; float pt[8u*8u*32u]; } u; tf_exl3_nax_wide_impl<(H),(MCG),4u>(X,w,s,a,tg,sg,ln,u.pt,u.sm); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_nax_##NAME##_prefill(const device half* X [[buffer(0)]], const device uchar* w [[buffer(1)]], device float* s [[buffer(2)]], constant TfExl3NaxArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup union { uint sm[4u*16u*(H)]; float pt[4u*8u*32u]; } u; tf_exl3_nax_prefill_impl<(H),(MCG)>(X,w,s,a,tg,sg,ln,u.pt,u.sm); } \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_nax_##NAME##_prefill_seq(const device half* X [[buffer(0)]], const device uchar* w [[buffer(1)]], device float* s [[buffer(2)]], constant TfExl3NaxArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup uint sm[8u*8u*(H)]; threadgroup half wt[2u][64u*64u]; tf_exl3_nax_prefill_seq_impl<(H),(MCG)>(X,w,s,a,tg,sg,ln,sm,wt); }

TF_EXL3_NAX_SET(mul1_4,  4u,  false)
TF_EXL3_NAX_SET(mcg_4,   4u,  true)
TF_EXL3_NAX_SET(mul1_5,  5u,  false)
TF_EXL3_NAX_SET(mcg_5,   5u,  true)
TF_EXL3_NAX_SET(mul1_6,  6u,  false)
TF_EXL3_NAX_SET(mcg_6,   6u,  true)
TF_EXL3_NAX_SET(mul1_7,  7u,  false)
TF_EXL3_NAX_SET(mcg_7,   7u,  true)
TF_EXL3_NAX_SET(mul1_8,  8u,  false)
TF_EXL3_NAX_SET(mcg_8,   8u,  true)
TF_EXL3_NAX_SET(mul1_10, 10u, false)
TF_EXL3_NAX_SET(mcg_10,  10u, true)
TF_EXL3_NAX_SET(mul1_12, 12u, false)
TF_EXL3_NAX_SET(mcg_12,  12u, true)
TF_EXL3_NAX_SET(mul1_14, 14u, false)
TF_EXL3_NAX_SET(mcg_14,  14u, true)
TF_EXL3_NAX_SET(mul1_16, 16u, false)
TF_EXL3_NAX_SET(mcg_16,  16u, true)
#undef TF_EXL3_NAX_SET
#endif
