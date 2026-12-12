// Metal 4 NAX direct-L1 zero-smem bucketed EXL3 routed MoE kernels (2.5, 3.0, 3.5, 4.0 bpw; mul1 & mcg).
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct TfExl3NaxMoeExpert {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride;
  ulong tile_n_stride;
  uint halves;
  uint codebook;
  uint su_signs;
  uint sv_signs;
  uint has_bias;
  uint reserved;
};

struct TfExl3NaxMoeBucket {
  uint expert;
  uint offset;
  uint count;
  uint pad;
};

struct TfExl3NaxMoeBucketArgs {
  uint slots;
  uint num_experts;
  uint n_gu_tiles;
  uint n_dn_tiles;
  uint bmax;
  uint bsh;
  uint pad0;
  uint pad1;
};

struct TfExl3NaxMoeArgs {
  uint slots;
  uint k;
  uint n;
  uint num_experts;
};

// Groups active pair slots [0..slots) by expert id into <=bmax buckets and populates indirect dispatch args.
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_exl3_nax_moe_bucket(
    const device uint* picks [[buffer(0)]],
    device TfExl3NaxMoeBucket* buckets [[buffer(1)]],
    device uint* bucket_pairs [[buffer(2)]],
    device uint* gu_indirect [[buffer(3)]],
    device uint* dn_indirect [[buffer(4)]],
    constant TfExl3NaxMoeBucketArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint counts[512];
  threadgroup atomic_uint cursors[512];
  threadgroup uint sg_cnt[8];
  threadgroup uint sg_bkt[8];
  const uint ne = min(a.num_experts, 512u);
  for (uint e = tid; e < ne; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < a.slots; p += 256u) {
    const uint e = picks[p];
    if (e < ne) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint e0 = tid, e1 = tid + 256u;
  const uint c0 = e0 < ne ? atomic_load_explicit(&counts[e0], memory_order_relaxed) : 0u;
  const uint c1 = e1 < ne ? atomic_load_explicit(&counts[e1], memory_order_relaxed) : 0u;
  const uint c_sum = c0 + c1;
  const uint nb0 = (c0 + a.bmax - 1u) >> a.bsh;
  const uint nb1 = (c1 + a.bmax - 1u) >> a.bsh;
  const uint nb_sum = nb0 + nb1;
  const uint pc = simd_prefix_exclusive_sum(c_sum);
  const uint pb = simd_prefix_exclusive_sum(nb_sum);
  if (lane == 31u) { sg_cnt[sg] = pc + c_sum; sg_bkt[sg] = pb + nb_sum; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u) {
    const uint tc = sg_cnt[lane], tb = sg_bkt[lane];
    sg_cnt[lane] = simd_prefix_exclusive_sum(tc);
    const uint pb_sg = simd_prefix_exclusive_sum(tb);
    sg_bkt[lane] = pb_sg;
    if (lane == 7u) {
      const uint total_b = pb_sg + tb;
      gu_indirect[0] = a.n_gu_tiles;
      gu_indirect[1] = total_b;
      gu_indirect[2] = 2u;
      dn_indirect[0] = a.n_dn_tiles;
      dn_indirect[1] = total_b;
      dn_indirect[2] = 1u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint off0 = sg_cnt[sg] + pc;
  const uint bo0 = sg_bkt[sg] + pb;
  if (e0 < ne) {
    atomic_store_explicit(&cursors[e0], off0, memory_order_relaxed);
    uint rem = c0, cur = off0, bi = bo0;
    while (rem > 0u) { const uint take = min(rem, a.bmax); buckets[bi++] = { e0, cur, take, 0u }; cur += take; rem -= take; }
  }
  if (e1 < ne) {
    const uint off1 = off0 + c0;
    atomic_store_explicit(&cursors[e1], off1, memory_order_relaxed);
    uint rem = c1, cur = off1, bi = bo0 + nb0;
    while (rem > 0u) { const uint take = min(rem, a.bmax); buckets[bi++] = { e1, cur, take, 0u }; cur += take; rem -= take; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < a.slots; p += 256u) {
    const uint e = picks[p];
    if (e < ne) {
      const uint slot = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
      bucket_pairs[slot] = p;
    }
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 tf_moe_nax_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline half tf_moe_nax_mcg_half(uint s) {
  const uint x = ((s * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
}

// 0-ULP exact paired mul1 codebook via FP16 exponent bit-trick (1024+sum -> 0x6400|sum).
inline half2 tf_moe_nax_mul1_h2(uint s0, uint s1) {
  const uint x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
  const uint t0 = (x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu);
  const uint t1 = (x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu);
  const uint h0 = (t0 + (t0 >> 16)) & 0xFFFFu, h1 = (t1 + (t1 >> 16)) & 0xFFFFu;
  return fma(as_type<half2>(0x64006400u | h0 | (h1 << 16)),
             half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
}

template <uint B>
inline uint tf_moe_nax_ext16(uint w0, uint w1, uint w2) {
  constexpr uint wi = B >> 5, bo = B & 31u;
  const uint hi = (wi == 0u) ? w0 : (wi == 1u ? w1 : w2);
  const uint lo = (wi == 0u) ? w1 : w2;
  if constexpr (bo <= 16u) return (hi >> (16u - bo)) & 0xFFFFu;
  else return ((hi << (bo - 16u)) | (lo >> (48u - bo))) & 0xFFFFu;
}

template <bool ALIGNED4>
inline uint tf_moe_nax_u32(const device uchar* p, uint idx) {
  if constexpr (ALIGNED4) return reinterpret_cast<const device uint*>(p)[idx];
  const device ushort* h = reinterpret_cast<const device ushort*>(p);
  return uint(h[2u * idx]) | (uint(h[2u * idx + 1u]) << 16u);
}

// Direct-L1 zero-smem zero-barrier decode of two adjacent 16x16 trellis tiles into NAX right fragment.
template <uint HALVES, bool IS_MCG, bool ALIGNED4, typename R>
inline void tf_moe_nax_decode_l1(const device uchar* p0, const device uchar* p1,
                                 uint s0, uint s1, uint s2, uint s3,
                                 uint sl, uint sr, uint cmask, thread R& right) {
  const uint a0 = tf_moe_nax_u32<ALIGNED4>(p0, s0), a1 = tf_moe_nax_u32<ALIGNED4>(p0, s1), a2 = tf_moe_nax_u32<ALIGNED4>(p0, s2);
  const uint b0 = tf_moe_nax_u32<ALIGNED4>(p1, s0), b1 = tf_moe_nax_u32<ALIGNED4>(p1, s1), b2 = tf_moe_nax_u32<ALIGNED4>(p1, s2);
  const uint w0a = (a0 << sl) | ((a1 >> sr) & cmask);
  const uint w1a = (a1 << sl) | ((a2 >> sr) & cmask);
  const uint w0b = (b0 << sl) | ((b1 >> sr) & cmask);
  const uint w1b = (b1 << sl) | ((b2 >> sr) & cmask);
  uint w2a = 0u, w2b = 0u;
  if constexpr (HALVES >= 8u) {
    const uint a3 = tf_moe_nax_u32<ALIGNED4>(p0, s3), b3 = tf_moe_nax_u32<ALIGNED4>(p1, s3);
    w2a = (a2 << sl) | ((a3 >> sr) & cmask);
    w2b = (b2 << sl) | ((b3 >> sr) & cmask);
  }
  constexpr uint H = HALVES, O1 = (H + 1u) >> 1;
  auto pair = [&](uint sa, uint sb) -> half2 {
    if constexpr (IS_MCG) return half2(tf_moe_nax_mcg_half(sa), tf_moe_nax_mcg_half(sb));
    else return tf_moe_nax_mul1_h2(sa, sb);
  };
  half2 p;
  p = pair(tf_moe_nax_ext16<0u>(w0a, w1a, w2a), tf_moe_nax_ext16<O1>(w0a, w1a, w2a));       right[0] = p.x; right[1] = p.y;
  p = pair(tf_moe_nax_ext16<4u*H>(w0a, w1a, w2a), tf_moe_nax_ext16<4u*H+O1>(w0a, w1a, w2a)); right[2] = p.x; right[3] = p.y;
  p = pair(tf_moe_nax_ext16<2u*H>(w0a, w1a, w2a), tf_moe_nax_ext16<2u*H+O1>(w0a, w1a, w2a)); right[4] = p.x; right[5] = p.y;
  p = pair(tf_moe_nax_ext16<6u*H>(w0a, w1a, w2a), tf_moe_nax_ext16<6u*H+O1>(w0a, w1a, w2a)); right[6] = p.x; right[7] = p.y;
  p = pair(tf_moe_nax_ext16<0u>(w0b, w1b, w2b), tf_moe_nax_ext16<O1>(w0b, w1b, w2b));       right[8] = p.x; right[9] = p.y;
  p = pair(tf_moe_nax_ext16<4u*H>(w0b, w1b, w2b), tf_moe_nax_ext16<4u*H+O1>(w0b, w1b, w2b)); right[10] = p.x; right[11] = p.y;
  p = pair(tf_moe_nax_ext16<2u*H>(w0b, w1b, w2b), tf_moe_nax_ext16<2u*H+O1>(w0b, w1b, w2b)); right[12] = p.x; right[13] = p.y;
  p = pair(tf_moe_nax_ext16<6u*H>(w0b, w1b, w2b), tf_moe_nax_ext16<6u*H+O1>(w0b, w1b, w2b)); right[14] = p.x; right[15] = p.y;
}

// Direct-L1 compact-TG Metal 4 NAX routed MoE decode (MAX_M in {4, 8}, SK in {4, 8}, zero smem, zero inner barriers).
template <uint HALVES, bool IS_MCG, uint SK, uint MAX_M>
inline void tf_exl3_nax_moe_small_impl(
    const device half* X, const device TfExl3NaxMoeExpert* desc,
    const device TfExl3NaxMoeBucket* buckets, const device uint* bucket_pairs,
    device float* sums, constant TfExl3NaxMoeArgs& a,
    uint3 tg, ushort sg, ushort lane, threadgroup float* part) {
  constexpr uint W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1;
  const TfExl3NaxMoeBucket bkt = buckets[tg.y];
  const uint count = bkt.count, b_off = bkt.offset;
  const uint desc_idx = tg.z == 0u ? bkt.expert : (bkt.expert + a.num_experts);
  const device TfExl3NaxMoeExpert* d = desc + desc_idx;
  const device half* x_plane = tg.z == 0u ? X : (X + ulong(a.slots) * a.k);
  device float* s_plane = tg.z == 0u ? sums : (sums + ulong(a.slots) * a.n);

  const uint w0 = 32u * tg.x, K = a.k, k_tiles = K >> 4;
  const uint steps = k_tiles / SK, k_sg = uint(sg) * steps;
  const short2 home = tf_moe_nax_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, sl = start0 & 31u, sr = (32u - sl) & 31u, cmask = 0u - uint(sl != 0u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u);
  const uint s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u);
  const uint s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);

  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const device uchar* r0 = d->trellis + ulong(k_sg) * ks + ulong(2u * tg.x) * ns;
  const bool aligned4 = ((ulong(d->trellis) | ks | ns) & 3u) == 0u;
  const bool live0 = hy < count;
  const uint pair0 = live0 ? bucket_pairs[b_off + hy] : 0u;
  const device half* x0 = x_plane + ulong(pair0) * K + hx + 16u * k_sg;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0);

  if (aligned4) {
    for (uint step = 0u; step < steps; ++step) {
      const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
      x0 += 16u;
      tf_moe_nax_decode_l1<HALVES, IS_MCG, true>(r0, r0 + ns, s0, s1, s2, s3, sl, sr, cmask, right);
      r0 += ks;
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      op.run(left, right, acc);
    }
  } else {
    for (uint step = 0u; step < steps; ++step) {
      const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
      x0 += 16u;
      tf_moe_nax_decode_l1<HALVES, IS_MCG, false>(r0, r0 + ns, s0, s1, s2, s3, sl, sr, cmask, right);
      r0 += ks;
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      op.run(left, right, acc);
    }
  }
  if (live0) {
    const uint b = (uint(sg) * MAX_M + hy) * 32u + hx;
    for (short e = 0; e < 4; ++e) {
      part[b + uint(e)] = acc[e];
      part[b + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = uint(sg); r < count; r += SK) {
    float v = part[r * 32u + lane];
    #pragma unroll
    for (uint o = 1u; o < SK; ++o) v += part[(o * MAX_M + r) * 32u + lane];
    s_plane[ulong(bucket_pairs[b_off + r]) * a.n + w0 + lane] = v;
  }
}

// Direct-L1 Metal 4 NAX routed MoE prefill (MAX_M=32, SK=4, 128 threads, zero smem, zero inner barriers).
template <uint HALVES, bool IS_MCG>
inline void tf_exl3_nax_moe_p32_impl(
    const device half* X, const device TfExl3NaxMoeExpert* desc,
    const device TfExl3NaxMoeBucket* buckets, const device uint* bucket_pairs,
    device float* sums, constant TfExl3NaxMoeArgs& a,
    uint3 tg, ushort sg, ushort lane, threadgroup float* part) {
  constexpr uint SK = 4u, W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1;
  const TfExl3NaxMoeBucket bkt = buckets[tg.y];
  const uint count = bkt.count, b_off = bkt.offset;
  const uint desc_idx = tg.z == 0u ? bkt.expert : (bkt.expert + a.num_experts);
  const device TfExl3NaxMoeExpert* d = desc + desc_idx;
  const device half* x_plane = tg.z == 0u ? X : (X + ulong(a.slots) * a.k);
  device float* s_plane = tg.z == 0u ? sums : (sums + ulong(a.slots) * a.n);

  const uint w0 = 32u * tg.x, K = a.k, k_tiles = K >> 4;
  const uint steps = k_tiles / SK, k_sg = uint(sg) * steps;
  const short2 home = tf_moe_nax_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, sl = start0 & 31u, sr = (32u - sl) & 31u, cmask = 0u - uint(sl != 0u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u);
  const uint s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u);
  const uint s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);

  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const device uchar* r0 = d->trellis + ulong(k_sg) * ks + ulong(2u * tg.x) * ns;
  const bool aligned4 = ((ulong(d->trellis) | ks | ns) & 3u) == 0u;
  const bool has_hi = count > 16u;
  const bool live0 = hy < count, live1 = (hy + 8u) < count;
  const bool live2 = (hy + 16u) < count, live3 = (hy + 24u) < count;
  const device half* x0 = x_plane + ulong(live0 ? bucket_pairs[b_off + hy] : 0u) * K + hx + 16u * k_sg;
  const device half* x1 = x_plane + ulong(live1 ? bucket_pairs[b_off + hy + 8u] : 0u) * K + hx + 16u * k_sg;
  const device half* x2 = x_plane + ulong(live2 ? bucket_pairs[b_off + hy + 16u] : 0u) * K + hx + 16u * k_sg;
  const device half* x3 = x_plane + ulong(live3 ? bucket_pairs[b_off + hy + 24u] : 0u) * K + hx + 16u * k_sg;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }

  for (uint step = 0u; step < steps; ++step) {
    if (aligned4) tf_moe_nax_decode_l1<HALVES, IS_MCG, true>(r0, r0 + ns, s0, s1, s2, s3, sl, sr, cmask, right);
    else tf_moe_nax_decode_l1<HALVES, IS_MCG, false>(r0, r0 + ns, s0, s1, s2, s3, sl, sr, cmask, right);
    r0 += ks;
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    const half4 lx1 = live1 ? *(const device half4*)x1 : half4(half(0.0));
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    op.run(left, right, acc0);
    if (has_hi) {
      const half4 lx2 = live2 ? *(const device half4*)x2 : half4(half(0.0));
      const half4 lx3 = live3 ? *(const device half4*)x3 : half4(half(0.0));
      left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
      left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
      op.run(left, right, acc1);
    }
    x0 += 16u; x1 += 16u; x2 += 16u; x3 += 16u;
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
      #pragma unroll
      for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
      s_plane[ulong(bucket_pairs[b_off + row_off + r]) * a.n + w0 + lane] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };
  flush8(live0, 0u, min(8u, count), false, 0);
  if (count > 8u) flush8(live1, 8u, min(8u, count - 8u), false, 4);
  if (count > 16u) flush8(live2, 16u, min(8u, count - 16u), true, 0);
  if (count > 24u) flush8(live3, 24u, count - 24u, true, 4);
}

#define TF_EXL3_NAX_MOE_SET(NAME, H, MCG) \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_nax_moe_##NAME##_gu_m4(const device half* X [[buffer(0)]], const device TfExl3NaxMoeExpert* d [[buffer(1)]], const device TfExl3NaxMoeBucket* b [[buffer(2)]], const device uint* bp [[buffer(3)]], device float* s [[buffer(4)]], constant TfExl3NaxMoeArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup float pt[8u*4u*32u]; tf_exl3_nax_moe_small_impl<(H),(MCG),8u,4u>(X,d,b,bp,s,a,tg,sg,ln,pt); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_nax_moe_##NAME##_dn_m4(const device half* X [[buffer(0)]], const device TfExl3NaxMoeExpert* d [[buffer(1)]], const device TfExl3NaxMoeBucket* b [[buffer(2)]], const device uint* bp [[buffer(3)]], device float* s [[buffer(4)]], constant TfExl3NaxMoeArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup float pt[4u*4u*32u]; tf_exl3_nax_moe_small_impl<(H),(MCG),4u,4u>(X,d,b,bp,s,a,tg,sg,ln,pt); } \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_nax_moe_##NAME##_gu_m8(const device half* X [[buffer(0)]], const device TfExl3NaxMoeExpert* d [[buffer(1)]], const device TfExl3NaxMoeBucket* b [[buffer(2)]], const device uint* bp [[buffer(3)]], device float* s [[buffer(4)]], constant TfExl3NaxMoeArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup float pt[8u*8u*32u]; tf_exl3_nax_moe_small_impl<(H),(MCG),8u,8u>(X,d,b,bp,s,a,tg,sg,ln,pt); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_nax_moe_##NAME##_dn_m8(const device half* X [[buffer(0)]], const device TfExl3NaxMoeExpert* d [[buffer(1)]], const device TfExl3NaxMoeBucket* b [[buffer(2)]], const device uint* bp [[buffer(3)]], device float* s [[buffer(4)]], constant TfExl3NaxMoeArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup float pt[4u*8u*32u]; tf_exl3_nax_moe_small_impl<(H),(MCG),4u,8u>(X,d,b,bp,s,a,tg,sg,ln,pt); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_nax_moe_##NAME##_p32(const device half* X [[buffer(0)]], const device TfExl3NaxMoeExpert* d [[buffer(1)]], const device TfExl3NaxMoeBucket* b [[buffer(2)]], const device uint* bp [[buffer(3)]], device float* s [[buffer(4)]], constant TfExl3NaxMoeArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup float pt[4u*8u*32u]; tf_exl3_nax_moe_p32_impl<(H),(MCG)>(X,d,b,bp,s,a,tg,sg,ln,pt); }

TF_EXL3_NAX_MOE_SET(mul1_5, 5u, false)
TF_EXL3_NAX_MOE_SET(mul1_6, 6u, false)
TF_EXL3_NAX_MOE_SET(mcg_6,  6u, true)
TF_EXL3_NAX_MOE_SET(mul1_7, 7u, false)
TF_EXL3_NAX_MOE_SET(mul1_8, 8u, false)
TF_EXL3_NAX_MOE_SET(mcg_8,  8u, true)
#undef TF_EXL3_NAX_MOE_SET
#endif
