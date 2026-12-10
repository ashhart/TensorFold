// M5 NAX tensor-unit EXL3 (4bpw mul1) routed expert kernels for GLM-5.3 MoE (256 experts, top-8, unclamped SwiGLU).
// Compiled through frags.source() which inlines ../nax.h.
#include "../nax.h"
#pragma METAL fp contract(off)
using namespace metal;

struct GlmExl3Expert {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride, tile_n_stride;
  uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};

struct GlmExl3GroupArgs {
  uint pairs, cap, experts, gu_tiles, down_tiles, pad;
};

struct GlmExl3RotArgs {
  uint k, pairs, topk, pad;
};

struct GlmExl3MatmulArgs {
  uint k, n, cap, experts;
};

struct GlmExl3SwigluArgs {
  uint inter, pairs, pad0, pad1;
};

struct GlmExl3CombineArgs {
  uint hidden, rows, topk, pad;
};

// Meta u32 buffer layout (300 words):
//   [0..2]  : gu2 indirect dispatch args { inter / 32, nactive, 2 }
//   [4..6]  : down indirect dispatch args { hidden / 32, nactive, 1 }
//   [8..263]: active[nactive] expert IDs
constant constexpr uint GLM_EXL3_META_ACTIVE = 8u;
constant constexpr uint GLM_EXL3_META_DOWN_ARG = 4u;

inline float glm_exl3_scale(const device ushort* p, uint i, uint signs) {
  if (signs) return ((p[i / 16u] >> (i % 16u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void glm_exl3_hadamard(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d *= 2u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

// SWAR half2 mul1 codebook decode: 1024 + (b0+b1+b2+b3) in [1024, 2044] has exact IEEE fp16 bit pattern (0x6400 | sum)!
// Zero int->float/half conversions, 2x FP16 throughput via half2 FMA.
inline half2 glm_exl3_mul1_x2(uint s0, uint s1) {
  const uint x0 = s0 * 0x83DCD12Du;
  const uint x1 = s1 * 0x83DCD12Du;
  const uint p0 = (x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu);
  const uint p1 = (x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu);
  const uint k0 = (p0 & 0xFFFFu) + (p0 >> 16);
  const uint k1 = (p1 & 0xFFFFu) + (p1 >> 16);
  const half2 h = as_type<half2>((0x6400u + k0) | ((0x6400u + k1) << 16));
  const half2 sc = half2(as_type<half>(ushort(0x1EEE)));
  const half2 bi = half2(as_type<half>(ushort(0xC931)));
  return fma(h, sc, bi);
}

// 1. Group up to 256 pairs into 256 expert buckets and build indirect dispatch args for gu2 and down.
[[kernel, max_total_threads_per_threadgroup(256)]] void glm_exl3_group_256(
    const device uint* ids [[buffer(0)]], device uint* counts [[buffer(1)]],
    device uint* members [[buffer(2)]], device uint* meta [[buffer(3)]],
    constant GlmExl3GroupArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint tg_cnt[256];
  threadgroup uint sg_cnt[8];
  atomic_store_explicit(&tg_cnt[t], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t < a.pairs) {
    const uint e = ids[t];
    if (e < a.experts) {
      const uint pos = atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
      if (pos < a.cap) members[ulong(e) * a.cap + pos] = t;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint c = 0u;
  if (t < a.experts) {
    c = min(atomic_load_explicit(&tg_cnt[t], memory_order_relaxed), a.cap);
    counts[t] = c;
  }
  const bool live = c > 0u;
  const uint mask = uint(ulong(simd_vote::vote_t(simd_ballot(live))));
  const uint local_off = popcount(mask & ((1u << lane) - 1u));
  if (lane == 0u) sg_cnt[sg] = popcount(mask);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (live) {
    uint base = 0u;
    for (uint s = 0u; s < sg; ++s) base += sg_cnt[s];
    meta[GLM_EXL3_META_ACTIVE + base + local_off] = t;
  }
  if (t == 0u) {
    uint nactive = 0u;
    for (uint s = 0u; s < 8u; ++s) nactive += sg_cnt[s];
    meta[0] = a.gu_tiles;
    meta[1] = nactive;
    meta[2] = 2u;
    meta[GLM_EXL3_META_DOWN_ARG] = a.down_tiles;
    meta[GLM_EXL3_META_DOWN_ARG + 1u] = nactive;
    meta[GLM_EXL3_META_DOWN_ARG + 2u] = 1u;
  }
}

// 1b. Group up to 8192 prompt pairs (1024 rows x top-8) into 256 expert buckets and emit flat 64-member tiles (expert | tile<<8).
[[kernel, max_total_threads_per_threadgroup(256)]] void glm_exl3_group_prompt(
    const device uint* ids [[buffer(0)]], device uint* counts [[buffer(1)]],
    device uint* members [[buffer(2)]], device uint* meta [[buffer(3)]],
    constant GlmExl3GroupArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint tg_cnt[256];
  threadgroup uint sg_cnt[8];
  atomic_store_explicit(&tg_cnt[t], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint p = t; p < a.pairs; p += 256u) {
    const uint e = ids[p];
    if (e < a.experts) {
      const uint pos = atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
      if (pos < a.cap) members[ulong(e) * a.cap + pos] = p;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint c = 0u;
  if (t < a.experts) {
    c = min(atomic_load_explicit(&tg_cnt[t], memory_order_relaxed), a.cap);
    counts[t] = c;
  }
  const uint ntiles = (c + 63u) >> 6;
  const uint sg_off = simd_prefix_exclusive_sum(ntiles);
  if (lane == 31u) sg_cnt[sg] = sg_off + ntiles;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint base = sg_off;
  for (uint s = 0u; s < sg; ++s) base += sg_cnt[s];
  for (uint ti = 0u; ti < ntiles; ++ti) {
    meta[GLM_EXL3_META_ACTIVE + base + ti] = t | (ti << 8);
  }
  if (t == 0u) {
    uint total_tiles = 0u;
    for (uint s = 0u; s < 8u; ++s) total_tiles += sg_cnt[s];
    meta[0] = a.gu_tiles;
    meta[1] = total_tiles;
    meta[2] = 2u;
    meta[GLM_EXL3_META_DOWN_ARG] = a.down_tiles;
    meta[GLM_EXL3_META_DOWN_ARG + 1u] = total_tiles;
    meta[GLM_EXL3_META_DOWN_ARG + 2u] = 1u;
  }
}

// 2. Rotate fp32 input rows (rounded via bf16 to match EXL3 contract) for both gate (tg.z==0) and up (tg.z==1).
#pragma METAL fp contract(fast)
[[kernel, max_total_threads_per_threadgroup(32)]] void glm_exl3_rotate_in_gu(
    const device float* x [[buffer(0)]], const device uint* ids [[buffer(1)]],
    const device GlmExl3Expert* desc_g [[buffer(2)]], const device GlmExl3Expert* desc_u [[buffer(3)]],
    device half* rot_g [[buffer(4)]], device half* rot_u [[buffer(5)]],
    constant GlmExl3RotArgs& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  const uint base = tg.x * 128u;
  const uint pair = tg.y;
  if (pair >= a.pairs) return;
  const uint x_row = pair / a.topk;
  const uint expert = ids[pair];
  const device GlmExl3Expert* d = (tg.z == 0u ? desc_g : desc_u) + expert;
  device half* dst = (tg.z == 0u ? rot_g : rot_u) + ulong(pair) * a.k + base;
  const device float* src = x + ulong(x_row) * a.k + base;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = float(bfloat(src[lane + 32u * j])) * glm_exl3_scale(d->su, k, d->su_signs);
  }
  glm_exl3_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    dst[lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}
#pragma METAL fp contract(off)

// 3. M5 NAX split-K=8 matmul core for halves==8 (4bpw) mul1 experts.
template <uint SK, bool TILED = false>
inline void glm_exl3_m5_body(
    const device half* X, const device GlmExl3Expert* descriptors,
    const device uint* counts, const device uint* members,
    const device uint* active, device float* sums,
    constant GlmExl3MatmulArgs& a,
    uint2 tg, uint sg, uint lane, threadgroup float* part) {
  const uint entry = active[tg.y];
  const uint expert = TILED ? (entry & 0xFFu) : entry;
  if (expert >= a.experts) return;
  const uint w0 = 32u * tg.x;
  const uint m0 = TILED ? ((entry >> 8) << 4) : 0u;
  const uint total_c = counts[expert];
  const uint count = TILED ? ((total_c > m0) ? min(16u, total_c - m0) : 0u) : total_c;
  if (count == 0u || w0 >= a.n) return;
  const uint K = a.k;
  const device GlmExl3Expert* d = descriptors + expert;
  const uint steps = K / (16u * SK);
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const uint tn0 = w0 / 16u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const ulong mbase = ulong(expert) * a.cap + m0;
  const uint k_sg = sg * steps;
  const device uchar* base0 = d->trellis + ulong(k_sg) * ks + ulong(tn0) * ns;
  const device uchar* base1 = base0 + ns;

  // Static halves == 8 (4bpw) bit-window indices matching exl3_units_maps bit-exact.
  const uint s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  const uint s1 = (s + 1u) & 31u;
  const uint s2 = (s + 2u) & 31u;
  const uint sl = lane & 8u;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();

  auto load_right = [&](const device uint* t0, const device uint* t1) {
    const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
    const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
    const ulong p0 = ((ulong(a0) << 32) | ulong(a1)) << sl;
    const ulong p1 = ((ulong(a1) << 32) | ulong(a2)) << sl;
    const ulong q0 = ((ulong(c0) << 32) | ulong(c1)) << sl;
    const ulong q1 = ((ulong(c1) << 32) | ulong(c2)) << sl;
    const half2 r01 = glm_exl3_mul1_x2(uint(ushort(p0 >> 28u)), uint(ushort(p0 >> 24u)));
    const half2 r23 = glm_exl3_mul1_x2(uint(ushort(p1 >> 28u)), uint(ushort(p1 >> 24u)));
    const half2 r45 = glm_exl3_mul1_x2(uint(ushort(p0 >> 12u)), uint(ushort(p0 >> 8u)));
    const half2 r67 = glm_exl3_mul1_x2(uint(ushort(p1 >> 12u)), uint(ushort(p1 >> 8u)));
    const half2 r89 = glm_exl3_mul1_x2(uint(ushort(q0 >> 28u)), uint(ushort(q0 >> 24u)));
    const half2 rab = glm_exl3_mul1_x2(uint(ushort(q1 >> 28u)), uint(ushort(q1 >> 24u)));
    const half2 rcd = glm_exl3_mul1_x2(uint(ushort(q0 >> 12u)), uint(ushort(q0 >> 8u)));
    const half2 ref = glm_exl3_mul1_x2(uint(ushort(q1 >> 12u)), uint(ushort(q1 >> 8u)));
    right[0] = r01.x; right[1] = r01.y; right[2] = r23.x; right[3] = r23.y;
    right[4] = r45.x; right[5] = r45.y; right[6] = r67.x; right[7] = r67.y;
    right[8] = r89.x; right[9] = r89.y; right[10] = rab.x; right[11] = rab.y;
    right[12] = rcd.x; right[13] = rcd.y; right[14] = ref.x; right[15] = ref.y;
  };

  if (count <= 8u) {
    const bool live0 = hy < count;
    const uint p0 = live0 ? members[mbase + hy] : 0u;
    const device half* x0 = X + ulong(p0) * K + hx + 16u * k_sg;
    const device uchar* r0 = base0;
    const device uchar* r1 = base1;
    auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                              metal::remove_addrspace_t<decltype(right)>, float>();
    TF_UNROLL
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0);
    for (uint step = 0u; step < steps; ++step) {
      const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
      x0 += 16u;
      const device uint* t0 = reinterpret_cast<const device uint*>(r0);
      const device uint* t1 = reinterpret_cast<const device uint*>(r1);
      r0 += ks;
      r1 += ks;
      load_right(t0, t1);
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      op.run(left, right, acc);
    }
    if (SK == 1u) {
      if (live0) {
        device float* dst = sums + ulong(p0) * a.n + w0 + hx;
        *reinterpret_cast<device float4*>(dst) = float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<device float4*>(dst + 16u) = float4(acc[8], acc[9], acc[10], acc[11]);
      }
      return;
    }
    if (live0) {
      const uint base = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) {
        part[base + uint(e)] = acc[e];
        part[base + 16u + uint(e)] = acc[8 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (SK == 8u) {
      if (sg < count) {
        const uint pair = members[mbase + sg];
        float v = part[sg * 32u + lane];
        TF_UNROLL
        for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
        sums[ulong(pair) * a.n + w0 + lane] = v;
      }
    } else {
      for (uint rr = sg; rr < count; rr += SK) {
        const uint pair = members[mbase + rr];
        float v = part[rr * 32u + lane];
        TF_UNROLL
        for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + rr) * 32u + lane];
        sums[ulong(pair) * a.n + w0 + lane] = v;
      }
    }
    return;
  }

  // count in [9, 16]: handle both halves in one pass over the weights.
  const bool live0 = hy < count;
  const bool live1 = (hy + 8u) < count;
  const uint p0 = live0 ? members[mbase + hy] : 0u;
  const uint p1 = live1 ? members[mbase + hy + 8u] : 0u;
  const device half* x0 = X + ulong(p0) * K + hx + 16u * k_sg;
  const device half* x1 = X + ulong(p1) * K + hx + 16u * k_sg;
  const device uchar* r0 = base0;
  const device uchar* r1 = base1;
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  for (uint step = 0u; step < steps; ++step) {
    const half4 z = half4(half(0.0));
    const half4 lx0 = live0 ? *(const device half4*)x0 : z;
    const half4 lx1 = live1 ? *(const device half4*)x1 : z;
    x0 += 16u;
    x1 += 16u;
    const device uint* t0 = reinterpret_cast<const device uint*>(r0);
    const device uint* t1 = reinterpret_cast<const device uint*>(r1);
    r0 += ks;
    r1 += ks;
    load_right(t0, t1);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    op.run(left, right, acc);
  }
  if (SK == 1u) {
    if (live0) {
      device float* dst = sums + ulong(p0) * a.n + w0 + hx;
      *reinterpret_cast<device float4*>(dst) = float4(acc[0], acc[1], acc[2], acc[3]);
      *reinterpret_cast<device float4*>(dst + 16u) = float4(acc[8], acc[9], acc[10], acc[11]);
    }
    if (live1) {
      device float* dst = sums + ulong(p1) * a.n + w0 + hx;
      *reinterpret_cast<device float4*>(dst) = float4(acc[4], acc[5], acc[6], acc[7]);
      *reinterpret_cast<device float4*>(dst + 16u) = float4(acc[12], acc[13], acc[14], acc[15]);
    }
    return;
  }
  const uint n_lo = min(8u, count);
  if (live0) {
    const uint base = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base + uint(e)] = acc[e];
      part[base + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint rr = sg; rr < n_lo; rr += SK) {
    const uint pair = members[mbase + rr];
    float v = part[rr * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + rr) * 32u + lane];
    sums[ulong(pair) * a.n + w0 + lane] = v;
  }
  const uint n_hi = count - 8u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (live1) {
    const uint base = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base + uint(e)] = acc[4 + e];
      part[base + 16u + uint(e)] = acc[12 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint rr = sg; rr < n_hi; rr += SK) {
    const uint pair = members[mbase + 8u + rr];
    float v = part[rr * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + rr) * 32u + lane];
    sums[ulong(pair) * a.n + w0 + lane] = v;
  }
}

// Fused gate + up dispatch: tg.z == 0 runs gate, tg.z == 1 runs up (SK=8, SK=4, SK=1).
[[kernel, max_total_threads_per_threadgroup(256)]] void glm_exl3_matmul_gu2_m5(
    const device half* rot_g [[buffer(0)]], const device half* rot_u [[buffer(1)]],
    const device GlmExl3Expert* desc_g [[buffer(2)]], const device GlmExl3Expert* desc_u [[buffer(3)]],
    const device uint* counts [[buffer(4)]], const device uint* members [[buffer(5)]],
    const device uint* active [[buffer(6)]],
    device float* sums_g [[buffer(7)]], device float* sums_u [[buffer(8)]],
    constant GlmExl3MatmulArgs& a [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  const bool is_up = tg.z != 0u;
  glm_exl3_m5_body<8u>(
      is_up ? rot_u : rot_g, is_up ? desc_u : desc_g, counts, members, active,
      is_up ? sums_u : sums_g, a, tg.xy, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void glm_exl3_matmul_gu2_m5_sk4(
    const device half* rot_g [[buffer(0)]], const device half* rot_u [[buffer(1)]],
    const device GlmExl3Expert* desc_g [[buffer(2)]], const device GlmExl3Expert* desc_u [[buffer(3)]],
    const device uint* counts [[buffer(4)]], const device uint* members [[buffer(5)]],
    const device uint* active [[buffer(6)]],
    device float* sums_g [[buffer(7)]], device float* sums_u [[buffer(8)]],
    constant GlmExl3MatmulArgs& a [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[1024];
  const bool is_up = tg.z != 0u;
  glm_exl3_m5_body<4u>(
      is_up ? rot_u : rot_g, is_up ? desc_u : desc_g, counts, members, active,
      is_up ? sums_u : sums_g, a, tg.xy, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void glm_exl3_matmul_gu2_m5_sk1(
    const device half* rot_g [[buffer(0)]], const device half* rot_u [[buffer(1)]],
    const device GlmExl3Expert* desc_g [[buffer(2)]], const device GlmExl3Expert* desc_u [[buffer(3)]],
    const device uint* counts [[buffer(4)]], const device uint* members [[buffer(5)]],
    const device uint* active [[buffer(6)]],
    device float* sums_g [[buffer(7)]], device float* sums_u [[buffer(8)]],
    constant GlmExl3MatmulArgs& a [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const bool is_up = tg.z != 0u;
  glm_exl3_m5_body<1u, false>(
      is_up ? rot_u : rot_g, is_up ? desc_u : desc_g, counts, members, active,
      is_up ? sums_u : sums_g, a, tg.xy, 0u, lane, nullptr);
}

// 3b. M5 NAX 64-row shared-weight prompt matmul: 4 simdgroups (128 threads) cooperatively decode 4 consecutive K-tiles
// of an expert in parallel into 4 KB threadgroup memory, then each simdgroup multiplies its 16-row slice against all 4 tiles.
inline void glm_exl3_m5_prompt64_body(
    const device half* X, const device GlmExl3Expert* descriptors,
    const device uint* counts, const device uint* members,
    const device uint* active, device float* sums,
    constant GlmExl3MatmulArgs& a,
    uint2 tg, uint sg, uint lane, threadgroup half* W_sh) {
  const uint entry = active[tg.y];
  const uint expert = entry & 0xFFu;
  if (expert >= a.experts) return;
  const uint w0 = 32u * tg.x;
  const uint m0 = (entry >> 8) << 6;
  const uint total_c = counts[expert];
  if (total_c <= m0 || w0 >= a.n) return;
  const uint K = a.k;
  const uint steps = K / 16u;
  const device GlmExl3Expert* d = descriptors + expert;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const uint tn0 = w0 / 16u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);

  const uint m_sg = m0 + sg * 16u;
  const uint cnt_sg = (total_c > m_sg) ? min(16u, total_c - m_sg) : 0u;
  const bool live0 = hy < cnt_sg;
  const bool live1 = (hy + 8u) < cnt_sg;
  const ulong mbase = ulong(expert) * a.cap + m_sg;
  const uint p0 = live0 ? members[mbase + hy] : 0u;
  const uint p1 = live1 ? members[mbase + hy + 8u] : 0u;
  const device half* x0 = X + ulong(p0) * K + hx;
  const device half* x1 = X + ulong(p1) * K + hx;

  const device uchar* r0 = d->trellis + ulong(sg) * ks + ulong(tn0) * ns;
  const device uchar* r1 = r0 + ns;

  const uint s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  const uint s1 = (s + 1u) & 31u;
  const uint s2 = (s + 2u) & 31u;
  const uint sl = lane & 8u;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  threadgroup half* ws = W_sh + (sg * 32u + lane) * 16u;
  const half4 hz = half4(half(0.0));

  for (uint step = 0u; step < steps; step += 4u) {
    // All 4 simdgroups decode 4 consecutive K-tiles in parallel into W_sh[sg][lane][0..15].
    const device uint* t0 = reinterpret_cast<const device uint*>(r0);
    const device uint* t1 = reinterpret_cast<const device uint*>(r1);
    r0 += 4ul * ks;
    r1 += 4ul * ks;
    const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
    const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
    const ulong u0 = ((ulong(a0) << 32) | ulong(a1)) << sl;
    const ulong u1 = ((ulong(a1) << 32) | ulong(a2)) << sl;
    const ulong v0 = ((ulong(c0) << 32) | ulong(c1)) << sl;
    const ulong v1 = ((ulong(c1) << 32) | ulong(c2)) << sl;
    const half2 r01 = glm_exl3_mul1_x2(uint(ushort(u0 >> 28u)), uint(ushort(u0 >> 24u)));
    const half2 r23 = glm_exl3_mul1_x2(uint(ushort(u1 >> 28u)), uint(ushort(u1 >> 24u)));
    const half2 r45 = glm_exl3_mul1_x2(uint(ushort(u0 >> 12u)), uint(ushort(u0 >> 8u)));
    const half2 r67 = glm_exl3_mul1_x2(uint(ushort(u1 >> 12u)), uint(ushort(u1 >> 8u)));
    const half2 r89 = glm_exl3_mul1_x2(uint(ushort(v0 >> 28u)), uint(ushort(v0 >> 24u)));
    const half2 rab = glm_exl3_mul1_x2(uint(ushort(v1 >> 28u)), uint(ushort(v1 >> 24u)));
    const half2 rcd = glm_exl3_mul1_x2(uint(ushort(v0 >> 12u)), uint(ushort(v0 >> 8u)));
    const half2 ref = glm_exl3_mul1_x2(uint(ushort(v1 >> 12u)), uint(ushort(v1 >> 8u)));
    *reinterpret_cast<threadgroup half4*>(ws + 0u) = half4(r01, r23);
    *reinterpret_cast<threadgroup half4*>(ws + 4u) = half4(r45, r67);
    *reinterpret_cast<threadgroup half4*>(ws + 8u) = half4(r89, rab);
    *reinterpret_cast<threadgroup half4*>(ws + 12u) = half4(rcd, ref);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (cnt_sg > 0u) {
      TF_UNROLL
      for (uint u = 0u; u < 4u; ++u) {
        const half4 lx0 = live0 ? *(const device half4*)x0 : hz;
        const half4 lx1 = live1 ? *(const device half4*)x1 : hz;
        x0 += 16u;
        x1 += 16u;
        const threadgroup half* wr = W_sh + (u * 32u + lane) * 16u;
        const half4 wq0 = *reinterpret_cast<const threadgroup half4*>(wr + 0u);
        const half4 wq1 = *reinterpret_cast<const threadgroup half4*>(wr + 4u);
        const half4 wq2 = *reinterpret_cast<const threadgroup half4*>(wr + 8u);
        const half4 wq3 = *reinterpret_cast<const threadgroup half4*>(wr + 12u);
        right[0] = wq0.x; right[1] = wq0.y; right[2] = wq0.z; right[3] = wq0.w;
        right[4] = wq1.x; right[5] = wq1.y; right[6] = wq1.z; right[7] = wq1.w;
        right[8] = wq2.x; right[9] = wq2.y; right[10] = wq2.z; right[11] = wq2.w;
        right[12] = wq3.x; right[13] = wq3.y; right[14] = wq3.z; right[15] = wq3.w;
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        op.run(left, right, acc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (live0) {
    device float* dst = sums + ulong(p0) * a.n + w0 + hx;
    *reinterpret_cast<device float4*>(dst) = float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<device float4*>(dst + 16u) = float4(acc[8], acc[9], acc[10], acc[11]);
  }
  if (live1) {
    device float* dst = sums + ulong(p1) * a.n + w0 + hx;
    *reinterpret_cast<device float4*>(dst) = float4(acc[4], acc[5], acc[6], acc[7]);
    *reinterpret_cast<device float4*>(dst + 16u) = float4(acc[12], acc[13], acc[14], acc[15]);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void glm_exl3_matmul_gu2_m5_prompt(
    const device half* rot_g [[buffer(0)]], const device half* rot_u [[buffer(1)]],
    const device GlmExl3Expert* desc_g [[buffer(2)]], const device GlmExl3Expert* desc_u [[buffer(3)]],
    const device uint* counts [[buffer(4)]], const device uint* members [[buffer(5)]],
    const device uint* active [[buffer(6)]],
    device float* sums_g [[buffer(7)]], device float* sums_u [[buffer(8)]],
    constant GlmExl3MatmulArgs& a [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half W_sh[4 * 32 * 16];
  const bool is_up = tg.z != 0u;
  glm_exl3_m5_prompt64_body(
      is_up ? rot_u : rot_g, is_up ? desc_u : desc_g, counts, members, active,
      is_up ? sums_u : sums_g, a, tg.xy, sg, lane, W_sh);
}

// Down projection: K = 2048, N = 6144 (SK=8, SK=4, SK=1).
[[kernel, max_total_threads_per_threadgroup(256)]] void glm_exl3_matmul_down_m5(
    const device half* rot_d [[buffer(0)]], const device GlmExl3Expert* desc_d [[buffer(1)]],
    const device uint* counts [[buffer(2)]], const device uint* members [[buffer(3)]],
    const device uint* active [[buffer(4)]], device float* sums_d [[buffer(5)]],
    constant GlmExl3MatmulArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  glm_exl3_m5_body<8u>(rot_d, desc_d, counts, members, active, sums_d, a, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void glm_exl3_matmul_down_m5_sk4(
    const device half* rot_d [[buffer(0)]], const device GlmExl3Expert* desc_d [[buffer(1)]],
    const device uint* counts [[buffer(2)]], const device uint* members [[buffer(3)]],
    const device uint* active [[buffer(4)]], device float* sums_d [[buffer(5)]],
    constant GlmExl3MatmulArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[1024];
  glm_exl3_m5_body<4u>(rot_d, desc_d, counts, members, active, sums_d, a, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void glm_exl3_matmul_down_m5_sk1(
    const device half* rot_d [[buffer(0)]], const device GlmExl3Expert* desc_d [[buffer(1)]],
    const device uint* counts [[buffer(2)]], const device uint* members [[buffer(3)]],
    const device uint* active [[buffer(4)]], device float* sums_d [[buffer(5)]],
    constant GlmExl3MatmulArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  glm_exl3_m5_body<1u, false>(rot_d, desc_d, counts, members, active, sums_d, a, tg, 0u, lane, nullptr);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void glm_exl3_matmul_down_m5_prompt(
    const device half* rot_d [[buffer(0)]], const device GlmExl3Expert* desc_d [[buffer(1)]],
    const device uint* counts [[buffer(2)]], const device uint* members [[buffer(3)]],
    const device uint* active [[buffer(4)]], device float* sums_d [[buffer(5)]],
    constant GlmExl3MatmulArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half W_sh[4 * 32 * 16];
  glm_exl3_m5_prompt64_body(rot_d, desc_d, counts, members, active, sums_d, a, tg, sg, lane, W_sh);
}

// 4. Fused gate/up rotate_out + unclamped SwiGLU (via bf16) + down rotate_in.
#pragma METAL fp contract(fast)
inline void glm_exl3_epi_rotate_in(const threadgroup ushort* act_bf, const device ushort* scales,
                                   uint signs, device half* rotated, ulong row_off, uint base, uint lane) {
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = as_type<float>(uint(act_bf[lane + 32u * j]) << 16) * glm_exl3_scale(scales, k, signs);
  }
  glm_exl3_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j)
    rotated[row_off + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
}
#pragma METAL fp contract(off)

[[kernel, max_total_threads_per_threadgroup(64)]] void glm_exl3_swiglu_rot(
    const device float* sums_g [[buffer(0)]], const device float* sums_u [[buffer(1)]],
    const device GlmExl3Expert* desc_g [[buffer(2)]], const device GlmExl3Expert* desc_u [[buffer(3)]],
    const device GlmExl3Expert* desc_d [[buffer(4)]], const device uint* ids [[buffer(5)]],
    device half* rot_d [[buffer(6)]], constant GlmExl3SwigluArgs& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pair = tg.y, base = tg.x * 128u;
  if (pair >= a.pairs) return;
  const uint expert = ids[pair];
  const device GlmExl3Expert* d = (sg == 0u ? desc_g : desc_u) + expert;
  const device float* sums = sg == 0u ? sums_g : sums_u;
  threadgroup float rot[2][128];
  threadgroup ushort act_bf[128];
  float v[4];
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[ulong(pair) * a.inter + base + lane + 32u * j];
  glm_exl3_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    float out_v = (v[j] * 0.08838834764831845f) * glm_exl3_scale(d->sv, n, d->sv_signs);
    if (d->has_bias) out_v += float(d->bias[n]);
    rot[sg][lane + 32u * j] = out_v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = t; c < 128u; c += 64u) {
    const float g = rot[0][c];
    const float u = rot[1][c];
    const bfloat bf = bfloat((g / (1.0f + precise::exp(-g))) * u);
    act_bf[c] = as_type<ushort>(bf);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  const device GlmExl3Expert* dd = desc_d + expert;
  glm_exl3_epi_rotate_in(act_bf, dd->su, dd->su_signs, rot_d, ulong(pair) * a.inter, base, lane);
}

// 5. Fused down rotate_out + top-k weighted combine + shared expert residual -> out.
[[kernel, max_total_threads_per_threadgroup(32)]] void glm_exl3_down_combine(
    const device float* sums_d [[buffer(0)]], const device GlmExl3Expert* desc_d [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device float* wts [[buffer(3)]],
    const device float* shared [[buffer(4)]], device float* out [[buffer(5)]],
    constant GlmExl3CombineArgs& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint base = tg.x * 128u;
  const uint row = tg.y;
  if (row >= a.rows) return;
  const ulong r_off = ulong(row) * a.hidden + base;
  float acc[4];
  for (uint j = 0u; j < 4u; ++j) acc[j] = shared[r_off + lane + 32u * j];
  for (uint k = 0u; k < a.topk; ++k) {
    const uint pair = row * a.topk + k;
    const uint expert = ids[pair];
    const float w = wts[pair];
    const device GlmExl3Expert* d = desc_d + expert;
    const device float* sp = sums_d + ulong(pair) * a.hidden + base;
    float v[4];
    for (uint j = 0u; j < 4u; ++j) v[j] = sp[lane + 32u * j];
    glm_exl3_hadamard(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      const uint n = base + lane + 32u * j;
      float dv = (v[j] * 0.08838834764831845f) * glm_exl3_scale(d->sv, n, d->sv_signs);
      if (d->has_bias) dv += float(d->bias[n]);
      acc[j] = fma(w, dv, acc[j]);
    }
  }
  for (uint j = 0u; j < 4u; ++j) out[r_off + lane + 32u * j] = acc[j];
}
