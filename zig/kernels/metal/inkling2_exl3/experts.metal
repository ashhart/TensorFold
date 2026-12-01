// Inkling 2 Mini M3: packed weight decode in registers, BF16 activations, FP32 reductions.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

struct Ink2MatrixArgs { uint k, n, topk, experts; };
struct Ink2DecodeArgs { uint rows, k; };

inline float ink2_e2m1(uint code) {
  const float magnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = magnitude[code & 7u];
  return (code & 8u) ? -v : v;
}

// Exact IEEE-754 bit patterns of all 256 FP8 E4M3 codes (+0, -0, subnormals, normals, NaN at 0x7f/0xff).
constant uint ink2_e4m3_lut[256] = {
  0x00000000u, 0x3b000000u, 0x3b800000u, 0x3bc00000u, 0x3c000000u, 0x3c200000u, 0x3c400000u, 0x3c600000u,
  0x3c800000u, 0x3c900000u, 0x3ca00000u, 0x3cb00000u, 0x3cc00000u, 0x3cd00000u, 0x3ce00000u, 0x3cf00000u,
  0x3d000000u, 0x3d100000u, 0x3d200000u, 0x3d300000u, 0x3d400000u, 0x3d500000u, 0x3d600000u, 0x3d700000u,
  0x3d800000u, 0x3d900000u, 0x3da00000u, 0x3db00000u, 0x3dc00000u, 0x3dd00000u, 0x3de00000u, 0x3df00000u,
  0x3e000000u, 0x3e100000u, 0x3e200000u, 0x3e300000u, 0x3e400000u, 0x3e500000u, 0x3e600000u, 0x3e700000u,
  0x3e800000u, 0x3e900000u, 0x3ea00000u, 0x3eb00000u, 0x3ec00000u, 0x3ed00000u, 0x3ee00000u, 0x3ef00000u,
  0x3f000000u, 0x3f100000u, 0x3f200000u, 0x3f300000u, 0x3f400000u, 0x3f500000u, 0x3f600000u, 0x3f700000u,
  0x3f800000u, 0x3f900000u, 0x3fa00000u, 0x3fb00000u, 0x3fc00000u, 0x3fd00000u, 0x3fe00000u, 0x3ff00000u,
  0x40000000u, 0x40100000u, 0x40200000u, 0x40300000u, 0x40400000u, 0x40500000u, 0x40600000u, 0x40700000u,
  0x40800000u, 0x40900000u, 0x40a00000u, 0x40b00000u, 0x40c00000u, 0x40d00000u, 0x40e00000u, 0x40f00000u,
  0x41000000u, 0x41100000u, 0x41200000u, 0x41300000u, 0x41400000u, 0x41500000u, 0x41600000u, 0x41700000u,
  0x41800000u, 0x41900000u, 0x41a00000u, 0x41b00000u, 0x41c00000u, 0x41d00000u, 0x41e00000u, 0x41f00000u,
  0x42000000u, 0x42100000u, 0x42200000u, 0x42300000u, 0x42400000u, 0x42500000u, 0x42600000u, 0x42700000u,
  0x42800000u, 0x42900000u, 0x42a00000u, 0x42b00000u, 0x42c00000u, 0x42d00000u, 0x42e00000u, 0x42f00000u,
  0x43000000u, 0x43100000u, 0x43200000u, 0x43300000u, 0x43400000u, 0x43500000u, 0x43600000u, 0x43700000u,
  0x43800000u, 0x43900000u, 0x43a00000u, 0x43b00000u, 0x43c00000u, 0x43d00000u, 0x43e00000u, 0x7fc00000u,
  0x80000000u, 0xbb000000u, 0xbb800000u, 0xbbc00000u, 0xbc000000u, 0xbc200000u, 0xbc400000u, 0xbc600000u,
  0xbc800000u, 0xbc900000u, 0xbca00000u, 0xbcb00000u, 0xbcc00000u, 0xbcd00000u, 0xbce00000u, 0xbcf00000u,
  0xbd000000u, 0xbd100000u, 0xbd200000u, 0xbd300000u, 0xbd400000u, 0xbd500000u, 0xbd600000u, 0xbd700000u,
  0xbd800000u, 0xbd900000u, 0xbda00000u, 0xbdb00000u, 0xbdc00000u, 0xbdd00000u, 0xbde00000u, 0xbdf00000u,
  0xbe000000u, 0xbe100000u, 0xbe200000u, 0xbe300000u, 0xbe400000u, 0xbe500000u, 0xbe600000u, 0xbe700000u,
  0xbe800000u, 0xbe900000u, 0xbea00000u, 0xbeb00000u, 0xbec00000u, 0xbed00000u, 0xbee00000u, 0xbef00000u,
  0xbf000000u, 0xbf100000u, 0xbf200000u, 0xbf300000u, 0xbf400000u, 0xbf500000u, 0xbf600000u, 0xbf700000u,
  0xbf800000u, 0xbf900000u, 0xbfa00000u, 0xbfb00000u, 0xbfc00000u, 0xbfd00000u, 0xbfe00000u, 0xbff00000u,
  0xc0000000u, 0xc0100000u, 0xc0200000u, 0xc0300000u, 0xc0400000u, 0xc0500000u, 0xc0600000u, 0xc0700000u,
  0xc0800000u, 0xc0900000u, 0xc0a00000u, 0xc0b00000u, 0xc0c00000u, 0xc0d00000u, 0xc0e00000u, 0xc0f00000u,
  0xc1000000u, 0xc1100000u, 0xc1200000u, 0xc1300000u, 0xc1400000u, 0xc1500000u, 0xc1600000u, 0xc1700000u,
  0xc1800000u, 0xc1900000u, 0xc1a00000u, 0xc1b00000u, 0xc1c00000u, 0xc1d00000u, 0xc1e00000u, 0xc1f00000u,
  0xc2000000u, 0xc2100000u, 0xc2200000u, 0xc2300000u, 0xc2400000u, 0xc2500000u, 0xc2600000u, 0xc2700000u,
  0xc2800000u, 0xc2900000u, 0xc2a00000u, 0xc2b00000u, 0xc2c00000u, 0xc2d00000u, 0xc2e00000u, 0xc2f00000u,
  0xc3000000u, 0xc3100000u, 0xc3200000u, 0xc3300000u, 0xc3400000u, 0xc3500000u, 0xc3600000u, 0xc3700000u,
  0xc3800000u, 0xc3900000u, 0xc3a00000u, 0xc3b00000u, 0xc3c00000u, 0xc3d00000u, 0xc3e00000u, 0x7fc00000u
};

inline float ink2_e4m3_bits(uint code) {
  return as_type<float>(ink2_e4m3_lut[code & 255u]);
}

inline float ink2_e4m3(uint code) {
  return ink2_e4m3_bits(code);
}

// Exact BF16 edge decode for UE8M0 scales < 10 (avoiding FP32 subnormal FTZ) or == 255.
inline bfloat ink2_mx_edge_bf(uint code, uint scale) {
  const float x = ink2_e4m3_bits(code);
  if (scale == 255u) return bfloat((x * 2.0f) * as_type<float>(254u << 23u));
  const uint u = as_type<uint>(x * as_type<float>((scale + 16u) << 23u));
  if ((u & 0x7fffffffu) == 0u || (u & 0x7f800000u) == 0x7f800000u) return as_type<bfloat>(ushort(u >> 16u));
  const uint sign16 = (u >> 16u) & 0x8000u;
  const int e = int((u >> 23u) & 0xffu) - 16;
  if (e >= 1) {
    const uint un = (u & 0x807fffffu) | (uint(e) << 23u);
    return as_type<bfloat>(ushort((un + 0x7fffu + ((un >> 16u) & 1u)) >> 16u));
  }
  const uint shift = uint(17 - e);
  if (shift > 25u) return as_type<bfloat>(ushort(sign16));
  const uint sig = 0x800000u | (u & 0x7fffffu);
  const uint half_bit = 1u << (shift - 1u);
  const uint rem = sig & ((1u << shift) - 1u);
  uint q = sig >> shift;
  if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) q += 1u;
  return as_type<bfloat>(ushort(sign16 | q));
}

// Shiftless UE8M0 + E4M3 ALU decode to BF16, exact across all 65,536 (e4m3, ue8m0) pairs.
inline bfloat ink2_mx_bf(uint code, uint scale) {
  if (scale - 10u < 245u) return bfloat(ink2_e4m3_bits(code) * as_type<float>(scale << 23u));
  return ink2_mx_edge_bf(code, scale);
}

inline float ink2_phi(device const float* amax, device const float* denominator, uint expert) {
  // Loader casts both globals to BF16 before the dequantization operation.
  return precise::divide(float(bfloat(amax[expert])), float(bfloat(denominator[0])));
}

inline float ink2_nv_weight(uchar packed, uint column, uchar scale, float phi) {
  const uint code = (column & 1u) ? uint(packed >> 4u) : uint(packed & 15u);
  const float inner = ink2_e2m1(code) * ink2_e4m3(scale);
  return float(bfloat(inner * phi));
}

inline float ink2_mx_weight(uchar value, uchar scale) {
  return float(ink2_mx_bf(uint(value), uint(scale)));
}

// Four packed bytes as one word, at any byte offset.
inline uint ink2_word(device const uchar* p) {
  return as_type<uint>(uchar4(*(device const packed_uchar4*)p));
}

// E2M1 times two is 0, 1, 2, 3, 4, 6, 8 or 12: one nibble of this word a code.
inline float ink2_e2m1_twice(uint code) {
  const float v = float((0xC8643210u >> (4u * (code & 7u))) & 15u);
  return (code & 8u) ? -v : v;
}

// One simdgroup a dot: lane l sums blocks l, l + 32, ... in column order, then the 32 lanes are summed.
inline float ink2_dot_nv(device const uchar* w, device const uchar* scales,
                         device const bfloat* x, float phi, uint k, uint lane) {
  float sum = 0.0f;
  for (uint b = lane; b < k / 16u; b += 32u) {
    // ink2_nv_weight's inner product, exact in fp32 either way: (2 * e2m1) * (e4m3 / 2).
    const float half_scale = 0.5f * ink2_e4m3(scales[b]);
    const uint lo = ink2_word(w + 8u * b), hi = ink2_word(w + 8u * b + 4u);
    for (uint j = 0; j < 16u; ++j) {
      const uint code = ((j < 8u ? lo : hi) >> (4u * (j & 7u))) & 15u;
      const float weight = float(bfloat(ink2_e2m1_twice(code) * half_scale * phi));
      sum += weight * float(x[16u * b + j]);
    }
  }
  return simd_sum(sum);
}

// As ink2_dot_nv over 32-column MXFP8 blocks.
inline float ink2_dot_mx(device const uchar* w, device const uchar* scales,
                         device const bfloat* x, uint k, uint lane) {
  float sum = 0.0f;
  for (uint b = lane; b < k / 32u; b += 32u) {
    const uint s = uint(scales[b]);
    if (s - 10u < 245u) {
      const float fs = as_type<float>(s << 23u);
      for (uint j = 0; j < 32u; ++j) {
        const uint c = 32u * b + j;
        sum += float(bfloat(ink2_e4m3_bits(w[c]) * fs)) * float(x[c]);
      }
    } else {
      for (uint j = 0; j < 32u; ++j) {
        const uint c = 32u * b + j;
        sum += float(ink2_mx_edge_bf(w[c], s)) * float(x[c]);
      }
    }
  }
  return simd_sum(sum);
}

inline float ink2_cap(float x, float cap) {
  return cap * precise::tanh(precise::divide(x, cap));
}

inline bfloat ink2_act(float gate_dot, float up_dot) {
  const float gate = float(bfloat(gate_dot)), up = float(bfloat(up_dot));
  const float left = ink2_cap(gate, 4.0f) * precise::divide(1.0f, 1.0f + precise::exp(-gate));
  // Both GEMM results round before the softcapped SwiGLU; sigmoid uses the rounded gate.
  return bfloat(left * ink2_cap(up, 25.0f));
}

// The four products: threadgroup (x, y) is outputs 8x to 8x + 7 of route pair y, one simdgroup an output.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_nvfp4_gu(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const float* amax [[buffer(3)]],
    device const float* denominator [[buffer(4)]], device const int* ids [[buffer(5)]],
    device bfloat* Y [[buffer(6)]], constant Ink2MatrixArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, group = tg.y;
  if (n >= a.n) return;
  const uint token = group / a.topk, expert = uint(ids[group]);
  const ulong expert_w = ulong(expert) * 2u * a.n * (a.k / 2u);
  const ulong expert_s = ulong(expert) * 2u * a.n * (a.k / 16u);
  const float phi = ink2_phi(amax, denominator, expert);
  const uint gr = 2u * n, ur = gr + 1u;
  const float g = ink2_dot_nv(W + expert_w + ulong(gr) * (a.k / 2u),
                              S + expert_s + ulong(gr) * (a.k / 16u), X + ulong(token) * a.k, phi, a.k, lane);
  const float u = ink2_dot_nv(W + expert_w + ulong(ur) * (a.k / 2u),
                              S + expert_s + ulong(ur) * (a.k / 16u), X + ulong(token) * a.k, phi, a.k, lane);
  if (lane == 0u) Y[ulong(group) * a.n + n] = ink2_act(g, u);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_mxfp8_gu(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const int* ids [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Ink2MatrixArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, group = tg.y;
  if (n >= a.n) return;
  const uint token = group / a.topk, expert = uint(ids[group]);
  const ulong expert_w = ulong(expert) * 2u * a.n * a.k;
  const ulong expert_s = ulong(expert) * 2u * a.n * (a.k / 32u);
  const uint gr = 2u * n, ur = gr + 1u;
  const float g = ink2_dot_mx(W + expert_w + ulong(gr) * a.k,
                              S + expert_s + ulong(gr) * (a.k / 32u), X + ulong(token) * a.k, a.k, lane);
  const float u = ink2_dot_mx(W + expert_w + ulong(ur) * a.k,
                              S + expert_s + ulong(ur) * (a.k / 32u), X + ulong(token) * a.k, a.k, lane);
  if (lane == 0u) Y[ulong(group) * a.n + n] = ink2_act(g, u);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_nvfp4_down(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const float* amax [[buffer(3)]],
    device const float* denominator [[buffer(4)]], device const int* ids [[buffer(5)]],
    device bfloat* Y [[buffer(6)]], constant Ink2MatrixArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, group = tg.y;
  if (n >= a.n) return;
  const uint expert = uint(ids[group]);
  const ulong expert_w = ulong(expert) * a.n * (a.k / 2u);
  const ulong expert_s = ulong(expert) * a.n * (a.k / 16u);
  const float phi = ink2_phi(amax, denominator, expert);
  const float d = ink2_dot_nv(W + expert_w + ulong(n) * (a.k / 2u),
                              S + expert_s + ulong(n) * (a.k / 16u), X + ulong(group) * a.k, phi, a.k, lane);
  if (lane == 0u) Y[ulong(group) * a.n + n] = bfloat(d);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_mxfp8_down(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const int* ids [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Ink2MatrixArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, group = tg.y;
  if (n >= a.n) return;
  const uint expert = uint(ids[group]);
  const ulong expert_w = ulong(expert) * a.n * a.k;
  const ulong expert_s = ulong(expert) * a.n * (a.k / 32u);
  const float d = ink2_dot_mx(W + expert_w + ulong(n) * a.k,
                              S + expert_s + ulong(n) * (a.k / 32u), X + ulong(group) * a.k, a.k, lane);
  if (lane == 0u) Y[ulong(group) * a.n + n] = bfloat(d);
}

// ---- Grouped by expert: the same sums a row as the kernels above, with each weight block decoded once a pass. ----
struct Ink2GroupArgs { uint pairs, experts, cap; };
struct Ink2GroupedArgs { uint k, n, topk, cap; };
#define INK2_PASS 4u

// Expert e's route pairs in pair order: counts[e], then members[e][0 .. counts[e]).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_group(
    device const int* ids [[buffer(0)]], device uint* counts [[buffer(1)]],
    device uint* members [[buffer(2)]], constant Ink2GroupArgs& a [[buffer(3)]],
    uint e [[thread_position_in_grid]]) {
  if (e >= a.experts) return;
  uint n = 0u;
  for (uint p = 0u; p < a.pairs; ++p)
    if (uint(ids[p]) == e) {
      if (n < a.cap) members[e * a.cap + n] = p;
      ++n;
    }
  counts[e] = min(n, a.cap);
}

inline uint ink2_simd_match(uint raw, bool valid, uint nbits) {
  const uint vmask = uint(ulong(simd_vote::vote_t(simd_ballot(valid))));
  uint match = valid ? vmask : 0u;
  for (uint b = 0u; b < nbits; ++b) {
    const uint bm = uint(ulong(simd_vote::vote_t(simd_ballot(valid && (((raw >> b) & 1u) != 0u)))));
    match &= ((raw >> b) & 1u) ? bm : ~bm;
  }
  return match;
}

// Parallel wide grouping for pairs > 256: 8 simdgroups slice pairs and prefix-sum into (counts, members).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_group_wide(
    device const int* ids [[buffer(0)]], device uint* counts [[buffer(1)]],
    device uint* members [[buffer(2)]], constant Ink2GroupArgs& a [[buffer(3)]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint sg_cnt[2048];
  const uint E = a.experts;
  for (uint i = t; i < 8u * E; i += 256u) sg_cnt[i] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint span = (a.pairs + 7u) / 8u;
  const uint lo = min(sg * span, a.pairs);
  const uint hi = min(lo + span, a.pairs);
  const uint below = (1u << lane) - 1u;
  const uint nbits = (E <= 128u) ? 7u : 8u;

  for (uint i0 = lo; i0 < hi; i0 += 32u) {
    const uint i = i0 + lane;
    const uint raw = (i < hi) ? uint(ids[i]) : E;
    const bool valid = (i < hi) && (raw < E);
    const uint match = ink2_simd_match(raw, valid, nbits);
    if (valid && (match & below) == 0u) sg_cnt[sg * E + raw] += popcount(match);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t < E) {
    uint offset = 0u;
    for (uint s = 0u; s < 8u; ++s) {
      const uint c = sg_cnt[s * E + t];
      sg_cnt[s * E + t] = offset;
      offset += c;
    }
    counts[t] = min(offset, a.cap);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i0 = lo; i0 < hi; i0 += 32u) {
    const uint i = i0 + lane;
    const uint raw = (i < hi) ? uint(ids[i]) : E;
    const bool valid = (i < hi) && (raw < E);
    const uint match = ink2_simd_match(raw, valid, nbits);
    const uint rank = popcount(match & below);
    const uint dst_base = valid ? sg_cnt[sg * E + raw] : 0u;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (valid && (match & below) == 0u) sg_cnt[sg * E + raw] = dst_base + popcount(match);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
      const uint pos = dst_base + rank;
      if (pos < a.cap) members[raw * a.cap + pos] = i;
    }
  }
}

// Block b of a packed NVFP4 row as its 16 BF16 weights, each as ink2_dot_nv decodes it.
inline void ink2_nv_block(device const uchar* w, device const uchar* scales, float phi, uint b, thread float* out) {
  const float half_scale = 0.5f * ink2_e4m3(scales[b]);
  const uint lo = ink2_word(w + 8u * b), hi = ink2_word(w + 8u * b + 4u);
  for (uint j = 0; j < 16u; ++j) {
    const uint code = ((j < 8u ? lo : hi) >> (4u * (j & 7u))) & 15u;
    out[j] = float(bfloat(ink2_e2m1_twice(code) * half_scale * phi));
  }
}

// Block b of an MXFP8 row as its 32 BF16 weights, each as ink2_dot_mx decodes it.
inline void ink2_mx_block(device const uchar* w, device const uchar* scales, uint b, thread float* out) {
  const uint s = uint(scales[b]);
  if (s - 10u < 245u) {
    const float fs = as_type<float>(s << 23u);
    for (uint j = 0; j < 32u; ++j) out[j] = float(bfloat(ink2_e4m3_bits(w[32u * b + j]) * fs));
  } else {
    for (uint j = 0; j < 32u; ++j) out[j] = float(ink2_mx_edge_bf(w[32u * b + j], s));
  }
}

// Threadgroup (x, e): outputs 8x to 8x + 7 of expert e for each of its route pairs, four pairs a pass.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_nvfp4_gu_grouped(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const float* amax [[buffer(3)]],
    device const float* denominator [[buffer(4)]], device const uint* counts [[buffer(5)]],
    device const uint* members [[buffer(6)]], device bfloat* Y [[buffer(7)]],
    constant Ink2GroupedArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, expert = tg.y;
  if (n >= a.n) return;
  const uint count = counts[expert];
  if (count == 0u) return;
  const ulong expert_w = ulong(expert) * 2u * a.n * (a.k / 2u);
  const ulong expert_s = ulong(expert) * 2u * a.n * (a.k / 16u);
  const float phi = precise::divide(float(bfloat(amax[expert])), float(bfloat(denominator[0])));
  device const uchar* gate_w = W + expert_w + ulong(2u * n) * (a.k / 2u);
  device const uchar* gate_s = S + expert_s + ulong(2u * n) * (a.k / 16u);
  device const uchar* up_w = gate_w + (a.k / 2u);
  device const uchar* up_s = gate_s + (a.k / 16u);
  for (uint first = 0u; first < count; first += INK2_PASS) {
    uint pair[INK2_PASS];
    device const bfloat* x[INK2_PASS];
    float g[INK2_PASS], u[INK2_PASS];
    for (uint j = 0u; j < INK2_PASS; ++j) {
      pair[j] = members[expert * a.cap + min(first + j, count - 1u)];
      x[j] = X + ulong(pair[j] / a.topk) * a.k;
      g[j] = 0.0f;
      u[j] = 0.0f;
    }
    for (uint b = lane; b < a.k / 16u; b += 32u) {
      float gate[16], up[16];
      ink2_nv_block(gate_w, gate_s, phi, b, gate);
      ink2_nv_block(up_w, up_s, phi, b, up);
      for (uint j = 0u; j < INK2_PASS; ++j)
        for (uint i = 0u; i < 16u; ++i) {
          const float v = float(x[j][16u * b + i]);
          g[j] += gate[i] * v;
          u[j] += up[i] * v;
        }
    }
    for (uint j = 0u; j < INK2_PASS; ++j) {
      const float gs = simd_sum(g[j]), us = simd_sum(u[j]);
      if (lane == 0u && first + j < count) Y[ulong(pair[j]) * a.n + n] = ink2_act(gs, us);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_mxfp8_gu_grouped(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const uint* counts [[buffer(3)]],
    device const uint* members [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    constant Ink2GroupedArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, expert = tg.y;
  if (n >= a.n) return;
  const uint count = counts[expert];
  if (count == 0u) return;
  const ulong expert_w = ulong(expert) * 2u * a.n * a.k;
  const ulong expert_s = ulong(expert) * 2u * a.n * (a.k / 32u);
  device const uchar* gate_w = W + expert_w + ulong(2u * n) * a.k;
  device const uchar* gate_s = S + expert_s + ulong(2u * n) * (a.k / 32u);
  device const uchar* up_w = gate_w + a.k;
  device const uchar* up_s = gate_s + (a.k / 32u);
  for (uint first = 0u; first < count; first += INK2_PASS) {
    uint pair[INK2_PASS];
    device const bfloat* x[INK2_PASS];
    float g[INK2_PASS], u[INK2_PASS];
    for (uint j = 0u; j < INK2_PASS; ++j) {
      pair[j] = members[expert * a.cap + min(first + j, count - 1u)];
      x[j] = X + ulong(pair[j] / a.topk) * a.k;
      g[j] = 0.0f;
      u[j] = 0.0f;
    }
    for (uint b = lane; b < a.k / 32u; b += 32u) {
      float gate[32], up[32];
      ink2_mx_block(gate_w, gate_s, b, gate);
      ink2_mx_block(up_w, up_s, b, up);
      for (uint j = 0u; j < INK2_PASS; ++j)
        for (uint i = 0u; i < 32u; ++i) {
          const float v = float(x[j][32u * b + i]);
          g[j] += gate[i] * v;
          u[j] += up[i] * v;
        }
    }
    for (uint j = 0u; j < INK2_PASS; ++j) {
      const float gs = simd_sum(g[j]), us = simd_sum(u[j]);
      if (lane == 0u && first + j < count) Y[ulong(pair[j]) * a.n + n] = ink2_act(gs, us);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_nvfp4_down_grouped(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const float* amax [[buffer(3)]],
    device const float* denominator [[buffer(4)]], device const uint* counts [[buffer(5)]],
    device const uint* members [[buffer(6)]], device bfloat* Y [[buffer(7)]],
    constant Ink2GroupedArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, expert = tg.y;
  if (n >= a.n) return;
  const uint count = counts[expert];
  if (count == 0u) return;
  const float phi = precise::divide(float(bfloat(amax[expert])), float(bfloat(denominator[0])));
  device const uchar* row_w = W + ulong(expert) * a.n * (a.k / 2u) + ulong(n) * (a.k / 2u);
  device const uchar* row_s = S + ulong(expert) * a.n * (a.k / 16u) + ulong(n) * (a.k / 16u);
  for (uint first = 0u; first < count; first += INK2_PASS) {
    uint pair[INK2_PASS];
    device const bfloat* x[INK2_PASS];
    float d[INK2_PASS];
    for (uint j = 0u; j < INK2_PASS; ++j) {
      pair[j] = members[expert * a.cap + min(first + j, count - 1u)];
      x[j] = X + ulong(pair[j]) * a.k;
      d[j] = 0.0f;
    }
    for (uint b = lane; b < a.k / 16u; b += 32u) {
      float weight[16];
      ink2_nv_block(row_w, row_s, phi, b, weight);
      for (uint j = 0u; j < INK2_PASS; ++j)
        for (uint i = 0u; i < 16u; ++i) d[j] += weight[i] * float(x[j][16u * b + i]);
    }
    for (uint j = 0u; j < INK2_PASS; ++j) {
      const float ds = simd_sum(d[j]);
      if (lane == 0u && first + j < count) Y[ulong(pair[j]) * a.n + n] = bfloat(ds);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_mxfp8_down_grouped(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const uint* counts [[buffer(3)]],
    device const uint* members [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    constant Ink2GroupedArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, expert = tg.y;
  if (n >= a.n) return;
  const uint count = counts[expert];
  if (count == 0u) return;
  device const uchar* row_w = W + ulong(expert) * a.n * a.k + ulong(n) * a.k;
  device const uchar* row_s = S + ulong(expert) * a.n * (a.k / 32u) + ulong(n) * (a.k / 32u);
  for (uint first = 0u; first < count; first += INK2_PASS) {
    uint pair[INK2_PASS];
    device const bfloat* x[INK2_PASS];
    float d[INK2_PASS];
    for (uint j = 0u; j < INK2_PASS; ++j) {
      pair[j] = members[expert * a.cap + min(first + j, count - 1u)];
      x[j] = X + ulong(pair[j]) * a.k;
      d[j] = 0.0f;
    }
    for (uint b = lane; b < a.k / 32u; b += 32u) {
      float weight[32];
      ink2_mx_block(row_w, row_s, b, weight);
      for (uint j = 0u; j < INK2_PASS; ++j)
        for (uint i = 0u; i < 32u; ++i) d[j] += weight[i] * float(x[j][32u * b + i]);
    }
    for (uint j = 0u; j < INK2_PASS; ++j) {
      const float ds = simd_sum(d[j]);
      if (lane == 0u && first + j < count) Y[ulong(pair[j]) * a.n + n] = bfloat(ds);
    }
  }
}

// Weight decode helpers unpack checkpoint bytes and never quantize an activation.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_nvfp4_quantize(
    device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]],
    device const float* amax [[buffer(2)]], device const float* denominator [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Ink2DecodeArgs& a [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint at = group * 32u + lane;
  if (at >= a.rows * a.k) return;
  const uint row = at / a.k, col = at % a.k;
  const float phi = ink2_phi(amax, denominator, 0);
  Y[at] = bfloat(ink2_nv_weight(W[row * (a.k / 2u) + col / 2u], col,
                                S[row * (a.k / 16u) + col / 16u], phi));
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_mxfp8_quantize(
    device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Ink2DecodeArgs& a [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint at = group * 32u + lane;
  if (at >= a.rows * a.k) return;
  const uint row = at / a.k, col = at % a.k;
  Y[at] = ink2_mx_bf(W[at], S[row * (a.k / 32u) + col / 32u]);
}

// Threadgroup (x, y) is outputs 256x to 256x + 255 of token y, one thread an output.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_combine(
    device const bfloat* down [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const float* weights [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant Ink2MatrixArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint n = tg.x * 256u + t, group = tg.y;
  if (n >= a.n) return;
  // Outer expert order, not route-slot order, fixes the reference's accumulation order.
  const uint base = group * a.topk;
  float sum = 0.0f;
  for (uint r = 0; r < a.topk; ++r)
    for (uint slot = 0; slot < a.topk; ++slot) {
      const int id = ids[base + slot];
      uint rank = 0;
      for (uint o = 0; o < a.topk; ++o) rank += (ids[base + o] < id || (ids[base + o] == id && o < slot)) ? 1u : 0u;
      if (rank == r && uint(id) < a.experts) sum += weights[base + slot] * float(down[ulong(base + slot) * a.n + n]);
    }
  Y[ulong(group) * a.n + n] = bfloat(sum);
}
