// Entropy-coded MXFP4 and FP8 weights decoded bit for bit in registers: a strip's 32 lanes share one word stream.
#include <metal_stdlib>
using namespace metal;

#ifndef TF_CTL
#define TF_CTL 0
#endif

// Rows of 32-code groups: lane chains * o + c of a strip reads groups c, c + chains, ... of its output o.
struct EwdArgs {
  uint rows, groups, chains, blocks;
};

// A lane's place in the stream: the two words in hand, its next bit, and the cursor every lane holds alike.
struct EwdLane {
  uint a, b, bit, at;
};

inline EwdLane ewd_open(device const uint* words, uint at, uint lane) {
  return EwdLane{words[at + lane], words[at + 32u + lane], 0u, at + 64u};
}

// The lane's next 32 bits. Lanes past their first word take the stream's next words, one each, in lane order.
inline uint ewd_window(thread EwdLane& s, device const uint* words, uint below) {
  const bool spent = s.bit > 31u;
  const uint asks = uint(ulong(simd_vote::vote_t(simd_ballot(spent))));
  const uint next = words[s.at + (TF_CTL == 1 ? 0u : popcount(asks & below))];
  s.at += popcount(asks);
  s.a = select(s.a, s.b, spent);
  s.b = select(s.b, next, spent);
  s.bit &= 31u;
  return (s.a >> s.bit) | ((s.b << 1u) << (s.bit ^ 31u));
}

// Four symbols of at most 8 bits: an entry's low five bits are its code's length, the rest its value in place.
inline uint4 ewd_four(thread EwdLane& s, device const uint* words, constant uint* table, uint below) {
  uint w = ewd_window(s, words, below);
  uint4 e;
  for (uint i = 0; i < 4; ++i) {
    e[i] = table[w & 255u];
    w >>= e[i] & 31u;
  }
  s.bit += (e[0] + e[1] + e[2] + e[3]) & 63u;
  return e;
}

// Weights 8q .. 8q + 7 of an MXFP4 group as four half2 of value / 2^14, k3_fp4_pair's bits; the signs are stored.
inline uint4 ewd_mxfp4_eight(uint4 e, uint signs, uint q) {
  const uint4 at = 4u * q + uint4(0, 1, 2, 3) + (TF_CTL == 2 ? 1u : 0u);
  return (e & 0x0E000E00u) | ((uint4(signs) << at) & 0x80008000u);
}

// Sixteen FP8 weights as eight half2 of value / 256: exponent pairs of up to 10 bits, signs and mantissas stored.
inline void ewd_fp8_sixteen(thread EwdLane& s, device const uint* words, constant uint* table, uint lane, uint below,
                            thread uint (&f)[8]) {
  const uint raw[2] = {words[s.at + lane], words[s.at + 32u + lane]};
  s.at += 64u;
  for (uint j = 0; j < 8; j += 3) {
    uint w = ewd_window(s, words, below), used = 0;
    for (uint i = j; i < min(j + 3u, 8u); ++i) {
      const uint e = table[w & 1023u], r = raw[TF_CTL == 2 ? 1 - i / 4 : i / 4], k = i % 4;
      w >>= e & 31u;
      used += e;
      f[i] = (e & 0x3C003C00u) | (rotate(r, 3u * k) & 0x03800380u) | (rotate(r, 2u + k) & 0x80008000u);
    }
    s.bit += used & 63u;
  }
}

inline float ewd_step(float x, float w, float acc) {
  const float r = fma(x, w, acc);
  return TF_CTL == 3 ? float(half(r)) : r;
}

#define EWD_STREAM                                                                              \
  device const uint* words [[buffer(0)]], device const uint* starts [[buffer(1)]],              \
      constant uint* table [[buffer(2)]], constant EwdArgs& a [[buffer(3)]],                    \
      uint strip [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]

// y [rows] = W x, x [K] bf16, summed as k3_xp_chains sums: 32 codes from zero, an fma by the scale, then the tree.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ewd_mxfp4_rows(
    EWD_STREAM, device const bfloat* x [[buffer(4)]], device float* y [[buffer(5)]]) {
  const uint below = (1u << lane) - 1u, outs = 32u / a.chains, c = lane % a.chains;
  const uint first = strip * a.blocks * outs, last = min(first + a.blocks * outs, a.rows);
  EwdLane s = ewd_open(words, starts[strip], lane);
  uint4 scales = 0u;
  uint n = 0;
  for (uint o = first; o < last; o += outs) {
    float acc = 0.0f;
    for (uint t = 0; t < a.groups / a.chains; ++t, ++n) {
      const uint signs = words[s.at + lane];
      s.at += 32u;
      scales = scales.yzwx;
      if (n % 4 == 0) scales = ewd_four(s, words, table + 256, below);
      device const bfloat* xg = x + 32 * (t * a.chains + c);
      float p = 0.0f;
      for (uint q = 0; q < 4; ++q) {
        const uint4 f = ewd_mxfp4_eight(ewd_four(s, words, table, below), signs, q);
        for (uint j = 0; j < 4; ++j) {
          const float2 w = float2(as_type<half2>(f[j]));
          const float2 v = float2(*(device const bfloat2*)(xg + 8 * q + 2 * j));
          p = ewd_step(v.x, w.x, p);
          p = ewd_step(v.y, w.y, p);
        }
      }
      acc = ewd_step(p, as_type<float>(scales.x & 0xFF800000u), acc);
    }
    for (uint m = 1; m < a.chains; m *= 2) acc += simd_shuffle_xor(acc, m);
    if (c == 0) y[o + lane / a.chains] = acc;
  }
  if (TF_CTL == 4 && strip == 0 && lane == 0) y[a.rows] = 1.0f;
}

// y [rows] = W x in tf_dsv41_fp8_part's order: a chain a group, then the pair tree over groups padded to 32 tiles.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ewd_fp8_rows(
    EWD_STREAM, device const uint* x [[buffer(4)]], device float* y [[buffer(5)]],
    device const uchar* scales [[buffer(6)]]) {
  const uint below = (1u << lane) - 1u, outs = 32u / a.chains, c = lane % a.chains;
  const uint first = strip * a.blocks * outs, last = min(first + a.blocks * outs, a.rows);
  EwdLane s = ewd_open(words, starts[strip], lane);
  for (uint o = first; o < last; o += outs) {
    float tile[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint t = 0; t < a.groups / a.chains; ++t) {
      const uint g = t * a.chains + c;
      const float x256 = as_type<float>((uint(scales[(o + lane / a.chains) / 32 * a.groups + g]) + 8u) << 23);
      float acc = 0.0f;
      for (uint h = 0; h < 2; ++h) {
        uint f[8];
        ewd_fp8_sixteen(s, words, table, lane, below, f);
        for (uint j = 0; j < 8; ++j) {
          const float2 w = float2(as_type<half2>(f[j])) * x256;
          const uint v = x[16 * g + 8 * h + j];
          acc = ewd_step(as_type<float>(v << 16), w.x, acc);
          acc = ewd_step(as_type<float>(v & 0xFFFF0000u), w.y, acc);
        }
      }
      for (uint m = 1; m < a.chains; m *= 2) acc += simd_shuffle_xor(acc, m);
      for (uint i = 0; i < outs; ++i) {
        const float root = simd_broadcast(acc, i * a.chains);
        if (lane == t) tile[i] = root;
      }
    }
    for (uint i = 0; i < outs; ++i) {
      float v = tile[i];
      for (uint m = 1; m < 32; m *= 2) v += simd_shuffle_xor(v, m);
      if (lane == i) y[o + i] = v;
    }
  }
  if (TF_CTL == 4 && strip == 0 && lane == 0) y[a.rows] = 1.0f;
}

// The checkpoint's bytes from the fields the row kernels multiply: codes [rows][K / 2] and scales [rows][K / 32].
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ewd_mxfp4_unpack(
    EWD_STREAM, device uint* codes [[buffer(4)]], device uchar* scales [[buffer(5)]]) {
  const uint below = (1u << lane) - 1u, outs = 32u / a.chains, c = lane % a.chains;
  const uint first = strip * a.blocks * outs, last = min(first + a.blocks * outs, a.rows);
  EwdLane s = ewd_open(words, starts[strip], lane);
  uint4 ahead = 0u;
  uint n = 0;
  for (uint o = first; o < last; o += outs)
    for (uint t = 0; t < a.groups / a.chains; ++t, ++n) {
      const uint g = (o + lane / a.chains) * a.groups + t * a.chains + c;
      const uint signs = words[s.at + lane];
      s.at += 32u;
      ahead = ahead.yzwx;
      if (n % 4 == 0) ahead = ewd_four(s, words, table + 256, below);
      for (uint q = 0; q < 4; ++q) {
        const uint4 f = ewd_mxfp4_eight(ewd_four(s, words, table, below), signs, q);
        const uint4 pair = ((f >> 9) & 0x07u) | ((f >> 12) & 0x08u) | ((f >> 21) & 0x70u) | ((f >> 24) & 0x80u);
        codes[4 * g + q] = pair[0] | (pair[1] << 8) | (pair[2] << 16) | (pair[3] << 24);
      }
      scales[g] = uchar((ahead.x >> 23) - 14u);
    }
  if (TF_CTL == 4 && strip == 0 && lane == 0) codes[4 * a.rows * a.groups] = 0u;
}

// The checkpoint's bytes from the fields the row kernels multiply: codes [rows][K].
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ewd_fp8_unpack(
    EWD_STREAM, device uint* codes [[buffer(4)]]) {
  const uint below = (1u << lane) - 1u, outs = 32u / a.chains, c = lane % a.chains;
  const uint first = strip * a.blocks * outs, last = min(first + a.blocks * outs, a.rows);
  EwdLane s = ewd_open(words, starts[strip], lane);
  for (uint o = first; o < last; o += outs)
    for (uint t = 0; t < a.groups / a.chains; ++t) {
      const uint g = (o + lane / a.chains) * a.groups + t * a.chains + c;
      for (uint h = 0; h < 2; ++h) {
        uint f[8];
        ewd_fp8_sixteen(s, words, table, lane, below, f);
        for (uint j = 0; j < 4; ++j) {
          const uint2 v = uint2(f[2 * j], f[2 * j + 1]);
          const uint2 pair = ((v >> 7) & 0x7Fu) | ((v >> 8) & 0x80u) | ((v >> 15) & 0x7F00u) | ((v >> 16) & 0x8000u);
          codes[8 * g + 4 * h + j] = pair.x | (pair.y << 16);
        }
      }
    }
  if (TF_CTL == 4 && strip == 0 && lane == 0) codes[8 * a.rows * a.groups] = 0u;
}
