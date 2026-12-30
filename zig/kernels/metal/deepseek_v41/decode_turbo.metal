// DeepSeek V4.1 M5+ lossless decode turbo: hcPart, LBF11 head, prenorm, combpost.
#include <metal_stdlib>
using namespace metal;

#ifndef TF_CTL
#define TF_CTL 0 // 1: flush non-finite, 2: halve normed stream, 3: fp16 running sum, 4: mutate input, 9: rb=1 reference
#endif

struct TfDtHcArgs { uint dim, rows, iters; float eps, hc_eps, alpha; };

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_hcmix_part_turbo(
    const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]], device float* P [[buffer(2)]],
    constant TfDtHcArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tg.x, ks = tg.y;
  const uint rb = (TF_CTL == 9 || a.rows == 1u) ? 1u : ((a.rows <= 4u) ? 2u : 4u);
  const uint r0 = tg.z * rb, d8 = a.dim >> 3u, per = (d8 + 7u) >> 3u;
  if (r0 >= a.rows || blk >= 7u || ks >= 8u) return;
  const uint rn = min(rb, a.rows - r0);
  const uint lo = ks * per, hi = min(lo + per, d8);
  threadgroup float red[4][4][4];
  if (blk < 6u) {
    const uint m0 = blk * 4u;
    const device float4* f0 = (const device float4*)(FN + ulong(m0) * a.dim);
    const device float4* f1 = (const device float4*)(FN + ulong(m0 + 1u) * a.dim);
    const device float4* f2 = (const device float4*)(FN + ulong(m0 + 2u) * a.dim);
    const device float4* f3 = (const device float4*)(FN + ulong(m0 + 3u) * a.dim);
    float s[4][4] = {};
    for (uint i = lo + sg * 32u + lane; i < hi; i += 128u) {
      const uint j = i * 2u;
      float4 f0a = f0[j], f0b = f0[j + 1u], f1a = f1[j], f1b = f1[j + 1u];
      float4 f2a = f2[j], f2b = f2[j + 1u], f3a = f3[j], f3b = f3[j + 1u];
      if constexpr (TF_CTL == 1) {
        f0a = select(0.0f, f0a, isfinite(f0a)); f0b = select(0.0f, f0b, isfinite(f0b));
        f1a = select(0.0f, f1a, isfinite(f1a)); f1b = select(0.0f, f1b, isfinite(f1b));
        f2a = select(0.0f, f2a, isfinite(f2a)); f2b = select(0.0f, f2b, isfinite(f2b));
        f3a = select(0.0f, f3a, isfinite(f3a)); f3b = select(0.0f, f3b, isfinite(f3b));
      }
      _Pragma("clang loop unroll(full)") for (uint u = 0u; u < 4u; ++u) {
        if (u < rn) {
          const uint4 xv = ((const device uint4*)(X + ulong(r0 + u) * a.dim))[i];
          float4 x0 = float4(float2(as_type<bfloat2>(xv[0])), float2(as_type<bfloat2>(xv[1])));
          float4 x1 = float4(float2(as_type<bfloat2>(xv[2])), float2(as_type<bfloat2>(xv[3])));
          if constexpr (TF_CTL == 1) {
            x0 = select(0.0f, x0, isfinite(x0));
            x1 = select(0.0f, x1, isfinite(x1));
          }
          s[u][0] += dot(x0, f0a) + dot(x1, f0b); s[u][1] += dot(x0, f1a) + dot(x1, f1b);
          s[u][2] += dot(x0, f2a) + dot(x1, f2b); s[u][3] += dot(x0, f3a) + dot(x1, f3b);
          if constexpr (TF_CTL == 3) {
            s[u][0] = float(half(s[u][0])); s[u][1] = float(half(s[u][1]));
            s[u][2] = float(half(s[u][2])); s[u][3] = float(half(s[u][3]));
          }
        }
      }
    }
    _Pragma("clang loop unroll(full)") for (uint u = 0u; u < 4u; ++u) {
      if (u < rn) {
        const float v0 = simd_sum(s[u][0]), v1 = simd_sum(s[u][1]), v2 = simd_sum(s[u][2]), v3 = simd_sum(s[u][3]);
        if (lane == 0u) { red[u][0][sg] = v0; red[u][1][sg] = v1; red[u][2][sg] = v2; red[u][3][sg] = v3; }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u) {
      for (uint u = 0u; u < rn; ++u)
        P[(ulong(r0 + u) * 25u + m0 + lane) * 8u + ks] = (red[u][lane][0] + red[u][lane][1]) + (red[u][lane][2] + red[u][lane][3]);
    }
  } else {
    float sq[4] = {};
    for (uint i = lo + sg * 32u + lane; i < hi; i += 128u) {
      _Pragma("clang loop unroll(full)") for (uint u = 0u; u < 4u; ++u) {
        if (u < rn) {
          const uint4 xv = ((const device uint4*)(X + ulong(r0 + u) * a.dim))[i];
          float4 x0 = float4(float2(as_type<bfloat2>(xv[0])), float2(as_type<bfloat2>(xv[1])));
          float4 x1 = float4(float2(as_type<bfloat2>(xv[2])), float2(as_type<bfloat2>(xv[3])));
          if constexpr (TF_CTL == 1) {
            x0 = select(0.0f, x0, isfinite(x0));
            x1 = select(0.0f, x1, isfinite(x1));
          }
          const float scale = (TF_CTL == 2) ? 0.5f : 1.0f;
          sq[u] += (dot(x0, x0) + dot(x1, x1)) * scale;
          if constexpr (TF_CTL == 3) sq[u] = float(half(sq[u]));
        }
      }
    }
    _Pragma("clang loop unroll(full)") for (uint u = 0u; u < 4u; ++u) {
      if (u < rn) {
        const float v = simd_sum(sq[u]);
        if (lane == 0u) red[u][0][sg] = v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < rn)
      P[(ulong(r0 + lane) * 25u + 24u) * 8u + ks] = (red[lane][0][0] + red[lane][0][1]) + (red[lane][0][2] + red[lane][0][3]);
    if constexpr (TF_CTL == 4) {
      if (r0 == 0u && ks == 0u && sg == 0u && lane == 0u) ((device uint*)X)[0] ^= 1u;
    }
  }
}

struct TfDtLbfArgs { uint K, N, rows, base_pair; };

inline uint4 dt_lbf11_unpack8(uint2 sm2, uint bits24, device const uchar* esc, thread uint& esc_cur, uint base_pair) {
  const uint m7 = bits24 & (bits24 >> 1) & (bits24 >> 2) & 0x00249249u;
  const uint e01 = base_pair + ((bits24 & 0x000007u) << 7) + ((bits24 & 0x000038u) << 20);
  const uint e23 = base_pair + ((bits24 & 0x0001C0u) << 1) + ((bits24 & 0x000E00u) << 14);
  const uint e45 = base_pair + ((bits24 & 0x007000u) >> 5) + ((bits24 & 0x038000u) << 8);
  const uint e67 = base_pair + ((bits24 & 0x1C0000u) >> 11) + ((bits24 & 0xE00000u) << 2);
  uint b01 = ((sm2.x & 0x00800080u) << 8) | (sm2.x & 0x007F007Fu) | e01;
  uint b23 = (sm2.x & 0x80008000u) | ((sm2.x >> 8) & 0x007F007Fu) | e23;
  uint b45 = ((sm2.y & 0x00800080u) << 8) | (sm2.y & 0x007F007Fu) | e45;
  uint b67 = (sm2.y & 0x80008000u) | ((sm2.y >> 8) & 0x007F007Fu) | e67;
  if (simd_any(m7 != 0u)) {
    const uint my_esc = popcount(m7);
    const uint pfx = simd_prefix_exclusive_sum(my_esc);
    uint le = esc_cur + pfx;
    esc_cur += simd_broadcast(pfx + my_esc, 31u);
    if (m7 != 0u) {
      if ((m7 & 0x000001u) != 0u) b01 = (b01 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
      if ((m7 & 0x000008u) != 0u) b01 = (b01 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
      if ((m7 & 0x000040u) != 0u) b23 = (b23 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
      if ((m7 & 0x000200u) != 0u) b23 = (b23 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
      if ((m7 & 0x001000u) != 0u) b45 = (b45 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
      if ((m7 & 0x008000u) != 0u) b45 = (b45 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
      if ((m7 & 0x040000u) != 0u) b67 = (b67 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
      if ((m7 & 0x200000u) != 0u) b67 = (b67 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    }
  }
  return uint4(b01, b23, b45, b67);
}

// 8-SG SW-pipelined lossless LBF11 lm_head GEMV for R=1..8 (exact RB=1,2,4,5,6,8 f32 logits).
template <int RB>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_lbf11_head_8sg(
    device const bfloat* X [[buffer(0)]], device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]], device const uint4* row_esc [[buffer(3)]],
    device float* Y [[buffer(4)]], constant TfDtLbfArgs& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg * 8u + sg;
  if (n >= a.N) return;
  const uint blocks = a.K >> 3u, n_waves = (blocks + 31u) >> 5u;
  device const uchar* wp = data + ulong(n) * ulong(n_waves) * 352ul;
  device const uint4* X4 = (device const uint4*)X;
  const ulong xs4 = ulong(blocks);
  uint esc_cur = row_esc[n].x;
  float acc[RB]; _Pragma("clang loop unroll(full)") for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
  uint2 sm2 = ((device const uint2*)wp)[lane];
  uint b24 = uint(((device const ushort*)(wp + 256u))[lane]) | (uint(wp[320u + lane]) << 16u);
  for (uint wv = 0u; wv < n_waves; ++wv) {
    wp += 352u;
    uint2 sm2_n = sm2; uint b24_n = b24;
    if (wv + 1u < n_waves) {
      sm2_n = ((device const uint2*)wp)[lane];
      b24_n = uint(((device const ushort*)(wp + 256u))[lane]) | (uint(wp[320u + lane]) << 16u);
    }
    const uint4 wv4 = dt_lbf11_unpack8(sm2, b24, esc, esc_cur, a.base_pair);
    const uint b = wv * 32u + lane;
    if (b < blocks) {
      const float4 w0 = float4(as_type<bfloat4>(wv4.xy)), w1 = float4(as_type<bfloat4>(wv4.zw));
      _Pragma("clang loop unroll(full)") for (int r = 0; r < RB; ++r) {
        const uint rr = min(uint(r), a.rows - 1u);
        const uint4 xv = X4[ulong(rr) * xs4 + b];
        acc[r] += dot(float4(as_type<bfloat4>(xv.xy)), w0) + dot(float4(as_type<bfloat4>(xv.zw)), w1);
      }
    }
    sm2 = sm2_n; b24 = b24_n;
  }
  _Pragma("clang loop unroll(full)") for (int r = 0; r < RB; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u && uint(r) < a.rows) Y[ulong(r) * a.N + n] = v;
  }
}

template [[host_name("tf_dsv41_lbf11_head_r1")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<1>) tf_dsv41_lbf11_head_8sg<1>;
template [[host_name("tf_dsv41_lbf11_head_r2")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<2>) tf_dsv41_lbf11_head_8sg<2>;
template [[host_name("tf_dsv41_lbf11_head_r4")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<4>) tf_dsv41_lbf11_head_8sg<4>;
template [[host_name("tf_dsv41_lbf11_head_r5")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<5>) tf_dsv41_lbf11_head_8sg<5>;
template [[host_name("tf_dsv41_lbf11_head_r6")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<6>) tf_dsv41_lbf11_head_8sg<6>;
template [[host_name("tf_dsv41_lbf11_head_r7")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<7>) tf_dsv41_lbf11_head_8sg<7>;
template [[host_name("tf_dsv41_lbf11_head_r8")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<8>) tf_dsv41_lbf11_head_8sg<8>;

// Below, every sum keeps the order of the launch it replaces, one rounding a step.
#pragma clang fp contract(off)

// The replaced launches' sum of squares: 256 chains (every 256th value), the adjacent-lane tree, eight parts in order.
inline float dt_tree(float v) { for (ushort m = 1; m < 32; m *= 2) v += simd_shuffle_xor(v, m); return v; }
inline float dt_parts(float v, threadgroup float* part, uint lane, uint sg) {
  v = dt_tree(v);
  if (lane == 0u && sg < 8u) part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part[0];
  for (uint k = 1u; k < 8u; ++k) tot += part[k];
  return tot;
}
inline float dt_sumsq(const threadgroup float4* hs, threadgroup float* part, uint dim, uint t, uint lane, uint sg) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.0f;
  if (sg < 8u) for (uint i = t; i < dim; i += 256u) { const float y = hs[i >> 2u][i & 3u]; s = s + y * y; }
  return dt_parts(s, part, lane, sg);
}

struct TfDtNormArgs { uint dim, rows; float eps; };
struct TfDtPostArgs { uint dim, rows, topk, per_group; };

inline float dt_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }
inline int dt_log2c(float v) { const uint b = as_type<uint>(v); return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0); }
inline uint dt_e4m3(float a) {
  uint b = as_type<uint>(a); b += 0x7FFFFu + ((b >> 20) & 1u);
  return a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
}
inline float dt_e4m3v(uint c) { return float(as_type<half>(ushort((c & 0x7Fu) << 7))) * 256.0f; }
inline bfloat4 dt_actq4(float4 v) {
  float m = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
  m = max(m, simd_shuffle_xor(m, 1u)); m = max(m, simd_shuffle_xor(m, 2u)); m = max(m, simd_shuffle_xor(m, 4u));
  uint bad = uint(!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w));
  bad |= simd_shuffle_xor(bad, 1u); bad |= simd_shuffle_xor(bad, 2u); bad |= simd_shuffle_xor(bad, 4u);
  if (bad != 0u) return bfloat4(bfloat(NAN));
  const int e = dt_log2c(max(m, 1e-4f) * (1.0f / 448.0f));
  const float inv = dt_pow2(-e), sc = dt_pow2(e); float4 r;
  r.x = dt_e4m3v(dt_e4m3(min(fabs(v.x) * inv, 448.0f))) * sc; r.x = signbit(v.x) ? -r.x : r.x;
  r.y = dt_e4m3v(dt_e4m3(min(fabs(v.y) * inv, 448.0f))) * sc; r.y = signbit(v.y) ? -r.y : r.y;
  r.z = dt_e4m3v(dt_e4m3(min(fabs(v.z) * inv, 448.0f))) * sc; r.z = signbit(v.z) ? -r.z : r.z;
  r.w = dt_e4m3v(dt_e4m3(min(fabs(v.w) * inv, 448.0f))) * sc; r.w = signbit(v.w) ? -r.w : r.w;
  return bfloat4(r);
}

// 1024T bfloat4-vectorized prenorm (the row in threadgroup memory for the ordered sum, dim <= 5120).
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_dsv41_prenorm_turbo(
    const device bfloat* X [[buffer(0)]], const device float* PRE [[buffer(1)]], const device float* Wt [[buffer(2)]],
    device bfloat* H [[buffer(3)]], device bfloat* HN [[buffer(4)]], device bfloat* HQ [[buffer(5)]],
    constant TfDtNormArgs& a [[buffer(6)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (r >= a.rows) return;
  threadgroup float4 hs[1280]; threadgroup float part[8];
  const device bfloat* x = X + ulong(r) * 4u * a.dim; const device float* p = PRE + r * 4u;
  const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
  float4 ys[2];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 2u; ++j) {
    const uint d4 = (j * 1024u + t) * 4u;
    if (d4 < a.dim) {
      const float4 x0 = float4(*(const device bfloat4*)(x + d4)), x1 = float4(*(const device bfloat4*)(x + a.dim + d4));
      const float4 x2 = float4(*(const device bfloat4*)(x + 2u * a.dim + d4)), x3 = float4(*(const device bfloat4*)(x + 3u * a.dim + d4));
      const bfloat4 yb = bfloat4(((p0 * x0 + p1 * x1) + p2 * x2) + p3 * x3);
      *(device bfloat4*)(H + ulong(r) * a.dim + d4) = yb;
      const float4 y = float4(yb); ys[j] = y; hs[d4 >> 2u] = y;
    } else ys[j] = float4(0.0f);
  }
  const float inv = precise::rsqrt(dt_sumsq(hs, part, a.dim, t, lane, sg) / float(a.dim) + a.eps);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 2u; ++j) {
    const uint d4 = (j * 1024u + t) * 4u;
    if (d4 < a.dim) {
      const bfloat4 hn = bfloat4(*(const device float4*)(Wt + d4) * (ys[j] * inv));
      *(device bfloat4*)(HN + ulong(r) * a.dim + d4) = hn; *(device bfloat4*)(HQ + ulong(r) * a.dim + d4) = dt_actq4(float4(hn));
    }
  }
}

// Vectorized bfloat4 combpost: the routed sum by expert group then the group tree, plus shared, then hc_post.
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_combpost_turbo(
    const device bfloat* OUT [[buffer(0)]], const device uint* WHERE [[buffer(1)]], const device float* WTS [[buffer(2)]],
    const device bfloat* SH [[buffer(3)]], device bfloat* B [[buffer(4)]], const device bfloat* RES [[buffer(5)]],
    const device float* POST [[buffer(6)]], const device float* COMB [[buffer(7)]], device bfloat* Y [[buffer(8)]],
    device float* YR [[buffer(9)]], constant TfDtPostArgs& a [[buffer(10)]],
    const device uint* IDS [[buffer(11)]], uint2 g [[thread_position_in_grid]]) {
  const uint d4 = g.x * 4u, r = g.y;
  if (d4 >= a.dim || r >= a.rows) return;
  float4 q[8] = {};
  for (uint k = 0u; k < a.topk; ++k) {
    const uint p = WHERE[r * a.topk + k];
    if (p == 0xFFFFFFFFu) continue;
    const uint w = IDS[r * a.topk + k] / a.per_group;
    q[w] = fma(float4(WTS[r * a.topk + k]), float4(*(const device bfloat4*)(OUT + ulong(p) * a.dim + d4)), q[w]);
  }
  const float4 acc = ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7]));
  const ulong at = ulong(r) * a.dim + d4; *(device float4*)(YR + at) = acc;
  const bfloat4 bv = bfloat4(acc + float4(*(const device bfloat4*)(SH + at))); *(device bfloat4*)(B + at) = bv;
  const float4 b = float4(bv);
  const device bfloat* res = RES + ulong(r) * 4u * a.dim + d4;
  const float4 r0 = float4(*(const device bfloat4*)(res)), r1 = float4(*(const device bfloat4*)(res + a.dim));
  const float4 r2 = float4(*(const device bfloat4*)(res + 2u * a.dim)), r3 = float4(*(const device bfloat4*)(res + 3u * a.dim));
  const device float* c = COMB + r * 16u;
  for (uint k = 0u; k < 4u; ++k) {
    const float4 mm = ((c[k] * r0 + c[4u + k] * r1) + c[8u + k] * r2) + c[12u + k] * r3;
    *(device bfloat4*)(Y + ulong(r) * 4u * a.dim + k * a.dim + d4) = bfloat4(POST[r * 4u + k] * b + mm);
  }
}
