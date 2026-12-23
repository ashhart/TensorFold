// DeepSeek V4.1 DSpark block attention: zero-barrier L1-streamed 4-key online softmax with bfloat4 FMAs.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

#define TF_DA_D 512u
#define TF_DA_NEG (-1e30f)

struct TfDsparkAttnArgs {
  uint asks, n, heads, window;
  float scale;
  uint pad;
};

struct TfDsparkAttnAsk {
  uint base;
  uint first_mod;
  uint ctx_count;
  uint start_pos;
};

struct TfDaAcc {
  float m;
  float l;
  float4 acc[4];
};

inline void tf_da_unpack(uint4 a, uint4 b, thread float4* x) {
  x[0] = float4(as_type<bfloat4>(a.xy));
  x[1] = float4(as_type<bfloat4>(a.zw));
  x[2] = float4(as_type<bfloat4>(b.xy));
  x[3] = float4(as_type<bfloat4>(b.zw));
}

inline float tf_da_step(float acc, float q, float k) {
  const float r = fma(q, k, acc);
  return TF_CTL == 3 ? float(half(r)) : r;
}

inline float tf_da_dot_u4(thread const float4* q, uint4 a, uint4 b) {
  const float4 x0 = float4(as_type<bfloat4>(a.xy));
  const float4 x1 = float4(as_type<bfloat4>(a.zw));
  const float4 x2 = float4(as_type<bfloat4>(b.xy));
  const float4 x3 = float4(as_type<bfloat4>(b.zw));
  if (TF_CTL == 3) {
    float v = 0.0f;
    const float4 xs[4] = {x0, x1, x2, x3};
    for (uint i = 0u; i < 4u; ++i) {
      v = tf_da_step(v, q[i].x, xs[i].x);
      v = tf_da_step(v, q[i].y, xs[i].y);
      v = tf_da_step(v, q[i].z, xs[i].z);
      v = tf_da_step(v, q[i].w, xs[i].w);
    }
    return v;
  }
  float4 d = q[0] * x0;
  d = fma(q[1], x1, d);
  d = fma(q[2], x2, d);
  d = fma(q[3], x3, d);
  return (d.x + d.y) + (d.z + d.w);
}

inline void tf_da_fma_u4(thread float4* acc, float p, uint4 a, uint4 b) {
  acc[0] = fma(p, float4(as_type<bfloat4>(a.xy)), acc[0]);
  acc[1] = fma(p, float4(as_type<bfloat4>(a.zw)), acc[1]);
  acc[2] = fma(p, float4(as_type<bfloat4>(b.xy)), acc[2]);
  acc[3] = fma(p, float4(as_type<bfloat4>(b.zw)), acc[3]);
}

inline float tf_da_reduce4(float d0, float d1, float d2, float d3, uint lane) {
  const bool b0 = (lane & 1u) != 0u;
  const float a01 = (b0 ? d1 : d0) + simd_shuffle_xor(b0 ? d0 : d1, 1);
  const float a23 = (b0 ? d3 : d2) + simd_shuffle_xor(b0 ? d2 : d3, 1);
  const bool b1 = (lane & 2u) != 0u;
  float w = (b1 ? a23 : a01) + simd_shuffle_xor(b1 ? a01 : a23, 2);
  w += simd_shuffle_xor(w, 4);
  w += simd_shuffle_xor(w, 8);
  w += simd_shuffle_xor(w, 16);
  return w;
}

inline uint tf_da_krow(TfDsparkAttnAsk ask, uint window, uint kt) {
  if (kt < ask.ctx_count) {
    const uint fm = ask.first_mod + kt;
    return ask.base + (fm >= window ? fm - window : fm);
  }
  return ask.base + window + (kt - ask.ctx_count);
}

inline void tf_da_batch4(thread TfDaAcc& s, thread const float4* q, const device uint4* RING,
                         TfDsparkAttnAsk ask, uint window, uint k0, uint kn, float scale, uint lane) {
  uint4 ka[4], kb[4];
  const uint l2 = 2u * lane;
  const uint r0 = tf_da_krow(ask, window, k0);
  ka[0] = RING[ulong(r0) * 64u + l2];
  kb[0] = RING[ulong(r0) * 64u + l2 + 1u];
  const uint r1 = kn > 1u ? tf_da_krow(ask, window, k0 + 1u) : r0;
  ka[1] = kn > 1u ? RING[ulong(r1) * 64u + l2] : ka[0];
  kb[1] = kn > 1u ? RING[ulong(r1) * 64u + l2 + 1u] : kb[0];
  const uint r2 = kn > 2u ? tf_da_krow(ask, window, k0 + 2u) : r0;
  ka[2] = kn > 2u ? RING[ulong(r2) * 64u + l2] : ka[0];
  kb[2] = kn > 2u ? RING[ulong(r2) * 64u + l2 + 1u] : kb[0];
  const uint r3 = kn > 3u ? tf_da_krow(ask, window, k0 + 3u) : r0;
  ka[3] = kn > 3u ? RING[ulong(r3) * 64u + l2] : ka[0];
  kb[3] = kn > 3u ? RING[ulong(r3) * 64u + l2 + 1u] : kb[0];

  const float d0 = tf_da_dot_u4(q, ka[0], kb[0]);
  const float d1 = kn > 1u ? tf_da_dot_u4(q, ka[1], kb[1]) : 0.0f;
  const float d2 = kn > 2u ? tf_da_dot_u4(q, ka[2], kb[2]) : 0.0f;
  const float d3 = kn > 3u ? tf_da_dot_u4(q, ka[3], kb[3]) : 0.0f;

  const float w = tf_da_reduce4(d0, d1, d2, d3, lane) * scale;
  const uint sub = lane & 3u;
  const bool valid = sub < kn && !(TF_CTL == 1 && w != w);
  const float sc = valid ? w : TF_DA_NEG;
  const float mx = simd_max(sc);
  if (mx > s.m) {
    const float a = precise::exp(s.m - mx);
    s.l = s.l * a;
    for (uint i = 0u; i < 4u; ++i) s.acc[i] = s.acc[i] * a;
    s.m = mx;
  }
  const float p = valid ? precise::exp(w - s.m) : 0.0f;
  const float p0 = simd_broadcast(p, 0);
  const float p1 = simd_broadcast(p, 1);
  const float p2 = simd_broadcast(p, 2);
  const float p3 = simd_broadcast(p, 3);
  s.l = s.l + ((p0 + p1) + (p2 + p3));
  tf_da_fma_u4(s.acc, p0, ka[0], kb[0]);
  if (kn > 1u) tf_da_fma_u4(s.acc, p1, ka[1], kb[1]);
  if (kn > 2u) tf_da_fma_u4(s.acc, p2, ka[2], kb[2]);
  if (kn > 3u) tf_da_fma_u4(s.acc, p3, ka[3], kb[3]);
}

[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_attn_dspark_bf16(
    const device uint4* Q [[buffer(0)]],
    const device uint4* RING [[buffer(1)]],
    const device TfDsparkAttnAsk* ASKS [[buffer(2)]],
    const device float* SK [[buffer(3)]],
    const device float* CS [[buffer(4)]],
    device bfloat* O [[buffer(5)]],
    constant TfDsparkAttnArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, j = tg.y;
  if (h >= a.heads || j >= a.asks || sg >= a.n) return;
  const TfDsparkAttnAsk ask = ASKS[j];
  const uint row = j * a.n + sg;
  const uint total_keys = ask.ctx_count + a.n;
  const uint eff_keys = (TF_CTL == 2 && total_keys > 1u) ? (total_keys - 1u) : total_keys;

  float4 q[4];
  const ulong qat = (ulong(row) * a.heads + h) * (TF_DA_D / 8u) + 2u * lane;
  tf_da_unpack(Q[qat], Q[qat + 1u], q);

  TfDaAcc s;
  s.m = TF_DA_NEG;
  s.l = 0.0f;
  for (uint i = 0u; i < 4u; ++i) s.acc[i] = float4(0.0f);

  for (uint k0 = 0u; k0 < eff_keys; k0 += 4u) {
    tf_da_batch4(s, q, RING, ask, a.window, k0, min(4u, eff_keys - k0), a.scale, lane);
  }

  const float sink = SK[h];
  const float top = sink > s.m ? sink : s.m;
  const float af = precise::exp(s.m - top);
  const float e = precise::exp(sink - top);
  const float den = fma(s.l, af, e);
  float4 x[4];
  for (uint i = 0u; i < 4u; ++i) x[i] = (s.acc[i] * af) / den;
  if (lane >= 28u) {
    const device float* cs = CS + ulong(ask.start_pos + sg) * 64u;
    for (uint i = 0u; i < 4u; ++i) {
      const uint pr0 = 8u * (lane - 28u) + 2u * i;
      const float c0 = cs[pr0], s0 = cs[32u + pr0];
      const float c1 = cs[pr0 + 1u], s1 = cs[32u + pr0 + 1u];
      const float ne0 = fma(x[i].x, c0, x[i].y * s0);
      const float no0 = fma(x[i].y, c0, -(x[i].x * s0));
      const float ne1 = fma(x[i].z, c1, x[i].w * s1);
      const float no1 = fma(x[i].w, c1, -(x[i].z * s1));
      x[i] = float4(ne0, no0, ne1, no1);
    }
  }
  device bfloat4* out4 = (device bfloat4*)(O + (ulong(row) * a.heads + h) * TF_DA_D) + 4u * lane;
  out4[0] = bfloat4(x[0]);
  out4[1] = bfloat4(x[1]);
  out4[2] = bfloat4(x[2]);
  out4[3] = bfloat4(x[3]);
  if (TF_CTL == 4 && row == 0u && h == 0u && lane == 0u) O[ulong(a.asks) * a.n * a.heads * TF_DA_D] = bfloat(1.0f);
}
