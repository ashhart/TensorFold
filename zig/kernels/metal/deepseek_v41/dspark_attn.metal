// DeepSeek V4.1 DSpark bidirectional block attention: block rows share 1x ring+block KV load in TG memory.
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

struct TfDaKey {
  uint4 a, b;
};

struct TfDaAcc {
  float m;
  float l;
  float acc[16];
};

inline float tf_da_lo(uint w) { return float(as_type<bfloat2>(w).x); }
inline float tf_da_hi(uint w) { return float(as_type<bfloat2>(w).y); }

inline void tf_da_x16(TfDaKey k, thread float* x) {
  for (uint j = 0; j < 4u; ++j) {
    x[2u * j] = tf_da_lo(k.a[j]);
    x[2u * j + 1u] = tf_da_hi(k.a[j]);
    x[8u + 2u * j] = tf_da_lo(k.b[j]);
    x[8u + 2u * j + 1u] = tf_da_hi(k.b[j]);
  }
}

inline float tf_da_step(float acc, float q, float k) {
  const float r = fma(q, k, acc);
  return TF_CTL == 3 ? float(half(r)) : r;
}

inline float tf_da_dot(thread const float* q, TfDaKey k) {
  float x[16];
  tf_da_x16(k, x);
  float v = 0.0f;
  for (uint i = 0; i < 16u; ++i) v = tf_da_step(v, q[i], x[i]);
  return v;
}

inline float tf_da_reduce2(float v0, float v1, uint lane) {
  const bool b0 = (lane & 1u) != 0u;
  float w = (b0 ? v1 : v0) + simd_shuffle_xor(b0 ? v0 : v1, 1);
  for (uint m = 2u; m < 32u; m <<= 1) w += simd_shuffle_xor(w, m);
  return w;
}

inline void tf_da_update(thread TfDaAcc& s, float sc, thread const float* x) {
  if (TF_CTL == 1 && sc != sc) return;
  float m = s.m;
  if (sc > m) {
    const float a = exp(m - sc);
    s.l = s.l * a;
    for (uint i = 0; i < 16u; ++i) s.acc[i] = s.acc[i] * a;
    s.m = sc;
    m = sc;
  }
  const float p = exp(sc - m);
  s.l = s.l + p;
  for (uint i = 0; i < 16u; ++i) s.acc[i] = fma(p, x[i], s.acc[i]);
}

inline void tf_da_batch(thread TfDaAcc& s, thread const float* q, thread const TfDaKey* k, uint valid, float scale,
                        uint lane) {
  float x0[16], x1[16];
  tf_da_x16(k[0], x0);
  tf_da_x16(k[1], x1);
  float v0 = 0.0f, v1 = 0.0f;
  for (uint i = 0; i < 16u; ++i) {
    v0 = tf_da_step(v0, q[i], x0[i]);
    v1 = tf_da_step(v1, q[i], x1[i]);
  }
  const float w = tf_da_reduce2(v0, v1, lane) * scale;
  const bool mine = ((valid >> (lane & 1u)) & 1u) != 0u;
  if (!simd_any(mine && (w > s.m || (TF_CTL == 1 && w != w)))) {
    const float p = exp(w - s.m);
    if (valid & 1u) {
      const float p0 = simd_broadcast(p, 0);
      s.l = s.l + p0;
      for (uint i = 0; i < 16u; ++i) s.acc[i] = fma(p0, x0[i], s.acc[i]);
    }
    if (valid & 2u) {
      const float p1 = simd_broadcast(p, 1);
      s.l = s.l + p1;
      for (uint i = 0; i < 16u; ++i) s.acc[i] = fma(p1, x1[i], s.acc[i]);
    }
    return;
  }
  if (valid & 1u) tf_da_update(s, simd_broadcast(w, 0), x0);
  if (valid & 2u) tf_da_update(s, simd_broadcast(w, 1), x1);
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
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint4 kbuf[4][64];
  const uint h = tg.x, j = tg.y;
  if (h >= a.heads || j >= a.asks || sg >= a.n) return;
  const TfDsparkAttnAsk ask = ASKS[j];
  const uint row = j * a.n + sg;
  const uint nthreads = 32u * a.n;
  const uint kv_n = (a.pad >> 1u) != 0u ? (a.pad >> 1u) : a.n;
  const uint total_keys = ask.ctx_count + kv_n;
  const uint eff_keys = (TF_CTL == 2 && total_keys > 1u) ? (total_keys - 1u) : total_keys;

  float q[16];
  const ulong qat = (ulong(row) * a.heads + h) * (TF_DA_D / 8u) + 2u * lane;
  tf_da_x16(TfDaKey{Q[qat], Q[qat + 1u]}, q);
  if ((a.pad & 1u) != 0u && lane >= 28u) {
    const device float* cs = CS + ulong(ask.start_pos + sg) * 64u;
    for (uint i = 0u; i < 16u; i += 2u) {
      const uint pr = 8u * (lane - 28u) + i / 2u;
      const float c = cs[pr], sn = cs[32u + pr];
      const float x0 = q[i], x1 = q[i + 1u];
      q[i] = float(bfloat(x0 * c - x1 * sn));
      q[i + 1u] = float(bfloat(x0 * sn + x1 * c));
    }
  }

  TfDaAcc s;
  s.m = TF_DA_NEG;
  s.l = 0.0f;
  for (uint i = 0; i < 16u; ++i) s.acc[i] = 0.0f;

  for (uint k0 = 0; k0 < eff_keys; k0 += 4u) {
    const uint kn = min(4u, eff_keys - k0);
    for (uint idx = tid; idx < kn * 64u; idx += nthreads) {
      const uint u = idx >> 6, w = idx & 63u;
      const uint kt = k0 + u;
      const uint krow = (kt < ask.ctx_count)
          ? (ask.base + ((ask.first_mod + kt) % a.window))
          : (ask.base + a.window + (kt - ask.ctx_count));
      kbuf[u][w] = RING[ulong(krow) * 64u + w];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0; u < kn; u += 2u) {
      TfDaKey kk[2];
      kk[0] = TfDaKey{kbuf[u][2u * lane], kbuf[u][2u * lane + 1u]};
      const bool has1 = (u + 1u) < kn;
      kk[1] = has1 ? TfDaKey{kbuf[u + 1u][2u * lane], kbuf[u + 1u][2u * lane + 1u]} : kk[0];
      tf_da_batch(s, q, kk, has1 ? 3u : 1u, a.scale, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float sink = SK[h];
  const float top = sink > s.m ? sink : s.m;
  const float af = exp(s.m - top);
  const float e = exp(sink - top);
  const float den = fma(s.l, af, e);
  float x[16];
  for (uint i = 0; i < 16u; ++i) x[i] = (s.acc[i] * af) / den;
  if (lane >= 28u) {
    const device float* cs = CS + ulong(ask.start_pos + sg) * 64u;
    for (uint i = 0; i < 16u; i += 2u) {
      const uint pr = 8u * (lane - 28u) + i / 2u;
      const float c = cs[pr], sn = cs[32u + pr];
      const float ne = fma(x[i], c, x[i + 1u] * sn);
      const float no = fma(x[i + 1u], c, -(x[i] * sn));
      x[i] = ne;
      x[i + 1u] = no;
    }
  }
  device bfloat* out = O + (ulong(row) * a.heads + h) * TF_DA_D;
  for (uint i = 0; i < 16u; ++i) out[16u * lane + i] = bfloat(x[i]);
  if (TF_CTL == 4 && row == 0u && h == 0u && lane == 0u) O[ulong(a.asks) * a.n * a.heads * TF_DA_D] = bfloat(1.0f);
}


// 8-SG split-K DSpark attention; a.pad: bit 0 fuse_rope, bits 1..7 kv_n, bit 16 fuse_oq (actq, [G=8][R][8][512]).
inline float tf_da_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }
inline int tf_da_log2c(float v) {
  const uint b = as_type<uint>(v);
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}
inline uint tf_da_e4m3(float a) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  return a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
}
inline float tf_da_e4m3v(uint c) { return float(as_type<half>(ushort((c & 0x7Fu) << 7))) * 256.0f; }

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_attn_dspark_sk8_bf16(
    const device uint4* Q [[buffer(0)]],
    const device uint4* RING [[buffer(1)]],
    const device TfDsparkAttnAsk* ASKS [[buffer(2)]],
    const device float* SK [[buffer(3)]],
    const device float* CS [[buffer(4)]],
    device bfloat* O [[buffer(5)]],
    constant TfDsparkAttnArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint KS = 8u;
  threadgroup float4 sh_acc[KS][32][4];
  threadgroup float sh_m[KS], sh_l[KS];

  const uint h = tg.x, r = tg.y, j = tg.z;
  if (h >= a.heads || r >= a.n || j >= a.asks) return;
  const TfDsparkAttnAsk ask = ASKS[j];
  const uint row = j * a.n + r;
  const uint kv_n_raw = (a.pad >> 1u) & 0x7Fu;
  const uint kv_n = kv_n_raw != 0u ? kv_n_raw : a.n;
  const uint total_keys = ask.ctx_count + kv_n;
  const bool fuse_rope = (a.pad & 1u) != 0u;
  const bool fuse_oq = (a.pad & (1u << 16u)) != 0u;

  float4 q[4];
  const ulong qat = (ulong(row) * a.heads + h) * 64ul + 2u * lane;
  const uint4 qa = Q[qat], qb = Q[qat + 1u];
  q[0] = float4(float2(as_type<bfloat2>(qa.x)), float2(as_type<bfloat2>(qa.y)));
  q[1] = float4(float2(as_type<bfloat2>(qa.z)), float2(as_type<bfloat2>(qa.w)));
  q[2] = float4(float2(as_type<bfloat2>(qb.x)), float2(as_type<bfloat2>(qb.y)));
  q[3] = float4(float2(as_type<bfloat2>(qb.z)), float2(as_type<bfloat2>(qb.w)));

  if (fuse_rope && lane >= 28u) {
    const device float* cs = CS + ulong(ask.start_pos + r) * 64u;
    for (uint v = 0u; v < 4u; ++v) {
      const uint pr0 = 8u * (lane - 28u) + 2u * v;
      const float c0 = cs[pr0], s0 = cs[32u + pr0];
      const float x0 = q[v].x, x1 = q[v].y;
      q[v].x = float(bfloat(x0 * c0 - x1 * s0));
      q[v].y = float(bfloat(x0 * s0 + x1 * c0));
      const uint pr1 = pr0 + 1u;
      const float c1 = cs[pr1], s1 = cs[32u + pr1];
      const float x2 = q[v].z, x3 = q[v].w;
      q[v].z = float(bfloat(x2 * c1 - x3 * s1));
      q[v].w = float(bfloat(x2 * s1 + x3 * c1));
    }
  }

  float4 acc[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  float sm = -1e30f, sl = 0.0f;
  const uint per = (total_keys + KS - 1u) / KS;
  const uint k0 = sg * per;
  const uint k1 = min(k0 + per, total_keys);

  for (uint kt = k0; kt < k1; ++kt) {
    const uint krow = (kt < ask.ctx_count)
        ? (ask.base + ((ask.first_mod + kt) % a.window))
        : (ask.base + a.window + (kt - ask.ctx_count));
    const ulong kat = ulong(krow) * 64ul + 2u * lane;
    const uint4 ka = RING[kat], kb = RING[kat + 1u];
    const float4 x0 = float4(float2(as_type<bfloat2>(ka.x)), float2(as_type<bfloat2>(ka.y)));
    const float4 x1 = float4(float2(as_type<bfloat2>(ka.z)), float2(as_type<bfloat2>(ka.w)));
    const float4 x2 = float4(float2(as_type<bfloat2>(kb.x)), float2(as_type<bfloat2>(kb.y)));
    const float4 x3 = float4(float2(as_type<bfloat2>(kb.z)), float2(as_type<bfloat2>(kb.w)));
    const float sc = simd_sum(dot(q[0], x0) + dot(q[1], x1) + dot(q[2], x2) + dot(q[3], x3)) * a.scale;
    if (sc > sm) {
      const float af = exp(sm - sc);
      sl *= af;
      acc[0] *= af; acc[1] *= af; acc[2] *= af; acc[3] *= af;
      sm = sc;
    }
    const float p = exp(sc - sm);
    sl += p;
    acc[0] = fma(p, x0, acc[0]); acc[1] = fma(p, x1, acc[1]);
    acc[2] = fma(p, x2, acc[2]); acc[3] = fma(p, x3, acc[3]);
  }

  for (uint i = 0u; i < 4u; ++i) sh_acc[sg][lane][i] = acc[i];
  if (lane == 0u) { sh_m[sg] = sm; sh_l[sg] = sl; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;

  const float sink = SK[h];
  float top = sink;
  for (uint s = 0u; s < KS; ++s) if (sh_l[s] > 0.0f) top = max(top, sh_m[s]);
  float den = exp(sink - top);
  float4 tot[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  for (uint s = 0u; s < KS; ++s) {
    if (sh_l[s] <= 0.0f) continue;
    const float w = exp(sh_m[s] - top);
    den = fma(sh_l[s], w, den);
    for (uint i = 0u; i < 4u; ++i) tot[i] = fma(w, sh_acc[s][lane][i], tot[i]);
  }
  const float inv = 1.0f / den;
  for (uint i = 0u; i < 4u; ++i) tot[i] *= inv;

  if (lane >= 28u) {
    const device float* cs = CS + ulong(ask.start_pos + r) * 64u;
    for (uint v = 0u; v < 4u; ++v) {
      const uint pr0 = 8u * (lane - 28u) + 2u * v;
      const float c0 = cs[pr0], s0 = cs[32u + pr0];
      const float a0 = tot[v].x, b0 = tot[v].y;
      tot[v].x = fma(a0, c0, b0 * s0);
      tot[v].y = fma(b0, c0, -(a0 * s0));
      const uint pr1 = pr0 + 1u;
      const float c1 = cs[pr1], s1 = cs[32u + pr1];
      const float a1 = tot[v].z, b1 = tot[v].w;
      tot[v].z = fma(a1, c1, b1 * s1);
      tot[v].w = fma(b1, c1, -(a1 * s1));
    }
  }

  if (!fuse_oq) {
    device bfloat4* out = reinterpret_cast<device bfloat4*>(O + (ulong(row) * a.heads + h) * 512ul) + 4u * lane;
    for (uint i = 0u; i < 4u; ++i) out[i] = bfloat4(tot[i]);
    return;
  }

  // Exact bit-identical bfloat round + 32-element actq (2 adjacent lanes: lane, lane^1) -> [G=8][R][8][512]!
  float x[16];
  float my_amax = 0.0f;
  uint my_bad = 0u;
  for (uint v = 0u; v < 4u; ++v) {
    const float4 bf = float4(bfloat4(tot[v]));
    x[4u * v + 0u] = bf.x; x[4u * v + 1u] = bf.y; x[4u * v + 2u] = bf.z; x[4u * v + 3u] = bf.w;
    my_amax = max(my_amax, max(max(fabs(bf.x), fabs(bf.y)), max(fabs(bf.z), fabs(bf.w))));
    my_bad |= uint(!isfinite(bf.x) || !isfinite(bf.y) || !isfinite(bf.z) || !isfinite(bf.w));
  }
  const float amax = max(my_amax, simd_shuffle_xor(my_amax, 1));
  const bool bad = (my_bad | simd_shuffle_xor(my_bad, 1)) != 0u;
  const int e = tf_da_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
  const float sc_inv = tf_da_pow2(-e);
  const float sc_fwd = tf_da_pow2(e);
  const ulong Rtot = ulong(a.asks) * ulong(a.n);
  const ulong gi = ulong(h >> 3u), hl = ulong(h & 7u);
  device bfloat* out = O + ((gi * Rtot + ulong(row)) * 8ul + hl) * 512ul + 16u * lane;
  for (uint i = 0u; i < 16u; ++i) {
    const float v = x[i];
    const float qv = tf_da_e4m3v(tf_da_e4m3(min(fabs(v) * sc_inv, 448.0f))) * sc_fwd;
    out[i] = bfloat(bad ? NAN : (signbit(v) ? -qv : qv));
  }
}
