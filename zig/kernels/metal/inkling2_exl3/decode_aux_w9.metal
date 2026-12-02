//! High-grid decode auxiliary kernels: GNR, mlp_post, AR, and EXL3 combine (<=4KB TG, 0-ULP).
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant constexpr uint W9_H = 2304u;
constant constexpr uint W9_EXPERTS = 128u;
constant constexpr float W9_EPS = 1e-6f;
constant constexpr float W9_AR_SCALE = 0x1.555556p-6f;
constant constexpr float W9_HAD_SCALE = 0.08838834764831845f;

struct InkW9ArRouterArgs { uint sources, rows, has_rot, signs; };
struct InkW9ConvSeg {
  ulong hist0, raw0, staged0, out0;
  ulong hist1, raw1, staged1, out1;
  uint rows, commit;
};
struct InkW9PostArgs { ulong raw_base; uint width, n_segs, boundary, pad; };
struct InkW9ArArgs { uint sources, queries, rows, pad; };
struct InkW9Exl3Desc {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride, tile_n_stride;
  uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};
struct InkW9CombineArgs { uint rows, topk, hidden, experts; };

inline float w9_sigmoid(float x) {
  const float e = precise::exp(-fabs(x));
  return x < 0.0f ? precise::divide(e, 1.0f + e) : precise::divide(1.0f, 1.0f + e);
}

inline uint w9_order_key(float v) {
  if (v == 0.0f) v = 0.0f;
  const uint b = as_type<uint>(v);
  return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

#pragma METAL fp contract(fast)
inline float w9_exl3_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void w9_hadamard(thread float (&v)[4], uint lane) {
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

inline float w9_epi_term(float v, const device ushort* sv, uint n, uint signs,
                         const device half* bias, uint has_bias) {
  float out = (v * W9_HAD_SCALE) * w9_exl3_scale(sv, n, signs);
  if (has_bias != 0u) out += float(bias[n]);
  return out;
}

inline void w9_rot_in_tg(const threadgroup bfloat* tg_x, const device ushort* su, uint signs,
                         device half* dst, uint base, uint lane) {
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = float(tg_x[k]) * w9_exl3_scale(su, k, signs);
  }
  w9_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j) dst[base + lane + 32u * j] = half(v[j] * W9_HAD_SCALE);
}
#pragma METAL fp contract(off)

inline uint w9_route_order(const device uint* ids, uint topk, uint experts) {
  if (topk == 8u) {
    uint prev = ids[0];
    bool sorted = prev < experts;
    for (uint j = 1u; j < 8u; ++j) {
      const uint cur = ids[j];
      if (cur < prev || cur >= experts) { sorted = false; break; }
      prev = cur;
    }
    if (sorted) return 0x76543210u;
  }
  uint order = 0xffffffffu;
  uint remaining = (1u << topk) - 1u;
  uint shift = 0u;
  while (remaining != 0u) {
    uint expert = experts;
    uint slot = 0u;
    for (uint slots = remaining; slots != 0u; slots &= slots - 1u) {
      const uint j = ctz(slots);
      const uint id = ids[j];
      if (id < expert) { expert = id; slot = j; }
    }
    if (expert == experts) break;
    order ^= (0xfu ^ slot) << shift;
    shift += 4u;
    remaining &= ~(1u << slot);
  }
  return order;
}

inline void w9_pick_top8_tg(const threadgroup float* scores, const device float* bias,
                            device uint* ids, device float* weights, uint row, uint lane) {
  float sc[4], key[4];
  bool lane_nan = false;
  for (uint k = 0u; k < 4u; ++k) {
    const uint e = lane + 32u * k;
    sc[k] = scores[e];
    key[k] = sc[k] + bias[e];
    lane_nan = lane_nan || isnan(key[k]);
  }
  uint picked[8];
  float chosen[8];
  if (!simd_any(lane_nan)) {
    uint okey[4];
    for (uint k = 0u; k < 4u; ++k) okey[k] = w9_order_key(key[k]);
    uint taken = 0u;
    for (uint r = 0u; r < 8u; ++r) {
      uint best = 0u, at = 0xFFFFFFFFu;
      for (uint k = 0u; k < 4u; ++k) {
        if (((taken >> k) & 1u) == 0u && okey[k] > best) { best = okey[k]; at = lane + 32u * k; }
      }
      const uint top = simd_max(best);
      const uint winner = simd_min(best == top ? at : 0xFFFFFFFFu);
      float s = 0.0f;
      if ((winner & 31u) == lane) { const uint k = winner >> 5u; taken |= 1u << k; s = sc[k]; }
      picked[r] = winner;
      chosen[r] = simd_shuffle(s, ushort(winner & 31u));
    }
  } else if (lane == 0u) {
    uint used[4] = { 0u, 0u, 0u, 0u };
    for (uint j = 0u; j < 8u; ++j) {
      uint best = W9_EXPERTS;
      for (uint e = 0u; e < W9_EXPERTS; ++e) {
        if (((used[e >> 5u] >> (e & 31u)) & 1u) == 0u) {
          const float ke = scores[e] + bias[e];
          const float kb = best == W9_EXPERTS ? 0.0f : scores[best] + bias[best];
          if (best == W9_EXPERTS || ke > kb) best = e;
        }
      }
      used[best >> 5u] |= 1u << (best & 31u);
      picked[j] = best;
      chosen[j] = scores[best];
    }
  }
  if (lane == 0u) {
    for (uint j = 1u; j < 8u; ++j) {
      const uint id = picked[j];
      const float score = chosen[j];
      uint k = j;
      while (k > 0u && picked[k - 1u] > id) { picked[k] = picked[k - 1u]; chosen[k] = chosen[k - 1u]; --k; }
      picked[k] = id;
      chosen[k] = score;
    }
    float den = 1e-20f;
    for (uint j = 0u; j < 8u; ++j) den += chosen[j];
    for (uint j = 0u; j < 8u; ++j) {
      ids[row * 8u + j] = picked[j];
      weights[row * 8u + j] = precise::divide(chosen[j], den) * 8.0f;
    }
  }
}

// 1A: 1-launch parallel-source AR + RMSNorm + router + hoisted rot_gu (5.12KB TG, 5x fewer regs, 0-ULP).
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_ink2_w9_ar_norm_router_rot(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float* query [[buffer(2)]], const device bfloat* norm_w [[buffer(3)]],
    const device bfloat* r_weight [[buffer(4)]], const device float* r_bias [[buffer(5)]],
    const device ushort* su_g [[buffer(6)]], const device ushort* su_u [[buffer(7)]],
    device bfloat* mlp_normed [[buffer(8)]], device uint* ids [[buffer(9)]],
    device float* r_weights [[buffer(10)]], device half* rot_g [[buffer(11)]],
    device half* rot_u [[buffer(12)]], constant InkW9ArRouterArgs& a [[buffer(13)]],
    uint t [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.sources == 0u || a.sources > 5u) return;
  alignas(8) threadgroup bfloat tg_x[W9_H];
  threadgroup float tg_buf[W9_EXPERTS];
  threadgroup float* red = tg_buf;
  threadgroup float* means = tg_buf + 40u;
  threadgroup float* w_ar = tg_buf + 45u;
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * W9_H;
  const device float* partial = all_partial + size_t(row) * W9_H;
  // All 4 groups of 256 threads compute sources 0..min(3,sources-1) in parallel (only 9 regs/thread).
  const uint s_grp = t >> 8u;
  const uint lt = t & 255u;
  const uint lsg = sg & 7u;
  float val[9];
  if (s_grp < a.sources) {
    float ss = 0.0f;
    const bool is_part = (s_grp + 1u == a.sources);
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = lt + k * 256u;
      const float v = is_part ? partial[d] : float(blocks[size_t(s_grp) * W9_H + d]);
      val[k] = v;
      ss += v * v;
    }
    const float r = simd_sum(ss);
    if (lane == 0u) red[s_grp * 8u + lsg] = r;
  }
  float val4[9];
  if (a.sources == 5u && s_grp == 0u) {
    float ss4 = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const float v = partial[lt + k * 256u];
      val4[k] = v;
      ss4 += v * v;
    }
    const float r4 = simd_sum(ss4);
    if (lane == 0u) red[4u * 8u + lsg] = r4;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < a.sources) {
    float ss = 0.0f;
    for (uint j = 0u; j < 8u; ++j) ss += red[t * 8u + j];
    means[t] = precise::rsqrt(precise::divide(ss, 2304.0f) + W9_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_grp < a.sources) {
    const float m = means[s_grp];
    float dt = 0.0f;
    for (uint k = 0u; k < 9u; ++k) dt += query[lt + k * 256u] * (val[k] * m);
    const float r = simd_sum(dt);
    if (lane == 0u) red[s_grp * 8u + lsg] = r;
  }
  if (a.sources == 5u && s_grp == 0u) {
    const float m = means[4u];
    float dt = 0.0f;
    for (uint k = 0u; k < 9u; ++k) dt += query[lt + k * 256u] * (val4[k] * m);
    const float r = simd_sum(dt);
    if (lane == 0u) red[4u * 8u + lsg] = r;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float peak = -INFINITY;
    for (uint s = 0u; s < a.sources; ++s) {
      float dot_s = 0.0f;
      for (uint j = 0u; j < 8u; ++j) dot_s += red[s * 8u + j];
      w_ar[s] = dot_s * W9_AR_SCALE;
      peak = max(peak, w_ar[s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < a.sources; ++s) { w_ar[s] = precise::exp(w_ar[s] - peak); den += w_ar[s]; }
    for (uint s = 0u; s < a.sources; ++s) w_ar[s] = precise::divide(w_ar[s], den);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_grp == 0u) {
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = lt + k * 256u;
      float acc = w_ar[0] * (val[k] * means[0]);
      for (uint s = 1u; s + 1u < a.sources; ++s) acc += w_ar[s] * (float(blocks[size_t(s) * W9_H + d]) * means[s]);
      if (a.sources > 1u) {
        const float pv = (a.sources == 5u) ? val4[k] : partial[d];
        acc += w_ar[a.sources - 1u] * (pv * means[a.sources - 1u]);
      }
      val[k] = acc;
      ss = fma(acc, acc, ss);
    }
    const float r = simd_sum(ss);
    if (lane == 0u) red[lsg] = r;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_grp == 0u) {
    float total = 0.0f;
    for (uint s = 0u; s < 8u; ++s) total += red[s];
    const float inv = precise::rsqrt(precise::divide(total, 2304.0f) + W9_EPS);
    device bfloat* out_row = mlp_normed + size_t(row) * W9_H;
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = lt + k * 256u;
      const bfloat nv = bfloat(float(norm_w[d]) * (val[k] * inv));
      tg_x[d] = nv;
      if (a.has_rot == 0u) out_row[d] = nv;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.has_rot != 0u) {
    if (sg < 18u) w9_rot_in_tg(tg_x, su_g, a.signs, rot_g + size_t(row) * W9_H, sg * 128u, lane);
    if (sg >= 14u) w9_rot_in_tg(tg_x, su_u, a.signs, rot_u + size_t(row) * W9_H, (sg - 14u) * 128u, lane);
  }
  const uint e0 = sg, e1 = sg + 32u, e2 = sg + 64u, e3 = sg + 96u;
  const device bfloat* w0 = r_weight + size_t(e0) * W9_H;
  const device bfloat* w1 = r_weight + size_t(e1) * W9_H;
  const device bfloat* w2 = r_weight + size_t(e2) * W9_H;
  const device bfloat* w3 = r_weight + size_t(e3) * W9_H;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint i = 8u * lane; i < W9_H; i += 256u) {
    const float4 v0 = float4(*(const threadgroup bfloat4*)(tg_x + i));
    const float4 v1 = float4(*(const threadgroup bfloat4*)(tg_x + i + 4u));
    acc0 += dot(float4(*(const device bfloat4*)(w0 + i)), v0) + dot(float4(*(const device bfloat4*)(w0 + i + 4u)), v1);
    acc1 += dot(float4(*(const device bfloat4*)(w1 + i)), v0) + dot(float4(*(const device bfloat4*)(w1 + i + 4u)), v1);
    acc2 += dot(float4(*(const device bfloat4*)(w2 + i)), v0) + dot(float4(*(const device bfloat4*)(w2 + i + 4u)), v1);
    acc3 += dot(float4(*(const device bfloat4*)(w3 + i)), v0) + dot(float4(*(const device bfloat4*)(w3 + i + 4u)), v1);
  }
  const float s0 = simd_sum(acc0), s1 = simd_sum(acc1), s2 = simd_sum(acc2), s3 = simd_sum(acc3);
  if (lane == 0u) {
    tg_buf[e0] = w9_sigmoid(s0);
    tg_buf[e1] = w9_sigmoid(s1);
    tg_buf[e2] = w9_sigmoid(s2);
    tg_buf[e3] = w9_sigmoid(s3);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) w9_pick_top8_tg(tg_buf, r_bias, ids, r_weights, row, lane);
}

// 1B: High-grid 32-thr bfloat4-weight stage_conv_mlp_partial (72*n_segs TGs, 0 B TG, 0-ULP).
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_w9_stage_conv_mlp_partial(
    const device InkW9ConvSeg* segs [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device float* partial [[buffer(2)]], device bfloat* p_out [[buffer(3)]],
    constant InkW9PostArgs& a [[buffer(4)]], uint2 tid [[thread_position_in_grid]]) {
  const uint c = tid.x;
  if (c >= a.width || tid.y >= a.n_segs) return;
  const device InkW9ConvSeg& seg = segs[tid.y];
  device bfloat* hist = (device bfloat*)seg.hist0;
  const device bfloat* raw = (const device bfloat*)seg.raw0;
  device bfloat* staged = (device bfloat*)seg.staged0;
  const size_t w = a.width;
  const size_t base = size_t((seg.raw0 - a.raw_base) >> 1u);
  bfloat t0 = hist[c], t1 = hist[w + c], t2 = hist[2u * w + c];
  staged[c] = t0;
  staged[w + c] = t1;
  staged[2u * w + c] = t2;
  const float4 ww = float4(*(const device bfloat4*)(weight + c * 4u));
  const float norm = precise::sqrt(5.0f);
  for (uint r = 0u; r < seg.rows; ++r) {
    const bfloat t3 = raw[size_t(r) * w + c];
    staged[size_t(3u + r) * w + c] = t3;
    float sum = float(t3);
    sum += ww.x * float(t0);
    sum += ww.y * float(t1);
    sum += ww.z * float(t2);
    sum += ww.w * float(t3);
    const bfloat conv_bf = bfloat(precise::divide(sum, norm));
    const size_t idx = base + size_t(r) * w + c;
    p_out[idx] = bfloat(partial[idx] + float(conv_bf));
    t0 = t1; t1 = t2; t2 = t3;
  }
  if (seg.commit != 0u) {
    hist[c] = t0;
    hist[w + c] = t1;
    hist[2u * w + c] = t2;
  }
}

// 1C: Single-read AR source stats (specialized Q=1 vs Q=3, 1 barrier, 100 B TG) + 32-thr high-grid mix.
template <typename P>
inline void w9_ar_src_t(
    const device bfloat* all_blocks, const device P* all_partial,
    const device float* queries, device float2* cells,
    constant InkW9ArArgs& a, uint t, uint2 tg, uint lane,
    threadgroup float* red, threadgroup float* mean_s) {
  const uint s = tg.x, row = tg.y;
  if (s >= a.sources || row >= a.rows || a.sources > 5u) return;
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * W9_H;
  const device P* partial = all_partial + size_t(row) * W9_H;
  float val[9];
  float ss = 0.0f;
  const bool is_part = (s + 1u == a.sources);
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const float x = is_part ? float(partial[d]) : float(blocks[size_t(s) * W9_H + d]);
    val[k] = x;
    ss += x * x;
  }
  const float r0 = simd_sum(ss);
  if (lane == 0u) red[t / 32u] = r0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[j];
    mean_s[0] = precise::rsqrt(precise::divide(tot, 2304.0f) + W9_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m = mean_s[0];
  if (a.queries == 1u) {
    float d0 = 0.0f;
    for (uint k = 0u; k < 9u; ++k) d0 += queries[t + k * 256u] * (val[k] * m);
    const float rd = simd_sum(d0);
    if (lane == 0u) red[t / 32u] = rd;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float tot = 0.0f;
      for (uint j = 0u; j < 8u; ++j) tot += red[j];
      cells[size_t(row) * 5u + s] = float2(m, tot * W9_AR_SCALE);
    }
    return;
  }
  const device float* q0 = queries;
  const device float* q1 = queries + W9_H;
  const device float* q2 = queries + 2u * W9_H;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const float z = val[k] * m;
    d0 += q0[d] * z;
    d1 += q1[d] * z;
    if (a.queries == 3u) d2 += q2[d] * z;
  }
  const float rd0 = simd_sum(d0), rd1 = simd_sum(d1), rd2 = simd_sum(d2);
  if (lane == 0u) { red[t / 32u] = rd0; red[8u + t / 32u] = rd1; red[16u + t / 32u] = rd2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < a.queries) {
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[t * 8u + j];
    cells[(size_t(t) * a.rows + row) * 5u + s] = float2(m, tot * W9_AR_SCALE);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_w9_ar_src(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], device float2* cells [[buffer(3)]],
    constant InkW9ArArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[24], mean_s[1];
  w9_ar_src_t<float>(all_blocks, all_partial, queries, cells, a, t, tg, lane, red, mean_s);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_w9_ar_src_bf16(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], device float2* cells [[buffer(3)]],
    constant InkW9ArArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[24], mean_s[1];
  w9_ar_src_t<bfloat>(all_blocks, all_partial, queries, cells, a, t, tg, lane, red, mean_s);
}

template <typename P>
inline void w9_ar_mix_t(
    const device bfloat* all_blocks, const device P* all_partial,
    const device float2* cells, device float* all_out,
    constant InkW9ArArgs& a, uint3 tg, uint lane) {
  const uint d = tg.x * 32u + lane, q = tg.y, row = tg.z;
  if (d >= W9_H || q >= a.queries || row >= a.rows || a.sources == 0u || a.sources > 5u) return;
  const device float2* cell = cells + (size_t(q) * a.rows + row) * 5u;
  float means[5], weights[5];
  if (lane == 0u) {
    float peak = -INFINITY;
    for (uint s = 0u; s < a.sources; ++s) {
      means[s] = cell[s].x;
      weights[s] = cell[s].y;
      peak = max(peak, weights[s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < a.sources; ++s) { weights[s] = precise::exp(weights[s] - peak); den += weights[s]; }
    for (uint s = 0u; s < a.sources; ++s) weights[s] = precise::divide(weights[s], den);
  }
  for (uint s = 0u; s < a.sources; ++s) {
    means[s] = simd_broadcast(means[s], 0u);
    weights[s] = simd_broadcast(weights[s], 0u);
  }
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * W9_H;
  const device P* partial = all_partial + size_t(row) * W9_H;
  float acc = 0.0f;
  for (uint s = 0u; s + 1u < a.sources; ++s) acc += weights[s] * (float(blocks[size_t(s) * W9_H + d]) * means[s]);
  acc += weights[a.sources - 1u] * (float(partial[d]) * means[a.sources - 1u]);
  all_out[(size_t(q) * a.rows + row) * W9_H + d] = acc;
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_w9_ar_mix(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float2* cells [[buffer(2)]], device float* all_out [[buffer(3)]],
    constant InkW9ArArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  w9_ar_mix_t<float>(all_blocks, all_partial, cells, all_out, a, tg, lane);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_w9_ar_mix_bf16(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float2* cells [[buffer(2)]], device float* all_out [[buffer(3)]],
    constant InkW9ArArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  w9_ar_mix_t<bfloat>(all_blocks, all_partial, cells, all_out, a, tg, lane);
}

// 1D-i: 4-SG 2KB-TG wave-prefetched combine (ranks 0..3 then 4..7 in parallel, 0-ULP).
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_w9_combine_4sg(
    const device float* sums [[buffer(0)]], const device InkW9Exl3Desc* desc [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device float* gammas [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant InkW9CombineArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= a.rows) return;
  const ulong routes = ulong(row) * a.topk;
  const uint order = simd_broadcast(lane == 0u ? w9_route_order(ids + routes, a.topk, a.experts) : 0u, 0u);
  const uint limit = min(a.topk, 8u);
  threadgroup float prod[4][128];
  const uint s0 = (sg < limit) ? ((order >> (4u * sg)) & 0xfu) : 0xfu;
  const uint s1 = (sg + 4u < limit) ? ((order >> (4u * (sg + 4u))) & 0xfu) : 0xfu;
  float v1[4];
  const device InkW9Exl3Desc* d1 = nullptr;
  float w1 = 0.0f;
  if (s0 != 0xfu) {
    const ulong p0 = routes + s0;
    const device InkW9Exl3Desc* d0 = desc + ids[p0];
    float v0[4];
    for (uint j = 0u; j < 4u; ++j) v0[j] = sums[p0 * a.hidden + base + lane + 32u * j];
    if (s1 != 0xfu) {
      const ulong p1 = routes + s1;
      d1 = desc + ids[p1];
      w1 = gammas[p1];
      for (uint j = 0u; j < 4u; ++j) v1[j] = sums[p1 * a.hidden + base + lane + 32u * j];
    }
    w9_hadamard(v0, lane);
    const float w0 = gammas[p0];
    for (uint j = 0u; j < 4u; ++j) {
      const uint n = base + lane + 32u * j;
      const float o = w9_epi_term(v0[j], d0->sv, n, d0->sv_signs, d0->bias, d0->has_bias);
      prod[sg][lane + 32u * j] = float(bfloat(o)) * w0;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint c = sg * 32u + lane;
  float acc = 0.0f;
  for (uint r = 0u; r < 4u && r < limit; ++r) {
    if (((order >> (4u * r)) & 0xfu) == 0xfu) break;
    acc += prod[r][c];
  }
  if (limit > 4u && ((order >> 16u) & 0xfu) != 0xfu) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s1 != 0xfu) {
      w9_hadamard(v1, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        const float o = w9_epi_term(v1[j], d1->sv, n, d1->sv_signs, d1->bias, d1->has_bias);
        prod[sg][lane + 32u * j] = float(bfloat(o)) * w1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 4u && (r + 4u) < limit; ++r) {
      if (((order >> (4u * (r + 4u))) & 0xfu) == 0xfu) break;
      acc += prod[r][c];
    }
  }
  out[ulong(row) * a.hidden + base + c] = bfloat(acc);
}

// 1D-ii: 8-SG 4KB-TG 1-barrier parallel combine (all 8 ranks in parallel, 128 threads reduce in 1 step, 0-ULP).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_w9_combine_8sg(
    const device float* sums [[buffer(0)]], const device InkW9Exl3Desc* desc [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device float* gammas [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant InkW9CombineArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= a.rows) return;
  const ulong routes = ulong(row) * a.topk;
  const uint order = simd_broadcast(lane == 0u ? w9_route_order(ids + routes, a.topk, a.experts) : 0u, 0u);
  const uint limit = min(a.topk, 8u);
  threadgroup float prod[8][128];
  if (sg < limit) {
    const uint slot = (order >> (4u * sg)) & 0xfu;
    if (slot != 0xfu) {
      const ulong pair = routes + slot;
      const device InkW9Exl3Desc* d = desc + ids[pair];
      float v[4];
      for (uint j = 0u; j < 4u; ++j) v[j] = sums[pair * a.hidden + base + lane + 32u * j];
      w9_hadamard(v, lane);
      const float w = gammas[pair];
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        const float o = w9_epi_term(v[j], d->sv, n, d->sv_signs, d->bias, d->has_bias);
        prod[sg][lane + 32u * j] = float(bfloat(o)) * w;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= 4u) return;
  const uint c = sg * 32u + lane;
  float acc = 0.0f;
  for (uint r = 0u; r < limit; ++r) {
    if (((order >> (4u * r)) & 0xfu) == 0xfu) break;
    acc += prod[r][c];
  }
  out[ulong(row) * a.hidden + base + c] = bfloat(acc);
}
