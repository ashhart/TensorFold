//! High-grid decode gated MLP AR+gates+blend_ss+router+rot_gu (<=2.1 KB TG, 0-ULP, rows<=64).
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant constexpr uint G10_H = 2304u;
constant constexpr uint G10_RANK = 64u;
constant constexpr uint G10_EXPERTS = 128u;
constant constexpr float G10_EPS = 1e-6f;
constant constexpr float G10_AR_SCALE = 0x1.555556p-6f;

struct InkW10ArGateArgs {
  uint sources, rows, m_stride, scratch_stride;
};

struct InkW10LoopArgs {
  uint rows, m_stride, scratch_stride, pad;
};

struct InkW10GnrArgs {
  uint rows, has_rot, signs, pad;
};

inline float g10_sigmoid(float x) {
  const float e = precise::exp(-fabs(x));
  return x < 0.0f ? precise::divide(e, 1.0f + e) : precise::divide(1.0f, 1.0f + e);
}

inline uint g10_order_key(float v) {
  if (v == 0.0f) v = 0.0f;
  const uint b = as_type<uint>(v);
  return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

inline float g10_inv_from_ss(const device float* ss_lane, uint row, uint lane) {
  const device float* sr = ss_lane + size_t(row) * 256u;
  float total = 0.0f;
  for (uint sg_b = 0u; sg_b < 8u; ++sg_b) total += simd_sum(sr[sg_b * 32u + lane]);
  return precise::rsqrt(precise::divide(total, 2304.0f) + G10_EPS);
}

#pragma METAL fp contract(fast)
inline float g10_exl3_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i / 16u] >> (i % 16u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void g10_hadamard(thread float (&v)[4], uint lane) {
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

inline void g10_rot_pair(const thread float (&xv)[4], const device ushort* su_g, const device ushort* su_u,
                         uint signs, device half* dst_g, device half* dst_u, uint base, uint lane) {
  float vg[4], vu[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    vg[j] = xv[j] * g10_exl3_scale(su_g, k, signs);
    vu[j] = xv[j] * g10_exl3_scale(su_u, k, signs);
  }
  g10_hadamard(vg, lane);
  g10_hadamard(vu, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    dst_g[k] = half(vg[j] * 0.08838834764831845f);
    dst_u[k] = half(vu[j] * 0.08838834764831845f);
  }
}
#pragma METAL fp contract(off)

// 1-launch parallel-source MLP AR(F32) + h & m RMSNorm into loop.normalized (200 B TG, 1024 thr, 0-ULP).
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_ink2_w10_mlp_ar_gates_par(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float* query [[buffer(2)]], const device float* m_in [[buffer(3)]],
    device float* ar_out [[buffer(4)]], device bfloat* normalized [[buffer(5)]],
    constant InkW10ArGateArgs& a [[buffer(6)]], uint t [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.sources == 0u || a.sources > 5u) return;
  threadgroup float tg_buf[50];
  threadgroup float* red = tg_buf;
  threadgroup float* means = tg_buf + 40u;
  threadgroup float* w_ar = tg_buf + 45u;
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * G10_H;
  const device float* partial = all_partial + size_t(row) * G10_H;
  const uint s_grp = t >> 8u;
  const uint lt = t & 255u;
  const uint lsg = sg & 7u;
  float val[9];
  if (s_grp < a.sources) {
    float ss = 0.0f;
    const bool is_part = (s_grp + 1u == a.sources);
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = lt + k * 256u;
      const float v = is_part ? partial[d] : float(blocks[size_t(s_grp) * G10_H + d]);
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
    means[t] = precise::rsqrt(precise::divide(ss, 2304.0f) + G10_EPS);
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
      w_ar[s] = dot_s * G10_AR_SCALE;
      peak = max(peak, w_ar[s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < a.sources; ++s) { w_ar[s] = precise::exp(w_ar[s] - peak); den += w_ar[s]; }
    for (uint s = 0u; s < a.sources; ++s) w_ar[s] = precise::divide(w_ar[s], den);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float hv[9];
  if (s_grp == 0u) {
    device float* ar_row = ar_out + size_t(row) * G10_H;
    float h_ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = lt + k * 256u;
      float acc = w_ar[0] * (val[k] * means[0]);
      for (uint s = 1u; s + 1u < a.sources; ++s) acc += w_ar[s] * (float(blocks[size_t(s) * G10_H + d]) * means[s]);
      if (a.sources > 1u) {
        const float pv = (a.sources == 5u) ? val4[k] : partial[d];
        acc += w_ar[a.sources - 1u] * (pv * means[a.sources - 1u]);
      }
      ar_row[d] = acc;
      hv[k] = acc;
      h_ss += acc * acc;
    }
    const float hr = simd_sum(h_ss);
    if (lane == 0u) red[lsg] = hr;
  } else if (s_grp == 1u) {
    const device float* mr = m_in + size_t(row) * a.m_stride;
    float m_ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const float mx = mr[lt + k * 256u];
      hv[k] = mx;
      m_ss += mx * mx;
    }
    const float mr_s = simd_sum(m_ss);
    if (lane == 0u) red[8u + lsg] = mr_s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_grp < 2u) {
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[s_grp * 8u + j];
    const float inv = precise::rsqrt(precise::divide(tot, 2304.0f) + G10_EPS);
    device bfloat* yr = normalized + size_t(row) * (2u * G10_H) + s_grp * G10_H;
    for (uint k = 0u; k < 9u; ++k) yr[lt + k * 256u] = bfloat(hv[k] * inv);
  }
}

// High-grid 4-row-reuse single-role zeta down-projection (64*ceil(rows/4) TGs, 32 thr, 0 B TG, 0-ULP).
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_w10_gated_zeta(
    const device bfloat* normalized [[buffer(0)]], const device bfloat* down [[buffer(1)]],
    device bfloat* zeta [[buffer(2)]], constant InkW10LoopArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, row0 = tg.y * 4u;
  if (r >= G10_RANK || row0 >= a.rows) return;
  const uint nr = min(4u, a.rows - row0);
  constexpr uint W_DIM = 2u * G10_H;
  const device bfloat* w = down + size_t(r) * W_DIM;
  const device bfloat* xb = normalized + size_t(row0) * W_DIM;
  device bfloat* zb = zeta + size_t(row0) * G10_RANK + r;
  if (nr == 1u) {
    float a0 = 0.0f;
    for (uint i = 8u * lane; i < W_DIM; i += 256u) {
      const float4 w0 = float4(*(const device bfloat4*)(w + i));
      const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
      a0 += dot(w0, float4(*(const device bfloat4*)(xb + i))) + dot(w1, float4(*(const device bfloat4*)(xb + i + 4u)));
    }
    const float s0 = simd_sum(a0);
    if (lane == 0u) zb[0] = bfloat(s0);
    return;
  }
  const device bfloat* xp[4] = {
    xb, xb + size_t(min(1u, nr - 1u)) * W_DIM,
    xb + size_t(min(2u, nr - 1u)) * W_DIM, xb + size_t(min(3u, nr - 1u)) * W_DIM,
  };
  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint i = 8u * lane; i < W_DIM; i += 256u) {
    const float4 w0 = float4(*(const device bfloat4*)(w + i));
    const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j)
      acc[j] += dot(w0, float4(*(const device bfloat4*)(xp[j] + i))) +
                dot(w1, float4(*(const device bfloat4*)(xp[j] + i + 4u)));
  }
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const float sj = simd_sum(acc[j]);
    if (lane == 0u && j < nr) zb[size_t(j) * G10_RANK] = bfloat(sj);
  }
}

// High-grid parallel-k loop blend + exact sp_norm per-lane ss (64*ceil(rows/8) TGs, 288 thr, 2.2 KB TG, 0-ULP).
[[max_total_threads_per_threadgroup(288)]]
kernel void tf_ink2_w10_blend_ss(
    const device float* h [[buffer(0)]], const device float* m [[buffer(1)]],
    const device bfloat* zeta [[buffer(2)]], const device bfloat* forget [[buffer(3)]],
    const device bfloat* gain [[buffer(4)]], device float* out [[buffer(5)]],
    device float* ss_lane [[buffer(6)]], constant InkW10LoopArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint q_idx = tg.x, row0 = tg.y * 8u;
  if (q_idx >= 64u || row0 >= a.rows) return;
  const uint nr = min(8u, a.rows - row0);
  const uint t0 = q_idx * 4u;
  threadgroup bfloat sz[8][68];
  threadgroup float tg_v[8][4][9];
  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  if (sg < 8u) {
    const uint k4 = (lane & 15u) * 4u;
    if (lane < 16u) {
      const device bfloat* zrow = zeta + size_t(row0 + sg) * G10_RANK + k4;
      *(threadgroup bfloat4*)(&sz[sg][k4]) = sg < nr ? *(const device bfloat4*)(zrow) : z4;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint dl = lane & 3u, rl = lane >> 2u;
  const uint row = row0 + rl;
  if (rl < nr) {
    const uint d = t0 + dl + sg * 256u;
    const device bfloat* fr = forget + size_t(d) * G10_RANK;
    const device bfloat* gr = gain + size_t(d) * G10_RANK;
    float fdot = 0.0f, gdot = 0.0f;
    for (uint r = 0u; r < G10_RANK; r += 4u) {
      const float4 fv = float4(*(const device bfloat4*)(fr + r));
      const float4 gv = float4(*(const device bfloat4*)(gr + r));
      const float4 zv = float4(*(threadgroup bfloat4*)(&sz[rl][r]));
      fdot += fv.x * zv.x; fdot += fv.y * zv.y; fdot += fv.z * zv.z; fdot += fv.w * zv.w;
      gdot += gv.x * zv.x; gdot += gv.y * zv.y; gdot += gv.z * zv.z; gdot += gv.w * zv.w;
    }
    const float f = precise::tanh(fdot);
    const float g = precise::tanh(gdot);
    const float val = (1.0f - f) * h[size_t(row) * G10_H + d] + g * m[size_t(row) * a.m_stride + d];
    out[size_t(row) * G10_H + d] = val;
    tg_v[rl][dl][sg] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && rl < nr) {
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 9u; ++k) {
      const float v = tg_v[rl][dl][k];
      ss = fma(v, v, ss);
    }
    ss_lane[size_t(row) * 256u + t0 + dl] = ss;
  }
}

// High-grid 4-row-reuse router scores with on-the-fly RMSNorm from ss_lane (128*ceil(rows/4) TGs, 0 B TG, 0-ULP).
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_w10_router_scores_inv(
    const device float* x_in [[buffer(0)]], const device bfloat* norm_w [[buffer(1)]],
    const device float* ss_lane [[buffer(2)]], const device bfloat* r_weight [[buffer(3)]],
    device float* scores [[buffer(4)]], constant InkW10GnrArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint e = tg.x, row0 = tg.y * 4u;
  if (e >= G10_EXPERTS || row0 >= a.rows) return;
  const uint nr = min(4u, a.rows - row0);
  const device bfloat* w = r_weight + size_t(e) * G10_H;
  const device float* xb = x_in + size_t(row0) * G10_H;
  device float* sb = scores + size_t(row0) * G10_EXPERTS + e;
  if (nr == 1u) {
    const float inv0 = g10_inv_from_ss(ss_lane, row0, lane);
    float a0 = 0.0f;
    for (uint i = 8u * lane; i < G10_H; i += 256u) {
      const float4 w0 = float4(*(const device bfloat4*)(w + i));
      const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
      const float4 nw0 = float4(*(const device bfloat4*)(norm_w + i));
      const float4 nw1 = float4(*(const device bfloat4*)(norm_w + i + 4u));
      const float4 x0 = *(const device float4*)(xb + i);
      const float4 x1 = *(const device float4*)(xb + i + 4u);
      a0 += dot(w0, float4(bfloat4(nw0 * (x0 * inv0)))) + dot(w1, float4(bfloat4(nw1 * (x1 * inv0))));
    }
    const float s0 = simd_sum(a0);
    if (lane == 0u) sb[0] = g10_sigmoid(s0);
    return;
  }
  float inv[4];
  const device float* xp[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint rj = row0 + min(j, nr - 1u);
    inv[j] = g10_inv_from_ss(ss_lane, rj, lane);
    xp[j] = x_in + size_t(rj) * G10_H;
  }
  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint i = 8u * lane; i < G10_H; i += 256u) {
    const float4 w0 = float4(*(const device bfloat4*)(w + i));
    const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
    const float4 nw0 = float4(*(const device bfloat4*)(norm_w + i));
    const float4 nw1 = float4(*(const device bfloat4*)(norm_w + i + 4u));
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const float4 x0 = *(const device float4*)(xp[j] + i);
      const float4 x1 = *(const device float4*)(xp[j] + i + 4u);
      acc[j] += dot(w0, float4(bfloat4(nw0 * (x0 * inv[j])))) + dot(w1, float4(bfloat4(nw1 * (x1 * inv[j]))));
    }
  }
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const float sj = simd_sum(acc[j]);
    if (lane == 0u && j < nr) sb[size_t(j) * G10_EXPERTS] = g10_sigmoid(sj);
  }
}

// High-grid on-the-fly RMSNorm -> mlp_normed (norot) or paired rot_gu (rot) (18*rows TGs, 32 thr, 0 B TG, 0-ULP).
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_w10_norm_rot_gu(
    const device float* x_in [[buffer(0)]], const device bfloat* norm_w [[buffer(1)]],
    const device float* ss_lane [[buffer(2)]], const device ushort* su_g [[buffer(3)]],
    const device ushort* su_u [[buffer(4)]], device bfloat* mlp_normed [[buffer(5)]],
    device half* rot_g [[buffer(6)]], device half* rot_u [[buffer(7)]],
    constant InkW10GnrArgs& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tg.x, row = tg.y;
  if (blk >= 18u || row >= a.rows) return;
  const float inv = g10_inv_from_ss(ss_lane, row, lane);
  const uint base = blk * 128u;
  const device float* xr = x_in + size_t(row) * G10_H;
  if (a.has_rot == 0u) {
    device bfloat* yr = mlp_normed + size_t(row) * G10_H;
    for (uint j = 0u; j < 4u; ++j) {
      const uint k = base + lane + 32u * j;
      yr[k] = bfloat(float(norm_w[k]) * (xr[k] * inv));
    }
    return;
  }
  float xv[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    xv[j] = float(bfloat(float(norm_w[k]) * (xr[k] * inv)));
  }
  g10_rot_pair(xv, su_g, su_u, a.signs, rot_g + size_t(row) * G10_H, rot_u + size_t(row) * G10_H, base, lane);
}

// Per-row 128-expert top-8 router pick + ascending sort + normalized weights (rows TGs, 32 thr, 0 B TG, 0-ULP).
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_w10_router_pick(
    const device float* scores [[buffer(0)]], const device float* bias [[buffer(1)]],
    device uint* ids [[buffer(2)]], device float* weights [[buffer(3)]],
    constant InkW10GnrArgs& a [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const device float* sr = scores + size_t(row) * G10_EXPERTS;
  float sc[4], key[4];
  bool lane_nan = false;
  for (uint k = 0u; k < 4u; ++k) {
    const uint e = lane + 32u * k;
    sc[k] = sr[e];
    key[k] = sc[k] + bias[e];
    lane_nan = lane_nan || isnan(key[k]);
  }
  uint picked[8];
  float chosen[8];
  if (!simd_any(lane_nan)) {
    uint okey[4];
    for (uint k = 0u; k < 4u; ++k) okey[k] = g10_order_key(key[k]);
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
      uint best = G10_EXPERTS;
      for (uint e = 0u; e < G10_EXPERTS; ++e) {
        if (((used[e >> 5u] >> (e & 31u)) & 1u) == 0u) {
          const float ke = sr[e] + bias[e];
          const float kb = best == G10_EXPERTS ? 0.0f : sr[best] + bias[best];
          if (best == G10_EXPERTS || ke > kb) best = e;
        }
      }
      used[best >> 5u] |= 1u << (best & 31u);
      picked[j] = best;
      chosen[j] = sr[best];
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
