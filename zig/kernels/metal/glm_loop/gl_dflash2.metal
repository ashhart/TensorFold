// GLM-5.4 (glm_loop) native Metal DFlash2 drafter kernels (Metal 3.2 + Metal 4 NAX 16x64x32).
#include "gl_common.h"

struct Df2TapArgs { uint rows, hidden, ntaps, tap_idx; };
struct Df2NormArgs { uint rows, width, x_stride, y_stride; float eps; uint pad0, pad1, pad2; };
struct Df2ConvArgs { uint rows, width, block, groups, side, taps, add_res, pad0; };
struct Df2QkRopeArgs { uint rows, heads, kv_heads, head_dim, pos0, ring, mode; float eps; };
struct Df2AttnArgs {
  uint rows, heads, kv_heads, head_dim, pos0, hi, window, ring;
  uint floor, blocks, chunk, first;
  float scale;
  uint pad0;
};
struct Df2LinearArgs { uint rows, K, N, x_stride, y_stride, pad0, pad1, pad2; };
struct Df2TopkArgs { uint rows, vocab, k, stride, chunks, pad0, pad1, pad2; };
struct Df2WalkArgs { uint slots, rank, top, vocab, anchor_tok; float inv_t; uint pad0, pad1; };

// Copy target boundary residual [rows, hidden] into taps[rows, ntaps, hidden] at tap_idx.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_tap(
    device const bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
    constant Df2TapArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint r = tg.y;
  if (r >= a.rows) return;
  const uint d4 = tg.x * 256u + tid, h4 = a.hidden >> 2;
  if (d4 < h4) {
    const uint ch = d4 << 2;
    gl_store_bf4(dst + (ulong(r) * a.ntaps + a.tap_idx) * a.hidden + ch,
                 gl_load_bf4(src + ulong(r) * a.hidden + ch));
    return;
  }
  const uint tail = h4 << 2;
  if (tg.x == 0u && tail + tid < a.hidden) {
    const uint ch = tail + tid;
    dst[(ulong(r) * a.ntaps + a.tap_idx) * a.hidden + ch] = src[ulong(r) * a.hidden + ch];
  }
}

// Qwen3-exact RMSNorm for DFlash2: y = bf16(w * bf16(x * rstd)).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_rms_norm(
    device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]], constant Df2NormArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  threadgroup float part[8];
  device const bfloat* src = x + ulong(r) * a.x_stride;
  device bfloat* dst = y + ulong(r) * a.y_stride;
  float ss = 0.0f;
  for (uint d = t; d < a.width; d += 256u) { const float v = float(src[d]); ss = fma(v, v, ss); }
  const float sg_s = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = sg_s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = precise::rsqrt(tot / float(a.width) + a.eps);
  for (uint d = t; d < a.width; d += 256u) {
    dst[d] = bfloat(float(w[d]) * float(bfloat(float(src[d]) * rstd)));
  }
}

// Local grouped dynamic causal conv within each block (side 0 = pre-sublayer, side 1 = post + optional residual).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_conv(
    device const bfloat* x [[buffer(0)]], device const bfloat* dyn [[buffer(1)]],
    device const bfloat* base [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant Df2ConvArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint ch = tg.x * 256u + tid, r = tg.y;
  if (ch >= a.width || r >= a.rows) return;
  const uint gsize = a.width / a.groups, g = ch / gsize, half_n = a.taps * a.groups;
  device const bfloat* dr = dyn + ulong(r) * (2u * half_n) + ulong(a.side) * half_n;
  device const bfloat* bs = base + ulong(a.side) * a.taps * a.width;
  const uint r_mod = r % a.block;
  float y = 0.0f;
  for (uint tap = 0u; tap < a.taps; ++tap) {
    if (r_mod < tap) break;
    const float xv = float(x[ulong(r - tap) * a.width + ch]);
    const float bv = float(bs[ulong(tap) * a.width + ch]);
    const float dv = float(dr[tap * a.groups + g]);
    y = float(bfloat(y + float(bfloat(bv * xv))));
    y = float(bfloat(fma(dv, xv, y)));
  }
  const ulong idx = ulong(r) * a.width + ch;
  out[idx] = a.add_res != 0u ? bfloat(float(out[idx]) + float(bfloat(y))) : bfloat(y);
}

// Per-head Qwen3 QK-RMSNorm + NeoX split-half RoPE + KV ring write (head_dim 64 or 128).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_df2_qk_rope_kv(
    device bfloat* q [[buffer(0)]], device const bfloat* k_in [[buffer(1)]],
    device const bfloat* v_in [[buffer(2)]], device const bfloat* qw [[buffer(3)]],
    device const bfloat* kw [[buffer(4)]], device const float* inv_freq [[buffer(5)]],
    device bfloat* k_ring [[buffer(6)]], device bfloat* v_ring [[buffer(7)]],
    constant Df2QkRopeArgs& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y;
  const uint max_units = (a.mode == 0u) ? a.kv_heads : (a.heads + a.kv_heads);
  if (unit >= max_units || row >= a.rows) return;
  const bool is_q = (a.mode == 1u) && (unit < a.heads);
  const uint head = (a.mode == 0u) ? unit : (is_q ? unit : (unit - a.heads));
  const uint hd = a.head_dim, half_d = hd >> 1, iters = half_d >> 5, pos = a.pos0 + row;
  device bfloat* q_ptr = q + (ulong(row) * a.heads + head) * hd;
  device const bfloat* k_ptr = k_in + (ulong(row) * a.kv_heads + head) * hd;
  device const bfloat* w = is_q ? qw : kw;
  float x0[2], x1[2], ss = 0.0f;
  for (uint j = 0u; j < iters; ++j) {
    const uint p = lane + 32u * j;
    x0[j] = float(is_q ? q_ptr[p] : k_ptr[p]);
    x1[j] = float(is_q ? q_ptr[p + half_d] : k_ptr[p + half_d]);
    ss = fma(x0[j], x0[j], fma(x1[j], x1[j], ss));
  }
  const float rstd = precise::rsqrt(gl_simd_sum(ss) / float(hd) + a.eps);
  const ulong kv_off = (ulong(pos % a.ring) * a.kv_heads + head) * hd;
  device bfloat* k_dst = k_ring + kv_off;
  device bfloat* v_dst = v_ring + kv_off;
  device const bfloat* v_ptr = v_in + (ulong(row) * a.kv_heads + head) * hd;
  for (uint j = 0u; j < iters; ++j) {
    const uint p = lane + 32u * j;
    const float y0 = float(bfloat(float(w[p]) * float(bfloat(x0[j] * rstd))));
    const float y1 = float(bfloat(float(w[p + half_d]) * float(bfloat(x1[j] * rstd))));
    const float ang = float(pos) * inv_freq[p], c = precise::cos(ang), s = precise::sin(ang);
    const float ry0 = fma(y0, c, -(y1 * s)), ry1 = fma(y1, c, y0 * s);
    if (is_q) {
      q_ptr[p] = bfloat(ry0); q_ptr[p + half_d] = bfloat(ry1);
    } else {
      k_dst[p] = bfloat(ry0); k_dst[p + half_d] = bfloat(ry1);
      v_dst[p] = v_ptr[p]; v_dst[p + half_d] = v_ptr[p + half_d];
    }
  }
}

// Split-K non-causal sliding/full GQA attention over context + draft block (head_dim 64 or 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_df2_attn(
    device const bfloat* Q [[buffer(0)]], device const bfloat* K [[buffer(1)]],
    device const bfloat* V [[buffer(2)]], constant Df2AttnArgs& a [[buffer(3)]],
    device float* PM [[buffer(4)]], device float* PL [[buffer(5)]],
    device float* PO [[buffer(6)]], device bfloat* direct_out [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]]) {
  const uint G = a.heads / a.kv_heads, gt = (G + 3u) >> 2, kv = tg.x / gt;
  const uint g = (tg.x % gt) * 4u + tid.y, row = tg.y, z = tg.z, lane = tid.x;
  if (kv >= a.kv_heads || row >= a.rows || z >= a.blocks || g >= G) return;
  const uint head = kv * G + g, hd = a.head_dim, elems = hd >> 5, d0 = lane * elems;
  const ulong slot = (ulong(head) * a.rows + row) * a.blocks + z;
  const uint p = a.pos0 + row;
  const uint lo = max((p + 1u > a.window) ? (p + 1u - a.window) : 0u, a.floor);
  const uint blk = a.first + z, from = max(lo, blk * a.chunk), to = min(a.hi, (blk + 1u) * a.chunk);
  if (from >= to) {
    if (a.blocks == 1u) {
      device bfloat* dst = direct_out + (ulong(row) * a.heads + head) * hd + d0;
      for (uint j = 0u; j < elems; ++j) dst[j] = bfloat(0.0f);
    } else if (lane == 0u) { PM[slot] = -INFINITY; PL[slot] = 0.0f; }
    return;
  }
  device const bfloat* qp = Q + (ulong(row) * a.heads + head) * hd + d0;
  float qv[4], acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint j = 0u; j < elems; ++j) qv[j] = float(qp[j]) * a.scale;
  const ulong ld = ulong(a.kv_heads) * hd, kv_base = ulong(kv) * hd + d0;
  float top = -INFINITY, mass = 0.0f;
  for (uint i = from; i < to; ++i) {
    const ulong at = ulong(i % a.ring) * ld + kv_base;
    device const bfloat* kp = K + at;
    device const bfloat* vp = V + at;
    float dp = 0.0f;
    for (uint j = 0u; j < elems; ++j) dp = fma(qv[j], float(kp[j]), dp);
    const float sc = gl_simd_sum(dp), pk = max(top, sc);
    const float rs = (top == -INFINITY) ? 0.0f : precise::exp(top - pk);
    const float w = precise::exp(sc - pk);
    mass = fma(mass, rs, w);
    for (uint j = 0u; j < elems; ++j) acc[j] = fma(acc[j], rs, w * float(vp[j]));
    top = pk;
  }
  if (a.blocks == 1u) {
    device bfloat* dst = direct_out + (ulong(row) * a.heads + head) * hd + d0;
    const float inv = (mass > 0.0f) ? (1.0f / mass) : 0.0f;
    for (uint j = 0u; j < elems; ++j) dst[j] = bfloat(acc[j] * inv);
    return;
  }
  if (lane == 0u) { PM[slot] = top; PL[slot] = mass; }
  device float* po = PO + slot * hd + d0;
  for (uint j = 0u; j < elems; ++j) po[j] = acc[j];
}

// Merge Split-K attention partials across blocks in FP32.
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_df2_attn_merge(
    device const float* PM [[buffer(0)]], device const float* PL [[buffer(1)]],
    device const float* PO [[buffer(2)]], constant Df2AttnArgs& a [[buffer(3)]],
    device bfloat* out [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y;
  if (head >= a.heads || row >= a.rows) return;
  const uint hd = a.head_dim, elems = hd >> 5, d0 = lane * elems;
  const ulong base = (ulong(head) * a.rows + row) * a.blocks;
  float top = -INFINITY;
  for (uint z = 0u; z < a.blocks; ++z) {
    const float m = PM[base + z];
    top = (isnan(top) || isnan(m)) ? NAN : max(top, m);
  }
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, mass = 0.0f;
  for (uint z = 0u; z < a.blocks; ++z) {
    const float m = PM[base + z];
    if (m == -INFINITY) continue;
    const float w = precise::exp(m - top);
    mass = fma(PL[base + z], w, mass);
    device const float* po = PO + (base + z) * hd + d0;
    for (uint j = 0u; j < elems; ++j) acc[j] = fma(po[j], w, acc[j]);
  }
  device bfloat* dst = out + (ulong(row) * a.heads + head) * hd + d0;
  const float inv = (mass > 0.0f) ? (1.0f / mass) : 0.0f;
  for (uint j = 0u; j < elems; ++j) dst[j] = bfloat(acc[j] * inv);
}

inline float gl_df2_dot16(uint4 w0, uint4 w1, uint4 x0, uint4 x1, float acc) {
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const float2 wf0 = float2(as_type<bfloat2>(w0[j])), xf0 = float2(as_type<bfloat2>(x0[j]));
    const float2 wf1 = float2(as_type<bfloat2>(w1[j])), xf1 = float2(as_type<bfloat2>(x1[j]));
    acc = fma(xf0.x, wf0.x, fma(xf0.y, wf0.y, fma(xf1.x, wf1.x, fma(xf1.y, wf1.y, acc))));
  }
  return acc;
}

// 4-SG 1-pass-per-8-rows BF16 linear (reads each weight once for block <= 8).
template <typename OutT>
inline void gl_df2_linear_impl(
    device const bfloat* x, device const bfloat* w, device OutT* y, constant Df2LinearArgs& a,
    uint2 tg, uint sg, uint lane) {
  const uint n = tg.x * 4u + sg, r0 = tg.y * 8u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(8u, a.rows - r0);
  device const bfloat* wr = w + ulong(n) * a.K;
  device const bfloat* xr0 = x + ulong(r0) * a.x_stride;
  const ulong xs = a.x_stride;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if ((a.K & 15u) == 0u) {
    const uint n16 = a.K >> 4;
    for (uint g = lane; g < n16; g += 32u) {
      device const uchar* wp = reinterpret_cast<device const uchar*>(wr + (g << 4));
      const uint4 w0 = gl_load_u32x4(wp), w1 = gl_load_u32x4(wp + 16u);
      device const uchar* xp0 = reinterpret_cast<device const uchar*>(xr0 + (g << 4));
      for (uint r = 0u; r < nr; ++r) {
        device const uchar* xp = xp0 + ulong(r) * xs * 2u;
        acc[r] = gl_df2_dot16(w0, w1, gl_load_u32x4(xp), gl_load_u32x4(xp + 16u), acc[r]);
      }
    }
  } else {
    for (uint k = lane; k < a.K; k += 32u) {
      const float wf = float(wr[k]);
      for (uint r = 0u; r < nr; ++r) acc[r] = fma(float(xr0[ulong(r) * xs + k]), wf, acc[r]);
    }
  }
  for (uint r = 0u; r < nr; ++r) acc[r] = gl_simd_sum(acc[r]);
  if (lane == 0u) {
    for (uint r = 0u; r < nr; ++r) y[ulong(r0 + r) * a.y_stride + n] = OutT(acc[r]);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_df2_linear_bf16(
    device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]], constant Df2LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  gl_df2_linear_impl<bfloat>(x, w, y, a, tg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_df2_linear_bf16_f32(
    device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]], constant Df2LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  gl_df2_linear_impl<float>(x, w, y, a, tg, sg, lane);
}

// Pass 1: chunked top-K over FP32 logits (2048 elems per chunk, 8 elems per thread).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_topk_part(
    device const float* logits [[buffer(0)]], constant Df2TopkArgs& p [[buffer(1)]],
    device float* pvals [[buffer(2)]], device uint* pids [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint chunk = tg.x, row = tg.y;
  if (chunk >= p.chunks || row >= p.rows) return;
  device const float* x = logits + ulong(row) * p.stride;
  const uint idx0 = chunk * 2048u + t * 8u;
  float rv[8], lv = -INFINITY;
  uint ri[8], li = 0xffffffffu, bad = 0u;
  for (uint j = 0u; j < 8u; ++j) {
    const uint tok = idx0 + j;
    if (tok < p.vocab) {
      const float v = x[tok];
      if (isnan(v)) { bad = 1u; rv[j] = -INFINITY; ri[j] = 0xffffffffu; }
      else { rv[j] = v; ri[j] = tok; if (v > lv) { lv = v; li = tok; } }
    } else { rv[j] = -INFINITY; ri[j] = 0xffffffffu; }
  }
  threadgroup float sm_v[8];
  threadgroup uint sm_i[8], sm_bad[8], win_i;
  const uint sg_bad = simd_or(bad);
  if (lane == 0u) sm_bad[sg] = sg_bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint any_bad = 0u;
  for (uint s = 0u; s < 8u; ++s) any_bad |= sm_bad[s];
  if (any_bad != 0u) {
    if (t < p.k) { const ulong o = (ulong(row) * p.chunks + chunk) * p.k + t; pvals[o] = NAN; pids[o] = 0xffffffffu; }
    return;
  }
  for (uint k = 0u; k < p.k; ++k) {
    const float sv = simd_max(lv);
    const uint si = simd_min(lv == sv ? li : 0xffffffffu);
    if (lane == 0u) { sm_v[sg] = sv; sm_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float g = (lane < 8u) ? sm_v[lane] : -INFINITY;
      const uint gi = (lane < 8u) ? sm_i[lane] : 0xffffffffu;
      const float bv = simd_max(g);
      const uint bi = simd_min(g == bv ? gi : 0xffffffffu);
      if (lane == 0u) {
        win_i = bi;
        const ulong o = (ulong(row) * p.chunks + chunk) * p.k + k;
        pvals[o] = bv; pids[o] = bi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li == win_i) {
      lv = -INFINITY; li = 0xffffffffu;
      for (uint j = 0u; j < 8u; ++j) {
        if (ri[j] == win_i) { rv[j] = -INFINITY; ri[j] = 0xffffffffu; }
        else if (rv[j] > lv) { lv = rv[j]; li = ri[j]; }
      }
    }
  }
}

// Pass 2: merge chunk top-K candidates into exact descending top-K per row.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_topk_join(
    device const float* pvals [[buffer(0)]], device const uint* pids [[buffer(1)]],
    constant Df2TopkArgs& p [[buffer(2)]], device float* vals_out [[buffer(3)]],
    device uint* ids_out [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;
  const uint total = p.chunks * p.k;
  const ulong row_base = ulong(row) * total;
  float rv[16], lv = -INFINITY;
  uint ri[16], li = 0xffffffffu, n_loc = 0u, bad = 0u;
  for (uint i = t; i < total && n_loc < 16u; i += 256u) {
    const float v = pvals[row_base + i];
    const uint id = pids[row_base + i];
    if (isnan(v)) bad = 1u;
    rv[n_loc] = v; ri[n_loc] = id;
    if (!isnan(v) && (v > lv || (v == lv && id < li))) { lv = v; li = id; }
    n_loc++;
  }
  threadgroup float sm_v[8];
  threadgroup uint sm_i[8], sm_bad[8], win_i;
  const uint sg_bad = simd_or(bad);
  if (lane == 0u) sm_bad[sg] = sg_bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint any_bad = 0u;
  for (uint s = 0u; s < 8u; ++s) any_bad |= sm_bad[s];
  if (any_bad != 0u) {
    if (t < p.k) { vals_out[ulong(row) * p.k + t] = NAN; ids_out[ulong(row) * p.k + t] = 0xffffffffu; }
    return;
  }
  for (uint k = 0u; k < p.k; ++k) {
    const float sv = simd_max(lv);
    const uint si = simd_min(lv == sv ? li : 0xffffffffu);
    if (lane == 0u) { sm_v[sg] = sv; sm_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float g = (lane < 8u) ? sm_v[lane] : -INFINITY;
      const uint gi = (lane < 8u) ? sm_i[lane] : 0xffffffffu;
      const float bv = simd_max(g);
      const uint bi = simd_min(g == bv ? gi : 0xffffffffu);
      if (lane == 0u) { win_i = bi; vals_out[ulong(row) * p.k + k] = bv; ids_out[ulong(row) * p.k + k] = bi; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li == win_i) {
      lv = -INFINITY; li = 0xffffffffu;
      for (uint j = 0u; j < n_loc; ++j) {
        if (ri[j] == win_i) { rv[j] = -INFINITY; ri[j] = 0xffffffffu; }
        else if (rv[j] > lv || (rv[j] == lv && ri[j] < li)) { lv = rv[j]; li = ri[j]; }
      }
    }
  }
}

// DFlash2 CandidateSelector greedy chain walk + conditional top-K probabilities (rank <= 256, top <= 32).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_walk(
    device const float* UV [[buffer(0)]], device const uint* UI [[buffer(1)]],
    device const bfloat* H [[buffer(2)]], device const bfloat* A [[buffer(3)]],
    device const bfloat* B [[buffer(4)]], constant Df2WalkArgs& a [[buffer(5)]],
    device uint* seq [[buffer(6)]], device float* probs_out [[buffer(7)]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ah[256], cscore[32];
  threadgroup uint prev;
  if (t == 0u) { prev = a.anchor_tok; seq[0] = prev; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = 0u; e < a.slots; ++e) {
    if (prev >= a.vocab) {
      if (t == 0u) { seq[1u + e] = 0xffffffffu; probs_out[e] = 0.0f; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }
    if (t < a.rank) {
      ah[t] = float(bfloat(float(A[ulong(prev) * a.rank + t]) * float(H[ulong(e) * a.rank + t])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = sg; c < a.top; c += 8u) {
      const uint cand = UI[e * a.top + c];
      float acc = 0.0f;
      if (cand < a.vocab) {
        device const bfloat* br = B + ulong(cand) * a.rank;
        for (uint j = lane; j < a.rank; j += 32u) acc = fma(ah[j], float(br[j]), acc);
      }
      const float pair = gl_simd_sum(acc);
      if (lane == 0u) {
        const float s = (cand < a.vocab) ? (UV[e * a.top + c] + pair) : -INFINITY;
        cscore[c] = isfinite(s) ? s : -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float my_s = (lane < a.top) ? cscore[lane] : -INFINITY;
      const float best = simd_max(my_s);
      const uint best_c = simd_min((lane < a.top && my_s == best) ? lane : 32u);
      const float p_num =
          (lane < a.top && isfinite(my_s) && isfinite(best)) ? precise::exp((my_s - best) * a.inv_t) : 0.0f;
      const float p_den = gl_simd_sum(p_num);
      if (lane == 0u) {
        const bool ok = (best_c < a.top && isfinite(best));
        prev = ok ? UI[e * a.top + best_c] : 0xffffffffu;
        seq[1u + e] = prev;
        probs_out[e] = (ok && p_den > 0.0f) ? (1.0f / p_den) : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Direct-device 8x32 dynamic-K Metal 4 NAX BF16 linear (0 B TG mem, 2 SGs/TG).
template <typename OutT>
inline void gl_df2_nax_linear_impl(
    device const bfloat* X, device const bfloat* W, device OutT* Y, constant Df2LinearArgs& a, uint2 tg) {
  using namespace mpp::tensor_ops;
  constexpr int BM = 8, BN = 32;
  const uint n0 = tg.x * uint(BN), r0 = tg.y * uint(BM);
  if (r0 >= a.rows || n0 >= a.N) return;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
      const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.K), int(a.rows)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
      const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(a.K), int(a.N)));
  constexpr auto desc =
      matmul2d_descriptor(BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<2>> op;
  auto sA = tA.slice(0, int(r0));
  auto sB = tB.slice(0, int(n0));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
  op.run(sA, sB, acc);
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.N) Y[ulong(rr) * a.y_stride + cc] = OutT(acc[i]);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void gl_df2_nax_linear_bf16(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Df2LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  gl_df2_nax_linear_impl<bfloat>(X, W, Y, a, tg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void gl_df2_nax_linear_bf16_f32(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant Df2LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  gl_df2_nax_linear_impl<float>(X, W, Y, a, tg);
}
#endif
