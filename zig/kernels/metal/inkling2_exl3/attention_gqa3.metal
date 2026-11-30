//! Exact 0-ULP GQA 3:1 decode/verify KV reuse and multi-stream batched attention (0 B TG memory).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint D = 128u, REL = 16u, EXTENT = 1024u, DECODE_TK = 32u;
constant constexpr float LOG2E = 1.4426950408889634f;

struct InkSeg {
  int row0, n, p0, pad;
  long off;
};
struct InkBatchedSeg {
  ulong k_cache, v_cache;
  int row0, n, p0;
  uint ring;
};
struct InkPrepArgs {
  uint heads, kv_heads, ring, global;
  float qk_clip, rel_clip, floor_pos, alpha, eps;
};
struct InkAttnArgs {
  uint heads, kv_heads, ring, window, chunk, c0, chunks;
  float scale;
  uint rows, chunk_max;
};

inline float ink_gqa3_warp_sum(float v) {
  for (uint o = 16u; o; o >>= 1u) v += simd_shuffle_xor(v, ushort(o));
  return v;
}
inline float ink_gqa3_clip_factor(float ss, float threshold) {
  return fmin(threshold / (precise::sqrt(ss) + 1e-6f), 1.0f);
}
inline uint ink_gqa3_decode_chunk(uint pos, uint stride, uint chunk_max) {
  uint chunk = DECODE_TK;
  const uint cap = chunk_max ? min(max(stride, 1u), 64u) : max(stride, 1u);
  while (chunk < 16384u && pos / chunk >= cap) chunk <<= 1u;
  if (chunk_max && pos >= 4096u && chunk > chunk_max) chunk = chunk_max;
  if (chunk_max) {
    const uint full = max(stride, 1u);
    while (chunk < 16384u && pos / chunk >= full) chunk <<= 1u;
  }
  return chunk;
}
inline uint ink_gqa3_find_seg(constant InkBatchedSeg* segs, uint n_segs, uint row) {
  uint lo = 0u, hi = n_segs;
  while (lo + 1u < hi) {
    const uint mid = (lo + hi) >> 1u;
    if (int(row) < segs[mid].row0) hi = mid;
    else lo = mid;
  }
  return lo;
}

// Multi-segment prep across up to 64 segments via GPU KV pointers; bit 1 of global skips redundant rel_out.
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_prep_batched(const device bfloat* q_raw [[buffer(0)]], const device bfloat* k_raw [[buffer(1)]],
    const device bfloat* v_raw [[buffer(2)]], const device bfloat* rel_raw [[buffer(3)]],
    const device bfloat* q_scale [[buffer(4)]], const device bfloat* rel_scale [[buffer(5)]],
    const device int* rpos [[buffer(6)]], constant InkBatchedSeg* segs [[buffer(7)]],
    device bfloat* q_out [[buffer(8)]], device bfloat* rel_out [[buffer(9)]],
    constant InkPrepArgs& a [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, unit = tg.y, pos = uint(rpos[row]);
  const bool is_global = (a.global & 1u) != 0u;
  const bool write_rel = (a.global & 2u) == 0u;
  const float t_scale = is_global ? 1.0f + a.alpha * precise::log(max(float(pos + 1u) / a.floor_pos, 1.0f)) : 1.0f;
  float x[4];
  if (unit < a.heads) {
    const size_t rh = size_t(row) * a.heads + unit;
    for (uint i = 0u; i < 4u; ++i) x[i] = float(q_raw[rh * D + lane * 4u + i]) * float(q_scale[unit * D + lane * 4u + i]);
    const float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
    const float f = ink_gqa3_clip_factor(ink_gqa3_warp_sum(ss), a.qk_clip);
    for (uint i = 0u; i < 4u; ++i) {
      x[i] *= f;
      const bfloat once = bfloat(x[i]);
      q_out[rh * D + lane * 4u + i] = is_global ? bfloat(float(once) * t_scale) : once;
    }
    if (write_rel) {
      const float r = lane < REL ? float(rel_raw[rh * REL + lane]) * float(rel_scale[unit * REL + lane]) : 0.0f;
      const float rf = ink_gqa3_clip_factor(ink_gqa3_warp_sum(r * r), a.rel_clip);
      if (lane < REL) {
        const bfloat once = bfloat(r * rf);
        rel_out[rh * REL + lane] = is_global ? bfloat(float(once) * t_scale) : once;
      }
    }
    return;
  }
  const bool is_k = unit < a.heads + a.kv_heads;
  const uint h = is_k ? unit - a.heads : unit - a.heads - a.kv_heads;
  const device bfloat* kv_src = (is_k ? k_raw : v_raw) + (size_t(row) * a.kv_heads + h) * D;
  for (uint i = 0u; i < 4u; ++i) x[i] = float(kv_src[lane * 4u + i]);
  const float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
  const float scale = is_k ? ink_gqa3_clip_factor(ink_gqa3_warp_sum(ss), a.qk_clip)
                           : precise::rsqrt(ink_gqa3_warp_sum(ss) / float(D) + a.eps);
  const InkBatchedSeg bs = segs[ink_gqa3_find_seg(segs, a.ring, row)];
  device bfloat* base_ptr = (device bfloat*)(is_k ? bs.k_cache : bs.v_cache);
  device bfloat* dst = base_ptr + (size_t(h) * bs.ring + pos % bs.ring) * D;
  for (uint i = 0u; i < 4u; ++i) dst[lane * 4u + i] = bfloat(x[i] * scale);
}

// One 32-lane simdgroup serves all 3 query heads sharing (row, kvh, chunk) with 0 TG memory and 0-ULP scalar parity.
inline void ink_gqa3_core(const device bfloat* q, const device bfloat* kc, const device bfloat* vc,
    const device bfloat* tab, device float* part_o, device float2* part_ml,
    uint pos, uint ring, uint row, uint kvh, uint chunk_idx, constant InkAttnArgs& a, uint lane) {
  const uint chunk = a.chunk ? a.chunk : ink_gqa3_decode_chunk(pos, a.chunks, a.chunk_max);
  const uint lo = a.window && pos + 1u > a.window ? pos + 1u - a.window : 0u;
  const uint first = a.window ? lo / chunk : a.c0;
  const uint c = first + chunk_idx;
  if (c > pos / chunk || (a.window && c < lo / chunk)) return;
  const uint from = max(lo, c * chunk), to = min(pos + 1u, (c + 1u) * chunk);
  const size_t head = size_t(kvh) * ring * D;
  const size_t prow0 = size_t(row) * a.heads + size_t(kvh) * 3u;
  float4 qv[3];
  for (uint g = 0u; g < 3u; ++g) qv[g] = float4(*(const device bfloat4*)(q + (prow0 + g) * D + lane * 4u));
  float4 acc[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
  float top[3] = { -INFINITY, -INFINITY, -INFINITY };
  float total[3] = { 0.0f, 0.0f, 0.0f };
  uint phys = from % ring;
  for (uint kp = from; kp < to; ++kp) {
    const size_t at = head + size_t(phys) * D + lane * 4u;
    const float4 kv = float4(*(const device bfloat4*)(kc + at));
    const float4 vv = float4(*(const device bfloat4*)(vc + at));
    const uint dist = pos - kp;
    const bool in_ext = dist < EXTENT;
    for (uint g = 0u; g < 3u; ++g) {
      const float dot_score = ink_gqa3_warp_sum(dot(qv[g], kv));
      const float bias = in_ext ? float(tab[(prow0 + g) * EXTENT + dist]) : 0.0f;
      const float score = (dot_score * a.scale + bias) * LOG2E;
      const float next = max(top[g], score);
      const float a0 = precise::exp2(top[g] - next);
      const float b0 = precise::exp2(score - next);
      const bfloat p = bfloat(b0);
      total[g] = total[g] * a0 + float(p);
      acc[g] = acc[g] * a0 + float(p) * vv;
      top[g] = next;
    }
    if (++phys == ring) phys = 0u;
  }
  for (uint g = 0u; g < 3u; ++g) {
    const size_t slot = (prow0 + g) * a.chunks + chunk_idx;
    if (lane == 0u) part_ml[slot] = float2(top[g], total[g]);
    *(device float4*)(part_o + slot * D + lane * 4u) = acc[g];
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_scalar_gqa(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* tab [[buffer(3)]],
    const device InkSeg* segs [[buffer(4)]], device float* part_o [[buffer(5)]],
    device float2* part_ml [[buffer(6)]], const device int* rpos [[buffer(7)]],
    const device int* rseg [[buffer(8)]], constant InkAttnArgs& a [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint rkvh = tg.x, row = rkvh / a.kv_heads, kvh = rkvh % a.kv_heads;
  if (row >= a.rows) return;
  const InkSeg s = segs[rseg[row]];
  ink_gqa3_core(q, kc + s.off, vc + s.off, tab, part_o, part_ml, uint(rpos[row]), a.ring, row, kvh, tg.y, a, lane);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_scalar_gqa_batched(const device bfloat* q [[buffer(0)]], const device bfloat* tab [[buffer(1)]],
    constant InkBatchedSeg* segs [[buffer(2)]], device float* part_o [[buffer(3)]],
    device float2* part_ml [[buffer(4)]], const device int* rpos [[buffer(5)]],
    constant InkAttnArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint rkvh = tg.x, row = rkvh / a.kv_heads, kvh = rkvh % a.kv_heads;
  if (row >= a.rows) return;
  const InkBatchedSeg bseg = segs[ink_gqa3_find_seg(segs, a.ring, row)];
  const device bfloat* kc = (const device bfloat*)bseg.k_cache;
  const device bfloat* vc = (const device bfloat*)bseg.v_cache;
  ink_gqa3_core(q, kc, vc, tab, part_o, part_ml, uint(rpos[row]), bseg.ring, row, kvh, tg.y, a, lane);
}
