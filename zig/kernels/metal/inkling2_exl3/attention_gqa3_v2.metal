//! GQA3 V2 decode attention: R=2 6-lane-SFU attention (0B TG), 1-lane merge (<=784B TG), bfloat4 rel_table.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint V2_D = 128u, V2_REL = 16u, V2_EXTENT = 1024u, V2_DECODE_TK = 32u;
constant constexpr float V2_LOG2E = 1.4426950408889634f;

struct InkV2Seg {
  int row0, n, p0, pad;
  long off;
};

struct InkV2BatchedSeg {
  ulong k_cache, v_cache;
  int row0, n, p0;
  uint ring;
};

struct InkV2RowPair {
  uint seg_idx, r0, has_r1, pad;
};

struct InkV2AttnArgs {
  uint heads, kv_heads, ring, window, chunk, c0, chunks;
  float scale;
  uint rows, chunk_max;
};

struct InkV2RelTableArgs {
  uint heads, global;
  float rel_clip, floor_pos, alpha;
  uint clamp_pos;
};

struct InkV2MergeArgs {
  uint heads, window, chunk, c0, chunks, subs, chunk_max;
};

inline float v2_warp_sum(float v) {
  for (uint o = 16u; o; o >>= 1u) v += simd_shuffle_xor(v, ushort(o));
  return v;
}

inline float v2_clip_factor(float ss, float threshold) {
  return fmin(threshold / (precise::sqrt(ss) + 1e-6f), 1.0f);
}

inline uint v2_decode_chunk(uint pos, uint stride, uint chunk_max) {
  uint chunk = V2_DECODE_TK;
  const uint cap = chunk_max ? min(max(stride, 1u), 64u) : max(stride, 1u);
  while (chunk < 16384u && pos / chunk >= cap) chunk <<= 1u;
  if (chunk_max && pos >= 4096u && chunk > chunk_max) chunk = chunk_max;
  if (chunk_max) {
    const uint full = max(stride, 1u);
    while (chunk < 16384u && pos / chunk >= full) chunk <<= 1u;
  }
  return chunk;
}

// Vectorized bfloat4 relative-bias table from raw rel projections with optional min(1024, pos+1) clamp (64 B TG).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_rel_table_from_raw_v2(
    const device bfloat* rel_raw [[buffer(0)]], const device bfloat* rel_scale [[buffer(1)]],
    const device int* rpos [[buffer(2)]], const device bfloat* proj [[buffer(3)]],
    device bfloat* tab [[buffer(4)]], constant InkV2RelTableArgs& a [[buffer(5)]],
    uint rh [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float sr[V2_REL];
  const uint row = rh / a.heads;
  const uint pos = uint(rpos[row]);
  if (t < 32u) {
    const uint unit = rh % a.heads;
    const float tau = a.global ? 1.0f + a.alpha * precise::log(max(float(pos + 1u) / a.floor_pos, 1.0f)) : 1.0f;
    const float r = t < V2_REL ? float(rel_raw[size_t(rh) * V2_REL + t]) * float(rel_scale[size_t(unit) * V2_REL + t]) : 0.0f;
    const float rf = v2_clip_factor(v2_warp_sum(r * r), a.rel_clip);
    if (t < V2_REL) {
      const bfloat once = bfloat(r * rf);
      const bfloat out = a.global ? bfloat(float(once) * tau) : once;
      sr[t] = float(out);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint d4 = t * 4u;
  const uint limit = a.clamp_pos != 0u ? min(V2_EXTENT, pos + 1u) : V2_EXTENT;
  if (d4 >= limit) return;
  float r[V2_REL];
  for (uint j = 0u; j < V2_REL; ++j) r[j] = sr[j];
  float4 acc = float4(0.0f);
  for (uint j = 0u; j < V2_REL; ++j) acc += r[j] * float4(*(const device bfloat4*)(proj + size_t(j) * V2_EXTENT + d4));
  *(device bfloat4*)(tab + size_t(rh) * V2_EXTENT + d4) = bfloat4(acc);
}

inline void v2_step1(float4 kv, float4 vv, const thread float4 (&qv)[3], const device bfloat* tab,
                     size_t prow, uint dist, float scale, uint lane,
                     thread float& top_l, thread float& tot_l, thread float4 (&acc)[3]) {
  const float d0 = v2_warp_sum(dot(qv[0], kv));
  const float d1 = v2_warp_sum(dot(qv[1], kv));
  const float d2 = v2_warp_sum(dot(qv[2], kv));
  float a_s = 0.0f, p_s = 0.0f;
  if (lane < 3u) {
    const float dl = (lane == 0u) ? d0 : ((lane == 1u) ? d1 : d2);
    const float bias = (dist < V2_EXTENT) ? float(tab[(prow + lane) * V2_EXTENT + dist]) : 0.0f;
    const float sc = (dl * scale + bias) * V2_LOG2E;
    const float nx = max(top_l, sc);
    a_s = precise::exp2(top_l - nx);
    p_s = float(bfloat(precise::exp2(sc - nx)));
    tot_l = tot_l * a_s + p_s;
    top_l = nx;
  }
  for (uint g = 0u; g < 3u; ++g) {
    const float a0 = simd_broadcast(a_s, ushort(g));
    const float p0 = simd_broadcast(p_s, ushort(g));
    acc[g] = acc[g] * a0 + p0 * vv;
  }
}

inline void v2_step2(float4 kv, float4 vv, const thread float4 (&q0)[3], const thread float4 (&q1)[3],
                     const device bfloat* tab, size_t prow0, size_t prow1, uint dist0, uint dist1,
                     float scale, uint lane, thread float& top_l, thread float& tot_l,
                     thread float4 (&acc0)[3], thread float4 (&acc1)[3]) {
  const float d00 = v2_warp_sum(dot(q0[0], kv));
  const float d01 = v2_warp_sum(dot(q0[1], kv));
  const float d02 = v2_warp_sum(dot(q0[2], kv));
  const float d10 = v2_warp_sum(dot(q1[0], kv));
  const float d11 = v2_warp_sum(dot(q1[1], kv));
  const float d12 = v2_warp_sum(dot(q1[2], kv));
  float a_s = 0.0f, p_s = 0.0f;
  if (lane < 6u) {
    const uint is1 = lane >= 3u ? 1u : 0u;
    const uint g = is1 != 0u ? (lane - 3u) : lane;
    const float dl = is1 != 0u ? (g == 0u ? d10 : (g == 1u ? d11 : d12)) : (g == 0u ? d00 : (g == 1u ? d01 : d02));
    const uint dst = is1 != 0u ? dist1 : dist0;
    const size_t pr = (is1 != 0u ? prow1 : prow0) + g;
    const float bias = (dst < V2_EXTENT) ? float(tab[pr * V2_EXTENT + dst]) : 0.0f;
    const float sc = (dl * scale + bias) * V2_LOG2E;
    const float nx = max(top_l, sc);
    a_s = precise::exp2(top_l - nx);
    p_s = float(bfloat(precise::exp2(sc - nx)));
    tot_l = tot_l * a_s + p_s;
    top_l = nx;
  }
  for (uint g = 0u; g < 3u; ++g) {
    const float a0 = simd_broadcast(a_s, ushort(g));
    const float p0 = simd_broadcast(p_s, ushort(g));
    acc0[g] = acc0[g] * a0 + p0 * vv;
  }
  for (uint g = 0u; g < 3u; ++g) {
    const float a1 = simd_broadcast(a_s, ushort(3u + g));
    const float p1 = simd_broadcast(p_s, ushort(3u + g));
    acc1[g] = acc1[g] * a1 + p1 * vv;
  }
}

// Single-row 3-lane-SFU 2x-unrolled wrap-free GQA3 core (0 B TG, 0-ULP).
inline void v2_core_r1(const device bfloat* q, const device bfloat* kc, const device bfloat* vc,
                       const device bfloat* tab, device float* part_o, device float2* part_ml,
                       uint pos, uint ring, uint row, uint kvh, uint chunk_idx,
                       constant InkV2AttnArgs& a, uint lane) {
  const uint chunk = a.chunk ? a.chunk : v2_decode_chunk(pos, a.chunks, a.chunk_max);
  const uint lo = a.window && pos + 1u > a.window ? pos + 1u - a.window : 0u;
  const uint first = a.window ? lo / chunk : a.c0;
  const uint c = first + chunk_idx;
  if (c > pos / chunk || (a.window && c < lo / chunk)) return;
  const uint from = max(lo, c * chunk), to = min(pos + 1u, (c + 1u) * chunk);
  const size_t head = size_t(kvh) * ring * V2_D;
  const size_t prow = size_t(row) * a.heads + size_t(kvh) * 3u;
  float4 qv[3];
  for (uint g = 0u; g < 3u; ++g) qv[g] = float4(*(const device bfloat4*)(q + (prow + g) * V2_D + lane * 4u));
  float4 acc[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
  float top_l = -INFINITY, tot_l = 0.0f;
  uint kp = from;
  uint phys = from % ring;
  while (kp < to) {
    const uint seg_len = min(to - kp, ring - phys);
    const uint seg_end = kp + seg_len;
    const device bfloat* kp_ptr = kc + head + size_t(phys) * V2_D + lane * 4u;
    const device bfloat* vp_ptr = vc + head + size_t(phys) * V2_D + lane * 4u;
    uint k = kp;
    while (k + 1u < seg_end) {
      const float4 k0 = float4(*(const device bfloat4*)kp_ptr);
      const float4 v0 = float4(*(const device bfloat4*)vp_ptr);
      const float4 k1 = float4(*(const device bfloat4*)(kp_ptr + V2_D));
      const float4 v1 = float4(*(const device bfloat4*)(vp_ptr + V2_D));
      v2_step1(k0, v0, qv, tab, prow, pos - k, a.scale, lane, top_l, tot_l, acc);
      v2_step1(k1, v1, qv, tab, prow, pos - (k + 1u), a.scale, lane, top_l, tot_l, acc);
      kp_ptr += 2u * V2_D;
      vp_ptr += 2u * V2_D;
      k += 2u;
    }
    if (k < seg_end) {
      const float4 k0 = float4(*(const device bfloat4*)kp_ptr);
      const float4 v0 = float4(*(const device bfloat4*)vp_ptr);
      v2_step1(k0, v0, qv, tab, prow, pos - k, a.scale, lane, top_l, tot_l, acc);
    }
    kp = seg_end;
    phys = 0u;
  }
  if (lane < 3u) part_ml[(prow + lane) * a.chunks + chunk_idx] = float2(top_l, tot_l);
  for (uint g = 0u; g < 3u; ++g) *(device float4*)(part_o + ((prow + g) * a.chunks + chunk_idx) * V2_D + lane * 4u) = acc[g];
}

// Two-row 6-lane-SFU 2x-unrolled wrap-free GQA3 core sharing every K/V load across r0 and r1 (0 B TG, 0-ULP).
inline void v2_core_pair(const device bfloat* q, const device bfloat* kc, const device bfloat* vc,
                         const device bfloat* tab, device float* part_o, device float2* part_ml,
                         const device int* rpos, uint ring, uint r0, uint has_r1, uint kvh,
                         uint chunk_idx, constant InkV2AttnArgs& a, uint lane) {
  const uint pos0 = uint(rpos[r0]);
  if (has_r1 == 0u) {
    v2_core_r1(q, kc, vc, tab, part_o, part_ml, pos0, ring, r0, kvh, chunk_idx, a, lane);
    return;
  }
  const uint r1 = r0 + 1u;
  const uint pos1 = uint(rpos[r1]);
  const uint chunk0 = a.chunk ? a.chunk : v2_decode_chunk(pos0, a.chunks, a.chunk_max);
  const uint chunk1 = a.chunk ? a.chunk : v2_decode_chunk(pos1, a.chunks, a.chunk_max);
  const uint lo0 = a.window && pos0 + 1u > a.window ? pos0 + 1u - a.window : 0u;
  const uint lo1 = a.window && pos1 + 1u > a.window ? pos1 + 1u - a.window : 0u;
  const uint first0 = a.window ? lo0 / chunk0 : a.c0;
  const uint first1 = a.window ? lo1 / chunk1 : a.c0;
  if (chunk0 != chunk1 || first0 != first1) {
    v2_core_r1(q, kc, vc, tab, part_o, part_ml, pos0, ring, r0, kvh, chunk_idx, a, lane);
    v2_core_r1(q, kc, vc, tab, part_o, part_ml, pos1, ring, r1, kvh, chunk_idx, a, lane);
    return;
  }
  const uint c = first0 + chunk_idx;
  const bool v0 = (c <= pos0 / chunk0) && !(a.window && c < lo0 / chunk0);
  const bool v1 = (c <= pos1 / chunk1) && !(a.window && c < lo1 / chunk1);
  if (!v0 && !v1) return;
  if (v0 && !v1) {
    v2_core_r1(q, kc, vc, tab, part_o, part_ml, pos0, ring, r0, kvh, chunk_idx, a, lane);
    return;
  }
  if (!v0 && v1) {
    v2_core_r1(q, kc, vc, tab, part_o, part_ml, pos1, ring, r1, kvh, chunk_idx, a, lane);
    return;
  }
  const uint from0 = max(lo0, c * chunk0), to0 = min(pos0 + 1u, (c + 1u) * chunk0);
  const uint from1 = max(lo1, c * chunk0), to1 = min(pos1 + 1u, (c + 1u) * chunk0);
  const uint sh_from = max(from0, from1), sh_to = min(to0, to1);
  if (sh_from >= sh_to) {
    v2_core_r1(q, kc, vc, tab, part_o, part_ml, pos0, ring, r0, kvh, chunk_idx, a, lane);
    v2_core_r1(q, kc, vc, tab, part_o, part_ml, pos1, ring, r1, kvh, chunk_idx, a, lane);
    return;
  }
  const size_t head = size_t(kvh) * ring * V2_D;
  const size_t prow0 = size_t(r0) * a.heads + size_t(kvh) * 3u;
  const size_t prow1 = size_t(r1) * a.heads + size_t(kvh) * 3u;
  float4 q0[3], q1[3];
  for (uint g = 0u; g < 3u; ++g) {
    q0[g] = float4(*(const device bfloat4*)(q + (prow0 + g) * V2_D + lane * 4u));
    q1[g] = float4(*(const device bfloat4*)(q + (prow1 + g) * V2_D + lane * 4u));
  }
  float4 acc0[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
  float4 acc1[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
  float top_l = -INFINITY, tot_l = 0.0f;
  for (uint kp = from0; kp < sh_from; ++kp) {
    const size_t at = head + size_t(kp % ring) * V2_D + lane * 4u;
    const float4 kv = float4(*(const device bfloat4*)(kc + at));
    const float4 vv = float4(*(const device bfloat4*)(vc + at));
    v2_step1(kv, vv, q0, tab, prow0, pos0 - kp, a.scale, lane, top_l, tot_l, acc0);
  }
  for (uint kp = from1; kp < sh_from; ++kp) {
    const size_t at = head + size_t(kp % ring) * V2_D + lane * 4u;
    const float4 kv = float4(*(const device bfloat4*)(kc + at));
    const float4 vv = float4(*(const device bfloat4*)(vc + at));
    const float d0 = v2_warp_sum(dot(q1[0], kv));
    const float d1 = v2_warp_sum(dot(q1[1], kv));
    const float d2 = v2_warp_sum(dot(q1[2], kv));
    float a_s = 0.0f, p_s = 0.0f;
    if (lane >= 3u && lane < 6u) {
      const uint g = lane - 3u;
      const float dl = (g == 0u) ? d0 : ((g == 1u) ? d1 : d2);
      const uint dist = pos1 - kp;
      const float bias = (dist < V2_EXTENT) ? float(tab[(prow1 + g) * V2_EXTENT + dist]) : 0.0f;
      const float sc = (dl * a.scale + bias) * V2_LOG2E;
      const float nx = max(top_l, sc);
      a_s = precise::exp2(top_l - nx);
      p_s = float(bfloat(precise::exp2(sc - nx)));
      tot_l = tot_l * a_s + p_s;
      top_l = nx;
    }
    for (uint g = 0u; g < 3u; ++g) {
      const float a1 = simd_broadcast(a_s, ushort(3u + g));
      const float p1 = simd_broadcast(p_s, ushort(3u + g));
      acc1[g] = acc1[g] * a1 + p1 * vv;
    }
  }
  uint kp = sh_from;
  uint phys = sh_from % ring;
  while (kp < sh_to) {
    const uint seg_len = min(sh_to - kp, ring - phys);
    const uint seg_end = kp + seg_len;
    const device bfloat* kp_ptr = kc + head + size_t(phys) * V2_D + lane * 4u;
    const device bfloat* vp_ptr = vc + head + size_t(phys) * V2_D + lane * 4u;
    uint k = kp;
    while (k + 1u < seg_end) {
      const float4 k0 = float4(*(const device bfloat4*)kp_ptr);
      const float4 v0_val = float4(*(const device bfloat4*)vp_ptr);
      const float4 k1 = float4(*(const device bfloat4*)(kp_ptr + V2_D));
      const float4 v1_val = float4(*(const device bfloat4*)(vp_ptr + V2_D));
      v2_step2(k0, v0_val, q0, q1, tab, prow0, prow1, pos0 - k, pos1 - k, a.scale, lane, top_l, tot_l, acc0, acc1);
      v2_step2(k1, v1_val, q0, q1, tab, prow0, prow1, pos0 - (k + 1u), pos1 - (k + 1u), a.scale, lane, top_l, tot_l, acc0, acc1);
      kp_ptr += 2u * V2_D;
      vp_ptr += 2u * V2_D;
      k += 2u;
    }
    if (k < seg_end) {
      const float4 k0 = float4(*(const device bfloat4*)kp_ptr);
      const float4 v0_val = float4(*(const device bfloat4*)vp_ptr);
      v2_step2(k0, v0_val, q0, q1, tab, prow0, prow1, pos0 - k, pos1 - k, a.scale, lane, top_l, tot_l, acc0, acc1);
    }
    kp = seg_end;
    phys = 0u;
  }
  for (uint k = sh_to; k < to0; ++k) {
    const size_t at = head + size_t(k % ring) * V2_D + lane * 4u;
    const float4 kv = float4(*(const device bfloat4*)(kc + at));
    const float4 vv = float4(*(const device bfloat4*)(vc + at));
    v2_step1(kv, vv, q0, tab, prow0, pos0 - k, a.scale, lane, top_l, tot_l, acc0);
  }
  for (uint k = sh_to; k < to1; ++k) {
    const size_t at = head + size_t(k % ring) * V2_D + lane * 4u;
    const float4 kv = float4(*(const device bfloat4*)(kc + at));
    const float4 vv = float4(*(const device bfloat4*)(vc + at));
    const float d0 = v2_warp_sum(dot(q1[0], kv));
    const float d1 = v2_warp_sum(dot(q1[1], kv));
    const float d2 = v2_warp_sum(dot(q1[2], kv));
    float a_s = 0.0f, p_s = 0.0f;
    if (lane >= 3u && lane < 6u) {
      const uint g = lane - 3u;
      const float dl = (g == 0u) ? d0 : ((g == 1u) ? d1 : d2);
      const uint dist = pos1 - k;
      const float bias = (dist < V2_EXTENT) ? float(tab[(prow1 + g) * V2_EXTENT + dist]) : 0.0f;
      const float sc = (dl * a.scale + bias) * V2_LOG2E;
      const float nx = max(top_l, sc);
      a_s = precise::exp2(top_l - nx);
      p_s = float(bfloat(precise::exp2(sc - nx)));
      tot_l = tot_l * a_s + p_s;
      top_l = nx;
    }
    for (uint g = 0u; g < 3u; ++g) {
      const float a1 = simd_broadcast(a_s, ushort(3u + g));
      const float p1 = simd_broadcast(p_s, ushort(3u + g));
      acc1[g] = acc1[g] * a1 + p1 * vv;
    }
  }
  if (lane < 3u) part_ml[(prow0 + lane) * a.chunks + chunk_idx] = float2(top_l, tot_l);
  if (lane >= 3u && lane < 6u) part_ml[(prow1 + (lane - 3u)) * a.chunks + chunk_idx] = float2(top_l, tot_l);
  for (uint g = 0u; g < 3u; ++g) {
    *(device float4*)(part_o + ((prow0 + g) * a.chunks + chunk_idx) * V2_D + lane * 4u) = acc0[g];
    *(device float4*)(part_o + ((prow1 + g) * a.chunks + chunk_idx) * V2_D + lane * 4u) = acc1[g];
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_gqa3_v2(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* tab [[buffer(3)]],
    const device InkV2Seg* segs [[buffer(4)]], device float* part_o [[buffer(5)]],
    device float2* part_ml [[buffer(6)]], const device int* rpos [[buffer(7)]],
    const device int* rseg [[buffer(8)]], constant InkV2AttnArgs& a [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint pkvh = tg.x, pair_idx = pkvh / a.kv_heads, kvh = pkvh % a.kv_heads;
  const uint r0 = pair_idx * 2u;
  if (r0 >= a.rows) return;
  const int seg0 = rseg[r0];
  const uint has_r1 = (r0 + 1u < a.rows && rseg[r0 + 1u] == seg0) ? 1u : 0u;
  const InkV2Seg s = segs[seg0];
  v2_core_pair(q, kc + s.off, vc + s.off, tab, part_o, part_ml, rpos, a.ring, r0, has_r1, kvh, tg.y, a, lane);
  if (r0 + 1u < a.rows && has_r1 == 0u) {
    const InkV2Seg s1 = segs[rseg[r0 + 1u]];
    v2_core_r1(q, kc + s1.off, vc + s1.off, tab, part_o, part_ml, uint(rpos[r0 + 1u]), a.ring, r0 + 1u, kvh, tg.y, a, lane);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_gqa3_v2_batched(const device bfloat* q [[buffer(0)]], const device bfloat* tab [[buffer(1)]],
    constant InkV2BatchedSeg* segs [[buffer(2)]], constant InkV2RowPair* pairs [[buffer(3)]],
    device float* part_o [[buffer(4)]], device float2* part_ml [[buffer(5)]],
    const device int* rpos [[buffer(6)]], constant InkV2AttnArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint pkvh = tg.x, pair_idx = pkvh / a.kv_heads, kvh = pkvh % a.kv_heads;
  if (pair_idx >= a.rows) return;
  const InkV2RowPair rp = pairs[pair_idx];
  const InkV2BatchedSeg bseg = segs[rp.seg_idx];
  const device bfloat* kc = (const device bfloat*)bseg.k_cache;
  const device bfloat* vc = (const device bfloat*)bseg.v_cache;
  v2_core_pair(q, kc, vc, tab, part_o, part_ml, rpos, bseg.ring, rp.r0, rp.has_r1, kvh, tg.y, a, lane);
}
