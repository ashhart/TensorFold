//! Exact 0-ULP 0-B-TG GQA 3:1 tree-verify attention prep, fused static KV conv+prep, and tree attention.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint TREE_D = 128u, TREE_REL = 16u, TREE_EXTENT = 1024u, TREE_KV_WIDTH = 1024u, TREE_DECODE_TK = 32u;
constant constexpr float TREE_LOG2E = 1.4426950408889634f;

struct InkTreeSeg {
  uint row0, rows, base_pos, pad;
  uint depths[16];
  uint4 conv_taps[16];
  uchar anc_row[16][16];
};

struct InkTreeKvTarget {
  ulong kc, vc;
  uint row0, ring;
};

struct InkTreeConvSeg {
  ulong hist0, raw0, staged0, out0;
  ulong hist1, raw1, staged1, out1;
  uint rows, commit;
};

struct InkPrepTreeArgs {
  uint heads, kv_heads, n_segs, global;
  float qk_clip, rel_clip, floor_pos, alpha, eps;
  uint pad;
};

struct InkStaticKvConvPrepTreeArgs {
  uint heads, kv_heads, global, write_rel, n_segs;
  float qk_clip, rel_clip, floor_pos, alpha, eps;
};

struct InkAttnTreeGqaArgs {
  uint heads, kv_heads, n_segs, window, chunk, chunks;
  float scale;
  uint rows, chunk_max, pad;
};

inline float ink_tree_warp_sum(float v) {
  for (uint o = 16u; o; o >>= 1u) v += simd_shuffle_xor(v, ushort(o));
  return v;
}

inline float ink_tree_warp_max(float v) {
  for (uint o = 16u; o; o >>= 1u) v = max(v, simd_shuffle_xor(v, ushort(o)));
  return v;
}

inline float ink_tree_clip(float ss, float threshold) {
  return fmin(threshold / (precise::sqrt(ss) + 1e-6f), 1.0f);
}

inline float ink_tree_tau(uint pos, bool is_global, float floor_pos, float alpha) {
  return is_global ? 1.0f + alpha * precise::log(max(float(pos + 1u) / floor_pos, 1.0f)) : 1.0f;
}

inline uint ink_tree_decode_chunk(uint pos, uint stride, uint chunk_max) {
  uint chunk = TREE_DECODE_TK;
  const uint cap = chunk_max ? min(max(stride, 1u), 64u) : max(stride, 1u);
  while (chunk < 16384u && pos / chunk >= cap) chunk <<= 1u;
  if (chunk_max && pos >= 4096u && chunk > chunk_max) chunk = chunk_max;
  if (chunk_max) {
    const uint full = max(stride, 1u);
    while (chunk < 16384u && pos / chunk >= full) chunk <<= 1u;
  }
  return chunk;
}

inline uint ink_tree_find_seg(const device InkTreeSeg* segs, uint n_segs, uint row) {
  uint lo = 0u, hi = n_segs;
  while (lo + 1u < hi) {
    const uint mid = (lo + hi) >> 1u;
    if (row < segs[mid].row0) hi = mid;
    else lo = mid;
  }
  return lo;
}

inline void ink_tree_gqa3_step(const thread float4 qv[3], float4 kv, float4 vv, const device bfloat* tab,
    size_t prow0, uint dist, float scale, thread float top[3], thread float total[3], thread float4 acc[3]) {
  const bool in_ext = dist < TREE_EXTENT;
  for (uint g = 0u; g < 3u; ++g) {
    const float dot_score = ink_tree_warp_sum(dot(qv[g], kv));
    const float bias = in_ext ? float(tab[(prow0 + g) * TREE_EXTENT + dist]) : 0.0f;
    const float score = (dot_score * scale + bias) * TREE_LOG2E;
    const float next = max(top[g], score);
    const float a0 = precise::exp2(top[g] - next);
    const float b0 = precise::exp2(score - next);
    const bfloat p = bfloat(b0);
    total[g] = total[g] * a0 + float(p);
    acc[g] = acc[g] * a0 + float(p) * vv;
    top[g] = next;
  }
}

// Multi-segment tree prep: Q/Rel at logical rpos[row], K/V scattered to distinct row slot (base_pos + local_r) % ring.
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_prep_tree(
    const device bfloat* q_raw [[buffer(0)]], const device bfloat* k_raw [[buffer(1)]],
    const device bfloat* v_raw [[buffer(2)]], const device bfloat* rel_raw [[buffer(3)]],
    const device bfloat* q_scale [[buffer(4)]], const device bfloat* rel_scale [[buffer(5)]],
    const device int* rpos [[buffer(6)]], const device InkTreeSeg* tsegs [[buffer(7)]],
    const constant InkTreeKvTarget* targets [[buffer(8)]], device bfloat* q_out [[buffer(9)]],
    device bfloat* rel_out [[buffer(10)]], constant InkPrepTreeArgs& a [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, unit = tg.y, pos = uint(rpos[row]);
  const bool is_global = (a.global & 1u) != 0u;
  const bool write_rel = (a.global & 2u) == 0u;
  const float tau = ink_tree_tau(pos, is_global, a.floor_pos, a.alpha);
  float x[4];
  if (unit < a.heads) {
    const size_t rh = size_t(row) * a.heads + unit;
    for (uint i = 0u; i < 4u; ++i) x[i] = float(q_raw[rh * TREE_D + lane * 4u + i]) * float(q_scale[unit * TREE_D + lane * 4u + i]);
    const float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
    const float f = ink_tree_clip(ink_tree_warp_sum(ss), a.qk_clip);
    for (uint i = 0u; i < 4u; ++i) {
      const bfloat once = bfloat(x[i] * f);
      q_out[rh * TREE_D + lane * 4u + i] = is_global ? bfloat(float(once) * tau) : once;
    }
    if (write_rel) {
      const float r = lane < TREE_REL ? float(rel_raw[rh * TREE_REL + lane]) * float(rel_scale[unit * TREE_REL + lane]) : 0.0f;
      const float rf = ink_tree_clip(ink_tree_warp_sum(r * r), a.rel_clip);
      if (lane < TREE_REL) {
        const bfloat once = bfloat(r * rf);
        rel_out[rh * TREE_REL + lane] = is_global ? bfloat(float(once) * tau) : once;
      }
    }
    return;
  }
  const bool is_k = unit < a.heads + a.kv_heads;
  const uint h = is_k ? unit - a.heads : unit - a.heads - a.kv_heads;
  const device bfloat* kv_src = (is_k ? k_raw : v_raw) + (size_t(row) * a.kv_heads + h) * TREE_D;
  for (uint i = 0u; i < 4u; ++i) x[i] = float(kv_src[lane * 4u + i]);
  const float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
  const float scale = is_k ? ink_tree_clip(ink_tree_warp_sum(ss), a.qk_clip)
                           : precise::rsqrt(ink_tree_warp_sum(ss) / float(TREE_D) + a.eps);
  const uint si = ink_tree_find_seg(tsegs, a.n_segs, row);
  const InkTreeKvTarget tgt = targets[si];
  const uint local_r = row - tsegs[si].row0;
  const uint kv_slot = (tsegs[si].base_pos + local_r) % tgt.ring;
  device bfloat* base_ptr = (device bfloat*)(is_k ? tgt.kc : tgt.vc);
  device bfloat* dst = base_ptr + (size_t(h) * tgt.ring + kv_slot) * TREE_D;
  for (uint i = 0u; i < 4u; ++i) dst[lane * 4u + i] = bfloat(x[i] * scale);
}

// Fused tree static K/V ancestor short-conv + distinct-slot KV write + Q/Rel prep (0 B TG).
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_static_kv_conv_prep_tree(
    const device InkTreeConvSeg* segs [[buffer(0)]], const device bfloat* k_weight [[buffer(1)]],
    const device bfloat* v_weight [[buffer(2)]], const device bfloat* q_raw [[buffer(3)]],
    const device bfloat* rel_raw [[buffer(4)]], const device bfloat* q_scale [[buffer(5)]],
    const device bfloat* rel_scale [[buffer(6)]], const device int* rpos [[buffer(7)]],
    const device InkTreeSeg* tsegs [[buffer(8)]], device bfloat* q_out [[buffer(9)]],
    device bfloat* rel_out [[buffer(10)]], const constant InkTreeKvTarget* targets [[buffer(11)]],
    constant InkStaticKvConvPrepTreeArgs& a [[buffer(12)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint unit = tg.x, seg_idx = tg.y;
  if (seg_idx >= a.n_segs || unit >= a.heads + 2u * a.kv_heads) return;
  const device InkTreeConvSeg& seg = segs[seg_idx];
  const device InkTreeSeg& tseg = tsegs[seg_idx];
  const InkTreeKvTarget tgt = targets[seg_idx];
  const bool is_global = (a.global & 1u) != 0u;
  if (unit < a.heads) {
    float qs[4];
    for (uint i = 0u; i < 4u; ++i) qs[i] = float(q_scale[size_t(unit) * TREE_D + lane * 4u + i]);
    const float rs = (a.write_rel != 0u && lane < TREE_REL) ? float(rel_scale[size_t(unit) * TREE_REL + lane]) : 0.0f;
    for (uint r = 0u; r < seg.rows; ++r) {
      const uint row = tgt.row0 + r;
      const uint pos = uint(rpos[row]);
      const float tau = ink_tree_tau(pos, is_global, a.floor_pos, a.alpha);
      const size_t rh = size_t(row) * a.heads + unit;
      float x[4];
      for (uint i = 0u; i < 4u; ++i) x[i] = float(q_raw[rh * TREE_D + lane * 4u + i]) * qs[i];
      const float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
      const float f = ink_tree_clip(ink_tree_warp_sum(ss), a.qk_clip);
      for (uint i = 0u; i < 4u; ++i) {
        const bfloat once = bfloat(x[i] * f);
        q_out[rh * TREE_D + lane * 4u + i] = is_global ? bfloat(float(once) * tau) : once;
      }
      if (a.write_rel != 0u) {
        const float rv = lane < TREE_REL ? float(rel_raw[rh * TREE_REL + lane]) * rs : 0.0f;
        const float rf = ink_tree_clip(ink_tree_warp_sum(rv * rv), a.rel_clip);
        if (lane < TREE_REL) {
          const bfloat once = bfloat(rv * rf);
          rel_out[rh * TREE_REL + lane] = is_global ? bfloat(float(once) * tau) : once;
        }
      }
    }
    return;
  }
  const bool key = unit < a.heads + a.kv_heads;
  const uint h = key ? unit - a.heads : unit - a.heads - a.kv_heads;
  device bfloat* hist = (device bfloat*)(key ? seg.hist0 : seg.hist1);
  const device bfloat* raw = (const device bfloat*)(key ? seg.raw0 : seg.raw1);
  device bfloat* staged = (device bfloat*)(key ? seg.staged0 : seg.staged1);
  const device bfloat* weight = key ? k_weight : v_weight;
  device bfloat* kv_base = (device bfloat*)(key ? tgt.kc : tgt.vc) + size_t(h) * tgt.ring * TREE_D;
  const uint c0 = h * TREE_D + lane * 4u;
  float w0[4], w1[4], w2[4], w3[4];
  for (uint i = 0u; i < 4u; ++i) {
    const uint c = c0 + i;
    staged[c] = hist[c];
    staged[TREE_KV_WIDTH + c] = hist[TREE_KV_WIDTH + c];
    staged[2u * TREE_KV_WIDTH + c] = hist[2u * TREE_KV_WIDTH + c];
    w0[i] = float(weight[size_t(c) * 4u + 0u]);
    w1[i] = float(weight[size_t(c) * 4u + 1u]);
    w2[i] = float(weight[size_t(c) * 4u + 2u]);
    w3[i] = float(weight[size_t(c) * 4u + 3u]);
  }
  const float norm = precise::sqrt(5.0f);
  for (uint r = 0u; r < seg.rows; ++r) {
    const uint4 idx = tseg.conv_taps[r];
    float x[4];
    for (uint i = 0u; i < 4u; ++i) {
      const uint c = c0 + i;
      const bfloat t3 = raw[size_t(r) * TREE_KV_WIDTH + c];
      staged[size_t(3u + r) * TREE_KV_WIDTH + c] = t3;
      const bfloat t0 = staged[size_t(idx.x) * TREE_KV_WIDTH + c];
      const bfloat t1 = staged[size_t(idx.y) * TREE_KV_WIDTH + c];
      const bfloat t2 = staged[size_t(idx.z) * TREE_KV_WIDTH + c];
      float sum = float(t3);
      sum += w0[i] * float(t0);
      sum += w1[i] * float(t1);
      sum += w2[i] * float(t2);
      sum += w3[i] * float(t3);
      x[i] = float(bfloat(precise::divide(sum, norm)));
    }
    const float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
    const float sum_ss = ink_tree_warp_sum(ss);
    const float scale = key ? ink_tree_clip(sum_ss, a.qk_clip)
                            : precise::rsqrt(sum_ss / float(TREE_D) + a.eps);
    const uint kv_slot = (tseg.base_pos + r) % tgt.ring;
    device bfloat* dst = kv_base + size_t(kv_slot) * TREE_D + lane * 4u;
    for (uint i = 0u; i < 4u; ++i) dst[i] = bfloat(x[i] * scale);
  }
  if (seg.commit != 0u) {
    for (uint i = 0u; i < 4u; ++i) {
      const uint c = c0 + i;
      hist[c] = staged[size_t(seg.rows) * TREE_KV_WIDTH + c];
      hist[TREE_KV_WIDTH + c] = staged[size_t(seg.rows + 1u) * TREE_KV_WIDTH + c];
      hist[2u * TREE_KV_WIDTH + c] = staged[size_t(seg.rows + 2u) * TREE_KV_WIDTH + c];
    }
  }
}

// Exact 0-ULP 0-TG 3:1 GQA tree attention across 1..64 segments; feeds tf_ink2_merge unchanged.
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_tree_gqa(
    const device bfloat* q [[buffer(0)]], const device bfloat* tab [[buffer(1)]],
    const device InkTreeSeg* tsegs [[buffer(2)]], const constant InkTreeKvTarget* targets [[buffer(3)]],
    device float* part_o [[buffer(4)]], device float2* part_ml [[buffer(5)]],
    constant InkAttnTreeGqaArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint rkvh = tg.x, row = rkvh / a.kv_heads, kvh = rkvh % a.kv_heads, chunk_idx = tg.y;
  if (row >= a.rows) return;
  const uint si = ink_tree_find_seg(tsegs, a.n_segs, row);
  const device InkTreeSeg& tseg = tsegs[si];
  const InkTreeKvTarget tgt = targets[si];
  const uint local_r = row - tseg.row0;
  const uint pos = tseg.base_pos + tseg.depths[local_r];
  const uint ring = tgt.ring;
  const uint chunk = a.chunk ? a.chunk : ink_tree_decode_chunk(pos, a.chunks, a.chunk_max);
  const uint lo = a.window && pos + 1u > a.window ? pos + 1u - a.window : 0u;
  const uint first = a.window ? lo / chunk : 0u;
  const uint c = first + chunk_idx;
  if (c > pos / chunk || (a.window && c < lo / chunk)) return;
  const uint from = max(lo, c * chunk), to = min(pos + 1u, (c + 1u) * chunk);
  const device bfloat* kc = (const device bfloat*)tgt.kc;
  const device bfloat* vc = (const device bfloat*)tgt.vc;
  const size_t head = size_t(kvh) * ring * TREE_D;
  const size_t prow0 = size_t(row) * a.heads + size_t(kvh) * 3u;
  float4 qv[3];
  for (uint g = 0u; g < 3u; ++g) qv[g] = float4(*(const device bfloat4*)(q + (prow0 + g) * TREE_D + lane * 4u));
  float4 acc[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
  float top[3] = { -INFINITY, -INFINITY, -INFINITY };
  float total[3] = { 0.0f, 0.0f, 0.0f };
  const uint pfx_to = min(to, tseg.base_pos);
  if (from < pfx_to) {
    uint phys = from % ring;
    for (uint kp = from; kp < pfx_to; ++kp) {
      const size_t at = head + size_t(phys) * TREE_D + lane * 4u;
      const float4 kv = float4(*(const device bfloat4*)(kc + at));
      const float4 vv = float4(*(const device bfloat4*)(vc + at));
      ink_tree_gqa3_step(qv, kv, vv, tab, prow0, pos - kp, a.scale, top, total, acc);
      if (++phys == ring) phys = 0u;
    }
  }
  const uint tree_from = max(from, tseg.base_pos);
  for (uint kp = tree_from; kp < to; ++kp) {
    const uint anc = uint(tseg.anc_row[local_r][kp - tseg.base_pos]);
    const uint phys = (tseg.base_pos + anc) % ring;
    const size_t at = head + size_t(phys) * TREE_D + lane * 4u;
    const float4 kv = float4(*(const device bfloat4*)(kc + at));
    const float4 vv = float4(*(const device bfloat4*)(vc + at));
    ink_tree_gqa3_step(qv, kv, vv, tab, prow0, pos - kp, a.scale, top, total, acc);
  }
  for (uint g = 0u; g < 3u; ++g) {
    const size_t slot = (prow0 + g) * a.chunks + chunk_idx;
    if (lane == 0u) part_ml[slot] = float2(top[g], total[g]);
    *(device float4*)(part_o + slot * TREE_D + lane * 4u) = acc[g];
  }
}
