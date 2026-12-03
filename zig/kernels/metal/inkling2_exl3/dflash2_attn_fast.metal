// DFlash2 Fast Hold decode attention/prep kernels (TF_INK_DF2_FAST_HOLD): 0-ULP bit-exact.
#include <metal_stdlib>
using namespace metal;

#define DF_FAST_UNROLL_4 _Pragma("clang loop unroll(full)")

struct df_f_prep_args { uint rows, heads, kv_heads, pos0, stride, q_off, k_off, v_off, ring; float eps, theta; };
struct df_f_blk_desc { ulong k_ptr, v_ptr; uint anchor, first, blocks, hi, from, row_base; };
struct df_f_prep_batch_args { uint rows, heads, kv_heads, stride, q_off, k_off, v_off, ring, n_blocks; float eps, theta; };
struct df_f_dvec_args { uint rows, pos0, heads, groups, blocks, first, hi, window, ring; float scale; uint from; };
struct df_f_dvec_xsum_args { uint rows, pos0, heads, groups, blocks, first, hi, window, ring; float scale; uint from, xs_stride, xs_row0, pad; };
struct df_f_dvec_batch_args { uint rows, heads, groups, max_blocks, window, ring, n_blocks; float scale; };
struct df_f_dvec_batch_xsum_args { uint rows, heads, groups, max_blocks, window, ring, n_blocks; float scale; uint xs_stride, pad; };

inline void df_f_rope_norm_128(const device bfloat* src, const device bfloat* w, uint p, float eps, float theta,
                               device bfloat* y, uint lane, threadgroup float* nrm) {
  float v[4];
  float sum = 0.0f;
  for (uint j = 0u; j < 4u; ++j) {
    v[j] = float(src[lane + 32u * j]);
    sum = fma(v[j], v[j], sum);
  }
  const float inv = precise::rsqrt(simd_sum(sum) / 128.0f + eps);
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    nrm[d] = float(bfloat(float(w[d]) * float(bfloat(v[j] * inv))));
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const float a0 = float(p) * (1.0f / precise::pow(theta, float(2u * lane) / 128.0f));
  const float c0 = float(bfloat(precise::cos(a0))), s0 = float(bfloat(precise::sin(a0)));
  const float a1 = float(p) * (1.0f / precise::pow(theta, float(2u * (lane + 32u)) / 128.0f));
  const float c1 = float(bfloat(precise::cos(a1))), s1 = float(bfloat(precise::sin(a1)));
  const uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
  y[d0] = bfloat(float(bfloat(nrm[d0] * c0)) + float(bfloat((-nrm[d2]) * s0)));
  y[d1] = bfloat(float(bfloat(nrm[d1] * c1)) + float(bfloat((-nrm[d3]) * s1)));
  y[d2] = bfloat(float(bfloat(nrm[d2] * c0)) + float(bfloat(nrm[d0] * s0)));
  y[d3] = bfloat(float(bfloat(nrm[d3] * c1)) + float(bfloat(nrm[d1] * s1)));
}

// 2x-fewer-SFU single-block Q/K per-head RMSNorm + RoPE + KV ring scatter (0-ULP to df_prep).
[[kernel, max_total_threads_per_threadgroup(32)]]
void df_prep_fast(const device bfloat* X [[buffer(0)]], const device bfloat* qw [[buffer(1)]],
    const device bfloat* kw [[buffer(2)]], constant df_f_prep_args& a [[buffer(3)]], device bfloat* Q [[buffer(4)]],
    device bfloat* K [[buffer(5)]], device bfloat* V [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y;
  if (unit >= a.heads + a.kv_heads || row >= a.rows) return;
  const bool is_q = unit < a.heads;
  const uint head = is_q ? unit : unit - a.heads;
  const device bfloat* src = X + (size_t)row * a.stride + (is_q ? a.q_off : a.k_off) + (size_t)head * 128u;
  const uint p = a.pos0 + row;
  const size_t slot = p % a.ring;
  device bfloat* y = is_q ? Q + ((size_t)row * a.heads + head) * 128u : K + (slot * a.kv_heads + head) * 128u;
  threadgroup float nrm[128];
  df_f_rope_norm_128(src, is_q ? qw : kw, p, a.eps, a.theta, y, lane, nrm);
  if (is_q) return;
  const device bfloat* vs = X + (size_t)row * a.stride + a.v_off + (size_t)head * 128u;
  device bfloat* vd = V + (slot * a.kv_heads + head) * 128u;
  for (uint j = 0u; j < 4u; ++j) vd[lane + 32u * j] = vs[lane + 32u * j];
}

// 2x-fewer-SFU batched multi-stream Q/K per-head RMSNorm + RoPE + KV ring scatter (0-ULP to df_prep_batch).
[[kernel, max_total_threads_per_threadgroup(32)]]
void df_prep_batch_fast(const device bfloat* X [[buffer(0)]], const device bfloat* qw [[buffer(1)]],
    const device bfloat* kw [[buffer(2)]], constant df_f_prep_batch_args& a [[buffer(3)]],
    constant df_f_blk_desc* descs [[buffer(4)]], device bfloat* Q [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y, s = tg.z;
  if (unit >= a.heads + a.kv_heads || row >= a.rows || s >= a.n_blocks) return;
  const df_f_blk_desc desc = descs[s];
  const bool is_q = unit < a.heads;
  const uint head = is_q ? unit : unit - a.heads;
  const size_t r = (size_t)desc.row_base + row;
  const device bfloat* src = X + r * a.stride + (is_q ? a.q_off : a.k_off) + (size_t)head * 128u;
  const uint p = desc.anchor + row;
  const size_t slot = p % a.ring;
  device bfloat* K = (device bfloat*)desc.k_ptr;
  device bfloat* y = is_q ? Q + (r * a.heads + head) * 128u : K + (slot * a.kv_heads + head) * 128u;
  threadgroup float nrm[128];
  df_f_rope_norm_128(src, is_q ? qw : kw, p, a.eps, a.theta, y, lane, nrm);
  if (is_q) return;
  const device bfloat* vs = X + r * a.stride + a.v_off + (size_t)head * 128u;
  device bfloat* vd = (device bfloat*)desc.v_ptr + (slot * a.kv_heads + head) * 128u;
  for (uint j = 0u; j < 4u; ++j) vd[lane + 32u * j] = vs[lane + 32u * j];
}

// Single-block exact 1-block direct attention + o_proj xsum (1KB TG, 0 TG barriers, 0-ULP to df_draft_vec + df_merg
[[kernel, max_total_threads_per_threadgroup(128)]]
void df_draft_direct1_xsum(const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]], constant df_f_dvec_xsum_args& a [[buffer(3)]],
    device bfloat* O [[buffer(4)]], device float* XS [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint kv = tg.x, row = tg.y;
  const uint G = a.heads / a.groups, head = kv * G + g;
  const uint p = a.pos0 + row;
  const uint lo = max(p + 1u > a.window ? p + 1u - a.window : 0u, a.from);
  const uint from = max(lo, a.first * 128u), to = min(a.hi, a.first * 128u + 128u);
  const size_t ld = (size_t)a.groups * 128u;
  const float4 qv = a.scale * float4(*(const device bfloat4*)(Q + ((size_t)row * a.heads + head) * 128u + 4u * lane));
  float4 acc = 0.0f;
  float top = -INFINITY, mass = 0.0f;
  for (uint i0 = from; i0 < to; i0 += 4u) {
    float score[4];
    float4 vr[4];
    DF_FAST_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const bool live = i0 + u < to;
      const size_t at = (size_t)((live ? i0 + u : from) % a.ring) * ld + kv * 128u + 4u * lane;
      vr[u] = float4(*(const device bfloat4*)(V + at));
      const float sc = simd_sum(dot(qv, float4(*(const device bfloat4*)(K + at))));
      score[u] = live ? sc : -INFINITY;
    }
    const float peak = max(max(top, max(score[0], score[1])), max(score[2], score[3]));
    const float rescale = fast::exp(top - peak);
    mass *= rescale;
    acc *= rescale;
    DF_FAST_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const float w = fast::exp(score[u] - peak);
      mass += w;
      acc += w * vr[u];
    }
    top = peak;
  }
  const float top_m = simd_broadcast(top, ushort(0));
  const float mass_m = simd_broadcast(mass, ushort(0));
  float4 out_f = 0.0f;
  if (mass_m > 0.0f) {
    const float f = fast::exp(top_m - top_m);
    out_f = (f * acc) / (mass_m * f);
  } else {
    out_f = float4(0.0f) / 0.0f;
  }
  const bfloat4 bv = bfloat4(out_f);
  *(device bfloat4*)(O + ((size_t)row * a.heads + head) * 128u + 4u * lane) = bv;
  threadgroup bfloat4 tg_o[4][32];
  tg_o[g][lane] = bv;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u || lane == 16u) {
    float s = 0.0f;
    for (uint i = 0u; i < 16u; ++i) {
      const bfloat4 v = tg_o[g][lane + i];
      s += float(v.x);
      s += float(v.y);
      s += float(v.z);
      s += float(v.w);
    }
    XS[(size_t)(head * 2u + (lane >> 4)) * a.xs_stride + (a.xs_row0 + row)] = s;
  }
}

// Batched multi-stream exact 1-block direct attention + o_proj xsum (1KB TG, 0 TG barriers, 0-ULP).
[[kernel, max_total_threads_per_threadgroup(128)]]
void df_draft_direct1_batch_xsum(const device bfloat* Q [[buffer(0)]],
    constant df_f_dvec_batch_xsum_args& a [[buffer(1)]], constant df_f_blk_desc* descs [[buffer(2)]],
    device bfloat* O [[buffer(3)]], device float* XS [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint kv = tg.x, row = tg.y, s = tg.z;
  if (s >= a.n_blocks) return;
  const df_f_blk_desc desc = descs[s];
  const uint G = a.heads / a.groups, head = kv * G + g;
  const uint p = desc.anchor + row;
  const uint lo = max(p + 1u > a.window ? p + 1u - a.window : 0u, desc.from);
  const uint from = max(lo, desc.first * 128u), to = min(desc.hi, desc.first * 128u + 128u);
  const size_t ld = (size_t)a.groups * 128u;
  const device bfloat* K = (const device bfloat*)desc.k_ptr;
  const device bfloat* V = (const device bfloat*)desc.v_ptr;
  const float4 qv = a.scale * float4(*(const device bfloat4*)(Q + ((size_t)(desc.row_base + row) * a.heads + head) * 128u + 4u * lane));
  float4 acc = 0.0f;
  float top = -INFINITY, mass = 0.0f;
  for (uint i0 = from; i0 < to; i0 += 4u) {
    float score[4];
    float4 vr[4];
    DF_FAST_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const bool live = i0 + u < to;
      const size_t at = (size_t)((live ? i0 + u : from) % a.ring) * ld + kv * 128u + 4u * lane;
      vr[u] = float4(*(const device bfloat4*)(V + at));
      const float sc = simd_sum(dot(qv, float4(*(const device bfloat4*)(K + at))));
      score[u] = live ? sc : -INFINITY;
    }
    const float peak = max(max(top, max(score[0], score[1])), max(score[2], score[3]));
    const float rescale = fast::exp(top - peak);
    mass *= rescale;
    acc *= rescale;
    DF_FAST_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const float w = fast::exp(score[u] - peak);
      mass += w;
      acc += w * vr[u];
    }
    top = peak;
  }
  const float top_m = simd_broadcast(top, ushort(0));
  const float mass_m = simd_broadcast(mass, ushort(0));
  float4 out_f = 0.0f;
  if (mass_m > 0.0f) {
    const float f = fast::exp(top_m - top_m);
    out_f = (f * acc) / (mass_m * f);
  } else {
    out_f = float4(0.0f) / 0.0f;
  }
  const bfloat4 bv = bfloat4(out_f);
  *(device bfloat4*)(O + ((size_t)(desc.row_base + row) * a.heads + head) * 128u + 4u * lane) = bv;
  threadgroup bfloat4 tg_o[4][32];
  tg_o[g][lane] = bv;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u || lane == 16u) {
    float sum = 0.0f;
    for (uint i = 0u; i < 16u; ++i) {
      const bfloat4 v = tg_o[g][lane + i];
      sum += float(v.x);
      sum += float(v.y);
      sum += float(v.z);
      sum += float(v.w);
    }
    XS[(size_t)(head * 2u + (lane >> 4)) * a.xs_stride + (desc.row_base + row)] = sum;
  }
}

inline void df_f_block_r1(const device bfloat* K, const device bfloat* V, float4 qv,
                          uint from, uint to, uint ring, size_t ld, uint kv, uint lane,
                          device float* PM, device float* PL, device float* PO, size_t slot) {
  if (from >= to) {
    if (lane == 0u) { PM[slot] = -INFINITY; PL[slot] = 0.0f; }
    return;
  }
  float4 acc = 0.0f;
  float top = -INFINITY, mass = 0.0f;
  for (uint i0 = from; i0 < to; i0 += 4u) {
    float score[4];
    float4 vr[4];
    DF_FAST_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const bool live = i0 + u < to;
      const size_t at = (size_t)((live ? i0 + u : from) % ring) * ld + kv * 128u + 4u * lane;
      vr[u] = float4(*(const device bfloat4*)(V + at));
      const float sc = simd_sum(dot(qv, float4(*(const device bfloat4*)(K + at))));
      score[u] = live ? sc : -INFINITY;
    }
    const float peak = max(max(top, max(score[0], score[1])), max(score[2], score[3]));
    const float rescale = fast::exp(top - peak);
    mass *= rescale;
    acc *= rescale;
    DF_FAST_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const float w = fast::exp(score[u] - peak);
      mass += w;
      acc += w * vr[u];
    }
    top = peak;
  }
  if (lane == 0u) { PM[slot] = top; PL[slot] = mass; }
  *(device float4*)(PO + slot * 128u + 4u * lane) = acc;
}

inline void df_f_block_r2(const device bfloat* K, const device bfloat* V, float4 qv0, float4 qv1,
                          uint from0, uint to0, uint from1, uint to1, uint ring, size_t ld, uint kv, uint lane,
                          device float* PM, device float* PL, device float* PO, size_t slot0, size_t slot1) {
  if (from0 != from1 || to0 != to1 || from0 >= to0) {
    df_f_block_r1(K, V, qv0, from0, to0, ring, ld, kv, lane, PM, PL, PO, slot0);
    df_f_block_r1(K, V, qv1, from1, to1, ring, ld, kv, lane, PM, PL, PO, slot1);
    return;
  }
  float4 acc0 = 0.0f, acc1 = 0.0f;
  float top0 = -INFINITY, mass0 = 0.0f;
  float top1 = -INFINITY, mass1 = 0.0f;
  for (uint i0 = from0; i0 < to0; i0 += 4u) {
    float sc0[4], sc1[4];
    float4 vr[4];
    DF_FAST_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const bool live = i0 + u < to0;
      const size_t at = (size_t)((live ? i0 + u : from0) % ring) * ld + kv * 128u + 4u * lane;
      const float4 kv_v = float4(*(const device bfloat4*)(K + at));
      vr[u] = float4(*(const device bfloat4*)(V + at));
      const float s0 = simd_sum(dot(qv0, kv_v));
      const float s1 = simd_sum(dot(qv1, kv_v));
      sc0[u] = live ? s0 : -INFINITY;
      sc1[u] = live ? s1 : -INFINITY;
    }
    const float pk0 = max(max(top0, max(sc0[0], sc0[1])), max(sc0[2], sc0[3]));
    const float rs0 = fast::exp(top0 - pk0);
    mass0 *= rs0;
    acc0 *= rs0;
    const float pk1 = max(max(top1, max(sc1[0], sc1[1])), max(sc1[2], sc1[3]));
    const float rs1 = fast::exp(top1 - pk1);
    mass1 *= rs1;
    acc1 *= rs1;
    DF_FAST_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const float w0 = fast::exp(sc0[u] - pk0);
      mass0 += w0;
      acc0 += w0 * vr[u];
      const float w1 = fast::exp(sc1[u] - pk1);
      mass1 += w1;
      acc1 += w1 * vr[u];
    }
    top0 = pk0;
    top1 = pk1;
  }
  if (lane == 0u) {
    PM[slot0] = top0; PL[slot0] = mass0;
    PM[slot1] = top1; PL[slot1] = mass1;
  }
  *(device float4*)(PO + slot0 * 128u + 4u * lane) = acc0;
  *(device float4*)(PO + slot1 * 128u + 4u * lane) = acc1;
}

// 0-B TG R=2 row-paired single-block attention partials halving KV DRAM reads (0-ULP to df_draft_vec).
[[kernel, max_total_threads_per_threadgroup(128)]]
void df_draft_vec_r2(const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]], constant df_f_dvec_args& a [[buffer(3)]], device float* PM [[buffer(4)]],
    device float* PL [[buffer(5)]], device float* PO [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint kv = tg.x, r0 = tg.y * 2u, z = tg.z;
  if (r0 >= a.rows) return;
  const uint G = a.heads / a.groups, head = kv * G + g;
  const size_t ld = (size_t)a.groups * 128u;
  const uint block = a.first + z;
  const uint p0 = a.pos0 + r0;
  const uint lo0 = max(p0 + 1u > a.window ? p0 + 1u - a.window : 0u, a.from);
  const uint from0 = max(lo0, block * 128u), to0 = min(a.hi, block * 128u + 128u);
  const size_t slot0 = ((size_t)head * a.rows + r0) * a.blocks + z;
  const float4 qv0 = a.scale * float4(*(const device bfloat4*)(Q + ((size_t)r0 * a.heads + head) * 128u + 4u * lane));
  if (r0 + 1u >= a.rows) {
    df_f_block_r1(K, V, qv0, from0, to0, a.ring, ld, kv, lane, PM, PL, PO, slot0);
    return;
  }
  const uint r1 = r0 + 1u;
  const uint p1 = a.pos0 + r1;
  const uint lo1 = max(p1 + 1u > a.window ? p1 + 1u - a.window : 0u, a.from);
  const uint from1 = max(lo1, block * 128u), to1 = min(a.hi, block * 128u + 128u);
  const size_t slot1 = ((size_t)head * a.rows + r1) * a.blocks + z;
  const float4 qv1 = a.scale * float4(*(const device bfloat4*)(Q + ((size_t)r1 * a.heads + head) * 128u + 4u * lane));
  df_f_block_r2(K, V, qv0, qv1, from0, to0, from1, to1, a.ring, ld, kv, lane, PM, PL, PO, slot0, slot1);
}

// 0-B TG R=2 row-paired batched multi-stream attention partials halving KV DRAM reads (0-ULP to df_draft_vec_batch).
[[kernel, max_total_threads_per_threadgroup(128)]]
void df_draft_vec_batch_r2(const device bfloat* Q [[buffer(0)]], constant df_f_dvec_batch_args& a [[buffer(1)]],
    constant df_f_blk_desc* descs [[buffer(2)]], device float* PM [[buffer(3)]], device float* PL [[buffer(4)]],
    device float* PO [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint kv = tg.x, r0 = tg.y * 2u;
  const uint s = tg.z / a.max_blocks, z = tg.z % a.max_blocks;
  if (s >= a.n_blocks || r0 >= a.rows) return;
  const df_f_blk_desc desc = descs[s];
  if (z >= desc.blocks) return;
  const uint G = a.heads / a.groups, head = kv * G + g;
  const size_t ld = (size_t)a.groups * 128u;
  const device bfloat* K = (const device bfloat*)desc.k_ptr;
  const device bfloat* V = (const device bfloat*)desc.v_ptr;
  const uint block = desc.first + z;
  const uint p0 = desc.anchor + r0;
  const uint lo0 = max(p0 + 1u > a.window ? p0 + 1u - a.window : 0u, desc.from);
  const uint from0 = max(lo0, block * 128u), to0 = min(desc.hi, block * 128u + 128u);
  const size_t slot0 = (((size_t)s * a.heads + head) * a.rows + r0) * a.max_blocks + z;
  const float4 qv0 = a.scale * float4(*(const device bfloat4*)(Q + ((size_t)(desc.row_base + r0) * a.heads + head) * 128u + 4u * lane));
  if (r0 + 1u >= a.rows) {
    df_f_block_r1(K, V, qv0, from0, to0, a.ring, ld, kv, lane, PM, PL, PO, slot0);
    return;
  }
  const uint r1 = r0 + 1u;
  const uint p1 = desc.anchor + r1;
  const uint lo1 = max(p1 + 1u > a.window ? p1 + 1u - a.window : 0u, desc.from);
  const uint from1 = max(lo1, block * 128u), to1 = min(desc.hi, block * 128u + 128u);
  const size_t slot1 = (((size_t)s * a.heads + head) * a.rows + r1) * a.max_blocks + z;
  const float4 qv1 = a.scale * float4(*(const device bfloat4*)(Q + ((size_t)(desc.row_base + r1) * a.heads + head) * 128u + 4u * lane));
  df_f_block_r2(K, V, qv0, qv1, from0, to0, from1, to1, a.ring, ld, kv, lane, PM, PL, PO, slot0, slot1);
}
