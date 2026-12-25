// Muse Glimmer 1.5 Speculative Tree-DFlash2 Metal 3.2+ kernels (0-ULP bit-exact with serial decode1).
#include "mg_common.h"

constant float MG_TREE_INV_SQRT128 = 0.08838834764831845f;

struct TreeRowMeta {
  uint slot;
  uint rope_pos;
  uint cache_pos;
  uint anc_mask;
};

struct TreeExl3QkvgRopeArgs {
  uint rows;
  uint n_heads;
  uint n_kv;
  uint kv_stride_slot;
  uint ring_mask;
  uint sv_signs_mask;
  uint rope_mode;
  float eps;
  float qk_scale;
  float theta;
};

struct TreeAttnArgs {
  uint rows;
  uint n_heads;
  uint n_kv;
  uint head_dim;
  uint kv_stride_slot;
  uint ring_mask;
  uint window;
  uint splits;
  float sm_scale;
  uint base_pos;
};

struct TreeDfQkRopeArgs {
  uint rows;
  uint n_heads;
  uint n_kv;
  uint head_dim;
  uint ring_size;
  uint ring_mask;
  uint slot;
  uint pos0;
  uint mode;
  float eps;
  float theta;
};

struct TreeCompactArgs {
  uint slot;
  uint kv_stride_slot;
  uint ring_mask;
  uint n_kv;
  uint head_dim;
  uint base_pos;
  uint path_len;
  uint path[16];
};

struct DfTreeEdgesArgs {
  uint slots;
  uint rank;
  uint top;
  uint vocab;
  uint anchor_tok;
};

inline float mg_tree_exl3_scale(device const ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void mg_tree_exl3_hadamard(thread float (&v)[4], uint lane) {
  #pragma clang loop unroll(full)
  for (uint d = 1u; d < 32u; d <<= 1u) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

// 1. Tree QK-norm + qk_scale + NeoX RoPE(rope_pos) + KV store(cache_pos) (BF16/unfused, TG=64, 8 B TG mem).
[[kernel, max_total_threads_per_threadgroup(64)]] void mg_tree_qk_norm_rope_kv(
    device bfloat* q [[buffer(0)]],
    device const bfloat* k_in [[buffer(1)]],
    device const bfloat* v_in [[buffer(2)]],
    device bfloat* k_cache [[buffer(3)]],
    device bfloat* v_cache [[buffer(4)]],
    device const TreeRowMeta* tm [[buffer(5)]],
    constant QkRopeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2];
  const uint h = tg.x;
  const uint r = tg.y;
  if (r >= a.rows || h >= a.n_heads + a.n_kv) return;
  const uint half_d = a.head_dim >> 1;
  if (tid >= half_d) return;

  const TreeRowMeta meta = tm[r];
  const bool is_q = (h < a.n_heads);

  float x0, x1;
  if (is_q) {
    device bfloat* qh = q + (ulong(r) * a.n_heads + h) * a.head_dim;
    x0 = float(qh[tid]);
    x1 = float(qh[tid + half_d]);
  } else {
    const uint kvh = h - a.n_heads;
    device const bfloat* kh = k_in + (ulong(r) * a.n_kv + kvh) * a.head_dim;
    x0 = float(kh[tid]);
    x1 = float(kh[tid + half_d]);
  }

  float ss = simd_sum(x0 * x0 + x1 * x1);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = rsqrt((part[0] + part[1]) / float(a.head_dim) + a.eps);

  const float scale = is_q ? (rstd * a.qk_scale) : rstd;
  float y0 = float(bfloat(x0 * scale));
  float y1 = float(bfloat(x1 * scale));

  if (a.theta > 0.0f) {
    const float inv_freq = exp2((-float(2u * tid) / float(a.head_dim)) * log2(a.theta));
    const float ang = float(meta.rope_pos) * inv_freq;
    const float c = precise::cos(ang);
    const float s = precise::sin(ang);
    const float ry0 = y0 * c - y1 * s;
    const float ry1 = y1 * c + y0 * s;
    y0 = ry0;
    y1 = ry1;
  }

  if (is_q) {
    device bfloat* qh = q + (ulong(r) * a.n_heads + h) * a.head_dim;
    qh[tid] = bfloat(y0);
    qh[tid + half_d] = bfloat(y1);
  } else {
    const uint kvh = h - a.n_heads;
    const uint cpos = (a.ring_mask != 0u) ? (meta.cache_pos & a.ring_mask) : meta.cache_pos;
    const ulong dst_off = ((ulong(meta.slot) * a.kv_stride_slot + cpos) * a.n_kv + kvh) * a.head_dim;
    k_cache[dst_off + tid] = bfloat(y0);
    k_cache[dst_off + tid + half_d] = bfloat(y1);
    device const bfloat* vh = v_in + (ulong(r) * a.n_kv + kvh) * a.head_dim;
    v_cache[dst_off + tid] = vh[tid];
    v_cache[dst_off + tid + half_d] = vh[tid + half_d];
  }
}

// 2. Fused EXL3 tree QKVG rotate_out + QK-norm + RoPE(rope_pos) + KV store(cache_pos) (TG=32, 0 B TG mem).
[[kernel, max_total_threads_per_threadgroup(32)]] void mg_tree_exl3_qkvg_rot_out_rope_kv(
    device const float* q_sums [[buffer(0)]],
    device const float* k_sums [[buffer(1)]],
    device const float* v_sums [[buffer(2)]],
    device const float* g_sums [[buffer(3)]],
    device const ushort* q_sv [[buffer(4)]],
    device const ushort* k_sv [[buffer(5)]],
    device const ushort* v_sv [[buffer(6)]],
    device const ushort* g_sv [[buffer(7)]],
    device bfloat* q_out [[buffer(8)]],
    device bfloat* g_out [[buffer(9)]],
    device bfloat* k_cache [[buffer(10)]],
    device bfloat* v_cache [[buffer(11)]],
    device const TreeRowMeta* tm [[buffer(12)]],
    constant TreeExl3QkvgRopeArgs& a [[buffer(13)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint u = tg.x;
  const uint r = tg.y;
  const uint total_units = 2u * a.n_heads + a.n_kv;
  if (r >= a.rows || u >= total_units) return;

  const uint q_dim = a.n_heads * 128u;
  const uint kv_dim = a.n_kv * 128u;

  if (u >= a.n_heads + a.n_kv) {
    const uint h = u - a.n_heads - a.n_kv;
    const uint base = h * 128u;
    const ulong row_base = ulong(r) * q_dim + base;
    float vg[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) vg[j] = g_sums[row_base + lane + 32u * j];
    mg_tree_exl3_hadamard(vg, lane);
    const uint g_signs = (a.sv_signs_mask >> 3u) & 1u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const uint idx = base + lane + 32u * j;
      g_out[row_base + lane + 32u * j] = bfloat((vg[j] * MG_TREE_INV_SQRT128) * mg_tree_exl3_scale(g_sv, idx, g_signs));
    }
    return;
  }

  const TreeRowMeta meta = tm[r];
  const bool is_q = (u < a.n_heads);
  const uint h = is_q ? u : (u - a.n_heads);
  const uint base = h * 128u;
  const ulong src_base = ulong(r) * (is_q ? q_dim : kv_dim) + base;
  device const float* sums = is_q ? q_sums : k_sums;
  device const ushort* sv = is_q ? q_sv : k_sv;
  const uint signs = is_q ? ((a.sv_signs_mask >> 0u) & 1u) : ((a.sv_signs_mask >> 1u) & 1u);

  float v[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[src_base + lane + 32u * j];
  mg_tree_exl3_hadamard(v, lane);

  float x[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint idx = base + lane + 32u * j;
    x[j] = float(bfloat((v[j] * MG_TREE_INV_SQRT128) * mg_tree_exl3_scale(sv, idx, signs)));
  }

  const float part0 = simd_sum(x[0] * x[0] + x[2] * x[2]);
  const float part1 = simd_sum(x[1] * x[1] + x[3] * x[3]);
  const float rstd = rsqrt((part0 + part1) / 128.0f + a.eps);
  const float scale = is_q ? (rstd * a.qk_scale) : rstd;

  float y0a = float(bfloat(x[0] * scale));
  float y1a = float(bfloat(x[2] * scale));
  float y0b = float(bfloat(x[1] * scale));
  float y1b = float(bfloat(x[3] * scale));

  if (a.theta > 0.0f) {
    const float exp_a = -float(2u * lane) / 128.0f;
    const float inv_a = (a.rope_mode != 0u) ? exp2(exp_a * log2(a.theta)) : precise::pow(a.theta, exp_a);
    const float ang_a = float(meta.rope_pos) * inv_a;
    const float ca = precise::cos(ang_a);
    const float sa = precise::sin(ang_a);
    const float r0a = y0a * ca - y1a * sa;
    const float r1a = y1a * ca + y0a * sa;
    y0a = r0a;
    y1a = r1a;

    const float exp_b = -float(2u * (lane + 32u)) / 128.0f;
    const float inv_b = (a.rope_mode != 0u) ? exp2(exp_b * log2(a.theta)) : precise::pow(a.theta, exp_b);
    const float ang_b = float(meta.rope_pos) * inv_b;
    const float cb = precise::cos(ang_b);
    const float sb = precise::sin(ang_b);
    const float r0b = y0b * cb - y1b * sb;
    const float r1b = y1b * cb + y0b * sb;
    y0b = r0b;
    y1b = r1b;
  }

  if (is_q) {
    device bfloat* qh = q_out + src_base;
    qh[lane] = bfloat(y0a);
    qh[lane + 32u] = bfloat(y0b);
    qh[lane + 64u] = bfloat(y1a);
    qh[lane + 96u] = bfloat(y1b);
  } else {
    const uint cpos = (a.ring_mask != 0u) ? (meta.cache_pos & a.ring_mask) : meta.cache_pos;
    const ulong dst_off = ((ulong(meta.slot) * a.kv_stride_slot + cpos) * a.n_kv + h) * 128u;
    k_cache[dst_off + lane] = bfloat(y0a);
    k_cache[dst_off + lane + 32u] = bfloat(y0b);
    k_cache[dst_off + lane + 64u] = bfloat(y1a);
    k_cache[dst_off + lane + 96u] = bfloat(y1b);

    float vv[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) vv[j] = v_sums[src_base + lane + 32u * j];
    mg_tree_exl3_hadamard(vv, lane);
    const uint v_signs = (a.sv_signs_mask >> 2u) & 1u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const uint idx = base + lane + 32u * j;
      v_cache[dst_off + lane + 32u * j] = bfloat((vv[j] * MG_TREE_INV_SQRT128) * mg_tree_exl3_scale(v_sv, idx, v_signs));
    }
  }
}

// 3. Tree Split-K GQA FlashDecoding with 32-bit ancestor mask (0-ULP with mg_attn_decode_split, TG=128, 0 B TG).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_tree_attn_split(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const TreeRowMeta* tm [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    device float* part_m [[buffer(6)]],
    device float* part_l [[buffer(7)]],
    device const bfloat* gate [[buffer(8)]],
    constant TreeAttnArgs& a [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  const uint sp = tg.z;
  if (r >= a.rows || h >= a.n_heads || sp >= a.splits) return;

  const uint gqa = a.n_heads / a.n_kv;
  const uint kvh = h / gqa;
  const TreeRowMeta meta = tm[r];
  const uint pos = meta.rope_pos;
  const uint slot = meta.slot;

  uchar anc_rows[16];
  uint n_anc = 0u;
  const uint row_lim = min(a.rows, 16u);
  for (uint j = 0u; j < row_lim; ++j) {
    if (((meta.anc_mask >> j) & 1u) != 0u) anc_rows[n_anc++] = uchar(j);
  }

  const bool is_sliding = (a.ring_mask != 0u);
  const uint k_min = (is_sliding && (pos + 1u) > a.window) ? (pos + 1u - a.window) : 0u;
  const uint k_len = (pos + 1u) - k_min;

  const uint chunk = (k_len + a.splits - 1u) / a.splits;
  const uint s_lo = min(k_len, sp * chunk);
  const uint s_hi = min(k_len, s_lo + chunk);

  const uint d0 = lane * 4u;
  const ulong head_base = (ulong(r) * a.n_heads + h) * 128u;
  device const uint2* q_ptr = reinterpret_cast<device const uint2*>(q + head_base);
  const float4 qv = mg_bf16x4(q_ptr[lane]);

  float4 acc = float4(0.0f);
  float m_val = -INFINITY;
  float l_val = 0.0f;

  const ulong slot_base = ulong(slot) * a.kv_stride_slot * a.n_kv * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;
  const ulong step_stride = ulong(a.n_kv) * 128u;

  for (uint t = s_lo; t < s_hi; ++t) {
    const uint logical_pos = k_min + t;
    const uint k_pos = (logical_pos < a.base_pos)
        ? logical_pos
        : (a.base_pos + uint(anc_rows[min(logical_pos - a.base_pos, n_anc - 1u)]));
    const uint cpos = is_sliding ? (k_pos & a.ring_mask) : k_pos;
    const ulong kv_off = slot_base + ulong(cpos) * step_stride + kvh_off;
    device const uint2* kp = reinterpret_cast<device const uint2*>(k_cache + kv_off);
    device const uint2* vp = reinterpret_cast<device const uint2*>(v_cache + kv_off);
    const float4 kv = mg_bf16x4(kp[lane]);
    const float4 vv = mg_bf16x4(vp[lane]);

    const float score = simd_sum(dot(qv, kv)) * a.sm_scale;
    const float new_m = max(m_val, score);
    const float exp_old = (m_val == -INFINITY) ? 0.0f : precise::exp(m_val - new_m);
    const float exp_cur = precise::exp(score - new_m);
    acc = acc * exp_old + vv * exp_cur;
    l_val = l_val * exp_old + exp_cur;
    m_val = new_m;
  }

  if (a.splits == 1u) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    device const uint2* gp = reinterpret_cast<device const uint2*>(gate + head_base);
    const float4 gv = mg_bf16x4(gp[lane]);
    const float4 av = float4(bfloat4(acc * inv_l));
    const float4 gated = float4(
        mg_sigmoid(gv.x) * av.x,
        mg_sigmoid(gv.y) * av.y,
        mg_sigmoid(gv.z) * av.z,
        mg_sigmoid(gv.w) * av.w);
    device uint2* op = reinterpret_cast<device uint2*>(out + head_base);
    op[lane] = mg_pack_bf4(gated);
  } else {
    const ulong idx = (ulong(r) * a.n_heads + h) * a.splits + sp;
    device float* po = part_o + idx * 128u + d0;
    po[0] = acc.x; po[1] = acc.y; po[2] = acc.z; po[3] = acc.w;
    if (lane == 0u) {
      part_m[idx] = m_val;
      part_l[idx] = l_val;
    }
  }
}

// 4. Tree DFlash-2 context K/V norm + NeoX RoPE(rope_pos) + ring store(cache_pos) (TG=64, 8 B TG mem).
[[kernel, max_total_threads_per_threadgroup(64)]] void mg_tree_df_qk_norm_rope_kv(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device const bfloat* kw [[buffer(2)]],
    device bfloat* k_cache [[buffer(3)]],
    device bfloat* v_cache [[buffer(4)]],
    device const TreeRowMeta* tm [[buffer(5)]],
    constant TreeDfQkRopeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2];
  const uint head = tg.x;
  const uint r = tg.y;
  const uint half_d = a.head_dim >> 1;
  if (r >= a.rows || head >= a.n_kv || tid >= half_d) return;

  const TreeRowMeta meta = tm[r];
  device const bfloat* kp = k_in + (ulong(r) * a.n_kv + head) * a.head_dim;
  const float x0 = float(kp[tid]);
  const float x1 = float(kp[tid + half_d]);

  const float ss = simd_sum(x0 * x0 + x1 * x1);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = rsqrt((part[0] + part[1]) / float(a.head_dim) + a.eps);

  const float y0 = float(bfloat(float(kw[tid]) * float(bfloat(x0 * rstd))));
  const float y1 = float(bfloat(float(kw[tid + half_d]) * float(bfloat(x1 * rstd))));

  const float inv_freq = exp2((-float(2u * tid) / float(a.head_dim)) * log2(a.theta));
  const float ang = float(meta.rope_pos) * inv_freq;
  const float c = precise::cos(ang);
  const float s = precise::sin(ang);
  const float ry0 = y0 * c - y1 * s;
  const float ry1 = y1 * c + y0 * s;

  const uint cpos = meta.cache_pos & a.ring_mask;
  const ulong dst_off = ((ulong(meta.slot) * a.ring_size + cpos) * a.n_kv + head) * a.head_dim;
  k_cache[dst_off + tid] = bfloat(ry0);
  k_cache[dst_off + tid + half_d] = bfloat(ry1);
  device const bfloat* vp = v_in + (ulong(r) * a.n_kv + head) * a.head_dim;
  v_cache[dst_off + tid] = vp[tid];
  v_cache[dst_off + tid + half_d] = vp[tid + half_d];
}

// 5. Race-free in-place KV compaction along strictly increasing winning tree path (TG=128, 0 B TG mem).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_tree_compact_kv(
    device bfloat* k_cache [[buffer(0)]],
    device bfloat* v_cache [[buffer(1)]],
    constant TreeCompactArgs& a [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint kvh = tg;
  if (kvh >= a.n_kv) return;
  const ulong slot_base = ulong(a.slot) * a.kv_stride_slot * a.n_kv * a.head_dim;
  const ulong step_stride = ulong(a.n_kv) * a.head_dim;
  const ulong kvh_off = ulong(kvh) * a.head_dim;
  const uint n = min(a.path_len, 16u);
  for (uint j = 0u; j < n; ++j) {
    const uint src_r = a.path[j];
    if (src_r == j) continue;
    const uint src_pos = a.base_pos + src_r;
    const uint dst_pos = a.base_pos + j;
    const uint src_c = (a.ring_mask != 0u) ? (src_pos & a.ring_mask) : src_pos;
    const uint dst_c = (a.ring_mask != 0u) ? (dst_pos & a.ring_mask) : dst_pos;
    const ulong src_off = slot_base + ulong(src_c) * step_stride + kvh_off;
    const ulong dst_off = slot_base + ulong(dst_c) * step_stride + kvh_off;
    for (uint d = tid; d < a.head_dim; d += 128u) {
      k_cache[dst_off + d] = k_cache[src_off + d];
      v_cache[dst_off + d] = v_cache[src_off + d];
    }
  }
}

// 6. DFlash-2 CandidateSelector conditional softmax lattice edge_probs[slots][top][top] (TG=256, 1088 B TG).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_tree_edges(
    device const float* uv [[buffer(0)]],
    device const uint* ui [[buffer(1)]],
    device const bfloat* sg_h [[buffer(2)]],
    device const bfloat* pred_cb [[buffer(3)]],
    device const bfloat* succ_cb [[buffer(4)]],
    device float* edge_probs [[buffer(5)]],
    constant DfTreeEdgesArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ah_tg[256];
  threadgroup float scores[16];

  const uint p = tg.x;
  const uint e = tg.y;
  if (e >= a.slots || p >= a.top) return;
  const ulong out_base = (ulong(e) * a.top + p) * a.top;

  if (e == 0u && p > 0u) {
    if (tid < a.top) edge_probs[out_base + tid] = 0.0f;
    return;
  }

  const uint prev = (e == 0u) ? a.anchor_tok : ui[ulong(e - 1u) * a.top + p];
  if (prev >= a.vocab) {
    if (tid < a.top) edge_probs[out_base + tid] = 0.0f;
    return;
  }

  ah_tg[tid] = float(bfloat(float(pred_cb[ulong(prev) * 256u + tid]) * float(sg_h[ulong(e) * 256u + tid])));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong row_off = ulong(e) * a.top;
  #pragma unroll
  for (uint ci = 0u; ci < 2u; ++ci) {
    const uint c = sg * 2u + ci;
    if (c < a.top) {
      const uint cand = ui[row_off + c];
      if (cand < a.vocab) {
        device const bfloat* brow = succ_cb + ulong(cand) * 256u + lane * 8u;
        const float4 b0 = mg_load_bf16x4(brow);
        const float4 b1 = mg_load_bf16x4(brow + 4u);
        const float4 a0 = float4(ah_tg[lane * 8u], ah_tg[lane * 8u + 1u], ah_tg[lane * 8u + 2u], ah_tg[lane * 8u + 3u]);
        const float4 a1 = float4(ah_tg[lane * 8u + 4u], ah_tg[lane * 8u + 5u], ah_tg[lane * 8u + 6u], ah_tg[lane * 8u + 7u]);
        const float pair = simd_sum(dot(a0, b0) + dot(a1, b1));
        if (lane == 0u) scores[c] = uv[row_off + c] + pair;
      } else if (lane == 0u) {
        scores[c] = -INFINITY;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const bool valid = (lane < a.top);
    const float s = valid ? scores[lane] : -INFINITY;
    const float m = simd_max(s);
    const float ex = (valid && isfinite(m) && isfinite(s)) ? precise::exp(s - m) : 0.0f;
    const float tot = simd_sum(ex);
    if (valid) edge_probs[out_base + lane] = (tot > 0.0f) ? (ex / tot) : 0.0f;
  }
}
