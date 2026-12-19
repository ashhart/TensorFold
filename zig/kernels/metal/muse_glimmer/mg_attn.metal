// Muse Glimmer 1.5 GQA Attention (head_dim=128): Split-K FlashDecoding + Tiled Prefill FlashAttention.
// Supports both full attention (ring_mask == 0) and sliding-window ring attention (ring_mask == ring_size - 1).
#include "mg_common.h"

// 1. Decode / small-batch Split-K GQA FlashDecoding.
// Grid: (n_heads / 4, rows, splits), TG: (128, 1, 1) — 4 SIMDgroups = 4 Q heads sharing one KV head!
// Each lane 0..31 owns 4 consecutive elements (float4) of head_dim = 128.
// When splits == 1, writes final bf16 directly to `out`. When splits > 1, writes fp32 partials to `part_o/m/l`.
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_attn_decode_split(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const RowMeta* mrows [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    device float* part_m [[buffer(6)]],
    device float* part_l [[buffer(7)]],
    constant AttnArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  const uint sp = tg.z;
  if (r >= a.rows || h >= a.n_heads || sp >= a.splits) return;

  const uint gqa = a.n_heads / a.n_kv;
  const uint kvh = h / gqa;
  const RowMeta meta = mrows[r];
  const uint pos = meta.pos;
  const uint slot = meta.slot;

  const bool is_sliding = (a.ring_mask != 0u);
  const uint k_min = (is_sliding && (pos + 1u) > a.window) ? (pos + 1u - a.window) : 0u;
  const uint k_len = (pos + 1u) - k_min;

  const uint chunk = (k_len + a.splits - 1u) / a.splits;
  const uint s_lo = min(k_len, sp * chunk);
  const uint s_hi = min(k_len, s_lo + chunk);

  const uint d0 = lane * 4u;
  device const uint2* q_ptr = reinterpret_cast<device const uint2*>(
      q + (ulong(r) * a.n_heads + h) * 128u);
  const float4 qv = mg_bf16x4(q_ptr[lane]);

  float4 acc = float4(0.0f);
  float m_val = -INFINITY;
  float l_val = 0.0f;

  const ulong slot_base = ulong(slot) * a.kv_stride_slot * a.n_kv * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;
  const ulong step_stride = ulong(a.n_kv) * 128u;

  for (uint t = s_lo; t < s_hi; ++t) {
    const uint k_pos = k_min + t;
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
    device uint2* op = reinterpret_cast<device uint2*>(out + (ulong(r) * a.n_heads + h) * 128u);
    op[lane] = mg_pack_bf4(acc * inv_l);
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

// 2. Reduce Split-K attention partials -> final bf16 out.
// Grid: (n_heads / 4, rows, 1), TG: (128, 1, 1) — 4 SIMDgroups = 4 Q heads.
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_attn_reduce(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant AttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  if (r >= a.rows || h >= a.n_heads) return;

  const ulong base = (ulong(r) * a.n_heads + h) * a.splits;
  const uint d0 = lane * 4u;

  float m_max = -INFINITY;
  for (uint sp = 0u; sp < a.splits; ++sp) {
    m_max = max(m_max, part_m[base + sp]);
  }
  float4 acc = float4(0.0f);
  float l_tot = 0.0f;
  for (uint sp = 0u; sp < a.splits; ++sp) {
    const float ms = part_m[base + sp];
    const float ls = part_l[base + sp];
    if (ls > 0.0f && ms > -INFINITY) {
      const float w = precise::exp(ms - m_max);
      device const float* po = part_o + (base + sp) * 128u + d0;
      acc += float4(po[0], po[1], po[2], po[3]) * w;
      l_tot += ls * w;
    }
  }
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  device uint2* op = reinterpret_cast<device uint2*>(out + (ulong(r) * a.n_heads + h) * 128u);
  op[lane] = mg_pack_bf4(acc * inv_l);
}

// 3. Tiled Prefill FlashAttention (BQ=4 query rows x BK=32 KV keys staged in threadgroup memory).
// Grid: (n_heads, ceil(rows / 4), 1), TG: (128, 1, 1) — 4 SIMDgroups = 4 query rows of the same head!
// Assumes all rows in a prefill chunk belong to the same slot (true for single-stream prefill).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_attn_prefill(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const RowMeta* mrows [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant AttnArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat sm_k[32u * 128u];
  threadgroup bfloat sm_v[32u * 128u];

  const uint h = tg.x;
  const uint r0 = tg.y * 4u;
  if (h >= a.n_heads || r0 >= a.rows) return;

  const uint r = r0 + sg;
  const bool valid_r = (r < a.rows);
  const uint gqa = a.n_heads / a.n_kv;
  const uint kvh = h / gqa;
  const bool is_sliding = (a.ring_mask != 0u);

  const RowMeta m_first = mrows[r0];
  const uint r_last = min(r0 + 3u, a.rows - 1u);
  const RowMeta m_last = mrows[r_last];
  const uint slot = m_first.slot;
  const uint q_pos = valid_r ? mrows[r].pos : 0u;

  const uint k_min = (is_sliding && (m_first.pos + 1u) > a.window) ? (m_first.pos + 1u - a.window) : 0u;
  const uint k_max = m_last.pos + 1u;

  float4 qv = float4(0.0f);
  if (valid_r) {
    device const uint2* qp = reinterpret_cast<device const uint2*>(
        q + (ulong(r) * a.n_heads + h) * 128u);
    qv = mg_bf16x4(qp[lane]);
  }

  float4 acc = float4(0.0f);
  float m_val = -INFINITY;
  float l_val = 0.0f;

  const ulong slot_base = ulong(slot) * a.kv_stride_slot * a.n_kv * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;
  const ulong step_stride = ulong(a.n_kv) * 128u;

  // Cooperatively load BK=32 keys/values: 128 threads x 32 bf16s = 4096 bf16s per tile.
  // Each thread handles 8 uint2 loads (= 32 bf16s): k_local = (tid >> 2) [0..31], d_group = (tid & 3) [0..3].
  // Wait: simpler layout: 32 keys x 32 uint2s = 1024 uint2s -> 128 threads each load 8 uint2s!
  const uint t_row_base = tid >> 5;   // 0..3
  const uint t_col = tid & 31u;       // 0..31 (each lane = 4 bf16 = 1 uint2)

  for (uint kb = k_min; kb < k_max; kb += 32u) {
    const uint bk = min(32u, k_max - kb);
    #pragma clang loop unroll(full)
    for (uint step = 0u; step < 8u; ++step) {
      const uint j = step * 4u + t_row_base;
      if (j < bk) {
        const uint k_pos = kb + j;
        const uint cpos = is_sliding ? (k_pos & a.ring_mask) : k_pos;
        const ulong kv_off = slot_base + ulong(cpos) * step_stride + kvh_off;
        device const uint2* kp = reinterpret_cast<device const uint2*>(k_cache + kv_off);
        device const uint2* vp = reinterpret_cast<device const uint2*>(v_cache + kv_off);
        threadgroup uint2* sk = reinterpret_cast<threadgroup uint2*>(sm_k + j * 128u);
        threadgroup uint2* sv = reinterpret_cast<threadgroup uint2*>(sm_v + j * 128u);
        sk[t_col] = kp[t_col];
        sv[t_col] = vp[t_col];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_r) {
      for (uint j = 0u; j < bk; ++j) {
        const uint k_pos = kb + j;
        if (k_pos > q_pos) break;
        if (is_sliding && (q_pos - k_pos) >= a.window) continue;
        threadgroup const uint2* sk = reinterpret_cast<threadgroup const uint2*>(sm_k + j * 128u);
        threadgroup const uint2* sv = reinterpret_cast<threadgroup const uint2*>(sm_v + j * 128u);
        const float4 kv = mg_bf16x4(sk[lane]);
        const float4 vv = mg_bf16x4(sv[lane]);
        const float score = simd_sum(dot(qv, kv)) * a.sm_scale;
        const float new_m = max(m_val, score);
        const float exp_old = (m_val == -INFINITY) ? 0.0f : precise::exp(m_val - new_m);
        const float exp_cur = precise::exp(score - new_m);
        acc = acc * exp_old + vv * exp_cur;
        l_val = l_val * exp_old + exp_cur;
        m_val = new_m;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (valid_r) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    device uint2* op = reinterpret_cast<device uint2*>(out + (ulong(r) * a.n_heads + h) * 128u);
    op[lane] = mg_pack_bf4(acc * inv_l);
  }
}
