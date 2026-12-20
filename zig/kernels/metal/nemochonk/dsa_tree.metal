// NemoChonk 100% BIT-EXACT BF16 Tree DSA Attention (ancestor bitmask u64, rows <= 16) + Accepted-Path KV Commit.
#include "nc_common.h"

constant constexpr uint DSA_HEAD_DIM = 256u;
constant constexpr uint DSA_IDX_DIM = 128u;
constant constexpr uint DSA_BF16_KV_ELEMS = 512u;
constant constexpr uint DSA_BF16_IX_ELEMS = 128u;
constant constexpr float DSA_MQA_SCALE = 0.0625f; // 256^-0.5

struct DsaTreeArgs {
  uint rows;        // tree nodes (1..16)
  uint slot;        // KV cache slot
  uint slot_keys;   // max seq len per slot
  uint prefix_len;  // number of already-committed prefix KV tokens
  uint topk;        // 2048 when sparse
  uint use_sparse;  // 1 if prefix_len > topk (reads topk_idx[r, 0..topk-1])
  uint splits;      // split-K factor across prefix KV
  uint qkv_stride;  // 4736 (fused ix_wk) or 4608
  uint has_ix;      // 1 if exact BF16 ix_cache should be updated on commit
  uint n_accept;    // number of accepted path nodes for commit_kv
  uint q_off;       // row offset into live qkv buffer (0 for target verify)
  uint n_heads;     // Q heads (16 Nano, 32 Flash)
};

// Stage 1: Exact BF16 Split-K Tree MQA Attention!
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_tree_mqa_split(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* kv_cache [[buffer(1)]], // exact BF16 [slots, slot_keys, 512]
    device const uint* topk_idx [[buffer(2)]],   // optional [rows, topk] when use_sparse
    device const ulong* anc_mask [[buffer(3)]],  // [rows] bit j set iff node j is an ancestor of (or ==) node r
    device float* partial [[buffer(4)]],         // [rows, 16, splits, 258]
    constant DsaTreeArgs& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sk[2][DSA_HEAD_DIM];
  threadgroup float sv[2][DSA_HEAD_DIM];
  const uint split = tg.x, r = tg.y, h_base = tg.z * 16u;
  if (r >= a.rows || split >= a.splits || h_base >= a.n_heads) return;

  const uint h0 = h_base + sg * 2u, h1 = h0 + 1u;
  device const bfloat* q_base = qkv + ulong(a.q_off + r) * a.qkv_stride;
  float q0[8], q1[8], acc0[8], acc1[8];
  #pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    const uint d = lane * 8u + uint(i);
    q0[i] = float(q_base[h0 * DSA_HEAD_DIM + d]) * DSA_MQA_SCALE;
    q1[i] = float(q_base[h1 * DSA_HEAD_DIM + d]) * DSA_MQA_SCALE;
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }
  float m0 = -INFINITY, l0 = 0.0f;
  float m1 = -INFINITY, l1 = 0.0f;

  auto attend = [&](uint buf) {
    float s0 = 0.0f, s1 = 0.0f;
    float vv[8];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      const uint d = lane * 8u + uint(i);
      const float kd = sk[buf][d];
      vv[i] = sv[buf][d];
      s0 = fma(q0[i], kd, s0);
      s1 = fma(q1[i], kd, s1);
    }
    s0 = simd_sum(s0);
    s1 = simd_sum(s1);

    const float nm0 = max(m0, s0);
    const float e_old0 = (m0 == -INFINITY) ? 0.0f : precise::exp(m0 - nm0);
    const float e_new0 = precise::exp(s0 - nm0);
    l0 = fma(l0, e_old0, e_new0);
    m0 = nm0;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) acc0[i] = fma(acc0[i], e_old0, e_new0 * vv[i]);

    const float nm1 = max(m1, s1);
    const float e_old1 = (m1 == -INFINITY) ? 0.0f : precise::exp(m1 - nm1);
    const float e_new1 = precise::exp(s1 - nm1);
    l1 = fma(l1, e_old1, e_new1);
    m1 = nm1;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) acc1[i] = fma(acc1[i], e_old1, e_new1 * vv[i]);
  };

  // 1. Committed prefix exact BF16 KV slice for this split.
  const bool sparse = (a.use_sparse != 0u && a.prefix_len > a.topk);
  const uint n_pref = sparse ? a.topk : a.prefix_len;
  const ulong mask = anc_mask[r];
  const uint live_count = popcount(uint(mask)) + popcount(uint(mask >> 32));
  const uint active_len = a.prefix_len + live_count;
  const uint row_splits = min(a.splits, active_len <= 64u ? 1u : (active_len <= 256u ? 4u : 16u));
  const uint n_keys = n_pref + live_count;
  const uint chunk = (n_keys + row_splits - 1u) / row_splits;
  const uint k_beg = split * chunk;
  const uint k_end = min(n_keys, k_beg + chunk);
  const ulong slot_base = ulong(a.slot) * a.slot_keys;
  device const uint* idx_row = topk_idx + ulong(r) * a.topk;

  const uint pref_end = min(n_pref, k_end);
  auto load_prefix = [&](uint idx, uint buf) {
    const uint key_pos = sparse ? idx_row[idx] : idx;
    device const bfloat* kvp = kv_cache + (slot_base + key_pos) * DSA_BF16_KV_ELEMS;
    sk[buf][t] = float(kvp[t]);
    sv[buf][t] = float(kvp[256u + t]);
  };
  // Double-buffered KV row: one barrier per key fences the next row's publish and this row's reuse.
  if (k_beg < pref_end) load_prefix(k_beg, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = k_beg; idx < pref_end; ++idx) {
    const uint buf = (idx - k_beg) & 1u;
    if (idx + 1u < pref_end) load_prefix(idx + 1u, buf ^ 1u);
    attend(buf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 2. Live ancestors occupy the same logical key positions as a serial decode.
  if (k_end > n_pref) {
    const uint total_tree = a.q_off + a.rows;
    uint logical_key = n_pref;
    for (uint j = 0u; j < total_tree; ++j) {
      if (((mask >> j) & 1ul) != 0ul) {
        const uint pos = logical_key++;
        if (pos < k_beg || pos >= k_end) continue;
        device const bfloat* kvp = qkv + ulong(j) * a.qkv_stride + a.n_heads * DSA_HEAD_DIM;
        sk[0][t] = float(kvp[t]);
        sv[0][t] = float(kvp[256u + t]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        attend(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  const ulong p_stride = DSA_HEAD_DIM + 2u;
  device float* p0 = partial + ((ulong(r) * a.n_heads + h0) * a.splits + split) * p_stride;
  device float* p1 = partial + ((ulong(r) * a.n_heads + h1) * a.splits + split) * p_stride;
  #pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    p0[lane * 8u + uint(i)] = acc0[i];
    p1[lane * 8u + uint(i)] = acc1[i];
  }
  if (lane == 0u) {
    p0[DSA_HEAD_DIM + 0u] = m0; p0[DSA_HEAD_DIM + 1u] = l0;
    p1[DSA_HEAD_DIM + 0u] = m1; p1[DSA_HEAD_DIM + 1u] = l1;
  }
}

// Stage 2: Merge split-K partials -> exact BF16 output [rows, 16 * 256].
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_tree_mqa_merge(
    device const float* partial [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant DsaTreeArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint h = tg.x, r = tg.y;
  if (h >= a.n_heads || r >= a.rows) return;
  const ulong p_stride = DSA_HEAD_DIM + 2u;
  device const float* base = partial + (ulong(r) * a.n_heads + h) * a.splits * p_stride;
  float mmax = -INFINITY;
  for (uint s = 0u; s < a.splits; ++s) {
    const float ms = base[s * p_stride + DSA_HEAD_DIM + 0u];
    if (ms > mmax) mmax = ms;
  }
  float ltot = 0.0f, acc = 0.0f;
  for (uint s = 0u; s < a.splits; ++s) {
    const float ms = base[s * p_stride + DSA_HEAD_DIM + 0u];
    const float ls = base[s * p_stride + DSA_HEAD_DIM + 1u];
    if (ls > 0.0f) {
      const float w = precise::exp(ms - mmax);
      ltot = fma(ls, w, ltot);
      acc = fma(base[s * p_stride + t], w, acc);
    }
  }
  out[ulong(r) * (a.n_heads * DSA_HEAD_DIM) + h * DSA_HEAD_DIM + t] = bfloat(acc * (ltot > 0.0f ? (1.0f / ltot) : 0.0f));
}

// Stage 3: Commit ONLY accepted path nodes [accept_ids[0..n_accept-1]] to exact BF16 KV & BF16 ix_cache.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_tree_commit_kv(
    device const bfloat* qkv [[buffer(0)]],
    device const uint* accept_ids [[buffer(1)]], // [n_accept] node indices along winning path
    device bfloat* kv_cache [[buffer(2)]],
    device const bfloat* ln_w [[buffer(3)]],
    device const bfloat* ln_b [[buffer(4)]],
    device bfloat* ix_cache [[buffer(5)]],       // exact BF16 [slots, slot_keys, 128]
    constant DsaTreeArgs& a [[buffer(6)]],
    uint k_idx [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  if (k_idx >= a.n_accept) return;
  const uint node = accept_ids[k_idx];
  const ulong entry = ulong(a.slot) * a.slot_keys + (a.prefix_len + k_idx);
  device const bfloat* qkv_row = qkv + ulong(node) * a.qkv_stride;
  device bfloat* dst = kv_cache + entry * DSA_BF16_KV_ELEMS;
  const uint q_dim = a.n_heads * DSA_HEAD_DIM;
  dst[t] = qkv_row[q_dim + t];
  dst[256u + t] = qkv_row[q_dim + 256u + t];

  if (a.has_ix) {
    float x = 0.0f;
    if (t < DSA_IDX_DIM) {
      x = float(qkv_row[q_dim + 512u + t]);
      const float s = simd_sum(x);
      if (lane == 0u) part[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float diff = 0.0f;
    if (t < DSA_IDX_DIM) {
      const float mean = (part[0] + part[1] + part[2] + part[3]) * (1.0f / 128.0f);
      diff = x - mean;
      const float v = simd_sum(diff * diff);
      if (lane == 0u) part[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < DSA_IDX_DIM) {
      const float var = (part[0] + part[1] + part[2] + part[3]) * (1.0f / 128.0f);
      device bfloat* ix_dst = ix_cache + entry * DSA_BF16_IX_ELEMS;
      ix_dst[t] = bfloat(fma(diff * rsqrt(var + 1e-6f), float(ln_w[t]), float(ln_b[t])));
    }
  }
}
