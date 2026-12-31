// NemoChonk NoPE DSA Sparse MQA (16 Q heads, 1 KV head, head_dim=256, topk=2048, indexer 4x128). Supports exact.
#include "nc_common.h"

constant constexpr uint HEAD_DIM = 256;
constant constexpr uint IDX_HEADS_MAX = 8;
constant constexpr uint IDX_DIM = 128;
constant constexpr uint BF16_KV_ELEMS = 512; // 256 K bf16 + 256 V bf16 (1024 B/tok)
constant constexpr uint BF16_IX_ELEMS = 128; // 128 K_ix bf16 (256 B/tok)
constant constexpr float MQA_SCALE = 0.0625f;                // 256^-0.5

struct DsaRow {
  uint slot;
  uint pos;
};

struct DsaArgs {
  uint rows;
  uint slot_keys;
  uint topk;
  uint use_sparse;
  uint splits;
  uint qkv_stride; // 4736 when ix_wk fused into qkv, 4608 otherwise
  uint has_ix;
  uint row_base;      // sub-batch row offset for chunked indexer scoring
  uint scores_stride; // compact per-row stride in ix_scores (0 => slot_keys)
  uint n_heads;       // Q heads (16 Nano, 32 Flash)
  uint ix_heads;      // indexer heads (4 Nano, 8 Flash)
  float ix_w_scale;   // 128^-0.5 * ix_heads^-0.5
};

// Fused KV cache write + optional Indexer K LayerNorm & exact BF16 cache write in ONE dispatch! 1 threadgroup (256
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_kv_ix_write(
    device const bfloat* qkv [[buffer(0)]],
    device uchar* kv_cache [[buffer(1)]],
    device const bfloat* ln_w [[buffer(2)]],
    device const bfloat* ln_b [[buffer(3)]],
    device uchar* ix_cache [[buffer(4)]],
    device const DsaRow* mrows [[buffer(5)]],
    constant DsaArgs& a [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  // Separate threadgroup arrays per reduction (sum, variance) prevent inter-simdgroup WAR overwrite races.
  threadgroup float part_sum[4], part_var[4];
  if (r >= a.rows) return;
  const DsaRow mr = mrows[r];
  const ulong entry = ulong(mr.slot) * a.slot_keys + mr.pos;
  device const bfloat* qkv_row = qkv + ulong(r) * a.qkv_stride;
  const uint q_dim = a.n_heads * HEAD_DIM;
  device const bfloat* k_src = qkv_row + q_dim;
  device const bfloat* v_src = k_src + 256;

  // 1. Write exact BF16 KV cache.
  device bfloat* dst = reinterpret_cast<device bfloat*>(kv_cache) + entry * BF16_KV_ELEMS;
  dst[t] = k_src[t];
  dst[256 + t] = v_src[t];

  // 2. Optional Indexer K LayerNorm (128 dims, eps=1e-6) + exact BF16 cache write using threads 0..127!
  if (a.has_ix) {
    float x = 0.0f;
    if (t < IDX_DIM) {
      x = float(qkv_row[q_dim + 512u + t]);
      const float s = simd_sum(x);
      if (lane == 0) part_sum[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float diff = 0.0f;
    if (t < IDX_DIM) {
      const float mean = (part_sum[0] + part_sum[1] + part_sum[2] + part_sum[3]) * (1.0f / 128.0f);
      diff = x - mean;
      const float v = simd_sum(diff * diff);
      if (lane == 0) part_var[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < IDX_DIM) {
      const float var = (part_var[0] + part_var[1] + part_var[2] + part_var[3]) * (1.0f / 128.0f);
      device bfloat* ix_dst = reinterpret_cast<device bfloat*>(ix_cache) + entry * BF16_IX_ELEMS;
      ix_dst[t] = bfloat(fma(diff * rsqrt(var + 1e-6f), float(ln_w[t]), float(ln_b[t])));
    }
  }
}

// Compute indexer scores for sub-batch row r_loc (global row = a.row_base + r_loc).
kernel void nc_dsa_ix_scores(device const bfloat* q_ix [[buffer(0)]],
                             device const bfloat* w_ix [[buffer(1)]],
                             device const uchar* ix_cache [[buffer(2)]],
                             device const DsaRow* mrows [[buffer(3)]],
                             device float* scores [[buffer(4)]],
                             constant DsaArgs& a [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sq[IDX_HEADS_MAX * IDX_DIM];
  threadgroup float sw[IDX_HEADS_MAX];
  const uint r_loc = tg.y;
  if (r_loc >= a.rows) return;
  const uint r = a.row_base + r_loc;
  const DsaRow mr = mrows[r];
  const uint c_end = mr.pos + 1;
  const uint j_base = tg.x * 32;
  if (j_base >= c_end) return;
  const uint stride = (a.scores_stride != 0) ? a.scores_stride : a.slot_keys;
  const uint ih = a.ix_heads;

  for (uint i = tid; i < ih * IDX_DIM; i += 128) {
    sq[i] = float(q_ix[ulong(r) * (ih * IDX_DIM) + i]);
  }
  if (tid < ih) sw[tid] = float(w_ix[ulong(r) * ih + tid]) * a.ix_w_scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong slot_off = ulong(mr.slot) * a.slot_keys;
  device float* dst_row = scores + ulong(r_loc) * stride;
  for (uint iter = 0; iter < 8; ++iter) {
    const uint j = j_base + iter * 4 + sg;
    if (j >= c_end) break;
    device const bfloat* kp = reinterpret_cast<device const bfloat*>(ix_cache) + (slot_off + j) * BF16_IX_ELEMS;
    const float4 kv = nc_bf16x4(*reinterpret_cast<device const uint2*>(kp + lane * 4));
    float total = 0.0f;
    for (uint h = 0; h < ih; ++h) {
      threadgroup const float* qp = sq + h * IDX_DIM + lane * 4;
      float d = qp[0] * kv.x + qp[1] * kv.y + qp[2] * kv.z + qp[3] * kv.w;
      d = simd_sum(d);
      if (d > 0.0f) total = fma(sw[h], d, total);
    }
    if (lane == 0) dst_row[j] = total;
  }
}

// Fast exact top-2048 selection: 2-pass 11-bit radix (optional 10-bit tie pass) + float4 + 1-pass extract.
inline uint nc_f32_ord(float v) {
  if (isnan(v)) return 0u;
  const uint fb = as_type<uint>(v);
  return (fb & 0x80000000u) ? (~fb) : (fb ^ 0x80000000u);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_ix_topk(
    device const float* scores [[buffer(0)]],
    device const DsaRow* mrows [[buffer(1)]],
    device uint* topk_idx [[buffer(2)]],
    constant DsaArgs& a [[buffer(3)]],
    uint r_loc [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[2048];
  threadgroup uint sg_tot[8];
  threadgroup uint sg_g[8];
  threadgroup uint sg_e[8];
  threadgroup uint sm_chosen;
  threadgroup uint sm_cnt;
  threadgroup uint sm_target;
  if (r_loc >= a.rows) return;
  const uint r = a.row_base + r_loc;
  const uint c_end = mrows[r].pos + 1u;
  device uint* dst = topk_idx + ulong(r) * a.topk;
  // A zero target owns no radix bin: leave before the selection would emit from an uninitialized threshold.
  if (a.topk == 0u) return;
  if (c_end <= a.topk) {
    for (uint j = t; j < c_end; j += 256u) dst[j] = j;
    return;
  }
  const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;
  device const float* sr = scores + ulong(r_loc) * stride;
  device const float4* sr4 = reinterpret_cast<device const float4*>(sr);
  const uint n4 = c_end >> 2;
  const uint tail_base = n4 << 2;

  auto find_bin_desc = [&](uint nbins, uint cur_target) {
    const uint per_t = nbins >> 8;
    const uint hi_bin = nbins - 1u - t * per_t;
    uint my_sum = 0u;
    for (uint k = 0u; k < per_t; ++k) {
      my_sum += atomic_load_explicit(&hist[hi_bin - k], memory_order_relaxed);
    }
    const uint excl = simd_prefix_exclusive_sum(my_sum);
    if (lane == 31u) sg_tot[sg] = excl + my_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint g = 0u; g < sg; ++g) sg_off += sg_tot[g];
    const uint base = sg_off + excl;
    if (base < cur_target && base + my_sum >= cur_target) {
      uint acc = base;
      for (uint k = 0u; k < per_t; ++k) {
        const uint b = hi_bin - k;
        const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (acc + c >= cur_target) {
          sm_chosen = b;
          sm_cnt = c;
          sm_target = cur_target - acc;
          break;
        }
        acc += c;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };

  uint target = a.topk;
  uint matched_prefix = 0u;
  uint matched_mask = 0u;

  // Pass 1: top 11 bits [31:21] (2048 bins).
  for (uint b = t; b < 2048u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j4 = t; j4 < n4; j4 += 256u) {
    const float4 fv = sr4[j4];
    atomic_fetch_add_explicit(&hist[nc_f32_ord(fv.x) >> 21u], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&hist[nc_f32_ord(fv.y) >> 21u], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&hist[nc_f32_ord(fv.z) >> 21u], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&hist[nc_f32_ord(fv.w) >> 21u], 1u, memory_order_relaxed);
  }
  if (tail_base + t < c_end) {
    atomic_fetch_add_explicit(&hist[nc_f32_ord(sr[tail_base + t]) >> 21u], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  find_bin_desc(2048u, target);
  matched_prefix = sm_chosen << 21u;
  matched_mask = 0xFFE00000u;
  target = sm_target;

  // Pass 2: middle 11 bits [20:10] (2048 bins) unless Pass 1 already exact.
  if (sm_cnt > 1u && target < sm_cnt) {
    for (uint b = t; b < 2048u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j4 = t; j4 < n4; j4 += 256u) {
      const float4 fv = sr4[j4];
      const uint o0 = nc_f32_ord(fv.x), o1 = nc_f32_ord(fv.y), o2 = nc_f32_ord(fv.z), o3 = nc_f32_ord(fv.w);
      if ((o0 & matched_mask) == matched_prefix) atomic_fetch_add_explicit(&hist[(o0 >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
      if ((o1 & matched_mask) == matched_prefix) atomic_fetch_add_explicit(&hist[(o1 >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
      if ((o2 & matched_mask) == matched_prefix) atomic_fetch_add_explicit(&hist[(o2 >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
      if ((o3 & matched_mask) == matched_prefix) atomic_fetch_add_explicit(&hist[(o3 >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
    }
    if (tail_base + t < c_end) {
      const uint o = nc_f32_ord(sr[tail_base + t]);
      if ((o & matched_mask) == matched_prefix) atomic_fetch_add_explicit(&hist[(o >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    find_bin_desc(2048u, target);
    matched_prefix |= (sm_chosen << 10u);
    matched_mask |= (0x7FFu << 10u);
    target = sm_target;
  }

  // Pass 3: low 10 bits [9:0] (1024 bins) ONLY on rare 22-bit boundary collision.
  if (sm_cnt > 1u && target < sm_cnt) {
    for (uint b = t; b < 1024u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j4 = t; j4 < n4; j4 += 256u) {
      const float4 fv = sr4[j4];
      const uint o0 = nc_f32_ord(fv.x), o1 = nc_f32_ord(fv.y), o2 = nc_f32_ord(fv.z), o3 = nc_f32_ord(fv.w);
      if ((o0 & matched_mask) == matched_prefix) atomic_fetch_add_explicit(&hist[o0 & 0x3FFu], 1u, memory_order_relaxed);
      if ((o1 & matched_mask) == matched_prefix) atomic_fetch_add_explicit(&hist[o1 & 0x3FFu], 1u, memory_order_relaxed);
      if ((o2 & matched_mask) == matched_prefix) atomic_fetch_add_explicit(&hist[o2 & 0x3FFu], 1u, memory_order_relaxed);
      if ((o3 & matched_mask) == matched_prefix) atomic_fetch_add_explicit(&hist[o3 & 0x3FFu], 1u, memory_order_relaxed);
    }
    if (tail_base + t < c_end) {
      const uint o = nc_f32_ord(sr[tail_base + t]);
      if ((o & matched_mask) == matched_prefix) atomic_fetch_add_explicit(&hist[o & 0x3FFu], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    find_bin_desc(1024u, target);
    matched_prefix |= sm_chosen;
    matched_mask = 0xFFFFFFFFu;
    target = sm_target;
  }

  // Index-ordered emission: ascending tile runs plus prefix counts keep the first `target` ties by index.
  const uint ntile = (c_end + 127u) >> 7;
  const uint t_lo = (sg * ntile) >> 3, t_hi = ((sg + 1u) * ntile) >> 3;
  auto classify = [&](uint j, thread uint& gm, thread uint& em) {  // bit k: key j+k is above / equal to the threshold
    float v[4];
    if (n4 != 0u && j + 4u <= c_end) {
      const float4 f = *reinterpret_cast<device const float4*>(sr + j);
      v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    } else {
      for (uint k = 0; k < 4u; ++k) v[k] = (j + k < c_end) ? sr[j + k] : 0.0f;
    }
    gm = 0u; em = 0u;
    for (uint k = 0; k < 4u; ++k) {
      const uint key = nc_f32_ord(v[k]) & matched_mask;
      gm |= ((j + k < c_end && key > matched_prefix) ? 1u : 0u) << k;
      em |= ((j + k < c_end && key == matched_prefix) ? 1u : 0u) << k;
    }
  };
  uint g_cnt = 0u, e_cnt = 0u;
  for (uint tl = t_lo; tl < t_hi; ++tl) {
    uint gm, em;
    classify((tl << 7) + lane * 4u, gm, em);
    g_cnt += popcount(gm); e_cnt += popcount(em);
  }
  g_cnt = simd_sum(g_cnt); e_cnt = simd_sum(e_cnt);
  if (lane == 0u) { sg_g[sg] = g_cnt; sg_e[sg] = e_cnt; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint g_run = 0u, e_run = 0u;
  for (uint w = 0; w < sg; ++w) { g_run += sg_g[w]; e_run += sg_e[w]; }
  for (uint tl = t_lo; tl < t_hi; ++tl) {
    const uint j0 = (tl << 7) + lane * 4u;
    uint gm, em;
    classify(j0, gm, em);
    const uint pc = (popcount(gm) << 16) | popcount(em);
    const uint ex = simd_prefix_exclusive_sum(pc);
    const uint tot = simd_broadcast(ex + pc, 31);
    uint gl = g_run + (ex >> 16), el = e_run + (ex & 0xFFFFu);
    for (uint k = 0; k < 4u; ++k) {
      if ((gm >> k) & 1u) {
        const uint pos = gl + ((el < target) ? el : target);
        ++gl;
        if (pos < a.topk) dst[pos] = j0 + k;
      } else if ((em >> k) & 1u) {
        const uint rank = el++;
        if (rank < target && gl + rank < a.topk) dst[gl + rank] = j0 + k;
      }
    }
    g_run += tot >> 16; e_run += tot & 0xFFFFu;
  }
}

// Direct single-pass MQA Attention (splits == 1): writes BF16 output directly, ZERO partial/merge! Used for ALL
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_mqa_direct(
    device const bfloat* qkv [[buffer(0)]],
    device const uchar* kv_cache [[buffer(1)]],
    device const DsaRow* mrows [[buffer(2)]],
    device const uint* topk_idx [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant DsaArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sk[2][HEAD_DIM];
  threadgroup float sv[2][HEAD_DIM];
  const uint r = tg.x, h_base = tg.y * 16u;
  if (r >= a.rows || h_base >= a.n_heads) return;
  const DsaRow mr = mrows[r];
  const uint c_end = mr.pos + 1;
  const bool sparse = (a.use_sparse != 0 && c_end > a.topk);
  const uint n_keys = sparse ? a.topk : c_end;

  const uint h0 = h_base + sg * 2;
  const uint h1 = h0 + 1;
  const bool valid0 = h0 < a.n_heads, valid1 = h1 < a.n_heads;
  device const bfloat* q_base = qkv + ulong(r) * a.qkv_stride;
  float q0[8], q1[8], acc0[8], acc1[8];
  #pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    const uint d = lane * 8 + i;
    q0[i] = valid0 ? float(q_base[h0 * HEAD_DIM + d]) * MQA_SCALE : 0.0f;
    q1[i] = valid1 ? float(q_base[h1 * HEAD_DIM + d]) * MQA_SCALE : 0.0f;
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }
  float m0 = -INFINITY, l0 = 0.0f;
  float m1 = -INFINITY, l1 = 0.0f;

  const ulong slot_base = ulong(mr.slot) * a.slot_keys;
  device const uint* idx_row = topk_idx + ulong(r) * a.topk;

  auto load_key = [&](uint idx, uint buf) {
    const uint key_pos = sparse ? idx_row[idx] : idx;
    const ulong entry = slot_base + key_pos;
    device const bfloat* kvp = reinterpret_cast<device const bfloat*>(kv_cache) + entry * BF16_KV_ELEMS;
    sk[buf][t] = float(kvp[t]);
    sv[buf][t] = float(kvp[256 + t]);
  };
  // Double-buffered KV row: one barrier per key fences the next row's publish and this row's reuse.
  if (n_keys > 0u) load_key(0u, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = 0; idx < n_keys; ++idx) {
    const uint buf = idx & 1u;
    if (idx + 1u < n_keys) load_key(idx + 1u, buf ^ 1u);

    float s0 = 0.0f, s1 = 0.0f;
    float vv[8];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      const uint d = lane * 8 + i;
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

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  device bfloat* y_row = out + ulong(r) * (a.n_heads * HEAD_DIM);
  #pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    const uint d = lane * 8 + i;
    if (valid0) y_row[h0 * HEAD_DIM + d] = bfloat(acc0[i] * inv0);
    if (valid1) y_row[h1 * HEAD_DIM + d] = bfloat(acc1[i] * inv1);
  }
}

// Split-K MQA Attention (splits > 1): long-context decode!
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_mqa_attend(
    device const bfloat* qkv [[buffer(0)]],
    device const uchar* kv_cache [[buffer(1)]],
    device const DsaRow* mrows [[buffer(2)]],
    device const uint* topk_idx [[buffer(3)]],
    device float* partial [[buffer(4)]],
    constant DsaArgs& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sk[2][HEAD_DIM];
  threadgroup float sv[2][HEAD_DIM];
  const uint split = tg.x, r = tg.y, h_base = tg.z * 16u;
  if (r >= a.rows || split >= a.splits || h_base >= a.n_heads) return;
  const DsaRow mr = mrows[r];
  const uint c_end = mr.pos + 1;
  const bool sparse = (a.use_sparse != 0 && c_end > a.topk);
  const uint n_keys = sparse ? a.topk : c_end;

  const uint h0 = h_base + sg * 2;
  const uint h1 = h0 + 1;
  device const bfloat* q_base = qkv + ulong(r) * a.qkv_stride;
  float q0[8], q1[8], acc0[8], acc1[8];
  #pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    const uint d = lane * 8 + i;
    q0[i] = float(q_base[h0 * HEAD_DIM + d]) * MQA_SCALE;
    q1[i] = float(q_base[h1 * HEAD_DIM + d]) * MQA_SCALE;
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }
  float m0 = -INFINITY, l0 = 0.0f;
  float m1 = -INFINITY, l1 = 0.0f;

  const uint row_splits = min(a.splits, c_end <= 64u ? 1u : (c_end <= 256u ? 4u : 16u));
  const uint chunk = (n_keys + row_splits - 1u) / row_splits;
  const uint k_beg = split * chunk;
  const uint k_end = min(n_keys, k_beg + chunk);
  const ulong slot_base = ulong(mr.slot) * a.slot_keys;
  device const uint* idx_row = topk_idx + ulong(r) * a.topk;

  auto load_key = [&](uint idx, uint buf) {
    const uint key_pos = sparse ? idx_row[idx] : idx;
    const ulong entry = slot_base + key_pos;
    device const bfloat* kvp = reinterpret_cast<device const bfloat*>(kv_cache) + entry * BF16_KV_ELEMS;
    sk[buf][t] = float(kvp[t]);
    sv[buf][t] = float(kvp[256 + t]);
  };
  // Double-buffered KV row: one barrier per key fences the next row's publish and this row's reuse.
  if (k_beg < k_end) load_key(k_beg, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = k_beg; idx < k_end; ++idx) {
    const uint buf = (idx - k_beg) & 1u;
    if (idx + 1u < k_end) load_key(idx + 1u, buf ^ 1u);

    float s0 = 0.0f, s1 = 0.0f;
    float vv[8];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      const uint d = lane * 8 + i;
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

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const ulong p_stride = HEAD_DIM + 2;
  device float* p0 = partial + ((ulong(r) * a.n_heads + h0) * a.splits + split) * p_stride;
  device float* p1 = partial + ((ulong(r) * a.n_heads + h1) * a.splits + split) * p_stride;
  #pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    p0[lane * 8 + i] = acc0[i];
    p1[lane * 8 + i] = acc1[i];
  }
  if (lane == 0) {
    p0[HEAD_DIM + 0] = m0; p0[HEAD_DIM + 1] = l0;
    p1[HEAD_DIM + 0] = m1; p1[HEAD_DIM + 1] = l1;
  }
}

// Merge split-K partials into output [rows, 16 * 256] bf16.
kernel void nc_dsa_mqa_merge(device const float* partial [[buffer(0)]],
                             device bfloat* out [[buffer(1)]],
                             constant DsaArgs& a [[buffer(2)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]]) {
  const uint h = tg.x, r = tg.y;
  if (h >= a.n_heads || r >= a.rows) return;
  const ulong p_stride = HEAD_DIM + 2;
  device const float* base = partial + (ulong(r) * a.n_heads + h) * a.splits * p_stride;
  float mmax = -INFINITY;
  for (uint s = 0; s < a.splits; ++s) {
    const float ms = base[s * p_stride + HEAD_DIM + 0];
    if (ms > mmax) mmax = ms;
  }
  float ltot = 0.0f;
  float acc = 0.0f;
  for (uint s = 0; s < a.splits; ++s) {
    const float ms = base[s * p_stride + HEAD_DIM + 0];
    const float ls = base[s * p_stride + HEAD_DIM + 1];
    if (ls > 0.0f) {
      const float w = precise::exp(ms - mmax);
      ltot = fma(ls, w, ltot);
      acc = fma(base[s * p_stride + t], w, acc);
    }
  }
  out[ulong(r) * (a.n_heads * HEAD_DIM) + h * HEAD_DIM + t] = bfloat(acc * (ltot > 0.0f ? (1.0f / ltot) : 0.0f));
}
