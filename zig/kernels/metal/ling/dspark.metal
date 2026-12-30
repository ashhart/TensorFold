// Metal kernels for Ling-3.3-flash DSpark drafter: MLA SWA ring, split-K attention, Markov head, tap copy.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint DS_LAT = 512u;
constant constexpr uint DS_ROPE = 64u;
constant constexpr uint DS_KEY = DS_LAT + DS_ROPE; // 576
constant constexpr uint DS_NOPE = 128u;
constant constexpr uint DS_QD = DS_NOPE + DS_ROPE; // 192
constant constexpr uint DS_SPLITS = 8u;

struct LingDsTapArgs {
  uint rows, hidden, streams, taps, at, mode;
};

struct LingDsKvArgs {
  uint rows, pos0, ring_cap, pad;
  float eps;
};

struct LingDsAttnArgs {
  uint rows, pos0, heads, hi, window, ring_cap, floor, q_stride;
  float scale;
};

struct LingDsMarkovArgs {
  uint vocab, rank, step, pad;
};

// Copy target post-layer residual [rows, hidden] into tap buffer F[rows, taps, hidden] at slot `at`.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_dspark_tap(
    const device bfloat* H [[buffer(0)]],
    device bfloat* F [[buffer(1)]],
    constant LingDsTapArgs& a [[buffer(2)]],
    uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.hidden || p.y >= a.rows) return;
  F[(ulong(p.y) * a.taps + a.at) * a.hidden + p.x] = H[ulong(p.y) * a.hidden + p.x];
}

// RMSNorm k_nope[0..512] + GPT-J RoPE on k_rope[512..576] -> ring[(pos0 + r) % ring_cap]; grid=(rows,1,1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_dspark_kv_write(
    const device bfloat* kv [[buffer(0)]],
    const device bfloat* kva_norm [[buffer(1)]],
    const device float* angles [[buffer(2)]],
    device bfloat* ring [[buffer(3)]],
    constant LingDsKvArgs& a [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.ring_cap == 0u) return;
  threadgroup float part[8];
  const device bfloat* src = kv + ulong(row) * DS_KEY;
  const uint slot = (a.pos0 + row) % a.ring_cap;
  device bfloat* dst = ring + ulong(slot) * DS_KEY;

  // 256 threads cover 512 latent dims (2 elements per thread).
  const uint i0 = tid;
  const uint i1 = tid + 256u;
  const float v0 = float(src[i0]);
  const float v1 = float(src[i1]);
  float s = simd_sum(fma(v0, v0, v1 * v1));
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint k = 0u; k < 8u; ++k) total += part[k];
  const float inv = precise::rsqrt(total * (1.0f / float(DS_LAT)) + a.eps);
  dst[i0] = bfloat(v0 * inv * float(kva_norm[i0]));
  dst[i1] = bfloat(v1 * inv * float(kva_norm[i1]));

  // First 32 threads rotate the 64-dim k_rope via Ling GPT-J pairs (2t, 2t+1) -> (t, t+32).
  if (tid < 32u) {
    const float x0 = float(src[DS_LAT + 2u * tid]);
    const float x1 = float(src[DS_LAT + 2u * tid + 1u]);
    const uint at = (row * 32u + tid) * 2u;
    const float c = angles[at];
    const float sn = angles[at + 1u];
    dst[DS_LAT + tid] = bfloat(fma(x0, c, -(x1 * sn)));
    dst[DS_LAT + tid + 32u] = bfloat(fma(x1, c, x0 * sn));
  }
}

// Split-K bidirectional SWA absorbed MLA attention over ring[lo..hi); 8 heads per TG share 576-bf16 KV.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_dspark_mla_attend(
    const device bfloat* q [[buffer(0)]],
    const device float* qlat [[buffer(1)]],
    const device bfloat* ring [[buffer(2)]],
    device float* pm [[buffer(3)]],
    device float* pl [[buffer(4)]],
    device float* po [[buffer(5)]],
    constant LingDsAttnArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x * 8u + sg;
  const uint sp = tg.y;
  const uint row = tg.z;
  if (row >= a.rows || sp >= DS_SPLITS || a.ring_cap == 0u) return;

  const uint pos = a.pos0 + row;
  const uint win_lo = (pos + 1u > a.window) ? (pos + 1u - a.window) : 0u;
  const uint lo = max(a.floor, win_lo);
  const uint hi = a.hi;
  const uint total = (hi > lo) ? (hi - lo) : 0u;
  const uint per = (total + DS_SPLITS - 1u) / DS_SPLITS;
  const uint k_from = lo + min(total, sp * per);
  const uint k_to = lo + min(total, (sp + 1u) * per);

  const bool live = head < a.heads;
  const ulong out_slot = (ulong(row) * a.heads + head) * DS_SPLITS + sp;

  if (k_from >= k_to) {
    if (live && lane == 0u) {
      pm[out_slot] = -INFINITY;
      pl[out_slot] = 0.0f;
    }
    return;
  }

  float ql[16];
  float qr0 = 0.0f, qr1 = 0.0f;
  float acc[16];
  if (live) {
    const device float* ql_ptr = qlat + (ulong(row) * a.heads + head) * DS_LAT;
    const device bfloat* qr_ptr = q + ulong(row) * a.q_stride + ulong(head) * DS_QD + DS_NOPE;
    for (uint j = 0u; j < 16u; ++j) {
      ql[j] = ql_ptr[lane + 32u * j];
      acc[j] = 0.0f;
    }
    qr0 = float(qr_ptr[lane]);
    qr1 = float(qr_ptr[lane + 32u]);
  }

  threadgroup bfloat k_sh[DS_KEY];
  float m = -INFINITY;
  float l = 0.0f;

  for (uint t = k_from; t < k_to; ++t) {
    const device bfloat* kptr = ring + ulong(t % a.ring_cap) * DS_KEY;
    k_sh[tid] = kptr[tid];
    k_sh[tid + 256u] = kptr[tid + 256u];
    if (tid < 64u) k_sh[tid + 512u] = kptr[tid + 512u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (live) {
      float dot = qr0 * float(k_sh[DS_LAT + lane]) + qr1 * float(k_sh[DS_LAT + lane + 32u]);
      for (uint j = 0u; j < 16u; ++j) {
        dot = fma(ql[j], float(k_sh[lane + 32u * j]), dot);
      }
      const float sc = simd_sum(dot) * a.scale;
      const float m_new = max(m, sc);
      const float alpha = (m == -INFINITY) ? 0.0f : precise::exp(m - m_new);
      const float w = precise::exp(sc - m_new);
      l = l * alpha + w;
      for (uint j = 0u; j < 16u; ++j) {
        acc[j] = fma(w, float(k_sh[lane + 32u * j]), acc[j] * alpha);
      }
      m = m_new;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (live) {
    if (lane == 0u) {
      pm[out_slot] = m;
      pl[out_slot] = l;
    }
    device float* po_dst = po + out_slot * DS_LAT;
    for (uint j = 0u; j < 16u; ++j) {
      po_dst[lane + 32u * j] = acc[j];
    }
  }
}

// Merge DS_SPLITS attention partials into olat[row, head, 512] float; grid=(heads, rows, 1), TG=256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_dspark_mla_merge(
    const device float* pm [[buffer(0)]],
    const device float* pl [[buffer(1)]],
    const device float* po [[buffer(2)]],
    device float* olat [[buffer(3)]],
    constant LingDsAttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint head = tg.x;
  const uint row = tg.y;
  if (head >= a.heads || row >= a.rows) return;

  const ulong base_slot = (ulong(row) * a.heads + head) * DS_SPLITS;
  float m_all = -INFINITY;
  for (uint s = 0u; s < DS_SPLITS; ++s) {
    m_all = max(m_all, pm[base_slot + s]);
  }
  float l_all = 0.0f;
  float w_sp[DS_SPLITS];
  for (uint s = 0u; s < DS_SPLITS; ++s) {
    const float ms = pm[base_slot + s];
    const float ws = (ms == -INFINITY) ? 0.0f : precise::exp(ms - m_all);
    w_sp[s] = ws;
    l_all += pl[base_slot + s] * ws;
  }
  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint s = 0u; s < DS_SPLITS; ++s) {
    const float ws = w_sp[s];
    if (ws == 0.0f) continue;
    const device float* src = po + (base_slot + s) * DS_LAT;
    acc0 = fma(src[tid], ws, acc0);
    acc1 = fma(src[tid + 256u], ws, acc1);
  }
  device float* dst = olat + (ulong(row) * a.heads + head) * DS_LAT;
  dst[tid] = acc0 * inv_l;
  dst[tid + 256u] = acc1 * inv_l;
}

// Vanilla BF16 low-rank Markov step: base_logits[step, v] + dot(W2[v], W1[seq[step]]); 8 rows/TG.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_dspark_markov_step(
    const device bfloat* base_logits [[buffer(0)]],
    const device bfloat* w1 [[buffer(1)]],
    const device bfloat* w2 [[buffer(2)]],
    const device uint* seq [[buffer(3)]],
    device float* best [[buffer(4)]],
    device uint* best_id [[buffer(5)]],
    constant LingDsMarkovArgs& a [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float e[256];
  threadgroup float vals[8];
  threadgroup uint ids[8];

  const uint prev = seq[a.step];
  if (tid < a.rank) {
    e[tid] = float(w1[ulong(prev) * a.rank + tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint v = group * 8u + sg;
  float score = -INFINITY;
  if (v < a.vocab) {
    const device bfloat* wrow = w2 + ulong(v) * a.rank;
    float dot = 0.0f;
    for (uint c = lane * 4u; c < a.rank; c += 128u) {
      const float4 wv = float4(*(const device bfloat4*)(wrow + c));
      dot = fma(wv.x, e[c], fma(wv.y, e[c + 1u], fma(wv.z, e[c + 2u], fma(wv.w, e[c + 3u], dot))));
    }
    dot = simd_sum(dot);
    if (lane == 0u) {
      score = float(base_logits[ulong(a.step) * a.vocab + v]) + dot;
    }
  }
  if (lane == 0u) {
    vals[sg] = score;
    ids[sg] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint k = 0u; k < 8u; ++k) {
      const float sv = vals[k];
      const uint si = ids[k];
      if (si < a.vocab && (sv > bv || (sv == bv && si < bi))) {
        bv = sv;
        bi = si;
      }
    }
    best[group] = bv;
    best_id[group] = bi;
  }
}

// Final reduction over per-TG (best, best_id) -> seq[step + 1]; grid=(1, 1, 1), TG=1024.
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_ling_dspark_markov_pick(
    const device float* best [[buffer(0)]],
    const device uint* best_id [[buffer(1)]],
    device uint* seq [[buffer(2)]],
    constant uint2& a [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float vals[32];
  threadgroup uint ids[32];

  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  for (uint i = tid; i < a.x; i += 1024u) {
    const float sv = best[i];
    const uint si = best_id[i];
    if (sv > bv || (sv == bv && si < bi)) {
      bv = sv;
      bi = si;
    }
  }
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float ov = simd_shuffle_xor(bv, d);
    const uint oi = simd_shuffle_xor(bi, d);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0u) {
    vals[sg] = bv;
    ids[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  bv = vals[lane];
  bi = ids[lane];
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float ov = simd_shuffle_xor(bv, d);
    const uint oi = simd_shuffle_xor(bi, d);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0u) seq[a.y + 1u] = bi;
}

// The logits markov_step scores, whole and in BF16, as the target samples its own; 8 rows/TG.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_dspark_markov_row(
    const device bfloat* base_logits [[buffer(0)]],
    const device bfloat* w1 [[buffer(1)]],
    const device bfloat* w2 [[buffer(2)]],
    const device uint* seq [[buffer(3)]],
    device bfloat* row [[buffer(4)]],
    constant LingDsMarkovArgs& a [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint v = group * 8u + sg;
  if (v >= a.vocab) return;
  const device bfloat* e = w1 + ulong(seq[a.step]) * a.rank;
  const device bfloat* wrow = w2 + ulong(v) * a.rank;
  float sum = 0.0f;
  for (uint c = lane * 4u; c < a.rank; c += 128u) {
    sum += dot(float4(*(const device bfloat4*)(wrow + c)), float4(*(const device bfloat4*)(e + c)));
  }
  sum = simd_sum(sum);
  if (lane != 0u) return;
  const bfloat base = base_logits[ulong(a.step) * a.vocab + v];
  row[v] = sum == 0.0f ? base : bfloat(float(base) + sum); // -0 + 0 is +0, which the draw orders before -0
}
