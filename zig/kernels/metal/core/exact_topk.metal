// Exact top-k candidates for the host keyed draws, step for step with the lanes host reference; one row a group.
#include <metal_stdlib>
using namespace metal;
// Each is also a constant in the lanes exact top-k host module, which does not compile when its value differs.
#define TF_EXACT_THREADS 1024
#define TF_EXACT_MAX_K 128
#define TF_EXACT_ROW_WORDS 130
#define TF_EXACT_HOST 1u
struct ExactParams { uint vocab; };
struct ExactRule { uint k, inv_t_bits; };

// Mini's key (f32Key): a logit times 1 / T; `bad` where the host might key it differently.
inline uint tf_exact_key_f32(const device float* row, uint i, float inv_t, thread bool& bad) {
  const uint raw = as_type<uint>(row[i]);
  const uint e = raw & 0x7f800000u;
  if (e == 0x7f800000u || (e == 0u && (raw & 0x007fffffu) != 0u)) bad = true;
  const uint v = as_type<uint>(as_type<float>(raw) * inv_t);
  const uint ve = v & 0x7f800000u;
  if (ve == 0x7f800000u || (ve == 0u && (raw & 0x7fffffffu) != 0u)) bad = true;
  return (v & 0x80000000u) != 0u ? ~v : (v | 0x80000000u);
}

// Qwen's key (bf16Key): both zeros alike; `bad` for a non-finite word.
inline uint tf_exact_key_bf16(const device ushort* row, uint i, thread bool& bad) {
  const uint w = uint(row[i]);
  if ((w & 0x7f80u) == 0x7f80u) bad = true;
  return (w & 0x8000u) != 0u ? ((0x10000u - w) & 0xffffu) : (w ^ 0x8000u);
}

template <bool F32>
inline uint tf_exact_key(const device uchar* row, uint i, float inv_t, thread bool& bad) {
  if (F32) return tf_exact_key_f32((const device float*)row, i, inv_t, bad);
  return tf_exact_key_bf16((const device ushort*)row, i, bad);
}

// scal: [0] prefix, [1] mask, [2] ties to take, [3] ties taken; counters: [0] host flag, [1] keys above the k-th.
template <bool F32>
inline void tf_exact_topk(const device uchar* logits, constant ExactRule* rules, device uint* out,
                          constant ExactParams& p, uint row, uint t, uint simd, uint lane,
                          threadgroup atomic_uint* hist, threadgroup atomic_uint* counters, threadgroup uint* scal,
                          threadgroup uint* cand_key, threadgroup uint* cand_id, threadgroup uint* sums) {
  const uint n = p.vocab;
  const uint k = min(rules[row].k, n);
  const float inv_t = as_type<float>(rules[row].inv_t_bits);
  const device uchar* r = logits + ulong(row) * ulong(n) * (F32 ? 4ul : 2ul);
  device uint* o = out + ulong(row) * TF_EXACT_ROW_WORDS;
  if (k == 0u || k > TF_EXACT_MAX_K) {
    if (t == 0u) { o[0] = 0u; o[1] = k == 0u ? 0u : TF_EXACT_HOST; }
    return;
  }
  if (t == 0u) { scal[0] = 0u; scal[1] = 0u; scal[2] = k; scal[3] = 0u; }
  if (t < 2u) atomic_store_explicit(&counters[t], 0u, memory_order_relaxed);
  const uint digits = F32 ? 4u : 2u;
  for (uint d = 0u; d < digits; d++) {
    const uint shift = (digits - 1u - d) * 8u;
    for (uint b = t; b < 256u; b += TF_EXACT_THREADS) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint prefix = scal[0], mask = scal[1];
    bool bad = false;
    for (uint i = t; i < n; i += TF_EXACT_THREADS) {
      const uint key = tf_exact_key<F32>(r, i, inv_t, bad);
      if ((key & mask) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
    }
    if (bad) atomic_store_explicit(&counters[0], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&counters[0], memory_order_relaxed) != 0u) {
      if (t == 0u) { o[0] = 0u; o[1] = TF_EXACT_HOST; }
      return;
    }
    if (t == 0u) {
      const uint need = scal[2];
      uint b = 256u, above = 0u;
      while (b > 0u) {
        b--;
        const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (above + c >= need) break;
        above += c;
      }
      scal[0] = prefix | (b << shift);
      scal[1] = mask | (255u << shift);
      scal[2] = need - above;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint kth = scal[0], take = scal[2], gt = k - take;
  for (uint base = 0u; base < n; base += TF_EXACT_THREADS) {
    const uint i = base + t;
    bool unused = false;
    const uint key = i < n ? tf_exact_key<F32>(r, i, inv_t, unused) : 0u;
    if (i < n && key > kth) {
      const uint at = atomic_fetch_add_explicit(&counters[1], 1u, memory_order_relaxed);
      cand_key[at] = key;
      cand_id[at] = i;
    }
    const uint eq = (i < n && key == kth) ? 1u : 0u;
    const uint before = simd_prefix_exclusive_sum(eq);
    const uint total = simd_sum(eq);
    if (lane == 0u) sums[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint offset = 0u;
    for (uint s = 0u; s < simd; s++) offset += sums[s];
    const uint taken = scal[3];
    const uint place = taken + offset + before;
    if (eq != 0u && place < take) {
      cand_key[gt + place] = key;
      cand_id[gt + place] = i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      uint all = 0u;
      for (uint s = 0u; s < TF_EXACT_THREADS / 32u; s++) all += sums[s];
      scal[3] = taken + all;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (scal[3] >= take && atomic_load_explicit(&counters[1], memory_order_relaxed) >= gt) break;
  }
  if (t < k) {
    const uint key = cand_key[t], id = cand_id[t];
    uint rank = 0u;
    for (uint j = 0u; j < k; j++) {
      const uint kj = cand_key[j], ij = cand_id[j];
      rank += (kj > key || (kj == key && ij < id)) ? 1u : 0u;
    }
    o[2u + rank] = id;
  }
  if (t == 0u) { o[0] = k; o[1] = 0u; }
}

// Mini: f32 logits rows, each with its own top_k and 1 / T.
kernel void tf_exact_topk_f32(const device float* logits [[buffer(0)]], constant ExactRule* rules [[buffer(1)]],
                              device uint* out [[buffer(2)]], constant ExactParams& p [[buffer(3)]],
                              uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[256];
  threadgroup atomic_uint counters[2];
  threadgroup uint scal[4];
  threadgroup uint cand_key[TF_EXACT_MAX_K];
  threadgroup uint cand_id[TF_EXACT_MAX_K];
  threadgroup uint sums[TF_EXACT_THREADS / 32];
  tf_exact_topk<true>((const device uchar*)logits, rules, out, p, row, t, simd, lane, hist, counters, scal, cand_key,
                      cand_id, sums);
}

// Qwen: bf16 logits rows, each with its own top_k (its rule's 1 / T is unused).
kernel void tf_exact_topk_bf16(const device ushort* logits [[buffer(0)]], constant ExactRule* rules [[buffer(1)]],
                               device uint* out [[buffer(2)]], constant ExactParams& p [[buffer(3)]],
                               uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[256];
  threadgroup atomic_uint counters[2];
  threadgroup uint scal[4];
  threadgroup uint cand_key[TF_EXACT_MAX_K];
  threadgroup uint cand_id[TF_EXACT_MAX_K];
  threadgroup uint sums[TF_EXACT_THREADS / 32];
  tf_exact_topk<false>((const device uchar*)logits, rules, out, p, row, t, simd, lane, hist, counters, scal, cand_key,
                       cand_id, sums);
}
