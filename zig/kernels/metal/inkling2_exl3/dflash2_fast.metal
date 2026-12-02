// Batched multi-stream DFlash2 attention and sharded exact top-32 kernels.

struct df_blk_desc { ulong k_ptr, v_ptr; uint anchor, first, blocks, hi, from, row_base; };
struct df_prep_batch_args { uint rows, heads, kv_heads, stride, q_off, k_off, v_off, ring, n_blocks; float eps, theta; };
struct df_dvec_batch_args { uint rows, heads, groups, max_blocks, window, ring, n_blocks; float scale; };
struct df_mvec_batch_args { uint rows, heads, max_blocks, n_blocks; };
struct df_topk_shard_args { uint n, stride, shards, from_map; };
struct df_topk_merge_args { uint shards; };

// Batched Q/K per-head RMSNorm, RoPE and ring scatter across active DFlash2 blocks.
[[kernel, max_total_threads_per_threadgroup(32)]] void df_prep_batch(const device bfloat* X [[buffer(0)]], const device bfloat* qw [[buffer(1)]],
    const device bfloat* kw [[buffer(2)]], constant df_prep_batch_args& a [[buffer(3)]],
    constant df_blk_desc* descs [[buffer(4)]], device bfloat* Q [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y, s = tg.z;
  if (unit >= a.heads + a.kv_heads || row >= a.rows || s >= a.n_blocks) return;
  const df_blk_desc desc = descs[s];
  const bool is_q = unit < a.heads;
  const uint head = is_q ? unit : unit - a.heads;
  const size_t r = (size_t)desc.row_base + row;
  const device bfloat* src = X + r * a.stride + (is_q ? a.q_off : a.k_off) + (size_t)head * 128;
  const device bfloat* w = is_q ? qw : kw;
  const uint p = desc.anchor + row;
  const size_t slot = p % a.ring;
  device bfloat* K = (device bfloat*)desc.k_ptr;
  device bfloat* y = is_q ? Q + (r * a.heads + head) * 128 : K + (slot * a.kv_heads + head) * 128;
  float v[4];
  float sum = 0.0f;
  for (uint j = 0; j < 4; ++j) {
    v[j] = float(src[lane + 32 * j]);
    sum = fma(v[j], v[j], sum);
  }
  const float inv = precise::rsqrt(simd_sum(sum) / 128.0f + a.eps);
  threadgroup float nrm[128];
  for (uint j = 0; j < 4; ++j) nrm[lane + 32 * j] = float(bfloat(float(w[lane + 32 * j]) * float(bfloat(v[j] * inv))));
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0; j < 4; ++j) {
    const uint d = lane + 32 * j;
    const uint i = d % 64;
    const float angle = float(p) * (1.0f / precise::pow(a.theta, float(2 * i) / 128.0f));
    const float c = float(bfloat(precise::cos(angle))), si = float(bfloat(precise::sin(angle)));
    const float rot = d < 64 ? -nrm[d + 64] : nrm[d - 64];
    y[d] = bfloat(float(bfloat(nrm[d] * c)) + float(bfloat(rot * si)));
  }
  if (is_q) return;
  const device bfloat* vs = X + r * a.stride + a.v_off + (size_t)head * 128;
  device bfloat* vd = (device bfloat*)desc.v_ptr + (slot * a.kv_heads + head) * 128;
  for (uint j = 0; j < 4; ++j) vd[lane + 32 * j] = vs[lane + 32 * j];
}

// Batched attention partials over 128-key ring blocks across active DFlash2 streams.
[[kernel, max_total_threads_per_threadgroup(128)]] void df_draft_vec_batch(const device bfloat* Q [[buffer(0)]], constant df_dvec_batch_args& a [[buffer(1)]],
    constant df_blk_desc* descs [[buffer(2)]], device float* PM [[buffer(3)]], device float* PL [[buffer(4)]],
    device float* PO [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint kv = tg.x, row = tg.y;
  const uint s = tg.z / a.max_blocks, z = tg.z % a.max_blocks;
  if (s >= a.n_blocks) return;
  const df_blk_desc desc = descs[s];
  if (z >= desc.blocks) return;
  const uint G = a.heads / a.groups, head = kv * G + g;
  const size_t slot = (((size_t)s * a.heads + head) * a.rows + row) * a.max_blocks + z;
  const uint p = desc.anchor + row;
  const uint lo = max(p + 1 > a.window ? p + 1 - a.window : 0, desc.from);
  const uint block = desc.first + z;
  const uint from = max(lo, block * 128), to = min(desc.hi, block * 128 + 128);
  if (from >= to) {
    if (lane == 0) { PM[slot] = -INFINITY; PL[slot] = 0.0f; }
    return;
  }
  const size_t ld = (size_t)a.groups * 128;
  const device bfloat* K = (const device bfloat*)desc.k_ptr;
  const device bfloat* V = (const device bfloat*)desc.v_ptr;
  const float4 qv = a.scale * float4(*(const device bfloat4*)(Q + ((size_t)(desc.row_base + row) * a.heads + head) * 128 + 4 * lane));
  float4 acc = 0.0f;
  float top = -INFINITY, mass = 0.0f;
  for (uint i0 = from; i0 < to; i0 += 4) {
    float score[4];
    float4 vr[4];
    TF_UNROLL_4
    for (uint u = 0; u < 4; ++u) {
      const bool live = i0 + u < to;
      const size_t at = (size_t)((live ? i0 + u : from) % a.ring) * ld + kv * 128 + 4 * lane;
      vr[u] = float4(*(const device bfloat4*)(V + at));
      const float sc = simd_sum(dot(qv, float4(*(const device bfloat4*)(K + at))));
      score[u] = live ? sc : -INFINITY;
    }
    const float peak = max(max(top, max(score[0], score[1])), max(score[2], score[3]));
    const float rescale = fast::exp(top - peak);
    mass *= rescale;
    acc *= rescale;
    TF_UNROLL_4
    for (uint u = 0; u < 4; ++u) {
      const float w = fast::exp(score[u] - peak);
      mass += w;
      acc += w * vr[u];
    }
    top = peak;
  }
  if (lane == 0) { PM[slot] = top; PL[slot] = mass; }
  *(device float4*)(PO + slot * 128 + 4 * lane) = acc;
}

// Batched merge of attention partials across active DFlash2 streams.
[[kernel, max_total_threads_per_threadgroup(32)]] void df_merge_vec_batch(const device float* PM [[buffer(0)]], const device float* PL [[buffer(1)]],
    const device float* PO [[buffer(2)]], constant df_mvec_batch_args& a [[buffer(3)]],
    constant df_blk_desc* descs [[buffer(4)]], device bfloat* O [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y, s = tg.z;
  if (s >= a.n_blocks) return;
  const df_blk_desc desc = descs[s];
  const uint nblocks = desc.blocks;
  const size_t at = ((size_t)s * a.heads + head) * a.rows + row;
  const device float* ms = PM + at * a.max_blocks;
  const device float* ls = PL + at * a.max_blocks;
  float top = -INFINITY;
  for (uint b = lane; b < nblocks; b += 32) top = max(top, ms[b]);
  top = simd_max(top);
  float total = 0.0f;
  float4 acc = 0.0f;
  for (uint b = 0; b < nblocks; ++b) {
    if (ls[b] <= 0.0f) continue;
    const float f = fast::exp(ms[b] - top);
    total += ls[b] * f;
    acc += f * *(const device float4*)(PO + (at * a.max_blocks + b) * 128 + 4 * lane);
  }
  acc /= total;
  *(device bfloat4*)(O + ((size_t)(desc.row_base + row) * a.heads + head) * 128 + 4 * lane) = bfloat4(acc);
}

inline void df_bitonic_merge32(thread float& v, thread uint& id, uint lane, bool desc) {
  for (uint j = 16u; j > 0u; j >>= 1) {
    const float ov = simd_shuffle_xor(v, ushort(j));
    const uint oi = simd_shuffle_xor(id, ushort(j));
    const bool lo = (lane & j) == 0u;
    const bool want_better = desc ? lo : !lo;
    if (want_better ? df_before(ov, oi, v, id) : df_before(v, id, ov, oi)) {
      v = ov;
      id = oi;
    }
  }
}

inline void df_bitonic_sort32(thread float& v, thread uint& id, uint lane, bool desc) {
  for (uint k = 2u; k <= 32u; k <<= 1) {
    const bool dir = ((lane & k) == 0u) ? desc : !desc;
    for (uint j = k >> 1; j > 0u; j >>= 1) {
      const float ov = simd_shuffle_xor(v, ushort(j));
      const uint oi = simd_shuffle_xor(id, ushort(j));
      const bool lo = (lane & j) == 0u;
      const bool want_better = dir ? lo : !lo;
      if (want_better ? df_before(ov, oi, v, id) : df_before(v, id, ov, oi)) {
        v = ov;
        id = oi;
      }
    }
  }
}

inline void df_merge_top32(thread float& sv, thread uint& si, float nv, uint ni, uint lane) {
  if (df_before(nv, ni, sv, si)) {
    sv = nv;
    si = ni;
  }
  df_bitonic_merge32(sv, si, lane, true);
}

// Pass 1 of exact sharded top-32: 8 simdgroups stream each shard and tree-merge in 3 barriers.
[[kernel, max_total_threads_per_threadgroup(256)]] void df_topk_shard(const device bfloat* L [[buffer(0)]], const device uint* MAP [[buffer(1)]],
    constant df_topk_shard_args& a [[buffer(2)]], device float* VOUT [[buffer(3)]], device uint* IOUT [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint shard = tg.x, row = tg.y;
  const uint chunk = ((a.n + a.shards - 1u) / a.shards + 31u) & ~31u;
  const uint lo = shard * chunk;
  const uint hi = min(a.n, lo + chunk);
  const device bfloat* src = L + (size_t)row * a.stride;
  float sv = -INFINITY;
  uint si = 0xffffffffu;
  const uint first_base = lo + sg * 32u;
  if (first_base < hi) {
    const uint col = first_base + lane;
    if (col < hi) {
      const float v = float(src[col]);
      if (!isnan(v)) { sv = v; si = col; }
    }
    df_bitonic_sort32(sv, si, lane, true);
  }
  for (uint base = first_base + 256u; base < hi; base += 256u) {
    const uint col = base + lane;
    float nv = -INFINITY;
    uint ni = 0xffffffffu;
    if (col < hi) {
      const float v = float(src[col]);
      if (!isnan(v)) { nv = v; ni = col; }
    }
    const float tv = simd_broadcast(sv, ushort(31));
    const uint ti = simd_broadcast(si, ushort(31));
    if (!simd_any(df_before(nv, ni, tv, ti))) continue;
    df_bitonic_sort32(nv, ni, lane, false);
    df_merge_top32(sv, si, nv, ni, lane);
  }
  threadgroup float tg_v[8][32];
  threadgroup uint tg_i[8][32];
  if (sg >= 4u) { tg_v[sg][31u - lane] = sv; tg_i[sg][31u - lane] = si; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 4u) df_merge_top32(sv, si, tg_v[sg + 4u][lane], tg_i[sg + 4u][lane], lane);
  if (sg >= 2u && sg < 4u) { tg_v[sg][31u - lane] = sv; tg_i[sg][31u - lane] = si; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 2u) df_merge_top32(sv, si, tg_v[sg + 2u][lane], tg_i[sg + 2u][lane], lane);
  if (sg == 1u) { tg_v[1][31u - lane] = sv; tg_i[1][31u - lane] = si; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    df_merge_top32(sv, si, tg_v[1][lane], tg_i[1][lane], lane);
    const size_t out = ((size_t)row * a.shards + shard) * 32u + lane;
    VOUT[out] = sv;
    IOUT[out] = (a.from_map != 0u && si != 0xffffffffu) ? MAP[si] : si;
  }
}

// Pass 2 of exact sharded top-32: one simdgroup merges a row's sorted shards with zero barriers.
[[kernel, max_total_threads_per_threadgroup(32)]] void df_topk_merge(const device float* VIN [[buffer(0)]], const device uint* IIN [[buffer(1)]],
    constant df_topk_merge_args& a [[buffer(2)]], device float* VOUT [[buffer(3)]], device uint* IOUT [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y;
  const size_t base = (size_t)row * a.shards * 32u;
  float sv = VIN[base + lane];
  uint si = IIN[base + lane];
  for (uint sh = 1u; sh < a.shards; ++sh) {
    const size_t off = base + (size_t)sh * 32u + (31u - lane);
    const float nv = VIN[off];
    const uint ni = IIN[off];
    if (!df_before(simd_broadcast(nv, ushort(31)), simd_broadcast(ni, ushort(31)),
                   simd_broadcast(sv, ushort(31)), simd_broadcast(si, ushort(31)))) continue;
    df_merge_top32(sv, si, nv, ni, lane);
  }
  VOUT[(size_t)row * 32u + lane] = sv;
  IOUT[(size_t)row * 32u + lane] = si;
}

struct df_edges_slot { uint row_base, slots, seq_off, pad; };
struct df_edges_args { uint n_blocks, rank, k, vocab, ustride; float softcap; };

// Conditional [n_blocks, 7, k, k] transition softmax lattice over top-k candidates; grid (k, slots, n_blocks), TG 32.
[[max_total_threads_per_threadgroup(32)]]
kernel void df_edges(const device uint* seq_base [[buffer(0)]], const device float* UV [[buffer(1)]],
    const device uint* UI [[buffer(2)]], const device bfloat* H [[buffer(3)]],
    const device bfloat* A [[buffer(4)]], const device bfloat* B [[buffer(5)]],
    constant df_edges_slot* slot_desc [[buffer(6)]], constant df_edges_args& a [[buffer(7)]],
    device float* PROBS [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pred_i = tg.x, pos = tg.y, blk = tg.z;
  if (blk >= a.n_blocks || pred_i >= a.k) return;
  const df_edges_slot sl = slot_desc[blk];
  if (pos >= sl.slots) return;
  const size_t blk_off = (size_t)blk * 7u * a.k * a.k;
  const size_t out_off = blk_off + ((size_t)pos * a.k + pred_i) * a.k;
  if (pos == 0u && pred_i > 0u) {
    if (lane < a.k) PROBS[out_off + lane] = 0.0f;
    return;
  }
  const device uint* seq = seq_base + sl.seq_off;
  const device float* uv = UV + (size_t)sl.row_base * a.ustride;
  const device uint* ui = UI + (size_t)sl.row_base * a.ustride;
  const device bfloat* hh = H + (size_t)sl.row_base * a.rank;
  const uint raw_prev = (pos == 0u) ? seq[0] : ui[(size_t)(pos - 1u) * a.ustride + pred_i];
  const uint prev = min(raw_prev, a.vocab - 1u);
  float ah[8];
  for (uint j = 0u; j < 8u; ++j) {
    const uint r = j * 32u + lane;
    ah[j] = (r < a.rank) ? float(bfloat(float(A[(size_t)prev * a.rank + r]) * float(hh[(size_t)pos * a.rank + r]))) : 0.0f;
  }
  float scores[16];
  float mx = -INFINITY;
  for (uint s = 0u; s < a.k; ++s) {
    const uint cand = ui[(size_t)pos * a.ustride + s];
    float sc = -INFINITY;
    if (cand < a.vocab) {
      float acc = 0.0f;
      for (uint j = 0u; j < 8u; ++j) {
        const uint r = j * 32u + lane;
        if (r < a.rank) acc += ah[j] * float(B[(size_t)cand * a.rank + r]);
      }
      const float raw = uv[(size_t)pos * a.ustride + s] + simd_sum(acc);
      sc = (a.softcap > 0.0f) ? (a.softcap * precise::tanh(raw / a.softcap)) : raw;
    }
    scores[s] = sc;
    mx = max(mx, sc);
  }
  float mass = 0.0f;
  float w[16];
  for (uint s = 0u; s < a.k; ++s) {
    w[s] = (scores[s] > -INFINITY && mx > -INFINITY) ? precise::exp(scores[s] - mx) : 0.0f;
    mass += w[s];
  }
  if (lane < a.k) {
    PROBS[out_off + lane] = (mass > 0.0f) ? (w[lane] / mass) : 0.0f;
  }
}
