// DeepSeek-V4.1 DSpark GPU Markov chain (full-vocab shared-w2 multi-ask mode + shared helpers).

#define TF_MK_NONE 0xffffffffu
#define TF_MK_SLICES 16u

struct TfMarkovArgs {
  uint vocab;
  uint rows;
  uint step;
  uint parts;
  uint dim;
  uint asks;
  uint topk;
};

// An ask's draws: pos0 stays at byte offset 8 so early_accept can patch it directly.
struct TfMarkovAsk {
  ulong seed;
  ulong pos0;
  float t;
  uint sampled;
  uint top_k;
  float top_p;
  float min_p;
  uint pad;
};

inline float tf_mk_bf16(uint b) {
  return as_type<float>(b << 16);
}

// Order-preserving uint key for IEEE-754 float: NaN -> 0, -inf -> 0x007FFFFF, +/-0 -> 0x80000000.
inline uint tf_mk_fkey(float v) {
  uint u = as_type<uint>(v);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  if (u == 0x80000000u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Matches host.dspark.rankedBefore: higher value wins, ties go to lower id, TF_MK_NONE always loses.
inline bool tf_mk_better(float va, uint ia, float vb, uint ib) {
  if (ia == TF_MK_NONE) return false;
  if (ib == TF_MK_NONE) return true;
  const uint ka = tf_mk_fkey(va);
  const uint kb = tf_mk_fkey(vb);
  return (ka > kb) || (ka == kb && ia < ib);
}

template <uint PER>
inline void tf_mk_row(device const ushort* t, ulong row, uint lane, thread float* out) {
  device const ushort* p = t + row * (32u * PER) + lane * PER;
  if (PER == 8u) {
    const uint4 q = *(device const uint4*)p;
    for (uint i = 0; i < 4u; ++i) {
      out[2u * i] = tf_mk_bf16(q[i] & 0xFFFFu);
      out[2u * i + 1u] = tf_mk_bf16(q[i] >> 16);
    }
  } else {
    for (uint i = 0; i < PER; ++i) out[i] = tf_mk_bf16(p[i]);
  }
}

inline uint tf_mk_prev(constant TfMarkovArgs& a, device const uint* ids, device const uint* drafts, uint j) {
  return a.step == 0u ? ids[j * a.rows] : drafts[j * a.rows + a.step - 1u];
}

template <uint N>
inline void tf_mk_vals(device const ushort* t, ulong row, uint rank, uint col, thread float* out) {
  device const ushort* p = t + row * rank + col;
  if (N % 8u == 0u) {
    for (uint w = 0; w < N / 8u; ++w) {
      const uint4 q = ((device const uint4*)p)[w];
      for (uint i = 0; i < 4u; ++i) {
        out[8u * w + 2u * i] = tf_mk_bf16(q[i] & 0xFFFFu);
        out[8u * w + 2u * i + 1u] = tf_mk_bf16(q[i] >> 16);
      }
    }
  } else {
    for (uint i = 0; i < N; ++i) out[i] = tf_mk_bf16(p[i]);
  }
}

// Full-vocab GPU Markov mode (topk == 0): shares each w2[v] load across up to 4 asks.
template <uint PER>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_markov_z(
    constant TfMarkovArgs& a [[buffer(0)]], device const float* logits [[buffer(1)]],
    device const ushort* w1 [[buffer(2)]], device const ushort* w2 [[buffer(3)]], device const uint* ids [[buffer(4)]],
    device const uint* drafts [[buffer(5)]], device float* part_s [[buffer(6)]], device float* part_z [[buffer(7)]],
    device uint* part_id [[buffer(8)]], device const TfMarkovAsk* asks [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr uint N = 4u * PER;
  constexpr uint RANK = 32u * PER;
  threadgroup float ts[32];
  threadgroup float tz[32];
  threadgroup uint ti[32];
  threadgroup float te[4][RANK];

  const uint j0 = tg.y * 4u;
  const uint nj = min(4u, a.asks - j0);
  const uint sub = lane % 8u, quad = lane / 8u;
  const uint stride = 4u * a.parts * nsg;

  if (nj == 1u) {
    const uint j = j0;
    const TfMarkovAsk k = asks[j];
    const ulong base = tf_key_base(k.seed, k.pos0 + a.step);
    const uint prev = tf_mk_prev(a, ids, drafts, j);
    float e[N];
    tf_mk_vals<N>(w1, prev, RANK, sub * N, e);
    device const float* row = logits + ulong(j * a.rows + a.step) * a.vocab;
    float bs = -INFINITY, bz = -INFINITY;
    uint bi = TF_MK_NONE;
    for (uint v0 = 4u * (tg.x * nsg + sg); v0 < a.vocab; v0 += stride) {
      const uint v = v0 + quad;
      const bool live = v < a.vocab;
      float h[N];
      tf_mk_vals<N>(w2, live ? v : v0, RANK, sub * N, h);
      float s = 0.0f;
      for (uint i = 0; i < N; ++i) s = fma(e[i], h[i], s);
      for (ushort m = 1; m < 8; m <<= 1) s += simd_shuffle_xor(s, m);
      if (sub == 0u && live) {
        const float z = row[v] + s;
        tf_key_beats(bs, bz, bi, k.sampled != 0u ? z / k.t + tf_key_gumbel(tf_key_mix(base ^ ulong(v))) : z, z, v);
      }
    }
    for (ushort off = 16; off > 0; off >>= 1)
      tf_key_beats(bs, bz, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bz, off), simd_shuffle_down(bi, off));
    if (lane == 0u) { ts[sg] = bs; tz[sg] = bz; ti[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    bs = lane < nsg ? ts[lane] : -INFINITY;
    bz = lane < nsg ? tz[lane] : -INFINITY;
    bi = lane < nsg ? ti[lane] : TF_MK_NONE;
    for (ushort off = 16; off > 0; off >>= 1)
      tf_key_beats(bs, bz, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bz, off), simd_shuffle_down(bi, off));
    if (lane == 0u) {
      part_s[j * a.parts + tg.x] = bs;
      part_z[j * a.parts + tg.x] = bz;
      part_id[j * a.parts + tg.x] = bi;
    }
    return;
  }

  TfMarkovAsk ks[4];
  ulong bases[4];
  for (uint q = 0; q < nj; ++q) {
    const uint j = j0 + q;
    ks[q] = asks[j];
    bases[q] = tf_key_base(ks[q].seed, ks[q].pos0 + a.step);
    const uint prev = tf_mk_prev(a, ids, drafts, j);
    if (tid < RANK) te[q][tid] = tf_mk_bf16(w1[ulong(prev) * RANK + tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float bs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float bz[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  uint bi[4] = {TF_MK_NONE, TF_MK_NONE, TF_MK_NONE, TF_MK_NONE};
  for (uint v0 = 4u * (tg.x * nsg + sg); v0 < a.vocab; v0 += stride) {
    const uint v = v0 + quad;
    const bool live = v < a.vocab;
    float h[N];
    tf_mk_vals<N>(w2, live ? v : v0, RANK, sub * N, h);
    for (uint q = 0; q < nj; ++q) {
      float s = 0.0f;
      for (uint i = 0; i < N; ++i) s = fma(te[q][sub * N + i], h[i], s);
      for (ushort m = 1; m < 8; m <<= 1) s += simd_shuffle_xor(s, m);
      if (sub == 0u && live) {
        const float z = logits[ulong((j0 + q) * a.rows + a.step) * a.vocab + v] + s;
        tf_key_beats(bs[q], bz[q], bi[q],
                     ks[q].sampled != 0u ? z / ks[q].t + tf_key_gumbel(tf_key_mix(bases[q] ^ ulong(v))) : z, z, v);
      }
    }
  }
  for (uint q = 0; q < nj; ++q) {
    float s0 = bs[q], z0 = bz[q];
    uint i0 = bi[q];
    for (ushort off = 16; off > 0; off >>= 1)
      tf_key_beats(s0, z0, i0, simd_shuffle_down(s0, off), simd_shuffle_down(z0, off), simd_shuffle_down(i0, off));
    if (lane == 0u) { ts[sg] = s0; tz[sg] = z0; ti[sg] = i0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      s0 = lane < nsg ? ts[lane] : -INFINITY;
      z0 = lane < nsg ? tz[lane] : -INFINITY;
      i0 = lane < nsg ? ti[lane] : TF_MK_NONE;
      for (ushort off = 16; off > 0; off >>= 1)
        tf_key_beats(s0, z0, i0, simd_shuffle_down(s0, off), simd_shuffle_down(z0, off), simd_shuffle_down(i0, off));
      if (lane == 0u) {
        const uint j = j0 + q;
        part_s[j * a.parts + tg.x] = s0;
        part_z[j * a.parts + tg.x] = z0;
        part_id[j * a.parts + tg.x] = i0;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <uint PER>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_markov_pick(
    constant TfMarkovArgs& a [[buffer(0)]], device const float* part_s [[buffer(1)]], device const float* part_z [[buffer(2)]],
    device const uint* part_id [[buffer(3)]], device const ushort* w1 [[buffer(4)]], device const float* cw [[buffer(5)]],
    device const float* hid [[buffer(6)]], device const uint* ids [[buffer(7)]], device uint* drafts [[buffer(8)]],
    device float* conf [[buffer(9)]], uint j [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float bs = -INFINITY, bz = -INFINITY;
  uint bi = TF_MK_NONE;
  for (uint p = lane; p < a.parts; p += 32u) {
    const uint at = j * a.parts + p;
    tf_key_beats(bs, bz, bi, part_s[at], part_z[at], part_id[at]);
  }
  for (ushort off = 16; off > 0; off >>= 1)
    tf_key_beats(bs, bz, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bz, off), simd_shuffle_down(bi, off));
  const uint prev = tf_mk_prev(a, ids, drafts, j);
  float e[PER];
  tf_mk_row<PER>(w1, prev, lane, e);
  float s = 0.0f;
  for (uint i = 0; i < PER; ++i) s = fma(e[i], cw[a.dim + PER * lane + i], s);
  s = simd_sum(s);
  if (lane == 0u) {
    drafts[j * a.rows + a.step] = bi == TF_MK_NONE ? prev : bi;
    conf[j * a.rows + a.step] = 1.0f / (1.0f + precise::exp(-(hid[j * a.rows + a.step] + s)));
  }
}

[[max_total_threads_per_threadgroup(1024)]] kernel void tf_dsv41_markov_hid(
    constant TfMarkovArgs& a [[buffer(0)]], device const ushort* hf [[buffer(1)]], device const float* cw [[buffer(2)]],
    device float* hid [[buffer(3)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float ts[32];
  float s = 0.0f;
  for (uint t = tid; t < a.dim; t += nt) s = fma(cw[t], tf_mk_bf16(hf[ulong(r) * a.dim + t]), s);
  s = simd_sum(s);
  if (lane == 0u) ts[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  s = simd_sum(lane < nsg ? ts[lane] : 0.0f);
  if (lane == 0u) hid[r] = s;
}

// Full-vocab Markov w2 as asymmetric Q4_g32 at rank 256: dot(e, q * sc + bi) = sc * dot(e, q) + bi * sum(e).
inline float4 tf_mk_q4_f4(uint q16) {
  const ushort4 u = ushort4(
      (q16 & 0xFu) | 0x6400u,
      ((q16 >> 4u) & 0xFu) | 0x6400u,
      ((q16 >> 8u) & 0xFu) | 0x6400u,
      ((q16 >> 12u) & 0xFu) | 0x6400u);
  return float4(as_type<half4>(u) - half4(1024.0h));
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_markov_z_q4_8(
    constant TfMarkovArgs& a [[buffer(0)]], device const float* logits [[buffer(1)]],
    device const ushort* w1 [[buffer(2)]], device const uint4* w2_q [[buffer(3)]], device const uint* ids [[buffer(4)]],
    device const uint* drafts [[buffer(5)]], device float* part_s [[buffer(6)]], device float* part_z [[buffer(7)]],
    device uint* part_id [[buffer(8)]], device const TfMarkovAsk* asks [[buffer(9)]],
    device const half2* w2_s [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr uint RANK = 256u;
  threadgroup float ts[32];
  threadgroup float tz[32];
  threadgroup uint ti[32];
  threadgroup float te[4][RANK];
  threadgroup float tes[4][8];

  const uint j0 = tg.y * 4u;
  const uint nj = min(4u, a.asks - j0);
  const uint sub = lane % 8u, quad = lane / 8u;
  const uint stride = 4u * a.parts * nsg;

  if (nj == 1u) {
    const uint j = j0;
    const TfMarkovAsk k = asks[j];
    const ulong base = tf_key_base(k.seed, k.pos0 + a.step);
    const uint prev = tf_mk_prev(a, ids, drafts, j);
    float e[32];
    tf_mk_vals<32>(w1, prev, RANK, sub * 32u, e);
    float4 e4[8];
    float e_sum = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
      e4[i] = float4(e[4u * i], e[4u * i + 1u], e[4u * i + 2u], e[4u * i + 3u]);
      e_sum += e4[i].x + e4[i].y + e4[i].z + e4[i].w;
    }
    device const float* row = logits + ulong(j * a.rows + a.step) * a.vocab;
    float bs = -INFINITY, bz = -INFINITY;
    uint bi = TF_MK_NONE;
    for (uint v0 = 4u * (tg.x * nsg + sg); v0 < a.vocab; v0 += stride) {
      const uint v = v0 + quad;
      const bool live = v < a.vocab;
      const ulong gidx = ulong(live ? v : v0) * 8ul + sub;
      const uint4 q = w2_q[gidx];
      const half2 sb = w2_s[gidx];
      float s = 0.0f;
      s += dot(e4[0], tf_mk_q4_f4(q.x)) + dot(e4[1], tf_mk_q4_f4(q.x >> 16u));
      s += dot(e4[2], tf_mk_q4_f4(q.y)) + dot(e4[3], tf_mk_q4_f4(q.y >> 16u));
      s += dot(e4[4], tf_mk_q4_f4(q.z)) + dot(e4[5], tf_mk_q4_f4(q.z >> 16u));
      s += dot(e4[6], tf_mk_q4_f4(q.w)) + dot(e4[7], tf_mk_q4_f4(q.w >> 16u));
      s = fma(s, float(sb.x), float(sb.y) * e_sum);
      for (ushort m = 1; m < 8; m <<= 1) s += simd_shuffle_xor(s, m);
      if (sub == 0u && live) {
        const float z = row[v] + s;
        tf_key_beats(bs, bz, bi, k.sampled != 0u ? z / k.t + tf_key_gumbel(tf_key_mix(base ^ ulong(v))) : z, z, v);
      }
    }
    for (ushort off = 16; off > 0; off >>= 1)
      tf_key_beats(bs, bz, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bz, off), simd_shuffle_down(bi, off));
    if (lane == 0u) { ts[sg] = bs; tz[sg] = bz; ti[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    bs = lane < nsg ? ts[lane] : -INFINITY;
    bz = lane < nsg ? tz[lane] : -INFINITY;
    bi = lane < nsg ? ti[lane] : TF_MK_NONE;
    for (ushort off = 16; off > 0; off >>= 1)
      tf_key_beats(bs, bz, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bz, off), simd_shuffle_down(bi, off));
    if (lane == 0u) {
      part_s[j * a.parts + tg.x] = bs;
      part_z[j * a.parts + tg.x] = bz;
      part_id[j * a.parts + tg.x] = bi;
    }
    return;
  }

  TfMarkovAsk ks[4];
  ulong bases[4];
  for (uint q = 0; q < nj; ++q) {
    const uint j = j0 + q;
    ks[q] = asks[j];
    bases[q] = tf_key_base(ks[q].seed, ks[q].pos0 + a.step);
    const uint prev = tf_mk_prev(a, ids, drafts, j);
    if (tid < RANK) te[q][tid] = tf_mk_bf16(w1[ulong(prev) * RANK + tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 8u * nj) {
    const uint q = tid / 8u;
    const uint g = tid % 8u;
    float sm = 0.0f;
    for (uint i = 0; i < 32u; ++i) sm += te[q][g * 32u + i];
    tes[q][g] = sm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float bs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float bz[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  uint bi[4] = {TF_MK_NONE, TF_MK_NONE, TF_MK_NONE, TF_MK_NONE};
  for (uint v0 = 4u * (tg.x * nsg + sg); v0 < a.vocab; v0 += stride) {
    const uint v = v0 + quad;
    const bool live = v < a.vocab;
    const ulong gidx = ulong(live ? v : v0) * 8ul + sub;
    const uint4 qv = w2_q[gidx];
    const half2 sb = w2_s[gidx];
    const float sc = float(sb.x);
    const float bi_s = float(sb.y);
    const float4 h0 = tf_mk_q4_f4(qv.x), h1 = tf_mk_q4_f4(qv.x >> 16u);
    const float4 h2 = tf_mk_q4_f4(qv.y), h3 = tf_mk_q4_f4(qv.y >> 16u);
    const float4 h4 = tf_mk_q4_f4(qv.z), h5 = tf_mk_q4_f4(qv.z >> 16u);
    const float4 h6 = tf_mk_q4_f4(qv.w), h7 = tf_mk_q4_f4(qv.w >> 16u);
    for (uint q = 0; q < nj; ++q) {
      const threadgroup float* ep = te[q] + sub * 32u;
      float s = 0.0f;
      s += dot(float4(ep[0], ep[1], ep[2], ep[3]), h0) + dot(float4(ep[4], ep[5], ep[6], ep[7]), h1);
      s += dot(float4(ep[8], ep[9], ep[10], ep[11]), h2) + dot(float4(ep[12], ep[13], ep[14], ep[15]), h3);
      s += dot(float4(ep[16], ep[17], ep[18], ep[19]), h4) + dot(float4(ep[20], ep[21], ep[22], ep[23]), h5);
      s += dot(float4(ep[24], ep[25], ep[26], ep[27]), h6) + dot(float4(ep[28], ep[29], ep[30], ep[31]), h7);
      s = fma(s, sc, bi_s * tes[q][sub]);
      for (ushort m = 1; m < 8; m <<= 1) s += simd_shuffle_xor(s, m);
      if (sub == 0u && live) {
        const float z = logits[ulong((j0 + q) * a.rows + a.step) * a.vocab + v] + s;
        tf_key_beats(bs[q], bz[q], bi[q],
                     ks[q].sampled != 0u ? z / ks[q].t + tf_key_gumbel(tf_key_mix(bases[q] ^ ulong(v))) : z, z, v);
      }
    }
  }
  for (uint q = 0; q < nj; ++q) {
    float s0 = bs[q], z0 = bz[q];
    uint i0 = bi[q];
    for (ushort off = 16; off > 0; off >>= 1)
      tf_key_beats(s0, z0, i0, simd_shuffle_down(s0, off), simd_shuffle_down(z0, off), simd_shuffle_down(i0, off));
    if (lane == 0u) { ts[sg] = s0; tz[sg] = z0; ti[sg] = i0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      s0 = lane < nsg ? ts[lane] : -INFINITY;
      z0 = lane < nsg ? tz[lane] : -INFINITY;
      i0 = lane < nsg ? ti[lane] : TF_MK_NONE;
      for (ushort off = 16; off > 0; off >>= 1)
        tf_key_beats(s0, z0, i0, simd_shuffle_down(s0, off), simd_shuffle_down(z0, off), simd_shuffle_down(i0, off));
      if (lane == 0u) {
        const uint j = j0 + q;
        part_s[j * a.parts + tg.x] = s0;
        part_z[j * a.parts + tg.x] = z0;
        part_id[j * a.parts + tg.x] = i0;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}


// Fused full-vocab Markov top-4 and log_sum_exp, on step 0 when TF_DSV41_TREE > 0 (nj == 1).
inline void tf_mk_top4_ins(thread float* bs, thread float* bz, thread uint* bi, float ns, float nz, uint nid) {
  if (nid == TF_MK_NONE) return;
  if (ns < bs[3] && bi[3] != TF_MK_NONE) return;
  for (uint k = 0u; k < 4u; ++k) {
    if (bi[k] == nid) return;
    if (ns > bs[k] || (ns == bs[k] && (nz > bz[k] || (nz == bz[k] && nid < bi[k])))) {
      for (uint m = 3u; m > k; --m) { bs[m] = bs[m - 1u]; bz[m] = bz[m - 1u]; bi[m] = bi[m - 1u]; }
      bs[k] = ns; bz[k] = nz; bi[k] = nid;
      return;
    }
  }
}

inline void tf_mk_lse_add(thread float& lm, thread float& ls, float z) {
  if (z > lm) {
    ls = (lm > -1e30f) ? (ls * fast::exp(lm - z) + 1.0f) : 1.0f;
    lm = z;
  } else if (z > lm - 14.0f) {
    ls += fast::exp(z - lm);
  }
}

inline void tf_mk_lse_merge(thread float& lm, thread float& ls, float om, float os) {
  if (os <= 0.0f) return;
  if (om > lm) {
    ls = ((lm > -1e30f) ? ls * fast::exp(lm - om) : 0.0f) + os;
    lm = om;
  } else if (om > lm - 16.0f) {
    ls += os * fast::exp(om - lm);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_markov_z_q4_8_top4(
    constant TfMarkovArgs& a [[buffer(0)]], device const float* logits [[buffer(1)]],
    device const ushort* w1 [[buffer(2)]], device const uint4* w2_q [[buffer(3)]], device const uint* ids [[buffer(4)]],
    device const uint* drafts [[buffer(5)]], device float* sib_ps [[buffer(6)]], device float* sib_pz [[buffer(7)]],
    device uint* sib_pid [[buffer(8)]], device const TfMarkovAsk* asks [[buffer(9)]],
    device const half2* w2_s [[buffer(10)]], device float2* sib_lse [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr uint RANK = 256u;
  threadgroup float ts[32][4];
  threadgroup float tz[32][4];
  threadgroup uint  ti[32][4];
  threadgroup float tlm[32];
  threadgroup float tls[32];

  const uint j = tg.y;
  if (j >= a.asks) return;
  const uint sub = lane % 8u, quad = lane / 8u;
  const uint stride = 4u * a.parts * nsg;

  const TfMarkovAsk k = asks[j];
  const ulong base = tf_key_base(k.seed, k.pos0 + a.step);
  const uint prev = tf_mk_prev(a, ids, drafts, j);
  float e[32];
  tf_mk_vals<32>(w1, prev, RANK, sub * 32u, e);
  float4 e4[8];
  float e_sum = 0.0f;
  for (uint i = 0; i < 8u; ++i) {
    e4[i] = float4(e[4u * i], e[4u * i + 1u], e[4u * i + 2u], e[4u * i + 3u]);
    e_sum += e4[i].x + e4[i].y + e4[i].z + e4[i].w;
  }
  device const float* row = logits + ulong(j * a.rows + a.step) * a.vocab;
  float bs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float bz[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  uint  bi[4] = {TF_MK_NONE, TF_MK_NONE, TF_MK_NONE, TF_MK_NONE};
  float lm = -INFINITY, ls = 0.0f;

  for (uint v0 = 4u * (tg.x * nsg + sg); v0 < a.vocab; v0 += stride) {
    const uint v = v0 + quad;
    const bool live = v < a.vocab;
    const ulong gidx = ulong(live ? v : v0) * 8ul + sub;
    const uint4 q = w2_q[gidx];
    const half2 sb = w2_s[gidx];
    float s = 0.0f;
    s += dot(e4[0], tf_mk_q4_f4(q.x)) + dot(e4[1], tf_mk_q4_f4(q.x >> 16u));
    s += dot(e4[2], tf_mk_q4_f4(q.y)) + dot(e4[3], tf_mk_q4_f4(q.y >> 16u));
    s += dot(e4[4], tf_mk_q4_f4(q.z)) + dot(e4[5], tf_mk_q4_f4(q.z >> 16u));
    s += dot(e4[6], tf_mk_q4_f4(q.w)) + dot(e4[7], tf_mk_q4_f4(q.w >> 16u));
    s = fma(s, float(sb.x), float(sb.y) * e_sum);
    for (ushort m = 1; m < 8; m <<= 1) s += simd_shuffle_xor(s, m);
    if (sub == 0u && live) {
      const float z = row[v] + s;
      const float zt = k.sampled != 0u ? (z / k.t) : z;
      const float sc = k.sampled != 0u ? (zt + tf_key_gumbel(tf_key_mix(base ^ ulong(v)))) : z;
      tf_mk_top4_ins(bs, bz, bi, sc, z, v);
      tf_mk_lse_add(lm, ls, zt);
    }
  }
  // Parallel 2-step SIMD merge across the 4 quads in each SG (lanes 0, 8, 16, 24)
  for (ushort off = 16u; off >= 8u; off >>= 1u) {
    for (uint c = 0u; c < 4u; ++c) {
      const float os = simd_shuffle_down(bs[c], off);
      const float oz = simd_shuffle_down(bz[c], off);
      const uint  oi = simd_shuffle_down(bi[c], off);
      tf_mk_top4_ins(bs, bz, bi, os, oz, oi);
    }
    const float om = simd_shuffle_down(lm, off);
    const float ol = simd_shuffle_down(ls, off);
    tf_mk_lse_merge(lm, ls, om, ol);
  }
  if (lane == 0u) {
    for (uint c = 0u; c < 4u; ++c) { ts[sg][c] = bs[c]; tz[sg][c] = bz[c]; ti[sg][c] = bi[c]; }
    tlm[sg] = lm;
    tls[sg] = ls;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  for (uint c = 0u; c < 4u; ++c) {
    bs[c] = lane < nsg ? ts[lane][c] : -INFINITY;
    bz[c] = lane < nsg ? tz[lane][c] : -INFINITY;
    bi[c] = lane < nsg ? ti[lane][c] : TF_MK_NONE;
  }
  lm = lane < nsg ? tlm[lane] : -INFINITY;
  ls = lane < nsg ? tls[lane] : 0.0f;
  for (ushort off = 4u; off > 0u; off >>= 1u) {
    for (uint c = 0u; c < 4u; ++c) {
      const float os = simd_shuffle_down(bs[c], off);
      const float oz = simd_shuffle_down(bz[c], off);
      const uint  oi = simd_shuffle_down(bi[c], off);
      tf_mk_top4_ins(bs, bz, bi, os, oz, oi);
    }
    const float om = simd_shuffle_down(lm, off);
    const float ol = simd_shuffle_down(ls, off);
    tf_mk_lse_merge(lm, ls, om, ol);
  }
  if (lane != 0u) return;
  const uint pbase = (j * a.parts + tg.x) * 4u;
  for (uint c = 0u; c < 4u; ++c) {
    sib_ps[pbase + c] = bs[c];
    sib_pz[pbase + c] = bz[c];
    sib_pid[pbase + c] = bi[c];
  }
  sib_lse[j * a.parts + tg.x] = float2(lm, ls);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_markov_pick_top4_8(
    constant TfMarkovArgs& a [[buffer(0)]], device const float* sib_ps [[buffer(1)]],
    device const float* sib_pz [[buffer(2)]], device const uint* sib_pid [[buffer(3)]],
    device const ushort* w1 [[buffer(4)]], device const float* cw [[buffer(5)]],
    device const float* hid [[buffer(6)]], device const uint* ids [[buffer(7)]],
    device uint* drafts [[buffer(8)]], device float* conf [[buffer(9)]],
    device const float2* sib_lse [[buffer(10)]], device uint* sib_id_out [[buffer(11)]],
    device float* sib_p_out [[buffer(12)]], device const TfMarkovAsk* asks [[buffer(13)]],
    uint j [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ts[32][4];
  threadgroup float tz[32][4];
  threadgroup uint  ti[32][4];
  threadgroup float tlm[32];
  threadgroup float tls[32];

  float bs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float bz[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  uint  bi[4] = {TF_MK_NONE, TF_MK_NONE, TF_MK_NONE, TF_MK_NONE};
  float lm = -INFINITY, ls = 0.0f;
  for (uint p = lane; p < a.parts; p += 32u) {
    const uint pb = (j * a.parts + p) * 4u;
    for (uint c = 0u; c < 4u; ++c) tf_mk_top4_ins(bs, bz, bi, sib_ps[pb + c], sib_pz[pb + c], sib_pid[pb + c]);
    const float2 lp = sib_lse[j * a.parts + p];
    tf_mk_lse_merge(lm, ls, lp.x, lp.y);
  }
  // Parallel 5-step SIMD tree merge across all 32 lanes.
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    for (uint c = 0u; c < 4u; ++c) {
      const float os = simd_shuffle_down(bs[c], off);
      const float oz = simd_shuffle_down(bz[c], off);
      const uint  oi = simd_shuffle_down(bi[c], off);
      tf_mk_top4_ins(bs, bz, bi, os, oz, oi);
    }
    const float om = simd_shuffle_down(lm, off);
    const float ol = simd_shuffle_down(ls, off);
    tf_mk_lse_merge(lm, ls, om, ol);
  }

  const uint prev = tf_mk_prev(a, ids, drafts, j);
  float e[8];
  tf_mk_row<8>(w1, prev, lane, e);
  float cs = 0.0f;
  for (uint i = 0u; i < 8u; ++i) cs = fma(e[i], cw[a.dim + 8u * lane + i], cs);
  cs = simd_sum(cs);

  if (lane == 0u) {
    const float glse = lm + log(max(ls, 1e-30f));
    const TfMarkovAsk k = asks[j];
    drafts[j * a.rows + a.step] = bi[0] == TF_MK_NONE ? prev : bi[0];
    conf[j * a.rows + a.step] = 1.0f / (1.0f + precise::exp(-(hid[j * a.rows + a.step] + cs)));
    for (uint c = 0u; c < 4u; ++c) {
      sib_id_out[j * 4u + c] = bi[c];
      const float zt = k.sampled != 0u ? (bz[c] / k.t) : bz[c];
      sib_p_out[j * 4u + c] = (bi[c] == TF_MK_NONE) ? 0.0f : exp(zt - glse);
    }
  }
}
