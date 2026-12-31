// Semi-AR drafter attention kernels: the block and context K/V, the split attention with its merge, and the top-16.

struct SemiARRopeArgs { float eps; float log_theta; };
struct SemiARCtxArgs { float eps; float log_theta; uint first; uint layer; };
struct SemiARAttnArgs { uint anchor; uint from; uint layer; uint rows; uint committed; uint save; float scale; uint pad; };
struct SemiARTopArgs { uint cols; };
struct SemiARMergeArgs { uint chunks; uint hot; };
static_assert(sizeof(SemiARRopeArgs) == 8 && sizeof(SemiARCtxArgs) == 16 && sizeof(SemiARAttnArgs) == 32, "argument sizes");
static_assert(sizeof(SemiARTopArgs) == 4 && sizeof(SemiARMergeArgs) == 8, "argument sizes");

// One layer's keys and values in a stream's BF16 context window, [layers][2][window][kv width].
inline device bfloat* sa_window_keys(device bfloat* window, uint layer) {
  return window + ulong(layer) * 2ul * ulong(SA_WINDOW) * ulong(SA_KVW);
}

inline device bfloat* sa_window_values(device bfloat* window, uint layer) {
  return sa_window_keys(window, layer) + ulong(SA_WINDOW) * ulong(SA_KVW);
}

inline device const bfloat* sa_window_keys_ro(device const bfloat* window, uint layer) {
  return window + ulong(layer) * 2ul * ulong(SA_WINDOW) * ulong(SA_KVW);
}

inline device const bfloat* sa_window_values_ro(device const bfloat* window, uint layer) {
  return sa_window_keys_ro(window, layer) + ulong(SA_WINDOW) * ulong(SA_KVW);
}

// One layer's committed block in a stream's carry, [layers][2][committed rows][kv width].
inline device bfloat* sa_carry_keys(device bfloat* carry, uint layer) {
  return carry + ulong(layer) * 2ul * ulong(SA_CARRY) * ulong(SA_KVW);
}

inline device bfloat* sa_carry_values(device bfloat* carry, uint layer) {
  return sa_carry_keys(carry, layer) + ulong(SA_CARRY) * ulong(SA_KVW);
}

// One head's RMS norm, each product rounded as the reference rounds it, then the rotate-half RoPE at `pos`.
inline void sa_norm_rope(const device bfloat* x, const device bfloat* w, float eps, uint pos, float log2_theta,
    device bfloat* out, threadgroup float* red, uint d) {
  const float a = float(x[d]);
  const float b = float(x[d + 64u]);
  float s = fma(a, a, b * b);
  s = sa_simd_sum(s);
  if ((d & 31u) == 0u) red[d >> 5u] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rinv = precise::rsqrt((red[0] + red[1]) / float(SA_HD) + eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float na = float(bfloat(float(w[d]) * float(bfloat(a * rinv))));
  const float nb = float(bfloat(float(w[d + 64u]) * float(bfloat(b * rinv))));
  const float inv = precise::exp2(-(float(2u * d) / float(SA_HD)) * log2_theta);
  const float ang = float(pos) * inv;
  const float c = precise::cos(ang);
  const float sn = precise::sin(ang);
  out[d] = bfloat(na * c - nb * sn);
  out[d + 64u] = bfloat(nb * c + na * sn);
}

// Each pass row's queries and keys, normalized and rotated at the row's position; the values are copied.
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_ink2_semiar_block_qkv(
    const device bfloat* q_raw [[buffer(0)]], const device bfloat* k_raw [[buffer(1)]],
    const device bfloat* v_raw [[buffer(2)]], const device bfloat* qn [[buffer(3)]], const device bfloat* kn [[buffer(4)]],
    const device int* pos [[buffer(5)]], device bfloat* q [[buffer(6)]], device bfloat* kb [[buffer(7)]],
    device bfloat* vb [[buffer(8)]], constant SemiARRopeArgs& a [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]) {
  threadgroup float red[2];
  const uint r = tg.x;
  const uint unit = tg.y;
  const uint p = uint(pos[r]);
  if (unit < SA_QH) {
    const ulong off = ulong(r) * ulong(SA_QH * SA_HD) + ulong(unit) * ulong(SA_HD);
    sa_norm_rope(q_raw + off, qn, a.eps, p, a.log_theta, q + off, red, d);
  } else {
    const uint kh = unit - SA_QH;
    const ulong off = ulong(r) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD);
    sa_norm_rope(k_raw + off, kn, a.eps, p, a.log_theta, kb + off, red, d);
    vb[off + d] = v_raw[off + d];
    vb[off + d + 64u] = v_raw[off + d + 64u];
  }
}

// An ingest chunk's keys, normalized and rotated at each row's position, and values, stored into the window.
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_ink2_semiar_ctx_kv(
    const device bfloat* k_raw [[buffer(0)]], const device bfloat* v_raw [[buffer(1)]], const device bfloat* kn [[buffer(2)]],
    device bfloat* window [[buffer(3)]], constant SemiARCtxArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]) {
  threadgroup float red[2];
  const uint r = tg.x;
  const uint kh = tg.y;
  const uint p = a.first + r;
  const uint slot = p % SA_WINDOW;
  const ulong src = ulong(r) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD);
  const ulong dst = ulong(slot) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD);
  sa_norm_rope(k_raw + src, kn, a.eps, p, a.log_theta, sa_window_keys(window, a.layer) + dst, red, d);
  device bfloat* vo = sa_window_values(window, a.layer) + dst;
  vo[d] = v_raw[src + d];
  vo[d + 64u] = v_raw[src + 64u + d];
}

// The first pass's attention: the context window and the block's eight rows, each query row split sixteen ways.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_attn_part(
    const device bfloat* q [[buffer(0)]], const device bfloat* kb [[buffer(1)]], const device bfloat* vb [[buffer(2)]],
    const device bfloat* window [[buffer(3)]], device float* pm [[buffer(4)]], device float* pl [[buffer(5)]],
    device float* pacc [[buffer(6)]], constant SemiARAttnArgs& a [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint TK = 16u;
  constexpr uint PAD = SA_HD + 8u;
  alignas(16) threadgroup bfloat sm_k[TK][PAD];
  alignas(16) threadgroup bfloat sm_v[TK][PAD];
  const uint kh = tg.y;
  const uint c = tg.z;
  const uint j = tid >> 5u;
  const uint lane = tid & 31u;
  const uint start = a.anchor;
  const uint from = a.from;
  const uint block = a.rows;
  const uint lo0 = max(from, (start >= SA_WINDOW - 1u) ? (start - (SA_WINDOW - 1u)) : 0u);
  const uint p_j = start + j;
  const uint lo_j = max(from, (p_j >= SA_WINDOW - 1u) ? (p_j - (SA_WINDOW - 1u)) : 0u);
  const uint n_ctx = (start > lo0) ? (start - lo0) : 0u;
  const uint T = n_ctx + block;
  const uint L = (T + SA_ATTN_CH - 1u) / SA_ATTN_CH;
  const uint n0 = c * L;
  const uint n1 = min(n0 + L, T);

  float4 qv[4];
  float m[4], l[4];
  float4 acc[4];
  #pragma unroll
  for (uint h = 0u; h < 4u; ++h) {
    const ulong qoff = ulong(j) * ulong(SA_QH * SA_HD) + ulong(kh * 4u + h) * ulong(SA_HD) + lane * 4u;
    qv[h] = float4(*reinterpret_cast<const device bfloat4*>(q + qoff)) * a.scale;
    m[h] = -INFINITY;
    l[h] = 0.0f;
    acc[h] = float4(0.0f);
  }

  const device bfloat* K = sa_window_keys_ro(window, a.layer);
  const device bfloat* V = sa_window_values_ro(window, a.layer);
  const uint load_row = tid >> 4u;
  const uint load_col = (tid & 15u) * 8u;
  for (uint base = n0; base < n1; base += TK) {
    const uint n = base + load_row;
    if (n < n1) {
      const device bfloat* kr;
      const device bfloat* vr;
      if (n < n_ctx) {
        const uint slot = (lo0 + n) % SA_WINDOW;
        kr = K + ulong(slot) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD) + load_col;
        vr = V + ulong(slot) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD) + load_col;
      } else {
        const uint rb = n - n_ctx;
        kr = kb + ulong(rb) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD) + load_col;
        vr = vb + ulong(rb) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD) + load_col;
      }
      *reinterpret_cast<threadgroup uint4*>(&sm_k[load_row][load_col]) = *reinterpret_cast<const device uint4*>(kr);
      *reinterpret_cast<threadgroup uint4*>(&sm_v[load_row][load_col]) = *reinterpret_cast<const device uint4*>(vr);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lim = min(n1 - base, TK);
    for (uint tk = 0u; tk < lim; ++tk) {
      const uint nn = base + tk;
      if (nn < n_ctx && (lo0 + nn) < lo_j) continue;
      const float4 kv = float4(*reinterpret_cast<threadgroup const bfloat4*>(&sm_k[tk][lane * 4u]));
      const float4 vv = float4(*reinterpret_cast<threadgroup const bfloat4*>(&sm_v[tk][lane * 4u]));
      #pragma unroll
      for (uint h = 0u; h < 4u; ++h) {
        const float d = sa_simd_sum(dot(qv[h], kv));
        const float mn = max(m[h], d);
        const float corr = precise::exp(m[h] - mn);
        const float pe = precise::exp(d - mn);
        l[h] = fma(l[h], corr, pe);
        acc[h] = acc[h] * corr + pe * vv;
        m[h] = mn;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint h = 0u; h < 4u; ++h) {
    const ulong at = (ulong(j) * ulong(SA_QH) + ulong(kh * 4u + h)) * ulong(SA_ATTN_CH) + c;
    *reinterpret_cast<device float4*>(pacc + at * ulong(SA_HD) + lane * 4u) = acc[h];
    if (lane == 0u) {
      pm[at] = m[h];
      pl[at] = l[h];
    }
  }
}

// A later pass's block-causal attention: the window, the committed block, then the block drafted so far and its masks.
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_ink2_semiar_attn_block(
    const device bfloat* q [[buffer(0)]], const device bfloat* kb [[buffer(1)]], const device bfloat* vb [[buffer(2)]],
    const device bfloat* window [[buffer(3)]], device bfloat* carry [[buffer(4)]], device float* pm [[buffer(5)]],
    device float* pl [[buffer(6)]], device float* pacc [[buffer(7)]], constant SemiARAttnArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint TK = 16u;
  constexpr uint PAD = SA_HD + 8u;
  alignas(16) threadgroup bfloat sm_k[TK][PAD];
  alignas(16) threadgroup bfloat sm_v[TK][PAD];
  const uint kh = tg.y;
  const uint c = tg.z;
  const uint j = tid >> 5u;
  const uint lane = tid & 31u;
  device bfloat* sK = sa_carry_keys(carry, a.layer);
  device bfloat* sV = sa_carry_values(carry, a.layer);

  if (c == 0u && a.save != 0u && j < 8u) {
    const ulong src = ulong(j) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD) + lane * 4u;
    const ulong dst = ulong(a.committed + j) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD) + lane * 4u;
    *reinterpret_cast<device uint2*>(sK + dst) = *reinterpret_cast<const device uint2*>(kb + src);
    *reinterpret_cast<device uint2*>(sV + dst) = *reinterpret_cast<const device uint2*>(vb + src);
  }

  const uint start = a.anchor;
  const uint from = a.from;
  const uint p0 = start + a.committed;
  const uint p_j = p0 + j;
  const uint lo0 = max(from, (p0 >= SA_WINDOW - 1u) ? (p0 - (SA_WINDOW - 1u)) : 0u);
  const uint lo_j = max(from, (p_j >= SA_WINDOW - 1u) ? (p_j - (SA_WINDOW - 1u)) : 0u);
  const uint n_ctx = (start > lo0) ? (start - lo0) : 0u;
  const uint T = n_ctx + a.committed + 16u;
  const uint L = (T + SA_ATTN_CH - 1u) / SA_ATTN_CH;
  const uint n0 = c * L;
  const uint n1 = min(n0 + L, T);

  float4 qv[4];
  float m[4], l[4];
  float4 acc[4];
  #pragma unroll
  for (uint h = 0u; h < 4u; ++h) {
    const ulong qoff = ulong(j) * ulong(SA_QH * SA_HD) + ulong(kh * 4u + h) * ulong(SA_HD) + lane * 4u;
    qv[h] = float4(*reinterpret_cast<const device bfloat4*>(q + qoff)) * a.scale;
    m[h] = -INFINITY;
    l[h] = 0.0f;
    acc[h] = float4(0.0f);
  }

  const device bfloat* K = sa_window_keys_ro(window, a.layer);
  const device bfloat* V = sa_window_values_ro(window, a.layer);
  const uint load_row = tid >> 4u;
  const uint load_col = (tid & 15u) * 8u;
  for (uint base = n0; base < n1; base += TK) {
    if (tid < 256u) {
      const uint n = base + load_row;
      if (n < n1) {
        const device bfloat* kr;
        const device bfloat* vr;
        if (n < n_ctx) {
          const uint slot = (lo0 + n) % SA_WINDOW;
          kr = K + ulong(slot) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD) + load_col;
          vr = V + ulong(slot) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD) + load_col;
        } else if (n < n_ctx + a.committed) {
          const uint pc_idx = n - n_ctx;
          kr = sK + ulong(pc_idx) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD) + load_col;
          vr = sV + ulong(pc_idx) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD) + load_col;
        } else {
          const uint rb = n - n_ctx - a.committed;
          kr = kb + ulong(rb) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD) + load_col;
          vr = vb + ulong(rb) * ulong(SA_KVW) + ulong(kh) * ulong(SA_HD) + load_col;
        }
        *reinterpret_cast<threadgroup uint4*>(&sm_k[load_row][load_col]) = *reinterpret_cast<const device uint4*>(kr);
        *reinterpret_cast<threadgroup uint4*>(&sm_v[load_row][load_col]) = *reinterpret_cast<const device uint4*>(vr);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lim = min(n1 - base, TK);
    for (uint tk = 0u; tk < lim; ++tk) {
      const uint nn = base + tk;
      if (nn < n_ctx && (lo0 + nn) < lo_j) continue;
      if (nn >= n_ctx && nn < n_ctx + a.committed && (p_j - (start + (nn - n_ctx))) >= SA_WINDOW) continue;
      if (j < 8u && nn >= n_ctx + a.committed + 8u) continue;
      const float4 kv = float4(*reinterpret_cast<threadgroup const bfloat4*>(&sm_k[tk][lane * 4u]));
      const float4 vv = float4(*reinterpret_cast<threadgroup const bfloat4*>(&sm_v[tk][lane * 4u]));
      #pragma unroll
      for (uint h = 0u; h < 4u; ++h) {
        const float d = sa_simd_sum(dot(qv[h], kv));
        const float mn = max(m[h], d);
        const float corr = precise::exp(m[h] - mn);
        const float pe = precise::exp(d - mn);
        l[h] = fma(l[h], corr, pe);
        acc[h] = acc[h] * corr + pe * vv;
        m[h] = mn;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint h = 0u; h < 4u; ++h) {
    const ulong at = (ulong(j) * ulong(SA_QH) + ulong(kh * 4u + h)) * ulong(SA_ATTN_CH) + c;
    *reinterpret_cast<device float4*>(pacc + at * ulong(SA_HD) + lane * 4u) = acc[h];
    if (lane == 0u) {
      pm[at] = m[h];
      pl[at] = l[h];
    }
  }
}

// The sixteen context splits of a query merged into its BF16 attention row.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_semiar_attn_merge(
    const device float* pm [[buffer(0)]], const device float* pl [[buffer(1)]], const device float* pacc [[buffer(2)]],
    device bfloat* out [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  const uint r = tg.x;
  const uint h = tg.y;
  const ulong base = (ulong(r) * ulong(SA_QH) + ulong(h)) * ulong(SA_ATTN_CH);
  float m = -INFINITY;
  for (uint c = 0; c < SA_ATTN_CH; ++c) m = max(m, pm[base + c]);
  float l = 0.0f;
  float a = 0.0f;
  for (uint c = 0; c < SA_ATTN_CH; ++c) {
    const float w = (pm[base + c] == -INFINITY) ? 0.0f : precise::exp(pm[base + c] - m);
    l = fma(pl[base + c], w, l);
    a = fma(pacc[(base + c) * ulong(SA_HD) + d], w, a);
  }
  out[ulong(r) * ulong(SA_QH * SA_HD) + ulong(h) * ulong(SA_HD) + d] = bfloat(a / l);
}

// The best of `n` entries in a 256-thread group, taken out of the table so the next call takes the next one.
inline void sa_take_best(
    threadgroup float* sv, threadgroup int* si, uint n, threadgroup float* rv, threadgroup int* ri,
    thread float& outv, thread int& outi, uint tid) {
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  int bs = -1;
  for (uint j = tid; j < n; j += 256u) {
    if (si[j] != 0x7fffffff && isfinite(sv[j]) && sa_better(sv[j], si[j], bv, bi)) {
      bv = sv[j];
      bi = si[j];
      bs = int(j);
    }
  }
  for (ushort o = 16u; o > 0u; o >>= 1u) {
    const float ov = simd_shuffle_xor(bv, o);
    const int oi = simd_shuffle_xor(bi, o);
    const int os = simd_shuffle_xor(bs, o);
    if (sa_better(ov, oi, bv, bi)) {
      bv = ov;
      bi = oi;
      bs = os;
    }
  }
  const uint w = tid >> 5u;
  if ((tid & 31u) == 0u) {
    rv[w] = bv;
    ri[w] = bi;
    ri[8u + w] = bs;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint best = 0u;
    for (uint k = 1u; k < 8u; ++k) {
      if (sa_better(rv[k], ri[k], rv[best], ri[best])) best = k;
    }
    outv = rv[best];
    outi = ri[best];
    if (ri[8u + best] >= 0) si[ri[8u + best]] = 0x7fffffff;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The sixteen largest scores of each 2,048-column chunk of a drafted row's head scores, in descending order.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_top16_part(
    const device bfloat* logits [[buffer(0)]], device float* pv [[buffer(1)]], device int* pi [[buffer(2)]],
    constant SemiARTopArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sv[SA_TOP16_CHUNK];
  threadgroup int si[SA_TOP16_CHUNK];
  threadgroup float rv[8];
  threadgroup int ri[16];
  const uint r = tg.x;
  const uint c0 = tg.y * SA_TOP16_CHUNK;
  const uint n = min(SA_TOP16_CHUNK, a.cols - c0);
  for (uint j = tid; j < n; j += 256u) {
    sv[j] = float(logits[ulong(r) * ulong(a.cols) + c0 + j]);
    si[j] = int(c0 + j);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong base = (ulong(r) * ulong(ntg.y) + ulong(tg.y)) * ulong(SA_TOP);
  for (uint t = 0u; t < SA_TOP; ++t) {
    float ov = -INFINITY;
    int oi = 0;
    sa_take_best(sv, si, n, rv, ri, ov, oi, tid);
    if (tid == 0u) {
      pv[base + t] = ov;
      pi[base + t] = oi;
    }
  }
}

// A drafted row's sixteen largest scores over every chunk: their token ids, then the raw scores themselves.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_top16_merge(
    const device float* pv [[buffer(0)]], const device int* pi [[buffer(1)]], const device uint* hot_ids [[buffer(2)]],
    device int* out [[buffer(3)]], constant SemiARMergeArgs& a [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sv[SA_TOP16_MAX_CHUNKS * SA_TOP];
  threadgroup int si[SA_TOP16_MAX_CHUNKS * SA_TOP];
  threadgroup float rv[8];
  threadgroup int ri[16];
  threadgroup float ov_arr[SA_TOP];
  threadgroup int oi_arr[SA_TOP];
  const uint n = a.chunks * SA_TOP;
  for (uint j = tid; j < n; j += 256u) {
    sv[j] = pv[ulong(r) * ulong(n) + j];
    si[j] = pi[ulong(r) * ulong(n) + j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint t = 0u; t < SA_TOP; ++t) {
    float ov = -INFINITY;
    int oi = 0;
    sa_take_best(sv, si, n, rv, ri, ov, oi, tid);
    if (tid == 0u) {
      ov_arr[t] = ov;
      oi_arr[t] = oi;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < SA_TOP) {
    const int idx = oi_arr[tid];
    // A short row fails as a unit, before any lookup into the compact head.
    const bool valid = oi_arr[SA_TOP - 1] != 0x7fffffff;
    const int mapped = !valid ? -1 : (a.hot != 0u ? int(hot_ids[idx]) : idx);
    out[ulong(r) * 2ul * ulong(SA_TOP) + tid] = mapped;
    out[ulong(r) * 2ul * ulong(SA_TOP) + SA_TOP + tid] = as_type<int>(ov_arr[tid]);
  }
}
