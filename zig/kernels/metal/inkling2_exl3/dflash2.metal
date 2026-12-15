// incoai's DFlash2 drafter for Inkling 2 Mini at SGLang's rounding points (models/dflash.py).
#include <metal_stdlib>
using namespace metal;

#define TF_UNROLL_4 _Pragma("clang loop unroll(full)")

struct df_norm_args { uint rows, width; float eps; uint add; };

// The target's normed embedding rows as the block's f32 residual.
[[kernel, max_total_threads_per_threadgroup(256)]] void df_embed(const device uint* ids [[buffer(0)]], const device bfloat* E [[buffer(1)]],
    const device bfloat* W [[buffer(2)]], constant df_norm_args& a [[buffer(3)]], device float* R [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    uint n [[threads_per_threadgroup]]) {
  const device bfloat* x = E + (size_t)ids[row] * a.width;
  float sum = 0.0f;
  for (uint i = t; i < a.width; i += n) sum = fma(float(x[i]), float(x[i]), sum);
  sum = simd_sum(sum);
  threadgroup float part[32];
  if (t % 32 == 0) part[t / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < n / 32; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
  for (uint i = t; i < a.width; i += n)
    R[(size_t)row * a.width + i] = float(bfloat(float(W[i]) * (float(x[i]) * inv)));
}

// Qwen3's RMSNorm: bf16(w * bf16(x * rsqrt(mean(x^2) + eps))). With a.add the residual first takes bf16(R + X).
inline void df_norm_row(device float* x, const device bfloat* w, uint width, float eps, device bfloat* out,
    uint t, uint n, threadgroup float* part) {
  float sum = 0.0f;
  for (uint i = t; i < width; i += n) sum = fma(x[i], x[i], sum);
  sum = simd_sum(sum);
  if (t % 32 == 0) part[t / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < n / 32; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(width) + eps);
  for (uint i = t; i < width; i += n) out[i] = bfloat(float(w[i]) * float(bfloat(x[i] * inv)));
}

[[kernel, max_total_threads_per_threadgroup(256)]] void df_norm(device float* R [[buffer(0)]], const device bfloat* X [[buffer(1)]],
    const device bfloat* w [[buffer(2)]], constant df_norm_args& a [[buffer(3)]], device bfloat* out [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    uint n [[threads_per_threadgroup]]) {
  threadgroup float part[32];
  device float* x = R + (size_t)row * a.width;
  if (a.add)
    for (uint i = t; i < a.width; i += n) x[i] = float(bfloat(x[i] + float(X[(size_t)row * a.width + i])));
  threadgroup_barrier(mem_flags::mem_device);
  df_norm_row(x, w, a.width, a.eps, out + (size_t)row * a.width, t, n, part);
}

// The same norm of bf16 rows (fc's output into the context's hidden_norm).
[[kernel, max_total_threads_per_threadgroup(256)]] void df_norm16(const device bfloat* X [[buffer(0)]], const device bfloat* w [[buffer(1)]],
    constant df_norm_args& a [[buffer(2)]], device bfloat* out [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]]) {
  threadgroup float part[32];
  const device bfloat* x = X + (size_t)row * a.width;
  float sum = 0.0f;
  for (uint i = t; i < a.width; i += n) sum = fma(float(x[i]), float(x[i]), sum);
  sum = simd_sum(sum);
  if (t % 32 == 0) part[t / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < n / 32; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
  for (uint i = t; i < a.width; i += n) out[(size_t)row * a.width + i] = bfloat(float(w[i]) * float(bfloat(float(x[i]) * inv)));
}

struct df_prep_args { uint rows, heads, kv_heads, pos0, stride, q_off, k_off, v_off, ring; float eps, theta; };

// Qwen3's per-head norm and rotate-half rope: q heads to Q, k (and v) into the ring at position mod ring.
[[kernel, max_total_threads_per_threadgroup(32)]] void df_prep(const device bfloat* X [[buffer(0)]], const device bfloat* qw [[buffer(1)]],
    const device bfloat* kw [[buffer(2)]], constant df_prep_args& a [[buffer(3)]], device bfloat* Q [[buffer(4)]],
    device bfloat* K [[buffer(5)]], device bfloat* V [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], const device float* phase_words [[buffer(29)]], constant uint& phase_exact [[buffer(30)]]) {
  const uint unit = tg.x, row = tg.y;
  if (unit >= a.heads + a.kv_heads || row >= a.rows) return;
  const bool is_q = unit < a.heads;
  const uint head = is_q ? unit : unit - a.heads;
  const device bfloat* src = X + (size_t)row * a.stride + (is_q ? a.q_off : a.k_off) + (size_t)head * 128;
  const device bfloat* w = is_q ? qw : kw;
  const uint p = a.pos0 + row;
  const size_t slot = p % a.ring;
  device bfloat* y = is_q ? Q + ((size_t)row * a.heads + head) * 128 : K + (slot * a.kv_heads + head) * 128;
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
    const size_t pa = (size_t)p * 128 + 2 * i;
    const float c = float(bfloat(phase_exact ? phase_words[pa] : precise::cos(angle)));
    const float s = float(bfloat(phase_exact ? phase_words[pa + 1] : precise::sin(angle)));
    const float rot = d < 64 ? -nrm[d + 64] : nrm[d - 64];
    y[d] = bfloat(float(bfloat(nrm[d] * c)) + float(bfloat(rot * s)));
  }
  if (is_q) return;
  const device bfloat* vs = X + (size_t)row * a.stride + a.v_off + (size_t)head * 128;
  device bfloat* vd = V + (slot * a.kv_heads + head) * 128;
  for (uint j = 0; j < 4; ++j) vd[lane + 32 * j] = vs[lane + 32 * j];
}

struct df_dvec_args { uint rows, pos0, heads, groups, blocks, first, hi, window, ring; float scale; uint from; };

// The block's attention partials over 128-key ring blocks.
[[kernel, max_total_threads_per_threadgroup(128)]] void df_draft_vec(const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]], constant df_dvec_args& a [[buffer(3)]], device float* PM [[buffer(4)]],
    device float* PL [[buffer(5)]], device float* PO [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint kv = tg.x, row = tg.y, z = tg.z;
  const uint G = a.heads / a.groups, head = kv * G + g;
  const size_t slot = ((size_t)head * a.rows + row) * a.blocks + z;
  const uint p = a.pos0 + row;
  const uint lo = max(p + 1 > a.window ? p + 1 - a.window : 0, a.from);
  const uint block = a.first + z;
  const uint from = max(lo, block * 128), to = min(a.hi, block * 128 + 128);
  if (from >= to) {
    if (lane == 0) { PM[slot] = -INFINITY; PL[slot] = 0.0f; }
    return;
  }
  const size_t ld = (size_t)a.groups * 128;
  const float4 qv = a.scale * float4(*(const device bfloat4*)(Q + ((size_t)row * a.heads + head) * 128 + 4 * lane));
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

struct df_mvec_args { uint rows, pos, heads, groups, topk; float scale; uint sel, all; };

// The partials' merge in block order: a simdgroup a (head, row), the row's max first, then its mass and outputs.
[[kernel, max_total_threads_per_threadgroup(32)]] void df_merge_vec(const device float* PM [[buffer(0)]], const device float* PL [[buffer(1)]],
    const device float* PO [[buffer(2)]], constant df_mvec_args& a [[buffer(3)]], device bfloat* O [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y;
  const size_t at = (size_t)head * a.rows + row;
  const device float* ms = PM + at * a.topk;
  const device float* ls = PL + at * a.topk;
  float top = -INFINITY;
  for (uint b = lane; b < a.topk; b += 32) top = max(top, ms[b]);
  top = simd_max(top);
  float total = 0.0f;
  float4 acc = 0.0f;
  for (uint b = 0; b < a.topk; ++b) {
    if (ls[b] <= 0.0f) continue;
    const float f = fast::exp(ms[b] - top);
    total += ls[b] * f;
    acc += f * *(const device float4*)(PO + (at * a.topk + b) * 128 + 4 * lane);
  }
  acc /= total;
  *(device bfloat4*)(O + (row * a.heads + head) * 128 + 4 * lane) = bfloat4(acc);
}

struct df_conv_args { uint rows, width, block, groups, side; };

// The grouped two-tap block convolution: Y = bf16(bf16(c_0 x[r]) + bf16(c_1 x[r - 1])), c_t = base + delta by group.
[[kernel, max_total_threads_per_threadgroup(256)]] void df_conv(const device bfloat* X [[buffer(0)]], const device bfloat* D [[buffer(1)]],
    const device bfloat* base [[buffer(2)]], constant df_conv_args& a [[buffer(3)]], device bfloat* Y [[buffer(4)]],
    uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const uint ch = p.x, r = p.y, g = ch / (a.width / a.groups);
  const device bfloat* d = D + (size_t)r * 4 * a.groups + a.side * 2 * a.groups;
  const float c0 = float(bfloat(float(base[(a.side * 2) * a.width + ch]) + float(d[g])));
  const float c1 = float(bfloat(float(base[(a.side * 2 + 1) * a.width + ch]) + float(d[a.groups + g])));
  float y = float(bfloat(c0 * float(X[(size_t)r * a.width + ch])));
  if (r % a.block >= 1) y = float(bfloat(y + float(bfloat(c1 * float(X[(size_t)(r - 1) * a.width + ch])))));
  Y[(size_t)r * a.width + ch] = bfloat(y);
}

struct df_act_args { uint rows, width; };

// Qwen3's MLP activation on a stacked gate|up row: bf16(bf16(silu(g)) * u).
[[kernel, max_total_threads_per_threadgroup(256)]] void df_silu(const device bfloat* GU [[buffer(0)]], constant df_act_args& a [[buffer(1)]],
    device bfloat* A [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const size_t at = (size_t)p.y * 2 * a.width + p.x;
  const float g = float(GU[at]);
  const float e = precise::exp(-fabs(g)), y = 1.0f / (1.0f + e);
  const float s = g < 0.0f ? e * y : y; // e / (1 + e) below 0, which 1 - y would cancel
  A[(size_t)p.y * a.width + p.x] = bfloat(float(bfloat(g * s)) * float(GU[at + a.width]));
}

struct df_topk_args { uint n, stride, chunks, from_ids; };

inline bool df_before(float a, uint ia, float b, uint ib) { return a > b || (a == b && ia < ib); }

// The best 32 of a row's 2048-value chunk (value desc, id asc) by a bitonic sort, out at (r * chunks + c) * 32.
[[kernel, max_total_threads_per_threadgroup(1024)]] void df_topk(const device bfloat* L [[buffer(0)]], const device float* VIN [[buffer(1)]],
    const device uint* IIN [[buffer(2)]], constant df_topk_args& a [[buffer(3)]], device float* VOUT [[buffer(4)]],
    device uint* IOUT [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float v[2048];
  threadgroup uint id[2048];
  const uint row = tg.y, chunk = tg.x;
  for (uint i = t; i < 2048; i += 1024) {
    const uint at = chunk * 2048 + i;
    if (at < a.n) {
      const size_t src = (size_t)row * a.stride + at;
      // from_ids 1: a later pass over (value, id) pairs; 2: logits over a shortlist, IIN maps position -> id
      v[i] = a.from_ids == 1u ? VIN[src] : float(L[src]);
      id[i] = a.from_ids == 1u ? IIN[src] : (a.from_ids == 2u ? IIN[at] : at);
    } else {
      v[i] = -INFINITY;
      id[i] = 0xffffffffu;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 2; k <= 2048; k <<= 1)
    for (uint j = k >> 1; j > 0; j >>= 1) {
      for (uint i = t; i < 2048; i += 1024) {
        const uint l = i ^ j;
        if (l > i) {
          const bool down = (i & k) == 0; // descending runs where the k-bit is clear
          const bool swap = down ? df_before(v[l], id[l], v[i], id[i]) : df_before(v[i], id[i], v[l], id[l]);
          if (swap) {
            const float tv = v[i]; v[i] = v[l]; v[l] = tv;
            const uint ti = id[i]; id[i] = id[l]; id[l] = ti;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  if (t < 32) {
    VOUT[((size_t)row * a.chunks + chunk) * 32 + t] = v[t];
    IOUT[((size_t)row * a.chunks + chunk) * 32 + t] = id[t];
  }
}

struct df_walk_args { uint slots, rank, top, vocab, ustride; };

// The selector's greedy path: slot e scores c after p as unary[e][c] + sum_r bf16(A[p][r] H[e][r]) B[c][r]; seq[1 + e].
[[kernel, max_total_threads_per_threadgroup(256)]] void df_walk(const device float* UV [[buffer(0)]], const device uint* UI [[buffer(1)]],
    const device bfloat* H [[buffer(2)]], const device bfloat* A [[buffer(3)]], const device bfloat* B [[buffer(4)]],
    constant df_walk_args& a [[buffer(5)]], device uint* seq [[buffer(6)]], uint t [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8][32];
  threadgroup uint prev;
  if (t == 0) prev = min(seq[0], a.vocab - 1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = 0; e < a.slots; ++e) {
    const float ah = float(bfloat(float(A[(size_t)prev * a.rank + t]) * float(H[(size_t)e * a.rank + t])));
    for (uint c = 0; c < a.top; ++c) {
      const uint cand = UI[e * a.ustride + c];
      const float s = simd_sum(ah * float(B[(size_t)min(cand, a.vocab - 1) * a.rank + t]));
      if (lane == 0) part[sg][c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      float best = -INFINITY;
      uint bi = 0;
      for (uint c = 0; c < a.top; ++c) {
        float s = UV[e * a.ustride + c];
        for (uint k = 0; k < a.rank / 32; ++k) s += part[k][c];
        if (UI[e * a.ustride + c] < a.vocab && s > best) { best = s; bi = c; }
      }
      prev = min(UI[e * a.ustride + bi], a.vocab - 1);
      seq[1 + e] = prev;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline ulong df_sm64(ulong x) {
  x ^= x >> 30u;
  x *= 0xbf58476d1ce4e5b9UL;
  x ^= x >> 27u;
  x *= 0x94d049bb133111ebUL;
  return x ^ (x >> 31u);
}

inline ulong df_key_base(ulong seed, uint pos) {
  const ulong a = df_sm64(seed + 0x9e3779b97f4a7c15UL);
  return df_sm64(a ^ (ulong(pos) * 0xd1b54a32d192ed03UL));
}

inline float df_race_uniform(ulong kb, uint id) {
  const ulong x = df_sm64(kb ^ ulong(id));
  const float u = (float(uint(x >> 40u)) + 0.5f) * (1.0f / 16777216.0f);
  return min(u, as_type<float>(0x3f7fffffu));
}

struct df_walk_sample_args {
  uint slots, rank, top, vocab, ustride, pos0;
  uint seed_lo, seed_hi, top_k, flags;
  float inv_t, top_p, min_log, softcap, alpha;
  uint pad;
};

// Keyed Gumbel-coupled selector walk for sampled streams (pos = pos0 + e, exact SplitMix64 match to core gpu_full).
[[kernel, max_total_threads_per_threadgroup(256)]] void df_walk_sample(const device float* UV [[buffer(0)]], const device uint* UI [[buffer(1)]],
    const device bfloat* H [[buffer(2)]], const device bfloat* A [[buffer(3)]], const device bfloat* B [[buffer(4)]],
    constant df_walk_sample_args& a [[buffer(5)]], device uint* seq [[buffer(6)]],
    uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8][32];
  threadgroup uint prev;
  if (t == 0u) prev = min(seq[0], a.vocab - 1u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong seed = (ulong(a.seed_hi) << 32u) | ulong(a.seed_lo);
  for (uint e = 0u; e < a.slots; ++e) {
    const float ah = float(bfloat(float(A[(size_t)prev * a.rank + t]) * float(H[(size_t)e * a.rank + t])));
    for (uint c = 0u; c < a.top; ++c) {
      const uint cand = UI[e * a.ustride + c];
      const float s = simd_sum(ah * float(B[(size_t)min(cand, a.vocab - 1u) * a.rank + t]));
      if (lane == 0u) part[sg][c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float sz[32];
      uint st[32];
      uint n = 0u;
      const uint lim = min(a.top, 32u);
      for (uint c = 0u; c < lim; ++c) {
        const uint tok = UI[e * a.ustride + c];
        if (tok >= a.vocab) continue;
        float raw = UV[e * a.ustride + c];
        for (uint k = 0u; k < a.rank / 32u; ++k) raw += part[k][c];
        const float sc = (a.softcap > 0.0f) ? (a.softcap * precise::tanh(raw / a.softcap)) : raw;
        const float z = sc * a.inv_t;
        if (!isfinite(z)) continue;
        bool dup = false;
        for (uint j = 0u; j < n; ++j) {
          if (st[j] == tok) { dup = true; break; }
        }
        if (dup) continue;
        uint ins = n;
        while (ins > 0u && (z > sz[ins - 1u] || (z == sz[ins - 1u] && tok < st[ins - 1u]))) {
          sz[ins] = sz[ins - 1u];
          st[ins] = st[ins - 1u];
          --ins;
        }
        sz[ins] = z;
        st[ins] = tok;
        ++n;
      }
      if (n == 0u) {
        prev = min(UI[e * a.ustride], a.vocab - 1u);
        seq[1u + e] = prev;
      } else {
        uint keep = n;
        if (a.top_k > 0u && a.top_k < keep) keep = a.top_k;
        const float eff_top_p = (a.top_p > 0.0f && a.top_p < 1.0f) ? min(1.0f, a.top_p + 0.03f) : a.top_p;
        if (eff_top_p > 0.0f && eff_top_p < 1.0f) {
          float w[32];
          float total = 0.0f;
          for (uint j = 0u; j < keep; ++j) {
            w[j] = precise::exp(sz[j] - sz[0]);
            total += w[j];
          }
          if (total > 0.0f && isfinite(total)) {
            float cum = 0.0f;
            uint below = 0u;
            for (uint j = 0u; j < keep; ++j) {
              cum += w[j] / total;
              if (cum < eff_top_p) ++below;
            }
            keep = min(keep, below + 1u);
          }
        }
        if (isfinite(a.min_log)) {
          const float fl = sz[0] + a.min_log;
          uint m = 0u;
          for (uint j = 0u; j < keep; ++j) {
            if (sz[j] >= fl) ++m; else break;
          }
          keep = max(1u, m);
        }
        const ulong kb = df_key_base(seed, a.pos0 + e);
        float best_s = -INFINITY;
        uint best_tok = st[0];
        for (uint j = 0u; j < keep; ++j) {
          const float u = df_race_uniform(kb, st[j]);
          const float g = -precise::log(-precise::log(u));
          const float score = sz[j] + a.alpha * g;
          if (j == 0u || score > best_s) {
            best_s = score;
            best_tok = st[j];
          }
        }
        prev = min(best_tok, a.vocab - 1u);
        seq[1u + e] = prev;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline float df_e4m3(uint code) {
  const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7))) * 256.0f;
  const float s = (code & 0x80u) ? -v : v;
  return (code & 0x7Fu) == 0x7Fu ? NAN : s;
}

inline float df_fp8_scale(const device uchar* scale_bytes, size_t idx, uint scale_dtype) {
  if (scale_dtype == 0u) return ((const device float*)scale_bytes)[idx];
  if (scale_dtype == 1u) return float(((const device bfloat*)scale_bytes)[idx]);
  return float(((const device half*)scale_bytes)[idx]);
}

struct df_embed_fp8_args { uint rows, width; float eps; uint scale_stride, scale_dtype, scale_row_div; };

// Target normed Block-FP8 embedding rows as the drafter block residual: embed_norm(dequant(embed[id])).
[[kernel, max_total_threads_per_threadgroup(256)]] void df_embed_fp8(const device uint* ids [[buffer(0)]], const device uchar* E [[buffer(1)]],
    const device uchar* S [[buffer(2)]], const device bfloat* W [[buffer(3)]],
    constant df_embed_fp8_args& a [[buffer(4)]], device float* R [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    uint n [[threads_per_threadgroup]]) {
  const uint tok = ids[row];
  const device uchar* x = E + (size_t)tok * a.width;
  const size_t srow = size_t(tok / a.scale_row_div) * a.scale_stride;
  float sum = 0.0f;
  for (uint i = t; i < a.width; i += n) {
    const float v = df_e4m3(x[i]) * df_fp8_scale(S, srow + i / 128u, a.scale_dtype);
    sum = fma(v, v, sum);
  }
  sum = simd_sum(sum);
  threadgroup float part[32];
  if (t % 32 == 0) part[t / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < n / 32; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
  for (uint i = t; i < a.width; i += n) {
    const float v = df_e4m3(x[i]) * df_fp8_scale(S, srow + i / 128u, a.scale_dtype);
    R[(size_t)row * a.width + i] = float(bfloat(float(W[i]) * (v * inv)));
  }
}
