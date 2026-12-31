// Semi-AR drafter kernels: the token injector, the conv carry, the norm slice, the candidate selector and landing.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant uint SA_GROUP = 16;
constant uint SA_RANK = 256;
constant uint SA_TOP = 16;
constant uint SA_BLOCK = 8;
constant uint SA_CARRY = 16;
constant uint SA_KVW = 1024;
constant uint SA_BINS = 16;
constant uint SA_QH = 32;
constant uint SA_HD = 128;
constant uint SA_WINDOW = 2048;
constant uint SA_ATTN_CH = 16;
constant uint SA_TOP16_CHUNK = 2048;
constant uint SA_TOP16_MAX_CHUNKS = 128;

// The landing calibrator's bins: the upper edge of own log-probability lost for each of the first fifteen.
constant float SA_CUTS[15] = {
  0.010f, 0.030f, 0.062f, 0.105f, 0.174f, 0.274f, 0.415f, 0.598f,
  0.850f, 1.150f, 1.500f, 1.900f, 2.400f, 3.000f, 4.000f,
};

// A sampled proposal's key: the stream's seed, 1 / T and position, and the nucleus cut of its keyed draws.
struct alignas(16) SemiARKey {
  ulong seed;
  float inv_t;
  uint pos;
  uint law;
  float top_p;
  uint pad[2];
};
static_assert(sizeof(SemiARKey) == 32, "SemiARKey must be 32 bytes");

// The arguments the token injector, the conv carry, the norm slice, the selector and the landing step share.
struct alignas(16) SemiARArgs {
  uint hidden;
  uint groups;
  uint which;
  uint pass_idx;
  uint src_stride;
  uint src_off;
  uint dst_rows;
  uint skip_slot0;
  uint layer;
  uint side;
  int in_buf;
  int out_buf;
  uint walk_stride;
  uint add;
  float eps;
  float cap;
  uint layers_n;
  uint bypass_slot0_selector;
};
static_assert(sizeof(SemiARArgs) == 80, "SemiARArgs must be 80 bytes");

// One stream's landing step, which the selector reads for its thresholds and writes its verdict into.
struct alignas(16) SemiARHeader {
  float observed[SA_BINS];
  float landed[SA_BINS];
  float tau1;
  float tau2;
  uint blocks;
  uint depth;
  uint pass;
  uint continues;
  float reach;
  uint held;
};
static_assert(sizeof(SemiARHeader) == 160, "SemiARHeader must be 160 bytes");

inline ulong sa_mix(ulong x) {
  x ^= x >> 30u;
  x *= 0xbf58476d1ce4e5b9ul;
  x ^= x >> 27u;
  x *= 0x94d049bb133111ebul;
  return x ^ (x >> 31u);
}

// The keyed uniform of candidate `id` at `pos`: a splitmix hash in the middle of its 24-bit bucket.
inline float sa_uniform(ulong seed, uint pos, uint id) {
  ulong x = sa_mix(seed + 0x9e3779b97f4a7c15ul);
  x = sa_mix(x ^ (ulong(pos) * 0xd1b54a32d192ed03ul));
  x = sa_mix(x ^ ulong(id));
  return min((float(uint(x >> 40u)) + 0.5f) * (1.0f / 16777216.0f), as_type<float>(0x3f7fffffu));
}

// The better of two candidates: the larger score, and the smaller id when the scores tie.
inline bool sa_better(float a, int ia, float b, int ib) {
  return a > b || (a == b && ia < ib);
}

// The candidate a keyed draw picks from the capped scores: the smallest nucleus holding `top_p` of their mass.
inline uint sa_draw(threadgroup const float* scores, device const int* cand_row, float cap, SemiARKey key, uint pos_off,
    threadgroup float* capped, threadgroup float* weights, threadgroup uint* order, device float* law_q) {
  float hi = -INFINITY;
  for (uint c = 0; c < SA_TOP; ++c) {
    const float ac = cap * precise::tanh(scores[c] / cap);
    capped[c] = ac;
    hi = max(hi, ac);
  }
  const bool filter = (key.top_p > 0.0f && key.top_p < 1.0f);
  float zt = 0.0f;
  if (filter || key.law != 0u) {
    for (uint c = 0; c < SA_TOP; ++c) {
      const float wc = precise::exp((capped[c] - hi) * key.inv_t);
      weights[c] = wc;
      zt += wc;
    }
  }
  uint keep_mask = (1u << SA_TOP) - 1u;
  float z_kept = zt;
  if (filter) {
    for (uint i = 0; i < SA_TOP; ++i) order[i] = i;
    for (uint i = 1; i < SA_TOP; ++i) {
      const uint idx = order[i];
      const float val = capped[idx];
      uint j = i;
      while (j > 0u && capped[order[j - 1u]] < val) {
        order[j] = order[j - 1u];
        --j;
      }
      order[j] = idx;
    }
    keep_mask = 0u;
    float cum = 0.0f;
    const float thresh = key.top_p * zt;
    for (uint i = 0; i < SA_TOP; ++i) {
      if (i == 0u || cum < thresh) {
        const uint idx = order[i];
        keep_mask |= (1u << idx);
        cum += weights[idx];
      } else {
        break;
      }
    }
    z_kept = cum;
  }
  uint best = 0u;
  int best_id = 0x7fffffff;
  float bestv = -INFINITY;
  for (uint c = 0; c < SA_TOP; ++c) {
    if ((keep_mask & (1u << c)) == 0u) continue;
    const int id = cand_row[c];
    const float u = sa_uniform(key.seed, key.pos + pos_off, uint(id));
    const float v = capped[c] * key.inv_t - precise::log(-precise::log(u));
    if (sa_better(v, id, bestv, best_id)) {
      bestv = v;
      best = c;
      best_id = id;
    }
  }
  if (law_q != nullptr) {
    for (uint c = 0; c < SA_TOP; ++c) {
      law_q[c] = ((keep_mask & (1u << c)) != 0u && z_kept > 0.0f) ? (weights[c] / z_kept) : 0.0f;
    }
  }
  return best;
}

inline float sa_simd_sum(float x) {
  for (ushort d = 16u; d != 0u; d >>= 1u) x += simd_shuffle_xor(x, d);
  return x;
}

// A 256-thread group's sum: each simdgroup's, then the eight of them by the first thread.
inline float sa_block_sum(float v, uint tid, threadgroup float* sh) {
  v = sa_simd_sum(v);
  if ((tid & 31u) == 0u) sh[tid >> 5u] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float total = 0.0f;
    for (uint w = 0u; w < 8u; ++w) total += sh[w];
    sh[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sh[0];
}

// The bin of an own log-probability, by the loss it carries; anything that is not a number lands in the last.
inline uint sa_bin(float own) {
  if (!isfinite(own)) return SA_BINS - 1u;
  const float x = max(0.0f, -own);
  for (uint j = 0u; j < SA_BINS - 1u; ++j) {
    if (x < SA_CUTS[j]) return j;
  }
  return SA_BINS - 1u;
}

// The chance a row with this own log-probability lands: its bin's landings over its rows, from the Beta prior.
inline float sa_chance(device const float* observed, device const float* landed, float own) {
  const float clamped = isfinite(own) ? min(own, 0.0f) : -20.0f;
  const uint bi = sa_bin(clamped);
  return (landed[bi] + 2.0f * precise::exp(clamped)) / (observed[bi] + 2.0f);
}

// The conv state of `buffer`, the pass's layer and side, of one stream: after every layer's committed block.
inline device bfloat* sa_conv_state(device bfloat* carry, constant SemiARArgs& a, uint stream, uint buffer) {
  const uint kv_elems = uint(a.layers_n) * 2u * SA_CARRY * SA_KVW;
  const uint slot = (ulong(buffer) * ulong(a.layers_n) + ulong(a.layer)) * 4ul + ulong(a.side);
  return carry + ulong(stream) * ulong(a.src_stride) + kv_elems + slot * ulong(a.hidden);
}

// One stream's sixteen rows: its eight drafted rows blend the pending token with the mask row, then eight mask rows.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_tok_inject(
    const device bfloat* mask_embedding [[buffer(0)]], const device bfloat* token_embedding [[buffer(1)]],
    const device bfloat* token_projection [[buffer(2)]], const device bfloat* token_gate [[buffer(3)]],
    const device bfloat* mask_gate [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant SemiARArgs& a [[buffer(6)]], uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint width = a.hidden;
  const uint stream = r >> 4u;
  const uint row = r & 15u;
  device bfloat* dst = out + ulong(r) * ulong(width);
  if (row >= SA_BLOCK) {
    for (uint c = tid; c < width; c += 256) dst[c] = mask_embedding[c];
    return;
  }
  const device bfloat* embedded = token_embedding + (ulong(stream) * SA_BLOCK + ulong(row)) * ulong(width);
  if (a.skip_slot0 != 0u && row == 0u) {
    for (uint c = tid; c < width; c += 256) dst[c] = embedded[c];
    return;
  }
  const device bfloat* projected = token_projection + (ulong(stream) * SA_BLOCK + ulong(row)) * ulong(width);
  for (uint c = tid; c < width; c += 256) {
    const float gate = precise::tanh(float(token_gate[c]));
    const float mask = precise::tanh(float(mask_gate[c]));
    const float adapted = float(embedded[c]) + float(projected[c]);
    dst[c] = bfloat(fma(1.0f - mask, float(mask_embedding[c]), gate * adapted));
  }
}

// The two-tap causal conv across a block boundary: row zero reads the carry a second pass saved, row seven writes one.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_conv_carry(
    const device bfloat* z [[buffer(0)]], const device bfloat* dyn [[buffer(1)]], const device bfloat* base [[buffer(2)]],
    device bfloat* out [[buffer(3)]], device bfloat* carry [[buffer(4)]], constant SemiARArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint width = a.hidden;
  const uint groups = a.groups;
  const uint stream = r >> 4u;
  const uint row = r & 15u;
  const device bfloat* kernels = dyn + ulong(r) * 4ul * ulong(groups) + ulong(a.which) * 2ul * ulong(groups);
  const device bfloat* current = z + ulong(r) * ulong(width);
  const device bfloat* previous =
      (row > 0u) ? (z + ulong(r - 1u) * ulong(width))
                 : (a.in_buf >= 0 ? sa_conv_state(carry, a, stream, uint(a.in_buf)) : nullptr);
  device bfloat* saved =
      (row == SA_BLOCK - 1u && a.out_buf >= 0) ? sa_conv_state(carry, a, stream, uint(a.out_buf)) : nullptr;
  for (uint c = tid; c < width; c += 256) {
    const uint g = c / SA_GROUP;
    const bfloat zc = current[c];
    if (saved != nullptr) saved[c] = zc;
    float y = (float(base[c]) + float(kernels[g])) * float(zc);
    if (previous != nullptr) y = fma(float(base[width + c]) + float(kernels[groups + g]), float(previous[c]), y);
    device bfloat* o = out + ulong(r) * ulong(width) + c;
    const bfloat yb = bfloat(y);
    *o = (a.add != 0u) ? bfloat(float(*o) + float(yb)) : yb;
  }
}

// The RMS norm of the rows a pass drafted, gathered from a stream's rows into eight contiguous ones.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_norm_slice(
    const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]], device bfloat* out [[buffer(2)]],
    constant SemiARArgs& a [[buffer(3)]], uint out_r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sh[8];
  const uint width = a.hidden;
  const uint stream = out_r / a.dst_rows;
  const uint j = out_r % a.dst_rows;
  const ulong in_r = ulong(stream) * ulong(a.src_stride) + ulong(a.src_off) + ulong(j);
  const device bfloat* xr = x + in_r * ulong(width);
  float ssum = 0.0f;
  for (uint c = tid; c < width; c += 256) {
    const float v = float(xr[c]);
    ssum = fma(v, v, ssum);
  }
  const float rinv = precise::rsqrt(sa_block_sum(ssum, tid, sh) / float(width) + a.eps);
  device bfloat* dst = out + ulong(out_r) * ulong(width);
  for (uint c = tid; c < width; c += 256) {
    const float xn = float(bfloat(float(xr[c]) * rinv));
    dst[c] = bfloat(xn * float(w[c]));
  }
}

// The selector's threadgroup storage: a rank-sized projection, the candidates' scores, and the walk's previous token.
struct SemiARSelector {
  float projection[SA_RANK], scores[SA_TOP], capped[SA_TOP], weights[SA_TOP];
  uint order[SA_TOP];
  int previous;
};

// One stream's walk through a pass: each row's top-16 candidates corrected by the successor codebook, then chosen.
inline void sa_select(const device int* ids, const device int* cand, const device float* g,
    const device bfloat* pred, const device bfloat* succ, device int* walks, const device SemiARKey* keys,
    constant SemiARArgs& a, uint s, uint tid, uint sg, uint lane, threadgroup SemiARSelector& scratch) {
  threadgroup float* projection = scratch.projection;
  threadgroup float* scores = scratch.scores;
  threadgroup float* capped = scratch.capped;
  threadgroup float* weights = scratch.weights;
  threadgroup uint* order = scratch.order;
  threadgroup int& previous = scratch.previous;
  const uint walk_stride = a.walk_stride;
  const uint walk_words = 2u * walk_stride + (walk_stride - 1u) * 2u * SA_TOP;
  device int* walk = walks + ulong(s) * ulong(walk_words);
  device float* chances = reinterpret_cast<device float*>(walk + walk_stride);
  const uint pass_idx = a.pass_idx;
  const uint t_start = (pass_idx == 0u) ? 1u : 0u;
  const uint base_d = (pass_idx == 0u) ? 0u : (pass_idx * SA_BLOCK - 1u);
  if (tid == 0u) {
    if (pass_idx == 0u) {
      previous = ids[s * SA_BLOCK];
      walk[0] = previous;
      chances[0] = 0.0f;
    } else {
      previous = walk[base_d];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint t = t_start; t < SA_BLOCK; ++t) {
    const uint r = s * SA_BLOCK + t;
    const uint d_idx = base_d + (t - t_start);
    // All threads leave together; a failed row must not become the next predecessor.
    if (cand[ulong(r) * 2ul * ulong(SA_TOP)] < 0) {
      if (tid == 0u) {
        walk[1u + d_idx] = -1;
        chances[1u + d_idx] = NAN;
      }
      return;
    }
    const int prev = previous;
    const bool bypass = a.bypass_slot0_selector != 0u && pass_idx == 0u && t == 1u;
    if (!bypass) projection[tid] = float(pred[ulong(prev) * ulong(SA_RANK) + ulong(tid)]) * g[ulong(r) * ulong(SA_RANK) + ulong(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < 2u; ++k) {
      const uint c = sg * 2u + k;
      const float raw = as_type<float>(cand[ulong(r) * 2ul * ulong(SA_TOP) + SA_TOP + c]);
      if (bypass) {
        if (lane == 0u) scores[c] = raw;
        continue;
      }
      const int id = cand[ulong(r) * 2ul * ulong(SA_TOP) + c];
      const device bfloat* s_row = succ + ulong(id) * ulong(SA_RANK);
      float sum = 0.0f;
      for (uint i = lane; i < SA_RANK; i += 32u) sum = fma(projection[i], float(s_row[i]), sum);
      sum = sa_simd_sum(sum);
      if (lane == 0u) scores[c] = raw + sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      const SemiARKey key = (a.add != 0u) ? keys[s] : SemiARKey{0ul, 0.0f, 0u, 0u, 0.0f, {0u, 0u}};
      uint best = 0u;
      int best_id = cand[ulong(r) * 2ul * ulong(SA_TOP)];
      device int* law_ids = walk + 2u * walk_stride + d_idx * 2u * SA_TOP;
      device float* law_q = reinterpret_cast<device float*>(law_ids + SA_TOP);
      if (key.inv_t > 0.0f) {
        best = sa_draw(scores, cand + ulong(r) * 2ul * ulong(SA_TOP), a.cap, key, d_idx, capped, weights, order,
                       (key.law != 0u) ? law_q : nullptr);
      } else {
        float bestv = scores[0];
        for (uint c = 1; c < SA_TOP; ++c) {
          const int id = cand[ulong(r) * 2ul * ulong(SA_TOP) + c];
          if (sa_better(scores[c], id, bestv, best_id)) {
            bestv = scores[c];
            best = c;
            best_id = id;
          }
        }
      }
      const int chosen = cand[ulong(r) * 2ul * ulong(SA_TOP) + best];
      if (key.law != 0u && key.inv_t > 0.0f) {
        for (uint c = 0; c < SA_TOP; ++c) {
          law_ids[c] = cand[ulong(r) * 2ul * ulong(SA_TOP) + c];
        }
        if (key.law == 1u) {
          float hh = -INFINITY;
          for (uint c = 0; c < SA_TOP; ++c) {
            hh = max(hh, a.cap * precise::tanh(as_type<float>(cand[ulong(r) * 2ul * ulong(SA_TOP) + SA_TOP + c]) / a.cap));
          }
          float z1 = 0.0f;
          for (uint c = 0; c < SA_TOP; ++c) {
            const float raw_c = a.cap * precise::tanh(as_type<float>(cand[ulong(r) * 2ul * ulong(SA_TOP) + SA_TOP + c]) / a.cap);
            z1 += precise::exp(raw_c - hh);
          }
          chances[1u + d_idx] = 1.0f / z1;
        } else {
          const float top_sc = capped[best];
          float z = 0.0f;
          for (uint c = 0; c < SA_TOP; ++c) z += precise::exp(capped[c] - top_sc);
          chances[1u + d_idx] = 1.0f / z;
        }
      } else {
        const float top_sc = a.cap * precise::tanh(scores[best] / a.cap);
        float z = 0.0f;
        for (uint c = 0; c < SA_TOP; ++c) z += precise::exp(a.cap * precise::tanh(scores[c] / a.cap) - top_sc);
        chances[1u + d_idx] = 1.0f / z;
      }
      walk[1u + d_idx] = chosen;
      previous = chosen;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// The landing step of one stream's pass: each drafted row's cumulative chance, and whether the pass earned the next.
inline void sa_land(const device int* walks, device SemiARHeader* headers, device float* cal_probs,
    constant SemiARArgs& a, uint s, bool cal_gate) {
  const uint walk_stride = a.walk_stride;
  const uint walk_words = 2u * walk_stride + (walk_stride - 1u) * 2u * SA_TOP;
  const device int* walk = walks + ulong(s) * ulong(walk_words);
  const device float* raw_chances = reinterpret_cast<device const float*>(walk + walk_stride);
  device SemiARHeader& hdr = headers[s];
  const uint pass_idx = hdr.pass;
  const uint raw_held = (pass_idx == 0u) ? (SA_BLOCK - 1u) : ((pass_idx + 1u) * SA_BLOCK - 1u);
  const uint held = min(raw_held, min(hdr.depth, walk_stride - 1u));
  device float* out_cal = cal_probs + ulong(s) * ulong(walk_stride);
  float raw_prod = 1.0f;
  float cal_cum = 1.0f;
  bool finite_ok = true;
  for (uint i = 0u; i < held; ++i) {
    const float p = raw_chances[1u + i];
    if (!isfinite(p)) {
      finite_ok = false;
      raw_prod = 0.0f;
      out_cal[i] = 0.0f;
      cal_cum = 0.0f;
      continue;
    }
    const float pc = clamp(p, 0.0f, 1.0f);
    raw_prod *= pc;
    const float own = (pc > 0.0f) ? precise::log(pc) : -20.0f;
    const float cal = sa_chance(hdr.observed, hdr.landed, own);
    cal_cum *= cal;
    out_cal[i] = cal_cum;
  }
  hdr.held = held;
  hdr.reach = cal_cum;
  uint cont = 0u;
  const float gate_prob = cal_gate ? cal_cum : raw_prod;
  if (finite_ok) {
    if (pass_idx == 0u && hdr.blocks >= 2u && hdr.depth > (SA_BLOCK - 1u) && held >= (SA_BLOCK - 1u)) {
      cont = (gate_prob >= hdr.tau1) ? 1u : 0u;
    } else if (pass_idx == 1u && hdr.blocks >= 3u && hdr.depth > (2u * SA_BLOCK - 1u) && held >= (2u * SA_BLOCK - 1u)) {
      cont = (gate_prob >= hdr.tau2) ? 1u : 0u;
    }
  }
  hdr.continues = cont;
}

// One threadgroup a stream: the walk over the pass's eight drafted rows.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_select(
    const device int* ids [[buffer(0)]], const device int* cand [[buffer(1)]], const device float* g [[buffer(2)]],
    const device bfloat* pred [[buffer(3)]], const device bfloat* succ [[buffer(4)]], device int* walks [[buffer(5)]],
    const device SemiARKey* keys [[buffer(6)]], constant SemiARArgs& a [[buffer(7)]],
    uint s [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup SemiARSelector scratch;
  sa_select(ids, cand, g, pred, succ, walks, keys, a, s, tid, sg, lane, scratch);
}

// One thread a stream: the landing step after a walk. `add` set gates the continuation on the calibrated reach.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_semiar_land(
    const device int* walks [[buffer(0)]], device SemiARHeader* headers [[buffer(1)]],
    device float* cal_probs [[buffer(2)]], constant SemiARArgs& a [[buffer(3)]],
    uint s [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (tid == 0u) sa_land(walks, headers, cal_probs, a, s, a.add != 0u);
}
