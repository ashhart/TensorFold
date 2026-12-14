#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant uint DSP_H = 2304;
constant uint DSP_Q = 3072;
constant uint DSP_KV = 1024;
constant uint DSP_HEAD = 128;
constant uint DSP_RANK = 256;
constant uint DSP_RNN = 768;
constant float DSP_EPS = 1e-6f;
constant float DSP_SCALE = 0x1.6a09e6p-4f;

struct DsparkPositionArgs { uint base; };
struct DsparkContextArgs { uint base, rows, ring; };
struct DsparkAttentionArgs { uint committed, ring, local, from; };
struct DsparkTokenArgs { uint token; };
struct DsparkResidualArgs { uint init; };
struct DsparkCountArgs { uint count; };
struct DsparkBaseArgs { uint rows, vocab; };
struct DsparkLogitsArgs { uint count, phi_stride; };

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_dspark_init_rows(const device bfloat* anchor [[buffer(0)]], const device bfloat* mask [[buffer(1)]], device bfloat* rows [[buffer(2)]], uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
  for (uint d = t; d < DSP_H; d += 256) {
    const device bfloat* src = row == 0 ? anchor : mask;
    rows[row * DSP_H + d] = src[d];
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_dspark_fuse_taps(const device bfloat* taps [[buffer(0)]], const device bfloat* fuse_weight [[buffer(1)]], const device bfloat* norm_weight [[buffer(2)]], device bfloat* c [[buffer(3)]], device bfloat* newest_f [[buffer(4)]], constant DsparkCountArgs& a [[buffer(5)]], uint group [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
  const uint fusion = group / a.count, row = group % a.count;
  threadgroup float alpha[4];
  threadgroup float scale;
  if (t == 0) {
    float scores[4];
    float peak = -INFINITY;
    for (uint j = 0; j < 4; ++j) { scores[j] = float(fuse_weight[fusion * 4 + j]); peak = max(peak, scores[j]); }
    float sum = 0.0f;
    for (uint j = 0; j < 4; ++j) { scores[j] = exp(scores[j] - peak); sum += scores[j]; }
    for (uint j = 0; j < 4; ++j) alpha[j] = float(bfloat(scores[j] / sum));
    float square = 0.0f;
    for (uint d = 0; d < DSP_H; ++d) {
      float mixed = 0.0f;
      for (uint j = 0; j < 4; ++j) mixed += alpha[j] * float(taps[(row * 4 + j) * DSP_H + d]);
      square += mixed * mixed;
    }
    scale = rsqrt(square / float(DSP_H) + DSP_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = t; d < DSP_H; d += 256) {
    float mixed = 0.0f;
    for (uint j = 0; j < 4; ++j) mixed += alpha[j] * float(taps[(row * 4 + j) * DSP_H + d]);
    const bfloat out = bfloat(mixed * scale * float(norm_weight[fusion * DSP_H + d]));
    c[(fusion * a.count + row) * DSP_H + d] = out;
    if (fusion == 3 && row + 1 == a.count) newest_f[d] = out;
  }
}

static inline float dspark_rope_angle(uint d, uint position) {
  const uint pair = d % 64;
  const float frequency = pow(1e6f, -float(pair) / 64.0f);
  return float(position) * frequency;
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_dspark_block_qkv(const device bfloat* q_raw [[buffer(0)]], const device bfloat* k_raw [[buffer(1)]], const device bfloat* v_raw [[buffer(2)]], const device bfloat* q_weight [[buffer(3)]], const device bfloat* k_weight [[buffer(4)]], device bfloat* q [[buffer(5)]], device bfloat* k [[buffer(6)]], device bfloat* v [[buffer(7)]], constant DsparkPositionArgs& a [[buffer(8)]], uint group [[threadgroup_position_in_grid]], uint d [[thread_position_in_threadgroup]], const device float* phase_words [[buffer(29)]], constant uint& phase_exact [[buffer(30)]]) {
  const uint row = group / 40, work = group % 40;
  threadgroup float scale;
  if (work < 32 && d == 0) {
    float sum = 0.0f;
    if (work < 24) {
      const uint h = work;
      for (uint i = 0; i < DSP_HEAD; ++i) { const float x = float(q_raw[row * DSP_Q + h * DSP_HEAD + i]); sum += x * x; }
    } else {
      const uint h = work - 24;
      for (uint i = 0; i < DSP_HEAD; ++i) { const float x = float(k_raw[row * DSP_KV + h * DSP_HEAD + i]); sum += x * x; }
    }
    scale = rsqrt(sum / float(DSP_HEAD) + DSP_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (work >= 32) {
    const uint h = work - 32;
    v[row * DSP_KV + h * DSP_HEAD + d] = v_raw[row * DSP_KV + h * DSP_HEAD + d];
    return;
  }
  const bool query = work < 24;
  const uint h = query ? work : work - 24;
  const uint at = row * (query ? DSP_Q : DSP_KV) + h * DSP_HEAD + d;
  const float x = float(bfloat(float(query ? q_raw[at] : k_raw[at]) * scale * float(query ? q_weight[d] : k_weight[d])));
  const uint partner = d < 64 ? d + 64 : d - 64;
  const uint other_at = row * (query ? DSP_Q : DSP_KV) + h * DSP_HEAD + partner;
  const float other = float(bfloat(float(query ? q_raw[other_at] : k_raw[other_at]) * scale * float(query ? q_weight[partner] : k_weight[partner])));
  const float angle = dspark_rope_angle(d, a.base + row);
  const ulong pa = ulong(a.base + row) * 128ul + 2ul * (d % 64u);
  const float cs = phase_exact ? phase_words[pa] : cos(angle), sn = phase_exact ? phase_words[pa + 1ul] : sin(angle);
  const float rotated = d < 64 ? x * cs - other * sn : other * sn + x * cs;
  if (query) q[at] = bfloat(rotated); else k[at] = bfloat(rotated);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_dspark_context_kv(const device bfloat* k_raw [[buffer(0)]], const device bfloat* v_raw [[buffer(1)]], const device bfloat* weight [[buffer(2)]], device bfloat* keys [[buffer(3)]], device bfloat* values [[buffer(4)]], constant DsparkContextArgs& a [[buffer(5)]], uint group [[threadgroup_position_in_grid]], uint d [[thread_position_in_threadgroup]], const device float* phase_words [[buffer(29)]], constant uint& phase_exact [[buffer(30)]]) {
  const uint row = group / 8, h = group % 8;
  threadgroup float scale;
  if (d == 0) {
    float sum = 0.0f;
    for (uint i = 0; i < DSP_HEAD; ++i) { const float x = float(k_raw[row * DSP_KV + h * DSP_HEAD + i]); sum += x * x; }
    scale = rsqrt(sum / float(DSP_HEAD) + DSP_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint position = a.base + row;
  const uint at = (position % a.ring) * DSP_KV + h * DSP_HEAD + d;
  const uint src = row * DSP_KV + h * DSP_HEAD + d;
  const uint partner = d < 64 ? d + 64 : d - 64;
  const float x = float(bfloat(float(k_raw[src]) * scale * float(weight[d])));
  const float other = float(bfloat(float(k_raw[row * DSP_KV + h * DSP_HEAD + partner]) * scale * float(weight[partner])));
  const float angle = dspark_rope_angle(d, position);
  const ulong pa = ulong(a.base + row) * 128ul + 2ul * (d % 64u);
  const float cs = phase_exact ? phase_words[pa] : cos(angle), sn = phase_exact ? phase_words[pa + 1ul] : sin(angle);
  keys[at] = bfloat(d < 64 ? x * cs - other * sn : other * sn + x * cs);
  values[at] = v_raw[src];
}

static inline float dspark_attention_score(const device bfloat* q, const device bfloat* k, uint q_at, uint k_at) {
  float dot = 0.0f;
  for (uint d = 0; d < DSP_HEAD; ++d) dot += float(q[q_at + d]) * float(k[k_at + d]);
  return dot * DSP_SCALE;
}

// A threadgroup a (row, head): thread t scores keys t, t + 128, ...; the denominator and value sums stay in key order.
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_dspark_attention(const device bfloat* q [[buffer(0)]], const device bfloat* block_k [[buffer(1)]], const device bfloat* block_v [[buffer(2)]], const device bfloat* context_k [[buffer(3)]], const device bfloat* context_v [[buffer(4)]], device float* scores [[buffer(5)]], device bfloat* out [[buffer(6)]], constant DsparkAttentionArgs& a [[buffer(7)]], uint group [[threadgroup_position_in_grid]], uint d [[thread_position_in_threadgroup]]) {
  const uint row = group / 24, h = group % 24, kv = h / 3;
  const uint q_at = row * DSP_Q + h * DSP_HEAD;
  const uint out_at = q_at + d;
  const uint first = max(a.from, a.local && a.committed > 1024 ? a.committed - 1024 : 0);
  const uint retained = a.committed - first;
  const uint count = retained + 8;
  const uint score_at = group * count;
  threadgroup float peaks[128], peak, denominator;
  float m = -INFINITY;
  for (uint j = d; j < count; j += 128) {
    const float s = j < retained
        ? dspark_attention_score(q, context_k, q_at, ((first + j) % a.ring) * DSP_KV + kv * DSP_HEAD)
        : dspark_attention_score(q, block_k, q_at, (j - retained) * DSP_KV + kv * DSP_HEAD);
    scores[score_at + j] = s;
    m = max(m, s);
  }
  peaks[d] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d == 0) {
    float top = -INFINITY;
    for (uint t = 0; t < 128; ++t) top = max(top, peaks[t]);
    peak = top;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = d; j < count; j += 128) scores[score_at + j] = exp(scores[score_at + j] - peak);
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  if (d == 0) {
    float sum = 0.0f;
    for (uint j = 0; j < count; ++j) sum += scores[score_at + j];
    denominator = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = d; j < count; j += 128) scores[score_at + j] = scores[score_at + j] / denominator;
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  float value = 0.0f;
  for (uint j = 0; j < retained; ++j) {
    const uint position = first + j;
    const uint v_at = (position % a.ring) * DSP_KV + kv * DSP_HEAD + d;
    value += scores[score_at + j] * float(context_v[v_at]);
  }
  for (uint j = 0; j < 8; ++j) {
    const uint v_at = (j * DSP_KV + kv * DSP_HEAD) + d;
    value += scores[score_at + retained + j] * float(block_v[v_at]);
  }
  out[out_at] = bfloat(value);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_dspark_residual_norm(const device bfloat* x [[buffer(0)]], const device bfloat* residual [[buffer(1)]], const device bfloat* weight [[buffer(2)]], device bfloat* new_residual [[buffer(3)]], device bfloat* normalized [[buffer(4)]], constant DsparkResidualArgs& a [[buffer(5)]], uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
  threadgroup float scale;
  if (t == 0) {
    float sum = 0.0f;
    for (uint d = 0; d < DSP_H; ++d) {
      const uint at = row * DSP_H + d;
      const float v = a.init ? float(x[at]) : float(x[at]) + float(residual[at]);
      sum += v * v;
    }
    scale = rsqrt(sum / float(DSP_H) + DSP_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint n = 0; n < 9; ++n) {
    const uint d = n * 256 + t;
    const uint at = row * DSP_H + d;
    const float sigma = a.init ? float(x[at]) : float(x[at]) + float(residual[at]);
    new_residual[at] = bfloat(sigma);
    normalized[at] = bfloat(sigma * scale * float(weight[d]));
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_dspark_swiglu(const device bfloat* g [[buffer(0)]], const device bfloat* u [[buffer(1)]], device bfloat* out [[buffer(2)]], constant DsparkCountArgs& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i >= a.count) return;
  const float gate = float(g[i]);
  out[i] = bfloat((gate / (1.0f + exp(-gate))) * float(u[i]));
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_dspark_kappa(const device bfloat* y [[buffer(0)]], const device bfloat* f [[buffer(1)]], const device bfloat* weight [[buffer(2)]], const device bfloat* bias [[buffer(3)]], device float* out [[buffer(4)]], constant DsparkCountArgs& a [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  const uint row = i / DSP_RNN, channel = i % DSP_RNN;
  if (row >= a.count) return;
  float sum = 0.0f;
  for (uint d = 0; d < DSP_H; ++d) sum += float(y[row * DSP_H + d]) * float(weight[channel * 5120 + 512 + d]);
  for (uint d = 0; d < DSP_H; ++d) sum += float(f[d]) * float(weight[channel * 5120 + 2816 + d]);
  sum += float(bias[channel]);
  out[i] = sum;
}

static inline void dspark_recurrent_step(const device bfloat* state, const device float* kappa, const device bfloat* rnn_weight, const device bfloat* markov, device bfloat* z, device bfloat* next_state, device bfloat* lambda, uint token, uint i) {
  if (i >= DSP_RANK) return;
  float values[3];
  for (uint part = 0; part < 3; ++part) {
    const uint channel = part * DSP_RANK + i;
    float sum = 0.0f;
    for (uint d = 0; d < DSP_RANK; ++d) sum += float(state[d]) * float(rnn_weight[channel * 5120 + d]);
    for (uint d = 0; d < DSP_RANK; ++d) sum += float(markov[uint64_t(token) * DSP_RANK + d]) * float(rnn_weight[channel * 5120 + 256 + d]);
    sum += float(kappa[channel]);
    const bfloat rounded = bfloat(sum);
    z[channel] = rounded;
    values[part] = float(rounded);
  }
  const bfloat gamma = bfloat(1.0f / (1.0f + exp(-values[0])));
  const bfloat candidate = bfloat(tanh(values[1]));
  const bfloat keep = bfloat(1.0f - float(gamma));
  const bfloat left = bfloat(float(gamma) * float(state[i]));
  const bfloat right = bfloat(float(keep) * float(candidate));
  next_state[i] = bfloat(float(left) + float(right));
  lambda[i] = bfloat(tanh(values[2]));
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_dspark_recurrent(const device bfloat* state [[buffer(0)]], const device float* kappa [[buffer(1)]], const device bfloat* rnn_weight [[buffer(2)]], const device bfloat* markov [[buffer(3)]], device bfloat* z [[buffer(4)]], device bfloat* next_state [[buffer(5)]], device bfloat* lambda [[buffer(6)]], constant DsparkTokenArgs& a [[buffer(7)]], uint i [[thread_position_in_grid]]) {
  dspark_recurrent_step(state, kappa, rnn_weight, markov, z, next_state, lambda, a.token, i);
}

// The recurrent step after held[a.token]: the chain's previous token read on the GPU.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_dspark_chain_step(const device bfloat* state [[buffer(0)]], const device float* kappa [[buffer(1)]], const device bfloat* rnn_weight [[buffer(2)]], const device bfloat* markov [[buffer(3)]], device bfloat* z [[buffer(4)]], device bfloat* next_state [[buffer(5)]], device bfloat* lambda [[buffer(6)]], constant DsparkTokenArgs& a [[buffer(7)]], const device uint* held [[buffer(8)]], uint i [[thread_position_in_grid]]) {
  dspark_recurrent_step(state, kappa, rnn_weight, markov, z, next_state, lambda, held[a.token], i);
}

// exp(x - hi) for x <= hi, with equal values (two -inf or two +inf logits among them) weighing exactly one.
static inline float dspark_rel(float x, float hi) { return x == hi ? 1.0f : exp(x - hi); }

// chain_pick's pick, plus conf[2 * a.token] = the pick's softmax chance and conf[2 * a.token + 1] = its lead over the
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_ink2_dspark_chain_pick_conf(const device bfloat* logits [[buffer(0)]], device uint* held [[buffer(1)]], constant DsparkTokenArgs& a [[buffer(2)]], device float* conf [[buffer(3)]], uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float values[32];
  threadgroup uint places[32];
  threadgroup float seconds[32];
  threadgroup float sums[32];
  float best = -INFINITY;
  uint at = 0xffffffffu;
  float second = -INFINITY;
  float s = 0.0f; // sum of exp(logit - best) over the logits seen
  for (uint i = t; i < 200058u; i += 1024u) {
    const float raw = float(logits[i]);
    const float v = isnan(raw) ? -INFINITY : raw;
    if (v > best || (v == best && i < at)) {
      if (at != 0xffffffffu) { s = s * dspark_rel(best, v) + 1.0f; second = best; } else s = 1.0f;
      best = v; at = i;
    } else {
      s += dspark_rel(v, best);
      second = max(second, v);
    }
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ov = simd_shuffle_xor(best, o);
    const uint oi = simd_shuffle_xor(at, o);
    const float osec = simd_shuffle_xor(second, o);
    const float os = simd_shuffle_xor(s, o);
    const float hi = max(best, ov);
    second = max(max(second, osec), min(best, ov));
    s = s * dspark_rel(best, hi) + os * dspark_rel(ov, hi);
    if (ov > best || (ov == best && oi < at)) { best = ov; at = oi; }
  }
  if (lane == 0) { values[sg] = best; places[sg] = at; seconds[sg] = second; sums[sg] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  best = values[0]; at = places[0]; second = seconds[0]; s = sums[0];
  for (uint g = 1; g < 32; ++g) {
    const float ov = values[g];
    const uint oi = places[g];
    const float hi = max(best, ov);
    second = max(max(second, seconds[g]), min(best, ov));
    s = s * dspark_rel(best, hi) + sums[g] * dspark_rel(ov, hi);
    if (ov > best || (ov == best && oi < at)) { best = ov; at = oi; }
  }
  held[a.token + 1] = isnan(float(logits[0])) ? 0u : at;
  const bool sound = !isinf(best) && s >= 1.0f;
  conf[2 * a.token] = sound ? 1.0f / s : 0.0f;
  conf[2 * a.token + 1] = sound ? min(best - second, FLT_MAX) : 0.0f;
}

// held[a.token + 1] = the first greatest of the 200,058 logits; a NaN is never chosen unless logit 0 is one.
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_ink2_dspark_chain_pick(const device bfloat* logits [[buffer(0)]], device uint* held [[buffer(1)]], constant DsparkTokenArgs& a [[buffer(2)]], uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float values[32];
  threadgroup uint places[32];
  float best = -INFINITY;
  uint at = 0xffffffffu;
  for (uint i = t; i < 200058u; i += 1024u) {
    const float raw = float(logits[i]);
    const float v = isnan(raw) ? -INFINITY : raw;
    if (v > best || (v == best && i < at)) { best = v; at = i; }
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ov = simd_shuffle_xor(best, o);
    const uint oi = simd_shuffle_xor(at, o);
    if (ov > best || (ov == best && oi < at)) { best = ov; at = oi; }
  }
  if (lane == 0) { values[sg] = best; places[sg] = at; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  for (uint g = 0; g < 32; ++g)
    if (values[g] > best || (values[g] == best && places[g] < at)) { best = values[g]; at = places[g]; }
  held[a.token + 1] = isnan(float(logits[0])) ? 0u : at;
}

// A simdgroup an id: eight columns a lane a step, every row sharing the read of unembed[id]; rounded once to BF16.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_dspark_base(const device bfloat* unembed [[buffer(0)]], const device bfloat* y [[buffer(1)]], device bfloat* out [[buffer(2)]], constant DsparkBaseArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint id = tg * 8 + sg;
  if (id >= a.vocab) return;
  const device bfloat* w = unembed + size_t(id) * DSP_H;
  float acc[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint i = 8 * lane; i < DSP_H; i += 256) {
    const float4 w0 = float4(*(const device bfloat4*)(w + i)), w1 = float4(*(const device bfloat4*)(w + i + 4));
    for (uint row = 0; row < a.rows; ++row) {
      const device bfloat* x = y + size_t(row) * DSP_H + i;
      acc[row] += dot(w0, float4(*(const device bfloat4*)x)) + dot(w1, float4(*(const device bfloat4*)(x + 4)));
    }
  }
  for (uint row = 0; row < a.rows; ++row) {
    const float sum = simd_sum(acc[row]);
    if (lane == 0) out[size_t(row) * a.vocab + id] = bfloat(sum);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_dspark_logits(const device bfloat* base [[buffer(0)]], const device bfloat* phi [[buffer(1)]], const device bfloat* beta [[buffer(2)]], const device bfloat* lambda [[buffer(3)]], device bfloat* out [[buffer(4)]], constant DsparkLogitsArgs& a [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  if (i >= a.count) return;
  float dot = 0.0f;
  for (uint d = 0; d < DSP_RANK; ++d) dot += float(phi[size_t(d) * a.phi_stride + i]) * float(lambda[d]);
  const bfloat bias = bfloat(float(beta[i]) + dot);
  const bfloat logit = bfloat(float(base[i]) + float(bias));
  out[i] = bfloat(30.0f * tanh(float(logit) / 30.0f));
}
