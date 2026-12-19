// MRT3 streaming attention: NeoX RoPE + ring-buffer KV write, sliding-window sink/DAD attention, GPU RVQ sampler.
#include "mrt3_common.h"

struct RopeKvArgs {
  uint num_heads, head_dim, window, pos, mode;
  float theta;
};

// mode: 0=Q+K+V (self-attn), 1=Q-only (cross-attn query), 2=K+V-only (cross-attn source); 1 group (128t) per head.
[[max_total_threads_per_threadgroup(128)]] kernel void mrt3_rope_kv_write(
    device const bf16* q_in [[buffer(0)]], device const bf16* k_in [[buffer(1)]],
    device const bf16* v_in [[buffer(2)]], device bf16* q_out [[buffer(3)]],
    device bf16* k_cache [[buffer(4)]], device bf16* v_cache [[buffer(5)]],
    constant RopeKvArgs& a [[buffer(6)]], uint h [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]]) {
  if (h >= a.num_heads || i >= a.head_dim) return;
  const uint hd2 = a.head_dim >> 1;
  const uint j = i < hd2 ? i : i - hd2;
  const uint partner = i < hd2 ? i + hd2 : i - hd2;
  const float sign = i < hd2 ? -1.0f : 1.0f;
  const float inv_freq = 1.0f / precise::pow(a.theta, float(2 * j) / float(a.head_dim));
  const float ang = float(a.pos) * inv_freq;
  const float c = precise::cos(ang);
  const float s = precise::sin(ang);
  const ulong base = (ulong)h * a.head_dim;
  if (a.mode == 0 || a.mode == 1) {
    const float x = b2f(q_in[base + i]);
    const float xp = b2f(q_in[base + partner]);
    q_out[base + i] = f2b(x * c + sign * xp * s);
  }
  if (a.mode == 0 || a.mode == 2) {
    const uint slot = a.pos % a.window;
    const ulong dst = ((ulong)slot * a.num_heads + h) * a.head_dim + i;
    const float x = b2f(k_in[base + i]);
    const float xp = b2f(k_in[base + partner]);
    k_cache[dst] = f2b(x * c + sign * xp * s);
    v_cache[dst] = v_in[base + i];
  }
}

struct LocalAttnArgs {
  uint num_heads, head_dim, window, step, has_sink;
  float dad_rate, dad_alpha, scale;
};

// Sliding-window MHA over ring KV cache [window, H, D] with optional sink_scalars and inference DistanceAwareDropout.
[[max_total_threads_per_threadgroup(128)]] kernel void mrt3_local_attn_bf16(
    device const bf16* q [[buffer(0)]], device const bf16* k_cache [[buffer(1)]],
    device const bf16* v_cache [[buffer(2)]], device const float* sinks [[buffer(3)]],
    device bf16* out [[buffer(4)]], constant LocalAttnArgs& a [[buffer(5)]],
    uint h [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (h >= a.num_heads || i >= a.head_dim) return;
  threadgroup float scratch[32];
  threadgroup float weights[64];
  const uint valid = min(a.step + 1u, a.window);
  const float qi = b2f(q[(ulong)h * a.head_dim + i]) * a.scale;
  const uint nsg = a.head_dim / 32;
  float max_s = a.has_sink ? sinks[h] : -INFINITY;
  for (uint idx = 0; idx < valid; ++idx) {
    const uint age = (valid - 1u) - idx;
    const uint slot = (a.step - age) % a.window;
    const float ki = b2f(k_cache[((ulong)slot * a.num_heads + h) * a.head_dim + i]);
    const float dot = group_sum(qi * ki, scratch, sg, lane, nsg);
    if (i == 0) weights[idx] = dot;
    max_s = max(max_s, dot);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float denom = a.has_sink ? precise::exp(sinks[h] - max_s) : 0.0f;
  for (uint idx = 0; idx < valid; ++idx) denom += precise::exp(weights[idx] - max_s);
  float acc = 0.0f;
  for (uint idx = 0; idx < valid; ++idx) {
    const uint age = (valid - 1u) - idx;
    const uint slot = (a.step - age) % a.window;
    float p = rb(precise::exp(weights[idx] - max_s) / denom);
    if (a.dad_rate > 0.0f) {
      const float drop = max(0.0f, a.dad_rate - precise::pow(a.dad_alpha, float(age)));
      p *= (1.0f - drop);
    }
    const float vi = b2f(v_cache[((ulong)slot * a.num_heads + h) * a.head_dim + i]);
    acc = fma(p, vi, acc);
  }
  out[(ulong)h * a.head_dim + i] = f2b(acc);
}

struct SampleArgs {
  uint vocab, rvq_index, reserved, top_k;
  float temperature, softcap;
  int forced_code;
  uint pad;
  ulong seed;
};

inline float splitmix_u01(ulong x) {
  x += 0x9E3779B97F4A7C15ul;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ul;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBul;
  x = x ^ (x >> 31);
  return float(x >> 40) * (1.0f / 16777216.0f);
}

// Softcap(30) + greedy or top-k temperature sampling over one 1024-entry RVQ slice; writes raw code and decoder ID.
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_sample_rvq(
    device const float* logits [[buffer(0)]], device uint* out_codes [[buffer(1)]],
    device uint* out_ids [[buffer(2)]], constant SampleArgs& a [[buffer(3)]],
    uint t [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float vals[1024];
  for (uint i = t; i < a.vocab; i += nt) {
    float v = logits[i];
    if (a.softcap > 0.0f) v = mrt3_softcap(v, a.softcap);
    vals[i] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  uint picked = 0;
  if (a.forced_code >= 0 && uint(a.forced_code) < a.vocab) {
    picked = uint(a.forced_code);
  } else if (a.temperature <= 0.0f || a.top_k == 1u) {
    float best = -INFINITY;
    for (uint i = 0; i < a.vocab; ++i) {
      if (vals[i] > best) {
        best = vals[i];
        picked = i;
      }
    }
  } else {
    const uint k = min(a.top_k == 0u ? a.vocab : a.top_k, min(a.vocab, 64u));
    float top_v[64];
    uint top_i[64];
    for (uint j = 0; j < k; ++j) {
      top_v[j] = -INFINITY;
      top_i[j] = 0;
    }
    for (uint i = 0; i < a.vocab; ++i) {
      const float v = vals[i];
      if (v > top_v[k - 1]) {
        uint pos = k - 1;
        while (pos > 0 && v > top_v[pos - 1]) {
          top_v[pos] = top_v[pos - 1];
          top_i[pos] = top_i[pos - 1];
          pos -= 1;
        }
        top_v[pos] = v;
        top_i[pos] = i;
      }
    }
    const float inv_t = 1.0f / a.temperature;
    const float mx = top_v[0];
    float sum = 0.0f;
    for (uint j = 0; j < k; ++j) {
      top_v[j] = precise::exp((top_v[j] - mx) * inv_t);
      sum += top_v[j];
    }
    const float u = splitmix_u01(a.seed ^ (ulong(a.rvq_index) * 0xD1B54A32D192ED03ul)) * sum;
    float cdf = 0.0f;
    picked = top_i[k - 1];
    for (uint j = 0; j < k; ++j) {
      cdf += top_v[j];
      if (u <= cdf) {
        picked = top_i[j];
        break;
      }
    }
  }
  out_codes[a.rvq_index] = picked;
  out_ids[a.rvq_index] = a.reserved + a.rvq_index * a.vocab + picked;
}
