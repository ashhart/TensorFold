// GLM-5.3-Flash opt-in float32 packed router/igate products, route selection, grammar mask and argmax kernels.
#include <metal_stdlib>
using namespace metal;

inline float glm32_draw_sigmoid(float x) {
  const float e = metal::precise::exp(metal::abs(x));
  const float y = 1.0f / (1.0f + e);
  return (x < 0.0f) ? y : (1.0f - y);
}

struct Glm32RouterArgs {
  uint rows, e_out, k;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void glm32_router_logits_f32(const device float* x [[buffer(0)]], const device bfloat* rp [[buffer(1)]],
                                    device float* out [[buffer(2)]], constant Glm32RouterArgs& a [[buffer(3)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  const uint e = tg.x * 4u + sg;
  const uint r = tg.y;
  if (e >= a.e_out || r >= a.rows) return;
  const uint q = e / 4u, tn = e % 4u;
  const uint iters = a.k / 32u;
  const device float* xr = x + size_t(r) * a.k;
  float acc = 0.0f;
  for (uint i = lane; i < iters; i += 32u) {
    for (uint thr = 0u; thr < 8u; ++thr) {
      const size_t base = ((size_t(q) * 8u + thr) * iters + i) * 16u;
      const uint k0 = 32u * i + 4u * thr;
      for (uint tm = 0u; tm < 4u; ++tm) acc += xr[k0 + tm] * float(rp[base + tm * 4u + tn]);
    }
  }
  acc = simd_sum(acc);
  if (lane == 0u) out[size_t(r) * a.e_out + e] = acc;
}

struct Glm32RouteSelArgs {
  uint rows, experts, topk, norm_topk;
  float routed_scale;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void glm32_route_select_f32(const device float* logits [[buffer(0)]], const device float* bias [[buffer(1)]],
                                   device int* pick [[buffer(2)]], device float* wts [[buffer(3)]],
                                   constant Glm32RouteSelArgs& a [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  constexpr uint MAX_PER = 16u;
  float c[MAX_PER], sc[MAX_PER];
  const uint per = (a.experts + 31u) / 32u;
  for (uint j = 0u; j < per; ++j) {
    const uint id = j * 32u + lane;
    if (id < a.experts) {
      sc[j] = glm32_draw_sigmoid(logits[size_t(r) * a.experts + id]);
      c[j] = sc[j] + bias[id];
    } else {
      sc[j] = 0.0f;
      c[j] = -INFINITY;
    }
  }
  float w[16];
  for (uint k = 0u; k < a.topk; ++k) {
    float best = -INFINITY, bsc = 0.0f;
    uint bid = a.experts;
    for (uint j = 0u; j < per; ++j) {
      const uint id = j * 32u + lane;
      if (id < a.experts && (c[j] > best || (c[j] == best && id < bid))) {
        best = c[j];
        bid = id;
        bsc = sc[j];
      }
    }
    const float top = simd_max(best);
    bid = simd_min(best == top ? bid : a.experts);
    bsc = simd_shuffle(bsc, ushort(bid % 32u));
    if (lane == 0u) pick[size_t(r) * a.topk + k] = int(bid);
    w[k] = (bid < a.experts) ? bsc : 0.0f;
    for (uint j = 0u; j < per; ++j) {
      if (j * 32u + lane == bid) c[j] = -INFINITY;
    }
  }
  if (lane == 0u) {
    float total = 1.0f;
    if (a.norm_topk != 0u) {
      total = w[0];
      for (uint k = 1u; k < a.topk; ++k) total += w[k];
    }
    for (uint k = 0u; k < a.topk; ++k) {
      wts[size_t(r) * a.topk + k] = (a.norm_topk != 0u ? (w[k] / total) : w[k]) * a.routed_scale;
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_grammar_mask_f32(device float* logits [[buffer(0)]], const device uint* bits [[buffer(1)]],
                                   constant uint4& dims [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  const uint w = tg.x * 256u + tid;
  const uint r = tg.y;
  if (w >= dims.y || r >= dims.z) return;
  const uint allowed = bits[size_t(r) * dims.y + w];
  if (allowed == 0xffffffffu) return;
  device float* row = logits + size_t(r) * dims.x;
  for (uint b = 0u; b < 32u; ++b) {
    const uint t = w * 32u + b;
    if (t < dims.x && ((allowed >> b) & 1u) == 0u) row[t] = -INFINITY;
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_argmax_f32(const device float* logits [[buffer(0)]], device uint* out [[buffer(1)]],
                             constant uint& vocab [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float vb[8];
  threadgroup uint va[8];
  const device float* x = logits + size_t(row) * vocab;
  float best = -INFINITY;
  uint at = 0xffffffffu;
  for (uint i = tid; i < vocab; i += 256u) {
    const float v = x[i];
    if (!isnan(v) && (at == 0xffffffffu || v > best || (v == best && i < at))) {
      best = v;
      at = i;
    }
  }
  for (ushort o = 16u; o > 0u; o >>= 1u) {
    const float ob = simd_shuffle_xor(best, o);
    const uint oa = simd_shuffle_xor(at, o);
    if (oa != 0xffffffffu && (at == 0xffffffffu || ob > best || (ob == best && oa < at))) {
      best = ob;
      at = oa;
    }
  }
  if (lane == 0u) {
    vb[sg] = best;
    va[sg] = at;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  best = (lane < 8u) ? vb[lane] : -INFINITY;
  at = (lane < 8u) ? va[lane] : 0xffffffffu;
  for (ushort o = 4u; o > 0u; o >>= 1u) {
    const float ob = simd_shuffle_xor(best, o);
    const uint oa = simd_shuffle_xor(at, o);
    if (oa != 0xffffffffu && (at == 0xffffffffu || ob > best || (ob == best && oa < at))) {
      best = ob;
      at = oa;
    }
  }
  if (lane == 0u) out[row] = (at == 0xffffffffu) ? 0u : at;
}
