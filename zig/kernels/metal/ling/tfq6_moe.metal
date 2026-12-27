// Ling's own steps around the shared TFQ6 routed-expert kernels: pair plan, clamped SwiGLU and weighted sum.

struct LingTfq6PlanArgs {
  uint pairs;
  uint experts;
  uint most; // pairs a slot may hold; an expert with more (NaN logits repeat expert 0) gets several slots
};

// Groups the picks by expert, in expert order and then pair order: slots of [expert, first, count]. 256 threads.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_tfq6_plan(
    const device uint* ids [[buffer(0)]], device uint* slots [[buffer(1)]], device uint* nslots [[buffer(2)]],
    device uint* pairs [[buffer(3)]], device uint* where [[buffer(4)]], constant LingTfq6PlanArgs& a [[buffer(5)]],
    threadgroup atomic_uint* count [[threadgroup(0)]], threadgroup uint* first [[threadgroup(1)]],
    threadgroup atomic_uint* ahead [[threadgroup(2)]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint2 part[8];
  for (uint e = t; e < a.experts; e += 256u) atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = t; p < a.pairs; p += 256u) atomic_fetch_add_explicit(&count[ids[p]], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint2 total = 0u; // pairs and slots of the experts before this block of 256
  for (uint block = 0u; block < a.experts; block += 256u) {
    const uint e = block + t;
    const uint n = e < a.experts ? atomic_load_explicit(&count[e], memory_order_relaxed) : 0u;
    const uint parts = (n + a.most - 1u) / a.most;
    const uint2 mine = uint2(n, parts);
    uint2 before = simd_prefix_exclusive_sum(mine);
    if (lane == 31u) part[sg] = before + mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    before += total;
    for (uint q = 0u; q < 8u; ++q) {
      if (q < sg) before += part[q];
      total += part[q];
    }
    if (e < a.experts) first[e] = before.x;
    for (uint k = 0u; k < parts; ++k) {
      const uint slot = 3u * (before.y + k), done = k * a.most;
      slots[slot] = e;
      slots[slot + 1u] = before.x + done;
      slots[slot + 2u] = min(a.most, n - done);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0u) nslots[0] = total.y;
  // a thread places one pair of each 256: after the pairs of its expert before them, and those ahead of it in them
  for (uint i = t; i < a.experts * 8u; i += 256u) atomic_store_explicit(&ahead[i], 0u, memory_order_relaxed);
  for (uint e = t; e < a.experts; e += 256u) atomic_store_explicit(&count[e], first[e], memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = t; p < a.pairs + t; p += 256u) {
    const bool live = p < a.pairs;
    const uint e = live ? ids[p] : 0u;
    if (live) atomic_fetch_or_explicit(&ahead[e * 8u + sg], 1u << lane, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live) {
      uint pos = atomic_load_explicit(&count[e], memory_order_relaxed);
      for (uint q = 0u; q < sg; ++q) pos += popcount(atomic_load_explicit(&ahead[e * 8u + q], memory_order_relaxed));
      pos += popcount(atomic_load_explicit(&ahead[e * 8u + sg], memory_order_relaxed) & ((1u << lane) - 1u));
      pairs[pos] = p;
      where[p] = pos;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live) {
      atomic_fetch_add_explicit(&count[e], 1u, memory_order_relaxed);
      atomic_store_explicit(&ahead[e * 8u + sg], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline float4 tf_ling_bf16x4(float4 v) {
  return float4(float(bfloat(v.x)), float(bfloat(v.y)), float(bfloat(v.z)), float(bfloat(v.w)));
}

// Undoes the gate/up rotation, applies Ling's SwiGLU (clamped after SiLU, BF16 at each step), rotates for down.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ling_tfq6_swiglu(
    const device float* part_gu [[buffer(0)]], const device uint* pairs [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device Tfq6ExpertDesc* descs [[buffer(3)]],
    const device half* su_sv [[buffer(4)]], device half* act_rot [[buffer(5)]],
    constant Tfq6MoeArgs& a [[buffer(6)]], uint3 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const uint rb = gid.x, pos = gid.y, n_rb = a.N >> 7u;
  if (rb >= n_rb || pos >= a.n_pairs) return;
  const Tfq6ExpertDesc d = descs[ids[pairs[pos]]];
  const device float* gp = part_gu + (ulong(pos) * n_rb + rb) * 128ul;
  const device float* up = part_gu + ((ulong(a.n_pairs) + pos) * n_rb + rb) * 128ul;
  float4 g = float4(gp[lane], gp[lane + 32u], gp[lane + 64u], gp[lane + 96u]);
  float4 u = float4(up[lane], up[lane + 32u], up[lane + 64u], up[lane + 96u]);
  tfq6_fwht128_simd4(g, lane, TFQ6_FWHT_SCALE);
  tfq6_fwht128_simd4(u, lane, TFQ6_FWHT_SCALE);
  const uint r0 = rb * 128u;
  if (d.g_sv_off != TFQ6_NO_VEC) {
    const device half* s = su_sv + d.g_sv_off + r0;
    g *= float4(float(s[lane]), float(s[lane + 32u]), float(s[lane + 64u]), float(s[lane + 96u]));
  }
  if (d.u_sv_off != TFQ6_NO_VEC) {
    const device half* s = su_sv + d.u_sv_off + r0;
    u *= float4(float(s[lane]), float(s[lane + 32u]), float(s[lane + 64u]), float(s[lane + 96u]));
  }
  g = tf_ling_bf16x4(g);
  u = tf_ling_bf16x4(u);
  const float4 x = precise::exp(-abs(g));
  float4 silu = tf_ling_bf16x4(select(g, g * x, g < 0.0f) / (1.0f + x));
  if (a.swiglu_lim > 0.0f) {
    silu = min(silu, float4(a.swiglu_lim));
    u = clamp(u, float4(-a.swiglu_lim), float4(a.swiglu_lim));
  }
  float4 act = tf_ling_bf16x4(silu * u);
  if (d.d_su_off != TFQ6_NO_VEC) {
    const device half* s = su_sv + d.d_su_off + r0;
    act *= float4(float(s[lane]), float(s[lane + 32u]), float(s[lane + 64u]), float(s[lane + 96u]));
  }
  if ((d.flags & 8u) != 0u) tfq6_prep_a8_simd4(act, lane);
  else tfq6_fwht128_simd4(act, lane, TFQ6_FWHT_SCALE_Q4);
  act = clamp(act, -65504.0f, 65504.0f);
  device half* dst = act_rot + ulong(pos) * a.N + r0;
  dst[lane] = half(act.x);
  dst[lane + 32u] = half(act.y);
  dst[lane + 64u] = half(act.z);
  dst[lane + 96u] = half(act.w);
}

struct LingTfq6SumArgs {
  uint hidden;
  uint topk;
  uint has_shared;
  uint rows;
};

// Each row's experts in pick order: the FP32 weighted sum rounded to BF16, then the shared expert added.
kernel void tf_ling_tfq6_sum(const device bfloat* eout [[buffer(0)]], const device uint* where [[buffer(1)]],
                             const device float* weights [[buffer(2)]], const device bfloat* shared [[buffer(3)]],
                             device bfloat* out [[buffer(4)]], constant LingTfq6SumArgs& a [[buffer(5)]],
                             uint2 at [[thread_position_in_grid]]) {
  if (at.x >= a.hidden || at.y >= a.rows) return;
  constexpr uint AT_ONCE = 8u; // experts read together: the sum waits for them once
  float sum = 0.0f;
  const ulong first = ulong(at.y) * a.topk;
  for (uint s = 0u; s < a.topk; s += AT_ONCE) {
    uint from[AT_ONCE];
    float weight[AT_ONCE];
    bfloat value[AT_ONCE];
    TF_UNROLL for (uint j = 0u; j < AT_ONCE; ++j) {
      const ulong i = first + min(s + j, a.topk - 1u);
      from[j] = where[i];
      weight[j] = weights[i];
    }
    TF_UNROLL for (uint j = 0u; j < AT_ONCE; ++j) value[j] = eout[ulong(from[j]) * a.hidden + at.x];
    TF_UNROLL for (uint j = 0u; j < AT_ONCE; ++j)
      if (s + j < a.topk) sum += float(value[j]) * weight[j];
  }
  const ulong i = ulong(at.y) * a.hidden + at.x;
  bfloat y = bfloat(sum);
  if (a.has_shared != 0u) y = bfloat(float(y) + float(shared[i]));
  out[i] = y;
}
