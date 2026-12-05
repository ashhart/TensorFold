inline void exl3_units_store(threadgroup float* part, thread tfp::frag<float>& lo, thread tfp::frag<float>& hi,
                             uint p0, uint p1, bool live0, bool live1, uint w0, uint hx,
                             uint sg, uint lane, device float* sums, uint n, bool need_barrier = true) {
  ink2_part_put(part, lo, hi, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
#if TF_INK_PAR_REDUCE
  // TF_INK_PAR_REDUCE.
  {
    const uint e0 = 2u * sg;
    const uint side = e0 >> 3, el = e0 & 7u, q = el >> 2, c = el & 3u;
    float v0 = part[e0 * 32u + lane];
    float v1 = part[(e0 + 1u) * 32u + lane];
    for (uint o = 1u; o < 8u; ++o) {
      v0 += part[(o * 16u + e0) * 32u + lane];
      v1 += part[(o * 16u + e0 + 1u) * 32u + lane];
    }
    if (q == 0u ? live0 : live1) {
      device float* dst = sums + ulong(q == 0u ? p0 : p1) * n + w0 + 16u * side + hx + c;
      dst[0] = v0;
      dst[1] = v1;
    }
  }
  if (false) {
#else
  if (sg == 0u) {
#endif
    ink2_part_sum(part, lo, hi, lane);
    // Element e of lo is pair row hy + 8 (e >> 2), weight column w0 + hx + (e & 3); hi is 16 on.
    for (uint q = 0u; q < 2u; ++q) {
      if (!(q == 0u ? live0 : live1)) continue;
      const uint pair = q == 0u ? p0 : p1;
      for (uint side = 0u; side < 2u; ++side) {
        const uint col = w0 + 16u * side + hx;
        const float4 v = side == 0u ? float4(lo[4u * q], lo[4u * q + 1u], lo[4u * q + 2u], lo[4u * q + 3u])
                                    : float4(hi[4u * q], hi[4u * q + 1u], hi[4u * q + 2u], hi[4u * q + 3u]);
        device float* dst = sums + ulong(pair) * n + col;
        dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
      }
    }
  }
  (void)need_barrier;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// One (expert, 32-column tile) threadgroup over the expert's member bands.
inline void exl3_units_body(device const half* X, device const half* lut,
                            const device TfExl3Expert* descriptors,
                            device const uint* counts, device const uint* members,
                            device const uint* active, device float* sums,
                            constant Exl3UnitsArgs& a,
                            uint2 tg, uint sg, uint lane, threadgroup float* part) {
  const uint experts_n = a.experts & 0xffffu;
  const uint x_div = a.experts >> 16;
  const uint expert = active[tg.y];
  if (expert >= experts_n) return;
  const uint w0 = 32u * tg.x;
  const uint count = counts[expert];
  if (count == 0u) return;
  const uint K = a.k;
  if (w0 >= a.n) return;
  device const TfExl3Expert* d = descriptors + expert;
  const uint steps = K / 128u;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const uint tn0 = w0 / 16u;
  const uint cb = d->codebook * 65536u;
#ifdef TF_INK_UNITS_HALVES
  // A per-format pipeline.
  const uint halves = TF_INK_UNITS_HALVES;
#else
  const uint halves = d->halves;
#endif
  const bool fast4 = halves == 4u;
#if TF_INK_K3_FAST
  const bool fast6 = halves == 6u;
#endif
#if TF_INK_K4_FAST
  const bool fast8 = halves == 8u;
#endif
#if TF_INK_K6_FAST
  const bool fast6c = halves == 6u;
#endif
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  uint maps[8];
  exl3_units_maps(halves, ushort(lane), &maps[0]);
  for (uint band = 0u; band < count; band += 32u) {
    const uint m0 = band + hy, m1 = band + hy + 8u;
    const uint m2 = band + 16u + hy, m3 = band + 16u + hy + 8u;
    const bool live0 = m0 < count, live1 = m1 < count;
    const bool has_hi = band + 16u < count;
    const bool live2 = m2 < count, live3 = m3 < count;
    const uint p0 = members[ulong(expert) * a.cap + min(m0, count - 1u)];
    const uint p1 = members[ulong(expert) * a.cap + min(m1, count - 1u)];
    const uint p2 = members[ulong(expert) * a.cap + min(m2, count - 1u)];
    const uint p3 = members[ulong(expert) * a.cap + min(m3, count - 1u)];
    device const half* x0 = X + ulong(exl3_x_row(p0, x_div)) * K + hx;
    device const half* x1 = X + ulong(exl3_x_row(p1, x_div)) * K + hx;
    device const half* x2 = X + ulong(exl3_x_row(p2, x_div)) * K + hx;
    device const half* x3 = X + ulong(exl3_x_row(p3, x_div)) * K + hx;
    tfp::frag<float> lo0 = tfp::frag<float>(0.0f), hi0 = tfp::frag<float>(0.0f);
    tfp::frag<float> lo1 = tfp::frag<float>(0.0f), hi1 = tfp::frag<float>(0.0f);
    // Simdgroup s sums its contiguous K/8 slice, 16 weights an op; the eight partials add in order.
#if TF_INK_K2_FAST
    if (fast4) {
      // halves == 4 in a K-loop of its own.
      for (uint b = sg * steps; b < (sg + 1u) * steps; ++b) {
        device const uint* t0 = reinterpret_cast<const device uint*>(
            d->trellis + ulong(b) * ks + ulong(tn0) * ns);
        device const uint* t1 = reinterpret_cast<const device uint*>(
            d->trellis + ulong(b) * ks + ulong(tn0 + 1u) * ns);
        tfp::frag<half> b0, b1;
        exl3_units_decode4_fast(cb, lut, t0, t1, &maps[0], b0, b1);
        const tfp::frag<half> a0 = exl3_units_xh(x0, x1, live0, live1, 16u * b);
        exl3_units_mma(lo0, hi0, a0, b0, b1);
        if (has_hi) {
          const tfp::frag<half> a1 = exl3_units_xh(x2, x3, live2, live3, 16u * b);
          exl3_units_mma(lo1, hi1, a1, b0, b1);
        }
      }
    } else
#endif
#if TF_INK_K6_FAST
    if (fast6c) {
      // halves == 6 in a K-loop of its own with the constant-shift decode (measured on this chip, real layers 5, 11
      for (uint b = sg * steps; b < (sg + 1u) * steps; ++b) {
        device const uint* t0 = reinterpret_cast<const device uint*>(
            d->trellis + ulong(b) * ks + ulong(tn0) * ns);
        device const uint* t1 = reinterpret_cast<const device uint*>(
            d->trellis + ulong(b) * ks + ulong(tn0 + 1u) * ns);
        tfp::frag<half> b0, b1;
        exl3_units_decode6_fast(cb, lut, t0, t1, &maps[0], b0, b1);
        const tfp::frag<half> a0 = exl3_units_xh(x0, x1, live0, live1, 16u * b);
        exl3_units_mma(lo0, hi0, a0, b0, b1);
        if (has_hi) {
          const tfp::frag<half> a1 = exl3_units_xh(x2, x3, live2, live3, 16u * b);
          exl3_units_mma(lo1, hi1, a1, b0, b1);
        }
      }
    } else
#endif
#if TF_INK_K3_FAST
    if (fast6) {
      // halves==6's own K-loop.
      for (uint b = sg * steps; b < (sg + 1u) * steps; ++b) {
        device const uint* t0 = reinterpret_cast<const device uint*>(
            d->trellis + ulong(b) * ks + ulong(tn0) * ns);
        device const uint* t1 = reinterpret_cast<const device uint*>(
            d->trellis + ulong(b) * ks + ulong(tn0 + 1u) * ns);
        tfp::frag<half> b0, b1;
        exl3_units_decode6(cb, lut, t0, t1, &maps[0], b0, b1);
        const tfp::frag<half> a0 = exl3_units_xh(x0, x1, live0, live1, 16u * b);
        exl3_units_mma(lo0, hi0, a0, b0, b1);
        if (has_hi) {
          const tfp::frag<half> a1 = exl3_units_xh(x2, x3, live2, live3, 16u * b);
          exl3_units_mma(lo1, hi1, a1, b0, b1);
        }
      }
    } else
#endif
#if TF_INK_K4_FAST
    if (fast8) {
      // halves == 8 in a K-loop of its own, like the other two formats (measured on this chip, real layers 16 and 17.
      for (uint b = sg * steps; b < (sg + 1u) * steps; ++b) {
        device const uint* t0 = reinterpret_cast<const device uint*>(
            d->trellis + ulong(b) * ks + ulong(tn0) * ns);
        device const uint* t1 = reinterpret_cast<const device uint*>(
            d->trellis + ulong(b) * ks + ulong(tn0 + 1u) * ns);
        tfp::frag<half> b0, b1;
        exl3_units_decode8_fast(cb, lut, t0, t1, &maps[0], b0, b1);
        const tfp::frag<half> a0 = exl3_units_xh(x0, x1, live0, live1, 16u * b);
        exl3_units_mma(lo0, hi0, a0, b0, b1);
        if (has_hi) {
          const tfp::frag<half> a1 = exl3_units_xh(x2, x3, live2, live3, 16u * b);
          exl3_units_mma(lo1, hi1, a1, b0, b1);
        }
      }
    } else
#endif
    for (uint b = sg * steps; b < (sg + 1u) * steps; ++b) {
      device const uint* t0 = reinterpret_cast<const device uint*>(
          d->trellis + ulong(b) * ks + ulong(tn0) * ns);
      device const uint* t1 = reinterpret_cast<const device uint*>(
          d->trellis + ulong(b) * ks + ulong(tn0 + 1u) * ns);
      tfp::frag<half> b0, b1;
      if (fast4) exl3_units_decode4(cb, lut, t0, t1, &maps[0], b0, b1);
      else exl3_units_decode(cb, lut, t0, t1, &maps[0], b0, b1);
      const tfp::frag<half> a0 = exl3_units_xh(x0, x1, live0, live1, 16u * b);
      exl3_units_mma(lo0, hi0, a0, b0, b1);
      if (has_hi) {
        const tfp::frag<half> a1 = exl3_units_xh(x2, x3, live2, live3, 16u * b);
        exl3_units_mma(lo1, hi1, a1, b0, b1);
      }
    }
    exl3_units_store(part, lo0, hi0, p0, p1, live0, live1, w0, hx, sg, lane, sums, a.n, has_hi || band + 32u < count);
    if (has_hi) exl3_units_store(part, lo1, hi1, p2, p3, live2, live3, w0, hx, sg, lane, sums, a.n, band + 32u < count);
  }
}

// Gate/up and down share the body; the grid's y dimension indexes the compact active-expert list.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_gu_units(
    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]],
    const device TfExl3Expert* descriptors [[buffer(2)]],
    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]],
    device const uint* active [[buffer(5)]], device float* sums [[buffer(6)]],
    constant Exl3UnitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup float part[4096];
  exl3_units_body(X, lut, descriptors, counts, members, active, sums, a, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_down_units(
    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]],
    const device TfExl3Expert* descriptors [[buffer(2)]],
    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]],
    device const uint* active [[buffer(5)]], device float* sums [[buffer(6)]],
    constant Exl3UnitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup float part[4096];
  exl3_units_body(X, lut, descriptors, counts, members, active, sums, a, tg, sg, lane, part);
}

// One threadgroup turns counts[e] > 0 into the active-expert list (ascending expert order) and both projections'
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_exl3_units_compact(
    device const uint* counts [[buffer(0)]], device uint* meta [[buffer(1)]],
    constant Exl3CompactArgs& a [[buffer(2)]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint chunk = (a.experts + 31u) / 32u;
  const uint e0 = t * chunk;
  const uint e1 = min(e0 + chunk, a.experts);
  uint nh = 0u;
  for (uint e = e0; e < e1; ++e) nh += uint(counts[e] != 0u);
  const uint base = simd_prefix_exclusive_sum(nh);
  const uint nactive = simd_sum(nh);
  if (t == 0u) {
    meta[0] = a.gu_tiles; meta[1] = nactive; meta[2] = 1u;
    meta[EXL3_DOWN_ARG] = a.down_tiles;
    meta[EXL3_DOWN_ARG + 1u] = nactive;
    meta[EXL3_DOWN_ARG + 2u] = 1u;
    meta[EXL3_GU2_ARG] = a.gu_tiles;
    meta[EXL3_GU2_ARG + 1u] = nactive;
    meta[EXL3_GU2_ARG + 2u] = 2u;
  }
  uint pos = base;
  for (uint e = e0; e < e1; ++e)
    if (counts[e] != 0u) {
      meta[EXL3_ACTIVE_WORDS + pos] = e;
      ++pos;
    }
}

// ===== Fused epilogues: rotate_out folded into its consumer (Phase-4 dispatch fusion).

// rotate_out's per-element finish.
#pragma METAL fp contract(fast)
inline float exl3_epi_term(float v, const device ushort* sv, uint n, uint signs,
                           const device half* bias, uint has_bias) {
  float out = (v * 0.08838834764831845f) * tf_exl3_scale(sv, n, signs);
  if (has_bias != 0u) out += float(bias[n]);
  return out;
}
#pragma METAL fp contract(off)

// ink_exl3_swiglu verbatim (experts_exl3.metal): capped SwiGLU on the bf16-rounded pair.
inline float exl3_epi_swiglu(float gate, float up, float gate_cap, float up_cap) {
  const float sigmoid = precise::divide(1.0f, 1.0f + precise::exp(-gate));
  gate = precise::tanh(precise::divide(gate, gate_cap)) * gate_cap;
  up = precise::tanh(precise::divide(up, up_cap)) * up_cap;
  return (gate * sigmoid) * up;
}

// ink_exl3_route_order verbatim: pack active slots in ascending expert order, stable ties; 0xf end.
inline uint exl3_epi_route_order(const device uint* ids, uint topk, uint experts) {
  uint order = 0xffffffffu;
  uint remaining = (1u << topk) - 1u;
  uint shift = 0u;
  while (remaining != 0u) {
    uint expert = experts;
    uint slot = 0u;
    for (uint slots = remaining; slots != 0u; slots &= slots - 1u) {
      const uint j = ctz(slots);
      const uint id = ids[j];
      if (id < expert) { expert = id; slot = j; }
    }
    if (expert == experts) break;
    order ^= (0xfu ^ slot) << shift;
    shift += 4u;
    remaining &= ~(1u << slot);
  }
  return order;
}

struct Exl3EpiSwigluArgs { uint pairs, inter; float gate_cap, up_cap; };
struct Exl3EpiCombineArgs { uint rows, topk, hidden, experts; };

// Two simdgroups per (pair, 128-wide inter tile).
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_exl3_units_swiglu(
    device const float* sums_g [[buffer(0)]], device const float* sums_u [[buffer(1)]],
    const device TfExl3Expert* desc_g [[buffer(2)]], const device TfExl3Expert* desc_u [[buffer(3)]],
    const device uint* ids [[buffer(4)]], device bfloat* act [[buffer(5)]],
    constant Exl3EpiSwigluArgs& a [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pair = tg.y, base = tg.x * 128u;
  const device TfExl3Expert* d = (sg == 0u ? desc_g : desc_u) + ids[pair];
  const device float* sums = sg == 0u ? sums_g : sums_u;
  threadgroup float rot[2][128];
  float v[4];
  for (uint j = 0; j < 4; ++j) v[j] = sums[ulong(pair) * a.inter + base + lane + 32u * j];
  tf_exl3_hadamard(v, lane);
  for (uint j = 0; j < 4; ++j) {
    const uint n = base + lane + 32u * j;
    rot[sg][lane + 32u * j] = exl3_epi_term(v[j], d->sv, n, d->sv_signs, d->bias, d->has_bias);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = t; c < 128u; c += 64u) {
    const uint n = base + c;
    // The unfused chain stored bf16 gate/up before SwiGLU read them back.
    act[ulong(pair) * a.inter + n] =
        bfloat(exl3_epi_swiglu(float(bfloat(rot[0][c])), float(bfloat(rot[1][c])), a.gate_cap, a.up_cap));
  }
}

// Eight simdgroups per (row, 128-wide hidden tile).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_units_combine(
    device const float* sums [[buffer(0)]], const device TfExl3Expert* desc [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device float* gammas [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant Exl3EpiCombineArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = tg.x * 128u;
  const ulong routes = ulong(row) * a.topk;
  const uint order = simd_broadcast(lane == 0u ? exl3_epi_route_order(ids + routes, a.topk, a.experts) : 0u, 0u);
  threadgroup float prod[8][128];
  if (sg < a.topk) {
    const uint slot = (order >> (4u * sg)) & 0xfu;
    if (slot != 0xfu) {
      const ulong pair = routes + slot;
      const device TfExl3Expert* d = desc + ids[pair];
      float v[4];
      for (uint j = 0; j < 4; ++j) v[j] = sums[pair * a.hidden + base + lane + 32u * j];
      tf_exl3_hadamard(v, lane);
      const float w = gammas[pair];
      for (uint j = 0; j < 4; ++j) {
        const uint n = base + lane + 32u * j;
        const float o = exl3_epi_term(v[j], d->sv, n, d->sv_signs, d->bias, d->has_bias);
        prod[sg][lane + 32u * j] = float(bfloat(o)) * w; // contract(off): combine's own mul
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint rank = 0u; rank < a.topk && rank < 8u; ++rank) {
    const uint slot = (order >> (4u * rank)) & 0xfu;
    if (slot == 0xfu) break;
    for (uint j = 0; j < 4; ++j) acc[j] += prod[rank][lane + 32u * j];
  }
  for (uint j = 0; j < 4; ++j) out[ulong(row) * a.hidden + base + lane + 32u * j] = bfloat(acc[j]);
}
