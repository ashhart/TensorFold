// EXL3 prefill kernel (TF_INK_EXL3_PREFILL_W6): 8KB TG, trellis-prefetched unrolled NAX, 0-ULP 8-slice fold.
#if TF_INK_EXL3_PREFILL_W6

#define EXL3_W6_GU_ARG 0u
#define EXL3_W6_DOWN_ARG 4u
#define EXL3_W6_WORK_WORDS 8u
#define EXL3_W6_MAX_WORK 504u

#if defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 4u)
#define EXL3_W6_FAST 4
#elif defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 6u)
#define EXL3_W6_FAST 6
#elif defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 8u)
#define EXL3_W6_FAST 8
#endif

struct Exl3W6Raw { uint a0, a1, a2, c0, c1, c2; };

// Compact active experts into 128-pair (expert | tile<<8) work items and indirect dispatch args for gu and down.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_exl3_units_compact_w6(
    device const uint* counts [[buffer(0)]], device uint* meta [[buffer(1)]],
    constant Exl3CompactArgs& a [[buffer(2)]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint chunk = (a.experts + 31u) / 32u;
  const uint e0 = t * chunk;
  const uint e1 = min(e0 + chunk, a.experts);
  uint nt = 0u;
  for (uint e = e0; e < e1; ++e) nt += (counts[e] + 127u) >> 7;
  const uint base = simd_prefix_exclusive_sum(nt);
  const uint total = simd_sum(nt);
  if (t == 0u) {
    meta[EXL3_W6_GU_ARG] = a.gu_tiles;
    meta[EXL3_W6_GU_ARG + 1u] = total;
    meta[EXL3_W6_GU_ARG + 2u] = 1u;
    meta[EXL3_W6_DOWN_ARG] = a.down_tiles;
    meta[EXL3_W6_DOWN_ARG + 1u] = total;
    meta[EXL3_W6_DOWN_ARG + 2u] = 1u;
  }
  uint pos = base;
  for (uint e = e0; e < e1; ++e) {
    const uint tiles = (counts[e] + 127u) >> 7;
    for (uint ti = 0u; ti < tiles; ++ti) {
      if (pos < EXL3_W6_MAX_WORK) meta[EXL3_W6_WORK_WORDS + pos] = e | (ti << 8);
      ++pos;
    }
  }
}

inline void exl3_w6_store_wt(threadgroup half4* wt, uint wb, thread const half (&w)[16]) {
  wt[wb] = half4(w[0], w[1], w[2], w[3]);
  wt[wb + 32u] = half4(w[4], w[5], w[6], w[7]);
  wt[wb + 64u] = half4(w[8], w[9], w[10], w[11]);
  wt[wb + 96u] = half4(w[12], w[13], w[14], w[15]);
}

inline Exl3W6Raw exl3_w6_load4(device const uchar* r0, device const uchar* r1, uint s, uint s1) {
  device const uint* t0 = reinterpret_cast<const device uint*>(r0);
  device const uint* t1 = reinterpret_cast<const device uint*>(r1);
  return Exl3W6Raw{t0[s], t0[s1], 0u, t1[s], t1[s1], 0u};
}

inline Exl3W6Raw exl3_w6_load6(device const uchar* r0, device const uchar* r1, uint s, uint s1, uint s2, bool b16) {
  device const uint* t0 = reinterpret_cast<const device uint*>(r0);
  device const uint* t1 = reinterpret_cast<const device uint*>(r1);
  return Exl3W6Raw{t0[s], t0[s1], b16 ? t0[s2] : 0u, t1[s], t1[s1], b16 ? t1[s2] : 0u};
}

inline Exl3W6Raw exl3_w6_load8(device const uchar* r0, device const uchar* r1, uint s, uint s1, uint s2) {
  device const uint* t0 = reinterpret_cast<const device uint*>(r0);
  device const uint* t1 = reinterpret_cast<const device uint*>(r1);
  return Exl3W6Raw{t0[s], t0[s1], t0[s2], t1[s], t1[s1], t1[s2]};
}

// Pure 32-bit funnel decode for halves=4 from prefetched words (bit-identical to tf_exl3_mapped_state_u32).
inline void exl3_w6_dec4(uint cb, device const half* lut, Exl3W6Raw r, uint sr, thread half (&w)[16]) {
  const uint ph = ((r.a0 << 16u) | (r.a1 >> 16u)) >> sr, pl = r.a1 >> sr;
  const uint qh = ((r.c0 << 16u) | (r.c1 >> 16u)) >> sr, ql = r.c1 >> sr;
  w[0] = exl3_lutv(lut, cb, uint(ushort(ph >> 10u))); w[8] = exl3_lutv(lut, cb, uint(ushort(qh >> 10u)));
  w[1] = exl3_lutv(lut, cb, uint(ushort(ph >> 8u)));  w[9] = exl3_lutv(lut, cb, uint(ushort(qh >> 8u)));
  w[2] = exl3_lutv(lut, cb, uint(ushort(pl >> 10u))); w[10] = exl3_lutv(lut, cb, uint(ushort(ql >> 10u)));
  w[3] = exl3_lutv(lut, cb, uint(ushort(pl >> 8u)));  w[11] = exl3_lutv(lut, cb, uint(ushort(ql >> 8u)));
  w[4] = exl3_lutv(lut, cb, uint(ushort(ph >> 2u)));  w[12] = exl3_lutv(lut, cb, uint(ushort(qh >> 2u)));
  w[5] = exl3_lutv(lut, cb, uint(ushort(ph)));        w[13] = exl3_lutv(lut, cb, uint(ushort(qh)));
  w[6] = exl3_lutv(lut, cb, uint(ushort(pl >> 2u)));  w[14] = exl3_lutv(lut, cb, uint(ushort(ql >> 2u)));
  w[7] = exl3_lutv(lut, cb, uint(ushort(pl)));        w[15] = exl3_lutv(lut, cb, uint(ushort(ql)));
}

// Pure 32-bit funnel decode for halves=6 from prefetched words (bit-identical to tf_exl3_mapped_state_u32).
inline void exl3_w6_dec6(uint cb, device const half* lut, Exl3W6Raw r, bool b16, uint sr6, thread half (&w)[16]) {
  uint pm0 = r.a0, pm1 = r.a1, qm0 = r.c0, qm1 = r.c1;
  if (b16) {
    pm0 = (r.a0 << 16u) | (r.a1 >> 16u); pm1 = (r.a1 << 16u) | (r.a2 >> 16u);
    qm0 = (r.c0 << 16u) | (r.c1 >> 16u); qm1 = (r.c1 << 16u) | (r.c2 >> 16u);
  }
  const uint pu0 = pm0 >> sr6, qu0 = qm0 >> sr6;
  const uint pu1 = ((pm0 << 14u) | (pm1 >> 18u)) >> sr6, qu1 = ((qm0 << 14u) | (qm1 >> 18u)) >> sr6;
  const uint pu2 = ((pm0 << 20u) | (pm1 >> 12u)) >> sr6, qu2 = ((qm0 << 20u) | (qm1 >> 12u)) >> sr6;
  const uint pu3 = pm1 >> sr6, qu3 = qm1 >> sr6;
  w[0] = exl3_lutv(lut, cb, uint(ushort(pu0 >> 7u))); w[8] = exl3_lutv(lut, cb, uint(ushort(qu0 >> 7u)));
  w[1] = exl3_lutv(lut, cb, uint(ushort(pu0 >> 4u))); w[9] = exl3_lutv(lut, cb, uint(ushort(qu0 >> 4u)));
  w[2] = exl3_lutv(lut, cb, uint(ushort(pu2 >> 3u))); w[10] = exl3_lutv(lut, cb, uint(ushort(qu2 >> 3u)));
  w[3] = exl3_lutv(lut, cb, uint(ushort(pu2)));       w[11] = exl3_lutv(lut, cb, uint(ushort(qu2)));
  w[4] = exl3_lutv(lut, cb, uint(ushort(pu1 >> 9u))); w[12] = exl3_lutv(lut, cb, uint(ushort(qu1 >> 9u)));
  w[5] = exl3_lutv(lut, cb, uint(ushort(pu1 >> 6u))); w[13] = exl3_lutv(lut, cb, uint(ushort(qu1 >> 6u)));
  w[6] = exl3_lutv(lut, cb, uint(ushort(pu3 >> 3u))); w[14] = exl3_lutv(lut, cb, uint(ushort(qu3 >> 3u)));
  w[7] = exl3_lutv(lut, cb, uint(ushort(pu3)));       w[15] = exl3_lutv(lut, cb, uint(ushort(qu3)));
}

// Pure 32-bit funnel decode for halves=8 from prefetched words (bit-identical to tf_exl3_mapped_state_u32).
inline void exl3_w6_dec8(uint cb, device const half* lut, Exl3W6Raw r, uint sr, thread half (&w)[16]) {
  const uint p0h = ((r.a0 << 16u) | (r.a1 >> 16u)) >> sr, p0l = r.a1 >> sr;
  const uint p1h = ((r.a1 << 16u) | (r.a2 >> 16u)) >> sr, p1l = r.a2 >> sr;
  const uint q0h = ((r.c0 << 16u) | (r.c1 >> 16u)) >> sr, q0l = r.c1 >> sr;
  const uint q1h = ((r.c1 << 16u) | (r.c2 >> 16u)) >> sr, q1l = r.c2 >> sr;
  w[0] = exl3_lutv(lut, cb, uint(ushort(p0h >> 4u))); w[8] = exl3_lutv(lut, cb, uint(ushort(q0h >> 4u)));
  w[1] = exl3_lutv(lut, cb, uint(ushort(p0h)));       w[9] = exl3_lutv(lut, cb, uint(ushort(q0h)));
  w[2] = exl3_lutv(lut, cb, uint(ushort(p1h >> 4u))); w[10] = exl3_lutv(lut, cb, uint(ushort(q1h >> 4u)));
  w[3] = exl3_lutv(lut, cb, uint(ushort(p1h)));       w[11] = exl3_lutv(lut, cb, uint(ushort(q1h)));
  w[4] = exl3_lutv(lut, cb, uint(ushort(p0l >> 4u))); w[12] = exl3_lutv(lut, cb, uint(ushort(q0l >> 4u)));
  w[5] = exl3_lutv(lut, cb, uint(ushort(p0l)));       w[13] = exl3_lutv(lut, cb, uint(ushort(q0l)));
  w[6] = exl3_lutv(lut, cb, uint(ushort(p1l >> 4u))); w[14] = exl3_lutv(lut, cb, uint(ushort(q1l >> 4u)));
  w[7] = exl3_lutv(lut, cb, uint(ushort(p1l)));       w[15] = exl3_lutv(lut, cb, uint(ushort(q1l)));
}

inline void exl3_w6_reduce8(threadgroup float* part, uint pair, bool live, uint w0, uint hx,
                            uint sg, uint lane, device float* sums, uint n) {
  if (live) {
    float v = part[sg * 32u + lane];
    for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
    sums[ulong(pair) * n + w0 + 16u * (sg >> 2) + hx + (sg & 3u)] = v;
  }
}

// Split-M 32-col EXL3 prefill kernel: 8KB TG, trellis-prefetched unrolled NAX, hoisted slice/live checks.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_prefill_w6(
    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]],
    const device TfExl3Expert* descriptors [[buffer(2)]],
    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]],
    device const uint* work [[buffer(5)]], device float* sums [[buffer(6)]],
    constant Exl3UnitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup half4 wt[1024];
  const uint experts_n = a.experts & 0xffffu;
  const uint x_div = a.experts >> 16;
  const uint entry = work[tg.y];
  const uint expert = entry & 0xffu;
  const uint g0 = (entry >> 8) * 128u;
  if (expert >= experts_n) return;
  const uint w0 = 32u * tg.x;
  const uint count = counts[expert];
  if (g0 >= count || w0 >= a.n) return;
  const uint rem = min(128u, count - g0);
  const uint K = a.k;
  const uint steps = K / 128u;
  const uint nblk = 8u * steps;
  device const TfExl3Expert* d = descriptors + expert;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const uint tn0 = w0 / 16u;
#ifdef TF_INK_UNITS_CODEBOOK
  const uint cb = 0u;
#else
  const uint cb = d->codebook * 65536u;
#endif
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const ulong mbase = ulong(expert) * a.cap;
#if defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 4)
  const uint s = (2u * hy + (lane & 1u) + 15u) & 15u;
  const uint s1 = (s + 1u) & 15u;
  const uint sr = (lane & 8u) ? 0u : 4u;
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 6)
  const uint s = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
  const uint s1 = s == 23u ? 0u : s + 1u;
  const uint s2 = s1 == 23u ? 0u : s1 + 1u;
  const bool b16 = (lane & 1u) == 0u;
  const uint sr6 = (lane & 8u) ? 0u : 6u;
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 8)
  const uint s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  const uint s1 = (s + 1u) & 31u;
  const uint s2 = (s + 2u) & 31u;
  const uint sr = (lane & 8u) ? 0u : 8u;
#else
#ifdef TF_INK_UNITS_HALVES
  const uint h_w6 = TF_INK_UNITS_HALVES;
#else
  const uint h_w6 = d->halves;
#endif
  const uint s4 = (2u * hy + (lane & 1u) + 15u) & 15u, s4_1 = (s4 + 1u) & 15u;
  const uint sr4 = (lane & 8u) ? 0u : 4u;
  const uint s6 = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
  const uint s6_1 = s6 == 23u ? 0u : s6 + 1u, s6_2 = s6_1 == 23u ? 0u : s6_1 + 1u;
  const bool b16 = (lane & 1u) == 0u;
  const uint sr6 = (lane & 8u) ? 0u : 6u;
  const uint s8 = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  const uint s8_1 = (s8 + 1u) & 31u, s8_2 = (s8 + 2u) & 31u;
  const uint sr8 = (lane & 8u) ? 0u : 8u;
  uint maps[8];
  if (h_w6 != 4u && h_w6 != 6u && h_w6 != 8u) exl3_units_maps(h_w6, ushort(lane), &maps[0]);
#endif
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  const half4 z = half4(half(0.0));

  if (rem <= 32u) {
    threadgroup float* part = reinterpret_cast<threadgroup float*>(wt);
    const uint m0 = g0 + hy, m1 = g0 + hy + 8u;
    const bool live0 = m0 < count, live1 = m1 < count;
    const uint p0 = live0 ? members[mbase + m0] : 0u;
    const uint p1 = live1 ? members[mbase + m1] : 0u;
    const ulong k_off = ulong(sg * steps) * 16u + hx;
    device const half* x0 = X + ulong(exl3_x_row(p0, x_div)) * K + k_off;
    device const half* x1 = X + ulong(exl3_x_row(p1, x_div)) * K + k_off;
    device const uchar* r0 = d->trellis + ulong(sg * steps) * ks + ulong(tn0) * ns;
    device const uchar* r1 = r0 + ns;
    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                               metal::remove_addrspace_t<decltype(right)>, float>();
    TF_UNROLL
    for (short e = 0; e < 16; ++e) acc0[e] = 0.0f;
#if defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 4)
    Exl3W6Raw cur = exl3_w6_load4(r0, r1, s, s1);
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 6)
    Exl3W6Raw cur = exl3_w6_load6(r0, r1, s, s1, s2, b16);
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 8)
    Exl3W6Raw cur = exl3_w6_load8(r0, r1, s, s1, s2);
#endif
    if (rem <= 16u) {
      for (uint c = 0u; c < steps; ++c) {
        half w[16];
#if defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 4)
        exl3_w6_dec4(cb, lut, cur, sr, w);
        r0 += ks; r1 += ks;
        if (c + 1u < steps) cur = exl3_w6_load4(r0, r1, s, s1);
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 6)
        exl3_w6_dec6(cb, lut, cur, b16, sr6, w);
        r0 += ks; r1 += ks;
        if (c + 1u < steps) cur = exl3_w6_load6(r0, r1, s, s1, s2, b16);
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 8)
        exl3_w6_dec8(cb, lut, cur, sr, w);
        r0 += ks; r1 += ks;
        if (c + 1u < steps) cur = exl3_w6_load8(r0, r1, s, s1, s2);
#else
        device const uint* t0 = reinterpret_cast<const device uint*>(r0);
        device const uint* t1 = reinterpret_cast<const device uint*>(r1);
        r0 += ks; r1 += ks;
        if (h_w6 == 4u) exl3_w6_dec4(cb, lut, Exl3W6Raw{t0[s4], t0[s4_1], 0u, t1[s4], t1[s4_1], 0u}, sr4, w);
        else if (h_w6 == 6u) exl3_w6_dec6(cb, lut, Exl3W6Raw{t0[s6], t0[s6_1], b16 ? t0[s6_2] : 0u, t1[s6], t1[s6_1], b16 ? t1[s6_2] : 0u}, b16, sr6, w);
        else if (h_w6 == 8u) exl3_w6_dec8(cb, lut, Exl3W6Raw{t0[s8], t0[s8_1], t0[s8_2], t1[s8], t1[s8_1], t1[s8_2]}, sr8, w);
        else {
          tfp::frag<half> fb0, fb1;
          exl3_units_decode(cb, lut, t0, t1, &maps[0], fb0, fb1);
          TF_UNROLL for (short e = 0; e < 8; ++e) { w[e] = fb0[e]; w[8 + e] = fb1[e]; }
        }
#endif
        TF_UNROLL for (short e = 0; e < 16; ++e) right[e] = w[e];
        const half4 lx0 = live0 ? *(device const half4*)x0 : z;
        const half4 lx1 = live1 ? *(device const half4*)x1 : z;
        x0 += 16u; x1 += 16u;
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        op.run(left, right, acc0);
      }
      const uint pb = sg * 8u;
      TF_UNROLL for (uint e = 0u; e < 4u; ++e) {
        part[(pb + e) * 32u + lane] = acc0[e];
        part[(pb + 4u + e) * 32u + lane] = acc0[8u + e];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      exl3_w6_reduce8(part, p0, live0, w0, hx, sg, lane, sums, a.n);
      if (g0 + 8u < count) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TF_UNROLL for (uint e = 0u; e < 4u; ++e) {
          part[(pb + e) * 32u + lane] = acc0[4u + e];
          part[(pb + 4u + e) * 32u + lane] = acc0[12u + e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        exl3_w6_reduce8(part, p1, live1, w0, hx, sg, lane, sums, a.n);
      }
      return;
    }
    const uint m2 = g0 + 16u + hy, m3 = g0 + 16u + hy + 8u;
    const bool live2 = m2 < count, live3 = m3 < count;
    const uint p2 = live2 ? members[mbase + m2] : 0u;
    const uint p3 = live3 ? members[mbase + m3] : 0u;
    device const half* x2 = X + ulong(exl3_x_row(p2, x_div)) * K + k_off;
    device const half* x3 = X + ulong(exl3_x_row(p3, x_div)) * K + k_off;
    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                               metal::remove_addrspace_t<decltype(right)>, float>();
    TF_UNROLL for (short e = 0; e < 16; ++e) acc1[e] = 0.0f;
    for (uint c = 0u; c < steps; ++c) {
      half w[16];
#if defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 4)
      exl3_w6_dec4(cb, lut, cur, sr, w);
      r0 += ks; r1 += ks;
      if (c + 1u < steps) cur = exl3_w6_load4(r0, r1, s, s1);
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 6)
      exl3_w6_dec6(cb, lut, cur, b16, sr6, w);
      r0 += ks; r1 += ks;
      if (c + 1u < steps) cur = exl3_w6_load6(r0, r1, s, s1, s2, b16);
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 8)
      exl3_w6_dec8(cb, lut, cur, sr, w);
      r0 += ks; r1 += ks;
      if (c + 1u < steps) cur = exl3_w6_load8(r0, r1, s, s1, s2);
#else
      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
      r0 += ks; r1 += ks;
      if (h_w6 == 4u) exl3_w6_dec4(cb, lut, Exl3W6Raw{t0[s4], t0[s4_1], 0u, t1[s4], t1[s4_1], 0u}, sr4, w);
      else if (h_w6 == 6u) exl3_w6_dec6(cb, lut, Exl3W6Raw{t0[s6], t0[s6_1], b16 ? t0[s6_2] : 0u, t1[s6], t1[s6_1], b16 ? t1[s6_2] : 0u}, b16, sr6, w);
      else if (h_w6 == 8u) exl3_w6_dec8(cb, lut, Exl3W6Raw{t0[s8], t0[s8_1], t0[s8_2], t1[s8], t1[s8_1], t1[s8_2]}, sr8, w);
      else {
        tfp::frag<half> fb0, fb1;
        exl3_units_decode(cb, lut, t0, t1, &maps[0], fb0, fb1);
        TF_UNROLL for (short e = 0; e < 8; ++e) { w[e] = fb0[e]; w[8 + e] = fb1[e]; }
      }
#endif
      TF_UNROLL for (short e = 0; e < 16; ++e) right[e] = w[e];
      const half4 lx0 = *(device const half4*)x0;
      const half4 lx1 = *(device const half4*)x1;
      x0 += 16u; x1 += 16u;
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
      op.run(left, right, acc0);
      const half4 lx2 = live2 ? *(device const half4*)x2 : z;
      const half4 lx3 = live3 ? *(device const half4*)x3 : z;
      x2 += 16u; x3 += 16u;
      left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
      left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
      op.run(left, right, acc1);
    }
    const uint pb = sg * 8u;
    TF_UNROLL for (uint e = 0u; e < 4u; ++e) {
      part[(pb + e) * 32u + lane] = acc0[e];
      part[(pb + 4u + e) * 32u + lane] = acc0[8u + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    exl3_w6_reduce8(part, p0, live0, w0, hx, sg, lane, sums, a.n);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL for (uint e = 0u; e < 4u; ++e) {
      part[(pb + e) * 32u + lane] = acc0[4u + e];
      part[(pb + 4u + e) * 32u + lane] = acc0[12u + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    exl3_w6_reduce8(part, p1, live1, w0, hx, sg, lane, sums, a.n);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL for (uint e = 0u; e < 4u; ++e) {
      part[(pb + e) * 32u + lane] = acc1[e];
      part[(pb + 4u + e) * 32u + lane] = acc1[8u + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    exl3_w6_reduce8(part, p2, live2, w0, hx, sg, lane, sums, a.n);
    if (g0 + 24u < count) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      TF_UNROLL for (uint e = 0u; e < 4u; ++e) {
        part[(pb + e) * 32u + lane] = acc1[4u + e];
        part[(pb + 4u + e) * 32u + lane] = acc1[12u + e];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      exl3_w6_reduce8(part, p3, live3, w0, hx, sg, lane, sums, a.n);
    }
    return;
  }

  const uint band = g0 + 16u * sg;
  const bool mine = band < count;
  const uint m0 = band + hy, m1 = band + hy + 8u;
  const bool live0 = m0 < count, live1 = m1 < count;
  const bool full_band = (band + 16u <= count);
  const uint p0 = live0 ? members[mbase + m0] : 0u;
  const uint p1 = live1 ? members[mbase + m1] : 0u;
  device const half* x0 = X + ulong(exl3_x_row(p0, x_div)) * K + hx;
  device const half* x1 = X + ulong(exl3_x_row(p1, x_div)) * K + hx;
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  float tot[16];
  TF_UNROLL for (short e = 0; e < 16; ++e) { acc[e] = 0.0f; tot[e] = 0.0f; }
  device const uchar* r0 = d->trellis + ulong(sg) * ks + ulong(tn0) * ns;
  device const uchar* r1 = r0 + ns;
  const ulong step8 = 8ul * ks;
  const uint wb_dec = (sg * 4u) * 32u + lane;
#if defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 4)
  Exl3W6Raw cur = exl3_w6_load4(r0, r1, s, s1);
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 6)
  Exl3W6Raw cur = exl3_w6_load6(r0, r1, s, s1, s2, b16);
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 8)
  Exl3W6Raw cur = exl3_w6_load8(r0, r1, s, s1, s2);
#endif
  uint slice_end = steps;
  for (uint c0 = 0u; c0 < nblk; c0 += 8u) {
    half w[16];
#if defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 4)
    exl3_w6_dec4(cb, lut, cur, sr, w);
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 6)
    exl3_w6_dec6(cb, lut, cur, b16, sr6, w);
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 8)
    exl3_w6_dec8(cb, lut, cur, sr, w);
#else
    device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    if (h_w6 == 4u) exl3_w6_dec4(cb, lut, Exl3W6Raw{t0[s4], t0[s4_1], 0u, t1[s4], t1[s4_1], 0u}, sr4, w);
    else if (h_w6 == 6u) exl3_w6_dec6(cb, lut, Exl3W6Raw{t0[s6], t0[s6_1], b16 ? t0[s6_2] : 0u, t1[s6], t1[s6_1], b16 ? t1[s6_2] : 0u}, b16, sr6, w);
    else if (h_w6 == 8u) exl3_w6_dec8(cb, lut, Exl3W6Raw{t0[s8], t0[s8_1], t0[s8_2], t1[s8], t1[s8_1], t1[s8_2]}, sr8, w);
    else {
      tfp::frag<half> fb0, fb1;
      exl3_units_decode(cb, lut, t0, t1, &maps[0], fb0, fb1);
      TF_UNROLL for (short e = 0; e < 8; ++e) { w[e] = fb0[e]; w[8 + e] = fb1[e]; }
    }
#endif
    r0 += step8;
    r1 += step8;
    exl3_w6_store_wt(wt, wb_dec, w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 4)
    if (c0 + 8u < nblk) cur = exl3_w6_load4(r0, r1, s, s1);
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 6)
    if (c0 + 8u < nblk) cur = exl3_w6_load6(r0, r1, s, s1, s2, b16);
#elif defined(EXL3_W6_FAST) && (EXL3_W6_FAST == 8)
    if (c0 + 8u < nblk) cur = exl3_w6_load8(r0, r1, s, s1, s2);
#endif
    if (mine) {
      if (c0 + 8u < slice_end) {
        if (full_band) {
          TF_UNROLL
          for (uint i = 0u; i < 8u; ++i) {
            const uint wb = (i * 4u) * 32u + lane;
            const half4 v0 = wt[wb], v1 = wt[wb + 32u], v2 = wt[wb + 64u], v3 = wt[wb + 96u];
            right[0] = v0[0]; right[1] = v0[1]; right[2] = v0[2]; right[3] = v0[3];
            right[4] = v1[0]; right[5] = v1[1]; right[6] = v1[2]; right[7] = v1[3];
            right[8] = v2[0]; right[9] = v2[1]; right[10] = v2[2]; right[11] = v2[3];
            right[12] = v3[0]; right[13] = v3[1]; right[14] = v3[2]; right[15] = v3[3];
            const half4 lx0 = *(device const half4*)(x0 + 16u * i);
            const half4 lx1 = *(device const half4*)(x1 + 16u * i);
            left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
            left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
            op.run(left, right, acc);
          }
        } else {
          TF_UNROLL
          for (uint i = 0u; i < 8u; ++i) {
            const uint wb = (i * 4u) * 32u + lane;
            const half4 v0 = wt[wb], v1 = wt[wb + 32u], v2 = wt[wb + 64u], v3 = wt[wb + 96u];
            right[0] = v0[0]; right[1] = v0[1]; right[2] = v0[2]; right[3] = v0[3];
            right[4] = v1[0]; right[5] = v1[1]; right[6] = v1[2]; right[7] = v1[3];
            right[8] = v2[0]; right[9] = v2[1]; right[10] = v2[2]; right[11] = v2[3];
            right[12] = v3[0]; right[13] = v3[1]; right[14] = v3[2]; right[15] = v3[3];
            const half4 lx0 = live0 ? *(device const half4*)(x0 + 16u * i) : z;
            const half4 lx1 = live1 ? *(device const half4*)(x1 + 16u * i) : z;
            left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
            left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
            op.run(left, right, acc);
          }
        }
      } else {
        TF_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
          const uint wb = (i * 4u) * 32u + lane;
          const half4 v0 = wt[wb], v1 = wt[wb + 32u], v2 = wt[wb + 64u], v3 = wt[wb + 96u];
          right[0] = v0[0]; right[1] = v0[1]; right[2] = v0[2]; right[3] = v0[3];
          right[4] = v1[0]; right[5] = v1[1]; right[6] = v1[2]; right[7] = v1[3];
          right[8] = v2[0]; right[9] = v2[1]; right[10] = v2[2]; right[11] = v2[3];
          right[12] = v3[0]; right[13] = v3[1]; right[14] = v3[2]; right[15] = v3[3];
          const half4 lx0 = live0 ? *(device const half4*)(x0 + 16u * i) : z;
          const half4 lx1 = live1 ? *(device const half4*)(x1 + 16u * i) : z;
          left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
          left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
          op.run(left, right, acc);
          if (c0 + i + 1u == slice_end) {
            if (slice_end == steps) {
              TF_UNROLL for (short e = 0; e < 16; ++e) { tot[e] = acc[e]; acc[e] = 0.0f; }
            } else {
              TF_UNROLL for (short e = 0; e < 16; ++e) { tot[e] += acc[e]; acc[e] = 0.0f; }
            }
            slice_end += steps;
          }
        }
      }
      x0 += 128u;
      x1 += 128u;
    }
    if (c0 + 8u < nblk) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (live0) {
    device float* d0 = sums + ulong(p0) * a.n + w0 + hx;
    *(device float4*)d0 = float4(tot[0], tot[1], tot[2], tot[3]);
    *(device float4*)(d0 + 16u) = float4(tot[8], tot[9], tot[10], tot[11]);
  }
  if (live1) {
    device float* d1 = sums + ulong(p1) * a.n + w0 + hx;
    *(device float4*)d1 = float4(tot[4], tot[5], tot[6], tot[7]);
    *(device float4*)(d1 + 16u) = float4(tot[12], tot[13], tot[14], tot[15]);
  }
}

#undef EXL3_W6_FAST
#endif
