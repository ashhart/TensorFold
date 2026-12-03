//! 2D-tiled M=128 double-buffered split-overlap EXL3 prefill NAX kernels (sorted-IO, exact 8-slice K-fold, 0-ULP).
#if TF_INK_EXL3_PREFILL_2D

constant constexpr uint EXL3_2D_OFFSETS_WORD = 1024u;
constant constexpr uint EXL3_2D_SWIGLU_ARG = 1152u;
constant constexpr uint EXL3_2D_WORK_WORDS = 8u;
constant constexpr uint EXL3_2D_MAX_WORK = 1016u;

#if defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 4u)
#define EXL3_2D_FAST 4
#elif defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 6u)
#define EXL3_2D_FAST 6
#elif defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 8u)
#define EXL3_2D_FAST 8
#endif

// Codebook 0/1 exponents stay in [12, 15], so half2 lane addition is 0-ULP exact vs FP32-rounded sum.
inline half exl3_2d_lutv(device const half* lut, uint cb, uint s) {
  (void)lut; (void)cb;
#ifdef TF_INK_UNITS_CODEBOOK
#if TF_INK_UNITS_CODEBOOK == 2u
  const uint x = s * 0x83DCD12Du;
  const uint h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
  return half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931)))));
#else
  uint x = s * (TF_INK_UNITS_CODEBOOK == 1u ? 0xCBAC1FEDu : 89226354u);
  if (TF_INK_UNITS_CODEBOOK == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
#endif
#else
  return lut[cb + s];
#endif
}

inline uint exl3_2d_exp_off(device const uint* work, uint expert) {
  return work[(EXL3_2D_OFFSETS_WORD - EXL3_2D_WORK_WORDS) + expert];
}

inline uint exl3_2d_x_row(device const uint* members, ulong mbase, uint m, uint exp_off, uint x_div, bool x_sorted) {
  if (x_sorted) return exp_off + m;
  return exl3_x_row(members[mbase + m], x_div);
}

inline uint exl3_2d_dst_row(uint m, uint exp_off) {
  return exp_off + m;
}

template <typename CT>
inline void exl3_2d_load_left(thread CT& left, half4 lx0, half4 lx1) {
  left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
  left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
}

template <typename CT>
inline void exl3_2d_load_right_arr(thread CT& right, thread const half (&w)[16]) {
  TF_UNROLL for (short e = 0; e < 16; ++e) right[e] = w[e];
}

template <typename CT>
inline void exl3_2d_load_right(thread CT& right, threadgroup const half4* wt, uint wb) {
  const half4 v0 = wt[wb], v1 = wt[wb + 32u], v2 = wt[wb + 64u], v3 = wt[wb + 96u];
  right[0] = v0[0]; right[1] = v0[1]; right[2] = v0[2]; right[3] = v0[3];
  right[4] = v1[0]; right[5] = v1[1]; right[6] = v1[2]; right[7] = v1[3];
  right[8] = v2[0]; right[9] = v2[1]; right[10] = v2[2]; right[11] = v2[3];
  right[12] = v3[0]; right[13] = v3[1]; right[14] = v3[2]; right[15] = v3[3];
}

inline void exl3_2d_store_wt1(threadgroup half4* wt, uint wb, thread const half (&w)[8]) {
  wt[wb] = half4(w[0], w[1], w[2], w[3]);
  wt[wb + 32u] = half4(w[4], w[5], w[6], w[7]);
}

struct Exl32dDec {
#if defined(EXL3_2D_FAST) && (EXL3_2D_FAST == 4)
  uint s, s1, sr;
#elif defined(EXL3_2D_FAST) && (EXL3_2D_FAST == 6)
  uint s, s1, s2, sr6;
  bool b16;
#elif defined(EXL3_2D_FAST) && (EXL3_2D_FAST == 8)
  uint s, s1, s2, sr;
#else
  uint h, s, s1, s2, sr, maps[8];
  bool b16;
#endif
};

struct Exl32dRaw1 {
  uint a0, a1, a2;
#if !defined(EXL3_2D_FAST)
  device const uint* ptr;
#endif
};

inline void exl3_2d_dec_init(thread Exl32dDec& d, uint halves, uint hy, uint lane) {
#if defined(EXL3_2D_FAST) && (EXL3_2D_FAST == 4)
  (void)halves;
  d.s = (2u * hy + (lane & 1u) + 15u) & 15u;
  d.s1 = (d.s + 1u) & 15u;
  d.sr = (lane & 8u) ? 0u : 4u;
#elif defined(EXL3_2D_FAST) && (EXL3_2D_FAST == 6)
  (void)halves;
  d.s = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
  d.s1 = d.s == 23u ? 0u : d.s + 1u;
  d.s2 = d.s1 == 23u ? 0u : d.s1 + 1u;
  d.b16 = (lane & 1u) == 0u;
  d.sr6 = (lane & 8u) ? 0u : 6u;
#elif defined(EXL3_2D_FAST) && (EXL3_2D_FAST == 8)
  (void)halves;
  d.s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  d.s1 = (d.s + 1u) & 31u;
  d.s2 = (d.s + 2u) & 31u;
  d.sr = (lane & 8u) ? 0u : 8u;
#else
#ifdef TF_INK_UNITS_HALVES
  d.h = TF_INK_UNITS_HALVES;
#else
  d.h = halves;
#endif
  d.b16 = (lane & 1u) == 0u;
  if (d.h == 4u) {
    d.s = (2u * hy + (lane & 1u) + 15u) & 15u;
    d.s1 = (d.s + 1u) & 15u;
    d.s2 = 0u;
    d.sr = (lane & 8u) ? 0u : 4u;
  } else if (d.h == 6u) {
    d.s = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
    d.s1 = d.s == 23u ? 0u : d.s + 1u;
    d.s2 = d.s1 == 23u ? 0u : d.s1 + 1u;
    d.sr = (lane & 8u) ? 0u : 6u;
  } else if (d.h == 8u) {
    d.s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
    d.s1 = (d.s + 1u) & 31u;
    d.s2 = (d.s + 2u) & 31u;
    d.sr = (lane & 8u) ? 0u : 8u;
  } else {
    d.s = 0u; d.s1 = 0u; d.s2 = 0u; d.sr = 0u;
    exl3_units_maps(d.h, ushort(lane), &d.maps[0]);
  }
#endif
}

inline void exl3_2d_unp4(uint cb, device const half* lut, uint a0, uint a1, uint sr, thread half (&w)[8]) {
  const uint ph = ((a0 << 16u) | (a1 >> 16u)) >> sr, pl = a1 >> sr;
  w[0] = exl3_2d_lutv(lut, cb, uint(ushort(ph >> 10u))); w[1] = exl3_2d_lutv(lut, cb, uint(ushort(ph >> 8u)));
  w[2] = exl3_2d_lutv(lut, cb, uint(ushort(pl >> 10u))); w[3] = exl3_2d_lutv(lut, cb, uint(ushort(pl >> 8u)));
  w[4] = exl3_2d_lutv(lut, cb, uint(ushort(ph >> 2u)));  w[5] = exl3_2d_lutv(lut, cb, uint(ushort(ph)));
  w[6] = exl3_2d_lutv(lut, cb, uint(ushort(pl >> 2u)));  w[7] = exl3_2d_lutv(lut, cb, uint(ushort(pl)));
}

#if !defined(EXL3_2D_FAST) || (EXL3_2D_FAST == 6)
inline void exl3_2d_unp6(uint cb, device const half* lut, uint a0, uint a1, uint a2,
                         bool b16, uint sr6, thread half (&w)[8]) {
  const uint pm0 = b16 ? ((a0 << 16u) | (a1 >> 16u)) : a0;
  const uint pm1 = b16 ? ((a1 << 16u) | (a2 >> 16u)) : a1;
  const uint pu0 = pm0 >> sr6, pu1 = ((pm0 << 14u) | (pm1 >> 18u)) >> sr6;
  const uint pu2 = ((pm0 << 20u) | (pm1 >> 12u)) >> sr6, pu3 = pm1 >> sr6;
  w[0] = exl3_2d_lutv(lut, cb, uint(ushort(pu0 >> 7u))); w[1] = exl3_2d_lutv(lut, cb, uint(ushort(pu0 >> 4u)));
  w[2] = exl3_2d_lutv(lut, cb, uint(ushort(pu2 >> 3u))); w[3] = exl3_2d_lutv(lut, cb, uint(ushort(pu2)));
  w[4] = exl3_2d_lutv(lut, cb, uint(ushort(pu1 >> 9u))); w[5] = exl3_2d_lutv(lut, cb, uint(ushort(pu1 >> 6u)));
  w[6] = exl3_2d_lutv(lut, cb, uint(ushort(pu3 >> 3u))); w[7] = exl3_2d_lutv(lut, cb, uint(ushort(pu3)));
}
#endif

#if !defined(EXL3_2D_FAST) || (EXL3_2D_FAST == 8)
inline void exl3_2d_unp8(uint cb, device const half* lut, uint a0, uint a1, uint a2,
                         uint sr, thread half (&w)[8]) {
  // Same funnel as exl3_w6_dec8: the lane's windows end 16 bits into a1 and a2, so splice on 16-bit boundaries.
  const uint p0h = ((a0 << 16u) | (a1 >> 16u)) >> sr, p0l = a1 >> sr;
  const uint p1h = ((a1 << 16u) | (a2 >> 16u)) >> sr, p1l = a2 >> sr;
  w[0] = exl3_2d_lutv(lut, cb, uint(ushort(p0h >> 4u))); w[1] = exl3_2d_lutv(lut, cb, uint(ushort(p0h)));
  w[2] = exl3_2d_lutv(lut, cb, uint(ushort(p1h >> 4u))); w[3] = exl3_2d_lutv(lut, cb, uint(ushort(p1h)));
  w[4] = exl3_2d_lutv(lut, cb, uint(ushort(p0l >> 4u))); w[5] = exl3_2d_lutv(lut, cb, uint(ushort(p0l)));
  w[6] = exl3_2d_lutv(lut, cb, uint(ushort(p1l >> 4u))); w[7] = exl3_2d_lutv(lut, cb, uint(ushort(p1l)));
}
#endif

inline void exl3_2d_pref1(thread const Exl32dDec& d, device const uint* t0, thread Exl32dRaw1& r) {
#if defined(EXL3_2D_FAST) && (EXL3_2D_FAST == 4)
  r.a0 = t0[d.s]; r.a1 = t0[d.s1]; r.a2 = 0u;
#elif defined(EXL3_2D_FAST) && (EXL3_2D_FAST == 6)
  r.a0 = t0[d.s]; r.a1 = t0[d.s1]; r.a2 = d.b16 ? t0[d.s2] : 0u;
#elif defined(EXL3_2D_FAST) && (EXL3_2D_FAST == 8)
  r.a0 = t0[d.s]; r.a1 = t0[d.s1]; r.a2 = t0[d.s2];
#else
  r.ptr = t0;
  if (d.h == 4u) { r.a0 = t0[d.s]; r.a1 = t0[d.s1]; r.a2 = 0u; }
  else if (d.h == 6u) { r.a0 = t0[d.s]; r.a1 = t0[d.s1]; r.a2 = d.b16 ? t0[d.s2] : 0u; }
  else if (d.h == 8u) { r.a0 = t0[d.s]; r.a1 = t0[d.s1]; r.a2 = t0[d.s2]; }
  else { r.a0 = 0u; r.a1 = 0u; r.a2 = 0u; }
#endif
}

inline void exl3_2d_unp1(thread const Exl32dDec& d, uint cb, device const half* lut,
                         const thread Exl32dRaw1& r, thread half (&w)[8]) {
#if defined(EXL3_2D_FAST) && (EXL3_2D_FAST == 4)
  exl3_2d_unp4(cb, lut, r.a0, r.a1, d.sr, w);
#elif defined(EXL3_2D_FAST) && (EXL3_2D_FAST == 6)
  exl3_2d_unp6(cb, lut, r.a0, r.a1, r.a2, d.b16, d.sr6, w);
#elif defined(EXL3_2D_FAST) && (EXL3_2D_FAST == 8)
  exl3_2d_unp8(cb, lut, r.a0, r.a1, r.a2, d.sr, w);
#else
  if (d.h == 4u) exl3_2d_unp4(cb, lut, r.a0, r.a1, d.sr, w);
  else if (d.h == 6u) exl3_2d_unp6(cb, lut, r.a0, r.a1, r.a2, d.b16, d.sr, w);
  else if (d.h == 8u) exl3_2d_unp8(cb, lut, r.a0, r.a1, r.a2, d.sr, w);
  else {
    tfp::frag<half> b0, b1;
    exl3_units_decode(cb, lut, r.ptr, r.ptr, &d.maps[0], b0, b1);
    TF_UNROLL for (short e = 0; e < 8; ++e) w[e] = b0[e];
  }
#endif
}

inline void exl3_2d_decode(thread const Exl32dDec& d, uint cb, device const half* lut,
                           device const uint* t0, device const uint* t1, thread half (&w)[16]) {
  Exl32dRaw1 r0, r1;
  half w0[8], w1[8];
  exl3_2d_pref1(d, t0, r0);
  exl3_2d_pref1(d, t1, r1);
  exl3_2d_unp1(d, cb, lut, r0, w0);
  exl3_2d_unp1(d, cb, lut, r1, w1);
  TF_UNROLL for (short e = 0; e < 8; ++e) { w[e] = w0[e]; w[8 + e] = w1[e]; }
}

template <typename CT>
inline void exl3_2d_fold_slice32(thread CT& tot, thread CT& acc, thread bool& first_slice) {
  if (first_slice) {
    TF_UNROLL for (short e = 0; e < 16; ++e) { tot[e] = acc[e]; acc[e] = 0.0f; }
    first_slice = false;
  } else {
    TF_UNROLL for (short e = 0; e < 16; ++e) { tot[e] += acc[e]; acc[e] = 0.0f; }
  }
}

inline void exl3_2d_splitk_reduce8(threadgroup const float* part, uint exp_off, uint row_base, uint n_rows,
                                   uint col0, uint sg, uint lane, device float* sums, uint n) {
  if (sg < n_rows) {
    const uint dst = exl3_2d_dst_row(row_base + sg, exp_off);
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
    sums[ulong(dst) * n + col0 + lane] = v;
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_exl3_units_compact_2d_m128(
    device const uint* counts [[buffer(0)]], device uint* meta [[buffer(1)]],
    constant Exl3CompactArgs& a [[buffer(2)]], uint lane [[thread_index_in_simdgroup]]) {
  if (lane != 0u) return;
  uint n = 0u, off = 0u;
  for (uint e = 0u; e < a.experts; ++e) {
    const uint c = counts[e];
    meta[EXL3_2D_OFFSETS_WORD + e] = off;
    off += c;
    const uint tiles = (c + 127u) >> 7;
    for (uint g = 0u; g < tiles && n < EXL3_2D_MAX_WORK; ++g) meta[EXL3_2D_WORK_WORDS + n++] = e | (g << 8);
  }
  meta[0] = a.gu_tiles; meta[1] = n; meta[2] = 1u; meta[3] = 0u;
  meta[4] = a.down_tiles; meta[5] = n; meta[6] = 1u; meta[7] = 0u;
  meta[EXL3_2D_SWIGLU_ARG] = a.gu_tiles >> 1u;
  meta[EXL3_2D_SWIGLU_ARG + 1u] = n;
  meta[EXL3_2D_SWIGLU_ARG + 2u] = 1u;
  meta[EXL3_2D_SWIGLU_ARG + 3u] = 0u;
}

// 8KB-TG 256-thr double-buffered split-overlap M=128xN=32 (down_proj): 32 float accs/lane, exact Split-K<=16, 0-ULP.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_prefill_2d_m128_n32(
    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]],
    const device TfExl3Expert* descriptors [[buffer(2)]],
    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]],
    device const uint* work [[buffer(5)]], device float* sums [[buffer(6)]],
    constant Exl3UnitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half4 wt[1024];
  const uint experts_n = a.experts & 0xffffu, x_div = a.experts >> 16;
  const bool x_sorted = (x_div & 0x8000u) != 0u;
  const uint entry = work[tg.y], expert = entry & 0xffu, g0 = (entry >> 8) * 128u;
  if (expert >= experts_n) return;
  const uint w0 = 32u * tg.x, count = counts[expert];
  if (g0 >= count || w0 >= a.n) return;
  const uint exp_off = exl3_2d_exp_off(work, expert), rem = min(128u, count - g0);
  const uint K = a.k, steps = K / 128u, nblk = 8u * steps;
  device const TfExl3Expert* d = descriptors + expert;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride, mbase = ulong(expert) * a.cap;
#ifdef TF_INK_UNITS_CODEBOOK
  const uint cb = 0u;
#else
  const uint cb = d->codebook << 16;
#endif
  const uint tn0 = w0 / 16u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  Exl32dDec dec;
  exl3_2d_dec_init(dec, d->halves, hy, lane);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  const half4 z = half4(half(0.0));

  if (rem <= 16u) {
    const uint m0 = g0 + hy, m1 = m0 + 8u;
    const bool live0 = m0 < count, live1 = m1 < count;
    const uint k_sg = sg * steps;
    const ulong xr0 = live0 ? ulong(exl3_2d_x_row(members, mbase, m0, exp_off, x_div, x_sorted)) * K : 0ul;
    const ulong xr1 = live1 ? ulong(exl3_2d_x_row(members, mbase, m1, exp_off, x_div, x_sorted)) * K : 0ul;
    device const half* x0 = X + xr0 + hx + 16u * k_sg;
    device const half* x1 = X + xr1 + hx + 16u * k_sg;
    device const uchar* r0 = d->trellis + ulong(k_sg) * ks + ulong(tn0) * ns;
    for (uint step = 0u; step < steps; ++step) {
      half w[16];
      exl3_2d_decode(dec, cb, lut, reinterpret_cast<const device uint*>(r0),
                     reinterpret_cast<const device uint*>(r0 + ns), w);
      r0 += ks;
      exl3_2d_load_left(left, live0 ? *(device const half4*)x0 : z, live1 ? *(device const half4*)x1 : z);
      x0 += 16u; x1 += 16u;
      exl3_2d_load_right_arr(right, w);
      op.run(left, right, acc);
    }
    threadgroup float* part = reinterpret_cast<threadgroup float*>(wt);
    if (live0) {
      const uint base = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL for (short e = 0; e < 4; ++e) { part[base + uint(e)] = acc[e]; part[base + 16u + uint(e)] = acc[8 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    exl3_2d_splitk_reduce8(part, exp_off, g0, min(8u, rem), w0, sg, lane, sums, a.n);
    if (rem > 8u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live1) {
        const uint base = (sg * 8u + hy) * 32u + hx;
        TF_UNROLL for (short e = 0; e < 4; ++e) {
          part[base + uint(e)] = acc[4 + e];
          part[base + 16u + uint(e)] = acc[12 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      exl3_2d_splitk_reduce8(part, exp_off, g0 + 8u, rem - 8u, w0, sg, lane, sums, a.n);
    }
    return;
  }

  auto tot = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL for (short e = 0; e < 16; ++e) tot[e] = 0.0f;

  const uint m_base = g0 + sg * 16u;
  const bool mine = m_base < count;
  const uint m0 = m_base + hy, m1 = m0 + 8u;
  const bool live0 = m0 < count, live1 = m1 < count;
  const ulong xr0 = live0 ? ulong(exl3_2d_x_row(members, mbase, m0, exp_off, x_div, x_sorted)) * K : 0ul;
  const ulong xr1 = live1 ? ulong(exl3_2d_x_row(members, mbase, m1, exp_off, x_div, x_sorted)) * K : 0ul;
  device const half* px0 = X + xr0 + hx;
  device const half* px1 = X + xr1 + hx;

  const uint sg_k = sg >> 1, sg_h16 = sg & 1u;
  const uint wb_dec = sg_k * 128u + sg_h16 * 64u + lane;
  const ulong step4 = 4ul * ks;
  device const uchar* r0 = d->trellis + ulong(sg_k) * ks + ulong(tn0 + sg_h16) * ns;
  bool first_slice = true;
  uint slice_end = steps;
  {
    Exl32dRaw1 raw;
    half w[8];
    exl3_2d_pref1(dec, reinterpret_cast<const device uint*>(r0), raw);
    r0 += step4;
    exl3_2d_unp1(dec, cb, lut, raw, w);
    exl3_2d_store_wt1(wt, wb_dec, w);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint c0 = 0u; c0 < nblk; c0 += 4u) {
    const uint cur = (c0 >> 2) & 1u, nxt = cur ^ 1u;
    const bool has_next = (c0 + 4u < nblk);
    Exl32dRaw1 raw_n;
    if (has_next) {
      exl3_2d_pref1(dec, reinterpret_cast<const device uint*>(r0), raw_n);
      r0 += step4;
    }
    threadgroup const half4* wtc = wt + cur * 512u;
    if (slice_end > c0 + 4u) {
      if (mine) {
        TF_UNROLL for (uint i = 0u; i < 2u; ++i) {
          exl3_2d_load_left(left, live0 ? *(device const half4*)px0 : z, live1 ? *(device const half4*)px1 : z);
          px0 += 16u; px1 += 16u;
          exl3_2d_load_right(right, wtc, i * 128u + lane);
          op.run(left, right, acc);
        }
      }
      if (has_next) {
        half wn[8];
        exl3_2d_unp1(dec, cb, lut, raw_n, wn);
        exl3_2d_store_wt1(wt + nxt * 512u, wb_dec, wn);
      }
      if (mine) {
        TF_UNROLL for (uint i = 2u; i < 4u; ++i) {
          exl3_2d_load_left(left, live0 ? *(device const half4*)px0 : z, live1 ? *(device const half4*)px1 : z);
          px0 += 16u; px1 += 16u;
          exl3_2d_load_right(right, wtc, i * 128u + lane);
          op.run(left, right, acc);
        }
      }
    } else {
      if (mine) {
        TF_UNROLL for (uint i = 0u; i < 2u; ++i) {
          exl3_2d_load_left(left, live0 ? *(device const half4*)px0 : z, live1 ? *(device const half4*)px1 : z);
          px0 += 16u; px1 += 16u;
          exl3_2d_load_right(right, wtc, i * 128u + lane);
          op.run(left, right, acc);
          if (c0 + i + 1u == slice_end) { exl3_2d_fold_slice32(tot, acc, first_slice); slice_end += steps; }
        }
      }
      if (has_next) {
        half wn[8];
        exl3_2d_unp1(dec, cb, lut, raw_n, wn);
        exl3_2d_store_wt1(wt + nxt * 512u, wb_dec, wn);
      }
      if (mine) {
        TF_UNROLL for (uint i = 2u; i < 4u; ++i) {
          exl3_2d_load_left(left, live0 ? *(device const half4*)px0 : z, live1 ? *(device const half4*)px1 : z);
          px0 += 16u; px1 += 16u;
          exl3_2d_load_right(right, wtc, i * 128u + lane);
          op.run(left, right, acc);
          if (c0 + i + 1u == slice_end) { exl3_2d_fold_slice32(tot, acc, first_slice); slice_end += steps; }
        }
      }
    }
    if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (live0) {
    device float* p = sums + ulong(exl3_2d_dst_row(m0, exp_off)) * a.n + w0 + hx;
    *(device float4*)p = float4(tot[0], tot[1], tot[2], tot[3]);
    *(device float4*)(p + 16u) = float4(tot[8], tot[9], tot[10], tot[11]);
  }
  if (live1) {
    device float* p = sums + ulong(exl3_2d_dst_row(m1, exp_off)) * a.n + w0 + hx;
    *(device float4*)p = float4(tot[4], tot[5], tot[6], tot[7]);
    *(device float4*)(p + 16u) = float4(tot[12], tot[13], tot[14], tot[15]);
  }
}
#endif
