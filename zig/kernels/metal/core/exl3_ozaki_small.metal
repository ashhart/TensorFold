// Exact int64/int96 small-row EXL3 mul1: 16-SG r1, row-wide r2/r4 & out_r1/r2/r4, fused 32-thread fixup.
#include <metal_stdlib>
using namespace metal;

constant constexpr float kTfOzRotate = 0.08838834764831845f;
constant constexpr int kTfOzNoEx = 0x7fffffff;

struct TfOzSmallArgs {
  uint k, n, rows, halves, su_signs, epoch;
  ulong x_stride, tile_k_stride, tile_n_stride;
};
struct TfOzSmallOutArgs {
  uint k, n, rows, halves, su_signs, sv_signs, has_bias, output_f32, epoch, pad;
  ulong x_stride, y_stride, tile_k_stride, tile_n_stride;
};
struct TfOzSmallFixArgs {
  uint k, n, rows, halves, su_signs, sv_signs, has_bias, output_f32, row_stride, epoch;
  ulong x_stride, y_stride, tile_k_stride, tile_n_stride;
};
struct TfOzSmallSwigluArgs {
  uint k, n, rows, g_halves, u_halves, g_su_signs, u_su_signs, g_sv_signs, u_sv_signs, g_has_bias, u_has_bias, g_ep, u_ep;
  float limit;
  ulong x_stride, y_stride, g_tk, g_tn, u_tk, u_tn;
};
struct TfOzSmallMetaOut { float rf[4][16]; int ex[4]; uint bad[4][16]; uint row_bad[4]; };
struct TfOzWalk { uint w0, w1, w2, bit, shift, mask; };

template <uint H>
inline TfOzWalk tf_oz_walk_init(uint lane) {
  constexpr uint TW = 4u * H, ring = 128u * H;
  uint start = (((lane * 8u + 1u) * H - (H & 1u)) >> 1u) + ring - 16u;
  if (start >= ring) start -= ring;
  TfOzWalk w;
  w.w0 = start >> 5u; w.bit = start & 31u; w.shift = (32u - w.bit) & 31u; w.mask = 0u - uint(w.bit != 0u);
  w.w1 = w.w0 + 1u; if (w.w1 >= TW) w.w1 -= TW;
  w.w2 = w.w0 + 2u; if (w.w2 >= TW) w.w2 -= TW;
  return w;
}

template <uint H, bool Aligned4>
inline void tf_oz_load_t(const device uchar* ptr, TfOzWalk w, thread uint& p0, thread uint& p1, thread uint& p2) {
  if constexpr (Aligned4) {
    const device uint* q = reinterpret_cast<const device uint*>(ptr);
    p0 = q[w.w0]; p1 = q[w.w1];
    if constexpr (H <= 8u) p2 = 0u; else p2 = q[w.w2];
  } else {
    const device ushort* q = reinterpret_cast<const device ushort*>(ptr);
    p0 = uint(q[2u * w.w0]) | (uint(q[2u * w.w0 + 1u]) << 16u);
    p1 = uint(q[2u * w.w1]) | (uint(q[2u * w.w1 + 1u]) << 16u);
    if constexpr (H <= 8u) p2 = 0u; else p2 = uint(q[2u * w.w2]) | (uint(q[2u * w.w2 + 1u]) << 16u);
  }
}

template <uint H>
inline void tf_oz_load(const device uchar* ptr, TfOzWalk w, bool aligned4,
                       thread uint& p0, thread uint& p1, thread uint& p2) {
  if (aligned4) tf_oz_load_t<H, true>(ptr, w, p0, p1, p2);
  else tf_oz_load_t<H, false>(ptr, w, p0, p1, p2);
}

template <uint H>
inline void tf_oz_funnel(uint w0, uint w1, uint w2, TfOzWalk walk, thread uint& c0, thread uint& c1) {
  c0 = (w0 << walk.bit) | ((w1 >> walk.shift) & walk.mask);
  if constexpr (H <= 8u) c1 = w1 << walk.bit;
  else c1 = (w1 << walk.bit) | ((w2 >> walk.shift) & walk.mask);
}

template <uint S, uint J>
inline ushort tf_oz_wstate(uint c0, uint c1) {
  constexpr uint bit = S * J;
  if constexpr (bit <= 16u) return ushort((c0 >> (16u - bit)) & 0xFFFFu);
  else if constexpr (bit <= 31u) return ushort(((c0 << (bit - 16u)) | (c1 >> (48u - bit))) & 0xFFFFu);
  else return ushort((c1 >> (48u - bit)) & 0xFFFFu);
}



inline void tf_oz_l2mac(thread long2& acc, int xv, int2 w) {
  const long xl = long(xv);
  acc.x += xl * long(w.x);
  acc.y += xl * long(w.y);
}

inline long tf_oz_shuf_long(long v, ushort mask) {
  const ulong u = ulong(v);
  const uint lo = simd_shuffle_xor(uint(u), mask), hi = simd_shuffle_xor(uint(u >> 32u), mask);
  return long(ulong(lo) | (ulong(hi) << 32u));
}

// 16-SG single-rotation R=1: xr[8192] in TG + 32-int/SG stage -> row-wide 30-bit exact, no 2nd Hadamard.
template <uint H>
inline void tf_oz_small_r1_body(const device ushort* x, const device ushort* su,
                                const device uchar* trellis, device float* sums,
                                device atomic_uint* fix_buf, TfOzSmallArgs a,
                                threadgroup half* xr_buf, threadgroup long* red_buf,
                                threadgroup int* xi_mini, threadgroup float* rf, threadgroup uint* bad_sg,
                                uint lane, uint sg, uint3 tg) {
  constexpr uint S = H >> 1u;
  const uint nb = tg.x * 16u, row = tg.y, xoff = 2u * (lane & 3u), h_blocks = a.k >> 7u;
  const uint hb0 = (h_blocks * sg) >> 4u, hb1 = (h_blocks * (sg + 1u)) >> 4u;
  const device uchar* base_n = trellis + ulong(nb >> 4u) * a.tile_n_stride;
  const bool aligned4 = ((reinterpret_cast<ulong>(trellis) & 3ul) == 0ul) &&
                        ((a.tile_k_stride & 3ul) == 0ul) && ((a.tile_n_stride & 3ul) == 0ul);
  float local = 0.0f;
  if (row < a.rows) {
    for (uint hb = hb0; hb < hb1; ++hb) {
      float v[4];
      for (uint j = 0u; j < 4u; ++j) {
        const uint kk = (hb << 7u) + lane + 32u * j;
        v[j] = as_type<float>(uint(x[ulong(row) * a.x_stride + kk]) << 16u) * tf_ozaki_scale(su, kk, a.su_signs);
      }
      tf_ozaki_hadamard(v, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const half h = half(v[j] * kTfOzRotate);
        xr_buf[(hb << 7u) + lane + 32u * j] = h;
        const float av = fabs(float(h));
        local = (av != av || av > local) ? av : local;
      }
    }
  }
  const bool lane_bad = !isfinite(local);
  local = simd_max(local);
  if (simd_any(lane_bad)) local = NAN;
  if (lane == 0u) rf[sg] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float amax = 0.0f; bool rnf = false;
  for (uint w = 0u; w < 16u; ++w) {
    const float rv = rf[w];
    if (!isfinite(rv)) rnf = true;
    else if (rv > amax) amax = rv;
  }
  const int exr = (row >= a.rows || rnf) ? kTfOzNoEx : tf_ozaki_ceil_log2_pos(amax);
  const float sv = (exr == kTfOzNoEx) ? 0.0f : exp2(float(30 - exr));
  long2 a0 = 0L;
  bool rbad = false;
  const TfOzWalk walk = tf_oz_walk_init<H>(lane);
  threadgroup int* xsg = xi_mini + sg * 32u;
  const uint bb0 = hb0 << 3u, bb1 = hb1 << 3u;
  if (bb0 < bb1 && exr != kTfOzNoEx) {
    uint p0 = 0u, p1 = 0u, p2 = 0u;
    tf_oz_load<H>(base_n + ulong(bb0) * a.tile_k_stride, walk, aligned4, p0, p1, p2);
    for (uint bb = bb0; bb < bb1; bb += 2u) {
      const uint aw0 = p0, aw1 = p1, aw2 = p2;
      uint bw0 = 0u, bw1 = 0u, bw2 = 0u;
      tf_oz_load<H>(base_n + ulong(bb + 1u) * a.tile_k_stride, walk, aligned4, bw0, bw1, bw2);
      if (bb + 2u < bb1) tf_oz_load<H>(base_n + ulong(bb + 2u) * a.tile_k_stride, walk, aligned4, p0, p1, p2);
      const float qs = float(xr_buf[(bb << 4u) + lane]) * sv;
      const bool lc_r1 = trunc(qs) != qs;
      rbad = rbad || lc_r1;
      xsg[lane] = int(round(qs));
      simdgroup_barrier(mem_flags::mem_threadgroup);
      uint ac0, ac1, bc0, bc1;
      tf_oz_funnel<H>(aw0, aw1, aw2, walk, ac0, ac1);
      tf_oz_funnel<H>(bw0, bw1, bw2, walk, bc0, bc1);
      const int2 aw01 = tf_ozaki_wint_alu(tf_oz_wstate<S, 0u>(ac0, ac1), tf_oz_wstate<S, 4u>(ac0, ac1));
      const int2 aw23 = tf_ozaki_wint_alu(tf_oz_wstate<S, 1u>(ac0, ac1), tf_oz_wstate<S, 5u>(ac0, ac1));
      const int2 aw45 = tf_ozaki_wint_alu(tf_oz_wstate<S, 2u>(ac0, ac1), tf_oz_wstate<S, 6u>(ac0, ac1));
      const int2 aw67 = tf_ozaki_wint_alu(tf_oz_wstate<S, 3u>(ac0, ac1), tf_oz_wstate<S, 7u>(ac0, ac1));
      const int2 bw01 = tf_ozaki_wint_alu(tf_oz_wstate<S, 0u>(bc0, bc1), tf_oz_wstate<S, 4u>(bc0, bc1));
      const int2 bw23 = tf_ozaki_wint_alu(tf_oz_wstate<S, 1u>(bc0, bc1), tf_oz_wstate<S, 5u>(bc0, bc1));
      const int2 bw45 = tf_ozaki_wint_alu(tf_oz_wstate<S, 2u>(bc0, bc1), tf_oz_wstate<S, 6u>(bc0, bc1));
      const int2 bw67 = tf_ozaki_wint_alu(tf_oz_wstate<S, 3u>(bc0, bc1), tf_oz_wstate<S, 7u>(bc0, bc1));
      const int2 xa = *reinterpret_cast<const threadgroup int2*>(xsg + xoff);
      const int2 xh = *reinterpret_cast<const threadgroup int2*>(xsg + xoff + 8u);
      tf_oz_l2mac(a0, xa.x, aw01); tf_oz_l2mac(a0, xa.y, aw23);
      tf_oz_l2mac(a0, xh.x, aw45); tf_oz_l2mac(a0, xh.y, aw67);
      const int2 xba = *reinterpret_cast<const threadgroup int2*>(xsg + 16u + xoff);
      const int2 xbh = *reinterpret_cast<const threadgroup int2*>(xsg + 16u + xoff + 8u);
      tf_oz_l2mac(a0, xba.x, bw01); tf_oz_l2mac(a0, xba.y, bw23);
      tf_oz_l2mac(a0, xbh.x, bw45); tf_oz_l2mac(a0, xbh.y, bw67);
    }
  }
  const uint sg_bad = simd_any(rbad) ? 1u : 0u;
  if (lane == 0u) bad_sg[sg] = sg_bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  long2 s = a0;
  s.x += tf_oz_shuf_long(s.x, ushort(1u)); s.y += tf_oz_shuf_long(s.y, ushort(1u));
  s.x += tf_oz_shuf_long(s.x, ushort(2u)); s.y += tf_oz_shuf_long(s.y, ushort(2u));
  if ((lane & 3u) == 0u) {
    red_buf[sg * 16u + (lane >> 2u)] = s.x;
    red_buf[sg * 16u + (lane >> 2u) + 8u] = s.y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 16u && row < a.rows) {
    uint bad = 0u;
    for (uint w = 0u; w < 16u; ++w) bad |= bad_sg[w];
    if (exr != kTfOzNoEx && bad == 0u) {
      long tot = 0L;
      for (uint w = 0u; w < 16u; ++w) tot += red_buf[w * 16u + lane];
      sums[ulong(row) * a.n + nb + lane] = ldexp(float(tot), exr - 47);
    } else if (lane == 0u && tg.x == 0u) {
      atomic_store_explicit(&fix_buf[0], a.epoch, memory_order_relaxed);
      atomic_store_explicit(&fix_buf[1u + row], a.epoch, memory_order_relaxed);
    }
  }
}

// Row-wide 30-bit exact int64 sums for R=2 and R=4 (|qi| <= 2^30, |tot| <= 0.43 * INT64_MAX at K <= 8192).
template <uint R, uint H>
inline void tf_oz_small_body(const device ushort* x, const device ushort* su,
                             const device uchar* trellis, device float* sums,
                             device atomic_uint* fix_buf, TfOzSmallArgs a,
                                                          threadgroup int* xi_stage, threadgroup long* red_buf,
                             threadgroup float (&rf)[R][8], threadgroup uint (&bad_sg)[R][8],
                             uint lane, uint sg, uint3 tg) {
  constexpr uint S = H >> 1u;
  const uint nb = tg.x * 16u, row0 = tg.y * R, xoff = 2u * (lane & 3u), h_blocks = a.k >> 7u;
  const uint hb0 = (h_blocks * sg) >> 3u, hb1 = (h_blocks * (sg + 1u)) >> 3u;
  const device uchar* base_n = trellis + ulong(nb >> 4u) * a.tile_n_stride;
  const bool aligned4 = ((reinterpret_cast<ulong>(trellis) & 3ul) == 0ul) &&
                        ((a.tile_k_stride & 3ul) == 0ul) && ((a.tile_n_stride & 3ul) == 0ul);
  for (uint r = 0u; r < R; ++r) {
    float local = 0.0f;
    if (row0 + r < a.rows) {
      for (uint hb = hb0; hb < hb1; ++hb) {
        float v[4];
        for (uint j = 0u; j < 4u; ++j) {
          const uint kk = (hb << 7u) + lane + 32u * j;
          v[j] = as_type<float>(uint(x[ulong(row0 + r) * a.x_stride + kk]) << 16u) * tf_ozaki_scale(su, kk, a.su_signs);
        }
        tf_ozaki_hadamard(v, lane);
        for (uint j = 0u; j < 4u; ++j) {
          const float av = fabs(float(half(v[j] * kTfOzRotate)));
          local = (av != av || av > local) ? av : local;
        }
      }
    }
    const bool lane_bad = !isfinite(local);
    local = simd_max(local);
    if (simd_any(lane_bad)) local = NAN;
    if (lane == 0u) rf[r][sg] = local;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  long2 a0[R];
  int ex_r[R];
  uint bad_mask = 0u;
  for (uint r = 0u; r < R; ++r) {
    a0[r] = 0L;
    float amax = 0.0f; bool rnf = false;
    for (uint w = 0u; w < 8u; ++w) {
      const float rv = rf[r][w];
      if (!isfinite(rv)) rnf = true;
      else if (rv > amax) amax = rv;
    }
    ex_r[r] = rnf ? kTfOzNoEx : tf_ozaki_ceil_log2_pos(amax);
  }
  const TfOzWalk walk = tf_oz_walk_init<H>(lane);
  for (uint hb = hb0; hb < hb1; ++hb) {
    for (uint r = 0u; r < R; ++r) {
      threadgroup int* dst = xi_stage + (sg * R + r) * 128u;
      const int exr = ex_r[r];
      if (row0 + r < a.rows && exr != kTfOzNoEx) {
        float v[4];
        for (uint j = 0u; j < 4u; ++j) {
          const uint kk = (hb << 7u) + lane + 32u * j;
          v[j] = as_type<float>(uint(x[ulong(row0 + r) * a.x_stride + kk]) << 16u) * tf_ozaki_scale(su, kk, a.su_signs);
        }
        tf_ozaki_hadamard(v, lane);
        const float sv = exp2(float(30 - exr));
        bool rbad = false;
        for (uint j = 0u; j < 4u; ++j) {
          const float s = float(half(v[j] * kTfOzRotate)) * sv;
          const bool lc_small = trunc(s) != s;
          rbad = rbad || lc_small;
          dst[lane + 32u * j] = int(round(s));
        }
        if (rbad) bad_mask |= (1u << r);
      } else {
        for (uint j = 0u; j < 4u; ++j) dst[lane + 32u * j] = 0;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint bb0 = hb << 3u, bb1 = bb0 + 8u;
    uint p0 = 0u, p1 = 0u, p2 = 0u;
    tf_oz_load<H>(base_n + ulong(bb0) * a.tile_k_stride, walk, aligned4, p0, p1, p2);
    for (uint bb = bb0; bb < bb1; bb += 2u) {
      const uint aw0 = p0, aw1 = p1, aw2 = p2;
      uint bw0 = 0u, bw1 = 0u, bw2 = 0u;
      tf_oz_load<H>(base_n + ulong(bb + 1u) * a.tile_k_stride, walk, aligned4, bw0, bw1, bw2);
      if (bb + 2u < bb1) tf_oz_load<H>(base_n + ulong(bb + 2u) * a.tile_k_stride, walk, aligned4, p0, p1, p2);
      uint ac0, ac1, bc0, bc1;
      tf_oz_funnel<H>(aw0, aw1, aw2, walk, ac0, ac1);
      tf_oz_funnel<H>(bw0, bw1, bw2, walk, bc0, bc1);
      const int2 aw01 = tf_ozaki_wint_alu(tf_oz_wstate<S, 0u>(ac0, ac1), tf_oz_wstate<S, 4u>(ac0, ac1));
      const int2 aw23 = tf_ozaki_wint_alu(tf_oz_wstate<S, 1u>(ac0, ac1), tf_oz_wstate<S, 5u>(ac0, ac1));
      const int2 aw45 = tf_ozaki_wint_alu(tf_oz_wstate<S, 2u>(ac0, ac1), tf_oz_wstate<S, 6u>(ac0, ac1));
      const int2 aw67 = tf_ozaki_wint_alu(tf_oz_wstate<S, 3u>(ac0, ac1), tf_oz_wstate<S, 7u>(ac0, ac1));
      const int2 bw01 = tf_ozaki_wint_alu(tf_oz_wstate<S, 0u>(bc0, bc1), tf_oz_wstate<S, 4u>(bc0, bc1));
      const int2 bw23 = tf_ozaki_wint_alu(tf_oz_wstate<S, 1u>(bc0, bc1), tf_oz_wstate<S, 5u>(bc0, bc1));
      const int2 bw45 = tf_ozaki_wint_alu(tf_oz_wstate<S, 2u>(bc0, bc1), tf_oz_wstate<S, 6u>(bc0, bc1));
      const int2 bw67 = tf_ozaki_wint_alu(tf_oz_wstate<S, 3u>(bc0, bc1), tf_oz_wstate<S, 7u>(bc0, bc1));
      const uint axb = (bb & 7u) << 4u, bxb = ((bb + 1u) & 7u) << 4u;
      for (uint r = 0u; r < R; ++r) {
        const threadgroup int* xr = xi_stage + (sg * R + r) * 128u + axb + xoff;
        const int2 xa = *reinterpret_cast<const threadgroup int2*>(xr);
        const int2 xh = *reinterpret_cast<const threadgroup int2*>(xr + 8u);
        tf_oz_l2mac(a0[r], xa.x, aw01); tf_oz_l2mac(a0[r], xa.y, aw23);
        tf_oz_l2mac(a0[r], xh.x, aw45); tf_oz_l2mac(a0[r], xh.y, aw67);
      }
      for (uint r = 0u; r < R; ++r) {
        const threadgroup int* xr = xi_stage + (sg * R + r) * 128u + bxb + xoff;
        const int2 xa = *reinterpret_cast<const threadgroup int2*>(xr);
        const int2 xh = *reinterpret_cast<const threadgroup int2*>(xr + 8u);
        tf_oz_l2mac(a0[r], xa.x, bw01); tf_oz_l2mac(a0[r], xa.y, bw23);
        tf_oz_l2mac(a0[r], xh.x, bw45); tf_oz_l2mac(a0[r], xh.y, bw67);
      }
    }
  }
  const uint sg_bad_m = simd_or(bad_mask);
  if (lane == 0u) for (uint r = 0u; r < R; ++r) bad_sg[r][sg] = (sg_bad_m >> r) & 1u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0u; r < R; ++r) {
    long2 s = a0[r];
    s.x += tf_oz_shuf_long(s.x, ushort(1u)); s.y += tf_oz_shuf_long(s.y, ushort(1u));
    s.x += tf_oz_shuf_long(s.x, ushort(2u)); s.y += tf_oz_shuf_long(s.y, ushort(2u));
    if ((lane & 3u) == 0u) {
      red_buf[(sg * R + r) * 16u + (lane >> 2u)] = s.x;
      red_buf[(sg * R + r) * 16u + (lane >> 2u) + 8u] = s.y;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 16u) {
    for (uint r = 0u; r < R; ++r) {
      if (row0 + r >= a.rows) break;
      uint bad = 0u;
      for (uint w = 0u; w < 8u; ++w) bad |= bad_sg[r][w];
      if (ex_r[r] != kTfOzNoEx && bad == 0u) {
        long tot = 0L;
        for (uint w = 0u; w < 8u; ++w) tot += red_buf[(w * R + r) * 16u + lane];
        sums[ulong(row0 + r) * a.n + nb + lane] = ldexp(float(tot), ex_r[r] - 47);
      } else if (lane == 0u && tg.x == 0u) {
        atomic_store_explicit(&fix_buf[0], a.epoch, memory_order_relaxed);
        atomic_store_explicit(&fix_buf[1u + row0 + r], a.epoch, memory_order_relaxed);
      }
    }
  }
}

union TfOzSmallStageR1 { half xr[8192]; long red[16 * 16]; };
union TfOzSmallStage2 { int xi[8 * 2 * 128]; long red[8 * 2 * 16]; };
union TfOzSmallStage4 { int xi[8 * 4 * 128]; long red[8 * 4 * 16]; };

#define DEFINE_TF_OZ_SMALL_R1(NAME, H)                                                                             \
[[kernel, max_total_threads_per_threadgroup(512)]] void NAME(                                                      \
    const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],                                   \
    const device uchar* trellis [[buffer(2)]], device float* sums [[buffer(3)]],                                   \
    device atomic_uint* fix_buf [[buffer(4)]], constant TfOzSmallArgs& a [[buffer(5)]],                            \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                           \
    uint3 tg [[threadgroup_position_in_grid]]) {                                                                   \
  threadgroup TfOzSmallStageR1 u;                                                                                  \
  threadgroup int xi_mini[16 * 32];                                                                                \
  threadgroup float rf[16];                                                                                        \
  threadgroup uint bad_sg[16];                                                                                     \
  tf_oz_small_r1_body<H>(x, su, trellis, sums, fix_buf, a, u.xr, u.red, xi_mini, rf, bad_sg, lane, sg, tg);        \
}
#define DEFINE_TF_OZ_SMALL(NAME, R, H, STAGE)                                                                      \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                      \
    const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],                                   \
    const device uchar* trellis [[buffer(2)]], device float* sums [[buffer(3)]],                                   \
    device atomic_uint* fix_buf [[buffer(4)]], constant TfOzSmallArgs& a [[buffer(5)]],                            \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                           \
    uint3 tg [[threadgroup_position_in_grid]]) {                                                                   \
  threadgroup STAGE u;                                                                                             \
  threadgroup float rf[R][8];                                                                                      \
  threadgroup uint bad_sg[R][8];                                                                                   \
  tf_oz_small_body<R, H>(x, su, trellis, sums, fix_buf, a, u.xi, u.red, rf, bad_sg, lane, sg, tg);       \
}
DEFINE_TF_OZ_SMALL_R1(tf_ozaki_small_r1_h8, 8u)
DEFINE_TF_OZ_SMALL(tf_ozaki_small_r2_h8, 2u, 8u, TfOzSmallStage2)
DEFINE_TF_OZ_SMALL(tf_ozaki_small_r4_h8, 4u, 8u, TfOzSmallStage4)
DEFINE_TF_OZ_SMALL_R1(tf_ozaki_small_r1_h10, 10u)
DEFINE_TF_OZ_SMALL(tf_ozaki_small_r2_h10, 2u, 10u, TfOzSmallStage2)
DEFINE_TF_OZ_SMALL(tf_ozaki_small_r4_h10, 4u, 10u, TfOzSmallStage4)
DEFINE_TF_OZ_SMALL_R1(tf_ozaki_small_r1_h12, 12u)
DEFINE_TF_OZ_SMALL(tf_ozaki_small_r2_h12, 2u, 12u, TfOzSmallStage2)
DEFINE_TF_OZ_SMALL(tf_ozaki_small_r4_h12, 4u, 12u, TfOzSmallStage4)
#undef DEFINE_TF_OZ_SMALL_R1
#undef DEFINE_TF_OZ_SMALL

// Fused 128-column exact small-row decode: Pass-1 row amax + lean h10/h12 i64 MACs + out-of-line fixup flag.
template <uint R, uint B, uint H>
inline void tf_oz_small_out_body(const device ushort* x, const device ushort* su,
                                 const device uchar* trellis, const device ushort* sv,
                                 const device half* bias, device uchar* y,
                                 device atomic_uint* fix_buf, constant TfOzSmallOutArgs& a,
                                                                  threadgroup int* xi_stage, threadgroup long* red_buf,
                                 threadgroup TfOzSmallMetaOut& meta, uint lane, uint sg, uint3 tg) {
  const uint nb = tg.x * 128u, row0 = tg.y * R, k_sg = sg >> 3u, n_sg = sg & 7u, h_blocks = a.k >> 7u;
  constexpr uint S = H >> 1u;
  const bool aligned4 = ((reinterpret_cast<ulong>(trellis) & 3ul) == 0ul) &&
                        ((a.tile_k_stride & 3ul) == 0ul) && ((a.tile_n_stride & 3ul) == 0ul);
  for (uint r = 0u; r < R; ++r) {
    float local = 0.0f;
    if (row0 + r < a.rows) {
      for (uint hb = sg; hb < h_blocks; hb += 16u) {
        float v[4];
        for (uint j = 0u; j < 4u; ++j) {
          const uint kk = (hb << 7u) + lane + 32u * j;
          v[j] = as_type<float>(uint(x[ulong(row0 + r) * a.x_stride + kk]) << 16u) * tf_ozaki_scale(su, kk, a.su_signs);
        }
        tf_ozaki_hadamard(v, lane);
        for (uint j = 0u; j < 4u; ++j) {
          const float av = fabs(float(half(v[j] * kTfOzRotate)));
          local = (av != av || av > local) ? av : local;
        }
      }
    }
    const bool lane_bad = !isfinite(local);
    local = simd_max(local);
    if (simd_any(lane_bad)) local = NAN;
    if (lane == 0u) meta.rf[r][sg] = local;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < R) {
    float amax = 0.0f; bool bad = false;
    for (uint w = 0u; w < 16u; ++w) {
      const float v = meta.rf[lane][w];
      if (!isfinite(v)) bad = true;
      else if (v > amax) amax = v;
    }
    meta.ex[lane] = bad ? kTfOzNoEx : tf_ozaki_ceil_log2_pos(amax);
    meta.row_bad[lane] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint hb0 = (h_blocks * k_sg) >> 1u, hb1 = (h_blocks * (k_sg + 1u)) >> 1u;
  const uint max_slice = (h_blocks + 1u) >> 1u, slot_r = k_sg * R, xoff = 2u * (lane & 3u);
  threadgroup int* stage = xi_stage + (k_sg * B) * R * 128u;
  const device uchar* base_n = trellis + ulong((nb + n_sg * 16u) >> 4u) * a.tile_n_stride;
  const TfOzWalk walk = tf_oz_walk_init<H>(lane);
  long2 a0[R];
  uint bad_mask = 0u;
  for (uint r = 0u; r < R; ++r) a0[r] = 0L;
  for (uint base = 0u; base < max_slice; base += B) {
    const uint first = hb0 + base, count = (first < hb1) ? min(B, hb1 - first) : 0u;
    if (n_sg < count) {
      for (uint r = 0u; r < R; ++r) {
        threadgroup int* dst = stage + (n_sg * R + r) * 128u;
        const int exr = meta.ex[r];
        if (row0 + r < a.rows && exr != kTfOzNoEx) {
          float v[4];
          for (uint j = 0u; j < 4u; ++j) {
            const uint kk = ((first + n_sg) << 7u) + lane + 32u * j;
            v[j] = as_type<float>(uint(x[ulong(row0 + r) * a.x_stride + kk]) << 16u) * tf_ozaki_scale(su, kk, a.su_signs);
          }
          tf_ozaki_hadamard(v, lane);
          const float sv = exp2(float(30 - exr));
          bool rbad = false;
          for (uint j = 0u; j < 4u; ++j) {
            const float s = float(half(v[j] * kTfOzRotate)) * sv;
            const bool lc_out = trunc(s) != s;
            rbad = rbad || lc_out;
            dst[lane + 32u * j] = int(round(s));
          }
          if (rbad) bad_mask |= (1u << r);
        } else {
          for (uint j = 0u; j < 4u; ++j) dst[lane + 32u * j] = 0;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bb0 = first << 3u, bb1 = (first + count) << 3u;
    uint p0 = 0u, p1 = 0u, p2 = 0u;
    if (count != 0u) tf_oz_load<H>(base_n + ulong(bb0) * a.tile_k_stride, walk, aligned4, p0, p1, p2);
    for (uint bb = bb0; bb < bb1; ++bb) {
      const uint w0 = p0, w1 = p1, w2 = p2;
      if (bb + 1u < bb1) tf_oz_load<H>(base_n + ulong(bb + 1u) * a.tile_k_stride, walk, aligned4, p0, p1, p2);
      uint c0, c1; tf_oz_funnel<H>(w0, w1, w2, walk, c0, c1);
      const uint blk = (bb - bb0) >> 3u, xb = ((bb - bb0) & 7u) << 4u;
      const int2 w01 = tf_ozaki_wint_alu(tf_oz_wstate<S, 0u>(c0, c1), tf_oz_wstate<S, 4u>(c0, c1));
      const int2 w23 = tf_ozaki_wint_alu(tf_oz_wstate<S, 1u>(c0, c1), tf_oz_wstate<S, 5u>(c0, c1));
      const int2 w45 = tf_ozaki_wint_alu(tf_oz_wstate<S, 2u>(c0, c1), tf_oz_wstate<S, 6u>(c0, c1));
      const int2 w67 = tf_ozaki_wint_alu(tf_oz_wstate<S, 3u>(c0, c1), tf_oz_wstate<S, 7u>(c0, c1));
      for (uint r = 0u; r < R; ++r) {
        const threadgroup int* xr = stage + (blk * R + r) * 128u + xb + xoff;
        const int2 xa = *reinterpret_cast<const threadgroup int2*>(xr);
        const int2 xh = *reinterpret_cast<const threadgroup int2*>(xr + 8u);
        tf_oz_l2mac(a0[r], xa.x, w01); tf_oz_l2mac(a0[r], xa.y, w23);
        tf_oz_l2mac(a0[r], xh.x, w45); tf_oz_l2mac(a0[r], xh.y, w67);
      }
    }
    if (base + B < max_slice) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint sg_bad_m = simd_or(bad_mask);
  if (lane == 0u) for (uint r = 0u; r < R; ++r) meta.bad[r][sg] = (sg_bad_m >> r) & 1u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0u; r < R; ++r) {
    long2 s = a0[r];
    s.x += tf_oz_shuf_long(s.x, ushort(1u)); s.y += tf_oz_shuf_long(s.y, ushort(1u));
    s.x += tf_oz_shuf_long(s.x, ushort(2u)); s.y += tf_oz_shuf_long(s.y, ushort(2u));
    if ((lane & 3u) == 0u) {
      red_buf[(slot_r + r) * 128u + n_sg * 16u + (lane >> 2u)] = s.x;
      red_buf[(slot_r + r) * 128u + n_sg * 16u + (lane >> 2u) + 8u] = s.y;
    }
  }
  if (sg == 0u && lane < R) {
    uint bad = 0u;
    for (uint w = 0u; w < 16u; ++w) bad |= meta.bad[lane][w];
    meta.row_bad[lane] = bad;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < R && row0 + sg < a.rows) {
    if (meta.ex[sg] != kTfOzNoEx && meta.row_bad[sg] == 0u) {
      float v[4];
      for (uint j = 0u; j < 4u; ++j) {
        const uint col = lane + 32u * j;
        v[j] = ldexp(float(red_buf[sg * 128u + col] + red_buf[(R + sg) * 128u + col]), meta.ex[sg] - 47);
      }
      tf_ozaki_hadamard(v, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint col = nb + lane + 32u * j;
        float out = (v[j] * kTfOzRotate) * tf_ozaki_scale(sv, col, a.sv_signs);
        if (a.has_bias != 0u) out += float(bias[col]);
        const ulong at = ulong(row0 + sg) * a.y_stride + col;
        if (a.output_f32 != 0u) reinterpret_cast<device float*>(y)[at] = out;
        else reinterpret_cast<device bfloat*>(y)[at] = bfloat(out);
      }
    } else if (lane == 0u && tg.x == 0u) {
      atomic_store_explicit(&fix_buf[0], a.epoch, memory_order_relaxed);
      atomic_store_explicit(&fix_buf[1u + row0 + sg], a.epoch, memory_order_relaxed);
    }
  }
}

union TfOzSmallOutStage1 { int xi[2 * 8 * 1 * 128]; long red[2 * 1 * 128]; };
union TfOzSmallOutStage2 { int xi[2 * 8 * 2 * 128]; long red[2 * 2 * 128]; };
union TfOzSmallOutStage4 { int xi[2 * 4 * 4 * 128]; long red[2 * 4 * 128]; };

#define DEFINE_TF_OZ_SMALL_OUT(NAME, R, B, H, STAGE)                                                               \
[[kernel, max_total_threads_per_threadgroup(512)]] void NAME(                                                      \
    const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],                                   \
    const device uchar* trellis [[buffer(2)]], const device ushort* sv [[buffer(3)]],                              \
    const device half* bias [[buffer(4)]], device uchar* y [[buffer(5)]],                                          \
    device atomic_uint* fix_buf [[buffer(6)]], constant TfOzSmallOutArgs& a [[buffer(7)]],                         \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                           \
    uint3 tg [[threadgroup_position_in_grid]]) {                                                                   \
  threadgroup STAGE u;                                                                                             \
  threadgroup TfOzSmallMetaOut meta;                                                                               \
  tf_oz_small_out_body<R, B, H>(x, su, trellis, sv, bias, y, fix_buf, a, u.xi, u.red, meta, lane, sg, tg);\
}
DEFINE_TF_OZ_SMALL_OUT(tf_ozaki_small_out_r1_h8, 1u, 8u, 8u, TfOzSmallOutStage1)
DEFINE_TF_OZ_SMALL_OUT(tf_ozaki_small_out_r2_h8, 2u, 8u, 8u, TfOzSmallOutStage2)
DEFINE_TF_OZ_SMALL_OUT(tf_ozaki_small_out_r4_h8, 4u, 4u, 8u, TfOzSmallOutStage4)
DEFINE_TF_OZ_SMALL_OUT(tf_ozaki_small_out_r1_h10, 1u, 8u, 10u, TfOzSmallOutStage1)
DEFINE_TF_OZ_SMALL_OUT(tf_ozaki_small_out_r2_h10, 2u, 8u, 10u, TfOzSmallOutStage2)
DEFINE_TF_OZ_SMALL_OUT(tf_ozaki_small_out_r4_h10, 4u, 4u, 10u, TfOzSmallOutStage4)
DEFINE_TF_OZ_SMALL_OUT(tf_ozaki_small_out_r1_h12, 1u, 8u, 12u, TfOzSmallOutStage1)
DEFINE_TF_OZ_SMALL_OUT(tf_ozaki_small_out_r2_h12, 2u, 8u, 12u, TfOzSmallOutStage2)
DEFINE_TF_OZ_SMALL_OUT(tf_ozaki_small_out_r4_h12, 4u, 4u, 12u, TfOzSmallOutStage4)
#undef DEFINE_TF_OZ_SMALL_OUT
