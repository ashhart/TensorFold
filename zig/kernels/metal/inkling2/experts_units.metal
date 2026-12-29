struct Ink2UnitsArgs { uint k, n, topk, cap; };
// Inkling 2 Mini's routed experts on the tensor units, after nax.h, experts.metal and units.metal.

// The columns of a gate-up row and of a down row: constants, since a loop of constant length runs faster here.
#define INK2_GU_K 2304u
#define INK2_DOWN_K 1152u

// Columns c .. c + 3 of two rows of X (zeros for a row past the expert's pairs) as a left fragment's eight values.
inline tfp::frag<bfloat> ink2_units_x(device const bfloat* x0, device const bfloat* x1, bool live0, bool live1, uint c) {
  const bfloat z1 = bfloat(0.0f);
  const bfloat4 z = bfloat4(z1, z1, z1, z1);
  return tfp::frag<bfloat>(live0 ? *(device const bfloat4*)(x0 + c) : z, live1 ? *(device const bfloat4*)(x1 + c) : z);
}

// Columns 16b + hx .. + 3 of a packed NVFP4 row as BF16 weights, each as ink2_nv_block decodes it.
inline bfloat4 ink2_nv_quad(device const uchar* w, device const uchar* scales, float phi, uint b, uint hx) {
  bfloat4 v;
  for (uint j = 0; j < 4u; ++j) {
    const uint c = 16u * b + hx + j;
    v[j] = bfloat(ink2_nv_weight(w[c / 2u], c, scales[b], phi));
  }
  return v;
}

// Columns 16b + hx .. + 3 of an MXFP8 row as BF16 weights, each as ink2_mx_block decodes it.
inline bfloat4 ink2_mx_quad(device const uchar* w, device const uchar* scales, uint b, uint hx) {
  const uint scale = uint(scales[b / 2u]);
  bfloat4 v;
  for (uint j = 0; j < 4u; ++j) v[j] = ink2_mx_bf(uint(w[16u * b + hx + j]), scale);
  return v;
}

// Threadgroup (x, e): weight rows 32x .. 32x + 31 of expert e by its pairs, 16 a band; FP8 is MXFP8, else NVFP4.
template <bool FP8, bool GU>
inline void ink2_units(device const bfloat* X, device const uchar* W, device const uchar* S, float phi,
                       device const uint* counts, device const uint* members, device bfloat* Y,
                       constant Ink2UnitsArgs& a, uint2 tg, uint sg, uint lane, threadgroup float* part) {
  // GU: X is by row and the 2n interleaved gate and up rows give Y[pair][n]; else X is by pair. 32 divides the rows.
  const uint K = GU ? INK2_GU_K : INK2_DOWN_K, rows_w = GU ? 2u * a.n : a.n, steps = K / 128u;
  const uint expert = tg.y, w0 = 32u * tg.x;
  const uint count = counts[expert];
  if (count == 0u) return;
  const uint wb = FP8 ? K : K / 2u, sb = FP8 ? K / 32u : K / 16u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  device const uchar* w = W + ulong(expert) * rows_w * wb + ulong(w0 + hy) * wb;
  device const uchar* s = S + ulong(expert) * rows_w * sb + ulong(w0 + hy) * sb;
  for (uint band = 0u; band < count; band += 16u) {
    const uint m0 = band + hy, m1 = band + hy + 8u;
    const bool live0 = m0 < count, live1 = m1 < count;
    const uint p0 = members[expert * a.cap + min(m0, count - 1u)], p1 = members[expert * a.cap + min(m1, count - 1u)];
    device const bfloat* x0 = X + ulong(GU ? p0 / a.topk : p0) * K + hx;
    device const bfloat* x1 = X + ulong(GU ? p1 / a.topk : p1) * K + hx;
    tfp::frag<float> lo = tfp::frag<float>(0.0f), hi = tfp::frag<float>(0.0f);
    // Simdgroup s sums the columns of eighth s from zero, 16 an op; the eight partial sums are then added in order.
    for (uint b = sg * steps; b < (sg + 1u) * steps; ++b) {
      const tfp::frag<bfloat> fa = ink2_units_x(x0, x1, live0, live1, 16u * b);
      tfp::frag<bfloat> b0, b1;
      if (FP8) {
        b0 = tfp::frag<bfloat>(ink2_mx_quad(w, s, b, hx), ink2_mx_quad(w + 8u * wb, s + 8u * sb, b, hx));
        b1 = tfp::frag<bfloat>(ink2_mx_quad(w + 16u * wb, s + 16u * sb, b, hx), ink2_mx_quad(w + 24u * wb, s + 24u * sb, b, hx));
      } else {
        b0 = tfp::frag<bfloat>(ink2_nv_quad(w, s, phi, b, hx), ink2_nv_quad(w + 8u * wb, s + 8u * sb, phi, b, hx));
        b1 = tfp::frag<bfloat>(ink2_nv_quad(w + 16u * wb, s + 16u * sb, phi, b, hx), ink2_nv_quad(w + 24u * wb, s + 24u * sb, phi, b, hx));
      }
      ink2_mma(lo, hi, fa, b0, b1);
    }
    ink2_part_put(part, lo, hi, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      ink2_part_sum(part, lo, hi, lane);
      // Element e of lo is pair row hy + 8 (e >> 2), weight row w0 + hx + (e & 3); hi is 16 weight rows on.
      for (uint q = 0u; q < 2u; ++q) {
        if (!(q == 0u ? live0 : live1)) continue;
        const ulong pair = q == 0u ? p0 : p1;
        for (uint side = 0u; side < 2u; ++side) {
          const uint col = w0 + 16u * side + hx;
          const float4 v = side == 0u ? float4(lo[4u * q], lo[4u * q + 1u], lo[4u * q + 2u], lo[4u * q + 3u])
                                      : float4(hi[4u * q], hi[4u * q + 1u], hi[4u * q + 2u], hi[4u * q + 3u]);
          if (GU) {
            Y[pair * a.n + col / 2u] = ink2_act(v[0], v[1]);
            Y[pair * a.n + col / 2u + 1u] = ink2_act(v[2], v[3]);
          } else {
            for (uint j = 0u; j < 4u; ++j) Y[pair * a.n + col + j] = bfloat(v[j]);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_nvfp4_gu_units(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const float* amax [[buffer(3)]],
    device const float* denominator [[buffer(4)]], device const uint* counts [[buffer(5)]],
    device const uint* members [[buffer(6)]], device bfloat* Y [[buffer(7)]],
    constant Ink2UnitsArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4096];
  ink2_units<false, true>(X, W, S, ink2_phi(amax, denominator, tg.y), counts, members, Y, a, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_nvfp4_down_units(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const float* amax [[buffer(3)]],
    device const float* denominator [[buffer(4)]], device const uint* counts [[buffer(5)]],
    device const uint* members [[buffer(6)]], device bfloat* Y [[buffer(7)]],
    constant Ink2UnitsArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4096];
  ink2_units<false, false>(X, W, S, ink2_phi(amax, denominator, tg.y), counts, members, Y, a, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_mxfp8_gu_units(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const uint* counts [[buffer(3)]],
    device const uint* members [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    constant Ink2UnitsArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4096];
  ink2_units<true, true>(X, W, S, 1.0f, counts, members, Y, a, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_mxfp8_down_units(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const uint* counts [[buffer(3)]],
    device const uint* members [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    constant Ink2UnitsArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4096];
  ink2_units<true, false>(X, W, S, 1.0f, counts, members, Y, a, tg, sg, lane, part);
}

// Threadgroup (x, e): 16 weight rows of expert e by its pairs, 32 a band: ink2_units' tile turned, for wide chunks.
template <bool FP8, bool GU>
inline void ink2_units_t(device const bfloat* X, device const uchar* W, device const uchar* S, float phi,
                         device const uint* counts, device const uint* members, device bfloat* Y,
                         constant Ink2UnitsArgs& a, uint2 tg, uint sg, uint lane, threadgroup float* part) {
  const uint K = GU ? INK2_GU_K : INK2_DOWN_K, rows_w = GU ? 2u * a.n : a.n, steps = K / 128u;
  const uint expert = tg.y, count = counts[expert];
  if (count == 0u) return;
  const uint wb = FP8 ? K : K / 2u, sb = FP8 ? K / 32u : K / 16u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  // A lane's two weight rows: the gate and up rows of output 8x + hy, or rows 16x + hy and 8 on.
  const uint row0 = GU ? 2u * (8u * tg.x + hy) : 16u * tg.x + hy, row1 = GU ? row0 + 1u : row0 + 8u;
  device const uchar* w0 = W + ulong(expert) * rows_w * wb + ulong(row0) * wb;
  device const uchar* w1 = W + ulong(expert) * rows_w * wb + ulong(row1) * wb;
  device const uchar* s0 = S + ulong(expert) * rows_w * sb + ulong(row0) * sb;
  device const uchar* s1 = S + ulong(expert) * rows_w * sb + ulong(row1) * sb;
  for (uint band = 0u; band < count; band += 32u) {
    const uint m0 = band + hy, m1 = m0 + 8u, m2 = m0 + 16u, m3 = m0 + 24u;
    const bool live0 = m0 < count, live1 = m1 < count, live2 = m2 < count, live3 = m3 < count;
    const uint p0 = members[expert * a.cap + min(m0, count - 1u)], p1 = members[expert * a.cap + min(m1, count - 1u)];
    const uint p2 = members[expert * a.cap + min(m2, count - 1u)], p3 = members[expert * a.cap + min(m3, count - 1u)];
    device const bfloat* x0 = X + ulong(GU ? p0 / a.topk : p0) * K + hx;
    device const bfloat* x1 = X + ulong(GU ? p1 / a.topk : p1) * K + hx;
    device const bfloat* x2 = X + ulong(GU ? p2 / a.topk : p2) * K + hx;
    device const bfloat* x3 = X + ulong(GU ? p3 / a.topk : p3) * K + hx;
    tfp::frag<float> lo = tfp::frag<float>(0.0f), hi = tfp::frag<float>(0.0f);
    for (uint b = sg * steps; b < (sg + 1u) * steps; ++b) {
      tfp::frag<bfloat> fa;
      if (FP8) fa = tfp::frag<bfloat>(ink2_mx_quad(w0, s0, b, hx), ink2_mx_quad(w1, s1, b, hx));
      else fa = tfp::frag<bfloat>(ink2_nv_quad(w0, s0, phi, b, hx), ink2_nv_quad(w1, s1, phi, b, hx));
      const tfp::frag<bfloat> b0 = ink2_units_x(x0, x1, live0, live1, 16u * b);
      const tfp::frag<bfloat> b1 = ink2_units_x(x2, x3, live2, live3, 16u * b);
      ink2_mma(lo, hi, fa, b0, b1);
    }
    ink2_part_put(part, lo, hi, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      ink2_part_sum(part, lo, hi, lane);
      // Element e of lo is weight row (e >> 2 ? row1 : row0), pair band + hx + (e & 3); hi is 16 pairs on.
      for (uint side = 0u; side < 2u; ++side)
        for (uint j = 0u; j < 4u; ++j) {
          const uint m = band + 16u * side + hx + j;
          if (m >= count) continue;
          const ulong pair = members[expert * a.cap + m];
          const float v0 = side == 0u ? lo[j] : hi[j], v1 = side == 0u ? lo[4u + j] : hi[4u + j];
          if (GU) {
            Y[pair * a.n + 8u * tg.x + hy] = ink2_act(v0, v1);
          } else {
            Y[pair * a.n + row0] = bfloat(v0);
            Y[pair * a.n + row1] = bfloat(v1);
          }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// The turned NVFP4 products' args: `Ink2UnitsArgs`, then the flat band worklist's pairs (0: every band, direct).
struct Ink2BandUnitsArgs { uint k, n, topk, cap, pairs; };

// Flat mode (a.pairs set): tg.y indexes the worklist; the band's expert and first pair replace it. Direct: band 0.
inline uint ink2_flat_band(thread uint2& tg, constant Ink2BandUnitsArgs& a, device const ushort2* list) {
  const uint first = a.pairs ? uint(list[tg.y].y) : 0u;
  if (a.pairs) tg.y = uint(list[tg.y].x);
  return first;
}

// The wide NVFP4 products' turned tiles as ordered packets: simdgroup sg sums tile 4x + sg alone, no fold.
template <bool FP8, bool GU>
inline void ink2_units_t(device const bfloat* X, device const uchar* W, device const uchar* S, float phi,
                         device const uint* counts, device const uint* members, device bfloat* Y,
                         constant Ink2BandUnitsArgs& a, uint2 tg, uint sg, uint lane, uint first) {
  static_assert(!FP8, "ordered packets exist for the wide NVFP4 products only");
  const uint x = 4u * tg.x + sg, expert = tg.y;
  // A simdgroup past the weight rows, or of an empty expert, leaves before any other load; nothing waits on it.
  if (x >= (GU ? 2u * a.n : a.n) / 16u) return;
  const uint count = counts[expert];
  if (count == 0u) return;
  const uint K = GU ? INK2_GU_K : INK2_DOWN_K, rows_w = GU ? 2u * a.n : a.n, steps = K / 128u, wb = K / 2u, sb = K / 16u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  // A lane's two weight rows: the gate and up rows of output 8x + hy, or rows 16x + hy and 8 on.
  const uint row0 = GU ? 2u * (8u * x + hy) : 16u * x + hy, row1 = GU ? row0 + 1u : row0 + 8u;
  device const uchar* w0 = W + ulong(expert) * rows_w * wb + ulong(row0) * wb;
  device const uchar* w1 = W + ulong(expert) * rows_w * wb + ulong(row1) * wb;
  device const uchar* s0 = S + ulong(expert) * rows_w * sb + ulong(row0) * sb;
  device const uchar* s1 = S + ulong(expert) * rows_w * sb + ulong(row1) * sb;
  // Each M5 lane starts on a multiple of four: two bytes, low nibble first, with one shared E4M3 scale.
  auto quad = [&](device const uchar* w, device const uchar* scales, uint b) {
    const uint i = 8u * b + hx / 2u;
    const uint a0 = w[i], a1 = w[i + 1u];
    const uint4 code = uint4(a0 & 15u, a0 >> 4u, a1 & 15u, a1 >> 4u);
    const uint4 m = code & 7u;
    // From 1 through 6 the E2M1 magnitude advances by half an FP32 exponent field per code.
    const uint4 bits = select(0x3f000000u + (m << 22u), m * 0x3f000000u, m < 2u);
    const float4 value = as_type<float4>(bits | ((code & 8u) << 28u));
    return bfloat4((value * ink2_e4m3(scales[b])) * phi);
  };
  // Direct: every band from 0 to the count; flat: the one band at `first` alone.
  for (uint band = first; band < (a.pairs ? first + 32u : count); band += 32u) {
    const uint m0 = band + hy, m1 = m0 + 8u, m2 = m0 + 16u, m3 = m0 + 24u;
    const bool live0 = m0 < count, live1 = m1 < count, live2 = m2 < count, live3 = m3 < count;
    const uint p0 = members[expert * a.cap + min(m0, count - 1u)], p1 = members[expert * a.cap + min(m1, count - 1u)];
    const uint p2 = members[expert * a.cap + min(m2, count - 1u)], p3 = members[expert * a.cap + min(m3, count - 1u)];
    device const bfloat* x0 = X + ulong(GU ? p0 / a.topk : p0) * K + hx;
    device const bfloat* x1 = X + ulong(GU ? p1 / a.topk : p1) * K + hx;
    device const bfloat* x2 = X + ulong(GU ? p2 / a.topk : p2) * K + hx;
    device const bfloat* x3 = X + ulong(GU ? p3 / a.topk : p3) * K + hx;
    tfp::frag<float> lo = tfp::frag<float>(0.0f), hi = tfp::frag<float>(0.0f);
    for (uint j = 0u; j < 8u; ++j) {
      // Packet j: simdgroup j's ops on its eighth of K, summed from zero.
      tfp::frag<float> qlo = tfp::frag<float>(0.0f), qhi = tfp::frag<float>(0.0f);
      for (uint b = j * steps; b < (j + 1u) * steps; ++b) {
        const tfp::frag<bfloat> fa = tfp::frag<bfloat>(quad(w0, s0, b), quad(w1, s1, b));
        const tfp::frag<bfloat> b0 = ink2_units_x(x0, x1, live0, live1, 16u * b);
        const tfp::frag<bfloat> b1 = ink2_units_x(x2, x3, live2, live3, 16u * b);
        ink2_mma(qlo, qhi, fa, b0, b1);
      }
      // Packet 0 is the total; 1 .. 7 join it left to right, as the fold added simdgroups 1 .. 7 to simdgroup 0.
      if (j == 0u) {
        lo = qlo;
        hi = qhi;
      } else {
        for (uint e = 0u; e < 8u; ++e) {
          lo[e] += qlo[e];
          hi[e] += qhi[e];
        }
      }
    }
    for (uint side = 0u; side < 2u; ++side)
      for (uint j = 0u; j < 4u; ++j) {
        const uint m = band + 16u * side + hx + j;
        if (m >= count) continue;
        const ulong pair = members[expert * a.cap + m];
        const float v0 = side == 0u ? lo[j] : hi[j], v1 = side == 0u ? lo[4u + j] : hi[4u + j];
        if (GU) {
          // Gate-up: lo is the gate row's dot and hi the up row's, element e of pair band + hx + (e & 3), rows 8 on.
          Y[pair * a.n + 8u * x + hy] = ink2_act(v0, v1);
        } else {
          // Down: element e of lo is weight row (e >> 2 ? row1 : row0), pair band + hx + (e & 3); hi is 16 on.
          Y[pair * a.n + row0] = bfloat(v0);
          Y[pair * a.n + row1] = bfloat(v1);
        }
      }
  }
}

// Threadgroup (x, e), four simdgroups: tile 4x + sg of expert e each, for the wide NVFP4 gate-up.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_nvfp4_gu_units_t(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const float* amax [[buffer(3)]],
    device const float* denominator [[buffer(4)]], device const uint* counts [[buffer(5)]],
    device const uint* members [[buffer(6)]], device bfloat* Y [[buffer(7)]],
    constant Ink2BandUnitsArgs& a [[buffer(8)]], device const ushort2* list [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint first = ink2_flat_band(tg, a, list);
  ink2_units_t<false, true>(X, W, S, ink2_phi(amax, denominator, tg.y), counts, members, Y, a, tg, sg, lane, first);
}

// Threadgroup (x, e), four simdgroups: tile 4x + sg of expert e each, for the wide NVFP4 down.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_nvfp4_down_units_t(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const float* amax [[buffer(3)]],
    device const float* denominator [[buffer(4)]], device const uint* counts [[buffer(5)]],
    device const uint* members [[buffer(6)]], device bfloat* Y [[buffer(7)]],
    constant Ink2BandUnitsArgs& a [[buffer(8)]], device const ushort2* list [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint first = ink2_flat_band(tg, a, list);
  ink2_units_t<false, false>(X, W, S, ink2_phi(amax, denominator, tg.y), counts, members, Y, a, tg, sg, lane, first);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_mxfp8_gu_units_t(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const uint* counts [[buffer(3)]],
    device const uint* members [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    constant Ink2UnitsArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4096];
  ink2_units_t<true, true>(X, W, S, 1.0f, counts, members, Y, a, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_mxfp8_down_units_t(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device const uint* counts [[buffer(3)]],
    device const uint* members [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    constant Ink2UnitsArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4096];
  ink2_units_t<true, false>(X, W, S, 1.0f, counts, members, Y, a, tg, sg, lane, part);
}

struct Ink2LogitArgs { uint rows, vocab; };

// Threadgroup (x, y): vocabulary rows 32x .. + 31 by rows 16y .. + 15 of h, summed as the expert products are.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_logits_units(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant Ink2LogitArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4096];
  const uint n0 = 32u * tg.x, r0 = 16u * tg.y, K = INK2_GU_K;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const bool live0 = r0 + hy < a.rows, live1 = r0 + hy + 8u < a.rows;
  device const bfloat* x0 = X + ulong(r0 + hy) * K + hx;
  // A vocabulary row past the end reads the last one: its sums are not stored.
  const uint last = a.vocab - 1u;
  device const bfloat* w0 = W + ulong(min(n0 + hy, last)) * K + hx;
  device const bfloat* w1 = W + ulong(min(n0 + hy + 8u, last)) * K + hx;
  device const bfloat* w2 = W + ulong(min(n0 + hy + 16u, last)) * K + hx;
  device const bfloat* w3 = W + ulong(min(n0 + hy + 24u, last)) * K + hx;
  tfp::frag<float> lo = tfp::frag<float>(0.0f), hi = tfp::frag<float>(0.0f);
  for (uint b = sg * (K / 128u); b < (sg + 1u) * (K / 128u); ++b) {
    const tfp::frag<bfloat> fa = ink2_units_x(x0, x0 + 8u * K, live0, live1, 16u * b);
    const tfp::frag<bfloat> b0 = tfp::frag<bfloat>(*(device const bfloat4*)(w0 + 16u * b), *(device const bfloat4*)(w1 + 16u * b));
    const tfp::frag<bfloat> b1 = tfp::frag<bfloat>(*(device const bfloat4*)(w2 + 16u * b), *(device const bfloat4*)(w3 + 16u * b));
    ink2_mma(lo, hi, fa, b0, b1);
  }
  ink2_part_put(part, lo, hi, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  ink2_part_sum(part, lo, hi, lane);
  // Element e of lo is row r0 + hy + 8 (e >> 2), vocabulary row n0 + hx + (e & 3); hi is 16 vocabulary rows on.
  for (uint q = 0u; q < 2u; ++q) {
    if (!(q == 0u ? live0 : live1)) continue;
    const ulong row = r0 + hy + 8u * q;
    for (uint side = 0u; side < 2u; ++side)
      for (uint j = 0u; j < 4u; ++j) {
        const uint v = n0 + 16u * side + hx + j;
        const float dot = side == 0u ? lo[4u * q + j] : hi[4u * q + j];
        if (v < a.vocab) Y[row * a.vocab + v] = 30.0f * precise::tanh(precise::divide(float(bfloat(dot)), 30.0f));
      }
  }
}

struct Ink2DenseArgs { uint rows, n, k; };

// Threadgroup (x, y): outputs 32x .. 32x + 31 of rows 16y .. 16y + 15, summed as the expert products are; KC is k.
template <uint KC>
inline void ink2_dense(device const bfloat* X, device const bfloat* W, device bfloat* Y, constant Ink2DenseArgs& a,
                       uint2 tg, uint sg, uint lane, threadgroup float* part) {
  const uint n0 = 32u * tg.x, r0 = 16u * tg.y, K = KC;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const bool live0 = r0 + hy < a.rows, live1 = r0 + hy + 8u < a.rows;
  device const bfloat* x0 = X + ulong(r0 + hy) * K + hx;
  // An output past the end reads the last one's weights: its sums are not stored.
  const uint last = a.n - 1u;
  device const bfloat* w0 = W + ulong(min(n0 + hy, last)) * K + hx;
  device const bfloat* w1 = W + ulong(min(n0 + hy + 8u, last)) * K + hx;
  device const bfloat* w2 = W + ulong(min(n0 + hy + 16u, last)) * K + hx;
  device const bfloat* w3 = W + ulong(min(n0 + hy + 24u, last)) * K + hx;
  tfp::frag<float> lo = tfp::frag<float>(0.0f), hi = tfp::frag<float>(0.0f);
  for (uint b = sg * (K / 128u); b < (sg + 1u) * (K / 128u); ++b) {
    const tfp::frag<bfloat> fa = ink2_units_x(x0, x0 + 8u * K, live0, live1, 16u * b);
    const tfp::frag<bfloat> b0 = tfp::frag<bfloat>(*(device const bfloat4*)(w0 + 16u * b), *(device const bfloat4*)(w1 + 16u * b));
    const tfp::frag<bfloat> b1 = tfp::frag<bfloat>(*(device const bfloat4*)(w2 + 16u * b), *(device const bfloat4*)(w3 + 16u * b));
    ink2_mma(lo, hi, fa, b0, b1);
  }
  ink2_part_put(part, lo, hi, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  ink2_part_sum(part, lo, hi, lane);
  // Element e of lo is row r0 + hy + 8 (e >> 2), output n0 + hx + (e & 3); hi is 16 outputs on.
  for (uint q = 0u; q < 2u; ++q) {
    if (!(q == 0u ? live0 : live1)) continue;
    const ulong row = r0 + hy + 8u * q;
    for (uint side = 0u; side < 2u; ++side)
      for (uint j = 0u; j < 4u; ++j) {
        const uint v = n0 + 16u * side + hx + j;
        const float dot = side == 0u ? lo[4u * q + j] : hi[4u * q + j];
        if (v < a.n) Y[row * a.n + v] = bfloat(dot);
      }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_dense_units(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Ink2DenseArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4096];
  if (a.k == 2304u) ink2_dense<2304u>(X, W, Y, a, tg, sg, lane, part);
  else ink2_dense<3072u>(X, W, Y, a, tg, sg, lane, part);
}

// Threadgroup (x, y): outputs 32(4x + sg) .. +31 of rows 32y .. + 31 as ordered packets, two 16-row blocks.
template <uint KC>
inline void ink2_dense_packets(device const bfloat* X, device const bfloat* W, device bfloat* Y, constant Ink2DenseArgs& a,
                               uint2 tg, uint sg, uint lane) {
  const uint x = 4u * tg.x + sg, n0 = 32u * x, r0 = 32u * tg.y, K = KC, steps = K / 128u;
  // A simdgroup past the outputs leaves before any other load; nothing waits on it.
  if (x >= (a.n + 31u) / 32u) return;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const bool livea0 = r0 + hy < a.rows, livea1 = r0 + hy + 8u < a.rows, liveb0 = r0 + 16u + hy < a.rows, liveb1 = r0 + 24u + hy < a.rows;
  device const bfloat* xa = X + ulong(r0 + hy) * K + hx;
  device const bfloat* xb = X + ulong(r0 + 16u + hy) * K + hx;
  // An output past the end reads the last one's weights: its sums are not stored.
  const uint last = a.n - 1u;
  device const bfloat* w[4];
  for (uint i = 0u; i < 4u; ++i) w[i] = W + ulong(min(n0 + hy + 8u * i, last)) * K + hx;
  // Both row blocks take these four weight rows: one load of the weights serves the two blocks of 16 rows.
  tfp::frag<float> alo = tfp::frag<float>(0.0f), ahi = tfp::frag<float>(0.0f), blo = tfp::frag<float>(0.0f), bhi = tfp::frag<float>(0.0f);
  for (uint j = 0u; j < 8u; ++j) {
    // Packet j: simdgroup j's ops on its eighth of K, summed from zero, for both blocks.
    tfp::frag<float> qalo = tfp::frag<float>(0.0f), qahi = tfp::frag<float>(0.0f), qblo = tfp::frag<float>(0.0f), qbhi = tfp::frag<float>(0.0f);
    for (uint b = j * steps; b < (j + 1u) * steps; ++b) {
      const tfp::frag<bfloat> b0 = tfp::frag<bfloat>(*(device const bfloat4*)(w[0] + 16u * b), *(device const bfloat4*)(w[1] + 16u * b));
      const tfp::frag<bfloat> b1 = tfp::frag<bfloat>(*(device const bfloat4*)(w[2] + 16u * b), *(device const bfloat4*)(w[3] + 16u * b));
      ink2_mma(qalo, qahi, ink2_units_x(xa, xa + 8u * K, livea0, livea1, 16u * b), b0, b1);
      ink2_mma(qblo, qbhi, ink2_units_x(xb, xb + 8u * K, liveb0, liveb1, 16u * b), b0, b1);
    }
    // Packet 0 is the total; 1 .. 7 join it left to right, as the fold added simdgroups 1 .. 7 to simdgroup 0.
    for (uint e = 0u; e < 8u; ++e) {
      alo[e] = j == 0u ? qalo[e] : alo[e] + qalo[e];
      ahi[e] = j == 0u ? qahi[e] : ahi[e] + qahi[e];
      blo[e] = j == 0u ? qblo[e] : blo[e] + qblo[e];
      bhi[e] = j == 0u ? qbhi[e] : bhi[e] + qbhi[e];
    }
  }
  // Element e of lo is row r0 + hy + 8 (e >> 2), output n0 + hx + (e & 3); hi is 16 outputs on; b is 16 rows on.
  for (uint e = 0u; e < 8u; ++e)
    for (uint side = 0u; side < 2u; ++side) {
      const ulong rowa = r0 + hy + 8u * (e >> 2), rowb = rowa + 16u;
      const uint v = n0 + 16u * side + hx + (e & 3u);
      if (rowa < a.rows && v < a.n) Y[rowa * a.n + v] = bfloat(side == 0u ? alo[e] : ahi[e]);
      if (rowb < a.rows && v < a.n) Y[rowb * a.n + v] = bfloat(side == 0u ? blo[e] : bhi[e]);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_dense_units_p(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Ink2DenseArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (a.k == 2304u) ink2_dense_packets<2304u>(X, W, Y, a, tg, sg, lane);
  else ink2_dense_packets<3072u>(X, W, Y, a, tg, sg, lane);
}

struct Ink2BandArgs { uint gx; };

// After the grouping launch: lane e lists expert e's bands of 32 pairs at its prefix; thread 127 the dispatch grid.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_band_compact(
    device const uint* counts [[buffer(0)]], device ushort2* list [[buffer(1)]], device uint* grid [[buffer(2)]],
    constant Ink2BandArgs& a [[buffer(3)]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint totals[4];
  const uint bands = (counts[t] + 31u) / 32u, own = simd_prefix_exclusive_sum(bands);
  if (lane == 31u) totals[sg] = own + bands;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint first = own;
  for (uint s = 0u; s < sg; ++s) first += totals[s];
  for (uint i = 0u; i < bands; ++i) list[first + i] = ushort2(ushort(t), ushort(32u * i));
  if (t == 127u) {
    grid[0] = a.gx;
    grid[1] = first + bands;
    grid[2] = 1u;
  }
}
