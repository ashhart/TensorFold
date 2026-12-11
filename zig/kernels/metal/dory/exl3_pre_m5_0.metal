// Dory 1.0 dense EXL3 (K=3/4/5 + generic, mcg/mul1/inst3) Metal 3 kernels for pre-M5 Apple GPUs.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#pragma METAL fp contract(off)

using namespace metal;

#ifndef DORY_M3_TILE_SGS
#define DORY_M3_TILE_SGS 4u
#endif

#define DORY_M3_TILE_THREADS (DORY_M3_TILE_SGS * 32u)

struct DoryExl3M3RotInArgs {
  uint rows, k;
};

struct DoryExl3M3RotOutArgs {
  uint rows, n0, n1, n2, n3;
};

struct DoryExl3M3Args {
  uint rows, n, k, meta;
  ulong ks, ns;
};

struct DoryExl3M3GuArgs {
  uint rows, k, ng, nu;
  uint meta_g, meta_u;
  ulong ksg, ksu, nsg, nsu;
};

struct DoryExl3M3QkvgArgs {
  uint rows, k, nq, nk, nv, ng;
  uint meta_q, meta_k, meta_v, meta_g;
  ulong ksq, ksk, ksv, ksg, nsq, nsk, nsv, nsg;
};

struct DoryExl3M3HeadArgmaxArgs {
  uint n, k;
  ulong ks, ns;
};

struct DoryExl3M3HeadM16Args {
  uint rows, n, k, pad;
  ulong ks, ns;
};

struct DoryArgmaxPair {
  float val;
  uint idx;
};

struct DoryArgmaxReduceArgs {
  uint rows, count;
};

// Apple7/8/9 simdgroup_matrix<T, 8, 8>.thread_elements() lane coordinates
inline uint dory_m3_hx(uint lane) { return ((lane & 8u) >> 1u) | ((lane & 1u) << 1u); }
inline uint dory_m3_hy(uint lane) { return ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u); }

// Inline 16-bit 1-mul mcg codebook (codebook == 1): 0-ULP bit-exact on all 65536 states.
inline half dory_m3_mcg(uint state) {
  const uint x = (((state & 0xFFFFu) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
}

// Inline general EXL3 codebook evaluation (0=inst3, 1=mcg, 2=mul1): bit-exact to core/exl3_projection.metal.
inline half dory_m3_val(uint state, uint cb) {
  const uint s = state & 0xFFFFu;
  if (cb == 1u) return dory_m3_mcg(s);
  if (cb == 2u) {
    const uint x = s * 0x83DCD12Du;
    const uint h = 1024u + (x & 255u) + ((x >> 8u) & 255u) + ((x >> 16u) & 255u) + (x >> 24u);
    return half(fma(float(h), float(as_type<half>(ushort(0x1EEEu))), float(as_type<half>(ushort(0xC931u)))));
  }
  uint x = s * 0x05517C72u + 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16u))));
}

#ifndef DORY_M3_USE_LUT
#define DORY_M3_USE_LUT 0
#endif

inline half dory_m3_w(uint state, const device half* lut) {
#if DORY_M3_USE_LUT
  return lut[state & 0xFFFFu];
#else
  return dory_m3_mcg(state);
#endif
}

inline half dory_m3_head_w(uint state, const device half* lut) {
  return dory_m3_w(state, lut);
}

// 128-point normalized Sylvester FWHT butterfly matching core/exl3_projection.metal bit-for-bit.
inline void dory_m3_fwht128(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b;
  v[1] = a - b;
  v[2] = c + d;
  v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g;
  v[1] = f + h;
  v[2] = e - g;
  v[3] = f - h;
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dory_exl3_m3_rot_in(
    const device ushort* x [[buffer(0)]],
    const device half* suh [[buffer(1)]],
    device half* rotated [[buffer(2)]],
    constant DoryExl3M3RotInArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= a.rows || base >= a.k) return;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = as_type<float>(uint(x[ulong(row) * a.k + k]) << 16) * float(suh[k]);
  }
  dory_m3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    rotated[ulong(row) * a.k + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

inline void dory_m3_rot_out_chunk(const device float* sums,
                                  const device half* svh,
                                  device bfloat* y,
                                  uint row,
                                  uint n_dim,
                                  uint base,
                                  uint lane) {
  float v[4];
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[ulong(row) * n_dim + base + lane + 32u * j];
  dory_m3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    y[ulong(row) * n_dim + col] = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dory_exl3_m3_rot_out(
    const device float* sums [[buffer(0)]],
    const device half* svh [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant DoryExl3M3RotOutArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= a.rows || base >= a.n0) return;
  dory_m3_rot_out_chunk(sums, svh, y, row, a.n0, base, lane);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dory_exl3_m3_rot_out_gu(
    const device float* sg_sums [[buffer(0)]],
    const device float* su_sums [[buffer(1)]],
    const device half* svg [[buffer(2)]],
    const device half* svu [[buffer(3)]],
    device bfloat* yg [[buffer(4)]],
    device bfloat* yu [[buffer(5)]],
    constant DoryExl3M3RotOutArgs& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, col = tg.x * 128u;
  if (row >= a.rows) return;
  if (col < a.n0) {
    dory_m3_rot_out_chunk(sg_sums, svg, yg, row, a.n0, col, lane);
  } else if (col < a.n0 + a.n1) {
    dory_m3_rot_out_chunk(su_sums, svu, yu, row, a.n1, col - a.n0, lane);
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dory_exl3_m3_rot_out_qkvg(
    const device float* sq [[buffer(0)]],
    const device float* sk [[buffer(1)]],
    const device float* sv [[buffer(2)]],
    const device float* sg_s [[buffer(3)]],
    const device half* svq [[buffer(4)]],
    const device half* svk [[buffer(5)]],
    const device half* svv [[buffer(6)]],
    const device half* svg [[buffer(7)]],
    device bfloat* yq [[buffer(8)]],
    device bfloat* yk [[buffer(9)]],
    device bfloat* yv [[buffer(10)]],
    device bfloat* yg [[buffer(11)]],
    constant DoryExl3M3RotOutArgs& a [[buffer(12)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, col = tg.x * 128u;
  if (row >= a.rows) return;
  const uint b1 = a.n0;
  const uint b2 = b1 + a.n1;
  const uint b3 = b2 + a.n2;
  if (col < b1) {
    dory_m3_rot_out_chunk(sq, svq, yq, row, a.n0, col, lane);
  } else if (col < b2) {
    dory_m3_rot_out_chunk(sk, svk, yk, row, a.n1, col - b1, lane);
  } else if (col < b3) {
    dory_m3_rot_out_chunk(sv, svv, yv, row, a.n2, col - b2, lane);
  } else if (col < b3 + a.n3) {
    dory_m3_rot_out_chunk(sg_s, svg, yg, row, a.n3, col - b3, lane);
  }
}

inline uint exl3_gen_state(const device uint* tile, uint map) {
  const uint wi = map & 63u;
  const uint off = (map >> 6u) & 31u;
  const uint lo = tile[wi];
  const uint hi = tile[map >> 11u];
  const uint carry = (hi >> ((32u - off) & 31u)) & (0u - uint(off != 0u));
  return ((lo << off) | carry) >> 16u;
}

inline uint exl3_gen_pack_map(uint p, uint halves, uint ring, uint nwords) {
  const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) >> 1u;
  const uint start = (end + ring - 16u) % ring;
  const uint wi = start >> 5u;
  const uint off = start & 31u;
  const uint next = (wi + 1u == nwords) ? 0u : (wi + 1u);
  return wi | (off << 6u) | (next << 11u);
}

// Zero-barrier register-direct LUT K-split tile body (32 cols/TG, <= 8 KB TG mem, 0-ULP 8-way-exact).
template <uint MODE, uint MAX_M, bool SK_MODE, uint N_SGS = DORY_M3_TILE_SGS>
inline void dory_exl3_m3_tile(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    const device half* lut,
    uint rows,
    uint n,
    uint K,
    uint meta,
    ulong ks,
    ulong ns,
    uint w0,
    uint r_base,
    uint split_id,
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n || r_base >= rows) return;
  constexpr uint N_HALVES = (N_SGS == 4u) ? 2u : 1u;
  const uint k_tiles = K >> 4u;
  const uint sk_enc = meta >> 16u;
  const uint n_sk = SK_MODE ? ((sk_enc != 0u) ? sk_enc : 4u) : 1u;
  const uint steps8 = (k_tiles >> 3u) / n_sk;

  const uint hx = dory_m3_hx(lane);
  const uint hy = dory_m3_hy(lane);
  const uint qoff = hy >> 1u;
  const uint odd = hy & 1u;

  const uint wl0 = hx * 4u + qoff;
  const uint sh4 = odd << 2u;

  const uint p0_c0 = 32u * hx + 8u * qoff + odd;
  const uint ring35 = (MODE == 3u) ? 768u : 1280u;
  const uint kb35 = (MODE == 3u) ? 3u : 5u;
  const uint s35_0 = (kb35 * (p0_c0 + 1u) + ring35 - 16u) % ring35;
  const uint w0a = s35_0 >> 5u;
  const uint o0 = s35_0 & 31u;

  constexpr bool K3_PRE = (MODE == 3u && MAX_M == 16u);
  constexpr bool K5_PRE = (MODE == 5u && MAX_M >= 16u);
  const uint w0b_3p = (w0a + 1u == 24u) ? 0u : (w0a + 1u);
  const uint w1a_3p = (w0a + 3u >= 24u) ? (w0a - 21u) : (w0a + 3u);
  const uint w1b_3p = (w1a_3p + 1u == 24u) ? 0u : (w1a_3p + 1u);
  const uint w0b_p = (w0a + 1u == 40u) ? 0u : (w0a + 1u);
  const uint w0c_p = (w0b_p + 1u == 40u) ? 0u : (w0b_p + 1u);
  const uint w1a_p = (w0a + 5u >= 40u) ? (w0a - 35u) : (w0a + 5u);
  const uint w1b_p = (w1a_p + 1u == 40u) ? 0u : (w1a_p + 1u);
  const uint w1c_p = (w1b_p + 1u == 40u) ? 0u : (w1b_p + 1u);
  const uint sh0_p = 32u - o0;
  const uint sh3_p = 30u - o0;

  const uint halves = meta & 0xFFu;
  const uint cb = (meta >> 8u) & 0xFFu;
  uint maps[8];
  if (MODE == 0u) {
    const uint p0_c1 = p0_c0 + 32u;
    const uint ring = 128u * halves;
    const uint nwords = 4u * halves;
    maps[0] = exl3_gen_pack_map(p0_c0, halves, ring, nwords);
    maps[1] = exl3_gen_pack_map(p0_c0 + 2u, halves, ring, nwords);
    maps[2] = exl3_gen_pack_map(p0_c0 + 4u, halves, ring, nwords);
    maps[3] = exl3_gen_pack_map(p0_c0 + 6u, halves, ring, nwords);
    maps[4] = exl3_gen_pack_map(p0_c1, halves, ring, nwords);
    maps[5] = exl3_gen_pack_map(p0_c1 + 2u, halves, ring, nwords);
    maps[6] = exl3_gen_pack_map(p0_c1 + 4u, halves, ring, nwords);
    maps[7] = exl3_gen_pack_map(p0_c1 + 6u, halves, ring, nwords);
  }

  const device uchar* c_base = trellis + ulong(w0 >> 4u) * ns;
  const bool rok0 = (r_base + hy) < rows;
  const bool rok1 = (r_base + 8u + hy) < rows;
  const device half* xr0 = X + ulong(r_base + hy) * K + hx;
  const device half* xr1 = X + ulong(r_base + 8u + hy) * K + hx;
  const ulong dst_plane = SK_MODE ? (ulong(split_id) * rows) : 0ul;

  for (uint hi = 0u; hi < N_HALVES; ++hi) {
    const uint k_slice = (N_SGS == 4u)
        ? (SK_MODE ? ((split_id * 4u + sg) * 2u + hi) : (sg * 2u + hi))
        : (SK_MODE ? (split_id * 8u + sg) : sg);
    const uint kt_start = k_slice * steps8;
    const uint kt_end = kt_start + steps8;

    simdgroup_matrix<float, 8, 8> acc0[4];
    simdgroup_matrix<float, 8, 8> acc1[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      acc0[j] = simdgroup_matrix<float, 8, 8>(0.0f);
      if (MAX_M >= 16u) acc1[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint kt = kt_start; kt < kt_end; ++kt) {
      const uint kb = kt << 4u;
      simdgroup_matrix<half, 8, 8> a0, a1, a2, a3;
      if (rok0) {
        const half2 p0 = *reinterpret_cast<const device half2*>(xr0 + kb);
        const half2 p1 = *reinterpret_cast<const device half2*>(xr0 + kb + 8u);
        a0.thread_elements()[0] = p0.x; a0.thread_elements()[1] = p0.y;
        a1.thread_elements()[0] = p1.x; a1.thread_elements()[1] = p1.y;
      } else {
        a0.thread_elements()[0] = 0.0h; a0.thread_elements()[1] = 0.0h;
        a1.thread_elements()[0] = 0.0h; a1.thread_elements()[1] = 0.0h;
      }
      if (MAX_M >= 16u) {
        if (rok1) {
          const half2 p0 = *reinterpret_cast<const device half2*>(xr1 + kb);
          const half2 p1 = *reinterpret_cast<const device half2*>(xr1 + kb + 8u);
          a2.thread_elements()[0] = p0.x; a2.thread_elements()[1] = p0.y;
          a3.thread_elements()[0] = p1.x; a3.thread_elements()[1] = p1.y;
        } else {
          a2.thread_elements()[0] = 0.0h; a2.thread_elements()[1] = 0.0h;
          a3.thread_elements()[0] = 0.0h; a3.thread_elements()[1] = 0.0h;
        }
      }

      #pragma unroll
      for (uint ti = 0u; ti < 2u; ++ti) {
        const device uint* tp = reinterpret_cast<const device uint*>(c_base + ulong(ti) * ns + ulong(kt) * ks);
        const uint j0 = ti * 2u, j1 = j0 + 1u;
        simdgroup_matrix<half, 8, 8> b0, b1, b2, b3;
        if (MODE == 4u) {
          const uint u0 = tp[wl0], up0 = tp[(wl0 + 31u) & 31u];
          const uint u1 = tp[wl0 + 4u], up1 = tp[(wl0 + 3u) & 31u];
          b0.thread_elements()[0] = dory_m3_w(((up0 << (4u + sh4)) | (u0 >> (28u - sh4))) & 0xFFFFu, lut);
          b0.thread_elements()[1] = dory_m3_w(((up1 << (4u + sh4)) | (u1 >> (28u - sh4))) & 0xFFFFu, lut);
          b1.thread_elements()[0] = dory_m3_w((u0 >> (12u - sh4)) & 0xFFFFu, lut);
          b1.thread_elements()[1] = dory_m3_w((u1 >> (12u - sh4)) & 0xFFFFu, lut);
          b2.thread_elements()[0] = dory_m3_w(((up0 << (12u + sh4)) | (u0 >> (20u - sh4))) & 0xFFFFu, lut);
          b2.thread_elements()[1] = dory_m3_w(((up1 << (12u + sh4)) | (u1 >> (20u - sh4))) & 0xFFFFu, lut);
          b3.thread_elements()[0] = dory_m3_w((u0 >> (4u - sh4)) & 0xFFFFu, lut);
          b3.thread_elements()[1] = dory_m3_w((u1 >> (4u - sh4)) & 0xFFFFu, lut);
        } else if (MODE == 3u) {
          const uint w0b = K3_PRE ? w0b_3p : ((w0a + 1u == 24u) ? 0u : (w0a + 1u));
          const uint w1a = K3_PRE ? w1a_3p : ((w0a + 3u >= 24u) ? (w0a - 21u) : (w0a + 3u));
          const uint w1b = K3_PRE ? w1b_3p : ((w1a + 1u == 24u) ? 0u : (w1a + 1u));
          const uint a0w = tp[w0a], a1w = tp[w0b];
          const uint c0w = tp[w1a], c1w = tp[w1b];
          const uint sh0 = K3_PRE ? sh0_p : (32u - o0);
          const uint sh3 = K3_PRE ? sh3_p : (30u - o0);
          const uint hi0 = (a0w << o0) | (a1w >> sh0);
          const uint hi1 = (c0w << o0) | (c1w >> sh0);
          b0.thread_elements()[0] = dory_m3_w(hi0 >> 16u, lut);
          b0.thread_elements()[1] = dory_m3_w(hi1 >> 16u, lut);
          b1.thread_elements()[0] = dory_m3_w((hi0 >> 4u) & 0xFFFFu, lut);
          b1.thread_elements()[1] = dory_m3_w((hi1 >> 4u) & 0xFFFFu, lut);
          b2.thread_elements()[0] = dory_m3_w((hi0 >> 10u) & 0xFFFFu, lut);
          b2.thread_elements()[1] = dory_m3_w((hi1 >> 10u) & 0xFFFFu, lut);
          b3.thread_elements()[0] = dory_m3_w(((hi0 << 2u) | ((a1w >> sh3) & 3u)) & 0xFFFFu, lut);
          b3.thread_elements()[1] = dory_m3_w(((hi1 << 2u) | ((c1w >> sh3) & 3u)) & 0xFFFFu, lut);
        } else if (MODE == 5u) {
          const uint w0b = K5_PRE ? w0b_p : ((w0a + 1u == 40u) ? 0u : (w0a + 1u));
          const uint w0c = K5_PRE ? w0c_p : ((w0b + 1u == 40u) ? 0u : (w0b + 1u));
          const uint w1a = K5_PRE ? w1a_p : ((w0a + 5u >= 40u) ? (w0a - 35u) : (w0a + 5u));
          const uint w1b = K5_PRE ? w1b_p : ((w1a + 1u == 40u) ? 0u : (w1a + 1u));
          const uint w1c = K5_PRE ? w1c_p : ((w1b + 1u == 40u) ? 0u : (w1b + 1u));
          const uint a0w = tp[w0a], a1w = tp[w0b], a2w = tp[w0c];
          const uint c0w = tp[w1a], c1w = tp[w1b], c2w = tp[w1c];
          const uint sh0 = K5_PRE ? sh0_p : (32u - o0);
          const uint hi0 = (a0w << o0) | (a1w >> sh0);
          const uint lo0 = (a1w << o0) | (a2w >> sh0);
          const uint hi1 = (c0w << o0) | (c1w >> sh0);
          const uint lo1 = (c1w << o0) | (c2w >> sh0);
          b0.thread_elements()[0] = dory_m3_w(hi0 >> 16u, lut);
          b0.thread_elements()[1] = dory_m3_w(hi1 >> 16u, lut);
          b1.thread_elements()[0] = dory_m3_w(((hi0 << 4u) | (lo0 >> 28u)) & 0xFFFFu, lut);
          b1.thread_elements()[1] = dory_m3_w(((hi1 << 4u) | (lo1 >> 28u)) & 0xFFFFu, lut);
          b2.thread_elements()[0] = dory_m3_w((hi0 >> 6u) & 0xFFFFu, lut);
          b2.thread_elements()[1] = dory_m3_w((hi1 >> 6u) & 0xFFFFu, lut);
          b3.thread_elements()[0] = dory_m3_w(((hi0 << 14u) | (lo0 >> 18u)) & 0xFFFFu, lut);
          b3.thread_elements()[1] = dory_m3_w(((hi1 << 14u) | (lo1 >> 18u)) & 0xFFFFu, lut);
        } else {
          b0.thread_elements()[0] = dory_m3_val(exl3_gen_state(tp, maps[0]), cb);
          b0.thread_elements()[1] = dory_m3_val(exl3_gen_state(tp, maps[4]), cb);
          b1.thread_elements()[0] = dory_m3_val(exl3_gen_state(tp, maps[2]), cb);
          b1.thread_elements()[1] = dory_m3_val(exl3_gen_state(tp, maps[6]), cb);
          b2.thread_elements()[0] = dory_m3_val(exl3_gen_state(tp, maps[1]), cb);
          b2.thread_elements()[1] = dory_m3_val(exl3_gen_state(tp, maps[5]), cb);
          b3.thread_elements()[0] = dory_m3_val(exl3_gen_state(tp, maps[3]), cb);
          b3.thread_elements()[1] = dory_m3_val(exl3_gen_state(tp, maps[7]), cb);
        }
        simdgroup_multiply_accumulate(acc0[j0], a0, b0, acc0[j0]);
        simdgroup_multiply_accumulate(acc0[j1], a0, b1, acc0[j1]);
        if (MAX_M >= 16u) {
          simdgroup_multiply_accumulate(acc1[j0], a2, b0, acc1[j0]);
          simdgroup_multiply_accumulate(acc1[j1], a2, b1, acc1[j1]);
        }
        simdgroup_multiply_accumulate(acc0[j0], a1, b2, acc0[j0]);
        simdgroup_multiply_accumulate(acc0[j1], a1, b3, acc0[j1]);
        if (MAX_M >= 16u) {
          simdgroup_multiply_accumulate(acc1[j0], a3, b2, acc1[j0]);
          simdgroup_multiply_accumulate(acc1[j1], a3, b3, acc1[j1]);
        }
      }
    }

    if (N_SGS == 4u) {
      constexpr uint SG_STRIDE = (MAX_M >= 16u) ? 512u : 256u;
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const uint o0 = sg * SG_STRIDE + hy * 32u + j * 8u + hx;
        if (hi == 0u) {
          part[o0] = acc0[j].thread_elements()[0];
          part[o0 + 1u] = acc0[j].thread_elements()[1];
          if (MAX_M >= 16u) {
            part[o0 + 256u] = acc1[j].thread_elements()[0];
            part[o0 + 257u] = acc1[j].thread_elements()[1];
          }
        } else {
          part[o0] += acc0[j].thread_elements()[0];
          part[o0 + 1u] += acc0[j].thread_elements()[1];
          if (MAX_M >= 16u) {
            part[o0 + 256u] += acc1[j].thread_elements()[0];
            part[o0 + 257u] += acc1[j].thread_elements()[1];
          }
        }
      }
    } else {
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const uint o = sg * 256u + hy * 32u + j * 8u + hx;
        part[o] = acc0[j].thread_elements()[0];
        part[o + 1u] = acc0[j].thread_elements()[1];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (r_base + sg < rows) {
        const uint o = sg * 32u + lane;
        const float v = ((part[o] + part[256u + o]) + (part[512u + o] + part[768u + o])) +
                        ((part[1024u + o] + part[1280u + o]) + (part[1536u + o] + part[1792u + o]));
        sums[(dst_plane + r_base + sg) * n + w0 + lane] = v;
      }
      if (MAX_M >= 16u && r_base + 8u < rows) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          const uint o = sg * 256u + hy * 32u + j * 8u + hx;
          part[o] = acc1[j].thread_elements()[0];
          part[o + 1u] = acc1[j].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (r_base + 8u + sg < rows) {
          const uint o = sg * 32u + lane;
          const float v = ((part[o] + part[256u + o]) + (part[512u + o] + part[768u + o])) +
                          ((part[1024u + o] + part[1280u + o]) + (part[1536u + o] + part[1792u + o]));
          sums[(dst_plane + r_base + 8u + sg) * n + w0 + lane] = v;
        }
      }
    }
  }

  if (N_SGS == 4u) {
    constexpr uint SG_STRIDE = (MAX_M >= 16u) ? 512u : 256u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < MAX_M && (r_base + r) < rows; r += 4u) {
      const uint o = r * 32u + lane;
      const float v = (part[o] + part[SG_STRIDE + o]) + (part[2u * SG_STRIDE + o] + part[3u * SG_STRIDE + o]);
      sums[(dst_plane + r_base + r) * n + w0 + lane] = v;
    }
  }
}
