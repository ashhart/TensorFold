// DeepSeek V4.1 routed experts: the plan, down and combine of experts_kimi, a gate/up with the reference's rounding.
#include "experts_kimi.metal"

#ifndef TF_CTL
#define TF_CTL 0
#endif

struct DsArgs {
  uint K, N, topk, rows_max;
  float limit;
};

constant constexpr uint DS_KMAX = 5120;

// The reference's act_quant scale exponent for a block's amax: ceil(log2(max(amax, 1e-4) / 448)) from the float's bits.
inline int ds_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

inline float ds_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }

// A magnitude of at most 448 as its nearest E4M3 code, ties to even (codes 0..8: subnormals and the first normal).
inline uint ds_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
  return neg ? (c | 0x80u) : c;
}

// An E4M3 code exactly: its magnitude bits placed as a half's exponent and mantissa, then scaled by 2^8.
inline float ds_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8)))) * 256.0f;
}

inline float ds_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }

// A 32-block of a bf16 row as act_quant leaves it: E4M3 codes into `code`, the power-of-two scale (NaN if not finite).
inline float ds_block(device const uint4* src, thread uchar (&code)[32]) {
  float v[32], amax = 0.0f;
  bool bad = false;
  for (uint q = 0; q < 4; ++q)
    for (uint m = 0; m < 4; ++m) {
      const float2 f = float2(as_type<bfloat2>(src[q][m]));
      v[8 * q + 2 * m] = f.x, v[8 * q + 2 * m + 1] = f.y;
    }
  for (uint j = 0; j < 32; ++j) {
    if (TF_CTL == 1 && !isfinite(v[j])) v[j] = 0.0f;
    bad |= !isfinite(v[j]);
    amax = max(amax, fabs(v[j]));
  }
  const int e = ds_exp(amax);
  for (uint j = 0; j < 32; ++j) code[j] = uchar(ds_code(min(fabs(v[j]) * ds_pow2(-e), 448.0f), signbit(v[j])));
  return bad ? NAN : ds_pow2(e);
}

// The slot's rows as act_quant leaves them (a power-of-two scale a 32-block, E4M3 codes); a non-finite block is NaN.
template <int RP>
inline uint ds_stage(threadgroup uchar* xc, threadgroup float* xs, device const bfloat* X, device const uint* pairs,
                     uint first, uint count, uint r0, uint K, uint topk, uint t) {
  const uint rn = min(uint(RP), count - r0), nb = K / 32;
  for (uint i = t; i < rn * nb; i += 256) {
    const uint r = i / nb, b = i % nb;
    uchar code[32];
    xs[i] = ds_block((device const uint4*)(X + (pairs[first + r0 + r] / topk) * K + 32 * b), code);
    for (uint j = 0; j < 32; ++j) xc[r * K + 32 * b + j] = code[j];
  }
  return rn;
}

// A staged activation as its exact float: an E4M3 code, or the same value already held as a half.
inline float ds_x(uchar c) { return ds_val(c); }
inline float ds_x(half h) { return float(h); }

// Kimi's chains (lane 8o + c: groups c, c+8, ... of output o; 32 codes in order from zero, then scales) over fp8 rows.
template <int RP, typename T>
inline void ds_chains(thread float (&acc)[2][RP], threadgroup const T* xc, threadgroup const float* xs, uint K, uint rn,
                      device const uchar* const thread (&wp)[2], device const uchar* const thread (&ws)[2], uint c) {
  for (int v = 0; v < 2; ++v)
    for (int r = 0; r < RP; ++r) acc[v][r] = 0.0f;
  for (uint g = c; g < K / 32; g += 8) {
    float p[2][RP];
    for (int v = 0; v < 2; ++v)
      for (int r = 0; r < RP; ++r) p[v][r] = 0.0f;
    for (int h = 0; h < 2; ++h) {
      float w[2][16];
      for (int v = 0; v < 2; ++v) {
        const uint2 q = *(device const uint2*)(wp[v] + 16 * g + 8 * h);
        for (int b = 0; b < 8; ++b) {
          const float2 f = k3_fp4_pair(((b < 4 ? q.x : q.y) >> (8 * (b & 3))) & 0xFFu);
          w[v][2 * b] = f.x, w[v][2 * b + 1] = f.y;
        }
      }
      for (int r = 0; r < RP; ++r) {
        if (uint(r) >= rn) break;
        for (int j = 0; j < 16; ++j) {
          const float x = ds_x(xc[r * K + 32 * g + 16 * h + j]);
          for (int v = 0; v < 2; ++v) {
            const float s = fma(x, w[v][j], p[v][r]);
            p[v][r] = TF_CTL == 3 ? float(half(s)) : s;
          }
        }
      }
    }
    for (int v = 0; v < 2; ++v)
      for (int r = 0; r < RP; ++r) {
        acc[v][r] = k3_scaled_fma(p[v][r] * xs[r * (K / 32) + g], ws[v][g], acc[v][r]);
      }
  }
}

// Gate/up's epilogue for rows r0.. of a slot: clamps, silu(gate) * up * route weight, bf16, the block's act_quant.
template <int RP>
inline void ds_up_out(thread float (&acc)[2][RP], threadgroup float (&vals)[RP][32], device bfloat* act,
                      device const float* wts, device const uint* pairs, constant DsArgs& a, uint first, uint r0,
                      uint rn, uint nl, uint n, uint c) {
  for (int r = 0; r < RP; ++r) {
    const float g = ds_clip(float(bfloat(k3_xtree8(acc[0][r]))), -INFINITY, a.limit);
    const float u = ds_clip(float(bfloat(k3_xtree8(acc[1][r]))), -a.limit, a.limit);
    const float v = g / (1.0f + precise::exp(-g)) * u * (uint(r) < rn ? wts[pairs[first + r0 + r]] : 0.0f);
    if (c == 0) vals[r][nl] = TF_CTL == 2 ? v : float(bfloat(v));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int r = 0; r < RP; ++r) {
    if (c != 0 || uint(r) >= rn) continue;
    float amax = 0.0f;
    bool bad = false;
    for (uint j = 0; j < 32; ++j) bad |= !isfinite(vals[r][j]), amax = max(amax, fabs(vals[r][j]));
    const int s = ds_exp(amax);
    const float v = vals[r][nl];
    const float q = ds_val(ds_code(min(fabs(v) * ds_pow2(-s), 448.0f), signbit(v))) * ds_pow2(s);
    act[(first + r0 + r) * a.N + n] = bfloat(bad ? NAN : q);
    if (TF_CTL == 4 && n == 0 && first + r0 + r == 0) act[a.rows_max * a.topk * a.N] = bfloat(1.0f);
  }
}

// Gate and up of the slot's pairs: bf16 projections, clamps, silu(gate) * up * route weight, bf16, then act_quant.
template <int RP>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_up(
    device const bfloat* X [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* act [[buffer(5)]], constant DsArgs& a [[buffer(6)]],
    device const float* wts [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uchar xc[RP * DS_KMAX];
  threadgroup float xs[RP * (DS_KMAX / 32)], vals[RP][32];
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1], count = slots[3 * tg.y + 2];
  const ExpertPtrs w = table[e];
  const uint nl = sg * 4 + (lane >> 3), n = tg.x * 32 + nl, c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp[2] = {w.w1p + n * rowb, w.w3p + n * rowb};
  device const uchar* const ws[2] = {w.w1s + n * groups, w.w3s + n * groups};
  for (uint r0 = 0; r0 < count; r0 += RP) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rn = ds_stage<RP>(xc, xs, X, pairs, first, count, r0, a.K, a.topk, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[2][RP];
    ds_chains<RP, uchar>(acc, xc, xs, a.K, rn, wp, ws, c);
    ds_up_out<RP>(acc, vals, act, wts, pairs, a, first, r0, rn, nl, n, c);
  }
}

// One 32-lane simdgroup per 32-element block, one element a lane (no inner loop).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_xp_quant(
    device const bfloat* X [[buffer(0)]], device half* XH [[buffer(1)]],
    device float* XS [[buffer(2)]], constant DsArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint nb = a.K / 32u;
  if (tg.x >= nb) return;
  const uint idx = tg.y * a.K + 32u * tg.x + lane;
  float v = float(X[idx]);
  if (TF_CTL == 1 && !isfinite(v)) v = 0.0f;
  const bool bad = simd_any(!isfinite(v));
  const float amax = simd_max(fabs(v));
  const int e = ds_exp(amax);
  const uchar c = uchar(ds_code(min(fabs(v) * ds_pow2(-e), 448.0f), signbit(v)));
  XH[idx] = half(ds_val(c));
  if (lane == 0u) XS[tg.y * nb + tg.x] = bad ? NAN : ds_pow2(e);
}


// A word's eight E2M1 codes as k3_fp4_pair's floats by shifts alone: (e0,e4) (e1,e5) (e2,e6) (e3,e7) a half2 each.
inline void ds_fp4_word(uint u, thread float (&w)[8]) {
  const half2 a = as_type<half2>(((u << 9) & 0x0E000E00u) | ((u << 12) & 0x80008000u));
  const half2 b = as_type<half2>(((u << 5) & 0x0E000E00u) | ((u << 8) & 0x80008000u));
  const half2 c = as_type<half2>(((u << 1) & 0x0E000E00u) | ((u << 4) & 0x80008000u));
  const half2 d = as_type<half2>(((u >> 3) & 0x0E000E00u) | (u & 0x80008000u));
  w[0] = float(a.x), w[4] = float(a.y), w[1] = float(b.x), w[5] = float(b.y);
  w[2] = float(c.x), w[6] = float(c.y), w[3] = float(d.x), w[7] = float(d.y);
}

// A row staged a 32-value group on a stride of 40 (16-bit values), so the eight chains of an output read apart.
constant constexpr uint DS_GS = 40;

// tf_dsv41_xp_up over tf_dsv41_xp_quant's values for the slots of one row: the same chains and epilogue.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_upc_one(
    device const half* XH [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* act [[buffer(5)]], constant DsArgs& a [[buffer(6)]],
    device const float* wts [[buffer(7)]], device const float* XS [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  (void)t;
  threadgroup float vals[1][32];
  if (tg.y >= nslots[0] || slots[3 * tg.y + 2] != 1) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1];
  const ExpertPtrs w = table[e];
  const uint nl = sg * 4 + (lane >> 3), n = tg.x * 32 + nl, c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp[2] = {w.w1p + n * rowb, w.w3p + n * rowb};
  device const uchar* const ws[2] = {w.w1s + n * groups, w.w3s + n * groups};
  const uint row = pairs[first] / a.topk;
  const device half4* xbase = (const device half4*)(XH + ulong(row) * a.K);
  const device float* xsbase = XS + ulong(row) * groups;
  float acc[2][1] = {{0.0f}, {0.0f}};
  for (uint g = c; g < groups; g += 8) {
    uint2 q[2][2];
    for (int v = 0; v < 2; ++v) q[v][0] = *(device const uint2*)(wp[v] + 16 * g), q[v][1] = *(device const uint2*)(wp[v] + 16 * g + 8);
    const device half4* x = xbase + 8u * g;
    float p[2] = {0.0f, 0.0f};
    for (int h = 0; h < 2; ++h) {
      float wv[2][16];
      for (int v = 0; v < 2; ++v) {
        float lo[8], hi[8];
        ds_fp4_word(q[v][h].x, lo);
        ds_fp4_word(q[v][h].y, hi);
        for (int j = 0; j < 8; ++j) wv[v][j] = lo[j], wv[v][8 + j] = hi[j];
      }
      for (int i = 0; i < 4; ++i) {
        const float4 x4 = float4(x[4 * h + i]);
        if (TF_CTL == 3) {
          for (int j = 0; j < 4; ++j)
            for (int v = 0; v < 2; ++v)
              p[v] = float(half(fma(x4[j], wv[v][4 * i + j], p[v])));
        } else {
#if defined(TF_DSV41_TURBO) && TF_DSV41_TURBO
          p[0] += dot(x4, float4(wv[0][4 * i], wv[0][4 * i + 1], wv[0][4 * i + 2], wv[0][4 * i + 3]));
          p[1] += dot(x4, float4(wv[1][4 * i], wv[1][4 * i + 1], wv[1][4 * i + 2], wv[1][4 * i + 3]));
#else
          for (int j = 0; j < 4; ++j)
            for (int v = 0; v < 2; ++v) p[v] = fma(x4[j], wv[v][4 * i + j], p[v]);
#endif
        }
      }
    }
    const float xsg = xsbase[g];
    for (int v = 0; v < 2; ++v) acc[v][0] = k3_scaled_fma(p[v] * xsg, ws[v][g], acc[v][0]);
  }
  ds_up_out<1>(acc, vals, act, wts, pairs, a, first, 0, 1, nl, n, c);
}

// NW matrices' chains over RP rows of a slot, each group decoded once for all rows; a row's chain is the one-row one's.
template <uint RP, uint NW, typename T, bool DOWN>
inline void ds_rows_chains(thread float (&acc)[NW][RP], device const T* X, device const float* XS,
                           const thread uint (&src)[RP], uint K, device const uchar* const thread (&wp)[NW],
                           device const uchar* const thread (&ws)[NW], uint c) {
  const uint G = K / 32;
  for (uint v = 0; v < NW; ++v)
    for (uint r = 0; r < RP; ++r) acc[v][r] = 0.0f;
  for (uint g = c; g < (DOWN && TF_CTL == 2 ? G - 1 : G); g += 8) {
    float p[NW][RP];
    for (uint v = 0; v < NW; ++v)
      for (uint r = 0; r < RP; ++r) p[v][r] = 0.0f;
    for (int h = 0; h < 2; ++h) {
      float w[NW][16];
      for (uint v = 0; v < NW; ++v) {
        const uint2 q = *(device const uint2*)(wp[v] + 16 * g + 8 * h);
        float lo[8], hi[8];
        ds_fp4_word(q.x, lo);
        ds_fp4_word(q.y, hi);
        for (int j = 0; j < 8; ++j) w[v][j] = lo[j], w[v][8 + j] = hi[j];
      }
      for (uint r = 0; r < RP; ++r) {
        const uint sr = TF_CTL == 6 ? src[0] : src[r];
        device const vec<T, 4>* x = (device const vec<T, 4>*)(X + ulong(sr) * K + 32 * g + 16 * h);
        for (int i = 0; i < 4; ++i) {
          float4 x4 = float4(x[i]);
          if (DOWN && TF_CTL == 1) x4 = select(x4, float4(0.0f), !isfinite(x4));
          if (TF_CTL == 3) {
            for (int j = 0; j < 4; ++j)
              for (uint v = 0; v < NW; ++v)
                p[v][r] = float(half(fma(x4[j], w[v][4 * i + j], p[v][r])));
          } else {
#if defined(TF_DSV41_TURBO) && TF_DSV41_TURBO
            for (uint v = 0; v < NW; ++v)
              p[v][r] += dot(x4, float4(w[v][4 * i], w[v][4 * i + 1], w[v][4 * i + 2], w[v][4 * i + 3]));
#else
            for (int j = 0; j < 4; ++j)
              for (uint v = 0; v < NW; ++v) p[v][r] = fma(x4[j], w[v][4 * i + j], p[v][r]);
#endif
          }
        }
      }
    }
    for (uint v = 0; v < NW; ++v)
      for (uint r = 0; r < RP; ++r)
        acc[v][r] = k3_scaled_fma(DOWN ? p[v][r] : p[v][r] * XS[src[r] * G + g], ws[v][g], acc[v][r]);
  }
}

// Rows a pass takes for m rows left: 2, 4, 6 or 8 (gate/up) or 2, 4 (down); extra rows repeat the last, unwritten.
inline uint ds_tier(uint m, bool down) { return m <= 2 ? 2u : m <= 4 || down ? 4u : m <= 6 ? 6u : 8u; }

// Gate/up of rows r0..r0+rn of a slot over tf_dsv41_xp_quant's values, one weight decode for all, then the epilogue.
template <uint RP>
inline void ds_upc_pass(threadgroup float* vals, device const half* XH, device const float* XS,
                        device const uint* pairs, device bfloat* act, constant DsArgs& a, device const float* wts,
                        device const uchar* const thread (&wp)[2], device const uchar* const thread (&ws)[2],
                        uint first, uint r0, uint rn, uint nl, uint n, uint c) {
  uint src[RP];
  for (uint r = 0; r < RP; ++r) src[r] = pairs[first + r0 + min(r, rn - 1)] / a.topk;
  float acc[2][RP];
  ds_rows_chains<RP, 2, half, false>(acc, XH, XS, src, a.K, wp, ws, c);
  ds_up_out<RP>(acc, *(threadgroup float(*)[RP][32])vals, act, wts, pairs, a, first, r0, rn, nl, n, c);
}

// upc_rows for RP <= 4 (DSpark narrow passes of 2-4 rows) without the RP=6/8 register spills.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_upc_rows4(
    device const half* XH [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* act [[buffer(5)]], constant DsArgs& a [[buffer(6)]],
    device const float* wts [[buffer(7)]], device const float* XS [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float vals[4 * 32];
  if (tg.y >= nslots[0] || slots[3 * tg.y + 2] < 2) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1], count = slots[3 * tg.y + 2];
  const ExpertPtrs w = table[e];
  const uint nl = sg * 4 + (lane >> 3), n = tg.x * 32 + nl, c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp[2] = {w.w1p + n * rowb, w.w3p + n * rowb};
  device const uchar* const ws[2] = {w.w1s + n * groups, w.w3s + n * groups};
  for (uint r0 = 0, rp; r0 < count; r0 += rp) {
    rp = (count - r0) <= 2u ? 2u : 4u;
    const uint rn = min(rp, count - r0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rp == 2u) ds_upc_pass<2>(vals, XH, XS, pairs, act, a, wts, wp, ws, first, r0, rn, nl, n, c);
    else ds_upc_pass<4>(vals, XH, XS, pairs, act, a, wts, wp, ws, first, r0, rn, nl, n, c);
  }
}

// tf_dsv41_xp_upc_one for the slots of 2 to 16 rows: each row's bits as alone, whatever rows share its pass.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_upc_rows(
    device const half* XH [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* act [[buffer(5)]], constant DsArgs& a [[buffer(6)]],
    device const float* wts [[buffer(7)]], device const float* XS [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float vals[8 * 32];
  if (tg.y >= nslots[0] || slots[3 * tg.y + 2] < 2) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1], count = slots[3 * tg.y + 2];
  const ExpertPtrs w = table[e];
  const uint nl = sg * 4 + (lane >> 3), n = tg.x * 32 + nl, c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp[2] = {w.w1p + n * rowb, w.w3p + n * rowb};
  device const uchar* const ws[2] = {w.w1s + n * groups, w.w3s + n * groups};
  for (uint r0 = 0, rp; r0 < count; r0 += rp) {
    rp = ds_tier(count - r0, false);
    const uint rn = min(rp, count - r0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rp == 2) ds_upc_pass<2>(vals, XH, XS, pairs, act, a, wts, wp, ws, first, r0, rn, nl, n, c);
    else if (rp == 4) ds_upc_pass<4>(vals, XH, XS, pairs, act, a, wts, wp, ws, first, r0, rn, nl, n, c);
    else if (rp == 6) ds_upc_pass<6>(vals, XH, XS, pairs, act, a, wts, wp, ws, first, r0, rn, nl, n, c);
    else ds_upc_pass<8>(vals, XH, XS, pairs, act, a, wts, wp, ws, first, r0, rn, nl, n, c);
  }
}

// DeepSeek's copy of Kimi K3's down (k3_stage, k3_xp_chains) for one row (ONE) or more, RP rows a pass.
template <int RP, bool ONE>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_down(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* out [[buffer(5)]], constant XpArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[RP * 3072];
  if (tg.y >= nslots[0] || (slots[3 * tg.y + 2] == 1) != ONE) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1], count = slots[3 * tg.y + 2];
  const ExpertPtrs w = table[e];
  const uint n = tg.x * 32 + sg * 4 + (lane >> 3), c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp[1] = {w.w2p + n * rowb};
  device const uchar* const ws[1] = {w.w2s + n * groups};
  for (uint r0 = 0; r0 < count; r0 += RP) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rn = k3_stage<RP>(xs, act, pairs, first, count, r0, a.K, a.topk, false, t, 256);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[1][RP];
    k3_xp_chains<RP, 1>(acc, xs, a.K, rn, wp, ws, c);
    for (int r = 0; r < RP; ++r) {
      const float v = k3_xtree8(acc[0][r]);
      if (c == 0 && uint(r) < rn) out[(first + r0 + r) * a.N + n] = bfloat(v);
      if (TF_CTL == 4 && c == 0 && n == 0 && first + r0 + r == 0) out[a.rows_max * a.topk * a.N] = bfloat(1.0f);
    }
  }
}

// Kimi's down of rows r0..r0+rn of a slot (act by pair position), one weight decode for all rows.
template <uint RP>
inline void ds_down_pass(device const bfloat* act, device bfloat* out, constant XpArgs& a,
                         device const uchar* const thread (&wp)[1], device const uchar* const thread (&ws)[1],
                         uint first, uint r0, uint rn, uint n, uint c) {
  uint src[RP];
  for (uint r = 0; r < RP; ++r) src[r] = first + r0 + min(r, rn - 1);
  float acc[1][RP];
  ds_rows_chains<RP, 1, bfloat, true>(acc, act, nullptr, src, a.K, wp, ws, c);
  for (uint r = 0; r < RP; ++r) {
    const float v = k3_xtree8(acc[0][r]);
    if (c == 0 && r < rn) out[(first + r0 + r) * a.N + n] = bfloat(v);
    if (TF_CTL == 4 && c == 0 && n == 0 && first + r0 + r == 0) out[a.rows_max * a.topk * a.N] = bfloat(1.0f);
  }
}

// tf_dsv41_xp_down_one for the slots of 2 to 16 rows: each row's bits as alone, whatever rows share its pass.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_down_rows(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* out [[buffer(5)]], constant XpArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0] || slots[3 * tg.y + 2] < 2) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1], count = slots[3 * tg.y + 2];
  const ExpertPtrs w = table[e];
  const uint n = tg.x * 32 + sg * 4 + (lane >> 3), c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp[1] = {w.w2p + n * rowb};
  device const uchar* const ws[1] = {w.w2s + n * groups};
  for (uint r0 = 0, rp; r0 < count; r0 += rp) {
    rp = ds_tier(count - r0, true);
    const uint rn = min(rp, count - r0);
    if (rp == 2) ds_down_pass<2>(act, out, a, wp, ws, first, r0, rn, n, c);
    else ds_down_pass<4>(act, out, a, wp, ws, first, r0, rn, n, c);
  }
}

#define DS_UP(RP) \
  template [[host_name("tf_dsv41_xp_up_r" #RP)]] [[kernel]] decltype(tf_dsv41_xp_up<RP>) tf_dsv41_xp_up<RP>;
DS_UP(1)
DS_UP(2)
DS_UP(4)

// One group of a down chain over bf16 x: 32 codes from zero in k3_xp_chains' order, then its scaled fma.
inline float ds_dgroup(float acc, device const uchar* q, threadgroup const ushort4* x, uchar s) {
  const uint2 q0 = *(device const uint2*)q, q1 = *(device const uint2*)(q + 8);
  float p = 0.0f;
  for (int h = 0; h < 2; ++h) {
    float lo[8], hi[8];
    ds_fp4_word(h == 0 ? q0.x : q1.x, lo);
    ds_fp4_word(h == 0 ? q0.y : q1.y, hi);
    for (int i = 0; i < 4; ++i) {
      float4 x4 = float4(as_type<bfloat4>(x[4 * h + i]));
      if (TF_CTL == 1) x4 = select(x4, float4(0.0f), !isfinite(x4));
      for (int j = 0; j < 4; ++j) {
        const float s2 = fma(x4[j], 4 * i + j < 8 ? lo[4 * i + j] : hi[4 * i + j - 8], p);
        p = TF_CTL == 3 ? float(half(s2)) : s2;
      }
    }
  }
  return k3_scaled_fma(p, s, acc);
}

// tf_dsv41_xp_down_one without threadgroup memory: direct bfloat4 loads and a float4 dot.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_down_one(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* out [[buffer(5)]], constant XpArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  (void)t;
  if (tg.y >= nslots[0] || slots[3 * tg.y + 2] != 1) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1];
  const ExpertPtrs w = table[e];
  const uint n = tg.x * 32 + sg * 4 + (lane >> 3), c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  const device bfloat4* xbase = (const device bfloat4*)(act + ulong(first) * a.K);
  device const uchar* wp = w.w2p + n * rowb;
  device const uchar* ws = w.w2s + n * groups;
  float acc = 0.0f;
  for (uint g = c; g < (TF_CTL == 2 ? groups - 1 : groups); g += 8) {
    const uint2 q0 = *(device const uint2*)(wp + 16 * g);
    const uint2 q1 = *(device const uint2*)(wp + 16 * g + 8);
    const device bfloat4* x = xbase + 8u * g;
    float p = 0.0f;
    for (int h = 0; h < 2; ++h) {
      float lo[8], hi[8];
      ds_fp4_word(h == 0 ? q0.x : q1.x, lo);
      ds_fp4_word(h == 0 ? q0.y : q1.y, hi);
      for (int i = 0; i < 4; ++i) {
        float4 x4 = float4(x[4 * h + i]);
        if (TF_CTL == 1) x4 = select(x4, float4(0.0f), !isfinite(x4));
        if (TF_CTL == 3) {
          for (int j = 0; j < 4; ++j)
            p = float(half(fma(x4[j], 4 * i + j < 8 ? lo[4 * i + j] : hi[4 * i + j - 8], p)));
        } else {
#if defined(TF_DSV41_TURBO) && TF_DSV41_TURBO
          const float4 w4 = i < 2 ? float4(lo[4 * i], lo[4 * i + 1], lo[4 * i + 2], lo[4 * i + 3])
                                  : float4(hi[4 * (i - 2)], hi[4 * (i - 2) + 1], hi[4 * (i - 2) + 2], hi[4 * (i - 2) + 3]);
          p += dot(x4, w4);
#else
          for (int j = 0; j < 4; ++j)
            p = fma(x4[j], 4 * i + j < 8 ? lo[4 * i + j] : hi[4 * i + j - 8], p);
#endif
        }
      }
    }
    acc = k3_scaled_fma(p, ws[g], acc);
  }
  const float v = k3_xtree8(acc);
  if (c == 0) out[first * a.N + n] = bfloat(v);
  if (TF_CTL == 4 && c == 0 && n == 0 && first == 0) out[a.rows_max * a.topk * a.N] = bfloat(1.0f);
}
