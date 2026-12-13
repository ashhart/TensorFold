// Row-exact 4-bit projections before the M5: 8-row simdgroup-matrix tiles, and a scalar twin for 1-2 rows.
#include <metal_stdlib>
using namespace metal;

// K inputs, N outputs, R rows; one is 1.0 read at run time so the compiler can't fold or reorder the fma sums.
struct TfSqArgs { int K, N, R; float one; };

// The bf16 at index e (0..7) of 8 packed bf16, as fp32.
inline float tf_sq_bf8(uint4 v, int e) {
  const uint w = v[e / 2];
  return as_type<float>((e % 2) ? (w & 0xFFFF0000u) : (w << 16));
}

// A row's 8 inputs summed left to right.
inline float tf_sq_sum8(uint4 v, float one) {
  float t = tf_sq_bf8(v, 0);
  for (int e = 1; e < 8; e++) t = fma(tf_sq_bf8(v, e), one, t);
  return t;
}

// 2^-4s: inputs pre-scaled so a nibble masked in place (code * 2^4s) multiplies to the exact product.
inline float tf_sq_pre(int s) { return as_type<float>(uint(127 - 4 * s) << 23); }

// Floats before the prepass's halves: R rows' group sums, rows padded to pairs and 16 bytes.
inline size_t tf_sq_sum_words(int R, int G) { return (size_t((R + 1) & ~1) * G + 3) & ~size_t(3); }

// Row group sums at XS; with H, per-tile 2^e scaled half X at XH and fp32 sc multiplier 2^(12-e) (0: fp32) at FL.
template <bool H>
inline void tf_sq_prep_impl(const device uint4* X, constant TfSqArgs& a, device uint* FL, device float* XS,
                            uint lane, uint3 tg) {
  const int K = a.K, R = a.R, G = K / 64, g = int(tg.x), row = int(tg.y) * 32 + int(lane);
  const float one = a.one;
  device half* XH = H ? (device half*)(XS + tf_sq_sum_words(R, G)) : nullptr;
  bool fin_norm = true;
  int min_ex = 1000, max_ex = -1000;
  if (row < R) {
    float c[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      const uint4 v = X[size_t(row) * (K / 8) + 8 * g + i];
      c[i] = tf_sq_sum8(v, one);
      if (H) {
        #pragma unroll
        for (int s = 0; s < 8; s++) {
          const float f = tf_sq_bf8(v, s);
          if (f != 0.0f) {
            const uint bexp = (as_type<uint>(f) >> 23) & 0xFFu;
            if (bexp == 0u || bexp == 255u) fin_norm = false;
            else { const int ex = int(bexp) - 127; min_ex = min(min_ex, ex); max_ex = max(max_ex, ex); }
          }
        }
      }
    }
    const float p0 = fma(c[1], one, c[0]), p1 = fma(c[3], one, c[2]), p2 = fma(c[5], one, c[4]), p3 = fma(c[7], one, c[6]);
    XS[size_t(row) * G + g] = fma(fma(p3, one, p2), one, fma(p1, one, p0));
  }
  if (H) {
    int fn = fin_norm ? 1 : 0;
    #pragma unroll
    for (ushort m = 1; m <= 8; m <<= 1) {
      fn &= simd_shuffle_xor(fn, m);
      min_ex = min(min_ex, simd_shuffle_xor(min_ex, m));
      max_ex = max(max_ex, simd_shuffle_xor(max_ex, m));
    }
    int e = 0;
    uint fl = 0u;
    if (fn != 0) {
      if (max_ex == -1000) fl = 0x45800000u;
      else {
        const int lo = max(0, -14 - min_ex), hi = min(20, 15 - max_ex);
        if (lo <= hi) { e = lo; fl = uint(127 + 12 - e) << 23; }
      }
    }
    const int t = int(tg.y) * 2 + int(lane) / 16;
    if ((lane & 15u) == 0u && t * 16 < R) FL[size_t(t) * G + g] = fl;
    if (row < ((R + 1) & ~1)) {
      const float xmul = as_type<float>(uint(127 + e) << 23);
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        const uint4 v = row < R ? X[size_t(row) * (K / 8) + 8 * g + i] : uint4(0);
        #pragma unroll
        for (int s = 0; s < 8; s++) XH[((size_t(row) / 2) * K + 64 * g + 8 * i + s) * 2 + (row % 2)] = half(tf_sq_bf8(v, s) * xmul);
      }
    }
  }
}

[[kernel]] void tf_sq_prep_s(const device uint4* X [[buffer(0)]], constant TfSqArgs& a [[buffer(4)]],
                             device float* XS [[buffer(7)]], uint lane [[thread_index_in_simdgroup]],
                             uint3 tg [[threadgroup_position_in_grid]]) { tf_sq_prep_impl<false>(X, a, nullptr, XS, lane, tg); }
[[kernel]] void tf_sq_prep_h(const device uint4* X [[buffer(0)]], constant TfSqArgs& a [[buffer(4)]],
                             device uint* FL [[buffer(6)]], device float* XS [[buffer(7)]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint3 tg [[threadgroup_position_in_grid]]) { tf_sq_prep_impl<true>(X, a, FL, XS, lane, tg); }

// R rows in 8-row tiles, NT 8-column tiles; K chunks c, c + SGS, ... summed by a fixed tree; loops unrolled (+15-20%).
template <int S, int NT, int RT, bool H>
inline void tf_sq_tiles(const device uint4* X, const device uint* W, const device bfloat* SC, const device bfloat* BI,
                        constant TfSqArgs& a, device bfloat* OUT, const device uint* FL, const device float* XS, uint sgi,
                        uint sgs, uint lane, uint3 tg, threadgroup float* red) {
  const int K = a.K, N = a.N, R = a.R, G = K / 64, SGS = int(sgs);
  const float one = a.one;
  const int sg = int(sgi);
  const int qid = int(lane) / 4;
  const int fm = (qid & 4) + ((int(lane) / 2) % 4);
  const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
  const int nb = int(tg.x) * (8 * NT);
  const int rb = int(tg.y) * (8 * RT);
  const device uint2* W2 = (const device uint2*)W;
  const device uint4* XH = H ? (const device uint4*)(XS + tf_sq_sum_words(R, G)) : nullptr;
  int wrow[NT];
  #pragma unroll
  for (int t = 0; t < NT; t++) wrow[t] = min(nb + 8 * t + fm, N - 1);
  int xr0[RT], xr1[RT];
  #pragma unroll
  for (int rt = 0; rt < RT; rt++) {
    xr0[rt] = min(rb + 8 * rt + fn, R - 1);
    xr1[rt] = min(rb + 8 * rt + fn + 1, R - 1);
  }
  for (int c = sg; c < S; c += SGS) {
    float acc[RT][NT][2];
    #pragma unroll
    for (int rt = 0; rt < RT; rt++)
      #pragma unroll
      for (int t = 0; t < NT; t++) { acc[rt][t][0] = 0.0f; acc[rt][t][1] = 0.0f; }
    for (int g = c; g < G; g += S) {
      uint2 wv[NT];
      #pragma unroll
      for (int t = 0; t < NT; t++) wv[t] = W2[size_t(wrow[t]) * (K / 16) + 4 * g + fn / 2];
      uint4 xa[RT], xb[RT];
      float xs0[RT], xs1[RT];
      #pragma unroll
      for (int rt = 0; rt < RT; rt++) {
        if (H) {  // the prepass's sums; X is read below, on the fp32 path only
          xs0[rt] = XS[size_t(xr0[rt]) * G + g]; xs1[rt] = XS[size_t(xr1[rt]) * G + g];
          continue;
        }
        xa[rt] = X[size_t(xr0[rt]) * (K / 8) + 8 * g + fm];
        xb[rt] = X[size_t(xr1[rt]) * (K / 8) + 8 * g + fm];
        float v = tf_sq_sum8(xa[rt], one), u = tf_sq_sum8(xb[rt], one);
        v = fma(simd_shuffle_xor(v, ushort(2)), one, v); u = fma(simd_shuffle_xor(u, ushort(2)), one, u);
        v = fma(simd_shuffle_xor(v, ushort(4)), one, v); u = fma(simd_shuffle_xor(u, ushort(4)), one, u);
        v = fma(simd_shuffle_xor(v, ushort(16)), one, v); u = fma(simd_shuffle_xor(u, ushort(16)), one, u);
        xs0[rt] = v; xs1[rt] = u;
      }
      simdgroup_matrix<float, 8, 8> P[RT][NT];
      #pragma unroll
      for (int rt = 0; rt < RT; rt++)
        #pragma unroll
        for (int t = 0; t < NT; t++) P[rt][t] = simdgroup_matrix<float, 8, 8>(0.0f);
      // H: FL encodes fp32 sc multiplier 2^(12-e) (0 = fp32 fallback) matching 2^e-scaled half X from tf_sq_prep_h.
      const uint fl = H ? FL[size_t(rb / 16) * G + g] : 0u;
      const bool fast = fl != 0u;
      if (fast) {
        uint4 hq0[RT], hq1[RT];  // (row xr0, row xr0 + 1) halves from tf_sq_prep_h
        #pragma unroll
        for (int rt = 0; rt < RT; rt++) {
          const size_t at = ((size_t(xr0[rt]) / 2) * K + 64 * g + 8 * fm) / 4;
          hq0[rt] = XH[at]; hq1[rt] = XH[at + 1];
        }
        #pragma unroll
        for (int s = 0; s < 8; s++) {
          simdgroup_matrix<half, 8, 8> bm[RT];
          #pragma unroll
          for (int rt = 0; rt < RT; rt++) {
            const half2 v = as_type<half2>(s < 4 ? hq0[rt][s] : hq1[rt][s - 4]);
            bm[rt].thread_elements()[0] = v.x; bm[rt].thread_elements()[1] = v.y;
          }
          #pragma unroll
          for (int t = 0; t < NT; t++) {
            simdgroup_matrix<half, 8, 8> am;
            am.thread_elements()[0] = as_type<half>(ushort(0x3400u | ((wv[t].x >> (4 * s)) & 0xFu))) - 0.25h;
            am.thread_elements()[1] = as_type<half>(ushort(0x3400u | ((wv[t].y >> (4 * s)) & 0xFu))) - 0.25h;
            #pragma unroll
            for (int rt = 0; rt < RT; rt++) simdgroup_multiply_accumulate(P[rt][t], am, bm[rt], P[rt][t]);
          }
        }
      } else {
      if (H)
        #pragma unroll
        for (int rt = 0; rt < RT; rt++) {
          xa[rt] = X[size_t(xr0[rt]) * (K / 8) + 8 * g + fm];
          xb[rt] = X[size_t(xr1[rt]) * (K / 8) + 8 * g + fm];
        }
      #pragma unroll
      for (int s = 0; s < 8; s++) {
        const float ps = tf_sq_pre(s);
        const uint mask = 0xFu << (4 * s);
        simdgroup_matrix<float, 8, 8> bm[RT];
        #pragma unroll
        for (int rt = 0; rt < RT; rt++) {
          bm[rt].thread_elements()[0] = tf_sq_bf8(xa[rt], s) * ps;
          bm[rt].thread_elements()[1] = tf_sq_bf8(xb[rt], s) * ps;
        }
        #pragma unroll
        for (int t = 0; t < NT; t++) {
          simdgroup_matrix<float, 8, 8> am;
          am.thread_elements()[0] = float(wv[t].x & mask);
          am.thread_elements()[1] = float(wv[t].y & mask);
          #pragma unroll
          for (int rt = 0; rt < RT; rt++) simdgroup_multiply_accumulate(P[rt][t], am, bm[rt], P[rt][t]);
        }
      }
      }
      #pragma unroll
      for (int t = 0; t < NT; t++) {
        const float sc = fast ? float(SC[size_t(wrow[t]) * G + g]) * as_type<float>(fl) : float(SC[size_t(wrow[t]) * G + g]);
        const float bi = float(BI[size_t(wrow[t]) * G + g]);
        #pragma unroll
        for (int rt = 0; rt < RT; rt++) {
          acc[rt][t][0] = fma(bi, xs0[rt], fma(sc, P[rt][t].thread_elements()[0], acc[rt][t][0]));
          acc[rt][t][1] = fma(bi, xs1[rt], fma(sc, P[rt][t].thread_elements()[1], acc[rt][t][1]));
        }
      }
    }
    if (S == 1) {
      #pragma unroll
      for (int rt = 0; rt < RT; rt++)
        #pragma unroll
        for (int t = 0; t < NT; t++)
          #pragma unroll
          for (int e = 0; e < 2; e++) {
            const int row = rb + 8 * rt + fn + e, n = nb + 8 * t + fm;
            if (row < R && n < N) OUT[size_t(row) * N + n] = bfloat(acc[rt][t][e]);
          }
      return;
    }
    #pragma unroll
    for (int rt = 0; rt < RT; rt++)
      #pragma unroll
      for (int t = 0; t < NT; t++)
        #pragma unroll
        for (int e = 0; e < 2; e++) red[((c * RT + rt) * NT + t) * 64 + int(lane) * 2 + e] = acc[rt][t][e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = sg * 32 + int(lane); idx < RT * NT * 64; idx += SGS * 32) {
    float v[S];
    #pragma unroll
    for (int k = 0; k < S; k++) v[k] = red[k * (RT * NT * 64) + idx];
    #pragma unroll
    for (int w = 1; w < S; w *= 2)
      #pragma unroll
      for (int k = 0; k + w < S; k += 2 * w) v[k] = fma(v[k + w], one, v[k]);
    const int rt = idx / (NT * 64), t = (idx / 64) % NT, l = (idx % 64) / 2, e = idx % 2;
    const int lq = l / 4;
    const int row = rb + 8 * rt + (lq & 2) * 2 + (l % 2) * 2 + e, n = nb + 8 * t + (lq & 4) + ((l / 2) % 4);
    if (row < R && n < N) OUT[size_t(row) * N + n] = bfloat(v[0]);
  }
}

template <int S, int NT, int RT>
[[kernel]] void tf_sq_mma(const device uint4* X [[buffer(0)]],
                          const device uint* W [[buffer(1)]],
                          const device bfloat* SC [[buffer(2)]],
                          const device bfloat* BI [[buffer(3)]],
                          constant TfSqArgs& a [[buffer(4)]],
                          device bfloat* OUT [[buffer(5)]],
                          uint sgi [[simdgroup_index_in_threadgroup]],
                          uint sgs [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red[S > 1 ? S * RT * NT * 64 : 1];
  tf_sq_tiles<S, NT, RT, false>(X, W, SC, BI, a, OUT, nullptr, nullptr, sgi, sgs, lane, tg, red);
}

// tf_sq_mma's bits through half operands where tf_sq_fits's words (FL) allow, X's sums and halves from tf_sq_prep_h.
template <int S, int NT, int RT>
[[kernel]] void tf_sq_mmh(const device uint4* X [[buffer(0)]],
                          const device uint* W [[buffer(1)]],
                          const device bfloat* SC [[buffer(2)]],
                          const device bfloat* BI [[buffer(3)]],
                          constant TfSqArgs& a [[buffer(4)]],
                          device bfloat* OUT [[buffer(5)]],
                          const device uint* FL [[buffer(6)]],
                          const device float* XS [[buffer(7)]],
                          uint sgi [[simdgroup_index_in_threadgroup]],
                          uint sgs [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red[S > 1 ? S * RT * NT * 64 : 1];
  tf_sq_tiles<S, NT, RT, true>(X, W, SC, BI, a, OUT, FL, XS, sgi, sgs, lane, tg, red);
}

// tf_sq_mma's bits with P adjacent K chunks a simdgroup, the tree's first levels in registers; XP: tf_sq_prep_s's sums.
template <int S, int NT, int RT, int P, bool XP, bool H = false>
inline void tf_sq_pairs(const device uint4* X, const device uint* W, const device bfloat* SC, const device bfloat* BI,
                        constant TfSqArgs& a, device bfloat* OUT, const device uint* FL, const device float* XS,
                        uint sgi, uint lane, uint3 tg, threadgroup float* red) {
  constexpr int SG = S / P;
  const int K = a.K, N = a.N, R = a.R, G = K / 64;
  const float one = a.one;
  const int sg = int(sgi);
  const int qid = int(lane) / 4;
  const int fm = (qid & 4) + ((int(lane) / 2) % 4);
  const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
  const int nb = int(tg.x) * (8 * NT);
  const int rb = int(tg.y) * (8 * RT);
  const device uint2* W2 = (const device uint2*)W;
  const device uint4* XH = H ? (const device uint4*)(XS + tf_sq_sum_words(R, G)) : nullptr;
  int wrow[NT];
  #pragma unroll
  for (int t = 0; t < NT; t++) wrow[t] = min(nb + 8 * t + fm, N - 1);
  int xr0[RT], xr1[RT];
  #pragma unroll
  for (int rt = 0; rt < RT; rt++) {
    xr0[rt] = min(rb + 8 * rt + fn, R - 1);
    xr1[rt] = min(rb + 8 * rt + fn + 1, R - 1);
  }
  float acc[P][RT][NT][2];
  #pragma unroll
  for (int p = 0; p < P; p++)
    #pragma unroll
    for (int rt = 0; rt < RT; rt++)
      #pragma unroll
      for (int t = 0; t < NT; t++) { acc[p][rt][t][0] = 0.0f; acc[p][rt][t][1] = 0.0f; }
  for (int g0 = sg * P; g0 < G; g0 += S) {
    #pragma unroll
    for (int p = 0; p < P; p++) {
      const int g = g0 + p;  // chunk sg * P + p's next group
      if (g >= G) break;
      uint2 wv[NT];
      #pragma unroll
      for (int t = 0; t < NT; t++) wv[t] = W2[size_t(wrow[t]) * (K / 16) + 4 * g + fn / 2];
      uint4 xa[RT], xb[RT];
      float xs0[RT], xs1[RT];
      #pragma unroll
      for (int rt = 0; rt < RT; rt++) {
        if (H) {
          xs0[rt] = XS[size_t(xr0[rt]) * G + g]; xs1[rt] = XS[size_t(xr1[rt]) * G + g];
          continue;
        }
        xa[rt] = X[size_t(xr0[rt]) * (K / 8) + 8 * g + fm];
        xb[rt] = X[size_t(xr1[rt]) * (K / 8) + 8 * g + fm];
        if (XP) {
          xs0[rt] = XS[size_t(xr0[rt]) * G + g]; xs1[rt] = XS[size_t(xr1[rt]) * G + g];
          continue;
        }
        float v = tf_sq_sum8(xa[rt], one), u = tf_sq_sum8(xb[rt], one);
        v = fma(simd_shuffle_xor(v, ushort(2)), one, v); u = fma(simd_shuffle_xor(u, ushort(2)), one, u);
        v = fma(simd_shuffle_xor(v, ushort(4)), one, v); u = fma(simd_shuffle_xor(u, ushort(4)), one, u);
        v = fma(simd_shuffle_xor(v, ushort(16)), one, v); u = fma(simd_shuffle_xor(u, ushort(16)), one, u);
        xs0[rt] = v; xs1[rt] = u;
      }
      simdgroup_matrix<float, 8, 8> Q[RT][NT];
      #pragma unroll
      for (int rt = 0; rt < RT; rt++)
        #pragma unroll
        for (int t = 0; t < NT; t++) Q[rt][t] = simdgroup_matrix<float, 8, 8>(0.0f);
      const uint fl = H ? FL[size_t(rb / 16) * G + g] : 0u;
      const bool fast = fl != 0u;
      if (fast) {
        uint4 hq0[RT], hq1[RT];
        #pragma unroll
        for (int rt = 0; rt < RT; rt++) {
          const size_t at = ((size_t(xr0[rt]) / 2) * K + 64 * g + 8 * fm) / 4;
          hq0[rt] = XH[at]; hq1[rt] = XH[at + 1];
        }
        #pragma unroll
        for (int s = 0; s < 8; s++) {
          simdgroup_matrix<half, 8, 8> bm[RT];
          #pragma unroll
          for (int rt = 0; rt < RT; rt++) {
            const half2 v = as_type<half2>(s < 4 ? hq0[rt][s] : hq1[rt][s - 4]);
            bm[rt].thread_elements()[0] = v.x; bm[rt].thread_elements()[1] = v.y;
          }
          #pragma unroll
          for (int t = 0; t < NT; t++) {
            simdgroup_matrix<half, 8, 8> am;
            am.thread_elements()[0] = as_type<half>(ushort(0x3400u | ((wv[t].x >> (4 * s)) & 0xFu))) - 0.25h;
            am.thread_elements()[1] = as_type<half>(ushort(0x3400u | ((wv[t].y >> (4 * s)) & 0xFu))) - 0.25h;
            #pragma unroll
            for (int rt = 0; rt < RT; rt++) simdgroup_multiply_accumulate(Q[rt][t], am, bm[rt], Q[rt][t]);
          }
        }
      } else {
      if (H)
        #pragma unroll
        for (int rt = 0; rt < RT; rt++) {
          xa[rt] = X[size_t(xr0[rt]) * (K / 8) + 8 * g + fm];
          xb[rt] = X[size_t(xr1[rt]) * (K / 8) + 8 * g + fm];
        }
      #pragma unroll
      for (int s = 0; s < 8; s++) {
        const float ps = tf_sq_pre(s);
        const uint mask = 0xFu << (4 * s);
        simdgroup_matrix<float, 8, 8> bm[RT];
        #pragma unroll
        for (int rt = 0; rt < RT; rt++) {
          bm[rt].thread_elements()[0] = tf_sq_bf8(xa[rt], s) * ps;
          bm[rt].thread_elements()[1] = tf_sq_bf8(xb[rt], s) * ps;
        }
        #pragma unroll
        for (int t = 0; t < NT; t++) {
          simdgroup_matrix<float, 8, 8> am;
          am.thread_elements()[0] = float(wv[t].x & mask);
          am.thread_elements()[1] = float(wv[t].y & mask);
          #pragma unroll
          for (int rt = 0; rt < RT; rt++) simdgroup_multiply_accumulate(Q[rt][t], am, bm[rt], Q[rt][t]);
        }
      }
      }
      #pragma unroll
      for (int t = 0; t < NT; t++) {
        const float sc = fast ? float(SC[size_t(wrow[t]) * G + g]) * as_type<float>(fl) : float(SC[size_t(wrow[t]) * G + g]);
        const float bi = float(BI[size_t(wrow[t]) * G + g]);
        #pragma unroll
        for (int rt = 0; rt < RT; rt++) {
          acc[p][rt][t][0] = fma(bi, xs0[rt], fma(sc, Q[rt][t].thread_elements()[0], acc[p][rt][t][0]));
          acc[p][rt][t][1] = fma(bi, xs1[rt], fma(sc, Q[rt][t].thread_elements()[1], acc[p][rt][t][1]));
        }
      }
    }
  }
  #pragma unroll
  for (int w = 1; w < P; w *= 2)  // the tree's levels inside this simdgroup's chunks
    #pragma unroll
    for (int k = 0; k + w < P; k += 2 * w)
      #pragma unroll
      for (int rt = 0; rt < RT; rt++)
        #pragma unroll
        for (int t = 0; t < NT; t++)
          #pragma unroll
          for (int e = 0; e < 2; e++) acc[k][rt][t][e] = fma(acc[k + w][rt][t][e], one, acc[k][rt][t][e]);
  if (SG == 1) {
    #pragma unroll
    for (int rt = 0; rt < RT; rt++)
      #pragma unroll
      for (int t = 0; t < NT; t++)
        #pragma unroll
        for (int e = 0; e < 2; e++) {
          const int row = rb + 8 * rt + fn + e, n = nb + 8 * t + fm;
          if (row < R && n < N) OUT[size_t(row) * N + n] = bfloat(acc[0][rt][t][e]);
        }
    return;
  }
  #pragma unroll
  for (int rt = 0; rt < RT; rt++)
    #pragma unroll
    for (int t = 0; t < NT; t++)
      #pragma unroll
      for (int e = 0; e < 2; e++) red[((sg * RT + rt) * NT + t) * 64 + int(lane) * 2 + e] = acc[0][rt][t][e];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = sg * 32 + int(lane); idx < RT * NT * 64; idx += SG * 32) {
    float v[SG];
    #pragma unroll
    for (int k = 0; k < SG; k++) v[k] = red[k * (RT * NT * 64) + idx];
    #pragma unroll
    for (int w = 1; w < SG; w *= 2)  // the tree's remaining levels, over chunks 0, P, 2P, ...
      #pragma unroll
      for (int k = 0; k + w < SG; k += 2 * w) v[k] = fma(v[k + w], one, v[k]);
    const int rt = idx / (NT * 64), t = (idx / 64) % NT, l = (idx % 64) / 2, e = idx % 2;
    const int lq = l / 4;
    const int row = rb + 8 * rt + (lq & 2) * 2 + (l % 2) * 2 + e, n = nb + 8 * t + (lq & 4) + ((l / 2) % 4);
    if (row < R && n < N) OUT[size_t(row) * N + n] = bfloat(v[0]);
  }
}

template <int S, int NT, int RT, int P>
[[kernel]] void tf_sq_mmp(const device uint4* X [[buffer(0)]], const device uint* W [[buffer(1)]],
                          const device bfloat* SC [[buffer(2)]], const device bfloat* BI [[buffer(3)]],
                          constant TfSqArgs& a [[buffer(4)]], device bfloat* OUT [[buffer(5)]],
                          uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red[S / P > 1 ? S / P * RT * NT * 64 : 1];
  tf_sq_pairs<S, NT, RT, P, false, false>(X, W, SC, BI, a, OUT, nullptr, nullptr, sgi, lane, tg, red);
}

// tf_sq_mmp with X's group sums from tf_sq_prep_s.
template <int S, int NT, int RT, int P>
[[kernel]] void tf_sq_mmx(const device uint4* X [[buffer(0)]], const device uint* W [[buffer(1)]],
                          const device bfloat* SC [[buffer(2)]], const device bfloat* BI [[buffer(3)]],
                          constant TfSqArgs& a [[buffer(4)]], device bfloat* OUT [[buffer(5)]],
                          const device float* XS [[buffer(7)]], uint sgi [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red[S / P > 1 ? S / P * RT * NT * 64 : 1];
  tf_sq_pairs<S, NT, RT, P, true, false>(X, W, SC, BI, a, OUT, nullptr, XS, sgi, lane, tg, red);
}

// tf_sq_mmp's bits through half operands where tf_sq_prep_h allows, X's sums and scaled halves from tf_sq_prep_h.
template <int S, int NT, int RT, int P>
[[kernel]] void tf_sq_mmxh(const device uint4* X [[buffer(0)]], const device uint* W [[buffer(1)]],
                           const device bfloat* SC [[buffer(2)]], const device bfloat* BI [[buffer(3)]],
                           constant TfSqArgs& a [[buffer(4)]], device bfloat* OUT [[buffer(5)]],
                           const device uint* FL [[buffer(6)]], const device float* XS [[buffer(7)]],
                           uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red[S / P > 1 ? S / P * RT * NT * 64 : 1];
  tf_sq_pairs<S, NT, RT, P, true, true>(X, W, SC, BI, a, OUT, FL, XS, sgi, lane, tg, red);
}

// 1-2 rows over the same weight loads: each lane runs one chunk of NR outputs with the MMA kernel's chains.
template <int S, int NR, int XB, int RS>
[[kernel]] void tf_sq_scalar(const device uint4* X [[buffer(0)]],
                             const device uint* W [[buffer(1)]],
                             const device bfloat* SC [[buffer(2)]],
                             const device bfloat* BI [[buffer(3)]],
                             constant TfSqArgs& a [[buffer(4)]],
                             device bfloat* OUT [[buffer(5)]],
                             uint sgi [[simdgroup_index_in_threadgroup]],
                             uint sgs [[simdgroups_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr int XP = 76;  // floats a staged group: 64 inputs, 8 word sums, pad (bank spread)
  constexpr int SLOTS = 32 / S;
  threadgroup float xs[RS * XB * XP];
  const int K = a.K, N = a.N, G = K / 64, SGS = int(sgs);
  const float one = a.one;
  const int tid = int(sgi) * 32 + int(lane);
  const int c = int(lane) % S;
  const int n0 = (int(tg.x) * SGS + int(sgi)) * (SLOTS * NR) + int(lane) / S;
  const device uint4* wr[NR];
  const device bfloat* sr[NR];
  const device bfloat* br[NR];
  float acc[NR][RS];
  for (int u = 0; u < NR; u++) {
    const int nn = min(n0 + SLOTS * u, N - 1);
    wr[u] = (const device uint4*)(W + size_t(nn) * (K / 8));
    sr[u] = SC + size_t(nn) * G;
    br[u] = BI + size_t(nn) * G;
    for (int r = 0; r < RS; r++) acc[u][r] = 0.0f;
  }
  uint4 nw[NR][2];
  for (int u = 0; u < NR; u++)
    for (int h = 0; h < 2; h++) nw[u][h] = c < G ? wr[u][2 * c + h] : uint4(0);
  for (int b0 = 0; b0 < G; b0 += XB) {
    const int nbk = min(XB, G - b0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = tid; idx < RS * nbk * 8; idx += SGS * 32) {
      const int r = RS == 1 ? 0 : idx / (nbk * 8);
      const int gl = (RS == 1 ? idx : idx - r * (nbk * 8)) / 8, j = idx % 8;
      const uint4 v = X[size_t(r) * (K / 8) + 8 * (b0 + gl) + j];
      threadgroup float* xr = xs + r * (XB * XP) + gl * XP;
      for (int e = 0; e < 8; e++) xr[8 * e + j] = tf_sq_bf8(v, e) * tf_sq_pre(e);
      xr[64 + j] = tf_sq_sum8(v, one);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = b0 + c; g < b0 + nbk; g += S) {
      uint4 wv[NR][2];
      for (int u = 0; u < NR; u++)
        for (int h = 0; h < 2; h++) wv[u][h] = nw[u][h];
      if (g + S < G)
        for (int u = 0; u < NR; u++)
          for (int h = 0; h < 2; h++) nw[u][h] = wr[u][2 * (g + S) + h];
      float xsum[RS];
      float P[NR][RS];
      for (int r = 0; r < RS; r++) {
        const threadgroup float* xg = xs + r * (XB * XP) + (g - b0) * XP;
        const float4 p0 = *(const threadgroup float4*)(xg + 64);
        const float4 p1 = *(const threadgroup float4*)(xg + 68);
        xsum[r] = fma(fma(p0.w, one, p0.z), one, fma(p0.y, one, p0.x));
        xsum[r] = fma(fma(fma(p1.w, one, p1.z), one, fma(p1.y, one, p1.x)), one, xsum[r]);
        for (int u = 0; u < NR; u++) P[u][r] = 0.0f;
      }
      for (int s = 0; s < 8; s++) {
        float xq[RS][8];
        for (int r = 0; r < RS; r++) {
          const threadgroup float* xg = xs + r * (XB * XP) + (g - b0) * XP + 8 * s;
          const float4 lo = *(const threadgroup float4*)(xg), hi = *(const threadgroup float4*)(xg + 4);
          xq[r][0] = lo.x; xq[r][1] = lo.y; xq[r][2] = lo.z; xq[r][3] = lo.w;
          xq[r][4] = hi.x; xq[r][5] = hi.y; xq[r][6] = hi.z; xq[r][7] = hi.w;
        }
        for (int u = 0; u < NR; u++)
          for (int i = 0; i < 8; i++) {
            const float q = float(wv[u][i / 4][i % 4] & (0xFu << (4 * s)));
            for (int r = 0; r < RS; r++) P[u][r] = fma(xq[r][i], q, P[u][r]);
          }
      }
      for (int u = 0; u < NR; u++) {
        const float sc = float(sr[u][g]), bi = float(br[u][g]);
        for (int r = 0; r < RS; r++) {
          acc[u][r] = fma(sc, P[u][r], acc[u][r]);
          acc[u][r] = fma(bi, xsum[r], acc[u][r]);
        }
      }
    }
  }
  for (int u = 0; u < NR; u++)
    for (int r = 0; r < RS; r++) {
      float v = acc[u][r];
      for (int m = 1; m < S; m <<= 1) v = fma(simd_shuffle_xor(v, ushort(m)), one, v);
      const int n = n0 + SLOTS * u;
      if (n < N && c == 0) OUT[size_t(r) * N + n] = bfloat(v);
    }
}

#define TF_SQ_MMA(S, NT, RT) template [[host_name("tf_sq_mma_" #S "_" #NT "_" #RT)]] [[kernel]] decltype(tf_sq_mma<S, NT, RT>) tf_sq_mma<S, NT, RT>;
#define TF_SQ_MMH(S, NT, RT) template [[host_name("tf_sq_mmh_" #S "_" #NT "_" #RT)]] [[kernel]] decltype(tf_sq_mmh<S, NT, RT>) tf_sq_mmh<S, NT, RT>;
TF_SQ_MMH(8, 1, 1) TF_SQ_MMH(8, 2, 1) TF_SQ_MMH(8, 4, 1) TF_SQ_MMH(8, 1, 2) TF_SQ_MMH(8, 2, 2) TF_SQ_MMH(8, 4, 2)
TF_SQ_MMA(8, 1, 1) TF_SQ_MMA(8, 2, 1) TF_SQ_MMA(8, 4, 1) TF_SQ_MMA(8, 1, 2) TF_SQ_MMA(8, 2, 2) TF_SQ_MMA(8, 4, 2)
TF_SQ_MMA(16, 1, 1) TF_SQ_MMA(16, 2, 1) TF_SQ_MMA(16, 4, 1) TF_SQ_MMA(16, 1, 2) TF_SQ_MMA(16, 2, 2)
TF_SQ_MMA(32, 1, 1) TF_SQ_MMA(32, 2, 1) TF_SQ_MMA(32, 1, 2)
#define TF_SQ_MMP(S, NT, RT, P) template [[host_name("tf_sq_mmp_" #S "_" #NT "_" #RT "_" #P)]] [[kernel]] decltype(tf_sq_mmp<S, NT, RT, P>) tf_sq_mmp<S, NT, RT, P>;
#define TF_SQ_MMX(S, NT, RT, P) template [[host_name("tf_sq_mmx_" #S "_" #NT "_" #RT "_" #P)]] [[kernel]] decltype(tf_sq_mmx<S, NT, RT, P>) tf_sq_mmx<S, NT, RT, P>;
#define TF_SQ_MMXH(S, NT, RT, P) template [[host_name("tf_sq_mmxh_" #S "_" #NT "_" #RT "_" #P)]] [[kernel]] decltype(tf_sq_mmxh<S, NT, RT, P>) tf_sq_mmxh<S, NT, RT, P>;
TF_SQ_MMP(16, 4, 2, 2) TF_SQ_MMX(16, 4, 2, 2) TF_SQ_MMXH(16, 4, 2, 2)

#define TF_SQ_SCALAR(S, NR, XB, RS) template [[host_name("tf_sq_scalar_" #S "_" #NR "_" #RS)]] [[kernel]] decltype(tf_sq_scalar<S, NR, XB, RS>) tf_sq_scalar<S, NR, XB, RS>;
TF_SQ_SCALAR(8, 1, 32, 1) TF_SQ_SCALAR(8, 2, 32, 1) TF_SQ_SCALAR(8, 1, 16, 2) TF_SQ_SCALAR(8, 2, 16, 2)
TF_SQ_SCALAR(16, 1, 32, 1) TF_SQ_SCALAR(16, 2, 32, 1) TF_SQ_SCALAR(16, 1, 16, 2) TF_SQ_SCALAR(16, 2, 16, 2)
TF_SQ_SCALAR(32, 1, 32, 1) TF_SQ_SCALAR(32, 2, 32, 1) TF_SQ_SCALAR(32, 1, 32, 2) TF_SQ_SCALAR(32, 2, 32, 2)

// bf16(silu(g) * u): q27_mlp's fp32 math and one rounding, run where tf_sq_scalar stages an input.
inline float tf_sq_glu_act(float g, float u) { return float(bfloat(g / (1.0f + metal::exp(-g)) * u)); }

// tf_sq_scalar whose staged inputs are silu(gate) * up read from a fused gate|up row (row stride 2K).
template <int S, int NR, int XB, int RS>
[[kernel]] void tf_sq_glu(const device uint4* GATE [[buffer(0)]],
                          const device uint* W [[buffer(1)]],
                          const device bfloat* SC [[buffer(2)]],
                          const device bfloat* BI [[buffer(3)]],
                          constant TfSqArgs& a [[buffer(4)]],
                          device bfloat* OUT [[buffer(5)]],
                          const device uint4* UP [[buffer(6)]],
                          uint sgi [[simdgroup_index_in_threadgroup]],
                          uint sgs [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr int XP = 76;  // floats a staged group: 64 inputs, 8 word sums, pad (bank spread)
  constexpr int SLOTS = 32 / S;
  threadgroup float xs[RS * XB * XP];
  const int K = a.K, N = a.N, G = K / 64, SGS = int(sgs);
  const float one = a.one;
  const int tid = int(sgi) * 32 + int(lane);
  const int c = int(lane) % S;
  const int n0 = (int(tg.x) * SGS + int(sgi)) * (SLOTS * NR) + int(lane) / S;
  const device uint4* wr[NR];
  const device bfloat* sr[NR];
  const device bfloat* br[NR];
  float acc[NR][RS];
  for (int u = 0; u < NR; u++) {
    const int nn = min(n0 + SLOTS * u, N - 1);
    wr[u] = (const device uint4*)(W + size_t(nn) * (K / 8));
    sr[u] = SC + size_t(nn) * G;
    br[u] = BI + size_t(nn) * G;
    for (int r = 0; r < RS; r++) acc[u][r] = 0.0f;
  }
  uint4 nw[NR][2];
  for (int u = 0; u < NR; u++)
    for (int h = 0; h < 2; h++) nw[u][h] = c < G ? wr[u][2 * c + h] : uint4(0);
  for (int b0 = 0; b0 < G; b0 += XB) {
    const int nbk = min(XB, G - b0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = tid; idx < RS * nbk * 8; idx += SGS * 32) {
      const int r = RS == 1 ? 0 : idx / (nbk * 8);
      const int gl = (RS == 1 ? idx : idx - r * (nbk * 8)) / 8, j = idx % 8;
      const uint4 vg = GATE[size_t(r) * (K / 4) + 8 * (b0 + gl) + j];
      const uint4 vu = UP[size_t(r) * (K / 4) + 8 * (b0 + gl) + j];
      threadgroup float* xr = xs + r * (XB * XP) + gl * XP;
      float hv[8];
      for (int e = 0; e < 8; e++) {
        hv[e] = tf_sq_glu_act(tf_sq_bf8(vg, e), tf_sq_bf8(vu, e));
        xr[8 * e + j] = hv[e] * tf_sq_pre(e);
      }
      float t = hv[0];
      for (int e = 1; e < 8; e++) t = fma(hv[e], one, t);
      xr[64 + j] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = b0 + c; g < b0 + nbk; g += S) {
      uint4 wv[NR][2];
      for (int u = 0; u < NR; u++)
        for (int h = 0; h < 2; h++) wv[u][h] = nw[u][h];
      if (g + S < G)
        for (int u = 0; u < NR; u++)
          for (int h = 0; h < 2; h++) nw[u][h] = wr[u][2 * (g + S) + h];
      float xsum[RS];
      float P[NR][RS];
      for (int r = 0; r < RS; r++) {
        const threadgroup float* xg = xs + r * (XB * XP) + (g - b0) * XP;
        const float4 p0 = *(const threadgroup float4*)(xg + 64);
        const float4 p1 = *(const threadgroup float4*)(xg + 68);
        xsum[r] = fma(fma(p0.w, one, p0.z), one, fma(p0.y, one, p0.x));
        xsum[r] = fma(fma(fma(p1.w, one, p1.z), one, fma(p1.y, one, p1.x)), one, xsum[r]);
        for (int u = 0; u < NR; u++) P[u][r] = 0.0f;
      }
      for (int s = 0; s < 8; s++) {
        float xq[RS][8];
        for (int r = 0; r < RS; r++) {
          const threadgroup float* xg = xs + r * (XB * XP) + (g - b0) * XP + 8 * s;
          const float4 lo = *(const threadgroup float4*)(xg), hi = *(const threadgroup float4*)(xg + 4);
          xq[r][0] = lo.x; xq[r][1] = lo.y; xq[r][2] = lo.z; xq[r][3] = lo.w;
          xq[r][4] = hi.x; xq[r][5] = hi.y; xq[r][6] = hi.z; xq[r][7] = hi.w;
        }
        for (int u = 0; u < NR; u++)
          for (int i = 0; i < 8; i++) {
            const float q = float(wv[u][i / 4][i % 4] & (0xFu << (4 * s)));
            for (int r = 0; r < RS; r++) P[u][r] = fma(xq[r][i], q, P[u][r]);
          }
      }
      for (int u = 0; u < NR; u++) {
        const float sc = float(sr[u][g]), bi = float(br[u][g]);
        for (int r = 0; r < RS; r++) {
          acc[u][r] = fma(sc, P[u][r], acc[u][r]);
          acc[u][r] = fma(bi, xsum[r], acc[u][r]);
        }
      }
    }
  }
  for (int u = 0; u < NR; u++)
    for (int r = 0; r < RS; r++) {
      float v = acc[u][r];
      for (int m = 1; m < S; m <<= 1) v = fma(simd_shuffle_xor(v, ushort(m)), one, v);
      const int n = n0 + SLOTS * u;
      if (n < N && c == 0) OUT[size_t(r) * N + n] = bfloat(v);
    }
}

#define TF_SQ_GLU(S, NR, XB, RS) template [[host_name("tf_sq_glu_" #S "_" #NR "_" #RS)]] [[kernel]] decltype(tf_sq_glu<S, NR, XB, RS>) tf_sq_glu<S, NR, XB, RS>;
TF_SQ_GLU(8, 1, 32, 1) TF_SQ_GLU(8, 2, 32, 1) TF_SQ_GLU(8, 1, 16, 2) TF_SQ_GLU(8, 2, 16, 2)
TF_SQ_GLU(16, 1, 32, 1) TF_SQ_GLU(16, 2, 32, 1) TF_SQ_GLU(16, 1, 16, 2) TF_SQ_GLU(16, 2, 16, 2)
TF_SQ_GLU(32, 1, 32, 1) TF_SQ_GLU(32, 2, 32, 1) TF_SQ_GLU(32, 1, 32, 2) TF_SQ_GLU(32, 2, 32, 2)

// tf_sq_scalar whose staged inputs are a norm_xs RMSNorm row: bf16(w * (bf16(H + R) * rsqrt(mean(h^2) + eps))).
// The reduction runs once a threadgroup in norm_xs's exact order: 16-element fma chains, one simd_sum per
// virtual simdgroup, sequential partials. Real simdgroup g covers virtual sgs {g, g + SGS, g + 2*SGS, ...}
// since virtual thread (g + SGS*j)*32 + lane sits in lane `lane` of virtual sg g + SGS*j. Group 0 also
// writes the combined residual HO; K % 512 == 0 keeps every virtual simdgroup whole.
struct TfSqNrmArgs { int K, N, R; float one; uint shift; uint has_r; };

template <int S, int NR, int XB, int RS>
[[kernel]] void tf_sq_nrm(const device uint4* H [[buffer(0)]],
                          const device uint* W [[buffer(1)]],
                          const device bfloat* SC [[buffer(2)]],
                          const device bfloat* BI [[buffer(3)]],
                          constant TfSqNrmArgs& a [[buffer(4)]],
                          device bfloat* OUT [[buffer(5)]],
                          const device uint4* R_ [[buffer(6)]],
                          const device bfloat* Wt [[buffer(7)]],
                          const device float* EPS [[buffer(8)]],
                          device bfloat* HO [[buffer(9)]],
                          uint sgi [[simdgroup_index_in_threadgroup]],
                          uint sgs [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr int XP = 76;
  constexpr int SLOTS = 32 / S;
  constexpr int MAX_VSG = 32;  // K <= 16384
  threadgroup float xs[RS * XB * XP];
  threadgroup float red[MAX_VSG];
  const int K = a.K, N = a.N, G = K / 64, SGS = int(sgs);
  const float one = a.one;
  const int tid = int(sgi) * 32 + int(lane);
  const int c = int(lane) % S;
  const int n0 = (int(tg.x) * SGS + int(sgi)) * (SLOTS * NR) + int(lane) / S;
  const int VT = K / 16, VSG = VT / 32;
  float inv[RS];
  // norm_xs's row reduction, once a row: this thread's virtual threads are lane + 32*(sgi + SGS*j).
  for (int r = 0; r < RS; r++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; int(sgi) + SGS * j < VSG; j++) {
      const int vt = (int(sgi) + SGS * j) * 32 + int(lane);
      const size_t w0 = size_t(r) * (K / 8) + size_t(vt) * 2;
      const uint4 vh0 = H[w0], vh1 = H[w0 + 1];
      const uint4 vr0 = a.has_r ? R_[w0] : uint4(0), vr1 = a.has_r ? R_[w0 + 1] : uint4(0);
      const bool write_ho = a.has_r && tg.x == 0;
      float ss = 0.0f;
      for (int e = 0; e < 8; e++) {
        const bfloat h = a.has_r ? bfloat(tf_sq_bf8(vh0, e) + tf_sq_bf8(vr0, e)) : bfloat(tf_sq_bf8(vh0, e));
        if (write_ho) HO[r * K + vt * 16 + e] = h;
        const float hv = float(h);
        ss = fma(hv, hv, ss);
      }
      for (int e = 0; e < 8; e++) {
        const bfloat h = a.has_r ? bfloat(tf_sq_bf8(vh1, e) + tf_sq_bf8(vr1, e)) : bfloat(tf_sq_bf8(vh1, e));
        if (write_ho) HO[r * K + vt * 16 + 8 + e] = h;
        const float hv = float(h);
        ss = fma(hv, hv, ss);
      }
      ss = simd_sum(ss);
      if (lane == 0) red[sgi + SGS * j] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int i = 0; i < VSG; i++) total += red[i];
    inv[r] = metal::rsqrt(total / float(K) + EPS[0]);
  }
  const device uint4* wr[NR];
  const device bfloat* sr[NR];
  const device bfloat* br[NR];
  float acc[NR][RS];
  for (int u = 0; u < NR; u++) {
    const int nn = min(n0 + SLOTS * u, N - 1);
    wr[u] = (const device uint4*)(W + size_t(nn) * (K / 8));
    sr[u] = SC + size_t(nn) * G;
    br[u] = BI + size_t(nn) * G;
    for (int r = 0; r < RS; r++) acc[u][r] = 0.0f;
  }
  uint4 nw[NR][2];
  for (int u = 0; u < NR; u++)
    for (int h = 0; h < 2; h++) nw[u][h] = c < G ? wr[u][2 * c + h] : uint4(0);
  for (int b0 = 0; b0 < G; b0 += XB) {
    const int nbk = min(XB, G - b0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = tid; idx < RS * nbk * 8; idx += SGS * 32) {
      const int r = RS == 1 ? 0 : idx / (nbk * 8);
      const int gl = (RS == 1 ? idx : idx - r * (nbk * 8)) / 8, j = idx % 8;
      const size_t w = size_t(r) * (K / 8) + 8 * (b0 + gl) + j;
      const uint4 vh = H[w], vr = a.has_r ? R_[w] : uint4(0), vw = ((const device uint4*)Wt)[8 * (b0 + gl) + j];
      threadgroup float* xr = xs + r * (XB * XP) + gl * XP;
      float xv[8];
      for (int e = 0; e < 8; e++) {
        const float hv = a.has_r ? float(bfloat(tf_sq_bf8(vh, e) + tf_sq_bf8(vr, e))) : tf_sq_bf8(vh, e);
        const float gw = a.shift ? (1.0f + tf_sq_bf8(vw, e)) : tf_sq_bf8(vw, e);
        xv[e] = float(bfloat(gw * (hv * inv[r])));
        xr[8 * e + j] = xv[e] * tf_sq_pre(e);
      }
      float t = xv[0];
      for (int e = 1; e < 8; e++) t = fma(xv[e], one, t);
      xr[64 + j] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = b0 + c; g < b0 + nbk; g += S) {
      uint4 wv[NR][2];
      for (int u = 0; u < NR; u++)
        for (int h = 0; h < 2; h++) wv[u][h] = nw[u][h];
      if (g + S < G)
        for (int u = 0; u < NR; u++)
          for (int h = 0; h < 2; h++) nw[u][h] = wr[u][2 * (g + S) + h];
      float xsum[RS];
      float P[NR][RS];
      for (int r = 0; r < RS; r++) {
        const threadgroup float* xg = xs + r * (XB * XP) + (g - b0) * XP;
        const float4 p0 = *(const threadgroup float4*)(xg + 64);
        const float4 p1 = *(const threadgroup float4*)(xg + 68);
        xsum[r] = fma(fma(p0.w, one, p0.z), one, fma(p0.y, one, p0.x));
        xsum[r] = fma(fma(fma(p1.w, one, p1.z), one, fma(p1.y, one, p1.x)), one, xsum[r]);
        for (int u = 0; u < NR; u++) P[u][r] = 0.0f;
      }
      for (int s = 0; s < 8; s++) {
        float xq[RS][8];
        for (int r = 0; r < RS; r++) {
          const threadgroup float* xg = xs + r * (XB * XP) + (g - b0) * XP + 8 * s;
          const float4 lo = *(const threadgroup float4*)(xg), hi = *(const threadgroup float4*)(xg + 4);
          xq[r][0] = lo.x; xq[r][1] = lo.y; xq[r][2] = lo.z; xq[r][3] = lo.w;
          xq[r][4] = hi.x; xq[r][5] = hi.y; xq[r][6] = hi.z; xq[r][7] = hi.w;
        }
        for (int u = 0; u < NR; u++)
          for (int i = 0; i < 8; i++) {
            const float q = float(wv[u][i / 4][i % 4] & (0xFu << (4 * s)));
            for (int r = 0; r < RS; r++) P[u][r] = fma(xq[r][i], q, P[u][r]);
          }
      }
      for (int u = 0; u < NR; u++) {
        const float sc = float(sr[u][g]), bi = float(br[u][g]);
        for (int r = 0; r < RS; r++) {
          acc[u][r] = fma(sc, P[u][r], acc[u][r]);
          acc[u][r] = fma(bi, xsum[r], acc[u][r]);
        }
      }
    }
  }
  for (int u = 0; u < NR; u++)
    for (int r = 0; r < RS; r++) {
      float v = acc[u][r];
      for (int m = 1; m < S; m <<= 1) v = fma(simd_shuffle_xor(v, ushort(m)), one, v);
      const int n = n0 + SLOTS * u;
      if (n < N && c == 0) OUT[size_t(r) * N + n] = bfloat(v);
    }
}

#define TF_SQ_NRM(S, NR, XB, RS) template [[host_name("tf_sq_nrm_" #S "_" #NR "_" #RS)]] [[kernel]] decltype(tf_sq_nrm<S, NR, XB, RS>) tf_sq_nrm<S, NR, XB, RS>;
TF_SQ_NRM(8, 1, 32, 1) TF_SQ_NRM(8, 2, 32, 1) TF_SQ_NRM(8, 1, 16, 2) TF_SQ_NRM(8, 2, 16, 2)
TF_SQ_NRM(16, 1, 32, 1) TF_SQ_NRM(16, 2, 32, 1) TF_SQ_NRM(16, 1, 16, 2) TF_SQ_NRM(16, 2, 16, 2)
TF_SQ_NRM(32, 1, 32, 1) TF_SQ_NRM(32, 2, 32, 1) TF_SQ_NRM(32, 1, 32, 2) TF_SQ_NRM(32, 2, 32, 2)
