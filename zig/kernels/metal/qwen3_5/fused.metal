// Qwen's projection twins and head norms; arithmetic follows gen_qwen35_kernels.py.
#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;
#define PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
inline float bf8(uint4 v, int e) {
  const uint w = v[e / 2];
  return as_type<float>((e % 2) ? (w & 0xFFFF0000u) : (w << 16));
}
inline float sum8(uint4 v, float one) {
  float t = bf8(v, 0);
  for (int e = 1; e < 8; e++) t = fma(bf8(v, e), one, t);
  return t;
}
inline float pre(int s) { return as_type<float>(uint(127 - 4 * s) << 23); }
#define LOAD8(r, j) (((const device uint4*)X)[size_t(r) * (K / 8) + (j)])
// The partial sums a qmm call keeps: Metal declares threadgroup arrays only in a kernel, which passes them in.
constant constexpr int RED = 4096;
template<int N, int NT, int S, bool ACTIVATE>
inline void qmm(
  const device bfloat16_t* X, const constant int* X_shape,
  const device uint32_t* W, const device bfloat16_t* SC, const device bfloat16_t* BI,
  const constant float* ONE, device bfloat16_t* OUT, const device bfloat16_t* GATE,
  device bfloat16_t* ACT, threadgroup float* red, uint simdgroup_index_in_threadgroup,
  uint thread_index_in_simdgroup, uint3 threadgroup_position_in_grid) {
constexpr int K = 2048;
constexpr int SGS = 8;
constexpr int RT = 1;
constexpr int GS = 64;
  if (threadgroup_position_in_grid.x >= uint(N / (8 * NT))) return;
  const uint lane = thread_index_in_simdgroup;
  const int sg = int(simdgroup_index_in_threadgroup);
  const int qid = int(lane) / 4;
  const int fm = (qid & 4) + ((int(lane) / 2) % 4);
  const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
  const int R = X_shape[0];
  constexpr int G = K / GS, WPG = GS / 8, NS = 8 / WPG;
  const float one = ONE[0];
  const int nb = int(threadgroup_position_in_grid.x) * (8 * NT);
  const int rb = int(threadgroup_position_in_grid.y) * (8 * RT);
  static_assert(S * RT * NT * 64 <= RED, "a call's partial sums fit its kernel's red");
  const device uint2* W2 = (const device uint2*)W;
  const device uint* W1 = (const device uint*)W;
  int wrow[NT];
  for (int t = 0; t < NT; t++) wrow[t] = min(nb + 8 * t + fm, N - 1);
  int xr0[RT], xr1[RT];
  for (int rt = 0; rt < RT; rt++) { xr0[rt] = min(rb + 8 * rt + fn, R - 1); xr1[rt] = min(rb + 8 * rt + fn + 1, R - 1); }
  for (int c = sg; c < S; c += SGS) {
    float acc[RT][NT][2];
    for (int rt = 0; rt < RT; rt++)
      for (int t = 0; t < NT; t++) { acc[rt][t][0] = 0.0f; acc[rt][t][1] = 0.0f; }
    for (int g = c; g < G; g += S) {
      uint2 wv[NT];
      PRAGMA_UNROLL
      for (int t = 0; t < NT; t++)
        if (GS == 64) wv[t] = W2[size_t(wrow[t]) * (K / 16) + 4 * g + fn / 2];
        else wv[t] = uint2(W1[size_t(wrow[t]) * (K / 8) + 4 * g + fn / 2]);
      uint4 xa[RT], xb[RT];
      float xs0[RT], xs1[RT];
      PRAGMA_UNROLL
      for (int rt = 0; rt < RT; rt++) {
        xa[rt] = LOAD8(xr0[rt], WPG * g + fm / NS);
        xb[rt] = LOAD8(xr1[rt], WPG * g + fm / NS);
        float v = sum8(xa[rt], one), u = sum8(xb[rt], one);
        if (NS == 1) { v = fma(simd_shuffle_xor(v, ushort(2)), one, v); u = fma(simd_shuffle_xor(u, ushort(2)), one, u); }
        v = fma(simd_shuffle_xor(v, ushort(4)), one, v); u = fma(simd_shuffle_xor(u, ushort(4)), one, u);
        v = fma(simd_shuffle_xor(v, ushort(16)), one, v); u = fma(simd_shuffle_xor(u, ushort(16)), one, u);
        xs0[rt] = v; xs1[rt] = u;
      }
      simdgroup_matrix<float, 8, 8> P[RT][NT];
      PRAGMA_UNROLL
      for (int rt = 0; rt < RT; rt++)
        for (int t = 0; t < NT; t++) P[rt][t] = simdgroup_matrix<float, 8, 8>(0.0f);
      PRAGMA_UNROLL
      for (int s = 0; s < WPG; s++) {
        const int e = NS * s + fm % NS;
        const float ps = pre(e);
        const uint mask = 0xFu << (4 * NS * s), mask1 = 0xFu << (4 * (NS * s + NS - 1));
        simdgroup_matrix<float, 8, 8> bm[RT];
        PRAGMA_UNROLL
        for (int rt = 0; rt < RT; rt++) {
          bm[rt].thread_elements()[0] = bf8(xa[rt], e) * ps;
          bm[rt].thread_elements()[1] = bf8(xb[rt], e) * ps;
        }
        PRAGMA_UNROLL
        for (int t = 0; t < NT; t++) {
          simdgroup_matrix<float, 8, 8> am;
          am.thread_elements()[0] = float(wv[t].x & mask);
          am.thread_elements()[1] = float(wv[t].y & mask1);
          PRAGMA_UNROLL
          for (int rt = 0; rt < RT; rt++) simdgroup_multiply_accumulate(P[rt][t], am, bm[rt], P[rt][t]);
        }
      }
      PRAGMA_UNROLL
      for (int t = 0; t < NT; t++) {
        const float sc = float(SC[size_t(wrow[t]) * G + g]);
        const float bi = float(BI[size_t(wrow[t]) * G + g]);
        PRAGMA_UNROLL
        for (int rt = 0; rt < RT; rt++) {
          acc[rt][t][0] = fma(bi, xs0[rt], fma(sc, P[rt][t].thread_elements()[0], acc[rt][t][0]));
          acc[rt][t][1] = fma(bi, xs1[rt], fma(sc, P[rt][t].thread_elements()[1], acc[rt][t][1]));
        }
      }
    }
    for (int rt = 0; rt < RT; rt++)
      for (int t = 0; t < NT; t++)
        for (int e = 0; e < 2; e++) red[((c * RT + rt) * NT + t) * 64 + int(lane) * 2 + e] = acc[rt][t][e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = sg * 32 + int(lane); idx < RT * NT * 64; idx += SGS * 32) {
    float v[S];
    for (int k = 0; k < S; k++) v[k] = red[k * (RT * NT * 64) + idx];
    for (int w = 1; w < S; w *= 2)
      for (int k = 0; k + w < S; k += 2 * w) v[k] = fma(v[k + w], one, v[k]);
    const int rt = idx / (NT * 64), t = (idx / 64) % NT, l = (idx % 64) / 2, e = idx % 2;
    const int lq = l / 4;
    const int row = rb + 8 * rt + (lq & 2) * 2 + (l % 2) * 2 + e, n = nb + 8 * t + (lq & 4) + ((l / 2) % 4);
    if (row < R && n < N) {
      const size_t at = size_t(row) * N + n;
      OUT[at] = bfloat(v[0]);
      if (ACTIVATE) {
        const float gf = float(GATE[at]);
        ACT[at] = bfloat(gf / (1.0f + metal::exp(-gf)) * float(OUT[at]));
      }
    }
  }
}

kernel void qwen35_delta_qkv_zab(
  const device bfloat* X [[buffer(0)]], const constant int* dims [[buffer(1)]],
  const device uint* W0 [[buffer(2)]], const device bfloat* SC0 [[buffer(3)]], const device bfloat* BI0 [[buffer(4)]], device bfloat* O0 [[buffer(5)]],
  const device uint* W1 [[buffer(6)]], const device bfloat* SC1 [[buffer(7)]], const device bfloat* BI1 [[buffer(8)]], device bfloat* O1 [[buffer(9)]],
  const device uint* W2 [[buffer(10)]], const device bfloat* SC2 [[buffer(11)]], const device bfloat* BI2 [[buffer(12)]], device bfloat* O2 [[buffer(13)]],
  const device uint* W3 [[buffer(14)]], const device bfloat* SC3 [[buffer(15)]], const device bfloat* BI3 [[buffer(16)]], device bfloat* O3 [[buffer(17)]],
  const constant float* ONE [[buffer(18)]], uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]], uint3 p [[threadgroup_position_in_grid]]) {
  threadgroup float red[RED];
  if (p.z == 0) qmm<6144, 4, 16, false>(X, dims, W0, SC0, BI0, ONE, O0, nullptr, nullptr, red, sg, lane, p);
  else if (p.z == 1) qmm<2048, 4, 16, false>(X, dims, W1, SC1, BI1, ONE, O1, nullptr, nullptr, red, sg, lane, p);
  else if (p.z == 2) qmm<16, 2, 32, false>(X, dims, W2, SC2, BI2, ONE, O2, nullptr, nullptr, red, sg, lane, p);
  else qmm<16, 2, 32, false>(X, dims, W3, SC3, BI3, ONE, O3, nullptr, nullptr, red, sg, lane, p);
}

kernel void qwen35_attention_qkv(
  const device bfloat* X [[buffer(0)]], const constant int* dims [[buffer(1)]],
  const device uint* W0 [[buffer(2)]], const device bfloat* SC0 [[buffer(3)]], const device bfloat* BI0 [[buffer(4)]], device bfloat* O0 [[buffer(5)]],
  const device uint* W1 [[buffer(6)]], const device bfloat* SC1 [[buffer(7)]], const device bfloat* BI1 [[buffer(8)]], device bfloat* O1 [[buffer(9)]],
  const device uint* W2 [[buffer(10)]], const device bfloat* SC2 [[buffer(11)]], const device bfloat* BI2 [[buffer(12)]], device bfloat* O2 [[buffer(13)]],
  const constant float* ONE [[buffer(14)]], uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]], uint3 p [[threadgroup_position_in_grid]]) {
  threadgroup float red[RED];
  if (p.z == 0) qmm<4096, 4, 16, false>(X, dims, W0, SC0, BI0, ONE, O0, nullptr, nullptr, red, sg, lane, p);
  else if (p.z == 1) qmm<512, 4, 16, false>(X, dims, W1, SC1, BI1, ONE, O1, nullptr, nullptr, red, sg, lane, p);
  else qmm<512, 4, 16, false>(X, dims, W2, SC2, BI2, ONE, O2, nullptr, nullptr, red, sg, lane, p);
}

kernel void qwen35_gate_up_act(
  const device bfloat* X [[buffer(0)]], const constant int* dims [[buffer(1)]],
  const device uint* W0 [[buffer(2)]], const device bfloat* SC0 [[buffer(3)]], const device bfloat* BI0 [[buffer(4)]],
  const constant float* ONE [[buffer(5)]], const device uint* W1 [[buffer(6)]], const device bfloat* SC1 [[buffer(7)]], const device bfloat* BI1 [[buffer(8)]],
  device bfloat* GATE [[buffer(9)]], device bfloat* UP [[buffer(10)]], device bfloat* ACT [[buffer(11)]],
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 p [[threadgroup_position_in_grid]]) {
  // two calls one after the other, each with its own partial sums as before: the up call never overwrites gate's
  threadgroup float red_gate[RED], red_up[RED];
  qmm<6144, 4, 16, false>(X, dims, W0, SC0, BI0, ONE, GATE, nullptr, nullptr, red_gate, sg, lane, p);
  qmm<6144, 4, 16, true>(X, dims, W1, SC1, BI1, ONE, UP, GATE, ACT, red_up, sg, lane, p);
}

kernel void qwen35_head_norms(
  const device bfloat* qraw [[buffer(0)]], const device bfloat* k [[buffer(1)]],
  const device bfloat* qw [[buffer(2)]], const device bfloat* kw [[buffer(3)]],
  device bfloat* q [[buffer(4)]], device bfloat* knorm [[buffer(5)]], constant uint& rows [[buffer(6)]],
  uint p [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const bool query = p < rows * 8;
  const uint row = query ? p : p - rows * 8, heads = query ? 8 : 2;
  const uint head = row % heads, m = row / heads;
  const device bfloat* x = query ? qraw : k;
  const device bfloat* weight = query ? qw : kw;
  device bfloat* out = query ? q : knorm;
  threadgroup float sums[2], inv;
  const size_t base = size_t(m) * (query ? 4096 : 512) + head * (query ? 512 : 256);
  float v[4], acc = 0.0f;
  for (int i = 0; i < 4; i++) {
    v[i] = float(x[base + 4 * t + i]);
    acc += v[i] * v[i];
  }
  acc = simd_sum(acc);
  if (lane == 0) sums[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) inv = metal::precise::rsqrt((sums[0] + sums[1]) / 256.0f + 1e-6f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < 4; i++) {
    const uint d = 4 * t + i;
    out[(size_t(m) * heads + head) * 256 + d] = bfloat(float(weight[d]) * (v[i] * inv));
  }
}

// Integer order of a finite bf16 logit: both zeros 0x8000, every finite key above the 0 sentinel.
kernel void qwen35_argmax(const device bfloat* logits [[buffer(0)]], device uint* pick [[buffer(1)]],
  constant uint& vocab [[buffer(2)]], uint t [[thread_position_in_threadgroup]]) {
  threadgroup uint scores[1024];
  threadgroup uint picks[1024], bad[1024];
  uint best = 0u;
  uint at = 0x80000000u, invalid = 0;
  for (uint i = t; i < vocab; i += 1024) {
    const uint u = uint(reinterpret_cast<const device ushort*>(logits)[i]);
    if ((u & 0x7f80u) == 0x7f80u) { invalid = 1; continue; }
    const uint k = (u & 0x8000u) ? (0x10000u - u) : (u ^ 0x8000u);
    if (at == 0x80000000u || k > best || (k == best && i < at)) { best = k; at = i; }
  }
  scores[t] = best; picks[t] = at; bad[t] = invalid;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint width = 512; width > 0; width /= 2) {
    if (t < width) {
      if (bad[t + width]) bad[t] = 1;
      const uint other = picks[t + width];
      if (other != 0x80000000u && (at == 0x80000000u || scores[t + width] > best ||
          (scores[t + width] == best && other < at))) {
        best = scores[t + width]; at = other;
      }
      scores[t] = best; picks[t] = at;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0) pick[0] = bad[0] ? 0x80000000u : picks[0];
}
