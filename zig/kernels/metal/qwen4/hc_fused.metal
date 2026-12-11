// Qwen4 hyper-connection decode fusions.
#include <metal_stdlib>
using namespace metal;
#define TF_INLINE inline
#define TF_DATA device
#define TF_INDEX ulong
#define TF_FROM_BITS as_type<float>
#define TF_TO_BITS as_type<uint>
#define TF_LDEXP ldexp
#define TF_FMA fma
#define TF_HALF(bits) float(as_type<half>(ushort(bits)))
// TF_WEIGHT_ONLY_HEADER
inline float tf_hc_sigmoid(float x){const float e=metal::precise::exp(-metal::abs(x));return (x<0?e:1.0f)/(1.0f+e);}
inline float tf_hc_silu(float x){const float e=metal::precise::exp(-metal::abs(x));return (x<0?x*e:x)/(1.0f+e);}
#define TF_HC_EXP metal::precise::exp
#define TF_HC_SIGMOID tf_hc_sigmoid
#define TF_HC_SILU tf_hc_silu
// TF_HC_ACTIVATION_HEADER
#ifdef TF_HC_FOUR
#define TF_HC_ROW(K) ((K) / 2)
#define TF_HC_CODE(wc, k) float(((wc)[(k) >> 1] >> (((k) & 1) * 4)) & 15)
// Lane-per-group form (reserved0 != 0): the same 32 products added in the same pairs as qwen4_mlx4_lanes, so same bits.
inline float qwen4_mlx4_group(const device ushort* xr, const device uchar* wrow, float scale, float bias, int g) {
  const device uint4* wc = (const device uint4*)wrow + 2 * g;
  const device uint4* xv = (const device uint4*)xr + 8 * g;
  const uint4 c0 = wc[0], c1 = wc[1];
  const uint lo[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint hi[4] = {c1.x, c1.y, c1.z, c1.w};
  float m[32];
  for (uint q = 0; q < 4u; ++q) {
    const uint4 xa = xv[q], xb = xv[4u + q];
    const uint xa_[4] = {xa.x, xa.y, xa.z, xa.w};
    const uint xb_[4] = {xb.x, xb.y, xb.z, xb.w};
    for (uint i = 0; i < 8u; ++i) {
      const float a0 = as_type<float>((xa_[i >> 1] << (16u * (1u - (i & 1u)))) & 0xffff0000u);
      const float a1 = as_type<float>((xb_[i >> 1] << (16u * (1u - (i & 1u)))) & 0xffff0000u);
      const float w0 = fma(float((lo[q] >> (4u * i)) & 15u), scale, bias);
      const float w1 = fma(float((hi[q] >> (4u * i)) & 15u), scale, bias);
      m[q * 8u + i] = fma(a1, w1, fma(a0, w0, 0.0f));
    }
  }
  for (uint i = 0; i < 16u; ++i) m[i] = m[i] + m[i ^ 16u];
  for (uint i = 0; i < 8u; ++i) m[i] = m[i] + m[i ^ 8u];
  for (uint i = 0; i < 4u; ++i) m[i] = m[i] + m[i ^ 4u];
  for (uint i = 0; i < 2u; ++i) m[i] = m[i] + m[i ^ 2u];
  return m[0] + m[1];
}
// A simdgroup's 4 columns c[0..3] in the lane-per-group form: column j on lanes 8 j ..
inline void qwen4_mlx4_cols4_lanes(const device ushort* xr, int K, const device uchar* const w[4], const device ushort* const sc[4],
                                   const device ushort* const bi[4], const int c[4], int lane, thread ushort out[4]) {
  const int G = K / 64, j = lane >> 3, sub = lane & 7, first = lane & ~7;
  const device uchar* wrow = w[j] + ulong(c[j]) * ulong(K / 2);
  const device ushort* sr = sc[j] + ulong(c[j]) * ulong(G);
  const device ushort* br = bi[j] + ulong(c[j]) * ulong(G);
  float total = 0.0f;
  for (int base = 0; base < G; base += 8) {
    const int g = base + sub;
    float v = 0.0f;
    if (g < G) v = qwen4_mlx4_group(xr, wrow, tf_wo_bf(sr[g]), tf_wo_bf(br[g]), g);
    for (int i = 0; i < 8; ++i) if (base + i < G) total += simd_shuffle(v, ushort(first + i));
  }
  for (int q = 0; q < 4; ++q) out[q] = tf_wo_round(simd_shuffle(total, ushort(8 * q)));
}
#else
#define TF_HC_ROW(K) (K)
#define TF_HC_CODE(wc, k) float((wc)[k])
#endif

struct Qwen4HcDownInject { int streams, down_groups, inject; };

// Threadgroups 0 .. down_groups - 1.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void qwen4_hc_down_inject(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* low [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    device const ushort* wi [[buffer(6)]], device ushort* inj [[buffer(7)]],
    constant TfWeightOnly& pi [[buffer(8)]], constant Qwen4HcDownInject& f [[buffer(9)]],
    uint lid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
  const int lane = int(lid & 31u);
  const int sg = int(lid >> 5);
  const int row = int(group.y);
  if (int(group.x) < f.down_groups) {
    const int col0 = (int(group.x) * 8 + sg) * 4;
    if (col0 >= p.n || row >= p.rows) return;
    const int K = p.k;
    const int N = p.n;
    const int G = K / 64;
    const device ushort* xr = x + ulong(row) * ulong(K);
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;
    int c[4];
    bool v[4];
    for (int j = 0; j < 4; ++j) {
      v[j] = (col0 + j) < N;
      c[j] = v[j] ? col0 + j : col0;
    }
#ifdef TF_HC_FOUR
    if (p.reserved0 != 0) {
      const device uchar* ws[4] = {w, w, w, w};
      const device ushort* scs[4] = {sc, sc, sc, sc};
      const device ushort* bis[4] = {bi, bi, bi, bi};
      ushort y[4];
      qwen4_mlx4_cols4_lanes(xr, K, ws, scs, bis, c, lane, y);
      if (lane == 0) {
        device ushort* dst = low + ulong(row) * ulong(N) + ulong(col0);
        for (int j = 0; j < 4; ++j) if (v[j]) dst[j] = tf_hc_activation(y[j], f.streams, 0);
      }
      return;
    }
#endif
    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = 0; g < G; ++g) {
      const int k0 = g * 64 + lane;
      const int k1 = k0 + 32;
      const float a0 = tf_wo_bf(xr[k0]);
      const float a1 = tf_wo_bf(xr[k1]);
      float part[4];
      for (int j = 0; j < 4; ++j) {
        const device uchar* wc = w + ulong(c[j]) * ulong(TF_HC_ROW(K));
        const ulong gi = ulong(c[j]) * ulong(G) + ulong(g);
        const float scale = tf_wo_bf(sc[gi]);
        const float bias = tf_wo_bf(bi[gi]);
        const float w0 = fma(TF_HC_CODE(wc, k0), scale, bias);
        const float w1 = fma(TF_HC_CODE(wc, k1), scale, bias);
        part[j] = fma(a1, w1, fma(a0, w0, 0.0f));
      }
      for (ushort off = 16; off > 0; off >>= 1)
        for (int j = 0; j < 4; ++j) part[j] += simd_shuffle_xor(part[j], off);
      for (int j = 0; j < 4; ++j) t[j] += part[j];
    }
    if (lane == 0) {
      device ushort* dst = low + ulong(row) * ulong(N) + ulong(col0);
      for (int j = 0; j < 4; ++j) if (v[j]) dst[j] = tf_hc_activation(tf_wo_round(t[j]), f.streams, 0);
    }
    return;
  }
  const int col = int(group.x) - f.down_groups;
  if (f.inject == 0 || col >= pi.n || row >= pi.rows) return;
  const int K = pi.k;
  const int NG = K >> 6;
  const device ushort* xr = x + ulong(row) * ulong(K);
  const device ushort* wc = wi + ulong(col) * ulong(K);
  threadgroup float grp_sum[256];
  for (int g = sg; g < NG; g += 8) {
    const int k0 = (g << 6) + lane;
    const int k1 = k0 + 32;
    float partial = fma(tf_wo_bf(xr[k0]), tf_wo_bf(wc[k0]), 0.0f);
    partial = fma(tf_wo_bf(xr[k1]), tf_wo_bf(wc[k1]), partial);
    for (ushort off = 16; off > 0; off >>= 1) {
      partial += simd_shuffle_xor(partial, off);
    }
    if (lane == 0) grp_sum[g] = partial;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float total = 0.0f;
    for (int g = 0; g < NG; ++g) total += grp_sum[g];
    inj[ulong(row) * ulong(pi.n) + ulong(col)] = tf_hc_activation(tf_wo_round(total), f.streams, 1);
  }
}

// qwen4_hc_down_inject with a down column's 64-wide groups shared out over a threadgroup's simdgroups.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void qwen4_hc_down_inject_deep(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* low [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    device const ushort* wi [[buffer(6)]], device ushort* inj [[buffer(7)]],
    constant TfWeightOnly& pi [[buffer(8)]], constant Qwen4HcDownInject& f [[buffer(9)]],
    uint lid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
  const int lane = int(lid & 31u);
  const int sg = int(lid >> 5);
  const int row = int(group.y);
  threadgroup float grp[256][4];
  if (int(group.x) < f.down_groups) {
    const int col0 = int(group.x) * 4;
    if (col0 >= p.n || row >= p.rows) return;
    const int K = p.k;
    const int N = p.n;
    const int G = K / 64;
    const device ushort* xr = x + ulong(row) * ulong(K);
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;
    int c[4];
    bool v[4];
    for (int j = 0; j < 4; ++j) {
      v[j] = (col0 + j) < N;
      c[j] = v[j] ? col0 + j : col0;
    }
#ifdef TF_HC_FOUR
    if (p.reserved0 != 0) {
      // column lane / 8, groups sg + 8 (lane % 8) + 64 i: the same group sums into grp
      const int j = lane >> 3;
      const device uchar* wrow = w + ulong(c[j]) * ulong(K / 2);
      for (int g = sg + 8 * (lane & 7); g < G; g += 64)
        grp[g][j] = qwen4_mlx4_group(xr, wrow, tf_wo_bf(sc[ulong(c[j]) * ulong(G) + ulong(g)]), tf_wo_bf(bi[ulong(c[j]) * ulong(G) + ulong(g)]), g);
    } else
#endif
    for (int g = sg; g < G; g += 8) {
      const int k0 = g * 64 + lane;
      const int k1 = k0 + 32;
      const float a0 = tf_wo_bf(xr[k0]);
      const float a1 = tf_wo_bf(xr[k1]);
      float part[4];
      for (int j = 0; j < 4; ++j) {
        const device uchar* wc = w + ulong(c[j]) * ulong(TF_HC_ROW(K));
        const ulong gi = ulong(c[j]) * ulong(G) + ulong(g);
        const float scale = tf_wo_bf(sc[gi]);
        const float bias = tf_wo_bf(bi[gi]);
        const float w0 = fma(TF_HC_CODE(wc, k0), scale, bias);
        const float w1 = fma(TF_HC_CODE(wc, k1), scale, bias);
        part[j] = fma(a1, w1, fma(a0, w0, 0.0f));
      }
      for (ushort off = 16; off > 0; off >>= 1)
        for (int j = 0; j < 4; ++j) part[j] += simd_shuffle_xor(part[j], off);
      if (lane == 0) for (int j = 0; j < 4; ++j) grp[g][j] = part[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 4u && v[lid]) {
      float t = 0.0f;
      for (int g = 0; g < G; ++g) t += grp[g][lid];
      low[ulong(row) * ulong(N) + ulong(col0) + ulong(lid)] = tf_hc_activation(tf_wo_round(t), f.streams, 0);
    }
    return;
  }
  const int col = int(group.x) - f.down_groups;
  if (f.inject == 0 || col >= pi.n || row >= pi.rows) return;
  const int K = pi.k;
  const int NG = K >> 6;
  const device ushort* xr = x + ulong(row) * ulong(K);
  const device ushort* wc = wi + ulong(col) * ulong(K);
  threadgroup float grp_sum[256];
  for (int g = sg; g < NG; g += 8) {
    const int k0 = (g << 6) + lane;
    const int k1 = k0 + 32;
    float partial = fma(tf_wo_bf(xr[k0]), tf_wo_bf(wc[k0]), 0.0f);
    partial = fma(tf_wo_bf(xr[k1]), tf_wo_bf(wc[k1]), partial);
    for (ushort off = 16; off > 0; off >>= 1) {
      partial += simd_shuffle_xor(partial, off);
    }
    if (lane == 0) grp_sum[g] = partial;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float total = 0.0f;
    for (int g = 0; g < NG; ++g) total += grp_sum[g];
    inj[ulong(row) * ulong(pi.n) + ulong(col)] = tf_hc_activation(tf_wo_round(total), f.streams, 1);
  }
}

struct Qwen4HcWbNorm { int writeback, round_mid; float eps; };
constant constexpr int QWEN4_HC_S = TF_QWEN4_HC_STREAMS, QWEN4_HC_D = TF_QWEN4_HC_HIDDEN;

// Threadgroup r (256 threads): row r.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void qwen4_hc_wb_norm(
    device ushort* H [[buffer(0)]], device const ushort* BR [[buffer(1)]], device const ushort* INJ [[buffer(2)]],
    const device float* NW [[buffer(3)]], device float* SSP [[buffer(4)]], device bfloat* NORMED [[buffer(5)]],
    constant Qwen4HcWbNorm& f [[buffer(6)]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint g [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr int S = QWEN4_HC_S, D = QWEN4_HC_D, W = S * D, NT = D / 256;
  const int r = int(tg.y);
  threadgroup float part[8][S];
  threadgroup float block[NT][S];
  for (int j = 0; j < NT; j++) {
    const int d = j * 256 + int(t);
    float ss[S];
    for (int s = 0; s < S; s++) {
      const int e = s * D + d;
      ushort bits = H[r * W + e];
      if (f.writeback) {
        bits = tf_hc_branch(bits, BR[r * D + d], INJ[r * S + s], f.round_mid);
        H[r * W + e] = bits;
      }
      const float hv = tf_wo_bf(bits);
      ss[s] = simd_sum(hv * hv);
    }
    if (lane == 0) for (int s = 0; s < S; s++) part[g][s] = ss[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < uint(S)) {
      float total = 0.0f;
      for (int k = 0; k < 8; k++) total += part[k][t];
      block[j][t] = total;
      SSP[(r * NT + j) * S + t] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float rv[S];
  for (int s = 0; s < S; s++) {
    float total = 0.0f;
    for (int j = 0; j < NT; j++) total += block[j][s];
    rv[s] = metal::rsqrt(total / float(D) + f.eps);
  }
  for (int j = 0; j < NT; j++) {
    const int d = j * 256 + int(t);
    for (int s = 0; s < S; s++) {
      const int e = s * D + d;
      NORMED[size_t(r) * W + e] = bfloat((tf_wo_bf(H[r * W + e]) * rv[s]) * NW[e]);
    }
  }
}

#if TF_QWEN4_HC_HIDDEN % 1024 == 0
// qwen4_hc_wb_norm on one threadgroup of 1024 threads a row, so a thread walks a quarter of the elements.
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void qwen4_hc_wb_norm_wide(
    device ushort* H [[buffer(0)]], device const ushort* BR [[buffer(1)]], device const ushort* INJ [[buffer(2)]],
    const device float* NW [[buffer(3)]], device float* SSP [[buffer(4)]], device bfloat* NORMED [[buffer(5)]],
    constant Qwen4HcWbNorm& f [[buffer(6)]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr int S = QWEN4_HC_S, D = QWEN4_HC_D, W = S * D, NT = D / 256, NP = D / 1024;
  const int r = int(tg.y);
  const int g = int(sg & 7u);
  threadgroup float part[NT][8][S];
  threadgroup float block[NT][S];
  ushort h_reg[NP][S];
  for (int i = 0; i < NP; i++) {
    const int d = i * 1024 + int(t);
    const int j = i * 4 + int(t >> 8);
    float ss[S];
    for (int s = 0; s < S; s++) {
      const int e = s * D + d;
      ushort bits = H[r * W + e];
      if (f.writeback) {
        bits = tf_hc_branch(bits, BR[r * D + d], INJ[r * S + s], f.round_mid);
        H[r * W + e] = bits;
      }
      h_reg[i][s] = bits;
      const float hv = tf_wo_bf(bits);
      ss[s] = simd_sum(hv * hv);
    }
    if (lane == 0) for (int s = 0; s < S; s++) part[j][g][s] = ss[s];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < uint(NT * S)) {
    const int j = int(t) / S, s = int(t) % S;
    float total = 0.0f;
    for (int k = 0; k < 8; k++) total += part[j][k][s];
    block[j][s] = total;
    SSP[(r * NT + j) * S + s] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rv[S];
  for (int s = 0; s < S; s++) {
    float total = 0.0f;
    for (int j = 0; j < NT; j++) total += block[j][s];
    rv[s] = metal::rsqrt(total / float(D) + f.eps);
  }
  for (int i = 0; i < NP; i++) {
    const int d = i * 1024 + int(t);
    for (int s = 0; s < S; s++) {
      const int e = s * D + d;
      NORMED[size_t(r) * W + e] = bfloat((tf_wo_bf(h_reg[i][s]) * rv[s]) * NW[e]);
    }
  }
}
#endif

struct Qwen4RouterPairArgs { uint k, experts, rows; };
// qwen4_router_f32 for grid z = 0 (W, G) and z = 1 (W2, G2): L rows z * rows + r.
[[kernel]] void qwen4_router_pair(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                                  const device bfloat* G [[buffer(2)]], device float* L [[buffer(3)]],
                                  constant Qwen4RouterPairArgs& a [[buffer(4)]], const device bfloat* W2 [[buffer(5)]],
                                  const device bfloat* G2 [[buffer(6)]],
                                  uint3 grp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint e = grp.x, r = grp.y, z = grp.z;
  if (e > a.experts) return;
  const device bfloat* w = z == 0 ? (e < a.experts ? W + size_t(e) * a.k : G) : (e < a.experts ? W2 + size_t(e) * a.k : G2);
  const device bfloat* x = X + size_t(r) * a.k;
  float acc = 0.0f;
  for (uint i = lane; i < a.k; i += 32) acc = fma(float(x[i]), float(w[i]), acc);
  acc = simd_sum(acc);
  if (lane == 0) L[size_t(z * a.rows + r) * (a.experts + 1) + e] = acc;
}

// The hc library's bf16 sigmoid (fn_prompt.metal pf_bsig) and Qwen4's dense SiLU, for the fused epilogues below.
inline float qwen4_pf_bsig(float x) { return float(bfloat(1.0f / (1.0f + metal::exp(-x)))); }
inline float qwen4_pf_bsilu(float x) { const float e = metal::exp(-metal::abs(x)); return float(bfloat((x < 0 ? x * e : x) / (1.0f + e))); }

// One simdgroup's mlx8 columns c[0..3] of (w, s, b) over x row `row` (tf_wo_mlx8_gemv_wide's loop), rounded.
inline void qwen4_mlx8_cols4(const device ushort* xr, int K, const device uchar* const w[4], const device ushort* const sc[4],
                             const device ushort* const bi[4], const int c[4], int lane, thread ushort out[4], int lanes_form) {
#ifdef TF_HC_FOUR
  if (lanes_form != 0) {
    qwen4_mlx4_cols4_lanes(xr, K, w, sc, bi, c, lane, out);
    return;
  }
#endif
  const int G = K / 64;
  float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int g = 0; g < G; ++g) {
    const int k0 = g * 64 + lane;
    const int k1 = k0 + 32;
    const float a0 = tf_wo_bf(xr[k0]);
    const float a1 = tf_wo_bf(xr[k1]);
    float part[4];
    for (int j = 0; j < 4; ++j) {
      const device uchar* wc = w[j] + ulong(c[j]) * ulong(TF_HC_ROW(K));
      const ulong gi = ulong(c[j]) * ulong(G) + ulong(g);
      const float scale = tf_wo_bf(sc[j][gi]);
      const float bias = tf_wo_bf(bi[j][gi]);
      const float w0 = fma(TF_HC_CODE(wc, k0), scale, bias);
      const float w1 = fma(TF_HC_CODE(wc, k1), scale, bias);
      part[j] = fma(a1, w1, fma(a0, w0, 0.0f));
    }
    for (ushort off = 16; off > 0; off >>= 1)
      for (int j = 0; j < 4; ++j) part[j] += simd_shuffle_xor(part[j], off);
    for (int j = 0; j < 4; ++j) t[j] += part[j];
  }
  for (int j = 0; j < 4; ++j) out[j] = tf_wo_round(t[j]);
}

#if TF_QWEN4_HC_STREAMS == 4
// Simdgroup (8 per threadgroup) d of row r.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void qwen4_hc_up_mix(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device const bfloat* NORMED [[buffer(4)]], device bfloat* MIXED [[buffer(5)]], constant TfWeightOnly& p [[buffer(6)]],
    uint lid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
  constexpr int S = QWEN4_HC_S, D = QWEN4_HC_D, W = S * D;
  const int lane = int(lid & 31u);
  const int d = int(group.x) * 8 + int(lid >> 5);
  const int r = int(group.y);
  if (d >= D || r >= p.rows) return;
  const device uchar* ws[4] = {w, w, w, w};
  const device ushort* sc[4] = {(const device ushort*)s, (const device ushort*)s, (const device ushort*)s, (const device ushort*)s};
  const device ushort* bi[4] = {(const device ushort*)b, (const device ushort*)b, (const device ushort*)b, (const device ushort*)b};
  const int c[4] = {d, D + d, 2 * D + d, 3 * D + d};
  ushort up[4];
  qwen4_mlx8_cols4(x + ulong(r) * ulong(p.k), p.k, ws, sc, bi, c, lane, up, p.reserved0);
  if (lane == 0) {
    float total = 0.0f;
    for (int k = 0; k < S; k++) {
      const size_t e = size_t(r) * W + k * D + d;
      total += float(bfloat(qwen4_pf_bsig(tf_wo_bf(up[k])) * float(NORMED[e])));
    }
    MIXED[size_t(r) * D + d] = bfloat(total / float(S));
  }
}
#endif

// Simdgroup (8 per threadgroup) of row r.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void qwen4_gate_up_act(
    device const ushort* x [[buffer(0)]], device const uchar* gw [[buffer(1)]],
    device const uchar* gs [[buffer(2)]], device const uchar* gb [[buffer(3)]],
    device const uchar* uw [[buffer(4)]], device const uchar* us [[buffer(5)]], device const uchar* ub [[buffer(6)]],
    device bfloat* A [[buffer(7)]], constant TfWeightOnly& p [[buffer(8)]],
    uint lid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
  const int lane = int(lid & 31u);
  const int c0 = (int(group.x) * 8 + int(lid >> 5)) * 2;
  const int r = int(group.y);
  if (c0 >= p.n || r >= p.rows) return;
  const bool v1 = c0 + 1 < p.n;
  const int c1 = v1 ? c0 + 1 : c0;
  const device uchar* ws[4] = {gw, gw, uw, uw};
  const device ushort* sc[4] = {(const device ushort*)gs, (const device ushort*)gs, (const device ushort*)us, (const device ushort*)us};
  const device ushort* bi[4] = {(const device ushort*)gb, (const device ushort*)gb, (const device ushort*)ub, (const device ushort*)ub};
  const int c[4] = {c0, c1, c0, c1};
  ushort y[4];
  qwen4_mlx8_cols4(x + ulong(r) * ulong(p.k), p.k, ws, sc, bi, c, lane, y, p.reserved0);
  if (lane == 0) {
    A[size_t(r) * p.n + c0] = bfloat(qwen4_pf_bsilu(tf_wo_bf(y[0])) * tf_wo_bf(y[2]));
    if (v1) A[size_t(r) * p.n + c1] = bfloat(qwen4_pf_bsilu(tf_wo_bf(y[1])) * tf_wo_bf(y[3]));
  }
}
