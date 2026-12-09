// On-the-fly GPU Q8 (group-64 symmetric int8 + float scale) quantization, projections, and fused head+topk for DFlash2.
#include <metal_stdlib>
using namespace metal;

struct Qwen4DfQuantArgs { uint n, k; };
struct Qwen4DfQArgs { uint rows, n, k, ldy, col_off, pad0; };
struct Qwen4DfHeadTopkArgs { uint rows, n, k, chunks, top, pad0; };
struct Qwen4DfTopkP2Args { uint rows, n, k; };
struct Qwen4DfChar8 { char4 a, b; };

// Quantize BF16 [N, K] into Q8 group-64 symmetric int8 + float scale; grid=(K/64, N, 1), tg=(32, 1, 1).
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_df_quant_q8(
    const device bfloat* W [[buffer(0)]], device char4* Wq [[buffer(1)]], device float* S [[buffer(2)]],
    constant Qwen4DfQuantArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tg.x, row = tg.y, groups = a.k >> 6;
  if (g >= groups || row >= a.n) return;
  const size_t base = (size_t)row * a.k + (size_t)g * 64u + 2u * lane;
  const float w0 = float(W[base]), w1 = float(W[base + 1u]);
  const float am = simd_max(max(fabs(w0), fabs(w1)));
  const float sc = am > 0.0f ? (am / 127.0f) : 0.0f;
  const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
  const int q0 = int(clamp(rint(w0 * inv), -127.0f, 127.0f));
  const int q1 = int(clamp(rint(w1 * inv), -127.0f, 127.0f));
  const int q2 = simd_shuffle_down(q0, 1u);
  const int q3 = simd_shuffle_down(q1, 1u);
  if ((lane & 1u) == 0u) {
    Wq[(size_t)row * (a.k >> 2) + (size_t)g * 16u + (lane >> 1)] = char4(char(q0), char(q1), char(q2), char(q3));
  }
  if (lane == 0u) S[(size_t)row * groups + g] = sc;
}

// Multi-row Q8 GEMV: 1 col/SG with K-unroll-2 (halves accumulator registers and doubles TG occupancy).
template <uint ROWS, bool FULL>
inline void df_q8_gemv_chunk(
    const device bfloat* X, const device Qwen4DfChar8* wq, const device float* sc,
    constant Qwen4DfQArgs& a, device bfloat* Y, uint j, uint lane, uint base_r, uint active) {
  float acc[ROWS];
  #pragma unroll
  for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
  uint k0 = 0u;
  for (; k0 + 256u < a.k; k0 += 512u) {
    const uint wi0 = (k0 >> 3) + lane, si0 = (k0 >> 6) + (lane >> 3);
    const Qwen4DfChar8 c0 = wq[wi0], c1 = wq[wi0 + 32u];
    const float s0 = sc[si0], s1 = sc[si0 + 4u];
    const float4 w0a = float4(c0.a), w0b = float4(c0.b), w1a = float4(c1.a), w1b = float4(c1.b);
    const uint ki0 = k0 + 8u * lane;
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
      const device bfloat* xr = X + ulong(base_r + (FULL ? r : min(r, active - 1u))) * a.k + ki0;
      acc[r] = fma(dot(w0a, float4(*(const device bfloat4*)xr)) + dot(w0b, float4(*(const device bfloat4*)(xr + 4u))), s0, acc[r]);
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
      const device bfloat* xr = X + ulong(base_r + (FULL ? r : min(r, active - 1u))) * a.k + ki0 + 256u;
      acc[r] = fma(dot(w1a, float4(*(const device bfloat4*)xr)) + dot(w1b, float4(*(const device bfloat4*)(xr + 4u))), s1, acc[r]);
    }
  }
  for (; k0 < a.k; k0 += 256u) {
    const Qwen4DfChar8 c = wq[(k0 >> 3) + lane];
    const float s = sc[(k0 >> 6) + (lane >> 3)];
    const float4 wa = float4(c.a), wb = float4(c.b);
    const uint ki = k0 + 8u * lane;
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
      const device bfloat* xr = X + ulong(base_r + (FULL ? r : min(r, active - 1u))) * a.k + ki;
      acc[r] = fma(dot(wa, float4(*(const device bfloat4*)xr)) + dot(wb, float4(*(const device bfloat4*)(xr + 4u))), s, acc[r]);
    }
  }
  #pragma unroll
  for (uint r = 0u; r < ROWS; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u && r < active) Y[ulong(base_r + r) * a.ldy + a.col_off + j] = bfloat(v);
  }
}

template <uint ROWS>
inline void df_q8_gemv_multi(
    const device bfloat* X, const device Qwen4DfChar8* Wq, const device float* S, device bfloat* Y,
    constant Qwen4DfQArgs& a, uint tg, uint sgs, uint sg, uint lane) {
  const uint j = tg * sgs + sg;
  if (a.rows == 0u || j >= a.n) return;
  const device Qwen4DfChar8* wq = Wq + ulong(j) * (a.k >> 3);
  const device float* sc = S + ulong(j) * (a.k >> 6);
  for (uint base_r = 0u; base_r < a.rows; base_r += ROWS) {
    const uint active = min(ROWS, a.rows - base_r);
    if (active == ROWS) df_q8_gemv_chunk<ROWS, true>(X, wq, sc, a, Y, j, lane, base_r, ROWS);
    else df_q8_gemv_chunk<ROWS, false>(X, wq, sc, a, Y, j, lane, base_r, active);
  }
}

#define DF_Q8_GEMV_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device Qwen4DfChar8* Wq [[buffer(1)]], const device float* S [[buffer(2)]], \
    device bfloat* Y [[buffer(3)]], constant Qwen4DfQArgs& a [[buffer(4)]], \
    uint tg [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  df_q8_gemv_multi<ROWS>(X, Wq, S, Y, a, tg, sgs, sg, lane); \
}

DF_Q8_GEMV_KERNEL(qwen4_df_q8_gemv_r4, 4u)
DF_Q8_GEMV_KERNEL(qwen4_df_q8_gemv_r8, 8u)

// Single-row Q8 GEMV: 4 SGs x 2 cols/SG = 8 cols/TG.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_df_q8_gemv_r1(
    const device bfloat* X [[buffer(0)]], const device Qwen4DfChar8* Wq [[buffer(1)]], const device float* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]], constant Qwen4DfQArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint j0 = tg * 8u + sg * 2u;
  if (a.rows == 0u || j0 >= a.n) return;
  const uint j1 = j0 + 1u;
  const bool has1 = j1 < a.n;
  const uint kw = a.k >> 3, kg = a.k >> 6;
  const device Qwen4DfChar8* wq0 = Wq + ulong(j0) * kw;
  const device float* sc0 = S + ulong(j0) * kg;
  const device Qwen4DfChar8* wq1 = has1 ? (Wq + ulong(j1) * kw) : wq0;
  const device float* sc1 = has1 ? (S + ulong(j1) * kg) : sc0;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint k0 = 0u; k0 < a.k; k0 += 256u) {
    const uint ki = k0 + 8u * lane;
    const float4 x0 = float4(*(const device bfloat4*)(X + ki));
    const float4 x1 = float4(*(const device bfloat4*)(X + ki + 4u));
    const Qwen4DfChar8 c0 = wq0[(k0 >> 3) + lane];
    const float s0 = sc0[(k0 >> 6) + (lane >> 3)];
    acc0 = fma(dot(float4(c0.a), x0) + dot(float4(c0.b), x1), s0, acc0);
    if (has1) {
      const Qwen4DfChar8 c1 = wq1[(k0 >> 3) + lane];
      const float s1 = sc1[(k0 >> 6) + (lane >> 3)];
      acc1 = fma(dot(float4(c1.a), x0) + dot(float4(c1.b), x1), s1, acc1);
    }
  }
  const float r0 = simd_sum(acc0), r1 = simd_sum(acc1);
  if (lane == 0u) {
    Y[a.col_off + j0] = bfloat(r0);
    if (has1) Y[a.col_off + j1] = bfloat(r1);
  }
}

// K-split Q8 GEMV for small-N projections (k_proj, v_proj, n <= 512): 1 col/TG, 4 SGs split K.
template <uint ROWS, bool FULL>
inline void df_q8_ksplit_chunk(
    const device bfloat* X, const device Qwen4DfChar8* wq, const device float* sc, constant Qwen4DfQArgs& a,
    device bfloat* Y, uint j, uint sg, uint lane, uint tid, uint base_r, uint active,
    threadgroup float (&part)[4][ROWS]) {
  float acc[ROWS];
  #pragma unroll
  for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
  for (uint k0 = 0u; k0 < a.k; k0 += 1024u) {
    const uint ki = k0 + 8u * tid;
    if (ki < a.k) {
      const Qwen4DfChar8 c = wq[(k0 >> 3) + tid];
      const float s = sc[(k0 >> 6) + (tid >> 3)];
      const float4 w0 = float4(c.a), w1 = float4(c.b);
      #pragma unroll
      for (uint r = 0u; r < ROWS; ++r) {
        const uint rr = FULL ? r : min(r, active - 1u);
        const device bfloat* xr = X + ulong(base_r + rr) * a.k + ki;
        acc[r] = fma(dot(w0, float4(*(const device bfloat4*)xr)) + dot(w1, float4(*(const device bfloat4*)(xr + 4u))), s, acc[r]);
      }
    }
  }
  #pragma unroll
  for (uint r = 0u; r < ROWS; ++r) {
    const float s = simd_sum(acc[r]);
    if (lane == 0u) part[sg][r] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < active) {
    Y[ulong(base_r + lane) * a.ldy + a.col_off + j] = bfloat(part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane]);
  }
}

template <uint ROWS>
inline void df_q8_ksplit_multi(
    const device bfloat* X, const device Qwen4DfChar8* Wq, const device float* S, device bfloat* Y,
    constant Qwen4DfQArgs& a, uint tg, uint sg, uint lane, uint tid, threadgroup float (&part)[4][ROWS]) {
  const uint j = tg;
  if (a.rows == 0u || j >= a.n) return;
  const device Qwen4DfChar8* wq = Wq + ulong(j) * (a.k >> 3);
  const device float* sc = S + ulong(j) * (a.k >> 6);
  for (uint base_r = 0u; base_r < a.rows; base_r += ROWS) {
    if (base_r != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint active = min(ROWS, a.rows - base_r);
    if (active == ROWS) df_q8_ksplit_chunk<ROWS, true>(X, wq, sc, a, Y, j, sg, lane, tid, base_r, ROWS, part);
    else df_q8_ksplit_chunk<ROWS, false>(X, wq, sc, a, Y, j, sg, lane, tid, base_r, active, part);
  }
}

#define DF_Q8_KSPLIT_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device Qwen4DfChar8* Wq [[buffer(1)]], const device float* S [[buffer(2)]], \
    device bfloat* Y [[buffer(3)]], constant Qwen4DfQArgs& a [[buffer(4)]], \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup float part[4][ROWS]; \
  df_q8_ksplit_multi<ROWS>(X, Wq, S, Y, a, tg, sg, lane, tid, part); \
}

DF_Q8_KSPLIT_KERNEL(qwen4_df_q8_ksplit_r1, 1u)
DF_Q8_KSPLIT_KERNEL(qwen4_df_q8_ksplit_r4, 4u)
DF_Q8_KSPLIT_KERNEL(qwen4_df_q8_ksplit_r8, 8u)

// Fused Q8 gate + up + SwiGLU for 8-row draft block: FULL unroll, parametric SGs (128t), reads X once.
template <bool FULL>
inline void df_q8_gu_chunk(
    const device bfloat* X, const device Qwen4DfChar8* wgq, const device float* sbg,
    const device Qwen4DfChar8* wuq, const device float* sbu, device bfloat* A,
    constant Qwen4DfQArgs& a, uint j, uint lane, uint base_r, uint active) {
  float ag[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  float au[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  for (uint k0 = 0u; k0 < a.k; k0 += 256u) {
    const uint wi = (k0 >> 3) + lane, si = (k0 >> 6) + (lane >> 3);
    const Qwen4DfChar8 cg = wgq[wi], cu = wuq[wi];
    const float sgv = sbg[si], suv = sbu[si];
    const float4 wg0 = float4(cg.a), wg1 = float4(cg.b);
    const float4 wu0 = float4(cu.a), wu1 = float4(cu.b);
    const uint ki = k0 + 8u * lane;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const device bfloat* xr = X + ulong(base_r + (FULL ? r : min(r, active - 1u))) * a.k + ki;
      const float4 x0 = float4(*(const device bfloat4*)xr);
      const float4 x1 = float4(*(const device bfloat4*)(xr + 4u));
      ag[r] = fma(dot(wg0, x0) + dot(wg1, x1), sgv, ag[r]);
      au[r] = fma(dot(wu0, x0) + dot(wu1, x1), suv, au[r]);
    }
  }
  #pragma unroll
  for (uint r = 0u; r < 8u; ++r) {
    const float g = float(bfloat(simd_sum(ag[r])));
    const float u = float(bfloat(simd_sum(au[r])));
    if (lane == 0u && r < active) {
      const float e = precise::exp(-fabs(g)), y = 1.0f / (1.0f + e);
      const float s = g < 0.0f ? e * y : y;
      A[ulong(base_r + r) * a.ldy + j] = bfloat(float(bfloat(g * s)) * u);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_df_q8_gu_silu_r8(
    const device bfloat* X [[buffer(0)]],
    const device Qwen4DfChar8* Wgq [[buffer(1)]], const device float* Sg [[buffer(2)]],
    const device Qwen4DfChar8* Wuq [[buffer(3)]], const device float* Su [[buffer(4)]],
    device bfloat* A [[buffer(5)]], constant Qwen4DfQArgs& a [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint j = tg * sgs + sg;
  if (a.rows == 0u || j >= a.n) return;
  const uint kw = a.k >> 3, kg = a.k >> 6;
  const device Qwen4DfChar8* wgq = Wgq + ulong(j) * kw;
  const device float* sbg = Sg + ulong(j) * kg;
  const device Qwen4DfChar8* wuq = Wuq + ulong(j) * kw;
  const device float* sbu = Su + ulong(j) * kg;
  for (uint base_r = 0u; base_r < a.rows; base_r += 8u) {
    const uint active = min(8u, a.rows - base_r);
    if (active == 8u) df_q8_gu_chunk<true>(X, wgq, sbg, wuq, sbu, A, a, j, lane, base_r, 8u);
    else df_q8_gu_chunk<false>(X, wgq, sbg, wuq, sbu, A, a, j, lane, base_r, active);
  }
}

// Fused Q8 draft lm_head + per-TG top-16 (avoids materializing a [rows, vocab] logits buffer).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_df_q8_head_topk(
    const device bfloat* X [[buffer(0)]], const device Qwen4DfChar8* Wq [[buffer(1)]], const device float* S [[buffer(2)]],
    device float* VOUT [[buffer(3)]], device uint* IOUT [[buffer(4)]], constant Qwen4DfHeadTopkArgs& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.chunks || a.rows == 0u) return;
  threadgroup float sv[8][7][16];
  threadgroup uint si[8][7][16];
  if (lane < 16u) {
    #pragma unroll
    for (uint r = 0u; r < 7u; ++r) { sv[sg][r][lane] = -INFINITY; si[sg][r][lane] = 0xffffffffu; }
  }
  float cur_min[7] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY };
  uint cur_pos[7] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u };
  const uint chunk_sz = (a.n + a.chunks - 1u) / a.chunks;
  const uint beg = tg * chunk_sz;
  const uint end = min(beg + chunk_sz, a.n);
  const uint kw = a.k >> 3, kg = a.k >> 6;
  for (uint j0 = beg + sg * 2u; j0 < end; j0 += 16u) {
    const uint j1 = j0 + 1u;
    const bool has1 = j1 < end;
    const device Qwen4DfChar8* wq0 = Wq + ulong(j0) * kw;
    const device float* sc0 = S + ulong(j0) * kg;
    const device Qwen4DfChar8* wq1 = has1 ? (Wq + ulong(j1) * kw) : wq0;
    const device float* sc1 = has1 ? (S + ulong(j1) * kg) : sc0;
    float a0[7] = { 0, 0, 0, 0, 0, 0, 0 };
    float a1[7] = { 0, 0, 0, 0, 0, 0, 0 };
    for (uint k0 = 0u; k0 < a.k; k0 += 256u) {
      const Qwen4DfChar8 c0 = wq0[(k0 >> 3) + lane], c1 = wq1[(k0 >> 3) + lane];
      const float s0 = sc0[(k0 >> 6) + (lane >> 3)], s1 = sc1[(k0 >> 6) + (lane >> 3)];
      const float4 w0a = float4(c0.a), w0b = float4(c0.b);
      const float4 w1a = float4(c1.a), w1b = float4(c1.b);
      const uint ki = k0 + 8u * lane;
      #pragma unroll
      for (uint r = 0u; r < 7u; ++r) {
        const device bfloat* xr = X + ulong(min(r, a.rows - 1u)) * a.k + ki;
        const float4 x0 = float4(*(const device bfloat4*)xr);
        const float4 x1 = float4(*(const device bfloat4*)(xr + 4u));
        a0[r] = fma(dot(w0a, x0) + dot(w0b, x1), s0, a0[r]);
        a1[r] = fma(dot(w1a, x0) + dot(w1b, x1), s1, a1[r]);
      }
    }
    #pragma unroll
    for (uint r = 0u; r < 7u; ++r) {
      const float v0 = simd_sum(a0[r]);
      const float v1 = has1 ? simd_sum(a1[r]) : -INFINITY;
      if (lane == 0u && r < a.rows) {
        if (v0 > cur_min[r]) {
          sv[sg][r][cur_pos[r]] = v0; si[sg][r][cur_pos[r]] = j0;
          float mn = sv[sg][r][0]; uint mp = 0u;
          for (uint m = 1u; m < 16u; ++m) if (sv[sg][r][m] < mn) { mn = sv[sg][r][m]; mp = m; }
          cur_min[r] = mn; cur_pos[r] = mp;
        }
        if (has1 && v1 > cur_min[r]) {
          sv[sg][r][cur_pos[r]] = v1; si[sg][r][cur_pos[r]] = j1;
          float mn = sv[sg][r][0]; uint mp = 0u;
          for (uint m = 1u; m < 16u; ++m) if (sv[sg][r][m] < mn) { mn = sv[sg][r][m]; mp = m; }
          cur_min[r] = mn; cur_pos[r] = mp;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < a.rows) {
    float lv[4]; uint li[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      const uint idx = lane + c * 32u;
      lv[c] = sv[idx >> 4][sg][idx & 15u];
      li[c] = si[idx >> 4][sg][idx & 15u];
    }
    const size_t out_base = ((size_t)sg * a.chunks + tg) * a.top;
    for (uint m = 0u; m < a.top; ++m) {
      float bv = lv[0]; uint bi = li[0], bp = 0u;
      #pragma unroll
      for (uint c = 1u; c < 4u; ++c) {
        if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; bp = c; }
      }
      const float gm = simd_max(bv);
      const uint gi = simd_min(bv == gm ? bi : 0xffffffffu);
      if (bi == gi) lv[bp] = -INFINITY;
      if (lane == 0u) { VOUT[out_base + m] = gm; IOUT[out_base + m] = gi; }
    }
  }
}

// Merge chunk winners per row (up to 6144 candidates) into exact top-k using 8 SGs (256 threads).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_df_topk_p2(
    const device float* VIN [[buffer(0)]], const device uint* IIN [[buffer(1)]],
    constant Qwen4DfTopkP2Args& p [[buffer(2)]], device float* VOUT [[buffer(3)]], device uint* IOUT [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;
  const size_t base = (size_t)row * p.n;
  threadgroup float sg_v[8];
  threadgroup uint sg_i[8];
  float lv[24];
  uint li[24];
  uint cnt = 0u;
  for (uint idx = t; idx < p.n && cnt < 24u; idx += 256u) {
    lv[cnt] = VIN[base + idx];
    li[cnt] = IIN[base + idx];
    ++cnt;
  }
  for (uint m = 0u; m < p.k; ++m) {
    float bv = -INFINITY;
    uint bi = 0xffffffffu, bp = 0u;
    for (uint c = 0u; c < cnt; ++c) {
      if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; bp = c; }
    }
    const float sm = simd_max(bv);
    const uint si = simd_min(bv == sm ? bi : 0xffffffffu);
    if (lane == 0u) { sg_v[sg] = sm; sg_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float v = lane < 8u ? sg_v[lane] : -INFINITY;
      const uint id = lane < 8u ? sg_i[lane] : 0xffffffffu;
      const float gm = simd_max(v);
      const uint gi = simd_min(v == gm ? id : 0xffffffffu);
      if (lane == 0u) {
        sg_v[0] = gm; sg_i[0] = gi;
        VOUT[(size_t)row * p.k + m] = gm;
        IOUT[(size_t)row * p.k + m] = gi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (cnt > 0u && bi == sg_i[0]) lv[bp] = -INFINITY;
  }
}
