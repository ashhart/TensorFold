// On-the-fly GPU Q8 (group-64 symmetric int8 + float scale) quantization, projections, and fused head+topk for DFlash2.
#include <metal_stdlib>
using namespace metal;

struct Qwen4DfQuantArgs { uint n, k; };
struct Qwen4DfQArgs { uint rows, n, k, ldy, col_off, pad0; };
struct Qwen4DfHeadTopkArgs { uint rows, n, k, chunks, top, pad0; };
struct Qwen4DfTopkP2Args { uint rows, n, k; };
struct Qwen4DfRmsArgs { uint rows, heads, dim; float eps; };
struct Qwen4DfAttendArgs { uint rows, cap, kept, window, causal; float scale; ulong begin, end; uint qh, kvh; };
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
  const bool has_nan = simd_any(isnan(w0) || isnan(w1));
  const bool has_inf = simd_any(isinf(w0) || isinf(w1));
  const float am = simd_max(max(fabs(w0), fabs(w1)));
  const float sc = has_nan ? NAN : (has_inf ? INFINITY : (am > 0.0f ? (am / 127.0f) : 0.0f));
  const float inv = (!has_nan && !has_inf && am > 0.0f) ? (127.0f / am) : 0.0f;
  const int q0 = has_nan ? 1 : (has_inf ? (isinf(w0) ? (w0 > 0.0f ? 127 : -127) : 0) : int(clamp(rint(w0 * inv), -127.0f, 127.0f)));
  const int q1 = has_nan ? 1 : (has_inf ? (isinf(w1) ? (w1 > 0.0f ? 127 : -127) : 0) : int(clamp(rint(w1 * inv), -127.0f, 127.0f)));
  const int q2 = simd_shuffle_down(q0, 1u);
  const int q3 = simd_shuffle_down(q1, 1u);
  if ((lane & 1u) == 0u) {
    Wq[(size_t)row * (a.k >> 2) + (size_t)g * 16u + (lane >> 1)] = char4(char(q0), char(q1), char(q2), char(q3));
  }
  if (lane == 0u) S[(size_t)row * groups + g] = sc;
}

inline float df_q8_dot8_fast(float4 w0, float4 w1, float s, bool inf_zero, float4 x0, float4 x1) {
  const float d = dot(w0, x0) + dot(w1, x1);
  return (inf_zero && d == 0.0f) ? 0.0f : (d * s);
}

inline float df_q8_scaled_dot8(float4 w0, float4 w1, float s, float4 x0, float4 x1) {
  const float d = dot(w0, x0) + dot(w1, x1);
  return (isinf(s) && d == 0.0f && !any(w0 != 0.0f) && !any(w1 != 0.0f)) ? 0.0f : (d * s);
}

// Multi-row Q8 GEMV: 1 col/SG with K-unroll-2 (bit-exact with qwen4_df_q8_gemv_r1).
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
    const bool iz0 = isinf(s0) && !any(w0a != 0.0f) && !any(w0b != 0.0f);
    const bool iz1 = isinf(s1) && !any(w1a != 0.0f) && !any(w1b != 0.0f);
    const uint ki0 = k0 + 8u * lane;
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
      const device bfloat* xr = X + ulong(base_r + (FULL ? r : min(r, active - 1u))) * a.k + ki0;
      acc[r] += df_q8_dot8_fast(w0a, w0b, s0, iz0, float4(*(const device bfloat4*)xr), float4(*(const device bfloat4*)(xr + 4u)));
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
      const device bfloat* xr = X + ulong(base_r + (FULL ? r : min(r, active - 1u))) * a.k + ki0 + 256u;
      acc[r] += df_q8_dot8_fast(w1a, w1b, s1, iz1, float4(*(const device bfloat4*)xr), float4(*(const device bfloat4*)(xr + 4u)));
    }
  }
  for (; k0 < a.k; k0 += 256u) {
    const Qwen4DfChar8 c = wq[(k0 >> 3) + lane];
    const float s = sc[(k0 >> 6) + (lane >> 3)];
    const float4 wa = float4(c.a), wb = float4(c.b);
    const bool iz = isinf(s) && !any(wa != 0.0f) && !any(wb != 0.0f);
    const uint ki = k0 + 8u * lane;
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
      const device bfloat* xr = X + ulong(base_r + (FULL ? r : min(r, active - 1u))) * a.k + ki;
      acc[r] += df_q8_dot8_fast(wa, wb, s, iz, float4(*(const device bfloat4*)xr), float4(*(const device bfloat4*)(xr + 4u)));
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
    acc0 += df_q8_scaled_dot8(float4(c0.a), float4(c0.b), s0, x0, x1);
    if (has1) {
      const Qwen4DfChar8 c1 = wq1[(k0 >> 3) + lane];
      const float s1 = sc1[(k0 >> 6) + (lane >> 3)];
      acc1 += df_q8_scaled_dot8(float4(c1.a), float4(c1.b), s1, x0, x1);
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
      const bool iz = isinf(s) && !any(w0 != 0.0f) && !any(w1 != 0.0f);
      #pragma unroll
      for (uint r = 0u; r < ROWS; ++r) {
        const uint rr = FULL ? r : min(r, active - 1u);
        const device bfloat* xr = X + ulong(base_r + rr) * a.k + ki;
        acc[r] += df_q8_dot8_fast(w0, w1, s, iz, float4(*(const device bfloat4*)xr), float4(*(const device bfloat4*)(xr + 4u)));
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

inline void df_topk16_insert(
    float v, uint j, threadgroup float* vals, threadgroup uint* ids,
    thread float& cur_min, thread uint& cur_id, thread uint& cur_pos, thread bool& has_nan) {
  if (isnan(v)) { has_nan = true; return; }
  if (v > cur_min || (v == cur_min && j < cur_id)) {
    vals[cur_pos] = v;
    ids[cur_pos] = j;
    float mn = vals[0];
    uint mid = ids[0], mp = 0u;
    for (uint m = 1u; m < 16u; ++m) {
      if (vals[m] < mn || (vals[m] == mn && ids[m] > mid)) { mn = vals[m]; mid = ids[m]; mp = m; }
    }
    cur_min = mn;
    cur_id = mid;
    cur_pos = mp;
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
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float cur_min[7] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY };
  uint cur_id[7] = { 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu };
  uint cur_pos[7] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u };
  bool row_nan[7] = { false, false, false, false, false, false, false };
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
        a0[r] += df_q8_scaled_dot8(w0a, w0b, s0, x0, x1);
        a1[r] += df_q8_scaled_dot8(w1a, w1b, s1, x0, x1);
      }
    }
    #pragma unroll
    for (uint r = 0u; r < 7u; ++r) {
      const float v0 = simd_sum(a0[r]);
      const float v1 = has1 ? simd_sum(a1[r]) : -INFINITY;
      if (lane == 0u && r < a.rows) {
        df_topk16_insert(v0, j0, sv[sg][r], si[sg][r], cur_min[r], cur_id[r], cur_pos[r], row_nan[r]);
        if (has1) df_topk16_insert(v1, j1, sv[sg][r], si[sg][r], cur_min[r], cur_id[r], cur_pos[r], row_nan[r]);
      }
    }
  }
  if (lane == 0u) {
    for (uint r = 0u; r < a.rows; ++r) {
      if (row_nan[r]) { sv[sg][r][0] = NAN; si[sg][r][0] = 0u; }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < a.rows) {
    float lv[4]; uint li[4];
    bool lane_nan = false;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      const uint idx = lane + c * 32u;
      lv[c] = sv[idx >> 4][sg][idx & 15u];
      li[c] = si[idx >> 4][sg][idx & 15u];
      if (isnan(lv[c])) lane_nan = true;
    }
    const size_t out_base = ((size_t)sg * a.chunks + tg) * a.top;
    if (simd_any(lane_nan)) {
      if (lane < a.top) { VOUT[out_base + lane] = NAN; IOUT[out_base + lane] = 0u; }
    } else {
      for (uint m = 0u; m < a.top; ++m) {
        float bv = lv[0]; uint bi = li[0], bp = 0u;
        #pragma unroll
        for (uint c = 1u; c < 4u; ++c) {
          if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; bp = c; }
        }
        const float gm = simd_max(bv);
        const uint gi = simd_min(bv == gm ? bi : 0xffffffffu);
        if (bi == gi && gi != 0xffffffffu) { lv[bp] = -INFINITY; li[bp] = 0xffffffffu; }
        if (lane == 0u) { VOUT[out_base + m] = gm; IOUT[out_base + m] = gi; }
      }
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
  bool local_nan = false;
  for (uint idx = t; idx < p.n && cnt < 24u; idx += 256u) {
    const float v = VIN[base + idx];
    if (isnan(v)) local_nan = true;
    lv[cnt] = v;
    li[cnt] = IIN[base + idx];
    ++cnt;
  }
  const bool sg_has_nan = simd_any(local_nan);
  if (lane == 0u) sg_v[sg] = sg_has_nan ? NAN : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const bool any_nan = simd_any(lane < 8u && isnan(sg_v[lane]));
    if (lane == 0u) sg_v[0] = any_nan ? NAN : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (isnan(sg_v[0])) {
    if (t < p.k) { VOUT[(size_t)row * p.k + t] = NAN; IOUT[(size_t)row * p.k + t] = 0u; }
    return;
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
    if (cnt > 0u && bi == sg_i[0] && sg_i[0] != 0xffffffffu) { lv[bp] = -INFINITY; li[bp] = 0xffffffffu; }
  }
}

// Single-pass SIMD-parallel RMSNorm for DFlash2 (128 threads = 4 SGs per (row, head), vectorized bfloat4).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_df_rms_fast(
    const device bfloat* X [[buffer(0)]], const device float* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Qwen4DfRmsArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
  if (tg >= a.rows * a.heads) return;
  const device bfloat* xr = X + size_t(tg) * a.dim;
  device bfloat* yr = Y + size_t(tg) * a.dim;
  float sum = 0.0f;
  for (uint d = tid * 4u; d < a.dim; d += 512u) {
    const float4 v = float4(*(const device bfloat4*)(xr + d));
    sum += dot(v, v);
  }
  const float ssum = simd_sum(sum);
  threadgroup float partial[4];
  if (lane == 0u) partial[sg] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = metal::rsqrt((partial[0] + partial[1] + partial[2] + partial[3]) / float(a.dim) + a.eps);
  for (uint d = tid * 4u; d < a.dim; d += 512u) {
    const float4 v = float4(*(const device bfloat4*)(xr + d));
    const float4 w = *(const device float4*)(W + d);
    *(device bfloat4*)(yr + d) = bfloat4(v * inv * w);
  }
}

// Single-pass online-softmax SIMD attention for DFlash2 (dim == 128, 4 SGs/TG split keys, zero DRAM score buffer).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_df_attend_fast(
    const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]], const device bfloat* V [[buffer(2)]],
    const device bfloat* RK [[buffer(3)]], const device bfloat* RV [[buffer(4)]],
    constant Qwen4DfAttendArgs& a [[buffer(5)]], device bfloat* Y [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, row = tg.y;
  if (h >= a.qh || row >= a.rows) return;
  const uint kh = h / (a.qh / a.kvh), keys = a.kept + a.rows, d4 = lane * 4u;
  const float4 q4 = float4(*(const device bfloat4*)(Q + (size_t(row) * a.qh + h) * 128u + d4));
  float m = -INFINITY, l = 0.0f;
  float4 o4 = float4(0.0f);
  for (uint j = sg; j < keys; j += 4u) {
    const bool visible = j < a.kept ? a.end + row - (a.begin + j) <= a.window : (!a.causal || j - a.kept <= row);
    if (!visible) continue;
    const size_t at = (j < a.kept ? (a.begin + j) % a.cap : j - a.kept) * size_t(a.kvh) * 128u + size_t(kh) * 128u + d4;
    const float4 k4 = float4(*(const device bfloat4*)((j < a.kept ? RK : K) + at));
    const float sc = simd_sum(dot(q4, k4)) * a.scale;
    const float nm = max(m, sc);
    const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
    const float p = metal::exp(sc - nm);
    const float4 v4 = float4(*(const device bfloat4*)((j < a.kept ? RV : V) + at));
    o4 = o4 * alpha + p * v4;
    l = l * alpha + p;
    m = nm;
  }
  threadgroup float sm[4], sl[4];
  threadgroup float4 so[4][32];
  if (lane == 0u) { sm[sg] = m; sl[sg] = l; }
  so[sg][lane] = o4;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float gm = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
    float tl = 0.0f;
    float4 to = float4(0.0f);
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      if (sm[s] != -INFINITY) {
        const float w = metal::exp(sm[s] - gm);
        tl += sl[s] * w;
        to += so[s][lane] * w;
      }
    }
    *(device bfloat4*)(Y + (size_t(row) * a.qh + h) * 128u + d4) = bfloat4(to / tl);
  }
}
