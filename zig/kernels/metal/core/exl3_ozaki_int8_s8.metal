// S=8 Ozaki-II dense prefill: exact ulong CRT, fused rotate/encode, and zero-sync int96/non-finite fixup.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
using namespace metal;

struct TfOzakiOutArgs {
  uint n, sv_signs, has_bias, output_f32;
  ulong y_stride;
};

inline void tf_ozaki_rot_enc_x_s8_impl(const device ushort* x, const device ushort* su,
                                       device int8_t* A, device int* ex,
                                       device atomic_uint* strip_lossy, device atomic_uint* cum_lossy,
                                       constant TfExl3ToRotArgs& r, constant TfOzakiEncodeArgs& a,
                                       uint row, uint tid, uint sg, uint lane,
                                       threadgroup half* xr, threadgroup float* red) {
  if (row >= r.rows) return;
  for (uint base = sg * 128u; base < r.k; base += 4u * 128u) {
    float v[4];
    for (uint q = 0u; q < 4u; ++q) {
      const uint at = base + lane + 32u * q;
      v[q] = as_type<float>(uint(x[ulong(row) * r.x_stride + at]) << 16u) * tf_exl3_to_scale(su, at, r.su_signs);
    }
    tf_exl3_to_hadamard(v, lane);
    for (uint q = 0u; q < 4u; ++q) xr[base + lane + 32u * q] = half(v[q] * 0.08838834764831845f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float local = 0.0f;
  for (uint kk = tid; kk < r.k; kk += 128u) {
    const float av = fabs(float(xr[kk]));
    local = (av != av || av > local) ? av : local;
  }
  const bool lane_bad = !isfinite(local);
  local = simd_max(local);
  const bool sg_bad = simd_any(lane_bad);
  if (sg_bad) local = NAN;
  if (lane == 0u) red[sg] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool bad = !isfinite(red[0]) || !isfinite(red[1]) || !isfinite(red[2]) || !isfinite(red[3]);
  const float amax = bad ? NAN : max(max(red[0], red[1]), max(red[2], red[3]));
  const bool ok = isfinite(amax);
  if (tid == 0u) {
    ex[row] = ok ? tf_ozaki_ceil_log2_pos(amax) : 0x7fffffff;
    if (!ok) {
      atomic_store_explicit(&strip_lossy[0], 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(&cum_lossy[0], 1u, memory_order_relaxed);
    }
  }
  if (!ok) return;
  const int e = tf_ozaki_ceil_log2_pos(amax);
  const float sv = exp2(float(a.bx - e));
  const ulong plane = ulong(a.rows) * ulong(a.k), row_base = ulong(row) * ulong(a.k);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bool lane_lossy = false;
  for (uint kk = tid; kk < r.k; kk += 128u) {
    const float s = float(xr[kk]) * sv;
    const bool lossy_coord = trunc(s) != s;
    lane_lossy = lane_lossy || lossy_coord;
    const int X = int(round(s));
#pragma clang loop unroll(full)
    for (uint s_i = 0u; s_i < 8u; ++s_i) {
      A[ulong(s_i) * plane + row_base + kk] = int8_t(tf_ozaki_centered(X, TF_OZAKI_MODS[s_i], TF_OZAKI_INVM[s_i]));
    }
  }
  const bool any_lossy = simd_any(lane_lossy);
  if (lane == 0u) red[sg] = any_lossy ? 1.0f : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool row_lossy = red[0] != 0.0f || red[1] != 0.0f || red[2] != 0.0f || red[3] != 0.0f;
  if (tid == 0u && row_lossy) {
    ex[row] = 0x7fffffff;
    atomic_store_explicit(&strip_lossy[0], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&cum_lossy[0], 1u, memory_order_relaxed);
  }
}

#define TF_OZAKI_ROT_ENC_ON(NAME, KMAX)                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],                                \
      device int8_t* A [[buffer(2)]], device int* ex [[buffer(3)]],                                               \
      device atomic_uint* strip_lossy [[buffer(6)]], device atomic_uint* cum_lossy [[buffer(7)]],                 \
      constant TfExl3ToRotArgs& r [[buffer(4)]], constant TfOzakiEncodeArgs& a [[buffer(5)]],                     \
      uint2 tg [[threadgroup_position_in_grid]],                                                                  \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                       \
      uint lane [[thread_index_in_simdgroup]]) {                                                                  \
    threadgroup half xr[KMAX];                                                                                    \
    threadgroup float red[4];                                                                                     \
    tf_ozaki_rot_enc_x_s8_impl(x, su, A, ex, strip_lossy, cum_lossy, r, a, tg.x, tid, sg, lane, xr, red);         \
  }
TF_OZAKI_ROT_ENC_ON(tf_ozaki_rot_enc_x_s8, 5120u)
TF_OZAKI_ROT_ENC_ON(tf_ozaki_rot_enc_x_s8_k8192, 8192u)
#undef TF_OZAKI_ROT_ENC_ON

struct TfOzakiCrtUlongArgs {
  uint rows, n, count;
  int bx, bw;
};

inline float tf_ozaki_crt_ulong_value_s8(const device uchar* C, const device int* ex,
                                         uint row, uint col, constant TfOzakiCrtUlongArgs& a) {
  const uint total = a.rows * a.n, gid = row * a.n + col;
  const ulong M = TF_OZAKI_M, MHALF = TF_OZAKI_MHALF;
  ulong acc = 0ul;
#pragma clang loop unroll(full)
  for (uint s = 0u; s < 8u; ++s) {
    const int m = TF_OZAKI_MODS[s];
    const uint r = uint(C[ulong(s) * ulong(total) + gid]);
    const uint u = (r * TF_OZAKI_INVS[s]) % uint(m);
    const ulong term = ulong(u) * TF_OZAKI_MI[s];
    const ulong rem = M - term;
    if (acc >= rem) acc -= rem;
    else acc += term;
  }
  const long signed_c = (acc >= MHALF) ? -long(M - acc) : long(acc);
  return ldexp(float(signed_c), ex[row] - 47);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ozaki_crt_ulong_rotate_out_s8(
    const device uchar* C [[buffer(0)]], const device int* ex [[buffer(1)]],
    const device ushort* sv [[buffer(2)]], const device half* bias [[buffer(3)]],
    device uchar* y [[buffer(4)]], constant TfOzakiCrtUlongArgs& a [[buffer(5)]],
    constant TfOzakiOutArgs& o [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= a.rows || ex[row] == 0x7fffffff) return;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    v[j] = col < a.n ? tf_ozaki_crt_ulong_value_s8(C, ex, row, col, a) : 0.0f;
  }
  tf_exl3_to_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    if (n >= o.n) continue;
    float out = (v[j] * 0.08838834764831845f) * tf_exl3_to_scale(sv, n, o.sv_signs);
    if (o.has_bias != 0u) out += float(bias[n]);
    const ulong at = ulong(row) * o.y_stride + n;
    if (o.output_f32 != 0u) reinterpret_cast<device float*>(y)[at] = out;
    else reinterpret_cast<device bfloat*>(y)[at] = bfloat(out);
  }
}

// Per-row zero-sync GPU fixup: exact signed int96 (finite) or ascending-k FP32 dot (non-finite).
inline void tf_ozaki_fixup_s8_impl(const device ushort* x, const device ushort* su,
                                   const device uchar* trellis, const device ushort* sv,
                                   const device half* bias, device uchar* y,
                                   const device int* ex, const device uint* strip_lossy,
                                   const device int* mul1_w_int, constant TfOzakiFixupArgs& f,
                                   uint tid, uint sg, uint lane, uint2 tg,
                                   threadgroup half* xr, threadgroup float* red,
                                   threadgroup float* sums) {
  if (strip_lossy[0] == 0u) return;
  const uint base = tg.x * 128u;
  const uint col = base + tid;
  const uint nc = col & 15u;
  const device uchar* col_tiles = trellis + ulong(col >> 4u) * f.tile_n_stride;
  for (uint row = tg.y; row < f.rows; row += f.row_stride) {
    if (ex[row] != 0x7fffffff) continue;
    for (uint kb0 = sg * 128u; kb0 < f.k; kb0 += 4u * 128u) {
      float v[4];
      for (uint q = 0u; q < 4u; ++q) {
        const uint at = kb0 + lane + 32u * q;
        v[q] = as_type<float>(uint(x[ulong(row) * f.x_stride + at]) << 16u) * tf_exl3_to_scale(su, at, f.su_signs);
      }
      tf_exl3_to_hadamard(v, lane);
      for (uint q = 0u; q < 4u; ++q) xr[kb0 + lane + 32u * q] = half(v[q] * 0.08838834764831845f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local = 0.0f;
    for (uint kk = tid; kk < f.k; kk += 128u) {
      const float av = fabs(float(xr[kk]));
      local = (av != av || av > local) ? av : local;
    }
    const bool lane_bad = !isfinite(local);
    local = simd_max(local);
    const bool sg_bad = simd_any(lane_bad);
    if (sg_bad) local = NAN;
    if (lane == 0u) red[sg] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool bad = !isfinite(red[0]) || !isfinite(red[1]) || !isfinite(red[2]) || !isfinite(red[3]);
    if (!bad) {
      uint lo = 0u, mid = 0u;
      int hi = 0;
      for (uint kk = 0u; kk < f.k; ++kk) {
        const device uchar* tile = col_tiles + ulong(kk >> 4u) * f.tile_k_stride;
        const ushort st = tf_ozaki_state_at(tile, f.halves, kk & 15u, nc);
        const long xq = long(ldexp(float(xr[kk]), 24));
        const long prod = xq * long(mul1_w_int[tf_ozaki_mul1_sum(st)]);
        tf_ozaki_int96_add(lo, mid, hi, prod);
      }
      sums[tid] = tf_ozaki_int96_to_f32_rne(lo, mid, hi);
    } else {
      float acc = 0.0f;
      for (uint kk = 0u; kk < f.k; ++kk) {
        const device uchar* tile = col_tiles + ulong(kk >> 4u) * f.tile_k_stride;
        const ushort st = tf_ozaki_state_at(tile, f.halves, kk & 15u, nc);
        acc += float(xr[kk]) * float(tf_ozaki_mul1_f16(st));
      }
      sums[tid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float v[4];
      for (uint j = 0u; j < 4u; ++j) v[j] = sums[lane + 32u * j];
      tf_exl3_to_hadamard(v, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        float out = (v[j] * 0.08838834764831845f) * tf_exl3_to_scale(sv, n, f.sv_signs);
        if (f.has_bias != 0u) out += float(bias[n]);
        const ulong at = ulong(row) * f.y_stride + n;
        if (f.output_f32 != 0u) reinterpret_cast<device float*>(y)[at] = out;
        else reinterpret_cast<device bfloat*>(y)[at] = bfloat(out);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define TF_OZAKI_FIXUP(NAME, KMAX)                                                                                 \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],                                \
      const device uchar* trellis [[buffer(2)]], const device ushort* sv [[buffer(3)]],                           \
      const device half* bias [[buffer(4)]], device uchar* y [[buffer(5)]],                                       \
      const device int* ex [[buffer(6)]], const device uint* strip_lossy [[buffer(7)]],                           \
      const device int* mul1_w_int [[buffer(8)]], constant TfOzakiFixupArgs& f [[buffer(9)]],                     \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                       \
      uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {                       \
    threadgroup half xr[KMAX];                                                                                    \
    threadgroup float red[4];                                                                                     \
    threadgroup float sums[128];                                                                                  \
    tf_ozaki_fixup_s8_impl(x, su, trellis, sv, bias, y, ex, strip_lossy, mul1_w_int, f,                           \
                           tid, sg, lane, tg, xr, red, sums);                                                     \
  }
TF_OZAKI_FIXUP(tf_ozaki_fixup_s8, 5120u)
TF_OZAKI_FIXUP(tf_ozaki_fixup_s8_k8192, 8192u)
#undef TF_OZAKI_FIXUP

#endif
