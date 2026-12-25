// Dynamic S=6/7/8 Ozaki-II dense prefill: exact ulong CRT, fused rotate/encode, and zero-sync int96 fixup.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
using namespace metal;

struct TfOzakiOutArgs {
  uint n, sv_signs, has_bias, output_f32;
  ulong y_stride;
};

struct TfOzakiCrtUlongArgs {
  uint rows, stride_rows, n, count;
  int bx, bw;
};

inline void tf_ozaki_rot_enc_x_s8_v2_impl(const device ushort* x, const device ushort* su,
                                          device int8_t* A, device int* ex, device uchar* need,
                                          const device float* norm_buf, uint norm_slot,
                                          device atomic_uint* lossy,
                                          constant TfExl3ToRotArgs& r, constant TfOzakiEncodeArgs& a,
                                          uint row, uint tid, uint sg, uint lane,
                                          threadgroup half* xr, threadgroup float* red,
                                          threadgroup float* red_lsb, threadgroup float* red_sq,
                                          threadgroup float* red_bad) {
  if (row >= r.rows_padded) return;
  if (row >= r.rows) {
    if (tid == 0u) { ex[row] = 0; need[row] = 6u; }
    return;
  }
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
  float local = 0.0f, local_lsb = 100.0f;
  for (uint base = tid * 4u; base < r.k; base += 512u) {
    for (uint j = 0u; j < 4u; ++j) {
      const half h = xr[base + j];
      const float av = fabs(float(h));
      local = (av != av || av > local) ? av : local;
      if (h != half(0.0f)) local_lsb = min(local_lsb, float(tf_ozaki_half_lsb_exp(h)));
    }
  }
  const bool lane_bad = !isfinite(local);
  local = simd_max(local);
  const bool sg_bad = simd_any(lane_bad);
  if (sg_bad) local = NAN;
  local_lsb = simd_min(local_lsb);
  if (lane == 0u) { red[sg] = local; red_lsb[sg] = local_lsb; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool bad = !isfinite(red[0]) || !isfinite(red[1]) || !isfinite(red[2]) || !isfinite(red[3]);
  const float amax = bad ? NAN : max(max(red[0], red[1]), max(red[2], red[3]));
  if (!isfinite(amax)) {
    if (tid == 0u) {
      ex[row] = 0x7fffffff;
      need[row] = 6u;
      atomic_store_explicit(&lossy[0], a.epoch, memory_order_relaxed);
      atomic_fetch_add_explicit(&lossy[1], 1u, memory_order_relaxed);
    }
    return;
  }
  const int e = tf_ozaki_ceil_log2_pos(amax);
  const int min_lsb = int(min(min(red_lsb[0], red_lsb[1]), min(red_lsb[2], red_lsb[3])));
  const int raw_min_exact = (min_lsb >= 100) ? 0 : e - min_lsb;
  const int bx = min(max(raw_min_exact, 0), 30);
  const bool exact = raw_min_exact <= 30;
  const float sv = exp2(float(bx - e));
  float sq = 0.0f;
  bool lane_lossy = false;
  for (uint base = tid * 4u; base < r.k; base += 512u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float s = float(xr[base + j]) * sv;
      const bool lossy_coord = (trunc(s) != s) || (raw_min_exact > 30);
      lane_lossy = lane_lossy || lossy_coord;
      const int X = int(round(s));
      sq += float(X) * float(X);
    }
  }
  const bool any_lossy = simd_any(lane_lossy);
  sq = simd_sum(sq);
  if (lane == 0u) {
    red_sq[sg] = sq;
    red_bad[sg] = any_lossy ? 1.0f : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sum_sq = red_sq[0] + red_sq[1] + red_sq[2] + red_sq[3];
  const bool row_lossy = red_bad[0] != 0.0f || red_bad[1] != 0.0f || red_bad[2] != 0.0f || red_bad[3] != 0.0f;
  float lim6 = a.limit6, lim7 = a.limit7;
  if (norm_slot != 0xffffffffu) {
    const float wb = norm_buf[norm_slot];
    if (wb > 0.0f) {
      const float t6 = (123383870163840.0f - 1.0f) / wb;
      const float t7 = (29488744969157760.0f - 1.0f) / wb;
      lim6 = (t6 * t6) * 0.99f;
      lim7 = (t7 * t7) * 0.99f;
    }
  }
  uint n = 8u;
  if (exact) {
    if (sum_sq <= lim6) n = 6u;
    else if (sum_sq <= lim7) n = 7u;
  }
  if (tid == 0u) {
    if (row_lossy) {
      need[row] = 6u;
      ex[row] = 0x7fffffff;
      atomic_store_explicit(&lossy[0], a.epoch, memory_order_relaxed);
      atomic_fetch_add_explicit(&lossy[1], 1u, memory_order_relaxed);
    } else {
      need[row] = uchar(n);
      ex[row] = e - (bx - 30);
    }
  }
  if (row_lossy) return;
  const ulong plane = ulong(a.rows) * ulong(a.k), row_base = ulong(row) * ulong(a.k);
  for (uint base = tid * 4u; base < r.k; base += 512u) {
    int X[4];
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) X[j] = int(round(float(xr[base + j]) * sv));
    for (uint s = 0u; s < n; ++s) {
      const int m = TF_OZAKI_MODS[s];
      const float invm = TF_OZAKI_INVM[s];
      const ulong at = ulong(s) * plane + row_base + base;
      char q0, q1, q2, q3;
      if (s == 0u) {
        q0 = char(int8_t(X[0])); q1 = char(int8_t(X[1])); q2 = char(int8_t(X[2])); q3 = char(int8_t(X[3]));
      } else {
        q0 = char(int8_t(tf_ozaki_centered(X[0], m, invm)));
        q1 = char(int8_t(tf_ozaki_centered(X[1], m, invm)));
        q2 = char(int8_t(tf_ozaki_centered(X[2], m, invm)));
        q3 = char(int8_t(tf_ozaki_centered(X[3], m, invm)));
      }
      *reinterpret_cast<device char4*>(A + at) = char4(q0, q1, q2, q3);
    }
  }
}

#define TF_OZAKI_ROT_ENC_V2_ON(NAME, KMAX)                                                                         \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],                                 \
      device int8_t* A [[buffer(2)]], device int* ex [[buffer(3)]],                                                \
      device uchar* need [[buffer(6)]], const device float* norm_buf [[buffer(7)]],                                \
      constant uint& norm_slot [[buffer(8)]], device atomic_uint* lossy [[buffer(9)]],                             \
      constant TfExl3ToRotArgs& r [[buffer(4)]], constant TfOzakiEncodeArgs& a [[buffer(5)]],                      \
      uint2 tg [[threadgroup_position_in_grid]],                                                                   \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]]) {                                                                   \
    threadgroup half xr[KMAX];                                                                                     \
    threadgroup float red[4];                                                                                      \
    threadgroup float red_lsb[4];                                                                                  \
    threadgroup float red_sq[4];                                                                                   \
    threadgroup float red_bad[4];                                                                                  \
    tf_ozaki_rot_enc_x_s8_v2_impl(x, su, A, ex, need, norm_buf, norm_slot, lossy, r, a, tg.x, tid, sg, lane,       \
                                  xr, red, red_lsb, red_sq, red_bad);                                              \
  }
TF_OZAKI_ROT_ENC_V2_ON(tf_ozaki_rot_enc_x_s8_v2, 5120u)
TF_OZAKI_ROT_ENC_V2_ON(tf_ozaki_rot_enc_x_s8_v2_k8192, 8192u)
#undef TF_OZAKI_ROT_ENC_V2_ON

#define TF_OZAKI_ROT_ENC_V2_B(NAME, KMAX)                                                                          \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],                                 \
      device int8_t* A [[buffer(2)]], device int* ex [[buffer(3)]],                                                \
      device uchar* need [[buffer(6)]], const device float* norm_buf [[buffer(7)]],                                \
      constant uint& norm_slot [[buffer(8)]], device atomic_uint* lossy [[buffer(10)]],                            \
      constant TfExl3ToRotArgs& r [[buffer(4)]], constant TfOzakiEncodeArgs& a [[buffer(5)]],                      \
      constant TfOzakiBatchArgs& b [[buffer(9)]], uint3 tg [[threadgroup_position_in_grid]],                       \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]]) {                                                                   \
    (void)x; (void)su; (void)norm_slot;                                                                            \
    threadgroup half xr[KMAX];                                                                                     \
    threadgroup float red[4];                                                                                      \
    threadgroup float red_lsb[4];                                                                                  \
    threadgroup float red_sq[4];                                                                                   \
    threadgroup float red_bad[4];                                                                                  \
    const uint g = tg.z;                                                                                           \
    if (g >= b.groups) return;                                                                                     \
    const device ushort* xg = reinterpret_cast<const device ushort*>(b.x_addr[g]);                                 \
    const device ushort* sug = reinterpret_cast<const device ushort*>(b.suh[g]);                                   \
    device int8_t* Ag = A + ulong(g) * b.a_stride;                                                                 \
    device int* exg = ex + ulong(g) * ulong(r.rows_padded);                                                        \
    device uchar* needg = need + ulong(g) * ulong(r.rows_padded);                                                  \
    tf_ozaki_rot_enc_x_s8_v2_impl(xg, sug, Ag, exg, needg, norm_buf, b.norm_slot[g], lossy, r, a, tg.x, tid,       \
                                  sg, lane, xr, red, red_lsb, red_sq, red_bad);                                    \
  }
TF_OZAKI_ROT_ENC_V2_B(tf_ozaki_rot_enc_x_s8_v2_b, 5120u)
TF_OZAKI_ROT_ENC_V2_B(tf_ozaki_rot_enc_x_s8_v2_k8192_b, 8192u)
#undef TF_OZAKI_ROT_ENC_V2_B

template <uint S>
inline float tf_ozaki_crt_ulong_value(const device uchar* C, const device int* ex, const device ulong* lut6,
                                      uint row, uint col, constant TfOzakiCrtUlongArgs& a) {
  const ulong total = ulong(a.stride_rows) * ulong(a.n);
  const ulong pos = ulong(row) * ulong(a.n) + ulong(col);
  if constexpr (S == 6u) {
    ulong acc = 0ul;
#pragma clang loop unroll(full)
    for (uint s = 0u; s < 6u; ++s) acc += lut6[s * 256u + uint(C[ulong(s) * total + pos])];
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 5u; ++i) { if (acc >= TF_OZAKI_M6) acc -= TF_OZAKI_M6; }
    const long signed_c = (acc >= TF_OZAKI_MHALF6) ? -long(TF_OZAKI_M6 - acc) : long(acc);
    return ldexp(float(signed_c), ex[row] - 47);
  } else if constexpr (S == 7u) {
    ulong acc = 0ul;
#pragma clang loop unroll(full)
    for (uint s = 0u; s < 7u; ++s) {
      const uint r = uint(C[ulong(s) * total + pos]);
      const uint m = uint(TF_OZAKI_MODS[s]);
      const uint u = (r * TF_OZAKI_INVS7[s]) % m;
      const ulong term = ulong(u) * TF_OZAKI_MI7[s];
      const ulong rem = TF_OZAKI_M7 - term;
      if (acc >= rem) acc -= rem;
      else acc += term;
    }
    const long signed_c = (acc >= TF_OZAKI_MHALF7) ? -long(TF_OZAKI_M7 - acc) : long(acc);
    return ldexp(float(signed_c), ex[row] - 47);
  } else {
    ulong acc = 0ul;
#pragma clang loop unroll(full)
    for (uint s = 0u; s < 8u; ++s) {
      const uint r = uint(C[ulong(s) * total + pos]);
      const uint m = uint(TF_OZAKI_MODS[s]);
      const uint u = (r * TF_OZAKI_INVS[s]) % m;
      const ulong term = ulong(u) * TF_OZAKI_MI[s];
      const ulong rem = TF_OZAKI_M - term;
      if (acc >= rem) acc -= rem;
      else acc += term;
    }
    const long signed_c = (acc >= TF_OZAKI_MHALF) ? -long(TF_OZAKI_M - acc) : long(acc);
    return ldexp(float(signed_c), ex[row] - 47);
  }
}

template <uint RPT>
inline void tf_ozaki_crt_ulong_rotate_out_impl(const device uchar* C, const device int* ex,
                                               const device ushort* sv, const device half* bias,
                                               device uchar* y, constant TfOzakiCrtUlongArgs& a,
                                               constant TfOzakiOutArgs& o, const device uchar* need,
                                               const device ulong* lut6, uint lane, uint sg, uint2 tg) {
  const uint row = tg.y * RPT + sg;
  if (row >= a.rows || ex[row] == 0x7fffffff) return;
  const uint base = tg.x * 128u;
  const uint nsel = uint(need[row]);
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    if (col >= a.n) { v[j] = 0.0f; continue; }
    if (nsel == 6u) v[j] = tf_ozaki_crt_ulong_value<6u>(C, ex, lut6, row, col, a);
    else if (nsel == 7u) v[j] = tf_ozaki_crt_ulong_value<7u>(C, ex, lut6, row, col, a);
    else v[j] = tf_ozaki_crt_ulong_value<8u>(C, ex, lut6, row, col, a);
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

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ozaki_crt_ulong_rotate_out_s8(
    const device uchar* C [[buffer(0)]], const device int* ex [[buffer(1)]],
    const device ushort* sv [[buffer(2)]], const device half* bias [[buffer(3)]],
    device uchar* y [[buffer(4)]], constant TfOzakiCrtUlongArgs& a [[buffer(5)]],
    constant TfOzakiOutArgs& o [[buffer(6)]], const device uchar* need [[buffer(7)]],
    const device ulong* lut6 [[buffer(8)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  tf_ozaki_crt_ulong_rotate_out_impl<1u>(C, ex, sv, bias, y, a, o, need, lut6, lane, sg, tg);
}

inline void tf_exl3_to_hadamard_col4(thread float (&v)[4], uint lane) {
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[2] = e - g; v[1] = f + h; v[3] = f - h;
  for (uint d0 = 1u; d0 < 32u; d0 *= 2u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d0));
      v[j] = (lane & d0) ? peer - v[j] : v[j] + peer;
    }
  }
}

inline float tf_ozaki_crt_lut6_one(const device ulong* lut, uchar r0, uchar r1, uchar r2,
                                   uchar r3, uchar r4, uchar r5, int exv) {
  ulong acc = lut[r0] + lut[256u + r1] + lut[512u + r2] + lut[768u + r3] +
              lut[1024u + r4] + lut[1280u + r5];
#pragma clang loop unroll(full)
  for (uint i = 0u; i < 5u; ++i) { if (acc >= TF_OZAKI_M6) acc -= TF_OZAKI_M6; }
  const long signed_c = (acc >= TF_OZAKI_MHALF6) ? -long(TF_OZAKI_M6 - acc) : long(acc);
  return ldexp(float(signed_c), exv - 47);
}

inline void tf_ozaki_crt_ulong_vec_impl(
    const device uchar* C, const device int* ex, const device ushort* sv, const device half* bias,
    device uchar* y, constant TfOzakiCrtUlongArgs& a, constant TfOzakiOutArgs& o,
    const device uchar* need, const device ulong* lut6, uint lane, uint row, uint base) {
  const uint n0 = base + lane * 4u;
  if (row >= a.rows || ex[row] == 0x7fffffff) return;
  const uint nsel = uint(need[row]);
  const ulong total = ulong(a.stride_rows) * ulong(a.n);
  const ulong row_off = ulong(row) * ulong(a.n);
  float v[4];
  if (nsel == 6u) {
    const device uchar* p0 = C + row_off + n0;
    const uchar4 r0 = *reinterpret_cast<const device uchar4*>(p0);
    const uchar4 r1 = *reinterpret_cast<const device uchar4*>(p0 + total);
    const uchar4 r2 = *reinterpret_cast<const device uchar4*>(p0 + 2ul * total);
    const uchar4 r3 = *reinterpret_cast<const device uchar4*>(p0 + 3ul * total);
    const uchar4 r4 = *reinterpret_cast<const device uchar4*>(p0 + 4ul * total);
    const uchar4 r5 = *reinterpret_cast<const device uchar4*>(p0 + 5ul * total);
    const int exv = ex[row];
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j)
      v[j] = tf_ozaki_crt_lut6_one(lut6, r0[j], r1[j], r2[j], r3[j], r4[j], r5[j], exv);
  } else {
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = n0 + j;
      if (nsel == 7u) v[j] = tf_ozaki_crt_ulong_value<7u>(C, ex, lut6, row, col, a);
      else v[j] = tf_ozaki_crt_ulong_value<8u>(C, ex, lut6, row, col, a);
    }
  }
  tf_exl3_to_hadamard_col4(v, lane);
  float out[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = n0 + j;
    float t = (v[j] * 0.08838834764831845f) * tf_exl3_to_scale(sv, col, o.sv_signs);
    if (o.has_bias != 0u) t += float(bias[col]);
    out[j] = t;
  }
  const ulong at = ulong(row) * o.y_stride + n0;
  if (o.output_f32 != 0u) {
    *reinterpret_cast<device float4*>(y + at * 4ul) = float4(out[0], out[1], out[2], out[3]);
  } else {
    *reinterpret_cast<device bfloat4*>(y + at * 2ul) = bfloat4(bfloat(out[0]), bfloat(out[1]), bfloat(out[2]), bfloat(out[3]));
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ozaki_crt_ulong_vec_s8(
    const device uchar* C [[buffer(0)]], const device int* ex [[buffer(1)]],
    const device ushort* sv [[buffer(2)]], const device half* bias [[buffer(3)]],
    device uchar* y [[buffer(4)]], constant TfOzakiCrtUlongArgs& a [[buffer(5)]],
    constant TfOzakiOutArgs& o [[buffer(6)]], const device uchar* need [[buffer(7)]],
    const device ulong* lut6 [[buffer(8)]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  tf_ozaki_crt_ulong_vec_impl(C, ex, sv, bias, y, a, o, need, lut6, lane, tg.y, tg.x * 128u);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ozaki_crt_ulong_vec_s8_b(
    const device uchar* C [[buffer(0)]], const device int* ex [[buffer(1)]],
    const device ushort* sv [[buffer(2)]], const device half* bias [[buffer(3)]],
    device uchar* y [[buffer(4)]], constant TfOzakiCrtUlongArgs& a [[buffer(5)]],
    constant TfOzakiOutArgs& o [[buffer(6)]], const device uchar* need [[buffer(7)]],
    const device ulong* lut6 [[buffer(8)]], constant TfOzakiBatchArgs& b [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  (void)sv; (void)y;
  const uint g = tg.z;
  if (g >= b.groups) return;
  const device uchar* Cg = C + ulong(g) * b.c_stride;
  const device int* exg = ex + ulong(g) * ulong(a.stride_rows);
  const device uchar* needg = need + ulong(g) * ulong(a.stride_rows);
  const device ushort* svg = reinterpret_cast<const device ushort*>(b.svh[g]);
  device uchar* yg = reinterpret_cast<device uchar*>(b.y_addr[g]);
  tf_ozaki_crt_ulong_vec_impl(Cg, exg, svg, bias, yg, a, o, needg, lut6, lane, tg.y, tg.x * 128u);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ozaki_crt_ulong_rotate_out_s8_b(
    const device uchar* C [[buffer(0)]], const device int* ex [[buffer(1)]],
    const device ushort* sv [[buffer(2)]], const device half* bias [[buffer(3)]],
    device uchar* y [[buffer(4)]], constant TfOzakiCrtUlongArgs& a [[buffer(5)]],
    constant TfOzakiOutArgs& o [[buffer(6)]], const device uchar* need [[buffer(7)]],
    const device ulong* lut6 [[buffer(8)]], constant TfOzakiBatchArgs& b [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  (void)sv; (void)y;
  const uint g = tg.z;
  if (g >= b.groups) return;
  const device uchar* Cg = C + ulong(g) * b.c_stride;
  const device int* exg = ex + ulong(g) * ulong(a.stride_rows);
  const device uchar* needg = need + ulong(g) * ulong(a.stride_rows);
  const device ushort* svg = reinterpret_cast<const device ushort*>(b.svh[g]);
  device uchar* yg = reinterpret_cast<device uchar*>(b.y_addr[g]);
  tf_ozaki_crt_ulong_rotate_out_impl<1u>(Cg, exg, svg, bias, yg, a, o, needg, lut6, lane, 0u, uint2(tg.x, tg.y));
}

// Per-row zero-sync GPU fixup: exact signed int96 (finite) or ascending-k FP32 dot (non-finite).
inline void tf_ozaki_fixup_s8_impl(const device ushort* x, const device ushort* su,
                                   const device uchar* trellis, const device ushort* sv,
                                   const device half* bias, device uchar* y,
                                   const device int* ex, const device uint* lossy,
                                   const device int* mul1_w_int, constant TfOzakiFixupArgs& f,
                                   uint tid, uint sg, uint lane, uint2 tg,
                                   threadgroup half* xr, threadgroup float* red,
                                   threadgroup float* sums) {
  if (lossy[0] != f.epoch) return;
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
        acc = fma(float(xr[kk]), float(tf_ozaki_mul1_f16(st)), acc);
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
        if (n >= f.n) continue;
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

#define TF_OZAKI_FIXUP_ON(NAME, KMAX)                                                                              \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],                                 \
      const device uchar* trellis [[buffer(2)]], const device ushort* sv [[buffer(3)]],                            \
      const device half* bias [[buffer(4)]], device uchar* y [[buffer(5)]],                                        \
      const device int* ex [[buffer(6)]], const device uint* lossy [[buffer(7)]],                                  \
      const device int* mul1_w_int [[buffer(8)]], constant TfOzakiFixupArgs& f [[buffer(9)]],                      \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {                        \
    threadgroup half xr[KMAX];                                                                                     \
    threadgroup float red[4];                                                                                      \
    threadgroup float sums[128];                                                                                   \
    tf_ozaki_fixup_s8_impl(x, su, trellis, sv, bias, y, ex, lossy, mul1_w_int, f, tid, sg, lane, tg, xr, red,      \
                           sums);                                                                                  \
  }
TF_OZAKI_FIXUP_ON(tf_ozaki_fixup_s8, 5120u)
TF_OZAKI_FIXUP_ON(tf_ozaki_fixup_s8_k8192, 8192u)
#undef TF_OZAKI_FIXUP_ON

#define TF_OZAKI_FIXUP_B(NAME, KMAX)                                                                               \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],                                 \
      const device uchar* trellis [[buffer(2)]], const device ushort* sv [[buffer(3)]],                            \
      const device half* bias [[buffer(4)]], device uchar* y [[buffer(5)]],                                        \
      const device int* ex [[buffer(6)]], const device uint* lossy [[buffer(7)]],                                  \
      const device int* mul1_w_int [[buffer(8)]], constant TfOzakiFixupArgs& f [[buffer(9)]],                      \
      constant TfOzakiBatchArgs& b [[buffer(10)]], uint tid [[thread_index_in_threadgroup]],                       \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                         \
      uint3 tg [[threadgroup_position_in_grid]]) {                                                                 \
    (void)x; (void)su; (void)trellis; (void)sv; (void)y;                                                           \
    if (lossy[0] != f.epoch) return;                                                                               \
    const uint g = tg.z;                                                                                           \
    if (g >= b.groups) return;                                                                                     \
    threadgroup half xr[KMAX];                                                                                     \
    threadgroup float red[4];                                                                                      \
    threadgroup float sums[128];                                                                                   \
    const device ushort* xg = reinterpret_cast<const device ushort*>(b.x_addr[g]);                                 \
    const device ushort* sug = reinterpret_cast<const device ushort*>(b.suh[g]);                                   \
    const device uchar* trg = reinterpret_cast<const device uchar*>(b.trellis[g]);                                 \
    const device ushort* svg = reinterpret_cast<const device ushort*>(b.svh[g]);                                   \
    device uchar* yg = reinterpret_cast<device uchar*>(b.y_addr[g]);                                               \
    const device int* exg = ex + ulong(g) * ulong(f.stride_rows);                                                  \
    tf_ozaki_fixup_s8_impl(xg, sug, trg, svg, bias, yg, exg, lossy, mul1_w_int, f, tid, sg, lane,                  \
                           uint2(tg.x, tg.y), xr, red, sums);                                                      \
  }
TF_OZAKI_FIXUP_B(tf_ozaki_fixup_s8_b, 5120u)
TF_OZAKI_FIXUP_B(tf_ozaki_fixup_s8_k8192_b, 8192u)
#undef TF_OZAKI_FIXUP_B

#endif
