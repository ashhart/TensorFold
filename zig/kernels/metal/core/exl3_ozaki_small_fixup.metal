// Zero-extra-barrier 32-thread exact int96/non-finite small-row fixup, rotate_out, and SwiGLU kernels.

// Shared 32-thread exact int96/non-finite 128-column fixup helper (256 B TG; called only on rare flagged rows).
inline void tf_oz_fix_cols_32(const device ushort* x, const device ushort* su,
                              const device uchar* trellis, const device int* w_int,
                              device atomic_uint* cum_fixup, uint k, uint halves, uint su_signs,
                              ulong x_stride, ulong tk, ulong tn, uint row, uint base, uint lane,
                              uint tg_x, threadgroup half* xr, thread float (&out_v)[4]) {
  if (tg_x == 0u && lane == 0u) atomic_fetch_add_explicit(&cum_fixup[0], 1u, memory_order_relaxed);
  const uint h_blocks = k >> 7u;
  bool lane_nf = false;
  for (uint hb = 0u; hb < h_blocks; ++hb) {
    float v[4];
    for (uint q = 0u; q < 4u; ++q) {
      const uint at = (hb << 7u) + lane + 32u * q;
      v[q] = as_type<float>(uint(x[ulong(row) * x_stride + at]) << 16u) * tf_ozaki_scale(su, at, su_signs);
    }
    tf_ozaki_hadamard(v, lane);
    for (uint q = 0u; q < 4u; ++q) if (!isfinite(float(half(v[q] * kTfOzRotate)))) lane_nf = true;
  }
  const bool is_nf = simd_any(lane_nf);
  uint lo[4] = {0u, 0u, 0u, 0u}, mid[4] = {0u, 0u, 0u, 0u};
  int hi[4] = {0, 0, 0, 0};
  float nf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint hb = 0u; hb < h_blocks; ++hb) {
    float v[4];
    for (uint q = 0u; q < 4u; ++q) {
      const uint at = (hb << 7u) + lane + 32u * q;
      v[q] = as_type<float>(uint(x[ulong(row) * x_stride + at]) << 16u) * tf_ozaki_scale(su, at, su_signs);
    }
    tf_ozaki_hadamard(v, lane);
    for (uint q = 0u; q < 4u; ++q) xr[lane + 32u * q] = half(v[q] * kTfOzRotate);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j, nc = col & 15u;
      const device uchar* col_tiles = trellis + ulong(col >> 4u) * tn;
      if (!is_nf) {
        for (uint kr = 0u; kr < 128u; ++kr) {
          const uint kk = (hb << 7u) + kr;
          const ushort st = tf_ozaki_state_at(col_tiles + ulong(kk >> 4u) * tk, halves, kk & 15u, nc);
          tf_ozaki_int96_add(lo[j], mid[j], hi[j], long(ldexp(float(xr[kr]), 24)) * long(w_int[tf_ozaki_mul1_sum(st)]));
        }
      } else {
        for (uint kr = 0u; kr < 128u; ++kr) {
          const uint kk = (hb << 7u) + kr;
          const ushort st = tf_ozaki_state_at(col_tiles + ulong(kk >> 4u) * tk, halves, kk & 15u, nc);
          nf[j] += float(xr[kr]) * float(tf_ozaki_mul1_f16(st));
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint j = 0u; j < 4u; ++j) out_v[j] = is_nf ? nf[j] : tf_ozaki_int96_to_f32_rne(lo[j], mid[j], hi[j]);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ozaki_small_fixup(
    const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],
    const device uchar* trellis [[buffer(2)]], const device int* w_int [[buffer(3)]],
    device float* sums [[buffer(4)]], const device uint* fix_buf [[buffer(5)]],
    device atomic_uint* cum_fixup [[buffer(6)]], constant TfOzSmallFixArgs& f [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const bool skip_sums_fix = (fix_buf[0] != f.epoch);
  if (skip_sums_fix) return;
  threadgroup half xr[128];
  const uint base = tg.x * 128u;
  for (uint row = tg.y; row < f.rows; row += f.row_stride) {
    if (fix_buf[1u + row] != f.epoch) continue;
    float v[4];
    tf_oz_fix_cols_32(x, su, trellis, w_int, cum_fixup, f.k, f.halves, f.su_signs, f.x_stride,
                      f.tile_k_stride, f.tile_n_stride, row, base, lane, tg.x, xr, v);
    for (uint j = 0u; j < 4u; ++j) sums[ulong(row) * f.n + base + lane + 32u * j] = v[j];
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ozaki_small_out_fixup(
    const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],
    const device uchar* trellis [[buffer(2)]], const device int* w_int [[buffer(3)]],
    const device ushort* sv [[buffer(4)]], const device half* bias [[buffer(5)]],
    device uchar* y [[buffer(6)]], const device uint* fix_buf [[buffer(7)]],
    device atomic_uint* cum_fixup [[buffer(8)]], constant TfOzSmallFixArgs& f [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const bool skip_out_fix = (fix_buf[0] != f.epoch);
  if (skip_out_fix) return;
  threadgroup half xr[128];
  const uint base = tg.x * 128u;
  for (uint row = tg.y; row < f.rows; row += f.row_stride) {
    if (fix_buf[1u + row] != f.epoch) continue;
    float v[4];
    tf_oz_fix_cols_32(x, su, trellis, w_int, cum_fixup, f.k, f.halves, f.su_signs, f.x_stride,
                      f.tile_k_stride, f.tile_n_stride, row, base, lane, tg.x, xr, v);
    tf_ozaki_hadamard(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      float out = (v[j] * kTfOzRotate) * tf_ozaki_scale(sv, col, f.sv_signs);
      if (f.has_bias != 0u) out += float(bias[col]);
      const ulong at = ulong(row) * f.y_stride + col;
      if (f.output_f32 != 0u) reinterpret_cast<device float*>(y)[at] = out;
      else reinterpret_cast<device bfloat*>(y)[at] = bfloat(out);
    }
  }
}

// Zero-extra-barrier rotate_out with inline rare-row int96/non-finite fixup.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ozaki_small_rot_out(
    const device float* sums [[buffer(0)]], const device ushort* x [[buffer(1)]],
    const device ushort* su [[buffer(2)]], const device uchar* trellis [[buffer(3)]],
    const device int* w_int [[buffer(4)]], const device ushort* sv [[buffer(5)]],
    const device half* bias [[buffer(6)]], device uchar* y [[buffer(7)]],
    const device uint* fix_buf [[buffer(8)]], device atomic_uint* cum_fixup [[buffer(9)]],
    constant TfOzSmallFixArgs& f [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup half xr[128];
  const uint row = tg.y, base = tg.x * 128u;
  float v[4];
  const bool skip_rot_fix = (fix_buf[0] != f.epoch);
  if (!skip_rot_fix && fix_buf[1u + row] == f.epoch) {
    tf_oz_fix_cols_32(x, su, trellis, w_int, cum_fixup, f.k, f.halves, f.su_signs, f.x_stride,
                      f.tile_k_stride, f.tile_n_stride, row, base, lane, tg.x, xr, v);
  } else {
    for (uint j = 0u; j < 4u; ++j) v[j] = sums[ulong(row) * f.n + base + lane + 32u * j];
  }
  tf_ozaki_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float out = (v[j] * kTfOzRotate) * tf_ozaki_scale(sv, col, f.sv_signs);
    if (f.has_bias != 0u) out += float(bias[col]);
    const ulong at = ulong(row) * f.y_stride + col;
    if (f.output_f32 != 0u) reinterpret_cast<device float*>(y)[at] = out;
    else reinterpret_cast<device bfloat*>(y)[at] = bfloat(out);
  }
}

inline float tf_oz_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }
inline float tf_oz_pow2(int e) { return as_type<float>(uint(e + 127) << 23u); }
inline int tf_oz_log2c(float v) { const uint b = as_type<uint>(v); return int((b >> 23u) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0); }
inline uint tf_oz_e4m3(float a) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20u) & 1u);
  return a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23u) - 120u) << 3u) | ((b >> 20u) & 7u);
}
inline float tf_oz_e4m3v(uint c) { return float(as_type<half>(ushort((c & 0x7Fu) << 7u))) * 256.0f; }
inline bfloat tf_oz_actq(float v) {
  const bool bad = simd_any(!isfinite(v));
  const float amax = simd_max(fabs(v));
  const int e = tf_oz_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
  const float q = tf_oz_e4m3v(tf_oz_e4m3(min(fabs(v) * tf_oz_pow2(-e), 448.0f))) * tf_oz_pow2(e);
  return bfloat(bad ? NAN : (signbit(v) ? -q : q));
}

// Zero-extra-barrier shared SwiGLU + act_quant with inline rare-row int96/non-finite fixup.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ozaki_small_swiglu(
    const device float* gs [[buffer(0)]], const device float* us [[buffer(1)]],
    const device ushort* x [[buffer(2)]], const device ushort* gsu [[buffer(3)]], const device ushort* usu [[buffer(4)]],
    const device uchar* gtr [[buffer(5)]], const device uchar* utr [[buffer(6)]], const device int* w_int [[buffer(7)]],
    const device ushort* gsv [[buffer(8)]], const device ushort* usv [[buffer(9)]],
    const device half* gb [[buffer(10)]], const device half* ub [[buffer(11)]],
    device bfloat* y [[buffer(12)]], device bfloat* yq [[buffer(13)]],
    const device uint* gfix [[buffer(14)]], const device uint* ufix [[buffer(15)]],
    device atomic_uint* cum_fixup [[buffer(16)]], constant TfOzSmallSwigluArgs& a [[buffer(17)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup half xr[128];
  const uint row = tg.y, base = tg.x * 128u;
  float g[4], u[4];
  const bool skip_g_fix = (gfix[0] != a.g_ep);
  if (!skip_g_fix && gfix[1u + row] == a.g_ep) {
    tf_oz_fix_cols_32(x, gsu, gtr, w_int, cum_fixup, a.k, a.g_halves, a.g_su_signs, a.x_stride,
                      a.g_tk, a.g_tn, row, base, lane, tg.x, xr, g);
  } else {
    for (uint j = 0u; j < 4u; ++j) g[j] = gs[ulong(row) * a.n + base + lane + 32u * j];
  }
  const bool skip_u_fix = (ufix[0] != a.u_ep);
  if (!skip_u_fix && ufix[1u + row] == a.u_ep) {
    tf_oz_fix_cols_32(x, usu, utr, w_int, cum_fixup, a.k, a.u_halves, a.u_su_signs, a.x_stride,
                      a.u_tk, a.u_tn, row, base, lane, tg.x, xr, u);
  } else {
    for (uint j = 0u; j < 4u; ++j) u[j] = us[ulong(row) * a.n + base + lane + 32u * j];
  }
  tf_ozaki_hadamard(g, lane);
  tf_ozaki_hadamard(u, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    float go = (g[j] * kTfOzRotate) * tf_ozaki_scale(gsv, n, a.g_sv_signs);
    if (a.g_has_bias != 0u) go += float(gb[n]);
    float uo = (u[j] * kTfOzRotate) * tf_ozaki_scale(usv, n, a.u_sv_signs);
    if (a.u_has_bias != 0u) uo += float(ub[n]);
    const float gc = tf_oz_clip(float(bfloat(go)), -INFINITY, a.limit);
    const float uc = tf_oz_clip(float(bfloat(uo)), -a.limit, a.limit);
    const bfloat v = bfloat(precise::divide(gc, 1.0f + precise::exp(-gc)) * uc);
    const ulong at = ulong(row) * a.y_stride + n;
    y[at] = v;
    yq[at] = tf_oz_actq(float(v));
  }
}
