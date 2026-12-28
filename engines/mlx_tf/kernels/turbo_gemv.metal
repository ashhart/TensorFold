// Metal 4 TGSM-xsum Q4G64/Q6G64 GEMV and branchless MXFP4 GEMV (concatenated after affine_any.metal).

// TGSM-shared per-group xsum helper for K <= 8192 (128 groups of 64), with fallback for larger K.
template <uint RB>
inline void turbo_q4_g64_gemv(const device bfloat* X,
                            const device uint* W,
                            const device uchar* scales,
                            const device uchar* biases,
                            device bfloat* Y,
                            constant AffineParams& p,
                            threadgroup float* t_xsum,
                            uint grp,
                            ushort sg,
                            ushort lane) {
  const uint row_n = grp * 4u + uint(sg);
  const uint groups = p.K >> 6; // K / 64
  const uint words_per_row = groups * 8u; // 8 uint32 words per 64-elem 4-bit group
  const bool valid_row = (row_n < p.N);

  const device bfloat* xp[RB];
  UNROLL for (uint r = 0; r < RB; ++r) {
    const uint rr = min(r, p.rows - 1u);
    xp[r] = X + (size_t)rr * p.ldx;
  }

  // Compute group xsums into TGSM once per TG when groups <= 128 (K <= 8192).
  const bool use_tgsm = (groups <= 128u);
  if (use_tgsm) {
    const uint tid = uint(sg) * 32u + uint(lane);
    if (tid < groups) {
      const uint k0 = tid << 6;
      UNROLL for (uint r = 0; r < RB; ++r) {
        const device vec<bfloat, 4>* xr = (const device vec<bfloat, 4>*)(xp[r] + k0);
        float s = 0.0f;
        UNROLL for (uint q = 0; q < 16u; ++q) {
          const float4 xf = float4(xr[q]);
          s += (xf.x + xf.y) + (xf.z + xf.w);
        }
        t_xsum[r * 128u + tid] = s;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!valid_row) return;

  const device uint* w_row = W + (size_t)row_n * words_per_row;
  const size_t sb_base = (size_t)row_n * groups;

  float acc[RB];
  UNROLL for (uint r = 0; r < RB; ++r) acc[r] = 0.0f;

  // 32 lanes process 4 groups per wave (8 lanes/group x 8 elements/lane = 64 elements/group!).
  const uint g_sub = uint(lane) >> 3;   // 0..3
  const uint l8 = uint(lane) & 7u;      // 0..7 (each lane handles 1 uint32 word = 8 nibbles)
  for (uint g0 = 0; g0 < groups; g0 += 4u) {
    const uint g = g0 + g_sub;
    if (g < groups) {
      const uint w = w_row[g * 8u + l8];
      const uint k_off = (g << 6) + (l8 << 3);
      const float sc = load_sb(scales, sb_base + g, p.sb_dtype);
      const float bi = load_sb(biases, sb_base + g, p.sb_dtype);
      const float w0 = float((w      ) & 15u);
      const float w1 = float((w >>  4) & 15u);
      const float w2 = float((w >>  8) & 15u);
      const float w3 = float((w >> 12) & 15u);
      const float w4 = float((w >> 16) & 15u);
      const float w5 = float((w >> 20) & 15u);
      const float w6 = float((w >> 24) & 15u);
      const float w7 = float((w >> 28) & 15u);
      UNROLL for (uint r = 0; r < RB; ++r) {
        const float4 xa = float4(*(const device vec<bfloat, 4>*)(xp[r] + k_off));
        const float4 xb = float4(*(const device vec<bfloat, 4>*)(xp[r] + k_off + 4u));
        float dot8 = fma(w0, xa.x, fma(w1, xa.y, fma(w2, xa.z, w3 * xa.w)));
        dot8 = fma(w4, xb.x, fma(w5, xb.y, fma(w6, xb.z, fma(w7, xb.w, dot8))));
        if (use_tgsm) {
          const float bterm = (l8 == 0u) ? (bi * t_xsum[r * 128u + g]) : 0.0f;
          acc[r] = fma(sc, dot8, acc[r] + bterm);
        } else {
          const float xs8 = (xa.x + xa.y) + (xa.z + xa.w) + (xb.x + xb.y) + (xb.z + xb.w);
          acc[r] = fma(sc, dot8, fma(bi, xs8, acc[r]));
        }
      }
    }
  }

  UNROLL for (uint r = 0; r < RB; ++r) {
    const float tot = simd_sum(acc[r]);
    if (lane == 0u && r < p.rows) {
      device bfloat* yp = Y + (size_t)r * p.ldo + row_n;
      *yp = bfloat(p.add_res != 0u ? (float(*yp) + tot) : tot);
    }
  }
}

// q . x over 16 six-bit weights packed little-endian in three words; the caller applies scale and bias.
inline float af_dot16_u6(uint w0, uint w1, uint w2, float4 x0, float4 x1, float4 x2, float4 x3) {
  const uint4 a = uint4(w0, w0 >> 6, w0 >> 12, w0 >> 18);
  const uint4 b = uint4(w0 >> 24, (w0 >> 30) | (w1 << 2), w1 >> 4, w1 >> 10);
  const uint4 c = uint4(w1 >> 16, w1 >> 22, (w1 >> 28) | (w2 << 4), w2 >> 2);
  const uint4 d = uint4(w2 >> 8, w2 >> 14, w2 >> 20, w2 >> 26);
  const float4 q0 = float4(a & 63u), q1 = float4(b & 63u), q2 = float4(c & 63u), q3 = float4(d & 63u);
  return (dot(q0, x0) + dot(q1, x1)) + (dot(q2, x2) + dot(q3, x3));
}

template <uint RB>
inline void turbo_q6_g64_gemv(const device bfloat* X,
                            const device uint* W,
                            const device uchar* scales,
                            const device uchar* biases,
                            device bfloat* Y,
                            constant AffineParams& p,
                            threadgroup float* t_xsum,
                            uint grp,
                            ushort sg,
                            ushort lane) {
  const uint row_n = grp * 4u + uint(sg);
  const uint groups = p.K >> 6; // K / 64
  const uint words_per_row = groups * 12u; // 12 uint32 words per 64-elem 6-bit group
  const bool valid_row = (row_n < p.N);

  const device bfloat* xp[RB];
  UNROLL for (uint r = 0; r < RB; ++r) {
    const uint rr = min(r, p.rows - 1u);
    xp[r] = X + (size_t)rr * p.ldx;
  }

  const bool use_tgsm = (groups <= 128u);
  if (use_tgsm) {
    const uint tid = uint(sg) * 32u + uint(lane);
    if (tid < groups) {
      const uint k0 = tid << 6;
      UNROLL for (uint r = 0; r < RB; ++r) {
        const device vec<bfloat, 4>* xr = (const device vec<bfloat, 4>*)(xp[r] + k0);
        float s = 0.0f;
        UNROLL for (uint q = 0; q < 16u; ++q) {
          const float4 xf = float4(xr[q]);
          s += (xf.x + xf.y) + (xf.z + xf.w);
        }
        t_xsum[r * 128u + tid] = s;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!valid_row) return;

  const device uint* w_row = W + (size_t)row_n * words_per_row;
  const size_t sb_base = (size_t)row_n * groups;

  float acc[RB];
  UNROLL for (uint r = 0; r < RB; ++r) acc[r] = 0.0f;

  // 32 lanes process 8 groups per wave (4 lanes/group x 16 elements/lane = 64 elements/group!).
  const uint g_sub = uint(lane) >> 2;   // 0..7
  const uint l4 = uint(lane) & 3u;      // 0..3 (each lane handles 3 uint32 words = 16 6-bit weights)
  for (uint g0 = 0; g0 < groups; g0 += 8u) {
    const uint g = g0 + g_sub;
    if (g < groups) {
      const device uint* wp = w_row + g * 12u + l4 * 3u;
      const uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
      const uint k_off = (g << 6) + (l4 << 4);
      const float sc = load_sb(scales, sb_base + g, p.sb_dtype);
      const float bi = load_sb(biases, sb_base + g, p.sb_dtype);
      UNROLL for (uint r = 0; r < RB; ++r) {
        const device vec<bfloat, 4>* xr = (const device vec<bfloat, 4>*)(xp[r] + k_off);
        const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
        const float dot16 = af_dot16_u6(w0, w1, w2, x0, x1, x2, x3);
        if (use_tgsm) {
          const float bterm = (l4 == 0u) ? (bi * t_xsum[r * 128u + g]) : 0.0f;
          acc[r] = fma(sc, dot16, acc[r] + bterm);
        } else {
          const float xs16 = ((x0.x+x0.y)+(x0.z+x0.w)) + ((x1.x+x1.y)+(x1.z+x1.w))
                           + ((x2.x+x2.y)+(x2.z+x2.w)) + ((x3.x+x3.y)+(x3.z+x3.w));
          acc[r] = fma(sc, dot16, fma(bi, xs16, acc[r]));
        }
      }
    }
  }

  UNROLL for (uint r = 0; r < RB; ++r) {
    const float tot = simd_sum(acc[r]);
    if (lane == 0u && r < p.rows) {
      device bfloat* yp = Y + (size_t)r * p.ldo + row_n;
      *yp = bfloat(p.add_res != 0u ? (float(*yp) + tot) : tot);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qmv_turbo_u4_g64_r1(
    const device bfloat* X [[buffer(0)]], const device uint* W [[buffer(1)]],
    const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant AffineParams& p [[buffer(5)]],
    uint grp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float t_xsum[1 * 128u];
  turbo_q4_g64_gemv<1>(X, W, scales, biases, Y, p, t_xsum, grp, sg, lane);
}
[[kernel, max_total_threads_per_threadgroup(128)]] void qmv_turbo_u4_g64_r2(
    const device bfloat* X [[buffer(0)]], const device uint* W [[buffer(1)]],
    const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant AffineParams& p [[buffer(5)]],
    uint grp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float t_xsum[2 * 128u];
  turbo_q4_g64_gemv<2>(X, W, scales, biases, Y, p, t_xsum, grp, sg, lane);
}
[[kernel, max_total_threads_per_threadgroup(128)]] void qmv_turbo_u4_g64_r4(
    const device bfloat* X [[buffer(0)]], const device uint* W [[buffer(1)]],
    const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant AffineParams& p [[buffer(5)]],
    uint grp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float t_xsum[4 * 128u];
  turbo_q4_g64_gemv<4>(X, W, scales, biases, Y, p, t_xsum, grp, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qmv_turbo_u6_g64_r1(
    const device bfloat* X [[buffer(0)]], const device uint* W [[buffer(1)]],
    const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant AffineParams& p [[buffer(5)]],
    uint grp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float t_xsum[1 * 128u];
  turbo_q6_g64_gemv<1>(X, W, scales, biases, Y, p, t_xsum, grp, sg, lane);
}
[[kernel, max_total_threads_per_threadgroup(128)]] void qmv_turbo_u6_g64_r2(
    const device bfloat* X [[buffer(0)]], const device uint* W [[buffer(1)]],
    const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant AffineParams& p [[buffer(5)]],
    uint grp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float t_xsum[2 * 128u];
  turbo_q6_g64_gemv<2>(X, W, scales, biases, Y, p, t_xsum, grp, sg, lane);
}
[[kernel, max_total_threads_per_threadgroup(128)]] void qmv_turbo_u6_g64_r4(
    const device bfloat* X [[buffer(0)]], const device uint* W [[buffer(1)]],
    const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant AffineParams& p [[buffer(5)]],
    uint grp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float t_xsum[4 * 128u];
  turbo_q6_g64_gemv<4>(X, W, scales, biases, Y, p, t_xsum, grp, sg, lane);
}

// OCP MXFP4 (E2M1 + UE8M0 group-32) GEMV with 16B uint4 fast path and 2B-aligned packed_ushort4 fallback.
constant float turbo_fp4_lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float turbo_e8m0(uchar e) {
  return (e == 255u) ? 0.0f : as_type<float>(uint(e) << 23);
}

inline float turbo_fp4_dot4_us(ushort u, float4 x, float acc) {
  acc = fma(turbo_fp4_lut[ u        & 15u], x.x, acc);
  acc = fma(turbo_fp4_lut[(u >>  4) & 15u], x.y, acc);
  acc = fma(turbo_fp4_lut[(u >>  8) & 15u], x.z, acc);
  acc = fma(turbo_fp4_lut[(u >> 12) & 15u], x.w, acc);
  return acc;
}

inline float turbo_fp4_dot32_us(const device uchar* wp16, const device vec<bfloat, 4>* xq) {
  const packed_ushort4 u0 = *(const device packed_ushort4*)wp16;
  const packed_ushort4 u1 = *(const device packed_ushort4*)(wp16 + 8u);
  float acc = 0.0f;
  acc = turbo_fp4_dot4_us(u0[0], float4(xq[0]), acc);
  acc = turbo_fp4_dot4_us(u0[1], float4(xq[1]), acc);
  acc = turbo_fp4_dot4_us(u0[2], float4(xq[2]), acc);
  acc = turbo_fp4_dot4_us(u0[3], float4(xq[3]), acc);
  acc = turbo_fp4_dot4_us(u1[0], float4(xq[4]), acc);
  acc = turbo_fp4_dot4_us(u1[1], float4(xq[5]), acc);
  acc = turbo_fp4_dot4_us(u1[2], float4(xq[6]), acc);
  acc = turbo_fp4_dot4_us(u1[3], float4(xq[7]), acc);
  return acc;
}

inline float turbo_fp4_dot32_u16(const device uchar* wp16, const device vec<bfloat, 4>* xq) {
  const uint4 w = *(const device uint4*)wp16;
  float acc = 0.0f;
  acc = turbo_fp4_dot4_us(ushort(w[0]      ), float4(xq[0]), acc);
  acc = turbo_fp4_dot4_us(ushort(w[0] >> 16), float4(xq[1]), acc);
  acc = turbo_fp4_dot4_us(ushort(w[1]      ), float4(xq[2]), acc);
  acc = turbo_fp4_dot4_us(ushort(w[1] >> 16), float4(xq[3]), acc);
  acc = turbo_fp4_dot4_us(ushort(w[2]      ), float4(xq[4]), acc);
  acc = turbo_fp4_dot4_us(ushort(w[2] >> 16), float4(xq[5]), acc);
  acc = turbo_fp4_dot4_us(ushort(w[3]      ), float4(xq[6]), acc);
  acc = turbo_fp4_dot4_us(ushort(w[3] >> 16), float4(xq[7]), acc);
  return acc;
}

struct TurboMxfp4Params {
  uint rows;
  uint N;
  uint K;
  uint ldx;
  uint ldo;
  uint add_res;
};

// 128 threads (4 SGs), 1 row per SG (4 rows/TG), hoisted 16B uint4 fast path / branchless packed_ushort4 fallback.
[[kernel, max_total_threads_per_threadgroup(128)]] void turbo_mxfp4_gemv(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant TurboMxfp4Params& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const uint row_n = tg.x * 4u + uint(sg);
  const uint r = tg.y;
  if (row_n >= p.N || r >= p.rows) return;
  const uint groups = p.K >> 5;
  const device uchar* wp = W + (size_t)row_n * (groups * 16u);
  const device uchar* sp = S + (size_t)row_n * groups;
  const device vec<bfloat, 4>* xr = (const device vec<bfloat, 4>*)(X + (size_t)r * p.ldx);

  float acc = 0.0f;
  if ((reinterpret_cast<ulong>(wp) & 15ul) == 0ul) {
    for (uint g = uint(lane); g < groups; g += 32u) {
      acc = fma(turbo_fp4_dot32_u16(wp + g * 16u, xr + g * 8u), turbo_e8m0(sp[g]), acc);
    }
  } else {
    for (uint g = uint(lane); g < groups; g += 32u) {
      acc = fma(turbo_fp4_dot32_us(wp + g * 16u, xr + g * 8u), turbo_e8m0(sp[g]), acc);
    }
  }
  const float tot = simd_sum(acc);
  if (lane == 0u) {
    device bfloat* yp = Y + (size_t)r * p.ldo + row_n;
    *yp = bfloat(p.add_res != 0u ? (float(*yp) + tot) : tot);
  }
}
