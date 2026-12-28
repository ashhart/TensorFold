// FITQ 2.0 LUT-free decode GEMV (input-major + plain8) & FWHT-128; assemble after fitq2_decode.h.
#ifndef TF_FITQ2_GEMV_METAL
#define TF_FITQ2_GEMV_METAL

struct TfFitq2GemvArgs {
  uint n, k, rows, rot_out, has_out_signs, out_f32, split_k, code;
};
inline ushort tf_fq2_f32_to_bf16(float f) {
  const uint u = as_type<uint>(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16u) | 0x40u);
  return ushort((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
inline void tf_fq2_store_y(device uchar* y, ulong at, float v, uint out_f32) {
  if (out_f32 != 0u) reinterpret_cast<device float*>(y)[at] = v;
  else reinterpret_cast<device ushort*>(y)[at] = tf_fq2_f32_to_bf16(v);
}
inline void tf_fq2_fwht128_sg(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d));
      v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3]; v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
}
inline float4 tf_fq2_u8_f4(uint q) { return float4(as_type<uchar4>(q)); }
inline float4 tf_fq2_ld_f4(const device float* p) {
  if ((ulong(p) & 15ul) == 0ul) return *reinterpret_cast<const device float4*>(p);
  return float4(p[0], p[1], p[2], p[3]);
}
inline float4 tf_fq2_ld_c4(const device int8_t* p) {
  if ((ulong(p) & 3ul) == 0ul) return float4(*reinterpret_cast<const device char4*>(p));
  return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
inline uint4 tf_fq2_ld_u4(const device uint* p) {
  if ((ulong(p) & 15ul) == 0ul) return *reinterpret_cast<const device uint4*>(p);
  return uint4(tf_fq2_rd_u32(p, 0u), tf_fq2_rd_u32(p, 1u), tf_fq2_rd_u32(p, 2u), tf_fq2_rd_u32(p, 3u));
}
inline uint2 tf_fq2_ld_u2(const device uint* p) {
  if ((ulong(p) & 7ul) == 0ul) return *reinterpret_cast<const device uint2*>(p);
  return uint2(tf_fq2_rd_u32(p, 0u), tf_fq2_rd_u32(p, 1u));
}
inline uint4 tf_fq2_ld_b16(const device uchar* p) {
  if ((ulong(p) & 15ul) == 0ul) return *reinterpret_cast<const device uint4*>(p);
  const device uint* u = reinterpret_cast<const device uint*>(p);
  return uint4(tf_fq2_rd_u32(u, 0u), tf_fq2_rd_u32(u, 1u),
               tf_fq2_rd_u32(u, 2u), tf_fq2_rd_u32(u, 3u));
}
inline void tf_fq2_acc_f16_al(const device float* xr, float4 q0, float4 q1, float4 q2, float4 q3,
                              thread float& acc, thread float& xs) {
  const device float4* x4 = reinterpret_cast<const device float4*>(xr);
  const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
  acc += dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
  const float4 s4 = (x0 + x1) + (x2 + x3);
  xs += (s4.x + s4.y) + (s4.z + s4.w);
}
inline float tf_fq2_dot_c16_al(const device int8_t* xr, float4 q0, float4 q1, float4 q2, float4 q3) {
  const device char4* c4 = reinterpret_cast<const device char4*>(xr);
  return dot(q0, float4(c4[0])) + dot(q1, float4(c4[1])) + dot(q2, float4(c4[2])) + dot(q3, float4(c4[3]));
}
inline void tf_fq2_acc_f16(const device float* xr, float4 q0, float4 q1, float4 q2, float4 q3,
                           thread float& acc, thread float& xs) {
  const float4 x0 = tf_fq2_ld_f4(xr), x1 = tf_fq2_ld_f4(xr + 4u), x2 = tf_fq2_ld_f4(xr + 8u), x3 = tf_fq2_ld_f4(xr + 12u);
  acc += dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
  const float4 s4 = (x0 + x1) + (x2 + x3);
  xs += (s4.x + s4.y) + (s4.z + s4.w);
}
inline float tf_fq2_dot_c16(const device int8_t* xr, float4 q0, float4 q1, float4 q2, float4 q3) {
  return dot(q0, tf_fq2_ld_c4(xr)) + dot(q1, tf_fq2_ld_c4(xr + 4u)) + dot(q2, tf_fq2_ld_c4(xr + 8u)) + dot(q3, tf_fq2_ld_c4(xr + 12u));
}

// Deterministic split-K reducer: sums P[split_k, rows, n] -> Y[rows, n] (FP32 or BF16).
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_gemv_reduce_sk(const device float* P [[buffer(0)]], device uchar* Y [[buffer(1)]],
                             constant TfFitq2GemvArgs& a [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
  const uint total = a.rows * a.n;
  if (gid >= total) return;
  float s = 0.0f;
  const uint sks = max(1u, a.split_k);
  for (uint sk = 0u; sk < sks; ++sk) s += P[ulong(sk) * total + gid];
  tf_fq2_store_y(Y, ulong(gid), s, a.out_f32);
}

// Fused split-K reducer + rot_out=128 Sylvester FWHT + out_signs epilogue (also works for split_k=1).
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_gemv_reduce_sk_rot128(const device float* P [[buffer(0)]],
                                    const device uint* out_signs [[buffer(1)]],
                                    device uchar* Y [[buffer(2)]],
                                    constant TfFitq2GemvArgs& a [[buffer(3)]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint n_blocks = a.n >> 7u;
  const uint blk = tg.x * 4u + sg;
  const bool valid = (n_blocks > 0u) && (blk < a.rows * n_blocks);
  const uint row = valid ? (blk / n_blocks) : 0u;
  const uint base = valid ? ((blk % n_blocks) << 7u) : 0u;
  const uint sks = max(1u, a.split_k);
  const ulong total = ulong(a.rows) * a.n;
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (valid) {
    for (uint q = 0u; q < 4u; ++q) {
      const uint col = base + lane + 32u * q;
      float s = 0.0f;
      for (uint sk = 0u; sk < sks; ++sk) s += P[ulong(sk) * total + ulong(row) * a.n + col];
      v[q] = s;
    }
  }
  tf_fq2_fwht128_sg(v, lane);
  if (valid) {
    const float inv_sqrt128 = 0.08838834764831845f;
    for (uint q = 0u; q < 4u; ++q) {
      const uint col = base + lane + 32u * q;
      float out_v = v[q] * inv_sqrt128;
      if (a.has_out_signs != 0u && ((tf_fq2_rd_u32(out_signs, col >> 5u) >> (col & 31u)) & 1u) != 0u)
        out_v = -out_v;
      tf_fq2_store_y(Y, ulong(row) * a.n + col, out_v, a.out_f32);
    }
  }
}

// FP32 rot_in=128 FWHT (p={rows,k,has_sign_in,0}): H_128*(diag(sign_in)*X), 1 SG/128-block.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_rot128_in(const device float* X [[buffer(0)]], const device uint* sign_in [[buffer(1)]],
                        device float* out [[buffer(2)]], constant uint4& p [[buffer(3)]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint2 tg [[threadgroup_position_in_grid]]) {
  const uint k_blocks = p.y >> 7u;
  const uint kb = tg.x * 4u + sg;
  const bool valid = (kb < k_blocks) && (tg.y < p.x);
  const uint base = kb << 7u;
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (valid) {
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = base + lane + 32u * q;
      float val = X[ulong(tg.y) * p.y + c];
      if (p.z != 0u && ((tf_fq2_rd_u32(sign_in, c >> 5u) >> (c & 31u)) & 1u) != 0u) val = -val;
      v[q] = val;
    }
  }
  tf_fq2_fwht128_sg(v, lane);
  if (valid) {
    const float inv_sqrt128 = 0.08838834764831845f;
    for (uint q = 0u; q < 4u; ++q) out[ulong(tg.y) * p.y + base + lane + 32u * q] = v[q] * inv_sqrt128;
  }
}

// Fast zero-shuffle row decode (16 consecutive K-elements) for kS=8,L=32 codes + fq3p5 (code=9).
template <uint CODE, bool ALGN>
inline void tf_fq2_dec_row_f4(const device uint* tile, uint r, uint prev_r, uint f_idx, uint f_sh,
                              thread float4& f0, thread float4& f1, thread float4& f2, thread float4& f3) {
  using M = TfFitq2Meta<CODE>;
  uint q0, q1, q2, q3;
  if (CODE == 9u) {
    const uint w = (3u * r + 2u) >> 2u;
    const uint p = (w == 0u) ? 11u : (w - 1u), pp = (p == 0u) ? 11u : (p - 1u);
    const ulong comb = (ulong((ALGN ? tile[p] : tf_fq2_rd_u32(tile, p))) << 32u) | ulong((ALGN ? tile[w] : tf_fq2_rd_u32(tile, w)));
    const uint sh3 = 32u * (w + 1u) - 24u * (r + 1u);
    const uint s0h = (sh3 == 24u) ? ((ALGN ? tile[pp] : tf_fq2_rd_u32(tile, pp)) << 22u) : 0u;
    const uint s0 = (uint(comb >> (sh3 + 18u)) | s0h) & 0xFFFFFFu, s1 = uint(comb >> (sh3 + 12u)) & 0xFFFFFFu;
    const uint s2 = uint(comb >> (sh3 + 6u)) & 0xFFFFFFu, s3 = uint(comb >> sh3) & 0xFFFFFFu;
    const uint fw = (ALGN ? tile[12u + r] : tf_fq2_rd_u32(tile, 12u + r));
    q0 = tf_fq2_nib(s0 * TF_FQ2_K0[0]) + 4u * (fw & 0x03030303u);
    q1 = tf_fq2_nib(s1 * TF_FQ2_K0[1]) + 4u * ((fw >> 2u) & 0x03030303u);
    q2 = tf_fq2_nib(s2 * TF_FQ2_K0[2]) + 4u * ((fw >> 4u) & 0x03030303u);
    q3 = tf_fq2_nib(s3 * TF_FQ2_K0[3]) + 4u * ((fw >> 6u) & 0x03030303u);
  } else {
    const uint hi = (ALGN ? tile[r] : tf_fq2_rd_u32(tile, r)), lo = (ALGN ? tile[prev_r] : tf_fq2_rd_u32(tile, prev_r));
    const uint s0 = (hi >> 24u) | (lo << 8u), s1 = (hi >> 16u) | (lo << 16u), s2 = (hi >> 8u) | (lo << 24u), s3 = hi;
    const uint a0 = s0 * TF_FQ2_K0[0], a1 = s1 * TF_FQ2_K0[1], a2 = s2 * TF_FQ2_K0[2], a3 = s3 * TF_FQ2_K0[3];
    if (M::fam == TF_FQ2_Q2) {
      q0 = tf_fq2_nib(a0); q1 = tf_fq2_nib(a1); q2 = tf_fq2_nib(a2); q3 = tf_fq2_nib(a3);
    } else if (M::fam == TF_FQ2_Q3) {
      q0 = tf_fq2_nib(a0) + ((s0 * TF_FQ2_K1[0]) & 0x0F0F0F0Fu);
      q1 = tf_fq2_nib(a1) + ((s1 * TF_FQ2_K1[1]) & 0x0F0F0F0Fu);
      q2 = tf_fq2_nib(a2) + ((s2 * TF_FQ2_K1[2]) & 0x0F0F0F0Fu);
      q3 = tf_fq2_nib(a3) + ((s3 * TF_FQ2_K1[3]) & 0x0F0F0F0Fu);
    } else {
      q0 = tf_fq2_nib(a0) + tf_fq2_nib(s0 * TF_FQ2_K1[0]);
      q1 = tf_fq2_nib(a1) + tf_fq2_nib(s1 * TF_FQ2_K1[1]);
      q2 = tf_fq2_nib(a2) + tf_fq2_nib(s2 * TF_FQ2_K1[2]);
      q3 = tf_fq2_nib(a3) + tf_fq2_nib(s3 * TF_FQ2_K1[3]);
    }
    if (M::sc != 1u) { q0 *= M::sc; q1 *= M::sc; q2 *= M::sc; q3 *= M::sc; }
    if (M::f_bits == 1u) {
      const uint fw = (ALGN ? tile[f_idx] : tf_fq2_rd_u32(tile, f_idx)) >> f_sh;
      q0 += M::delta * (fw & 0x01010101u); q1 += M::delta * ((fw >> 1u) & 0x01010101u);
      q2 += M::delta * ((fw >> 2u) & 0x01010101u); q3 += M::delta * ((fw >> 3u) & 0x01010101u);
    } else if (M::f_bits == 2u) {
      const uint fw = (ALGN ? tile[f_idx] : tf_fq2_rd_u32(tile, f_idx));
      q0 += M::delta * (fw & 0x03030303u); q1 += M::delta * ((fw >> 2u) & 0x03030303u);
      q2 += M::delta * ((fw >> 4u) & 0x03030303u); q3 += M::delta * ((fw >> 6u) & 0x03030303u);
    } else if (M::f_bits == 3u) {
      const uint t0 = r << 2u;
      q0 += M::delta * tf_fq2_fine<3u>(tile + 16u, t0);
      q1 += M::delta * tf_fq2_fine<3u>(tile + 16u, t0 + 1u);
      q2 += M::delta * tf_fq2_fine<3u>(tile + 16u, t0 + 2u);
      q3 += M::delta * tf_fq2_fine<3u>(tile + 16u, t0 + 3u);
    } else if (M::f_bits == 4u) {
      const uint2 fw2 = (ALGN ? *reinterpret_cast<const device uint2*>(tile + 16u + (r << 1u)) : tf_fq2_ld_u2(tile + 16u + (r << 1u)));
      q0 += M::delta * (fw2.x & 0x0F0F0F0Fu); q1 += M::delta * ((fw2.x >> 4u) & 0x0F0F0F0Fu);
      q2 += M::delta * (fw2.y & 0x0F0F0F0Fu); q3 += M::delta * ((fw2.y >> 4u) & 0x0F0F0F0Fu);
    }
  }
  f0 = tf_fq2_u8_f4(q0); f1 = tf_fq2_u8_f4(q1); f2 = tf_fq2_u8_f4(q2); f3 = tf_fq2_u8_f4(q3);
}

// Winning M=1/general GEMV: 1 row/lane, 2 N-tiles/SG (16 lanes/tile), IT=2 unroll, zero shuffles.
template <uint CODE, uint ROWS, bool IS_A8, bool SPLIT_K1>
inline void tf_fq2_gemv_noshuf_impl(const device uint* W, const device float* S,
                                    const device float* X, const device int8_t* A8,
                                    const device float* AS, const device int* AZ,
                                    device uchar* Y, device float* P,
                                    constant TfFitq2GemvArgs& a, uint sg, uint lane, uint2 tg) {
  using M = TfFitq2Meta<CODE>;
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  const uint n_tile = tg.x * 8u + sg * 2u + (lane >> 4u);
  if (n_tile >= n_tiles || a.rows == 0u) return;
  const uint r = lane & 15u, prev_r = (r - 1u) & 15u;
  const uint split_k = SPLIT_K1 ? 1u : max(1u, a.split_k);
  const uint sk = SPLIT_K1 ? 0u : tg.y;
  const uint k_stride = n_tiles * M::W;
  const uint k_blocks = a.k >> 7u;
  const uint tk_per = SPLIT_K1 ? k_tiles : (IS_A8 ? (((k_blocks + split_k - 1u) / split_k) << 3u) : ((k_tiles + split_k - 1u) / split_k));
  const uint tk0 = min(k_tiles, sk * tk_per), tk1 = SPLIT_K1 ? k_tiles : min(k_tiles, tk0 + tk_per);
  const float centre = float(M::centre256) * (1.0f / 256.0f);
  const float unit = as_type<float>(M::unit_bits);
  const device uint* base_w = W + ulong(n_tile) * M::W;
  const uint f_idx = (M::f_bits == 1u) ? (16u + (r >> 1u)) : (16u + r);
  const uint f_sh = (M::f_bits == 1u) ? ((r & 1u) * 4u) : 0u;
  const uint col = (n_tile << 4u) + r;
  const float sr = unit * S[col];
  const bool al = ((ulong(W) & 15ul) == 0ul) && (IS_A8 ? ((ulong(A8) & 3ul) == 0ul) : ((ulong(X) & 15ul) == 0ul)) && ((a.k & 3u) == 0u);
  float acc[ROWS], xs[ROWS];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) { acc[m] = 0.0f; xs[m] = 0.0f; }
  const uint kb0 = IS_A8 ? (tk0 >> 3u) : 0u, kb1 = IS_A8 ? ((tk1 + 7u) >> 3u) : 1u;
  for (uint kb = kb0; kb < kb1; ++kb) {
    const uint st0 = IS_A8 ? max(tk0, kb << 3u) : tk0;
    const uint st1 = IS_A8 ? min(tk1, (kb + 1u) << 3u) : tk1;
    float p[ROWS];
#pragma clang loop unroll(full)
    for (uint m = 0u; m < ROWS; ++m) p[m] = 0.0f;
    uint tk = st0;
    if (al) {
      for (; tk + 2u <= st1; tk += 2u) {
        float4 q0[2], q1[2], q2[2], q3[2];
        tf_fq2_dec_row_f4<CODE, true>(base_w + ulong(tk) * k_stride, r, prev_r, f_idx, f_sh,
                                      q0[0], q1[0], q2[0], q3[0]);
        tf_fq2_dec_row_f4<CODE, true>(base_w + ulong(tk + 1u) * k_stride, r, prev_r, f_idx, f_sh,
                                      q0[1], q1[1], q2[1], q3[1]);
#pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
          const uint ko = (tk + i) << 4u;
#pragma clang loop unroll(full)
          for (uint m = 0u; m < ROWS; ++m) {
            const uint mr = min(m, a.rows - 1u);
            if (!IS_A8) tf_fq2_acc_f16_al(X + ulong(mr) * a.k + ko, q0[i], q1[i], q2[i], q3[i], acc[m], xs[m]);
            else p[m] += tf_fq2_dot_c16_al(A8 + ulong(mr) * a.k + ko, q0[i], q1[i], q2[i], q3[i]);
          }
        }
      }
    }
    for (; tk < st1; ++tk) {
      float4 q0, q1, q2, q3;
      tf_fq2_dec_row_f4<CODE, false>(base_w + ulong(tk) * k_stride, r, prev_r, f_idx, f_sh, q0, q1, q2, q3);
      const uint ko = tk << 4u;
#pragma clang loop unroll(full)
      for (uint m = 0u; m < ROWS; ++m) {
        const uint mr = min(m, a.rows - 1u);
        if (!IS_A8) tf_fq2_acc_f16(X + ulong(mr) * a.k + ko, q0, q1, q2, q3, acc[m], xs[m]);
        else p[m] += tf_fq2_dot_c16(A8 + ulong(mr) * a.k + ko, q0, q1, q2, q3);
      }
    }
    if (IS_A8) {
#pragma clang loop unroll(full)
      for (uint m = 0u; m < ROWS; ++m) {
        if (m < a.rows) {
          const ulong si = ulong(m) * k_blocks + kb;
          acc[m] = fma(AS[si], p[m] - centre * float(AZ[si]), acc[m]);
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) {
    if (m < a.rows) {
      const float v = (IS_A8 ? acc[m] : (acc[m] - centre * xs[m])) * sr;
      if (SPLIT_K1 || split_k == 1u) tf_fq2_store_y(Y, ulong(m) * a.n + col, v, a.out_f32);
      else P[(ulong(sk) * a.rows + m) * a.n + col] = v;
    }
  }
}

// Winning M=2/4 GEMV: 4 rows/lane (uint4 loads, 4 lanes/tile, 8 tiles/SG sharing X).
template <uint CODE, uint ROWS, bool IS_A8>
inline void tf_fq2_gemv_4rpl_impl(const device uint* W, const device float* S,
                                  const device float* X, const device int8_t* A8,
                                  const device float* AS, const device int* AZ,
                                  device uchar* Y, device float* P,
                                  constant TfFitq2GemvArgs& a, uint sg, uint lane, uint2 tg) {
  using M = TfFitq2Meta<CODE>;
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  if (a.rows == 0u) return;
  const uint nt_local = lane >> 2u, g = lane & 3u;
  const uint n_tile = tg.x * 32u + sg * 8u + nt_local;
  const bool valid = n_tile < n_tiles;
  const uint split_k = max(1u, a.split_k), sk = tg.y;
  const uint k_stride = n_tiles * M::W;
  const uint k_blocks = a.k >> 7u;
  const uint tk_per = IS_A8 ? (((k_blocks + split_k - 1u) / split_k) << 3u) : ((k_tiles + split_k - 1u) / split_k);
  const uint tk0 = min(k_tiles, sk * tk_per), tk1 = min(k_tiles, tk0 + tk_per);
  const float centre = float(M::centre256) * (1.0f / 256.0f);
  const float unit = as_type<float>(M::unit_bits);
  const uint prev_l = (nt_local << 2u) | ((g - 1u) & 3u);
  const device uint* base_w = W + ulong(valid ? n_tile : 0u) * M::W;
  const bool w_al = ((ulong(W) & 15ul) == 0ul) && ((M::W & 3u) == 0u);
  const bool x_al = (IS_A8 ? ((ulong(A8) & 3ul) == 0ul) : ((ulong(X) & 15ul) == 0ul)) && ((a.k & 3u) == 0u);
  float acc[ROWS][4], xs[ROWS];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) {
    acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f; xs[m] = 0.0f;
  }
  const uint outer_lo = IS_A8 ? (tk0 >> 3u) : 0u, outer_hi = IS_A8 ? ((tk1 + 7u) >> 3u) : 1u;
  for (uint kb = outer_lo; kb < outer_hi; ++kb) {
    const uint st0 = IS_A8 ? max(tk0, kb << 3u) : tk0;
    const uint st1 = IS_A8 ? min(tk1, (kb + 1u) << 3u) : tk1;
    float p[ROWS][4];
#pragma clang loop unroll(full)
    for (uint m = 0u; m < ROWS; ++m) { p[m][0] = 0.0f; p[m][1] = 0.0f; p[m][2] = 0.0f; p[m][3] = 0.0f; }
    for (uint tk = st0; tk < st1; ++tk) {
      const device uint* tile = base_w + ulong(tk) * k_stride;
      const uint4 cw = valid ? (w_al ? *reinterpret_cast<const device uint4*>(tile + g * 4u) : tf_fq2_ld_u4(tile + g * 4u)) : uint4(0u);
      uint4 fw = uint4(0u);
      if (valid && M::f_bits == 2u)
        fw = w_al ? *reinterpret_cast<const device uint4*>(tile + 16u + g * 4u) : tf_fq2_ld_u4(tile + 16u + g * 4u);
      else if (valid && M::f_bits == 1u) {
        const uint2 f2 = w_al ? *reinterpret_cast<const device uint2*>(tile + 16u + g * 2u) : tf_fq2_ld_u2(tile + 16u + g * 2u);
        fw = uint4(f2.x & 0x0F0F0F0Fu, (f2.x >> 4u) & 0x0F0F0F0Fu,
                   f2.y & 0x0F0F0F0Fu, (f2.y >> 4u) & 0x0F0F0F0Fu);
      }
      const uint prev_w = simd_shuffle(cw.w, ushort(prev_l));
      float4 x0[ROWS], x1[ROWS], x2[ROWS], x3[ROWS];
#pragma clang loop unroll(full)
      for (uint m = 0u; m < ROWS; ++m) {
        const uint mr = min(m, a.rows - 1u);
        if (!IS_A8) {
          const device float* xr = X + ulong(mr) * a.k + (tk << 4u);
          if (x_al) {
            const device float4* f4 = reinterpret_cast<const device float4*>(xr);
            x0[m] = f4[0]; x1[m] = f4[1]; x2[m] = f4[2]; x3[m] = f4[3];
          } else {
            x0[m] = tf_fq2_ld_f4(xr); x1[m] = tf_fq2_ld_f4(xr + 4u);
            x2[m] = tf_fq2_ld_f4(xr + 8u); x3[m] = tf_fq2_ld_f4(xr + 12u);
          }
          const float4 s4 = (x0[m] + x1[m]) + (x2[m] + x3[m]);
          xs[m] += (s4.x + s4.y) + (s4.z + s4.w);
        } else {
          const device int8_t* xr = A8 + ulong(mr) * a.k + (tk << 4u);
          x0[m] = tf_fq2_ld_c4(xr); x1[m] = tf_fq2_ld_c4(xr + 4u);
          x2[m] = tf_fq2_ld_c4(xr + 8u); x3[m] = tf_fq2_ld_c4(xr + 12u);
        }
      }
      const uint ca[4] = {cw.x, cw.y, cw.z, cw.w}, pa[4] = {prev_w, cw.x, cw.y, cw.z};
      const uint fa[4] = {fw.x, fw.y, fw.z, fw.w};
#pragma clang loop unroll(full)
      for (uint rr = 0u; rr < 4u; ++rr) {
        const uint hi = ca[rr], lo = pa[rr], fword = fa[rr];
        const uint s0 = (hi >> 24u) | (lo << 8u), s1 = (hi >> 16u) | (lo << 16u);
        const uint s2 = (hi >> 8u) | (lo << 24u), s3 = hi;
        uint q0 = tf_fq2_nib(s0 * TF_FQ2_K0[0]) + ((M::fam == TF_FQ2_Q3) ? ((s0 * TF_FQ2_K1[0]) & 0x0F0F0F0Fu) : 0u);
        uint q1 = tf_fq2_nib(s1 * TF_FQ2_K0[1]) + ((M::fam == TF_FQ2_Q3) ? ((s1 * TF_FQ2_K1[1]) & 0x0F0F0F0Fu) : 0u);
        uint q2 = tf_fq2_nib(s2 * TF_FQ2_K0[2]) + ((M::fam == TF_FQ2_Q3) ? ((s2 * TF_FQ2_K1[2]) & 0x0F0F0F0Fu) : 0u);
        uint q3 = tf_fq2_nib(s3 * TF_FQ2_K0[3]) + ((M::fam == TF_FQ2_Q3) ? ((s3 * TF_FQ2_K1[3]) & 0x0F0F0F0Fu) : 0u);
        if (M::f_bits == 2u) {
          q0 += 4u * (fword & 0x03030303u); q1 += 4u * ((fword >> 2u) & 0x03030303u);
          q2 += 4u * ((fword >> 4u) & 0x03030303u); q3 += 4u * ((fword >> 6u) & 0x03030303u);
        } else if (M::f_bits == 1u) {
          q0 += 8u * (fword & 0x01010101u); q1 += 8u * ((fword >> 1u) & 0x01010101u);
          q2 += 8u * ((fword >> 2u) & 0x01010101u); q3 += 8u * ((fword >> 3u) & 0x01010101u);
        }
        const float4 f0 = tf_fq2_u8_f4(q0), f1 = tf_fq2_u8_f4(q1);
        const float4 f2 = tf_fq2_u8_f4(q2), f3 = tf_fq2_u8_f4(q3);
#pragma clang loop unroll(full)
        for (uint m = 0u; m < ROWS; ++m) {
          const float dv = dot(f0, x0[m]) + dot(f1, x1[m]) + dot(f2, x2[m]) + dot(f3, x3[m]);
          if (IS_A8) p[m][rr] += dv;
          else acc[m][rr] += dv;
        }
      }
    }
    if (IS_A8) {
#pragma clang loop unroll(full)
      for (uint m = 0u; m < ROWS; ++m) {
        if (m < a.rows) {
          const ulong si = ulong(m) * k_blocks + kb;
          const float sc = AS[si], cz = centre * float(AZ[si]);
#pragma clang loop unroll(full)
          for (uint rr = 0u; rr < 4u; ++rr) acc[m][rr] = fma(sc, p[m][rr] - cz, acc[m][rr]);
        }
      }
    }
  }
  if (valid) {
#pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) {
      const uint col = (n_tile << 4u) + g * 4u + rr;
      const float sr = unit * S[col];
#pragma clang loop unroll(full)
      for (uint m = 0u; m < ROWS; ++m) {
        if (m < a.rows) {
          const float v = (IS_A8 ? acc[m][rr] : (acc[m][rr] - centre * xs[m])) * sr;
          if (split_k == 1u) tf_fq2_store_y(Y, ulong(m) * a.n + col, v, a.out_f32);
          else P[(ulong(sk) * a.rows + m) * a.n + col] = v;
        }
      }
    }
  }
}

// Generic runtime-code GEMV covering all 15 FITQ 2.0 codes (fq0p5..fq6), G1 and G2.
template <uint ROWS, bool IS_A8>
inline void tf_fq2_gemv_gen_impl(const device uint* W, const device float* S,
                                 const device float* X, const device int8_t* A8,
                                 const device float* AS, const device int* AZ,
                                 device uchar* Y, device float* P,
                                 constant TfFitq2GemvArgs& a, uint sg, uint lane, uint2 tg) {
  if (a.code >= 15u || a.rows == 0u) return;
  const TfFitq2Spec s = TF_FQ2_SPECS[a.code];
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  const uint n_tile = tg.x * 8u + sg * 2u + (lane >> 4u);
  if (n_tile >= n_tiles) return;
  const uint r = lane & 15u, split_k = max(1u, a.split_k), sk = tg.y;
  const uint k_blocks = a.k >> 7u, k_stride = n_tiles * s.W;
  const uint tk_per = IS_A8 ? (((k_blocks + split_k - 1u) / split_k) << 3u) : ((k_tiles + split_k - 1u) / split_k);
  const uint tk0 = min(k_tiles, sk * tk_per), tk1 = min(k_tiles, tk0 + tk_per);
  const float centre = float(s.centre256) * (1.0f / 256.0f), unit = as_type<float>(s.unit_bits);
  const device uint* base_w = W + ulong(n_tile) * s.W;
  float acc[ROWS], xs[ROWS];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) { acc[m] = 0.0f; xs[m] = 0.0f; }
  const uint kb0 = IS_A8 ? (tk0 >> 3u) : 0u, kb1 = IS_A8 ? ((tk1 + 7u) >> 3u) : 1u;
  for (uint kb = kb0; kb < kb1; ++kb) {
    const uint st0 = IS_A8 ? max(tk0, kb << 3u) : tk0;
    const uint st1 = IS_A8 ? min(tk1, (kb + 1u) << 3u) : tk1;
    float p[ROWS];
#pragma clang loop unroll(full)
    for (uint m = 0u; m < ROWS; ++m) p[m] = 0.0f;
    for (uint tk = st0; tk < st1; ++tk) {
      const uint4 q = tf_fq2_step_dyn_row(base_w + ulong(tk) * k_stride, s, r);
      const float4 f0 = tf_fq2_u8_f4(q.x), f1 = tf_fq2_u8_f4(q.y);
      const float4 f2 = tf_fq2_u8_f4(q.z), f3 = tf_fq2_u8_f4(q.w);
      const uint ko = tk << 4u;
#pragma clang loop unroll(full)
      for (uint m = 0u; m < ROWS; ++m) {
        const uint mr = min(m, a.rows - 1u);
        if (!IS_A8) tf_fq2_acc_f16(X + ulong(mr) * a.k + ko, f0, f1, f2, f3, acc[m], xs[m]);
        else p[m] += tf_fq2_dot_c16(A8 + ulong(mr) * a.k + ko, f0, f1, f2, f3);
      }
    }
    if (IS_A8) {
#pragma clang loop unroll(full)
      for (uint m = 0u; m < ROWS; ++m) {
        if (m < a.rows) {
          const ulong si = ulong(m) * k_blocks + kb;
          acc[m] = fma(AS[si], p[m] - centre * float(AZ[si]), acc[m]);
        }
      }
    }
  }
  const uint col = (n_tile << 4u) + r;
  const float sr = unit * S[col];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) {
    if (m < a.rows) {
      const float v = (IS_A8 ? acc[m] : (acc[m] - centre * xs[m])) * sr;
      if (split_k == 1u) tf_fq2_store_y(Y, ulong(m) * a.n + col, v, a.out_f32);
      else P[(ulong(sk) * a.rows + m) * a.n + col] = v;
    }
  }
}

// High-BW plain8 row-major [N, K] u8 GEMV (16B/lane = 512B/SG; w = s_row * (u - 128)).
template <uint ROWS>
inline void tf_fq2_gemv_plain8_impl(const device uchar* W, const device float* S,
                                    const device float* X, device uchar* Y, device float* P,
                                    constant TfFitq2GemvArgs& a, uint sg, uint lane, uint2 tg) {
  const uint row = tg.x * 4u + sg;
  if (row >= a.n || a.rows == 0u) return;
  const uint split_k = max(1u, a.split_k), sk = tg.y;
  const uint ch_per = ((a.k >> 4u) + split_k - 1u) / split_k;
  const uint c0 = (sk * ch_per) << 4u, c1 = min(a.k, ((sk + 1u) * ch_per) << 4u);
  const device uchar* wr = W + ulong(row) * a.k;
  const bool al = ((ulong(W) & 15ul) == 0ul) && ((ulong(X) & 15ul) == 0ul) && ((a.k & 15u) == 0u);
  float acc[ROWS], xs[ROWS];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) { acc[m] = 0.0f; xs[m] = 0.0f; }
  for (uint c = c0 + lane * 16u; c < c1; c += 512u) {
    const uint4 w4 = al ? *reinterpret_cast<const device uint4*>(wr + c) : tf_fq2_ld_b16(wr + c);
    const float4 q0 = tf_fq2_u8_f4(w4.x), q1 = tf_fq2_u8_f4(w4.y);
    const float4 q2 = tf_fq2_u8_f4(w4.z), q3 = tf_fq2_u8_f4(w4.w);
#pragma clang loop unroll(full)
    for (uint m = 0u; m < ROWS; ++m) {
      const device float* xr = X + ulong(min(m, a.rows - 1u)) * a.k + c;
      if (al) tf_fq2_acc_f16_al(xr, q0, q1, q2, q3, acc[m], xs[m]);
      else tf_fq2_acc_f16(xr, q0, q1, q2, q3, acc[m], xs[m]);
    }
  }
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) {
    const float sa = simd_sum(acc[m]), sx = simd_sum(xs[m]);
    if (lane == 0u && m < a.rows) {
      const float v = (sa - 128.0f * sx) * S[row];
      if (split_k == 1u) tf_fq2_store_y(Y, ulong(m) * a.n + row, v, a.out_f32);
      else P[(ulong(sk) * a.rows + m) * a.n + row] = v;
    }
  }
}

#define TF_FQ2_G1_SIG const device uint* W [[buffer(0)]], const device float* S [[buffer(1)]], \
  const device float* X [[buffer(2)]], device uchar* Y [[buffer(3)]], device float* P [[buffer(4)]], \
  constant TfFitq2GemvArgs& a [[buffer(5)]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]
#define TF_FQ2_G2_SIG const device uint* W [[buffer(0)]], const device float* S [[buffer(1)]], \
  const device int8_t* A8 [[buffer(2)]], const device float* AS [[buffer(3)]], \
  const device int* AZ [[buffer(4)]], device uchar* Y [[buffer(5)]], device float* P [[buffer(6)]], \
  constant TfFitq2GemvArgs& a [[buffer(7)]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]
#define TF_FQ2_P8_SIG const device uchar* W [[buffer(0)]], const device float* S [[buffer(1)]], \
  const device float* X [[buffer(2)]], device uchar* Y [[buffer(3)]], device float* P [[buffer(4)]], \
  constant TfFitq2GemvArgs& a [[buffer(5)]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]
#define TF_FQ2_K [[kernel, max_total_threads_per_threadgroup(128)]]

#define TF_FQ2_C4(C, R, A, ...) tf_fq2_gemv_4rpl_impl<C, R, A>(__VA_ARGS__)
#define TF_FQ2_CN(C, R, A, ...) tf_fq2_gemv_noshuf_impl<C, R, A, false>(__VA_ARGS__)
#define TF_FQ2_DEF_FAST2(NAME, CODE, R24) \
  TF_FQ2_K void tf_fitq2_gemv_bw_##NAME##_1(TF_FQ2_G1_SIG) { \
    TF_FQ2_CN(CODE, 1u, false, W, S, X, nullptr, nullptr, nullptr, Y, P, a, sg, lane, tg); \
  } \
  TF_FQ2_K void tf_fitq2_gemv_bw_##NAME##_1_sk1(TF_FQ2_G1_SIG) { \
    tf_fq2_gemv_noshuf_impl<CODE, 1u, false, true>(W, S, X, nullptr, nullptr, nullptr, Y, P, a, sg, lane, tg); \
  } \
  TF_FQ2_K void tf_fitq2_gemv_bw_##NAME##_2(TF_FQ2_G1_SIG) { \
    R24(CODE, 2u, false, W, S, X, nullptr, nullptr, nullptr, Y, P, a, sg, lane, tg); \
  } \
  TF_FQ2_K void tf_fitq2_gemv_bw_##NAME##_4(TF_FQ2_G1_SIG) { \
    R24(CODE, 4u, false, W, S, X, nullptr, nullptr, nullptr, Y, P, a, sg, lane, tg); \
  } \
  TF_FQ2_K void tf_fitq2_gemv_a8_##NAME##_1(TF_FQ2_G2_SIG) { \
    TF_FQ2_CN(CODE, 1u, true, W, S, nullptr, A8, AS, AZ, Y, P, a, sg, lane, tg); \
  } \
  TF_FQ2_K void tf_fitq2_gemv_a8_##NAME##_2(TF_FQ2_G2_SIG) { \
    R24(CODE, 2u, true, W, S, nullptr, A8, AS, AZ, Y, P, a, sg, lane, tg); \
  } \
  TF_FQ2_K void tf_fitq2_gemv_a8_##NAME##_4(TF_FQ2_G2_SIG) { \
    R24(CODE, 4u, true, W, S, nullptr, A8, AS, AZ, Y, P, a, sg, lane, tg); \
  }
TF_FQ2_DEF_FAST2(fq2, 6u, TF_FQ2_C4)
TF_FQ2_DEF_FAST2(fq3, 8u, TF_FQ2_C4)
TF_FQ2_DEF_FAST2(fq3p5, 9u, TF_FQ2_CN)
TF_FQ2_DEF_FAST2(fq4, 10u, TF_FQ2_C4)

#define TF_FQ2_DEF_NS56(NAME, CODE) \
  TF_FQ2_K void tf_fitq2_gemv_bw_##NAME##_1(TF_FQ2_G1_SIG) { TF_FQ2_CN(CODE, 1u, false, W, S, X, nullptr, nullptr, nullptr, Y, P, a, sg, lane, tg); } \
  TF_FQ2_K void tf_fitq2_gemv_bw_##NAME##_4(TF_FQ2_G1_SIG) { TF_FQ2_CN(CODE, 4u, false, W, S, X, nullptr, nullptr, nullptr, Y, P, a, sg, lane, tg); }
TF_FQ2_DEF_NS56(fq5, 12u)
TF_FQ2_DEF_NS56(fq6, 14u)
TF_FQ2_K void tf_fitq2_gemv_bw_gen_1(TF_FQ2_G1_SIG) { tf_fq2_gemv_gen_impl<1u, false>(W, S, X, nullptr, nullptr, nullptr, Y, P, a, sg, lane, tg); }
TF_FQ2_K void tf_fitq2_gemv_bw_gen_4(TF_FQ2_G1_SIG) { tf_fq2_gemv_gen_impl<4u, false>(W, S, X, nullptr, nullptr, nullptr, Y, P, a, sg, lane, tg); }
TF_FQ2_K void tf_fitq2_gemv_a8_gen_1(TF_FQ2_G2_SIG) { tf_fq2_gemv_gen_impl<1u, true>(W, S, nullptr, A8, AS, AZ, Y, P, a, sg, lane, tg); }
TF_FQ2_K void tf_fitq2_gemv_a8_gen_4(TF_FQ2_G2_SIG) { tf_fq2_gemv_gen_impl<4u, true>(W, S, nullptr, A8, AS, AZ, Y, P, a, sg, lane, tg); }
TF_FQ2_K void tf_fitq2_gemv_plain8_1(TF_FQ2_P8_SIG) { tf_fq2_gemv_plain8_impl<1u>(W, S, X, Y, P, a, sg, lane, tg); }
TF_FQ2_K void tf_fitq2_gemv_plain8_2(TF_FQ2_P8_SIG) { tf_fq2_gemv_plain8_impl<2u>(W, S, X, Y, P, a, sg, lane, tg); }
TF_FQ2_K void tf_fitq2_gemv_plain8_4(TF_FQ2_P8_SIG) { tf_fq2_gemv_plain8_impl<4u>(W, S, X, Y, P, a, sg, lane, tg); }

#undef TF_FQ2_G1_SIG
#undef TF_FQ2_G2_SIG
#undef TF_FQ2_P8_SIG
#undef TF_FQ2_K
#undef TF_FQ2_C4
#undef TF_FQ2_CN
#undef TF_FQ2_DEF_FAST2
#undef TF_FQ2_DEF_NS56
#endif
