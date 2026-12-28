// FITQ 2.0 exact FP32 decode GEMV (input-major + plain8) & FWHT-128; assemble after fitq2_decode.h.
#ifndef TF_FITQ2_GEMV_METAL
#define TF_FITQ2_GEMV_METAL
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

struct TfFitq2GemvArgs {
  uint n, k, rows, rot_out, has_out_signs, out_f32, split_k, code;
};
inline ushort tf_fq2_f32_to_bf16(float f) {
  const uint u = as_type<uint>(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16u) | 0x40u);
  return ushort((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
inline void tf_fq2_store_y(device uchar* y, ulong at, float v, uint out_f32) {
#ifdef TF_FQ2_CTL_FLUSH_NF
  if (!isfinite(v)) v = 0.0f;
#endif
#ifdef TF_FQ2_CTL_BAD_REPEAT
  if (at == 0ul) {
    const float prev = (out_f32 != 0u) ? reinterpret_cast<device float*>(y)[0]
                                       : float(reinterpret_cast<device ushort*>(y)[0]);
    v += (prev != 0.0f) ? 1.0f : 0.0f;
  }
#endif
  if (out_f32 != 0u) reinterpret_cast<device float*>(y)[at] = v;
  else reinterpret_cast<device ushort*>(y)[at] = tf_fq2_f32_to_bf16(v);
}
inline float tf_fq2_dot4(float4 q, float4 x) {
  return fma(q.w, x.w, fma(q.z, x.z, fma(q.y, x.y, q.x * x.x)));
}
inline float tf_fq2_dot16(float4 q0, float4 q1, float4 q2, float4 q3,
                          float4 x0, float4 x1, float4 x2, float4 x3) {
  return (tf_fq2_dot4(q0, x0) + tf_fq2_dot4(q1, x1)) +
         (tf_fq2_dot4(q2, x2) + tf_fq2_dot4(q3, x3));
}
inline float tf_fq2_sum16(float4 x0, float4 x1, float4 x2, float4 x3) {
  const float4 s4 = (x0 + x1) + (x2 + x3);
  return (s4.x + s4.y) + (s4.z + s4.w);
}
inline float tf_fq2_acc_k(float acc, float dv) {
  const float next = acc + dv;
#ifdef TF_FQ2_CTL_F16_ACC
  return float(half(next));
#else
  return next;
#endif
}
inline float tf_fq2_simd_sum32(float v) {
  for (uint d = 16u; d >= 1u; d >>= 1u) v += simd_shuffle_xor(v, ushort(d));
  return v;
}
inline void tf_fq2_fwht128_sg(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d));
      v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
}
inline float4 tf_fq2_u8_f4(uint q) { return float4(as_type<uchar4>(q)); }
inline float4 tf_fq2_ld_f4(const device float* p) {
  if ((ulong(p) & 15ul) == 0ul) return *reinterpret_cast<const device float4*>(p);
  return float4(p[0], p[1], p[2], p[3]);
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
  return uint4(tf_fq2_rd_u32(u, 0u), tf_fq2_rd_u32(u, 1u), tf_fq2_rd_u32(u, 2u), tf_fq2_rd_u32(u, 3u));
}
inline void tf_fq2_acc_f16_al(const device float* xr, float4 q0, float4 q1, float4 q2, float4 q3,
                              thread float& acc, thread float& xs) {
  const device float4* x4 = reinterpret_cast<const device float4*>(xr);
  const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
  acc = tf_fq2_acc_k(acc, tf_fq2_dot16(q0, q1, q2, q3, x0, x1, x2, x3));
  xs += tf_fq2_sum16(x0, x1, x2, x3);
}
inline void tf_fq2_acc_f16(const device float* xr, float4 q0, float4 q1, float4 q2, float4 q3,
                           thread float& acc, thread float& xs) {
  const float4 x0 = tf_fq2_ld_f4(xr), x1 = tf_fq2_ld_f4(xr + 4u);
  const float4 x2 = tf_fq2_ld_f4(xr + 8u), x3 = tf_fq2_ld_f4(xr + 12u);
  acc = tf_fq2_acc_k(acc, tf_fq2_dot16(q0, q1, q2, q3, x0, x1, x2, x3));
  xs += tf_fq2_sum16(x0, x1, x2, x3);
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

// Fused split-K reducer + rot_out=128 Sylvester FWHT + out_signs epilogue.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_gemv_reduce_sk_rot128(const device float* P [[buffer(0)]],
                                    const device uint* out_signs [[buffer(1)]],
                                    device uchar* Y [[buffer(2)]],
                                    constant TfFitq2GemvArgs& a [[buffer(3)]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint n_blocks = a.n >> 7u, blk = tg.x * 4u + sg;
  const bool valid = (n_blocks > 0u) && (blk < a.rows * n_blocks);
  const uint row = valid ? (blk / n_blocks) : 0u, base = valid ? ((blk % n_blocks) << 7u) : 0u;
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
  const uint k_blocks = p.y >> 7u, kb = tg.x * 4u + sg;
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
    const uint w = (3u * r + 2u) >> 2u, p = (w == 0u) ? 11u : (w - 1u), pp = (p == 0u) ? 11u : (p - 1u);
    const ulong comb = (ulong(ALGN ? tile[p] : tf_fq2_rd_u32(tile, p)) << 32u) |
                       ulong(ALGN ? tile[w] : tf_fq2_rd_u32(tile, w));
    const uint sh3 = 32u * (w + 1u) - 24u * (r + 1u);
    const uint s0h = (sh3 == 24u) ? ((ALGN ? tile[pp] : tf_fq2_rd_u32(tile, pp)) << 22u) : 0u;
    const uint s0 = (uint(comb >> (sh3 + 18u)) | s0h) & 0xFFFFFFu, s1 = uint(comb >> (sh3 + 12u)) & 0xFFFFFFu;
    const uint s2 = uint(comb >> (sh3 + 6u)) & 0xFFFFFFu, s3 = uint(comb >> sh3) & 0xFFFFFFu;
    const uint fw = ALGN ? tile[12u + r] : tf_fq2_rd_u32(tile, 12u + r);
    q0 = tf_fq2_nib(s0 * TF_FQ2_K0[0]) + 4u * (fw & 0x03030303u);
    q1 = tf_fq2_nib(s1 * TF_FQ2_K0[1]) + 4u * ((fw >> 2u) & 0x03030303u);
    q2 = tf_fq2_nib(s2 * TF_FQ2_K0[2]) + 4u * ((fw >> 4u) & 0x03030303u);
    q3 = tf_fq2_nib(s3 * TF_FQ2_K0[3]) + 4u * ((fw >> 6u) & 0x03030303u);
  } else {
    const uint hi = ALGN ? tile[r] : tf_fq2_rd_u32(tile, r), lo = ALGN ? tile[prev_r] : tf_fq2_rd_u32(tile, prev_r);
    const uint s0 = (hi >> 24u) | (lo << 8u), s1 = (hi >> 16u) | (lo << 16u), s2 = (hi >> 8u) | (lo << 24u), s3 = hi;
    const uint a0 = s0 * TF_FQ2_K0[0], a1 = s1 * TF_FQ2_K0[1], a2 = s2 * TF_FQ2_K0[2], a3 = s3 * TF_FQ2_K0[3];
    if (M::fam == TF_FQ2_Q2) {
      q0 = tf_fq2_nib(a0); q1 = tf_fq2_nib(a1); q2 = tf_fq2_nib(a2); q3 = tf_fq2_nib(a3);
    } else if (M::fam == TF_FQ2_Q3) {
      q0 = tf_fq2_nib(a0) + ((s0 * TF_FQ2_K1[0]) & 0x0F0F0F0Fu); q1 = tf_fq2_nib(a1) + ((s1 * TF_FQ2_K1[1]) & 0x0F0F0F0Fu);
      q2 = tf_fq2_nib(a2) + ((s2 * TF_FQ2_K1[2]) & 0x0F0F0F0Fu); q3 = tf_fq2_nib(a3) + ((s3 * TF_FQ2_K1[3]) & 0x0F0F0F0Fu);
    } else {
      q0 = tf_fq2_nib(a0) + tf_fq2_nib(s0 * TF_FQ2_K1[0]); q1 = tf_fq2_nib(a1) + tf_fq2_nib(s1 * TF_FQ2_K1[1]);
      q2 = tf_fq2_nib(a2) + tf_fq2_nib(s2 * TF_FQ2_K1[2]); q3 = tf_fq2_nib(a3) + tf_fq2_nib(s3 * TF_FQ2_K1[3]);
    }
    if (M::sc != 1u) { q0 *= M::sc; q1 *= M::sc; q2 *= M::sc; q3 *= M::sc; }
    if (M::f_bits == 1u) {
      const uint fw = (ALGN ? tile[f_idx] : tf_fq2_rd_u32(tile, f_idx)) >> f_sh;
      q0 += M::delta * (fw & 0x01010101u); q1 += M::delta * ((fw >> 1u) & 0x01010101u);
      q2 += M::delta * ((fw >> 2u) & 0x01010101u); q3 += M::delta * ((fw >> 3u) & 0x01010101u);
    } else if (M::f_bits == 2u) {
      const uint fw = ALGN ? tile[f_idx] : tf_fq2_rd_u32(tile, f_idx);
      q0 += M::delta * (fw & 0x03030303u); q1 += M::delta * ((fw >> 2u) & 0x03030303u);
      q2 += M::delta * ((fw >> 4u) & 0x03030303u); q3 += M::delta * ((fw >> 6u) & 0x03030303u);
    } else if (M::f_bits == 3u) {
      const uint t0 = r << 2u;
      q0 += M::delta * tf_fq2_fine<3u>(tile + 16u, t0); q1 += M::delta * tf_fq2_fine<3u>(tile + 16u, t0 + 1u);
      q2 += M::delta * tf_fq2_fine<3u>(tile + 16u, t0 + 2u); q3 += M::delta * tf_fq2_fine<3u>(tile + 16u, t0 + 3u);
    } else if (M::f_bits == 4u) {
      const device uint* fp = tile + 16u + (r << 1u);
      const uint2 fw2 = ALGN ? *reinterpret_cast<const device uint2*>(fp) : tf_fq2_ld_u2(fp);
      q0 += M::delta * (fw2.x & 0x0F0F0F0Fu); q1 += M::delta * ((fw2.x >> 4u) & 0x0F0F0F0Fu);
      q2 += M::delta * (fw2.y & 0x0F0F0F0Fu); q3 += M::delta * ((fw2.y >> 4u) & 0x0F0F0F0Fu);
    }
  }
  f0 = tf_fq2_u8_f4(q0); f1 = tf_fq2_u8_f4(q1); f2 = tf_fq2_u8_f4(q2); f3 = tf_fq2_u8_f4(q3);
}

// Winning M=1/general GEMV: 1 row/lane, 2 N-tiles/SG (16 lanes/tile), IT=2 unroll, zero shuffles.
#ifdef TF_FQ2_CTL_MUTATE_IN
#define TF_FQ2_X_QUAL device float*
#else
#define TF_FQ2_X_QUAL const device float*
#endif
template <uint CODE, uint ROWS, bool SPLIT_K1>
inline void tf_fq2_gemv_noshuf_impl(const device uint* W, const device float* S,
                                    TF_FQ2_X_QUAL X, device uchar* Y, device float* P,
                                    constant TfFitq2GemvArgs& a, uint sg, uint lane, uint2 tg) {
  using M = TfFitq2Meta<CODE>;
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u, n_tile = tg.x * 8u + sg * 2u + (lane >> 4u);
  if (n_tile >= n_tiles || a.rows == 0u) return;
  const uint r = lane & 15u, prev_r = (r - 1u) & 15u;
  const uint split_k = SPLIT_K1 ? 1u : max(1u, a.split_k), sk = SPLIT_K1 ? 0u : tg.y;
  const uint k_stride = n_tiles * M::W, tk_per = SPLIT_K1 ? k_tiles : ((k_tiles + split_k - 1u) / split_k);
  const uint tk0 = min(k_tiles, sk * tk_per), tk1 = SPLIT_K1 ? k_tiles : min(k_tiles, tk0 + tk_per);
  const float centre = float(M::centre256) * (1.0f / 256.0f), unit = as_type<float>(M::unit_bits);
  const device uint* base_w = W + ulong(n_tile) * M::W;
  const uint f_idx = (M::f_bits == 1u) ? (16u + (r >> 1u)) : (16u + r), f_sh = (M::f_bits == 1u) ? ((r & 1u) * 4u) : 0u;
  const uint col = (n_tile << 4u) + r;
  const float sr = unit * S[col];
  const bool al = ((ulong(W) & 15ul) == 0ul) && ((ulong(X) & 15ul) == 0ul) && ((a.k & 3u) == 0u);
  float acc[ROWS], xs[ROWS];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) { acc[m] = 0.0f; xs[m] = 0.0f; }
  uint tk = tk0;
  if (al) {
    for (; tk + 2u <= tk1; tk += 2u) {
      float4 q0[2], q1[2], q2[2], q3[2];
      tf_fq2_dec_row_f4<CODE, true>(base_w + ulong(tk) * k_stride, r, prev_r, f_idx, f_sh, q0[0], q1[0], q2[0], q3[0]);
      tf_fq2_dec_row_f4<CODE, true>(base_w + ulong(tk + 1u) * k_stride, r, prev_r, f_idx, f_sh, q0[1], q1[1], q2[1], q3[1]);
#pragma clang loop unroll(full)
      for (uint i = 0u; i < 2u; ++i) {
        const uint ko = (tk + i) << 4u;
#pragma clang loop unroll(full)
        for (uint m = 0u; m < ROWS; ++m)
          tf_fq2_acc_f16_al(X + ulong(min(m, a.rows - 1u)) * a.k + ko, q0[i], q1[i], q2[i], q3[i], acc[m], xs[m]);
      }
    }
  }
  for (; tk < tk1; ++tk) {
    float4 q0, q1, q2, q3;
    tf_fq2_dec_row_f4<CODE, false>(base_w + ulong(tk) * k_stride, r, prev_r, f_idx, f_sh, q0, q1, q2, q3);
    const uint ko = tk << 4u;
#pragma clang loop unroll(full)
    for (uint m = 0u; m < ROWS; ++m)
      tf_fq2_acc_f16(X + ulong(min(m, a.rows - 1u)) * a.k + ko, q0, q1, q2, q3, acc[m], xs[m]);
  }
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) {
    if (m < a.rows) {
#ifdef TF_FQ2_CTL_MUTATE_IN
      if (col == 0u && m == 0u) X[0] = as_type<float>(as_type<uint>(X[0]) ^ 1u);
#endif
      const float v = (acc[m] - centre * xs[m]) * sr;
      if (SPLIT_K1 || split_k == 1u) tf_fq2_store_y(Y, ulong(m) * a.n + col, v, a.out_f32);
      else P[(ulong(sk) * a.rows + m) * a.n + col] = v;
    }
  }
}

// Winning M=2/4 GEMV: 4 rows/lane (uint4 loads, 4 lanes/tile, 8 tiles/SG sharing X).
template <uint CODE, uint ROWS>
inline void tf_fq2_gemv_4rpl_impl(const device uint* W, const device float* S,
                                  const device float* X, device uchar* Y, device float* P,
                                  constant TfFitq2GemvArgs& a, uint sg, uint lane, uint2 tg) {
  using M = TfFitq2Meta<CODE>;
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  if (a.rows == 0u) return;
  const uint nt_local = lane >> 2u, g = lane & 3u, n_tile = tg.x * 32u + sg * 8u + nt_local;
  const bool valid = n_tile < n_tiles;
  const uint split_k = max(1u, a.split_k), sk = tg.y, k_stride = n_tiles * M::W;
  const uint tk_per = (k_tiles + split_k - 1u) / split_k;
  const uint tk0 = min(k_tiles, sk * tk_per), tk1 = min(k_tiles, tk0 + tk_per);
  const float centre = float(M::centre256) * (1.0f / 256.0f), unit = as_type<float>(M::unit_bits);
  const uint prev_l = (nt_local << 2u) | ((g - 1u) & 3u);
  const device uint* base_w = W + ulong(valid ? n_tile : 0u) * M::W;
  const bool w_al = ((ulong(W) & 15ul) == 0ul) && ((M::W & 3u) == 0u);
  const bool x_al = ((ulong(X) & 15ul) == 0ul) && ((a.k & 3u) == 0u);
  float acc[ROWS][4], xs[ROWS];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) {
    acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f; xs[m] = 0.0f;
  }
  for (uint tk = tk0; tk < tk1; ++tk) {
    const device uint* tile = base_w + ulong(tk) * k_stride;
    const uint4 cw = valid ? (w_al ? *reinterpret_cast<const device uint4*>(tile + g * 4u)
                                   : tf_fq2_ld_u4(tile + g * 4u)) : uint4(0u);
    uint4 fw = uint4(0u);
    if (valid && M::f_bits == 2u) {
      const device uint* fp = tile + 16u + g * 4u;
      fw = w_al ? *reinterpret_cast<const device uint4*>(fp) : tf_fq2_ld_u4(fp);
    } else if (valid && M::f_bits == 1u) {
      const device uint* fp = tile + 16u + g * 2u;
      const uint2 f2 = w_al ? *reinterpret_cast<const device uint2*>(fp) : tf_fq2_ld_u2(fp);
      fw = uint4(f2.x & 0x0F0F0F0Fu, (f2.x >> 4u) & 0x0F0F0F0Fu, f2.y & 0x0F0F0F0Fu, (f2.y >> 4u) & 0x0F0F0F0Fu);
    }
    const uint prev_w = simd_shuffle(cw.w, ushort(prev_l));
    float4 x0[ROWS], x1[ROWS], x2[ROWS], x3[ROWS];
#pragma clang loop unroll(full)
    for (uint m = 0u; m < ROWS; ++m) {
      const device float* xr = X + ulong(min(m, a.rows - 1u)) * a.k + (tk << 4u);
      if (x_al) {
        const device float4* f4 = reinterpret_cast<const device float4*>(xr);
        x0[m] = f4[0]; x1[m] = f4[1]; x2[m] = f4[2]; x3[m] = f4[3];
      } else {
        x0[m] = tf_fq2_ld_f4(xr); x1[m] = tf_fq2_ld_f4(xr + 4u);
        x2[m] = tf_fq2_ld_f4(xr + 8u); x3[m] = tf_fq2_ld_f4(xr + 12u);
      }
      xs[m] += tf_fq2_sum16(x0[m], x1[m], x2[m], x3[m]);
    }
    const uint ca[4] = {cw.x, cw.y, cw.z, cw.w}, pa[4] = {prev_w, cw.x, cw.y, cw.z}, fa[4] = {fw.x, fw.y, fw.z, fw.w};
#pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) {
      const uint hi = ca[rr], lo = pa[rr], fword = fa[rr];
      const uint s0 = (hi >> 24u) | (lo << 8u), s1 = (hi >> 16u) | (lo << 16u), s2 = (hi >> 8u) | (lo << 24u), s3 = hi;
      uint q0 = tf_fq2_nib(s0 * TF_FQ2_K0[0]), q1 = tf_fq2_nib(s1 * TF_FQ2_K0[1]);
      uint q2 = tf_fq2_nib(s2 * TF_FQ2_K0[2]), q3 = tf_fq2_nib(s3 * TF_FQ2_K0[3]);
      if (M::fam == TF_FQ2_Q3) {
        q0 += (s0 * TF_FQ2_K1[0]) & 0x0F0F0F0Fu; q1 += (s1 * TF_FQ2_K1[1]) & 0x0F0F0F0Fu;
        q2 += (s2 * TF_FQ2_K1[2]) & 0x0F0F0F0Fu; q3 += (s3 * TF_FQ2_K1[3]) & 0x0F0F0F0Fu;
      }
      if (M::f_bits == 2u) {
        q0 += 4u * (fword & 0x03030303u); q1 += 4u * ((fword >> 2u) & 0x03030303u);
        q2 += 4u * ((fword >> 4u) & 0x03030303u); q3 += 4u * ((fword >> 6u) & 0x03030303u);
      } else if (M::f_bits == 1u) {
        q0 += 8u * (fword & 0x01010101u); q1 += 8u * ((fword >> 1u) & 0x01010101u);
        q2 += 8u * ((fword >> 2u) & 0x01010101u); q3 += 8u * ((fword >> 3u) & 0x01010101u);
      }
      const float4 f0 = tf_fq2_u8_f4(q0), f1 = tf_fq2_u8_f4(q1), f2 = tf_fq2_u8_f4(q2), f3 = tf_fq2_u8_f4(q3);
#pragma clang loop unroll(full)
      for (uint m = 0u; m < ROWS; ++m)
        acc[m][rr] = tf_fq2_acc_k(acc[m][rr], tf_fq2_dot16(f0, f1, f2, f3, x0[m], x1[m], x2[m], x3[m]));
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
          const float v = (acc[m][rr] - centre * xs[m]) * sr;
          if (split_k == 1u) tf_fq2_store_y(Y, ulong(m) * a.n + col, v, a.out_f32);
          else P[(ulong(sk) * a.rows + m) * a.n + col] = v;
        }
      }
    }
  }
}

// Generic runtime-code GEMV covering all 15 FITQ 2.0 codes (fq0p5..fq6).
template <uint ROWS>
inline void tf_fq2_gemv_gen_impl(const device uint* W, const device float* S,
                                 const device float* X, device uchar* Y, device float* P,
                                 constant TfFitq2GemvArgs& a, uint sg, uint lane, uint2 tg) {
  if (a.code >= 15u || a.rows == 0u) return;
  const TfFitq2Spec s = TF_FQ2_SPECS[a.code];
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u, n_tile = tg.x * 8u + sg * 2u + (lane >> 4u);
  if (n_tile >= n_tiles) return;
  const uint r = lane & 15u, split_k = max(1u, a.split_k), sk = tg.y, k_stride = n_tiles * s.W;
  const uint tk_per = (k_tiles + split_k - 1u) / split_k;
  const uint tk0 = min(k_tiles, sk * tk_per), tk1 = min(k_tiles, tk0 + tk_per);
  const float centre = float(s.centre256) * (1.0f / 256.0f), unit = as_type<float>(s.unit_bits);
  const device uint* base_w = W + ulong(n_tile) * s.W;
  float acc[ROWS], xs[ROWS];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) { acc[m] = 0.0f; xs[m] = 0.0f; }
  for (uint tk = tk0; tk < tk1; ++tk) {
    const uint4 q = tf_fq2_step_dyn_row(base_w + ulong(tk) * k_stride, s, r);
    const float4 f0 = tf_fq2_u8_f4(q.x), f1 = tf_fq2_u8_f4(q.y), f2 = tf_fq2_u8_f4(q.z), f3 = tf_fq2_u8_f4(q.w);
    const uint ko = tk << 4u;
#pragma clang loop unroll(full)
    for (uint m = 0u; m < ROWS; ++m)
      tf_fq2_acc_f16(X + ulong(min(m, a.rows - 1u)) * a.k + ko, f0, f1, f2, f3, acc[m], xs[m]);
  }
  const uint col = (n_tile << 4u) + r;
  const float sr = unit * S[col];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) {
    if (m < a.rows) {
      const float v = (acc[m] - centre * xs[m]) * sr;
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
  const uint split_k = max(1u, a.split_k), sk = tg.y, ch_per = ((a.k >> 4u) + split_k - 1u) / split_k;
  const uint c0 = (sk * ch_per) << 4u, c1 = min(a.k, ((sk + 1u) * ch_per) << 4u);
  const device uchar* wr = W + ulong(row) * a.k;
  const bool al = ((ulong(W) & 15ul) == 0ul) && ((ulong(X) & 15ul) == 0ul) && ((a.k & 15u) == 0u);
  float acc[ROWS], xs[ROWS];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) { acc[m] = 0.0f; xs[m] = 0.0f; }
  for (uint c = c0 + lane * 16u; c < c1; c += 512u) {
    const uint4 w4 = al ? *reinterpret_cast<const device uint4*>(wr + c) : tf_fq2_ld_b16(wr + c);
    const float4 q0 = tf_fq2_u8_f4(w4.x), q1 = tf_fq2_u8_f4(w4.y), q2 = tf_fq2_u8_f4(w4.z), q3 = tf_fq2_u8_f4(w4.w);
#pragma clang loop unroll(full)
    for (uint m = 0u; m < ROWS; ++m) {
      const device float* xr = X + ulong(min(m, a.rows - 1u)) * a.k + c;
      if (al) tf_fq2_acc_f16_al(xr, q0, q1, q2, q3, acc[m], xs[m]);
      else tf_fq2_acc_f16(xr, q0, q1, q2, q3, acc[m], xs[m]);
    }
  }
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) {
    const float sa = tf_fq2_simd_sum32(acc[m]), sx = tf_fq2_simd_sum32(xs[m]);
    if (lane == 0u && m < a.rows) {
      const float v = (sa - 128.0f * sx) * S[row];
      if (split_k == 1u) tf_fq2_store_y(Y, ulong(m) * a.n + row, v, a.out_f32);
      else P[(ulong(sk) * a.rows + m) * a.n + row] = v;
    }
  }
}

#define TF_FQ2_G1_SIG const device uint* W [[buffer(0)]], const device float* S [[buffer(1)]], \
  TF_FQ2_X_QUAL X [[buffer(2)]], device uchar* Y [[buffer(3)]], device float* P [[buffer(4)]], \
  constant TfFitq2GemvArgs& a [[buffer(5)]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]
#define TF_FQ2_P8_SIG const device uchar* W [[buffer(0)]], const device float* S [[buffer(1)]], \
  const device float* X [[buffer(2)]], device uchar* Y [[buffer(3)]], device float* P [[buffer(4)]], \
  constant TfFitq2GemvArgs& a [[buffer(5)]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]
#define TF_FQ2_K [[kernel, max_total_threads_per_threadgroup(128)]]
#define TF_FQ2_C4(C, R, ...) tf_fq2_gemv_4rpl_impl<C, R>(__VA_ARGS__)
#define TF_FQ2_CN(C, R, ...) tf_fq2_gemv_noshuf_impl<C, R, false>(__VA_ARGS__)
#define TF_FQ2_DEF_FAST(NAME, CODE, R24) \
  TF_FQ2_K void tf_fitq2_gemv_bw_##NAME##_1(TF_FQ2_G1_SIG) { TF_FQ2_CN(CODE, 1u, W, S, X, Y, P, a, sg, lane, tg); } \
  TF_FQ2_K void tf_fitq2_gemv_bw_##NAME##_1_sk1(TF_FQ2_G1_SIG) { tf_fq2_gemv_noshuf_impl<CODE, 1u, true>(W, S, X, Y, P, a, sg, lane, tg); } \
  TF_FQ2_K void tf_fitq2_gemv_bw_##NAME##_2(TF_FQ2_G1_SIG) { R24(CODE, 2u, W, S, X, Y, P, a, sg, lane, tg); } \
  TF_FQ2_K void tf_fitq2_gemv_bw_##NAME##_4(TF_FQ2_G1_SIG) { R24(CODE, 4u, W, S, X, Y, P, a, sg, lane, tg); }
TF_FQ2_DEF_FAST(fq2, 6u, TF_FQ2_C4)
TF_FQ2_DEF_FAST(fq3, 8u, TF_FQ2_C4)
TF_FQ2_DEF_FAST(fq3p5, 9u, TF_FQ2_CN)
TF_FQ2_DEF_FAST(fq4, 10u, TF_FQ2_C4)
#define TF_FQ2_DEF_NS56(NAME, CODE) \
  TF_FQ2_K void tf_fitq2_gemv_bw_##NAME##_1(TF_FQ2_G1_SIG) { TF_FQ2_CN(CODE, 1u, W, S, X, Y, P, a, sg, lane, tg); } \
  TF_FQ2_K void tf_fitq2_gemv_bw_##NAME##_4(TF_FQ2_G1_SIG) { TF_FQ2_CN(CODE, 4u, W, S, X, Y, P, a, sg, lane, tg); }
TF_FQ2_DEF_NS56(fq5, 12u)
TF_FQ2_DEF_NS56(fq6, 14u)
TF_FQ2_K void tf_fitq2_gemv_bw_gen_1(TF_FQ2_G1_SIG) { tf_fq2_gemv_gen_impl<1u>(W, S, X, Y, P, a, sg, lane, tg); }
TF_FQ2_K void tf_fitq2_gemv_bw_gen_4(TF_FQ2_G1_SIG) { tf_fq2_gemv_gen_impl<4u>(W, S, X, Y, P, a, sg, lane, tg); }
TF_FQ2_K void tf_fitq2_gemv_plain8_1(TF_FQ2_P8_SIG) { tf_fq2_gemv_plain8_impl<1u>(W, S, X, Y, P, a, sg, lane, tg); }
TF_FQ2_K void tf_fitq2_gemv_plain8_2(TF_FQ2_P8_SIG) { tf_fq2_gemv_plain8_impl<2u>(W, S, X, Y, P, a, sg, lane, tg); }
TF_FQ2_K void tf_fitq2_gemv_plain8_4(TF_FQ2_P8_SIG) { tf_fq2_gemv_plain8_impl<4u>(W, S, X, Y, P, a, sg, lane, tg); }
#undef TF_FQ2_G1_SIG
#undef TF_FQ2_P8_SIG
#undef TF_FQ2_K
#undef TF_FQ2_C4
#undef TF_FQ2_CN
#undef TF_FQ2_DEF_FAST
#undef TF_FQ2_DEF_NS56
#undef TF_FQ2_X_QUAL
#endif
