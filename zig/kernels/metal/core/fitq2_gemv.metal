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
inline float tf_fq2_dot16(float4 q0, float4 q1, float4 q2, float4 q3, float4 x0, float4 x1, float4 x2, float4 x3) {
  return (tf_fq2_dot4(q0, x0) + tf_fq2_dot4(q1, x1)) + (tf_fq2_dot4(q2, x2) + tf_fq2_dot4(q3, x3));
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

// Canonical left-to-right split-K sum (8/4/2/1 load lookahead) for P[split_k, rows, n] -> Y.
inline float tf_fq2_sum_sk(const device float* p, ulong stride, uint sks) {
  float s = 0.0f;
  uint sk = 0u;
  for (; sk + 7u < sks; sk += 8u) {
    const float v0 = p[ulong(sk) * stride], v1 = p[ulong(sk + 1u) * stride];
    const float v2 = p[ulong(sk + 2u) * stride], v3 = p[ulong(sk + 3u) * stride];
    const float v4 = p[ulong(sk + 4u) * stride], v5 = p[ulong(sk + 5u) * stride];
    const float v6 = p[ulong(sk + 6u) * stride], v7 = p[ulong(sk + 7u) * stride];
    s = (((((((s + v0) + v1) + v2) + v3) + v4) + v5) + v6) + v7;
  }
  if (sk + 3u < sks) {
    const float v0 = p[ulong(sk) * stride], v1 = p[ulong(sk + 1u) * stride];
    const float v2 = p[ulong(sk + 2u) * stride], v3 = p[ulong(sk + 3u) * stride];
    s = (((s + v0) + v1) + v2) + v3; sk += 4u;
  }
  if (sk + 1u < sks) {
    const float v0 = p[ulong(sk) * stride], v1 = p[ulong(sk + 1u) * stride];
    s = (s + v0) + v1; sk += 2u;
  }
  if (sk < sks) s += p[ulong(sk) * stride];
  return s;
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_gemv_reduce_sk(const device float* P [[buffer(0)]], device uchar* Y [[buffer(1)]],
                             constant TfFitq2GemvArgs& a [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
  const uint total = a.rows * a.n;
  if (gid >= total) return;
  tf_fq2_store_y(Y, ulong(gid), tf_fq2_sum_sk(P + gid, ulong(total), max(1u, a.split_k)), a.out_f32);
}

// Fused split-K reducer + rot_out=128 FWHT + out_signs (1 TG/128-block, 4 SGs, 512B TG mem).
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_gemv_reduce_sk_rot128(const device float* P [[buffer(0)]], const device uint* out_signs [[buffer(1)]],
    device uchar* Y [[buffer(2)]], constant TfFitq2GemvArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup float sm[128];
  const uint n_blocks = a.n >> 7u, blk = tg;
  const bool valid = (n_blocks > 0u) && (blk < a.rows * n_blocks);
  const uint row = valid ? (blk / n_blocks) : 0u, base = valid ? ((blk % n_blocks) << 7u) : 0u;
  const uint col = base + sg * 32u + lane;
  float v = valid ? tf_fq2_sum_sk(P + ulong(row) * a.n + col, ulong(a.rows) * a.n, max(1u, a.split_k)) : 0.0f;
  for (uint d = 1u; d < 32u; d <<= 1u) {
    const float peer = simd_shuffle_xor(v, ushort(d));
    v = (lane & d) ? (peer - v) : (v + peer);
  }
  sm[sg * 32u + lane] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!valid) return;
  const float x0 = sm[lane], x1 = sm[32u + lane], x2 = sm[64u + lane], x3 = sm[96u + lane];
  const float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
  const float fw = (sg == 0u) ? (a0 + a2) : (sg == 1u) ? (a1 + a3) : (sg == 2u) ? (a0 - a2) : (a1 - a3);
  float out_v = fw * 0.08838834764831845f;
  if (a.has_out_signs != 0u && ((tf_fq2_rd_u32(out_signs, col >> 5u) >> (col & 31u)) & 1u) != 0u)
    out_v = -out_v;
  tf_fq2_store_y(Y, ulong(row) * a.n + col, out_v, a.out_f32);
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

// Zero-branch fq5 3-bit fine unpackers (2 rows share 3 fine words).
inline void tf_fq2_fq5_fine_even(uint w0, uint w1, thread uint& f0, thread uint& f1, thread uint& f2, thread uint& f3) {
  f0 = w0 & 0x07070707u; f1 = (w0 >> 3u) & 0x07070707u;
  f2 = w1 & 0x07070707u; f3 = (w1 >> 3u) & 0x07070707u;
}
inline void tf_fq2_fq5_fine_odd(uint w0, uint w1, uint w2, thread uint& f0, thread uint& f1, thread uint& f2, thread uint& f3) {
  f0 = w2 & 0x07070707u; f1 = (w2 >> 3u) & 0x07070707u;
  f2 = ((w0 >> 6u) & 0x03030303u) | ((w1 >> 4u) & 0x04040404u);
  f3 = ((w1 >> 7u) & 0x01010101u) | ((w2 >> 5u) & 0x06060606u);
}

template <uint CODE>
inline void tf_fq2_dec_c8(uint hi, uint lo, uint f0, uint f1, uint f2, uint f3, thread uint& q0, thread uint& q1, thread uint& q2, thread uint& q3) {
  using M = TfFitq2Meta<CODE>;
  const uint s0 = (hi >> 24u) | (lo << 8u), s1 = (hi >> 16u) | (lo << 16u);
  const uint s2 = (hi >> 8u) | (lo << 24u), s3 = hi;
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
  if (M::f_bits != 0u) {
    q0 += M::delta * f0; q1 += M::delta * f1; q2 += M::delta * f2; q3 += M::delta * f3;
  }
}

template <uint CODE>
inline void tf_fq2_ns_load(const device uint* t, uint r, uint prev_r, uint w3, uint p3, uint pp3,
                           uint sh3, uint f1_idx, uint f1_sh, uint gf5, bool odd5, uint f4_idx,
                           thread uint& hi, thread uint& lo, thread uint& pp,
                           thread uint& fa, thread uint& fb, thread uint& fc) {
  using M = TfFitq2Meta<CODE>;
  pp = 0u; fa = 0u; fb = 0u; fc = 0u;
  if (CODE == 9u) {
    hi = t[w3]; lo = t[p3]; pp = (sh3 == 24u) ? t[pp3] : 0u; fa = t[12u + r];
  } else {
    hi = t[r]; lo = t[prev_r];
    if (M::f_bits == 1u) fa = t[f1_idx] >> f1_sh;
    else if (M::f_bits == 2u) fa = t[16u + r];
    else if (M::f_bits == 3u) { fa = t[16u + gf5]; fb = t[17u + gf5]; fc = odd5 ? t[18u + gf5] : 0u; }
    else if (M::f_bits == 4u) {
      const uint2 fw2 = *reinterpret_cast<const device uint2*>(t + f4_idx);
      fa = fw2.x; fb = fw2.y;
    }
  }
}

template <uint CODE>
inline void tf_fq2_ns_decode(uint hi, uint lo, uint pp, uint fa, uint fb, uint fc, uint sh3,
                             bool odd5, thread float4& q0, thread float4& q1,
                             thread float4& q2, thread float4& q3) {
  using M = TfFitq2Meta<CODE>;
  uint u0, u1, u2, u3;
  if (CODE == 9u) {
    const ulong comb = (ulong(lo) << 32u) | ulong(hi);
    const uint s0h = (sh3 == 24u) ? (pp << 22u) : 0u;
    const uint s0 = (uint(comb >> (sh3 + 18u)) | s0h) & 0xFFFFFFu, s1 = uint(comb >> (sh3 + 12u)) & 0xFFFFFFu;
    const uint s2 = uint(comb >> (sh3 + 6u)) & 0xFFFFFFu, s3 = uint(comb >> sh3) & 0xFFFFFFu;
    u0 = tf_fq2_nib(s0 * TF_FQ2_K0[0]) + ((fa << 2u) & 0x0C0C0C0Cu); u1 = tf_fq2_nib(s1 * TF_FQ2_K0[1]) + (fa & 0x0C0C0C0Cu);
    u2 = tf_fq2_nib(s2 * TF_FQ2_K0[2]) + ((fa >> 2u) & 0x0C0C0C0Cu); u3 = tf_fq2_nib(s3 * TF_FQ2_K0[3]) + ((fa >> 4u) & 0x0C0C0C0Cu);
  } else {
    uint f0 = 0u, f1 = 0u, f2 = 0u, f3 = 0u;
    if (M::f_bits == 1u) {
      f0 = fa & 0x01010101u; f1 = (fa >> 1u) & 0x01010101u; f2 = (fa >> 2u) & 0x01010101u; f3 = (fa >> 3u) & 0x01010101u;
    } else if (M::f_bits == 2u) {
      f0 = fa & 0x03030303u; f1 = (fa >> 2u) & 0x03030303u; f2 = (fa >> 4u) & 0x03030303u; f3 = (fa >> 6u) & 0x03030303u;
    } else if (M::f_bits == 3u) {
      if (!odd5) tf_fq2_fq5_fine_even(fa, fb, f0, f1, f2, f3); else tf_fq2_fq5_fine_odd(fa, fb, fc, f0, f1, f2, f3);
    } else if (M::f_bits == 4u) {
      f0 = fa & 0x0F0F0F0Fu; f1 = (fa >> 4u) & 0x0F0F0F0Fu; f2 = fb & 0x0F0F0F0Fu; f3 = (fb >> 4u) & 0x0F0F0F0Fu;
    }
    tf_fq2_dec_c8<CODE>(hi, lo, f0, f1, f2, f3, u0, u1, u2, u3);
  }
  q0 = tf_fq2_u8_f4(u0); q1 = tf_fq2_u8_f4(u1); q2 = tf_fq2_u8_f4(u2); q3 = tf_fq2_u8_f4(u3);
}

#ifdef TF_FQ2_CTL_MUTATE_IN
#define TF_FQ2_X_QUAL device float*
#else
#define TF_FQ2_X_QUAL const device float*
#endif

// Apex noshuf + 1-step software prefetch + streaming-X GEMV (1 row/lane, 2 N-tiles/SG).
template <uint CODE, uint ROWS, uint SGS>
inline void tf_fq2_gemv_ns_pref_impl(const device uint* W, const device float* S, TF_FQ2_X_QUAL X,
    device uchar* Y, device float* P, constant TfFitq2GemvArgs& a, uint sg, uint lane, uint2 tg) {
  using M = TfFitq2Meta<CODE>;
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  const uint n_tile = tg.x * (2u * SGS) + sg * 2u + (lane >> 4u);
  if (n_tile >= n_tiles || a.rows == 0u) return;
  const uint r = lane & 15u, prev_r = (r - 1u) & 15u;
  const uint split_k = max(1u, a.split_k), sk = tg.y, k_stride = n_tiles * M::W;
  const uint tk_per = (k_tiles + split_k - 1u) / split_k;
  const uint tk0 = min(k_tiles, sk * tk_per), tk1 = min(k_tiles, tk0 + tk_per);
  const float centre = float(M::centre256) * (1.0f / 256.0f), unit = as_type<float>(M::unit_bits);
  const device uint* base_w = W + ulong(n_tile) * M::W;
  const uint w3 = (3u * r + 2u) >> 2u, p3 = (w3 == 0u) ? 11u : (w3 - 1u);
  const uint pp3 = (p3 == 0u) ? 11u : (p3 - 1u), sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
  const uint f1_idx = 16u + (r >> 1u), f1_sh = (r & 1u) * 4u;
  const uint gf5 = 3u * (r >> 1u), f4_idx = 16u + (r << 1u);
  const bool odd5 = (r & 1u) != 0u;
  const bool al = ((ulong(W) & 15ul) == 0ul) && ((ulong(X) & 15ul) == 0ul) && ((a.k & 3u) == 0u);
  float acc[ROWS], xs[ROWS];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) { acc[m] = 0.0f; xs[m] = 0.0f; }
  if (al && tk0 < tk1) {
    uint hi, lo, pp, fa, fb, fc;
    tf_fq2_ns_load<CODE>(base_w + ulong(tk0) * k_stride, r, prev_r, w3, p3, pp3, sh3,
                         f1_idx, f1_sh, gf5, odd5, f4_idx, hi, lo, pp, fa, fb, fc);
    for (uint tk = tk0; tk < tk1; ++tk) {
      uint nhi = 0u, nlo = 0u, npp = 0u, nfa = 0u, nfb = 0u, nfc = 0u;
      if (tk + 1u < tk1) {
        tf_fq2_ns_load<CODE>(base_w + ulong(tk + 1u) * k_stride, r, prev_r, w3, p3, pp3, sh3,
                             f1_idx, f1_sh, gf5, odd5, f4_idx, nhi, nlo, npp, nfa, nfb, nfc);
      }
      float4 q0, q1, q2, q3;
      tf_fq2_ns_decode<CODE>(hi, lo, pp, fa, fb, fc, sh3, odd5, q0, q1, q2, q3);
      const uint ko = tk << 4u;
#pragma clang loop unroll(full)
      for (uint m = 0u; m < ROWS; ++m)
        tf_fq2_acc_f16_al(X + ulong(min(m, a.rows - 1u)) * a.k + ko, q0, q1, q2, q3, acc[m], xs[m]);
      hi = nhi; lo = nlo; pp = npp; fa = nfa; fb = nfb; fc = nfc;
    }
  } else {
    for (uint tk = tk0; tk < tk1; ++tk) {
      const uint4 q = tf_fq2_step_dyn_row(base_w + ulong(tk) * k_stride, TF_FQ2_SPECS[CODE], r);
      const float4 q0 = tf_fq2_u8_f4(q.x), q1 = tf_fq2_u8_f4(q.y);
      const float4 q2 = tf_fq2_u8_f4(q.z), q3 = tf_fq2_u8_f4(q.w);
      const uint ko = tk << 4u;
#pragma clang loop unroll(full)
      for (uint m = 0u; m < ROWS; ++m)
        tf_fq2_acc_f16(X + ulong(min(m, a.rows - 1u)) * a.k + ko, q0, q1, q2, q3, acc[m], xs[m]);
    }
  }
  const uint col = (n_tile << 4u) + r;
  const float sr = unit * S[col];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) {
    if (m < a.rows) {
#ifdef TF_FQ2_CTL_MUTATE_IN
      if (col == 0u && m == 0u) X[0] = as_type<float>(as_type<uint>(X[0]) ^ 1u);
#endif
      const float v = (acc[m] - centre * xs[m]) * sr;
      if (split_k == 1u) tf_fq2_store_y(Y, ulong(m) * a.n + col, v, a.out_f32);
      else P[(ulong(sk) * a.rows + m) * a.n + col] = v;
    }
  }
}

// Preserved IT=2 noshuf M=1 specialization for fq3 and large-N fq4.
template <uint CODE, bool SPLIT_K1>
inline void tf_fq2_gemv_it2_impl(const device uint* W, const device float* S,
                                 TF_FQ2_X_QUAL X, device uchar* Y, device float* P,
                                 constant TfFitq2GemvArgs& a, uint sg, uint lane, uint2 tg) {
  using M = TfFitq2Meta<CODE>;
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  const uint n_tile = tg.x * 8u + sg * 2u + (lane >> 4u);
  if (n_tile >= n_tiles || a.rows == 0u) return;
  const uint r = lane & 15u, prev_r = (r - 1u) & 15u;
  const uint split_k = SPLIT_K1 ? 1u : max(1u, a.split_k), sk = SPLIT_K1 ? 0u : tg.y;
  const uint k_stride = n_tiles * M::W, tk_per = SPLIT_K1 ? k_tiles : ((k_tiles + split_k - 1u) / split_k);
  const uint tk0 = min(k_tiles, sk * tk_per), tk1 = SPLIT_K1 ? k_tiles : min(k_tiles, tk0 + tk_per);
  const float centre = float(M::centre256) * (1.0f / 256.0f), unit = as_type<float>(M::unit_bits);
  const device uint* base_w = W + ulong(n_tile) * M::W;
  const uint f1_idx = 16u + (r >> 1u), f1_sh = (r & 1u) * 4u;
  const bool al = ((ulong(W) & 15ul) == 0ul) && ((ulong(X) & 15ul) == 0ul) && ((a.k & 3u) == 0u);
  float acc = 0.0f, xs = 0.0f;
  uint tk = tk0;
  if (al) {
    for (; tk + 2u <= tk1; tk += 2u) {
      float4 q0[2], q1[2], q2[2], q3[2];
#pragma clang loop unroll(full)
      for (uint i = 0u; i < 2u; ++i) {
        const device uint* t = base_w + ulong(tk + i) * k_stride;
        const uint fa = (M::f_bits == 1u) ? (t[f1_idx] >> f1_sh) : t[16u + r];
        tf_fq2_ns_decode<CODE>(t[r], t[prev_r], 0u, fa, 0u, 0u, 0u, false, q0[i], q1[i], q2[i], q3[i]);
      }
#pragma clang loop unroll(full)
      for (uint i = 0u; i < 2u; ++i)
        tf_fq2_acc_f16_al(X + ((tk + i) << 4u), q0[i], q1[i], q2[i], q3[i], acc, xs);
    }
  }
  for (; tk < tk1; ++tk) {
    const uint4 q = tf_fq2_step_dyn_row(base_w + ulong(tk) * k_stride, TF_FQ2_SPECS[CODE], r);
    tf_fq2_acc_f16(X + (tk << 4u), tf_fq2_u8_f4(q.x), tf_fq2_u8_f4(q.y),
                   tf_fq2_u8_f4(q.z), tf_fq2_u8_f4(q.w), acc, xs);
  }
  const uint col = (n_tile << 4u) + r;
#ifdef TF_FQ2_CTL_MUTATE_IN
  if (col == 0u) X[0] = as_type<float>(as_type<uint>(X[0]) ^ 1u);
#endif
  const float v = (acc - centre * xs) * (unit * S[col]);
  if (SPLIT_K1 || split_k == 1u) tf_fq2_store_y(Y, ulong(col), v, a.out_f32);
  else P[ulong(sk) * a.n + col] = v;
}

// 4-rows/lane X-sharing GEMV (uint4 loads, 4 lanes/tile, 8 tiles/SG) for fq2/fq3 M=2,4 and fq4 M=4.
template <uint CODE, uint ROWS>
inline void tf_fq2_gemv_4rpl_impl(const device uint* W, const device float* S, const device float* X,
    device uchar* Y, device float* P, constant TfFitq2GemvArgs& a, uint sg, uint lane, uint2 tg) {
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
    const uint4 cw = valid ? (w_al ? *reinterpret_cast<const device uint4*>(tile + g * 4u) : tf_fq2_ld_u4(tile + g * 4u)) : uint4(0u);
    uint4 fw = uint4(0u);
    if (valid && M::f_bits == 2u) {
      const device uint* fp = tile + 16u + g * 4u;
      fw = w_al ? *reinterpret_cast<const device uint4*>(fp) : tf_fq2_ld_u4(fp);
    } else if (valid && M::f_bits == 1u) {
      const uint2 f2 = w_al ? *reinterpret_cast<const device uint2*>(tile + 16u + g * 2u) : tf_fq2_ld_u2(tile + 16u + g * 2u);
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
    const uint ca[4] = {cw.x, cw.y, cw.z, cw.w}, pa[4] = {prev_w, cw.x, cw.y, cw.z};
    const uint fa[4] = {fw.x, fw.y, fw.z, fw.w};
#pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) {
      float4 f0, f1, f2, f3;
      tf_fq2_ns_decode<CODE>(ca[rr], pa[rr], 0u, fa[rr], 0u, 0u, 0u, false, f0, f1, f2, f3);
#pragma clang loop unroll(full)
      for (uint m = 0u; m < ROWS; ++m)
        acc[m][rr] = tf_fq2_acc_k(acc[m][rr], tf_fq2_dot16(f0, f1, f2, f3, x0[m], x1[m], x2[m], x3[m]));
    }
  }
  if (!valid) return;
#pragma clang loop unroll(full)
  for (uint rr = 0u; rr < 4u; ++rr) {
    const uint col = (n_tile << 4u) + g * 4u + rr;
    const float sr = unit * S[col];
#pragma clang loop unroll(full)
    for (uint m = 0u; m < ROWS; ++m) {
      if (m >= a.rows) continue;
      const float v = (acc[m][rr] - centre * xs[m]) * sr;
      if (split_k == 1u) tf_fq2_store_y(Y, ulong(m) * a.n + col, v, a.out_f32);
      else P[(ulong(sk) * a.rows + m) * a.n + col] = v;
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

// High-BW plain8 [N, K] u8 GEMV with 1-step prefetch (16B/lane = 512B/SG; w = s_row * (u - 128)).
template <uint ROWS>
inline void tf_fq2_gemv_plain8_impl(const device uchar* W, const device float* S, const device float* X,
    device uchar* Y, device float* P, constant TfFitq2GemvArgs& a, uint sg, uint lane, uint2 tg) {
  const uint row = tg.x * 4u + sg;
  if (row >= a.n || a.rows == 0u) return;
  const uint split_k = max(1u, a.split_k), sk = tg.y, ch_per = ((a.k >> 4u) + split_k - 1u) / split_k;
  const uint c0 = (sk * ch_per) << 4u, c1 = min(a.k, ((sk + 1u) * ch_per) << 4u);
  const device uchar* wr = W + ulong(row) * a.k;
  const bool al = ((ulong(W) & 15ul) == 0ul) && ((ulong(X) & 15ul) == 0ul) && ((a.k & 15u) == 0u);
  float acc[ROWS], xs[ROWS];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < ROWS; ++m) { acc[m] = 0.0f; xs[m] = 0.0f; }
  uint c = c0 + lane * 16u;
  if (c < c1) {
    uint4 w4 = al ? *reinterpret_cast<const device uint4*>(wr + c) : tf_fq2_ld_b16(wr + c);
    for (; c < c1; c += 512u) {
      uint4 nw = uint4(0u);
      if (c + 512u < c1)
        nw = al ? *reinterpret_cast<const device uint4*>(wr + c + 512u) : tf_fq2_ld_b16(wr + c + 512u);
      const float4 q0 = tf_fq2_u8_f4(w4.x), q1 = tf_fq2_u8_f4(w4.y), q2 = tf_fq2_u8_f4(w4.z), q3 = tf_fq2_u8_f4(w4.w);
#pragma clang loop unroll(full)
      for (uint m = 0u; m < ROWS; ++m) {
        const device float* xr = X + ulong(min(m, a.rows - 1u)) * a.k + c;
        if (al) tf_fq2_acc_f16_al(xr, q0, q1, q2, q3, acc[m], xs[m]);
        else tf_fq2_acc_f16(xr, q0, q1, q2, q3, acc[m], xs[m]);
      }
      w4 = nw;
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
#define TF_FQ2_K128 [[kernel, max_total_threads_per_threadgroup(128)]]
#define TF_FQ2_K64 [[kernel, max_total_threads_per_threadgroup(64)]]
#define TF_FQ2_K32 [[kernel, max_total_threads_per_threadgroup(32)]]
#define TF_FQ2_RNS(C, R) tf_fq2_gemv_ns_pref_impl<C, R, 4u>(W, S, X, Y, P, a, sg, lane, tg)
#define TF_FQ2_R4R(C, R) tf_fq2_gemv_4rpl_impl<C, R>(W, S, X, Y, P, a, sg, lane, tg)
#define TF_FQ2_DEF_APEX(NAME, CODE, R2, R4) \
  TF_FQ2_K32 void tf_fitq2_gemv_bw_##NAME##_1_sg1(TF_FQ2_G1_SIG) { tf_fq2_gemv_ns_pref_impl<CODE, 1u, 1u>(W, S, X, Y, P, a, sg, lane, tg); } \
  TF_FQ2_K64 void tf_fitq2_gemv_bw_##NAME##_1_sg2(TF_FQ2_G1_SIG) { tf_fq2_gemv_ns_pref_impl<CODE, 1u, 2u>(W, S, X, Y, P, a, sg, lane, tg); } \
  TF_FQ2_K128 void tf_fitq2_gemv_bw_##NAME##_1(TF_FQ2_G1_SIG) { TF_FQ2_RNS(CODE, 1u); } \
  TF_FQ2_K128 void tf_fitq2_gemv_bw_##NAME##_2(TF_FQ2_G1_SIG) { R2(CODE, 2u); } \
  TF_FQ2_K128 void tf_fitq2_gemv_bw_##NAME##_4(TF_FQ2_G1_SIG) { R4(CODE, 4u); }
#define TF_FQ2_DEF_IT2(NAME, CODE, R2, R4) \
  TF_FQ2_K128 void tf_fitq2_gemv_bw_##NAME##_1(TF_FQ2_G1_SIG) { tf_fq2_gemv_it2_impl<CODE, false>(W, S, X, Y, P, a, sg, lane, tg); } \
  TF_FQ2_K128 void tf_fitq2_gemv_bw_##NAME##_1_sk1(TF_FQ2_G1_SIG) { tf_fq2_gemv_it2_impl<CODE, true>(W, S, X, Y, P, a, sg, lane, tg); } \
  TF_FQ2_K32 void tf_fitq2_gemv_bw_##NAME##_1_sg1(TF_FQ2_G1_SIG) { tf_fq2_gemv_ns_pref_impl<CODE, 1u, 1u>(W, S, X, Y, P, a, sg, lane, tg); } \
  TF_FQ2_K128 void tf_fitq2_gemv_bw_##NAME##_2(TF_FQ2_G1_SIG) { R2(CODE, 2u); } \
  TF_FQ2_K128 void tf_fitq2_gemv_bw_##NAME##_4(TF_FQ2_G1_SIG) { R4(CODE, 4u); }
TF_FQ2_DEF_APEX(fq2, 6u, TF_FQ2_R4R, TF_FQ2_R4R)
TF_FQ2_DEF_IT2(fq3, 8u, TF_FQ2_R4R, TF_FQ2_R4R)
TF_FQ2_DEF_APEX(fq3p5, 9u, TF_FQ2_RNS, TF_FQ2_RNS)
TF_FQ2_DEF_IT2(fq4, 10u, TF_FQ2_RNS, TF_FQ2_R4R)
TF_FQ2_DEF_APEX(fq5, 12u, TF_FQ2_RNS, TF_FQ2_RNS)
TF_FQ2_DEF_APEX(fq6, 14u, TF_FQ2_RNS, TF_FQ2_RNS)
TF_FQ2_K128 void tf_fitq2_gemv_bw_gen_1(TF_FQ2_G1_SIG) { tf_fq2_gemv_gen_impl<1u>(W, S, X, Y, P, a, sg, lane, tg); }
TF_FQ2_K128 void tf_fitq2_gemv_bw_gen_4(TF_FQ2_G1_SIG) { tf_fq2_gemv_gen_impl<4u>(W, S, X, Y, P, a, sg, lane, tg); }
TF_FQ2_K128 void tf_fitq2_gemv_plain8_1(TF_FQ2_P8_SIG) { tf_fq2_gemv_plain8_impl<1u>(W, S, X, Y, P, a, sg, lane, tg); }
TF_FQ2_K128 void tf_fitq2_gemv_plain8_2(TF_FQ2_P8_SIG) { tf_fq2_gemv_plain8_impl<2u>(W, S, X, Y, P, a, sg, lane, tg); }
TF_FQ2_K128 void tf_fitq2_gemv_plain8_4(TF_FQ2_P8_SIG) { tf_fq2_gemv_plain8_impl<4u>(W, S, X, Y, P, a, sg, lane, tg); }
#undef TF_FQ2_G1_SIG
#undef TF_FQ2_P8_SIG
#undef TF_FQ2_K128
#undef TF_FQ2_K64
#undef TF_FQ2_K32
#undef TF_FQ2_DEF_APEX
#undef TF_FQ2_DEF_IT2
#undef TF_FQ2_RNS
#undef TF_FQ2_R4R
#undef TF_FQ2_X_QUAL
#endif
