// FITQ 2.0 exact FP32 grouped MoE GEMV & epilogues; assemble after fitq2_decode header.
#ifndef TF_FITQ2_MOE_GEMV_METAL
#define TF_FITQ2_MOE_GEMV_METAL
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

struct TfFitq2MoeExpertDesc { ulong w_off, s_off, sin_off, sout_off; uint slab_idx, pad; };
struct TfFitq2MoeArgs {
  uint n, k, rows, top_k, split_k, code, num_experts, has_in_signs;
  uint has_out_signs, out_f32, act_kind, per_slot_x;
  float clamp_scale, routed_scale;
  uint pad0, pad1;
  ulong w0_bytes, w1_bytes, s_bytes, sin_bytes, sout_bytes, x_bytes, y_bytes, p_bytes, out_bytes, wt_bytes;
  uint num_jobs, pad2;
};
struct TfFitq2MoeGroupedJob { uint expert_id, count, token_ids[4], out_slots[4]; };
inline bool tf_fq2_moe_span_ok(ulong off, ulong need, ulong limit) { return off <= limit && need <= limit - off; }

#ifdef TF_FQ2_MOE_CTL_MUTATE_IN
#define TF_FQ2_MOE_X_QUAL device float*
#else
#define TF_FQ2_MOE_X_QUAL const device float*
#endif

inline ushort tf_fq2_moe_f32_to_bf16(float f) {
  const uint u = as_type<uint>(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16u) | 0x40u);
  return ushort((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
inline void tf_fq2_moe_store_y(device uchar* y, ulong at, float v, uint out_f32) {
#ifdef TF_FQ2_MOE_CTL_FLUSH_NF
  if (!isfinite(v)) v = 0.0f;
#endif
#ifdef TF_FQ2_MOE_CTL_BAD_REPEAT
  if (at == 0ul) {
    const float prev = (out_f32 != 0u) ? reinterpret_cast<device float*>(y)[0]
                                       : float(reinterpret_cast<device ushort*>(y)[0]);
    v += (prev != 0.0f) ? 1.0f : 0.0f;
  }
#endif
  if (out_f32 != 0u) reinterpret_cast<device float*>(y)[at] = v;
  else reinterpret_cast<device ushort*>(y)[at] = tf_fq2_moe_f32_to_bf16(v);
}
inline float tf_fq2_moe_dot4(float4 q, float4 x) {
  return fma(q.w, x.w, fma(q.z, x.z, fma(q.y, x.y, q.x * x.x)));
}
inline float tf_fq2_moe_dot16(float4 q0, float4 q1, float4 q2, float4 q3,
                              float4 x0, float4 x1, float4 x2, float4 x3) {
  return (tf_fq2_moe_dot4(q0, x0) + tf_fq2_moe_dot4(q1, x1)) +
         (tf_fq2_moe_dot4(q2, x2) + tf_fq2_moe_dot4(q3, x3));
}
inline float tf_fq2_moe_sum16(float4 x0, float4 x1, float4 x2, float4 x3) {
  const float4 s4 = (x0 + x1) + (x2 + x3);
  return (s4.x + s4.y) + (s4.z + s4.w);
}
inline float tf_fq2_moe_acc_k(float acc, float dv) {
  const float next = acc + dv;
#ifdef TF_FQ2_MOE_CTL_F16_ACC
  return float(half(next));
#else
  return next;
#endif
}
inline float tf_fq2_moe_simd_sum32(float v) {
  for (uint d = 16u; d >= 1u; d >>= 1u) v += simd_shuffle_xor(v, ushort(d));
  return v;
}
inline void tf_fq2_moe_fwht128_sg(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d));
      v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
}
inline float4 tf_fq2_moe_u8_f4(uint q) { return float4(as_type<uchar4>(q)); }
inline float4 tf_fq2_moe_ld_f4(const device float* p) {
  return ((ulong(p) & 15ul) == 0ul) ? *reinterpret_cast<const device float4*>(p) : float4(p[0], p[1], p[2], p[3]);
}
inline uint4 tf_fq2_moe_ld_u4(const device uint* p) {
  return ((ulong(p) & 15ul) == 0ul) ? *reinterpret_cast<const device uint4*>(p)
      : uint4(tf_fq2_rd_u32(p, 0u), tf_fq2_rd_u32(p, 1u), tf_fq2_rd_u32(p, 2u), tf_fq2_rd_u32(p, 3u));
}
inline uint2 tf_fq2_moe_ld_u2(const device uint* p) {
  return ((ulong(p) & 7ul) == 0ul) ? *reinterpret_cast<const device uint2*>(p)
      : uint2(tf_fq2_rd_u32(p, 0u), tf_fq2_rd_u32(p, 1u));
}
inline uint4 tf_fq2_moe_ld_b16(const device uchar* p) {
  if ((ulong(p) & 15ul) == 0ul) return *reinterpret_cast<const device uint4*>(p);
  const device uint* u = reinterpret_cast<const device uint*>(p);
  return uint4(tf_fq2_rd_u32(u, 0u), tf_fq2_rd_u32(u, 1u), tf_fq2_rd_u32(u, 2u), tf_fq2_rd_u32(u, 3u));
}
template <bool ALGN>
inline void tf_fq2_moe_acc_f16(const device float* xr, float4 q0, float4 q1, float4 q2, float4 q3,
                               thread float& acc, thread float& xs) {
  const float4 x0 = ALGN ? reinterpret_cast<const device float4*>(xr)[0] : tf_fq2_moe_ld_f4(xr);
  const float4 x1 = ALGN ? reinterpret_cast<const device float4*>(xr)[1] : tf_fq2_moe_ld_f4(xr + 4u);
  const float4 x2 = ALGN ? reinterpret_cast<const device float4*>(xr)[2] : tf_fq2_moe_ld_f4(xr + 8u);
  const float4 x3 = ALGN ? reinterpret_cast<const device float4*>(xr)[3] : tf_fq2_moe_ld_f4(xr + 12u);
  acc = tf_fq2_moe_acc_k(acc, tf_fq2_moe_dot16(q0, q1, q2, q3, x0, x1, x2, x3));
  xs += tf_fq2_moe_sum16(x0, x1, x2, x3);
}
inline float tf_fq2_moe_cr2(float x, float cs) {
  if (isnan(x)) return x;
  if (!(x > 0.0f)) return 0.0f;
  const float c = cs * precise::tanh(x / cs);
  return c * c;
}
inline float tf_fq2_moe_silu(float x) {
  if (isnan(x) || x == INFINITY) return x;
  if (x == -INFINITY) return 0.0f;
  const float r = x / (1.0f + precise::exp(-x));
  const uint u = as_type<uint>(r);
  return ((u & 0x7F800000u) == 0u && (u & 0x007FFFFFu) != 0u) ? as_type<float>(u & 0x80000000u) : r;
}
inline const device uchar* tf_fq2_moe_slab(const device uchar* w0, const device uchar* w1,
                                           TfFitq2MoeExpertDesc d) { return ((d.slab_idx != 0u) ? w1 : w0) + d.w_off; }
inline void tf_fq2_moe_dec_ns_words(uint wp, uint ww, uint wpp, uint fw, uint sh3,
                                    thread uint& q0, thread uint& q1, thread uint& q2, thread uint& q3) {
  const ulong comb = (ulong(wp) << 32u) | ulong(ww);
  const uint s0 = (uint(comb >> (sh3 + 18u)) | ((sh3 == 24u) ? (wpp << 22u) : 0u)) & 0xFFFFFFu;
  const uint s1 = uint(comb >> (sh3 + 12u)) & 0xFFFFFFu;
  const uint s2 = uint(comb >> (sh3 + 6u)) & 0xFFFFFFu, s3 = uint(comb >> sh3) & 0xFFFFFFu;
  q0 = tf_fq2_nib(s0 * TF_FQ2_K0[0]) + ((fw << 2u) & 0x0C0C0C0Cu);
  q1 = tf_fq2_nib(s1 * TF_FQ2_K0[1]) + (fw & 0x0C0C0C0Cu);
  q2 = tf_fq2_nib(s2 * TF_FQ2_K0[2]) + ((fw >> 2u) & 0x0C0C0C0Cu);
  q3 = tf_fq2_nib(s3 * TF_FQ2_K0[3]) + ((fw >> 4u) & 0x0C0C0C0Cu);
}
inline void tf_fq2_moe_fq3p5_dec_rr(uint rr, uint pm, uint c0, uint c1, uint c2, uint fw,
                                    thread uint& q0, thread uint& q1, thread uint& q2, thread uint& q3) {
  uint s0, s1, s2, s3;
  if (rr == 0u) {
    s0 = ((pm << 6u) | (c0 >> 26u)) & 0xFFFFFFu; s1 = ((pm << 12u) | (c0 >> 20u)) & 0xFFFFFFu;
    s2 = ((pm << 18u) | (c0 >> 14u)) & 0xFFFFFFu; s3 = (c0 >> 8u) & 0xFFFFFFu;
  } else if (rr == 1u) {
    s0 = (c0 >> 2u) & 0xFFFFFFu; s1 = ((c0 << 4u) | (c1 >> 28u)) & 0xFFFFFFu;
    s2 = ((c0 << 10u) | (c1 >> 22u)) & 0xFFFFFFu; s3 = ((c0 << 16u) | (c1 >> 16u)) & 0xFFFFFFu;
  } else if (rr == 2u) {
    s0 = ((c0 << 22u) | (c1 >> 10u)) & 0xFFFFFFu; s1 = (c1 >> 4u) & 0xFFFFFFu;
    s2 = ((c1 << 2u) | (c2 >> 30u)) & 0xFFFFFFu; s3 = ((c1 << 8u) | (c2 >> 24u)) & 0xFFFFFFu;
  } else {
    s0 = ((c1 << 14u) | (c2 >> 18u)) & 0xFFFFFFu; s1 = ((c1 << 20u) | (c2 >> 12u)) & 0xFFFFFFu;
    s2 = ((c1 << 26u) | (c2 >> 6u)) & 0xFFFFFFu; s3 = c2 & 0xFFFFFFu;
  }
  q0 = tf_fq2_nib(s0 * TF_FQ2_K0[0]) + ((fw << 2u) & 0x0C0C0C0Cu);
  q1 = tf_fq2_nib(s1 * TF_FQ2_K0[1]) + (fw & 0x0C0C0C0Cu);
  q2 = tf_fq2_nib(s2 * TF_FQ2_K0[2]) + ((fw >> 2u) & 0x0C0C0C0Cu);
  q3 = tf_fq2_nib(s3 * TF_FQ2_K0[3]) + ((fw >> 4u) & 0x0C0C0C0Cu);
}
template <uint CODE>
inline void tf_fq2_moe_dec_c8_words(uint hi, uint lo, uint f0, uint f1, uint f2, uint f3,
                                    thread uint& q0, thread uint& q1, thread uint& q2, thread uint& q3) {
  using M = TfFitq2Meta<CODE>;
  const uint s0 = (hi >> 24u) | (lo << 8u), s1 = (hi >> 16u) | (lo << 16u);
  const uint s2 = (hi >> 8u) | (lo << 24u), s3 = hi;
  const uint a0 = s0 * TF_FQ2_K0[0], a1 = s1 * TF_FQ2_K0[1], a2 = s2 * TF_FQ2_K0[2], a3 = s3 * TF_FQ2_K0[3];
  if (M::fam == TF_FQ2_Q2) { q0 = tf_fq2_nib(a0); q1 = tf_fq2_nib(a1); q2 = tf_fq2_nib(a2); q3 = tf_fq2_nib(a3); }
  else if (M::fam == TF_FQ2_Q3) {
    q0 = tf_fq2_nib(a0) + ((s0 * TF_FQ2_K1[0]) & 0x0F0F0F0Fu); q1 = tf_fq2_nib(a1) + ((s1 * TF_FQ2_K1[1]) & 0x0F0F0F0Fu);
    q2 = tf_fq2_nib(a2) + ((s2 * TF_FQ2_K1[2]) & 0x0F0F0F0Fu); q3 = tf_fq2_nib(a3) + ((s3 * TF_FQ2_K1[3]) & 0x0F0F0F0Fu);
  } else {
    q0 = tf_fq2_nib(a0) + tf_fq2_nib(s0 * TF_FQ2_K1[0]); q1 = tf_fq2_nib(a1) + tf_fq2_nib(s1 * TF_FQ2_K1[1]);
    q2 = tf_fq2_nib(a2) + tf_fq2_nib(s2 * TF_FQ2_K1[2]); q3 = tf_fq2_nib(a3) + tf_fq2_nib(s3 * TF_FQ2_K1[3]);
  }
  if (M::sc != 1u) { q0 *= M::sc; q1 *= M::sc; q2 *= M::sc; q3 *= M::sc; }
  if (M::f_bits != 0u) { q0 += M::delta * f0; q1 += M::delta * f1; q2 += M::delta * f2; q3 += M::delta * f3; }
}
template <uint CODE, bool ALGN>
inline void tf_fq2_moe_ld_ns_tile(const device uint* t, uint r, uint prev_r, uint w3, uint p3, uint pp3,
                                  bool need_pp, uint gf5, bool odd5, uint f4_idx, thread uint& hi,
                                  thread uint& lo, thread uint& pp, thread uint& fa, thread uint& fb, thread uint& fc) {
  using M = TfFitq2Meta<CODE>;
  if (CODE == 9u) {
    hi = ALGN ? t[w3] : tf_fq2_rd_u32(t, w3); lo = ALGN ? t[p3] : tf_fq2_rd_u32(t, p3);
    pp = need_pp ? (ALGN ? t[pp3] : tf_fq2_rd_u32(t, pp3)) : 0u;
    fa = ALGN ? t[12u + r] : tf_fq2_rd_u32(t, 12u + r); fb = 0u; fc = 0u; return;
  }
  hi = ALGN ? t[r] : tf_fq2_rd_u32(t, r); lo = ALGN ? t[prev_r] : tf_fq2_rd_u32(t, prev_r); pp = 0u;
  if (M::f_bits == 3u) {
    fa = ALGN ? t[16u + gf5] : tf_fq2_rd_u32(t, 16u + gf5); fb = ALGN ? t[17u + gf5] : tf_fq2_rd_u32(t, 17u + gf5);
    fc = odd5 ? (ALGN ? t[18u + gf5] : tf_fq2_rd_u32(t, 18u + gf5)) : 0u;
  } else if (M::f_bits == 4u) {
    const uint2 fw2 = ALGN ? *reinterpret_cast<const device uint2*>(t + f4_idx) : tf_fq2_moe_ld_u2(t + f4_idx);
    fa = fw2.x; fb = fw2.y; fc = 0u;
  } else { fa = 0u; fb = 0u; fc = 0u; }
}
template <uint CODE>
inline void tf_fq2_moe_dec_ns_tile(uint hi, uint lo, uint pp, uint fa, uint fb, uint fc, uint sh3,
                                   bool odd5, thread uint& q0, thread uint& q1, thread uint& q2, thread uint& q3) {
  using M = TfFitq2Meta<CODE>;
  if (CODE == 9u) { tf_fq2_moe_dec_ns_words(lo, hi, pp, fa, sh3, q0, q1, q2, q3); return; }
  uint f0 = 0u, f1 = 0u, f2 = 0u, f3 = 0u;
  if (M::f_bits == 3u && !odd5) {
    f0 = fa & 0x07070707u; f1 = (fa >> 3u) & 0x07070707u; f2 = fb & 0x07070707u; f3 = (fb >> 3u) & 0x07070707u;
  } else if (M::f_bits == 3u) {
    f0 = fc & 0x07070707u; f1 = (fc >> 3u) & 0x07070707u;
    f2 = ((fa >> 6u) & 0x03030303u) | ((fb >> 4u) & 0x04040404u);
    f3 = ((fb >> 7u) & 0x01010101u) | ((fc >> 5u) & 0x06060606u);
  } else if (M::f_bits == 4u) {
    f0 = fa & 0x0F0F0F0Fu; f1 = (fa >> 4u) & 0x0F0F0F0Fu; f2 = fb & 0x0F0F0F0Fu; f3 = (fb >> 4u) & 0x0F0F0F0Fu;
  }
  tf_fq2_moe_dec_c8_words<CODE>(hi, lo, f0, f1, f2, f3, q0, q1, q2, q3);
}
template <uint CODE, bool ALGN>
inline void tf_fq2_moe_ns_loop(const device uint* base_w, const device float* Xp, uint k_stride, uint tk0,
                               uint tk1, uint r, uint prev_r, uint w3, uint p3, uint pp3, bool need_pp,
                               uint sh3, uint gf5, bool odd5, uint f4_idx, thread float& acc, thread float& xs) {
  uint hi, lo, pp, fa, fb, fc;
  tf_fq2_moe_ld_ns_tile<CODE, ALGN>(base_w + ulong(tk0) * k_stride, r, prev_r, w3, p3, pp3,
                                    need_pp, gf5, odd5, f4_idx, hi, lo, pp, fa, fb, fc);
  for (uint tk = tk0; tk < tk1; ++tk) {
    uint nhi = 0u, nlo = 0u, npp = 0u, nfa = 0u, nfb = 0u, nfc = 0u;
    if (tk + 1u < tk1)
      tf_fq2_moe_ld_ns_tile<CODE, ALGN>(base_w + ulong(tk + 1u) * k_stride, r, prev_r, w3, p3, pp3,
                                        need_pp, gf5, odd5, f4_idx, nhi, nlo, npp, nfa, nfb, nfc);
    uint q0, q1, q2, q3;
    tf_fq2_moe_dec_ns_tile<CODE>(hi, lo, pp, fa, fb, fc, sh3, odd5, q0, q1, q2, q3);
    tf_fq2_moe_acc_f16<ALGN>(Xp + (tk << 4u), tf_fq2_moe_u8_f4(q0), tf_fq2_moe_u8_f4(q1),
                             tf_fq2_moe_u8_f4(q2), tf_fq2_moe_u8_f4(q3), acc, xs);
    hi = nhi; lo = nlo; pp = npp; fa = nfa; fb = nfb; fc = nfc;
  }
}
template <uint CODE, uint SGS>
inline void tf_fq2_moe_ns_pref_impl(const device uchar* Wbase0, const device uchar* Wbase1,
    const device uchar* Sbase, const device TfFitq2MoeExpertDesc* descs, const device uint* route_ids,
    TF_FQ2_MOE_X_QUAL X, device uchar* Y, device float* P, constant TfFitq2MoeArgs& a,
    uint sg, uint lane, uint3 tg) {
  using M = TfFitq2Meta<CODE>;
  if (a.rows == 0u || tg.y >= a.rows * a.top_k) return;
  const uint slot_idx = tg.y, n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  const uint eid = route_ids[slot_idx]; if (eid >= a.num_experts) return;
  const TfFitq2MoeExpertDesc d = descs[eid];
  const uint split_k = max(1u, a.split_k), sk = tg.z, row = (a.rows == 1u) ? 0u : (slot_idx / a.top_k);
  const ulong x_at = (a.per_slot_x != 0u) ? ulong(slot_idx) * a.k : ulong(row) * a.k, yeb = (a.out_f32 != 0u) ? 4ul : 2ul;
  const ulong w_need = ulong(n_tiles) * ulong(k_tiles) * ulong(M::W) * 4ul;
  const bool y_ok = (a.split_k == 1u) ? tf_fq2_moe_span_ok(ulong(slot_idx) * a.n * yeb, ulong(a.n) * yeb, a.y_bytes)
      : tf_fq2_moe_span_ok((ulong(slot_idx) * split_k + sk) * a.n * 4ul, ulong(a.n) * 4ul, a.p_bytes);
  if (d.slab_idx >= 2u || ((d.w_off | d.s_off) & 3ul) != 0ul || !tf_fq2_moe_span_ok(d.w_off, w_need, (d.slab_idx != 0u) ? a.w1_bytes : a.w0_bytes) ||
      !tf_fq2_moe_span_ok(d.s_off, ulong(a.n) * 4ul, a.s_bytes) ||
      !tf_fq2_moe_span_ok(x_at * 4ul, ulong(a.k) * 4ul, a.x_bytes) || !y_ok) return;
  const device uchar* wb = tf_fq2_moe_slab(Wbase0, Wbase1, d); const device uint* W = reinterpret_cast<const device uint*>(wb); const device float* S = reinterpret_cast<const device float*>(Sbase + d.s_off);
  const uint n_tile = tg.x * (2u * SGS) + sg * 2u + (lane >> 4u);
  if (n_tile >= n_tiles || a.rows == 0u) return;
  const uint r = lane & 15u, prev_r = (r - 1u) & 15u, w3 = (3u * r + 2u) >> 2u;
  const uint p3 = (w3 == 0u) ? 11u : (w3 - 1u), pp3 = (p3 == 0u) ? 11u : (p3 - 1u);
  const uint sh3 = 32u * (w3 + 1u) - 24u * (r + 1u), gf5 = 3u * (r >> 1u), f4_idx = 16u + (r << 1u);
  const bool need_pp = (sh3 == 24u), odd5 = ((r & 1u) != 0u);
  const uint tk_per = (k_tiles + split_k - 1u) / split_k;
  const uint tk0 = min(k_tiles, sk * tk_per), tk1 = min(k_tiles, tk0 + tk_per);
  const device float* Xp = X + x_at;
  const bool al = ((ulong(wb) & 15ul) == 0ul) && ((ulong(Xp) & 15ul) == 0ul) && ((a.k & 3u) == 0u);
  float acc = 0.0f, xs = 0.0f;
  if (tk0 < tk1) {
    if (al) tf_fq2_moe_ns_loop<CODE, true>(W + ulong(n_tile) * M::W, Xp, n_tiles * M::W, tk0, tk1, r,
        prev_r, w3, p3, pp3, need_pp, sh3, gf5, odd5, f4_idx, acc, xs);
    else tf_fq2_moe_ns_loop<CODE, false>(W + ulong(n_tile) * M::W, Xp, n_tiles * M::W, tk0, tk1, r,
        prev_r, w3, p3, pp3, need_pp, sh3, gf5, odd5, f4_idx, acc, xs);
  }
  const uint col = (n_tile << 4u) + r;
#ifdef TF_FQ2_MOE_CTL_MUTATE_IN
  if (slot_idx == 0u && col == 0u) X[0] = as_type<float>(as_type<uint>(X[0]) ^ 1u);
#endif
  const float v = (acc - (float(M::centre256) * (1.0f / 256.0f)) * xs) * (as_type<float>(M::unit_bits) * S[col]);
  if (split_k == 1u) tf_fq2_moe_store_y(Y, ulong(slot_idx) * a.n + col, v, a.out_f32);
  else P[(ulong(slot_idx) * split_k + sk) * a.n + col] = v;
}
template <uint SGS>
inline void tf_fq2_moe_fq3p5_4r_pref_impl(const device uchar* Wbase0, const device uchar* Wbase1,
    const device uchar* Sbase, const device TfFitq2MoeExpertDesc* descs, const device uint* route_ids,
    TF_FQ2_MOE_X_QUAL X, device uchar* Y, device float* P, constant TfFitq2MoeArgs& a,
    uint sg, uint lane, uint3 tg) {
  if (a.rows == 0u || tg.y >= a.rows * a.top_k) return;
  const uint slot_idx = tg.y, n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  const uint eid = route_ids[slot_idx]; if (eid >= a.num_experts) return;
  const TfFitq2MoeExpertDesc d = descs[eid];
  const uint split_k = max(1u, a.split_k), sk = tg.z, row = (a.rows == 1u) ? 0u : (slot_idx / a.top_k);
  const ulong x_at = (a.per_slot_x != 0u) ? ulong(slot_idx) * a.k : ulong(row) * a.k, yeb = (a.out_f32 != 0u) ? 4ul : 2ul;
  const ulong w_need = ulong(n_tiles) * ulong(k_tiles) * ulong(TfFitq2Meta<9u>::W) * 4ul;
  const bool y_ok = (a.split_k == 1u) ? tf_fq2_moe_span_ok(ulong(slot_idx) * a.n * yeb, ulong(a.n) * yeb, a.y_bytes)
      : tf_fq2_moe_span_ok((ulong(slot_idx) * split_k + sk) * a.n * 4ul, ulong(a.n) * 4ul, a.p_bytes);
  if (d.slab_idx >= 2u || ((d.w_off | d.s_off) & 3ul) != 0ul || !tf_fq2_moe_span_ok(d.w_off, w_need, (d.slab_idx != 0u) ? a.w1_bytes : a.w0_bytes) ||
      !tf_fq2_moe_span_ok(d.s_off, ulong(a.n) * 4ul, a.s_bytes) ||
      !tf_fq2_moe_span_ok(x_at * 4ul, ulong(a.k) * 4ul, a.x_bytes) || !y_ok) return;
  const device uchar* wb = tf_fq2_moe_slab(Wbase0, Wbase1, d); const device uint* W = reinterpret_cast<const device uint*>(wb); const device float* S = reinterpret_cast<const device float*>(Sbase + d.s_off);
  const uint nt_local = lane >> 2u, g = lane & 3u, n_tile = tg.x * (8u * SGS) + sg * 8u + nt_local;
  const bool valid = (n_tile < n_tiles) && (a.rows != 0u);
  const uint k_stride = n_tiles * 28u;
  const uint tk_per = (k_tiles + split_k - 1u) / split_k;
  const uint tk0 = min(k_tiles, sk * tk_per), tk1 = min(k_tiles, tk0 + tk_per);
  const uint prev_l = (nt_local << 2u) | ((g - 1u) & 3u);
  const device uint* base_w = W + ulong(valid ? n_tile : 0u) * 28u;
  const device float* Xp = X + x_at;
  const bool w_al = ((ulong(wb) & 15ul) == 0ul), x_al = ((ulong(Xp) & 15ul) == 0ul) && ((a.k & 3u) == 0u);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, xs = 0.0f;
  if (tk0 < tk1) {
    const device uint* t0 = base_w + ulong(tk0) * k_stride;
    uint c0 = valid ? (w_al ? t0[3u * g] : tf_fq2_rd_u32(t0, 3u * g)) : 0u;
    uint c1 = valid ? (w_al ? t0[3u * g + 1u] : tf_fq2_rd_u32(t0, 3u * g + 1u)) : 0u;
    uint c2 = valid ? (w_al ? t0[3u * g + 2u] : tf_fq2_rd_u32(t0, 3u * g + 2u)) : 0u;
    uint4 fw = valid ? (w_al ? *reinterpret_cast<const device uint4*>(t0 + 12u + 4u * g) : tf_fq2_moe_ld_u4(t0 + 12u + 4u * g)) : uint4(0u);
    for (uint tk = tk0; tk < tk1; ++tk) {
      uint nc0 = 0u, nc1 = 0u, nc2 = 0u; uint4 nfw = uint4(0u);
      if (tk + 1u < tk1 && valid) {
        const device uint* tn = base_w + ulong(tk + 1u) * k_stride;
        nc0 = w_al ? tn[3u * g] : tf_fq2_rd_u32(tn, 3u * g); nc1 = w_al ? tn[3u * g + 1u] : tf_fq2_rd_u32(tn, 3u * g + 1u);
        nc2 = w_al ? tn[3u * g + 2u] : tf_fq2_rd_u32(tn, 3u * g + 2u);
        nfw = w_al ? *reinterpret_cast<const device uint4*>(tn + 12u + 4u * g) : tf_fq2_moe_ld_u4(tn + 12u + 4u * g);
      }
      const uint pm = simd_shuffle(c2, ushort(prev_l));
      if (valid) {
        const device float* xr = Xp + (tk << 4u);
        const float4 x0 = x_al ? reinterpret_cast<const device float4*>(xr)[0] : tf_fq2_moe_ld_f4(xr);
        const float4 x1 = x_al ? reinterpret_cast<const device float4*>(xr)[1] : tf_fq2_moe_ld_f4(xr + 4u);
        const float4 x2 = x_al ? reinterpret_cast<const device float4*>(xr)[2] : tf_fq2_moe_ld_f4(xr + 8u);
        const float4 x3 = x_al ? reinterpret_cast<const device float4*>(xr)[3] : tf_fq2_moe_ld_f4(xr + 12u);
        xs += tf_fq2_moe_sum16(x0, x1, x2, x3); const uint fa[4] = {fw.x, fw.y, fw.z, fw.w};
#pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 4u; ++rr) {
          uint q0, q1, q2, q3; tf_fq2_moe_fq3p5_dec_rr(rr, pm, c0, c1, c2, fa[rr], q0, q1, q2, q3);
          acc[rr] = tf_fq2_moe_acc_k(acc[rr], tf_fq2_moe_dot16(tf_fq2_moe_u8_f4(q0),
              tf_fq2_moe_u8_f4(q1), tf_fq2_moe_u8_f4(q2), tf_fq2_moe_u8_f4(q3), x0, x1, x2, x3));
        }
      }
      c0 = nc0; c1 = nc1; c2 = nc2; fw = nfw;
    }
  }
  if (!valid) return;
#pragma clang loop unroll(full)
  for (uint rr = 0u; rr < 4u; ++rr) {
    const uint col = (n_tile << 4u) + g * 4u + rr;
#ifdef TF_FQ2_MOE_CTL_MUTATE_IN
    if (slot_idx == 0u && col == 0u) X[0] = as_type<float>(as_type<uint>(X[0]) ^ 1u);
#endif
    const float v = (acc[rr] - 21.0f * xs) * (as_type<float>(0x3E14F4B8u) * S[col]);
    if (split_k == 1u) tf_fq2_moe_store_y(Y, ulong(slot_idx) * a.n + col, v, a.out_f32);
    else P[(ulong(slot_idx) * split_k + sk) * a.n + col] = v;
  }
}
template <uint BM>
inline void tf_fq2_moe_fq3p5_grp_impl(const device uchar* Wbase0, const device uchar* Wbase1,
    const device uchar* Sbase, const device TfFitq2MoeExpertDesc* descs,
    const device TfFitq2MoeGroupedJob* jobs, TF_FQ2_MOE_X_QUAL X, device uchar* Y, device float* P,
    constant TfFitq2MoeArgs& a, uint sg, uint lane, uint3 tg) {
  if (tg.y >= a.num_jobs) return;
  const TfFitq2MoeGroupedJob job = jobs[tg.y]; if (job.expert_id >= a.num_experts || job.count == 0u || job.count > BM) return;
  const TfFitq2MoeExpertDesc d = descs[job.expert_id];
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u, nt_local = lane >> 2u, g = lane & 3u;
  const uint split_k = max(1u, a.split_k), sk = tg.z;
  const ulong yeb = (a.out_f32 != 0u) ? 4ul : 2ul, w_need = ulong(n_tiles) * ulong(k_tiles) * ulong(TfFitq2Meta<9u>::W) * 4ul;
  if (d.slab_idx >= 2u || ((d.w_off | d.s_off) & 3ul) != 0ul || !tf_fq2_moe_span_ok(d.w_off, w_need, (d.slab_idx != 0u) ? a.w1_bytes : a.w0_bytes) ||
      !tf_fq2_moe_span_ok(d.s_off, ulong(a.n) * 4ul, a.s_bytes)) return;
  for (uint m = 0u; m < job.count; ++m) {
    const uint to = job.token_ids[m]; const ulong oo = ulong(job.out_slots[m]);
    const ulong xr = (a.per_slot_x != 0u) ? oo : ulong(to);
    const bool okp = (a.split_k == 1u) ? tf_fq2_moe_span_ok(oo * a.n * yeb, ulong(a.n) * yeb, a.y_bytes)
        : tf_fq2_moe_span_ok((oo * split_k + sk) * a.n * 4ul, ulong(a.n) * 4ul, a.p_bytes);
    if (to >= a.rows || oo >= ulong(a.rows) * a.top_k ||
        !tf_fq2_moe_span_ok(xr * a.k * 4ul, ulong(a.k) * 4ul, a.x_bytes) || !okp) return;
  }
  const device uchar* wb = tf_fq2_moe_slab(Wbase0, Wbase1, d); const device uint* W = reinterpret_cast<const device uint*>(wb); const device float* S = reinterpret_cast<const device float*>(Sbase + d.s_off);
  const uint n_tile = tg.x * 32u + sg * 8u + nt_local;
  const bool valid = (n_tile < n_tiles) && (job.count != 0u);
  const uint k_stride = n_tiles * 28u;
  const uint tk_per = (k_tiles + split_k - 1u) / split_k;
  const uint tk0 = min(k_tiles, sk * tk_per), tk1 = min(k_tiles, tk0 + tk_per);
  const uint prev_l = (nt_local << 2u) | ((g - 1u) & 3u);
  const device uint* base_w = W + ulong(valid ? n_tile : 0u) * 28u;
  const bool w_al = ((ulong(wb) & 15ul) == 0ul), x_al = ((ulong(X) & 15ul) == 0ul) && ((a.k & 3u) == 0u);
  float acc[BM][4], xs[BM];
  for (uint m = 0u; m < BM; ++m) { xs[m] = 0.0f; for (uint rr = 0u; rr < 4u; ++rr) acc[m][rr] = 0.0f; }
  for (uint tk = tk0; tk < tk1; ++tk) {
    const device uint* tile = base_w + ulong(tk) * k_stride;
    const uint c0 = valid ? (w_al ? tile[3u * g] : tf_fq2_rd_u32(tile, 3u * g)) : 0u;
    const uint c1 = valid ? (w_al ? tile[3u * g + 1u] : tf_fq2_rd_u32(tile, 3u * g + 1u)) : 0u;
    const uint c2 = valid ? (w_al ? tile[3u * g + 2u] : tf_fq2_rd_u32(tile, 3u * g + 2u)) : 0u;
    const uint4 fw = valid ? (w_al ? *reinterpret_cast<const device uint4*>(tile + 12u + 4u * g) : tf_fq2_moe_ld_u4(tile + 12u + 4u * g)) : uint4(0u);
    const uint pm = simd_shuffle(c2, ushort(prev_l));
    if (!valid) continue;
    uint q[4][4]; const uint fa[4] = {fw.x, fw.y, fw.z, fw.w};
#pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) tf_fq2_moe_fq3p5_dec_rr(rr, pm, c0, c1, c2, fa[rr], q[rr][0], q[rr][1], q[rr][2], q[rr][3]);
    for (uint m = 0u; m < BM; ++m) {
      if (m >= job.count) continue;
      const ulong xrow = (a.per_slot_x != 0u) ? ulong(job.out_slots[m]) : ulong(job.token_ids[m]);
      const device float* xp = X + xrow * a.k + (tk << 4u);
      const float4 x0 = x_al ? reinterpret_cast<const device float4*>(xp)[0] : tf_fq2_moe_ld_f4(xp);
      const float4 x1 = x_al ? reinterpret_cast<const device float4*>(xp)[1] : tf_fq2_moe_ld_f4(xp + 4u);
      const float4 x2 = x_al ? reinterpret_cast<const device float4*>(xp)[2] : tf_fq2_moe_ld_f4(xp + 8u);
      const float4 x3 = x_al ? reinterpret_cast<const device float4*>(xp)[3] : tf_fq2_moe_ld_f4(xp + 12u);
      xs[m] += tf_fq2_moe_sum16(x0, x1, x2, x3);
#pragma clang loop unroll(full)
      for (uint rr = 0u; rr < 4u; ++rr)
        acc[m][rr] = tf_fq2_moe_acc_k(acc[m][rr], tf_fq2_moe_dot16(tf_fq2_moe_u8_f4(q[rr][0]),
            tf_fq2_moe_u8_f4(q[rr][1]), tf_fq2_moe_u8_f4(q[rr][2]), tf_fq2_moe_u8_f4(q[rr][3]), x0, x1, x2, x3));
    }
  }
  if (!valid) return;
  for (uint rr = 0u; rr < 4u; ++rr) {
    const uint col = (n_tile << 4u) + g * 4u + rr;
    const float sr = as_type<float>(0x3E14F4B8u) * S[col];
    for (uint m = 0u; m < BM; ++m) {
      if (m >= job.count) continue;
      const float v = (acc[m][rr] - 21.0f * xs[m]) * sr;
      if (split_k == 1u) tf_fq2_moe_store_y(Y, ulong(job.out_slots[m]) * a.n + col, v, a.out_f32);
      else P[(ulong(job.out_slots[m]) * split_k + sk) * a.n + col] = v;
    }
  }
}
inline void tf_fq2_moe_plain8_impl(const device uchar* Wbase0, const device uchar* Wbase1,
    const device uchar* Sbase, const device TfFitq2MoeExpertDesc* descs, const device uint* route_ids,
    TF_FQ2_MOE_X_QUAL X, device uchar* Y, device float* P, constant TfFitq2MoeArgs& a, uint sg, uint lane, uint3 tg) {
  const uint row = tg.x * 4u + sg; if (row >= a.n || a.rows == 0u || tg.y >= a.rows * a.top_k) return;
  const uint slot_idx = tg.y, split_k = max(1u, a.split_k), sk = tg.z;
  const uint eid = route_ids[slot_idx]; if (eid >= a.num_experts) return;
  const TfFitq2MoeExpertDesc d = descs[eid];
  const uint xrow = (a.rows == 1u) ? 0u : (slot_idx / a.top_k);
  const ulong x_at = (a.per_slot_x != 0u) ? ulong(slot_idx) * a.k : ulong(xrow) * a.k, yeb = (a.out_f32 != 0u) ? 4ul : 2ul;
  const bool y_ok = (a.split_k == 1u) ? tf_fq2_moe_span_ok(ulong(slot_idx) * a.n * yeb, ulong(a.n) * yeb, a.y_bytes)
      : tf_fq2_moe_span_ok((ulong(slot_idx) * split_k + sk) * a.n * 4ul, ulong(a.n) * 4ul, a.p_bytes);
  if (d.slab_idx >= 2u || (d.s_off & 3ul) != 0ul || !tf_fq2_moe_span_ok(d.w_off, ulong(a.n) * a.k, (d.slab_idx != 0u) ? a.w1_bytes : a.w0_bytes) ||
      !tf_fq2_moe_span_ok(d.s_off, ulong(a.n) * 4ul, a.s_bytes) ||
      !tf_fq2_moe_span_ok(x_at * 4ul, ulong(a.k) * 4ul, a.x_bytes) || !y_ok) return;
  const device uchar* W = tf_fq2_moe_slab(Wbase0, Wbase1, d);
  const device float* S = reinterpret_cast<const device float*>(Sbase + d.s_off);
  const uint ch_per = ((a.k >> 4u) + split_k - 1u) / split_k;
  const uint c0 = (sk * ch_per) << 4u, c1 = min(a.k, ((sk + 1u) * ch_per) << 4u);
  const device float* Xp = X + x_at;
  const device uchar* wr = W + ulong(row) * a.k;
  const bool al = ((ulong(W) & 15ul) == 0ul) && ((ulong(Xp) & 15ul) == 0ul) && ((a.k & 15u) == 0u);
  float acc = 0.0f, xs = 0.0f;
  for (uint c = c0 + lane * 16u; c < c1; c += 512u) {
    const uint4 w4 = al ? *reinterpret_cast<const device uint4*>(wr + c) : tf_fq2_moe_ld_b16(wr + c);
    if (al) tf_fq2_moe_acc_f16<true>(Xp + c, tf_fq2_moe_u8_f4(w4.x), tf_fq2_moe_u8_f4(w4.y), tf_fq2_moe_u8_f4(w4.z), tf_fq2_moe_u8_f4(w4.w), acc, xs);
    else tf_fq2_moe_acc_f16<false>(Xp + c, tf_fq2_moe_u8_f4(w4.x), tf_fq2_moe_u8_f4(w4.y), tf_fq2_moe_u8_f4(w4.z), tf_fq2_moe_u8_f4(w4.w), acc, xs);
  }
  const float sa = tf_fq2_moe_simd_sum32(acc), sx = tf_fq2_moe_simd_sum32(xs);
  if (lane == 0u) {
    const float v = (sa - 128.0f * sx) * S[row];
    if (split_k == 1u) tf_fq2_moe_store_y(Y, ulong(slot_idx) * a.n + row, v, a.out_f32);
    else P[(ulong(slot_idx) * split_k + sk) * a.n + row] = v;
  }
}
inline float tf_fq2_moe_red_col(const device float* P, const device float* Y_sk1, uint slot_idx, uint sks, uint n, uint col) {
  if (sks == 1u) return Y_sk1[ulong(slot_idx) * n + col];
  float s = 0.0f; for (uint sk = 0u; sk < sks; ++sk) s += P[(ulong(slot_idx) * sks + sk) * n + col]; return s;
}
inline bool tf_fq2_moe_sbit(const device uint* p, uint col) { return ((tf_fq2_rd_u32(p, col >> 5u) >> (col & 31u)) & 1u) != 0u; }

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_moe_mid_clamped_relu2(const device float* P [[buffer(0)]], const device float* Y_sk1 [[buffer(1)]],
    const device uchar* SB [[buffer(2)]], const device TfFitq2MoeExpertDesc* gd [[buffer(3)]],
    const device TfFitq2MoeExpertDesc* dd [[buffer(4)]], const device uint* rid [[buffer(5)]],
    device float* out [[buffer(6)]], constant TfFitq2MoeArgs& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  const uint sl = tg.y, blk = tg.x * 4u + sg; const bool ok = blk < (a.n >> 7u);
  const uint base = ok ? (blk << 7u) : 0u, sks = max(1u, a.split_k);
  if (sl >= a.rows * a.top_k || (a.split_k == 1u && a.out_f32 == 0u)) return;
  const uint eid = rid[sl]; if (eid >= a.num_experts) return;
  const TfFitq2MoeExpertDesc ge = gd[eid], de = dd[eid]; const ulong n4 = ulong(a.n) * 4ul;
  if ((a.has_out_signs != 0u && (((ge.sout_off & 3ul) != 0ul) || !tf_fq2_moe_span_ok(ge.sout_off, ((ulong(a.n) + 31ul) / 32ul) * 4ul, a.sout_bytes))) ||
      (a.has_in_signs != 0u && (((de.sin_off & 3ul) != 0ul) || !tf_fq2_moe_span_ok(de.sin_off, ((ulong(a.n) + 31ul) / 32ul) * 4ul, a.sin_bytes))) ||
      (a.split_k == 1u ? !tf_fq2_moe_span_ok(ulong(sl) * n4, n4, a.y_bytes) : !tf_fq2_moe_span_ok(ulong(sl) * ulong(sks) * n4, ulong(sks) * n4, a.p_bytes)) || !tf_fq2_moe_span_ok(ulong(sl) * n4, n4, a.out_bytes)) return;
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (ok) for (uint q = 0u; q < 4u; ++q) v[q] = tf_fq2_moe_red_col(P, Y_sk1, sl, sks, a.n, base + lane + 32u * q);
  tf_fq2_moe_fwht128_sg(v, lane);
  if (ok) {
    const device uint* gs = reinterpret_cast<const device uint*>(SB + ((a.has_out_signs != 0u) ? ge.sout_off : 0ul));
    const device uint* ds = reinterpret_cast<const device uint*>(SB + ((a.has_in_signs != 0u) ? de.sin_off : 0ul));
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = base + lane + 32u * q; float ov = v[q] * 0.08838834764831845f;
      if (a.has_out_signs != 0u && tf_fq2_moe_sbit(gs, c)) ov = -ov;
      float act = tf_fq2_moe_cr2(ov, a.clamp_scale); if (a.has_in_signs != 0u && tf_fq2_moe_sbit(ds, c)) act = -act; v[q] = act;
    }
  }
  tf_fq2_moe_fwht128_sg(v, lane);
  if (ok) for (uint q = 0u; q < 4u; ++q) out[ulong(sl) * a.n + base + lane + 32u * q] = v[q] * 0.08838834764831845f;
}
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_moe_mid_swiglu(const device float* P [[buffer(0)]], const device float* Y_sk1 [[buffer(1)]],
    const device uchar* SB [[buffer(2)]], const device TfFitq2MoeExpertDesc* gd [[buffer(3)]],
    const device TfFitq2MoeExpertDesc* dd [[buffer(4)]], const device uint* rid [[buffer(5)]],
    device float* out [[buffer(6)]], constant TfFitq2MoeArgs& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  const uint sl = tg.y, blk = tg.x * 4u + sg; const bool ok = blk < (a.n >> 7u);
  const uint base = ok ? (blk << 7u) : 0u, sks = max(1u, a.split_k), gn = a.n * 2u;
  if (sl >= a.rows * a.top_k || (a.split_k == 1u && a.out_f32 == 0u)) return;
  const uint eid = rid[sl]; if (eid >= a.num_experts) return;
  const TfFitq2MoeExpertDesc ge = gd[eid], de = dd[eid]; const ulong n4 = ulong(a.n) * 4ul, gn4 = ulong(gn) * 4ul;
  if ((a.has_out_signs != 0u && (((ge.sout_off & 3ul) != 0ul) || !tf_fq2_moe_span_ok(ge.sout_off, ((ulong(gn) + 31ul) / 32ul) * 4ul, a.sout_bytes))) ||
      (a.has_in_signs != 0u && (((de.sin_off & 3ul) != 0ul) || !tf_fq2_moe_span_ok(de.sin_off, ((ulong(a.n) + 31ul) / 32ul) * 4ul, a.sin_bytes))) ||
      (a.split_k == 1u ? !tf_fq2_moe_span_ok(ulong(sl) * gn4, gn4, a.y_bytes) : !tf_fq2_moe_span_ok(ulong(sl) * ulong(sks) * gn4, ulong(sks) * gn4, a.p_bytes)) || !tf_fq2_moe_span_ok(ulong(sl) * n4, n4, a.out_bytes)) return;
  float vg[4] = {0.0f, 0.0f, 0.0f, 0.0f}, vu[4] = {0.0f, 0.0f, 0.0f, 0.0f}, v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (ok) for (uint q = 0u; q < 4u; ++q) {
    const uint c = base + lane + 32u * q;
    vg[q] = tf_fq2_moe_red_col(P, Y_sk1, sl, sks, gn, c); vu[q] = tf_fq2_moe_red_col(P, Y_sk1, sl, sks, gn, a.n + c);
  }
  tf_fq2_moe_fwht128_sg(vg, lane); tf_fq2_moe_fwht128_sg(vu, lane);
  if (ok) {
    const device uint* gs = reinterpret_cast<const device uint*>(SB + ((a.has_out_signs != 0u) ? ge.sout_off : 0ul));
    const device uint* ds = reinterpret_cast<const device uint*>(SB + ((a.has_in_signs != 0u) ? de.sin_off : 0ul));
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = base + lane + 32u * q; float gv = vg[q] * 0.08838834764831845f, uv = vu[q] * 0.08838834764831845f;
      if (a.has_out_signs != 0u) { if (tf_fq2_moe_sbit(gs, c)) gv = -gv; if (tf_fq2_moe_sbit(gs, a.n + c)) uv = -uv; }
      float act = tf_fq2_moe_silu(gv) * uv; if (a.has_in_signs != 0u && tf_fq2_moe_sbit(ds, c)) act = -act; v[q] = act;
    }
  }
  tf_fq2_moe_fwht128_sg(v, lane);
  if (ok) for (uint q = 0u; q < 4u; ++q) out[ulong(sl) * a.n + base + lane + 32u * q] = v[q] * 0.08838834764831845f;
}
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_moe_reduce_sk_rot128(const device float* P [[buffer(0)]], const device float* Y_sk1 [[buffer(1)]],
    const device uchar* SB [[buffer(2)]], const device TfFitq2MoeExpertDesc* dd [[buffer(3)]],
    const device uint* rid [[buffer(4)]], device uchar* Y_out [[buffer(5)]], constant TfFitq2MoeArgs& a [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  const uint sl = tg.y, blk = tg.x * 4u + sg; const bool ok = blk < (a.n >> 7u);
  const uint base = ok ? (blk << 7u) : 0u, sks = max(1u, a.split_k);
  if (sl >= a.rows * a.top_k || (a.split_k == 1u && a.out_f32 == 0u)) return;
  const uint eid = rid[sl]; if (eid >= a.num_experts) return;
  const TfFitq2MoeExpertDesc de = dd[eid]; const ulong n4 = ulong(a.n) * 4ul, yeb = (a.out_f32 != 0u) ? 4ul : 2ul;
  if ((a.has_out_signs != 0u && (((de.sout_off & 3ul) != 0ul) || !tf_fq2_moe_span_ok(de.sout_off, ((ulong(a.n) + 31ul) / 32ul) * 4ul, a.sout_bytes))) ||
      (a.split_k == 1u ? !tf_fq2_moe_span_ok(ulong(sl) * n4, n4, a.y_bytes) : !tf_fq2_moe_span_ok(ulong(sl) * ulong(sks) * n4, ulong(sks) * n4, a.p_bytes)) ||
      !tf_fq2_moe_span_ok(ulong(sl) * a.n * yeb, ulong(a.n) * yeb, a.out_bytes)) return;
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (ok) for (uint q = 0u; q < 4u; ++q) v[q] = tf_fq2_moe_red_col(P, Y_sk1, sl, sks, a.n, base + lane + 32u * q);
  tf_fq2_moe_fwht128_sg(v, lane);
  if (ok) {
    const device uint* so = reinterpret_cast<const device uint*>(SB + ((a.has_out_signs != 0u) ? de.sout_off : 0ul));
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = base + lane + 32u * q; float ov = v[q] * 0.08838834764831845f;
      if (a.has_out_signs != 0u && tf_fq2_moe_sbit(so, c)) ov = -ov; tf_fq2_moe_store_y(Y_out, ulong(sl) * a.n + c, ov, a.out_f32);
    }
  }
}
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_moe_weighted_combine(const device float* Y_dn [[buffer(0)]], const device float* weights [[buffer(1)]],
    device uchar* out_hidden [[buffer(2)]], constant TfFitq2MoeArgs& a [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  if (a.n == 0u || a.rows == 0u || a.top_k == 0u) return;
  const uint total = a.rows * a.n; if (gid >= total) return;
  const uint row = gid / a.n, col = gid % a.n; const ulong yeb = (a.out_f32 != 0u) ? 4ul : 2ul;
  if (!tf_fq2_moe_span_ok(ulong(gid) * yeb, yeb, a.out_bytes) ||
      !tf_fq2_moe_span_ok(ulong(row) * a.top_k * 4ul, ulong(a.top_k) * 4ul, a.wt_bytes) ||
      !tf_fq2_moe_span_ok(ulong(row) * a.top_k * a.n * 4ul, ulong(a.top_k) * a.n * 4ul, a.y_bytes)) return;
  float acc = 0.0f;
  for (uint es = 0u; es < a.top_k; ++es) {
    const float rw = weights[row * a.top_k + es];
    if (rw == 0.0f) continue;
    const float w = rw * a.routed_scale;
    if (w != 0.0f) acc = fma(w, Y_dn[(ulong(row) * a.top_k + es) * a.n + col], acc);
  }
  tf_fq2_moe_store_y(out_hidden, ulong(gid), acc, a.out_f32);
}

#define TF_FQ2_MOE_SIG const device uchar* Wbase0 [[buffer(0)]], const device uchar* Wbase1 [[buffer(1)]], \
  const device uchar* Sbase [[buffer(2)]], const device TfFitq2MoeExpertDesc* descs [[buffer(3)]], \
  const device uint* route_ids [[buffer(4)]], TF_FQ2_MOE_X_QUAL X [[buffer(5)]], \
  device uchar* Y [[buffer(6)]], device float* P [[buffer(7)]], constant TfFitq2MoeArgs& a [[buffer(8)]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]
#define TF_FQ2_MOE_GSIG const device uchar* Wbase0 [[buffer(0)]], const device uchar* Wbase1 [[buffer(1)]], \
  const device uchar* Sbase [[buffer(2)]], const device TfFitq2MoeExpertDesc* descs [[buffer(3)]], \
  const device TfFitq2MoeGroupedJob* jobs [[buffer(4)]], TF_FQ2_MOE_X_QUAL X [[buffer(5)]], \
  device uchar* Y [[buffer(6)]], device float* P [[buffer(7)]], constant TfFitq2MoeArgs& a [[buffer(8)]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]
[[kernel, max_total_threads_per_threadgroup(32)]]
void tf_fitq2_moe_gemv_fq3p5_ns_sg1(TF_FQ2_MOE_SIG) { tf_fq2_moe_ns_pref_impl<9u, 1u>(Wbase0, Wbase1, Sbase, descs, route_ids, X, Y, P, a, sg, lane, tg); }
[[kernel, max_total_threads_per_threadgroup(64)]]
void tf_fitq2_moe_gemv_fq3p5_ns_sg2(TF_FQ2_MOE_SIG) { tf_fq2_moe_ns_pref_impl<9u, 2u>(Wbase0, Wbase1, Sbase, descs, route_ids, X, Y, P, a, sg, lane, tg); }
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_moe_gemv_fq3p5_ns_sg4(TF_FQ2_MOE_SIG) { tf_fq2_moe_ns_pref_impl<9u, 4u>(Wbase0, Wbase1, Sbase, descs, route_ids, X, Y, P, a, sg, lane, tg); }
[[kernel, max_total_threads_per_threadgroup(32)]]
void tf_fitq2_moe_gemv_fq3p5_4r_sg1(TF_FQ2_MOE_SIG) { tf_fq2_moe_fq3p5_4r_pref_impl<1u>(Wbase0, Wbase1, Sbase, descs, route_ids, X, Y, P, a, sg, lane, tg); }
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_moe_gemv_fq3p5_grp_b2(TF_FQ2_MOE_GSIG) { tf_fq2_moe_fq3p5_grp_impl<2u>(Wbase0, Wbase1, Sbase, descs, jobs, X, Y, P, a, sg, lane, tg); }
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_moe_gemv_fq3p5_grp_b4(TF_FQ2_MOE_GSIG) { tf_fq2_moe_fq3p5_grp_impl<4u>(Wbase0, Wbase1, Sbase, descs, jobs, X, Y, P, a, sg, lane, tg); }
[[kernel, max_total_threads_per_threadgroup(64)]]
void tf_fitq2_moe_gemv_fq5_ns_sg2(TF_FQ2_MOE_SIG) { tf_fq2_moe_ns_pref_impl<12u, 2u>(Wbase0, Wbase1, Sbase, descs, route_ids, X, Y, P, a, sg, lane, tg); }
[[kernel, max_total_threads_per_threadgroup(64)]]
void tf_fitq2_moe_gemv_fq6_ns_sg2(TF_FQ2_MOE_SIG) { tf_fq2_moe_ns_pref_impl<14u, 2u>(Wbase0, Wbase1, Sbase, descs, route_ids, X, Y, P, a, sg, lane, tg); }
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_moe_gemv_plain8(TF_FQ2_MOE_SIG) { tf_fq2_moe_plain8_impl(Wbase0, Wbase1, Sbase, descs, route_ids, X, Y, P, a, sg, lane, tg); }
#undef TF_FQ2_MOE_SIG
#undef TF_FQ2_MOE_GSIG
#undef TF_FQ2_MOE_X_QUAL
#endif
