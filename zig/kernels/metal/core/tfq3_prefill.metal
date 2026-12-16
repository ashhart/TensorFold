// Shared TFQ3 prompt prefill tile helpers using tfp::mma_16x32 (M5 NAX and pre-M5 simdgroup_matrix).
template <typename T> using pw_frag = tfp::frag<T>;

inline void pw_tile_4b(thread pw_frag<half>& f, thread uint& st, uint wc, constant TF_PW_V3_TABLES* T) {
  half4 q0, q1; pw_v3_q8_4b(st, wc, T, q0, q1);
  f[0]=q0.x; f[1]=q0.y; f[2]=q0.z; f[3]=q0.w; f[4]=q1.x; f[5]=q1.y; f[6]=q1.z; f[7]=q1.w;
}
inline void pw_tile_3b(thread pw_frag<half>& f, thread uint& st, uint m24, constant TF_PW_V3_TABLES* T) {
  half4 q0, q1; pw_v3_q8_3b(st, m24, T, q0, q1);
  f[0]=q0.x; f[1]=q0.y; f[2]=q0.z; f[3]=q0.w; f[4]=q1.x; f[5]=q1.y; f[6]=q1.z; f[7]=q1.w;
}
inline void pw_tile_5b(thread pw_frag<half>& f, thread uint& st, uint hi8, uint lo32, constant TF_PW_V3_TABLES* T) {
  half4 q0, q1; pw_v3_q8_5b(st, hi8, lo32, T, q0, q1);
  f[0]=q0.x; f[1]=q0.y; f[2]=q0.z; f[3]=q0.w; f[4]=q1.x; f[5]=q1.y; f[6]=q1.z; f[7]=q1.w;
}

#define PW_TILE_SCAN_BODY(SG_COUNT, CHECK_LAST) { \
  threadgroup uint sg_tot[SG_COUNT]; \
  int lo = 0, hi = 0; uint nt = 0u; \
  if (uint(tid) < d.experts) { \
    lo = offsets[tid]; \
    hi = (!(CHECK_LAST) || uint(tid) + 1u < d.experts) ? offsets[tid + 1u] : int(d.slots); \
    nt = (hi > lo) ? uint((hi - lo + 31) >> 5) : 0u; \
  } \
  uint excl = simd_prefix_exclusive_sum(nt); \
  if (lane == 31u) sg_tot[sg] = excl + nt; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  uint sg_base = 0u; \
  for (ushort s = 0u; s < sg; ++s) sg_base += sg_tot[s]; \
  uint out_off = sg_base + excl; \
  if (uint(tid) < d.experts) { \
    for (uint k = 0u; k < nt; ++k) tile_meta[out_off + k] = (uint(tid) << 18) | uint(lo + int(k << 5)); \
  } \
  if (tid == (SG_COUNT) * 32u - 1u) tile_cnt[0] = sg_base + excl + nt; \
}

inline void pw_frag_get_tg(thread pw_frag<half>& f, const threadgroup half* p, int ld, int r, int c, short2 home) {
  tfp::frag_get(f, p, ld, r, c, home);
}

template <typename T>
inline void pw_frag_put_tg(thread const pw_frag<float>& f, threadgroup T* p, int ld, int r, int c, short2 home, int nr) {
  PW_UNROLL for (short e = 0; e < 8; e++) {
    int rr = r + home.y + (e >> 2) * 8;
    if (rr < nr) p[rr * ld + (c + home.x + TF_COL(e))] = T(f[e]);
  }
}

#ifdef TF_SIMD_FRAGS
inline void pw_stage_b(threadgroup half* dst, thread const pw_frag<half>& b, short2 m5h) {
  threadgroup half* q = dst + m5h.y * 16 + m5h.x;
  PW_UNROLL for (short e = 0; e < 8; e++) q[(e >> 2) * 128 + (e & 3)] = b[e];
}
#define PW_NAX_STEP32(K_IDX) { \
  pw_stage_b(tg_b[sg], b0, m5h); pw_stage_b(tg_b[sg] + 256, b1, m5h); \
  simdgroup_barrier(mem_flags::mem_threadgroup); \
  pw_frag<half> tb0, tb1, a0; \
  tfp::frag_get_t(tb0, tg_b[sg], 16, 0, 0, home); tfp::frag_get_t(tb1, tg_b[sg] + 256, 16, 0, 0, home); \
  pw_frag_get_tg(a0, tg_a, 128, 0, (K_IDX) * 16, home); tfp::mma_16x32<false, true>(bc0_lo, bc0_hi, a0, tb0, tb1); \
  if (nb > 16u) { pw_frag<half> a1; pw_frag_get_tg(a1, tg_a, 128, 16, (K_IDX) * 16, home); \
    tfp::mma_16x32<false, true>(bc1_lo, bc1_hi, a1, tb0, tb1); } }
#else
#define PW_NAX_STEP32(K_IDX) { \
  pw_frag<half> a0; pw_frag_get_tg(a0, tg_a, 128, 0, (K_IDX) * 16, home); \
  tfp::mma_16x32<false, true>(bc0_lo, bc0_hi, a0, b0, b1); \
  if (nb > 16u) { pw_frag<half> a1; pw_frag_get_tg(a1, tg_a, 128, 16, (K_IDX) * 16, home); \
    tfp::mma_16x32<false, true>(bc1_lo, bc1_hi, a1, b0, b1); } }
#endif

#define PW_NAX_SCALE_ACC(SV) \
  { float fsv = float(SV); \
    c0_lo += bc0_lo * fsv; c0_hi += bc0_hi * fsv; \
    if (nb > 16u) { c1_lo += bc1_lo * fsv; c1_hi += bc1_hi * fsv; } }

#define PW_NAX_BC_4B(W0, W1, BC) { \
  const device uint4* p0 = (const device uint4*)((W0) + ulong(BC) * 8u * 32u); \
  const device uint4* p1 = (const device uint4*)((W1) + ulong(BC) * 8u * 32u); \
  for (uint h = 0u; h < 2u; ++h) { \
    uint4 v0 = p0[h * 32u + lane], v1 = p1[h * 32u + lane]; \
    int kb = int(h * 4u); \
    pw_tile_4b(b0, st0, v0.x, T); pw_tile_4b(b1, st1, v1.x, T); PW_NAX_STEP32(kb + 0); \
    pw_tile_4b(b0, st0, v0.y, T); pw_tile_4b(b1, st1, v1.y, T); PW_NAX_STEP32(kb + 1); \
    pw_tile_4b(b0, st0, v0.z, T); pw_tile_4b(b1, st1, v1.z, T); PW_NAX_STEP32(kb + 2); \
    pw_tile_4b(b0, st0, v0.w, T); pw_tile_4b(b1, st1, v1.w, T); PW_NAX_STEP32(kb + 3); \
  } }

#define PW_NAX_BC_5B(W0, W1, BC) { \
  for (uint h = 0u; h < 2u; ++h) { \
    const device uint* p0 = (W0) + (ulong(BC) * 10u + h * 5u) * 32u + lane; \
    const device uint* p1 = (W1) + (ulong(BC) * 10u + h * 5u) * 32u + lane; \
    uint a0=p0[0],a1=p0[32],a2=p0[64],a3=p0[96],a4=p0[128]; \
    uint q0=p1[0],q1=p1[32],q2=p1[64],q3=p1[96],q4=p1[128]; \
    int kb = int(h * 4u); \
    pw_tile_5b(b0,st0,a0>>24,(a0<<8)|(a1>>24),T); pw_tile_5b(b1,st1,q0>>24,(q0<<8)|(q1>>24),T); PW_NAX_STEP32(kb + 0); \
    pw_tile_5b(b0,st0,(a1>>16)&255u,(a1<<16)|(a2>>16),T); pw_tile_5b(b1,st1,(q1>>16)&255u,(q1<<16)|(q2>>16),T); PW_NAX_STEP32(kb + 1); \
    pw_tile_5b(b0,st0,(a2>>8)&255u,(a2<<24)|(a3>>8),T); pw_tile_5b(b1,st1,(q2>>8)&255u,(q2<<24)|(q3>>8),T); PW_NAX_STEP32(kb + 2); \
    pw_tile_5b(b0,st0,a3&255u,a4,T); pw_tile_5b(b1,st1,q3&255u,q4,T); PW_NAX_STEP32(kb + 3); \
  } }

#define PW_NAX_BC_3B(W0, W1, BC) { \
  for (uint h = 0u; h < 2u; ++h) { \
    const device uint* p0 = (W0) + (ulong(BC) * 6u + h * 3u) * 32u + lane; \
    const device uint* p1 = (W1) + (ulong(BC) * 6u + h * 3u) * 32u + lane; \
    uint a0=p0[0],a1=p0[32],a2=p0[64], q0=p1[0],q1=p1[32],q2=p1[64]; \
    int kb = int(h * 4u); \
    pw_tile_3b(b0,st0,a0>>8,T); pw_tile_3b(b1,st1,q0>>8,T); PW_NAX_STEP32(kb + 0); \
    pw_tile_3b(b0,st0,((a0<<16)|(a1>>16))&0xFFFFFFu,T); pw_tile_3b(b1,st1,((q0<<16)|(q1>>16))&0xFFFFFFu,T); PW_NAX_STEP32(kb + 1); \
    pw_tile_3b(b0,st0,((a1<<8)|(a2>>24))&0xFFFFFFu,T); pw_tile_3b(b1,st1,((q1<<8)|(q2>>24))&0xFFFFFFu,T); PW_NAX_STEP32(kb + 2); \
    pw_tile_3b(b0,st0,a2&0xFFFFFFu,T); pw_tile_3b(b1,st1,q2&0xFFFFFFu,T); PW_NAX_STEP32(kb + 3); \
  } }

#define PW_NAX_BC_DISPATCH(BITS_VAR, HAS5, W0, W1, BC) \
  if ((BITS_VAR) == 4u) { PW_NAX_BC_4B(W0, W1, BC); } \
  else if ((HAS5) && (BITS_VAR) == 5u) { PW_NAX_BC_5B(W0, W1, BC); } \
  else { PW_NAX_BC_3B(W0, W1, BC); }

#define PW_NAX_STORE_TILE(DST, COL_OFF) { \
  pw_frag_put_tg(c0_lo, (DST), 128,  0, int((COL_OFF)),       home, int(nb)); \
  pw_frag_put_tg(c0_hi, (DST), 128,  0, int((COL_OFF) + 16u), home, int(nb)); \
  if (nb > 16u) { \
    pw_frag_put_tg(c1_lo, (DST), 128, 16, int((COL_OFF)),       home, int(nb)); \
    pw_frag_put_tg(c1_hi, (DST), 128, 16, int((COL_OFF) + 16u), home, int(nb)); \
  } }
#undef TF_PW_V3_TABLES
