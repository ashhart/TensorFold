// FITQ 2.0 exact bit-for-bit tile decoder for all 15 codes (fq0p5..fq6) + plain8.
#ifndef TF_FITQ2_DECODE_H
#define TF_FITQ2_DECODE_H
#include <metal_stdlib>
using namespace metal;

enum TfFitq2Fam : uint {
  TF_FQ2_V16_LIN = 0u,
  TF_FQ2_V16_TERN = 1u,
  TF_FQ2_U4_V8 = 2u,
  TF_FQ2_Q2_V8 = 3u,
  TF_FQ2_Q2 = 4u,
  TF_FQ2_Q3 = 5u,
  TF_FQ2_Q4 = 6u,
};

struct TfFitq2Spec {
  uint V, L, kS, f_bits, fam, sc, delta, W, w_c;
  int centre256;
  uint unit_bits;
};

constant uint TF_FQ2_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint TF_FQ2_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

constant TfFitq2Spec TF_FQ2_SPECS[15] = {
    {16u, 32u,  8u, 0u, TF_FQ2_V16_LIN,  1u, 0u,  4u,  4u,   384, 0x3F40BFF2u},
    {16u, 32u, 12u, 0u, TF_FQ2_V16_TERN, 1u, 0u,  6u,  6u,   256, 0x3FA43882u},
    { 8u, 32u,  8u, 0u, TF_FQ2_U4_V8,    1u, 0u,  8u,  8u,  1920, 0x3E56958Au},
    { 8u, 32u, 10u, 0u, TF_FQ2_Q2_V8,    1u, 0u, 10u, 10u,  3840, 0x3E18AD25u},
    { 8u, 32u, 12u, 0u, TF_FQ2_Q2_V8,    1u, 0u, 12u, 12u,  3840, 0x3E19EED5u},
    { 4u, 32u,  7u, 0u, TF_FQ2_Q2,       1u, 0u, 14u, 14u,  3840, 0x3E24ED9Bu},
    { 4u, 32u,  8u, 0u, TF_FQ2_Q3,       1u, 0u, 16u, 16u,  5760, 0x3E004030u},
    { 4u, 32u, 10u, 0u, TF_FQ2_Q3,       1u, 0u, 20u, 20u,  5760, 0x3E05617Au},
    { 4u, 32u,  8u, 1u, TF_FQ2_Q2,       1u, 8u, 24u, 16u,  4864, 0x3E18A01Cu},
    { 4u, 24u,  6u, 2u, TF_FQ2_Q2,       1u, 4u, 28u, 12u,  5376, 0x3E14F4B8u},
    { 4u, 32u,  8u, 2u, TF_FQ2_Q3,       1u, 4u, 32u, 16u,  7296, 0x3DF62ACFu},
    { 4u, 32u, 10u, 2u, TF_FQ2_Q3,       1u, 4u, 36u, 20u,  7296, 0x3DFCE181u},
    { 4u, 32u,  8u, 3u, TF_FQ2_Q3,       4u, 7u, 40u, 16u, 29312, 0x3D073D59u},
    { 4u, 24u,  6u, 4u, TF_FQ2_Q3,       3u, 4u, 44u, 12u, 24960, 0x3D1DDC2Bu},
    { 4u, 32u,  8u, 4u, TF_FQ2_Q4,       3u, 4u, 48u, 16u, 30720, 0x3D116618u},
};

template <uint CODE>
struct TfFitq2Meta;
#define TF_FQ2_DEF(ID, VV, LL, KS, FB, FM, SC, DL, WW, WC, C256, UB) \
  template <> struct TfFitq2Meta<ID> {                               \
    enum : uint {                                                    \
      V = VV, L = LL, kS = KS, f_bits = FB,                          \
      fam = FM, sc = SC, delta = DL,                                 \
      W = WW, w_c = WC, steps = 256u / VV,                           \
      unit_bits = UB,                                                \
    };                                                               \
    enum : int { centre256 = C256 };                                 \
  };
TF_FQ2_DEF( 0u, 16u, 32u,  8u, 0u, TF_FQ2_V16_LIN,  1u, 0u,  4u,  4u,   384, 0x3F40BFF2u)
TF_FQ2_DEF( 1u, 16u, 32u, 12u, 0u, TF_FQ2_V16_TERN, 1u, 0u,  6u,  6u,   256, 0x3FA43882u)
TF_FQ2_DEF( 2u,  8u, 32u,  8u, 0u, TF_FQ2_U4_V8,    1u, 0u,  8u,  8u,  1920, 0x3E56958Au)
TF_FQ2_DEF( 3u,  8u, 32u, 10u, 0u, TF_FQ2_Q2_V8,    1u, 0u, 10u, 10u,  3840, 0x3E18AD25u)
TF_FQ2_DEF( 4u,  8u, 32u, 12u, 0u, TF_FQ2_Q2_V8,    1u, 0u, 12u, 12u,  3840, 0x3E19EED5u)
TF_FQ2_DEF( 5u,  4u, 32u,  7u, 0u, TF_FQ2_Q2,       1u, 0u, 14u, 14u,  3840, 0x3E24ED9Bu)
TF_FQ2_DEF( 6u,  4u, 32u,  8u, 0u, TF_FQ2_Q3,       1u, 0u, 16u, 16u,  5760, 0x3E004030u)
TF_FQ2_DEF( 7u,  4u, 32u, 10u, 0u, TF_FQ2_Q3,       1u, 0u, 20u, 20u,  5760, 0x3E05617Au)
TF_FQ2_DEF( 8u,  4u, 32u,  8u, 1u, TF_FQ2_Q2,       1u, 8u, 24u, 16u,  4864, 0x3E18A01Cu)
TF_FQ2_DEF( 9u,  4u, 24u,  6u, 2u, TF_FQ2_Q2,       1u, 4u, 28u, 12u,  5376, 0x3E14F4B8u)
TF_FQ2_DEF(10u,  4u, 32u,  8u, 2u, TF_FQ2_Q3,       1u, 4u, 32u, 16u,  7296, 0x3DF62ACFu)
TF_FQ2_DEF(11u,  4u, 32u, 10u, 2u, TF_FQ2_Q3,       1u, 4u, 36u, 20u,  7296, 0x3DFCE181u)
TF_FQ2_DEF(12u,  4u, 32u,  8u, 3u, TF_FQ2_Q3,       4u, 7u, 40u, 16u, 29312, 0x3D073D59u)
TF_FQ2_DEF(13u,  4u, 24u,  6u, 4u, TF_FQ2_Q3,       3u, 4u, 44u, 12u, 24960, 0x3D1DDC2Bu)
TF_FQ2_DEF(14u,  4u, 32u,  8u, 4u, TF_FQ2_Q4,       3u, 4u, 48u, 16u, 30720, 0x3D116618u)
#undef TF_FQ2_DEF

inline uint tf_fq2_nib(uint u) { return (u & 0x0F0F0F0Fu) + ((u >> 4u) & 0x0F0F0F0Fu); }
inline float tf_fq2_centre(uint code) { return float(TF_FQ2_SPECS[code].centre256) * (1.0f / 256.0f); }
inline float tf_fq2_unit(uint code) { return as_type<float>(TF_FQ2_SPECS[code].unit_bits); }

inline uint tf_fq2_rd_u32(const device uint* p, uint i) {
  if ((ulong(p) & 3ul) == 0ul) return p[i];
  const device uchar* b = reinterpret_cast<const device uchar*>(p) + ulong(i) * 4ul;
  return uint(b[0]) | (uint(b[1]) << 8u) | (uint(b[2]) << 16u) | (uint(b[3]) << 24u);
}

inline void tf_fq2_wr_u32(device uchar* dst, uint val) {
  if ((ulong(dst) & 3ul) == 0ul) {
    *reinterpret_cast<device uint*>(dst) = val;
  } else {
    dst[0] = uchar(val & 0xFFu);
    dst[1] = uchar((val >> 8u) & 0xFFu);
    dst[2] = uchar((val >> 16u) & 0xFFu);
    dst[3] = uchar(val >> 24u);
  }
}

template <uint WC, uint KS, uint LL>
inline uint tf_fq2_state(const device uint* cw, uint step) {
  const uint e = (step + 1u) * KS;
  const uint w = (e - 1u) >> 5u;
  const uint prev = (w == 0u) ? (WC - 1u) : (w - 1u);
  const uint sh = 32u * (w + 1u) - e;
  const ulong comb = (ulong(tf_fq2_rd_u32(cw, prev)) << 32u) | ulong(tf_fq2_rd_u32(cw, w));
  const ulong mask = (LL == 32u) ? 0xFFFFFFFFul : ((1ul << LL) - 1ul);
  return uint((comb >> sh) & mask);
}

// Fine-bit extractor for step t (V=4 only, f_bits in 0..4).
template <uint FB>
inline uint tf_fq2_fine(const device uint* wf, uint t) {
  if (FB == 0u) return 0u;
  if (FB == 1u) return (tf_fq2_rd_u32(wf, t >> 3u) >> (t & 7u)) & 0x01010101u;
  if (FB == 2u) return (tf_fq2_rd_u32(wf, t >> 2u) >> (2u * (t & 3u))) & 0x03030303u;
  if (FB == 3u) {
    const uint g = 3u * (t >> 3u), s = t & 7u;
    const uint w0 = tf_fq2_rd_u32(wf, g), w1 = tf_fq2_rd_u32(wf, g + 1u);
    const uint w2 = (s >= 4u) ? tf_fq2_rd_u32(wf, g + 2u) : 0u;
    switch (s) {
      case 0u: return w0 & 0x07070707u;
      case 1u: return (w0 >> 3u) & 0x07070707u;
      case 2u: return w1 & 0x07070707u;
      case 3u: return (w1 >> 3u) & 0x07070707u;
      case 4u: return w2 & 0x07070707u;
      case 5u: return (w2 >> 3u) & 0x07070707u;
      case 6u: return ((w0 >> 6u) & 0x03030303u) | ((w1 >> 4u) & 0x04040404u);
      default: return ((w1 >> 7u) & 0x01010101u) | ((w2 >> 5u) & 0x06060606u);
    }
  }
  return (tf_fq2_rd_u32(wf, t >> 1u) >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
}

template <uint CODE>
inline uint tf_fq2_step_v4(const device uint* tile, uint t) {
  using M = TfFitq2Meta<CODE>;
  const uint xv = tf_fq2_state<M::w_c, M::kS, M::L>(tile, t);
  const uint a = xv * TF_FQ2_K0[t & 3u];
  const uint b = xv * TF_FQ2_K1[t & 3u];
  uint cv = tf_fq2_nib(a);
  if (M::fam == TF_FQ2_Q3) cv += (b & 0x0F0F0F0Fu);
  else if (M::fam == TF_FQ2_Q4) cv += tf_fq2_nib(b);
  return M::sc * cv + M::delta * tf_fq2_fine<M::f_bits>(tile + M::w_c, t);
}

template <uint CODE>
inline uint2 tf_fq2_step_v8(const device uint* tile, uint t) {
  using M = TfFitq2Meta<CODE>;
  const uint xv = tf_fq2_state<M::w_c, M::kS, M::L>(tile, t);
  const uint a = xv * TF_FQ2_K0[t & 3u];
  if (M::fam == TF_FQ2_U4_V8)
    return uint2(M::sc * (a & 0x0F0F0F0Fu), M::sc * ((a >> 4u) & 0x0F0F0F0Fu));
  const uint b = xv * TF_FQ2_K1[t & 3u];
  return uint2(M::sc * tf_fq2_nib(a), M::sc * tf_fq2_nib(b));
}

template <uint CODE>
inline uint4 tf_fq2_step_v16(const device uint* tile, uint t) {
  using M = TfFitq2Meta<CODE>;
  const uint xv = tf_fq2_state<M::w_c, M::kS, M::L>(tile, t);
  const uint a = xv * TF_FQ2_K0[t & 3u];
  const uint src = (M::fam == TF_FQ2_V16_TERN) ? (a - ((a >> 1u) & 0x55555555u)) : a;
  const uint m = 0x03030303u;
  return uint4(M::sc * (src & m), M::sc * ((src >> 2u) & m),
               M::sc * ((src >> 4u) & m), M::sc * ((src >> 6u) & m));
}

// Coalesced simd_shuffle decoder (V=4, W<=32, f_bits<=2); call uniformly across all 32 lanes.
template <uint CODE>
inline void tf_fq2_step2_v4_shuf(const device uint* tile, uint lane, thread uint& q0, thread uint& q1) {
  using M = TfFitq2Meta<CODE>;
  const uint tw = (lane < M::W) ? tf_fq2_rd_u32(tile, lane) : 0u;
  const uint s0 = lane, s1 = lane + 32u;
  if (M::kS == 8u && M::L == 32u) {
    const uint w0 = s0 >> 2u, p0 = (w0 == 0u) ? (M::w_c - 1u) : (w0 - 1u);
    const uint w1 = w0 + 8u, p1 = w0 + 7u;
    const uint sh = 8u * (3u - (s0 & 3u)), rsh = 32u - sh;
    const uint k0m = TF_FQ2_K0[s0 & 3u], k1m = TF_FQ2_K1[s0 & 3u];
    const uint lo0 = simd_shuffle(tw, ushort(p0)), hi0 = simd_shuffle(tw, ushort(w0));
    const uint xv0 = (sh == 0u) ? hi0 : ((hi0 >> sh) | (lo0 << rsh));
    const uint lo1 = simd_shuffle(tw, ushort(p1)), hi1 = simd_shuffle(tw, ushort(w1));
    const uint xv1 = (sh == 0u) ? hi1 : ((hi1 >> sh) | (lo1 << rsh));
    const uint a0 = xv0 * k0m, a1 = xv1 * k0m;
    q0 = (M::fam == TF_FQ2_Q2) ? tf_fq2_nib(a0) : (tf_fq2_nib(a0) + ((xv0 * k1m) & 0x0F0F0F0Fu));
    q1 = (M::fam == TF_FQ2_Q2) ? tf_fq2_nib(a1) : (tf_fq2_nib(a1) + ((xv1 * k1m) & 0x0F0F0F0Fu));
  } else {
    const uint e0 = (s0 + 1u) * M::kS, w0 = (e0 - 1u) >> 5u;
    const uint p0 = (w0 == 0u) ? (M::w_c - 1u) : (w0 - 1u), sh0 = 32u * (w0 + 1u) - e0;
    const uint e1 = (s1 + 1u) * M::kS, w1 = (e1 - 1u) >> 5u;
    const uint p1 = (w1 == 0u) ? (M::w_c - 1u) : (w1 - 1u), sh1 = 32u * (w1 + 1u) - e1;
    const uint mask = (M::L == 32u) ? 0xFFFFFFFFu : ((1u << M::L) - 1u);
    const uint lo0 = simd_shuffle(tw, ushort(p0)), hi0 = simd_shuffle(tw, ushort(w0));
    const uint xv0 = ((sh0 == 0u) ? hi0 : ((hi0 >> sh0) | (lo0 << (32u - sh0)))) & mask;
    const uint lo1 = simd_shuffle(tw, ushort(p1)), hi1 = simd_shuffle(tw, ushort(w1));
    const uint xv1 = ((sh1 == 0u) ? hi1 : ((hi1 >> sh1) | (lo1 << (32u - sh1)))) & mask;
    const uint a0 = xv0 * TF_FQ2_K0[s0 & 3u], a1 = xv1 * TF_FQ2_K0[s1 & 3u];
    q0 = (M::fam == TF_FQ2_Q2) ? tf_fq2_nib(a0)
                               : (tf_fq2_nib(a0) + ((xv0 * TF_FQ2_K1[s0 & 3u]) & 0x0F0F0F0Fu));
    q1 = (M::fam == TF_FQ2_Q2) ? tf_fq2_nib(a1)
                               : (tf_fq2_nib(a1) + ((xv1 * TF_FQ2_K1[s1 & 3u]) & 0x0F0F0F0Fu));
  }
  if (M::f_bits == 1u) {
    const uint fw0 = simd_shuffle(tw, ushort(M::w_c + (s0 >> 3u)));
    const uint fw1 = simd_shuffle(tw, ushort(M::w_c + (s1 >> 3u)));
    q0 += M::delta * ((fw0 >> (s0 & 7u)) & 0x01010101u);
    q1 += M::delta * ((fw1 >> (s1 & 7u)) & 0x01010101u);
  } else if (M::f_bits == 2u) {
    const uint fw0 = simd_shuffle(tw, ushort(M::w_c + (s0 >> 2u)));
    const uint fw1 = simd_shuffle(tw, ushort(M::w_c + (s1 >> 2u)));
    q0 += M::delta * ((fw0 >> (2u * (s0 & 3u))) & 0x03030303u);
    q1 += M::delta * ((fw1 >> (2u * (s1 & 3u))) & 0x03030303u);
  }
}

inline uint tf_fq2_state_dyn(const device uint* cw, TfFitq2Spec s, uint step) {
  const uint e = (step + 1u) * s.kS;
  const uint w = (e - 1u) >> 5u;
  const uint prev = (w == 0u) ? (s.w_c - 1u) : (w - 1u);
  const uint sh = 32u * (w + 1u) - e;
  const ulong comb = (ulong(tf_fq2_rd_u32(cw, prev)) << 32u) | ulong(tf_fq2_rd_u32(cw, w));
  const ulong mask = (s.L == 32u) ? 0xFFFFFFFFul : ((1ul << s.L) - 1ul);
  return uint((comb >> sh) & mask);
}

inline uint tf_fq2_fine_dyn(const device uint* wf, uint f_bits, uint t) {
  if (f_bits == 0u) return 0u;
  if (f_bits == 1u) return tf_fq2_fine<1u>(wf, t);
  if (f_bits == 2u) return tf_fq2_fine<2u>(wf, t);
  if (f_bits == 3u) return tf_fq2_fine<3u>(wf, t);
  return tf_fq2_fine<4u>(wf, t);
}

inline uint tf_fq2_step_dyn_u4(const device uint* tile, TfFitq2Spec s, uint t) {
  const uint xv = tf_fq2_state_dyn(tile, s, t);
  const uint a = xv * TF_FQ2_K0[t & 3u];
  const uint b = xv * TF_FQ2_K1[t & 3u];
  uint cv = tf_fq2_nib(a);
  if (s.fam == TF_FQ2_Q3) cv += (b & 0x0F0F0F0Fu);
  else if (s.fam == TF_FQ2_Q4) cv += tf_fq2_nib(b);
  return s.sc * cv + s.delta * tf_fq2_fine_dyn(tile + s.w_c, s.f_bits, t);
}

inline uint4 tf_fq2_step_dyn_row(const device uint* tile, TfFitq2Spec s, uint r) {
  const uint t0 = r << 2u;
  if (s.V == 4u) {
    return uint4(tf_fq2_step_dyn_u4(tile, s, t0), tf_fq2_step_dyn_u4(tile, s, t0 + 1u),
                 tf_fq2_step_dyn_u4(tile, s, t0 + 2u), tf_fq2_step_dyn_u4(tile, s, t0 + 3u));
  }
  if (s.V == 8u) {
    const uint st = r << 1u;
    const uint xv0 = tf_fq2_state_dyn(tile, s, st), xv1 = tf_fq2_state_dyn(tile, s, st + 1u);
    const uint a0 = xv0 * TF_FQ2_K0[st & 3u], b0 = xv0 * TF_FQ2_K1[st & 3u];
    const uint a1 = xv1 * TF_FQ2_K0[(st + 1u) & 3u], b1 = xv1 * TF_FQ2_K1[(st + 1u) & 3u];
    if (s.fam == TF_FQ2_U4_V8)
      return uint4(s.sc * (a0 & 0x0F0F0F0Fu), s.sc * ((a0 >> 4u) & 0x0F0F0F0Fu),
                   s.sc * (a1 & 0x0F0F0F0Fu), s.sc * ((a1 >> 4u) & 0x0F0F0F0Fu));
    return uint4(s.sc * tf_fq2_nib(a0), s.sc * tf_fq2_nib(b0),
                 s.sc * tf_fq2_nib(a1), s.sc * tf_fq2_nib(b1));
  }
  const uint xv = tf_fq2_state_dyn(tile, s, r);
  const uint a = xv * TF_FQ2_K0[r & 3u];
  const uint src = (s.fam == TF_FQ2_V16_TERN) ? (a - ((a >> 1u) & 0x55555555u)) : a;
  const uint m = 0x03030303u;
  return uint4(s.sc * (src & m), s.sc * ((src >> 2u) & m),
               s.sc * ((src >> 4u) & m), s.sc * ((src >> 6u) & m));
}

// Verification kernel: decodes ntiles consecutive tiles of code to row-major [ntiles, 256] uchar.
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_fitq2_unpack_tiles(const device uint* tiles [[buffer(0)]], device uchar* out [[buffer(1)]],
                                  constant uint& code [[buffer(2)]], constant uint& ntiles [[buffer(3)]],
                                  uint tid [[thread_position_in_grid]]) {
  if (tid >= ntiles || code >= 15u) return;
  const TfFitq2Spec s = TF_FQ2_SPECS[code];
  const device uint* tile = tiles + ulong(tid) * s.W;
  device uchar* dst = out + ulong(tid) * 256u;
  const uint nsteps = 256u / s.V;
  for (uint t = 0u; t < nsteps; ++t) {
    const uint xv = tf_fq2_state_dyn(tile, s, t);
    const uint a = xv * TF_FQ2_K0[t & 3u];
    const uint b = xv * TF_FQ2_K1[t & 3u];
    if (s.fam == TF_FQ2_Q2 || s.fam == TF_FQ2_Q3 || s.fam == TF_FQ2_Q4) {
      uint cv = tf_fq2_nib(a);
      if (s.fam == TF_FQ2_Q3) cv += (b & 0x0F0F0F0Fu);
      else if (s.fam == TF_FQ2_Q4) cv += tf_fq2_nib(b);
      tf_fq2_wr_u32(dst + 4u * t, s.sc * cv + s.delta * tf_fq2_fine_dyn(tile + s.w_c, s.f_bits, t));
    } else if (s.fam == TF_FQ2_U4_V8 || s.fam == TF_FQ2_Q2_V8) {
      const uint w0 = (s.fam == TF_FQ2_U4_V8) ? (a & 0x0F0F0F0Fu) : tf_fq2_nib(a);
      const uint w1 = (s.fam == TF_FQ2_U4_V8) ? ((a >> 4u) & 0x0F0F0F0Fu) : tf_fq2_nib(b);
      tf_fq2_wr_u32(dst + 8u * t, s.sc * w0);
      tf_fq2_wr_u32(dst + 8u * t + 4u, s.sc * w1);
    } else {
      const uint src = (s.fam == TF_FQ2_V16_TERN) ? (a - ((a >> 1u) & 0x55555555u)) : a;
      const uint m = 0x03030303u;
      tf_fq2_wr_u32(dst + 16u * t + 0u, s.sc * (src & m));
      tf_fq2_wr_u32(dst + 16u * t + 4u, s.sc * ((src >> 2u) & m));
      tf_fq2_wr_u32(dst + 16u * t + 8u, s.sc * ((src >> 4u) & m));
      tf_fq2_wr_u32(dst + 16u * t + 12u, s.sc * ((src >> 6u) & m));
    }
  }
}

// Fast register-resident tile unpack to 256 signed int8_t (q - 128) in threadgroup [16, 16].
template <uint CODE>
inline void tf_fq2_unpack_tile_i8_tg(const device uint* tile, uint lane, threadgroup int8_t* dst, uint ld) {
  using M = TfFitq2Meta<CODE>;
  const uint bias = 0x80808080u;
  if (M::V == 4u && M::W <= 32u && M::f_bits <= 2u && M::sc == 1u) {
    uint q0, q1;
    tf_fq2_step2_v4_shuf<CODE>(tile, lane, q0, q1);
    const uint r0 = lane >> 2u, c4 = (lane & 3u) << 2u;
    *reinterpret_cast<threadgroup uint*>(dst + r0 * ld + c4) = q0 ^ bias;
    *reinterpret_cast<threadgroup uint*>(dst + (r0 + 8u) * ld + c4) = q1 ^ bias;
  } else if (M::V == 4u) {
    for (uint i = 0u; i < 2u; ++i) {
      const uint t = lane + 32u * i;
      const uint r = t >> 2u, c4 = (t & 3u) << 2u;
      *reinterpret_cast<threadgroup uint*>(dst + r * ld + c4) = tf_fq2_step_v4<CODE>(tile, t) ^ bias;
    }
  } else if (M::V == 8u) {
    const uint r = lane >> 1u, c8 = (lane & 1u) << 3u;
    *reinterpret_cast<threadgroup uint2*>(dst + r * ld + c8) = tf_fq2_step_v8<CODE>(tile, lane) ^ uint2(bias);
  } else if (lane < 16u) {
    *reinterpret_cast<threadgroup uint4*>(dst + lane * ld) = tf_fq2_step_v16<CODE>(tile, lane) ^ uint4(bias);
  }
}

inline void tf_fq2_unpack_tile_i8_dyn_tg(uint code, const device uint* tile, uint lane,
                                         threadgroup int8_t* dst, uint ld) {
  const TfFitq2Spec s = TF_FQ2_SPECS[code];
  const uint bias = 0x80808080u;
  if (lane < 16u) {
    const uint4 q = tf_fq2_step_dyn_row(tile, s, lane) ^ uint4(bias);
    *reinterpret_cast<threadgroup uint4*>(dst + lane * ld) = q;
  }
}

// Fast tile unpack to 256 signed int8_t (q - 128) in device [16, 16] at stride ld.
template <uint CODE>
inline void tf_fq2_unpack_tile_i8_dev(const device uint* tile, uint lane, device int8_t* dst, uint ld) {
  using M = TfFitq2Meta<CODE>;
  const uint bias = 0x80808080u;
  if (M::V == 4u && M::W <= 32u && M::f_bits <= 2u && M::sc == 1u) {
    uint q0, q1;
    tf_fq2_step2_v4_shuf<CODE>(tile, lane, q0, q1);
    const uint r0 = lane >> 2u, c4 = (lane & 3u) << 2u;
    tf_fq2_wr_u32(reinterpret_cast<device uchar*>(dst + r0 * ld + c4), q0 ^ bias);
    tf_fq2_wr_u32(reinterpret_cast<device uchar*>(dst + (r0 + 8u) * ld + c4), q1 ^ bias);
  } else if (M::V == 4u) {
    for (uint i = 0u; i < 2u; ++i) {
      const uint t = lane + 32u * i;
      const uint r = t >> 2u, c4 = (t & 3u) << 2u;
      tf_fq2_wr_u32(reinterpret_cast<device uchar*>(dst + r * ld + c4), tf_fq2_step_v4<CODE>(tile, t) ^ bias);
    }
  } else if (lane < 16u) {
    const TfFitq2Spec s = TF_FQ2_SPECS[CODE];
    const uint4 q = tf_fq2_step_dyn_row(tile, s, lane) ^ uint4(bias);
    device uchar* o = reinterpret_cast<device uchar*>(dst + lane * ld);
    tf_fq2_wr_u32(o + 0u, q.x);
    tf_fq2_wr_u32(o + 4u, q.y);
    tf_fq2_wr_u32(o + 8u, q.z);
    tf_fq2_wr_u32(o + 12u, q.w);
  }
}

inline void tf_fq2_unpack_tile_i8_dyn_dev(uint code, const device uint* tile, uint lane,
                                          device int8_t* dst, uint ld) {
  const TfFitq2Spec s = TF_FQ2_SPECS[code];
  const uint bias = 0x80808080u;
  if (lane < 16u) {
    const uint4 q = tf_fq2_step_dyn_row(tile, s, lane) ^ uint4(bias);
    device uchar* o = reinterpret_cast<device uchar*>(dst + lane * ld);
    tf_fq2_wr_u32(o + 0u, q.x);
    tf_fq2_wr_u32(o + 4u, q.y);
    tf_fq2_wr_u32(o + 8u, q.z);
    tf_fq2_wr_u32(o + 12u, q.w);
  }
}

inline void tf_fq2_write_half4(threadgroup half* o, uint q4, float centre) {
  o[0] = half(float(q4 & 0xFFu) - centre);
  o[1] = half(float((q4 >> 8u) & 0xFFu) - centre);
  o[2] = half(float((q4 >> 16u) & 0xFFu) - centre);
  o[3] = half(float(q4 >> 24u) - centre);
}

// Fast tile unpack to 256 half (float(q) - centre) in threadgroup [16, 16] for Metal 3.2 path.
template <uint CODE>
inline void tf_fq2_unpack_tile_f16_tg(const device uint* tile, uint lane, threadgroup half* dst, uint ld) {
  using M = TfFitq2Meta<CODE>;
  const float centre = float(M::centre256) * (1.0f / 256.0f);
  if (M::V == 4u) {
    for (uint i = 0u; i < 2u; ++i) {
      const uint t = lane + 32u * i;
      tf_fq2_write_half4(dst + (t >> 2u) * ld + ((t & 3u) << 2u), tf_fq2_step_v4<CODE>(tile, t), centre);
    }
  } else if (M::V == 8u) {
    const uint2 q8 = tf_fq2_step_v8<CODE>(tile, lane);
    threadgroup half* o = dst + (lane >> 1u) * ld + ((lane & 1u) << 3u);
    tf_fq2_write_half4(o, q8.x, centre);
    tf_fq2_write_half4(o + 4u, q8.y, centre);
  } else if (lane < 16u) {
    const uint4 q16 = tf_fq2_step_v16<CODE>(tile, lane);
    threadgroup half* o = dst + lane * ld;
    tf_fq2_write_half4(o + 0u, q16.x, centre);
    tf_fq2_write_half4(o + 4u, q16.y, centre);
    tf_fq2_write_half4(o + 8u, q16.z, centre);
    tf_fq2_write_half4(o + 12u, q16.w, centre);
  }
}

inline void tf_fq2_unpack_tile_f16_dyn_tg(uint code, const device uint* tile, uint lane,
                                          threadgroup half* dst, uint ld) {
  const TfFitq2Spec s = TF_FQ2_SPECS[code];
  const float centre = float(s.centre256) * (1.0f / 256.0f);
  if (lane < 16u) {
    const uint4 q = tf_fq2_step_dyn_row(tile, s, lane);
    threadgroup half* o = dst + lane * ld;
    tf_fq2_write_half4(o + 0u, q.x, centre);
    tf_fq2_write_half4(o + 4u, q.y, centre);
    tf_fq2_write_half4(o + 8u, q.z, centre);
    tf_fq2_write_half4(o + 12u, q.w, centre);
  }
}

#endif
