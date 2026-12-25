// Shared Ozaki-II helpers: CRT constants (S=6/7/8), mul1 fastmad decode, unpack, and exact int96 dots.
#include <metal_stdlib>
using namespace metal;

struct TfOzakiEncodeArgs {
  uint rows, k, n, tiles;
  int bx, bw;
  float limit6, limit7;
  uint epoch, pad;
};
static_assert(sizeof(TfOzakiEncodeArgs) == 40, "TfOzakiEncodeArgs ABI mismatch");

// Per-group bindings for the batched dense path (up to 8 wo_a slices at once).
struct TfOzakiBatchArgs {
  ulong trellis[8];
  ulong suh[8];
  ulong svh[8];
  ulong x_addr[8];
  ulong y_addr[8];
  uint norm_slot[8];
  uint groups;
  uint tn_stride;
  ulong a_stride;
  ulong b_stride;
  ulong c_stride;
};
static_assert(sizeof(TfOzakiBatchArgs) == 384, "TfOzakiBatchArgs ABI mismatch");

struct TfOzakiFixupArgs {
  uint rows, k, n, halves, su_signs, sv_signs, has_bias, output_f32;
  uint row_stride, aligned4, epoch, stride_rows;
  ulong x_stride, y_stride, tile_k_stride, tile_n_stride;
};
static_assert(sizeof(TfOzakiFixupArgs) == 80, "TfOzakiFixupArgs ABI mismatch");

inline int tf_ozaki_ceil_log2_pos(float v) {
  if (v <= 0.0f) return 0;
  const uint bits = as_type<uint>(v);
  const int e = int((bits >> 23u) & 0xFFu) - 127;
  return e + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
}

// Least significant bit exponent of a nonzero fp16 value (100 for zero).
inline int tf_ozaki_half_lsb_exp(half h) {
  const ushort bits = as_type<ushort>(h) & 0x7FFFu;
  if (bits == 0u) return 100;
  const uint e = (bits >> 10u) & 0x1Fu;
  const uint m = bits & 0x3FFu;
  if (e == 0u) return -24;
  return int(e) - 25 + int(ctz(1024u + m));
}

// r in [0, m): float reciprocal avoids a 32-bit integer division per element.
inline int tf_ozaki_mod_pos(int c, int m, float invm) {
  int q = int(float(c) * invm);
  int r = c - q * m;
  if (r < 0) r += m;
  if (r < 0) r += m;
  if (r >= m) r -= m;
  if (r >= m) r -= m;
  return r;
}

// Centered residue in [-m/2, (m-1)/2] for even m and [-m/2+1, m/2-1] for odd m.
inline int tf_ozaki_centered(int x, int m, float invm) {
  int r = tf_ozaki_mod_pos(x, m, invm);
  if (r >= (m + 1) / 2) r -= m;
  return r;
}

inline ushort tf_ozaki_mul1_sum(ushort state) {
  const uint x = uint(state) * 0x83DCD12Du;
  const uint bs = (x & 0x00FF00FFu) + ((x >> 8u) & 0x00FF00FFu);
  return ushort((bs * 0x00010001u) >> 16u);
}

inline half tf_ozaki_mul1_f16(ushort state) {
  const uint x = uint(state) * 0x83DCD12Du;
  const uint bs = (x & 0x00FF00FFu) + ((x >> 8u) & 0x00FF00FFu);
  const half hs = as_type<half>(ushort((bs * 0x00010001u + 0x64000000u) >> 16u));
  return fma(hs, as_type<half>(ushort(0x1EEEu)), as_type<half>(ushort(0xC931u)));
}

inline int2 tf_ozaki_wint_alu(ushort sa, ushort sb) {
  const uint xa = uint(sa) * 0x83DCD12Du, xb = uint(sb) * 0x83DCD12Du;
  const uint bsa = (xa & 0x00FF00FFu) + ((xa >> 8u) & 0x00FF00FFu);
  const uint bsb = (xb & 0x00FF00FFu) + ((xb >> 8u) & 0x00FF00FFu);
  const ushort ha = ushort((bsa * 0x00010001u + 0x64000000u) >> 16u);
  const ushort hb = ushort((bsb * 0x00010001u + 0x64000000u) >> 16u);
  const half2 w = fma(as_type<half2>(ushort2(ha, hb)),
                      half2(as_type<half>(ushort(0x1EEEu))),
                      half2(as_type<half>(ushort(0xC931u))));
  return int2(float2(w) * 131072.0f);
}

inline int2 tf_ozaki_wint_hlut(ushort sa, ushort sb, const device half* hl) {
  return int2(float2(half2(hl[sa], hl[sb])) * 131072.0f);
}

inline float tf_ozaki_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void tf_ozaki_hadamard(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d *= 2u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

template <uint B>
inline void tf_ozaki_words(const device uchar* tile, uint lane, bool unaligned, thread uint (&ws)[B + 1u]) {
  const uint s = (lane & 7u) * B;
  if (!unaligned) {
    const device uint* q = reinterpret_cast<const device uint*>(tile);
    for (uint j = 0u; j < B; ++j) ws[1u + j] = q[s + j];
  } else {
    const device ushort* q = reinterpret_cast<const device ushort*>(tile);
    for (uint j = 0u; j < B; ++j) ws[1u + j] = uint(q[2u * (s + j)]) | (uint(q[2u * (s + j) + 1u]) << 16u);
  }
  const uint prev = (lane & ~7u) | ((lane - 1u) & 7u);
  ws[0] = simd_shuffle(ws[B], ushort(prev));
}

template <uint H, uint M>
inline ushort tf_ozaki_state(const thread uint (&ws)[(H / 2u) + 1u]) {
  constexpr uint B = H / 2u;
  constexpr uint bit = 16u + (M + 1u) * B;
  constexpr uint wi = bit >> 5u, off = bit & 31u;
  constexpr uint next = (off <= 16u) ? wi : (wi + 1u);
  constexpr uint left = (off <= 16u) ? 0u : (off - 16u);
  constexpr uint right = (off <= 16u) ? (16u - off) : (48u - off);
  return (off <= 16u) ? ushort(ws[wi] >> right) : ushort((ws[wi] << left) | (ws[next] >> right));
}

// Single trellis element lookup (works for any aligned2 tile layout).
inline ushort tf_ozaki_state_at(const device uchar* tile, uint halves, uint r, uint col) {
  const device ushort* w16 = reinterpret_cast<const device ushort*>(tile);
  const uint ring = 128u * halves;
  const uint p = 8u * (4u * (col & 7u) + ((r & 7u) >> 1u)) + 4u * (col >> 3u) + 2u * (r >> 3u) + (r & 1u);
  const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) >> 1u;
  const uint start = (end + ring - 16u) % ring;
  const uint wi = start >> 5u, off = start & 31u;
  const uint lo = uint(w16[2u * wi]) | (uint(w16[2u * wi + 1u]) << 16u);
  if (off <= 16u) return ushort(lo >> (16u - off));
  const uint wi1 = (wi + 1u == (ring >> 5u)) ? 0u : (wi + 1u);
  const uint hi = uint(w16[2u * wi1]) | (uint(w16[2u * wi1 + 1u]) << 16u);
  return ushort((lo << (off - 16u)) | (hi >> (48u - off)));
}

inline void tf_ozaki_int96_add(thread uint& lo, thread uint& mid, thread int& hi, long prod) {
  const ulong pu = ulong(prod);
  const uint plo = uint(pu);
  const uint pmid = uint(pu >> 32u);
  const int phi = (prod < 0L) ? -1 : 0;
  const uint nlo = lo + plo;
  const uint c0 = (nlo < lo) ? 1u : 0u;
  const uint tmid = mid + pmid;
  const uint c1a = (tmid < mid) ? 1u : 0u;
  const uint nmid = tmid + c0;
  const uint c1b = (nmid < tmid) ? 1u : 0u;
  lo = nlo;
  mid = nmid;
  hi = hi + phi + int(c1a + c1b);
}

// Single IEEE-754 RNE rounding of signed 96-bit fixed-point sum * 2^exp_shift (|S| < 2^72).
inline float tf_ozaki_int96_to_f32_rne_exp(uint lo, uint mid, int hi, int exp_shift) {
  if ((lo | mid | uint(hi)) == 0u) return 0.0f;
  const bool neg = hi < 0;
  uint mlo = lo, mmid = mid, mhi = uint(hi);
  if (neg) {
    mlo = ~mlo + 1u;
    const uint c0 = (mlo == 0u) ? 1u : 0u;
    mmid = ~mmid + c0;
    const uint c1 = (c0 != 0u && mmid == 0u) ? 1u : 0u;
    mhi = ~mhi + c1;
  }
  int msb;
  if (mhi != 0u) msb = 64 + (31 - int(clz(mhi)));
  else if (mmid != 0u) msb = 32 + (31 - int(clz(mmid)));
  else msb = 31 - int(clz(mlo));
  uint sig24;
  if (msb <= 23) {
    sig24 = mlo << uint(23 - msb);
  } else {
    const uint sh = uint(msb - 23);
    bool rbit;
    bool sticky;
    if (sh < 32u) {
      sig24 = (mlo >> sh) | (mmid << (32u - sh));
      rbit = ((mlo >> (sh - 1u)) & 1u) != 0u;
      const uint smask = (sh == 1u) ? 0u : ((1u << (sh - 1u)) - 1u);
      sticky = (mlo & smask) != 0u;
    } else if (sh < 64u) {
      const uint s2 = sh - 32u;
      sig24 = (s2 == 0u) ? mmid : ((mmid >> s2) | (mhi << (32u - s2)));
      rbit = (s2 == 0u) ? ((mlo >> 31u) != 0u) : (((mmid >> (s2 - 1u)) & 1u) != 0u);
      sticky = (s2 == 0u) ? ((mlo & 0x7FFFFFFFu) != 0u)
                          : ((mlo != 0u) || ((mmid & ((1u << (s2 - 1u)) - 1u)) != 0u));
    } else {
      const uint s3 = sh - 64u;
      sig24 = mhi >> s3;
      rbit = (s3 == 0u) ? ((mmid >> 31u) != 0u) : (((mhi >> (s3 - 1u)) & 1u) != 0u);
      sticky = (s3 == 0u) ? ((mlo != 0u) || ((mmid & 0x7FFFFFFFu) != 0u))
                          : ((mlo != 0u) || (mmid != 0u) || ((mhi & ((1u << (s3 - 1u)) - 1u)) != 0u));
    }
    if (rbit && (sticky || ((sig24 & 1u) != 0u))) sig24 += 1u;
    if (sig24 == (1u << 24u)) {
      sig24 >>= 1u;
      msb += 1;
    }
  }
  const uint exp_bits = uint(msb + exp_shift + 127);
  return as_type<float>((neg ? 0x80000000u : 0u) | (exp_bits << 23u) | (sig24 & 0x7FFFFFu));
}

inline float tf_ozaki_int96_to_f32_rne(uint lo, uint mid, int hi) {
  return tf_ozaki_int96_to_f32_rne_exp(lo, mid, hi, -41);
}

// Compile-time S=8 CRT constants (moduli {256,255,253,251,247,241,239,233}, M = product).
constant int TF_OZAKI_MODS[8] = {256, 255, 253, 251, 247, 241, 239, 233};
constant uint TF_OZAKI_INVS[8] = {225u, 83u, 180u, 158u, 68u, 132u, 33u, 115u};
constant float TF_OZAKI_INVM[8] = {
    1.0f / 256.0f, 1.0f / 255.0f, 1.0f / 253.0f, 1.0f / 251.0f,
    1.0f / 247.0f, 1.0f / 241.0f, 1.0f / 239.0f, 1.0f / 233.0f,
};
constant ulong TF_OZAKI_M = 13741755155627516160ul;
constant ulong TF_OZAKI_MHALF = 6870877577813758080ul;
constant ulong TF_OZAKI_MI[8] = {
    53678731076669985ul, 53889235904421632ul, 54315237769278720ul, 54748028508476160ul,
    55634636257601280ul, 57019730936213760ul, 57496883496349440ul, 58977489938315520ul,
};
// S=7 ({256..239}) and S=6 ({256..241}) CRT constants.
constant ulong TF_OZAKI_M7 = 58977489938315520ul;
constant ulong TF_OZAKI_MHALF7 = 29488744969157760ul;
constant uint TF_OZAKI_INVS7[7] = {201u, 214u, 195u, 168u, 36u, 149u, 41u};
constant ulong TF_OZAKI_MI7[7] = {
    230380820071545ul, 231284274267904ul, 233112608451840ul, 234970079435520ul,
    238775262908160ul, 244719875262720ul, 246767740327680ul,
};
constant ulong TF_OZAKI_M6 = 246767740327680ul;
constant ulong TF_OZAKI_MHALF6 = 123383870163840ul;
constant uint TF_OZAKI_INVS6[6] = {167u, 146u, 53u, 243u, 206u, 184u};
constant ulong TF_OZAKI_MI6[6] = {
    963936485655ul, 967716628736ul, 975366562560ul, 983138407680ul,
    999059677440ul, 1023932532480ul,
};
