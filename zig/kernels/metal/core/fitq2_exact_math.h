// Exact 128-bit single-RNE rounding and 384-bit Kulisch math for CPU and Metal.
#ifndef TF_FITQ2_EXACT_MATH_H
#define TF_FITQ2_EXACT_MATH_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define FQ2_INLINE inline
#define FQ2_U32 uint
#define FQ2_I32 int
#define FQ2_U64 ulong
#define FQ2_I64 long
#define FQ2_BITS_TO_F32(u) as_type<float>(u)
#define FQ2_F32_TO_BITS(f) as_type<uint>(f)
FQ2_INLINE FQ2_U64 fq2_mulhi_u64(FQ2_U64 a, FQ2_U64 b) {
  const FQ2_U64 a0 = a & 0xFFFFFFFFul, a1 = a >> 32u, b0 = b & 0xFFFFFFFFul, b1 = b >> 32u;
  const FQ2_U64 p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  const FQ2_U64 mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFul) + (p10 & 0xFFFFFFFFul);
  return p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
}
#define FQ2_MULHI_U64(a, b) fq2_mulhi_u64(a, b)
#define FQ2_CLZ_U64(x) clz(x)
#define FQ2_CTZ_U32(x) ctz(x)
#define FQ2_CLZ_U32(x) clz(x)
#else
#include <cstdint>
#include <cstring>
#define FQ2_INLINE static inline
#define FQ2_U32 uint32_t
#define FQ2_I32 int32_t
#define FQ2_U64 uint64_t
#define FQ2_I64 int64_t
FQ2_INLINE float fq2_bits_to_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
FQ2_INLINE uint32_t fq2_f32_to_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
#define FQ2_BITS_TO_F32(u) fq2_bits_to_f32(u)
#define FQ2_F32_TO_BITS(f) fq2_f32_to_bits(f)
#define FQ2_MULHI_U64(a, b) ((uint64_t)(((__uint128_t)(a) * (__uint128_t)(b)) >> 64))
#define FQ2_CLZ_U64(x) ((uint32_t)__builtin_clzll(x))
#define FQ2_CTZ_U32(x) ((uint32_t)__builtin_ctz(x))
#define FQ2_CLZ_U32(x) ((uint32_t)__builtin_clz(x))
#endif

// Round nonzero signed 128-bit (hi, lo) * 2^exp2 * unit * s_row to RNE FP32.
FQ2_INLINE float fq2_round_u128_prod_to_f32(
    FQ2_U64 mag_hi, FQ2_U64 mag_lo, FQ2_U32 neg, FQ2_I32 exp2, float unit, float s_row) {
  const FQ2_U32 ub = FQ2_F32_TO_BITS(unit);
  const FQ2_U32 sb = FQ2_F32_TO_BITS(s_row);
  const FQ2_U32 sign = ((ub ^ sb) >> 31u) ^ neg;
  const FQ2_U32 u_eb = (ub >> 23u) & 0xFFu;
  const FQ2_U32 s_eb = (sb >> 23u) & 0xFFu;
  if (u_eb == 0xFFu || s_eb == 0xFFu) return FQ2_BITS_TO_F32(0x7FC00000u);
  FQ2_U32 u_m = ub & 0x7FFFFFu;
  FQ2_I32 u_e = (u_eb == 0u) ? -149 : (FQ2_I32(u_eb) - 150);
  if (u_eb != 0u) u_m |= 0x800000u;
  FQ2_U32 s_m = sb & 0x7FFFFFu;
  FQ2_I32 s_e = (s_eb == 0u) ? -149 : (FQ2_I32(s_eb) - 150);
  if (s_eb != 0u) s_m |= 0x800000u;

  const FQ2_U64 p = FQ2_U64(u_m) * FQ2_U64(s_m);
  FQ2_U64 w0 = mag_lo * p;
  FQ2_U64 c0 = FQ2_MULHI_U64(mag_lo, p);
  FQ2_U64 t1 = mag_hi * p;
  FQ2_U64 c1 = FQ2_MULHI_U64(mag_hi, p);
  FQ2_U64 w1 = t1 + c0;
  FQ2_U64 w2 = c1 + (w1 < c0 ? 1ul : 0ul);
  FQ2_I32 e = exp2 + u_e + s_e;

  if ((w2 | w1 | w0) == 0ul) return FQ2_BITS_TO_F32(sign << 31u);
  if (w2 != 0ul) {
    FQ2_U32 s = 64u - FQ2_CLZ_U64(w2);
    FQ2_U64 st = (w0 != 0ul) ? 1ul : 0ul;
    FQ2_U64 nw0 = (w0 >> s) | (w1 << (64u - s)) | st;
    FQ2_U64 nw1 = (w1 >> s) | (w2 << (64u - s));
    w0 = nw0; w1 = nw1; e += FQ2_I32(s);
  }
  const FQ2_U32 lz = (w1 != 0ul) ? FQ2_CLZ_U64(w1) : (64u + FQ2_CLZ_U64(w0));
  const FQ2_I32 msb = 127 - FQ2_I32(lz);
  FQ2_I32 out_e = e + msb;
  FQ2_I32 sh = msb - 23;
  if (out_e < -126) {
    const FQ2_I32 sub_sh = (-149) - e;
    if (sub_sh > 128) return FQ2_BITS_TO_F32(sign << 31u);
    sh = sub_sh;
  }
  FQ2_U32 m24 = 0u, rbit = 0u, sticky = 0u;
  if (sh <= 0) {
    m24 = FQ2_U32(w0 << FQ2_U32(-sh));
  } else if (sh < 64) {
    const FQ2_U32 us = FQ2_U32(sh);
    m24 = FQ2_U32((w0 >> us) | (w1 << (64u - us)));
    rbit = FQ2_U32((w0 >> (us - 1u)) & 1ul);
    sticky = (us > 1u) ? ((w0 & ((1ul << (us - 1u)) - 1ul)) != 0ul ? 1u : 0u) : 0u;
  } else if (sh == 64) {
    m24 = FQ2_U32(w1);
    rbit = FQ2_U32((w0 >> 63u) & 1ul);
    sticky = ((w0 & 0x7FFFFFFFFFFFFFFFul) != 0ul) ? 1u : 0u;
  } else if (sh < 128) {
    const FQ2_U32 us = FQ2_U32(sh - 64);
    m24 = FQ2_U32(w1 >> us);
    rbit = FQ2_U32((w1 >> (us - 1u)) & 1ul);
    sticky = (w0 != 0ul) ? 1u : 0u;
    if (us > 1u) sticky |= ((w1 & ((1ul << (us - 1u)) - 1ul)) != 0ul ? 1u : 0u);
  } else if (sh == 128) {
    m24 = 0u;
    rbit = FQ2_U32(w1 >> 63u);
    sticky = (((w1 & 0x7FFFFFFFFFFFFFFFul) | w0) != 0ul) ? 1u : 0u;
  }
  if (rbit != 0u && (sticky != 0u || (m24 & 1u) != 0u)) m24 += 1u;
  if (out_e < -126) {
    if (m24 >= 0x800000u) return FQ2_BITS_TO_F32((sign << 31u) | (1u << 23u) | (m24 & 0x7FFFFFu));
    return FQ2_BITS_TO_F32((sign << 31u) | m24);
  }
  if (m24 >= 0x1000000u) { m24 >>= 1u; out_e += 1; }
  if (out_e > 127) return FQ2_BITS_TO_F32((sign << 31u) | 0x7F800000u);
  return FQ2_BITS_TO_F32((sign << 31u) | (FQ2_U32(out_e + 127) << 23u) | (m24 & 0x7FFFFFu));
}

FQ2_INLINE float fq2_exact_round_i64_to_f32(FQ2_I64 mant, FQ2_I32 exp2, float unit, float s_row) {
  const FQ2_U32 ub = FQ2_F32_TO_BITS(unit), sb = FQ2_F32_TO_BITS(s_row);
  if (((ub >> 23u) & 0xFFu) == 0xFFu || ((sb >> 23u) & 0xFFu) == 0xFFu)
    return FQ2_BITS_TO_F32(0x7FC00000u);
  if (mant == 0l || unit == 0.0f || s_row == 0.0f) return 0.0f;
  const FQ2_U32 neg = (mant < 0l) ? 1u : 0u;
  const FQ2_U64 mag = neg ? (FQ2_U64(0) - FQ2_U64(mant)) : FQ2_U64(mant);
  return fq2_round_u128_prod_to_f32(0ul, mag, neg, exp2, unit, s_row);
}

FQ2_INLINE float fq2_exact_round_i128_to_f32(
    FQ2_I64 hi, FQ2_U64 lo, FQ2_I32 exp2, float unit, float s_row) {
  const FQ2_U32 ub = FQ2_F32_TO_BITS(unit), sb = FQ2_F32_TO_BITS(s_row);
  if (((ub >> 23u) & 0xFFu) == 0xFFu || ((sb >> 23u) & 0xFFu) == 0xFFu)
    return FQ2_BITS_TO_F32(0x7FC00000u);
  if ((hi == 0l && lo == 0ul) || unit == 0.0f || s_row == 0.0f) return 0.0f;
  const FQ2_U32 neg = (hi < 0l) ? 1u : 0u;
  FQ2_U64 mlo = lo, mhi = FQ2_U64(hi);
  if (neg) { mlo = ~mlo + 1ul; mhi = ~mhi + (mlo == 0ul ? 1ul : 0ul); }
  return fq2_round_u128_prod_to_f32(mhi, mlo, neg, exp2, unit, s_row);
}

struct Fq2Kulisch { FQ2_U32 w[12]; };

#ifdef __METAL_VERSION__
#define FQ2_REF thread Fq2Kulisch&
#define FQ2_CREF thread const Fq2Kulisch&
#else
#define FQ2_REF Fq2Kulisch&
#define FQ2_CREF const Fq2Kulisch&
#endif

FQ2_INLINE void fq2_kulisch_zero(FQ2_REF k) {
  for (int i = 0; i < 12; ++i) k.w[i] = 0u;
}

FQ2_INLINE void fq2_kulisch_add_i64_at(FQ2_REF k, FQ2_I64 val, FQ2_I32 bit_pos) {
  if (val == 0l) return;
  const FQ2_U32 neg = (val < 0l) ? 1u : 0u;
  const FQ2_U64 mag = neg ? (FQ2_U64(0) - FQ2_U64(val)) : FQ2_U64(val);
  const FQ2_I32 wi = bit_pos >> 5;
  const FQ2_U32 bi = FQ2_U32(bit_pos & 31);
  FQ2_U64 parts[3];
  parts[0] = (mag << bi) & 0xFFFFFFFFul;
  parts[1] = ((mag << bi) >> 32u) & 0xFFFFFFFFul;
  parts[2] = (bi == 0u) ? 0ul : (mag >> (64u - bi));
  if (!neg) {
    FQ2_U64 carry = 0ul;
    for (int i = 0; i < 3; ++i) {
      int idx = wi + i;
      if (idx >= 0 && idx < 12) {
        FQ2_U64 s = FQ2_U64(k.w[idx]) + parts[i] + carry;
        k.w[idx] = FQ2_U32(s);
        carry = s >> 32u;
      }
    }
    for (int idx = wi + 3; idx < 12 && carry != 0ul; ++idx) {
      if (idx >= 0) {
        FQ2_U64 s = FQ2_U64(k.w[idx]) + carry;
        k.w[idx] = FQ2_U32(s);
        carry = s >> 32u;
      }
    }
  } else {
    FQ2_U64 borrow = 0ul;
    for (int i = 0; i < 3; ++i) {
      int idx = wi + i;
      if (idx >= 0 && idx < 12) {
        FQ2_U64 sub = parts[i] + borrow;
        FQ2_U64 cur = FQ2_U64(k.w[idx]);
        if (cur >= sub) { k.w[idx] = FQ2_U32(cur - sub); borrow = 0ul; }
        else { k.w[idx] = FQ2_U32(cur + 0x100000000ul - sub); borrow = 1ul; }
      }
    }
    for (int idx = wi + 3; idx < 12 && borrow != 0ul; ++idx) {
      if (idx >= 0) {
        FQ2_U64 cur = FQ2_U64(k.w[idx]);
        if (cur >= borrow) { k.w[idx] = FQ2_U32(cur - borrow); borrow = 0ul; }
        else { k.w[idx] = FQ2_U32(cur + 0x100000000ul - borrow); borrow = 1ul; }
      }
    }
  }
}

FQ2_INLINE FQ2_U32 fq2_kulisch_add_f32_mul_i32(FQ2_REF k, FQ2_U32 x_bits, FQ2_I32 coeff) {
  if (coeff == 0) return 0u;
  const FQ2_U32 eb = (x_bits >> 23u) & 0xFFu;
  const FQ2_U32 mant = x_bits & 0x7FFFFFu;
  const FQ2_U32 sgn = x_bits >> 31u;
  if (eb == 0xFFu) {
    if (mant != 0u) return 4u;
    return (sgn ^ (coeff < 0 ? 1u : 0u)) ? 2u : 1u;
  }
  if (eb == 0u && mant == 0u) return 0u;
  FQ2_U32 m24 = (eb == 0u) ? mant : (mant | 0x800000u);
  FQ2_I32 e = (eb == 0u) ? -149 : (FQ2_I32(eb) - 150);
  const FQ2_U32 tz = FQ2_CTZ_U32(m24);
  m24 >>= tz;
  e += FQ2_I32(tz);
  const FQ2_I64 val = (sgn ? -FQ2_I64(m24) : FQ2_I64(m24)) * FQ2_I64(coeff);
  fq2_kulisch_add_i64_at(k, val, e + 150);
  return 0u;
}

FQ2_INLINE float fq2_kulisch_round_to_f32(FQ2_CREF k, FQ2_U32 nf_mask, float unit, float s_row) {
  if (nf_mask != 0u) {
    if ((nf_mask & 4u) != 0u || (nf_mask & 3u) == 3u) return FQ2_BITS_TO_F32(0x7FC00000u);
    const FQ2_U32 ub = FQ2_F32_TO_BITS(unit), sb = FQ2_F32_TO_BITS(s_row);
    if (((ub >> 23u) & 0xFFu) == 0xFFu || ((sb >> 23u) & 0xFFu) == 0xFFu) return FQ2_BITS_TO_F32(0x7FC00000u);
    if (unit == 0.0f || s_row == 0.0f) return FQ2_BITS_TO_F32(0x7FC00000u);
    const FQ2_U32 inf_neg = ((nf_mask & 2u) != 0u ? 1u : 0u) ^ ((ub ^ sb) >> 31u);
    return FQ2_BITS_TO_F32((inf_neg << 31u) | 0x7F800000u);
  }
  const FQ2_U32 neg = (k.w[11] >> 31u) & 1u;
  FQ2_U32 m[12];
  if (neg) {
    FQ2_U64 carry = 1ul;
    for (int i = 0; i < 12; ++i) {
      FQ2_U64 v = FQ2_U64(~k.w[i]) + carry;
      m[i] = FQ2_U32(v); carry = v >> 32u;
    }
  } else {
    for (int i = 0; i < 12; ++i) m[i] = k.w[i];
  }
  int top = -1;
  for (int i = 11; i >= 0; --i) if (m[i] != 0u) { top = i; break; }
  if (top < 0) {
    const FQ2_U32 ub = FQ2_F32_TO_BITS(unit), sb = FQ2_F32_TO_BITS(s_row);
    if (((ub >> 23u) & 0xFFu) == 0xFFu || ((sb >> 23u) & 0xFFu) == 0xFFu)
      return FQ2_BITS_TO_F32(0x7FC00000u);
  }
  if (top < 0 || unit == 0.0f || s_row == 0.0f) return 0.0f;
  const FQ2_I32 msb_bit = top * 32 + (31 - FQ2_I32(FQ2_CLZ_U32(m[top])));
  FQ2_I32 low_bit = msb_bit - 126;
  if (low_bit < 0) low_bit = 0;
  const FQ2_I32 lw = low_bit >> 5;
  const FQ2_U32 lb = FQ2_U32(low_bit & 31);
  FQ2_U32 ext[4] = {0u, 0u, 0u, 0u};
  for (int i = 0; i < 4; ++i) {
    int idx = lw + i;
    FQ2_U32 lo_w = (idx >= 0 && idx < 12) ? m[idx] : 0u;
    FQ2_U32 hi_w = (idx + 1 >= 0 && idx + 1 < 12) ? m[idx + 1] : 0u;
    ext[i] = (lb == 0u) ? lo_w : ((lo_w >> lb) | (hi_w << (32u - lb)));
  }
  FQ2_U32 sticky = 0u;
  for (int i = 0; i < lw; ++i) if (m[i] != 0u) sticky = 1u;
  if (lb != 0u && lw >= 0 && lw < 12 && (m[lw] & ((1u << lb) - 1u)) != 0u) sticky = 1u;
  if (sticky != 0u) ext[0] |= 1u;
  const FQ2_U64 mlo = FQ2_U64(ext[0]) | (FQ2_U64(ext[1]) << 32u);
  const FQ2_U64 mhi = FQ2_U64(ext[2]) | (FQ2_U64(ext[3]) << 32u);
  return fq2_round_u128_prod_to_f32(mhi, mlo, neg, low_bit - 150, unit, s_row);
}

#endif
