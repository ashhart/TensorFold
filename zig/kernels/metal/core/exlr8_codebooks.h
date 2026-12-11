// FORMAT.md 4376bd61 codebooks, integer FP16/E4M3 rounding and circular tile windows, shared by both backends.
#ifndef TF_EXLR8_CODEBOOKS_H
#define TF_EXLR8_CODEBOOKS_H
#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#define TF_E8_INLINE inline
#define TF_E8_THREAD thread
#define TF_E8_BITS(v) as_type<unsigned>(v)
#define TF_E8_FLOAT(v) as_type<float>(v)
#elif defined(__CUDACC__)
#define TF_E8_INLINE __device__ __forceinline__
#define TF_E8_THREAD
#define TF_E8_BITS(v) __float_as_uint(v)
#define TF_E8_FLOAT(v) __uint_as_float(v)
#else
#define TF_E8_INLINE inline
#define TF_E8_THREAD
inline unsigned tf_e8_host_bits(float v) { unsigned u; __builtin_memcpy(&u, &v, 4); return u; }
inline float tf_e8_host_float(unsigned u) { float v; __builtin_memcpy(&v, &u, 4); return v; }
#define TF_E8_BITS(v) tf_e8_host_bits(v)
#define TF_E8_FLOAT(v) tf_e8_host_float(v)
#endif
#if defined(__METAL_VERSION__)
using TfExlr8U64 = ulong;
#else
using TfExlr8U64 = unsigned long long;
#endif

#if defined(__METAL_VERSION__)
TF_E8_INLINE float tf_e8_half(unsigned h) { return float(as_type<half>(ushort(h))); }
TF_E8_INLINE float tf_e8_half_round(float v) { return float(half(v)); }
#else
TF_E8_INLINE float tf_e8_half(unsigned h) {
  const unsigned sign = (h & 0x8000u) << 16, e = (h >> 10) & 31u;
  unsigned m = h & 1023u;
  if (e == 31u) return TF_E8_FLOAT(sign | 0x7F800000u | (m << 13));
  if (e) return TF_E8_FLOAT(sign | ((e + 112u) << 23) | (m << 13));
  if (!m) return TF_E8_FLOAT(sign);
  unsigned exponent = 113u;
  while (m < 1024u) { m <<= 1; --exponent; }
  return TF_E8_FLOAT(sign | (exponent << 23) | ((m & 1023u) << 13));
}
TF_E8_INLINE float tf_e8_half_round(float v) {
  const unsigned b = TF_E8_BITS(v), a = b & 0x7FFFFFFFu, sign = (b >> 16) & 0x8000u;
  const unsigned e = a >> 23;
  unsigned h;
  if (e >= 143u) h = a > 0x7F800000u ? 0x7E00u : 0x7C00u;
  else if (e >= 113u) h = ((e - 112u) << 10) + (((a & 0x7FFFFFu) + 0xFFFu + ((a >> 13) & 1u)) >> 13);
  else if (e < 102u) h = 0;
  else {
    const unsigned shift = 126u - e, m = (a & 0x7FFFFFu) | 0x800000u;
    const unsigned rem = m & ((1u << shift) - 1u), mid = 1u << (shift - 1u);
    h = (m >> shift) + (rem > mid || (rem == mid && ((m >> shift) & 1u)));
  }
  return tf_e8_half(sign | h);
}
#endif
TF_E8_INLINE unsigned tf_e8_round(float v) {
  const unsigned b = TF_E8_BITS(v), a = b & 0x7FFFFFFFu, sign = (b >> 24) & 128u;
  if (a > 0x7F800000u) return sign | 127u;
  if (a >= 0x43E00000u) return sign | 126u;
  if (a >= 0x3C800000u) {
    const unsigned r = (a + 0x7FFFFu + ((a >> 20) & 1u)) & 0xFFF00000u;
    return sign | (((r >> 23) - 120u) << 3) | ((r >> 20) & 7u);
  }
  const unsigned e = a >> 23;
  if (e < 101u) return sign;
  const unsigned shift = 141u - e;
  const TfExlr8U64 m = (a & 0x7FFFFFu) | 0x800000u;
  const TfExlr8U64 rem = m & ((TfExlr8U64(1) << shift) - TfExlr8U64(1)), mid = TfExlr8U64(1) << (shift - 1u);
  return sign | unsigned((m >> shift) + (rem > mid || (rem == mid && ((m >> shift) & TfExlr8U64(1)))));
}
TF_E8_INLINE float tf_e8_value(unsigned code) {
  if ((code & 127u) == 127u) return TF_E8_FLOAT(((code & 128u) << 24) | 0x7FC00000u);
  const float v = tf_e8_half((code & 127u) << 7) * 256.0f;
  return code & 128u ? -v : v;
}
TF_E8_INLINE unsigned tf_e8_bytes(unsigned x) {
  return (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
}
#if defined(__METAL_VERSION__)
// Native half2 pmcgx/mcg decoders: 8 binades below 0x3B60 keeps operands normal with E4M3 nearest-even at bit 7.
TF_E8_INLINE half2 tf_e8_pmcgx_pair(unsigned state) {
  const uint x = ((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x1B601B60u;
  const uint y = ((state * 0xBCA14C51u) & 0x8FFF8FFFu) ^ 0x1B601B60u;
  const half2 hx = as_type<half2>(x), hy = as_type<half2>(y);
  const uint b = as_type<uint>(hx + half2(hy.y, hy.x));
  return as_type<half2>((b + 0x003F003Fu + ((b >> 7) & 0x00010001u)) & 0xFF80FF80u) * half2(256.0h);
}
TF_E8_INLINE half2 tf_e8_pmcgx_f16_pair(unsigned state) {
  const half2 hx = as_type<half2>(((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u);
  const half2 hy = as_type<half2>(((state * 0xBCA14C51u) & 0x8FFF8FFFu) ^ 0x3B603B60u);
  return hx + half2(hy.y, hy.x);
}
TF_E8_INLINE half tf_e8_round_half_e4m3(half v) {
  const ushort b = as_type<ushort>(half(v * half(0.00390625h)));
  return as_type<half>(ushort((b + 0x003Fu + ((b >> 7) & 1u)) & 0xFF80u)) * half(256.0h);
}
TF_E8_INLINE float tf_exlr8_v4_value(unsigned book, unsigned state, bool odd) {
  const unsigned base = book & 3u;
  if (base == 2u) {
    const half2 p = (book & 4u) ? tf_e8_pmcgx_f16_pair(state) : tf_e8_pmcgx_pair(state);
    return float(odd ? p.y : p.x);
  }
  if (base == 0u) {
    if (book & 4u) {
      const half2 hx = as_type<half2>(((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u);
      return float(half(hx.x + hx.y));
    }
    const half2 hx = as_type<half2>(((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x1B601B60u);
    const ushort b = as_type<ushort>(half(hx.x + hx.y));
    return float(as_type<half>(ushort((b + 0x003Fu + ((b >> 7) & 1u)) & 0xFF80u)) * half(256.0h));
  }
  unsigned sum;
  if (base == 1u) sum = tf_e8_bytes(state * 0x83DCD12Du);
  else {
    const unsigned x = state * 0x13755EC1u, y = state * 0xF8D9B559u;
    sum = tf_e8_bytes(odd ? (x & 0xFFFF0000u) | (y & 0xFFFFu) : (x & 0xFFFFu) | (y & 0xFFFF0000u));
  }
  if (book & 4u) return float(int(sum) - 510) * tf_e8_half(0x1EEEu);
  const half raw = half(float(1024u + sum) * tf_e8_half(0x1EEEu) + tf_e8_half(0xC931u));
  return float(tf_e8_round_half_e4m3(raw));
}
#else
TF_E8_INLINE float tf_exlr8_v4_value(unsigned book, unsigned state, bool odd) {
  const unsigned base = book & 3u;
  float raw;
  if (base == 1u || base == 3u) {
    unsigned sum;
    if (base == 1u) sum = tf_e8_bytes(state * 0x83DCD12Du);
    else {
      const unsigned x = state * 0x13755EC1u, y = state * 0xF8D9B559u;
      sum = tf_e8_bytes(odd ? (x & 0xFFFF0000u) | (y & 0xFFFFu) : (x & 0xFFFFu) | (y & 0xFFFF0000u));
    }
    if (book & 4u) return float(int(sum) - 510) * tf_e8_half(0x1EEEu);
    // Both terms and their sum are integers times 2^-18 of magnitude below 2^22: exact FP32 before one FP16 round.
    raw = tf_e8_half_round(float(1024u + sum) * tf_e8_half(0x1EEEu) + tf_e8_half(0xC931u));
  } else {
    const unsigned x = ((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const unsigned y = ((state * 0xBCA14C51u) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const unsigned a = base == 2u && odd ? x >> 16 : x & 0xFFFFu;
    const unsigned b = base == 2u ? (odd ? y & 0xFFFFu : y >> 16) : x >> 16;
    raw = tf_e8_half_round(tf_e8_half(a) + tf_e8_half(b));
  }
  return book & 4u ? raw : tf_e8_value(tf_e8_round(raw));
}
#endif
// A contract-only descriptor bit plants a nonfinite-input clamp; production descriptors never set it.
TF_E8_INLINE float tf_exlr8_v4_activation(unsigned tag, float v) {
  return (tag & 131072u) && (TF_E8_BITS(v) & 0x7FFFFFFFu) >= 0x7F800000u ? 0.0f : v;
}
TF_E8_INLINE unsigned tf_exlr8_v4_halves(unsigned tag) { return tag & 65536u ? tag & 255u : 2u * tag; }
TF_E8_INLINE unsigned tf_exlr8_v4_book(unsigned tag) { return tag & 65536u ? (tag >> 8) & 7u : 0u; }
TF_E8_INLINE unsigned tf_exlr8_v4_start(unsigned tag, unsigned lane) {
  const unsigned h = tf_exlr8_v4_halves(tag), ring = 128u * h;
  const unsigned raw = tf_exlr8_v4_book(tag) & 2u ? (4u * lane + 1u) * h + ring - 20u :
      (8u * lane + 1u) * h / 2u + ring - 16u;
  return raw >= ring ? raw - ring : raw;
}
TF_E8_INLINE void tf_exlr8_v4_unpack(unsigned tag, unsigned x, unsigned y, unsigned z, unsigned lane,
                                    TF_E8_THREAD float (&w)[8]) {
  const unsigned off = tf_exlr8_v4_start(tag, lane) & 31u;
  const TfExlr8U64 hi = (TfExlr8U64(x) << 32) | y;
  const TfExlr8U64 bits = off ? (hi << off) | ((TfExlr8U64(z) << off) >> 32) : hi;
  const unsigned book = tf_exlr8_v4_book(tag), h = tf_exlr8_v4_halves(tag);
#if defined(__METAL_VERSION__)
  if (book == 2u || book == 6u) {
    for (unsigned j = 0; j < 4u; ++j) {
      const unsigned state = unsigned(bits >> (44u - j * h)) & 0xFFFFFu;
      const half2 p = book == 2u ? tf_e8_pmcgx_pair(state) : tf_e8_pmcgx_f16_pair(state);
      w[2u * j] = float(p.x);
      w[2u * j + 1u] = float(p.y);
    }
    return;
  }
#endif
  const unsigned width = book & 2u ? 20u : 16u;
  for (unsigned n = 0; n < 8u; ++n) {
    const unsigned step = book & 2u ? (n >> 1) * h : (n * h) >> 1;
    const unsigned state = unsigned(bits >> (64u - width - step)) & ((1u << width) - 1u);
    w[n] = tf_exlr8_v4_value(book, state, (n & 1u) != 0u);
  }
}
#endif
