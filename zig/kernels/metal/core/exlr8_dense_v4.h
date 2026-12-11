// Specification-defined dense additions; FP32 weight decode shared by CUDA, Metal and host qualification.
#ifndef TF_EXLR8_DENSE_V4_H
#define TF_EXLR8_DENSE_V4_H
#if defined(__METAL_VERSION__)
#define TF_E8_DATA device
#define TF_E8_FMA(a,b,c) fma(a,b,c)
#elif defined(__CUDACC__)
#define TF_E8_DATA
#define TF_E8_FMA(a,b,c) fmaf(a,b,c)
#else
#define TF_E8_DATA
#define TF_E8_FMA(a,b,c) __builtin_fmaf(a,b,c)
#endif
TF_E8_INLINE float tf_e8_power(unsigned e) {
  return TF_E8_FLOAT(e == 0u ? 0x00400000u : e == 255u ? 0x7F800000u : e << 23);
}
TF_E8_INLINE float tf_e8_scaled(float value, unsigned e) {
  const unsigned bits = TF_E8_BITS(value), a = bits & 0x7FFFFFFFu, sign = bits & 0x80000000u;
  if (!a || a >= 0x7F800000u) return value;
  const int exponent = int(a >> 23) + int(e) - 127;
  if (exponent >= 255) return TF_E8_FLOAT(sign | 0x7F800000u);
  if (exponent > 0) return TF_E8_FLOAT(sign | (unsigned(exponent) << 23) | (a & 0x7FFFFFu));
  // E4M3/E2M1 have at most four significand bits; this shift of at most ten drops only zero bits.
  return TF_E8_FLOAT(sign | (((a & 0x7FFFFFu) | 0x800000u) >> unsigned(1 - exponent)));
}
TF_E8_INLINE float tf_e8_scale(const TF_E8_DATA unsigned char* w, TfExlr8U64 at) {
  return tf_e8_half(unsigned(w[at]) | (unsigned(w[at + 1]) << 8));
}
TF_E8_INLINE float tf_e8_dense_v4(const TF_E8_DATA unsigned char* W, unsigned format, unsigned o, unsigned i,
    unsigned outs, unsigned ins, TfExlr8U64 w, TfExlr8U64 s, unsigned tag) {
  const TfExlr8U64 oi = TfExlr8U64(o) * ins + i;
  if (format & 4096u) {
    const unsigned g = format & 255u;
    const TfExlr8U64 at = format & 256u ? (TfExlr8U64(i / 128u) * outs + o) * 128u + i % 128u : oi;
    const unsigned q = W[w + at];
    return float(q < 128u ? int(q) : int(q) - 256) * tf_e8_scale(W, s + 2u * (at / g));
  }
  if (format == 8u || format == 264u) {
    const TfExlr8U64 at = format == 264u ? (TfExlr8U64(i / 128u) * outs + o) * 128u + i % 128u : oi;
    const TfExlr8U64 sc = format == 264u ?
        (TfExlr8U64(i / 128u) * ((outs + 31u) / 32u) + o / 32u) * 4u + i % 128u / 32u :
        TfExlr8U64(o / 32u) * ((ins + 31u) / 32u) + i / 32u;
    return tf_e8_scaled(tf_e8_value(W[w + at]), W[s + sc]);
  }
  if (format == 131075u) {
    return tf_e8_scaled(tf_e8_value(W[w + oi]), W[s + TfExlr8U64(o) * (ins / 32u) + i / 32u]);
  }
  if (format == 13u) {
    const unsigned byte = W[w + oi / 2u], code = i & 1u ? byte >> 4 : byte & 15u;
    const unsigned a = code & 7u;
    const float v = a < 4u ? float(a) * 0.5f : a < 6u ? float(a - 2u) : float(2u * a - 8u);
    return tf_e8_scaled(code & 8u ? -v : v, W[s + TfExlr8U64(o) * (ins / 32u) + i / 32u]);
  }
  // Row trellis rotates one 128-value run. Keep the same 128-term FMA chain as the host materializer.
  const unsigned h = tf_exlr8_v4_halves(tag), tile_bytes = 16u * h, n = 4u * h;
  const TF_E8_DATA unsigned char* bytes = W + w + TfExlr8U64(o) * (ins / 256u) * tile_bytes + i / 256u * tile_bytes;
  float sum = 0.0f;
  for (unsigned k = 0; k < 128u; ++k) {
    const unsigned p = (i % 256u / 128u) * 128u + k, lane = p / 8u;
    const unsigned first = tf_exlr8_v4_start(tag, lane) / 32u;
    unsigned int words[3];
    for (unsigned a = 0; a < 3u; ++a) {
      const unsigned at = 4u * ((first + a) % n);
      words[a] = unsigned(bytes[at]) | (unsigned(bytes[at + 1]) << 8) |
                 (unsigned(bytes[at + 2]) << 16) | (unsigned(bytes[at + 3]) << 24);
    }
    float values[8];
    tf_exlr8_v4_unpack(tag, words[0], words[1], words[2], lane, values);
    unsigned parity = k & (i % 128u);
    parity ^= parity >> 4; parity ^= parity >> 2; parity ^= parity >> 1;
    const float had = parity & 1u ? -0x1.6A09E6p-4f : 0x1.6A09E6p-4f;
    sum = TF_E8_FMA(had, values[p % 8u], sum);
  }
  return (tf_e8_scale(W, s + 2u * i) * sum) * tf_e8_scale(W, s + 2u * (ins + o));
}
#endif
