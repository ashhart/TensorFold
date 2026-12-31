// Shared MXFP4/NVFP4 E2M1 nibble decode and E8M0 scale helpers across Metal families.
#ifndef TF_CORE_FP4_E8M0_H
#define TF_CORE_FP4_E8M0_H

// Two E2M1 codes of a byte as half bits scaled by 2^-14 (0.5 is a half subnormal), low nibble first.
inline float2 k3_fp4_pair(uint b) {
  const uint mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
  const uint signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
  return float2(as_type<half2>(mags | signs));
}

// Eight E2M1 codes of a 32-bit word as four half2 planes scaled by 2^-14: (n0,n4), (n1,n5), (n2,n6), (n3,n7).
inline void k3_fp4_planes4(uint w, thread half2& a, thread half2& b, thread half2& c, thread half2& d) {
  const uint even = ((w & 0x07070707u) << 1u) | ((w & 0x08080808u) << 4u);
  const uint odd  = ((w & 0x70707070u) >> 3u) | (w & 0x80808080u);
  a = as_type<half2>((even & 0x00ff00ffu) << 8u);
  b = as_type<half2>((odd & 0x00ff00ffu) << 8u);
  c = as_type<half2>(even & 0xff00ff00u);
  d = as_type<half2>(odd & 0xff00ff00u);
}

// Eight E2M1 codes of a 32-bit word in nibble order into out[0..7], bit-identical to four k3_fp4_pair calls.
inline void k3_fp4_unpack8(uint w, thread float* out) {
  half2 a, b, c, d;
  k3_fp4_planes4(w, a, b, c, d);
  out[0] = float(a.x);
  out[1] = float(b.x);
  out[2] = float(c.x);
  out[3] = float(d.x);
  out[4] = float(a.y);
  out[5] = float(b.y);
  out[6] = float(c.y);
  out[7] = float(d.y);
}

// E8M0 scale 2^(e-127) times 2^14 (undoing k3_fp4_pair's scale): exact for e in 0..240.
inline float k3_e8m0(uchar e) {
  return as_type<float>((uint(e) + 14u) << 23);
}

// Split-scale fma(p * 2^14 * 2^(e-127), 1, acc): exact for every E8M0 byte except 255 (NaN).
inline float k3_scaled_fma(float p, uchar e, float acc) {
  if (e - 1u < 240u) return fma(p, k3_e8m0(e), acc);
  if (e == 255u) return NAN;
  const int d = int(e) - 127, d1 = d / 2;
  return fma(p * 16384.0f * as_type<float>(uint(d1 + 127) << 23), as_type<float>(uint(d - d1 + 127) << 23), acc);
}

#endif
