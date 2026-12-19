// Shared MXFP4 E2M1 nibble decode and E8M0 scale helpers for Kimi K3 and DeepSeek V4.1.
#ifndef TF_CORE_FP4_E8M0_H
#define TF_CORE_FP4_E8M0_H

// Two E2M1 codes of a byte as half bits scaled by 2^-14 (0.5 is a half subnormal), low nibble first.
inline float2 k3_fp4_pair(uint b) {
  const uint mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
  const uint signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
  return float2(as_type<half2>(mags | signs));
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
