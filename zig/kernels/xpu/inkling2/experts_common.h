// Inkling 2 routed experts on Xe2, shared by the decode and prompt kernels; the geometry arrives as arguments.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_bfloat16_conversions : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable

#define SG 16
#define GRP_N 128  // grp[GRP_N]: the group count ink2_grp_rows writes; grp[GRP_MAP + g]: the group of pick g
#define GRP_MAP 129

inline float bf(ushort v) { return as_float((uint)v << 16); }
// bf16 of f to nearest even; every NaN is 0xffc0, the NaN the DPAS leaves.
inline ushort to_bf(float f) {
  if (isnan(f)) return (ushort)0xffc0;
  uint u = as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (ushort)(u >> 16);
}

// Two bytes of an e4m3 word (bytes b and b + 2) as one half2 of value * 2^-8: exponent and mantissa move up 7 bits.
inline float2 fp8_pair(uint w, uint b) {
  const uint t = (w >> (8 * b)) & 0x00FF00FFu;
  return convert_float2(as_half2(((t & 0x007F007Fu) << 7) | ((t & 0x00800080u) << 8)));
}

// e8m0 byte e as 2^(e - 127) * 2^8 (undoes the codes' 2^-8); the extremes go through ldexp, 255 is NaN.
inline float scale_e8m0(uchar e) {
  if (e == 255) return NAN;
  if (e >= 1 && e <= 246) return as_float((uint)(e + 8) << 23);
  return ldexp(1.0f, (int)e - 119);
}

// Two floats exact in bf16 as the dword of a bf16 pair (low element first).
inline uint pack2(float lo, float hi) { return (as_uint(hi) & 0xffff0000u) | (as_uint(lo) >> 16); }

// Planted faults of the activation (controls)
#ifndef ACT_FAULT
#define ACT_FAULT 0
#endif

// tanh by series near zero and by exp elsewhere, saturated beyond 9; NaN stays NaN.
inline float tanh_fast(float a) {
  const float m = fabs(a);
  if (!(m < 9.0f)) return isnan(a) ? a : copysign(1.0f, a);
  if (m < 0.25f) {
    const float a2 = a * a;
    return a * fma(a2, fma(a2, fma(a2, -17.0f / 315.0f, 2.0f / 15.0f), -1.0f / 3.0f), 1.0f);
  }
  const float t = native_exp(2.0f * a);
  return native_divide(t - 1.0f, t + 1.0f);
}

inline float softcap(float v, float cap) { return tanh_fast(v / cap) * cap; }
inline float sigmoid(float v) { return native_recip(1.0f + native_exp(-v)); }

// SwiGLU of Inkling's experts on the bf16-rounded gate and up: bf16(softcap(g, 4) * sigmoid(g) * softcap(u, 25)).
inline ushort swiglu(float gate, float up) {
  const float g = ACT_FAULT == 1 ? gate : bf(to_bf(gate)), u = ACT_FAULT == 1 ? up : bf(to_bf(up));
  float p = softcap(g, 4.0f) * sigmoid(g);
  if (ACT_FAULT == 3) p = bf(to_bf(p));
  const float r = p * softcap(u, 25.0f);
  if (ACT_FAULT == 2 && !isnan(r)) return (ushort)(as_uint(r) >> 16);
  return to_bf(r);
}

// An output value v of stored row lane: raw fp32 (epi 0), bf16, or for gate_up the SwiGLU of the (gate, up) lane pair.
#define EXP_STORE(SWI, out, o, epi, v, lane)                                    \
  if ((SWI) && (epi) != 0) {                                                    \
    const float u2 = intel_sub_group_shuffle_down(v, v, 1u);                    \
    if (((lane) & 1) == 0) ((__global ushort *)(out))[(o) / 2] = swiglu(v, u2); \
  } else if ((epi) == 0)                                                        \
    ((__global float *)(out))[o] = (v);                                         \
  else                                                                          \
    ((__global ushort *)(out))[o] = to_bf(v);
