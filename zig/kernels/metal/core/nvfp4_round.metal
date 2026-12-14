// NVFP4 round trip of bf16 rows in place, 16 a group, a thread a group (host rule: core/nvfp4_round.zig).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0 // planted faults: 1 e2m1 ties away from zero, 2 a reciprocal multiply for x / y, 3 no rounding
#endif

// fp32 x / y rounded once: the quotient or a neighbour, whichever leaves the smallest exact fma residual.
inline float tf_fp4_div(float x, float y) {
  if (TF_CTL == 2) return x * (1.0f / y);
  const float q = x / y;
  const float lo = nextafter(q, -INFINITY), hi = nextafter(q, INFINITY);
  const float eq = abs(fma(-q, y, x)), el = abs(fma(-lo, y, x)), eh = abs(fma(-hi, y, x));
  return el < eq && el <= eh ? lo : (eh < eq ? hi : q); // an infinity or a NaN: q itself
}

// A group's scale: amax / 6, clamped to [2^-9, 448], to e4m3 by nearest, ties to even (a NaN amax: NaN).
inline float tf_fp4_scale(float amax) {
  if (isnan(amax)) return amax;
  const float s = fmin(fmax(tf_fp4_div(amax, 6.0f), 1.0f / 512.0f), 448.0f);
  const float q = s < 1.0f / 64.0f ? 1.0f / 512.0f : ldexp(1.0f, ilogb(s) - 3); // e4m3's spacing at s
  return rint(s / q) * q;
}

// x / s, the nearest e2m1 magnitude (ties to even, at most 6), times s.
inline float tf_fp4_value(float x, float s) {
  const float q = tf_fp4_div(x, s);
  const float m = fmin(abs(q), 6.0f);
  const float step = m < 2.0f ? 0.5f : (m < 4.0f ? 1.0f : 2.0f);
  const float r = TF_CTL == 1 ? round(m / step) : rint(m / step);
  return copysign(r * step, q) * s;
}

// x [groups][16] bf16 in place (a NaN anywhere: the whole group NaN, as the reference's amax).
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_nvfp4_round(device bfloat* x [[buffer(0)]],
    constant uint& groups [[buffer(1)]], uint g [[thread_position_in_grid]]) {
  if (g >= groups || TF_CTL == 3) return;
  device bfloat* p = x + (size_t)g * 16u;
  float v[16], amax = 0.0f;
  bool nan = false;
  for (uint i = 0; i < 16u; ++i) {
    v[i] = float(p[i]);
    nan = nan || isnan(v[i]);
    amax = fmax(amax, abs(v[i]));
  }
  const float s = tf_fp4_scale(nan ? NAN : amax);
  for (uint i = 0; i < 16u; ++i) p[i] = bfloat(tf_fp4_value(v[i], s));
}
