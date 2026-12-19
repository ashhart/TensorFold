// The image towers' shared glue: bf16 rounding, threadgroup sum and max, row softmax, LayerNorm, linear bias.
#include <metal_stdlib>
using namespace metal;
inline float tf_vis_bf(float x) { return float(bfloat(x)); }

// One threadgroup's sum of every thread's `v` (n threads, at most 1024), returned to all of them.
inline float tf_vis_sum(float v, threadgroup float* part, uint n, uint lane, uint sg) {
  v = simd_sum(v);
  if (lane == 0) part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float s = lane < (n + 31) / 32 ? part[lane] : 0.0f;
    s = simd_sum(s);
    if (lane == 0) part[32] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float out = part[32];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return out;
}

// One threadgroup's largest `v` (n threads, at most 1024), returned to all of them.
inline float tf_vis_max(float v, threadgroup float* part, uint n, uint lane, uint sg) {
  v = simd_max(v);
  if (lane == 0) part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float s = lane < (n + 31) / 32 ? part[lane] : -INFINITY;
    s = simd_max(s);
    if (lane == 0) part[32] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float out = part[32];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return out;
}

// A softmax kernel's body: row `row` of S [*, n] (fp32) to softmax(s[i] SCALE) in place, precise exps, tn threads.
#define TF_VIS_SOFTMAX_BODY(SCALE)                                                                                 \
  threadgroup float part[33];                                                                                      \
  device float* s = S + ulong(row) * n;                                                                            \
  float m = -INFINITY;                                                                                             \
  for (uint i = t; i < n; i += tn) m = max(m, s[i] SCALE);                                                         \
  m = simd_max(m);                                                                                                 \
  if (lane == 0) part[sg] = m;                                                                                     \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                                                 \
  if (sg == 0) {                                                                                                   \
    float v = lane < (tn + 31) / 32 ? part[lane] : -INFINITY;                                                      \
    v = simd_max(v);                                                                                               \
    if (lane == 0) part[32] = v;                                                                                   \
  }                                                                                                                \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                                                 \
  m = part[32];                                                                                                    \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                                                 \
  float z = 0.0f;                                                                                                  \
  for (uint i = t; i < n; i += tn) {                                                                               \
    const float e = metal::precise::exp(s[i] SCALE - m);                                                           \
    s[i] = e;                                                                                                      \
    z += e;                                                                                                        \
  }                                                                                                                \
  const float inv = 1.0f / tf_vis_sum(z, part, tn, lane, sg);                                                      \
  for (uint i = t; i < n; i += tn) s[i] *= inv;

// LayerNorm, one rounding: STATS the row's mean and inv over IN(i), OUT yr[i] = bf16((IN(i) - mean) * inv * w + b).
#define TF_VIS_LAYER_NORM_STATS(IN)                                                                                \
  threadgroup float part[33];                                                                                      \
  float s = 0.0f;                                                                                                  \
  for (uint i = t; i < p.width; i += n) s += IN(i);                                                                \
  const float mean = tf_vis_sum(s, part, n, lane, sg) / float(p.width);                                            \
  float v = 0.0f;                                                                                                  \
  for (uint i = t; i < p.width; i += n) {                                                                          \
    const float d = IN(i) - mean;                                                                                  \
    v += d * d;                                                                                                    \
  }                                                                                                                \
  const float inv = metal::precise::rsqrt(tf_vis_sum(v, part, n, lane, sg) / float(p.width) + p.eps);
#define TF_VIS_LAYER_NORM_OUT(IN)                                                                                  \
  for (uint i = t; i < p.width; i += n) yr[i] = bfloat((IN(i) - mean) * inv * float(w[i]) + float(b[i]));
// IN for a kernel whose row of x is xr.
#define TF_VIS_ROW(i) float(xr[i])

// Kernel NAME: y[r, c] = bf16(y + b[c]), a linear layer's bias after its rounded product; grid (width, rows).
#define TF_VIS_BIAS(NAME)                                                                                          \
  [[kernel]] void NAME(device bfloat* y [[buffer(0)]], const device bfloat* b [[buffer(1)]],                       \
      constant uint& width [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {                                  \
    const ulong i = ulong(at.y) * width + at.x;                                                                    \
    y[i] = bfloat(float(y[i]) + float(b[at.x]));                                                                   \
  }

// Kernel NAME: x[i] = bf16(x[i] + y[i]), 1D in-place bf16 elementwise add.
#define TF_VIS_ADD(NAME)                                                                                           \
  [[kernel]] void NAME(device bfloat* x [[buffer(0)]], const device bfloat* y [[buffer(1)]],                       \
      uint i [[thread_position_in_grid]]) {                                                                        \
    x[i] = bfloat(float(x[i]) + float(y[i]));                                                                      \
  }

// erf to fp32's need for bf16 outputs (Abramowitz and Stegun 7.1.26, |error| < 1.5e-7).
inline float tf_vis_erf(float x) {
  const float a = fabs(x), t = 1.0f / (1.0f + 0.3275911f * a);
  const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
  const float e = 1.0f - poly * metal::precise::exp(-a * a);
  return x < 0.0f ? -e : e;
}

inline float tf_vis_gelu_erf(float v) { return 0.5f * v * (1.0f + tf_vis_erf(v * 0.70710678118654752f)); }

// x * sigmoid(1.702 * x) in bf16 ops (CLIP / Step-5 quick_gelu).
inline bfloat tf_vis_quick_gelu(float v) {
  const float a = tf_vis_bf(1.702f * v);
  const float sg = tf_vis_bf(1.0f / (1.0f + metal::precise::exp(-a)));
  return bfloat(v * sg);
}
