// Shared threadgroup RMS norm reduction and row scaling with explicit rounding modes (#2251).
constant constexpr int TF_RMS_BF16_MID = 0;       // bf16(w * bf16(x * inv))
constant constexpr int TF_RMS_FP32_MUL = 1;       // bf16(w * (x * inv))
constant constexpr int TF_RMS_GEMMA_ONE_PLUS = 2; // bf16(x * inv * (1 + w))

inline float tf_rms_inv(float sum, uint width, float eps, uint t, uint n, threadgroup float* part) {
  sum = simd_sum(sum);
  if (t % 32 == 0) part[t / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < n / 32; ++s) total += part[s];
  return precise::rsqrt(total / float(width) + eps);
}

template <int RoundMode>
inline bfloat tf_rms_scale(float x, float inv, float w) {
  if (RoundMode == TF_RMS_BF16_MID) return bfloat(w * float(bfloat(x * inv)));
  if (RoundMode == TF_RMS_FP32_MUL) return bfloat(w * (x * inv));
  return bfloat(x * inv * (1.0f + w));
}

template <int RoundMode, typename T>
inline void tf_rms_norm_row_sum(const device T* x, const device bfloat* w, uint width, float eps,
                                device bfloat* out, float sum, uint t, uint n, threadgroup float* part) {
  const float inv = tf_rms_inv(sum, width, eps, t, n, part);
  for (uint i = t; i < width; i += n) out[i] = tf_rms_scale<RoundMode>(float(x[i]), inv, float(w[i]));
}

template <int RoundMode, typename T>
inline void tf_rms_norm_row(const device T* x, const device bfloat* w, uint width, float eps,
                            device bfloat* out, uint t, uint n, threadgroup float* part) {
  float sum = 0.0f;
  for (uint i = t; i < width; i += n) sum = fma(float(x[i]), float(x[i]), sum);
  tf_rms_norm_row_sum<RoundMode>(x, w, width, eps, out, sum, t, n, part);
}
