// MLX's one-row RMS norm (ops/embed_norm.metal, glm_glue.metal and nemotron_glue.metal include it; sources.zig inlines it at load).
inline void tf_rms_row_strided(const device bfloat* src, const device bfloat* gain, device bfloat* dst, float eps,
                               uint width, uint x_stride, uint y_stride, uint w_stride,
                               uint row, uint t, uint sg, uint lane, threadgroup float* sg_sums, threadgroup float* inv_rms) {
  const uint lo = 4 * t;
  src += size_t(row) * x_stride + lo;
  dst += size_t(row) * y_stride + lo;
  gain += size_t(w_stride) * lo;
  const bool whole = lo + 4 <= width;
  float v[4];
  float sq = 0.0f;
  if (whole) {
    for (int j = 0; j < 4; ++j) {
      v[j] = src[j];
      sq += v[j] * v[j];
    }
  } else {
    for (int j = 0; j < 4; ++j) {
      v[j] = lo + j < width ? float(src[j]) : 0.0f;
      sq += v[j] * v[j];
    }
  }
  sq = simd_sum(sq);
  if (sg == 0) sg_sums[lane] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) sg_sums[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const float all = simd_sum(sg_sums[lane]);
    if (lane == 0) inv_rms[0] = metal::precise::rsqrt(all / float(width) + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (whole) {
    for (int j = 0; j < 4; ++j) dst[j] = gain[w_stride * j] * static_cast<bfloat>(v[j] * inv_rms[0]);
  } else {
    for (int j = 0; j < 4; ++j)
      if (lo + j < width) dst[j] = gain[w_stride * j] * static_cast<bfloat>(v[j] * inv_rms[0]);
  }
}
// Rows with unit strides (ops/embed_norm.metal's layout and GLM's heads=1 row).
inline void tf_rms_row(const device bfloat* src, const device bfloat* gain, device bfloat* dst, float eps, uint width,
                       uint row, uint t, uint sg, uint lane, threadgroup float* sg_sums, threadgroup float* inv_rms) {
  tf_rms_row_strided(src, gain, dst, eps, width, width, width, 1, row, t, sg, lane, sg_sums, inv_rms);
}
