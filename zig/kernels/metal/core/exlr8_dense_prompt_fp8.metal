#if defined(TF_SIMD_FRAGS) && defined(TF_GLM_M3_FAST)
kernel void tf_exlr8_fp8_prompt_64x64_f32(const device uchar* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                                          const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
                                          constant TfDenseRows& a [[buffer(4)]], device float* Y [[buffer(5)]],
                                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                          uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup half xs[64u * 40u], ws[64u * 40u];
  tf_fp8_64x64_impl<false>(X, W, jobs, groups, a, Y, sg, lane, tid, tg, xs, ws);
}

kernel void tf_exlr8_fp8_prompt_64x64_xh(const device uchar* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                                         const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
                                         constant TfDenseRows& a [[buffer(4)]], device float* Y [[buffer(5)]],
                                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                         uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup half xs[64u * 40u], ws[64u * 40u];
  tf_fp8_64x64_impl<true>(X, W, jobs, groups, a, Y, sg, lane, tid, tg, xs, ws);
}
#endif
