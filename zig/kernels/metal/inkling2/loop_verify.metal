[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_loop_gates_verify(
    const device float* h [[buffer(0)]], const device float* m [[buffer(1)]],
    const device bfloat* down [[buffer(2)]], const device bfloat* forget [[buffer(3)]],
    const device bfloat* gain [[buffer(4)]], device float* out [[buffer(5)]],
    constant InkLoopArgs& a [[buffer(6)]], uint t [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sums[2 * 8], inverse[2];
  threadgroup float4 zeta4[INKLING_LOOP_RANK / 4];
  threadgroup uint4 normalized_words[2 * INKLING_LOOP_H / 8];
  ink_loop_gates(h, m + size_t(row) * (INKLING_LOOP_MESSAGES - 1u) * INKLING_LOOP_H, down, forget, gain, out, a, t, row, lane, sums, inverse, zeta4, normalized_words);
}
