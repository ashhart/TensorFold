// Inkling 2 Mini EXLR8 routed experts, after experts.metal: job selection (exlr8_jobs.h), then ink2_act on gate and up.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_exlr8_jobs(
    device const Ink2Exlr8Descriptor* descriptors [[buffer(0)]], device const int* picks [[buffer(1)]],
    constant uint& experts [[buffer(2)]], device Ink2Exlr8Job* gu [[buffer(3)]], device Ink2Exlr8Job* down [[buffer(4)]],
    device uint* members [[buffer(5)]], device uint* suh [[buffer(6)]], device uint* sv [[buffer(7)]],
    constant uint& slots [[buffer(8)]], uint i [[thread_position_in_grid]]) {
  ink2_exlr8_select(descriptors, picks, experts, gu, down, members, suh, sv, i, slots);
}

// gate and up as the projection rounded them to bf16; the same softcapped SwiGLU as the NVFP4 and MXFP8 experts
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_exlr8_act(
    device const bfloat* gate [[buffer(0)]], device const bfloat* up [[buffer(1)]], device bfloat* out [[buffer(2)]],
    constant uint& count [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  out[i] = ink2_act(float(gate[i]), float(up[i]));
}
