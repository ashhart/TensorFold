// DeepSeek V4.1's compressor on Metal: the ratio-2 pool, the compressed KV's FP4 round trip and the index-key packing.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

inline uint tf_c_slot(const device int* RS, uint r) { return TF_CTL == 6 ? 0u : uint(RS[r]); }

// Exact bf16 index-key copy into dest row D[g.y] (< 0 skips), preserving real CUDA exports' E4M3 grid.
inline void tf_c_copy_bf16_row(const device bfloat* X, device bfloat* Y, const device int* D, uint dim, uint2 g) {
  if (g.x >= dim) return;
  const int at = D[g.y];
  if (at < 0) return;
  Y[ulong(at) * dim + g.x] = X[ulong(g.y) * dim + g.x];
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_c_copy_bf16(
    const device bfloat* X [[buffer(0)]], device bfloat* Y [[buffer(1)]], const device int* D [[buffer(2)]],
    constant uint& dim [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  tf_c_copy_bf16_row(X, Y, D, dim, g);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_c_copy_bf16_segs(
    const device bfloat* X [[buffer(0)]], const device int* D [[buffer(1)]], constant uint& dim [[buffer(2)]],
    const device TfDsv41Seg* SG [[buffer(3)]], const device int* RS [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  tf_c_copy_bf16_row(X, (device bfloat*)SG[tf_c_slot(RS, g.y)].keys, D, dim, g);
}
