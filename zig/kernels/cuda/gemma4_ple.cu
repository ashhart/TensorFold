// Gemma 4's own image: the E-series per-layer inputs (cuda_ple.zig); the steps are gemma4_ple.cuh's.

#include <cuda_bf16.h>
#include <stdint.h>
#include "gemma4_ple.cuh"

// out [rows, parts 256] from projected rows p and table rows t (packed alike); 64 threads a (row, part).
extern "C" __global__ void __launch_bounds__(64) tf_gemma4_ple_rows(const __nv_bfloat16* __restrict__ p,
                                                                    const __nv_bfloat16* __restrict__ t,
                                                                    const __nv_bfloat16* __restrict__ w,
                                                                    __nv_bfloat16* __restrict__ out, int parts,
                                                                    float scale, float token, float mix, float eps) {
    tf_ple::rows(p, t, w, out, parts, scale, token, mix, eps, 0);
}

#include "../metal/core/exlr8_codebooks.h"
#include "../metal/core/exlr8_dense_v4.h"
struct TfGemmaDenseJob {
  unsigned format, out0, outs, in0, ins, out_total, in_total, x_col, y_col, pad0, pad1, pad2;
  uint64_t w, s;
};

// Each selected token row keeps the core's ordered FP32 row-trellis reconstruction through the trained token scale.
extern "C" __global__ void __launch_bounds__(256) tf_gemma4_exlr8_lookup(const unsigned* ids,
    const unsigned char* weights, TfGemmaDenseJob j, float* out, unsigned rows) {
  const uint64_t at = uint64_t(blockIdx.x) * 256u + threadIdx.x;
  if (at >= uint64_t(rows) * j.ins) return;
  out[at] = tf_e8_dense_v4(weights, j.format, ids[at / j.ins], j.in0 + at % j.ins,
      j.out_total, j.in_total, j.w, j.s, j.pad0);
}

// The tied BF16 table's exact stored value times the trained BF16 embedding scale, then activation rounding.
extern "C" __global__ void __launch_bounds__(256) tf_gemma4_exlr8_embed(const unsigned* ids,
    const __nv_bfloat16* table, __nv_bfloat16* out, unsigned hidden, unsigned rows, float scale) {
  const uint64_t at = uint64_t(blockIdx.x) * 256u + threadIdx.x;
  if (at < uint64_t(rows) * hidden)
    out[at] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(table[uint64_t(ids[at / hidden]) * hidden + at % hidden]), scale));
}

// The per-layer table remains FP32 until its trained multiplication; the original BF16 specialization is unchanged.
extern "C" __global__ void __launch_bounds__(64) tf_gemma4_ple_exlr8(const __nv_bfloat16* p,
    const float* t, const __nv_bfloat16* w, __nv_bfloat16* out, int parts,
    float scale, float token, float mix, float eps) {
  tf_ple::rows(p, t, w, out, parts, scale, token, mix, eps, 0);
}
