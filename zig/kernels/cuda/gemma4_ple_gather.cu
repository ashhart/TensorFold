// Opt-in fused Gemma 4 per-layer gather (TF_CUDA_GEMMA4_FUSED_PLE_GATHER): gemma4_ple.cuh's steps, rows read in place.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "gemma4_ple.cuh"

namespace tf_ple_gather {

__device__ __forceinline__ float widen(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float widen(__half v) { return __half2float(v); }

// out [rows, parts 256] from p (packed alike) and table values at ids[row] * stride + (first + part) * 256.
template <typename Table>
__device__ __forceinline__ void rows(const unsigned* __restrict__ ids, const __nv_bfloat16* __restrict__ p,
                                     const Table* __restrict__ table, const __nv_bfloat16* __restrict__ w,
                                     __nv_bfloat16* __restrict__ out, unsigned* fault, int parts, int first,
                                     long long stride, unsigned vocab, float scale, float token, float mix, float eps) {
    __shared__ float sums[2];
    const unsigned id = ids[blockIdx.x];
    if (id >= vocab) {  // the whole block leaves: no write, and the host reads the fault word
        if (threadIdx.x == 0) atomicOr(fault, 1u);
        return;
    }
    const long long base = ((long long)blockIdx.x * parts + blockIdx.y) * 256 + threadIdx.x * 4;
    const long long from = (long long)id * stride + (long long)(first + (int)blockIdx.y) * 256 + threadIdx.x * 4;
    const int lane = threadIdx.x & 31;
    float x[4];
    float acc = 0.0f;
    for (int i = 0; i < 4; i++) {
        x[i] = tf_ple::rb(__fmul_rn(__bfloat162float(p[base + i]), scale));
        acc = __fadd_rn(acc, __fmul_rn(x[i], x[i]));
    }
    for (int s = 1; s < 32; s <<= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, s));
    if (lane == 0) sums[threadIdx.x >> 5] = acc;
    __syncthreads();
    const float mean = __fadd_rn(__fdiv_rn(__fadd_rn(sums[0], sums[1]), 256.0f), eps);
    const float inv = (float)(1.0 / sqrt((double)mean));
    for (int i = 0; i < 4; i++) {
        const int k = threadIdx.x * 4 + i;
        const float y = tf_ple::rb(__fmul_rn(__bfloat162float(w[k]), tf_ple::rb(__fmul_rn(x[i], inv))));
        const float tt = tf_ple::rb(__fmul_rn(widen(table[from + i]), token));
        out[base + i] = __float2bfloat16_rn(__fmul_rn(tf_ple::rb(__fadd_rn(y, tt)), mix));
    }
}

}  // namespace tf_ple_gather

// Grid (rows, parts), 64 threads a (row, part), as tf_gemma4_ple_rows; one symbol for each stored table element.
extern "C" __global__ void __launch_bounds__(64) tf_gemma4_ple_gather_bf16(const unsigned* __restrict__ ids,
    const __nv_bfloat16* __restrict__ p, const __nv_bfloat16* __restrict__ table, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out, unsigned* fault, int parts, int first, long long stride, unsigned vocab,
    float scale, float token, float mix, float eps) {
    tf_ple_gather::rows(ids, p, table, w, out, fault, parts, first, stride, vocab, scale, token, mix, eps);
}

extern "C" __global__ void __launch_bounds__(64) tf_gemma4_ple_gather_f16(const unsigned* __restrict__ ids,
    const __nv_bfloat16* __restrict__ p, const __half* __restrict__ table, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out, unsigned* fault, int parts, int first, long long stride, unsigned vocab,
    float scale, float token, float mix, float eps) {
    tf_ple_gather::rows(ids, p, table, w, out, fault, parts, first, stride, vocab, scale, token, mix, eps);
}
