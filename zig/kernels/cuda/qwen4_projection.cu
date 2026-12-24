// BF16-activation projections over raw BF16, MLX4/8, FP8 and NVFP4 checkpoint layouts.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#define TF_INLINE __device__ __forceinline__
#define TF_DATA
#define TF_INDEX unsigned long long
#define TF_FROM_BITS __uint_as_float
#define TF_TO_BITS __float_as_uint
#define TF_LDEXP ldexpf
#define TF_FMA __fmaf_rn
#define TF_HALF(bits) __half2float(__ushort_as_half(bits))
#include "../metal/core/weight_only.h"
#include "torch_ops/argmax_order.h"

template<int CONTROL>
__device__ __forceinline__ void tf_wo_run(const unsigned short* x, const unsigned char* w,
    const unsigned char* s, const unsigned char* b, unsigned short* out, TfWeightOnly p, int repetition) {
    const int row = blockIdx.y, lane = threadIdx.x & 31;
    const int col = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (col >= p.n || row >= p.rows) return;
    float total = 0.0f;
    for (int first = 0; first < p.k; first += p.group) {
        float partial = tf_wo_partial(x, w, s, b, p, row, col, first, lane, CONTROL);
        for (int offset = 16; offset; offset >>= 1) {
            partial += __shfl_xor_sync(0xffffffffu, partial, offset);
            if (CONTROL == 4) partial = tf_wo_bf(tf_wo_round(partial));
        }
        total += partial;
        if (CONTROL == 4) total = tf_wo_bf(tf_wo_round(total));
    }
    if (CONTROL == 1 && isnan(total)) total = 0.0f;
    if (CONTROL == 2) total += float(repetition);
    if (lane == 0) out[(TF_INDEX)row * p.n + col] = tf_wo_round(total);
}
#define TF_WO_KERNEL(NAME, CONTROL) \
extern "C" __global__ void __launch_bounds__(128) NAME(const unsigned short* x, const unsigned char* w, \
const unsigned char* s, const unsigned char* b, unsigned short* out, TfWeightOnly p, int repetition) { \
    tf_wo_run<CONTROL>(x, w, s, b, out, p, repetition); \
}
TF_WO_KERNEL(tf_qwen4_projection, 0)
TF_WO_KERNEL(tf_qwen4_projection_bad_nan, 1)
TF_WO_KERNEL(tf_qwen4_projection_bad_repeat, 2)
TF_WO_KERNEL(tf_qwen4_projection_bad_tail, 3)
TF_WO_KERNEL(tf_qwen4_projection_bad_sums, 4)

#include "common/glue_math.cuh"

// Four warps mix one channel, retaining Qwen4's 64-element projection groups and XOR order.
template<int CONTROL>
__device__ __forceinline__ void qwen4_hcn_upmix_run(
    const unsigned short* x, const unsigned char* weights, const unsigned short* scales,
    const unsigned short* biases, const unsigned short* normed, unsigned short* mixed, int mlx8) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int stream = warp & 3, channel = blockIdx.x * 2 + warp / 4;
    const int col = stream * 2048 + channel, row = blockIdx.y;
    __shared__ float terms[8];
    float total = 0.0f;
#pragma unroll
    for (int group = 0; group < 4; ++group) {
        const int k = group * 64 + lane;
        float w0, w1;
        if (mlx8) {
            const float scale = tf_wo_bf(scales[col * 4 + group]);
            const float bias = tf_wo_bf(biases[col * 4 + group]);
            w0 = __fmaf_rn(float(weights[col * 256 + k]), scale, bias);
            w1 = __fmaf_rn(float(weights[col * 256 + k + 32]), scale, bias);
        } else {
            const unsigned short* w = reinterpret_cast<const unsigned short*>(weights) + col * 256;
            w0 = tf_wo_bf(w[k]);
            w1 = tf_wo_bf(w[k + 32]);
        }
        float partial = __fmaf_rn(tf_wo_bf(x[row * 256 + k]), w0, 0.0f);
        partial = __fmaf_rn(tf_wo_bf(x[row * 256 + k + 32]), w1, partial);
#pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            partial = __fadd_rn(partial, __shfl_xor_sync(0xffffffffu, partial, offset));
        total = __fadd_rn(total, partial);
    }
    if (!lane) terms[warp] = tf_glue::hc_mix_term(CONTROL ? total : tf_wo_bf(tf_wo_round(total)), tf_wo_bf(normed[row * 8192 + col]));
    __syncthreads();
    if (threadIdx.x < 2) {
        const int i = threadIdx.x;
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) sum = __fadd_rn(sum, terms[i * 4 + s]);
        mixed[row * 2048 + blockIdx.x * 2 + i] = __bfloat16_as_ushort(__float2bfloat16_rn(__fdiv_rn(sum, 4.0f)));
    }
}
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_hcn_upmix_k256(
    const unsigned short* x, const unsigned char* weights, const unsigned short* scales,
    const unsigned short* biases, const unsigned short* normed, unsigned short* mixed, int mlx8) {
    qwen4_hcn_upmix_run<0>(x, weights, scales, biases, normed, mixed, mlx8);
}
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_hcn_upmix_k256_raw(
    const unsigned short* x, const unsigned char* weights, const unsigned short* scales,
    const unsigned short* biases, const unsigned short* normed, unsigned short* mixed, int mlx8) {
    qwen4_hcn_upmix_run<1>(x, weights, scales, biases, normed, mixed, mlx8);
}

// Copy y into the packed rows with one block row per input row.
extern "C" __global__ void tf_qwen4_pack_columns(const unsigned short* y, unsigned short* out, int n, int width, int col) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[(TF_INDEX)blockIdx.y * (TF_INDEX)width + (TF_INDEX)(col + i)] = y[(TF_INDEX)blockIdx.y * (TF_INDEX)n + (TF_INDEX)i];
}

#include "qwen4_projection_fast_math.cuh"
#include "qwen4_projection_fast.cuh"
#include "qwen4_projection_tiles.cuh"
#include "qwen4_projection_argmax.cuh"
#include "qwen4_hcn_rows.cuh"
#include "qwen4_projection_tc.cuh"
