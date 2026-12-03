// Planted RED controls for Volta (sm_70) kernel contract gates 1, 3, 4, and 5.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include "common/volta_mma.cuh"

// Gate 5 control: __launch_bounds__(256) launched at 512 threads must go RED.
extern "C" __global__ void __launch_bounds__(256) tf_ctl_bounded(const float* X, float* Y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Y[i] = X[i] * 2.0f;
}

// Gate 5 control: 160 live fp32 values a thread launched at 1,024 threads exceeds block register budget.
extern "C" __global__ void tf_ctl_heavy(const float* X, float* Y) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    float v[160];
#pragma unroll
    for (int j = 0; j < 160; ++j) v[j] = X[t * 160 + j];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int j = 0; j < 160; ++j) v[j] = fmaf(v[j], v[(j + 1) % 160], v[(j + 37) % 160]);
    }
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 160; ++j) s += v[j] * v[159 - j];
    Y[t] = s;
}

// Gate 4 control: narrow FP16 accumulation for affine-4 matmul must go RED on FP32 sums.
extern "C" __global__ void __launch_bounds__(256) tf_ctl_volta_qmm4_narrow(
        const __nv_bfloat16* __restrict__ X, const uint32_t* __restrict__ W,
        const __nv_bfloat16* __restrict__ S, const __nv_bfloat16* __restrict__ B,
        __nv_bfloat16* __restrict__ Y, int M, int N, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    const int m = idx / N;
    const int n = idx % N;
    const int kg = K / 64;
    const int k8 = K / 8;
    __half acc = __float2half(0.0f);
    for (int g = 0; g < kg; ++g) {
        const float s = tf_volta::bf2f(reinterpret_cast<const uint16_t*>(S)[n * kg + g]);
        const float b = tf_volta::bf2f(reinterpret_cast<const uint16_t*>(B)[n * kg + g]);
        for (int w = 0; w < 8; ++w) {
            const uint32_t pack = W[n * k8 + g * 8 + w];
            for (int j = 0; j < 8; ++j) {
                const float q = static_cast<float>((pack >> (j * 4)) & 0xFu);
                const float x = tf_volta::bf2f(reinterpret_cast<const uint16_t*>(X)[m * K + g * 64 + w * 8 + j]);
                acc = __hadd(acc, __float2half(x * fmaf(q, s, b)));
            }
        }
    }
    Y[idx] = __float2bfloat16(__half2float(acc));
}

// Gate 1 control: silently replacing non-finite inputs with zero must go RED on Non-finite gate.
extern "C" __global__ void __launch_bounds__(256) tf_ctl_volta_qmm4_drop_nan(
        const __nv_bfloat16* __restrict__ X, const uint32_t* __restrict__ W,
        const __nv_bfloat16* __restrict__ S, const __nv_bfloat16* __restrict__ B,
        __nv_bfloat16* __restrict__ Y, int M, int N, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    const int m = idx / N;
    const int n = idx % N;
    const int kg = K / 64;
    const int k8 = K / 8;
    float acc = 0.0f;
    for (int g = 0; g < kg; ++g) {
        const float s = tf_volta::bf2f(reinterpret_cast<const uint16_t*>(S)[n * kg + g]);
        const float b = tf_volta::bf2f(reinterpret_cast<const uint16_t*>(B)[n * kg + g]);
        for (int w = 0; w < 8; ++w) {
            const uint32_t pack = W[n * k8 + g * 8 + w];
            for (int j = 0; j < 8; ++j) {
                const float q = static_cast<float>((pack >> (j * 4)) & 0xFu);
                float x = tf_volta::bf2f(reinterpret_cast<const uint16_t*>(X)[m * K + g * 64 + w * 8 + j]);
                if (!isfinite(x)) x = 0.0f;
                acc = fmaf(x, fmaf(q, s, b), acc);
            }
        }
    }
    Y[idx] = __float2bfloat16(acc);
}

// Gate 1 control: causal attention using fmaxf swallows NaN scores and must go RED.
extern "C" __global__ void __launch_bounds__(256) tf_ctl_volta_attn_fmaxf(
        const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
        const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O,
        int M, int QH, int KVH, int D, int offset, float scale) {
    const int row = blockIdx.x;
    const int qh = blockIdx.y;
    const int d = threadIdx.x;
    if (row >= M || qh >= QH || d >= D) return;
    const int g = QH / KVH;
    const int kvh = qh / g;
    const int lim = offset + row + 1;
    float mx = -INFINITY;
    for (int t = 0; t < lim; ++t) {
        float dot = 0.0f;
        for (int i = 0; i < D; ++i) {
            dot = fmaf(tf_volta::bf2f(reinterpret_cast<const uint16_t*>(Q)[(row * QH + qh) * D + i]),
                       tf_volta::bf2f(reinterpret_cast<const uint16_t*>(K)[(kvh * (offset + M) + t) * D + i]), dot);
        }
        if (isfinite(dot)) mx = fmaxf(mx, dot * scale);
    }
    float num = 0.0f, den = 0.0f;
    for (int t = 0; t < lim; ++t) {
        float dot = 0.0f;
        for (int i = 0; i < D; ++i) {
            dot = fmaf(tf_volta::bf2f(reinterpret_cast<const uint16_t*>(Q)[(row * QH + qh) * D + i]),
                       tf_volta::bf2f(reinterpret_cast<const uint16_t*>(K)[(kvh * (offset + M) + t) * D + i]), dot);
        }
        if (!isfinite(dot)) continue;
        const float w = expf(dot * scale - mx);
        const float v = tf_volta::bf2f(reinterpret_cast<const uint16_t*>(V)[(kvh * (offset + M) + t) * D + d]);
        den += w;
        if (isfinite(v)) num = fmaf(w, v, num);
    }
    O[(row * QH + qh) * D + d] = __float2bfloat16(den > 0.0f ? (num / den) : 0.0f);
}
