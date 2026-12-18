// Nemotron Decision's opt-in FP8 attention on Spark: per-head e4m3 K and V, per-row Q scales, FP32 online softmax.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "common/qmm_frag.cuh"
#include "mma4.cuh"

namespace tf_nd8 {

using B = __nv_bfloat16;
using U = uint32_t;
using qmm_frag::ldmatrix4;
using qmm_frag::ldmatrix4t;
using mma4::mma_fp8;

__device__ __forceinline__ U pack(float a, float b, float c, float d) {
    U x;
    asm("{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo,%2,%1; "
        "cvt.rn.satfinite.e4m3x2.f32 hi,%4,%3; mov.b32 %0, {lo, hi}; }"
        : "=r"(x) : "f"(a), "f"(b), "f"(c), "f"(d));
    return x;
}

__device__ __forceinline__ float exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float inv(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float max4(float m) {
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    return fmaxf(m, __shfl_xor_sync(~0u, m, 2));
}

// Head-wide positive scales as integer bits. Clear 16 words before the reduction.
extern "C" __global__ void tf_nd8_amax(const B* K, const B* V, U* S, int rows) {
    int h = blockIdx.y;
    const uint4* src = reinterpret_cast<const uint4*>(h < 8 ? K : V);
    U mx = 0;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < rows * 16; i += gridDim.x * 256) {
        uint4 x = src[(i / 16 * 8 + (h & 7)) * 16 + i % 16];
        U a = __vmaxu2(x.x & 0x7fff7fff, x.y & 0x7fff7fff);
        U b = __vmaxu2(x.z & 0x7fff7fff, x.w & 0x7fff7fff);
        mx = __vmaxu2(mx, __vmaxu2(a, b));
    }
    mx = __reduce_max_sync(~0u, max(mx >> 16, mx & 65535u));
    if (!(threadIdx.x & 31)) atomicMax(S + h, __float_as_uint(fmaxf(1.e-12f, __uint_as_float(mx << 16) / 448.f)));
}

// Head-major K and V. Adjacent V bytes are columns from the first and second halves of a 16-column strip.
extern "C" __global__ void tf_nd8_pack(const B* K, const B* V, const U* S, uint4* KV, int rows) {
    int i = blockIdx.x * 256 + threadIdx.x, h = blockIdx.y;
    if (i >= rows * 8) return;
    auto src = reinterpret_cast<const uint4*>(h < 8 ? K : V);
    int a = (i / 8 * 8 + (h & 7)) * 16 + (i % 8) * 2;
    uint4 x[2] = {src[a], src[a + 1]};
    float s = inv(__uint_as_float(S[h]));
    float f[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) f[j] = __bfloat162float(reinterpret_cast<B*>(x)[j]) * s;
    uint4 z;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        reinterpret_cast<U*>(&z)[j] = h < 8 ? pack(f[4 * j], f[4 * j + 1], f[4 * j + 2], f[4 * j + 3]) :
            pack(f[2 * j], f[2 * j + 8], f[2 * j + 1], f[2 * j + 9]);
    }
    KV[h * rows * 8 + i] = z;
}

// One warp per (16 queries, head). Each stage has two independent copy groups, K followed by V.
template <int WARPS, int N, int ST>
__device__ __forceinline__ void attend(const B* __restrict__ Q, const uint4* __restrict__ KV, const U* __restrict__ S,
        B* __restrict__ O, const int4* __restrict__ SEG, const int2* __restrict__ TILE, int rows, float scale) {
    extern __shared__ uint4 buf[];
    constexpr int T = WARPS * 32;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, d = lane % 4;
    const int hk = blockIdx.y / (8 / WARPS), h = blockIdx.y * (WARPS / 2) + warp % (WARPS / 2);
    int2 t = TILE[blockIdx.x];
    int4 s = SEG[t.x];
    int qr = t.y + (warp / (WARPS / 2)) * 16 + g;
    const int limit = s.w + s.y;
    const int tiles = (limit + N - 1) / N;
    auto stage = [&](int it, int v) {
        uint4* dst = buf + (it % ST * 2 + v) * N * 8;
        const uint4* src = KV + (hk + v * 8) * rows * 8;
#pragma unroll
        for (int i = tid; i < N * 8; i += T) {
            int r = i / 8, c = i % 8;
            int key = it * N + r;
            int row = key < s.w ? key + s.z : key - s.w + s.x;
            tf_common::cp16z(dst + (r * 8 + (c ^ (r & 7))), src + (key < limit ? row * 8 : 0) + c, key < limit);
        }
        tf_common::cp_commit();
    };
#pragma unroll
    for (int j = 0; j < ST; ++j) {
        stage(j, 0);
        stage(j, 1);
    }

    // A four-lane group owns two rows. Each gets an independent query scale fused into log2 scores.
    U q[4][4];
    float qs[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        const B* p = Q + ((int64_t)(s.x + min(qr + z * 8, s.y - 1)) * 32 + h) * 128;
        float f[32], m = 1.e-12f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint2 x = reinterpret_cast<const uint2*>(p)[k * 4 + d];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                f[4 * k + j] = __bfloat162float(reinterpret_cast<B*>(&x)[j]);
                m = fmaxf(m, fabsf(f[4 * k + j]));
            }
        }
        m = max4(m);
        float mul = 448.f * inv(m);
        qs[z] = m * (1.f / 448.f) * __uint_as_float(S[hk]) * (scale * 1.44269504089f);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            q[k / 2][2 * (k % 2) + z] = pack(f[4 * k] * mul, f[4 * k + 1] * mul,
                                         f[4 * k + 2] * mul, f[4 * k + 3] * mul);
    }

    float o[16][4] = {};
    float run[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    int km = ((lane & 7) * 8 + ((lane & 7) ^ (lane / 8 % 2))) + (lane / 16) * 64;
    int vm = lane * 8 + (lane & 7);
#pragma unroll 1
    for (int it = 0; it < tiles; ++it) {
        float x[N / 8][4] = {};
        const uint4* kb = buf + (it % ST) * 2 * N * 8;
        tf_common::cp_wait<2 * ST - 1>();
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int n = 0; n < N / 8; n += 2) {
                U b[4];
                ldmatrix4(b, kb + ((km ^ (k * 2)) + n * 64));
                mma_fp8(x[n], q[k], b[0], b[1]);
                mma_fp8(x[n + 1], q[k], b[2], b[3]);
            }
        }
        tf_common::cp_wait<2 * ST - 2>();
        __syncthreads();
        stage(it + ST, 0);
        if (it * N + N > limit) {
#pragma unroll
            for (int n = 0; n < N / 8; ++n) {
                int key = it * N + n * 8 + d * 2;
                if (key >= limit) x[n][0] = x[n][2] = -INFINITY;
                if (key + 1 >= limit) x[n][1] = x[n][3] = -INFINITY;
            }
        }

        // Keep 256 times the running numerator and denominator so that probabilities use the e4m3 range.
        U p[N / 32][4];
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            int j = 2 * z;
            float m = -INFINITY;
#pragma unroll
            for (int n = 0; n < N / 8; ++n) m = fmaxf(m, fmaxf(x[n][j], x[n][j + 1]));
            m = max4(m) * qs[z];
            float next = fmaxf(run[z], m);
            float a = exp2(run[z] - next);
            run[z] = next;
            float shift = 8.f - next;
            float w = 0.f;
#pragma unroll
            for (int n = 0; n < N / 8; ++n) {
                x[n][j] = exp2(fmaf(x[n][j], qs[z], shift));
                x[n][j + 1] = exp2(fmaf(x[n][j + 1], qs[z], shift));
                w += x[n][j] + x[n][j + 1];
            }
#pragma unroll
            for (int n = 0; n < N / 8; n += 2)
                p[n / 4][(n % 4) + z] = pack(x[n][j], x[n][j + 1], x[n + 1][j], x[n + 1][j + 1]);
            sum[z] = fmaf(sum[z], a, w);
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][j] *= a;
                o[n][j + 1] *= a;
            }
        }
#pragma unroll
        for (int k = 0; k < N / 32; ++k) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                U b[4];
                // The transpose gives pairs of V columns. Gather keys (2d, 2d + 1, 2d + 8, 2d + 9) to match P.
                ldmatrix4t(b, kb + N * 8 + k * 256 + (vm ^ i));
                mma_fp8(o[2 * i], p[k], __byte_perm(b[0], b[1], 0x6420), __byte_perm(b[2], b[3], 0x6420));
                mma_fp8(o[2 * i + 1], p[k], __byte_perm(b[0], b[1], 0x7531), __byte_perm(b[2], b[3], 0x7531));
            }
        }
        __syncthreads();
        stage(it + ST, 1);
    }
    tf_common::cp_wait<0>();

    // Denominators stay lane-local until the final reduction; the running max is shared across all four lanes.
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        float l = sum[z];
        l += __shfl_xor_sync(~0u, l, 1);
        l += __shfl_xor_sync(~0u, l, 2);
        float factor = __uint_as_float(S[hk + 8]) * inv(l);
        if (qr + 8 * z < s.y) {
            B* out = O + ((int64_t)(s.x + qr + z * 8) * 32 + h) * 128;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                reinterpret_cast<__nv_bfloat162*>(out)[i * 4 + d] =
                    __floats2bfloat162_rn(o[i][2 * z] * factor, o[i][2 * z + 1] * factor);
        }
    }
}

// SEG = (row0, rows, trunk_row0, trunk_rows), TILE = (segment, first row in segment).
extern "C" __global__ __launch_bounds__(256) void tf_nd8_attn(const B* Q, const uint4* KV, const U* S,
        B* O, const int4* SEG, const int2* TILE, int rows, float scale) {
    attend<8, 128, 2>(Q, KV, S, O, SEG, TILE, rows, scale);
}

}  // namespace tf_nd8
