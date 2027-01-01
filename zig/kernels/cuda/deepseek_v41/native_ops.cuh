// Exact IEEE-754 native CUDA fallbacks for DeepSeek-V4.1 _rope, _rms, and _plain (0-ULP, zero approx math).
#pragma once
#include <cstdint>
#include <cuda_bf16.h>

extern "C" __global__ void __launch_bounds__(128)
dsv41_native_rope(const void* X, long long x_rs, long long x_hs,
                  uint16_t* OUT, long long o_rs, long long o_hs,
                  const float* __restrict__ CS, long long cs_rs,
                  const long long* __restrict__ POS,
                  int H, int nope, int half, int x_is_f32, int copy_nope) {
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y) * 4 + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (h >= H) return;
    const long long pos = POS[r];
    if (pos < 0) return;

    const long long x_base = static_cast<long long>(r) * x_rs + static_cast<long long>(h) * x_hs;
    const long long o_base = static_cast<long long>(r) * o_rs + static_cast<long long>(h) * o_hs;
    const float* xf = reinterpret_cast<const float*>(X);
    const uint16_t* xb = reinterpret_cast<const uint16_t*>(X);

    if (copy_nope != 0) {
        for (int col = lane; col < nope; col += 32) {
            const float v = x_is_f32 != 0
                ? xf[x_base + col]
                : __bfloat162float(__ushort_as_bfloat16(xb[x_base + col]));
            OUT[o_base + col] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
        }
    }

    const float* __restrict__ cs = CS + pos * cs_rs;
    for (int p = lane; p < half; p += 32) {
        const long long xi = x_base + nope + 2 * p;
        const long long oi = o_base + nope + 2 * p;
        const float even = x_is_f32 != 0
            ? xf[xi]
            : __bfloat162float(__ushort_as_bfloat16(xb[xi]));
        const float odd = x_is_f32 != 0
            ? xf[xi + 1]
            : __bfloat162float(__ushort_as_bfloat16(xb[xi + 1]));
        const float c = cs[p];
        const float s = cs[half + p];
        // Uncontracted IEEE-754 matching attn_split.cuh and --fmad=false: (rn(e*c) - rn(o*s), rn(o*c) + rn(e*s)).
        const float ne = __fsub_rn(__fmul_rn(even, c), __fmul_rn(odd, s));
        const float no = __fadd_rn(__fmul_rn(odd, c), __fmul_rn(even, s));
        OUT[oi] = __bfloat16_as_ushort(__float2bfloat16_rn(ne));
        OUT[oi + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(no));
    }
}

extern "C" __global__ void __launch_bounds__(256)
dsv41_native_rms(const uint16_t* X, long long x_rs,
                 const float* __restrict__ W,
                 uint16_t* OUT, long long o_rs,
                 int K, double inv_k, double eps) {
    __shared__ double ws[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.x);
    const uint16_t* xrow = X + static_cast<long long>(r) * x_rs;
    uint16_t* orow = OUT + static_cast<long long>(r) * o_rs;

    double sum = 0.0;
    for (int k = tid; k < K; k += 256) {
        const double v = static_cast<double>(__bfloat162float(__ushort_as_bfloat16(xrow[k])));
        sum = __dadd_rn(sum, __dmul_rn(v, v));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = __dadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    if ((tid & 31) == 0) ws[tid >> 5] = sum;
    __syncthreads();

    const double s01 = __dadd_rn(ws[0], ws[1]);
    const double s23 = __dadd_rn(ws[2], ws[3]);
    const double s45 = __dadd_rn(ws[4], ws[5]);
    const double s67 = __dadd_rn(ws[6], ws[7]);
    const double ss = __dadd_rn(__dadd_rn(s01, s23), __dadd_rn(s45, s67));
    const double var = __dadd_rn(__dmul_rn(ss, inv_k), eps);
    const double inv = __ddiv_rn(1.0, __dsqrt_rn(var));

    for (int k = tid; k < K; k += 256) {
        const double v = static_cast<double>(__bfloat162float(__ushort_as_bfloat16(xrow[k])));
        const double y = __dmul_rn(__dmul_rn(v, inv), static_cast<double>(W[k]));
        orow[k] = __bfloat16_as_ushort(__float2bfloat16_rn(__double2float_rn(y)));
    }
}

extern "C" __global__ void __launch_bounds__(256)
dsv41_native_plain(const uint16_t* __restrict__ X, long long x_rs,
                   const float* __restrict__ W, long long w_rs,
                   void* __restrict__ OUT, int K, int N, int bf16_out) {
    __shared__ double ws[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y);
    if (col >= N) return;

    const uint16_t* __restrict__ xrow = X + static_cast<long long>(r) * x_rs;
    const float* __restrict__ wrow = W + static_cast<long long>(col) * w_rs;

    double sum = 0.0;
    for (int k = tid; k < K; k += 256) {
        const double xv = static_cast<double>(__bfloat162float(__ushort_as_bfloat16(xrow[k])));
        const double wv = static_cast<double>(wrow[k]);
        sum = __dadd_rn(sum, __dmul_rn(xv, wv));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = __dadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    if ((tid & 31) == 0) ws[tid >> 5] = sum;
    __syncthreads();

    if (tid == 0) {
        const double s01 = __dadd_rn(ws[0], ws[1]);
        const double s23 = __dadd_rn(ws[2], ws[3]);
        const double s45 = __dadd_rn(ws[4], ws[5]);
        const double s67 = __dadd_rn(ws[6], ws[7]);
        const double total = __dadd_rn(__dadd_rn(s01, s23), __dadd_rn(s45, s67));
        const long long idx = static_cast<long long>(r) * static_cast<long long>(N) + static_cast<long long>(col);
        if (bf16_out != 0) {
            reinterpret_cast<uint16_t*>(OUT)[idx] = __bfloat16_as_ushort(__float2bfloat16_rn(__double2float_rn(total)));
        } else {
            reinterpret_cast<double*>(OUT)[idx] = total;
        }
    }
}
