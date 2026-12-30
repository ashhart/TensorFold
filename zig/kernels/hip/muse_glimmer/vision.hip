// Muse Glimmer 1.5's tower steps beside rocBLAS: position taps, rotary, bf16 residual, merge, decoders, attention.
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ops/common.hpp"

namespace {

constexpr int NT = 256;
constexpr int kNormE = 8;  // LayerNorm rows up to NT * kNormE = 2048 wide
constexpr int kDim = 96;   // the tower's head width
constexpr int kRows = 16;  // query rows an attention block: eight 32-lane waves of 2 rows
constexpr int kKeys = 16;  // keys a staged tile (2 * 16 * 96 * 4 = 12 KiB LDS)

__device__ __forceinline__ float rbf(float x) { return bf16_to_float(float_to_bf16(x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor(v, m, 32);
    return v;
}

// A block's values summed: wave butterflies, then the waves in order; every thread gets the sum.
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = red[0];
    for (int w = 1; w < NT / 32; ++w) s += red[w];
    __syncthreads();
    return s;
}

// Exact FP32 0.5 * x * erfc(-x / sqrt(2)) avoids negative-tail cancellation, matching CUDA vision.cu.
__device__ __forceinline__ float gelu_erf(float x) {
    const float z = x * 0.70710678118654752f;
    return (0.5f * x) * erfcf(-z);
}

// OCP e4m3fn: no infinities, S.1111.111 NaN.
__device__ __forceinline__ float e4m3(unsigned b) {
    const unsigned e = (b >> 3) & 0xf, m = b & 7;
    float mag;
    if (e == 0xf && m == 7) mag = __builtin_nanf("");
    else if (e == 0) mag = static_cast<float>(m) * 0x1p-9f;
    else mag = ldexpf(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
    return (b & 0x80) ? -mag : mag;
}

__device__ __forceinline__ float e8m0(unsigned s) {
    return s == 0xff ? __builtin_nanf("") : ldexpf(1.0f, static_cast<int>(s) - 127);
}

__device__ __forceinline__ float e2m1(unsigned n) {
    constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = lut[n & 7];
    return (n & 8) ? -v : v;
}

}  // namespace

// Block (row r, channel group of NT / 32 = 8): out[r, d] = f32 dot(pixels[r], bf16 W[d]) in CUDA's 32-lane warp tree.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_patch_proj(const float* __restrict__ pixels,
                                                                   const uint16_t* __restrict__ W,
                                                                   float* __restrict__ out, int N, int K, int D) {
    const int r = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int d = static_cast<int>(blockIdx.y) * (NT / 32) + warp;
    const bool active = r < N && d < D;
    float acc = 0.0f;
    if (active) {
        const float* xr = pixels + static_cast<long long>(r) * K;
        const uint16_t* wr = W + static_cast<long long>(d) * K;
        for (int i = lane; i < K; i += 32) {
            acc = acc + xr[i] * bf16_to_float(wr[i]);
        }
    }
    acc = warp_sum(acc);
    if (active && lane == 0) out[static_cast<long long>(r) * D + d] = acc;
}

// Block (row r, column block): o = bf16(x + sum of the four grid_sample taps in fp32, tap order), one bf16 round.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_pos_add(const float* __restrict__ x,
                                                                const uint16_t* __restrict__ table,
                                                                const int* __restrict__ idx,
                                                                const float* __restrict__ w, uint16_t* __restrict__ o,
                                                                int d) {
    const long long r = blockIdx.x;
    const int c = blockIdx.y * NT + threadIdx.x;
    if (c >= d) return;
    float p = w[r * 4] * bf16_to_float(table[static_cast<long long>(idx[r * 4]) * d + c]);
#pragma unroll
    for (int t = 1; t < 4; ++t)
        p += w[r * 4 + t] * bf16_to_float(table[static_cast<long long>(idx[r * 4 + t]) * d + c]);
    o[r * d + c] = float_to_bf16(x[r * d + c] + p);
}

// Block a row: bf16((x - mean) rstd w + b) on bf16 rows X into bf16 rows Y, D <= 2048, matching CUDA vision.cu.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_layer_norm(const uint16_t* __restrict__ X,
                                                                   const uint16_t* __restrict__ W,
                                                                   const uint16_t* __restrict__ B,
                                                                   uint16_t* __restrict__ Y, int D, float eps) {
    __shared__ float red[NT / 32];
    const long long at = static_cast<long long>(blockIdx.x) * D;
    float x[kNormE];
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormE; ++k) {
        const int i = threadIdx.x + k * NT;
        x[k] = 0.0f;
        if (i >= D) continue;
        x[k] = bf16_to_float(X[at + i]);
        acc += x[k];
    }
    const float mean = block_sum(acc, red) / static_cast<float>(D);
    acc = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormE; ++k) {
        if (threadIdx.x + k * NT >= D) continue;
        x[k] = x[k] - mean;
        acc += x[k] * x[k];
    }
    const float var = block_sum(acc, red) / static_cast<float>(D);
    const float rstd = 1.0f / sqrtf(var + eps);
#pragma unroll
    for (int k = 0; k < kNormE; ++k) {
        const int i = threadIdx.x + k * NT;
        if (i >= D) continue;
        Y[at + i] = float_to_bf16(x[k] * rstd * bf16_to_float(W[i]) + bf16_to_float(B[i]));
    }
}

// Block a row, in place: qkv [rows, 3 heads dim] bf16 += bf16 bias (rounded to bf16), then fp32 2D RoPE on q and k.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_qkv_rope(uint16_t* __restrict__ qkv,
                                                                 const uint16_t* __restrict__ b,
                                                                 const float* __restrict__ cs,
                                                                 const float* __restrict__ sn, int heads, int dim) {
    const long long r = blockIdx.x;
    const int half = dim / 2, width = 3 * heads * dim;
    uint16_t* row = qkv + r * width;
    for (int e = threadIdx.x; e < 2 * heads * half; e += NT) {
        const int h = e / half, i = e % half, lo = h * dim + i, hi = lo + half;
        const float c = cs[r * half + i], s = sn[r * half + i];
        const float x = rbf(bf16_to_float(row[lo]) + bf16_to_float(b[lo]));
        const float y = rbf(bf16_to_float(row[hi]) + bf16_to_float(b[hi]));
        row[lo] = float_to_bf16(x * c - y * s);
        row[hi] = float_to_bf16(y * c + x * s);
    }
    for (int e = 2 * heads * dim + threadIdx.x; e < width; e += NT)
        row[e] = float_to_bf16(bf16_to_float(row[e]) + bf16_to_float(b[e]));
}

// Block (row r, column block): h[r, c] = bf16((h[r, c] + upd[r, c]) + b[c]), matching CUDA tf_mg_vis_bias_res_add.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_residual(uint16_t* __restrict__ h,
                                                                 const uint16_t* __restrict__ upd,
                                                                 const uint16_t* __restrict__ b, int n) {
    const long long r = blockIdx.x;
    const int c = blockIdx.y * NT + threadIdx.x;
    if (c >= n) return;
    const long long i = r * n + c;
    h[i] = float_to_bf16((bf16_to_float(h[i]) + bf16_to_float(upd[i])) + bf16_to_float(b[c]));
}

// Block (row r, column block), in place: y = bf16(gelu_erf(f32(y) + f32(b))), matching CUDA's bias-GELU boundary.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_bias_gelu(uint16_t* __restrict__ y,
                                                                  const uint16_t* __restrict__ b, int n) {
    const long long r = blockIdx.x;
    const int c = blockIdx.y * NT + threadIdx.x;
    if (c >= n) return;
    const long long i = r * n + c;
    y[i] = float_to_bf16(gelu_erf(bf16_to_float(y[i]) + bf16_to_float(b[c])));
}

// Grid-stride, in place: y = bf16(gelu_erf(y)), the adapter's activations.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_gelu(uint16_t* __restrict__ y, long long n) {
    for (long long i = static_cast<long long>(blockIdx.x) * NT + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * NT)
        y[i] = float_to_bf16(gelu_erf(bf16_to_float(y[i])));
}

// Block (merged row o): y[o, c 4 + q] = x[src[4 o + q], c], the 2 x 2 merge's channel-major gather.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_merge(const uint16_t* __restrict__ x,
                                                              const uint32_t* __restrict__ src,
                                                              uint16_t* __restrict__ y, int c) {
    const long long o = blockIdx.x;
    for (int e = threadIdx.x; e < 4 * c; e += NT) {
        const int ch = e / 4, q = e % 4;
        y[o * 4 * c + e] = x[static_cast<long long>(src[o * 4 + q]) * c + ch];
    }
}

// Block a row: the perception norm, weightless RMSNorm: y = bf16(x rsqrt(mean(x^2) + eps)), D any width.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_rms(const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
                                                            int D, float eps) {
    __shared__ float red[NT / 32];
    const long long at = static_cast<long long>(blockIdx.x) * D;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < D; i += NT) {
        const float v = bf16_to_float(x[at + i]);
        acc += v * v;
    }
    const float rstd = 1.0f / sqrtf(block_sum(acc, red) / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += NT) y[at + i] = float_to_bf16(bf16_to_float(x[at + i]) * rstd);
}

// Grid-stride over [rows, cols]: MXFP8 e4m3 codes times one e8m0 scale per 32 inputs, to bf16 (exact).
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_mxfp8(const uint8_t* __restrict__ codes,
                                                              const uint8_t* __restrict__ scales,
                                                              uint16_t* __restrict__ out, long long rows, int cols) {
    const long long n = rows * cols;
    for (long long i = static_cast<long long>(blockIdx.x) * NT + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * NT) {
        const long long r = i / cols;
        const int c = static_cast<int>(i % cols);
        out[i] = float_to_bf16(e4m3(codes[i]) * e8m0(scales[r * (cols / 32) + c / 32]));
    }
}

// Grid-stride over packed bytes: NVFP4 e2m1 pairs (low nibble first) times an e4m3 scale per 16 times scale_2.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_nvfp4(const uint8_t* __restrict__ packed,
                                                              const uint8_t* __restrict__ scales, float scale2,
                                                              uint16_t* __restrict__ out, long long rows, int cols) {
    const long long n = rows * cols / 2;
    for (long long i = static_cast<long long>(blockIdx.x) * NT + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * NT) {
        const long long e = 2 * i;
        const long long r = e / cols;
        const int c = static_cast<int>(e % cols);
        const float sc = e4m3(scales[r * (cols / 16) + c / 16]) * scale2;
        const unsigned b = packed[i];
        out[e] = float_to_bf16(e2m1(b & 0xf) * sc);
        out[e + 1] = float_to_bf16(e2m1(b >> 4) * sc);
    }
}

// Block (16 query rows, head, span z): FP32 softmax(q k^T scale) v of qkv [rows, 3 heads 96] with FP32 probabilities.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_attention96(const uint16_t* __restrict__ qkv,
                                                                    const uint32_t* __restrict__ spans,
                                                                    uint16_t* __restrict__ out, int heads,
                                                                    float scale) {
    const int start = static_cast<int>(spans[2 * blockIdx.z]);
    const int len = static_cast<int>(spans[2 * blockIdx.z + 1]);
    const int tile0 = static_cast<int>(blockIdx.x) * kRows;
    if (tile0 >= len) return;
    const int h = static_cast<int>(blockIdx.y);
    const long long stride = 3LL * heads * kDim;
    const uint16_t* base = qkv + static_cast<long long>(start) * stride;
    const int qo = h * kDim, ko = (heads + h) * kDim, vo = (2 * heads + h) * kDim;
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);

    float q0[2] = {0.0f, 0.0f}, q1[2] = {0.0f, 0.0f}, q2[2] = {0.0f, 0.0f};
    bool valid[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int r = tile0 + wave * 2 + q;
        valid[q] = r < len;
        if (valid[q]) {
            const uint16_t* qr = base + static_cast<long long>(r) * stride + qo;
            q0[q] = bf16_to_float(qr[lane]) * scale;
            q1[q] = bf16_to_float(qr[lane + 32]) * scale;
            q2[q] = bf16_to_float(qr[lane + 64]) * scale;
        }
    }

    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    float a0[2] = {0.0f, 0.0f}, a1[2] = {0.0f, 0.0f}, a2[2] = {0.0f, 0.0f};

    __shared__ float tk[kKeys][kDim];
    __shared__ float tv[kKeys][kDim];

    for (int k0 = 0; k0 < len; k0 += kKeys) {
        const int tile_len = (len - k0 < kKeys) ? (len - k0) : kKeys;
        const int total = tile_len * kDim;
        for (int e = static_cast<int>(threadIdx.x); e < total; e += NT) {
            const int kk = e / kDim;
            const int dd = e % kDim;
            const uint16_t* row = base + static_cast<long long>(k0 + kk) * stride;
            tk[kk][dd] = bf16_to_float(row[ko + dd]);
            tv[kk][dd] = bf16_to_float(row[vo + dd]);
        }
        __syncthreads();

        for (int kk = 0; kk < tile_len; ++kk) {
            const float k_0 = tk[kk][lane];
            const float k_1 = tk[kk][lane + 32];
            const float k_2 = tk[kk][lane + 64];
            const float v_0 = tv[kk][lane];
            const float v_1 = tv[kk][lane + 32];
            const float v_2 = tv[kk][lane + 64];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                if (!valid[q]) continue;
                float partial = q0[q] * k_0;
                partial = partial + q1[q] * k_1;
                partial = partial + q2[q] * k_2;
                const float score = warp_sum(partial);
                const float m_new = (isnan(m[q]) || isnan(score)) ? NAN : (score > m[q] ? score : m[q]);
                const float alpha = (m[q] == -INFINITY) ? 0.0f : expf(m[q] - m_new);
                const float p = expf(score - m_new);
                l[q] = l[q] * alpha + p;
                a0[q] = a0[q] * alpha + p * v_0;
                a1[q] = a1[q] * alpha + p * v_1;
                a2[q] = a2[q] * alpha + p * v_2;
                m[q] = m_new;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int q = 0; q < 2; ++q) {
        if (!valid[q]) continue;
        const int r = tile0 + wave * 2 + q;
        const float inv_l = isnan(l[q]) ? NAN : ((l[q] > 0.0f) ? (1.0f / l[q]) : 0.0f);
        uint16_t* dst = out + static_cast<long long>(start + r) * heads * kDim + h * kDim;
        dst[lane] = float_to_bf16(a0[q] * inv_l);
        dst[lane + 32] = float_to_bf16(a1[q] * inv_l);
        dst[lane + 64] = float_to_bf16(a2[q] * inv_l);
    }
}
