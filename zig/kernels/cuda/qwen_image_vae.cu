// Native CUDA kernels for Wan2.2 64ch RGBA VAE decoder (NHWC BF16 pipeline).
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/reduce.cuh"

namespace tf_qi_vae {

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }

using tf_common::warp_sum;

}  // namespace tf_qi_vae

using namespace tf_qi_vae;

// Unscale [64, H*W] -> NHWC [H*W, 64] applying z * std[c] + mean[c].
extern "C" __global__ void __launch_bounds__(256)
tf_vae_unscale_latents(const bf16* __restrict__ In, const float* __restrict__ Mean, const float* __restrict__ Std,
                       bf16* __restrict__ Out, int n_pix) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = n_pix * 64;
    if (idx >= total) return;
    const int pix = idx >> 6;
    const int c = idx & 63;
    const float v = ld(In + (size_t)c * n_pix + pix);
    Out[idx] = __float2bfloat16_rn(v * Std[c] + Mean[c]);
}

// Per-pixel channel RMSNorm (sqrt(C) * gamma) with optional SiLU; grid (n_pix), block 256.
extern "C" __global__ void __launch_bounds__(256)
tf_vae_rms_norm_silu(const bf16* __restrict__ X, const bf16* __restrict__ Gamma, bf16* __restrict__ Y, int C,
                     float scale_sqrt_c, int do_silu) {
    __shared__ float part[8];
    const bf16* x = X + (size_t)blockIdx.x * C;
    bf16* y = Y + (size_t)blockIdx.x * C;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < C; i += 256) {
        const float v = ld(x + i);
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += part[w];
    const float norm = sqrtf(tot);
    const float inv = (norm > 1e-12f) ? (scale_sqrt_c / norm) : (scale_sqrt_c / 1e-12f);
    for (int i = threadIdx.x; i < C; i += 256) {
        float v = bf(ld(x + i) * inv) * ld(Gamma + i);
        if (do_silu) {
            const float vb = bf(v);
            v = vb / (1.0f + expf(-vb));
        }
        y[i] = __float2bfloat16_rn(v);
    }
}

// Striped NHWC 3x3 pad-1 im2col for [y0, y0 + strip_h) into Col [strip_h * W, 9 * C]; block 256.
extern "C" __global__ void __launch_bounds__(256)
tf_vae_im2col_3x3(const bf16* __restrict__ X, bf16* __restrict__ Col, int H, int W, int C, int y0, int strip_h) {
    const int pix = blockIdx.x;
    const int kcol = blockIdx.y * 256 + threadIdx.x;
    const int K = 9 * C;
    if (pix >= strip_h * W || kcol >= K) return;
    const int sy = pix / W;
    const int x = pix % W;
    const int y = y0 + sy;
    const int tap = kcol / C;
    const int c = kcol % C;
    const int ky = tap / 3;
    const int kx = tap % 3;
    const int iy = y + ky - 1;
    const int ix = x + kx - 1;
    bf16 v = __float2bfloat16_rn(0.0f);
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
        v = X[((size_t)iy * W + ix) * C + c];
    }
    Col[(size_t)pix * K + kcol] = v;
}

// Vectorized 8-channel (uint4) NHWC 3x3 pad-1 im2col for C % 8 == 0.
extern "C" __global__ void __launch_bounds__(256)
tf_vae_im2col_3x3_vec8(const bf16* __restrict__ X, bf16* __restrict__ Col, int H, int W, int C, int y0, int strip_h) {
    const int C8 = C >> 3;
    const int K8 = 9 * C8;
    const int pix = blockIdx.x;
    const int kcol8 = blockIdx.y * 256 + threadIdx.x;
    if (pix >= strip_h * W || kcol8 >= K8) return;
    const int sy = pix / W;
    const int x = pix % W;
    const int y = y0 + sy;
    const int tap = kcol8 / C8;
    const int c8 = kcol8 % C8;
    const int ky = tap / 3;
    const int kx = tap % 3;
    const int iy = y + ky - 1;
    const int ix = x + kx - 1;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
        v = reinterpret_cast<const uint4*>(X)[((size_t)iy * W + ix) * C8 + c8];
    }
    reinterpret_cast<uint4*>(Col)[(size_t)pix * K8 + kcol8] = v;
}

// Add 1D bias (+ optional residual) in-place to Out [n_pix, C].
extern "C" __global__ void __launch_bounds__(256)
tf_vae_add_bias_res(bf16* __restrict__ Out, const bf16* __restrict__ Bias, const bf16* __restrict__ Res, int n_pix,
                    int C, int has_res) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = n_pix * C;
    if (idx >= total) return;
    const int c = idx % C;
    float v = ld(Out + idx) + ld(Bias + c);
    if (has_res) v += ld(Res + idx);
    Out[idx] = __float2bfloat16_rn(v);
}

// Nearest-exact 2x spatial upsample: In [H_in, W_in, C] -> Out [2*H_in, 2*W_in, C].
extern "C" __global__ void __launch_bounds__(256)
tf_vae_upsample2x_nearest(const bf16* __restrict__ In, bf16* __restrict__ Out, int H_in, int W_in, int C) {
    const int H_out = H_in * 2;
    const int W_out = W_in * 2;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = H_out * W_out * C;
    if (idx >= total) return;
    const int pix = idx / C;
    const int c = idx % C;
    const int yo = pix / W_out;
    const int xo = pix % W_out;
    const int yi = yo >> 1;
    const int xi = xo >> 1;
    Out[idx] = In[((size_t)yi * W_in + xi) * C + c];
}

// DupUp3D(factor_t, factor_s=2, first_chunk=True) residual addition into Main [2*H_in, 2*W_in, C_out].
extern "C" __global__ void __launch_bounds__(256)
tf_vae_dup_up_add(const bf16* __restrict__ In, bf16* __restrict__ Main, int H_in, int W_in, int C_out, int factor_t,
                  int repeats) {
    const int H_out = H_in * 2;
    const int W_out = W_in * 2;
    const int C_in = (C_out * factor_t * 4) / repeats;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = H_out * W_out * C_out;
    if (idx >= total) return;
    const int pix = idx / C_out;
    const int c_out = idx % C_out;
    const int yo = pix / W_out;
    const int xo = pix % W_out;
    const int yi = yo >> 1;
    const int xi = xo >> 1;
    const int sy = yo & 1;
    const int sx = xo & 1;
    const int flat = ((c_out * factor_t + (factor_t - 1)) * 2 + sy) * 2 + sx;
    const int c_in = flat / repeats;
    const bf16 r = In[((size_t)yi * W_in + xi) * C_in + c_in];
    Main[idx] = __float2bfloat16_rn(ld(Main + idx) + __bfloat162float(r));
}

// Split to_qkv [N, 3*C] -> Q [N, C], K [N, C], V^T [C, N] (V transposed so vit.Gemms can do P[N,N] @ V^T[C,N]^T).
extern "C" __global__ void __launch_bounds__(256)
tf_vae_split_qkv(const bf16* __restrict__ QKV, bf16* __restrict__ Q, bf16* __restrict__ K, bf16* __restrict__ Vt,
                 int N, int C) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = N * C;
    if (idx >= total) return;
    const int r = idx / C;
    const int c = idx % C;
    const size_t base = (size_t)r * 3 * C + c;
    Q[idx] = QKV[base];
    K[idx] = QKV[base + C];
    Vt[(size_t)c * N + r] = QKV[base + 2 * C];
}

// Row-wise scaled softmax on FP32 scores [N, N] -> BF16 probs [N, N]. Grid: (N), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
tf_vae_softmax_rows(const float* __restrict__ Scores, bf16* __restrict__ Probs, int N, float scale) {
    __shared__ float smem[8];
    const int r = blockIdx.x;
    const float* row_in = Scores + (size_t)r * N;
    bf16* row_out = Probs + (size_t)r * N;

    float rmax = -INFINITY;
    for (int i = threadIdx.x; i < N; i += 256) rmax = fmaxf(rmax, row_in[i] * scale);
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = rmax;
    __syncthreads();
    float mx = -INFINITY;
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, smem[w]);

    float rsum = 0.0f;
    for (int i = threadIdx.x; i < N; i += 256) rsum += expf(row_in[i] * scale - mx);
    rsum = warp_sum(rsum);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = rsum;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += smem[w];
    const float inv = 1.0f / tot;
    for (int i = threadIdx.x; i < N; i += 256) {
        row_out[i] = __float2bfloat16_rn(expf(row_in[i] * scale - mx) * inv);
    }
}

// Convert NHWC [N, 4] RGBA BF16 -> RGB [N, 3] uint8 matching PyTorch: round(clamp((clamp(v,-1,1)+1)*0.5,0,1)*255).
extern "C" __global__ void __launch_bounds__(256)
tf_vae_rgba_to_rgb_u8(const bf16* __restrict__ RGBA, uint8_t* __restrict__ RGB, int n_pix) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= n_pix) return;
    const bf16* p = RGBA + (size_t)idx * 4;
    uint8_t* q = RGB + (size_t)idx * 3;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = fminf(fmaxf(ld(p + c), -1.0f), 1.0f);
        v = fminf(fmaxf((v + 1.0f) * 0.5f, 0.0f), 1.0f);
        const int iv = (int)lrintf(v * 255.0f);
        q[c] = (uint8_t)(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
    }
}
