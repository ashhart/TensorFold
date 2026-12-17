// Native CUDA kernels for Ideogram 4.6 dev AutoencoderKLFlux2 (NHWC BF16 2D Decoder + Encoder).
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/reduce.cuh"

typedef __nv_bfloat16 bf16;

namespace tf_id46_vae {
using tf_common::warp_max;
using tf_common::warp_sum;
}

using namespace tf_id46_vae;

// Unpatchify DiT latent z_f32 [grid_h * grid_w, 128] * scale + shift -> NHWC BF16 [grid_h*2, grid_w*2, 32]
extern "C" __global__ void __launch_bounds__(128)
tf_id46_vae_unpatchify(const float* __restrict__ z_f32, const float* __restrict__ scale,
                       const float* __restrict__ shift, bf16* __restrict__ out,
                       int grid_h, int grid_w) {
    const int tok = blockIdx.x;
    const int i = threadIdx.x;
    const int n_tok = grid_h * grid_w;
    if (tok >= n_tok || i >= 128) return;
    const int gy = tok / grid_w;
    const int gx = tok % grid_w;
    const int py = i >> 6;        // 0..1
    const int px = (i >> 5) & 1;  // 0..1
    const int c = i & 31;
    const int y = gy * 2 + py;
    const int x = gx * 2 + px;
    const int lw = grid_w * 2;
    const float v = z_f32[(size_t)tok * 128 + i] * scale[i] + shift[i];
    out[((size_t)y * lw + x) * 32 + c] = __float2bfloat16_rn(v);
}

// Patchify encoder output NHWC BF16 [H/8, W/8, 64] (first 32 ch mean) -> [H/32 * W/32, 512] f32
extern "C" __global__ void __launch_bounds__(512)
tf_id46_vae_patchify_ref(const bf16* __restrict__ enc_out, const float* __restrict__ scale,
                         const float* __restrict__ shift, float* __restrict__ ref_f32,
                         int ref_gh, int ref_gw) {
    const int tok = blockIdx.x;
    const int i = threadIdx.x;
    const int n_tok = ref_gh * ref_gw;
    if (tok >= n_tok || i >= 512) return;
    const int rgy = tok / ref_gw;
    const int rgx = tok % ref_gw;
    const int ry = i >> 7;         // 0..3
    const int rx = (i >> 5) & 3;   // 0..3
    const int c = i & 31;
    const int y = rgy * 4 + ry;
    const int x = rgx * 4 + rx;
    const int lw = ref_gw * 4;
    const int stat_idx = ((ry & 1) * 2 + (rx & 1)) * 32 + c;
    const float v = __bfloat162float(enc_out[((size_t)y * lw + x) * 64 + c]);
    ref_f32[(size_t)tok * 512 + i] = (v - shift[stat_idx]) / scale[stat_idx];
}

// GroupNorm(32) Pass 1: accumulate per-group sum into stats[0..31]
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_gn_sum(const bf16* __restrict__ x, float* __restrict__ stats, int n_pix, int C) {
    __shared__ float sbuf[8];
    const int g = blockIdx.y;
    const int gs = C >> 5;
    const size_t n_elems = (size_t)n_pix * gs;
    const size_t tid = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256;
    const int c_base = g * gs;

    float sum = 0.0f;
    for (size_t i = tid; i < n_elems; i += stride) {
        const size_t pix = i / gs;
        const int lc = (int)(i % gs);
        sum += __bfloat162float(x[pix * C + c_base + lc]);
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) sbuf[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 8) {
        float t = sbuf[threadIdx.x];
        t += __shfl_xor_sync(0xffu, t, 4);
        t += __shfl_xor_sync(0xffu, t, 2);
        t += __shfl_xor_sync(0xffu, t, 1);
        if (threadIdx.x == 0) atomicAdd(stats + g, t);
    }
}

// GroupNorm(32) Pass 2: accumulate per-group sum((x - mean)^2) into stats[32..63]
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_gn_var(const bf16* __restrict__ x, float* __restrict__ stats, int n_pix, int C) {
    __shared__ float sbuf[8];
    const int g = blockIdx.y;
    const int gs = C >> 5;
    const size_t n_elems = (size_t)n_pix * gs;
    const float mean = stats[g] / (float)n_elems;
    const size_t tid = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256;
    const int c_base = g * gs;

    float vsum = 0.0f;
    for (size_t i = tid; i < n_elems; i += stride) {
        const size_t pix = i / gs;
        const int lc = (int)(i % gs);
        const float d = __bfloat162float(x[pix * C + c_base + lc]) - mean;
        vsum += d * d;
    }
    vsum = warp_sum(vsum);
    if ((threadIdx.x & 31) == 0) sbuf[threadIdx.x >> 5] = vsum;
    __syncthreads();
    if (threadIdx.x < 8) {
        float t = sbuf[threadIdx.x];
        t += __shfl_xor_sync(0xffu, t, 4);
        t += __shfl_xor_sync(0xffu, t, 2);
        t += __shfl_xor_sync(0xffu, t, 1);
        if (threadIdx.x == 0) atomicAdd(stats + 32 + g, t);
    }
}

// GroupNorm(32) Pass 3: vectorized normalize + affine (+ optional swish), C <= 512 and C % 8 == 0
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_gn_apply(const bf16* __restrict__ x, const float* __restrict__ stats,
                     const bf16* __restrict__ gamma, const bf16* __restrict__ beta,
                     bf16* __restrict__ y, int n_pix, int C, float eps, int do_swish) {
    __shared__ float sh_mean[512];
    __shared__ float sh_inv[512];
    __shared__ float sh_gam[512];
    __shared__ float sh_bet[512];

    const int gs = C >> 5;
    const float n_grp = (float)((size_t)n_pix * gs);
    for (int c = threadIdx.x; c < C; c += 256) {
        const int g = c / gs;
        sh_mean[c] = stats[g] / n_grp;
        sh_inv[c] = rsqrtf(stats[32 + g] / n_grp + eps);
        sh_gam[c] = __bfloat162float(gamma[c]);
        sh_bet[c] = __bfloat162float(beta[c]);
    }
    __syncthreads();

    const size_t n_vec = ((size_t)n_pix * C) >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    uint4* yv = reinterpret_cast<uint4*>(y);
    const size_t stride = (size_t)gridDim.x * 256;
    const int c_vec_mask = (C >> 3) - 1; // valid for power-of-2 C (32,64,128,256,512)

    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n_vec; i += stride) {
        const int c0 = (int)(i & c_vec_mask) << 3;
        const uint4 xw = xv[i];
        const bf16* xb = reinterpret_cast<const bf16*>(&xw);
        uint4 yw;
        bf16* yb = reinterpret_cast<bf16*>(&yw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = c0 + j;
            float v = (__bfloat162float(xb[j]) - sh_mean[c]) * sh_inv[c] * sh_gam[c] + sh_bet[c];
            if (do_swish) v = v / (1.0f + expf(-v));
            yb[j] = __float2bfloat16_rn(v);
        }
        yv[i] = yw;
    }
}

// Striped 3x3 im2col stride=1, pad=1, vectorized uint4 (C % 8 == 0)
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_im2col_3x3_s1_vec8(const bf16* __restrict__ src, bf16* __restrict__ col,
                               int H, int W, int C, int y0, int strip_h) {
    const int spix = strip_h * W;
    const int p = blockIdx.x;
    if (p >= spix) return;
    const int c8 = C >> 3;
    const int tot_vec = 9 * c8;
    const int vidx = blockIdx.y * 256 + threadIdx.x;
    if (vidx >= tot_vec) return;

    const int oy = y0 + (p / W);
    const int ox = p % W;
    const int tap = vidx / c8;
    const int vc = vidx % c8;
    const int ky = (tap / 3) - 1;
    const int kx = (tap % 3) - 1;
    const int iy = oy + ky;
    const int ix = ox + kx;

    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
        const uint4* sp = reinterpret_cast<const uint4*>(src + ((size_t)iy * W + ix) * C);
        val = sp[vc];
    }
    uint4* dp = reinterpret_cast<uint4*>(col + (size_t)p * 9 * C);
    dp[vidx] = val;
}

// Striped 3x3 im2col stride=1, pad=1, scalar fallback (for C=3 encoder conv_in)
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_im2col_3x3_s1(const bf16* __restrict__ src, bf16* __restrict__ col,
                            int H, int W, int C, int y0, int strip_h) {
    const int spix = strip_h * W;
    const int p = blockIdx.x;
    if (p >= spix) return;
    const int k_dim = 9 * C;
    const int kidx = blockIdx.y * 256 + threadIdx.x;
    if (kidx >= k_dim) return;

    const int oy = y0 + (p / W);
    const int ox = p % W;
    const int tap = kidx / C;
    const int ch = kidx % C;
    const int ky = (tap / 3) - 1;
    const int kx = (tap % 3) - 1;
    const int iy = oy + ky;
    const int ix = ox + kx;

    bf16 v = __float2bfloat16_rn(0.0f);
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
        v = src[((size_t)iy * W + ix) * C + ch];
    }
    col[(size_t)p * k_dim + kidx] = v;
}

// Striped 3x3 im2col stride=2, asymmetric pad (0, 1, 0, 1), vectorized uint4 (C % 8 == 0)
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_im2col_3x3_s2_asym_vec8(const bf16* __restrict__ src, bf16* __restrict__ col,
                                    int H_in, int W_in, int H_out, int W_out, int C, int y0, int strip_h) {
    const int spix = strip_h * W_out;
    const int p = blockIdx.x;
    if (p >= spix) return;
    const int c8 = C >> 3;
    const int tot_vec = 9 * c8;
    const int vidx = blockIdx.y * 256 + threadIdx.x;
    if (vidx >= tot_vec) return;

    const int oy = y0 + (p / W_out);
    const int ox = p % W_out;
    if (oy >= H_out) return;
    const int tap = vidx / c8;
    const int vc = vidx % c8;
    const int ky = tap / 3;
    const int kx = tap % 3;
    const int iy = oy * 2 + ky;
    const int ix = ox * 2 + kx;

    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (iy < H_in && ix < W_in) {
        const uint4* sp = reinterpret_cast<const uint4*>(src + ((size_t)iy * W_in + ix) * C);
        val = sp[vc];
    }
    uint4* dp = reinterpret_cast<uint4*>(col + (size_t)p * 9 * C);
    dp[vidx] = val;
}

// Add 1D bias [C] and optional residual res [n_pix, C] into out [n_pix, C]
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_add_bias_res(bf16* __restrict__ out, const bf16* __restrict__ bias,
                         const bf16* __restrict__ res, int n_pix, int C, int has_res) {
    const size_t total = (size_t)n_pix * C;
    const size_t tid = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256;
    for (size_t i = tid; i < total; i += stride) {
        const int c = (int)(i % C);
        float v = __bfloat162float(out[i]) + __bfloat162float(bias[c]);
        if (has_res) v += __bfloat162float(res[i]);
        out[i] = __float2bfloat16_rn(v);
    }
}

// Nearest-neighbor 2x spatial upsample [H, W, C] -> [2H, 2W, C], C % 8 == 0
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_upsample2x(const bf16* __restrict__ src, bf16* __restrict__ dst, int H, int W, int C) {
    const int H2 = H * 2;
    const int W2 = W * 2;
    const int c8 = C >> 3;
    const size_t tot_vec = (size_t)H2 * W2 * c8;
    const size_t stride = (size_t)gridDim.x * 256;
    const uint4* sv = reinterpret_cast<const uint4*>(src);
    uint4* dv = reinterpret_cast<uint4*>(dst);
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < tot_vec; i += stride) {
        const int vc = (int)(i % c8);
        const size_t pix = i / c8;
        const int oy = (int)(pix / W2);
        const int ox = (int)(pix % W2);
        const int iy = oy >> 1;
        const int ix = ox >> 1;
        dv[i] = sv[((size_t)iy * W + ix) * c8 + vc];
    }
}

// Transpose [rows, cols] BF16 -> [cols, rows] BF16 for tiled mid-attention V_T
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_transpose_bf16(const bf16* __restrict__ src, bf16* __restrict__ dst, int rows, int cols) {
    __shared__ bf16 tile[32][33];
    const int x0 = blockIdx.x * 32;
    const int y0 = blockIdx.y * 32;
    const int lx = threadIdx.x & 31;
    const int ly_base = threadIdx.x >> 5;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int ly = ly_base + j * 8;
        const int r = y0 + ly;
        const int c = x0 + lx;
        tile[ly][lx] = (r < rows && c < cols) ? src[(size_t)r * cols + c] : __float2bfloat16_rn(0.0f);
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int ly = ly_base + j * 8;
        const int dr = x0 + ly;
        const int dc = y0 + lx;
        if (dr < cols && dc < rows) {
            dst[(size_t)dr * rows + dc] = tile[lx][ly];
        }
    }
}

// Exact FP32 row softmax on [rows, cols] scores -> BF16 probs
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_softmax_rows(const float* __restrict__ scores, bf16* __restrict__ probs,
                         int rows, int cols, float scale) {
    __shared__ float sbuf[8];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* sr = scores + (size_t)r * cols;
    bf16* pr = probs + (size_t)r * cols;

    float mx = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += 256) {
        mx = fmaxf(mx, sr[c] * scale);
    }
    mx = warp_max(mx);
    if ((threadIdx.x & 31) == 0) sbuf[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 8) {
        float t = sbuf[threadIdx.x];
        t = fmaxf(t, __shfl_xor_sync(0xffu, t, 4));
        t = fmaxf(t, __shfl_xor_sync(0xffu, t, 2));
        t = fmaxf(t, __shfl_xor_sync(0xffu, t, 1));
        sbuf[threadIdx.x] = t;
    }
    __syncthreads();
    const float row_max = sbuf[0];

    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += 256) {
        sum += __expf(sr[c] * scale - row_max);
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) sbuf[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 8) {
        float t = sbuf[threadIdx.x];
        t += __shfl_xor_sync(0xffu, t, 4);
        t += __shfl_xor_sync(0xffu, t, 2);
        t += __shfl_xor_sync(0xffu, t, 1);
        sbuf[threadIdx.x] = t;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(sbuf[0], 1e-12f);

    for (int c = threadIdx.x; c < cols; c += 256) {
        pr[c] = __float2bfloat16_rn(__expf(sr[c] * scale - row_max) * inv_sum);
    }
}

// NHWC BF16 [-1, 1] -> RGB u8 [0..255]
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_nhwc_to_u8(const bf16* __restrict__ src, uint8_t* __restrict__ dst, int count) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    float v = __bfloat162float(src[i]);
    if (v < -1.0f) v = -1.0f;
    if (v > 1.0f) v = 1.0f;
    const float q = roundf((v + 1.0f) * 127.5f);
    dst[i] = (uint8_t)fminf(fmaxf(q, 0.0f), 255.0f);
}

// RGB or RGBA u8 -> NHWC BF16 [H, W, 3]
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_u8_to_nhwc(const uint8_t* __restrict__ src, bf16* __restrict__ dst, int n_pix, int in_channels) {
    const int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= n_pix) return;
    const uint8_t* sp = src + (size_t)p * in_channels;
    bf16* dp = dst + (size_t)p * 3;
    dp[0] = __float2bfloat16_rn((float)sp[0] / 127.5f - 1.0f);
    dp[1] = __float2bfloat16_rn((float)sp[1] / 127.5f - 1.0f);
    dp[2] = __float2bfloat16_rn((float)sp[2] / 127.5f - 1.0f);
}

// Single-pass vectorized GroupNorm(32) stats (C % 8 == 0, C <= 512): accumulates double sum & sumsq per group
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_gn_stats_vec8(const bf16* __restrict__ x, double* __restrict__ stats_f64, int n_pix, int C) {
    __shared__ double s_sum[32];
    __shared__ double s_sq[32];
    for (int i = threadIdx.x; i < 32; i += 256) {
        s_sum[i] = 0.0;
        s_sq[i] = 0.0;
    }
    __syncthreads();

    const int gs = C >> 5;
    const int c_vec_mask = (C >> 3) - 1;
    const size_t n_vec = ((size_t)n_pix * C) >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const size_t stride = (size_t)gridDim.x * 256;

    // One uint4 spans 2 groups (gs=4) or 1 group (gs=8,16); accumulate per group chunk.
    if (gs == 4) {
        // C = 128: c8 = 16 -> even vec index hits groups 2*k, odd vec hits groups 2*k+1!
        for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n_vec; i += stride) {
            const int vc = (int)(i & c_vec_mask);
            const int g0 = vc << 1;
            const int g1 = g0 + 1;
            const uint4 xw = xv[i];
            const bf16* xb = reinterpret_cast<const bf16*>(&xw);
            double a0 = 0.0, q0 = 0.0, a1 = 0.0, q1 = 0.0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const double v = (double)__bfloat162float(xb[j]);
                a0 += v; q0 += v * v;
            }
#pragma unroll
            for (int j = 4; j < 8; ++j) {
                const double v = (double)__bfloat162float(xb[j]);
                a1 += v; q1 += v * v;
            }
            atomicAdd(&s_sum[g0], a0);
            atomicAdd(&s_sq[g0], q0);
            atomicAdd(&s_sum[g1], a1);
            atomicAdd(&s_sq[g1], q1);
        }
    } else {
        // gs = 8 (C=256) or 16 (C=512): entire uint4 belongs to ONE group g = (vc * 8) / gs!
        for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n_vec; i += stride) {
            const int c0 = (int)(i & c_vec_mask) << 3;
            const int g = c0 / gs;
            const uint4 xw = xv[i];
            const bf16* xb = reinterpret_cast<const bf16*>(&xw);
            double a = 0.0, q = 0.0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const double v = (double)__bfloat162float(xb[j]);
                a += v; q += v * v;
            }
            atomicAdd(&s_sum[g], a);
            atomicAdd(&s_sq[g], q);
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int g = threadIdx.x;
        if (s_sum[g] != 0.0) atomicAdd(stats_f64 + g, s_sum[g]);
        if (s_sq[g] != 0.0) atomicAdd(stats_f64 + 32 + g, s_sq[g]);
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_gn_apply_f64(const bf16* __restrict__ x, const double* __restrict__ stats_f64,
                         const bf16* __restrict__ gamma, const bf16* __restrict__ beta,
                         bf16* __restrict__ y, int n_pix, int C, float eps, int do_swish) {
    __shared__ float sh_mean[512];
    __shared__ float sh_inv[512];
    __shared__ float sh_gam[512];
    __shared__ float sh_bet[512];

    const int gs = C >> 5;
    const double n_grp = (double)((size_t)n_pix * gs);
    for (int c = threadIdx.x; c < C; c += 256) {
        const int g = c / gs;
        const double mean = stats_f64[g] / n_grp;
        const double ex2 = stats_f64[32 + g] / n_grp;
        const double var = fmax(ex2 - mean * mean, 0.0);
        sh_mean[c] = (float)mean;
        sh_inv[c] = rsqrtf((float)var + eps);
        sh_gam[c] = __bfloat162float(gamma[c]);
        sh_bet[c] = __bfloat162float(beta[c]);
    }
    __syncthreads();

    const size_t n_vec = ((size_t)n_pix * C) >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    uint4* yv = reinterpret_cast<uint4*>(y);
    const size_t stride = (size_t)gridDim.x * 256;
    const int c_vec_mask = (C >> 3) - 1;

    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n_vec; i += stride) {
        const int c0 = (int)(i & c_vec_mask) << 3;
        const uint4 xw = xv[i];
        const bf16* xb = reinterpret_cast<const bf16*>(&xw);
        uint4 yw;
        bf16* yb = reinterpret_cast<bf16*>(&yw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = c0 + j;
            float v = (__bfloat162float(xb[j]) - sh_mean[c]) * sh_inv[c] * sh_gam[c] + sh_bet[c];
            if (do_swish) v = v / (1.0f + expf(-v));
            yb[j] = __float2bfloat16_rn(v);
        }
        yv[i] = yw;
    }
}

// Vectorized bias + optional residual add (C % 8 == 0, C <= 512)
extern "C" __global__ void __launch_bounds__(256)
tf_id46_vae_add_bias_res_vec8(bf16* __restrict__ out, const bf16* __restrict__ bias,
                              const bf16* __restrict__ res, int n_pix, int C, int has_res) {
    __shared__ float sh_b[512];
    for (int c = threadIdx.x; c < C; c += 256) sh_b[c] = __bfloat162float(bias[c]);
    __syncthreads();

    const size_t n_vec = ((size_t)n_pix * C) >> 3;
    const int c_vec_mask = (C >> 3) - 1;
    uint4* ov = reinterpret_cast<uint4*>(out);
    const uint4* rv = reinterpret_cast<const uint4*>(res);
    const size_t stride = (size_t)gridDim.x * 256;

    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n_vec; i += stride) {
        const int c0 = (int)(i & c_vec_mask) << 3;
        uint4 ow = ov[i];
        bf16* ob = reinterpret_cast<bf16*>(&ow);
        if (has_res) {
            const uint4 rw = rv[i];
            const bf16* rb = reinterpret_cast<const bf16*>(&rw);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ob[j] = __float2bfloat16_rn(__bfloat162float(ob[j]) + sh_b[c0 + j] + __bfloat162float(rb[j]));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ob[j] = __float2bfloat16_rn(__bfloat162float(ob[j]) + sh_b[c0 + j]);
            }
        }
        ov[i] = ow;
    }
}
