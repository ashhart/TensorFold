// Native CUDA kernels for LTX-2.5 Video VAE, Spatial Upsampler, and CausalDiffusionVAE (channels-last BF16).
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/reduce.cuh"

namespace tf_ltx2_vae3d {

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ bf16 to_bf16(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float silu_f32(float v) { return __fdiv_rn(v, __fadd_rn(1.0f, expf(-v))); }

using tf_common::block_sum_serial;
using tf_common::warp_sum;

}  // namespace tf_ltx2_vae3d

using namespace tf_ltx2_vae3d;

// Per-channel latent unnormalization [F, H, W, C]: out = z * std[c] + mean[c] (in-place safe).
extern "C" __global__ void __launch_bounds__(256)
ltx2_unnorm_5d(const bf16* in, const float* __restrict__ mean, const float* __restrict__ std_val,
               bf16* out, int64_t n_pix, int C) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t total = n_pix * C;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % C);
    out[idx] = to_bf16(ld(in + idx) * std_val[c] + mean[c]);
}

// Per-channel latent unnormalization F32 [F, H, W, C] -> BF16 [F, H, W, C].
extern "C" __global__ void __launch_bounds__(256)
ltx2_unnorm_5d_f32_to_bf16(const float* __restrict__ in, const float* __restrict__ mean,
                           const float* __restrict__ std_val, bf16* __restrict__ out, int64_t n_pix, int C) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t total = n_pix * C;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % C);
    out[idx] = to_bf16(in[idx] * std_val[c] + mean[c]);
}

// Per-channel latent normalization [F, H, W, C]: out = (z - mean[c]) / std[c] (in-place safe).
extern "C" __global__ void __launch_bounds__(256)
ltx2_norm_5d(const bf16* in, const float* __restrict__ mean, const float* __restrict__ std_val,
             bf16* out, int64_t n_pix, int C) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t total = n_pix * C;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % C);
    out[idx] = to_bf16(__fdiv_rn(ld(in + idx) - mean[c], std_val[c]));
}

// Per-pixel weightless RMSNorm (PixelNorm, eps=1e-8 video or 1e-6 audio) + optional SiLU; grid (n_pix), block 256.
extern "C" __global__ void __launch_bounds__(256)
ltx2_pixel_norm_silu(const bf16* x, bf16* y, int n_pix, int C, float eps, int do_silu) {
    __shared__ float scratch[8];
    const int pix = blockIdx.x;
    if (pix >= n_pix) return;

    const bf16* xr = x + static_cast<int64_t>(pix) * C;
    bf16* yr = y + static_cast<int64_t>(pix) * C;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += 256) {
        const float v = ld(xr + c);
        ss += v * v;
    }
    const float total = block_sum_serial(ss, scratch);
    const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(C)), eps)));
    for (int c = threadIdx.x; c < C; c += 256) {
        float v = ld(xr + c) * inv;
        if (do_silu) v = silu_f32(v);
        yr[c] = to_bf16(v);
    }
}

// GroupNorm(num_groups, eps, affine) + optional SiLU over [N, spatial, C]; grid (N, num_groups), block 256.
extern "C" __global__ void __launch_bounds__(256)
ltx2_group_norm_silu(const bf16* x, const bf16* __restrict__ weight, const bf16* __restrict__ bias,
                     bf16* y, int N, int spatial, int C, int num_groups, float eps, int do_silu) {
    __shared__ float scratch[8];
    const int n = blockIdx.x;
    const int g = blockIdx.y;
    if (n >= N || g >= num_groups) return;

    const int cpg = C / num_groups;
    const int c0 = g * cpg;
    const int64_t group_elems = static_cast<int64_t>(spatial) * cpg;
    const bf16* xb = x + static_cast<int64_t>(n) * spatial * C;
    bf16* yb = y + static_cast<int64_t>(n) * spatial * C;

    float s = 0.0f;
    for (int64_t i = threadIdx.x; i < group_elems; i += 256) {
        const int64_t sp = i / cpg;
        const int c = c0 + static_cast<int>(i % cpg);
        s += ld(xb + sp * C + c);
    }
    const float mean = __fdiv_rn(block_sum_serial(s, scratch), static_cast<float>(group_elems));

    float vv = 0.0f;
    for (int64_t i = threadIdx.x; i < group_elems; i += 256) {
        const int64_t sp = i / cpg;
        const int c = c0 + static_cast<int>(i % cpg);
        const float d = ld(xb + sp * C + c) - mean;
        vv += d * d;
    }
    const float var = __fdiv_rn(block_sum_serial(vv, scratch), static_cast<float>(group_elems));
    const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(var, eps)));

    for (int64_t i = threadIdx.x; i < group_elems; i += 256) {
        const int64_t sp = i / cpg;
        const int c = c0 + static_cast<int>(i % cpg);
        float v = (ld(xb + sp * C + c) - mean) * inv;
        if (weight) v = v * ld(weight + c);
        if (bias) v = v + ld(bias + c);
        if (do_silu) v = silu_f32(v);
        yb[sp * C + c] = to_bf16(v);
    }
}

// Elementwise BF16 residual add: out = a + b (in-place safe).
extern "C" __global__ void __launch_bounds__(256)
ltx2_add_bf16(const bf16* a, const bf16* b, bf16* out, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    out[i] = to_bf16(ld(a + i) + ld(b + i));
}

// Elementwise BF16 residual add with post-addition SiLU: out = silu(a + b) (in-place safe).
extern "C" __global__ void __launch_bounds__(256)
ltx2_add_silu_bf16(const bf16* a, const bf16* b, bf16* out, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    out[i] = to_bf16(silu_f32(ld(a + i) + ld(b + i)));
}

// 3D im2col [F, H, W, C_in] -> [F_slice*H*W, 27*C_in]; t_pad_mode: 0=zero, 1=rep(1,1), 2=causal_rep(2,0).
extern "C" __global__ void __launch_bounds__(256)
ltx2_im2col_3d(const bf16* __restrict__ x, bf16* __restrict__ col, int F, int H, int W, int C_in,
               int f0, int F_slice, int t_pad_mode) {
    const int pix = blockIdx.x;
    const int kcol = blockIdx.y * 256 + threadIdx.x;
    const int64_t n_pix = static_cast<int64_t>(F_slice) * H * W;
    const int K = 27 * C_in;
    if (pix >= n_pix || kcol >= K) return;

    const int hw = H * W;
    const int sf = pix / hw;
    const int rem = pix % hw;
    const int h = rem / W;
    const int w = rem % W;
    const int f = f0 + sf;

    const int tap = kcol / C_in;
    const int c = kcol % C_in;
    const int kt = tap / 9;
    const int kh = (tap % 9) / 3;
    const int kw = tap % 3;

    const int ih = h + kh - 1;
    const int iw = w + kw - 1;
    bf16 val = to_bf16(0.0f);
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        int it;
        bool t_valid = true;
        if (t_pad_mode == 0) {
            it = f + kt - 1;
            t_valid = (it >= 0 && it < F);
        } else if (t_pad_mode == 1) {
            it = min(max(f + kt - 1, 0), F - 1);
        } else {
            it = min(max(f + kt - 2, 0), F - 1);
        }
        if (t_valid) {
            val = x[(((static_cast<int64_t>(it) * H + ih) * W + iw) * C_in) + c];
        }
    }
    col[static_cast<int64_t>(pix) * K + kcol] = val;
}

// 2D im2col [N, H, W, C_in] -> [N*H*W, 9*C_in] with spatial zero-pad 1; grid (N*H*W, ceil(9*C_in/256)).
extern "C" __global__ void __launch_bounds__(256)
ltx2_im2col_2d(const bf16* __restrict__ x, bf16* __restrict__ col, int N, int H, int W, int C_in) {
    const int pix = blockIdx.x;
    const int kcol = blockIdx.y * 256 + threadIdx.x;
    const int64_t n_pix = static_cast<int64_t>(N) * H * W;
    const int K = 9 * C_in;
    if (pix >= n_pix || kcol >= K) return;

    const int hw = H * W;
    const int n = pix / hw;
    const int rem = pix % hw;
    const int h = rem / W;
    const int w = rem % W;

    const int tap = kcol / C_in;
    const int c = kcol % C_in;
    const int kh = tap / 3;
    const int kw = tap % 3;
    const int ih = h + kh - 1;
    const int iw = w + kw - 1;

    bf16 val = to_bf16(0.0f);
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        val = x[(((static_cast<int64_t>(n) * H + ih) * W + iw) * C_in) + c];
    }
    col[static_cast<int64_t>(pix) * K + kcol] = val;
}

// DepthToSpaceUpsample [F, H, W, C_out*p1*p2*p3] (c, p1, p2, p3) -> [F*p1 - drop0, H*p2, W*p3, C_out].
extern "C" __global__ void __launch_bounds__(256)
ltx2_d2s_3d(const bf16* __restrict__ in, bf16* __restrict__ out, int F, int H, int W, int C_out,
            int p1, int p2, int p3, int drop0) {
    const int F_out = F * p1 - drop0;
    const int H_out = H * p2;
    const int W_out = W * p3;
    const int64_t total = static_cast<int64_t>(F_out) * H_out * W_out * C_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int c_out = static_cast<int>(idx % C_out);
    const int64_t pix = idx / C_out;
    const int w_o = static_cast<int>(pix % W_out);
    const int64_t t1 = pix / W_out;
    const int h_o = static_cast<int>(t1 % H_out);
    const int f_o = static_cast<int>(t1 / H_out);

    const int f_full = f_o + drop0;
    const int f_i = f_full / p1;
    const int r1 = f_full % p1;
    const int h_i = h_o / p2;
    const int r2 = h_o % p2;
    const int w_i = w_o / p3;
    const int r3 = w_o % p3;

    const int C_in = C_out * p1 * p2 * p3;
    const int c_in = ((c_out * p1 + r1) * p2 + r2) * p3 + r3;
    out[idx] = in[(((static_cast<int64_t>(f_i) * H + h_i) * W + w_i) * C_in) + c_in];
}

// 2D PixelShuffle [F, H, W, C_out*4] (c, p_h, p_w) -> [F, 2*H, 2*W, C_out].
extern "C" __global__ void __launch_bounds__(256)
ltx2_pixel_shuffle_2d(const bf16* __restrict__ in, bf16* __restrict__ out, int F, int H, int W, int C_out) {
    const int H_out = H * 2;
    const int W_out = W * 2;
    const int64_t total = static_cast<int64_t>(F) * H_out * W_out * C_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int c_out = static_cast<int>(idx % C_out);
    const int64_t pix = idx / C_out;
    const int w_o = static_cast<int>(pix % W_out);
    const int64_t t1 = pix / W_out;
    const int h_o = static_cast<int>(t1 % H_out);
    const int f = static_cast<int>(t1 / H_out);

    const int h_i = h_o >> 1;
    const int ph = h_o & 1;
    const int w_i = w_o >> 1;
    const int pw = w_o & 1;
    const int c_in = (c_out * 2 + ph) * 2 + pw;
    out[idx] = in[(((static_cast<int64_t>(f) * H + h_i) * W + w_i) * (C_out * 4)) + c_in];
}

// Unpatchify [F, H, W, 48] (c, p_t=1, r_w=4, q_h=4; width before height) -> RGB8 and/or F32 [F, H*4, W*4, 3].
extern "C" __global__ void __launch_bounds__(256)
ltx2_unpatchify_rgb(const bf16* __restrict__ in, uint8_t* __restrict__ rgb_u8,
                    float* __restrict__ rgb_f32, int F, int H, int W) {
    const int H_out = H * 4;
    const int W_out = W * 4;
    const int64_t total = static_cast<int64_t>(F) * H_out * W_out * 3;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int c = static_cast<int>(idx % 3);
    const int64_t pix = idx / 3;
    const int x = static_cast<int>(pix % W_out);
    const int64_t t1 = pix / W_out;
    const int y = static_cast<int>(t1 % H_out);
    const int f = static_cast<int>(t1 / H_out);

    const int h = y >> 2;
    const int q_h = y & 3;
    const int w = x >> 2;
    const int r_w = x & 3;
    const int c_in = (c * 4 + r_w) * 4 + q_h;
    const float v = ld(in + (((static_cast<int64_t>(f) * H + h) * W + w) * 48) + c_in);
    const float u = fminf(fmaxf((v + 1.0f) * 0.5f, 0.0f), 1.0f);

    if (rgb_f32) rgb_f32[idx] = u;
    if (rgb_u8) {
        const int iv = static_cast<int>(lrintf(u * 255.0f));
        rgb_u8[idx] = static_cast<uint8_t>(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
    }
}

// 3D NA QKV prep (head_dim=64): optional per-head Q/K RMSNorm + (16,24,24) interleaved 3D RoPE; 1 warp per head.
extern "C" __global__ void __launch_bounds__(32)
ltx2_na3d_qkv_rope(const bf16* q_in, const bf16* k_in, const bf16* v_in,
                   const bf16* __restrict__ qw, const bf16* __restrict__ kw,
                   const float* __restrict__ cos_t, const float* __restrict__ sin_t,
                   const float* __restrict__ cos_h, const float* __restrict__ sin_h,
                   const float* __restrict__ cos_w, const float* __restrict__ sin_w,
                   bf16* q_out, bf16* k_out, bf16* v_out,
                   int F, int H, int W, int n_heads, int qkv_stride, float eps) {
    const int pix = blockIdx.x;
    const int hd = blockIdx.y;
    const int m = threadIdx.x;
    const int64_t n_pix = static_cast<int64_t>(F) * H * W;
    if (pix >= n_pix || hd >= n_heads) return;

    const int hw = H * W;
    const int f = pix / hw;
    const int rem = pix % hw;
    const int h = rem / W;
    const int w = rem % W;

    const int64_t in_off = static_cast<int64_t>(pix) * qkv_stride + hd * 64 + 2 * m;
    float q0 = ld(q_in + in_off);
    float q1 = ld(q_in + in_off + 1);
    float k0 = ld(k_in + in_off);
    float k1 = ld(k_in + in_off + 1);

    if (qw) {
        const float qss = warp_sum(q0 * q0 + q1 * q1);
        const float qinv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(qss, 64.0f), eps)));
        q0 = (q0 * qinv) * ld(qw + 2 * m);
        q1 = (q1 * qinv) * ld(qw + 2 * m + 1);
    }
    if (kw) {
        const float kss = warp_sum(k0 * k0 + k1 * k1);
        const float kinv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(kss, 64.0f), eps)));
        k0 = (k0 * kinv) * ld(kw + 2 * m);
        k1 = (k1 * kinv) * ld(kw + 2 * m + 1);
    }

    float c, s;
    if (m < 8) {
        c = cos_t[f * 8 + m];
        s = sin_t[f * 8 + m];
    } else if (m < 20) {
        c = cos_h[h * 12 + (m - 8)];
        s = sin_h[h * 12 + (m - 8)];
    } else {
        c = cos_w[w * 12 + (m - 20)];
        s = sin_w[w * 12 + (m - 20)];
    }

    const int64_t out_off = (static_cast<int64_t>(pix) * n_heads + hd) * 64 + 2 * m;
    q_out[out_off] = to_bf16(q0 * c - q1 * s);
    q_out[out_off + 1] = to_bf16(q0 * s + q1 * c);
    k_out[out_off] = to_bf16(k0 * c - k1 * s);
    k_out[out_off + 1] = to_bf16(k0 * s + k1 * c);
    if (v_in && v_out) {
        v_out[out_off] = v_in[in_off];
        v_out[out_off + 1] = v_in[in_off + 1];
    }
}

// 3D Neighborhood Attention (head_dim=64, shifted boundary window); 4 warps per block.
extern "C" __global__ void __launch_bounds__(128, 4)
ltx2_na3d_attn(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
               bf16* __restrict__ out, int F, int H, int W, int n_heads,
               int kt, int kh, int kw, int causal_t, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pix = blockIdx.x * 4 + warp;
    const int hd = blockIdx.y;
    const int64_t n_pix = static_cast<int64_t>(F) * H * W;
    if (pix >= n_pix || hd >= n_heads) return;

    const int hw = H * W;
    const int f = pix / hw;
    const int rem = pix % hw;
    const int h = rem / W;
    const int w = rem % W;

    const float sc = (scale > 0.0f) ? scale : 0.125f;
    const int64_t qoff = (static_cast<int64_t>(pix) * n_heads + hd) * 64 + 2 * lane;
    const float2 qf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q + qoff));

    const int eff_kt = min(kt, F);
    const int eff_kh = min(kh, H);
    const int eff_kw = min(kw, W);
    const int t0 = causal_t ? max(0, f - eff_kt + 1) : min(max(f - (eff_kt >> 1), 0), F - eff_kt);
    const int t1 = causal_t ? (f + 1) : (t0 + eff_kt);
    const int h0 = min(max(h - (eff_kh >> 1), 0), H - eff_kh);
    const int w0 = min(max(w - (eff_kw >> 1), 0), W - eff_kw);
    const int h1 = h0 + eff_kh;
    const int w1 = w0 + eff_kw;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    for (int nt = t0; nt < t1; ++nt) {
        for (int nh = h0; nh < h1; ++nh) {
            const int64_t row_pix = (static_cast<int64_t>(nt) * H + nh) * W;
            for (int nw = w0; nw < w1; ++nw) {
                const int64_t kv_off = ((row_pix + nw) * n_heads + hd) * 64 + 2 * lane;
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k + kv_off));
                const float dot = warp_sum(qf.x * kf.x + qf.y * kf.y) * sc;

                const bool better = dot > m_val;
                const float e = (m_val == -INFINITY) ? 0.0f : expf(better ? (m_val - dot) : (dot - m_val));
                const float alpha = better ? e : 1.0f;
                const float p = better ? 1.0f : e;
                l_val = l_val * alpha + p;
                if (better) m_val = dot;

                const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + kv_off));
                o0 = o0 * alpha + p * vf.x;
                o1 = o1 * alpha + p * vf.y;
            }
        }
    }

    const float inv_l = (l_val > 0.0f) ? __fdiv_rn(1.0f, l_val) : 0.0f;
    *reinterpret_cast<__nv_bfloat162*>(out + qoff) = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
}

// SwiGLU on BF16: out[n, d] = silu(gate[n*in_stride + d]) * up[n*in_stride + d]; grid (N, ceil(D/256)).
extern "C" __global__ void __launch_bounds__(256)
ltx2_swiglu_bf16(const bf16* __restrict__ gate, const bf16* __restrict__ up,
                 bf16* __restrict__ out, int N, int D, int in_stride) {
    const int n = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (n >= N || d >= D) return;
    const int64_t off = static_cast<int64_t>(n) * in_stride + d;
    out[static_cast<int64_t>(n) * D + d] = to_bf16(silu_f32(ld(gate + off)) * ld(up + off));
}

// Patchify-4 inverse of unpatchify_rgb: [F, H*4, W*4, C] -> [F, H, W, C*16] (c, p_t=1, r_w=4, q_h=4).
extern "C" __global__ void __launch_bounds__(256)
ltx2_patchify_4(const bf16* __restrict__ in, bf16* __restrict__ out, int F, int H, int W, int C) {
    const int C_out = C * 16;
    const int64_t total = static_cast<int64_t>(F) * H * W * C_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int co = static_cast<int>(idx % C_out);
    const int64_t pix = idx / C_out;
    const int w = static_cast<int>(pix % W);
    const int64_t t1 = pix / W;
    const int h = static_cast<int>(t1 % H);
    const int f = static_cast<int>(t1 / H);

    const int q_h = co & 3;
    const int r_w = (co >> 2) & 3;
    const int c = co >> 4;
    const int y = h * 4 + q_h;
    const int x = w * 4 + r_w;
    out[idx] = in[(((static_cast<int64_t>(f) * (H * 4) + y) * (W * 4) + x) * C) + c];
}

// DiffVAE RMSNorm with weight [C] and optional BF16 scale/shift + table modulation; grid (n_pix), block 256.
extern "C" __global__ void __launch_bounds__(256)
ltx2_vae_rms_mod_bf16(const bf16* x, const bf16* __restrict__ weight,
                      const bf16* __restrict__ scale_in, const bf16* __restrict__ shift_in,
                      const bf16* __restrict__ tbl_scale, const bf16* __restrict__ tbl_shift,
                      bf16* y, int n_pix, int C, float eps) {
    __shared__ float scratch[8];
    const int pix = blockIdx.x;
    if (pix >= n_pix || C <= 0) return;

    const bf16* xr = x + static_cast<int64_t>(pix) * C;
    bf16* yr = y + static_cast<int64_t>(pix) * C;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += 256) {
        const float v = ld(xr + c);
        ss += v * v;
    }
    const float tot = block_sum_serial(ss, scratch);
    const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(tot, static_cast<float>(C)), eps)));
    for (int c = threadIdx.x; c < C; c += 256) {
        float v = ld(xr + c) * inv;
        if (weight) v = v * ld(weight + c);
        const float sc = (scale_in ? ld(scale_in + c) : 0.0f) + (tbl_scale ? ld(tbl_scale + c) : 0.0f);
        const float sh = (shift_in ? ld(shift_in + c) : 0.0f) + (tbl_shift ? ld(tbl_shift + c) : 0.0f);
        if (scale_in || tbl_scale || shift_in || tbl_shift) v = v * (1.0f + sc) + sh;
        yr[c] = to_bf16(v);
    }
}
