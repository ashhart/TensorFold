#pragma once
namespace tf_id46 {

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }

using tf_common::warp_sum;

}  // namespace tf_id46

using namespace tf_id46;

// Row-wise RMSNorm for width == 4608 (288 threads = 9 warps, 16 cols/thread).
extern "C" __global__ void __launch_bounds__(288)
tf_id46_rmsnorm_4608(const bf16* __restrict__ X, const bf16* __restrict__ W, bf16* __restrict__ Y, float eps) {
    __shared__ float part[9];
    const int r = blockIdx.x;
    const int base = threadIdx.x * 16;
    const bf16* x = X + (size_t)r * 4608 + base;
    bf16* y = Y + (size_t)r * 4608 + base;

    const uint4 xw0 = *reinterpret_cast<const uint4*>(x);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(x + 8);
    const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
    const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
    float xs[16], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        xs[i] = __bfloat162float(xb0[i]);
        xs[i + 8] = __bfloat162float(xb1[i]);
        ss += xs[i] * xs[i] + xs[i + 8] * xs[i + 8];
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) tot += part[w];
    const float inv = rsqrtf(tot / 4608.0f + eps);

    const uint4 ww0 = *reinterpret_cast<const uint4*>(W + base);
    const uint4 ww1 = *reinterpret_cast<const uint4*>(W + base + 8);
    const bf16* wb0 = reinterpret_cast<const bf16*>(&ww0);
    const bf16* wb1 = reinterpret_cast<const bf16*>(&ww1);
    uint4 yw0, yw1;
    bf16* yb0 = reinterpret_cast<bf16*>(&yw0);
    bf16* yb1 = reinterpret_cast<bf16*>(&yw1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        yb0[i] = __float2bfloat16_rn(bf(xs[i] * inv) * __bfloat162float(wb0[i]));
        yb1[i] = __float2bfloat16_rn(bf(xs[i + 8] * inv) * __bfloat162float(wb1[i]));
    }
    *reinterpret_cast<uint4*>(y) = yw0;
    *reinterpret_cast<uint4*>(y + 8) = yw1;
}

// Generic vectorized RMSNorm (e.g., llm_cond_norm width=53248, eps=1e-6). 256 threads/row.
extern "C" __global__ void __launch_bounds__(256)
tf_id46_rmsnorm(const bf16* __restrict__ X, const bf16* __restrict__ W, bf16* __restrict__ Y, int width, float eps) {
    __shared__ float part[8];
    const bf16* x = X + (size_t)blockIdx.x * width;
    bf16* y = Y + (size_t)blockIdx.x * width;
    float ss = 0.0f;
    const int n8 = width / 8;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    for (int i = threadIdx.x; i < n8; i += 256) {
        const uint4 xw = xv[i];
        const bf16* xb = reinterpret_cast<const bf16*>(&xw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = __bfloat162float(xb[j]);
            ss += v * v;
        }
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += part[w];
    const float inv = rsqrtf(tot / (float)width + eps);
    const uint4* wv = reinterpret_cast<const uint4*>(W);
    uint4* yv = reinterpret_cast<uint4*>(y);
    for (int i = threadIdx.x; i < n8; i += 256) {
        const uint4 xw = xv[i];
        const uint4 ww = wv[i];
        const bf16* xb = reinterpret_cast<const bf16*>(&xw);
        const bf16* wb = reinterpret_cast<const bf16*>(&ww);
        uint4 yw;
        bf16* yb = reinterpret_cast<bf16*>(&yw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            yb[j] = __float2bfloat16_rn(bf(__bfloat162float(xb[j]) * inv) * __bfloat162float(wb[j]));
        }
        yv[i] = yw;
    }
}

// Elementwise SiLU: Y = bf16(x / (1 + expf(-x)))
extern "C" __global__ void __launch_bounds__(256)
tf_id46_silu(const bf16* __restrict__ X, bf16* __restrict__ Y, int64_t count) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    const float x = ld(X + i);
    Y[i] = __float2bfloat16_rn(x / (1.0f + expf(-x)));
}

// Vectorized SwiGLU: out = bf16(silu(w1) * w3) from [rows, 2 * width] input.
extern "C" __global__ void __launch_bounds__(256)
tf_id46_swiglu(const bf16* __restrict__ W13, bf16* __restrict__ Out, int width, int rows) {
    const int r = blockIdx.x;
    const int base = (blockIdx.y * 256 + threadIdx.x) * 8;
    if (r >= rows || base >= width) return;
    const size_t row_off = (size_t)r * 2 * width + base;
    const uint4 w1v = *reinterpret_cast<const uint4*>(W13 + row_off);
    const uint4 w3v = *reinterpret_cast<const uint4*>(W13 + row_off + width);
    const bf16* w1b = reinterpret_cast<const bf16*>(&w1v);
    const bf16* w3b = reinterpret_cast<const bf16*>(&w3v);
    uint4 ov;
    bf16* ob = reinterpret_cast<bf16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = __bfloat162float(w1b[i]);
        const float u = __bfloat162float(w3b[i]);
        ob[i] = __float2bfloat16_rn(bf(g / (1.0f + expf(-g))) * u);
    }
    *reinterpret_cast<uint4*>(Out + (size_t)r * width + base) = ov;
}

// Residual add in-place: X += Y
extern "C" __global__ void __launch_bounds__(256)
tf_id46_residual_add(bf16* __restrict__ X, const bf16* __restrict__ Y, int64_t count) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    X[i] = __float2bfloat16_rn(ld(X + i) + ld(Y + i));
}

// Gather Qwen3-VL hidden layers into interleaved [L, hidden * num_taps] BF16; grid (rows, 16).
extern "C" __global__ void __launch_bounds__(256)
tf_id46_stack_te_taps(const bf16* const* __restrict__ taps, bf16* __restrict__ out, int rows, int hidden, int num_taps) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (r >= rows || d >= hidden) return;
    bf16* dst = out + ((size_t)r * hidden + d) * num_taps;
    const size_t src_idx = (size_t)r * hidden + d;
    for (int t = 0; t < num_taps; ++t) {
        dst[t] = taps[t][src_idx];
    }
}

// Mask indicator and combine H = cond_bias + (r >= cond_len ? Xproj : 0) for width=4608.
extern "C" __global__ void __launch_bounds__(288)
tf_id46_combine_step_input(const bf16* __restrict__ Xproj, const bf16* __restrict__ CondBias,
                           bf16* __restrict__ H, int cond_len, int rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int base = threadIdx.x * 16;
    const uint4 cw0 = *reinterpret_cast<const uint4*>(CondBias + (size_t)r * 4608 + base);
    const uint4 cw1 = *reinterpret_cast<const uint4*>(CondBias + (size_t)r * 4608 + base + 8);
    if (r < cond_len) {
        *reinterpret_cast<uint4*>(H + (size_t)r * 4608 + base) = cw0;
        *reinterpret_cast<uint4*>(H + (size_t)r * 4608 + base + 8) = cw1;
        return;
    }
    const uint4 xw0 = *reinterpret_cast<const uint4*>(Xproj + (size_t)r * 4608 + base);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(Xproj + (size_t)r * 4608 + base + 8);
    const bf16* cb0 = reinterpret_cast<const bf16*>(&cw0);
    const bf16* cb1 = reinterpret_cast<const bf16*>(&cw1);
    const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
    const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
    uint4 hw0, hw1;
    bf16* hb0 = reinterpret_cast<bf16*>(&hw0);
    bf16* hb1 = reinterpret_cast<bf16*>(&hw1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        hb0[i] = __float2bfloat16_rn(__bfloat162float(xb0[i]) + __bfloat162float(cb0[i]));
        hb1[i] = __float2bfloat16_rn(__bfloat162float(xb1[i]) + __bfloat162float(cb1[i]));
    }
    *reinterpret_cast<uint4*>(H + (size_t)r * 4608 + base) = hw0;
    *reinterpret_cast<uint4*>(H + (size_t)r * 4608 + base + 8) = hw1;
}

// Compute cos/sin [L, 128] f32 for Ideogram MRoPE from position_ids [L, 3] i32 and inv_freq [128] f32.
extern "C" __global__ void __launch_bounds__(128)
tf_id46_build_mrope(const int* __restrict__ pos_ids, const float* __restrict__ inv_freq,
                    float* __restrict__ cos_out, float* __restrict__ sin_out, int L) {
    const int r = blockIdx.x;
    const int j = threadIdx.x;
    if (r >= L || j >= 128) return;
    int axis = 0;
    if (j < 60) {
        const int rem = j % 3;
        if (rem == 1) axis = 1;
        else if (rem == 2) axis = 2;
    }
    const float p = (float)pos_ids[(size_t)r * 3 + axis];
    const float ang = p * inv_freq[j];
    float s, c;
    __sincosf(ang, &s, &c);
    cos_out[(size_t)r * 128 + j] = c;
    sin_out[(size_t)r * 128 + j] = s;
}

// Compute Ideogram4_6EmbedScalar sinusoidal input [4608] in BF16.
extern "C" __global__ void __launch_bounds__(256)
tf_id46_t_sinusoidal(float t_scalar, bf16* __restrict__ out) {
    const int half = 2304;
    const float t_bf = bf(t_scalar);
    const float scaled = 1.0e4f * t_bf;
    const float log_1e4 = logf(1.0e4f);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < half; i += gridDim.x * 256) {
        const float freq = expf(-log_1e4 * ((float)i / (float)(half - 1)));
        const float ang = scaled * freq;
        out[i] = __float2bfloat16_rn(sinf(ang));
        out[i + half] = __float2bfloat16_rn(cosf(ang));
    }
}

// Modulated tanh on adaln_modulation output [18432]: chunks [scale_msa | gate_msa | scale_mlp | gate_mlp].
extern "C" __global__ void __launch_bounds__(256)
tf_id46_mod_tanh(bf16* __restrict__ mod) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= 4608) return;
    bf16* g1 = mod + 4608 + c;
    bf16* g2 = mod + 3 * 4608 + c;
    *g1 = __float2bfloat16_rn(tanhf(ld(g1)));
    *g2 = __float2bfloat16_rn(tanhf(ld(g2)));
}

// BF16 Pre-Attn modulated RMSNorm: Y = bf16(bf16(rms_norm(X, eps) * W_norm) * (1 + S))
extern "C" __global__ void __launch_bounds__(288)
tf_id46_mod_rmsnorm(const bf16* __restrict__ X, const bf16* __restrict__ W, const bf16* __restrict__ S,
                    bf16* __restrict__ Y, float eps) {
    __shared__ float part[9];
    const int r = blockIdx.x;
    const int base = threadIdx.x * 16;
    const bf16* x = X + (size_t)r * 4608 + base;
    bf16* y = Y + (size_t)r * 4608 + base;

    const uint4 xw0 = *reinterpret_cast<const uint4*>(x);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(x + 8);
    const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
    const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
    float xs[16], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        xs[i] = __bfloat162float(xb0[i]);
        xs[i + 8] = __bfloat162float(xb1[i]);
        ss += xs[i] * xs[i] + xs[i + 8] * xs[i + 8];
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) tot += part[w];
    const float inv = rsqrtf(tot / 4608.0f + eps);

    const uint4 ww0 = *reinterpret_cast<const uint4*>(W + base);
    const uint4 ww1 = *reinterpret_cast<const uint4*>(W + base + 8);
    const uint4 sw0 = *reinterpret_cast<const uint4*>(S + base);
    const uint4 sw1 = *reinterpret_cast<const uint4*>(S + base + 8);
    const bf16* wb0 = reinterpret_cast<const bf16*>(&ww0);
    const bf16* wb1 = reinterpret_cast<const bf16*>(&ww1);
    const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
    const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
    uint4 yw0, yw1;
    bf16* yb0 = reinterpret_cast<bf16*>(&yw0);
    bf16* yb1 = reinterpret_cast<bf16*>(&yw1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float n0 = bf(xs[i] * inv) * __bfloat162float(wb0[i]);
        const float n1 = bf(xs[i + 8] * inv) * __bfloat162float(wb1[i]);
        yb0[i] = __float2bfloat16_rn(bf(n0) * (1.0f + __bfloat162float(sb0[i])));
        yb1[i] = __float2bfloat16_rn(bf(n1) * (1.0f + __bfloat162float(sb1[i])));
    }
    *reinterpret_cast<uint4*>(y) = yw0;
    *reinterpret_cast<uint4*>(y + 8) = yw1;
}

// BF16 Sandwich Post-Op (X += G * rms_norm(Y, W2)) fused with optional Next Mod-RMSNorm.
extern "C" __global__ void __launch_bounds__(288)
tf_id46_sandwich_add_mod_rmsnorm(bf16* __restrict__ X, const bf16* __restrict__ Y, const bf16* __restrict__ W2,
                                 const bf16* __restrict__ G, const bf16* __restrict__ Wnext,
                                 const bf16* __restrict__ Snext, bf16* __restrict__ Out, float eps) {
    __shared__ float part[9];
    const int r = blockIdx.x;
    const int base = threadIdx.x * 16;
    bf16* xp = X + (size_t)r * 4608 + base;
    const bf16* yp = Y + (size_t)r * 4608 + base;

    const uint4 yw0 = *reinterpret_cast<const uint4*>(yp);
    const uint4 yw1 = *reinterpret_cast<const uint4*>(yp + 8);
    const bf16* yb0 = reinterpret_cast<const bf16*>(&yw0);
    const bf16* yb1 = reinterpret_cast<const bf16*>(&yw1);
    float ys[16], yss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ys[i] = __bfloat162float(yb0[i]);
        ys[i + 8] = __bfloat162float(yb1[i]);
        yss += ys[i] * ys[i] + ys[i + 8] * ys[i + 8];
    }
    yss = warp_sum(yss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = yss;
    __syncthreads();
    float ytot = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) ytot += part[w];
    const float yinv = rsqrtf(ytot / 4608.0f + eps);

    const uint4 xw0 = *reinterpret_cast<const uint4*>(xp);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(xp + 8);
    const uint4 w2w0 = *reinterpret_cast<const uint4*>(W2 + base);
    const uint4 w2w1 = *reinterpret_cast<const uint4*>(W2 + base + 8);
    const uint4 gw0 = *reinterpret_cast<const uint4*>(G + base);
    const uint4 gw1 = *reinterpret_cast<const uint4*>(G + base + 8);
    const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
    const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
    const bf16* w2b0 = reinterpret_cast<const bf16*>(&w2w0);
    const bf16* w2b1 = reinterpret_cast<const bf16*>(&w2w1);
    const bf16* gb0 = reinterpret_cast<const bf16*>(&gw0);
    const bf16* gb1 = reinterpret_cast<const bf16*>(&gw1);

    float xs[16], xss = 0.0f;
    uint4 out_xw0, out_xw1;
    bf16* oxb0 = reinterpret_cast<bf16*>(&out_xw0);
    bf16* oxb1 = reinterpret_cast<bf16*>(&out_xw1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float n0 = bf(bf(ys[i] * yinv) * __bfloat162float(w2b0[i]));
        const float n1 = bf(bf(ys[i + 8] * yinv) * __bfloat162float(w2b1[i]));
        const float xv0 = bf(__bfloat162float(xb0[i]) + bf(__bfloat162float(gb0[i]) * n0));
        const float xv1 = bf(__bfloat162float(xb1[i]) + bf(__bfloat162float(gb1[i]) * n1));
        xs[i] = xv0;
        xs[i + 8] = xv1;
        xss += xv0 * xv0 + xv1 * xv1;
        oxb0[i] = __float2bfloat16_rn(xv0);
        oxb1[i] = __float2bfloat16_rn(xv1);
    }
    *reinterpret_cast<uint4*>(xp) = out_xw0;
    *reinterpret_cast<uint4*>(xp + 8) = out_xw1;
    if (!Wnext || !Out) return;

    __syncthreads();
    xss = warp_sum(xss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = xss;
    __syncthreads();
    float xtot = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) xtot += part[w];
    const float xinv = rsqrtf(xtot / 4608.0f + eps);

    const uint4 wnw0 = *reinterpret_cast<const uint4*>(Wnext + base);
    const uint4 wnw1 = *reinterpret_cast<const uint4*>(Wnext + base + 8);
    const uint4 snw0 = *reinterpret_cast<const uint4*>(Snext + base);
    const uint4 snw1 = *reinterpret_cast<const uint4*>(Snext + base + 8);
    const bf16* wnb0 = reinterpret_cast<const bf16*>(&wnw0);
    const bf16* wnb1 = reinterpret_cast<const bf16*>(&wnw1);
    const bf16* snb0 = reinterpret_cast<const bf16*>(&snw0);
    const bf16* snb1 = reinterpret_cast<const bf16*>(&snw1);
    uint4 ow0, ow1;
    bf16* ob0 = reinterpret_cast<bf16*>(&ow0);
    bf16* ob1 = reinterpret_cast<bf16*>(&ow1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float nn0 = bf(xs[i] * xinv) * __bfloat162float(wnb0[i]);
        const float nn1 = bf(xs[i + 8] * xinv) * __bfloat162float(wnb1[i]);
        ob0[i] = __float2bfloat16_rn(bf(nn0) * (1.0f + __bfloat162float(snb0[i])));
        ob1[i] = __float2bfloat16_rn(bf(nn1) * (1.0f + __bfloat162float(snb1[i])));
    }
    bf16* outp = Out + (size_t)r * 4608 + base;
    *reinterpret_cast<uint4*>(outp) = ow0;
    *reinterpret_cast<uint4*>(outp + 8) = ow1;
}

// Final LayerNorm(4608, elementwise_affine=False, eps=1e-6) * (1 + scale)
extern "C" __global__ void __launch_bounds__(288)
tf_id46_final_norm_mod(const bf16* __restrict__ X, const bf16* __restrict__ S, bf16* __restrict__ Out, float eps) {
    __shared__ float part_sum[9];
    __shared__ float part_sq[9];
    const int r = blockIdx.x;
    const int base = threadIdx.x * 16;
    const bf16* x = X + (size_t)r * 4608 + base;

    const uint4 xw0 = *reinterpret_cast<const uint4*>(x);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(x + 8);
    const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
    const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
    float xs[16], sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        xs[i] = __bfloat162float(xb0[i]);
        xs[i + 8] = __bfloat162float(xb1[i]);
        sum += xs[i] + xs[i + 8];
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = sum;
    __syncthreads();
    float tot_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) tot_sum += part_sum[w];
    const float mean = tot_sum / 4608.0f;

    float vsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float d = xs[i] - mean;
        vsum += d * d;
    }
    vsum = warp_sum(vsum);
    if ((threadIdx.x & 31) == 0) part_sq[threadIdx.x >> 5] = vsum;
    __syncthreads();
    float tot_var = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) tot_var += part_sq[w];
    const float inv = rsqrtf(tot_var / 4608.0f + eps);

    const uint4 sw0 = *reinterpret_cast<const uint4*>(S + base);
    const uint4 sw1 = *reinterpret_cast<const uint4*>(S + base + 8);
    const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
    const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
    uint4 ow0, ow1;
    bf16* ob0 = reinterpret_cast<bf16*>(&ow0);
    bf16* ob1 = reinterpret_cast<bf16*>(&ow1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float n0 = bf((xs[i] - mean) * inv);
        const float n1 = bf((xs[i + 8] - mean) * inv);
        ob0[i] = __float2bfloat16_rn(n0 * (1.0f + __bfloat162float(sb0[i])));
        ob1[i] = __float2bfloat16_rn(n1 * (1.0f + __bfloat162float(sb1[i])));
    }
    bf16* outp = Out + (size_t)r * 4608 + base;
    *reinterpret_cast<uint4*>(outp) = ow0;
    *reinterpret_cast<uint4*>(outp + 8) = ow1;
}

// Per-head Q/K RMSNorm (D=256) + split-half rotate ((-x2, x1), half=128) 3D MRoPE + V scatter.
extern "C" __global__ void __launch_bounds__(256)
tf_id46_qk_mrope_d256(const bf16* __restrict__ QKV, const bf16* __restrict__ NQ, const bf16* __restrict__ NK,
                      const float* __restrict__ CS, const float* __restrict__ SN, bf16* __restrict__ Qout,
                      bf16* __restrict__ Kout, bf16* __restrict__ Vout, int rows, int heads, float eps) {
    const int r = blockIdx.x;
    const int h = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows || h >= heads) return;
    const int hidden = heads * 256;
    const size_t in_off = (size_t)r * 3 * hidden + h * 256 + lane * 8;
    const uint4 qraw = *reinterpret_cast<const uint4*>(QKV + in_off);
    const uint4 kraw = *reinterpret_cast<const uint4*>(QKV + in_off + hidden);
    const uint4 vraw = *reinterpret_cast<const uint4*>(QKV + in_off + 2 * hidden);
    const size_t out_off = (size_t)r * hidden + h * 256 + lane * 8;
    *reinterpret_cast<uint4*>(Vout + out_off) = vraw;

    const uint4 nqr = *reinterpret_cast<const uint4*>(NQ + lane * 8);
    const uint4 nkr = *reinterpret_cast<const uint4*>(NK + lane * 8);
    const bf16* qb = reinterpret_cast<const bf16*>(&qraw);
    const bf16* kb = reinterpret_cast<const bf16*>(&kraw);
    const bf16* nqb = reinterpret_cast<const bf16*>(&nqr);
    const bf16* nkb = reinterpret_cast<const bf16*>(&nkr);

    float q[8], k[8], qq = 0.0f, kk = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = __bfloat162float(qb[i]);
        k[i] = __bfloat162float(kb[i]);
        qq += q[i] * q[i];
        kk += k[i] * k[i];
    }
    const float qinv = rsqrtf(warp_sum(qq) / 256.0f + eps);
    const float kinv = rsqrtf(warp_sum(kk) / 256.0f + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = bf(q[i] * qinv * __bfloat162float(nqb[i]));
        k[i] = bf(k[i] * kinv * __bfloat162float(nkb[i]));
    }

    const float sign = (lane < 16) ? -1.0f : 1.0f;
    const int j_base = (lane & 15) * 8;
    const float* cs_row = CS + (size_t)r * 128 + j_base;
    const float* sn_row = SN + (size_t)r * 128 + j_base;
    uint4 qo_w, ko_w;
    bf16* qob = reinterpret_cast<bf16*>(&qo_w);
    bf16* kob = reinterpret_cast<bf16*>(&ko_w);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float qp = sign * __shfl_xor_sync(0xffffffffu, q[i], 16);
        const float kp = sign * __shfl_xor_sync(0xffffffffu, k[i], 16);
        const float c = cs_row[i];
        const float s = sn_row[i];
        qob[i] = __float2bfloat16_rn(q[i] * c + qp * s);
        kob[i] = __float2bfloat16_rn(k[i] * c + kp * s);
    }
    *reinterpret_cast<uint4*>(Qout + out_off) = qo_w;
    *reinterpret_cast<uint4*>(Kout + out_off) = ko_w;
}
