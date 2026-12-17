// Native CUDA kernels for Qwen-Image-2.1 DiT (sm_121 BF16 pipeline).
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/reduce.cuh"
#include "common/qmm_frag.cuh"
#include "common/cp_async.cuh"
#include "qwen_image_prefill.cuh"
#include "qwen_image_fa2.cuh"

namespace tf_qi {

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }

using tf_common::warp_sum;

}  // namespace tf_qi

using namespace tf_qi;

// ZeroCenteredRMSNorm: y = bf16(f32_rms_norm(x, eps) * (1 + f32(w))). One 256-thread block per row.
extern "C" __global__ void __launch_bounds__(256)
tf_qi_text_norm(const bf16* __restrict__ X, const bf16* __restrict__ W, bf16* __restrict__ Y, int width, float eps) {
    __shared__ float part[8];
    const bf16* x = X + (size_t)blockIdx.x * width;
    bf16* y = Y + (size_t)blockIdx.x * width;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        const float v = ld(x + i);
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += part[w];
    const float inv = rsqrtf(total / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        const float wv = ld(W + i) + 1.0f;
        y[i] = __float2bfloat16_rn(ld(x + i) * inv * wv);
    }
}

// GELU (tanh approximation), elementwise on BF16 tensor.
extern "C" __global__ void __launch_bounds__(256)
tf_qi_gelu_tanh(const bf16* __restrict__ X, bf16* __restrict__ Y, int64_t count) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    const float x = ld(X + i);
    const float k = 0.7978845608028654f;
    const float y = 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
    Y[i] = __float2bfloat16_rn(y);
}

// Elementwise SiLU on small vectors (e.g., 4096 timestep embeddings).
extern "C" __global__ void __launch_bounds__(256)
tf_qi_silu(const bf16* __restrict__ X, bf16* __restrict__ Y, int64_t count) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    const float x = ld(X + i);
    Y[i] = __float2bfloat16_rn(x / (1.0f + expf(-x)));
}

// Apply tanh in-place on gates g1, g2 of modulation [B, 4 * width], layout per batch: [s1 | g1 | s2 | g2].
extern "C" __global__ void __launch_bounds__(256)
tf_qi_mod_tanh(bf16* __restrict__ M, int width, int batches) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= width) return;
    for (int b = 0; b < batches; ++b) {
        bf16* g1 = M + (size_t)b * 4 * width + width + c;
        bf16* g2 = M + (size_t)b * 4 * width + 3 * width + c;
        *g1 = __float2bfloat16_rn(tanhf(ld(g1)));
        *g2 = __float2bfloat16_rn(tanhf(ld(g2)));
    }
}

// Modulated affine-free LayerNorm (eps=1e-6) with uint4 vector loads for width==4096.
extern "C" __global__ void __launch_bounds__(256)
tf_qi_mod_norm(const bf16* __restrict__ X, const bf16* __restrict__ S, bf16* __restrict__ Y, int width, int batch_rows,
               int mod_stride, float eps) {
    __shared__ float part_sum[8];
    __shared__ float part_sq[8];
    const int r = blockIdx.x;
    const int b = (batch_rows > 0) ? (r / batch_rows) : 0;
    const bf16* x = X + (size_t)r * width;
    const bf16* s = S + (size_t)b * mod_stride;
    bf16* y = Y + (size_t)r * width;
    float xs[16];
    float sum = 0.0f;
    if (width == 4096) {
        const int base = threadIdx.x * 16;
        const uint4 xw0 = *reinterpret_cast<const uint4*>(x + base);
        const uint4 xw1 = *reinterpret_cast<const uint4*>(x + base + 8);
        const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
        const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xs[i] = __bfloat162float(xb0[i]);
            xs[i + 8] = __bfloat162float(xb1[i]);
            sum += xs[i] + xs[i + 8];
        }
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float v = ld(x + i);
            xs[nloc++] = v;
            sum += v;
        }
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = sum;
    __syncthreads();
    float tot_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_sum += part_sum[w];
    const float mean = tot_sum / (float)width;
    float vsum = 0.0f;
    if (width == 4096) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float d = xs[i] - mean;
            vsum += d * d;
        }
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float d = xs[nloc++] - mean;
            vsum += d * d;
        }
    }
    vsum = warp_sum(vsum);
    if ((threadIdx.x & 31) == 0) part_sq[threadIdx.x >> 5] = vsum;
    __syncthreads();
    float tot_var = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_var += part_sq[w];
    const float inv = rsqrtf(tot_var / (float)width + eps);
    if (width == 4096) {
        const int base = threadIdx.x * 16;
        const uint4 sw0 = *reinterpret_cast<const uint4*>(s + base);
        const uint4 sw1 = *reinterpret_cast<const uint4*>(s + base + 8);
        const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
        const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
        uint4 yw0, yw1;
        bf16* yb0 = reinterpret_cast<bf16*>(&yw0);
        bf16* yb1 = reinterpret_cast<bf16*>(&yw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float n0 = bf((xs[i] - mean) * inv);
            const float n1 = bf((xs[i + 8] - mean) * inv);
            yb0[i] = __float2bfloat16_rn(n0 * (1.0f + __bfloat162float(sb0[i])));
            yb1[i] = __float2bfloat16_rn(n1 * (1.0f + __bfloat162float(sb1[i])));
        }
        *reinterpret_cast<uint4*>(y + base) = yw0;
        *reinterpret_cast<uint4*>(y + base + 8) = yw1;
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float sc = 1.0f + ld(s + i);
            const float norm_v = bf((xs[nloc++] - mean) * inv);
            y[i] = __float2bfloat16_rn(norm_v * sc);
        }
    }
}

// Fused gate_add + mod_norm: X[r,c] = bf(X + Y * G[b,c]), then Out = bf(bf((X - mean) * inv) * (1 + S[b,c])).
extern "C" __global__ void __launch_bounds__(256)
tf_qi_gate_add_mod_norm(bf16* __restrict__ X, const bf16* __restrict__ Y, const bf16* __restrict__ G,
                         const bf16* __restrict__ S, bf16* __restrict__ Out, int width, int batch_rows,
                         int mod_stride, float eps) {
    __shared__ float part_sum[8];
    __shared__ float part_sq[8];
    const int r = blockIdx.x;
    const int b = (batch_rows > 0) ? (r / batch_rows) : 0;
    bf16* x = X + (size_t)r * width;
    const bf16* y = Y + (size_t)r * width;
    const bf16* g = G + (size_t)b * mod_stride;
    const bf16* s = S + (size_t)b * mod_stride;
    bf16* out = Out + (size_t)r * width;
    float xs[16];
    float sum = 0.0f;
    if (width == 4096) {
        const int base = threadIdx.x * 16;
        const uint4 xw0 = *reinterpret_cast<const uint4*>(x + base);
        const uint4 xw1 = *reinterpret_cast<const uint4*>(x + base + 8);
        const uint4 yw0 = *reinterpret_cast<const uint4*>(y + base);
        const uint4 yw1 = *reinterpret_cast<const uint4*>(y + base + 8);
        const uint4 gw0 = *reinterpret_cast<const uint4*>(g + base);
        const uint4 gw1 = *reinterpret_cast<const uint4*>(g + base + 8);
        const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
        const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
        const bf16* yb0 = reinterpret_cast<const bf16*>(&yw0);
        const bf16* yb1 = reinterpret_cast<const bf16*>(&yw1);
        const bf16* gb0 = reinterpret_cast<const bf16*>(&gw0);
        const bf16* gb1 = reinterpret_cast<const bf16*>(&gw1);
        uint4 hw0, hw1;
        bf16* hb0 = reinterpret_cast<bf16*>(&hw0);
        bf16* hb1 = reinterpret_cast<bf16*>(&hw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v0 = bf(__bfloat162float(xb0[i]) + __bfloat162float(yb0[i]) * __bfloat162float(gb0[i]));
            const float v1 = bf(__bfloat162float(xb1[i]) + __bfloat162float(yb1[i]) * __bfloat162float(gb1[i]));
            xs[i] = v0;
            xs[i + 8] = v1;
            sum += v0 + v1;
            hb0[i] = __float2bfloat16_rn(v0);
            hb1[i] = __float2bfloat16_rn(v1);
        }
        *reinterpret_cast<uint4*>(x + base) = hw0;
        *reinterpret_cast<uint4*>(x + base + 8) = hw1;
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float v = bf(ld(x + i) + ld(y + i) * ld(g + i));
            x[i] = __float2bfloat16_rn(v);
            xs[nloc++] = v;
            sum += v;
        }
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = sum;
    __syncthreads();
    float tot_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_sum += part_sum[w];
    const float mean = tot_sum / (float)width;
    float vsum = 0.0f;
    if (width == 4096) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float d = xs[i] - mean;
            vsum += d * d;
        }
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float d = xs[nloc++] - mean;
            vsum += d * d;
        }
    }
    vsum = warp_sum(vsum);
    if ((threadIdx.x & 31) == 0) part_sq[threadIdx.x >> 5] = vsum;
    __syncthreads();
    float tot_var = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_var += part_sq[w];
    const float inv = rsqrtf(tot_var / (float)width + eps);
    if (width == 4096) {
        const int base = threadIdx.x * 16;
        const uint4 sw0 = *reinterpret_cast<const uint4*>(s + base);
        const uint4 sw1 = *reinterpret_cast<const uint4*>(s + base + 8);
        const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
        const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
        uint4 yw0, yw1;
        bf16* yb0 = reinterpret_cast<bf16*>(&yw0);
        bf16* yb1 = reinterpret_cast<bf16*>(&yw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float n0 = bf((xs[i] - mean) * inv);
            const float n1 = bf((xs[i + 8] - mean) * inv);
            yb0[i] = __float2bfloat16_rn(n0 * (1.0f + __bfloat162float(sb0[i])));
            yb1[i] = __float2bfloat16_rn(n1 * (1.0f + __bfloat162float(sb1[i])));
        }
        *reinterpret_cast<uint4*>(out + base) = yw0;
        *reinterpret_cast<uint4*>(out + base + 8) = yw1;
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float sc = 1.0f + ld(s + i);
            const float norm_v = bf((xs[nloc++] - mean) * inv);
            out[i] = __float2bfloat16_rn(norm_v * sc);
        }
    }
}

// Per-head Q/K RMSNorm (D=128) + interleaved 3D RoPE + V scatter for B=1 prefix/single or B=2 CFG batched.
extern "C" __global__ void __launch_bounds__(256)
tf_qi_qk_rope(const bf16* __restrict__ QKV, const bf16* __restrict__ NQ, const bf16* __restrict__ NK,
              const float* __restrict__ CS, const float* __restrict__ SN, bf16* __restrict__ Qout,
              bf16* __restrict__ Kc0, bf16* __restrict__ Vc0, bf16* __restrict__ Kc1, bf16* __restrict__ Vc1,
              int rows, int batch_rows, int heads, int p0_0, int p0_1, float eps) {
    const int r = blockIdx.x;
    const int h = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (h >= heads || r >= rows) return;
    const int hidden = heads * 128;
    const size_t in_off = (size_t)r * 3 * hidden + h * 128 + lane * 4;
    const uint2 qraw = *reinterpret_cast<const uint2*>(QKV + in_off);
    const uint2 kraw = *reinterpret_cast<const uint2*>(QKV + in_off + hidden);
    const uint2 vraw = *reinterpret_cast<const uint2*>(QKV + in_off + 2 * hidden);
    const uint2 nqr = *reinterpret_cast<const uint2*>(NQ + lane * 4);
    const uint2 nkr = *reinterpret_cast<const uint2*>(NK + lane * 4);
    const bf16* qb = reinterpret_cast<const bf16*>(&qraw);
    const bf16* kb = reinterpret_cast<const bf16*>(&kraw);
    const bf16* nqb = reinterpret_cast<const bf16*>(&nqr);
    const bf16* nkb = reinterpret_cast<const bf16*>(&nkr);
    float q[4], k[4], qq = 0.0f, kk = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = __bfloat162float(qb[i]);
        k[i] = __bfloat162float(kb[i]);
        qq += q[i] * q[i];
        kk += k[i] * k[i];
    }
    const float qinv = rsqrtf(warp_sum(qq) / 128.0f + eps);
    const float kinv = rsqrtf(warp_sum(kk) / 128.0f + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = bf(q[i] * qinv * __bfloat162float(nqb[i]));
        k[i] = bf(k[i] * kinv * __bfloat162float(nkb[i]));
    }
    const int b = (batch_rows > 0) ? (r / batch_rows) : 0;
    const int rb = (batch_rows > 0) ? (r % batch_rows) : r;
    const size_t rope_row = (size_t)(batch_rows > 0 ? r : rb);
    const size_t q_dst = (size_t)r * hidden + h * 128 + lane * 4;
    bf16* kd = (b == 0 ? Kc0 : Kc1) + (size_t)((b == 0 ? p0_0 : p0_1) + rb) * hidden + h * 128 + lane * 4;
    bf16* vd = (b == 0 ? Vc0 : Vc1) + (size_t)((b == 0 ? p0_0 : p0_1) + rb) * hidden + h * 128 + lane * 4;
    uint2 qo_w, ko_w;
    bf16* qob = reinterpret_cast<bf16*>(&qo_w);
    bf16* kob = reinterpret_cast<bf16*>(&ko_w);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int j = 2 * lane + p;
        const float c = CS[rope_row * 64 + j];
        const float s = SN[rope_row * 64 + j];
        const float q0 = q[2 * p], q1 = q[2 * p + 1];
        const float k0 = k[2 * p], k1 = k[2 * p + 1];
        qob[2 * p] = __float2bfloat16_rn(c * q0 - s * q1);
        qob[2 * p + 1] = __float2bfloat16_rn(s * q0 + c * q1);
        kob[2 * p] = __float2bfloat16_rn(c * k0 - s * k1);
        kob[2 * p + 1] = __float2bfloat16_rn(s * k0 + c * k1);
    }
    *reinterpret_cast<uint2*>(Qout + q_dst) = qo_w;
    *reinterpret_cast<uint2*>(kd) = ko_w;
    *reinterpret_cast<uint2*>(vd) = vraw;
}

// Residual + gated add (uint4 vectorized): x[r, c] = bf16(f32(x[r, c]) + f32(y[r, c]) * f32(g[b, c])).
extern "C" __global__ void __launch_bounds__(256)
tf_qi_gate_add(bf16* __restrict__ X, const bf16* __restrict__ Y, const bf16* __restrict__ G, int width, int rows,
               int batch_rows, int mod_stride) {
    const int c = (blockIdx.y * 256 + threadIdx.x) * 8;
    const int r = blockIdx.x;
    if (c >= width || r >= rows) return;
    const int b = (batch_rows > 0) ? (r / batch_rows) : 0;
    const size_t idx = (size_t)r * width + c;
    const uint4 xw = *reinterpret_cast<const uint4*>(X + idx);
    const uint4 yw = *reinterpret_cast<const uint4*>(Y + idx);
    const uint4 gw = *reinterpret_cast<const uint4*>(G + (size_t)b * mod_stride + c);
    const bf16* xb = reinterpret_cast<const bf16*>(&xw);
    const bf16* yb = reinterpret_cast<const bf16*>(&yw);
    const bf16* gb = reinterpret_cast<const bf16*>(&gw);
    uint4 ow;
    bf16* ob = reinterpret_cast<bf16*>(&ow);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16_rn(__bfloat162float(xb[i]) + __bfloat162float(yb[i]) * __bfloat162float(gb[i]));
    }
    *reinterpret_cast<uint4*>(X + idx) = ow;
}

// Fused gate_up [rows, 2*width] -> out [rows, width] = bf16(silu(gate) * up), uint4 vectorized.
extern "C" __global__ void __launch_bounds__(256)
tf_qi_swiglu(const bf16* __restrict__ GU, bf16* __restrict__ O, int width, int rows) {
    const int c = (blockIdx.y * 256 + threadIdx.x) * 8;
    const int r = blockIdx.x;
    if (c >= width || r >= rows) return;
    const size_t row_off = (size_t)r * 2 * width + c;
    const uint4 gw = *reinterpret_cast<const uint4*>(GU + row_off);
    const uint4 uw = *reinterpret_cast<const uint4*>(GU + row_off + width);
    const bf16* gb = reinterpret_cast<const bf16*>(&gw);
    const bf16* ub = reinterpret_cast<const bf16*>(&uw);
    uint4 ow;
    bf16* ob = reinterpret_cast<bf16*>(&ow);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = __bfloat162float(gb[i]);
        const float u = __bfloat162float(ub[i]);
        const float sg = bf(__fdividef(g, 1.0f + __expf(-g)));
        ob[i] = __float2bfloat16_rn(sg * u);
    }
    *reinterpret_cast<uint4*>(O + (size_t)r * width + c) = ow;
}

// Transpose [C=64, N] <-> [N, C=64]: img_pack copies [B, 64, N] -> [B, N, 64] if dir==0, inverse if dir==1.
extern "C" __global__ void __launch_bounds__(256)
tf_qi_img_transpose(const bf16* __restrict__ In, bf16* __restrict__ Out, int n_tok, int batches, int dir) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = batches * n_tok * 64;
    if (idx >= total) return;
    const int b = idx / (n_tok * 64);
    const int rem = idx % (n_tok * 64);
    if (dir == 0) {
        const int tok = rem / 64;
        const int c = rem % 64;
        Out[idx] = In[(size_t)b * 64 * n_tok + (size_t)c * n_tok + tok];
    } else {
        const int c = rem / n_tok;
        const int tok = rem % n_tok;
        Out[idx] = In[(size_t)b * 64 * n_tok + (size_t)tok * 64 + c];
    }
}

// CFG-combined velocity and Euler update on x_lat [64*N].
extern "C" __global__ void __launch_bounds__(256)
tf_qi_euler_step(bf16* __restrict__ X, const bf16* __restrict__ VC, const bf16* __restrict__ VU, int count, float cfg,
                 float dt, int has_uncond) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    const float vc = ld(VC + i);
    const float v = has_uncond ? (ld(VU + i) + cfg * (vc - ld(VU + i))) : vc;
    X[i] = __float2bfloat16_rn(ld(X + i) + v * dt);
}

// Add F32 tensor scaled by factor into BF16 tensor in-place (for LoRA weight merge W += scale * (B @ A)).
extern "C" __global__ void __launch_bounds__(256)
tf_qi_lora_add(bf16* __restrict__ W, const float* __restrict__ Delta, int64_t count, float scale) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    W[i] = __float2bfloat16_rn(ld(W + i) + Delta[i] * scale);
}

// Cast F32 -> BF16.
extern "C" __global__ void __launch_bounds__(256)
tf_qi_cast_f32_bf16(const float* __restrict__ Src, bf16* __restrict__ Dst, int64_t count) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    Dst[i] = __float2bfloat16_rn(Src[i]);
}

// Token ID embedding gather: Y[r, c] = Emb[ids[r], c], width=4096. Grid: (L, width/256).
extern "C" __global__ void __launch_bounds__(256)
tf_qi_embed_gather(const int32_t* __restrict__ Ids, const bf16* __restrict__ Emb, bf16* __restrict__ Y, int width,
                   int rows) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (r >= rows || c >= width) return;
    const int id = Ids[r];
    Y[(size_t)r * width + c] = Emb[(size_t)id * width + c];
}

// Standard RMSNorm (without +1.0): Y[r, c] = bf16(f32_rms_norm(X[r, :], eps) * f32(W[c])). Grid: (rows).
extern "C" __global__ void __launch_bounds__(256)
tf_qi_rmsnorm(const bf16* __restrict__ X, const bf16* __restrict__ W, bf16* __restrict__ Y, int width, float eps) {
    __shared__ float part[8];
    const bf16* x = X + (size_t)blockIdx.x * width;
    bf16* y = Y + (size_t)blockIdx.x * width;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        const float v = ld(x + i);
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += part[w];
    const float inv = rsqrtf(total / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        y[i] = __float2bfloat16_rn(ld(x + i) * inv * ld(W + i));
    }
}

// Qwen3-VL TE per-head Q/K RMSNorm + split-half 1D RoPE + V scatter from fused QKV; grid (L, ceil(H+2*HK, 8)).
extern "C" __global__ void __launch_bounds__(256)
tf_qi_qwen3_qk_rope(const bf16* __restrict__ QKV, const bf16* __restrict__ NQ, const bf16* __restrict__ NK,
                    const float* __restrict__ CS, const float* __restrict__ SN, bf16* __restrict__ Qout,
                    bf16* __restrict__ Kout, bf16* __restrict__ Vout, int rows, int h_q, int h_kv, float eps) {
    const int r = blockIdx.x;
    const int ghead = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_heads = h_q + 2 * h_kv;
    if (r >= rows || ghead >= total_heads) return;

    const size_t src_off = ((size_t)r * total_heads + ghead) * 128 + lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(QKV + src_off);
    if (ghead >= h_q + h_kv) {
        const int hv = ghead - h_q - h_kv;
        *reinterpret_cast<uint2*>(Vout + ((size_t)r * h_kv + hv) * 128 + lane * 4) = raw;
        return;
    }

    const bool is_k = ghead >= h_q;
    const bf16* norm_w = is_k ? NK : NQ;
    const uint2 nw_raw = *reinterpret_cast<const uint2*>(norm_w + lane * 4);
    const bf16* rb = reinterpret_cast<const bf16*>(&raw);
    const bf16* nwb = reinterpret_cast<const bf16*>(&nw_raw);

    float val[4], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        val[i] = __bfloat162float(rb[i]);
        ss += val[i] * val[i];
    }
    const float inv = rsqrtf(warp_sum(ss) / 128.0f + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        val[i] = bf(val[i] * inv * __bfloat162float(nwb[i]));
    }

    const float sign = (lane < 16) ? -1.0f : 1.0f;
    uint2 out_w;
    bf16* ob = reinterpret_cast<bf16*>(&out_w);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float partner = sign * __shfl_xor_sync(0xffffffffu, val[i], 16);
        const int j = (lane & 15) * 4 + i;
        const float c = CS[(size_t)r * 64 + j];
        const float s = SN[(size_t)r * 64 + j];
        ob[i] = __float2bfloat16_rn(val[i] * c + partner * s);
    }

    if (is_k) {
        const int hk = ghead - h_q;
        *reinterpret_cast<uint2*>(Kout + ((size_t)r * h_kv + hk) * 128 + lane * 4) = out_w;
    } else {
        *reinterpret_cast<uint2*>(Qout + ((size_t)r * h_q + ghead) * 128 + lane * 4) = out_w;
    }
}

// Residual add in-place: X[i] = bf16(f32(X[i]) + f32(Y[i])).
extern "C" __global__ void __launch_bounds__(256)
tf_qi_residual_add(bf16* __restrict__ X, const bf16* __restrict__ Y, int64_t count) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    X[i] = __float2bfloat16_rn(ld(X + i) + ld(Y + i));
}
