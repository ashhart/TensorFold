// Muse Glimmer 1.5 ViT-G/14 vision tower, projector, and multimodal embedding override CUDA kernels.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/reduce.cuh"

namespace mg_vis {

using tf_common::block_sum_serial;
using tf_common::rms_scale;
using tf_common::warp_sum;
using tf_glue::tf_exp;

constexpr int kNormThreads = 256;
constexpr int kNormWarps = kNormThreads / 32;
constexpr int kAttnHeadDim = 96;
constexpr int kAttnPerLane = kAttnHeadDim / 32;

__device__ __forceinline__ float load16(const uint16_t* p, int64_t idx, int is_fp16) {
    const uint16_t raw = p[idx];
    return is_fp16 ? __half2float(__ushort_as_half(raw))
                   : __bfloat162float(__ushort_as_bfloat16(raw));
}

__device__ __forceinline__ uint16_t store16(float v, int is_fp16) {
    return is_fp16 ? __half_as_ushort(__float2half_rn(v))
                   : __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float round16(float v, int is_fp16) {
    const uint16_t raw = store16(v, is_fp16);
    return is_fp16 ? __half2float(__ushort_as_half(raw))
                   : __bfloat162float(__ushort_as_bfloat16(raw));
}

// Polynomial erf approximation (Abramowitz & Stegun 7.1.26).
__device__ __forceinline__ float mg_erf(float x) {
    const float a = fabsf(x);
    const float t = __fdiv_rn(1.0f, __fmaf_rn(0.3275911f, a, 1.0f));
    float poly = 1.061405429f;
    poly = __fmaf_rn(poly, t, -1.453152027f);
    poly = __fmaf_rn(poly, t, 1.421413741f);
    poly = __fmaf_rn(poly, t, -0.284496736f);
    poly = __fmaf_rn(poly, t, 0.254829592f);
    poly = __fmul_rn(poly, t);
    const float e = __fsub_rn(1.0f, __fmul_rn(poly, tf_exp(-__fmul_rn(a, a))));
    return x < 0.0f ? -e : e;
}

__device__ __forceinline__ float mg_gelu_erf(float x) {
    const float scaled = __fmul_rn(x, 0.70710678118654752f);
    return __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.0f, mg_erf(scaled)));
}

}  // namespace mg_vis

// Patch proj (f32[N,K]@W[D,K]^T) + 2D pos emb -> out[N,D]; grid (ceil_div(D,4),N), block 128.
extern "C" __global__ void __launch_bounds__(128)
tf_mg_vis_patch_embed(const float* __restrict__ pixels, const uint16_t* __restrict__ weight,
                      const uint16_t* __restrict__ pos_emb, uint16_t* __restrict__ out,
                      int n_patches, int k_dim, int d_dim, int gh, int gw, int pos_h, int pos_w,
                      int use_ij, int is_fp16) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= n_patches || d >= d_dim) return;

    const int64_t x_base = static_cast<int64_t>(r) * static_cast<int64_t>(k_dim);
    const int64_t w_base = static_cast<int64_t>(d) * static_cast<int64_t>(k_dim);
    float acc = 0.0f;
    for (int k = lane; k < k_dim; k += 32) {
        const float xv = pixels[x_base + k];
        const float wv = mg_vis::load16(weight, w_base + k, is_fp16);
        acc = __fmaf_rn(xv, wv, acc);
    }
    acc = mg_vis::warp_sum(acc);

    if (lane == 0) {
        const int gh_eff = (use_ij != 0) ? gh : gw;
        const int gw_eff = (use_ij != 0) ? gw : gh;
        const int py = r / gw_eff;
        const int px = r % gw_eff;
        const float h_pos = __fsub_rn(
            __fmul_rn(__fadd_rn(static_cast<float>(py), 0.5f),
                      __fdiv_rn(static_cast<float>(pos_h), static_cast<float>(gh_eff))),
            0.5f);
        const float w_pos = __fsub_rn(
            __fmul_rn(__fadd_rn(static_cast<float>(px), 0.5f),
                      __fdiv_rn(static_cast<float>(pos_w), static_cast<float>(gw_eff))),
            0.5f);
        const int hf = static_cast<int>(floorf(h_pos));
        const int wf = static_cast<int>(floorf(w_pos));
        const int hc = hf + 1;
        const int wc = wf + 1;
        const float h_frac = __fsub_rn(h_pos, static_cast<float>(hf));
        const float w_frac = __fsub_rn(w_pos, static_cast<float>(wf));
        const float om_h = __fsub_rn(1.0f, h_frac);
        const float om_w = __fsub_rn(1.0f, w_frac);

        const bool hf_ok = (hf >= 0 && hf < pos_h);
        const bool hc_ok = (hc >= 0 && hc < pos_h);
        const bool wf_ok = (wf >= 0 && wf < pos_w);
        const bool wc_ok = (wc >= 0 && wc < pos_w);

        const int hf_c = hf < 0 ? 0 : (hf >= pos_h ? pos_h - 1 : hf);
        const int hc_c = hc < 0 ? 0 : (hc >= pos_h ? pos_h - 1 : hc);
        const int wf_c = wf < 0 ? 0 : (wf >= pos_w ? pos_w - 1 : wf);
        const int wc_c = wc < 0 ? 0 : (wc >= pos_w ? pos_w - 1 : wc);

        const float w00 = (hf_ok && wf_ok) ? __fmul_rn(om_h, om_w) : 0.0f;
        const float w01 = (hf_ok && wc_ok) ? __fmul_rn(om_h, w_frac) : 0.0f;
        const float w10 = (hc_ok && wf_ok) ? __fmul_rn(h_frac, om_w) : 0.0f;
        const float w11 = (hc_ok && wc_ok) ? __fmul_rn(h_frac, w_frac) : 0.0f;

        const int64_t i00 = (static_cast<int64_t>(hf_c) * pos_w + wf_c) * d_dim + d;
        const int64_t i01 = (static_cast<int64_t>(hf_c) * pos_w + wc_c) * d_dim + d;
        const int64_t i10 = (static_cast<int64_t>(hc_c) * pos_w + wf_c) * d_dim + d;
        const int64_t i11 = (static_cast<int64_t>(hc_c) * pos_w + wc_c) * d_dim + d;

        float pval = __fmul_rn(w00, mg_vis::load16(pos_emb, i00, is_fp16));
        pval = __fmaf_rn(w01, mg_vis::load16(pos_emb, i01, is_fp16), pval);
        pval = __fmaf_rn(w10, mg_vis::load16(pos_emb, i10, is_fp16), pval);
        pval = __fmaf_rn(w11, mg_vis::load16(pos_emb, i11, is_fp16), pval);

        out[static_cast<int64_t>(r) * d_dim + d] = mg_vis::store16(__fadd_rn(acc, pval), is_fp16);
    }
}

// Standard 2-pass FP32 LayerNorm with affine weight+bias; grid (rows,1,1), block (256,1,1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_layer_norm(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                     const uint16_t* __restrict__ b, uint16_t* __restrict__ y, int rows,
                     int d_dim, float eps, int is_fp16) {
    __shared__ float scratch[mg_vis::kNormWarps];
    const int64_t row = blockIdx.x;
    if (row >= static_cast<int64_t>(rows)) return;
    const int64_t base = row * static_cast<int64_t>(d_dim);

    float sum = 0.0f;
    for (int d = threadIdx.x; d < d_dim; d += blockDim.x) {
        sum = __fadd_rn(sum, mg_vis::load16(x, base + d, is_fp16));
    }
    const float mean = __fdiv_rn(mg_vis::block_sum_serial(sum, scratch), static_cast<float>(d_dim));

    float vsum = 0.0f;
    for (int d = threadIdx.x; d < d_dim; d += blockDim.x) {
        const float diff = __fsub_rn(mg_vis::load16(x, base + d, is_fp16), mean);
        vsum = __fmaf_rn(diff, diff, vsum);
    }
    const float inv = mg_vis::rms_scale(mg_vis::block_sum_serial(vsum, scratch), d_dim, eps);

    for (int d = threadIdx.x; d < d_dim; d += blockDim.x) {
        const float n = __fmul_rn(__fsub_rn(mg_vis::load16(x, base + d, is_fp16), mean), inv);
        const float wv = mg_vis::load16(w, d, is_fp16);
        const float bv = mg_vis::load16(b, d, is_fp16);
        y[base + d] = mg_vis::store16(__fmaf_rn(n, wv, bv), is_fp16);
    }
}

// Weightless FP32 RMSNorm (perception_emb_norm); grid (rows,1,1), block (256,1,1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_rms_norm_weightless(const uint16_t* __restrict__ x, uint16_t* __restrict__ y, int rows,
                              int d_dim, float eps, int is_fp16) {
    __shared__ float scratch[mg_vis::kNormWarps];
    const int64_t row = blockIdx.x;
    if (row >= static_cast<int64_t>(rows)) return;
    const int64_t base = row * static_cast<int64_t>(d_dim);

    float ss = 0.0f;
    for (int d = threadIdx.x; d < d_dim; d += blockDim.x) {
        const float v = mg_vis::load16(x, base + d, is_fp16);
        ss = __fmaf_rn(v, v, ss);
    }
    const float inv = mg_vis::rms_scale(mg_vis::block_sum_serial(ss, scratch), d_dim, eps);

    for (int d = threadIdx.x; d < d_dim; d += blockDim.x) {
        const float v = mg_vis::load16(x, base + d, is_fp16);
        y[base + d] = mg_vis::store16(__fmul_rn(v, inv), is_fp16);
    }
}

// In-place bias add: y[r, d] += b[d]. Grid: (ceil_div(rows * D, 256), 1, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_add_bias(uint16_t* __restrict__ y, const uint16_t* __restrict__ b, int rows, int d_dim,
                   int is_fp16) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * static_cast<int64_t>(d_dim);
    if (idx >= total) return;
    const int d = static_cast<int>(idx % d_dim);
    const float v = __fadd_rn(mg_vis::load16(y, idx, is_fp16), mg_vis::load16(b, d, is_fp16));
    y[idx] = mg_vis::store16(v, is_fp16);
}

// In-place bias + erf GELU: y[r, d] = gelu(y[r, d] + b[d]).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_bias_gelu(uint16_t* __restrict__ y, const uint16_t* __restrict__ b, int rows, int d_dim,
                    int is_fp16) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * static_cast<int64_t>(d_dim);
    if (idx >= total) return;
    const int d = static_cast<int>(idx % d_dim);
    const float v = __fadd_rn(mg_vis::load16(y, idx, is_fp16), mg_vis::load16(b, d, is_fp16));
    y[idx] = mg_vis::store16(mg_vis::mg_gelu_erf(v), is_fp16);
}

// In-place erf GELU for bias-free vision_adapter fc1/fc2.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_gelu(uint16_t* __restrict__ y, int64_t count, int is_fp16) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float v = mg_vis::load16(y, idx, is_fp16);
    y[idx] = mg_vis::store16(mg_vis::mg_gelu_erf(v), is_fp16);
}

// Residual update: res[r, d] = res[r, d] + upd[r, d] + b[d].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_bias_res_add(uint16_t* __restrict__ res, const uint16_t* __restrict__ upd,
                       const uint16_t* __restrict__ b, int rows, int d_dim, int is_fp16) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * static_cast<int64_t>(d_dim);
    if (idx >= total) return;
    const int d = static_cast<int>(idx % d_dim);
    const float s = __fadd_rn(__fadd_rn(mg_vis::load16(res, idx, is_fp16),
                                        mg_vis::load16(upd, idx, is_fp16)),
                              mg_vis::load16(b, d, is_fp16));
    res[idx] = mg_vis::store16(s, is_fp16);
}

// Row gather permutation: dst[r, d] = src[perm[r], d].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_permute(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                  const uint32_t* __restrict__ perm, int rows, int d_dim) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * static_cast<int64_t>(d_dim);
    if (idx >= total) return;
    const int r = static_cast<int>(idx / d_dim);
    const int d = static_cast<int>(idx % d_dim);
    const int64_t sr = static_cast<int64_t>(perm[r]);
    dst[idx] = src[sr * static_cast<int64_t>(d_dim) + d];
}

// In-place NeoX half-split 2D RoPE on Q and K ([rows, n_heads, head_dim]); 256 threads/block.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_rope2d(uint16_t* __restrict__ q, uint16_t* __restrict__ k,
                 const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl, int rows,
                 int n_heads, int head_dim, int is_fp16) {
    const int half_dim = head_dim >> 1;
    const int64_t per_row = static_cast<int64_t>(n_heads) * static_cast<int64_t>(half_dim);
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * per_row;
    if (idx >= total) return;

    const int64_t r = idx / per_row;
    const int rem = static_cast<int>(idx % per_row);
    const int h = rem / half_dim;
    const int d = rem % half_dim;

    const int64_t cs_idx = r * static_cast<int64_t>(half_dim) + d;
    const float c = cos_tbl[cs_idx];
    const float s = sin_tbl[cs_idx];

    const int64_t row_base =
        (r * static_cast<int64_t>(n_heads) + static_cast<int64_t>(h)) * static_cast<int64_t>(head_dim);

    const float q0 = mg_vis::load16(q, row_base + d, is_fp16);
    const float q1 = mg_vis::load16(q, row_base + d + half_dim, is_fp16);
    q[row_base + d] = mg_vis::store16(__fsub_rn(__fmul_rn(q0, c), __fmul_rn(q1, s)), is_fp16);
    q[row_base + d + half_dim] =
        mg_vis::store16(__fadd_rn(__fmul_rn(q1, c), __fmul_rn(q0, s)), is_fp16);

    const float k0 = mg_vis::load16(k, row_base + d, is_fp16);
    const float k1 = mg_vis::load16(k, row_base + d + half_dim, is_fp16);
    k[row_base + d] = mg_vis::store16(__fsub_rn(__fmul_rn(k0, c), __fmul_rn(k1, s)), is_fp16);
    k[row_base + d + half_dim] =
        mg_vis::store16(__fadd_rn(__fmul_rn(k1, c), __fmul_rn(k0, s)), is_fp16);
}

// Default FP32 online-softmax ViT attention (head_dim=96, 4 rows/block); grid (n_heads,ceil_div(rows,4)).
extern "C" __global__ void __launch_bounds__(128)
tf_mg_vis_attn(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
               const uint16_t* __restrict__ v, uint16_t* __restrict__ out,
               const uint32_t* __restrict__ seg_bounds, int rows, int n_heads, int full_attn,
               float sm_scale, int is_fp16) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = static_cast<int>(blockIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * 4;
    if (h >= n_heads || row0 >= rows) return;

    const int r = row0 + warp;
    const bool valid = (r < rows);
    const int64_t row_stride = static_cast<int64_t>(n_heads) * mg_vis::kAttnHeadDim;
    const int64_t h_off = static_cast<int64_t>(h) * mg_vis::kAttnHeadDim;

    int my_start = 0;
    int my_end = rows;
    if (full_attn == 0 && valid) {
        my_start = static_cast<int>(seg_bounds[static_cast<int64_t>(r) * 2]);
        my_end = static_cast<int>(seg_bounds[static_cast<int64_t>(r) * 2 + 1]);
    }

    int k_start = 0;
    int k_end = rows;
    if (full_attn == 0) {
        k_start = rows;
        k_end = 0;
        for (int q_i = 0; q_i < 4; ++q_i) {
            const int rr = row0 + q_i;
            if (rr < rows) {
                const int s0 = static_cast<int>(seg_bounds[static_cast<int64_t>(rr) * 2]);
                const int s1 = static_cast<int>(seg_bounds[static_cast<int64_t>(rr) * 2 + 1]);
                if (s0 < k_start) k_start = s0;
                if (s1 > k_end) k_end = s1;
            }
        }
    }

    float q_reg[mg_vis::kAttnPerLane] = {0.0f, 0.0f, 0.0f};
    if (valid) {
        const int64_t q_base = static_cast<int64_t>(r) * row_stride + h_off;
#pragma unroll
        for (int j = 0; j < mg_vis::kAttnPerLane; ++j) {
            q_reg[j] = __fmul_rn(mg_vis::load16(q, q_base + lane + j * 32, is_fp16), sm_scale);
        }
    }

    float m = -INFINITY;
    float l = 0.0f;
    float acc[mg_vis::kAttnPerLane] = {0.0f, 0.0f, 0.0f};

    __shared__ uint16_t tk[16][mg_vis::kAttnHeadDim];
    __shared__ uint16_t tv[16][mg_vis::kAttnHeadDim];

    for (int kb = k_start; kb < k_end; kb += 16) {
        const int tile_len = (k_end - kb) < 16 ? (k_end - kb) : 16;
        const int total_elems = tile_len * mg_vis::kAttnHeadDim;
        for (int idx = tid; idx < total_elems; idx += 128) {
            const int kk = idx / mg_vis::kAttnHeadDim;
            const int dd = idx % mg_vis::kAttnHeadDim;
            const int64_t off = static_cast<int64_t>(kb + kk) * row_stride + h_off + dd;
            tk[kk][dd] = k[off];
            tv[kk][dd] = v[off];
        }
        __syncthreads();

        if (valid) {
            for (int kk = 0; kk < tile_len; ++kk) {
                const int k_idx = kb + kk;
                if (k_idx < my_start || k_idx >= my_end) continue;
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < mg_vis::kAttnPerLane; ++j) {
                    const float kv = mg_vis::load16(&tk[kk][0], lane + j * 32, is_fp16);
                    dot = __fmaf_rn(q_reg[j], kv, dot);
                }
                const float score = mg_vis::warp_sum(dot);
                const float m_new = fmaxf(m, score);
                const float alpha = (l > 0.0f) ? mg_vis::tf_exp(__fsub_rn(m, m_new)) : 0.0f;
                const float p = mg_vis::tf_exp(__fsub_rn(score, m_new));
                l = __fmaf_rn(l, alpha, p);
                m = m_new;
#pragma unroll
                for (int j = 0; j < mg_vis::kAttnPerLane; ++j) {
                    const float vv = mg_vis::load16(&tv[kk][0], lane + j * 32, is_fp16);
                    acc[j] = __fmaf_rn(acc[j], alpha, __fmul_rn(p, vv));
                }
            }
        }
        __syncthreads();
    }

    if (valid) {
        const float inv_l = (l > 0.0f) ? __fdiv_rn(1.0f, l) : 0.0f;
        const int64_t o_base = static_cast<int64_t>(r) * row_stride + h_off;
#pragma unroll
        for (int j = 0; j < mg_vis::kAttnPerLane; ++j) {
            out[o_base + lane + j * 32] = mg_vis::store16(__fmul_rn(acc[j], inv_l), is_fp16);
        }
    }
}

// Video spatial 2x2 average pooling in FP32: [gh * gw, D] -> [(gh/2) * (gw/2), D].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_video_pool(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int gh, int gw,
                     int d_dim, int is_fp16) {
    const int oh = gh >> 1;
    const int ow = gw >> 1;
    const int64_t n_out = static_cast<int64_t>(oh) * static_cast<int64_t>(ow);
    const int64_t total = n_out * static_cast<int64_t>(d_dim);
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t out_row = idx / d_dim;
    const int c = static_cast<int>(idx % d_dim);
    const int64_t ry = out_row / ow;
    const int64_t rx = out_row % ow;
    const int64_t r00 = ((ry * 2) * gw + (rx * 2)) * d_dim + c;
    const int64_t r01 = ((ry * 2) * gw + (rx * 2 + 1)) * d_dim + c;
    const int64_t r10 = ((ry * 2 + 1) * gw + (rx * 2)) * d_dim + c;
    const int64_t r11 = ((ry * 2 + 1) * gw + (rx * 2 + 1)) * d_dim + c;
    const float s0 = __fadd_rn(mg_vis::load16(src, r00, is_fp16), mg_vis::load16(src, r01, is_fp16));
    const float s1 = __fadd_rn(mg_vis::load16(src, r10, is_fp16), mg_vis::load16(src, r11, is_fp16));
    dst[idx] = mg_vis::store16(__fmul_rn(0.25f, __fadd_rn(s0, s1)), is_fp16);
}

// 2x2 channel-major pixel shuffle: [gh * gw, D] -> [(gh/2) * (gw/2), D * 4].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_pixel_shuffle(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int gh,
                        int gw, int d_dim) {
    const int oh = gh >> 1;
    const int ow = gw >> 1;
    const int64_t n_out = static_cast<int64_t>(oh) * static_cast<int64_t>(ow);
    const int64_t total = n_out * static_cast<int64_t>(d_dim);
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t out_row = idx / d_dim;
    const int c = static_cast<int>(idx % d_dim);
    const int64_t ty = out_row / ow;
    const int64_t tx = out_row % ow;
    const int64_t out_base = out_row * (static_cast<int64_t>(d_dim) * 4) + static_cast<int64_t>(c) * 4;
    dst[out_base + 0] = src[((ty * 2) * gw + (tx * 2)) * d_dim + c];
    dst[out_base + 1] = src[((ty * 2) * gw + (tx * 2 + 1)) * d_dim + c];
    dst[out_base + 2] = src[((ty * 2 + 1) * gw + (tx * 2)) * d_dim + c];
    dst[out_base + 3] = src[((ty * 2 + 1) * gw + (tx * 2 + 1)) * d_dim + c];
}

// Widen `count` 16-bit vision embedding rows into the FP32 text residual buffer.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_embed_override_f32(const uint16_t* __restrict__ src, float* __restrict__ dst_residual,
                             int count, int d_dim, int src_row, int dst_row, int is_fp16) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(count) * static_cast<int64_t>(d_dim);
    if (idx >= total) return;
    const int64_t r = idx / d_dim;
    const int d = static_cast<int>(idx % d_dim);
    const int64_t s_idx = (static_cast<int64_t>(src_row) + r) * d_dim + d;
    const int64_t d_idx = (static_cast<int64_t>(dst_row) + r) * d_dim + d;
    dst_residual[d_idx] = mg_vis::load16(src, s_idx, is_fp16);
}
