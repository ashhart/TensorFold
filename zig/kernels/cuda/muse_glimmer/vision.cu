// Muse Glimmer 1.5 Vision Tower, Projector, and Embedding Override CUDA kernels (sm_80-sm_121, exact FP32).

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/qmm_frag.cuh"
#include "common/reduce.cuh"

namespace mg_vis {

using tf_common::block_sum_serial;
using tf_common::rms_scale;
using tf_common::warp_sum;

constexpr int kWarps256 = 256 / 32;

__device__ __forceinline__ float load_bf16(const uint16_t* p, int64_t idx) {
    return __bfloat162float(__ushort_as_bfloat16(p[idx]));
}

__device__ __forceinline__ uint16_t store_bf16(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float gelu_erf(float x) {
    // Exact FP32 0.5 * x * erfc(-x / sqrt(2)) avoids cancellation in the negative tail.
    const float z = __fmul_rn(x, 0.70710678118654752f);
    return __fmul_rn(__fmul_rn(0.5f, x), erfcf(-z));
}

}  // namespace mg_vis

// Patch projection (f32[N, K] @ bf16[D, K]^T) + bilinear 2D pos embedding -> bf16[N, D].
extern "C" __global__ void __launch_bounds__(128)
tf_mg_vis_patch_embed(const float* pixels, const uint16_t* __restrict__ W,
                      const uint16_t* __restrict__ pos_emb, uint16_t* __restrict__ out,
                      uint32_t N, uint32_t K, uint32_t D, uint32_t gh, uint32_t gw,
                      uint32_t pos_h, uint32_t pos_w, uint32_t use_ij) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const uint32_t r = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d = blockIdx.x * 4u + warp;
    if (r >= N || d >= D) return;

    const float* xr = pixels + static_cast<int64_t>(r) * K;
    const uint16_t* wr = W + static_cast<int64_t>(d) * K;
    float acc = 0.0f;
    for (uint32_t i = lane; i < K; i += 32u) {
        acc = __fadd_rn(acc, __fmul_rn(xr[i], mg_vis::load_bf16(wr, i)));
    }
    acc = mg_vis::warp_sum(acc);

    if (lane == 0u) {
        const uint32_t gh_eff = (use_ij != 0u) ? gh : gw;
        const uint32_t gw_eff = (use_ij != 0u) ? gw : gh;
        const uint32_t py = r / gw_eff;
        const uint32_t px = r % gw_eff;
        const float h_pos = __fsub_rn(__fmul_rn(__fadd_rn(static_cast<float>(py), 0.5f),
                                                __fdiv_rn(static_cast<float>(pos_h), static_cast<float>(gh_eff))),
                                      0.5f);
        const float w_pos = __fsub_rn(__fmul_rn(__fadd_rn(static_cast<float>(px), 0.5f),
                                                __fdiv_rn(static_cast<float>(pos_w), static_cast<float>(gw_eff))),
                                      0.5f);
        const int hf = static_cast<int>(floorf(h_pos));
        const int wf = static_cast<int>(floorf(w_pos));
        const int hc = hf + 1;
        const int wc = wf + 1;
        const float h_frac = __fsub_rn(h_pos, static_cast<float>(hf));
        const float w_frac = __fsub_rn(w_pos, static_cast<float>(wf));

        const bool hf_ok = (hf >= 0 && hf < static_cast<int>(pos_h));
        const bool hc_ok = (hc >= 0 && hc < static_cast<int>(pos_h));
        const bool wf_ok = (wf >= 0 && wf < static_cast<int>(pos_w));
        const bool wc_ok = (wc >= 0 && wc < static_cast<int>(pos_w));

        const uint32_t hf_c = static_cast<uint32_t>(max(0, min(hf, static_cast<int>(pos_h) - 1)));
        const uint32_t hc_c = static_cast<uint32_t>(max(0, min(hc, static_cast<int>(pos_h) - 1)));
        const uint32_t wf_c = static_cast<uint32_t>(max(0, min(wf, static_cast<int>(pos_w) - 1)));
        const uint32_t wc_c = static_cast<uint32_t>(max(0, min(wc, static_cast<int>(pos_w) - 1)));

        const float om_h = __fsub_rn(1.0f, h_frac);
        const float om_w = __fsub_rn(1.0f, w_frac);
        const float w00 = (hf_ok && wf_ok) ? __fmul_rn(om_h, om_w) : 0.0f;
        const float w01 = (hf_ok && wc_ok) ? __fmul_rn(om_h, w_frac) : 0.0f;
        const float w10 = (hc_ok && wf_ok) ? __fmul_rn(h_frac, om_w) : 0.0f;
        const float w11 = (hc_ok && wc_ok) ? __fmul_rn(h_frac, w_frac) : 0.0f;

        const int64_t i00 = static_cast<int64_t>(hf_c * pos_w + wf_c) * D + d;
        const int64_t i01 = static_cast<int64_t>(hf_c * pos_w + wc_c) * D + d;
        const int64_t i10 = static_cast<int64_t>(hc_c * pos_w + wf_c) * D + d;
        const int64_t i11 = static_cast<int64_t>(hc_c * pos_w + wc_c) * D + d;

        float pval = __fmul_rn(w00, mg_vis::load_bf16(pos_emb, i00));
        pval = __fadd_rn(pval, __fmul_rn(w01, mg_vis::load_bf16(pos_emb, i01)));
        pval = __fadd_rn(pval, __fmul_rn(w10, mg_vis::load_bf16(pos_emb, i10)));
        pval = __fadd_rn(pval, __fmul_rn(w11, mg_vis::load_bf16(pos_emb, i11)));
        out[static_cast<int64_t>(r) * D + d] = mg_vis::store_bf16(__fadd_rn(acc, pval));
    }
}

// Standard FP32 LayerNorm: y = ((x - mean) * rsqrt(var + eps)) * w + b.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_layer_norm(const uint16_t* X, const uint16_t* __restrict__ W,
                     const uint16_t* __restrict__ B, uint16_t* __restrict__ Y,
                     uint32_t rows, uint32_t D, float eps) {
    __shared__ float scratch[mg_vis::kWarps256];
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const int64_t base = static_cast<int64_t>(r) * D;

    float sum = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        sum = __fadd_rn(sum, mg_vis::load_bf16(X, base + d));
    }
    sum = mg_vis::block_sum_serial(sum, scratch);
    const float mean = __fdiv_rn(sum, static_cast<float>(D));

    float vsum = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        const float diff = __fsub_rn(mg_vis::load_bf16(X, base + d), mean);
        vsum = __fadd_rn(vsum, __fmul_rn(diff, diff));
    }
    vsum = mg_vis::block_sum_serial(vsum, scratch);
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(vsum, static_cast<float>(D)), eps));

    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        const float n = __fmul_rn(__fsub_rn(mg_vis::load_bf16(X, base + d), mean), inv);
        const float val = __fadd_rn(__fmul_rn(n, mg_vis::load_bf16(W, d)), mg_vis::load_bf16(B, d));
        Y[base + d] = mg_vis::store_bf16(val);
    }
}

// Weightless FP32 RMSNorm (perception_emb_norm): y = x * rsqrt(mean(x^2) + eps).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_rms_norm_weightless(const uint16_t* X, uint16_t* __restrict__ Y,
                              uint32_t rows, uint32_t D, float eps) {
    __shared__ float scratch[mg_vis::kWarps256];
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const int64_t base = static_cast<int64_t>(r) * D;

    float ssq = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        const float v = mg_vis::load_bf16(X, base + d);
        ssq = __fadd_rn(ssq, __fmul_rn(v, v));
    }
    ssq = mg_vis::block_sum_serial(ssq, scratch);
    const float inv = mg_vis::rms_scale(ssq, static_cast<int>(D), eps);

    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        Y[base + d] = mg_vis::store_bf16(__fmul_rn(mg_vis::load_bf16(X, base + d), inv));
    }
}

// In-place y[r, d] += b[d]. Grid: (ceilDiv(D, 32), ceilDiv(rows, 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_add_bias(uint16_t* Y, const uint16_t* __restrict__ B,
                   uint32_t rows, uint32_t D) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= rows) return;
    const int64_t i = static_cast<int64_t>(r) * D + d;
    Y[i] = mg_vis::store_bf16(__fadd_rn(mg_vis::load_bf16(Y, i), mg_vis::load_bf16(B, d)));
}

// In-place y[r, d] = gelu_erf(y[r, d] + b[d]).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_bias_gelu(uint16_t* Y, const uint16_t* __restrict__ B,
                    uint32_t rows, uint32_t D) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= rows) return;
    const int64_t i = static_cast<int64_t>(r) * D + d;
    Y[i] = mg_vis::store_bf16(mg_vis::gelu_erf(__fadd_rn(mg_vis::load_bf16(Y, i), mg_vis::load_bf16(B, d))));
}

// In-place y[r, d] = gelu_erf(y[r, d]).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_gelu(uint16_t* Y, uint32_t rows, uint32_t D) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= rows) return;
    const int64_t i = static_cast<int64_t>(r) * D + d;
    Y[i] = mg_vis::store_bf16(mg_vis::gelu_erf(mg_vis::load_bf16(Y, i)));
}

// Residual update: res[r, d] = res[r, d] + upd[r, d] + b[d].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_bias_res_add(uint16_t* res, const uint16_t* upd,
                       const uint16_t* __restrict__ B, uint32_t rows, uint32_t D) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= rows) return;
    const int64_t i = static_cast<int64_t>(r) * D + d;
    const float sum = __fadd_rn(__fadd_rn(mg_vis::load_bf16(res, i), mg_vis::load_bf16(upd, i)), mg_vis::load_bf16(B, d));
    res[i] = mg_vis::store_bf16(sum);
}

// Row permutation: dst[r, d] = src[perm[r], d] (D multiple of 4).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_permute(const uint16_t* src, uint16_t* __restrict__ dst,
                  const uint32_t* perm, uint32_t rows, uint32_t D) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const uint32_t d4 = D >> 2;
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= d4 || r >= rows) return;
    const uint32_t sr = perm[r];
    const uint2* s2 = reinterpret_cast<const uint2*>(src + static_cast<int64_t>(sr) * D);
    uint2* o2 = reinterpret_cast<uint2*>(dst + static_cast<int64_t>(r) * D);
    o2[x] = s2[x];
}

// In-place NeoX half-split 2D RoPE on Q and K ([rows, n_heads, head_dim]).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_rope2d(uint16_t* Q, uint16_t* K,
                 const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
                 uint32_t rows, uint32_t n_heads, uint32_t head_dim, uint32_t half_dim) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t total = n_heads * half_dim;
    if (x >= total || r >= rows) return;
    const uint32_t h = x / half_dim;
    const uint32_t d = x % half_dim;
    const int64_t row_base = static_cast<int64_t>(r) * (n_heads * head_dim) + static_cast<int64_t>(h) * head_dim;
    const int64_t cs_idx = static_cast<int64_t>(r) * half_dim + d;
    const float c = cos_tbl[cs_idx];
    const float s = sin_tbl[cs_idx];

    const float q0 = mg_vis::load_bf16(Q, row_base + d);
    const float q1 = mg_vis::load_bf16(Q, row_base + d + half_dim);
    Q[row_base + d] = mg_vis::store_bf16(__fsub_rn(__fmul_rn(q0, c), __fmul_rn(q1, s)));
    Q[row_base + d + half_dim] = mg_vis::store_bf16(__fadd_rn(__fmul_rn(q1, c), __fmul_rn(q0, s)));

    const float k0 = mg_vis::load_bf16(K, row_base + d);
    const float k1 = mg_vis::load_bf16(K, row_base + d + half_dim);
    K[row_base + d] = mg_vis::store_bf16(__fsub_rn(__fmul_rn(k0, c), __fmul_rn(k1, s)));
    K[row_base + d + half_dim] = mg_vis::store_bf16(__fadd_rn(__fmul_rn(k1, c), __fmul_rn(k0, s)));
}

// Bidirectional tiled FlashAttention for ViT (head_dim = 96, 16 heads, 4 warps/block).
extern "C" __global__ void __launch_bounds__(128)
tf_mg_vis_attn(const uint16_t* Q, const uint16_t* K,
               const uint16_t* V, uint16_t* __restrict__ O,
               const uint2* seg_bounds, uint32_t rows, uint32_t n_heads,
               uint32_t head_dim, uint32_t full_attn, float sm_scale) {
    (void)head_dim;
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const uint32_t h = blockIdx.x;
    const uint32_t row0 = blockIdx.y * 4u;
    if (h >= n_heads || row0 >= rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = row0 + warp;
    const bool valid = (r < rows);
    const uint32_t H = n_heads * 96u;
    const uint32_t h_off = h * 96u;

    uint32_t my_start = 0u;
    uint32_t my_end = rows;
    if (full_attn == 0u && valid) {
        const uint2 sb = seg_bounds[r];
        my_start = sb.x;
        my_end = sb.y;
    }

    uint32_t k_start = 0u;
    uint32_t k_end = rows;
    if (full_attn == 0u) {
        k_start = rows;
        k_end = 0u;
        for (uint32_t q = 0u; q < 4u; ++q) {
            if (row0 + q < rows) {
                const uint2 sb = seg_bounds[row0 + q];
                k_start = min(k_start, sb.x);
                k_end = max(k_end, sb.y);
            }
        }
    }

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (valid) {
        const int64_t qbase = static_cast<int64_t>(r) * H + h_off;
        q0 = __fmul_rn(mg_vis::load_bf16(Q, qbase + lane), sm_scale);
        q1 = __fmul_rn(mg_vis::load_bf16(Q, qbase + lane + 32u), sm_scale);
        q2 = __fmul_rn(mg_vis::load_bf16(Q, qbase + lane + 64u), sm_scale);
    }

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    __shared__ uint16_t tk[16][96];
    __shared__ uint16_t tv[16][96];

    for (uint32_t kb = k_start; kb < k_end; kb += 16u) {
        const uint32_t tile_len = min(16u, k_end - kb);
        const uint32_t total_elems = tile_len * 96u;
        for (uint32_t idx = tid; idx < total_elems; idx += 128u) {
            const uint32_t kk = idx / 96u;
            const uint32_t dd = idx % 96u;
            const int64_t off = static_cast<int64_t>(kb + kk) * H + h_off + dd;
            tk[kk][dd] = K[off];
            tv[kk][dd] = V[off];
        }
        __syncthreads();

        if (valid) {
            for (uint32_t kk = 0u; kk < tile_len; ++kk) {
                const uint32_t k_idx = kb + kk;
                if (k_idx < my_start || k_idx >= my_end) continue;
                float partial = __fmul_rn(q0, mg_vis::load_bf16(&tk[kk][0], lane));
                partial = __fadd_rn(partial, __fmul_rn(q1, mg_vis::load_bf16(&tk[kk][0], lane + 32u)));
                partial = __fadd_rn(partial, __fmul_rn(q2, mg_vis::load_bf16(&tk[kk][0], lane + 64u)));
                const float score = mg_vis::warp_sum(partial);
                const float m_new = (isnan(m) || isnan(score)) ? NAN : (score > m ? score : m);
                const float alpha = (m == -INFINITY) ? 0.0f : expf(__fsub_rn(m, m_new));
                const float p = expf(__fsub_rn(score, m_new));
                l = __fadd_rn(__fmul_rn(l, alpha), p);
                a0 = __fadd_rn(__fmul_rn(a0, alpha), __fmul_rn(p, mg_vis::load_bf16(&tv[kk][0], lane)));
                a1 = __fadd_rn(__fmul_rn(a1, alpha), __fmul_rn(p, mg_vis::load_bf16(&tv[kk][0], lane + 32u)));
                a2 = __fadd_rn(__fmul_rn(a2, alpha), __fmul_rn(p, mg_vis::load_bf16(&tv[kk][0], lane + 64u)));
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (valid) {
        const float inv_l = isnan(l) ? NAN : ((l > 0.0f) ? __fdiv_rn(1.0f, l) : 0.0f);
        const int64_t obase = static_cast<int64_t>(r) * H + h_off;
        O[obase + lane] = mg_vis::store_bf16(__fmul_rn(a0, inv_l));
        O[obase + lane + 32u] = mg_vis::store_bf16(__fmul_rn(a1, inv_l));
        O[obase + lane + 64u] = mg_vis::store_bf16(__fmul_rn(a2, inv_l));
    }
}

// Video spatial 2x2 average pooling in FP32: [gh * gw, D] -> [(gh/2) * (gw/2), D].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_video_pool(const uint16_t* src, uint16_t* __restrict__ dst,
                     uint32_t gh, uint32_t gw, uint32_t D) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const uint32_t oh = gh >> 1;
    const uint32_t ow = gw >> 1;
    const uint32_t n_out = oh * ow;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || y >= n_out) return;
    const uint32_t ry = y / ow;
    const uint32_t rx = y % ow;
    const int64_t r00 = static_cast<int64_t>((ry * 2u) * gw + (rx * 2u)) * D + d;
    const int64_t r01 = static_cast<int64_t>((ry * 2u) * gw + (rx * 2u + 1u)) * D + d;
    const int64_t r10 = static_cast<int64_t>((ry * 2u + 1u) * gw + (rx * 2u)) * D + d;
    const int64_t r11 = static_cast<int64_t>((ry * 2u + 1u) * gw + (rx * 2u + 1u)) * D + d;
    float s = __fadd_rn(mg_vis::load_bf16(src, r00), mg_vis::load_bf16(src, r01));
    s = __fadd_rn(s, mg_vis::load_bf16(src, r10));
    s = __fadd_rn(s, mg_vis::load_bf16(src, r11));
    dst[static_cast<int64_t>(y) * D + d] = mg_vis::store_bf16(__fmul_rn(0.25f, s));
}

// 2x2 channel-major pixel shuffle: [gh * gw, D] -> [(gh/2) * (gw/2), D * 4].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_pixel_shuffle(const uint16_t* src, uint16_t* __restrict__ dst,
                        uint32_t gh, uint32_t gw, uint32_t D) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const uint32_t oh = gh >> 1;
    const uint32_t ow = gw >> 1;
    const uint32_t n_out = oh * ow;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= D || y >= n_out) return;
    const uint32_t ty = y / ow;
    const uint32_t tx = y % ow;
    const uint16_t v0 = src[static_cast<int64_t>((ty * 2u) * gw + (tx * 2u)) * D + c];
    const uint16_t v1 = src[static_cast<int64_t>((ty * 2u) * gw + (tx * 2u + 1u)) * D + c];
    const uint16_t v2 = src[static_cast<int64_t>((ty * 2u + 1u) * gw + (tx * 2u)) * D + c];
    const uint16_t v3 = src[static_cast<int64_t>((ty * 2u + 1u) * gw + (tx * 2u + 1u)) * D + c];
    uint16_t* op = dst + static_cast<int64_t>(y) * (D * 4u) + static_cast<int64_t>(c) * 4u;
    op[0] = v0;
    op[1] = v1;
    op[2] = v2;
    op[3] = v3;
}

// Overwrites `count` FP32 residual rows `dst[dst_row + r, :]` with BF16 vision embeddings `src[src_row + r, :]`.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_embed_override_f32(const uint16_t* src, float* dst,
                         uint32_t count, uint32_t D, uint32_t src_row, uint32_t dst_row) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= count) return;
    const int64_t si = static_cast<int64_t>(src_row + r) * D + d;
    const int64_t di = static_cast<int64_t>(dst_row + r) * D + d;
    dst[di] = mg_vis::load_bf16(src, si);
}
