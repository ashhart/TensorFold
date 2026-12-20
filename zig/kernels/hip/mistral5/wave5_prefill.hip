// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 5 prefill HIP kernels.
#include "exl3_common.hpp"
namespace {
typedef __bf16 w5_bf8 __attribute__((ext_vector_type(8)));
typedef __bf16 w5_bf2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ w5_bf8 w5_ld_bf8(const uint16_t* p) {
    return __builtin_bit_cast(w5_bf8, *reinterpret_cast<const uint4*>(p));
}
__device__ __forceinline__ f32x8 w5_wmma_bf16(const uint16_t* A, int astride, const uint16_t* BT, int bstride,
                                               int arow0, int brow0, int K, int lane) {
    const int koff = 8 * (lane >> 4);
    const int ma = arow0 + (lane & 15), nb = brow0 + (lane & 15);
    f32x8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int k = 0; k < K; k += 16) {
        const w5_bf8 av = w5_ld_bf8(A + ma * astride + k + koff);
        const w5_bf8 bv = w5_ld_bf8(BT + nb * bstride + k + koff);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, acc);
    }
    return acc;
}
__device__ __forceinline__ float w5_bf16_dot2_add(uint32_t w, uint32_t x, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w5_bf2, w), __builtin_bit_cast(w5_bf2, x), acc, false);
}
__device__ __forceinline__ uint32_t sort_key_w5(uint32_t u) {
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
}  // namespace
extern "C" {
__global__ void __launch_bounds__(128) tf_ml5_dsa_indexer_scores_wmma(
    const uint16_t* __restrict__ q_idx, const float* __restrict__ weights, const uint8_t* __restrict__ k_idx_cache,
    const float* __restrict__ k_idx_scale, float* __restrict__ scores_buf, int32_t start_pos, int32_t rows,
    int32_t score_stride, int32_t n_heads, int32_t idx_dim) {
    const int r0 = (int)blockIdx.y * 16, p0 = (int)blockIdx.x * 64;
    if (r0 >= rows) return;
    if (p0 > start_pos + min(r0 + 15, rows - 1)) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint16_t sh_k[64 * 128];
    __shared__ __align__(16) uint16_t sh_q[16 * 128];
    __shared__ uint16_t sh_lut[256];
    __shared__ float sh_ks[64], sh_wt[16];
    sh_lut[tid] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)tid));
    sh_lut[tid + 128] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)(tid + 128)));
    const int max_key = start_pos + rows;
    if (tid < 64) { const int key = p0 + tid; sh_ks[tid] = (key < max_key) ? k_idx_scale[key] : 0.0f; }
    for (int idx = tid; idx < 64 * 128; idx += 128) {
        const int kp = idx >> 7, d = idx & 127, key = p0 + kp;
        sh_k[idx] = (key < max_key) ? sh_lut[k_idx_cache[(int64_t)key * idx_dim + d]] : (uint16_t)0;
    }
    __syncthreads();
    const float scale = rsqrtf((float)idx_dim) / (float)n_heads;
    f32x8 total = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int koff = 8 * (lane >> 4), key_local = wave * 16 + (lane & 15), key_global = p0 + key_local;
    for (int h = 0; h < n_heads; ++h) {
        for (int idx = tid; idx < 16 * 128; idx += 128) {
            const int rr = idx >> 7, d = idx & 127, r = r0 + rr;
            sh_q[idx] = (r < rows) ? q_idx[((int64_t)r * n_heads + h) * idx_dim + d] : (uint16_t)0;
        }
        if (tid < 16) {
            const int r = r0 + tid;
            sh_wt[tid] = (r < rows) ? weights[(int64_t)r * n_heads + h] : 0.0f;
        }
        __syncthreads();
        const f32x8 dot = w5_wmma_bf16(sh_q, 128, sh_k, 128, 0, wave * 16, 128, lane);
        const float ks = sh_ks[key_local];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int rr = koff + e, r = r0 + rr;
            if (r < rows && key_global <= start_pos + r) {
                const float relu = fmaxf(0.0f, dot[e] * ks);
                total[e] += sh_wt[rr] * scale * relu;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int rr = koff + e, r = r0 + rr;
        if (r < rows && key_global <= start_pos + r)
            scores_buf[(int64_t)r * score_stride + key_global] = isnan(total[e]) ? -1e30f : total[e];
    }
}
__global__ void __launch_bounds__(256) tf_ml5_dsa_indexer_topk_from_scores(
    const float* __restrict__ scores_buf, int32_t* __restrict__ topk_out, int32_t start_pos, int32_t rows,
    int32_t score_stride, int32_t topk) {
    const int32_t r = (int32_t)blockIdx.x;
    if (r >= rows) return;
    const int32_t tid = threadIdx.x, seq_len = start_pos + r + 1;
    int32_t* out_idx = topk_out + (int64_t)r * topk;
    if (seq_len <= topk) {
        for (int32_t i = tid; i < topk; i += blockDim.x) out_idx[i] = (i < seq_len) ? i : -1;
        return;
    }
    const int64_t stride = (score_stride > 0) ? (int64_t)score_stride : (int64_t)seq_len;
    const float* scores = scores_buf + (int64_t)r * stride;
    __shared__ uint32_t hist[1024];
    __shared__ uint32_t s_c1, s_gt1, s_cutoff20, s_out_cnt;
    for (int32_t b = tid; b < 1024; b += blockDim.x) hist[b] = 0;
    __syncthreads();
    for (int32_t p = tid; p < seq_len; p += blockDim.x) {
        const uint32_t key = sort_key_w5(__float_as_uint(scores[p]));
        atomicAdd(&hist[key >> 22], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = 0, c1 = 0, gt1 = 0;
        for (int32_t b = 1023; b >= 0; --b) {
            if (cum + hist[b] >= (uint32_t)topk) { c1 = (uint32_t)b; gt1 = cum; break; }
            cum += hist[b];
        }
        s_c1 = c1; s_gt1 = gt1;
    }
    __syncthreads();
    for (int32_t b = tid; b < 1024; b += blockDim.x) hist[b] = 0;
    __syncthreads();
    const uint32_t c1 = s_c1;
    for (int32_t p = tid; p < seq_len; p += blockDim.x) {
        const uint32_t key = sort_key_w5(__float_as_uint(scores[p]));
        if ((key >> 22) == c1) atomicAdd(&hist[(key >> 12) & 1023u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = s_gt1, c2 = 0;
        for (int32_t b = 1023; b >= 0; --b) {
            if (cum + hist[b] >= (uint32_t)topk) { c2 = (uint32_t)b; break; }
            cum += hist[b];
        }
        s_cutoff20 = (c1 << 10) | c2; s_out_cnt = 0;
    }
    __syncthreads();
    const uint32_t cutoff20 = s_cutoff20;
    for (int32_t p = tid; p < seq_len; p += blockDim.x) {
        const uint32_t key = sort_key_w5(__float_as_uint(scores[p]));
        if ((key >> 12) > cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < (uint32_t)topk) out_idx[idx] = p;
        }
    }
    __syncthreads();
    for (int32_t p = tid; p < seq_len; p += blockDim.x) {
        if (s_out_cnt >= (uint32_t)topk) break;
        const uint32_t key = sort_key_w5(__float_as_uint(scores[p]));
        if ((key >> 12) == cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < (uint32_t)topk) out_idx[idx] = p;
        }
    }
}
__global__ void __launch_bounds__(128) tf_ml5_gdp_prefill_wy_wmma(
    float* __restrict__ s_mat, const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const float* __restrict__ g, const uint16_t* __restrict__ beta_logit,
    uint16_t* __restrict__ out, int32_t rows, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t n_h) {
    const int hd = (int)blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    if (hd >= n_heads) return;
    __shared__ __align__(16) uint8_t smem[46080];
    if (qk_dim != 128 || v_dim != 64 || n_h != 3) {
        if (qk_dim > 128 || v_dim > 64 || n_h > 3 || qk_dim <= 0 || v_dim <= 0 || n_h <= 0) return;
        float* S_f = reinterpret_cast<float*>(smem);
        float* q_s = reinterpret_cast<float*>(smem + 32768);
        float* k_s = reinterpret_cast<float*>(smem + 33280);
        const int64_t head_elems = (int64_t)qk_dim * v_dim;
        float* Sg = s_mat + (int64_t)hd * head_elems;
        for (int i = tid; i < qk_dim * v_dim; i += 128) S_f[i] = Sg[i];
        for (int r = 0; r < rows; ++r) {
            __syncthreads();
            if (tid == 0) {
                const uint16_t* qr = q + ((int64_t)r * n_heads + hd) * qk_dim;
                float sq = 1e-6f;
                for (int d = 0; d < qk_dim; ++d) { const float x = bf16_to_f32(qr[d]); sq += x * x; }
                const float iq = rsqrtf(sq) * kHadScale;
                for (int d = 0; d < qk_dim; ++d) q_s[d] = bf16_to_f32(qr[d]) * iq;
                for (int u = 0; u < n_h; ++u) {
                    const uint16_t* kr = k + ((((int64_t)r * n_heads + hd) * n_h + u) * qk_dim);
                    float sk = 1e-6f;
                    for (int d = 0; d < qk_dim; ++d) { const float x = bf16_to_f32(kr[d]); sk += x * x; }
                    const float ik = rsqrtf(sk);
                    for (int d = 0; d < qk_dim; ++d) k_s[u * 128 + d] = bf16_to_f32(kr[d]) * ik;
                }
            }
            __syncthreads();
            if (tid < v_dim) {
                const int dv = tid;
                const float decay = expf(g[(int64_t)r * n_heads + hd]);
                for (int dk = 0; dk < qk_dim; ++dk) S_f[dk * v_dim + dv] *= decay;
                for (int u = 0; u < n_h; ++u) {
                    float pred = 0.0f;
                    for (int dk = 0; dk < qk_dim; ++dk) pred = fmaf(S_f[dk * v_dim + dv], k_s[u * 128 + dk], pred);
                    const float vu = bf16_to_f32(v[(((int64_t)r * n_heads + hd) * n_h + u) * v_dim + dv]);
                    const float bu = sigmoid_f32(bf16_to_f32(beta_logit[((int64_t)r * n_heads + hd) * n_h + u]));
                    const float delta = bu * (vu - pred);
                    for (int dk = 0; dk < qk_dim; ++dk)
                        S_f[dk * v_dim + dv] = fmaf(delta, k_s[u * 128 + dk], S_f[dk * v_dim + dv]);
                }
                float acc = 0.0f;
                for (int dk = 0; dk < qk_dim; ++dk) acc = fmaf(S_f[dk * v_dim + dv], q_s[dk], acc);
                out[((int64_t)r * n_heads + hd) * v_dim + dv] = f32_to_bf16_rn(acc);
            }
            __syncthreads();
        }
        for (int i = tid; i < qk_dim * v_dim; i += 128) Sg[i] = S_f[i];
        return;
    }
    uint16_t* Q = reinterpret_cast<uint16_t*>(smem);
    uint16_t* Kb = reinterpret_cast<uint16_t*>(smem + 4096);
    uint8_t* U = smem + 16384;
    uint16_t* S_T = reinterpret_cast<uint16_t*>(U);
    float* Rf = reinterpret_cast<float*>(smem + 33792);
    float* A = reinterpret_cast<float*>(U);
    uint16_t* DeltaT = reinterpret_cast<uint16_t*>(U + 9216);
    uint16_t* Mbf = reinterpret_cast<uint16_t*>(U);
    uint16_t* KendT = reinterpret_cast<uint16_t*>(smem + 33792);
    __shared__ float s_beta[48], s_G[16], s_eG[16];
    const int64_t head_elems = (int64_t)128 * 64;
    float* Sg = s_mat + (int64_t)hd * head_elems;
    const int koff = 8 * (lane >> 4);
    for (int32_t t0 = 0; t0 < rows; t0 += 16) {
        const int bt = min(16, rows - t0), L = bt * 3;
        if (tid == 0) {
            float run = 0.0f;
            for (int t = 0; t < 16; ++t) {
                if (t < bt) run += g[(int64_t)(t0 + t) * n_heads + hd];
                s_G[t] = run;
            }
            for (int t = 0; t < 16; ++t) s_eG[t] = expf(s_G[t]);
        }
        {
            const int rr = tid >> 3, sub = tid & 7, d0 = sub * 16;
            const uint16_t* qrow = (rr < bt) ? (q + (((int64_t)(t0 + rr) * n_heads + hd) * 128) + d0) : nullptr;
            float sum = 0.0f;
            if (qrow) {
#pragma unroll 1
                for (int j = 0; j < 16; ++j) { const float x = bf16_to_f32(qrow[j]); sum += x * x; }
            }
            for (int off = 1; off <= 4; off <<= 1) sum += __shfl_xor(sum, off);
            const float inv = qrow ? rsqrtf(sum + 1e-6f) * kHadScale : 0.0f;
            if (qrow) {
#pragma unroll 1
                for (int j = 0; j < 16; ++j) Q[rr * 128 + d0 + j] = f32_to_bf16_rn(bf16_to_f32(qrow[j]) * inv);
            } else {
#pragma unroll 1
                for (int j = 0; j < 16; ++j) Q[rr * 128 + d0 + j] = 0;
            }
        }
#pragma unroll 1
        for (int it = 0; it < 3; ++it) {
            const int i = (tid >> 3) + it * 16, sub = tid & 7, d0 = sub * 16;
            const bool valid = (i < L);
            const int t = i / 3, u = i - t * 3;
            const uint16_t* krow = valid ? (k + ((((int64_t)(t0 + t) * n_heads + hd) * 3 + u) * 128) + d0) : nullptr;
            float sum = 0.0f;
            if (krow) {
#pragma unroll 1
                for (int j = 0; j < 16; ++j) { const float x = bf16_to_f32(krow[j]); sum += x * x; }
            }
            for (int off = 1; off <= 4; off <<= 1) sum += __shfl_xor(sum, off);
            const float inv = valid ? rsqrtf(sum + 1e-6f) : 0.0f;
            if (valid) {
#pragma unroll 1
                for (int j = 0; j < 16; ++j) Kb[i * 128 + d0 + j] = f32_to_bf16_rn(bf16_to_f32(krow[j]) * inv);
            } else {
#pragma unroll 1
                for (int j = 0; j < 16; ++j) Kb[i * 128 + d0 + j] = 0;
            }
            if (sub == 0) {
                if (valid) s_beta[i] = sigmoid_f32(bf16_to_f32(beta_logit[(((int64_t)(t0 + t) * n_heads + hd) * 3 + u)]));
                else s_beta[i] = 0.0f;
            }
        }
#pragma unroll 1
        for (int idx = tid; idx < 8192; idx += 128) {
            const int dk = idx >> 6, dv = idx & 63;
            S_T[dv * 136 + dk] = f32_to_bf16_rn(Sg[(int64_t)dk * 64 + dv]);
        }
        __syncthreads();
        f32x8 o_inter = w5_wmma_bf16(Q, 128, S_T, 136, 0, wave * 16, 128, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) { const int t = koff + e; o_inter[e] *= (t < bt) ? s_eG[t] : 0.0f; }
        {
            const int dv_col = wave * 16 + (lane & 15);
#pragma unroll 1
            for (int mi = 0; mi < 3; ++mi) {
                const f32x8 sk = w5_wmma_bf16(Kb, 128, S_T, 136, mi * 16, wave * 16, 128, lane);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int i = mi * 16 + koff + e;
                    float val = 0.0f;
                    if (i < L) {
                        const int t = i / 3, u = i - t * 3;
                        const uint16_t vv = v[(((int64_t)(t0 + t) * n_heads + hd) * 3 + u) * 64 + dv_col];
                        val = s_beta[i] * (bf16_to_f32(vv) - s_eG[t] * sk[e]);
                    }
                    Rf[i * 64 + dv_col] = val;
                }
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int ti = wave; ti < 9; ti += 4) {
            const int mi = ti / 3, mj = ti - mi * 3;
            const f32x8 kk = w5_wmma_bf16(Kb, 128, Kb, 128, mi * 16, mj * 16, 128, lane);
            const int j = mj * 16 + (lane & 15);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int i = mi * 16 + koff + e;
                A[i * 48 + j] = (i < L && j < L && j < i) ? s_beta[i] * expf(s_G[i / 3] - s_G[j / 3]) * kk[e] : 0.0f;
            }
        }
        __syncthreads();
        if (tid < 64) {
            const int dv = tid;
#pragma unroll 1
            for (int i = 0; i < 48; ++i) {
                float acc = 0.0f;
                if (i < L) {
                    acc = Rf[i * 64 + dv];
                    for (int j = 0; j < i; ++j) acc -= A[i * 48 + j] * Rf[j * 64 + dv];
                    Rf[i * 64 + dv] = acc;
                }
                DeltaT[dv * 48 + i] = f32_to_bf16_rn(acc);
            }
        }
        __syncthreads();
        if (wave < 3) {
            const int j = wave * 16 + (lane & 15);
            const f32x8 qk = w5_wmma_bf16(Q, 128, Kb, 128, 0, wave * 16, 128, lane);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = koff + e;
                const float mv = (t < bt && j < L && j / 3 <= t) ? expf(s_G[t] - s_G[j / 3]) * qk[e] : 0.0f;
                Mbf[t * 48 + j] = f32_to_bf16_rn(mv);
            }
        }
        __syncthreads();
        {
            const int dv = wave * 16 + (lane & 15);
            const f32x8 oi = w5_wmma_bf16(Mbf, 48, DeltaT, 48, 0, wave * 16, 48, lane);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = koff + e;
                if (t < bt) out[(((int64_t)(t0 + t) * n_heads + hd) * 64) + dv] = f32_to_bf16_rn(o_inter[e] + oi[e]);
            }
        }
        if (tid < 48) s_beta[tid] = (tid < L) ? expf(s_G[bt - 1] - s_G[tid / 3]) : 1.0f;
        __syncthreads();
#pragma unroll 1
        for (int j = 0; j < 48; ++j)
            KendT[tid * 48 + j] = (j < L) ? f32_to_bf16_rn(s_beta[j] * bf16_to_f32(Kb[j * 128 + tid])) : (uint16_t)0;
        __syncthreads();
        {
            const float decay_end = s_eG[bt - 1];
            const int dv = wave * 16 + (lane & 15);
#pragma unroll 1
            for (int mi = 0; mi < 8; ++mi) {
                const f32x8 ds = w5_wmma_bf16(KendT, 48, DeltaT, 48, mi * 16, wave * 16, 48, lane);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int dk = mi * 16 + koff + e;
                    const int64_t off = (int64_t)dk * 64 + dv;
                    Sg[off] = decay_end * Sg[off] + ds[e];
                }
            }
        }
        __syncthreads();
    }
}
__global__ void __launch_bounds__(256) tf_ml5_sparse_mqa_prefill_fp8_v2(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, int32_t start_pos, int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk,
    float scale) {
    const int r = (int)blockIdx.x, h0 = (int)blockIdx.y * 8;
    if (r >= rows || h0 >= n_heads) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, nh_blk = min(8, n_heads - h0);
    __shared__ uint16_t sh_lut[256];
    __shared__ __align__(16) uint16_t sh_q[8 * 256];
    __shared__ float sh_acc[8 * 256], sh_m[8], sh_l[8];
    sh_lut[tid] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)tid));
    const uint16_t* qbase = q + ((int64_t)r * n_heads + h0) * head_dim;
    for (int i = tid; i < nh_blk * head_dim; i += 256) sh_q[i] = qbase[i];
    const int32_t seq_len = start_pos + r + 1;
    const int32_t* tk_row = topk_indices ? (topk_indices + (int64_t)r * topk) : nullptr;
    const bool use_tk = (seq_len > topk && tk_row != nullptr);
    const int32_t limit = use_tk ? topk : seq_len;
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        const int hbase = pass * 4, hcount = min(4, nh_blk - hbase);
        if (hcount <= 0) continue;
        float m[4], l[4], acc[4][8];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            m[h] = -1e30f; l[h] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;
        }
        for (int p = wid; p < limit; p += 8) {
            const int32_t kp = use_tk ? tk_row[p] : p;
            if (kp < 0 || kp >= seq_len) continue;
            const uint2 kr = *reinterpret_cast<const uint2*>(k_cache + (int64_t)kp * head_dim + lane * 8);
            const uint32_t w0 = kr.x, w1 = kr.y;
            uint32_t kw[4];
            kw[0] = sh_lut[w0 & 0xffu] | ((uint32_t)sh_lut[(w0 >> 8) & 0xffu] << 16);
            kw[1] = sh_lut[(w0 >> 16) & 0xffu] | ((uint32_t)sh_lut[w0 >> 24] << 16);
            kw[2] = sh_lut[w1 & 0xffu] | ((uint32_t)sh_lut[(w1 >> 8) & 0xffu] << 16);
            kw[3] = sh_lut[(w1 >> 16) & 0xffu] | ((uint32_t)sh_lut[w1 >> 24] << 16);
            const float ks = k_scale[kp];
            const uint2 vr = *reinterpret_cast<const uint2*>(v_cache + (int64_t)kp * head_dim + lane * 8);
            const float vs = v_scale[kp];
            float vf[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t word = (j < 4) ? vr.x : vr.y;
                vf[j] = bf16_to_f32(sh_lut[(word >> (8 * (j & 3))) & 0xffu]) * vs;
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) if (h < hcount) {
                const uint4 qp = *reinterpret_cast<const uint4*>(sh_q + (hbase + h) * head_dim + lane * 8);
                float dot = 0.0f;
                dot = w5_bf16_dot2_add(qp.x, kw[0], dot); dot = w5_bf16_dot2_add(qp.y, kw[1], dot);
                dot = w5_bf16_dot2_add(qp.z, kw[2], dot); dot = w5_bf16_dot2_add(qp.w, kw[3], dot);
                dot = wave_reduce_sum(dot);
                const float score = dot * ks * scale;
                const float mn = fmaxf(m[h], score), alpha = expf(m[h] - mn), pw = expf(score - mn);
                l[h] = l[h] * alpha + pw; m[h] = mn;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[h][j] = acc[h][j] * alpha + pw * vf[j];
            }
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h < hcount) {
#pragma unroll
                for (int j = 0; j < 8; ++j) sh_acc[wid * 256 + lane * 8 + j] = acc[h][j];
                if (lane == 0) { sh_m[wid] = m[h]; sh_l[wid] = l[h]; }
            }
            __syncthreads();
            if (h < hcount && tid < head_dim) {
                float mx = sh_m[0];
                for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sh_m[w]);
                float lsum = 0.0f, asum = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    const float sc = expf(sh_m[w] - mx);
                    lsum += sh_l[w] * sc; asum += sh_acc[w * 256 + tid] * sc;
                }
                out[((int64_t)r * n_heads + h0 + hbase + h) * head_dim + tid] =
                    f32_to_bf16_rn(lsum > 0.0f ? asum / lsum : 0.0f);
            }
            __syncthreads();
        }
    }
}
}  // extern "C"
