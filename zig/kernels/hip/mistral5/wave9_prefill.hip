// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 9 prefill roofline HIP kernels.
#include "exl3_mul24_common.hpp"
namespace {
using ml5_mul24::kMul24Bias;
using ml5_mul24::kMul24Scale;
typedef __bf16 w9_bf8 __attribute__((ext_vector_type(8)));
typedef uint32_t w9_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 w9_nt_u4(const void* p) {
    const w9_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w9_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ w9_bf8 w9_ld_bf8(const uint16_t* p) {
    return __builtin_bit_cast(w9_bf8, *reinterpret_cast<const uint4*>(p));
}
__device__ __forceinline__ uint4 w9_deq8(uint2 kr, const uint16_t* lut) {
    return make_uint4((uint32_t)lut[kr.x & 0xffu] | ((uint32_t)lut[(kr.x >> 8) & 0xffu] << 16),
                      (uint32_t)lut[(kr.x >> 16) & 0xffu] | ((uint32_t)lut[kr.x >> 24] << 16),
                      (uint32_t)lut[kr.y & 0xffu] | ((uint32_t)lut[(kr.y >> 8) & 0xffu] << 16),
                      (uint32_t)lut[(kr.y >> 16) & 0xffu] | ((uint32_t)lut[kr.y >> 24] << 16));
}
__device__ __forceinline__ f32x8 w9_z() { return f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; }
__device__ __forceinline__ f32x8 w9_wmma(const uint16_t* A, int astride, const uint16_t* BT, int bstride, int arow0,
                                         int brow0, int K, int lane, f32x8 acc) {
    const int koff = 8 * (lane >> 4), ma = arow0 + (lane & 15), nb = brow0 + (lane & 15);
#pragma unroll 1
    for (int k = 0; k < K; k += 16)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(w9_ld_bf8(A + ma * astride + k + koff),
                                                                w9_ld_bf8(BT + nb * bstride + k + koff), acc);
    return acc;
}
__device__ __forceinline__ float w9_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}
__device__ __forceinline__ void w9_gdp_norm128_w32(const uint16_t* __restrict__ src, float* dst, float extra_scale, int lane) {
    const uint2 raw = *reinterpret_cast<const uint2*>(src + lane * 4);
    const float x0 = bf16_to_f32(raw.x & 0xffffu), x1 = bf16_to_f32(raw.x >> 16), x2 = bf16_to_f32(raw.y & 0xffffu), x3 = bf16_to_f32(raw.y >> 16);
    const float inv = rsqrtf(wave_reduce_sum(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)))) + 1e-6f) * extra_scale;
    *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
    lds_fence();
}
}  // namespace
extern "C" {
__global__ void __launch_bounds__(256, 2) tf_ml5_w9_dsa_indexer_scores_wmma_bf16out(
    const uint16_t* __restrict__ q_idx, const float* __restrict__ weights, const uint8_t* __restrict__ k_idx_cache,
    const float* __restrict__ k_idx_scale, uint16_t* __restrict__ scores_bf16, int32_t start_pos, int32_t rows,
    int32_t score_stride, int32_t n_heads, int32_t idx_dim) {
    const int p0 = blockIdx.x * 64, r0 = blockIdx.y * 64, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, koff = 8 * (lane >> 4);
    if (r0 >= rows || p0 > start_pos + min(r0 + 63, rows - 1)) return;
    const int rg = wave >> 1, kg = wave & 1, max_k = start_pos + rows;
    __shared__ uint16_t sh_lut[256];
    __shared__ __align__(16) uint16_t sh_k[64 * 128], sh_q[64 * 128];
    __shared__ float sh_ks[64], sh_wt[64];
    const float scale = rsqrtf((float)idx_dim) / (float)n_heads;
    sh_lut[tid] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)tid));
    sh_lut[tid + 128] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)(tid + 128)));
    if (tid < 64) { const int key = p0 + tid; sh_ks[tid] = (key < max_k) ? k_idx_scale[key] : 0.0f; }
    __syncthreads();
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256, kl = idx >> 4, c8 = idx & 15, key = p0 + kl;
        const uint4 kv = (key < max_k) ? w9_deq8(*reinterpret_cast<const uint2*>(k_idx_cache + (int64_t)key * idx_dim + c8 * 8), sh_lut) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sh_k + kl * 128 + c8 * 8) = kv;
    }
    const int kcol0 = kg * 32 + (lane & 15), kcol1 = kcol0 + 16;
    const float ksc0 = sh_ks[kcol0], ksc1 = sh_ks[kcol1];
    f32x8 tot0 = w9_z(), tot1 = w9_z();
    for (int h = 0; h < n_heads; ++h) {
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256, rl = idx >> 4, c8 = idx & 15, r = r0 + rl;
            const uint4 qv = (r < rows) ? *reinterpret_cast<const uint4*>(q_idx + ((int64_t)r * n_heads + h) * idx_dim + c8 * 8) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sh_q + rl * 128 + c8 * 8) = qv;
        }
        if (tid < 64) { const int r = r0 + tid; sh_wt[tid] = (r < rows) ? weights[(int64_t)r * n_heads + h] : 0.0f; }
        __syncthreads();
        const f32x8 d0 = w9_wmma(sh_q, 128, sh_k, 128, rg * 16, kg * 32, 128, lane, w9_z());
        const f32x8 d1 = w9_wmma(sh_q, 128, sh_k, 128, rg * 16, kg * 32 + 16, 128, lane, w9_z());
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float wsc = sh_wt[rg * 16 + koff + e] * scale;
            tot0[e] = fmaf(wsc, fmaxf(0.0f, d0[e] * ksc0), tot0[e]);
            tot1[e] = fmaf(wsc, fmaxf(0.0f, d1[e] * ksc1), tot1[e]);
        }
        __syncthreads();
    }
    const int k0 = p0 + kcol0, k1 = p0 + kcol1;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = r0 + rg * 16 + koff + e;
        if (r >= rows) continue;
        if (k0 <= start_pos + r) scores_bf16[(int64_t)r * score_stride + k0] = f32_to_bf16_rn(isnan(tot0[e]) ? -1e30f : tot0[e]);
        if (k1 <= start_pos + r) scores_bf16[(int64_t)r * score_stride + k1] = f32_to_bf16_rn(isnan(tot1[e]) ? -1e30f : tot1[e]);
    }
}
__global__ void __launch_bounds__(256) tf_ml5_w9_dsa_indexer_topk_bf16(
    const uint16_t* __restrict__ scores_bf16, int32_t* __restrict__ topk_out, int32_t start_pos, int32_t rows,
    int32_t score_stride, int32_t topk) {
    const int r = blockIdx.x, tid = threadIdx.x, seq_len = start_pos + r + 1;
    if (r >= rows || topk <= 0) return;
    int32_t* out_idx = topk_out + (int64_t)r * topk;
    if (seq_len <= topk) { for (int i = tid; i < topk; i += 256) out_idx[i] = (i < seq_len) ? i : -1; return; }
    __shared__ __align__(16) union { uint32_t hist[4096]; int32_t eq[2048]; } sh;
    __shared__ uint32_t s_c12, s_gt, s_out_cnt, s_eq_cnt;
    for (int i = tid; i < 4096; i += 256) sh.hist[i] = 0u;
    __syncthreads();
    const uint16_t* row = scores_bf16 + (int64_t)r * score_stride;
    const bool aligned = (((uintptr_t)row & 15u) == 0u);
    auto key16 = [](uint16_t u) -> uint32_t { return (u & 0x8000u) ? (uint32_t)(uint16_t)(~u) : (uint32_t)(u ^ 0x8000u); };
    if (aligned) {
        for (int base = tid * 8; base < seq_len; base += 2048) {
            if (base + 7 < seq_len) {
                const uint4 v = *reinterpret_cast<const uint4*>(row + base); const uint32_t wv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    atomicAdd(&sh.hist[key16((uint16_t)(wv[j] & 0xffffu)) >> 4], 1u);
                    atomicAdd(&sh.hist[key16((uint16_t)(wv[j] >> 16)) >> 4], 1u);
                }
            } else for (int p = base; p < seq_len; ++p) atomicAdd(&sh.hist[key16(row[p]) >> 4], 1u);
        }
    } else for (int p = tid; p < seq_len; p += 256) atomicAdd(&sh.hist[key16(row[p]) >> 4], 1u);
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = 0, c12 = 0, gt = 0;
        for (int b = 4095; b >= 0; --b) {
            const uint32_t h = sh.hist[b];
            if (cum + h >= (uint32_t)topk) { c12 = (uint32_t)b; gt = cum; break; }
            cum += h;
        }
        s_c12 = c12; s_gt = gt; s_out_cnt = 0u; s_eq_cnt = 0u;
    }
    __syncthreads();
    const uint32_t c12 = s_c12;
    auto emit = [&](int32_t p, uint16_t sc) {
        const uint32_t b = key16(sc) >> 4;
        if (b > c12) { const uint32_t oi = atomicAdd(&s_out_cnt, 1u); if (oi < (uint32_t)topk) out_idx[oi] = p; }
        else if (b == c12) { const uint32_t ei = atomicAdd(&s_eq_cnt, 1u); if (ei < 2048u && ei < (uint32_t)topk) sh.eq[ei] = p; }
    };
    if (aligned) {
        for (int base = tid * 8; base < seq_len; base += 2048) {
            if (base + 7 < seq_len) {
                const uint4 v = *reinterpret_cast<const uint4*>(row + base); const uint32_t wv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    emit(base + 2 * j, (uint16_t)(wv[j] & 0xffffu)); emit(base + 2 * j + 1, (uint16_t)(wv[j] >> 16));
                }
            } else for (int p = base; p < seq_len; ++p) emit(p, row[p]);
        }
    } else for (int p = tid; p < seq_len; p += 256) emit(p, row[p]);
    __syncthreads();
    const int gt = (int)s_gt, need = topk - gt;
    for (int i = tid; i < need; i += 256) out_idx[gt + i] = sh.eq[i];
}
__global__ void __launch_bounds__(128, 2) tf_ml5_w9_sparse_mqa_prefill_fp8_wmma_8h(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, int32_t start_pos, int32_t rows, int32_t n_heads, int32_t topk, float scale) {
    const int r = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, koff = 8 * (lane >> 4);
    if (r >= rows) return;
    __shared__ uint16_t sh_lut[256];
    __shared__ __align__(16) uint16_t sh_q[16 * 256], sh_kv[32 * 256], sh_p[16 * 32];
    __shared__ float sh_scores[2][16][32], sh_m[16], sh_l[16], sh_alpha[16], sh_ks[32], sh_vs[32];
    __shared__ int32_t sh_kp[32];
    sh_lut[tid] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)tid)); sh_lut[tid + 128] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)(tid + 128)));
    const uint4* q4 = reinterpret_cast<const uint4*>(q + (int64_t)r * n_heads * 256);
    uint4* sq4 = reinterpret_cast<uint4*>(sh_q);
    for (int i = tid; i < 512; i += 128) sq4[i] = ((i >> 5) < n_heads) ? q4[i] : make_uint4(0u, 0u, 0u, 0u);
    if (tid < 64) reinterpret_cast<uint4*>(sh_p)[tid] = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 16) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; }
    const int32_t seq_len = start_pos + r + 1;
    const int32_t* tk_row = topk_indices ? (topk_indices + (int64_t)r * topk) : nullptr;
    const bool use_tk = (seq_len > topk && tk_row != nullptr);
    const int32_t limit = use_tk ? topk : seq_len;
    __syncthreads();
    f32x8 acc[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) acc[t] = w9_z();
    const int kt_blk = wave >> 1, d_half = wave & 1;
    for (int p0 = 0; p0 < limit; p0 += 32) {
        if (tid < 32) {
            int32_t kp = (p0 + tid < limit) ? (use_tk ? tk_row[p0 + tid] : (p0 + tid)) : -1;
            if (kp < 0 || kp >= seq_len) kp = -1;
            sh_kp[tid] = kp; sh_ks[tid] = (kp >= 0) ? (k_scale[kp] * scale) : 0.0f;
            sh_vs[tid] = (kp >= 0) ? v_scale[kp] : 0.0f;
        }
        __syncthreads();
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128, j = idx >> 5, d8 = (idx & 31) << 3, kp = sh_kp[j];
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            if (kp >= 0) kv = w9_deq8(*reinterpret_cast<const uint2*>(k_cache + (int64_t)kp * 256 + d8), sh_lut);
            *reinterpret_cast<uint4*>(sh_kv + j * 256 + d8) = kv;
        }
        __syncthreads();
        const f32x8 dot = w9_wmma(sh_q + d_half * 128, 256, sh_kv + kt_blk * 16 * 256 + d_half * 128, 256, 0, 0, 128, lane, w9_z());
        const int col = kt_blk * 16 + (lane & 15);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_scores[d_half][koff + e][col] = dot[e];
        __syncthreads();
        const int kp_l = sh_kp[lane];
        const float ks_l = sh_ks[lane], vs_l = sh_vs[lane];
        for (int hi = 0; hi < n_heads; hi += 4) {
            const int h = hi + wave;
            if (h >= n_heads) continue;
            const float s = (kp_l >= 0) ? (sh_scores[0][h][lane] + sh_scores[1][h][lane]) * ks_l : -1e30f;
            const float bmax = w9_wave_max(s), m_old = sh_m[h], m_new = fmaxf(m_old, bmax);
            const float alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f, pw = (kp_l >= 0) ? expf(s - m_new) : 0.0f;
            const float bsum = wave_reduce_sum(pw);
            if (lane == 0) { sh_m[h] = m_new; sh_l[h] = sh_l[h] * alpha + bsum; sh_alpha[h] = alpha; }
            sh_p[h * 32 + lane] = f32_to_bf16_rn(pw * vs_l);
        }
        __syncthreads();
        float al[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) al[e] = sh_alpha[koff + e];
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[t][e] *= al[e];
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128, j = idx >> 5, d8 = (idx & 31) << 3, kp = sh_kp[j];
            if (kp >= 0) {
                const uint2 vr = *reinterpret_cast<const uint2*>(v_cache + (int64_t)kp * 256 + d8);
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const uint32_t wd = (b < 4) ? vr.x : vr.y;
                    sh_kv[(d8 + b) * 32 + j] = sh_lut[(wd >> (8 * (b & 3))) & 0xffu];
                }
            } else {
#pragma unroll
                for (int b = 0; b < 8; ++b) sh_kv[(d8 + b) * 32 + j] = 0;
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[t] = w9_wmma(sh_p, 32, sh_kv, 32, 0, wave * 64 + t * 16, 32, lane, acc[t]);
        __syncthreads();
    }
    const int dv_l = lane & 15;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int dv = wave * 64 + t * 16 + dv_l;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int h = koff + e;
            if (h < n_heads) {
                const float l = sh_l[h]; out[((int64_t)r * n_heads + h) * 256 + dv] = f32_to_bf16_rn(l > 0.0f ? acc[t][e] / l : 0.0f);
            }
        }
    }
}
}  // extern "C"
template <int K2, int TW, bool W1>
__device__ __forceinline__ void w9_moe_body(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ trellis_ptrs, const __half* __restrict__ svh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ top_weights,
    uint16_t* __restrict__ out_w1, float* __restrict__ partial_f32, int32_t N_inter, int32_t K_latent,
    float clamp_scale, float inv_clamp_scale) {
    const int nb = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, na = *n_active;
    __shared__ int32_t sh_pairs[64];
    __shared__ __align__(16) union { struct { uint32_t tw[2][8][TW]; int8_t a[2][64 * 24]; } main; float epi[16 * 128]; } smem;
    const int nkt = (W1 ? K_latent : N_inter) >> 4, xk = W1 ? K_latent : N_inter, h = lane >> 4, mr = lane & 15;
    const long long stride_k = (long long)((W1 ? N_inter : K_latent) >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    for (int ai = (int)blockIdx.y; ai < na; ai += (int)gridDim.y) {
        const int e = active_experts[ai], cnt = expert_counts[e], off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(trellis_ptrs[e]);
        if (T == nullptr) {
            for (int m0 = 0; m0 < cnt; ++m0) {
                const int pair = sorted_pairs[off + m0];
                if (tid < 128) { if constexpr (W1) out_w1[(long long)pair * N_inter + nb * 128 + tid] = 0; else partial_f32[(long long)pair * K_latent + nb * 128 + tid] = 0.0f; }
            }
            continue;
        }
        const uint32_t* Tb = T + (long long)(nb * 8) * TW;
        for (int m0 = 0; m0 < cnt; m0 += 64) {
            const int rem = min(64, cnt - m0), nm = (rem + 15) >> 4;
            if (tid < 64) sh_pairs[tid] = (tid < rem) ? sorted_pairs[off + m0 + tid] : -1;
            __syncthreads();
            const int load_r = tid >> 1, load_kh = tid & 1, lpair = (load_r < 64) ? sh_pairs[load_r] : -1;
            const int8_t* xrow_ld = (lpair >= 0) ? (xq + (size_t)lpair * xk + 8 * load_kh) : nullptr;
            i32x8 acc[4];
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[m][i] = 0;
            if (nkt > 0) {
                if (lane < K2) { const uint32_t* tp = Tb + (long long)wave * TW; reinterpret_cast<uint4*>(smem.main.tw[0][wave])[lane] = w9_nt_u4(tp + lane * 4); }
                if (tid < 128) *reinterpret_cast<uint2*>(smem.main.a[0] + load_r * 24 + 8 * load_kh) = xrow_ld ? *reinterpret_cast<const uint2*>(xrow_ld) : make_uint2(0u, 0u);
                __syncthreads();
            }
            for (int kt = 0; kt < nkt; ++kt) {
                const int cur = kt & 1, nxt = cur ^ 1;
                if (kt + 1 < nkt) {
                    if (lane < K2) { const uint32_t* tp = Tb + (long long)(kt + 1) * stride_k + (long long)wave * TW; reinterpret_cast<uint4*>(smem.main.tw[nxt][wave])[lane] = w9_nt_u4(tp + lane * 4); }
                    if (tid < 128) *reinterpret_cast<uint2*>(smem.main.a[nxt] + load_r * 24 + 8 * load_kh) = xrow_ld ? *reinterpret_cast<const uint2*>(xrow_ld + (kt + 1) * 16) : make_uint2(0u, 0u);
                }
                const i32x2 b = ml5_mul24::mul24_tile_b_u8<K2>(smem.main.tw[cur][wave], win);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < nm) {
                        const uint2 raw = *reinterpret_cast<const uint2*>(smem.main.a[cur] + (m * 16 + mr) * 24 + 8 * h);
                        acc[m] = wmma_i8(i32x2{(int)raw.x, (int)raw.y}, b, acc[m]);
                    }
                }
                __syncthreads();
            }
            const int col = wave * 16 + mr;
            for (int m = 0; m < nm; ++m) {
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int ml = m * 16 + 8 * h + rr;
                    float val = 0.0f;
                    if (ml < rem) { const int pair = sh_pairs[ml]; val = fmaf(kMul24Scale * x_scale[pair], (float)acc[m][rr], kMul24Bias * x_sum[pair]); }
                    smem.epi[(8 * h + rr) * 128 + col] = val;
                }
                __syncthreads();
                for (int rr = wave; rr < 16; rr += 8) {
                    const int ml = m * 16 + rr;
                    if (ml >= rem) continue;
                    const int pair = sh_pairs[ml], colb = nb * 128 + 4 * lane;
                    float v[4] = {smem.epi[rr * 128 + 4 * lane], smem.epi[rr * 128 + 4 * lane + 1], smem.epi[rr * 128 + 4 * lane + 2], smem.epi[rr * 128 + 4 * lane + 3]};
                    fwht128(v, lane);
                    if constexpr (W1) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float sv = (svh != nullptr) ? __half2float(svh[(long long)e * N_inter + colb + j]) : 1.0f;
                            out_w1[(long long)pair * N_inter + colb + j] = f32_to_bf16_rn(clamped_relu2(v[j] * kHadScale * sv, clamp_scale, inv_clamp_scale));
                        }
                    } else {
                        const float wt = top_weights[pair];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float sv = (svh != nullptr) ? __half2float(svh[(long long)e * K_latent + colb + j]) : 1.0f;
                            partial_f32[(long long)pair * K_latent + colb + j] = wt * v[j] * kHadScale * sv;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}
extern "C" {
__global__ void __launch_bounds__(256) tf_ml5_w9_moe_w1_i8_wmma_k6(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ w1_trellis_ptrs, const __half* __restrict__ w1_svh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, uint16_t* __restrict__ out, int32_t N_inter, int32_t K_latent,
    float clamp_scale, float inv_clamp_scale) {
    w9_moe_body<6, 24, true>(xq, x_scale, x_sum, w1_trellis_ptrs, w1_svh, active_experts, n_active, expert_offsets, expert_counts, sorted_pairs, nullptr, out, nullptr, N_inter, K_latent, clamp_scale, inv_clamp_scale);
}
__global__ void __launch_bounds__(256) tf_ml5_w9_moe_w2_i8_wmma_k7(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ top_weights,
    float* __restrict__ partial_f32, int32_t K_latent, int32_t N_inter) {
    w9_moe_body<7, 28, false>(xq, x_scale, x_sum, w2_trellis_ptrs, w2_svh, active_experts, n_active, expert_offsets, expert_counts, sorted_pairs, top_weights, nullptr, partial_f32, N_inter, K_latent, 0.0f, 0.0f);
}
__global__ void __launch_bounds__(256) tf_ml5_w9_moe_rot_quant_i8(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ top_ids, const __half* __restrict__ suh,
    int8_t* __restrict__ xq, float* __restrict__ x_scale, float* __restrict__ x_sum,
    int32_t rows, int32_t topk, int32_t K, int32_t x_is_pair_indexed) {
    const int p = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, e = top_ids[p], nkb = K >> 7;
    int8_t* dst = xq + (int64_t)p * K;
    const uint16_t* src = x + (int64_t)(x_is_pair_indexed ? p : (p / topk)) * K;
    const __half* sh = (suh != nullptr) ? (suh + (int64_t)e * K) : nullptr;
    __shared__ float sh_rot[4096], s_amax[8];
    __shared__ int32_t s_qsum[8];
    if (e < 0) {
        for (int i = tid * 16; i < K; i += 256 * 16) *reinterpret_cast<uint4*>(dst + i) = make_uint4(0u, 0u, 0u, 0u);
        if (tid == 0) { x_scale[p] = 1.0f; x_sum[p] = 0.0f; }
        return;
    }
    float amax = 0.0f;
    for (int kb = wave; kb < nkb; kb += 8) {
        const int col = kb * 128 + 4 * lane;
        float v[4];
        load_bf16_4(src + col, v);
        if (sh != nullptr) {
            float sv[4];
            load_f16_4(sh + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sv[j];
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float r = v[j] * kHadScale; sh_rot[col + j] = r; amax = fmaxf(amax, fabsf(r)); }
    }
    amax = w9_wave_max(amax);
    if (lane == 0) s_amax[wave] = amax;
    __syncthreads();
    float atot = s_amax[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) atot = fmaxf(atot, s_amax[w]);
    const float scale = (atot > 0.0f) ? (atot * (1.0f / 127.0f)) : 0.0f, inv = (atot > 0.0f) ? (127.0f / atot) : 0.0f;
    int32_t qsum = 0;
    for (int kb = wave; kb < nkb; kb += 8) {
        const int col = kb * 128 + 4 * lane;
        const int q0 = __float2int_rn(sh_rot[col] * inv), q1 = __float2int_rn(sh_rot[col + 1] * inv);
        const int q2 = __float2int_rn(sh_rot[col + 2] * inv), q3 = __float2int_rn(sh_rot[col + 3] * inv);
        qsum += (q0 + q1) + (q2 + q3);
        *reinterpret_cast<uint32_t*>(dst + col) = (uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                                                 ((uint32_t)(uint8_t)(int8_t)q2 << 16) | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    }
    qsum = wave_reduce_sum_i32(qsum);
    if (lane == 0) s_qsum[wave] = qsum;
    __syncthreads();
    if (tid == 0) {
        int32_t tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_qsum[w];
        x_scale[p] = scale; x_sum[p] = scale * (float)tot;
    }
}
__global__ void __launch_bounds__(32) tf_ml5_w9_gdp_prefill_wave32(
    float* __restrict__ s_mat, float* __restrict__ s_mat_snaps, const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, const float* __restrict__ g,
    const uint16_t* __restrict__ beta_logit, uint16_t* __restrict__ out, int32_t rows, int32_t n_heads) {
    const int hd = blockIdx.x, vt = blockIdx.y, lane = threadIdx.x, dvl = lane & 3, dkp = lane >> 2, dv = vt * 4 + dvl, dk0 = dkp * 16;
    if (hd >= n_heads || vt >= 16) return;
    __shared__ __align__(16) float sh_vec[128];
    const int64_t head_elems = 128 * 64, state_elems = (int64_t)n_heads * head_elems; float* S = s_mat + (int64_t)hd * head_elems;
    float s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) s_reg[j] = S[(int64_t)(dk0 + j) * 64 + dv];
    for (int32_t r = 0; r < rows; ++r) {
        const int64_t rh = (int64_t)r * n_heads + hd;
        const uint16_t* q_ptr = q + rh * 128, *k_base = k + rh * 384, *v_base = v + rh * 192, *beta_base = beta_logit + rh * 3;
        const float decay = expf(g[rh]);
#pragma unroll
        for (int j = 0; j < 16; ++j) s_reg[j] *= decay;
        for (int u = 0; u < 3; ++u) {
            w9_gdp_norm128_w32(k_base + u * 128, sh_vec, 1.0f, lane);
            const float4 k0 = *reinterpret_cast<const float4*>(sh_vec + dk0), k1 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 4);
            const float4 k2 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 8), k3 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 12);
            const float kv[16] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w, k2.x, k2.y, k2.z, k2.w, k3.x, k3.y, k3.z, k3.w};
            float pred = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) pred = fmaf(s_reg[j], kv[j], pred);
            pred += __shfl_xor(pred, 4, 32); pred += __shfl_xor(pred, 8, 32); pred += __shfl_xor(pred, 16, 32);
            const float delta = sigmoid_f32(bf16_to_f32(beta_base[u])) * (bf16_to_f32(v_base[u * 64 + dv]) - pred);
#pragma unroll
            for (int j = 0; j < 16; ++j) s_reg[j] = fmaf(delta, kv[j], s_reg[j]);
        }
        w9_gdp_norm128_w32(q_ptr, sh_vec, kHadScale, lane);
        const float4 q0 = *reinterpret_cast<const float4*>(sh_vec + dk0), q1 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 4);
        const float4 q2 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 8), q3 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 12);
        const float qv[16] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w, q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w};
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) acc = fmaf(s_reg[j], qv[j], acc);
        acc += __shfl_xor(acc, 4, 32); acc += __shfl_xor(acc, 8, 32); acc += __shfl_xor(acc, 16, 32);
        if (dkp == 0) out[rh * 64 + dv] = f32_to_bf16_rn(acc);
        if (s_mat_snaps != nullptr) {
            float* sn = s_mat_snaps + (int64_t)r * state_elems + (int64_t)hd * head_elems;
#pragma unroll
            for (int j = 0; j < 16; ++j) sn[(int64_t)(dk0 + j) * 64 + dv] = s_reg[j];
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) S[(int64_t)(dk0 + j) * 64 + dv] = s_reg[j];
}
__global__ void __launch_bounds__(256) tf_ml5_w9_gdp_conv1d_silu_rows_par(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ state, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int32_t rows, int32_t C) {
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x, r0 = blockIdx.y * 16; if (c >= C || r0 >= rows) return;
    const uint16_t* st = state + (int64_t)c * 3, *wc = w + (int64_t)c * 4;
    const float w0 = bf16_to_f32(wc[0]), w1 = bf16_to_f32(wc[1]), w2 = bf16_to_f32(wc[2]), w3 = bf16_to_f32(wc[3]);
    float h0 = (r0 >= 3) ? bf16_to_f32(x[(int64_t)(r0 - 3) * C + c]) : bf16_to_f32(st[r0]);
    float h1 = (r0 >= 2) ? bf16_to_f32(x[(int64_t)(r0 - 2) * C + c]) : bf16_to_f32(st[r0 + 1]);
    float h2 = (r0 >= 1) ? bf16_to_f32(x[(int64_t)(r0 - 1) * C + c]) : bf16_to_f32(st[r0 + 2]);
    const int32_t r_end = min(r0 + 16, rows);
    for (int32_t r = r0; r < r_end; ++r) {
        const float xr = bf16_to_f32(x[(int64_t)r * C + c]);
        out[(int64_t)r * C + c] = f32_to_bf16_rn(silu_f32(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, xr * w3)))));
        h0 = h1; h1 = h2; h2 = xr;
    }
}
__global__ void __launch_bounds__(256) tf_ml5_w9_gdp_conv1d_state_update(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ state, int32_t rows, int32_t C) {
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || rows <= 0) return;
    uint16_t* st = state + (int64_t)c * 3;
    if (rows >= 3) { st[0] = x[(int64_t)(rows - 3) * C + c]; st[1] = x[(int64_t)(rows - 2) * C + c]; st[2] = x[(int64_t)(rows - 1) * C + c]; }
    else if (rows == 2) { st[0] = st[2]; st[1] = x[c]; st[2] = x[(int64_t)C + c]; }
    else { st[0] = st[1]; st[1] = st[2]; st[2] = x[c]; }
}
__global__ void __launch_bounds__(256, 1) tf_ml5_w9_dense_i8_wmma_k12(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb, const __half* __restrict__ svh,
    void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    constexpr int K2 = 12, TW = 48; const int nb = blockIdx.x, mbase = blockIdx.y * 128, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) union { struct { uint32_t tw[2][8][TW]; int8_t a[2][128 * 24]; } main; float epi[16 * 128]; } smem;
    const uint32_t* Tb = T + (long long)nb * stride_nb; const int nkt = K >> 4, h = lane >> 4, mr = lane & 15, load_r = tid >> 1, load_kh = tid & 1, grow = mbase + load_r;
    const ml5_mul24::Mul24Win<K2> win(lane);
    const int8_t* xrow_ld = (grow < rows) ? (xq + (size_t)grow * K + 8 * load_kh) : nullptr;
    i32x8 acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[m][i] = 0;
    if (nkt > 0) {
        if (lane < 12) { const uint32_t* tp = Tb + (long long)wave * TW; reinterpret_cast<uint4*>(smem.main.tw[0][wave])[lane] = w9_nt_u4(tp + lane * 4); }
        *reinterpret_cast<uint2*>(smem.main.a[0] + load_r * 24 + 8 * load_kh) = xrow_ld ? *reinterpret_cast<const uint2*>(xrow_ld) : make_uint2(0u, 0u);
        __syncthreads();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        const int cur = kt & 1, nxt = cur ^ 1;
        if (kt + 1 < nkt) {
            if (lane < 12) { const uint32_t* tp = Tb + (long long)(kt + 1) * stride_k + (long long)wave * TW; reinterpret_cast<uint4*>(smem.main.tw[nxt][wave])[lane] = w9_nt_u4(tp + lane * 4); }
            *reinterpret_cast<uint2*>(smem.main.a[nxt] + load_r * 24 + 8 * load_kh) = xrow_ld ? *reinterpret_cast<const uint2*>(xrow_ld + (kt + 1) * 16) : make_uint2(0u, 0u);
        }
        const i32x2 b = ml5_mul24::mul24_tile_b_u8<K2>(smem.main.tw[cur][wave], win);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint2 raw = *reinterpret_cast<const uint2*>(smem.main.a[cur] + (m * 16 + mr) * 24 + 8 * h);
            acc[m] = wmma_i8(i32x2{(int)raw.x, (int)raw.y}, b, acc[m]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int m0 = mbase + m * 16;
        if (m0 >= rows) continue;
        const int col = wave * 16 + mr;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int row = m0 + 8 * h + rr;
            float val = 0.0f;
            if (row < rows) val = fmaf(kMul24Scale * x_scale[row], (float)acc[m][rr], kMul24Bias * x_sum[row]);
            smem.epi[(8 * h + rr) * 128 + col] = val;
        }
        __syncthreads();
        for (int rr = wave; rr < 16; rr += 8) {
            const int row = m0 + rr;
            if (row >= rows) continue;
            const int colb = nb * 128 + 4 * lane;
            float v[4] = {smem.epi[rr * 128 + 4 * lane], smem.epi[rr * 128 + 4 * lane + 1], smem.epi[rr * 128 + 4 * lane + 2], smem.epi[rr * 128 + 4 * lane + 3]};
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = v[j] * kHadScale * ((svh != nullptr) ? __half2float(svh[colb + j]) : 1.0f);
            store_out4(y, y_dtype, (long long)row * N + colb, v);
        }
        __syncthreads();
    }
}
__global__ void __launch_bounds__(256) tf_ml5_w9_embed_lookup_i8w32_rows(
    const int8_t* __restrict__ qweight, const __half* __restrict__ scales,
    const int32_t* __restrict__ token_ids, uint16_t* __restrict__ out, int32_t rows, int32_t dim) {
    const int32_t row = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x; if (row >= rows || c >= dim) return;
    const int64_t tid = token_ids[row];
    out[(int64_t)row * dim + c] = f32_to_bf16_rn((float)qweight[tid * dim + c] * __half2float(scales[tid * (dim >> 5) + (c >> 5)]));
}
}  // extern "C"
