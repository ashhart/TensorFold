// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 8 decode HIP kernels.
#include "exl3_mul24_common.hpp"

namespace {
using ml5_mul24::kMul24Scale;

typedef __bf16 w8_bf2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float w8_bf16_dot2(uint32_t w, uint32_t x, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w8_bf2, w), __builtin_bit_cast(w8_bf2, x), acc, false);
}

__device__ __forceinline__ float w8_bf16_dot8(uint4 wv, uint4 xv, float acc) {
    acc = w8_bf16_dot2(wv.x, xv.x, acc); acc = w8_bf16_dot2(wv.y, xv.y, acc);
    acc = w8_bf16_dot2(wv.z, xv.z, acc); return w8_bf16_dot2(wv.w, xv.w, acc);
}

template <int K2>
__device__ __forceinline__ void w8_w12_compute(const __half* xbase, const uint32_t* tbase, long long stride_k,
                                               int nsteps, int lane, uint32_t* st, float* red, float (&v)[4]) {
    constexpr int TW = 4 * K2;
    const int h = lane >> 4;
    const ml5_mul24::Mul24Win<K2> win(lane);
    float s[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t] = 0.0f;
    if (nsteps > 0) {
        uint32_t pf[K2]; uint4 xa;
        {
#pragma unroll
            for (int i = 0; i < K2; ++i) pf[i] = __builtin_nontemporal_load(gl(tbase) + i * 32 + lane);
            xa = *gl(reinterpret_cast<const uint4*>(xbase + 8 * h));
        }
        for (int j = 0; j < nsteps; ++j) {
#pragma unroll
            for (int i = 0; i < K2; ++i) st[i * 32 + lane] = pf[i];
            const uint4 x = xa;
            if (j + 1 < nsteps) {
                const uint32_t* p0 = tbase + static_cast<long long>(j + 1) * stride_k;
#pragma unroll
                for (int i = 0; i < K2; ++i) pf[i] = __builtin_nontemporal_load(gl(p0) + i * 32 + lane);
                xa = *gl(reinterpret_cast<const uint4*>(xbase + (j + 1) * 16 + 8 * h));
            }
            lds_fence();
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                uint32_t own[4];
                ml5_mul24::decode_own_x4<K2>(st + t * TW, win, own);
                float a = dot2(own[0], x.x, s[t]); a = dot2(own[1], x.y, a);
                a = dot2(own[2], x.z, a); s[t] = dot2(own[3], x.w, a);
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float tot = s[t] + partner(s[t]);
        if (lane < 16) red[t * 16 + lane] = tot;
    }
    lds_fence();
    const int c4 = 4 * lane;
    v[0] = red[c4]; v[1] = red[c4 + 1]; v[2] = red[c4 + 2]; v[3] = red[c4 + 3];
    fwht128(v, lane);
    __builtin_amdgcn_wave_barrier();
}

template <int K2>
__device__ __forceinline__ void w8_group_dot_k(const uint32_t* st, const ml5_mul24::Mul24Win<K2>& win,
                                               const uint4 (&xv)[4], int amask, float (&s)[8][4]) {
    constexpr int TW = 4 * K2;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        uint32_t own[4];
        ml5_mul24::decode_own_x4<K2>(st + t * TW, win, own);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (amask & (1 << m)) {
                float a = dot2(own[0], xv[m].x, s[t][m]);
                a = dot2(own[1], xv[m].y, a);
                a = dot2(own[2], xv[m].z, a);
                s[t][m] = dot2(own[3], xv[m].w, a);
            }
        }
    }
}

template <int RM>
__device__ __forceinline__ void w8_decay_dot(const uint16_t* wrow, const uint16_t* x, int rows, int dim,
                                             int wave, int lane, float* s_red) {
    constexpr int RR = RM > 0 ? RM : 16;
    const int nvec = dim >> 3, v0 = (nvec * wave) >> 2, v1 = (nvec * (wave + 1)) >> 2;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    float acc[RR];
#pragma unroll
    for (int r = 0; r < RR; ++r) acc[r] = 0.0f;
    for (int i = v0 + lane; i < v1; i += 32) {
        const uint4 wv = w4[i];
#pragma unroll
        for (int r = 0; r < RR; ++r) {
            if (RM > 0 || r < rows) {
                const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * dim)[i];
                acc[r] = w8_bf16_dot8(wv, xv, acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RR; ++r) {
        if (RM > 0 || r < rows) {
            const float v = wave_reduce_sum(acc[r]);
            if (lane == 0) s_red[r * 4 + wave] = v;
        }
    }
}

__device__ __forceinline__ void w8_conv1d_silu_one(
    const uint16_t* x, uint16_t* st_base, uint16_t* snap, const uint16_t* w, uint16_t* out,
    int c, int C, int rows) {
    uint16_t* st = st_base + static_cast<int64_t>(c) * 3;
    const uint16_t* wc = w + static_cast<int64_t>(c) * 4;
    const float w0 = bf16_to_f32(wc[0]), w1 = bf16_to_f32(wc[1]);
    const float w2 = bf16_to_f32(wc[2]), w3 = bf16_to_f32(wc[3]);
    float h0 = bf16_to_f32(st[0]), h1 = bf16_to_f32(st[1]), h2 = bf16_to_f32(st[2]);
    for (int r = 0; r < rows; ++r) {
        const int64_t idx = static_cast<int64_t>(r) * C + c;
        const float xr = bf16_to_f32(x[idx]);
        const float acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, xr * w3)));
        out[idx] = f32_to_bf16_rn(silu_f32(acc));
        h0 = h1; h1 = h2; h2 = xr;
        if (snap != nullptr) {
            uint16_t* sn = snap + idx * 3;
            sn[0] = f32_to_bf16_rn(h0);
            sn[1] = f32_to_bf16_rn(h1);
            sn[2] = f32_to_bf16_rn(h2);
        }
    }
    st[0] = f32_to_bf16_rn(h0);
    st[1] = f32_to_bf16_rn(h1);
    st[2] = f32_to_bf16_rn(h2);
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(128) tf_ml5_gdp_decay_beta_fused(
    const uint16_t* __restrict__ w_decay, const uint16_t* __restrict__ w_beta,
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias, float* __restrict__ g_out,
    uint16_t* __restrict__ beta_out, int32_t rows, int32_t nh, int32_t nb, int32_t dim, float lower_bound) {
    if (rows <= 0 || rows > 16 || dim <= 0 || (dim & 7) != 0) return;
    const int bid = blockIdx.x;
    const bool is_decay = (bid < nh);
    const int proj = is_decay ? bid : (bid - nh);
    if (!is_decay && proj >= nb) return;
    const int width = is_decay ? nh : nb;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const uint16_t* wrow = (is_decay ? w_decay : w_beta) + static_cast<int64_t>(proj) * dim;
    __shared__ float s_red[16 * 4];
    if (rows == 1) w8_decay_dot<1>(wrow, x, rows, dim, wave, lane, s_red);
    else if (rows == 4) w8_decay_dot<4>(wrow, x, rows, dim, wave, lane, s_red);
    else if (rows == 5) w8_decay_dot<5>(wrow, x, rows, dim, wave, lane, s_red);
    else w8_decay_dot<0>(wrow, x, rows, dim, wave, lane, s_red);
    __syncthreads();
    if (tid < rows) {
        const int r = tid;
        const float total = s_red[r * 4] + s_red[r * 4 + 1] + s_red[r * 4 + 2] + s_red[r * 4 + 3];
        if (is_decay) {
            const float xv = bf16_to_f32(f32_to_bf16_rn(total)) + bf16_to_f32(dt_bias[proj]);
            const float sp = (xv <= 20.0f) ? log1pf(expf(xv)) : xv;
            g_out[static_cast<int64_t>(r) * width + proj] =
                fmaxf(-expf(bf16_to_f32(a_log[proj])) * sp, lower_bound);
        } else {
            beta_out[static_cast<int64_t>(r) * width + proj] = f32_to_bf16_rn(total);
        }
    }
}

__global__ void __launch_bounds__(256) tf_ml5_gdp_conv1d_silu_rows_snap_qkv(
    const uint16_t* __restrict__ q_in, uint16_t* __restrict__ q_st, uint16_t* __restrict__ q_snap,
    const uint16_t* __restrict__ q_w, uint16_t* __restrict__ q_out, int32_t q_dim,
    const uint16_t* __restrict__ k_in, uint16_t* __restrict__ k_st, uint16_t* __restrict__ k_snap,
    const uint16_t* __restrict__ k_w, uint16_t* __restrict__ k_out, int32_t k_dim,
    const uint16_t* __restrict__ v_in, uint16_t* __restrict__ v_st, uint16_t* __restrict__ v_snap,
    const uint16_t* __restrict__ v_w, uint16_t* __restrict__ v_out, int32_t v_dim, int32_t rows) {
    const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int kofs = q_dim + k_dim, total = kofs + v_dim;
    if (gid >= total) return;
    if (gid < q_dim) w8_conv1d_silu_one(q_in, q_st, q_snap, q_w, q_out, gid, q_dim, rows);
    else if (gid < kofs) w8_conv1d_silu_one(k_in, k_st, k_snap, k_w, k_out, gid - q_dim, k_dim, rows);
    else w8_conv1d_silu_one(v_in, v_st, v_snap, v_w, v_out, gid - kofs, v_dim, rows);
}

__global__ void __launch_bounds__(256) tf_ml5_sparse_mqa_fast_ind_v3(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, const int32_t* __restrict__ d_meta,
    int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk, float scale) {
    const int r = blockIdx.x, h0 = blockIdx.y * 8;
    if (r >= rows || h0 >= n_heads || d_meta[1] < 0) return;
    if (d_meta[3] > 0 && r >= d_meta[3]) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, nh_blk = min(8, n_heads - h0);
    __shared__ uint16_t sh_lut[256];
    __shared__ __align__(16) uint16_t sh_q[8 * 256];
    __shared__ float sh_acc[8 * 256], sh_m[8], sh_l[8];
    sh_lut[tid] = f32_to_bf16_rn(fp8_e4m3_to_f32(static_cast<uint8_t>(tid)));
    const uint16_t* qbase = q + (static_cast<int64_t>(r) * n_heads + h0) * head_dim;
    for (int i = tid; i < nh_blk * head_dim; i += 256) sh_q[i] = qbase[i];
    const int32_t seq_len = d_meta[1] + r + 1;
    const int32_t* tk_row = topk_indices ? (topk_indices + static_cast<int64_t>(r) * topk) : nullptr;
    const bool use_tk = (seq_len > topk && tk_row != nullptr);
    const int limit = use_tk ? topk : seq_len;
    const float sl = scale * 1.4426950408889634f;
    float m[8], l[8], acc[8][8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        m[h] = -1e30f; l[h] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;
    }
    __syncthreads();
    for (int p = wid; p < limit; p += 8) {
        const int32_t kp = use_tk ? tk_row[p] : p;
        if (kp < 0 || kp >= seq_len) continue;
        const uint2 kr = *reinterpret_cast<const uint2*>(k_cache + static_cast<int64_t>(kp) * head_dim + lane * 8);
        const uint32_t w0 = kr.x, w1 = kr.y;
        const uint32_t kw[4] = {
            static_cast<uint32_t>(sh_lut[w0 & 0xffu]) | (static_cast<uint32_t>(sh_lut[(w0 >> 8) & 0xffu]) << 16),
            static_cast<uint32_t>(sh_lut[(w0 >> 16) & 0xffu]) | (static_cast<uint32_t>(sh_lut[w0 >> 24]) << 16),
            static_cast<uint32_t>(sh_lut[w1 & 0xffu]) | (static_cast<uint32_t>(sh_lut[(w1 >> 8) & 0xffu]) << 16),
            static_cast<uint32_t>(sh_lut[(w1 >> 16) & 0xffu]) | (static_cast<uint32_t>(sh_lut[w1 >> 24]) << 16)};
        const float ks = k_scale[kp];
        const uint2 vr = *reinterpret_cast<const uint2*>(v_cache + static_cast<int64_t>(kp) * head_dim + lane * 8);
        const float vs = v_scale[kp];
        float vf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t word = (j < 4) ? vr.x : vr.y;
            vf[j] = bf16_to_f32(sh_lut[(word >> (8 * (j & 3))) & 0xffu]) * vs;
        }
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (h < nh_blk) {
                const uint4 qp = *reinterpret_cast<const uint4*>(sh_q + h * head_dim + lane * 8);
                float dot = 0.0f;
                dot = w8_bf16_dot2(qp.x, kw[0], dot); dot = w8_bf16_dot2(qp.y, kw[1], dot);
                dot = w8_bf16_dot2(qp.z, kw[2], dot); dot = w8_bf16_dot2(qp.w, kw[3], dot);
                const float score = wave_reduce_sum(dot) * ks * sl;
                if (score > m[h]) {
                    const float alpha = exp2f(m[h] - score);
                    m[h] = score; l[h] = l[h] * alpha + 1.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[h][j] = fmaf(alpha, acc[h][j], vf[j]);
                } else {
                    const float pw = exp2f(score - m[h]);
                    l[h] += pw;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[h][j] = fmaf(pw, vf[j], acc[h][j]);
                }
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        if (h < nh_blk) {
#pragma unroll
            for (int j = 0; j < 8; ++j) sh_acc[wid * 256 + lane * 8 + j] = acc[h][j];
            if (lane == 0) { sh_m[wid] = m[h]; sh_l[wid] = l[h]; }
            __syncthreads();
            if (tid < head_dim) {
                float mx = sh_m[0], lsum = 0.0f, asum = 0.0f;
                for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sh_m[w]);
                for (int w = 0; w < 8; ++w) {
                    const float sc = exp2f(sh_m[w] - mx);
                    lsum += sh_l[w] * sc; asum += sh_acc[w * 256 + tid] * sc;
                }
                out[(static_cast<int64_t>(r) * n_heads + h0 + h) * head_dim + tid] =
                    f32_to_bf16_rn(lsum > 0.0f ? asum / lsum : 0.0f);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_moe_w1_rot_k6(
    const __half* __restrict__ x_rot, const uint64_t* __restrict__ w1_trellis_ptrs,
    const __half* __restrict__ w1_svh, const __half* __restrict__ w2_suh,
    const int32_t* __restrict__ top_ids, __half* __restrict__ inter_rot_out,
    int32_t rows, int32_t topk, int32_t N_inter, int32_t K_latent, float clamp_scale, float inv_clamp_scale) {
    constexpr int K2 = 6, TW = 4 * K2;
    const int wave = threadIdx.x >> 5;
    if (wave >= 4) return;
    const int lane = threadIdx.x & 31, wpb = blockDim.x >> 5;
    const int gwave = static_cast<int>(blockIdx.x) * wpb + wave;
    const int total_waves = static_cast<int>(gridDim.x) * wpb;
    const int nblk = N_inter >> 7, total = rows * topk * nblk;
    __shared__ __align__(16) uint32_t sh_stage[4][8 * TW];
    __shared__ float sh_red[4][128];
    for (int item = gwave; item < total; item += total_waves) {
        const int p = item / nblk, nb = item - p * nblk, e = top_ids[p];
        const int col = nb * 128 + 4 * lane;
        if (e < 0 || w1_trellis_ptrs[e] == 0) {
            const long long zb = static_cast<long long>(p) * N_inter + col, zh = __float2half_rn(0.0f);
            inter_rot_out[zb] = zh; inter_rot_out[zb + 1] = zh;
            inter_rot_out[zb + 2] = zh; inter_rot_out[zb + 3] = zh;
            continue;
        }
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
        const long long stride_k = static_cast<long long>(N_inter >> 4) * TW;
        const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
        float v[4];
        w8_w12_compute<K2>(x_rot + static_cast<size_t>(p) * K_latent, Tb, stride_k, K_latent >> 4, lane,
                           sh_stage[wave], sh_red[wave], v);
        const long long ecol = static_cast<long long>(e) * N_inter + col;
        float rv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sv = (w1_svh != nullptr) ? __half2float(w1_svh[ecol + j]) : 1.0f;
            const uint16_t bits = f32_to_bf16_rn(clamped_relu2(
                v[j] * kMul24Scale * 0.25f * kHadScale * sv, clamp_scale, inv_clamp_scale));
            float xv = bf16_to_f32(bits);
            if (w2_suh != nullptr) xv *= __half2float(w2_suh[ecol + j]);
            rv[j] = xv;
        }
        fwht128(rv, lane);
        const long long oidx = static_cast<long long>(p) * N_inter + col;
#pragma unroll
        for (int j = 0; j < 4; ++j) inter_rot_out[oidx + j] = __float2half_rn(opaque(rv[j] * kHadScale));
    }
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_moe_w1_rot_k6_grp(
    const __half* __restrict__ x_rot, const uint64_t* __restrict__ w1_trellis_ptrs,
    const __half* __restrict__ w1_svh, const __half* __restrict__ w2_suh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, __half* __restrict__ inter_rot_out,
    int32_t N_inter, int32_t K_latent, float clamp_scale, float inv_clamp_scale) {
    constexpr int K2 = 6, TW = 4 * K2;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kb = static_cast<int>(blockIdx.x) * 4 + wave;
    const int nblk = N_inter >> 7;
    if (kb >= nblk) return;
    const int na = *n_active, h = lane >> 4, nkt = K_latent >> 4;
    const long long stride_k = static_cast<long long>(N_inter >> 4) * TW;
    __shared__ __align__(16) uint32_t sh_stage[4][8 * TW];
    __shared__ float sh_red[4][128];
    uint32_t* st = sh_stage[wave];
    float* red = sh_red[wave];
    const ml5_mul24::Mul24Win<K2> win(lane);
    for (int ai = blockIdx.y; ai < na; ai += gridDim.y) {
        const int e = active_experts[ai];
        const int cnt = expert_counts[e], off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + static_cast<long long>(kb * 8) * TW;
        const int col = kb * 128 + 4 * lane;
        const long long ecol = static_cast<long long>(e) * N_inter + col;
        for (int m0 = 0; m0 < cnt; m0 += 4) {
            const int rem = min(4, cnt - m0);
            int pairs[4], amask = 0;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                pairs[m] = (m < rem) ? sorted_pairs[off + m0 + m] : -1;
                if (pairs[m] >= 0) amask |= (1 << m);
            }
            float s[8][4];
#pragma unroll
            for (int t = 0; t < 8; ++t)
#pragma unroll
                for (int m = 0; m < 4; ++m) s[t][m] = 0.0f;
            for (int kt = 0; kt < nkt; ++kt) {
                const uint32_t* tp = Tb + static_cast<long long>(kt) * stride_k;
                for (int i = lane; i < 8 * TW; i += 32) st[i] = __builtin_nontemporal_load(gl(tp) + i);
                lds_fence();
                uint4 xv[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    xv[m] = make_uint4(0u, 0u, 0u, 0u);
                    if (amask & (1 << m))
                        xv[m] = *gl(reinterpret_cast<const uint4*>(
                            x_rot + static_cast<size_t>(pairs[m]) * K_latent + kt * 16 + 8 * h));
                }
                w8_group_dot_k<K2>(st, win, xv, amask, s);
                __builtin_amdgcn_wave_barrier();
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (!(amask & (1 << m))) continue;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float tot = s[t][m] + partner(s[t][m]);
                    if (lane < 16) red[t * 16 + lane] = tot;
                }
                lds_fence();
                float v[4] = {red[4 * lane], red[4 * lane + 1], red[4 * lane + 2], red[4 * lane + 3]};
                fwht128(v, lane);
                float rv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sv = (w1_svh != nullptr) ? __half2float(w1_svh[ecol + j]) : 1.0f;
                    const uint16_t bits = f32_to_bf16_rn(clamped_relu2(
                        v[j] * kMul24Scale * 0.25f * kHadScale * sv, clamp_scale, inv_clamp_scale));
                    float xval = bf16_to_f32(bits);
                    if (w2_suh != nullptr) xval *= __half2float(w2_suh[ecol + j]);
                    rv[j] = xval;
                }
                fwht128(rv, lane);
                __half* dst = inter_rot_out + static_cast<long long>(pairs[m]) * N_inter + col;
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[j] = __float2half_rn(opaque(rv[j] * kHadScale));
                __builtin_amdgcn_wave_barrier();
            }
        }
    }
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_moe_w2_k7_grp(
    const __half* __restrict__ inter_rot, float* __restrict__ partial_f32,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const float* __restrict__ top_weights,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, int32_t K_latent, int32_t N_inter) {
    constexpr int K2 = 7, TW = 4 * K2;
    const int nb = static_cast<int>(blockIdx.x), kblk = K_latent >> 7;
    if (nb >= kblk) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int na = *n_active, nkt = N_inter >> 4, h = lane >> 4;
    const int kt0 = (nkt * wave) >> 2, ktn = (nkt * (wave + 1)) / 4 - kt0;
    const long long stride_k = static_cast<long long>(K_latent >> 4) * TW;
    __shared__ __align__(16) uint32_t sh_stage[4][8 * TW];
    __shared__ float sh_red[4][4][128];
    const ml5_mul24::Mul24Win<K2> win(lane);
    for (int ai = blockIdx.y; ai < na; ai += gridDim.y) {
        const int e = active_experts[ai];
        const int cnt = expert_counts[e], off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
        const int col = nb * 128 + 4 * lane;
        const long long ecol = static_cast<long long>(e) * K_latent + col;
        for (int m0 = 0; m0 < cnt; m0 += 4) {
            const int rem = min(4, cnt - m0);
            int pairs[4], amask = 0;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                pairs[m] = (m < rem) ? sorted_pairs[off + m0 + m] : -1;
                if (pairs[m] >= 0) amask |= (1 << m);
            }
            float s[8][4];
#pragma unroll
            for (int t = 0; t < 8; ++t)
#pragma unroll
                for (int m = 0; m < 4; ++m) s[t][m] = 0.0f;
            for (int j = 0; j < ktn; ++j) {
                const int kt = kt0 + j;
                const uint32_t* tp = Tb + static_cast<long long>(kt) * stride_k;
                uint32_t* st = sh_stage[wave];
                for (int i = lane; i < 8 * TW; i += 32) st[i] = __builtin_nontemporal_load(gl(tp) + i);
                lds_fence();
                uint4 xv[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    xv[m] = make_uint4(0u, 0u, 0u, 0u);
                    if (amask & (1 << m))
                        xv[m] = *gl(reinterpret_cast<const uint4*>(
                            inter_rot + static_cast<size_t>(pairs[m]) * N_inter + kt * 16 + 8 * h));
                }
                w8_group_dot_k<K2>(st, win, xv, amask, s);
                __builtin_amdgcn_wave_barrier();
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (!(amask & (1 << m))) continue;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float tot = s[t][m] + partner(s[t][m]);
                    if (lane < 16) sh_red[wave][m][t * 16 + lane] = tot;
                }
            }
            __syncthreads();
            const int m = wave;
            if (m < rem && (amask & (1 << m))) {
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ci = 4 * lane + j;
                    v[j] = (sh_red[0][m][ci] + sh_red[1][m][ci]) +
                           (sh_red[2][m][ci] + sh_red[3][m][ci]);
                }
                fwht128(v, lane);
                const float sc = kMul24Scale * kHadScale * 0.25f, wt = top_weights[pairs[m]];
                float a4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sv = (w2_svh != nullptr) ? __half2float(w2_svh[ecol + j]) : 1.0f;
                    a4[j] = fmaf(wt, v[j] * sc * sv, 0.0f);
                }
                *reinterpret_cast<f32x4*>(partial_f32 +
                    static_cast<long long>(pairs[m]) * K_latent + col) = f32x4{a4[0], a4[1], a4[2], a4[3]};
            }
            __syncthreads();
        }
    }
}

}  // extern "C"
