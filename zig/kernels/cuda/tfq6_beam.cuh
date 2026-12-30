// TFQ v6's wide-beam tile search, from ashhart/TFQ's tfq6_conv_kernels.cuh (Apache-2.0): no fused multiply-adds.
#pragma once
#include <math.h>
#include <stdint.h>

__device__ static constexpr uint32_t TFQ6_DEV_M0[4] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF373u, 0xA54FF53Bu
};
__device__ static constexpr uint32_t TFQ6_DEV_M1[4] = {
    0x510E527Fu, 0x9B05688Du, 0x1F83D9ABu, 0x5BE0CD19u
};
static constexpr uint32_t TFQ6_DEV_SEED = 0x9E375A5Au;
static constexpr uint32_t TFQ6_DEV_MASK = 0x3FFFFu;

__device__ __forceinline__ uint32_t tfq6_dev_ror18_7(uint32_t x) {
    return ((x >> 7u) | (x << 11u)) & TFQ6_DEV_MASK;
}

// The coarse part's four sums, 0 to 60 a byte.
__device__ __forceinline__ uint32_t tfq6_ih4_sum(uint32_t A, uint32_t B) {
    const uint32_t m = 0x0F0F0F0Fu;
    return (A & m) + ((A >> 4) & m) + (B & m) + ((B >> 4) & m);
}

__device__ __forceinline__ uint32_t tfq6_ih4_packed_from_AB(uint32_t A, uint32_t B) {
    const uint32_t m = 0x0F0F0F0Fu;
    uint32_t s = (A & m) + ((A >> 4) & m) + (B & m) + ((B >> 4) & m); // 0..60 per byte
    return (s + 0x62626262u) ^ 0x80808080u;                           // exact signed int8 in [-30, +30]
}

template <uint32_t F_BITS, int A_MUL, int B_MUL>
__device__ __forceinline__ float tfq6_eval_ab_err(
    uint32_t A, uint32_t B, float4 tgt, float4 hw, float unit_sq
) {
    const uint32_t pk = tfq6_ih4_packed_from_AB(A, B);
    const float c0 = (float)(int8_t)(pk & 0xFFu) * (float)A_MUL;
    const float c1 = (float)(int8_t)((pk >> 8u) & 0xFFu) * (float)A_MUL;
    const float c2 = (float)(int8_t)((pk >> 16u) & 0xFFu) * (float)A_MUL;
    const float c3 = (float)(int8_t)((pk >> 24u) & 0xFFu) * (float)A_MUL;

    float d0, d1, d2, d3;
    if constexpr (F_BITS == 0u) {
        d0 = c0 - tgt.x;
        d1 = c1 - tgt.y;
        d2 = c2 - tgt.z;
        d3 = c3 - tgt.w;
    } else {
        constexpr float nF_m1 = (float)((1u << F_BITS) - 1u);
        constexpr float nF_m1_half = 0.5f * nF_m1;
        constexpr float inv_2b = 0.5f / (float)(B_MUL ? B_MUL : 1);
        constexpr float bf = (float)B_MUL;
        const float f0 = fminf(fmaxf(rintf((tgt.x - c0) * inv_2b + nF_m1_half), 0.0f), nF_m1);
        const float f1 = fminf(fmaxf(rintf((tgt.y - c1) * inv_2b + nF_m1_half), 0.0f), nF_m1);
        const float f2 = fminf(fmaxf(rintf((tgt.z - c2) * inv_2b + nF_m1_half), 0.0f), nF_m1);
        const float f3 = fminf(fmaxf(rintf((tgt.w - c3) * inv_2b + nF_m1_half), 0.0f), nF_m1);
        d0 = (c0 + bf * (2.0f * f0 - nF_m1)) - tgt.x;
        d1 = (c1 + bf * (2.0f * f1 - nF_m1)) - tgt.y;
        d2 = (c2 + bf * (2.0f * f2 - nF_m1)) - tgt.z;
        d3 = (c3 + bf * (2.0f * f3 - nF_m1)) - tgt.w;
    }
    const float e0 = hw.x * (d0 * d0);
    const float e1 = hw.y * (d1 * d1);
    const float e2 = hw.z * (d2 * d2);
    const float e3 = hw.w * (d3 * d3);
    return ((e0 + e1) + (e2 + e3)) * unit_sq;
}

// Each component's cost at each of its 61 sums, rounded as tfq6_eval_ab_err's: 244 floats, a thread each.
template <uint32_t F_BITS, int A_MUL, int B_MUL>
__device__ __forceinline__ void tfq6_fill_cost(float* table, uint32_t tid, const float* target, const float* weight) {
    if (tid >= 4u * 61u) return;
    const float want = target[tid / 61u];
    float c = (float)((int)(tid % 61u) - 30) * (float)A_MUL;
    if constexpr (F_BITS != 0u) {
        constexpr float last = (float)((1u << F_BITS) - 1u), inv = 0.5f / (float)B_MUL;
        const float f = fminf(fmaxf(rintf((want - c) * inv + 0.5f * last), 0.0f), last);
        c += (float)B_MUL * (2.0f * f - last);
    }
    const float d = c - want;
    table[tid] = weight[tid / 61u] * (d * d);
}

__device__ __forceinline__ float tfq6_table_cost(uint32_t A, uint32_t B, const float* table, float unit_sq) {
    const uint32_t s = tfq6_ih4_sum(A, B);
    return ((table[s & 255u] + table[61u + ((s >> 8) & 255u)]) + (table[122u + ((s >> 16) & 255u)] + table[183u + (s >> 24)])) * unit_sq;
}

template <uint32_t F_BITS>
__device__ __forceinline__ void tfq6_pack_fine_planar(
    const uint32_t* s_syms, uint32_t* s_words, uint32_t W_C, uint32_t tid
) {
    if constexpr (F_BITS == 1u) {
        if (tid < 8u) {
            uint32_t w = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) w |= s_syms[tid * 8u + k] << k;
            s_words[W_C + tid] = w;
        }
    } else if constexpr (F_BITS == 2u) {
        if (tid < 16u) {
            uint32_t w = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) w |= s_syms[tid * 4u + k] << (k * 2u);
            s_words[W_C + tid] = w;
        }
    } else if constexpr (F_BITS == 3u) {
        if (tid < 24u) {
            uint32_t p = tid >> 3;
            uint32_t wi = tid & 7u;
            uint32_t w = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) w |= ((s_syms[wi * 8u + k] >> p) & 0x01010101u) << k;
            s_words[W_C + tid] = w;
        }
    } else if constexpr (F_BITS == 4u) {
        if (tid < 32u) {
            s_words[W_C + tid] = s_syms[tid * 2u] | (s_syms[tid * 2u + 1u] << 4u);
        }
    }
}

template <uint32_t KS_C, uint32_t F_BITS, int A_MUL, int B_MUL>
__device__ __forceinline__ void tfq6_finalize_redecode_pack(
    const float* __restrict__ tile_in,
    const float* s_tgt,
    uint32_t* s_words,
    uint32_t* s_syms,
    float* s_xx64,
    float* s_xq64,
    float* s_qq64,
    uint32_t* __restrict__ streams_out,
    float* __restrict__ W_q_out,
    float* __restrict__ stats_out,
    uint32_t tgid,
    float unit,
    uint32_t write_q,
    uint32_t tid
) {
    constexpr uint32_t W_C = (64u * KS_C) / 32u;
    constexpr uint32_t W_TOT = W_C + (256u * F_BITS) / 32u;

    if (tid < 64u) {
        const uint32_t t = tid;
        const int end_pos = (int)((t + 1u) * KS_C);
        uint32_t x = 0u;
        #pragma unroll
        for (int i = 0; i < 18; ++i) {
            const int pos = end_pos - 18 + i;
            const uint32_t bit = (pos < 0)
                ? ((TFQ6_DEV_SEED >> (uint32_t)(-1 - pos)) & 1u)
                : ((s_words[pos >> 5] >> (31 - (pos & 31))) & 1u);
            x = (x << 1) | bit;
        }
        x &= TFQ6_DEV_MASK;

        const uint32_t ph = t & 3u;
        const uint32_t pk = tfq6_ih4_packed_from_AB(x * TFQ6_DEV_M0[ph], tfq6_dev_ror18_7(x) * TFQ6_DEV_M1[ph]);
        const int c0 = (int)(int8_t)(pk & 0xFFu) * A_MUL;
        const int c1 = (int)(int8_t)((pk >> 8u) & 0xFFu) * A_MUL;
        const int c2 = (int)(int8_t)((pk >> 16u) & 0xFFu) * A_MUL;
        const int c3 = (int)(int8_t)((pk >> 24u) & 0xFFu) * A_MUL;

        const uint32_t base = t * 4u;
        int q0, q1, q2, q3;
        uint32_t f_packed = 0u;
        if constexpr (F_BITS == 0u) {
            q0 = c0; q1 = c1; q2 = c2; q3 = c3;
        } else {
            constexpr float nF_m1 = (float)((1u << F_BITS) - 1u);
            constexpr float nF_m1_half = 0.5f * nF_m1;
            constexpr float inv_2b = 0.5f / (float)(B_MUL ? B_MUL : 1);
            constexpr int nF_m1_i = (int)((1u << F_BITS) - 1u);
            const int f0 = (int)fminf(fmaxf(rintf((s_tgt[base + 0u] - (float)c0) * inv_2b + nF_m1_half), 0.0f), nF_m1);
            const int f1 = (int)fminf(fmaxf(rintf((s_tgt[base + 1u] - (float)c1) * inv_2b + nF_m1_half), 0.0f), nF_m1);
            const int f2 = (int)fminf(fmaxf(rintf((s_tgt[base + 2u] - (float)c2) * inv_2b + nF_m1_half), 0.0f), nF_m1);
            const int f3 = (int)fminf(fmaxf(rintf((s_tgt[base + 3u] - (float)c3) * inv_2b + nF_m1_half), 0.0f), nF_m1);
            q0 = c0 + B_MUL * (2 * f0 - nF_m1_i);
            q1 = c1 + B_MUL * (2 * f1 - nF_m1_i);
            q2 = c2 + B_MUL * (2 * f2 - nF_m1_i);
            q3 = c3 + B_MUL * (2 * f3 - nF_m1_i);
            f_packed = (uint32_t)f0 | ((uint32_t)f1 << 8u) | ((uint32_t)f2 << 16u) | ((uint32_t)f3 << 24u);
        }
        s_syms[t] = f_packed;

        const float qv0 = (float)q0 * unit;
        const float qv1 = (float)q1 * unit;
        const float qv2 = (float)q2 * unit;
        const float qv3 = (float)q3 * unit;
        if (write_q) {
            float* tile_out = W_q_out + (uint64_t)tgid * 256ull;
            tile_out[base + 0u] = qv0;
            tile_out[base + 1u] = qv1;
            tile_out[base + 2u] = qv2;
            tile_out[base + 3u] = qv3;
        }
        const float xv0 = tile_in[base + 0u];
        const float xv1 = tile_in[base + 1u];
        const float xv2 = tile_in[base + 2u];
        const float xv3 = tile_in[base + 3u];
        s_xx64[t] = ((xv0 * xv0) + (xv1 * xv1)) + ((xv2 * xv2) + (xv3 * xv3));
        s_xq64[t] = ((xv0 * qv0) + (xv1 * qv1)) + ((xv2 * qv2) + (xv3 * qv3));
        s_qq64[t] = ((qv0 * qv0) + (qv1 * qv1)) + ((qv2 * qv2) + (qv3 * qv3));
    }
    __syncthreads();

    if constexpr (F_BITS > 0u) tfq6_pack_fine_planar<F_BITS>(s_syms, s_words, W_C, tid);
    if (tid == 64u) {
        float s = 0.0f;
        for (uint32_t t = 0u; t < 64u; ++t) s = s + s_xx64[t];
        stats_out[(uint64_t)tgid * 3ull + 0ull] = s;
    } else if (tid == 128u) {
        float s = 0.0f;
        for (uint32_t t = 0u; t < 64u; ++t) s = s + s_xq64[t];
        stats_out[(uint64_t)tgid * 3ull + 1ull] = s;
    } else if (tid == 192u) {
        float s = 0.0f;
        for (uint32_t t = 0u; t < 64u; ++t) s = s + s_qq64[t];
        stats_out[(uint64_t)tgid * 3ull + 2ull] = s;
    }
    __syncthreads();

    if (tid < W_TOT) streams_out[(uint64_t)tgid * W_TOT + tid] = s_words[tid];
}

__device__ __forceinline__ void tfq6_bitonic_sort_512(
    float* s_err, uint32_t* s_state, uint32_t* s_meta, uint32_t tid
) {
    for (uint32_t k = 2u; k <= 512u; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            const uint32_t block_idx = tid / j;
            const uint32_t offset    = tid % j;
            const uint32_t i   = block_idx * (2u * j) + offset;
            const uint32_t ixj = i + j;
            const bool asc = ((i & k) == 0u);
            const float e1 = s_err[i], e2 = s_err[ixj];
            const uint32_t st1 = s_state[i], st2 = s_state[ixj];
            const uint32_t m1  = s_meta[i],  m2  = s_meta[ixj];
            const bool gt = (e1 > e2) || (e1 == e2 && (st1 > st2 || (st1 == st2 && m1 > m2)));
            const bool lt = (e1 < e2) || (e1 == e2 && (st1 < st2 || (st1 == st2 && m1 < m2)));
            if ((asc && gt) || (!asc && lt)) {
                s_err[i] = e2;    s_err[ixj] = e1;
                s_state[i] = st2; s_state[ixj] = st1;
                s_meta[i] = m2;   s_meta[ixj] = m1;
            }
            if (j >= 64u || (j == 1u && k >= 64u)) {
                __syncthreads();
            } else {
                __syncwarp();
            }
        }
    }
}

__device__ __forceinline__ void tfq6_order(float* e, uint32_t* st, uint32_t* mt, uint32_t i, uint32_t j, bool asc, bool both) {
    const float a = e[i], b = e[j];
    const uint32_t x = st[i], y = st[j], u = mt[i], v = mt[j];
    const bool gt = a > b || (a == b && (x > y || (x == y && u > v))), lt = a < b || (a == b && (x < y || (x == y && u < v)));
    if (!(asc ? gt : lt)) return;
    e[i] = b; st[i] = y; mt[i] = v;
    if (both) { e[j] = a; st[j] = x; mt[j] = u; }
}

// tfq6_bitonic_sort_512's first K, in its order: sorted lists of K, then the lower K of each two until one is left.
template <uint32_t K>
__device__ __forceinline__ void tfq6_lowest(float* e, uint32_t* st, uint32_t* mt, uint32_t tid) {
    static_assert(K == 64u, "the barriers below are placed for lists of two warps");
    for (uint32_t k = 2u; k <= K; k <<= 1)
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            const uint32_t i = tid / j * (2u * j) + tid % j;
            tfq6_order(e, st, mt, i, i + j, k == K || (i & k) == 0u, true);
            if (j >= 64u || (j == 1u && k >= 64u)) __syncthreads(); else __syncwarp();
        }
    for (uint32_t span = K; span < 512u; span <<= 1) {
        const uint32_t pairs = 256u / span;
        if (tid < pairs * K) {
            const uint32_t at = tid / K * (2u * span);
            tfq6_order(e, st, mt, at + tid % K, at + span + K - 1u - tid % K, true, false);
        }
        __syncthreads();
        for (uint32_t j = K / 2u; j > 0u; j >>= 1) {
            if (tid < pairs * (K / 2u)) {
                const uint32_t q = tid % (K / 2u), i = tid / (K / 2u) * (2u * span) + q / j * (2u * j) + q % j;
                tfq6_order(e, st, mt, i, i + j, true, true);
            }
            if (j >= 64u || j == 1u) __syncthreads(); else __syncwarp();
        }
    }
}

template <uint32_t KS_C, uint32_t F_BITS, int A_MUL, int B_MUL>
__device__ __forceinline__ void tfq6_beam18(
    const float* __restrict__ W_in,
    const float* __restrict__ H_col,
    uint32_t* __restrict__ bt_buf,       // [n_tiles * 64 * 128]
    uint32_t* __restrict__ streams_out,
    float* __restrict__ W_q_out,
    float* __restrict__ stats_out,
    uint32_t n_tiles,
    uint32_t keep,                       // 64 (turbo) or 128 (fast)
    uint32_t use_hcol,
    uint32_t write_q,
    float unit,
    float inv_unit,
    float unit_sq
) {
    const uint32_t tgid = blockIdx.x;
    if (tgid >= n_tiles) return;
    const uint32_t tid = threadIdx.x;

    constexpr uint32_t W_C = (64u * KS_C) / 32u;
    constexpr uint32_t W_TOT = W_C + (256u * F_BITS) / 32u;
    constexpr uint32_t N_SYM = 1u << KS_C;

    __shared__ float    s_cost[4 * 61];
    __shared__ float    s_err[512];
    __shared__ uint32_t s_state[512];
    __shared__ uint32_t s_meta[512];
    __shared__ float    s_cur_err[128];
    __shared__ uint32_t s_cur_st[128];
    __shared__ float    s_tgt[256];
    __shared__ float    s_hcol[16];
    __shared__ uint32_t s_words[W_TOT];
    __shared__ uint32_t s_syms[64];
    __shared__ float    s_xx64[64];
    __shared__ float    s_xq64[64];
    __shared__ float    s_qq64[64];

    const float* tile_in = W_in + (uint64_t)tgid * 256ull;
    s_tgt[tid] = tile_in[tid] * inv_unit;
    if (tid < 16u) s_hcol[tid] = use_hcol ? H_col[(uint64_t)tgid * 16ull + tid] : 1.0f;
    if (tid < W_TOT) s_words[tid] = 0u;
    if (tid == 0u) {
        s_cur_err[0] = 0.0f;
        s_cur_st[0]  = TFQ6_DEV_SEED & TFQ6_DEV_MASK;
    }
    __syncthreads();

    uint32_t* bt = bt_buf + (uint64_t)tgid * (64ull * 128ull);
    const uint32_t keep_c = (keep <= 128u) ? keep : 128u;
    uint32_t n_act = 1u;

    for (uint32_t t = 0u; t < 64u; ++t) {
        const uint32_t base = t * 4u;
        const uint32_t c0 = base & 15u;
        const float4 tgt = make_float4(s_tgt[base], s_tgt[base + 1u], s_tgt[base + 2u], s_tgt[base + 3u]);
        const float4 hw  = make_float4(s_hcol[c0], s_hcol[c0 + 1u], s_hcol[c0 + 2u], s_hcol[c0 + 3u]);
        const uint32_t m0 = TFQ6_DEV_M0[t & 3u];
        const uint32_t m1 = TFQ6_DEV_M1[t & 3u];

        const uint32_t n_cand = n_act * N_SYM;
        if (n_cand <= 512u) {
            for (uint32_t slot = tid; slot < 512u; slot += 256u) {
                if (slot < n_cand) {
                    const uint32_t p = slot / N_SYM;
                    const uint32_t sym = slot % N_SYM;
                    const uint32_t nx = ((s_cur_st[p] << KS_C) | sym) & TFQ6_DEV_MASK;
                    const float e = s_cur_err[p] + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(
                        nx * m0, tfq6_dev_ror18_7(nx) * m1, tgt, hw, unit_sq
                    );
                    s_err[slot] = e;
                    s_state[slot] = nx;
                    s_meta[slot] = (p << 16u) | sym;
                } else {
                    s_err[slot] = 1e30f;
                    s_state[slot] = 0xFFFFFFFFu;
                    s_meta[slot] = 0xFFFFFFFFu;
                }
            }
        } else {
            tfq6_fill_cost<F_BITS, A_MUL, B_MUL>(s_cost, tid, s_tgt + base, s_hcol + c0);  // the step's last barrier is behind its readers
            __syncthreads();
            const uint32_t t_per_p = (256u / n_act) ? (256u / n_act) : 1u;
            const uint32_t p   = tid / t_per_p;
            const uint32_t sub = tid % t_per_p;
            float b0_e = 1e30f, b1_e = 1e30f;
            uint32_t b0_x = 0xFFFFFFFFu, b1_x = 0xFFFFFFFFu;
            uint32_t b0_m = 0xFFFFFFFFu, b1_m = 0xFFFFFFFFu;
            if (p < n_act) {
                const float pe = s_cur_err[p];
                const uint32_t px_sh = (s_cur_st[p] << KS_C) & TFQ6_DEV_MASK;
                uint32_t Av = (px_sh + sub) * m0;
                const uint32_t dA = t_per_p * m0;
                for (uint32_t sym = sub; sym < N_SYM; sym += t_per_p) {
                    const uint32_t nx = px_sh | sym;
                    const float e = pe + tfq6_table_cost(Av, tfq6_dev_ror18_7(nx) * m1, s_cost, unit_sq);
                    if (e < b0_e) {
                        b1_e = b0_e; b1_x = b0_x; b1_m = b0_m;
                        b0_e = e;    b0_x = nx;   b0_m = (p << 16u) | sym;
                    } else if (e < b1_e) {
                        b1_e = e;    b1_x = nx;   b1_m = (p << 16u) | sym;
                    }
                    Av += dA;
                }
            }
            s_err[tid]        = b0_e; s_state[tid]        = b0_x; s_meta[tid]        = b0_m;
            s_err[tid + 256u] = b1_e; s_state[tid + 256u] = b1_x; s_meta[tid + 256u] = b1_m;
        }
        __syncthreads();
        if (keep_c == 64u) tfq6_lowest<64>(s_err, s_state, s_meta, tid);
        else tfq6_bitonic_sort_512(s_err, s_state, s_meta, tid);

        const uint32_t next_act = (keep_c < n_cand) ? keep_c : n_cand;
        const float e_min = s_err[0];
        if (tid < next_act) {
            s_cur_err[tid] = s_err[tid] - e_min;
            s_cur_st[tid]  = s_state[tid];
            bt[t * 128u + tid] = s_meta[tid];
        }
        n_act = next_act;
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t cur = 0u;
        for (int t = 63; t >= 0; --t) {
            const uint32_t meta = bt[(uint32_t)t * 128u + cur];
            s_syms[t] = meta & 0xFFFFu;
            cur = (meta >> 16u) & (keep_c - 1u);  // a NaN tile's paths have no parent: still inside bt
        }
        for (uint32_t t = 0u; t < 64u; ++t) {
            const uint32_t sym = s_syms[t];
            const uint32_t b0 = t * KS_C;
            for (uint32_t b = 0u; b < KS_C; ++b) {
                if ((sym >> (KS_C - 1u - b)) & 1u) {
                    const uint32_t pos = b0 + b;
                    s_words[pos >> 5] |= (1u << (31u - (pos & 31u)));
                }
            }
        }
    }
    __syncthreads();

    tfq6_finalize_redecode_pack<KS_C, F_BITS, A_MUL, B_MUL>(
        tile_in, s_tgt, s_words, s_syms, s_xx64, s_xq64, s_qq64,
        streams_out, W_q_out, stats_out, tgid, unit, write_q, tid
    );
}
