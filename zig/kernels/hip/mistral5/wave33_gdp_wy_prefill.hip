// SPDX-License-Identifier: Apache-2.0 | Wave 33A gfx1201 GDP WY prefill (0 global_inv, wy_M fused, pipelined scan).
#include "common.hpp"

namespace {

typedef __bf16 w33_bf8 __attribute__((ext_vector_type(8)));
typedef float w33_f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t w33_u4v __attribute__((ext_vector_type(4)));
typedef float w33_f4v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void w33_lds_barrier() {
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ w33_f32x8 w33_z() { return w33_f32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ w33_f32x8 w33_mma(uint4 a, uint4 b, w33_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
        __builtin_bit_cast(w33_bf8, a), __builtin_bit_cast(w33_bf8, b), c);
}
__device__ __forceinline__ uint4 w33_nt_u4(const void* p) {
    const w33_u4v v = __builtin_nontemporal_load(reinterpret_cast<const w33_u4v*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint4 w33_ld_u4(const void* p) { return *reinterpret_cast<const uint4*>(p); }

template <int CTRL>
__device__ __forceinline__ float w33_dpp_f(float v) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float w33_half_wave_sum(float v) {
    v += w33_dpp_f<0xb1>(v); v += w33_dpp_f<0x4e>(v);
    int vi = static_cast<int>(__float_as_uint(v));
    v += __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, 0x32107654u, 0xba98fedcu, false, false)));
    vi = static_cast<int>(__float_as_uint(v));
    return v + __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, 0xfedcba98u, 0x76543210u, false, false)));
}
__device__ __forceinline__ float w33_prefix_sum16(float gv, int lane) {
    // 4-step inclusive prefix sum across lanes 0..15 via DPP row_shr (0 ds_bpermute!).
    float u = __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(gv), 0x111, 0xf, 0xf, false));
    if (lane < 16) gv += u;
    u = __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(gv), 0x112, 0xf, 0xf, false));
    if (lane < 16) gv += u;
    u = __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(gv), 0x114, 0xf, 0xf, false));
    if (lane < 16) gv += u;
    u = __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(gv), 0x118, 0xf, 0xf, false));
    if (lane < 16) gv += u;
    return gv;
}
__device__ __forceinline__ int w33_div3(int m) { return (m * 43691) >> 17; }
__device__ __forceinline__ w33_f32x8 w33_wmma_acc(
    const uint16_t* A, int astride, const uint16_t* B, int bstride,
    int arow0, int brow0, int K, int lane, w33_f32x8 acc) {
    const int koff = 8 * (lane >> 4), ma = arow0 + (lane & 15), nb = brow0 + (lane & 15);
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        acc = w33_mma(*reinterpret_cast<const uint4*>(A + ma * astride + k + koff),
                      *reinterpret_cast<const uint4*>(B + nb * bstride + k + koff), acc);
    }
    return acc;
}
__device__ __forceinline__ w33_f32x8 w33_wmma(
    const uint16_t* A, int astride, const uint16_t* B, int bstride, int arow0, int brow0, int K, int lane) {
    return w33_wmma_acc(A, astride, B, bstride, arow0, brow0, K, lane, w33_z());
}
__device__ __forceinline__ w33_f32x8 w33_wmma_swz128_ab(
    const uint16_t* A, const uint16_t* B, int arow0, int brow0, int lane) {
    const int h = lane >> 4, ma = arow0 + (lane & 15), nb = brow0 + (lane & 15);
    const int swa = ma & 7, swb = nb & 7;
    w33_f32x8 acc = w33_z();
#pragma unroll
    for (int k8 = 0; k8 < 16; k8 += 2) {
        const int c8 = k8 + h;
        acc = w33_mma(*reinterpret_cast<const uint4*>(A + ma * 128 + (c8 ^ swa) * 8),
                      *reinterpret_cast<const uint4*>(B + nb * 128 + (c8 ^ swb) * 8), acc);
    }
    return acc;
}

union __align__(16) W33ScanSh {
    struct {
        uint16_t st[16 * 128];   //  4,096 B XOR-swizzled
        uint16_t w[48 * 128];    // 12,288 B XOR-swizzled
        uint16_t q[16 * 128];    //  4,096 B XOR-swizzled
        uint16_t u[48 * 16];     //  1,536 B
    } p1;                        // 22,016 B
    uint16_t kend[128 * 56];     // 14,336 B (0 sh_ds! s_reg stays in native Phase-2 WMMA layout!)
};

}  // namespace

extern "C" {

// Kernel 1: Wave 33A WY prep (<=21.5KB LDS -> 3 CTAs/CU, 0 global_inv, fuses wy_M to eliminate 50.3MB wy_k_norm!).
__global__ void __launch_bounds__(128, 3) tf_ml5_w33_gdp_wy_prep(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const float* __restrict__ g, const uint16_t* __restrict__ beta_logit, uint16_t* __restrict__ wy_q_norm,
    uint16_t* __restrict__ wy_m_out, uint16_t* __restrict__ wy_w, uint16_t* __restrict__ wy_u,
    uint16_t* __restrict__ wy_k_end_t, float* __restrict__ wy_g_cum,
    int32_t rows, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t n_h) {
    const int hd = static_cast<int>(blockIdx.x), c = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, t0 = c * 16;
    if (t0 >= rows) return;
    const int bt = min(16, rows - t0), L = bt * 3;
    const int64_t ch = static_cast<int64_t>(c) * n_heads + hd;
    __shared__ __align__(16) uint8_t pool[20480];
    __shared__ float s_G[16], s_beta[48], s_eb[48], s_edec[16];
    uint16_t* sh_K = reinterpret_cast<uint16_t*>(pool);          // 12,288 B (48x128 XOR-swizzled)
    uint16_t* sh_Xb = reinterpret_cast<uint16_t*>(pool + 12288); //  4,608 B (phase-reused: sh_Q -> sh_Ad -> sh_Xb)
    uint8_t* scr = pool + 16896;                                 //  3,584 B (inv scratch / 32x48 transpose tile)
    if (tid < 32) {
        float gv = (lane < bt) ? g[static_cast<int64_t>(t0 + lane) * n_heads + hd] : 0.0f;
        gv = w33_prefix_sum16(gv, lane);
        if (lane < 16) { s_G[lane] = gv; wy_g_cum[ch * 16 + lane] = gv; }
    }
    w33_lds_barrier();
    if (tid < 48) {
        const int i = tid, t = w33_div3(i), u = i - t * 3;
        const float b = (i < L) ?
            sigmoid_f32(bf16_to_f32(beta_logit[((static_cast<int64_t>(t0 + t) * n_heads + hd) * n_h) + u])) : 0.0f;
        s_beta[i] = b; s_eb[i] = b * expf(s_G[t]);
    }
    if (tid < 16) s_edec[tid] = (tid < bt) ? expf(s_G[bt - 1] - s_G[tid]) : 0.0f;
    uint16_t* sh_Q = sh_Xb; // 16x128 = 4,096 B <= 4,608 B
    const int half = lane >> 4, l16 = lane & 15;
#pragma unroll 1
    for (int row = wave * 2 + half; row < 64; row += 8) {
        const bool is_q = (row < 16);
        const int idx = is_q ? row : (row - 16), t = is_q ? idx : w33_div3(idx), u = is_q ? 0 : (idx - t * 3);
        const bool valid = is_q ? (idx < bt) : (idx < L);
        const uint16_t* src = valid ? (is_q ?
            (q + (static_cast<int64_t>(t0 + t) * n_heads + hd) * qk_dim + l16 * 8) :
            (k + (((static_cast<int64_t>(t0 + t) * n_heads + hd) * n_h + u) * qk_dim) + l16 * 8)) : nullptr;
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (valid) {
            const uint4 raw = w33_nt_u4(src);
            const uint32_t wv[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                xv[2 * q4] = bf16_to_f32(wv[q4] & 0xffffu);
                xv[2 * q4 + 1] = bf16_to_f32(wv[q4] >> 16);
            }
        }
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) sq = fmaf(xv[j], xv[j], sq);
        const float inv = valid ? rsqrtf(w33_half_wave_sum(sq) + 1e-6f) * (is_q ? kHadScale : 1.0f) : 0.0f;
        uint32_t pkw[4];
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            pkw[q4] = static_cast<uint32_t>(f32_to_bf16_rn(xv[2 * q4] * inv)) |
                      (static_cast<uint32_t>(f32_to_bf16_rn(xv[2 * q4 + 1] * inv)) << 16);
        }
        const uint4 pk = make_uint4(pkw[0], pkw[1], pkw[2], pkw[3]);
        const int c8 = l16 ^ (idx & 7);
        if (is_q) {
            *reinterpret_cast<uint4*>(sh_Q + idx * 128 + c8 * 8) = pk;
            *reinterpret_cast<uint4*>(wy_q_norm + ch * 16 * 128 + t * 128 + l16 * 8) = pk;
        } else {
            *reinterpret_cast<uint4*>(sh_K + idx * 128 + c8 * 8) = pk;
        }
    }
    w33_lds_barrier();
    const int koff = 8 * (lane >> 4), col = lane & 15;
    // Fused intra-chunk causal M = decay(Q @ K^T) -> wy_m_out (16x48 BF16 = 6.3MB/L vs 50.3MB wy_k_norm!).
    if (wave < 3) {
        const w33_f32x8 qk = w33_wmma_swz128_ab(sh_Q, sh_K, 0, wave * 16, lane);
        const int j = wave * 16 + col, tj = w33_div3(j);
        const float gj = (j < L) ? s_G[tj] : 0.0f;
        uint16_t* mdst = wy_m_out + ch * 16 * 48 + j;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = koff + e;
            const float mv = (t < bt && j < L && tj <= t) ? (expf(s_G[t] - gj) * qk[e]) : 0.0f;
            mdst[t * 48] = f32_to_bf16_rn(mv);
        }
    }
    w33_lds_barrier();
    // Phase 1: 6-tile K @ K^T -> sh_Ad (inside dead sh_Q @ pool+12288) + sh_Aoff (@ scr+0).
    float* sh_Ad = reinterpret_cast<float*>(pool + 12288);        // 3,072 B
    uint16_t* sh_Aoff = reinterpret_cast<uint16_t*>(scr);         // 1,536 B
    uint16_t* sh_XdT = reinterpret_cast<uint16_t*>(scr + 1536);   // 1,024 B
    uint16_t* sh_T0 = reinterpret_cast<uint16_t*>(scr + 2560);    //   512 B (T10T -> X10T)
    uint16_t* sh_T1 = reinterpret_cast<uint16_t*>(scr + 3072);    //   512 B (T21T -> T20T)
    static constexpr int kMi[6] = {0, 1, 1, 2, 2, 2}, kMj[6] = {0, 0, 1, 0, 1, 2}, kOffSlot[6] = {-1, 0, -1, 1, 2, -1};
#pragma unroll 1
    for (int ti = wave; ti < 6; ti += 4) {
        const int mi = kMi[ti], mj = kMj[ti], oslot = kOffSlot[ti];
        const w33_f32x8 kk = w33_wmma_swz128_ab(sh_K, sh_K, mi * 16, mj * 16, lane);
        const int j = mj * 16 + col, tj = w33_div3(j);
        const float gj = (j < L) ? s_G[tj] : 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int rloc = koff + e, i = mi * 16 + rloc;
            const float val = (i < L && j < L && j < i) ? (s_beta[i] * expf(s_G[w33_div3(i)] - gj) * kk[e]) : 0.0f;
            if (mi == mj) sh_Ad[mi * 256 + rloc * 16 + col] = val;
            else sh_Aoff[oslot * 256 + rloc * 16 + col] = f32_to_bf16_rn(val);
        }
    }
    w33_lds_barrier();
    // Phase 2: Register-only 16x16 diagonal triangular solve (0 sh_Xd LDS reads/writes!).
    uint16_t x_reg[16];
    if (tid < 48) {
        const int blk = tid >> 4, j = tid & 15;
        const float* Ab = sh_Ad + blk * 256;
        float xo[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) xo[i] = 0.0f;
        for (int i = j; i < 16; ++i) {
            float acc = 0.0f;
            for (int m = j; m < i; ++m) acc = fmaf(Ab[i * 16 + m], xo[m], acc);
            xo[i] = (i == j) ? 1.0f : -acc;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) x_reg[i] = f32_to_bf16_rn(xo[i]);
    }
    w33_lds_barrier();
    if (tid < 48) {
        const int blk = tid >> 4, j = tid & 15;
        uint16_t* Xt_d = (blk < 2) ? (sh_XdT + blk * 256) : nullptr;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (Xt_d != nullptr) Xt_d[j * 16 + i] = x_reg[i];
            sh_Xb[(blk * 16 + i) * 48 + blk * 16 + j] = x_reg[i];
        }
    } else {
        for (int idx = tid - 48; idx < 768; idx += 80) {
            const int blk = idx >> 8, loc = idx & 255, ri = loc >> 4, cj = loc & 15;
            const int bi = (blk == 2) ? 1 : 0, bj = (blk == 0) ? 1 : 2;
            sh_Xb[(bi * 16 + ri) * 48 + bj * 16 + cj] = 0u;
        }
    }
    w33_lds_barrier();
    // Phase 2b: 48x48 block inversion via WMMA (acc_t20 kept in wave 0 registers -> 0 sh_T20f!).
    w33_f32x8 acc_t20 = w33_z();
    if (wave == 0) {
        const w33_f32x8 t10 = w33_wmma(sh_Aoff, 16, sh_XdT, 16, 0, 0, 16, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_T0[col * 16 + koff + e] = f32_to_bf16_rn(t10[e]);
        acc_t20 = w33_wmma(sh_Aoff + 256, 16, sh_XdT, 16, 0, 0, 16, lane);
    } else if (wave == 1) {
        const w33_f32x8 t21 = w33_wmma(sh_Aoff + 512, 16, sh_XdT + 256, 16, 0, 0, 16, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_T1[col * 16 + koff + e] = f32_to_bf16_rn(t21[e]);
    }
    w33_lds_barrier();
    if (wave == 0) {
        const w33_f32x8 x10 = w33_wmma(sh_Xb + 16 * 48 + 16, 48, sh_T0, 16, 0, 0, 16, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint16_t bv = f32_to_bf16_rn(-x10[e]);
            sh_Xb[(16 + koff + e) * 48 + col] = bv; sh_T0[col * 16 + koff + e] = bv;
        }
    } else if (wave == 1) {
        const w33_f32x8 x21 = w33_wmma(sh_Xb + 32 * 48 + 32, 48, sh_T1, 16, 0, 0, 16, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_Xb[(32 + koff + e) * 48 + 16 + col] = f32_to_bf16_rn(-x21[e]);
    }
    w33_lds_barrier();
    if (wave == 0) {
        const w33_f32x8 t20 = w33_wmma_acc(sh_Aoff + 512, 16, sh_T0, 16, 0, 0, 16, lane, acc_t20);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_T1[col * 16 + koff + e] = f32_to_bf16_rn(t20[e]);
    }
    w33_lds_barrier();
    if (wave == 0) {
        const w33_f32x8 x20 = w33_wmma(sh_Xb + 32 * 48 + 32, 48, sh_T1, 16, 0, 0, 16, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_Xb[(32 + koff + e) * 48 + col] = f32_to_bf16_rn(-x20[e]);
    }
    w33_lds_barrier();
    // Phase 3: wy_w = Xb @ (eb * K) in 4x 32-col tiles (3KB scr, 0 sh_stage, direct coalesced 32B stores!).
    uint16_t* sh_tileT = reinterpret_cast<uint16_t*>(scr); // 32x48 = 3,072 B <= 3,584 B
    const int kc_loc = tid >> 2, m_grp = (tid & 3) * 12;
#pragma unroll 1
    for (int nb = 0; nb < 4; ++nb) {
        const int dk = nb * 32 + kc_loc, k_c8 = dk >> 3, k_sub = dk & 7;
#pragma unroll
        for (int dm = 0; dm < 12; ++dm) {
            const int m = m_grp + dm;
            const uint16_t kv = sh_K[m * 128 + (k_c8 ^ (m & 7)) * 8 + k_sub];
            sh_tileT[kc_loc * 48 + m] = f32_to_bf16_rn(s_eb[m] * bf16_to_f32(kv));
        }
        w33_lds_barrier();
        for (int ti = wave; ti < 6; ti += 4) {
            const int mi = ti >> 1, nj = ti & 1;
            const w33_f32x8 acc = w33_wmma(sh_Xb, 48, sh_tileT, 48, mi * 16, nj * 16, 48, lane);
            uint16_t* wdst = wy_w + (ch * 48 + mi * 16 + koff) * 128 + nb * 32 + nj * 16 + col;
#pragma unroll
            for (int e = 0; e < 8; ++e) wdst[e * 128] = f32_to_bf16_rn(acc[e]);
        }
        w33_lds_barrier();
    }
    // Phase 4: wy_u = Xb @ (beta * V) in 2x 32-col tiles (3KB scr, NT b128 loads of V, direct coalesced stores!).
    const int vm_loc = tid >> 2, v_c8 = (tid & 3) * 8;
#pragma unroll 1
    for (int nb = 0; nb < 2; ++nb) {
        const int vbase = nb * 32 + v_c8;
#pragma unroll 1
        for (int mb = 0; mb < 48; mb += 32) {
            const int m = mb + vm_loc;
            if (m < 48) {
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (m < L) {
                    const int t = w33_div3(m), u = m - t * 3;
                    raw = w33_nt_u4(v + (((static_cast<int64_t>(t0 + t) * n_heads + hd) * n_h + u) * v_dim) + vbase);
                }
                const float bm = s_beta[m];
                const uint32_t wv[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    sh_tileT[(v_c8 + 2 * q4) * 48 + m] = f32_to_bf16_rn(bm * bf16_to_f32(wv[q4] & 0xffffu));
                    sh_tileT[(v_c8 + 2 * q4 + 1) * 48 + m] = f32_to_bf16_rn(bm * bf16_to_f32(wv[q4] >> 16));
                }
            }
        }
        w33_lds_barrier();
        for (int ti = wave; ti < 6; ti += 4) {
            const int mi = ti >> 1, nj = ti & 1;
            const w33_f32x8 acc = w33_wmma(sh_Xb, 48, sh_tileT, 48, mi * 16, nj * 16, 48, lane);
            uint16_t* udst = wy_u + (ch * 48 + mi * 16 + koff) * 64 + nb * 32 + nj * 16 + col;
#pragma unroll
            for (int e = 0; e < 8; ++e) udst[e * 64] = f32_to_bf16_rn(acc[e]);
        }
        w33_lds_barrier();
    }
    // Phase 5: wy_k_end_t (128x48 BF16) in 2x 64-row halves (6KB inside dead sh_Xb+scr, uint4 global stores!).
    uint16_t* sh_end = reinterpret_cast<uint16_t*>(pool + 12288); // 6,144 B <= 8,192 B
    const int er_loc = tid >> 1, em_off = (tid & 1) * 24;
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int dk = half * 64 + er_loc, k_c8 = dk >> 3, k_sub = dk & 7;
#pragma unroll
        for (int dm = 0; dm < 24; ++dm) {
            const int m = em_off + dm;
            const uint16_t kv = sh_K[m * 128 + (k_c8 ^ (m & 7)) * 8 + k_sub];
            sh_end[er_loc * 48 + m] = f32_to_bf16_rn((m < L) ? (s_edec[w33_div3(m)] * bf16_to_f32(kv)) : 0.0f);
        }
        w33_lds_barrier();
        uint16_t* kdst = wy_k_end_t + ch * 128 * 48 + half * 64 * 48;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int idx = i * 128 + tid;
            *reinterpret_cast<uint4*>(kdst + idx * 8) = *reinterpret_cast<const uint4*>(sh_end + idx * 8);
        }
        if (half == 0) w33_lds_barrier();
    }
}

// Kernel 2: Wave 33A native-WMMA s_reg WY scan (0 sh_ds, 23.8KB LDS -> 2 CTAs/CU for all 80 CTAs, 0 global_inv!).
__global__ void __launch_bounds__(128, 2) tf_ml5_w33_gdp_wy_scan(
    float* __restrict__ s_mat, const uint16_t* __restrict__ wy_q_norm,
    const uint16_t* __restrict__ wy_k_end_t, const uint16_t* __restrict__ wy_w,
    const uint16_t* __restrict__ wy_u, const float* __restrict__ wy_g_cum,
    float* __restrict__ wy_o_inter, uint16_t* __restrict__ wy_v_new, int32_t rows, int32_t n_heads) {
    const int hd = static_cast<int>(blockIdx.x), dv0 = static_cast<int>(blockIdx.y) * 16;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int half = lane >> 4, koff = 8 * half, num_chunks = (rows + 15) >> 4, dk = tid, dv_loc = lane & 15;
    const int dk0 = wave * 16 + koff, dk1 = (wave + 4) * 16 + koff;
    const int st_c8_0 = (wave * 2 + half) ^ (dv_loc & 7), st_c8_1 = ((wave + 4) * 2 + half) ^ (dv_loc & 7);
    __shared__ __align__(16) W33ScanSh sh;
    __shared__ __align__(16) uint16_t sh_vnt[16 * 56];
    for (int i = tid; i < 16 * 56; i += 128) sh_vnt[i] = 0u;
    float* S = s_mat + static_cast<int64_t>(hd) * (128 * 64);
    float s_reg[16];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        s_reg[e] = S[static_cast<int64_t>(dk0 + e) * 64 + dv0 + dv_loc];
        s_reg[8 + e] = S[static_cast<int64_t>(dk1 + e) * 64 + dv0 + dv_loc];
    }

    uint4 pw[6], pq[2], pu = make_uint4(0u, 0u, 0u, 0u);
    auto ld_p1 = [&](int c_idx) {
        const int64_t ch = static_cast<int64_t>(c_idx) * n_heads + hd;
        const uint16_t* wsrc = wy_w + ch * 48 * 128;
#pragma unroll
        for (int it = 0; it < 6; ++it) {
            const int i = it * 128 + tid;
            pw[it] = w33_ld_u4(wsrc + (i >> 4) * 128 + (i & 15) * 8);
        }
        const uint16_t* qsrc = wy_q_norm + ch * 16 * 128;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i = it * 128 + tid;
            pq[it] = w33_ld_u4(qsrc + (i >> 4) * 128 + (i & 15) * 8);
        }
        if (tid < 96) pu = w33_nt_u4(wy_u + (ch * 48 + (tid >> 1)) * 64 + dv0 + (tid & 1) * 8);
    };
    if (num_chunks > 0) ld_p1(0);

#pragma unroll 1
    for (int c = 0; c < num_chunks; ++c) {
        const int bt = min(16, rows - c * 16);
        const int64_t ch = static_cast<int64_t>(c) * n_heads + hd;
        // Pack native-WMMA s_reg[0..15] -> 2x ds_store_b128 into XOR-swizzled sh.p1.st!
        uint32_t sp0[4], sp1[4];
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            sp0[q4] = static_cast<uint32_t>(f32_to_bf16_rn(s_reg[2 * q4])) |
                      (static_cast<uint32_t>(f32_to_bf16_rn(s_reg[2 * q4 + 1])) << 16);
            sp1[q4] = static_cast<uint32_t>(f32_to_bf16_rn(s_reg[8 + 2 * q4])) |
                      (static_cast<uint32_t>(f32_to_bf16_rn(s_reg[8 + 2 * q4 + 1])) << 16);
        }
        *reinterpret_cast<uint4*>(sh.p1.st + dv_loc * 128 + st_c8_0 * 8) = make_uint4(sp0[0], sp0[1], sp0[2], sp0[3]);
        *reinterpret_cast<uint4*>(sh.p1.st + dv_loc * 128 + st_c8_1 * 8) = make_uint4(sp1[0], sp1[1], sp1[2], sp1[3]);
#pragma unroll
        for (int it = 0; it < 6; ++it) {
            const int i = it * 128 + tid, r = i >> 4, c8 = i & 15;
            *reinterpret_cast<uint4*>(sh.p1.w + r * 128 + (c8 ^ (r & 7)) * 8) = pw[it];
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i = it * 128 + tid, r = i >> 4, c8 = i & 15;
            *reinterpret_cast<uint4*>(sh.p1.q + r * 128 + (c8 ^ (r & 7)) * 8) = pq[it];
        }
        if (tid < 96) *reinterpret_cast<uint4*>(sh.p1.u + (tid >> 1) * 16 + (tid & 1) * 8) = pu;
        w33_lds_barrier();

        // Overlap chunk c wy_k_end_t + g_last loads with Phase 1 WMMA!
        uint4 ke[6];
        const uint16_t* end_src = wy_k_end_t + ch * 128 * 48 + dk * 48;
#pragma unroll
        for (int c8 = 0; c8 < 6; ++c8) ke[c8] = w33_ld_u4(end_src + c8 * 8);
        const float dec = expf(wy_g_cum[ch * 16 + (bt - 1)]);

        if (wave < 3) {
            const w33_f32x8 ws = w33_wmma_swz128_ab(sh.p1.w, sh.p1.st, wave * 16, 0, lane);
            uint16_t* vdst = wy_v_new + (ch * 48 + wave * 16 + koff) * 64 + dv0 + dv_loc;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int i = wave * 16 + koff + e;
                const uint16_t vb = f32_to_bf16_rn(bf16_to_f32(sh.p1.u[i * 16 + dv_loc]) - ws[e]);
                sh_vnt[dv_loc * 56 + i] = vb;
                vdst[e * 64] = vb;
            }
        } else {
            const w33_f32x8 oi = w33_wmma_swz128_ab(sh.p1.q, sh.p1.st, 0, 0, lane);
            float* odst = wy_o_inter + (ch * 16 + koff) * 64 + dv0 + dv_loc;
#pragma unroll
            for (int e = 0; e < 8; ++e) odst[e * 64] = oi[e];
        }
        w33_lds_barrier();

        uint16_t* end_dst = sh.kend + dk * 56;
#pragma unroll
        for (int c8 = 0; c8 < 6; ++c8) *reinterpret_cast<uint4*>(end_dst + c8 * 8) = ke[c8];
        w33_lds_barrier();

        // Overlap chunk c+1 W/Q/U loads with Phase 2 WMMA, updating s_reg directly in registers (0 sh_ds!).
        if (c + 1 < num_chunks) ld_p1(c + 1);
        const w33_f32x8 ds0 = w33_wmma(sh.kend, 56, sh_vnt, 56, wave * 16, 0, 48, lane);
        const w33_f32x8 ds1 = w33_wmma(sh.kend, 56, sh_vnt, 56, (wave + 4) * 16, 0, 48, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_reg[e] = fmaf(dec, s_reg[e], ds0[e]);
            s_reg[8 + e] = fmaf(dec, s_reg[8 + e], ds1[e]);
        }
        if (c + 1 < num_chunks) w33_lds_barrier();
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        S[static_cast<int64_t>(dk0 + e) * 64 + dv0 + dv_loc] = s_reg[e];
        S[static_cast<int64_t>(dk1 + e) * 64 + dv0 + dv_loc] = s_reg[8 + e];
    }
}

// Kernel 3: Wave 33A lightweight WY out (reads 6.3MB wy_M vs 67.1MB q+k, 9KB LDS, 1 barrier, 0 global_inv).
__global__ void __launch_bounds__(128, 4) tf_ml5_w33_gdp_wy_out(
    const uint16_t* __restrict__ wy_m, const float* __restrict__ wy_o_inter,
    const uint16_t* __restrict__ wy_v_new, const float* __restrict__ wy_g_cum,
    uint16_t* __restrict__ out, int32_t rows, int32_t n_heads) {
    const int hd = static_cast<int>(blockIdx.x), c = static_cast<int>(blockIdx.y), t0 = c * 16;
    if (t0 >= rows) return;
    const int bt = min(16, rows - t0);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, koff = 8 * (lane >> 4), col = lane & 15;
    const int64_t ch = static_cast<int64_t>(c) * n_heads + hd;
    __shared__ __align__(16) uint16_t sh_M[16 * 56];
    __shared__ __align__(16) uint16_t sh_vnt[64 * 56];
    __shared__ float s_eG[16];
    if (tid < 16) s_eG[tid] = expf(wy_g_cum[ch * 16 + tid]);
    if (tid < 96) {
        const int r = w33_div3(tid >> 1), c8 = (tid - r * 6) * 8;
        *reinterpret_cast<uint4*>(sh_M + r * 56 + c8) = w33_ld_u4(wy_m + ch * 16 * 48 + r * 48 + c8);
    }
    const uint16_t* vsrc = wy_v_new + ch * 48 * 64;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int i = it * 128 + tid, j = i >> 3, dvb = (i & 7) * 8;
        const uint4 raw = w33_ld_u4(vsrc + j * 64 + dvb);
        const uint32_t wv[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            sh_vnt[(dvb + 2 * m) * 56 + j] = static_cast<uint16_t>(wv[m] & 0xffffu);
            sh_vnt[(dvb + 2 * m + 1) * 56 + j] = static_cast<uint16_t>(wv[m] >> 16);
        }
    }
    w33_lds_barrier();
    const int dv = wave * 16 + col;
    const w33_f32x8 oi = w33_wmma(sh_M, 56, sh_vnt, 56, 0, wave * 16, 48, lane);
    const float* oisrc = wy_o_inter + (ch * 16 + koff) * 64 + dv;
    uint16_t* odst = out + ((static_cast<int64_t>(t0 + koff) * n_heads + hd) * 64) + dv;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int t = koff + e;
        if (t < bt) odst[static_cast<int64_t>(e) * n_heads * 64] = f32_to_bf16_rn(fmaf(s_eG[t], oisrc[e * 64], oi[e]));
    }
}

}  // extern "C"
