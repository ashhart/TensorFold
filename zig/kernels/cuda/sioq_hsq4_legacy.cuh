#pragma once
// Legacy ABI helpers for SiOQ v0.9.8 HSQ4_GAUSS_G16 (sm_70+).
#include "sioq_hsq4_common.cuh"

namespace tf_sioq_hsq4 {
namespace legacy {
// Antisymmetric 128B half-table lookup (positive half q=8..15 stored as 16 x uint2).
static __device__ __forceinline__ uint32_t hsq4_g16_pack4_prmt(uint2 t, uint32_t u16) {
    const uint32_t neg = (~u16) & 0x8888u;
    const uint32_t sel = (u16 ^ (neg - (neg >> 3u))) & 0x7777u;
    const uint32_t mags = __byte_perm(t.x, t.y, sel);
    const uint32_t n0 = (neg & 0x0088u) | ((neg & 0x8800u) << 8u);
    const uint32_t b01 = ((n0 >> 3u) & 0x00010001u) | ((n0 << 1u) & 0x01000100u);
    const uint32_t m_sign = b01 << 7u;
    const uint32_t m_7f = m_sign - b01;
    return ((mags ^ m_7f) + b01) ^ m_sign;
}

static __device__ __forceinline__ void load_sm_half(uint2* sm_half, uint32_t tid) {
    if (tid < 16u) {
        const int8_t* p = d_hsq4_g16_tab + (tid << 4u) + 8u;
        const uint32_t tx = static_cast<uint32_t>(static_cast<uint8_t>(p[0]))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) <<  8u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24u);
        const uint32_t ty = static_cast<uint32_t>(static_cast<uint8_t>(p[4]))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[5])) <<  8u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[6])) << 16u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[7])) << 24u);
        sm_half[tid] = make_uint2(tx, ty);
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
using tf_sioq_hsq4::ptx_cp_async_16;
using tf_sioq_hsq4::ptx_cp_async_commit;
using tf_sioq_hsq4::ptx_cp_async_wait;
using tf_sioq_hsq4::ptx_mma_m16n8k32_s8;
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
static __device__ __forceinline__ uint32_t sm70_hsub2_u32(uint32_t a, uint32_t b) {
    const half2 r = __hsub2(*reinterpret_cast<const half2*>(&a),
                            *reinterpret_cast<const half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// Exact lossless INT8x8 -> FP16x8 via Volta biased16 trick:
static __device__ __forceinline__ uint4 sm70_i8x8_to_f16x8(uint2 v) {
    constexpr uint32_t b1152 = 0x64806480u;
    const uint32_t u0 = v.x ^ 0x80808080u;
    const uint32_t u1 = v.y ^ 0x80808080u;
    return make_uint4(
        sm70_hsub2_u32(__byte_perm(u0, 0x64646464u, 0x5140u), b1152),
        sm70_hsub2_u32(__byte_perm(u0, 0x64646464u, 0x5342u), b1152),
        sm70_hsub2_u32(__byte_perm(u1, 0x64646464u, 0x5140u), b1152),
        sm70_hsub2_u32(__byte_perm(u1, 0x64646464u, 0x5342u), b1152));
}

static __device__ __forceinline__ uint4 sm70_hsq4_g16_x8_to_f16x8(
    const uint16_t* __restrict__ smh, uint32_t w32, uint32_t mg4) {
    const uint16_t* rh = smh + (mg4 << 4u);
    return make_uint4(
        static_cast<uint32_t>(rh[(w32 >>  0u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >>  4u) & 0x0Fu]) << 16u),
        static_cast<uint32_t>(rh[(w32 >>  8u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >> 12u) & 0x0Fu]) << 16u),
        static_cast<uint32_t>(rh[(w32 >> 16u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >> 20u) & 0x0Fu]) << 16u),
        static_cast<uint32_t>(rh[(w32 >> 24u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >> 28u) & 0x0Fu]) << 16u));
}

using tf_sioq_hsq4::sm70_mma884;

static __device__ __forceinline__ int32_t sm70_swz(int32_t x) {
    return ((x >> 1) & 1) | ((x >> 2) & 2);
}

static __device__ __forceinline__ uint32_t sm70_saddr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ uint4 sm70_lds128(uint32_t a) {
    uint4 v;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(a));
    return v;
}

static __device__ __forceinline__ void sm70_sts128(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
#endif

// HSQ4_GAUSS_G16 Decode (M=1..8, 4 rows/CTA, 1 row/warp, RPW=32, odd-N safe)
template <int MAX_M>
static __device__ __forceinline__ void hsq4_g16_decode_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    if (N == 0u || K == 0u) return;
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5u;          // 0..3
    const uint32_t lane     = tid & 31u;          // 0..31

    __shared__ uint2 sm_half[16];
    load_sm_half(sm_half, tid);
    __syncthreads();

    const uint32_t n = blockIdx.x * 4u + warp_id;
    if (n >= N) return; // warp-uniform

    const uint32_t nb = K >> 7u;
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    const uint32_t n_iters = nb >> 3u; // K / 1024
    const uint32_t base_c_off = lane << 4u; // 16 B (32 nibbles) per lane
    const uint32_t base_k     = lane << 5u; // 32 K elements per lane

    const uint8_t* codes_row = hsq_codes + static_cast<size_t>(n) * (K >> 1u);
    const uint8_t* sub_row = sub_u4 + static_cast<size_t>(n) * (K >> 5u);
    const float super_w = (lane == 0u) ? f16_to_f32(__ldg(super_f16 + n)) : 0.0f;

    int32_t iacc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) iacc[m] = 0;

    // Main loop: K=1024 per iteration (32 lanes x 16B uint4 __ldcs = 512B coalesced codes + 32B sub_u4), kAhead=2.
    if (n_iters > 0u) {
        uint4 c_cur = __ldcs(reinterpret_cast<const uint4*>(codes_row + base_c_off));
        uint8_t s_cur = __ldcs(sub_row + lane);

#pragma unroll 1
        for (uint32_t it = 0u; it < n_iters; ++it) {
            const bool has_next = (it + 1u < n_iters);
            uint4 c_nxt;
            uint8_t s_nxt = 0u;
            if (has_next) {
                const uint32_t nc = ((it + 1u) << 9u) + base_c_off;
                const uint32_t ns = ((it + 1u) << 5u) + lane;
                c_nxt = __ldcs(reinterpret_cast<const uint4*>(codes_row + nc));
                s_nxt = __ldcs(sub_row + ns);
            }

            // Each lane owns 32 consecutive weights = 1 sub_u4 byte (lo = first 16, hi = second 16).
            const uint2 t0 = sm_half[s_cur & 0x0Fu];
            const uint2 t1 = sm_half[s_cur >> 4u];

            const uint32_t w0 = hsq4_g16_pack4_prmt(t0, c_cur.x & 0xFFFFu);
            const uint32_t w1 = hsq4_g16_pack4_prmt(t0, c_cur.x >> 16u);
            const uint32_t w2 = hsq4_g16_pack4_prmt(t0, c_cur.y & 0xFFFFu);
            const uint32_t w3 = hsq4_g16_pack4_prmt(t0, c_cur.y >> 16u);
            const uint32_t w4 = hsq4_g16_pack4_prmt(t1, c_cur.z & 0xFFFFu);
            const uint32_t w5 = hsq4_g16_pack4_prmt(t1, c_cur.z >> 16u);
            const uint32_t w6 = hsq4_g16_pack4_prmt(t1, c_cur.w & 0xFFFFu);
            const uint32_t w7 = hsq4_g16_pack4_prmt(t1, c_cur.w >> 16u);

            const uint32_t ko = (it << 10u) + base_k;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    const uint4* ap = reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + ko);
                    const uint4 a0 = __ldg(ap + 0);
                    const uint4 a1 = __ldg(ap + 1);
                    int32_t d = iacc[m];
                    d = __dp4a(static_cast<int>(a0.x), static_cast<int>(w0), d);
                    d = __dp4a(static_cast<int>(a0.y), static_cast<int>(w1), d);
                    d = __dp4a(static_cast<int>(a0.z), static_cast<int>(w2), d);
                    d = __dp4a(static_cast<int>(a0.w), static_cast<int>(w3), d);
                    d = __dp4a(static_cast<int>(a1.x), static_cast<int>(w4), d);
                    d = __dp4a(static_cast<int>(a1.y), static_cast<int>(w5), d);
                    d = __dp4a(static_cast<int>(a1.z), static_cast<int>(w6), d);
                    d = __dp4a(static_cast<int>(a1.w), static_cast<int>(w7), d);
                    iacc[m] = d;
                }
            }
            if (has_next) {
                c_cur = c_nxt;
                s_cur = s_nxt;
            }
        }
    }

    // Wide 4-block tail (K=512: 32 lanes x uint2 = 256B coalesced codes + 16B sub_u4).
    uint32_t kb_done = n_iters << 3u;
    if ((nb - kb_done) >= 4u) {
        const uint32_t k0 = kb_done << 7u;
        const uint2 c8 = __ldcs(reinterpret_cast<const uint2*>(codes_row + (k0 >> 1u) + (lane << 3u)));
        const uint8_t sb_lane = __ldcs(sub_row + (k0 >> 5u) + (lane >> 1u));
        const uint2 t = sm_half[(lane & 1u) ? (sb_lane >> 4u) : (sb_lane & 0x0Fu)];
        const uint32_t w0 = hsq4_g16_pack4_prmt(t, c8.x & 0xFFFFu);
        const uint32_t w1 = hsq4_g16_pack4_prmt(t, c8.x >> 16u);
        const uint32_t w2 = hsq4_g16_pack4_prmt(t, c8.y & 0xFFFFu);
        const uint32_t w3 = hsq4_g16_pack4_prmt(t, c8.y >> 16u);
        const uint32_t ko = k0 + (lane << 4u);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + ko));
                int32_t d = iacc[m];
                d = __dp4a(static_cast<int>(a0.x), static_cast<int>(w0), d);
                d = __dp4a(static_cast<int>(a0.y), static_cast<int>(w1), d);
                d = __dp4a(static_cast<int>(a0.z), static_cast<int>(w2), d);
                d = __dp4a(static_cast<int>(a0.w), static_cast<int>(w3), d);
                iacc[m] = d;
            }
        }
        kb_done += 4u;
    }

    // Leftover tail (0..3 blocks of 128 weights; 16 lanes cover 1 block = 8 weights/lane).
    const uint32_t l_rem = nb - kb_done;
    for (uint32_t ti = 0u; ti < l_rem; ++ti) {
        const uint32_t kb = kb_done + ti;
        if (lane < 16u) {
            const uint32_t g16 = lane >> 1u;
            const uint8_t sb = __ldg(sub_row + kb * 4u + (g16 >> 1u));
            const uint2 t = sm_half[(g16 & 1u) ? (sb >> 4u) : (sb & 0x0Fu)];
            const uint32_t w32 = __ldg(reinterpret_cast<const uint32_t*>(codes_row + (kb << 6u) + (lane << 2u)));
            const uint32_t w0 = hsq4_g16_pack4_prmt(t, w32 & 0xFFFFu);
            const uint32_t w1 = hsq4_g16_pack4_prmt(t, w32 >> 16u);
            const uint32_t ko = (kb << 7u) + (lane << 3u);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    const uint2 a8 = __ldg(reinterpret_cast<const uint2*>(act_i8 + static_cast<size_t>(m) * K + ko));
                    int32_t d = iacc[m];
                    d = __dp4a(static_cast<int>(a8.x), static_cast<int>(w0), d);
                    d = __dp4a(static_cast<int>(a8.y), static_cast<int>(w1), d);
                    iacc[m] = d;
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        int32_t s = iacc[m];
        s += __shfl_down_sync(0xFFFFFFFFu, s, 16);
        s += __shfl_down_sync(0xFFFFFFFFu, s, 8);
        s += __shfl_down_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_down_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_down_sync(0xFFFFFFFFu, s, 1);
        if (lane == 0u && (MAX_M == 1 || static_cast<uint32_t>(m) < M)) {
            out_C[static_cast<size_t>(m) * N + n] =
                __fmul_rn(__fmul_rn(static_cast<float>(s), __ldg(act_scale + m)), super_w);
        }
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
template <bool FULL_TILE>
static __device__ __forceinline__ void hsq4_g16_sm70_prefill_64x64(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint16_t* __restrict__ super_f16,
    const uint8_t* __restrict__ sub_u4,
    uint8_t* __restrict__ sm_buf,
    const uint16_t* __restrict__ sm_tab_h,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    // BM=64, BN=64, BK=32, 256 threads (WM=4, WN=2; each warp owns 16x32 = 2 HMMA 16x16 quads).
    constexpr int WM = 4, WN = 2;
    constexpr int BM = 16 * WM; // 64
    constexpr int BN = 32 * WN; // 64
    constexpr int T  = WM * WN * 32; // 256
    constexpr int SB = (BM + BN) * 64; // 8192

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp % WM;
    const int wn   = warp / WM;
    const int q    = (lane >> 2) & 3;
    const int ra   = (lane & 3) | ((lane >> 2) & 4);
    const int row0 = static_cast<int>(blockIdx.y) * BM;
    const int col0 = static_cast<int>(blockIdx.x) * BN;
    const int steps = static_cast<int>(K >> 5u);
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride  = static_cast<size_t>(K >> 5u);

    const uint32_t s0 = sm70_saddr(sm_buf);
    const int r_a = 16 * wm + 8 * (q & 1) + ra;
    const uint32_t a_off = static_cast<uint32_t>(r_a * 64);
    const int a_swz = sm70_swz(r_a);
    uint32_t b_off[2];
    int b_swz[2];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c = 32 * wn + 16 * ni + 8 * (q >> 1) + ra;
        b_off[ni] = static_cast<uint32_t>(BM * 64 + c * 64);
        b_swz[ni] = sm70_swz(c);
    }
    const int lr = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int cc = 2 * ((lane >> 1) & 1);

    float iacc[2][8];
    int32_t acc_i[2][8];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            iacc[t][j] = 0.0f;
            acc_i[t][j] = 0;
        }
    }

    uint2 sa;
    uint32_t sbl;
    uint8_t sbs;
    const int ci_r = tid >> 2;
    const int ci_c = tid & 3;
    const int gr_a = row0 + ci_r;
    const int gc_b = col0 + ci_r;

    auto fetch = [&](int s) {
        const int k0 = s * 32;
        sa = (FULL_TILE || gr_a < static_cast<int>(M))
            ? __ldg(reinterpret_cast<const uint2*>(act_i8 + static_cast<size_t>(gr_a) * K + k0 + 8 * ci_c))
            : make_uint2(0u, 0u);
        if (FULL_TILE || gc_b < static_cast<int>(N)) {
            const uint8_t* pw = hsq_codes + static_cast<size_t>(gc_b) * code_stride;
            const int gk = k0 + 8 * ci_c;
            sbl = __ldg(reinterpret_cast<const uint32_t*>(pw + (gk >> 1)));
            sbs = __ldg(sub_u4 + static_cast<size_t>(gc_b) * sub_stride + static_cast<size_t>(s));
        } else {
            sbl = 0u;
            sbs = 0u;
        }
    };

    auto store = [&](int buf) {
        const uint32_t base = s0 + static_cast<uint32_t>(buf * SB);
        sm70_sts128(base + static_cast<uint32_t>(ci_r * 64 + 16 * (ci_c ^ sm70_swz(ci_r))),
                    sm70_i8x8_to_f16x8(sa));
        const uint32_t mg4 = (ci_c & 2) ? static_cast<uint32_t>(sbs >> 4u)
                                        : static_cast<uint32_t>(sbs & 0x0Fu);
        const uint4 bh = (FULL_TILE || gc_b < static_cast<int>(N))
            ? sm70_hsq4_g16_x8_to_f16x8(sm_tab_h, sbl, mg4)
            : make_uint4(0u, 0u, 0u, 0u);
        sm70_sts128(base + static_cast<uint32_t>(BM * 64 + ci_r * 64 + 16 * (ci_c ^ sm70_swz(ci_r))), bh);
    };

    fetch(0);
    store(0);
    __syncthreads();

#pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        const uint32_t base = s0 + static_cast<uint32_t>(buf * SB);
        if (s + 1 < steps) fetch(s + 1);

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 bf0 = sm70_lds128(base + b_off[0] + static_cast<uint32_t>(16 * (c ^ b_swz[0])));
            const uint4 bf1 = sm70_lds128(base + b_off[1] + static_cast<uint32_t>(16 * (c ^ b_swz[1])));
            const uint4 af  = sm70_lds128(base + a_off    + static_cast<uint32_t>(16 * (c ^ a_swz)));
            sm70_mma884(iacc[0], af.x, af.y, bf0.x, bf0.y);
            sm70_mma884(iacc[1], af.x, af.y, bf1.x, bf1.y);
            sm70_mma884(iacc[0], af.z, af.w, bf0.z, bf0.w);
            sm70_mma884(iacc[1], af.z, af.w, bf1.z, bf1.w);
        }

        // Exact int32 flush per K=128 block (|d_kb| <= 2^21 << 2^24 is exact in FP32).
        if ((s & 3) == 3) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc_i[t][j] += __float2int_rn(iacc[t][j]);
                    iacc[t][j] = 0.0f;
                }
            }
        }

        if (s + 1 < steps) {
            store(buf ^ 1);
            __syncthreads();
        }
    }

    const int gr0 = row0 + 16 * wm + 8 * (q & 1) + lr;
    const int gr1 = gr0 + 2;
    const float as0 = (FULL_TILE || gr0 < static_cast<int>(M)) ? __ldg(act_scale + gr0) : 0.0f;
    const float as1 = (FULL_TILE || gr1 < static_cast<int>(M)) ? __ldg(act_scale + gr1) : 0.0f;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int gc0 = col0 + 32 * wn + 16 * ni + 8 * (q >> 1) + cc;
        const float w0 = (FULL_TILE || gc0 + 0 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 0)) : 0.0f;
        const float w1 = (FULL_TILE || gc0 + 1 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 1)) : 0.0f;
        const float w4 = (FULL_TILE || gc0 + 4 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 4)) : 0.0f;
        const float w5 = (FULL_TILE || gc0 + 5 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 5)) : 0.0f;
        const int32_t* it = acc_i[ni];
        const float v0 = __fmul_rn(__fmul_rn(static_cast<float>(it[0]), as0), w0);
        const float v1 = __fmul_rn(__fmul_rn(static_cast<float>(it[1]), as0), w1);
        const float v2 = __fmul_rn(__fmul_rn(static_cast<float>(it[2]), as1), w0);
        const float v3 = __fmul_rn(__fmul_rn(static_cast<float>(it[3]), as1), w1);
        const float v4 = __fmul_rn(__fmul_rn(static_cast<float>(it[4]), as0), w4);
        const float v5 = __fmul_rn(__fmul_rn(static_cast<float>(it[5]), as0), w5);
        const float v6 = __fmul_rn(__fmul_rn(static_cast<float>(it[6]), as1), w4);
        const float v7 = __fmul_rn(__fmul_rn(static_cast<float>(it[7]), as1), w5);
        if constexpr (FULL_TILE) {
            float* r0 = out_C + static_cast<size_t>(gr0) * N + gc0;
            float* r1 = out_C + static_cast<size_t>(gr1) * N + gc0;
            r0[0] = v0; r0[1] = v1; r0[4] = v4; r0[5] = v5;
            r1[0] = v2; r1[1] = v3; r1[4] = v6; r1[5] = v7;
        } else {
            if (gr0 < static_cast<int>(M)) {
                if (gc0 + 0 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 0] = v0;
                if (gc0 + 1 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 1] = v1;
                if (gc0 + 4 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 4] = v4;
                if (gc0 + 5 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 5] = v5;
            }
            if (gr1 < static_cast<int>(M)) {
                if (gc0 + 0 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 0] = v2;
                if (gc0 + 1 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 1] = v3;
                if (gc0 + 4 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 4] = v6;
                if (gc0 + 5 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 5] = v7;
            }
        }
    }
}
#endif

} // namespace legacy

} // namespace tf_sioq_hsq4
