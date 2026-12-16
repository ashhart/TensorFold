// Thor (sm_110a) 2-Bit Draft-Only lm_head Stage-1 + Exact BF16 Top-64 Rescore + GPU Chain Selector
// for DFlash2 (100% target-lossless: target still verifies with exact Head2/BF16 lm_head).
//
// Format (lloyd2, Hibana-inspired bit-plane MMA layout, group size G = 64):
//   Codebook C = {-1.5, -0.4375, +0.4375, +1.5} (E4M3fn bytes: 0xBC, 0xAE, 0x2E, 0x3C -> LUT_LO = 0x3C2EAEBC)
//   Group size G = 64 along K, 10-point MSE-fitted E4M3 group scales + FP32 row_scale -> 2.141 bits/param (~136 MB for 248K!).
//   planes:    [N/32, K/128, 2, 32] uint4 (each uint4 holds 4 uint32 words for nt=0..3)
//   scales:    [N/32, K/128, 8] uint2 (lane g=0..7: .x = np0 {(g,g+8)@G0, (g,g+8)@G1}, .y = np1 {(g+16,g+24)@G0, (g+16,g+24)@G1})
//   row_scale: [N] float32

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <stdint.h>

namespace thor_dhead2 {

constexpr int kWarps = 4;
constexpr int kChunk = 128;
constexpr int kPlaneWords = 2 * 32;      // 64 uint4 per (32-row block, 128-k chunk)
constexpr int kScaleWords = 8;           // 8 uint2 per (32-row block, 128-k chunk)
constexpr int kRescoreCap = 64;          // top-64 exact BF16 rescore candidates per row
constexpr int kLpTop = 20;
constexpr int kLpWords = 3 + 2 * kLpTop; // 43 (matches logprob_rows.cuh)
constexpr uint32_t kLutLo = 0x3C2EAEBCu; // {-1.5, -0.4375, +0.4375, +1.5} in E4M3fn

__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t r) { return __funnelshift_r(x, x, r); }

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ constexpr uint32_t rot(int s) { return 16u * (s >> 2) + (s & 3); }

template <int S>
__device__ __forceinline__ uint32_t expand2(uint32_t p0, uint32_t p1) {
    const uint32_t q = (rotr(p0, rot(S)) & 0x1111u) | (rotr(p1, rot(S)) & 0x2222u);
    return prmt(kLutLo, 0u, q);
}

__device__ __forceinline__ float e4m3_to_float(uint8_t b) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}

__device__ __forceinline__ void e4m3x2_to_f2(uint16_t pair, float& f0, float& f1) {
#if __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    f0 = f.x;
    f1 = f.y;
#else
    f0 = e4m3_to_float(static_cast<uint8_t>(pair & 0xFFu));
    f1 = e4m3_to_float(static_cast<uint8_t>(pair >> 8));
#endif
}

__device__ __forceinline__ uint8_t float_to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ void mma_e4m3_acc(float (&d)[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 890
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_bf16_row(float (&d)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem), "l"(src));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ bool better_cand(float va, uint32_t ia, float vb, uint32_t ib) {
    return va > vb || (va == vb && ia < ib);
}

__device__ __forceinline__ void push_top2(float& v0, uint32_t& i0, float& v1, uint32_t& i1, float cv, uint32_t ci) {
    if (better_cand(cv, ci, v1, i1)) {
        if (better_cand(cv, ci, v0, i0)) {
            v1 = v0;
            i1 = i0;
            v0 = cv;
            i0 = ci;
        } else {
            v1 = cv;
            i1 = ci;
        }
    }
}

__device__ __forceinline__ void warp_bitonic32(float& v, uint32_t& id, int lane, bool desc_top) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir = desc_top ? ((lane & size) == 0) : ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, stride);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, id, stride);
            const bool take_o = ((lane & stride) == 0)
                                    ? (dir ? better_cand(ov, oi, v, id) : better_cand(v, id, ov, oi))
                                    : (dir ? better_cand(v, id, ov, oi) : better_cand(ov, oi, v, id));
            if (take_o) {
                v = ov;
                id = oi;
            }
        }
    }
}

template <int SK>
__device__ __forceinline__ void exact8_sk(const uint32_t* __restrict__ h, const uint2* __restrict__ w, int K, int col,
                                          int lane, int ks, float& v0, float& v1) {
    const int t = lane & 3, KG = K / 64;
    const uint2* wc = w + static_cast<size_t>(col / 64) * KG * 1024 + ((col % 64) / 8) * 128 + (col % 8) * 4 + t;
    const int per_s = (K / 16) / SK;
    const int s0 = ks * per_s;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 8
    for (int s = s0; s < s0 + per_s; ++s) {
        const int g = s >> 2, kt = s & 3;
        const uint2 b = wc[static_cast<size_t>(g) * 1024 + kt * 32];
        mma_bf16_row(d, h[s * 8 + t], h[s * 8 + 4 + t], b.x, b.y);
    }
    v0 = d[0];
    v1 = d[1];
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float uniform24(uint64_t seed, uint64_t pos, uint32_t id) {
    const uint64_t base = splitmix64(splitmix64(seed + 0x9E3779B97F4A7C15ULL) ^ (pos * 0xD1B54A32D192ED03ULL));
    const uint64_t bits = splitmix64(base ^ static_cast<uint64_t>(id));
    const uint32_t top = static_cast<uint32_t>(bits >> 40);
    return (static_cast<float>(top) + 0.5f) * (1.0f / 16777216.0f);
}

// Persistent SWAPPED cp.async 4-stage 2-bit Stage-1 GEMM + Per-Lane Top-2 (ZERO warp syncs/ballots in loop!).
// A = W[16 cols, 32 k], B = X[8 rows, 32 k], D = [16 cols, 8 rows].
// Scans blocks [0..first_blocks) plus [tail_block0..tail_block0 + tail_blocks) from a single packed table!
template <int BM_TILES, bool USE_SMEM_X>
__device__ void stage1_swap_impl(const uint8_t* __restrict__ x_q, const float* __restrict__ x_sc64,
                                 const uint4* __restrict__ planes, const uint2* __restrict__ scales_g,
                                 const float* __restrict__ rs_all,
                                 float* __restrict__ out_v, uint32_t* __restrict__ out_i,
                                 int M, int K, int first_blocks, int tail_blocks, int tail_block0, int vocab_limit) {
    constexpr int MAX_M = BM_TILES * 8;
    constexpr int STAGES = 4;
    __shared__ uint8_t sx[USE_SMEM_X ? (MAX_M * 2048) : 16];
    __shared__ float sxs[MAX_M * 32];
    __shared__ uint4 sw_buf[STAGES][kWarps][68]; // 64 plane uint4 + 4 scale uint4 per warp per stage

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    if constexpr (USE_SMEM_X) {
        const int x_u4 = (M * K) >> 4;
        for (int i = tid; i < x_u4; i += 128)
            reinterpret_cast<uint4*>(sx)[i] = reinterpret_cast<const uint4*>(x_q)[i];
    }
    const int x_sc_n = M * (K >> 6);
    for (int i = tid; i < x_sc_n; i += 128) sxs[i] = x_sc64[i];
    __syncthreads();

    float b0v[BM_TILES][2], b1v[BM_TILES][2];
    uint32_t b0i[BM_TILES][2], b1i[BM_TILES][2];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        b0v[bm][0] = -CUDART_INF_F;
        b1v[bm][0] = -CUDART_INF_F;
        b0v[bm][1] = -CUDART_INF_F;
        b1v[bm][1] = -CUDART_INF_F;
        b0i[bm][0] = 0xFFFFFFFFu;
        b1i[bm][0] = 0xFFFFFFFFu;
        b0i[bm][1] = 0xFFFFFFFFu;
        b1i[bm][1] = 0xFFFFFFFFu;
    }

    const int KC = K >> 7;
    const int total_blocks = first_blocks + tail_blocks;
    const int total_warps = gridDim.x * kWarps;
    const int my_gw = blockIdx.x * kWarps + warp;

    auto issue_load = [&](int st, int real_nb, int c_idx) {
        const size_t blk = static_cast<size_t>(real_nb) * KC + c_idx;
        const uint4* wp = planes + blk * kPlaneWords + lane;
        cp16(&sw_buf[st][warp][lane], wp);
        cp16(&sw_buf[st][warp][32 + lane], wp + 32);
        if (lane < 4) {
            const uint4* sp4 = reinterpret_cast<const uint4*>(scales_g + blk * kScaleWords) + lane;
            cp16(&sw_buf[st][warp][64 + lane], sp4);
        }
        cp_commit();
    };

    for (int nb = my_gw; nb < total_blocks; nb += total_warps) {
        const int real_nb = (nb < first_blocks) ? nb : (tail_block0 + (nb - first_blocks));

        float acc[2][BM_TILES][4];
#pragma unroll
        for (int np = 0; np < 2; ++np)
#pragma unroll
            for (int bm = 0; bm < BM_TILES; ++bm)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[np][bm][e] = 0.f;

#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) issue_load(s, real_nb, s);

        for (int c = 0; c < KC; ++c) {
            cp_wait<STAGES - 2>();
            const int st = c & 3;
            const uint4 w0 = sw_buf[st][warp][lane];
            const uint4 w1 = sw_buf[st][warp][32 + lane];
            const uint2 sc = reinterpret_cast<const uint2*>(&sw_buf[st][warp][64])[g];
            if (c + STAGES - 1 < KC) issue_load((c + STAGES - 1) & 3, real_nb, c + STAGES - 1);

            const uint32_t p0[4] = {w0.x, w0.y, w0.z, w0.w};
            const uint32_t p1[4] = {w1.x, w1.y, w1.z, w1.w};
            const uint32_t sw[2] = {sc.x, sc.y};
            const int k0 = c << 7;

#pragma unroll
            for (int G64 = 0; G64 < 2; ++G64) {
                uint32_t b0[BM_TILES][2], b1[BM_TILES][2];
                float xs0[BM_TILES], xs1[BM_TILES];
                const int grp = (c << 1) + G64;
#pragma unroll
                for (int bm = 0; bm < BM_TILES; ++bm) {
                    const int mr = bm * 8 + g;
                    const bool ok = mr < M;
                    if constexpr (USE_SMEM_X) {
                        const uint8_t* xr = sx + mr * 2048 + k0 + G64 * 64 + t * 4;
                        b0[bm][0] = ok ? *reinterpret_cast<const uint32_t*>(xr) : 0u;
                        b0[bm][1] = ok ? *reinterpret_cast<const uint32_t*>(xr + 16) : 0u;
                        b1[bm][0] = ok ? *reinterpret_cast<const uint32_t*>(xr + 32) : 0u;
                        b1[bm][1] = ok ? *reinterpret_cast<const uint32_t*>(xr + 48) : 0u;
                    } else {
                        const uint8_t* xr = x_q + static_cast<size_t>(mr) * K + k0 + G64 * 64 + t * 4;
                        b0[bm][0] = ok ? __ldg(reinterpret_cast<const uint32_t*>(xr)) : 0u;
                        b0[bm][1] = ok ? __ldg(reinterpret_cast<const uint32_t*>(xr + 16)) : 0u;
                        b1[bm][0] = ok ? __ldg(reinterpret_cast<const uint32_t*>(xr + 32)) : 0u;
                        b1[bm][1] = ok ? __ldg(reinterpret_cast<const uint32_t*>(xr + 48)) : 0u;
                    }
                    const int r0 = bm * 8 + 2 * t;
                    xs0[bm] = (r0 < M) ? sxs[r0 * (K >> 6) + grp] : 0.f;
                    xs1[bm] = (r0 + 1 < M) ? sxs[(r0 + 1) * (K >> 6) + grp] : 0.f;
                }
                const int sh = G64 * 16;
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const uint32_t p0a = p0[2 * np], p1a = p1[2 * np];
                    const uint32_t p0b = p0[2 * np + 1], p1b = p1[2 * np + 1];
                    const uint32_t a0[4] = {
                        G64 == 0 ? expand2<0>(p0a, p1a) : expand2<4>(p0a, p1a),
                        G64 == 0 ? expand2<0>(p0b, p1b) : expand2<4>(p0b, p1b),
                        G64 == 0 ? expand2<1>(p0a, p1a) : expand2<5>(p0a, p1a),
                        G64 == 0 ? expand2<1>(p0b, p1b) : expand2<5>(p0b, p1b),
                    };
                    const uint32_t a1[4] = {
                        G64 == 0 ? expand2<2>(p0a, p1a) : expand2<6>(p0a, p1a),
                        G64 == 0 ? expand2<2>(p0b, p1b) : expand2<6>(p0b, p1b),
                        G64 == 0 ? expand2<3>(p0a, p1a) : expand2<7>(p0a, p1a),
                        G64 == 0 ? expand2<3>(p0b, p1b) : expand2<7>(p0b, p1b),
                    };
                    float s_lo, s_hi;
                    e4m3x2_to_f2(static_cast<uint16_t>(sw[np] >> sh), s_lo, s_hi);
#pragma unroll
                    for (int bm = 0; bm < BM_TILES; ++bm) {
                        float d[4] = {0.f, 0.f, 0.f, 0.f};
                        mma_e4m3_acc(d, a0, b0[bm][0], b0[bm][1]);
                        mma_e4m3_acc(d, a1, b1[bm][0], b1[bm][1]);
                        acc[np][bm][0] = fmaf(d[0], s_lo * xs0[bm], acc[np][bm][0]);
                        acc[np][bm][1] = fmaf(d[1], s_lo * xs1[bm], acc[np][bm][1]);
                        acc[np][bm][2] = fmaf(d[2], s_hi * xs0[bm], acc[np][bm][2]);
                        acc[np][bm][3] = fmaf(d[3], s_hi * xs1[bm], acc[np][bm][3]);
                    }
                }
            }
        }
        cp_wait<0>();

        const float* rsr = rs_all + real_nb * 32;
        const float rs0 = __ldg(rsr + g), rs1 = __ldg(rsr + 8 + g);
        const float rs2 = __ldg(rsr + 16 + g), rs3 = __ldg(rsr + 24 + g);
        const int c0_i = real_nb * 32 + g;
        const uint32_t c0 = static_cast<uint32_t>(c0_i);
        const bool ok0 = (c0_i < vocab_limit && rs0 > 0.f);
        const bool ok1 = (c0_i + 8 < vocab_limit && rs1 > 0.f);
        const bool ok2 = (c0_i + 16 < vocab_limit && rs2 > 0.f);
        const bool ok3 = (c0_i + 24 < vocab_limit && rs3 > 0.f);

#pragma unroll
        for (int bm = 0; bm < BM_TILES; ++bm) {
            push_top2(b0v[bm][0], b0i[bm][0], b1v[bm][0], b1i[bm][0], ok0 ? acc[0][bm][0] * rs0 : -CUDART_INF_F, ok0 ? c0 : 0xFFFFFFFFu);
            push_top2(b0v[bm][0], b0i[bm][0], b1v[bm][0], b1i[bm][0], ok1 ? acc[0][bm][2] * rs1 : -CUDART_INF_F, ok1 ? c0 + 8u : 0xFFFFFFFFu);
            push_top2(b0v[bm][0], b0i[bm][0], b1v[bm][0], b1i[bm][0], ok2 ? acc[1][bm][0] * rs2 : -CUDART_INF_F, ok2 ? c0 + 16u : 0xFFFFFFFFu);
            push_top2(b0v[bm][0], b0i[bm][0], b1v[bm][0], b1i[bm][0], ok3 ? acc[1][bm][2] * rs3 : -CUDART_INF_F, ok3 ? c0 + 24u : 0xFFFFFFFFu);

            push_top2(b0v[bm][1], b0i[bm][1], b1v[bm][1], b1i[bm][1], ok0 ? acc[0][bm][1] * rs0 : -CUDART_INF_F, ok0 ? c0 : 0xFFFFFFFFu);
            push_top2(b0v[bm][1], b0i[bm][1], b1v[bm][1], b1i[bm][1], ok1 ? acc[0][bm][3] * rs1 : -CUDART_INF_F, ok1 ? c0 + 8u : 0xFFFFFFFFu);
            push_top2(b0v[bm][1], b0i[bm][1], b1v[bm][1], b1i[bm][1], ok2 ? acc[1][bm][1] * rs2 : -CUDART_INF_F, ok2 ? c0 + 16u : 0xFFFFFFFFu);
            push_top2(b0v[bm][1], b0i[bm][1], b1v[bm][1], b1i[bm][1], ok3 ? acc[1][bm][3] * rs3 : -CUDART_INF_F, ok3 ? c0 + 24u : 0xFFFFFFFFu);
        }
    }

    const int n_parts = total_warps * 16;
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        const int m0 = bm * 8 + 2 * t;
        const int m1 = m0 + 1;
        if (m0 < M) {
            const size_t base = static_cast<size_t>(m0) * n_parts + my_gw * 16 + g * 2;
            out_v[base] = b0v[bm][0];
            out_i[base] = b0i[bm][0];
            out_v[base + 1] = b1v[bm][0];
            out_i[base + 1] = b1i[bm][0];
        }
        if (m1 < M) {
            const size_t base = static_cast<size_t>(m1) * n_parts + my_gw * 16 + g * 2;
            out_v[base] = b0v[bm][1];
            out_i[base] = b0i[bm][1];
            out_v[base + 1] = b1v[bm][1];
            out_i[base + 1] = b1i[bm][1];
        }
    }
}

}  // namespace thor_dhead2

// 1. Load-time GPU 2-bit packer: BF16 src [n_src, K] -> lloyd2 bit-planes + E4M3 gs=64 swapped scales + FP32 row_scale.
// Grid: (n_pad / 32, 1, 1), Block: (32, 1, 1). Rows >= n_src get row_scale = 0 (masked out).
extern "C" __global__ void __launch_bounds__(32)
    tf_q35d_pack_head2(const __nv_bfloat16* __restrict__ src, int n_src, int K,
                       uint4* __restrict__ dst_planes, uint2* __restrict__ dst_scales,
                       float* __restrict__ dst_rs, int dst_block_offset) {
    using namespace thor_dhead2;
    const int lane = threadIdx.x;
    const int nb_local = blockIdx.x;
    const int nb = dst_block_offset + nb_local;
    const int row_local = nb_local * 32 + lane;
    const bool valid = row_local < n_src;
    const int G64 = K >> 6;
    const int KC = K >> 7;

    __shared__ float sh_s[32][32];     // K <= 2048 -> G64 <= 32 (4 KB)
    __shared__ float sh_vals[32][64];  // per-group values in SMEM -> STACK:0! (8 KB)
    __shared__ uint8_t sh_sf[32][2];   // 2 E4M3 group scales per 128-K chunk (64 B)
    __shared__ uint8_t sh_q[32][128];  // per-chunk 2-bit codes (4 KB)

    constexpr float kLevels[4] = {-1.5f, -0.4375f, 0.4375f, 1.5f};
    constexpr float kMids[3] = {-0.96875f, 0.0f, 0.96875f};

    float row_max_s = 0.0f;
    if (valid) {
        const __nv_bfloat16* wr = src + static_cast<size_t>(row_local) * K;
        for (int grp = 0; grp < G64; ++grp) {
            float amax = 0.0f;
            const uint4* v4 = reinterpret_cast<const uint4*>(wr + grp * 64);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint4 raw = v4[c];
                const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(h[j]);
                    sh_vals[lane][c * 8 + j * 2] = f.x;
                    sh_vals[lane][c * 8 + j * 2 + 1] = f.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
            const float base_s = amax * (1.0f / 1.5f);
            float best_s = base_s;
            if (base_s > 0.0f) {
                float best_err = CUDART_INF_F;
                for (int mi = 0; mi < 10; ++mi) {
                    const float s = base_s * (0.55f + 0.05f * static_cast<float>(mi));
                    const float inv_s = 1.0f / fmaxf(s, 1e-30f);
                    float err = 0.0f;
#pragma unroll 8
                    for (int i = 0; i < 64; ++i) {
                        const float v = sh_vals[lane][i];
                        const float vn = v * inv_s;
                        const int q = (vn >= kMids[0]) + (vn >= kMids[1]) + (vn >= kMids[2]);
                        const float d = fmaf(kLevels[q], s, -v);
                        err = fmaf(d, d, err);
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_s = s;
                    }
                }
            }
            sh_s[lane][grp] = best_s;
            row_max_s = fmaxf(row_max_s, best_s);
        }
    } else {
        for (int grp = 0; grp < G64; ++grp) sh_s[lane][grp] = 0.0f;
    }

    const float rs = valid ? fmaxf(row_max_s * (1.0f / 448.0f), 1e-12f) : 0.0f;
    dst_rs[nb * 32 + lane] = rs;
    const float inv_rs = valid ? (1.0f / rs) : 0.0f;

    const int g = lane >> 2, t = lane & 3;

    for (int kc = 0; kc < KC; ++kc) {
        if (valid) {
            const __nv_bfloat16* wr = src + static_cast<size_t>(row_local) * K + kc * kChunk;
#pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                const uint8_t s_u8 = float_to_e4m3(fminf(sh_s[lane][kc * 2 + grp] * inv_rs, 448.0f));
                sh_sf[lane][grp] = s_u8;
                const float eff_s = e4m3_to_float(s_u8) * rs;
                const float inv_eff = eff_s > 1e-30f ? (1.0f / eff_s) : 0.0f;
                const uint4* v4 = reinterpret_cast<const uint4*>(wr + grp * 64);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const uint4 raw = v4[c];
                    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __bfloat1622float2(h[j]);
                        const float n0 = f.x * inv_eff, n1 = f.y * inv_eff;
                        sh_q[lane][grp * 64 + c * 8 + j * 2] =
                            static_cast<uint8_t>((n0 >= kMids[0]) + (n0 >= kMids[1]) + (n0 >= kMids[2]));
                        sh_q[lane][grp * 64 + c * 8 + j * 2 + 1] =
                            static_cast<uint8_t>((n1 >= kMids[0]) + (n1 >= kMids[1]) + (n1 >= kMids[2]));
                    }
                }
            }
        } else {
            sh_sf[lane][0] = 0;
            sh_sf[lane][1] = 0;
            for (int k = 0; k < 128; ++k) sh_q[lane][k] = 0;
        }
        __syncwarp();

        uint32_t p0[4] = {0u, 0u, 0u, 0u};
        uint32_t p1[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int r = nt * 8 + g;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint32_t rt = rot(s);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t q = sh_q[r][16 * s + 4 * t + j];
                    const uint32_t bit0 = (4u * j + 0u + rt) & 31u;
                    const uint32_t bit1 = (4u * j + 1u + rt) & 31u;
                    p0[nt] |= (q & 1u) << bit0;
                    p1[nt] |= ((q >> 1) & 1u) << bit1;
                }
            }
        }
        uint4* wp = dst_planes + (static_cast<size_t>(nb) * KC + kc) * kPlaneWords;
        wp[lane] = make_uint4(p0[0], p0[1], p0[2], p0[3]);
        wp[32 + lane] = make_uint4(p1[0], p1[1], p1[2], p1[3]);

        // Pack swapped scales: lane 0..7 writes uint2 {np0, np1}
        if (lane < 8) {
            const uint32_t x0 = static_cast<uint32_t>(sh_sf[lane][0]) |
                                (static_cast<uint32_t>(sh_sf[lane + 8][0]) << 8) |
                                (static_cast<uint32_t>(sh_sf[lane][1]) << 16) |
                                (static_cast<uint32_t>(sh_sf[lane + 8][1]) << 24);
            const uint32_t x1 = static_cast<uint32_t>(sh_sf[lane + 16][0]) |
                                (static_cast<uint32_t>(sh_sf[lane + 24][0]) << 8) |
                                (static_cast<uint32_t>(sh_sf[lane + 16][1]) << 16) |
                                (static_cast<uint32_t>(sh_sf[lane + 24][1]) << 24);
            dst_scales[(static_cast<size_t>(nb) * KC + kc) * kScaleWords + lane] = make_uint2(x0, x1);
        }
        __syncwarp();
    }
}

// 2. Per-(row, 64-group) E4M3 activation quantization: BF16 [M, K] -> E4M3 [M, K] + FP32 scale [M, K/64].
extern "C" __global__ void __launch_bounds__(256)
    tf_q35d_quant_groups_e4m3_64(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out_q,
                                 float* __restrict__ out_sc, int M, int K) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int k64 = K >> 6;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
    uint8_t* qr = out_q + static_cast<size_t>(row) * K;
    float* sr = out_sc + static_cast<size_t>(row) * k64;
    const int q = threadIdx.x & 7; // 8 threads per 64-group (8 elements/thread)
    for (int grp = threadIdx.x >> 3; grp < k64; grp += blockDim.x >> 3) {
        const uint4 raw = *reinterpret_cast<const uint4*>(xr + grp * 64 + q * 8);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float f[8];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __bfloat1622float2(h[i]);
            f[2 * i] = v.x;
            f[2 * i + 1] = v.y;
            amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
        const float inv = 1.0f / sc;
        if (q == 0) sr[grp] = sc;
        uint2 packed;
        uint16_t* p16 = reinterpret_cast<uint16_t*>(&packed);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            p16[i] = static_cast<uint16_t>(
                __nv_cvt_float2_to_fp8x2(make_float2(f[2 * i] * inv, f[2 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3));
        }
        *reinterpret_cast<uint2*>(qr + grp * 64 + q * 8) = packed;
    }
}

// 3a. Persistent 2-bit SWAPPED cp.async Stage-1 GEMM + Per-Lane Top-2 for M <= 8 (SMEM-X, 5 CTAs/SM -> REG <= 96, STACK:0).
extern "C" __global__ void __launch_bounds__(128, 5)
    tf_q35d_head2bit_stage1_m8(const uint8_t* __restrict__ x_q, const float* __restrict__ x_sc64,
                               const uint4* __restrict__ planes, const uint2* __restrict__ scales_g,
                               const float* __restrict__ rs_all,
                               float* __restrict__ out_v, uint32_t* __restrict__ out_i,
                               int M, int K, int first_blocks, int tail_blocks, int tail_block0, int vocab_limit) {
    thor_dhead2::stage1_swap_impl<1, true>(x_q, x_sc64, planes, scales_g, rs_all, out_v, out_i, M, K, first_blocks,
                                           tail_blocks, tail_block0, vocab_limit);
}

// 3b. Persistent 2-bit SWAPPED cp.async Stage-1 GEMM + Per-Lane Top-2 for 9 <= M <= 16 (L2-X, 3 CTAs/SM -> STACK:0).
extern "C" __global__ void __launch_bounds__(128, 3)
    tf_q35d_head2bit_stage1_m16(const uint8_t* __restrict__ x_q, const float* __restrict__ x_sc64,
                                const uint4* __restrict__ planes, const uint2* __restrict__ scales_g,
                                const float* __restrict__ rs_all,
                                float* __restrict__ out_v, uint32_t* __restrict__ out_i,
                                int M, int K, int first_blocks, int tail_blocks, int tail_block0, int vocab_limit) {
    thor_dhead2::stage1_swap_impl<2, false>(x_q, x_sc64, planes, scales_g, rs_all, out_v, out_i, M, K, first_blocks,
                                            tail_blocks, tail_block0, vocab_limit);
}

// 4. Stage-2 Global Top-64 Merge (warp-register bitonic) + Split-K=2 Exact Full-Precision BF16 Rescore + Top-K LP_WORDS.
// Grid: (M, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void __launch_bounds__(512)
    tf_q35d_head2bit_rescore(const __nv_bfloat16* __restrict__ x, int K,
                             const unsigned char* __restrict__ bf16_head, float head_scale,
                             const float* __restrict__ part_v, const uint32_t* __restrict__ part_i,
                             int n_parts, int topk, uint32_t* __restrict__ out_words) {
    using namespace thor_dhead2;
    constexpr int CAP = kRescoreCap; // 64
    constexpr int SK = 2;            // 16 warps / (64 / 8) = 2 split-K warps per 8-col group
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    __shared__ uint32_t sx_row[1024]; // K <= 2048 bf16 -> 4 KB
    __shared__ float sk_acc[SK][CAP];

    const uint32_t* xr = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(row) * K);
    for (int i = tid; i < (K >> 1); i += 512) sx_row[i] = xr[i];

    const float* pv = part_v + static_cast<size_t>(row) * n_parts;
    const uint32_t* pi = part_i + static_cast<size_t>(row) * n_parts;

    // Per-thread top-2 across stride 512 (zero warp shuffles/ballots!)
    float v0 = -CUDART_INF_F, v1 = -CUDART_INF_F;
    uint32_t i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu;
    for (int idx = tid; idx < n_parts; idx += 512) {
        push_top2(v0, i0, v1, i1, pv[idx], pi[idx]);
    }
    warp_bitonic32(v0, i0, lane, true);
    warp_bitonic32(v1, i1, lane, false);
    if (better_cand(v1, i1, v0, i0)) {
        v0 = v1;
        i0 = i1;
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v0, stride);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, i0, stride);
        const bool take_o = ((lane & stride) == 0) ? better_cand(ov, oi, v0, i0) : better_cand(v0, i0, ov, oi);
        if (take_o) {
            v0 = ov;
            i0 = oi;
        }
    }
    if (lane < 16) {
        sv[warp * 16 + lane] = v0;
        si[warp * 16 + lane] = i0;
    }
    __syncthreads();

    // 256-element bitonic sort with warp-local stages in registers (only 6 __syncthreads!)
    if (tid < 256) {
        float lv = sv[tid];
        uint32_t li = si[tid];
        warp_bitonic32(lv, li, lane, (tid & 32) == 0);
        sv[tid] = lv;
        si[tid] = li;
    }
    __syncthreads();
    for (int size = 64; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            if (tid < 256) {
                const int ixj = tid ^ stride;
                if (ixj > tid) {
                    const bool desc = ((tid & size) == 0);
                    const float va = sv[tid], vb = sv[ixj];
                    const uint32_t ia = si[tid], ib = si[ixj];
                    if (desc ? better_cand(vb, ib, va, ia) : better_cand(va, ia, vb, ib)) {
                        sv[tid] = vb;
                        si[tid] = ib;
                        sv[ixj] = va;
                        si[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
        if (tid < 256) {
            const bool desc = ((tid & size) == 0);
            float lv = sv[tid];
            uint32_t li = si[tid];
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, lv, stride);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, li, stride);
                const bool take_o = ((lane & stride) == 0)
                                        ? (desc ? better_cand(ov, oi, lv, li) : better_cand(lv, li, ov, oi))
                                        : (desc ? better_cand(lv, li, ov, oi) : better_cand(ov, oi, lv, li));
                if (take_o) {
                    lv = ov;
                    li = oi;
                }
            }
            sv[tid] = lv;
            si[tid] = li;
        }
        __syncthreads();
    }

    // Split-K=2 exact full-precision BF16 rescore of the top-64 candidates (16 warps -> 8 col-groups x 2 K-halves)
    const int cg = warp / SK;
    const int ks = warp % SK;
    const uint32_t my_col_u = si[cg * 8 + g];
    const int safe_col = (my_col_u != 0xFFFFFFFFu) ? static_cast<int>(my_col_u) : 0;
    float ev0, ev1;
    exact8_sk<SK>(sx_row, reinterpret_cast<const uint2*>(bf16_head), K, safe_col, lane, ks, ev0, ev1);
    if (lane < 4) {
        sk_acc[ks][cg * 8 + 2 * t] = ev0;
        sk_acc[ks][cg * 8 + 2 * t + 1] = ev1;
    }
    __syncthreads();
    if (tid < CAP) {
        const float sum = sk_acc[0][tid] + sk_acc[1][tid];
        sv[tid] = (si[tid] != 0xFFFFFFFFu) ? __bfloat162float(__float2bfloat16_rn(sum * head_scale)) : -CUDART_INF_F;
    }
    __syncthreads();

    // 64-element warp-local bitonic sort descending by exact rescored BF16 logits (only 2 __syncthreads!)
    if (tid < 64) {
        float lv = sv[tid];
        uint32_t li = si[tid];
        warp_bitonic32(lv, li, lane, tid < 32);
        sv[tid] = lv;
        si[tid] = li;
    }
    __syncthreads();
    if (tid < 32) {
        const float va = sv[tid], vb = sv[tid + 32];
        const uint32_t ia = si[tid], ib = si[tid + 32];
        if (better_cand(vb, ib, va, ia)) {
            sv[tid] = vb;
            si[tid] = ib;
            sv[tid + 32] = va;
            si[tid + 32] = ia;
        }
    }
    __syncthreads();
    if (tid < 32) {
        float lv = sv[tid];
        uint32_t li = si[tid];
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, lv, stride);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, li, stride);
            const bool take_o = ((lane & stride) == 0) ? better_cand(ov, oi, lv, li) : better_cand(lv, li, ov, oi);
            if (take_o) {
                lv = ov;
                li = oi;
            }
        }
        sv[tid] = lv;
        si[tid] = li;
    }
    __syncthreads();

    uint32_t* out = out_words + static_cast<size_t>(row) * kLpWords;
    if (tid == 0) {
        out[0] = 0u;
        out[1] = 0u;
        out[2 + 2 * kLpTop] = 0u;
    }
    if (tid < topk) {
        out[2 + tid] = si[tid];
        out[2 + kLpTop + tid] = __float_as_uint(sv[tid]);
    }
}

struct DraftSelectRule {
    uint64_t seed;
    uint64_t pos0;
    float inv_t;
    uint32_t sampled;
};

// 5. GPU Chain Selector (replaces host draft_tree.chain + 254 MB host codebook cache misses).
extern "C" __global__ void __launch_bounds__(128)
    tf_q35d_select_chain(const uint32_t* __restrict__ ids, const uint32_t* __restrict__ words,
                         const __nv_bfloat16* __restrict__ hp,
                         const __nv_bfloat16* __restrict__ pred_cb, const __nv_bfloat16* __restrict__ succ_cb,
                         const DraftSelectRule* __restrict__ rules, uint32_t* __restrict__ out_held,
                         int block_rows, int topk, int rank) {
    using namespace thor_dhead2;
    const int stream = blockIdx.x;
    const int tid = threadIdx.x;
    const int rows = block_rows - 1;
    const DraftSelectRule rl = rules[stream];

    __shared__ float hp_pred[256];
    __shared__ float cand_scores[kLpTop];
    __shared__ uint32_t cand_ids[kLpTop];
    __shared__ uint32_t cur_pred;

    if (tid == 0) cur_pred = ids[stream * block_rows];
    __syncthreads();

    const int cand = tid >> 3;
    const int sl = tid & 7;

    for (int r = 0; r < rows; ++r) {
        const uint32_t pred = cur_pred;
        const int row_idx = stream * rows + r;
        const __nv_bfloat16* pr = pred_cb + static_cast<size_t>(pred) * rank;
        const __nv_bfloat16* hr = hp + static_cast<size_t>(row_idx) * rank;
        for (int k = tid; k < rank; k += 128) {
            hp_pred[k] = __bfloat162float(pr[k]) * __bfloat162float(hr[k]);
        }
        __syncthreads();

        const uint32_t* wr = words + static_cast<size_t>(row_idx) * kLpWords;
        for (int j = cand; j < topk; j += 16) {
            const uint32_t cid = wr[2 + j];
            if (cid == 0xFFFFFFFFu) {
                if (sl == 0) {
                    cand_scores[j] = -CUDART_INF_F;
                    cand_ids[j] = 0u;
                }
                continue;
            }
            const float unary = __uint_as_float(wr[2 + kLpTop + j]);
            const __nv_bfloat16* sr = succ_cb + static_cast<size_t>(cid) * rank;
            float acc = 0.0f;
            for (int k = sl * 8; k < rank; k += 64) {
                const uint4 raw = *reinterpret_cast<const uint4*>(sr + k);
                const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(h[i]);
                    acc = fmaf(hp_pred[k + 2 * i], f.x, acc);
                    acc = fmaf(hp_pred[k + 2 * i + 1], f.y, acc);
                }
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 4);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            if (sl == 0) {
                float sc = unary + acc;
                if (rl.sampled) {
                    const float u = fminf(uniform24(rl.seed, rl.pos0 + static_cast<uint64_t>(r), cid),
                                          __uint_as_float(0x3F7FFFFFu));
                    sc = static_cast<float>(static_cast<double>(sc) * static_cast<double>(rl.inv_t) +
                                            0.7 * (-log(-log(static_cast<double>(u)))));
                }
                cand_scores[j] = sc;
                cand_ids[j] = cid;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float best = -CUDART_INF_F;
            int pick = 0;
            for (int j = 0; j < topk; ++j) {
                if (cand_scores[j] > best) {
                    best = cand_scores[j];
                    pick = j;
                }
            }
            const uint32_t tok = cand_ids[pick];
            out_held[row_idx] = tok;
            cur_pred = tok;
        }
        __syncthreads();
    }
}

struct AbsorbDevArgs {
    uint64_t tap_ring;
    uint64_t ctx_ring;
    int64_t start;
    int32_t has_rows;
    int32_t _pad;
    int32_t rows[16];
};

// 6a. Device-arg vectorized tap gather (replaces cuGraphExecKernelNodeSetParams_v2 on gather_taps/gather_rows).
extern "C" __global__ void __launch_bounds__(256)
    tf_q35d_gather_dev(const AbsorbDevArgs* __restrict__ args, int R, int width, __nv_bfloat16* __restrict__ OUT) {
    const int64_t row = args->start + (args->has_rows ? static_cast<int64_t>(args->rows[blockIdx.x]) : static_cast<int64_t>(blockIdx.x));
    const __nv_bfloat16* ring = reinterpret_cast<const __nv_bfloat16*>(args->tap_ring);
    const __nv_bfloat16* src = ring + static_cast<size_t>(row % R) * width;
    __nv_bfloat16* dst = OUT + static_cast<size_t>(blockIdx.x) * width;
    const int n4 = width >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
}

// 6b. Device-arg norm+RoPE matching qwen35_draft.cu::tf_q35d_norm_rope bit-for-bit without graph node updates.
extern "C" __global__ void __launch_bounds__(32)
    tf_q35d_norm_rope_dev(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
                          __nv_bfloat16* __restrict__ OUT, int heads, int stride,
                          const AbsorbDevArgs* __restrict__ args, float eps, float theta) {
    constexpr int HD = 128;
    const int head = blockIdx.x % heads;
    const size_t m = blockIdx.x / heads;
    const int t = threadIdx.x;
    const __nv_bfloat16* x = X + m * stride + head * HD;
    float v[4], acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(x[4 * t + i]);
        acc += v[i] * v[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    const float inv = rsqrtf(acc / static_cast<float>(HD) + eps);
    float n[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float s0 = __bfloat162float(__float2bfloat16_rn(v[i] * inv));
        n[i] = __bfloat162float(__float2bfloat16_rn(s0 * __bfloat162float(W[4 * t + i])));
    }
    const float pos = static_cast<float>(args->start + static_cast<int64_t>(m));
    __nv_bfloat16* out = OUT + (m * heads + head) * HD;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = 4 * t + i;
        const float partner = __shfl_xor_sync(0xffffffffu, n[i], 16);
        const int j = d < HD / 2 ? d : d - HD / 2;
        const float angle = pos * powf(theta, -static_cast<float>(j) / static_cast<float>(HD / 2));
        float sn, cs;
        sincosf(angle, &sn, &cs);
        out[d] = __float2bfloat16_rn(d < HD / 2 ? n[i] * cs - partner * sn : n[i] * cs + partner * sn);
    }
}

// 6c. Device-arg vectorized ring_put (replaces 5x cuGraphExecKernelNodeSetParams_v2 on ring_put).
extern "C" __global__ void __launch_bounds__(256)
    tf_q35d_ring_put_dev(const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
                         const AbsorbDevArgs* __restrict__ args, int layer, int width, int W) {
    const int i = blockIdx.x;
    const size_t slot = static_cast<size_t>((args->start + i) % W);
    const size_t plane_elems = static_cast<size_t>(W) * width;
    __nv_bfloat16* rk = reinterpret_cast<__nv_bfloat16*>(args->ctx_ring) + static_cast<size_t>(layer) * 2 * plane_elems;
    __nv_bfloat16* rv = rk + plane_elems;
    const int n4 = width >> 3;
    const uint4* ks4 = reinterpret_cast<const uint4*>(K + static_cast<size_t>(i) * width);
    const uint4* vs4 = reinterpret_cast<const uint4*>(V + static_cast<size_t>(i) * width);
    uint4* kd4 = reinterpret_cast<uint4*>(rk + slot * width);
    uint4* vd4 = reinterpret_cast<uint4*>(rv + slot * width);
    for (int c = threadIdx.x; c < n4; c += blockDim.x) {
        kd4[c] = ks4[c];
        vd4[c] = vs4[c];
    }
}
