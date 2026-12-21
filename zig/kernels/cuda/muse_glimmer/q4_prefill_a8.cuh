// W4A8 prompt GEMM for the muse_glimmer native fractional_q4 mma repack (q4.cu): int8
// activations against the K-major nibble tiles, on the s8 m16n8k32. Same tile geometry as
// tf_mg_q4_gemm_mma_m64 (BM=64 x BN=64, 4 warps, warp = 16 output cols x all 64 rows, 2-stage
// cp.async x pipeline); weights stay in registers, one uint4 a lane a half a tile, as in the
// bf16 kernel. The s8 B fragments need a neighbouring lane's word (the repack shuffles nibble
// pairs for the f16 mma's lane mapping), fetched with one shfl a word; nibbles expand to s8
// bytes with two prmt each (raw nibbles 0..15 are positive s8, no re-centering needed).
//
// Math per 64-k group: w = (v + off) * sc with v the raw nibble 0..15 and sc/off the 256-group's
// f16 pair; x is int8 per 64-group (a = amax/127, x ~= xq * a). The mma's integer dot over a
// k32 step is I = sum(v * xq), exact in int32; the 0x4B400000-preset accumulator recovers
// I * a in one fma (the w4a8_prefill trick), and the epilogue adds
//   sc * a * sum(v * xq) + sc * off * sum_x
// once per group (sum_x the fp32 sum of x from the quantizer).
// Activations are quantized in NATURAL k order (the slot order tf_w4a8_quantize emits serves
// qmm_prefill's tile layout; the muse_glimmer repack is natural, so the quantizer is too).
#pragma once

#include "muse_glimmer/q4_common.cuh"
#include "../common/qmm_frag.cuh"
#include "../w4a8_normalize.h"

namespace mg_q4 {

// Rows of x as int8 in natural k order, a scale (amax/127) and the fp32 sum of x per
// 64-input group: a warp a group. Same contract as tf_w4a8::quantize_rows_body minus the
// slot permutation.
extern "C" __global__ void __launch_bounds__(128)
tf_mg_q4_quantize_a8(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ xq,
                     float* __restrict__ xa, float* __restrict__ xs,
                     int M, int K, unsigned* __restrict__ exceptional) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x & 31;
    const int g = static_cast<int>(blockIdx.y) * 4 + (threadIdx.x >> 5);
    if (g * 64 >= K) return;
    const __nv_bfloat16* src = x + static_cast<int64_t>(row) * K + g * 64;
    const float v0 = __bfloat162float(src[2 * lane]);
    const float v1 = __bfloat162float(src[2 * lane + 1]);
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    float sum = v0 + v1;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float a = amax > 0.0f ? amax / 127.0f : 1.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 1.0f;
    if (__any_sync(0xffffffffu, !isfinite(a) || !isfinite(sum))) {
        if (lane == 0) atomicOr(exceptional, 1u);
        return;
    }
    const float n0f = tf_w4a8_normalized(v0, amax, inv);
    const float n1f = tf_w4a8_normalized(v1, amax, inv);
    int q0 = max(-127, min(127, __float2int_rn(n0f)));
    int q1 = max(-127, min(127, __float2int_rn(n1f)));
    uint8_t* dst = xq + static_cast<int64_t>(row) * K + g * 64;
    dst[2 * lane] = static_cast<uint8_t>(q0 & 0xFF);
    dst[2 * lane + 1] = static_cast<uint8_t>(q1 & 0xFF);
    if (lane == 0) {
        const int64_t gi = static_cast<int64_t>(row) * (K / 64) + g;
        xa[gi] = a;
        xs[gi] = sum;
    }
}

__device__ __forceinline__ uint32_t a8_word_of(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// Expand a word's byte pairs y and y+2 into bytes: {lo(y), lo(y+2), hi(y), hi(y+2)}.
__device__ __forceinline__ uint32_t a8_nib_word(uint32_t w, int y) {
    const uint32_t t0 = (w >> (8 * y)) & 0x000F000Fu;
    const uint32_t t1 = (w >> (8 * y + 4)) & 0x000F000Fu;
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(r) : "r"(t0), "r"(t1));
    return r;
}

// The s8 B fragments for one k32 step: lane (col c, t) needs k{4t..4t+3} (b0) and
// k{16+4t..16+4t+3} (b1) of col c; the pairs live in repack lanes La = 4c + 2*(t&1) and Lb.
__device__ __forceinline__ void a8_b_words(uint32_t wa, uint32_t wb, int y, uint32_t& b0, uint32_t& b1) {
    const uint32_t ea = a8_nib_word(wa, y), eb = a8_nib_word(wb, y);
    asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(b0) : "r"(ea), "r"(eb));  // {wa.lo, wa.lo2, wb.lo, wb.lo2}
    asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(b1) : "r"(ea), "r"(eb));  // {wa.hi, wa.hi2, wb.hi, wb.hi2}
}

__device__ __forceinline__ void a8_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void a8_so_decode(uint32_t so, float& sc, float& off) {
    sc = __half2float(__ushort_as_half(static_cast<uint16_t>(so & 0xFFFFu)));
    off = __half2float(__ushort_as_half(static_cast<uint16_t>(so >> 16)));
}

// K must be a multiple of 256 (the repack's group size); N is padded to 8 by the repack, and
// columns at or past N contribute zero (the repack and so loads zero them). Out is bf16.
extern "C" __global__ void __launch_bounds__(128)
tf_mg_q4_gemm_mma_m64_a8(const uint8_t* __restrict__ xq, const float* __restrict__ xa,
                         const float* __restrict__ xs,
                         const uint32_t* __restrict__ w_mma, const uint32_t* __restrict__ w_so,
                         __nv_bfloat16* __restrict__ out, int M, int N, int K) {
    __shared__ uint8_t s_x[2][64][64];
    __shared__ float s_xa[2][64], s_xs[2][64];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g4 = lane >> 2, t = lane & 3;
    const int m_base = static_cast<int>(blockIdx.x) * 64;
    const int n_tile0 = static_cast<int>(blockIdx.y) * 8 + warp * 2;
    const int n_tile1 = n_tile0 + 1;
    const int n0 = n_tile0 * 8, n1 = n_tile1 * 8;
    const int n_tiles = (N + 7) >> 3;
    const int KG = K >> 6;
    const uint4* w_v4 = reinterpret_cast<const uint4*>(w_mma);
    // The s8 B fragment's k{4t..4t+3} pairs live in repack lanes (4c + 2*(t&1)) and +1.
    const int La = g4 * 4 + (t & 1) * 2;
    const int Lb = La + 1;
    const int yb = t >> 1;  // word byte holding k{4t, 4t+1} (b1's pairs are at yb + 2)

    float acc[4][2][4] = {};

    auto stage_x = [&](int st, int g64) {
        const int c16 = tid & 3, rr = tid >> 2;
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r = rr + 32 * ri;
            const int gr = m_base + r;
            tf_common::cp16z(&s_x[st][r][(c16 ^ (r & 3)) * 16],
                             xq + static_cast<int64_t>(min(gr, M - 1)) * K + g64 * 64 + c16 * 16, gr < M);
        }
        for (int r = tid; r < 64; r += 128) {
            const int gr = m_base + r;
            const bool ok = gr < M;
            const int64_t gi = static_cast<int64_t>(min(gr, M - 1)) * KG + g64;
            s_xa[st][r] = ok ? xa[gi] : 0.0f;
            s_xs[st][r] = ok ? xs[gi] : 0.0f;
        }
        tf_common::cp_commit();
    };
    auto load_w = [&](uint4& w0, uint4& w1, int grp, int h) {
        const int64_t gb = static_cast<int64_t>(grp) * n_tiles;
        w0 = (n0 < N) ? __ldg(w_v4 + (gb + n_tile0) * 64 + h * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
        w1 = (n1 < N) ? __ldg(w_v4 + (gb + n_tile1) * 64 + h * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_so = [&](uint32_t& s00, uint32_t& s01, uint32_t& s10, uint32_t& s11, int grp) {
        const int64_t gb = static_cast<int64_t>(grp) * n_tiles;
        s00 = (n0 + 2 * t < N) ? __ldg(w_so + (gb + n_tile0) * 8 + 2 * t) : 0u;
        s01 = (n0 + 2 * t + 1 < N) ? __ldg(w_so + (gb + n_tile0) * 8 + 2 * t + 1) : 0u;
        s10 = (n1 + 2 * t < N) ? __ldg(w_so + (gb + n_tile1) * 8 + 2 * t) : 0u;
        s11 = (n1 + 2 * t + 1 < N) ? __ldg(w_so + (gb + n_tile1) * 8 + 2 * t + 1) : 0u;
    };

    uint4 w0_c, w1_c;
    uint32_t so00, so01, so10, so11;
    load_w(w0_c, w1_c, 0, 0);
    load_so(so00, so01, so10, so11, 0);
    stage_x(0, 0);
    tf_common::cp_wait<0>();
    __syncthreads();

    for (int ci = 0; ci < KG; ++ci) {
        uint4 w0_n = w0_c, w1_n = w1_c;
        uint32_t so00_n = so00, so01_n = so01, so10_n = so10, so11_n = so11;
        if (ci + 1 < KG) stage_x((ci + 1) & 1, ci + 1);
        if ((ci & 1) == 1 && ci + 1 < KG) {
            const int ngrp = (ci + 1) >> 2, nhalf = ((ci + 1) >> 1) & 1;
            load_w(w0_n, w1_n, ngrp, nhalf);
            if (nhalf == 0) load_so(so00_n, so01_n, so10_n, so11_n, ngrp);
        }
        const int st = ci & 1;
        float sc0, off0, sc1, off1, sc2, off2, sc3, off3;
        a8_so_decode(so00, sc0, off0);
        a8_so_decode(so01, sc1, off1);
        a8_so_decode(so10, sc2, off2);
        a8_so_decode(so11, sc3, off3);
        for (int kt = 0; kt < 2; ++kt) {
            const int sg = (ci & 3) * 2 + kt;  // k32 index within the 256-group
            const int wsel = sg & 3;           // word within the half's uint4
            const uint32_t wa0 = __shfl_sync(0xffffffffu, a8_word_of(w0_c, wsel), La);
            const uint32_t wb0 = __shfl_sync(0xffffffffu, a8_word_of(w0_c, wsel), Lb);
            const uint32_t wa1 = __shfl_sync(0xffffffffu, a8_word_of(w1_c, wsel), La);
            const uint32_t wb1 = __shfl_sync(0xffffffffu, a8_word_of(w1_c, wsel), Lb);
            uint32_t b00, b01, b10, b11;
            a8_b_words(wa0, wb0, yb, b00, b01);
            a8_b_words(wa1, wb1, yb, b10, b11);
#pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const int ldm_r = tm * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kt * 2 + (lane >> 4);
                uint32_t a[4];
                qmm_frag::ldmatrix4(a, tf_common::smem(&s_x[st][ldm_r][(ch ^ (ldm_r & 3)) * 16]));
                int ia[4] = {0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000};
                int ib[4] = {0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000};
                if (n0 < N) a8_mma(ia, a, b00, b01);
                if (n1 < N) a8_mma(ib, a, b10, b11);
                const int base_r = tm * 16 + g4;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = base_r + 8 * h;
                    const float ra = s_xa[st][r];
                    const float rc = -12582912.0f * ra;
                    acc[tm][0][2 * h] = fmaf(sc0, fmaf(__int_as_float(ia[2 * h]), ra, rc), acc[tm][0][2 * h]);
                    acc[tm][0][2 * h + 1] = fmaf(sc1, fmaf(__int_as_float(ia[2 * h + 1]), ra, rc), acc[tm][0][2 * h + 1]);
                    acc[tm][1][2 * h] = fmaf(sc2, fmaf(__int_as_float(ib[2 * h]), ra, rc), acc[tm][1][2 * h]);
                    acc[tm][1][2 * h + 1] = fmaf(sc3, fmaf(__int_as_float(ib[2 * h + 1]), ra, rc), acc[tm][1][2 * h + 1]);
                }
            }
        }
        // The per-group offset correction applies once a 64-k group.
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = tm * 16 + g4 + 8 * h;
                const float rs = s_xs[st][r];
                acc[tm][0][2 * h] = fmaf(sc0 * off0, rs, acc[tm][0][2 * h]);
                acc[tm][0][2 * h + 1] = fmaf(sc1 * off1, rs, acc[tm][0][2 * h + 1]);
                acc[tm][1][2 * h] = fmaf(sc2 * off2, rs, acc[tm][1][2 * h]);
                acc[tm][1][2 * h + 1] = fmaf(sc3 * off3, rs, acc[tm][1][2 * h + 1]);
            }
        }
        w0_c = w0_n;
        w1_c = w1_n;
        so00 = so00_n;
        so01 = so01_n;
        so10 = so10_n;
        so11 = so11_n;
        if (ci + 1 < KG) {
            tf_common::cp_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = m_base + tm * 16 + g4 + 8 * h;
            if (row >= M) continue;
            const int ca = n0 + 2 * t, cb = n1 + 2 * t;
            if (ca < N) out[static_cast<int64_t>(row) * N + ca] = __float2bfloat16(acc[tm][0][2 * h]);
            if (ca + 1 < N) out[static_cast<int64_t>(row) * N + ca + 1] = __float2bfloat16(acc[tm][0][2 * h + 1]);
            if (cb < N) out[static_cast<int64_t>(row) * N + cb] = __float2bfloat16(acc[tm][1][2 * h]);
            if (cb + 1 < N) out[static_cast<int64_t>(row) * N + cb + 1] = __float2bfloat16(acc[tm][1][2 * h + 1]);
        }
    }
}

}  // namespace mg_q4
