// Nemotron Decision bidirectional BF16 attention: 64-key double-buffered tiles, prefill_attention order.
#pragma once

#include "prefill_attention.cuh"

namespace tf_nd16 {

using B = __nv_bfloat16;
using U = uint32_t;

// Block: 32 rows x 4 query heads of 1 key head; SEG (row0, rows, trunk0, trunk_rows), TILE (seg, row).
extern "C" __global__ __launch_bounds__(256) void tf_nd16_attn(
        const B* __restrict__ Q, const B* __restrict__ K, const B* __restrict__ V, B* __restrict__ O,
        const int4* __restrict__ SEG, const int2* __restrict__ TILE, float scale) {
    using namespace tf_prefill_attention;
    extern __shared__ uint4 buf[];
    constexpr int N = 64, T = 256;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, d = lane % 4;
    const int hk = blockIdx.y, h = hk * 4 + warp % 4;
    const int2 t = TILE[blockIdx.x];
    const int4 s = SEG[t.x];
    const int qr = t.y + warp / 4 * 16 + g;
    const int limit = s.w + s.y;
    const int tiles = (limit + N - 1) / N;
    // A single group loads both 16 KiB halves. The speculative last group only writes zeros.
    auto stage = [&](int it) {
        uint4* dst = buf + (it % 2) * 2 * N * 16;
#pragma unroll
        for (int i = tid; i < N * 16; i += T) {
            int r = i / 16, c = i % 16;
            int key = it * N + r;
            int row = key < s.w ? key + s.z : key - s.w + s.x;
            int64_t at = (key < limit ? (int64_t)row * 128 : 0) + hk * 16 + c;
            cp16z(dst + sw<128>(r, c), reinterpret_cast<const uint4*>(K) + at, key < limit);
            cp16z(dst + N * 16 + sw<128>(r, c), reinterpret_cast<const uint4*>(V) + at, key < limit);
        }
        tf_common::cp_commit();
    };
    stage(0);
    U q[8][4];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        int row = s.x + min(qr + z * 8, s.y - 1);
        const U* src = reinterpret_cast<const U*>(Q + ((int64_t)row * 32 + h) * 128);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k][z] = src[8 * k + d];
            q[k][2 + z] = src[8 * k + d + 4];
        }
    }
    float o[16][4] = {};
    float run[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    const int km = sw<128>(lane % 8 + lane / 16 * 8, lane / 8 % 2);
    const int vm = sw<128>(lane % 16, lane / 16);
#pragma unroll 2
    for (int it = 0; it < tiles; ++it) {
        // Publish the current buffer and retire all reads from the other buffer before reusing it.
        tf_common::cp_wait<0>();
        __syncthreads();
        stage(it + 1);
        float x[N / 8][4] = {};
        const uint4* kb = buf + (it % 2) * 2 * N * 16;
        const uint4* vb = kb + N * 16;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int n = 0; n < N / 8; n += 2) {
                U b[4];
                ldmatrix4(b, kb + (km ^ (k * 2)) + n * 128);
                mma(x[n], q[k], b[0], b[1]);
                mma(x[n + 1], q[k], b[2], b[3]);
            }
        }
        if (it * N + N > limit) {
#pragma unroll
            for (int n = 0; n < N / 8; ++n) {
                int key = it * N + n * 8 + d * 2;
                if (key >= limit) x[n][0] = x[n][2] = -INFINITY;
                if (key + 1 >= limit) x[n][1] = x[n][3] = -INFINITY;
            }
        }
        // Positive scale commutes with max. Preserve the 64-key fold and FP32 reduction tree.
        U p[N / 16][4];
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            int j = 2 * z;
            float m = -INFINITY;
#pragma unroll
            for (int n = 0; n < N / 8; ++n) m = fmaxf(m, fmaxf(x[n][j], x[n][j + 1]));
            m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
            m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
            const float tm = __fmul_rn(m, scale);
            const bool act = tm != -INFINITY;
            const float next = run_max(run[z], tm, act);
            const float a = run_factor(run[z], next, act);
            run[z] = next;
            float w[8];
#pragma unroll
            for (int n = 0; n < N / 8; ++n) {
                const float l = act ? texp(__fsub_rn(__fmul_rn(x[n][j], scale), next)) : 0.0f;
                const float r = act ? texp(__fsub_rn(__fmul_rn(x[n][j + 1], scale), next)) : 0.0f;
                w[n] = __fadd_rn(l, r);
                p[n / 2][(n % 2) * 2 + z] = pack(l, r);
            }
            sum[z] = __fmaf_rn(sum[z], a, rowsum(w));
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][j] *= a;
                o[n][j + 1] *= a;
            }
        }
#pragma unroll
        for (int k = 0; k < N / 16; ++k) {
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                U b[4];
                ldmatrix4t(b, vb + k * 256 + (vm ^ i));
                mma(o[i], p[k], b[0], b[1]);
                mma(o[i + 1], p[k], b[2], b[3]);
            }
        }
    }
    tf_common::cp_wait<0>();
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        if (qr + 8 * z < s.y) {
            B* out = O + ((int64_t)(s.x + qr + z * 8) * 32 + h) * 128;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                reinterpret_cast<U*>(out)[i * 4 + d] =
                    pack(tdiv(o[i][2 * z], sum[z]), tdiv(o[i][2 * z + 1], sum[z]));
        }
    }
}

}  // namespace tf_nd16
