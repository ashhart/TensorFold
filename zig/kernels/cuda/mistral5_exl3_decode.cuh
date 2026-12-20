// SPDX-License-Identifier: Apache-2.0 | NemoChonk-Flash-422B (Mistral 5) EXL3 non-gated latent-1536 decode templates.
#pragma once

namespace tf_ml5_exl3 {

constexpr int W = 4;  // 4 warps = 128 threads per CTA

__device__ __forceinline__ uint4 ldg_v4(const uint32_t* p) {
    return tf_common::ld_nc_evict_first(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint32_t ldg_pair(const half* x, bool ok) {
    uint32_t v = 0u;
    if (ok) v = tf_common::ld_nc_evict_last32(x);
    return v;
}

template <int K2, int NT>
struct LdStep {
    static constexpr int TW = Fmt<K2>::TW;           // 4 * K2 uint32 words per 16x16 tile
    static constexpr int LW = Fmt<K2>::LW;           // words per lane per tile (1 for K2 <= 8, 2 for 9..16)
    static constexpr int WORDS = NT * TW;            // contiguous words for one warp k-step across NT N-tiles
    static constexpr int NV = (WORDS + 127) / 128;   // 16-byte loads per lane per step
};

// One warp's k-tiles [kt0, kt0 + nkt) with software-pipelined weight + activation ring (depth PD).
template <int CB, int K2, int NT, int PD>
__device__ __forceinline__ void ld_tiles(const uint32_t* __restrict__ T, int NTILES, int kt0, int nkt, int nt0,
                                         const half* __restrict__ X, int K, const int* rows_sh, uint32_t* stage,
                                         int lane, float (&acc)[NT][2][4]) {
    using S = LdStep<K2, NT>;
    const int g = lane >> 2, t = lane & 3;
    const size_t kstride = (size_t)NTILES * S::TW;
    const uint32_t* tp = T + ((size_t)kt0 * NTILES + nt0) * S::TW;

    uint4 ring[PD][S::NV];
    auto issue_w = [&](int d, int s) {
        const uint32_t* src = tp + (size_t)s * kstride;
#pragma unroll
        for (int v = 0; v < S::NV; ++v) {
            const int off = 128 * v + 4 * lane;
            if (off < S::WORDS) ring[d][v] = ldg_v4(src + off);
        }
    };
#pragma unroll
    for (int d = 0; d < PD; ++d) {
        if (d < nkt) issue_w(d, d);
    }

    __syncthreads();  // rows_sh ready
    const int r0 = rows_sh[g], r1 = rows_sh[g + 8];
    const half* x0 = X + (size_t)(r0 < 0 ? 0 : r0) * K + 2 * t;
    const half* x1 = X + (size_t)(r1 < 0 ? 0 : r1) * K + 2 * t;

    uint32_t a_ring[PD][4];
    auto issue_a = [&](int d, int s) {
        const int k = (kt0 + s) * 16;
        a_ring[d][0] = ldg_pair(x0 + k, r0 >= 0);
        a_ring[d][1] = ldg_pair(x1 + k, r1 >= 0);
        a_ring[d][2] = ldg_pair(x0 + k + 8, r0 >= 0);
        a_ring[d][3] = ldg_pair(x1 + k + 8, r1 >= 0);
    };
#pragma unroll
    for (int d = 0; d < PD; ++d) {
        if (d < nkt) issue_a(d, d);
    }

    const LaneMap<K2> map(lane);
    for (int kb = 0; kb < nkt; kb += PD) {
#pragma unroll
        for (int d = 0; d < PD; ++d) {
            const int s = kb + d;
            if (s >= nkt) break;
            const bool more = s + PD < nkt;
            __syncwarp();
#pragma unroll
            for (int v = 0; v < S::NV; ++v) {
                const int off = 128 * v + 4 * lane;
                if (off < S::WORDS) *reinterpret_cast<uint4*>(stage + off) = ring[d][v];
            }
            if (more) issue_w(d, s + PD);
            __syncwarp();
            uint32_t w[NT][S::LW];
#pragma unroll
            for (int i = 0; i < NT; ++i)
#pragma unroll
                for (int l = 0; l < S::LW; ++l)
                    w[i][l] = (S::TW % 32 == 0 || l * 32 + lane < S::TW) ? stage[i * S::TW + l * 32 + lane] : 0u;
            uint32_t a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) a[j] = a_ring[d][j];
            if (more) issue_a(d, s + PD);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                uint32_t b0[2], b1[2];
                decode_tile<CB, K2>(w[i], map, lane, b0, b1);
                mma16816(acc[i][0], a, b0);
                mma16816(acc[i][1], a, b1);
            }
        }
    }
    __syncwarp();
}

// Dispatch across mixed per-expert half-bit widths K2 in [LO, HI]; K2 == 0 or T == nullptr skips cleanly (zero output).
template <int CB, int NT, int PD, int LO, int HI>
__device__ __forceinline__ void dispatch_k2_tiles(int k2, const uint32_t* __restrict__ T, int NTILES, int kt0, int nkt,
                                                  int nt0, const half* __restrict__ X, int K, const int* rows_sh,
                                                  uint32_t* stage, int lane, float (&acc)[NT][2][4]) {
    if (k2 == 0 || T == nullptr) {
        __syncthreads();  // match ld_tiles barrier for rows_sh
        return;
    }
    switch (k2) {
#define ML5_LD_CASE(K2_)                                                                             \
    case K2_:                                                                                        \
        if constexpr (K2_ >= LO && K2_ <= HI)                                                        \
            ld_tiles<CB, K2_, NT, PD>(T, NTILES, kt0, nkt, nt0, X, K, rows_sh, stage, lane, acc);   \
        else                                                                                         \
            __trap();                                                                                \
        break;
        ML5_LD_CASE(2)
        ML5_LD_CASE(3)
        ML5_LD_CASE(4)
        ML5_LD_CASE(5)
        ML5_LD_CASE(6)
        ML5_LD_CASE(7)
        ML5_LD_CASE(8)
        ML5_LD_CASE(9)
        ML5_LD_CASE(10)
        ML5_LD_CASE(11)
        ML5_LD_CASE(12)
#undef ML5_LD_CASE
        default:
            __trap();
    }
}

// Non-gated grouped decode body: MODE == 0: unfused split-K GEMV -> writes Z[split, p, n] (works for any SK >= 1, an...
template <int CB, int NT, int PD, int LO, int HI, int MODE>
__device__ __forceinline__ void decode_body(const DecodeArgs& a, const DecodeEpiArgs& epi) {
    static_assert(MODE == 0 || NT == 8, "fused epilogue modes require NT == 8 (128 columns = 1 Hadamard block)");
    const int u = blockIdx.x;
    const int MT = (a.maxm + 15) / 16;
    const int mtile = blockIdx.z % MT;
    const int split = blockIdx.z / MT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    const int cnt = __ldcg(a.ucount);
    const int e = __ldcg(a.uids + u);
    const int m = mtile * 16 + threadIdx.x;
    const int code = (threadIdx.x < 16 && m < a.maxm) ? __ldcg(a.members + (size_t)u * a.maxm + m) : -1;
    const int first = __ldcg(a.members + (size_t)u * a.maxm + mtile * 16);
    if (u >= cnt || first < 0) return;

    __shared__ int rows_sh[16];
    __shared__ int last_sh[16];
    __shared__ __align__(16) float red[W][16][NT * 16];
    if (threadIdx.x < 16) rows_sh[threadIdx.x] = code >= 0 ? (code >> 5) * a.slots + (code & 31) : -1;

    const uint32_t* T = reinterpret_cast<const uint32_t*>(a.tp[e]);
    const int k2 = a.k2[e];
    const int KT = a.k >> 4, NTILES = a.n >> 4;
    const int per_split = KT / a.sk;
    const int per_warp = per_split / W;
    const int kt0 = split * per_split + warp * per_warp;
    const int nt0 = blockIdx.y * NT;
    uint32_t* stage = reinterpret_cast<uint32_t*>(&red[warp][0][0]);

    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

    dispatch_k2_tiles<CB, NT, PD, LO, HI>(k2, T, NTILES, kt0, per_warp, nt0, a.x, a.k, rows_sh, stage, lane, acc);

    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            red[warp][g][col] = acc[i][h][0];
            red[warp][g][col + 1] = acc[i][h][1];
            red[warp][g + 8][col] = acc[i][h][2];
            red[warp][g + 8][col + 1] = acc[i][h][3];
        }
    __syncthreads();

    if constexpr (MODE == 0) {
        for (int idx = threadIdx.x; idx < 16 * NT * 16; idx += W * 32) {
            const int row = idx / (NT * 16), col = idx % (NT * 16);
            const int r = rows_sh[row];
            if (r < 0) continue;
            float s = red[0][row][col];
#pragma unroll
            for (int w = 1; w < W; ++w) s += red[w][row][col];
            a.z[((size_t)split * a.p + r) * a.n + nt0 * 16 + col] = s;
        }
    } else if constexpr (MODE == 1) {
        // Fused SK == 1 w1 epilogue: zero Z global memory round-trip!
        const int n0 = blockIdx.y * 128 + 4 * lane;
        for (int row = warp; row < 16; row += W) {
            const int p = rows_sh[row];
            if (p < 0) continue;
            const int ep = epi.pick[p];
            if (ep < 0 || ep >= a.experts) continue;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = red[0][row][4 * lane + j];
#pragma unroll
                for (int w = 1; w < W; ++w) s += red[w][row][4 * lane + j];
                v[j] = s;
            }
            fwht128(v, lane);
            const size_t ecol = (size_t)ep * a.n + n0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float xval = v[j] * HAD_SCALE * __half2float(epi.svh[ecol + j]);
                const float act = clamped_relu2(xval, epi.clamp_scale, epi.inv_clamp_scale, epi.act_mode);
                v[j] = act * __half2float(epi.suh_next[ecol + j]);
            }
            fwht128(v, lane);
            half2* o = reinterpret_cast<half2*>(epi.xd_out + (size_t)p * a.n + n0);
            o[0] = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
            o[1] = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
        }
    } else {
        // MODE == 2: Fused SK == 1 w2 epilogue + atomic-ticket combine into out_latent [rows, 1536].
        const int n0 = blockIdx.y * 128 + 4 * lane;
        for (int row = warp; row < 16; row += W) {
            const int p = rows_sh[row];
            if (p < 0) continue;
            const int ep = epi.pick[p];
            if (ep < 0 || ep >= a.experts) continue;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = red[0][row][4 * lane + j];
#pragma unroll
                for (int w = 1; w < W; ++w) s += red[w][row][4 * lane + j];
                v[j] = s;
            }
            fwht128(v, lane);
            const size_t ecol = (size_t)ep * a.n + n0;
            float4 o;
            o.x = v[0] * HAD_SCALE * __half2float(epi.svh[ecol + 0]);
            o.y = v[1] * HAD_SCALE * __half2float(epi.svh[ecol + 1]);
            o.z = v[2] * HAD_SCALE * __half2float(epi.svh[ecol + 2]);
            o.w = v[3] * HAD_SCALE * __half2float(epi.svh[ecol + 3]);
            *reinterpret_cast<float4*>(epi.y_out + (size_t)p * a.n + n0) = o;
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x < 16) {
            int last = 0;
            const int p = rows_sh[threadIdx.x];
            if (p >= 0 && epi.pick[p] >= 0 && epi.pick[p] < a.experts) {
                const int r = p / a.slots;
                int live = 0;
                for (int q = 0; q < a.slots; ++q) {
                    const int eq = epi.pick[r * a.slots + q];
                    live += (eq >= 0 && eq < a.experts);
                }
                int* tk = epi.ticket + (size_t)r * gridDim.y + blockIdx.y;
                last = atomicAdd(tk, 1) == live - 1;
                if (last) *tk = 0;
            }
            last_sh[threadIdx.x] = last;
        }
        __syncthreads();
        bool fenced = false;
        const int d = blockIdx.y * 128 + threadIdx.x;
        for (int i = 0; i < 16; ++i) {
            if (!last_sh[i]) continue;
            if (!fenced) {
                __threadfence();
                fenced = true;
            }
            const int r = rows_sh[i] / a.slots;
            float acc1 = 0.0f;
            for (int q = 0; q < a.slots; ++q) {
                const int eq = epi.pick[r * a.slots + q];
                if (eq >= 0 && eq < a.experts) {
                    acc1 = fmaf(epi.wts[r * a.slots + q], __ldcg(epi.y_out + ((size_t)r * a.slots + q) * a.n + d), acc1);
                }
            }
            if (epi.out_dtype == 1) {
                store_out(reinterpret_cast<__nv_bfloat16*>(epi.combined_out) + (size_t)r * a.n + d, acc1);
            } else {
                store_out(reinterpret_cast<float*>(epi.combined_out) + (size_t)r * a.n + d, acc1);
            }
        }
    }
}

}  // namespace tf_ml5_exl3

