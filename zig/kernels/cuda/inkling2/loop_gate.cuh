// Mini's gate halves on prompt rows (included by loop_math.cu): several rows a block share each weight load.
#pragma once

namespace ink2l {

constexpr int kDownRows = 4;  // prompt rows a gate-down block
constexpr int kUpRows = 8;    // rows a gate-up block

// Rows row0.. of a block: each row's norms, normalized halves and rank chains are the one-row block's, in order.
__device__ __forceinline__ void gateDownPrompt(const float* __restrict__ h, const float* __restrict__ m,
                                               const uint16_t* __restrict__ down, uint16_t* __restrict__ zeta,
                                               int c, float eps, int rows) {
    constexpr int kMaxC = 2304, kGroup = 8, R = kDownRows;
    __shared__ uint16_t normalized[R][2 * kMaxC];
    __shared__ float sh[R * kGroup * 32], inv[R][2];
    const int row0 = static_cast<int>(blockIdx.x) * R;
    float ss[2 * R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        ss[2 * r] = ss[2 * r + 1] = 0.0f;
        if (row0 + r >= rows) continue;
        const float *hr = h + static_cast<size_t>(row0 + r) * c, *mr = m + static_cast<size_t>(row0 + r) * c;
        for (int i = threadIdx.x; i < c; i += blockDim.x) {
            ss[2 * r] = __fmaf_rn(hr[i], hr[i], ss[2 * r]);
            ss[2 * r + 1] = __fmaf_rn(mr[i], mr[i], ss[2 * r + 1]);
        }
    }
    blockSums<2 * R>(ss, sh);
    if (threadIdx.x == 0)
        for (int r = 0; r < R; ++r) {
            inv[r][0] = rsqrtf(__fadd_rn(__fdiv_rn(ss[2 * r], static_cast<float>(c)), eps));
            inv[r][1] = rsqrtf(__fadd_rn(__fdiv_rn(ss[2 * r + 1], static_cast<float>(c)), eps));
        }
    __syncthreads();
    for (int r = 0; r < R && row0 + r < rows; ++r) {
        const float *hr = h + static_cast<size_t>(row0 + r) * c, *mr = m + static_cast<size_t>(row0 + r) * c;
        for (int i = threadIdx.x; i < c; i += blockDim.x) {
            normalized[r][i] = tobf(__fmul_rn(hr[i], inv[r][0]));
            normalized[r][c + i] = tobf(__fmul_rn(mr[i], inv[r][1]));
        }
    }
    __syncthreads();
    for (int rk = 0; rk < kRank; rk += kGroup) {
        float acc[R * kGroup] = {};
        const uint16_t* d = down + static_cast<size_t>(rk) * (2 * c);
        for (int i = threadIdx.x; i < 2 * c; i += blockDim.x) {
            float wv[kGroup];
#pragma unroll
            for (int j = 0; j < kGroup; ++j) wv[j] = bf(d[j * (2 * c) + i]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float n = bf(normalized[r][i]);
#pragma unroll
                for (int j = 0; j < kGroup; ++j) acc[r * kGroup + j] = __fmaf_rn(wv[j], n, acc[r * kGroup + j]);
            }
        }
        blockSums<R * kGroup>(acc, sh);
        if (threadIdx.x == 0)
            for (int r = 0; r < R && row0 + r < rows; ++r)
                for (int j = 0; j < kGroup; ++j)
                    zeta[static_cast<size_t>(row0 + r) * kRank + rk + j] = tobf(acc[r * kGroup + j]);
    }
}

// N rows from row0 of column i: forget/gain FP32 through tanh (A7(a)), each row's rank chain in order.
template <int N>
__device__ __forceinline__ void gateUpRows(const float* h, const float* __restrict__ m, const float (*z)[kRank],
                                           const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain,
                                           float* out, int c, int row0, int i) {
    const uint4* f = reinterpret_cast<const uint4*>(forget + static_cast<size_t>(i) * kRank);
    const uint4* g = reinterpret_cast<const uint4*>(gain + static_cast<size_t>(i) * kRank);
    float sf[N], sg[N];
#pragma unroll
    for (int r = 0; r < N; ++r) sf[r] = sg[r] = 0.0f;
#pragma unroll
    for (int q = 0; q < kRank / 8; ++q) {
        const uint4 fq = __ldg(f + q), gq = __ldg(g + q);
        const uint32_t fw[4] = {fq.x, fq.y, fq.z, fq.w}, gw[4] = {gq.x, gq.y, gq.z, gq.w};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float fv = bf(static_cast<uint16_t>(fw[t >> 1] >> (16 * (t & 1))));
            const float gv = bf(static_cast<uint16_t>(gw[t >> 1] >> (16 * (t & 1))));
#pragma unroll
            for (int r = 0; r < N; ++r) {
                sf[r] = __fmaf_rn(fv, z[r][8 * q + t], sf[r]);
                sg[r] = __fmaf_rn(gv, z[r][8 * q + t], sg[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < N; ++r) {
        const size_t o = static_cast<size_t>(row0 + r) * c + i;
        const float fg = tanhf(sf[r]), gg = tanhf(sg[r]);
        // The reference's four FP32 rounding steps, kept explicit so contraction cannot erase any of them.
        const float keep = __fsub_rn(1.0f, fg);
        const float old = __fmul_rn(keep, h[o]);
        const float added = __fmul_rn(gg, m[o]);
        out[o] = __fadd_rn(old, added);
    }
}

// A gate's up half, a thread a column: a full block's kUpRows rows share each weight load, others go by rows.
__device__ void gateUp(const float* h, const float* __restrict__ m, const uint16_t* __restrict__ zeta,
                       const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* out, int c,
                       int rows) {
    __shared__ float z[kUpRows][kRank];
    const int per = static_cast<int>(gridDim.x) == rows ? 1 : kUpRows;  // fewer than kUpRows rows: one a block
    const int row0 = static_cast<int>(blockIdx.x) * per, n = min(per, rows - row0);
    for (int e = threadIdx.x; e < n * kRank; e += blockDim.x)
        z[e / kRank][e % kRank] = bf(zeta[static_cast<size_t>(row0) * kRank + e]);
    __syncthreads();
    const int i = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (i >= c) return;
    if (n == 1) return gateUpRows<1>(h, m, z, forget, gain, out, c, row0, i);
    if (n == kUpRows) return gateUpRows<kUpRows>(h, m, z, forget, gain, out, c, row0, i);
    for (int r = 0; r < n; ++r) gateUpRows<1>(h, m, z + r, forget, gain, out, c, row0 + r, i);
}

}  // namespace ink2l
