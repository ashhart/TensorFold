// FITQ load-time kernels: deterministic tile repack, int8row lookup rows, and q-plane decode check.
#pragma once
#include "fitq_gemv.cuh"

namespace tf_fitq {

// Packed streams into kernel warp-tile order (tails zero-padded).
FQ_DEV void repack_body(const uint32_t* __restrict__ src, int N, int K, int W, uint4* __restrict__ dst) {
    const int kt = (K + 63) / 64, nb = (N + 127) / 128, WCH = W / 4;
    const size_t total = size_t(nb) * kt * WCH * 32;
    for (size_t o = size_t(blockIdx.x) * blockDim.x + threadIdx.x; o < total; o += size_t(gridDim.x) * blockDim.x) {
        const int lane = int(o & 31), c = int((o >> 5) % WCH);
        const size_t wt = (o >> 5) / WCH;
        const int bi = int(wt / kt), bj = int(wt % kt), i = 8 * bi + (lane >> 2), j = 4 * bj + (lane & 3);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (i < N / 16 && j < K / 16) {
            const uint32_t* p = src + (size_t(i) * (K / 16) + j) * W + 4 * c;
            v = make_uint4(p[0], p[1], p[2], p[3]);
        }
        dst[o] = v;
    }
}

// Plain8 u8 [N, K] into kernel warp-tile order (tails zero-padded).
FQ_DEV void repack_u8_body(const uint8_t* __restrict__ src, int N, int K, uint4* __restrict__ dst) {
    const int kt = (K + 63) / 64, nb = (N + 127) / 128, WCH = 16;
    const size_t total = size_t(nb) * kt * WCH * 32;
    for (size_t o = size_t(blockIdx.x) * blockDim.x + threadIdx.x; o < total; o += size_t(gridDim.x) * blockDim.x) {
        const int lane = int(o & 31), c = int((o >> 5) % WCH);
        const size_t wt = (o >> 5) / WCH;
        const int bi = int(wt / kt), bj = int(wt % kt), i = 8 * bi + (lane >> 2), j = 4 * bj + (lane & 3);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (i < N / 16 && j < K / 16) v = *reinterpret_cast<const uint4*>(src + (size_t(16 * i + c)) * K + 16 * j);
        dst[o] = v;
    }
}

// out[r][c] = bf16(fl32(scale[row]) * (u[row][c] - 128)), row = ids ? ids[r] : r (SPEC 5.3).
FQ_DEV void rows_body(const uint8_t* __restrict__ u, const uint16_t* __restrict__ scale, const int* __restrict__ ids,
                      uint16_t* __restrict__ out, int d) {
    const size_t r = blockIdx.x, row = ids ? size_t(ids[r]) : r;
    const float s = h2f_bits(scale[row]);
    for (int c = threadIdx.x; c < d; c += blockDim.x) out[r * d + c] = f2bf_bits(fmul(s, i2f(int(u[row * d + c]) - 128)));
}

// Decode check: decoded u8 values of every kernel tile back into row-major q[N, K].
template <class Dec> FQ_DEV void qplane_body(const uint4* __restrict__ w4, int N, int K, uint8_t* __restrict__ q) {
    constexpr int W = Dec::WORDS, WCH = W / 4;
    const int kt = (K + 63) / 64, nwt = ((N + 127) / 128) * kt, lane = threadIdx.x & 31;
    for (int wt = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; wt < nwt; wt += (gridDim.x * blockDim.x) >> 5) {
        uint32_t wd[W];
#pragma unroll
        for (int c = 0; c < WCH; ++c) {
            const uint4 v = ldg_stream16(w4 + (size_t(wt) * WCH + c) * 32 + lane);
            wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
        }
        const int i = 8 * (wt / kt) + (lane >> 2), j = 4 * (wt % kt) + (lane & 3);
        if (i >= N / 16 || j >= K / 16) continue;
#pragma unroll
        for (int f = 0; f < 16; ++f) {
            uint32_t a[4];
            Dec::regs(wd, f, a);
#pragma unroll
            for (int k = 0; k < 4; ++k) *reinterpret_cast<uint32_t*>(q + size_t(16 * i + f) * K + 16 * j + 4 * k) = a[k];
        }
    }
}

}  // namespace tf_fitq
