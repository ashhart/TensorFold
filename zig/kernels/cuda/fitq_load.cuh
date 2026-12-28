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

// FITQ 2.0 input-major streams [K/16, N/16, W] into warp-tile order (even W: uint4 chunks + optional uint2 tail).
FQ_DEV void repack_v2_body(const uint32_t* __restrict__ src, int N, int K, int W, uint32_t* __restrict__ dst) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 15) != 0 || W <= 0 || (W & 1) != 0) return;
    const size_t kt = (size_t(K) + 63u) >> 6, nb = (size_t(N) + 127u) >> 7;
    const int wch4 = W >> 2, nseg = wch4 + ((W & 2) >> 1);
    const int nt = N >> 4, kt16 = K >> 4;
    const size_t total = nb * kt * size_t(nseg) * 32u;
    for (size_t o = size_t(blockIdx.x) * blockDim.x + threadIdx.x; o < total; o += size_t(gridDim.x) * blockDim.x) {
        const int lane = int(o & 31u), c = int((o >> 5) % size_t(nseg));
        const size_t wt = (o >> 5) / size_t(nseg);
        const int bi = int(wt / kt), bj = int(wt % kt);
        const int i = 8 * bi + (lane >> 2), j = 4 * bj + (lane & 3);
        uint32_t* dst_wt = dst + wt * size_t(W) * 32u;
        const bool inside = (i < nt && j < kt16);
        if (c < wch4) {
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (inside) {
                const uint32_t* p = src + (size_t(j) * size_t(nt) + size_t(i)) * size_t(W) + 4 * c;
                v = make_uint4(p[0], p[1], p[2], p[3]);
            }
            *reinterpret_cast<uint4*>(dst_wt + size_t(c) * 128u + 4 * lane) = v;
        } else {
            uint2 v = make_uint2(0u, 0u);
            if (inside) {
                const uint32_t* p = src + (size_t(j) * size_t(nt) + size_t(i)) * size_t(W) + 4 * wch4;
                v = make_uint2(p[0], p[1]);
            }
            *reinterpret_cast<uint2*>(dst_wt + size_t(wch4) * 128u + 2 * lane) = v;
        }
    }
}

// True iff IEEE-754 fp32 scale bits represent a finite normal positive value (>= 2^-126).
FQ_DEV bool srow_f32_valid_bits(uint32_t u) {
    return u >= 0x00800000u && u < 0x7F800000u;
}

// IEEE-754 RNE fp32 to fp16 bits (subnormals exact, NaN kept quiet).
FQ_DEV uint16_t f32_to_f16_bits(float f) {
    const uint32_t u = f2u(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = int((u >> 23) & 0xFFu);
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 255) return uint16_t(mant == 0u ? (sign | 0x7C00u) : (sign | 0x7E00u | (mant >> 13)));
    if (exp == 0) return uint16_t(sign);
    int he = exp - 112;
    if (he >= 31) return uint16_t(sign | 0x7C00u);
    if (he > 0) {
        uint32_t r = mant + 0x00000FFFu + ((mant >> 13) & 1u);
        if (r >= 0x00800000u) {
            r = 0u;
            ++he;
            if (he >= 31) return uint16_t(sign | 0x7C00u);
        }
        return uint16_t(sign | (uint32_t(he) << 10) | (r >> 13));
    }
    const int shift = 1 - he;
    if (shift > 11) return uint16_t(sign);
    const uint32_t sig = 0x00800000u | mant;
    const int total_shift = 13 + shift;
    uint32_t q = sig >> total_shift;
    const uint32_t low_mask = (1u << total_shift) - 1u;
    const uint32_t half = 1u << (total_shift - 1);
    const uint32_t rem = sig & low_mask;
    if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
    return uint16_t(sign | q);
}

// Validate fp32 row scales on device; increments *bad_count for any non-normal, non-positive, Inf, or NaN entry.
FQ_DEV void validate_srow_f32_body(const float* __restrict__ src, int count, unsigned* __restrict__ bad_count) {
    if (count <= 0) return;
    const size_t total = size_t(count);
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x) {
        if (!srow_f32_valid_bits(f2u(src[i])) && bad_count) atomicAdd(bad_count, 1u);
    }
}

// Convert fp32 s_row to fp16 bits while flagging non-finite, zero, or fp16-overflow/underflow entries.
FQ_DEV void srow_f32_to_f16_body(const float* __restrict__ src, uint16_t* __restrict__ dst, int count,
                                 unsigned* __restrict__ bad_count) {
    if (count <= 0) return;
    const size_t total = size_t(count);
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x) {
        const float v = src[i];
        const bool ok32 = srow_f32_valid_bits(f2u(v));
        const uint16_t h = ok32 ? f32_to_f16_bits(v) : 0u;
        const bool ok16 = ok32 && (h & 0x7C00u) != 0x7C00u && (h & 0x7FFFu) != 0u;
        if (!ok16 && bad_count) atomicAdd(bad_count, 1u);
        dst[i] = ok16 ? h : 0u;
    }
}

// FITQ 2.0 int8row lookup with fp32 scale: out[r][c] = bf16(scale[row] * (u[row][c] - 128)).
FQ_DEV void rows_f32_body(const uint8_t* __restrict__ u, const float* __restrict__ scale, const int* __restrict__ ids,
                          uint16_t* __restrict__ out, int d) {
    if (d <= 0) return;
    const size_t r = blockIdx.x;
    if (ids && ids[r] < 0) return;
    const size_t row = ids ? size_t(ids[r]) : r;
    const float s = scale[row];
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        out[r * d + c] = f2bf_bits(fmul(s, i2f(int(u[row * d + c]) - 128)));
    }
}

// Load one lane's warp-tile words for any even-W FITQ 2.0 decoder (uint4 chunks + optional uint2 tail).
template <class Dec> FQ_DEV void load_wt_words_v2(const uint32_t* __restrict__ w, size_t wt, int lane,
                                                  uint32_t (&wd)[Dec::WORDS]) {
    constexpr int W = Dec::WORDS, WCH4 = W / 4;
    const uint32_t* base = w + wt * size_t(W) * 32u;
#pragma unroll
    for (int c = 0; c < WCH4; ++c) {
        const uint4 v = ldg_stream16(base + size_t(c) * 128u + 4 * lane);
        wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
    }
    if constexpr ((W & 2) != 0) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(base + size_t(WCH4) * 128u + 2 * lane));
        wd[4 * WCH4] = v.x; wd[4 * WCH4 + 1] = v.y;
    }
}

// FITQ 2.0 decode check: decoded u8 values of every repacked warp tile into row-major q[N, K].
template <class Dec> FQ_DEV void qplane_v2_body(const uint32_t* __restrict__ w, int N, int K, uint8_t* __restrict__ q) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 15) != 0) return;
    const size_t kt = (size_t(K) + 63u) >> 6, nwt = ((size_t(N) + 127u) >> 7) * kt;
    const int lane = threadIdx.x & 31, nt = N >> 4, kt16 = K >> 4;
    const size_t wstep = (size_t(gridDim.x) * blockDim.x) >> 5;
    if (wstep == 0) return;
    for (size_t wt = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; wt < nwt; wt += wstep) {
        uint32_t wd[Dec::WORDS];
        load_wt_words_v2<Dec>(w, wt, lane, wd);
        const int i = 8 * int(wt / kt) + (lane >> 2), j = 4 * int(wt % kt) + (lane & 3);
        if (i >= nt || j >= kt16) continue;
#pragma unroll
        for (int f = 0; f < 16; ++f) {
            uint32_t a[4];
            Dec::regs(wd, f, a);
#pragma unroll
            for (int k = 0; k < 4; ++k) *reinterpret_cast<uint32_t*>(q + size_t(16 * i + f) * size_t(K) + 16 * j + 4 * k) = a[k];
        }
    }
}

}  // namespace tf_fitq
