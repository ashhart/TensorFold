#pragma once

#include "mxfp4_common.hpp"

namespace tf::nc {

#if TF_DEVICE_WMMA_GFX11 && TF_MATRIX && TF_WAVE == 32
// Panel loads target registers. Only the current LDS stripe has to rendezvous across waves.
__device__ __forceinline__ void panel_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
#endif

template <unsigned Width>
__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
    for (unsigned i = 0; (1u << i) < Width; ++i) x += __shfl_xor(x, xor_mask<Width>(i), Width);
    return x;
}

// One 256-thread group per row. Fold wave sums from left to right, not with an unordered atomic sum.
__device__ __forceinline__ float block_inverse(float ss, float* part, size_t dim, float eps) {
    const float wave = wave_sum<32>(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = wave;
    __syncthreads();
    float total = part[0];
#pragma unroll
    for (unsigned i = 1; i < 8; ++i) total += part[i];
    return rms_inverse(total, dim, eps);
}

struct DenseMatrix {
    const Bf16* w;

    __device__ DenseRow row(size_t n, size_t k) const { return dense_row(w, nullptr, n, k); }
};

struct MxMatrix {
    const uint8_t *packed, *scales;

    __device__ MxRow row(size_t n, size_t k) const { return mx_row(packed, scales, n, k); }
};

// One 16 by 16 output tile per active wave. Input rows and weight rows both run along K.
template <bool DenseEdge = false, class Matrix, class Out>
__device__ __forceinline__ void project_tile(const Bf16* x, Matrix w, Out* y, size_t rows, size_t k, size_t n,
                                             size_t xs, size_t ys, float scale, bool narrow,
                                             size_t column) {
    const unsigned lane = threadIdx.x & 31;
    const size_t first = column + size_t(threadIdx.x >> 5) * 16;
    if (!DenseEdge && first >= n) return;
#if TF_DEVICE_WMMA_GFX11 && TF_MATRIX && TF_WAVE == 32
    if (rows == 16 && first + 16 <= n && (k & 15) == 0) {
        const size_t col = first + (lane & 15);
        const auto weights = w.row(col, k);
        const Bf16* input = x + size_t(lane & 15) * xs;
        rocm::f32x8 acc{};
        for (size_t i = 0; i < k; i += 16) {
            const auto a = __builtin_bit_cast(rocm::bf16x16, load<Frag16>(input + i));
            const auto b = __builtin_bit_cast(rocm::bf16x16, weights.fragment(i));
            acc = rocm::WmmaBF16::mma(a, b, acc);
        }
        // gfx11 replicates each input fragment in both halves. Each half owns alternating output rows.
#pragma unroll
        for (size_t j = 0; j < 8; ++j) store(y + (2 * j + (lane >> 4)) * ys + col, acc[j], scale);
        return;
    }
#endif
    // Reuse the decode tree for short expert buckets and every M, N or K remainder.
    size_t end = first + 16 < n ? first + 16 : n;
    size_t start = first;
    unsigned step = narrow ? 4 : 1;
    if (DenseEdge && n < 128) {
        // Full WMMA waves returned above. Spread the remaining columns over the other waves.
        unsigned tiles = 0;
#if TF_DEVICE_WMMA_GFX11 && TF_MATRIX && TF_WAVE == 32
        if (rows == 16 && (k & 15) == 0) tiles = unsigned(n / 16);
#endif
        start = tiles * 16 + ((threadIdx.x >> 5) - tiles) * step;
        step *= 16 - tiles;
        end = n;
    }
    for (size_t col = start + (narrow ? lane / 8 : 0); col < end; col += step) {
        const auto weights = w.row(col, k);
        for (size_t r = 0; r < rows; ++r) {
            const Bf16* input = x + r * xs;
            const float dot = narrow ? wave_sum<8>(weights.template partial<8>(input, k, lane & 7))
                                     : wave_sum<32>(weights.template partial<32>(input, k, lane));
            if ((lane & (narrow ? 7 : 31)) == 0) store(y + r * ys + col, dot, scale);
        }
    }
}

}  // namespace tf::nc
