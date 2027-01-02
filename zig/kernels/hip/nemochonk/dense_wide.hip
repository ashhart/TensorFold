// BF16 dense projections, full or remapped FP32 logits, and three-stream residuals for NemoChonk.
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__)
#include "unserved.hpp"
TF_NC_TRAP(nc_dense_bf16, 128)
TF_NC_TRAP(nc_dense_f32, 128)
TF_NC_TRAP(nc_lm_head, 128)
TF_NC_TRAP(nc_dense_bf16_wmma, 512)
TF_NC_TRAP(nc_dense_f32_wmma, 512)
TF_NC_TRAP(nc_rms_norm, 256)
TF_NC_TRAP(nc_embed_wide, 256)
TF_NC_TRAP(nc_wide_read_norm, 256)
TF_NC_TRAP(nc_wide_write_read, 256)
TF_NC_TRAP(nc_wide_write, 256)
#else
#include "dense_tiles.hpp"

using namespace tf::nc;

namespace {

template <unsigned Width, unsigned Rows, class Out>
__device__ __forceinline__ void batch(const Bf16* x, DenseRow w, Out* out, DenseArgs a, unsigned count) {
    const unsigned lane = threadIdx.x % Width;
    float sums[Rows]{};
    w.batch<Width>(x, a.K, lane, a.x_stride, count, sums);
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        if (r >= count) continue;
        const float dot = wave_sum<Width>(sums[r]);
        if (lane == 0) store(out + size_t(r) * a.y_stride, dot, a.clamp_scale);
    }
}

template <unsigned Width, class Out>
__device__ __forceinline__ void gemv(const Bf16* x, const Bf16* w, const uint32_t* lut, Out* out, DenseArgs a) {
    const size_t n = size_t(blockIdx.x) * (128 / Width) + threadIdx.x / Width;
    const unsigned span = a.rows <= 16 ? 16 : 8;
    const size_t base = size_t(blockIdx.y) * span;
    if (n >= a.N || base >= a.rows) return;
    const DenseRow weight = dense_row(w, lut, n, a.K);
    const unsigned count = a.rows - base < span ? unsigned(a.rows - base) : span;
    x += base * a.x_stride;
    out += base * a.y_stride + n;
    if (count == 1) return batch<Width, 1>(x, weight, out, a, 1);
    if (count == 2) return batch<Width, 2>(x, weight, out, a, 2);
    if (count <= 4) return batch<Width, 4>(x, weight, out, a, count);
    if (count <= 8) return batch<Width, 8>(x, weight, out, a, count);
    batch<Width, 16>(x, weight, out, a, count);
}

template <class Out>
__device__ __forceinline__ void dense(const Bf16* x, const Bf16* w, const uint32_t* lut, Out* out, DenseArgs a) {
    if (a.K <= 768) gemv<8>(x, w, lut, out, a);
    else gemv<32>(x, w, lut, out, a);
}


template <bool Write, class Stream>
__device__ __forceinline__ void read_norm(Stream* streams, const Bf16* update, const Bf16* extra,
                                         const Bf16* w1, Bf16* y1, const Bf16* w2, Bf16* y2, WideFastArgs a) {
    __shared__ float part1[8], part2[8];
    const size_t r = blockIdx.x;
    if (r >= a.rows || a.D == 0) return;
    const bool dual = a.flags & 2;
    const size_t base = r * a.D;
    float ss1 = 0.0f, ss2 = 0.0f;
    mix_part<Write>(streams, update, extra, y1, y2, base, threadIdx.x, a, ss1, ss2);
    const float inv1 = block_inverse(ss1, part1, a.D, a.eps);
    const float inv2 = dual ? block_inverse(ss2, part2, a.D, a.eps) : 0.0f;
    // The block reduction above also publishes the BF16 mixes to the lanes normalizing them.
    for (size_t d = threadIdx.x; d < a.D; d += 256) {
        y1[base + d] = normalize_one(y1[base + d], inv1, w1[d]);
        if (dual) y2[base + d] = normalize_one(y2[base + d], inv2, w2[d]);
    }
}

}  // namespace

// W[N,K], block 128. Grid (ceil(N / (K <= 768 ? 16 : 4)), rows <= 16 ? 1 : ceil(rows / 8)). Strides in elements.
extern "C" __global__ void __launch_bounds__(128)
nc_dense_bf16(const Bf16* x, const Bf16* w, Bf16* y, DenseArgs a) {
    dense(x, w, nullptr, y, a);
}

extern "C" __global__ void __launch_bounds__(128)
nc_dense_f32(const Bf16* x, const Bf16* w, float* y, DenseArgs a) {
    dense(x, w, nullptr, y, a);
}

// Full vocabulary: N=262144, lut=null. ASCII shortlist: N=32768, lut[n] is a row of the same BF16 matrix.
extern "C" __global__ void __launch_bounds__(128)
nc_lm_head(const Bf16* x, const Bf16* w, const uint32_t* lut, float* logits, DenseArgs a) {
    a.clamp_scale = 0.0f;
    dense(x, w, lut, logits, a);
}

// Grid (ceil(N / 128), ceil(rows / (N < 128 ? 16 : 128))), block 512. Positive scale activates W1.
extern "C" __global__ void __launch_bounds__(512)
nc_dense_bf16_wmma(const Bf16* x, const Bf16* w, Bf16* y, DenseArgs a) {
    dense_prompt(x, w, y, a);
}

extern "C" __global__ void __launch_bounds__(512)
nc_dense_f32_wmma(const Bf16* x, const Bf16* w, float* y, DenseArgs a) {
    dense_prompt(x, w, y, a);
}

// Norm and wide operations launch exactly one block of 256 per row. Streams are [rows,3,D].
extern "C" __global__ void __launch_bounds__(256)
nc_rms_norm(const Bf16* x, const Bf16* w, Bf16* y, NormArgs a) {
    __shared__ float part[8];
    if (a.D == 0) return;
    const size_t r = blockIdx.x;
    const Bf16* input = x + r * a.x_stride;
    const float ss = variance_part<4>(input, a.D, threadIdx.x);
    const float inv = block_inverse(ss, part, a.D, a.eps);
    for (size_t d = threadIdx.x; d < a.D; d += 256)
        y[r * a.y_stride + d] = normalize_one(input[d], inv, w[d]);
}

extern "C" __global__ void __launch_bounds__(256)
nc_embed_wide(const uint32_t* ids, const Bf16* table, Bf16* streams, uint32_t dim, uint32_t rows) {
    const size_t r = blockIdx.x;
    if (r >= rows) return;
    const Bf16* src = table + size_t(ids[r]) * dim;
    for (size_t d = threadIdx.x; d < dim; d += 256) {
        const Bf16 v = src[d];
#pragma unroll
        for (size_t j = 0; j < 3; ++j) streams[(r * 3 + j) * dim + d] = v;
    }
}

extern "C" __global__ void __launch_bounds__(256)
nc_wide_read_norm(const Bf16* streams, const Bf16* w1, Bf16* y1, const Bf16* w2, Bf16* y2, WideFastArgs a) {
    read_norm<false>(streams, nullptr, nullptr, w1, y1, w2, y2, a);
}

extern "C" __global__ void __launch_bounds__(256)
nc_wide_write_read(Bf16* streams, const Bf16* update, const Bf16* extra, const Bf16* w1, Bf16* y1,
                   const Bf16* w2, Bf16* y2, WideFastArgs a) {
    // MTP has a single residual, not three wide streams. Round both additions before the RMS reduction.
    if (a.flags & 4) {
        __shared__ float part[8];
        const size_t base = size_t(blockIdx.x) * a.D;
        if (blockIdx.x >= a.rows || !a.D) return;
        for (size_t d = threadIdx.x; d < a.D; d += 256) {
            const size_t i = base + d;
            const float u = a.flags & 1 ? rounded(fp32(update[i]) + fp32(extra[i])) : fp32(update[i]);
            streams[i] = bits(fp32(streams[i]) + u);
        }
        __syncthreads();
        const float ss = variance_part<4>(streams + base, a.D, threadIdx.x);
        const float inv = block_inverse(ss, part, a.D, a.eps);
        for (size_t d = threadIdx.x; d < a.D; d += 256)
            y1[base + d] = normalize_one(streams[base + d], inv, w1[d]);
        return;
    }
    read_norm<true>(streams, update, extra, w1, y1, w2, y2, a);
}

extern "C" __global__ void __launch_bounds__(256)
nc_wide_write(Bf16* streams, const Bf16* update, const Bf16* extra, WideFastArgs a) {
    const size_t r = blockIdx.x;
    if (r >= a.rows) return;
    const size_t base = r * a.D;
    for (size_t d = threadIdx.x; d < a.D; d += 256)
        wide_write(streams + base * 3 + d, update, extra, base + d, a, a.D);
}
#endif
