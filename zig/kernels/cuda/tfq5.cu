// TensorFold TFQ5 (1.5..5.0 bpw Weyl-Golden-Angle 16-bit Gaussian Trellis) CUDA Kernels.
#include "tfq5_common.cuh"
#include "tfq5_moe.cuh"
#include "tfq5_rows.cuh"
#include "tfq5_moe_shared.cuh"
#include "tfq5_moe_grouped.cuh"
#include "tfq5_moe_mma.cuh"

// Batched input su * FWHT-128 -> fp16 x_rot for prefill GEMM.
extern "C" __global__ __launch_bounds__(32) void tf_tfq5_fwht_x(
    const void* __restrict__ x, const uint16_t* __restrict__ su, __half* __restrict__ x_rot,
    uint32_t C, uint32_t ldx, uint32_t in_f32
) {
    uint32_t bc = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    uint32_t col = bc * 128u + lane * 4u;
    float4 v = tfq5_load4_x(x, static_cast<uint64_t>(row) * ldx + col, in_f32);
    v = tfq5_mul_half4(v, su, col);
    tfq5_fwht128_simd4(v, lane);
    __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 out_u2 = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    *reinterpret_cast<uint2*>(x_rot + static_cast<uint64_t>(row) * C + col) = out_u2;
}

// Fixed-order Split-K reducer + orthonormal FWHT-128 + optional sv epilogue.
extern "C" __global__ __launch_bounds__(32) void tf_tfq5_reduce_sv(
    const float* __restrict__ partials, const uint16_t* __restrict__ sv, void* __restrict__ out,
    uint32_t N, uint32_t ldo, uint32_t split_k, uint32_t out_f32
) {
    uint32_t br = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    uint32_t nbr = N >> 7;
    uint64_t base = (static_cast<uint64_t>(row) * nbr + br) * split_k * 128ull + lane * 4u;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < split_k; ++s) {
        float4 p = *reinterpret_cast<const float4*>(partials + base + static_cast<uint64_t>(s) * 128ull);
        acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
    }
    tfq5_fwht128_simd4(acc, lane);
    uint32_t col = br * 128u + lane * 4u;
    acc = tfq5_mul_half4(acc, sv, col);
    tfq5_store4_y(out, static_cast<uint64_t>(row) * ldo + col, acc, out_f32);
}

#define DEFINE_TFQ5_RATE_KERNELS(R) \
extern "C" __global__ __launch_bounds__(256) void tf_tfq5_decode_r##R( \
    const uint32_t* words, const uint16_t* scales, const uint16_t* lut_f16, \
    const uint16_t* su, const uint16_t* sv, const void* x, void* out, float* partials, \
    uint32_t N, uint32_t C, uint32_t ldx, uint32_t ldo, uint32_t split_k, uint32_t in_f32, uint32_t out_f32 \
) { \
    __shared__ Tfq5DecSmem sm; \
    reinterpret_cast<uint4*>(sm.lut)[threadIdx.x] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[threadIdx.x]); \
    __syncthreads(); \
    uint64_t base = static_cast<uint64_t>(blockIdx.x) * (C >> 7) * (256ull * R); \
    tfq5_decode_impl<R>(sm, words, scales, su, sv, x, out, partials, N, C, ldx, ldo, split_k, in_f32, out_f32, base); \
} \
extern "C" __global__ __launch_bounds__(256) void tf_tfq5_prefill_f16_r##R( \
    const uint32_t* words, const uint16_t* scales, const uint16_t* lut_f16, \
    const uint16_t* sv, const __half* x_rot, void* out, \
    uint32_t M, uint32_t N, uint32_t C, uint32_t ldo, uint32_t out_f32 \
) { \
    __shared__ Tfq5Pf16Smem sm; \
    reinterpret_cast<uint4*>(sm.lut)[threadIdx.x] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[threadIdx.x]); \
    __syncthreads(); \
    uint64_t base = static_cast<uint64_t>(blockIdx.x) * (C >> 7) * (256ull * R); \
    tfq5_prefill_f16_impl<R>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); \
} \
extern "C" __global__ __launch_bounds__(256) void tf_tfq5_prefill_fp8_r##R( \
    const uint32_t* words, const uint16_t* scales, const uint16_t* lut_f16, const uint8_t* lut_e4m3, \
    const uint16_t* sv, const __half* x_rot, void* out, \
    uint32_t M, uint32_t N, uint32_t C, uint32_t ldo, uint32_t out_f32 \
) { \
    uint64_t base = static_cast<uint64_t>(blockIdx.x) * (C >> 7) * (256ull * R); \
    tfq5_prefill_fp8_entry<R>(words, scales, lut_f16, lut_e4m3, sv, x_rot, out, M, N, C, ldo, out_f32, base); \
}

template <uint32_t RATE_X2>
__device__ __forceinline__ void tfq5_prefill_fp8_entry(
    const uint32_t* words, const uint16_t* scales, const uint16_t* lut_f16, const uint8_t* lut_e4m3,
    const uint16_t* sv, const __half* x_rot, void* out,
    uint32_t M, uint32_t N, uint32_t C, uint32_t ldo, uint32_t out_f32, uint64_t base
) {
#if __CUDA_ARCH__ >= 890
    (void)lut_f16;
    __shared__ Tfq5Pf8Smem sm;
    reinterpret_cast<uint2*>(sm.lut)[threadIdx.x] = __ldg(&reinterpret_cast<const uint2*>(lut_e4m3)[threadIdx.x]);
    __syncthreads();
    tfq5_prefill_fp8_impl<RATE_X2>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base);
#else
    (void)lut_e4m3;
    __shared__ Tfq5Pf16Smem sm;
    reinterpret_cast<uint4*>(sm.lut)[threadIdx.x] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[threadIdx.x]);
    __syncthreads();
    tfq5_prefill_f16_impl<RATE_X2>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base);
#endif
}

DEFINE_TFQ5_RATE_KERNELS(3)
DEFINE_TFQ5_RATE_KERNELS(4)
DEFINE_TFQ5_RATE_KERNELS(5)
DEFINE_TFQ5_RATE_KERNELS(6)
DEFINE_TFQ5_RATE_KERNELS(7)
DEFINE_TFQ5_RATE_KERNELS(8)
DEFINE_TFQ5_RATE_KERNELS(9)
DEFINE_TFQ5_RATE_KERNELS(10)

// Per-128-row-block mixed rate (FLAG_PER_ROWBLK_RATE) Split-K decode with single shared SMEM block.
extern "C" __global__ __launch_bounds__(256) void tf_tfq5_decode_mixed(
    const uint32_t* words, const uint16_t* scales, const uint16_t* lut_f16,
    const uint16_t* su, const uint16_t* sv, const void* x, void* out, float* partials,
    const uint8_t* rowblk_rates, const uint64_t* rowblk_word_offs,
    uint32_t N, uint32_t C, uint32_t ldx, uint32_t ldo, uint32_t split_k, uint32_t in_f32, uint32_t out_f32
) {
    __shared__ Tfq5DecSmem sm;
    reinterpret_cast<uint4*>(sm.lut)[threadIdx.x] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[threadIdx.x]);
    __syncthreads();
    uint32_t r = rowblk_rates[blockIdx.x];
    uint64_t base = rowblk_word_offs[blockIdx.x];
    switch (r) {
        case 3u:  tfq5_decode_impl<3>(sm, words, scales, su, sv, x, out, partials, N, C, ldx, ldo, split_k, in_f32, out_f32, base); break;
        case 4u:  tfq5_decode_impl<4>(sm, words, scales, su, sv, x, out, partials, N, C, ldx, ldo, split_k, in_f32, out_f32, base); break;
        case 5u:  tfq5_decode_impl<5>(sm, words, scales, su, sv, x, out, partials, N, C, ldx, ldo, split_k, in_f32, out_f32, base); break;
        case 6u:  tfq5_decode_impl<6>(sm, words, scales, su, sv, x, out, partials, N, C, ldx, ldo, split_k, in_f32, out_f32, base); break;
        case 7u:  tfq5_decode_impl<7>(sm, words, scales, su, sv, x, out, partials, N, C, ldx, ldo, split_k, in_f32, out_f32, base); break;
        case 8u:  tfq5_decode_impl<8>(sm, words, scales, su, sv, x, out, partials, N, C, ldx, ldo, split_k, in_f32, out_f32, base); break;
        case 9u:  tfq5_decode_impl<9>(sm, words, scales, su, sv, x, out, partials, N, C, ldx, ldo, split_k, in_f32, out_f32, base); break;
        case 10u: tfq5_decode_impl<10>(sm, words, scales, su, sv, x, out, partials, N, C, ldx, ldo, split_k, in_f32, out_f32, base); break;
        default: break;
    }
}

#define DEFINE_TFQ5_ROWS_KERNEL(R) \
extern "C" __global__ __launch_bounds__(256) void tf_tfq5_decode_rows_r##R( \
    const uint32_t* words, const uint16_t* scales, const uint16_t* lut_f16, \
    const uint16_t* su, const uint16_t* sv, const void* x, void* out, float* partials, \
    uint32_t N, uint32_t C, uint32_t ldx, uint32_t ldo, uint32_t split_k, uint32_t in_f32, uint32_t out_f32, \
    uint32_t rows, uint32_t per_block \
) { \
    __shared__ Tfq5RowsSmem sm; \
    reinterpret_cast<uint4*>(sm.lut)[threadIdx.x] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[threadIdx.x]); \
    __syncthreads(); \
    uint64_t base = static_cast<uint64_t>(blockIdx.x) * (C >> 7) * (256ull * R); \
    tfq5_decode_rows_impl<R>(sm, words, scales, su, sv, x, out, partials, N, C, ldx, ldo, split_k, in_f32, out_f32, \
        rows, per_block, base); \
}
DEFINE_TFQ5_ROWS_KERNEL(3)
DEFINE_TFQ5_ROWS_KERNEL(4)
DEFINE_TFQ5_ROWS_KERNEL(5)
DEFINE_TFQ5_ROWS_KERNEL(6)
DEFINE_TFQ5_ROWS_KERNEL(7)
DEFINE_TFQ5_ROWS_KERNEL(8)
DEFINE_TFQ5_ROWS_KERNEL(9)
DEFINE_TFQ5_ROWS_KERNEL(10)

// Mixed-rate (FLAG_PER_ROWBLK_RATE) form of tf_tfq5_decode_rows_r*.
extern "C" __global__ __launch_bounds__(256) void tf_tfq5_decode_rows_mixed(
    const uint32_t* words, const uint16_t* scales, const uint16_t* lut_f16,
    const uint16_t* su, const uint16_t* sv, const void* x, void* out, float* partials,
    const uint8_t* rowblk_rates, const uint64_t* rowblk_word_offs,
    uint32_t N, uint32_t C, uint32_t ldx, uint32_t ldo, uint32_t split_k, uint32_t in_f32, uint32_t out_f32,
    uint32_t rows, uint32_t per_block
) {
    __shared__ Tfq5RowsSmem sm;
    reinterpret_cast<uint4*>(sm.lut)[threadIdx.x] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[threadIdx.x]);
    __syncthreads();
    uint32_t r = rowblk_rates[blockIdx.x];
    uint64_t base = rowblk_word_offs[blockIdx.x];
#define TFQ5_ROWS_CASE(R) case R##u: tfq5_decode_rows_impl<R>(sm, words, scales, su, sv, x, out, partials, N, C, ldx, \
        ldo, split_k, in_f32, out_f32, rows, per_block, base); break;
    switch (r) {
        TFQ5_ROWS_CASE(3) TFQ5_ROWS_CASE(4) TFQ5_ROWS_CASE(5) TFQ5_ROWS_CASE(6)
        TFQ5_ROWS_CASE(7) TFQ5_ROWS_CASE(8) TFQ5_ROWS_CASE(9) TFQ5_ROWS_CASE(10)
        default: break;
    }
#undef TFQ5_ROWS_CASE
}

// Per-128-row-block mixed rate (FLAG_PER_ROWBLK_RATE) FP16 MMA prefill with single shared SMEM block.
extern "C" __global__ __launch_bounds__(256) void tf_tfq5_prefill_f16_mixed(
    const uint32_t* words, const uint16_t* scales, const uint16_t* lut_f16,
    const uint16_t* sv, const __half* x_rot, void* out,
    const uint8_t* rowblk_rates, const uint64_t* rowblk_word_offs,
    uint32_t M, uint32_t N, uint32_t C, uint32_t ldo, uint32_t out_f32
) {
    __shared__ Tfq5Pf16Smem sm;
    reinterpret_cast<uint4*>(sm.lut)[threadIdx.x] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[threadIdx.x]);
    __syncthreads();
    uint32_t r = rowblk_rates[blockIdx.x];
    uint64_t base = rowblk_word_offs[blockIdx.x];
    switch (r) {
        case 3u:  tfq5_prefill_f16_impl<3>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 4u:  tfq5_prefill_f16_impl<4>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 5u:  tfq5_prefill_f16_impl<5>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 6u:  tfq5_prefill_f16_impl<6>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 7u:  tfq5_prefill_f16_impl<7>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 8u:  tfq5_prefill_f16_impl<8>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 9u:  tfq5_prefill_f16_impl<9>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 10u: tfq5_prefill_f16_impl<10>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        default: break;
    }
}

// Per-128-row-block mixed rate (FLAG_PER_ROWBLK_RATE) FP8 MMA prefill with single shared SMEM block.
extern "C" __global__ __launch_bounds__(256) void tf_tfq5_prefill_fp8_mixed(
    const uint32_t* words, const uint16_t* scales, const uint16_t* lut_f16, const uint8_t* lut_e4m3,
    const uint16_t* sv, const __half* x_rot, void* out,
    const uint8_t* rowblk_rates, const uint64_t* rowblk_word_offs,
    uint32_t M, uint32_t N, uint32_t C, uint32_t ldo, uint32_t out_f32
) {
    uint32_t r = rowblk_rates[blockIdx.x];
    uint64_t base = rowblk_word_offs[blockIdx.x];
#if __CUDA_ARCH__ >= 890
    (void)lut_f16;
    __shared__ Tfq5Pf8Smem sm;
    reinterpret_cast<uint2*>(sm.lut)[threadIdx.x] = __ldg(&reinterpret_cast<const uint2*>(lut_e4m3)[threadIdx.x]);
    __syncthreads();
    switch (r) {
        case 3u:  tfq5_prefill_fp8_impl<3>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 4u:  tfq5_prefill_fp8_impl<4>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 5u:  tfq5_prefill_fp8_impl<5>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 6u:  tfq5_prefill_fp8_impl<6>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 7u:  tfq5_prefill_fp8_impl<7>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 8u:  tfq5_prefill_fp8_impl<8>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 9u:  tfq5_prefill_fp8_impl<9>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 10u: tfq5_prefill_fp8_impl<10>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        default: break;
    }
#else
    (void)lut_e4m3;
    __shared__ Tfq5Pf16Smem sm;
    reinterpret_cast<uint4*>(sm.lut)[threadIdx.x] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[threadIdx.x]);
    __syncthreads();
    switch (r) {
        case 3u:  tfq5_prefill_f16_impl<3>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 4u:  tfq5_prefill_f16_impl<4>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 5u:  tfq5_prefill_f16_impl<5>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 6u:  tfq5_prefill_f16_impl<6>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 7u:  tfq5_prefill_f16_impl<7>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 8u:  tfq5_prefill_f16_impl<8>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 9u:  tfq5_prefill_f16_impl<9>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        case 10u: tfq5_prefill_f16_impl<10>(sm, words, scales, sv, x_rot, out, M, N, C, ldo, out_f32, base); break;
        default: break;
    }
#endif
}
