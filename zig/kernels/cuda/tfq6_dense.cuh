// TensorFold TFQ v6 dense CUDA kernels: fused RMSNorm+FWHT+A8, A8 mma.sync.s8 prefill, and A16/A8 Split-K decode.
#pragma once
#include "tfq6_common.cuh"

struct Tfq6DecA16Smem {
    alignas(16) union {
        float xrot[8][128];
        float yrot[128];
    } u;
};

struct Tfq6DecA8Smem {
    alignas(16) union {
        struct {
            uint32_t x_i8[8][32];
            float x_sc[8];
        } a;
        float yrot[128];
    } u;
};

struct Tfq6PfA8Smem {
    alignas(16) union {
        struct {
            uint8_t a8[2][64 * 144];
            float xsc[2][64];
        } st;
        float out[32 * 128];
    } u;
};

static_assert(sizeof(Tfq6DecA16Smem) <= 49152, "Tfq6DecA16Smem exceeds 48 KiB");
static_assert(sizeof(Tfq6DecA8Smem) <= 49152, "Tfq6DecA8Smem exceeds 48 KiB");
static_assert(sizeof(Tfq6PfA8Smem) <= 49152, "Tfq6PfA8Smem exceeds 48 KiB");

// Standalone su + FWHT-128 + dynamic per-group-128 A8 INT8 quantization (grid=(nbc, M), block=32).
extern "C" __global__ __launch_bounds__(32) void tf_tfq6_fwht128_a8(
    const void* __restrict__ x, const uint16_t* __restrict__ su,
    int8_t* __restrict__ x_i8, float* __restrict__ x_sc,
    uint32_t C, uint32_t orig_C, uint32_t ldx, uint32_t in_f32
) {
    uint32_t bc = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    uint32_t nbc = C >> 7, eff_c = orig_C ? orig_C : C;
    uint32_t col = bc * 128u + lane * 4u;
    float4 v = tfq6_load4_x(x, static_cast<uint64_t>(row) * ldx, col, eff_c, in_f32);
    v = tfq6_mul_half4(v, su, col);
    tfq6_fwht128_simd4(v, lane);
    uint32_t pk;
    float sc;
    tfq6_quant_a8_warp(v, pk, sc);
    reinterpret_cast<uint32_t*>(x_i8)[(static_cast<uint64_t>(row) * C + col) >> 2] = pk;
    if (lane == 0u) x_sc[static_cast<uint64_t>(row) * nbc + bc] = sc;
}

// Fused RMSNorm + su + FWHT-128 + dynamic per-group-128 A8 INT8 quant into shared buffer (grid=(M), block=256).
extern "C" __global__ __launch_bounds__(256) void tf_tfq6_rmsnorm_fwht128_a8(
    const void* __restrict__ x, const void* __restrict__ norm_w, const uint16_t* __restrict__ su,
    int8_t* __restrict__ x_i8, float* __restrict__ x_sc,
    uint32_t C, uint32_t orig_C, uint32_t ldx, float eps, uint32_t flags
) {
    uint32_t row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    uint32_t nbc = C >> 7, eff_c = orig_C ? orig_C : C;
    uint32_t in_f32 = flags & 1u;
    bool nw_bf16 = ((flags >> 1) & 1u) != 0u;
    bool unit_off = ((flags >> 2) & 1u) != 0u;
    uint64_t row_base = static_cast<uint64_t>(row) * ldx;

    __shared__ float s_red[8];
    float sum_sq = 0.0f;
    for (uint32_t col = tid * 4u; col < eff_c; col += 1024u) {
        float4 v = tfq6_load4_x(x, row_base, col, eff_c, in_f32);
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    float tot_sq = tfq6_block_sum_256(sum_sq, s_red, warp, lane);
    float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(tot_sq, static_cast<float>(eff_c)) + eps));

    for (uint32_t bc = warp; bc < nbc; bc += 8u) {
        uint32_t col = bc * 128u + lane * 4u;
        float4 v = tfq6_load4_x(x, row_base, col, eff_c, in_f32);
        if (norm_w) {
            float nw0 = tfq6_load_norm_w(norm_w, col + 0u, nw_bf16) + (unit_off ? 1.0f : 0.0f);
            float nw1 = tfq6_load_norm_w(norm_w, col + 1u, nw_bf16) + (unit_off ? 1.0f : 0.0f);
            float nw2 = tfq6_load_norm_w(norm_w, col + 2u, nw_bf16) + (unit_off ? 1.0f : 0.0f);
            float nw3 = tfq6_load_norm_w(norm_w, col + 3u, nw_bf16) + (unit_off ? 1.0f : 0.0f);
            v.x *= inv_rms * nw0;
            v.y *= inv_rms * nw1;
            v.z *= inv_rms * nw2;
            v.w *= inv_rms * nw3;
        } else {
            v.x *= inv_rms; v.y *= inv_rms; v.z *= inv_rms; v.w *= inv_rms;
        }
        v = tfq6_mul_half4(v, su, col);
        tfq6_fwht128_simd4(v, lane);
        uint32_t pk;
        float sc;
        tfq6_quant_a8_warp(v, pk, sc);
        reinterpret_cast<uint32_t*>(x_i8)[(static_cast<uint64_t>(row) * C + col) >> 2] = pk;
        if (lane == 0u) x_sc[static_cast<uint64_t>(row) * nbc + bc] = sc;
    }
}

// Fixed-order Split-K reducer + orthonormal FWHT-128 + optional sv epilogue (grid=(N>>7, M), block=32).
extern "C" __global__ __launch_bounds__(32) void tf_tfq6_reduce_sv(
    const float* __restrict__ partials, const uint16_t* __restrict__ sv, void* __restrict__ out,
    uint32_t N, uint32_t orig_N, uint32_t ldo, uint32_t split_k, uint32_t out_f32
) {
    uint32_t br = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    uint32_t nbr = N >> 7, eff_n = orig_N ? orig_N : N;
    uint64_t base = (static_cast<uint64_t>(row) * nbr + br) * split_k * 128ull + lane * 4u;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < split_k; ++s) {
        float4 p = *reinterpret_cast<const float4*>(partials + base + static_cast<uint64_t>(s) * 128ull);
        acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
    }
    tfq6_fwht128_simd4(acc, lane);
    uint32_t col = br * 128u + lane * 4u;
    acc = tfq6_mul_half4(acc, sv, col);
    tfq6_store4_y(out, static_cast<uint64_t>(row) * ldo, col, eff_n, acc, out_f32);
}

// Normative A16 Split-K decode (zero-LUT, 8-warp parallel FWHT-128, 4 KiB SMEM).
template <uint32_t RATE_X2>
__device__ void tfq6_decode_a16_impl(
    Tfq6DecA16Smem& sm,
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su, const uint16_t* __restrict__ sv,
    const void* __restrict__ x, void* __restrict__ out, float* __restrict__ partials,
    uint32_t N, uint32_t C, uint32_t orig_N, uint32_t orig_C, uint32_t ldx, uint32_t ldo,
    uint32_t split_k, uint32_t in_f32, uint32_t out_f32, uint64_t row_word_base
) {
    constexpr uint32_t tw = 4u * RATE_X2;
    constexpr uint32_t bw = 64u * tw;
    const float unit = __uint_as_float(Tfq6RateTraits<RATE_X2>::unit_u32);
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    uint32_t br = blockIdx.x, split_id = blockIdx.y, row = blockIdx.z;
    uint32_t nbr = N >> 7, nbc = C >> 7;
    uint32_t eff_n = orig_N ? orig_N : N, eff_c = orig_C ? orig_C : C;
    uint32_t bc_per = (nbc + split_k - 1u) / split_k;
    uint32_t bc0 = min(split_id * bc_per, nbc), bc1 = min(bc0 + bc_per, nbc);
    uint32_t g = lane >> 2, t = lane & 3u;
    uint64_t x_row_base = static_cast<uint64_t>(row) * ldx;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint32_t bc_base = bc0; bc_base < bc1; bc_base += 8u) {
        uint32_t bc_w = bc_base + warp;
        if (bc_w < bc1) {
            uint32_t col = bc_w * 128u + lane * 4u;
            float4 vx = tfq6_load4_x(x, x_row_base, col, eff_c, in_f32);
            vx = tfq6_mul_half4(vx, su, col);
            tfq6_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(sm.u.xrot[warp] + lane * 4u) = vx;
        }
        __syncthreads();
        uint32_t clen = min(8u, bc1 - bc_base);
        for (uint32_t k = 0u; k < clen; ++k) {
            uint32_t bc = bc_base + k;
            const uint32_t* blk_w = words + row_word_base + static_cast<uint64_t>(bc) * bw;
            float fsc = __half2float(*reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(br) * nbc + bc])) * unit;
            float blo = 0.0f, bhi = 0.0f;
            #pragma unroll
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                uint32_t pk_lo, pk_hi;
                tfq6_decode_steps_i8<RATE_X2>(blk_w + (8u * tc8 + warp) * tw, lane, pk_lo, pk_hi);
                float4 w_lo = tfq6_unpack_i8_f4(pk_lo);
                float4 w_hi = tfq6_unpack_i8_f4(pk_hi);
                float4 vx = *reinterpret_cast<const float4*>(sm.u.xrot[k] + tc8 * 16u + t * 4u);
                blo = fmaf(w_lo.x, vx.x, fmaf(w_lo.y, vx.y, fmaf(w_lo.z, vx.z, fmaf(w_lo.w, vx.w, blo))));
                bhi = fmaf(w_hi.x, vx.x, fmaf(w_hi.y, vx.y, fmaf(w_hi.z, vx.z, fmaf(w_hi.w, vx.w, bhi))));
            }
            acc_lo = fmaf(blo, fsc, acc_lo);
            acc_hi = fmaf(bhi, fsc, acc_hi);
        }
        if (bc_base + 8u < bc1) __syncthreads();
    }
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1); acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1); acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
    if (split_k > 1u) {
        if (t == 0u) {
            uint64_t pbase = ((static_cast<uint64_t>(row) * nbr + br) * split_k + split_id) * 128ull;
            partials[pbase + warp * 16u + g] = acc_lo;
            partials[pbase + warp * 16u + g + 8u] = acc_hi;
        }
        return;
    }
    __syncthreads();
    if (t == 0u) { sm.u.yrot[warp * 16u + g] = acc_lo; sm.u.yrot[warp * 16u + g + 8u] = acc_hi; }
    __syncthreads();
    if (warp == 0u) {
        float4 vy = *reinterpret_cast<const float4*>(sm.u.yrot + lane * 4u);
        tfq6_fwht128_simd4(vy, lane);
        uint32_t col = br * 128u + lane * 4u;
        vy = tfq6_mul_half4(vy, sv, col);
        tfq6_store4_y(out, static_cast<uint64_t>(row) * ldo, col, eff_n, vy, out_f32);
    }
}

// Normative A8 Split-K decode using __dp4a on shared pre-quantized (x_i8, x_sc) buffer (1 KiB SMEM).
template <uint32_t RATE_X2>
__device__ void tfq6_decode_a8_impl(
    Tfq6DecA8Smem& sm,
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv, const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    void* __restrict__ out, float* __restrict__ partials,
    uint32_t N, uint32_t C, uint32_t orig_N, uint32_t ldo, uint32_t split_k, uint32_t out_f32, uint64_t row_word_base
) {
    constexpr uint32_t tw = 4u * RATE_X2;
    constexpr uint32_t bw = 64u * tw;
    const float unit = __uint_as_float(Tfq6RateTraits<RATE_X2>::unit_u32);
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    uint32_t br = blockIdx.x, split_id = blockIdx.y, row = blockIdx.z;
    uint32_t nbr = N >> 7, nbc = C >> 7, eff_n = orig_N ? orig_N : N;
    uint32_t bc_per = (nbc + split_k - 1u) / split_k;
    uint32_t bc0 = min(split_id * bc_per, nbc), bc1 = min(bc0 + bc_per, nbc);
    uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8) + ((static_cast<uint64_t>(row) * C) >> 2);
    const float* xsc_row = x_sc + static_cast<uint64_t>(row) * nbc;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint32_t bc_base = bc0; bc_base < bc1; bc_base += 8u) {
        uint32_t clen = min(8u, bc1 - bc_base);
        if (warp < clen) {
            sm.u.a.x_i8[warp][lane] = __ldg(x_u32 + (bc_base + warp) * 32u + lane);
            if (lane == 0u) sm.u.a.x_sc[warp] = __ldg(xsc_row + bc_base + warp);
        }
        __syncthreads();
        for (uint32_t k = 0u; k < clen; ++k) {
            uint32_t bc = bc_base + k;
            const uint32_t* blk_w = words + row_word_base + static_cast<uint64_t>(bc) * bw;
            float sc_tot = sm.u.a.x_sc[k] * (__half2float(*reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(br) * nbc + bc])) * unit);
            int32_t blo = 0, bhi = 0;
            #pragma unroll
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                uint32_t pk_lo, pk_hi;
                tfq6_decode_steps_i8<RATE_X2>(blk_w + (8u * tc8 + warp) * tw, lane, pk_lo, pk_hi);
                int32_t x4 = static_cast<int32_t>(sm.u.a.x_i8[k][tc8 * 4u + t]);
                blo = __dp4a(static_cast<int32_t>(pk_lo), x4, blo);
                bhi = __dp4a(static_cast<int32_t>(pk_hi), x4, bhi);
            }
            blo += __shfl_xor_sync(0xFFFFFFFFu, blo, 1); blo += __shfl_xor_sync(0xFFFFFFFFu, blo, 2);
            bhi += __shfl_xor_sync(0xFFFFFFFFu, bhi, 1); bhi += __shfl_xor_sync(0xFFFFFFFFu, bhi, 2);
            acc_lo = fmaf(static_cast<float>(blo), sc_tot, acc_lo);
            acc_hi = fmaf(static_cast<float>(bhi), sc_tot, acc_hi);
        }
        if (bc_base + 8u < bc1) __syncthreads();
    }
    if (split_k > 1u) {
        if (t == 0u) {
            uint64_t pbase = ((static_cast<uint64_t>(row) * nbr + br) * split_k + split_id) * 128ull;
            partials[pbase + warp * 16u + g] = acc_lo;
            partials[pbase + warp * 16u + g + 8u] = acc_hi;
        }
        return;
    }
    __syncthreads();
    if (t == 0u) { sm.u.yrot[warp * 16u + g] = acc_lo; sm.u.yrot[warp * 16u + g + 8u] = acc_hi; }
    __syncthreads();
    if (warp == 0u) {
        float4 vy = *reinterpret_cast<const float4*>(sm.u.yrot + lane * 4u);
        tfq6_fwht128_simd4(vy, lane);
        uint32_t col = br * 128u + lane * 4u;
        vy = tfq6_mul_half4(vy, sv, col);
        tfq6_store4_y(out, static_cast<uint64_t>(row) * ldo, col, eff_n, vy, out_f32);
    }
}

__device__ __forceinline__ void tfq6_pf_stage_load(
    uint8_t* dst_a8, float* dst_xsc, const int8_t* x_i8, const float* x_sc,
    uint32_t m0, uint32_t M, uint32_t C, uint32_t nbc, uint32_t bc, uint32_t tid
) {
    #pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        uint32_t chunk = tid + i * 256u;
        uint32_t r = chunk >> 3, c16 = (chunk & 7u) << 4;
        bool ok = (m0 + r < M);
        const int8_t* src = ok ? (x_i8 + static_cast<uint64_t>(m0 + r) * C + bc * 128u + c16) : x_i8;
        tf_common::cp16z(dst_a8 + r * 144u + c16, src, ok);
    }
    tf_common::cp_commit();
    if (tid < 64u) {
        dst_xsc[tid] = (m0 + tid < M) ? __ldg(x_sc + static_cast<uint64_t>(m0 + tid) * nbc + bc) : 0.0f;
    }
}

// Normative A8 BM=64, BN=128 double-buffered mma.sync.aligned.m16n8k32.s8 prefill (18.5 KiB SMEM, 0 shuffles).
template <uint32_t RATE_X2>
__device__ void tfq6_prefill_a8_impl(
    Tfq6PfA8Smem& sm,
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv, const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    void* __restrict__ out, uint32_t M, uint32_t N, uint32_t C, uint32_t orig_N,
    uint32_t ldo, uint32_t out_f32, uint64_t row_word_base
) {
    constexpr uint32_t tw = 4u * RATE_X2;
    constexpr uint32_t bw = 64u * tw;
    const float unit = __uint_as_float(Tfq6RateTraits<RATE_X2>::unit_u32);
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    uint32_t br = blockIdx.x, m0 = blockIdx.y * 64u;
    uint32_t nbc = C >> 7, eff_n = orig_N ? orig_N : N;
    uint32_t g = lane >> 2, t = lane & 3u, t2 = t << 1;

    float acc[4][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < 4u; ++ms) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) acc[ms][i] = 0.0f;
    }

    tfq6_pf_stage_load(sm.u.st.a8[0], sm.u.st.xsc[0], x_i8, x_sc, m0, M, C, nbc, 0u, tid);
    tf_common::cp_wait<0>();
    __syncthreads();

    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        uint32_t cur = bc & 1u, nxt = cur ^ 1u;
        if (bc + 1u < nbc) {
            tfq6_pf_stage_load(sm.u.st.a8[nxt], sm.u.st.xsc[nxt], x_i8, x_sc, m0, M, C, nbc, bc + 1u, tid);
        }
        const uint32_t* blk_w = words + row_word_base + static_cast<uint64_t>(bc) * bw;
        float fsc = __half2float(*reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(br) * nbc + bc])) * unit;
        int32_t blk_acc[4][8];
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) blk_acc[ms][i] = 0;
        }
        #pragma unroll
        for (uint32_t tk = 0u; tk < 4u; ++tk) {
            uint32_t b_lo[2], b_hi[2];
            tfq6_decode_steps_i8<RATE_X2>(blk_w + (8u * (2u * tk) + warp) * tw, lane, b_lo[0], b_hi[0]);
            tfq6_decode_steps_i8<RATE_X2>(blk_w + (8u * (2u * tk + 1u) + warp) * tw, lane, b_lo[1], b_hi[1]);
            #pragma unroll
            for (uint32_t ms = 0u; ms < 4u; ++ms) {
                const uint8_t* a0p = sm.u.st.a8[cur] + (ms * 16u + g) * 144u + tk * 32u + t * 4u;
                const uint8_t* a1p = a0p + 8u * 144u;
                uint32_t a[4] = {
                    *reinterpret_cast<const uint32_t*>(a0p),
                    *reinterpret_cast<const uint32_t*>(a1p),
                    *reinterpret_cast<const uint32_t*>(a0p + 16u),
                    *reinterpret_cast<const uint32_t*>(a1p + 16u),
                };
                int32_t d0[4] = { blk_acc[ms][0], blk_acc[ms][1], blk_acc[ms][2], blk_acc[ms][3] };
                int32_t d1[4] = { blk_acc[ms][4], blk_acc[ms][5], blk_acc[ms][6], blk_acc[ms][7] };
                tfq6_mma_s8(d0, a, b_lo);
                tfq6_mma_s8(d1, a, b_hi);
                blk_acc[ms][0] = d0[0]; blk_acc[ms][1] = d0[1]; blk_acc[ms][2] = d0[2]; blk_acc[ms][3] = d0[3];
                blk_acc[ms][4] = d1[0]; blk_acc[ms][5] = d1[1]; blk_acc[ms][6] = d1[2]; blk_acc[ms][7] = d1[3];
            }
        }
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            float sc0 = fsc * sm.u.st.xsc[cur][ms * 16u + g];
            float sc1 = fsc * sm.u.st.xsc[cur][ms * 16u + g + 8u];
            acc[ms][0] = fmaf(static_cast<float>(blk_acc[ms][0]), sc0, acc[ms][0]);
            acc[ms][1] = fmaf(static_cast<float>(blk_acc[ms][1]), sc0, acc[ms][1]);
            acc[ms][2] = fmaf(static_cast<float>(blk_acc[ms][2]), sc1, acc[ms][2]);
            acc[ms][3] = fmaf(static_cast<float>(blk_acc[ms][3]), sc1, acc[ms][3]);
            acc[ms][4] = fmaf(static_cast<float>(blk_acc[ms][4]), sc0, acc[ms][4]);
            acc[ms][5] = fmaf(static_cast<float>(blk_acc[ms][5]), sc0, acc[ms][5]);
            acc[ms][6] = fmaf(static_cast<float>(blk_acc[ms][6]), sc1, acc[ms][6]);
            acc[ms][7] = fmaf(static_cast<float>(blk_acc[ms][7]), sc1, acc[ms][7]);
        }
        if (bc + 1u < nbc) {
            tf_common::cp_wait<0>();
            __syncthreads();
        }
    }
    __syncthreads();

    uint32_t out_col = br * 128u + lane * 4u;
    #pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            uint32_t ms = half * 2u + s;
            uint32_t r0 = s * 16u + g;
            uint32_t c0 = warp * 16u + t2;
            sm.u.out[r0 * 128u + c0] = acc[ms][0];
            sm.u.out[r0 * 128u + c0 + 1u] = acc[ms][1];
            sm.u.out[(r0 + 8u) * 128u + c0] = acc[ms][2];
            sm.u.out[(r0 + 8u) * 128u + c0 + 1u] = acc[ms][3];
            sm.u.out[r0 * 128u + c0 + 8u] = acc[ms][4];
            sm.u.out[r0 * 128u + c0 + 9u] = acc[ms][5];
            sm.u.out[(r0 + 8u) * 128u + c0 + 8u] = acc[ms][6];
            sm.u.out[(r0 + 8u) * 128u + c0 + 9u] = acc[ms][7];
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t r = warp + k * 8u;
            uint32_t row = m0 + half * 32u + r;
            if (row < M) {
                float4 vy = *reinterpret_cast<const float4*>(sm.u.out + r * 128u + lane * 4u);
                tfq6_fwht128_simd4(vy, lane);
                vy = tfq6_mul_half4(vy, sv, out_col);
                tfq6_store4_y(out, static_cast<uint64_t>(row) * ldo, out_col, eff_n, vy, out_f32);
            }
        }
        if (half == 0u) __syncthreads();
    }
}
