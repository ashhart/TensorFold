// SiOQ v0.9.8 HI6 + 64B int8 LUT, uniform HI6, and BF16 TC prefill kernels (sm_80+).
#include "sioq_hi6_common.cuh"
#include "common/qmm_frag.cuh"

namespace tf_sioq_v098 {

template <bool USE_LUT64>
static __device__ __forceinline__ void hi6_prefill_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hi6_codes,
    const uint8_t* __restrict__ hi_scales_packed,
    void* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags) {
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 16;
    constexpr uint32_t G = 8u;
    const uint32_t bid = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t num_in_group = G * gridDim.y;
    const uint32_t group_id = bid / num_in_group;
    const uint32_t first_n = group_id * G;
    const uint32_t group_size_n = min(gridDim.x - first_n, G);
    const uint32_t tile_m = (bid % num_in_group) / group_size_n;
    const uint32_t tile_n = first_n + (bid % group_size_n);
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t nb = K >> 7u;
    const uint32_t n_stages = K >> 6u;
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t row_stride = lo_bytes + (size_t)(K >> 2u);
    const int8_t* lut64 = USE_LUT64 ? reinterpret_cast<const int8_t*>(hi_scales_packed) : nullptr;
    const uint16_t* scales_f16 = USE_LUT64
        ? reinterpret_cast<const uint16_t*>(hi_scales_packed + 64u)
        : reinterpret_cast<const uint16_t*>(hi_scales_packed);
    const bool per_row_act = (flags & 1u) != 0u;
    const bool bf16_out = (flags & 2u) != 0u;

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];
    __shared__ int8_t sm_lut[64];
    if (USE_LUT64) {
        if (tid < 64u) sm_lut[tid] = lut64[tid];
        __syncthreads();
    }

    int32_t iacc[2][4][4];
    float facc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) { iacc[mi][ni][r] = 0; facc[mi][ni][r] = 0.0f; }

    const uint32_t r_loc = tid >> 2u;
    const uint32_t q_k = tid & 3u;
    const uint32_t a_c = q_k << 4u;
    const uint32_t gr = bn + r_loc;
    const bool valid_gr = (gr < N);
    const uint8_t* w_rp = valid_gr ? (hi6_codes + (size_t)gr * row_stride) : hi6_codes;

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        const bool va0 = (bm + r_loc < M);
        const bool va1 = (bm + r_loc + 64u < M);
        ptx_cp_async_16(&smA[st][r_loc][a_c],       va0 ? (const void*)(act_i8 + (size_t)(bm + r_loc) * K + k0 + a_c) : (const void*)act_i8, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][a_c], va1 ? (const void*)(act_i8 + (size_t)(bm + r_loc + 64u) * K + k0 + a_c) : (const void*)act_i8, va1);
        ptx_cp_async_commit();
    };

    auto store_unpacked_w = [&](uint32_t st, uint2 lo8, uint32_t hi4) {
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(&smW[st][r_loc][a_c]);
        if (valid_gr) {
            if (USE_LUT64) {
                auto pack4_sm = [&](uint32_t lo16, uint32_t h8) -> uint32_t {
                    const uint32_t u0 = ((lo16 >>  0u) & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
                    const uint32_t u1 = ((lo16 >>  4u) & 0x0Fu) | (((h8 >> 2u) & 3u) << 4u);
                    const uint32_t u2 = ((lo16 >>  8u) & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
                    const uint32_t u3 = ((lo16 >> 12u) & 0x0Fu) | (((h8 >> 6u) & 3u) << 4u);
                    return ((uint32_t)(uint8_t)sm_lut[u0])
                         | ((uint32_t)(uint8_t)sm_lut[u1] << 8u)
                         | ((uint32_t)(uint8_t)sm_lut[u2] << 16u)
                         | ((uint32_t)(uint8_t)sm_lut[u3] << 24u);
                };
                dst32[0] = pack4_sm(lo8.x & 0xFFFFu, (hi4 >>  0u) & 0xFFu);
                dst32[1] = pack4_sm(lo8.x >> 16u,    (hi4 >>  8u) & 0xFFu);
                dst32[2] = pack4_sm(lo8.y & 0xFFFFu, (hi4 >> 16u) & 0xFFu);
                dst32[3] = pack4_sm(lo8.y >> 16u,    (hi4 >> 24u) & 0xFFu);
            } else {
                dst32[0] = hi6_pack4<false>(lut64, lo8.x & 0xFFFFu, (hi4 >>  0u) & 0xFFu);
                dst32[1] = hi6_pack4<false>(lut64, lo8.x >> 16u,    (hi4 >>  8u) & 0xFFu);
                dst32[2] = hi6_pack4<false>(lut64, lo8.y & 0xFFFFu, (hi4 >> 16u) & 0xFFu);
                dst32[3] = hi6_pack4<false>(lut64, lo8.y >> 16u,    (hi4 >> 24u) & 0xFFu);
            }
        } else {
            *reinterpret_cast<uint4*>(dst32) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    issue_load_a(0u, 0u);
    {
        uint2 lo8 = valid_gr ? *reinterpret_cast<const uint2*>(w_rp + (a_c >> 1u)) : make_uint2(0u, 0u);
        uint32_t hi4 = valid_gr ? *reinterpret_cast<const uint32_t*>(w_rp + lo_bytes + (a_c >> 2u)) : 0u;
        store_unpacked_w(0u, lo8, hi4);
    }
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const bool has_next = (s + 1u < n_stages);
        uint2 next_lo8 = make_uint2(0u, 0u);
        uint32_t next_hi4 = 0u;
        if (has_next) {
            const uint32_t next_k0 = (s + 1u) << 6u;
            issue_load_a(cur ^ 1u, next_k0);
            if (valid_gr) {
                const uint32_t kk = next_k0 + a_c;
                next_lo8 = *reinterpret_cast<const uint2*>(w_rp + (kk >> 1u));
                next_hi4 = *reinterpret_cast<const uint32_t*>(w_rp + lo_bytes + (kk >> 2u));
            }
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + tid4 * 4u]);
                a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u]);
                a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u]);
                a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + tid4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        if ((s & 1u) == 1u) {
            const uint32_t kb = s >> 1u;
            const uint32_t r00 = bm + warp_m + gid;
            const uint32_t r01 = r00 + 8u;
            const uint32_t r10 = r00 + 16u;
            const uint32_t r11 = r10 + 8u;
            const float as00 = (!per_row_act && r00 < M) ? __ldg(act_scales + (size_t)r00 * nb + kb) : 1.0f;
            const float as01 = (!per_row_act && r01 < M) ? __ldg(act_scales + (size_t)r01 * nb + kb) : 1.0f;
            const float as10 = (!per_row_act && r10 < M) ? __ldg(act_scales + (size_t)r10 * nb + kb) : 1.0f;
            const float as11 = (!per_row_act && r11 < M) ? __ldg(act_scales + (size_t)r11 * nb + kb) : 1.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float ws0 = (c0 < N) ? f16_to_f32(__ldg(scales_f16 + (size_t)c0 * nb + kb)) : 0.0f;
                const float ws1 = (c1 < N) ? f16_to_f32(__ldg(scales_f16 + (size_t)c1 * nb + kb)) : 0.0f;
                if (per_row_act) {
                    facc[0][ni][0] = __fadd_rn(facc[0][ni][0], __fmul_rn((float)iacc[0][ni][0], ws0));
                    facc[0][ni][1] = __fadd_rn(facc[0][ni][1], __fmul_rn((float)iacc[0][ni][1], ws1));
                    facc[0][ni][2] = __fadd_rn(facc[0][ni][2], __fmul_rn((float)iacc[0][ni][2], ws0));
                    facc[0][ni][3] = __fadd_rn(facc[0][ni][3], __fmul_rn((float)iacc[0][ni][3], ws1));
                    facc[1][ni][0] = __fadd_rn(facc[1][ni][0], __fmul_rn((float)iacc[1][ni][0], ws0));
                    facc[1][ni][1] = __fadd_rn(facc[1][ni][1], __fmul_rn((float)iacc[1][ni][1], ws1));
                    facc[1][ni][2] = __fadd_rn(facc[1][ni][2], __fmul_rn((float)iacc[1][ni][2], ws0));
                    facc[1][ni][3] = __fadd_rn(facc[1][ni][3], __fmul_rn((float)iacc[1][ni][3], ws1));
                } else {
                    facc[0][ni][0] = __fadd_rn(facc[0][ni][0], __fmul_rn(__fmul_rn((float)iacc[0][ni][0], as00), ws0));
                    facc[0][ni][1] = __fadd_rn(facc[0][ni][1], __fmul_rn(__fmul_rn((float)iacc[0][ni][1], as00), ws1));
                    facc[0][ni][2] = __fadd_rn(facc[0][ni][2], __fmul_rn(__fmul_rn((float)iacc[0][ni][2], as01), ws0));
                    facc[0][ni][3] = __fadd_rn(facc[0][ni][3], __fmul_rn(__fmul_rn((float)iacc[0][ni][3], as01), ws1));
                    facc[1][ni][0] = __fadd_rn(facc[1][ni][0], __fmul_rn(__fmul_rn((float)iacc[1][ni][0], as10), ws0));
                    facc[1][ni][1] = __fadd_rn(facc[1][ni][1], __fmul_rn(__fmul_rn((float)iacc[1][ni][1], as10), ws1));
                    facc[1][ni][2] = __fadd_rn(facc[1][ni][2], __fmul_rn(__fmul_rn((float)iacc[1][ni][2], as11), ws0));
                    facc[1][ni][3] = __fadd_rn(facc[1][ni][3], __fmul_rn(__fmul_rn((float)iacc[1][ni][3], as11), ws1));
                }
                iacc[0][ni][0] = iacc[0][ni][1] = iacc[0][ni][2] = iacc[0][ni][3] = 0;
                iacc[1][ni][0] = iacc[1][ni][1] = iacc[1][ni][2] = iacc[1][ni][3] = 0;
            }
        }
        if (has_next) {
            store_unpacked_w(cur ^ 1u, next_lo8, next_hi4);
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float rs0 = (per_row_act && r0 < M) ? __ldg(act_scales + r0) : 1.0f;
        const float rs1 = (per_row_act && r1 < M) ? __ldg(act_scales + r1) : 1.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            if (r0 < M) {
                if (c0 < N) store_out_elem(out_C, (size_t)r0 * N + c0, per_row_act ? __fmul_rn(facc[mi][ni][0], rs0) : facc[mi][ni][0], bf16_out);
                if (c1 < N) store_out_elem(out_C, (size_t)r0 * N + c1, per_row_act ? __fmul_rn(facc[mi][ni][1], rs0) : facc[mi][ni][1], bf16_out);
            }
            if (r1 < M) {
                if (c0 < N) store_out_elem(out_C, (size_t)r1 * N + c0, per_row_act ? __fmul_rn(facc[mi][ni][2], rs1) : facc[mi][ni][2], bf16_out);
                if (c1 < N) store_out_elem(out_C, (size_t)r1 * N + c1, per_row_act ? __fmul_rn(facc[mi][ni][3], rs1) : facc[mi][ni][3], bf16_out);
            }
        }
    }
}

} // namespace tf_sioq_v098

extern "C" {

__global__ void __launch_bounds__(256) tf_sioq_hi6_lut64_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_prefill_impl<true>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

__global__ void __launch_bounds__(256) tf_sioq_hi6_unif_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_prefill_impl<false>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

__global__ void __launch_bounds__(256) tf_sioq_hi6_lut64_q4_prefill(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    void* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K, uint32_t flags) {
    tf_sioq_v098::hi6_prefill_impl<true>(act_i8, act_scales, hi6_codes, hi_scales_packed, out_C, M, N, K, flags);
}

__global__ void __launch_bounds__(256, 1) tf_sioq_hi6_unif_q4_prefill(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    void* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K, uint32_t flags) {
    tf_sioq_v098::hi6_prefill_impl<false>(act_i8, act_scales, hi6_codes, hi_scales_packed, out_C, M, N, K, flags);
}

__global__ void __launch_bounds__(256) tf_sioq_bf16_tc_prefill(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    uint32_t M, uint32_t N, uint32_t K) {
    using namespace tf_sioq_v098;
    constexpr int BM = 128, BN = 64, BK = 32, PAD = 8;
    constexpr uint32_t G = 8u;
    const uint32_t bid = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t num_in_group = G * gridDim.y;
    const uint32_t group_id = bid / num_in_group;
    const uint32_t first_n = group_id * G;
    const uint32_t group_size_n = min(gridDim.x - first_n, G);
    const uint32_t tile_m = (bid % num_in_group) / group_size_n;
    const uint32_t tile_n = first_n + (bid % group_size_n);
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t n_stages = K >> 5u; // K / 32

    __shared__ __nv_bfloat16 smA[2][BM][BK + PAD];
    __shared__ __nv_bfloat16 smB[2][BN][BK + PAD];

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0.0f;

    const uint32_t r_loc = tid >> 2u;       // 0..63
    const uint32_t c_loc = (tid & 3u) << 3; // 0, 8, 16, 24 (16B aligned)
    const bool va0 = (bm + r_loc < M);
    const bool va1 = (bm + r_loc + 64u < M);
    const bool vb  = (bn + r_loc < N);

    auto issue_load = [&](uint32_t st, uint32_t k0) {
        ptx_cp_async_16(&smA[st][r_loc][c_loc],       va0 ? (const void*)(A + (size_t)(bm + r_loc) * K + k0 + c_loc) : (const void*)A, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][c_loc], va1 ? (const void*)(A + (size_t)(bm + r_loc + 64u) * K + k0 + c_loc) : (const void*)A, va1);
        ptx_cp_async_16(&smB[st][r_loc][c_loc],       vb  ? (const void*)(B + (size_t)(bn + r_loc) * K + k0 + c_loc) : (const void*)B, vb);
        ptx_cp_async_commit();
    };

    issue_load(0u, 0u);
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const bool has_next = (s + 1u < n_stages);
        if (has_next) issue_load(cur ^ 1u, (s + 1u) << 5u);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 16u;
            uint32_t a_reg[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + tid4 * 2u]);
                a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + tid4 * 2u]);
                a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + 8u + tid4 * 2u]);
                a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + 8u + tid4 * 2u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[cur][nb_off + gid][k_sub + tid4 * 2u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[cur][nb_off + gid][k_sub + 8u + tid4 * 2u]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    const uint32_t b_reg[2] = { b0, b1 };
                    qmm_frag::mma_v(acc[mi][ni], a_reg[mi], b_reg);
#endif
                }
            }
        }
        if (has_next) {
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            if (r0 < M) {
                if (c0 < N) C[(size_t)r0 * N + c0] = __float2bfloat16_rn(acc[mi][ni][0]);
                if (c1 < N) C[(size_t)r0 * N + c1] = __float2bfloat16_rn(acc[mi][ni][1]);
            }
            if (r1 < M) {
                if (c0 < N) C[(size_t)r1 * N + c0] = __float2bfloat16_rn(acc[mi][ni][2]);
                if (c1 < N) C[(size_t)r1 * N + c1] = __float2bfloat16_rn(acc[mi][ni][3]);
            }
        }
    }
}

} // extern "C"
