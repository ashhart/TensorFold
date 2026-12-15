// A window's routed experts grouped by expert: rows that pick one expert share its decode, each in one-row order.
#pragma once
#include "tfq6_moe_half.cuh"

constexpr uint32_t TFQ6G_MAX = 4u; // rows a group holds; a fifth row of one expert starts another group

// Slot i heads a group when the earlier slots with its expert number a multiple of TFQ6G_MAX; false past the last.
__device__ __forceinline__ bool tfq6g_find(
    const int32_t* __restrict__ picks, uint32_t slots, uint32_t top_k, uint32_t pick_stride, uint32_t experts,
    uint32_t g, int32_t& eid, uint32_t& n, uint32_t (&slot)[TFQ6G_MAX]
) {
    uint32_t lane = threadIdx.x & 31u;
    int32_t e = -1 - static_cast<int32_t>(lane); // no pick: a group of its own
    if (lane < slots) {
        uint32_t r = lane / top_k, s = lane - r * top_k;
        int32_t v = picks[static_cast<uint64_t>(r) * pick_stride + s];
        if (v >= 0 && static_cast<uint32_t>(v) < experts) e = v;
    }
    uint32_t rank = 0u;
    for (uint32_t j = 0u; j < 32u; ++j) {
        int32_t ej = __shfl_sync(0xFFFFFFFFu, e, j);
        if (j < lane && ej == e) ++rank;
    }
    uint32_t heads = __ballot_sync(0xFFFFFFFFu, lane < slots && rank % TFQ6G_MAX == 0u);
    if (g >= static_cast<uint32_t>(__popc(heads))) return false;
    for (uint32_t i = 0u; i < g; ++i) heads &= heads - 1u;
    uint32_t h = static_cast<uint32_t>(__ffs(heads)) - 1u;
    int32_t eh = __shfl_sync(0xFFFFFFFFu, e, h);
    uint32_t rh = __shfl_sync(0xFFFFFFFFu, rank, h);
    uint32_t mm = __ballot_sync(0xFFFFFFFFu, lane < slots && e == eh && rank / TFQ6G_MAX == rh / TFQ6G_MAX);
    n = static_cast<uint32_t>(__popc(mm));
    eid = eh < 0 ? -1 : eh;
    #pragma unroll
    for (uint32_t i = 0u; i < TFQ6G_MAX; ++i) {
        slot[i] = mm ? static_cast<uint32_t>(__ffs(mm)) - 1u : slot[0];
        mm &= mm - 1u;
    }
    return true;
}

// tf_tfq6_moe_gu_half for M rows of one expert: the same x rotation a row, the same steps, the same reduction.
template <uint32_t M>
__device__ __forceinline__ void tfq6g_gu_body(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const Tfq6ExpertMeta& em, const void* __restrict__ x, float* __restrict__ pre,
    const uint32_t (&slot)[TFQ6G_MAX],
    uint32_t dims, uint32_t inter, uint32_t top_k, uint32_t x_stride, uint32_t flags, uint32_t br, uint32_t pass,
    float (*sx)[128], float* sy
) {
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t nbc = dims >> 7, in_f32 = flags & 1u;
    bool hsu = (em.flags & (pass == 0u ? 1u : 4u)) != 0u;
    uint32_t soff = (pass == 0u) ? em.gate_su_off : em.up_su_off;
    uint32_t r2 = (pass == 0u) ? em.gate_rate_x2 : em.up_rate_x2;
    uint64_t woff = (pass == 0u) ? em.gate_word_off : em.up_word_off;
    uint64_t scoff = (pass == 0u) ? em.gate_sc_off : em.up_sc_off;
    Tfq6LaneDesc d = tfq6_make_lane_desc(r2, lane);
    const uint32_t* rw = words + woff + static_cast<uint64_t>(br) * nbc * (256ull * r2);
    const uint16_t* rsc = scales + scoff + static_cast<uint64_t>(br) * nbc;
    float lo[M], hi[M];
    #pragma unroll
    for (uint32_t m = 0u; m < M; ++m) { lo[m] = 0.0f; hi[m] = 0.0f; }
    for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += 8u) {
        uint32_t bc_w = bc_base + warp;
        if (bc_w < nbc) {
            uint32_t col = bc_w * 128u + lane * 4u;
            #pragma unroll
            for (uint32_t m = 0u; m < M; ++m) {
                uint64_t x_base = static_cast<uint64_t>(slot[m] / top_k) * x_stride;
                float4 vx = tfq6_load4_x(x, x_base, col, dims, in_f32);
                vx = tfq6_mul_su(vx, su_sv, soff, col, hsu);
                tfq6_fwht128_simd4(vx, lane);
                *reinterpret_cast<float4*>(sx[warp * M + m] + lane * 4u) = vx;
            }
        }
        __syncthreads();
        uint32_t clen = min(8u, nbc - bc_base);
        if (r2 <= 8u) tfq6m_small_chunk_step<M, false, 4u, true>(rw, rsc, bc_base, clen, d, sx, warp, lane, lo, hi, nbc);
        else tfq6m_small_chunk_step<M, true>(rw, rsc, bc_base, clen, d, sx, warp, lane, lo, hi, nbc);
        __syncthreads();
    }
    #pragma unroll
    for (uint32_t m = 0u; m < M; ++m) {
        lo[m] += __shfl_xor_sync(0xFFFFFFFFu, lo[m], 1); lo[m] += __shfl_xor_sync(0xFFFFFFFFu, lo[m], 2);
        hi[m] += __shfl_xor_sync(0xFFFFFFFFu, hi[m], 1); hi[m] += __shfl_xor_sync(0xFFFFFFFFu, hi[m], 2);
        if (t == 0u) { sy[m * 128u + warp * 16u + g] = lo[m]; sy[m * 128u + warp * 16u + g + 8u] = hi[m]; }
    }
    __syncthreads();
    if (tid < 128u) {
        #pragma unroll
        for (uint32_t m = 0u; m < M; ++m) {
            pre[(static_cast<uint64_t>(slot[m]) * 2u + pass) * inter + br * 128u + tid] = sy[m * 128u + tid];
        }
    }
}

// Gate and up for a window's groups, grid (inter / 128, rows * top_k, 2); tf_tfq6_moe_gu_finish ends every slot.
extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_gu_group(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ x, const int32_t* __restrict__ picks, float* __restrict__ pre,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t pick_stride, uint32_t x_stride,
    uint32_t slots, uint32_t flags
) {
    int32_t eid;
    uint32_t n, slot[TFQ6G_MAX];
    if (!tfq6g_find(picks, slots, top_k, pick_stride, experts, blockIdx.y, eid, n, slot) || eid < 0) return;
    __shared__ alignas(16) float sx[8u * TFQ6G_MAX][128];
    __shared__ float sy[TFQ6G_MAX * 128u];
    __shared__ Tfq6ExpertMeta s_em;
    if (threadIdx.x == 0u) s_em = metas[eid];
    __syncthreads();
    uint32_t br = blockIdx.x, pass = blockIdx.z;
    switch (n) {
    case 1u: tfq6g_gu_body<1u>(
        words, scales, su_sv, s_em, x, pre, slot, dims, inter, top_k, x_stride, flags, br, pass, sx, sy); break;
    case 2u: tfq6g_gu_body<2u>(
        words, scales, su_sv, s_em, x, pre, slot, dims, inter, top_k, x_stride, flags, br, pass, sx, sy); break;
    case 3u: tfq6g_gu_body<3u>(
        words, scales, su_sv, s_em, x, pre, slot, dims, inter, top_k, x_stride, flags, br, pass, sx, sy); break;
    default: tfq6g_gu_body<4u>(
        words, scales, su_sv, s_em, x, pre, slot, dims, inter, top_k, x_stride, flags, br, pass, sx, sy); break;
    }
}

// tf_tfq6_moe_down for M rows of one expert.
template <uint32_t M>
__device__ __forceinline__ void tfq6g_down_body(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const Tfq6ExpertMeta& em, const void* __restrict__ act_in, void* __restrict__ ey,
    const uint32_t (&slot)[TFQ6G_MAX],
    uint32_t dims, uint32_t inter, uint32_t top_k, uint32_t out_slot_stride, uint32_t flags, uint32_t br,
    float (*sx)[128], float* sy
) {
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t out_f32 = (flags >> 1) & 1u, act_f32 = (flags >> 2) & 1u;
    uint32_t nbc = inter >> 7;
    bool d_su = (em.flags & 16u) != 0u, d_sv = (em.flags & 32u) != 0u;
    const uint32_t* d_rw = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
    const uint16_t* d_sc = scales + em.down_sc_off + static_cast<uint64_t>(br) * nbc;
    Tfq6LaneDesc dd = tfq6_make_lane_desc(em.down_rate_x2, lane);
    float lo[M], hi[M];
    #pragma unroll
    for (uint32_t m = 0u; m < M; ++m) { lo[m] = 0.0f; hi[m] = 0.0f; }
    for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += 8u) {
        uint32_t bc_w = bc_base + warp;
        if (bc_w < nbc) {
            uint32_t col = bc_w * 128u + lane * 4u;
            #pragma unroll
            for (uint32_t m = 0u; m < M; ++m) {
                float4 vx = tfq6_load4_x(act_in, static_cast<uint64_t>(slot[m]) * inter, col, inter, act_f32);
                vx = tfq6_mul_su(vx, su_sv, em.down_su_off, col, d_su);
                tfq6_fwht128_simd4(vx, lane);
                *reinterpret_cast<float4*>(sx[warp * M + m] + lane * 4u) = vx;
            }
        }
        __syncthreads();
        uint32_t clen = min(8u, nbc - bc_base);
        if (em.down_rate_x2 <= 8u) {
            tfq6m_small_chunk_step<M, false, 4u, true>(d_rw, d_sc, bc_base, clen, dd, sx, warp, lane, lo, hi, nbc);
        } else {
            tfq6m_small_chunk_step<M, true>(d_rw, d_sc, bc_base, clen, dd, sx, warp, lane, lo, hi, nbc);
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint32_t m = 0u; m < M; ++m) {
        lo[m] += __shfl_xor_sync(0xFFFFFFFFu, lo[m], 1); lo[m] += __shfl_xor_sync(0xFFFFFFFFu, lo[m], 2);
        hi[m] += __shfl_xor_sync(0xFFFFFFFFu, hi[m], 1); hi[m] += __shfl_xor_sync(0xFFFFFFFFu, hi[m], 2);
        if (t == 0u) { sy[m * 128u + warp * 16u + g] = lo[m]; sy[m * 128u + warp * 16u + g + 8u] = hi[m]; }
    }
    __syncthreads();
    if (warp < M) {
        uint32_t col = br * 128u + lane * 4u;
        uint32_t sl = slot[0];
        #pragma unroll
        for (uint32_t m = 1u; m < M; ++m) if (warp == m) sl = slot[m];
        uint32_t row = sl / top_k, s = sl - row * top_k;
        float4 vy = *reinterpret_cast<const float4*>(sy + warp * 128u + lane * 4u);
        tfq6_fwht128_simd4(vy, lane);
        vy = tfq6_mul_su(vy, su_sv, em.down_sv_off, col, d_sv);
        tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, vy, out_f32);
    }
}

// Down for a window's groups: grid (dims / 128, rows * top_k). A slot with no pick writes zero, as the one-row kernel.
extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_down_group(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ act_in, const int32_t* __restrict__ picks, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t pick_stride, uint32_t out_slot_stride,
    uint32_t slots, uint32_t flags
) {
    int32_t eid;
    uint32_t n, slot[TFQ6G_MAX];
    if (!tfq6g_find(picks, slots, top_k, pick_stride, experts, blockIdx.y, eid, n, slot)) return;
    uint32_t br = blockIdx.x;
    if (eid < 0) {
        if (threadIdx.x < 32u) {
            uint32_t row = slot[0] / top_k, s = slot[0] - row * top_k, col = br * 128u + threadIdx.x * 4u;
            tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims,
                          make_float4(0.0f, 0.0f, 0.0f, 0.0f), (flags >> 1) & 1u);
        }
        return;
    }
    __shared__ alignas(16) float sx[8u * TFQ6G_MAX][128];
    __shared__ float sy[TFQ6G_MAX * 128u];
    __shared__ Tfq6ExpertMeta s_em;
    if (threadIdx.x == 0u) s_em = metas[eid];
    __syncthreads();
    switch (n) {
    case 1u: tfq6g_down_body<1u>(
        words, scales, su_sv, s_em, act_in, ey, slot, dims, inter, top_k, out_slot_stride, flags, br, sx, sy); break;
    case 2u: tfq6g_down_body<2u>(
        words, scales, su_sv, s_em, act_in, ey, slot, dims, inter, top_k, out_slot_stride, flags, br, sx, sy); break;
    case 3u: tfq6g_down_body<3u>(
        words, scales, su_sv, s_em, act_in, ey, slot, dims, inter, top_k, out_slot_stride, flags, br, sx, sy); break;
    default: tfq6g_down_body<4u>(
        words, scales, su_sv, s_em, act_in, ey, slot, dims, inter, top_k, out_slot_stride, flags, br, sx, sy); break;
    }
}
