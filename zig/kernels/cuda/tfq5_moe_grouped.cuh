// Grouped TFQ5 MoE for wide passes: one router item a block, each pair's bytes equal to the per-pair kernels'.
#pragma once
#include "tfq5_moe.cuh"

constexpr uint32_t kTfq5gRows = 16;

// One item's pairs from the router: its expert, its pairs' input rows, output slots and ey rows (-1: no item).
struct Tfq5gItem {
    int32_t eid;
    uint32_t nb;
};

__device__ __forceinline__ Tfq5gItem tfq5g_item(
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    uint32_t experts, uint32_t pick_stride, uint32_t top_k, uint32_t out_slot_stride,
    uint32_t* s_row, uint32_t* s_slot, uint32_t* s_out
) {
    uint32_t it = blockIdx.y;
    if (static_cast<int32_t>(it) >= __ldg(counts)) return {-1, 0u};
    int32_t eid = __ldg(items + 3u * it);
    uint32_t first = static_cast<uint32_t>(__ldg(items + 3u * it + 1u));
    uint32_t raw = min(static_cast<uint32_t>(__ldg(items + 3u * it + 2u)), kTfq5gRows);
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts || raw == 0u) return {-1, 0u};
    __shared__ uint32_t s_nb;
    uint32_t tid = threadIdx.x;
    if (tid < 32u) {
        uint32_t pair = tid < raw ? static_cast<uint32_t>(__ldg(members + first + tid)) : 0u;
        uint32_t row = pair / pick_stride, s = pair - row * pick_stride;
        bool ok = tid < raw && s < top_k;
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, ok), at = __popc(mask & ((1u << tid) - 1u));
        if (ok) {
            s_row[at] = row;
            s_slot[at] = row * top_k + s;
            s_out[at] = row * out_slot_stride + s;
        }
        if (tid == 0u) s_nb = __popc(mask);
    }
    __syncthreads();
    return {s_nb == 0u ? -1 : eid, s_nb};
}

// Zeroes rows nb.. of both s_x halves: the blocks sum them unguarded, and the rotations never write them.
__device__ __forceinline__ void tfq5g_zero_tail(float* s_x, uint32_t nb) {
    for (uint32_t i = nb * 32u + threadIdx.x; i < 2u * kTfq5gRows * 32u; i += 256u) {
        uint32_t h = i / (kTfq5gRows * 32u), j = i - h * kTfq5gRows * 32u;
        if (j >= nb * 32u) reinterpret_cast<float4*>(s_x)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// su * x -> FWHT-128 for an input block of the item's rows into s_x, each quad lane's 2t, 2t+1, 2t+8, 2t+9 adjacent.
__device__ __forceinline__ void tfq5g_rotate(
    const void* __restrict__ x, uint64_t ldx, const uint32_t* s_row, uint32_t nb, uint32_t col0,
    const uint16_t* __restrict__ su_sv, uint32_t su_off, bool has_su, uint32_t in_f32, float* s_x,
    uint32_t warp, uint32_t lane
) {
    uint32_t col = col0 + lane * 4u, j = (lane & 3u) * 4u, at = (lane >> 2) * 16u + (j & 7u) * 2u + (j >> 3) * 2u;
    for (uint32_t r = warp; r < nb; r += 8u) {
        float4 v = tfq5_load4_x(x, static_cast<uint64_t>(s_row[r]) * ldx + col, in_f32);
        v = tfq5m_mul_su(v, su_sv, su_off, col, has_su);
        tfq5_fwht128_simd4(v, lane);
        *reinterpret_cast<float2*>(s_x + r * 128u + at) = make_float2(v.x, v.y);
        *reinterpret_cast<float2*>(s_x + r * 128u + at + 4u) = make_float2(v.z, v.w);
    }
}

// One 128x128 weight block, decoded once, into every row's sums with tfq5m_block_accum's chain (spare rows sum zeros).
template <uint32_t RATE_X2>
__device__ __forceinline__ void tfq5g_block(
    const uint32_t* __restrict__ blk_w, float fsc, const uint16_t* __restrict__ s_lut, const float* s_x,
    uint32_t nb, uint32_t warp, uint32_t lane, float (&lo)[kTfq5gRows], float (&hi)[kTfq5gRows]
) {
    constexpr uint32_t tw = 4u * RATE_X2;
    uint32_t t = lane & 3u;
    float blo[kTfq5gRows], bhi[kTfq5gRows];
    #pragma unroll
    for (uint32_t r = 0u; r < kTfq5gRows; ++r) { blo[r] = 0.0f; bhi[r] = 0.0f; }
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint16_t w[8];
        tfq5_decode_f16<RATE_X2>(blk_w + (8u * tc8 + warp) * tw, lane, s_lut, w);
        float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&w[0]));
        float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&w[2]));
        float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&w[4]));
        float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&w[6]));
        #pragma unroll
        for (uint32_t r = 0u; r < kTfq5gRows; ++r) {
            float4 xv = *reinterpret_cast<const float4*>(s_x + r * 128u + tc8 * 16u + 4u * t);
            float2 x01 = make_float2(xv.x, xv.y), x89 = make_float2(xv.z, xv.w);
            blo[r] = fmaf(w01.x, x01.x, fmaf(w01.y, x01.y, fmaf(w23.x, x89.x, fmaf(w23.y, x89.y, blo[r]))));
            bhi[r] = fmaf(w45.x, x01.x, fmaf(w45.y, x01.y, fmaf(w67.x, x89.x, fmaf(w67.y, x89.y, bhi[r]))));
        }
    }
    #pragma unroll
    for (uint32_t r = 0u; r < kTfq5gRows; ++r) {
        lo[r] = fmaf(blo[r], fsc, lo[r]);
        hi[r] = fmaf(bhi[r], fsc, hi[r]);
    }
}

__device__ __forceinline__ void tfq5g_block_dispatch(
    uint32_t rate_x2, const uint32_t* __restrict__ row_w, uint32_t bc, float fsc, const uint16_t* __restrict__ s_lut,
    const float* s_x, uint32_t nb, uint32_t warp, uint32_t lane, float (&lo)[kTfq5gRows], float (&hi)[kTfq5gRows]
) {
    const uint32_t* blk_w = row_w + static_cast<uint64_t>(bc) * (256ull * rate_x2);
    switch (rate_x2) {
        case 3u:  tfq5g_block<3>(blk_w, fsc, s_lut, s_x, nb, warp, lane, lo, hi); break;
        case 4u:  tfq5g_block<4>(blk_w, fsc, s_lut, s_x, nb, warp, lane, lo, hi); break;
        case 5u:  tfq5g_block<5>(blk_w, fsc, s_lut, s_x, nb, warp, lane, lo, hi); break;
        case 6u:  tfq5g_block<6>(blk_w, fsc, s_lut, s_x, nb, warp, lane, lo, hi); break;
        case 7u:  tfq5g_block<7>(blk_w, fsc, s_lut, s_x, nb, warp, lane, lo, hi); break;
        case 8u:  tfq5g_block<8>(blk_w, fsc, s_lut, s_x, nb, warp, lane, lo, hi); break;
        case 9u:  tfq5g_block<9>(blk_w, fsc, s_lut, s_x, nb, warp, lane, lo, hi); break;
        case 10u: tfq5g_block<10>(blk_w, fsc, s_lut, s_x, nb, warp, lane, lo, hi); break;
        default: break;
    }
}

// The rows' sums over input blocks [bc0, bc1), rotating the next block into s_x's other half, then the two shuffles.
__device__ __forceinline__ void tfq5g_span(
    const void* __restrict__ x, uint64_t ldx, const uint32_t* s_row, uint32_t nb, uint32_t bc0, uint32_t bc1,
    const uint16_t* __restrict__ su_sv, uint32_t su_off, bool has_su, uint32_t in_f32, uint32_t rate_x2,
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc, const uint16_t* __restrict__ s_lut,
    float* s_x, uint32_t warp, uint32_t lane, float (&lo)[kTfq5gRows], float (&hi)[kTfq5gRows]
) {
    #pragma unroll
    for (uint32_t r = 0u; r < kTfq5gRows; ++r) { lo[r] = 0.0f; hi[r] = 0.0f; }
    tfq5g_rotate(x, ldx, s_row, nb, bc0 * 128u, su_sv, su_off, has_su, in_f32, s_x, warp, lane);
    __syncthreads();
    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        float* cur = s_x + ((bc - bc0) & 1u) * (kTfq5gRows * 128u);
        float* nxt = s_x + ((bc - bc0 + 1u) & 1u) * (kTfq5gRows * 128u);
        if (bc + 1u < bc1)
            tfq5g_rotate(x, ldx, s_row, nb, (bc + 1u) * 128u, su_sv, su_off, has_su, in_f32, nxt, warp, lane);
        float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc]));
        tfq5g_block_dispatch(rate_x2, row_w, bc, fsc, s_lut, cur, nb, warp, lane, lo, hi);
        __syncthreads();
    }
    #pragma unroll
    for (uint32_t r = 0u; r < kTfq5gRows; ++r) {
        lo[r] += __shfl_xor_sync(0xFFFFFFFFu, lo[r], 1); lo[r] += __shfl_xor_sync(0xFFFFFFFFu, lo[r], 2);
        hi[r] += __shfl_xor_sync(0xFFFFFFFFu, hi[r], 1); hi[r] += __shfl_xor_sync(0xFFFFFFFFu, hi[r], 2);
    }
}

// Grouped gate or up (x = 2 * out block + projection): sums[slot][projection][inter], splits added in split order.
extern "C" __global__ __launch_bounds__(256) void tf_tfq5_moe_gu_grouped(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut_f16, const void* __restrict__ x,
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    float* __restrict__ sums, uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t x_stride, uint32_t nsplit, uint32_t flags
) {
    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ alignas(16) float s_x[2 * kTfq5gRows * 128];
    __shared__ alignas(16) float s_tot[kTfq5gRows * 128];
    __shared__ uint32_t s_row[kTfq5gRows], s_slot[kTfq5gRows], s_out[kTfq5gRows];
    Tfq5gItem item = tfq5g_item(items, counts, members, experts, pick_stride, top_k, 0u, s_row, s_slot, s_out);
    if (item.eid < 0) return;

    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, nb = item.nb;
    uint32_t br = blockIdx.x >> 1, up = blockIdx.x & 1u;
    tfq5g_zero_tail(s_x, nb);
    reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    Tfq5ExpertMeta em = metas[item.eid];
    uint32_t nbc = dims >> 7, per = nbc / nsplit, in_f32 = flags & 1u;
    uint32_t rate = up ? em.up_rate_x2 : em.gate_rate_x2;
    uint32_t su_off = up ? em.up_su_off : em.gate_su_off;
    bool has_su = (em.flags & (up ? 4u : 1u)) != 0u;
    const uint32_t* row_w =
        words + (up ? em.up_word_off : em.gate_word_off) + static_cast<uint64_t>(br) * nbc * (256ull * rate);
    const uint16_t* row_sc = scales + (up ? em.up_sc_off : em.gate_sc_off) + static_cast<uint64_t>(br) * nbc;

    uint32_t g = lane >> 2, t = lane & 3u, o = warp * 16u + g;
    float lo[kTfq5gRows], hi[kTfq5gRows];
    for (uint32_t z = 0u; z < nsplit; ++z) {
        tfq5g_span(x, x_stride, s_row, nb, z * per, z * per + per, su_sv, su_off, has_su, in_f32, rate, row_w, row_sc,
                   s_lut, s_x, warp, lane, lo, hi);
        if (t == 0u) {
            #pragma unroll
            for (uint32_t r = 0u; r < kTfq5gRows; ++r) {
                if (r < nb) {
                    float* p = s_tot + r * 128u + o;
                    p[0] = z == 0u ? lo[r] : p[0] + lo[r];
                    p[8] = z == 0u ? hi[r] : p[8] + hi[r];
                }
            }
        }
    }
    __syncthreads();
    for (uint32_t i = tid; i < nb * 32u; i += 256u) {
        uint32_t r = i >> 5, c = (i & 31u) * 4u;
        float* dst = sums + (static_cast<uint64_t>(s_slot[r]) * 2u + up) * inter + br * 128u + c;
        *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(s_tot + r * 128u + c);
    }
}

// Ends gate/up sums as tf_tfq5_moe_gu_swiglu does into act[slot][inter]; zeroes ey rows of pairs without an expert.
extern "C" __global__ __launch_bounds__(32) void tf_tfq5_moe_finish_grouped(
    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas,
    const int32_t* __restrict__ picks, const float* __restrict__ sums, float* __restrict__ act, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t pick_stride,
    uint32_t out_slot_stride, uint32_t act_mode, float param0, float param1, uint32_t flags
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y, lane = threadIdx.x;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) {
        uint32_t out_f32 = (flags >> 1) & 1u;
        uint64_t base = (static_cast<uint64_t>(row) * out_slot_stride + s) * dims;
        for (uint32_t col = (br * 32u + lane) * 4u; col < dims; col += gridDim.x * 128u) {
            tfq5_store4_y(ey, base + col, make_float4(0.0f, 0.0f, 0.0f, 0.0f), out_f32);
        }
        return;
    }
    Tfq5ExpertMeta em = metas[eid];
    bool g_has_sv = (em.flags & 2u) != 0u, u_has_sv = (em.flags & 8u) != 0u;
    const float* p = sums + static_cast<uint64_t>(slot_flat) * 2u * inter + br * 128u + lane * 4u;
    float4 vg = *reinterpret_cast<const float4*>(p);
    float4 vu = *reinterpret_cast<const float4*>(p + inter);
    tfq5_fwht128_simd4(vg, lane);
    tfq5_fwht128_simd4(vu, lane);
    uint32_t col = br * 128u + lane * 4u;
    vg = tfq5m_mul_su(vg, su_sv, em.gate_sv_off, col, g_has_sv);
    vu = tfq5m_mul_su(vu, su_sv, em.up_sv_off, col, u_has_sv);
    float4 va = make_float4(
        tfq5m_activate(vg.x, vu.x, act_mode, param0, param1),
        tfq5m_activate(vg.y, vu.y, act_mode, param0, param1),
        tfq5m_activate(vg.z, vu.z, act_mode, param0, param1),
        tfq5m_activate(vg.w, vu.w, act_mode, param0, param1)
    );
    tfq5_store4_y(act, static_cast<uint64_t>(slot_flat) * inter + col, va, (flags >> 2) & 1u);
}

// Grouped down: each pair's activations act[slot][inter] -> sums -> inv-FWHT -> sv -> ey[row, slot, dims].
extern "C" __global__ __launch_bounds__(256) void tf_tfq5_moe_down_grouped(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut_f16, const float* __restrict__ act,
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    void* __restrict__ ey, uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t out_slot_stride, uint32_t flags
) {
    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ alignas(16) float s_x[2 * kTfq5gRows * 128];
    __shared__ uint32_t s_row[kTfq5gRows], s_slot[kTfq5gRows], s_out[kTfq5gRows];
    Tfq5gItem item =
        tfq5g_item(items, counts, members, experts, pick_stride, top_k, out_slot_stride, s_row, s_slot, s_out);
    if (item.eid < 0) return;

    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, nb = item.nb, br = blockIdx.x;
    tfq5g_zero_tail(s_x, nb);
    reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    Tfq5ExpertMeta em = metas[item.eid];
    uint32_t nbc = inter >> 7, out_f32 = (flags >> 1) & 1u;
    bool d_has_su = (em.flags & 16u) != 0u, d_has_sv = (em.flags & 32u) != 0u;
    const uint32_t* row_w = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
    const uint16_t* row_sc = scales + em.down_sc_off + static_cast<uint64_t>(br) * nbc;

    float lo[kTfq5gRows], hi[kTfq5gRows];
    tfq5g_span(act, inter, s_slot, nb, 0u, nbc, su_sv, em.down_su_off, d_has_su, (flags >> 2) & 1u, em.down_rate_x2, row_w,
               row_sc, s_lut, s_x, warp, lane, lo, hi);
    uint32_t g = lane >> 2, t = lane & 3u;
    if (t == 0u) {
        #pragma unroll
        for (uint32_t r = 0u; r < kTfq5gRows; ++r) {
            if (r < nb) {
                s_x[r * 128u + warp * 16u + g] = lo[r];
                s_x[r * 128u + warp * 16u + g + 8u] = hi[r];
            }
        }
    }
    __syncthreads();
    uint32_t col = br * 128u + lane * 4u;
    for (uint32_t r = warp; r < nb; r += 8u) {
        float4 vy = *reinterpret_cast<const float4*>(s_x + r * 128u + lane * 4u);
        tfq5_fwht128_simd4(vy, lane);
        vy = tfq5m_mul_su(vy, su_sv, em.down_sv_off, col, d_has_sv);
        tfq5_store4_y(ey, static_cast<uint64_t>(s_out[r]) * dims + col, vy, out_f32);
    }
}
