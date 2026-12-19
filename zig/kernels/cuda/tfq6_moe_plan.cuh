// Up to 512 slots of routed experts grouped by expert through a plan; each row keeps its one-row launch's bytes.
#pragma once
#include "tfq6_moe_group.cuh"

constexpr uint32_t TFQ6P_SLOTS = 512u;

// One group: the expert (-1: an empty slot), its rows' count and slots (unused entries repeat the first).
struct Tfq6Group {
    int32_t eid;
    uint32_t n;
    uint32_t slot[TFQ6G_MAX];
};

// One block of 512 threads lists tfq6g_find's groups in the order of their heads; count[0] is how many there are.
extern "C" __global__ __launch_bounds__(512) void tf_tfq6_moe_plan(
    const int32_t* __restrict__ picks, uint32_t slots, uint32_t top_k, uint32_t pick_stride, uint32_t experts,
    Tfq6Group* __restrict__ plan, uint32_t* __restrict__ count
) {
    __shared__ int32_t es[TFQ6P_SLOTS];
    __shared__ uint32_t hs[TFQ6P_SLOTS];
    uint32_t i = threadIdx.x;
    int32_t e = -1 - static_cast<int32_t>(i);
    if (i < slots) {
        uint32_t r = i / top_k, s = i - r * top_k;
        int32_t v = picks[static_cast<uint64_t>(r) * pick_stride + s];
        if (v >= 0 && static_cast<uint32_t>(v) < experts) e = v;
    }
    es[i] = e;
    __syncthreads();
    uint32_t rank = 0u;
    for (uint32_t j = 0u; j < i; ++j) rank += es[j] == e ? 1u : 0u;
    bool head = i < slots && rank % TFQ6G_MAX == 0u;
    hs[i] = head ? 1u : 0u;
    uint32_t total = static_cast<uint32_t>(__syncthreads_count(head));
    if (head) {
        uint32_t g = 0u;
        for (uint32_t j = 0u; j < i; ++j) g += hs[j];
        Tfq6Group grp;
        grp.eid = e < 0 ? -1 : e;
        grp.n = 1u;
        #pragma unroll
        for (uint32_t k = 0u; k < TFQ6G_MAX; ++k) grp.slot[k] = i;
        for (uint32_t j = i + 1u; j < slots && grp.n < TFQ6G_MAX; ++j) {
            if (es[j] == e) grp.slot[grp.n++] = j;
        }
        plan[g] = grp;
    }
    if (i == 0u) count[0] = total;
}

// tf_tfq6_moe_gu_group on a plan's groups: grid (inter / 128, slots, 2); blocks past the last group return.
extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_gu_plan(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ x, const Tfq6Group* __restrict__ plan, const uint32_t* __restrict__ count,
    float* __restrict__ pre, uint32_t dims, uint32_t inter, uint32_t top_k, uint32_t x_stride, uint32_t flags
) {
    if (blockIdx.y >= count[0]) return;
    const Tfq6Group grp = plan[blockIdx.y];
    if (grp.eid < 0) return;
    __shared__ alignas(16) float sx[8u * TFQ6G_MAX][128];
    __shared__ float sy[TFQ6G_MAX * 128u];
    __shared__ Tfq6ExpertMeta s_em;
    if (threadIdx.x == 0u) s_em = metas[grp.eid];
    __syncthreads();
    uint32_t slot[TFQ6G_MAX];
    #pragma unroll
    for (uint32_t k = 0u; k < TFQ6G_MAX; ++k) slot[k] = grp.slot[k];
    uint32_t br = blockIdx.x, pass = blockIdx.z;
    switch (grp.n) {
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

// tf_tfq6_moe_down_group on a plan's groups: grid (dims / 128, slots). An empty slot writes zero.
extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_down_plan(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ act_in, const Tfq6Group* __restrict__ plan, const uint32_t* __restrict__ count,
    void* __restrict__ ey, uint32_t dims, uint32_t inter, uint32_t top_k, uint32_t out_slot_stride, uint32_t flags
) {
    if (blockIdx.y >= count[0]) return;
    const Tfq6Group grp = plan[blockIdx.y];
    uint32_t br = blockIdx.x;
    uint32_t slot[TFQ6G_MAX];
    #pragma unroll
    for (uint32_t k = 0u; k < TFQ6G_MAX; ++k) slot[k] = grp.slot[k];
    if (grp.eid < 0) {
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
    if (threadIdx.x == 0u) s_em = metas[grp.eid];
    __syncthreads();
    switch (grp.n) {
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
