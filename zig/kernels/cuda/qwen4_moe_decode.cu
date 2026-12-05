// One BF16 row, direct slots; integer dots replace only the padded A8 MMA work.
#include "tfq6_common.cuh"

struct Q4MoeDecodeSm {
    uint32_t x[32];
    float scale;
    alignas(16) float gate[128], up[128];
};

__device__ __forceinline__ void q4_moe_decode_proj(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv,
    uint64_t word_off, uint32_t sc_off, uint32_t su_off, bool has_su, uint32_t rate,
    const void* x, uint64_t row_base, uint32_t k, uint32_t br,
    Q4MoeDecodeSm& sm, float* y, uint32_t warp, uint32_t lane
) {
    Tfq6LaneDesc d = tfq6_make_lane_desc(rate, lane);
    uint32_t nbc = k >> 7, g = lane >> 2, t = lane & 3u;
    float lo = 0.0f, hi = 0.0f;
    const uint32_t* rw = words + word_off + static_cast<uint64_t>(br) * nbc * (256ull * rate);
    const uint16_t* rs = scales + sc_off + static_cast<uint64_t>(br) * nbc;
    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        if (warp == 0u) {
            uint32_t col = bc * 128u + lane * 4u, pk; float sc;
            float4 v = tfq6_load4_x(x, row_base, col, k, 0u);
            v = tfq6_mul_su(v, su_sv, su_off, col, has_su);
            tfq6_fwht128_simd4(v, lane);
            tfq6_quant_a8_warp(v, pk, sc);
            sm.x[lane] = pk;
            if (lane == 0u) sm.scale = sc;
        }
        __syncthreads();
        const uint32_t* block = rw + static_cast<uint64_t>(bc) * (d.tw() << 6);
        int32_t a = 0, b = 0;
        #pragma unroll
        for (uint32_t tc = 0u; tc < 8u; ++tc) {
            uint32_t wl, wh;
            const uint32_t* packed = block + (8u * tc + warp) * d.tw();
            if (rate <= 8u) tfq6_decode_steps_i8_dyn<false>(packed, d, lane, wl, wh);
            else tfq6_decode_steps_i8_dyn<true>(packed, d, lane, wl, wh);
            int32_t x4 = static_cast<int32_t>(sm.x[tc * 4u + t]);
            a = __dp4a(static_cast<int32_t>(wl), x4, a);
            b = __dp4a(static_cast<int32_t>(wh), x4, b);
        }
        // |sum128| <= 128*128*127 = 2,080,768: exact int32 and exact float conversion.
        a += __shfl_xor_sync(0xFFFFFFFFu, a, 1u); b += __shfl_xor_sync(0xFFFFFFFFu, b, 1u);
        a += __shfl_xor_sync(0xFFFFFFFFu, a, 2u); b += __shfl_xor_sync(0xFFFFFFFFu, b, 2u);
        float fsc = __half2float(*reinterpret_cast<const __half*>(&rs[bc])) * d.unit;
        float sc = fsc * sm.scale;
        lo = fmaf(static_cast<float>(a), sc, lo);
        hi = fmaf(static_cast<float>(b), sc, hi);
        __syncthreads();
    }
    if (t == 0u) { y[warp * 16u + g] = lo; y[warp * 16u + g + 8u] = hi; }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(256, 2) void q4_moe_decode_gu(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv,
    const Tfq6ExpertMeta* metas, const void* x, const int32_t* picks, void* act,
    uint32_t dims, uint32_t inter, uint32_t experts
) {
    uint32_t slot = blockIdx.x, br = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    int32_t id = picks[slot];
    if (id < 0 || static_cast<uint32_t>(id) >= experts) return;
    Tfq6ExpertMeta e = metas[id];
    __shared__ Q4MoeDecodeSm sm;
    q4_moe_decode_proj(words, scales, su_sv, e.gate_word_off, e.gate_sc_off,
        e.gate_su_off, (e.flags & 1u) != 0u, e.gate_rate_x2, x, 0u, dims, br, sm, sm.gate, warp, lane);
    q4_moe_decode_proj(words, scales, su_sv, e.up_word_off, e.up_sc_off,
        e.up_su_off, (e.flags & 4u) != 0u, e.up_rate_x2, x, 0u, dims, br, sm, sm.up, warp, lane);
    if (warp == 0u) {
        uint32_t col = br * 128u + lane * 4u;
        float4 g = *reinterpret_cast<const float4*>(sm.gate + lane * 4u);
        float4 u = *reinterpret_cast<const float4*>(sm.up + lane * 4u);
        tfq6_fwht128_simd4(g, lane); tfq6_fwht128_simd4(u, lane);
        g = tfq6_mul_su(g, su_sv, e.gate_sv_off, col, (e.flags & 2u) != 0u);
        u = tfq6_mul_su(u, su_sv, e.up_sv_off, col, (e.flags & 8u) != 0u);
        float4 v = make_float4(tfq6_activate(g.x,u.x,1u,0,0), tfq6_activate(g.y,u.y,1u,0,0),
            tfq6_activate(g.z,u.z,1u,0,0), tfq6_activate(g.w,u.w,1u,0,0));
        tfq6_store4_y(act, static_cast<uint64_t>(slot) * inter, col, inter, v, 0u);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void q4_moe_decode_down(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv,
    const Tfq6ExpertMeta* metas, const void* act, const int32_t* picks, void* out,
    uint32_t dims, uint32_t inter, uint32_t experts
) {
    uint32_t slot = blockIdx.x, br = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    int32_t id = picks[slot];
    if (id < 0 || static_cast<uint32_t>(id) >= experts) {
        if (warp == 0u) tfq6_store4_y(out, static_cast<uint64_t>(slot) * dims, br * 128u + lane * 4u,
            dims, make_float4(0,0,0,0), 0u);
        return;
    }
    Tfq6ExpertMeta e = metas[id];
    __shared__ Q4MoeDecodeSm sm;
    q4_moe_decode_proj(words, scales, su_sv, e.down_word_off, e.down_sc_off,
        e.down_su_off, (e.flags & 16u) != 0u, e.down_rate_x2, act,
        static_cast<uint64_t>(slot) * inter, inter, br, sm, sm.up, warp, lane);
    if (warp == 0u) {
        uint32_t col = br * 128u + lane * 4u;
        float4 v = *reinterpret_cast<const float4*>(sm.up + lane * 4u);
        tfq6_fwht128_simd4(v, lane);
        v = tfq6_mul_su(v, su_sv, e.down_sv_off, col, (e.flags & 32u) != 0u);
        tfq6_store4_y(out, static_cast<uint64_t>(slot) * dims, col, dims, v, 0u);
    }
}
