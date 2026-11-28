#pragma once
// TFQ3 routed experts grouped by expert: an item's weights decode once for up to R rows, summed in the per-pair order.
#include "tfq3_common.cuh"

// A router item: its expert, its first member and its rows. A member is a routed pair, row * pick_stride + slot.
struct Tfq3Item {
    uint32_t expert, first, count;
};

// A pair's own row, row * top_k + slot: where gate / up writes its activations and down reads them.
__device__ __forceinline__ uint32_t tfq3_pair_row(uint32_t member, uint32_t pick_stride, uint32_t top_k) {
    uint32_t row = member / pick_stride;
    return row * top_k + (member - row * pick_stride);
}

// tf_tfq3_moe_gu_swiglu's epilogue for 128 outputs: inv-FWHT-128 -> SwiGLU -> fwd-FWHT-128 -> activations at `dst`.
__device__ __forceinline__ void tfq3_group_swiglu(
    float4 gv, float4 uv, uint32_t r0, uint32_t lane, float lim, uint32_t act_mode, __half* dst
) {
    tfq3_fwht128_simd4(gv, lane);
    tfq3_fwht128_simd4(uv, lane);
    auto act = [&](float g, float u, uint32_t i) {
        return tfq3_glu(g * tfq3_sgn(0x9E3779B9u, i), u * tfq3_sgn(0x9E3779B9u, i), lim, act_mode) *
               tfq3_sgn(0x12345678u, i);
    };
    float4 z;
    z.x = act(gv.x, uv.x, r0 + lane +  0u);
    z.y = act(gv.y, uv.y, r0 + lane + 32u);
    z.z = act(gv.z, uv.z, r0 + lane + 64u);
    z.w = act(gv.w, uv.w, r0 + lane + 96u);
    tfq3_fwht128_simd4(z, lane);
    dst[lane +  0u] = __float2half(z.x);
    dst[lane + 32u] = __float2half(z.y);
    dst[lane + 64u] = __float2half(z.z);
    dst[lane + 96u] = __float2half(z.w);
}

// A thread's share of one 128-column slice of the item's rows: N loads of four values, stored as fp32 [row][128].
template <uint32_t N>
struct Tfq3Slice {
    uint2 v[N];
    template <typename RowOf>
    __device__ __forceinline__ void load(
        const __half* __restrict__ X, uint32_t k, uint32_t bc, uint32_t tid, uint32_t count, RowOf row_of
    ) {
        #pragma unroll
        for (uint32_t i = 0u; i < N; ++i) {
            uint32_t u = tid + i * 256u;
            if (u >= count * 32u) continue;
            const __half* at = X + static_cast<uint64_t>(row_of(u >> 5)) * k + (bc << 7) + ((u & 31u) << 2);
            v[i] = *reinterpret_cast<const uint2*>(at);
        }
    }
    __device__ __forceinline__ void store(float* rows, uint32_t count, uint32_t tid) const {
        #pragma unroll
        for (uint32_t i = 0u; i < N; ++i) {
            uint32_t u = tid + i * 256u;
            if (u >= count * 32u) continue;
            float2 a = __half22float2(tfq3_u32_to_h2(v[i].x)), b = __half22float2(tfq3_u32_to_h2(v[i].y));
            reinterpret_cast<float4*>(rows)[u] = make_float4(a.x, a.y, b.x, b.y);
        }
    }
};

// A lane's packed weight words for one slice, and the 64 weights they decode to, in tfq3_mv_range1's order.
template <uint32_t BITS>
struct Tfq3Words {
    uint32_t w[BITS * 2u];
    __device__ __forceinline__ void load(const uint32_t* __restrict__ w_base, uint32_t bc, uint32_t lane) {
        if constexpr (BITS == 4u) {
            const uint4* w4 = reinterpret_cast<const uint4*>(w_base);
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                uint4 v = __ldg(&w4[(bc * 2u + h) * 32u + lane]);
                w[h * 4u] = v.x;
                w[h * 4u + 1u] = v.y;
                w[h * 4u + 2u] = v.z;
                w[h * 4u + 3u] = v.w;
            }
        } else {
            const uint32_t* blk = w_base + static_cast<uint64_t>(bc) * (BITS * 2u) * 32ull + lane;
            #pragma unroll
            for (uint32_t i = 0u; i < BITS * 2u; ++i) w[i] = __ldg(&blk[i * 32u]);
        }
    }
    __device__ __forceinline__ void decode(const Tfq3Tables* __restrict__ T, uint32_t& st, float2 (&q)[8][4]) const {
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t* p = w + h * BITS;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                __half2 q0a, q0b, q1a, q1b;
                if constexpr (BITS == 4u) {
                    tfq3_q8_4b(st, p[j], T, q0a, q0b, q1a, q1b);
                } else if constexpr (BITS == 3u) {
                    uint32_t m24 = j == 0u   ? p[0] >> 8
                                   : j == 1u ? ((p[0] << 16) | (p[1] >> 16)) & 0xFFFFFFu
                                   : j == 2u ? ((p[1] << 8) | (p[2] >> 24)) & 0xFFFFFFu
                                             : p[2] & 0xFFFFFFu;
                    tfq3_q8_3b(st, m24, T, q0a, q0b, q1a, q1b);
                } else {
                    uint32_t hi = j == 0u ? p[0] >> 24 : j == 3u ? p[3] & 255u : (p[j] >> (j == 1u ? 16 : 8)) & 255u;
                    uint32_t lo = j == 3u ? p[4] : (p[j] << (8u * (j + 1u))) | (p[j + 1u] >> (24u - 8u * j));
                    tfq3_q8_5b(st, hi, lo, T, q0a, q0b, q1a, q1b);
                }
                float2* out = q[h * 4u + j];
                out[0] = __half22float2(q0a);
                out[1] = __half22float2(q0b);
                out[2] = __half22float2(q1a);
                out[3] = __half22float2(q1b);
            }
        }
    }
};

// NM matrices over the rows in tfq3_mv_range1's sum order: `rows` holds this k slice and the next, `sums` [NM][R][256].
template <uint32_t BITS, uint32_t R, uint32_t NM, typename RowOf>
__device__ __forceinline__ void tfq3_group_sums(
    const uint32_t* const (&w_base)[NM], const __half* const (&sc_base)[NM], uint32_t n_bc,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X, uint32_t k, uint32_t count, RowOf row_of,
    float* rows, float2* sums
) {
    uint32_t tid = threadIdx.x, lane = tid & 31u, st[NM];
    int2 home = tfq3_frag_home(lane);
    Tfq3Slice<(R * 32u + 255u) / 256u> next;
    Tfq3Words<BITS> words[NM];
    next.load(X, k, 0u, tid, count, row_of);
    #pragma unroll
    for (uint32_t m = 0u; m < NM; ++m) {
        st[m] = tfq3_init_st<BITS>(w_base[m], 0u, lane);
        words[m].load(w_base[m], 0u, lane);
    }
    next.store(rows, count, tid);
    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        const float* cur = rows + (bc & 1u) * R * 128u;
        bool more = bc + 1u < n_bc;
        __syncthreads();
        if (more) next.load(X, k, bc + 1u, tid, count, row_of);
        #pragma unroll
        for (uint32_t m = 0u; m < NM; ++m) {
            float2 q[8][4];
            words[m].decode(T, st[m], q);
            if (more) words[m].load(w_base[m], bc + 1u, lane);
            if (m == 0u && more) next.store(rows + ((bc + 1u) & 1u) * R * 128u, count, tid);
            float sc = __half2float(__ldg(&sc_base[m][bc]));
            for (uint32_t r = 0u; r < count; ++r) {
                float b0 = 0.0f, b1 = 0.0f;
                #pragma unroll
                for (uint32_t s = 0u; s < 8u; ++s) {
                    float4 x = *reinterpret_cast<const float4*>(cur + r * 128u + s * 16u + home.x);
                    b0 = fmaf(q[s][0].x, x.x, fmaf(q[s][0].y, x.y, fmaf(q[s][1].x, x.z, fmaf(q[s][1].y, x.w, b0))));
                    b1 = fmaf(q[s][2].x, x.x, fmaf(q[s][2].y, x.y, fmaf(q[s][3].x, x.z, fmaf(q[s][3].y, x.w, b1))));
                }
                float2* at = sums + (m * R + r) * 256u + tid;
                float2 acc = bc != 0u ? *at : make_float2(0.0f, 0.0f);
                *at = make_float2(fmaf(b0, sc, acc.x), fmaf(b1, sc, acc.y));
            }
        }
    }
}

// tfq3_mv_range1's cross-lane sums, each row's 128 outputs laid out in `plane` [row][128].
__device__ __forceinline__ void tfq3_group_plane(const float2* sums, float* plane, uint32_t count) {
    uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    int2 home = tfq3_frag_home(lane);
    for (uint32_t r = 0u; r < count; ++r) {
        float2 a = sums[r * 256u + tid];
        a.x += __shfl_xor_sync(0xFFFFFFFFu, a.x, 1);
        a.x += __shfl_xor_sync(0xFFFFFFFFu, a.x, 8);
        a.y += __shfl_xor_sync(0xFFFFFFFFu, a.y, 1);
        a.y += __shfl_xor_sync(0xFFFFFFFFu, a.y, 8);
        if ((lane & 9u) == 0u) {
            uint32_t at = r * 128u + sg * 16u + home.y;
            plane[at] = a.x;
            plane[at + 8u] = a.y;
        }
    }
}

// Gate and up -> inv-FWHT-128 -> SwiGLU -> fwd-FWHT-128 -> act_rot[row * top_k + slot, inter].
template <uint32_t BITS, uint32_t R>
__device__ void tfq3_group_gu(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta& em,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, Tfq3Item item, const int* __restrict__ members,
    __half* __restrict__ act_rot, uint32_t dims, uint32_t inter, uint32_t top_k, uint32_t pick_stride, float lim,
    uint32_t act_mode, unsigned char* smem
) {
    uint32_t br = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u, r0 = br * 128u, n_bc = dims >> 7;
    float* rows = reinterpret_cast<float*>(smem);
    float2* sums = reinterpret_cast<float2*>(rows + 2u * R * 128u);
    uint64_t at = static_cast<uint64_t>(br * 8u + sg) * n_bc * (BITS * 2u) * 32ull;
    const uint32_t* w[2] = {W + em.gate_word_off + at, W + em.up_word_off + at};
    const __half* sc[2] = {scales + em.gate_sc_off + static_cast<uint64_t>(br) * n_bc,
                           scales + em.up_sc_off + static_cast<uint64_t>(br) * n_bc};
    auto token_row = [&](uint32_t m) { return static_cast<uint32_t>(members[item.first + m]) / pick_stride; };
    tfq3_group_sums<BITS, R, 2u>(w, sc, n_bc, T, X_rot, dims, item.count, token_row, rows, sums);
    __syncthreads();
    float* gate = rows;
    float* up = rows + R * 128u;
    tfq3_group_plane(sums, gate, item.count);
    tfq3_group_plane(sums + R * 256u, up, item.count);
    __syncthreads();
    for (uint32_t m = sg; m < item.count; m += 8u) {
        uint32_t pair = tfq3_pair_row(members[item.first + m], pick_stride, top_k);
        const float* g = gate + m * 128u;
        const float* u = up + m * 128u;
        float4 gv = make_float4(g[lane], g[lane + 32u], g[lane + 64u], g[lane + 96u]);
        float4 uv = make_float4(u[lane], u[lane + 32u], u[lane + 64u], u[lane + 96u]);
        tfq3_group_swiglu(gv, uv, r0, lane, lim, act_mode, act_rot + static_cast<uint64_t>(pair) * inter + r0);
    }
}

// Down -> inv-FWHT-128 -> ey[row, slot, dims] (bf16 or f32).
template <uint32_t BITS, uint32_t R>
__device__ void tfq3_group_down(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta& em,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, Tfq3Item item,
    const int* __restrict__ members, void* __restrict__ ey, uint32_t dims, uint32_t inter, uint32_t top_k,
    uint32_t pick_stride, uint32_t out_slot_stride, uint32_t out_f32, unsigned char* smem
) {
    uint32_t br = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u, r0 = br * 128u, n_bc = inter >> 7;
    float* rows = reinterpret_cast<float*>(smem);
    float2* sums = reinterpret_cast<float2*>(rows + 2u * R * 128u);
    uint64_t at = static_cast<uint64_t>(br * 8u + sg) * n_bc * (BITS * 2u) * 32ull;
    const uint32_t* w[1] = {W + em.down_word_off + at};
    const __half* sc[1] = {scales + em.down_sc_off + static_cast<uint64_t>(br) * n_bc};
    auto pair_row = [&](uint32_t m) { return tfq3_pair_row(members[item.first + m], pick_stride, top_k); };
    tfq3_group_sums<BITS, R, 1u>(w, sc, n_bc, T, act_rot, inter, item.count, pair_row, rows, sums);
    __syncthreads();
    tfq3_group_plane(sums, rows, item.count);
    __syncthreads();
    for (uint32_t m = sg; m < item.count; m += 8u) {
        uint32_t p = members[item.first + m], row = p / pick_stride, slot = p - row * pick_stride;
        const float* y = rows + m * 128u;
        float4 v = make_float4(y[lane], y[lane + 32u], y[lane + 64u], y[lane + 96u]);
        tfq3_fwht128_simd4(v, lane);
        uint64_t base = (static_cast<uint64_t>(row) * out_slot_stride + slot) * dims + r0;
        tfq3_store(ey, base + lane +  0u, v.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), out_f32);
        tfq3_store(ey, base + lane + 32u, v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), out_f32);
        tfq3_store(ey, base + lane + 64u, v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), out_f32);
        tfq3_store(ey, base + lane + 96u, v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), out_f32);
    }
}
