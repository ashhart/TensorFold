// Many block sums at once in the usual tree (each warp's xor butterfly, then warp 0's over the warp sums), cheaper.
#pragma once

namespace tf_common {

// Lane i gets warp_sum(v[i]) bit for bit: each lane does its own butterfly add, keeping the half its lane bit picks.
template <int N>
__device__ __forceinline__ float warp_sum_scatter(const float (&v)[N]) {
    static_assert(N >= 1 && N <= 32, "a warp scatters at most 32 values");
    const int lane = threadIdx.x & 31;
    float r[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) r[i] = i < N ? v[i] : 0.0f;
#pragma unroll
    for (int o = 16, m = 32; o > 0; o >>= 1, m >>= 1) {
        const bool up = lane & o;  // 32 values: 31 shuffles, not 160; every lane must call, none predicated out
#pragma unroll
        for (int i = 0; i < m / 2; ++i) {
            const float keep = up ? r[i + m / 2] : r[i], send = up ? r[i] : r[i + m / 2];
            r[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    return r[0];
}

// First stage of N block sums: lane i of warp w writes value i's warp sum to sh[i * 32 + w] when live(i).
template <int N, class Live>
__device__ __forceinline__ void block_sums_stage1(const float (&v)[N], float* sh, Live live) {
    const int lane = threadIdx.x & 31;
    const float p = warp_sum_scatter(v);
    if (lane < N && live(lane)) sh[lane * 32 + (threadIdx.x >> 5)] = p;
}

// Second stage, warp 0 alone after a barrier: lane i returns value i's block sum (zeros past the block's warps).
template <int N>
__device__ __forceinline__ float block_sums_stage2(const float* sh) {
    const int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    float r[N];
#pragma unroll
    for (int i = 0; i < N; ++i) r[i] = lane < nw ? sh[i * 32 + lane] : 0.0f;
    return warp_sum_scatter(r);
}

}  // namespace tf_common
