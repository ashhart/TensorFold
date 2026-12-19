// Decode router glue, arithmetic of exl3/experts.cu (blob 8ce66ca83bce); -O3, fmad on, ftz off; R <= 64, K == 5120.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "common/cp_async.cuh"

namespace dsv41_router_glue {
constexpr int THREADS = 1024;
constexpr int WARPS = THREADS / 32;
constexpr int MAX_E = 512;
constexpr int MAX_PICKS = 64 * 9;
constexpr float HAD_SCALE = 0.08838834764831845f;

// Verbatim arithmetic from tf_exl3_experts::fwht128 at the source above.
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
}

// Integer-equal to upstream group_kernel (histogram, id scan, earlier equal picks; duplicates past maxm truncated).
__device__ __forceinline__ void group_rows(const int* pick, int* uids, int* ucount,
                                          int* members, int R, int slots, int E, int maxm) {
    __shared__ int picks[MAX_PICKS], count[MAX_E], place[MAX_E], warp_tot[WARPS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = R * slots;
    const int my_pick = (tid < n) ? pick[tid] : -1;
    if (tid < n) picks[tid] = my_pick;
    if (tid < E) count[tid] = 0;
    __syncthreads();
    if (my_pick >= 0 && my_pick < E) atomicAdd(count + my_pick, 1);
    __syncthreads();
    const int used = tid < E && count[tid] > 0;
    int inc = used;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        const int v = warp_tot[lane];
        int s = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        warp_tot[lane] = s - v;
        if (lane == 31) ucount[0] = s;
    }
    __syncthreads();
    if (used) {
        const int p = warp_tot[warp] + inc - used;
        uids[p] = tid;
        place[tid] = p;
    }
    __syncthreads();
    if (my_pick >= 0 && my_pick < E) {
        int rank = 0;
        for (int q = 0; q < tid; ++q) rank += picks[q] == my_pick;
        if (rank < maxm) {
            const uint32_t utid = static_cast<uint32_t>(tid), uslots = static_cast<uint32_t>(slots);
            const uint32_t r_idx = (uslots == 7u) ? (utid / 7u) : ((uslots == 4u) ? (utid >> 2) : (utid / uslots));
            const uint32_t s_idx = utid - r_idx * uslots;
            members[(size_t)place[my_pick] * maxm + rank] = static_cast<int>(r_idx * 32u + s_idx);
        }
    }
    if (used)
        for (int j = count[tid]; j < maxm; ++j) members[(size_t)place[tid] * maxm + j] = -1;
}
}  // namespace dsv41_router_glue

// One CTA, block 1024, no dynamic shared memory. Same argument order as group.
extern "C" __global__ void __launch_bounds__(1024) router_group(
    const int* pick, int* uids, int* ucount, int* members, int R, int slots, int E, int maxm) {
    dsv41_router_glue::group_rows(pick, uids, ucount, members, R, slots, E, maxm);
}

// grid.x = 1 + ceil(R slots (K / 128) / 32), block 1024: CTA 0 groups, other warps pair suh0->out0 and suh1->out1.
extern "C" __global__ void __launch_bounds__(1024) router_group_rot(
    const uint16_t* x, int x_stride, const int* pick, const half* suh0, const half* suh1,
    half* out0, half* out1, int* uids, int* ucount, int* members,
    int R, int K, int slots, int E, int maxm) {
    using namespace dsv41_router_glue;
    if (blockIdx.x == 0) {
        group_rows(pick, uids, ucount, members, R, slots, E, maxm);
        return;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t ut = static_cast<uint32_t>(blockIdx.x - 1) * static_cast<uint32_t>(WARPS) + static_cast<uint32_t>(warp);
    const uint32_t uslots = static_cast<uint32_t>(slots);
    const uint32_t uP = static_cast<uint32_t>(R) * uslots;
    const uint32_t ublocks = static_cast<uint32_t>(K >> 7);
    if (ut >= uP * ublocks) return;

    const uint32_t blk = ut / uP;
    const uint32_t p = ut - blk * uP;
    const uint32_t row = (uslots == 7u) ? (p / 7u) : ((uslots == 4u) ? (p >> 2) : (p / uslots));
    const int col = static_cast<int>(blk) * 128 + 4 * lane;

    // Issue x (always in [0, R)) alongside pick[p] to overlap both memory trips.
    const uint2 xv = tf_common::ld_u2_evict_last(x + (size_t)row * x_stride + col);
    const int e = pick[p];
    if (e < 0 || e >= E) return;

    const size_t suh_off = (size_t)e * K + col;
    const uint2 sv0 = tf_common::ld_u2_nc_evict_first(suh0 + suh_off);
    const uint2 sv1 = tf_common::ld_u2_nc_evict_first(suh1 + suh_off);

    float xf[4];
    xf[0] = __uint_as_float(xv.x << 16);
    xf[1] = __uint_as_float(xv.x & 0xffff0000u);
    xf[2] = __uint_as_float(xv.y << 16);
    xf[3] = __uint_as_float(xv.y & 0xffff0000u);

    const size_t out_off = (size_t)p * K + col;
    {
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv0.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv0.y));
        float v[4] = { xf[0] * s0.x, xf[1] * s0.y, xf[2] * s1.x, xf[3] * s1.y };
        fwht128(v, lane);
        const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
        const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
        uint2 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        tf_common::st_u2_evict_last(out0 + out_off, ov);
    }
    {
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv1.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv1.y));
        float v[4] = { xf[0] * s0.x, xf[1] * s0.y, xf[2] * s1.x, xf[3] * s1.y };
        fwht128(v, lane);
        const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
        const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
        uint2 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        tf_common::st_u2_evict_last(out1 + out_off, ov);
    }
}
