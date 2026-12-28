// Copy of src/tensorfold/cuda/exl3/experts.cu (blob 8ce66ca83bce): sass_check.sh

// EXL3 routed experts, a width per expert: fixed-order splits, slots and butterflies, no atomics, so bit-exact.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>  // what the cut torch includes provided: the fixed-width integers

#include "experts_grouped.cuh"
#include "common/cp_async.cuh"

namespace tf_exl3_experts {

constexpr float HAD_SCALE = 0.08838834764831845f;   // 1 / sqrt(128)

// Vectorized 128-bit streaming load for single-use split-K partials Z (evict_first on Hopper+).
__device__ __forceinline__ float4 ld_z4_evict_first(const float* p) {
    const uint4 u = tf_common::ld_nc_evict_first(reinterpret_cast<const uint4*>(p));
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}

// Vectorized 64-bit streaming load for four FP16 Hadamard scale values (evict_first on Hopper+).
__device__ __forceinline__ void load4_h2f_evict_first(const half* p, float (&out)[4]) {
    const uint2 u = tf_common::ld_u2_nc_evict_first(p);
    half h[4];
    __builtin_memcpy(h, &u, sizeof(h));
#pragma unroll
    for (int j = 0; j < 4; ++j) out[j] = __half2float(h[j]);
}

// Vectorized 64-bit store of four scaled FP32 outputs rounded to FP16.
__device__ __forceinline__ void store4_f2h(half* p, const float (&v)[4], float scale) {
    half h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __float2half_rn(v[j] * scale);
    uint2 u;
    __builtin_memcpy(&u, h, sizeof(u));
    *reinterpret_cast<uint2*>(p) = u;
}

// Grouping in one block: distinct experts (< E) in id order, members row * 32 + slot in row order, -1 after the last.
constexpr int GROUP_THREADS = 1024;
constexpr int GROUP_PER_THREAD = 4;

__global__ void __launch_bounds__(GROUP_THREADS) group_kernel(const int* __restrict__ pick, int* __restrict__ uids,
                                                              int* __restrict__ ucount, int* __restrict__ members,
                                                              int R, int slots, int E, int maxm) {
    extern __shared__ int sh_pick[];
    __shared__ int warp_tot[GROUP_THREADS / 32];
    const int n = R * slots;
    for (int i = threadIdx.x; i < n; i += GROUP_THREADS) sh_pick[i] = pick[i];
    __syncthreads();
    int cnt[GROUP_PER_THREAD];
    int used = 0;
#pragma unroll
    for (int q = 0; q < GROUP_PER_THREAD; ++q) {
        const int e = threadIdx.x * GROUP_PER_THREAD + q;
        int c = 0;
        if (e < E)
            for (int i = 0; i < n; ++i) c += sh_pick[i] == e;
        cnt[q] = c;
        used += c > 0;
    }
    // exclusive scan of `used` over threads
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = used;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int v = warp_tot[lane];
        int s = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        warp_tot[lane] = s - v;                                   // exclusive per warp
        if (lane == 31) ucount[0] = s;
    }
    __syncthreads();
    int place = warp_tot[warp] + inc - used;
#pragma unroll
    for (int q = 0; q < GROUP_PER_THREAD; ++q) {
        if (cnt[q] == 0) continue;
        const int e = threadIdx.x * GROUP_PER_THREAD + q;
        uids[place] = e;
        int j = 0;
        for (int i = 0; i < n && j < maxm; ++i)
            if (sh_pick[i] == e) members[place * maxm + j++] = (i / slots) * 32 + (i % slots);
        for (; j < maxm; ++j) members[place * maxm + j] = -1;
        ++place;
    }
}

// Walsh-Hadamard of 128 values, 4 a lane, fixed butterfly order (strides 1, 2 in registers, 4..64 across lanes).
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

template <typename T> __device__ __forceinline__ float to_f(T v);
template <> __device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float to_f<half>(half v) { return __half2float(v); }

// Vectorized 64-bit load for four reused BF16/FP16 activations (evict_last on Hopper+), scalar fallback if unaligned.
template <typename TIN>
__device__ __forceinline__ void load4_in_evict_last(const TIN* p, float (&out)[4]) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
        const uint2 u = tf_common::ld_u2_evict_last(p);
        TIN q[4];
        __builtin_memcpy(q, &u, sizeof(q));
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = to_f<TIN>(q[j]);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = to_f<TIN>(p[j]);
    }
}

// Program (member row, 128-block of K, matrix): Xh = fp16((x * suh) @ H) for gate and up of every routed slot.
template <typename TIN>
__global__ void rot_in_kernel(const TIN* __restrict__ x, int x_stride, const int* __restrict__ pick,
                              const half* __restrict__ suh0, const half* __restrict__ suh1, half* __restrict__ out0,
                              half* __restrict__ out1, int K, int slots, int E) {
    const int p = blockIdx.x, blk = blockIdx.y, mat = blockIdx.z;
    const int row = p / slots;
    const int e = pick[p];
    if (e < 0 || e >= E) return;
    const int lane = threadIdx.x;
    const half* suh = (mat ? suh1 : suh0) + (size_t)e * K + blk * 128 + 4 * lane;
    const TIN* xr = x + (size_t)row * x_stride + blk * 128 + 4 * lane;
    float xv[4], sv[4], v[4];
    load4_in_evict_last<TIN>(xr, xv);
    load4_h2f_evict_first(suh, sv);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(xv[j], sv[j]);
    fwht128(v, lane);
    half* o = (mat ? out1 : out0) + (size_t)p * K + blk * 128 + 4 * lane;
    store4_f2h(o, v, HAD_SCALE);
}

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Program (row, 128-block of width): ordered splits, rotate, * svh, SwiGLU (0: bf16 roundings, 1: fp32), act -> Xd.
__global__ void gateup_epilogue_kernel(const float* __restrict__ Z, const int* __restrict__ pick,
                                       const half* __restrict__ svh_g, const half* __restrict__ svh_u,
                                       const half* __restrict__ suh_d, half* __restrict__ xd, int P, int N, int SK,
                                       int E, float limit, int act_mode) {
    const int p = blockIdx.x, blk = blockIdx.y;
    const int e = pick[p];
    if (e < 0 || e >= E) return;
    const int lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float gv[4] = {0.f, 0.f, 0.f, 0.f}, uv[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < SK; ++s) {
        const float4 zg = ld_z4_evict_first(Z + (((size_t)(0 * SK + s) * P + p) * N + n));
        const float4 zu = ld_z4_evict_first(Z + (((size_t)(1 * SK + s) * P + p) * N + n));
        gv[0] += zg.x; gv[1] += zg.y; gv[2] += zg.z; gv[3] += zg.w;
        uv[0] += zu.x; uv[1] += zu.y; uv[2] += zu.z; uv[3] += zu.w;
    }
    fwht128(gv, lane);
    fwht128(uv, lane);
    float sg[4], su[4], sd[4], v[4];
    load4_h2f_evict_first(svh_g + ((size_t)e * N + n), sg);
    load4_h2f_evict_first(svh_u + ((size_t)e * N + n), su);
    load4_h2f_evict_first(suh_d + ((size_t)e * N + n), sd);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float act;
        if (act_mode == 0) {
            float gg = fminf(bf16r(gv[j] * HAD_SCALE * sg[j]), limit);
            float uu = fminf(fmaxf(bf16r(uv[j] * HAD_SCALE * su[j]), -limit), limit);
            act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
        } else {
            float gg = fminf(gv[j] * HAD_SCALE * sg[j], limit);
            float uu = fminf(fmaxf(uv[j] * HAD_SCALE * su[j], -limit), limit);
            act = gg / (1.f + expf(-gg)) * uu;
        }
        v[j] = __fmul_rn(act, sd[j]);
    }
    fwht128(v, lane);
    store4_f2h(xd + (size_t)p * N + n, v, HAD_SCALE);
}

// Program (member row, 128-block of the model width): Y = (splits summed in order) @ H * svh_d, fp32.
__global__ void down_epilogue_kernel(const float* __restrict__ Z, const int* __restrict__ pick,
                                     const half* __restrict__ svh_d, float* __restrict__ y, int P, int D, int SK,
                                     int E) {
    const int p = blockIdx.x, blk = blockIdx.y;
    const int e = pick[p];
    if (e < 0 || e >= E) return;
    const int lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < SK; ++k) {
        const float4 zk = ld_z4_evict_first(Z + (((size_t)k * P + p) * D + n));
        v[0] += zk.x; v[1] += zk.y; v[2] += zk.z; v[3] += zk.w;
    }
    fwht128(v, lane);
    float svd[4];
    load4_h2f_evict_first(svh_d + ((size_t)e * D + n), svd);
    *reinterpret_cast<float4*>(y + ((size_t)p * D + n)) =
        make_float4(v[0] * HAD_SCALE * svd[0], v[1] * HAD_SCALE * svd[1],
                    v[2] * HAD_SCALE * svd[2], v[3] * HAD_SCALE * svd[3]);
}

// out[r][d] = sum over slots in order of wts[r][k] * y[r * slots + k][d] (fp32, fma chain from 0).
__global__ void combine_kernel(const float* __restrict__ y, const float* __restrict__ wts, float* __restrict__ out,
                               int D, int slots) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.f;
    for (int k = 0; k < slots; ++k) acc = fmaf(wts[r * slots + k], y[((size_t)r * slots + k) * D + d], acc);
    out[(size_t)r * D + d] = acc;
}

__device__ __forceinline__ void combine_at(const float* y, const float* wts, const float* sy,
                                           __nv_bfloat16* out, int D, int slots, int r, int d) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = 0; k < slots; ++k) {
        const float w = wts[r * slots + k];
        const float4 v = *reinterpret_cast<const float4*>(y + ((size_t)r * slots + k) * D + d);
        a0 = fmaf(w, v.x, a0);
        a1 = fmaf(w, v.y, a1);
        a2 = fmaf(w, v.z, a2);
        a3 = fmaf(w, v.w, a3);
    }
    const float4 s = *reinterpret_cast<const float4*>(sy + (size_t)r * D + d);
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out + (size_t)r * D + d);
    o[0] = __halves2bfloat162(__float2bfloat16_rn(__fadd_rn(a0, s.x)), __float2bfloat16_rn(__fadd_rn(a1, s.y)));
    o[1] = __halves2bfloat162(__float2bfloat16_rn(__fadd_rn(a2, s.z)), __float2bfloat16_rn(__fadd_rn(a3, s.w)));
}

// out[r][d] (bf16) = RNE(combine_kernel's chain + sy[r][d]): combine_kernel and add_bf16_kernel in one pass
__global__ void combine_add_kernel(const float* __restrict__ y, const float* __restrict__ wts,
                                   const float* __restrict__ sy, __nv_bfloat16* __restrict__ out, int D, int slots) {
    // On 2048 synthetic TP2 rows, grouping five CTAs per row saved 2.15-2.57% on W2 + combine.
    if (D == 5120 && slots == 6 && gridDim.x >= 128 && gridDim.y == 5 && blockDim.x == 256) {
        // Unrolling alone regressed. Keep the six weights local without changing slot order or rounding.
        const unsigned id = blockIdx.y * gridDim.x + blockIdx.x;
        combine_at(y, wts, sy, out, 5120, 6, id / 5, ((id % 5) * 256 + threadIdx.x) * 4);
        return;
    }
    const int d = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (d < D) combine_at(y, wts, sy, out, D, slots, blockIdx.x, d);
}

// down_epilogue_kernel then combine_kernel in one launch, the same arithmetic in the same order (the same bits).
__device__ __forceinline__ void store_out(float* o, float v) { *o = v; }
__device__ __forceinline__ void store_out(__nv_bfloat16* o, float v) { *o = __float2bfloat16_rn(v); }
__device__ __forceinline__ void store4_out(float* o, const float (&acc)[4]) {
    *reinterpret_cast<float4*>(o) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}
__device__ __forceinline__ void store4_out(__nv_bfloat16* o, const float (&acc)[4]) {
    __nv_bfloat16 b[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) b[j] = __float2bfloat16_rn(acc[j]);
    uint2 u;
    __builtin_memcpy(&u, b, sizeof(u));
    *reinterpret_cast<uint2*>(o) = u;
}

// OutT bf16: the fp32 sum rounded to nearest even as it is stored (same bits as fp32 out then to bfloat16)
template <typename OutT>
__global__ void down_combine_kernel(const float* __restrict__ Z, const int* __restrict__ pick,
                                    const half* __restrict__ svh_d, float* __restrict__ y,
                                    const float* __restrict__ wts, OutT* __restrict__ out, int P, int D, int SK,
                                    int E, int slots) {
    __shared__ float4 part[32][32];                 // [slot][lane]: the slot's 4 outputs of the lane
    const int r = blockIdx.x, blk = blockIdx.y;
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blk * 128 + 4 * lane;
    const int p = r * slots + k;
    const int e = pick[p];
    float4 o4;
    if (e >= 0 && e < E) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int q = 0; q < SK; ++q) {
            const float4 zq = ld_z4_evict_first(Z + (((size_t)q * P + p) * D + n));
            v[0] += zq.x; v[1] += zq.y; v[2] += zq.z; v[3] += zq.w;
        }
        fwht128(v, lane);
        float svd[4];
        load4_h2f_evict_first(svh_d + ((size_t)e * D + n), svd);
        o4 = make_float4(v[0] * HAD_SCALE * svd[0], v[1] * HAD_SCALE * svd[1],
                         v[2] * HAD_SCALE * svd[2], v[3] * HAD_SCALE * svd[3]);
        *reinterpret_cast<float4*>(y + ((size_t)p * D + n)) = o4;
    } else {
        o4 = *reinterpret_cast<const float4*>(y + ((size_t)p * D + n));
    }
    part[k][lane] = o4;
    __syncthreads();
    if (k != 0) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < slots; ++q) {
        const float w = wts[r * slots + q];
        const float4 u = part[q][lane];
        acc[0] = fmaf(w, u.x, acc[0]);
        acc[1] = fmaf(w, u.y, acc[1]);
        acc[2] = fmaf(w, u.z, acc[2]);
        acc[3] = fmaf(w, u.w, acc[3]);
    }
    store4_out(out + (size_t)r * D + n, acc);
}

}  // namespace tf_exl3_experts

// upstream grouped_kernel at mul1 for every (nt, warps, pf) x TF_RANGES, and dequant_kernel<2, K2> (tests)
#define TF_EXL3X_INST(NT, W, PF, LO, HI) template __global__ void tf_exl3x::grouped_kernel<2, NT, W, PF, LO, HI>( \
    const half* __restrict__, const half* __restrict__, const int64_t* __restrict__, const int64_t* __restrict__, \
    const int* __restrict__, const int* __restrict__, const int* __restrict__, const int* __restrict__, \
    const int* __restrict__, float* __restrict__, int, int, int, int, int, int);
TF_EXL3X_INST(8, 4, 1, 8, 8)
TF_EXL3X_INST(8, 4, 1, 2, 10)
TF_EXL3X_INST(8, 4, 1, 2, 16)
TF_EXL3X_INST(8, 4, 2, 8, 8)
TF_EXL3X_INST(8, 4, 2, 2, 10)
TF_EXL3X_INST(8, 4, 2, 2, 16)
TF_EXL3X_INST(4, 4, 2, 8, 8)
TF_EXL3X_INST(4, 4, 2, 2, 10)
TF_EXL3X_INST(4, 4, 2, 2, 16)
template __global__ void tf_exl3x::dequant_kernel<2, 2>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 3>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 4>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 5>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 6>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 7>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 8>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 9>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 10>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 11>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 12>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 13>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 14>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 15>(const uint32_t* __restrict__, half* __restrict__, int, int);
template __global__ void tf_exl3x::dequant_kernel<2, 16>(const uint32_t* __restrict__, half* __restrict__, int, int);
// down_combine_kernel at both outputs the binding takes (fp32, bf16: TF_DSV41_MOE_BF16)
template __global__ void tf_exl3_experts::down_combine_kernel<float>(const float* __restrict__, \
    const int* __restrict__, const half* __restrict__, float* __restrict__, const float* __restrict__, \
    float* __restrict__, int, int, int, int, int);
template __global__ void tf_exl3_experts::down_combine_kernel<__nv_bfloat16>(const float* __restrict__, \
    const int* __restrict__, const half* __restrict__, float* __restrict__, const float* __restrict__, \
    __nv_bfloat16* __restrict__, int, int, int, int, int);
// rot_in_kernel for both inputs the binding takes
template __global__ void tf_exl3_experts::rot_in_kernel<__nv_bfloat16>(const __nv_bfloat16* __restrict__, int, \
    const int* __restrict__, const half* __restrict__, const half* __restrict__, half* __restrict__, \
    half* __restrict__, int, int, int);
template __global__ void tf_exl3_experts::rot_in_kernel<half>(const half* __restrict__, int, const int* __restrict__, \
    const half* __restrict__, const half* __restrict__, half* __restrict__, half* __restrict__, int, int, int);
