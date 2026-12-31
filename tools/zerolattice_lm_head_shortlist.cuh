// Bit-Exact ZeroLattice 4-Bit Cauchy-Schwarz LM-Head Shortlist (arXiv:2612.47041, Sec. 2.4, Eq. 1)
// Portable NVIDIA CUDA / AMD HIP device kernels, IEEE-754 BF16/FP16 helpers, and CPU exact oracle.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define GPU(fn) hip##fn
using gpuDeviceProp_t = hipDeviceProp_t;
template <typename T>
__device__ __forceinline__ T warp_sum32(T v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}
__device__ __forceinline__ int warp_max8_i32(int v) {
    v = max(v, __shfl_xor(v, 1, 32));
    v = max(v, __shfl_xor(v, 2, 32));
    return max(v, __shfl_xor(v, 4, 32));
}
__device__ __forceinline__ uint32_t ldg_stream32(const uint32_t* p) { return __builtin_nontemporal_load(p); }
__device__ __forceinline__ uint4 ldg_u4(const uint4* p) { return *p; }
#else
#include <cuda_runtime.h>
#define GPU(fn) cuda##fn
using gpuDeviceProp_t = cudaDeviceProp;
template <typename T>
__device__ __forceinline__ T warp_sum32(T v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ int warp_max8_i32(int v) {
    v = max(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = max(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return max(v, __shfl_xor_sync(0xffffffffu, v, 4));
}
__device__ __forceinline__ uint32_t ldg_stream32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
#else
    return __ldg(p);
#endif
}
__device__ __forceinline__ uint4 ldg_u4(const uint4* p) { return __ldg(p); }
#endif

#define CHECK_GPU(call)                                                                          \
    do {                                                                                         \
        auto _err = (GPU(call));                                                                 \
        if (_err != GPU(Success)) {                                                              \
            std::fprintf(stderr, "GPU error %s:%d: %s\n", __FILE__, __LINE__,                    \
                         GPU(GetErrorString)(_err));                                             \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)
#define CHECK_LAUNCH() CHECK_GPU(GetLastError())

// Portable bit-exact IEEE-754 helpers shared between host oracle and device kernels.
__host__ __device__ __forceinline__ uint32_t f32_to_u32(float f) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

__host__ __device__ __forceinline__ float u32_to_f32(uint32_t u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

__host__ __device__ __forceinline__ float h2f_bits(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return u32_to_f32(sign);
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        return u32_to_f32(sign | (uint32_t(e + 127) << 23) | ((m & 0x03FFu) << 13));
    }
    if (exp == 31u) return u32_to_f32(sign | 0x7F800000u | (mant ? (0x00400000u | (mant << 13)) : 0u));
    return u32_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

__host__ __device__ __forceinline__ uint16_t f2h_bits(float f) {
    const uint32_t u = f32_to_u32(f), sign = (u >> 16) & 0x8000u, exp = (u >> 23) & 0xFFu, mant = u & 0x7FFFFFu;
    if (exp == 0xFFu) return uint16_t(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    const int e = int(exp) - 127 + 15;
    if (e >= 31) return uint16_t(sign | 0x7BFFu);
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        const uint32_t m = mant | 0x800000u;
        const int sh = 14 - e;
        return uint16_t(sign | ((m + (1u << (sh - 1)) - 1u + ((m >> sh) & 1u)) >> sh));
    }
    const uint32_t mag = (((uint32_t(e) << 23) | mant) + 0x0FFFu + ((mant >> 13) & 1u)) >> 13;
    return uint16_t(sign | (mag >= 0x7C00u ? 0x7BFFu : mag));
}

__host__ __device__ __forceinline__ uint16_t f2bf_bits(float f) {
    const uint32_t u = f32_to_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__host__ __device__ __forceinline__ float bf2f_bits(uint16_t b) { return u32_to_f32(uint32_t(b) << 16); }

// Strict IEEE-754 float order with -0.0f canonicalized to +0.0f so lowest-row ties agree with `>`.
__device__ __forceinline__ uint32_t ordered_float_canon(float v) {
    uint32_t b = f32_to_u32(v);
    if (b == 0x80000000u) b = 0u;
    return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

__device__ __forceinline__ uint64_t pack_argmax_key(float v, uint32_t row) {
    return isfinite(v) ? ((uint64_t(ordered_float_canon(v)) << 32) | uint64_t(0xFFFFFFFFu - row)) : 0ull;
}

__device__ __forceinline__ void block_commit_argmax(
    int tid, const uint64_t (&s_best)[8], unsigned long long* d_best) {
    if (tid == 0) {
        uint64_t bmax = 0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_best[w] > bmax) bmax = s_best[w];
        }
        if (bmax > *d_best) atomicMax(d_best, static_cast<unsigned long long>(bmax));
    }
}

__device__ __forceinline__ int dp4a_i8(uint32_t a, uint32_t b, int c) {
#if defined(__HIPCC__)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, static_cast<int>(a), true, static_cast<int>(b), c, false);
#elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || \
    defined(__gfx1011__) || defined(__gfx1012__) || defined(__gfx1030__)
    return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), c, false);
#else
    int s = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) s += int(int8_t((a >> (8 * i)) & 0xFFu)) * int(int8_t((b >> (8 * i)) & 0xFFu));
    return s;
#endif
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
#else
    int s = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) s += int(int8_t((a >> (8 * i)) & 0xFFu)) * int(int8_t((b >> (8 * i)) & 0xFFu));
    return s;
#endif
}

template <bool USE_SMEM>
__device__ __forceinline__ float exact_plain8_row(
    const uint4* __restrict__ w4, const uint4* __restrict__ xq4,
    const uint16_t* __restrict__ srow, float mg, int K, int row, int lane) {
    const int jmax = K >> 4;
    const uint4* row_w = w4 + size_t(row) * jmax;
    int acc_s = 0;
    for (int j = lane; j < jmax; j += 32) {
        const uint4 wv = ldg_u4(row_w + j);
        const uint4 xv = USE_SMEM ? xq4[j] : ldg_u4(xq4 + j);
        acc_s = dp4a_i8(wv.x ^ 0x80808080u, xv.x, acc_s);
        acc_s = dp4a_i8(wv.y ^ 0x80808080u, xv.y, acc_s);
        acc_s = dp4a_i8(wv.z ^ 0x80808080u, xv.z, acc_s);
        acc_s = dp4a_i8(wv.w ^ 0x80808080u, xv.w, acc_s);
    }
    acc_s = warp_sum32(acc_s);
    return bf2f_bits(f2bf_bits(float(acc_s) * (mg * h2f_bits(srow[row]))));
}

// Stock baseline: full-vocab exact plain8 GEMV + fused argmax.
__global__ void __launch_bounds__(256) baseline_plain8_gemv_argmax_kernel(
    const uint4* __restrict__ w4, const uint16_t* __restrict__ srow,
    const int8_t* __restrict__ xq, float mg, int V, int K,
    float* __restrict__ logits_out, unsigned long long* __restrict__ d_best) {
    __shared__ __align__(16) uint4 s_xq4[256];
    __shared__ uint64_t s_best[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, jmax = K >> 4;
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);
    for (int j = tid; j < jmax; j += 256) s_xq4[j] = xq4[j];
    if (lane == 0) s_best[warp] = 0ull;
    __syncthreads();
    const int r = blockIdx.x * 8 + warp;
    if (r < V) {
        const float val = exact_plain8_row<true>(w4, s_xq4, srow, mg, K, r, lane);
        if (lane == 0) {
            logits_out[r] = val;
            s_best[warp] = pack_argmax_key(val, static_cast<uint32_t>(r));
        }
    }
    __syncthreads();
    block_commit_argmax(tid, s_best, d_best);
}

__global__ void __launch_bounds__(32) extract_winner_kernel(
    const unsigned long long* __restrict__ d_best, const float* __restrict__ logits,
    const uint32_t* __restrict__ fallback_row, int V,
    uint32_t* __restrict__ out_token, float* __restrict__ out_logit) {
    if (threadIdx.x == 0) {
        const uint64_t b = *d_best;
        uint32_t win = (b != 0ull) ? (0xFFFFFFFFu - uint32_t(b & 0xFFFFFFFFull))
                                   : (fallback_row ? *fallback_row : 0u);
        if (win >= static_cast<uint32_t>(V)) win = 0u;
        *out_token = win;
        *out_logit = logits[win];
    }
}

// Load-time build: quantize plain8 rows into 4-bit group-64 proxy + FP16 scales + conservative ||E_r||_2.
__global__ void __launch_bounds__(256) zl_build_q4_kernel(
    const uint4* __restrict__ w4, int V, int K,
    uint32_t* __restrict__ q4, uint16_t* __restrict__ sg_out, float* __restrict__ err_out) {
    const int lane = threadIdx.x & 31, sub = lane & 7;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int jmax = K >> 4, kt = K >> 6, nit = K >> 8, words_row = K >> 3;
    for (int r = warp; r < V; r += total_warps) {
        const uint4* row_w = w4 + size_t(r) * jmax;
        double err2 = 0.0;
        double w2 = 0.0;
        for (int it = 0; it < nit; ++it) {
            const int grp = (it << 2) + (lane >> 3);
            const uint4 wv = ldg_u4(row_w + (grp << 2) + (sub >> 1));
            const uint32_t u0 = (sub & 1) ? wv.z : wv.x, u1 = (sub & 1) ? wv.w : wv.y;
            int v[8], amax = 0;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                v[t] = int((u0 >> (8 * t)) & 0xFFu) - 128;
                v[t + 4] = int((u1 >> (8 * t)) & 0xFFu) - 128;
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) amax = max(amax, v[t] < 0 ? -v[t] : v[t]);
            amax = warp_max8_i32(amax);
            const uint16_t sg_h = f2h_bits(amax > 0 ? float(amax) * (1.0f / 7.0f) : 0.0f);
            const float sg = h2f_bits(sg_h), inv = sg > 0.0f ? (1.0f / sg) : 0.0f;
            if (sub == 0) sg_out[size_t(r) * kt + grp] = sg_h;
            int q[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                int qi = sg > 0.0f ? __float2int_rn(float(v[t]) * inv) : 0;
                q[t] = max(-7, min(7, qi));
                const double wh = double(q[t]) * double(sg);
                const double diff = double(v[t]) - wh;
                err2 += diff * diff;
                w2 += wh * wh;
            }
            uint32_t packed = 0u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                packed |= (uint32_t(q[t] + 8) << (8 * t)) | (uint32_t(q[t + 4] + 8) << (8 * t + 4));
            }
            q4[size_t(r) * words_row + (it << 5) + lane] = packed;
        }
        err2 = warp_sum32(err2);
        w2 = warp_sum32(w2);
        // Bound both quantization residual ||E_r||_2 and Stage-1 FP32 accumulation rounding
        // (gamma_70 * ||w_hat_r||_2 * ||x_q||_2 across up to 64 groups + 5 warp-shuffle steps).
        if (lane == 0) {
            err_out[r] = 1.005f * sqrtf(static_cast<float>(err2)) +
                         1e-5f * sqrtf(static_cast<float>(w2)) + 1e-4f;
        }
    }
}

// Kernel 1: score full vocab with 4-bit proxy, write Cauchy-Schwarz upper bounds, track best proxy row.
__global__ void __launch_bounds__(256) zl_stage1_kernel(
    const uint32_t* __restrict__ q4, const uint16_t* __restrict__ sg_in,
    const float* __restrict__ err_in, const uint16_t* __restrict__ srow,
    const int8_t* __restrict__ xq, float mg, int V, int K,
    float* __restrict__ ub_out, unsigned long long* __restrict__ d_best) {
    __shared__ __align__(16) uint32_t s_xq32[1024];
    __shared__ uint32_t s_xsq[8];
    __shared__ float s_xnorm;
    __shared__ uint64_t s_best[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n32 = K >> 2;
    const uint32_t* xq32 = reinterpret_cast<const uint32_t*>(xq);
    uint32_t xsq = 0u;
    for (int i = tid; i < n32; i += 256) {
        const uint32_t xv = xq32[i];
        s_xq32[i] = xv;
        xsq = static_cast<uint32_t>(dp4a_i8(xv, xv, static_cast<int>(xsq)));
    }
    xsq = warp_sum32(xsq);
    if (lane == 0) {
        s_xsq[warp] = xsq;
        s_best[warp] = 0ull;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t tot = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_xsq[w];
        s_xnorm = sqrtf(static_cast<float>(tot));
    }
    __syncthreads();
    const int r = blockIdx.x * 8 + warp;
    if (r < V) {
        const int kt = K >> 6, nit = K >> 8, words_row = K >> 3, sub = lane & 7;
        const uint32_t* qrow = q4 + size_t(r) * words_row;
        const uint16_t* sgrow = sg_in + size_t(r) * kt;
        float acc = 0.0f;
        for (int it = 0; it < nit; ++it) {
            const int grp = (it << 2) + (lane >> 3);
            const uint32_t p = ldg_stream32(qrow + (it << 5) + lane);
            const uint32_t s8_lo = ((p & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
            const uint32_t s8_hi = (((p >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
            const int xoff = (grp << 4) + (sub << 1);
            const int idot = dp4a_i8(s8_lo, s_xq32[xoff], dp4a_i8(s8_hi, s_xq32[xoff + 1], 0));
            acc = fmaf(float(idot), h2f_bits(sgrow[grp]), acc);
        }
        acc = warp_sum32(acc);
        if (lane == 0) {
            const float scale_r = mg * h2f_bits(srow[r]), p_raw = acc * scale_r;
            ub_out[r] = p_raw + fabsf(scale_r) * err_in[r] * s_xnorm;
            s_best[warp] = pack_argmax_key(p_raw, static_cast<uint32_t>(r));
        }
    }
    __syncthreads();
    block_commit_argmax(tid, s_best, d_best);
}

// Kernel 2: exact plain8 logit of proxy winner + reset per-step atomic counters.
__global__ void __launch_bounds__(32) zl_exact_best_kernel(
    const uint4* __restrict__ w4, const uint16_t* __restrict__ srow,
    const int8_t* __restrict__ xq, float mg, int V, int K,
    unsigned long long* __restrict__ d_best, unsigned long long* __restrict__ d_final_best,
    float* __restrict__ d_Lbest, uint32_t* __restrict__ d_best_row,
    uint32_t* __restrict__ d_surv_cnt, float* __restrict__ logits) {
    const int lane = threadIdx.x & 31;
    const uint64_t b = *d_best;
    uint32_t best_row = (b != 0ull) ? (0xFFFFFFFFu - uint32_t(b & 0xFFFFFFFFull)) : 0u;
    if (best_row >= static_cast<uint32_t>(V)) best_row = 0u;
    const float L_best = exact_plain8_row<false>(
        w4, reinterpret_cast<const uint4*>(xq), srow, mg, K, static_cast<int>(best_row), lane);
    if (lane == 0) {
        *d_best = 0ull;
        *d_surv_cnt = 0u;
        *d_Lbest = L_best;
        *d_best_row = best_row;
        logits[best_row] = L_best;
        *d_final_best = static_cast<unsigned long long>(pack_argmax_key(L_best, best_row));
    }
}

// Kernel 3: Cauchy-Schwarz filter keeping rows with U_r >= L_best - eps (greedy T=0, Eq. 1).
__global__ void __launch_bounds__(256) zl_filter_kernel(
    const float* __restrict__ ub_in, const float* __restrict__ d_Lbest,
    const uint32_t* __restrict__ d_best_row, int V, int cap,
    uint32_t* __restrict__ surv_idx, uint32_t* __restrict__ surv_cnt) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const float L_best = *d_Lbest;
    const uint32_t best_row = *d_best_row;
    const float eps = fmaxf(2e-3f, 0.01f * fabsf(L_best));
    const float thresh = isfinite(L_best) ? (L_best - eps) : -1e30f;
    bool keep = false;
    if (r < V && static_cast<uint32_t>(r) != best_row) {
        const float u = ub_in[r];
        keep = (!isfinite(u) || !isfinite(L_best) || u >= thresh);
    }
#ifdef __HIPCC__
    const int wlane = threadIdx.x & (warpSize - 1);
    const uint64_t mask = __ballot(keep);
    if (mask) {
        uint32_t base = 0u;
        if (wlane == 0) base = atomicAdd(surv_cnt, static_cast<uint32_t>(__popcll(mask)));
        base = __shfl(base, 0, warpSize);
        if (keep) {
            const uint64_t lower = (wlane == 0) ? 0ULL : ((1ULL << wlane) - 1ULL);
            const uint32_t slot = base + static_cast<uint32_t>(__popcll(mask & lower));
            if (slot < static_cast<uint32_t>(cap)) surv_idx[slot] = static_cast<uint32_t>(r);
        }
    }
#else
    const int wlane = threadIdx.x & 31;
    const unsigned mask = __ballot_sync(0xffffffffu, keep);
    if (mask) {
        uint32_t base = 0u;
        if (wlane == 0) base = atomicAdd(surv_cnt, static_cast<uint32_t>(__popc(mask)));
        base = __shfl_sync(0xffffffffu, base, 0);
        if (keep) {
            const uint32_t slot = base + static_cast<uint32_t>(__popc(mask & ((1u << wlane) - 1u)));
            if (slot < static_cast<uint32_t>(cap)) surv_idx[slot] = static_cast<uint32_t>(r);
        }
    }
#endif
}

// Kernel 4: persistent exact plain8 rescore of survivors (+ automatic full-vocab fallback if n > cap).
__global__ void __launch_bounds__(256) zl_rescore_argmax_kernel(
    const uint4* __restrict__ w4, const uint16_t* __restrict__ srow,
    const int8_t* __restrict__ xq, float mg, int V, int K, int cap,
    const uint32_t* __restrict__ surv_idx, const uint32_t* __restrict__ surv_cnt,
    float* __restrict__ logits, unsigned long long* __restrict__ d_final_best) {
    __shared__ __align__(16) uint4 s_xq4[256];
    __shared__ uint64_t s_best[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, jmax = K >> 4;
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);
    for (int j = tid; j < jmax; j += 256) s_xq4[j] = xq4[j];
    if (lane == 0) s_best[warp] = 0ull;
    __syncthreads();
    const uint32_t n = *surv_cnt;
    const bool use_list = (n <= static_cast<uint32_t>(cap));
    const int count = use_list ? static_cast<int>(n) : V;
    const int gw = blockIdx.x * 8 + warp, total_warps = gridDim.x * 8;
    uint64_t local_best = 0ull;
    for (int idx = gw; idx < count; idx += total_warps) {
        const int r = use_list ? static_cast<int>(surv_idx[idx]) : idx;
        const float val = exact_plain8_row<true>(w4, s_xq4, srow, mg, K, r, lane);
        if (lane == 0) {
            logits[r] = val;
            const uint64_t key = pack_argmax_key(val, static_cast<uint32_t>(r));
            if (key > local_best) local_best = key;
        }
    }
    if (lane == 0) s_best[warp] = local_best;
    __syncthreads();
    block_commit_argmax(tid, s_best, d_final_best);
}

static inline float cpu_exact_plain8_row(
    const uint8_t* w_u8, const int8_t* xq, const uint16_t* srow, float mg, int K, int row,
    float* pre_bf16_out = nullptr) {
    const uint8_t* rw = w_u8 + size_t(row) * K;
    int32_t acc = 0;
    for (int k = 0; k < K; ++k) acc += (int32_t(rw[k]) - 128) * int32_t(xq[k]);
    const float z = float(acc) * (mg * h2f_bits(srow[row]));
    if (pre_bf16_out) *pre_bf16_out = z;
    return bf2f_bits(f2bf_bits(z));
}
