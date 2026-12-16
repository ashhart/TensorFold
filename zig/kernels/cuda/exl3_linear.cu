// EXL3 decode-row linear: any codebook, width, 1-128 rows, a row's bits only its own; port of tensorfold's linear.cu.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include "exl3_decode.cuh"

namespace tf_exl3 {

enum DType : int { F16 = 0, BF16 = 1, F32 = 2 };

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }

struct LinearArgs {
    const void* xh;          // fp16 [m, k], the hadamard-rotated inputs
    const uint32_t* t;       // trellis words
    long long stride_k;      // words between k tiles
    long long stride_nb;     // words between 128-column blocks
    const half* svh;         // fp16 [n], output hadamard scales
    const half* bias;        // fp16 [n] or null
    void* y;                 // output
    float* z;                // fp32 split partials [sk, m, n] or null
    int* counters;           // per (pass, block) arrival counts: zero at launch, reset by the block's last program
    int y_dtype;
    int n, sk, m, k;
};

struct RotInArgs {
    const void* x;           // f16 / bf16 / f32 [m, k]
    const half* suh;         // fp16 [k], input hadamard scales
    half* xh;                // fp16 [m, k] out
    int x_dtype;
    int m, k;
};

struct RotInStridedArgs {
    const void* x;           // f16 / bf16 / f32 [m, x_ld]
    const half* suh;         // fp16 [k], input hadamard scales
    half* xh;                // fp16 [m, k] out (contiguous)
    int x_dtype;
    int m, k, x_ld;
};

__device__ __forceinline__ void load4(const void* p, int dtype, size_t i, float (&v)[4]) {
    if (dtype == F32) {
        const float4 u = *reinterpret_cast<const float4*>(static_cast<const float*>(p) + i);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
    } else if (dtype == BF16) {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(p) + i);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const half*>(p) + i);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
}

__device__ __forceinline__ void store4(void* p, int dtype, size_t i, const float (&v)[4]) {
    if (dtype == F32) {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + i) = make_float4(v[0], v[1], v[2], v[3]);
    } else if (dtype == BF16) {
        __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p) + i) = u;
    } else {
        half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<half*>(p) + i) = u;
    }
}

__device__ __forceinline__ void load4_strided(const void* p, int dtype, size_t i, float (&v)[4], bool aligned4) {
    if (aligned4) {
        load4(p, dtype, i, v);
        return;
    }
    if (dtype == F32) {
        const float* s = static_cast<const float*>(p) + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = s[j];
    } else if (dtype == BF16) {
        const __nv_bfloat16* s = static_cast<const __nv_bfloat16*>(p) + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(s[j]);
    } else {
        const half* s = static_cast<const half*>(p) + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __half2float(s[j]);
    }
}

__device__ __forceinline__ void store4_strided(void* p, int dtype, size_t i, const float (&v)[4], bool aligned4) {
    if (aligned4) {
        store4(p, dtype, i, v);
        return;
    }
    if (dtype == F32) {
        float* d = static_cast<float*>(p) + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) d[j] = v[j];
    } else if (dtype == BF16) {
        __nv_bfloat16* d = static_cast<__nv_bfloat16*>(p) + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) d[j] = __float2bfloat16_rn(v[j]);
    } else {
        half* d = static_cast<half*>(p) + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) d[j] = __float2half_rn(v[j]);
    }
}

// The finished outputs of one row's 128 columns from their fp32 sums (4 a lane): H / sqrt(128), * svh, + bias.
__device__ __forceinline__ void finish(float (&v)[4], int lane, const half* svh, const half* bias, int col) {
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = v[j] * HAD_SCALE * __half2float(__ldg(svh + col + j));
        // Speculative loads must have a valid address even when the split-K result has no bias.
        const half bv = __ldg((bias ? bias : svh) + col + j);
        if (bias) v[j] += __half2float(bv);
    }
}

// A k step's words for one lane: the step is 8 tiles back to back, each lane takes the same slice of every tile.
template <int K2>
__device__ __forceinline__ void load_step(const uint32_t* step, int lane, uint32_t (&raw)[8 * lane_words<K2>()]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    int word, offset;
    lane_start<K2>(lane, word, offset);
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int q = 0; q < LW; ++q) raw[j * LW + q] = ldg_stream_u32(step + j * TW + (word + q) % TW);
}

// Tile j's lane words from a loaded step.
template <int K2>
__device__ __forceinline__ void step_lane_words(const uint32_t (&raw)[8 * lane_words<K2>()], int j,
                                                uint32_t (&w)[lane_words<K2>()]) {
#pragma unroll
    for (int q = 0; q < lane_words<K2>(); ++q) w[q] = raw[j * lane_words<K2>() + q];
}

// Programmatic dependent launch: wait for the previous kernel's writes here (a no-op without it); trigger the next.
__device__ __forceinline__ void pdl_wait() { qmm_frag::grid_wait(); }
__device__ __forceinline__ void pdl_trigger() { qmm_frag::grid_launch(); }

// xh = fp16(((x * suh) @ H) / sqrt(128)): one warp per 128 columns, one block of 4 warps per 512.
template <bool Strided = false>
__device__ __forceinline__ void rot_in_body(const void* x, int x_dtype, const half* suh, half* xh, int kdim, int x_ld = 0) {
    pdl_trigger();
    pdl_wait();
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), row = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 128 >= kdim) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    if constexpr (Strided) {
        load4_strided(x, x_dtype, (size_t)row * x_ld + k, v, (x_ld & 3) == 0);
    } else {
        load4(x, x_dtype, (size_t)row * kdim + k, v);
    }
    load4(suh, F16, k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(xh, F16, (size_t)row * kdim + k, v);
}

extern "C" __global__ void __launch_bounds__(128) tf_exl3_rot_in(RotInArgs a) {
    rot_in_body(a.x, a.x_dtype, a.suh, a.xh, a.k);
}

extern "C" __global__ void __launch_bounds__(128) tf_exl3_rot_in_strided(RotInStridedArgs a) {
    rot_in_body<true>(a.x, a.x_dtype, a.suh, a.xh, a.k, a.x_ld);
}

// Up to three layers that read the same rows (a projection group): member blockIdx.z's rotation, one launch.
struct RotGroupArgs {
    const void* x;
    const half* suh[3];
    half* xh[3];
    int x_dtype;
    int m, k;
};

template <typename T>
__device__ __forceinline__ T pick3(const T (&p)[3], int i) {
    return i == 0 ? p[0] : i == 1 ? p[1] : p[2];
}

extern "C" __global__ void __launch_bounds__(128) tf_exl3_rot_group(RotGroupArgs a) {
    const int z = blockIdx.z;
    rot_in_body(a.x, a.x_dtype, pick3(a.suh, z), pick3(a.xh, z), a.k);
}


// One program: (N / 128) * SK blocks, split-major like a (N / 128, SK) grid, WK warps each.
template <int K2, int CB, int WK>
__device__ __forceinline__ void linear_body(const LinearArgs& a, int bid, int y_ld) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    extern __shared__ __align__(16) float red[];              // WK * RH * 128 floats
    __shared__ int last;
    const int M = a.m, K = a.k, N = a.n, SK = a.sk, NB = N >> 7;
    const int RH = imin(M, 8);                                // rows of red a warp
    const int nb = bid % NB, split = bid / NB;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int per_warp = (K >> 4) / SK / WK;
    const int kt0 = split * (per_warp * WK) + warp * per_warp;
    const uint32_t* tiles = a.t + nb * a.stride_nb;
    const int col0 = nb * 128;

    int word, _off;
    lane_start<K2>(lane, word, _off);
    auto load_tile = [&](const uint32_t* p, uint32_t (&w)[LW]) {
#pragma unroll
        for (int q = 0; q < LW; ++q) {
            const int idx = word + q;
            w[q] = ldg_stream_u32(p + (idx < TW ? idx : idx - TW));
        }
    };

    // (prefetching the first k steps to L2 before the wait measured a millisecond slower a token on GB10)
    pdl_wait();

    for (int m0 = 0, pass = 0; m0 < M; m0 += 16, ++pass) {
        const int R = imin(16, M - m0);

        float acc[8][2][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

        // the walk's rows for the mma, clamped so rows past the pass read inside the buffer (their outputs are dropped)
        const int r0 = m0 + (g < R ? g : R - 1), r1 = m0 + (g + 8 < R ? g + 8 : R - 1);
        const half* x0 = static_cast<const half*>(a.xh) + (size_t)r0 * K + kt0 * 16 + 2 * t;
        const half* x1 = static_cast<const half*>(a.xh) + (size_t)r1 * K + kt0 * 16 + 2 * t;
        const uint32_t* step = tiles + (size_t)kt0 * a.stride_k;
        // Rolling 2-tile prefetch (2*LW regs instead of 16*LW) with streaming non-L1-allocating weight loads.
        uint32_t w_cur[LW];
        if (per_warp > 0) load_tile(step, w_cur);

        // x's fragments of k step kt: rows g (and g + 8): [0] [2] k 2t.., 2t + 8..; [1] [3] the same of row g + 8
#pragma unroll 1
        for (int i = 0; i < per_warp; ++i) {
            uint32_t u[4];
            u[0] = __ldg(reinterpret_cast<const uint32_t*>(x0));
            u[2] = __ldg(reinterpret_cast<const uint32_t*>(x0 + 8));
            u[1] = __ldg(reinterpret_cast<const uint32_t*>(x1));
            u[3] = __ldg(reinterpret_cast<const uint32_t*>(x1 + 8));
            x0 += 16;
            x1 += 16;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t w_nxt[LW];
                if (j + 1 < 8) {
                    load_tile(step + (j + 1) * TW, w_nxt);
                } else if (i + 1 < per_warp) {
                    load_tile(step + a.stride_k, w_nxt);
                }
                uint32_t b0[2], b1[2];
                decode_lane<K2, CB>(w_cur, lane, b0, b1);
                mma16816(acc[j][0], u, b0);
                mma16816(acc[j][1], u, b1);
                if (j + 1 < 8 || i + 1 < per_warp) {
#pragma unroll
                    for (int q = 0; q < LW; ++q) w_cur[q] = w_nxt[q];
                }
            }
            step += a.stride_k;
        }

        if (m0 == 0) pdl_trigger();                  // the next kernel may launch: only the reduction is left
        // the warps' sums, added in warp order, rows 0-7 of the pass and then rows 8-15
        for (int rlo = 0; rlo < R; rlo += 8) {
            const int rn = imin(R - rlo, 8);
            __syncthreads();                         // red is reused by every half and pass
            if (g < RH) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = i * 16 + h * 8 + 2 * t;
                        *reinterpret_cast<float2*>(red + (warp * RH + g) * 128 + col) =
                            rlo ? make_float2(acc[i][h][2], acc[i][h][3])
                                : make_float2(acc[i][h][0], acc[i][h][1]);
                    }
            }
            __syncthreads();

            if (SK == 1) {
                for (int r = warp; r < rn; r += WK) {
                    float v[4];
                    const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                    v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + 4 * lane);
                        v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
                    }
                    finish(v, lane, a.svh, a.bias, col0 + 4 * lane);
                    store4_strided(a.y, a.y_dtype, (size_t)(m0 + rlo + r) * y_ld + col0 + 4 * lane, v, (y_ld & 3) == 0);
                }
            } else {
                for (int idx = threadIdx.x; idx < rn * 32; idx += WK * 32) {
                    const int r = idx >> 5, c = 4 * (idx & 31);
                    float4 s = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + c);
                        s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                    }
                    *reinterpret_cast<float4*>(a.z + ((size_t)split * M + m0 + rlo + r) * N + col0 + c) = s;
                }
            }
        }
        if (SK > 1) {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) last = atomicAdd(a.counters + pass * NB + nb, 1) == SK - 1;
            __syncthreads();
            if (last) {
                __threadfence();
                for (int r = warp; r < R; r += WK) {
                    const size_t at = ((size_t)m0 + r) * N + col0 + 4 * lane;
                    float4 s = __ldcg(reinterpret_cast<const float4*>(a.z + at));
                    for (int q = 1; q < SK; ++q) {
                        const float4 u = __ldcg(reinterpret_cast<const float4*>(a.z + (size_t)q * M * N + at));
                        s.x += u.x; s.y += u.y; s.z += u.z; s.w += u.w;
                    }
                    float v[4] = {s.x, s.y, s.z, s.w};
                    finish(v, lane, a.svh, a.bias, col0 + 4 * lane);
                    store4_strided(a.y, a.y_dtype, (size_t)(m0 + r) * y_ld + col0 + 4 * lane, v, (y_ld & 3) == 0);
                }
                if (threadIdx.x == 0) a.counters[pass * NB + nb] = 0;   // every program of the block has arrived
            }
        }
        __syncthreads();                             // red is reused in the next pass
    }
}

// 17-128 rows (mid-M): a program decodes each k step's tiles once for P 16-row passes, in linear_body's order and bits.
template <int K2, int CB, int WK, int P>
__device__ __forceinline__ void linear_mpg_body(LinearArgs a, int y_ld) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    extern __shared__ __align__(16) float red[];              // WK * RH * 128 floats
    __shared__ int last;
    const int M = a.m, K = a.k, N = a.n, SK = a.sk, NB = N >> 7;
    const int RH = imin(M, 8);
    const int G = (M + 16 * P - 1) / (16 * P), grp = (int)blockIdx.x % G, nb = (int)blockIdx.x / G, split = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int per_warp = (K >> 4) / SK / WK;
    const int kt0 = split * (per_warp * WK) + warp * per_warp;
    const uint32_t* tiles = a.t + nb * a.stride_nb;
    const int col0 = nb * 128;
    const int mg = grp * 16 * P, pg = grp * P;

    int word, _off;
    lane_start<K2>(lane, word, _off);
    auto load_tile = [&](const uint32_t* p, uint32_t (&w)[LW]) {
#pragma unroll
        for (int q = 0; q < LW; ++q) {
            const int idx = word + q;
            w[q] = ldg_stream_u32(p + (idx < TW ? idx : idx - TW));
        }
    };

    float acc[P][8][2][4];
#pragma unroll
    for (int q = 0; q < P; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[q][i][h][c] = 0.f;

    // each pass's rows for the mma, clamped inside the buffer (rows past M are computed and dropped)
    const half* x0[P];
    const half* x1[P];
#pragma unroll
    for (int q = 0; q < P; ++q) {
        const int mq = imin(mg + 16 * q, M - 1), Rq = imin(16, M - mq) < 1 ? 1 : imin(16, M - mq);
        const int r0 = mq + (g < Rq ? g : Rq - 1), r1 = mq + (g + 8 < Rq ? g + 8 : Rq - 1);
        x0[q] = static_cast<const half*>(a.xh) + (size_t)r0 * K + kt0 * 16 + 2 * t;
        x1[q] = static_cast<const half*>(a.xh) + (size_t)r1 * K + kt0 * 16 + 2 * t;
    }
    const uint32_t* step = tiles + (size_t)kt0 * a.stride_k;
    uint32_t w_cur[LW];
    if (per_warp > 0) load_tile(step, w_cur);
#pragma unroll 1
    for (int i = 0; i < per_warp; ++i) {
        uint32_t u[P][4];
#pragma unroll
        for (int q = 0; q < P; ++q) {
            u[q][0] = __ldg(reinterpret_cast<const uint32_t*>(x0[q]));
            u[q][2] = __ldg(reinterpret_cast<const uint32_t*>(x0[q] + 8));
            u[q][1] = __ldg(reinterpret_cast<const uint32_t*>(x1[q]));
            u[q][3] = __ldg(reinterpret_cast<const uint32_t*>(x1[q] + 8));
            x0[q] += 16;
            x1[q] += 16;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t w_nxt[LW];
            if (j + 1 < 8) {
                load_tile(step + (j + 1) * TW, w_nxt);
            } else if (i + 1 < per_warp) {
                load_tile(step + a.stride_k, w_nxt);
            }
            uint32_t b0[2], b1[2];
            decode_lane<K2, CB>(w_cur, lane, b0, b1);
#pragma unroll
            for (int q = 0; q < P; ++q) {
                mma16816(acc[q][j][0], u[q], b0);
                mma16816(acc[q][j][1], u[q], b1);
            }
            if (j + 1 < 8 || i + 1 < per_warp) {
#pragma unroll
                for (int q = 0; q < LW; ++q) w_cur[q] = w_nxt[q];
            }
        }
        step += a.stride_k;
    }

#pragma unroll
    for (int q = 0; q < P; ++q) {
        const int m0 = mg + 16 * q, pass = pg + q;
        if (m0 >= M) break;
        const int R = imin(16, M - m0);
        // the warps' sums, added in warp order, rows 0-7 of the pass and then rows 8-15
        for (int rlo = 0; rlo < R; rlo += 8) {
            const int rn = imin(R - rlo, 8);
            __syncthreads();
            if (g < RH) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = i * 16 + h * 8 + 2 * t;
                        *reinterpret_cast<float2*>(red + (warp * RH + g) * 128 + col) =
                            rlo ? make_float2(acc[q][i][h][2], acc[q][i][h][3])
                                : make_float2(acc[q][i][h][0], acc[q][i][h][1]);
                    }
            }
            __syncthreads();
            if (SK == 1) {
                for (int r = warp; r < rn; r += WK) {
                    float v[4];
                    const float4 s4 = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                    v[0] = s4.x; v[1] = s4.y; v[2] = s4.z; v[3] = s4.w;
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 o = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + 4 * lane);
                        v[0] += o.x; v[1] += o.y; v[2] += o.z; v[3] += o.w;
                    }
                    finish(v, lane, a.svh, a.bias, col0 + 4 * lane);
                    store4_strided(a.y, a.y_dtype, (size_t)(m0 + rlo + r) * y_ld + col0 + 4 * lane, v, (y_ld & 3) == 0);
                }
            } else {
                for (int idx = threadIdx.x; idx < rn * 32; idx += WK * 32) {
                    const int r = idx >> 5, c = 4 * (idx & 31);
                    float4 s4 = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 o = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + c);
                        s4.x += o.x; s4.y += o.y; s4.z += o.z; s4.w += o.w;
                    }
                    *reinterpret_cast<float4*>(a.z + ((size_t)split * M + m0 + rlo + r) * N + col0 + c) = s4;
                }
            }
        }
        if (SK > 1) {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) last = atomicAdd(a.counters + pass * NB + nb, 1) == SK - 1;
            __syncthreads();
            if (last) {
                __threadfence();
                for (int r = warp; r < R; r += WK) {
                    const size_t at = ((size_t)m0 + r) * N + col0 + 4 * lane;
                    float4 s4 = __ldcg(reinterpret_cast<const float4*>(a.z + at));
                    for (int o = 1; o < SK; ++o) {
                        const float4 v4 = __ldcg(reinterpret_cast<const float4*>(a.z + (size_t)o * M * N + at));
                        s4.x += v4.x; s4.y += v4.y; s4.z += v4.z; s4.w += v4.w;
                    }
                    float v[4] = {s4.x, s4.y, s4.z, s4.w};
                    finish(v, lane, a.svh, a.bias, col0 + 4 * lane);
                    store4_strided(a.y, a.y_dtype, (size_t)(m0 + r) * y_ld + col0 + 4 * lane, v, (y_ld & 3) == 0);
                }
                if (threadIdx.x == 0) a.counters[pass * NB + nb] = 0;
            }
        }
    }
}

#include "exl3_linear_wc.cuh"

// One extern "C" kernel per instantiation: the fatbin carries __global__ functions, the host resolves them by name.
// Rolling 2-tile prefetch drops WK==4 register usage cleanly to <= 128 regs/thread (4 CTAs/SM) with 0 spills.
#define TF_EXL3_LINEAR_2(K2, CB)                                                         \
    extern "C" __global__ void __launch_bounds__(64)                                     \
        tf_exl3_linear_##K2##_##CB##_2(tf_exl3::LinearArgs a, int y_ld) {                \
        tf_exl3::linear_body<K2, CB, 2>(a, blockIdx.x, y_ld);                            \
    }
#define TF_EXL3_LINEAR_4(K2, CB)                                                         \
    extern "C" __global__ void __launch_bounds__(128, 4)                                 \
        tf_exl3_linear_##K2##_##CB##_4(tf_exl3::LinearArgs a, int y_ld) {                \
        tf_exl3::linear_body<K2, CB, 4>(a, blockIdx.x, y_ld);                            \
    }
#define TF_EXL3_LINEAR_8(K2, CB)                                                         \
    extern "C" __global__ void __launch_bounds__(256)                                    \
        tf_exl3_linear_##K2##_##CB##_8(tf_exl3::LinearArgs a, int y_ld) {                \
        tf_exl3::linear_body<K2, CB, 8>(a, blockIdx.x, y_ld);                            \
    }

// Every width the format serves (linear.cu TF_EXL3_ALL plus 4.5-6.5): whole bits, all codebooks; 7.5 is not a width.
#define TF_EXL3_WIDTHS(K2, CB) TF_EXL3_LINEAR_2(K2, CB) TF_EXL3_LINEAR_4(K2, CB) TF_EXL3_LINEAR_8(K2, CB)
#define TF_EXL3_CODEBOOK(CB)                                                                                \
    TF_EXL3_WIDTHS(2, CB) TF_EXL3_WIDTHS(4, CB) TF_EXL3_WIDTHS(6, CB) TF_EXL3_WIDTHS(8, CB)                 \
    TF_EXL3_WIDTHS(10, CB) TF_EXL3_WIDTHS(12, CB) TF_EXL3_WIDTHS(14, CB) TF_EXL3_WIDTHS(16, CB)
TF_EXL3_CODEBOOK(2) // mul1
TF_EXL3_WIDTHS(3, 2) TF_EXL3_WIDTHS(5, 2) TF_EXL3_WIDTHS(7, 2) TF_EXL3_WIDTHS(9, 2)
TF_EXL3_WIDTHS(11, 2) TF_EXL3_WIDTHS(13, 2)
TF_EXL3_CODEBOOK(1) // mcg
TF_EXL3_CODEBOOK(0) // inst3
// The mid-M kernels for the mul1 widths a dense family serves (3 to 6 bits), P = 1 (17-48 rows) and 2 (49-128).
#define TF_EXL3_MPG(K2, WK, P)                                                           \
    extern "C" __global__ void __launch_bounds__((WK) * 32)                              \
        tf_exl3_mpg_##K2##_##WK##_##P(tf_exl3::LinearArgs a, int y_ld) {                 \
        tf_exl3::linear_mpg_body<K2, 2, WK, P>(a, y_ld);                                 \
    }
#define TF_EXL3_MPG_W(K2) TF_EXL3_MPG(K2, 2, 1) TF_EXL3_MPG(K2, 4, 1) TF_EXL3_MPG(K2, 8, 1) \
    TF_EXL3_MPG(K2, 2, 2) TF_EXL3_MPG(K2, 4, 2) TF_EXL3_MPG(K2, 8, 2)
TF_EXL3_MPG_W(6) TF_EXL3_MPG_W(8) TF_EXL3_MPG_W(10) TF_EXL3_MPG_W(12)
#undef TF_EXL3_MPG_W
#undef TF_EXL3_MPG
// A projection group: up to three layers of one K and warps, one launch; member i takes blocks ends[i - 1]..ends[i].
struct GroupArgs {
    LinearArgs l[3];
    int ends[3];
};
// Member i of a group runs linear_body on its own blocks, exactly as its own launch would.
__device__ __forceinline__ int group_member(const tf_exl3::GroupArgs& g, int b) {
    return b < g.ends[0] ? 0 : b < g.ends[1] ? 1 : 2;
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_group_8_2_4(tf_exl3::GroupArgs g) {
    const int b = blockIdx.x, i = group_member(g, b);
    tf_exl3::linear_body<8, 2, 4>(g.l[i], b - (i ? g.ends[i - 1] : 0), g.l[i].n);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_group_8_2_8(tf_exl3::GroupArgs g) {
    const int b = blockIdx.x, i = group_member(g, b);
    tf_exl3::linear_body<8, 2, 8>(g.l[i], b - (i ? g.ends[i - 1] : 0), g.l[i].n);
}
// A visit's projections (Inkling 2: q, gate, r, k, v): up to five layers of one K, each its own input rows and scales.
struct RotGroup5Args {
    const void* x[5];
    const half* suh[5];
    half* xh[5];
    int x_dtype;
    int m, k;
};
template <typename T>
__device__ __forceinline__ T pick5(const T (&p)[5], int i) {
    return i == 0 ? p[0] : i == 1 ? p[1] : i == 2 ? p[2] : i == 3 ? p[3] : p[4];
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_rot_group5(RotGroup5Args a) {
    const int z = blockIdx.z;
    rot_in_body(pick5(a.x, z), a.x_dtype, pick5(a.suh, z), pick5(a.xh, z), a.k);
}
struct GroupArgs5 {
    LinearArgs l[5];
    int ends[5];
};
// Member i of a five-way group: linear_body on its own blocks, exactly as its own launch would.
template <int K2, int WK>
__device__ __forceinline__ void group5_body(const GroupArgs5& g) {
    const int b = blockIdx.x;
    const int i = b < g.ends[0] ? 0 : b < g.ends[1] ? 1 : b < g.ends[2] ? 2 : b < g.ends[3] ? 3 : 4;
    linear_body<K2, 2, WK>(g.l[i], b - (i ? g.ends[i - 1] : 0), g.l[i].n);
}
#define TF_EXL3_GROUP5(NAME, K2, WK) \
    extern "C" __global__ void __launch_bounds__((WK) * 32) NAME(tf_exl3::GroupArgs5 g) { group5_body<K2, WK>(g); }
TF_EXL3_GROUP5(tf_exl3_group5_8_2_4, 8, 4)
TF_EXL3_GROUP5(tf_exl3_group5_8_2_8, 8, 8)
TF_EXL3_GROUP5(tf_exl3_group5_10_2_4, 10, 4)
TF_EXL3_GROUP5(tf_exl3_group5_10_2_8, 10, 8)
TF_EXL3_GROUP5(tf_exl3_group5_12_2_4, 12, 4)
TF_EXL3_GROUP5(tf_exl3_group5_12_2_8, 12, 8)
#undef TF_EXL3_GROUP5
#undef TF_EXL3_CODEBOOK
#undef TF_EXL3_WIDTHS
}  // namespace tf_exl3
