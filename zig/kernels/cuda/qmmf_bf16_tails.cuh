// Exact-tail BF16 GEMM kernels for small-row Flash-Next projections (qmmf_kernel).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "common/qmm_frag.cuh"

namespace fn_qmmf_opt {

using namespace qmm_frag;

constexpr int GS = 64;
constexpr int TILE_BYTES = 64 * GS * 2;  // 8,192 B per (n64, k64) packed BF16 tile
constexpr int N8_BYTES = 8 * GS * 2;     // 1,024 B per (n8, k64) packed BF16 sub-tile (jj)

// 1. Narrow N <= 8 BF16 tail kernel (96 HC inject tails/chunk: M=2048, N=4, K=10240, SK=8, F32=true)
template <int BM, int STAGES, bool F32, bool FUSE>
struct Narrow8Tile {
    static constexpr int WM = BM / 16;
    static constexpr int THREADS = WM * 32;
    static constexpr int ROW = GS * 2;       // 128 B per input row
    static constexpr int CHUNKS = ROW / 16;  // 8 x 16B chunks
    static constexpr int X = BM * ROW;       // 8,192 B (BM=64) or 4,096 B (BM=32)
    static constexpr int W = N8_BYTES;       // 1,024 B (jj=0 only!)
    static constexpr int STAGE = (X + W + 127) / 128 * 128;
    static constexpr int SMEM = STAGES * STAGE;
};

template <int BM, int STAGES, bool F32, bool FUSE>
__device__ __forceinline__ void qmmf_bf16_narrow8_body(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w,
        float scale, void* __restrict__ out, float* __restrict__ part,
        int M, int N, int K, int SK, int ldx, int plant_fault = 0) {
    using T = Narrow8Tile<BM, STAGES, F32, FUSE>;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int KG = K / GS, slice_groups = KG / SK, per = FUSE ? KG : slice_groups;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int slice = FUSE ? 0 : static_cast<int>(blockIdx.z);
    const int g0 = slice * per;

    auto stage = [&](int s) { return buf + s * T::STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
#pragma unroll
        for (int c = tid; c < BM * T::CHUNKS; c += T::THREADS) {
            const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
            const int row = min(m0 + r, M - 1);
            cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16,
                  x + static_cast<size_t>(row) * ldx + g * GS + ch * 8,
                  m0 + r < M);
        }
        unsigned char* pw = p + T::X;
        const unsigned char* src_w = w + static_cast<size_t>(g) * TILE_BYTES;
        if constexpr (T::THREADS >= 64) {
            if (tid < 64) cp16(pw + tid * 16, src_w + tid * 16);
        } else {
            for (int c = tid; c < 64; c += T::THREADS) cp16(pw + c * 16, src_w + c * 16);
        }
    };

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float tot[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < per) load(s, g0 + s);
        commit();
    }

    for (int it = 0; it < per; ++it) {
        if constexpr (FUSE) {
            if (it > 0 && it % slice_groups == 0) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    tot[e] = (it == slice_groups) ? acc[e] : (tot[e] + acc[e]);
                    acc[e] = 0.f;
                }
            }
        }
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < per) load(next % STAGES, g0 + next);
        commit();

        const unsigned char* p = stage(it % STAGES);
        const uint2* pw2 = reinterpret_cast<const uint2*>(p + T::X);
        const int r_base = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ch_lane = (lane >> 4);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            ldmatrix4(a, p + r_base * T::ROW + swz<T::CHUNKS>(r_base, kt * 2 + ch_lane) * 16);
            const uint2 v = pw2[kt * 32 + lane];
            mma(acc, a, v.x, v.y);
        }
    }
    wait<0>();
    __syncthreads();

    if constexpr (FUSE) {
        if (SK > 1) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[e] = tot[e] + acc[e];
        }
    }
    if (plant_fault && blockIdx.x == 0 && blockIdx.z == 0 && tid == 0) acc[0] += 1.0f;

    const int col = (lane & 3) * 2;
    if (col >= N) return;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int row = m0 + warp * 16 + (lane >> 2) + h * 8;
        if (row >= M) continue;
        if (SK > 1 && !FUSE) {
            float* dst = part + (static_cast<size_t>(slice) * M + row) * N + col;
            dst[0] = acc[2 * h];
            if (col + 1 < N) dst[1] = acc[2 * h + 1];
            continue;
        }
        const float v0 = acc[2 * h] * scale, v1 = acc[2 * h + 1] * scale;
        if constexpr (F32) {
            float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * N + col;
            dst[0] = v0;
            if (col + 1 < N) dst[1] = v1;
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * N + col;
            if (col + 1 < N && (N & 1) == 0)
                *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
            else {
                dst[0] = __float2bfloat16_rn(v0);
                if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
            }
        }
    }
}

// 2. Narrow N <= 48 BF16 tail kernel (36 DeltaNet a/b tails/chunk: M=2048, N=48, K=2560, SK=4, FUSE=true)
template <int BM, int WK, int STAGES>
struct Narrow48KTile {
    static constexpr int WN = 3;
    static constexpr int NT = 2;              // 6 n8-tiles = 48 cols
    static constexpr int THREADS = WK * WN * 32;
    static constexpr int ROW = GS * 2;        // 128 B
    static constexpr int CHUNKS = ROW / 16;   // 8
    static constexpr int X = BM * ROW;        // 2,048 B (BM=16)
    static constexpr int W = 6 * N8_BYTES;    // 6,144 B (jj=0..5)
    static constexpr int STAGE = (X + W + 127) / 128 * 128;  // 8,192 B
    static constexpr int PER_WK = STAGES * STAGE;
    static constexpr int REDUCE = (WK > 1) ? (WK * WN * 32 * NT * 4 * 4) : 0;  // partials per (wk, wn, lane, j, e)
    static constexpr int SMEM = (WK * PER_WK > REDUCE) ? (WK * PER_WK) : REDUCE;
};

template <int BM, int WK, int STAGES, bool F32>
__device__ __forceinline__ void qmmf_bf16_narrow48_wk_body(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w,
        float scale, void* __restrict__ out,
        int M, int N, int K, int SK, int ldx, int plant_fault = 0) {
    static_assert(BM == 16 && (WK == 1 || WK == 2 || WK == 4), "BM=16, WK in {1,2,4}");
    using T = Narrow48KTile<BM, WK, STAGES>;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int wk = warp / T::WN, wn = warp % T::WN;
    const int sub_tid = wn * 32 + lane;
    constexpr int SUB_THREADS = T::WN * 32;  // 96
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int KG = K / GS, slice_groups = KG / SK;
    const int slices_per_wk = SK / WK;
    const int per = slices_per_wk * slice_groups;
    const int g0 = wk * per;

    unsigned char* my_buf = buf + wk * T::PER_WK;
    auto stage = [&](int s) { return my_buf + s * T::STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
        for (int c = sub_tid; c < BM * T::CHUNKS; c += SUB_THREADS) {
            const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
            const int row = min(m0 + r, M - 1);
            cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16,
                  x + static_cast<size_t>(row) * ldx + g * GS + ch * 8,
                  m0 + r < M);
        }
        unsigned char* pw = p + T::X;
        const unsigned char* src_w = w + static_cast<size_t>(g) * TILE_BYTES;
        for (int c = sub_tid; c < T::W / 16; c += SUB_THREADS) cp16(pw + c * 16, src_w + c * 16);
    };

    float acc[T::NT][4];
    float tot[T::NT][4];
#pragma unroll
    for (int j = 0; j < T::NT; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) { acc[j][e] = 0.f; tot[j][e] = 0.f; }

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < per) load(s, g0 + s);
        commit();
    }

    for (int it = 0; it < per; ++it) {
        if (slices_per_wk > 1 && it > 0 && it % slice_groups == 0) {
#pragma unroll
            for (int j = 0; j < T::NT; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    tot[j][e] = (it == slice_groups) ? acc[j][e] : (tot[j][e] + acc[j][e]);
                    acc[j][e] = 0.f;
                }
        }
        wait<STAGES - 2>();
        if constexpr (WK == 1) __syncthreads();
        else asm volatile("bar.sync %0, %1;\n" :: "r"(wk + 1), "r"(SUB_THREADS));
        const int next = it + STAGES - 1;
        if (next < per) load(next % STAGES, g0 + next);
        commit();

        const unsigned char* p = stage(it % STAGES);
        const uint2* pw2 = reinterpret_cast<const uint2*>(p + T::X);
        const int r_base = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ch_lane = (lane >> 4);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            ldmatrix4(a, p + r_base * T::ROW + swz<T::CHUNKS>(r_base, kt * 2 + ch_lane) * 16);
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                const uint2 v = pw2[((wn * T::NT + j) * 4 + kt) * 32 + lane];
                mma(acc[j], a, v.x, v.y);
            }
        }
    }
    wait<0>();
    __syncthreads();

    if constexpr (WK == 1) {
        if (SK > 1) {
#pragma unroll
            for (int j = 0; j < T::NT; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[j][e] = tot[j][e] + acc[j][e];
        }
    } else {
        // Note: if slices_per_wk == 2 (WK=2, SK=4), we must preserve exact order (((s0+s1)+s2)+s3)!
        float* red = reinterpret_cast<float*>(buf);
        if (slices_per_wk == 1) {
            // Each wk holds 1 slice: store [wk][sub_tid][8]
            float* dst = red + (wk * SUB_THREADS + sub_tid) * 8;
#pragma unroll
            for (int j = 0; j < T::NT; ++j)
                *reinterpret_cast<float4*>(dst + j * 4) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
            __syncthreads();
            if (wk == 0) {
#pragma unroll
                for (int p = 1; p < WK; ++p) {
                    const float* src = red + (p * SUB_THREADS + sub_tid) * 8;
#pragma unroll
                    for (int j = 0; j < T::NT; ++j) {
                        const float4 v = *reinterpret_cast<const float4*>(src + j * 4);
                        acc[j][0] += v.x; acc[j][1] += v.y; acc[j][2] += v.z; acc[j][3] += v.w;
                    }
                }
            }
        } else {
            // WK=2, SK=4 (slices_per_wk==2): wk=0 has tot=s0, acc=s1; wk=1 has tot=s2, acc=s3!
            if (wk == 1) {
                float* d2 = red + (0 * SUB_THREADS + sub_tid) * 8;
                float* d3 = red + (1 * SUB_THREADS + sub_tid) * 8;
#pragma unroll
                for (int j = 0; j < T::NT; ++j) {
                    *reinterpret_cast<float4*>(d2 + j * 4) = make_float4(tot[j][0], tot[j][1], tot[j][2], tot[j][3]);
                    *reinterpret_cast<float4*>(d3 + j * 4) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
                }
            }
            __syncthreads();
            if (wk == 0) {
                const float* s2 = red + (0 * SUB_THREADS + sub_tid) * 8;
                const float* s3 = red + (1 * SUB_THREADS + sub_tid) * 8;
#pragma unroll
                for (int j = 0; j < T::NT; ++j) {
                    const float4 v2 = *reinterpret_cast<const float4*>(s2 + j * 4);
                    const float4 v3 = *reinterpret_cast<const float4*>(s3 + j * 4);
                    acc[j][0] = ((tot[j][0] + acc[j][0]) + v2.x) + v3.x;
                    acc[j][1] = ((tot[j][1] + acc[j][1]) + v2.y) + v3.y;
                    acc[j][2] = ((tot[j][2] + acc[j][2]) + v2.z) + v3.z;
                    acc[j][3] = ((tot[j][3] + acc[j][3]) + v2.w) + v3.w;
                }
            }
        }
    }
    if constexpr (WK > 1) {
        if (wk != 0) return;  // Safe post-barrier exit: no __syncthreads() follows in epilogue.
    }
    if (plant_fault && blockIdx.x == 0 && tid == 0) acc[0][0] += 1.0f;

#pragma unroll
    for (int j = 0; j < T::NT; ++j) {
        const int col = wn * 16 + j * 8 + (lane & 3) * 2;
        if (col >= N) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = m0 + (lane >> 2) + h * 8;
            if (row >= M) continue;
            const float v0 = acc[j][2 * h] * scale, v1 = acc[j][2 * h + 1] * scale;
            if constexpr (F32) {
                float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * N + col;
                dst[0] = v0;
                if (col + 1 < N) dst[1] = v1;
            } else {
                __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * N + col;
                if (col + 1 < N && (N & 1) == 0)
                    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                else {
                    dst[0] = __float2bfloat16_rn(v0);
                    if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                }
            }
        }
    }
}

// 3. Large-N BF16 prompt tile for sm_80 AND sm_86 (12 Attn k/v/indexer tails/chunk: M=2048, N=1152, K=2560, SK=4, FUS
template <int BM, int BN, int STAGES, bool SMEM_TOT = false>
struct PromptK64Tile {
    static constexpr int WM = 2, WN = 4;
    static constexpr int THREADS = WM * WN * 32;  // 256
    static constexpr int MT = BM / WM / 16;       // 2 (BM=64)
    static constexpr int NT = BN / WN / 8;        // 4 (BN=128)
    static constexpr int ROW = GS * 2;            // 128 B
    static constexpr int CHUNKS = ROW / 16;       // 8
    static constexpr int X = BM * ROW;            // 8,192 B (BM=64)
    static constexpr int W = BN * GS * 2;         // 16,384 B (BN=128 = 2 x TILE_BYTES)
    static constexpr int STAGE = (X + W + 127) / 128 * 128;  // 24,576 B
    static constexpr int TOT_BYTES = SMEM_TOT ? (THREADS * MT * NT * 4 * 4) : 0;  // 32,768 B for 64x128
    static constexpr int SMEM = STAGES * STAGE + TOT_BYTES;
};

static_assert(PromptK64Tile<64, 128, 2, true>::SMEM  == 81920, "64x128 s2 smemtot must be 80 KiB (<= 99 KiB, 2 CTAs/SM sm_80)");
static_assert(PromptK64Tile<64, 128, 3, false>::SMEM == 73728, "64x128 s3 regtot must be 72 KiB (<= 99 KiB)");

template <int BM, int BN, int STAGES, bool F32, bool FUSE, bool SMEM_TOT = false>
__device__ __forceinline__ void qmmf_bf16_prompt_k64_body(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w,
        float scale, void* __restrict__ out, float* __restrict__ part,
        int M, int N, int K, int SK, int ldx, int group, int plant_fault = 0) {
    using T = PromptK64Tile<BM, BN, STAGES, SMEM_TOT>;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp / T::WN, wn = warp % T::WN;
    const int KG = K / GS, slice_groups = KG / SK, per = FUSE ? KG : slice_groups;
    const int2 at = tile_of(static_cast<int>(blockIdx.x), M, N, BM, BN, group);
    const int m0 = at.x, n0 = at.y;
    const int slice = FUSE ? 0 : static_cast<int>(blockIdx.z);
    const int g0 = slice * per;

    float* sm_tot = SMEM_TOT ? reinterpret_cast<float*>(buf + STAGES * T::STAGE) : nullptr;
    auto stage = [&](int s) { return buf + s * T::STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
        for (int c = tid; c < BM * T::CHUNKS; c += T::THREADS) {
            const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
            const int row = min(m0 + r, M - 1);
            cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16,
                  x + static_cast<size_t>(row) * ldx + g * GS + ch * 8,
                  m0 + r < M);
        }
        unsigned char* pw = p + T::X;
        constexpr int T16 = TILE_BYTES / 16;  // 512 x 16B per 64-col tile
        for (int c = tid; c < T::W / 16; c += T::THREADS) {
            const int t = c / T16, off = c % T16;
            cp16(pw + c * 16, w + (static_cast<size_t>(n0 / 64 + t) * KG + g) * TILE_BYTES + off * 16);
        }
    };

    float acc[T::MT][T::NT][4];
    float tot[(FUSE && !SMEM_TOT) ? T::MT : 1][(FUSE && !SMEM_TOT) ? T::NT : 1][4];
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < per) load(s, g0 + s);
        commit();
    }

    for (int it = 0; it < per; ++it) {
        if constexpr (FUSE) {
            if (it > 0 && it % slice_groups == 0) {
                if constexpr (SMEM_TOT) {
                    float* dst_t = sm_tot + tid * (T::MT * T::NT * 4);
                    const bool first = (it == slice_groups);
#pragma unroll
                    for (int i = 0; i < T::MT; ++i)
#pragma unroll
                        for (int j = 0; j < T::NT; ++j) {
                            const int idx = (i * T::NT + j) * 4;
                            if (first) {
                                *reinterpret_cast<float4*>(dst_t + idx) = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                            } else {
                                float4 prev = *reinterpret_cast<const float4*>(dst_t + idx);
                                prev.x += acc[i][j][0]; prev.y += acc[i][j][1];
                                prev.z += acc[i][j][2]; prev.w += acc[i][j][3];
                                *reinterpret_cast<float4*>(dst_t + idx) = prev;
                            }
                            acc[i][j][0] = 0.f; acc[i][j][1] = 0.f; acc[i][j][2] = 0.f; acc[i][j][3] = 0.f;
                        }
                } else {
#pragma unroll
                    for (int i = 0; i < T::MT; ++i)
#pragma unroll
                        for (int j = 0; j < T::NT; ++j)
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                tot[i][j][e] = (it == slice_groups) ? acc[i][j][e] : (tot[i][j][e] + acc[i][j][e]);
                                acc[i][j][e] = 0.f;
                            }
                }
            }
        }
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < per) load(next % STAGES, g0 + next);
        commit();

        const unsigned char* p = stage(it % STAGES);
        const uint2* pw2 = reinterpret_cast<const uint2*>(p + T::X);
        const int ch_lane = lane >> 4;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[T::MT][4];
#pragma unroll
            for (int i = 0; i < T::MT; ++i) {
                const int r = wm * (BM / T::WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix4(a[i], p + r * T::ROW + swz<T::CHUNKS>(r, kt * 2 + ch_lane) * 16);
            }
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                const uint2 v = pw2[((wn * T::NT + j) * 4 + kt) * 32 + lane];
#pragma unroll
                for (int i = 0; i < T::MT; ++i) mma(acc[i][j], a[i], v.x, v.y);
            }
        }
    }
    wait<0>();
    __syncthreads();

    if constexpr (FUSE) {
        if (SK > 1) {
            if constexpr (SMEM_TOT) {
                const float* src_t = sm_tot + tid * (T::MT * T::NT * 4);
#pragma unroll
                for (int i = 0; i < T::MT; ++i)
#pragma unroll
                    for (int j = 0; j < T::NT; ++j) {
                        const float4 prev = *reinterpret_cast<const float4*>(src_t + (i * T::NT + j) * 4);
                        acc[i][j][0] = prev.x + acc[i][j][0];
                        acc[i][j][1] = prev.y + acc[i][j][1];
                        acc[i][j][2] = prev.z + acc[i][j][2];
                        acc[i][j][3] = prev.w + acc[i][j][3];
                    }
            } else {
#pragma unroll
                for (int i = 0; i < T::MT; ++i)
#pragma unroll
                    for (int j = 0; j < T::NT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e) acc[i][j][e] = tot[i][j][e] + acc[i][j][e];
            }
        }
    }
    if (plant_fault && blockIdx.x == 0 && blockIdx.z == 0 && tid == 0) acc[0][0][0] += 1.0f;

#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int col = n0 + wn * (BN / T::WN) + j * 8 + (lane & 3) * 2;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / T::WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                if (SK > 1 && !FUSE) {
                    float* dst = part + (static_cast<size_t>(slice) * M + row) * N + col;
                    if (col < N) dst[0] = acc[i][j][2 * h];
                    if (col + 1 < N) dst[1] = acc[i][j][2 * h + 1];
                    continue;
                }
                const float v0 = acc[i][j][2 * h] * scale, v1 = acc[i][j][2 * h + 1] * scale;
                if constexpr (F32) {
                    float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * N + col;
                    if (col < N) dst[0] = v0;
                    if (col + 1 < N) dst[1] = v1;
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * N + col;
                    if (col + 1 < N && (N & 1) == 0)
                        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                    else {
                        if (col < N) dst[0] = __float2bfloat16_rn(v0);
                        if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                    }
                }
            }
        }
}

}  // namespace fn_qmmf_opt

extern "C" __global__ void __launch_bounds__(128) tf_qmmf_bf16_narrow8_bm64(
        const __nv_bfloat16* x, const unsigned char* w, float scale, void* out, float* part,
        int M, int N, int K, int SK, int ldx, int plant_fault) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    fn_qmmf_opt::qmmf_bf16_narrow8_body<64, 3, true, false>(x, w, scale, out, part, M, N, K, SK, ldx, plant_fault);
#endif
}

extern "C" __global__ void __launch_bounds__(384) tf_qmmf_bf16_narrow48_wk4(
        const __nv_bfloat16* x, const unsigned char* w, float scale, void* out,
        int M, int N, int K, int SK, int ldx, int plant_fault) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    fn_qmmf_opt::qmmf_bf16_narrow48_wk_body<16, 4, 2, false>(x, w, scale, out, M, N, K, SK, ldx, plant_fault);
#endif
}

extern "C" __global__ void __launch_bounds__(192) tf_qmmf_bf16_narrow48_wk2(
        const __nv_bfloat16* x, const unsigned char* w, float scale, void* out,
        int M, int N, int K, int SK, int ldx, int plant_fault) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    fn_qmmf_opt::qmmf_bf16_narrow48_wk_body<16, 2, 2, false>(x, w, scale, out, M, N, K, SK, ldx, plant_fault);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_qmmf_bf16_prompt_k64_smtot(
        const __nv_bfloat16* x, const unsigned char* w, float scale, void* out, float* part,
        int M, int N, int K, int SK, int ldx, int group, int plant_fault) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    fn_qmmf_opt::qmmf_bf16_prompt_k64_body<64, 128, 2, false, true, true>(
        x, w, scale, out, part, M, N, K, SK, ldx, group, plant_fault);
#endif
}
