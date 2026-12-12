// Blackwell sm_120a W8A8 FP8 (m16n8k32 kind::mxf8f6f4.block_scale ue8m0) dense prefill GEMM + X quantizer.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "common/block_scale_mma.cuh"
#include "common/cp_async.cuh"
#include "common/qmm_frag.cuh"
#include "mma4.cuh"

namespace tf_qmmf_prompt_fp8 {

using qmm_frag::ldmatrix4;
using qmm_frag::tile_of;
using tf_common::cp16;
using tf_common::cp16z;
using tf_common::cp_commit;
using tf_common::cp_wait;
using tf_common::ld_nc2;
using tf_common::mma_mx_e4m3;

// ceil(log2(max(amax, 1e-30) / 448)) clamped to [-126, 126] so both 2^e and 2^-e are normal IEEE floats.
__device__ __forceinline__ int fp8_e8m0_exp(float amax) {
    const float p = fmaxf(amax, 1e-30f) * (1.0f / 448.0f);
    const uint32_t b = __float_as_uint(p);
    int e = static_cast<int>((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
    if (e < -126) e = -126;
    if (e > 126) e = 126;
    return e;
}

__device__ __forceinline__ float pow2_neg(int e) {
    return __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
}

__device__ __forceinline__ float2 bf16x2_to_f2(uint32_t u) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

__device__ __forceinline__ uint32_t pack_4xf32_to_e4m3(float2 a, float2 b) {
    const uint16_t lo = __nv_cvt_float2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
    const uint16_t hi = __nv_cvt_float2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

constexpr int TILE_M = 128;
constexpr int TILE_N = 128;
constexpr int TILE_K = 64;
constexpr int WARPS_M = 2;
constexpr int WARPS_N = 4;
constexpr int THREADS = WARPS_M * WARPS_N * 32;  // 256
constexpr int MT = TILE_M / WARPS_M / 16;        // 4
constexpr int NT = TILE_N / WARPS_N / 8;         // 4
constexpr int CHUNKS = TILE_K / 16;              // 4 (16-byte chunks per X row)
constexpr int X_STAGE_BYTES = TILE_M * TILE_K;   // 8192
constexpr int W_STAGE_BYTES = TILE_N * TILE_K;   // 8192

// MXFP8: 3 stages of (X[8192] + W[8192]) = 49152 bytes (48 KiB exact -> 2 CTAs/SM on sm_120).
constexpr int MX_STAGES = 3;
constexpr int MX_STAGE_BYTES = X_STAGE_BYTES + W_STAGE_BYTES;  // 16384
constexpr int MX_SMEM_BYTES = MX_STAGES * MX_STAGE_BYTES;      // 49152
static_assert(MX_SMEM_BYTES == 49152, "MXFP8 prompt FP8 TC must stay <= 48 KiB for 2 CTAs/SM");

// BF16 weights: 3-stage cp.async X (24576 B) + 2-stage W_fp8 (16384 B) + SB (512 B) = 41472 B (< 48 KiB).
constexpr int BF_X_STAGES = 3;
constexpr int BF_W_STAGES = 2;
constexpr int BF_SB_BYTES = 16 * 8 * 2;  // 256 B per W stage (16 n8 tiles * 8 rows * 2 k32 halves)
constexpr int BF_SMEM_BYTES = BF_X_STAGES * X_STAGE_BYTES + BF_W_STAGES * (W_STAGE_BYTES + BF_SB_BYTES);  // 41472
static_assert(BF_SMEM_BYTES <= 49152, "BF16 prompt FP8 TC must stay <= 48 KiB for 2 CTAs/SM");

template <bool F32>
__device__ __forceinline__ void store_epilogue(const float (&acc)[MT][NT][4], float scale, void* __restrict__ out,
                                               int M, int N, int m0, int n0, int wm, int wn, int lane) {
    const int g = lane >> 2;
    const int t = lane & 3;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = n0 + wn * (TILE_N / WARPS_N) + j * 8 + t * 2;
            if (col >= N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (TILE_M / WARPS_M) + i * 16 + g + h * 8;
                if (row >= M) continue;
                const float v0 = acc[i][j][2 * h] * scale;
                const float v1 = acc[i][j][2 * h + 1] * scale;
                if constexpr (F32) {
                    float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * N + col;
                    dst[0] = v0;
                    if (col + 1 < N) dst[1] = v1;
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * N + col;
                    if (col + 1 < N && (N & 1) == 0) {
                        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                    } else {
                        dst[0] = __float2bfloat16_rn(v0);
                        if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                    }
                }
            }
        }
    }
}

template <bool F32>
__device__ __forceinline__ void prompt_fp8_mxfp8_body(const uint8_t* __restrict__ x_fp8,
                                                      const uint8_t* __restrict__ x_scales,
                                                      const uint8_t* __restrict__ w,
                                                      const uint8_t* __restrict__ bs,
                                                      float scale,
                                                      void* __restrict__ out,
                                                      int M, int N, int K, int npad, int band) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int2 at = tile_of(blockIdx.x, M, N, TILE_M, TILE_N, band);
    const int m0 = at.x;
    const int n0 = at.y;
    const int KG = K / TILE_K;
    const int K32 = K >> 5;
    const int t0 = n0 / 64;
    const bool has_t1 = (n0 + 64) < npad;

    auto stage_x = [&](int s) -> unsigned char* { return buf + s * MX_STAGE_BYTES; };
    auto stage_w = [&](int s) -> unsigned char* { return buf + s * MX_STAGE_BYTES + X_STAGE_BYTES; };

    auto load_stage = [&](int s, int gk) {
        unsigned char* px = stage_x(s);
        unsigned char* pw = stage_w(s);
        // 128 * 4 = 512 16-byte chunks -> 2 iterations for 256 threads
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int c = iter * THREADS + tid;
            const int r = c / CHUNKS;
            const int ch = c % CHUNKS;
            const int row = min(m0 + r, M - 1);
            cp16z(px + r * TILE_K + mma4::chunk<mma4::A8>(r, ch) * 16,
                  x_fp8 + static_cast<size_t>(row) * K + gk * TILE_K + ch * 16,
                  (m0 + r) < M);
        }
        // W: two 64x64 tiles = 8192 bytes = 512 16-byte chunks -> 2 iterations for 256 threads.
#pragma unroll
        for (int t_half = 0; t_half < 2; ++t_half) {
            const bool valid_w = (t_half == 0) || has_t1;
            const size_t tile_off = (static_cast<size_t>(t0 + t_half) * KG + gk) * 4096;
            cp16z(pw + (t_half * 256 + tid) * 16,
                  w + tile_off + tid * 16,
                  valid_w);
        }
        cp_commit();
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    if (KG > 0) load_stage(0, 0);
    if (KG > 1) load_stage(1, 1);
    if (KG > 1) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();

    for (int gk = 0; gk < KG; ++gk) {
        if (gk + 2 < KG) load_stage((gk + 2) % MX_STAGES, gk + 2);

        const unsigned char* px = stage_x(gk % MX_STAGES);
        const unsigned char* pw = stage_w(gk % MX_STAGES);

        // Preload UE8M0 scale pairs (k0..31 in low byte, k32..63 in high byte) from L1/L2.
        uint16_t sa_pair[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r = m0 + wm * (TILE_M / WARPS_M) + i * 16 + g + ((t & 1) << 3);
            sa_pair[i] = r < M ? __ldg(reinterpret_cast<const uint16_t*>(x_scales + static_cast<size_t>(r) * K32 + gk * 2))
                               : 0x7F7Fu;
        }
        uint16_t sb_pair[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int jj = wn * NT + j;
            const int t_half = jj >> 3;
            const int row_in_64 = (jj & 7) * 8 + g;
            const bool valid_w = (t_half == 0) || has_t1;
            sb_pair[j] = valid_w
                             ? __ldg(reinterpret_cast<const uint16_t*>(
                                   bs + ((static_cast<size_t>(t0 + t_half) * KG + gk) * 64 + row_in_64) * 2))
                             : 0x7F7Fu;
        }

        // Load both K32 halves of W once per K64 step into uint4 (zero bank conflicts across 32 lanes).
        uint4 wq[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int jj = wn * NT + j;
            wq[j] = *reinterpret_cast<const uint4*>(pw + (jj * 32 + lane) * 16);
        }

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t a[MT][4];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r = wm * (TILE_M / WARPS_M) + i * 16 + (lane & 15);
                const int ch = h * 2 + (lane >> 4);
                ldmatrix4(a[i], px + r * TILE_K + mma4::chunk<mma4::A8>(r, ch) * 16);
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const uint32_t sa = h == 0 ? (sa_pair[i] & 0xFFu) : (sa_pair[i] >> 8);
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t sb = h == 0 ? (sb_pair[j] & 0xFFu) : (sb_pair[j] >> 8);
                    const uint32_t b[2] = {h == 0 ? wq[j].x : wq[j].z, h == 0 ? wq[j].y : wq[j].w};
                    mma_mx_e4m3(acc[i][j], a[i], b, sa, sb);
                }
            }
        }

        if (gk + 2 < KG) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();
    }

    store_epilogue<F32>(acc, scale, out, M, N, m0, n0, wm, wn, lane);
#else
    (void)x_fp8; (void)x_scales; (void)w; (void)bs; (void)scale; (void)out;
    (void)M; (void)N; (void)K; (void)npad; (void)band;
    __trap();
#endif
}

template <bool F32>
__device__ __forceinline__ void prompt_fp8_bf16_body(const uint8_t* __restrict__ x_fp8,
                                                     const uint8_t* __restrict__ x_scales,
                                                     const uint8_t* __restrict__ w,
                                                     float scale,
                                                     void* __restrict__ out,
                                                     int M, int N, int K, int npad, int band) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int2 at = tile_of(blockIdx.x, M, N, TILE_M, TILE_N, band);
    const int m0 = at.x;
    const int n0 = at.y;
    const int KG = K / TILE_K;
    const int K32 = K >> 5;
    const int t0 = n0 / 64;
    const bool has_t1 = (n0 + 64) < npad;

    auto stage_x = [&](int s) -> unsigned char* { return buf + s * X_STAGE_BYTES; };
    auto stage_w = [&](int s) -> unsigned char* {
        return buf + BF_X_STAGES * X_STAGE_BYTES + s * (W_STAGE_BYTES + BF_SB_BYTES);
    };
    auto stage_sb = [&](int s) -> unsigned char* { return stage_w(s) + W_STAGE_BYTES; };

    auto load_x = [&](int s, int gk) {
        unsigned char* px = stage_x(s);
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int c = iter * THREADS + tid;
            const int r = c / CHUNKS;
            const int ch = c % CHUNKS;
            const int row = min(m0 + r, M - 1);
            cp16z(px + r * TILE_K + mma4::chunk<mma4::A8>(r, ch) * 16,
                  x_fp8 + static_cast<size_t>(row) * K + gk * TILE_K + ch * 16,
                  (m0 + r) < M);
        }
        cp_commit();
    };

    // Each of the 8 warps loads 2 n8 tiles (jj = warp * 2 + p, p=0..1) x 2 K32 halves (h=0..1).
    auto prefetch_w_bf16 = [&](int gk, uint2 (&v0)[2][2], uint2 (&v1)[2][2]) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int jj = warp * 2 + p;
            const int t_half = jj >> 3;
            const int jj_in_64 = jj & 7;
            const bool valid_w = (t_half == 0) || has_t1;
            const uint2* wp = reinterpret_cast<const uint2*>(
                w + (((static_cast<size_t>(t0 + t_half) * KG + gk) * 8 + jj_in_64) * 1024));
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                v0[p][h] = valid_w ? ld_nc2(wp + (h * 2 + 0) * 32 + lane) : make_uint2(0u, 0u);
                v1[p][h] = valid_w ? ld_nc2(wp + (h * 2 + 1) * 32 + lane) : make_uint2(0u, 0u);
            }
        }
    };

    auto quant_store_w_bf16 = [&](int s, const uint2 (&v0)[2][2], const uint2 (&v1)[2][2]) {
        uint4* pw = reinterpret_cast<uint4*>(stage_w(s));
        uint8_t* psb = stage_sb(s);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int jj = warp * 2 + p;
            uint32_t b[2][2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float2 f0 = bf16x2_to_f2(v0[p][h].x);
                const float2 f1 = bf16x2_to_f2(v0[p][h].y);
                const float2 f2 = bf16x2_to_f2(v1[p][h].x);
                const float2 f3 = bf16x2_to_f2(v1[p][h].y);
                float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                   fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                const int e = fp8_e8m0_exp(amax);
                const float inv = pow2_neg(e);
                b[h][0] = pack_4xf32_to_e4m3(make_float2(f0.x * inv, f0.y * inv),
                                              make_float2(f1.x * inv, f1.y * inv));
                b[h][1] = pack_4xf32_to_e4m3(make_float2(f2.x * inv, f2.y * inv),
                                              make_float2(f3.x * inv, f3.y * inv));
                if (t == 0) psb[(jj * 8 + g) * 2 + h] = static_cast<uint8_t>(e + 127);
            }
            pw[jj * 32 + lane] = make_uint4(b[0][0], b[0][1], b[1][0], b[1][1]);
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    uint2 v0_cur[2][2], v1_cur[2][2];
    if (KG > 0) {
        load_x(0, 0);
        prefetch_w_bf16(0, v0_cur, v1_cur);
    }
    if (KG > 1) load_x(1, 1);
    if (KG > 0) quant_store_w_bf16(0, v0_cur, v1_cur);
    if (KG > 1) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();

    for (int gk = 0; gk < KG; ++gk) {
        if (gk + 2 < KG) load_x((gk + 2) % BF_X_STAGES, gk + 2);

        uint2 v0_next[2][2], v1_next[2][2];
        if (gk + 1 < KG) prefetch_w_bf16(gk + 1, v0_next, v1_next);

        const unsigned char* px = stage_x(gk % BF_X_STAGES);
        const uint4* pw = reinterpret_cast<const uint4*>(stage_w(gk & 1));
        const uint16_t* psb = reinterpret_cast<const uint16_t*>(stage_sb(gk & 1));

        uint16_t sa_pair[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r = m0 + wm * (TILE_M / WARPS_M) + i * 16 + g + ((t & 1) << 3);
            sa_pair[i] = r < M ? __ldg(reinterpret_cast<const uint16_t*>(x_scales + static_cast<size_t>(r) * K32 + gk * 2))
                               : 0x7F7Fu;
        }
        uint16_t sb_pair[NT];
        uint4 wq[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int jj = wn * NT + j;
            wq[j] = pw[jj * 32 + lane];
            sb_pair[j] = psb[jj * 8 + g];
        }

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t a[MT][4];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r = wm * (TILE_M / WARPS_M) + i * 16 + (lane & 15);
                const int ch = h * 2 + (lane >> 4);
                ldmatrix4(a[i], px + r * TILE_K + mma4::chunk<mma4::A8>(r, ch) * 16);
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const uint32_t sa = h == 0 ? (sa_pair[i] & 0xFFu) : (sa_pair[i] >> 8);
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t sb = h == 0 ? (sb_pair[j] & 0xFFu) : (sb_pair[j] >> 8);
                    const uint32_t b[2] = {h == 0 ? wq[j].x : wq[j].z, h == 0 ? wq[j].y : wq[j].w};
                    mma_mx_e4m3(acc[i][j], a[i], b, sa, sb);
                }
            }
        }

        if (gk + 1 < KG) quant_store_w_bf16((gk + 1) & 1, v0_next, v1_next);
        if (gk + 2 < KG) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();
    }

    store_epilogue<F32>(acc, scale, out, M, N, m0, n0, wm, wn, lane);
#else
    (void)x_fp8; (void)x_scales; (void)w; (void)scale; (void)out;
    (void)M; (void)N; (void)K; (void)npad; (void)band;
    __trap();
#endif
}

}  // namespace tf_qmmf_prompt_fp8

// Online BF16 [M, K] -> E4M3 [M, K] (qmmf 16-elem order) + UE8M0 block-32 scales (64 quads/block).
extern "C" __global__ __launch_bounds__(256, 2)
void tf_qmmf_quant_x_fp8_rowwise(const __nv_bfloat16* __restrict__ x,
                                 uint8_t* __restrict__ x_fp8,
                                 uint8_t* __restrict__ x_scales,
                                 int M, int K, int ldx) {
    const long long tid = threadIdx.x;
    const long long blk = static_cast<long long>(blockIdx.x) * 64 + (tid >> 2);
    const long long k32 = K >> 5;
    const long long total = static_cast<long long>(M) * k32;
    const int t = static_cast<int>(tid & 3);
    const bool active = blk < total;

    float2 f0 = make_float2(0.0f, 0.0f);
    float2 f1 = make_float2(0.0f, 0.0f);
    float2 f2 = make_float2(0.0f, 0.0f);
    float2 f3 = make_float2(0.0f, 0.0f);
    long long row = 0;
    long long kb = 0;

    if (active) {
        row = blk / k32;
        kb = blk % k32;
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(row) * ldx + kb * 32 + t * 8));
        f0 = tf_qmmf_prompt_fp8::bf16x2_to_f2(raw.x);
        f1 = tf_qmmf_prompt_fp8::bf16x2_to_f2(raw.y);
        f2 = tf_qmmf_prompt_fp8::bf16x2_to_f2(raw.z);
        f3 = tf_qmmf_prompt_fp8::bf16x2_to_f2(raw.w);
    }

    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const int e = tf_qmmf_prompt_fp8::fp8_e8m0_exp(amax);
    const float inv = tf_qmmf_prompt_fp8::pow2_neg(e);

    const uint32_t p0 = tf_qmmf_prompt_fp8::pack_4xf32_to_e4m3(
        make_float2(f0.x * inv, f0.y * inv), make_float2(f1.x * inv, f1.y * inv));
    const uint32_t p1 = tf_qmmf_prompt_fp8::pack_4xf32_to_e4m3(
        make_float2(f2.x * inv, f2.y * inv), make_float2(f3.x * inv, f3.y * inv));

    const uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
    const uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, p1, 1);

    if (active) {
        const uint32_t lo = (t & 1) ? q1 : p0;
        const uint32_t hi = (t & 1) ? p1 : q0;
        const uint32_t out0 = __byte_perm(lo, hi, 0x5410u);
        const uint32_t out1 = __byte_perm(lo, hi, 0x7632u);
        *reinterpret_cast<uint2*>(x_fp8 + static_cast<size_t>(row) * K + kb * 32 + t * 8) = make_uint2(out0, out1);
        if (t == 0) x_scales[static_cast<size_t>(row) * k32 + kb] = static_cast<uint8_t>(e + 127);
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void tf_qmmf_prompt_fp8_mxfp8_bf16_sm120(const uint8_t* __restrict__ x_fp8,
                                         const uint8_t* __restrict__ x_scales,
                                         const uint8_t* __restrict__ w,
                                         const uint8_t* __restrict__ bs,
                                         float scale,
                                         void* __restrict__ out,
                                         int M, int N, int K, int npad, int band) {
    tf_qmmf_prompt_fp8::prompt_fp8_mxfp8_body<false>(x_fp8, x_scales, w, bs, scale, out, M, N, K, npad, band);
}

extern "C" __global__ __launch_bounds__(256, 2)
void tf_qmmf_prompt_fp8_mxfp8_f32_sm120(const uint8_t* __restrict__ x_fp8,
                                        const uint8_t* __restrict__ x_scales,
                                        const uint8_t* __restrict__ w,
                                        const uint8_t* __restrict__ bs,
                                        float scale,
                                        void* __restrict__ out,
                                        int M, int N, int K, int npad, int band) {
    tf_qmmf_prompt_fp8::prompt_fp8_mxfp8_body<true>(x_fp8, x_scales, w, bs, scale, out, M, N, K, npad, band);
}

extern "C" __global__ __launch_bounds__(256, 2)
void tf_qmmf_prompt_fp8_bf16_bf16_sm120(const uint8_t* __restrict__ x_fp8,
                                        const uint8_t* __restrict__ x_scales,
                                        const uint8_t* __restrict__ w,
                                        float scale,
                                        void* __restrict__ out,
                                        int M, int N, int K, int npad, int band) {
    tf_qmmf_prompt_fp8::prompt_fp8_bf16_body<false>(x_fp8, x_scales, w, scale, out, M, N, K, npad, band);
}

extern "C" __global__ __launch_bounds__(256, 2)
void tf_qmmf_prompt_fp8_bf16_f32_sm120(const uint8_t* __restrict__ x_fp8,
                                       const uint8_t* __restrict__ x_scales,
                                       const uint8_t* __restrict__ w,
                                       float scale,
                                       void* __restrict__ out,
                                       int M, int N, int K, int npad, int band) {
    tf_qmmf_prompt_fp8::prompt_fp8_bf16_body<true>(x_fp8, x_scales, w, scale, out, M, N, K, npad, band);
}
