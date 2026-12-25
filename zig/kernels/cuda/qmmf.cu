// Device code of nvfp4/qmmf.cu (lines 14-298, comments and ATen dropped), its FP4, FP8 and FP8G modes plus BF16.

#include <algorithm>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "common/qmm_frag.cuh"
#ifdef TF_VOLTA_FP16_MMA
#include "common/volta_tc_mma.cuh"
#endif
#include "qmmf_fp4_wide_layout.h"

namespace tf_qmmf {

using namespace qmm_frag;

enum Mode : int { FP4 = 0, FP8 = 1, MXFP8 = 2, FP8G = 3, BF16 = 4 };

constexpr int GS = 64;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
using tf_common::e4m3f;
using tf_common::fp8pair;
#else
using tf_common::e4m3f;
__device__ __forceinline__ uint32_t fp8pair(uint32_t w) {
    const uint32_t x = (w & 0xFFu) | ((w & 0xFF00u) << 8);
    const uint32_t t = ((x & 0x007F007Fu) << 4) | ((x & 0x00800080u) << 8);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7B807B80u), "r"(0x80008000u));
    return r;
}
#endif

// UE8M0 has no zero encoding: byte 0 is 2^-127, byte 255 is NaN.
__device__ __forceinline__ float e8m0f(uint8_t b) {
    return __uint_as_float(b == 0 ? 0x00400000u : b == 255 ? 0x7FC00000u : uint32_t(b) << 23);
}

__device__ __forceinline__ uint32_t comp(const uint4& v, int c) { return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w; }

template <int MODE, int BM, int BN, int WM, int WN, int STAGES>
struct Tile {
    static constexpr int THREADS = WM * WN * 32;
    static constexpr int MT = BM / WM / 16;
    static constexpr int NT = BN / WN / 8;
    static constexpr int ROW = GS * 2;
    static constexpr int CHUNKS = ROW / 16;
    static constexpr int X = BM * ROW;
    static constexpr int W = MODE == FP4 ? BN * GS / 2 : MODE == BF16 ? BN * GS * 2 : BN * GS;
    static constexpr int S = MODE == FP4 || MODE == FP8G ? BN * 4 : MODE == MXFP8 ? BN * 2 : 0;
    static constexpr int STAGE = (X + W + S + 127) / 128 * 128;
    static constexpr int PARTIALS = MT * NT * 4 * THREADS * 4;
    static constexpr int BARRIERS = MODE == BF16 && BN > 64 ? 128 : 0;
    static constexpr int SMEM = (STAGES * STAGE > PARTIALS ? STAGES * STAGE : PARTIALS) + BARRIERS;
};

template <int MODE, int BM, int BN, int WM, int WN, int STAGES, bool F32, bool CLUSTER, bool FUSE = false>
__device__ __forceinline__ void qmmf_body(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group, int ldy) {
#define TF_QMMF_STRIDED
#include "qmmf_body.cuh"
#undef TF_QMMF_STRIDED
}


template <int MODE, int BM, int BN, int WM, int WN, int STAGES, bool F32, bool CLUSTER, bool FUSE = false>
__global__ void __launch_bounds__(WM * WN * 32) qmmf_kernel(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmm_frag::grid_launch();  // a dependent launch: the body waits after its prologue's weight loads
#define TF_QMMF_WFIRST
#include "qmmf_body.cuh"
#undef TF_QMMF_WFIRST
}

// Grouped NVFP4 decode changes only the block's part and tile address; its arithmetic body stays the same.
struct ManyPart {
    const unsigned char* codes;
    const uint8_t* scales;
    void* out;
    float scale;
    int n, npad, tiles;
};
struct ManyParts { ManyPart p[4]; int count; };
static_assert(sizeof(ManyPart) == 40 && sizeof(ManyParts) == 168, "grouped launch ABI");

template <int BM, bool CLUSTER>
__device__ __forceinline__ void qmmf_many_body(const __nv_bfloat16* x, ManyParts parts,
                                               int M, int K, int SK, int ldx, int group) {
    constexpr int MODE = FP4, BN = 64, WM = 1, WN = 4, STAGES = 4;
    constexpr bool F32 = false, FUSE = false;
    int local_tile = int(blockIdx.x);
    const ManyPart* selected = nullptr;
    for (int i = 0; i < parts.count && i < 4; ++i) {
        if (local_tile < parts.p[i].tiles) { selected = &parts.p[i]; break; }
        local_tile -= parts.p[i].tiles;
    }
    if (selected == nullptr) return;
    const unsigned char* w = selected->codes;
    const uint8_t* bs = selected->scales;
    void* out = selected->out;
    float* part = nullptr;
    const float scale = selected->scale;
    const int N = selected->n, npad = selected->npad;
#define TF_QMMF_GROUPED
#include "qmmf_body.cuh"
#undef TF_QMMF_GROUPED
}

#define TF_QMMF_MANY(NAME, BM, CLUSTER) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* x, ManyParts parts, int M, int K, int SK, int ldx, int group) { \
    qmmf_many_body<BM, CLUSTER>(x, parts, M, K, SK, ldx, group); \
}
TF_QMMF_MANY(tf_qmmf_many16, 16, false)
TF_QMMF_MANY(tf_qmmf_many16c, 16, true)
TF_QMMF_MANY(tf_qmmf_many32, 32, false)
TF_QMMF_MANY(tf_qmmf_many32c, 32, true)
TF_QMMF_MANY(tf_qmmf_many64, 64, false)
TF_QMMF_MANY(tf_qmmf_many64c, 64, true)
#undef TF_QMMF_MANY
#include "qmmf_fp4_wide.cuh"

// A real altered-order control: the same operands and slices, K16 groups accumulated in reverse.
extern "C" __global__ void __launch_bounds__(128) tf_qmmf_fp4_wide_order_control(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad,
        int ldx, int group) {
    constexpr int MODE = FP4, BM = 16, BN = 128, WM = 1, WN = 4, STAGES = 4;
    constexpr bool F32 = true, CLUSTER = false, FUSE = false;
    qmm_frag::grid_launch();
#define TF_QMMF_WFIRST
#define TF_QMMF_REVERSE_K16
#include "qmmf_body.cuh"
#undef TF_QMMF_REVERSE_K16
#undef TF_QMMF_WFIRST
}

// The shared down has one K slice; only the output address changes from the existing BF16-weight product.
#define TF_SHARED_DOWN(NAME, BM, BN, WN) \
extern "C" __global__ void __launch_bounds__((WN) * 32) NAME( \
        const __nv_bfloat16* x, const unsigned char* w, float scale, float* out, \
        int M, int N, int K, int npad, int ldx, int group, int ldy) { \
    qmmf_body<BF16, BM, BN, 1, WN, 4, true, false, false>( \
        x, w, nullptr, scale, out, nullptr, M, N, K, 1, npad, ldx, group, ldy); \
}
TF_SHARED_DOWN(tf_qmmf_shared16_half, 16, 32, 4)
TF_SHARED_DOWN(tf_qmmf_shared16, 16, 64, 4)
TF_SHARED_DOWN(tf_qmmf_shared32, 32, 64, 4)
TF_SHARED_DOWN(tf_qmmf_shared64, 64, 64, 4)
#undef TF_SHARED_DOWN
#define TF_SHARED_DOWN_FP4(NAME, BM, BN) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* x, const unsigned char* w, const uint8_t* bs, float scale, float* out, \
        int M, int N, int K, int npad, int ldx, int group, int ldy) { \
    qmmf_body<FP4, BM, BN, 1, 4, 4, true, false, false>( \
        x, w, bs, scale, out, nullptr, M, N, K, 1, npad, ldx, group, ldy); \
}
TF_SHARED_DOWN_FP4(tf_qmmf_shared16_fp4_half, 16, 32)
TF_SHARED_DOWN_FP4(tf_qmmf_shared16_fp4, 16, 64)
TF_SHARED_DOWN_FP4(tf_qmmf_shared32_fp4, 32, 64)
TF_SHARED_DOWN_FP4(tf_qmmf_shared64_fp4, 64, 64)
#undef TF_SHARED_DOWN_FP4

template <bool F32>
__global__ void reduce_kernel(const float* __restrict__ part, void* __restrict__ out, long long total, int SK,
                              float scale) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float acc = part[i];
    for (int s = 1; s < SK; ++s) acc = acc + part[s * total + i];
    acc = acc * scale;
    if (F32) reinterpret_cast<float*>(out)[i] = acc;
    else reinterpret_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(acc);
}

// reduce_kernel<false> sums written strided (ldy elements apart) directly into stitched columns; identical bits.
extern "C" __global__ void tf_qmmf_reduce_cols(const float* __restrict__ part, __nv_bfloat16* __restrict__ out, int M, int N,
                                               int SK, float scale, long long ldy) {
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= N) return;
    const long long total = static_cast<long long>(M) * N;
    for (int row = static_cast<int>(blockIdx.y); row < M; row += static_cast<int>(gridDim.y)) {
        const long long i = static_cast<long long>(row) * N + col;
        float acc = part[i];
        for (int s = 1; s < SK; ++s) acc = acc + part[s * total + i];
        acc = acc * scale;
        out[static_cast<long long>(row) * ldy + col] = __float2bfloat16_rn(acc);
    }
}

template __global__ void qmmf_kernel<MXFP8, 16, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 16, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 32, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 32, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 64, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 64, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 64, 64, 1, 4, 4, false, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);

// The instances the Zig launchers load by name (the Python host instantiates these through its launch switch).
template __global__ void qmmf_kernel<FP8G, 16, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 16, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 32, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 32, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 64, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 64, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 64, 64, 1, 4, 4, false, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 16, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 16, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 32, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 32, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 64, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 64, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 64, 64, 1, 4, 4, false, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 16, 64, 1, 4, 4, true, false, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 16, 64, 1, 4, 4, true, true, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 32, 64, 1, 4, 4, true, false, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 32, 64, 1, 4, 4, true, true, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 64, 64, 1, 4, 4, true, false, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 64, 64, 1, 4, 4, true, true, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 64, 64, 1, 4, 4, true, false, true>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 16, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 16, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 32, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 32, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 64, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 64, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 64, 64, 1, 4, 4, false, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 32, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 32, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 64, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 64, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 64, 64, 1, 4, 4, false, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 16, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 16, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 32, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 32, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 64, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 64, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 64, 64, 1, 4, 4, true, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 16, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 16, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 32, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 32, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 64, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 64, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 64, 64, 1, 4, 4, true, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);







template __global__ void qmmf_kernel<FP8, 16, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 16, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 32, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 32, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 64, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 64, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 64, 64, 1, 4, 4, true, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);

// Half tiles (32 columns a block) of the 16-row tile: the 64-column tile's sums, twice the blocks for a small grid.
template __global__ void qmmf_kernel<MXFP8, 16, 32, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 16, 32, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 16, 32, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 16, 32, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 32, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 32, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 32, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 32, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
// Quarter tiles (16 columns, 2 warps) for narrow BF16 decode grids: same K-loop and cluster sums.
template __global__ void qmmf_kernel<BF16, 16, 16, 1, 2, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 16, 1, 2, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 16, 1, 2, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 16, 1, 2, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
// TF_QMMF_HALF_BN: FP4, FP8 and FP8G half tiles, their n8 tiles 0-3 or 4-7 and those columns' scales.
#define HALF_N(MODE, F32, CLUSTER) \
    template __global__ void qmmf_kernel<MODE, 16, 32, 1, 4, 4, F32, CLUSTER, false>( \
        const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, \
        void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
#define HALF_N_ALL(MODE) \
    HALF_N(MODE, false, false) HALF_N(MODE, false, true) HALF_N(MODE, true, false) HALF_N(MODE, true, true)
HALF_N_ALL(FP4)
HALF_N_ALL(FP8)
HALF_N_ALL(FP8G)
#undef HALF_N_ALL
#undef HALF_N

template __global__ void qmmf_kernel<BF16, 32, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 32, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 64, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 64, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 64, 64, 1, 4, 4, true, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
// The fused form at the decode row tiles: one block a 64-column tile adds its K slices in the cluster's slice order.
#define FUSE_DECODE(MODE, BM, F32) \
    template __global__ void qmmf_kernel<MODE, BM, 64, 1, 4, 4, F32, false, true>( \
        const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, \
        void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
FUSE_DECODE(FP4, 16, false)
FUSE_DECODE(FP4, 16, true)
FUSE_DECODE(FP4, 32, false)
FUSE_DECODE(FP4, 32, true)
FUSE_DECODE(MXFP8, 16, false)
FUSE_DECODE(MXFP8, 16, true)
FUSE_DECODE(MXFP8, 32, false)
FUSE_DECODE(MXFP8, 32, true)
FUSE_DECODE(BF16, 16, false)
FUSE_DECODE(BF16, 16, true)
FUSE_DECODE(BF16, 32, false)
FUSE_DECODE(BF16, 32, true)
#undef FUSE_DECODE
// Prompt tiles retain the same m16n8k16 chains and fused slice boundaries as the 64x64 instances.
#define MODE_PROMPT(MODE, F32, FUSE) \
    template __global__ void qmmf_kernel<MODE, 128, 128, 2, 4, 3, F32, false, FUSE>( \
        const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, \
        void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
#define MODE_PROMPT_ALL(MODE) \
    MODE_PROMPT(MODE, false, false) MODE_PROMPT(MODE, false, true) \
    MODE_PROMPT(MODE, true, false) MODE_PROMPT(MODE, true, true)
MODE_PROMPT_ALL(FP4)
MODE_PROMPT_ALL(MXFP8)
MODE_PROMPT_ALL(BF16)
#undef MODE_PROMPT_ALL
#undef MODE_PROMPT

// ERNIE stages two packed slabs of FP8G weights and their fp32 scales with one barrier per stage.
template <bool Fused>
struct ErnieBulkTile : Tile<FP8G, 128, 128, 2, 4, 3> {
    static constexpr int BARRIERS = 128;
    static constexpr int READY = 3 * STAGE + (Fused ? 24 * THREADS * 4 : 0);
    static constexpr int SMEM = READY + BARRIERS;
    static_assert(W == 8192 && S == 512 && READY == (Fused ? 99840 : 75264));
};

template <bool Wide, bool Fused>
__global__ void __launch_bounds__(256) ernie_bulk(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    constexpr int MODE = FP8G, BM = 128, BN = 128, WM = 2, WN = 4, STAGES = 3;
    constexpr bool F32 = Wide, CLUSTER = false, FUSE = Fused;
    using CopyTile = ErnieBulkTile<Fused>;
    qmm_frag::grid_launch();
#define TF_QMMF_WFIRST
#define TF_QMMF_ERNIE_BULK
#include "qmmf_body.cuh"
#undef TF_QMMF_ERNIE_BULK
#undef TF_QMMF_WFIRST
}

#define ERNIE_BULK(WIDE, FUSED) \
    template __global__ void ernie_bulk<WIDE, FUSED>( \
        const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, \
        void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
ERNIE_BULK(false, false)
ERNIE_BULK(false, true)
ERNIE_BULK(true, true)
#undef ERNIE_BULK

// Unsplit K32 needs no inter-slice partial buffer or bulk-copy barrier storage.
struct PromptK32Tile {
    static constexpr int THREADS = 256, MT = 4, NT = 4;
    static constexpr int ROW = 64, CHUNKS = ROW / 16;
    static constexpr int X = 128 * ROW, W = 128 * 32 * 2, S = 0;
    static constexpr int STAGE = (X + W + 127) / 128 * 128;
    static constexpr int BARRIERS = 0, SMEM = 3 * STAGE;
};

// Unsplit K32 staging keeps the parent's packed weights, K16 MMA chain and final output rounding.
static_assert(PromptK32Tile::SMEM == 49152, "K32 128x128 shared bytes");

template <bool F32>
__global__ void __launch_bounds__(256, 2) qmmf_prompt_k32_kernel(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    constexpr int MODE = BF16, BM = 128, BN = 128, WM = 2, WN = 4, STAGES = 3, BK = 32;
    constexpr bool CLUSTER = false, FUSE = false;
#define TF_QMMF_K32
#include "qmmf_body.cuh"
#undef TF_QMMF_K32
}
#define BF16_K32(F32) \
    template __global__ void qmmf_prompt_k32_kernel<F32>( \
        const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, \
        void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
BF16_K32(false)
BF16_K32(true)
#undef BF16_K32

// A grouped launch's projection: weights, output, scale, shape, K slices, first block (qmmf_group.zig Seg).
struct GroupSeg {
    const unsigned char* w;
    const uint8_t* bs;
    void* out;
    float scale;
    int N, SK, npad, first, tiles;
};
struct GroupSegs {
    GroupSeg s[4];
    int count, pad;
};

// Same-input projections in one launch: a block is one tile and slice of one projection, summed as its own launch.
template <int MODE, int BN, bool CLUSTER, int WN = 4>
__device__ __forceinline__ void qmmf_group_body(const __nv_bfloat16* __restrict__ x, const GroupSegs& segs, int M,
                                                int K) {
    constexpr int BM = 16, WM = 1, STAGES = 4;
    constexpr bool F32 = false, FUSE = false;
    qmm_frag::grid_launch();  // a dependent launch, as qmmf_kernel
    int si = 0;
    for (int i = 1; i < segs.count; ++i) si = static_cast<int>(blockIdx.x) >= segs.s[i].first ? i : si;
    const GroupSeg& seg = segs.s[si];
    const unsigned char* __restrict__ w = seg.w;
    const uint8_t* __restrict__ bs = seg.bs;
    void* __restrict__ out = seg.out;
    float* __restrict__ part = nullptr;
    const float scale = seg.scale;
    const int N = seg.N, SK = seg.SK, ldx = K, group = 1;
    [[maybe_unused]] const int npad = seg.npad;
    const int local = static_cast<int>(blockIdx.x) - seg.first, slice = local % SK, tile = local / SK;
    if (tile >= seg.tiles) {  // a block past the projection's tiles: only its cluster's two barriers
        if constexpr (CLUSTER) {
#if __CUDA_ARCH__ >= 900
            auto cluster = cooperative_groups::this_cluster();
            cluster.sync();
            cluster.sync();
#endif
        }
        return;
    }
#define TF_QMMF_WFIRST
#define TF_QMMF_GROUP
#include "qmmf_body.cuh"
#undef TF_QMMF_GROUP
#undef TF_QMMF_WFIRST
}

#define TF_QMMF_GROUP_ENTRY(NAME, MODE, BN, CLUSTER, WN) \
extern "C" __global__ void __launch_bounds__((WN) * 32) NAME(const __nv_bfloat16* x, const GroupSegs segs, int M, int K) { \
    qmmf_group_body<MODE, BN, CLUSTER, WN>(x, segs, M, K); \
}
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_fp4, FP4, 64, false, 4)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_fp4_c, FP4, 64, true, 4)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_fp8, FP8, 64, false, 4)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_fp8_c, FP8, 64, true, 4)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16, BF16, 64, false, 4)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16_c, BF16, 64, true, 4)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16_half, BF16, 32, false, 4)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16_half_c, BF16, 32, true, 4)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16_quarter, BF16, 16, false, 2)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16_quarter_c, BF16, 16, true, 2)
#undef TF_QMMF_GROUP_ENTRY

template __global__ void reduce_kernel<true>(const float* __restrict__, void* __restrict__, long long, int, float);
template __global__ void reduce_kernel<false>(const float* __restrict__, void* __restrict__, long long, int, float);

}

#if defined(TF_NATIVE_FP_DECODE)
// tf-cuda-test native-fp: e2m1_pairs == fp4pair on all words, codes x e4m3 scales; out: misses, first, checks
extern "C" __global__ void tf_qmmf_native_fp4_check(unsigned long long* __restrict__ out) {
#if TF_FP_NATIVE
    const unsigned long long n = 1ull << 33, step = 1ull * gridDim.x * blockDim.x;
    unsigned long long bad = 0, first = ~0ull, seen = 0;
    for (unsigned long long i = 1ull * blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        const uint32_t w = static_cast<uint32_t>(i >> 1);
        const int q = static_cast<int>(i & 1);
        uint32_t b0, b1;
        tf_common::e2m1_pairs(w, q, b0, b1);
        ++seen;
        if (b0 != tf_common::fp4pair(w, 8 * q) || b1 != tf_common::fp4pair(w, 8 * q + 4)) {
            ++bad;
            first = i < first ? i : first;
        }
    }
    const unsigned long long t = 1ull * blockIdx.x * blockDim.x + threadIdx.x;
    if (t < 16 * 256) {
        const uint32_t c = static_cast<uint32_t>(t >> 8), s = static_cast<uint32_t>(t & 255);
        const uint32_t hw = tf_common::e2m1x2(c | (c << 4)), sw = tf_common::fp4pair(c | (c << 16), 0);
        const float sf = tf_common::e4m3f(s);
        const uint32_t sp = tf_common::fp8pair_unit(s | (s << 8), 0x7B807B80u);
        const float h = __uint_as_float(hw << 16) * sf, g = __uint_as_float(sw << 16) * sf;
        ++seen;
        // fp32 products compare as bits (NaN scale included); so do the bf16x2 products by the e4m3 scale pair
        if (__float_as_uint(h) != __float_as_uint(g) || tf_common::mul2(hw, sp) != tf_common::mul2(sw, sp)) {
            ++bad;
            first = ((1ull << 40) + t) < first ? (1ull << 40) + t : first;
        }
    }
    if (bad) {
        atomicAdd(&out[0], bad);
        atomicMin(&out[1], first);
    }
    atomicAdd(&out[2], seen);
#else
    if (blockIdx.x == 0 && threadIdx.x < 3) out[threadIdx.x] = ~0ull;
#endif
}
#endif

#include "qmmf_bf16_tails.cuh"
