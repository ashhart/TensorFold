// Device code of nvfp4/qmmf.cu (lines 14-298, comments and ATen dropped), its FP4, FP8 and FP8G modes plus BF16.

#include <algorithm>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "common/qmm_frag.cuh"
#include "common/rht4.cuh"

namespace tf_qmmf {

using namespace qmm_frag;

enum Mode : int { FP4 = 0, FP8 = 1, MXFP8 = 2, FP8G = 3, BF16 = 4 };

constexpr int GS = 64;

__device__ __forceinline__ uint32_t fp8pair(uint32_t w) {
    const uint32_t x = (w & 0xFFu) | ((w & 0xFF00u) << 8);
    const uint32_t t = ((x & 0x007F007Fu) << 4) | ((x & 0x00800080u) << 8);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7B807B80u), "r"(0x80008000u));
    return r;
}

__device__ __forceinline__ void fp8pairs(uint32_t word, uint32_t& b0, uint32_t& b1) {
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ >= 1100
    asm("{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, %2;\n\tcvt.rn.bf16x2.e4m3x2 %0, lo;\n\tcvt.rn.bf16x2.e4m3x2 %1, hi;\n\t}\n"
        : "=r"(b0), "=r"(b1) : "r"(word));
#else
    b0 = fp8pair(word & 0xFFFFu);
    b1 = fp8pair(word >> 16);
#endif
}

// UE8M0 has no zero encoding: byte 0 is 2^-127, byte 255 is NaN.
__device__ __forceinline__ float e8m0f(uint8_t b) {
    return __uint_as_float(b == 0 ? 0x00400000u : b == 255 ? 0x7FC00000u : uint32_t(b) << 23);
}

__device__ __forceinline__ uint32_t comp(const uint4& v, int c) { return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w; }

using tf_common::e4m3f;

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
    const int N = selected->n;
    [[maybe_unused]] const int npad = selected->npad;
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

// The shared down has one K slice; only the output address changes from the existing BF16-weight product.
#define TF_SHARED_DOWN(NAME, BM, BN) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* x, const unsigned char* w, float scale, float* out, \
        int M, int N, int K, int npad, int ldx, int group, int ldy) { \
    qmmf_body<BF16, BM, BN, 1, 4, 4, true, false, false>( \
        x, w, nullptr, scale, out, nullptr, M, N, K, 1, npad, ldx, group, ldy); \
}
TF_SHARED_DOWN(tf_qmmf_shared16_half, 16, 32)
TF_SHARED_DOWN(tf_qmmf_shared16, 16, 64)
TF_SHARED_DOWN(tf_qmmf_shared32, 32, 64)
TF_SHARED_DOWN(tf_qmmf_shared64, 64, 64)
#undef TF_SHARED_DOWN

// MXFP8 shared down writing FP32 directly into y's strided shared slot (eliminates fn_shared_scatter, bit-exact).
#define TF_SHARED_DOWN_MX(NAME, BM, BN) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* x, const unsigned char* w, const uint8_t* bs, float scale, float* out, \
        int M, int N, int K, int npad, int ldx, int group, int ldy) { \
    qmmf_body<MXFP8, BM, BN, 1, 4, 4, true, false, false>( \
        x, w, bs, scale, out, nullptr, M, N, K, 1, npad, ldx, group, ldy); \
}
TF_SHARED_DOWN_MX(tf_qmmf_shared_mx16_half, 16, 32)
TF_SHARED_DOWN_MX(tf_qmmf_shared_mx16, 16, 64)
TF_SHARED_DOWN_MX(tf_qmmf_shared_mx32, 32, 64)
TF_SHARED_DOWN_MX(tf_qmmf_shared_mx48, 48, 64)
TF_SHARED_DOWN_MX(tf_qmmf_shared_mx64, 64, 64)
#undef TF_SHARED_DOWN_MX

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
FUSE_DECODE(MXFP8, 16, false)
FUSE_DECODE(MXFP8, 16, true)
FUSE_DECODE(MXFP8, 32, false)
FUSE_DECODE(MXFP8, 32, true)
FUSE_DECODE(BF16, 16, false)
FUSE_DECODE(BF16, 16, true)
FUSE_DECODE(BF16, 32, false)
FUSE_DECODE(BF16, 32, true)
#undef FUSE_DECODE
// Half-column fused decode (BN=32, BM=16): doubles CTAs (32->64 on N=2048) on 20 SMs, identical slice order.
#define FUSE_HALF(MODE, F32) \
    template __global__ void qmmf_kernel<MODE, 16, 32, 1, 4, 4, F32, false, true>( \
        const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, \
        void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
FUSE_HALF(MXFP8, false) FUSE_HALF(MXFP8, true) FUSE_HALF(BF16, false) FUSE_HALF(BF16, true)
#undef FUSE_HALF
// 48-row decode tile (M in 33..48): identical m16n8k16 chains and slice order as BM=64, 25% less padded work.
#define BM48_INST(MODE, F32, CLUSTER, FUSE) \
    template __global__ void qmmf_kernel<MODE, 48, 64, 1, 4, 4, F32, CLUSTER, FUSE>( \
        const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, \
        void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
#define BM48_MODE(MODE) \
    BM48_INST(MODE, false, false, false) BM48_INST(MODE, false, true, false) BM48_INST(MODE, false, false, true) \
    BM48_INST(MODE, true, false, false) BM48_INST(MODE, true, true, false) BM48_INST(MODE, true, false, true)
BM48_MODE(MXFP8)
BM48_MODE(BF16)
#undef BM48_MODE
#undef BM48_INST
// V16.4 BM=128 weight-reuse tiles (WM=2, WN=4, 256 threads, STAGES=4): identical per-row m16n8k16 chains & slice order as BM=64,
// halving weight LPDDR5X reads (alpha: 2.0x -> 1.0x) for 65 <= M <= 128 with 100% bit-exact W4A16/W8A16/BF16 output.
#define BM128_INST(MODE, F32, CLUSTER, FUSE) \
    template __global__ void qmmf_kernel<MODE, 128, 64, 2, 4, 4, F32, CLUSTER, FUSE>( \
        const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, \
        void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
#define BM128_MODE(MODE) \
    BM128_INST(MODE, false, false, false) BM128_INST(MODE, false, true, false) BM128_INST(MODE, false, false, true) \
    BM128_INST(MODE, true, false, false) BM128_INST(MODE, true, true, false) BM128_INST(MODE, true, false, true)
BM128_MODE(FP4)
BM128_MODE(FP8)
BM128_MODE(MXFP8)
BM128_MODE(FP8G)
BM128_MODE(BF16)
#undef BM128_MODE
#undef BM128_INST

// V16.5 opt-in 2-CTA/SM BM=128, BN=32 weight-reuse tiles (`TF_THOR_V165_QMMF_2CTA=1`, WM=2, WN=4, MT=4, NT=1, STAGES=4):
// Halves per-thread accumulator/dequant registers vs 128x64 (`<= 128` regs via `__launch_bounds__(256, 2)`, 0 B spills,
// 2 CTAs/SM on sm_110a) AND doubles grid CTAs (eliminating 40% SM wave-2 tail waste on 20 SMs) while keeping 1.0x weight
// DRAM reads and 100% bit-exact W4A16/W8A16/BF16 arithmetic.
static_assert(Tile<FP4, 128, 32, 2, 4, 4>::SMEM == 70144, "128x32 FP4 SMEM");
static_assert(Tile<FP8, 128, 32, 2, 4, 4>::SMEM == 73728, "128x32 FP8 SMEM");
static_assert(Tile<MXFP8, 128, 32, 2, 4, 4>::SMEM == 74240, "128x32 MXFP8 SMEM");
static_assert(Tile<FP8G, 128, 32, 2, 4, 4>::SMEM == 74240, "128x32 FP8G SMEM");
static_assert(Tile<BF16, 128, 32, 2, 4, 4>::SMEM == 81920, "128x32 BF16 SMEM");

template <int MODE, bool F32, bool CLUSTER, bool FUSE>
__device__ __forceinline__ void qmmf_128x32_body(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    constexpr int BM = 128, BN = 32, WM = 2, WN = 4, STAGES = 4;
    qmm_frag::grid_launch();
#define TF_QMMF_WFIRST
#include "qmmf_body.cuh"
#undef TF_QMMF_WFIRST
}

#define TF_QMMF_128X32(FN_NAME, MODE, F32, CLUSTER, FUSE) \
extern "C" __global__ void __launch_bounds__(256, 2) FN_NAME( \
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs, \
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx, \
        int group) { \
    qmmf_128x32_body<MODE, F32, CLUSTER, FUSE>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group); \
}
TF_QMMF_128X32(tf_qmmf_128x32_fp4_p_bf16,   FP4,   false, false, false)
TF_QMMF_128X32(tf_qmmf_128x32_fp4_c_bf16,   FP4,   false, true,  false)
TF_QMMF_128X32(tf_qmmf_128x32_fp4_f_bf16,   FP4,   false, false, true)
TF_QMMF_128X32(tf_qmmf_128x32_fp4_p_f32,    FP4,   true,  false, false)
TF_QMMF_128X32(tf_qmmf_128x32_fp4_c_f32,    FP4,   true,  true,  false)
TF_QMMF_128X32(tf_qmmf_128x32_fp4_f_f32,    FP4,   true,  false, true)
TF_QMMF_128X32(tf_qmmf_128x32_fp8_p_bf16,   FP8,   false, false, false)
TF_QMMF_128X32(tf_qmmf_128x32_fp8_c_bf16,   FP8,   false, true,  false)
TF_QMMF_128X32(tf_qmmf_128x32_fp8_f_bf16,   FP8,   false, false, true)
TF_QMMF_128X32(tf_qmmf_128x32_fp8_p_f32,    FP8,   true,  false, false)
TF_QMMF_128X32(tf_qmmf_128x32_fp8_c_f32,    FP8,   true,  true,  false)
TF_QMMF_128X32(tf_qmmf_128x32_fp8_f_f32,    FP8,   true,  false, true)
TF_QMMF_128X32(tf_qmmf_128x32_mxfp8_p_bf16, MXFP8, false, false, false)
TF_QMMF_128X32(tf_qmmf_128x32_mxfp8_c_bf16, MXFP8, false, true,  false)
TF_QMMF_128X32(tf_qmmf_128x32_mxfp8_f_bf16, MXFP8, false, false, true)
TF_QMMF_128X32(tf_qmmf_128x32_mxfp8_p_f32,  MXFP8, true,  false, false)
TF_QMMF_128X32(tf_qmmf_128x32_mxfp8_c_f32,  MXFP8, true,  true,  false)
TF_QMMF_128X32(tf_qmmf_128x32_mxfp8_f_f32,  MXFP8, true,  false, true)
TF_QMMF_128X32(tf_qmmf_128x32_fp8g_p_bf16,  FP8G,  false, false, false)
TF_QMMF_128X32(tf_qmmf_128x32_fp8g_c_bf16,  FP8G,  false, true,  false)
TF_QMMF_128X32(tf_qmmf_128x32_fp8g_f_bf16,  FP8G,  false, false, true)
TF_QMMF_128X32(tf_qmmf_128x32_fp8g_p_f32,   FP8G,  true,  false, false)
TF_QMMF_128X32(tf_qmmf_128x32_fp8g_c_f32,   FP8G,  true,  true,  false)
TF_QMMF_128X32(tf_qmmf_128x32_fp8g_f_f32,   FP8G,  true,  false, true)
TF_QMMF_128X32(tf_qmmf_128x32_bf16_p_bf16,  BF16,  false, false, false)
TF_QMMF_128X32(tf_qmmf_128x32_bf16_c_bf16,  BF16,  false, true,  false)
TF_QMMF_128X32(tf_qmmf_128x32_bf16_f_bf16,  BF16,  false, false, true)
TF_QMMF_128X32(tf_qmmf_128x32_bf16_p_f32,   BF16,  true,  false, false)
TF_QMMF_128X32(tf_qmmf_128x32_bf16_c_f32,   BF16,  true,  true,  false)
TF_QMMF_128X32(tf_qmmf_128x32_bf16_f_f32,   BF16,  true,  false, true)
#undef TF_QMMF_128X32
// Prompt tiles retain the same m16n8k16 chains and fused slice boundaries as the 64x64 instances.
#define BF16_PROMPT(F32, FUSE) \
    template __global__ void qmmf_kernel<BF16, 128, 128, 2, 4, 3, F32, false, FUSE>( \
        const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, \
        void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
BF16_PROMPT(false, false)
BF16_PROMPT(false, true)
BF16_PROMPT(true, false)
BF16_PROMPT(true, true)
#undef BF16_PROMPT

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
template <int MODE, int BN, bool CLUSTER>
__device__ __forceinline__ void qmmf_group_body(const __nv_bfloat16* __restrict__ x, const GroupSegs& segs, int M,
                                                int K) {
    constexpr int BM = 16, WM = 1, WN = 4, STAGES = 4;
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

#define TF_QMMF_GROUP_ENTRY(NAME, MODE, BN, CLUSTER) \
extern "C" __global__ void __launch_bounds__(128) NAME(const __nv_bfloat16* x, const GroupSegs segs, int M, int K) { \
    qmmf_group_body<MODE, BN, CLUSTER>(x, segs, M, K); \
}
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_fp4, FP4, 64, false)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_fp4_c, FP4, 64, true)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_fp8, FP8, 64, false)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_fp8_c, FP8, 64, true)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16, BF16, 64, false)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16_c, BF16, 64, true)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16_half, BF16, 32, false)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16_half_c, BF16, 32, true)
#undef TF_QMMF_GROUP_ENTRY

template __global__ void reduce_kernel<true>(const float* __restrict__, void* __restrict__, long long, int, float);
template __global__ void reduce_kernel<false>(const float* __restrict__, void* __restrict__, long long, int, float);

#include "qmmf_rht4.cuh"

// V16.5 opt-in 2-CTA/SM RHT4 BM=128, BN=32 kernels (`TF_THOR_V165_QMMF_2CTA=1`, WM=2, WN=4, MT=4, NT=1, 70.1 KiB SMEM):
// Drops rht4_128f regs from 152 (1 CTA/SM) -> <= 96 (2-3 CTAs/SM, 0 B spills) and doubles grid CTAs for M in [65, 127].
#define TF_RHT4_128X32(FN_NAME, F32, CLUSTER, FUSE) \
extern "C" __global__ void __launch_bounds__(256, 2) FN_NAME( \
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs, \
        const float* __restrict__ row_scale, void* __restrict__ out, float* __restrict__ part, \
        int M, int N, int K, int SK, int npad, int ldx, int group) { \
    qmmf_rht4_body<128, 32, F32, CLUSTER, FUSE, false, 2>(x, w, bs, row_scale, out, part, M, N, K, SK, npad, ldx, group, N, int(blockIdx.x)); \
}
TF_RHT4_128X32(tf_qmmf_rht4_128x32_bf16,  false, false, false)
TF_RHT4_128X32(tf_qmmf_rht4_128x32c_bf16, false, true,  false)
TF_RHT4_128X32(tf_qmmf_rht4_128x32f_bf16, false, false, true)
TF_RHT4_128X32(tf_qmmf_rht4_128x32_f32,   true,  false, false)
TF_RHT4_128X32(tf_qmmf_rht4_128x32c_f32,  true,  true,  false)
TF_RHT4_128X32(tf_qmmf_rht4_128x32f_f32,  true,  false, true)
#undef TF_RHT4_128X32

extern "C" __global__ void __launch_bounds__(256, 2) tf_qmmf_shared_rht4_128x32(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        const float* __restrict__ row_scale, float* __restrict__ out,
        int M, int N, int K, int npad, int ldx, int group, int ldy) {
    qmmf_rht4_body<128, 32, true, false, false, true, 2>(x, w, bs, row_scale, out, nullptr, M, N, K, 1, npad, ldx, group, ldy, int(blockIdx.x));
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_qmmf_rht4_pair_128x32(
        const __nv_bfloat16* __restrict__ x,
        const unsigned char* __restrict__ w0, const uint8_t* __restrict__ bs0, const float* __restrict__ rs0, void* __restrict__ out0,
        const unsigned char* __restrict__ w1, const uint8_t* __restrict__ bs1, const float* __restrict__ rs1, void* __restrict__ out1,
        int M, int N, int K, int SK, int npad, int ldx, int group, int half_blocks) {
    (void)SK;
    const int bx = int(blockIdx.x);
    const bool second = bx >= half_blocks;
    qmmf_rht4_body<128, 32, false, false, false, false, 2>(
        x, second ? w1 : w0, second ? bs1 : bs0, second ? rs1 : rs0, second ? out1 : out0, nullptr,
        M, N, K, 1, npad, ldx, group, N, second ? (bx - half_blocks) : bx);
}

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
