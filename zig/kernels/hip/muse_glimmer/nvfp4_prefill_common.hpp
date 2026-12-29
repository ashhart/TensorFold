#pragma once

// Exact BF16 ModelOpt NVFP4 prompt products on gfx12 WMMA: y = x . W^T * weight_scale_2.
// Unscaled e2m1 levels are staged as BF16 in conflict-free fragment-order LDS (32 KiB); each 16-K WMMA computes the
// group's unscaled fp32 dot product, then folds the group's E4M3 scale with fmaf(q, scale, acc) in ascending group
// order (matching nvfp4_tiles.hpp's scale placement and nvfp4_wmma.hpp's decode kernels bit for bit).
// Weights are read in place, in the checkpoint's layout or in the decode lane's 2304-byte records (Args::rec).

#include <hip/hip_runtime.h>

#include <cstdint>

#include "common/arch.hpp"

namespace mg_pre {

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));

// One projection of a launch: its columns are [n0, n0 + n) of the launch's.
struct Seg {
    const uint8_t* w;  // checkpoint: (n, k/2) e2m1 codes, low nibble the even k; records: decode lane's records
    const uint8_t* s;  // checkpoint: (n, k/16) e4m3 group scales; records: unused (the records hold them)
    void* y;           // (m, ldy) bf16, or fp32 when Args::y_f32
    float s2;          // weight_scale_2
    int ldy, n0, n;
};

// Up to 4 projections over the same rows (q|k|v|gate), or gate and up (the SwiGLU launch, out into seg[0].y).
struct Args {
    const uint8_t* x;  // (m, ldx) bf16
    Seg seg[4];
    int ldx, m, n, k, nseg, y_f32, rec, pad;
};
static_assert(sizeof(Seg) == 40 && sizeof(Args) == 200, "launches/mg_prefill.zig mirrors this ABI");

// 256 x 128 outputs a block of 8 waves, <=192 VGPRs and 32 KiB LDS so 2 blocks fit per gfx12 CU (16 waves/CU).
// Tall blocks take 512 rows on 16 waves: twice the products per unpacked weight, 2 words a thread.
constexpr int BN = 128, NW = 8, THREADS = 32 * NW, TALL = 16;
constexpr int KS = 64, NK = 4;

__device__ __forceinline__ float e4m3f(uint32_t b) { return __builtin_amdgcn_cvt_f32_fp8(b, 0); }

// Unscaled e2m1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} as BF16 low/high byte tables for v_perm lookups.
constexpr unsigned kE2m1LoL = 0xc0800000u, kE2m1LoH = 0xc0804000u;
constexpr unsigned kE2m1HiL = 0x3f3f3f00u, kE2m1HiH = 0x40404040u;

__device__ __forceinline__ void e2m1_four_bf16(unsigned s, unsigned& d0, unsigned& d1) {
    const unsigned i = s & 0x07070707u;
    const unsigned lo = __builtin_amdgcn_perm(kE2m1LoH, kE2m1LoL, i);
    const unsigned hi = __builtin_amdgcn_perm(kE2m1HiH, kE2m1HiL, i) ^ ((s << 4) & 0x80808080u);
    d0 = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
    d1 = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
}

// 8 unscaled BF16 weights from one word: REC holds de-interleaved [k4:k0..k7:k3], native holds [k1:k0..k7:k6].
template <bool REC>
__device__ __forceinline__ u32x4 dq8_bf16(unsigned v) {
    unsigned e0, e1, o0, o1;
    e2m1_four_bf16(v & 0x0f0f0f0fu, e0, e1);
    e2m1_four_bf16((v >> 4) & 0x0f0f0f0fu, o0, o1);
    if constexpr (REC) return u32x4{e0, e1, o0, o1};
    return u32x4{
        __builtin_amdgcn_perm(o0, e0, 0x05040100u),
        __builtin_amdgcn_perm(o0, e0, 0x07060302u),
        __builtin_amdgcn_perm(o1, e1, 0x05040100u),
        __builtin_amdgcn_perm(o1, e1, 0x07060302u),
    };
}

// Round to nearest even, NaN to 0x7fc0 (ops/common.hpp's float_to_bf16).
__device__ __forceinline__ uint16_t f2bf(float f) {
    if (f != f) return 0x7fc0;
    const uint32_t u = __float_as_uint(f);
    return static_cast<uint16_t>((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16);
}
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float(static_cast<uint32_t>(h) << 16); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// The served tile; a planted control flips one of these (contract: each must go red).
struct Exact {
    static constexpr bool ordered = true;    // the K loop's barriers order LDS
    static constexpr bool full_tail = true;  // the last K step is summed
    static constexpr bool fp32_sums = true;  // the accumulators stay fp32 between K steps
    static constexpr bool keep_nan = true;   // a NaN product is stored as NaN
    static constexpr bool round_gu = true;   // SwiGLU's gate and up products are rounded to bf16 first
};

template <class Fault>
__device__ __forceinline__ void lds_sync() {
    if constexpr (Fault::ordered) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    } else if (threadIdx.x & 128) {
        __builtin_amdgcn_s_sleep(127);  // half the waves stage late, so the control is red on every run
    }
}

// Block (x, y) in launch order takes tile (bx, by): bands of BAND row blocks share each column block's weights.
template <int BAND>
__device__ __forceinline__ void band(int& bx, int& by) {
    if constexpr (BAND == 1) {
        bx = blockIdx.x;
        by = blockIdx.y;
        return;
    }
    const int cols = gridDim.x, rows = gridDim.y;
    const int b = blockIdx.y * cols + blockIdx.x;
    const int first = b / (BAND * cols) * BAND;
    const int in_band = b % (BAND * cols);
    const int height = min(BAND, rows - first);
    by = first + in_band % height;
    bx = in_band / height;
}

// The code words a thread reads a step: both scale groups of its 32 K, or one (tall blocks).
template <bool WHOLE>
struct Codes {
    using type = u32x4;
};
template <>
struct Codes<false> {
    using type = u32x2;
};

}  // namespace mg_pre
