// prompt16.cu's lean tile (text included inside namespace tf_prompt16): prompt_lean and its gate/up SwiGLU form.
#pragma once

template <int MODE, int BM, int BN, int WM, int WN, int STAGES>
struct LeanTile {
    using T = Tile<MODE, BM, BN, WM, WN, STAGES>;
    static constexpr int SMEM = T::SMEM + 2 * STAGES * 8;  // the stages, then their full and empty barriers
};

// prompt_lean's outputs: the bf16 or fp32 product, or bf16(silu(gate) * up) of a gate/up pair (the act kernel's bits)
enum LeanOut : int { LEAN_BF16 = 0, LEAN_F32 = 1, LEAN_SWIGLU = 2 };

// prompt_kernel's bits on a 128 x 256 tile: same fragments and mma chain over (g, kt); persistent, mbarrier ring.
template <int MODE, int BM, int BN, int WM, int WN, int STAGES, int OUT>
__global__ void __launch_bounds__(WM * WN * 32, 1) prompt_lean(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int npad, int ldx, int group,
        const unsigned char* __restrict__ w2, const uint8_t* __restrict__ bs2, float scale2,
        const int* __restrict__ P) {
#include "prompt16_lean_body.cuh"
}

// ricursive.cuh silu_clamp<SILU | LOW> on the separate launches' bf16 gate and up sums: the same operations in order.
__device__ __forceinline__ float swiglu_clamp(float gs, float us, float limit) {
    const float g0 = __bfloat162float(__float2bfloat16_rn(gs)), u0 = __bfloat162float(__float2bfloat16_rn(us));
    // a comparison is false for a NaN, so it passes both clamps as torch.clamp keeps it
    const float g = g0 > limit ? limit : g0;
    const float hi = u0 > limit ? limit : u0;
    const float u = u0 < -limit ? -limit : hi;
    const float silu = __bfloat162float(__float2bfloat16_rn(tf_common::silu_rn(g)));
    return __fmul_rn(silu, u);
}

// The pair tile with Ripple's last step, for tf_prompt_lean_gu and its short form: the body above, the same chains.
#define TF_LEAN_CLAMP
template <int MODE, int BM, int BN, int WM, int WN, int STAGES, int OUT>
__device__ __forceinline__ void lean_clamp(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int npad, int ldx, int group,
        const unsigned char* __restrict__ w2, const uint8_t* __restrict__ bs2, float scale2, float limit) {
    constexpr const int* P = nullptr; // no device count: every row of M
#include "prompt16_lean_body.cuh"
}
#undef TF_LEAN_CLAMP
