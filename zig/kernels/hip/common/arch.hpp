#pragma once

#include <hip/hip_runtime.h>

// Native HIP generations and primitive guards; RDNA1 and unknown runtime targets are refused.

#if !defined(TF_WAVE) || !defined(TF_MATRIX)
#error "the caps macros come from the build"
#endif

namespace tf {
namespace rocm {

enum class Gen { rdna2, rdna3, rdna4, cdna3 };

// Device code only: host dispatch reads TF_MATRIX from the build.
#if defined(__gfx942__)
inline constexpr Gen kGen = Gen::cdna3;
inline constexpr bool kWmma = false;
#elif defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
inline constexpr Gen kGen = Gen::rdna4;
inline constexpr bool kWmma = true;
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) \
    || defined(__gfx11_generic__)
inline constexpr Gen kGen = Gen::rdna3;
inline constexpr bool kWmma = true;
#elif defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) \
    || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
inline constexpr Gen kGen = Gen::rdna2;
inline constexpr bool kWmma = false;
#elif defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__)
static_assert(false, "RDNA1 (gfx101x) is not a TensorFold target");
#else
inline constexpr Gen kGen = Gen::rdna2;
inline constexpr bool kWmma = false;
#endif

}  // namespace rocm

static_assert(TF_WAVE == 32 || TF_WAVE == 64, "unsupported native HIP wave");

// A logical32 mask from the caller's native wave; native32 ballots already occupy the low bits.
__device__ __forceinline__ uint32_t subwave_ballot(bool pred) {
    const unsigned tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    return uint32_t(uint64_t(__ballot(pred)) >> (TF_WAVE == 64 ? (tid & 32) : 0));
}

// The two logical groups in a native64 wave have different owners and must stay lane-varying.
__device__ __forceinline__ int subwave_id(int tid) {
    return TF_WAVE == 64 ? (tid >> 5) : __builtin_amdgcn_readfirstlane(tid >> 5);
}

// v_dot2_f32_bf16 (gfx11 and gfx12 device code): the BF16 dot2 tiles of the RDNA3 experts.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) \
    || defined(__gfx11_generic__) || defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
#define TF_DEVICE_BF16_DOT2 1
#else
#define TF_DEVICE_BF16_DOT2 0
#endif

// gfx11 device code: v_wmma_f32_16x16x16_bf16 with its wave32 layouts (gfx12's differs).
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) \
    || defined(__gfx11_generic__)
#define TF_DEVICE_WMMA_GFX11 1
#else
#define TF_DEVICE_WMMA_GFX11 0
#endif

// gfx12 device code: v_wmma_f32_16x16x16_bf16 with gfx12's wave32 layouts (tiles/wmma12_gemm.hpp).
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
#define TF_DEVICE_WMMA_GFX12 1
#else
#define TF_DEVICE_WMMA_GFX12 0
#endif
}  // namespace tf
