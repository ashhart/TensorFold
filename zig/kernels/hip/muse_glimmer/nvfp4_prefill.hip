// Exact BF16 ModelOpt NVFP4 prompt products (muse_glimmer/nvfp4_prefill.hpp); gfx12 only, other chips trap.

#include "muse_glimmer/nvfp4_prefill.hpp"

using namespace mg_pre;

#if TF_DEVICE_WMMA_GFX12
#define TF_MG_PRE_WAVES __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
#define TF_MG_PRE_WAVES
#endif

extern "C" __global__ __launch_bounds__(THREADS) TF_MG_PRE_WAVES void tf_mg_pre_gemm_bf16(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<false>(a);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(THREADS) TF_MG_PRE_WAVES void tf_mg_pre_swiglu_bf16(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<true>(a);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(32 * TALL) TF_MG_PRE_WAVES void tf_mg_pre_gemm_bf16_tall(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<false, Exact, TALL>(a);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(32 * TALL) TF_MG_PRE_WAVES void tf_mg_pre_swiglu_bf16_tall(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<true, Exact, TALL>(a);
#else
    __builtin_trap();
#endif
}
