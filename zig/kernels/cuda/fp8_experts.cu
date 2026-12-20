// Device code of fp8/experts.cu (lines 12-326, host launchers, comments and ATen dropped) and its instances.

#include <cuda_bf16.h>
#include <stdint.h>

#include "fp8_experts_parts.cuh"

namespace tf_fp8_experts {

namespace p = tf_fp8_parts;

// Decode: software E4M3 pairs. Prompt: native pairs under -Dnative-fp-decode, L2 hints and PDL.
#if TF_FP_NATIVE
using PromptDec = p::NativeE4m3;
#else
using PromptDec = p::SoftE4m3;
#endif

template <int M, int EPI, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
    fp8_expert_kernel(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                      const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                      const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                      float limit, int skip) {
  p::decode_body<p::SoftE4m3, p::Bf16Rows, M, EPI, WARPS>(threadIdx.x, nullptr, X, x_stride, slots, W, scale, KG, NB,
                                                          items, counts, members, out, N, limit, skip);
}

template <int M, int EPI, int RT, int CW>
__global__ void __launch_bounds__(p::PWARPS * 32, p::PMIN)
    fp8_expert_prompt_kernel(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                             const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                             const int* __restrict__ items, const int* __restrict__ counts,
                             const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip) {
  __shared__ p::PromptW<M, CW> sw;
  __shared__ p::PromptX sx;
  p::prompt_body<PromptDec, p::L2Pdl, p::Bf16Rows, M, EPI, RT, CW>(
      threadIdx.x, sw, sx, nullptr, X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit, skip);
}

// The instances fp8_experts_cuda and fp8_experts_prompt_cuda launch: SwiGLU gate-up, fp32 and bf16 down.
template __global__ void fp8_expert_kernel<2, 2, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_kernel<1, 0, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_kernel<1, 3, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_prompt_kernel<2, 2, 2, 2>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_prompt_kernel<1, 0, 4, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_prompt_kernel<1, 3, 4, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
}
