// ours: fp8_experts.cu for drama3 with SGLang's per-token-group FP8 activation scales (xsc null: bf16 rows).

#include <cuda_bf16.h>
#include <stdint.h>

#include "fp8_experts_parts.cuh"

namespace tf_d3_fp8 {

namespace p = tf_fp8_parts;

// Decode experts: FP8 block-scaled weights times rows (FP8 values with group scales, or bf16), grouped plan items.
template <int M, int EPI, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
    fp8_expert_kernel(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                      const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                      const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                      float limit, int skip, const float* __restrict__ xsc) {
  p::decode_body<p::SoftE4m3, p::RowGroupScale, M, EPI, WARPS>(threadIdx.x, xsc, X, x_stride, slots, W, scale, KG,
                                                               NB, items, counts, members, out, N, limit, skip);
}

// Prompt experts: the same arithmetic over 64-pair tiles of a routed plan, software E4M3 pairs, plain cp.async.
template <int M, int EPI, int RT, int CW>
__global__ void __launch_bounds__(p::PWARPS * 32, p::PMIN)
    fp8_expert_prompt_kernel(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                             const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                             const int* __restrict__ items, const int* __restrict__ counts,
                             const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip,
                             const float* __restrict__ xsc) {
  __shared__ p::PromptW<M, CW> sw;
  __shared__ p::PromptX sx;
  p::prompt_body<p::SoftE4m3, p::PlainStage, p::RowGroupScale, M, EPI, RT, CW>(
      threadIdx.x, sw, sx, xsc, X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit, skip);
}

// The instances: SwiGLU gate-up (reference epilogue 4), fp32 down; decode and prompt forms.
#define D3_ARGS const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, \
    int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int, \
    const float* __restrict__
template __global__ void fp8_expert_kernel<2, 4, 4>(D3_ARGS);
template __global__ void fp8_expert_kernel<1, 0, 4>(D3_ARGS);
template __global__ void fp8_expert_prompt_kernel<2, 4, 2, 2>(D3_ARGS);
template __global__ void fp8_expert_prompt_kernel<1, 0, 4, 4>(D3_ARGS);
}
