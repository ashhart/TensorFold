// Planted contract controls for Ling multi-rank TP/EP glue kernels (ling_glue.cu): each breaks its target gate.
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

namespace ling_tp_ctl {

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

}  // namespace ling_tp_ctl

// Control (sums): narrows cross-rank sum to BF16 after every rank add instead of accumulating in FP32.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ling_reduce_bf16_sum(const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out, int64_t n,
                                int world) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n || world <= 0) return;
  float s = ling_tp_ctl::bf(xg[i]);
  for (int r = 1; r < world; ++r) s = ling_tp_ctl::rbf(__fadd_rn(s, ling_tp_ctl::bf(xg[static_cast<int64_t>(r) * n + i])));
  out[i] = __float2bfloat16_rn(s);
}

// Control (sums): narrows cross-rank sum to BF16 after every rank add before residual add.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ling_reduce_add_bf16_sum(const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ x, int64_t n,
                                    int world) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n || world <= 0) return;
  float s = ling_tp_ctl::bf(xg[i]);
  for (int r = 1; r < world; ++r) s = ling_tp_ctl::rbf(__fadd_rn(s, ling_tp_ctl::bf(xg[static_cast<int64_t>(r) * n + i])));
  x[i] = __float2bfloat16_rn(__fadd_rn(ling_tp_ctl::bf(x[i]), s));
}

// Control (shapes): off-by-one lower bound (ep > 0) drops local expert 0 to the skip sentinel local_e.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ling_ep_filter_drop_lo(const int* __restrict__ pick, int* __restrict__ out, int n, int e_lo, int local_e) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int ep = pick[i] - e_lo;
  out[i] = (ep > 0 && ep < local_e) ? ep : local_e;
}
