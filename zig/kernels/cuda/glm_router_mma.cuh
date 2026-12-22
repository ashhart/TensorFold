// glue's mma.m16n8k16 (bf16 in, fp32 accumulate), its register pairs and cp16: GLM's router, indexer and MLA tiles.
#pragma once

#include "glm_triton.cuh"
#include "common/qmm_frag.cuh"

namespace glm_router {

// Two consecutive bf16 as one mma register (the lower K in the low half), zero outside the rows or columns.
__device__ __forceinline__ uint32_t pair(const __nv_bfloat16* p, bool ok) {
  if (!ok) return 0u;
  return (uint32_t)__bfloat16_as_ushort(p[0]) | ((uint32_t)__bfloat16_as_ushort(p[1]) << 16);
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
  qmm_frag::mma_v(c, a, b);
}

// 16 bytes src -> dst by cp.async, zeros when !ok.
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  tf_common::cp16z(dst, src, ok);
}

}  // namespace glm_router
