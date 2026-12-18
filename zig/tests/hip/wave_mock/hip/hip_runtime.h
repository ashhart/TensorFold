// Host-only instrumented intrinsic inputs; the production helper header is compiled unchanged.
#pragma once
#include <stdint.h>
#define __device__
#define __forceinline__ __attribute__((always_inline)) inline
struct tf_dim { unsigned x = 0, y = 0, z = 0; };
static tf_dim threadIdx, blockDim;
static uint64_t tf_native_mask;
static inline uint64_t __ballot(bool) { return tf_native_mask; }
#define __builtin_amdgcn_readfirstlane(x) (TF_WAVE == 64 ? ((x) & ~1) : (x))
