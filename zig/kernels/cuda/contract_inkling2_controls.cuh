// Inkling 2's DSpark baselines (only in fatbin_contract_controls): main's kernels a rewrite must equal bit for bit.
#pragma once

#include <cstdint>
#include <cuda_bf16.h>

namespace tf_ctl_ink2d {
// inkling2/dspark.cu's ink2d::bf and ink2d::tobf, unchanged.
__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
}  // namespace tf_ctl_ink2d

// Gate 3: main b483e784a's tf_ink2_mini_hidden; __fmul_rn/__fadd_rn keep dspark.cu's --fmad=false in this -O3 image.
extern "C" __global__ void tf_ctl_ink2_mini_hidden_old(const uint16_t* y, long long ystride,
                                                       const uint16_t* latent, const uint16_t* w,
                                                       const uint16_t* bias, uint16_t* out, int width, int rank) {
    const int stream = blockIdx.y;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < width; c += gridDim.x * blockDim.x) {
        float v = __fadd_rn(tf_ctl_ink2d::bf(y[static_cast<size_t>(stream) * ystride + c]), tf_ctl_ink2d::bf(bias[c]));
        for (int r = 0; r < rank; ++r)
            v = __fadd_rn(v, __fmul_rn(tf_ctl_ink2d::bf(w[static_cast<size_t>(c) * rank + r]),
                                       tf_ctl_ink2d::bf(latent[static_cast<size_t>(stream) * rank + r])));
        out[static_cast<size_t>(stream) * width + c] = tf_ctl_ink2d::tobf(v);
    }
}
