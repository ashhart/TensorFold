// ERNIE 5.5's DSpark draft: the target's taps, a layer's mHC streams averaged for the drafter's features.

#include <cuda_bf16.h>

// Row r's s streams (x + r xs, `hidden` wide each) summed in order in fp32, divided by s, rounded once: out + r os.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_dsp_tap(const __nv_bfloat16* __restrict__ x, long long xs, __nv_bfloat16* __restrict__ out, long long os,
                       int hidden, int s) {
    const __nv_bfloat16* row = x + blockIdx.x * xs;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float a = __bfloat162float(row[d]);
        for (int k = 1; k < s; ++k) a = __fadd_rn(a, __bfloat162float(row[(long long)k * hidden + d]));
        out[blockIdx.x * os + d] = __float2bfloat16_rn(__fdiv_rn(a, (float)s));
    }
}
