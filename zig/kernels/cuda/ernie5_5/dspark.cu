// ERNIE 5.5's DSpark draft: the target's taps, a layer's mHC streams averaged for the drafter's features.

#include <cuda_bf16.h>

namespace ernie55d {

enum Fault { none, first, undivided };

// Row r's s streams (x + r xs, `hidden` wide each) summed in order in fp32, divided by s, rounded once: out + r os.
template <Fault F>
__device__ __forceinline__ void tap(const __nv_bfloat16* __restrict__ x, long long xs, __nv_bfloat16* __restrict__ out,
                                    long long os, int hidden, int s) {
    const __nv_bfloat16* row = x + blockIdx.x * xs;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float a = __bfloat162float(row[d]);
        if (F != first)
            for (int k = 1; k < s; ++k) a = __fadd_rn(a, __bfloat162float(row[(long long)k * hidden + d]));
        out[blockIdx.x * os + d] = __float2bfloat16_rn(F == none ? __fdiv_rn(a, (float)s) : a);
    }
}

}  // namespace ernie55d

extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_dsp_tap(const __nv_bfloat16* __restrict__ x, long long xs, __nv_bfloat16* __restrict__ out, long long os,
                       int hidden, int s) {
    ernie55d::tap<ernie55d::none>(x, xs, out, os, hidden, s);
}

// control: stream 0 alone, the tap a model reads without the mean
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_dsp_tap_first(const __nv_bfloat16* __restrict__ x, long long xs, __nv_bfloat16* __restrict__ out,
                                 long long os, int hidden, int s) {
    ernie55d::tap<ernie55d::first>(x, xs, out, os, hidden, s);
}

// control: the streams' sum not divided by their count
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_dsp_tap_undivided(const __nv_bfloat16* __restrict__ x, long long xs, __nv_bfloat16* __restrict__ out,
                                     long long os, int hidden, int s) {
    ernie55d::tap<ernie55d::undivided>(x, xs, out, os, hidden, s);
}
