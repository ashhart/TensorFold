// Flash Next's taps for an external drafter (fn_tap_rows), included by flashnext_hc.cu.
// Adapted from drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark (Apache-2.0).
#pragma once

// A drafter's tap of a layer's output: row r's S streams reduced to D columns (mode 0 their mean, 1 their sum, 2 + s
// stream s alone) into slot `at` of the ring row its position POS0[0] + r takes (R rows of `width`). Grid (rows).
extern "C" __global__ void __launch_bounds__(256) fn_tap_rows(const __nv_bfloat16* __restrict__ H, const int* __restrict__ POS0,
                                                              __nv_bfloat16* __restrict__ RING, int R, int width, int at, int D, int S, int mode) {
    const int r = blockIdx.x;
    const long long p = (long long)POS0[0] + r;
    const __nv_bfloat16* src = H + (size_t)r * S * D;
    __nv_bfloat16* dst = RING + (size_t)(p % R) * width + at;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float v = 0.0f;
        if (mode >= 2) {
            v = __bfloat162float(src[(size_t)(mode - 2) * D + c]);
        } else {
            for (int s = 0; s < S; ++s) v = __fadd_rn(v, __bfloat162float(src[(size_t)s * D + c]));
            if (mode == 0) v = __fmul_rn(v, 1.0f / (float)S);
        }
        dst[c] = __float2bfloat16_rn(v);
    }
}
