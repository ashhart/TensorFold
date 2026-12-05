// Exceptional rows use the block selector's comparisons, reset rule and lowest padded candidate.
#pragma once

namespace tf_route {

__device__ __forceinline__ bool topk_nonfinite(float v) {
    return (__float_as_uint(v) & 0x7f800000u) == 0x7f800000u;
}

// NE <= 512 leaves candidate NE in the block selector's 1024-entry padded row.
__device__ __forceinline__ void topk_exceptional(const float* row, int NE, int TOPK, int lane,
                                               float& top, float& mv, int& pick) {
    int selected[32];
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = NE;
        for (int i = 0; i < NE; ++i) {
            float v = row[i];
            for (int j = 0; j < k; ++j)
                if (selected[j] == i) {
                    v = -INFINITY;
                    break;
                }
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        selected[k] = bi;
        if (k == 0) top = bv;
        if (lane == k) {
            mv = bv;
            pick = bi;
        }
    }
}

}  // namespace tf_route
