// Test-only image: each TFQ SwiGLU's clamped mode, then its unclamped mode behind the fminf/fmaxf clamps it replaced.
#include "tfq3_common.cuh"
#include "tfq3_pdl.cuh"
#include "tfq5_moe.cuh"
#include "tfq6_common.cuh"

// OUT[9 i]: tfq3/5/6, the three on old clamps, opt-in tfq3 modes 0 and 2, it on old clamps; `clamped` is 0 at run.
extern "C" __global__ void tf_ctl_tfq_clamps(const float* __restrict__ G, const float* __restrict__ U,
                                             float* __restrict__ OUT, float lim, uint32_t clamped, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = G[i], u = U[i];
    const float old_g = fminf(g, lim), old_u = fminf(fmaxf(u, -lim), lim);
    // tfq3_glu clamps after rounding to bf16: fast math would flush a subnormal that rounds up to a normal
    const float g3 = __bfloat162float(__float2bfloat16(g)), u3 = __bfloat162float(__float2bfloat16(u));
    float* o = OUT + 9 * i;
    o[0] = tfq3_glu(g, u, lim, clamped);
    o[1] = tfq5m_activate(g, u, clamped, lim, 0.0f);
    o[2] = tfq6_activate(g, u, clamped, lim, 0.0f);
    o[3] = tfq3_glu(fminf(g3, lim), fminf(fmaxf(u3, -lim), lim), lim, clamped + 1u);
    o[4] = tfq5m_activate(old_g, old_u, clamped + 1u, lim, 0.0f);
    o[5] = tfq6_activate(old_g, old_u, clamped + 1u, lim, 0.0f);
    o[6] = tfq3_opt_glu(g, u, lim, clamped);
    o[7] = tfq3_opt_glu(g, u, lim, clamped + 2u);
    o[8] = tfq3_opt_glu(fminf(g3, lim), fminf(fmaxf(u3, -lim), lim), lim, clamped + 1u);
}
