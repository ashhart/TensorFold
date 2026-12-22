#include <cuda_bf16.h>
#include "common/glue_math.cuh"
using namespace tf_glue;
__device__ __forceinline__ float bsig(float x) { const float e = tf_exp(-fabsf(x)); return rbf(__fdiv_rn(x < 0 ? e : 1.0f, __fadd_rn(1.0f, e))); }
__device__ __forceinline__ float bsilu(float x) { const float e = tf_exp(-fabsf(x)); return rbf(__fdiv_rn(x < 0 ? __fmul_rn(x, e) : x, __fadd_rn(1.0f, e))); }
using tf_common::block_sum_serial;
extern "C" __global__ void __launch_bounds__(512) qwen4_ple_gate(const __nv_bfloat16* __restrict__ KEYS, const __nv_bfloat16* __restrict__ VALS,
                                                              const __nv_bfloat16* __restrict__ H, const float* __restrict__ NK,
                                                              const float* __restrict__ NQ, __nv_bfloat16* __restrict__ GATED,
                                                              float* __restrict__ PSS, float eps, int D, int S) {
    __shared__ float scratch[32];
    const int r = blockIdx.x;
    const float fd = static_cast<float>(D);
    for (int s = 0; s < S; ++s) {
        const long long row = static_cast<long long>(r) * S * D + static_cast<long long>(s) * D;
        float kss = 0.0f, qss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float kv = bf(KEYS[static_cast<long long>(r) * (S + 1) * D + s * D + d]), hv = bf(H[row + d]);
            kss = __fmaf_rn(kv, kv, kss);
            qss = __fmaf_rn(hv, hv, qss);
        }
        kss = block_sum_serial(kss, scratch);
        qss = block_sum_serial(qss, scratch);
        const float krinv = tf_common::rms_scale(kss, D, eps);
        const float qrinv = tf_common::rms_scale(qss, D, eps);
        float dot = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float kn = rbf(__fmul_rn(__fmul_rn(bf(KEYS[static_cast<long long>(r) * (S + 1) * D + s * D + d]), krinv), NK[s * D + d]));
            const float qn = rbf(__fmul_rn(__fmul_rn(bf(H[row + d]), qrinv), NQ[s * D + d]));
            dot = __fadd_rn(dot, rbf(__fmul_rn(kn, qn)));
        }
        dot = block_sum_serial(dot, scratch);
        float gate = rbf(__fdiv_rn(rbf(dot), __fsqrt_rn(fd)));
        const float mag = __fsqrt_rn(fmaxf(fabsf(gate), 1e-6f));
        gate = rbf(gate > 0.0f ? mag : (gate < 0.0f ? -mag : 0.0f));
        const float sg = bsig(gate);
        float gss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float gv = rbf(__fmul_rn(sg, bf(VALS[static_cast<long long>(r) * (S + 1) * D + d])));
            GATED[row + d] = __float2bfloat16_rn(gv);
            gss = __fmaf_rn(gv, gv, gss);
        }
        gss = block_sum_serial(gss, scratch);
        if (threadIdx.x == 0) PSS[static_cast<long long>(r) * S + s] = gss;
    }
}
extern "C" __global__ void __launch_bounds__(512) qwen4_ple_conv(const __nv_bfloat16* __restrict__ GATED, const float* __restrict__ PSS,
                                                              const float* __restrict__ NC, const __nv_bfloat16* __restrict__ TAIL,
                                                              const float* __restrict__ CW, const __nv_bfloat16* H,
                                                              __nv_bfloat16* HOUT, __nv_bfloat16* __restrict__ NROW, float eps,
                                                              int D, int S, int TAPS, int DIL) {
    const int r = blockIdx.x;
    const int w = S * D, nt = (TAPS - 1) * DIL;
    const int e = blockIdx.y * blockDim.x + threadIdx.x;
    if (e >= w) return;
    const int s = e / D;
    const float fd = static_cast<float>(D);
    float acc = 0.0f;
    for (int t = 0; t < TAPS; ++t) {
        const int at = r + t * DIL;
        float xv;
        if (at < nt) {
            xv = bf(TAIL[static_cast<long long>(at) * w + e]);
        } else {
            const int rr = at - nt;
            const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[rr * S + s], fd), eps)));
            xv = rbf(__fmul_rn(__fmul_rn(bf(GATED[static_cast<long long>(rr) * w + e]), rinv), NC[e]));
        }
        acc = __fmaf_rn(CW[static_cast<long long>(e) * TAPS + t], xv, acc);
    }
    const float act = bsilu(rbf(acc));
    const float g = bf(GATED[static_cast<long long>(r) * w + e]);
    const float ple = rbf(__fadd_rn(g, act));
    const long long at = static_cast<long long>(r) * w + e;
    HOUT[at] = __float2bfloat16_rn(__fadd_rn(bf(H[at]), ple));
    const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[r * S + s], fd), eps)));
    NROW[at] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(g, rinv), NC[e]));
}

extern "C" __global__ void __launch_bounds__(512) qwen4_ple_conv_fused(const __nv_bfloat16* __restrict__ GATED, const float* __restrict__ PSS,
                                                              const float* __restrict__ NC, const __nv_bfloat16* __restrict__ TAIL,
                                                              const float* __restrict__ CW, const __nv_bfloat16* H,
                                                              __nv_bfloat16* HOUT, __nv_bfloat16* __restrict__ NROW,
                                                              __nv_bfloat16* __restrict__ KEPT, float eps,
                                                              int D, int S, int TAPS, int DIL, int TAIL_STRIDE) {
    const int r = blockIdx.x;
    const int w = S * D, nt = (TAPS - 1) * DIL;
    const int e = blockIdx.y * blockDim.x + threadIdx.x;
    if (e >= w) return;
    const int s = e / D;
    const float fd = static_cast<float>(D);
    float acc = 0.0f;
    for (int t = 0; t < TAPS; ++t) {
        const int at = r + t * DIL;
        float xv;
        if (at < nt) {
            xv = bf(TAIL[static_cast<long long>(at) * w + e]);
        } else {
            const int rr = at - nt;
            const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[rr * S + s], fd), eps)));
            xv = rbf(__fmul_rn(__fmul_rn(bf(GATED[static_cast<long long>(rr) * w + e]), rinv), NC[e]));
        }
        acc = __fmaf_rn(CW[static_cast<long long>(e) * TAPS + t], xv, acc);
    }
    const float act = bsilu(rbf(acc));
    const float g = bf(GATED[static_cast<long long>(r) * w + e]);
    const float ple = rbf(__fadd_rn(g, act));
    const long long at = static_cast<long long>(r) * w + e;
    HOUT[at] = __float2bfloat16_rn(__fadd_rn(bf(H[at]), ple));
    const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[r * S + s], fd), eps)));
    const __nv_bfloat16 value = __float2bfloat16_rn(__fmul_rn(__fmul_rn(g, rinv), NC[e]));
    NROW[at] = value;
    // Row r supplies exactly one frame of each following tail until its value ages out.
    // Zero stride denotes the existing last-only layout. Address only the final
    // tail in that case, including short windows that still need incoming frames.
    const int last = static_cast<int>(gridDim.x) - 1;
    const int first_age = TAIL_STRIDE == 0 ? last - r : 0;
    for (int age = first_age; age < nt && r + age <= last; ++age) {
        const long long dst = static_cast<long long>(r + age) * TAIL_STRIDE + (nt - 1 - age) * w + e;
        KEPT[dst] = value;
    }
    // Only the first nt - 1 tails still contain frames from the previous window.
    if (TAIL_STRIDE != 0 || r == last) for (int frame = 0; frame < nt - 1 - r; ++frame) {
        const long long prior = static_cast<long long>(r + 1 + frame) * w + e;
        KEPT[static_cast<long long>(r) * TAIL_STRIDE + frame * w + e] = TAIL[prior];
    }
}
