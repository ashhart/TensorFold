// Frozen TensorFold 6b0c89b557 convolution; explicit RN operations preserve its --fmad=false in the controls image.
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
namespace tf_ctl_ink2conv {
constexpr int kConvTaps = 4;
__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float bfr(float f) { return bf(tobf(f)); }
struct Ink2OldConvArgs {
    const void* x;          // [rows, C]: fp32 (`parts` rank partials, part_stride apart, added in rank order) or bf16
    float* state;           // fp32 [3, C], oldest first
    const uint16_t* w;      // bf16 taps
    const float* dyn;       // fp32 [rows, heads * 4] or null
    const uint16_t* base;   // bf16 [rows, C] (mode 1, null: zero)
    float* resid;           // fp32 [rows, C] (modes 1 and 2)
    uint16_t* out;          // bf16 [rows, C] (modes 0 and 2)
    const int4* segs;       // per stream (blockIdx.y): row0, rows, state slot; null: one stream, all rows
    float* hist;            // fp32 [rows, C]: each row's input as the state keeps it (null: none)
    long long part_stride;
    long long state_stride;  // elements between the streams' states
    int parts, x_bf16, round_in, heads, C, rows, mode;  // mode 0: out = y; 1: resid = base + bf16(y); 2: resid + bf16(y)
};
static_assert(sizeof(Ink2OldConvArgs) == 120, "frozen convolution ABI");

// Rows in blocks of 32 (z), each from its three prior inputs recomputed (same bits); block 0 owns the state.
extern "C" __global__ void __launch_bounds__(128) tf_ctl_ink2_conv_old(const Ink2OldConvArgs a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int C = a.C, r0 = blockIdx.z * 32, hd = a.dyn ? c / (C / a.heads) : 0;
    const int4 sg = a.segs ? a.segs[blockIdx.y] : make_int4(0, a.rows, 0, 0);
    if (c >= C || r0 >= sg.y) return;
    float* state = a.state + sg.z * a.state_stride;
    const auto input = [&](int t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        float x = a.x_bf16 ? bf(static_cast<const uint16_t*>(a.x)[at]) : static_cast<const float*>(a.x)[at];
        for (int r = 1; r < a.parts; ++r) x = __fadd_rn(x, static_cast<const float*>(a.x)[at + r * a.part_stride]);
        return a.round_in ? bfr(x) : x;
    };
    const int t0 = sg.x + r0, t1 = sg.x + min(sg.y, r0 + 32), end = sg.x + sg.y;
    float h0 = r0 == 0 ? state[c] : input(t0 - 3), h1 = r0 == 0 ? state[C + c] : input(t0 - 2);
    float h2 = r0 == 0 ? state[2 * C + c] : input(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        const float x = input(t);
        float y;
        if (a.hist) a.hist[at] = x;
        if (a.dyn) {
            const float* d = a.dyn + (static_cast<size_t>(t) * a.heads + hd) * kConvTaps;
            y = __fadd_rn(__fmul_rn(__fadd_rn(bf(a.w[c]), d[0]), x), __fmul_rn(__fadd_rn(bf(a.w[C + c]), d[1]), h2));
            y = __fadd_rn(y, __fmul_rn(__fadd_rn(bf(a.w[2 * C + c]), d[2]), h1));
            y = __fadd_rn(y, __fmul_rn(__fadd_rn(bf(a.w[3 * C + c]), d[3]), h0));
            y = __fadd_rn(y, x) / 3.0f;
        } else {
            const uint16_t* w = a.w + static_cast<size_t>(c) * kConvTaps;
            y = __fadd_rn(__fmul_rn(bf(w[0]), h0), __fmul_rn(bf(w[1]), h1));
            y = __fadd_rn(y, __fmul_rn(bf(w[2]), h2));
            y = __fadd_rn(y, __fmul_rn(bf(w[3]), x));
            y = __fadd_rn(y, x) / 2.2360679774997896f;
        }
        if (a.mode == 0) a.out[at] = tobf(y);
        else if (a.mode == 1) a.resid[at] = __fadd_rn((a.base ? bf(a.base[at]) : 0.0f), bfr(y));
        else a.out[at] = tobf(__fadd_rn(a.resid[at], bfr(y)));
        h0 = h1, h1 = h2, h2 = x;
    }
    if (r0 != 0) return;
    const bool last = t1 == end;  // else the stream's last three inputs, recomputed
    state[c] = last ? h0 : input(end - 3);
    state[C + c] = last ? h1 : input(end - 2);
    state[2 * C + c] = last ? h2 : input(end - 1);
}

}  // namespace tf_ctl_ink2conv
