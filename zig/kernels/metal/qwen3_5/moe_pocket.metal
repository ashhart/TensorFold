#include <metal_stdlib>
using namespace metal;

// Exact per-row FP32 gated SwiGLU pocket input for Qwen3.6-35B-A3B (qwen3_5_moe, #1802).
kernel void tf_q35_moe_pocket_in(
    const device bfloat* x [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    const device float* up [[buffer(2)]],
    const device float* shared_gate_logit [[buffer(3)]],
    const device float* row_scale [[buffer(4)]],
    device float* z [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    uint2 pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint rows = dims.x, hidden = dims.y, used = dims.z;
    const uint q = pos.x / 32, r = pos.y;
    if (q >= used || r >= rows) return;
    const float rs = row_scale[r];
    if (rs == 0.0f) {
        if (lane == 0) z[size_t(r) * used + q] = 0.0f;
        return;
    }
    const device bfloat* xr = x + size_t(r) * hidden;
    const device float* gr = gate + size_t(q) * hidden;
    const device float* ur = up + size_t(q) * hidden;
    float sg = 0.0f;
    float su = 0.0f;
    for (uint i = lane; i < hidden; i += 32) {
        const float xv = float(xr[i]);
        sg += xv * gr[i];
        su += xv * ur[i];
    }
    sg = simd_sum(sg);
    su = simd_sum(su);
    if (lane == 0) {
        const float g_shared = 1.0f / (1.0f + exp(-shared_gate_logit[r]));
        const float act = (sg / (1.0f + exp(-sg))) * su;
        z[size_t(r) * used + q] = rs * g_shared * act;
    }
}
