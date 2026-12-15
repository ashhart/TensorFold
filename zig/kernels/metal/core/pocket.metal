#include <metal_stdlib>
using namespace metal;

// Living Weights shared-expert FP32 pocket kernels; each family #defines the entry-point names it serves.
#ifdef TF_POCKET_IN
// Exact per-row FP32 SwiGLU pocket input beside the shared expert (#1567, #1569); one simdgroup per (q, r).
kernel void TF_POCKET_IN(
    const device bfloat* x [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    const device float* up [[buffer(2)]],
    const device float* row_scale [[buffer(3)]],
    device float* z [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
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
        const float act = (sg / (1.0f + exp(-sg))) * su;
        z[size_t(r) * used + q] = rs * act;
    }
}
#endif

// Exact per-row FP32 pocket output add into the shared expert's y [rows, hidden] bf16; grid (hidden, rows).
kernel void TF_POCKET_OUT(
    const device float* z [[buffer(0)]],
    const device float* down [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]
) {
    const uint rows = dims.x, hidden = dims.y, used = dims.z;
    const uint j = pos.x, r = pos.y;
    if (j >= hidden || r >= rows) return;
    float acc = 0.0f;
    const device float* zr = z + size_t(r) * used;
    for (uint q = 0; q < used; q++) {
        acc += zr[q] * down[size_t(q) * hidden + j];
    }
    const size_t at = size_t(r) * hidden + j;
    y[at] = bfloat(float(y[at]) + acc);
}

#undef TF_POCKET_IN
#undef TF_POCKET_OUT
