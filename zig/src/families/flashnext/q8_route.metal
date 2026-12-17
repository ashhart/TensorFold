// Qwen4 35B router: 256 routed scores plus one shared gate, keeping the original eight terms per lane and simd_sum.
#include <metal_stdlib>
using namespace metal;

kernel void route_q8(const device bfloat4 *X [[buffer(0)]],
                     const device bfloat4 *W [[buffer(1)]],
                     constant int &live [[buffer(2)]],
                     device float *scores [[buffer(3)]],
                     uint3 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D4 = 2048 / 4, NE = 257;
    uint e = group.x * 2 + simd, r = group.y * TILE;
    if (e >= NE || int(r) >= live) return;
    float acc[TILE] = {};
    for (uint c = 2 * lane; c < D4; c += 64) {
        const device bfloat4 *w = W + e * D4 + c;
        float4 a = float4(w[0]), b = float4(w[1]);
        #pragma unroll
        for (uint j = 0; j < TILE; ++j) {
            if (j != 0 && int(r + j) >= live) continue;
            const device bfloat4 *x = X + (r+j) * D4 + c;
            float4 u = float4(x[0]), v = float4(x[1]);
            float s = acc[j];
            #pragma unroll
            for (uint k = 0; k < 4; ++k) s = fma(u[k], a[k], s);
            #pragma unroll
            for (uint k = 0; k < 4; ++k) s = fma(v[k], b[k], s);
            acc[j] = s;
        }
    }
    #pragma unroll
    for (uint j = 0; j < TILE; ++j) {
        float total = simd_sum(acc[j]);
        if (lane == 0 && int(r + j) < live) scores[(r+j)*NE+e] = total;
    }
}

// Audit only: compare the MoE's router output with the recorded router on the same activation and weights.
kernel void route_compare(const device uint *ref [[buffer(0)]],
                          const device uint *out [[buffer(1)]],
                          constant int &live [[buffer(2)]],
                          device atomic_uint *stats [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (int(i) >= live * 257) return;
    if (i == 0) atomic_fetch_add_explicit(&stats[0], uint(live)*257, memory_order_relaxed);
    if (ref[i] != out[i]) atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
}
