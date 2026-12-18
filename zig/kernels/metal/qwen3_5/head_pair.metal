#include <metal_stdlib>
using namespace metal;

// Both query heads take the same key and value row, with the original four reduction stripes.
kernel void qwen35_head_pair(
    device const bfloat *queries [[buffer(0)]],
    device const bfloat *keys [[buffer(1)]],
    device const bfloat *values [[buffer(2)]],
    constant float &scale [[buffer(3)]],
    constant int *shape [[buffer(4)]],
    device float *maximum [[buffer(5)]],
    device float *weight [[buffer(6)]],
    device float *partial [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint stripe [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.y;
    const uint tile = group.z / 4;
    const uint pair = group.z % 4;
    const uint offset = 8 * lane;
    const uint head = pair * 2;
    const uint end = min(128 * (tile + 1), uint(shape[0]) + row + 1);
    const uint stride = 256 * shape[5];
    const uint qi = head * stride + 256 * (shape[6] + row) + offset;
    const size_t kv = size_t(pair / 2) * shape[2] * 256 + offset;
    float2 query[8], out[8];
    for (uint i = 0; i < 8; ++i) {
        query[i] = float2(float(queries[qi + i]), float(queries[qi + stride + i]));
        out[i] = 0;
    }
    float2 top = -INFINITY, total = 0;
    for (uint start = tile * 128 + stripe; start < end; start += 16) {
        float2 scores[4];
        float2 next = top;
        for (uint j = 0; j < 4; ++j) {
            const uint pos = start + j * 4;
            if (pos >= end) break;
            const size_t at = kv + size_t(pos) * 256;
            float2 dot = 0;
            for (uint i = 0; i < 8; ++i)
                dot = fma(query[i], float2(float(keys[at + i])), dot);
            scores[j] = float2(simd_sum(dot.x), simd_sum(dot.y)) * scale;
            next = max(next, scores[j]);
        }
        const float2 rescale = exp(top - next);
        total *= rescale;
        for (uint i = 0; i < 8; ++i) out[i] *= rescale;
        for (uint j = 0; j < 4; ++j) {
            const uint pos = start + j * 4;
            if (pos >= end) break;
            const size_t at = kv + size_t(pos) * 256;
            const float2 mass = exp(scores[j] - next);
            total += mass;
            for (uint i = 0; i < 8; ++i)
                out[i] = fma(mass, float2(float(values[at + i])), out[i]);
        }
        top = next;
    }

    threadgroup float2 peaks[4], sums[4], parts[4][256];
    if (lane == 0) {
        peaks[stripe] = top;
        sums[stripe] = total;
    }
    for (uint i = 0; i < 8; ++i) parts[stripe][offset + i] = out[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (stripe != 0) return;

    float2 peak = -INFINITY, sum = 0, merged[8] = {};
    for (uint s = 0; s < 4; ++s) peak = max(peak, peaks[s]);
    for (uint s = 0; s < 4; ++s) {
        const float2 factor = select(float2(0), exp(peaks[s] - peak), sums[s] > 0);
        sum = fma(sums[s], factor, sum);
        for (uint i = 0; i < 8; ++i)
            merged[i] = fma(parts[s][offset + i], factor, merged[i]);
    }
    for (uint h = 0; h < 2; ++h) {
        const size_t slot = ((head + h) * shape[1] + row) * shape[3] + tile;
        if (lane == 0) {
            maximum[slot] = peak[h];
            weight[slot] = sum[h];
        }
        for (uint i = 0; i < 8; ++i) partial[slot * 256 + offset + i] = merged[i][h];
    }
}
