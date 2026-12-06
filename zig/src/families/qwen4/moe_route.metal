#include <metal_stdlib>
using namespace metal;
#ifndef Q4_MOE_FAULT
#define Q4_MOE_FAULT 0
#endif
#if Q4_MOE_FAULT == 2
#define Q4_REPEAT_ARG constant uint &repeat [[buffer(17)]],
#else
#define Q4_REPEAT_ARG
#endif
constant int q4_top = Q4_MOE_TOP;
struct Route { uint width, top, rows, logits, picks, weights; };
struct Mix { uint width, rows, experts, weights, shared, gate, out; };

// Ties retain the lower expert index; softmax normalizes the selected logits.
[[kernel, max_total_threads_per_threadgroup(32)]] void q4_route(device const bfloat *logits [[buffer(0)]], device int *picks [[buffer(1)]],
                     device bfloat *weights [[buffer(2)]], constant Route &g [[buffer(3)]], Q4_REPEAT_ARG uint3 position [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    const uint row = position.x;
    const ulong slots = ulong(g.rows) * q4_top;
    if (grid.x != g.rows || grid.y != 1 || grid.z != 1 || row >= g.rows || g.top != q4_top || g.width < g.top || g.width > 0x7fffffffu ||
        ulong(g.width) * g.rows != g.logits || slots != g.picks || slots != g.weights) return;
    int ids[q4_top];
    float values[q4_top];
    for (uint j = 0; j < q4_top; ++j) {
        values[j] = -INFINITY;
        ids[j] = -1;
    }
    for (uint i = 0; i < g.width; ++i) {
        float v = float(logits[ulong(row) * g.width + i]);
        for (uint j = 0; j < q4_top; ++j)
            if (ids[j] < 0 || v > values[j] || (isnan(v) && !isnan(values[j]))) {
                for (uint k = q4_top - 1; k > j; --k) {
                    values[k] = values[k - 1];
                    ids[k] = ids[k - 1];
                }
                values[j] = v;
                ids[j] = int(i);
                break;
            }
    }
    float hi = values[0], sum = 0;
    for (uint j = 0; j < q4_top; ++j) {
        values[j] = precise::exp(values[j] - hi);
        sum += values[j];
        if (Q4_MOE_FAULT == 4) sum = float(bfloat(sum));
    }
    for (uint j = 0; j < q4_top; ++j) {
        if (Q4_MOE_FAULT == 3 && j == q4_top - 1) continue;
        picks[ulong(row) * q4_top + j] = ids[j];
#if Q4_MOE_FAULT == 2
        picks[ulong(row) * q4_top + j] += repeat;
#endif
        weights[ulong(row) * q4_top + j] = bfloat(Q4_MOE_FAULT == 1 && !isfinite(sum) ? 0.0f : values[j] / sum);
    }
}
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_mix(device const bfloat *experts [[buffer(0)]], device const bfloat *weights [[buffer(1)]],
                   device const bfloat *shared [[buffer(2)]], device const bfloat *gate [[buffer(3)]],
                   device bfloat *out [[buffer(4)]], constant Mix &dims [[buffer(5)]],
                   Q4_REPEAT_ARG uint3 p [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    const uint d = dims.width;
    const ulong cells = ulong(dims.rows) * d;
    if (grid.x != d || grid.y != dims.rows || grid.z != 1 || p.x >= d || p.y >= dims.rows ||
        cells != dims.out || cells != dims.shared ||
        dims.rows != dims.gate || ulong(dims.rows) * q4_top != dims.weights || cells * q4_top != dims.experts) return;
    if (Q4_MOE_FAULT == 3 && p.x == d - 1) return;
    // Each weighted product is rounded to BF16 before the FP32 sum.
    float sum = 0;
    for (uint j = 0; j < q4_top; ++j) {
        ulong slot = ulong(p.y) * q4_top + j;
        sum += float(bfloat(float(experts[slot * d + p.x]) * float(weights[slot])));
        if (Q4_MOE_FAULT == 4) sum = float(bfloat(sum));
    }
    ulong i = ulong(p.y) * d + p.x;
    const bfloat g = bfloat(1.0f / (1.0f + precise::exp(-float(gate[p.y]))));
    const bfloat gated = bfloat(float(shared[i]) * float(g));
    float value = float(bfloat(sum)) + float(gated);
    if (Q4_MOE_FAULT == 1 && !isfinite(value)) value = 0;
#if Q4_MOE_FAULT == 2
    value += repeat;
#endif
    out[i] = bfloat(value);
}
