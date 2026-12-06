// Main 62b080bec8's one-thread insertion-sort q4_route, renamed q4_route_main: ties keep the lower expert index.
[[kernel, max_total_threads_per_threadgroup(32)]] void q4_route_main(device const bfloat *logits [[buffer(0)]], device int *picks [[buffer(1)]],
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
