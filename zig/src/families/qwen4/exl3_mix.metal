// The indexed EXL3 down projection produces FP32 values. Round the accumulated branch at its BF16 output.
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_mix_exl3(
    device const float *experts [[buffer(0)]], device const bfloat *weights [[buffer(1)]],
    device const bfloat *shared [[buffer(2)]], device const bfloat *gate [[buffer(3)]],
    device bfloat *out [[buffer(4)]], constant Mix &dims [[buffer(5)]],
    uint3 p [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    const ulong width = dims.width, cells = ulong(dims.rows) * width;
    if (grid.x != width || grid.y != dims.rows || grid.z != 1 || p.x >= width || p.y >= dims.rows ||
        cells != dims.out || cells != dims.shared || dims.rows != dims.gate ||
        ulong(dims.rows) * q4_top != dims.weights || cells * q4_top != dims.experts) return;
    const ulong i = ulong(p.y) * width + p.x;
    float sum = float(shared[i]) / (1.0f + precise::exp(-float(gate[p.y])));
    for (uint j = 0; j < q4_top; ++j) {
        const ulong slot = ulong(p.y) * q4_top + j;
        sum = fma(experts[slot * width + p.x], float(weights[slot]), sum);
    }
    out[i] = bfloat(sum);
}
