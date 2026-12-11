// Lab kernels for the 4-bit (mlx4) decode GEMV (src/families/qwen4/gemv4_bench.zig), appended to tg32.metal's text.

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void lab4_tg32_constw(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint col0 = group.x * 4, row = group.y;
    if (col0 >= N || row >= uint(p.rows)) return;
    const device ushort* xr = x + ulong(row) * ulong(K);
    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < G; ++g) {
        const uint k0 = g * 64 + lane, k1 = k0 + 32;
        const float a0 = tf_wo_bf(xr[k0]), a1 = tf_wo_bf(xr[k1]);
        float part[4];
        for (uint j = 0; j < 4; ++j) {
            const uint wb = (col0 + j) * 2654435761u ^ (k0 >> 1);
            const ulong gi = ulong(col0 + j) * ulong(G) + ulong(g);
            const float scale = tf_wo_bf(sc[gi]), bias = tf_wo_bf(bi[gi]);
            const float w0 = fma(float((wb >> ((k0 & 1u) * 4u)) & 15u), scale, bias), w1 = fma(float(((wb >> 3) >> ((k1 & 1u) * 4u)) & 15u), scale, bias);
            part[j] = fma(a1, w1, fma(a0, w0, 0.0f));
        }
        for (ushort off = 16; off > 0; off >>= 1)
            for (uint j = 0; j < 4; ++j) part[j] += simd_shuffle_xor(part[j], off);
        for (uint j = 0; j < 4; ++j) t[j] += part[j];
    }
    if (lane == 0) {
        device ushort* dst = out + ulong(row) * ulong(N) + ulong(col0);
        for (uint j = 0; j < 4; ++j) dst[j] = tf_wo_round(t[j]);
    }
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void lab4_tg32_constall(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint col0 = group.x * 4, row = group.y;
    if (col0 >= N || row >= uint(p.rows)) return;
    const device ushort* xr = x + ulong(row) * ulong(K);
    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < G; ++g) {
        const uint k0 = g * 64 + lane, k1 = k0 + 32;
        const float a0 = tf_wo_bf(xr[k0]), a1 = tf_wo_bf(xr[k1]);
        float part[4];
        for (uint j = 0; j < 4; ++j) {
            const uint wb = (col0 + j) * 2654435761u ^ (k0 >> 1);
            const float scale = float((wb >> 7) & 31u) * 0.001f, bias = float((wb >> 12) & 31u) * -0.001f;
            const float w0 = fma(float((wb >> ((k0 & 1u) * 4u)) & 15u), scale, bias), w1 = fma(float(((wb >> 3) >> ((k1 & 1u) * 4u)) & 15u), scale, bias);
            part[j] = fma(a1, w1, fma(a0, w0, 0.0f));
        }
        for (ushort off = 16; off > 0; off >>= 1)
            for (uint j = 0; j < 4; ++j) part[j] += simd_shuffle_xor(part[j], off);
        for (uint j = 0; j < 4; ++j) t[j] += part[j];
    }
    if (lane == 0) {
        device ushort* dst = out + ulong(row) * ulong(N) + ulong(col0);
        for (uint j = 0; j < 4; ++j) dst[j] = tf_wo_round(t[j]);
    }
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void lab4_tg32_readonly(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint col0 = group.x * 4, row = group.y;
    if (col0 >= N || row >= uint(p.rows)) return;
    const device ushort* xr = x + ulong(row) * ulong(K);
    uint acc = 0;
    for (uint g = 0; g < G; ++g) {
        const uint k0 = g * 64 + lane, k1 = k0 + 32;
        acc ^= uint(xr[k0]) ^ uint(xr[k1]);
        for (uint j = 0; j < 4; ++j) {
            const device uchar* wc = w + ulong(col0 + j) * ulong(K / 2);
            const ulong gi = ulong(col0 + j) * ulong(G) + ulong(g);
            acc += uint(wc[k0 >> 1]) + uint(wc[k1 >> 1]) + uint(sc[gi]) + uint(bi[gi]);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) out[ulong(row) * ulong(N) + ulong(col0)] = ushort(acc);
}
