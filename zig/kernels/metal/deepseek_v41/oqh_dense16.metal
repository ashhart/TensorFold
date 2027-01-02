inline void oq_load16(device const bfloat *x, device const uint *isign, threadgroup float4 *v, constant OqhArgs &a, uint rows, uint first, uint base, uint tid, uint threads, thread float4 *dc) {
    for (uint p = 0; p < 4; ++p) {
        for (uint j = tid; j < 256u; j += threads) {
            float4 acc = float4(0.0f);
            for (uint s = 0; s < 4; ++s) {
                uint row = min(first + 4 * p + s, rows - 1);
                float val = oq_signed(float(x[ulong(row) * a.k + base + j]), isign, base + j);
                acc[s] = val;
            }
            v[p * 256u + j] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = 0; p < 4; ++p) {
        dc[p] += v[p * 256u] * float(256u);
    }
    uint plane_threads = threads / 4;
    oq_transform4(v + (tid / plane_threads) * 256u, 256u, tid % plane_threads, plane_threads);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_oqh_dense16(device const bfloat *x [[buffer(0)]], device const uint *words [[buffer(1)]],
                              device const float *scale [[buffer(2)]], device const uint *isign [[buffer(3)]],
                              device const uint *osign [[buffer(4)]], device bfloat *out [[buffer(6)]],
                              constant OqhArgs &a [[buffer(7)]], constant uint &rows [[buffer(9)]],
                              uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint2 shape [[threads_per_threadgroup]]) {
    uint threads = shape.x;
    threadgroup float4 v[1024];
    uint first = 16 * group.y;
    uint lane = oq_lane(tid), row = group.x * threads + lane;
    words += ulong(row / 16) * (a.k / 16) * a.width;
    float4 sum[4] = {float4(0), float4(0), float4(0), float4(0)}, dc[4] = {float4(0), float4(0), float4(0), float4(0)};
    for (uint base = 0; base < a.k; base += 256u) {
        oq_load16(x, isign, v, a, rows, first, base, tid, threads, dc);
        oq_rows_wide<48, 4>(words, v, base, a.k, row, sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint p = 0; p < 4; ++p) {
        threadgroup float4 *block = v + p * 256;
        sum[p] -= dc[p] * 112.5f;
        sum[p] *= scale[row] * precise::rsqrt(float(256u * 128));
        block[lane] = sum[p];
        oq_transform4(block + (tid / 128u) * 128u, 128u, tid % 128u, 128u);
        float4 y = block[lane];
        for (uint s = 0; s < 4 && first + p * 4 + s < rows; ++s) {
            float value = oq_signed(y[s], osign, row);
            ulong dst = ulong(first + p * 4 + s) * a.n + row;
            if (a.fp32) ((device float *)out)[dst] = value;
            else out[dst] = bfloat(value);
        }
    }
}
