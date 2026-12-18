// Raw draft tap rows: layer planes to position-major rows, without arithmetic on their BF16 words.
struct Q4D2GatherTaps {
    uint count, tap_count, ring, hidden, start, use_rows, pad1, pad2;
    uint row_idx[16];
};
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_q4d2_gather_taps(
    device const uint4* src [[buffer(0)]],
    device uint4* dst [[buffer(1)]],
    constant Q4D2GatherTaps& a [[buffer(2)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    const uint k = gid.x;
    const uint i = gid.y;
    if (k >= a.tap_count || i >= a.count) return;
    const uint row_u4 = a.hidden >> 3;
    const uint rel = (a.use_rows != 0u) ? a.row_idx[i] : i;
    const size_t src_row = (size_t(k) * a.ring + (size_t(a.start) + rel) % a.ring) * row_u4;
    const size_t dst_row = (size_t(i) * a.tap_count + size_t(k)) * row_u4;
    for (uint d = lid; d < row_u4; d += 256u) {
        dst[dst_row + d] = src[src_row + d];
    }
}
