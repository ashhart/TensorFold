// Adapt precomputed picks to the fused router's two buckets with one lane and at most 128 slots.
kernel void q4_s2_bucket(
    device const int* picks [[buffer(0)]],
    device Q4BucketTile* tiles [[buffer(1)]],
    device uint* slots [[buffer(2)]],
    device uint* args [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0u || rows < 2u || rows > 16u) return;
    uint n1 = 0u, nm = 0u, offset = 0u;
    for (uint e = 0u; e < 256u; ++e) {
        uint count = 0u;
        for (uint u = 0u; u < rows * 8u; ++u) {
            if (uint(picks[u]) == e) slots[offset + count++] = u;
        }
        if (count == 1u) tiles[n1++] = { e, offset, count, 0u };
        else if (count > 1u) tiles[128u + nm++] = { e, offset, count, 0u };
        offset += count;
    }
    tiles[128u + nm++] = { 256u, rows * 8u, rows, 0u };
    // RB=1 GU: 16 K blocks, four output blocks, two projections per expert.
    args[8] = 16u; args[9] = 4u; args[10] = nm * 2u;
    args[36] = 16u; args[37] = 4u; args[38] = n1 * 2u;
    // K=4 down: four K blocks, sixteen output blocks, one job per expert.
    args[24] = 4u; args[25] = 16u; args[26] = n1;
    args[28] = 4u; args[29] = 16u; args[30] = nm;
}
