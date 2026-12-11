// Each input row runs the unconditionally selected shared expert once.
kernel void q4_tfq6_shared_tiles(
    device Tfq6MoeTile* tiles [[buffer(0)]],
    device uint* slots [[buffer(1)]],
    constant Tfq6MoeBucketParams& p [[buffer(2)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= p.rows || p.n_experts == 0u) return;
    slots[row] = row;
    if (row % TFQ6_MOE_TILE_BM == 0u)
        tiles[row / TFQ6_MOE_TILE_BM] = { p.n_experts - 1u, row, min(TFQ6_MOE_TILE_BM, p.rows - row), 0u };
}
