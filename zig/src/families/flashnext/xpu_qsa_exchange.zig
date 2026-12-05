//! A query tile has one producer and one receive slot per peer on its ordered command list.
pub const tile_rows = 64;
pub const id_width = 2052;
pub const tile_bytes = tile_rows * (id_width + 2) * @sizeOf(u32);

pub fn tileOffset(row: usize, tp: usize) usize {
    return row / (tile_rows * tp) * tile_bytes;
}

pub fn shardBytes(rows: usize, tp: usize) usize {
    const owned = (rows + tile_rows * tp - 1) / (tile_rows * tp);
    return (owned + 1) * tile_bytes;
}

fn at(ptr: *anyopaque, bytes: usize) *anyopaque {
    return @ptrFromInt(@intFromPtr(ptr) + bytes);
}

pub fn pull(dev: anytype, shards: []const *anyopaque, rank: usize, row: usize, capacity: usize) !*anyopaque {
    const owner = row / tile_rows % shards.len;
    const src = at(shards[owner], tileOffset(row, shards.len));
    if (rank == owner) return src;
    const recv = at(shards[rank], shardBytes(capacity, shards.len) - tile_bytes);
    try dev.copy(recv, src, tile_bytes);
    return recv;
}
