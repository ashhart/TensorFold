//! Qwen CUDA prompt cut positions shared by whole and stepped prefill.
const std = @import("std");
const E = @import("cuda_engine.zig");

/// Opt into bound cuts that keep a short tail on the 64-row delta-rule chain.
pub const align_tail_switch = "TF_QWEN35_GDN_ALIGN_TAIL";

/// Off unless exactly 1, like the family's other experimental levers.
pub fn alignTail() bool {
    const v = @import("core").profile.lookup(align_tail_switch) orelse return false;
    return std.mem.eql(u8, v, "1");
}

/// Where a prompt pass from `at` cuts its chunk: grid_rows rows on, or the request's next chunk start before that.
pub fn nextCut(len: usize, chunks: []const u32, at: usize, max_rows: u32) usize {
    const bound = if (max_rows > 0) @min(E.grid_rows, max_rows) else E.grid_rows;
    // A bound cut leaving under one delta-rule block to len gives the block back (yasakani#119).
    const remaining = len -| at;
    const rows = if (alignTail() and bound >= 128 and bound % 64 == 0 and remaining > bound and remaining - bound < 64) bound - 64 else @min(bound, remaining);
    var end: usize = at + rows;
    for (chunks) |boundary| if (boundary > at) {
        end = @min(end, boundary);
        break;
    };
    return end;
}

/// Whether a cold pass over `len` rows (from 0) cuts a chunk at `pos`.
pub fn coldCut(len: usize, chunks: []const u32, pos: usize) bool {
    var at: usize = 0;
    while (at < pos and at < len) at = nextCut(len, chunks, at, 0);
    return at == pos;
}
