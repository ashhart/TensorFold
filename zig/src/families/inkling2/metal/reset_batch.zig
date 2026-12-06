//! Opt-in reset batching arguments; strides are elements and never change chunking.
const std = @import("std");

pub const hidden: u32 = 2304;
pub const block_slots: u32 = 4;
pub const max_rows: usize = 1024;

pub const CopyArgs = extern struct { count: u32, width: u32, src_stride: u32, dst_stride: u32 };
pub fn copyArgs(rows: usize) CopyArgs {
    std.debug.assert(rows > 0 and rows <= max_rows);
    return .{ .count = @intCast(rows * hidden), .width = hidden, .src_stride = block_slots * hidden, .dst_stride = hidden };
}

pub const CachedARRows = struct {
    rows: u32 = 1,
    blocks_stride: u32 = 0,
    partial_stride: u32 = 0,
    inv_stride: u32 = 0,
    out_stride: u32 = 0,
    role_stride: u32 = hidden,
};
pub fn outputOffset(a: CachedARRows, query: usize, row: usize) usize {
    std.debug.assert(query < 3 and row < a.rows);
    return query * a.role_stride + row * a.out_stride;
}
pub fn cachedArRows(rows: usize) CachedARRows {
    std.debug.assert(rows > 0 and rows <= max_rows);
    return .{ .rows = @intCast(rows), .blocks_stride = block_slots * hidden, .partial_stride = hidden, .inv_stride = block_slots, .out_stride = hidden, .role_stride = @intCast(rows * hidden) };
}
