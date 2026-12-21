//! The dense DFlash2 head's attention: a stream's block over its own kept rows, in as many launches as its heads need.
const std = @import("std");
const cuda = @import("cuda");
const df = @import("dflash");
const ops = @import("dflash2_ops.zig");

/// Query heads a key head one attention launch takes, and the launches a wider group splits into.
pub const Split = struct {
    parts: usize,
    per: usize,

    pub fn of(heads: usize, kv_heads: usize) !Split {
        if (kv_heads == 0 or heads == 0 or heads % kv_heads != 0) return error.DraftOperatorShape;
        const group = heads / kv_heads;
        const parts = (group + 7) / 8; // BlockAttention gives a query head a warp of its 256 threads
        if (group % parts != 0) return error.DraftOperatorShape;
        return .{ .parts = parts, .per = group / parts };
    }
};

/// One stream's block rows over its kept rows (its window, or all of them for a full layer), then the block.
pub fn attend(o: *ops.Ops, context: df.operators.Context, layer: u32, rows: usize, q: u64, k: u64, v: u64, y: u64) !void {
    const c = o.c;
    const x = try o.cacheOf(context.cache);
    const window: u64 = c.layerWindow(layer);
    const first = @max(context.begin, context.end -| (window - 1));
    if (x.end != context.end or first < x.begin) return error.BadDraftContext;
    const kept: usize = @intCast(context.end - first);
    const qh = try o.take(rows * c.heads, c.head_dim);
    const kh = try o.take(rows * c.kv_heads, c.head_dim);
    const vh = try o.take(rows * c.kv_heads, c.head_dim);
    try o.heads(q, rows, c.heads, rows, 0, qh.ptr);
    try o.heads(k, rows, c.kv_heads, rows, 0, kh.ptr);
    try o.heads(v, rows, c.kv_heads, rows, 0, vh.ptr);
    const half = o.cap * @as(usize, c.kvWidth()) * 2;
    if (kept > 0) {
        try o.heads(x.keys[layer].ptr, kept, c.kv_heads, o.cap, first, o.gather.ptr);
        try o.heads(x.values[layer].ptr, kept, c.kv_heads, o.cap, first, o.gather.ptr + half);
    }
    const table = [2]u64{ o.gather.ptr, o.gather.ptr + half };
    try o.put(ops.at_table, std.mem.sliceAsBytes(&table));
    try o.put(ops.at_lens, std.mem.sliceAsBytes(&[1]i32{@intCast(kept)}));
    // a full layer sees every kept row: its window reaches past the oldest from the block's last row
    const reach: usize = if (c.full[layer]) kept + rows else @intCast(window - 1);
    const split = try Split.of(c.heads, c.kv_heads);
    const shape: cuda.block_attention.Shape = .{ .h = split.per * c.kv_heads, .hk = c.kv_heads, .rows = rows, .block = rows, .window = reach, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))), .causal = c.causal };
    if (split.parts == 1) return o.attention.?.run(o.t.s, qh.ptr, kh.ptr, vh.ptr, o.small.ptr + ops.at_table, o.small.ptr + ops.at_lens, y, shape);
    const plane = split.per * rows * c.head_dim * 2; // a key head's queries in one launch, head-major
    const cell = split.per * c.head_dim * 2; // and their outputs in one row
    for (0..split.parts) |part| {
        const qp = try o.take(rows * shape.h, c.head_dim);
        const yp = try o.take(rows, shape.h * c.head_dim);
        try planes(o, qh.ptr + part * plane, split.parts * plane, qp.ptr, plane, plane, c.kv_heads);
        try o.attention.?.run(o.t.s, qp.ptr, kh.ptr, vh.ptr, o.small.ptr + ops.at_table, o.small.ptr + ops.at_lens, yp.ptr, shape);
        try planes(o, yp.ptr, cell, y + part * cell, split.parts * cell, cell, rows * c.kv_heads);
    }
}

fn planes(o: *ops.Ops, from: u64, from_pitch: usize, to: u64, to_pitch: usize, width: usize, height: usize) !void {
    const m: cuda.abi.Memcpy2D = .{ .src = from, .src_pitch = from_pitch, .dst = to, .dst_pitch = to_pitch, .width = width, .height = height };
    try o.t.d.check(o.t.d.api.cuMemcpy2DAsync_v2(&m, o.t.s.handle), "cuMemcpy2DAsync");
}

test "a query group past one attention launch splits evenly: 32 heads over 2 key heads run as two launches of 8" {
    const eq = std.testing.expectEqual;
    try eq(Split{ .parts = 1, .per = 4 }, try Split.of(32, 8)); // the published dense drafters: one launch
    try eq(Split{ .parts = 1, .per = 8 }, try Split.of(16, 2));
    try eq(Split{ .parts = 2, .per = 8 }, try Split.of(32, 2));
    try eq(Split{ .parts = 2, .per = 6 }, try Split.of(12, 1));
    try eq(Split{ .parts = 3, .per = 8 }, try Split.of(24, 1));
    try std.testing.expectError(error.DraftOperatorShape, Split.of(9, 1));
    try std.testing.expectError(error.DraftOperatorShape, Split.of(30, 4));
}
