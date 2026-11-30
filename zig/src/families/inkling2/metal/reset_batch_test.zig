//! Cross-platform reset launch geometry and stride checks.
const std = @import("std");
const reset = @import("reset_batch.zig");

test "opt-in bank reset covers every strided row in one launch" {
    for ([_]usize{ 1, 3, 256 }) |rows| {
        const a = reset.copyArgs(rows);
        try std.testing.expectEqual(@as(u32, @intCast(rows * reset.hidden)), a.count);
        try std.testing.expectEqual(@as(u32, reset.hidden), a.width);
        try std.testing.expectEqual(@as(u32, reset.block_slots * reset.hidden), a.src_stride);
        try std.testing.expectEqual(@as(u32, reset.hidden), a.dst_stride);
    }
}

test "opt-in attention reset preserves row strides for all three roles" {
    for ([_]usize{ 1, 3, 256 }) |rows| {
        const a = reset.cachedArRows(rows);
        try std.testing.expectEqual(@as(u32, @intCast(rows)), a.rows);
        try std.testing.expectEqual(@as(u32, reset.block_slots * reset.hidden), a.blocks_stride);
        try std.testing.expectEqual(@as(u32, reset.hidden), a.partial_stride);
        try std.testing.expectEqual(@as(u32, reset.block_slots), a.inv_stride);
        try std.testing.expectEqual(@as(u32, reset.hidden), a.out_stride);
        try std.testing.expectEqual(@as(u32, @intCast(rows * reset.hidden)), a.role_stride);
    }
}

test "batched cached AR writes match separate role-major legacy launches" {
    const legacy: reset.CachedARRows = .{};
    for (0..3) |query| try std.testing.expectEqual(query * reset.hidden, reset.outputOffset(legacy, query, 0));

    for ([_]usize{ 1, 2, 3, 256 }) |rows| for ([_]usize{ 2, 3 }) |queries| {
        const a = reset.cachedArRows(rows);
        var batched: [3 * reset.max_rows]u32 = @splat(std.math.maxInt(u32));
        var separate: [3 * reset.max_rows]u32 = @splat(std.math.maxInt(u32));
        for (0..queries) |query| for (0..rows) |row| {
            const value: u32 = @intCast(query * rows + row + 1);
            batched[reset.outputOffset(a, query, row) / reset.hidden] = value;
            separate[query * rows + row] = value;
        };
        try std.testing.expectEqualSlices(u32, separate[0 .. queries * rows], batched[0 .. queries * rows]);
    };
}
