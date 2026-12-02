//! Cross-platform reset launch geometry and stride checks.
const std = @import("std");
const reset = @import("inkling2_glue_plan").reset_batch;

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
