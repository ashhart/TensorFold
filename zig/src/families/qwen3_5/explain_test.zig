//! Captured TF_EXPLAIN checks for native Metal selectors; no Metal SDK or device.
const std = @import("std");
const t = std.testing;
const core = @import("../../core/explain.zig");
const x = @import("explain.zig");

test "TF_EXPLAIN Qwen Metal projection names every registered n/k pair identically off and on" {
    core.resetForTest();
    defer core.resetForTest();
    const shapes = [_][2]usize{
        .{ 6144, 2048 }, .{ 2048, 2048 }, .{ 16, 2048 },     .{ 4096, 2048 },
        .{ 512, 2048 },  .{ 2048, 6144 }, .{ 248320, 2048 },
    };
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var off_buf: [1]u8 = undefined;
    for (shapes) |shape| {
        var off = std.Io.Writer.fixed(&off_buf);
        const without = x.projection(shape[0], shape[1], 17, false, &off);
        const with = x.projection(shape[0], shape[1], 17, true, &w);
        try t.expectEqualStrings(without.?, with.?);
        try t.expectEqual(@as(usize, 0), off.buffered().len);
    }
    try t.expect(x.projection(7, 9, 1, false, null) == null);
    const text = w.buffered();
    try t.expectEqual(shapes.len, std.mem.count(u8, text, "TF_EXPLAIN qwen_metal_projection"));
    try t.expect(std.mem.indexOf(u8, text, "chosen=qmm_248320_2048") != null);
    try t.expectEqual(shapes.len, std.mem.count(u8, text, "other fixed QMM kernels: their n/k differs"));
}

test "TF_EXPLAIN Qwen Metal cache, recurrence and head decisions are unchanged" {
    core.resetForTest();
    defer core.resetForTest();
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var off_buf: [1]u8 = undefined;
    var off = std.Io.Writer.fixed(&off_buf);
    try t.expectEqual(false, x.attention(false, 1, 4096, false, &off));
    try t.expectEqual(false, x.attention(false, 1, 4096, true, &w));
    try t.expectEqual(true, x.attention(true, 16, 131072, true, &w));
    try t.expectEqual(false, x.recurrence(false, 1, false, &off));
    try t.expectEqual(false, x.recurrence(false, 1, true, &w));
    try t.expectEqual(true, x.recurrence(true, 32, true, &w));
    try t.expectEqual(false, x.head(false, 1, false, &off));
    try t.expectEqual(false, x.head(false, 1, true, &w));
    try t.expectEqual(true, x.head(true, 32, true, &w));
    try t.expectEqual(@as(usize, 0), off.buffered().len);
    const text = w.buffered();
    const paged_attention = "chosen=qwen35_keys_paged + qwen35_attn_partial_paged + attn_merge";
    try t.expect(std.mem.indexOf(u8, text, paged_attention) != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=gdn_pre + gdn_chain(record=1) + gdn_post") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=qmm_248320_2048 (all rows)") != null);
    try t.expect(std.mem.indexOf(u8, text, "contiguous kernels: this cache has a paged layout") != null);
    try t.expect(std.mem.indexOf(u8, text, "snapshot recording is required for draft acceptance/replay") != null);
    try t.expect(std.mem.indexOf(u8, text, "last-only: verification requested every row's logits") != null);
}

test "TF_EXPLAIN Qwen Metal wide-lane and storage admission retain decisions" {
    core.resetForTest();
    defer core.resetForTest();
    var buf: [4096]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var off_buf: [1]u8 = undefined;
    var off = std.Io.Writer.fixed(&off_buf);
    try t.expectEqual(@as(u32, 1), x.width(1, false, &off));
    try t.expectEqual(@as(u32, 1), x.width(1, true, &w));
    try t.expectEqual(@as(u32, 16), x.width(16, true, &w));
    try t.expectEqual(false, x.storage(false, false, &off));
    try t.expectEqual(false, x.storage(false, true, &w));
    try t.expectEqual(true, x.storage(true, true, &w));
    try t.expectEqual(@as(usize, 0), off.buffered().len);
    const text = w.buffered();
    try t.expect(std.mem.indexOf(u8, text, "wide lanes: real-weight exactness qualification failed") != null);
    try t.expect(std.mem.indexOf(u8, text, "wide multi-row output and committed state matched exactly") != null);
    try t.expect(std.mem.indexOf(u8, text, "a full pool returns LaneMemory") != null);
}
