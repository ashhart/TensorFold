//! Chunk walks over `stepEnd`: progress, exact boundaries against the linear-scan rule, and many marks.
const std = @import("std");
const steps = @import("prefill_steps.zig");
const testing = std.testing;

/// The rule as main wrote it: every mark of every list compared on every chunk.
fn reference(base: usize, at: usize, len: usize, rows: usize, small: usize, marks: []const []const u32) usize {
    const short = base + len <= steps.short_prompt_cap;
    const step = if (short) @min(rows, small) else rows;
    var seg_end = len;
    for (marks) |list| for (list) |x| if (x > base + at and x < base + seg_end) {
        seg_end = x - base;
    };
    var end = @min(seg_end, at + step);
    if (!short) {
        const left = seg_end - at;
        const tail = left % steps.align_rows;
        if (tail > 0 and tail <= steps.small_rows and left > tail) end = @min(end, seg_end - tail);
    }
    return end;
}

/// Walks a whole prompt: each chunk moves forward, equals the reference, and ends at every mark inside the prompt.
fn walk(base: usize, len: usize, rows: usize, marks: []const []const u32) !usize {
    var at: usize = 0;
    var chunks: usize = 0;
    while (at < len) : (chunks += 1) {
        const end = steps.stepEnd(base, at, len, rows, 64, marks);
        try testing.expect(end > at and end <= len);
        try testing.expectEqual(reference(base, at, len, rows, 64, marks), end);
        for (marks) |list| for (list) |x| if (x > base + at and x < base + end) return error.MarkInsideChunk;
        at = end;
    }
    return chunks;
}

test "prefill steps: every chunk moves forward and matches the linear rule, short or long, with or without marks" {
    const a = [_]u32{ 37, 300, 301, 640, 1000 };
    const b = [_]u32{ 128, 129, 700, 1100 };
    const lists = [_][]const []const u32{ &.{}, &.{&a}, &.{&b}, &.{ &a, &b }, &.{ &b, &a }, &.{ &.{}, &a } };
    for ([_]usize{ 0, 37, 128, 200 }) |base| for ([_]usize{ 128, 512, 4096 }) |rows| for (lists) |marks| {
        var len: usize = 1;
        while (len <= 1300) : (len += 1) _ = try walk(base, len, rows, marks);
    };
}

test "prefill steps: a tail under one block or a whole number of blocks is never a zero-row chunk" {
    const none = [_][]const u32{};
    // left < align_rows: the whole remainder in one chunk
    try testing.expectEqual(@as(usize, 2571), steps.stepEnd(0, 2560, 2571, 4096, 64, &none));
    try testing.expectEqual(@as(usize, 1000), steps.stepEnd(0, 999, 1000, 128, 64, &none));
    // left % align_rows == 0: whole blocks up to the step
    try testing.expectEqual(@as(usize, 640), steps.stepEnd(0, 512, 1024, 128, 64, &none));
    try testing.expectEqual(@as(usize, 1024), steps.stepEnd(0, 512, 1024, 4096, 64, &none));
    // a mark one row past `at` still makes a one-row chunk
    const one = [_][]const u32{&.{513}};
    try testing.expectEqual(@as(usize, 513), steps.stepEnd(0, 512, 2000, 512, 64, &one));
}

test "prefill steps: hasMark finds exactly the listed positions" {
    const list = [_]u32{ 0, 5, 9, 4096, 4097, std.math.maxInt(u32) };
    for (0..4200) |pos| try testing.expectEqual(std.mem.indexOfScalar(u32, &list, @intCast(pos)) != null, steps.hasMark(&list, pos));
    try testing.expect(steps.hasMark(&list, std.math.maxInt(u32)));
    try testing.expect(!steps.hasMark(&list, @as(usize, std.math.maxInt(u32)) + 1));
    try testing.expect(!steps.hasMark(&.{}, 0));
}

test "prefill steps: a walk over a long prompt with a mark every few rows stays exact and does not rescan" {
    const len: usize = 1 << 20;
    const reuse = try testing.allocator.alloc(u32, len / 3);
    defer testing.allocator.free(reuse);
    for (reuse, 1..) |*x, k| x.* = @intCast(3 * k);
    const chunk_starts = try testing.allocator.alloc(u32, len / 5);
    defer testing.allocator.free(chunk_starts);
    for (chunk_starts, 1..) |*x, k| x.* = @intCast(5 * k);
    const marks = [_][]const u32{ chunk_starts, reuse };
    var at: usize = 0;
    var chunks: usize = 0;
    var last_mark: usize = 0;
    while (at < len) : (chunks += 1) {
        const end = steps.stepEnd(0, at, len, 4096, 64, &marks);
        try testing.expect(end > at and end - at <= 3);
        if (steps.hasMark(reuse, end)) last_mark = end;
        at = end;
    }
    // one chunk per gap between consecutive marks of either list: 3 and 5 share every 15th row
    try testing.expectEqual(len / 3 + len / 5 - len / 15 + 1, chunks);
    try testing.expectEqual(3 * (len / 3), last_mark);
}
