//! Q4_K upload windows: whole tensors per window, page-aligned starts, inside the mapping, under maxBufferLength.
const std = @import("std");
const upload = @import("q4k_upload.zig");

const t = std.testing;
const page = 16384;

fn expectSound(spans: []const upload.Span, p: upload.Plan, size: u64, max_len: u64) !void {
    const map_len = std.mem.alignForward(u64, size, page);
    for (p.windows) |w| {
        try t.expectEqual(@as(u64, 0), w.start % page);
        try t.expectEqual(@as(u64, 0), w.len % page);
        try t.expect(w.len <= max_len and w.start + w.len <= map_len);
    }
    for (spans, p.places) |s, pl| {
        const w = p.windows[pl.window];
        try t.expectEqual(s.offset, w.start + pl.offset);
        try t.expect(pl.offset + s.bytes <= w.len);
    }
}

test "q4k upload: one window holds a file that fits, in any span order" {
    const spans = [_]upload.Span{ .{ .offset = 70_000, .bytes = 5000 }, .{ .offset = 96, .bytes = 36_864 }, .{ .offset = 36_992, .bytes = 18_432 } };
    var p = try upload.plan(t.allocator, &spans, 80_000, page, 1 << 30);
    defer p.deinit(t.allocator);
    try t.expectEqual(@as(usize, 1), p.windows.len);
    try t.expectEqual(@as(u64, 81_920), p.windows[0].len);
    try expectSound(&spans, p, 80_000, 1 << 30);
}

test "q4k upload: a tight maxBufferLength splits windows on page boundaries without cutting a tensor" {
    var spans: [40]upload.Span = undefined;
    var at: u64 = 352;
    for (&spans, 0..) |*s, i| {
        s.* = .{ .offset = at, .bytes = 9000 + 1111 * (i % 7) };
        at = std.mem.alignForward(u64, at + s.bytes, 32);
    }
    const max_len = 4 * page;
    var p = try upload.plan(t.allocator, &spans, at, page, max_len);
    defer p.deinit(t.allocator);
    try t.expect(p.windows.len > 1);
    try expectSound(&spans, p, at, max_len);
}

test "q4k upload: a tensor larger than maxBufferLength or outside the file is refused" {
    try t.expectError(error.TensorExceedsMaxBuffer, upload.plan(t.allocator, &.{.{ .offset = 0, .bytes = 2 * page + 1 }}, 4 * page, page, 2 * page));
    try t.expectError(error.TensorExceedsMaxBuffer, upload.plan(t.allocator, &.{.{ .offset = page - 32, .bytes = 2 * page }}, 4 * page, page, 2 * page));
    try t.expectError(error.TensorOutsideFile, upload.plan(t.allocator, &.{.{ .offset = 100, .bytes = 4 * page }}, 4 * page, page, 1 << 30));
    try t.expectError(error.TensorOutsideFile, upload.plan(t.allocator, &.{.{ .offset = std.math.maxInt(u64), .bytes = 2 }}, 4 * page, page, 1 << 30));
    try t.expectError(error.BadPage, upload.plan(t.allocator, &.{}, 4 * page, 3000, 1 << 30));
}

test "q4k upload: norms copy BF16 verbatim and F32 by their exact top halves" {
    const f = [_]u32{ 0x3F80_0000, 0xBF00_0000, 0x0000_0000, 0x7F80_0000 };
    var out: [8]u8 = undefined;
    upload.normBf16(std.mem.sliceAsBytes(&f), true, &out);
    try t.expectEqualSlices(u8, &.{ 0x80, 0x3F, 0x00, 0xBF, 0x00, 0x00, 0x80, 0x7F }, &out);
    const b = [_]u8{ 1, 2, 3, 4 };
    var same: [4]u8 = undefined;
    upload.normBf16(&b, false, &same);
    try t.expectEqualSlices(u8, &b, &same);
}
