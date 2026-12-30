//! Muse Glimmer 1.5's image rows in the prompt: placeholder runs checked per image, and per-chunk row copies.
const std = @import("std");

/// An image's rows: `count` prompt positions from `pos`, read from the tower's output rows from `src_row`.
pub const Span = struct { pos: u32, count: u32, src_row: u32 };

/// One copy into a chunk's hidden rows: `count` rows from tower row `src_row` to chunk row `dst_row`.
pub const Copy = struct { src_row: u32, dst_row: u32, count: u32 };

/// What `plan` reads of an image: its placeholder run's start and length (lanes.stream.Image's at and tokens).
pub const Placed = struct { at: u32, tokens: u32 };

pub const Error = error{ ImageRowsMismatch, ImageRowsOverlap, TooManyImageTokens };

/// Spans for `images` in prompt order; refuses mixed or touching runs, overlap, disorder and over `max_tokens` rows.
pub fn plan(out: []Span, images: []const Placed, prompt: []const u32, image_token: u32, max_tokens: u32) Error![]Span {
    if (out.len < images.len) return error.ImageRowsMismatch;
    var row: u32 = 0;
    var end: u64 = 0;
    for (images, 0..) |im, i| {
        const stop = @as(u64, im.at) + im.tokens;
        if (im.tokens == 0 or stop > prompt.len) return error.ImageRowsMismatch;
        if (im.at < end) return error.ImageRowsOverlap;
        for (prompt[im.at..@intCast(stop)]) |t| if (t != image_token) return error.ImageRowsMismatch;
        if (stop < prompt.len and prompt[@intCast(stop)] == image_token) return error.ImageRowsMismatch;
        if (im.at > 0 and prompt[im.at - 1] == image_token) return error.ImageRowsMismatch;
        row = std.math.add(u32, row, im.tokens) catch return error.TooManyImageTokens;
        if (row > max_tokens) return error.TooManyImageTokens;
        out[i] = .{ .pos = im.at, .count = im.tokens, .src_row = row - im.tokens };
        end = stop;
    }
    return out[0..images.len];
}

/// The copies a prefill chunk of `rows` prompt rows from `pos` takes: each span's overlap, in order.
pub fn chunkCopies(out: []Copy, spans: []const Span, pos: u32, rows: u32) []Copy {
    var n: usize = 0;
    const end = @as(u64, pos) + rows;
    for (spans) |sp| {
        const lo = @max(@as(u64, pos), sp.pos);
        const hi = @min(end, @as(u64, sp.pos) + sp.count);
        if (lo >= hi) continue;
        out[n] = .{ .src_row = sp.src_row + @as(u32, @intCast(lo - sp.pos)), .dst_row = @intCast(lo - pos), .count = @intCast(hi - lo) };
        n += 1;
    }
    return out[0..n];
}

const T = 200092;

test "plan: two images in order get consecutive tower rows" {
    const p = [_]u32{ 1, T, T, T, 2, T, T, 3 };
    var buf: [2]Span = undefined;
    const s = try plan(&buf, &.{ .{ .at = 1, .tokens = 3 }, .{ .at = 5, .tokens = 2 } }, &p, T, 4096);
    try std.testing.expectEqualSlices(Span, &.{ .{ .pos = 1, .count = 3, .src_row = 0 }, .{ .pos = 5, .count = 2, .src_row = 3 } }, s);
}

test "plan refuses short, long, overlapping, foreign and over-budget runs" {
    const p = [_]u32{ 1, T, T, T, 2, T, T, 3 };
    var buf: [2]Span = undefined;
    try std.testing.expectError(error.ImageRowsMismatch, plan(&buf, &.{.{ .at = 1, .tokens = 2 }}, &p, T, 4096));
    try std.testing.expectError(error.ImageRowsMismatch, plan(&buf, &.{.{ .at = 2, .tokens = 2 }}, &p, T, 4096));
    try std.testing.expectError(error.ImageRowsMismatch, plan(&buf, &.{.{ .at = 0, .tokens = 4 }}, &p, T, 4096));
    try std.testing.expectError(error.ImageRowsMismatch, plan(&buf, &.{.{ .at = 6, .tokens = 3 }}, &p, T, 4096));
    try std.testing.expectError(error.ImageRowsOverlap, plan(&buf, &.{ .{ .at = 5, .tokens = 2 }, .{ .at = 1, .tokens = 3 } }, &p, T, 4096));
    try std.testing.expectError(error.TooManyImageTokens, plan(&buf, &.{ .{ .at = 1, .tokens = 3 }, .{ .at = 5, .tokens = 2 } }, &p, T, 4));
}

test "chunkCopies: a span split across chunks keeps its tower rows" {
    const spans = [_]Span{ .{ .pos = 3, .count = 10, .src_row = 0 }, .{ .pos = 20, .count = 4, .src_row = 10 } };
    var buf: [2]Copy = undefined;
    try std.testing.expectEqualSlices(Copy, &.{.{ .src_row = 0, .dst_row = 3, .count = 5 }}, chunkCopies(&buf, &spans, 0, 8));
    try std.testing.expectEqualSlices(Copy, &.{ .{ .src_row = 5, .dst_row = 0, .count = 5 }, .{ .src_row = 10, .dst_row = 12, .count = 4 } }, chunkCopies(&buf, &spans, 8, 16));
    try std.testing.expectEqual(@as(usize, 0), chunkCopies(&buf, &spans, 24, 8).len);
}
