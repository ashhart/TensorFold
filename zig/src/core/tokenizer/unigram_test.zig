//! Unigram segmentation: the best path, ties, unknown fusing, byte fallback and decode back to UTF-8.
const std = @import("std");
const unigram = @import("unigram.zig");

fn build(a: std.mem.Allocator, pieces: []const []const u8, scores: []const f64, match: []const bool, opts: unigram.Options) !unigram.Unigram {
    return unigram.Unigram.create(a, pieces, scores, match, opts);
}

fn all(want: bool, buf: []bool) []const bool {
    for (buf) |*slot| slot.* = want;
    return buf;
}

fn byteSlots(pieces: []const []const u8) [256]?u32 {
    var ids: [256]?u32 = @splat(null);
    for (pieces, 0..) |piece, id| if (unigram.byteOf(piece)) |b| {
        ids[b] = @intCast(id);
    };
    return ids;
}

fn encode(u: *const unigram.Unigram, a: std.mem.Allocator, text: []const u8) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);
    try u.encode(a, text, &ids);
    return ids.toOwnedSlice(a);
}

fn decode(u: *const unigram.Unigram, a: std.mem.Allocator, ids: []const u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try u.decode(a, ids, &out, .{});
    return out.toOwnedSlice(a);
}

test "the best path beats the longest piece" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var match: [7]bool = undefined;
    const u = try build(a, &.{ "<unk>", "a", "b", "c", "ab", "bc", "abc" }, &.{ 0, -1, -1, -1, -2.5, -2.5, -3.5 }, all(true, &match), .{ .unk_id = 0 });
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, try encode(&u, a, "abc"));
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 2, 3 }, try encode(&u, a, "abbc"));
}

test "equal scores keep the longer piece" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var match: [4]bool = undefined;
    const u = try build(a, &.{ "<unk>", "a", "b", "ab" }, &.{ 0, -1, -1, -2 }, all(true, &match), .{ .unk_id = 0 });
    try std.testing.expectEqualSlices(u32, &.{3}, try encode(&u, a, "ab"));
}

test "multi-byte characters segment on codepoint boundaries" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var match: [5]bool = undefined;
    const pieces = [_][]const u8{ "<unk>", "你", "好", "你好", "▁" };
    const split = try build(a, &pieces, &.{ 0, -1, -1, -3, -4 }, all(true, &match), .{ .unk_id = 0 });
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, try encode(&split, a, "你好"));
    const whole = try build(a, &pieces, &.{ 0, -1, -1, -1.5, -4 }, all(true, &match), .{ .unk_id = 0 });
    try std.testing.expectEqualSlices(u32, &.{3}, try encode(&whole, a, "你好"));
    try std.testing.expectEqualSlices(u32, &.{ 4, 3 }, try encode(&whole, a, "▁你好"));
}

test "byte fallback encodes unknown characters as <0xNN> and decodes them back" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pieces = [_][]const u8{ "<unk>", "a", "▁", "<0xE4>", "<0xBD>", "<0xA0>" };
    var match: [6]bool = undefined;
    _ = all(true, &match);
    match[3] = false;
    match[4] = false;
    match[5] = false;
    const u = try build(a, &pieces, &.{ 0, -1, -2, 0, 0, 0 }, &match, .{ .unk_id = 0, .byte_fallback = true, .byte_ids = byteSlots(&pieces) });
    try std.testing.expectEqualSlices(u32, &.{ 3, 4, 5 }, try encode(&u, a, "你"));
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 4, 5, 1 }, try encode(&u, a, "a你a"));
    try std.testing.expectEqualStrings("a你a", try decode(&u, a, &.{ 1, 3, 4, 5, 1 }));
    try std.testing.expectEqualStrings("\u{fffd}", try decode(&u, a, &.{ 3, 4 }));
    try std.testing.expectEqualStrings("a", try decode(&u, a, &.{ 2, 1 }));
}

test "an unknown character is fused only when fuse_unk is set" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var match: [2]bool = undefined;
    const pieces = [_][]const u8{ "<unk>", "a" };
    const fused = try build(a, &pieces, &.{ 0, -1 }, all(true, &match), .{ .unk_id = 0, .fuse_unk = true });
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 0 }, try encode(&fused, a, "xay"));
    try std.testing.expectEqualSlices(u32, &.{0}, try encode(&fused, a, "xy"));
    const apart = try build(a, &pieces, &.{ 0, -1 }, all(true, &match), .{ .unk_id = 0 });
    try std.testing.expectEqualSlices(u32, &.{ 0, 0 }, try encode(&apart, a, "xy"));
}

test "a vocabulary without an unknown id cannot encode an unknown character" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var match: [1]bool = undefined;
    const u = try build(a, &.{"a"}, &.{-1}, all(true, &match), .{});
    try std.testing.expectEqualSlices(u32, &.{0}, try encode(&u, a, "a"));
    try std.testing.expectError(error.UnknownTokenMissing, encode(&u, a, "b"));
    try std.testing.expectError(error.InvalidTokenizer, build(a, &.{}, &.{}, &.{}, .{}));
}

test "decode turns Metaspace markers into spaces and strips the dummy prefix" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var match: [4]bool = undefined;
    const pieces = [_][]const u8{ "<unk>", "▁Hello", "▁world", "!" };
    const u = try build(a, &pieces, &.{ 0, -1, -1, -1 }, all(true, &match), .{ .unk_id = 0 });
    try std.testing.expectEqualStrings("Hello world!", try decode(&u, a, &.{ 1, 2, 3 }));
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try u.decode(a, &.{ 1, 2 }, &out, .{ .strip_leading_space = false });
    try std.testing.expectEqualStrings(" Hello world", out.items);
}
