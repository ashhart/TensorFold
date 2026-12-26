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

fn expectIds(u: *const unigram.Unigram, a: std.mem.Allocator, text: []const u8, want: []const u32) !void {
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    try u.encode(a, text, &ids);
    try std.testing.expectEqualSlices(u32, want, ids.items);
}

fn expectText(u: *const unigram.Unigram, a: std.mem.Allocator, ids: []const u32, want: []const u8) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try u.decode(a, ids, &out, .{});
    try std.testing.expectEqualStrings(want, out.items);
}

test "the best path beats the longest piece" {
    const a = std.testing.allocator;
    var match: [7]bool = undefined;
    var u = try build(a, &.{ "<unk>", "a", "b", "c", "ab", "bc", "abc" }, &.{ 0, -1, -1, -1, -2.5, -2.5, -3.5 }, all(true, &match), .{ .unk_id = 0 });
    defer u.deinit(a);
    try expectIds(&u, a, "abc", &.{ 1, 2, 3 });
    try expectIds(&u, a, "abbc", &.{ 1, 2, 2, 3 });
}

test "equal scores keep the longer piece" {
    const a = std.testing.allocator;
    var match: [4]bool = undefined;
    var u = try build(a, &.{ "<unk>", "a", "b", "ab" }, &.{ 0, -1, -1, -2 }, all(true, &match), .{ .unk_id = 0 });
    defer u.deinit(a);
    try expectIds(&u, a, "ab", &.{3});
}

test "a zero-penalty byte never ties a whole piece" {
    const a = std.testing.allocator;
    var match: [4]bool = undefined;
    _ = all(true, &match);
    match[0] = false;
    match[3] = false;
    const pieces = [_][]const u8{ "<unk>", "a", "ab", "<0x62>" };
    var u = try build(a, &pieces, &.{ 0, -1, -2, 0 }, &match, .{ .unk_id = 0, .byte_fallback = true, .byte_ids = byteSlots(&pieces) });
    defer u.deinit(a);
    try expectIds(&u, a, "ab", &.{2});
    try expectIds(&u, a, "b", &.{3});
}

test "an unknown character does not cut a multi-byte piece short" {
    const a = std.testing.allocator;
    var match: [6]bool = undefined;
    _ = all(true, &match);
    match[0] = false;
    match[3] = false;
    match[4] = false;
    match[5] = false;
    const pieces = [_][]const u8{ "<unk>", "你好", "好", "<0xE4>", "<0xBD>", "<0xA0>" };
    var u = try build(a, &pieces, &.{ 0, -2, -1, 0, 0, 0 }, &match, .{ .unk_id = 0, .byte_fallback = true, .byte_ids = byteSlots(&pieces) });
    defer u.deinit(a);
    try expectIds(&u, a, "你好", &.{1});
    try expectIds(&u, a, "你", &.{ 3, 4, 5 });
}

test "multi-byte characters segment on codepoint boundaries" {
    const a = std.testing.allocator;
    var match: [5]bool = undefined;
    const pieces = [_][]const u8{ "<unk>", "你", "好", "你好", "▁" };
    var split = try build(a, &pieces, &.{ 0, -1, -1, -3, -4 }, all(true, &match), .{ .unk_id = 0 });
    defer split.deinit(a);
    try expectIds(&split, a, "你好", &.{ 1, 2 });
    var whole = try build(a, &pieces, &.{ 0, -1, -1, -1.5, -4 }, all(true, &match), .{ .unk_id = 0 });
    defer whole.deinit(a);
    try expectIds(&whole, a, "你好", &.{3});
    try expectIds(&whole, a, "▁你好", &.{ 4, 3 });
}

test "byte fallback encodes unknown characters as <0xNN> and decodes them back" {
    const a = std.testing.allocator;
    const pieces = [_][]const u8{ "<unk>", "a", "▁", "<0xE4>", "<0xBD>", "<0xA0>" };
    var match: [6]bool = undefined;
    _ = all(true, &match);
    match[0] = false;
    match[3] = false;
    match[4] = false;
    match[5] = false;
    var u = try build(a, &pieces, &.{ 0, -1, -2, 0, 0, 0 }, &match, .{ .unk_id = 0, .byte_fallback = true, .byte_ids = byteSlots(&pieces) });
    defer u.deinit(a);
    try expectIds(&u, a, "你", &.{ 3, 4, 5 });
    try expectIds(&u, a, "a你a", &.{ 1, 3, 4, 5, 1 });
    try expectText(&u, a, &.{ 1, 3, 4, 5, 1 }, "a你a");
    try expectText(&u, a, &.{ 3, 4 }, "\u{fffd}");
    try expectText(&u, a, &.{ 2, 1 }, "a");
}

test "a leading byte run does not eat the next piece's space" {
    const a = std.testing.allocator;
    const pieces = [_][]const u8{ "<unk>", "▁world", "<0xE4>", "<0xBD>", "<0xA0>" };
    var match: [5]bool = undefined;
    _ = all(true, &match);
    match[0] = false;
    match[2] = false;
    match[3] = false;
    match[4] = false;
    var u = try build(a, &pieces, &.{ 0, -1, 0, 0, 0 }, &match, .{ .unk_id = 0, .byte_fallback = true, .byte_ids = byteSlots(&pieces) });
    defer u.deinit(a);
    try expectText(&u, a, &.{ 2, 3, 4, 1 }, "你 world");
}

test "an unknown character is fused only when fuse_unk is set" {
    const a = std.testing.allocator;
    var match: [2]bool = undefined;
    const pieces = [_][]const u8{ "<unk>", "a" };
    var fused = try build(a, &pieces, &.{ 0, -1 }, all(true, &match), .{ .unk_id = 0, .fuse_unk = true });
    defer fused.deinit(a);
    try expectIds(&fused, a, "xay", &.{ 0, 1, 0 });
    try expectIds(&fused, a, "xy", &.{0});
    var apart = try build(a, &pieces, &.{ 0, -1 }, all(true, &match), .{ .unk_id = 0 });
    defer apart.deinit(a);
    try expectIds(&apart, a, "xy", &.{ 0, 0 });
}

test "a vocabulary without an unknown id cannot encode an unknown character" {
    const a = std.testing.allocator;
    var match: [1]bool = undefined;
    var u = try build(a, &.{"a"}, &.{-1}, all(true, &match), .{});
    defer u.deinit(a);
    try expectIds(&u, a, "a", &.{0});
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    try std.testing.expectError(error.UnknownTokenMissing, u.encode(a, "b", &ids));
    try std.testing.expectError(error.InvalidTokenizer, build(a, &.{}, &.{}, &.{}, .{}));
}

test "create refuses non-finite scores, an out-of-range unknown id and mismatched tables" {
    const a = std.testing.allocator;
    var match: [1]bool = undefined;
    const one = [_][]const u8{"a"};
    try std.testing.expectError(error.InvalidTokenizer, build(a, &one, &.{std.math.nan(f64)}, all(true, &match), .{}));
    try std.testing.expectError(error.InvalidTokenizer, build(a, &one, &.{std.math.inf(f64)}, all(true, &match), .{}));
    try std.testing.expectError(error.InvalidTokenizer, build(a, &one, &.{-1}, all(true, &match), .{ .unk_id = 1 }));
    try std.testing.expectError(error.InvalidTokenizer, build(a, &one, &.{ -1, -2 }, all(true, &match), .{}));
}

test "decode turns Metaspace markers into spaces and strips the dummy prefix" {
    const a = std.testing.allocator;
    var match: [4]bool = undefined;
    const pieces = [_][]const u8{ "<unk>", "▁Hello", "▁world", "!" };
    var u = try build(a, &pieces, &.{ 0, -1, -1, -1 }, all(true, &match), .{ .unk_id = 0 });
    defer u.deinit(a);
    try expectText(&u, a, &.{ 1, 2, 3 }, "Hello world!");
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try u.decode(a, &.{ 1, 2 }, &out, .{ .strip_leading_space = false });
    try std.testing.expectEqualStrings(" Hello world", out.items);
}

test "duplicate matchable pieces keep the lowest id and empty pieces are skipped" {
    const a = std.testing.allocator;
    var match: [5]bool = undefined;
    const pieces = [_][]const u8{ "<unk>", "", "ab", "ab", "a" };
    var u = try build(a, &pieces, &.{ 0, -0.1, -1.0, -0.5, -2.0 }, all(true, &match), .{ .unk_id = 0 });
    defer u.deinit(a);
    try expectIds(&u, a, "ab", &.{2});
    try expectIds(&u, a, "a", &.{4});
}

test "high-degree trie nodes resolve edges past the linear-scan threshold" {
    const a = std.testing.allocator;
    var pieces: [29][]const u8 = undefined;
    var scores: [29]f64 = undefined;
    var match: [29]bool = undefined;
    var storage: [26][2]u8 = undefined;
    pieces[0] = "<unk>";
    scores[0] = 0;
    match[0] = false;
    pieces[1] = "p";
    scores[1] = -5.0;
    match[1] = true;
    for (0..26) |i| {
        storage[i] = .{ 'p', @intCast('a' + i) };
        pieces[2 + i] = &storage[i];
        scores[2 + i] = -1.0;
        match[2 + i] = true;
    }
    pieces[28] = "z";
    scores[28] = -2.0;
    match[28] = true;
    var u = try build(a, &pieces, &scores, &match, .{ .unk_id = 0 });
    defer u.deinit(a);
    try expectIds(&u, a, "pa", &.{2});
    try expectIds(&u, a, "pm", &.{14});
    try expectIds(&u, a, "pz", &.{27});
    try expectIds(&u, a, "p0p~p!", &.{ 1, 0, 1, 0, 1, 0 });
}

test "long multi-byte inputs past the stack lattice threshold match repeated encoding" {
    const a = std.testing.allocator;
    var match: [4]bool = undefined;
    const pieces = [_][]const u8{ "<unk>", "▁hi", "你好", "!" };
    var u = try build(a, &pieces, &.{ 0, -1.0, -1.5, -0.5 }, all(true, &match), .{ .unk_id = 0 });
    defer u.deinit(a);
    var long: std.ArrayList(u8) = .empty;
    defer long.deinit(a);
    var want: std.ArrayList(u32) = .empty;
    defer want.deinit(a);
    for (0..80) |_| {
        try long.appendSlice(a, "▁hi你好!");
        try want.appendSlice(a, &.{ 1, 2, 3 });
    }
    try std.testing.expect(long.items.len > 512);
    try expectIds(&u, a, long.items, want.items);
}

test "create and encode leak nothing on allocation failure" {
    const a = std.testing.allocator;
    const pieces = [_][]const u8{ "<unk>", "a", "ab", "abc", "bc" };
    const scores = [_]f64{ 0, -1.0, -1.5, -2.0, -1.2 };
    const match = [_]bool{ false, true, true, true, true };
    var i: usize = 0;
    while (true) : (i += 1) {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = i });
        const fa = failing.allocator();
        if (build(fa, &pieces, &scores, &match, .{ .unk_id = 0 })) |built| {
            var u = built;
            defer u.deinit(fa);
            var ids: std.ArrayList(u32) = .empty;
            defer ids.deinit(fa);
            u.encode(fa, "abcab", &ids) catch |err| if (!failing.has_induced_failure) return err;
        } else |err| if (!failing.has_induced_failure) return err;
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
    }
    try std.testing.expect(i > 3);
}
