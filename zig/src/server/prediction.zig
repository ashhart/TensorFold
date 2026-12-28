//! OpenAI predicted-output content goes only to the copy drafter on a request that can verify it.
const std = @import("std");
const json = @import("json");

// An exact-copy Spark run reached 196.4 tokens/s from 95.0. Bound tokenization even when a hint never matches.
const max_bytes = 4 << 20;
const max_tokens = 65536;

fn textPart(part: json.Value) ?[]const u8 {
    const kind = part.get("type") orelse return null;
    const text = part.get("text") orelse return null;
    if (kind != .string or !std.mem.eql(u8, kind.string, "text") or text != .string) return null;
    return text.string;
}

/// The request arena owns the token slices until the lane has finished copying them into its index.
pub fn encode(a: std.mem.Allocator, codec: anytype, raw: json.Value) error{OutOfMemory}![]const []const u32 {
    const kind = raw.get("type") orelse return &.{};
    if (kind != .string or !std.mem.eql(u8, kind.string, "content")) return &.{};
    const content = raw.get("content") orelse return &.{};
    const parts: []const json.Value = switch (content) {
        .string => (&content)[0..1],
        .array => content.array,
        else => return &.{},
    };
    var bytes: usize = 0;
    for (parts) |p| {
        const s = if (content == .string) content.string else textPart(p) orelse return &.{};
        if (s.len > max_bytes - bytes) return &.{};
        bytes += s.len;
    }
    var tokens: std.ArrayList([]const u32) = .empty;
    var room: usize = max_tokens;
    for (parts) |p| {
        const s = if (content == .string) content.string else textPart(p).?;
        if (s.len == 0) continue;
        const ids = codec.encodePlain(a, s) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return &.{},
        };
        const take = @min(room, ids.len);
        if (take > 0) try tokens.append(a, ids[0..take]);
        room -= take;
        if (room == 0) break;
    }
    return tokens.items;
}

test "prediction fragments stay separate and malformed content contributes no IDs" {
    const Codec = struct {
        pub fn encodePlain(_: @This(), a: std.mem.Allocator, s: []const u8) error{ OutOfMemory, Template }![]u32 {
            const ids = try a.alloc(u32, s.len);
            for (s, ids) |byte, *id| id.* = byte;
            return ids;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const many = (try json.parse(a,
        \\{"type":"content","content":[{"type":"text","text":"abc"},{"type":"text","text":"def"}]}
    )).ok;
    const got = try encode(a, Codec{}, many);
    try std.testing.expectEqual(@as(usize, 2), got.len);
    try std.testing.expectEqualSlices(u32, &.{ 'a', 'b', 'c' }, got[0]);
    try std.testing.expectEqualSlices(u32, &.{ 'd', 'e', 'f' }, got[1]);
    const bad = (try json.parse(a,
        \\{"type":"content","content":[{"type":"text","text":"abc"},{"type":"image"}]}
    )).ok;
    try std.testing.expectEqual(@as(usize, 0), (try encode(a, Codec{}, bad)).len);
    const single = (try json.parse(a,
        \\{"type":"content","content":"hello"}
    )).ok;
    try std.testing.expectEqualSlices(u32, &.{ 'h', 'e', 'l', 'l', 'o' }, (try encode(a, Codec{}, single))[0]);
}
