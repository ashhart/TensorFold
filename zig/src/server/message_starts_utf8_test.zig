//! Regression tests ensuring prompt checkpoint boundaries never split multi-byte UTF-8 token sequences.
const std = @import("std");
const json = @import("json");
const model_text = @import("model_text.zig");
const message_starts = @import("message_starts.zig");
const Allocator = std.mem.Allocator;
const t = std.testing;

/// Deterministic byte-level BPE mock where 2/3/4-byte UTF-8 codepoints split across adjacent tokens.
const ByteSplitText = struct {
    const vocab = [_][]const u8{
        "hi:",
        "\xc3",
        "\xa9",
        "!",
        "\xe4\xb8",
        "\xad",
        "\xf0\x9f",
        "\x9a\x80",
        "ok",
    };

    fn text(self: *ByteSplitText) model_text.Text {
        return .{ .ctx = self, .vtable = &.{
            .format = .template,
            .encode = encode,
            .decode = decode,
            .token_id = tokenId,
            .token_string = tokenString,
            .vocab_size = vocabSize,
            .eos_ids = eosIds,
            .render = render,
            .template_source = templateSource,
            .token_bytes = tokenBytes,
        } };
    }

    fn encode(_: *anyopaque, a: Allocator, raw: []const u8, _: bool) model_text.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        var pos: usize = 0;
        while (pos < raw.len) {
            var matched: ?u32 = null;
            for (vocab, 0..) |piece, id| {
                if (std.mem.startsWith(u8, raw[pos..], piece)) {
                    matched = @intCast(id);
                    pos += piece.len;
                    break;
                }
            }
            if (matched) |id| {
                try out.append(a, id);
            } else {
                return error.Template;
            }
        }
        return out.toOwnedSlice(a);
    }

    fn decode(_: *anyopaque, a: Allocator, ids: []const u32) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        for (ids) |id| if (id < vocab.len) try out.appendSlice(a, vocab[id]);
        return out.toOwnedSlice(a);
    }

    fn tokenId(_: *anyopaque, piece: []const u8) ?u32 {
        for (vocab, 0..) |v, i| if (std.mem.eql(u8, v, piece)) return @intCast(i);
        return null;
    }

    fn tokenString(_: *anyopaque, a: Allocator, id: u32) Allocator.Error![]u8 {
        return a.dupe(u8, if (id < vocab.len) vocab[id] else "");
    }

    fn vocabSize(_: *anyopaque) u32 {
        return vocab.len;
    }

    fn eosIds(_: *anyopaque) []const u32 {
        return &.{};
    }

    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }

    fn tokenBytes(_: *anyopaque, a: Allocator, id: u32) Allocator.Error!?[]u8 {
        if (id >= vocab.len) return null;
        return try a.dupe(u8, vocab[id]);
    }

    fn render(_: *anyopaque, _: Allocator, _: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        return error.Template;
    }
};

test "share served: message starts refuse mid-UTF-8 splits across 2, 3 and 4-byte BPE tokens" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var mock: ByteSplitText = .{};
    const mt = mock.text();

    // Bytes: "hi:"(0..3) "é"(3..5) "!"(5..6) "中"(6..9) "🚀"(9..13) "ok"(13..15).
    const prompt_text = "hi:\xc3\xa9!\xe4\xb8\xad\xf0\x9f\x9a\x80ok";
    const ids = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8 };
    // Candidate offsets mix valid codepoint boundaries (3, 5, 9, 13) with illegal mid-UTF-8 cuts (4, 8, 11).
    const candidates = [_]usize{ 3, 4, 5, 8, 9, 11, 13 };
    const got = try message_starts.tokens(mt, a, .{ .text = prompt_text }, &ids, &candidates);

    // Refuse mid-UTF-8 cuts (tokens 2, 5, 7) and preserve valid cuts (1, 3, 6, 8).
    try t.expectEqualSlices(u32, &.{ 1, 3, 6, 8 }, got);
}

test "share served: message starts snapSafeUtf8TokenBoundary retreats mid-UTF-8 cuts to complete codepoints" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var mock: ByteSplitText = .{};
    const mt = mock.text();
    const ids = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8 };

    try t.expectEqual(@as(usize, 0), try message_starts.snapSafeUtf8TokenBoundary(mt, a, &ids, 0));
    try t.expectEqual(@as(usize, 1), try message_starts.snapSafeUtf8TokenBoundary(mt, a, &ids, 1));
    // Token index 2 cuts inside 2-byte "é" (\xc3 | \xa9): must retreat to token 1.
    try t.expectEqual(@as(usize, 1), try message_starts.snapSafeUtf8TokenBoundary(mt, a, &ids, 2));
    try t.expectEqual(@as(usize, 3), try message_starts.snapSafeUtf8TokenBoundary(mt, a, &ids, 3));
    try t.expectEqual(@as(usize, 4), try message_starts.snapSafeUtf8TokenBoundary(mt, a, &ids, 4));
    // Token index 5 cuts inside 3-byte "中" (\xe4\xb8 | \xad): must retreat to token 4.
    try t.expectEqual(@as(usize, 4), try message_starts.snapSafeUtf8TokenBoundary(mt, a, &ids, 5));
    try t.expectEqual(@as(usize, 6), try message_starts.snapSafeUtf8TokenBoundary(mt, a, &ids, 6));
    // Token index 7 cuts inside 4-byte "🚀" (\xf0\x9f | \x9a\x80): must retreat to token 6.
    try t.expectEqual(@as(usize, 6), try message_starts.snapSafeUtf8TokenBoundary(mt, a, &ids, 7));
    try t.expectEqual(@as(usize, 8), try message_starts.snapSafeUtf8TokenBoundary(mt, a, &ids, 8));
    try t.expectEqual(@as(usize, 9), try message_starts.snapSafeUtf8TokenBoundary(mt, a, &ids, 9));
}
