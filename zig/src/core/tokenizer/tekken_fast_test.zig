//! Tekken v15 regex splitting, special-token indexing, and FailingAllocator regressions.
const std = @import("std");
const tekken = @import("tekken.zig");

test "Tekken v15 exact regex splitting including RTL 3-digit grouping" {
    const cases = [_]struct { in: []const u8, want: []const []const u8 }{
        .{ .in = "The capital of France is", .want = &.{ "The", " capital", " of", " France", " is" } },
        .{ .in = "Numbers: 1, 12, 123, 1234, 12345, 123456, 1234567, 3.14159", .want = &.{
            "Numbers", ":",   " ", "1", ",",   " ",   "12", ",", " ", "123", ",",   " ", "1", "234", ",", " ",
            "12",      "345", ",", " ", "123", "456", ",",  " ", "1", "234", "567", ",", " ", "3",   ".", "14",
            "159",
        } },
        .{ .in = "def fib(n: int) -> int:\n    return n\n", .want = &.{
            "def", " fib", "(n", ":", " int", ")", " ->", " int", ":\n", "   ", " return", " n", "\n",
        } },
        .{ .in = "Hello   world!\n\n  foo/bar\r\n   日本語テスト 🚀 café naïve", .want = &.{
            "Hello", "  ", " world", "!\n\n", " ", " foo", "/bar", "\r\n", "  ",
            " 日本語テスト",
            " 🚀",
            " café",
            " naïve",
        } },
        .{ .in = "{\"reasoning_effort\":\"high\"}", .want = &.{ "{\"", "reasoning", "_effort", "\":\"", "high", "\"}" } },
    };
    for (cases) |c| {
        var idx: usize = 0;
        var pos: usize = 0;
        while (pos < c.in.len) : (idx += 1) {
            const end = tekken.nextPiece(c.in, pos).?;
            try std.testing.expect(idx < c.want.len);
            try std.testing.expectEqualStrings(c.want[idx], c.in[pos..end]);
            pos = end;
        }
        try std.testing.expectEqual(c.want.len, idx);
    }
}

fn buildSampleTekkenJson(a: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(
        a,
        "{\"config\":{\"default_num_special_tokens\":8,\"default_vocab_size\":270}," ++
            "\"special_tokens\":[" ++
            "{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true}," ++
            "{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true}," ++
            "{\"rank\":3,\"token_str\":\"[INST]\",\"is_control\":true}," ++
            "{\"rank\":4,\"token_str\":\"[INST]x\",\"is_control\":true}," ++
            "{\"rank\":5,\"token_str\":\"[TOOL_CALLS]\",\"is_control\":true}," ++
            "{\"rank\":6,\"token_str\":\"<SPECIAL_6>\",\"is_control\":true}," ++
            "{\"rank\":7,\"token_str\":\"<\",\"is_control\":true}" ++
            "],\"vocab\":[",
    );
    var b64: [32]u8 = undefined;
    for (0..256) |b| {
        if (b > 0) try out.append(a, ',');
        const enc = std.base64.standard.Encoder.encode(&b64, &.{@as(u8, @intCast(b))});
        const item = try std.fmt.allocPrint(a, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, enc });
        defer a.free(item);
        try out.appendSlice(a, item);
    }
    const extras = [_][]const u8{ "he", "ll", "lo", "hel", "hell", "hello" };
    for (extras, 0..) |p, idx| {
        const enc = std.base64.standard.Encoder.encode(&b64, p);
        const item = try std.fmt.allocPrint(a, ",{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ 256 + idx, enc });
        defer a.free(item);
        try out.appendSlice(a, item);
    }
    try out.appendSlice(a, "]}");
    return out.toOwnedSlice(a);
}

test "Tekken special index preserves longest-first matching across < and [ prefixes" {
    const a = std.testing.allocator;
    const raw = try buildSampleTekkenJson(a);
    defer a.free(raw);
    var tok = try tekken.Tekken.parse(a, raw);
    defer tok.deinit();

    const ids = try tok.encodeAlloc(a, "<s>[INST]x hello [0] a<b [INST]</s>", true);
    defer a.free(ids);
    try std.testing.expectEqual(@as(u32, 1), ids[0]);
    try std.testing.expectEqual(@as(u32, 4), ids[1]);
    try std.testing.expect(std.mem.indexOfScalar(u32, ids, 7) != null);
    try std.testing.expect(std.mem.indexOfScalar(u32, ids, 3) != null);
    try std.testing.expectEqual(@as(u32, 2), ids[ids.len - 1]);

    const plain = try tok.encodeAlloc(a, "hello", false);
    defer a.free(plain);
    const decoded = try tok.decodeAlloc(a, plain);
    defer a.free(decoded);
    try std.testing.expectEqualStrings("hello", decoded);
}

test "Tekken parse, encodeAlloc, and decodeAlloc leak nothing on allocation failure" {
    const a = std.testing.allocator;
    const raw = try buildSampleTekkenJson(a);
    defer a.free(raw);

    var i: usize = 0;
    while (true) : (i += 1) {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = i });
        const fa = failing.allocator();
        if (tekken.Tekken.parse(fa, raw)) |parsed| {
            var tok = parsed;
            defer tok.deinit();
            if (tok.encodeAlloc(fa, "<s>[INST]hello [0] a<b[/INST]</s>", true)) |ids| {
                defer fa.free(ids);
                if (tok.decodeAlloc(fa, ids)) |text| fa.free(text) else |err| if (!failing.has_induced_failure) return err;
            } else |err| if (!failing.has_induced_failure) return err;
        } else |err| if (!failing.has_induced_failure) return err;
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
    }
    try std.testing.expect(i > 10);
}
