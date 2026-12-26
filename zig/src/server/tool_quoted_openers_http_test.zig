//! Chat JSON and SSE agree on calls after an unclosed namespaced example and on strings holding an opener.
const std = @import("std");
const pc = @import("tool_prose_closer_http_test.zig");
const t = std.testing;

const x = "lookup{\"q\":\"x\"};";

fn ns(comptime space: []const u8, comptime raw: []const u8) []const u8 {
    return "<" ++ space ++ ":tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"" ++ raw ++ "\"}}</" ++ space ++ ":tool_call>";
}

fn plain(comptime raw: []const u8) []const u8 {
    return "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"" ++ raw ++ "\"}}</tool_call>";
}

fn gemma(comptime raw: []const u8) []const u8 {
    return "<|tool_call>call:lookup{q:<|\"|>" ++ raw ++ "<|\"|>}<tool_call|>";
}

/// The whole reply's calls are `c.want`; a batch, a char a round and 1 to 13 bytes a round stream the same calls.
fn expectStrides(c: pc.Case) !void {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var whole = try pc.send(a, c, .whole);
    try t.expectEqualStrings(c.want, try whole.digest());
    var rounds: std.ArrayList(pc.Round) = .empty;
    try rounds.appendSlice(a, &.{ .batched, .char });
    for (1..14) |n| try rounds.append(a, .{ .bytes = n });
    for (rounds.items) |round| {
        var s = try pc.send(a, c, round);
        try t.expectEqualStrings(c.want, try s.digest());
        if (c.content) try t.expectEqualStrings(whole.content.items, s.content.items);
    }
}

/// Cut by max_tokens at each byte from `from`: 1, 2, 5 and 13 bytes a round stream the whole reply's calls.
fn expectCuts(text: []const u8, from: usize) !void {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (from..text.len + 1) |cut| {
        const c: pc.Case = .{ .text = text, .max_tokens = cut };
        var whole = try pc.send(a, c, .whole);
        const want = try whole.digest();
        for ([_]usize{ 1, 2, 5, 13 }) |n| {
            var s = try pc.send(a, c, .{ .bytes = n });
            try t.expectEqualStrings(want, try s.digest());
        }
    }
}

test "tool visibility HTTP: prose naming another namespace's opener with a JSON example keeps the call after it" {
    const prose = "The format is <demo:tool_call> {} followed by its end tag.\n";
    try expectStrides(.{ .text = prose ++ comptime ns("tools", "x"), .content = false });
    try expectStrides(.{ .text = "The format is <tools:tool_call> {} followed by its end tag.\n" ++ comptime ns("tools", "x"), .content = false });
    try expectStrides(.{ .text = "Say <tools:tool_call> {\" now.\n" ++ comptime ns("tools", "x"), .content = false });
    const two = "lookup{\"q\":\"x\"};lookup{\"q\":\"y\"};";
    try expectStrides(.{ .text = prose ++ comptime ns("tools", "x") ++ "\n" ++ ns("math", "y"), .want = two, .content = false });
    try expectStrides(.{ .text = comptime plain("x") ++ "\n" ++ prose ++ ns("tools", "y"), .want = two, .content = false });
    try expectStrides(.{ .text = prose ++ comptime gemma("x") ++ "\n" ++ plain("y"), .want = two });
}

test "tool visibility HTTP: a string argument holding its envelope's opener streams the call the whole reply parses" {
    const Want = struct { text: []const u8, want: []const u8, content: bool = true };
    const cases = [_]Want{
        .{ .text = comptime ns("tools", "a<tools:tool_call>b"), .want = "lookup{\"q\":\"a<tools:tool_call>b\"};", .content = false },
        .{ .text = comptime ns("tools", "a<math:tool_call>b"), .want = "lookup{\"q\":\"a<math:tool_call>b\"};", .content = false },
        .{ .text = comptime ns("tools", "a\\\"<tools:tool_call>b</tools:tool_call>"), .want = "lookup{\"q\":\"a\\\"<tools:tool_call>b</tools:tool_call>\"};", .content = false },
        .{ .text = comptime plain("a<tool_call>b"), .want = "lookup{\"q\":\"a<tool_call>b\"};" },
        .{ .text = comptime plain("a\\\\<tool_call>b</tool_call>"), .want = "lookup{\"q\":\"a\\\\<tool_call>b</tool_call>\"};" },
        .{ .text = comptime gemma("a<|tool_call>b"), .want = "lookup{\"q\":\"a<|tool_call>b\"};" },
        .{ .text = comptime gemma("a\"<|tool_call>b<tool_call|>"), .want = "lookup{\"q\":\"a\\\"<|tool_call>b<tool_call|>\"};" },
    };
    inline for (cases) |c| {
        try expectStrides(.{ .text = "Sure.\n" ++ c.text, .want = c.want, .content = c.content });
        try expectStrides(.{ .text = comptime plain("x") ++ "\n" ++ c.text, .want = x ++ c.want, .content = c.content });
    }
}

test "tool visibility HTTP: a reply max_tokens cuts around quoted openers streams the whole reply's calls" {
    const text = comptime plain("x") ++ "\n" ++ ns("tools", "a<tools:tool_call>b") ++ "\n" ++ gemma("a<|tool_call>b");
    try expectCuts(text, comptime plain("x").len - 2);
}
