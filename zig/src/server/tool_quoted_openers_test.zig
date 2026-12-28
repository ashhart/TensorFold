//! Whole replies: prose naming an unclosed namespaced opener, and string arguments holding an envelope's opener.
const std = @import("std");
const json = @import("json");
const tool_parse = @import("tool_parse.zig");
const bounds = @import("tool_parse_bounds.zig");
const reply_code = @import("reply_code.zig");
const Allocator = std.mem.Allocator;
const t = std.testing;

const lookup = "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}}}]";
const x = "lookup{\"q\":\"x\"};";

/// The reply's content and its calls, as ``name{arguments};`` each.
const Read = struct { content: []const u8, calls: []const u8 };

fn read(a: Allocator, text: []const u8) !Read {
    const r = try tool_parse.parse(a, text, (try json.parse(a, lookup)).ok.array, null);
    var out: std.ArrayList(u8) = .empty;
    for (r.calls orelse &.{}) |c| {
        const f = c.get("function").?;
        try out.print(a, "{s}{s};", .{ f.strField("name").?, f.strField("arguments").? });
    }
    return .{ .content = r.content, .calls = out.items };
}

/// A namespaced JSON call to ``lookup`` whose `q` is `raw`, the JSON string's text as written.
fn ns(comptime space: []const u8, comptime raw: []const u8) []const u8 {
    return "<" ++ space ++ ":tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"" ++ raw ++ "\"}}</" ++ space ++ ":tool_call>";
}

/// A ``<tool_call>`` JSON call whose `q` is `raw`, as written.
fn plain(comptime raw: []const u8) []const u8 {
    return "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"" ++ raw ++ "\"}}</tool_call>";
}

/// A Gemma 4 call whose `q` is `raw`, between its ``<|"|>`` delimiters.
fn gemma(comptime raw: []const u8) []const u8 {
    return "<|tool_call>call:lookup{q:<|\"|>" ++ raw ++ "<|\"|>}<tool_call|>";
}

test "tool parse: prose naming a namespaced opener with a JSON example keeps a later call (v1.4.10's reading)" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const prose = "The format is <demo:tool_call> {} followed by its end tag.";
    const got = try read(a, prose ++ "\n" ++ comptime ns("tools", "x"));
    try t.expectEqualStrings(x, got.calls);
    try t.expectEqualStrings(prose, got.content);
    // another namespace's example, in any case and with any JSON lead, closes nothing of this one's
    inline for ([_][]const u8{ "demo", "Demo", "DEMO", "math", "tools_v2" }) |space| {
        inline for ([_][]const u8{ "{}", "[]", "{\"a\":1}", "{", "[\"a\"" }) |example| {
            const text = "Use <" ++ space ++ ":tool_call> " ++ example ++ " like this.\n" ++ comptime ns("tools", "x");
            try t.expectEqualStrings(x, (try read(a, text)).calls);
        }
    }
    // the same namespace's example: its opener claims no closer the real call's opener is nearer to
    try t.expectEqualStrings(x, (try read(a, "The format is <tools:tool_call> {} followed by its end tag.\n" ++ comptime ns("tools", "x"))).calls);
    // an example whose quote never closes puts the real closer in its string; the real opener still reads its own
    inline for ([_][]const u8{ "tools", "demo" }) |space| {
        const text = "Say <" ++ space ++ ":tool_call> {\" now.\n" ++ comptime ns("tools", "x");
        try t.expectEqualStrings(x, (try read(a, text)).calls);
    }
}

test "tool parse: an unclosed namespaced example leaves every later call of each namespace" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const two = "lookup{\"q\":\"x\"};lookup{\"q\":\"y\"};";
    const demo = "Like <demo:tool_call> {} so.\n";
    try t.expectEqualStrings(two, (try read(a, demo ++ comptime ns("tools", "x") ++ "\nThen " ++ ns("math", "y"))).calls);
    try t.expectEqualStrings(two, (try read(a, comptime ns("tools", "x") ++ "\n" ++ demo ++ ns("tools", "y"))).calls);
    try t.expectEqualStrings(two, (try read(a, comptime ns("tools", "x") ++ "\n" ++ demo ++ ns("math", "y"))).calls);
    const both = "Like <demo:tool_call> {} or <math:tool_call> [] so.\n";
    try t.expectEqualStrings(two, (try read(a, both ++ comptime ns("tools", "x") ++ ns("math", "y"))).calls);
    try t.expectEqualStrings(two, (try read(a, demo ++ comptime ns("tools", "x") ++ plain("y"))).calls);
    try t.expectEqualStrings(two, (try read(a, demo ++ comptime ns("tools", "x") ++ gemma("y"))).calls);
    // a JSON example whose namespace has no closer anywhere: the one with a closer is the only call
    const many = "<a:tool_call>{}<b:tool_call>{}<c:tool_call>[]" ++ comptime ns("tools", "x");
    try t.expectEqualStrings(x, (try read(a, many)).calls);
}

test "tool parse: a string argument holding an opener or closer is the call's text, in every envelope" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Case = struct { text: []const u8, want: []const u8 };
    const cases = [_]Case{
        .{ .text = comptime ns("tools", "a<tools:tool_call>b"), .want = "lookup{\"q\":\"a<tools:tool_call>b\"};" },
        .{ .text = comptime ns("tools", "a<math:tool_call>b"), .want = "lookup{\"q\":\"a<math:tool_call>b\"};" },
        .{ .text = comptime ns("tools", "a</tools:tool_call>b"), .want = "lookup{\"q\":\"a</tools:tool_call>b\"};" },
        .{ .text = comptime ns("tools", "a<tools:tool_call>b</tools:tool_call>c"), .want = "lookup{\"q\":\"a<tools:tool_call>b</tools:tool_call>c\"};" },
        .{ .text = comptime ns("tools", "a\\\"<tools:tool_call>b"), .want = "lookup{\"q\":\"a\\\"<tools:tool_call>b\"};" },
        .{ .text = comptime ns("tools", "a\\\\<tools:tool_call>b"), .want = "lookup{\"q\":\"a\\\\<tools:tool_call>b\"};" },
        .{ .text = comptime ns("Tools", "a<TOOLS:tool_call>b"), .want = "lookup{\"q\":\"a<TOOLS:tool_call>b\"};" },
        .{ .text = comptime plain("a<tool_call>b"), .want = "lookup{\"q\":\"a<tool_call>b\"};" },
        .{ .text = comptime plain("a</tool_call>b"), .want = "lookup{\"q\":\"a</tool_call>b\"};" },
        .{ .text = comptime plain("a\\\"<tool_call>b"), .want = "lookup{\"q\":\"a\\\"<tool_call>b\"};" },
        .{ .text = comptime plain("a\\\\<tool_call>b"), .want = "lookup{\"q\":\"a\\\\<tool_call>b\"};" },
        .{ .text = comptime plain("a<tools:tool_call>b"), .want = "lookup{\"q\":\"a<tools:tool_call>b\"};" },
        .{ .text = comptime gemma("a<|tool_call>b"), .want = "lookup{\"q\":\"a<|tool_call>b\"};" },
        .{ .text = comptime gemma("a<tool_call|>b"), .want = "lookup{\"q\":\"a<tool_call|>b\"};" },
        .{ .text = comptime gemma("a<|tool_call>b<tool_call|>c"), .want = "lookup{\"q\":\"a<|tool_call>b<tool_call|>c\"};" },
        .{ .text = comptime gemma("a\"<|tool_call>b"), .want = "lookup{\"q\":\"a\\\"<|tool_call>b\"};" },
        .{ .text = comptime gemma("a\\<|tool_call>b"), .want = "lookup{\"q\":\"a\\\\<|tool_call>b\"};" },
    };
    for (cases) |c| {
        try t.expectEqualStrings(c.want, (try read(a, c.text)).calls);
        const after = try read(a, try std.mem.concat(a, u8, &.{ "Sure.\n", c.text }));
        try t.expectEqualStrings(c.want, after.calls);
        try t.expectEqualStrings("Sure.", after.content);
        // two calls, and one after an unclosed namespaced example
        const twice = try std.mem.concat(a, u8, &.{ c.text, "\n", c.text });
        try t.expectEqualStrings(try std.mem.concat(a, u8, &.{ c.want, c.want }), (try read(a, twice)).calls);
        const named = try std.mem.concat(a, u8, &.{ "Like <demo:tool_call> {} so.\n", c.text, comptime ns("math", "x") });
        try t.expectEqualStrings(try std.mem.concat(a, u8, &.{ c.want, x }), (try read(a, named)).calls);
    }
}

test "tool parse: an opener scan skips the strings its closer scan skipped" {
    var code: reply_code.Scanner = .{};
    const json_text = "{\"q\":\"a<tool_call>b\\\"<tool_call>\"}<tool_call>";
    try t.expectEqual(@as(?usize, json_text.len - 11), bounds.openedBefore(json_text, 0, json_text.len, "<tool_call>", true, .json, &code));
    code = .{};
    const gemma_text = "call:f{q:<|\"|>a<|tool_call>b<|\"|>}<|tool_call>";
    try t.expectEqual(@as(?usize, gemma_text.len - 12), bounds.openedBefore(gemma_text, 0, gemma_text.len, "<|tool_call>", false, .gemma, &code));
    code = .{};
    // a string still open at the closer is data up to it
    const open_text = "call:f{q:<|\"|>a<|tool_call>";
    try t.expectEqual(@as(?usize, null), bounds.openedBefore(open_text, 0, open_text.len, "<|tool_call>", false, .gemma, &code));
    code = .{};
    const ns_text = "{\"q\":\"a<x:tool_call>\\\\\"}<y:tool_call>";
    try t.expectEqual(@as(?usize, ns_text.len - 13), bounds.nsOpenedBefore(ns_text, 0, ns_text.len, &code));
    code = .{};
    // a payload that is not JSON reads no strings: its opener is one
    try t.expectEqual(@as(?usize, 3), bounds.nsOpenedBefore("q=\"<x:tool_call>\"", 0, 17, &code));
}

test "tool parse: every cut of a reply with quoted openers parses, and a whole call before the cut is kept" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const first = comptime ns("tools", "a<tools:tool_call>b");
    const texts = [_][]const u8{
        "The format is <demo:tool_call> {} followed by its end tag.\n" ++ first ++ "\n" ++ comptime gemma("a<|tool_call>b"),
        comptime plain("a\\\"<tool_call>b") ++ "\n" ++ first,
    };
    for (texts) |text| {
        const end = std.mem.indexOf(u8, text, "_call>\n").? + 6;
        for (0..text.len + 1) |cut| {
            const got = try read(a, text[0..cut]);
            if (cut >= end) try t.expect(std.mem.startsWith(u8, got.calls, "lookup{\"q\":\"a"));
            if (cut < text.len) try t.expect(std.mem.count(u8, got.calls, "lookup") <= 1);
        }
        try t.expectEqual(@as(usize, 2), std.mem.count(u8, (try read(a, text)).calls, "lookup"));
    }
}
