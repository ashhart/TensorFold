//! #11480: a closer inside a GLM or XML data span is its value's text, whole and streamed, in linear work.
const std = @import("std");
const json = @import("json");
const tool_parse = @import("tool_parse.zig");
const tool_json_close = @import("tool_json_close.zig");
const Streamer = @import("tool_stream.zig").Streamer;
const work = @import("tool_scan_work.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const t = std.testing;

const offered = "[{\"type\":\"function\",\"function\":{\"name\":\"write\",\"parameters\":{\"properties\":{\"content\":{\"type\":\"string\"}," ++
    "\"path\":{\"type\":\"string\"}}}}},{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"properties\":{\"q\":{\"type\":\"string\"}}}}}]";

const code = "def check_loss(text, start=\"<tool_call>\", end=\"</tool_call>\"):\n    return start in text and end in text\n";
const code_json = "def check_loss(text, start=\\\"<tool_call>\\\", end=\\\"</tool_call>\\\"):\\n    return start in text and end in text\\n";
/// The issue's reply, as GLM wrote it.
const issue = "<tool_call>write<arg_key>content</arg_key><arg_value>" ++ code ++
    "</arg_value><arg_key>path</arg_key><arg_value>src/loss.py</arg_value></tool_call>";
const issue_args = "{\"content\":\"" ++ code_json ++ "\",\"path\":\"src/loss.py\"}";
const literal = "<think>a</think> <tool_call>b</tool_call> c";
const literal_json = "{\"q\":\"<think>a</think> <tool_call>b</tool_call> c\"}";
/// The same reply in Qwen's XML.
const issue_xml = "<tool_call>\n<function=write>\n<parameter=content>\n" ++ code ++ "\n</parameter>\n<parameter=path>\nsrc/loss.py\n</parameter>\n</function>\n</tool_call>";

const Case = struct { text: []const u8, calls: []const [2][]const u8, content: []const u8 = "" };

/// Valid calls whose values hold a closer, an opener or a think tag: each is the value's text.
const valid = [_]Case{
    .{ .text = issue, .calls = &.{.{ "write", issue_args }} },
    .{ .text = issue_xml, .calls = &.{.{ "write", issue_args }} },
    .{ .text = "<tool_call>lookup<arg_key>q</arg_key><arg_value>a </tool_call> b</arg_value></tool_call>", .calls = &.{.{ "lookup", "{\"q\":\"a </tool_call> b\"}" }} },
    .{ .text = "<tool_call>lookup<arg_key>q</arg_key><arg_value>" ++ literal ++ "</arg_value></tool_call>", .calls = &.{.{ "lookup", literal_json }} },
    .{ .text = "<tool_call>\n<function=lookup>\n<parameter=q>\n" ++ literal ++ "\n</parameter>\n</function>\n</tool_call>", .calls = &.{.{ "lookup", literal_json }} },
    .{ .text = "Saving.<tool_call>lookup<arg_key>q</arg_key><arg_value></TOOL_CALL></arg_value></tool_call>" ++ issue, .calls = &.{ .{ "lookup", "{\"q\":\"</TOOL_CALL>\"}" }, .{ "write", issue_args } }, .content = "Saving." },
    .{ .text = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"</tool_call>\"}}</tool_call>", .calls = &.{.{ "lookup", "{\"q\":\"</tool_call>\"}" }} },
};

/// Values that never close: the first closer still ends the call, and the next call parses as before.
const malformed_glm = "<tool_call>lookup<arg_key>q</arg_key><arg_value>a</tool_call>\n";
const malformed_xml = "<tool_call>\n<function=lookup>\n<parameter=q>\na</tool_call>\n";
const next_glm = "<tool_call>lookup<arg_key>q</arg_key><arg_value>b</arg_value></tool_call>";
const next_xml = "<tool_call>\n<function=lookup>\n<parameter=q>\nb\n</parameter>\n</function>\n</tool_call>";
const kept_glm = malformed_glm[0 .. malformed_glm.len - 1]; // the content, its trailing blank stripped
const malformed = [_]Case{
    .{ .text = malformed_glm ++ next_glm, .calls = &.{.{ "lookup", "{\"q\":\"b\"}" }}, .content = kept_glm },
    .{ .text = malformed_xml ++ next_xml, .calls = &.{.{ "lookup", "{\"q\":\"b\"}" }}, .content = malformed_xml[0 .. malformed_xml.len - 1] },
    .{ .text = malformed_glm ++ next_xml, .calls = &.{.{ "lookup", "{\"q\":\"b\"}" }}, .content = kept_glm },
    .{ .text = malformed_glm ++ "then <tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"b\"}}</tool_call>", .calls = &.{.{ "lookup", "{\"q\":\"b\"}" }}, .content = malformed_glm ++ "then" },
    .{ .text = malformed_glm ++ "</arg_value> later", .calls = &.{}, .content = malformed_glm ++ "</arg_value> later" },
};

fn tools(a: Allocator) ![]const Value {
    return (try json.parse(a, offered)).ok.array;
}

fn expectCalls(want: []const [2][]const u8, got: ?[]const Value) !void {
    const calls = got orelse &.{};
    try t.expectEqual(want.len, calls.len);
    for (want, calls) |w, c| {
        try t.expectEqualStrings(w[0], c.get("function").?.strField("name").?);
        try t.expectEqualStrings(w[1], c.get("function").?.strField("arguments").?);
    }
}

test "a closer, opener or think tag inside a GLM or XML value is its text, and a value that never closes is not" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (valid ++ malformed) |case| {
        const r = try tool_parse.parse(a, case.text, try tools(a), null);
        try expectCalls(case.calls, r.calls);
        try t.expectEqualStrings(case.content, r.content);
    }
}

/// The deltas a stream sends, assembled per call: fed `text[0..from]`, then a byte at a time, then its finish.
fn streamed(a: Allocator, text: []const u8, from: usize) ![]const [2][]const u8 {
    var s = try Streamer.init(a, try tools(a));
    var out: std.ArrayList(Value) = .empty;
    if (from > 0) try s.feed(text[0..from], &out);
    for (from + 1..text.len + 1) |n| try s.feed(text[0..n], &out);
    try s.finish(text, &out);
    var calls: std.ArrayList([2][]const u8) = .empty;
    for (out.items) |delta| for (delta.get("tool_calls").?.array) |one| {
        const index: usize = @intCast(one.get("index").?.int64().?);
        const f = one.get("function").?;
        if (index == calls.items.len) try calls.append(a, .{ f.strField("name").?, "" });
        const args = &calls.items[index][1];
        args.* = try std.mem.concat(a, u8, &.{ args.*, f.strField("arguments") orelse "" });
    };
    return calls.items;
}

test "a stream fed a byte at a time, or the whole reply at once, sends the calls of the whole reply" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (valid) |case| for ([_]usize{ 0, case.text.len }) |from| {
        const got = try streamed(a, case.text, from);
        try t.expectEqual(case.calls.len, got.len);
        for (case.calls, got) |w, g| {
            try t.expectEqualStrings(w[0], g[0]);
            try t.expectEqualStrings(w[1], g[1]);
        }
    };
}

test "a stream ends an XML value that never closes at its stray closer, and the next call streams whole" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const next_json = "then <tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"b\"}}</tool_call>";
    for ([_][]const u8{ next_xml, next_glm, next_json, "then prose" }) |next| {
        const text = try std.mem.concat(a, u8, &.{ malformed_xml, next });
        const whole = (try tool_parse.parse(a, text, try tools(a), null)).calls orelse &.{};
        for ([_]usize{ 0, text.len }) |from| {
            // its header went out as written, so the call the stray closer ended comes first, closed there
            const got = try streamed(a, text, from);
            try t.expectEqual(whole.len + 1, got.len);
            try t.expectEqualStrings("{\"q\":\"a\"}", got[0][1]);
            for (whole, got[1..]) |w, g| {
                try t.expectEqualStrings(w.get("function").?.strField("name").?, g[0]);
                try t.expectEqualStrings(w.get("function").?.strField("arguments").?, g[1]);
            }
        }
    }
}

test "the closer, whole or fed a byte at a time, skips a closed span's closers and takes an open span's first" {
    const cases = [_]struct { text: []const u8, want: ?usize }{
        .{ .text = issue["<tool_call>".len..], .want = issue.len - "<tool_call></tool_call>".len },
        .{ .text = "lookup<arg_key>q</arg_key><arg_value>a </tool_call> b</arg_value></tool_call>", .want = 65 },
        .{ .text = "<function=f><parameter=q></tool_call></parameter></function></tool_call>", .want = 60 },
        .{ .text = "f<arg_key></tool_call></arg_key><arg_value>v</arg_value></tool_call>", .want = 56 },
        .{ .text = "f<arg_value>a</tool_call>x</tool_call><arg_key>", .want = 13 },
        .{ .text = "f<arg_value>a</tool_call>x</tool_call>", .want = 13 },
        .{ .text = "<parameter=a b></tool_call>", .want = 15 },
        .{ .text = "<parameter=></tool_call>", .want = 12 },
        .{ .text = "f<arg_value>a", .want = null },
    };
    for (cases) |case| {
        try t.expectEqual(case.want, tool_json_close.find(case.text, 0));
        var c: tool_json_close.Closer = .{ .at = 0 };
        var got: ?usize = null;
        for (1..case.text.len + 1) |n| {
            got = c.next(case.text[0..n], n == case.text.len);
            if (got != null) break;
        }
        try t.expectEqual(case.want, got);
    }
}

/// `n` calls whose values hold `fill` bytes of literal markup, then a value that never closes and a good call.
fn manyCalls(a: Allocator, n: usize, fill: usize) ![]const u8 {
    var value: std.ArrayList(u8) = .empty;
    while (value.items.len < fill) try value.appendSlice(a, "a </tool_call> <tool_call> <think> </arg_ < b ");
    var r: std.ArrayList(u8) = .empty;
    for (0..n) |_| try r.print(a, "<tool_call>lookup<arg_key>q</arg_key><arg_value>{s}</arg_value></tool_call>\n", .{value.items});
    try r.appendSlice(a, malformed_glm ++ next_glm);
    return r.items;
}

/// The searched bytes of a whole parse, and of a stream fed `text` a byte at a time that sends all `n` calls.
fn scanned(a: Allocator, text: []const u8, n: usize) ![2]usize {
    work.reset();
    const r = try tool_parse.parse(a, text, try tools(a), null);
    try t.expectEqualStrings(kept_glm, r.content);
    try t.expectEqual(n, r.calls.?.len);
    const whole = work.total();
    work.reset();
    const got = try streamed(a, text, 0);
    try t.expectEqual(n, got.len);
    try t.expectEqualStrings(r.calls.?[n - 1].get("function").?.strField("arguments").?, got[n - 1][1]);
    return .{ whole, work.total() };
}

test "long values full of closers, and many such calls, are searched in linear work, whole and a byte at a time" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // 8x the value's bytes, then 8x the calls: near 8x the work, not 64x
    for ([_][2][2]usize{ .{ .{ 1, 4096 }, .{ 1, 32768 } }, .{ .{ 64, 64 }, .{ 512, 64 } } }) |sizes| {
        var bytes: [2][2]usize = undefined;
        var timed: Timed = undefined;
        for (sizes, &bytes, &timed.texts) |size, *b, *text| {
            text.* = try manyCalls(a, size[0], size[1]);
            b.* = try scanned(a, text.*, size[0] + 1);
        }
        for (0..2) |k| {
            try t.expect(bytes[1][k] <= 16 * bytes[0][k]);
            for (bytes, timed.texts) |b, text| try t.expect(b[k] <= 32 * text.len);
        }
        // the bytes the counter does not see: within 24x the time (or 20 ms) for the bigger reply
        const f = try @import("linear_time.zig").fastest(3, &timed, Timed.run);
        try t.expect(f.ns[1] <= 20 * std.time.ns_per_ms or f.work[1] <= 24 * f.work[0]);
    }
}

/// Two replies, the second 8x the first, each streamed a byte at a time.
const Timed = struct {
    texts: [2][]const u8,
    fn run(timed: *const Timed, i: usize) anyerror!void {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        _ = try streamed(arena.allocator(), timed.texts[i], 0);
    }
};

/// Two replies whose XML parameter names are 1 KiB and 8 KiB, each streamed a byte at a time.
const Named = struct {
    texts: [2][]const u8,
    fn run(named: *const Named, i: usize) anyerror!void {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        try t.expectEqual(@as(usize, 1), (try streamed(arena.allocator(), named.texts[i], 0)).len);
    }
};

test "a long XML parameter name fed a byte at a time is read in linear time" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var named: Named = undefined;
    for (&named.texts, [_]usize{ 1024, 8192 }) |*text, n| {
        const name = try a.alloc(u8, n);
        @memset(name, 'q');
        text.* = try std.mem.concat(a, u8, &.{ "<tool_call><function=lookup><parameter=", name, ">a </tool_call> b</parameter></function></tool_call>" });
    }
    // 8x the name: under 16x the CPU time, where a rescan from the name's start on every byte took near 56x
    const f = try @import("linear_time.zig").fastest(5, &named, Named.run);
    try t.expect(f.work[1] < 16 * f.work[0]);
}
