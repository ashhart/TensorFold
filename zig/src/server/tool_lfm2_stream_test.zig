//! LFM2 tool calls while they stream: each call of a list is sent as it ends.
const std = @import("std");
const json = @import("json");
const tool_lfm2 = @import("tool_lfm2.zig");
const tool_parse = @import("tool_parse.zig");
const tool_stream = @import("tool_stream.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const open = tool_lfm2.open;
const close = tool_lfm2.close;
const dsml = tool_lfm2.dsml;

const test_tools =
    \\[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"},"filters":{"type":"object"}}}}},
    \\ {"type":"function","function":{"name":"web-search","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]
;

/// The names a stream has sent once `reply[0..n]` has arrived, and the arguments sent for each so far.
fn sentBy(a: Allocator, reply: []const u8, n: usize, tools: []const Value) ![]const []const u8 {
    var s = try tool_stream.Streamer.init(a, tools);
    var deltas: std.ArrayList(Value) = .empty;
    try s.feed(try dsml(a, reply[0..n], tools, false), &deltas);
    var out: std.ArrayList([]const u8) = .empty;
    for (deltas.items) |d| for (d.get("tool_calls").?.array) |one| {
        const f = one.get("function").?;
        if (f.get("name")) |name| try out.append(a, name.string) else out.items[out.items.len - 1] = try std.mem.concat(a, u8, &.{ out.items[out.items.len - 1], f.get("arguments").?.string });
    };
    return out.items;
}

test "tool_lfm2: each call of a list is sent as soon as it ends, in either spelling" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, test_tools)).ok.array;
    const python = "Go. " ++ open ++ "[lookup(query=\"fast\", limit=4), web-search(q=\"a)b\"), lookup()]" ++ close;
    const first = std.mem.indexOf(u8, python, "4)").? + 2;
    const second = std.mem.indexOf(u8, python, "b\")").? + 3;
    try std.testing.expectEqual(@as(usize, 0), (try sentBy(a, python, first - 1, tools)).len);
    try std.testing.expectEqual(@as(usize, 1), (try sentBy(a, python, first, tools)).len);
    try std.testing.expectEqual(@as(usize, 1), (try sentBy(a, python, second - 1, tools)).len);
    const two = try sentBy(a, python, second, tools);
    try std.testing.expectEqual(@as(usize, 2), two.len);
    // a call is sent with its arguments whole
    try std.testing.expectEqualStrings("lookup{\"query\":\"fast\",\"limit\":4}", two[0]);
    try std.testing.expectEqualStrings("web-search{\"q\":\"a)b\"}", two[1]);
    const listed = "[{\"name\":\"lookup\",\"arguments\":{\"limit\":\"4\"}}, {\"name\":\"web-search\",\"arguments\":{\"q\":\"{x}\"}}]";
    const json_reply = open ++ listed ++ close;
    const done = std.mem.indexOf(u8, json_reply, "}}").? + 2;
    try std.testing.expectEqual(@as(usize, 0), (try sentBy(a, json_reply, done - 1, tools)).len);
    const one = try sentBy(a, json_reply, done, tools);
    try std.testing.expectEqual(@as(usize, 1), one.len);
    try std.testing.expectEqualStrings("lookup{\"limit\":4}", one[0]);
    // the closed block streams as the same calls it was while open
    try std.testing.expectEqual(@as(usize, 2), (try sentBy(a, json_reply, json_reply.len, tools)).len);
}

test "tool_lfm2: a block that is not a list of calls shows no markup, and streams no call when its first is bad" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, test_tools)).ok.array;
    const bodies = [_][]const u8{
        "[other(), lookup(query=\"x\")]", // the first tool was not offered
        "[lookup(limit=4, \"x\"), lookup()]",
        "[{\"name\":\"other\"}, {\"name\":\"lookup\"}]",
        "[\x0b{\"name\":\"lookup\"}]",
        "[lookup(query=\"a\u{ff5c}DSML\u{ff5c}\"), lookup()]", // markup of the envelope's own
    };
    inline for (bodies) |body| {
        const reply = "Hi " ++ open ++ body ++ close;
        for (1..reply.len + 1) |n| try std.testing.expectEqual(@as(usize, 0), (try sentBy(a, reply, n, tools)).len);
        try std.testing.expectEqualStrings(reply, try dsml(a, reply, tools, true));
        const r = try tool_parse.parse(a, try dsml(a, reply, tools, true), tools, null);
        try std.testing.expect(r.calls == null);
    }
}

test "tool_lfm2: what follows a sent call and is not a call is dropped from the stream, and the whole reply stays text" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, test_tools)).ok.array;
    const bodies = [_][]const u8{ "[lookup(query=\"x\"), other()] ok", "[lookup(query=\"x\")] trailing", "[lookup(query=\"x\"), lookup(1 2)]" };
    inline for (bodies) |body| {
        const reply = "Hi " ++ open ++ body ++ close ++ " after";
        var last: []const u8 = "";
        for (std.mem.indexOf(u8, reply, ")").? + 1..reply.len + 1) |n| {
            const seen = try dsml(a, reply[0..n], tools, false);
            try std.testing.expect(std.mem.indexOf(u8, seen, "other") == null and std.mem.indexOf(u8, seen, "trailing") == null);
            try std.testing.expect(std.mem.startsWith(u8, seen, last)); // the stream's parser only ever meets an extension
            try std.testing.expectEqual(@as(usize, 1), (try sentBy(a, reply, n, tools)).len);
            last = seen;
        }
        try std.testing.expectEqualStrings(reply, try dsml(a, reply, tools, true));
    }
}

test "tool_lfm2: a nearer opener owns the closer, so a junk opener ahead of it loses nothing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, test_tools)).ok.array;
    const reply = "Go " ++ open ++ "oops " ++ open ++ "[lookup(query=\"x\")]" ++ close;
    const parsed = try tool_parse.parse(a, try dsml(a, reply, tools, true), tools, null);
    try std.testing.expectEqual(@as(usize, 1), parsed.calls.?.len);
    try std.testing.expectEqualStrings("lookup", parsed.calls.?[0].get("function").?.get("name").?.string);
    // the stream meets the nearer call whole as well
    const sent = try sentBy(a, reply, reply.len, tools);
    try std.testing.expectEqual(@as(usize, 1), sent.len);
    try std.testing.expectEqualStrings("lookup{\"query\":\"x\"}", sent[0]);
}

test "tool_lfm2: triple-quoted strings protect quotes, brackets, parens, commas, and closer tags while streaming" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, test_tools)).ok.array;
    const body1 = "[lookup(query=\"\"\"say \"hi\") [1, (2)], " ++ close ++ " bye\"\"\", limit=3), web-search(q='''it's ), [ok] ''')]";
    const want1 = [_][]const u8{
        "lookup{\"query\":\"say \\\"hi\\\") [1, (2)], " ++ close ++ " bye\",\"limit\":3}",
        "web-search{\"q\":\"it's ), [ok] \"}",
    };
    const body2 = "[lookup(query=r\"\"\"raw \\\"quoted\\\") [a, b]\"\"\")]";
    const want2 = [_][]const u8{
        "lookup{\"query\":\"raw \\\\\\\"quoted\\\\\\\") [a, b]\"}",
    };
    const body3 = "[lookup(query=\"\"\"one \" " ++ close ++ " tail\"\"\", limit=5)]";
    const want3 = [_][]const u8{
        "lookup{\"query\":\"one \\\" " ++ close ++ " tail\",\"limit\":5}",
    };
    const cases = [_]struct { body: []const u8, want: []const []const u8 }{
        .{ .body = body1, .want = &want1 },
        .{ .body = body2, .want = &want2 },
        .{ .body = body3, .want = &want3 },
    };
    for (cases) |c| {
        const reply = try std.mem.concat(a, u8, &.{ "Ok. ", open, c.body, close });
        const r = try tool_parse.parse(a, try dsml(a, reply, tools, true), tools, null);
        try std.testing.expectEqualStrings("Ok.", r.content);
        try std.testing.expectEqual(c.want.len, r.calls.?.len);
        for (c.want, r.calls.?) |w, call| {
            const f = call.get("function").?;
            const got = try std.mem.concat(a, u8, &.{ f.get("name").?.string, f.get("arguments").?.string });
            try std.testing.expectEqualStrings(w, got);
        }
        // Byte-by-byte streaming must never drop calls or leak inner closer tags.
        var st = try tool_stream.Streamer.init(a, tools);
        var out: std.ArrayList([]const u8) = .empty;
        for (1..reply.len + 1) |n| {
            var deltas: std.ArrayList(Value) = .empty;
            try st.feed(try dsml(a, reply[0..n], tools, n == reply.len), &deltas);
            for (deltas.items) |d| if (d.get("tool_calls")) |tc| for (tc.array) |one| {
                const f = one.get("function").?;
                if (f.get("name")) |name| try out.append(a, name.string) else out.items[out.items.len - 1] = try std.mem.concat(a, u8, &.{ out.items[out.items.len - 1], f.get("arguments").?.string });
            };
        }
        try std.testing.expectEqual(c.want.len, out.items.len);
        for (c.want, out.items) |w, g| try std.testing.expectEqualStrings(w, g);
    }
}

test "tool_lfm2: three independent 22-hop $ref chains accept valid calls and enforce intermediate siblings in both decoders" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var src: std.ArrayList(u8) = .empty;
    try src.appendSlice(a, "[{\"type\":\"function\",\"function\":{\"name\":\"run\",\"parameters\":{\"$defs\":{");
    for (0..22) |i| {
        if (i > 0) try src.append(a, ',');
        try src.print(a, "\"A{d}\":{{\"$ref\":\"#/$defs/A{d}\"}}", .{ i, i + 1 });
    }
    try src.appendSlice(a, ",\"A22\":{\"type\":\"object\",\"properties\":{\"second\":{\"$ref\":\"#/$defs/B0\"}},\"required\":[\"second\"]}");
    for (0..22) |i| {
        try src.print(a, ",\"B{d}\":{{\"$ref\":\"#/$defs/B{d}\"}}", .{ i, i + 1 });
    }
    try src.appendSlice(a, ",\"B22\":{\"type\":\"object\",\"properties\":{\"third\":{\"$ref\":\"#/$defs/C0\"}},\"required\":[\"third\"]}");
    for (0..22) |i| {
        if (i == 11) {
            try src.print(a, ",\"C{d}\":{{\"$ref\":\"#/$defs/C{d}\",\"minimum\":5}}", .{ i, i + 1 });
        } else {
            try src.print(a, ",\"C{d}\":{{\"$ref\":\"#/$defs/C{d}\"}}", .{ i, i + 1 });
        }
    }
    try src.appendSlice(a, ",\"C22\":{\"type\":\"integer\"}},\"type\":\"object\",\"properties\":{\"first\":{\"$ref\":\"#/$defs/A0\"}},\"required\":[\"first\"]}}}]");
    const tools = (try json.parse(a, src.items)).ok.array;

    const py_ok = open ++ "[run(first={\"second\":{\"third\":7}})]" ++ close;
    const py_bad = open ++ "[run(first={\"second\":{\"third\":4}})]" ++ close;
    const js_ok = open ++ "[{\"name\":\"run\",\"arguments\":{\"first\":{\"second\":{\"third\":7}}}}]" ++ close;
    const js_bad = open ++ "[{\"name\":\"run\",\"arguments\":{\"first\":{\"second\":{\"third\":4}}}}]" ++ close;

    const r_py_ok = try tool_parse.parse(a, try dsml(a, py_ok, tools, true), tools, null);
    try std.testing.expect(r_py_ok.calls != null and r_py_ok.calls.?.len == 1);
    const r_js_ok = try tool_parse.parse(a, try dsml(a, js_ok, tools, true), tools, null);
    try std.testing.expect(r_js_ok.calls != null and r_js_ok.calls.?.len == 1);

    const r_py_bad = try tool_parse.parse(a, try dsml(a, py_bad, tools, true), tools, null);
    try std.testing.expect(r_py_bad.calls == null);
    const r_js_bad = try tool_parse.parse(a, try dsml(a, js_bad, tools, true), tools, null);
    try std.testing.expect(r_js_bad.calls == null);
}
