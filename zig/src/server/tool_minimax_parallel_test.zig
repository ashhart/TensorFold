//! MiniMax-M3's parallel calls, a line each as its template writes them: a stream sends the whole reply's calls.
const std = @import("std");
const json = @import("json");
const tool_ernie = @import("tool_ernie.zig");
const tool_lfm2 = @import("tool_lfm2.zig");
const tool_minimax = @import("tool_minimax.zig");
const tool_parse = @import("tool_parse.zig");
const tool_stream = @import("tool_stream.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const expectEqualStrings = std.testing.expectEqualStrings;
const ns = tool_minimax.ns;
const open = tool_minimax.open;
const close = tool_minimax.close;

const tools_text =
    \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
    \\"city":{"type":"string"},"days":{"type":"integer"},"temp":{"type":"number"},"tags":{"type":"array","items":{"type":"string"}},
    \\"opts":{"type":"object","properties":{"unit":{"type":"string"}}}}}}},
    \\{"type":"custom","custom":{"name":"run"}}]
;

/// One argument, as the template writes a scalar's or JSON text's.
fn arg(comptime key: []const u8, comptime value: []const u8) []const u8 {
    return ns ++ "<" ++ key ++ ">" ++ value ++ ns ++ "</" ++ key ++ ">";
}

/// One call, without the newline the template puts after it.
fn call(comptime name: []const u8, comptime args: []const u8) []const u8 {
    return ns ++ "<invoke name=\"" ++ name ++ "\">" ++ args ++ ns ++ "</invoke>";
}

const paris = call("get_weather", arg("city", "Paris") ++ arg("days", "3"));
const london = call("get_weather", arg("city", "London"));
const paris_line = "get_weather({\"city\":\"Paris\",\"days\":3})\n";
const london_line = "get_weather({\"city\":\"London\"})\n";
const oslo_block = open ++ "\n" ++ call("get_weather", arg("city", "Oslo")) ++ "\n" ++ close;
const oslo_line = "get_weather({\"city\":\"Oslo\"})\n";
const rome_line = "get_weather({\"city\":\"Rome\"})\n";
const items = "\n" ++ arg("item", "a\n") ++ "\n" ++ arg("item", "b") ++ "\n";

/// The reply as the non-streaming route parses it.
fn parsed(a: Allocator, text: []const u8, tools: []const Value) !tool_parse.Parsed {
    return tool_parse.parse(a, try tool_lfm2.dsml(a, try tool_minimax.dsml(a, text, tools), tools, true), tools, null);
}

/// Calls, one `name(arguments)` a line.
fn lines(a: Allocator, calls: ?[]const Value) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (calls orelse &.{}) |c| {
        const f = c.get("function").?;
        try out.print(a, "{s}({s})\n", .{ f.strField("name").?, f.strField("arguments").? });
    }
    return out.items;
}

/// The finished reply's calls.
fn whole(a: Allocator, text: []const u8, tools: []const Value) ![]const u8 {
    return lines(a, (try parsed(a, text, tools)).calls);
}

/// The calls of a reply max_tokens cut after `text`, as the non-streaming route finds them.
fn wholeCut(a: Allocator, text: []const u8, tools: []const Value) ![]const u8 {
    const seen = try tool_minimax.dsml(a, text, tools);
    return lines(a, (try tool_stream.cutCalls(a, seen, tools)) orelse (try tool_parse.parse(a, seen, tools, null)).calls);
}

/// How a stream is fed: raw text, as the chat route feeds it or a reply max_tokens cut, or as it feeds ERNIE's.
const Feed = enum { raw, route, cut, ernie };

/// The calls a stream sends as `text` arrives `step` bytes at a time.
fn streamed(a: Allocator, text: []const u8, tools: []const Value, step: usize, how: Feed) ![]const u8 {
    var s = try tool_stream.Streamer.init(a, tools);
    var rewriter: tool_minimax.Rewriter = .{};
    var deltas: std.ArrayList(Value) = .empty;
    var n: usize = 0;
    while (n < text.len) {
        n = @min(text.len, n + step);
        const seen = switch (how) {
            .raw => text[0..n],
            .route, .cut => try rewriter.dsml(a, text[0..n], tools),
            .ernie => try tool_ernie.dsml(a, text[0..n], tools, n == text.len),
        };
        if (n < text.len) try s.feed(seen, &deltas) else if (how == .cut) try s.finishCut(seen, &deltas) else try s.finish(seen, &deltas);
    }
    var out: std.ArrayList(u8) = .empty;
    var calls: i64 = 0;
    for (deltas.items) |delta| for (delta.get("tool_calls").?.array) |one| {
        const f = one.get("function").?;
        if (one.get("id") != null) {
            if (calls > 0) try out.appendSlice(a, ")\n");
            try out.print(a, "{s}(", .{f.strField("name").?});
            calls += 1;
        }
        try std.testing.expectEqual(calls - 1, one.get("index").?.int64().?);
        try out.appendSlice(a, f.strField("arguments") orelse "");
    };
    if (calls > 0) try out.appendSlice(a, ")\n");
    return out.items;
}

/// The finished reply makes `calls`, and a stream of it sends the same ones at every split.
fn expectCalls(a: Allocator, tools: []const Value, text: []const u8, calls: []const u8) !void {
    try expectEqualStrings(calls, try whole(a, text, tools));
    for ([_]usize{ 1, 2, 7, 64, text.len }) |step| for ([_]Feed{ .raw, .route }) |how| {
        expectEqualStrings(calls, try streamed(a, text, tools, step, how)) catch |e| {
            std.debug.print("{d} bytes at a time, fed as {t}, reply: {s}\n", .{ step, how, text });
            return e;
        };
    };
}

test "MiniMax parallel: calls a newline apart all arrive, whole and at every split, whatever spaces them" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, tools_text)).ok.array;
    for ([_][]const u8{ "\n", "", "\n\n", "\r\n", " \n\t  " }) |gap| {
        const block = try std.mem.concat(a, u8, &.{ open, gap, paris, gap, london, gap, close });
        try expectCalls(a, tools, block, paris_line ++ london_line);
        const blocks = try std.mem.concat(a, u8, &.{ open, gap, london, gap, close, gap, open, gap, paris, gap, london, gap, close });
        try expectCalls(a, tools, blocks, london_line ++ paris_line ++ london_line);
        const around = try std.mem.concat(a, u8, &.{ "Both.\n\n", block, "\nDone." });
        try expectCalls(a, tools, around, paris_line ++ london_line);
        // the block takes its own newlines with it, and leaves the prose's
        try expectEqualStrings("Both.\n\n\nDone.", (try parsed(a, around, tools)).content);
    }
}

test "MiniMax parallel: newlines inside a string stay, and those around a number or an item do not" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, tools_text)).ok.array;
    const cases = [_][2][]const u8{
        .{ comptime arg("city", "\n  Paris\nFrance\n"), "{\"city\":\"\\n  Paris\\nFrance\\n\"}" },
        .{ comptime arg("city", "Paris") ++ "\n" ++ arg("days", "\n3\n") ++ "\n", "{\"city\":\"Paris\",\"days\":3}" },
        .{ comptime arg("tags", items), "{\"tags\":[\"a\\n\",\"b\"]}" },
        .{ comptime arg("opts", "\n" ++ arg("unit", "C") ++ "\n"), "{\"opts\":{\"unit\":\"C\"}}" },
        .{ comptime arg("opts", "\n{\"unit\": \"\\u0041\\n\"}\n"), "{\"opts\":{\"unit\":\"A\\n\"}}" },
        .{ "", "{}" },
    };
    for (cases) |c| {
        const first = try std.mem.concat(a, u8, &.{ ns, "<invoke name=\"get_weather\">", c[0], ns, "</invoke>\n" });
        const text = try std.mem.concat(a, u8, &.{ open, "\n", first, london, "\n", close });
        try expectCalls(a, tools, text, try std.mem.concat(a, u8, &.{ "get_weather(", c[1], ")\n", london_line }));
    }
}

/// Values a JSON or DSML reader could trip on: each must come back as the bytes the model wrote.
const hostile = [_][2][]const u8{
    .{ "city", "C:\\new\\table\\" },
    .{ "city", "\\" },
    .{ "city", "\\u12" },
    .{ "city", "\\ud800" },
    .{ "city", "\\x41\\q" },
    .{ "city", "say \"hi\"\\" },
    .{ "city", "a\x00b\x01c\x1f\x7f" },
    .{ "city", "\r\n\\r\\n\r" },
    .{ "city", "</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}invoke></\u{ff5c}DSML\u{ff5c}tool_calls>" },
    .{ "city", "<\u{ff5c}DSML\u{ff5c}tool_calls>\n<\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\">" },
    .{ "city", "]<]minimax[>" },
    .{ "city", ns ++ "</" },
    .{ "city", ns ++ "</invoke>\n" ++ close },
    .{ "city", "</tool_call>\n<tool_call>" },
    .{ "opts", "{\"unit\": \"\\q\"}" }, // not JSON, so its text
    .{ "opts", "{\"unit\": \"\\u12\"}" },
    .{ "opts", "{\"unit\": \"C\\\"}" },
    .{ "opts", "{\"unit\": \"a\nb\"}" },
    .{ "tags", "[\"a\", \"\\x41\"]" },
    .{ "days", "3\\" },
};

test "MiniMax parallel: a broken escape in one call's value changes neither the value nor the call on the next line" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, tools_text)).ok.array;
    for (hostile) |h| {
        const first = try std.mem.concat(a, u8, &.{ ns, "<invoke name=\"get_weather\">", ns, "<", h[0], ">", h[1], ns, "</", h[0], ">", ns, "</invoke>" });
        const calls = try whole(a, try std.mem.concat(a, u8, &.{ open, "\n", first, "\n", close }), tools);
        // read back by the standard library's strict parser, not the one that wrote it
        const args = try std.json.parseFromSliceLeaky(std.json.Value, a, calls["get_weather(".len .. calls.len - ")\n".len], .{});
        try std.testing.expectEqual(@as(usize, 1), args.object.count());
        try expectEqualStrings(h[1], args.object.get(h[0]).?.string);
        const text = try std.mem.concat(a, u8, &.{ open, "\n", london, "\n", first, "\n", london, "\n", close });
        try expectCalls(a, tools, text, try std.mem.concat(a, u8, &.{ london_line, calls, london_line }));
    }
}

const refused = [_][]const u8{
    london ++ "\n" ++ call("get_forecast", arg("city", "Rome")), // a tool the request did not offer
    call("get_forecast", arg("city", "Rome")) ++ "\n" ++ london,
    paris ++ "\n" ++ london ++ "\n" ++ call("get_forecast", ""),
    london ++ "\n" ++ call("run", arg("input", "ls")), // a custom tool takes text, not named arguments
    london ++ "\n" ++ call("get_weather", arg("temp", "1e999")), // a number JSON cannot hold
};

test "MiniMax parallel: a block refused for one call sends none of them, and the blocks beside it send theirs" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, tools_text)).ok.array;
    for (refused) |calls| {
        const block = try std.mem.concat(a, u8, &.{ open, "\n", calls, "\n", close });
        try expectCalls(a, tools, block, "");
        try expectCalls(a, tools, try std.mem.concat(a, u8, &.{ oslo_block, "\n", block }), oslo_line);
        try expectCalls(a, tools, try std.mem.concat(a, u8, &.{ block, "\n", oslo_block, "\n", block, oslo_block }), oslo_line ++ oslo_line);
    }
}

test "MiniMax parallel: a refused block's text holds no mark of how the server tells it from DeepSeek's own" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, tools_text)).ok.array;
    const kept = "Hi.\n<\u{ff5c}DSML\u{ff5c}tool_calls>\n" ++
        "<\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\"><\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"false\">" ++
        "\"London\"</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}invoke>\n" ++
        "<\u{ff5c}DSML\u{ff5c}invoke name=\"get_forecast\"><\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"false\">" ++
        "\"Rome\"</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}invoke>\n</\u{ff5c}DSML\u{ff5c}tool_calls>";
    try expectEqualStrings(kept, (try parsed(a, "Hi.\n" ++ open ++ "\n" ++ refused[0] ++ "\n" ++ close, tools)).content);
}

test "MiniMax parallel: an ERNIE block, which the server rewrites the same way, sends no refused block's call either" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, tools_text)).ok.array;
    const good = "<invoke name=\"get_weather\"><parameter name=\"city\">Oslo</parameter></invoke>\n";
    const block = "<tool_call>\n" ++ good ++ good ++ "</tool_call>\n";
    const bad = "<tool_call>\n" ++ good ++ "<invoke name=\"get_forecast\"></invoke>\n</tool_call>\n";
    for ([_][2][]const u8{ .{ block, oslo_line ++ oslo_line }, .{ bad, "" }, .{ bad ++ block, oslo_line ++ oslo_line } }) |c| {
        const seen = try tool_ernie.dsml(a, c[0], tools, true);
        try expectEqualStrings(c[1], try lines(a, (try tool_parse.parse(a, seen, tools, null)).calls));
        for ([_]usize{ 1, 7, c[0].len }) |step| try expectEqualStrings(c[1], try streamed(a, c[0], tools, step, .ernie));
    }
}

test "MiniMax parallel: an argument written twice is sent once, with the value the finished reply keeps" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, tools_text)).ok.array;
    const twice = comptime call("get_weather", arg("city", "Paris") ++ arg("days", "3") ++ arg("city", "Rome"));
    try expectCalls(a, tools, open ++ "\n" ++ twice ++ "\n" ++ london ++ "\n" ++ close, "get_weather({\"city\":\"Rome\",\"days\":3})\n" ++ london_line);
}

/// Calls another format opens and max_tokens cuts in their value, and what a stream sends of them.
const cut_calls = [_][2][]const u8{
    .{ "<tool_call>\n<function=get_weather>\n<parameter=city>\nLondon is lar", "get_weather({\"city\":\"London is lar)\n" },
    .{ native_open ++ "get_weather\">\n" ++ native_city ++ "London is lar", "get_weather({\"city\":\"London is lar)\n" },
    .{ "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"London is lar", "get_weather({\"city\": \"London is lar)\n" },
};
const native_open = "<\u{ff5c}DSML\u{ff5c}tool_calls>\n<\u{ff5c}DSML\u{ff5c}invoke name=\"";
const native_city = "<\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"true\">";

test "MiniMax parallel: a reply max_tokens cuts in a later call keeps none of a refused block's, whole or streamed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, tools_text)).ok.array;
    const twice = comptime call("get_weather", arg("city", "Paris") ++ arg("city", "Oslo"));
    for (cut_calls) |c| for (refused ++ [_][]const u8{twice}) |calls| {
        const block = try std.mem.concat(a, u8, &.{ oslo_block, "\n", open, "\n", calls, "\n", close, "\n", c[0] });
        const want = try std.mem.concat(a, u8, &.{ oslo_line, if (std.mem.eql(u8, calls, twice)) oslo_line else "", c[1] });
        try expectEqualStrings(want, try wholeCut(a, block, tools));
        for ([_]usize{ 1, 7, block.len }) |step| try expectEqualStrings(want, try streamed(a, block, tools, step, .cut));
    };
}

test "MiniMax parallel: a reply cut at any byte keeps the calls its stream sent" {
    const reply = oslo_block ++ "\n" ++ open ++ "\n" ++ refused[0] ++ "\n" ++ close ++ "\n" ++ open ++ "\n" ++ paris ++ "\n" ++ london ++ "\n" ++ close ++ cut_calls[0][0];
    for (0..reply.len + 1) |end| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const tools = (try json.parse(a, tools_text)).ok.array;
        const want = try wholeCut(a, reply[0..end], tools);
        for ([_]usize{ 64, reply.len }) |step| expectEqualStrings(want, try streamed(a, reply[0..end], tools, step, .cut)) catch |e| {
            std.debug.print("cut at {d}, {d} bytes at a time\n", .{ end, step });
            return e;
        };
    }
}

test "MiniMax parallel: a DSML block the model writes itself still streams as it arrives after a MiniMax block" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, tools_text)).ok.array;
    // its second tool was not offered: a stream has sent its first call by then, however the text arrives
    const native = native_open ++ "get_weather\">\n" ++ native_city ++ "Rome</\u{ff5c}DSML\u{ff5c}parameter>\n</\u{ff5c}DSML\u{ff5c}invoke>\n" ++
        "<\u{ff5c}DSML\u{ff5c}invoke name=\"get_forecast\">\n</\u{ff5c}DSML\u{ff5c}invoke>\n</\u{ff5c}DSML\u{ff5c}tool_calls>\n";
    const cut = native ++ oslo_block ++ "\n" ++ native ++ cut_calls[1][0];
    const want = comptime rome_line ++ oslo_line ++ rome_line ++ cut_calls[1][1];
    try expectEqualStrings(want, try wholeCut(a, cut, tools));
    for ([_]usize{ 1, 7, 64, cut.len }) |step| try expectEqualStrings(want, try streamed(a, cut, tools, step, .cut));
}

test "MiniMax parallel: calls parted by anything but space make no call, and the reply keeps every byte" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, tools_text)).ok.array;
    for ([_][]const u8{ ",\n", "and\n", "\u{a0}\n", "\x0b\n", "]<]minimax[>[\n", "\\n" }) |junk| {
        const text = try std.mem.concat(a, u8, &.{ open, "\n", paris, junk, london, "\n", close });
        try expectCalls(a, tools, text, "");
        try expectEqualStrings(text, (try parsed(a, text, tools)).content);
        try expectCalls(a, tools, try std.mem.concat(a, u8, &.{ text, "\n", oslo_block }), oslo_line);
    }
}

test "MiniMax parallel: seeded replies of good, refused, broken and unclosed blocks stream as the finished reply reads them" {
    const gaps = [_][]const u8{ "\n", "\n", "\n\n", "", "\r\n", "\n  " };
    const calls = [_][]const u8{ paris, london, paris, london, refused[1], comptime call("get_weather", arg("city", "\\u1") ++ arg("city", "\n")), "oops" };
    const prose = [_][]const u8{ "", "\n", "Next, a < b:\n", "Then \\n " };
    var random: std.Random.DefaultPrng = .init(35813);
    const r = random.random();
    for (0..96) |_| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const tools = (try json.parse(a, tools_text)).ok.array;
        var text: std.ArrayList(u8) = .empty;
        for (0..r.intRangeAtMost(usize, 1, 3)) |_| {
            try text.appendSlice(a, prose[r.uintLessThan(usize, prose.len)]);
            try text.appendSlice(a, open);
            for (0..r.intRangeAtMost(usize, 1, 3)) |_| {
                try text.appendSlice(a, gaps[r.uintLessThan(usize, gaps.len)]);
                try text.appendSlice(a, calls[r.uintLessThan(usize, calls.len)]);
            }
            try text.appendSlice(a, gaps[r.uintLessThan(usize, gaps.len)]);
            if (r.uintLessThan(u8, 8) > 0) try text.appendSlice(a, close);
        }
        const want = try whole(a, text.items, tools);
        for ([_]usize{ r.intRangeAtMost(usize, 1, 40), r.intRangeAtMost(usize, 41, 400), text.items.len }) |step| {
            expectEqualStrings(want, try streamed(a, text.items, tools, step, .route)) catch |e| {
                std.debug.print("{d} bytes at a time, reply: {s}\n", .{ step, text.items });
                return e;
            };
        }
    }
}
