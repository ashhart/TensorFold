//! DSML calls through the chat route, whole and streamed: same calls, arguments, content and finish (#1396's bar).
const std = @import("std");
const json = @import("json");
const pre = @import("stream_preflight_test.zig");
const t = @import("tool_dsml_stream_test.zig");
const tool_dsml = @import("tool_dsml.zig");
const Allocator = std.mem.Allocator;
const spellings = &tool_dsml.spellings;

/// A chat request offering ``tools`` (a JSON array), its body left open for the fields a case adds.
fn chatBody(a: Allocator, tools: []const u8, extra: []const u8) ![]const u8 {
    return std.mem.concat(a, u8, &.{ "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":", tools, extra });
}

/// What a client saw of one reply: its calls, joined arguments, content (64 bytes at most), finish and last arguments.
const Seen = struct { calls: usize, args: []const u8, content: []const u8, finish: []const u8, last: []const u8 };

fn seenOf(a: Allocator, seen: anytype) !Seen {
    const finish = if (seen.finish) |f| @tagName(f) else "";
    const args = try a.dupe(u8, seen.arguments[0..seen.arguments_len]);
    return .{ .calls = seen.calls, .args = args, .content = try a.dupe(u8, seen.content()), .finish = finish, .last = args[seen.last_at..] };
}

/// ``body`` against ``reply`` whole and streamed: what a client sees of each.
fn both(a: Allocator, reply: []const u8, body: []const u8, batched: bool) ![2]Seen {
    var backend: pre.CallEngine = .{ .tokens = try pre.TestText.encode(undefined, a, reply, false), .batched = batched };
    const whole = try pre.sendWith(backend.engine(), .chat, try std.mem.concat(a, u8, &.{ body, ",\"stream\":false}" }), .{});
    const streamed = try pre.sendWith(backend.engine(), .chat, try std.mem.concat(a, u8, &.{ body, ",\"stream\":true}" }), .{});
    try std.testing.expectEqual(@as(?u16, 200), whole.status);
    try std.testing.expect(streamed.opened and streamed.status == null);
    try std.testing.expectEqual(@as(i64, 0), streamed.preparing);
    return .{ try seenOf(a, whole), try seenOf(a, streamed) };
}

/// ``reply``'s whole and streamed chat replies agree but for a cut unparseable call the whole withholds; the stream's.
fn agree(a: Allocator, reply: []const u8, body: []const u8) !Seen {
    var seen: [2]Seen = undefined;
    for ([_]bool{ false, true }) |batched| {
        seen = try both(a, reply, body, batched);
        const withheld = std.mem.eql(u8, seen[1].finish, "length") and seen[1].calls > 0 and !try std.json.validate(a, seen[1].last);
        try std.testing.expectEqual(seen[0].calls + @intFromBool(withheld), seen[1].calls);
        try std.testing.expectEqualStrings(seen[0].args, seen[1].args[0 .. seen[1].args.len - if (withheld) seen[1].last.len else 0]);
        try std.testing.expectEqualStrings(seen[0].content, seen[1].content);
        try std.testing.expectEqualStrings(seen[0].finish, seen[1].finish);
    }
    return seen[1];
}

test "DSML calls agree whole and streamed in every spelling, with prose, typed values, two invokes and one call" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (spellings) |*sp| for ([_][]const u8{ ",\"max_tokens\":2000", ",\"max_tokens\":2000,\"parallel_tool_calls\":false" }) |extra| {
        const body = try chatBody(a, t.tools_text, extra);
        const lookup = try t.invoke(a, sp, "lookup", &.{ .{ "q", true, "h\u{e9}llo \"x\"" }, .{ "tags", false, "[\"a\", 2]" } });
        const write = try t.invoke(a, sp, "write_file", &.{ .{ "path", true, "notes.txt" }, .{ "content", true, "one\ntwo" } });
        const replies = [_]struct { []const u8, usize, []const u8 }{
            .{ try std.mem.concat(a, u8, &.{ "I'll look.\n\n", try t.block(a, sp, &.{lookup}) }), 1, "{\"q\":\"h\u{e9}llo \\\"x\\\"\",\"tags\":[\"a\",2]}" },
            .{ try t.block(a, sp, &.{ lookup, write }), 2, "{\"q\":\"h\u{e9}llo \\\"x\\\"\",\"tags\":[\"a\",2]}{\"path\":\"notes.txt\",\"content\":\"one\\ntwo\"}" },
            .{ try t.block(a, sp, &.{try t.invoke(a, sp, "lookup", &.{})}), 1, "{}" },
        };
        const single = std.mem.indexOf(u8, extra, "parallel") != null;
        for (replies) |r| {
            const seen = try agree(a, r[0], body);
            try std.testing.expectEqual(if (single) 1 else r[1], seen.calls);
            if (!single) try std.testing.expectEqualStrings(r[2], seen.args);
            try std.testing.expectEqualStrings("tool_calls", seen.finish);
        }
    };
}

test "a DSML block that breaks before its invoke name fails as it did: no call, its text kept, whole and streamed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = try chatBody(a, t.tools_text, ",\"max_tokens\":2000");
    for (spellings) |*sp| for (try t.earlyBreaks(a, sp)) |text| {
        const seen = try agree(a, try std.mem.concat(a, u8, &.{ "Checking.\n", text }), body);
        try std.testing.expectEqual(@as(usize, 0), seen.calls);
        try std.testing.expectEqualStrings("", seen.args);
        try std.testing.expectEqualStrings("stop", seen.finish);
        try std.testing.expect(std.mem.startsWith(u8, seen.content, "Checking.\n"));
        try std.testing.expect(seen.content.len > "Checking.\n".len); // the broken block stays the reply's text
    };
}

test "a DSML call max_tokens cuts after its header streams cut and the whole reply withholds it; before it, no call as before" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (spellings) |*sp| {
        const reply = try std.mem.concat(a, u8, &.{ "Writing it.\n", try t.block(a, sp, &.{try t.invoke(a, sp, "write_file", &.{ .{ "path", true, "notes.txt" }, .{ "content", true, "The history of the bicycle" } })}) });
        const cases = [_]struct { usize, usize, []const u8 }{
            .{ std.mem.indexOf(u8, reply, " the bicycle").?, 1, "{\"path\":\"notes.txt\",\"content\":\"The history of" },
            // cut inside the first parameter: its header is out, so the cut stream returns the call it began
            .{ std.mem.indexOf(u8, reply, "tes.txt").?, 1, "{\"path\":\"no" },
            // cut inside the invoke name: no header went out, so both replies make no call
            .{ std.mem.indexOf(u8, reply, "write_file").?, 0, "" },
        };
        for (cases) |case| {
            const body = try chatBody(a, t.tools_text, try std.fmt.allocPrint(a, ",\"max_tokens\":{d}", .{case[0]}));
            const seen = try agree(a, reply, body);
            try std.testing.expectEqual(case[1], seen.calls);
            try std.testing.expectEqualStrings(case[2], seen.args);
            try std.testing.expectEqualStrings("length", seen.finish);
            // the cut call is not text; before its header the open block stays the reply's text, as it did
            if (case[1] == 1) try std.testing.expectEqualStrings("Writing it.", seen.content) else try std.testing.expect(std.mem.startsWith(u8, seen.content, "Writing it.\n<"));
        }
    }
}

/// The grammar a strict tool gets writes ``function_calls``: unspaced invokes, spaced parameters.
const strict_tools = "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"strict\":true,\"parameters\":{\"type\":\"object\"," ++
    "\"properties\":{\"q\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}},\"required\":[\"q\",\"n\"],\"additionalProperties\":false}}}," ++
    "{\"type\":\"function\",\"function\":{\"name\":\"now\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]";

test "a strict tool's grammar-shaped call agrees whole and streamed, alone, beside another and as one call" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sp = &spellings[2];
    const lookup = try t.invoke(a, sp, "lookup", &.{ .{ "q", true, "hello" }, .{ "n", false, "3" } });
    const now = try t.invoke(a, sp, "now", &.{});
    for ([_][]const u8{ ",\"max_tokens\":2000", ",\"max_tokens\":2000,\"parallel_tool_calls\":false" }) |extra| {
        const single = std.mem.indexOf(u8, extra, "parallel") != null;
        for ([_]struct { []const []const u8, []const u8 }{
            .{ &.{lookup}, "{\"q\":\"hello\",\"n\":3}" },
            .{ &.{ lookup, now }, "{\"q\":\"hello\",\"n\":3}{}" },
        }) |case| {
            const seen = try agree(a, try std.mem.concat(a, u8, &.{ "\n", try t.block(a, sp, case[0]), "\n" }), try chatBody(a, strict_tools, extra));
            try std.testing.expectEqual(if (single) 1 else case[0].len, seen.calls);
            try std.testing.expectEqualStrings(if (single) "{\"q\":\"hello\",\"n\":3}" else case[1], seen.args);
            try std.testing.expectEqualStrings("", seen.content);
        }
    }
}

test "a DSML block that breaks after its header: the whole reply keeps it as text, the stream has sent the call" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sp = &spellings[1];
    const reply = try std.mem.concat(a, u8, &.{ sp.open, sp.invoke_open, "lookup\">", sp.param_open, "q\" string=\"true\">a", sp.param_close, sp.param_open, "n\" string=\"yes\">3", sp.param_close, sp.invoke_close, sp.close });
    const seen = try both(a, reply, try chatBody(a, t.tools_text, ",\"max_tokens\":2000"), false);
    try std.testing.expectEqual(@as(usize, 0), seen[0].calls);
    try std.testing.expectEqualStrings("stop", seen[0].finish);
    try std.testing.expectEqualStrings(reply[0..seen[0].content.len], seen[0].content);
    try std.testing.expectEqual(@as(usize, 1), seen[1].calls);
    try std.testing.expectEqualStrings("{\"q\":\"a\"", seen[1].args);
    try std.testing.expectEqualStrings("stop", seen[1].finish);
    try std.testing.expectEqualStrings(seen[0].content, seen[1].content);
}

test "DSML parameter omitting string= parses finite JSON or string, whole and streamed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = try chatBody(a, t.tools_text, ",\"max_tokens\":2000");
    for (spellings) |*sp| {
        const first = try t.invoke(a, sp, "lookup", &.{ .{ "__labels__", false, "{\"running\":\"Searching\",\"completed\":\"Done\"}" }, .{ "q", true, "first" } });
        const second = try std.mem.concat(a, u8, &.{
            sp.invoke_open,  "lookup\">\n",
            sp.param_open,   "__labels__\">{\"running\":\"Second\",\"completed\":\"Done\"}",
            sp.param_close,  "\n",
            sp.param_open,   "q\">plain text",
            sp.param_close,  "\n",
            sp.invoke_close,
        });
        const seen = try agree(a, try t.block(a, sp, &.{ first, second }), body);
        try std.testing.expectEqual(@as(usize, 2), seen.calls);
        try std.testing.expectEqualStrings("{\"__labels__\":{\"running\":\"Searching\",\"completed\":\"Done\"},\"q\":\"first\"}{\"__labels__\":{\"running\":\"Second\",\"completed\":\"Done\"},\"q\":\"plain text\"}", seen.args);
        try std.testing.expectEqualStrings("tool_calls", seen.finish);
    }
}

test "DSML malformed parameter in sibling invoke rejects whole block without duplicating streamed calls" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = try chatBody(a, t.tools_text, ",\"max_tokens\":2000");
    const sp = &spellings[1];
    const good = try t.invoke(a, sp, "lookup", &.{.{ "q", true, "valid" }});
    const bad_colon = try std.mem.concat(a, u8, &.{ sp.invoke_open, "lookup\">", sp.param_open, "__labels__\": {\"running\":\"x\"}", sp.param_close, sp.invoke_close });
    const bad_flag = try std.mem.concat(a, u8, &.{ sp.invoke_open, "lookup\">", sp.param_open, "q\" string=\"yes\">x", sp.param_close, sp.invoke_close });
    for ([_][]const u8{ bad_colon, bad_flag }) |bad| {
        const seen = try both(a, try t.block(a, sp, &.{ good, bad }), body, false);
        try std.testing.expectEqual(@as(usize, 0), seen[0].calls);
        try std.testing.expectEqualStrings("stop", seen[0].finish);
        // Streaming must NOT re-emit the already-streamed valid call after sibling rejection.
        try std.testing.expectEqual(@as(usize, 2), seen[1].calls);
        try std.testing.expectEqualStrings("{\"q\":\"valid\"}", seen[1].args);
        try std.testing.expectEqualStrings("stop", seen[1].finish);
    }
}

test "DSML inferred numeric overflow (1e400) is rejected whole and streamed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = try chatBody(a, t.tools_text, ",\"max_tokens\":2000");
    const sp = &spellings[1];
    for ([_][]const u8{ "1e400", "{\"nested\":[1e400]}" }) |bad_val| {
        const inv = try std.mem.concat(a, u8, &.{ sp.invoke_open, "lookup\">", sp.param_open, "n\">", bad_val, sp.param_close, sp.invoke_close });
        const seen = try both(a, try t.block(a, sp, &.{inv}), body, false);
        try std.testing.expectEqual(@as(usize, 0), seen[0].calls);
        try std.testing.expectEqualStrings("stop", seen[0].finish);
        try std.testing.expectEqualStrings("stop", seen[1].finish);
    }
}

test "DSML cross-chunk rollback on inferred NaN/1e400 never expands empty output list or forgets flushed calls" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sp = &spellings[1];
    const tools = (try json.parse(a, t.tools_text)).ok.array;
    // Case 1: block 1 completes, block 2 begins with inferred NaN in chunk 1, closes in chunk 2.
    {
        var streamer = try @import("tool_stream.zig").Streamer.init(a, tools);
        const first_block = try t.block(a, sp, &.{try t.invoke(a, sp, "lookup", &.{.{ "q", true, "ok" }})});
        const chunk1 = try std.mem.concat(a, u8, &.{ first_block, sp.open, sp.invoke_open, "lookup\">", sp.param_open, "n\">NaN" });
        var out1: std.ArrayList(json.Value) = .empty;
        try streamer.feed(chunk1, &out1);
        try std.testing.expect(out1.items.len > 0);
        const chunk2 = try std.mem.concat(a, u8, &.{ chunk1, sp.param_close, sp.invoke_close, sp.close });
        var out2: std.ArrayList(json.Value) = .empty;
        try streamer.feed(chunk2, &out2);
        try std.testing.expectEqual(@as(usize, 0), out2.items.len);
        try std.testing.expectEqual(@as(usize, 0), out2.capacity);
        try std.testing.expect(streamer.streamed);
        try std.testing.expect(streamer.state == .abort);
    }
    // A later overflow must not replay an earlier invoke whose deltas were flushed.
    {
        var streamer = try @import("tool_stream.zig").Streamer.init(a, tools);
        const good = try t.invoke(a, sp, "lookup", &.{.{ "q", true, "ok" }});
        const chunk1 = try std.mem.concat(a, u8, &.{ sp.open, good, sp.invoke_open, "lookup\">", sp.param_open, "n\">1e400" });
        var out1: std.ArrayList(json.Value) = .empty;
        try streamer.feed(chunk1, &out1);
        try std.testing.expect(out1.items.len > 0);
        try std.testing.expect(streamer.streamed);
        const chunk2 = try std.mem.concat(a, u8, &.{ chunk1, sp.param_close, sp.invoke_close, sp.close });
        var out2: std.ArrayList(json.Value) = .empty;
        try streamer.feed(chunk2, &out2);
        try std.testing.expectEqual(@as(usize, 0), out2.items.len);
        try std.testing.expect(streamer.streamed);
        try std.testing.expectEqual(@as(i64, 1), streamer.index);
        try std.testing.expect(streamer.state == .abort);
    }
}

test "DSML string argument containing nested DSML markup and malformed opener parses whole and streamed (recipe #266)" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools_266 =
        "[{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}}}}}," ++
        "{\"type\":\"function\",\"function\":{\"name\":\"http_request\",\"parameters\":{\"type\":\"object\",\"properties\":{\"headers\":{\"type\":\"object\"},\"body\":{\"type\":\"string\"}}}}}," ++
        "{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}}]";
    const body = try chatBody(a, tools_266, ",\"max_tokens\":2000");
    const note =
        "# DSML parsing notes\n\n" ++
        "A DeepSeek tool-call block starts with a header line like:\n" ++
        "<｜DSML｜function_calls>\n" ++
        "<｜DSML｜invoke name=\"read_file\">\n" ++
        "<｜DSML｜parameter name=\"path\" string=\"true\">ops/index.md</｜DSML｜parameter>\n" ++
        "</｜DSML｜invoke>\n" ++
        "</｜DSML｜function_calls>\n\n" ++
        "A malformed header such as `<｜DSML｜invoke name=\"probe\"` (no closing bracket) must not swallow the block.\n" ++
        "Hermes-style calls look like <tool_call>{\"name\": \"x\", \"arguments\": {}}</tool_call> and are plain text here.";

    // Native unspaced function_calls with unspaced parameters.
    const unspaced_fc = try std.mem.concat(a, u8, &.{
        "<｜DSML｜function_calls>\n",
        "<｜DSML｜invoke name=\"write_file\">\n",
        "<｜DSML｜parameter name=\"path\" string=\"true\">notes/dsml-parsing.md</｜DSML｜parameter>\n",
        "<｜DSML｜parameter name=\"content\" string=\"true\">",
        note,
        "</｜DSML｜parameter>\n",
        "</｜DSML｜invoke>\n",
        "<｜DSML｜invoke name=\"http_request\">\n",
        "<｜DSML｜parameter name=\"headers\" string=\"false\">{\"X-Trace-Header\":\"<｜DSML｜invoke name=\\\"probe\\\"\"}</｜DSML｜parameter>\n",
        "<｜DSML｜parameter name=\"body\" string=\"true\">",
        note,
        "</｜DSML｜parameter>\n",
        "</｜DSML｜invoke>\n",
        "</｜DSML｜function_calls>",
    });
    const seen_fc = try agree(a, unspaced_fc, body);
    try std.testing.expectEqual(@as(usize, 2), seen_fc.calls);
    try std.testing.expectEqualStrings("", seen_fc.content);
    try std.testing.expectEqualStrings("tool_calls", seen_fc.finish);
    const parsed_fc = try @import("tool_parse.zig").parse(a, unspaced_fc, (try json.parse(a, tools_266)).ok.array, null);
    try std.testing.expectEqual(@as(usize, 0), parsed_fc.rejected_envelopes);
    try std.testing.expectEqual(@as(usize, 2), parsed_fc.calls.?.len);
    const fc_args0 = (try json.parse(a, parsed_fc.calls.?[0].get("function").?.strField("arguments").?)).ok;
    try std.testing.expectEqualStrings("notes/dsml-parsing.md", fc_args0.strField("path").?);
    try std.testing.expectEqualStrings(note, fc_args0.strField("content").?);
    const fc_args1 = (try json.parse(a, parsed_fc.calls.?[1].get("function").?.strField("arguments").?)).ok;
    try std.testing.expectEqualStrings(note, fc_args1.strField("body").?);

    // Same-spelling nested DSML inside every spelling (tool_calls, spaced calls, xgrammar function_calls).
    for (spellings) |*sp| {
        const inner_note = try std.mem.concat(a, u8, &.{
            "Example:\n",  sp.open,                               "\n",                    sp.invoke_open, "read_file\">\n",
            sp.param_open, "path\" string=\"true\">ops/index.md", sp.param_close,          "\n",           sp.invoke_close,
            "\n",          sp.close,                              "\nMalformed: ",         sp.invoke_open, "probe\" trailing",
            "\n",          sp.param_open,                         "incomplete\" trailing", "\n",           sp.param_open,
            "unfinished",
        });
        const inv1 = try t.invoke(a, sp, "write_file", &.{ .{ "path", true, "a.md" }, .{ "content", true, inner_note } });
        const inv2 = try t.invoke(a, sp, "http_request", &.{ .{ "headers", false, "{\"X-Trace-Header\":\"<｜DSML｜invoke name=\\\"probe\\\"\"}" }, .{ "body", true, inner_note } });
        const reply = try t.block(a, sp, &.{ inv1, inv2 });
        const seen = try agree(a, reply, body);
        try std.testing.expectEqual(@as(usize, 2), seen.calls);
        try std.testing.expectEqualStrings("", seen.content);
        try std.testing.expectEqualStrings("tool_calls", seen.finish);
    }

    // Unclosed quoted DSML opener inside a string argument still closes cleanly at the outer parameter closer.
    const quoted_open = try std.mem.concat(a, u8, &.{
        "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"write_file\">\n",
        "<｜DSML｜parameter name=\"path\" string=\"true\">doc.md</｜DSML｜parameter>\n",
        "<｜DSML｜parameter name=\"content\" string=\"true\">Starts with <｜DSML｜function_calls> and <｜DSML｜invoke name=\"x\">.</｜DSML｜parameter>\n",
        "</｜DSML｜invoke>\n</｜DSML｜function_calls>",
    });
    const seen_q = try agree(a, quoted_open, body);
    try std.testing.expectEqual(@as(usize, 1), seen_q.calls);
    try std.testing.expectEqualStrings("", seen_q.content);
    try std.testing.expectEqualStrings("tool_calls", seen_q.finish);

    // JSON-escaped nested DSML inside a typed (string="false") parameter parses whole and streamed.
    const json_nested = try std.mem.concat(a, u8, &.{
        "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"http_request\">\n",
        "<｜DSML｜parameter name=\"headers\" string=\"false\">{\"example\":\"<｜DSML｜function_calls><｜DSML｜invoke name=\\\"read_file\\\"><｜DSML｜parameter name=\\\"path\\\" string=\\\"true\\\">a</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>\"}</｜DSML｜parameter>\n",
        "</｜DSML｜invoke>\n</｜DSML｜function_calls>",
    });
    const seen_j = try agree(a, json_nested, body);
    try std.testing.expectEqual(@as(usize, 1), seen_j.calls);
    try std.testing.expectEqualStrings("", seen_j.content);
    try std.testing.expectEqualStrings("tool_calls", seen_j.finish);

    // Mixed spaced + unspaced parameters inside <｜DSML｜function_calls> are still rejected.
    const mixed_fc =
        "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"write_file\">\n" ++
        "<｜DSML｜ parameter name=\"path\" string=\"true\">a.md</｜DSML｜ parameter>\n" ++
        "<｜DSML｜parameter name=\"content\" string=\"true\">hi</｜DSML｜parameter>\n" ++
        "</｜DSML｜invoke>\n</｜DSML｜function_calls>";
    const seen_m = try both(a, mixed_fc, body, false);
    try std.testing.expectEqual(@as(usize, 0), seen_m[0].calls);
    try std.testing.expectEqualStrings("stop", seen_m[0].finish);
}
