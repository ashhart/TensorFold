//! Closed thinking blocks lift only complete trailing call envelopes with no later answer, whole and streamed.
const std = @import("std");
const json = @import("json");
const reply = @import("reply_text.zig");
const pre = @import("think_split_test.zig");
const Allocator = std.mem.Allocator;
const Value = json.Value;

const Case = struct { call: []const u8, markers: reply.Markers = reply.think_markers, own_open: bool = true };
const formats = [_]Case{
    .{ .call = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"example\"}}</tool_call>" },
    .{ .call = "<tool_call>\n<function=lookup>\n<parameter=q>\nexample\n</parameter>\n</function>\n</tool_call>", .own_open = false },
    .{ .call = "<tool_call>lookup<arg_key>q</arg_key><arg_value>example</arg_value></tool_call>" },
    .{ .call = "<|tool_call>call:lookup{q:<|\"|>example<|\"|>}<tool_call|>", .markers = reply.channel_markers },
    .{ .call = "<|tool_call>:lookup{q:<|\"|>example<|\"|>}<tool_call|>", .markers = reply.channel_markers },
    .{ .call = dsml("tool_calls", "", "") },
    .{ .call = dsml("calls", " ", " ") },
    .{ .call = dsml("function_calls", "", " ") },
    .{ .call = "<|tool_call_start|>[lookup(q='example')]<|tool_call_end|>" },
    .{ .call = "<|tool_call_start|>[{\"name\":\"lookup\",\"arguments\":{\"q\":\"example\"}}]<|tool_call_end|>" },
    .{ .call = "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"lookup\">]<]minimax[>[<q>example]<]minimax[>[</q>]<]minimax[>[</invoke>]<]minimax[>[</tool_call>", .markers = reply.mm_markers },
};

fn dsml(comptime block: []const u8, comptime sep: []const u8, comptime param_sep: []const u8) []const u8 {
    return "<｜DSML｜" ++ sep ++ block ++ "><｜DSML｜" ++ sep ++ "invoke name=\"lookup\">" ++
        "<｜DSML｜" ++ param_sep ++ "parameter name=\"q\" string=\"true\">example</｜DSML｜" ++ param_sep ++ "parameter>" ++
        "</｜DSML｜" ++ sep ++ "invoke></｜DSML｜" ++ sep ++ block ++ ">";
}

const request = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":4096," ++
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}}}]";

const Seen = struct {
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    names: [2]std.ArrayList(u8) = .{ .empty, .empty },
    args: [2]std.ArrayList(u8) = .{ .empty, .empty },
    calls: usize = 0,
    finish: []const u8 = "",
};

fn add(a: Allocator, out: *std.ArrayList(u8), value: ?Value) !void {
    if (value) |v| if (v == .string) try out.appendSlice(a, v.string);
}

fn observe(a: Allocator, got: *const pre.Got, streamed: bool) !Seen {
    var seen: Seen = .{};
    const chunks = if (streamed) got.events.items else &[_][]u8{got.body};
    if (!streamed) try std.testing.expectEqual(@as(u16, 200), got.status);
    for (chunks) |raw| {
        const doc = switch (try json.parse(a, raw)) {
            .ok => |value| value,
            .err => {
                std.debug.print("invalid reply JSON: {s}\n", .{raw});
                return error.InvalidReplyJson;
            },
        };
        const choices = doc.get("choices") orelse continue;
        if (choices.array.len == 0) continue;
        const choice = choices.array[0];
        const m = choice.get(if (streamed) "delta" else "message").?;
        try add(a, &seen.content, m.get("content"));
        try add(a, &seen.reasoning, m.get("reasoning_content"));
        if (choice.strField("finish_reason")) |f| seen.finish = f;
        if (m.get("tool_calls")) |calls| for (calls.array, 0..) |call, position| {
            const index: usize = if (streamed) @intCast(call.get("index").?.int64().?) else position;
            try std.testing.expect(index < 2);
            seen.calls = @max(seen.calls, index + 1);
            const function = call.get("function").?;
            try add(a, &seen.names[index], function.get("name"));
            try add(a, &seen.args[index], function.get("arguments"));
        };
    }
    return seen;
}

fn verify(seen: Seen, count: usize, reasoning: []const u8, answer: []const u8) !void {
    try std.testing.expectEqual(count, seen.calls);
    try std.testing.expectEqualStrings(reasoning, seen.reasoning.items);
    try std.testing.expectEqualStrings(answer, seen.content.items);
    try std.testing.expectEqualStrings(if (count > 0) "tool_calls" else "stop", seen.finish);
    for (0..count) |i| {
        try std.testing.expectEqualStrings("lookup", seen.names[i].items);
        try std.testing.expectEqualStrings("{\"q\":\"example\"}", seen.args[i].items);
    }
}

fn check(a: Allocator, c: Case, body: []const u8, after: []const u8, count: usize, reasoning: []const u8, answer: []const u8) !void {
    const open = if (!c.own_open) "" else if (c.markers.open.len > 0) c.markers.open else if (std.mem.eql(u8, c.markers.close, reply.mm_markers.close)) "<mm:think>" else if (std.mem.eql(u8, c.markers.close, reply.mistral_markers.close)) "[THINK]" else "<think>";
    const before = try std.mem.concat(a, u8, &.{ open, "\n", body });
    for ([_]bool{ true, false }) |single_close| {
        var tokens: std.ArrayList(u32) = .empty;
        for (before) |byte| try tokens.append(a, byte);
        if (single_close) try tokens.append(a, pre.think_end) else for (c.markers.close) |byte| try tokens.append(a, byte);
        for (after) |byte| try tokens.append(a, byte);
        try tokens.append(a, pre.eos);
        const settings: pre.Text = .{ .markers = c.markers, .close_token = single_close };
        var whole = try pre.sendText(tokens.items, true, request ++ "}", settings, null);
        defer whole.deinit();
        try verify(try observe(a, &whole, false), count, reasoning, answer);
        for ([_]?usize{ 1, 2, 3, null, 4096 }) |stride| {
            var stream = try pre.sendText(tokens.items, true, request ++ ",\"stream\":true}", settings, stride);
            defer stream.deinit();
            try verify(try observe(a, &stream, true), count, reasoning, answer);
        }
    }
}

fn exercise(index: usize) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = formats[index];
    const one = try std.mem.concat(a, u8, &.{ "Plan.\n", c.call });
    try check(a, c, one, "", 1, "Plan.", "");
    try check(a, c, one, "\n \t\u{3000}", 1, "Plan.", "");
    const two = try std.mem.concat(a, u8, &.{ "Plan.\n", c.call, " \n", c.call, "\n\t" });
    try check(a, c, two, "", 2, "Plan.", "");
}

fn kept(index: usize) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = formats[index];
    const one = try std.mem.concat(a, u8, &.{ "Plan.\n", c.call });
    const tools = (try json.parse(a, request ++ "}")).ok.get("tools").?.array;
    const before = try @import("tool_minimax.zig").dsml(a, one, tools);
    try check(a, c, one, "\n\nDone.", 0, reply.pyStrip(before), "Done.");
    try check(a, c, one, "\u{200b}", 0, reply.pyStrip(before), "\u{200b}");
    const middle = try std.mem.concat(a, u8, &.{ one, "\nMore reasoning." });
    const expected = try @import("tool_minimax.zig").dsml(a, middle, tools);
    try check(a, c, middle, "", 0, expected, "");
}

test "thinking tail: Qwen JSON calls before the close" {
    try exercise(0);
}
test "thinking tail: reporter Qwen XML calls before the close" {
    try exercise(1);
}
test "thinking tail: GLM XML calls before the close" {
    try exercise(2);
}
test "thinking tail: Gemma call prefix before the channel close" {
    try exercise(3);
}
test "thinking tail: Gemma colon prefix before the channel close" {
    try exercise(4);
}
test "thinking tail: DSML tool_calls before the close" {
    try exercise(5);
}
test "thinking tail: spaced DSML calls before the close" {
    try exercise(6);
}
test "thinking tail: DSML function_calls before the close" {
    try exercise(7);
}
test "thinking tail: LFM2 Pythonic calls before the close" {
    try exercise(8);
}
test "thinking tail: LFM2 JSON calls before the close" {
    try exercise(9);
}
test "thinking tail: MiniMax calls before the close" {
    try exercise(10);
}
test "thinking tail: later answer or reasoning keeps every format in reasoning" {
    for (0..formats.len) |index| try kept(index);
}

test "thinking tail: the reported call-only turn has no reasoning or stray content" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    try check(arena.allocator(), formats[1], formats[1].call, "", 1, "", "");
}

test "thinking tail: an earlier mentioned call stays reasoning before a final real call" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, request ++ "}")).ok.get("tools").?.array;
    for (formats) |c| {
        const prefix = try std.mem.concat(a, u8, &.{ "Example: ", c.call, "\nStill reasoning.\n" });
        const reasoning = try @import("tool_minimax.zig").dsml(a, prefix, tools);
        try check(a, c, try std.mem.concat(a, u8, &.{ prefix, c.call }), "", 1, reply.pyStrip(reasoning), "");
    }
}

test "thinking tail: multiple invokes inside one DSML, LFM2 or MiniMax envelope" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]usize{ 5, 6, 7, 8, 9, 10 }) |index| {
        var c = formats[index];
        if (@import("tool_dsml.zig").whole(c.call)) |block| {
            c.call = try @import("tool_dsml_stream_test.zig").block(a, block.spelling, &.{ block.inner, block.inner });
        } else if (index == 10) {
            const mm = @import("tool_minimax.zig");
            const inner = c.call[mm.open.len .. c.call.len - mm.close.len];
            c.call = try std.mem.concat(a, u8, &.{ mm.open, inner, inner, mm.close });
        } else {
            const open = reply.calls[3][0];
            const close = reply.calls[3][1];
            const inner = c.call[open.len + 1 .. c.call.len - close.len - 1];
            c.call = try std.mem.concat(a, u8, &.{ open, "[", inner, ",", inner, "]", close });
        }
        try check(a, c, try std.mem.concat(a, u8, &.{ "Plan.\n", c.call }), "", 2, "Plan.", "");
    }
}

test "thinking tail: partial call envelopes and prose payloads stay reasoning" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (formats) |c| {
        const open = if (c.markers.open.len > 0) c.markers.open else "";
        const body = try std.mem.concat(a, u8, &.{ "Plan.", c.call[0 .. c.call.len - 3] });
        const full = try std.mem.concat(a, u8, &.{ open, body, c.markers.close });
        const split = try reply.splitThinking(a, full, true, c.markers);
        try std.testing.expectEqualStrings(body, split.reasoning);
        try std.testing.expectEqualStrings("", split.answer);
    }
    const prose = "Plan. <|tool_call> is just an example <tool_call|>";
    const split = try reply.splitThinking(a, prose ++ "</think>", true, reply.think_markers);
    try std.testing.expectEqualStrings(prose, split.reasoning);
    try std.testing.expectEqualStrings("", split.answer);
}

test "responses tool/thinking: whole and streamed unclosed thinking preserve post-tool prose as reasoning" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (formats) |c| {
        const open = if (!c.own_open) "" else if (c.markers.open.len > 0) c.markers.open else if (std.mem.eql(u8, c.markers.close, reply.mm_markers.close)) "<mm:think>" else "<think>";
        const output = try std.mem.concat(a, u8, &.{ open, "before ", c.call, " after" });
        var tokens: std.ArrayList(u32) = .empty;
        for (output) |byte| try tokens.append(a, byte);
        try tokens.append(a, pre.eos);
        const settings: pre.Text = .{ .markers = c.markers };
        var whole = try pre.sendText(tokens.items, true, request ++ "}", settings, null);
        defer whole.deinit();
        try verify(try observe(a, &whole, false), 1, "before  after", "");
        for ([_]usize{ 1, 7, 31 }) |stride| {
            var streamed = try pre.sendText(tokens.items, true, request ++ ",\"stream\":true}", settings, stride);
            defer streamed.deinit();
            try verify(try observe(a, &streamed, true), 1, "before  after", "");
        }
    }
}

fn checkUnclosed(a: Allocator, body: []const u8, count: usize, reasoning: []const u8, content: []const u8) !void {
    var tokens: std.ArrayList(u32) = .empty;
    for (body) |byte| try tokens.append(a, byte);
    try tokens.append(a, pre.eos);
    var whole = try pre.sendText(tokens.items, true, request ++ "}", .{}, null);
    defer whole.deinit();
    try verify(try observe(a, &whole, false), count, reasoning, content);
    for ([_]usize{ 1, 2, 7, 31, 4096 }) |stride| {
        var streamed = try pre.sendText(tokens.items, true, request ++ ",\"stream\":true}", .{}, stride);
        defer streamed.deinit();
        try verify(try observe(a, &streamed, true), count, reasoning, content);
    }
}

fn unfinished(streamed: bool) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{
        "Plan.<tool_call>{",
        "Plan.<tool_call>{invalid",
        "Plan.<tool_call>unfinished example",
    }) |body| {
        var tokens: std.ArrayList(u32) = .empty;
        for (body) |byte| try tokens.append(a, byte);
        try tokens.append(a, pre.eos);
        if (streamed) {
            for ([_]usize{ 1, 2, 7, 31, 4096 }) |stride| {
                var got = try pre.sendText(tokens.items, true, request ++ ",\"stream\":true}", .{}, stride);
                defer got.deinit();
                try verify(try observe(a, &got, true), 0, body, "");
            }
        } else {
            var got = try pre.sendText(tokens.items, true, request ++ "}", .{}, null);
            defer got.deinit();
            try verify(try observe(a, &got, false), 0, body, "");
        }
    }
}

test "thinking tail: unfinished markup in unclosed thinking stays reasoning in whole replies" {
    try unfinished(false);
}

test "thinking tail: unfinished markup in unclosed thinking stays reasoning at every stream stride" {
    try unfinished(true);
}

test "thinking tail: rejected unclosed envelopes retain following prose in content" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{
        "<tool_call>{\"name\":\"other\",\"arguments\":{}}</tool_call>",
        "<tool_call>{invalid}</tool_call>",
        "<tool_call>{\"arguments\":{}}</tool_call>",
        "<tool_call>\n<function=other>\n<parameter=q>example</parameter>\n</function>\n</tool_call>",
    }) |envelope| {
        const content = try std.mem.concat(a, u8, &.{ envelope, " done \n" });
        try checkUnclosed(a, try std.mem.concat(a, u8, &.{ "Plan.", content }), 0, "Plan.", content);
    }
}

test "thinking tail: accepted and rejected unclosed envelopes own their following prose" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rejected = "<tool_call>{\"name\":\"other\",\"arguments\":{}}</tool_call>";
    const malformed = "<tool_call>{invalid}</tool_call>";
    const accepted = formats[0].call;
    try checkUnclosed(a, "before " ++ accepted ++ " after accepted " ++ rejected ++ " retained", 1, "before  after accepted", rejected ++ " retained");
    try checkUnclosed(a, "before " ++ rejected ++ " retained " ++ accepted ++ " after", 1, "before  after", rejected ++ " retained");
    try checkUnclosed(a, "before " ++ rejected ++ " first " ++ malformed ++ " second", 0, "before", rejected ++ " first " ++ malformed ++ " second");
    try checkUnclosed(a, "before " ++ accepted ++ " between " ++ accepted ++ " after", 2, "before  between  after", "");
}

test "thinking tail: mistral optional [THINK], close-without-open, direct [TOOL_CALLS], unclosed [THINK], and closed tail" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m = reply.mistral_markers;
    const call = "[TOOL_CALLS]lookup[ARGS]{\"q\":\"example\"}";
    const settings: pre.Text = .{ .markers = m, .close_token = true };

    // 1. Direct [TOOL_CALLS] with no [THINK]...[/THINK] parses as tool_calls (whole & streamed).
    {
        var tokens: std.ArrayList(u32) = .empty;
        for (call) |byte| try tokens.append(a, byte);
        try tokens.append(a, pre.eos);
        var whole = try pre.sendText(tokens.items, true, request ++ "}", settings, null);
        defer whole.deinit();
        try verify(try observe(a, &whole, false), 1, "", "");
        for ([_]?usize{ 1, 2, 3, null, 4096 }) |stride| {
            var stream = try pre.sendText(tokens.items, true, request ++ ",\"stream\":true}", settings, stride);
            defer stream.deinit();
            try verify(try observe(a, &stream, true), 1, "", "");
        }
    }

    // 2. Direct text reply with no [THINK] streams into content, not reasoning.
    {
        var tokens: std.ArrayList(u32) = .empty;
        for ("Done.") |byte| try tokens.append(a, byte);
        try tokens.append(a, pre.eos);
        var whole = try pre.sendText(tokens.items, true, request ++ "}", settings, null);
        defer whole.deinit();
        try verify(try observe(a, &whole, false), 0, "", "Done.");
        for ([_]?usize{ 1, 2, 4096 }) |stride| {
            var stream = try pre.sendText(tokens.items, true, request ++ ",\"stream\":true}", settings, stride);
            defer stream.deinit();
            try verify(try observe(a, &stream, true), 0, "", "Done.");
        }
    }

    // 3. Missing-opener replies that still emit [/THINK] split reasoning/content without leaking [/THINK].
    for ([_]bool{ true, false }) |single_close| {
        const mode: pre.Text = .{ .markers = m, .close_token = single_close };

        // 3a. Bare close: "[/THINK]Done." -> reasoning = "", content = "Done." (whole and every stream stride).
        {
            var tokens: std.ArrayList(u32) = .empty;
            if (single_close) try tokens.append(a, pre.think_end) else for (m.close) |byte| try tokens.append(a, byte);
            for ("Done.") |byte| try tokens.append(a, byte);
            try tokens.append(a, pre.eos);
            var whole = try pre.sendText(tokens.items, true, request ++ "}", mode, null);
            defer whole.deinit();
            try verify(try observe(a, &whole, false), 0, "", "Done.");
            for ([_]?usize{ 1, 2, 3, 7, 31, null, 4096 }) |stride| {
                var stream = try pre.sendText(tokens.items, true, request ++ ",\"stream\":true}", mode, stride);
                defer stream.deinit();
                try verify(try observe(a, &stream, true), 0, "", "Done.");
            }
        }

        // 3b. Missing-opener reasoning + close: "Plan it.\n[/THINK]\n\nDone." (whole and every stream stride).
        {
            var tokens: std.ArrayList(u32) = .empty;
            for ("Plan it.\n") |byte| try tokens.append(a, byte);
            if (single_close) try tokens.append(a, pre.think_end) else for (m.close) |byte| try tokens.append(a, byte);
            for ("\n\nDone.") |byte| try tokens.append(a, byte);
            try tokens.append(a, pre.eos);
            var whole = try pre.sendText(tokens.items, true, request ++ "}", mode, null);
            defer whole.deinit();
            try verify(try observe(a, &whole, false), 0, "Plan it.", "Done.");
            for ([_]?usize{ 1, 2, 3, 7, 31, null, 4096 }) |stride| {
                var stream = try pre.sendText(tokens.items, true, request ++ ",\"stream\":true}", mode, stride);
                defer stream.deinit();
                try verify(try observe(a, &stream, true), 0, "Plan it.", "Done.");
            }
        }

        // 3c. Missing-opener reasoning + close + [TOOL_CALLS]: no reasoning leak into content, 1 tool call.
        {
            var tokens: std.ArrayList(u32) = .empty;
            for ("Plan it.\n") |byte| try tokens.append(a, byte);
            if (single_close) try tokens.append(a, pre.think_end) else for (m.close) |byte| try tokens.append(a, byte);
            for (call) |byte| try tokens.append(a, byte);
            try tokens.append(a, pre.eos);
            var whole = try pre.sendText(tokens.items, true, request ++ "}", mode, null);
            defer whole.deinit();
            try verify(try observe(a, &whole, false), 1, "Plan it.", "");
            for ([_]?usize{ 1, 2, 3, 7, 31, null, 4096 }) |stride| {
                var stream = try pre.sendText(tokens.items, true, request ++ ",\"stream\":true}", mode, stride);
                defer stream.deinit();
                try verify(try observe(a, &stream, true), 1, "Plan it.", "");
            }
        }
    }

    // 4. Unclosed [THINK] followed by [TOOL_CALLS] promotes the call out of reasoning.
    {
        const raw = "[THINK]Plan.\n" ++ call;
        var tokens: std.ArrayList(u32) = .empty;
        for (raw) |byte| try tokens.append(a, byte);
        try tokens.append(a, pre.eos);
        var whole = try pre.sendText(tokens.items, true, request ++ "}", settings, null);
        defer whole.deinit();
        try verify(try observe(a, &whole, false), 1, "Plan.", "");
        for ([_]?usize{ 1, 3, 4096 }) |stride| {
            var stream = try pre.sendText(tokens.items, true, request ++ ",\"stream\":true}", settings, stride);
            defer stream.deinit();
            try verify(try observe(a, &stream, true), 1, "Plan.", "");
        }
    }

    // 5. Closed [THINK] containing trailing [TOOL_CALLS] lifts them; trailing prose or incomplete JSON stays reasoning.
    const mc: Case = .{ .call = call, .markers = m, .own_open = true };
    try check(a, mc, "Plan.\n" ++ call, "", 1, "Plan.", "");
    try check(a, mc, "Plan.\n" ++ call ++ "\n" ++ call, "", 2, "Plan.", "");
    try check(a, mc, "Plan.\n" ++ call ++ "\nMore reasoning.", "", 0, "Plan.\n" ++ call ++ "\nMore reasoning.", "");
    try check(a, mc, "Plan.\n" ++ call, "\nDone.", 0, "Plan.\n" ++ call, "Done.");

    const partial = "[THINK]Plan.[TOOL_CALLS]lookup[ARGS]{\"q\":\"cut[/THINK]";
    const split = try reply.splitThinking(a, partial, true, m);
    try std.testing.expectEqualStrings("Plan.[TOOL_CALLS]lookup[ARGS]{\"q\":\"cut", split.reasoning);
    try std.testing.expectEqualStrings("", split.answer);
}
