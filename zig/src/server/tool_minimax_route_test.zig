//! MiniMax-M3's parallel calls over /v1/chat/completions: a stream's calls, text and end are the whole reply's.
const std = @import("std");
const json = @import("json");
const reply_text = @import("reply_text.zig");
const tool_minimax = @import("tool_minimax.zig");
const pre = @import("think_split_test.zig");
const Allocator = std.mem.Allocator;
const expectEqualStrings = std.testing.expectEqualStrings;
const ns = tool_minimax.ns;
const open = tool_minimax.open ++ "\n";
const close = tool_minimax.close;

const request = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]," ++
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"," ++
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}]";

fn city(comptime name: []const u8) []const u8 {
    return ns ++ "<city>" ++ name ++ ns ++ "</city>";
}

/// One call as the template writes it, its newline after it.
fn call(comptime name: []const u8, comptime args: []const u8) []const u8 {
    return ns ++ "<invoke name=\"" ++ name ++ "\">" ++ args ++ ns ++ "</invoke>\n";
}

const paris = call("get_weather", city("Paris"));
const london = call("get_weather", city("London"));
const twice = call("get_weather", city("Rome") ++ city("Paris"));
const paris_line = "get_weather({\"city\":\"Paris\"})\n";
const london_line = "get_weather({\"city\":\"London\"})\n";
/// Its second tool was not offered.
const refused = open ++ paris ++ call("get_forecast", city("Rome")) ++ close;
/// Its invoke holds text outside any parameter, so the rewrite refuses it.
const broken = open ++ ns ++ "<invoke name=\"get_weather\">junk " ++ city("Rome") ++ ns ++ "</invoke>\n" ++ close;

/// What a client reads: calls, one `name(arguments)` a line, text, finish reason and indices of complete calls.
const Seen = struct { calls: std.ArrayList(u8) = .empty, content: std.ArrayList(u8) = .empty, finish: []const u8 = "", complete: []const u8 = "" };

fn read(a: Allocator, got: *const pre.Got, stream: bool) !Seen {
    var seen: Seen = .{};
    var calls: usize = 0;
    if (!stream) try std.testing.expectEqual(@as(u16, 200), got.status);
    const chunks: []const []u8 = if (stream) got.events.items else &.{got.body};
    for (chunks) |raw| {
        const payload = (try json.parse(a, raw)).ok;
        if (payload.get("tensorfold")) |block| if (block.get("complete_tool_calls")) |list| {
            seen.complete = try json.stringify(a, list, .{ .compact = true });
        };
        const choices = payload.get("choices") orelse continue;
        if (choices.array.len == 0) continue;
        const choice = choices.array[0];
        if (choice.strField("finish_reason")) |f| seen.finish = f;
        const m = choice.get(if (stream) "delta" else "message").?;
        try seen.content.appendSlice(a, m.strField("content") orelse "");
        if (m.get("tool_calls")) |list| for (list.array) |one| {
            const f = one.get("function").?;
            if (one.get("id") != null) {
                if (calls > 0) try seen.calls.appendSlice(a, ")\n");
                try seen.calls.print(a, "{s}(", .{f.strField("name").?});
                calls += 1;
            }
            try seen.calls.appendSlice(a, f.strField("arguments") orelse "");
        };
    }
    if (calls > 0) try seen.calls.appendSlice(a, ")\n");
    return seen;
}

/// What both modes should give; a whole reply withholds the call max_tokens cut, which a stream has already sent.
const Want = struct { whole: []const u8, sent: []const u8, finish: []const u8, complete: []const u8 = "" };

/// Asks for `reply` whole, then streamed in rounds of several sizes; with `cut`, max_tokens ends it there.
fn expectBoth(reply: []const u8, extra: []const u8, cut: bool, want: Want) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const settings: pre.Text = .{ .markers = reply_text.mm_markers };
    for ([_]bool{ false, true }) |thinking| {
        var tokens: std.ArrayList(u32) = .empty;
        if (thinking) {
            for ("Plan it.") |byte| try tokens.append(a, byte);
            try tokens.append(a, pre.think_end);
        }
        for (reply) |byte| try tokens.append(a, byte);
        const cap: usize = if (cut) tokens.items.len else 4096;
        if (!cut) try tokens.append(a, pre.eos);
        const body = try std.fmt.allocPrint(a, "{s},\"max_tokens\":{d}{s}", .{ request, cap, extra });
        var one = try pre.sendText(tokens.items, thinking, try std.mem.concat(a, u8, &.{ body, "}" }), settings, null);
        defer one.deinit();
        const whole = try read(a, &one, false);
        try expectEqualStrings(want.whole, whole.calls.items);
        try expectEqualStrings(want.finish, whole.finish);
        try expectEqualStrings(want.complete, whole.complete);
        for ([_]?usize{ 1, 7, null, 4096 }) |stride| {
            errdefer std.debug.print("rounds of {?d} tokens, thinking: {}, reply: {s}\n", .{ stride, thinking, reply });
            var got = try pre.sendText(tokens.items, thinking, try std.mem.concat(a, u8, &.{ body, ",\"stream\":true}" }), settings, stride);
            defer got.deinit();
            const seen = try read(a, &got, true);
            try expectEqualStrings(want.sent, seen.calls.items);
            try expectEqualStrings(whole.content.items, seen.content.items);
            try expectEqualStrings(want.finish, seen.finish);
            try expectEqualStrings(want.complete, seen.complete);
        }
    }
}

/// A reply that ends on its own makes `calls`, whole and streamed.
fn expectReply(reply: []const u8, extra: []const u8, calls: []const u8) !void {
    return expectBoth(reply, extra, false, .{ .whole = calls, .sent = calls, .finish = if (calls.len > 0) "tool_calls" else "stop" });
}

test "tool_minimax: parallel calls a line each reach a client the same, whole and streamed" {
    try expectReply("Both.\n\n" ++ open ++ paris ++ london ++ close, "", paris_line ++ london_line);
    try expectReply(open ++ paris ++ close ++ "\n" ++ open ++ london ++ close, "", paris_line ++ london_line);
    try expectReply(open ++ paris ++ london ++ close, ",\"parallel_tool_calls\":false", paris_line);
}

test "tool_minimax: a stream sends no call of a block the finished reply refuses, and both keep the block as text" {
    try expectReply("Checking.\n" ++ refused, "", "");
    try expectReply(refused ++ "\n" ++ open ++ london ++ close, "", london_line);
    try expectReply(open ++ london ++ close ++ "\n" ++ refused, "", london_line);
}

test "tool_minimax: an argument written twice streams once, with the value the finished reply keeps" {
    try expectReply(open ++ twice ++ london ++ close, "", paris_line ++ london_line);
}

test "tool_minimax: a refused block whose closer a stop string holds back to the reply's end sends no call" {
    const first = "<tool_call>\n<function=get_weather>\n<parameter=city>\nLondon\n</parameter>\n</function>\n</tool_call>\n";
    try expectReply(first ++ refused, ",\"stop\":\"</tool_call>END\"", london_line);
}

test "tool_minimax: a reply max_tokens cuts in a later call reports none of a refused block's, and only whole calls as complete" {
    const cut = "<tool_call>\n<function=get_weather>\n<parameter=city>\nLondon is lar";
    const cut_line = "get_weather({\"city\":\"London is lar)\n";
    const good = open ++ paris ++ close ++ "\n";
    try expectBoth(refused ++ "\n" ++ cut, "", true, .{ .whole = "", .sent = cut_line, .finish = "length", .complete = "[]" });
    try expectBoth(good ++ refused ++ "\n" ++ cut, "", true, .{ .whole = paris_line, .sent = paris_line ++ cut_line, .finish = "length", .complete = "[0]" });
    try expectBoth(open ++ twice ++ close ++ "\n" ++ cut, "", true, .{ .whole = paris_line, .sent = paris_line ++ cut_line, .finish = "length", .complete = "[0]" });
    try expectBoth(good ++ open ++ london, "", true, .{ .whole = paris_line, .sent = paris_line, .finish = "length", .complete = "[0]" });
}

/// The content a stream sent in rounds of one token before its last content delta.
fn earlyContent(a: Allocator, reply: []const u8) ![]const u8 {
    var tokens: std.ArrayList(u32) = .empty;
    for (reply) |byte| try tokens.append(a, byte);
    try tokens.append(a, pre.eos);
    const body = request ++ ",\"max_tokens\":4096,\"stream\":true}";
    var got = try pre.sendText(tokens.items, false, body, .{ .markers = reply_text.mm_markers }, 1);
    defer got.deinit();
    var deltas: std.ArrayList([]const u8) = .empty;
    for (got.events.items) |raw| {
        const payload = (json.parse(a, raw) catch continue).ok;
        const choices = payload.get("choices") orelse continue;
        if (choices.array.len == 0) continue;
        const delta = choices.array[0].get("delta") orelse continue;
        const text = delta.strField("content") orelse continue;
        if (text.len > 0) try deltas.append(a, try a.dupe(u8, text));
    }
    if (deltas.items.len == 0) return "";
    return std.mem.concat(a, u8, deltas.items[0 .. deltas.items.len - 1]);
}

test "tool_minimax: an opener no invoke follows is prose that streams on, and a block after it still calls" {
    const prose = "Write " ++ tool_minimax.open ++ " to call a tool, then more words follow here and here.";
    try expectReply(prose, "", "");
    try expectReply(prose ++ "\n" ++ open ++ london ++ close, "", london_line);
    try expectReply(prose ++ "\n" ++ broken ++ " after it.", "", "");
    try expectReply("\u{e9}" ++ ns ++ "\u{fc} " ++ tool_minimax.open ++ "\u{f1} m\u{e1}s " ++ ns ++ "<invoke  name=\"x\"> " ++ open ++ paris ++ close, "", paris_line);
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{ prose, prose ++ "\n" ++ open ++ london ++ close, "Say " ++ tool_minimax.open ++ "\n  " ++ prose }) |reply| {
        errdefer std.debug.print("reply: {s}\n", .{reply});
        try std.testing.expect(std.mem.indexOf(u8, try earlyContent(arena.allocator(), reply), "more words") != null);
    }
}
