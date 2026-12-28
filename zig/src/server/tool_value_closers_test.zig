//! Whole replies whose prose names a call opener first, or whose string arguments hold a closer.
const std = @import("std");
const json = @import("json");
const tool_parse = @import("tool_parse.zig");
const tool_closers = @import("tool_closers.zig");
const tool_dsml = @import("tool_dsml.zig");
const tool_dsml_stream = @import("tool_dsml_stream.zig");
const tool_ernie = @import("tool_ernie.zig");
const tool_lfm2 = @import("tool_lfm2.zig");
const Allocator = std.mem.Allocator;
const Value = json.Value;
const t = std.testing;

const D = "\u{ff5c}DSML\u{ff5c}";
const lookup = "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}}}]";

/// The calls `text` parses to, as ``name{arguments};`` each.
fn calls(a: Allocator, text: []const u8) ![]const u8 {
    const r = try tool_parse.parse(a, text, try lookupTools(a), null);
    var out: std.ArrayList(u8) = .empty;
    for (r.calls orelse &.{}) |c| {
        const f = c.get("function").?;
        try out.print(a, "{s}{s};", .{ f.strField("name").?, f.strField("arguments").? });
    }
    return out.items;
}

fn lookupTools(a: Allocator) ![]const Value {
    return (try json.parse(a, lookup)).ok.array;
}

test "pastValues finds the closer outside values and waits on one still open" {
    const text = "<v>a</c>b</v> x </c>";
    try t.expectEqual(tool_closers.Past{ .at = 16 }, tool_closers.pastValues(text, 0, "</c>", "<v>", "</v>", true));
    try t.expectEqual(tool_closers.Past{ .at = 0 }, tool_closers.pastValues("</c><v>", 0, "</c>", "<v>", "</v>", false));
    try t.expectEqual(tool_closers.Past.open, tool_closers.pastValues("<v>a</c>", 0, "</c>", "<v>", "</v>", false));
    try t.expectEqual(tool_closers.Past{ .at = 4 }, tool_closers.pastValues("<v>a</c>", 0, "</c>", "<v>", "</v>", true));
    try t.expectEqual(tool_closers.Past.none, tool_closers.pastValues("<v>a</v>", 0, "</c>", "<v>", "</v>", true));
    try t.expectEqual(tool_closers.Past{ .at = 16 }, tool_closers.pastValues("<|\"|>x}<e><|\"|>}<e>", 0, "<e>", "<|\"|>", "<|\"|>", false));
}

test "pastQuotes finds the closer outside quoted strings and their escapes" {
    try t.expectEqual(tool_closers.Past{ .at = 12 }, tool_closers.pastQuotes("f(q=\"a]<e>\")<e>", 0, "<e>", false));
    try t.expectEqual(tool_closers.Past{ .at = 14 }, tool_closers.pastQuotes("f(q='a\\'<e>b')<e>", 0, "<e>", true));
    try t.expectEqual(tool_closers.Past.open, tool_closers.pastQuotes("f(q=\"a<e>", 0, "<e>", false));
    try t.expectEqual(tool_closers.Past{ .at = 6 }, tool_closers.pastQuotes("f(q=\"a<e>", 0, "<e>", true));
}

test "DSML prose naming an opener is text, with or without the block after it" {
    const o = tool_dsml.findOpen("Use <" ++ D ++ "tool_calls> then", 0).?;
    try t.expectEqual(@as(?bool, true), tool_dsml.named("Use <" ++ D ++ "tool_calls> then", o, o.at, true));
    try t.expectEqual(@as(?bool, null), tool_dsml.named("Use <" ++ D ++ "tool_calls> then", o, o.at, false));
    const block = "<" ++ D ++ "tool_calls>\n<" ++ D ++ "invoke name=\"lookup\">";
    try t.expectEqual(@as(?bool, false), tool_dsml.named(block, tool_dsml.findOpen(block, 0).?, 0, false));
    try t.expectEqual(@as(?bool, null), tool_dsml.named("<" ++ D ++ "tool_calls>\n<" ++ D ++ "inv", tool_dsml.findOpen(block, 0).?, 0, false));
}

test "a whole reply's call follows prose that names its opener" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const want = "lookup{\"q\":\"x\"};";
    const spellings = [_][3][]const u8{ .{ "tool_calls", "invoke", "parameter" }, .{ " calls", " invoke", " parameter" }, .{ "function_calls", "invoke", " parameter" } };
    inline for (spellings) |sp| {
        const opener = "<" ++ D ++ sp[0] ++ ">";
        const block = opener ++ "\n<" ++ D ++ sp[1] ++ " name=\"lookup\">\n<" ++ D ++ sp[2] ++ " name=\"q\" string=\"true\">x</" ++ D ++ sp[2] ++ ">\n</" ++ D ++ sp[1] ++ ">\n</" ++ D ++ sp[0] ++ ">";
        try t.expectEqualStrings(want, try calls(a, "I will emit " ++ opener ++ " now:\n" ++ block));
        try t.expectEqualStrings(want, try calls(a, "Use " ++ opener ++ " or " ++ opener ++ " here.\n" ++ block));
    }
    const named = "I will emit <" ++ D ++ "tool_calls> now:\n";
    try t.expectEqualStrings(want, try calls(a, named ++ "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": \"x\"}}\n</tool_call>"));
    try t.expectEqualStrings(want, try calls(a, named ++ "<|tool_call>call:lookup{q:<|\"|>x<|\"|>}<tool_call|>"));
    const ernie = "<tool_call>\n<invoke name=\"lookup\"><parameter name=\"q\">x</parameter></invoke>\n</tool_call>";
    try t.expectEqualStrings(want, try calls(a, try tool_ernie.dsml(a, "I will emit <tool_call> now:\n" ++ ernie, try lookupTools(a), true)));
    try t.expectEqualStrings(want, try calls(a, try tool_ernie.dsml(a, "Use <tool_call> or <tool_call> here.\n" ++ ernie, try lookupTools(a), true)));
    const lfm2 = "<|tool_call_start|>[lookup(q=\"x\")]<|tool_call_end|>";
    try t.expectEqualStrings(want, try calls(a, try tool_lfm2.dsml(a, "I will emit <|tool_call_start|> now:\n" ++ lfm2, try lookupTools(a), true)));
}

test "a whole reply's string argument may hold its envelope's closer" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dsml_pre = "<" ++ D ++ "tool_calls>\n<" ++ D ++ "invoke name=\"lookup\">\n<" ++ D ++ "parameter name=\"q\" string=\"true\">a";
    const dsml_post = "b</" ++ D ++ "parameter>\n</" ++ D ++ "invoke>\n</" ++ D ++ "tool_calls>";
    try t.expectEqualStrings("lookup{\"q\":\"a</" ++ D ++ "invoke>b\"};", try calls(a, dsml_pre ++ "</" ++ D ++ "invoke>" ++ dsml_post));
    try t.expectEqualStrings("lookup{\"q\":\"a</" ++ D ++ "tool_calls>b\"};", try calls(a, dsml_pre ++ "</" ++ D ++ "tool_calls>" ++ dsml_post));
    try t.expectEqualStrings("lookup{\"q\":\"a<tool_call|>b\"};", try calls(a, "<|tool_call>call:lookup{q:<|\"|>a<tool_call|>b<|\"|>}<tool_call|>"));
    const ns = "<tools:tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a</tools:tool_call>b\"}}</tools:tool_call>";
    try t.expectEqualStrings("lookup{\"q\":\"a</tools:tool_call>b\"};", try calls(a, "Sure.\n" ++ ns));
    const ernie = "<tool_call>\n<invoke name=\"lookup\"><parameter name=\"q\">a</tool_call>b</parameter></invoke>\n</tool_call>";
    try t.expectEqualStrings("lookup{\"q\":\"a</tool_call>b\"};", try calls(a, try tool_ernie.dsml(a, ernie, try lookupTools(a), true)));
    const lfm2 = "<|tool_call_start|>[lookup(q=\"a<|tool_call_end|>b\")]<|tool_call_end|>";
    try t.expectEqualStrings("lookup{\"q\":\"a<|tool_call_end|>b\"};", try calls(a, try tool_lfm2.dsml(a, lfm2, try lookupTools(a), true)));
}

test "a stream's open ERNIE or LFM2 value holds back the closer it holds" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ernie = "Sure.<tool_call>\n<invoke name=\"lookup\"><parameter name=\"q\">a</tool_call>b";
    try t.expectEqualStrings("Sure.", try tool_ernie.dsml(a, ernie, try lookupTools(a), false));
    const lfm2 = "Sure.<|tool_call_start|>[lookup(q=\"a<|tool_call_end|>b";
    try t.expectEqualStrings("Sure.", try tool_lfm2.dsml(a, lfm2, try lookupTools(a), false));
}

/// The Streamer fields ``tool_dsml_stream.refused`` reads.
const Reading = struct { dsml: tool_dsml_stream.Dsml = .{}, dsml_searched: usize = 0, finished: bool = false };

test "a stream reads a refused DSML block on past its values, and past prose naming its opener" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (&tool_dsml.spellings) |*sp| {
        var r: Reading = .{ .dsml = .{ .sp = sp } };
        const open = try std.mem.concat(a, u8, &.{ sp.open, "note\n", sp.invoke_open, "lookup\">", sp.param_open, "q\" string=\"true\">a", sp.close });
        try t.expectEqual(tool_dsml_stream.Refused.wait, tool_dsml_stream.refused(&r, open, 0));
        const closed = try std.mem.concat(a, u8, &.{ open, "b", sp.param_close, sp.invoke_close, sp.close, " Done." });
        try t.expectEqual(tool_dsml_stream.Refused{ .closed = closed.len - 6 }, tool_dsml_stream.refused(&r, closed, 0));
        var prose: Reading = .{ .dsml = .{ .sp = sp } };
        const named = try std.mem.concat(a, u8, &.{ "Use ", sp.open, " or ", sp.open, " here." });
        try t.expectEqual(tool_dsml_stream.Refused{ .named = 4 + sp.open.len }, tool_dsml_stream.refused(&prose, named, 4));
    }
}
