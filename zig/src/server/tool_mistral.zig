//! Rewrites Mistral 5 `[TOOL_CALLS]` blocks into `<tool_call>` JSON so tool_parse and SSE streaming handle them.
const std = @import("std");
const json = @import("json");
const reply_code = @import("reply_code.zig");
const reply_text = @import("reply_text.zig");
const scan = @import("tool_mistral_scan.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const open = scan.open;
pub const envelopeEnd = scan.envelopeEnd;
const skipSpaces = scan.skipSpaces;
const scanJson = scan.scanJson;
const scanSingle = scan.scanSingle;

fn isHex(ch: u8) bool {
    return (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f') or (ch >= 'A' and ch <= 'F');
}

fn toolNameMatches(tools: []const Value, name: []const u8) bool {
    if (name.len == 0) return false;
    for (tools) |tool| {
        if (tool != .object) continue;
        if (tool.object.get("function")) |fv| if (fv == .object) {
            if (fv.object.get("name")) |nv| if (nv == .string and std.mem.eql(u8, nv.string, name)) return true;
        };
        if (tool.object.get("name")) |nv| if (nv == .string and std.mem.eql(u8, nv.string, name)) return true;
    }
    return false;
}

/// Resolve `raw_name` against offered `tools`, stripping an accidental trailing `call_[0-9a-f]{12,}` suffix if.
fn offeredTool(tools: []const Value, raw_name: []const u8) ?[]const u8 {
    if (toolNameMatches(tools, raw_name)) return raw_name;
    if (std.mem.lastIndexOf(u8, raw_name, "call_")) |idx| {
        const suffix = raw_name[idx + 5 ..];
        if (idx > 0 and suffix.len >= 12) {
            var all_hex = true;
            for (suffix) |ch| if (!isHex(ch)) {
                all_hex = false;
                break;
            };
            if (all_hex) {
                const base = reply_text.pyStrip(raw_name[0..idx]);
                if (toolNameMatches(tools, base)) return base;
            }
        }
    }
    return null;
}

fn appendJsonString(a: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    try out.append(a, '"');
    for (s) |ch| switch (ch) {
        '"' => try out.appendSlice(a, "\\\""),
        '\\' => try out.appendSlice(a, "\\\\"),
        '\n' => try out.appendSlice(a, "\\n"),
        '\r' => try out.appendSlice(a, "\\r"),
        '\t' => try out.appendSlice(a, "\\t"),
        else => if (ch < 0x20) {
            var buf: [6]u8 = undefined;
            const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{ch}) catch unreachable;
            try out.appendSlice(a, esc);
        } else try out.append(a, ch),
    };
    try out.append(a, '"');
}

const bare_args = @import("tool_mistral_bare.zig");

/// Rewrite complete Mistral `[TOOL_CALLS]` blocks for offered tools into `<tool_call>` JSON blocks.
pub fn rewrite(a: Allocator, text: []const u8, tools: []const Value, finished: bool) Allocator.Error![]const u8 {
    if (tools.len == 0) return text;
    var next = reply_text.findTag(text, 0, open);
    var pending: ?usize = null;
    var out: std.ArrayList(u8) = .empty;
    var pos: usize = 0;
    var rewrote = false;
    var code: reply_code.Scanner = .{};

    while (next) |at| {
        switch (code.check(text, at, finished)) {
            .skip => |to| {
                next = reply_text.findTag(text, to, open);
                continue;
            },
            .pending => break, // The bare scanner also checks Markdown spans.
            .outside => {},
        }

        const body_start = skipSpaces(text, at + open.len);
        if (body_start >= text.len) {
            if (!finished) pending = at;
            break;
        }

        // Legacy Mistral array syntax: `[TOOL_CALLS][{"name":...,"arguments":...}]`
        if (text[body_start] == '[') {
            const arr_end = switch (try scanJson(a, text, body_start)) {
                .end => |v| v,
                .broken => |next_tc| {
                    next = reply_text.findTag(text, next_tc, open);
                    continue;
                },
                .incomplete => {
                    if (!finished) pending = at;
                    break;
                },
            };
            const raw_arr = text[body_start..arr_end];
            if (json.parse(a, raw_arr)) |parsed| switch (parsed) {
                .ok => |val| if (val == .array and val.array.len > 0) {
                    var all_offered = true;
                    for (val.array) |item| {
                        const raw_n = if (item == .object) (if (item.object.get("name")) |nv| (if (nv == .string) nv.string else "") else "") else "";
                        if (offeredTool(tools, raw_n) == null) {
                            all_offered = false;
                            break;
                        }
                    }
                    if (all_offered) {
                        try out.appendSlice(a, try bare_args.rewrite(a, text[pos..at], tools, true));
                        for (val.array) |item| {
                            const raw_n = item.object.get("name").?.string;
                            const name = offeredTool(tools, raw_n).?;
                            const args_s = if (item.object.get("arguments")) |args_v|
                                (if (args_v == .string) args_v.string else (json.stringify(a, args_v, .{ .ascii = false }) catch return error.OutOfMemory))
                            else
                                "{}";
                            try out.appendSlice(a, "<tool_call>{\"name\":");
                            try appendJsonString(a, &out, name);
                            try out.appendSlice(a, ",\"arguments\":");
                            try out.appendSlice(a, args_s);
                            try out.appendSlice(a, "}</tool_call>");
                        }
                        pos = arr_end;
                        rewrote = true;
                        next = reply_text.findTag(text, pos, open);
                        continue;
                    }
                },
                else => {},
            } else |_| {}
            next = reply_text.findTag(text, arr_end, open);
            continue;
        }

        switch (try scanSingle(a, text, body_start, finished)) {
            .pending => {
                pending = at;
                break;
            },
            .skip => |next_from| {
                next = reply_text.findTag(text, next_from, open);
                continue;
            },
            .parsed => |call| {
                if (offeredTool(tools, call.name)) |resolved| {
                    try out.appendSlice(a, try bare_args.rewrite(a, text[pos..at], tools, true));
                    try out.appendSlice(a, "<tool_call>{\"name\":");
                    try appendJsonString(a, &out, resolved);
                    try out.appendSlice(a, ",\"arguments\":");
                    try out.appendSlice(a, call.args_json);
                    try out.appendSlice(a, "}</tool_call>");
                    pos = call.end;
                    rewrote = true;
                    next = reply_text.findTag(text, pos, open);
                    continue;
                }
                next = reply_text.findTag(text, call.end, open);
                continue;
            },
        }
    }

    const tail = text[pos..];
    // Limit bare headers at unresolved markers, but let their JSON cross that limit.
    const fixed_tail = try bare_args.rewriteBefore(a, tail, tools, finished, (pending orelse text.len) - pos);
    if (!rewrote) return fixed_tail;
    try out.appendSlice(a, fixed_tail);
    return out.items;
}

test {
    _ = bare_args;
}

test "tool_mistral: standard, parallel, CALL_ID, parenthesized, bare JSON, and safety" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a,
        \\[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}},{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}},{"type":"function","function":{"name":"eval","parameters":{"type":"object","properties":{"language":{"type":"string"},"code":{"type":"string"}}}}}]
    )).ok;

    const single = "Let me check.[TOOL_CALLS]read[ARGS]{\"path\":\"/tmp/a.txt\"}";
    const r1 = try rewrite(a, single, tools.array, true);
    const p1 = try @import("tool_parse.zig").parse(a, r1, tools.array, null);
    try std.testing.expectEqualStrings("Let me check.", p1.content);
    try std.testing.expectEqual(@as(usize, 1), p1.calls.?.len);
    try std.testing.expectEqualStrings("read", p1.calls.?[0].get("function").?.get("name").?.string);

    const parallel = "[TOOL_CALLS]read[CALL_ID]abc123456[ARGS]{\"path\":\"x\"}[TOOL_CALLS]bash[ARGS]{\"command\":\"echo {hi}\"}";
    const r2 = try rewrite(a, parallel, tools.array, true);
    const p2 = try @import("tool_parse.zig").parse(a, r2, tools.array, null);
    try std.testing.expectEqual(@as(usize, 2), p2.calls.?.len);
    try std.testing.expectEqualStrings("bash", p2.calls.?[1].get("function").?.get("name").?.string);

    const paren = "[TOOL_CALLS]eval({\"language\":\"js\",\"code\":\"1+1\"})";
    const r3 = try rewrite(a, paren, tools.array, true);
    const p3 = try @import("tool_parse.zig").parse(a, r3, tools.array, null);
    try std.testing.expectEqual(@as(usize, 1), p3.calls.?.len);
    try std.testing.expectEqualStrings("eval", p3.calls.?[0].get("function").?.get("name").?.string);
    try std.testing.expectEqualStrings("{\"language\":\"js\",\"code\":\"1+1\"}", p3.calls.?[0].get("function").?.get("arguments").?.string);

    const bare = "[TOOL_CALLS]read{\"path\":\"/etc/hosts\"}";
    const r4 = try rewrite(a, bare, tools.array, true);
    const p4 = try @import("tool_parse.zig").parse(a, r4, tools.array, null);
    try std.testing.expectEqual(@as(usize, 1), p4.calls.?.len);
    try std.testing.expectEqualStrings("read", p4.calls.?[0].get("function").?.get("name").?.string);

    // Trailing glued chat-completions API call_id on an offered tool name recovers cleanly.
    const glued = "[TOOL_CALLS]evalcall_5d2f0b6d9a1c4e8f123456[ARGS]{\"language\":\"js\",\"code\":\"2\"}";
    const r5 = try rewrite(a, glued, tools.array, true);
    const p5 = try @import("tool_parse.zig").parse(a, r5, tools.array, null);
    try std.testing.expectEqual(@as(usize, 1), p5.calls.?.len);
    try std.testing.expectEqualStrings("eval", p5.calls.?[0].get("function").?.get("name").?.string);

    // Unoffered tool names (even after stripping call_id) must NEVER leak synthetic <tool_call> tags.
    const bad = "[TOOL_CALLS]eval.jscall_5d2f0b6d9a1c4e8f123456[ARGS]{\"language\":\"js\"}";
    const r6 = try rewrite(a, bad, tools.array, true);
    try std.testing.expectEqualStrings(bad, r6);
    try std.testing.expect(std.mem.indexOf(u8, r6, "<tool_call>") == null);

    // Streaming partial holdback on both [ARGS] and parenthesized forms.
    const partial_args = "Checking.[TOOL_CALLS]read[ARGS]{\"path\":\"/tmp";
    try std.testing.expectEqualStrings(partial_args, try rewrite(a, partial_args, tools.array, false));
    const partial_paren = "Run.[TOOL_CALLS]eval({\"language\":\"js\"";
    try std.testing.expectEqualStrings(partial_paren, try rewrite(a, partial_paren, tools.array, false));

    // Unbalanced JSON containers in call #1 must not swallow subsequent valid [TOOL_CALLS] blocks.
    const broken_first = "[TOOL_CALLS]eval[ARGS]{\"a\":[{\"x\":\"1\"}[TOOL_CALLS]read[ARGS]{\"path\":\"package.json\"}";
    const r7 = try rewrite(a, broken_first, tools.array, true);
    const p7 = try @import("tool_parse.zig").parse(a, r7, tools.array, null);
    try std.testing.expectEqual(@as(usize, 1), p7.calls.?.len);
    try std.testing.expectEqualStrings("read", p7.calls.?[0].get("function").?.get("name").?.string);

    // Literal [TOOL_CALLS] inside a valid JSON string argument must not abort scanning.
    const tag_in_str = "[TOOL_CALLS]read[ARGS]{\"path\":\"a[TOOL_CALLS]b\"}";
    const r8 = try rewrite(a, tag_in_str, tools.array, true);
    const p8 = try @import("tool_parse.zig").parse(a, r8, tools.array, null);
    try std.testing.expectEqual(@as(usize, 1), p8.calls.?.len);
    try std.testing.expectEqualStrings("read", p8.calls.?[0].get("function").?.get("name").?.string);

    // A marker inside a valid JSON string remains part of that argument.
    const embedded = "[TOOL_CALLS]read[ARGS]{\"path\":\"literal [TOOL_CALLS]read[ARGS]{\\\"path\\\":\\\"example\\\"}\"}";
    const r9 = try rewrite(a, embedded, tools.array, true);
    const p9 = try @import("tool_parse.zig").parse(a, r9, tools.array, null);
    try std.testing.expectEqual(@as(usize, 1), p9.calls.?.len);

    // An unfinished quoted value never becomes a second standalone call.
    const unfinished = "[TOOL_CALLS]read[ARGS]{\"path\":\"literal [TOOL_CALLS]read[ARGS]{\\\"path\\\":\\\"example\\\"}";
    try std.testing.expectEqualStrings(unfinished, try rewrite(a, unfinished, tools.array, true));
}

test "tool_mistral: rejected markers do not hide bare calls" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"name\":\"lookup\"}]")).ok.array;
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "Text. `[TOOL_CALLS]`\nlookup[ARGS]{\"q\":\"second\"}", "Text. `[TOOL_CALLS]`", "{\"q\":\"second\"}" },
        .{ "Text.\nlookup[ARGS]{\"q\":\"literal [TOOL_CALLS]\"}", "Text.", "{\"q\":\"literal [TOOL_CALLS]\"}" },
        .{ "Text. [TOOL_CALLS]not a call\nlookup[ARGS]{\"q\":\"second\"}", "Text. [TOOL_CALLS]not a call", "{\"q\":\"second\"}" },
    };
    for (cases) |case| {
        const text, const content, const args = case;
        for ([_]bool{ false, true }) |finished| {
            const parsed = try @import("tool_parse.zig").parse(a, try rewrite(a, text, tools, finished), tools, null);
            try std.testing.expectEqualStrings(content, parsed.content);
            const calls = parsed.calls orelse return error.TestExpectedEqual;
            try std.testing.expectEqual(@as(usize, 1), calls.len);
            const function = calls[0].get("function").?;
            try std.testing.expectEqualStrings("lookup", function.strField("name").?);
            try std.testing.expectEqualStrings(args, function.strField("arguments").?);
        }
    }
}
