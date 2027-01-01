//! Rewrites Mistral 5 `[TOOL_CALLS]` blocks into `<tool_call>` JSON so tool_parse and SSE streaming handle them.
const std = @import("std");
const json = @import("json");
const reply_code = @import("reply_code.zig");
const reply_text = @import("reply_text.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const open = "[TOOL_CALLS]";
const args_tag = "[ARGS]";
const id_tag = "[CALL_ID]";
const simd_lanes = 16;
const SimdVec = @Vector(simd_lanes, u8);
const hex_digits = "0123456789abcdef";

fn findJsonEscape(s: []const u8, start: usize) usize {
    var i = start;
    while (s.len - i >= simd_lanes) : (i += simd_lanes) {
        const blk: SimdVec = s[i..][0..simd_lanes].*;
        const hit = (blk == @as(SimdVec, @splat('"'))) |
            (blk == @as(SimdVec, @splat('\\'))) |
            (blk < @as(SimdVec, @splat(0x20)));
        const bits: u16 = @bitCast(hit);
        if (bits != 0) return i + @ctz(bits);
    }
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (ch == '"' or ch == '\\' or ch < 0x20) return i;
    }
    return s.len;
}

fn findSingleBreak(text: []const u8, start: usize, saw_id: bool) ?usize {
    var i = start;
    if (saw_id) {
        while (text.len - i >= simd_lanes) : (i += simd_lanes) {
            const blk: SimdVec = text[i..][0..simd_lanes].*;
            const hit = (blk == @as(SimdVec, @splat('['))) | (blk == @as(SimdVec, @splat('\n')));
            const bits: u16 = @bitCast(hit);
            if (bits != 0) return i + @ctz(bits);
        }
        while (i < text.len) : (i += 1) {
            if (text[i] == '[' or text[i] == '\n') return i;
        }
        return null;
    }
    while (text.len - i >= simd_lanes) : (i += simd_lanes) {
        const blk: SimdVec = text[i..][0..simd_lanes].*;
        const hit = (blk == @as(SimdVec, @splat('['))) |
            (blk == @as(SimdVec, @splat('('))) |
            (blk == @as(SimdVec, @splat('{'))) |
            (blk == @as(SimdVec, @splat('\n')));
        const bits: u16 = @bitCast(hit);
        if (bits != 0) return i + @ctz(bits);
    }
    while (i < text.len) : (i += 1) {
        switch (text[i]) {
            '[', '(', '{', '\n' => return i,
            else => {},
        }
    }
    return null;
}

fn skipSpaces(text: []const u8, start: usize) usize {
    var i = start;
    while (i < text.len and (text[i] == ' ' or text[i] == '\t' or text[i] == '\r' or text[i] == '\n')) : (i += 1) {}
    return i;
}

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

const JsonScan = union(enum) { end: usize, broken: usize, incomplete };

/// Scan one JSON object or array, resyncing on syntax errors without breaking unfinished strings.
fn scanJson(a: Allocator, text: []const u8, start: usize) Allocator.Error!JsonScan {
    if (start >= text.len) return .incomplete;
    if (text[start] != '{' and text[start] != '[') return .{ .broken = start };
    var scanner = std.json.Scanner.initCompleteInput(a, text[start..]);
    defer scanner.deinit();
    scanner.skipValue() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.UnexpectedEndOfInput => return .incomplete,
        error.SyntaxError => {
            const at = start + scanner.cursor;
            // The marker's opening bracket may itself have been read as JSON.
            const from = @max(start, at -| (open.len - 1));
            const marker = reply_text.findTag(text, from, open) orelse return .{ .broken = at };
            return .{ .broken = marker };
        },
    };
    return .{ .end = start + scanner.cursor };
}

fn appendJsonString(a: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    try out.ensureUnusedCapacity(a, s.len + 2);
    out.appendAssumeCapacity('"');
    var i: usize = 0;
    while (i < s.len) {
        const next = findJsonEscape(s, i);
        if (next > i) try out.appendSlice(a, s[i..next]);
        if (next == s.len) break;
        const ch = s[next];
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            else => try out.appendSlice(a, &.{ '\\', 'u', '0', '0', hex_digits[ch >> 4], hex_digits[ch & 0xf] }),
        }
        i = next + 1;
    }
    try out.append(a, '"');
}

const ParsedCall = struct {
    name: []const u8,
    args_json: []const u8,
    end: usize,
};

const ScanResult = union(enum) {
    parsed: ParsedCall,
    pending,
    skip: usize,
};

/// Scan one non-array Mistral call after `[TOOL_CALLS]`: `[ARGS]{...}`, `({...})`, or bare `{...}`.
fn scanSingle(a: Allocator, text: []const u8, body_start: usize, finished: bool) Allocator.Error!ScanResult {
    var i = body_start;
    var saw_id = false;
    while (findSingleBreak(text, i, saw_id)) |hit| : (i += 1) {
        i = hit;
        if (std.mem.startsWith(u8, text[i..], open)) return .{ .skip = i };
        if (std.mem.startsWith(u8, text[i..], id_tag)) {
            saw_id = true;
            i += id_tag.len - 1;
            continue;
        }
        if (std.mem.startsWith(u8, text[i..], args_tag)) {
            const header = text[body_start..i];
            const name_raw = if (std.mem.indexOf(u8, header, id_tag)) |idp|
                reply_text.pyStrip(header[0..idp])
            else
                reply_text.pyStrip(header);
            const js = skipSpaces(text, i + args_tag.len);
            if (js >= text.len) return if (finished) .{ .skip = text.len } else .pending;
            if (text[js] != '{') return .{ .skip = js };
            return switch (try scanJson(a, text, js)) {
                .end => |je| .{ .parsed = .{ .name = name_raw, .args_json = text[js..je], .end = je } },
                .broken => |next_tc| .{ .skip = next_tc },
                .incomplete => if (finished) .{ .skip = text.len } else .pending,
            };
        }
        if (!saw_id and text[i] == '(') {
            const name_raw = reply_text.pyStrip(text[body_start..i]);
            const js = skipSpaces(text, i + 1);
            if (js >= text.len) return if (finished) .{ .skip = text.len } else .pending;
            if (text[js] != '{') return .{ .skip = js };
            const je = switch (try scanJson(a, text, js)) {
                .end => |v| v,
                .broken => |next_tc| return .{ .skip = next_tc },
                .incomplete => return if (finished) .{ .skip = text.len } else .pending,
            };
            const after = skipSpaces(text, je);
            if (after >= text.len) return if (finished) .{ .parsed = .{ .name = name_raw, .args_json = text[js..je], .end = je } } else .pending;
            if (text[after] == ')') return .{ .parsed = .{ .name = name_raw, .args_json = text[js..je], .end = after + 1 } };
            return .{ .skip = after };
        }
        if (!saw_id and text[i] == '{') {
            const name_raw = reply_text.pyStrip(text[body_start..i]);
            return switch (try scanJson(a, text, i)) {
                .end => |je| .{ .parsed = .{ .name = name_raw, .args_json = text[i..je], .end = je } },
                .broken => |next_tc| .{ .skip = next_tc },
                .incomplete => if (finished) .{ .skip = text.len } else .pending,
            };
        }
        if (text[i] == '\n') return .{ .skip = i + 1 };
    }
    return if (finished) .{ .skip = text.len } else .pending;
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
                        if (!rewrote) try out.ensureTotalCapacity(a, text.len + 64);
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
                    if (!rewrote) try out.ensureTotalCapacity(a, text.len + 64);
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

test "tool_mistral: SIMD scanSingle and appendJsonString match scalar oracle across 16B offsets" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Verify appendJsonString byte parity across control chars, quotes, backslashes, and SIMD boundaries.
    const raw = "0123456789abcdef\x00\x08\x0b\x1f\"\\\n\r\t0123456789abcdefXYZ";
    var out: std.ArrayList(u8) = .empty;
    try appendJsonString(a, &out, raw);
    try std.testing.expectEqualStrings(
        "\"0123456789abcdef\\u0000\\u0008\\u000b\\u001f\\\"\\\\\\n\\r\\t0123456789abcdefXYZ\"",
        out.items,
    );

    // Long tool name and long CALL_ID spanning >32B SIMD chunks with decoy '[' characters.
    const long_name = "long_offered_tool_name_past_thirty_two_bytes";
    const tools = (try json.parse(a, "[{\"name\":\"" ++ long_name ++ "\"}]")).ok.array;
    const with_id = "[TOOL_CALLS]" ++ long_name ++ "[CALL_ID]id_0123456789abcdef_x(not_paren){not_brace}[ARGS]{\"ok\":true}";
    const rew = try rewrite(a, with_id, tools, true);
    const parsed = try @import("tool_parse.zig").parse(a, rew, tools, null);
    try std.testing.expectEqual(@as(usize, 1), parsed.calls.?.len);
    const func = parsed.calls.?[0].get("function").?;
    try std.testing.expectEqualStrings(long_name, func.strField("name").?);
    try std.testing.expectEqualStrings("{\"ok\":true}", func.strField("arguments").?);
}
