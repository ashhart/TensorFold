//! Recovers bare Mistral `name[ARGS]{...}` calls when `[TOOL_CALLS]` was omitted for an offered tool.
const std = @import("std");
const json = @import("json");
const reply_code = @import("reply_code.zig");
const reply_text = @import("reply_text.zig");
const tool_mistral = @import("tool_mistral.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

const args_tag = "[ARGS]";
const id_tag = "[CALL_ID]";

// Cap speculative lookbehind without narrowing the final parser's grammar.
const pending_id_bytes = 256;
const pending_space_bytes = 32;
/// Longest tool-name prefix the holdback tries (tool_loop_guard.zig's name cap), so long names stay linear.
pub const pending_name_bytes = 256;

fn skipSpaces(text: []const u8, start: usize) usize {
    var i = start;
    while (i < text.len and (text[i] == ' ' or text[i] == '\t' or text[i] == '\r' or text[i] == '\n')) : (i += 1) {}
    return i;
}

fn trimInlineEnd(s: []const u8) []const u8 {
    var end = s.len;
    while (end > 0 and (s[end - 1] == ' ' or s[end - 1] == '\t')) : (end -= 1) {}
    return s[0..end];
}

fn isHex(ch: u8) bool {
    return (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f') or (ch >= 'A' and ch <= 'F');
}

fn isBoundary(ch: u8) bool {
    return ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n' or ch == ']' or ch == '}' or ch == '>';
}

fn hasWhitespace(s: []const u8) bool {
    for (s) |ch| if (ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n') return true;
    return false;
}

fn toolNameOf(tool: Value) ?[]const u8 {
    if (tool != .object) return null;
    if (tool.object.get("function")) |fv| if (fv == .object) {
        if (fv.object.get("name")) |nv| if (nv == .string and nv.string.len > 0) return nv.string;
    };
    if (tool.object.get("name")) |nv| if (nv == .string and nv.string.len > 0) return nv.string;
    return null;
}

const MatchedName = struct { start: usize, name: []const u8 };

fn matchDirectSuffix(prefix: []const u8, tools: []const Value) ?MatchedName {
    var best: ?MatchedName = null;
    for (tools) |tool| {
        const name = toolNameOf(tool) orelse continue;
        if (name.len > prefix.len) continue;
        if (!std.mem.endsWith(u8, prefix, name)) continue;
        const start = prefix.len - name.len;
        if (start > 0 and !isBoundary(prefix[start - 1])) continue;
        if (best == null or name.len > best.?.name.len) {
            best = .{ .start = start, .name = name };
        }
    }
    return best;
}

fn matchPrefix(prefix: []const u8, tools: []const Value) ?MatchedName {
    var head = trimInlineEnd(prefix);
    const line_start = if (std.mem.lastIndexOfScalar(u8, head, '\n')) |nl| nl + 1 else 0;
    if (std.mem.lastIndexOf(u8, head[line_start..], id_tag)) |rel| {
        const id_pos = line_start + rel;
        const call_id = head[id_pos + id_tag.len ..];
        if (call_id.len == 0 or hasWhitespace(call_id)) return null;
        head = trimInlineEnd(head[0..id_pos]);
    }
    if (matchDirectSuffix(head, tools)) |m| return m;
    if (std.mem.lastIndexOf(u8, head[line_start..], "call_")) |rel| {
        const idx = line_start + rel;
        const suffix = head[idx + 5 ..];
        if (idx > line_start and suffix.len >= 12) {
            var all_hex = true;
            for (suffix) |ch| if (!isHex(ch)) {
                all_hex = false;
                break;
            };
            if (all_hex) return matchDirectSuffix(trimInlineEnd(head[0..idx]), tools);
        }
    }
    return null;
}

const ObjScan = union(enum) { end: usize, broken, incomplete };

fn scanObject(a: Allocator, text: []const u8, start: usize) Allocator.Error!ObjScan {
    if (start >= text.len) return .incomplete;
    if (text[start] != '{') return .broken;
    var scanner = std.json.Scanner.initCompleteInput(a, text[start..]);
    defer scanner.deinit();
    scanner.skipValue() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.UnexpectedEndOfInput => return .incomplete,
        error.SyntaxError => return .broken,
    };
    return .{ .end = start + scanner.cursor };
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

/// Earliest suffix that can still become a bare header when more bytes arrive.
pub fn pendingStart(text: []const u8, tools: []const Value) usize {
    var max_name: usize = 0;
    for (tools) |tool| {
        if (toolNameOf(tool)) |name| max_name = @max(max_name, name.len);
    }
    if (max_name == 0) return text.len;
    const end = text.len - reply_text.partialTag(text, args_tag);
    const limit = max_name + id_tag.len + pending_id_bytes + 2 * pending_space_bytes;
    // Include the byte before the window so truncation cannot invent a boundary.
    const base = end -| (limit + 1);
    const head = trimInlineEnd(text[base..end]);
    var start = text.len;
    var word_start = head.len;
    while (word_start > 0 and !hasWhitespace(head[word_start - 1 .. word_start])) word_start -= 1;
    const word = head[word_start..];
    if (@import("builtin").is_test) @import("tool_scan_work.zig").add(word.len);
    if (std.mem.lastIndexOf(u8, word, id_tag)) |rel| {
        const id = word_start + rel;
        if (matchDirectSuffix(trimInlineEnd(head[0..id]), tools)) |m| start = m.start;
    }
    const partial_id = reply_text.partialTag(head, id_tag);
    if (partial_id != 0) if (matchDirectSuffix(trimInlineEnd(head[0 .. head.len - partial_id]), tools)) |m| {
        start = @min(start, m.start);
    };
    if (std.mem.lastIndexOf(u8, word, "call_")) |rel| {
        const at = word_start + rel;
        for (head[at + "call_".len ..]) |ch| {
            if (!isHex(ch)) break;
        } else if (matchDirectSuffix(trimInlineEnd(head[0..at]), tools)) |m| {
            start = @min(start, m.start);
        }
    }
    const glued = reply_text.partialTag(head, "call_");
    if (glued != 0) if (matchDirectSuffix(trimInlineEnd(head[0 .. head.len - glued]), tools)) |m| {
        start = @min(start, m.start);
    };

    for (tools) |tool| {
        const name = toolNameOf(tool) orelse continue;
        var n = @min(name.len, head.len, pending_name_bytes);
        while (n > 0) : (n -= 1) {
            const at = head.len - n;
            if (at > 0 and !isBoundary(head[at - 1])) continue;
            if (@import("builtin").is_test) @import("tool_scan_work.zig").add(n);
            if (std.mem.eql(u8, head[at..], name[0..n])) {
                start = @min(start, at);
                break;
            }
        }
    }
    if (start == text.len) return start;
    if (start == 0 and base != 0 and !isBoundary(text[base - 1])) return text.len;
    return base + start;
}

/// Rewrite bare `offered_tool[ARGS]{...}` blocks outside code spans into `<tool_call>` JSON blocks.
pub fn rewrite(a: Allocator, text: []const u8, tools: []const Value, finished: bool) Allocator.Error![]const u8 {
    return rewriteBefore(a, text, tools, finished, text.len);
}

pub fn rewriteBefore(a: Allocator, text: []const u8, tools: []const Value, finished: bool, cutoff: usize) Allocator.Error![]const u8 {
    if (tools.len == 0) return text;
    var args_at = reply_text.findTag(text, 0, args_tag) orelse return text;
    var out: std.ArrayList(u8) = .empty;
    var pos: usize = 0;
    var rewrote = false;
    var code: reply_code.Scanner = .{};

    while (args_at < cutoff) {
        switch (code.check(text, args_at, finished)) {
            .skip => |to| {
                args_at = reply_text.findTag(text, to, args_tag) orelse break;
                continue;
            },
            .pending => break,
            .outside => {},
        }

        const matched = matchPrefix(text[pos..args_at], tools) orelse {
            args_at = reply_text.findTag(text, args_at + args_tag.len, args_tag) orelse break;
            continue;
        };
        const call_start = pos + matched.start;
        const js = skipSpaces(text, args_at + args_tag.len);
        if (js >= text.len) {
            if (!finished) {
                try out.appendSlice(a, text[pos..call_start]);
                try out.appendSlice(a, tool_mistral.open);
                try out.appendSlice(a, text[call_start..]);
                pos = text.len;
                rewrote = true;
            }
            break;
        }
        switch (try scanObject(a, text, js)) {
            .end => |je| {
                try out.appendSlice(a, text[pos..call_start]);
                try out.appendSlice(a, "<tool_call>{\"name\":");
                try appendJsonString(a, &out, matched.name);
                try out.appendSlice(a, ",\"arguments\":");
                try out.appendSlice(a, text[js..je]);
                try out.appendSlice(a, "}</tool_call>");
                pos = je;
                rewrote = true;
                args_at = reply_text.findTag(text, pos, args_tag) orelse break;
            },
            .incomplete => {
                if (!finished) {
                    try out.appendSlice(a, text[pos..call_start]);
                    try out.appendSlice(a, tool_mistral.open);
                    try out.appendSlice(a, text[call_start..]);
                    pos = text.len;
                    rewrote = true;
                }
                break;
            },
            .broken => {
                args_at = reply_text.findTag(text, args_at + args_tag.len, args_tag) orelse break;
            },
        }
    }

    if (!rewrote) return text;
    try out.appendSlice(a, text[pos..]);
    return out.items;
}

test "tool_mistral_bare: recovers omitted [TOOL_CALLS] for offered tools without hijacking prose or code" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a,
        \\[{"type":"function","function":{"name":"write_stdin","parameters":{"type":"object","properties":{"chars":{"type":"string"},"session_id":{"type":"integer"},"yield_time_ms":{"type":"integer"}}}}},{"type":"function","function":{"name":"exec_command","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}},{"type":"function","function":{"name":"mcp__playwright__browser_snapshot","parameters":{"type":"object","properties":{}}}}]
    )).ok;

    // Exact issue #10806 payload with omitted [TOOL_CALLS] marker.
    const bare = "write_stdin[ARGS]{\"chars\": \"\", \"session_id\": 88399, \"yield_time_ms\": 15000}";
    const r1 = try tool_mistral.rewrite(a, bare, tools.array, true);
    const p1 = try @import("tool_parse.zig").parse(a, r1, tools.array, null);
    try std.testing.expectEqualStrings("", p1.content);
    try std.testing.expectEqual(@as(usize, 1), p1.calls.?.len);
    try std.testing.expectEqualStrings("write_stdin", p1.calls.?[0].get("function").?.get("name").?.string);
    try std.testing.expectEqualStrings("{\"chars\":\"\",\"session_id\":88399,\"yield_time_ms\":15000}", p1.calls.?[0].get("function").?.get("arguments").?.string);

    // Preceding prose, CALL_ID, and back-to-back bare calls all recover cleanly.
    const multi = "Checking command.\nwrite_stdin[CALL_ID]abc123456[ARGS]{\"chars\":\"\",\"session_id\":1}exec_command[ARGS]{\"cmd\":\"ls\"}";
    const r2 = try tool_mistral.rewrite(a, multi, tools.array, true);
    const p2 = try @import("tool_parse.zig").parse(a, r2, tools.array, null);
    try std.testing.expectEqualStrings("Checking command.", p2.content);
    try std.testing.expectEqual(@as(usize, 2), p2.calls.?.len);
    try std.testing.expectEqualStrings("write_stdin", p2.calls.?[0].get("function").?.get("name").?.string);
    try std.testing.expectEqualStrings("exec_command", p2.calls.?[1].get("function").?.get("name").?.string);

    // Mixed marked [TOOL_CALLS] followed by bare call recovers both.
    const mixed = "[TOOL_CALLS]exec_command[ARGS]{\"cmd\":\"pwd\"}\nwrite_stdin[ARGS]{\"chars\":\"\",\"session_id\":7}";
    const r3 = try tool_mistral.rewrite(a, mixed, tools.array, true);
    const p3 = try @import("tool_parse.zig").parse(a, r3, tools.array, null);
    try std.testing.expectEqual(@as(usize, 2), p3.calls.?.len);
    try std.testing.expectEqualStrings("exec_command", p3.calls.?[0].get("function").?.get("name").?.string);
    try std.testing.expectEqualStrings("write_stdin", p3.calls.?[1].get("function").?.get("name").?.string);

    // Streaming holdback hides incomplete bare [ARGS] behind [TOOL_CALLS] for reply_text.hideInto.
    const partial = "Checking.\nwrite_stdin[ARGS]{\"chars\":\"";
    const r_stream = try tool_mistral.rewrite(a, partial, tools.array, false);
    var hidden_buf: std.ArrayList(u8) = .empty;
    defer hidden_buf.deinit(a);
    const hidden = try reply_text.hideInto(a, &hidden_buf, r_stream, false, true, reply_text.openersOf(reply_text.mistral_markers));
    try std.testing.expectEqualStrings("Checking.\n", hidden);
    // Incomplete bare JSON at finish stays plain text rather than emitting a broken call.
    try std.testing.expectEqualStrings(partial, try tool_mistral.rewrite(a, partial, tools.array, true));

    // Unoffered tools, fenced/inline code, non-object prose, and non-boundary prefixes stay plain text.
    const unoffered = "unknown_tool[ARGS]{\"chars\":\"\"}";
    try std.testing.expectEqualStrings(unoffered, try tool_mistral.rewrite(a, unoffered, tools.array, true));
    const fenced = "```\nwrite_stdin[ARGS]{\"chars\":\"\"}\n```";
    try std.testing.expectEqualStrings(fenced, try tool_mistral.rewrite(a, fenced, tools.array, true));
    const inline_code = "`write_stdin[ARGS]{\"chars\":\"\"}`";
    try std.testing.expectEqualStrings(inline_code, try tool_mistral.rewrite(a, inline_code, tools.array, true));
    const prose = "write_stdin[ARGS] is a marker";
    try std.testing.expectEqualStrings(prose, try tool_mistral.rewrite(a, prose, tools.array, true));
    const attached = "foo_write_stdin[ARGS]{\"chars\":\"\"}";
    try std.testing.expectEqualStrings(attached, try tool_mistral.rewrite(a, attached, tools.array, true));
}
