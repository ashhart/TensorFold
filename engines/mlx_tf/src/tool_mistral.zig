//! Native Mistral 5 (Tekken v11/v15) `[TOOL_CALLS]` rewriter and multi-turn serializer.
const std = @import("std");

pub const ChatStyle = enum { qwen, llama3, mistral, mistral5, gemma, gemma4, deepseek, glm, lfm2 };

const open_tag = "[TOOL_CALLS]";
const id_tag = "[CALL_ID]";
const args_tag = "[ARGS]";

pub const JsonScan = union(enum) {
    end: usize,
    broken: usize,
    incomplete,
};

fn skipSpaces(s: []const u8, start: usize) usize {
    var i = start;
    while (i < s.len and (s[i] == ' ' or s[i] == '\t' or s[i] == '\r' or s[i] == '\n')) : (i += 1) {}
    return i;
}

fn trimSpaces(s: []const u8) []const u8 {
    var a: usize = 0;
    while (a < s.len and (s[a] == ' ' or s[a] == '\t' or s[a] == '\r' or s[a] == '\n')) : (a += 1) {}
    var b: usize = s.len;
    while (b > a and (s[b - 1] == ' ' or s[b - 1] == '\t' or s[b - 1] == '\r' or s[b - 1] == '\n')) : (b -= 1) {}
    return s[a..b];
}

fn isHex(ch: u8) bool {
    return (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f') or (ch >= 'A' and ch <= 'F');
}

/// Strip an accidental trailing `call_[0-9a-f]{12,}` ID glued onto a tool name during multi-turn chats.
fn stripGluedCallId(raw_name: []const u8) []const u8 {
    if (std.mem.lastIndexOf(u8, raw_name, "call_")) |idx| {
        const suffix = raw_name[idx + 5 ..];
        if (idx > 0 and suffix.len >= 12) {
            var all_hex = true;
            for (suffix) |ch| if (!isHex(ch)) {
                all_hex = false;
                break;
            };
            if (all_hex) return trimSpaces(raw_name[0..idx]);
        }
    }
    return raw_name;
}

/// Scan balanced JSON from `start`, aborting at an unquoted nested `[TOOL_CALLS]` boundary.
pub fn scanJson(text: []const u8, start: usize) JsonScan {
    if (start >= text.len) return .incomplete;
    const open_ch = text[start];
    const close_ch: u8 = switch (open_ch) {
        '{' => '}',
        '[' => ']',
        else => return .{ .broken = start },
    };
    var depth: usize = 0;
    var in_str = false;
    var esc = false;
    var i = start;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
        } else {
            if (depth > 0 and std.mem.startsWith(u8, text[i..], open_tag)) return .{ .broken = i };
            if (c == '"') {
                in_str = true;
            } else if (c == open_ch) {
                depth += 1;
            } else if (c == close_ch) {
                depth -= 1;
                if (depth == 0) return .{ .end = i + 1 };
            }
        }
    }
    return .incomplete;
}

fn appendJsonStr(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    const hex = "0123456789abcdef";
    try out.append(a, '"');
    for (s) |c| switch (c) {
        '"' => try out.appendSlice(a, "\\\""),
        '\\' => try out.appendSlice(a, "\\\\"),
        '\n' => try out.appendSlice(a, "\\n"),
        '\r' => try out.appendSlice(a, "\\r"),
        '\t' => try out.appendSlice(a, "\\t"),
        0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => try out.appendSlice(a, &.{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 0x0f] }),
        else => try out.append(a, c),
    };
    try out.append(a, '"');
}

fn appendToolCall(a: std.mem.Allocator, out: *std.ArrayList(u8), raw_name: []const u8, args_json: []const u8) !void {
    const name = stripGluedCallId(trimSpaces(raw_name));
    try out.appendSlice(a, "<tool_call>{\"name\":");
    try appendJsonStr(a, out, name);
    try out.appendSlice(a, ",\"arguments\":");
    try out.appendSlice(a, args_json);
    try out.appendSlice(a, "}</tool_call>");
}

/// Serialize OpenAI tool-call `arguments` preserving both JSON `.object` and `.string` payloads.
pub fn serializeToolCallArgs(a: std.mem.Allocator, args_val: ?std.json.Value) ![]u8 {
    const av = args_val orelse return a.dupe(u8, "{}");
    return switch (av) {
        .null => a.dupe(u8, "{}"),
        .string => |s| {
            const trimmed = trimSpaces(s);
            return a.dupe(u8, if (trimmed.len > 0) trimmed else "{}");
        },
        else => std.json.Stringify.valueAlloc(a, av, .{}),
    };
}

/// Render an assistant message with OpenAI `tool_calls` into Mistral `[TOOL_CALLS]<name>[ARGS]<args>`.
pub fn formatAssistantMessageWithToolCalls(
    a: std.mem.Allocator,
    strings: *std.ArrayList([]u8),
    content: []const u8,
    tool_calls_val: ?std.json.Value,
) !?[]const u8 {
    const tcv = tool_calls_val orelse return null;
    if (tcv != .array or tcv.array.items.len == 0) return null;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, content);

    var wrote_any = false;
    for (tcv.array.items) |tc| {
        if (tc != .object) continue;
        const fn_obj = if (tc.object.get("function")) |fv|
            (if (fv == .object) fv.object else continue)
        else
            tc.object;
        const name_val = fn_obj.get("name") orelse continue;
        if (name_val != .string) continue;
        const name = trimSpaces(name_val.string);
        if (name.len == 0) continue;

        const args_json = try serializeToolCallArgs(a, fn_obj.get("arguments"));
        defer a.free(args_json);
        try out.appendSlice(a, open_tag);
        try out.appendSlice(a, name);
        try out.appendSlice(a, args_tag);
        try out.appendSlice(a, args_json);
        wrote_any = true;
    }

    if (!wrote_any) {
        out.deinit(a);
        return null;
    }
    const owned = try out.toOwnedSlice(a);
    errdefer a.free(owned);
    try strings.append(a, owned);
    return owned;
}

const ScanSingle = union(enum) {
    parsed: struct { name: []const u8, args_json: []const u8, end: usize },
    pending,
    skip: usize,
};

fn scanSingle(text: []const u8, body_start: usize) ScanSingle {
    var i = body_start;
    var saw_id = false;
    while (i < text.len) : (i += 1) {
        if (std.mem.startsWith(u8, text[i..], open_tag)) return .{ .skip = i };
        if (std.mem.startsWith(u8, text[i..], id_tag)) {
            saw_id = true;
            i += id_tag.len - 1;
            continue;
        }
        if (std.mem.startsWith(u8, text[i..], args_tag)) {
            const hdr = text[body_start..i];
            const name_raw = if (std.mem.indexOf(u8, hdr, id_tag)) |idp| hdr[0..idp] else hdr;
            const js = skipSpaces(text, i + args_tag.len);
            if (js >= text.len) return .pending;
            if (text[js] != '{') return .{ .skip = js };
            return switch (scanJson(text, js)) {
                .end => |je| .{ .parsed = .{ .name = name_raw, .args_json = text[js..je], .end = je } },
                .broken => |next_tc| .{ .skip = next_tc },
                .incomplete => .pending,
            };
        }
        if (!saw_id and text[i] == '(') {
            const name_raw = text[body_start..i];
            const js = skipSpaces(text, i + 1);
            if (js >= text.len) return .pending;
            if (text[js] != '{') return .{ .skip = js };
            const je = switch (scanJson(text, js)) {
                .end => |v| v,
                .broken => |next_tc| return .{ .skip = next_tc },
                .incomplete => return .pending,
            };
            const after = skipSpaces(text, je);
            if (after >= text.len) return .pending;
            if (text[after] == ')') {
                return .{ .parsed = .{ .name = name_raw, .args_json = text[js..je], .end = after + 1 } };
            }
            return .{ .skip = after };
        }
        if (!saw_id and text[i] == '{') {
            const name_raw = text[body_start..i];
            return switch (scanJson(text, i)) {
                .end => |je| .{ .parsed = .{ .name = name_raw, .args_json = text[i..je], .end = je } },
                .broken => |next_tc| .{ .skip = next_tc },
                .incomplete => .pending,
            };
        }
        if (text[i] == '\n') return .{ .skip = i + 1 };
    }
    return .pending;
}

pub fn rewrite(a: std.mem.Allocator, text: []const u8) ![]const u8 {
    var at = std.mem.indexOfPos(u8, text, 0, open_tag) orelse return text;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var pos: usize = 0;
    var rewrote = false;

    while (true) {
        const body_start = skipSpaces(text, at + open_tag.len);
        if (body_start >= text.len) break;

        if (text[body_start] == '[') {
            const arr_end = switch (scanJson(text, body_start)) {
                .end => |v| v,
                .broken => |next_tc| {
                    at = std.mem.indexOfPos(u8, text, next_tc, open_tag) orelse break;
                    continue;
                },
                .incomplete => break,
            };
            const parsed = std.json.parseFromSlice(std.json.Value, a, text[body_start..arr_end], .{}) catch |err| switch (err) {
                error.OutOfMemory => return err,
                else => {
                    at = std.mem.indexOfPos(u8, text, arr_end, open_tag) orelse break;
                    continue;
                },
            };
            defer parsed.deinit();
            if (parsed.value == .array and parsed.value.array.items.len > 0) {
                if (!rewrote) try out.ensureTotalCapacity(a, text.len);
                try out.appendSlice(a, text[pos..at]);
                for (parsed.value.array.items) |item| {
                    if (item != .object) continue;
                    const nm = if (item.object.get("name")) |v| (if (v == .string) v.string else "") else "";
                    if (nm.len == 0) continue;
                    const args_json = try serializeToolCallArgs(a, item.object.get("arguments"));
                    defer a.free(args_json);
                    try appendToolCall(a, &out, nm, args_json);
                }
                rewrote = true;
                pos = arr_end;
                at = std.mem.indexOfPos(u8, text, pos, open_tag) orelse break;
                continue;
            }
            at = std.mem.indexOfPos(u8, text, arr_end, open_tag) orelse break;
            continue;
        }

        switch (scanSingle(text, body_start)) {
            .pending => break,
            .skip => |next_from| {
                at = std.mem.indexOfPos(u8, text, next_from, open_tag) orelse break;
                continue;
            },
            .parsed => |call| {
                const name = trimSpaces(call.name);
                if (name.len > 0) {
                    try out.appendSlice(a, text[pos..at]);
                    try appendToolCall(a, &out, name, call.args_json);
                    rewrote = true;
                    pos = call.end;
                    at = std.mem.indexOfPos(u8, text, pos, open_tag) orelse break;
                    continue;
                }
                at = std.mem.indexOfPos(u8, text, call.end, open_tag) orelse break;
            },
        }
    }

    if (!rewrote) {
        out.deinit(a);
        return text;
    }
    try out.appendSlice(a, text[pos..]);
    if (out.items.len == out.capacity) return out.items;
    return out.toOwnedSlice(a);
}

test "tool_mistral: ARGS, paren, bare JSON, glued call_id strip, parallel, and partial holdback" {
    const a = std.testing.allocator;
    const s1 = try rewrite(a, "[TOOL_CALLS]read[ARGS]{\"p\":\"a\"}");
    defer a.free(s1);
    try std.testing.expectEqualStrings("<tool_call>{\"name\":\"read\",\"arguments\":{\"p\":\"a\"}}</tool_call>", s1);

    const s2 = try rewrite(a, "[TOOL_CALLS]bash({\"cmd\":\"ls\"})");
    defer a.free(s2);
    try std.testing.expectEqualStrings("<tool_call>{\"name\":\"bash\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call>", s2);

    const s3 = try rewrite(a, "[TOOL_CALLS]readcall_1234567890abcdef[ARGS]{}");
    defer a.free(s3);
    try std.testing.expectEqualStrings("<tool_call>{\"name\":\"read\",\"arguments\":{}}</tool_call>", s3);

    const s4 = "[TOOL_CALLS]read[ARGS]{\"p\":\"inc";
    const r4 = try rewrite(a, s4);
    try std.testing.expectEqualStrings(s4, r4);
}

fn rewriteArrayCase(a: std.mem.Allocator) !void {
    const src = "[TOOL_CALLS][{\"name\":\"read\",\"arguments\":\"{\\\"p\\\":1}\"},{\"name\":\"ping\"}]";
    const out = try rewrite(a, src);
    defer if (out.ptr != src.ptr) a.free(out);
    try std.testing.expectEqualStrings(
        "<tool_call>{\"name\":\"read\",\"arguments\":{\"p\":1}}</tool_call><tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>",
        out,
    );
}

test "tool_mistral: escapes control bytes in names and propagates OOM on array tool calls" {
    const a = std.testing.allocator;
    const ctrl = try rewrite(a, "[TOOL_CALLS]bad\x08\x00name[ARGS]{}");
    defer a.free(ctrl);
    try std.testing.expectEqualStrings(
        "<tool_call>{\"name\":\"bad\\u0008\\u0000name\",\"arguments\":{}}</tool_call>",
        ctrl,
    );
    const json_part = ctrl["<tool_call>".len .. ctrl.len - "</tool_call>".len];
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json_part, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("bad\x08\x00name", parsed.value.object.get("name").?.string);

    var no_resize = std.testing.FailingAllocator.init(a, .{ .resize_fail_index = 0 });
    try std.testing.checkAllAllocationFailures(no_resize.allocator(), rewriteArrayCase, .{});
}
