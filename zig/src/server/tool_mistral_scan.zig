//! Tokenizer-free scanner for Mistral 5 `[TOOL_CALLS]` envelopes shared by reply_text and tool_mistral.
const std = @import("std");
const reply_text = @import("reply_text.zig");
const Allocator = std.mem.Allocator;

pub const open = "[TOOL_CALLS]";
const args_tag = "[ARGS]";
const id_tag = "[CALL_ID]";

pub fn skipSpaces(text: []const u8, start: usize) usize {
    var i = start;
    while (i < text.len and (text[i] == ' ' or text[i] == '\t' or text[i] == '\r' or text[i] == '\n')) : (i += 1) {}
    return i;
}

pub const JsonScan = union(enum) { end: usize, broken: usize, incomplete };

/// Scan one JSON object or array, resyncing on syntax errors without breaking unfinished strings.
pub fn scanJson(a: Allocator, text: []const u8, start: usize) Allocator.Error!JsonScan {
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

pub const ParsedCall = struct {
    name: []const u8,
    args_json: []const u8,
    end: usize,
};

pub const ScanResult = union(enum) {
    parsed: ParsedCall,
    pending,
    skip: usize,
};

/// Scan one non-array Mistral call after `[TOOL_CALLS]`: `[ARGS]{...}`, `({...})`, or bare `{...}`.
pub fn scanSingle(a: Allocator, text: []const u8, body_start: usize, finished: bool) Allocator.Error!ScanResult {
    var i = body_start;
    var saw_id = false;
    while (i < text.len) : (i += 1) {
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

/// End byte of one complete `[TOOL_CALLS]` envelope starting at `payload`, or null if incomplete/malformed.
pub fn envelopeEnd(a: Allocator, text: []const u8, payload: usize) Allocator.Error!?usize {
    const body = skipSpaces(text, payload);
    if (body >= text.len) return null;
    if (text[body] == '[') return switch (try scanJson(a, text, body)) {
        .end => |v| v,
        .broken, .incomplete => null,
    };
    return switch (try scanSingle(a, text, body, true)) {
        .parsed => |c| if (c.name.len > 0) c.end else null,
        .pending, .skip => null,
    };
}
