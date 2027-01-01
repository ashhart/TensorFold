//! A closer search bound for the parse half of envelopes: a nearer same-family opener claims the closer (#6031).
const std = @import("std");
const reply_code = @import("reply_code.zig");
const tool_closers = @import("tool_closers.zig");
const tool_json_close = @import("tool_json_close.zig");

fn findCI(hay: []const u8, needle: []const u8, from: usize) ?usize {
    if (from > hay.len) return null;
    return std.ascii.findIgnoreCasePos(hay, from, needle);
}

fn find(hay: []const u8, needle: []const u8, from: usize) ?usize {
    if (from > hay.len) return null;
    return std.mem.indexOfPos(u8, hay, from, needle);
}

/// A GLM/XML value span opening at `at`: its content's start and matching close tag.
fn dataSpan(text: []const u8, at: usize) ?struct { past_open: usize, close: []const u8 } {
    if (std.ascii.startsWithIgnoreCase(text[at..], "<arg_value>")) return .{ .past_open = at + 11, .close = "</arg_value>" };
    if (std.ascii.startsWithIgnoreCase(text[at..], "<arg_key>")) return .{ .past_open = at + 9, .close = "</arg_key>" };
    if (std.ascii.startsWithIgnoreCase(text[at..], "<parameter=")) {
        const g = find(text, ">", at + 11) orelse return null;
        return .{ .past_open = g + 1, .close = "</parameter>" };
    }
    return null;
}

/// The strings a payload's closer search reads past: JSON's (a JSON-led payload) or Gemma 4's ``<|"|>`` values.
pub const Strings = enum { json, gemma };

/// The delimiter of Gemma 4's string values, on both sides; ``gemmaClose`` and ``openedBefore`` read past them.
const gemma_quote = "<|\"|>";

/// A same-family opener between `from` and `closer` claims that closer: the earlier opener never closed (#6031).
pub fn openedBefore(text: []const u8, from: usize, closer: usize, opener: []const u8, ci: bool, strings: Strings, code: *reply_code.Scanner) ?usize {
    return openedBeforeMeasured(text, from, closer, opener, ci, strings, code, null);
}

fn openedBeforeMeasured(text: []const u8, from: usize, closer: usize, opener: []const u8, ci: bool, strings: Strings, code: *reply_code.Scanner, ws_steps: ?*usize) ?usize {
    var i = from;
    while (i < closer and (text[i] == ' ' or text[i] == '\t' or text[i] == '\r' or text[i] == '\n')) i += 1;
    const json_led = strings == .json and i < closer and (text[i] == '{' or text[i] == '[');
    var quote: tool_json_close.Quote = .{};
    var stray: ?usize = null;
    while (i < closer) : (i += 1) {
        const ch = text[i];
        if (json_led) {
            const was_in_string = quote.in_string;
            if (was_in_string and stray == null and !quote.escaped and ch == '<') {
                if (if (ci) std.ascii.startsWithIgnoreCase(text[i..closer], opener) else std.mem.startsWith(u8, text[i..closer], opener)) stray = i;
            }
            const in_str = quote.read(ch);
            // Only look past whitespace on an actual closing-quote transition with a saved candidate: O(n) total work.
            if (was_in_string and !quote.in_string and stray != null and jsonStringClosed(text, i + 1, closer, ws_steps)) stray = null;
            if (in_str) continue;
        }
        if (ch != '<') continue;
        if (strings == .gemma and std.mem.startsWith(u8, text[i..], gemma_quote)) {
            // a string value is data, as the closer search read it: an opener inside it is its text
            const end = std.mem.indexOfPos(u8, text[0..closer], i + gemma_quote.len, gemma_quote) orelse return null;
            i = end + gemma_quote.len - 1;
            code.jumpTo(end + gemma_quote.len);
            continue;
        }
        if (code.check(text, i, true) == .skip) {
            i = code.skip_end -| 1;
            continue;
        }
        if (dataSpan(text, i)) |span| {
            const end = findCI(text, span.close, span.past_open) orelse return null;
            i = end + span.close.len - 1;
            // The value is data: a fence inside it must not open Markdown state for the next `<`.
            code.jumpTo(end + span.close.len);
            continue;
        }
        if (if (ci) std.ascii.startsWithIgnoreCase(text[i..], opener) else std.mem.startsWith(u8, text[i..], opener)) return i;
    }
    return if (closer < text.len and json_led and quote.in_string) stray else null;
}

/// Whether a closing JSON quote at `from - 1` is followed by a valid JSON separator before `limit`.
fn jsonStringClosed(text: []const u8, from: usize, limit: usize, ws_steps: ?*usize) bool {
    var j = from;
    while (j < limit and (text[j] == ' ' or text[j] == '\t' or text[j] == '\r' or text[j] == '\n')) : (j += 1) {
        if (ws_steps) |steps| steps.* += 1;
    }
    return j < limit and (text[j] == ',' or text[j] == ':' or text[j] == '}' or text[j] == ']');
}

/// The next `<name:tool_call>` before `closer`, as `envelopes` tests it, outside the JSON strings it closes past.
pub fn nsOpenedBefore(text: []const u8, from: usize, closer: usize, code: *reply_code.Scanner) ?usize {
    const json_led = jsonLed(text, from);
    var quote: tool_json_close.Quote = .{};
    var at = from;
    while (at < closer) {
        const s = if (json_led) at else std.mem.indexOfScalarPos(u8, text[0..closer], at, '<') orelse return null;
        at = s + 1;
        if (json_led and (quote.read(text[s]) or text[s] != '<')) continue;
        if (code.check(text, s, true) == .skip) {
            at = code.skip_end;
            continue;
        }
        if (dataSpan(text, s)) |span| {
            at = (findCI(text, span.close, span.past_open) orelse return null) + span.close.len;
            // The value is data: a fence inside it must not open Markdown state for the next `<`.
            code.jumpTo(at);
            continue;
        }
        var j = s + 1;
        if (j < text.len and (std.ascii.isAlphabetic(text[j]) or text[j] == '_')) {
            j += 1;
            while (j < text.len and tool_closers.nameByte(text[j])) j += 1;
            if (std.ascii.startsWithIgnoreCase(text[j..], ":tool_call>")) return s;
        }
    }
    return null;
}

/// Gemma 4's ``<tool_call|>`` from `from`, outside its ``<|"|>`` strings: a closer a string holds is its text.
pub fn gemmaClose(text: []const u8, from: usize, final: bool) tool_closers.Past {
    return tool_closers.pastValues(text, from, "<tool_call|>", gemma_quote, gemma_quote, final);
}

/// Whether the payload from `at` leads with JSON, as ``tool_json_close.Closer`` decides it.
pub fn jsonLed(text: []const u8, at: usize) bool {
    const lead = std.mem.trimStart(u8, text[@min(at, text.len)..], " \t\r\n");
    return lead.len > 0 and (lead[0] == '{' or lead[0] == '[');
}

/// Closer of the JSON-led namespaced envelope `<NAME:tool_call>` at `s` (NAME ending at `j`), outside its strings.
pub fn nsJsonClose(a: std.mem.Allocator, text: []const u8, s: usize, j: usize) std.mem.Allocator.Error!?usize {
    var c: tool_json_close.Closer = .{ .at = j + 11, .tag = try std.mem.concat(a, u8, &.{ "</", text[s + 1 .. j + 11] }), .spans = false };
    return c.next(text, true);
}

test "openedBefore: JSON whitespace lookahead stays strictly linear on adversarial whitespace and quotes" {
    const a = std.testing.allocator;
    const pad_len: usize = 16_384;
    const pad = try a.alloc(u8, pad_len);
    defer a.free(pad);
    @memset(pad, ' ');

    // 1. Ordinary JSON with long whitespace run and no saved stray opener: zero lookahead steps.
    {
        const text = try std.mem.concat(a, u8, &.{ "{\"a\":\"x\"", pad, "}" });
        defer a.free(text);
        var code: reply_code.Scanner = .{};
        var steps: usize = 0;
        try std.testing.expectEqual(@as(?usize, null), openedBeforeMeasured(text, 0, text.len, "<tool_call>", true, .json, &code, &steps));
        try std.testing.expectEqual(@as(usize, 0), steps);
    }

    // 2. Closed string containing literal opener followed by long whitespace before later unclosed string: one pass.
    {
        const text = try std.mem.concat(a, u8, &.{ "{\"a\":\"<tool_call>\"", pad, ",\"b\":\"unclosed}</tool_call>" });
        defer a.free(text);
        const closer_at = std.mem.indexOf(u8, text, "</tool_call>").?;
        var code: reply_code.Scanner = .{};
        var steps: usize = 0;
        try std.testing.expectEqual(@as(?usize, null), openedBeforeMeasured(text, 0, closer_at, "<tool_call>", true, .json, &code, &steps));
        try std.testing.expectEqual(pad_len, steps);
    }

    // 3. Repeated quoted openers separated by whitespace and quotes: total lookahead steps stay <= text.len.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "[");
        for (0..256) |_| try buf.appendSlice(a, "{\"k\":\"<tool_call>\"                },");
        try buf.appendSlice(a, "{\"b\":\"unclosed}</tool_call>");
        const closer_at = std.mem.indexOf(u8, buf.items, "</tool_call>").?;
        var code: reply_code.Scanner = .{};
        var steps: usize = 0;
        try std.testing.expectEqual(@as(?usize, null), openedBeforeMeasured(buf.items, 0, closer_at, "<tool_call>", true, .json, &code, &steps));
        try std.testing.expect(steps <= buf.items.len);
    }

    // 4. Long whitespace before an unclosed string containing a real following call: still finds the call in O(n).
    {
        const tail = ",\"b\":\"unclosed}\n<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"ok\"}}</tool_call>";
        const text = try std.mem.concat(a, u8, &.{ "{\"a\":\"x\"", pad, tail });
        defer a.free(text);
        const closer_at = std.mem.indexOf(u8, text, "</tool_call>").?;
        const want = std.mem.indexOf(u8, text, "<tool_call>").?;
        var code: reply_code.Scanner = .{};
        var steps: usize = 0;
        try std.testing.expectEqual(@as(?usize, want), openedBeforeMeasured(text, 0, closer_at, "<tool_call>", true, .json, &code, &steps));
        try std.testing.expect(steps <= text.len);
    }
}
