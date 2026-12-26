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
    var i = from;
    while (i < closer and (text[i] == ' ' or text[i] == '\t' or text[i] == '\r' or text[i] == '\n')) i += 1;
    const json_led = strings == .json and i < closer and (text[i] == '{' or text[i] == '[');
    var quote: tool_json_close.Quote = .{};
    while (i < closer) : (i += 1) {
        const ch = text[i];
        if (json_led and quote.read(ch)) continue;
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
    return null;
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
