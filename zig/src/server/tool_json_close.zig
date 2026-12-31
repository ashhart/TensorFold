//! A legacy envelope closer outside a JSON-led payload's strings and GLM/XML data spans, retained between feeds.
const std = @import("std");
const work = @import("tool_scan_work.zig");

const tag = "</tool_call>";
/// Data span openers and their closers, matched without case as ``tool_parse_bounds.dataSpan`` matches them.
const spans = [_][2][]const u8{ .{ "<arg_value>", "</arg_value>" }, .{ "<arg_key>", "</arg_key>" }, .{ "<parameter=", "</parameter>" } };
const named = 2; // ``<parameter=NAME>``: the span opens past its name's ``>``

pub const Closer = struct {
    at: usize,
    tag: []const u8 = tag, // the envelope's closer: ``</NAME:tool_call>`` for a namespaced one
    spans: bool = true, // a payload that is not JSON skips data spans; else (namespaced) the first closer ends it
    json: ?bool = null, // decided by the payload's first non-blank byte, once one has arrived
    quote: Quote = .{},
    span: ?usize = null, // the open data span's index in ``spans``: its value is data
    stray: ?usize = null, // the open span's first closer: the envelope's end should the span never close
    name_at: usize = 0, // where a ``<parameter=`` name's scan resumes

    /// The closer's start in `text` (the reply so far), or null until it has arrived whole; `final` once it ends.
    pub fn next(c: *Closer, text: []const u8, final: bool) ?usize {
        if (c.json == null) {
            while (c.at < text.len and (text[c.at] == ' ' or text[c.at] == '\t' or text[c.at] == '\r' or text[c.at] == '\n')) c.at += 1;
            if (c.at >= text.len) return null; // nothing to decide on yet
            c.json = text[c.at] == '{' or text[c.at] == '[';
        }
        if (!c.json.?) return if (c.spans) c.data(text, final) else c.plain(text);
        while (c.at < text.len) : (c.at += 1) {
            const ch = text[c.at];
            if (c.quote.in_string) {
                if (c.spans and c.stray == null and !c.quote.escaped and ch == '<') {
                    const rest = text[c.at..];
                    if (rest.len < c.tag.len) {
                        if (!final and std.ascii.startsWithIgnoreCase(c.tag, rest)) return null;
                    } else if (std.ascii.startsWithIgnoreCase(rest, c.tag)) {
                        c.stray = c.at;
                    }
                }
                _ = c.quote.read(ch);
                if (!c.quote.in_string) c.stray = null;
                continue;
            }
            if (c.quote.read(ch) or ch != '<') continue;
            const rest = text[c.at..];
            // a closer cut by the feed's end is looked at again with the next feed, not stepped over
            if (rest.len < c.tag.len) {
                if (std.ascii.startsWithIgnoreCase(c.tag, rest)) return null;
            } else if (std.ascii.startsWithIgnoreCase(rest, c.tag)) return c.at;
        }
        return if (final and c.spans and c.quote.in_string) c.stray else null;
    }

    /// Not JSON and without spans: the first closer, its search resumed where a cut one may start.
    fn plain(c: *Closer, text: []const u8) ?usize {
        if (work.find(text, c.at, c.tag, true)) |p| return p;
        c.at = @max(c.at, text.len -| (c.tag.len - 1));
        return null;
    }

    /// Not JSON: the first closer outside a closed data span; each `<` is read once, a feed resumes at a cut tag.
    fn data(c: *Closer, text: []const u8, final: bool) ?usize {
        while (work.scalar(text, c.at, '<')) |p| {
            const rest = text[p..];
            c.at = p;
            if (!final and cut(rest)) return null;
            c.at = p + 1;
            if (c.span) |k| {
                if (std.ascii.startsWithIgnoreCase(rest, spans[k][1])) {
                    c.span = null;
                    c.stray = null;
                    c.at = p + spans[k][1].len;
                } else if (c.stray == null) {
                    if (std.ascii.startsWithIgnoreCase(rest, c.tag)) c.stray = p;
                } else if (opener(rest) != null) return c.stray; // a closer, then a new span: it never closed
                continue;
            }
            if (std.ascii.startsWithIgnoreCase(rest, c.tag)) return p;
            const k = opener(rest) orelse continue;
            var past = p + spans[k][0].len;
            if (k == named) {
                // ``<parameter=NAME>``, NAME without blanks, `<` or `>`: a name cut by the feed's end waits
                var i = @max(past, c.name_at);
                while (i < text.len and !std.ascii.isWhitespace(text[i]) and text[i] != '<' and text[i] != '>') i += 1;
                if (i == text.len and !final) {
                    c.at = p;
                    c.name_at = i;
                    return null;
                }
                c.name_at = 0;
                if (i == past or i == text.len or text[i] != '>') continue;
                past = i + 1;
            }
            c.span = k;
            c.at = past;
        }
        c.at = text.len;
        return if (final) c.stray else null;
    }
};

/// A JSON string's reading, a byte at a time: the closer search and the opener search before a closer share it.
pub const Quote = struct {
    in_string: bool = false,
    escaped: bool = false,

    /// Reads `ch`: whether it belongs to a string, its quotes included.
    pub fn read(q: *Quote, ch: u8) bool {
        if (!q.in_string) {
            q.in_string = ch == '"';
            return q.in_string;
        }
        if (q.escaped) {
            q.escaped = false;
        } else if (ch == '\\') {
            q.escaped = true;
        } else if (ch == '"') {
            q.in_string = false;
        }
        return true;
    }
};

/// The data span `rest` opens, by its opener's index in ``spans``.
pub fn opener(rest: []const u8) ?usize {
    for (spans, 0..) |s, k| if (std.ascii.startsWithIgnoreCase(rest, s[0])) return k;
    return null;
}

/// `rest` is the start of a tag the feed's end cut: the closer, or a data span's opener or closer.
pub fn cut(rest: []const u8) bool {
    if (rest.len < tag.len and std.ascii.startsWithIgnoreCase(tag, rest)) return true;
    for (spans) |s| for (s) |t| if (rest.len < t.len and std.ascii.startsWithIgnoreCase(t, rest)) return true;
    return false;
}

/// The closer in a whole reply from `at`, the payload's first byte.
pub fn find(text: []const u8, at: usize) ?usize {
    var closer: Closer = .{ .at = at };
    return closer.next(text, true);
}

test "the closer: found whole or fed a byte at a time, JSON-led or not, never inside a JSON string" {
    const t = std.testing;
    const cases = [_]struct { text: []const u8, want: ?usize }{
        .{ .text = "{\"a\":\"</tool_call>\"}</tool_call>", .want = 20 },
        .{ .text = "  {\"q\":1}\n</TOOL_CALL>", .want = 10 },
        .{ .text = "<function=other>\n\"x\n</function>\n</tool_call>", .want = 32 },
        .{ .text = "lookup<arg_key>q</arg_key><arg_value>\"</arg_value></tool_call>", .want = 50 },
        .{ .text = "{\"q\":1} 1 < 2 </tool_call>", .want = 14 },
        .{ .text = "{\"q\":\"a \\\"</tool_call>\\\" \\\\\"}</tool_call>", .want = 29 },
        .{ .text = "{\"q\":\"</tool_call>\\\\\"}</tool_call>", .want = 22 },
        .{ .text = "{\"q\":\"unclosed}</tool_call> tail", .want = 15 },
        .{ .text = "{\"a\":\"</tool_call>\",\"b\":\"unclosed", .want = null },
        .{ .text = "{\"q\":\"open", .want = null },
        .{ .text = "   ", .want = null },
    };
    for (cases) |case| {
        try t.expectEqual(case.want, find(case.text, 0));
        var c: Closer = .{ .at = 0 };
        var got: ?usize = null;
        for (1..case.text.len + 1) |n| {
            got = c.next(case.text[0..n], n == case.text.len);
            if (got != null) break;
        }
        try t.expectEqual(case.want, got);
    }
}
