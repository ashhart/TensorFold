//! The XML call's tags and its open value's end, read on from where the last feed stopped and never rescanned.
const std = @import("std");
const reply_text = @import("reply_text.zig");
const close = @import("tool_json_close.zig");
const work = @import("tool_scan_work.zig");

const space = reply_text.isSpaceByte;
const param_close = "</parameter>";
const call_close = "</tool_call>";

/// ``\s*<TAG=([^>\n]+)>\n?`` at the start of ``rest``: the name and the bytes matched.
pub fn opening(rest: []const u8, tag: []const u8, scanned: *usize) ?struct { name: []const u8, len: usize, newline: bool } {
    const previous = scanned.*;
    scanned.* = 0;
    var i: usize = 0;
    while (i < rest.len and space(rest[i])) i += 1;
    if (!std.mem.startsWith(u8, rest[i..], tag)) return null;
    i += tag.len;
    const start = i;
    i = @max(i, @min(previous, rest.len));
    while (i < rest.len and rest[i] != '>' and rest[i] != '\n') i += 1;
    if (i >= rest.len) scanned.* = i;
    if (i == start or i >= rest.len or rest[i] != '>') return null;
    const name = rest[start..i];
    i += 1;
    const newline = i < rest.len and rest[i] == '\n';
    return .{ .name = name, .len = i + @intFromBool(newline), .newline = newline };
}

/// ``\s*TEXT`` at the start of ``rest``: bytes matched.
pub fn closing(rest: []const u8, text: []const u8) ?usize {
    var i: usize = 0;
    while (i < rest.len and space(rest[i])) i += 1;
    return if (std.mem.startsWith(u8, rest[i..], text)) i + text.len else null;
}

/// ``rest`` after spaces is empty, a tag's prefix, or a ``<parameter=`` tag whose name is still arriving.
pub fn moreTag(rest: []const u8, name_open: bool) bool {
    var i: usize = 0;
    while (i < rest.len and space(rest[i])) i += 1;
    const tail = rest[i..];
    if (tail.len == 0) return true;
    if (std.mem.startsWith(u8, "</function>", tail) or std.mem.startsWith(u8, "<parameter=", tail)) return true;
    return name_open; // ``opening`` scanned the name to the end without its ``>`` or a newline
}

/// The open value's end: its ``</parameter>``, or the envelope closer the whole reply ends its call at.
pub const End = union(enum) { more, closed: usize, ended: usize };

/// An open ``<parameter=NAME>`` value, read as ``tool_json_close.Closer`` reads its data span.
pub const Value = struct {
    at: usize, // the next byte to read: every ``<`` before it was read once
    stray: ?usize = null, // the value's first closer: its bytes are held until the value's end decides
    span: bool = true, // NAME opens a data span, so a closer alone does not end the envelope

    pub fn init(at: usize, name: []const u8) Value {
        var plain = name.len > 0;
        for (name) |b| plain = plain and !std.ascii.isWhitespace(b) and b != '<';
        return .{ .at = at, .span = plain };
    }

    /// The value's end in ``text``, once it is known; ``final`` when the reply has ended and was not cut.
    pub fn read(v: *Value, text: []const u8, final: bool) End {
        while (work.scalar(text, v.at, '<')) |p| {
            const rest = text[p..];
            if (!final and close.cut(rest)) {
                v.at = p;
                return .more;
            }
            v.at = p + 1;
            if (std.mem.startsWith(u8, rest, param_close)) return .{ .closed = p };
            if (v.stray == null) {
                if (!std.ascii.startsWithIgnoreCase(rest, call_close)) continue;
                if (!v.span) return .{ .ended = p };
                v.stray = p;
            } else if (close.opener(rest) != null) return .{ .ended = v.stray.? }; // a closer, then a new span
        }
        v.at = text.len;
        return if (final and v.stray != null) .{ .ended = v.stray.? } else .more;
    }
};

test "an XML value ends at its closer, or at a stray closer once a new span or the reply's end follows it" {
    const t = std.testing;
    const cases = [_]struct { text: []const u8, name: []const u8 = "q", want: End }{
        .{ .text = "a </tool_call> b</parameter>", .want = .{ .closed = 16 } },
        .{ .text = "a</tool_call>\n<tool_call>\n<function=f>\n<parameter=q>\nb", .want = .{ .ended = 1 } },
        .{ .text = "a</TOOL_CALL><tool_call>f<arg_key>q</arg_key>", .want = .{ .ended = 1 } },
        .{ .text = "a</tool_call> then prose", .want = .{ .ended = 1 } },
        .{ .text = "a</tool_call> b</parameter>", .name = "a b", .want = .{ .ended = 1 } },
        .{ .text = "a <parameter=k> b", .want = .more },
    };
    for (cases) |case| {
        var whole: Value = .init(0, case.name);
        try t.expectEqual(case.want, whole.read(case.text, true));
        var fed: Value = .init(0, case.name);
        var got: End = .more;
        for (1..case.text.len + 1) |n| {
            got = fed.read(case.text[0..n], n == case.text.len);
            if (got != .more) break;
        }
        try t.expectEqual(case.want, got);
    }
}
