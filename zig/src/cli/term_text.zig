//! Record text as a terminal may show it: a client wrote it, so no byte of it may drive the terminal.
const std = @import("std");

/// `text` for one line: control characters go, and a line break or tab becomes a space.
pub fn field(text: []const u8) Shown {
    return .{ .text = text, .lines = false };
}

/// `text` over several lines: control characters go, newline and tab stay.
pub fn block(text: []const u8) Shown {
    return .{ .text = text, .lines = true };
}

pub const Shown = struct {
    text: []const u8,
    lines: bool,

    pub fn format(s: Shown, out: *std.Io.Writer) std.Io.Writer.Error!void {
        var i: usize = 0;
        while (i < s.text.len) {
            const c = s.text[i];
            if (c < 0x80) {
                const breaks = c == '\n' or c == '\t' or c == '\r';
                if (breaks and !s.lines) try out.writeByte(' ');
                if (breaks and s.lines and c != '\r') try out.writeByte(c);
                if (!breaks and c >= 0x20 and c != 0x7f) try out.writeByte(c);
                i += 1;
                continue;
            }
            const n = std.unicode.utf8ByteSequenceLength(c) catch 1;
            const seq = s.text[i..@min(i + n, s.text.len)];
            // U+0080 to U+009F are controls too, and a byte that is not UTF-8 may be one to an 8-bit terminal
            const c1 = c == 0xc2 and seq.len == 2 and seq[1] < 0xa0;
            const whole = n > 1 and seq.len == n and !c1 and std.unicode.utf8ValidateSlice(seq);
            if (whole) try out.writeAll(seq);
            i += if (whole) n else 1;
        }
    }
};

fn shown(buf: []u8, s: Shown) ![]const u8 {
    var w: std.Io.Writer = .fixed(buf);
    try w.print("{f}", .{s});
    return w.buffered();
}

test "log text: escape sequences, C1 controls and stray bytes never reach the terminal" {
    var buf: [256]u8 = undefined;
    const t = std.testing;
    try t.expectEqualStrings("a[2J[31mb]0;titlec", try shown(&buf, block("a\x1b[2J\x1b[31mb\x1b]0;title\x07c")));
    try t.expectEqualStrings("caf\u{e9} \u{20ac} \u{1f600} ok", try shown(&buf, block("caf\u{e9} \u{20ac} \u{1f600} ok")));
    try t.expectEqualStrings("x[31my0;zw", try shown(&buf, block("x\u{9b}[31my\u{9d}0;z\x9bw\xff\x7f\x00\x08")));
    try t.expectEqualStrings("one\n\ttwo", try shown(&buf, block("one\r\n\ttwo\r")));
    try t.expectEqualStrings("m  2026-01-01  9  chat  forged 200 finished", try shown(&buf, field("m\r\n2026-01-01  9  chat  forged\t200 finished")));
    try t.expectEqualStrings("cut ", try shown(&buf, field("cut \xe2\x82")));
}
