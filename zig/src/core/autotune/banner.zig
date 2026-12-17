const std = @import("std");

pub const Error = error{ InvalidUtf8, BadGain, NoSpaceLeft };

pub const Summary = struct {
    hardware: []const u8,
    decode_gain_bps: u32,
    prefill_gain_bps: u32,

    fn validate(self: Summary) Error!void {
        if (!std.unicode.utf8ValidateSlice(self.hardware)) return error.InvalidUtf8;
        if (self.decode_gain_bps > 10_000 or self.prefill_gain_bps > 10_000) return error.BadGain;
    }

    pub fn banner(self: Summary, buf: []u8) Error![]const u8 {
        try self.validate();
        var out: Buffer = .{ .buf = buf };
        try out.put("Auto-tuned for ");
        try out.escaped(self.hardware);
        try out.put(" (+");
        try out.percent(self.decode_gain_bps);
        try out.put("% decode, +");
        try out.percent(self.prefill_gain_bps);
        try out.put("% prefill, SHA-256 exact)");
        return out.buf[0..out.used];
    }

    pub fn json(self: Summary, buf: []u8) Error![]const u8 {
        try self.validate();
        var out: Buffer = .{ .buf = buf };
        try out.put("{\"hardware\":\"");
        try out.escaped(self.hardware);
        try out.put("\",\"decode_gain_percent\":");
        try out.percent(self.decode_gain_bps);
        try out.put(",\"prefill_gain_percent\":");
        try out.percent(self.prefill_gain_bps);
        try out.put(",\"exactness\":\"SHA-256 exact\"}");
        return out.buf[0..out.used];
    }
};

const Buffer = struct {
    buf: []u8,
    used: usize = 0,

    fn put(self: *Buffer, text: []const u8) error{NoSpaceLeft}!void {
        if (text.len > self.buf.len - self.used) return error.NoSpaceLeft;
        @memcpy(self.buf[self.used..][0..text.len], text);
        self.used += text.len;
    }

    fn percent(self: *Buffer, bps: u32) error{NoSpaceLeft}!void {
        var buf: [8]u8 = undefined;
        try self.put(std.fmt.bufPrint(&buf, "{d}.{d}", .{ bps / 100, (bps % 100) / 10 }) catch unreachable);
    }

    fn escaped(self: *Buffer, text: []const u8) error{NoSpaceLeft}!void {
        for (text) |c| switch (c) {
            '"' => try self.put("\\\""),
            '\\' => try self.put("\\\\"),
            '\n' => try self.put("\\n"),
            '\r' => try self.put("\\r"),
            '\t' => try self.put("\\t"),
            0x08 => try self.put("\\b"),
            0x0c => try self.put("\\f"),
            else => {
                if (c < 0x20 or c == 0x7f) {
                    const hex = "0123456789abcdef";
                    try self.put(&.{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 15] });
                } else try self.put(&.{c});
            },
        };
    }
};
