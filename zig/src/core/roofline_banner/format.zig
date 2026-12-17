const std = @import("std");

pub fn writeSanitizedSingleLine(sink: anytype, text: []const u8) !void {
    var i: usize = 0;
    while (i < text.len) {
        const ch = text[i];
        if (ch < 0x20 or ch == 0x7f) {
            try sink.writeByte(' ');
            i += 1;
        } else if (ch < 0x80) {
            try sink.writeByte(ch);
            i += 1;
        } else {
            const seq_len = std.unicode.utf8ByteSequenceLength(ch) catch 0;
            if (seq_len > 1 and i + seq_len <= text.len) {
                if (std.unicode.utf8Decode(text[i .. i + seq_len])) |_| {
                    try sink.writeAll(text[i .. i + seq_len]);
                    i += seq_len;
                    continue;
                } else |_| {}
            }
            try sink.writeByte('?');
            i += 1;
        }
    }
}

pub fn writeJsonString(sink: anytype, text: []const u8) !void {
    try sink.writeByte('"');
    try writeJsonStringContent(sink, text);
    try sink.writeByte('"');
}

pub fn writeJsonStringContent(sink: anytype, text: []const u8) !void {
    var i: usize = 0;
    while (i < text.len) {
        const ch = text[i];
        if (ch < 0x80) {
            switch (ch) {
                '"' => try sink.writeAll("\\\""),
                '\\' => try sink.writeAll("\\\\"),
                0x08 => try sink.writeAll("\\b"),
                0x0c => try sink.writeAll("\\f"),
                '\n' => try sink.writeAll("\\n"),
                '\r' => try sink.writeAll("\\r"),
                '\t' => try sink.writeAll("\\t"),
                else => {
                    if (ch < 0x20) {
                        const hex = "0123456789abcdef";
                        const esc = [6]u8{ '\\', 'u', '0', '0', hex[ch >> 4], hex[ch & 0x0f] };
                        try sink.writeAll(&esc);
                    } else {
                        try sink.writeByte(ch);
                    }
                },
            }
            i += 1;
        } else {
            const seq_len = std.unicode.utf8ByteSequenceLength(ch) catch 0;
            if (seq_len > 1 and i + seq_len <= text.len) {
                if (std.unicode.utf8Decode(text[i .. i + seq_len])) |_| {
                    try sink.writeAll(text[i .. i + seq_len]);
                    i += seq_len;
                    continue;
                } else |_| {}
            }
            try sink.writeAll("\\ufffd");
            i += 1;
        }
    }
}

pub fn writeMilliAsDeci(sink: anytype, val_milli: u64) !void {
    const tenths: u128 = (@as(u128, val_milli) + 50) / 100;
    try sink.print("{d}.{d}", .{ tenths / 10, tenths % 10 });
}

pub fn writeUnsignedBpsAsPct1(sink: anytype, bps: u32) !void {
    const tenths: u64 = (@as(u64, bps) + 5) / 10;
    try sink.print("{d}.{d}", .{ tenths / 10, tenths % 10 });
}

pub fn writeSignedBpsAsPct1(sink: anytype, delta_bps: i32, include_plus: bool) !void {
    const is_neg = delta_bps < 0;
    const abs_bps: u64 = if (is_neg)
        @intCast(-@as(i64, delta_bps))
    else
        @intCast(delta_bps);
    const tenths: u64 = (abs_bps + 5) / 10;
    if (tenths == 0) {
        if (include_plus) try sink.writeByte('+');
        try sink.writeAll("0.0");
        return;
    }
    if (is_neg) {
        try sink.writeByte('-');
    } else if (include_plus) {
        try sink.writeByte('+');
    }
    try sink.print("{d}.{d}", .{ tenths / 10, tenths % 10 });
}

pub fn writeBandwidthCompactGbps(sink: anytype, bw_bytes_per_sec: u64) !void {
    const tenths: u128 = (@as(u128, bw_bytes_per_sec) + 50_000_000) / 100_000_000;
    const whole = tenths / 10;
    const frac = tenths % 10;
    if (frac == 0) {
        try sink.print("{d}", .{whole});
    } else {
        try sink.print("{d}.{d}", .{ whole, frac });
    }
}

pub fn writeBandwidthFixed1Gbps(sink: anytype, bw_bytes_per_sec: u64) !void {
    const tenths: u128 = (@as(u128, bw_bytes_per_sec) + 50_000_000) / 100_000_000;
    try sink.print("{d}.{d}", .{ tenths / 10, tenths % 10 });
}

pub fn boolStr(v: bool) []const u8 {
    return if (v) "true" else "false";
}
