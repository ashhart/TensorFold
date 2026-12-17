//! Tag spellings the stream parser recognizes, plus the byte classes and escapes it shares.

const std = @import("std");

pub const think_open = "<think>";
pub const think_close = "</think>";

/// Parameter attribute that marks a value as raw JSON instead of a string.
pub const raw_attr = "string=\"false\"";

pub const Block = struct {
    open: []const u8,
    close: []const u8,
    invoke_open: []const u8,
    invoke_close: []const u8,
    param_open: []const u8,
    param_close: []const u8,
    /// Names are quoted attributes (`name="x"`, then attributes up to `>`); otherwise the name ends at `>`.
    quoted: bool,
    /// A `{` between calls starts a `{"name": ..., "arguments": ...}` call object.
    json: bool,
};

/// `<tool_call>` holds JSON call objects or `<function=..>` calls; the other two hold `<invoke name="..">` calls.
pub const blocks = [_]Block{
    .{
        .open = "<tool_call>",
        .close = "</tool_call>",
        .invoke_open = "<function=",
        .invoke_close = "</function>",
        .param_open = "<parameter=",
        .param_close = "</parameter>",
        .quoted = false,
        .json = true,
    },
    .{
        .open = "<function_calls>",
        .close = "</function_calls>",
        .invoke_open = "<invoke name=\"",
        .invoke_close = "</invoke>",
        .param_open = "<parameter name=\"",
        .param_close = "</parameter>",
        .quoted = true,
        .json = false,
    },
    .{
        .open = "<\u{FF5C}DSML\u{FF5C}function_calls>",
        .close = "</\u{FF5C}DSML\u{FF5C}function_calls>",
        .invoke_open = "<\u{FF5C}DSML\u{FF5C}invoke name=\"",
        .invoke_close = "</\u{FF5C}DSML\u{FF5C}invoke>",
        .param_open = "<\u{FF5C}DSML\u{FF5C}parameter name=\"",
        .param_close = "</\u{FF5C}DSML\u{FF5C}parameter>",
        .quoted = true,
        .json = false,
    },
};

pub fn isSpace(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r';
}

/// Tool and parameter names: ASCII identifiers with `_-.:/`, or UTF-8 (checked whole at commit).
pub fn isNameByte(b: u8) bool {
    return std.ascii.isAlphanumeric(b) or b >= 0x80 or switch (b) {
        '_', '-', '.', ':', '/' => true,
        else => false,
    };
}

pub fn isKeyByte(b: u8) bool {
    return std.ascii.isAlphabetic(b) or b == '_';
}

/// JSON string escape for one byte; UTF-8 bytes pass through unchanged.
pub fn escape(b: u8, buf: *[6]u8) []const u8 {
    const short: ?u8 = switch (b) {
        '"' => '"',
        '\\' => '\\',
        '\n' => 'n',
        '\r' => 'r',
        '\t' => 't',
        0x08 => 'b',
        0x0c => 'f',
        else => null,
    };
    if (short) |c| {
        buf[0] = '\\';
        buf[1] = c;
        return buf[0..2];
    }
    if (b < 0x20) {
        const hex = "0123456789abcdef";
        buf.* = .{ '\\', 'u', '0', '0', hex[b >> 4], hex[b & 15] };
        return buf[0..6];
    }
    buf[0] = b;
    return buf[0..1];
}

test "escape covers quotes, backslashes and control bytes" {
    var buf: [6]u8 = undefined;
    try std.testing.expectEqualStrings("\\\"", escape('"', &buf));
    try std.testing.expectEqualStrings("\\n", escape('\n', &buf));
    try std.testing.expectEqualStrings("\\u001f", escape(0x1f, &buf));
    try std.testing.expectEqualStrings("\xc3", escape(0xc3, &buf));
}
