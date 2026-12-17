const std = @import("std");

pub const manifest_limit = 1 << 28;
pub const config_limit = 1 << 24;
pub const depth_limit = 64;
pub const item_limit = 1 << 24;

pub fn check(bytes: []const u8, size_limit: usize) !void {
    if (bytes.len > size_limit) return error.PreparedJsonTooLarge;
    var stack: [depth_limit]u8 = undefined;
    var depth: usize = 0;
    var items: usize = 0;
    var quoted = false;
    var escaped = false;
    for (bytes) |c| {
        if (quoted) {
            if (escaped) escaped = false else if (c == '\\') escaped = true else if (c == '"') quoted = false;
            continue;
        }
        switch (c) {
            '"' => quoted = true,
            '{', '[' => {
                if (depth == stack.len) return error.PreparedJsonTooDeep;
                stack[depth] = c;
                depth += 1;
                items += 1;
            },
            '}', ']' => {
                if (depth == 0) return error.BadPreparedManifest;
                depth -= 1;
                if (stack[depth] != (if (c == '}') @as(u8, '{') else '[')) return error.BadPreparedManifest;
            },
            ',', ':' => items += 1,
            else => {},
        }
        if (items > item_limit) return error.PreparedJsonTooLarge;
    }
    if (quoted or depth != 0) return error.BadPreparedManifest;
}

test "prepared JSON bounds depth before parsing, including escaped strings and exact boundary" {
    const t = std.testing;
    var bytes: [2 * (depth_limit + 1)]u8 = undefined;
    @memset(bytes[0 .. depth_limit + 1], '[');
    @memset(bytes[depth_limit + 1 ..], ']');
    try t.expectError(error.PreparedJsonTooDeep, check(&bytes, bytes.len));
    try check(bytes[1 .. bytes.len - 1], bytes.len);
    try check("{\"ignored\":\"[\\\"{\\\\\"}", 100);
    try t.expectError(error.PreparedJsonTooLarge, check("{}", 1));
    try t.expectError(error.BadPreparedManifest, check("{]", 100));
}
