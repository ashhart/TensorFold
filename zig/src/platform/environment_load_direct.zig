//! The direct loader's existing exact-zero switch; no aliases or new refusals.
const std = @import("std");
pub fn enabled(raw: ?[]const u8) bool {
    return !std.mem.eql(u8, raw orelse "", "0");
}

test "environment: direct loading retains exact-zero disabling" {
    try std.testing.expect(!enabled("0"));
    try std.testing.expect(enabled(null));
    for ([_][]const u8{ "", "1", "00", " 0", "0 ", "false", "off", "no", "garbage" }) |raw|
        try std.testing.expect(enabled(raw));
}
