//! Metal prefill stays on the existing exact path unless replay is requested.
const std = @import("std");
const environment = @import("sys").environment;
const default_mode: u32 = 0;

pub fn replay(raw: ?[]const u8) environment.Error!bool {
    return (try environment.value(u32, "TF_DSV41_PREFILL", raw, default_mode)) == 1;
}

pub fn read() environment.Error!bool {
    return (try environment.read(u32, "TF_DSV41_PREFILL", default_mode)) == 1;
}

test "dsv41 prefill: replay is default off and full preserves the same selection" {
    try std.testing.expect(!try replay(null));
    try std.testing.expect(!try replay(""));
    try std.testing.expect(!try replay("full"));
    try std.testing.expect(try replay(" replay "));
    for ([_][]const u8{ "1", "ced", "Full" }) |raw| {
        try std.testing.expectError(error.InvalidEnvironment, replay(raw));
    }
}
