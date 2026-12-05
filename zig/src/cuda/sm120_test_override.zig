//! Experimental SM120 tile overrides; automatic dispatch remains limited to each tile's measured device classes.
const std = @import("std");

pub const Error = error{InvalidTestOverride};

/// SM counts a tile is selected on without an override: the measured 82-SM class.
pub const measured = [_]usize{82};

/// MT2 row-tile decode attention's classes: the 82-SM class and the 170-SM RTX 5090 (#5727).
pub const mt2 = [_]usize{ 82, 170 };

pub fn enabled(sm: u32, sms: usize, setting: ?[]const u8) bool {
    return enabledOn(&measured, sm, sms, setting);
}

/// `enabled` with the tile's own measured SM counts.
pub fn enabledOn(classes: []const usize, sm: u32, sms: usize, setting: ?[]const u8) bool {
    if (sm != 120) return false;
    if (setting) |value| {
        if (std.mem.eql(u8, value, "0")) return false;
        if (std.mem.eql(u8, value, "1")) return true;
    }
    return std.mem.indexOfScalar(usize, classes, sms) != null;
}

/// An override is "0" or "1"; anything else is refused rather than silently falling back to automatic selection.
pub fn check(setting: ?[]const u8) Error!void {
    const value = setting orelse return;
    if (!std.mem.eql(u8, value, "0") and !std.mem.eql(u8, value, "1")) return error.InvalidTestOverride;
}

/// The tile choice for the environment variable `name` on this device, given the tile's measured SM counts.
pub fn select(comptime name: [:0]const u8, classes: []const usize, sm: u32, sms: usize) Error!bool {
    const setting: ?[]const u8 = if (std.c.getenv(name.ptr)) |v| std.mem.span(v) else null;
    check(setting) catch |err| {
        std.log.err("{s} must be 0 or 1, not '{s}'", .{ name, setting.? });
        return err;
    };
    const on = enabledOn(classes, sm, sms, setting);
    if (setting) |v| std.log.info("experimental {s}={s}, enabled={}", .{ name, v, on });
    return on;
}

test "SM120 test overrides preserve automatic selection and cannot enable another architecture" {
    try std.testing.expect(enabled(120, 82, null));
    try std.testing.expect(!enabled(120, 170, null));
    try std.testing.expect(!enabled(120, 82, "0"));
    try std.testing.expect(enabled(120, 170, "1"));
    try std.testing.expect(enabled(120, 188, "1"));
    try std.testing.expect(!enabled(89, 128, "1"));
    try std.testing.expect(!enabled(121, 48, "1"));
}

test "MT2 is selected on the 82-SM and 170-SM classes, and the override still forces either way" {
    for ([_]usize{ 82, 170 }) |sms| {
        try std.testing.expect(enabledOn(&mt2, 120, sms, null));
        try std.testing.expect(!enabledOn(&mt2, 120, sms, "0"));
        try std.testing.expect(enabledOn(&mt2, 120, sms, "1"));
    }
    for ([_]usize{ 48, 84, 188 }) |sms| {
        try std.testing.expect(!enabledOn(&mt2, 120, sms, null));
        try std.testing.expect(enabledOn(&mt2, 120, sms, "1"));
    }
    try std.testing.expect(!enabledOn(&mt2, 121, 170, null));
    try std.testing.expect(!enabledOn(&mt2, 121, 170, "1"));
    try std.testing.expect(!enabled(120, 170, null)); // every other tile keeps the 82-SM class
}

test "an override other than 0 or 1 is refused" {
    try check(null);
    try check("0");
    try check("1");
    for ([_][]const u8{ "", "2", "true", "01", "invalid", "1 " }) |bad|
        try std.testing.expectError(error.InvalidTestOverride, check(bad));
}
